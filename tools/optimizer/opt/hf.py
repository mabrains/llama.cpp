"""Hugging Face client (standard library only, official endpoints only).

Rules (Hugging Face terms, rate limits and gating; see README):
  * official REST API (/api/...) and resolver URLs (/<repo>/resolve/<rev>/<file>) only; no page scraping;
  * an optional read-only token, kept in memory, never printed or logged; anonymous use works;
  * one request at a time, a minimum gap between requests, a disk cache of API responses, and back-off on HTTP 429
    using the RateLimit header (or Retry-After);
  * gated repos: only the id and the gated flag are used without access; with access missing the user gets the URL
    to accept the terms in a browser. Nothing tries to get around a gate;
  * file contents are never downloaded here: GGUF headers are read with HTTP range requests.
The token is sent only to huggingface.co. The CDN URL a resolver redirects to is signed and gets no token.
"""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import log

API = "https://huggingface.co"
UA = "llama.cpp-optimizer/0.1 (+https://github.com/ggml-org/llama.cpp)"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HFError(Exception):
    def __init__(self, code, url, msg=""):
        if code == "offline":
            Exception.__init__(self, "%s is not in the HF cache (hf_offline: no network access); run once with network or "
                               "copy the cache" % url)
        else:
            Exception.__init__(self, "HTTP %s for %s %s" % (code, url, msg))
        self.code = code


class HF:
    def __init__(self, cache_dir, token=None, min_gap_s=0.35, ttl_s=24 * 3600, offline=False):
        self._token = token
        self.cache_dir = cache_dir
        os.makedirs(os.path.join(cache_dir, "api"), exist_ok=True)
        self.min_gap_s, self.ttl_s, self.offline = min_gap_s, ttl_s, offline
        self._last = 0.0
        self.stats = {"api_calls": 0, "cache_hits": 0, "range_requests": 0, "range_bytes": 0, "waits_429": 0}
        self._signed = {}
        self.whoami = None

    # -------------------------------------------------------------------------------- token
    @staticmethod
    def find_token(token_file=None):
        """HF_TOKEN env, an explicit token file, or $HF_HOME/token (huggingface_hub's location). Never printed."""
        t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if t:
            return t.strip()
        paths = [token_file] if token_file else []
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            paths.append(os.path.join(hf_home, "token"))
        for p in paths:
            try:
                with open(p) as f:
                    v = f.read().strip()
                if v:
                    return v
            except OSError:
                continue
        return None

    def has_token(self):
        return bool(self._token)

    def check_token(self):
        """Validate the token once (/api/whoami-v2); on 401 fall back to anonymous. Returns 'user', 'anonymous'."""
        if not self._token or self.offline:
            return "anonymous"
        try:
            d = self._get_json("/api/whoami-v2", cache=False)
            self.whoami = {"type": d.get("type"), "token_role": ((d.get("auth") or {}).get("accessToken") or {}).get("role")}
            return "user"
        except HFError as e:
            if e.code in (401, 403):
                log("Hugging Face token rejected (HTTP %s); continuing anonymously" % e.code)
                self._token = None
                return "anonymous"
            raise

    # -------------------------------------------------------------------------------- HTTP
    def _headers(self, url):
        h = {"User-Agent": UA}
        if self._token and url.startswith(API):
            h["Authorization"] = "Bearer " + self._token
        return h

    def _pace(self):
        dt = time.time() - self._last
        if dt < self.min_gap_s:
            time.sleep(self.min_gap_s - dt)
        self._last = time.time()

    @staticmethod
    def _ratelimit_wait(headers):
        """Seconds to wait from 'RateLimit: "api";r=0;t=55' or Retry-After."""
        rl = headers.get("RateLimit") or headers.get("ratelimit") or ""
        m = re.search(r"t=(\d+)", rl)
        if m:
            return int(m.group(1)) + 1
        ra = headers.get("Retry-After")
        if ra and ra.isdigit():
            return int(ra)
        return 30

    def _open(self, req, timeout=60):
        if self.offline:
            raise HFError("offline", req.full_url)
        for attempt in range(6):
            if req.full_url.startswith(API):
                self._pace()          # API and resolver calls are paced; signed CDN range reads are only sequential
            try:
                return urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    w = min(600, self._ratelimit_wait(e.headers))
                    self.stats["waits_429"] += 1
                    log("Hugging Face rate limit (429): waiting %d s" % w)
                    time.sleep(w)
                    continue
                if e.code in (500, 502, 503, 504) and attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise HFError(e.code, req.full_url)
            except (urllib.error.URLError, OSError) as e:
                if attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise HFError("network", req.full_url, str(e))
        raise HFError(429, req.full_url, "rate limited")

    def _cache_path(self, url):
        return os.path.join(self.cache_dir, "api", hashlib.sha1(url.encode()).hexdigest()[:24] + ".json")

    @staticmethod
    def _next_link(headers):
        """The rel="next" URL of a paginated API answer (Link header), only on the Hugging Face host."""
        m = re.search(r'<([^>]+)>\s*;\s*rel="next"', headers.get("Link") or "")
        return m.group(1) if m and m.group(1).startswith(API + "/") else None

    def _get_json(self, path, cache=True, params=None, paginate=False):
        """GET a JSON API path. paginate: follow the Link rel="next" pages and join the lists (the tree API answers
        at most 50 entries per page with expand=true)."""
        url = API + path
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
        cp = self._cache_path(url)
        if cache and os.path.exists(cp) and (self.offline or time.time() - os.path.getmtime(cp) < self.ttl_s):
            self.stats["cache_hits"] += 1
            with open(cp) as f:
                d = json.load(f)
            if isinstance(d, dict) and "__error__" in d:
                raise HFError(d["__error__"], url)
            return d
        if self.offline:
            raise HFError("offline", url)
        self.stats["api_calls"] += 1
        try:
            with self._open(urllib.request.Request(url, headers=self._headers(url))) as r:
                d = json.loads(r.read())
                nxt = self._next_link(r.headers) if paginate else None
            while nxt and isinstance(d, list):
                self.stats["api_calls"] += 1
                with self._open(urllib.request.Request(nxt, headers=self._headers(nxt))) as r:
                    d += json.loads(r.read())
                    nxt = self._next_link(r.headers)
        except HFError as e:
            if cache and e.code in (401, 403, 404):
                with open(cp, "w") as f:
                    json.dump({"__error__": e.code}, f)
            raise
        if cache:
            with open(cp + ".tmp", "w") as f:
                json.dump(d, f)
            os.replace(cp + ".tmp", cp)
        return d

    # -------------------------------------------------------------------------------- API
    def model_info(self, repo, revision=None):
        p = "/api/models/%s" % repo + ("/revision/%s" % urllib.parse.quote(revision, safe="") if revision else "")
        return self._get_json(p, params={"expand[]": ["sha", "gated", "cardData", "tags", "downloads", "likes", "siblings",
                                                      "lastModified", "author", "gguf", "safetensors", "createdAt"]})

    def tree(self, repo, revision="main"):
        # every page (an explicit limit also keys the cache apart from older first-page-only answers)
        return self._get_json("/api/models/%s/tree/%s" % (repo, urllib.parse.quote(revision, safe="")),
                              params={"recursive": "true", "expand": "true", "limit": 50}, paginate=True)

    def search(self, search=None, author=None, filter_tags=None, limit=50, sort="downloads"):
        params = {"limit": limit, "sort": sort, "direction": -1}
        if search:
            params["search"] = search
        if author:
            params["author"] = author
        if filter_tags:
            params["filter"] = filter_tags
        return self._get_json("/api/models", params=params)

    def collection(self, slug):
        return self._get_json("/api/collections/%s" % slug)

    def raw_json(self, repo, fname, revision="main"):
        """A small JSON file (config.json) through the resolver. Returns None if missing or gated."""
        url = "%s/%s/resolve/%s/%s" % (API, repo, revision, fname)
        cp = self._cache_path(url)
        if os.path.exists(cp) and (self.offline or time.time() - os.path.getmtime(cp) < self.ttl_s):
            self.stats["cache_hits"] += 1
            with open(cp) as f:
                d = json.load(f)
            return None if isinstance(d, dict) and "__error__" in d else d
        if self.offline:
            return None
        self.stats["api_calls"] += 1
        try:
            with self._open(urllib.request.Request(url, headers=self._headers(url))) as r:
                b = r.read(4 << 20)
            d = json.loads(b)
        except (HFError, ValueError) as e:
            with open(cp, "w") as f:
                json.dump({"__error__": getattr(e, "code", "parse")}, f)
            return None
        with open(cp, "w") as f:
            json.dump(d, f)
        return d

    # -------------------------------------------------------------------------------- range reads
    def _signed_url(self, repo, path, revision):
        key = (repo, path, revision)
        if self.offline:
            raise HFError("offline", "%s/%s/resolve/%s/%s" % (API, repo, revision, path))
        if key in self._signed and time.time() - self._signed[key][1] < 1500:
            return self._signed[key][0]
        url = "%s/%s/resolve/%s/%s" % (API, repo, revision, urllib.parse.quote(path))
        opener = urllib.request.build_opener(_NoRedirect)
        req = urllib.request.Request(url, headers=dict(self._headers(url), Range="bytes=0-0"), method="GET")
        loc = url
        for attempt in range(6):
            self._pace()
            self.stats["api_calls"] += 1
            try:
                r = opener.open(req, timeout=60)
                r.close()
                loc = url
                break
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308):
                    loc = e.headers["Location"]
                    if loc.startswith("/"):
                        loc = API + loc
                    break
                if e.code == 429:
                    w = min(600, self._ratelimit_wait(e.headers))
                    self.stats["waits_429"] += 1
                    log("Hugging Face rate limit (429) on resolve: waiting %d s" % w)
                    time.sleep(w)
                    continue
                if e.code in (500, 502, 503, 504) and attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise HFError(e.code, url)
            except (urllib.error.URLError, OSError) as e:
                if attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise HFError("network", url, str(e))
        self._signed[key] = (loc, time.time())
        return loc

    def read_range(self, repo, path, revision, start, n):
        loc = self._signed_url(repo, path, revision)
        hdr = {"User-Agent": UA, "Range": "bytes=%d-%d" % (start, start + n - 1)}
        if loc.startswith(API) and self._token:
            hdr["Authorization"] = "Bearer " + self._token
        for attempt in range(4):
            try:
                with self._open(urllib.request.Request(loc, headers=hdr), timeout=120) as r:
                    b = r.read()
                self.stats["range_requests"] += 1
                self.stats["range_bytes"] += len(b)
                return b
            except HFError as e:
                if e.code in (403, 410) and attempt < 3:     # signed URL expired
                    self._signed.pop((repo, path, revision), None)
                    loc = self._signed_url(repo, path, revision)
                    continue
                raise
        raise HFError("range", loc)


class RemoteSource:
    """A remote file as a gguf.Reader source: read_at(off, n) through HTTP range requests."""

    def __init__(self, hf, repo, path, revision, size):
        self.hf, self.repo, self.path, self.revision, self.size = hf, repo, path, revision, size
        self.fetched = 0

    def read_at(self, off, n):
        n = min(n, self.size - off) if self.size else n
        if n <= 0:
            return b""
        b = self.hf.read_range(self.repo, self.path, self.revision, off, n)
        self.fetched += len(b)
        return b
