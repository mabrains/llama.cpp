"""Retrieval check with generated text (stage L): the haystack, the needles, the prompt builder and the scorer.
No model and no dataset is involved; the runner (a later card) sends the prompts and calls `score`.

* Haystack: sentences from a seeded grammar over a small built-in word list (or, when the caller passes `pool`,
  paragraphs of the model's own output; shuffled and repeated). Unit i of the grammar depends only on (seed, i), so every
  depth and task of one length shares the same haystack.
* Needles: "The access code for <word> <word> is <digits>." (digits: config retrieval_needle_value_digits).
* Tasks (RULER-style): `single` (one needle), `multikey` (several keys, ask for one), `multivalue` (one key, several
  values, ask for all).
* Lengths: `lengths(min_ctx, planned_ctx, reserve)`: min_ctx doubling up to the planned context, plus the planned
  context, each minus the output reserve. `build_item` fits the prompt to <= the target; the tolerance is one unit.
* Tokenizer interface: any object with `count(text) -> int`. `ServerTokenizer` uses the server's `/tokenize`;
  `WordTokenizer` is a stub for tests and sample dumps.
* Scorer: `score(item, answer)` drops reasoning blocks, normalises digit runs and needs the exact expected value(s).
  `verdict(rows, cfg)` applies config retrieval_pass (strict per length).
Contract for the runner: send thinking off where the model allows it, score ONLY `choices[0].message.content` (never
`reasoning_content`; empty content with finish_reason length is a fail). `strip_reasoning` is a safety net for text that
still carries reasoning: matched <think>/<thinking>/<reasoning> blocks, a lone closing tag (the template put the opener
into the prompt: only the text after the last closer counts), Harmony channels (only the `final` channel's message counts)
and Gemma-style `<|channel>thought ... <channel|>` blocks. An unclosed block means no answer.
Length budget: `reserve_for(tok, cfg)` = retrieval_max_tokens + the chat-template overhead (the tokenizer's
`template_overhead()` when it has one, else config retrieval_template_reserve); `lengths` subtracts it.
Token counting: `build_item` needs O(log n) tokenizer calls per item (a size estimate from one probe, then a bracket and
bisection on the unit count over the whole prompt); the count is in the item (`tokenize_calls`).
Everything is deterministic from `retrieval_seed` and the config: same inputs give byte-identical prompts.
"""
import hashlib
import http.client
import json
import random
import re
import socket
import urllib.parse

from .config import DEFAULTS as CONFIG_DEFAULTS

DEFAULTS = {k: v for k, v in CONFIG_DEFAULTS.items() if k.startswith("retrieval_")}

ADJ = ("quiet", "bright", "old", "narrow", "wide", "calm", "heavy", "pale", "sharp", "slow", "warm", "dusty", "green",
       "broken", "gentle", "hollow", "rapid", "steady", "tiny", "vast")
NOUN = ("river", "lantern", "ferry", "orchard", "bridge", "market", "garden", "harbor", "tower", "meadow", "village",
        "workshop", "station", "valley", "library", "kitchen", "canal", "window", "street", "mill")
VERB = ("passes", "crosses", "follows", "watches", "circles", "reaches", "leaves", "guards", "borders", "shades",
        "joins", "faces", "serves", "hides", "lights")
PREP = ("near", "beside", "behind", "under", "above", "across from", "close to", "far from")
TIME = ("at dawn", "in winter", "after the rain", "every evening", "during the harvest", "before noon", "at night")
KEYWORD = ("amber", "falcon", "cobalt", "willow", "saffron", "harbor", "granite", "ember", "juniper", "pelican",
           "quartz", "thistle", "velvet", "walnut", "zephyr", "marble", "copper", "lagoon", "meteor", "tundra",
           "orchid", "beacon", "cinder", "dahlia")

TASK_SINGLE, TASK_MULTIKEY, TASK_MULTIVALUE = "single", "multikey", "multivalue"
THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.S | re.I)
CLOSE_RE = re.compile(r"</(?:think|thinking|reasoning)>", re.I)
OPEN_RE = re.compile(r"<(?:think|thinking|reasoning)>", re.I)
GEMMA_RE = re.compile(r"<\|channel>.*?<channel\|>", re.S)
HARMONY_FINAL = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>")
GROUPED_RE = re.compile(r"(?<![\d,.])\d{1,3}(?:(?:,\d{3})+|(?:\.\d{3})+)(?!\d)")


class TokenizerError(RuntimeError):
    """The tokenizer endpoint failed (the message names the URL)."""


class WordTokenizer:
    """Test stub: one token per word or punctuation mark."""
    def count(self, text):
        return len(re.findall(r"\w+|[^\w\s]", text))


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.unix_path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.unix_path)


class ServerTokenizer:
    """The server's /tokenize for the loaded model (exact counts). endpoint: http://host:port or unix:/path/to.sock.
    template_extra: the request fields that shape the chat template (e.g. chat_template_kwargs), sent with /apply-template so
    the measured overhead is that of the requests the check sends."""
    def __init__(self, endpoint, timeout=120, template_extra=None):
        self.endpoint = endpoint
        self.timeout = timeout
        self.template_extra = dict(template_extra or {})
        if endpoint.startswith("unix:"):
            self.unix_path, self.host, self.base = endpoint[5:], None, ""
        else:
            u = urllib.parse.urlsplit(endpoint)
            if u.scheme != "http" or not u.hostname:
                raise TokenizerError(f"unsupported tokenizer endpoint {endpoint!r} (http://host:port or unix:/path)")
            self.unix_path, self.host, self.base = None, (u.hostname, u.port or 80), u.path.rstrip("/")

    def post(self, route, payload):
        if self.unix_path:
            conn = UnixHTTPConnection(self.unix_path, self.timeout)
        else:
            conn = http.client.HTTPConnection(self.host[0], self.host[1], timeout=self.timeout)
        try:
            conn.request("POST", self.base + route, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            r = conn.getresponse()
            body = r.read()
            if r.status != 200:
                raise TokenizerError(f"{self.endpoint}{route}: HTTP {r.status}")
            return json.loads(body.decode())
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise TokenizerError(f"{self.endpoint}{route}: {e}") from e
        finally:
            conn.close()

    def count(self, text):
        out = self.post("/tokenize", {"content": text, "add_special": False})
        if not isinstance(out, dict) or "tokens" not in out:
            raise TokenizerError(f"{self.endpoint}/tokenize: no tokens in the reply")
        return len(out["tokens"])

    def template_overhead(self):
        """Tokens the chat template adds around one short user message (None when /apply-template is unavailable)."""
        try:
            out = self.post("/apply-template", dict(self.template_extra, messages=[{"role": "user", "content": "x"}]))
            return max(0, self.count(out["prompt"]) - self.count("x"))
        except (TokenizerError, KeyError, TypeError):
            return None


class Counter:
    """Wraps a tokenizer: memo by text hash (share one across the items of a run) and a call counter."""
    def __init__(self, tok):
        self.tok = tok
        self.memo = {}
        self.calls = 0

    def count(self, text):
        k = hashlib.sha256(text.encode()).digest()
        if k not in self.memo:
            self.calls += 1
            self.memo[k] = self.tok.count(text)
        return self.memo[k]


def cfg_value(cfg, key):
    return (cfg or {}).get(key, DEFAULTS[key])


def rng_for(*parts):
    return random.Random("|".join(str(p) for p in parts))


def grammar_sentence(seed, i):
    r = rng_for(seed, "hay", i)
    form = r.randrange(3)
    a, b, c = r.choice(ADJ), r.choice(ADJ), r.choice(ADJ)
    n1, n2, n3 = r.choice(NOUN), r.choice(NOUN), r.choice(NOUN)
    if form == 0:
        return f"The {a} {n1} {r.choice(VERB)} the {b} {n2} {r.choice(PREP)} the {c} {n3}."
    if form == 1:
        return f"{r.choice(TIME).capitalize()}, the {a} {n1} {r.choice(PREP)} the {n2} {r.choice(VERB)} a {b} {n3}."
    return f"A {a} {n1} {r.choice(VERB)} the {n2}, and the {b} {n3} {r.choice(VERB)} it {r.choice(TIME)}."


def haystack_units(seed, n, pool=None):
    """The first n haystack units (sentences, or the pool's paragraphs shuffled and repeated)."""
    if not pool:
        return [grammar_sentence(seed, i) for i in range(n)]
    order = list(range(len(pool)))
    out = []
    epoch = 0
    while len(out) < n:
        rng_for(seed, "pool", epoch).shuffle(order)
        out.extend(pool[j].strip() for j in order)
        epoch += 1
    return out[:n]


def make_value(r, digits):
    return str(r.randrange(1, 10)) + "".join(str(r.randrange(10)) for _ in range(digits - 1))


def needle_sentence(key, value):
    return f"The access code for {key} is {value}."


def make_needles(seed, task, target_tokens, cfg):
    """The needles of one (task, length): {key, expected, sentences (target first), others}. Independent of the depth."""
    r = rng_for(seed, "needle", task, target_tokens)
    digits = int(cfg_value(cfg, "retrieval_needle_value_digits"))
    n = max(2, int(cfg_value(cfg, "retrieval_multi_n")))
    keys = []
    while len(keys) < (n if task == TASK_MULTIKEY else 1):
        k = f"{r.choice(KEYWORD)} {r.choice(KEYWORD)}"
        if k not in keys and len(set(k.split())) == 2:
            keys.append(k)
    values = []
    while len(values) < (n if task in (TASK_MULTIKEY, TASK_MULTIVALUE) else 1):
        v = make_value(r, digits)
        if v not in values:
            values.append(v)
    if task == TASK_MULTIVALUE:
        sentences = [needle_sentence(keys[0], v) for v in values]
        return {"key": keys[0], "expected": values, "sentences": sentences, "others": []}
    target = r.randrange(len(keys))
    sentences = [needle_sentence(k, v) for k, v in zip(keys, values)]
    order = [target] + [i for i in range(len(keys)) if i != target]
    return {"key": keys[target], "expected": [values[target]], "sentences": [sentences[i] for i in order],
            "others": [values[i] for i in order[1:]]}


def question(task, key):
    if task == TASK_MULTIVALUE:
        return f"List every access code for {key}, separated by commas. Answer with the digits only."
    return f"What is the access code for {key}? Answer with the digits only."


PREAMBLE = ("Below is a long text. Some sentences in it state access codes. Read the whole text, then answer the question "
            "at the end.\n\n")


def place(units, counts, needles, depth, seed, task, target_tokens):
    """Insert the needles. The target needle (the first sentence) goes at the token fraction `depth` (counts = a weight per
    unit); every other needle (multikey distractors, the other values of multivalue) at its own seeded fraction.
    Returns the unit list with the needles and the index of the target needle."""
    total = sum(counts) or 1
    cum, c0 = [], 0
    for c in counts:
        cum.append(c0)
        c0 += c

    def index_for(frac):
        want = frac * total
        for i, v in enumerate(cum):
            if v >= want:
                return i
        return len(units)

    r = rng_for(seed, "spread", task, target_tokens)
    ins = [(index_for(depth), 0, needles["sentences"][0])]
    for k, sent in enumerate(needles["sentences"][1:], 1):
        ins.append((index_for(r.random()), k, sent))
    out = list(units)
    for pos, k, sent in sorted(ins, key=lambda t: (-t[0], -t[1])):
        out.insert(pos, sent)
    return out, out.index(needles["sentences"][0])


def render(units, task, key):
    return PREAMBLE + " ".join(units) + "\n\n" + question(task, key)


def build_item(tok, task, depth, target_tokens, cfg=None, pool=None):
    """One prompt of `task` with the target needle at `depth`, at most `target_tokens` tokens (the largest unit count that
    fits: within one unit of it). Returns a JSON-able dict: id, task, depth, target_tokens, tokens, needle_fraction (of the
    TARGET needle, in haystack tokens), key, expected, others, tokenize_calls, prompt."""
    seed = cfg_value(cfg, "retrieval_seed")
    if task not in (TASK_SINGLE, TASK_MULTIKEY, TASK_MULTIVALUE):
        raise ValueError(f"unknown retrieval task {task!r}")
    tok = tok if isinstance(tok, Counter) else Counter(tok)
    calls0 = tok.calls
    needles = make_needles(seed, task, target_tokens, cfg)
    fixed = tok.count(render([], task, needles["key"]) + " " + " ".join(needles["sentences"]))
    if fixed >= target_tokens:
        raise ValueError(f"target of {target_tokens} tokens is below the fixed prompt part ({fixed})")
    probe = haystack_units(seed, 64, pool)
    per_unit = max(0.5, tok.count(" ".join(probe)) / len(probe))

    def build(n):
        units = haystack_units(seed, n, pool)
        placed, idx = place(units, [len(u) + 1 for u in units], needles, depth, seed, task, target_tokens)
        return render(placed, task, needles["key"]), placed, idx

    def used(n):
        return tok.count(build(n)[0])

    n = max(1, int((target_tokens - fixed) / per_unit))
    lo, hi = 0, None            # lo fits (0 = nothing known), hi does not
    step = max(1, n // 8)
    while hi is None:
        if used(n) <= target_tokens:
            lo = n
            n += step
            step *= 2
        else:
            hi = n
    if lo == 0:                 # the estimate overshot: walk down
        step = max(1, hi // 8)
        while lo == 0 and hi > 1:
            n = max(1, hi - step)
            if used(n) <= target_tokens:
                lo = n
            else:
                hi = n
            step *= 2
        if lo == 0:
            raise ValueError(f"cannot fit the prompt into {target_tokens} tokens")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if used(mid) <= target_tokens:
            lo = mid
        else:
            hi = mid
    text, placed, idx = build(lo)
    total = tok.count(text)
    fraction = round(tok.count(" ".join(placed[:idx])) / max(1, tok.count(" ".join(placed))), 4)
    return {"id": f"{task}-{target_tokens}-d{depth:g}", "task": task, "depth": depth, "target_tokens": target_tokens,
            "tokens": total, "needle_fraction": fraction, "key": needles["key"], "expected": needles["expected"],
            "others": needles["others"], "tokenize_calls": tok.calls - calls0, "prompt": text}


def reserve_for(tok, cfg=None):
    """Output reserve + chat-template overhead (measured by the tokenizer when it can, else retrieval_template_reserve)."""
    over = getattr(tok, "template_overhead", None)
    over = over() if callable(over) else None
    if over is None:
        over = int(cfg_value(cfg, "retrieval_template_reserve"))
    return int(cfg_value(cfg, "retrieval_max_tokens")) + over


def lengths(min_ctx, planned_ctx, reserve=None, cfg=None, tok=None):
    """min_ctx doubling up to the planned context, plus the planned context, each minus the reserve (default
    reserve_for(tok, cfg))."""
    if reserve is None:
        reserve = reserve_for(tok, cfg)
    out, c = [], int(min_ctx)
    while c < planned_ctx:
        out.append(c)
        c *= 2
    out.append(int(planned_ctx))
    return [c - reserve for c in out if c > reserve]


def items(tok, lens, cfg=None, pool=None):
    """The whole grid, deterministic order: length, task, depth. One memo of token counts is shared by all items."""
    tok = tok if isinstance(tok, Counter) else Counter(tok)
    return [build_item(tok, t, d, n, cfg, pool) for n in lens for t in cfg_value(cfg, "retrieval_tasks")
            for d in cfg_value(cfg, "retrieval_depths")]


def strip_reasoning(text):
    """Text that can hold the answer: see the module docstring for the formats handled."""
    t = text or ""
    if "<|channel|>" in t:                       # Harmony: only the final channel's message counts
        finals = list(HARMONY_FINAL.finditer(t))
        if not finals:
            return ""
        t = re.split(r"<\|(?:end|return|start|channel)\|>", t[finals[-1].end():])[0]
    t = GEMMA_RE.sub(" ", t)
    m = re.search(r"<\|channel>", t)            # an unclosed Gemma-style block
    if m:
        t = t[:m.start()]
    t = THINK_RE.sub(" ", t)
    closers = list(CLOSE_RE.finditer(t))         # a lone closer: the opener was in the prompt
    if closers:
        t = t[closers[-1].end():]
    m = OPEN_RE.search(t)                        # an unclosed block
    return t[:m.start()] if m else t


def candidates(text):
    """Numbers in the answer: plain digit runs, and thousands-grouped numbers (1,234,567 or 1.234.567)."""
    found = set(re.findall(r"\d+", text))
    for m in GROUPED_RE.finditer(text):
        found.add(re.sub(r"\D", "", m.group()))
    return found


def score(item, answer):
    """Pass/fail of one answer. Every expected value must appear as a whole number; for single and multikey a different
    needle's value in the answer is a failure (the model picked the wrong one)."""
    cands = candidates(strip_reasoning(answer))
    expected = list(item["expected"])
    found = [v for v in expected if v in cands]
    wrong = [v for v in item.get("others", []) if v in cands]
    passed = len(found) == len(expected) and not wrong
    return {"passed": passed, "fraction": len(found) / len(expected), "found": found,
            "missing": [v for v in expected if v not in cands], "wrong_needle": wrong}


def verdict(rows, cfg=None):
    """Per length: strict (retrieval_pass): all single-needle items pass and >= retrieval_multi_min of the multi items.
    rows: dicts with task, target_tokens, passed. Returns {length: {"ok", "single", "multi"}}."""
    if cfg_value(cfg, "retrieval_pass") != "strict":
        raise ValueError("retrieval_pass: only 'strict' is implemented")
    minimum = float(cfg_value(cfg, "retrieval_multi_min"))
    out = {}
    for n in sorted({r["target_tokens"] for r in rows}):
        sel = [r for r in rows if r["target_tokens"] == n]
        single = [r["passed"] for r in sel if r["task"] == TASK_SINGLE]
        multi = [r["passed"] for r in sel if r["task"] != TASK_SINGLE]
        s_ok = all(single) if single else True
        m_rate = sum(multi) / len(multi) if multi else 1.0
        out[n] = {"ok": bool(sel) and s_ok and m_rate >= minimum, "single": s_ok, "multi": m_rate}
    return out
