"""Benchmark runners: llama-bench, test-backend-ops and llama-server, one process per candidate, with a 100 ms
GPU memory sampler and RAM (max RSS) accounting. A crash or out-of-memory rejects the candidate; it never stops the
tuning run. Every result carries the load tag taken right before it (opt.quiet)."""
import json
import glob
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .common import log


class VramSampler:
    """Samples GPU memory.used every interval_ms with one long-running nvidia-smi (no process per sample)."""

    def __init__(self, gpu_index=0, interval_ms=100):
        self.gpu_index, self.interval_ms = gpu_index, interval_ms
        self.samples, self.power, self.p, self.t = [], [], None, None

    def __enter__(self):
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,power.draw,clocks.sm,enforced.power.limit",
                                       "--format=csv,noheader,nounits",
                                       "-i", str(self.gpu_index), "-lms", str(self.interval_ms)],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.p = None
            return self

        def reader():
            for line in self.p.stdout:
                parts = [x.strip() for x in line.split(",")]
                try:
                    self.samples.append((time.time(), float(parts[0])))
                    self.power.append((float(parts[1]) if parts[1].replace(".", "").isdigit() else None,
                                       float(parts[2]) if parts[2].isdigit() else None,
                                       float(parts[3]) if parts[3].replace(".", "").isdigit() else None))
                except (ValueError, IndexError):
                    pass
        self.t = threading.Thread(target=reader, daemon=True)
        self.t.start()
        time.sleep(0.3)
        return self

    def __exit__(self, *a):
        if self.p:
            self.p.terminate()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()

    def baseline(self):
        return self.samples[0][1] if self.samples else None

    def peak(self):
        return max((s[1] for s in self.samples), default=None)

    def power_summary(self):
        """Median of the samples taken while the GPU was busy (power draw above the idle median)."""
        pw = [p for p in self.power if p[0] is not None]
        if not pw:
            return None
        peak = max(p[0] for p in pw)
        busy = [p for p in pw if p[0] >= 0.5 * peak] or pw     # the compute phase, not the model load
        def med(xs): return sorted(xs)[len(xs) // 2] if xs else None
        return {"power_draw_w_busy_median": med([p[0] for p in busy]), "power_draw_w_peak": peak, "busy_samples": len(busy),
                "sm_clock_mhz_busy_median": med([p[1] for p in busy if p[1] is not None]),
                "enforced_power_limit_w": med([p[2] for p in pw if p[2] is not None])}


class RssSampler:
    """Polls VmHWM/VmRSS of one process (Linux /proc) every interval; peak RSS in MiB."""

    def __init__(self, pid, interval_s=0.1):
        self.pid, self.interval_s, self.peak, self.stop = pid, interval_s, 0.0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop:
            try:
                with open("/proc/%d/status" % self.pid) as f:
                    for line in f:
                        if line.startswith(("VmHWM:", "VmRSS:")):
                            self.peak = max(self.peak, int(line.split()[1]) / 1024.0)
            except (OSError, ValueError):
                pass
            time.sleep(self.interval_s)

    def close(self):
        self.stop = True
        self.t.join(timeout=2)
        return round(self.peak, 1) if self.peak else None


OOM_PATTERNS = ("out of memory", "cudaMalloc failed", "failed to allocate", "CUDA error", "unable to allocate",
                "failed to create context", "ggml_backend_cuda_buffer_type_alloc_buffer")


# Out-of-memory markers in a server log (narrower than OOM_PATTERNS: a bare "CUDA error" can be another fault). cuBLAS
# reports a failed lazy workspace allocation as "the resource allocation failed" (CUBLAS_STATUS_ALLOC_FAILED); the
# server then dies on its first request, after passing /health.
SERVER_OOM_PATTERNS = ("out of memory", "cudamalloc failed", "failed to allocate", "unable to allocate",
                       "resource allocation failed", "ggml_backend_cuda_buffer_type_alloc_buffer")


def is_oom_text(txt):
    low = (txt or "").lower()
    return any(p in low for p in SERVER_OOM_PATTERNS)


def classify_failure(rc, err):
    low = (err or "").lower()
    if any(p.lower() in low for p in OOM_PATTERNS):
        return "oom"
    if rc is None:
        return "timeout"
    if rc < 0 or rc in (134, 139):
        return "crash"
    return "error"


# A build with the model-keyed switch table (LLAMA_EXT_MODEL_TUNE) applies the table's switches and defaults to every
# run whose arguments leave them unset, and cannot tell an explicit value equal to the default from an unset one. A
# measurement must run exactly the settings it records, so every run the tool starts disables the table unless the
# caller sets one of the variables (the hook and router tests enable it). LLAMA_EXT_TUNE_TABLE=0 disables only the
# table and keeps the tree's other run-time extensions on; a build without it (found by looking for the name in the
# built library) only has LLAMA_EXT_MODEL_TUNE=0. In the current tree both switch off only the table lookup
# (common/ext/model-tune.cpp); every other extension reads its own variable.
TABLE_ENV = "LLAMA_EXT_TUNE_TABLE"
ALL_EXT_ENV = "LLAMA_EXT_MODEL_TUNE"
_table_env_cache = {}


def table_off_env(bin_dir):
    if bin_dir not in _table_env_cache:
        fine = False
        for f in (glob.glob(os.path.join(bin_dir or "", "libllama-common.so*")) + glob.glob(os.path.join(bin_dir or "", "*llama-common*"))):
            if os.path.isfile(f) and not os.path.islink(f):
                try:
                    with open(f, "rb") as fh:
                        fine = TABLE_ENV.encode() in fh.read()
                except OSError:
                    pass
                if fine:
                    break
        _table_env_cache[bin_dir] = {TABLE_ENV: "0"} if fine else {ALL_EXT_ENV: "0"}
    return _table_env_cache[bin_dir]


# llama-server options (and their LLAMA_ARG_* environment forms) that give a model tools or reach out of the machine are never
# passed. One list for check-load and long-check: any flag or variable NAME that contains one of these words is refused.
# Allow-list: a real option that collides goes into REFUSE_ALLOWED with a comment (none needed today).
REFUSE_WORDS = ("tools", "mcp", "agent", "connect")
REFUSE_ALLOWED = frozenset()


def refused_flag(arg):
    """The reason a command-line token must not reach llama-server, or None. Only tokens that start with '-' are judged
    (values are not options); the part before '=' is matched, case-insensitive, by word anywhere in it."""
    a = str(arg)
    if not a.startswith("-"):
        return None
    name = a.split("=", 1)[0].strip().lower()
    if name in REFUSE_ALLOWED:
        return None
    hit = next((w for w in REFUSE_WORDS if w in name), None)
    return "%s is refused: tools, agent, MCP and connect options are never passed to llama-server" % name if hit else None


def refused_env_name(name):
    n = str(name).upper()
    return n.startswith("LLAMA_ARG_") and any(w.upper() in n for w in REFUSE_WORDS)


def refused_env(env):
    """The reason an env mapping (the process env given to a server, or a preset's env. keys) must be refused, or None."""
    bad = sorted(k for k in (env or {}) if refused_env_name(k))
    return "%s is refused: tools, agent, MCP and connect settings are never passed to llama-server" % bad[0] if bad else None


def scrubbed_names(env=None, scrub=()):
    """The inherited variables run_env drops for `scrub` (name prefixes): every one in the process environment that starts
    with a prefix and that `env` does not set itself."""
    pre = tuple(scrub or ())
    return sorted(k for k in os.environ if pre and k.startswith(pre) and k not in (env or {}))


def run_env(env=None, bin_dir=None, scrub=()):
    """The child environment: the process environment without inherited tools/agent/MCP/connect settings and, with `scrub`
    (name prefixes, e.g. LLAMA_ARG_, LLAMA_EXT_, GGML_), without any inherited variable that starts with one of them; then
    `env` on top, and the tune table off unless `env` sets one of its switches."""
    env2 = dict(os.environ)
    inherited = sorted(k for k in env2 if refused_env_name(k) and k not in (env or {}))
    for k in inherited:
        del env2[k]
    if inherited:
        log("scrubbed inherited %s from the child environment (tools, agent, MCP and connect settings are never passed)"
            % ", ".join(inherited))
    dropped = [k for k in scrubbed_names(env, scrub) if k in env2]
    for k in dropped:
        del env2[k]
    if dropped:
        log("scrubbed inherited %s from the child environment (only what the step sets itself is passed)" % ", ".join(dropped))
    env2.update(env or {})
    if TABLE_ENV not in (env or {}) and ALL_EXT_ENV not in (env or {}):
        env2.update(table_off_env(bin_dir))
    return env2


def run_measured(cmd, env=None, timeout=1800, gpu_index=0, log_path=None, scrub=()):
    """Run one benchmark process alone; return dict(rc, stdout, stderr, seconds, vram_peak_mib, vram_baseline_mib,
    rss_peak_mib, failure). `scrub`: name prefixes of inherited variables to drop (run_env); then the result also has
    `env_scrubbed` (the dropped names) and `env_effective` (every variable with those prefixes the child got), and the log
    file records both."""
    scrubbed = scrubbed_names(env, scrub)
    env2 = run_env(env, os.path.dirname(cmd[0]), scrub)
    t0 = time.time()
    rss = None
    with VramSampler(gpu_index) as vs:
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env2,
                                 start_new_session=True)
            rss = RssSampler(p.pid)
            try:
                out, err = p.communicate(timeout=timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                out, err = p.communicate()
                rc = None
        except OSError as e:
            out, err, rc = "", str(e), None
        time.sleep(0.2)
    rss_peak = rss.close() if rss else None
    res = {"cmd": cmd, "env": env or {}, "rc": rc, "stdout": out, "stderr": err, "seconds": round(time.time() - t0, 1),
           "vram_baseline_mib": vs.baseline(), "vram_peak_mib": vs.peak(), "rss_peak_mib": rss_peak,
           "gpu_power": vs.power_summary()}
    if res["vram_peak_mib"] is not None and res["vram_baseline_mib"] is not None:
        res["vram_peak_delta_mib"] = res["vram_peak_mib"] - res["vram_baseline_mib"]
    res["failure"] = None if rc == 0 else classify_failure(rc, err)
    if scrub:
        res["env_scrubbed"] = scrubbed
        res["env_effective"] = {k: v for k, v in sorted(env2.items()) if k.startswith(tuple(scrub))}
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            f.write("$ " + " ".join(("%s=%s " % kv for kv in (env or {}).items())) + " ".join(cmd) + "\n")
            if scrub:
                f.write("# effective env (%s*): %s; scrubbed inherited: %s\n" % (
                    "*, ".join(scrub), json.dumps(res["env_effective"], sort_keys=True), ", ".join(scrubbed) or "none"))
            f.write("# rc=%s seconds=%s vram_peak=%s baseline=%s failure=%s\n" % (rc, res["seconds"], res["vram_peak_mib"],
                                                                                  res["vram_baseline_mib"], res["failure"]))
            f.write("--- stdout\n" + (out or "") + "\n--- stderr\n" + (err or "")[-20000:] + "\n")
    return res


# ------------------------------------------------------------------------------------------------ llama-bench
def bench_argv(args):
    """Placement args in the CLI form (llama-fit-params, llama-server: -ot 'a=CPU,b=CPU') -> llama-bench's form.
    llama-bench reads ',' in -ot as a separator between test configurations and ';' between the overrides of one, so
    the CLI form would run one test per pattern, the first with a single override. The CLI splits -ot on ',' too,
    so its patterns hold no comma and the swap keeps their meaning."""
    out, a = [], [str(x) for x in args]
    for i, x in enumerate(a):
        out.append(x.replace(",", ";") if i and a[i - 1] in ("-ot", "--override-tensor") else x)
    return out


def llama_bench(bin_dir, model, args, env=None, timeout=1800, log_path=None, reuse=True):
    """Run llama-bench with -o jsonl; returns (rows, run_record). rows: one dict per test with avg_ts / stddev_ts.
    Every test is stored in the measurement store (opt.store); a stored match is reused unless reuse=False (repeats
    that measure drift or compare files run again)."""
    from . import store
    if reuse:
        found = store.bench_lookup(bin_dir, model, args, env)
        if found:
            log("reusing %d stored measurement(s) for %s %s" % (len(found), os.path.basename(model), " ".join(str(a) for a in args)))
            return store.bench_from_store(found)
    mach = store.machine() if store.enabled() else None
    # the store keys the CLI form (the placement as llama.cpp's fit and llama-server write it); llama-bench gets its own
    cmd = [os.path.join(bin_dir, "llama-bench"), "-m", model, "-o", "jsonl"] + bench_argv(args)
    rec = run_measured(cmd, env=env, timeout=timeout, log_path=log_path)
    rows = []
    for line in (rec["stdout"] or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    # a crash after some tests still yields the rows that finished
    if rec["rc"] != 0 and rows:
        rec["partial"] = True
    rec["store_ids"] = [r["id"] for r in store.bench_record(bin_dir, model, args, env, rows, rec, log_path, mach=mach)]
    return rows, rec


def batched_bench(bin_dir, model, args, npp, ntg, npl, ctx, env=None, timeout=7200, log_path=None):
    """Run llama-batched-bench (JSONL): per (prompt, gen, parallel) one prefill of `prompt` tokens per sequence, then
    `gen` decoded tokens per sequence, timed separately. One pass, no repetitions. Unlike llama-bench -d it keeps no
    copy of the context state, so a long-context point keeps its RAM for the weights. A unified KV buffer (-kvu) lets
    one sequence use the whole context. Returns (rows, run_record); every row goes to the measurement store."""
    from . import store
    argv = ["-c", str(ctx), "-kvu", "--output-format", "jsonl", "-npp", ",".join(str(x) for x in npp),
            "-ntg", ",".join(str(x) for x in ntg), "-npl", ",".join(str(x) for x in npl)] + [str(a) for a in args]
    cmd = [os.path.join(bin_dir, "llama-batched-bench"), "-m", model] + argv
    rec = run_measured(cmd, env=env, timeout=timeout, log_path=log_path)
    rows = []
    for line in (rec["stdout"] or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    ids = []
    for r in rows:
        e = store.event(None, bin_dir, model, argv, env,
                        {"tool": "llama-batched-bench", "test": "pp%d+tg%d" % (r.get("pp", 0), r.get("tg", 0)),
                         "parallel": r.get("pl"), "depth": r.get("pp"), "reps": 1},
                        {"mean": r.get("speed_tg"), "unit": "tok/s", "speed_pp": r.get("speed_pp"), "speed_tg": r.get("speed_tg"),
                         "t_pp": r.get("t_pp"), "t_tg": r.get("t_tg"), "n_kv": r.get("n_kv")},
                        {"vram_peak_mib": rec.get("vram_peak_mib"), "rss_peak_mib": rec.get("rss_peak_mib")},
                        ok=rec["rc"] == 0, failure=rec["failure"], log_path=log_path)
        if e:
            ids.append(e["id"])
    rec["store_ids"] = ids
    return rows, rec


def bench_summary(rows):
    out = []
    for r in rows:
        kind = "pp" if r.get("n_prompt") and not r.get("n_gen") else ("tg" if r.get("n_gen") and not r.get("n_prompt") else "pg")
        out.append({"test": "%s%d" % (kind, r.get("n_prompt") or r.get("n_gen") or 0), "depth": r.get("n_depth", 0),
                    "tok_s": round(r.get("avg_ts", 0), 2), "stddev": round(r.get("stddev_ts", 0), 2),
                    "n_ubatch": r.get("n_ubatch"), "n_threads": r.get("n_threads"), "type_k": r.get("type_k"),
                    "type_v": r.get("type_v"), "n_gpu_layers": r.get("n_gpu_layers"), "flash_attn": r.get("flash_attn"),
                    "build_commit": r.get("build_commit")})
    return out


# ------------------------------------------------------------------------------------------------ test-backend-ops
def backend_ops(bin_dir, ops, params_regex=None, mode="test", backend="CUDA0", timeout=3600, log_path=None):
    cmd = [os.path.join(bin_dir, "test-backend-ops"), mode, "-b", backend, "-o", ",".join(ops)]
    if params_regex:
        cmd += ["-p", params_regex]
    from . import store
    mach = store.machine() if store.enabled() else None
    rec = run_measured(cmd, timeout=timeout, log_path=log_path)
    txt = (rec["stdout"] or "") + (rec["stderr"] or "")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    passed = [(int(a), int(b)) for a, b in re.findall(r"(\d+)/(\d+) tests passed", clean)]
    fails = re.findall(r"^\s*(\S+\(.*\)):\s*FAIL", clean, re.M)
    unsupported = len(re.findall(r"not supported", clean))
    perf = []
    if mode == "perf":
        for m in re.finditer(r"^\s*(\S+\(.*?\)):\s+(\d+) runs -\s+([\d.]+) us/run.*?([\d.]+) (GFLOPS|TFLOPS|GB/s)", clean, re.M):
            v = float(m.group(4)) * (1000 if m.group(5) == "TFLOPS" else 1)
            perf.append({"case": m.group(1), "us_per_run": float(m.group(3)), "rate": v, "unit": "GB/s" if m.group(5) == "GB/s" else "GFLOPS"})
    out = {"cmd": cmd, "rc": rec["rc"], "passed": sum(a for a, b in passed), "total": sum(b for a, b in passed),
           "failures": fails[:50], "not_supported_lines": unsupported, "perf": perf, "seconds": rec["seconds"],
           "ok": rec["rc"] == 0 and not fails and all(a == b for a, b in passed)}
    if store.enabled():
        r = store.base_record(None, bin_dir, None, cmd[1:], {}, {"tool": "test-backend-ops", "test": mode, "ops": list(ops),
                              "params_regex": params_regex, "backend": backend}, log_path=log_path, mach=mach)
        r["results"] = {"passed": out["passed"], "total": out["total"], "failures": out["failures"], "perf": perf,
                        "unit": "us/run" if mode == "perf" else "tests", "seconds": rec["seconds"]}
        r["resources"] = {"vram_peak_mib": rec.get("vram_peak_mib"), "vram_baseline_mib": rec.get("vram_baseline_mib")}
        r["outcome"] = {"ok": out["ok"], "failure": rec.get("failure"), "error": None if out["ok"] else (fails[:5] or rec.get("failure"))}
        store.append(r)
    return out


# ------------------------------------------------------------------------------------------------ llama-server
class Server:
    """llama-server on a local port, one at a time. Use as a context manager; .ready() waits for /health."""

    def __init__(self, bin_dir, args, env=None, port=18089, log_path=None):
        self.cmd = [os.path.join(bin_dir, "llama-server"), "--host", "127.0.0.1", "--port", str(port)] + [str(a) for a in args]
        self.env, self.port, self.log_path = env or {}, port, log_path
        self.p, self.vs, self.logf = None, None, None
        self.failure = None

    def __enter__(self):
        env2 = run_env(self.env, os.path.dirname(self.cmd[0]))
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            self.logf = open(self.log_path, "w")
            self.logf.write("$ " + " ".join("%s=%s" % kv for kv in self.env.items()) + " " + " ".join(self.cmd) + "\n")
            self.logf.flush()
        self.vs = VramSampler().__enter__()
        self.p = subprocess.Popen(self.cmd, stdout=self.logf or subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env2,
                                  start_new_session=True)
        return self

    def __exit__(self, *a):
        if self.p and self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait()
        if self.vs:
            self.vs.__exit__()
        if self.logf:
            self.logf.close()

    def url(self, path):
        return "http://127.0.0.1:%d%s" % (self.port, path)

    def ready(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                self.failure = "exited rc=%s" % self.p.returncode
                return False
            try:
                with urllib.request.urlopen(self.url("/health"), timeout=5) as r:
                    if r.status == 200:
                        return True
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(1.0)
        self.failure = "timeout waiting for /health"
        return False

    def post(self, path, body, timeout=900):
        req = urllib.request.Request(self.url(path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def wait_exit(self, timeout=30):
        """After a failed request: give a crashing server time to exit (llama.cpp's crash handler first tries to
        attach a debugger for a backtrace, so the process outlives the failed request by seconds). True when it exited."""
        if self.p is None:
            return True
        try:
            self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    def log_tail(self, n=4000):
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, errors="replace") as f:
                return f.read()[-n:]
        except OSError:
            return ""
