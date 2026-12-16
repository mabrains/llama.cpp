#!/usr/bin/env python3
"""Steps 1-4 of the push gate as one unattended command that writes gate.json.

  run_gate.py --on ON_BUILD --off OFF_BUILD --base REV --ops OP,OP --targets-args FILE --out gate.json [--skip-build]
              [--config FILE] [--ignore-load]

Checks, each a subprocess with its own log next to gate.json (the log path is in the record):
  unit tests, check_ext_off.py (against the OFF build), lint.sh --base REV, test-backend-ops (correctness mode,
  CUDA0) once per op on the ON build, optimize.py hook-test and optimize.py check-load on the ON build.
It never builds, installs, pushes or deletes anything; --skip-build is accepted for scripts that pass it and
changes nothing. A check that cannot start or times out is recorded as failed (the JSON is always written).
Exit 0 when all_ok, 1 otherwise, 2 on a usage error.

--targets-args FILE holds `--target name=path` arguments (shell quoting allowed; at least one) for hook-test and
check-load. They run in --work-dir, which must be an existing optimizer session (session.json present): hook-test
compares what the hook matched with the session's tune table, so a fresh work dir (--fresh-work-dir, only for a
smoke run of this script) cannot prove the hook. hook-test and check-load exit 0 whatever happens, so they are judged
from hook_test.json and load_check.json (at least one model checked; every model ok).
--config FILE is passed as optimize.py's global --config to hook-test and check-load (the optimizer's JSON config, e.g.
with this machine's paths). --ignore-load is passed as optimize.py's global --ignore-load to those two steps (they
otherwise wait for a quiet machine and fail when it stays busy); a run that used it is tagged "ignore_load": true in
gate.json and in the two steps' records, so it is visibly not a quiet-machine run.
Each check runs in its own process group; on a timeout or Ctrl-C the whole group is killed (llama-server too).
gate.json: {"on", "off", "base", "checks": [{"name", "ok", "log", "summary"[, "ignore_load"]}], "all_ok", "at"
            [, "config", "ignore_load"]}
"""
import argparse
import datetime
import json
import os
import re
import shlex
import signal
import subprocess
import time
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OPT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(OPT_DIR))
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text):
    return ANSI.sub("", text)


def last_line(text, n=1):
    lines = [x.strip() for x in strip_ansi(text).splitlines() if x.strip()]
    return " | ".join(lines[-n:]) if lines else "no output"


def judge_exit(rc, out):
    if rc == 0:
        return True, "exit 0: " + last_line(out)
    return False, "exit %d: %s" % (rc, last_line(out))


def judge_unit(rc, out):
    m = re.search(r"Ran (\d+) tests?", out)
    n = m.group(1) if m else "?"
    tail = last_line(out)
    if rc == 0 and m and re.search(r"^OK", out, re.M):
        return True, "%s tests, %s" % (n, tail)
    fails = re.findall(r"^(?:FAIL|ERROR): (.+)$", out, re.M)
    return False, "exit %d, %s tests, %s%s" % (rc, n, tail, (", first: " + fails[0]) if fails else "")


def judge_ext_off(rc, out):
    ok, summary = judge_exit(rc, out)
    m = re.search(r"checked (\d+) files", out)
    if ok and m and int(m.group(1)) == 0:
        return False, "nothing checked: " + last_line(out)
    return ok, summary


def read_result(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), None
    except (OSError, ValueError) as e:
        return None, "result file %s unreadable: %s" % (path, e)


def judge_load(rc, out, path, tag):
    """check-load: this run's models (key ends with @tag) must be at least one and all ok."""
    if rc != 0:
        return False, "exit %d: %s" % (rc, last_line(out))
    data, err = read_result(path)
    if err:
        return False, err
    models = {k: v for k, v in (data.get("models") or {}).items() if k.endswith("@" + tag)}
    if not models:
        return False, "no model checked (no entry tagged %s in %s)" % (tag, path)
    bad = []
    for name, m in sorted(models.items()):
        for c in m.get("checks") or []:
            if not c.get("ok"):
                bad.append("%s %s: %s" % (name, c.get("check"), c.get("error")))
        if not m.get("checks"):
            bad.append("%s: no checks ran" % name)
    if bad:
        return False, "%d failed: %s" % (len(bad), "; ".join(bad)[:600])
    return True, "%d models, every check ok" % len(models)


def judge_hook(rc, out, path):
    """hook-test: at least one model; each ready, equal fingerprints, right entry, request answered; at least one
    model with an expected tune entry (else the hook was not exercised)."""
    if rc != 0:
        return False, "exit %d: %s" % (rc, last_line(out))
    data, err = read_result(path)
    if err:
        return False, err
    models = data.get("models") or {}
    if not models:
        return False, "no model checked"
    bad, expected = [], 0
    for name, m in sorted(models.items()):
        why = []
        if not m.get("ready"):
            why.append("ready: false")
        if not m.get("fingerprints_equal"):
            why.append("fingerprints_equal: false")
        if not m.get("picked_right_entry"):
            why.append("picked_right_entry: false (matched %s, expected %s)" % (m.get("matched"), m.get("expected")))
        if m.get("request_error") or not m.get("request_tps"):
            why.append("request failed: %s" % (m.get("request_error") or "no timings"))
        if m.get("expected") is not None:
            expected += 1
        if why:
            bad.append("%s: %s" % (name, ", ".join(why)))
    if bad:
        return False, "; ".join(bad)[:600]
    if expected == 0:
        return False, "trivial: no target has an entry in the tune table, so the hook was not exercised"
    return True, "%d models, %d with an expected tune entry, all matched" % (len(models), expected)


def judge_lint(rc, out):
    if rc == 0 and "lint: all steps passed" in out:
        return True, "lint: all steps passed"
    return False, "exit %d: %s" % (rc, last_line(out, 2))


def judge_ops(rc, out):
    text = strip_ansi(out)
    m = re.findall(r"(\d+)/(\d+) tests passed", text)
    backend_ok = "Backend CUDA0: OK" in text
    if m:
        passed, total = int(m[-1][0]), int(m[-1][1])
        if rc == 0 and backend_ok and passed == total and total > 0:
            return True, "%d/%d tests passed, Backend CUDA0: OK" % (passed, total)
        return False, "exit %d: %d/%d tests passed, backend ok: %s" % (rc, passed, total, backend_ok)
    return False, "exit %d: no 'N/N tests passed' line; %s" % (rc, last_line(text))


def descendants(pid):
    """All descendants of pid, from the ppid links in /proc/*/stat (a snapshot; sessions and groups are ignored, so a
    server that started its own session is found too)."""
    kids = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name, "rb") as f:
                stat = f.read()
            ppid = int(stat[stat.rindex(b")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    found, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in found:
                found.append(k)
                todo.append(k)
    return found


def _signal_all(pids, group, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except OSError:
            pass
    try:
        os.killpg(group, sig)
    except OSError:
        pass


def kill_tree(proc, grace=3.0):
    """SIGTERM, then after a grace period SIGKILL, the child, its process group and every descendant found before the
    first signal (llama-server runs in its own session, so the group alone misses it)."""
    pids = [proc.pid] + descendants(proc.pid)
    _signal_all(pids, proc.pid, signal.SIGTERM)
    end = time.time() + grace
    while time.time() < end and any(os.path.exists("/proc/%d" % p) and not _zombie(p) for p in pids):
        time.sleep(0.1)
    _signal_all(pids + descendants(proc.pid), proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _zombie(pid):
    try:
        with open("/proc/%d/stat" % pid, "rb") as f:
            stat = f.read()
        return stat[stat.rindex(b")") + 2:][:1] == b"Z"
    except (OSError, ValueError):
        return True


def run_group(argv, env=None, cwd=None, timeout=None):
    """Run argv in its own process group; returns (rc, output). Raises TimeoutExpired after killing the group."""
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass  # an orphan outside the tree still holds the pipe: do not wait for it
        raise
    except BaseException:
        kill_tree(proc)
        raise
    # a finished child may have left a grandchild behind (a server it started): clean it too
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    return proc.returncode, out or ""


def record(name, argv, log, judge, env=None, cwd=None, timeout=None):
    """Run argv, write its output to log, return a gate record. Never raises (except KeyboardInterrupt)."""
    try:
        rc, out = run_group(argv, env=env, cwd=cwd, timeout=timeout)
        ok, summary = judge(rc, out)
    except subprocess.TimeoutExpired:
        out, ok, summary = "", False, "timed out after %s s (process tree killed)" % timeout
    except (OSError, ValueError) as e:
        out, ok, summary = "", False, "could not run %s: %s" % (argv[0], e)
    except Exception as e:  # noqa: BLE001  a judge bug must not lose the other results
        out, ok, summary = "", False, "judging failed: %s: %s" % (type(e).__name__, e)
    try:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            f.write("$ %s\n\n%s\n" % (" ".join(shlex.quote(a) for a in argv), out))
    except OSError as e:
        summary += " (log not written: %s)" % e
    return {"name": name, "ok": bool(ok), "log": log, "summary": summary}


def failed(name, log, why):
    return {"name": name, "ok": False, "log": log, "summary": why}


def read_targets(path):
    with open(path, encoding="utf-8") as f:
        return shlex.split(f.read())


def run_gate(a):
    out = os.path.abspath(a.out)
    logs = os.path.join(os.path.dirname(out), "gate_logs")
    work = a.work_dir or os.path.join(os.path.dirname(out), "gate_work")
    py = ["python3", "-I"]
    opt = os.path.join(OPT_DIR, "optimize.py")
    on_bin = os.path.join(a.on, "bin")
    checks = []

    def log(name):
        return os.path.join(logs, re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".log")

    checks.append(record("unit tests", py + ["-W", "error::ResourceWarning", os.path.join(HERE, "test_optimizer.py")],
                         log("unit tests"), judge_unit, cwd=ROOT, timeout=a.timeout))
    if os.path.isdir(a.off):
        scratch = os.path.join(os.path.dirname(out), "ext_off_scratch")
        argv = py + [os.path.join(HERE, "check_ext_off.py"), "--base", a.base, "--build-dir", a.off, "--scratch", scratch]
        checks.append(record("ext-off check", argv, log("ext-off check"), judge_ext_off, cwd=ROOT, timeout=a.timeout))
    else:
        checks.append(failed("ext-off check", log("ext-off check"), "OFF build dir not found: %s" % a.off))
    checks.append(record("lint", ["bash", os.path.join(HERE, "lint.sh"), "--base", a.base], log("lint"), judge_lint,
                         cwd=ROOT, timeout=a.timeout))
    tbo = os.path.join(on_bin, "test-backend-ops")
    for op in [x.strip() for x in a.ops.split(",") if x.strip()]:
        name = "test-backend-ops " + op
        if os.access(tbo, os.X_OK):
            checks.append(record(name, [tbo, "test", "-b", "CUDA0", "-o", op], log(name), judge_ops,
                                 env=dict(os.environ, NO_COLOR="1"), timeout=a.timeout))
        else:
            checks.append(failed(name, log(name), "test-backend-ops not found or not executable: %s" % tbo))
    try:
        targets = read_targets(a.targets_args)
    except (OSError, ValueError) as e:
        targets, terr = None, "targets file unreadable: %s" % e
    tag = "gate-" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    hook_json = os.path.join(work, "hook_test.json")
    load_json = os.path.join(work, "load_check.json")
    if targets is not None and "--target" not in targets:
        targets, terr = None, "targets file holds no --target argument"
    config = getattr(a, "config", None)
    ignore_load = bool(getattr(a, "ignore_load", False))
    # optimize.py's global options come before the subcommand
    global_opts = (["--config", os.path.abspath(config)] if config else []) + (["--ignore-load"] if ignore_load else [])
    for sub in ("hook-test", "check-load"):
        name = "optimize.py " + sub
        if targets is None:
            rec = failed(name, log(name), terr)
            if ignore_load:
                rec["ignore_load"] = True
            checks.append(rec)
            continue
        argv = py + [opt] + global_opts + ["--work-dir", work, sub, "--bin-dir", on_bin]
        if sub == "hook-test":
            try:
                os.remove(hook_json)  # a stale result must not be judged
            except OSError:
                pass
            judge = lambda rc, o: judge_hook(rc, o, hook_json)  # noqa: E731
        else:
            argv += ["--tag", tag]
            judge = lambda rc, o: judge_load(rc, o, load_json, tag)  # noqa: E731
        rec = record(name, argv + targets, log(name), judge, cwd=ROOT, timeout=a.timeout)
        if ignore_load:
            rec["ignore_load"] = True
        checks.append(rec)
    res = {"on": a.on, "off": a.off, "base": a.base, "checks": checks, "all_ok": all(c["ok"] for c in checks),
           "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    if config:
        res["config"] = os.path.abspath(config)
    if ignore_load:
        res["ignore_load"] = True
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--on", required=True, help="build dir of the ext-ON build (its bin/ is tested)")
    p.add_argument("--off", required=True, help="build dir of the ext-OFF build (for check_ext_off.py)")
    p.add_argument("--base", required=True, help="base revision for check_ext_off.py and lint.sh")
    p.add_argument("--ops", required=True, help="comma-separated test-backend-ops operations (-o), run on CUDA0")
    p.add_argument("--targets-args", required=True, help="file with the --target name=path arguments")
    p.add_argument("--out", required=True, help="gate.json path (logs go in gate_logs/ next to it)")
    p.add_argument("--skip-build", action="store_true", help="accepted, no effect: this script never builds")
    p.add_argument("--work-dir", help="an existing optimizer session (session.json present) for hook-test/check-load")
    p.add_argument("--fresh-work-dir", action="store_true",
                   help="use gate_work/ next to --out instead: a fresh session has no tune table, so it cannot prove the hook")
    p.add_argument("--config", help="optimizer JSON config, passed as optimize.py's global --config to hook-test and check-load")
    p.add_argument("--ignore-load", action="store_true",
                   help="pass optimize.py's global --ignore-load to hook-test and check-load (busy machine); recorded in gate.json")
    p.add_argument("--timeout", type=int, default=7200, help="seconds allowed per check (default 7200)")
    a = p.parse_args(argv)
    if not [x for x in a.ops.split(",") if x.strip()]:
        p.error("--ops needs at least one operation")
    if a.fresh_work_dir:
        a.work_dir = None
    elif not a.work_dir or not os.path.isfile(os.path.join(a.work_dir, "session.json")):
        p.error("--work-dir must be an existing optimizer session (session.json present), or pass --fresh-work-dir")
    res = run_gate(a)
    for c in res["checks"]:
        print("%-4s %-28s %s" % ("ok" if c["ok"] else "FAIL", c["name"], c["summary"]))
    print("gate: %s -> %s" % ("all ok" if res["all_ok"] else "FAILED", a.out))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
