#!/usr/bin/env python3
"""Steps 1-4 of the push gate as one unattended command that writes gate.json.

  run_gate.py --on ON_BUILD --off OFF_BUILD --base REV --ops OP,OP --targets-args FILE --out gate.json [--skip-build]

Checks, each a subprocess with its own log next to gate.json (the log path is in the record):
  unit tests, check_ext_off.py (against the OFF build), lint.sh --base REV, test-backend-ops (correctness mode,
  CUDA0) once per op on the ON build, optimize.py hook-test and optimize.py check-load on the ON build.
It never builds, installs, pushes or deletes anything; --skip-build is accepted for scripts that pass it and
changes nothing. A check that cannot start or times out is recorded as failed (the JSON is always written).
Exit 0 when all_ok, 1 otherwise, 2 on a usage error.

--targets-args FILE holds `--target name=path` arguments (shell quoting allowed) for hook-test and check-load.
gate.json: {"on", "off", "base", "checks": [{"name", "ok", "log", "summary"}], "all_ok", "at"}
"""
import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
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


def record(name, argv, log, judge, env=None, cwd=None, timeout=None):
    """Run argv, write its output to log, return a gate record. Never raises."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)
        out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
        ok, summary = judge(r.returncode, out)
    except subprocess.TimeoutExpired:
        out, ok, summary = "", False, "timed out after %s s" % timeout
    except (OSError, ValueError) as e:
        out, ok, summary = "", False, "could not run %s: %s" % (argv[0], e)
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
        checks.append(record("ext-off check", argv, log("ext-off check"), judge_exit, cwd=ROOT, timeout=a.timeout))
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
    for sub in ("hook-test", "check-load"):
        name = "optimize.py " + sub
        if targets is None:
            checks.append(failed(name, log(name), terr))
        else:
            checks.append(record(name, py + [opt, "--work-dir", work, sub, "--bin-dir", on_bin] + targets,
                                 log(name), judge_exit, cwd=ROOT, timeout=a.timeout))
    res = {"on": a.on, "off": a.off, "base": a.base, "checks": checks, "all_ok": all(c["ok"] for c in checks),
           "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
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
    p.add_argument("--work-dir", help="optimizer work dir for hook-test/check-load (default: gate_work/ next to --out)")
    p.add_argument("--timeout", type=int, default=7200, help="seconds allowed per check (default 7200)")
    a = p.parse_args(argv)
    res = run_gate(a)
    for c in res["checks"]:
        print("%-4s %-28s %s" % ("ok" if c["ok"] else "FAIL", c["name"], c["summary"]))
    print("gate: %s -> %s" % ("all ok" if res["all_ok"] else "FAILED", a.out))
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
