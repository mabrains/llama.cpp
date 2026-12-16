"""Redact a bundle folder in place: JSON, JSON Lines and text files, using opt/redact.py.

usage: python3 -I redact_bundle.py <folder>

Extra identities to remove (names that this machine's own lookups can't know, e.g. the account on a build host) come
from the environment variable REDACT_EXTRA, a comma-separated list. After the pass the folder is scanned: any
identity, home path or UUID that is still present is a failure (exit 1).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from opt import redact  # noqa: E402

HOME_RE = re.compile(r"/home/|/Users/")


def identities():
    ids = set(redact._identities())
    for x in os.environ.get("REDACT_EXTRA", "").split(","):
        if len(x.strip()) >= 3:
            ids.add(x.strip())
    return ids


def redact_text(text, ids):
    return redact._scrub(text, ids)


def redact_file(path, ids):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    out = None
    if path.endswith(".json"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                out = json.dumps(redact.redact(obj, ids), indent=1)
        except ValueError:
            pass
    elif path.endswith(".jsonl"):
        lines = []
        for ln in text.splitlines():
            try:
                obj = json.loads(ln)
            except ValueError:
                lines.append(redact_text(ln, ids))
                continue
            lines.append(json.dumps(redact.redact(obj, ids)) if isinstance(obj, dict) else redact_text(ln, ids))
        out = "\n".join(lines) + "\n"
    if out is None:
        out = redact_text(text, ids)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)


def leftovers(folder, ids):
    bad = []
    for root, _dirs, files in os.walk(folder):
        for n in files:
            p = os.path.join(root, n)
            with open(p, encoding="utf-8", errors="replace") as f:
                t = f.read()
            if HOME_RE.search(t) or redact.UUID_RE.search(t) or any(i in t for i in ids) or any(i in n for i in ids):
                bad.append(p)
    return bad


def main(folder):
    ids = identities()
    for root, _dirs, files in os.walk(folder):
        for n in files:
            redact_file(os.path.join(root, n), ids)
    bad = leftovers(folder, ids)
    for p in bad:
        print("redaction incomplete: " + os.path.relpath(p, folder), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
