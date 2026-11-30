"""--redact: a machine profile without hostname, user and group names, paths and device UUIDs.

Identifying keys are dropped; every remaining string has the user name, host name, home directory and absolute
paths replaced. The result is checked: if any of those values is still present anywhere, redaction fails loudly.
"""
import getpass
import json
import os
import re
import socket

DROP_KEYS = {"hostname", "user", "groups", "uid", "gid", "uuid", "serial", "serial_number", "machine_id", "board_serial",
             "DEVICE_UUID", "DEVICE_LUID", "argv", "mac", "mac_address", "board_name", "bios_version", "bios_date"}
UUID_RE = re.compile(r"\b(?:GPU-)?[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}\b|\b[0-9a-f]{32}\b")
PATH_RE = re.compile(r"(?<![\w.])/(?:home|Users|root|tmp|mnt|media|srv|opt|data)/[^\s\"',;:)]*")


def _identities():
    ids = set()
    try:
        ids.add(getpass.getuser())
    except Exception:  # noqa: BLE001
        pass
    for h in (socket.gethostname(), socket.getfqdn()):
        if h:
            ids.add(h)
            ids.add(h.split(".")[0])
    ids.add(os.path.expanduser("~"))
    return {i for i in ids if i and len(i) >= 3}


def _scrub(s, ids):
    s = PATH_RE.sub("<path>", s)
    s = UUID_RE.sub("<uuid>", s)
    for i in sorted(ids, key=len, reverse=True):
        s = s.replace(i, "<redacted>")
    return s


def redact(obj, ids=None):
    ids = ids or _identities()

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items() if k not in DROP_KEYS}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str):
            return _scrub(x, ids)
        return x
    out = walk(obj)
    txt = json.dumps(out)
    left = [i for i in ids if i in txt]
    if left or UUID_RE.search(txt):
        raise SystemExit("redaction incomplete: identifying values remain (%d)" % (len(left) + bool(UUID_RE.search(txt))))
    out["redacted"] = True
    return out
