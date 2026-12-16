"""Self-test of deploy/run_on_target.sh's redaction: a fake bundle with planted identities comes out clean.

The planted names are made up here; nothing depends on this machine's host or user name.
"""
import json
import os
import re
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "deploy", "run_on_target.sh")

HOST = "zz-testhost-77"
USER = "zzuser77"
HOME = "/home/" + USER
UUID = "GPU-1a2b3c4d-1111-2222-3333-444455556666"


class DeployRedaction(unittest.TestCase):
    def run_redaction(self, folder):
        env = dict(os.environ, REDACT_EXTRA=HOST + "," + USER)
        return subprocess.run(["bash", "-c", 'source "$1"; redact_bundle "$2"', "_", SCRIPT, folder],
                              env=env, capture_output=True, text=True, timeout=60)

    def test_planted_identities_are_removed(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "logs"))
            os.makedirs(os.path.join(d, "store"))
            with open(os.path.join(d, "profile.redacted.json"), "w") as f:
                json.dump({"hostname": HOST, "gpu": {"name": "x", "note": "%s %s" % (UUID, HOME + "/m.gguf")}}, f)
            with open(os.path.join(d, "store", "measurements.jsonl"), "w") as f:
                f.write(json.dumps({"model": HOME + "/models/a.gguf", "who": USER + "@" + HOST, "u": UUID}) + "\n")
            with open(os.path.join(d, "logs", "build.log"), "w") as f:
                f.write("cd %s/src on %s as %s\ndevice %s\n" % (HOME, HOST, USER, UUID))
            r = self.run_redaction(d)
            self.assertEqual(r.returncode, 0, r.stderr)
            text = ""
            for root, _dirs, files in os.walk(d):
                for n in files:
                    with open(os.path.join(root, n)) as f:
                        text += f.read()
            for bad in (HOST, USER, "/home/", UUID):
                self.assertNotIn(bad, text)
            self.assertIsNone(re.search(r"GPU-[0-9a-f-]{8}", text))
            self.assertIn("logs/build.log".split("/")[1], os.listdir(os.path.join(d, "logs")))

    def test_leftover_fails(self):
        # a name that no pass removes (too short for the identity filter is not planted; instead a file name carrying
        # the host name must fail the final scan)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, HOST + ".log"), "w") as f:
                f.write("ok\n")
            r = self.run_redaction(d)
            self.assertEqual(r.returncode, 1)
            self.assertIn("redaction incomplete", r.stderr)


STUB = """import sys
args = sys.argv[1:]
with open(__import__("os").environ["STUB_CALLS"], "a") as f:
    f.write(" ".join(args) + "\\n")
if "detect" in args:
    out = args[args.index("--redact") + 1]
    open(out, "w").write('{"hostname": "%s"}' % "zz-testhost-77")
"""


class DryRun(unittest.TestCase):
    def run_script(self, d, extra):
        stub = os.path.join(d, "stub_optimize.py")
        with open(stub, "w") as f:
            f.write(STUB)
        calls = os.path.join(d, "calls.txt")
        env = dict(os.environ, RUN_ON_TARGET_OPTIMIZE=stub, STUB_CALLS=calls, REDACT_EXTRA=HOST)
        r = subprocess.run(["bash", SCRIPT, "--work", os.path.join(d, "w")] + extra, env=env,
                           capture_output=True, text=True, timeout=120)
        return r, calls

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            r, calls = self.run_script(d, ["--skip-build", "--skip-quiet", "--detect-measure", "none",
                                           "--bin-dir", os.path.join(d, "bin")])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(calls) as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 1, lines)
            self.assertIn("detect --measure none", lines[0])
            for word in ("== quiet == skipped", "== build-options == skipped", "== verify-build == skipped",
                         "== check-load == skipped"):
                self.assertIn(word, r.stdout)
            bundles = [n for n in os.listdir(os.path.join(d, "w", "deploy")) if n.endswith(".tar.gz")]
            self.assertEqual(len(bundles), 1)
            x = os.path.join(d, "x")
            os.makedirs(x)
            subprocess.run(["tar", "xzf", os.path.join(d, "w", "deploy", bundles[0]), "-C", x], check=True)
            text = ""
            for root, _dirs, files in os.walk(x):
                for n in files:
                    with open(os.path.join(root, n)) as f:
                        text += f.read()
            self.assertNotIn(HOST, text)

    def test_skip_build_needs_bin_dir(self):
        with tempfile.TemporaryDirectory() as d:
            r, _ = self.run_script(d, ["--skip-build"])
            self.assertEqual(r.returncode, 2)
            self.assertIn("requires --bin-dir", r.stderr)


if __name__ == "__main__":
    unittest.main()
