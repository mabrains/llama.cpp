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


if __name__ == "__main__":
    unittest.main()
