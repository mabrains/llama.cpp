#!/usr/bin/env python3
"""Build catalog/models.json from a fit-study inputs file and a gated/licence check file (both JSON, given as paths).

Keeps Hugging Face facts only: repo ids (`hf_repo`, GGUF repos), architecture, native context, licence and gated flag.
Everything else in the inputs is dropped (ranks, sections, variant names, notes and any field that did not come from
Hugging Face). Gated repos keep only their id and the gated flag. Every stored fact sits under "cache" with the date
it was read: the optimizer re-fetches them from Hugging Face before using them.

  python3 -I tools/optimizer/catalog/build_catalog.py INPUTS.json GATED.json --date YYYY-MM-DD [--repo-key KEY] > models.json
"""
import argparse
import json
import sys

KEEP_FROM_INPUTS = ("arch", "native_ctx", "n_layer", "n_expert", "n_expert_used")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("gated")
    ap.add_argument("--date", required=True, help="date the facts were read from Hugging Face")
    ap.add_argument("--repo-key", default="hf_repo", help="key holding the base repo id in the inputs file")
    a = ap.parse_args()
    inp = json.load(open(a.inputs))
    gated = json.load(open(a.gated))
    out = []
    for m in inp["models"]:
        repo = m.get(a.repo_key)
        if not repo:
            continue
        g = gated.get(repo) or {}
        rec = {"hf_repo": repo}
        if g.get("gated"):
            rec["cache"] = {"gated": g.get("gated"), "read": a.date}
            out.append(rec)
            continue
        repos = sorted(set(m.get("gguf_repos") or []))
        rec["gguf_repos"] = repos
        cache = {k: m.get(k) for k in KEEP_FROM_INPUTS if m.get(k) is not None}
        cache["license"] = g.get("license")
        cache["gated"] = bool(g.get("gated"))
        cache["gguf_quant_files"] = {r: len(v) for r, v in (m.get("quants_all") or {}).items()}
        cache["gguf_licenses"] = {r: (gated.get(r) or {}).get("license") for r in repos}
        cache["read"] = a.date
        rec["cache"] = cache
        out.append(rec)
    json.dump({"about": "Starting list of Hugging Face model ids. Facts under 'cache' were read on the given date and are "
                        "re-checked live by the optimizer before use.", "models": sorted(out, key=lambda r: r["hf_repo"].lower())},
              sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
