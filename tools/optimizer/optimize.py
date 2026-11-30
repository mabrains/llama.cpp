#!/usr/bin/env python3
"""llama.cpp optimizer: detect the machine, analyse models on Hugging Face or on disk, tune the build options and
the run settings on this machine, and write the build configuration, a model-keyed switch table and llama-server
presets. Interactive by default; --batch takes everything from --config and flags.

  python3 -I tools/optimizer/optimize.py --work-dir W all                       # the whole flow, interactive
  python3 -I tools/optimizer/optimize.py --work-dir W --batch --config c.json all
  python3 -I tools/optimizer/optimize.py --work-dir W detect --measure quick --redact W/profile.redacted.json
  python3 -I tools/optimizer/optimize.py --work-dir W models                     # HF / local specs and variants
  python3 -I tools/optimizer/optimize.py --work-dir W build-options              # options, coverage, candidates
  python3 -I tools/optimizer/optimize.py --work-dir W build-variants             # build the candidates
  python3 -I tools/optimizer/optimize.py --work-dir W tune-build                 # measure them, write build.json
  python3 -I tools/optimizer/optimize.py --work-dir W tune-run                   # configurations per model
  python3 -I tools/optimizer/optimize.py --work-dir W presets                    # questionnaire, INI, switch table
  python3 -I tools/optimizer/optimize.py --work-dir W router-test                # one server, models swapped

The work directory holds machine profiles, caches, logs, tune results and generated files. It must stay outside the
source tree (profiles carry host and user names); the tool refuses a work dir inside the tree.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from opt import common, config, quiet, steps  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", help="work directory (default: $LLAMA_OPTIMIZER_HOME or the user cache dir)")
    ap.add_argument("--config", help="JSON config file (see opt/config.py for every key)")
    ap.add_argument("--batch", action="store_true", help="no questions: answers come from --config and flags")
    ap.add_argument("--answers", help="file with one answer per line (simulated interactive session)")
    ap.add_argument("--transcript", help="append every question and answer to this file")
    ap.add_argument("--ignore-load", action="store_true", help="measure even if the machine is busy; results are tagged")
    ap.add_argument("--allow-in-tree", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("detect", help="hardware detection and measurements")
    d.add_argument("--measure", choices=["none", "quick", "full"], default="quick")
    d.add_argument("--ssd-file", help="large file on the model storage path for the cold-read test")
    d.add_argument("--redact", help="also write a profile without host/user names, paths and UUIDs to this path")
    sub.add_parser("quiet", help="show the quiet-machine check and exit")
    m = sub.add_parser("models", help="specs and variants analysis (Hugging Face and local)")
    m.add_argument("entries", nargs="*", help="repo ids, collection URLs, org:<name>, search:<text>, local paths")
    m.add_argument("--defer-fit", action="store_true", help="HF analysis only; run the GPU dry runs later with --refit")
    m.add_argument("--refit", action="store_true", help="compute the deferred fit rows (dry runs) of the last analysis")
    bo = sub.add_parser("build-options", help="scan the build options; coverage and speed candidates for the targets")
    bv = sub.add_parser("build-variants", help="build the candidate variants")
    bv.add_argument("--only", nargs="*")
    tb = sub.add_parser("tune-build", help="measure the variants on the targets and choose the build")
    tb.add_argument("--ref-bin", help="bin dir of the reference build (default: the base variant)")
    sub.add_parser("build-union", help="Output 1: one build for all targets (coverage + measured speed options + switch table)")
    sub.add_parser("rebuild-table", help="incremental rebuild of the union build after the switch table changed")
    sub.add_parser("decide", help="recompute the build-option decision from the saved measurements")
    sub.add_parser("cleanup-builds", help="delete the build dirs of variants that lost (measurements are kept)")
    ph = sub.add_parser("phantoms", help="phantom files of the recommended variants that are not downloaded")
    ph.add_argument("--dir", required=True, help="where to write them (local disk; each costs the model size)")
    mv = sub.add_parser("measure-variants", help="phantom measurement of chosen variants (VRAM-only or spill placement); "
                                                 "calibrates the estimator, then run models --refit")
    mv.add_argument("--variants", help="comma-separated '<base or repo>:<quant>' (default: config measure_variants)")
    tr = sub.add_parser("tune-run", help="measure run configurations per target model")
    tr.add_argument("--stages", default="A,S,C,D,V,R", help="stages to run (A needs the rest of the record; e.g. C,R re-runs those; G recomputes the drafting agreement from saved outputs)")
    pr = sub.add_parser("presets", help="questionnaire, preset INI, model tune table, request recipes")
    rt = sub.add_parser("router-test", help="one llama-server in router mode, swapping models")
    rc = sub.add_parser("recommend", help="joint recommendation per base model (variant + build + presets)")
    vp = sub.add_parser("validate-phantom", help="phantom vs real speed on downloaded models")
    ht = sub.add_parser("hook-test", help="check that the union build's model-keyed hook picks each model's entry")
    vb = sub.add_parser("verify-build", help="correctness gate: upstream op tests for the targets' ops on a build")
    vb.add_argument("--variant", default="union")
    sub.add_parser("report", help="render the outputs as markdown (work dir report.md)")
    sub.add_parser("all", help="the whole flow")
    for p in (bo, tb, tr, pr, rt, rc, vp, ht, vb):
        p.add_argument("--target", action="append", default=[], help="name=path of a local model (repeatable)")
        p.add_argument("--with-phantoms", action="store_true", help="add the phantom targets of the recommended variants")
    args = ap.parse_args()
    common.VERBOSE[0] = 0 if args.quiet else 1
    work = common.resolve_work_dir(args.work_dir, args.allow_in_tree)
    cfg = config.load(args.config, {"ignore_load": True if args.ignore_load else None})
    quiet.THRESHOLDS.update(cfg.get("quiet") or {})
    answers = open(args.answers).read().splitlines() if args.answers else None
    ui = common.UI(not args.batch, answers=answers, transcript=args.transcript)
    s = steps.Session(work, cfg, ui)
    cmd = args.cmd or "all"
    if cmd == "quiet":
        snap = quiet.snapshot()
        cq, gf, reasons = quiet.assess(snap, cfg.get("quiet"))
        print("cpu quiet: %s, gpu free: %s" % (cq, gf))
        for r in reasons:
            print("  -", r)
        return
    if cmd == "detect":
        steps.step_detect(s, args.measure, args.ssd_file, args.redact)
        return
    targets = steps.resolve_targets(s, getattr(args, "target", []), getattr(args, "with_phantoms", False))
    if cmd == "models":
        from opt import modelsflow
        if args.refit:
            modelsflow.refit(s)
        else:
            s.cfg["defer_fit"] = args.defer_fit
            modelsflow.analyse(s, args.entries)
        return
    if cmd == "build-options":
        steps.step_build_options(s, targets)
        return
    if cmd == "build-variants":
        steps.step_build_variants(s, args.only)
        return
    if cmd == "tune-build":
        steps.step_tune_build(s, targets, args.ref_bin)
        return
    if cmd == "build-union":
        steps.step_build_union(s)
        return
    if cmd == "rebuild-table":
        steps.step_rebuild_table(s)
        return
    if cmd == "report":
        from opt import report
        print(report.render(s))
        return
    if cmd == "measure-variants":
        from opt import modelsflow
        modelsflow.measure_variants(s, [x.strip() for x in (args.variants or "").split(",") if x.strip()])
        return
    if cmd == "phantoms":
        from opt import modelsflow
        for t in modelsflow.make_phantoms(s, args.dir):
            print(t["name"], t["path"])
        return
    if cmd == "verify-build":
        steps.step_verify_build(s, targets, args.variant)
        return
    if cmd == "cleanup-builds":
        steps.step_cleanup_builds(s)
        return
    if cmd == "decide":
        steps.step_decide(s)
        return
    from opt import flow
    if cmd == "tune-run":
        flow.step_tune_run(s, targets, tuple(x.strip() for x in args.stages.split(",") if x.strip()))
    elif cmd == "presets":
        flow.step_presets(s, targets)
    elif cmd == "router-test":
        flow.step_router_test(s, targets)
    elif cmd == "recommend":
        flow.step_recommend(s)
    elif cmd == "hook-test":
        flow.step_hook_test(s, targets)
    elif cmd == "validate-phantom":
        flow.step_validate_phantom(s, targets)
    elif cmd == "all":
        flow.step_all(s)


if __name__ == "__main__":
    main()
