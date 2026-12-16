#!/usr/bin/env python3
"""llama.cpp optimizer: detect the machine, analyse models on Hugging Face or on disk, tune the build options and
the run settings on this machine, and write the build configuration, a model-keyed switch table and llama-server
presets. Interactive by default; --batch takes everything from --config and flags.

  python3 -I tools/optimizer/optimize.py --work-dir W all                       # tune-run to presets (kv-bias, KLD, long check), interactive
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
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from opt import common, config, quiet, steps  # noqa: E402
from opt.hf import HFError  # noqa: E402
from opt import pipeline as pipeline_mod  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", help="work directory (default: $LLAMA_OPTIMIZER_HOME or the user cache dir)")
    ap.add_argument("--config", help="JSON config file (see opt/config.py for every key)")
    ap.add_argument("--batch", action="store_true", help="no questions: answers come from --config and flags")
    ap.add_argument("--answers", help="file with one answer per line (simulated interactive session)")
    ap.add_argument("--transcript", help="append every question and answer to this file")
    ap.add_argument("--ignore-load", action="store_true", help="measure even if the machine is busy; results are tagged")
    ap.add_argument("--hf-offline", action="store_true", help="Hugging Face cache only: no request to huggingface.co; "
                    "a missing cache entry is an error (exit 2)")
    ap.add_argument("--allow-in-tree", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("detect", help="hardware detection and measurements")
    d.add_argument("--measure", choices=["none", "quick", "full"], default="quick")
    d.add_argument("--ssd-file", help="large file on the model storage path for the cold-read test")
    d.add_argument("--redact", help="also write a profile without host/user names, paths and UUIDs to this path")
    sub.add_parser("quiet", help="show the quiet-machine check and exit")
    sub.add_parser("ram-budget", help="free RAM read on a quiet machine, minus what you leave for other apps")
    si = sub.add_parser("store-import", help="backfill the measurement store from earlier logs and result files")
    si.add_argument("--logs", action="append", default=[], help="directory with the tool's run logs (recursive; repeatable)")
    si.add_argument("--results", action="store_true", help="server-stage results, router and hook tests, the profile's micro-benchmarks")
    si.add_argument("--md", action="append", default=[], help="llama-bench markdown table as FILE|BIN_DIR|MODEL|ARGS (repeatable)")
    se = sub.add_parser("store-export", help="flatten the measurement store to CSV")
    se.add_argument("--csv", required=True)
    sub.add_parser("store-counts", help="record counts of the measurement store by kind, model, build and source")
    sh = sub.add_parser("speed-history", help="measure every target on the given builds (fixed protocol), append to a CSV")
    sh.add_argument("--build", action="append", default=[], help="build directory (repeatable)")
    sh.add_argument("--csv", help="CSV to append to (default: config speed_history_csv)")
    sh.add_argument("--repin", action="store_true", help="take the current tuned settings instead of the ones pinned for this history")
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
    pc = sub.add_parser("probe-compute", help="processing speed of llama.cpp's kernels per weight type and backend "
                                              "(test-backend-ops perf, decode and prompt widths)")
    pc.add_argument("--variants", help="comma-separated '<base or repo>:<quant>': probe the weight types they use")
    pc.add_argument("--types", help="comma-separated ggml type names (added to the variants' types)")
    sw = sub.add_parser("sweep", help="measured tok/s per variant, KV type and context on synthetic models (random weights, "
                                      "no download): the placements of the models step, then the best setup per context")
    sw.add_argument("--variants", help="comma-separated '<base or repo>:<quant>' (default: config sweep_variants)")
    sw.add_argument("--kv", help="comma-separated KV types (default: config sweep_kv, else q8_0)")
    sw.add_argument("--ctx", help="comma-separated contexts (default: config sweep_ctx, else every planned one)")
    kb = sub.add_parser("kv-bias", help="calibrate the per-channel K mean (llama-kv-mean-center) from the model's own answers; cached "
                                        "per model and build")
    kb.add_argument("--bin-dir", help="build bin directory with llama-server and llama-kv-mean-center (default: the union build)")
    kb.add_argument("--force", action="store_true", help="rebuild the bias even when the cache matches")
    kl = sub.add_parser("kld", help="KL divergence of a run option against a reference (llama-perplexity), with the noise floor")
    kl.add_argument("--model", required=True, help="path of the GGUF (first shard of a split model)")
    kl.add_argument("--bin-dir", required=True, help="build bin directory with llama-perplexity (and llama-server for the corpus)")
    kl.add_argument("--candidate-env", action="append", default=[], help="NAME=VALUE for the candidate run only (repeatable)")
    kl.add_argument("--candidate-args", default="", help="llama-perplexity flags of the candidate, one quoted string, e.g. '-ctk q8_0 -ctv q8_0'")
    kl.add_argument("--common-args", default="", help="flags of every run, one quoted string, e.g. '-ngl 0 -t 8'")
    kl.add_argument("--corpus", help="text file to score (default: the model's own greedy answers, cached per model and build)")
    kl.add_argument("--reference-only", action="store_true", default=None,
                    help="stop after the reference run (config kld_reference_only)")
    kl.add_argument("--base-dir", help="keep and reuse the base logits file in this directory (config kld_base_dir)")
    kl.add_argument("--out", required=True, help="result JSON: reference, candidate, noise, corpus_sha256, flags")
    tr = sub.add_parser("tune-run", help="measure run configurations per target model")
    tr.add_argument("--stages", default="A,S,C,D,V,R,K", help="stages to run (A needs the rest of the record; e.g. C,R re-runs those; K measures the thinking reserve; G recomputes the drafting agreement from saved outputs)")
    pr = sub.add_parser("presets", help="questionnaire, preset INI, model tune table, request recipes")
    rt = sub.add_parser("router-test", help="one llama-server in router mode, swapping models")
    rc = sub.add_parser("recommend", help="joint recommendation per base model (variant + build + presets)")
    rc.add_argument("--dry", action="store_true", help="only the long-context plan per target from the KV slopes of its run-tuning record "
                    "(tune-run --stages C --dry-only); nothing is loaded; writes --plan-out")
    rc.add_argument("--plan-out", help="where --dry writes the plan JSON (default: <work>/context_plan.json)")
    vp = sub.add_parser("validate-phantom", help="phantom vs real speed on downloaded models")
    ht = sub.add_parser("hook-test", help="check that the union build's model-keyed hook picks each model's entry")
    vb = sub.add_parser("verify-build", help="correctness gate: upstream op tests for the targets' ops on a build")
    vb.add_argument("--variant", default="union")
    sub.add_parser("report", help="render the outputs as markdown (work dir report.md)")
    cl = sub.add_parser("check-load", help="does every model load and answer, every drafter accept drafts, every projector answer an image")
    cl.add_argument("--bin-dir", help="build bin directory to check (default: the union build)")
    cl.add_argument("--env", action="append", default=[], help="NAME=VALUE set for every run of the check (repeatable), e.g. a run-time switch")
    cl.add_argument("--run-arg", action="append", default=[], help="one extra llama-server argument (repeatable; a value that starts with '-' needs "
                    "the form --run-arg=-x); the values go to llama-server verbatim after the model arguments, in every run; "
                    "--tools, --ui-mcp-proxy, --agent, MCP options and --connect are refused (exit 2)")
    cl.add_argument("--tag", help="name of this check in the results (default: the build directory)")
    lc = sub.add_parser("long-check", help="stage L: generated retrieval prompts (needle in a haystack) against one llama-server per "
                        "long-context configuration of the plan; greedy, thinking off, time budget; writes a grid JSON per configuration")
    lc.add_argument("--bin-dir", help="build bin directory with llama-server (default: the union build)")
    lc.add_argument("--config-name", action="append", default=[], help="check only this planned configuration (repeatable)")
    lc.add_argument("--budget-s", type=float, help="time budget of the whole check, seconds (config retrieval_budget_s)")
    lc.add_argument("--out-dir", help="where the grid JSON files go (default: <work>/longcheck/<model>)")
    lc.add_argument("--run-arg", action="append", default=[], help="one extra llama-server argument (repeatable; use --run-arg=-x for a value that "
                    "starts with '-'); --tools, --ui-mcp-proxy, --agent, MCP options and --connect are refused (exit 2)")
    lc.add_argument("--port", type=int, help="server port (config server_port)")
    al = sub.add_parser("all", help="tune-run, kv-bias, KLD (stage Q), long check (stage L), presets and a summary; every step can be skipped "
                        "(config all_skip); --dry only reports what each step would run")
    al.add_argument("--dry", action="store_true", help="report only: nothing is loaded or timed (config all_dry)")
    al.add_argument("--bin-dir", help="build bin directory (default: the union build)")
    tr.add_argument("--dry-only", action="store_true", help="only the placement fit and the KV slopes of stage C (llama-fit-params projections): "
                    "no llama-server or llama-bench run; needs --stages C; merges placement, kv_slopes and kv_slopes_dry into an existing record")
    for p in (rt, ht, tr):
        p.add_argument("--bin-dir", help="build bin directory to test (default: the union build)")
    for p in (bo, tb, tr, pr, rt, rc, vp, ht, vb, sh, cl, kb, lc, al):
        p.add_argument("--target", action="append", default=[], help="name=path of a local model (repeatable)")
        p.add_argument("--with-phantoms", action="store_true", help="add the phantom targets of the recommended variants")
    args = ap.parse_args()
    common.VERBOSE[0] = 0 if args.quiet else 1
    work = common.resolve_work_dir(args.work_dir, args.allow_in_tree)
    cfg = config.load(args.config, {"ignore_load": True if args.ignore_load else None,
                                    "hf_offline": True if args.hf_offline else None})
    quiet.THRESHOLDS.update(cfg.get("quiet") or {})
    answers = open(args.answers).read().splitlines() if args.answers else None
    ui = common.UI(not args.batch, answers=answers, transcript=args.transcript)
    s = steps.Session(work, cfg, ui)
    from opt import store
    store.init(s)
    cmd = args.cmd or "all"
    if cmd == "quiet":
        snap = quiet.snapshot()
        cq, gf, reasons = quiet.assess(snap, cfg.get("quiet"))
        print("cpu quiet: %s, gpu free: %s" % (cq, gf))
        for r in reasons:
            print("  -", r)
        return
    if cmd in ("store-import", "store-export", "store-counts"):
        from opt import storeimport
        if not store.enabled():
            raise SystemExit("set config measurements_store (a JSON Lines path outside the source tree)")
        if cmd == "store-import":
            n = storeimport.import_logs(s, [os.path.abspath(d) for d in args.logs]) if args.logs else 0
            if args.results:
                n += storeimport.import_server_results(s) + storeimport.import_profile(s)
            for spec in args.md:
                f, b, m, a = spec.split("|", 3)
                n += storeimport.import_bench_markdown(s, f, b, m, a.split())
            print("imported %d records" % n)
        elif cmd == "store-export":
            store.export_csv(args.csv)
        print(json.dumps(store.counts(), indent=1))
        return
    if cmd == "ram-budget":
        from opt import rambudget
        rambudget.measure(s)
        return
    if cmd == "detect":
        steps.step_detect(s, args.measure, args.ssd_file, args.redact)
        return
    if cmd == "kld":
        from opt import kld
        res = kld.step_kld(s, os.path.abspath(args.model), os.path.abspath(args.bin_dir), kld.split_args(args.candidate_args),
                           kld.parse_env(args.candidate_env), kld.split_args(args.common_args), args.corpus, args.out,
                           reference_only=args.reference_only, base_dir=args.base_dir)
        c = res.get("candidate") or {}
        print("kld: %s mean %s p99.9 %s max %s same-top-p %s noise %s lossless %s" % (
            "ok" if res["ok"] else "FAILED (%s)" % res.get("failure"), c.get("kld_mean"), c.get("kld_p999"), c.get("kld_max"),
            c.get("same_top_p"), (res.get("noise") or {}).get("kld_mean"), res.get("lossless_within_noise")))
        if not res["ok"]:
            sys.exit(1)
        return
    # phantom targets: written just before a measuring step needs them, deleted right after it (free-disk rule)
    with_ph = getattr(args, "with_phantoms", False)
    ph_paths = {os.path.realpath(p_["path"]) for p_ in s.state.get("phantom_targets", [])}
    tpaths = {os.path.realpath(os.path.expanduser(t.split("=", 1)[1])) for t in getattr(args, "target", []) or [] if "=" in t}
    need_ph = cmd != "phantoms" and (with_ph or bool(tpaths & ph_paths))
    if need_ph:
        from opt import modelsflow
        modelsflow.ensure_phantoms(s, None if with_ph else tpaths & ph_paths)
    try:
        targets = steps.resolve_targets(s, getattr(args, "target", []), with_ph)
        _run(cmd, s, args, targets)
    except HFError as e:
        if e.code != "offline":
            raise
        print("hf_offline: %s" % e, file=sys.stderr)
        sys.exit(2)
    finally:
        if need_ph:
            modelsflow.drop_phantoms(s)


def _run(cmd, s, args, targets):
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
    if getattr(args, "bin_dir", None):
        s.cfg["check_bin_dir"] = os.path.abspath(args.bin_dir)
    if cmd == "check-load":
        from opt import loadcheck
        env = dict(e.split("=", 1) for e in args.env if "=" in e)
        bad = [w for w in map(loadcheck.refused_run_arg, args.run_arg) if w]
        if bad:
            print("check-load: " + bad[0], file=sys.stderr)
            sys.exit(2)
        from opt import flow as _flow
        try:
            loadcheck.step_check_load(s, targets, env=env, tag=args.tag, run_args=args.run_arg)
        except _flow.BuildMissing as e:
            print("check-load: %s" % e, file=sys.stderr)
            sys.exit(2)
        return
    if cmd == "long-check":
        from opt import flow as _flow, runtune
        try:
            res = runtune.step_long_check(s, targets, bin_dir=getattr(args, "bin_dir", None), names=set(args.config_name),
                                          budget_s=args.budget_s, out_dir=args.out_dir, run_args=args.run_arg, port=args.port)
        except ValueError as e:
            print("long-check: %s" % e, file=sys.stderr)
            sys.exit(2)
        except _flow.BuildMissing as e:
            print("long-check: %s" % e, file=sys.stderr)
            sys.exit(2)
        print(json.dumps(res, indent=1))
        if any(r.get("failure") or r.get("error") for m in res.values() for r in m.values() if isinstance(r, dict)):
            sys.exit(1)
        return
    if cmd == "speed-history":
        from opt import speedhist
        csv_path = args.csv or s.cfg.get("speed_history_csv")
        if not csv_path:
            raise SystemExit("speed-history needs --csv or config speed_history_csv (a path outside the source tree)")
        speedhist.measure(s, [os.path.abspath(b) for b in args.build], targets, os.path.abspath(csv_path), repin=args.repin)
        return
    if cmd == "measure-variants":
        from opt import modelsflow
        modelsflow.measure_variants(s, [x.strip() for x in (args.variants or "").split(",") if x.strip()])
        return
    if cmd == "probe-compute":
        from opt import compute, modelsflow
        from opt.common import read_json, write_json
        mj = read_json(s.state.get("models", "")) or {}
        types = {t.strip().lower() for t in (args.types or "").split(",") if t.strip()}
        for pick in [x.strip() for x in (args.variants or "").split(",") if x.strip()]:
            _, v = modelsflow._find_variant(mj, pick)
            types |= {t.lower() for t in ((v or {}).get("types") or {}) if not t.upper().startswith("I") or t.upper().startswith("IQ")}
        if not types:
            raise SystemExit("probe-compute: give --variants or --types")
        prof = s.profile() or {}
        backends = (["CUDA0"] if any(g.get("vendor") == "NVIDIA" for g in prof.get("gpus", [])) else []) + ["CPU"]
        res = compute.probe(modelsflow._bin(s), types, backends, compute.llc_sizes(prof))
        path = os.path.join(s.work, "compute.json")
        write_json(path, res)
        s.state["compute"] = path
        s.save()
        for k, x in sorted(res["summary"].items()):
            print("%-6s %-10s %-8s decode %7s GB/s%s | prompt %6s TFLOPS" % (
                x["backend"], x["op"], x["type"], x.get("decode_read_gbps"), " (cache)" if x.get("decode_cache_resident") else "",
                x.get("prompt_tflops")))
        return
    if cmd == "sweep":
        from opt import sweep
        split = lambda x: [y.strip() for y in (x or "").split(",") if y.strip()]  # noqa: E731
        sweep.run(s, split(args.variants), split(args.kv), [int(c) for c in split(args.ctx)])
        return
    if cmd == "kv-bias":
        from opt import kvbias
        res = kvbias.step_kv_bias(s, targets, bin_dir=getattr(args, "bin_dir", None), force=args.force)
        for name, r in sorted(res.items()):
            print("%s: %s" % (name, r.get("bias") if r["ok"] else "FAILED: %s" % r.get("failure")))
        if not all(r["ok"] for r in res.values()):
            sys.exit(1)
        return
    if cmd == "phantoms":
        from opt import modelsflow
        for t in modelsflow.make_phantoms(s, args.dir, write=False):
            print(t["name"], t["path"], "(written when a measuring step needs it, deleted after it)")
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
        stages = tuple(x.strip() for x in args.stages.split(",") if x.strip())
        if args.dry_only and stages != ("C",):
            # checked here, not by catching ValueError around the run: that would hide real errors' tracebacks
            print("tune-run: --dry-only runs the dry part of stage C only: use --stages C (got %s)" % ",".join(stages),
                  file=sys.stderr)
            sys.exit(2)
        try:
            if args.dry_only:
                flow.step_tune_run_dry(s, targets, stages)
            else:
                flow.step_tune_run(s, targets, stages)
        except flow.BuildMissing as e:
            print("tune-run: %s" % e, file=sys.stderr)
            sys.exit(2)
    elif cmd == "presets":
        flow.step_presets(s, targets)
    elif cmd == "router-test":
        flow.step_router_test(s, targets)
    elif cmd == "recommend":
        if args.plan_out and not args.dry:
            print("recommend: --plan-out needs --dry", file=sys.stderr)
            sys.exit(2)
        flow.step_recommend(s, dry=args.dry, targets=targets, plan_out=args.plan_out)
    elif cmd == "hook-test":
        flow.step_hook_test(s, targets)
    elif cmd == "validate-phantom":
        flow.step_validate_phantom(s, targets)
    elif cmd == "all":
        if getattr(args, "dry", False):
            s.cfg["all_dry"] = True
        try:
            sm = flow.step_all(s, targets, getattr(args, "bin_dir", None))
            if sm and sm.get("failed"):
                print("all: failed step(s): %s (see all_summary.md)" % ", ".join(sorted(sm["failed"])), file=sys.stderr)
                sys.exit(1)
        except pipeline_mod.StaleBudget as e:
            print(e, file=sys.stderr)
            sys.exit(2)
        except flow.BuildMissing as e:
            print("all: %s" % e, file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
