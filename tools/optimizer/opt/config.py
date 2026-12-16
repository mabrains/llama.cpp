"""Configuration: every tunable of the optimizer, with its meaning. A config file (JSON) or flags override them.

Values here are rules' knobs (how long to wait, how strict to be), not facts about any machine or model. Where a
knob can be derived from measurement the code does so and the key only bounds it (see "derive" notes).
"""
import json
import os

DEFAULTS = {
    # --- session ---
    "models": [],                 # entries: repo ids, collection URLs, "org:<name>", "search:<text>", local paths
    "local_model_dirs": [],       # directories scanned for already downloaded GGUFs
    "sources": {},                # {base repo: ["official", "<author>", ...]}; "*" applies to every base
    "derivatives_allowed": [],    # explicit derivative repos the user added (labelled as derivatives)
    "priority": "quality",        # quality | speed | context: ranking of variants and configurations
    "requirements": {},           # {model: {"vision": "on|off|both", "drafting": ..., "min_ctx": N, "yarn": ...}}
    "caps": {"vram_mib": None, "ram_gib": None},
    "ram_leave_gib": None,        # RAM to leave for other apps (GiB); asked in interactive mode, required in batch mode.
                                  # The free RAM it is subtracted from is read only on a quiet machine (opt.rambudget)
    "hf_token_file": None,
    "allow_download": False,      # downloads happen only with this set (batch) or an explicit yes (interactive)

    # --- quiet machine (opt.quiet) ---
    "ignore_load": False,
    "max_wait_s": 1800,
    "quiet": {},                  # overrides of opt.quiet.DEFAULTS

    # --- Hugging Face client ---
    "hf_min_gap_s": 0.35,         # minimum gap between requests (no bursts)
    "hf_cache_ttl_s": 86400,
    "hf_offline": False,          # cache only: never contact huggingface.co (the TTL is ignored; a miss is an error, exit 2)
    "derivative_name_words": ["abliterat", "uncensor", "heretic", "merge", "finetune", "fine-tune", "distill", "roleplay"],
    "max_variants_per_base": 40,
    "only_quants": {},            # {base repo, variant repo or "*": [quant group names]}: analyse only these groups (each
                                  # analysed group costs a header read, up to ~12 MiB for a large vocabulary)

    # --- builds ---
    "build_jobs": "auto",         # auto = min(logical CPUs, available RAM GiB // build_gib_per_job)
    "build_gib_per_job": 2,
    "build_tune_cap_gib": 15,     # disk cap for <tree>/build-tune
    "fa_pairs": [],               # extra mixed FA K-V pairs to compile (e.g. "f16-q8_0"), besides the approved run profiles'
                                  # pairs; f16-f16 is always compiled
    "fa_pair_policy": "auto",     # auto | refuse | warn. A run profile whose K-V pair the build did not compile is dropped from
                                  # the presets (refuse) or kept with a warning (warn; CUDA then converts K/V to f16: slow,
                                  # correct). auto = refuse for the union build this optimizer made, warn for any other build
    "cccl_version": "auto",       # auto = reuse the version a previous build of this tree fetched, else the toolkit's
    "speed_candidates": "auto",   # auto = every option classified 'speed' that applies to the detected hardware
    "keep_losers": False,

    # --- measurements ---
    "bench_prompt": 512,          # llama-bench -p for comparisons
    "bench_gen": 128,             # llama-bench -n
    "bench_reps": 3,
    # speed history: one fixed protocol for every build (llama-bench -p/-n/-d/-r), plus llama-server decode with
    # drafting off and on; changing it breaks comparability with earlier rows
    "speed_protocol": {"prompt": [512, 2048], "gen": 128, "depths": [0, 8192], "reps": 3},
    "speed_history_csv": None,    # where speed-history appends (outside the source tree; machine-specific)
    "measurements_store": None,   # JSON Lines file of every real measurement (outside the source tree; machine-specific);
                                  # None = measurements are not stored and cannot be reused
    "remeasure": False,           # True = never reuse a stored measurement
    "fetchcontent_dir": None,     # FetchContent sources kept outside build folders (CCCL), so fresh builds do not refetch
    "builtin_op_tests": "gate",   # gate = upstream's op tests only for adopted variants and the union build; all; off
    "noise_sigma": 2.0,           # an effect counts when it exceeds this many combined relative standard errors
    "objective_weights": {"tg": 1.0, "pp": 1.0},
    "model_weights": {},
    "phantom_bases": None,        # limit phantom measurement to these base repos (None = every analysed base)
    "disk_floor_gib": 10,         # free disk that must always remain on the work-dir filesystem (shared disks)
    "phantom_reserve_gib": 5,     # extra free disk kept while a phantom exists; a phantom may be as large as the model
                                  # file if free disk stays above disk_floor_gib + phantom_reserve_gib (user, 2026-11-30)
    "keep_phantoms": False,       # keep phantom files after measuring (they cost their full size on disk)
    "oom_retries": 4,             # measure-variants: retries with one GPU layer fewer after an out-of-memory
    "phantom_validate_warmup": True,  # one unrecorded run before the real/phantom comparison
    "vram_margin_frac": 0.02,     # VRAM kept free on top of a plan, as a fraction of the measured free VRAM
    "slope_ctx_points": [4096, 32768],  # the two contexts of the dry runs that give KV bytes per token (linear fit)
    # the contexts at which a MoE that does not fit in VRAM gets its expert placement planned (capped at the native one)
    "moe_ctx_targets": [32768, 131072, 262144, 1048576],
    "bin_dir": None,              # llama.cpp bin directory for the models step's dry runs (default: this session's
                                  # union build); e.g. an installed tree's bin/
    "ub_lowest": 64,              # smallest ubatch tried: the ladder halves llama-bench's default down to this
    "min_ctx": 16384,             # the planner's context floor (user decision 2026-11-30): a variant is in the VRAM tier
                                  # only when it holds this many tokens VRAM-only; it is also the ranking floor and the
                                  # floor for run configurations; requirements.<base or model>.min_ctx overrides it
    "measure_variants": [],       # variants measured on phantoms by measure-variants: "<base or repo>:<quant>"
    "sweep_variants": [],         # variants measured by the sweep on synthetic copies: "<base or repo>:<quant>"
    "sweep_kv": ["q8_0"],         # KV types the sweep measures
    "sweep_ctx": [],              # contexts the sweep measures (empty: every context the models step planned)
    "sweep_parallel": [1, 2, 4],  # parallel requests measured at a short prompt (aggregate decode tok/s)
    "sweep_quality_slack": 0.10,  # the best-quality pick per context may be this much slower than the fastest
    "keep_synthetic": False,      # keep the synthetic copies after the sweep (each costs its file size minus holes)
    "sweep_local_files": {},      # variant -> path of a real local copy (first shard): measured instead of a synthetic one
    "sweep_route_check": True,    # check routing and finite activations before measuring a file (opt.routecheck)
    # --- KV bias (opt.kvbias, step kv-bias) ---
    "kvbias_tokens": 12000,       # corpus size: the model's own greedy answers on the seed prompts, this many tokens in total
    "kvbias_answer_tokens": 600,  # token cap per answer (a cap: answers are often shorter); continuation rounds fill the budget
    "kvbias_max_rounds": 3,       # rounds in all (the first asks every prompt, later ones ask each answer to continue)
    "kvbias_min_bytes": 20000,    # a smaller corpus is refused (make-calib-corpus.sh's floor)
    "kvbias_prompt_set": None,    # prompt-set JSON for the corpus (default: prompts/kvbias_prompts.json, 24 seed prompts)
    "kvbias_request_extra": None, # request fields that switch thinking off (default chat_template_kwargs.enable_thinking=false;
                                  # {"reasoning_effort": "none"} for a model that honours that instead)
    "kvbias_max_gzip_ratio": 4.0, # a response or corpus compressing better than this is repetitive and rejected
    "kvbias_flags": ["-ctk", "q4_0", "-fa", "on"],  # llama-kv-mean-center flags: must match what the preset serves with
    "kvbias_env": {},             # environment of the calibration run (the preset's rotation switches, e.g. LLAMA_ATTN_ROT_DISABLE)
    "kvbias_server_args": [],      # extra llama-server arguments for the corpus generation (e.g. -ngl, -c)
    "kvbias_timeout_s": 7200,     # longest llama-kv-mean-center run
    "kvbias_ready_s": 900,        # longest wait for the corpus server
    # --- short-context KLD (opt.kld, step kld) ---
    "kld_tokens": 8192,           # corpus size: the model's own greedy answers, this many tokens
    "kld_min_bytes": 8000,        # a smaller corpus is refused
    "kld_ctx": 512,               # llama-perplexity context (chunk length); candidate and reference must share it
    "kld_chunks": 8,              # chunks scored (null = the whole corpus)
    "kld_ubatch": 512,            # fixed ubatch of the reference and the candidate
    "kld_ref_args": ["-ctk", "f16", "-ctv", "f16"],   # the reference's KV (the most precise one that fits)
    "kld_noise_variants": [256],  # ubatch of the noise-floor re-run (differs from kld_ubatch)
    "kld_abs_floor": 0.0,         # absolute KLD floor of the lossless rule: max(noise mean, this) + 2 * error (0 = noise only)
    "kld_server_args": None,      # llama-server arguments for the corpus (default: the --common-args of the step)
    "kld_reference_only": False,  # stop after the reference run (base logits file + reference perplexity)
    "kld_base_dir": None,         # keep (and reuse) the base logits file in this directory instead of a temporary one
    "kld_timeout_s": 7200,        # longest llama-perplexity run
    # --- retrieval check with generated text (opt.retrieval) ---
    "retrieval_seed": 20261216,   # every prompt is deterministic from this seed and the config
    "retrieval_depths": [0.1, 0.3, 0.5, 0.7, 0.9],  # needle position, as a fraction of the haystack tokens
    "retrieval_tasks": ["single", "multikey", "multivalue"],  # RULER-style task names
    "retrieval_needle_value_digits": 7,  # digits of a needle value
    "retrieval_max_tokens": 64,   # answer budget (also the output reserve subtracted from each length)
    "retrieval_template_reserve": 64,  # tokens the chat template adds, when the tokenizer cannot measure it
    "retrieval_multi_n": 4,       # needles of multikey, values of multivalue
    "retrieval_pass": "strict",   # per length: all single-needle depths pass and >= retrieval_multi_min of the multi items
    "retrieval_multi_min": 0.9,
    "kld_budget": None,           # all: a lossy option whose mean KLD is above this moves to "other options" (null = cost shown only)
    "all_skip": [],               # all: steps to skip, of tune-run, kv-bias, kld, long-check, presets
    "all_dry": False,             # all: report what each step would run; nothing is loaded or timed
    "all_stale_budget_ok": False,  # all (batch): go on with a stale RAM budget (default: refuse with a message)
    "all_tune_stages": None,      # all: tune-run stages (default A,S,C,D,V,R,K)
    "retrieval_budget_s": None,   # time budget of the install-time long check (asked per install when null)
    "retrieval_budget_margin": 0.5,  # long-check: an item starts only if elapsed + estimated time x (1 + this) fits the budget
    "retrieval_request_timeout_s": 3600,  # long-check: longest wait for one answer
    "retrieval_ready_s": 900,     # long-check: longest wait for the server to load
    "yarn": "on",                 # YaRN for contexts above native: off keeps it out (a requested context then is infeasible)
    "yarn_scale_policy": "ratio", # ratio: the smallest scale >= ctx/orig_ctx (step below), capped at the factor; card: the factor
    "yarn_scale_step": 0.5,       # the ratio policy rounds the scale up to a multiple of this
    "ctx_round": 1024,            # longctx.plan rounds each limit down to a multiple of this many tokens (names read <N>k)
    "kv_slope_ub": None,          # -ub of the per-KV-option dry runs (stage C); None = the build's default
    "kv_nkvo": True,              # kv_options also lists a -nkvo (KV cache on the host) twin of each KV option
    "plan_verify": True,          # context plans: one dry projection (llama-fit-params) per kept configuration at its context
    "plan_verify_tries": 3,       # dry projections per configuration: one that does not fit is re-bounded and projected again
    "long_check_batch": None,     # long-check: -b of the server (None = the build's default; never below the ubatch)
    "measure_ctx": "auto",        # context for the spill placement of measure-variants (auto = min_ctx)

    # --- configurations / presets ---
    "merge_speed_frac": "auto",   # auto = 2 x the measured run-to-run noise of the model; else a fraction
    "merge_ctx_frac": 0.10,
    "verify_budget_s": 300,       # longest context fill per verification run; beyond it the limit is computed and labelled
    "prompt_set": None,           # path to a prompt-set JSON (default: tools/optimizer/prompts/prompts.json)
    "draft_n_max": "auto",        # n-max values per drafter: auto = 1 .. the build's default + 2; an int N = 1 .. N; or a list
    "draft_fit_points": 2,        # a drafter that runs out of VRAM at the server point is retried at this many points with
                                  # more room at the same context (stage C), each against its own no-draft run
    "load_check_prompts": None,   # path to the load-check prompts (default: tools/optimizer/prompts/load_check.json)
    "check_bin_dir": None,        # check-load, hook-test, router-test: the build's bin directory (default: the union build); also --bin-dir
    "reasoning_tasks": None,      # path to the reasoning-task set for stage K (default: tools/optimizer/prompts/reasoning_tasks.json)
    "thinking_probe_max_tokens": 8192,  # longest generation per reasoning task in stage K (first pass)
    "thinking_probe_doublings": 1,      # tasks that hit the cap run again with the cap doubled, this many times; a trace
                                        # still at the cap is labelled a lower bound
    "probe_seed": 1,              # request seed for every probe (reproducible runs)
    "probe_timeout_s": 3600,      # longest wait for one reasoning-task request in stage K
    "reasoning_change_frac": 0.1, # a reasoning control counts as honoured when the trace length changes by more than this
    "server_port": 18089,
    "preset_separator": "@",      # <model><sep><outcome>; not ':' because the router reads ':<tag>' as a quant tag
}


def load(path=None, overrides=None):
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def min_ctx(cfg, key=None):
    """The context floor for a base repo or a tuned model name: its requirement, else the config's min_ctx (the one
    source of the default)."""
    req = ((cfg.get("requirements") or {}).get(key) or {}) if key else {}
    v = req.get("min_ctx") or cfg.get("min_ctx")
    if not v:
        raise SystemExit("config min_ctx is not set")
    return int(v)


def build_jobs(cfg):
    if cfg.get("build_jobs") not in (None, "auto"):
        return int(cfg["build_jobs"])
    avail = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    n = os.cpu_count() or 1
    per = cfg.get("build_gib_per_job") or 2
    return max(1, min(n, int(avail // per) if avail else n))
