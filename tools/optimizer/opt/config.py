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
    "hf_token_file": None,
    "allow_download": False,      # downloads happen only with this set (batch) or an explicit yes (interactive)

    # --- quiet machine (opt.quiet) ---
    "ignore_load": False,
    "max_wait_s": 1800,
    "quiet": {},                  # overrides of opt.quiet.DEFAULTS

    # --- Hugging Face client ---
    "hf_min_gap_s": 0.35,         # minimum gap between requests (no bursts)
    "hf_cache_ttl_s": 86400,
    "derivative_name_words": ["abliterat", "uncensor", "heretic", "merge", "finetune", "fine-tune", "distill", "roleplay"],
    "max_variants_per_base": 40,

    # --- builds ---
    "build_jobs": "auto",         # auto = min(logical CPUs, available RAM GiB // build_gib_per_job)
    "build_gib_per_job": 2,
    "build_tune_cap_gib": 15,     # disk cap for <tree>/build-tune
    "cccl_version": "auto",       # auto = reuse the version a previous build of this tree fetched, else the toolkit's
    "speed_candidates": "auto",   # auto = every option classified 'speed' that applies to the detected hardware
    "keep_losers": False,

    # --- measurements ---
    "bench_prompt": 512,          # llama-bench -p for comparisons
    "bench_gen": 128,             # llama-bench -n
    "bench_reps": 3,
    "builtin_op_tests": "gate",   # gate = upstream's op tests only for adopted variants and the union build; all; off
    "noise_sigma": 2.0,           # an effect counts when it exceeds this many combined relative standard errors
    "objective_weights": {"tg": 1.0, "pp": 1.0},
    "model_weights": {},
    "phantom_cap_gib": 15,
    "phantom_bases": None,        # limit phantom measurement to these base repos (None = every analysed base)
    "phantom_min_free_gib": 10,
    "keep_phantoms": False,
    "oom_retries": 4,             # measure-variants: retries with one GPU layer fewer after an out-of-memory       # keep phantom files after measuring (they cost their full size on disk)
    "phantom_validate_warmup": True,  # one unrecorded run before the real/phantom comparison
    "vram_margin_frac": 0.02,     # VRAM kept free on top of a plan, as a fraction of the measured free VRAM
    "ub_lowest": 64,              # smallest ubatch tried: the ladder halves llama-bench's default down to this
    "min_ctx": 4096,              # smallest VRAM-only context for the VRAM tier and the ranking floor
                                  # (requirements.<base>.min_ctx overrides it per base)
    "measure_variants": [],       # variants measured on phantoms by measure-variants: "<base or repo>:<quant>"
    "measure_ctx": "auto",        # context for the spill placement of measure-variants (auto = min_ctx)

    # --- configurations / presets ---
    "merge_speed_frac": "auto",   # auto = 2 x the measured run-to-run noise of the model; else a fraction
    "merge_ctx_frac": 0.10,
    "verify_budget_s": 300,       # longest context fill per verification run; beyond it the limit is computed and labelled
    "prompt_set": None,           # path to a prompt-set JSON (default: tools/optimizer/prompts/prompts.json)
    "draft_n_max": "auto",
    "reasoning_change_frac": 0.1, # a reasoning control counts as honoured when the trace length changes by more than this        # auto = 1 .. build default + 2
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
