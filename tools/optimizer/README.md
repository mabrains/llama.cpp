# llama.cpp optimizer (tools/optimizer)

An installer and planner that tunes llama.cpp **on the machine it runs on**: it detects the hardware, analyses the
models you list (on Hugging Face or on disk, without downloading weights), chooses and measures build options,
measures run configurations, and writes:

- **Output 1, the build:** one CMake configuration for all your models (`build.json`, with the reason for every option:
  a rule, or a measurement with its numbers);
- **the model-keyed switch table** compiled into that build (`-DLLAMA_EXT_MODEL_TUNE=ON`), so one executable applies
  each model's tuned switches automatically;
- **Output 2, the run presets:** a `llama-server --models-preset` INI with outcome-level configurations per model
  (for example `<model>@fast`, `<model>@max-context-<N>k-no-vision`; `@` because the router reads `:<tag>` as a quant tag), served one model at a time
  (`--models-max 1`);
- **request recipes** for switches that are controlled per request (reasoning on/off, effort, budget).

Nothing is shipped tuned. There are no machine numbers, model facts or thresholds copied into the code: every
number comes from a measurement on the target, from detection (GGUF headers, Hugging Face metadata, the build's own
`--help`/`--version`/`test-backend-ops` output, the tree's sources), or from you (questions in interactive mode, the
config file in batch mode). Rules that need a tunable expose it as a config key (`opt/config.py`).

Standard library Python >= 3.8 only. Linux is the complete path; detection degrades on Windows and macOS.

## Quick start

```sh
export LLAMA_OPTIMIZER_HOME=/some/dir/outside/the/tree     # profiles, caches, logs, generated files
python3 -I tools/optimizer/optimize.py detect --measure quick     # machine profile (asks for VRAM/RAM caps)
python3 -I tools/optimizer/optimize.py ram-budget                 # free RAM on a quiet machine, minus what you leave
python3 -I tools/optimizer/optimize.py models                     # your model list -> specs, variants, fit table
python3 -I tools/optimizer/optimize.py build-options              # options found in the tree, coverage, candidates
python3 -I tools/optimizer/optimize.py build-variants             # build the candidates (build-tune/<id>/)
python3 -I tools/optimizer/optimize.py tune-build                 # measure them, write build.json
python3 -I tools/optimizer/optimize.py tune-run                   # measure run configurations per model
python3 -I tools/optimizer/optimize.py presets                    # pick configurations -> presets.ini + switch table
python3 -I tools/optimizer/optimize.py router-test                # one server, models swapped, speeds checked
```

The work directory must be outside the source tree (machine profiles carry host and user names); the tool refuses a
work directory inside the tree. Nothing it writes belongs in a commit.

## Modes

- **Interactive** (default on a terminal): questions with defaults; answers can be recorded with `--transcript FILE`.
- **Batch** (`--batch --config cfg.json`): no prompts; everything from the config file and flags.
- **Scripted** (`--answers FILE`): one answer per line, for a reproducible simulated session.

## Options that matter

| Option | Meaning |
|---|---|
| `--work-dir DIR` | work directory (default `$LLAMA_OPTIMIZER_HOME`, else the user cache directory) |
| `--config FILE` | JSON config; every key is listed and explained in `opt/config.py` |
| `--batch` | never ask; use the config and flags |
| `--ignore-load` | measure even when the machine is busy; every result is tagged with the load it ran under |
| `detect --redact FILE` | also write a profile without host name, user and group names, paths and device UUIDs |
| `detect --measure quick\|full` | micro-benchmarks: RAM, CPU int8, VRAM and PCIe, SSD cold reads on the model storage path, iGPU and NPU probes |
| config `caps` | `{"vram_mib": N, "ram_gib": N}`: the most the deployment may use; plans stay within them (asked in interactive mode) |
| config `min_ctx` | the planner's context floor (default 16,384): a variant is in the VRAM tier only if it holds this many tokens VRAM-only; also the ranking floor and the floor for run configurations; `requirements.<base or model>.min_ctx` overrides it |
| config `ram_leave_gib` | RAM to leave for other apps; asked in interactive mode, required in batch mode |
| config `only_quants` | `{"<repo or base>": ["UD-Q3_K_XL", ...]}`: analyse only these quant groups (each one costs a header read) |
| config `moe_ctx_targets` | contexts at which a MoE that does not fit in VRAM gets its expert placement planned |
| config `bin_dir` | llama.cpp `bin/` for the models step's dry runs, e.g. an installed tree (default: this session's union build) |
| config `disk_floor_gib`, `phantom_reserve_gib` | a phantom may be as large as the model file while free disk stays above floor + reserve; it is deleted right after measuring |

### Quiet machine

Before any measurement the tool checks the load average, the top CPU consumers, GPU utilisation and the processes
holding the GPU, and memory pressure (PSI). Interactive mode warns and offers to wait, run anyway or abort; batch mode
waits up to `max_wait_s` and then needs `--ignore-load`. **A benchmark never starts while another process holds the
GPU**; `--ignore-load` only waives the CPU and memory conditions. The thresholds are config keys (`quiet`).

### Measurement store and speed history

Every real measurement goes to one append-only JSON Lines store (config `measurements_store`; keep it outside the
tree, it is machine-specific). This covers every llama-bench test, every llama-server request of a tuning stage, the
router and hook tests, and the op tests and op timings. One record per measurement holds:
- the machine fingerprint and state;
- the build's commit and cmake options;
- the model file's identity;
- every argument and kernel switch;
- the workload;
- the per-repetition values;
- the resources used;
- the outcome, failures included.

Before running a measurement the tool looks it up by (machine, build, model, settings, workload) and reuses a match.
It does not reuse when `remeasure` is set, when the enforced GPU power limit differs, or when the stored run was under
load and the machine is quiet now. Commands:
- `store-import --logs DIR --results --md ...` backfills earlier logs (marked partial, with provenance);
- `store-export --csv FILE` writes a flat copy;
- `store-counts` shows the counts.

`speed-history --build DIR ... --csv FILE` runs one fixed protocol (config `speed_protocol`) for every target on every
given build. The protocol is llama-bench pp512/pp2048/tg128 at depth 0 and 8192 with each model's tuned settings, plus
llama-server decode with drafting off and on (at the point where the model's best drafter was measured to fit, each
against the no-draft run at that point). One CSV row per llama-bench test and per server run is appended, with the
store record ids. The settings of each model file are pinned at its first measurement (`<csv name>_settings.json`)
and reused for every later build, so a re-tune does not change what the history compares (`--repin` takes the current
tuned settings). Run it before deleting old build folders, so new builds stay comparable with old ones.

`check-load [--bin-dir DIR] --target ...` checks, per model and without tuning, that the model loads and answers a
sane reply, that every drafter the build supports for it attaches and accepts at least one draft, and that every
projector next to it answers an image prompt (prompts: `prompts/load_check.json`). It tries the tuned point on the GPU
first, then llama.cpp's own `--fit` at the same context (which counts the drafter, the MTP context and the projector,
and keeps layers on the CPU to make room), then for a projector the CPU placement. A loader error is reported once
(another placement cannot fix it), with the log line that names the cause. Verdicts: `<work>/load_check.json` and the
store.

### RAM budget

The RAM tier is planned from free RAM read **only on a quiet machine** (load, busy processes and memory pressure
must pass the quiet check; `--ignore-load` does not apply to this reading), minus the RAM you leave for other apps
(asked, or `ram_leave_gib`), within `caps.ram_gib`. It is re-read at every planning step (`ram-budget`, `models`,
`measure-variants`). The free-RAM figure in the machine profile is a snapshot and is not used for planning.

## Steps

1. **detect** runs `hwdetect/` (ported from the build study): CPU topology and ISA, RAM, every GPU and NPU with
   access checks, storage under the model directory (filesystem, encryption, O_DIRECT, free space), SDKs, and the
   micro-benchmarks in `bench/` (built into the work directory with the local compilers).
2. **models** takes repo ids, collection URLs, `org:<name>`, `search:<text>` and local paths. Per base model it asks
   which sources to search (the official publisher plus the quantisers you tick, shown with their download counts),
   lists the GGUF variants from those sources only, reads their headers with HTTP range requests, and estimates fit,
   context and speed on this machine. Memory comes from **llama.cpp's own dry run** (`llama-fit-params --fit-print`)
   on a sparse header-only file; speed comes from calibration measured on this machine with a model of the same
   architecture, or is labelled an uncalibrated upper bound. Fine-tunes, merges and abliterated repos are never
   searched; an explicitly added one is labelled as a derivative. Local GGUFs are matched to Hugging Face by SHA-256.
   The VRAM-only context is computed per ubatch of the ladder (a smaller ubatch shrinks the compute buffer and slows
   prefill); a variant counts as the VRAM tier when it holds `min_ctx` tokens. `models --refit` recomputes the fit
   rows after new measurements. **measure-variants** (`--variants <base>:<quant>,...`) measures chosen variants that
   are not downloaded on phantoms, one at a time (written, measured, deleted): a VRAM-tier variant all on the GPU, a
   larger one at llama.cpp's own fitted VRAM/RAM placement. Those runs calibrate the GPU and the CPU part of the
   estimate for the other variants of the same base model.
   - **Split GGUFs:** every shard gets its own header-only file, side by side under the shard names, so llama.cpp
     loads the split model in the dry run.
   - **MoE models that do not fit in VRAM:** per KV type, the context that fits with every routed expert in RAM
     (`-cmoe`). At each context of `moe_ctx_targets`, the expert layers that still fit on the GPU (`-ngl 999 -ncmoe
     <n>`, checked with a dry run of that placement) and the RAM those placements keep resident.
   - **Speed for these models:** counts only the bytes a token reads: routed experts in the share
     `expert_used_count / expert_count`. Token and per-layer embedding tables (row lookups, e.g. Qwen4's n-gram
     table, read lazily from disk) and the MTP layers (loaded only for drafting) are neither resident nor read per
     token.
3. **build-options** scans the tree's CMake files and classifies every option: *coverage* (decided by rules from the
   model headers: FlashAttention K/V pairs for the model's head dims, CUDA architectures, drafter support), *speed*
   (decided only by measurement), *size*, or *other*. Unknown options are reported as unclassified.
4. **build-variants** builds one directory per candidate under `build-tune/`, reusing any existing build with
   identical flags, within the disk cap (`build_tune_cap_gib`).
5. **tune-build** finds probe settings on the reference build (llama-bench defaults, halved on out-of-memory), then
   measures each variant on each model: the model's own graph ops (`test-export-graph-ops`) checked and timed with
   `test-backend-ops --test-file`, and `llama-bench` end to end on the real file or on a **phantom** (the real header and
   tiled real blocks fetched by range reads), so models that are not downloaded can be measured too. An option
   changes the build only when its effect exceeds the measured run-to-run noise.
6. **tune-run** measures configurations per model: ubatch and KV type, the backend's kernel switches relevant to the
   model's weight types, context limits verified by filling the context, drafting (speed, acceptance and greedy
   agreement with the no-draft output), vision projector placement, which reasoning controls the server honours,
   and (stage K) how long a thinking model's traces get on generic reasoning tasks (`prompts/reasoning_tasks.json`,
   the server's default sampling): the longest becomes the model's context reserve for thinking, stored in
   `tune.json` and labelled measured. A task that hits the token cap (`thinking_probe_max_tokens`) runs again with
   the cap doubled (`thinking_probe_doublings`); a trace still at the cap is labelled a lower bound. Trace lengths do
   not depend on the machine load, so stored runs are reused under any load.
   A drafter that runs out of VRAM next to the model at the server point is retried at the points with more room at
   the same context (`draft_fit_points`), each against its own no-draft run; `draft_n_max` sets the n-max values.
7. **presets** keeps the Pareto front of (decode speed, context, quality proxy) per feature combination, merges
   near-duplicates (speed within twice the measured noise, context within `merge_ctx_frac`), shows the list fastest to
   longest context with the others under "other options", and writes the INI and the switch table you approve.
8. **router-test** starts one `llama-server --models-preset ... --models-max 1` and alternates requests between
   models, comparing each model's speed after a swap with its tuned value.

## The quality axis

P1 has no quality measurement. Configurations carry a **quality proxy** (weight bits per element from the tensor mix,
KV bits, drafting on/off) and say so. Quality measurements arrive with the quality suite in a later phase.

## User-facing toggles

Only switches that change what the model does are asked (`opt/features.py`, a registry): vision (or other projector
modalities), drafting, reasoning (per request), YaRN context extension, and, later, the SSD tier and KV spill (listed as
planned). Placement, KV and model quantisation, threads and batch sizes are decided by the installer.

## Layer B: one executable, switches per model

With `-DLLAMA_EXT_MODEL_TUNE=ON -DLLAMA_EXT_MODEL_TUNE_TABLE=<work>/model_tune_table.inc`, `common` fingerprints the
model file at load (FNV-1a over the architecture and the sorted tensor names, types and shapes) and applies the matched
entry: ggml env toggles (never overriding a variable you set) and defaults you left untouched. llama-server calls the
hook before it resolves its own `auto` settings (slot count, KV pool), so the table's slot count applies there too; the
call is once per process and model file. Router presets can also set `env.GGML_* = value`, `env.CUDA_* = value` and
`env.LLAMA_EXT_* = value` per model. With the switch OFF (default) the build behaves exactly as upstream. The committed
`common/ext/model-tune-table.inc` is an empty stub; generated tables are machine-specific and stay in the work dir.

Run-time switches of an ON build (environment variables, also settable per router preset):

| Variable | Effect |
|---|---|
| `LLAMA_EXT_MODEL_TUNE=0` | every extension of this tree off: no table lookup, upstream loaders and graphs |
| `LLAMA_EXT_TUNE_TABLE=0` | only the table lookup off (the optimizer sets it for its own measurements, so a run uses exactly the settings it records) |

Gated DFlash drafters (Spark2.5 DSpark: a per-head attention output gate and `fc_norm`) load through upstream's
own dflash loader since upstream #34316; the earlier `LLAMA_EXT_DFLASH_GATED` switch is gone.

## Hugging Face

Official API and resolver URLs only, one request at a time with a minimum gap, cached responses, back-off on HTTP 429
using the `RateLimit` header. The token is optional (anonymous works), read from `HF_TOKEN`, `--config hf_token_file`
or `$HF_HOME/token`, never printed or logged, and sent only to huggingface.co. Gated repos are used only with access;
otherwise the tool prints the URL to accept the terms. Weights are downloaded only after you confirm.

## Files

| Path | What |
|---|---|
| `optimize.py` | the CLI |
| `opt/` | the package: detection glue, GGUF reader, HF client, analysis, estimator, builder, tuning, presets |
| `hwdetect/` | hardware detection and probes (subprocesses, stdlib + ctypes) |
| `bench/` | micro-benchmark sources (built into the work dir) |
| `prompts/prompts.json` | the fixed prompt set for drafting measurements |
| `prompts/reasoning_tasks.json` | generic reasoning tasks for the thinking-reserve measurement (not benchmark items) |
| `prompts/load_check.json` | the load check's prompts: a question with a known answer, a drafting prompt, an image prompt |
| `catalog/` | a starting list of Hugging Face model ids (re-checked live before use) |
| `tests/` | unit tests (`python3 -I -m unittest discover tools/optimizer/tests`) |
