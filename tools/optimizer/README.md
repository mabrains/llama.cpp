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
work directory inside the tree. Nothing it writes belongs in a commit. When neither `--work-dir` nor
`LLAMA_OPTIMIZER_HOME` is given, the tool uses the user cache directory and prints that path on stderr; workspaces that
must not write to the home folder pass `--work-dir`.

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
| `--hf-offline` (config `hf_offline`) | Hugging Face cache only: no request goes to huggingface.co, the cache TTL is ignored, and a missing entry (listing, header, config) stops the step with a message naming it and exit code 2; fill the cache with one run that has network, or copy it |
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
A check that follows the tool's own run (the sweep's checks between its benchmarks) judges CPU load by the CPUs busy
during a one-second sample instead of the 1-minute load average, which still counts the finished run for a minute or
two; the tag stored with the result says which reading decided (`judged_by`).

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
projector next to it answers an image prompt (`--run-arg X`, repeatable, adds one llama-server argument to every run, verbatim after the model arguments; `--tools`, `--ui-mcp-proxy`, `--agent`, MCP options and `--connect` are refused with exit 2) (prompts: `prompts/load_check.json`). It tries the tuned point on the GPU
first, then llama.cpp's own `--fit` at the same context (which counts the drafter, the MTP context and the projector,
and keeps layers on the CPU to make room), then for a projector the CPU placement. A mixture-of-experts model (read from its GGUF header: expert count, routed tensors) gets
more rungs after the fit ones and before the CPU-only last resort: `--cpu-moe` with `--fit off` (experts on the CPU,
the rest on the GPU), then `--cpu-moe --no-op-offload`. The first of them that loads is refined: the same flags with
`--n-cpu-moe N` instead, N bisected below the layer count (`--cpu-moe` is the known success), giving the fewest CPU
expert layers that load in at most `ceil(log2(layers))+1` extra loads (the middle probes plus one final); the search assumes that more CPU expert layers never need more memory (monotone); a probe that fails for a non-memory reason ends it early (`bisect_cut_short` and `bisect_cut_reason` in the verdict, the smallest success so far stands). The verdict names the smallest N and the
`--cpu-moe` success stays in the attempt record. If neither loads there is no bisection. A drafter file runs the same
rungs with the drafter on the GPU, then `--cpu-moe` rungs with it on the CPU (`-ngld 0`). Every attempt records its
flags and the parsed `<device> <kind> buffer size` lines (model, KV, compute, ...) in the verdict and the store. A loader error is reported once
(another placement cannot fix it), with the log line that names the cause. Verdicts: `<work>/load_check.json` and the
store.

### RAM budget

The RAM tier is planned from free RAM read **only on a quiet machine** (load, busy processes and memory pressure
must pass the quiet check; `--ignore-load` does not apply to this reading), minus the RAM you leave for other apps
(asked, or `ram_leave_gib`), within `caps.ram_gib`. It is re-read at every planning step (`ram-budget`, `models`,
`measure-variants`). The free-RAM figure in the machine profile is a snapshot and is not used for planning.

A **cgroup memory limit** on the process (a systemd user slice or service with `MemoryHigh`/`MemoryMax`, a container)
caps the budget as well: the page cache of a memory-mapped model is charged to the group, so weights placed in RAM
beyond the limit are evicted and read from the SSD again. The budget is the tightest level's room: `memory.high` (or
`memory.max`) minus what the group holds besides reclaimable page cache. A MoE placement whose RAM part exceeds the
budget is flagged (`ram_overflow_mib`, `ssd_paged_share`) and its decode estimate adds that share at the SSD paging
rate. The profile records the limits under `memory.cgroup_memory_limits`.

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

### Follow-up steps

The subcommands of `optimize.py` that the numbered steps above do not cover. The summary after each name is the
`--help` text. Steps marked **(performance measurement)** time tokens per second and are held while performance
testing is on hold; the others check correctness, load models or write files.

- `quiet`: show the quiet-machine check and exit (see *Quiet machine*). Example: `optimize.py --work-dir <work> quiet`.
- `ram-budget`: free RAM read on a quiet machine, minus what you leave for other apps (see *RAM budget*).
  Example: `optimize.py --work-dir <work> ram-budget`.
- `store-import`: backfill the measurement store from earlier logs and result files (see *Measurement store*).
  Example: `optimize.py --work-dir <work> store-import --logs <logs-dir> --results`.
- `store-export`: flatten the measurement store to CSV. Example: `optimize.py --work-dir <work> store-export --csv <out.csv>`.
- `store-counts`: record counts of the store by kind, model, build and source. Example:
  `optimize.py --work-dir <work> store-counts`.
- `speed-history` **(performance measurement)**: measure every target on the given builds with one fixed protocol and
  append to a CSV (see *Measurement store and speed history*). Example:
  `optimize.py --work-dir <work> speed-history --build <bin> --csv <speeds.csv>`.
- `check-load`: does every model load and answer, every drafter accept drafts, every projector answer an image (see
  *Measurement store and speed history*). Example: `optimize.py --work-dir <work> check-load --bin-dir <bin>`.
- `build-union`: Output 1, one build for all targets (coverage options, measured speed options and the switch
  table). Example: `optimize.py --work-dir <work> build-union`.
- `rebuild-table`: incremental rebuild of the union build after the switch table changed. Example:
  `optimize.py --work-dir <work> rebuild-table`.
- `cleanup-builds`: delete the build directories of the variants that lost; their measurements are kept. Deleting
  build folders needs the user's approval first. Example: `optimize.py --work-dir <work> cleanup-builds`.
- `decide`: recompute the build-option decision from the saved measurements. Example: `optimize.py --work-dir <work> decide`.
- `phantoms`: write the phantom files of the recommended variants that are not downloaded (each costs the model's
  size, on local disk). Example: `optimize.py --work-dir <work> phantoms --dir <phantom-dir>`.
- `probe-compute` **(performance measurement)**: processing speed of llama.cpp's kernels per weight type and backend
  (`test-backend-ops` perf). Example: `optimize.py --work-dir <work> probe-compute --variants <base>:<quant>`.
- `sweep` **(performance measurement)**: tokens per second per variant, KV type and context on synthetic models (random
  weights, no download); see *Measured speed without the weights*. Example:
  `optimize.py --work-dir <work> sweep --variants <base>:<quant> --kv q8_0 --ctx 32768`.
- `kv-bias`: calibrate the per-channel K mean (`llama-kv-mean-center`) from the model's own answers; cached per model and
  build (see *The quality axis*). Example: `optimize.py --work-dir <work> kv-bias --target <name>=<model.gguf>`.
- `kld`: KL divergence of a run option against a reference run (`llama-perplexity`), with the noise floor (see
  *The quality axis*). Example: `optimize.py --work-dir <work> kld --model <model.gguf> --bin-dir <bin> --out <out.json>`.
- `tune-run` **(performance measurement)**: measure run configurations per target model (step 6). Example:
  `optimize.py --work-dir <work> tune-run --target <name>=<model.gguf>`.
- `tune-build` **(performance measurement)**: measure the variants on the targets and choose the build (step 5). Example:
  `optimize.py --work-dir <work> tune-build --target <name>=<model.gguf>`.
- `measure-variants` **(performance measurement, phantoms)**: measure chosen variants that are not downloaded (see
  *models*). Example: `optimize.py --work-dir <work> measure-variants --variants <base>:<quant>`.
- `presets`: questionnaire, preset INI, model tune table and request recipes (step 7). Example:
  `optimize.py --work-dir <work> presets --target <name>=<model.gguf>`.
- `router-test`: one `llama-server` in router mode, swapping models (step 8). Example:
  `optimize.py --work-dir <work> router-test`.
- `recommend`: joint recommendation per base model (variant, build and presets); `--with-phantoms` adds the phantom
  targets of the recommended variants. Example: `optimize.py --work-dir <work> recommend --target <name>=<model.gguf>`.
- `validate-phantom` **(performance measurement)**: phantom versus real speed on downloaded models. Example:
  `optimize.py --work-dir <work> validate-phantom --target <name>=<model.gguf>`.
- `verify-build`: correctness gate: the upstream op tests for the targets' ops on a build. Options `--variant`,
  `--target` and `--with-phantoms`. Example: `optimize.py --work-dir <work> verify-build --target <name>=<model.gguf>`.
- `hook-test`: check that the union build's model-keyed hook picks each model's entry (see *Layer B*). Example:
  `optimize.py --work-dir <work> hook-test --bin-dir <bin>`.
- `report`: render the outputs as markdown (`report.md` in the work directory). Example: `optimize.py --work-dir <work> report`.
- `all`: the whole flow. Example: `optimize.py --work-dir <work> --batch --config <config.json> all`.

### Mixed FA K-V pairs and the refusal of uncompiled pairs

`GGML_CUDA_FA_QUANTS` is built from the pairs the approved run profiles use (the `server_point` K/V types of each
run-tune record; `kv` alone means `kv-kv`, `kv_v` makes a mixed pair), the per-model FlashAttention types the head
dims support, and the config list `fa_pairs` (e.g. `["f16-q8_0"]`). A mixed pair is only built when both types have
FA kernels at the model's head dims. The list is deduplicated, `f16-f16` is first (always compiled), and the build
options record a reason per pair.

Pairs using a type outside cmake's `FA_TYPES` (read from `ggml/cmake/common.cmake`) are dropped with a warning, since
cmake would abort at configure.

The `presets` step reads the build's `FA_QUANTS` feature (`capabilities.backend_features`: the backend registry through
ctypes, which also works for `GGML_BACKEND_DL` installs, else the build tree's `CMakeCache.txt`; the source is
recorded; `llama-bench --list-devices` does not print it) and applies `fa_pair_policy`: `auto` (default) = `refuse`
for the union build this optimizer made and `warn` for any other install; `refuse` drops a configuration whose pair is
not compiled and prints `nearest compiled pair: ...`; `warn`
keeps it (CUDA then converts K and V to f16 at run time, slow but correct). Nearest pair = a compiled pair with the
same K type (alphabetically first), else `f16-f16`. A build that does not report the feature, or reports `all`,
refuses nothing. Limit (follow-up): the presets always write K=V (`cache-type-k` = `cache-type-v`), so mixed pairs
come only from `fa_pairs` or a record with `kv_v`.

## Measured speed without the weights

Three measurements answer "how fast on this machine" for models that are not downloaded:

- **Transfer paths** (`bench/paths.cu`, run by **detect** with `--measure full` and `--ssd-file <a large file>`):
  SSD to RAM and SSD to VRAM with O_DIRECT (1 and 4 threads, 8 MiB reads, double-buffered uploads), pinned RAM to
  VRAM in expert-sized pieces (1 to 8 MiB), and RAM to VRAM while 8 CPU threads stream RAM (with the CPU stream's own
  rate during the copies). The last one shows how much CPU-side expert work slows weight uploads. The results go in
  `profile.json` under `measurements.paths`; the planner's SSD tier uses the O_DIRECT rate.
- **probe-compute** (`--variants <base>:<quant>,...` or `--types q4_k,iq3_s,...`): llama.cpp's own kernels per weight
  type and backend, timed by `test-backend-ops perf`: MUL_MAT (dense) and MUL_MAT_ID (experts) at the decode width
  (n=1) and a prompt width (n=512). The weight bytes per run give the read rate (decode), the FLOPs per run the compute
  rate (prompt). test-backend-ops repeats each op on the same weights, so a matrix that fits in the last-level cache
  (GPU L2, CPU L3) is timed at cache speed; those rows are flagged `cache_resident`. Output: `<work>/compute.json`.
- **kv-bias** (`--target name=path`, `--bin-dir`, `--force`): the per-channel K mean for `--kv-mean-center` (`opt/kvbias.py`).
  The corpus is the model's own greedy answers on 24 seed prompts (`prompts/kvbias_prompts.json`, as
  `make-calib-corpus.sh`) with thinking off (`kvbias_request_extra`); answers are capped at `kvbias_answer_tokens`, and
  continuation rounds run until `kvbias_tokens` are reached; a corpus under `kvbias_min_bytes` is refused; a response or corpus that gzips better than `kvbias_max_gzip_ratio` is rejected as
  repetitive. `llama-kv-mean-center` then runs with the flags the presets serve with (`kvbias_flags`, default
  `-ctk q4_0 -fa on`; `kvbias_env` for the rotation switches), because the file records `kv_mean_center.k_rot` and the
  loader refuses a mismatch. The bias is cached in `<work>/kvbias/<model sha8>/<build id8>/` with a JSON of the corpus
  sha256, flags (not the thread count), the rotation/extension environment as the run saw it, build id (the commit) and
  model sha256, plus a hash of the prompts, request recipe, size rules and server arguments; it is rebuilt when any of
  them changes. Phantom and sparse targets are refused. Each run is a store event
  (`workload.kind` = `kv_bias`). The bias file is never committed.
- **sweep** (`--variants ...`, `--kv q8_0,...`, `--ctx 32768,...`): end-to-end tok/s on a **synthetic model**. The real
  header (from the models step) is written with random but valid blocks of each tensor's type, made by ggml's own
  `ggml_quantize_chunk` (`opt/synth.py`). Float tensors get values by role (`FLOAT_ROLES`): norms near 1.0, a
  recurrent layer's stored decay negative, dt biases, short conv kernels, routers with no common term. The model computes
  garbage, but its kernels, memory traffic and placement are the real model's, and its activations stay finite, so
  tokens spread over the experts as in a real model. Lookup
  tables (token and per-layer embeddings) stay holes, as they are read by rows only. At every point the models step
  planned (per KV type and context: the MoE placement `-ngl 999 -ncmoe <n>` with the most expert layers on the GPU, or
  all on the GPU for a model that fits), it runs an unrecorded warm-up, then `llama-bench` prompt and decode at depth 0
  (with repetitions), then `llama-batched-bench`: parallel requests at a short prompt (`sweep_parallel`, aggregate
  decode tok/s), and the context's KV size shared by n parallel long requests (n from `sweep_parallel`, each prompt
  ctx/n tokens: prefill rate, time to first token, then decode; n = 1 is one request filling the context), so every
  n fits the placement planned for that context. llama-batched-bench keeps no copy of the context state, unlike
  `llama-bench -d`, whose copy (gigabytes at long contexts) would take RAM from the weights. It writes
  `<work>/sweep.json`: every run plus, per context, the fastest setup for one long request, the highest-quality one
  (bits per weight) within `sweep_quality_slack` of it, and the setup with the most aggregate decode throughput over
  parallel long requests. Runs are stored as `synthetic-measured`. The synthetic files are deleted afterwards
  (`keep_synthetic` keeps them); they are written with O_DIRECT in 64 MiB windows, then read once so the page cache
  holds them as a served model's would.
  - **Routing check** (`opt/routecheck.py`, `bench/routestat.cpp`, on by default: `sweep_route_check`). Before a file's
    points, routestat decodes random tokens at depths 0 and 4096. It reads the router's top-k and logits through an
    eval callback and reports the distinct experts chosen against uniform routing, the top-k overlap of consecutive
    tokens, and output logits that are not finite. A synthetic copy whose activations overflow, or whose routing
    collapses to a few experts, is not measured. Such a copy decodes without touching the experts paged out of RAM,
    so it would measure too fast. routestat is built against the headers and libraries of the binaries being measured.
  - **Real files** (`sweep_local_files`: variant to the local first shard). A downloaded variant is measured on its
    real file (never deleted; stored as `measured`). Its runs are kept apart from a synthetic twin's (`fill`), so the
    two can be compared, and the per-context picks use the real one.
  - **Calibration.** MoE runs whose CPU experts all stay in RAM give the CPU decode efficiency (from
    llama-batched-bench's short decode, which decodes as a server does). Runs with experts paged from the SSD then give
    the effective paging rate. The estimate uses it for the paged share in place of the profile's mmap probe.
  - Speculative drafting (MTP, DFlash) cannot be measured this way: random weights give no draft acceptance.

## The quality axis

P1 has no quality measurement. Configurations carry a **quality proxy** (weight bits per element from the tensor mix,
KV bits, drafting on/off) and say so. Quality measurements arrive with the quality suite in a later phase.

### KLD reference runs (`kld --reference-only`, `--base-dir`)

`optimize.py kld` normally runs reference, candidate and noise and deletes the base logits file. With `--base-dir DIR`
(config `kld_base_dir`) the file is kept in DIR as `<model sha8>-<build commit8>-<corpus sha8>-<flags hash>.bin`
(+ `.json` with the reference perplexity) and reused by a later run with the same key (`base_reused: true`).
With `--reference-only` (config `kld_reference_only`) the step stops after the reference run; the result carries
`reference.ppl` / `reference.ppl_err` (llama-perplexity's `Final estimate: PPL` line). The candidate runs with the same
`LLAMA_EXT_MODEL_TUNE=0` pin as the reference unless `--candidate-env LLAMA_EXT_MODEL_TUNE=...` sets it. That pin turns off
only the tune-table lookup; the other extensions have their own switches. Every KLD run gets a scrubbed environment: no
inherited `LLAMA_ARG_*`, `LLAMA_EXT_*` or `GGML_*` variable, only what the step sets (the effective ones and the scrubbed
names are in each run's log, `env_effective` and `env_scrubbed`). `--common-args` may not carry what the reference pins
(KV types, rope/YaRN flags, `--kv-mean-center`, `-lm zero-copy`, any flag of `kld_ref_args`, and the step's own `-m -f -c
--chunks -ub`): such a flag is refused (exit), pass candidate options with `--candidate-args`.

### Retrieval check with generated text (`opt/retrieval.py`)

A long-context check without a dataset or a model call here: the haystack is seeded grammar sentences (or, when the
runner passes `pool`, paragraphs of the model's own output), the needles are "The access code for <word> <word> is
<digits>." sentences. Tasks: `single`, `multikey` (several keys, ask for one), `multivalue` (one key, several values).
`lengths(min_ctx, planned_ctx, reserve)` gives min_ctx doubled up to the planned context minus the reserve;
`build_item(tok, task, depth, length)` fits a prompt to at most that many tokens (within one unit) through a tokenizer
object with `count(text)` (`ServerTokenizer` = the server's `/tokenize`; `WordTokenizer` is the test stub);
`score(item, answer)` needs each expected number as a whole number (plain, or thousands-grouped `1,234,567`; a wrong needle's
value fails single and multikey; multivalue ignores extra values). The runner must send thinking off where it can and score
only `message.content`, never `reasoning_content`; `strip_reasoning` is the safety net (matched blocks, a lone `</think>`,
Harmony final channel, Gemma `<|channel>thought...<channel|>`; an unclosed block = no answer). The target needle sits at
`depth` (`needle_fraction` reports it); other needles are spread at seeded depths. `ServerTokenizer` takes `http://host:port`
or `unix:/path.sock`, raises `TokenizerError` (naming the URL) and needs O(log n) `/tokenize` calls per item (`tokenize_calls`).
The length budget reserves `retrieval_max_tokens` plus the chat-template overhead (measured via `/apply-template`, else
`retrieval_template_reserve`, 64); `verdict(rows)` applies `retrieval_pass` (strict per length). Same seed and config give
byte-identical prompts. Config keys: `retrieval_seed`, `retrieval_depths`, `retrieval_tasks`,
`retrieval_needle_value_digits`, `retrieval_max_tokens`, `retrieval_multi_n`, `retrieval_pass`, `retrieval_multi_min`,
`retrieval_budget_s`, `retrieval_template_reserve`.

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
| `LLAMA_EXT_MODEL_TUNE=0` | the table lookup off (an older build: every extension off); the other extensions have their own switches (e.g. `LLAMA_EXT_ZERO_COPY`) |
| `LLAMA_EXT_TUNE_TABLE=0` | only the table lookup off (the optimizer sets it for its own measurements, so a run uses exactly the settings it records) |

Build-time switches of this tree:

| Switch | Kind | Effect |
|---|---|---|
| `LLAMA_EXT_MODEL_TUNE` (CMake option, default OFF; env `0` turns it off at run time) | include switch, then run-time | compiles the model-keyed hook; OFF is upstream (`check_ext_off.py`) |
| `LLAMA_EXT_MODEL_TUNE_TABLE` (CMake, a file path) | include switch | the generated table the hook is compiled with; the committed stub is empty |
| `LLAMA_EXT_DFLASH_GATED` | **removed** | not a live switch: the 2026-12-13 upstream sync dropped it, and Spark DSpark runs upstream's own loader |

The other `LLAMA_EXT_*` switches are not on the `build-optimizer` branch: `LLAMA_EXT_SERVER_DISK_STORE` (disk-backed
prompt store) and `LLAMA_EXT_SPEC_POLICY` (draft policy) live on unmerged worktree branches of the fork.

Gated DFlash drafters (Spark2.5 DSpark: a per-head attention output gate and `fc_norm`) load through upstream's
own dflash loader since upstream #34316; the earlier `LLAMA_EXT_DFLASH_GATED` switch is gone.

### Rope-scaling facts

`modelinfo.facts_from_header` keeps the raw `rope` dict and adds `rope_scaling`: the GGUF's `<arch>.rope.scaling.*` keys
(`type`, `factor`, `original_context_length`, `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow`,
`yarn_log_multiplier`); keys the file lacks are absent, so `{}` means no scaling. In the `models` output
`specs.rope_scaling` is the reconciliation record `{gguf, card, source, conflict[, message]}`: `gguf` is that dict (or null),
`card` is the base card's `extension` (or null), `source` is `both`, `gguf` or `card` (`gguf` with a null card when neither
states anything), and `conflict` is true (with a message) when both state a type or factor and they differ. A conflict is
reported, never resolved.

### YaRN arguments (`opt/longctx.py`)

`longctx.yarn_args(ctx, facts, policy)` gives the rope flags for a requested context. At or below native the planner adds
no YaRN flags; when the GGUF itself states YaRN (`rope.scaling.type yarn`, factor > 1) llama.cpp applies it there without
flags, so the on state is labelled `yarn: True` (`source: file`) and the off state passes `--rope-scaling none`. Above native, with the `yarn` toggle on and an extension stated (the card's `extension`, else the GGUF's
`rope.scaling` keys), the flags are `--rope-scaling yarn --rope-scale S --yarn-orig-ctx O`: `ratio` (default) takes the
smallest multiple of `yarn_scale_step` at or above `ctx / orig_ctx` (YaRN scales from the original training context;
native when `orig_ctx` is unknown), capped at the factor; `card` takes the factor. The
largest context is `O x factor`, capped at the maximum the card states when it states one (`max_ctx`, from "extensible
up to N tokens" or a serving example's max length on a YaRN line, `models.stated_max_ctx`; `cap_by` names the source); beyond it, or with the toggle off, the context is infeasible and `max_ctx` is the
native one (or the extension's largest context when the toggle is off). Config keys: `yarn`, `yarn_scale_policy`,
`yarn_scale_step`. The `yarn` feature in `opt/features.py` takes its requirements from this function.

### KV-cache options (`opt/longctx.py`)

`longctx.kv_options(build_caps, facts, cfg)` lists the KV configurations as `{k, v, bias, nkvo, coverage, notes}`.
`build_caps` carries `kv_types` (what `--cache-type-k` accepts), `fa_quants` (the CUDA backend's FA_QUANTS feature) and
optionally `flags`. It gives a uniform pair for each accepted type (`pq2_0m` only when the build accepts it), mixed pairs
only when `k-v` is in FA_QUANTS, KV4+bias (`q4_0` with `--kv-mean-center FNAME` / `LLAMA_ARG_KV_MEAN_CENTER`) and a `-nkvo`
twin of each non-bias option (config key `kv_nkvo`; its note says whether attention reads host K/V copies is unverified).
Coverage is `compiled` when the build has the FA pair (or compiles every pair, or has no CUDA backend), `needs build coverage`
when its FA_QUANTS lacks the pair, and `unknown` when a CUDA build does not report FA_QUANTS (`flow.build_fa_caps`).

`tune-run --dry-only --stages C` runs only the dry part of stage C (the placement fit and `kv_slopes`, llama-fit-params projections): no
llama-server or llama-bench run. It merges `placement`, `kv_slopes` and `kv_slopes_dry: true` into an existing record and leaves its
measured stages alone; other stages are refused (exit 2). `--bin-dir` points tune-run at a build (default: the session's union build);
a missing build directory exits 2 with "build dir <path> is missing: re-run build-union or pass --bin-dir".

Stage C of `tune-run` also runs `opt/kvslope.py`: two `llama-fit-params --fit-print on` dry runs per KV option at the two
`slope_ctx_points` (the option's `-ctk/-ctv`, `--kv-mean-center <cached bias>` for KV4+bias, `-nkvo`), on the stage-A placement.
The result is `kv_slopes` in `runtune.json`: `{ctx_points, base_args, options: [...]}`, one record per option with `key`
(`k-v[+bias][+nkvo]`), `k`, `v`, `bias`, `nkvo`, `coverage`, `args`, and in bytes `vram_per_token`, `ram_per_token`, `fixed_vram`,
`fixed_ram` (the part that does not grow with the context), `model_vram`, `compute_vram`, `model_ram`, `compute_ram`, and the
compute buffers' own growth `compute_vram_per_token` / `compute_vram_fixed` / `compute_ram_per_token` / `compute_ram_fixed`
(the KQ mask is a [n_kv, n_ubatch] graph input, so compute grows with the context too). VRAM is the
GPU device's context column, RAM the Host column (where `-nkvo` puts the KV cache). The bias option is `skipped` with a reason when
the kv-bias step has no cached file for the model and build (`kvslope.find_bias` never generates one); a failed dry run is also a
`skipped` record. Config key `kv_slope_ub` sets the dry runs' `-ub` (default: the build's; `ub_source` records which, including
the 512 fallback when the build reports none).

### Context plan (`opt/longctx.py`)

`longctx.plan(options, facts, toggles, budgets, cfg, model)` turns the stage-C `kv_slopes` options into configurations. Per YaRN
toggle state (`yarn`: on, off or both) and KV option the limit is `min(VRAM limit, RAM-budget limit, native or orig_ctx x factor)`,
rounded down to `ctx_round` tokens. The VRAM limit is `(free VRAM - margin - unaccounted VRAM - model - compute fixed - fixed) /
(vram_per_token + compute_vram_per_token)`; the RAM limit does the same with the Host column against the RAM budget (the `-nkvo`
case). A slope record without compute slopes (made before they were fitted) gives a plan warning. The on state emits
configurations at or below native only when the file states YaRN (above). Every configuration the reduction keeps is then
checked with one dry projection at its planned context (`flow.plan_projector`: the KV-slope runs' build and `base_args` plus the
configuration's flags; config `plan_verify`, `plan_verify_tries`): one that does not fit is re-bounded (`rebound_from`,
`bound_by: dry projection (...)`) or dropped with the reason, and `verified`/`verify_log` record it. Each configuration carries the
slope runs' `base_args` and `ub`, which `long-check` starts its server with (`arg_sources` in the grid names each choice); a
configuration whose FA pair the build does not compile is skipped by `long-check` unless `--config-name` names it. A stale RAM
budget (`ram_budget_stale`, `ram_budget_warning`) is logged by `recommend` and `long-check` and copied into their output. Each configuration carries `name`
(`<model><preset_separator>long-<N>k`, `-yarn` appended when on), the flags (YaRN flags + the option's `-ctk/-ctv`, bias, `-nkvo`),
`bound_by`, and the empty slots `kld_cost` and `retrieval_verdict` that P1a-T10 and P1a-T09 fill. Dominated configurations are
dropped (same YaRN state and bias flag, at least the context and KV bits, no extra `-nkvo`); speed is not compared while the
performance hold lasts, and `flow.pareto_merge` cannot be reused here because it needs measured decode speed. A request in
`budgets["requests"]` that no configuration holds is listed in `infeasible_requests` with the nearest feasible context and its bound.

`all` runs `kv-bias`, `tune-run`, the context plan, stage Q (the short-context KLD of every lossy option of the plan, `kld`), stage L
(`long-check`) and `presets`, then writes `all_summary.json` and `all_summary.md` (planned context, confirmed context = the largest
length up to which every checked length passed (D1: a failing length caps the configuration), KLD cost and noise verdict, retrieval
verdict per configuration; no speeds). kv-bias runs first because stage C skips the KV-bias option when no bias is cached
(`kvslope.run`), so a first install would otherwise never plan or check it. A failing step is recorded under `failed` in the summary
(exit 1); a failed tune-run stops the flow before presets. Each step is skipped by config `all_skip` (names `tune-run`, `kv-bias`,
`kld`, `long-check`, `presets`) or by answering no. Interactively it asks the steps, then the KLD budget (D2, `kld_budget`: options
above it are listed under "other options" with their cost) and the multi-needle share of the retrieval rule (D1,
`retrieval_multi_min`), and after the plan the long-check time budget (D5, `retrieval_budget_s`, with an estimate when each model's
earlier grids measured a prefill rate); in batch these come from config. A stale RAM budget is decided first, before any step: asked
(default no) or, in batch, refused with exit 2 unless `all_stale_budget_ok` is true. `all --dry` (config `all_dry`) loads no model,
runs no llama-fit-params projection (the plan is labelled unverified) and only reports.

## Hugging Face

Official API and resolver URLs only, one request at a time with a minimum gap, cached responses, back-off on HTTP 429
using the `RateLimit` header. The token is optional (anonymous works), read from `HF_TOKEN`, `--config hf_token_file`
or `$HF_HOME/token`, never printed or logged, and sent only to huggingface.co. Gated repos are used only with access;
otherwise the tool prints the URL to accept the terms. Weights are downloaded only after you confirm.

## OFF equals upstream (`check_ext_off.py`)

With every ext switch off, the tree must compile to upstream's code. `tools/optimizer/tests/check_ext_off.py` checks
that against a base revision:

```sh
python3 -I tools/optimizer/tests/check_ext_off.py --base 0a67ae52c --build-dir build-updates/base-off --scratch <scratch dir>
```

`--build-dir` is a configured OFF build (its `compile_commands.json` gives each file its defines and include dirs; a
build that names another tree, lacks `CMAKE_CUDA_ARCHITECTURES`, or defines a checked option is refused, exit 2). For
every C/C++/CUDA source that mentions an option, the base revision's text and the working copy are preprocessed with the
options undefined, and they must match. A file new since the base must compile to nothing. The output line of each file
says `identical`, `new file: compiles to nothing`, or `DIFFERS` with the first differing line. CUDA files are also
preprocessed for each device arch of the build.

The option names come from `tools/optimizer/tests/ext_options.txt`: one name per line, `#` comments allowed. A new ext
switch needs one line there, and nothing else in the script. OFF means "not defined", never `0`. `--option NAME` adds a
name for one run.

A changed source file that mentions no option is not preprocessed, so a guard removed entirely would go unseen. Such a
file (a fix that applies to every build, or a test) must be listed in `tools/optimizer/tests/ext_unconditional.txt` as
`path  # reason`; the reason is required. Any other changed file fails with `UNCHECKED`. A listed file that is no longer
changed is reported as stale. The list is per file: a later ext-only edit to a listed file is not preprocessed either,
so remove the entry (or guard the edit and let the file mention the option) when such a file gets option-specific code.

Limits: each file is preprocessed with the tree's copies of the headers it includes, so an unguarded change inside a
header that only shows through its includers is caught only when the header itself preprocesses differently (a header
whose text changed but that preprocesses to nothing counts as differing). Only the build's own view is checked (its
`-march`/CPU flags and its CUDA architectures), not other CPU variants or a scalar build.

Exit codes: 0 when every file is identical or new and empty and nothing is unchecked; 1 when a file differs or a changed
file is unchecked; 2 for usage errors and refusals. The unit tests of the script are in `test_optimizer.py`
(`TCheckExtOff`), on a fake git repo with a C++ file, a header and a CUDA file.

## Running on the production machine (`deploy/run_on_target.sh`)

A runbook for a machine that can't be reached from the development machine. Copy `tools/optimizer/` to it and run,
without root:

    deploy/run_on_target.sh --work <work> --config <config.json> --target <name>=<model.gguf> [--tune]

Dry run on a machine without a build or models (what P1-T18b does): add `--skip-build --bin-dir <any dir>`,
`--detect-measure none` (device enumeration only, no benchmark) and `--skip-quiet`. `--skip-build` skips build-options,
build and verify-build (it has no `--bin-dir`); each skip is printed. Without `--target`, check-load is skipped too.

Steps, in order, each logged to `<work>/deploy/logs/<step>.log`: `detect --measure quick --redact`, `quiet`,
`build-options`, `build-union` (the build), `verify-build`, `check-load` (only with `--target`), and with `--tune`
also `tune-run` and `presets`. `--tune` is off by default because it measures speed (the script says so before it
starts). The first failing step stops the run; the bundle of what exists is still written.

The result is `<work>/deploy/bundle_<date>.tar.gz`: the redacted profile, the logs and the measurement store records, all
passed through `opt/redact.py` (host and user names, home and other absolute paths, device UUIDs). `deploy/redact_bundle.py`
fails the run if any of them is left; `REDACT_EXTRA=name1,name2` adds names to remove. Bring the archive back; nothing
in it becomes a default elsewhere.

The script uses no network. For an offline configure keep the CCCL checkout in the config's `fetchcontent_dir` (or pass
`FETCHCONTENT_SOURCE_DIR_CCCL=<dir>` to CMake); every path comes from the arguments. Self-test:
`python3 -I tests/test_deploy_redaction.py`.

## Lint (gate step 3)

One command runs the lint step of the push gate, offline:

```sh
bash tools/optimizer/tests/lint.sh --base origin/build-optimizer   # the files changed since that revision
bash tools/optimizer/tests/lint.sh --all                            # every Python and shell file under tools/optimizer
```

It runs four steps, each printed as `== <step> ==`:

1. **flake8** on `tools/optimizer`, with `max-line-length` and `ignore` read from the tree's `.flake8`. The tree's
   `.flake8` excludes `tools/`, so the script passes `--isolated` and the two settings explicitly.
2. **editorconfig-checker 3.0.3** on the changed files.
3. **clang-format 18.1.8** on the changed C/C++/CUDA hunks only. Each hunk is checked with `clang-format --lines`
   (the range is formatted, and the output must equal the file). It prints `clang-format ok: <file>:<range>` or
   `clang-format DIFFERS: <file>:<range>`. Upstream's hand-aligned tables (`src/llama-arch.*`) are not reformatted: a
   `DIFFERS` there is reported and must be explained, not fixed.
4. **shellcheck** on the changed shell scripts (all of them with `--all`).

Expected on a clean tree: every step prints `ok` (or `no changed files`) and the last line is `lint: all steps
passed`, exit code 0. On failure the exit code is 1 and the last line is `lint FAILED: <step names>`.

The tools run through `uvx --offline`, so nothing is downloaded. They must already be in the uv cache; if the cache is
empty, the first run needs the user's approval. Set `UV_CACHE_DIR` to the uv cache that holds the tools if it is
not the default one. The script writes no files.

## Push gate runner (`tests/run_gate.py`)

Steps 1-4 of the push gate as one unattended command (unit tests, `check_ext_off.py`, `lint.sh`, `test-backend-ops`
per op on the ON build, `hook-test` and `check-load`). It writes `gate.json` and one log per check next to it and exits
0 only when every check passed:

```sh
python3 -I tools/optimizer/tests/run_gate.py --on ON_BUILD --off OFF_BUILD --base REV --ops OP,OP \
    --targets-args FILE --work-dir SESSION --out gate.json [--config FILE] [--ignore-load]
```

- `--config FILE` is passed as `optimize.py`'s global `--config` to `hook-test` and `check-load`, so a gate run can use a
  config with the machine's own paths.
- `--ignore-load` is passed as `optimize.py`'s global `--ignore-load` to the same two steps. They otherwise wait for a
  quiet machine and fail when it stays busy. A run that used it is tagged `"ignore_load": true` in `gate.json` and in
  both step records, so it is visibly not a quiet-machine run. `--config` is recorded as `"config"`.

Without either option the behaviour is unchanged. The script never builds, installs, pushes or deletes anything.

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
