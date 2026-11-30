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

### Quiet machine

Before any measurement the tool checks the load average, the top CPU consumers, GPU utilisation and the processes
holding the GPU, and memory pressure (PSI). Interactive mode warns and offers to wait, run anyway or abort; batch mode
waits up to `max_wait_s` and then needs `--ignore-load`. **A benchmark never starts while another process holds the
GPU**; `--ignore-load` only waives the CPU and memory conditions. The thresholds are config keys (`quiet`).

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
   agreement with the no-draft output), vision projector placement, and which reasoning controls the server honours.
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
call is once per process and model file. Router presets can also
set `env.GGML_* = value` per model. With the switch OFF (default) the build behaves exactly as upstream. The committed
`common/ext/model-tune-table.inc` is an empty stub; generated tables are machine-specific and stay in the work dir.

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
| `catalog/` | a starting list of Hugging Face model ids (re-checked live before use) |
| `tests/` | unit tests (`python3 -I -m unittest discover tools/optimizer/tests`) |
