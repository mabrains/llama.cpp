<!-- SPDX-License-Identifier: MIT -->
<!-- Part of the Basalt-derived quality suite; see LICENSE-basalt. -->
# quality_suite: the projector `llama-qsuite`

Method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo). Basalt's licence is in
`LICENSE-basalt` in this directory (sha256 `93e7240a1399b9cea1a65918ea14baea87d4f1fea60262afaaefca081a80df15`, byte-identical to Basalt's `LICENSE`; Basalt commit `8ae27925`).
Adapted source files carry a four-line SPDX and credit header.

`llama-qsuite` is built only with `-DLLAMA_EXT_TOOLS=ON` (default OFF = upstream: an OFF configure never reads this folder).
It links against `libllama` and `llama-common` only. The Python reference builder and scorer (`*.py`) live next to it.

## Usage

    llama-qsuite <selftest|corpus|reference|project|dump> [--qs-* options] [llama.cpp common options]

The common options are parsed as for `llama-perplexity`. Placement must be pinned, or the tool refuses with exit 2:
`--fit off`, `-ngl N`, `-fa on|off`, `-c N` (one `n_ctx` for all runs), `-dev D` (or `-dev none`), and `-sm none` or `-ts`
when more than one offload device is listed. Every decode goes through `common_batch` and `llama_process`.

| Mode | Options | Input | Output |
|---|---|---|---|
| selftest | none, no model | none | `SELFTEST <name> PASS/FAIL` lines |
| corpus | `--qs-prompts --qs-out --qs-max-new kind=N --qs-max-new-default --qs-max-len --qs-min-new` | prompts JSONL | corpus JSONL (greedy text, template of the GGUF, thinking off) |
| reference | `--qs-corpus --qs-out --qs-mode serve|batch --qs-roles --qs-tau --qs-cap --qs-tail --qs-seed` | corpus JSONL | QSRF rows |
| project | `--qs-request --qs-out --qs-mode serve|batch` | QSRQ request | QSPJ rows |
| dump | same as project | QSRQ request | QSDP raw logits |

Every model file (all shards) is hashed; `--qs-model-sha256 HEX` is checked against shard 1, and `--qs-skip-hash 1` trusts it or a `SHA256SUMS` entry instead (source `given`/`sums-file`). `serve` mode decodes the prompt in `n_batch` chunks and then one token at a
time (how a server computes); `batch` decodes every position with logits at every position.

Exit codes: 0 ok, 1 load/decode/IO failure, 2 usage or refusal, 3 vocabulary mismatch. Every output `<file>` has a sidecar
`<file>.json` (also on failure) with the arguments, the scrubbed-name environment (LLAMA_, GGML_, CUDA_, OMP_), the effective
settings, the devices, the model and vocabulary sha256 and the binary identity: `projector_sha256` hashes the executable and every
mapped `libllama*`/`libggml*` file (text: exe hash, then one `<file> <sha256>` line per file, sorted).

## Numerics

fp32 logits, log-softmax in double. The head is the shortest descending prefix with cumulative probability >= 1 - tau (cap, k >= 1).
The leftover bucket is summed directly outside the head (never 1 - sum(head)). Eight seeded tail samples (splitmix64) per row
make the bucket estimator unbiased. The formats and the gates are in `docs/plans/contracts/P5-T15_quality_suite_spec.md` and
`P5-T16.md` of the project's planning documents.

## Notes (P5-T18 review)

- `lq_zero_rows` in the `project` sidecar counts every row whose f32 leftover is 0, including rows whose reference `Lp` is 0 too. Read it as an
  upper bound; the scorer does not use it.
- `self_project` accepts a stored leftover of 0 against a projected 2^-149 (the projector's floor) and reports the count as
  `lq_floor_exception_rows`.
- The bias check compares stored f32 log-probs with the double ones within `1e-6 + 0.5 ulp_f32(|lp|)`.
- A session gives the controls the reference's recorded environment (it holds `LLAMA_EXT_MODEL_TUNE=0`). A candidate named in
  `--expect-identical` also gets the reference's `LLAMA_EXT_MODEL_TUNE` unless its own `--candidate-env` sets it; other candidates run with
  only their own `--candidate-env`.
