// Stub model tune table (empty). Only used with -DLLAMA_EXT_MODEL_TUNE=ON.
//
// The installer (tools/optimizer) generates the real table on the target machine from the user's models and the
// tune results, writes it OUTSIDE the source tree, and points -DLLAMA_EXT_MODEL_TUNE_TABLE=<path> at it. A generated
// table is machine-specific and must never be committed.
//
// Format, one line per model file:
//   LLAMA_TUNE_ENTRY(<fingerprint>ULL, "<label>", "<llama-level defaults>", "<ggml env toggles>", "<tiers>")
// Example with placeholder values (not a tuned result):
//   LLAMA_TUNE_ENTRY(0x0123456789abcdefULL, "example-model", "n_ubatch=256;cache_type_k=q8_0;cache_type_v=q8_0;n_threads=8",
//                    "GGML_CUDA_PTQ1_J128=0", "weights=vram;kv=vram")
