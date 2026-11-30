#pragma once

// Model-keyed tuned switches (tools/optimizer, "layer B"). Compiled only with -DLLAMA_EXT_MODEL_TUNE=ON.
//
// The installer (tools/optimizer) writes a table of entries keyed by a fingerprint of the GGUF tensor table and
// compiles it in (CMake LLAMA_EXT_MODEL_TUNE_TABLE). At model load the fingerprint of the model file is looked up;
// on a match its switch set is applied:
//   - ggml environment toggles (the GGML_* switches the backends read), never overriding a variable
//     the user or a router preset already set;
//   - llama-level defaults (ubatch, batch, KV types, context, slots, threads, flash attention, fit, GPU layers), only for
//     options the user left at their default and did not set through LLAMA_ARG_* variables.
// No match, or LLAMA_EXT_MODEL_TUNE=0 in the environment: nothing changes (upstream behaviour).

#ifdef LLAMA_EXT_MODEL_TUNE

#    include <cstdint>
#    include <string>

struct common_params;

// FNV-1a 64 over "lmt1|<general.architecture>|" followed by every tensor of the (first) GGUF file sorted by name as
// "<name>:<ggml type id>:<ne0>,<ne1>,<ne2>,<ne3>;". tools/optimizer/opt/tunetable.py computes the same value.
bool common_ext_model_fingerprint(const std::string & path, uint64_t & fingerprint, std::string & arch);

// Look up params.model.path and apply the matched switch set. Returns the matched label, or nullptr.
const char * common_ext_model_tune_apply(common_params & params);

#endif  // LLAMA_EXT_MODEL_TUNE
