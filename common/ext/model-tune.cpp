// Model-keyed tuned switches (tools/optimizer, "layer B"). See model-tune.h.

#ifdef LLAMA_EXT_MODEL_TUNE

#    include "model-tune.h"

#    include "common.h"
#    include "ggml.h"
#    include "gguf.h"
#    include "log.h"

#    include <algorithm>
#    include <cstdlib>
#    include <cstring>
#    include <string>
#    include <vector>

namespace {

struct tune_entry {
    uint64_t     fingerprint;
    const char * label;
    const char * defaults;  // "key=value;..." llama-level defaults
    const char * env;       // "NAME=VALUE;..." ggml toggles
    const char * tier;      // "weights=vram;kv=vram" placement tiers (reserved: RAM/SSD spill lands later)
};

#    define LLAMA_TUNE_ENTRY(fp, label, defaults, env, tier) { fp, label, defaults, env, tier },
const tune_entry k_tune_table[] = {
#    include LLAMA_EXT_MODEL_TUNE_TABLE
    { 0, nullptr, nullptr, nullptr, nullptr },
};
#    undef LLAMA_TUNE_ENTRY

uint64_t fnv1a(uint64_t h, const std::string & s) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::pair<std::string, std::string>> split_kv(const char * s) {
    std::vector<std::pair<std::string, std::string>> out;
    if (s == nullptr) {
        return out;
    }
    std::string str(s);
    size_t      pos = 0;
    while (pos < str.size()) {
        size_t end = str.find(';', pos);
        if (end == std::string::npos) {
            end = str.size();
        }
        const std::string item = str.substr(pos, end - pos);
        const size_t      eq   = item.find('=');
        if (eq != std::string::npos && eq > 0) {
            out.emplace_back(item.substr(0, eq), item.substr(eq + 1));
        }
        pos = end + 1;
    }
    return out;
}

bool env_set(const char * name) {
    const char * v = getenv(name);
    return v != nullptr;
}

void set_env_no_overwrite(const std::string & name, const std::string & value) {
    if (env_set(name.c_str())) {
        return;
    }
#    ifdef _WIN32
    _putenv_s(name.c_str(), value.c_str());
#    else
    setenv(name.c_str(), value.c_str(), 0);
#    endif
}

bool kv_type_from_str(const std::string & s, ggml_type & t) {
    static const struct {
        const char * name;
        ggml_type    type;
    } types[] = {
        { "f32",  GGML_TYPE_F32  },
        { "f16",  GGML_TYPE_F16  },
        { "bf16", GGML_TYPE_BF16 },
        { "q8_0", GGML_TYPE_Q8_0 },
        { "q4_0", GGML_TYPE_Q4_0 },
        { "q4_1", GGML_TYPE_Q4_1 },
        { "q5_0", GGML_TYPE_Q5_0 },
        { "q5_1", GGML_TYPE_Q5_1 },
    };

    for (const auto & e : types) {
        if (s == e.name) {
            t = e.type;
            return true;
        }
    }
    return false;
}

}  // namespace

bool common_ext_model_fingerprint(const std::string & path, uint64_t & fingerprint, std::string & arch) {
    ggml_context *   meta = nullptr;
    gguf_init_params ip   = { /*no_alloc =*/true, /*ctx =*/&meta };
    gguf_context *   ctx  = gguf_init_from_file(path.c_str(), ip);
    if (ctx == nullptr) {
        return false;
    }
    const int64_t kid = gguf_find_key(ctx, "general.architecture");
    arch              = kid >= 0 ? gguf_get_val_str(ctx, kid) : "";
    std::vector<std::string> rows;
    const int64_t            n = gguf_get_n_tensors(ctx);
    rows.reserve(n);
    for (int64_t i = 0; i < n; i++) {
        const char *        name = gguf_get_tensor_name(ctx, i);
        const ggml_tensor * t    = ggml_get_tensor(meta, name);
        if (t == nullptr) {
            continue;
        }
        rows.push_back(std::string(name) + ":" + std::to_string((int) t->type) + ":" + std::to_string(t->ne[0]) + "," +
                       std::to_string(t->ne[1]) + "," + std::to_string(t->ne[2]) + "," + std::to_string(t->ne[3]) +
                       ";");
    }
    std::sort(rows.begin(), rows.end());
    uint64_t h = 14695981039346656037ULL;
    h          = fnv1a(h, "lmt1|" + arch + "|");
    for (const auto & r : rows) {
        h = fnv1a(h, r);
    }
    fingerprint = h;
    gguf_free(ctx);
    ggml_free(meta);
    return true;
}

const char * common_ext_model_tune_apply(common_params & params) {
    // LLAMA_EXT_MODEL_TUNE=0 and LLAMA_EXT_TUNE_TABLE=0 both turn off only this table lookup; the tree's other
    // extensions keep their own run-time switches (e.g. LLAMA_EXT_ZERO_COPY)
    // (measuring tools run exactly the settings they record, with the other extensions still on)
    const char * off = getenv("LLAMA_EXT_MODEL_TUNE");
    if (off != nullptr && strcmp(off, "0") == 0) {
        return nullptr;
    }
    const char * table_off = getenv("LLAMA_EXT_TUNE_TABLE");
    if (table_off != nullptr && strcmp(table_off, "0") == 0) {
        return nullptr;
    }
    // idempotent per process and model file: a tool may call it before resolving its own 'auto' settings, and
    // common_init_result calls it again
    static std::string  applied_path;
    static const char * applied_label = nullptr;
    if (!params.model.path.empty() && params.model.path == applied_path) {
        return applied_label;
    }
    if (params.model.path.empty() || k_tune_table[0].label == nullptr) {
        return nullptr;
    }
    uint64_t    fp = 0;
    std::string arch;
    if (!common_ext_model_fingerprint(params.model.path, fp, arch)) {
        return nullptr;
    }
    const tune_entry * e = nullptr;
    for (const auto & x : k_tune_table) {
        if (x.label != nullptr && x.fingerprint == fp) {
            e = &x;
            break;
        }
    }
    if (e == nullptr) {
        LOG_INF("%s: model fingerprint %016llx (%s) not in the tune table; upstream defaults\n", __func__,
                (unsigned long long) fp, arch.c_str());
        return nullptr;
    }
    LOG_INF("%s: model fingerprint %016llx matched tune entry '%s'\n", __func__, (unsigned long long) fp, e->label);

    for (const auto & [name, value] : split_kv(e->env)) {
        const bool had = env_set(name.c_str());
        set_env_no_overwrite(name, value);
        LOG_INF("%s:   env %s=%s%s\n", __func__, name.c_str(), had ? getenv(name.c_str()) : value.c_str(),
                had ? " (kept: already set)" : "");
    }

    const common_params defaults{};
    const int32_t       default_threads = common_cpu_get_num_math();
    for (const auto & [key, value] : split_kv(e->defaults)) {
        bool applied = false;
        if (key == "n_ubatch" && params.n_ubatch == defaults.n_ubatch && !env_set("LLAMA_ARG_UBATCH")) {
            params.n_ubatch = std::stoi(value);
            applied         = true;
        } else if (key == "n_batch" && params.n_batch == defaults.n_batch && !env_set("LLAMA_ARG_BATCH")) {
            params.n_batch = std::stoi(value);
            applied        = true;
        } else if (key == "n_ctx" && params.n_ctx == defaults.n_ctx && !env_set("LLAMA_ARG_CTX_SIZE")) {
            params.n_ctx = std::stoi(value);
            applied      = true;
        } else if (key == "cache_type_k" && params.cache_type_k == defaults.cache_type_k &&
                   !env_set("LLAMA_ARG_CACHE_TYPE_K")) {
            applied = kv_type_from_str(value, params.cache_type_k);
        } else if (key == "cache_type_v" && params.cache_type_v == defaults.cache_type_v &&
                   !env_set("LLAMA_ARG_CACHE_TYPE_V")) {
            applied = kv_type_from_str(value, params.cache_type_v);
        } else if (key == "n_threads" && params.cpuparams.n_threads == default_threads &&
                   !env_set("LLAMA_ARG_THREADS")) {
            const bool batch_follows   = params.cpuparams_batch.n_threads == params.cpuparams.n_threads;
            params.cpuparams.n_threads = std::stoi(value);
            if (batch_follows && !env_set("LLAMA_ARG_THREADS_BATCH")) {
                params.cpuparams_batch.n_threads = params.cpuparams.n_threads;
            }
            applied = true;
        } else if (key == "n_threads_batch" && !env_set("LLAMA_ARG_THREADS_BATCH")) {
            params.cpuparams_batch.n_threads = std::stoi(value);
            applied                          = true;
        } else if (key == "n_parallel" && (params.n_parallel <= 0 || params.n_parallel == defaults.n_parallel) &&
                   !env_set("LLAMA_ARG_N_PARALLEL")) {
            // the measured configuration's slot count; -1 (auto) counts as not set
            params.n_parallel = std::stoi(value);
            applied           = true;
        } else if (key == "fit" && params.fit_params == defaults.fit_params && !env_set("LLAMA_ARG_FIT")) {
            params.fit_params = value == "on";
            applied           = true;
        } else if (key == "n_gpu_layers" && params.n_gpu_layers == defaults.n_gpu_layers &&
                   !env_set("LLAMA_ARG_N_GPU_LAYERS")) {
            params.n_gpu_layers = value == "all" ? -2 : std::stoi(value);
            applied             = true;
        } else if (key == "flash_attn" && params.flash_attn_type == defaults.flash_attn_type &&
                   !env_set("LLAMA_ARG_FLASH_ATTN")) {
            params.flash_attn_type = value == "on"  ? LLAMA_FLASH_ATTN_TYPE_ENABLED :
                                     value == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED :
                                                      LLAMA_FLASH_ATTN_TYPE_AUTO;
            applied                = true;
        }
        LOG_INF("%s:   default %s=%s%s\n", __func__, key.c_str(), value.c_str(),
                applied ? "" : " (kept the given value)");
    }
    if (params.n_batch < params.n_ubatch) {
        params.n_batch = params.n_ubatch;
    }
    if (e->tier != nullptr && e->tier[0] != '\0') {
        LOG_INF("%s:   tier %s (informational until the RAM/SSD tiers land)\n", __func__, e->tier);
    }
    applied_path  = params.model.path;
    applied_label = e->label;
    return e->label;
}

#endif  // LLAMA_EXT_MODEL_TUNE
