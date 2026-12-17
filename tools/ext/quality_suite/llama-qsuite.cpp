// SPDX-License-Identifier: MIT
// Adapted from Basalt tools/quality_suite/llama_project.cpp (https://github.com/jesdga95/basalt, commit 8ae27925).
// Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
// Changes for llama.cpp: a tool of this tree (common_params, common_batch, llama_process) with the modes selftest, corpus,
// reference, project and dump, fp32 log-probs, a direct leftover bucket, seeded tail samples, pinned placement and a binary
// identity. The changes are under the llama.cpp licence (MIT, the ggml authors).
//
// llama-qsuite <mode> [--qs-* options] [llama.cpp common options]
// The whole body is inside LLAMA_EXT_TOOLS, so with the option undefined this file preprocesses to nothing.

#ifdef LLAMA_EXT_TOOLS

#    if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#        error "llama-qsuite writes little-endian files with raw integer and float stores"
#    endif

#    include "arg.h"
#    include "build-info.h"
#    include "chat.h"
#    include "common.h"
#    include "gguf.h"
#    include "json.h"
#    include "llama.h"

#    include <fcntl.h>
#    include <pwd.h>
#    include <sys/stat.h>
#    include <unistd.h>

#    include <algorithm>
#    include <atomic>
#    include <cerrno>
#    include <chrono>
#    include <clocale>
#    include <cmath>
#    include <cstdint>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <ctime>
#    include <fstream>
#    include <functional>
#    include <map>
#    include <numeric>
#    include <set>
#    include <sstream>
#    include <string>
#    include <thread>
#    include <vector>

extern char ** environ;

// exit codes
enum {
    QS_OK      = 0,
    QS_FAIL    = 1,  // load, decode or I/O failure
    QS_REFUSED = 2,  // usage or refusal
    QS_VOCAB   = 3,  // the request's vocabulary differs from the model's
};

// ---------------------------------------------------------------------------------------------------------------------
// sha256 (own implementation, no dependency)

struct sha256_state {
    uint32_t h[8];
    uint64_t len;
    uint8_t  buf[64];
    size_t   nbuf;
};

static const uint32_t SHA256_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static uint32_t sha256_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static void sha256_init(sha256_state & s) {
    static const uint32_t init[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    std::memcpy(s.h, init, sizeof(init));
    s.len  = 0;
    s.nbuf = 0;
}

static void sha256_block(sha256_state & s, const uint8_t * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3], e = s.h[4], f = s.h[5], g = s.h[6], h = s.h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        const uint32_t ch  = (e & f) ^ (~e & g);
        const uint32_t t1  = h + S1 + ch + SHA256_K[i] + w[i];
        const uint32_t S0  = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h                  = g;
        g                  = f;
        f                  = e;
        e                  = d + t1;
        d                  = c;
        c                  = b;
        b                  = a;
        a                  = t1 + t2;
    }
    s.h[0] += a;
    s.h[1] += b;
    s.h[2] += c;
    s.h[3] += d;
    s.h[4] += e;
    s.h[5] += f;
    s.h[6] += g;
    s.h[7] += h;
}

static void sha256_update(sha256_state & s, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    s.len += n;
    while (n > 0) {
        if (s.nbuf == 0 && n >= 64) {
            sha256_block(s, p);
            p += 64;
            n -= 64;
            continue;
        }
        const size_t take = std::min(n, 64 - s.nbuf);
        std::memcpy(s.buf + s.nbuf, p, take);
        s.nbuf += take;
        p += take;
        n -= take;
        if (s.nbuf == 64) {
            sha256_block(s, s.buf);
            s.nbuf = 0;
        }
    }
}

static std::string sha256_final(sha256_state & s) {
    const uint64_t bits = s.len * 8;
    const uint8_t  one  = 0x80;
    sha256_update(s, &one, 1);
    const uint8_t zero = 0;
    while (s.nbuf != 56) {
        sha256_update(s, &zero, 1);
    }
    uint8_t tail[8];
    for (int i = 0; i < 8; ++i) {
        tail[i] = (uint8_t) (bits >> (56 - 8 * i));
    }
    sha256_update(s, tail, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(out + 8 * i, 9, "%08x", s.h[i]);
    }
    return std::string(out, 64);
}

static std::string sha256_bytes(const void * data, size_t n) {
    sha256_state s;
    sha256_init(s);
    sha256_update(s, data, n);
    return sha256_final(s);
}

static bool sha256_file(const std::string & path, std::string & hex) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    sha256_state         s;
    std::vector<uint8_t> buf(1 << 20);
    sha256_init(s);
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
        sha256_update(s, buf.data(), n);
    }
    const bool ok = !std::ferror(f);
    std::fclose(f);
    if (ok) {
        hex = sha256_final(s);
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// small helpers: JSON text, time, files

static std::string js(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\r':
                o += "\\r";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += (char) c;
                }
        }
    }
    return o + "\"";
}

static std::string ji(long long v) {
    return std::to_string(v);
}

static std::string jb(bool v) {
    return v ? "true" : "false";
}

static std::string jd(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char b[40];
    std::snprintf(b, sizeof(b), "%.17g", v);
    return b;
}

static std::string base_name(const std::string & p) {
    const size_t i = p.find_last_of('/');
    return i == std::string::npos ? p : p.substr(i + 1);
}

static std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm           tm;
    gmtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

static void print_credit(FILE * f) {
    std::fprintf(f, "Method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo)\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// numerics: log-softmax, head cut, direct leftover, splitmix64, tail samples

static void log_softmax_row(const float * logits, int n_vocab, std::vector<double> & lp, int & argmax) {
    float mx = logits[0];
    argmax   = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > mx) {
            mx     = logits[i];
            argmax = i;
        }
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp((double) logits[i] - (double) mx);
    }
    const double lse = (double) mx + std::log(sum);
    lp.resize(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        lp[i] = (double) logits[i] - lse;
    }
}

// the shortest prefix (descending lp, ties to the smaller id) with cumulative probability >= 1 - tau, at most cap, at least 1
static void head_cut(const std::vector<double> & lp, double tau, int cap, std::vector<int32_t> & ids) {
    const int            n_vocab = (int) lp.size();
    const int            n       = std::max(1, std::min(cap, n_vocab));
    std::vector<int32_t> idx(n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    auto before = [&](int32_t a, int32_t b) {
        return lp[a] > lp[b] || (lp[a] == lp[b] && a < b);
    };
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), before);
    ids.clear();
    double cum = 0.0;
    for (int k = 0; k < n; ++k) {
        ids.push_back(idx[k]);
        cum += std::exp(lp[idx[k]]);
        if (cum >= 1.0 - tau) {
            break;
        }
    }
}

// the mass outside the head, summed directly in ascending id order (never as 1 - sum(head))
static double tail_mass(const std::vector<double> & lp, const std::vector<int32_t> & head) {
    std::vector<uint8_t> in_head(lp.size(), 0);
    for (int32_t id : head) {
        in_head[id] = 1;
    }
    double s = 0.0;
    for (size_t j = 0; j < lp.size(); ++j) {
        if (!in_head[j]) {
            s += std::exp(lp[j]);
        }
    }
    return s;
}

static uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double splitmix64_unit(uint64_t & state) {
    return (double) (splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

// picks one tail id per uniform u (u sorted ascending): the first tail id with cumulative c > u * Lp, else the last tail id
// with p > 0. The ids come out in ascending order and may repeat.
static void tail_pick(const std::vector<double> &  lp,
                      const std::vector<int32_t> & head,
                      double                       Lp,
                      const std::vector<double> &  us,
                      std::vector<int32_t> &       out) {
    std::vector<uint8_t> in_head(lp.size(), 0);
    for (int32_t id : head) {
        in_head[id] = 1;
    }
    out.clear();
    size_t  d    = 0;
    double  c    = 0.0;
    int32_t last = -1;
    for (size_t j = 0; j < lp.size() && d < us.size(); ++j) {
        if (in_head[j]) {
            continue;
        }
        const double p = std::exp(lp[j]);
        if (p > 0.0) {
            last = (int32_t) j;
        }
        c += p;
        while (d < us.size() && c > us[d] * Lp) {
            out.push_back((int32_t) j);
            ++d;
        }
    }
    while (d < us.size()) {
        out.push_back(last);
        ++d;
    }
}

static void tail_sample(const std::vector<double> &  lp,
                        const std::vector<int32_t> & head,
                        double                       Lp,
                        int                          m,
                        uint64_t                     seed,
                        int32_t                      conv,
                        int32_t                      pos,
                        std::vector<int32_t> &       out) {
    uint64_t            state = seed ^ ((uint64_t) (uint32_t) conv << 32) ^ (uint64_t) (uint32_t) pos;
    std::vector<double> us(m);
    for (int i = 0; i < m; ++i) {
        us[i] = splitmix64_unit(state);
    }
    std::sort(us.begin(), us.end());
    tail_pick(lp, head, Lp, us, out);
}

// ---------------------------------------------------------------------------------------------------------------------
// prompt fix-up, refusals

static void prompt_fixup(std::vector<llama_token> & toks,
                         llama_token                bos,
                         bool                       add_eos,
                         llama_token                eos,
                         bool &                     bos_dedup,
                         bool &                     eos_dropped) {
    bos_dedup   = false;
    eos_dropped = false;
    if (bos != LLAMA_TOKEN_NULL && toks.size() >= 2 && toks[0] == bos && toks[1] == bos) {
        toks.erase(toks.begin());
        bos_dedup = true;
    }
    if (add_eos && eos != LLAMA_TOKEN_NULL && !toks.empty() && toks.back() == eos) {
        toks.pop_back();
        eos_dropped = true;
    }
}

struct refusal_inputs {
    bool                  fit_params        = false;
    int32_t               n_gpu_layers      = 0;
    llama_flash_attn_type flash_attn        = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    int32_t               n_ctx             = 1;
    int32_t               longest           = 0;      // longest input sequence (0 = unknown yet)
    bool                  has_encoder       = false;
    bool                  extra_files       = false;  // --lora, --control-vector: files that are not hashed
    bool                  network_fetch     = false;  // -hf, --model-url, -hft ... (local files only)
    int32_t               n_offload_devices = 0;
    llama_split_mode      split_mode        = LLAMA_SPLIT_MODE_NONE;
    bool                  tensor_split_zero = true;
    bool                  task_prompt       = false;  // -f / -p
    bool                  kl_divergence     = false;
    bool                  logits_file       = false;  // --kl-divergence-base / --save-all-logits
    bool                  chunks            = false;
    bool                  ppl_stride        = false;
    bool                  hellaswag         = false;
    bool                  winogrande        = false;
    bool                  multiple_choice   = false;
};

// the refusals as a pure function: empty = ok, else one line naming the flag
static std::string refusal_reason(const refusal_inputs & r) {
    if (r.extra_files) {
        return "refused: --lora and --control-vector load files that are not part of the model identity";
    }
    if (r.network_fetch) {
        return "refused: network-fetch options (-hf, --hf-file, --hf-token, --model-url, --docker-repo) are not "
               "allowed, "
               "use a local file with -m";
    }
    if (r.fit_params) {
        return "refused: --fit off is required (placement must not depend on free memory)";
    }
    if (r.n_gpu_layers == -1) {
        return "refused: -ngl must be explicit (auto placement depends on free memory)";
    }
    if (r.flash_attn == LLAMA_FLASH_ATTN_TYPE_AUTO) {
        return "refused: -fa on|off must be explicit (auto depends on the device)";
    }
    if (r.n_ctx <= 0) {
        return "refused: -c N is required (one n_ctx for the reference and all runs)";
    }
    if (r.longest > r.n_ctx) {
        return "refused: -c " + std::to_string(r.n_ctx) + " is smaller than the longest sequence " +
               std::to_string(r.longest);
    }
    if (r.n_offload_devices > 1 && r.split_mode != LLAMA_SPLIT_MODE_NONE && r.tensor_split_zero) {
        return "refused: more than one offload device needs -sm none or -ts (the default split depends on free memory)";
    }
    if (r.task_prompt) {
        return "refused: -f / -p (a llama-perplexity task flag)";
    }
    if (r.kl_divergence) {
        return "refused: --kl-divergence (a llama-perplexity task flag)";
    }
    if (r.logits_file) {
        return "refused: --kl-divergence-base / --save-all-logits (a llama-perplexity task flag)";
    }
    if (r.chunks) {
        return "refused: --chunks (a llama-perplexity task flag)";
    }
    if (r.ppl_stride) {
        return "refused: --ppl-stride (a llama-perplexity task flag)";
    }
    if (r.hellaswag) {
        return "refused: --hellaswag (a llama-perplexity task flag)";
    }
    if (r.winogrande) {
        return "refused: --winogrande (a llama-perplexity task flag)";
    }
    if (r.multiple_choice) {
        return "refused: --multiple-choice (a llama-perplexity task flag)";
    }
    if (r.has_encoder) {
        return "refused: a model with an encoder is not supported";
    }
    return "";
}

static int count_offload_devices(const common_params & params) {
    int n = 0;
    if (!params.devices.empty()) {
        for (auto * d : params.devices) {
            n += d != nullptr;
        }
        return n;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        n += t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    return n;
}

static refusal_inputs fill_refusal_inputs(const common_params & params) {
    refusal_inputs r;
    r.fit_params        = params.fit_params;
    r.n_gpu_layers      = params.n_gpu_layers;
    r.flash_attn        = params.flash_attn_type;
    r.n_ctx             = params.n_ctx;
    r.n_offload_devices = count_offload_devices(params);
    r.split_mode        = params.split_mode;
    for (int i = 0; i < 128; ++i) {
        if (params.tensor_split[i] != 0.0f) {
            r.tensor_split_zero = false;
        }
    }
    r.task_prompt     = !params.prompt.empty();
    r.kl_divergence   = params.kl_divergence;
    r.logits_file     = !params.logits_file.empty();
    r.chunks          = params.n_chunks != -1;
    r.ppl_stride      = params.ppl_stride != 0;
    r.hellaswag       = params.hellaswag;
    r.winogrande      = params.winogrande;
    r.multiple_choice = params.multiple_choice;
    r.extra_files     = !params.lora_adapters.empty() || !params.control_vectors.empty();
    r.network_fetch   = !params.model.url.empty() || !params.model.hf_repo.empty() || !params.model.hf_file.empty() ||
                      !params.model.docker_repo.empty();
    return r;
}

// refusals that can be decided before the model is loaded; longest is the longest input sequence
static std::string check_params(const common_params & params, const std::string & mode, int longest) {
    (void) mode;
    refusal_inputs r = fill_refusal_inputs(params);
    r.longest        = longest;
    return refusal_reason(r);
}

// ---------------------------------------------------------------------------------------------------------------------
// argument split

static bool split_args(int argc, char ** argv, std::map<std::string, std::string> & qs, std::vector<char *> & rest) {
    static const std::set<std::string> known = {
        "prompts", "out",  "max-new", "max-new-default", "max-len",      "min-new",   "corpus", "mode", "roles", "tau",
        "cap",     "tail", "seed",    "request",         "model-sha256", "skip-hash",
    };
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--qs-", 5) != 0) {
            rest.push_back(argv[i]);
            continue;
        }
        const std::string key = argv[i] + 5;
        if (!known.count(key)) {
            std::fprintf(stderr, "error: unknown option %s\n", argv[i]);
            return false;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s needs one value\n", argv[i]);
            return false;
        }
        const std::string val = argv[++i];
        if (key == "max-new") {
            std::string & s = qs[key];
            s += (s.empty() ? "" : ",") + val;
        } else {
            qs[key] = val;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// request IO

struct qs_row {
    int32_t              pos = 0;
    int32_t              k   = 0;
    int32_t              m   = 0;
    std::vector<int32_t> ids;  // k head ids, then m tail sample ids
};

struct qs_seq {
    int32_t                  n_prompt   = 0;
    int32_t                  conv_index = 0;
    std::vector<llama_token> toks;
    std::vector<qs_row>      rows;
};

struct qs_request {
    uint32_t            n_vocab = 0;
    uint32_t            flags   = 0;
    std::string         vocab_sha;
    std::vector<qs_seq> seqs;
};

static bool rd(FILE * f, void * p, size_t n) {
    return std::fread(p, 1, n, f) == n;
}

static bool read_request(const std::string & path, qs_request & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "error: cannot open request %s\n", path.c_str());
        return false;
    }
    bool     ok = true;
    char     magic[4];
    uint32_t version = 0, n_seq = 0;
    char     sha[64];
    ok = ok && rd(f, magic, 4) && std::memcmp(magic, "QSRQ", 4) == 0;
    ok = ok && rd(f, &version, 4) && version == 1;
    ok = ok && rd(f, &out.n_vocab, 4) && rd(f, &out.flags, 4) && rd(f, sha, 64) && rd(f, &n_seq, 4);
    std::fseek(f, 0, SEEK_END);
    const long long fsz = std::ftell(f);
    std::fseek(f, 84, SEEK_SET);
    if (!ok || n_seq > (1u << 24) || (long long) n_seq * 16 > fsz) {
        std::fprintf(stderr, "error: bad request header in %s\n", path.c_str());
        std::fclose(f);
        return false;
    }
    out.vocab_sha.assign(sha, 64);
    out.seqs.resize(n_seq);
    for (auto & s : out.seqs) {
        int32_t n_tok = 0, n_rows = 0;
        ok = ok && rd(f, &n_tok, 4) && rd(f, &s.n_prompt, 4) && rd(f, &s.conv_index, 4);
        if (!ok || n_tok < 0 || n_tok > (1 << 28) || 4LL * n_tok > fsz || s.n_prompt < 0 || s.n_prompt > n_tok) {
            ok = false;
            break;
        }
        s.toks.resize(n_tok);
        ok = ok && (n_tok == 0 || rd(f, s.toks.data(), 4 * (size_t) n_tok)) && rd(f, &n_rows, 4);
        if (!ok || n_rows < 0 || n_rows > n_tok) {
            ok = false;
            break;
        }
        s.rows.resize(n_rows);
        int32_t prev = -1;
        for (auto & r : s.rows) {
            ok = ok && rd(f, &r.pos, 4) && rd(f, &r.k, 4) && rd(f, &r.m, 4);
            if (!ok || r.k < 0 || r.m < 0 || 4LL * ((long long) r.k + r.m) > fsz || r.k > (1 << 24) ||
                r.m > (1 << 24) || r.pos <= prev || r.pos >= n_tok - 1) {
                std::fprintf(stderr,
                             "error: refused: a request row has pos >= n_tok-1, k or m < 0, or is not ascending\n");
                std::fclose(f);
                return false;
            }
            prev = r.pos;
            r.ids.resize((size_t) r.k + r.m);
            ok = ok && (r.ids.empty() || rd(f, r.ids.data(), 4 * r.ids.size()));
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            break;
        }
    }
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "error: truncated or malformed request %s\n", path.c_str());
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// output writers

static bool g_write_error = false;

static void wr(FILE * f, const void * p, size_t n) {
    if (n > 0 && std::fwrite(p, 1, n, f) != n) {
        g_write_error = true;
    }
}

// closes an output file; false when any write or the close failed
static bool close_out(FILE * f) {
    const bool bad = std::ferror(f) != 0 || g_write_error;
    return std::fclose(f) == 0 && !bad;
}

static void write_header(FILE * f, const char * magic, uint32_t n_vocab, uint64_t n_rows) {
    const uint32_t version = 1, reserved = 0;
    wr(f, magic, 4);
    wr(f, &version, 4);
    wr(f, &n_vocab, 4);
    wr(f, &reserved, 4);
    wr(f, &n_rows, 8);
}

struct proj_row {
    float              leftover  = 0;
    float              target_lp = 0;
    int32_t            top1      = 0;
    std::vector<float> lp;
};

static void write_qspj_row(FILE * f, const proj_row & r) {
    wr(f, &r.leftover, 4);
    wr(f, &r.target_lp, 4);
    wr(f, &r.top1, 4);
    wr(f, r.lp.data(), 4 * r.lp.size());
}

struct ref_row {
    int32_t              seq = 0, pos = 0;
    float                leftover = 0, target_lp = 0;
    int32_t              top1 = 0;
    std::vector<int32_t> head_ids, tail_ids;
    std::vector<float>   head_lp, tail_lp;
};

static void write_qsrf_row(FILE * f, const ref_row & r) {
    const int32_t k = (int32_t) r.head_ids.size(), m = (int32_t) r.tail_ids.size();
    wr(f, &r.seq, 4);
    wr(f, &r.pos, 4);
    wr(f, &k, 4);
    wr(f, &m, 4);
    wr(f, &r.leftover, 4);
    wr(f, &r.target_lp, 4);
    wr(f, &r.top1, 4);
    wr(f, r.head_ids.data(), 4 * (size_t) k);
    wr(f, r.head_lp.data(), 4 * (size_t) k);
    wr(f, r.tail_ids.data(), 4 * (size_t) m);
    wr(f, r.tail_lp.data(), 4 * (size_t) m);
}

static void write_qsdp_row(FILE * f, int32_t seq, int32_t pos, const float * logits, int n_vocab) {
    wr(f, &seq, 4);
    wr(f, &pos, 4);
    wr(f, logits, 4 * (size_t) n_vocab);
}

// ---------------------------------------------------------------------------------------------------------------------
// sidecar

struct sidecar {
    std::vector<std::pair<std::string, std::string>> f;  // key, raw JSON value

    void set(const std::string & key, const std::string & raw) {
        for (auto & kv : f) {
            if (kv.first == key) {
                kv.second = raw;
                return;
            }
        }
        f.emplace_back(key, raw);
    }
};

static bool write_sidecar(const std::string & path, const sidecar & s) {
    std::string txt = "{\n";
    for (size_t i = 0; i < s.f.size(); ++i) {
        txt += "  " + js(s.f[i].first) + ": " + s.f[i].second + (i + 1 < s.f.size() ? ",\n" : "\n");
    }
    txt += "}\n";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    wr(f, txt.data(), txt.size());
    return close_out(f);
}

struct binary_file {
    std::string file;
    std::string sha;
};

// the exe and every libllama* / libggml* file it has mapped (also backend modules loaded at run time)
// returns projector_sha256 (empty on failure). The hashed text is: exe hash, then "<file> <sha>" per file, one per line.
static std::string binary_identity(std::vector<binary_file> & files) {
    files.clear();
    std::string exe;
    if (!sha256_file("/proc/self/exe", exe)) {
        return "";
    }
    std::set<std::string> paths;
    std::ifstream         maps("/proc/self/maps");
    std::string           line;
    while (std::getline(maps, line)) {
        const size_t slash = line.find('/');
        if (slash == std::string::npos) {
            continue;
        }
        std::string path    = line.substr(slash);
        const bool  deleted = path.size() > 10 && path.compare(path.size() - 10, 10, " (deleted)") == 0;
        if (deleted) {
            path.erase(path.size() - 10);
        }
        const std::string b = base_name(path);
        if (deleted && (b.compare(0, 8, "libllama") == 0 || b.compare(0, 7, "libggml") == 0)) {
            std::fprintf(stderr, "error: a mapped library was deleted or replaced: %s\n", b.c_str());
            return "";
        }
        if (deleted) {
            continue;
        }
        if (b.compare(0, 8, "libllama") == 0 || b.compare(0, 7, "libggml") == 0) {
            paths.insert(path);
        }
    }
    for (const auto & p : paths) {
        binary_file bf;
        bf.file = base_name(p);
        if (!sha256_file(p, bf.sha)) {
            return "";
        }
        files.push_back(bf);
    }
    std::sort(files.begin(), files.end(), [](const binary_file & a, const binary_file & b) {
        return a.file < b.file || (a.file == b.file && a.sha < b.sha);
    });
    std::string text = exe + "\n";
    for (const auto & bf : files) {
        text += bf.file + " " + bf.sha + "\n";
    }
    return sha256_bytes(text.data(), text.size());
}

static std::string vocab_sha256(const llama_vocab * vocab) {
    sha256_state s;
    sha256_init(s);
    const int n = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < n; ++i) {
        const char * t = llama_vocab_get_text(vocab, i);
        if (t) {
            sha256_update(s, t, std::strlen(t));
        }
        const char z = 0;
        sha256_update(s, &z, 1);
    }
    return sha256_final(s);
}

static std::string strip_url(const std::string & v);

static std::string env_json() {
    std::map<std::string, std::string> kv;
    for (char ** e = environ; e && *e; ++e) {
        const std::string s = *e;
        const size_t      q = s.find('=');
        if (q == std::string::npos) {
            continue;
        }
        const std::string name = s.substr(0, q);
        if (name.compare(0, 6, "LLAMA_") != 0 && name.compare(0, 5, "GGML_") != 0 && name.compare(0, 5, "CUDA_") != 0 &&
            name.compare(0, 4, "OMP_") != 0) {
            continue;
        }
        if (name.find("TOKEN") != std::string::npos || name.find("KEY") != std::string::npos ||
            name.find("SECRET") != std::string::npos || name.find("PASSWORD") != std::string::npos ||
            name.find("AUTH") != std::string::npos) {
            continue;
        }
        kv[name] = strip_url(s.substr(q + 1));
    }
    std::string o     = "{";
    bool        first = true;
    for (const auto & p : kv) {
        o += std::string(first ? "" : ", ") + js(p.first) + ": " + js(p.second);
        first = false;
    }
    return o + "}";
}

// option names that fetch from the network. Only option-name tokens are matched (never values), normalised like the parser
// does: a "--" name has "_" turned into "-", and anything after "=" is cut.
static std::string option_name(const std::string & arg) {
    if (arg.size() < 2 || arg[0] != '-') {
        return "";
    }
    std::string n = arg.substr(0, arg.find('='));
    if (n.compare(0, 2, "--") == 0) {
        std::replace(n.begin(), n.end(), '_', '-');
    }
    return n;
}

static bool is_network_option(const std::string & arg) {
    static const std::set<std::string> names = {
        "-hf",          "-hfr",  "--hf-repo",       "-hff", "--hf-file",     "-hft",
        "--hf-token",   "-mu",   "--model-url",     "-dr",  "--docker-repo", "-mmu",
        "--mmproj-url", "--rpc", "--spec-draft-hf", "-hfd", "-hfrd",         "--hf-repo-draft",
    };
    return names.count(option_name(arg)) > 0;
}

// the name of an environment variable that would start a download in the parser, or ""
static std::string network_env_name() {
    for (char ** e = environ; e && *e; ++e) {
        const std::string s = *e;
        const size_t      q = s.find('=');
        if (q == std::string::npos || q + 1 >= s.size()) {
            continue;
        }
        const std::string name = s.substr(0, q);
        if (name == "LLAMA_ARG_RPC") {
            return name;
        }
        if (name.compare(0, 10, "LLAMA_ARG_") != 0 || name.find("PRIVATE_URLS") != std::string::npos) {
            continue;
        }
        if (name.find("_HF") != std::string::npos || name.find("URL") != std::string::npos ||
            name.find("DOCKER") != std::string::npos) {
            return name;
        }
    }
    return "";
}

// a llama.cpp config.ini (read silently by the parser) that could carry any option
static std::string config_ini_found() {
    std::vector<std::string> paths = { "/etc/llama.cpp/config.ini" };
    const char *             xdg   = std::getenv("XDG_CONFIG_HOME");
    const char *             home  = std::getenv("HOME");
    if (xdg && *xdg) {
        paths.push_back(std::string(xdg) + "/llama.cpp/config.ini");
    } else {
        std::string h = home && *home ? home : "";
        if (h.empty()) {
            const struct passwd * pw = getpwuid(getuid());
            h                        = pw && pw->pw_dir ? pw->pw_dir : "";
        }
        if (!h.empty()) {
            paths.push_back(h + "/.config/llama.cpp/config.ini");
        }
    }
    for (const auto & p : paths) {
        if (access(p.c_str(), F_OK) == 0) {
            return p;
        }
    }
    return "";
}

static bool is_secret_option(const std::string & arg) {
    if (arg.empty() || arg[0] != '-') {
        return false;
    }
    std::string name = arg.substr(0, arg.find('='));
    for (auto & c : name) {
        c = (char) std::tolower((unsigned char) c);
    }
    for (const char * w : { "token", "key", "secret", "password", "auth" }) {
        if (name.find(w) != std::string::npos) {
            return true;
        }
    }
    return name == "-hft";
}

// "https://user:pass@host/p?sig=x#f" -> "https://host/p"
static std::string strip_url(const std::string & v) {
    if (v.compare(0, 7, "http://") != 0 && v.compare(0, 8, "https://") != 0) {
        return v;
    }
    std::string  o = v;
    const size_t q = o.find_first_of("?#");
    if (q != std::string::npos) {
        o.erase(q);
    }
    const size_t sch = o.find("://") + 3;
    const size_t sl  = o.find('/', sch);
    const size_t at  = o.rfind('@', sl == std::string::npos ? std::string::npos : sl);
    if (at != std::string::npos && at >= sch) {
        o.erase(sch, at + 1 - sch);
    }
    return o;
}

// the arguments as stored in the sidecar: secret option values redacted, URL userinfo and query removed
static std::vector<std::string> redact_argv(const std::vector<std::string> & in) {
    std::vector<std::string> out;
    bool                     hide_next = false;
    for (const auto & a : in) {
        if (hide_next) {
            out.push_back("<redacted>");
            hide_next = false;
            continue;
        }
        if (is_secret_option(a)) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                out.push_back(a.substr(0, eq + 1) + "<redacted>");
            } else {
                out.push_back(a);
                hide_next = true;
            }
            continue;
        }
        const size_t eq = a.find('=');
        if (a.compare(0, 2, "--") == 0 && eq != std::string::npos) {
            out.push_back(a.substr(0, eq + 1) + strip_url(a.substr(eq + 1)));
        } else {
            out.push_back(strip_url(a));
        }
    }
    return out;
}

static std::string argv_json(int argc, char ** argv) {
    std::vector<std::string> in;
    for (int i = 1; i < argc; ++i) {
        in.push_back(argv[i]);
    }
    const auto  red = redact_argv(in);
    std::string o   = "[";
    for (size_t i = 0; i < red.size(); ++i) {
        o += std::string(i ? ", " : "") + js(red[i]);
    }
    return o + "]";
}

static const char * fa_name(llama_flash_attn_type t) {
    return t == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : t == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : "auto";
}

static const char * split_name(llama_split_mode m) {
    return m == LLAMA_SPLIT_MODE_NONE ? "none" : m == LLAMA_SPLIT_MODE_LAYER ? "layer" : "row";
}

// the facts of the run that exist before the model is loaded
static void fill_sidecar_params(sidecar & sc, const common_params & params) {
    std::string all = "[";
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * d = ggml_backend_dev_get(i);
        all += std::string(i ? ", " : "") + "{\"name\": " + js(ggml_backend_dev_name(d)) +
               ", \"description\": " + js(ggml_backend_dev_description(d)) + "}";
    }
    sc.set("devices", all + "]");
    std::string used  = "[";
    bool        first = true;
    for (auto * d : params.devices) {
        used += std::string(first ? "" : ", ") + js(d ? ggml_backend_dev_name(d) : "none");
        first = false;
        if (!d) {
            break;
        }
    }
    sc.set("devices_used", used + "]");
    sc.set("split_mode", js(split_name(params.split_mode)));
    sc.set("main_gpu", ji(params.main_gpu));
    std::string ts = "[";
    for (size_t i = 0; i < llama_max_devices() && i < 128; ++i) {
        ts += std::string(i ? ", " : "") + jd(params.tensor_split[i]);
    }
    sc.set("tensor_split", ts + "]");
    sc.set("type_k", js(ggml_type_name(params.cache_type_k)));
    sc.set("type_v", js(ggml_type_name(params.cache_type_v)));
    sc.set("flash_attn", js(fa_name(params.flash_attn_type)));
    sc.set("n_gpu_layers", ji(params.n_gpu_layers));
    sc.set("fit_params", jb(params.fit_params));
    std::string ov = "[";
    first          = true;
    for (const auto & o : params.tensor_buft_overrides) {
        if (!o.pattern) {
            break;
        }
        ov += std::string(first ? "" : ", ") + "{\"pattern\": " + js(o.pattern) +
              ", \"buft\": " + js(o.buft ? ggml_backend_buft_name(o.buft) : "") + "}";
        first = false;
    }
    sc.set("tensor_overrides", ov + "]");
    sc.set("n_threads", ji(params.cpuparams.n_threads));
}

static bool fill_sidecar_model(sidecar &             sc,
                               const common_params & params,
                               llama_context *       ctx,
                               const llama_vocab *   vocab,
                               const std::string &   model_sha) {
    sc.set("model_file", js(base_name(params.model.path)));
    sc.set("model_sha256", js(model_sha));
    sc.set("n_vocab", ji(llama_vocab_n_tokens(vocab)));
    sc.set("vocab_sha256", js(vocab_sha256(vocab)));
    sc.set("build_commit", js(llama_commit()));
    sc.set("build_number", ji(llama_build_number()));
    std::vector<binary_file> files;
    const std::string        psha = binary_identity(files);
    sc.set("projector_sha256", js(psha));
    std::string bf = "[";
    for (size_t i = 0; i < files.size(); ++i) {
        bf +=
            std::string(i ? ", " : "") + "{\"file\": " + js(files[i].file) + ", \"sha256\": " + js(files[i].sha) + "}";
    }
    sc.set("binary_files", bf + "]");
    sc.set("n_ctx", ji(llama_n_ctx(ctx)));
    sc.set("n_batch", ji(llama_n_batch(ctx)));
    sc.set("n_ubatch", ji(llama_n_ubatch(ctx)));
    return !psha.empty();
}

static bool is_hex64(const std::string & h) {
    if (h.size() != 64) {
        return false;
    }
    for (char c : h) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

// SHA256SUMS lookup for one model file: the file's own folder, then up to two folders above it, stopping at the folder
// that holds REVISION.txt. An entry matches by its exact relative path (from the SUMS folder) or by the same realpath.
static bool sums_lookup(const std::string & path, std::string & hex, std::string & err) {
    char *      rp   = realpath(path.c_str(), nullptr);
    std::string real = rp ? rp : path;
    std::free(rp);
    std::string dir = real.substr(0, real.find_last_of('/'));
    for (int up = 0; up < 3 && !dir.empty(); ++up) {
        std::ifstream sums(dir + "/SHA256SUMS");
        if (sums) {
            const std::string rel = real.size() > dir.size() + 1 ? real.substr(dir.size() + 1) : base_name(real);
            std::string       line;
            while (std::getline(sums, line)) {
                std::istringstream ss(line);
                std::string        h, n;
                if (!(ss >> h >> n)) {
                    continue;
                }
                if (!n.empty() && n[0] == '*') {
                    n = n.substr(1);
                }
                if (n.compare(0, 2, "./") == 0) {
                    n = n.substr(2);
                }
                bool match = n == rel;
                if (!match && n.find('/') != std::string::npos) {
                    char * rn = realpath((dir + "/" + n).c_str(), nullptr);
                    match     = rn && real == rn;
                    std::free(rn);
                }
                if (match) {
                    if (!is_hex64(h)) {
                        err = "the SHA256SUMS entry of " + rel + " is not a sha256";
                        return false;
                    }
                    hex = h;
                }
            }
        }
        if (access((dir + "/REVISION.txt").c_str(), F_OK) == 0) {
            break;
        }
        const size_t sl = dir.find_last_of('/');
        if (sl == std::string::npos || sl == 0) {
            break;
        }
        dir = dir.substr(0, sl);
    }
    return true;
}

// the identity of one model file. By default the file is hashed, and a differing given value or SHA256SUMS entry fails.
// With skip_hash the given or SHA256SUMS value is trusted: source is "given" or "sums-file" (else "computed").
static bool resolve_model_sha(const std::string & path,
                              const std::string & given,
                              bool                skip_hash,
                              std::string &       sha,
                              std::string &       source,
                              std::string &       err) {
    if (!given.empty() && !is_hex64(given)) {
        err = "--qs-model-sha256 must be 64 lower-case hex digits";
        return false;
    }
    const std::string file = base_name(path);
    std::string       sums_hex;
    if (!sums_lookup(path, sums_hex, err)) {
        return false;
    }
    if (!given.empty() && !sums_hex.empty() && given != sums_hex) {
        err = "--qs-model-sha256 differs from the SHA256SUMS entry of " + file;
        return false;
    }
    if (skip_hash) {
        if (!given.empty()) {
            sha    = given;
            source = "given";
        } else if (!sums_hex.empty()) {
            sha    = sums_hex;
            source = "sums-file";
        } else {
            err = "--qs-skip-hash needs --qs-model-sha256 or a SHA256SUMS entry naming " + file;
            return false;
        }
        return true;
    }
    // hashes are cached by (realpath, size, mtime_ns, inode) within the process
    static std::map<std::string, std::string> cache;
    std::string                               key;
    struct stat                               sb;
    if (stat(path.c_str(), &sb) == 0) {
        char * rp = realpath(path.c_str(), nullptr);
        key       = std::string(rp ? rp : path) + "|" + std::to_string((long long) sb.st_size) + "|" +
              std::to_string((long long) sb.st_mtim.tv_sec) + "." + std::to_string((long long) sb.st_mtim.tv_nsec) +
              "|" + std::to_string((unsigned long long) sb.st_ino);
        std::free(rp);
    }
    std::string h;
    auto        it = key.empty() ? cache.end() : cache.find(key);
    if (it != cache.end()) {
        h = it->second;
    } else {
        if (!sha256_file(path, h)) {
            err = "cannot read the model file " + file;
            return false;
        }
        if (!key.empty()) {
            cache[key] = h;
        }
    }
    if ((!given.empty() && given != h) || (!sums_hex.empty() && sums_hex != h)) {
        err = "the sha256 of " + file + " differs from the given or SHA256SUMS value";
        return false;
    }
    sha    = h;
    source = "computed";
    return true;
}

// every file the loader opens for this model: shard 1, its -NNNNN-of-MMMMM siblings, and the --shard/--ple files
static bool model_file_list(const common_params & params, std::vector<std::string> & out, std::string & err) {
    out.clear();
    const std::string & first = params.model.path;
    out.push_back(first);
    gguf_init_params gp = { /*no_alloc =*/true, /*ctx =*/nullptr };
    gguf_context *   g  = gguf_init_from_file(first.c_str(), gp);
    if (!g) {
        err = "cannot read the GGUF header of " + base_name(first);
        return false;
    }
    int     count = 1, no = 1;
    int64_t k = gguf_find_key(g, "split.count");
    if (k >= 0 && gguf_get_kv_type(g, k) != GGUF_TYPE_UINT16) {
        gguf_free(g);
        err = "split.count in the GGUF header is not a uint16";
        return false;
    }
    if (k >= 0) {
        count = (int) gguf_get_val_u16(g, k);
    }
    k = gguf_find_key(g, "split.no");
    if (k >= 0 && gguf_get_kv_type(g, k) != GGUF_TYPE_UINT16) {
        gguf_free(g);
        err = "split.no in the GGUF header is not a uint16";
        return false;
    }
    if (k >= 0) {
        no = (int) gguf_get_val_u16(g, k) + 1;  // split.no is zero-based
    }
    gguf_free(g);
    if (count > 1) {
        // as the loader does: split_no of shard 1 is 0, and llama_split_path is zero-based
        char prefix[1024];
        if (no != 1 || llama_split_prefix(prefix, sizeof(prefix), first.c_str(), 0, count) <= 0) {
            err = "the model is split but shard 1 has no -00001-of-NNNNN file name";
            return false;
        }
        for (int i = 0; i < count; ++i) {
            char path[1024];
            llama_split_path(path, sizeof(path), prefix, i, count);
            if (std::string(path) != first) {
                out.push_back(path);
            }
        }
    }
    // as the loader does: a --shard file replaces a backbone sibling of the same base name; every other path is appended
    // (exact duplicates dropped), so two extras with one base name are both listed
    const size_t             n_backbone = out.size();
    std::vector<std::string> extras;
    for (const auto & sh : params.model.shards) {
        bool replaced = false;
        for (size_t i = 1; i < n_backbone; ++i) {
            if (base_name(out[i]) == base_name(sh)) {
                out[i]   = sh;
                replaced = true;
            }
        }
        if (!replaced && std::find(extras.begin(), extras.end(), sh) == extras.end()) {
            extras.push_back(sh);
        }
    }
    out.insert(out.end(), extras.begin(), extras.end());
    // the K-cache mean-centering bias changes the K values, so it is part of the identity
    if (!params.kv_mean_center_path.empty() &&
        std::find(out.begin(), out.end(), params.kv_mean_center_path) == out.end()) {
        out.push_back(params.kv_mean_center_path);
    }
    return true;
}

struct model_file_id {
    std::string file;
    long long   bytes = 0;
    std::string sha;
};

// the identity of the whole model: shard 1's sha (model_sha256), and a sha over every file (model_sha256_all)
static bool resolve_model_identity(const common_params &        params,
                                   const std::string &          given,
                                   bool                         skip_hash,
                                   std::vector<model_file_id> & files,
                                   std::string &                sha_first,
                                   std::string &                sha_all,
                                   std::string &                source,
                                   std::string &                err) {
    std::vector<std::string> paths;
    if (!model_file_list(params, paths, err)) {
        return false;
    }
    files.clear();
    bool any_given = false, all_computed = true;
    for (size_t i = 0; i < paths.size(); ++i) {
        model_file_id id;
        std::string   src;
        id.file = base_name(paths[i]);
        struct stat sb;
        id.bytes = stat(paths[i].c_str(), &sb) == 0 ? (long long) sb.st_size : -1;
        if (!resolve_model_sha(paths[i], i == 0 ? given : "", skip_hash, id.sha, src, err)) {
            return false;
        }
        any_given    = any_given || src == "given";
        all_computed = all_computed && src == "computed";
        files.push_back(id);
    }
    sha_first = files[0].sha;
    std::vector<std::string> lines;
    for (const auto & f : files) {
        lines.push_back(f.file + " " + f.sha + "\n");
    }
    std::sort(lines.begin(), lines.end());
    std::string text;
    for (const auto & l : lines) {
        text += l;
    }
    sha_all = sha256_bytes(text.data(), text.size());
    source  = all_computed ? "computed" : (any_given ? "given" : "sums-file");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// decoding drivers (common_batch + llama_process, as llama-perplexity does)

struct row_ptr {
    int32_t       pos;
    const float * logits;
};

using rows_cb = std::function<bool(const std::vector<row_ptr> &)>;

static int g_n_threads = 1;

static void parallel_for(int n_items, int n_threads, const std::function<void(int)> & fn) {
    const int nt = std::max(1, std::min(n_threads, n_items));
    if (nt == 1) {
        for (int i = 0; i < n_items; ++i) {
            fn(i);
        }
        return;
    }
    std::atomic<int>         next(0);
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) {
        th.emplace_back([&]() {
            for (int i = next++; i < n_items; i = next++) {
                fn(i);
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
}

static bool process_batch(llama_context * ctx, common_batch & batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        std::fprintf(stderr, "error: llama_process failed\n");
        return false;
    }
    return true;
}

// decodes tokens [0, n_prompt) in n_batch chunks with logits only at the last one; returns its logits (null on failure)
static const float * prefill_prompt(llama_context *                  ctx,
                                    common_batch &                   batch,
                                    const std::vector<llama_token> & toks,
                                    int                              n_prompt) {
    const int     nb = (int) llama_n_batch(ctx);
    const float * lg = nullptr;
    for (int st = 0; st < n_prompt; st += nb) {
        const int len = std::min(nb, n_prompt - st);
        batch.clear();
        for (int j = 0; j < len; ++j) {
            batch.add(toks[st + j], st + j, 0, st + j == n_prompt - 1);
        }
        if (!process_batch(ctx, batch)) {
            return nullptr;
        }
        if (st + len == n_prompt) {
            lg = llama_get_logits_ith(ctx, len - 1);
        }
    }
    return lg;
}

// serve mode: the prompt in n_batch chunks, then one token at a time; rows at positions n_prompt-1 .. n-2
static bool run_sequence_serve(llama_context *                  ctx,
                               common_batch &                   batch,
                               const std::vector<llama_token> & toks,
                               int                              n_prompt,
                               const std::vector<int32_t> &     want,
                               const rows_cb &                  cb) {
    const int n = (int) toks.size();
    llama_memory_clear(llama_get_memory(ctx), true);
    if (want.empty()) {
        return true;
    }
    if (n_prompt < 1) {
        std::fprintf(stderr, "error: serve mode needs n_prompt >= 1\n");
        return false;
    }
    const float * lg = prefill_prompt(ctx, batch, toks, n_prompt);
    if (!lg) {
        return false;
    }
    size_t wi = 0;
    if (want[wi] == n_prompt - 1) {
        if (!cb({
                { n_prompt - 1, lg }
        })) {
            return false;
        }
        ++wi;
    }
    for (int p = n_prompt; p <= n - 2 && wi < want.size(); ++p) {
        batch.clear();
        batch.add(toks[p], p, 0, true);
        if (!process_batch(ctx, batch)) {
            return false;
        }
        lg = llama_get_logits_ith(ctx, 0);
        if (!lg) {
            return false;
        }
        if (want[wi] == p) {
            if (!cb({
                    { p, lg }
            })) {
                return false;
            }
            ++wi;
        }
    }
    return wi == want.size();
}

// batch mode: every position in n_batch chunks with logits at every position
static bool run_sequence_batch(llama_context *                  ctx,
                               common_batch &                   batch,
                               const std::vector<llama_token> & toks,
                               const std::vector<int32_t> &     want,
                               const rows_cb &                  cb) {
    const int n  = (int) toks.size();
    const int nb = (int) llama_n_batch(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    size_t wi = 0;
    for (int st = 0; st < n && wi < want.size(); st += nb) {
        const int len = std::min(nb, n - st);
        batch.clear();
        for (int j = 0; j < len; ++j) {
            batch.add(toks[st + j], st + j, 0, true);
        }
        if (!process_batch(ctx, batch)) {
            return false;
        }
        std::vector<row_ptr> rows;
        while (wi < want.size() && want[wi] < st + len) {
            const float * lg = llama_get_logits_ith(ctx, want[wi] - st);
            if (!lg) {
                return false;
            }
            rows.push_back({ want[wi], lg });
            ++wi;
        }
        if (!rows.empty() && !cb(rows)) {
            return false;
        }
    }
    return wi == want.size();
}

// ---------------------------------------------------------------------------------------------------------------------
// the run state shared by the model modes

struct qs_run {
    int                                argc = 0;
    char **                            argv = nullptr;
    std::map<std::string, std::string> qs;
    std::string                        mode;
    std::string                        qs_mode = "serve";
    common_params                      params;
    sidecar                            sc;
    std::string                        out_path;
    std::string                        failure;
    int                                rc = QS_OK;
    double                             t0 = 0;
};

static std::string qs_get(const qs_run & r, const std::string & k, const std::string & def) {
    auto it = r.qs.find(k);
    return it == r.qs.end() ? def : it->second;
}

static int fail(qs_run & r, int rc, const std::string & msg) {
    std::fprintf(stderr, "%s: %s\n", r.mode.c_str(), msg.c_str());
    r.rc      = rc;
    r.failure = msg;
    return rc;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void finish_sidecar(qs_run & r, const std::string & input_path, size_t n_rows) {
    std::string in_sha, out_sha;
    if (!input_path.empty()) {
        sha256_file(input_path, in_sha);
    }
    if (!r.out_path.empty() && r.rc == QS_OK) {
        sha256_file(r.out_path, out_sha);
    }
    r.sc.set("ok", jb(r.rc == QS_OK));
    r.sc.set("failure", r.rc == QS_OK ? "null" : js(r.failure));
    r.sc.set("input_sha256", in_sha.empty() ? "null" : js(in_sha));
    r.sc.set("output_sha256", out_sha.empty() ? "null" : js(out_sha));
    r.sc.set("n_rows", ji((long long) n_rows));
    r.sc.set("ended", js(utc_now()));
    r.sc.set("seconds", jd(now_s() - r.t0));
    if (!r.out_path.empty() && !write_sidecar(r.out_path + ".json", r.sc)) {
        std::fprintf(stderr, "error: cannot write the sidecar %s.json\n", r.out_path.c_str());
    }
}

static void sidecar_start(qs_run & r) {
    r.t0 = now_s();
    r.sc.set("format", js("llama-qsuite-sidecar-v1"));
    r.sc.set("mode", js(r.mode));
    r.sc.set("qs_mode", js(r.qs_mode));
    r.sc.set("argv", argv_json(r.argc, r.argv));
    r.sc.set("env", env_json());
    r.sc.set("started", js(utc_now()));
}

struct loaded {
    common_init_result_ptr     init;
    llama_model *              model   = nullptr;
    llama_context *            ctx     = nullptr;
    const llama_vocab *        vocab   = nullptr;
    int                        n_vocab = 0;
    std::string                model_sha;
    std::string                model_source;
    std::string                model_sha_all;
    std::vector<model_file_id> model_files;
};

// loads the model and re-checks the refusals that need it; returns 0 or an exit code
static int load_model(qs_run & r, loaded & L, int longest) {
    {
        std::string err;
        if (!resolve_model_identity(r.params, qs_get(r, "model-sha256", ""), qs_get(r, "skip-hash", "0") == "1",
                                    L.model_files, L.model_sha, L.model_sha_all, L.model_source, err)) {
            return fail(r, QS_FAIL, "model identity: " + err);
        }
    }
    L.init  = common_init_from_params(r.params);
    L.model = L.init ? L.init->model() : nullptr;
    L.ctx   = L.init ? L.init->context() : nullptr;
    if (!L.model || !L.ctx) {
        return fail(r, QS_FAIL, "unable to load the model or create the context");
    }
    L.vocab               = llama_model_get_vocab(L.model);
    L.n_vocab             = llama_vocab_n_tokens(L.vocab);
    refusal_inputs ri     = fill_refusal_inputs(r.params);
    ri.longest            = longest;
    ri.n_ctx              = (int32_t) llama_n_ctx(L.ctx);
    ri.has_encoder        = llama_model_has_encoder(L.model);
    const std::string why = refusal_reason(ri);
    if (!why.empty()) {
        return fail(r, QS_REFUSED, why);
    }
    if (!fill_sidecar_model(r.sc, r.params, L.ctx, L.vocab, L.model_sha)) {
        return fail(r, QS_FAIL,
                    "the binary identity could not be computed (a mapped library is unreadable or deleted)");
    }
    r.sc.set("model_sha256_source", js(L.model_source));
    r.sc.set("model_sha256_all", js(L.model_sha_all));
    {
        std::string mf = "[";
        for (size_t i = 0; i < L.model_files.size(); ++i) {
            mf += std::string(i ? ", " : "") + "{\"file\": " + js(L.model_files[i].file) +
                  ", \"bytes\": " + ji(L.model_files[i].bytes) + ", \"sha256\": " + js(L.model_files[i].sha) + "}";
        }
        r.sc.set("model_files", mf + "]");
    }
    return QS_OK;
}

static std::vector<int32_t> req_positions(const qs_seq & s) {
    std::vector<int32_t> w;
    for (const auto & row : s.rows) {
        w.push_back(row.pos);
    }
    return w;
}

// ---------------------------------------------------------------------------------------------------------------------
// mode: project / dump

static int run_project(qs_run & r, bool dump) {
    qs_request        req;
    const std::string req_path = qs_get(r, "request", "");
    if (req_path.empty() || r.out_path.empty()) {
        return fail(r, QS_REFUSED, "--qs-request and --qs-out are required");
    }
    if (!read_request(req_path, req)) {
        return fail(r, QS_REFUSED, "cannot read the request " + req_path);
    }
    int longest = 0;
    for (const auto & s : req.seqs) {
        longest = std::max(longest, (int) s.toks.size());
        if (r.qs_mode == "serve") {
            if (s.n_prompt < 1 && !s.rows.empty()) {
                return fail(r, QS_REFUSED, "refused: a serve-mode request sequence has n_prompt < 1");
            }
            for (const auto & row : s.rows) {
                if (row.pos < s.n_prompt - 1) {
                    return fail(r, QS_REFUSED, "refused: a serve-mode request row is below n_prompt-1");
                }
            }
        }
    }
    const std::string why = check_params(r.params, r.mode, longest);
    if (!why.empty()) {
        return fail(r, QS_REFUSED, why);
    }
    loaded L;
    if (int rc = load_model(r, L, longest)) {
        return rc;
    }
    if (req.n_vocab != (uint32_t) L.n_vocab || req.vocab_sha != vocab_sha256(L.vocab)) {
        return fail(r, QS_VOCAB, "the request's vocabulary differs from the model's");
    }
    size_t n_rows = 0;
    for (const auto & s : req.seqs) {
        n_rows += s.rows.size();
    }
    FILE * out = std::fopen(r.out_path.c_str(), "wb");
    if (!out) {
        return fail(r, QS_FAIL, "cannot write " + r.out_path);
    }
    write_header(out, dump ? "QSDP" : "QSPJ", (uint32_t) L.n_vocab, n_rows);
    common_batch batch(L.ctx);
    size_t       lq_zero = 0;
    bool         ok      = true;
    for (size_t si = 0; si < req.seqs.size() && ok; ++si) {
        const qs_seq & s    = req.seqs[si];
        size_t         ri   = 0;
        auto           proc = [&](const std::vector<row_ptr> & rows) -> bool {
            const size_t base = ri;
            ri += rows.size();
            if (dump) {
                for (const auto & rp : rows) {
                    write_qsdp_row(out, (int32_t) si, rp.pos, rp.logits, L.n_vocab);
                }
                return true;
            }
            std::vector<proj_row> res(rows.size());
            std::vector<uint8_t>  zfix(rows.size(), 0);
            parallel_for((int) rows.size(), g_n_threads, [&](int q) {
                const qs_row &      row = s.rows[base + q];
                std::vector<double> lp;
                int                 am;
                log_softmax_row(rows[q].logits, L.n_vocab, lp, am);
                proj_row &           o = res[q];
                std::vector<uint8_t> in_head(L.n_vocab, 0);
                o.lp.resize(row.ids.size());
                for (int32_t i = 0; i < row.k; ++i) {
                    in_head[row.ids[i]] = 1;
                }
                double lq = 0.0;
                for (int j = 0; j < L.n_vocab; ++j) {
                    if (!in_head[j]) {
                        lq += std::exp(lp[j]);
                    }
                }
                o.leftover = (float) lq;
                if (o.leftover == 0.0f && lq > 0.0) {
                    o.leftover = std::ldexp(1.0f, -149);
                    zfix[q]    = 1;
                }
                for (size_t i = 0; i < row.ids.size(); ++i) {
                    o.lp[i] = (float) lp[row.ids[i]];
                }
                o.target_lp = (float) lp[s.toks[row.pos + 1]];
                o.top1      = am;
            });
            for (size_t q = 0; q < rows.size(); ++q) {
                lq_zero += zfix[q];
                write_qspj_row(out, res[q]);
            }
            return true;
        };
        // request ids must be valid vocabulary ids
        for (const auto & row : s.rows) {
            for (int32_t id : row.ids) {
                if (id < 0 || id >= L.n_vocab) {
                    std::fclose(out);
                    return fail(r, QS_REFUSED, "refused: a request id is outside the vocabulary");
                }
            }
        }
        for (llama_token t : s.toks) {
            if (t < 0 || t >= L.n_vocab) {
                std::fclose(out);
                return fail(r, QS_REFUSED, "refused: a request token is outside the vocabulary");
            }
        }
        const auto want = req_positions(s);
        ok              = r.qs_mode == "serve" ? run_sequence_serve(L.ctx, batch, s.toks, s.n_prompt, want, proc) :
                                                 run_sequence_batch(L.ctx, batch, s.toks, want, proc);
        std::fprintf(stderr, "seq %zu/%zu\n", si + 1, req.seqs.size());
    }
    const bool wrote = close_out(out);
    r.sc.set("lq_zero_rows", ji((long long) lq_zero));
    if (!ok) {
        return fail(r, QS_FAIL, "decode failed");
    }
    if (!wrote) {
        return fail(r, QS_FAIL, "write error on the output file");
    }
    r.sc.set("n_seq", ji((long long) req.seqs.size()));
    finish_sidecar(r, req_path, n_rows);
    return QS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------
// mode: corpus

struct corpus_rec {
    std::string              id, kind, stop;
    std::vector<llama_token> ids;
    int                      n_prompt = 0;
    int                      bos      = 0;
};

static std::map<std::string, int> parse_max_new(const std::string & s) {
    std::map<std::string, int> m;
    std::istringstream         ss(s);
    std::string                item;
    while (std::getline(ss, item, ',')) {
        const size_t eq = item.find('=');
        if (eq != std::string::npos) {
            m[item.substr(0, eq)] = std::atoi(item.c_str() + eq + 1);
        }
    }
    return m;
}

static int run_corpus(qs_run & r) {
    const std::string in_path = qs_get(r, "prompts", "");
    if (in_path.empty() || r.out_path.empty()) {
        return fail(r, QS_REFUSED, "--qs-prompts and --qs-out are required");
    }
    const int  max_len = std::atoi(qs_get(r, "max-len", "4096").c_str());
    const int  min_new = std::atoi(qs_get(r, "min-new", "64").c_str());
    const int  def_new = std::atoi(qs_get(r, "max-new-default", "512").c_str());
    const auto max_new = parse_max_new(qs_get(r, "max-new", ""));
    if (max_len < 2 || min_new < 1 || def_new < 1) {
        return fail(r, QS_REFUSED, "refused: --qs-max-len, --qs-min-new and --qs-max-new-default must be positive");
    }
    const std::string why = check_params(r.params, r.mode, max_len);
    if (!why.empty()) {
        return fail(r, QS_REFUSED, why);
    }
    std::ifstream in(in_path);
    if (!in) {
        return fail(r, QS_REFUSED, "cannot open " + in_path);
    }
    loaded L;
    if (int rc = load_model(r, L, max_len)) {
        return rc;
    }
    auto              tmpls           = common_chat_templates_init(L.model, "");
    const char *      tsrc            = llama_model_chat_template(L.model, nullptr);
    const std::string tsha            = tsrc ? sha256_bytes(tsrc, std::strlen(tsrc)) : "";
    const bool        thinking_switch = common_chat_templates_support_enable_thinking(tmpls.get());
    const llama_token bos             = llama_vocab_bos(L.vocab);
    const llama_token eos             = llama_vocab_eos(L.vocab);
    const bool        add_eos         = llama_vocab_get_add_eos(L.vocab);
    common_batch      batch(L.ctx);
    FILE *            out = std::fopen(r.out_path.c_str(), "wb");
    if (!out) {
        return fail(r, QS_FAIL, "cannot write " + r.out_path);
    }
    std::string skipped = "[";
    size_t      n_out = 0, n_skip = 0, n_bos_dedup = 0, n_eos_drop = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        corpus_rec               rec;
        std::vector<llama_token> toks;
        try {
            common_json j = common_json::parse(line);
            rec.id        = j.at("id").get<std::string>();
            rec.kind      = j.at("kind").get<std::string>();
            common_chat_templates_inputs inputs;
            inputs.messages              = common_chat_msgs_parse_oaicompat(j.at("messages"));
            inputs.use_jinja             = true;
            inputs.add_generation_prompt = true;
            inputs.enable_thinking       = false;
            const auto cp                = common_chat_templates_apply(tmpls.get(), inputs);
            toks                         = common_tokenize(L.vocab, cp.prompt.str(), true, true);
        } catch (const std::exception & e) {
            std::fclose(out);
            return fail(r, QS_REFUSED, std::string("bad prompts line: ") + e.what());
        }
        bool bd = false, ed = false;
        prompt_fixup(toks, bos, add_eos, eos, bd, ed);
        n_bos_dedup += bd;
        n_eos_drop += ed;
        rec.n_prompt = (int) toks.size();
        rec.bos      = bos != LLAMA_TOKEN_NULL && !toks.empty() && toks[0] == bos;
        if (rec.n_prompt < 1 || rec.n_prompt > max_len - min_new) {
            skipped += std::string(n_skip ? ", " : "") + "{\"id\": " + js(rec.id) + ", \"reason\": " +
                       js(rec.n_prompt < 1 ? "empty prompt" : "prompt longer than max_len - min_new") + "}";
            ++n_skip;
            continue;
        }
        auto      it    = max_new.find(rec.kind);
        const int limit = it == max_new.end() ? def_new : it->second;
        // greedy generation with the serve computation
        llama_memory_clear(llama_get_memory(L.ctx), true);
        const float * lg = prefill_prompt(L.ctx, batch, toks, rec.n_prompt);
        if (!lg) {
            std::fclose(out);
            return fail(r, QS_FAIL, "decode failed in the prompt of " + rec.id);
        }
        int gen = 0;
        for (;;) {
            int am = 0;
            for (int i = 1; i < L.n_vocab; ++i) {
                if (lg[i] > lg[am]) {
                    am = i;
                }
            }
            toks.push_back(am);
            ++gen;
            if (llama_vocab_is_eog(L.vocab, am)) {
                rec.stop = "eog";
                break;
            }
            if (gen >= limit) {
                rec.stop = "cap";
                break;
            }
            if ((int) toks.size() >= max_len) {
                rec.stop = "ctx";
                break;
            }
            batch.clear();
            batch.add(am, (int) toks.size() - 1, 0, true);
            if (!process_batch(L.ctx, batch)) {
                std::fclose(out);
                return fail(r, QS_FAIL, "decode failed in the generation of " + rec.id);
            }
            lg = llama_get_logits_ith(L.ctx, 0);
            if (!lg) {
                std::fclose(out);
                return fail(r, QS_FAIL, "no logits in the generation of " + rec.id);
            }
        }
        std::string ids = "[";
        for (size_t i = 0; i < toks.size(); ++i) {
            ids += (i ? "," : "") + std::to_string(toks[i]);
        }
        ids += "]";
        const std::string rline = "{\"id\": " + js(rec.id) + ", \"kind\": " + js(rec.kind) + ", \"ids\": " + ids +
                                  ", \"n_prompt\": " + std::to_string(rec.n_prompt) + ", \"stop\": " + js(rec.stop) +
                                  ", \"bos\": " + std::to_string(rec.bos) + "}\n";
        wr(out, rline.data(), rline.size());
        ++n_out;
        std::fprintf(stderr, "conv %zu done\n", n_out);
    }
    if (!close_out(out)) {
        return fail(r, QS_FAIL, "write error on the output file");
    }
    std::string mn = "{";
    {
        bool first = true;
        for (const auto & p : max_new) {
            mn += std::string(first ? "" : ", ") + js(p.first) + ": " + ji(p.second);
            first = false;
        }
        mn += "}";
    }
    r.sc.set("generation", "{\"greedy\": true, \"thinking\": false, \"max_new\": " + mn + ", \"max_new_default\": " +
                               ji(def_new) + ", \"max_len\": " + ji(max_len) + ", \"min_new\": " + ji(min_new) +
                               ", \"template_sha256\": " + js(tsha) + ", \"thinking_switch\": " + jb(thinking_switch) +
                               ", \"bos_dedup\": " + ji((long long) n_bos_dedup) +
                               ", \"eos_dropped\": " + ji((long long) n_eos_drop) + "}");
    r.sc.set("skipped", skipped + "]");
    r.sc.set("n_convs", ji((long long) n_out));
    finish_sidecar(r, in_path, n_out);
    return QS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------
// mode: reference

static int target_role(const corpus_rec & c, int target_pos) {
    if (target_pos == 0 && c.bos) {
        return 0;
    }
    return target_pos < c.n_prompt ? 2 : 1;
}

static int run_reference(qs_run & r) {
    const std::string in_path = qs_get(r, "corpus", "");
    if (in_path.empty() || r.out_path.empty()) {
        return fail(r, QS_REFUSED, "--qs-corpus and --qs-out are required");
    }
    const double   tau  = std::atof(qs_get(r, "tau", "1e-6").c_str());
    const int      cap  = std::atoi(qs_get(r, "cap", "256").c_str());
    const int      tail = std::atoi(qs_get(r, "tail", "8").c_str());
    const uint64_t seed = std::strtoull(qs_get(r, "seed", "0").c_str(), nullptr, 10);
    if (!(tau >= 0.0 && tau < 1.0) || cap < 1 || tail < 0) {
        return fail(r, QS_REFUSED, "refused: --qs-tau, --qs-cap or --qs-tail out of range");
    }
    std::set<int> roles;
    {
        std::istringstream ss(qs_get(r, "roles", "1,2"));
        std::string        item;
        while (std::getline(ss, item, ',')) {
            const int ro = std::atoi(item.c_str());
            if (ro != 1 && ro != 2) {
                return fail(r, QS_REFUSED, "refused: --qs-roles accepts only 1 and 2");
            }
            roles.insert(ro);
        }
    }
    std::ifstream in(in_path);
    if (!in) {
        return fail(r, QS_REFUSED, "cannot open " + in_path);
    }
    std::vector<corpus_rec> recs;
    std::string             line;
    int                     longest = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        corpus_rec c;
        try {
            common_json j = common_json::parse(line);
            c.id          = j.at("id").get<std::string>();
            c.kind        = j.at("kind").get<std::string>();
            c.ids         = j.at("ids").get<std::vector<int>>();
            c.n_prompt    = j.at("n_prompt").get<int>();
            c.bos         = j.at("bos").get<int>();
        } catch (const std::exception & e) {
            return fail(r, QS_REFUSED, std::string("bad corpus line: ") + e.what());
        }
        if (c.n_prompt < 1 || c.n_prompt > (int) c.ids.size()) {
            return fail(r, QS_REFUSED, "bad corpus record " + c.id);
        }
        longest = std::max(longest, (int) c.ids.size());
        recs.push_back(c);
    }
    const std::string why = check_params(r.params, r.mode, longest);
    if (!why.empty()) {
        return fail(r, QS_REFUSED, why);
    }
    loaded L;
    if (int rc = load_model(r, L, longest)) {
        return rc;
    }
    FILE * out = std::fopen(r.out_path.c_str(), "wb");
    if (!out) {
        return fail(r, QS_FAIL, "cannot write " + r.out_path);
    }
    // the header needs the row count: compute the row positions first
    std::vector<std::vector<int32_t>> wants(recs.size());
    size_t                            n_rows = 0;
    for (size_t ci = 0; ci < recs.size(); ++ci) {
        const int n = (int) recs[ci].ids.size();
        for (int pos = 0; pos <= n - 2; ++pos) {
            const bool take =
                r.qs_mode == "serve" ? pos >= recs[ci].n_prompt - 1 : roles.count(target_role(recs[ci], pos + 1)) > 0;
            if (take) {
                wants[ci].push_back(pos);
            }
        }
        n_rows += wants[ci].size();
    }
    write_header(out, "QSRF", (uint32_t) L.n_vocab, n_rows);
    common_batch batch(L.ctx);
    bool         ok        = true;
    bool         nonfinite = false;
    size_t       cap_hit = 0, with_tail = 0;
    for (size_t ci = 0; ci < recs.size() && ok; ++ci) {
        const corpus_rec & c = recs[ci];
        for (llama_token t : c.ids) {
            if (t < 0 || t >= L.n_vocab) {
                std::fclose(out);
                return fail(r, QS_REFUSED, "refused: a corpus token is outside the vocabulary");
            }
        }
        auto proc = [&](const std::vector<row_ptr> & rows) -> bool {
            std::vector<ref_row> res(rows.size());
            std::vector<uint8_t> bad(rows.size(), 0);
            parallel_for((int) rows.size(), g_n_threads, [&](int q) {
                std::vector<double> lp;
                int                 am;
                log_softmax_row(rows[q].logits, L.n_vocab, lp, am);
                if (!std::isfinite(lp[am])) {
                    bad[q] = 1;
                    return;
                }
                ref_row & o = res[q];
                o.seq       = (int32_t) ci;
                o.pos       = rows[q].pos;
                o.top1      = am;
                head_cut(lp, tau, cap, o.head_ids);
                const double Lp = tail_mass(lp, o.head_ids);
                o.leftover      = (float) Lp;
                o.target_lp     = (float) lp[c.ids[rows[q].pos + 1]];
                for (int32_t id : o.head_ids) {
                    o.head_lp.push_back((float) lp[id]);
                }
                if (o.leftover > 0.0f && tail > 0) {
                    tail_sample(lp, o.head_ids, Lp, tail, seed, (int32_t) ci, rows[q].pos, o.tail_ids);
                    for (int32_t id : o.tail_ids) {
                        o.tail_lp.push_back((float) lp[id]);
                    }
                }
            });
            for (size_t q = 0; q < rows.size(); ++q) {
                if (bad[q]) {
                    nonfinite = true;
                    return false;
                }
                cap_hit += (int) res[q].head_ids.size() == cap;
                with_tail += !res[q].tail_ids.empty();
                write_qsrf_row(out, res[q]);
            }
            return true;
        };
        ok = r.qs_mode == "serve" ? run_sequence_serve(L.ctx, batch, c.ids, c.n_prompt, wants[ci], proc) :
                                    run_sequence_batch(L.ctx, batch, c.ids, wants[ci], proc);
        std::fprintf(stderr, "conv %zu/%zu\n", ci + 1, recs.size());
    }
    const bool wrote = close_out(out);
    if (!ok) {
        return fail(r, QS_FAIL, nonfinite ? "non-finite logits in the reference" : "decode failed");
    }
    if (!wrote) {
        return fail(r, QS_FAIL, "write error on the output file");
    }
    r.sc.set("settings", "{\"tau\": " + jd(tau) + ", \"cap\": " + ji(cap) + ", \"tail_samples\": " + ji(tail) +
                             ", \"seed\": " + std::to_string(seed) + ", \"roles\": " + js(qs_get(r, "roles", "1,2")) +
                             "}");
    r.sc.set("cap_hit_rows", ji((long long) cap_hit));
    r.sc.set("rows_with_tail", ji((long long) with_tail));
    r.sc.set("n_convs", ji((long long) recs.size()));
    finish_sidecar(r, in_path, n_rows);
    return QS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------
// mode: selftest (no model)

static int g_selftest_fail = 0;

static void st_check(const char * name, bool ok) {
    std::printf("SELFTEST %s %s\n", name, ok ? "PASS" : "FAIL");
    g_selftest_fail += !ok;
}

static std::vector<float> st_logits(int n, std::function<float(int)> f) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
        v[i] = f(i);
    }
    return v;
}

static int run_selftest() {
    // sha256 known answers
    st_check("sha256_abc",
             sha256_bytes("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    st_check("sha256_empty", sha256_bytes("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // splitmix64 test vector (seed 0)
    {
        uint64_t s = 0;
        st_check("splitmix64_vector", splitmix64(s) == 0xe220a8397b1dcdafULL &&
                                          splitmix64(s) == 0x6e789e6aa1b965f4ULL &&
                                          splitmix64(s) == 0x06c45d188009454fULL);
    }
    // log-softmax sums to 1
    {
        auto                lg = st_logits(1000, [](int i) { return std::sin(0.37f * (float) i) * 5.0f; });
        std::vector<double> lp;
        int                 am;
        log_softmax_row(lg.data(), 1000, lp, am);
        double s = 0;
        for (double v : lp) {
            s += std::exp(v);
        }
        int want = 0;
        for (int i = 1; i < 1000; ++i) {
            if (lg[i] > lg[want]) {
                want = i;
            }
        }
        st_check("log_softmax_sum", std::fabs(s - 1.0) < 1e-12 && am == want);
    }
    // head cut: stops at 1 - tau, the cap, tie order
    {
        std::vector<double> lp(8);
        const double        p[8] = { 0.4, 0.3, 0.2, 0.05, 0.03, 0.01, 0.005, 0.005 };
        for (int i = 0; i < 8; ++i) {
            lp[i] = std::log(p[i]);
        }
        std::vector<int32_t> h;
        head_cut(lp, 0.06, 8, h);  // 0.4+0.3+0.2 = 0.9 < 0.94, +0.05 = 0.95 >= 0.94
        bool a = h == std::vector<int32_t>({ 0, 1, 2, 3 });
        head_cut(lp, 1e-9, 3, h);
        bool                b = h == std::vector<int32_t>({ 0, 1, 2 });
        // ties go to the smaller id
        std::vector<double> t(6, std::log(1.0 / 6.0));
        head_cut(t, 1e-6, 3, h);
        bool                c   = h == std::vector<int32_t>({ 0, 1, 2 });
        // k >= 1
        std::vector<double> one = { 0.0, -50.0 };
        head_cut(one, 0.5, 8, h);
        bool d = h == std::vector<int32_t>({ 0 });
        st_check("head_cut", a && b && c && d);
    }
    // direct leftover beats 1 - sum(head) on a peaked case
    {
        std::vector<float> lg(1000, -50.0f);
        lg[0] = 0.0f;
        std::vector<double> lp;
        int                 am;
        log_softmax_row(lg.data(), 1000, lp, am);
        std::vector<int32_t> h;
        head_cut(lp, 1e-6, 256, h);
        const double direct = tail_mass(lp, h);
        double       hs     = 0;
        for (int32_t id : h) {
            hs += std::exp(lp[id]);
        }
        st_check("leftover_direct", h.size() == 1 && direct > 1e-19 && direct < 3e-19 && 1.0 - hs == 0.0);
    }
    // tail samples: deterministic, outside the head, ascending; the pick rule
    {
        std::vector<double> lp(40);
        for (int i = 0; i < 40; ++i) {
            lp[i] = -0.1 * i - 3.0;
        }
        std::vector<int32_t> head = { 0, 1, 2 };
        const double         Lp   = tail_mass(lp, head);
        std::vector<int32_t> a, b;
        tail_sample(lp, head, Lp, 8, 7, 3, 11, a);
        tail_sample(lp, head, Lp, 8, 7, 3, 11, b);
        bool ok = a == b && a.size() == 8 && std::is_sorted(a.begin(), a.end());
        for (int32_t id : a) {
            ok = ok && id >= 3 && id < 40;
        }
        std::vector<int32_t> c;
        tail_sample(lp, head, Lp, 8, 7, 3, 12, c);
        st_check("tail_sample_determinism", ok && a != c);
        // boundary rule on four equal tail masses
        std::vector<double>  q  = { std::log(0.7), std::log(0.075), std::log(0.075), std::log(0.075), std::log(0.075) };
        std::vector<int32_t> hq = { 0 };
        const double         Lq = tail_mass(q, hq);
        std::vector<int32_t> o;
        tail_pick(q, hq, Lq, { 0.0, 0.2499, 0.2501, 0.7501, 1.0 }, o);
        st_check("tail_pick_boundary", o == std::vector<int32_t>({ 1, 1, 2, 4, 4 }));
    }
    // prompt_fixup
    {
        bool                     bd, ed;
        std::vector<llama_token> t = { 1, 1, 5, 2 };
        prompt_fixup(t, 1, true, 2, bd, ed);
        bool                     a = t == std::vector<llama_token>({ 1, 5 }) && bd && ed;
        std::vector<llama_token> u = { 1, 5, 6 };
        prompt_fixup(u, 1, true, 2, bd, ed);
        bool                     b = u == std::vector<llama_token>({ 1, 5, 6 }) && !bd && !ed;
        std::vector<llama_token> w = { 1, 1, 5, 2 };
        prompt_fixup(w, 1, false, 2, bd, ed);
        bool c = w == std::vector<llama_token>({ 1, 5, 2 }) && bd && !ed;
        st_check("prompt_fixup", a && b && c);
    }
    // refusal table
    {
        refusal_inputs ok;
        auto           has = [](const std::string & s, const char * w) {
            return s.find(w) != std::string::npos;
        };
        bool           all  = refusal_reason(ok).empty();
        refusal_inputs r    = ok;
        r.fit_params        = true;
        all                 = all && has(refusal_reason(r), "--fit");
        r                   = ok;
        r.n_gpu_layers      = -1;
        all                 = all && has(refusal_reason(r), "-ngl");
        r                   = ok;
        r.flash_attn        = LLAMA_FLASH_ATTN_TYPE_AUTO;
        all                 = all && has(refusal_reason(r), "-fa");
        r                   = ok;
        r.n_ctx             = 0;
        all                 = all && has(refusal_reason(r), "-c");
        r                   = ok;
        r.n_ctx             = 512;
        r.longest           = 513;
        all                 = all && has(refusal_reason(r), "smaller");
        r                   = ok;
        r.n_offload_devices = 2;
        r.split_mode        = LLAMA_SPLIT_MODE_LAYER;
        all                 = all && has(refusal_reason(r), "-sm none or -ts");
        r.tensor_split_zero = false;
        all                 = all && refusal_reason(r).empty();
        r.tensor_split_zero = true;
        r.split_mode        = LLAMA_SPLIT_MODE_NONE;
        all                 = all && refusal_reason(r).empty();
        r                   = ok;
        r.task_prompt       = true;
        all                 = all && has(refusal_reason(r), "-f");
        r                   = ok;
        r.kl_divergence     = true;
        all                 = all && has(refusal_reason(r), "--kl-divergence");
        r                   = ok;
        r.logits_file       = true;
        all                 = all && has(refusal_reason(r), "--kl-divergence-base");
        r                   = ok;
        r.chunks            = true;
        all                 = all && has(refusal_reason(r), "--chunks");
        r                   = ok;
        r.ppl_stride        = true;
        all                 = all && has(refusal_reason(r), "--ppl-stride");
        r                   = ok;
        r.hellaswag         = true;
        all                 = all && has(refusal_reason(r), "--hellaswag");
        r                   = ok;
        r.winogrande        = true;
        all                 = all && has(refusal_reason(r), "--winogrande");
        r                   = ok;
        r.multiple_choice   = true;
        all                 = all && has(refusal_reason(r), "--multiple-choice");
        r                   = ok;
        r.has_encoder       = true;
        all                 = all && has(refusal_reason(r), "encoder");
        st_check("refusal_table", all);
    }
    // secrets and network options (QS-C-14)
    {
        const std::vector<std::string> in  = { "project",
                                               "-m",
                                               "m.gguf",
                                               "-hft",
                                               "hf_FAKE123",
                                               "--api-key=sk-FAKE456",
                                               "--model-url",
                                               "https://user:pw@host.example/m.gguf?sig=FAKE789#x",
                                               "--hf-token=FAKE000",
                                               "-c",
                                               "512" };
        const auto                     out = redact_argv(in);
        std::string                    all;
        for (const auto & a : out) {
            all += a + " ";
        }
        const bool leaked = all.find("FAKE") != std::string::npos || all.find("user:pw") != std::string::npos ||
                            all.find("sig=") != std::string::npos;
        const bool kept = out.size() == in.size() && out[2] == "m.gguf" && out[10] == "512" && out[3] == "-hft" &&
                          out[4] == "<redacted>" && out[5] == "--api-key=<redacted>" &&
                          out[7] == "https://host.example/m.gguf";
        const bool net = is_network_option("-hf") && is_network_option("--hf-repo=a/b") && is_network_option("-hft") &&
                         is_network_option("--model-url") && is_network_option("-mu") && is_network_option("-hfd") &&
                         is_network_option("--hf-repo-draft") && !is_network_option("-m") &&
                         !is_network_option("-ngl") && !is_network_option("--fit");
        refusal_inputs ri;
        ri.network_fetch = true;
        st_check("redact_argv", !leaked && kept);
        const bool norm = is_network_option("--model_url") && is_network_option("--hf_repo=a/b") &&
                          is_network_option("--docker_repo") && is_network_option("-dr") &&
                          is_network_option("--spec_draft_hf") && is_network_option("-mmu") &&
                          !is_network_option("/models/x-hf.gguf") && !is_network_option("my-hf-model.gguf") &&
                          !is_network_option("--hf") && !is_network_option("-hfx");
        st_check("network_option_names", norm);
        st_check("refuse_network_options", net && refusal_reason(ri).find("network-fetch") != std::string::npos);
    }
    // model identity (QS-C-15): computed by default, mismatches fail, skip-hash records its source
    {
        const char *      td   = std::getenv("TMPDIR");
        std::string       tmpl = std::string(td && *td ? td : ".") + "/qsuite_selftest_XXXXXX";
        std::vector<char> tbuf(tmpl.begin(), tmpl.end());
        tbuf.push_back(0);
        bool ok = false;
        if (mkdtemp(tbuf.data())) {
            const std::string dir = tbuf.data(), m = dir + "/m.gguf", sums = dir + "/SHA256SUMS";
            const std::string abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
            const std::string bad = std::string(64, 'a');
            if (FILE * f = std::fopen(m.c_str(), "wb")) {
                wr(f, "abc", 3);
                std::fclose(f);
            }
            auto put_sums = [&](const std::string & h, const std::string & name) {
                if (FILE * f = std::fopen(sums.c_str(), "wb")) {
                    const std::string l = h + "  " + name + "\n";
                    wr(f, l.data(), l.size());
                    std::fclose(f);
                }
            };
            std::string sha, src, err;
            bool        a = resolve_model_sha(m, "", false, sha, src, err) && sha == abc && src == "computed";
            put_sums(bad, "m.gguf");  // a wrong SHA256SUMS entry fails even though the file is fine
            bool b = !resolve_model_sha(m, "", false, sha, src, err);
            // an entry naming another path (a base-name match only) is ignored
            put_sums(bad, "other/m.gguf");
            bool c = resolve_model_sha(m, "", false, sha, src, err) && src == "computed";
            put_sums(abc, "m.gguf");
            bool d = resolve_model_sha(m, "", true, sha, src, err) && sha == abc && src == "sums-file";
            bool e = !resolve_model_sha(m, bad, false, sha, src, err);    // given differs from the file
            bool f = resolve_model_sha(m, abc, true, sha, src, err) && src == "given";
            bool g = !resolve_model_sha(m, "XYZ", false, sha, src, err);  // not 64 hex
            std::remove(sums.c_str());
            bool h = !resolve_model_sha(m, "", true, sha, src, err);      // skip-hash without any value
            std::remove(m.c_str());
            rmdir(dir.c_str());
            ok = a && b && c && d && e && f && g && h;
        }
        st_check("model_identity", ok);
    }
    // split_args
    {
        char a0[] = "llama-qsuite", a1[] = "--qs-out", a2[] = "x.bin", a3[] = "-c", a4[] = "512", a5[] = "--qs-max-new",
             a6[] = "chat=5", a7[] = "--qs-max-new", a8[] = "code=7";
        char *                             av[] = { a0, a1, a2, a3, a4, a5, a6, a7, a8 };
        std::map<std::string, std::string> qs;
        std::vector<char *>                rest;
        const bool                         ok   = split_args(9, av, qs, rest);
        char                               b0[] = "llama-qsuite", b1[] = "--qs-nope", b2[] = "1";
        char *                             bv[] = { b0, b1, b2 };
        std::map<std::string, std::string> qs2;
        std::vector<char *>                rest2;
        st_check("split_args", ok && qs["out"] == "x.bin" && qs["max-new"] == "chat=5,code=7" && rest.size() == 3 &&
                                   !split_args(3, bv, qs2, rest2));
    }
    // request and output round trips through a temporary file
    {
        // a private directory (mkdtemp, mode 0700): the file names inside it cannot be raced
        const char *      td   = std::getenv("TMPDIR");
        std::string       tmpl = std::string(td && *td ? td : ".") + "/qsuite_selftest_XXXXXX";
        std::vector<char> tbuf(tmpl.begin(), tmpl.end());
        tbuf.push_back(0);
        const bool        have_dir = mkdtemp(tbuf.data()) != nullptr;
        const std::string dir      = have_dir ? tbuf.data() : "";
        const std::string path     = dir + "/req.bin";
        bool              ok       = false;
        if (have_dir) {
            struct stat sb;
            ok = lstat(dir.c_str(), &sb) == 0 && (sb.st_mode & 0777) == 0700;
        }
        st_check("selftest_tmpdir_private", ok);
        ok = false;
        if (have_dir) {
            if (FILE * f = std::fopen(path.c_str(), "wb")) {
                const uint32_t    version = 1, n_vocab = 64, flags = 1, n_seq = 1;
                const std::string sha(64, 'a');
                wr(f, "QSRQ", 4);
                wr(f, &version, 4);
                wr(f, &n_vocab, 4);
                wr(f, &flags, 4);
                wr(f, sha.data(), 64);
                wr(f, &n_seq, 4);
                const int32_t n_tok = 5, n_prompt = 2, conv = 9, n_rows = 1, pos = 3, k = 2, m = 1;
                const int32_t toks[5] = { 1, 2, 3, 4, 5 }, ids[3] = { 7, 8, 9 };
                wr(f, &n_tok, 4);
                wr(f, &n_prompt, 4);
                wr(f, &conv, 4);
                wr(f, toks, 20);
                wr(f, &n_rows, 4);
                wr(f, &pos, 4);
                wr(f, &k, 4);
                wr(f, &m, 4);
                wr(f, ids, 12);
                std::fclose(f);
                qs_request req;
                ok = read_request(path, req) && req.n_vocab == 64 && req.seqs.size() == 1 &&
                     req.seqs[0].conv_index == 9 && req.seqs[0].rows.size() == 1 &&
                     req.seqs[0].rows[0].ids == std::vector<int32_t>({ 7, 8, 9 }) && req.vocab_sha == sha;
                // a row at pos >= n_tok - 1 is refused
                if (FILE * g = std::fopen(path.c_str(), "r+b")) {
                    std::fseek(g, 4 + 4 + 4 + 4 + 64 + 4 + 12 + 20 + 4, SEEK_SET);
                    const int32_t bad = 4;
                    wr(g, &bad, 4);
                    std::fclose(g);
                    qs_request req2;
                    std::fflush(stderr);
                    ok = ok && !read_request(path, req2);
                }
                // writers
                if (FILE * g = std::fopen(path.c_str(), "wb")) {
                    proj_row pr;
                    pr.leftover  = 0.5f;
                    pr.target_lp = -1.0f;
                    pr.top1      = 4;
                    pr.lp        = { -0.1f, -0.2f, -0.3f };
                    write_header(g, "QSPJ", 64, 1);
                    write_qspj_row(g, pr);
                    std::fclose(g);
                    std::ifstream fi(path, std::ios::binary | std::ios::ate);
                    ok = ok && (size_t) fi.tellg() == 24 + (3 + 3) * 4;
                }
                if (FILE * g = std::fopen(path.c_str(), "wb")) {
                    ref_row rr;
                    rr.head_ids = { 1, 2 };
                    rr.head_lp  = { -0.1f, -0.2f };
                    rr.tail_ids = { 5 };
                    rr.tail_lp  = { -9.0f };
                    write_header(g, "QSRF", 64, 1);
                    write_qsrf_row(g, rr);
                    std::fclose(g);
                    std::ifstream fi(path, std::ios::binary | std::ios::ate);
                    ok = ok && (size_t) fi.tellg() == 24 + 7 * 4 + 2 * 8 + 1 * 8;
                }
                std::remove(path.c_str());
            }
        }
        if (have_dir) {
            rmdir(dir.c_str());
        }
        st_check("request_output_roundtrip", ok);
    }
    std::printf("SELFTEST done %s\n", g_selftest_fail ? "FAIL" : "PASS");
    return g_selftest_fail ? QS_FAIL : QS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------

static void print_usage_qs(int, char **) {
    print_credit(stdout);
    std::printf(
        "\nllama-qsuite <selftest|corpus|reference|project|dump> [--qs-* options] [llama.cpp common options]\n"
        "  --qs-prompts F --qs-out F --qs-max-new kind=N --qs-max-new-default N --qs-max-len N --qs-min-new N "
        "(corpus)\n"
        "  --qs-corpus F --qs-out F --qs-mode serve|batch --qs-roles 1|1,2 --qs-tau X --qs-cap N --qs-tail N --qs-seed "
        "N\n"
        "  --qs-request F --qs-out F --qs-mode serve|batch (project, dump)\n"
        "  --qs-model-sha256 HEX (checked against shard 1) --qs-skip-hash 1 (trust it or SHA256SUMS; needs a value for "
        "every file)\n"
        "placement must be pinned: --fit off, -ngl N, -dev D, -sm none or -ts, -fa on|off, -c N\n\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "--usage")) {
            print_credit(stdout);
        }
    }
    if (argc < 2) {
        print_usage_qs(argc, argv);
        return QS_REFUSED;
    }
    qs_run      r;
    std::string mode     = argv[1];
    const bool  has_mode = mode.empty() || mode[0] != '-';
    if (has_mode && mode == "selftest") {
        return run_selftest();
    }
    // the mode word is not a llama.cpp argument
    std::vector<char *> av;
    av.push_back(argv[0]);
    for (int i = has_mode ? 2 : 1; i < argc; ++i) {
        av.push_back(argv[i]);
    }
    std::vector<char *> rest;
    if (!split_args((int) av.size(), av.data(), r.qs, rest)) {
        return QS_REFUSED;
    }
    if (has_mode && mode != "corpus" && mode != "reference" && mode != "project" && mode != "dump") {
        std::fprintf(stderr, "error: unknown mode %s\n", mode.c_str());
        print_usage_qs(argc, argv);
        return QS_REFUSED;
    }
    r.mode     = has_mode ? mode : "";
    r.argc     = argc;
    r.argv     = argv;
    r.qs_mode  = qs_get(r, "mode", "serve");
    r.out_path = qs_get(r, "out", "");
    if (r.qs_mode != "serve" && r.qs_mode != "batch") {
        std::fprintf(stderr, "error: --qs-mode must be serve or batch\n");
        return QS_REFUSED;
    }

    {
        auto early = [&](const std::string & why, const std::string & reason) {
            std::fprintf(stderr, "error: %s\n", reason.c_str());
            sidecar_start(r);
            r.rc      = QS_REFUSED;
            r.failure = why;
            finish_sidecar(r, "", 0);
            return QS_REFUSED;
        };
        refusal_inputs x;
        x.network_fetch              = true;
        const std::string net_reason = refusal_reason(x);
        for (size_t i = 1; i < rest.size(); ++i) {
            if (is_network_option(rest[i])) {
                return early("network option " + option_name(rest[i]), net_reason);
            }
        }
        const std::string env_name = network_env_name();
        if (!env_name.empty()) {
            return early("network environment variable " + env_name, net_reason + " (" + env_name + " is set)");
        }
        const std::string ini = config_ini_found();
        if (!ini.empty()) {
            std::string h;
            sha256_file(ini, h);
            return early("llama.cpp config file " + ini + " sha256 " + h,
                         "refused: a llama.cpp config.ini exists (" + ini + ") and would be applied silently");
        }
    }
    rest.push_back(const_cast<char *>("--offline"));

    common_init();
    r.params.n_ctx = 0;  // -c is required
    if (!common_params_parse((int) rest.size(), rest.data(), r.params, LLAMA_EXAMPLE_PERPLEXITY, print_usage_qs)) {
        return QS_REFUSED;
    }
    if (r.mode.empty()) {
        std::fprintf(stderr, "error: a mode is required\n");
        return QS_REFUSED;
    }
    r.params.n_parallel = 1;
    r.params.n_batch    = std::min(r.params.n_batch, r.params.n_ctx);
    g_n_threads         = std::max(1, r.params.cpuparams.n_threads);

    sidecar_start(r);
    fill_sidecar_params(r.sc, r.params);

    llama_backend_init();
    llama_numa_init(r.params.numa);
    int rc;
    if (r.mode == "corpus") {
        rc = run_corpus(r);
    } else if (r.mode == "reference") {
        rc = run_reference(r);
    } else {
        rc = run_project(r, r.mode == "dump");
    }
    if (rc != QS_OK) {
        // the sidecar is written in every case
        finish_sidecar(r, "", 0);
    }
    llama_backend_free();
    return rc;
}

#endif  // LLAMA_EXT_TOOLS
