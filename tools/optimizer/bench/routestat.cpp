// Routing and finite check of a model file: how a MoE model routes tokens at a few context depths, and whether its
// activations stay finite. The sweep runs it on every file it measures (opt.routecheck), because a synthetic copy
// whose activations overflow picks the same experts for every token and so measures a decode that never touches the
// experts paged out of RAM (found 2026-12-13).
//
// For each depth D: clear the context, prefill D random tokens (batches of 512), then decode T random tokens one at
// a time, as llama-batched-bench does. An eval callback reads ffn_moe_topk-<il> (selected experts) and
// ffn_moe_logits-<il> (router logits). One JSON line per depth, averaged over the MoE layers:
//   distinct          experts chosen by the T decode tokens (uniform routing: n_e * (1 - (1 - k/n_e)^T))
//   overlap           share of a token's top-k that the previous token also chose (uniform: k/n_e)
//   logit_sd          router logit spread across the experts (nan: the activations overflowed)
//   prefill_distinct  experts chosen per prefill ubatch
//   logits_nonfinite  decode tokens whose output logits hold a NaN or inf (any model, MoE or not)
//
// Build: g++ -O2 -std=c++17 -Wno-deprecated-declarations routestat.cpp -I<include> -L<lib> -lllama -lggml -lggml-base
//        -lggml-cpu -Wl,-rpath,<lib> -o routestat
// Run:   routestat -m MODEL [-ngl N] [-ncmoe N] [-d 0,4096] [-n 64] [-t 8] [-s 1]
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct layer_stat {
    std::map<int, int> count;
    std::vector<int>   prev;
    double             overlap_sum = 0;
    int                overlap_n   = 0;
    double             sd_sum      = 0;
    int                sd_n        = 0;
    double             pf_sum      = 0;
    int                pf_n        = 0;
};

struct state {
    bool                      decode = false;
    std::map<int, layer_stat> layers;
    int                       n_expert = 0, k = 0;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    state *    s      = (state *) ud;
    const bool topk   = strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    const bool logits = strncmp(t->name, "ffn_moe_logits-", 15) == 0;
    if (ask) {
        return topk || logits;
    }
    if (!topk && !logits) {
        return true;
    }
    const char *  dash = strrchr(t->name, '-');
    layer_stat &  L    = s->layers[dash ? atoi(dash + 1) : -1];
    const int64_t n0 = t->ne[0], n1 = t->ne[1];
    if (topk) {
        if (t->type != GGML_TYPE_I32 || n1 <= 0) {
            return true;
        }
        std::vector<int32_t> ids(n0 * n1);
        for (int64_t j = 0; j < n1; j++) {  // a view: read row by row with its stride
            ggml_backend_tensor_get(t, ids.data() + j * n0, j * t->nb[1], n0 * sizeof(int32_t));
        }
        s->k = (int) n0;
        if (!s->decode) {
            std::set<int> u(ids.begin(), ids.end());
            L.pf_sum += u.size();
            L.pf_n++;
            return true;
        }
        for (int64_t j = 0; j < n1; j++) {
            std::vector<int> cur(ids.begin() + j * n0, ids.begin() + (j + 1) * n0);
            for (int e : cur) {
                L.count[e]++;
            }
            if (!L.prev.empty()) {
                int same = 0;
                for (int e : cur) {
                    for (int p : L.prev) {
                        same += (e == p);
                    }
                }
                L.overlap_sum += (double) same / n0;
                L.overlap_n++;
            }
            L.prev = cur;
        }
    } else {
        if (t->type != GGML_TYPE_F32 || n1 <= 0) {
            return true;
        }
        s->n_expert = (int) n0;
        if (!s->decode) {
            return true;
        }
        std::vector<float> lg(n0);
        for (int64_t j = 0; j < n1; j++) {
            ggml_backend_tensor_get(t, lg.data(), j * t->nb[1], n0 * sizeof(float));
            double m = 0;
            for (float v : lg) {
                m += v;
            }
            m /= n0;
            double var = 0;
            for (float v : lg) {
                var += (v - m) * (v - m);
            }
            L.sd_sum += std::sqrt(var / n0);
            L.sd_n++;
        }
    }
    return true;
}

static void jnum(const char * key, double v, bool last = false) {
    if (std::isfinite(v)) {
        printf("\"%s\": %.4f%s", key, v, last ? "" : ", ");
    } else {
        printf("\"%s\": null%s", key, last ? "" : ", ");
    }
}

int main(int argc, char ** argv) {
    const char *     path = nullptr;
    int              ngl = 999, ncmoe = 0, T = 64, threads = 8;
    unsigned         seed   = 1;
    std::vector<int> depths = { 0, 4096 };
    for (int i = 1; i < argc; i++) {
        std::string a    = argv[i];
        auto        next = [&]() {
            return i + 1 < argc ? argv[++i] : (const char *) "";
        };
        if (a == "-m") {
            path = next();
        } else if (a == "-ngl") {
            ngl = atoi(next());
        } else if (a == "-ncmoe") {
            ncmoe = atoi(next());
        } else if (a == "-n") {
            T = atoi(next());
        } else if (a == "-t") {
            threads = atoi(next());
        } else if (a == "-s") {
            seed = (unsigned) atoi(next());
        } else if (a == "-d") {
            depths.clear();
            std::stringstream ss(next());
            std::string       x;
            while (std::getline(ss, x, ',')) {
                depths.push_back(atoi(x.c_str()));
            }
        }
    }
    if (!path || depths.empty() || T < 2) {
        fprintf(stderr, "usage: %s -m MODEL [-ngl N] [-ncmoe N] [-d 0,4096] [-n 64] [-t 8] [-s 1]\n", argv[0]);
        return 1;
    }
    const int max_d = *std::max_element(depths.begin(), depths.end());

    llama_backend_init();
    std::vector<std::string> pats;
    for (int i = 0; i < ncmoe; i++) {
        pats.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    }
    std::vector<llama_model_tensor_buft_override> ov;
    for (auto & p : pats) {
        ov.push_back({ p.c_str(), ggml_backend_cpu_buffer_type() });
    }
    ov.push_back({ nullptr, nullptr });

    llama_model_params mp    = llama_model_default_params();
    mp.n_gpu_layers          = ngl;
    mp.tensor_buft_overrides = ov.data();
    llama_model * model      = llama_model_load_from_file(path, mp);
    if (!model) {
        fprintf(stderr, "routestat: model load failed\n");
        return 2;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    state                s;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = (uint32_t) (max_d + T + 64);
    cp.n_batch              = 512;
    cp.n_ubatch             = 512;
    cp.n_threads            = threads;
    cp.n_threads_batch      = threads;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k               = GGML_TYPE_Q8_0;
    cp.type_v               = GGML_TYPE_Q8_0;
    cp.cb_eval              = cb;
    cp.cb_eval_user_data    = &s;
    llama_context * ctx     = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "routestat: context failed\n");
        return 2;
    }

    std::mt19937 rng(seed);
    auto         tok = [&]() {
        return (llama_token) (rng() % (unsigned) n_vocab);
    };
    llama_batch batch = llama_batch_init(512, 0, 1);
    for (int D : depths) {
        s.layers.clear();
        llama_memory_clear(llama_get_memory(ctx), true);
        s.decode = false;
        for (int p = 0; p < D;) {
            const int n    = std::min(512, D - p);
            batch.n_tokens = n;
            for (int i = 0; i < n; i++) {
                batch.token[i]     = tok();
                batch.pos[i]       = p + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (i == n - 1);
            }
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "routestat: prefill failed\n");
                return 3;
            }
            p += n;
        }
        std::map<int, double> pf;
        for (auto & kv : s.layers) {
            if (kv.second.pf_n) {
                pf[kv.first] = kv.second.pf_sum / kv.second.pf_n;
            }
        }
        s.layers.clear();
        s.decode      = true;
        int nonfinite = 0;
        for (int t = 0; t < T; t++) {
            batch.n_tokens     = 1;
            batch.token[0]     = tok();
            batch.pos[0]       = D + t;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "routestat: decode failed\n");
                return 3;
            }
            const float * lg  = llama_get_logits_ith(ctx, -1);
            bool          bad = false;
            for (int v = 0; lg && v < n_vocab && !bad; v++) {
                bad = !std::isfinite(lg[v]);
            }
            nonfinite += bad;
        }
        double dist = 0, ovl = 0, sd = 0, pfd = 0;
        int    nl = 0, npf = 0;
        for (auto & kv : s.layers) {
            const layer_stat & L = kv.second;
            dist += L.count.size();
            ovl += L.overlap_n ? L.overlap_sum / L.overlap_n : 0;
            sd += L.sd_n ? L.sd_sum / L.sd_n : 0;
            nl++;
            auto it = pf.find(kv.first);
            if (it != pf.end()) {
                pfd += it->second;
                npf++;
            }
        }
        const double ne = s.n_expert, k = s.k;
        printf("{\"depth\": %d, \"tokens\": %d, \"moe_layers\": %d, \"n_expert\": %d, \"n_used\": %d, ", D, T, nl,
               s.n_expert, s.k);
        jnum("distinct", nl ? dist / nl : NAN);
        jnum("distinct_uniform", ne > 0 ? ne * (1 - std::pow(1 - k / ne, T)) : NAN);
        jnum("overlap", nl ? ovl / nl : NAN);
        jnum("overlap_uniform", ne > 0 ? k / ne : NAN);
        jnum("logit_sd", nl ? sd / nl : NAN);
        jnum("prefill_distinct", npf ? pfd / npf : NAN);
        printf("\"logits_nonfinite\": %d}\n", nonfinite);
        fflush(stdout);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
