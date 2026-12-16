// CUDA: fused mat-vec output over q8_1 rows that a Hadamard transform left in its own output buffer.
//
// Since #34089 the gate/up/GLU fusion may write its output over its src1, because mmvq normally quantizes src1 into
// a pool buffer before the matmul writes. A Prism Hadamard transform whose every use is a PQ2_0/PTQ1_0 mat-vec
// writes the q8_1 rows into its own output buffer instead (ggml_cuda_fwht_q8), and mmvq reads them there. On Bonsai 2
// decode ggml-alloc placed the GLU output of the last layer (one output row) over those rows: blocks that finished
// early overwrote rows other blocks still read, and the logits became NaN.
//
// This test places the GLU output over the transform output by hand and compares it with a layout without the
// overlap. Both layouts run the same kernels, so the results must be equal. It covers the plain transform
// (MUL signs, RESHAPE, MUL_MAT; ggml_cuda_try_fwht_q8) and the fused residual + norm + transform input. It is skipped
// without a CUDA device.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t K  = 4096;  // hidden size and Hadamard width of Bonsai 2 9B
static constexpr int64_t F  = 8192;  // FFN rows: a GLU output at 0 spans 32 KiB and covers the q8_1 rows at 16 KiB
static constexpr size_t  KB = 1024;

struct test_weights {
    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer_t buf    = nullptr;
    ggml_tensor *         rot    = nullptr;
    ggml_tensor *         signs  = nullptr;
    ggml_tensor *         norm_w = nullptr;
    ggml_tensor *         w_gate = nullptr;
    ggml_tensor *         w_up   = nullptr;
};

static void set_quantized(ggml_tensor * w, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t                   rows_per_chunk = 256;
    const size_t                    row_size       = ggml_row_size(w->type, w->ne[0]);
    std::vector<float>              src(rows_per_chunk * w->ne[0]);
    std::vector<uint8_t>            dst(rows_per_chunk * row_size);
    for (int64_t r = 0; r < w->ne[1]; r += rows_per_chunk) {
        for (float & v : src) {
            v = nd(rng);
        }
        ggml_quantize_chunk(w->type, src.data(), dst.data(), 0, rows_per_chunk, w->ne[0], nullptr);
        ggml_backend_tensor_set(w, dst.data(), r * row_size, rows_per_chunk * row_size);
    }
}

static test_weights make_weights(ggml_backend_t backend) {
    test_weights     w;
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    w.ctx               = ggml_init(ip);
    w.rot               = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, K, K);
    w.signs             = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, K);
    w.norm_w            = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, K);
    w.w_gate            = ggml_new_tensor_2d(w.ctx, GGML_TYPE_PQ2_0, K, F);
    w.w_up              = ggml_new_tensor_2d(w.ctx, GGML_TYPE_PQ2_0, K, F);
    w.buf               = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
    ggml_backend_buffer_set_usage(w.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937                    rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // normalized Sylvester Hadamard matrix
    std::vector<float> h(K * K);
    const float        scale = 1.0f / std::sqrt((float) K);
    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = 0; j < K; ++j) {
            int parity = 0;
            for (int64_t m = i & j; m != 0; m &= m - 1) {
                parity ^= 1;
            }
            h[i * K + j] = parity ? -scale : scale;
        }
    }
    ggml_backend_tensor_set(w.rot, h.data(), 0, ggml_nbytes(w.rot));

    std::vector<float> v(K);
    for (float & s : v) {
        s = (rng() & 1) ? 1.0f : -1.0f;
    }
    ggml_backend_tensor_set(w.signs, v.data(), 0, ggml_nbytes(w.signs));
    for (float & s : v) {
        s = 1.0f + 0.1f * nd(rng);
    }
    ggml_backend_tensor_set(w.norm_w, v.data(), 0, ggml_nbytes(w.norm_w));

    set_quantized(w.w_gate, rng);
    set_quantized(w.w_up, rng);
    return w;
}

// with_norm: ADD -> RMS_NORM -> MUL(weight) in front of the transform (the input of every Bonsai 2 FFN)
static std::vector<float> run(ggml_backend_t             backend,
                              const test_weights &       w,
                              bool                       with_norm,
                              bool                       overlap,
                              const std::vector<float> & in_a,
                              const std::vector<float> & in_b) {
    ggml_init_params ip  = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor * x = a;
    if (with_norm) {
        x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w.norm_w);
    }
    x                = ggml_reshape_4d(ctx, ggml_mul(ctx, x, w.signs), K, 1, 1, 1);
    ggml_tensor * mm = ggml_mul_mat(ctx, w.rot, x);
    ggml_mul_mat_set_hint(mm, GGML_HINT_SRC0_IS_HADAMARD);
    ggml_tensor * mm_r = ggml_reshape_4d(ctx, mm, K, 1, 1, 1);
    ggml_tensor * gate = ggml_mul_mat(ctx, w.w_gate, mm_r);
    ggml_tensor * up   = ggml_mul_mat(ctx, w.w_up, mm_r);
    ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
    ggml_set_output(glu);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, glu);

    // the layout of the failing graph: GLU output at 0, transform output at 16 KiB, gate and up after them
    ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(backend, 1024 * KB);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_buffer_clear(buf, 0);
    char * base  = (char *) ggml_backend_buffer_get_base(buf);
    size_t next  = 512 * KB;
    auto   place = [&](ggml_tensor * t) {
        size_t off;
        if (t == glu) {
            off = overlap ? 0 : 448 * KB;
        } else if (t == mm) {
            off = 16 * KB;
        } else if (t == gate) {
            off = 64 * KB;
        } else if (t == up) {
            off = 128 * KB;
        } else {
            off = next;
            next += 32 * KB;
        }
        GGML_ASSERT(ggml_backend_tensor_alloc(buf, t, base + off) == GGML_STATUS_SUCCESS);
    };
    place(a);
    place(b);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->view_src) {
            GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
        } else {
            place(t);
        }
    }

    ggml_backend_tensor_set(a, in_a.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, in_b.data(), 0, ggml_nbytes(b));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> out(ggml_nelements(glu));
    ggml_backend_tensor_get(glu, out.data(), 0, ggml_nbytes(glu));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        printf("test-fwht-q8-alias: no CUDA device, skipped\n");
        return 0;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    test_weights   w       = make_weights(backend);

    std::mt19937                    rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              in_a(K), in_b(K);
    for (int64_t i = 0; i < K; ++i) {
        in_a[i] = nd(rng);
        in_b[i] = nd(rng);
    }

    int n_fail = 0;
    for (bool with_norm : { false, true }) {
        const std::vector<float> ref     = run(backend, w, with_norm, false, in_a, in_b);
        const std::vector<float> got     = run(backend, w, with_norm, true, in_a, in_b);
        double                   ref_max = 0.0, err_max = 0.0;
        bool                     finite = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            finite  = finite && std::isfinite(ref[i]) && std::isfinite(got[i]);
            ref_max = std::fmax(ref_max, std::fabs(ref[i]));
            err_max = std::fmax(err_max, std::fabs((double) got[i] - ref[i]));
        }
        const bool ok = finite && ref_max > 0.0 && err_max <= 1e-6 * ref_max;
        printf("%s: %s, max |ref| %g, max |overlap - ref| %g%s\n", with_norm ? "add + norm + transform" : "transform",
               ok ? "OK" : "FAIL", ref_max, err_max, finite ? "" : ", non-finite values");
        n_fail += ok ? 0 : 1;
    }

    ggml_backend_buffer_free(w.buf);
    ggml_free(w.ctx);
    ggml_backend_free(backend);
    return n_fail == 0 ? 0 : 1;
}
