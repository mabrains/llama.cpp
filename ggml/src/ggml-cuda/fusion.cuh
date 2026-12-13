#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "l2-hint.cuh"

#include <map>

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// whether the nodes [node_idx, node_idx + node_count) can be fused without an output overwriting a still needed input
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          int                 node_idx,
                                          int                 node_count,
                                          const int *         out_nodes,
                                          int                 out_count,
                                          const ggml_tensor * may_alias         = nullptr,
                                          bool                allow_exact_alias = false);

// Prism fusions tried by the graph compute loop before ggml_cuda_try_fuse (see fusion.cu)
// GLU -> MUL(signs) -> RESHAPE -> MUL_MAT(Hadamard) feeding MMQ mat-muls: returns the nodes consumed (4) or 0
int ggml_cuda_try_glu_fwht_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
// a Hadamard rotation whose uses are all q8_1 mat-vecs quantizes its own output: returns the nodes consumed or 0
int ggml_cuda_try_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
// GDN decode conv chain and recurrent-state gathers folded into the fused launches (true: node handled)
bool ggml_cuda_try_gdn_conv_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_conv_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
// L2 prefetch hint for the PTQ1_0 mat-vec that follows node i
ggml_cuda_l2_hint_t ggml_cuda_l2_hint_for_node(const ggml_cgraph * cgraph, int i);

// GGML_CUDA_TAIL_VERIFY: fused Gemma 4 MoE tails waiting for the bit-for-bit check against the unfused nodes
struct ggml_cuda_tail_verify_entry {
    float * scratch; int tag;
    // q8_1 check of the attn_norm output (GGML_CUDA_TAIL_FUSION=3): the fused rows and a scratch for the reference quantize
    const void * q8_fused = nullptr; void * q8_ref = nullptr; const ggml_tensor * norm_out = nullptr;
    int64_t ne0_pad = 0; int64_t nrows = 0;
};
std::map<const ggml_tensor *, ggml_cuda_tail_verify_entry> & ggml_cuda_tail_verify_pending();
