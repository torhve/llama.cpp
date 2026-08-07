#pragma once

// NOTE: do NOT include fattn-mma-f16.cuh here — it has no include guard and is
// already included by fattn.cu before this header (inclusion order matters).
// Forward-declare the static entry (defined in fattn.cu, same TU) instead.
static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);


// ============================================================================
// P1 scaffold — native RDNA4 (gfx1201) FlashAttention kernel, q8_0 KV priority.
// Plan: /ai/PLAN-NATIVE-FA.md   Branch: p1-native-fa
//
// Status: entry point + dispatch hook established. Kernel body is currently a
// wrapper around the PROVEN native MMA kernel (fattn-mma-f16.cuh) so the build
// and A/B harness work before any structural change. Correct by construction.
//
// Iteration points for P1 (in order):
//   (a) 4-wave (128-thread) block structure — base kernel uses 64 threads
//       (2 warps) for DKQ=256; rocWMMA's 128-thread parallelism is the one
//       thing it does better.
//   (b) register prefetch depth 2 — manual double buffering of K/V fragments;
//       no cp.async on HIP (nstages collapses to 0), so software pipelining is
//       the only way to overlap loads with WMMA.
//   (c) q8_0 in-kernel dequant — skip the full-tensor to_fp16 pre-convert
//       (launch_fattn need_f16_K/V=true) and stream 138KB/token instead of
//       260KB. Dequant VALU must dual-issue under WMMA (RDNA4 2x VALU headroom).
//   (d) f32 acc + warp-shuffle softmax — already present in the base kernel.
//
// P2 constraint (verified 2026-08-07): keep P as the PV B-operand. The acc
// fragment layout is the TRANSPOSE of the A/B fragment layout on gfx1201, but
// with P-as-B the bridge is a free register pack (acc.x[i] -> f32->half ->
// b.x[i], same index order; zero LDS, zero shuffle, zero sync). The rocWMMA
// kernel pays an LDS store/reload + 2 __syncthreads per N-block here.
// ============================================================================

static void ggml_cuda_flash_attn_ext_mma_f16_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // P1 q8_0 in-kernel dequant path: DKQ=DV=256 (Qwen3.6 class) with q8_0 KV.
    // Shape gates are intentionally conservative: anything outside the instantiated
    // cases falls back to the base native kernel (f16 pre-convert path), which is
    // always correct.
    const bool q8_ok = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
                       Q->ne[0] == 256 && V->ne[0] == 256;
    if (!q8_ok) {
        ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        return;
    }

    // Mirror the ncols selection of ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2
    // (fattn.cu) restricted to the 256/256 instantiations we compiled.
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    bool use_gqa_opt = mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (use_gqa_opt && gqa_ratio > 4) { // ncols2 = 8 (prefill path for our models)
        // Experiment (2026-08-07): GGML_RDNA4_NCOLS1=4 forces the (4,8) tile
        // (ncols=32, 3 blocks/SM smem config) for all prefill sizes.
        const bool force_ncols1_4 = getenv("GGML_RDNA4_NCOLS1") != nullptr;
        if (Q->ne[1] <= 2)      { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2,  8, true>(ctx, dst); return; }
        else if (Q->ne[1] <= 4) { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  8, true>(ctx, dst); return; }
        else if (force_ncols1_4) { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  8, true>(ctx, dst); return; }
        else                    { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  8, true>(ctx, dst); return; }
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        // ncols2 = 4 / 2 not instantiated for q8_0 yet -> base path (correct, pre-convert)
        ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        return;
    }

    // ncols2 = 1 path: decode (ne[1]=1) and small batches -> (16,1); larger -> base.
    if (Q->ne[1] <= 16) {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16,  1, true>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
}

