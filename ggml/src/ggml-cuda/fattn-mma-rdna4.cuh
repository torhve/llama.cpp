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

// Templated ncols dispatcher — type_K/type_V must be compile-time ggml_type literals.
template<ggml_type TK, ggml_type TV>
static void ggml_cuda_flash_attn_ext_mma_f16_rdna4_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    bool use_gqa_opt = mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) continue;
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) { use_gqa_opt = false; break; }
        }
    }

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    // 9.2.1 sweep 2026-08-09 (6 depths, q8_0/q8_0 KV, 27B Q4_K_XL, -r 3):
    //   d4096 556.36 vs 555.81 (tie)
    //   d8192 +5.3% | d16384 +6.5% | d32768 +11.6% | d65536 +20.3% | d98304 +21.3%
    // (4,8) 3-block wins at EVERY depth >= 8K. No crossover — occupancy dominates
    // even at shallow context. Plan hypothesis ((8,8) wins shallow) REFUTED.
    // (4,8) is the unconditional default; GGML_RDNA4_NCOLS1=8 forces (8,8) for A/B,
    // GGML_RDNA4_NCOLS1=2 forces (2,8) (9.3.1 ncols=16 smoke test).
    const char * ncols1_env = getenv("GGML_RDNA4_NCOLS1");
    const bool force_ncols1_8  = ncols1_env != nullptr && strcmp(ncols1_env, "8") == 0;
    const bool force_ncols1_2  = ncols1_env != nullptr && strcmp(ncols1_env, "2") == 0;

    if (use_gqa_opt && gqa_ratio > 4) {
        // MTP/SPC verify batches (n_q = n_draft+1, prod n_max=3 -> n_q=4) MUST produce
        // bit-identical logits to decode (n_q = 1): same tile config = same accumulation.
        // Unify ALL n_q <= 16 on (2,8) (the decode config). Was: n_q<=2 -> (2,8),
        // n_q 3..16 -> (4,8) — divergent, unsound MTP acceptance.
        if (Q->ne[1] <= 16)             { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2,  8, TK, TV>(ctx, dst); return; }
        else if (force_ncols1_2)        { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  2,  8, TK, TV>(ctx, dst); return; }
        else if (force_ncols1_8)        { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  8,  8, TK, TV>(ctx, dst); return; }
        else                            { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256,  4,  8, TK, TV>(ctx, dst); return; }
    }
    if (use_gqa_opt && gqa_ratio > 1) { ggml_cuda_flash_attn_ext_mma_f16(ctx, dst); return; }
    if (Q->ne[1] <= 16) { ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16,  1, TK, TV>(ctx, dst); return; }
    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_mma_f16_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // Shape gate: DKQ=DV=256 required for all in-kernel dequant paths.
    if (Q->ne[0] != 256 || V->ne[0] != 256) {
        ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        return;
    }

    // Dispatch by KV type — each case passes compile-time literal to template.
    // Dispatch by KV type — each case passes compile-time ggml_type literals.
    switch (K->type) {
        case GGML_TYPE_Q8_0:
            if (V->type == GGML_TYPE_Q8_0) { ggml_cuda_flash_attn_ext_mma_f16_rdna4_dispatch<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return; }
            if (V->type == GGML_TYPE_Q5_1) { ggml_cuda_flash_attn_ext_mma_f16_rdna4_dispatch<GGML_TYPE_Q8_0, GGML_TYPE_Q5_1>(ctx, dst); return; }
            break;
        case GGML_TYPE_Q4_0:
            if (V->type == GGML_TYPE_Q4_0) { ggml_cuda_flash_attn_ext_mma_f16_rdna4_dispatch<GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return; }
            break;
        default: break;
    }

    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
}

