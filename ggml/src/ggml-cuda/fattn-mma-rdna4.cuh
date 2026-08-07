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
    // TODO P1(a): replace wrapper with the new kernel. Until then, route to the
    // proven native MMA kernel so correctness baselines (backend-ops, bench A/B)
    // are green before the first structural change.
    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
}
