#pragma once

// SME2 dilated-conv (and optional 1x1 tail) kernels for the fused WaveNet engine.
// Channel-major activation layout — no C↔frame transpose into ZA.
// Compiled in a separate TU with -march=armv8.2-a+sme2; runtime-gated.

#if defined(NAM_ENABLE_FUSED) && defined(NAM_ENABLE_SME2)

namespace nam
{
namespace wavenet
{
namespace fused
{

/// Cached Darwin sysctl check for FEAT_SME + FEAT_SME2.
bool sme2_available();

/// Channel-major dilated conv ABI.
/// taps_ch0[k] points at channel 0 of tap k; channel c is taps_ch0[k] + c * tap_stride.
/// z is planar: z[c * z_stride + f]. W layout unchanged: W[j*C + i] = out i, in j.
/// C must be 8 or 16. Returns false if this build cannot supply the kernel.
bool try_get_sme2_conv_cm(
  int channels, void (**out_conv)(const float* const* taps_ch0, int tap_stride, int num_taps, const float* W,
                                  const float* bias, const float* mixin, const float* cond, float* z, int z_stride,
                                  int num_frames));

/// Channel-major 1x1 residual tail via ZA (same MOPA shape as K=1 conv).
/// If has_l1x1: for each channel row, lin[c] += (L * a + bias)[c]; always head_sum[c] += a[c].
bool try_get_sme2_tail_cm(int channels,
                          void (**out_tail)(const float* z, int z_stride, const float* L, const float* lb,
                                            bool has_l1x1, float* head_sum, int head_stride, float* lin, int lin_stride,
                                            int num_frames));

} // namespace fused
} // namespace wavenet
} // namespace nam

#endif
