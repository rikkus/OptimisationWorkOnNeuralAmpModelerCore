#if defined(NAM_ENABLE_FUSED) && defined(NAM_ENABLE_SME2)

  #include "fused_sme2.h"

  #include <cstddef>
  #include <cstdint>
  #include <sys/sysctl.h>

  #if defined(__aarch64__)
    #include <arm_sme.h>
  #endif

namespace nam
{
namespace wavenet
{
namespace fused
{

bool sme2_available()
{
  static const bool v = [] {
    int sme = 0;
    int sme2 = 0;
    size_t n = sizeof(int);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &n, nullptr, 0) != 0)
      return false;
    n = sizeof(int);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &n, nullptr, 0) != 0)
      return false;
    return sme != 0 && sme2 != 0;
  }();
  return v;
}

  #if defined(__aarch64__)

namespace
{

// Channel-major dilated conv: ZA rows = output channels, columns = frames.
// taps_ch0[k][c * tap_stride + f] — contiguous frames per channel, no transpose.
template <int C>
__arm_new("za") __arm_locally_streaming void conv_block_sme2_cm_impl(const float* const* taps_ch0, int tap_stride,
                                                                     int num_taps, const float* W, const float* bias,
                                                                     const float* mixin, const float* cond, float* z,
                                                                     int z_stride, int num_frames)
{
  const uint64_t vl = svcntw();

  auto scalar_frame = [&](int f0) {
    for (int i = 0; i < C; ++i)
    {
      float acc = bias[i];
      for (int k = 0; k < num_taps; ++k)
      {
        const float* Wk = W + static_cast<size_t>(k) * C * C;
        for (int j = 0; j < C; ++j)
          acc += Wk[j * C + i] * taps_ch0[k][j * tap_stride + f0];
      }
      z[i * z_stride + f0] = acc + mixin[i] * cond[f0];
    }
  };

  if (vl < static_cast<uint64_t>(C) || vl > 16)
  {
    for (int f0 = 0; f0 < num_frames; ++f0)
      scalar_frame(f0);
    return;
  }

  const svbool_t pgC = svwhilelt_b32(uint64_t{0}, static_cast<uint64_t>(C));
  const int VL = static_cast<int>(vl);
  const svbool_t pgVL = svwhilelt_b32(uint64_t{0}, vl);

  int f0 = 0;
  for (; f0 + VL <= num_frames; f0 += VL)
  {
    svzero_za();

    for (int i = 0; i < C; ++i)
    {
      svfloat32_t b = svdup_n_f32(bias[i]);
      svwrite_hor_za32_f32_m(/*tile*/ 0, /*slice*/ static_cast<uint32_t>(i), pgVL, b);
    }

    for (int k = 0; k < num_taps; ++k)
    {
      const float* Wk = W + static_cast<size_t>(k) * C * C;
      for (int j = 0; j < C; ++j)
      {
        svfloat32_t zn = svld1_f32(pgC, Wk + static_cast<size_t>(j) * C);
        svfloat32_t zm = svld1_f32(pgVL, taps_ch0[k] + j * tap_stride + f0);
        svmopa_za32_f32_m(/*tile*/ 0, pgC, pgVL, zn, zm);
      }
    }

    // Store ZA rows + mixin*cond into planar z.
    svfloat32_t cond_v = svld1_f32(pgVL, cond + f0);
    for (int i = 0; i < C; ++i)
    {
      svfloat32_t row = svread_hor_za32_f32_m(svundef_f32(), pgVL, /*tile*/ 0, /*slice*/ static_cast<uint32_t>(i));
      row = svmla_n_f32_x(pgVL, row, cond_v, mixin[i]);
      svst1_f32(pgVL, z + i * z_stride + f0, row);
    }
  }

  for (; f0 < num_frames; ++f0)
    scalar_frame(f0);
}

template <int C>
__arm_new("za") __arm_locally_streaming void tail_block_sme2_cm_impl(const float* z, int z_stride, const float* L,
                                                                     const float* lb, bool has_l1x1, float* head_sum,
                                                                     int head_stride, float* lin, int lin_stride,
                                                                     int num_frames)
{
  // head_sum[c] += z[c] (planar add). If has_l1x1: lin[c] += (L*z + lb)[c].
  const uint64_t vl = svcntw();

  auto scalar_frame = [&](int f0) {
    for (int i = 0; i < C; ++i)
      head_sum[i * head_stride + f0] += z[i * z_stride + f0];
    if (!has_l1x1)
      return;
    for (int i = 0; i < C; ++i)
    {
      float acc = lb[i];
      for (int j = 0; j < C; ++j)
        acc += L[j * C + i] * z[j * z_stride + f0];
      lin[i * lin_stride + f0] += acc;
    }
  };

  if (vl < static_cast<uint64_t>(C) || vl > 16)
  {
    for (int f0 = 0; f0 < num_frames; ++f0)
      scalar_frame(f0);
    return;
  }

  const svbool_t pgC = svwhilelt_b32(uint64_t{0}, static_cast<uint64_t>(C));
  const int VL = static_cast<int>(vl);
  const svbool_t pgVL = svwhilelt_b32(uint64_t{0}, vl);

  int f0 = 0;
  for (; f0 + VL <= num_frames; f0 += VL)
  {
    // Vector add head_sum += z
    for (int i = 0; i < C; ++i)
    {
      svfloat32_t hz = svld1_f32(pgVL, head_sum + i * head_stride + f0);
      svfloat32_t zz = svld1_f32(pgVL, z + i * z_stride + f0);
      svst1_f32(pgVL, head_sum + i * head_stride + f0, svadd_f32_x(pgVL, hz, zz));
    }

    if (!has_l1x1)
      continue;

    svzero_za();
    for (int i = 0; i < C; ++i)
    {
      svfloat32_t b = svdup_n_f32(lb[i]);
      svwrite_hor_za32_f32_m(/*tile*/ 0, /*slice*/ static_cast<uint32_t>(i), pgVL, b);
    }
    for (int j = 0; j < C; ++j)
    {
      svfloat32_t zn = svld1_f32(pgC, L + static_cast<size_t>(j) * C);
      svfloat32_t zm = svld1_f32(pgVL, z + j * z_stride + f0);
      svmopa_za32_f32_m(/*tile*/ 0, pgC, pgVL, zn, zm);
    }
    for (int i = 0; i < C; ++i)
    {
      svfloat32_t row = svread_hor_za32_f32_m(svundef_f32(), pgVL, /*tile*/ 0, /*slice*/ static_cast<uint32_t>(i));
      svfloat32_t existing = svld1_f32(pgVL, lin + i * lin_stride + f0);
      svst1_f32(pgVL, lin + i * lin_stride + f0, svadd_f32_x(pgVL, existing, row));
    }
  }

  for (; f0 < num_frames; ++f0)
    scalar_frame(f0);
}

void conv_cm_c8(const float* const* taps_ch0, int tap_stride, int num_taps, const float* W, const float* bias,
                const float* mixin, const float* cond, float* z, int z_stride, int num_frames)
{
  conv_block_sme2_cm_impl<8>(taps_ch0, tap_stride, num_taps, W, bias, mixin, cond, z, z_stride, num_frames);
}

void conv_cm_c16(const float* const* taps_ch0, int tap_stride, int num_taps, const float* W, const float* bias,
                 const float* mixin, const float* cond, float* z, int z_stride, int num_frames)
{
  conv_block_sme2_cm_impl<16>(taps_ch0, tap_stride, num_taps, W, bias, mixin, cond, z, z_stride, num_frames);
}

void tail_cm_c8(const float* z, int z_stride, const float* L, const float* lb, bool has_l1x1, float* head_sum,
                int head_stride, float* lin, int lin_stride, int num_frames)
{
  tail_block_sme2_cm_impl<8>(z, z_stride, L, lb, has_l1x1, head_sum, head_stride, lin, lin_stride, num_frames);
}

void tail_cm_c16(const float* z, int z_stride, const float* L, const float* lb, bool has_l1x1, float* head_sum,
                 int head_stride, float* lin, int lin_stride, int num_frames)
{
  tail_block_sme2_cm_impl<16>(z, z_stride, L, lb, has_l1x1, head_sum, head_stride, lin, lin_stride, num_frames);
}

} // namespace

bool try_get_sme2_conv_cm(int channels,
                          void (**out_conv)(const float* const* taps_ch0, int tap_stride, int num_taps, const float* W,
                                            const float* bias, const float* mixin, const float* cond, float* z,
                                            int z_stride, int num_frames))
{
  if (out_conv == nullptr || !sme2_available())
    return false;
  if (channels == 8)
  {
    *out_conv = &conv_cm_c8;
    return true;
  }
  if (channels == 16)
  {
    *out_conv = &conv_cm_c16;
    return true;
  }
  return false;
}

bool try_get_sme2_tail_cm(int channels,
                          void (**out_tail)(const float* z, int z_stride, const float* L, const float* lb,
                                            bool has_l1x1, float* head_sum, int head_stride, float* lin, int lin_stride,
                                            int num_frames))
{
  if (out_tail == nullptr || !sme2_available())
    return false;
  if (channels == 8)
  {
    *out_tail = &tail_cm_c8;
    return true;
  }
  if (channels == 16)
  {
    *out_tail = &tail_cm_c16;
    return true;
  }
  return false;
}

  #else // !__aarch64__

bool try_get_sme2_conv_cm(int channels,
                          void (**out_conv)(const float* const* taps_ch0, int tap_stride, int num_taps, const float* W,
                                            const float* bias, const float* mixin, const float* cond, float* z,
                                            int z_stride, int num_frames))
{
  (void)channels;
  (void)out_conv;
  return false;
}

bool try_get_sme2_tail_cm(int channels,
                          void (**out_tail)(const float* z, int z_stride, const float* L, const float* lb,
                                            bool has_l1x1, float* head_sum, int head_stride, float* lin, int lin_stride,
                                            int num_frames))
{
  (void)channels;
  (void)out_tail;
  return false;
}

  #endif

} // namespace fused
} // namespace wavenet
} // namespace nam

#endif // NAM_ENABLE_FUSED && NAM_ENABLE_SME2
