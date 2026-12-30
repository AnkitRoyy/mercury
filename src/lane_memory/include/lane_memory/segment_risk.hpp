#ifndef LANE_INFLUENCE_CRITIC__SEGMENT_RISK_HPP_
#define LANE_INFLUENCE_CRITIC__SEGMENT_RISK_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LANE_RISK_MAYBE_AVX2 1
#endif

namespace lane_influence_critic
{

constexpr uint8_t SIDE_LEFT = 0;
constexpr uint8_t SIDE_RIGHT = 1;

struct Segment2D
{
  uint32_t id{0};
  uint8_t side{SIDE_LEFT};
  float x0{0.0f};
  float y0{0.0f};
  float x1{0.0f};
  float y1{0.0f};
  float p{1.0f};
  float sigma{0.05f};
  float tx{1.0f};
  float ty{0.0f};
  float nx{0.0f};
  float ny{1.0f};
  float length{0.0f};
};

inline Segment2D make_segment(
  uint32_t id, uint8_t side,
  float x0, float y0, float x1, float y1,
  float p, float sigma,
  float ref_fwd_x, float ref_fwd_y)
{
  Segment2D seg;
  seg.id = id;
  seg.side = side;
  seg.x0 = x0;
  seg.y0 = y0;
  seg.x1 = x1;
  seg.y1 = y1;
  seg.p = std::clamp(p, 0.0f, 1.0f);
  seg.sigma = std::max(1e-4f, sigma);

  const float dx = x1 - x0;
  const float dy = y1 - y0;
  const float len = std::hypot(dx, dy);
  seg.length = len;
  if (len > 1e-5f) {
    float tx = dx / len;
    float ty = dy / len;
    // Align tangent with robot forward direction so LEFT/RIGHT outward normals stay consistent
    if (tx * ref_fwd_x + ty * ref_fwd_y < 0.0f) {
      tx = -tx;
      ty = -ty;
      seg.x0 = x1;
      seg.y0 = y1;
      seg.x1 = x0;
      seg.y1 = y0;
    }
    seg.tx = tx;
    seg.ty = ty;
  } else {
    const float rn = std::max(1e-5f, std::hypot(ref_fwd_x, ref_fwd_y));
    seg.tx = ref_fwd_x / rn;
    seg.ty = ref_fwd_y / rn;
  }

  // Outward normal: +left for LEFT lane, -left (right) for RIGHT lane
  if (side == SIDE_LEFT) {
    seg.nx = -seg.ty;
    seg.ny = seg.tx;
  } else {
    seg.nx = seg.ty;
    seg.ny = -seg.tx;
  }
  return seg;
}

inline float normal_cdf(float z)
{
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * (1.0f + std::erff(z * kInvSqrt2));
}

inline float normal_cdf_fast(float z)
{
  // Linear-interpolated Phi(z) LUT on [-5.5, 5.5]: 4096 bins => max error <= 2.2e-7 (< 1e-6).
  constexpr float kZMin = -5.5f;
  constexpr float kZMax = 5.5f;
  constexpr int kBins = 4096;
  constexpr float kScale = static_cast<float>(kBins) / (kZMax - kZMin);
  static const auto lut = []() {
    std::array<float, kBins + 1> t{};
    for (int i = 0; i <= kBins; ++i) {
      const float z = kZMin + (kZMax - kZMin) * (static_cast<float>(i) / static_cast<float>(kBins));
      t[i] = normal_cdf(z);
    }
    return t;
  }();
  if (z <= kZMin) return 0.0f;
  if (z >= kZMax) return 1.0f;
  const float pos = (z - kZMin) * kScale;
  const int idx = static_cast<int>(pos);
  const float frac = pos - static_cast<float>(idx);
  return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
}

inline float crossing_probability(float signed_e, float sigma, float p)
{
  const float s = std::max(1e-4f, sigma);
  return std::clamp(p * normal_cdf(signed_e / s), 0.0f, 1.0f);
}

/**
 * @brief Evaluate P_cross of point (px, py) against a 2D lane segment.
 *
 * Points longitudinally within [0, length] get exact signed normal distance.
 * Points past segment endpoints decay smoothly up to endcap_margin_m.
 */
inline float point_segment_crossing_prob(
  float px, float py, const Segment2D & seg, float endcap_margin_m = 0.25f)
{
  const float rx = px - seg.x0;
  const float ry = py - seg.y0;
  const float along = rx * seg.tx + ry * seg.ty;
  float end_dist = 0.0f;
  if (along < 0.0f) {
    end_dist = -along;
  } else if (along > seg.length) {
    end_dist = along - seg.length;
  }
  if (end_dist > endcap_margin_m) {
    return 0.0f;
  }

  const float signed_e = rx * seg.nx + ry * seg.ny;
  // Fast tail skip: Phi(-5.5) < 2e-8; Phi(+5.5) > 0.99999998
  float p_cross;
  if (signed_e < -5.5f * seg.sigma) {
    return 0.0f;
  } else if (signed_e > 5.5f * seg.sigma) {
    p_cross = seg.p;
  } else {
    p_cross = crossing_probability(signed_e, seg.sigma, seg.p);
  }
  if (end_dist <= 0.0f || endcap_margin_m <= 1e-5f) {
    return p_cross;
  }
  const float taper = 1.0f - (end_dist / endcap_margin_m);
  return p_cross * taper;
}

struct FootprintCorners
{
  std::array<float, 4> x{0.345f, 0.345f, -0.380f, -0.380f};
  std::array<float, 4> y{0.370f, -0.370f, -0.370f, 0.370f};
};

#ifdef LANE_RISK_MAYBE_AVX2
namespace detail
{
__attribute__((target("avx2,fma")))
inline __m256 phi_avx2(__m256 z)
{
  const __m256 v_zero = _mm256_setzero_ps();
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_half = _mm256_set1_ps(0.5f);
  const __m256 v_inv_s2 = _mm256_set1_ps(0.70710678118654752440f);
  const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 v_z_lo = _mm256_set1_ps(-5.5f);
  const __m256 v_z_hi = _mm256_set1_ps(5.5f);
  const __m256 zc = _mm256_min_ps(v_z_hi, _mm256_max_ps(v_z_lo, z));
  const __m256 x = _mm256_mul_ps(zc, v_inv_s2);
  const __m256 ax = _mm256_andnot_ps(v_sign_mask, x);

  // Abramowitz & Stegun 7.1.26 erf(|x|) + degree-6 2^f exp(-x^2): max err < 2e-7 (< 1e-6).
  const __m256 t = _mm256_div_ps(v_one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), ax, v_one));
  const __m256 neg_x2 = _mm256_sub_ps(v_zero, _mm256_mul_ps(ax, ax));
  const __m256 s = _mm256_mul_ps(neg_x2, _mm256_set1_ps(1.4426950408889634f));
  const __m256 k = _mm256_round_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 f = _mm256_sub_ps(s, k);
  __m256 p2 = _mm256_set1_ps(0.0001540353f);
  p2 = _mm256_fmadd_ps(p2, f, _mm256_set1_ps(0.0013333558f));
  p2 = _mm256_fmadd_ps(p2, f, _mm256_set1_ps(0.0096181291f));
  p2 = _mm256_fmadd_ps(p2, f, _mm256_set1_ps(0.0555041087f));
  p2 = _mm256_fmadd_ps(p2, f, _mm256_set1_ps(0.2402265070f));
  p2 = _mm256_fmadd_ps(p2, f, _mm256_set1_ps(0.6931471806f));
  p2 = _mm256_fmadd_ps(p2, f, v_one);
  const __m256i ki = _mm256_slli_epi32(
    _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  const __m256 exp_neg_x2 = _mm256_mul_ps(p2, _mm256_castsi256_ps(ki));

  __m256 poly = _mm256_set1_ps(1.061405429f);
  poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027f));
  poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741f));
  poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736f));
  poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592f));
  const __m256 erfc_abs = _mm256_mul_ps(_mm256_mul_ps(poly, t), exp_neg_x2);
  const __m256 erf_abs = _mm256_sub_ps(v_one, erfc_abs);
  const __m256 erf_val = _mm256_xor_ps(erf_abs, _mm256_and_ps(v_sign_mask, x));
  const __m256 phi = _mm256_mul_ps(v_half, _mm256_add_ps(v_one, erf_val));
  const __m256 m_lo = _mm256_cmp_ps(z, v_z_lo, _CMP_LT_OQ);
  const __m256 m_hi = _mm256_cmp_ps(z, v_z_hi, _CMP_GT_OQ);
  return _mm256_blendv_ps(_mm256_blendv_ps(phi, v_zero, m_lo), v_one, m_hi);
}

__attribute__((target("avx2,fma")))
inline void compute_segment_risks_avx2(
  const float * traj_x,
  const float * traj_y,
  const float * traj_yaw,
  size_t batch_size,
  size_t time_steps,
  size_t step,
  const std::vector<Segment2D> & segments,
  const FootprintCorners & fp,
  float endcap_margin_m,
  std::vector<float> & out_risks)
{
  const size_t n_seg = segments.size();
  const size_t n_t = (time_steps + step - 1) / step;
  const size_t n_pad = (n_t + 7) & ~size_t(7);
  const bool has_endcap = (endcap_margin_m > 1e-5f);
  const float inv_margin = has_endcap ? (1.0f / endcap_margin_m) : 0.0f;

  float fp_r_max = 0.0f;
  for (size_t k = 0; k < 4; ++k) {
    fp_r_max = std::max(fp_r_max, std::hypot(fp.x[k], fp.y[k]));
  }
  std::vector<float> cx_s(n_seg), cy_s(n_seg), reach_s(n_seg), inv_sig_s(n_seg);
  for (size_t s = 0; s < n_seg; ++s) {
    cx_s[s] = 0.5f * (segments[s].x0 + segments[s].x1);
    cy_s[s] = 0.5f * (segments[s].y0 + segments[s].y1);
    reach_s[s] = 0.5f * segments[s].length + endcap_margin_m + fp_r_max + 5.5f * segments[s].sigma;
    inv_sig_s[s] = 1.0f / std::max(1e-4f, segments[s].sigma);
  }

  std::vector<float> wx(4 * n_pad, 0.0f), wy(4 * n_pad, 0.0f);
  const __m256 v_zero = _mm256_setzero_ps();
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_inv_m = _mm256_set1_ps(inv_margin);

  for (size_t i = 0; i < batch_size; ++i) {
    const size_t row_off = i * time_steps;
    float x_min = std::numeric_limits<float>::infinity();
    float x_max = -std::numeric_limits<float>::infinity();
    float y_min = std::numeric_limits<float>::infinity();
    float y_max = -std::numeric_limits<float>::infinity();
    size_t ti = 0;
    for (size_t t = 0; t < time_steps; t += step, ++ti) {
      const float x = traj_x[row_off + t];
      const float y = traj_y[row_off + t];
      const float yaw = traj_yaw[row_off + t];
      if (x < x_min) x_min = x;
      if (x > x_max) x_max = x;
      if (y < y_min) y_min = y;
      if (y > y_max) y_max = y;
      const float cy = std::cos(yaw);
      const float sy = std::sin(yaw);
      for (size_t k = 0; k < 4; ++k) {
        wx[k * n_pad + ti] = x + cy * fp.x[k] - sy * fp.y[k];
        wy[k * n_pad + ti] = y + sy * fp.x[k] + cy * fp.y[k];
      }
    }
    // Repeat last valid corner in unused tail lanes so max-reduction stays exact
    for (; ti < n_pad; ++ti) {
      for (size_t k = 0; k < 4; ++k) {
        wx[k * n_pad + ti] = wx[k * n_pad + n_t - 1];
        wy[k * n_pad + ti] = wy[k * n_pad + n_t - 1];
      }
    }

    for (size_t s = 0; s < n_seg; ++s) {
      const float r = reach_s[s];
      if (x_max < cx_s[s] - r || x_min > cx_s[s] + r ||
          y_max < cy_s[s] - r || y_min > cy_s[s] + r)
      {
        continue;
      }
      const auto & seg = segments[s];
      const __m256 v_x0 = _mm256_set1_ps(seg.x0);
      const __m256 v_y0 = _mm256_set1_ps(seg.y0);
      const __m256 v_tx = _mm256_set1_ps(seg.tx);
      const __m256 v_ty = _mm256_set1_ps(seg.ty);
      const __m256 v_nx = _mm256_set1_ps(seg.nx);
      const __m256 v_ny = _mm256_set1_ps(seg.ny);
      const __m256 v_len = _mm256_set1_ps(seg.length);
      const __m256 v_invs = _mm256_set1_ps(inv_sig_s[s]);
      const __m256 v_p = _mm256_set1_ps(seg.p);
      __m256 v_peak = v_zero;
      for (size_t k = 0; k < 4; ++k) {
        const float * px = &wx[k * n_pad];
        const float * py = &wy[k * n_pad];
        for (size_t tt = 0; tt < n_pad; tt += 8) {
          const __m256 rx = _mm256_sub_ps(_mm256_loadu_ps(px + tt), v_x0);
          const __m256 ry = _mm256_sub_ps(_mm256_loadu_ps(py + tt), v_y0);
          const __m256 along = _mm256_fmadd_ps(rx, v_tx, _mm256_mul_ps(ry, v_ty));
          __m256 pt;
          if (has_endcap) {
            const __m256 ed = _mm256_max_ps(
              v_zero,
              _mm256_max_ps(_mm256_sub_ps(v_zero, along), _mm256_sub_ps(along, v_len)));
            const __m256 taper = _mm256_max_ps(v_zero, _mm256_fnmadd_ps(ed, v_inv_m, v_one));
            pt = _mm256_mul_ps(v_p, taper);
          } else {
            const __m256 inside = _mm256_and_ps(
              _mm256_cmp_ps(along, v_zero, _CMP_GE_OQ),
              _mm256_cmp_ps(along, v_len, _CMP_LE_OQ));
            pt = _mm256_and_ps(inside, v_p);
          }
          if (_mm256_movemask_ps(_mm256_cmp_ps(pt, v_peak, _CMP_GT_OQ)) == 0) {
            continue;
          }
          const __m256 se = _mm256_fmadd_ps(rx, v_nx, _mm256_mul_ps(ry, v_ny));
          const __m256 pr = _mm256_mul_ps(pt, phi_avx2(_mm256_mul_ps(se, v_invs)));
          v_peak = _mm256_max_ps(v_peak, pr);
        }
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, v_peak);
      float peak = 0.0f;
      for (int m = 0; m < 8; ++m) {
        if (tmp[m] > peak) peak = tmp[m];
      }
      out_risks[s * batch_size + i] = std::clamp(peak, 0.0f, 1.0f);
    }
  }
}
}  // namespace detail
#endif

/**
 * @brief Compute per-segment peak crossing risk P_cross[s, i] across trajectory i.
 *
 * traj_x, traj_y, traj_yaw are row-major [batch_size x time_steps].
 * Output risks has size [num_segments * batch_size] (segment-major).
 */
inline void compute_segment_risks(
  const float * traj_x,
  const float * traj_y,
  const float * traj_yaw,
  size_t batch_size,
  size_t time_steps,
  size_t point_step,
  const std::vector<Segment2D> & segments,
  const FootprintCorners & fp,
  float endcap_margin_m,
  std::vector<float> & out_risks)
{
  const size_t n_seg = segments.size();
  out_risks.assign(n_seg * batch_size, 0.0f);
  if (n_seg == 0 || batch_size == 0 || time_steps == 0) {
    return;
  }

  const size_t step = std::max<size_t>(1, point_step);
#ifdef LANE_RISK_MAYBE_AVX2
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    detail::compute_segment_risks_avx2(
      traj_x, traj_y, traj_yaw, batch_size, time_steps, step,
      segments, fp, endcap_margin_m, out_risks);
    return;
  }
#endif

  const size_t n_t = (time_steps + step - 1) / step;
  const bool has_endcap = (endcap_margin_m > 1e-5f);
  const float inv_margin = has_endcap ? (1.0f / endcap_margin_m) : 0.0f;

  // Precompute per-segment bounds once per call
  std::vector<float> cx_s(n_seg), cy_s(n_seg), reach_s(n_seg), inv_sig_s(n_seg);
  float fp_r_max = 0.0f;
  for (size_t k = 0; k < 4; ++k) {
    fp_r_max = std::max(fp_r_max, std::hypot(fp.x[k], fp.y[k]));
  }
  for (size_t s = 0; s < n_seg; ++s) {
    cx_s[s] = 0.5f * (segments[s].x0 + segments[s].x1);
    cy_s[s] = 0.5f * (segments[s].y0 + segments[s].y1);
    reach_s[s] = 0.5f * segments[s].length + endcap_margin_m + fp_r_max + 5.5f * segments[s].sigma;
    inv_sig_s[s] = 1.0f / std::max(1e-4f, segments[s].sigma);
  }

  // Reusable per-trajectory corner buffers (4 corners per sampled step -> tight L1 layout)
  std::vector<float> wx(n_t * 4), wy(n_t * 4), sx_t(n_t), sy_t(n_t);
  const float kLutMin = -5.5f;
  const float kLutScale = 4096.0f / 11.0f;
  static const auto kPhiLut = []() {
    std::array<float, 4097> t{};
    for (int i = 0; i <= 4096; ++i) {
      t[i] = normal_cdf(-5.5f + 11.0f * (static_cast<float>(i) / 4096.0f));
    }
    return t;
  }();

  for (size_t i = 0; i < batch_size; ++i) {
    const size_t row_off = i * time_steps;
    float x_min = std::numeric_limits<float>::infinity();
    float x_max = -std::numeric_limits<float>::infinity();
    float y_min = std::numeric_limits<float>::infinity();
    float y_max = -std::numeric_limits<float>::infinity();
    size_t ti = 0;
    for (size_t t = 0; t < time_steps; t += step, ++ti) {
      const float x = traj_x[row_off + t];
      const float y = traj_y[row_off + t];
      const float yaw = traj_yaw[row_off + t];
      sx_t[ti] = x;
      sy_t[ti] = y;
      if (x < x_min) x_min = x;
      if (x > x_max) x_max = x;
      if (y < y_min) y_min = y;
      if (y > y_max) y_max = y;
      const float cy = std::cos(yaw);
      const float sy = std::sin(yaw);
      const size_t b = ti * 4;
      for (size_t k = 0; k < 4; ++k) {
        wx[b + k] = x + cy * fp.x[k] - sy * fp.y[k];
        wy[b + k] = y + sy * fp.x[k] + cy * fp.y[k];
      }
    }

    for (size_t s = 0; s < n_seg; ++s) {
      const float r = reach_s[s];
      if (x_max < cx_s[s] - r || x_min > cx_s[s] + r ||
          y_max < cy_s[s] - r || y_min > cy_s[s] + r)
      {
        continue;
      }
      const auto & seg = segments[s];
      const float inv_sig = inv_sig_s[s];
      const float e_lo = -5.5f * seg.sigma;
      const float e_hi = 5.5f * seg.sigma;
      const float x0 = seg.x0, y0 = seg.y0;
      const float tx_s = seg.tx, ty_s = seg.ty;
      const float nx_s = seg.nx, ny_s = seg.ny;
      const float len_s = seg.length;
      const float seg_p = seg.p;
      const float mid_al_lo = -endcap_margin_m - fp_r_max;
      const float mid_al_hi = len_s + endcap_margin_m + fp_r_max;
      const float mid_se_lo = e_lo - fp_r_max;

      float peak = 0.0f;
      for (size_t tt = 0; tt < n_t; ++tt) {
        const float cx0 = sx_t[tt] - x0;
        const float cy0 = sy_t[tt] - y0;
        const float cal = cx0 * tx_s + cy0 * ty_s;
        if (cal < mid_al_lo || cal > mid_al_hi) continue;
        const float cse = cx0 * nx_s + cy0 * ny_s;
        if (cse < mid_se_lo) continue;
        const float cd = (cal < 0.0f) ? (-cal) : ((cal > len_s) ? (cal - len_s) : 0.0f);
        if (has_endcap && cd > fp_r_max) {
          const float ub_taper = std::max(0.0f, 1.0f - (cd - fp_r_max) * inv_margin);
          if (seg_p * ub_taper <= peak) continue;
        }
        const size_t b = tt * 4;
        for (size_t k = 0; k < 4; ++k) {
          const float rx = wx[b + k] - x0;
          const float ry = wy[b + k] - y0;
          const float along = rx * tx_s + ry * ty_s;
          float taper = 1.0f;
          if (along < 0.0f) {
            const float ed = -along;
            if (ed >= endcap_margin_m) continue;
            taper = 1.0f - ed * inv_margin;
          } else if (along > len_s) {
            const float ed = along - len_s;
            if (ed >= endcap_margin_m) continue;
            taper = 1.0f - ed * inv_margin;
          }
          const float pt = seg_p * taper;
          if (pt <= peak) continue;
          const float se = rx * nx_s + ry * ny_s;
          if (se < e_lo) continue;
          float phi;
          if (se >= e_hi) {
            phi = 1.0f;
          } else {
            const float pos = (se * inv_sig - kLutMin) * kLutScale;
            if (pos <= 0.0f) {
              phi = 0.0f;
            } else if (pos >= 4096.0f) {
              phi = 1.0f;
            } else {
              const int li = static_cast<int>(pos);
              const float fr = pos - static_cast<float>(li);
              phi = kPhiLut[li] + fr * (kPhiLut[li + 1] - kPhiLut[li]);
            }
          }
          const float pr = pt * phi;
          if (pr > peak) peak = pr;
        }
        if (peak >= seg_p) break;
      }
      out_risks[s * batch_size + i] = std::clamp(peak, 0.0f, 1.0f);
    }
  }
}

/**
 * @brief Compute softmax weights w_i = exp(-(S_i - S_min)/lambda) / Z and ESS.
 */
inline double compute_softmax_weights(
  const float * costs,
  size_t n,
  double temperature,
  std::vector<double> & out_w)
{
  out_w.assign(n, 0.0);
  if (n == 0 || temperature <= 1e-9) {
    return 0.0;
  }
  double min_c = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(costs[i]) && costs[i] < min_c) {
      min_c = costs[i];
    }
  }
  if (!std::isfinite(min_c)) {
    return 0.0;
  }
  double sum_w = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double c = costs[i];
    if (!std::isfinite(c)) {
      continue;
    }
    const double v = std::exp(-(c - min_c) / temperature);
    out_w[i] = v;
    sum_w += v;
  }
  if (sum_w <= 1e-300) {
    return 0.0;
  }
  double sum_w2 = 0.0;
  const double inv_sum = 1.0 / sum_w;
  for (size_t i = 0; i < n; ++i) {
    out_w[i] *= inv_sum;
    sum_w2 += out_w[i] * out_w[i];
  }
  return (sum_w2 > 1e-300) ? (1.0 / sum_w2) : 0.0;
}

/**
 * @brief Numerically stable KL(w || w^{-g}) = ln E_w[exp(delta/lambda)] - E_w[delta]/lambda.
 *
 * delta[i] = S_with[i] - S_without[i].
 */
inline double compute_kl_divergence(
  const std::vector<double> & w,
  const std::vector<double> & delta,
  double temperature)
{
  const size_t n = w.size();
  if (n == 0 || delta.size() != n || temperature <= 1e-9) {
    return 0.0;
  }
  double max_scaled = -std::numeric_limits<double>::infinity();
  double ew_delta = 0.0;
  bool any_pos = false;
  for (size_t i = 0; i < n; ++i) {
    if (w[i] <= 0.0) {
      continue;
    }
    any_pos = true;
    const double scaled = delta[i] / temperature;
    if (scaled > max_scaled) {
      max_scaled = scaled;
    }
    ew_delta += w[i] * delta[i];
  }
  if (!any_pos || !std::isfinite(max_scaled)) {
    return 0.0;
  }
  double sum_exp = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (w[i] <= 0.0) {
      continue;
    }
    sum_exp += w[i] * std::exp((delta[i] / temperature) - max_scaled);
  }
  if (sum_exp <= 1e-300) {
    return 0.0;
  }
  const double kl = max_scaled + std::log(sum_exp) - (ew_delta / temperature);
  return std::max(0.0, kl);
}

inline double pinsker_control_bound(double kl_div, double u_range)
{
  return 0.5 * std::max(0.0, u_range) * std::sqrt(2.0 * std::max(0.0, kl_div));
}

}  // namespace lane_influence_critic

#endif  // LANE_INFLUENCE_CRITIC__SEGMENT_RISK_HPP_
