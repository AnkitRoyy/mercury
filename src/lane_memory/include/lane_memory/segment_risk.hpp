#ifndef LANE_INFLUENCE_CRITIC__SEGMENT_RISK_HPP_
#define LANE_INFLUENCE_CRITIC__SEGMENT_RISK_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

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
  std::array<float, 4> x{0.305f, 0.305f, -0.340f, -0.340f};
  std::array<float, 4> y{0.330f, -0.330f, -0.330f, 0.330f};
};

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
  for (size_t i = 0; i < batch_size; ++i) {
    const size_t row_off = i * time_steps;
    for (size_t t = 0; t < time_steps; t += step) {
      const float x = traj_x[row_off + t];
      const float y = traj_y[row_off + t];
      const float yaw = traj_yaw[row_off + t];
      const float cy = std::cos(yaw);
      const float sy = std::sin(yaw);

      std::array<float, 4> wx;
      std::array<float, 4> wy;
      for (size_t k = 0; k < 4; ++k) {
        wx[k] = x + cy * fp.x[k] - sy * fp.y[k];
        wy[k] = y + sy * fp.x[k] + cy * fp.y[k];
      }

      for (size_t s = 0; s < n_seg; ++s) {
        const auto & seg = segments[s];
        // Fast bounding-box reject against robot pose
        const float cx_s = 0.5f * (seg.x0 + seg.x1);
        const float cy_s = 0.5f * (seg.y0 + seg.y1);
        const float max_reach = 0.5f * seg.length + endcap_margin_m + 0.5f + 5.5f * seg.sigma;
        if (std::fabs(x - cx_s) > max_reach || std::fabs(y - cy_s) > max_reach) {
          continue;
        }
        float peak = out_risks[s * batch_size + i];
        for (size_t k = 0; k < 4; ++k) {
          const float pr = point_segment_crossing_prob(wx[k], wy[k], seg, endcap_margin_m);
          if (pr > peak) {
            peak = pr;
          }
        }
        out_risks[s * batch_size + i] = peak;
      }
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
