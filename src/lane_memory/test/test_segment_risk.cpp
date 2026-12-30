#include <gtest/gtest.h>
#include <cmath>
#include <numeric>
#include <vector>

#include "lane_memory/segment_risk.hpp"

using namespace lane_influence_critic;

TEST(SegmentRiskTest, CrossingProbabilityMatchesAnalyticValues)
{
  // e = -0.20 m inside line, sigma = 0.05 -> Phi(-4) ~= 3.167e-5
  EXPECT_NEAR(crossing_probability(-0.20f, 0.05f, 1.0f), 3.167e-5f, 1e-5f);
  // sigma = 0.20 -> Phi(-1) ~= 0.1587
  EXPECT_NEAR(crossing_probability(-0.20f, 0.20f, 1.0f), 0.158655f, 1e-4f);
  // Scaled by existence probability p
  EXPECT_NEAR(crossing_probability(0.0f, 0.10f, 0.6f), 0.30f, 1e-5f);
}

TEST(SegmentRiskTest, FootprintOrientationSigns)
{
  // Robot at (0,0) facing +x; right lane at y = -2.5
  const Segment2D right_seg = make_segment(1, SIDE_RIGHT, 0.0f, -2.5f, 2.0f, -2.5f, 1.0f, 0.05f, 1.0f, 0.0f);
  const float p_inside = point_segment_crossing_prob(1.0f, -2.3f, right_seg, 0.25f);
  const float p_on = point_segment_crossing_prob(1.0f, -2.5f, right_seg, 0.25f);
  const float p_outside = point_segment_crossing_prob(1.0f, -2.7f, right_seg, 0.25f);
  EXPECT_LT(p_inside, 1e-3f);
  EXPECT_NEAR(p_on, 0.5f, 1e-4f);
  EXPECT_GT(p_outside, 0.999f);
}

TEST(SegmentRiskTest, KlDivergenceAndPinskerBoundMatchDirectFormula)
{
  const std::vector<float> s_with = {1.0f, 2.5f, 4.0f, 10.0f, 0.8f};
  const std::vector<float> s_without = {1.0f, 1.2f, 1.5f, 2.0f, 0.8f};
  const double lam = 0.3;
  const size_t n = s_with.size();

  std::vector<double> w_with, w_without;
  compute_softmax_weights(s_with.data(), n, lam, w_with);
  compute_softmax_weights(s_without.data(), n, lam, w_without);

  double kl_direct = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (w_with[i] > 0.0 && w_without[i] > 0.0) {
      kl_direct += w_with[i] * std::log(w_with[i] / w_without[i]);
    }
  }
  std::vector<double> delta(n);
  for (size_t i = 0; i < n; ++i) {
    delta[i] = static_cast<double>(s_with[i] - s_without[i]);
  }
  const double kl_lse = compute_kl_divergence(w_with, delta, lam);
  EXPECT_NEAR(kl_lse, kl_direct, 1e-9);

  const std::vector<double> cmd_wz = {-0.25, 0.10, 0.20, 0.25, -0.10};
  double u0 = 0.0, u1 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    u0 += w_with[i] * cmd_wz[i];
    u1 += w_without[i] * cmd_wz[i];
  }
  const double bound = pinsker_control_bound(kl_lse, 0.50);
  EXPECT_LE(std::fabs(u0 - u1), bound + 1e-9);
}

TEST(SegmentRiskTest, WhatIfObstacleIncreasesFutureInfluenceOnT2)
{
  // 4 rollouts: 0=left, 1=center, 2=tight right-safe, 3=far-right (crosses right lane)
  const std::vector<float> s_base = {1.0f, 0.5f, 4.0f, 20.0f};
  const std::vector<double> delta_right = {0.0, 0.0, 0.0, 18.0};
  const double lam = 0.3;

  std::vector<double> w_now;
  compute_softmax_weights(s_base.data(), 4, lam, w_now);
  const double d_now = compute_kl_divergence(w_now, delta_right, lam);

  // Virtual obstacle blocks left & center rollouts (0, 1) -> weights shift onto right side (2 vs 3)
  const std::vector<float> s_left_blocked = {501.0f, 500.5f, 4.0f, 20.0f};
  std::vector<double> w_fut;
  compute_softmax_weights(s_left_blocked.data(), 4, lam, w_fut);
  const double d_fut = compute_kl_divergence(w_fut, delta_right, lam);

  EXPECT_LT(d_now, 0.01);
  EXPECT_GT(d_fut, 5.0);
}

TEST(SegmentRiskTest, OptimizedComputeSegmentRisksMatchesReference)
{
  const size_t B = 64, T = 40, step = 2;
  std::vector<float> tx(B * T), ty(B * T), tyaw(B * T);
  for (size_t i = 0; i < B; ++i) {
    const float yaw = -0.35f + 0.70f * (static_cast<float>(i) / static_cast<float>(B - 1));
    float x = 1.5f + 0.02f * static_cast<float>(i % 7);
    float y = -2.2f + 0.03f * static_cast<float>(i % 11);
    for (size_t t = 0; t < T; ++t) {
      x += 0.015f * std::cos(yaw);
      y += 0.015f * std::sin(yaw);
      tx[i * T + t] = x;
      ty[i * T + t] = y;
      tyaw[i * T + t] = yaw;
    }
  }
  const std::vector<Segment2D> segs = {
    make_segment(1, SIDE_RIGHT, 1.0f, -2.5f, 1.4f, -2.5f, 0.95f, 0.08f, 1.0f, 0.0f),
    make_segment(2, SIDE_RIGHT, 1.6f, -2.45f, 2.1f, -2.55f, 0.80f, 0.15f, 1.0f, 0.0f),
    make_segment(3, SIDE_LEFT,  1.2f, -1.6f, 2.0f, -1.6f, 0.65f, 0.12f, 1.0f, 0.0f),
    make_segment(4, SIDE_RIGHT, 8.0f, -2.5f, 8.5f, -2.5f, 1.0f, 0.05f, 1.0f, 0.0f),
  };
  const FootprintCorners fp;
  const float margin = 0.25f;

  // Brute-force reference
  std::vector<float> ref(segs.size() * B, 0.0f);
  for (size_t i = 0; i < B; ++i) {
    for (size_t t = 0; t < T; t += step) {
      const float x = tx[i * T + t];
      const float y = ty[i * T + t];
      const float yaw = tyaw[i * T + t];
      const float cy = std::cos(yaw);
      const float sy = std::sin(yaw);
      for (size_t s = 0; s < segs.size(); ++s) {
        float peak = ref[s * B + i];
        for (size_t k = 0; k < 4; ++k) {
          const float wx = x + cy * fp.x[k] - sy * fp.y[k];
          const float wy = y + sy * fp.x[k] + cy * fp.y[k];
          peak = std::max(peak, point_segment_crossing_prob(wx, wy, segs[s], margin));
        }
        ref[s * B + i] = peak;
      }
    }
  }

  std::vector<float> opt;
  compute_segment_risks(tx.data(), ty.data(), tyaw.data(), B, T, step, segs, fp, margin, opt);
  ASSERT_EQ(opt.size(), ref.size());
  for (size_t idx = 0; idx < ref.size(); ++idx) {
    // Tolerance covers 1 float32 ULP in y=-2.5 (2.38e-7 m) amplified by p*phi/sigma (~1.1e-6) + AVX2 erf (<2.4e-7).
    EXPECT_NEAR(opt[idx], ref[idx], 5e-6f);
  }
}
