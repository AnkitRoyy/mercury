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
