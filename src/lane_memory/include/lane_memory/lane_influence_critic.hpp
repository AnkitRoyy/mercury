#ifndef LANE_INFLUENCE_CRITIC__LANE_INFLUENCE_CRITIC_HPP_
#define LANE_INFLUENCE_CRITIC__LANE_INFLUENCE_CRITIC_HPP_

#include <mutex>
#include <string>
#include <vector>

#include "lane_memory_msgs/msg/lane_influence.hpp"
#include "lane_memory_msgs/msg/lane_segment_array.hpp"
#include "nav2_mppi_controller/critic_function.hpp"
#include "lane_memory/segment_risk.hpp"

namespace mppi::critics
{

/**
 * @class mppi::critics::LaneInfluenceCritic
 * @brief Read-only critic running last in MPPI to compute counterfactual KL D_now and D_future.
 *
 * Never modifies data.costs.
 */
class LaneInfluenceCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

protected:
  void segmentsCallback(const lane_memory_msgs::msg::LaneSegmentArray::SharedPtr msg);

  rclcpp::Subscription<lane_memory_msgs::msg::LaneSegmentArray>::SharedPtr seg_sub_;
  rclcpp_lifecycle::LifecyclePublisher<lane_memory_msgs::msg::LaneInfluence>::SharedPtr inf_pub_;
  std::mutex seg_mutex_;
  std::vector<lane_memory_msgs::msg::LaneSegment> raw_segments_;

  // Mirrors LaneCrossCritic & MPPI parameters for exact counterfactual S_i - C_i(G) + C_i(G \ g)
  float lane_cost_weight_{50.0f};
  int lane_cost_power_{1};
  int trajectory_point_step_{2};
  float endcap_margin_m_{0.25f};
  lane_influence_critic::FootprintCorners footprint_;

  float temperature_{0.3f};
  float gamma_{0.00135f};
  float vx_std_{0.06f};
  float wz_std_{0.15f};
  float vx_max_{0.12f};
  float vx_min_{0.0f};
  float wz_max_{0.25f};

  float min_ess_{5.0f};
  float block_size_m_{1.0f};
  float virtual_obs_cost_{500.0f};
  float virtual_obs_radius_m_{0.625f};
  float virtual_obs_lat_offset_m_{0.45f};
  std::vector<double> virtual_obs_dists_{0.6, 1.2};
  int publish_stride_{1};
  int cycle_count_{0};
  std::string segments_topic_{"/lane_memory/segments"};
  std::string influence_topic_{"/lane_memory/influence"};
};

}  // namespace mppi::critics

#endif  // LANE_INFLUENCE_CRITIC__LANE_INFLUENCE_CRITIC_HPP_
