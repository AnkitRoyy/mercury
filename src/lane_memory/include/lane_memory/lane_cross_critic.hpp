#ifndef LANE_INFLUENCE_CRITIC__LANE_CROSS_CRITIC_HPP_
#define LANE_INFLUENCE_CRITIC__LANE_CROSS_CRITIC_HPP_

#include <mutex>
#include <vector>

#include "lane_memory_msgs/msg/lane_segment_array.hpp"
#include "nav2_mppi_controller/critic_function.hpp"
#include "lane_memory/segment_risk.hpp"

namespace mppi::critics
{

/**
 * @class mppi::critics::LaneCrossCritic
 * @brief Adds P_cross = p * Phi((e - mu) / sigma) lane boundary risk cost to MPPI rollouts.
 */
class LaneCrossCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

protected:
  void segmentsCallback(const lane_memory_msgs::msg::LaneSegmentArray::SharedPtr msg);

  rclcpp::Subscription<lane_memory_msgs::msg::LaneSegmentArray>::SharedPtr seg_sub_;
  std::mutex seg_mutex_;
  std::vector<lane_memory_msgs::msg::LaneSegment> raw_segments_;

  float cost_weight_{50.0f};
  int cost_power_{1};
  int trajectory_point_step_{2};
  float endcap_margin_m_{0.25f};
  lane_influence_critic::FootprintCorners footprint_;
  std::string segments_topic_{"/lane_memory/segments"};
};

}  // namespace mppi::critics

#endif  // LANE_INFLUENCE_CRITIC__LANE_CROSS_CRITIC_HPP_
