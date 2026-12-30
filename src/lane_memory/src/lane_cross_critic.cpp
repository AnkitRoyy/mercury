#include "lane_memory/lane_cross_critic.hpp"

#include <algorithm>
#include <cmath>

#include "pluginlib/class_list_macros.hpp"

namespace mppi::critics
{

void LaneCrossCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(cost_weight_, "cost_weight", 50.0f);
  getParam(cost_power_, "cost_power", 1);
  getParam(trajectory_point_step_, "trajectory_point_step", 2);
  getParam(endcap_margin_m_, "endcap_margin_m", 0.25f);
  getParam(segments_topic_, "segments_topic", std::string("/lane_memory/segments"));

  float fp_front = 0.345f;
  float fp_rear = 0.380f;
  float fp_half_w = 0.370f;
  getParam(fp_front, "footprint_front_m", 0.345f);
  getParam(fp_rear, "footprint_rear_m", 0.380f);
  getParam(fp_half_w, "footprint_half_width_m", 0.370f);
  footprint_.x = {fp_front, fp_front, -fp_rear, -fp_rear};
  footprint_.y = {fp_half_w, -fp_half_w, -fp_half_w, fp_half_w};

  auto node = parent_.lock();
  if (node) {
    seg_sub_ = node->create_subscription<lane_memory_msgs::msg::LaneSegmentArray>(
      segments_topic_, rclcpp::QoS(5).reliable(),
      std::bind(&LaneCrossCritic::segmentsCallback, this, std::placeholders::_1));
  }

  RCLCPP_INFO(
    logger_, "LaneCrossCritic initialized (weight=%.2f, power=%d, step=%d)",
    cost_weight_, cost_power_, trajectory_point_step_);
}

void LaneCrossCritic::segmentsCallback(
  const lane_memory_msgs::msg::LaneSegmentArray::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(seg_mutex_);
  raw_segments_ = msg->segments;
}

void LaneCrossCritic::score(CriticData & data)
{
  if (!enabled_) {
    return;
  }

  std::vector<lane_memory_msgs::msg::LaneSegment> raw_copy;
  {
    std::lock_guard<std::mutex> lock(seg_mutex_);
    if (raw_segments_.empty()) {
      return;
    }
    raw_copy = raw_segments_;
  }

  const auto & q = data.state.pose.pose.orientation;
  const float ref_fx = 1.0f - 2.0f * static_cast<float>(q.y * q.y + q.z * q.z);
  const float ref_fy = 2.0f * static_cast<float>(q.x * q.y + q.z * q.w);

  std::vector<lane_influence_critic::Segment2D> segs;
  segs.reserve(raw_copy.size());
  for (const auto & m : raw_copy) {
    segs.push_back(lane_influence_critic::make_segment(
      m.id, m.side,
      static_cast<float>(m.start.x), static_cast<float>(m.start.y),
      static_cast<float>(m.end.x), static_cast<float>(m.end.y),
      m.existence_prob, m.sigma_m, ref_fx, ref_fy));
  }

  const size_t batch_size = data.trajectories.x.shape(0);
  const size_t time_steps = data.trajectories.x.shape(1);
  if (batch_size == 0 || time_steps == 0 || data.costs.size() != batch_size) {
    return;
  }

  std::vector<float> risks;
  lane_influence_critic::compute_segment_risks(
    data.trajectories.x.data(),
    data.trajectories.y.data(),
    data.trajectories.yaws.data(),
    batch_size, time_steps,
    static_cast<size_t>(std::max(1, trajectory_point_step_)),
    segs, footprint_, endcap_margin_m_, risks);

  const size_t n_seg = segs.size();
  const int pwr = std::max(1, cost_power_);
  for (size_t i = 0; i < batch_size; ++i) {
    float max_r = 0.0f;
    for (size_t s = 0; s < n_seg; ++s) {
      const float r = risks[s * batch_size + i];
      if (r > max_r) {
        max_r = r;
      }
    }
    if (max_r > 0.0f) {
      const float val = (pwr == 1) ? max_r : std::pow(max_r, static_cast<float>(pwr));
      data.costs[i] += cost_weight_ * val;
    }
  }
}

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::LaneCrossCritic, mppi::critics::CriticFunction)
