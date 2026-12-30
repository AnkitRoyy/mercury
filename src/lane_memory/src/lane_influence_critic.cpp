#include "lane_memory/lane_influence_critic.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

#include "pluginlib/class_list_macros.hpp"

namespace mppi::critics
{

namespace
{
struct GroupDef
{
  std::vector<size_t> seg_indices;
};

// Distance squared from point (px, py) to segment (x0, y0)-(x1, y1)
float dist2_point_seg(float px, float py, float x0, float y0, float x1, float y1)
{
  const float vx = x1 - x0;
  const float vy = y1 - y0;
  const float wx = px - x0;
  const float wy = py - y0;
  const float len2 = vx * vx + vy * vy;
  if (len2 <= 1e-10f) {
    return wx * wx + wy * wy;
  }
  const float t = std::clamp((wx * vx + wy * vy) / len2, 0.0f, 1.0f);
  const float dx = wx - t * vx;
  const float dy = wy - t * vy;
  return dx * dx + dy * dy;
}

// KL(w^{+g} || q) where w^{+g}_i proportional to q_i * exp(-delta_i / temp),
// using shifted exp(-delta_i / temp) computed once per group.
double compute_kl_added_from_exp(
  const std::vector<double> & q,
  const std::vector<double> & exp_shifted,
  const std::vector<double> & delta,
  double min_delta,
  double temp)
{
  const size_t n = q.size();
  double z = 0.0;
  double w_delta = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double unnorm = q[i] * exp_shifted[i];
    z += unnorm;
    w_delta += unnorm * (delta[i] - min_delta);
  }
  if (z <= 1e-300) {
    return 0.0;
  }
  return std::max(0.0, -std::log(z) - (w_delta / z) / temp);
}
}  // namespace

void LaneInfluenceCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(segments_topic_, "segments_topic", std::string("/lane_memory/segments"));
  getParam(influence_topic_, "influence_topic", std::string("/lane_memory/influence"));
  getParam(min_ess_, "min_ess", 5.0f);
  getParam(block_size_m_, "block_size_m", 1.0f);
  getParam(virtual_obs_cost_, "virtual_obs_cost", 500.0f);
  getParam(virtual_obs_radius_m_, "virtual_obs_radius_m", 0.625f);
  getParam(virtual_obs_lat_offset_m_, "virtual_obs_lat_offset_m", 0.45f);
  getParam(virtual_obs_dists_, "virtual_obs_dists", std::vector<double>{0.6, 1.2});
  getParam(publish_stride_, "publish_stride", 1);

  // Read matching LaneCrossCritic settings so counterfactual C_i(G) matches data.costs
  auto getCrossParam = parameters_handler_->getParamGetter("LaneCrossCritic");
  getCrossParam(lane_cost_weight_, "cost_weight", 50.0f);
  getCrossParam(lane_cost_power_, "cost_power", 1);
  getCrossParam(trajectory_point_step_, "trajectory_point_step", 2);
  getCrossParam(endcap_margin_m_, "endcap_margin_m", 0.25f);

  float fp_front = 0.305f;
  float fp_rear = 0.340f;
  float fp_half_w = 0.330f;
  getCrossParam(fp_front, "footprint_front_m", 0.305f);
  getCrossParam(fp_rear, "footprint_rear_m", 0.340f);
  getCrossParam(fp_half_w, "footprint_half_width_m", 0.330f);
  footprint_.x = {fp_front, fp_front, -fp_rear, -fp_rear};
  footprint_.y = {fp_half_w, -fp_half_w, -fp_half_w, fp_half_w};

  // Read parent MPPI optimizer settings (temperature, gamma, bounds)
  auto getParentParam = parameters_handler_->getParamGetter("");
  getParentParam(temperature_, "temperature", 0.3f);
  getParentParam(gamma_, "gamma", 0.00135f);
  getParentParam(vx_std_, "vx_std", 0.06f);
  getParentParam(wz_std_, "wz_std", 0.15f);
  getParentParam(vx_max_, "vx_max", 0.12f);
  getParentParam(vx_min_, "vx_min", 0.0f);
  getParentParam(wz_max_, "wz_max", 0.25f);

  auto node = parent_.lock();
  if (node) {
    seg_sub_ = node->create_subscription<lane_memory_msgs::msg::LaneSegmentArray>(
      segments_topic_, rclcpp::QoS(5).reliable(),
      std::bind(&LaneInfluenceCritic::segmentsCallback, this, std::placeholders::_1));
    inf_pub_ = node->create_publisher<lane_memory_msgs::msg::LaneInfluence>(
      influence_topic_, rclcpp::QoS(5).reliable());
    inf_pub_->on_activate();
  }

  RCLCPP_INFO(
    logger_, "LaneInfluenceCritic initialized (last/read-only, temp=%.3f, gamma=%.5f)",
    temperature_, gamma_);
}

void LaneInfluenceCritic::segmentsCallback(
  const lane_memory_msgs::msg::LaneSegmentArray::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(seg_mutex_);
  raw_segments_ = msg->segments;
}

void LaneInfluenceCritic::score(CriticData & data)
{
  if (!enabled_) {
    return;
  }
  cycle_count_++;
  if (publish_stride_ > 1 && (cycle_count_ % publish_stride_) != 0) {
    return;
  }

  const auto t_start = std::chrono::steady_clock::now();

  std::vector<lane_memory_msgs::msg::LaneSegment> raw_copy;
  {
    std::lock_guard<std::mutex> lock(seg_mutex_);
    raw_copy = raw_segments_;
  }

  lane_memory_msgs::msg::LaneInfluence out_msg;
  auto node = parent_.lock();
  out_msg.header.stamp = node ? node->get_clock()->now() : rclcpp::Time(0);
  out_msg.header.frame_id = "odom";

  const size_t n_seg = raw_copy.size();
  const size_t batch_size = data.trajectories.x.shape(0);
  const size_t time_steps = data.trajectories.x.shape(1);
  if (n_seg == 0 || batch_size == 0 || time_steps == 0 || data.fail_flag) {
    out_msg.valid = false;
    if (inf_pub_ && inf_pub_->is_activated()) {
      inf_pub_->publish(out_msg);
    }
    return;
  }

  const auto & pose_pos = data.state.pose.pose.position;
  const auto & q = data.state.pose.pose.orientation;
  const float ref_fx = 1.0f - 2.0f * static_cast<float>(q.y * q.y + q.z * q.z);
  const float ref_fy = 2.0f * static_cast<float>(q.x * q.y + q.z * q.w);

  const float rx0 = static_cast<float>(pose_pos.x);
  const float ry0 = static_cast<float>(pose_pos.y);

  // Spatially cull segments well beyond max MPPI horizon reach (P_cross < 1e-6)
  // so accumulated long-history segments never blow up critic latency.
  std::vector<lane_influence_critic::Segment2D> segs;
  std::vector<size_t> active_orig_idx;
  segs.reserve(n_seg);
  active_orig_idx.reserve(n_seg);
  for (size_t idx = 0; idx < n_seg; ++idx) {
    const auto & m = raw_copy[idx];
    const float sx = static_cast<float>(m.start.x);
    const float sy = static_cast<float>(m.start.y);
    const float ex = static_cast<float>(m.end.x);
    const float ey = static_cast<float>(m.end.y);
    const float reach = 2.8f + endcap_margin_m_ + 5.0f * m.sigma_m;
    if (dist2_point_seg(rx0, ry0, sx, sy, ex, ey) > reach * reach) {
      continue;
    }
    segs.push_back(lane_influence_critic::make_segment(
      m.id, m.side, sx, sy, ex, ey,
      m.existence_prob, m.sigma_m, ref_fx, ref_fy));
    active_orig_idx.push_back(idx);
  }
  const size_t n_act = segs.size();

  // 1. Reconstruct exact per-segment lane cost R[s, i] = w_lane * P_cross^p (data.costs untouched!)
  std::vector<float> risks;
  if (n_act > 0) {
    lane_influence_critic::compute_segment_risks(
      data.trajectories.x.data(),
      data.trajectories.y.data(),
      data.trajectories.yaws.data(),
      batch_size, time_steps,
      static_cast<size_t>(std::max(1, trajectory_point_step_)),
      segs, footprint_, endcap_margin_m_, risks);
  }

  const int pwr = std::max(1, lane_cost_power_);
  std::vector<double> c_all(batch_size, 0.0);
  for (size_t s = 0; s < n_act; ++s) {
    for (size_t i = 0; i < batch_size; ++i) {
      float r = risks[s * batch_size + i];
      if (r > 0.0f && pwr > 1) {
        r = std::pow(r, static_cast<float>(pwr));
      }
      const float c = lane_cost_weight_ * r;
      risks[s * batch_size + i] = c;
      if (static_cast<double>(c) > c_all[i]) {
        c_all[i] = static_cast<double>(c);
      }
    }
  }

  // 2. Build base cost S_i = data.costs[i] + gamma_control_cost_est[i] (never mutates data.costs!)
  std::vector<float> s_base(batch_size, 0.0f);
  const float * raw_costs = data.costs.data();
  const float * cvx = data.state.cvx.data();
  const float * cwz = data.state.cwz.data();
  const double inv_vx2 = (vx_std_ > 1e-5f) ? (1.0 / (vx_std_ * vx_std_)) : 0.0;
  const double inv_wz2 = (wz_std_ > 1e-5f) ? (1.0 / (wz_std_ * wz_std_)) : 0.0;

  std::vector<double> mean_vx(time_steps, 0.0);
  std::vector<double> mean_wz(time_steps, 0.0);
  if (gamma_ > 0.0f && data.state.cvx.size() == batch_size * time_steps) {
    for (size_t i = 0; i < batch_size; ++i) {
      const size_t off = i * time_steps;
      for (size_t t = 0; t < time_steps; ++t) {
        mean_vx[t] += cvx[off + t];
        mean_wz[t] += cwz[off + t];
      }
    }
    const double inv_n = 1.0 / static_cast<double>(batch_size);
    for (size_t t = 0; t < time_steps; ++t) {
      mean_vx[t] *= inv_n;
      mean_wz[t] *= inv_n;
    }
  }

  for (size_t i = 0; i < batch_size; ++i) {
    double s_i = static_cast<double>(raw_costs[i]);
    if (gamma_ > 0.0f && data.state.cvx.size() == batch_size * time_steps) {
      double g_term = 0.0;
      const size_t off = i * time_steps;
      for (size_t t = 0; t < time_steps; ++t) {
        g_term += mean_vx[t] * cvx[off + t] * inv_vx2 + mean_wz[t] * cwz[off + t] * inv_wz2;
      }
      s_i += static_cast<double>(gamma_) * g_term;
    }
    s_base[i] = static_cast<float>(s_i);
  }

  std::vector<double> w_now;
  const double temp = std::max(1e-4, static_cast<double>(temperature_));
  const double ess = lane_influence_critic::compute_softmax_weights(
    s_base.data(), batch_size, temp, w_now);

  // Lane-free baseline weights for D+ (adding group g onto obstacle-only costmap)
  std::vector<float> s_nolane(batch_size, 0.0f);
  for (size_t i = 0; i < batch_size; ++i) {
    s_nolane[i] = static_cast<float>(static_cast<double>(s_base[i]) - c_all[i]);
  }
  std::vector<double> w_nolane;
  lane_influence_critic::compute_softmax_weights(s_nolane.data(), batch_size, temp, w_nolane);

  // 3. Place 4-6 path-anchored virtual obstacle discs {O_k} and compute perturbed weights w^(k)
  struct VirtualObs
  {
    float x;
    float y;
  };
  std::vector<VirtualObs> vobs;
  const size_t path_len = data.path.x.size();

  if (path_len >= 2) {
    // Find nearest path index to current robot pose
    size_t nearest_idx = 0;
    float best_d2 = 1e9f;
    for (size_t p_i = 0; p_i < path_len; ++p_i) {
      const float dx = data.path.x[p_i] - rx0;
      const float dy = data.path.y[p_i] - ry0;
      const float d2 = dx * dx + dy * dy;
      if (d2 < best_d2) {
        best_d2 = d2;
        nearest_idx = p_i;
      }
    }
    for (double target_d : virtual_obs_dists_) {
      float acc = 0.0f;
      size_t anchor = nearest_idx;
      while (anchor + 1 < path_len && acc < static_cast<float>(target_d)) {
        acc += std::hypot(
          data.path.x[anchor + 1] - data.path.x[anchor],
          data.path.y[anchor + 1] - data.path.y[anchor]);
        ++anchor;
      }
      const size_t prev_a = (anchor > 0) ? (anchor - 1) : 0;
      const size_t next_a = std::min(path_len - 1, anchor + 1);
      float ptx = data.path.x[next_a] - data.path.x[prev_a];
      float pty = data.path.y[next_a] - data.path.y[prev_a];
      const float pn = std::hypot(ptx, pty);
      if (pn > 1e-4f) {
        ptx /= pn;
        pty /= pn;
      } else {
        ptx = ref_fx;
        pty = ref_fy;
      }
      const float lnx = -pty;
      const float lny = ptx;
      const float px = data.path.x[anchor];
      const float py = data.path.y[anchor];
      vobs.push_back({px + virtual_obs_lat_offset_m_ * lnx, py + virtual_obs_lat_offset_m_ * lny});
      vobs.push_back({px - virtual_obs_lat_offset_m_ * lnx, py - virtual_obs_lat_offset_m_ * lny});
    }
  } else {
    for (double target_d : virtual_obs_dists_) {
      const float px = rx0 + static_cast<float>(target_d) * ref_fx;
      const float py = ry0 + static_cast<float>(target_d) * ref_fy;
      const float lnx = -ref_fy;
      const float lny = ref_fx;
      vobs.push_back({px + virtual_obs_lat_offset_m_ * lnx, py + virtual_obs_lat_offset_m_ * lny});
      vobs.push_back({px - virtual_obs_lat_offset_m_ * lnx, py - virtual_obs_lat_offset_m_ * lny});
    }
  }

  const size_t n_vobs = vobs.size();
  const size_t step = static_cast<size_t>(std::max(1, trajectory_point_step_));
  const float r_hit2 = virtual_obs_radius_m_ * virtual_obs_radius_m_;
  const float * tx_ptr = data.trajectories.x.data();
  const float * ty_ptr = data.trajectories.y.data();

  std::vector<std::vector<double>> w_future_all(n_vobs);
  std::vector<std::vector<double>> w_future_nolane(n_vobs);
  std::vector<float> s_k(batch_size, 0.0f);
  std::vector<float> s_k_nl(batch_size, 0.0f);
  for (size_t k = 0; k < n_vobs; ++k) {
    for (size_t i = 0; i < batch_size; ++i) {
      bool hit = false;
      const size_t off = i * time_steps;
      for (size_t t = 0; t < time_steps; t += step) {
        const float dx = tx_ptr[off + t] - vobs[k].x;
        const float dy = ty_ptr[off + t] - vobs[k].y;
        if (dx * dx + dy * dy <= r_hit2) {
          hit = true;
          break;
        }
      }
      const float obs_pen = hit ? virtual_obs_cost_ : 0.0f;
      s_k[i] = s_base[i] + obs_pen;
      s_k_nl[i] = s_nolane[i] + obs_pen;
    }
    lane_influence_critic::compute_softmax_weights(
      s_k.data(), batch_size, temp, w_future_all[k]);
    lane_influence_critic::compute_softmax_weights(
      s_k_nl.data(), batch_size, temp, w_future_nolane[k]);
  }

  // 4. Build groups: whole LEFT, whole RIGHT, plus 1m longitudinal blocks per side
  std::vector<GroupDef> groups;
  GroupDef left_grp, right_grp;
  std::unordered_map<int, GroupDef> block_groups;
  const float inv_blk = 1.0f / std::max(0.25f, block_size_m_);
  for (size_t s = 0; s < n_act; ++s) {
    if (segs[s].side == lane_influence_critic::SIDE_LEFT) {
      left_grp.seg_indices.push_back(s);
    } else {
      right_grp.seg_indices.push_back(s);
    }
    const float mx = 0.5f * (segs[s].x0 + segs[s].x1) - rx0;
    const float my = 0.5f * (segs[s].y0 + segs[s].y1) - ry0;
    const float along = mx * ref_fx + my * ref_fy;
    const int bin = static_cast<int>(std::floor(along * inv_blk));
    const int key = (static_cast<int>(segs[s].side) << 16) ^ (bin & 0xFFFF);
    block_groups[key].seg_indices.push_back(s);
  }
  if (!left_grp.seg_indices.empty()) {
    groups.push_back(std::move(left_grp));
  }
  if (!right_grp.seg_indices.empty()) {
    groups.push_back(std::move(right_grp));
  }
  for (auto & kv : block_groups) {
    if (kv.second.seg_indices.size() <
      ((segs[kv.second.seg_indices[0]].side == lane_influence_critic::SIDE_LEFT) ?
      left_grp.seg_indices.size() : right_grp.seg_indices.size()))
    {
      groups.push_back(std::move(kv.second));
    }
  }

  // 5. Evaluate D-, D+, and D_future per group and propagate max to member segments
  std::vector<float> seg_d_rem(n_seg, 0.0f);
  std::vector<float> seg_d_add(n_seg, 0.0f);
  std::vector<float> seg_d_fut(n_seg, 0.0f);

  std::vector<uint8_t> in_grp(n_act, 0);
  std::vector<double> delta_rem(batch_size, 0.0);
  std::vector<double> delta_add(batch_size, 0.0);
  std::vector<double> exp_neg_add(batch_size, 1.0);

  for (const auto & grp : groups) {
    std::fill(in_grp.begin(), in_grp.end(), 0);
    for (size_t idx : grp.seg_indices) {
      in_grp[idx] = 1;
    }
    bool any_nonzero = false;
    double min_add = 1e30;
    for (size_t i = 0; i < batch_size; ++i) {
      double c_without = 0.0;
      double c_only_g = 0.0;
      for (size_t s = 0; s < n_act; ++s) {
        const double c = static_cast<double>(risks[s * batch_size + i]);
        if (in_grp[s]) {
          if (c > c_only_g) {
            c_only_g = c;
          }
        } else {
          if (c > c_without) {
            c_without = c;
          }
        }
      }
      delta_rem[i] = c_all[i] - c_without;
      delta_add[i] = c_only_g;
      if (c_only_g < min_add) {
        min_add = c_only_g;
      }
      if (c_only_g > 1e-6) {
        any_nonzero = true;
      }
    }
    if (!any_nonzero) {
      continue;
    }

    const double inv_temp = 1.0 / temp;
    for (size_t i = 0; i < batch_size; ++i) {
      exp_neg_add[i] = std::exp(-(delta_add[i] - min_add) * inv_temp);
    }

    const double d_rem = lane_influence_critic::compute_kl_divergence(w_now, delta_rem, temp);
    const double d_add = compute_kl_added_from_exp(
      w_nolane, exp_neg_add, delta_add, min_add, temp);

    double d_fut = 0.0;
    for (size_t k = 0; k < n_vobs; ++k) {
      const double dk_rem = lane_influence_critic::compute_kl_divergence(
        w_future_all[k], delta_rem, temp);
      const double dk_add = compute_kl_added_from_exp(
        w_future_nolane[k], exp_neg_add, delta_add, min_add, temp);
      d_fut = std::max(d_fut, std::max(dk_rem, dk_add));
    }

    for (size_t s_act : grp.seg_indices) {
      const size_t idx = active_orig_idx[s_act];
      seg_d_rem[idx] = std::max(seg_d_rem[idx], static_cast<float>(d_rem));
      seg_d_add[idx] = std::max(seg_d_add[idx], static_cast<float>(d_add));
      seg_d_fut[idx] = std::max(seg_d_fut[idx], static_cast<float>(d_fut));
    }
  }

  double max_d_now = 0.0;
  out_msg.segment_ids.reserve(n_seg);
  out_msg.influence_removed.reserve(n_seg);
  out_msg.influence_added.reserve(n_seg);
  out_msg.influence_future.reserve(n_seg);
  for (size_t s = 0; s < n_seg; ++s) {
    out_msg.segment_ids.push_back(raw_copy[s].id);
    out_msg.influence_removed.push_back(seg_d_rem[s]);
    out_msg.influence_added.push_back(seg_d_add[s]);
    out_msg.influence_future.push_back(seg_d_fut[s]);
    max_d_now = std::max(max_d_now, static_cast<double>(std::max(seg_d_rem[s], seg_d_add[s])));
  }

  const auto t_end = std::chrono::steady_clock::now();
  const float ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

  out_msg.kl_bound_vx = static_cast<float>(
    lane_influence_critic::pinsker_control_bound(max_d_now, std::max(0.0f, vx_max_ - vx_min_)));
  out_msg.kl_bound_wz = static_cast<float>(
    lane_influence_critic::pinsker_control_bound(max_d_now, 2.0f * std::max(0.0f, wz_max_)));
  out_msg.effective_samples = static_cast<float>(ess);
  out_msg.compute_ms = ms;
  out_msg.valid = (ess >= static_cast<double>(min_ess_));

  if (inf_pub_ && inf_pub_->is_activated()) {
    inf_pub_->publish(out_msg);
  }
}

}  // namespace mppi::critics

PLUGINLIB_EXPORT_CLASS(mppi::critics::LaneInfluenceCritic, mppi::critics::CriticFunction)
