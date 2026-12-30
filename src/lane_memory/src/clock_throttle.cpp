#include <cstdint>
#include "rclcpp/rclcpp.hpp"
#include "rosgraph_msgs/msg/clock.hpp"

class ClockThrottle : public rclcpp::Node
{
public:
  ClockThrottle() : Node("clock_throttle")
  {
    const double hz = this->declare_parameter<double>("rate_hz", 100.0);
    min_dt_ns_ = static_cast<int64_t>(1e9 / std::max(10.0, hz));
    pub_ = this->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(10).reliable());
    sub_ = this->create_subscription<rosgraph_msgs::msg::Clock>(
      "/clock_raw", rclcpp::SensorDataQoS(),
      [this](const rosgraph_msgs::msg::Clock::SharedPtr msg) {
        const int64_t ns =
          static_cast<int64_t>(msg->clock.sec) * 1000000000LL +
          static_cast<int64_t>(msg->clock.nanosec);
        if (last_ns_ < 0 || ns < last_ns_ || (ns - last_ns_) >= min_dt_ns_) {
          last_ns_ = ns;
          pub_->publish(*msg);
        }
      });
  }

private:
  int64_t min_dt_ns_{10000000};
  int64_t last_ns_{-1};
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr pub_;
  rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ClockThrottle>());
  rclcpp::shutdown();
  return 0;
}
