// A program that uses the tracks: a template to copy, and a check of how old
// the tracks are when a program gets to them.
//
//     ros2 run robot_perception_examples track_receiver --ros-args -p work_ms:=80
//
// It takes only the newest tracks (queue 2), moves them on to the present with
// their velocities, notices when none arrive, and says once per second where
// the time went. Put your work into `use`; until then work_ms shows what a
// program that takes so long gets. The same in Python:
// robot_perception_ros/examples/track_receiver.py

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "derived_object_msgs/msg/object_with_covariance_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "rclcpp/rclcpp.hpp"

using derived_object_msgs::msg::ObjectWithCovarianceArray;
using diagnostic_msgs::msg::DiagnosticArray;
using Steady = std::chrono::steady_clock;

// Where someone is now, in the tracking frame (m, m/s).
struct Person
{
  uint32_t id;
  double x, y, vx, vy;
};

class TrackReceiver : public rclcpp::Node
{
public:
  TrackReceiver()
  : Node("track_receiver"), last_array_(Steady::now())
  {
    // Arrays that wait while `use` runs; when it is full the oldest goes. Not 1:
    // on Humble one start in five then got only 40 % of the arrays, up to 0.45 s late.
    const auto queue = std::max<int64_t>(declare_parameter("queue", 2), 1);
    // Older tracks are not used, and no tracks for so long are an error (s).
    max_age_ = declare_parameter("max_age", 0.5);
    work_ms_ = declare_parameter("work_ms", 0);
    tracks_ = create_subscription<ObjectWithCovarianceArray>(
      "tracks", rclcpp::QoS(rclcpp::KeepLast(queue)),
      [this](ObjectWithCovarianceArray::ConstSharedPtr tracks, const rclcpp::MessageInfo & info) {
        on_tracks(*tracks, info);
      });
    diagnostics_ = create_subscription<DiagnosticArray>(
      "/diagnostics", 10, [this](DiagnosticArray::ConstSharedPtr message) {on_diagnostics(*message);});
    timer_ = create_wall_timer(std::chrono::seconds(1), [this] {report();});
  }

private:
  // Your work, with everyone's position now. Empty when the tracker sees nobody.
  void use(const std::vector<Person> & people)
  {
    if (!people.empty()) {
      const auto & p = people.front();
      RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000, "%zu people now, number %u at (%.2f, %.2f)", people.size(), p.id, p.x, p.y);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(work_ms_));
  }

  void on_tracks(const ObjectWithCovarianceArray & tracks, const rclcpp::MessageInfo & info)
  {
    last_array_ = Steady::now();
    // The stamp is that of the detections: when the sensor saw the people.
    const double age = (now() - rclcpp::Time(tracks.header.stamp, get_clock()->get_clock_type())).seconds();
    // 0 if the middleware does not tell when the array arrived.
    const int64_t arrived = info.get_rmw_message_info().received_timestamp;
    std::optional<double> wait;
    if (arrived > 0) {
      const std::chrono::nanoseconds time = std::chrono::system_clock::now().time_since_epoch();
      wait = std::max(static_cast<double>(time.count() - arrived) * 1e-9, 0.0);
    }
    ++arrays_;
    if (!worst_ || age > worst_->age) {
      worst_ = {age, wait};
    }
    if (age > max_age_) {
      return;
    }
    std::vector<Person> present;
    present.reserve(tracks.objects.size());
    for (const auto & track : tracks.objects) {
      const auto & position = track.pose.pose.position;
      const auto & velocity = track.twist.twist.linear;
      present.push_back(
        {track.id, position.x + age * velocity.x, position.y + age * velocity.y, velocity.x, velocity.y});
    }
    use(present);
  }

  void on_diagnostics(const DiagnosticArray & message)
  {
    for (const auto & status : message.status) {
      for (const auto & value : status.values) {
        if (value.key == "track_age_ms") {
          published_age_ = std::strtod(value.value.c_str(), nullptr) * 1e-3;
        }
      }
    }
  }

  void report()
  {
    const double silent = std::chrono::duration<double>(Steady::now() - last_array_).count();
    if (silent > max_age_) {
      RCLCPP_ERROR(get_logger(), "no tracks for %.1f s; see /diagnostics", silent);
    }
    if (!worst_) {
      return;
    }
    char text[200];
    std::snprintf(text, sizeof(text), "%d arrays, tracks up to %.3f s old: ", arrays_, worst_->age);
    std::string line = text;
    if (worst_->wait) {
      std::snprintf(text, sizeof(text), "%.3f s waiting for this program", *worst_->wait);
      line += text;
    } else {
      line += "wait in this program unknown";
    }
    if (published_age_) {
      std::snprintf(text, sizeof(text), ", up to %.3f s old when published", *published_age_);
      line += text;
    }
    if (worst_->age > max_age_) {
      RCLCPP_WARN(get_logger(), "%s; not used", line.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "%s", line.c_str());
    }
    worst_.reset();
    arrays_ = 0;
  }

  struct Worst
  {
    double age;
    std::optional<double> wait;
  };

  double max_age_;
  int64_t work_ms_;
  int arrays_ = 0;  // since the last report, as `worst_`
  std::optional<Worst> worst_;
  std::optional<double> published_age_;
  Steady::time_point last_array_;
  rclcpp::Subscription<ObjectWithCovarianceArray>::SharedPtr tracks_;
  rclcpp::Subscription<DiagnosticArray>::SharedPtr diagnostics_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TrackReceiver>());
  rclcpp::shutdown();
  return 0;
}
