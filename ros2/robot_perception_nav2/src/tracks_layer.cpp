#include "robot_perception_nav2/tracks_layer.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Transform.h"
#include "tf2_ros/buffer.h"

namespace robot_perception_nav2
{

using derived_object_msgs::msg::ObjectWithCovariance;

void TracksLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("the node of the costmap is gone");
  }
  auto parameter = [&](const std::string & name, auto value) {
      declareParameter(name, rclcpp::ParameterValue(value));
      node->get_parameter(name_ + "." + name, value);
      return value;
    };
  enabled_ = parameter("enabled", true);
  const auto topic = parameter("topic", std::string("/tracks"));
  radius_ = parameter("radius", 0.35);
  vehicle_radius_ = parameter("vehicle_radius", 1.0);
  prediction_time_ = parameter("prediction_time", 1.5);
  prediction_cost_ = std::clamp(parameter("prediction_cost", 200), 0, 252);
  min_speed_ = parameter("min_speed", 0.2);
  min_speed_deviations_ = parameter("min_speed_deviations", 1.0);
  max_uncertainty_ = parameter("max_uncertainty", 0.5);
  max_age_ = parameter("max_age", 0.5);
  require_tracks_ = parameter("require_tracks", true);
  block_behaviors_ = parameter("block_behaviors", true);
  current_ = !require_tracks_;

  rclcpp::SubscriptionOptions options;
  options.callback_group = callback_group_;
  // Every array has all tracks, so only the newest counts; 2 because of
  // Humble, see "Using the tracks in your program" in robot_perception_ros.
  subscription_ = node->create_subscription<Tracks>(
    topic, rclcpp::QoS(2), [this](Tracks::ConstSharedPtr message) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (tracks_) {
        watch(*tracks_);
      }
      tracks_ = message;
    }, options);
}

void TracksLayer::watch(const Tracks & last)
{
  const auto now = clock_->now();
  const double age = (now - rclcpp::Time(last.header.stamp, clock_->get_clock_type())).seconds();
  // After a longer time they did not come slowly but not at all.
  if (age > max_age_ && age < 3.0) {
    late_.emplace_back(now, age);
  }
  while (!late_.empty() && (now - late_.front().first).seconds() > 30.0) {
    late_.pop_front();
  }
  if (late_.size() >= 3) {
    double oldest = 0.0;
    for (const auto & late : late_) {
      oldest = std::max(oldest, late.second);
    }
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 30000,
      "%s: the tracks keep coming, but get up to %.2f s old before the next ones: max_age %.2f is too short for this detector or "
      "computer, and the robot hesitates. The tracker says in /diagnostics what it has to be (max_age_needed_s)",
      name_.c_str(), oldest, max_age_);
  }
}

bool TracksLayer::circles(std::vector<Circle> & out)
{
  Tracks::ConstSharedPtr tracks;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    tracks = tracks_;
  }
  if (!tracks) {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "%s: no tracks yet", name_.c_str());
    return false;
  }
  const double age = (clock_->now() - rclcpp::Time(tracks->header.stamp, clock_->get_clock_type())).seconds();
  if (std::abs(age) > max_age_) {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "%s: the newest tracks are %.2f s old, max_age is %.2f", name_.c_str(), age,
      max_age_);
    return false;
  }
  tf2::Transform transform;
  try {
    const auto t = tf_->lookupTransform(
      layered_costmap_->getGlobalFrameID(), tracks->header.frame_id, tf2::TimePointZero).transform;
    transform = tf2::Transform(
      tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
      tf2::Vector3(t.translation.x, t.translation.y, t.translation.z));
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "%s: %s", name_.c_str(), error.what());
    return false;
  }

  for (const auto & object : tracks->objects) {
    const auto & p = object.pose.pose.position;
    const auto & v = object.twist.twist.linear;
    if (!std::isfinite(p.x + p.y + v.x + v.y)) {
      continue;
    }
    const tf2::Vector3 position = transform * tf2::Vector3(p.x, p.y, p.z);
    const tf2::Vector3 velocity = transform.getBasis() * tf2::Vector3(v.x, v.y, 0.0);
    const bool vehicle = object.object_classified && (
      object.classification == ObjectWithCovariance::CLASSIFICATION_CAR ||
      object.classification == ObjectWithCovariance::CLASSIFICATION_TRUCK ||
      object.classification == ObjectWithCovariance::CLASSIFICATION_OTHER_VEHICLE);
    const double radius = vehicle ? vehicle_radius_ : radius_;
    // Variances along the worse axis.
    const double position_variance = std::max(object.pose.covariance[0], object.pose.covariance[7]);
    const double velocity_variance = std::max(object.twist.covariance[0], object.twist.covariance[7]);
    auto add = [&](double ahead, unsigned char cost) {
        const double t = std::max(age, 0.0) + ahead;
        const double deviation = std::sqrt(std::max(position_variance + t * t * velocity_variance, 0.0));
        out.push_back(
          {position.x() + t * velocity.x(), position.y() + t * velocity.y(),
            radius + std::min(deviation, max_uncertainty_), cost});
      };
    add(0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
    const double speed = std::hypot(v.x, v.y);
    // The standard deviation of the speed. Somebody who stands seems to move, too, but slower than this most of the time.
    const auto & c = object.twist.covariance;
    const double speed_deviation = speed > 0.0 ?
      std::sqrt(std::max(v.x * v.x * c[0] + v.x * v.y * (c[1] + c[6]) + v.y * v.y * c[7], 0.0)) / speed : 0.0;
    if (speed < min_speed_ || speed < min_speed_deviations_ * speed_deviation || prediction_time_ <= 0.0 || prediction_cost_ == 0) {
      continue;
    }
    // Circles that overlap by at least half a radius.
    const int steps = std::clamp(static_cast<int>(std::ceil(speed * prediction_time_ / (0.5 * radius))), 1, 100);
    for (int step = 1; step <= steps; ++step) {
      const double part = static_cast<double>(step) / steps;
      add(part * prediction_time_, static_cast<unsigned char>(prediction_cost_ * (1.0 - 0.75 * part)));
    }
  }
  return true;
}

void TracksLayer::updateBounds(
  double robot_x, double robot_y, double, double * min_x, double * min_y, double * max_x, double * max_y)
{
  if (!enabled_) {
    return;
  }
  auto touch = [&] {
      for (const auto & c : circles_) {
        *min_x = std::min(*min_x, c.x - c.radius);
        *min_y = std::min(*min_y, c.y - c.radius);
        *max_x = std::max(*max_x, c.x + c.radius);
        *max_y = std::max(*max_y, c.y + c.radius);
      }
    };
  touch();  // Where they were: the costmap draws that anew, without them.
  circles_.clear();
  current_ = circles(circles_) || !require_tracks_;
  if (!current_ && block_behaviors_) {
    // The behaviors that turn or back up do not ask whether the costmap is current, only whether the footprint is free.
    const double around = std::max(layered_costmap_->getCircumscribedRadius(), 0.1);
    circles_.push_back(
      {robot_x, robot_y, around + 2.0 * layered_costmap_->getCostmap()->getResolution(), nav2_costmap_2d::LETHAL_OBSTACLE});
  }
  touch();
}

void TracksLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master, int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_) {
    return;
  }
  for (const auto & c : circles_) {
    int low_i, low_j, high_i, high_j;
    master.worldToMapNoBounds(c.x - c.radius, c.y - c.radius, low_i, low_j);
    master.worldToMapNoBounds(c.x + c.radius, c.y + c.radius, high_i, high_j);
    for (int j = std::max(low_j, min_j); j <= std::min(high_j, max_j - 1); ++j) {
      for (int i = std::max(low_i, min_i); i <= std::min(high_i, max_i - 1); ++i) {
        double x, y;
        master.mapToWorld(i, j, x, y);
        if (std::hypot(x - c.x, y - c.y) > c.radius) {
          continue;
        }
        const unsigned char old = master.getCost(i, j);
        if (old == nav2_costmap_2d::NO_INFORMATION || old < c.cost) {
          master.setCost(i, j, c.cost);
        }
      }
    }
  }
}

}  // namespace robot_perception_nav2

PLUGINLIB_EXPORT_CLASS(robot_perception_nav2::TracksLayer, nav2_costmap_2d::Layer)
