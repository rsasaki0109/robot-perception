#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/footprint.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_perception_nav2/tracks_layer.hpp"
#include "rcutils/logging.h"
#include "tf2_ros/buffer.h"

using robot_perception_nav2::TracksLayer;
using Tracks = TracksLayer::Tracks;

/// The layer as a costmap uses it, 10 x 10 m with cells of 0.1 m from (0, 0).
class Costmap : public ::testing::Test
{
protected:
  Costmap()
  : map_("map", false, false)
  {
  }

  void start(const std::vector<rclcpp::Parameter> & parameters = {})
  {
    // Loaded by name, as Nav2 does.
    layer_ = loader_.createSharedInstance("robot_perception_nav2::TracksLayer");
    node_ = std::make_shared<nav2_util::LifecycleNode>(
      "costmap", "", rclcpp::NodeOptions().parameter_overrides(parameters));
    buffer_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
    auto group = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    layer_->initialize(&map_, "tracks_layer", buffer_.get(), node_, group);
    map_.addPlugin(layer_);
    map_.resizeMap(100, 100, 0.1, 0.0, 0.0);
    publisher_ = node_->create_publisher<Tracks>("/tracks", 10);
    publisher_->on_activate();
    executor_.add_node(node_->get_node_base_interface());
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (publisher_->get_subscription_count() == 0 && std::chrono::steady_clock::now() < end) {
      executor_.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  /// One person at (x, y) with a velocity, `age` seconds ago.
  void see(double x, double y, double vx = 0.0, double age = 0.0, const std::string & frame = "map", double variance = 0.0,
    double speed_variance = 0.0)
  {
    Tracks tracks;
    tracks.header.frame_id = frame;
    tracks.header.stamp = node_->now() - rclcpp::Duration::from_seconds(age);
    tracks.objects.resize(1);
    auto & object = tracks.objects[0];
    object.classification = object.CLASSIFICATION_PEDESTRIAN;
    object.object_classified = true;
    object.pose.pose.position.x = x;
    object.pose.pose.position.y = y;
    object.pose.covariance[0] = object.pose.covariance[7] = variance;
    object.twist.twist.linear.x = vx;
    object.twist.covariance[0] = speed_variance;
    object.twist.covariance[7] = 4.0 * speed_variance;  // across
    send(tracks);
  }

  void send(const Tracks & tracks)
  {
    publisher_->publish(tracks);
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (std::chrono::steady_clock::now() < end) {
      executor_.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    map_.updateMap(5.0, 5.0, 0.0);
  }

  int cost(double x, double y)
  {
    unsigned int i, j;
    EXPECT_TRUE(map_.getCostmap()->worldToMap(x, y, i, j));
    return map_.getCostmap()->getCost(i, j);
  }

  pluginlib::ClassLoader<nav2_costmap_2d::Layer> loader_{"nav2_costmap_2d", "nav2_costmap_2d::Layer"};
  nav2_costmap_2d::LayeredCostmap map_;
  std::shared_ptr<nav2_util::LifecycleNode> node_;
  std::unique_ptr<tf2_ros::Buffer> buffer_;
  std::shared_ptr<nav2_costmap_2d::Layer> layer_;
  rclcpp_lifecycle::LifecyclePublisher<Tracks>::SharedPtr publisher_;
  rclcpp::executors::SingleThreadedExecutor executor_;
};

constexpr int kLethal = nav2_costmap_2d::LETHAL_OBSTACLE;

int too_short = 0;  // warnings that max_age is

TEST_F(Costmap, SaysThatMaxAgeIsTooShortForASlowDetectorOnly)
{
  start({rclcpp::Parameter("tracks_layer.max_age", 0.3)});
  const auto before = rcutils_logging_get_output_handler();
  rcutils_logging_set_output_handler(
    [](const rcutils_log_location_t *, int, const char *, rcutils_time_point_value_t, const char * format, va_list *) {
      too_short += std::string(format).find("is too short") != std::string::npos;
    });
  for (int k = 0; k < 5; ++k) {
    see(3.05, 5.05);  // new ones every 0.1 s
  }
  see(3.05, 5.05, 0.0, 5.0);  // nothing for 5 s, once
  see(3.05, 5.05);
  EXPECT_EQ(too_short, 0);
  for (int k = 0; k < 5; ++k) {
    see(3.05, 5.05, 0.0, 0.25);
  }
  EXPECT_EQ(too_short, 1);
  rcutils_logging_set_output_handler(before);
}

TEST_F(Costmap, APersonIsLethalAndGoneWhereItWas)
{
  start();
  see(3.05, 5.05);
  EXPECT_TRUE(map_.isCurrent());
  EXPECT_EQ(cost(3.05, 5.05), kLethal);
  EXPECT_EQ(cost(3.35, 5.05), kLethal);
  EXPECT_EQ(cost(3.55, 5.05), 0);
  see(7.05, 5.05);
  EXPECT_EQ(cost(3.05, 5.05), 0);
  EXPECT_EQ(cost(7.05, 5.05), kLethal);
}

TEST_F(Costmap, TheWayAheadOfAWalkingPersonCostsLessWithTime)
{
  start();
  see(3.05, 5.05, 2.0);
  // 0.1 s have passed since the detection.
  EXPECT_EQ(cost(3.25, 5.05), kLethal);
  const int soon = cost(4.25, 5.05), later = cost(5.75, 5.05);
  EXPECT_LT(soon, nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  EXPECT_GT(soon, later);
  EXPECT_GT(later, 0);
  EXPECT_EQ(cost(6.95, 5.05), 0);
  EXPECT_EQ(cost(2.05, 5.05), 0);
}

TEST_F(Costmap, ASpeedWithinItsUncertaintyDrawsNoWayAhead)
{
  start();
  see(3.05, 5.05, 0.8, 0.0, "map", 0.0, 0.49);
  EXPECT_GT(cost(3.95, 5.05), 0);
  see(3.05, 5.05, 0.6, 0.0, "map", 0.0, 0.49);
  EXPECT_EQ(cost(3.05, 5.05), kLethal);
  EXPECT_EQ(cost(3.95, 5.05), 0);
}

TEST_F(Costmap, AnUncertainTrackTakesMoreRoom)
{
  start();
  see(3.05, 5.05, 0.0, 0.0, "map", 0.09);
  EXPECT_EQ(cost(3.65, 5.05), kLethal);
  // At most `max_uncertainty` more.
  see(3.05, 5.05, 0.0, 0.0, "map", 100.0);
  EXPECT_EQ(cost(3.85, 5.05), kLethal);
  EXPECT_EQ(cost(4.05, 5.05), 0);
}

TEST_F(Costmap, WithoutRecentTracksTheCostmapIsNotCurrent)
{
  start();
  map_.updateMap(5.0, 5.0, 0.0);
  EXPECT_FALSE(map_.isCurrent());
  // Nobody there is known, too.
  Tracks nobody;
  nobody.header.frame_id = "map";
  nobody.header.stamp = node_->now();
  send(nobody);
  EXPECT_TRUE(map_.isCurrent());
  see(3.05, 5.05);
  EXPECT_TRUE(map_.isCurrent());
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  map_.updateMap(5.0, 5.0, 0.0);
  EXPECT_FALSE(map_.isCurrent());
  EXPECT_EQ(cost(3.05, 5.05), 0);
  // Tracks that arrive too late do not help.
  see(3.05, 5.05, 0.0, 2.0);
  EXPECT_FALSE(map_.isCurrent());
}

TEST_F(Costmap, WithoutRecentTracksTheRobotIsBlocked)
{
  start();
  map_.setFootprint(nav2_costmap_2d::makeFootprintFromRadius(0.5));
  see(3.05, 5.05);
  EXPECT_EQ(cost(5.05, 5.05), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  map_.updateMap(5.0, 5.0, 0.0);
  // The whole footprint, wherever it turns.
  for (int k = 0; k < 24; ++k) {
    EXPECT_EQ(cost(5.0 + 0.5 * std::cos(k * M_PI / 12), 5.0 + 0.5 * std::sin(k * M_PI / 12)), kLethal);
  }
  EXPECT_EQ(cost(6.05, 5.05), 0);
  // The robot is somewhere else now.
  map_.updateMap(8.0, 5.0, 0.0);
  EXPECT_EQ(cost(5.05, 5.05), 0);
  EXPECT_EQ(cost(8.05, 5.05), kLethal);
  see(3.05, 5.05);
  EXPECT_EQ(cost(5.05, 5.05), 0);
  EXPECT_EQ(cost(8.05, 5.05), 0);
}

TEST_F(Costmap, TheRobotNeedNotBeBlocked)
{
  start({rclcpp::Parameter("tracks_layer.block_behaviors", false)});
  map_.updateMap(5.0, 5.0, 0.0);
  EXPECT_FALSE(map_.isCurrent());
  EXPECT_EQ(cost(5.05, 5.05), 0);
}

TEST_F(Costmap, TracksCanBeOptional)
{
  start({rclcpp::Parameter("tracks_layer.require_tracks", false)});
  map_.updateMap(5.0, 5.0, 0.0);
  EXPECT_TRUE(map_.isCurrent());
  EXPECT_EQ(cost(5.05, 5.05), 0);
}

TEST_F(Costmap, TracksAreTransformedIntoTheFrameOfTheCostmap)
{
  start();
  see(1.05, 2.05, 0.0, 0.0, "odom");
  EXPECT_FALSE(map_.isCurrent());  // No transform yet.
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = node_->now();
  transform.header.frame_id = "map";
  transform.child_frame_id = "odom";
  // Turned left by 90 degrees.
  transform.transform.translation.x = 6.0;
  transform.transform.translation.y = 1.0;
  transform.transform.rotation.z = transform.transform.rotation.w = std::sqrt(0.5);
  buffer_->setTransform(transform, "test", true);
  see(1.05, 2.05, 2.0, 0.0, "odom");
  EXPECT_TRUE(map_.isCurrent());
  EXPECT_EQ(cost(3.95, 2.25), kLethal);
  EXPECT_GT(cost(3.95, 4.0), 0);
  EXPECT_EQ(cost(3.95, 1.05), 0);
}

TEST_F(Costmap, PeopleOutsideOfTheMapDoNoHarm)
{
  start();
  see(-0.15, 5.05);
  EXPECT_EQ(cost(0.05, 5.05), kLethal);
  see(50.0, -20.0, 30.0);
  EXPECT_TRUE(map_.isCurrent());
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
