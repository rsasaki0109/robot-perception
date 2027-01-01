#ifndef ROBOT_PERCEPTION_NAV2__TRACKS_LAYER_HPP_
#define ROBOT_PERCEPTION_NAV2__TRACKS_LAYER_HPP_

#include <deque>
#include <mutex>
#include <utility>
#include <vector>

#include "derived_object_msgs/msg/object_with_covariance_array.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "rclcpp/rclcpp.hpp"

namespace robot_perception_nav2
{

/// A costmap layer with the tracked objects: lethal where they are now, and
/// with a cost that falls with time where they will be in the next seconds if
/// they keep their velocity. The circles grow with the uncertainty of the track.
///
/// Without recent tracks the layer is not "current", so that Nav2 stops rather
/// than drive as if nobody were there. The robot itself is lethal then: the
/// behaviors with which Nav2 recovers check only that before they move it.
class TracksLayer : public nav2_costmap_2d::Layer
{
public:
  using Tracks = derived_object_msgs::msg::ObjectWithCovarianceArray;

  void onInitialize() override;
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;
  void updateCosts(
    nav2_costmap_2d::Costmap2D & master, int min_i, int min_j, int max_i, int max_j) override;
  void reset() override {}
  bool isClearable() override {return false;}

private:
  struct Circle
  {
    double x, y, radius;
    unsigned char cost;
  };

  /// The tracks as circles in the frame of the costmap. False if there are no
  /// recent tracks, or no transform for them.
  bool circles(std::vector<Circle> & out);

  /// Called when new tracks have come after `last`: warns if it regularly takes longer than `max_age`.
  void watch(const Tracks & last);

  rclcpp::Subscription<Tracks>::SharedPtr subscription_;
  std::mutex mutex_;
  Tracks::ConstSharedPtr tracks_;
  std::deque<std::pair<rclcpp::Time, double>> late_;  // when tracks came too late, and how old the ones before were
  std::vector<Circle> circles_;

  double radius_, vehicle_radius_, prediction_time_, min_speed_, min_speed_deviations_, max_uncertainty_, max_age_;
  int prediction_cost_;
  bool require_tracks_, block_behaviors_;
};

}  // namespace robot_perception_nav2

#endif  // ROBOT_PERCEPTION_NAV2__TRACKS_LAYER_HPP_
