import json
import math

import pytest

from robot_perception_ros import convert


def close(a, b, tol=1e-9):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_quaternion_yaw_90_rotates_x_to_y():
    s = math.sqrt(0.5)
    rotation = convert.quaternion_to_matrix(0.0, 0.0, s, s)
    assert close(convert.transform_point(rotation, [1.0, 2.0, 0.0], [1.0, 0.0, 0.0]), [1.0, 3.0, 0.0])


def test_rotate_covariance_swaps_axes():
    s = math.sqrt(0.5)
    rotation = convert.quaternion_to_matrix(0.0, 0.0, s, s)
    out = convert.rotate_covariance(rotation, [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 9.0]])
    assert close([out[0][0], out[1][1], out[2][2]], [1.0, 4.0, 9.0])


def test_position_covariance_falls_back_when_empty():
    assert convert.position_covariance([0.0] * 36, 0.2)[1][1] == 0.2 * 0.2
    full = [0.0] * 36
    full[0], full[7], full[14] = 1.0, 2.0, 3.0
    assert convert.position_covariance(full, 0.2)[2][2] == 3.0


def test_class_map():
    assert convert.parse_class_map(["person:2", "a:b:3"]) == {"person": 2, "a:b": 3}


def test_every_vehicle_class_has_motion_settings_and_a_ros_classification():
    for name, entries in convert.CLASS_MOTION.items():
        classes = {int(e.partition("=")[0]) for e in entries}
        assert classes == {1, 3, 4, 5, 7, 10, 11, 12}, name
        assert classes <= set(convert.CLASSIFICATION)


def test_class_values_and_the_default_std_of_vehicles():
    assert convert.parse_class_values(["1=0.3", "", "3=0.25"]) == {1: 0.3, 3: 0.25}
    assert convert.parse_class_values([""]) == {}
    for bad in ("car=0.3", "1", "1=0", "1=nan"):
        with pytest.raises(ValueError):
            convert.parse_class_values([bad])
    defaults = convert.parse_class_values(convert.CLASS_POSITION_STD)
    assert defaults[1] == 0.3 and 2 not in defaults


def test_box_shape_turns_the_corners_and_needs_a_size():
    turned = convert.quaternion_to_matrix(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    shape = convert.box_shape((4.0, 2.0, 1.5), turned)
    assert (shape["length"], shape["width"], shape["height"]) == (4.0, 2.0, 1.5)
    corners = [shape["corners"][k:k + 3] for k in range(0, 24, 3)]
    # Turned by 90 degrees, the length lies along y.
    assert max(c[0] for c in corners) == pytest.approx(1.0)
    assert max(c[1] for c in corners) == pytest.approx(2.0)
    assert max(c[2] for c in corners) == pytest.approx(0.75)
    assert convert.box_shape((0.0, 0.0, 0.0), turned) is None


def test_a_track_of_one_object_seen_as_two_classes_is_listed_once():
    def track(track_id, lifecycle, duplicate_of=None):
        out = {"track_id": track_id, "lifecycle": lifecycle, "state_timestamp_ns": 5, "position": [0, 0, 0],
               "velocity": [0, 0, 0], "covariance": [0.0] * 36, "class_label": 5, "prediction_only": False}
        return out if duplicate_of is None else {**out, "duplicate_of": duplicate_of}

    def listed(tracks, **options):
        record = {"type": "lidar_frame", "timestamp_ns": 5, "tracks": tracks}
        return [t["id"] for t in convert.tracks_from_record(record, **options)["tracks"]]

    assert listed([track(1, "confirmed"), track(2, "confirmed", 1)]) == [1]
    assert listed([track(1, "confirmed"), track(2, "confirmed", 1)], include_duplicates=True) == [1, 2]
    # The other track is not listed itself: do not lose the object.
    assert listed([track(1, "lost"), track(2, "confirmed", 1)]) == [2]


def test_lidar_batch_record_uses_engine_field_names():
    line = convert.lidar_batch_record(
        [{"position": [1, 2, 3], "covariance": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "class_label": 2, "score": 0.9},
         {"position": [4, 5, 6], "covariance": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "class_label": None, "score": 0.5}],
        "odom", 7, 100, 120)
    record = json.loads(line)
    assert record["type"] == "lidar_batch" and record["frame_id"] == "odom"
    assert record["detections"][0]["class"] == 2
    assert "class" not in record["detections"][1]
    assert len(record["detections"][0]["covariance"]) == 9


def test_tracks_from_output_filters_and_splits_covariance():
    covariance = [float(i) for i in range(36)]
    track = {"track_id": 3, "lifecycle": "confirmed", "state_timestamp_ns": 5, "position": [1, 2, 3],
             "velocity": [0.5, 0, 0], "covariance": covariance, "class_label": 2, "prediction_only": False}
    line = json.dumps({"type": "lidar_frame", "timestamp_ns": 5,
                       "tracks": [track, dict(track, track_id=4, lifecycle="tentative")]})
    frame = convert.tracks_from_output(line)
    assert [t["id"] for t in frame["tracks"]] == [3]
    out = frame["tracks"][0]
    assert out["classification"] == 4
    assert out["position_covariance"][0] == [0.0, 1.0, 2.0]
    assert out["velocity_covariance"][0] == [21.0, 22.0, 23.0]
    assert len(convert.tracks_from_output(line, include_tentative=True)["tracks"]) == 2
    assert convert.tracks_from_output(json.dumps({"type": "camera_frame"})) is None


def test_lidar_batch_record_carries_landmarks_only_when_given():
    detection = {"position": [1, 2, 3], "covariance": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "class_label": 2, "score": 0.9}
    assert "landmarks" not in json.loads(convert.lidar_batch_record([detection], "odom", 1, 100, 120))
    record = json.loads(convert.lidar_batch_record([detection], "odom", 1, 100, 120, [[5.0, 0.0, 0.5]]))
    assert record["landmarks"] == [{"position": [5.0, 0.0, 0.5]}]


def test_tracks_from_output_reports_smoothed_frames():
    line = json.dumps({"type": "lidar_frame", "timestamp_ns": 5, "tracks": []})
    assert convert.tracks_from_output(line)["smoothed"] is False
    line = json.dumps({"type": "lidar_frame", "timestamp_ns": 5, "tracks": [], "smoothed": True})
    assert convert.tracks_from_output(line)["smoothed"] is True


def test_tracks_carry_the_95_percent_ellipse_and_health():
    covariance = [0.0] * 36
    covariance[0], covariance[7] = 4.0, 1.0
    track = {"track_id": 1, "lifecycle": "confirmed", "state_timestamp_ns": 5, "position": [0, 0, 0],
             "velocity": [0, 0, 0], "covariance": covariance, "class_label": None, "prediction_only": False}
    health = {"status": "ok", "faults": []}
    frame = convert.tracks_from_output(json.dumps(
        {"type": "lidar_frame", "timestamp_ns": 5, "tracks": [track], "health": health}))
    major, minor, yaw = frame["tracks"][0]["ellipse_95"]
    assert abs(major - math.sqrt(5.991464547107979 * 4.0)) < 1e-9
    assert abs(minor - math.sqrt(5.991464547107979)) < 1e-9 and abs(yaw) < 1e-12
    assert frame["health"] == health
    # The engine's own summary wins when present.
    track["uncertainty"] = {"position_ellipse_95": {"semi_major_m": 3.0, "semi_minor_m": 2.0, "yaw_rad": 0.5}}
    frame = convert.tracks_from_output(json.dumps({"type": "lidar_frame", "timestamp_ns": 5, "tracks": [track]}))
    assert frame["tracks"][0]["ellipse_95"] == (3.0, 2.0, 0.5)
    assert frame["health"] is None


def test_ellipse_of_a_correlated_covariance_points_along_the_diagonal():
    major, minor, yaw = convert.ellipse_95(1.0, 0.9, 1.0)
    assert abs(yaw - math.pi / 4) < 1e-12 and major > minor


def test_diagnostic_status_combines_engine_health_and_node_problems():
    level, message, values = convert.diagnostic_status(
        {"status": "degraded", "faults": ["scan_gap"], "epoch": 0, "scan_gap_ns": 800_000_000,
         "latency_ns": None, "nis_average": 2.5, "events": {"rejected_batches": 0, "dropped_batches": 2}})
    assert level == convert.DIAGNOSTIC_WARN and message == "scan_gap"
    assert ("scan_gap_ms", "800.0") in values and ("dropped_batches", "2") in values
    assert all(key != "rejected_batches" for key, _ in values)
    level, message, _ = convert.diagnostic_status(
        {"status": "ok", "faults": []}, [(convert.DIAGNOSTIC_ERROR, "no detections for 2.0 s")])
    assert level == convert.DIAGNOSTIC_ERROR and message == "no detections for 2.0 s"
    assert convert.diagnostic_status(None)[0] == convert.DIAGNOSTIC_STALE
    assert convert.diagnostic_status({"status": "failed", "faults": ["input_timeout"]})[0] == convert.DIAGNOSTIC_ERROR


def test_ids_stay_unique_across_engine_restarts():
    remap = convert.IdRemapper()
    assert [remap(1), remap(2), remap(7)] == [1, 2, 7]
    remap.engine_restarted()
    assert remap(1) == 8 and remap(3) == 10
    remap.engine_restarted()
    assert remap(1) == 11


def test_ids_of_a_node_that_is_started_again_are_new():
    first, second = convert.IdRemapper(1000.0, 1000.5), convert.IdRemapper(1000.0, 1060.0)
    assert first(1) == 51 and second(1) == 6001
    second.engine_restarted()
    assert second(1) == 6002
    # Started without the launch file, or with a time of before the computer's restart.
    assert convert.IdRemapper(0.0, 1000.0)(1) == convert.IdRemapper(2000.0, 1000.0)(1) == 1


def test_restart_delay_backs_off():
    assert [convert.restart_delay(n) for n in (1, 2, 3, 10)] == [0.5, 1.0, 2.0, 10.0]


def test_doubtful_ids_are_marked():
    track = {"track_id": 1, "lifecycle": "confirmed", "state_timestamp_ns": 5, "position": [0, 0, 0],
             "velocity": [0, 0, 0], "covariance": [0.0] * 36, "class_label": 2, "prediction_only": False}
    line = json.dumps({"type": "lidar_frame", "timestamp_ns": 5,
                       "tracks": [track, dict(track, track_id=2, id_change_probability=0.3)]})
    tracks = convert.tracks_from_output(line)["tracks"]
    assert [t["id_change_probability"] for t in tracks] == [None, 0.3]
    assert [convert.track_label(t["id"], t["id_change_probability"]) for t in tracks] == ["1", "2?"]
    assert convert.track_label(3, 0.05) == "3"


def test_sensor_pose_is_sent_as_a_matrix():
    rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    record = json.loads(convert.lidar_batch_record([], "map", 1, 0, 0, sensor_pose=(rotation, [1.0, 2.0, 3.0])))
    assert record["sensor_pose"] == [0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1]
    assert "sensor_pose" not in json.loads(convert.lidar_batch_record([], "map", 1, 0, 0))


def test_matrix_to_quaternion_inverts_quaternion_to_matrix():
    for q in [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)), (0.5, -0.5, 0.5, 0.5),
              (0.1, 0.2, -0.3, math.sqrt(1 - 0.14))]:
        r = convert.quaternion_to_matrix(*q)
        m = [v for row in r for v in (*row, 0.0)] + [0.0, 0.0, 0.0, 1.0]
        assert close(convert.matrix_to_quaternion(m), q, 1e-9)


def test_pose_jump_shift_and_correction_are_passed_on():
    record = {"type": "lidar_frame", "timestamp_ns": 5, "tracks": []}
    assert convert.tracks_from_record(record)["pose_jump_shift"] is None
    assert convert.tracks_from_record({**record, "pose_jump_shift": [1.0] * 16})["pose_jump_shift"] == [1.0] * 16
    assert convert.tracks_from_record(record)["pose_correction"] is None
    assert convert.tracks_from_record({**record, "pose_correction": [2.0] * 16})["pose_correction"] == [2.0] * 16
    assert convert.matrix_to_quaternion(convert.IDENTITY_4X4) == (0.0, 0.0, 0.0, 1.0)


def test_health_summary_reports_a_fault_of_a_single_frame_once():
    def health(status="ok", faults=(), dropped=0, detections=3):
        return {"status": status, "faults": list(faults), "detections": detections, "events": {"dropped_batches": dropped}}

    summary = convert.HealthSummary()
    assert summary.take() == (None, [])
    summary.add(health())
    summary.add(health("degraded", ["pose_jump"], 1))
    summary.add(health("failed", ["scan_gap", "pose_jump"], 2))
    summary.add(health(detections=5))
    merged, _ = summary.take()
    assert merged["status"] == "failed" and merged["faults"] == ["pose_jump", "scan_gap"]
    assert merged["events"] == {"dropped_batches": 3} and merged["detections"] == 5
    # Reported; without a new frame the latest one is repeated.
    assert summary.take() == (health(detections=5), [])


def test_health_summary_keeps_problems_through_an_engine_restart():
    summary = convert.HealthSummary()
    summary.add({"status": "ok"})
    summary.add_problem(convert.DIAGNOSTIC_ERROR, "engine exited with code 1")
    summary.clear()
    assert summary.take() == (None, [(convert.DIAGNOSTIC_ERROR, "engine exited with code 1")])
    assert summary.take() == (None, [])


def test_awake_clock_leaves_out_the_time_the_program_stood_still():
    clock = convert.AwakeClock()
    start = clock.read(5.0)
    assert clock.read(5.02) - start == pytest.approx(0.02)
    assert clock.read(6.0) - start == pytest.approx(0.06)
    assert clock.read(6.03) - start == pytest.approx(0.09)


def test_backlog_is_busy_until_the_tracks_are_published():
    backlog = convert.Backlog(limit=2)
    backlog.sent(100, received=0.0, now=0.01)
    assert not backlog.busy(0.02) and not backlog.behind()
    backlog.sent(200, received=0.1, now=0.11)
    assert backlog.busy(0.12) and backlog.behind()
    backlog.published(150, 0.2, age=0.25)  # unknown stamp
    assert backlog.busy(0.2)
    backlog.published(200, 0.3, age=0.22)  # 100 was rejected
    assert not backlog.busy(0.3)
    assert backlog.take(1.0) == ([], [("processing_delay_ms", "200.0"), ("track_age_ms", "250.0")])
    assert backlog.take(1.0) == ([], [])


def test_backlog_reports_skipped_scans_and_late_tracks():
    backlog = convert.Backlog(limit=1)
    backlog.sent(100, received=0.0, now=0.0)
    backlog.skip(3)
    backlog.published(100, 0.7, age=0.8)
    problems, _ = backlog.take(1.0)
    assert problems == [(convert.DIAGNOSTIC_WARN, "overloaded: 3 scans skipped"),
                        (convert.DIAGNOSTIC_WARN, "tracks published 0.7 s late")]


def test_backlog_reports_old_tracks_though_the_node_was_quick():
    backlog = convert.Backlog(limit=1)
    for age in (0.4, 0.6):  # below and above the limit of 0.5 s
        backlog.sent(100, received=0.0, now=0.0)
        backlog.published(100, 0.01, age)
        problems, values = backlog.take(1.0)
        assert ("track_age_ms", f"{age * 1e3:.1f}") in values
        assert problems == ([(convert.DIAGNOSTIC_WARN, "tracks 0.6 s old when published")] if age > 0.5 else [])


def test_backlog_tells_how_old_the_tracks_get():
    backlog, now = convert.Backlog(limit=2, max_age=0.5), 0.0

    def come(count, every, age):
        nonlocal now
        for _ in range(count):
            now += every
            backlog.published(0, now, age)
        return backlog.take(now)

    problems, values = come(40, 0.1, 0.1)
    assert not problems and "max_age_needed_s" not in dict(values), "too few to tell"
    problems, values = come(100, 0.1, 0.1)  # 0.2 s old when the next ones come
    assert not problems and dict(values)["max_age_needed_s"] == "0.3"
    come(1, 2.0, 0.1)
    come(1, 9.0, 0.1)
    assert come(20, 0.1, 0.1) == ([], [("track_age_ms", "100.0"), ("max_age_needed_s", "0.3")]), "a pause is not a slow detector"
    problems, values = come(60, 0.3, 0.3)
    assert problems == [(convert.DIAGNOSTIC_WARN, "tracks get 0.60 s old before the next ones come: max_age has to be 0.8 s")]
    assert dict(values)["max_age_needed_s"] == "0.8"
    problems, _ = come(301, 0.1, 0.1)
    assert not problems, "fast again for 30 s"
    backlog.max_age = 0.0
    assert not come(100, 0.3, 0.6)[0], "nobody asked"


def test_backlog_does_not_wait_forever_for_rejected_scans():
    backlog = convert.Backlog(limit=1)
    backlog.sent(100, received=0.0, now=0.0)
    backlog.output(True, 0.5)  # the node itself is slow
    assert backlog.busy(5.0)
    backlog.output(False, 5.0)
    assert backlog.busy(5.9) and not backlog.busy(6.1)
    unlimited = convert.Backlog(limit=0)
    unlimited.sent(100, received=0.0, now=0.0)
    assert not unlimited.busy(0.1)


def test_heading_errors_are_reported():
    summary = convert.HealthSummary()
    summary.add({"status": "degraded", "faults": ["heading_error"], "heading_error_deg": -4.25,
                 "heading_errors": 3})
    summary.add({"status": "degraded", "faults": ["heading_error"], "heading_errors": 3})
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "heading_error"
    assert ("heading_error_deg", "-4.2") in values
    assert ("heading_errors", "3") in values


def test_a_late_pose_is_reported_with_its_delay():
    summary = convert.HealthSummary()
    summary.add({"status": "degraded", "faults": ["pose_delay"], "pose_delay_ms": 98.7, "pose_delay_std_ms": 4.2,
                 "pose_delay_corrected_ms": 98.4})
    summary.add({"status": "ok", "faults": []})
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "pose_delay"
    assert ("pose_delay_ms", "99") in values and ("pose_delay_std_ms", "4") in values
    assert ("pose_delay_corrected_ms", "98") in values


def test_a_class_whose_position_std_is_too_small_is_named():
    summary = convert.HealthSummary()
    summary.add({"status": "degraded", "faults": ["position_std_too_small"], "understated_position_std": [
        {"class_label": 1, "refused_share": 0.0162, "suggested_std_m": 0.221}]})
    summary.add({"status": "ok", "faults": []})
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "position_std_too_small"
    assert ("position_std class 1", "needs 0.22 m (1.6 % refused)") in values


def test_a_class_whose_position_std_is_too_large_is_named():
    summary = convert.HealthSummary()
    summary.add({"status": "degraded", "faults": ["position_std_too_large"], "overstated_position_std": [
        {"class_label": 2, "claimed_std_m": 1.0, "spread_m": 0.1, "suggested_std_m": 0.27}]})
    summary.add({"status": "ok", "faults": []})
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "position_std_too_large"
    assert ("position_std class 2", "0.27 m is enough (1.00 m given)") in values


def test_cameras_that_look_elsewhere_are_named():
    names = {2: "left", 3: "right"}
    summary = convert.HealthSummary()
    angle = {"std_rad": 0.004, "people": 21}
    yaw = {"sensor_id": 2, "other_sensor_id": 3, "error_rad": -0.05, **angle}
    summary.add(convert.with_camera_names(
        {"status": "degraded", "faults": ["camera_pitch"],
         "camera_pitch": {"sensor_id": 2, "error_rad": 0.031, **angle}, "camera_yaw": [yaw]}, names))
    summary.add(convert.with_camera_names(
        {"status": "ok", "faults": [], "camera_pitch": {"sensor_id": 3, "error_rad": -0.002, **angle},
         "camera_yaw": [{**yaw, "sensor_id": 3, "other_sensor_id": 2, "error_rad": 0.05}]}, names))
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "camera_pitch"
    values = dict(values)
    assert values["camera_pitch left"].startswith("0.031 rad further down")
    assert values["camera_pitch right"].startswith("0.002 rad further up")
    assert "the first looks further left or the second further right" in values["camera_yaw left / right"]
    assert "camera_yaw right / left" not in values


def test_cameras_that_are_still_compared_are_named_once():
    summary = convert.HealthSummary()
    for own, other in ((2, 3), (3, 2)):
        pending = {"sensor_id": own, "other_sensor_id": other, "people": 5, "needed": 9}
        summary.add(convert.with_camera_names({"status": "ok", "faults": [], "camera_yaw_pending": [pending]}, {2: "left", 3: "right"}))
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "ok"
    assert [v for v in values if "yaw" in v[0]] == [("camera_yaw_pending left / right", "5 people agree on an angle, 9 needed")]


def test_time_stamps_that_do_not_belong_together_are_named():
    summary = convert.HealthSummary()
    offset = {"sensor_id": 2, "other_sensor_id": 3, "offset_s": -0.052, "std_s": 0.004, "people": 14}
    for health in ({"status": "degraded", "faults": ["camera_time_offset"], "camera_time_offset": [offset]},
                   {"status": "degraded", "faults": ["camera_time_offset"],
                    "camera_time_offset": [{**offset, "sensor_id": 3, "other_sensor_id": 2, "offset_s": 0.052}]}):
        summary.add(convert.with_camera_names(health, {2: "left", 3: "right"}))
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "camera_time_offset"
    assert [v for v in values if v[0].startswith("camera_time_offset")] == [
        ("camera_time_offset left / right", "for the same moment the time stamps of left are 52 ms earlier than those of right "
                                            "(+- 4, 14 people)" + convert.FAULT)]


def test_the_height_of_a_camera_is_compared_with_tf():
    summary = convert.HealthSummary()
    summary.add(convert.with_camera_names({"status": "degraded", "faults": ["camera_height"], "camera_height": {
        "sensor_id": 2, "height_m": 0.93, "std_m": 0.05, "setup_m": 0.6, "people": 21}}, {2: "left"}))
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "camera_height"
    assert dict(values)["camera_height left"] == (
        "0.93 m above the ground (+- 0.05, 21 people), TF and ground_z say 0.60 m (fault)")
    values = convert.with_camera_names({"faults": [], "camera_pitch": {
        "sensor_id": 2, "error_rad": 0.05, "std_rad": 0.005, "people": 9, "suspected": True}, "camera_height": {
        "sensor_id": 2, "height_m": 0.93, "std_m": 0.05, "setup_m": 0.6, "people": 21, "suspected": True}}, {2: "left"})["camera_angles"]
    assert values["camera_height left"].endswith("TF and ground_z say 0.60 m (not sure yet)")
    assert values["camera_pitch left"].endswith("if its height is right (not sure yet)")


def test_people_without_a_position_say_what_to_check():
    summary = convert.HealthSummary()
    summary.add(convert.with_camera_names({"status": "degraded", "faults": ["camera_no_position"], "unplaced_people": {
        "sensor_id": 2, "camera_height_m": 0.0, "boxes": 41, "without_position": 40}}, {2: ""}))
    _, message, values = convert.diagnostic_status(*summary.take())
    assert message == "camera_no_position"
    text = dict(values)["camera_no_position camera"]
    assert text.startswith("40 of 41 boxes") and "0.00 m above the ground" in text and "ground_z" in text


def test_a_class_map_that_knows_none_of_the_classes_is_a_warning():
    classes = convert.IgnoredClasses()
    assert classes.report() == ([], [])
    assert classes.ignored("human") and not classes.ignored("human") and classes.ignored("0")
    [(level, text)], values = classes.report()
    assert level == convert.DIAGNOSTIC_WARN and "'human', '0'" in text
    assert values == [("ignored_classes", "'human', '0'")]
    # Once something is tracked, the others are left out on purpose.
    classes.known()
    assert classes.report() == ([], values)
    for i in range(100):
        classes.ignored(f"id {i}")
    assert len(classes.names) == classes.MAX_NAMES


def test_detection_gaps_are_listed_by_class_and_distance_without_a_fault():
    level, _, values = convert.diagnostic_status({"status": "ok", "faults": [], "detection_gaps": [
        {"class_label": 1, "from_m": 0.0, "to_m": 5.0, "gaps_per_minute": 3.96, "tracked_minutes": 11.5},
        {"class_label": 2, "from_m": 50.0, "to_m": None, "gaps_per_minute": 32.2, "tracked_minutes": 2.0}]})
    assert level == convert.DIAGNOSTIC_OK
    assert ("detection_gaps class 1 0-5 m", "4.0 per minute") in values
    assert ("detection_gaps class 2 above 50 m", "32.2 per minute") in values


def test_a_blind_direction_is_reported_with_the_fault():
    summary = convert.HealthSummary()
    summary.add({"status": "degraded", "faults": ["blind_sector"], "blind_direction_deg": 90.0})
    summary.add({"status": "ok", "faults": []})
    health, _ = summary.take()
    level, message, values = convert.diagnostic_status(health)
    assert (level, message) == (convert.DIAGNOSTIC_WARN, "blind_sector")
    assert ("blind_direction_deg", "90") in values


def test_people_out_of_sight_are_still_published():
    track = {"track_id": 1, "state_timestamp_ns": 0, "position": [1, 2, 0], "velocity": [0, 0, 0],
             "covariance": [0.0] * 36, "class_label": 2, "prediction_only": True, "lifecycle": "lost"}
    record = {"type": "lidar_frame", "timestamp_ns": 0,
              "tracks": [track, {**track, "track_id": 2, "out_of_sight": True}]}
    assert [t["id"] for t in convert.tracks_from_record(record)["tracks"]] == [2]
