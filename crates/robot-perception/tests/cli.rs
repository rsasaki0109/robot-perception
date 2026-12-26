//! Integration tests for the CLI, exercised through the compiled binary.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn temp_dir(name: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!("robot-perception-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_robot-perception"))
}

fn read_lines(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Removes `health.latency_ns`, which depends on when a batch was processed
/// (a replay holds batches for its reorder window, a stream does not).
fn without_latency(mut records: Vec<Value>) -> Vec<Value> {
    for record in &mut records {
        if let Some(health) = record.get_mut("health").and_then(Value::as_object_mut) {
            health.remove("latency_ns");
        }
    }
    records
}

#[test]
fn demo_writes_all_outputs() {
    let dir = temp_dir("demo");
    let out = dir.join("demo");
    let status = cli()
        .args(["demo", "--out-dir"])
        .arg(&out)
        .args(["--seed", "7"])
        .status()
        .unwrap();
    assert!(status.success());

    for name in [
        "observations_2d.jsonl",
        "ground_truth_2d.jsonl",
        "tracks_2d.jsonl",
        "demo_2d.html",
        "observations_3d.jsonl",
        "ground_truth_3d.jsonl",
        "tracks_3d.jsonl",
        "demo_3d_fusion.html",
    ] {
        let path = out.join(name);
        assert!(path.exists(), "missing {name}");
        assert!(std::fs::metadata(&path).unwrap().len() > 0, "empty {name}");
    }

    let tracks = read_lines(&out.join("tracks_2d.jsonl"));
    assert!(!tracks.is_empty());
    assert_eq!(tracks[0]["type"], "bbox2d_tracks");
    assert_eq!(tracks[0]["schema_version"], 1);
    assert!(tracks[0]["tracks"].is_array());

    let confirmed_seen = tracks.iter().any(|record| {
        record["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|track| track["lifecycle"] == "confirmed")
    });
    assert!(confirmed_seen, "expected at least one confirmed 2D track");

    let html = std::fs::read_to_string(out.join("demo_2d.html")).unwrap();
    assert!(html.contains("const DATA ="));
    assert!(html.contains("top-down"));
    assert!(html.contains("Synthetic data"));
}

#[test]
fn gen_then_track_round_trips_through_jsonl() {
    let dir = temp_dir("round-trip");
    let observations = dir.join("observations_2d.jsonl");
    let truth = dir.join("ground_truth_2d.jsonl");
    let tracks = dir.join("tracks_2d.jsonl");
    let html = dir.join("demo_2d.html");

    assert!(cli()
        .args(["gen2d", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());

    let status = cli()
        .args(["track2d", "--input"])
        .arg(&observations)
        .args(["--output"])
        .arg(&tracks)
        .args(["--html"])
        .arg(&html)
        .args(["--truth"])
        .arg(&truth)
        .status()
        .unwrap();
    assert!(status.success());

    let records = read_lines(&tracks);
    assert_eq!(records[0]["type"], "bbox2d_tracks");
    // Timestamps must be non-decreasing in the output.
    let mut previous = i64::MIN;
    for record in &records {
        let timestamp = record["timestamp_ns"].as_i64().unwrap();
        assert!(timestamp >= previous);
        previous = timestamp;
    }
    assert!(html.exists());
}

#[test]
fn generation_is_deterministic_for_a_fixed_seed() {
    let dir_a = temp_dir("det-a");
    let dir_b = temp_dir("det-b");
    for dir in [&dir_a, &dir_b] {
        assert!(cli()
            .args(["gen3d", "--out-dir"])
            .arg(dir)
            .args(["--seed", "1234"])
            .status()
            .unwrap()
            .success());
    }
    let a = std::fs::read_to_string(dir_a.join("observations_3d.jsonl")).unwrap();
    let b = std::fs::read_to_string(dir_b.join("observations_3d.jsonl")).unwrap();
    assert_eq!(a, b);
}

#[test]
fn wrong_record_type_is_rejected() {
    let dir = temp_dir("wrong-type");
    assert!(cli()
        .args(["gen2d", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());

    let status = cli()
        .args(["track3d", "--input"])
        .arg(dir.join("observations_2d.jsonl"))
        .args(["--output"])
        .arg(dir.join("tracks.jsonl"))
        .status()
        .unwrap();
    assert!(!status.success(), "track3d should reject 2D input");
}

#[test]
fn track3d_fuses_two_sensors_into_few_tracks() {
    let dir = temp_dir("track3d");
    let observations = dir.join("observations_3d.jsonl");
    let tracks = dir.join("tracks_3d.jsonl");
    assert!(cli()
        .args(["gen3d", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    assert!(cli()
        .args(["track3d", "--input"])
        .arg(&observations)
        .args(["--output"])
        .arg(&tracks)
        .status()
        .unwrap()
        .success());

    let records = read_lines(&tracks);
    let last = records.last().unwrap();
    let confirmed = last["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|track| track["lifecycle"] == "confirmed")
        .count();
    // Three objects are tracked; allow one extra short-lived false-positive
    // track to have survived to the end without being over-specific.
    assert!(
        (3..=4).contains(&confirmed),
        "expected 3..=4 confirmed 3D tracks, found {confirmed}"
    );
    // At least one track must have been updated by both sensors.
    let multi_sensor = last["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|track| track["contributing_sensors"].as_array().unwrap().len() >= 2);
    assert!(
        multi_sensor,
        "expected at least one fused multi-sensor track"
    );
}

#[test]
fn stream_matches_replay_and_skips_bad_lines() {
    let dir = temp_dir("stream");
    assert!(cli()
        .args(["cam-fixture", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    let replayed = dir.join("replay.jsonl");
    assert!(cli()
        .args(["replay", "--mode", "camera_assisted", "--setup"])
        .arg(dir.join("setup.json"))
        .arg("--inputs")
        .arg(dir.join("inputs.jsonl"))
        .arg("--output")
        .arg(&replayed)
        .arg("--diagnostics")
        .arg(dir.join("diagnostics.json"))
        .status()
        .unwrap()
        .success());

    // The replay default reorder window, and one malformed line in the middle.
    let inputs = std::fs::read_to_string(dir.join("inputs.jsonl")).unwrap();
    let mut lines: Vec<&[u8]> = inputs.lines().map(str::as_bytes).collect();
    lines.insert(lines.len() / 2, b"{\"type\":\"not_a_batch\"}");
    // Not even UTF-8.
    lines.insert(lines.len() / 3, b"\xff\xfe{");
    let mut child = cli()
        .args([
            "stream",
            "--mode",
            "camera_assisted",
            "--reorder-window-ns",
            "200000000",
            "--setup",
        ])
        .arg(dir.join("setup.json"))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(&lines.join(&b'\n')).unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("skipped"));

    let streamed: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!streamed.is_empty());
    assert_eq!(streamed, read_lines(&replayed));
}

#[test]
fn stream_with_fgo_lag_matches_replay_with_fgo_lag() {
    let dir = temp_dir("stream-fgo");
    assert!(cli()
        .args(["cam-fixture", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    let replayed = dir.join("replay.jsonl");
    assert!(cli()
        .args([
            "replay",
            "--mode",
            "lidar_only",
            "--fgo-lag",
            "5",
            "--setup"
        ])
        .arg(dir.join("setup.json"))
        .arg("--inputs")
        .arg(dir.join("inputs.jsonl"))
        .arg("--output")
        .arg(&replayed)
        .arg("--diagnostics")
        .arg(dir.join("diagnostics.json"))
        .status()
        .unwrap()
        .success());
    let output = cli()
        .args([
            "stream",
            "--mode",
            "lidar_only",
            "--fgo-lag",
            "5",
            "--setup",
        ])
        .arg(dir.join("setup.json"))
        .stdin(std::fs::File::open(dir.join("inputs.jsonl")).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success());
    let streamed: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let expected = read_lines(&replayed);
    assert_eq!(streamed.len(), expected.len());
    assert_eq!(without_latency(streamed), without_latency(expected));
}

#[test]
fn stream_with_smoothing_writes_realtime_and_smoothed_frames() {
    let dir = temp_dir("stream-smooth");
    assert!(cli()
        .args(["cam-fixture", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    let run = |extra: &[&str]| -> Vec<Value> {
        let output = cli()
            .args(["stream", "--mode", "lidar_only", "--setup"])
            .arg(dir.join("setup.json"))
            .args(extra)
            .stdin(std::fs::File::open(dir.join("inputs.jsonl")).unwrap())
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|v: &Value| v["type"] == "lidar_frame")
            .collect()
    };
    let plain = run(&[]);
    let dual = run(&["--smooth-lag", "3", "--smooth-realtime"]);
    let realtime: Vec<&Value> = dual
        .iter()
        .filter(|v| v.get("smoothed").is_none())
        .collect();
    let smoothed: Vec<&Value> = dual.iter().filter(|v| v["smoothed"] == true).collect();
    // The real-time frames are the unsmoothed ones; every frame is also
    // emitted smoothed, with the same timestamps and track ids.
    assert_eq!(realtime, plain.iter().collect::<Vec<_>>());
    assert_eq!(smoothed.len(), plain.len());
    for (s, p) in smoothed.iter().zip(&plain) {
        assert_eq!(s["timestamp_ns"], p["timestamp_ns"]);
        let ids = |v: &Value| -> Vec<u64> {
            v["tracks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t["track_id"].as_u64().unwrap())
                .collect()
        };
        assert_eq!(ids(s), ids(p));
    }
}

fn fixture_inputs(name: &str) -> (PathBuf, Vec<String>) {
    let dir = temp_dir(name);
    assert!(cli()
        .args(["cam-fixture", "--out-dir"])
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    let lines = std::fs::read_to_string(dir.join("inputs.jsonl"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    (dir, lines)
}

fn run_stream(dir: &Path, extra: &[&str], input: &str) -> (Vec<Value>, String) {
    use std::io::Write;
    let mut child = cli()
        .args(["stream", "--mode", "lidar_only", "--setup"])
        .arg(dir.join("setup.json"))
        .args(extra)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let records = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (records, String::from_utf8(output.stderr).unwrap())
}

#[test]
fn stream_survives_an_invalid_batch_and_reports_it() {
    let (dir, lines) = fixture_inputs("stream-invalid");
    let lidar: Vec<&String> = lines.iter().filter(|l| l.contains("lidar_batch")).collect();
    let mut bad: Value = serde_json::from_str(lidar[5]).unwrap();
    for detection in bad["detections"].as_array_mut().unwrap() {
        detection["covariance"] = serde_json::json!(vec![0.0; 9]);
    }
    // One invalid detection only costs that detection.
    let mut partly: Value = serde_json::from_str(lidar[8]).unwrap();
    let mut extra = partly["detections"][0].clone();
    extra["covariance"] = serde_json::json!(vec![0.0; 9]);
    partly["detections"].as_array_mut().unwrap().push(extra);
    let mut input = String::new();
    for (k, line) in lidar.iter().enumerate() {
        if k == 5 {
            input.push_str(&bad.to_string());
        } else if k == 8 {
            input.push_str(&partly.to_string());
        } else {
            input.push_str(line);
        }
        input.push('\n');
    }
    let (records, stderr) = run_stream(&dir, &["--emit-diagnostics"], &input);
    let frames: Vec<&Value> = records
        .iter()
        .filter(|r| r["type"] == "lidar_frame")
        .collect();
    assert_eq!(frames.len(), lidar.len() - 1);
    assert_eq!(frames[5]["health"]["status"], "degraded");
    assert_eq!(frames[5]["health"]["faults"][0], "batch_rejected");
    assert_eq!(frames[6]["health"]["status"], "ok");
    assert_eq!(
        frames[7]["health"]["faults"],
        serde_json::json!(["detections_rejected"])
    );
    assert_eq!(frames[8]["health"]["status"], "ok");
    assert!(records
        .iter()
        .any(|r| r["type"] == "diagnostic" && r["code"] == "core_rejected"));
    assert!(stderr.contains("core_rejected"));
}

#[test]
fn stream_restarts_when_the_log_is_replayed_from_the_start() {
    let (dir, lines) = fixture_inputs("stream-restart");
    let lidar: Vec<&String> = lines.iter().filter(|l| l.contains("lidar_batch")).collect();
    let once: String = lidar.iter().map(|l| format!("{l}\n")).collect();
    let (records, _) = run_stream(&dir, &["--smooth-lag", "3"], &format!("{once}{once}"));
    let frames: Vec<&Value> = records
        .iter()
        .filter(|r| r["type"] == "lidar_frame")
        .collect();
    assert_eq!(
        frames.len(),
        2 * lidar.len(),
        "the replayed log is tracked too"
    );
    let epochs: Vec<u64> = frames
        .iter()
        .map(|f| f["health"]["epoch"].as_u64().unwrap())
        .collect();
    assert!(epochs[..lidar.len()].iter().all(|&e| e == 0));
    assert!(epochs[lidar.len()..].iter().all(|&e| e == 1));
    // Smoothing never mixes the two timelines: each epoch's times increase.
    for half in frames.chunks(lidar.len()) {
        let times: Vec<i64> = half
            .iter()
            .map(|f| f["timestamp_ns"].as_i64().unwrap())
            .collect();
        assert!(times.windows(2).all(|w| w[0] < w[1]));
    }
    let old_ids: std::collections::BTreeSet<u64> = frames[..lidar.len()]
        .iter()
        .flat_map(|f| f["tracks"].as_array().unwrap().iter())
        .map(|t| t["track_id"].as_u64().unwrap())
        .collect();
    let new_ids: std::collections::BTreeSet<u64> = frames[lidar.len()..]
        .iter()
        .flat_map(|f| f["tracks"].as_array().unwrap().iter())
        .map(|t| t["track_id"].as_u64().unwrap())
        .collect();
    assert!(!new_ids.is_empty());
    assert!(old_ids.is_disjoint(&new_ids), "ids are never reused");
}

#[test]
fn stream_reports_an_input_timeout() {
    use std::io::{BufRead, BufReader, Write};
    let (dir, lines) = fixture_inputs("stream-timeout");
    let mut child = cli()
        .args([
            "stream",
            "--mode",
            "lidar_only",
            "--input-timeout-ms",
            "100",
            "--setup",
        ])
        .arg(dir.join("setup.json"))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let first = lines.iter().find(|l| l.contains("lidar_batch")).unwrap();
    writeln!(stdin, "{first}").unwrap();
    stdin.flush().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut read = || {
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str::<Value>(&line).unwrap()
    };
    assert_eq!(read()["type"], "lidar_frame");
    // Nothing more arrives: a health record follows within the timeout.
    let health = read();
    assert_eq!(health["type"], "health");
    assert_eq!(health["status"], "failed");
    assert_eq!(health["faults"][0], "input_timeout");
    assert_eq!(health["last_event_ns"], 0);
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn calibrate_writes_a_calibration_that_replay_applies() {
    let (dir, _) = fixture_inputs("calibrate");
    let calibration = dir.join("calibration.json");
    let out = cli()
        .args(["calibrate", "--setup"])
        .arg(dir.join("setup.json"))
        .arg("--inputs")
        .arg(dir.join("inputs.jsonl"))
        .arg("--truth")
        .arg(dir.join("truth.jsonl"))
        .arg("--out")
        .arg(&calibration)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("held-out check"), "{stdout}");
    let file: Value =
        serde_json::from_str(&std::fs::read_to_string(&calibration).unwrap()).unwrap();
    // The fixture's detections are white noise of 0.05 m declared as 0.1 m:
    // the filter keeps the declared covariance, the reported one shrinks.
    let scale: Vec<f64> = serde_json::from_value(file["detection_noise_scale"].clone()).unwrap();
    assert_eq!(scale, [1.0, 1.0]);
    let reported: Vec<f64> =
        serde_json::from_value(file["position_covariance_scale"].clone()).unwrap();
    assert!(
        reported.iter().all(|s| (0.05..0.9).contains(s)),
        "{reported:?}"
    );
    assert!(!String::from_utf8_lossy(&out.stderr).contains("rejected"));

    let replay = |name: &str, extra: &[&Path]| {
        let output = dir.join(name);
        let mut command = cli();
        command
            .args(["replay", "--mode", "lidar_only", "--setup"])
            .arg(dir.join("setup.json"))
            .arg("--inputs")
            .arg(dir.join("inputs.jsonl"))
            .arg("--output")
            .arg(&output)
            .arg("--diagnostics")
            .arg(dir.join("diagnostics.json"));
        for path in extra {
            command.arg("--noise-calibration").arg(path);
        }
        assert!(command.status().unwrap().success());
        read_lines(&output)
            .into_iter()
            .filter(|r| r["type"] == "lidar_frame")
            .flat_map(|r| r["tracks"].as_array().unwrap().clone())
            .collect::<Vec<Value>>()
    };
    let calibrated = replay("calibrated.jsonl", &[&calibration]);
    let declared = replay("declared.jsonl", &[]);
    // Same tracks, only the reported position covariance is scaled.
    assert_eq!(calibrated.len(), declared.len());
    for (a, b) in calibrated.iter().zip(&declared) {
        assert_eq!(a["track_id"], b["track_id"]);
        assert_eq!(a["position"], b["position"]);
        let ratio = a["covariance"][0].as_f64().unwrap() / b["covariance"][0].as_f64().unwrap();
        assert!((ratio - reported[0]).abs() < 1e-9, "{ratio}");
    }

    // Batches the tracker refuses (sequence numbers going back) are reported.
    let mut inputs = read_lines(&dir.join("inputs.jsonl"));
    let last = inputs.iter().rposition(|r| r["type"] == "lidar_batch");
    inputs[last.unwrap()]["sequence"] = 0.into();
    let text: Vec<String> = inputs.iter().map(Value::to_string).collect();
    std::fs::write(dir.join("back.jsonl"), text.join("\n") + "\n").unwrap();
    let out = cli()
        .args(["calibrate", "--setup"])
        .arg(dir.join("setup.json"))
        .arg("--inputs")
        .arg(dir.join("back.jsonl"))
        .arg("--truth")
        .arg(dir.join("truth.jsonl"))
        .arg("--out")
        .arg(dir.join("back.json"))
        .output()
        .unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("left out of the calibration: 1"),
        "{stderr}"
    );

    // A malformed calibration is refused.
    std::fs::write(
        dir.join("bad.json"),
        r#"{"detection_noise_scale": [0, 1], "position_covariance_scale": [1, 1]}"#,
    )
    .unwrap();
    let out = cli()
        .args(["replay", "--mode", "lidar_only", "--setup"])
        .arg(dir.join("setup.json"))
        .arg("--inputs")
        .arg(dir.join("inputs.jsonl"))
        .arg("--output")
        .arg(dir.join("bad.jsonl"))
        .arg("--noise-calibration")
        .arg(dir.join("bad.json"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("detection_noise_scale"));
}

/// The first code block of `language` in a document.
fn code_block(document: &str, language: &str) -> String {
    let (_, rest) = document.split_once(&format!("```{language}\n")).unwrap();
    rest.split_once("```").unwrap().0.to_string()
}

#[test]
fn the_examples_of_the_stream_guide_work() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let guide = std::fs::read_to_string(root.join("docs/stream.md")).unwrap();
    let dir = temp_dir("guide");
    std::fs::write(dir.join("setup.json"), code_block(&guide, "json")).unwrap();
    std::fs::write(dir.join("detections.jsonl"), code_block(&guide, "jsonl")).unwrap();

    let command = code_block(&guide, "sh");
    let flags = command.replace("\\\n", " ");
    let flags = flags.split('<').next().unwrap().split_whitespace().skip(1);
    let output = cli()
        .args(flags)
        .current_dir(&dir)
        .stdin(std::fs::File::open(dir.join("detections.jsonl")).unwrap())
        .output()
        .unwrap();
    assert!(output.status.success() && output.stderr.is_empty());
    let frames = String::from_utf8(output.stdout).unwrap();
    let last: Value = serde_json::from_str(frames.lines().last().unwrap()).unwrap();
    assert_eq!(frames.lines().count(), 4);
    assert_eq!(last["tracks"][0]["lifecycle"], "confirmed");
    assert_eq!(last["health"]["status"], "ok");

    std::fs::write(dir.join("track.py"), code_block(&guide, "python")).unwrap();
    let python = Command::new("python3")
        .arg("track.py")
        .arg(env!("CARGO_BIN_EXE_robot-perception"))
        .current_dir(&dir)
        .output();
    let Ok(output) = python else {
        return; // no Python here
    };
    let printed = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success() && output.stderr.is_empty());
    // One line for each scan but the first, always the same id.
    assert_eq!(printed.lines().count(), 9, "{printed}");
    assert!(printed.lines().all(|l| l.starts_with("1 [")), "{printed}");
}
