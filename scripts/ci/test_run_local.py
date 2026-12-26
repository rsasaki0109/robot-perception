"""python3 -m unittest discover -s scripts/ci"""

import unittest

import yaml

import run_local


class PlanTest(unittest.TestCase):
    def test_every_job_of_the_workflow_can_be_planned(self):
        # Fails when ci.yml gets a step that a local run would not understand.
        jobs = yaml.safe_load(run_local.WORKFLOW.read_text())["jobs"]
        plans = {job_id: run_local.plan(job) for job_id, job in jobs.items()}
        for job_id, (_, _, steps) in plans.items():
            self.assertTrue(steps, job_id)
        self.assertEqual(plans["quality"][:2], ("stable", ["rustfmt", "clippy"]))
        self.assertEqual(plans["licenses"][2][0][1], "cargo deny check licenses")

    def test_each_ros_job_uses_its_own_version(self):
        jobs = yaml.safe_load(run_local.WORKFLOW.read_text())["jobs"]
        found = {job_id: run_local.ros(run_local.plan(job)[2]) for job_id, job in jobs.items()}
        self.assertEqual({job_id: path.name for job_id, path in found.items() if path},
                         {"ros2-humble": "humble", "ros2": "jazzy", "ros2-kilted": "kilted"})

    def test_a_ros_version_that_is_not_installed_is_reported(self):
        steps = [("tests", "source /opt/ros/nosuch/setup.bash\n", {})]
        self.assertEqual(run_local.missing(steps), "ROS 2 Nosuch is not installed")

    def test_installs_are_left_out_and_the_rest_is_kept(self):
        job = {"steps": [
            {"uses": "actions/checkout@v4"},
            {"uses": "dtolnay/rust-toolchain@1.89.0"},
            {"name": "ROS", "run": "sudo apt-get install -y ros"},
            {"name": "tests", "run": "python3 -m pip install --quiet numpy\npython3 -m unittest\n", "env": {"A": 1}},
        ]}
        self.assertEqual(run_local.plan(job), ("1.89.0", [], [("tests", "python3 -m unittest\n", {"A": "1"})]))

    def test_what_is_not_understood_is_an_error(self):
        for step in ({"uses": "some/action@v1"}, {"run": "echo ${{ github.sha }}"},
                     {"run": "true", "if": "always()"}, {"run": "true", "working-directory": "web"}):
            with self.assertRaises(run_local.Unsupported):
                run_local.plan({"steps": [step]})


if __name__ == "__main__":
    unittest.main()
