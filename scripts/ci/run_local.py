#!/usr/bin/env python3
"""Runs the jobs of .github/workflows/ci.yml on this machine.

    scripts/ci/run_local.py                 # every job, on the committed HEAD
    scripts/ci/run_local.py --job quality --job msrv
    scripts/ci/run_local.py --list

The steps are read from the workflow, so they cannot differ from CI. Each job
gets a clean checkout of the commit (uncommitted changes are not tested), and
jobs with different Rust versions run at the same time. The ROS 2 jobs come after
them, together: their tests mostly wait, but must not share the machine with a
compiler. Build results are kept in target/local-ci for the next run.

Differences from CI: nothing is installed with apt or pip, so ROS 2,
numpy and PyYAML have to be there; `stable` is updated with rustup first, as
CI does (--no-update keeps the installed one). A ROS 2 version that is not
installed leaves its job out.

Exit code: 0 everything passed, 1 something failed, 2 nothing failed but a job
could not run here.
"""

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
ROS_ROOT = Path("/opt/ros")
# Actions that a local run does not need.
IGNORED_ACTIONS = ("actions/checkout", "Swatinem/rust-cache")


class Unsupported(Exception):
    """A step that this script does not know how to run."""


def plan(job):
    """(Rust toolchain, its components, [(name, shell script, env)]) of a
    workflow job. Raises Unsupported rather than leaving a step out."""
    toolchain, components, steps = "stable", [], []
    for key in ("container", "services", "strategy", "if"):
        if key in job:
            raise Unsupported(f"`{key}` of a job")
    for step in job["steps"]:
        name = step.get("name") or step.get("uses") or step["run"].splitlines()[0]
        for key in ("if", "shell", "working-directory", "continue-on-error"):
            if key in step:
                raise Unsupported(f"`{key}` in step {name!r}")
        action, _, version = step.get("uses", "").partition("@")
        options = step.get("with") or {}
        if action in IGNORED_ACTIONS:
            continue
        if action == "dtolnay/rust-toolchain":
            toolchain = version
            components = [c.strip() for c in options.get("components", "").split(",") if c.strip()]
            continue
        env = {key: str(value) for key, value in {**(job.get("env") or {}), **(step.get("env") or {})}.items()}
        if action == "EmbarkStudios/cargo-deny-action":
            script = f"cargo deny {options.get('command', 'check')}"
        elif action:
            raise Unsupported(f"action {step['uses']}")
        else:
            script = step["run"]
        if "${{" in script or any("${{" in value for value in env.values()):
            raise Unsupported(f"an expression in step {name!r}")
        if "apt-get install" in script or "ros_install.sh" in script:
            continue  # checked by missing()
        script = re.sub(r"(?m)^\s*(scripts/ci/retry\.sh )?(/usr/bin/)?python3 -m pip install .*\n?", "", script)
        if script.strip():
            steps.append((name, script, env))
    return toolchain, components, steps


def ros(steps):
    """The directory of the ROS 2 version that the steps use, or None."""
    names = {name for _, script, _ in steps for name in re.findall(rf"{ROS_ROOT}/(\w+)/", script)}
    if len(names) > 1:
        raise Unsupported(f"several ROS 2 versions in one job: {', '.join(sorted(names))}")
    return ROS_ROOT / names.pop() if names else None


def missing(steps):
    """What the steps need and this machine lacks, or None."""
    scripts = "\n".join(script for _, script, _ in steps)
    directory = ros(steps)
    if directory and not (directory / "setup.bash").exists():
        return f"ROS 2 {directory.name.capitalize()} is not installed"
    if "cargo deny" in scripts and not shutil.which("cargo-deny"):
        return "cargo-deny is not installed (cargo install --locked cargo-deny)"
    return None


def is_build(script):
    """Whether a step only builds, so that jobs which share their build results
    need it once."""
    return re.fullmatch(r"cargo build [^\n;&|]*", script.strip()) is not None


def ros_python(ros_directory, directory):
    """ROS is built for one Python version. If /usr/bin/python3 is another,
    puts wrappers for the right one into `directory`; returns its path, or
    None when nothing is needed."""
    versions = [p.name for p in (ros_directory / "lib").glob("python3.*")]
    default = Path("/usr/bin/python3").resolve().name
    if not versions or default == versions[0]:
        return None
    python = shutil.which(versions[0])
    if python is None:
        raise Unsupported(f"ROS 2 needs {versions[0]}, /usr/bin/python3 is {default}")
    directory.mkdir()
    (directory / "python3").symlink_to(python)
    for tool in ("colcon", "ros2"):
        path = shutil.which(tool, path=f"{ros_directory}/bin:{os.environ['PATH']}")
        if path:
            wrapper = directory / tool
            wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(python)} {shlex.quote(path)} \"$@\"\n")
            wrapper.chmod(0o755)
    return python


class Runner:
    def __init__(self, scratch, commit, threads):
        self.scratch, self.commit, self.threads = scratch, commit, threads
        self.print_lock = threading.Lock()
        self.build_lock = threading.Lock()
        self.built = {}
        self.results = {}

    def say(self, text):
        with self.print_lock:
            print(text, flush=True)

    def run_job(self, job_id, toolchain, steps, extra_env=None):
        """Runs the steps until one fails."""
        checkout = self.scratch / job_id
        logs = ROOT / "target" / "local-ci" / "logs" / job_id
        shutil.rmtree(logs, ignore_errors=True)
        logs.mkdir(parents=True)
        cache = ROOT / "target" / "local-ci" / toolchain
        cache.mkdir(parents=True, exist_ok=True)
        with self.print_lock:  # git locks the list of worktrees
            subprocess.run(["git", "worktree", "add", "--quiet", "--detach", str(checkout), self.commit],
                           cwd=ROOT, check=True)
        (checkout / "target").symlink_to(cache)
        runner_temp = self.scratch / f"{job_id}-temp"
        runner_temp.mkdir()
        env = {**os.environ, "RUSTUP_TOOLCHAIN": toolchain, "RUNNER_TEMP": str(runner_temp),
               "CARGO_BUILD_JOBS": str(self.threads), "PYTHONDONTWRITEBYTECODE": "1",
               **(extra_env or {})}
        env.pop("CARGO_TARGET_DIR", None)
        python = None
        if ros(steps):
            wrappers = self.scratch / f"{job_id}-bin"
            python = ros_python(ros(steps), wrappers)
        for number, (name, script, step_env) in enumerate(steps, 1):
            if python:
                # After setup.bash, which puts ROS's own tools first.
                script = script.replace("/usr/bin/python3 ", f"{python} ")
                script = re.sub(r"(?m)^(\s*source /opt/ros/\S+)$", rf'\1; export PATH="{wrappers}:$PATH"', script)
            log = logs / f"{number:02}.log"
            start = time.monotonic()

            def execute():
                with log.open("w") as out:
                    return subprocess.run(["bash", "-e", "-c", script], cwd=checkout, env={**env, **step_env},
                                          stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT).returncode
            if is_build(script):
                # Same commit, same target directory: a second build would only
                # replace the program while the other job is testing it.
                key = (toolchain, script, tuple(sorted(step_env.items())))
                with self.build_lock:
                    if key in self.built:
                        self.say(f"ok      {job_id}: {name} (as in {self.built[key]})")
                        continue
                    code = execute()
                    if code == 0:
                        self.built[key] = job_id
            else:
                code = execute()
            took = f"{time.monotonic() - start:.0f} s"
            if code:
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
                self.say(f"FAILED  {job_id}: {name} ({took}), {log}\n{tail}")
                self.results[job_id] = f"failed in {name!r}"
                return
            self.say(f"ok      {job_id}: {name} ({took})")
        self.results[job_id] = "passed"

    def run_group(self, jobs, extra_env=None):
        for job_id, toolchain, steps in jobs:
            try:
                self.run_job(job_id, toolchain, steps, extra_env)
            except Exception as error:  # a job without a result would look like a pass
                self.results[job_id] = f"failed: {error}"
                self.say(f"FAILED  {job_id}: {error}")


def run_together(calls):
    threads = [threading.Thread(target=call, args=args) for call, *args in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", action="append", metavar="ID", help="run only this job (repeatable)")
    parser.add_argument("--no-update", action="store_true", help="keep the installed stable Rust")
    parser.add_argument("--list", action="store_true", help="print the jobs and their steps")
    args = parser.parse_args()

    workflow = yaml.safe_load(WORKFLOW.read_text())
    jobs = workflow["jobs"]
    unknown = set(args.job or []) - set(jobs)
    if unknown:
        parser.error(f"no job {', '.join(sorted(unknown))}; there are {', '.join(jobs)}")
    plans = {job_id: plan(job) for job_id, job in jobs.items() if not args.job or job_id in args.job}
    if args.list:
        for job_id, (toolchain, _, steps) in plans.items():
            print(f"{job_id} ({jobs[job_id].get('name', job_id)}), Rust {toolchain}")
            for name, _, _ in steps:
                print(f"  {name}")
        return 0

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    print(f"commit {git('log', '-1', '--format=%h %s')}", flush=True)
    if git("status", "--porcelain"):
        print("WARNING: uncommitted changes are not tested", flush=True)

    skipped, groups, ros_jobs, toolchains = {}, {}, [], []
    for job_id, (toolchain, components, steps) in plans.items():
        reason = missing(steps)
        if reason:
            skipped[job_id] = reason
            continue
        installed = subprocess.run(["rustup", "run", toolchain, "rustc", "--version"], capture_output=True).returncode == 0
        if not installed or components or (toolchain == "stable" and not args.no_update):
            command = ["rustup", "toolchain", "install", toolchain, "--profile", "minimal", "--no-self-update"]
            for component in components:
                command += ["--component", component]
            if installed and args.no_update:
                command = ["rustup", "component", "add", "--toolchain", toolchain, *components] if components else ["true"]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Jobs with the same Rust version share their build results.
        group = ros_jobs if ros(steps) else groups.setdefault(toolchain, [])
        group.append((job_id, toolchain, steps))
        if toolchain not in toolchains:
            toolchains.append(toolchain)
    for toolchain in toolchains:
        version = subprocess.run(["rustup", "run", toolchain, "rustc", "--version"], capture_output=True, text=True)
        print(f"Rust {toolchain}: {version.stdout.strip()}", flush=True)

    start = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="robot-perception-ci-"))
    runner = Runner(scratch, commit, os.cpu_count() or 1)
    try:
        run_together([(runner.run_group, group) for group in groups.values()])
        # Each in a ROS domain of its own, so that they do not hear each other.
        run_together([(runner.run_group, [job], {"ROS_DOMAIN_ID": str(90 + i)}) for i, job in enumerate(ros_jobs)])
    finally:
        for checkout in scratch.iterdir():
            if (checkout / ".git").exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(checkout)], cwd=ROOT, check=False)
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"\n{commit[:7]} after {time.monotonic() - start:.0f} s")
    for job_id in plans:
        print(f"  {jobs[job_id].get('name', job_id)}: {runner.results.get(job_id) or 'NOT RUN, ' + skipped[job_id]}")
    if any(result != "passed" for result in runner.results.values()):
        return 1
    return 2 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
