# Making a release

1. Set the version in `Cargo.toml` (twice more there, for the crates that depend on each
   other), `ros2/robot_perception_ros/package.xml` and `setup.py`, and
   `ros2/robot_perception_{examples,nav2}/package.xml`.
2. In `CHANGELOG.md`, replace "(unreleased)" by the date, e.g. `## 0.1.0 (2026-12-31)`.
3. Merge that, and push a tag on the merge commit: `git tag v0.1.0 && git push origin v0.1.0`.
4. The [release workflow](../.github/workflows/release.yml) builds the program for Linux on x86-64
   and ARM64, runs it on Ubuntu 20.04 on both, and prepares a **draft** release. Nobody else sees it.
5. Read the draft on GitHub and publish it there.
6. After the first release, tell in the README's quick start where to download the program
   (the text was in commit 3140239).

To rehearse step 4 without a release, start the workflow by hand on GitHub ("Run workflow"), or
build the archives locally:

```sh
rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
pip install cargo-zigbuild==0.25.1 ziglang==0.17.1
scripts/release/package.sh dist
scripts/release/try.sh dist
```

The programs need glibc 2.28 or newer (Ubuntu 20.04, Debian 10, JetPack 5). A static build with
musl would run anywhere, but took twice as long per scan.
