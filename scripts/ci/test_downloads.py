"""retry.sh and ros_install.sh with downloads that fail (nothing is installed)."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
KEY = "fpr:::::::::C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654:"

# Each program notes its call and fails as often as the file fail-NAME says.
STUB = """#!/bin/bash
name=$(basename "$0")
[ "$name" = apt-get ] && case "$*" in
    *update*) name=update ;; *--simulate*) name=simulate ;; *--download-only*) name=download ;; *) name=install ;;
esac
echo "$name" >> "$LOG/calls"
left=$(cat "$LOG/fail-$name" 2> /dev/null || echo 0)
if [ "$left" -gt 0 ]; then echo $((left - 1)) > "$LOG/fail-$name"; exit 22; fi
[ "$name" = gpg ] && echo "$KEY"
exit 0
"""
# Only apt-get goes on to its stub; the files in /etc and /usr stay as they are.
SUDO = '#!/bin/bash\ncase $1 in apt-get) exec "$@" ;; tee) cat > /dev/null ;; esac\n'


class Downloads(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        (self.scratch / "bin").mkdir()
        for name, text in {"curl": STUB, "gpg": STUB, "apt-get": STUB, "try": STUB, "sudo": SUDO,
                           "sleep": '#!/bin/bash\necho "sleep $1" >> "$LOG/calls"\n'}.items():
            path = self.scratch / "bin" / name
            path.write_text(text)
            path.chmod(0o755)

    def run_script(self, *command, key=KEY, **fail):
        for name, times in fail.items():
            (self.scratch / f"fail-{name}").write_text(str(times))
        env = {**os.environ, "PATH": f"{self.scratch}/bin:{os.environ['PATH']}", "LOG": str(self.scratch), "KEY": key}
        env.pop("RETRY_WAITS", None)
        code = subprocess.run(command, env=env, capture_output=True, timeout=30).returncode
        return code, (self.scratch / "calls").read_text().splitlines()

    def test_retry_until_it_works(self):
        self.assertEqual(self.run_script(HERE / "retry.sh", "try", **{"try": 2}),
                         (0, ["try", "sleep 10", "try", "sleep 30", "try"]))

    def test_retry_gives_up_with_the_exit_code(self):
        code, calls = self.run_script(HERE / "retry.sh", "try", **{"try": 9})
        self.assertEqual((code, calls.count("try"), calls[-1]), (22, 5, "try"))

    def test_install_after_errors_of_every_server(self):
        code, calls = self.run_script(HERE / "ros_install.sh", "humble", curl=4, update=1, download=1)
        self.assertEqual(code, 0)
        self.assertEqual([c for c in calls if not c.startswith("sleep")],
                         ["curl"] * 5 + ["gpg", "update", "update", "simulate", "download", "update", "download", "install"])

    def test_what_is_wrong_for_good_is_not_tried_again(self):
        self.assertEqual(self.run_script(HERE / "ros_install.sh", "humble", simulate=1),
                         (22, ["curl", "gpg", "update", "simulate"]))

    def test_a_server_that_is_not_needed_may_stay_away(self):
        code, calls = self.run_script(HERE / "ros_install.sh", "humble", update=9)
        self.assertEqual((code, calls.count("update"), calls[-1]), (0, 5, "install"))

    def test_another_key_is_refused(self):
        code, calls = self.run_script(HERE / "ros_install.sh", "humble", key="fpr:::::::::0000:")
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, ["curl", "gpg"])


if __name__ == "__main__":
    unittest.main()
