import unittest

import release

CHANGELOG = """# Changelog

## 0.2.0 (unreleased)

- new

## 0.1.0 (2026-12-31)

First.

- old
"""


class ReleaseTest(unittest.TestCase):
    def test_the_versions_in_the_repository_agree(self):
        self.assertRegex(release.version(), r"^\d+\.\d+\.\d+$")

    def test_the_changelog_has_the_current_version(self):
        self.assertTrue(release.notes((release.ROOT / "CHANGELOG.md").read_text(), release.version()).strip())

    def test_notes_are_the_section_of_the_version(self):
        self.assertEqual(release.notes(CHANGELOG, "0.1.0", "v0.1.0"), "First.\n\n- old\n")
        self.assertEqual(release.notes(CHANGELOG, "0.2.0"), "- new\n")

    def test_a_release_needs_a_date_and_the_right_tag(self):
        for number, tag in (("0.2.0", "v0.2.0"), ("0.1.0", "v0.2.0"), ("0.3.0", "v0.3.0"), ("0.1", "v0.1")):
            with self.assertRaises(SystemExit):
                release.notes(CHANGELOG, number, tag)

    def test_only_what_is_linked_needs_a_licence(self):
        def package(name, source="registry"):
            return {"id": name, "name": name, "version": "1", "source": source}

        def dep(name, kind=None):
            return {"pkg": name, "dep_kinds": [{"kind": kind}]}

        metadata = {
            "packages": [package("robot-perception", None), package("core", None), package("serde"),
                         package("cc"), package("criterion"), package("libm")],
            "resolve": {"nodes": [
                {"id": "robot-perception", "deps": [dep("core"), dep("criterion", "dev")]},
                {"id": "core", "deps": [dep("serde"), dep("cc", "build")]},
                {"id": "serde", "deps": [dep("libm")]},
                {"id": "libm", "deps": []}, {"id": "cc", "deps": []}, {"id": "criterion", "deps": []}]},
        }
        self.assertEqual([p["name"] for p in release.linked_packages(metadata)], ["libm", "serde"])


if __name__ == "__main__":
    unittest.main()
