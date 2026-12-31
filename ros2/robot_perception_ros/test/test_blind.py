"""What the tracker node keeps over a restart under a cover."""

import json
import time
from unittest import mock

import pytest

from robot_perception_ros.blind import MAX_AGE_S, BlindDirection


def test_the_next_node_knows_the_direction(tmp_path):
    path = tmp_path / "blind.json"
    first = BlindDirection(str(path))
    assert first.engine_args() == [] and not path.exists()
    first.set(-90.0)
    following = BlindDirection(str(path))
    assert following.engine_args() == ["--health-blind-sector-start-deg", "-90.0"] and following.problem is None
    following.set(None)
    assert not path.exists() and BlindDirection(str(path)).degrees is None
    assert list(tmp_path.iterdir()) == []


def test_without_a_file_only_the_next_engine_knows(tmp_path):
    direction = BlindDirection()
    direction.set(90.0)
    assert direction.engine_args() and BlindDirection().degrees is None


@pytest.mark.parametrize("seconds, kept", [(MAX_AGE_S - 5, True), (MAX_AGE_S + 5, False), (-5, False)])
def test_an_old_one_is_not_used(tmp_path, seconds, kept):
    """Negative: the computer has started again."""
    path = tmp_path / "blind.json"
    BlindDirection(str(path)).set(90.0)
    now = time.monotonic() + seconds
    with mock.patch("robot_perception_ros.blind.time.monotonic", lambda: now):
        assert (BlindDirection(str(path)).degrees is not None) == kept


@pytest.mark.parametrize("text", ["", "[]", "{", '{"degrees": "left", "time": 0}', '{"degrees": null, "time": 0}', '{"degrees": 1}'])
def test_a_broken_file_is_a_problem_but_no_crash(tmp_path, text):
    path = tmp_path / "blind.json"
    path.write_text(text)
    direction = BlindDirection(str(path))
    assert direction.degrees is None and direction.problem
    direction.set(5.0)
    assert direction.problem is None and json.loads(path.read_text())["degrees"] == 5.0


def test_a_file_that_cannot_be_written_is_a_problem(tmp_path):
    direction = BlindDirection(str(tmp_path / "missing" / "blind.json"))
    direction.set(5.0)
    assert direction.degrees == 5.0 and direction.problem
