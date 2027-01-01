"""What `check_camera` makes of what it saw: a verdict for every step from the camera to the tracks, and what to do.
No ROS in here."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

from robot_perception_ros import camera
from robot_perception_ros.convert import FAULT, SUSPECTED

OK, UNSURE, CHECK = "OK", "UNSURE", "CHECK"
NOTE = "NOTE"  # not known, and maybe never: does not count

MIN_RATE = 3.0  # images per second; with 3.3 the positions stayed as good (docs/camera-only.md)
MAX_AHEAD_S = 0.05
MAX_SILENT_S = 2.0
MIN_BOXES = 20
OFTEN = 0.2  # a fault in fewer of the seconds comes and goes
MIN_UPRIGHT = 0.3  # as in the engine (lift.rs)
TRACKER_SAYS = "the tracker says"
PEOPLE_HINT = ("needs at least 8 people seen from head to feet, near and far. The same ones may come and go: whoever was "
               "out of the image for more than 3 s counts again. The tracker remembers them until the next check")


@dataclass
class Camera:
    """One `camera_info` topic of the tracker."""
    topic: str
    name: str = ""  # of the camera, if there are several
    info: object = None  # the last message
    publishers: int = 0
    transform: tuple = None  # (rotation as rows, translation) from the optical frame to the base frame
    transform_error: str = ""
    joints: list = field(default_factory=list)  # the transforms from the base frame to the optical one: (parent, child, rotation, translation)


@dataclass
class Boxes:
    """One topic with the boxes of a detector."""
    topic: str
    name: str = ""
    publishers: int = 0
    silent: float = 0.0  # s since the last message
    ages: list = field(default_factory=list)  # s, from the stamp to the arrival here, of each message
    boxes: int = 0
    images: tuple = ()  # topics of the images that the detector node takes: (name, publishers, best effort)
    looks: tuple = None  # the detector node's last word on the images: (whether something is wrong, text)


@dataclass
class Seen:
    seconds: float
    base_frame: str = "base_link"
    tracking_frame: str = "odom"
    ground_z: float = 0.0
    rectified: bool = True
    max_age: float = 0.5  # the Nav2 layer stops the robot when the tracks are older
    cameras: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    track_ages: list = field(default_factory=list)  # s, of each message with tracks
    most_tracks: int = 0
    diagnostics: list = field(default_factory=list)  # (message, {key: value}) of the tracker, once per second


def median(values):
    return sorted(values)[len(values) // 2]


def pieces(message):
    """The faults and problems in the message of a DiagnosticStatus."""
    found = []
    for text in message.split(", "):
        if found and text.startswith("'"):  # a list of names
            found[-1] += ", " + text
        elif text != "ok":
            found.append(text)
    return found


def values_of(seen, what, name):
    """The tracker's last word on `what`, like camera_height, for a camera: (text, whether it is a fault) or None."""
    text = None
    for _, values in seen.diagnostics:
        text = values.get(f"{what} {name or 'camera'}", text)
    return None if text is None else (text.removesuffix(FAULT), text.endswith(FAULT))


def product(a, b):
    """Two poses (rotation as rows, translation), one after the other."""
    rotation = [[sum(a[0][i][k] * b[0][k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return rotation, [sum(a[0][i][k] * b[1][k] for k in range(3)) + a[1][i] for i in range(3)]


def inverse(a):
    rotation = [list(column) for column in zip(*a[0])]
    return rotation, [-sum(row[k] * a[1][k] for k in range(3)) for row in rotation]


def urdf(pose):
    """A pose as in the <origin> of a joint. The angles are the same for static_transform_publisher."""
    (r, t), flat = pose, math.hypot(pose[0][0][0], pose[0][1][0])
    if flat > 1e-6:
        angles = math.atan2(r[2][1], r[2][2]), math.atan2(-r[2][0], flat), math.atan2(r[1][0], r[0][0])
    else:  # straight up or down: roll and yaw are the same turn
        angles = math.atan2(-r[1][2], r[1][1]), math.atan2(-r[2][0], flat), 0.0
    numbers = [" ".join(f"{round(x, 4) + 0.0:.4f}" for x in values) for values in (t, angles)]
    return f'xyz="{numbers[0]}" rpy="{numbers[1]}"'


def pitched(pose, down):
    """The pose of an optical frame turned down (rad) about its own place."""
    ahead = pose[0][0][2], pose[0][1][2]
    flat = math.hypot(*ahead)
    x, y = -ahead[1] / flat, ahead[0] / flat  # the axis, to its left
    c, s = math.cos(down), math.sin(down)
    turn = [[c + x * x * (1 - c), x * y * (1 - c), y * s], [x * y * (1 - c), c + y * y * (1 - c), -x * s], [-y * s, x * s, c]]
    return product((turn, [0.0, 0.0, 0.0]), pose)[0], pose[1]


def joints_for(c, wanted, base_frame):
    """[(parent, child, pose)]: each brings the camera to the pose `wanted` in the base frame if it alone is changed."""
    frame = c.info.header.frame_id
    joints = c.joints or [(base_frame, frame, *c.transform)]
    found = []
    for i, (parent, child, rotation, _) in enumerate(joints):
        # From the camera's body to its optical frame: nobody measures that.
        fixed = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        if i and i == len(joints) - 1 and all(abs(rotation[k][j] - fixed[k][j]) < 0.01 for k in range(3) for j in range(3)):
            continue
        before = after = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0])
        for joint in joints[:i]:
            before = product(before, joint[2:])
        for joint in joints[i + 1:]:
            after = product(after, joint[2:])
        found.append((parent, child, product(product(inverse(before), wanted), inverse(after))))
    return found


def correction(seen, name, what, text):
    """What to put into TF so that the tracker's `text` on the height or the pitch comes out right, or ""."""
    c = next((c for c in seen.cameras if c.name == name and c.info is not None and c.transform), None)
    if c is None:
        return ""
    rotation, translation = c.transform
    if what == "camera_height" and (value := re.match(r"(\d+\.\d+) m above the ground", text)):
        wanted = rotation, [*translation[:2], float(value[1]) + seen.ground_z]
        hint = "If a ruler agrees, and the people do not stand on a pavement, this puts it right"
    elif what == "camera_pitch" and math.hypot(rotation[0][2], rotation[1][2]) > 0.1 and (
            value := re.match(r"(\d+\.\d+) rad further (down|up) ", text)):
        wanted = pitched(c.transform, float(value[1]) * (1 if value[2] == "down" else -1))
        hint = "If the height is right by a ruler and the ground is flat, this puts it right"
    else:
        return ""
    joints = joints_for(c, wanted, seen.base_frame)
    lines = [f"{parent} -> {child}: {urdf(pose)}" for parent, child, pose in joints]
    hint += " (change only one of them, the one that you measured)" if len(lines) > 1 else ""
    return "".join(f"\n        {line}" for line in (hint + ". Then check again:", *lines))


def of_camera(seen, c):
    """The calibration and the place of a camera."""
    if c.info is None:
        yield CHECK, c.topic, ("nothing arrives, though somebody publishes it: does the camera send images, and does `ros2 topic "
                               "echo` show it? If it does, compare the QoS with `ros2 topic info -v`" if c.publishers else "nobody publishes it: is the camera running, and the "
                               "launch argument `camera_info` right?")
        return
    try:
        camera.Camera(c.info, seen.rectified)
    except ValueError as error:
        yield CHECK, c.topic, str(error)
    else:
        yield OK, c.topic, f"{c.info.width}x{c.info.height}, frame {c.info.header.frame_id}"
    item = f"place of {c.info.header.frame_id or 'the camera'}"
    if c.transform is None:
        yield CHECK, item, f"no transform to {seen.base_frame}: {c.transform_error or 'publish it, for example from the URDF'}"
        return
    rotation, translation = c.transform
    height = translation[2] - seen.ground_z
    text = f"{height:.2f} m above the ground by TF and ground_z ({seen.ground_z:g})"
    if -rotation[2][1] < MIN_UPRIGHT:
        yield CHECK, item, (f"by TF, down in the image is not down in {seen.base_frame}. Is {c.info.header.frame_id} the optical frame "
                            "(z ahead, x right, y down), and the camera upright?")
    elif height <= 0.05:
        yield CHECK, item, text + f": correct TF, or set ground_z to the height of the ground in {seen.base_frame}"
    else:
        yield OK, item, text + ". Compare it with a ruler"


def of_boxes(seen, b):
    """The rate, the delay and the people of a detector."""
    if not b.ages:
        text = "no boxes arrive"
        silent = [name for name, publishers, _ in b.images if not publishers]
        if not b.publishers:
            text = "nobody publishes it: is the detector running?"
        elif silent:
            text += f": nobody publishes {' or '.join(silent)}. Is the launch argument `image` right?"
        elif b.images:
            text += ", though there are images: see the log of the detector"
        yield CHECK, b.topic, text
        return
    if b.silent > MAX_SILENT_S:
        yield CHECK, b.topic, f"nothing for the last {b.silent:.0f} s: did the camera or the detector stop?"
        return
    rate = len(b.ages) / seen.seconds
    text = f"{rate:.1f} images a second"
    if rate < MIN_RATE:
        lossy = any(best_effort for _, _, best_effort in b.images)
        text += (f", fewer than {MIN_RATE:.0f}: does the camera send more? Then the detector is too slow (a smaller network, more threads)"
                 + (", or images are lost: they are published as best effort" if lossy else ""))
    yield CHECK if rate < MIN_RATE else OK, b.topic, text
    age = median(b.ages)
    text = f"{1e3 * age:.0f} ms after the time stamp of their image"
    if age > (seen.max_age or math.inf):
        yield CHECK, "delay of the boxes", text + (
            ": too old for Nav2. Does the camera stamp the images when it takes them, with the clock of this computer? Is the detector too slow?")
    elif age < -MAX_AHEAD_S:
        yield CHECK, "delay of the boxes", text + ": the stamps are ahead of this computer's clock. Synchronise the clocks"
    else:
        yield OK, "delay of the boxes", text
    if b.looks:
        yield CHECK if b.looks[0] else OK, "image", b.looks[1] if b.looks[0] else "neither dark, covered, blurred nor frozen"


def of_two(seen, what, left, right):
    """The same as `values_of` for two cameras, which the tracker has in its own order."""
    return values_of(seen, what, f"{left} / {right}") or values_of(seen, what, f"{right} / {left}")


def wrong_height(seen, name):
    """Whether the height is wrong, or may be."""
    found = values_of(seen, "camera_height", name)
    return found is not None and (found[1] or found[0].endswith(SUSPECTED))


def of_people(seen, b):
    """What the engine makes of the boxes of a camera."""
    lost = values_of(seen, "camera_no_position", b.name)
    if lost:
        yield CHECK, "people", lost[0]
    elif not b.boxes:
        yield UNSURE, "people", "nobody was seen: let somebody walk in front of the camera"
    elif b.boxes < MIN_BOXES:
        yield UNSURE, "people", f"only {b.boxes} boxes"
    else:
        yield OK, "people", f"{b.boxes} boxes"
    for what in ("camera_height", "camera_pitch"):
        found = values_of(seen, what, b.name)
        if what == "camera_pitch" and wrong_height(seen, b.name):
            yield UNSURE, what, "correct the height first"
        elif found:
            text = found[0] + correction(seen, b.name, what, found[0]) if found[1] else found[0]
            yield CHECK if found[1] else UNSURE if found[0].endswith(SUSPECTED) else OK, what, text
        else:
            yield UNSURE, what, PEOPLE_HINT


def of_tracks(seen):
    """The robot's pose, the tracks and what else the tracker says."""
    said = Counter(piece for message, _ in seen.diagnostics for piece in set(pieces(message)))
    if any(text.startswith("no transform to ") for text in said):
        yield CHECK, "pose of the robot", (f"no transform from {seen.base_frame} to {seen.tracking_frame} at the time of the images: is the "
                                           "odometry running, and its clock the same as the camera's?")
    elif seen.track_ages:
        yield OK, "pose of the robot", f"{seen.base_frame} in {seen.tracking_frame} is known for the images"
    if seen.track_ages:
        age = median(seen.track_ages)
        text = f"up to {seen.most_tracks} people at once, {1e3 * age:.0f} ms after the time stamp of the image"
        # What the tracker said last: the first may still come from the start.
        slow = next((values["max_age_needed_s"] for message, values in seen.diagnostics[-1:]
                     if "max_age has to be" in message and "max_age_needed_s" in values), None)
        if slow:
            yield CHECK, "tracks", text + (f", but older until the next ones come: set max_age of the Nav2 layer, and of the tracker, to {slow} s, "
                                           "or take a faster detector")
        elif age > (seen.max_age or math.inf):
            yield CHECK, "tracks", text + f": the Nav2 layer takes them for lost beyond {1e3 * seen.max_age:.0f} ms"
        elif not seen.most_tracks and any(b.boxes >= MIN_BOXES for b in seen.boxes):
            yield CHECK, "tracks", "nobody, though there are boxes: were they farther than 25 m away, or never seen twice?"
        else:
            yield OK, "tracks", text
    # What follows from wrong positions, and from time stamps that are off while the robot turns.
    follows = (("position_std",) if any(text.startswith("camera_") for text in said) else ()) + (
        ("heading_error",) if "camera_time_offset" in said else ())
    for left, right in combinations([b.name for b in seen.boxes], 2):
        found = of_two(seen, "camera_yaw", left, right)
        pending = of_two(seen, "camera_yaw_pending", left, right)
        agree, needed = map(int, re.findall(r"\d+", pending[0])) if pending else (0, 8)
        what = f"camera_yaw {left} / {right}"
        if wrong_height(seen, left) or wrong_height(seen, right):
            yield UNSURE, what, "correct the height first"
        elif found:
            yield CHECK if found[1] else OK, what, found[0]
        elif 2 * agree >= needed:
            yield UNSURE, what, (f"not sure yet: {agree} people agree, {needed} are needed. Walk through where both images overlap, again and "
                                 "again and not side by side; whoever was out of both for more than 3 s counts again")
        else:
            yield NOTE, what, (f"not compared: only {agree} of the {needed} people needed were seen by both at once" if agree else
                               "not compared: nobody was seen by both at once") + (
                ". If nobody walked where the images overlap, do so; if they do not overlap by a whole person, they cannot be compared")
        # Known only if the robot has turned: nothing is missing without it.
        found = of_two(seen, "camera_time_offset", left, right)
        if found:
            yield CHECK if found[1] else OK, f"camera_time_offset {left} / {right}", found[0]
    known = re.compile(r"camera_(height|pitch|yaw|time_offset|no_position)$|no tracking output yet$|high_latency$|no transform |tracks .* old when published$|tracks get .* max_age has to be .*$|"
                       r"(.*: )?(no camera_info$|no transform |no detections for )")
    for text, count in said.items():
        if count >= max(2, OFTEN * len(seen.diagnostics)) and not known.match(text) and not (
                text.startswith(follows)):
            yield CHECK, TRACKER_SAYS, f"{text}, in {count} of {len(seen.diagnostics)} s: see docs/operations.md"


def verdicts(seen):
    """[(OK, UNSURE, CHECK or NOTE, what, text)]. With several cameras, `what` begins with the name."""
    found = []
    for name in dict.fromkeys(x.name for x in (*seen.cameras, *seen.boxes)):
        of_this = [v for c in seen.cameras if c.name == name for v in of_camera(seen, c)]
        for b in seen.boxes:
            if b.name == name:
                of_this += [*of_boxes(seen, b), *of_people(seen, b)]
        found += [(state, f"{name}: {what}" if name else what, text) for state, what, text in of_this]
    if not seen.diagnostics:
        found.append((CHECK, "/diagnostics", "nothing from the tracker: see its log"))
    found.extend(of_tracks(seen))
    return found


def is_enough(found, compared):
    """Whether to stop listening. compared: do not wait any longer for people whom two cameras see at once."""
    states = {state for state, _, _ in found}
    if any(state == CHECK and what != TRACKER_SAYS for state, what, _ in found):
        return True
    # What the tracker says may follow from two cameras turned against each other: wait for that.
    if any(state == UNSURE and what.startswith("camera_yaw ") for state, what, _ in found):
        return False
    return (compared or NOTE not in states) and (CHECK in states or UNSURE not in states)


def report(found):
    """The text and the exit code: 0 all is well, 1 something to correct, 2 something not known yet."""
    lines = [f"{state:<6}  {what}: {text}" for state, what, text in found]
    states = Counter(state for state, _, _ in found)
    if states[CHECK]:
        end, code = f"{states[CHECK]} to check. Correct the first one first: those below may follow from it.", 1
    elif states[UNSURE]:
        end, code = "Nothing wrong was found, but not everything could be judged.", 2
    else:
        end, code = "All is well, apart from what the NOTE says could not be compared." if states[NOTE] else "All is well.", 0
    return "\n".join([*lines, "", end]), code
