"""The message with the tracks."""

from derived_object_msgs.msg import ObjectWithCovariance, ObjectWithCovarianceArray

from robot_perception_ros import convert


def values(track_id, track):
    """(classification, (id, position, its covariance, velocity, its
    covariance)) for `Objects`, the values all in one tuple."""
    a, b, c = track["position_covariance"]
    d, e, f = track["velocity_covariance"]
    return track["classification"], (track_id, *track["position"], *a, *b, *c, *track["velocity"], *d, *e, *f)


class TrackObject:
    """The message of one track. Building the nested messages costs far more
    than filling them, so they are kept for the next scan."""

    def __init__(self):
        self.message = ObjectWithCovariance(detection_level=ObjectWithCovariance.OBJECT_TRACKED)
        pose, twist = self.message.pose, self.message.twist
        pose.covariance = twist.covariance = convert.COVARIANCE_36
        self.linear = ((pose.pose.position, pose.covariance, 1), (twist.twist.linear, twist.covariance, 13))

    def fill(self, header, classification, values):
        message = self.message
        message.header = header
        message.id = values[0]
        message.object_classified = classification != convert.CLASSIFICATION_UNKNOWN
        message.classification = classification
        for vector, covariance, at in self.linear:
            vector.x, vector.y, vector.z = values[at:at + 3]
            for row in range(3):
                covariance[6 * row:6 * row + 3] = values[at + 3 * row + 3:at + 3 * row + 6]
        return message


class Objects:
    """The tracks as `templates.ArrayWriter` needs them."""

    def __init__(self):
        self.tracks = []

    @staticmethod
    def array(header, messages):
        return ObjectWithCovarianceArray(header=header, objects=messages)

    def messages(self, slot, header, classification, values):
        while len(self.tracks) <= slot:
            self.tracks.append(TrackObject())
        return [self.tracks[slot].fill(header, classification, values)]

    @staticmethod
    def codes(classification):
        return ["i", *"d" * 24]

    @staticmethod
    def before(header):
        # All tracks have the same length.
        return [[], [ObjectWithCovariance(header=header)]]
