"""The blind direction that holds the tracks back, for whoever has to start again under the cover. No ROS in here."""

import json
import math
import os
import threading
import time
from pathlib import Path

MAX_AGE_S = 60.0  # older ones are not used: who knows what has happened since


class BlindDirection:
    """Kept for the next engine, and with a `path` also for the next node on this computer."""

    def __init__(self, path=""):
        self.path, self.degrees = Path(path) if path else None, None
        self.problem = None  # why the file is no help
        self.lock = threading.RLock()  # the engine's thread and the node's
        if self.path and self.path.exists():
            try:
                kept = json.loads(self.path.read_text())
                degrees, age = float(kept["degrees"]), time.monotonic() - float(kept["time"])
                if math.isfinite(degrees) and 0.0 <= age <= MAX_AGE_S:
                    self.degrees = degrees
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.problem = f"{self.path}: {error!r}"

    def set(self, degrees):
        """degrees: as the engine reports it, None if it sees all around."""
        with self.lock:
            if degrees != self.degrees:
                self.degrees = degrees
                self.save()

    def save(self):
        """Also now and then while it lasts, as it gets old."""
        if self.path is None:
            return
        with self.lock:
            self._write()

    def _write(self):
        try:
            if self.degrees is None:
                self.path.unlink(missing_ok=True)
            else:
                # Whoever is killed meanwhile leaves the old file, not half of one.
                new = self.path.with_name(self.path.name + ".new")
                new.write_text(json.dumps({"degrees": self.degrees, "time": time.monotonic()}))
                os.replace(new, self.path)
            self.problem = None
        except OSError as error:
            self.problem = f"{self.path}: {error!r}"

    def engine_args(self):
        return [] if self.degrees is None else ["--health-blind-sector-start-deg", str(self.degrees)]
