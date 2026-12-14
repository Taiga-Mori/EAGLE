"""EAGLE gaze analysis package."""
__version__ = "0.2.2"

import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

__all__ = ["EAGLE"]


def __getattr__(name):
    if name == "EAGLE":
        from .pipeline import EAGLE
        return EAGLE
    raise AttributeError(name)
