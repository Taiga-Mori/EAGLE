"""Realtime gaze server: camera frames in, gaze targets out, with a browser monitor.

Start it with ``eaglegaze-realtime`` (see :mod:`eaglegaze.realtime.server`), or use
:class:`~eaglegaze.realtime.engine.RealtimeGazeEngine` directly, one frame at a time.
"""
from .engine import EngineConfig, RealtimeGazeEngine, describe_target

__all__ = ["EngineConfig", "RealtimeGazeEngine", "describe_target"]
