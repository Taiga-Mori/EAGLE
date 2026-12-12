import os
import sys
from pathlib import Path

from .types import AppPaths


class PathManager:
    """Resolve working, cache, config, and binary paths."""

    def __init__(self) -> None:
        app_dir = Path.home() / ".EAGLE"
        app_dir.mkdir(exist_ok=True)
        custom_dir = app_dir / "custom"
        custom_dir.mkdir(exist_ok=True)
        custom_gaze_models_dir = custom_dir / "gaze"
        custom_person_models_dir = custom_dir / "person"
        custom_object_models_dir = custom_dir / "object"
        custom_face_models_dir = custom_dir / "face"
        custom_headpose_models_dir = custom_dir / "headpose"
        for model_dir in [custom_gaze_models_dir, custom_person_models_dir, custom_object_models_dir, custom_face_models_dir, custom_headpose_models_dir]:
            model_dir.mkdir(parents=True, exist_ok=True)
        torch_home = app_dir / "torch"
        torch_hub_dir = torch_home / "hub"
        torch_hub_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(sys, "_MEIPASS"):
            working_dir = Path(sys._MEIPASS)
        else:
            working_dir = Path(__file__).resolve().parent.parent

        # Versions 0.1.0–0.1.1 could save the executable directly at
        # ~/.EAGLE/ffmpeg when generating a video thumbnail. Keep using that
        # file on Unix. On Windows the old file has no .exe suffix, so use a
        # separate directory for the corrected executable instead.
        legacy_ffmpeg = app_dir / "ffmpeg"
        if legacy_ffmpeg.is_file():
            ffmpeg_path = (app_dir / "ffmpeg-bin" / "ffmpeg.exe"
                           if sys.platform.startswith("win") else legacy_ffmpeg)
        else:
            ffmpeg_path = legacy_ffmpeg / ("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")

        self.paths = AppPaths(
            working_dir=working_dir,
            app_dir=app_dir,
            yolo_path=app_dir / "yolo26x.pt",
            yolo_pose_path=app_dir / "yolo26x-pose.pt",
            mediapipe_face_detector_path=app_dir / "blaze_face_short_range.tflite",
            scrfd_face_detector_path=app_dir / "scrfd_10g_bnkps.onnx",
            l2cs_gaze_path=app_dir / "L2CSNet_gaze360.pkl",
            mobile_gaze_path=app_dir / "mobileone_s0.pt",
            torch_home=torch_home,
            torch_hub_dir=torch_hub_dir,
            botsort_template_path=Path(__file__).resolve().parent / "config" / "botsort.yaml",
            botsort_runtime_path=app_dir / "botsort_temp.yaml",
            ffmpeg_path=ffmpeg_path,
            custom_gaze_models_dir=custom_gaze_models_dir,
            custom_person_models_dir=custom_dir / "person",
            custom_object_models_dir=custom_dir / "object",
            custom_face_models_dir=custom_dir / "face",
            custom_headpose_models_dir=custom_dir / "headpose",
        )

    def get(self) -> AppPaths:
        return self.paths
