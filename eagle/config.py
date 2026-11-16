import os
import subprocess
import shutil
from pathlib import Path
from typing import Any

import cv2
import yaml

from .constants import (
    COCO_OBJECT_CLASSES,
    DEFAULT_GAZE_DETECTION_BACKEND,
    DEFAULT_HEAD_POSE_DETECTION_BACKEND,
    DEFAULT_OBJECT_DETECTION_BACKEND,
    DEFAULT_PERSON_DETECTION_BACKEND,
    FACE_DETECTION_BACKENDS,
    GAZE_POINT_METHODS,
    GAZE_DETECTION_BACKENDS,
    HEAD_POSE_DETECTION_BACKENDS,
    IMAGE_EXTENSIONS,
    OBJECT_DETECTION_BACKENDS,
    PERSON_DETECTION_BACKENDS,
    VIDEO_EXTENSIONS,
    VISUALIZATION_MODES,
)
from .ffmpeg import ffmpeg_executable
from .types import AppPaths, MediaContext, PipelineConfig


class DeviceManager:
    """Select the inference device and expose supported options."""

    def __init__(self) -> None:
        import torch

        self.device_options: list[str] = []
        self.device_warnings: list[str] = []
        if torch.cuda.is_available():
            cuda_count = int(torch.cuda.device_count())
            self.default_device = "cuda:0"
            self.device_options.extend([f"cuda:{idx}" for idx in range(cuda_count)])
        elif torch.backends.mps.is_available():
            self.default_device = "mps"
            self.device_options.append("mps")
        else:
            self.default_device = "cpu"
        self.device_options.append("cpu")

    def resolve(self, requested_device: str | None) -> str:
        device = requested_device or self.default_device
        if device not in self.device_options:
            raise ValueError(f"Unsupported device '{device}'. Available devices: {', '.join(self.device_options)}")
        return device


class ConfigManager:
    """Normalize config inputs and prepare runtime files."""

    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths

    def build_config(
        self,
        input_path: Path | str,
        output_dir: Path | str,
        person_target_fps: float | None,
        object_target_fps: float | None,
        face_target_fps: float | None,
        gaze_target_fps: float | None,
        head_pose_target_fps: float | None,
        person_det_thresh: float,
        object_det_thresh: float,
        face_det_thresh: float,
        gaze_det_thresh: float,
        device: str,
        person_detection_backend: str,
        object_detection_backend: str,
        face_detection_backend: str,
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        updates: dict[str, Any] | None,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_point_method: str,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        face_fallback_min_size_scale: float,
        person_smoothing_window: int,
        person_max_switch_gap: int,
        person_track_postprocess: bool,
        person_duplicate_iou: float,
        person_stitch_max_gap_sec: float,
        person_min_duration_ratio: float,
        object_smoothing_window: int,
        face_smoothing_window: int,
        gaze_point_smoothing_sec: float,
        gaze_half_precision: bool,
        render_video: bool,
        render_estimated_frames_only: bool,
        selected_object_classes: list[str] | None,
        reuse_cached_persons: bool,
        reuse_cached_objects: bool,
        reuse_cached_faces: bool,
        reuse_cached_gaze: bool,
    ) -> PipelineConfig:
        if visualization_mode not in VISUALIZATION_MODES:
            raise ValueError(f"visualization_mode must be one of {sorted(VISUALIZATION_MODES)}")
        if face_detection_backend not in FACE_DETECTION_BACKENDS:
            raise ValueError(f"face_detection_backend must be one of {sorted(FACE_DETECTION_BACKENDS)}")
        if person_detection_backend not in PERSON_DETECTION_BACKENDS:
            raise ValueError(f"person_detection_backend must be one of {sorted(PERSON_DETECTION_BACKENDS)}")
        if object_detection_backend not in OBJECT_DETECTION_BACKENDS:
            raise ValueError(f"object_detection_backend must be one of {sorted(OBJECT_DETECTION_BACKENDS)}")
        from .constants import discover_custom_gaze_models
        custom_gaze_models = discover_custom_gaze_models(self.paths.custom_gaze_models_dir)
        valid_gaze_backends = set(GAZE_DETECTION_BACKENDS) | set(custom_gaze_models.keys())
        if gaze_detection_backend not in valid_gaze_backends:
            raise ValueError(f"gaze_detection_backend must be one of {sorted(valid_gaze_backends)}")
        if head_pose_detection_backend not in HEAD_POSE_DETECTION_BACKENDS:
            raise ValueError(f"head_pose_detection_backend must be one of {sorted(HEAD_POSE_DETECTION_BACKENDS)}")
        if not 0.0 <= heatmap_alpha <= 1.0:
            raise ValueError("heatmap_alpha must be between 0.0 and 1.0")
        if gaze_point_method not in GAZE_POINT_METHODS:
            raise ValueError(f"gaze_point_method must be one of {sorted(GAZE_POINT_METHODS)}")
        if gaze_target_radius < 0:
            raise ValueError("gaze_target_radius must be greater than or equal to 0")
        if person_part_distance_scale <= 0:
            raise ValueError("person_part_distance_scale must be greater than 0")
        if not 0.0 <= person_part_min_conf <= 1.0:
            raise ValueError("person_part_min_conf must be between 0.0 and 1.0")
        if face_fallback_min_size_scale <= 0:
            raise ValueError("face_fallback_min_size_scale must be greater than 0")
        if person_smoothing_window < 1:
            raise ValueError("person_smoothing_window must be at least 1")
        if person_max_switch_gap < 0:
            raise ValueError("person_max_switch_gap must be greater than or equal to 0")
        if not 0.0 < person_duplicate_iou <= 1.0:
            raise ValueError("person_duplicate_iou must be in (0, 1]")
        if person_stitch_max_gap_sec < 0:
            raise ValueError("person_stitch_max_gap_sec must be non-negative")
        if not 0.0 <= person_min_duration_ratio <= 1.0:
            raise ValueError("person_min_duration_ratio must be between 0 and 1")
        if object_smoothing_window < 1:
            raise ValueError("object_smoothing_window must be at least 1")
        if face_smoothing_window < 1:
            raise ValueError("face_smoothing_window must be at least 1")
        if gaze_point_smoothing_sec < 0:
            raise ValueError("gaze_point_smoothing_sec must be non-negative")
        normalized_selected_classes = self.normalize_selected_object_classes(selected_object_classes)

        return PipelineConfig(
            media_path=Path(input_path),
            output_dir=Path(output_dir),
            person_target_fps=0.0 if person_target_fps is None else float(person_target_fps),
            object_target_fps=0.0 if object_target_fps is None else float(object_target_fps),
            face_target_fps=0.0 if face_target_fps is None else float(face_target_fps),
            gaze_target_fps=0.0 if gaze_target_fps is None else float(gaze_target_fps),
            head_pose_target_fps=0.0 if head_pose_target_fps is None else float(head_pose_target_fps),
            person_det_thresh=float(person_det_thresh),
            object_det_thresh=float(object_det_thresh),
            face_det_thresh=float(face_det_thresh),
            gaze_det_thresh=float(gaze_det_thresh),
            device=device,
            person_detection_backend=person_detection_backend or DEFAULT_PERSON_DETECTION_BACKEND,
            object_detection_backend=object_detection_backend or DEFAULT_OBJECT_DETECTION_BACKEND,
            gaze_detection_backend=gaze_detection_backend or DEFAULT_GAZE_DETECTION_BACKEND,
            head_pose_detection_backend=head_pose_detection_backend or DEFAULT_HEAD_POSE_DETECTION_BACKEND,
            tracker_updates=dict(updates or {}),
            media_type=self.detect_media_type(Path(input_path)),
            visualization_mode=visualization_mode,
            heatmap_alpha=float(heatmap_alpha),
            face_detection_backend=face_detection_backend,
            gaze_point_method=gaze_point_method,
            gaze_target_radius=int(gaze_target_radius),
            person_part_distance_scale=float(person_part_distance_scale),
            person_part_min_conf=float(person_part_min_conf),
            face_fallback_min_size_scale=float(face_fallback_min_size_scale),
            person_smoothing_window=int(person_smoothing_window),
            person_max_switch_gap=int(person_max_switch_gap),
            person_track_postprocess=bool(person_track_postprocess),
            person_duplicate_iou=float(person_duplicate_iou),
            person_stitch_max_gap_sec=float(person_stitch_max_gap_sec),
            person_min_duration_ratio=float(person_min_duration_ratio),
            object_smoothing_window=int(object_smoothing_window),
            face_smoothing_window=int(face_smoothing_window),
            gaze_point_smoothing_sec=float(gaze_point_smoothing_sec),
            gaze_half_precision=bool(gaze_half_precision),
            render_video=bool(render_video),
            render_estimated_frames_only=bool(render_estimated_frames_only),
            selected_object_classes=normalized_selected_classes,
            reuse_cached_persons=bool(reuse_cached_persons),
            reuse_cached_objects=bool(reuse_cached_objects),
            reuse_cached_faces=bool(reuse_cached_faces),
            reuse_cached_gaze=bool(reuse_cached_gaze),
        )

    def normalize_selected_object_classes(self, selected_object_classes: list[str] | None) -> list[str]:
        if not selected_object_classes:
            return list(COCO_OBJECT_CLASSES)

        seen: set[str] = set()
        normalized: list[str] = []
        invalid = sorted({cls_name for cls_name in selected_object_classes if cls_name not in COCO_OBJECT_CLASSES})
        if invalid:
            raise ValueError(f"Unsupported object classes: {', '.join(invalid)}")

        for cls_name in COCO_OBJECT_CLASSES:
            if cls_name in selected_object_classes and cls_name not in seen:
                normalized.append(cls_name)
                seen.add(cls_name)
        if not normalized:
            raise ValueError("Select at least one object class.")
        return normalized

    def detect_media_type(self, input_path: Path) -> str:
        suffix = input_path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            return "image"
        if suffix in VIDEO_EXTENSIONS:
            return "video"
        raise ValueError(f"Unsupported input type for {input_path}")

    def prepare_tracker_config(self, updates: dict[str, Any]) -> None:
        # Concurrent EAGLE processes share this file, so it is replaced atomically: a reader never sees it
        # half-written (which would make cached person tracks look stale).
        runtime_path = self.paths.botsort_runtime_path
        temp_path = runtime_path.with_name(f".{runtime_path.name}.{os.getpid()}.tmp")
        if updates:
            with self.paths.botsort_template_path.open("r", encoding="utf-8") as file:
                config = yaml.safe_load(file) or {}
            config.update(updates)
            with temp_path.open("w", encoding="utf-8") as file:
                yaml.safe_dump(config, file, sort_keys=False)
        else:
            shutil.copy(self.paths.botsort_template_path, temp_path)
        os.replace(temp_path, runtime_path)

    def build_media_context(self, config: PipelineConfig) -> MediaContext:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        media_path = config.media_path

        if config.media_type == "image":
            image = cv2.imread(str(media_path))
            if image is None:
                raise FileNotFoundError(f"Could not open image: {media_path}")
            total_frames = 1
            fps = 1.0
            person_target_fps = 1.0
            person_stride = 1
            person_frame_idx = [0]
            object_target_fps = 1.0
            object_stride = 1
            object_frame_idx = [0]
            face_target_fps = 1.0
            face_stride = 1
            face_frame_idx = [0]
            gaze_target_fps = 1.0
            gaze_stride = 1
            gaze_frame_idx = [0]
            head_pose_target_fps = 1.0
            head_pose_stride = 1
            head_pose_frame_idx = [0]
        else:
            if self.video_needs_progressive_normalization(media_path):
                media_path = self.normalize_video_for_opencv(media_path, config.output_dir)

            capture = cv2.VideoCapture(str(media_path))
            if not capture.isOpened():
                raise FileNotFoundError(f"Could not open video: {media_path}")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            metadata_total_frames = int(round(float(capture.get(cv2.CAP_PROP_FRAME_COUNT))))
            capture.release()
            total_frames = self.count_readable_frames(media_path)
            if total_frames <= 0 or fps <= 0:
                raise RuntimeError(f"Invalid video metadata for {media_path}")
            fps = self.resolve_effective_fps(fps, metadata_total_frames, total_frames, media_path)

            person_target_fps = config.person_target_fps or fps
            object_target_fps = config.object_target_fps or fps
            face_target_fps = config.face_target_fps or person_target_fps
            gaze_target_fps = config.gaze_target_fps or face_target_fps
            head_pose_target_fps = config.head_pose_target_fps or gaze_target_fps
            if person_target_fps <= 0:
                raise ValueError("person_target_fps must be greater than 0")
            if object_target_fps <= 0:
                raise ValueError("object_target_fps must be greater than 0")
            if face_target_fps <= 0:
                raise ValueError("face_target_fps must be greater than 0")
            if gaze_target_fps <= 0:
                raise ValueError("gaze_target_fps must be greater than 0")
            if head_pose_target_fps <= 0:
                raise ValueError("head_pose_target_fps must be greater than 0")

            person_stride = max(1, round(fps / person_target_fps))
            object_stride = max(1, round(fps / object_target_fps))
            face_stride = max(1, round(fps / face_target_fps))
            gaze_stride = max(1, round(fps / gaze_target_fps))
            head_pose_stride = max(1, round(fps / head_pose_target_fps))
            person_frame_idx = list(range(0, total_frames, person_stride))
            object_frame_idx = list(range(0, total_frames, object_stride))
            face_frame_idx = list(range(0, total_frames, face_stride))
            gaze_frame_idx = list(range(0, total_frames, gaze_stride))
            head_pose_frame_idx = list(range(0, total_frames, head_pose_stride))

        temp_dir = config.output_dir / "temp"
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        temp_dir.mkdir(parents=True, exist_ok=True)

        heatmap_dir = config.output_dir / "heatmaps"
        if heatmap_dir.exists():
            shutil.rmtree(heatmap_dir, ignore_errors=True)
        heatmap_dir.mkdir(parents=True, exist_ok=True)

        return MediaContext(
            media_path=media_path,
            media_type=config.media_type,
            output_dir=config.output_dir,
            temp_dir=temp_dir,
            persons_path=config.output_dir / "persons.csv",
            persons_raw_path=config.output_dir / "persons_raw.csv",
            persons_meta_path=config.output_dir / ".persons_meta.json",
            objects_path=config.output_dir / "objects.csv",
            objects_meta_path=config.output_dir / ".objects_meta.json",
            faces_path=config.output_dir / "faces.csv",
            faces_meta_path=config.output_dir / ".faces_meta.json",
            gaze_path=config.output_dir / "gaze.csv",
            gaze_heatmaps_path=config.output_dir / "gaze_heatmaps.npz",
            gaze_meta_path=config.output_dir / ".gaze_meta.json",
            annotation_path=config.output_dir / "annotation.csv",
            annotated_image_path=config.output_dir / "all_points.jpg",
            heatmap_dir=heatmap_dir,
            fps=fps,
            total_frames=total_frames,
            person_target_fps=person_target_fps,
            person_stride=person_stride,
            person_frame_idx=person_frame_idx,
            object_target_fps=object_target_fps,
            object_stride=object_stride,
            object_frame_idx=object_frame_idx,
            face_target_fps=face_target_fps,
            face_stride=face_stride,
            face_frame_idx=face_frame_idx,
            gaze_target_fps=gaze_target_fps,
            gaze_stride=gaze_stride,
            gaze_frame_idx=gaze_frame_idx,
            head_pose_target_fps=head_pose_target_fps,
            head_pose_stride=head_pose_stride,
            head_pose_frame_idx=head_pose_frame_idx,
        )

    def count_readable_frames(self, media_path: Path) -> int:
        """Count frames by reading until failure instead of trusting CAP_PROP_FRAME_COUNT."""

        capture = cv2.VideoCapture(str(media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {media_path}")

        total_frames = 0
        try:
            while True:
                ret, _ = capture.read()
                if not ret:
                    break
                total_frames += 1
        finally:
            capture.release()

        return total_frames

    def video_needs_progressive_normalization(self, media_path: Path) -> bool:
        ffmpeg_path = self._ffmpeg_executable()
        if ffmpeg_path is None:
            return False
        try:
            result = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-i", str(media_path)],
                check=False,
                capture_output=True,
                text=True,
            )
        except Exception:
            return False
        probe_text = f"{result.stdout}\n{result.stderr}".lower()
        interlaced_markers = (
            "top first",
            "bottom first",
            "field_order=tt",
            "field_order=bb",
            "field_order=tb",
            "field_order=bt",
        )
        return any(marker in probe_text for marker in interlaced_markers)

    def normalize_video_for_opencv(self, media_path: Path, output_dir: Path) -> Path:
        ffmpeg_path = self._ffmpeg_executable()
        if ffmpeg_path is None:
            print(
                f"Interlaced input was detected, but ffmpeg is not available. Continuing with original video: {media_path}",
                flush=True,
            )
            return media_path

        normalized_path = output_dir / ".eagle_progressive_input.mp4"
        if normalized_path.exists() and normalized_path.stat().st_mtime_ns >= media_path.stat().st_mtime_ns:
            print(f"Using existing progressive working video: {normalized_path}", flush=True)
            return normalized_path

        print(
            (
                "Interlaced input detected. Creating a progressive working video for reliable OpenCV processing...\n"
                f"  input: {media_path}\n"
                f"  output: {normalized_path}"
            ),
            flush=True,
        )
        command = [
            ffmpeg_path,
            "-y",
            "-i",
            str(media_path),
            "-vf",
            "yadif=mode=send_frame",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(normalized_path),
        ]
        try:
            subprocess.run(command, check=True)
        except Exception as exc:
            normalized_path.unlink(missing_ok=True)
            raise RuntimeError(
                "Failed to create a progressive working video for this interlaced input.\n"
                f"Command: {' '.join(command)}\n"
                f"Original error: {exc}"
            ) from exc
        return normalized_path

    def _ffmpeg_executable(self) -> str | None:
        try:
            return ffmpeg_executable(self.paths.ffmpeg_path)
        except RuntimeError as exc:
            print(exc, flush=True)
            return None

    def resolve_effective_fps(
        self,
        metadata_fps: float,
        metadata_total_frames: int,
        readable_total_frames: int,
        media_path: Path,
    ) -> float:
        if metadata_fps <= 0 or metadata_total_frames <= 0 or readable_total_frames <= 0:
            return metadata_fps
        mismatch_ratio = abs(metadata_total_frames - readable_total_frames) / float(metadata_total_frames)
        if mismatch_ratio < 0.05:
            return metadata_fps

        metadata_duration = metadata_total_frames / metadata_fps
        if metadata_duration <= 0:
            return metadata_fps
        effective_fps = readable_total_frames / metadata_duration
        if effective_fps <= 0:
            return metadata_fps
        print(
            (
                "Video metadata/readable-frame mismatch detected. "
                f"media={media_path}, "
                f"metadata_fps={metadata_fps:.6g}, "
                f"metadata_total_frames={metadata_total_frames}, "
                f"readable_total_frames={readable_total_frames}, "
                f"effective_fps={effective_fps:.6g}. "
                "Using effective_fps so annotation times and exported videos keep the source duration."
            ),
            flush=True,
        )
        return effective_fps
