import json
import shutil
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .annotate import FrameAnnotator
from .body_parts import build_person_part_shapes
from .constants import (
    FACE_COLUMNS,
    FACE_CROP_HEAD_SCALE,
    FACE_CROP_SIZE,
    GAZE_BATCH_SIZE,
    GAZE_COLUMNS,
    HEAD_CROP_FACE_BACKENDS,
)
from .exporters import AnnotationExporter, PipedVideoWriter
from .gat_gaze import gaze_vector_to_yaw_pitch_deg, head_box_from_face_box, preprocess_head_crop
from .metacache import load_meta_snapshot, meta_snapshot_matches
from .models import ModelManager, retinaface_detect_batch
from .progress import update_progress
from .targets import resolve_gaze_target
from .temporal import GazePointResolver, GazeTemporalProcessor
from .types import FaceDetection, GazePoint, GazeRecord, MediaContext

# Bumped when cached heatmaps change meaning (version 2: no temporal smoothing of heatmaps or points;
# version 3: only the model's sampled heatmaps are stored, as one float16 stack).
GAZE_CACHE_VERSION = 3


class FaceGazeEstimator:
    """Estimate face and gaze results for sampled media frames."""

    def __init__(
        self,
        models: ModelManager,
        annotator: FrameAnnotator,
        temporal_processor: GazeTemporalProcessor,
        point_resolver: GazePointResolver | None = None,
        exporter: AnnotationExporter | None = None,
    ) -> None:
        self.models = models
        self.annotator = annotator
        self.temporal_processor = temporal_processor
        self.point_resolver = point_resolver or GazePointResolver()
        self.exporter = exporter

    @staticmethod
    def _offscreen_direction_label(estimate: dict[str, float | str] | str | None) -> str | None:
        if estimate is None:
            return None
        if isinstance(estimate, str):
            return estimate
        value = estimate.get("direction")
        return str(value) if value is not None else None

    @staticmethod
    def _offscreen_angle_tuple(estimate: dict[str, float | str] | str | None) -> tuple[float, float] | None:
        if estimate is None:
            return None
        if isinstance(estimate, str):
            return None
        yaw = estimate.get("yaw")
        pitch = estimate.get("pitch")
        if yaw is None or pitch is None:
            return None
        return float(yaw), float(pitch)

    def detect_faces(
        self,
        context: MediaContext,
        det_thresh: float,
        face_detection_backend: str,
        face_smoothing_window: int,
        face_fallback_min_size_scale: float,
        progress_bar=None,
    ) -> pd.DataFrame:
        self._update_progress(progress_bar, 0, 1, "Loading person/object detections...")
        object_df = self._load_scene_detections(context)
        self._update_progress(progress_bar, 1, 1, "Loading person/object detections...")
        face_records: list[dict] = []
        if object_df.empty:
            face_df = pd.DataFrame(columns=FACE_COLUMNS)
            face_df.to_csv(context.faces_path, index=False)
            self._save_faces_meta(
                context,
                object_df,
                face_detection_backend,
                face_smoothing_window,
                face_fallback_min_size_scale,
                det_thresh,
            )
            return face_df

        if context.media_type == "image":
            frame = cv2.imread(str(context.media_path))
            if frame is None:
                raise FileNotFoundError(f"Could not open image: {context.media_path}")
            frame_objects = object_df.to_dict(orient="records")
            face_map = self.detect_faces_for_frame(
                frame,
                frame_objects,
                det_thresh,
                face_detection_backend,
                face_fallback_min_size_scale,
            )
            face_records.extend(self._face_records_from_maps([0], {0: face_map}, object_df, {0: face_map}))
        else:
            raw_face_maps_by_frame: dict[int, dict[int, FaceDetection]] = {}
            self._collect_raw_faces_video(
                context,
                object_df,
                det_thresh,
                face_detection_backend,
                face_fallback_min_size_scale,
                raw_face_maps_by_frame,
                progress_bar,
            )
            self._update_progress(progress_bar, 0, 1, "Interpolating and smoothing faces...")
            face_maps_by_frame = self.temporal_processor.interpolate_faces(
                frame_indices=list(range(context.total_frames)),
                sampled_frame_indices=context.face_frame_idx,
                raw_face_maps_by_frame=raw_face_maps_by_frame,
                object_df=object_df,
                smoothing_window=face_smoothing_window,
            )
            self._update_progress(progress_bar, 1, 1, "Interpolating and smoothing faces...")
            face_records.extend(
                self._face_records_from_maps(
                    list(range(context.total_frames)),
                    face_maps_by_frame,
                    object_df,
                    raw_face_maps_by_frame,
                )
            )

        self._update_progress(progress_bar, 0, 1, "Saving faces.csv...")
        face_df = pd.DataFrame(face_records, columns=FACE_COLUMNS)
        face_df.to_csv(context.faces_path, index=False)
        self._save_faces_meta(
            context,
            object_df,
            face_detection_backend,
            face_smoothing_window,
            face_fallback_min_size_scale,
            det_thresh,
        )
        self._update_progress(progress_bar, 1, 1, "Saving faces.csv...")
        return face_df

    def estimate_gaze(
        self,
        context: MediaContext,
        device: str,
        det_thresh: float,
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_point_method: str,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        selected_object_classes: list[str],
        reuse_cached_gaze: bool = False,
        progress_bar=None,
        render_video: bool = True,
        render_estimated_frames_only: bool = True,
        gaze_point_smoothing_sec: float = 0.0,
        gaze_half_precision: bool = False,
    ) -> pd.DataFrame:
        self.models.gaze_half_precision = gaze_half_precision
        object_df = self._load_scene_detections(context)
        if not context.faces_path.exists():
            raise FileNotFoundError(f"Run face detection first: {context.faces_path}")
        face_df = self._normalize_face_df(pd.read_csv(context.faces_path))
        if object_df.empty or face_df.empty:
            gaze_df = pd.DataFrame(columns=GAZE_COLUMNS)
            gaze_df.to_csv(context.gaze_path, index=False)
            self._save_heatmap_cache(
                context,
                {},
                gaze_detection_backend,
                head_pose_detection_backend,
                gaze_point_method,
                det_thresh,
            )
            return gaze_df

        if reuse_cached_gaze:
            cached_result = self._load_cached_gaze(
                context,
                object_df,
                det_thresh,
                visualization_mode,
                heatmap_alpha,
                gaze_detection_backend,
                head_pose_detection_backend,
                gaze_target_radius,
                person_part_distance_scale,
                person_part_min_conf,
                gaze_point_method,
                selected_object_classes,
                progress_bar,
                render_video=render_video,
                render_estimated_frames_only=render_estimated_frames_only,
                gaze_point_smoothing_sec=gaze_point_smoothing_sec,
            )
            if cached_result is not None:
                return cached_result

        if progress_bar is not None:
            progress_bar.progress(0.0, text="Loading gaze and head-pose models...")
        self.models.load(
            device,
            gaze_detection_backend=gaze_detection_backend,
            head_pose_detection_backend=head_pose_detection_backend,
            gaze_half_precision=gaze_half_precision,
            stage="gaze",
        )

        records: list[dict] = []
        face_maps_by_frame = self._face_maps_from_face_df(face_df)
        if context.media_type == "image":
            sampled_gaze_maps = self._estimate_image_from_faces(
                context=context,
                object_df=object_df,
                face_map=face_maps_by_frame.get(0, {}),
                device=device,
                det_thresh=det_thresh,
                visualization_mode=visualization_mode,
                heatmap_alpha=heatmap_alpha,
                gaze_detection_backend=gaze_detection_backend,
                head_pose_detection_backend=head_pose_detection_backend,
                gaze_point_method=gaze_point_method,
                gaze_target_radius=gaze_target_radius,
                person_part_distance_scale=person_part_distance_scale,
                person_part_min_conf=person_part_min_conf,
                records=records,
                selected_object_classes=selected_object_classes,
                progress_bar=progress_bar,
            )
        else:
            sampled_gaze_maps = self._estimate_video_from_faces(
                context=context,
                object_df=object_df,
                face_maps_by_frame=face_maps_by_frame,
                device=device,
                det_thresh=det_thresh,
                visualization_mode=visualization_mode,
                heatmap_alpha=heatmap_alpha,
                head_pose_detection_backend=head_pose_detection_backend,
                gaze_point_method=gaze_point_method,
                gaze_target_radius=gaze_target_radius,
                person_part_distance_scale=person_part_distance_scale,
                person_part_min_conf=person_part_min_conf,
                records=records,
                selected_object_classes=selected_object_classes,
                progress_bar=progress_bar,
                render_video=render_video,
                render_estimated_frames_only=render_estimated_frames_only,
                gaze_point_smoothing_sec=gaze_point_smoothing_sec,
            )

        self._update_progress(progress_bar, 0, 1, "Saving gaze outputs...")
        gaze_df = pd.DataFrame(records, columns=GAZE_COLUMNS)
        gaze_df.to_csv(context.gaze_path, index=False)
        self._save_heatmap_cache(
            context,
            sampled_gaze_maps,
            gaze_detection_backend,
            head_pose_detection_backend,
            gaze_point_method,
            det_thresh,
        )
        self._update_progress(progress_bar, 1, 1, "Saving gaze outputs...")
        return gaze_df

    def _estimate_image_from_faces(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_map: dict[int, FaceDetection],
        device: str,
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        gaze_point_method: str,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        records: list[dict],
        selected_object_classes: list[str],
        progress_bar=None,
    ) -> dict[int, dict[int, GazePoint]]:
        frame = cv2.imread(str(context.media_path))
        if frame is None:
            raise FileNotFoundError(f"Could not open image: {context.media_path}")
        point_enabled = self._point_enabled(visualization_mode)
        heatmap_enabled = self._heatmap_enabled(visualization_mode)
        frame_objects = object_df.to_dict(orient="records")
        visible_objects = self._filter_visible_objects(frame_objects, selected_object_classes)
        gaze_map = self.detect_gazes(frame, face_map, device, gaze_point_method)
        offscreen_direction_map = self.detect_offscreen_directions(
            frame,
            face_map,
            gaze_map,
            det_thresh,
            device,
            head_pose_detection_backend,
        )
        if point_enabled:
            annotated_frame = frame.copy()
            for detection in visible_objects:
                track_id = str(detection["track_id"])
                face = face_map.get(track_id)
                gaze = gaze_map.get(track_id)
                offscreen_direction = self._offscreen_direction_label(offscreen_direction_map.get(track_id))
                offscreen_angles = self._offscreen_angle_tuple(offscreen_direction_map.get(track_id))
                annotated_frame = self.annotator.draw_object(annotated_frame, detection)
                if detection["cls"] == "person":
                    annotated_frame = self.annotator.draw_person_keypoints(
                        annotated_frame,
                        detection,
                        person_part_distance_scale,
                        person_part_min_conf,
                    )
                    annotated_frame = self.annotator.draw_face_and_gaze_point(
                        annotated_frame,
                        face,
                        gaze,
                        det_thresh,
                        gaze_target_radius,
                        offscreen_angles,
                    )
                    records.append(
                        asdict(
                            self.to_record(
                                0,
                                track_id,
                                face,
                                gaze,
                                offscreen_direction,
                                offscreen_angles,
                            )
                        )
                    )
                    target_label = self._target_label(
                        track_id,
                        gaze,
                        frame_objects,
                        face_map,
                        det_thresh,
                        gaze_target_radius,
                        person_part_distance_scale,
                        person_part_min_conf,
                        selected_object_classes,
                        offscreen_direction,
                    )
                    annotated_frame = self.annotator.draw_gaze_target_label(annotated_frame, track_id, face, target_label)
            cv2.imwrite(str(context.annotated_image_path), annotated_frame)
            cv2.imwrite(str(context.temp_dir / "0.jpg"), annotated_frame)
        if heatmap_enabled:
            self._ensure_person_heatmap_dirs(context, visible_objects)
            for detection in visible_objects:
                if detection["cls"] != "person":
                    continue
                track_id = str(detection["track_id"])
                face = face_map.get(track_id)
                gaze = gaze_map.get(track_id)
                if not point_enabled:
                    offscreen_direction = self._offscreen_direction_label(offscreen_direction_map.get(track_id))
                    offscreen_angles = self._offscreen_angle_tuple(offscreen_direction_map.get(track_id))
                    records.append(
                        asdict(self.to_record(0, track_id, face, gaze, offscreen_direction, offscreen_angles))
                    )
                person_frame = frame.copy()
                person_frame = self.annotator.draw_object(person_frame, detection)
                person_frame = self.annotator.draw_person_keypoints(
                    person_frame,
                    detection,
                    person_part_distance_scale,
                    person_part_min_conf,
                )
                person_frame = self.annotator.draw_face_and_heatmap(person_frame, face, gaze, det_thresh, heatmap_alpha)
                cv2.imwrite(str(self._person_heatmap_frame_path(context, track_id, 0)), person_frame)
        self._update_progress(progress_bar, 1, 1, "Estimating gaze...")
        return {0: gaze_map}

    def _estimate_video_from_faces(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        device: str,
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        head_pose_detection_backend: str,
        gaze_point_method: str,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        records: list[dict],
        selected_object_classes: list[str],
        progress_bar=None,
        render_video: bool = True,
        render_estimated_frames_only: bool = True,
        gaze_point_smoothing_sec: float = 0.0,
    ) -> dict[int, dict[int, GazePoint]]:
        sparse_gaze_by_frame: dict[int, dict[int, GazePoint]] = {}
        self._collect_sparse_gazes(
            context,
            device,
            gaze_point_method,
            face_maps_by_frame,
            sparse_gaze_by_frame,
            progress_bar,
        )
        self._update_progress(progress_bar, 0, 1, "Interpolating gaze...")
        dense_gaze_by_frame = self.temporal_processor.interpolate(
            frame_indices=list(range(context.total_frames)),
            face_maps_by_frame=face_maps_by_frame,
            sparse_gaze_by_frame=sparse_gaze_by_frame,
            point_method=gaze_point_method,
        )
        self.temporal_processor.smooth_points(dense_gaze_by_frame, gaze_point_smoothing_sec * context.fps)
        self._update_progress(progress_bar, 1, 1, "Interpolating gaze...")
        offscreen_estimates_by_frame = self._collect_offscreen_estimates_video(
            context,
            face_maps_by_frame,
            dense_gaze_by_frame,
            det_thresh,
            device,
            head_pose_detection_backend,
            progress_bar,
        )
        required_offscreen_frames = self._required_offscreen_frames_by_track(
            face_maps_by_frame,
            dense_gaze_by_frame,
            det_thresh,
        )
        self._update_progress(progress_bar, 0, 1, "Interpolating off-screen directions...")
        offscreen_directions_by_frame, offscreen_angles_by_frame = self._interpolate_offscreen_estimates(
            offscreen_estimates_by_frame,
            required_offscreen_frames,
        )
        missing_offscreen_frames = self._missing_offscreen_frames(
            required_offscreen_frames,
            offscreen_directions_by_frame,
        )
        if missing_offscreen_frames:
            fallback_estimates = self._collect_missing_offscreen_estimates_video(
                context,
                face_maps_by_frame,
                dense_gaze_by_frame,
                det_thresh,
                device,
                head_pose_detection_backend,
                missing_offscreen_frames,
            )
            self._merge_offscreen_estimates(offscreen_estimates_by_frame, fallback_estimates)
            offscreen_directions_by_frame, offscreen_angles_by_frame = self._interpolate_offscreen_estimates(
                offscreen_estimates_by_frame,
                required_offscreen_frames,
            )
        self._update_progress(progress_bar, 1, 1, "Interpolating off-screen directions...")
        self._render_video_outputs(
            context,
            object_df,
            face_maps_by_frame,
            sparse_gaze_by_frame,
            dense_gaze_by_frame,
            det_thresh,
            visualization_mode,
            heatmap_alpha,
            gaze_target_radius,
            person_part_distance_scale,
            person_part_min_conf,
            records,
            selected_object_classes,
            None,
            head_pose_detection_backend,
            offscreen_directions_by_frame,
            offscreen_angles_by_frame,
            progress_bar,
            render_video=render_video,
            render_estimated_frames_only=render_estimated_frames_only,
        )
        # Only the model's own heatmaps are cached; the frames in between are re-interpolated on load.
        return sparse_gaze_by_frame

    def _collect_offscreen_estimates_video(
        self,
        context: MediaContext,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
        det_thresh: float,
        device: str,
        head_pose_detection_backend: str,
        progress_bar=None,
    ) -> dict[int, dict[str, dict[str, float | str]]]:
        capture = cv2.VideoCapture(str(context.media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")

        estimates_by_frame: dict[int, dict[str, dict[str, float | str]]] = {}
        offscreen_frame_set = set(context.head_pose_frame_idx)
        expected_steps = max(1, len(context.head_pose_frame_idx))
        update_interval = max(1, expected_steps // 200)
        offscreen_step = 0
        try:
            for frame_idx in range(context.total_frames):
                ret, frame = capture.read()
                if not ret:
                    break
                if frame_idx not in offscreen_frame_set:
                    continue
                estimates = self.detect_offscreen_directions(
                    frame,
                    face_maps_by_frame.get(frame_idx, {}),
                    dense_gaze_by_frame.get(frame_idx, {}),
                    det_thresh,
                    device,
                    head_pose_detection_backend,
                )
                if estimates:
                    estimates_by_frame[frame_idx] = estimates
                offscreen_step += 1
                if offscreen_step == expected_steps or offscreen_step % update_interval == 0:
                    self._update_progress(
                        progress_bar,
                        offscreen_step,
                        expected_steps,
                        "Estimating off-screen directions...",
                    )
        finally:
            capture.release()
        return estimates_by_frame

    def _interpolate_offscreen_estimates(
        self,
        estimates_by_frame: dict[int, dict[str, dict[str, float | str]]],
        required_frames_by_track: dict[str, list[int]] | None = None,
    ) -> tuple[dict[int, dict[str, str]], dict[int, dict[str, tuple[float, float]]]]:
        directions_by_frame: dict[int, dict[str, str]] = {}
        angles_by_frame: dict[int, dict[str, tuple[float, float]]] = {}
        if not estimates_by_frame:
            return directions_by_frame, angles_by_frame

        rows: list[dict[str, float | str | int]] = []
        for frame_idx, frame_estimates in estimates_by_frame.items():
            for track_id, estimate in frame_estimates.items():
                yaw = estimate.get("yaw")
                pitch = estimate.get("pitch")
                if yaw is None or pitch is None:
                    continue
                rows.append(
                    {
                        "frame_idx": int(frame_idx),
                        "track_id": str(track_id),
                        "yaw": float(yaw),
                        "pitch": float(pitch),
                    }
                )

        if not rows:
            return directions_by_frame, angles_by_frame

        estimate_df = pd.DataFrame(rows).sort_values(["track_id", "frame_idx"])
        for track_id, group in estimate_df.groupby("track_id", sort=False):
            target_frames = sorted(set(required_frames_by_track.get(str(track_id), []))) if required_frames_by_track else []
            if target_frames:
                full_index = sorted(set(group["frame_idx"].astype(int)).union(target_frames))
                interpolated = (
                    group.set_index("frame_idx")[["yaw", "pitch"]]
                    .reindex(full_index)
                    .interpolate(method="index", limit_direction="both")
                    .ffill()
                    .bfill()
                    .loc[target_frames]
                    .reset_index()
                    .rename(columns={"index": "frame_idx"})
                )
                interpolated["track_id"] = str(track_id)
            else:
                interpolated = group.copy()
            for _, row in interpolated.iterrows():
                frame_idx = int(row["frame_idx"])
                yaw = float(row["yaw"])
                pitch = float(row["pitch"])
                directions_by_frame.setdefault(frame_idx, {})[str(track_id)] = self._direction_from_angles(yaw, pitch)
                angles_by_frame.setdefault(frame_idx, {})[str(track_id)] = (yaw, pitch)

        return directions_by_frame, angles_by_frame

    def _required_offscreen_frames_by_track(
        self,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
        det_thresh: float,
    ) -> dict[str, list[int]]:
        required: dict[str, list[int]] = {}
        for frame_idx, gaze_map in dense_gaze_by_frame.items():
            face_map = face_maps_by_frame.get(frame_idx, {})
            for track_id, gaze in gaze_map.items():
                if gaze is None or gaze.inout > det_thresh:
                    continue
                if face_map.get(track_id) is None and face_map.get(str(track_id)) is None:
                    continue
                required.setdefault(str(track_id), []).append(int(frame_idx))
        return {track_id: sorted(set(frame_indices)) for track_id, frame_indices in required.items()}

    def _missing_offscreen_frames(
        self,
        required_frames_by_track: dict[str, list[int]],
        directions_by_frame: dict[int, dict[str, str]],
    ) -> dict[int, set[str]]:
        missing: dict[int, set[str]] = {}
        for track_id, frame_indices in required_frames_by_track.items():
            for frame_idx in frame_indices:
                if track_id not in directions_by_frame.get(frame_idx, {}):
                    missing.setdefault(frame_idx, set()).add(track_id)
        return missing

    def _collect_missing_offscreen_estimates_video(
        self,
        context: MediaContext,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
        det_thresh: float,
        device: str,
        head_pose_detection_backend: str,
        missing_frames: dict[int, set[str]],
    ) -> dict[int, dict[str, dict[str, float | str]]]:
        capture = cv2.VideoCapture(str(context.media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")

        estimates_by_frame: dict[int, dict[str, dict[str, float | str]]] = {}
        missing_frame_set = set(missing_frames)
        try:
            for frame_idx in range(context.total_frames):
                ret, frame = capture.read()
                if not ret:
                    break
                if frame_idx not in missing_frame_set:
                    continue
                wanted_track_ids = missing_frames[frame_idx]
                face_map = {
                    track_id: face
                    for track_id, face in face_maps_by_frame.get(frame_idx, {}).items()
                    if str(track_id) in wanted_track_ids
                }
                gaze_map = {
                    track_id: gaze
                    for track_id, gaze in dense_gaze_by_frame.get(frame_idx, {}).items()
                    if str(track_id) in wanted_track_ids
                }
                estimates = self.detect_offscreen_directions(
                    frame,
                    face_map,
                    gaze_map,
                    det_thresh,
                    device,
                    head_pose_detection_backend,
                )
                if estimates:
                    estimates_by_frame[frame_idx] = estimates
        finally:
            capture.release()
        return estimates_by_frame

    def _merge_offscreen_estimates(
        self,
        base: dict[int, dict[str, dict[str, float | str]]],
        updates: dict[int, dict[str, dict[str, float | str]]],
    ) -> None:
        for frame_idx, frame_updates in updates.items():
            base.setdefault(frame_idx, {}).update(frame_updates)

    def _collect_raw_faces_video(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        det_thresh: float,
        face_detection_backend: str,
        face_fallback_min_size_scale: float,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        progress_bar=None,
    ) -> None:
        capture = cv2.VideoCapture(str(context.media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")

        face_frame_set = set(context.face_frame_idx)
        expected_steps = max(1, len(context.face_frame_idx))
        update_interval = max(1, expected_steps // 200)
        face_step = 0
        objects_by_frame = {
            int(frame_idx): group.to_dict(orient="records")
            for frame_idx, group in object_df.groupby("frame_idx", sort=False)
        }
        try:
            for frame_idx in range(context.total_frames):
                ret, frame = capture.read()
                if not ret:
                    break
                if frame_idx not in face_frame_set:
                    continue

                face_map = self.detect_faces_for_frame(
                    frame,
                    objects_by_frame.get(frame_idx, []),
                    det_thresh,
                    face_detection_backend,
                    face_fallback_min_size_scale,
                )
                face_maps_by_frame[frame_idx] = face_map
                face_step += 1
                if face_step == expected_steps or face_step % update_interval == 0:
                    self._update_progress(progress_bar, face_step, expected_steps, "Detecting faces...")
        finally:
            capture.release()

    def _collect_sparse_gazes(
        self,
        context: MediaContext,
        device: str,
        gaze_point_method: str,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        sparse_gaze_by_frame: dict[int, dict[int, GazePoint]],
        progress_bar=None,
    ) -> None:
        capture = cv2.VideoCapture(str(context.media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")

        gaze_frame_set = set(context.gaze_frame_idx)
        expected_steps = max(1, len(context.gaze_frame_idx))
        gaze_step = 0
        batch: list[tuple[int, np.ndarray, dict[int, FaceDetection]]] = []

        def flush() -> None:
            nonlocal gaze_step
            gaze_maps = self.detect_gazes_batch(
                [frame for _, frame, _ in batch],
                [face_map for _, _, face_map in batch],
                device,
                gaze_point_method,
            )
            for (frame_idx, _, _), gaze_map in zip(batch, gaze_maps):
                sparse_gaze_by_frame[frame_idx] = gaze_map
            gaze_step += len(batch)
            batch.clear()
            self._update_progress(progress_bar, gaze_step, expected_steps, "Estimating gaze...")

        try:
            for frame_idx in range(context.total_frames):
                ret, frame = capture.read()
                if not ret:
                    break
                if frame_idx not in gaze_frame_set:
                    continue
                batch.append((frame_idx, frame, face_maps_by_frame.get(frame_idx, {})))
                if len(batch) == GAZE_BATCH_SIZE:
                    flush()
            if batch:
                flush()
        finally:
            capture.release()

    def _render_video_outputs(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        sparse_gaze_by_frame: dict[int, dict[int, GazePoint]],
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        records: list[dict],
        selected_object_classes: list[str],
        device: str | None = None,
        head_pose_detection_backend: str = "l2cs",
        offscreen_directions_by_frame: dict[int, dict[str, str]] | None = None,
        offscreen_angles_by_frame: dict[int, dict[str, tuple[float, float]]] | None = None,
        progress_bar=None,
        render_video: bool = True,
        render_estimated_frames_only: bool = True,
    ) -> None:
        """Write the per-frame gaze records and, when render_video is set, stream the annotated videos."""
        point_enabled = render_video and self._point_enabled(visualization_mode)
        heatmap_enabled = render_video and self._heatmap_enabled(visualization_mode)
        # Without rendering, frames are only needed to estimate off-screen directions on the fly.
        read_frames = render_video or (offscreen_directions_by_frame is None and device is not None)
        render_capture = cv2.VideoCapture(str(context.media_path)) if read_frames else None
        if render_capture is not None and not render_capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")
        progress_label = "Rendering outputs..." if render_video else "Collecting gaze outputs..."
        expected_steps = max(1, context.total_frames)
        render_step = 0
        heatmap_track_ids: list[str] = []
        if heatmap_enabled:
            shutil.rmtree(context.heatmap_dir, ignore_errors=True)
            # Only people whose gaze was estimated get a heatmap video.
            heatmap_track_ids = sorted({str(track_id) for face_map in face_maps_by_frame.values() for track_id in face_map})
        objects_by_frame = {
            int(frame_idx): group.to_dict(orient="records")
            for frame_idx, group in object_df.groupby("frame_idx", sort=False)
        }
        point_writer: PipedVideoWriter | None = None
        heatmap_writers: dict[str, PipedVideoWriter] = {}
        writers: list[PipedVideoWriter] = []
        # By default the videos show only the frames on which gaze was estimated, at that rate (e.g. 10 fps),
        # so that every drawn gaze point is a model estimate rather than an interpolation; otherwise every
        # frame is drawn. The gaze records are written for every frame either way.
        rendered_frames = set(context.gaze_frame_idx) if render_estimated_frames_only else None
        render_fps = context.fps / context.gaze_stride if render_estimated_frames_only else context.fps

        try:
            for frame_idx in range(context.total_frames):
                frame = None
                if render_capture is not None:
                    ret, frame = render_capture.read()
                    if not ret:
                        break
                if frame_idx == 0 and render_video:
                    point_writer, heatmap_writers = self._open_render_writers(
                        context, frame, point_enabled, heatmap_track_ids, render_fps
                    )
                    writers = [writer for writer in [point_writer, *heatmap_writers.values()] if writer is not None]
                render_frame = rendered_frames is None or frame_idx in rendered_frames
                draw_point = point_enabled and render_frame
                draw_heatmap = heatmap_enabled and render_frame

                frame_objects = objects_by_frame.get(frame_idx, [])
                visible_objects = self._filter_visible_objects(frame_objects, selected_object_classes)
                face_map = face_maps_by_frame.get(frame_idx, {})
                gaze_map = dense_gaze_by_frame.get(frame_idx, {})
                if offscreen_directions_by_frame is not None:
                    offscreen_direction_map = offscreen_directions_by_frame.get(frame_idx, {})
                elif device is not None:
                    offscreen_direction_map = self.detect_offscreen_directions(
                        frame,
                        face_map,
                        gaze_map,
                        det_thresh,
                        device,
                        head_pose_detection_backend,
                    )
                else:
                    offscreen_direction_map = {}
                offscreen_angle_map = offscreen_angles_by_frame.get(frame_idx, {}) if offscreen_angles_by_frame else {}
                annotated_frame = frame.copy() if draw_point else None
                visible_person_detections: dict[str, dict] = {}

                for detection in visible_objects:
                    track_id = str(detection["track_id"])
                    face = face_map.get(track_id)
                    gaze = gaze_map.get(track_id)
                    offscreen_direction = self._offscreen_direction_label(offscreen_direction_map.get(track_id))
                    offscreen_angles = offscreen_angle_map.get(track_id) or self._offscreen_angle_tuple(
                        offscreen_direction_map.get(track_id)
                    )
                    if detection["cls"] == "person":
                        records.append(
                            asdict(
                                self.to_record(frame_idx, track_id, face, gaze, offscreen_direction, offscreen_angles)
                            )
                        )
                    if draw_point:
                        assert annotated_frame is not None
                        annotated_frame = self.annotator.draw_object(annotated_frame, detection)
                        if detection["cls"] == "person":
                            annotated_frame = self.annotator.draw_person_keypoints(
                                annotated_frame,
                                detection,
                                person_part_distance_scale,
                                person_part_min_conf,
                            )
                            annotated_frame = self.annotator.draw_face_and_gaze_point(
                                annotated_frame,
                                face,
                                gaze,
                                det_thresh,
                                gaze_target_radius,
                                offscreen_angles,
                            )
                        if detection["cls"] == "person":
                            target_label = self._target_label(
                                track_id,
                                gaze,
                                frame_objects,
                                face_map,
                                det_thresh,
                                gaze_target_radius,
                                person_part_distance_scale,
                                person_part_min_conf,
                                selected_object_classes,
                                offscreen_direction,
                            )
                            annotated_frame = self.annotator.draw_gaze_target_label(
                                annotated_frame,
                                track_id,
                                face,
                                target_label,
                            )
                    if draw_heatmap and detection["cls"] == "person":
                        visible_person_detections[track_id] = detection

                if draw_heatmap:
                    for track_id in heatmap_track_ids:
                        detection = visible_person_detections.get(track_id)
                        if detection is None:
                            heatmap_writers[track_id].write(frame)
                            continue
                        face = face_map.get(track_id)
                        gaze = gaze_map.get(track_id)
                        person_frame = frame.copy()
                        person_frame = self.annotator.draw_object(person_frame, detection)
                        person_frame = self.annotator.draw_person_keypoints(
                            person_frame,
                            detection,
                            person_part_distance_scale,
                            person_part_min_conf,
                        )
                        person_frame = self.annotator.draw_face_and_heatmap(
                            person_frame, face, gaze, det_thresh, heatmap_alpha
                        )
                        heatmap_writers[track_id].write(person_frame)

                if point_writer is not None and draw_point:
                    assert annotated_frame is not None
                    point_writer.write(annotated_frame)

                render_step += 1
                self._update_progress(progress_bar, render_step, expected_steps, progress_label)
            while writers:
                writers.pop().close()
        except BaseException:
            for writer in writers:
                writer.abort()
            raise
        finally:
            if render_capture is not None:
                render_capture.release()

    def _open_render_writers(
        self,
        context: MediaContext,
        frame: np.ndarray,
        point_enabled: bool,
        heatmap_track_ids: list[str],
        fps: float,
    ) -> tuple[PipedVideoWriter | None, dict[str, PipedVideoWriter]]:
        if self.exporter is None:
            raise RuntimeError("Rendering a video needs an AnnotationExporter.")
        height, width = frame.shape[:2]
        point_writer = None
        if point_enabled:
            point_writer = self.exporter.open_video_writer(
                self.exporter.point_video_path(context), width, height, fps, "creating the annotated point video"
            )
        # Heatmap videos use libx264: one hardware encoder session per person could exceed the GPU's session limit.
        heatmap_writers = {
            track_id: self.exporter.open_video_writer(
                self.exporter.heatmap_video_path(context, track_id),
                width,
                height,
                fps,
                f"creating the heatmap video for person_{track_id}",
                hardware=False,
            )
            for track_id in heatmap_track_ids
        }
        return point_writer, heatmap_writers

    def _load_cached_gaze(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        gaze_point_method: str,
        selected_object_classes: list[str],
        progress_bar=None,
        render_video: bool = True,
        render_estimated_frames_only: bool = True,
        gaze_point_smoothing_sec: float = 0.0,
    ) -> pd.DataFrame | None:
        if not context.gaze_path.exists() or not context.gaze_heatmaps_path.exists() or not context.gaze_meta_path.exists():
            return None
        try:
            gaze_df = pd.read_csv(context.gaze_path)
            face_df = self._load_face_df_for_cached_gaze(context, gaze_df)
            if face_df is None:
                return None
            with context.gaze_meta_path.open("r", encoding="utf-8") as file:
                gaze_meta = json.load(file)
        except Exception:
            return None
        if gaze_df.empty:
            return None
        if gaze_meta.get("media_path") != str(context.media_path.resolve()):
            return None
        if int(gaze_meta.get("media_mtime_ns", -1)) != context.media_path.stat().st_mtime_ns:
            return None
        if int(gaze_meta.get("gaze_cache_version", 1)) != GAZE_CACHE_VERSION:
            return None
        if int(gaze_meta.get("gaze_stride", -1)) != int(context.gaze_stride):
            return None
        if int(gaze_meta.get("head_pose_stride", -1)) != int(context.head_pose_stride):
            return None
        if abs(float(gaze_meta.get("det_thresh", -1.0)) - float(det_thresh)) > 1e-9:
            return None
        if str(gaze_meta.get("gaze_detection_backend", "")) != str(gaze_detection_backend):
            return None
        if bool(gaze_meta.get("gaze_half_precision", False)) != self._gaze_half_precision():
            return None
        if str(gaze_meta.get("head_pose_detection_backend", "")) != str(head_pose_detection_backend):
            return None
        if not meta_snapshot_matches(gaze_meta.get("faces_meta"), load_meta_snapshot(context.faces_meta_path)):
            return None

        cached_method = str(gaze_meta.get("gaze_point_method", ""))
        if cached_method != gaze_point_method:
            self._notify_skip(
                progress_bar,
                f"Skipping gaze estimation: reusing cached gaze_heatmaps.npz and recalculating gaze points with '{gaze_point_method}'.",
            )
        else:
            self._notify_skip(
                progress_bar,
                "Skipping gaze estimation: reusing cached gaze.csv and gaze_heatmaps.npz.",
            )

        frame_width, frame_height = self._resolve_media_size(context)
        dense_gaze_by_frame = self._load_heatmaps(context, face_df, frame_width, frame_height, gaze_point_method)
        if context.media_type == "video":
            self.temporal_processor.smooth_points(dense_gaze_by_frame, gaze_point_smoothing_sec * context.fps)
        gaze_df = self._rebuild_gaze_df_from_dense_heatmaps(gaze_df, dense_gaze_by_frame)
        gaze_df.to_csv(context.gaze_path, index=False)
        self._write_gaze_meta(
            context,
            gaze_detection_backend,
            head_pose_detection_backend,
            gaze_point_method,
            det_thresh,
        )
        if context.media_type == "image":
            self._render_cached_image(
                context,
                object_df,
                face_df,
                gaze_df,
                dense_gaze_by_frame.get(0, {}),
                det_thresh,
                visualization_mode,
                heatmap_alpha,
                gaze_target_radius,
                person_part_distance_scale,
                person_part_min_conf,
                selected_object_classes,
            )
        else:
            self._render_cached_video(
                context,
                object_df,
                face_df,
                gaze_df,
                dense_gaze_by_frame,
                det_thresh,
                visualization_mode,
                heatmap_alpha,
                gaze_target_radius,
                person_part_distance_scale,
                person_part_min_conf,
                selected_object_classes,
                progress_bar,
                render_video=render_video,
                render_estimated_frames_only=render_estimated_frames_only,
            )
        return gaze_df

    def _render_cached_image(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_df: pd.DataFrame,
        gaze_df: pd.DataFrame,
        gaze_map: dict[int, GazePoint],
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        selected_object_classes: list[str],
    ) -> None:
        frame = cv2.imread(str(context.media_path))
        if frame is None:
            raise FileNotFoundError(f"Could not open image: {context.media_path}")

        point_enabled = self._point_enabled(visualization_mode)
        heatmap_enabled = self._heatmap_enabled(visualization_mode)
        frame_objects = object_df.to_dict(orient="records")
        visible_objects = self._filter_visible_objects(frame_objects, selected_object_classes)
        face_map = self._face_map_from_face_df(face_df, 0)
        offscreen_direction_map = self._offscreen_direction_map_from_gaze_df(gaze_df, 0)
        offscreen_angle_map = self._offscreen_angle_map_from_gaze_df(gaze_df, 0)

        if point_enabled:
            annotated_frame = frame.copy()
            for detection in visible_objects:
                track_id = str(detection["track_id"])
                face = face_map.get(track_id)
                gaze = gaze_map.get(track_id)
                annotated_frame = self.annotator.draw_object(annotated_frame, detection)
                if detection["cls"] == "person":
                    annotated_frame = self.annotator.draw_person_keypoints(
                        annotated_frame,
                        detection,
                        person_part_distance_scale,
                        person_part_min_conf,
                    )
                    annotated_frame = self.annotator.draw_face_and_gaze_point(
                        annotated_frame,
                        face,
                        gaze,
                        det_thresh,
                        gaze_target_radius,
                        offscreen_angle_map.get(track_id),
                    )
                if detection["cls"] == "person":
                    target_label = self._target_label(
                        track_id,
                        gaze,
                        frame_objects,
                        face_map,
                        det_thresh,
                        gaze_target_radius,
                        person_part_distance_scale,
                        person_part_min_conf,
                        selected_object_classes,
                        offscreen_direction_map.get(track_id),
                    )
                    annotated_frame = self.annotator.draw_gaze_target_label(annotated_frame, track_id, face, target_label)
            cv2.imwrite(str(context.annotated_image_path), annotated_frame)
            cv2.imwrite(str(context.temp_dir / "0.jpg"), annotated_frame)

        if heatmap_enabled:
            self._ensure_person_heatmap_dirs(context, visible_objects)
            for detection in visible_objects:
                if detection["cls"] != "person":
                    continue
                track_id = str(detection["track_id"])
                face = face_map.get(track_id)
                gaze = gaze_map.get(track_id)
                person_frame = frame.copy()
                person_frame = self.annotator.draw_object(person_frame, detection)
                person_frame = self.annotator.draw_person_keypoints(
                    person_frame,
                    detection,
                    person_part_distance_scale,
                    person_part_min_conf,
                )
                person_frame = self.annotator.draw_face_and_heatmap(person_frame, face, gaze, det_thresh, heatmap_alpha)
                cv2.imwrite(str(self._person_heatmap_frame_path(context, track_id, 0)), person_frame)

    def _render_cached_video(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_df: pd.DataFrame,
        gaze_df: pd.DataFrame,
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
        det_thresh: float,
        visualization_mode: str,
        heatmap_alpha: float,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        selected_object_classes: list[str],
        progress_bar=None,
        render_video: bool = True,
        render_estimated_frames_only: bool = True,
    ) -> None:
        face_maps_by_frame = self._face_maps_from_face_df(face_df)
        offscreen_directions_by_frame = self._offscreen_directions_from_gaze_df(gaze_df)
        offscreen_angles_by_frame = self._offscreen_angles_from_gaze_df(gaze_df)
        self._render_video_outputs(
            context,
            object_df,
            face_maps_by_frame,
            {},
            dense_gaze_by_frame,
            det_thresh,
            visualization_mode,
            heatmap_alpha,
            gaze_target_radius,
            person_part_distance_scale,
            person_part_min_conf,
            [],
            selected_object_classes,
            None,
            "l2cs",
            offscreen_directions_by_frame,
            offscreen_angles_by_frame,
            progress_bar,
            render_video=render_video,
            render_estimated_frames_only=render_estimated_frames_only,
        )

    def _save_heatmap_cache(
        self,
        context: MediaContext,
        sampled_gaze_by_frame: dict[int, dict[int, GazePoint]],
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        gaze_point_method: str,
        det_thresh: float,
    ) -> None:
        entries = [
            (frame_idx, str(track_id), gaze)
            for frame_idx, gaze_map in sorted(sampled_gaze_by_frame.items())
            for track_id, gaze in gaze_map.items()
        ]
        heatmap_shape = entries[0][2].heatmap.shape if entries else (0, 0)
        # float16 keeps about three significant digits, far finer than the model's own precision.
        np.savez_compressed(
            context.gaze_heatmaps_path,
            frame_idx=np.array([frame_idx for frame_idx, _, _ in entries], dtype=np.int64),
            track_id=np.array([track_id for _, track_id, _ in entries], dtype=str),
            inout=np.array([gaze.inout for _, _, gaze in entries], dtype=np.float32),
            heatmaps=np.stack([gaze.heatmap for _, _, gaze in entries]).astype(np.float16)
            if entries
            else np.zeros((0, *heatmap_shape), dtype=np.float16),
        )
        self._write_gaze_meta(
            context,
            gaze_detection_backend,
            head_pose_detection_backend,
            gaze_point_method,
            det_thresh,
        )

    def _write_gaze_meta(
        self,
        context: MediaContext,
        gaze_detection_backend: str,
        head_pose_detection_backend: str,
        gaze_point_method: str,
        det_thresh: float,
    ) -> None:
        with context.gaze_meta_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "gaze_point_method": gaze_point_method,
                    "gaze_detection_backend": gaze_detection_backend,
                    "gaze_cache_version": GAZE_CACHE_VERSION,
                    "gaze_half_precision": self._gaze_half_precision(),
                    "gaze_stride": int(context.gaze_stride),
                    "head_pose_stride": int(context.head_pose_stride),
                    "det_thresh": float(det_thresh),
                    "head_pose_detection_backend": head_pose_detection_backend,
                    "media_path": str(context.media_path.resolve()),
                    "media_mtime_ns": context.media_path.stat().st_mtime_ns,
                    "faces_meta": load_meta_snapshot(context.faces_meta_path),
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

    def _gaze_half_precision(self) -> bool:
        return bool(getattr(self.models.gaze_model, "half_precision", self.models.gaze_half_precision))

    def _save_faces_meta(
        self,
        context: MediaContext,
        object_df: pd.DataFrame,
        face_detection_backend: str,
        face_smoothing_window: int,
        face_fallback_min_size_scale: float,
        det_thresh: float,
    ) -> None:
        with context.faces_meta_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "face_detection_backend": face_detection_backend,
                    "face_smoothing_window": face_smoothing_window,
                    "face_fallback_min_size_scale": float(face_fallback_min_size_scale),
                    "face_detection_crop": face_detection_backend in HEAD_CROP_FACE_BACKENDS,
                    "face_stride": int(context.face_stride),
                    "det_thresh": float(det_thresh),
                    "media_path": str(context.media_path.resolve()),
                    "media_mtime_ns": context.media_path.stat().st_mtime_ns,
                    "persons_meta": load_meta_snapshot(context.persons_meta_path),
                    "objects_meta": load_meta_snapshot(context.objects_meta_path),
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

    def _load_heatmaps(
        self,
        context: MediaContext,
        face_df: pd.DataFrame,
        frame_width: int,
        frame_height: int,
        gaze_point_method: str,
    ) -> dict[int, dict[int, GazePoint]]:
        sampled_gaze_by_frame: dict[int, dict[int, GazePoint]] = {}
        with np.load(context.gaze_heatmaps_path) as cache:
            heatmaps = cache["heatmaps"].astype(np.float32)
            for frame_idx, track_id, inout, heatmap in zip(cache["frame_idx"], cache["track_id"], cache["inout"], heatmaps):
                x_gaze, y_gaze = self.point_resolver.resolve(heatmap, frame_width, frame_height, gaze_point_method)
                sampled_gaze_by_frame.setdefault(int(frame_idx), {})[str(track_id)] = GazePoint(
                    track_id=str(track_id),
                    inout=float(inout),
                    x_gaze=x_gaze,
                    y_gaze=y_gaze,
                    heatmap=heatmap,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
        if context.media_type == "image":
            return sampled_gaze_by_frame
        return self.temporal_processor.interpolate(
            frame_indices=list(range(context.total_frames)),
            face_maps_by_frame=self._face_maps_from_face_df(face_df),
            sparse_gaze_by_frame=sampled_gaze_by_frame,
            point_method=gaze_point_method,
        )

    def _rebuild_gaze_df_from_dense_heatmaps(
        self,
        gaze_df: pd.DataFrame,
        dense_gaze_by_frame: dict[int, dict[int, GazePoint]],
    ) -> pd.DataFrame:
        rebuilt_df = gaze_df.copy()
        if "offscreen_direction" not in rebuilt_df.columns:
            rebuilt_df["offscreen_direction"] = None
        if "offscreen_yaw" not in rebuilt_df.columns:
            rebuilt_df["offscreen_yaw"] = None
        if "offscreen_pitch" not in rebuilt_df.columns:
            rebuilt_df["offscreen_pitch"] = None
        for index, row in rebuilt_df.iterrows():
            frame_idx = int(row["frame_idx"])
            track_id = str(row["track_id"])
            gaze = dense_gaze_by_frame.get(frame_idx, {}).get(track_id)
            if gaze is None:
                rebuilt_df.at[index, "gaze_detected"] = False
                rebuilt_df.at[index, "inout"] = None
                rebuilt_df.at[index, "x_gaze"] = None
                rebuilt_df.at[index, "y_gaze"] = None
                continue
            rebuilt_df.at[index, "gaze_detected"] = True
            rebuilt_df.at[index, "inout"] = gaze.inout
            rebuilt_df.at[index, "x_gaze"] = gaze.x_gaze
            rebuilt_df.at[index, "y_gaze"] = gaze.y_gaze
        for column in GAZE_COLUMNS:
            if column not in rebuilt_df.columns:
                rebuilt_df[column] = None
        return rebuilt_df[GAZE_COLUMNS].copy()

    def _resolve_media_size(self, context: MediaContext) -> tuple[int, int]:
        if context.media_type == "image":
            frame = cv2.imread(str(context.media_path))
            if frame is None:
                raise FileNotFoundError(f"Could not open image: {context.media_path}")
            return int(frame.shape[1]), int(frame.shape[0])

        capture = cv2.VideoCapture(str(context.media_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {context.media_path}")
        try:
            ret, frame = capture.read()
        finally:
            capture.release()
        if not ret or frame is None:
            raise FileNotFoundError(f"Could not read video frame: {context.media_path}")
        return int(frame.shape[1]), int(frame.shape[0])


    def _load_json_file(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _load_scene_detections(self, context: MediaContext) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        if context.persons_path.exists():
            frames.append(pd.read_csv(context.persons_path))
        if context.objects_path.exists():
            frames.append(pd.read_csv(context.objects_path))
        frames = [frame.dropna(how="all") for frame in frames]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            if context.objects_path.exists():
                return pd.read_csv(context.objects_path).dropna(how="all")
            return pd.DataFrame()
        combined = pd.concat(frames, ignore_index=True)
        if combined.empty:
            return combined
        return combined.sort_values(["frame_idx", "track_id"]).reset_index(drop=True)

    def _load_face_df_for_cached_gaze(self, context: MediaContext, gaze_df: pd.DataFrame) -> pd.DataFrame | None:
        if context.faces_path.exists():
            face_df = pd.read_csv(context.faces_path)
            return self._normalize_face_df(face_df)
        if all(column in gaze_df.columns for column in FACE_COLUMNS):
            return self._normalize_face_df(gaze_df[FACE_COLUMNS].copy())
        return None

    def _normalize_face_df(self, face_df: pd.DataFrame) -> pd.DataFrame:
        for column in FACE_COLUMNS:
            if column not in face_df.columns:
                face_df[column] = None
        return face_df[FACE_COLUMNS].copy()

    def _face_records_from_maps(
        self,
        frame_indices: list[int],
        face_maps_by_frame: dict[int, dict[int, FaceDetection]],
        object_df: pd.DataFrame,
        raw_face_maps_by_frame: dict[int, dict[int, FaceDetection]] | None = None,
    ) -> list[dict]:
        frame_index_set = set(int(frame_idx) for frame_idx in frame_indices)
        person_df = object_df[object_df["cls"] == "person"].copy()
        records: list[dict] = []
        if person_df.empty:
            return records
        person_df["track_id"] = person_df["track_id"].astype(str)
        person_df = person_df.sort_values(["frame_idx", "track_id"])
        for _, row in person_df.iterrows():
            frame_idx = int(row["frame_idx"])
            if frame_idx not in frame_index_set:
                continue
            track_id = str(row["track_id"])
            face = face_maps_by_frame.get(frame_idx, {}).get(track_id)
            face_detected = track_id in (raw_face_maps_by_frame or {}).get(frame_idx, {})
            if face is None:
                records.append(
                    {
                        "frame_idx": frame_idx,
                        "track_id": track_id,
                        "face_detected": False,
                        "face_conf": None,
                        "face_x1": None,
                        "face_y1": None,
                        "face_x2": None,
                        "face_y2": None,
                    }
                )
                continue
            records.append(
                {
                    "frame_idx": frame_idx,
                    "track_id": track_id,
                    "face_detected": face_detected,
                    "face_conf": face.conf,
                    "face_x1": face.x1,
                    "face_y1": face.y1,
                    "face_x2": face.x2,
                    "face_y2": face.y2,
                }
            )
        return records

    def _face_maps_from_face_df(self, face_df: pd.DataFrame) -> dict[int, dict[int, FaceDetection]]:
        face_maps_by_frame: dict[int, dict[int, FaceDetection]] = {}
        normalized_face_df = self._normalize_face_df(face_df)
        coordinate_face_df = normalized_face_df[normalized_face_df["face_x1"].notna()]
        for _, row in coordinate_face_df.iterrows():
            frame_idx = int(row["frame_idx"])
            track_id = str(row["track_id"])
            face_maps_by_frame.setdefault(frame_idx, {})[track_id] = FaceDetection(
                track_id=track_id,
                conf=float(row["face_conf"]),
                x1=int(row["face_x1"]),
                y1=int(row["face_y1"]),
                x2=int(row["face_x2"]),
                y2=int(row["face_y2"]),
            )
        return face_maps_by_frame

    def _face_map_from_face_df(self, face_df: pd.DataFrame, frame_idx: int) -> dict[int, FaceDetection]:
        return self._face_maps_from_face_df(face_df).get(frame_idx, {})

    def _offscreen_directions_from_gaze_df(self, gaze_df: pd.DataFrame) -> dict[int, dict[str, str]]:
        if "offscreen_direction" not in gaze_df.columns:
            return {}
        directions_by_frame: dict[int, dict[str, str]] = {}
        valid_rows = gaze_df[gaze_df["offscreen_direction"].notna()]
        for _, row in valid_rows.iterrows():
            directions_by_frame.setdefault(int(row["frame_idx"]), {})[str(row["track_id"])] = str(
                row["offscreen_direction"]
            )
        return directions_by_frame

    def _offscreen_direction_map_from_gaze_df(self, gaze_df: pd.DataFrame, frame_idx: int) -> dict[str, str]:
        return self._offscreen_directions_from_gaze_df(gaze_df).get(frame_idx, {})

    def _offscreen_angles_from_gaze_df(self, gaze_df: pd.DataFrame) -> dict[int, dict[str, tuple[float, float]]]:
        if "offscreen_yaw" not in gaze_df.columns or "offscreen_pitch" not in gaze_df.columns:
            return {}
        angles_by_frame: dict[int, dict[str, tuple[float, float]]] = {}
        valid_rows = gaze_df[gaze_df["offscreen_yaw"].notna() & gaze_df["offscreen_pitch"].notna()]
        for _, row in valid_rows.iterrows():
            angles_by_frame.setdefault(int(row["frame_idx"]), {})[str(row["track_id"])] = (
                float(row["offscreen_yaw"]),
                float(row["offscreen_pitch"]),
            )
        return angles_by_frame

    def _offscreen_angle_map_from_gaze_df(
        self,
        gaze_df: pd.DataFrame,
        frame_idx: int,
    ) -> dict[str, tuple[float, float]]:
        return self._offscreen_angles_from_gaze_df(gaze_df).get(frame_idx, {})

    def detect_faces_for_frame(
        self,
        frame: np.ndarray,
        detections: list[dict],
        det_thresh: float,
        face_detection_backend: str,
        face_fallback_min_size_scale: float = 1.0,
    ) -> dict[int, FaceDetection]:
        person_detections = [d for d in detections if d["cls"] == "person"]
        if not person_detections:
            return {}

        if face_detection_backend in HEAD_CROP_FACE_BACKENDS:
            valid_faces = self._detect_face_candidates_in_head_crops(
                frame, person_detections, det_thresh, face_detection_backend
            )
        else:
            valid_faces = self._detect_face_candidates(frame, det_thresh, face_detection_backend)

        scored_pairs: list[tuple[float, str, dict]] = []
        for detection in person_detections:
            keypoint_summary = self._face_keypoint_summary(detection, frame)
            if keypoint_summary is None:
                continue
            for face in valid_faces:
                score = self._score_face_person_match(face, detection, keypoint_summary)
                if score is None:
                    continue
                scored_pairs.append((score, str(detection["track_id"]), face))

        face_map: dict[int, FaceDetection] = {}
        assigned_tracks: set[str] = set()
        assigned_face_ids: set[int] = set()
        for _, track_id, face in sorted(scored_pairs, key=lambda item: item[0]):
            face_id = id(face)
            if track_id in assigned_tracks or face_id in assigned_face_ids:
                continue
            fx1, fy1, fx2, fy2 = map(int, face["bbox"])
            face_map[track_id] = FaceDetection(
                track_id=track_id,
                conf=float(face["score"]),
                x1=fx1,
                y1=fy1,
                x2=fx2,
                y2=fy2,
            )
            assigned_tracks.add(track_id)
            assigned_face_ids.add(face_id)
        self._add_pose_face_fallbacks(face_map, person_detections, frame, face_fallback_min_size_scale)
        return face_map

    def _detect_face_candidates_in_head_crops(
        self,
        frame: np.ndarray,
        person_detections: list[dict],
        det_thresh: float,
        face_detection_backend: str,
    ) -> list[dict]:
        """Run the face detector on an enlarged crop around each person's pose-estimated head.

        Faces in wide shots are often only 20-30 px, too small for the detectors; enlarging just the head
        regions helps there and costs far less than enlarging the whole frame.
        """
        if face_detection_backend == "yolo-pose":
            return []
        height, width = frame.shape[:2]
        crops = [crop for crop in (self._head_crop(frame, detection) for detection in person_detections) if crop is not None]
        images = [image for image, _, _, _ in crops]
        if face_detection_backend == "retinaface":
            candidates_per_crop = self._detect_retinaface_candidates(images, det_thresh)
        else:
            candidates_per_crop = [self._detect_face_candidates(image, det_thresh, face_detection_backend) for image in images]
        faces: list[dict] = []
        for (_, x0, y0, scale), candidates in zip(crops, candidates_per_crop):
            for face in candidates:
                cx1, cy1, cx2, cy2 = (float(value) for value in face["bbox"][:4])
                x1 = int(round(min(max(x0 + cx1 / scale, 0), width - 1)))
                y1 = int(round(min(max(y0 + cy1 / scale, 0), height - 1)))
                x2 = int(round(max(min(x0 + cx2 / scale, width), x1 + 1)))
                y2 = int(round(max(min(y0 + cy2 / scale, height), y1 + 1)))
                faces.append({"bbox": [x1, y1, x2, y2], "score": float(face["score"])})
        return faces

    def _head_crop(self, frame: np.ndarray, detection: dict) -> tuple[np.ndarray, int, int, float] | None:
        """Return a FACE_CROP_SIZE square around the head, its top-left corner in the frame, and its scale."""
        height, width = frame.shape[:2]
        head_box = self._nose_centered_face_bbox(detection, frame, 1.0)
        if head_box is not None:
            hx1, hy1, hx2, hy2 = head_box
            center_x, center_y = (hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0
            head_size = float(max(hx2 - hx1, hy2 - hy1))
        else:
            keypoint_summary = self._face_keypoint_summary(detection, frame)
            if keypoint_summary is None:
                return None
            center_x, center_y = keypoint_summary["center"]
            head_size = max(16.0, (float(detection["x2"]) - float(detection["x1"])) * 0.15)
        side = max(int(round(head_size * FACE_CROP_HEAD_SCALE)), 2)
        x0 = int(round(center_x - side / 2.0))
        y0 = int(round(center_y - side / 2.0))
        sx1, sy1 = max(x0, 0), max(y0, 0)
        sx2, sy2 = min(x0 + side, width), min(y0 + side, height)
        if sx2 <= sx1 or sy2 <= sy1:
            return None
        canvas = np.zeros((side, side, 3), dtype=frame.dtype)
        canvas[sy1 - y0 : sy2 - y0, sx1 - x0 : sx2 - x0] = frame[sy1:sy2, sx1:sx2]
        scale = FACE_CROP_SIZE / side
        interpolation = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        return cv2.resize(canvas, (FACE_CROP_SIZE, FACE_CROP_SIZE), interpolation=interpolation), x0, y0, scale

    def _detect_retinaface_candidates(self, images: list[np.ndarray], det_thresh: float) -> list[list[dict]]:
        assert self.models.retinaface is not None
        return [
            [face for face in faces if float(face["score"]) >= det_thresh and face.get("bbox")]
            for faces in retinaface_detect_batch(self.models.retinaface, images)
        ]

    def _detect_face_candidates(
        self,
        frame: np.ndarray,
        det_thresh: float,
        face_detection_backend: str,
    ) -> list[dict]:
        if face_detection_backend == "yolo-pose":
            # No face detector: every person's head box comes from the pose-keypoint fallback.
            return []
        if face_detection_backend == "retinaface":
            return self._detect_retinaface_candidates([frame], det_thresh)[0]
        if face_detection_backend == "scrfd":
            assert self.models.scrfd is not None
            return self.models.scrfd.detect(frame, det_thresh)
        if face_detection_backend == "mediapipe":
            if self.models.mediapipe_face_detector is None:
                raise RuntimeError("MediaPipe face detection is not initialized.")
            height, width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self.models.mediapipe_face_detector_api == "tasks":
                import mediapipe as mp

                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = self.models.mediapipe_face_detector.detect(image)
                faces: list[dict] = []
                for detection in result.detections or []:
                    score = max((float(category.score) for category in detection.categories), default=0.0)
                    if score < det_thresh:
                        continue
                    box = detection.bounding_box
                    x1 = int(round(box.origin_x))
                    y1 = int(round(box.origin_y))
                    x2 = int(round(box.origin_x + box.width))
                    y2 = int(round(box.origin_y + box.height))
                    x1 = max(0, min(width - 1, x1))
                    y1 = max(0, min(height - 1, y1))
                    x2 = max(x1 + 1, min(width, x2))
                    y2 = max(y1 + 1, min(height, y2))
                    faces.append({"bbox": [x1, y1, x2, y2], "score": score})
                return faces

            result = self.models.mediapipe_face_detector.process(rgb_frame)
            faces: list[dict] = []
            for detection in result.detections or []:
                score = float(detection.score[0]) if detection.score else 0.0
                if score < det_thresh:
                    continue
                relative_box = detection.location_data.relative_bounding_box
                x1 = int(round(relative_box.xmin * width))
                y1 = int(round(relative_box.ymin * height))
                x2 = int(round((relative_box.xmin + relative_box.width) * width))
                y2 = int(round((relative_box.ymin + relative_box.height) * height))
                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(x1 + 1, min(width, x2))
                y2 = max(y1 + 1, min(height, y2))
                faces.append({"bbox": [x1, y1, x2, y2], "score": score})
            return faces
        raise ValueError(f"Unsupported face detection backend: {face_detection_backend}")

    def _face_keypoint_summary(self, detection: dict, frame: np.ndarray) -> dict[str, object] | None:
        keypoints = self._pose_keypoints(detection)
        height, width = frame.shape[:2]
        points: list[tuple[float, float]] = []
        for keypoint_index in [0, 1, 2, 3, 4]:
            if keypoint_index >= len(keypoints):
                continue
            keypoint = keypoints[keypoint_index]
            if not isinstance(keypoint, (list, tuple)) or len(keypoint) < 2:
                continue
            x = float(keypoint[0])
            y = float(keypoint[1])
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            if x < 0 or y < 0 or x >= width or y >= height:
                continue
            points.append((x, y))
        if not points:
            return None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        return {
            "points": points,
            "center": (float((min(xs) + max(xs)) / 2.0), float((min(ys) + max(ys)) / 2.0)),
            "bbox": (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))),
        }

    def _add_pose_face_fallbacks(
        self,
        face_map: dict[int, FaceDetection],
        person_detections: list[dict],
        frame: np.ndarray,
        face_fallback_min_size_scale: float,
    ) -> None:
        for detection in person_detections:
            track_id = str(detection["track_id"])
            if track_id in face_map:
                continue
            fallback_box = self._nose_centered_face_bbox(detection, frame, face_fallback_min_size_scale)
            if fallback_box is None:
                continue
            x1, y1, x2, y2 = fallback_box
            face_map[track_id] = FaceDetection(
                track_id=track_id,
                conf=0.0,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )

    def _nose_centered_face_bbox(
        self,
        detection: dict,
        frame: np.ndarray,
        face_fallback_min_size_scale: float,
    ) -> tuple[int, int, int, int] | None:
        keypoints = self._pose_keypoints(detection)
        if not keypoints:
            return None

        height, width = frame.shape[:2]
        nose = self._keypoint_xy_in_frame(keypoints, 0, width, height)
        if nose is None:
            return None

        face_points = {
            keypoint_index: point
            for keypoint_index in [1, 2, 3, 4]
            if (point := self._keypoint_xy_in_frame(keypoints, keypoint_index, width, height)) is not None
        }
        if not face_points:
            return None

        face_width = self._nose_fallback_face_width(nose, face_points, detection, face_fallback_min_size_scale)
        if face_width is None:
            return None

        face_height = face_width * 1.20
        nose_x, nose_y = nose
        x1 = int(round(nose_x - face_width / 2.0))
        y1 = int(round(nose_y - face_height / 2.0))
        x2 = int(round(nose_x + face_width / 2.0))
        y2 = int(round(nose_y + face_height / 2.0))
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        return x1, y1, x2, y2

    def _keypoint_xy_in_frame(
        self,
        keypoints: list,
        keypoint_index: int,
        width: int,
        height: int,
    ) -> tuple[float, float] | None:
        if keypoint_index >= len(keypoints):
            return None
        keypoint = keypoints[keypoint_index]
        if not isinstance(keypoint, (list, tuple)) or len(keypoint) < 2:
            return None
        x = float(keypoint[0])
        y = float(keypoint[1])
        if not np.isfinite(x) or not np.isfinite(y):
            return None
        if x < 0 or y < 0 or x >= width or y >= height:
            return None
        return x, y

    def _nose_fallback_face_width(
        self,
        nose: tuple[float, float],
        face_points: dict[int, tuple[float, float]],
        detection: dict,
        face_fallback_min_size_scale: float,
    ) -> float | None:
        person_width = max(float(detection["x2"]) - float(detection["x1"]), 1.0)
        person_height = max(float(detection["y2"]) - float(detection["y1"]), 1.0)
        min_face_width = max(16.0, person_width * 0.15, person_height * 0.09) * float(face_fallback_min_size_scale)
        left_eye = face_points.get(1)
        right_eye = face_points.get(2)
        left_ear = face_points.get(3)
        right_ear = face_points.get(4)
        if left_ear is not None and right_ear is not None:
            return max(
                float(np.hypot(left_ear[0] - right_ear[0], left_ear[1] - right_ear[1])) * 1.15,
                min_face_width,
            )
        if left_eye is not None and right_eye is not None:
            return max(
                float(np.hypot(left_eye[0] - right_eye[0], left_eye[1] - right_eye[1])) * 3.20,
                min_face_width,
            )

        distances = [
            float(np.hypot(point[0] - nose[0], point[1] - nose[1]))
            for point in face_points.values()
        ]
        if not distances:
            return None
        return max(max(distances) * 3.00, min_face_width)

    def _score_face_person_match(
        self,
        face: dict,
        person_detection: dict,
        keypoint_summary: dict[str, object],
    ) -> float | None:
        fx1, fy1, fx2, fy2 = map(float, face["bbox"])
        face_width = max(fx2 - fx1, 1.0)
        face_height = max(fy2 - fy1, 1.0)
        face_diag = float(np.hypot(face_width, face_height))
        face_center_x = (fx1 + fx2) / 2.0
        face_center_y = (fy1 + fy2) / 2.0

        person_box = (
            float(person_detection["x1"]),
            float(person_detection["y1"]),
            float(person_detection["x2"]),
            float(person_detection["y2"]),
        )
        if self._box_overlap_ratio((fx1, fy1, fx2, fy2), person_box) < 0.90:
            return None

        keypoint_center_x, keypoint_center_y = keypoint_summary["center"]
        center_distance = float(np.hypot(keypoint_center_x - face_center_x, keypoint_center_y - face_center_y))
        max_center_distance = max(face_diag * 0.50, 1.0)
        if center_distance > max_center_distance:
            return None
        return center_distance

    def _box_overlap_ratio(
        self,
        subject_box: tuple[float, float, float, float],
        container_box: tuple[float, float, float, float],
    ) -> float:
        sx1, sy1, sx2, sy2 = subject_box
        cx1, cy1, cx2, cy2 = container_box
        subject_area = max((sx2 - sx1) * (sy2 - sy1), 1.0)
        ix1 = max(sx1, cx1)
        iy1 = max(sy1, cy1)
        ix2 = min(sx2, cx2)
        iy2 = min(sy2, cy2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        intersection_area = (ix2 - ix1) * (iy2 - iy1)
        return float(intersection_area / subject_area)

    def _pose_keypoints(self, detection: dict) -> list:
        raw_keypoints = detection.get("pose_keypoints")
        if isinstance(raw_keypoints, str):
            try:
                decoded = json.loads(raw_keypoints)
                return decoded if isinstance(decoded, list) else []
            except Exception:
                return []
        return raw_keypoints if isinstance(raw_keypoints, list) else []

    def detect_gazes(
        self,
        frame: np.ndarray,
        face_map: dict[int, FaceDetection],
        device: str,
        gaze_point_method: str,
    ) -> dict[int, GazePoint]:
        return self.detect_gazes_batch([frame], [face_map], device, gaze_point_method)[0]

    def detect_gazes_batch(
        self,
        frames: list[np.ndarray],
        face_maps: list[dict[int, FaceDetection]],
        device: str,
        gaze_point_method: str,
    ) -> list[dict[int, GazePoint]]:
        """Estimate gaze for several frames in one model call; frames without faces get an empty map."""
        gaze_maps: list[dict[int, GazePoint]] = [{} for _ in frames]
        indices = [index for index, face_map in enumerate(face_maps) if face_map]
        if not indices:
            return gaze_maps
        assert self.models.gaze_model is not None

        height, width = frames[indices[0]].shape[:2]
        frames_pil = []
        faces_per_frame = []
        bboxes_per_frame = []
        for index in indices:
            frames_pil.append(Image.fromarray(cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB)))
            sorted_faces = sorted(face_maps[index].values(), key=lambda face: face.track_id)
            faces_per_frame.append(sorted_faces)
            bboxes_per_frame.append(
                [(face.x1 / width, face.y1 / height, face.x2 / width, face.y2 / height) for face in sorted_faces]
            )

        predictions = self.models.gaze_model.predict_batch(frames_pil, bboxes_per_frame, device)

        for index, sorted_faces, (heatmaps, inouts) in zip(indices, faces_per_frame, predictions):
            heatmaps = heatmaps.detach().cpu().numpy()
            inouts = inouts.detach().cpu().numpy()
            for face_index, face in enumerate(sorted_faces):
                heatmap = np.maximum(heatmaps[face_index], 0)
                x_gaze, y_gaze = self.point_resolver.resolve(heatmap, width, height, gaze_point_method)
                gaze_maps[index][face.track_id] = GazePoint(
                    track_id=face.track_id,
                    inout=float(inouts[face_index]),
                    x_gaze=x_gaze,
                    y_gaze=y_gaze,
                    heatmap=heatmap.astype(np.float32),
                    frame_width=width,
                    frame_height=height,
                )
        return gaze_maps

    def detect_offscreen_directions(
        self,
        frame: np.ndarray,
        face_map: dict[int, FaceDetection],
        gaze_map: dict[int, GazePoint],
        det_thresh: float,
        device: str,
        head_pose_detection_backend: str,
    ) -> dict[str, dict[str, float | str]]:
        if head_pose_detection_backend not in {"l2cs", "mobileone", "gat"}:
            raise ValueError(f"Unsupported head pose detection backend: {head_pose_detection_backend}")
        if not face_map or not gaze_map:
            return {}
        if head_pose_detection_backend == "l2cs":
            return self._detect_l2cs_offscreen_directions(frame, face_map, gaze_map, det_thresh, device)
        if head_pose_detection_backend == "gat":
            return self._detect_gat_offscreen_directions(frame, face_map, gaze_map, det_thresh, device)
        return self._detect_mobileone_offscreen_directions(frame, face_map, gaze_map, det_thresh, device)

    def _detect_mobileone_offscreen_directions(
        self,
        frame: np.ndarray,
        face_map: dict[int, FaceDetection],
        gaze_map: dict[int, GazePoint],
        det_thresh: float,
        device: str,
    ) -> dict[str, dict[str, float | str]]:
        if self.models.mobile_gaze is None or self.models.mobile_gaze_transform is None:
            return {}

        crops: list[torch.Tensor] = []
        track_ids: list[str] = []
        for track_id, gaze in gaze_map.items():
            if gaze is None or gaze.inout > det_thresh:
                continue
            face = face_map.get(track_id)
            if face is None:
                continue
            crop = self._crop_face(frame, face)
            if crop is None:
                continue
            crops.append(self.models.mobile_gaze_transform(crop))
            track_ids.append(str(track_id))

        if not crops:
            return {}

        device_obj = torch.device(device)
        batch = torch.stack(crops).to(device_obj)
        idx_tensor = torch.arange(90, device=device_obj, dtype=torch.float32)

        with torch.no_grad():
            yaw_logits, pitch_logits = self.models.mobile_gaze(batch)

        yaw_probs = torch.softmax(yaw_logits, dim=1)
        pitch_probs = torch.softmax(pitch_logits, dim=1)
        yaw_deg = torch.sum(yaw_probs * idx_tensor, dim=1) * 4.0 - 180.0
        pitch_deg = torch.sum(pitch_probs * idx_tensor, dim=1) * 4.0 - 180.0

        directions: dict[str, dict[str, float | str]] = {}
        for index, track_id in enumerate(track_ids):
            yaw_value = float(yaw_deg[index].item())
            pitch_value = float(pitch_deg[index].item())
            directions[track_id] = {
                "direction": self._direction_from_angles(yaw_value, pitch_value),
                "yaw": yaw_value,
                "pitch": pitch_value,
            }
        return directions

    def _detect_l2cs_offscreen_directions(
        self,
        frame: np.ndarray,
        face_map: dict[int, FaceDetection],
        gaze_map: dict[int, GazePoint],
        det_thresh: float,
        device: str,
    ) -> dict[str, dict[str, float | str]]:
        if self.models.l2cs_gaze is None or self.models.l2cs_gaze_transform is None:
            return {}

        crops: list[torch.Tensor] = []
        track_ids: list[str] = []
        for track_id, gaze in gaze_map.items():
            if gaze is None or gaze.inout > det_thresh:
                continue
            face = face_map.get(track_id)
            if face is None:
                continue
            crop = self._crop_face(frame, face)
            if crop is None:
                continue
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(self.models.l2cs_gaze_transform(crop_rgb))
            track_ids.append(str(track_id))

        if not crops:
            return {}

        device_obj = torch.device(device)
        batch = torch.stack(crops).to(device_obj)
        idx_tensor = torch.arange(90, device=device_obj, dtype=torch.float32)

        with torch.no_grad():
            yaw_logits, pitch_logits = self.models.l2cs_gaze(batch)

        yaw_probs = torch.softmax(yaw_logits, dim=1)
        pitch_probs = torch.softmax(pitch_logits, dim=1)
        yaw_deg = torch.sum(yaw_probs * idx_tensor, dim=1) * 4.0 - 180.0
        pitch_deg = torch.sum(pitch_probs * idx_tensor, dim=1) * 4.0 - 180.0

        directions: dict[str, dict[str, float | str]] = {}
        for index, track_id in enumerate(track_ids):
            yaw_value = float(yaw_deg[index].item())
            pitch_value = float(pitch_deg[index].item())
            directions[track_id] = {
                "direction": self._direction_from_angles(yaw_value, pitch_value),
                "yaw": yaw_value,
                "pitch": pitch_value,
            }
        return directions

    def _detect_gat_offscreen_directions(
        self,
        frame: np.ndarray,
        face_map: dict[int, FaceDetection],
        gaze_map: dict[int, GazePoint],
        det_thresh: float,
        device: str,
    ) -> dict[str, dict[str, float | str]]:
        if self.models.gat_gaze is None:
            return {}

        height, width = frame.shape[:2]
        frame_rgb = None
        crops: list[torch.Tensor] = []
        track_ids: list[str] = []
        for track_id, gaze in gaze_map.items():
            if gaze is None or gaze.inout > det_thresh:
                continue
            face = face_map.get(track_id)
            if face is None:
                continue
            if frame_rgb is None:
                frame_rgb = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
            box = head_box_from_face_box(face.x1, face.y1, face.x2, face.y2, width, height)
            crops.append(preprocess_head_crop(frame_rgb, box))
            track_ids.append(str(track_id))

        if not crops:
            return {}

        with torch.no_grad():
            vectors = self.models.gat_gaze(torch.stack(crops).to(torch.device(device))).cpu().numpy()
        yaw_deg, pitch_deg = gaze_vector_to_yaw_pitch_deg(vectors)

        directions: dict[str, dict[str, float | str]] = {}
        for index, track_id in enumerate(track_ids):
            yaw_value = float(yaw_deg[index])
            pitch_value = float(pitch_deg[index])
            directions[track_id] = {
                "direction": self._direction_from_angles(yaw_value, pitch_value),
                "yaw": yaw_value,
                "pitch": pitch_value,
            }
        return directions

    def _crop_face(self, frame: np.ndarray, face: FaceDetection) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1 = max(0, min(width, int(face.x1)))
        y1 = max(0, min(height, int(face.y1)))
        x2 = max(0, min(width, int(face.x2)))
        y2 = max(0, min(height, int(face.y2)))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _direction_from_angles(self, yaw_deg: float, pitch_deg: float) -> str:
        horizontal_threshold = 12.0
        vertical_threshold = 12.0

        horizontal = ""
        # Use person-centric left/right labels (not screen-centric).
        # Positive yaw means the face turns to the person's right.
        if yaw_deg >= horizontal_threshold:
            horizontal = "right"
        elif yaw_deg <= -horizontal_threshold:
            horizontal = "left"

        vertical = ""
        if pitch_deg >= vertical_threshold:
            vertical = "up"
        elif pitch_deg <= -vertical_threshold:
            vertical = "down"

        if vertical and horizontal:
            return f"{vertical} {horizontal}"
        if vertical:
            return vertical
        if horizontal:
            return horizontal
        # Near-center yaw/pitch means the person is likely facing the camera/front.
        return "front"

    def to_record(
        self,
        frame_idx: int,
        track_id: str,
        face: FaceDetection | None,
        gaze: GazePoint | None,
        offscreen_direction: str | None,
        offscreen_angles: tuple[float, float] | None,
    ) -> GazeRecord:
        if face is None:
            return GazeRecord(
                frame_idx=frame_idx,
                track_id=track_id,
                gaze_detected=False,
                inout=None,
                x_gaze=None,
                y_gaze=None,
                offscreen_direction=None,
                offscreen_yaw=None,
                offscreen_pitch=None,
            )
        return GazeRecord(
            frame_idx=frame_idx,
            track_id=track_id,
            gaze_detected=gaze is not None,
            inout=None if gaze is None else gaze.inout,
            x_gaze=None if gaze is None else gaze.x_gaze,
            y_gaze=None if gaze is None else gaze.y_gaze,
            offscreen_direction=offscreen_direction,
            offscreen_yaw=None if offscreen_angles is None else offscreen_angles[0],
            offscreen_pitch=None if offscreen_angles is None else offscreen_angles[1],
        )

    def _ensure_person_heatmap_dirs(self, context: MediaContext, detections: list[dict]) -> None:
        for detection in detections:
            if detection.get("cls") != "person":
                continue
            (context.heatmap_dir / f"person_{str(detection['track_id'])}").mkdir(parents=True, exist_ok=True)

    def _person_heatmap_frame_path(self, context: MediaContext, track_id: str, frame_idx: int) -> Path:
        return context.heatmap_dir / f"person_{track_id}" / f"{frame_idx:06d}.jpg"

    def _update_progress(self, progress_bar, step: int, total: int, label: str) -> None:
        update_progress(progress_bar, step, total, label)

    def _target_label(
        self,
        track_id: str,
        gaze: GazePoint | None,
        frame_objects: list[dict],
        face_map: dict[int, FaceDetection],
        det_thresh: float,
        gaze_target_radius: int,
        person_part_distance_scale: float,
        person_part_min_conf: float,
        selected_object_classes: list[str],
        offscreen_direction: str | None = None,
    ) -> str:
        """The label drawn on the video, decided exactly as the ELAN export decides it."""
        frame_faces = [
            {"track_id": face_track_id, "face_x1": face.x1, "face_y1": face.y1, "face_x2": face.x2, "face_y2": face.y2}
            for face_track_id, face in face_map.items()
        ]
        return resolve_gaze_target(
            track_id,
            gaze.inout if gaze is not None else None,
            gaze.x_gaze if gaze is not None else None,
            gaze.y_gaze if gaze is not None else None,
            offscreen_direction,
            frame_faces,
            frame_objects,
            det_thresh,
            gaze_target_radius,
            person_part_distance_scale,
            person_part_min_conf,
            set(selected_object_classes),
        )

    def _point_enabled(self, visualization_mode: str) -> bool:
        return visualization_mode in {"point", "both"}

    def _heatmap_enabled(self, visualization_mode: str) -> bool:
        return visualization_mode in {"heatmap", "both"}

    def _should_draw_object(self, detection: dict, selected_object_classes: list[str]) -> bool:
        cls_name = str(detection.get("cls", ""))
        return cls_name == "person" or cls_name in set(selected_object_classes)

    def _filter_visible_objects(
        self,
        frame_objects: list[dict],
        selected_object_classes: list[str],
    ) -> list[dict]:
        selected_set = set(selected_object_classes)
        return [
            detection
            for detection in frame_objects
            if str(detection.get("cls", "")) == "person" or str(detection.get("cls", "")) in selected_set
        ]

    def _notify_skip(self, progress_bar, message: str) -> None:
        if progress_bar is not None:
            progress_bar.progress(0.0, text=message)
        print(message, flush=True)
