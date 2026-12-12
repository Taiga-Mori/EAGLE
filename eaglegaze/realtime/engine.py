"""Per-frame gaze estimation for a live camera (persons and a robot).

One frame in, one result out: YOLO pose tracking (BoT-SORT, persistent across calls) -> face boxes
from the pose keypoints (EAGLE's "yolo-pose" face backend, no face detector) -> gaze heatmaps ->
gaze point (soft-argmax, smoothed over the past 0.1 s) -> gaze target, decided and drawn as EAGLE's
annotation does. In "body" mode, gaze leaving the frame gets EAGLE's off-screen direction (GaT).
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from ..annotate import FrameAnnotator
from ..config import DeviceManager
from ..constants import DEFAULT_GAZE_DETECTION_BACKEND
from ..gaze import FaceGazeEstimator
from ..gaze_models import PaGEGazeModel, _half_precision_context
from ..models import ModelManager
from ..paths import PathManager
from ..targets import resolve_gaze_target
from ..temporal import GazePointResolver, GazeTemporalProcessor, ObjectTrackSmoother
from ..tracking import ObjectTracker
from ..types import FaceDetection, GazePoint

TARGET_MODES = ("face", "body")
# Settings that may change while the server runs; the rest need a restart (models, device).
RUNTIME_SETTINGS = ("robot_box", "target_mode", "stable_frames", "gaze_smoothing_sec", "inout_thresh", "target_radius")


@dataclass
class EngineConfig:
    device: str | None = None  # default: the first CUDA GPU, else Apple silicon (mps), else the CPU
    pose_weights: str | None = None  # default: EAGLE's yolo26x-pose.pt
    pose_imgsz: int = 640
    person_thresh: float = 0.5
    gaze_backend: str = DEFAULT_GAZE_DETECTION_BACKEND
    head_pose_backend: str = "gat"  # off-screen direction in body mode, as EAGLE's default
    gaze_half: bool = True
    # The defaults below are EAGLE's (gaze_det_thresh, gaze_target_radius, person_part_distance_scale,
    # gaze_point_method, gaze_point_smoothing_sec).
    inout_thresh: float = 0.5
    target_radius: int = 15
    part_distance_scale: float = 0.10
    gaze_point_method: str = "soft_argmax"
    # EAGLE smooths gaze points with a Gaussian over time (sigma in seconds). A live stream has no
    # future frames, so here the Gaussian weighs only the past ones.
    gaze_smoothing_sec: float = 0.1
    # A new target is announced once the current one has been absent for this many frames.
    stable_frames: int = 3
    # Resize and normalize PaGE's scene and head inputs on the GPU instead of with PIL on the CPU.
    gpu_preprocess: bool = True
    # The robot (or other agent) as a fixed box in the image, x1, y1, x2, y2 in pixels. A gaze point
    # inside it is reported as looking at the robot; where it overlaps a person, the smaller box wins.
    robot_box: tuple[int, int, int, int] | None = None
    # "face": a target is another person's face, the robot, or other (anything else, including
    # gaze out of the frame). "body": also other persons' body parts, the gazer's own body (self),
    # and the off-screen direction (away), as in EAGLE's annotation.
    target_mode: str = "face"


@dataclass
class _TargetState:
    current: str | None = None
    recent: deque = field(default_factory=deque)


@dataclass
class RealtimeGazeEngine:
    config: EngineConfig = field(default_factory=EngineConfig)

    def __post_init__(self) -> None:
        cfg = self.config
        cfg.device = DeviceManager().resolve(cfg.device)
        self.paths = PathManager().get()
        self.models = ModelManager(self.paths)
        self.models.load(cfg.device, gaze_detection_backend=cfg.gaze_backend, gaze_half_precision=cfg.gaze_half, stage="person")
        self.models.load(
            cfg.device,
            gaze_detection_backend=cfg.gaze_backend,
            gaze_half_precision=cfg.gaze_half,
            head_pose_detection_backend=cfg.head_pose_backend,
            stage="gaze",
        )
        if cfg.pose_weights:
            self.models.yolo_pose = YOLO(cfg.pose_weights)
        self.pose = self.models.yolo_pose
        self.half = cfg.device.startswith("cuda")
        self.tracker_yaml = str(Path(__file__).resolve().parents[1] / "config" / "botsort.yaml")
        self.tracker_helper = ObjectTracker(self.models, self.paths, ObjectTrackSmoother())
        self.annotator = FrameAnnotator()
        self.estimator = FaceGazeEstimator(self.models, self.annotator, GazeTemporalProcessor(), GazePointResolver())
        self.reset()

    def reset(self) -> None:
        """Forget tracks, gaze history and announced targets (call when the camera or scene changes)."""
        self.states: dict[str, _TargetState] = {}
        self.point_history: dict[str, deque] = {}
        self.mutual: set[tuple[str, str]] = set()
        self.frame_idx = 0
        self._last: dict | None = None
        if getattr(self.pose, "predictor", None) is not None:
            for tracker in getattr(self.pose.predictor, "trackers", []) or []:
                tracker.reset()

    def update(self, **settings) -> dict:
        """Change runtime settings; returns them all."""
        cfg = self.config
        for key, value in settings.items():
            if key not in RUNTIME_SETTINGS:
                raise ValueError(f"{key} cannot be changed while running")
            if key == "robot_box":
                value = None if value is None else tuple(int(round(float(v))) for v in value)
                if value is not None and (len(value) != 4 or value[2] <= value[0] or value[3] <= value[1]):
                    raise ValueError("robot_box must be x1, y1, x2, y2 with x1 < x2 and y1 < y2")
            elif key == "target_mode":
                if value not in TARGET_MODES:
                    raise ValueError(f"target_mode must be one of {TARGET_MODES}")
            elif key in ("stable_frames", "target_radius"):
                value = max(1 if key == "stable_frames" else 0, int(value))
            else:
                value = max(0.0, float(value))
            setattr(cfg, key, value)
        return self.settings()

    def settings(self) -> dict:
        return {key: (list(v) if isinstance(v := getattr(self.config, key), tuple) else v) for key in RUNTIME_SETTINGS}

    def warmup(self, frame: np.ndarray, n: int = 3) -> None:
        """Run every model a few times on a frame of the stream's size, then forget the results.

        YOLO spends about 2 s on the first frame of a new size, so this belongs before a stream starts.
        """
        height, width = frame.shape[:2]
        dummy_face = {"warmup": FaceDetection("warmup", 1.0, width // 3, height // 3, width // 2, height // 2)}
        for _ in range(n):
            self.process(frame)
            self._detect_gazes(frame, dummy_face)  # also when the frame shows nobody
        self._sync()
        self.reset()

    def _sync(self) -> None:
        if self.config.device.startswith("cuda"):
            torch.cuda.synchronize(self.config.device)

    def process(self, frame: np.ndarray, timestamp: float | None = None) -> dict:
        cfg = self.config
        clock = time.perf_counter() if timestamp is None else timestamp
        t0 = time.perf_counter()
        persons = self._track_persons(frame)
        self._sync()
        t1 = time.perf_counter()
        face_map = self.estimator.detect_faces_for_frame(frame, persons, cfg.person_thresh, "yolo-pose")
        t2 = time.perf_counter()
        gaze_map = self._detect_gazes(frame, face_map) if face_map else {}
        self._smooth_points(gaze_map, clock)
        offscreen = {}
        if cfg.target_mode == "body" and gaze_map:
            offscreen = self.estimator.detect_offscreen_directions(
                frame, face_map, gaze_map, cfg.inout_thresh, cfg.device, cfg.head_pose_backend
            )
        self._sync()
        t3 = time.perf_counter()

        frame_faces = [
            {"track_id": tid, "face_x1": f.x1, "face_y1": f.y1, "face_x2": f.x2, "face_y2": f.y2}
            for tid, f in face_map.items()
        ]
        scene_objects = list(persons) if cfg.target_mode == "body" else []
        robot = None
        if cfg.robot_box is not None:
            x1, y1, x2, y2 = cfg.robot_box
            robot = {"cls": "robot", "track_id": "robot", "label": "robot", "x1": x1, "y1": y1, "x2": x2, "y2": y2}
            scene_objects.append(robot)
        results, events = [], []
        for person in persons:
            tid = str(person["track_id"])
            face, gaze = face_map.get(tid), gaze_map.get(tid)
            estimate = offscreen.get(tid)
            target = resolve_gaze_target(
                tid,
                None if gaze is None else gaze.inout,
                None if gaze is None else gaze.x_gaze,
                None if gaze is None else gaze.y_gaze,
                None if estimate is None else estimate["direction"],
                frame_faces,
                scene_objects,
                cfg.inout_thresh,
                cfg.target_radius,
                cfg.part_distance_scale,
                0.0,
                {"robot"},  # persons and the robot only: no detected object is a target
            )
            if face is None:
                target = "no face"
            elif cfg.target_mode == "face" and (gaze is None or gaze.inout <= cfg.inout_thresh):
                target = "other"
            elif target.startswith(f"person {tid}'s "):
                target = "own " + target[len(f"person {tid}'s "):]
            person_result = {
                "id": tid,
                "box": [round(person[k]) for k in ("x1", "y1", "x2", "y2")],
                "face": None if face is None else [face.x1, face.y1, face.x2, face.y2],
                "gaze": None if gaze is None else [gaze.x_gaze, gaze.y_gaze],
                "inout": None if gaze is None else round(gaze.inout, 3),
                "target": describe_target(target),
            }
            previous = self.states.get(tid, _TargetState()).current
            if self._update_state(tid, target):
                current = self.states[tid].current
                events.append(
                    {
                        "type": "gaze_shift",
                        "gazer": tid,
                        "from": None if previous is None else describe_target(previous),
                        "to": describe_target(current),
                        "gazer_box": person_result["box"],
                        "gazer_face": person_result["face"],
                        "message": f"person {tid} -> {current}",
                    }
                )
            person_result["stable_target"] = describe_target(self.states[tid].current)
            results.append(person_result)
        events.extend(self._mutual_gaze_events(results))
        t4 = time.perf_counter()
        frame_idx = self.frame_idx
        self.frame_idx += 1
        for event in events:
            event["frame"] = frame_idx
            event["timestamp"] = timestamp
            event["latency_ms"] = round((t4 - t0) * 1000, 1)
        self._last = {"persons": persons, "robot": robot, "faces": face_map, "gazes": gaze_map,
                      "offscreen": offscreen, "results": {r["id"]: r for r in results}}
        return {
            "frame": frame_idx,
            "timestamp": timestamp,
            "robot": None if cfg.robot_box is None else list(cfg.robot_box),
            "target_mode": cfg.target_mode,
            "persons": results,
            "mutual_gaze": [list(pair) for pair in sorted(self.mutual)],
            "events": events,
            "timing_ms": {
                "pose": round((t1 - t0) * 1000, 1),
                "face": round((t2 - t1) * 1000, 1),
                "gaze": round((t3 - t2) * 1000, 1),
                "target": round((t4 - t3) * 1000, 1),
                "total": round((t4 - t0) * 1000, 1),
            },
        }

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Draw the last processed frame's result as EAGLE draws its annotated video (point mode).

        The label at each face is the announced target, the one the events report.
        """
        cfg = self.config
        out = frame.copy()
        last = self._last
        if last is None:
            return out
        if last["robot"] is not None:
            self.annotator.draw_object(out, last["robot"])
        for person in last["persons"]:
            tid = str(person["track_id"])
            face = last["faces"].get(tid)
            estimate = last["offscreen"].get(tid)
            angles = None if estimate is None else (float(estimate["yaw"]), float(estimate["pitch"]))
            self.annotator.draw_object(out, person)
            if cfg.target_mode == "body":
                self.annotator.draw_person_keypoints(out, person, cfg.part_distance_scale, 0.0)
            self.annotator.draw_face_and_gaze_point(
                out, face, last["gazes"].get(tid), cfg.inout_thresh, cfg.target_radius, angles
            )
            label = last["results"][tid]["stable_target"]["label"]
            if label is not None:
                self.annotator.draw_gaze_target_label(out, tid, face, label)
        return out

    def _smooth_points(self, gaze_map: dict, clock: float) -> None:
        """Replace each gaze point by a Gaussian-weighted mean of this and the past points (in place)."""
        sigma = self.config.gaze_smoothing_sec
        for tid, gaze in gaze_map.items():
            history = self.point_history.setdefault(tid, deque())
            history.append((clock, gaze.x_gaze, gaze.y_gaze))
            while history and clock - history[0][0] > 3 * sigma:
                history.popleft()
            if sigma <= 0 or len(history) < 2:
                continue
            weights = np.array([math.exp(-0.5 * ((clock - t) / sigma) ** 2) for t, _, _ in history])
            points = np.array([(x, y) for _, x, y in history], dtype=np.float64)
            x, y = (weights[:, None] * points).sum(axis=0) / weights.sum()
            gaze.x_gaze, gaze.y_gaze = int(round(x)), int(round(y))
        for tid in [tid for tid in self.point_history if tid not in gaze_map]:
            del self.point_history[tid]  # a track without gaze starts afresh, as EAGLE's runs do

    def _detect_gazes(self, frame: np.ndarray, face_map: dict) -> dict:
        cfg = self.config
        model = self.models.gaze_model
        if not (cfg.gpu_preprocess and isinstance(model, PaGEGazeModel) and model.coreml is None):
            return self.estimator.detect_gazes(frame, face_map, cfg.device, cfg.gaze_point_method)
        height, width = frame.shape[:2]
        faces = sorted(face_map.values(), key=lambda face: face.track_id)
        bboxes = [(f.x1 / width, f.y1 / height, f.x2 / width, f.y2 / height) for f in faces]
        proc = model.processor
        image = torch.from_numpy(frame).to(cfg.device, non_blocking=True)
        image = image.flip(-1).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)  # 1,3,H,W RGB
        mean = torch.tensor(proc.image_mean, device=cfg.device).view(1, 3, 1, 1)
        std = torch.tensor(proc.image_std, device=cfg.device).view(1, 3, 1, 1)

        def prep(tensor, size):
            resized = F.interpolate(tensor, size=tuple(size), mode="bilinear", antialias=True, align_corners=False)
            return (resized - mean) / std

        heads = []
        for x1, y1, x2, y2 in bboxes:  # the same pixel rounding as PaGEGazeModel._head_crops
            left = min(max(int(round(x1 * width)), 0), width - 1)
            top = min(max(int(round(y1 * height)), 0), height - 1)
            right = max(min(int(round(x2 * width)), width), left + 1)
            bottom = max(min(int(round(y2 * height)), height), top + 1)
            heads.append(prep(image[:, :, top:bottom, left:right], proc.head_size))
        inputs = {"images": prep(image, proc.scene_size), "head_images": [torch.cat(heads)], "bboxes": [bboxes]}
        with torch.inference_mode(), _half_precision_context(cfg.device, model.half_precision):
            output = model.model(inputs)
        heatmaps = output["heatmap"][0].float().clamp_(min=0).cpu().numpy()
        inouts = output["inout"][0].float().cpu().numpy()
        gaze_map = {}
        for index, face in enumerate(faces):
            x_gaze, y_gaze = self.estimator.point_resolver.resolve(heatmaps[index], width, height, cfg.gaze_point_method)
            gaze_map[face.track_id] = GazePoint(
                track_id=face.track_id,
                inout=float(inouts[index]),
                x_gaze=x_gaze,
                y_gaze=y_gaze,
                heatmap=heatmaps[index],
                frame_width=width,
                frame_height=height,
            )
        return gaze_map

    def _track_persons(self, frame: np.ndarray) -> list[dict]:
        result = self.pose.track(
            frame,
            persist=True,
            tracker=self.tracker_yaml,
            verbose=False,
            device=self.config.device,
            half=self.half,
            imgsz=self.config.pose_imgsz,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        keypoints = self.tracker_helper._assign_keypoints_to_boxes(
            boxes.xyxy.tolist(), self.tracker_helper._keypoint_triplets(result)
        )
        persons = []
        for i, (track_id, conf, xyxy) in enumerate(zip(boxes.id.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())):
            if conf < self.config.person_thresh:
                continue
            tid = str(int(track_id))
            persons.append(
                {
                    "cls": "person",
                    "track_id": tid,
                    "conf": float(conf),
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                    "pose_keypoints": keypoints.get(i, []),
                    "label": f"person {tid}",
                }
            )
        return persons

    def _mutual_gaze_events(self, results: list[dict]) -> list[dict]:
        """Start and end of two persons looking at each other, on their announced targets."""
        looks_at = {
            r["id"]: r["stable_target"]["id"] for r in results if r["stable_target"]["type"] == "person"
        }
        pairs = {tuple(sorted((a, b))) for a, b in looks_at.items() if looks_at.get(b) == a}
        events = []
        for pair in sorted(pairs - self.mutual):
            events.append({"type": "mutual_gaze_start", "persons": list(pair), "message": f"persons {pair[0]} and {pair[1]} look at each other"})
        # A pair also ends when one of them leaves the frame.
        for pair in sorted(self.mutual - pairs):
            events.append({"type": "mutual_gaze_end", "persons": list(pair), "message": f"persons {pair[0]} and {pair[1]} stop looking at each other"})
        self.mutual = pairs
        return events

    def _update_state(self, tid: str, target: str) -> bool:
        """Announce a new target once the current one is absent from the last stable_frames frames.

        The new target is the most frequent one in those frames (the latest on a tie), so a gaze that
        flickers between two labels still moves off the old target.
        """
        state = self.states.setdefault(tid, _TargetState())
        state.recent.append(target)
        while len(state.recent) > self.config.stable_frames:
            state.recent.popleft()
        if len(state.recent) < self.config.stable_frames or state.current in state.recent:
            return False
        counts = Counter(state.recent)
        best = max(counts.values())
        state.current = next(label for label in reversed(state.recent) if counts[label] == best)
        return True


def describe_target(target: str | None) -> dict:
    """Split a target label into its kind, the person or robot looked at, and the body part.

    type is person, robot, self (the gazer's own body), away (gaze leaves the frame; part holds
    EAGLE's off-screen direction such as "left" when known), other (somewhere else in the frame), or
    unknown (no face found, or no target announced yet).
    """
    if target is None or target == "no face":
        return {"type": "unknown", "id": None, "part": None, "label": target}
    if target.startswith("own "):
        return {"type": "self", "id": None, "part": target[4:], "label": target}
    if target == "robot":
        return {"type": "robot", "id": "robot", "part": None, "label": target}
    if target.startswith("person ") and "'s " in target:
        split = target.index("'s ")
        return {"type": "person", "id": target[len("person ") : split], "part": target[split + 3 :], "label": target}
    if target == "other":
        return {"type": "other", "id": None, "part": None, "label": target}
    if target == "out of frame":
        return {"type": "away", "id": None, "part": None, "label": target}
    return {"type": "away", "id": None, "part": target, "label": target}  # an off-screen direction
