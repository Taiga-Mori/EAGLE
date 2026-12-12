"""Realtime gaze server with a browser monitor.

    eaglegaze-realtime                                  # choose the camera in the browser
    eaglegaze-realtime --source 0                       # start at once on camera 0
    eaglegaze-realtime --source robot.mp4 --loop --robot-box 565,270,815,600
    eaglegaze-realtime --config setup.json              # start with saved settings

The server prints a URL. Its page shows the annotated stream, lets you choose the source and the
settings, draw the robot box, start, pause and stop the server. When a source is given (by --source
or in the config file), processing starts at once; the page is still there to monitor and adjust.

Sources: a camera index on this machine ("0"), a video file (played in real time; frames that go by
while a frame is processed are skipped, as with a camera), a stream URL ("rtsp://..."), or "push":
frames POSTed to /frame, which is how the page sends the browser's own camera.

API for a dialogue system:
    GET  /events      Server-Sent Events. "gaze": target shifts and mutual gaze; "status": state and
                      speed; with ?frames=1 also "frame": every frame's full result.
    GET  /state       the latest frame's result
    POST /frame       a JPEG/PNG frame (source "push"); header X-Timestamp = capture time in seconds
Control (used by the page): POST /start {"source": "...", "loop": bool}, /pause, /config {settings},
/save, /reset, /shutdown; GET /status, /sources, /latest.jpg?after=<seq> (the newest annotated frame,
waiting for one newer than seq), /stream.mjpg.

The annotated stream is for monitoring only and can be lighter than what is processed: it is scaled
to stream_width pixels wide, encoded at stream_quality, and drawn at most stream_fps times a second.

Inference runs on the main thread: ultralytics re-initializes its predictor when called from another
thread (1.7 s instead of 20 ms per frame). The HTTP server and camera readers run on other threads.
Bind to localhost and forward the port over SSH; the page can read files on this machine by path.
"""
import argparse
import glob
import json
import os
import queue
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .engine import RUNTIME_SETTINGS, EngineConfig, RealtimeGazeEngine

WEB_PAGE = Path(__file__).resolve().parent / "web" / "index.html"
# EAGLE's own icons, so that the page looks like the analysis UI.
EAGLE_STATIC = Path(__file__).resolve().parents[1] / "static"
DEFAULT_CONFIG = Path.home() / ".EAGLE" / "realtime_config.json"
# Monitor stream: about 0.5 MB/s by default, so that it also flows through SSH and editor port forwards.
DISPLAY_DEFAULTS = {"stream_width": 960, "stream_quality": 70, "stream_fps": 12.0}
END = object()


# ---------------------------------------------------------------- sources
class CameraSource:
    """A camera or stream URL, read on its own thread so that only the newest frame is processed."""

    def __init__(self, spec: str) -> None:
        self.spec = spec
        self.capture = cv2.VideoCapture(int(spec) if spec.isdigit() else spec)
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open camera or stream: {spec}")
        self.cond = Condition()
        self.frame, self.seq, self.taken, self.closed = None, 0, 0, False
        Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while not self.closed:
            ok, frame = self.capture.read()
            with self.cond:
                if not ok:
                    self.closed = True
                else:
                    self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()
        self.capture.release()

    def next(self, timeout: float):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.taken or self.closed, timeout)
            if self.seq == self.taken:
                return END if self.closed else None
            self.taken = self.seq
            return self.frame, time.time(), None

    def close(self) -> None:
        self.closed = True


class FileSource:
    """A video file played in wall-clock time, as if a camera showed it."""

    def __init__(self, path: str, loop: bool) -> None:
        if not os.path.isfile(path):
            raise RuntimeError(f"no such video file: {path}")
        self.spec, self.loop = path, loop
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.position = 0  # index of the next frame read() returns
        self.start = None
        self.loops = 0

    def restart_clock(self, index: int = 0) -> None:
        self.start = time.perf_counter() - index / self.fps

    def next(self, timeout: float):
        if self.start is None:
            self.restart_clock()
        index = int((time.perf_counter() - self.start) * self.fps)
        if index >= self.total:
            if not self.loop:
                return END
            self.loops += 1
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.position, index = 0, 0
            self.restart_clock()
        if index < self.position:  # faster than the video: wait for its next frame
            time.sleep(min(timeout, (self.position - index) / self.fps))
            index = self.position
        while self.position < index:
            self.capture.grab()
            self.position += 1
        ok, frame = self.capture.read()
        self.position += 1
        if not ok:
            return END
        return frame, (self.loops * self.total + index) / self.fps, index

    def close(self) -> None:
        self.capture.release()


class PushSource:
    """Frames POSTed to /frame; a frame still waiting when a newer one arrives is dropped."""

    spec = "push"

    def __init__(self) -> None:
        self.cond = Condition()
        self.job = None
        self.closed = False

    def submit(self, frame: np.ndarray, timestamp: float | None):
        job = {"frame": frame, "timestamp": timestamp, "done": Event(), "result": None}
        with self.cond:
            if self.job is not None:
                self.job["result"] = {"dropped": True}
                self.job["done"].set()
            self.job = job
            self.cond.notify_all()
        job["done"].wait(30)
        return job["result"] or {"dropped": True}

    def next(self, timeout: float):
        with self.cond:
            self.cond.wait_for(lambda: self.job is not None or self.closed, timeout)
            job, self.job = self.job, None
        if job is None:
            return END if self.closed else None
        return job["frame"], job["timestamp"], job

    def close(self) -> None:
        with self.cond:
            self.closed = True
            if self.job is not None:
                self.job["result"] = {"error": "paused"}
                self.job["done"].set()
            self.cond.notify_all()


def open_source(spec: str, loop: bool):
    spec = str(spec).strip()
    if spec == "push":
        return PushSource()
    if spec.isdigit() or "://" in spec:
        return CameraSource(spec)
    return FileSource(os.path.expanduser(spec), loop)


def list_cameras() -> list[str]:
    """Camera indices to offer. Only Linux lists its devices; elsewhere opening one to probe it may
    ask for permission, so the page offers the default camera and accepts any index typed in."""
    if not sys.platform.startswith("linux"):
        return ["0"]
    devices = sorted(glob.glob("/dev/video*"), key=lambda p: int(p[len("/dev/video"):] or 0))
    return [p[len("/dev/video"):] for p in devices if p[len("/dev/video"):].isdigit()]


# ---------------------------------------------------------------- service
class GazeService:
    def __init__(self, engine: RealtimeGazeEngine, config_path: Path, source: str | None, loop: bool,
                 display: dict) -> None:
        self.engine = engine
        self.display = dict(DISPLAY_DEFAULTS)
        self.set_display(**display)
        self.last_encode = 0.0
        self.encode_times: list[float] = []
        self.config_path = config_path
        self.cond = Condition()
        self.commands: list[dict] = []
        self.source = None
        self.source_spec, self.loop = source, loop
        self.state, self.message = "idle", ""
        self.shutdown = False
        self.warm_shape = None
        self.subscribers: list[tuple[queue.Queue, bool]] = []
        self.sub_lock = Lock()
        self.latest: dict | None = None
        self.jpeg_cond = Condition()
        self.jpeg, self.jpeg_seq = None, 0
        self.times: list[float] = []

    # ---- called from HTTP threads
    def command(self, name: str, payload: dict | None = None) -> dict:
        job = {"name": name, "payload": payload or {}, "done": Event(), "result": None}
        with self.cond:
            self.commands.append(job)
            self.cond.notify_all()
        if isinstance(self.source, PushSource):
            self.source.cond.acquire(); self.source.cond.notify_all(); self.source.cond.release()
        job["done"].wait(60)
        return job["result"] or {"error": "timeout"}

    def set_display(self, **values) -> dict:
        for key, value in values.items():
            if key == "stream_width":
                value = max(0, int(value))  # 0: as processed
            elif key == "stream_quality":
                value = min(95, max(20, int(value)))
            else:
                value = max(0.0, float(value))  # 0: every processed frame
            self.display[key] = value
        return dict(self.display)

    def status(self) -> dict:
        now = time.perf_counter()
        recent = [t for t in self.times if now - t < 2.0]
        encoded = [t for t in self.encode_times if now - t < 2.0]
        return {
            "state": self.state,
            "message": self.message,
            "source": self.source_spec,
            "loop": self.loop,
            "fps": round(len(recent) / 2.0, 1),
            "latency_ms": None if not self.latest else self.latest["timing_ms"]["total"],
            "image_size": None if not self.latest else self.latest.get("image_size"),
            "settings": {**self.engine.settings(), **self.display},
            "stream_fps": round(len(encoded) / 2.0, 1),
            "config_path": str(self.config_path),
        }

    def subscribe(self, frames: bool) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self.sub_lock:
            self.subscribers.append((q, frames))
        q.put_nowait(self._message("status", self.status()))
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.sub_lock:
            self.subscribers = [(s, f) for s, f in self.subscribers if s is not q]

    # ---- main thread
    def run_forever(self) -> None:
        if self.source_spec:
            self._start(self.source_spec, self.loop)
        last_status = 0.0
        while not self.shutdown:
            self._run_commands()
            if self.state != "running":
                with self.cond:
                    self.cond.wait_for(lambda: self.commands or self.shutdown, 0.5)
                continue
            item = self.source.next(timeout=0.2)
            if item is END:
                self._stop("ended" if isinstance(self.source, FileSource) else "the source closed")
                continue
            if item is None:
                continue
            frame, timestamp, extra = item
            self._process(frame, timestamp, extra)
            if time.perf_counter() - last_status > 0.5:
                last_status = time.perf_counter()
                self._publish("status", self.status())
        if self.source is not None:
            self.source.close()

    def _process(self, frame: np.ndarray, timestamp, extra) -> None:
        if frame.shape != self.warm_shape:  # YOLO's first frame of a new size takes about 2 s
            self.message = "warming up for this frame size"
            self._publish("status", self.status())
            self.engine.warmup(frame)
            self.warm_shape = frame.shape
            self.message = ""
            if isinstance(self.source, FileSource):
                self.source.restart_clock(extra or 0)
        try:
            result = self.engine.process(frame, timestamp)
            result["image_size"] = [frame.shape[1], frame.shape[0]]
        except Exception as exc:  # keep serving
            result = {"error": repr(exc)}
        if isinstance(extra, dict):  # a pushed frame waits for its answer
            extra["result"] = result
            extra["done"].set()
        if "error" in result:
            self.message = result["error"]
            return
        now = time.perf_counter()
        self.times = [t for t in self.times if now - t < 2.0] + [now]
        # Encode on a fixed schedule rather than "interval since the last one", which would round the
        # rate down to a divisor of the processing rate (12 fps became 8 at 24 fps).
        interval = 1.0 / self.display["stream_fps"] if self.display["stream_fps"] > 0 else 0.0
        if now >= self.last_encode:
            self.last_encode = max(self.last_encode + interval, now - interval)
            self.encode_times = [t for t in self.encode_times if now - t < 2.0] + [now]
            self._encode(self.engine.render(frame))
        self.latest = result
        for event in result["events"]:
            print(f"[frame {result['frame']}] {event['message']}", flush=True)
            self._publish("gaze", event)
        self._publish("frame", result, frames_only=True)

    def _encode(self, annotated: np.ndarray) -> None:
        width = self.display["stream_width"]
        if 0 < width < annotated.shape[1]:
            height = round(annotated.shape[0] * width / annotated.shape[1])
            annotated = cv2.resize(annotated, (width, height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, self.display["stream_quality"]])
        with self.jpeg_cond:
            self.jpeg, self.jpeg_seq = jpeg.tobytes(), self.jpeg_seq + 1
            self.jpeg_cond.notify_all()

    def _run_commands(self) -> None:
        with self.cond:
            commands, self.commands = self.commands, []
        for job in commands:
            try:
                job["result"] = self._run_command(job["name"], job["payload"])
            except Exception as exc:
                job["result"] = {"error": str(exc)}
            job["done"].set()
            self._publish("status", self.status())

    def _run_command(self, name: str, payload: dict) -> dict:
        if name == "start":
            self._start(payload.get("source") or self.source_spec, bool(payload.get("loop", self.loop)))
            return {"ok": self.state == "running", "message": self.message}
        if name == "pause":
            self._stop("paused")
            return {"ok": True}
        if name == "config":
            display = {k: payload.pop(k) for k in list(payload) if k in DISPLAY_DEFAULTS}
            settings = self.engine.update(**payload)
            return {"ok": True, "settings": {**settings, **self.set_display(**display)}}
        if name == "reset":
            self.engine.reset()
            return {"ok": True}
        if name == "save":
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            data = {"source": self.source_spec, "loop": self.loop, **self.engine.settings(), **self.display}
            self.config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            return {"ok": True, "path": str(self.config_path)}
        if name == "shutdown":
            self._stop("server stopped")
            self.state = "stopped"
            self.shutdown = True
            return {"ok": True}
        raise ValueError(f"unknown command {name}")

    def _start(self, spec: str | None, loop: bool) -> None:
        if not spec:
            self.state, self.message = "idle", "choose a source"
            return
        if self.source is not None:
            self.source.close()
            self.source = None
        try:
            self.source = open_source(spec, loop)
        except Exception as exc:
            self.state, self.message = "idle", str(exc)
            return
        self.source_spec, self.loop = spec, loop
        self.engine.reset()
        self.state, self.message = "running", ""
        print(f"started: {spec}" + (" (loop)" if loop and isinstance(self.source, FileSource) else ""), flush=True)

    def _stop(self, message: str) -> None:
        if self.source is not None:
            self.source.close()
            self.source = None
        self.state, self.message = "idle", message
        self._publish("status", self.status())

    def _message(self, name: str, data: dict) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()

    def _publish(self, name: str, data: dict, frames_only: bool = False) -> None:
        message = self._message(name, data)
        with self.sub_lock:
            subscribers = list(self.subscribers)
        for q, wants_frames in subscribers:
            if frames_only and not wants_frames:
                continue
            try:
                q.put_nowait(message)
            except queue.Full:  # a slow reader loses messages rather than stalling inference
                pass


# ---------------------------------------------------------------- HTTP
def make_handler(service: GazeService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _send(self, status: int, payload, content_type: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self._send(200, WEB_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path in ("/eagle-icon.png", "/eagle-favicon.png"):
                self._send(200, (EAGLE_STATIC / url.path.lstrip("/")).read_bytes(), "image/png")
            elif url.path in ("/status", "/health"):
                self._send(200, service.status())
            elif url.path == "/state":
                self._send(200, service.latest or {})
            elif url.path == "/sources":
                self._send(200, {"cameras": list_cameras(), "current": service.source_spec, "loop": service.loop})
            elif url.path == "/events":
                self._stream_events(query.get("frames", ["0"])[0] == "1")
            elif url.path == "/stream.mjpg":
                self._stream_mjpeg()
            elif url.path == "/latest.jpg":
                self._latest_jpeg(int(query.get("after", ["-1"])[0]))
            else:
                self._send(404, {"error": "not found"})

        def _stream_events(self, frames: bool) -> None:
            q = service.subscribe(frames)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.close_connection = True
            try:
                while not service.shutdown:
                    try:
                        message = q.get(timeout=10)
                    except queue.Empty:
                        message = b": keep-alive\n\n"
                    self.wfile.write(message)
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                service.unsubscribe(q)

        def _latest_jpeg(self, after: int) -> None:
            """The newest frame, once there is one newer than `after` (waits up to 5 s)."""
            with service.jpeg_cond:
                service.jpeg_cond.wait_for(lambda: service.jpeg_seq != after or service.shutdown, 5)
                jpeg, seq = service.jpeg, service.jpeg_seq
            if jpeg is None or seq == after:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("X-Seq", str(seq))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)

        def _stream_mjpeg(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.close_connection = True
            seen = -1
            try:
                while not service.shutdown:
                    with service.jpeg_cond:
                        service.jpeg_cond.wait_for(lambda: service.jpeg_seq != seen or service.shutdown, 10)
                        jpeg, seq = service.jpeg, service.jpeg_seq
                    if jpeg is None or seq == seen:
                        continue
                    seen = seq
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except OSError:
                pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(length)
            path = urlsplit(self.path).path
            if path == "/frame":
                source = service.source
                if not isinstance(source, PushSource) or service.state != "running":
                    self._send(409, {"error": "not accepting frames: start the source \"push\" first"})
                    return
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    self._send(400, {"error": "could not decode image"})
                    return
                timestamp = self.headers.get("X-Timestamp")
                self._send(200, source.submit(frame, None if timestamp is None else float(timestamp)))
                return
            name = path.strip("/")
            if name not in ("start", "pause", "config", "save", "reset", "shutdown"):
                self._send(404, {"error": "not found"})
                return
            try:
                payload = json.loads(data or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "body must be JSON"})
                return
            self._send(200, service.command(name, payload))

    return Handler


def parse_box(text: str | None):
    if not text:
        return None
    values = [float(v) for v in text.split(",")]
    if len(values) != 4:
        raise SystemExit("--robot-box needs four numbers: x1,y1,x2,y2")
    return values


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="eaglegaze-realtime", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default=None, help="cuda:N, mps or cpu (default: the first GPU, else cpu)")
    parser.add_argument("--pose-weights", default=None)
    parser.add_argument("--pose-imgsz", type=int, default=640)
    parser.add_argument("--gaze-backend", default="page_vitb")
    parser.add_argument("--config", default=None, help=f"settings file to load and save (default to save: {DEFAULT_CONFIG})")
    parser.add_argument("--source", default=None, help="camera index, video file, stream URL, or push")
    parser.add_argument("--loop", action="store_true", default=None, help="replay a video file from the start when it ends")
    parser.add_argument("--robot-box", default=None, help="x1,y1,x2,y2 of the robot in the image, in pixels")
    parser.add_argument("--target-mode", choices=("face", "body"), default=None)
    parser.add_argument("--stable-frames", type=int, default=None)
    parser.add_argument("--gaze-smoothing-sec", type=float, default=None)
    parser.add_argument("--inout-thresh", type=float, default=None)
    parser.add_argument("--target-radius", type=int, default=None)
    parser.add_argument("--stream-width", type=int, default=None, help=f"monitor width in pixels, 0 = as processed (default {DISPLAY_DEFAULTS['stream_width']})")
    parser.add_argument("--stream-quality", type=int, default=None, help=f"monitor JPEG quality (default {DISPLAY_DEFAULTS['stream_quality']})")
    parser.add_argument("--stream-fps", type=float, default=None, help=f"monitor frames per second at most, 0 = all (default {DISPLAY_DEFAULTS['stream_fps']:g})")
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser() if args.config else DEFAULT_CONFIG
    saved = json.loads(config_path.read_text()) if args.config and config_path.exists() else {}
    if args.config and not config_path.exists():
        print(f"{config_path} does not exist yet; settings will be saved there", flush=True)
    cli = {"robot_box": parse_box(args.robot_box), "target_mode": args.target_mode, "stable_frames": args.stable_frames,
           "gaze_smoothing_sec": args.gaze_smoothing_sec, "inout_thresh": args.inout_thresh,
           "target_radius": args.target_radius}
    settings = {k: v for k, v in saved.items() if k in RUNTIME_SETTINGS}
    settings.update({k: v for k, v in cli.items() if v is not None})
    source = args.source if args.source is not None else saved.get("source")
    loop = args.loop if args.loop is not None else bool(saved.get("loop", False))

    engine = RealtimeGazeEngine(
        EngineConfig(device=args.device, pose_weights=args.pose_weights, pose_imgsz=args.pose_imgsz,
                     gaze_backend=args.gaze_backend)
    )
    engine.update(**settings)
    engine.warmup(np.zeros((720, 1280, 3), np.uint8))
    display = {k: v for k, v in saved.items() if k in DISPLAY_DEFAULTS}
    display.update({k: v for k, v in {"stream_width": args.stream_width, "stream_quality": args.stream_quality,
                                      "stream_fps": args.stream_fps}.items() if v is not None})
    service = GazeService(engine, config_path, source, loop, display)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.daemon_threads = True
    Thread(target=server.serve_forever, daemon=True).start()
    print(f"EAGLE realtime gaze: open http://{args.host}:{args.port}", flush=True)
    service.run_forever()
    time.sleep(0.5)  # let the shutdown answer reach the page
    server.shutdown()
    print("server stopped", flush=True)


if __name__ == "__main__":
    main()
