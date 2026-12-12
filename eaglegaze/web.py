"""Local browser UI and job API for EAGLE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import json
import mimetypes
from pathlib import Path
import shutil
import subprocess
import traceback
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser

from .constants import (COCO_OBJECT_CLASSES, DEFAULT_FACE_DETECTION_BACKEND,
    DEFAULT_GAZE_DETECTION_BACKEND, DEFAULT_HEAD_POSE_DETECTION_BACKEND,
    DEFAULT_OBJECT_DETECTION_BACKEND, DEFAULT_PERSON_DETECTION_BACKEND, DEFAULT_TARGET_FPS,
    FACE_DETECTION_BACKENDS,
    GAZE_DETECTION_BACKENDS, HEAD_POSE_DETECTION_BACKENDS,
    OBJECT_DETECTION_BACKENDS, PERSON_DETECTION_BACKENDS)

STATIC = Path(__file__).resolve().parent / 'static'
MEDIA_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp',
                    '.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}
CHOICES = {
    'person_detection_backend': PERSON_DETECTION_BACKENDS,
    'object_detection_backend': OBJECT_DETECTION_BACKENDS,
    'face_detection_backend': FACE_DETECTION_BACKENDS,
    'gaze_detection_backend': GAZE_DETECTION_BACKENDS,
    'head_pose_detection_backend': HEAD_POSE_DETECTION_BACKENDS,
    'visualization_mode': ('point', 'both', 'heatmap'),
}
# These are the defaults of EAGLE.preprocess. Keep them lightweight so the UI opens
# while PyTorch and the model libraries are still loading.
DEFAULTS = {
    'person_target_fps': DEFAULT_TARGET_FPS, 'object_target_fps': DEFAULT_TARGET_FPS,
    'face_target_fps': DEFAULT_TARGET_FPS, 'gaze_target_fps': DEFAULT_TARGET_FPS,
    'head_pose_target_fps': DEFAULT_TARGET_FPS,
    'person_det_thresh': .5, 'object_det_thresh': .5, 'face_det_thresh': .5,
    'gaze_det_thresh': .5,
    'person_detection_backend': DEFAULT_PERSON_DETECTION_BACKEND,
    'object_detection_backend': DEFAULT_OBJECT_DETECTION_BACKEND,
    'face_detection_backend': DEFAULT_FACE_DETECTION_BACKEND,
    'gaze_detection_backend': DEFAULT_GAZE_DETECTION_BACKEND,
    'head_pose_detection_backend': DEFAULT_HEAD_POSE_DETECTION_BACKEND,
    'device': None, 'visualization_mode': 'point', 'heatmap_alpha': .35,
    'gaze_point_method': 'soft_argmax', 'gaze_target_radius': 15,
    'person_part_distance_scale': .1, 'person_part_min_conf': 0.,
    'face_fallback_min_size_scale': 1., 'person_smoothing_window': 5,
    'person_max_switch_gap': 15, 'person_track_postprocess': True,
    'person_duplicate_iou': .6, 'person_stitch_max_gap_sec': 3.,
    'person_min_duration_ratio': .5, 'object_smoothing_window': 5,
    'face_smoothing_window': 5, 'gaze_point_smoothing_sec': .1,
    'gaze_half_precision': True, 'render_video': True,
    'render_estimated_frames_only': True, 'selected_object_classes': None,
    'reuse_cached_persons': False, 'reuse_cached_objects': False,
    'reuse_cached_faces': False, 'reuse_cached_gaze': False,
}
TRACKER_DEFAULTS = {'track_high_thresh': .25, 'track_low_thresh': .1,
    'new_track_thresh': .25, 'track_buffer': 30, 'match_thresh': .8,
    'with_reid': False, 'proximity_thresh': .5, 'appearance_thresh': .8}


def validate_options(data, devices):
    if not isinstance(data, dict):
        raise ValueError('Invalid settings')
    source = Path(str(data.get('input_path', ''))).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError('Choose an existing image or video file')
    destination = Path(str(data.get('output_dir', ''))).expanduser().resolve()
    if not str(data.get('output_dir', '')).strip() or destination == source or destination == source.parent:
        raise ValueError('Choose an output folder')
    options = {'input_path': source, 'output_dir': destination}
    for name, default in DEFAULTS.items():
        if name in options:
            continue
        value = data.get(name, default)
        if name == 'device':
            if value not in devices:
                raise ValueError('Unsupported device')
        elif name == 'selected_object_classes':
            if value is not None and (not isinstance(value, list) or not value or
                    any(item not in COCO_OBJECT_CLASSES for item in value)):
                raise ValueError('Select at least one valid object class')
        elif name in CHOICES:
            if value not in CHOICES[name]:
                raise ValueError(f'Invalid {name}')
        elif isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f'Invalid {name}')
        elif isinstance(default, (float, int)):
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f'Invalid {name}')
            value = type(default)(value)
            if value < 0 or value > 10000 or not math.isfinite(value):
                raise ValueError(f'Invalid {name}')
        options[name] = value
    tracker = data.get('updates', {})
    if not isinstance(tracker, dict) or any(key not in TRACKER_DEFAULTS for key in tracker):
        raise ValueError('Invalid tracking settings')
    options['updates'] = {**TRACKER_DEFAULTS, **tracker}
    return options


def run(host='127.0.0.1', port=8765, open_browser=True, on_ready=None, on_stop=None):
    try:
        import certifi
        import os
        os.environ.setdefault('SSL_CERT_FILE', certifi.where())
    except ImportError:
        pass
    jobs = {}
    lock = Lock()
    worker = ThreadPoolExecutor(max_workers=1)
    device_state = {'devices': ['cpu'], 'warnings': ['Checking available devices…'], 'ready': False}

    def discover_devices():
        try:
            import torch
            if torch.cuda.is_available():
                devices = [f'cuda:{index}' for index in range(torch.cuda.device_count())] + ['cpu']
            elif torch.backends.mps.is_available():
                devices = ['mps', 'cpu']
            else:
                devices = ['cpu']
            warnings = ([] if len(devices) > 1 else
                        ['CUDA/MPS is unavailable in this environment; CPU is the only device.'])
            with lock:
                device_state.update(devices=devices, warnings=warnings, ready=True)
        except Exception as error:
            with lock:
                device_state.update(warnings=[str(error)], ready=True)

    Thread(target=discover_devices, daemon=True).start()

    def execute(job_id, options):
        job = jobs[job_id]
        class Progress:
            def progress(self, value, text=''):
                with lock:
                    job.update(progress=float(value), stage=str(text))
        try:
            with lock:
                job.update(status='running', stage='Importing analysis libraries…')
            from . import EAGLE
            instance = EAGLE()
            with lock:
                job['stage'] = 'Downloading and loading models…'
            instance.preprocess(**options)
            result = instance.run_all(progress_bar=Progress())
            context = instance.context
            paths = {key: str(getattr(context, key)) for key in
                     ('persons_path', 'objects_path', 'faces_path', 'gaze_path', 'annotation_path')}
            media = result.get('media_output_paths')
            if media is not None:
                paths['visualizations'] = [str(p) for p in media] if isinstance(media, list) else [str(media)]
            with lock:
                job.update(status='done', progress=1, stage='Completed',
                           result={'elapsed_seconds': result.get('elapsed_seconds'),
                                   'summary': result.get('summary'), 'paths': paths})
        except Exception as exc:
            traceback.print_exc()
            with lock:
                job.update(status='error', error=str(exc), stage='Failed')

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            body = json.dumps(value, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path == '/api/config':
                with lock:
                    device_info = dict(device_state)
                self.send_json({'defaults': DEFAULTS, 'choices': {key: sorted(value) for key, value in CHOICES.items()},
                    'classes': COCO_OBJECT_CLASSES, 'devices': device_info['devices'],
                    'devices_ready': device_info['ready'], 'tracker': TRACKER_DEFAULTS,
                    'warnings': device_info['warnings']})
            elif route.path == '/api/files':
                path = Path(parse_qs(route.query).get('path', [str(Path.home())])[0]).expanduser().resolve()
                if not path.is_dir():
                    self.send_json({'error': 'Folder does not exist'}, 400)
                    return
                items = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                self.send_json({'path': str(path), 'parent': str(path.parent), 'items': [
                    {'name': p.name, 'path': str(p), 'directory': p.is_dir()}
                    for p in items if not p.name.startswith('.') and
                    (p.is_dir() or p.suffix.lower() in MEDIA_EXTENSIONS)]})
            elif route.path == '/api/thumbnail':
                source = Path(parse_qs(route.query).get('path', [''])[0]).expanduser().resolve()
                if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
                    self.send_json({'error': 'Choose an existing video file'}, 400)
                    return
                try:
                    ffmpeg = shutil.which('ffmpeg')
                    if not ffmpeg:
                        from .ffmpeg import ffmpeg_executable
                        from .paths import PathManager
                        ffmpeg = ffmpeg_executable(PathManager().get().ffmpeg_path)
                    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-ss', '0.5',
                               '-i', str(source), '-frames:v', '1', '-vf', 'scale=min(960\\,iw):-2',
                               '-f', 'image2pipe', '-vcodec', 'mjpeg', '-']
                    result = subprocess.run(command, capture_output=True, timeout=20, check=True)
                    body = result.stdout
                    if not body.startswith(b'\xff\xd8'):
                        raise ValueError('Cannot read video frame')
                except Exception as error:
                    self.send_json({'error': str(error)}, 422)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route.path.startswith('/api/jobs/'):
                with lock:
                    job = jobs.get(route.path.rsplit('/', 1)[-1])
                    response = dict(job) if job else None
                self.send_json(response if response else {'error': 'Job not found'}, 200 if response else 404)
            elif route.path in ('/', '/app.js', '/i18n.js', '/help.js', '/style.css', '/eagle-icon.png', '/eagle-favicon.png'):
                name = 'index.html' if route.path == '/' else route.path[1:]
                path = STATIC / name
                body = path.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(path)[0] or 'application/octet-stream')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in ('/api/jobs', '/api/exit'):
                self.send_error(404)
                return
            if self.headers.get('Sec-Fetch-Site', 'same-origin') not in ('same-origin', 'none'):
                self.send_error(403)
                return
            if self.path == '/api/exit':
                with lock:
                    active = any(job['status'] in ('queued', 'running') for job in jobs.values())
                if active:
                    self.send_json({'error': 'Analysis is running. Wait for it to finish before exiting.'}, 409)
                    return
                self.send_json({'ok': True})
                Thread(target=server.shutdown, daemon=True).start()
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError('Invalid settings size')
                data = json.loads(self.rfile.read(length))
                with lock:
                    devices = list(device_state['devices'])
                options = validate_options(data, devices)
                job_id = uuid4().hex
                with lock:
                    jobs[job_id] = {'status': 'queued', 'progress': 0, 'stage': 'Queued'}
                worker.submit(execute, job_id, options)
                self.send_json({'job': job_id}, 202)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send_json({'error': str(exc)}, 400)

    server = ThreadingHTTPServer((host, port), Handler)
    display_host = '127.0.0.1' if host in ('0.0.0.0', '') else host
    url = f'http://{display_host}:{server.server_port}/'
    print(f'EAGLE browser UI: {url}', flush=True)
    if open_browser and host in ('127.0.0.1', 'localhost'):
        from threading import Timer
        Timer(.5, lambda: webbrowser.open(url)).start()
    if on_ready:
        on_ready(server)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.shutdown(wait=False, cancel_futures=True)
        if on_stop:
            on_stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args(argv)
    try:
        import certifi
        import os
        os.environ.setdefault('SSL_CERT_FILE', certifi.where())
    except ImportError:
        pass
    run(args.host, args.port, not args.no_browser)
