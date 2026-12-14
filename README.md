# EAGLE
<p align="center">
  <em><strong>E</strong>nd-to-end <strong>A</strong>utomatic <strong>G</strong>aze <strong>L</strong>ab<strong>E</strong>ling tool for interaction studies</em>
</p>


<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/icon_name_trans.png" alt="EAGLE app icon" width="280" />
</p>

## Languages

- [English](https://github.com/Taiga-Mori/EAGLE/blob/main/README.md)
- [日本語](https://github.com/Taiga-Mori/EAGLE/blob/main/README.ja.md)
- [简体中文](https://github.com/Taiga-Mori/EAGLE/blob/main/README.zh.md)
- [한국어](https://github.com/Taiga-Mori/EAGLE/blob/main/README.ko.md)
- [Español](https://github.com/Taiga-Mori/EAGLE/blob/main/README.es.md)

## Overview
EAGLE is a local browser gaze annotation support tool for image and video analysis. It combines:

- Person tracking with YOLO pose
- Non-person object tracking with YOLO detection
- Face detection with SCRFD by default, with RetinaFace and MediaPipe also available, or head boxes from pose keypoints
- Gaze heatmap estimation with PaGE by default, with GAZELLE and GAZELLE-DINOv3 also available
- Off-screen direction estimation with GaT by default, with L2CS-Net and MobileOne also available
- CSV export plus annotated image/video export

EAGLE is an annotation assistance tool, not guaranteed ground truth. You must review and validate all outputs before using them in research, analysis, reporting, or decision-making.

## Example Outputs
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/book.gif" alt="EAGLE example output: book" width="31%" />
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/interview.gif" alt="EAGLE example output: interview" width="31%" />
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/three.gif" alt="EAGLE example output: three people" width="31%" />
</p>

## GUI Example
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-interface-en.png" alt="EAGLE GUI example" width="90%" />
</p>

## Quick start

Install Python 3.10 or newer, then install EAGLE and start its local browser UI:

```bash
python -m pip install eaglegaze
eaglegaze
```

`eaglegaze` prints its URL and opens the browser. Use `--no-browser` on a remote server and forward the port over SSH. The interface can read local files, so keep it accessible only to trusted users. Model weights download when first needed and are stored in `~/.EAGLE/`.

### Desktop app

Ready-made apps for macOS (Apple Silicon) and Windows are available from [GitHub Releases](https://github.com/Taiga-Mori/EAGLE/releases). On macOS, download `EAGLE-macos-arm64.zip`, unpack it and open EAGLE. Windows has two builds:

- `EAGLE-windows-x64-cpu.zip` runs on any PC, on the CPU.
- `EAGLE-windows-x64-gpu.7z` uses an NVIDIA GPU through CUDA. It needs only an NVIDIA driver recent enough for CUDA 12.8 (version 570 or later). When it is too large for one file it comes in parts (`.7z.001`, `.7z.002`, …): download every part into one folder and extract `.7z.001` with [7-Zip](https://www.7-zip.org/), which joins them.

On Windows, unpack the archive and run `EAGLE\EAGLE.exe`. Keep the unpacked `EAGLE` folder whole: `EAGLE.exe` needs the `_internal` folder next to it, which holds Python and every library. Move the whole folder wherever you like, and to start EAGLE from the desktop or the Start menu, make a shortcut to `EAGLE.exe` (right-click → Show more options → Create shortcut) instead of moving the exe on its own.

The apps are unsigned, so macOS or Windows may show a warning on first launch.

`python -m pip install "eaglegaze[desktop]"` adds `eaglegaze-app`, which opens EAGLE in its own window. To build an app with Python and its dependencies included, run `python -m pip install ".[desktop]" pyinstaller` and `python -m PyInstaller --noconfirm eagle.spec` from a source checkout on the target OS. GitHub Actions builds and self-tests both apps.

## What The Current System Does
For each input image or video, the current pipeline can:

- Detect and track persons from pose detections
- Optionally keep all COCO object classes or only selected classes
- Detect one face per tracked person
- Estimate gaze heatmaps and gaze points
- Infer off-screen direction labels such as `left`, `up right`, `down`, or `front` (person-centric orientation)
- Generate ELAN-style gaze segments in `annotation.csv`
- Reuse phase caches when settings still match

For person detections, EAGLE also uses pose keypoints to assign gaze to body parts such as face, head, torso, arms, or legs when possible.

## Supported Inputs
- Images: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`
- Videos: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.wmv`, `.webm`

## Download
Prebuilt application bundles are available from GitHub Releases:

- https://github.com/Taiga-Mori/EAGLE/releases

## Development from source
To work on the code, create a virtual environment and install dependencies from a source checkout:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Recommended Python version: `3.10`

On Google Colab (Python 3.12), install the Colab-specific pinned requirements instead, then restart the session:

```bash
pip install -r requirements-colab.txt
```

## Launching from source
From the source checkout:

```bash
python app.py
```

The launcher starts the local browser UI on port 8765. Run `python app.py --help` for options.

### Using A Remote GPU Server

On the server, run `python app.py --no-browser`. Forward the port with `ssh -N -L 8765:localhost:8765 user@gpu-server`, then open http://localhost:8765 locally.

Input files are paths on the server (type them or use the file browser), and outputs are written there too. The app has no login of its own, so use an SSH tunnel rather than opening the port to the network.

## First Run And Model Download
On first use, EAGLE may download and cache:

- YOLO object weights as needed: `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt`, or `yolo26x.pt`
- `yolo26x-pose.pt`
- RetinaFace pretrained weights
- GAZELLE torch.hub files when GAZELLE or a custom GAZELLE model is selected
- SCRFD weights (`scrfd_10g_bnkps.onnx`) when SCRFD is selected
- GAZELLE-DINOv3 weights (`gazelle_dinov3_vitb16.pt`) and the DINOv3 model code when GAZELLE-DINOv3 is selected
- PaGE weights and model code from Hugging Face (`Octopus1/page-vitb`)
- `L2CSNet_gaze360.pkl` when L2CS-Net is selected
- `mobileone_s0.pt` when MobileOne is selected
- GaT weights (`gat_stwsge_gaze360_gf.ckpt`) and the Omnivore Swin3D code
- ffmpeg, when no ffmpeg with libx264 is on PATH: a static build for your platform (BtbN builds for Linux and Windows, Martin Riedl's builds for macOS), saved to `~/.EAGLE/ffmpeg/`

If first-run loading fails, check:

- The machine is online
- GitHub / model hosting endpoints are reachable
- The current user can write to `~/.EAGLE/`

## App Workflow

### 1. Choose the input and the output

![Step 1: choose the input and the output](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step1-en.png)

Type the path of an image or video on the machine running EAGLE, or pick it with **Browse**. A video shows a preview. The output folder is filled in from the input path without its extension; change it if needed. The device (an NVIDIA GPU, Apple silicon, or the CPU) is detected automatically.

### 2. Adjust the settings if needed

![Step 2: adjust the settings if needed](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step2-en.png)

**Detailed settings** groups the settings by stage: video sampling, persons, objects, faces, gaze, and so on. The **?** next to each group explains its settings. The defaults work for most recordings; see [Main Settings](#main-settings).

### 3. Run the pipeline

![Step 3: run the pipeline](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step3-en.png)

**Run pipeline** starts the analysis, and the progress bar shows the current stage. Each stage caches its result, so running again with changed settings reuses the stages whose settings did not change.

### 4. Check the results

![Step 4: check the results](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step4-en.png)

When the run ends, the page shows the time taken and the output files: the CSV files for persons, objects, faces and gaze, the annotation CSV for ELAN, and the annotated video. The summary below them gives the time spent in each stage and the number of persons. See [Output Files](#output-files).

Output directory behavior:

- If the input directory is writable, the output parent is the same as the input file's parent.
- If the input directory is read-only (common with `:ro` Docker mounts), the output falls back to `/app/output/<input_stem>`.
- The default output folder name is the input stem.
- Example:
  - Input: `/data/session01/test.mp4`
  - Writable parent: `/data/session01/test`
  - Read-only parent fallback: `/app/output/test`

## Main Settings

### Basic Settings
- `Input file`
  - macOS/Windows: editable field that can be populated by `Browse`.
  - Linux/Docker: editable field (manual path entry supported).
- `Output folder name`
  - Folder created next to the input file.
- `Device`
  - Uses `cuda:0`, `cuda:1`, ... when multiple NVIDIA GPUs are available (otherwise `mps` or `cpu`).

### Inference
- `Person detection backend`
  - `yolo26x-pose`.
- `Object detection backend`
  - Selects the YOLO26 detection backend (`yolo26n`, `yolo26s`, `yolo26m`, `yolo26l`, or `yolo26x`). Downloaded weights are kept in `~/.EAGLE/` for reuse.
- `Face detection backend`
  - `scrfd` (SCRFD) by default, `retinaface` for RetinaFace, `mediapipe` when you want to use MediaPipe, or `yolo-pose` to skip face detection and derive head boxes from the YOLO pose keypoints (nose, eyes, ears). `yolo-pose` is the fastest and worked as well as detected faces in our benchmark. `retinaface` and `mediapipe` run on an enlarged crop around each person's pose-estimated head, which finds small faces in wide shots and is faster than detecting on the whole frame; `scrfd` runs on the whole frame.
- `Gaze detection backend`
  - `page_vitb` (PaGE, DINOv3 ViT-B) by default, `gazelle` (official GAZELLE pretrained model, DINOv2 ViT-L), `gazelle_dinov3_vitb16` (GAZELLE-DINOv3, DINOv3 ViT-B), or custom fine-tuned GAZELLE models placed in `~/.EAGLE/custom/gaze/`.
- `Head pose detection backend`
  - Estimates the gaze direction of people looking outside the frame. `gat` by default: GaT (ST-WSGE, CVPR 2025) estimates 3D gaze from the head crop and therefore also works when the face is seen from the side or from behind. `l2cs` estimates gaze from the face crop, and `mobileone` is the previous MobileOne-based model.
- `Person threshold`, `Object threshold`, `Face threshold`, `Gaze threshold`
  - Separate thresholds for person pose tracking, non-person object tracking, face detection, and gaze in/out interpretation.
- `Visualization mode`
  - `point` (default: the video with gaze points), `both` (also one heatmap video per person), or `heatmap`. All rendered videos keep the input's audio.
- `Heatmap alpha`
  - Overlay strength for heatmap outputs.
- `Gaze target radius (px)`
  - `0` means point-only target assignment. Larger values use a circular target area.
- `Person part distance scale`
  - Controls how far from a person's keypoints gaze can still count as a body part target.
- `Person part keypoint min confidence`
  - Minimum pose keypoint confidence used for body-part assignment. Default is `0.0`.
- `Reuse existing persons.csv/objects.csv/faces.csv/gaze.csv when available`
  - Reuses each phase cache separately when metadata still matches the current run.
- `Track all object classes`
  - When off, you can explicitly choose which COCO classes to keep.

### Temporal Settings
- `Person smoothing window`
  - Smoothing window for person boxes.
- `Merge duplicate and switched person tracks`, `Duplicate track IoU`, `ID switch max gap (seconds)`
  - Videos only, on by default. Tracks that box the same person (IoU of at least 0.6, or one box inside the other with the same head, in at least 80% of their common frames) are merged into the longer one, and a track that starts within 3 s of another ending, at the same place and with a similar size, continues that track (ID switch). Gaps are interpolated. The unprocessed tracks are kept in `persons_raw.csv`, and changing these settings re-runs only the post-processing.
- `Min person duration for gaze estimation (fraction of video)`
  - Videos only, 0.5 by default. After the post-processing, person tracks seen in less than this fraction of the video (passers-by, leftover fragments) are dropped from `persons.csv`: they get no gaze estimation and are not gaze targets. Use 0 to keep everyone, for example when people enter or leave during the video.
- `Object smoothing window`
  - Smoothing window for tracked object boxes.
- `Face smoothing window`
  - Smoothing window for interpolated face boxes.
- `Gaze point smoothing (seconds, 0=disabled)`
  - Videos only, 0.1 by default. Each person's gaze point is smoothed over time with a centered Gaussian filter whose standard deviation is this length, before gaze targets are decided. Being centered, it removes brief jumps without delaying gaze shifts. On our benchmark it raised macro-F1 by about 0.02 and Cohen's κ by 0.01-0.02, and cut label switches by a third to a half, close to the rate in the human annotation; causal filters (exponential smoothing, One Euro) and label-level smoothing did not help. The rendered videos, `gaze.csv`, and `annotation.csv` all use the smoothed points. Changing it reuses the cached heatmaps, so the gaze model does not run again.
- `Person frame FPS`, `Object frame FPS`, `Face frame FPS`, `Gaze frame FPS`, `Head pose frame FPS`
  - For videos only. Each stage runs at the selected target FPS and then writes its own intermediate output. Every stage defaults to 10 FPS (or the video FPS if it is lower), which gave the same agreement as processing every frame in our benchmark.

Important:

- Later-stage FPS values can be changed without invalidating earlier-stage caches when their own settings are unchanged.
  Tracks, faces, gaze, and head pose fields are interpolated or smoothed after their stage runs.
- Internally, target FPS values are converted to frame strides from the source FPS.

### BoT-SORT
The UI exposes these tracker settings from [`config/botsort.yaml`](https://github.com/Taiga-Mori/EAGLE/blob/main/config/botsort.yaml):

- `track_high_thresh`
- `track_low_thresh`
- `new_track_thresh`
- `track_buffer`
- `match_thresh`
- `Enable ReID`
- `proximity_thresh`
- `appearance_thresh`

## Benchmark
We compared configurations on 12 sessions of the [Chiba Three-party Conversation Corpus](https://research.nii.ac.jp/src/en/Chiba3Party.html) (three seated participants, one wide-angle camera, 720x480, 9.4 minutes per session) against human gaze annotation. Each participant's frame label is the other participant they look at (gaze on that person's face) or *none*; frames the annotators marked as gaze shifts are excluded. Times are medians per session on one NVIDIA GeForce RTX 3090 for the whole pipeline, including person tracking (3.4 minutes) but without rendering videos. Head boxes `YOLO pose` come from the pose keypoints (`yolo-pose`); the others come from a face detector.

| Gaze model | Head boxes | FPS | Gaze point smoothing | Cohen's κ | Macro-F1 | Time (min) |
|---|---|---|---|---|---|---|
| PaGE | SCRFD | 10 (default) | on | 0.512 | 0.635 | 9.1 |
| PaGE | YOLO pose | 1 | on | 0.463 | 0.594 | 5.3 |
| PaGE | YOLO pose | 10 | on | **0.522** | 0.642 | 8.5 |
| PaGE | YOLO pose | 15 | on | **0.522** | **0.643** | 9.9 |
| PaGE | YOLO pose | 15 | off | 0.504 | 0.617 | 9.9 |
| PaGE | SCRFD | 15 | off | 0.499 | 0.613 | 10.9 |
| PaGE | RetinaFace | 15 | off | 0.497 | 0.610 | 15.6 |
| PaGE | MediaPipe | 15 | off | 0.494 | 0.606 | 18.1 |
| GAZELLE | YOLO pose | 15 | off | 0.380 | 0.511 | 8.3 |
| GAZELLE-DINOv3 | YOLO pose | 15 | off | 0.364 | 0.498 | 7.7 |

All gaze models and frame rates with SCRFD (the default face detector), without gaze point smoothing; times include person tracking:

| Gaze model | FPS | Cohen's κ | Macro-F1 | Time (min) |
|---|---|---|---|---|
| GAZELLE | 1 | 0.360 | 0.503 | 5.3 |
| GAZELLE | 10 | 0.381 | 0.517 | 8.1 |
| GAZELLE | 15 | 0.381 | 0.517 | 9.3 |
| GAZELLE | 29.97 | 0.381 | 0.517 | 13.4 |
| GAZELLE-DINOv3 | 1 | 0.348 | 0.491 | 5.2 |
| GAZELLE-DINOv3 | 10 | 0.368 | 0.504 | 7.6 |
| GAZELLE-DINOv3 | 15 | 0.368 | 0.504 | 8.5 |
| GAZELLE-DINOv3 | 29.97 | 0.368 | 0.503 | 12.0 |
| PaGE | 1 | 0.453 | 0.582 | 5.4 |
| PaGE | 10 | **0.499** | **0.613** | 9.1 |
| PaGE | 15 | **0.499** | **0.613** | 10.8 |
| PaGE | 29.97 | 0.498 | 0.612 | 16.3 |

- The gaze model matters most: PaGE beats GAZELLE and GAZELLE-DINOv3 by 0.12-0.14 κ in all 12 sessions.
- Head boxes from pose keypoints (`yolo-pose`) work as well as detected faces (all four within 0.011 κ) and need no extra model. Face detectors only add time; RetinaFace and MediaPipe are the slowest.
- 10 FPS gives the same agreement as 15 FPS and as every frame, and is about 15% faster; 1 FPS keeps about 90% of it.
- Gaze point smoothing (default 0.1 s) adds about 0.02 macro-F1 and 0.01-0.02 κ, mainly by keeping short *none* intervals intact, and cuts label switches from 56 to 36 per minute with the default settings, close to the 35 of the human annotators.
- Rendering videos adds about 1.7 minutes per session for gaze points (`point`) and 5.3 minutes with per-person heatmaps (`both`).
- Agreement is much higher for the person facing the camera than for people seen from the side. With the default settings:

| Participant | Cohen's κ | Macro-F1 |
|---|---|---|
| A (left, seen from the side) | 0.388 | 0.546 |
| B (middle, facing the camera) | 0.734 | 0.811 |
| C (right, seen from the side) | 0.413 | 0.547 |

  When A or C look at neither of the others, about half of these frames are labeled as looking at B, whose head lies on their line of sight in the image; EAGLE labels *none* in 16% (A) and 9% (C) of frames, against 40% and 35% in the human annotation.

## Speed Tips
- Use `cuda:*` on NVIDIA GPUs, or `mps` on Apple Silicon when available.
- Lower stage FPS values, especially for stages other than gaze, to reduce repeated detection work.
- `yolo-pose` skips face detection altogether, and `scrfd` is the fastest face detector.
- The gaze model runs on several frames at once, in float16 on CUDA (`gaze_half_precision=True` by default); on CUDA this is about 3x faster than frame by frame in float32 with the same results. On Apple MPS it stays in float32: on an M3, float16 moved the heatmap peak by up to 50 px on the 64x64 heatmap (GAZELLE-DINOv3) and was not faster.
- On Apple MPS, attention layers use plain matrix multiplications instead of PyTorch's SDPA kernel, which made the gaze models 25-30% faster on an M3 with the same results.
- On Apple Silicon (`mps`), YOLO, RetinaFace and PaGE run through Core ML (YOLO and RetinaFace on the Neural Engine, PaGE on the GPU). On an M3 MacBook Air this cut a 20-second, 3-person clip at 15 FPS from 6:23 to 1:50 with the same tracks and gaze points (person box IoU 0.996, PaGE heatmap peaks within 2 cells of PyTorch). The models are converted once on first use (a few minutes) and cached in `~/.EAGLE/coreml`. Set `EAGLE_DISABLE_COREML=1` to use PyTorch only; YOLO and RetinaFace then run in float16 on MPS.
- Person and object tracking run YOLO on 16 frames at a time, in float16 on CUDA; on our benchmark this halved the tracking time with the same results.
- If you only need the CSV and ELAN outputs, turn off `Render visualization videos` (`render_video=False`) to skip drawing and encoding the annotated videos.

## Output Files
Current outputs can include:

- `persons.csv`
  - Smoothed person tracking results after merging duplicate and ID-switched tracks (used by later stages; the merges are listed in `.persons_meta.json`)
- `persons_raw.csv`
  - Smoothed person tracking results before that post-processing
- `.persons_meta.json`
  - Metadata used to validate person cache reuse
- `objects.csv`
  - Smoothed non-person object tracking results
- `.objects_meta.json`
  - Metadata used to validate object cache reuse
- `faces.csv`
  - Face detection boxes assigned to person tracks
- `.faces_meta.json`
  - Metadata used to validate face cache reuse
- `gaze.csv`
  - Gaze points (interpolated and smoothed, see `Gaze point smoothing`), in/out probabilities, and off-screen direction fields
- `gaze_heatmaps.npz`
  - Cached gaze heatmaps of the sampled frames (float16; the frames in between are re-interpolated when the cache is reused)
- `.gaze_meta.json`
  - Metadata used to validate gaze cache reuse
- `annotation.csv`
  - ELAN-style gaze segments or single-image labels
- `all_points.jpg`
  - Point visualization for image input
- `all_points.mp4`
  - Point visualization for video input
- `person_<track_id>_heatmap.jpg`
  - Per-person heatmap output for image input
- `person_<track_id>_heatmap.mp4`
  - Per-person heatmap output for video input

By default the videos contain only the frames on which gaze was estimated, at the gaze frame rate (e.g., 10 FPS by default), so every drawn gaze point is a model estimate. Turn off `Render only the frames with estimated gaze` (`render_estimated_frames_only=False` in Python) to draw every frame, with interpolated gaze points in between. Either way the videos keep the input's length and audio. `gaze.csv` and `annotation.csv` still cover every frame.

Temporary folders such as `temp/` and `heatmaps/` are removed after export.

## CSV Contents
`persons.csv` columns:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`objects.csv` columns:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`faces.csv` columns:

- `frame_idx`
- `track_id`
- `face_detected`
- `face_conf`
- `face_x1`, `face_y1`, `face_x2`, `face_y2`

`gaze.csv` columns:

- `frame_idx`
- `track_id`
- `gaze_detected`
- `inout`
- `x_gaze`, `y_gaze`
- `offscreen_direction`
- `offscreen_yaw`
- `offscreen_pitch`

`annotation.csv` columns:

- `tier`
- `start_time`
- `end_time`
- `gaze`

## Custom Gaze Models

You can use your own fine-tuned GAZELLE models instead of the official pretrained model.

### Directory Structure

Custom models are automatically discovered from `~/.EAGLE/custom/gaze/`:

```
~/.EAGLE/
├── custom/
│   ├── gaze/          # Custom gaze models (implemented)
│   ├── person/        # For future person detection models
│   ├── object/        # For future object detection models
│   ├── face/          # For future face detection models
│   └── headpose/      # For future head pose detection models
└── [cache & models]
```

### Usage

1. **Place your fine-tuned model:**
   ```bash
   cp path/to/your/model.pt ~/.EAGLE/custom/gaze/my_custom_model.pt
   ```

2. **Select in GUI:**
   - Open EAGLE
   - Under "Detailed Settings" → "Gaze detection backend"
   - Your model `my_custom_model` will appear as a selectable option

3. **Use in Python code:**
   ```python
   from eaglegaze import EAGLE
   from eaglegaze.types import PipelineConfig
   
   eagle = EAGLE()
   config = PipelineConfig(
       media_path="input.mp4",
       output_dir="output",
       gaze_detection_backend="my_custom_model",  # Use by model name
       # ... other settings ...
   )
   eagle.run(config)
   ```

### Training Custom Models

To fine-tune GAZELLE on your own data:

1. **Use ADOSGazeAnnotation or a similar annotation tool** to create labeled gaze data
2. **Train with GazeLLE:**
   - See: https://github.com/fkryan/gazelle
3. **Export the best checkpoint as `.pt`** and place it in `~/.EAGLE/custom/gaze/`

### Format Requirements

- File format: `.pt` (PyTorch checkpoint)
- Model type: GAZELLE-compatible (DINOv2-based gaze estimation model)
- Architecture: Must have the same input/output signature as the official model

## Realtime Gaze Server

`eaglegaze-realtime` estimates gaze from a live camera one frame at a time. It sends who is looking at whom to another program, such as a dialogue system or a robot. A browser page shows the result and holds the settings. The server comes with the Python package only, not with the desktop app.

<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-interface-en.png" alt="EAGLE realtime gaze server" width="90%" />
</p>

```bash
eaglegaze-realtime                                   # choose the source and settings in the browser
eaglegaze-realtime --source 0                        # start at once on camera 0
eaglegaze-realtime --source sample/robot.mp4 --loop  # the sample video, played back in real time
```

The server prints its URL (http://127.0.0.1:8770 by default). From the page you can do the following:

- Choose the source: a camera on the server, a video file, a stream URL, or the browser's own camera.
- Start, pause, or stop the server.
- Drag on the image to mark the robot.

Settings take effect at once. **Save** writes them to `~/.EAGLE/realtime_config.json`, or to the file given by `--config`. If a source is given by `--source` or in the config file, processing starts at once, and the page is still available for monitoring and changes. A video file plays at its real speed: frames that pass while one frame is being processed are skipped, as with a camera. For debugging, the page can play a soft chime while anyone looks at the robot. On a remote GPU server, forward the port with `ssh -N -L 8770:localhost:8770 user@gpu-server`.

### Using the page

![Realtime step 1: choose the source and start](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step1-en.png)

Choose the source, give the camera index, file path or URL, and press **Start**. A video file can be played in a loop. **Pause** stops processing without stopping the server.

![Realtime step 2: mark the robot and choose the targets](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step2-en.png)

Drag on the image around the robot. Gaze inside this box counts as looking at the robot. **Targets** switches between faces, robot and other, and the same with body parts.

![Realtime step 3: watch the targets and events](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step3-en.png)

The image shows each person's gaze point and target as EAGLE draws them. The table gives each person's current target, and the log lists the same events that other programs receive from `/events`. Under **Debug**, a chime can play while someone looks at the robot. **Save settings** keeps the settings for the next start.

The server keeps EAGLE's processing light enough for a live stream:

- persons are tracked with YOLO pose;
- head boxes come from the pose keypoints, without a face detector;
- gaze heatmaps come from PaGE;
- gaze points are smoothed over the past 0.1 s;
- targets are chosen and drawn with EAGLE's own rules.

These are processed frames per second for `sample/robot.mp4` (three persons):

| GPU | Frames per second |
| --- | ---: |
| RTX 3090 | about 10 |
| A100 | about 13 |
| L40S | about 28 |

In the default **face** mode, a target is one of the following:

- a person's face (`person 2's face`);
- the robot (`robot`);
- `other`, for gaze anywhere else or out of the frame.

**Body** mode also reports body parts, the gazer's own body, and EAGLE's off-screen directions. Person IDs come from the tracker and are not tied to participants, so map them to participants in the receiving program, for example by their boxes. A new target is announced once the previous one has been absent for `stable_frames` processed frames (3 by default).

API for other programs:

| Endpoint | Content |
| --- | --- |
| `GET /events` | Server-Sent Events. `gaze`: target shifts and mutual-gaze start and end. `status`: state and speed. With `?frames=1`, also `frame`: every frame's full result. |
| `GET /state` | The latest frame's result. |
| `POST /frame` | Push a JPEG or PNG frame while the source is `push`. The optional `X-Timestamp` header gives the capture time in seconds. |
| `POST /start`, `/pause`, `/config`, `/save`, `/reset`, `/shutdown` | Control, as used by the page. |

`gaze` events look like these:

```json
{"type": "gaze_shift", "gazer": "3",
 "from": {"type": "person", "id": "2", "part": "face", "label": "person 2's face"},
 "to": {"type": "robot", "id": "robot", "part": null, "label": "robot"},
 "gazer_box": [0, 43, 378, 717], "gazer_face": [122, 120, 236, 257],
 "message": "person 3 -> robot", "frame": 1618, "timestamp": 197.25, "latency_ms": 102.1}
{"type": "mutual_gaze_end", "persons": ["2", "3"], "message": "persons 2 and 3 stop looking at each other",
 "frame": 1618, "timestamp": 197.25, "latency_ms": 102.1}
```

```python
import json, urllib.request

with urllib.request.urlopen("http://127.0.0.1:8770/events") as stream:
    for line in stream:
        if line.startswith(b"data: "):
            print(json.loads(line[6:]))
```

The engine can also be used without the server, one frame at a time:

```python
from eaglegaze.realtime import EngineConfig, RealtimeGazeEngine

engine = RealtimeGazeEngine(EngineConfig(robot_box=(380, 285, 855, 724)))
result = engine.process(frame_bgr, timestamp)  # persons, targets, and events of this frame
annotated = engine.render(frame_bgr)           # the frame drawn as EAGLE draws its videos
```

Run `eaglegaze-realtime --help` for all options. The server has no login of its own, and the page can open files on the server by path. It listens on localhost only; use an SSH tunnel rather than opening the port to the network.

## Development Entry Points
- [`app.py`](https://github.com/Taiga-Mori/EAGLE/blob/main/app.py)
  - local browser UI and launcher
- [`eaglegaze/pipeline.py`](https://github.com/Taiga-Mori/EAGLE/blob/main/eaglegaze/pipeline.py)
  - Main Python API facade

Minimal code usage:

```python
from eaglegaze import EAGLE

eagle = EAGLE()
eagle.preprocess(
    input_path="input.mp4",
    output_dir="output_dir",
    person_target_fps=10,
    object_target_fps=10,
    face_target_fps=10,
    gaze_target_fps=10,
    head_pose_target_fps=10,
    person_det_thresh=0.5,
    object_det_thresh=0.5,
    face_det_thresh=0.5,
    gaze_det_thresh=0.5,
    person_detection_backend="yolo26x-pose",
    object_detection_backend="yolo26x",
    face_detection_backend="scrfd",
    gaze_detection_backend="page_vitb",
    head_pose_detection_backend="gat",
    device="cpu",
    visualization_mode="point",
    person_part_min_conf=0.0,
    person_max_switch_gap=15,
)
results = eagle.run_all()
```

## Disclaimer
- Use this software at your own risk.
- EAGLE does not guarantee correctness of detections, gaze estimates, target assignments, or exported annotations.
- Final responsibility for review and correction remains with the user.

## License
The EAGLE application and its source code are licensed under `AGPL-3.0-or-later`, which permits commercial as well as non-commercial use subject to its terms. See [LICENSE](https://github.com/Taiga-Mori/EAGLE/blob/main/LICENSE). When reporting work that uses EAGLE, please cite EAGLE using the repository's [citation information](https://github.com/Taiga-Mori/EAGLE/blob/main/CITATION.cff).

Model code and weights have their own licenses. Commercial use of the EAGLE application does not grant commercial-use rights to any model; check the terms of each model you use, including the default models. Models downloaded at run time are distributed under their own licenses:

- GAZELLE, GAZELLE-DINOv3, and PaGE code and weights: MIT License.
- GAZELLE-DINOv3 and PaGE weights include or are derived from DINOv3, so the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) also applies (e.g., include the license when redistributing, acknowledge DINOv3 in publications, no military use).
- SCRFD weights come from InsightFace, whose pretrained models are provided for non-commercial research purposes only.
- GaT weights and the Omnivore Swin3D code are licensed under CC BY-NC 4.0 (non-commercial use only).

## Acknowledgements
- Ultralytics YOLO
  - https://docs.ultralytics.com/
- BoT-SORT
  - https://github.com/NirAharon/BoT-SORT
- MediaPipe
  - https://developers.google.com/mediapipe
- RetinaFace
  - https://github.com/serengil/retinaface
- GAZELLE
  - https://github.com/fkryan/gazelle
- GAZELLE-DINOv3
  - https://github.com/PINTO0309/gazelle-dinov3
- PaGE
  - https://github.com/OctopusWen/PaGE
- DINOv3
  - https://github.com/facebookresearch/dinov3
- SCRFD (InsightFace)
  - https://github.com/deepinsight/insightface
- GaT / ST-WSGE (3D gaze estimation)
  - https://github.com/idiap/gaze3d
- L2CS-Net
  - https://github.com/Ahmednull/L2CS-Net
- MobileOne gaze-estimation weights
  - https://github.com/yakhyo/gaze-estimation
