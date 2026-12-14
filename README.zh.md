# EAGLE
<p align="center">
  <em><strong>E</strong>nd-to-end <strong>A</strong>utomatic <strong>G</strong>aze <strong>L</strong>ab<strong>E</strong>ling tool for interaction studies</em>
</p>

<p align="center">
  <img src="assets/icon_name_trans.png" alt="EAGLE app icon" width="280" />
</p>

## 语言

- [English](README.md)
- [日本語](README.ja.md)
- [简体中文](README.zh.md)
- [한국어](README.ko.md)
- [Español](README.es.md)

## 概述
EAGLE 是一个基于本地浏览器 的视线标注辅助工具，用于图像和视频分析。它结合了：

- 使用 YOLO pose 进行人物跟踪
- 使用 YOLO detection 进行非人物对象跟踪
- 默认使用 SCRFD 进行人脸检测，也可以选择 RetinaFace 或 MediaPipe，或由姿态关键点生成头部框
- 默认使用 PaGE 进行视线热力图估计，也可以选择 GAZELLE 或 GAZELLE-DINOv3
- 默认使用 GaT 进行画面外方向估计，也可以选择 L2CS-Net 或 MobileOne gaze
- CSV 导出以及带标注的图像/视频导出

EAGLE 是标注辅助工具，并不保证输出就是真实标注。在用于研究、分析、报告或决策之前，必须检查并验证所有输出。

## 输出示例
<p align="center">
  <img src="assets/book.gif" alt="EAGLE example output: book" width="31%" />
  <img src="assets/interview.gif" alt="EAGLE example output: interview" width="31%" />
  <img src="assets/three.gif" alt="EAGLE example output: three people" width="31%" />
</p>

## GUI 示例
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-interface-zh.png" alt="EAGLE GUI example" width="90%" />
</p>

## 快速开始

安装 Python 3.10 或更高版本，然后安装 EAGLE 并启动本地浏览器界面：

```bash
python -m pip install eaglegaze
eaglegaze
```

`eaglegaze` 会显示 URL 并打开浏览器。在远程服务器上使用 `--no-browser`，通过 SSH 转发端口。界面可以访问本地文件，因此仅允许可信用户连接。模型权重在首次需要时下载到 `~/.EAGLE/`。

### 桌面应用

macOS（Apple Silicon）和 Windows 的预构建应用可从 [GitHub Releases](https://github.com/Taiga-Mori/EAGLE/releases) 获取。macOS 请下载 `EAGLE-macos-arm64.zip`，解压后打开 EAGLE。Windows 有两个版本：

- `EAGLE-windows-x64-cpu.zip` 使用 CPU 运行，任何电脑都能用。
- `EAGLE-windows-x64-gpu.7z` 通过 CUDA 使用 NVIDIA GPU，只需要支持 CUDA 12.8 的 NVIDIA 驱动（570 或更高版本）。文件太大时会分卷（`.7z.001`、`.7z.002`……）：把所有分卷下载到同一文件夹，用 [7-Zip](https://www.7-zip.org/) 解压 `.7z.001` 即可合并。

在 Windows 上解压后运行 `EAGLE\EAGLE.exe`。请完整保留解压出的 `EAGLE` 文件夹：`EAGLE.exe` 需要旁边的 `_internal` 文件夹（里面是 Python 和所有库）。可以把整个文件夹移到任意位置；想从桌面或开始菜单启动时，请创建 `EAGLE.exe` 的快捷方式（右键 → 显示更多选项 → 创建快捷方式），不要只移动 exe。

应用尚未签名，首次启动时系统可能显示警告。

`python -m pip install "eaglegaze[desktop]"` 会添加 `eaglegaze-app`，用于在独立窗口中打开 EAGLE。若要从源码构建包含 Python 和依赖项的应用，请在目标系统上运行 `python -m pip install ".[desktop]" pyinstaller` 和 `python -m PyInstaller --noconfirm eagle.spec`。GitHub Actions 会构建并自检两个平台的应用。

## 当前系统的功能
对于每个输入图像或视频，当前流程可以：

- 从姿态检测结果中检测并跟踪人物
- 可选择保留所有 COCO 对象类别，或只保留选定类别
- 为每个被跟踪的人物检测一个人脸
- 估计视线热力图和视线点
- 推断 `left`、`up right`、`down`、`front` 等画面外方向标签（以人物自身方向为基准）
- 在 `annotation.csv` 中生成 ELAN 风格的视线片段
- 当设置仍然匹配时，复用各阶段缓存

对于人物检测，EAGLE 还会使用 pose keypoints，在可能时把视线分配到 face、head、torso、arms、legs 等身体部位。

## 支持的输入
- 图像: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`
- 视频: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.wmv`, `.webm`

## 下载
预构建应用包可从 GitHub Releases 获取：

- https://github.com/Taiga-Mori/EAGLE/releases

## 从源码开发
若要修改代码，请在源码目录中创建虚拟环境并安装依赖：

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

推荐 Python 版本：`3.10`

在 Google Colab（Python 3.12）上，请改为安装为 Colab 固定版本的依赖，然后重启会话：

```bash
pip install -r requirements-colab.txt
```

## 从源码启动
在源码目录中运行：

```bash
python app.py
```

启动器会在 http://127.0.0.1:8765 打开本地浏览器界面。远程服务器上运行 `python app.py --no-browser`，然后通过 `ssh -N -L 8765:localhost:8765 user@gpu-server` 转发端口。

输入文件使用服务器上的路径（直接输入或用文件浏览器选择），输出也写在服务器上。应用本身没有登录功能，请使用 SSH 隧道，而不要把端口开放到网络上。

## 首次运行和模型下载
首次使用时，EAGLE 可能会下载并缓存：

- 按需使用的 YOLO object 权重：`yolo26n.pt`、`yolo26s.pt`、`yolo26m.pt`、`yolo26l.pt` 或 `yolo26x.pt`
- `yolo26x-pose.pt`
- RetinaFace 预训练权重
- 选择 GAZELLE 或自定义 GAZELLE 模型时：GAZELLE torch.hub 文件
- 选择 SCRFD 时：SCRFD 权重（`scrfd_10g_bnkps.onnx`）
- 选择 GAZELLE-DINOv3 时：权重（`gazelle_dinov3_vitb16.pt`）和 DINOv3 模型代码
- PaGE：来自 Hugging Face（`Octopus1/page-vitb`）的权重和模型代码
- 选择 L2CS-Net 时：`L2CSNet_gaze360.pkl`
- 选择 MobileOne 时：`mobileone_s0.pt`
- GaT：权重（`gat_stwsge_gaze360_gf.ckpt`）和 Omnivore 的 Swin3D 代码
- ffmpeg（PATH 中没有支持 libx264 的 ffmpeg 时）：下载适合当前平台的静态构建（Linux 和 Windows 使用 BtbN，macOS 使用 Martin Riedl 的构建），保存到 `~/.EAGLE/ffmpeg/`

如果首次加载失败，请检查：

- 机器是否联网
- 是否能访问 GitHub / 模型托管端点
- 当前用户是否可以写入 `~/.EAGLE/`

## 应用工作流

### 1. 选择输入和输出

![步骤 1：选择输入和输出](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step1-zh.png)

输入运行 EAGLE 的机器上图像或视频的路径，或点击 **浏览** 选择。如果是视频，会显示预览。输出文件夹会自动填入去掉扩展名的输入路径，需要时可以修改。设备（NVIDIA GPU、Apple 芯片或 CPU）会自动检测。

### 2. 需要时修改设置

![步骤 2：需要时修改设置](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step2-zh.png)

**详细设置** 按阶段（视频采样、人物、物体、人脸、视线等）分组。点击各组旁边的 **?** 可以查看设置说明。大多数录像使用默认值即可，详见“[主要设置](#主要设置)”。

### 3. 运行分析

![步骤 3：运行分析](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step3-zh.png)

点击 **运行分析** 开始分析，进度条显示当前阶段。每个阶段都会缓存结果，因此修改设置后再次运行时，设置未变的阶段会被复用。

### 4. 查看结果

![步骤 4：查看结果](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step4-zh.png)

分析结束后，页面会显示所用时间和输出文件：人物、物体、人脸和视线的 CSV 文件，供 ELAN 使用的标注 CSV，以及标注视频。下方的摘要给出各阶段的耗时和人数，详见“[输出文件](#输出文件)”。

输出目录行为：

- 如果输入目录可写，输出父目录与输入文件的父目录相同。
- 如果输入目录只读（Docker `:ro` 挂载中常见），输出会回退到 `/app/output/<input_stem>`。
- 默认输出文件夹名是输入文件的 stem。
- 示例：
  - 输入: `/data/session01/test.mp4`
  - 可写父目录: `/data/session01/test`
  - 只读父目录回退: `/app/output/test`

## 主要设置

### Basic Settings
- `Input file`
  - macOS/Windows：可编辑字段，也可以由 `Browse` 填入。
  - Linux/Docker：可编辑字段（支持手动输入路径）。
- `Output folder name`
  - 在输入文件旁边创建的文件夹名称。
- `Device`
  - 当有多个 NVIDIA GPU 时使用 `cuda:0`, `cuda:1`, ...（否则使用 `mps` 或 `cpu`）。

### Inference
- `Person detection backend`
  - `yolo26x-pose`。
- `Object detection backend`
  - 选择 YOLO26 detection backend（`yolo26n`、`yolo26s`、`yolo26m`、`yolo26l` 或 `yolo26x`）。已下载的权重会保留在 `~/.EAGLE/` 中以便复用。
- `Face detection backend`
  - 默认是 `scrfd`（SCRFD）；使用 RetinaFace 时选择 `retinaface`，使用 MediaPipe 时选择 `mediapipe`。选择 `yolo-pose` 时不进行人脸检测，而是由 YOLO 姿态关键点（鼻子、眼睛、耳朵）生成头部框；它速度最快，在基准测试中与检测到的人脸效果相当。`retinaface` 和 `mediapipe` 会在根据姿态估计出的每个人头部周围放大裁剪的图像上检测人脸，能检测广角画面中的小脸，并且比在整帧上检测更快；`scrfd` 在整帧上检测。
- `Gaze detection backend`
  - 默认是 `page_vitb`（PaGE，DINOv3 ViT-B）；也可以选择 `gazelle`（官方 GAZELLE 预训练模型，DINOv2 ViT-L）、`gazelle_dinov3_vitb16`（GAZELLE-DINOv3，DINOv3 ViT-B），或放在 `~/.EAGLE/custom/gaze/` 中的微调 GAZELLE 模型。
- `Head pose detection backend`
  - 估计注视画面外的人的视线方向。默认是 `gat`（GaT，ST-WSGE，CVPR 2025）。GaT 从头部图像估计三维视线，因此即使人脸是侧面或背面也能估计。从人脸图像估计视线时选择 `l2cs`；使用之前的 MobileOne 模型时选择 `mobileone`。
- `Person threshold`, `Object threshold`, `Face threshold`, `Gaze threshold`
  - 分别用于人物姿态跟踪、非人物对象跟踪、人脸检测和视线 in/out 解释的阈值。
- `Visualization mode`
  - `point`（默认，绘制视线点的视频）、`both`（另外输出每人的热图视频）或 `heatmap`。渲染的视频保留输入视频的音频。
- `Heatmap alpha`
  - 热力图输出的叠加强度。
- `Gaze target radius (px)`
  - `0` 表示只用点进行目标分配。更大的值会使用视线点周围的圆形区域。
- `Person part distance scale`
  - 控制视线距离人物 keypoint 多远时仍可被视为对应身体部位。
- `Person part keypoint min confidence`
  - 用于身体部位分配的 pose keypoint confidence 下限。默认值为 `0.0`。
- `Reuse existing persons.csv/objects.csv/faces.csv/gaze.csv when available`
  - 当元数据仍匹配当前运行时，分别复用各阶段缓存。
- `Track all object classes`
  - 关闭时，可以明确选择要保留的 COCO 类别。

### Temporal Settings
- `Person smoothing window`
  - 人物框的平滑窗口。
- `Merge duplicate and switched person tracks`、`Duplicate track IoU`、`ID switch max gap (seconds)`
  - 仅限视频，默认开启。将框住同一人物的轨迹（在共同帧中至少 80% 的帧 IoU 不低于 0.6，或一个框位于另一个框内且头部位置一致）合并到较长的轨迹中；若某条轨迹在另一条轨迹结束后 3 秒内、在相同位置以相近大小出现，则视为其延续（ID 切换）并连接。中间的空缺通过插值补全。后处理前的轨迹保存在 `persons_raw.csv` 中，修改这些设置时只会重新执行后处理。
- `Min person duration for gaze estimation (fraction of video)`
  - 仅限视频，默认 0.5。后处理之后，出现时间少于视频全长该比例的人物轨迹（路过的人、残留的误检片段）会从 `persons.csv` 中移除：不对其进行视线估计，也不作为视线目标。如需保留所有人（例如视频中途有人进出），请设为 0。
- `Object smoothing window`
  - 跟踪对象框的平滑窗口。
- `Face smoothing window`
  - 插值后人脸框的平滑窗口。
- `Gaze point smoothing (seconds, 0=disabled)`
  - 仅限视频，默认 0.1。在确定注视目标之前，用以该长度为标准差的中心高斯滤波器在时间上平滑每个人的视线点。由于是中心滤波，可以去除短暂的跳变而不延迟视线转移。在我们的基准测试中，宏平均F1提高约 0.02，Cohen 的 κ 提高 0.01-0.02，标签切换次数减少三分之一到一半，接近人工标注；因果滤波器（指数平滑、One Euro）和标签层面的平滑没有效果。渲染视频、`gaze.csv` 和 `annotation.csv` 都使用平滑后的视线点。修改该值时会复用缓存的热力图，不会重新运行视线模型。
- `Person frame FPS`, `Object frame FPS`, `Face frame FPS`, `Gaze frame FPS`, `Head pose frame FPS`
  - 仅视频。每个阶段按所选 target FPS 运行，并写出自己的中间输出。所有阶段默认 10 FPS（若视频 FPS 更低则使用视频 FPS）；在我们的基准测试中，这与逐帧处理的一致性相同。

重要：

- 后续阶段的 FPS 可以在自身设置不变时调整，而不会使前序阶段缓存失效。Track、face、gaze 和 head pose 会在各阶段运行后进行插值或平滑。
- 在内部，target FPS 会根据源 FPS 转换为 frame stride。

### BoT-SORT
UI 暴露了 [`config/botsort.yaml`](config/botsort.yaml) 中的这些 tracker 设置：

- `track_high_thresh`
- `track_low_thresh`
- `new_track_thresh`
- `track_buffer`
- `match_thresh`
- `Enable ReID`
- `proximity_thresh`
- `appearance_thresh`

## 基准测试
我们在[千叶大学三人会话语料库](https://research.nii.ac.jp/src/en/Chiba3Party.html)的12个会话（三名就座参与者、一台广角摄像机、720x480、每个会话9.4分钟）上，将各配置与人工视线标注进行了比较。每名参与者每一帧的标签为其注视的另一名参与者（注视该人的脸部）或 *none*；标注者标为视线转移的帧不参与评估。时间为单块 NVIDIA GeForce RTX 3090 上每个会话的中位数，涵盖整个流程，包括人物跟踪（3.4分钟），但不包括视频渲染。头部框为 `YOLO pose` 时由姿态关键点生成（`yolo-pose`），其余由人脸检测器得到。

| 视线模型 | 头部框 | FPS | 视线点平滑 | Cohen's κ | 宏平均F1 | 时间（分钟） |
|---|---|---|---|---|---|---|
| PaGE | SCRFD | 10（默认） | 开 | 0.512 | 0.635 | 9.1 |
| PaGE | YOLO pose | 1 | 开 | 0.463 | 0.594 | 5.3 |
| PaGE | YOLO pose | 10 | 开 | **0.522** | 0.642 | 8.5 |
| PaGE | YOLO pose | 15 | 开 | **0.522** | **0.643** | 9.9 |
| PaGE | YOLO pose | 15 | 关 | 0.504 | 0.617 | 9.9 |
| PaGE | SCRFD | 15 | 关 | 0.499 | 0.613 | 10.9 |
| PaGE | RetinaFace | 15 | 关 | 0.497 | 0.610 | 15.6 |
| PaGE | MediaPipe | 15 | 关 | 0.494 | 0.606 | 18.1 |
| GAZELLE | YOLO pose | 15 | 关 | 0.380 | 0.511 | 8.3 |
| GAZELLE-DINOv3 | YOLO pose | 15 | 关 | 0.364 | 0.498 | 7.7 |

使用默认人脸检测器 SCRFD 时所有视线模型和帧率的结果（不使用视线点平滑，时间包括人物跟踪）：

| 视线模型 | FPS | Cohen's κ | 宏平均F1 | 时间（分钟） |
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

- 视线模型影响最大：PaGE 在全部12个会话中都比 GAZELLE 和 GAZELLE-DINOv3 高0.12-0.14 κ。
- 由姿态关键点生成的头部框（`yolo-pose`）与检测到的人脸效果相当（四种方式相差不超过0.011 κ），且无需额外模型。人脸检测器只会增加时间，其中 RetinaFace 和 MediaPipe 最慢。
- 10 FPS 与 15 FPS 及逐帧处理的一致性相同，且快约15%；1 FPS 保留了约90%的一致性。
- 视线点平滑（默认0.1秒）使宏平均F1提高约0.02、κ 提高0.01-0.02，主要是因为短暂的 *none* 区间不再被打断；在默认设置下，标签切换从每分钟56次减少到36次，接近人工标注的35次。
- 渲染视频时，每个会话在绘制视线点（`point`）时约增加1.7分钟，同时输出每人热图（`both`）时约增加5.3分钟。
- 正对摄像机的人的一致性远高于从侧面拍到的人。默认设置下的结果：

| 参与者 | Cohen's κ | 宏平均F1 |
|---|---|---|
| A（左侧，侧面） | 0.388 | 0.546 |
| B（中间，正对摄像机） | 0.734 | 0.811 |
| C（右侧，侧面） | 0.413 | 0.547 |

  当 A 或 C 没有看另外两人时，约一半的帧被判为在看 B，因为在画面中 B 的头部位于其视线延长线上；EAGLE 判为 *none* 的比例在 A 为16%、C 为9%，远低于人工标注的40%和35%。

## 加速提示
- 在 NVIDIA GPU 上使用 `cuda:*`；在 Apple Silicon 上如可用则使用 `mps`。
- 降低各阶段 FPS 可以减少重复检测工作，尤其是 gaze 以外的阶段。
- `yolo-pose` 完全跳过人脸检测；在人脸检测器中 `scrfd` 最快。
- 视线模型会一次处理多帧，在 CUDA 上使用 float16（默认 `gaze_half_precision=True`）；在 CUDA 上比逐帧 float32 推理快约 3 倍，结果相同。在 Apple MPS 上保持 float32：在 M3 上，float16 会使 64x64 热力图的峰值最多偏移 50 px（GAZELLE-DINOv3），而且并不更快。
- 在 Apple MPS 上，attention 层使用普通矩阵乘法而不是 PyTorch 的 SDPA 内核；在 M3 上视线模型快了 25-30%，结果相同。
- 在 Apple Silicon（`mps`）上，YOLO、RetinaFace 和 PaGE 通过 Core ML 运行（YOLO 和 RetinaFace 在神经网络引擎上，PaGE 在 GPU 上）。在 M3 MacBook Air 上，一段 3 人、20 秒、15 FPS 的视频从 6:23 缩短到 1:50，跟踪结果和视线点不变（人物框 IoU 0.996，PaGE 热力图峰值与 PyTorch 相差不超过 2 格）。模型在首次使用时转换一次（几分钟），并缓存在 `~/.EAGLE/coreml`。设置 `EAGLE_DISABLE_COREML=1` 可只使用 PyTorch；此时 YOLO 和 RetinaFace 在 MPS 上以 float16 运行。
- 人物和物体跟踪会让 YOLO 一次处理 16 帧，在 CUDA 上使用 float16；在我们的基准测试中，跟踪时间减半且结果相同。
- 如果只需要 CSV 和 ELAN 输出，可以关闭 `Render visualization videos`（`render_video=False`），跳过注释视频的绘制和编码。

## 输出文件
当前输出可能包括：

- `persons.csv`
  - 合并重复轨迹和 ID 切换后的平滑人物跟踪结果（供后续阶段使用；合并记录见 `.persons_meta.json`）
- `persons_raw.csv`
  - 上述后处理之前的平滑人物跟踪结果
- `.persons_meta.json`
  - 用于验证 person cache 复用的元数据
- `objects.csv`
  - 平滑后的非人物对象跟踪结果
- `.objects_meta.json`
  - 用于验证 object cache 复用的元数据
- `faces.csv`
  - 分配到人物 track 的人脸检测框
- `.faces_meta.json`
  - 用于验证 face cache 复用的元数据
- `gaze.csv`
  - 视线点（已插值并平滑，见 `Gaze point smoothing`）、in/out 概率和画面外方向字段
- `gaze_heatmaps.npz`
  - 采样帧的视线热力图缓存（float16；中间帧在复用缓存时重新插值）
- `.gaze_meta.json`
  - 用于验证 gaze cache 复用的元数据
- `annotation.csv`
  - ELAN 风格的视线片段或单图像标签
- `all_points.jpg`
  - 图像输入的点可视化
- `all_points.mp4`
  - 视频输入的点可视化
- `person_<track_id>_heatmap.jpg`
  - 图像输入的人物级热力图输出
- `person_<track_id>_heatmap.mp4`
  - 视频输入的人物级热力图输出

默认情况下，视频只包含估计了视线的帧，帧率与视线估计相同（默认 10 FPS），因此画出的每个视线点都是模型的估计值。关闭 `Render only the frames with estimated gaze`（Python 中为 `render_estimated_frames_only=False`）即可绘制所有帧，其间的视线点为插值结果。两种情况下视频的时长和音频都与输入相同。`gaze.csv` 和 `annotation.csv` 仍然覆盖所有帧。

`temp/` 和 `heatmaps/` 等临时文件夹会在导出后删除。

## CSV 内容
`persons.csv` 列：

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`objects.csv` 列：

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`faces.csv` 列：

- `frame_idx`
- `track_id`
- `face_detected`
- `face_conf`
- `face_x1`, `face_y1`, `face_x2`, `face_y2`

`gaze.csv` 列：

- `frame_idx`
- `track_id`
- `gaze_detected`
- `inout`
- `x_gaze`, `y_gaze`
- `offscreen_direction`
- `offscreen_yaw`
- `offscreen_pitch`

`annotation.csv` 列：

- `tier`
- `start_time`
- `end_time`
- `gaze`

## 实时视线服务器

`eaglegaze-realtime` 从实时摄像头画面中逐帧估计视线，并把谁在看谁发送给其他程序，例如对话系统或机器人。浏览器页面显示结果，也用于设置。该功能只包含在 Python 包中，桌面应用中没有。

<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-interface-zh.png" alt="EAGLE 实时视线服务器" width="90%" />
</p>

```bash
eaglegaze-realtime                                   # 在浏览器中选择输入和设置
eaglegaze-realtime --source 0                        # 立即使用摄像头 0 开始
eaglegaze-realtime --source sample/robot.mp4 --loop  # 按实际速度播放示例视频
```

服务器启动后会显示 URL（默认 http://127.0.0.1:8770）。在页面上可以：

- 选择输入：服务器上的摄像头、视频文件、流 URL 或浏览器的摄像头；
- 开始、暂停或停止服务器；
- 在图像上拖动以标出机器人的位置。

设置会立即生效。点击 **保存** 会写入 `~/.EAGLE/realtime_config.json`（如果指定了 `--config`，则写入该文件）。如果通过 `--source` 或配置文件指定了输入，启动后会立即开始处理，页面仍可用于监视和修改设置。视频文件按实际速度播放；处理一帧期间经过的帧会像摄像头一样被跳过。调试时，页面可以在有人看机器人期间播放柔和的提示音。在远程 GPU 服务器上，请用 `ssh -N -L 8770:localhost:8770 user@gpu-server` 转发端口。

### 页面的使用方法

![实时 步骤 1：选择输入并开始](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step1-zh.png)

选择输入类型，指定摄像头编号、文件路径或 URL，然后点击 **开始**。视频文件可以循环播放。**暂停** 只停止处理，不会停止服务器。

![实时 步骤 2：标出机器人并选择注视目标](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step2-zh.png)

在图像上拖动，框出机器人。注视点落在这个框内时，判定为在看机器人。**判定对象** 可以在“人脸、机器人、其他”和包含身体部位的判定之间切换。

![实时 步骤 3：查看注视目标和事件](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step3-zh.png)

图像上按 EAGLE 的画法显示每个人的注视点和注视目标。表格显示每个人当前的注视目标，日志列出与其他程序从 `/events` 收到的相同的事件。在 **调试** 中，可以在有人看机器人时播放提示音。**保存设置** 会让下次启动时使用相同的设置。

为了处理实时画面，服务器对 EAGLE 的处理做了以下精简：

- 用 YOLO pose 跟踪人物；
- 头部框由姿态关键点得到，不使用人脸检测器；
- 用 PaGE 估计视线热力图；
- 注视点在过去 0.1 秒内平滑；
- 注视目标的判定和绘制沿用 EAGLE 的规则。

在 `sample/robot.mp4`（三人）上每秒处理的帧数如下：

| GPU | 帧/秒 |
| --- | ---: |
| RTX 3090 | 约 10 |
| A100 | 约 13 |
| L40S | 约 28 |

在默认的 **face** 模式下，注视目标是以下之一：

- 某人的脸（`person 2's face`）；
- 机器人（`robot`）；
- `other`：其他位置或画面外。

**body** 模式还会给出身体部位、注视者自己的身体以及 EAGLE 的画面外方向。人物 ID 由跟踪器分配，与参与者没有固定对应关系，请在接收端根据人物框等信息对应到参与者。当之前的目标连续 `stable_frames` 个处理帧（默认 3）没有出现时，才会通知新的目标。

供其他程序使用的 API：

| 端点 | 内容 |
| --- | --- |
| `GET /events` | Server-Sent Events。`gaze`：注视目标的切换以及相互注视的开始和结束。`status`：状态和速度。加上 `?frames=1` 时，还会通过 `frame` 发送每一帧的完整结果。 |
| `GET /state` | 最新一帧的结果。 |
| `POST /frame` | 当输入为 `push` 时发送 JPEG 或 PNG 帧。可选的 `X-Timestamp` 头给出拍摄时间（秒）。 |
| `POST /start`, `/pause`, `/config`, `/save`, `/reset`, `/shutdown` | 页面使用的控制接口。 |

`gaze` 事件示例：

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

也可以不使用服务器，直接逐帧调用引擎：

```python
from eaglegaze.realtime import EngineConfig, RealtimeGazeEngine

engine = RealtimeGazeEngine(EngineConfig(robot_box=(380, 285, 855, 724)))
result = engine.process(frame_bgr, timestamp)  # 本帧的人物、注视目标和事件
annotated = engine.render(frame_bgr)           # 与 EAGLE 视频相同的绘制
```

运行 `eaglegaze-realtime --help` 查看所有选项。服务器没有登录功能，页面可以按路径打开服务器上的文件。它只监听 localhost；请使用 SSH 隧道，不要把端口开放到网络上。

## 开发入口
- [`app.py`](app.py)
  - 本地浏览器 UI 和启动器
- [`main.py`](main.py)
  - 最小本地 smoke-test 入口
- [`eaglegaze/pipeline.py`](eaglegaze/pipeline.py)
  - 主 Python API facade

最小代码用法：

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

## 免责声明
- 使用本软件需自行承担风险。
- EAGLE 不保证检测、视线估计、目标分配或导出标注的正确性。
- 最终审查和修正责任由用户承担。

## 许可证
EAGLE 应用本体及源代码采用 `AGPL-3.0-or-later` 许可证，遵守其条款即可用于商业或非商业用途。许可证全文见 [LICENSE](LICENSE)。发表使用 EAGLE 的成果时，请按照[引用信息](CITATION.cff)引用 EAGLE。

模型代码和权重适用各自的许可证。EAGLE 本体允许商业使用，并不代表模型也允许商业使用；请核对所用每个模型（包括默认模型）的条款。运行时下载的模型主要受以下条款约束：

- GAZELLE、GAZELLE-DINOv3 和 PaGE 的代码与权重：MIT License。
- GAZELLE-DINOv3 和 PaGE 的权重包含或源自 DINOv3，因此还适用 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)（例如再分发时附带许可证、在论文中注明使用 DINOv3、禁止军事用途）。
- SCRFD 权重来自 InsightFace，其预训练模型仅供非商业研究用途。
- GaT 权重和 Omnivore 的 Swin3D 代码采用 CC BY-NC 4.0 许可证（仅限非商业用途）。

## 致谢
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
