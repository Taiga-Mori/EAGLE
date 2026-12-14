# EAGLE
<p align="center">
  <em><strong>E</strong>nd-to-end <strong>A</strong>utomatic <strong>G</strong>aze <strong>L</strong>ab<strong>E</strong>ling tool for interaction studies</em>
</p>

<p align="center">
  <img src="assets/icon_name_trans.png" alt="EAGLE app icon" width="280" />
</p>

## 언어

- [English](README.md)
- [日本語](README.ja.md)
- [简体中文](README.zh.md)
- [한국어](README.ko.md)
- [Español](README.es.md)

## 개요
EAGLE은 이미지와 동영상 분석을 위한 로컬 브라우저 기반 시선 주석 지원 도구입니다. 다음 기능을 결합합니다.

- YOLO pose를 이용한 사람 추적
- YOLO 검출을 이용한 사람 이외의 물체 추적
- 얼굴 검출: 기본값은 SCRFD이며, RetinaFace와 MediaPipe, 또는 자세 키포인트에서 구한 머리 상자도 사용할 수 있습니다
- 시선 히트맵 추정: 기본값은 PaGE이며, GAZELLE과 GAZELLE-DINOv3도 사용할 수 있습니다
- 화면 밖 방향 추정: 기본값은 GaT이며, L2CS-Net과 MobileOne도 사용할 수 있습니다
- CSV 내보내기와 주석이 그려진 이미지·동영상 내보내기

EAGLE은 주석 작업을 돕는 도구이며, 결과가 정답임을 보장하지 않습니다. 연구, 분석, 보고, 의사 결정에 사용하기 전에 모든 출력을 반드시 직접 확인하고 검증하세요.

## 출력 예시
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/book.gif" alt="EAGLE example output: book" width="31%" />
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/interview.gif" alt="EAGLE example output: interview" width="31%" />
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/assets/three.gif" alt="EAGLE example output: three people" width="31%" />
</p>

## GUI 예시
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-interface-en.png" alt="EAGLE GUI example" width="90%" />
</p>

화면은 한국어로도 표시할 수 있습니다(오른쪽 위의 언어 메뉴). README의 화면 이미지는 영어판입니다.

## 빠른 시작

Python 3.10 이상을 설치한 뒤 EAGLE을 설치하고 로컬 브라우저 UI를 실행합니다.

```bash
python -m pip install eaglegaze
eaglegaze
```

`eaglegaze`는 주소를 출력하고 브라우저를 엽니다. 원격 서버에서는 `--no-browser`를 붙이고 SSH로 포트를 전달하세요. 화면에서 로컬 파일을 읽을 수 있으므로 신뢰할 수 있는 사용자만 접근할 수 있게 하세요. 모델 가중치는 처음 필요할 때 내려받아 `~/.EAGLE/`에 저장됩니다.

### 데스크톱 앱

macOS(Apple Silicon)와 Windows용 빌드된 앱은 [GitHub Releases](https://github.com/Taiga-Mori/EAGLE/releases)에서 받을 수 있습니다. macOS에서는 `EAGLE-macos-arm64.zip`을 내려받아 풀고 EAGLE을 여세요. Windows용은 두 가지입니다.

- `EAGLE-windows-x64-cpu.zip`은 CPU로 동작하며 어떤 PC에서나 쓸 수 있습니다.
- `EAGLE-windows-x64-gpu.7z`는 CUDA로 NVIDIA GPU를 씁니다. CUDA 12.8을 지원하는 NVIDIA 드라이버(버전 570 이상)만 있으면 됩니다. 파일 하나에 담기지 않을 때는 `.7z.001`, `.7z.002`…로 나뉘어 있습니다. 모든 조각을 같은 폴더에 내려받고 `.7z.001`을 [7-Zip](https://www.7-zip.org/)으로 풀면 하나로 합쳐집니다.

Windows에서는 압축을 풀고 `EAGLE\EAGLE.exe`를 실행하세요. 압축을 푼 `EAGLE` 폴더는 통째로 쓰세요. `EAGLE.exe`는 옆에 있는 `_internal` 폴더(Python과 모든 라이브러리가 들어 있음)가 있어야 실행됩니다. 폴더째라면 어디로든 옮길 수 있습니다. 바탕 화면이나 시작 메뉴에서 실행하려면 exe만 옮기지 말고 `EAGLE.exe`의 바로 가기(오른쪽 클릭 → 추가 옵션 표시 → 바로 가기 만들기)를 두세요.

앱은 서명되어 있지 않으므로 처음 실행할 때 macOS나 Windows가 경고를 표시할 수 있습니다.

`python -m pip install "eaglegaze[desktop]"`로 설치하면 `eaglegaze-app`이 추가되어 EAGLE을 전용 창에서 엽니다. Python과 의존 라이브러리를 포함한 앱을 만들려면, 대상 OS에서 소스를 받은 폴더에서 `python -m pip install ".[desktop]" pyinstaller`와 `python -m PyInstaller --noconfirm eagle.spec`를 실행하세요. GitHub Actions에서도 두 OS의 앱을 빌드하고 자체 점검합니다.

## 현재 시스템이 하는 일
입력된 각 이미지나 동영상에 대해 현재 파이프라인은 다음을 할 수 있습니다.

- 자세 검출 결과로 사람을 검출하고 추적
- COCO 물체 클래스를 모두 유지하거나 선택한 클래스만 유지(선택 사항)
- 추적된 사람마다 얼굴을 하나 검출
- 시선 히트맵과 시선 점을 추정
- `left`, `up right`, `down`, `front` 같은 화면 밖 방향 라벨을 추론(사람 기준 방향)
- `annotation.csv`에 ELAN 형식의 시선 구간을 생성
- 설정이 같으면 단계별 캐시를 재사용

사람 검출에 대해서는 가능하면 자세 키포인트를 이용해 시선을 얼굴, 머리, 몸통, 팔, 다리 같은 신체 부위에도 할당합니다.

## 지원하는 입력
- 이미지: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`
- 동영상: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.wmv`, `.webm`

## 다운로드
빌드된 앱 번들은 GitHub Releases에서 받을 수 있습니다.

- https://github.com/Taiga-Mori/EAGLE/releases

## 소스에서 개발하기
코드를 수정하려면 소스를 받은 폴더에서 가상 환경을 만들고 의존성을 설치하세요.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

권장 Python 버전: `3.10`

Google Colab(Python 3.12)에서는 대신 Colab용으로 버전을 고정한 의존성을 설치하고 세션을 다시 시작하세요.

```bash
pip install -r requirements-colab.txt
```

## 소스에서 실행하기
소스를 받은 폴더에서:

```bash
python app.py
```

8765번 포트에서 로컬 브라우저 UI가 시작됩니다. 옵션은 `python app.py --help`로 확인하세요.

### 원격 GPU 서버에서 쓰기

서버에서 `python app.py --no-browser`를 실행합니다. `ssh -N -L 8765:localhost:8765 user@gpu-server`로 포트를 전달한 뒤, 로컬에서 http://localhost:8765 를 여세요.

입력 파일은 서버의 경로이며(직접 입력하거나 파일 브라우저로 선택), 출력도 서버에 저장됩니다. 앱에는 자체 로그인이 없으므로 포트를 네트워크에 열지 말고 SSH 터널을 사용하세요.

## 첫 실행과 모델 다운로드
처음 사용할 때 EAGLE은 다음을 내려받아 캐시할 수 있습니다.

- 필요에 따라 YOLO 물체 가중치: `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt`, `yolo26x.pt`
- `yolo26x-pose.pt`
- RetinaFace 사전 학습 가중치
- GAZELLE 또는 사용자 지정 GAZELLE 모델을 선택했을 때 GAZELLE의 torch.hub 파일
- SCRFD를 선택했을 때 SCRFD 가중치(`scrfd_10g_bnkps.onnx`)
- GAZELLE-DINOv3을 선택했을 때 GAZELLE-DINOv3 가중치(`gazelle_dinov3_vitb16.pt`)와 DINOv3 모델 코드
- Hugging Face의 PaGE 가중치와 모델 코드(`Octopus1/page-vitb`)
- L2CS-Net을 선택했을 때 `L2CSNet_gaze360.pkl`
- MobileOne을 선택했을 때 `mobileone_s0.pt`
- GaT 가중치(`gat_stwsge_gaze360_gf.ckpt`)와 Omnivore Swin3D 코드
- PATH에 libx264를 지원하는 ffmpeg가 없을 때 플랫폼용 정적 빌드 ffmpeg(Linux와 Windows는 BtbN 빌드, macOS는 Martin Riedl 빌드). `~/.EAGLE/ffmpeg/`에 저장됩니다

첫 실행에서 불러오기에 실패하면 다음을 확인하세요.

- 컴퓨터가 인터넷에 연결되어 있는지
- GitHub와 모델 호스팅 서버에 접속할 수 있는지
- 현재 사용자가 `~/.EAGLE/`에 쓸 수 있는지

## 앱 사용 순서

### 1. 입력과 출력 선택

![1단계: 입력과 출력 선택](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step1-en.png)

EAGLE이 실행 중인 컴퓨터의 이미지나 동영상 경로를 입력하거나 **찾아보기**로 선택합니다. 동영상은 미리보기가 표시됩니다. 출력 폴더는 입력 경로에서 확장자를 뺀 이름으로 자동 입력되며, 필요하면 바꾸세요. 장치(NVIDIA GPU, Apple silicon, CPU)는 자동으로 감지됩니다.

### 2. 필요하면 설정 변경

![2단계: 필요하면 설정 변경](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step2-en.png)

**상세 설정**은 동영상 샘플링, 사람, 물체, 얼굴, 시선 등 단계별로 설정을 묶어 보여 줍니다. 각 묶음 옆의 **?**에서 설정 설명을 볼 수 있습니다. 대부분의 녹화에는 기본값으로 충분합니다. [주요 설정](#주요-설정)을 참고하세요.

### 3. 분석 실행

![3단계: 분석 실행](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step3-en.png)

**분석 실행**을 누르면 분석이 시작되고, 진행 막대에 현재 단계가 표시됩니다. 각 단계는 결과를 캐시하므로, 설정을 바꿔 다시 실행하면 설정이 바뀌지 않은 단계는 재사용됩니다.

### 4. 결과 확인

![4단계: 결과 확인](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step4-en.png)

실행이 끝나면 걸린 시간과 출력 파일이 표시됩니다. 사람, 물체, 얼굴, 시선의 CSV 파일, ELAN용 주석 CSV, 주석이 그려진 동영상입니다. 그 아래 요약에는 단계별 소요 시간과 사람 수가 나옵니다. [출력 파일](#출력-파일)을 참고하세요.

출력 폴더의 위치:

- 입력 폴더에 쓸 수 있으면, 출력 폴더는 입력 파일과 같은 폴더 안에 만들어집니다.
- 입력 폴더가 읽기 전용이면(Docker의 `:ro` 마운트에서 흔함), 출력은 `/app/output/<input_stem>`에 저장됩니다.
- 기본 출력 폴더 이름은 입력 파일 이름(확장자 제외)입니다.
- 예:
  - 입력: `/data/session01/test.mp4`
  - 쓸 수 있는 경우: `/data/session01/test`
  - 읽기 전용인 경우: `/app/output/test`

## 주요 설정

### Basic Settings
- `Input file`
  - macOS/Windows: **찾아보기**로 채울 수 있는 편집 가능한 입력란.
  - Linux/Docker: 편집 가능한 입력란(경로 직접 입력 가능).
- `Output folder name`
  - 입력 파일 옆에 만들어지는 폴더.
- `Device`
  - NVIDIA GPU가 여러 개 있으면 `cuda:0`, `cuda:1`, ...를 사용합니다(없으면 `mps` 또는 `cpu`).

### Inference
- `Person detection backend`
  - `yolo26x-pose`.
- `Object detection backend`
  - YOLO26 검출 백엔드(`yolo26n`, `yolo26s`, `yolo26m`, `yolo26l`, `yolo26x`)를 선택합니다. 내려받은 가중치는 `~/.EAGLE/`에 보관되어 재사용됩니다.
- `Face detection backend`
  - 기본값은 `scrfd`(SCRFD)이며, RetinaFace는 `retinaface`, MediaPipe를 쓰려면 `mediapipe`, 얼굴 검출을 건너뛰고 YOLO pose 키포인트(코, 눈, 귀)에서 머리 상자를 구하려면 `yolo-pose`를 선택합니다. `yolo-pose`가 가장 빠르며, 벤치마크에서 검출된 얼굴과 같은 수준의 결과를 냈습니다. `retinaface`와 `mediapipe`는 자세로 추정한 각 사람의 머리 주변을 넓게 잘라 실행하므로, 넓은 화면의 작은 얼굴도 찾을 수 있고 프레임 전체에서 검출하는 것보다 빠릅니다. `scrfd`는 프레임 전체에서 실행합니다.
- `Gaze detection backend`
  - 기본값은 `page_vitb`(PaGE, DINOv3 ViT-B)이며, `gazelle`(공식 GAZELLE 사전 학습 모델, DINOv2 ViT-L), `gazelle_dinov3_vitb16`(GAZELLE-DINOv3, DINOv3 ViT-B), 또는 `~/.EAGLE/custom/gaze/`에 둔 사용자 지정 미세 조정 GAZELLE 모델을 선택할 수 있습니다.
- `Head pose detection backend`
  - 화면 밖을 보는 사람의 시선 방향을 추정합니다. 기본값은 `gat`입니다. GaT(ST-WSGE, CVPR 2025)는 머리 영역에서 3D 시선을 추정하므로 얼굴이 옆이나 뒤에서 보일 때도 동작합니다. `l2cs`는 얼굴 영역에서 시선을 추정하며, `mobileone`은 이전의 MobileOne 기반 모델입니다.
- `Person threshold`, `Object threshold`, `Face threshold`, `Gaze threshold`
  - 사람 자세 추적, 사람 이외의 물체 추적, 얼굴 검출, 시선의 화면 안/밖 판정에 각각 쓰이는 임계값.
- `Visualization mode`
  - `point`(기본값: 시선 점이 그려진 동영상), `both`(사람마다 히트맵 동영상도 생성), `heatmap`. 렌더링된 모든 동영상은 입력의 오디오를 유지합니다.
- `Heatmap alpha`
  - 히트맵 출력의 겹침 강도.
- `Gaze target radius (px)`
  - `0`이면 점만으로 대상을 할당합니다. 값이 크면 원형 영역을 대상 판정에 사용합니다.
- `Person part distance scale`
  - 사람의 키포인트에서 얼마나 떨어진 시선까지 신체 부위 대상으로 인정할지 정합니다.
- `Person part keypoint min confidence`
  - 신체 부위 할당에 쓰는 자세 키포인트의 최소 신뢰도. 기본값은 `0.0`.
- `Reuse existing persons.csv/objects.csv/faces.csv/gaze.csv when available`
  - 메타데이터가 현재 실행과 일치하면 단계별 캐시를 각각 재사용합니다.
- `Track all object classes`
  - 끄면 유지할 COCO 클래스를 직접 고를 수 있습니다.

### Temporal Settings
- `Person smoothing window`
  - 사람 상자의 평활화 창.
- `Merge duplicate and switched person tracks`, `Duplicate track IoU`, `ID switch max gap (seconds)`
  - 동영상 전용이며 기본으로 켜져 있습니다. 같은 사람을 둘러싼 트랙(공통 프레임의 80% 이상에서 IoU가 0.6 이상이거나, 한 상자가 다른 상자 안에 있고 머리가 같은 경우)은 더 긴 트랙으로 합쳐지고, 다른 트랙이 끝난 뒤 3초 이내에 같은 위치에서 비슷한 크기로 시작한 트랙은 그 트랙을 이어받습니다(ID 전환). 빈 구간은 보간됩니다. 처리 전 트랙은 `persons_raw.csv`에 남고, 이 설정을 바꾸면 후처리만 다시 실행됩니다.
- `Min person duration for gaze estimation (fraction of video)`
  - 동영상 전용이며 기본값은 0.5입니다. 후처리 후 동영상의 이 비율보다 짧게 나타난 사람 트랙(지나가는 사람, 남은 조각)은 `persons.csv`에서 제외되며, 시선 추정을 하지 않고 시선 대상도 되지 않습니다. 동영상 중간에 사람이 들어오거나 나가는 경우처럼 모두를 남기려면 0을 쓰세요.
- `Object smoothing window`
  - 추적된 물체 상자의 평활화 창.
- `Face smoothing window`
  - 보간된 얼굴 상자의 평활화 창.
- `Gaze point smoothing (seconds, 0=disabled)`
  - 동영상 전용이며 기본값은 0.1입니다. 시선 대상을 정하기 전에, 각 사람의 시선 점을 표준 편차가 이 길이인 중심 가우시안 필터로 시간 방향으로 평활화합니다. 중심 필터이므로 시선 이동을 늦추지 않고 짧은 튐만 없앱니다. 벤치마크에서 macro-F1이 약 0.02, Cohen's κ가 0.01-0.02 올랐고, 라벨 전환이 3분의 1에서 절반 줄어 사람의 주석에 가까운 비율이 되었습니다. 인과 필터(지수 평활화, One Euro)와 라벨 단위 평활화는 효과가 없었습니다. 렌더링된 동영상, `gaze.csv`, `annotation.csv` 모두 평활화된 점을 사용합니다. 이 값을 바꾸면 캐시된 히트맵을 재사용하므로 시선 모델은 다시 실행되지 않습니다.
- `Person frame FPS`, `Object frame FPS`, `Face frame FPS`, `Gaze frame FPS`, `Head pose frame FPS`
  - 동영상 전용. 각 단계는 선택한 목표 FPS로 실행된 뒤 각자의 중간 출력을 씁니다. 모든 단계의 기본값은 10 FPS(동영상 FPS가 더 낮으면 그 값)이며, 벤치마크에서 모든 프레임을 처리한 것과 같은 일치도를 보였습니다.

중요:

- 뒤 단계의 FPS는, 앞 단계의 설정이 바뀌지 않았다면 앞 단계의 캐시를 무효화하지 않고 바꿀 수 있습니다.
  트랙, 얼굴, 시선, 머리 자세 값은 각 단계가 실행된 뒤 보간 또는 평활화됩니다.
- 내부적으로 목표 FPS는 원본 FPS에서 프레임 간격으로 변환됩니다.

### BoT-SORT
UI에서는 [`config/botsort.yaml`](https://github.com/Taiga-Mori/EAGLE/blob/main/config/botsort.yaml)의 다음 추적기 설정을 바꿀 수 있습니다.

- `track_high_thresh`
- `track_low_thresh`
- `new_track_thresh`
- `track_buffer`
- `match_thresh`
- `Enable ReID`
- `proximity_thresh`
- `appearance_thresh`

## 벤치마크
[지바 3인 대화 코퍼스](https://research.nii.ac.jp/src/en/Chiba3Party.html)의 12개 세션(앉아 있는 참여자 3명, 광각 카메라 1대, 720x480, 세션당 9.4분)에서 여러 구성을 사람의 시선 주석과 비교했습니다. 각 참여자의 프레임 라벨은 그 참여자가 보고 있는 다른 참여자(그 사람의 얼굴을 봄) 또는 *none*이며, 주석자가 시선 이동으로 표시한 프레임은 제외했습니다. 시간은 NVIDIA GeForce RTX 3090 한 장에서 사람 추적(3.4분)을 포함한 파이프라인 전체의 세션별 중앙값이며, 동영상 렌더링은 포함하지 않습니다. 머리 상자 `YOLO pose`는 자세 키포인트에서 구한 것(`yolo-pose`)이고, 나머지는 얼굴 검출기에서 구한 것입니다.

| 시선 모델 | 머리 상자 | FPS | 시선 점 평활화 | Cohen's κ | Macro-F1 | 시간(분) |
|---|---|---|---|---|---|---|
| PaGE | SCRFD | 10 (기본값) | 켬 | 0.512 | 0.635 | 9.1 |
| PaGE | YOLO pose | 1 | 켬 | 0.463 | 0.594 | 5.3 |
| PaGE | YOLO pose | 10 | 켬 | **0.522** | 0.642 | 8.5 |
| PaGE | YOLO pose | 15 | 켬 | **0.522** | **0.643** | 9.9 |
| PaGE | YOLO pose | 15 | 끔 | 0.504 | 0.617 | 9.9 |
| PaGE | SCRFD | 15 | 끔 | 0.499 | 0.613 | 10.9 |
| PaGE | RetinaFace | 15 | 끔 | 0.497 | 0.610 | 15.6 |
| PaGE | MediaPipe | 15 | 끔 | 0.494 | 0.606 | 18.1 |
| GAZELLE | YOLO pose | 15 | 끔 | 0.380 | 0.511 | 8.3 |
| GAZELLE-DINOv3 | YOLO pose | 15 | 끔 | 0.364 | 0.498 | 7.7 |

SCRFD(기본 얼굴 검출기)를 쓰고 시선 점 평활화를 끈 상태에서의 모든 시선 모델과 프레임 레이트입니다. 시간에는 사람 추적이 포함됩니다.

| 시선 모델 | FPS | Cohen's κ | Macro-F1 | 시간(분) |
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

- 가장 중요한 것은 시선 모델입니다. PaGE는 12개 세션 모두에서 GAZELLE과 GAZELLE-DINOv3보다 κ가 0.12-0.14 높습니다.
- 자세 키포인트에서 구한 머리 상자(`yolo-pose`)는 검출된 얼굴과 같은 수준이며(네 가지 모두 κ 차이 0.011 이내), 추가 모델이 필요 없습니다. 얼굴 검출기는 시간만 늘리며, RetinaFace와 MediaPipe가 가장 느립니다.
- 10 FPS는 15 FPS나 모든 프레임과 같은 일치도를 보이면서 약 15% 빠릅니다. 1 FPS도 약 90%를 유지합니다.
- 시선 점 평활화(기본값 0.1초)는 주로 짧은 *none* 구간을 유지해 macro-F1을 약 0.02, κ를 0.01-0.02 높이고, 기본 설정에서 라벨 전환을 분당 56회에서 36회로 줄여 사람 주석자의 35회에 가깝게 만듭니다.
- 동영상 렌더링은 세션당 시선 점(`point`)에 약 1.7분, 사람별 히트맵(`both`)을 포함하면 5.3분이 더 걸립니다.
- 카메라를 마주 보는 사람은 옆에서 보이는 사람보다 일치도가 훨씬 높습니다. 기본 설정의 결과:

| 참여자 | Cohen's κ | Macro-F1 |
|---|---|---|
| A (왼쪽, 옆에서 보임) | 0.388 | 0.546 |
| B (가운데, 카메라를 마주 봄) | 0.734 | 0.811 |
| C (오른쪽, 옆에서 보임) | 0.413 | 0.547 |

  A나 C가 다른 두 사람 중 누구도 보지 않을 때, 그 프레임의 약 절반은 이미지에서 시선 방향 위에 머리가 있는 B를 보는 것으로 라벨링됩니다. EAGLE이 *none*으로 라벨링하는 비율은 16%(A)와 9%(C)이며, 사람의 주석에서는 40%와 35%입니다.

## 속도 향상 팁
- NVIDIA GPU에서는 `cuda:*`를, Apple Silicon에서는 가능하면 `mps`를 사용하세요.
- 특히 시선 이외 단계의 FPS를 낮추면 반복되는 검출 작업이 줄어듭니다.
- `yolo-pose`는 얼굴 검출을 완전히 건너뛰며, `scrfd`가 가장 빠른 얼굴 검출기입니다.
- 시선 모델은 여러 프레임을 한 번에 처리하며, CUDA에서는 float16으로 실행합니다(`gaze_half_precision=True`가 기본값). CUDA에서는 float32로 한 프레임씩 처리하는 것보다 약 3배 빠르고 결과는 같습니다. Apple MPS에서는 float32를 유지합니다. M3에서 float16은 64x64 히트맵(GAZELLE-DINOv3)의 최고점을 최대 50 px 옮겼고 빠르지도 않았습니다.
- Apple MPS에서는 어텐션 층이 PyTorch의 SDPA 커널 대신 일반 행렬 곱을 사용합니다. 이로써 M3에서 시선 모델이 같은 결과로 25-30% 빨라졌습니다.
- Apple Silicon(`mps`)에서는 YOLO, RetinaFace, PaGE가 Core ML로 실행됩니다(YOLO와 RetinaFace는 Neural Engine, PaGE는 GPU). M3 MacBook Air에서 3인, 20초 클립을 15 FPS로 처리하는 시간이 6:23에서 1:50으로 줄었고, 트랙과 시선 점은 같았습니다(사람 상자 IoU 0.996, PaGE 히트맵 최고점은 PyTorch와 2칸 이내). 모델은 처음 사용할 때 한 번 변환되며(몇 분), `~/.EAGLE/coreml`에 캐시됩니다. PyTorch만 쓰려면 `EAGLE_DISABLE_COREML=1`을 설정하세요. 이때 YOLO와 RetinaFace는 MPS에서 float16으로 실행됩니다.
- 사람과 물체 추적은 YOLO를 16프레임씩, CUDA에서는 float16으로 실행합니다. 벤치마크에서 같은 결과로 추적 시간이 절반이 되었습니다.
- CSV와 ELAN 출력만 필요하면 `Render visualization videos`를 끄세요(`render_video=False`). 주석 동영상의 그리기와 인코딩을 건너뜁니다.

## 출력 파일
현재 출력에는 다음이 포함될 수 있습니다.

- `persons.csv`
  - 중복 트랙과 ID가 전환된 트랙을 합친 뒤의 평활화된 사람 추적 결과(뒤 단계에서 사용. 합친 내역은 `.persons_meta.json`에 기록됨)
- `persons_raw.csv`
  - 그 후처리 전의 평활화된 사람 추적 결과
- `.persons_meta.json`
  - 사람 캐시 재사용을 검증하는 메타데이터
- `objects.csv`
  - 평활화된 사람 이외의 물체 추적 결과
- `.objects_meta.json`
  - 물체 캐시 재사용을 검증하는 메타데이터
- `faces.csv`
  - 사람 트랙에 할당된 얼굴 검출 상자
- `.faces_meta.json`
  - 얼굴 캐시 재사용을 검증하는 메타데이터
- `gaze.csv`
  - 시선 점(보간 및 평활화됨. `Gaze point smoothing` 참고), 화면 안/밖 확률, 화면 밖 방향 값
- `gaze_heatmaps.npz`
  - 샘플링된 프레임의 시선 히트맵 캐시(float16. 캐시를 재사용할 때 그 사이 프레임은 다시 보간됨)
- `.gaze_meta.json`
  - 시선 캐시 재사용을 검증하는 메타데이터
- `annotation.csv`
  - ELAN 형식의 시선 구간 또는 단일 이미지 라벨
- `all_points.jpg`
  - 이미지 입력의 시선 점 시각화
- `all_points.mp4`
  - 동영상 입력의 시선 점 시각화
- `person_<track_id>_heatmap.jpg`
  - 이미지 입력의 사람별 히트맵 출력
- `person_<track_id>_heatmap.mp4`
  - 동영상 입력의 사람별 히트맵 출력

기본적으로 동영상에는 시선을 추정한 프레임만, 시선 프레임 레이트(기본값 10 FPS 등)로 들어가므로, 그려진 모든 시선 점은 모델의 추정값입니다. 모든 프레임을 그리고 그 사이를 보간한 시선 점으로 채우려면 `Render only the frames with estimated gaze`를 끄세요(Python에서는 `render_estimated_frames_only=False`). 어느 쪽이든 동영상은 입력의 길이와 오디오를 유지합니다. `gaze.csv`와 `annotation.csv`는 항상 모든 프레임을 다룹니다.

`temp/`와 `heatmaps/` 같은 임시 폴더는 내보낸 뒤 삭제됩니다.

## CSV 내용
`persons.csv`의 열:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`objects.csv`의 열:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

`faces.csv`의 열:

- `frame_idx`
- `track_id`
- `face_detected`
- `face_conf`
- `face_x1`, `face_y1`, `face_x2`, `face_y2`

`gaze.csv`의 열:

- `frame_idx`
- `track_id`
- `gaze_detected`
- `inout`
- `x_gaze`, `y_gaze`
- `offscreen_direction`
- `offscreen_yaw`
- `offscreen_pitch`

`annotation.csv`의 열:

- `tier`
- `start_time`
- `end_time`
- `gaze`

## 사용자 지정 시선 모델

공식 사전 학습 모델 대신 직접 미세 조정한 GAZELLE 모델을 쓸 수 있습니다.

### 폴더 구조

사용자 지정 모델은 `~/.EAGLE/custom/gaze/`에서 자동으로 찾습니다.

```
~/.EAGLE/
├── custom/
│   ├── gaze/          # 사용자 지정 시선 모델(구현됨)
│   ├── person/        # 향후 사람 검출 모델용
│   ├── object/        # 향후 물체 검출 모델용
│   ├── face/          # 향후 얼굴 검출 모델용
│   └── headpose/      # 향후 머리 자세 검출 모델용
└── [캐시와 모델]
```

### 사용 방법

1. **미세 조정한 모델 두기:**
   ```bash
   cp path/to/your/model.pt ~/.EAGLE/custom/gaze/my_custom_model.pt
   ```

2. **GUI에서 선택:**
   - EAGLE을 엽니다
   - "상세 설정" → "Gaze detection backend"에서
   - 모델 `my_custom_model`이 선택지로 나타납니다

3. **Python 코드에서 사용:**
   ```python
   from eaglegaze import EAGLE
   from eaglegaze.types import PipelineConfig
   
   eagle = EAGLE()
   config = PipelineConfig(
       media_path="input.mp4",
       output_dir="output",
       gaze_detection_backend="my_custom_model",  # 모델 이름으로 지정
       # ... 기타 설정 ...
   )
   eagle.run(config)
   ```

### 사용자 지정 모델 학습

자신의 데이터로 GAZELLE을 미세 조정하려면:

1. **ADOSGazeAnnotation 같은 주석 도구**로 시선 라벨 데이터를 만듭니다
2. **GazeLLE로 학습합니다:**
   - 참고: https://github.com/fkryan/gazelle
3. **가장 좋은 체크포인트를 `.pt`로 내보내** `~/.EAGLE/custom/gaze/`에 둡니다

### 형식 요구 사항

- 파일 형식: `.pt`(PyTorch 체크포인트)
- 모델 종류: GAZELLE 호환(DINOv2 기반 시선 추정 모델)
- 구조: 공식 모델과 같은 입력/출력 형태여야 합니다

## 실시간 시선 서버

`eaglegaze-realtime`은 실시간 카메라 영상에서 한 프레임씩 시선을 추정합니다. 누가 누구를 보고 있는지를 대화 시스템이나 로봇 같은 다른 프로그램에 보냅니다. 브라우저 페이지에서 결과를 보고 설정을 관리합니다. 이 서버는 Python 패키지에만 포함되며 데스크톱 앱에는 없습니다.

<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-interface-en.png" alt="EAGLE realtime gaze server" width="90%" />
</p>

```bash
eaglegaze-realtime                                   # 입력 소스과 설정을 브라우저에서 선택
eaglegaze-realtime --source 0                        # 카메라 0으로 바로 시작
eaglegaze-realtime --source sample/robot.mp4 --loop  # 샘플 동영상을 실시간 속도로 재생
```

서버는 주소(기본값 http://127.0.0.1:8770)를 출력합니다. 페이지에서 다음을 할 수 있습니다.

- 입력 소스 선택: 서버의 카메라, 동영상 파일, 스트림 URL, 브라우저의 카메라.
- 서버 시작, 일시 중지, 정지.
- 영상 위를 드래그해 로봇 표시.

설정은 바로 적용됩니다. **설정 저장**을 누르면 `~/.EAGLE/realtime_config.json` 또는 `--config`로 지정한 파일에 기록됩니다. `--source`나 설정 파일에 입력 소스이 지정되어 있으면 처리가 바로 시작되며, 페이지는 모니터링과 변경에 계속 쓸 수 있습니다. 동영상 파일은 실제 속도로 재생됩니다. 한 프레임을 처리하는 동안 지나간 프레임은 카메라와 마찬가지로 건너뜁니다. 디버깅용으로, 누군가 로봇을 보는 동안 페이지에서 부드러운 알림음을 낼 수 있습니다. 원격 GPU 서버에서는 `ssh -N -L 8770:localhost:8770 user@gpu-server`로 포트를 전달하세요.

### 페이지 사용 방법

![실시간 1단계: 입력 소스을 선택하고 시작](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step1-en.png)

입력 소스을 선택하고, 카메라 번호, 파일 경로, URL 중 하나를 입력한 뒤 **시작**을 누릅니다. 동영상 파일은 반복 재생할 수 있습니다. **일시 중지**는 서버를 멈추지 않고 처리만 멈춥니다.

![실시간 2단계: 로봇을 표시하고 대상 선택](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step2-en.png)

영상 위에서 로봇 주위를 드래그합니다. 이 상자 안의 시선은 로봇을 보는 것으로 판정됩니다. **판정 대상**은 얼굴·로봇·기타와, 여기에 신체 부위를 더한 것 사이에서 전환합니다.

![실시간 3단계: 대상과 이벤트 확인](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step3-en.png)

영상에는 EAGLE이 그리는 방식대로 각 사람의 시선 점과 대상이 표시됩니다. 표에는 각 사람의 현재 대상이 나오고, 로그에는 다른 프로그램이 `/events`에서 받는 것과 같은 이벤트가 나열됩니다. **디버그**에서 누군가 로봇을 보는 동안 알림음을 낼 수 있습니다. **설정 저장**은 다음 시작을 위해 설정을 보관합니다.

서버는 실시간 스트림에 맞게 EAGLE의 처리를 가볍게 유지합니다.

- 사람은 YOLO pose로 추적합니다.
- 머리 상자는 얼굴 검출기 없이 자세 키포인트에서 구합니다.
- 시선 히트맵은 PaGE로 구합니다.
- 시선 점은 지난 0.1초에 걸쳐 평활화합니다.
- 대상은 EAGLE 자체 규칙으로 정하고 그립니다.

`sample/robot.mp4`(3인)를 초당 처리한 프레임 수입니다.

| GPU | 초당 프레임 수 |
| --- | ---: |
| RTX 3090 | 약 10 |
| A100 | 약 13 |
| L40S | 약 28 |

기본 **얼굴** 모드에서 대상은 다음 중 하나입니다.

- 사람의 얼굴(`person 2's face`)
- 로봇(`robot`)
- 그 밖의 곳이나 화면 밖을 볼 때의 `other`

**신체** 모드에서는 신체 부위, 시선을 보내는 사람 자신의 몸, EAGLE의 화면 밖 방향도 알려 줍니다. 사람 ID는 추적기가 정한 것이며 참여자와 연결되어 있지 않으므로, 받는 프로그램에서 상자 위치 등을 이용해 참여자와 대응시키세요. 새 대상은 이전 대상이 처리된 `stable_frames` 프레임(기본값 3) 동안 나타나지 않으면 알려집니다.

다른 프로그램용 API:

| 엔드포인트 | 내용 |
| --- | --- |
| `GET /events` | Server-Sent Events. `gaze`: 대상 전환과 상호 응시의 시작과 끝. `status`: 상태와 속도. `?frames=1`을 붙이면 모든 프레임의 전체 결과인 `frame`도 보냅니다. |
| `GET /state` | 최신 프레임의 결과. |
| `POST /frame` | 입력 소스이 `push`일 때 JPEG 또는 PNG 프레임을 보냅니다. 선택 사항인 `X-Timestamp` 헤더로 촬영 시각(초)을 지정합니다. |
| `POST /start`, `/pause`, `/config`, `/save`, `/reset`, `/shutdown` | 페이지에서 쓰는 것과 같은 제어. |

`gaze` 이벤트는 다음과 같습니다.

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

엔진은 서버 없이 한 프레임씩 쓸 수도 있습니다.

```python
from eaglegaze.realtime import EngineConfig, RealtimeGazeEngine

engine = RealtimeGazeEngine(EngineConfig(robot_box=(380, 285, 855, 724)))
result = engine.process(frame_bgr, timestamp)  # 이 프레임의 사람, 대상, 이벤트
annotated = engine.render(frame_bgr)           # EAGLE이 동영상에 그리는 방식대로 그린 프레임
```

모든 옵션은 `eaglegaze-realtime --help`로 확인하세요. 서버에는 자체 로그인이 없으며, 페이지에서 서버의 파일을 경로로 열 수 있습니다. 서버는 localhost에서만 대기하므로, 포트를 네트워크에 열지 말고 SSH 터널을 사용하세요.

## 개발 진입점
- [`app.py`](https://github.com/Taiga-Mori/EAGLE/blob/main/app.py)
  - 로컬 브라우저 UI와 실행기
- [`eaglegaze/pipeline.py`](https://github.com/Taiga-Mori/EAGLE/blob/main/eaglegaze/pipeline.py)
  - 주요 Python API

최소한의 코드 사용 예:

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

## 면책 조항
- 이 소프트웨어는 사용자 본인의 책임으로 사용하세요.
- EAGLE은 검출, 시선 추정, 대상 할당, 내보낸 주석의 정확성을 보장하지 않습니다.
- 검토와 수정에 대한 최종 책임은 사용자에게 있습니다.

## 라이선스
EAGLE 애플리케이션과 소스 코드는 `AGPL-3.0-or-later`로 배포되며, 그 조건에 따라 상업적 이용과 비상업적 이용이 모두 허용됩니다. [LICENSE](https://github.com/Taiga-Mori/EAGLE/blob/main/LICENSE)를 참고하세요. EAGLE을 사용한 작업을 발표할 때는 저장소의 [인용 정보](https://github.com/Taiga-Mori/EAGLE/blob/main/CITATION.cff)를 이용해 EAGLE을 인용해 주세요.

모델 코드와 가중치에는 각각의 라이선스가 있습니다. EAGLE 애플리케이션을 상업적으로 이용할 수 있다고 해서 어떤 모델의 상업적 이용 권리가 주어지는 것은 아닙니다. 기본 모델을 포함해 사용하는 각 모델의 조건을 확인하세요. 실행 중에 내려받는 모델은 각각의 라이선스로 배포됩니다.

- GAZELLE, GAZELLE-DINOv3, PaGE의 코드와 가중치: MIT License.
- GAZELLE-DINOv3과 PaGE의 가중치는 DINOv3을 포함하거나 DINOv3에서 파생되었으므로 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)도 적용됩니다(예: 재배포 시 라이선스 포함, 논문에서 DINOv3 명시, 군사적 이용 금지).
- SCRFD 가중치는 InsightFace에서 제공하며, 사전 학습 모델은 비상업적 연구 목적으로만 제공됩니다.
- GaT 가중치와 Omnivore Swin3D 코드는 CC BY-NC 4.0(비상업적 이용만 가능)입니다.

## 감사의 말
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
