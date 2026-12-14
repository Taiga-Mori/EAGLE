# EAGLE
<p align="center">
  <em><strong>E</strong>nd-to-end <strong>A</strong>utomatic <strong>G</strong>aze <strong>L</strong>ab<strong>E</strong>ling tool for interaction studies</em>
</p>

<p align="center">
  <img src="assets/icon_name_trans.png" alt="EAGLE app icon" width="280" />
</p>

## Idiomas

- [English](README.md)
- [日本語](README.ja.md)
- [简体中文](README.zh.md)
- [한국어](README.ko.md)
- [Español](README.es.md)

## Descripción general
EAGLE es una herramienta de apoyo para anotación de mirada, basada en navegador local, para análisis de imágenes y videos. Combina:

- Seguimiento de personas con YOLO pose
- Seguimiento de objetos no humanos con YOLO detection
- Detección de rostros con SCRFD por defecto, con RetinaFace y MediaPipe también disponibles, o cajas de cabeza a partir de los puntos clave de pose
- Estimación de mapas de calor de mirada con PaGE por defecto, con GAZELLE y GAZELLE-DINOv3 también disponibles
- Estimación de dirección fuera de pantalla con GaT por defecto, con L2CS-Net y MobileOne también disponibles
- Exportación CSV y exportación de imágenes/videos anotados

EAGLE es una herramienta de asistencia para anotación, no una fuente garantizada de verdad terreno. Debes revisar y validar todos los resultados antes de usarlos en investigación, análisis, informes o toma de decisiones.

## Ejemplos de salida
<p align="center">
  <img src="assets/book.gif" alt="EAGLE example output: book" width="31%" />
  <img src="assets/interview.gif" alt="EAGLE example output: interview" width="31%" />
  <img src="assets/three.gif" alt="EAGLE example output: three people" width="31%" />
</p>

## Ejemplo de GUI
<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-interface-es.png" alt="EAGLE GUI example" width="90%" />
</p>

## Inicio rápido

Instala Python 3.10 o posterior, instala EAGLE y abre su interfaz local:

```bash
python -m pip install eaglegaze
eaglegaze
```

`eaglegaze` muestra la URL y abre el navegador. En un servidor remoto, usa `--no-browser` y reenvía el puerto por SSH. La interfaz puede leer archivos locales, así que limita el acceso a usuarios de confianza. Los pesos de los modelos se descargan cuando se necesitan por primera vez a `~/.EAGLE/`.

### Aplicación de escritorio

Las aplicaciones preparadas para macOS (Apple Silicon) y Windows están disponibles en [GitHub Releases](https://github.com/Taiga-Mori/EAGLE/releases). En macOS, descarga `EAGLE-macos-arm64.zip`, descomprímelo y abre EAGLE. Para Windows hay dos versiones:

- `EAGLE-windows-x64-cpu.zip` funciona en cualquier PC, con la CPU.
- `EAGLE-windows-x64-gpu.7z` usa una GPU NVIDIA mediante CUDA. Solo necesita un controlador NVIDIA compatible con CUDA 12.8 (versión 570 o posterior). Cuando no cabe en un solo archivo se divide en partes (`.7z.001`, `.7z.002`, …): descarga todas las partes en la misma carpeta y extrae `.7z.001` con [7-Zip](https://www.7-zip.org/), que las une.

En Windows, descomprime el archivo y ejecuta `EAGLE\EAGLE.exe`. Conserva entera la carpeta `EAGLE` descomprimida: `EAGLE.exe` necesita la carpeta `_internal` que está a su lado, con Python y todas las bibliotecas. Puedes mover la carpeta completa a donde quieras; para abrir EAGLE desde el escritorio o el menú Inicio, crea un acceso directo a `EAGLE.exe` (clic derecho → Mostrar más opciones → Crear acceso directo) en lugar de mover solo el exe.

Las aplicaciones no están firmadas, por lo que el sistema puede mostrar un aviso al abrirlas por primera vez.

`python -m pip install "eaglegaze[desktop]"` añade `eaglegaze-app`, que abre EAGLE en una ventana independiente. Para compilar una aplicación con Python y sus dependencias desde el código fuente, ejecuta `python -m pip install ".[desktop]" pyinstaller` y `python -m PyInstaller --noconfirm eagle.spec` en el sistema de destino. GitHub Actions compila y comprueba ambas aplicaciones.

## Qué hace el sistema actual
Para cada imagen o video de entrada, el pipeline actual puede:

- Detectar y seguir personas a partir de detecciones de pose
- Mantener opcionalmente todas las clases COCO o solo clases seleccionadas
- Detectar un rostro por cada persona seguida
- Estimar mapas de calor y puntos de mirada
- Inferir etiquetas de dirección fuera de pantalla como `left`, `up right`, `down` o `front` (orientación centrada en la persona)
- Generar segmentos de mirada estilo ELAN en `annotation.csv`
- Reutilizar las cachés de cada fase cuando los ajustes siguen coincidiendo

Para detecciones de personas, EAGLE también usa pose keypoints para asignar la mirada a partes del cuerpo como face, head, torso, arms o legs cuando es posible.

## Entradas compatibles
- Imágenes: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`
- Videos: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.wmv`, `.webm`

## Descarga
Los paquetes precompilados de la aplicación están disponibles en GitHub Releases:

- https://github.com/Taiga-Mori/EAGLE/releases

## Desarrollo desde el código fuente
Para modificar el código, crea un entorno virtual en el repositorio e instala las dependencias:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Versión recomendada de Python: `3.10`

En Google Colab (Python 3.12), instala en su lugar los requisitos con versiones fijadas para Colab y luego reinicia la sesión:

```bash
pip install -r requirements-colab.txt
```

## Iniciar desde el código fuente
Ejecuta en el repositorio:

```bash
python app.py
```

El lanzador inicia la interfaz local en http://127.0.0.1:8765. Para un servidor remoto, ejecuta `python app.py --no-browser` y reenvía el puerto con `ssh -N -L 8765:localhost:8765 usuario@servidor-gpu`.

Los archivos de entrada son rutas en el servidor (escríbelas o usa el explorador de archivos) y las salidas también se escriben allí. La aplicación no tiene inicio de sesión propio, así que usa un túnel SSH en lugar de abrir el puerto a la red.

## Primera ejecución y descarga de modelos
En el primer uso, EAGLE puede descargar y guardar en caché:

- Pesos YOLO object según sea necesario: `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt` o `yolo26x.pt`
- `yolo26x-pose.pt`
- Pesos preentrenados de RetinaFace
- Archivos torch.hub de GAZELLE si se selecciona GAZELLE o un modelo GAZELLE personalizado
- Pesos de SCRFD (`scrfd_10g_bnkps.onnx`) si se selecciona SCRFD
- Pesos de GAZELLE-DINOv3 (`gazelle_dinov3_vitb16.pt`) y el código del modelo DINOv3 si se selecciona GAZELLE-DINOv3
- Pesos y código del modelo PaGE desde Hugging Face (`Octopus1/page-vitb`)
- `L2CSNet_gaze360.pkl` si se selecciona L2CS-Net
- `mobileone_s0.pt` si se selecciona MobileOne
- Pesos de GaT (`gat_stwsge_gaze360_gf.ckpt`) y el código Swin3D de Omnivore
- ffmpeg, si no hay en el PATH un ffmpeg con libx264: una compilación estática para tu plataforma (compilaciones de BtbN para Linux y Windows, y de Martin Riedl para macOS), guardada en `~/.EAGLE/ffmpeg/`

Si falla la carga inicial, comprueba:

- Que la máquina esté en línea
- Que GitHub / los endpoints de alojamiento de modelos sean accesibles
- Que el usuario actual pueda escribir en `~/.EAGLE/`

## Flujo de trabajo de la aplicación

### 1. Elige la entrada y la salida

![Paso 1: elige la entrada y la salida](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step1-es.png)

Escribe la ruta de una imagen o un vídeo en la máquina que ejecuta EAGLE, o elígela con **Examinar**. Si es un vídeo, se muestra una vista previa. La carpeta de salida se rellena con la ruta de entrada sin la extensión; cámbiala si hace falta. El dispositivo (una GPU NVIDIA, Apple silicon o la CPU) se detecta automáticamente.

### 2. Ajusta los parámetros si hace falta

![Paso 2: ajusta los parámetros si hace falta](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step2-es.png)

**Ajustes detallados** agrupa los parámetros por etapa: muestreo del vídeo, personas, objetos, caras, mirada, etc. El botón **?** de cada grupo explica sus parámetros. Los valores predeterminados sirven para la mayoría de las grabaciones; consulta [Ajustes principales](#ajustes-principales).

### 3. Ejecuta el análisis

![Paso 3: ejecuta el análisis](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step3-es.png)

**Ejecutar análisis** inicia el análisis, y la barra de progreso muestra la etapa actual. Cada etapa guarda su resultado en caché, así que, al ejecutar de nuevo con otros parámetros, se reutilizan las etapas cuyos parámetros no cambiaron.

### 4. Revisa los resultados

![Paso 4: revisa los resultados](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/eagle-step4-es.png)

Al terminar, la página muestra el tiempo empleado y los archivos de salida: los CSV de personas, objetos, caras y mirada, el CSV de anotación para ELAN y el vídeo anotado. El resumen de abajo da el tiempo de cada etapa y el número de personas. Consulta [Archivos de salida](#archivos-de-salida).

Comportamiento del directorio de salida:

- Si el directorio de entrada permite escritura, el padre de salida es el mismo que el padre del archivo de entrada.
- Si el directorio de entrada es de solo lectura, común con montajes Docker `:ro`, la salida usa `/app/output/<input_stem>`.
- El nombre predeterminado de la carpeta de salida es el stem de la entrada.
- Ejemplo:
  - Entrada: `/data/session01/test.mp4`
  - Padre con escritura: `/data/session01/test`
  - Fallback para padre de solo lectura: `/app/output/test`

## Ajustes principales

### Basic Settings
- `Input file`
  - macOS/Windows: campo editable que también puede rellenarse con `Browse`.
  - Linux/Docker: campo editable, con entrada manual de ruta.
- `Output folder name`
  - Carpeta creada junto al archivo de entrada.
- `Device`
  - Usa `cuda:0`, `cuda:1`, ... cuando hay varias GPU NVIDIA disponibles; si no, `mps` o `cpu`.

### Inference
- `Person detection backend`
  - `yolo26x-pose`.
- `Object detection backend`
  - Selecciona el backend YOLO26 detection (`yolo26n`, `yolo26s`, `yolo26m`, `yolo26l` o `yolo26x`). Los pesos descargados se conservan en `~/.EAGLE/` para reutilizarlos.
- `Face detection backend`
  - `scrfd` (SCRFD) por defecto, `retinaface` para RetinaFace, `mediapipe` si quieres usar MediaPipe, o `yolo-pose` para omitir la detección de rostros y obtener las cajas de cabeza a partir de los puntos clave de pose de YOLO (nariz, ojos, orejas). `yolo-pose` es la opción más rápida y funcionó igual de bien que los rostros detectados en nuestra evaluación. `retinaface` y `mediapipe` buscan rostros en un recorte ampliado alrededor de la cabeza de cada persona, estimada a partir de la pose; así detectan rostros pequeños en planos amplios y son más rápidos que sobre el fotograma completo. `scrfd` trabaja sobre el fotograma completo.
- `Gaze detection backend`
  - `page_vitb` (PaGE, DINOv3 ViT-B) por defecto, `gazelle` (modelo preentrenado oficial de GAZELLE, DINOv2 ViT-L), `gazelle_dinov3_vitb16` (GAZELLE-DINOv3, DINOv3 ViT-B) o modelos GAZELLE ajustados colocados en `~/.EAGLE/custom/gaze/`.
- `Head pose detection backend`
  - Estima la dirección de la mirada de las personas que miran fuera del encuadre. `gat` por defecto: GaT (ST-WSGE, CVPR 2025) estima la mirada 3D a partir del recorte de la cabeza y, por tanto, también funciona cuando el rostro se ve de lado o de espaldas. `l2cs` estima la mirada a partir del recorte del rostro, y `mobileone` es el modelo anterior basado en MobileOne.
- `Person threshold`, `Object threshold`, `Face threshold`, `Gaze threshold`
  - Umbrales separados para seguimiento de personas con pose, seguimiento de objetos que no son personas, detección de rostros e interpretación gaze in/out.
- `Visualization mode`
  - `point` (predeterminado: el vídeo con los puntos de mirada), `both` (además un vídeo de mapa de calor por persona) o `heatmap`. Los vídeos generados conservan el audio de la entrada.
- `Heatmap alpha`
  - Intensidad de superposición para salidas de heatmap.
- `Gaze target radius (px)`
  - `0` significa asignación solo por punto. Valores mayores usan un área circular alrededor del punto de mirada.
- `Person part distance scale`
  - Controla cuán lejos puede estar la mirada de los keypoints de una persona y seguir contando como parte del cuerpo.
- `Person part keypoint min confidence`
  - Confianza mínima de pose keypoint usada para asignar partes del cuerpo. El valor predeterminado es `0.0`.
- `Reuse existing persons.csv/objects.csv/faces.csv/gaze.csv when available`
  - Reutiliza la caché de cada fase por separado cuando los metadatos siguen coincidiendo con la ejecución actual.
- `Track all object classes`
  - Al desactivarlo, puedes elegir explícitamente qué clases COCO conservar.

### Temporal Settings
- `Person smoothing window`
  - Ventana de suavizado para cajas de personas.
- `Merge duplicate and switched person tracks`, `Duplicate track IoU`, `ID switch max gap (seconds)`
  - Solo para vídeos, activado por defecto. Las pistas que enmarcan a la misma persona (IoU de al menos 0,6, o una caja dentro de la otra con la misma cabeza, en al menos el 80 % de sus fotogramas comunes) se fusionan en la más larga, y una pista que empieza a menos de 3 s del final de otra, en el mismo lugar y con un tamaño similar, se une como su continuación (cambio de ID). Los huecos se interpolan. Las pistas sin procesar se conservan en `persons_raw.csv`, y al cambiar estos ajustes solo se vuelve a ejecutar el posprocesado.
- `Min person duration for gaze estimation (fraction of video)`
  - Solo para vídeos, 0,5 por defecto. Tras el posprocesado, las pistas de personas visibles en menos de esta fracción del vídeo (transeúntes, fragmentos sobrantes) se eliminan de `persons.csv`: no se estima su mirada ni son objetivos de mirada. Usa 0 para conservar a todos, por ejemplo si hay personas que entran o salen durante el vídeo.
- `Object smoothing window`
  - Ventana de suavizado para cajas de objetos seguidos.
- `Face smoothing window`
  - Ventana de suavizado para cajas de rostro interpoladas.
- `Gaze point smoothing (seconds, 0=disabled)`
  - Solo para vídeos, 0,1 por defecto. Antes de decidir los objetivos de mirada, el punto de mirada de cada persona se suaviza en el tiempo con un filtro gaussiano centrado cuya desviación estándar es esta duración. Al ser centrado, elimina saltos breves sin retrasar los cambios de mirada. En nuestra evaluación elevó la F1 macro en unos 0,02 y el κ de Cohen en 0,01-0,02, y redujo entre un tercio y la mitad los cambios de etiqueta, cerca de la frecuencia de la anotación humana; los filtros causales (suavizado exponencial, One Euro) y el suavizado de etiquetas no ayudaron. Los vídeos renderizados, `gaze.csv` y `annotation.csv` usan los puntos suavizados. Al cambiar este valor se reutilizan los mapas de calor en caché, sin volver a ejecutar el modelo de mirada.
- `Person frame FPS`, `Object frame FPS`, `Face frame FPS`, `Gaze frame FPS`, `Head pose frame FPS`
  - Solo videos. Cada etapa se ejecuta con el target FPS seleccionado y escribe su propia salida intermedia. Todas las etapas usan 10 FPS por defecto (o el FPS del vídeo si es menor), lo que dio la misma concordancia que procesar todos los fotogramas en nuestra evaluación.

Importante:

- Los FPS de etapas posteriores pueden cambiarse sin invalidar cachés de etapas anteriores cuando sus propios ajustes no cambian. Tracks, faces, gaze y head pose se interpolan o suavizan después de ejecutar cada etapa.
- Internamente, los target FPS se convierten a frame strides a partir del FPS de origen.

### BoT-SORT
La UI expone estos ajustes de tracker desde [`config/botsort.yaml`](config/botsort.yaml):

- `track_high_thresh`
- `track_low_thresh`
- `new_track_thresh`
- `track_buffer`
- `match_thresh`
- `Enable ReID`
- `proximity_thresh`
- `appearance_thresh`

## Evaluación comparativa
Comparamos configuraciones en 12 sesiones del [Chiba Three-party Conversation Corpus](https://research.nii.ac.jp/src/en/Chiba3Party.html) (tres participantes sentados, una cámara gran angular, 720x480, 9,4 minutos por sesión) frente a anotaciones humanas de la mirada. La etiqueta de cada participante en cada fotograma es el otro participante al que mira (mirada a su rostro) o *none*; se excluyen los fotogramas que los anotadores marcaron como desplazamientos de la mirada. Los tiempos son medianas por sesión en una NVIDIA GeForce RTX 3090 para todo el proceso, incluido el seguimiento de personas (3,4 minutos), sin renderizar vídeos. Las cajas de cabeza `YOLO pose` se obtienen de los puntos clave de pose (`yolo-pose`); las demás, de un detector de rostros.

| Modelo de mirada | Cajas de cabeza | FPS | Suavizado del punto | κ de Cohen | F1 macro | Tiempo (min) |
|---|---|---|---|---|---|---|
| PaGE | SCRFD | 10 (por defecto) | sí | 0.512 | 0.635 | 9.1 |
| PaGE | YOLO pose | 1 | sí | 0.463 | 0.594 | 5.3 |
| PaGE | YOLO pose | 10 | sí | **0.522** | 0.642 | 8.5 |
| PaGE | YOLO pose | 15 | sí | **0.522** | **0.643** | 9.9 |
| PaGE | YOLO pose | 15 | no | 0.504 | 0.617 | 9.9 |
| PaGE | SCRFD | 15 | no | 0.499 | 0.613 | 10.9 |
| PaGE | RetinaFace | 15 | no | 0.497 | 0.610 | 15.6 |
| PaGE | MediaPipe | 15 | no | 0.494 | 0.606 | 18.1 |
| GAZELLE | YOLO pose | 15 | no | 0.380 | 0.511 | 8.3 |
| GAZELLE-DINOv3 | YOLO pose | 15 | no | 0.364 | 0.498 | 7.7 |

Todos los modelos de mirada y frecuencias con SCRFD (el detector de rostros por defecto), sin suavizado del punto de mirada; los tiempos incluyen el seguimiento de personas:

| Modelo de mirada | FPS | κ de Cohen | F1 macro | Tiempo (min) |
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

- El modelo de mirada es lo más importante: PaGE supera a GAZELLE y GAZELLE-DINOv3 en 0,12-0,14 de κ en las 12 sesiones.
- Las cajas de cabeza derivadas de los puntos clave de pose (`yolo-pose`) funcionan tan bien como los rostros detectados (las cuatro opciones quedan a menos de 0,011 de κ) y no necesitan otro modelo. Los detectores de rostros solo añaden tiempo; RetinaFace y MediaPipe son los más lentos.
- 10 FPS da la misma concordancia que 15 FPS y que procesar todos los fotogramas, y es un 15 % más rápido; 1 FPS conserva alrededor del 90 %.
- El suavizado del punto de mirada (0,1 s por defecto) añade unos 0,02 de F1 macro y 0,01-0,02 de κ, sobre todo porque los intervalos cortos de *none* dejan de fragmentarse, y con la configuración por defecto reduce los cambios de etiqueta de 56 a 36 por minuto, cerca de los 35 de los anotadores humanos.
- Renderizar vídeos añade unos 1,7 minutos por sesión con los puntos de mirada (`point`) y 5,3 minutos con los mapas de calor por persona (`both`).
- La concordancia es mucho mayor para la persona de frente a la cámara que para las vistas de lado. Con la configuración por defecto:

| Participante | κ de Cohen | F1 macro |
|---|---|---|
| A (izquierda, de lado) | 0.388 | 0.546 |
| B (centro, de frente a la cámara) | 0.734 | 0.811 |
| C (derecha, de lado) | 0.413 | 0.547 |

  Cuando A o C no miran a ninguno de los otros, cerca de la mitad de esos fotogramas se etiquetan como mirando a B, cuya cabeza queda en su línea de mirada en la imagen; EAGLE etiqueta *none* en el 16 % (A) y el 9 % (C) de los fotogramas, frente al 40 % y el 35 % de la anotación humana.

## Consejos de velocidad
- Usa `cuda:*` en GPU NVIDIA, o `mps` en Apple Silicon cuando esté disponible.
- Reduce los FPS de cada etapa para disminuir trabajo de detección repetido, especialmente en etapas distintas de gaze.
- `yolo-pose` omite por completo la detección de rostros, y `scrfd` es el detector de rostros más rápido.
- El modelo de mirada procesa varios fotogramas a la vez, en float16 en CUDA (`gaze_half_precision=True` por defecto); en CUDA es unas 3 veces más rápido que fotograma a fotograma en float32 y con los mismos resultados. En Apple MPS se mantiene en float32: en un M3, float16 desplazó el pico del mapa de calor de 64x64 hasta 50 px (GAZELLE-DINOv3) y no fue más rápido.
- En Apple MPS, las capas de atención usan multiplicaciones de matrices simples en lugar del kernel SDPA de PyTorch, lo que hizo los modelos de mirada un 25-30 % más rápidos en un M3 con los mismos resultados.
- En Apple Silicon (`mps`), YOLO, RetinaFace y PaGE se ejecutan con Core ML (YOLO y RetinaFace en el Neural Engine, PaGE en la GPU). En un MacBook Air M3, un clip de 20 segundos con 3 personas a 15 FPS pasó de 6:23 a 1:50 con los mismos tracks y puntos de mirada (IoU de las cajas de persona 0,996, picos del mapa de calor de PaGE a 2 celdas o menos de PyTorch). Los modelos se convierten una vez en el primer uso (unos minutos) y se guardan en `~/.EAGLE/coreml`. Define `EAGLE_DISABLE_COREML=1` para usar solo PyTorch; YOLO y RetinaFace se ejecutan entonces en float16 en MPS.
- El seguimiento de personas y objetos ejecuta YOLO sobre 16 fotogramas a la vez, en float16 en CUDA; en nuestra evaluación redujo a la mitad el tiempo de seguimiento con los mismos resultados.
- Si solo necesitas las salidas CSV y ELAN, desactiva `Render visualization videos` (`render_video=False`) para omitir el dibujo y la codificación de los vídeos anotados.

## Archivos de salida
Las salidas actuales pueden incluir:

- `persons.csv`
  - Resultados suavizados de seguimiento de personas tras fusionar pistas duplicadas y con cambio de ID (los usan las etapas posteriores; las fusiones se registran en `.persons_meta.json`)
- `persons_raw.csv`
  - Resultados suavizados de seguimiento de personas antes de ese posprocesado
- `.persons_meta.json`
  - Metadatos usados para validar la reutilización de person cache
- `objects.csv`
  - Resultados suavizados de seguimiento de objetos que no son personas
- `.objects_meta.json`
  - Metadatos usados para validar la reutilización de object cache
- `faces.csv`
  - Cajas de detección de rostro asignadas a tracks de persona
- `.faces_meta.json`
  - Metadatos usados para validar la reutilización de face cache
- `gaze.csv`
  - Puntos de mirada (interpolados y suavizados, ver `Gaze point smoothing`), probabilidad in/out y campos de dirección fuera de pantalla
- `gaze_heatmaps.npz`
  - Mapas de calor de mirada de los fotogramas muestreados en caché (float16; los fotogramas intermedios se reinterpolan al reutilizar la caché)
- `.gaze_meta.json`
  - Metadatos usados para validar la reutilización de gaze cache
- `annotation.csv`
  - Segmentos de mirada estilo ELAN o etiquetas para una sola imagen
- `all_points.jpg`
  - Visualización de puntos para entrada de imagen
- `all_points.mp4`
  - Visualización de puntos para entrada de video
- `person_<track_id>_heatmap.jpg`
  - Heatmap por persona para entrada de imagen
- `person_<track_id>_heatmap.mp4`
  - Heatmap por persona para entrada de video

Por defecto, los vídeos contienen solo los fotogramas en los que se estimó la mirada, a la frecuencia de la estimación de la mirada (10 FPS por defecto), así que cada punto de mirada dibujado es una estimación del modelo. Desactive `Render only the frames with estimated gaze` (`render_estimated_frames_only=False` en Python) para dibujar todos los fotogramas, con puntos de mirada interpolados entre ellos. En ambos casos los vídeos conservan la duración y el audio de la entrada. `gaze.csv` y `annotation.csv` siguen cubriendo todos los fotogramas.

Las carpetas temporales como `temp/` y `heatmaps/` se eliminan después de exportar.

## Contenido de CSV
Columnas de `persons.csv`:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

Columnas de `objects.csv`:

- `frame_idx`
- `cls`
- `track_id`
- `object_detected`
- `source`
- `conf`
- `x1`, `y1`, `x2`, `y2`
- `pose_keypoints`
- `label`

Columnas de `faces.csv`:

- `frame_idx`
- `track_id`
- `face_detected`
- `face_conf`
- `face_x1`, `face_y1`, `face_x2`, `face_y2`

Columnas de `gaze.csv`:

- `frame_idx`
- `track_id`
- `gaze_detected`
- `inout`
- `x_gaze`, `y_gaze`
- `offscreen_direction`
- `offscreen_yaw`
- `offscreen_pitch`

Columnas de `annotation.csv`:

- `tier`
- `start_time`
- `end_time`
- `gaze`

## Servidor de mirada en tiempo real

`eaglegaze-realtime` estima la mirada desde una cámara en vivo, fotograma a fotograma. Envía quién mira a quién a otro programa, como un sistema de diálogo o un robot. Una página del navegador muestra el resultado y permite cambiar los ajustes. El servidor solo se incluye en el paquete de Python, no en la aplicación de escritorio.

<p align="center">
  <img src="https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-interface-es.png" alt="Servidor de mirada en tiempo real de EAGLE" width="90%" />
</p>

```bash
eaglegaze-realtime                                   # elegir la fuente y los ajustes en el navegador
eaglegaze-realtime --source 0                        # empezar enseguida con la cámara 0
eaglegaze-realtime --source sample/robot.mp4 --loop  # el vídeo de ejemplo, reproducido en tiempo real
```

El servidor muestra su URL (por defecto http://127.0.0.1:8770). Desde la página se puede:

- elegir la fuente: una cámara del servidor, un archivo de vídeo, una URL de stream o la cámara del propio navegador;
- iniciar, pausar o detener el servidor;
- arrastrar sobre la imagen para marcar el robot.

Los ajustes se aplican al momento. **Guardar** los escribe en `~/.EAGLE/realtime_config.json`, o en el archivo indicado con `--config`. Si `--source` o el archivo de configuración indican una fuente, el procesamiento empieza enseguida, y la página sigue disponible para supervisar y cambiar ajustes. Un archivo de vídeo se reproduce a su velocidad real: los fotogramas que pasan mientras se procesa uno se omiten, como con una cámara. Para depurar, la página puede tocar un sonido suave mientras alguien mira al robot. En un servidor GPU remoto, reenvíe el puerto con `ssh -N -L 8770:localhost:8770 user@gpu-server`.

### Uso de la página

![Tiempo real, paso 1: elige la fuente y empieza](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step1-es.png)

Elige el tipo de fuente, indica el número de cámara, la ruta del archivo o la URL, y pulsa **Iniciar**. Un archivo de vídeo puede reproducirse en bucle. **Pausar** detiene el procesamiento sin detener el servidor.

![Tiempo real, paso 2: marca el robot y elige los objetivos](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step2-es.png)

Arrastra sobre la imagen alrededor del robot. Una mirada dentro de este recuadro cuenta como mirar al robot. **Objetivos** cambia entre caras, robot y otro, y lo mismo con partes del cuerpo.

![Tiempo real, paso 3: observa los objetivos y los eventos](https://raw.githubusercontent.com/Taiga-Mori/EAGLE/main/docs/media/realtime-step3-es.png)

La imagen muestra el punto de mirada y el objetivo de cada persona tal como los dibuja EAGLE. La tabla da el objetivo actual de cada persona, y el registro lista los mismos eventos que otros programas reciben de `/events`. En **Depuración** puede sonar un aviso mientras alguien mira al robot. **Guardar ajustes** conserva los ajustes para el próximo inicio.

El servidor aligera el procesamiento de EAGLE para un vídeo en vivo:

- las personas se siguen con YOLO pose;
- los recuadros de la cabeza salen de los puntos clave de la pose, sin detector de caras;
- los mapas de calor de la mirada se estiman con PaGE;
- los puntos de mirada se suavizan sobre los últimos 0,1 s;
- los objetivos se deciden y se dibujan con las reglas de EAGLE.

Fotogramas procesados por segundo con `sample/robot.mp4` (tres personas):

| GPU | Fotogramas por segundo |
| --- | ---: |
| RTX 3090 | unos 10 |
| A100 | unos 13 |
| L40S | unos 28 |

En el modo **face**, el predeterminado, un objetivo es uno de los siguientes:

- la cara de una persona (`person 2's face`);
- el robot (`robot`);
- `other`, para la mirada en cualquier otro lugar o fuera de la imagen.

El modo **body** también indica partes del cuerpo, el propio cuerpo de quien mira y las direcciones fuera de pantalla de EAGLE. Los ID de persona vienen del seguidor y no están ligados a los participantes; asócielos a los participantes en el programa receptor, por ejemplo por sus recuadros. Un nuevo objetivo se anuncia cuando el anterior lleva `stable_frames` fotogramas procesados sin aparecer (3 por defecto).

API para otros programas:

| Endpoint | Contenido |
| --- | --- |
| `GET /events` | Server-Sent Events. `gaze`: cambios de objetivo e inicio y fin de la mirada mutua. `status`: estado y velocidad. Con `?frames=1`, también `frame`: el resultado completo de cada fotograma. |
| `GET /state` | El resultado del último fotograma. |
| `POST /frame` | Envía un fotograma JPEG o PNG cuando la fuente es `push`. La cabecera opcional `X-Timestamp` da el momento de captura en segundos. |
| `POST /start`, `/pause`, `/config`, `/save`, `/reset`, `/shutdown` | Control, como lo usa la página. |

Así son los eventos `gaze`:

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

El motor también se puede usar sin el servidor, fotograma a fotograma:

```python
from eaglegaze.realtime import EngineConfig, RealtimeGazeEngine

engine = RealtimeGazeEngine(EngineConfig(robot_box=(380, 285, 855, 724)))
result = engine.process(frame_bgr, timestamp)  # personas, objetivos y eventos de este fotograma
annotated = engine.render(frame_bgr)           # el fotograma dibujado como en los vídeos de EAGLE
```

Ejecute `eaglegaze-realtime --help` para ver todas las opciones. El servidor no tiene inicio de sesión propio, y la página puede abrir archivos del servidor por su ruta. Solo escucha en localhost; use un túnel SSH en lugar de abrir el puerto a la red.

## Puntos de entrada para desarrollo
- [`app.py`](app.py)
  - interfaz de navegador local y lanzador
- [`main.py`](main.py)
  - Entrada mínima para smoke test local
- [`eaglegaze/pipeline.py`](eaglegaze/pipeline.py)
  - Fachada principal de la API Python

Uso mínimo en código:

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

## Aviso legal
- Usa este software bajo tu propio riesgo.
- EAGLE no garantiza la corrección de detecciones, estimaciones de mirada, asignaciones de objetivo ni anotaciones exportadas.
- La responsabilidad final de revisión y corrección permanece con el usuario.

## Licencia
La aplicación EAGLE y su código fuente se ofrecen bajo `AGPL-3.0-or-later`, que permite usos comerciales y no comerciales sujetos a sus condiciones. Consulta [LICENSE](LICENSE). Al publicar trabajos realizados con EAGLE, cita EAGLE según la [información de cita](CITATION.cff).

El código y los pesos de los modelos tienen sus propias licencias. El permiso de uso comercial de EAGLE no concede ese permiso para los modelos; comprueba las condiciones de cada modelo utilizado, incluidos los predeterminados. Los modelos descargados en tiempo de ejecución se distribuyen bajo sus propias licencias:

- Código y pesos de GAZELLE, GAZELLE-DINOv3 y PaGE: MIT License.
- Los pesos de GAZELLE-DINOv3 y PaGE incluyen o derivan de DINOv3, por lo que también se aplica la [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) (por ejemplo, incluir la licencia al redistribuir, mencionar DINOv3 en publicaciones y no usarlo con fines militares).
- Los pesos de SCRFD provienen de InsightFace, cuyos modelos preentrenados se ofrecen solo para investigación no comercial.
- Los pesos de GaT y el código Swin3D de Omnivore están bajo CC BY-NC 4.0 (solo uso no comercial).

## Agradecimientos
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
