"""README 用の画面の画像を、言語ごとに作る（解析の画面は4手順、リアルタイムの画面は3手順）。

EAGLE の画面とリアルタイムのサーバーを起動しておき、それぞれのアドレスを渡して実行する。サンプル動画を
実際に解析・処理しながら撮影し、操作する場所を番号付きの黄色い枠で示して、説明は画像の下に並べる。
動画は /tmp/eagle-readme に置いたものを使う（画像に写るパスを短くするため）。

    mkdir -p /tmp/eagle-readme && cp sample/three.mp4 sample/robot.mp4 /tmp/eagle-readme/
    eaglegaze --no-browser --port 8796
    eaglegaze-realtime --port 8782 --config /tmp/eagle-readme/realtime.json
    python docs/readme_screenshots.py http://127.0.0.1:8796 http://127.0.0.1:8782

必要なもの：pip install playwright pillow と playwright install chromium、Noto Sans CJK のフォント。
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "media"
WORK = Path("/tmp/eagle-readme")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_INDEX = {"en": 0, "ja": 0, "es": 0, "zh": 2}  # ttc の中の字形（0 は日本語、2 は簡体字）
AMBER, DARK, LIGHT = (249, 185, 49), (27, 28, 35), (241, 232, 216)
BAND = 56  # 画像の上に足す見出しの帯の高さ
ROBOT_BOX = (380, 285, 855, 724)  # robot.mp4 のロボットの位置（画像の画素）

# 見出しと説明の文言。README の読み手に合わせて各言語で書く。
TEXT = {
    "en": {
        "titles": ["Choose the input and the output", "Adjust the settings if needed", "Run the pipeline",
                   "Check the results"],
        "rt_titles": ["Choose the source and start", "Mark the robot and choose the targets",
                      "Watch the targets and events"],
        "input": "Path of an image or video on this machine (or Browse)",
        "preview": "A preview of the video", "output": "Folder for the results", "device": "GPU, Apple silicon or CPU",
        "details": "Detailed settings, grouped by stage", "help": "? explains each setting",
        "run": "Start the analysis", "progress": "Progress of each stage",
        "done": "Time taken", "paths": "ELAN file, CSV files and annotated video",
        "kind": "Camera, video file, stream URL or the browser camera", "path": "Video path (here played in a loop)",
        "start": "Start or pause", "drag": "Drag on the image to mark the robot",
        "robot": "The robot box; Clear removes it", "mode": "Faces, robot, other (or body parts too)",
        "view": "Gaze points and targets, as drawn in EAGLE's videos", "targets": "Current target of each person",
        "events": "The events other programs receive from /events", "sound": "A chime while someone looks at the robot",
        "save": "Save the settings for the next start",
    },
    "ja": {
        "titles": ["入力と出力を選ぶ", "必要なら設定を変える", "解析を実行する", "結果を確認する"],
        "rt_titles": ["入力元を選んで開始する", "ロボットの枠と判定の対象を決める", "注視先とイベントを見る"],
        "input": "このマシン上の画像・動画のパス（「参照」からも選べる）",
        "preview": "動画のプレビュー", "output": "結果を保存するフォルダー", "device": "GPU・Apple シリコン・CPU",
        "details": "段階ごとにまとめた詳細設定", "help": "「?」で各設定の説明を表示",
        "run": "解析を開始", "progress": "各段階の進み具合",
        "done": "かかった時間", "paths": "ELAN のファイル・CSV・注視先を描いた動画",
        "kind": "カメラ・動画ファイル・ストリーム URL・ブラウザのカメラ", "path": "動画のパス（ここではループ再生）",
        "start": "開始と中断", "drag": "映像の上をドラッグしてロボットを囲む",
        "robot": "ロボットの枠。「消す」で解除", "mode": "顔・ロボット・その他（体の部位も選べる）",
        "view": "EAGLE の動画と同じ描き方の注視点と注視先", "targets": "人物ごとのいまの注視先",
        "events": "他のプログラムが /events で受け取るイベント", "sound": "ロボットを見ている間に鳴る音",
        "save": "次回の起動のために設定を保存",
    },
    "zh": {
        "titles": ["选择输入和输出", "需要时修改设置", "运行分析", "查看结果"],
        "rt_titles": ["选择输入并开始", "标出机器人并选择注视目标", "查看注视目标和事件"],
        "input": "本机上图像或视频的路径（也可点“浏览”选择）",
        "preview": "视频预览", "output": "保存结果的文件夹", "device": "GPU、Apple 芯片或 CPU",
        "details": "按阶段分组的详细设置", "help": "点击 ? 查看各项设置的说明",
        "run": "开始分析", "progress": "各阶段的进度",
        "done": "所用时间", "paths": "ELAN 文件、CSV 文件和标注视频",
        "kind": "摄像头、视频文件、流 URL 或浏览器摄像头", "path": "视频路径（这里循环播放）",
        "start": "开始或暂停", "drag": "在图像上拖动，框出机器人",
        "robot": "机器人框；“清除”可删除", "mode": "人脸、机器人、其他（也可包括身体部位）",
        "view": "与 EAGLE 视频相同画法的注视点和目标", "targets": "每个人当前的注视目标",
        "events": "其他程序从 /events 收到的事件", "sound": "有人看机器人时播放的提示音",
        "save": "保存设置供下次启动使用",
    },
    "es": {
        "titles": ["Elige la entrada y la salida", "Ajusta los parámetros si hace falta", "Ejecuta el análisis",
                   "Revisa los resultados"],
        "rt_titles": ["Elige la fuente y empieza", "Marca el robot y elige los objetivos",
                      "Observa los objetivos y los eventos"],
        "input": "Ruta de una imagen o un vídeo en esta máquina (o Examinar)",
        "preview": "Vista previa del vídeo", "output": "Carpeta para los resultados", "device": "GPU, Apple silicon o CPU",
        "details": "Ajustes detallados, agrupados por etapa", "help": "? explica cada ajuste",
        "run": "Inicia el análisis", "progress": "Progreso de cada etapa",
        "done": "Tiempo empleado", "paths": "Archivo ELAN, archivos CSV y vídeo anotado",
        "kind": "Cámara, archivo de vídeo, URL de stream o cámara del navegador",
        "path": "Ruta del vídeo (aquí en bucle)", "start": "Iniciar o pausar",
        "drag": "Arrastra sobre la imagen para marcar el robot", "robot": "El recuadro del robot; Borrar lo quita",
        "mode": "Caras, robot, otro (o también partes del cuerpo)",
        "view": "Puntos de mirada y objetivos, dibujados como en los vídeos de EAGLE",
        "targets": "Objetivo actual de cada persona", "events": "Los eventos que otros programas reciben de /events",
        "sound": "Un sonido mientras alguien mira al robot", "save": "Guarda los ajustes para el próximo inicio",
    },
}


def boxes(page, selectors):
    """セレクタの部品をまとめて囲む枠（ページ全体の座標。ラベルごと含める）。"""
    found = page.evaluate("""selectors => selectors.map(selector => {
        const element = document.querySelector(selector);
        const target = element.closest('label') || element.closest('.field') || element.closest('.check') || element;
        const r = target.getBoundingClientRect();
        return [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY];
    })""", selectors)
    return min(b[0] for b in found), min(b[1] for b in found), max(b[2] for b in found), max(b[3] for b in found)


def annotate(shot, language, title, marks):
    """見出しの帯、番号付きの黄色い枠、画像の下に番号と説明の一覧を描く（UI を説明で隠さない）。"""
    image = Image.open(io.BytesIO(shot)).convert("RGB")
    index = FONT_INDEX[language]
    title_font = ImageFont.truetype(FONT, 26, index=index)
    number_font = ImageFont.truetype(FONT, 17, index=index)
    legend_font = ImageFont.truetype(FONT, 19, index=index)
    columns, line = 2, 38
    rows = -(-len(marks) // columns)
    legend = 18 + rows * line + 8
    canvas = Image.new("RGB", (image.width, BAND + image.height + legend), DARK)
    canvas.paste(image, (0, BAND))
    draw = ImageDraw.Draw(canvas)

    def badge(x, y, number):
        draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill=AMBER, outline=DARK, width=2)
        draw.text((x, y + 1), str(number), font=number_font, fill=DARK, anchor="mm")

    # 見出し：番号の丸と手順の名前
    step, name = title
    draw.ellipse((16, 10, 52, 46), fill=AMBER)
    draw.text((34, 28), str(step), font=title_font, fill=DARK, anchor="mm")
    draw.text((66, 28), name, font=title_font, fill=LIGHT, anchor="lm")
    for number, ((x1, y1, x2, y2), _) in enumerate(marks, 1):
        draw.rounded_rectangle((x1 - 5, y1 + BAND - 5, x2 + 5, y2 + BAND + 5), radius=8, outline=AMBER, width=4)
        badge(max(16, x1 - 5), max(BAND + 16, y1 + BAND - 5), number)
    # 画像の下に、番号と説明を2列で並べる
    top = BAND + image.height
    draw.line((0, top, canvas.width, top), fill=AMBER, width=2)
    width = canvas.width // columns
    for number, (_, key) in enumerate(marks, 1):
        column, row = (number - 1) // rows, (number - 1) % rows
        x, y = 24 + column * width, top + 18 + row * line + line / 2 - 4
        badge(x + 14, y, number)
        draw.text((x + 40, y), TEXT[language][key], font=legend_font, fill=LIGHT, anchor="lm")
    return canvas


def capture(page, plan, full=True):
    """ページ全体を撮り、plan の（セレクタ、説明のキー）を枠の位置に直す。

    リアルタイムの画面は表やイベントが更新され続けるので、撮影の前後で枠の位置が変わらなかった
    ときだけ採用する。
    """
    def measure():
        dx, dy = (0, 0) if full else page.evaluate("[scrollX, scrollY]")
        return [((x1 - dx, y1 - dy, x2 - dx, y2 - dy), key)
                for (x1, y1, x2, y2), key in ((boxes(page, selectors), key) for selectors, key in plan)]

    for _ in range(20):
        before = measure()
        shot = page.screenshot(full_page=full)
        if before == measure():
            return shot, before
        page.wait_for_timeout(200)
    raise RuntimeError("画面が落ち着かず、枠の位置を決められなかった")


def save(name, language, step, title, shot, marks):
    annotate(shot, language, (step, title), marks).save(OUT / f"{name}-step{step}-{language}.png", optimize=True)


def run_analysis(base, language, browser):
    """解析の画面：入力と出力 → 詳細設定 → 実行中 → 結果。"""
    context = browser.new_context(viewport={"width": 1200, "height": 900})
    context.add_init_script(f"localStorage.setItem('eaglegaze-language', '{language}')")
    page = context.new_page()
    page.goto(base)
    page.wait_for_selector("#device option", state="attached")
    page.fill("#input_path", str(WORK / "three.mp4"))
    page.dispatch_event("#input_path", "change")
    page.wait_for_function("document.querySelector('#thumbnail').complete && document.querySelector('#thumbnail').naturalWidth > 0")
    page.fill("#output_dir", str(WORK / f"three-{language}"))  # 言語ごとに別の出力にして、毎回最初から解析する
    page.wait_for_timeout(500)
    titles = TEXT[language]["titles"]
    shot = capture(page, [(["#input_path"], "input"), (["#previewCard"], "preview"),
                          (["#output_dir"], "output"), (["#device"], "device")])
    save("eagle", language, 1, titles[0], *shot)
    Image.open(io.BytesIO(shot[0])).convert("RGB").save(OUT / f"eagle-interface-{language}.png", optimize=True)

    page.click("details > summary")
    page.wait_for_timeout(500)
    page.evaluate("document.querySelector('details').scrollIntoView()")
    # 詳細設定は長いので、開いたところから画面1つ分を撮る
    top = page.evaluate("document.querySelector('details').getBoundingClientRect().top + scrollY - 24")
    full, marks = capture(page, [(["details > summary"], "details"), (["#settings .help"], "help")])
    image = Image.open(io.BytesIO(full))
    crop = image.crop((0, top, image.width, min(image.height, top + 1000)))
    marks = [((x1, y1 - top, x2, y2 - top), key) for (x1, y1, x2, y2), key in marks]
    buffer = io.BytesIO()
    crop.save(buffer, "PNG")
    save("eagle", language, 2, titles[1], buffer.getvalue(), marks)
    page.click("details > summary")

    page.click("#run")
    page.wait_for_function("(document.querySelector('#progress').value || 0) > 0.3", timeout=600000)
    page.evaluate("scrollTo(0, 0)")
    shot = capture(page, [(["#run"], "run"), (["#jobCard"], "progress")])
    save("eagle", language, 3, titles[2], *shot)

    page.wait_for_selector("#result ul", timeout=1200000)
    page.wait_for_timeout(500)
    page.evaluate("document.querySelector('#jobCard').scrollIntoView()")
    shot = capture(page, [(["#result p"], "done"), (["#result ul"], "paths")], full=False)
    save("eagle", language, 4, titles[3], *shot)
    context.close()


def post(base, path, payload):
    """リアルタイムのサーバーに操作を送る（プロキシを通さない）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(base + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return json.load(opener.open(request))


def run_realtime(base, language, browser):
    """リアルタイムの画面：入力元と開始 → ロボットの枠 → 注視先とイベント。"""
    post(base, "/pause", {})
    post(base, "/config", {"robot_box": None, "target_mode": "face"})
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    context.add_init_script(f"localStorage.setItem('eaglegaze-language', '{language}')")
    page = context.new_page()
    page.goto(base)
    page.wait_for_selector("#kind")
    page.select_option("#kind", "file")
    page.fill("#path", str(WORK / "robot.mp4"))
    page.check("#loop")
    page.click("#start")
    page.wait_for_function("document.querySelector('#stream').naturalWidth > 0", timeout=300000)
    page.wait_for_timeout(3000)
    titles = TEXT[language]["rt_titles"]
    shot = capture(page, [(["#kind"], "kind"), (["#path", "#loop"], "path"), (["#start", "#pause"], "start")])
    save("realtime", language, 1, titles[0], *shot)

    # 映像の上で実際にドラッグしてロボットの枠を描く
    frame = page.evaluate("document.querySelector('#overlay').getBoundingClientRect().toJSON()")
    image_w, image_h = 1104, 724
    point = lambda x, y: (frame["x"] + x / image_w * frame["width"], frame["y"] + y / image_h * frame["height"])
    page.mouse.move(*point(*ROBOT_BOX[:2]))
    page.mouse.down()
    page.mouse.move(*point((ROBOT_BOX[0] + ROBOT_BOX[2]) / 2, (ROBOT_BOX[1] + ROBOT_BOX[3]) / 2), steps=5)
    page.mouse.move(*point(ROBOT_BOX[2] - 1, ROBOT_BOX[3] - 1), steps=5)
    page.mouse.up()
    page.wait_for_timeout(4000)
    shot = capture(page, [(["#overlay"], "drag"), (["#target_mode"], "mode"), (["#robotText", "#clearRobot"], "robot")])
    save("realtime", language, 2, titles[1], *shot)

    page.evaluate("document.querySelector('#sound').closest('details').open = true")
    page.wait_for_timeout(6000)
    shot = capture(page, [(["#viewer"], "view"), (["#persons"], "targets"), (["#log"], "events"),
                          (["#sound", "#volume"], "sound"), (["#save"], "save")])
    save("realtime", language, 3, titles[2], *shot)
    Image.open(io.BytesIO(shot[0])).convert("RGB").save(OUT / f"realtime-interface-{language}.png", optimize=True)
    context.close()


def main():
    analysis, realtime = sys.argv[1], sys.argv[2]
    languages = sys.argv[3:] or list(TEXT)
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--no-proxy-server"])
        for language in languages:
            run_realtime(realtime, language, browser)
            run_analysis(analysis, language, browser)
            print(language, "完了", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
