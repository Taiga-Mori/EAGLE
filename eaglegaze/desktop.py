"""EAGLE's local browser UI in a native desktop window."""
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def wait_for_server(url, timeout=120):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=2):
                return True
        except OSError:
            time.sleep(.2)
    return False


def unblock_bundled_dlls():
    """Remove the "downloaded from the internet" mark from the packaged app's .NET DLLs.

    Windows copies the mark (the Zone.Identifier stream) of a downloaded zip onto every file
    extracted from it, and .NET Framework then refuses to load those assemblies: pywebview
    fails with "Failed to resolve Python.Runtime.Loader.Initialize". Only the app's own files
    are touched; a file that cannot be changed is left as it is.
    """
    if sys.platform != 'win32' or not getattr(sys, 'frozen', False):
        return
    bundle = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    for package in ('pythonnet', 'clr_loader', 'webview'):
        for folder, _, names in os.walk(os.path.join(bundle, package)):
            for name in names:
                if name.lower().endswith('.dll'):
                    try:
                        os.remove(os.path.join(folder, name) + ':Zone.Identifier')
                    except OSError:
                        pass  # no mark, or no permission to change the file


def self_test(report):
    """Check essential bundled resources and imports without opening a window."""
    checks = {}
    def check(name, action):
        try:
            checks[name] = {'ok': True, 'detail': str(action())}
        except Exception as error:
            checks[name] = {'ok': False, 'detail': f'{type(error).__name__}: {error}'}

    def torch_ops():
        import torch
        import torchvision
        kept = torchvision.ops.nms(torch.tensor([[0., 0., 10., 10.], [1., 1., 10., 10.]]),
                                   torch.tensor([.9, .8]), .5)
        cuda = f'CUDA {torch.version.cuda}' if torch.version.cuda else 'no CUDA'
        return f'{torch.__version__} ({cuda}), {torchvision.__version__}, NMS {kept.tolist()}'

    def web_files():
        from .web import STATIC
        missing = [name for name in ('index.html', 'app.js', 'i18n.js', 'help.js', 'style.css') if not (STATIC / name).is_file()]
        if missing:
            raise FileNotFoundError(', '.join(missing))
        vendor_license = STATIC.parent / '_retinaface' / 'LICENSE'
        if not vendor_license.is_file():
            raise FileNotFoundError(vendor_license)
        if hasattr(sys, '_MEIPASS'):
            for name in ('LICENSE', 'NOTICE'):
                path = Path(sys._MEIPASS) / name
                if not path.is_file():
                    raise FileNotFoundError(path)
        from .paths import PathManager
        path = PathManager().get().botsort_template_path
        if not path.is_file():
            raise FileNotFoundError(path)
        return 'UI and tracker configuration present'

    check('torchvision operations', torch_ops)
    check('ultralytics', lambda: __import__('ultralytics').__version__)
    check('mediapipe', lambda: __import__('mediapipe').__version__)
    check('pandas', lambda: __import__('pandas').__version__)
    check('opencv', lambda: __import__('cv2').__version__)
    check('scipy', lambda: __import__('scipy').__version__)
    check('einops', lambda: __import__('einops').__version__)
    check('transformers', lambda: __import__('transformers').__version__)
    check('huggingface hub', lambda: __import__('huggingface_hub').__version__)
    def onnxruntime_providers():
        import onnxruntime as ort
        return f"{ort.__version__}: {', '.join(ort.get_available_providers())}"

    check('onnxruntime', onnxruntime_providers)
    check('retinaface', lambda: __import__('eaglegaze._retinaface').__name__)
    check('timm', lambda: __import__('timm').__version__)
    check('model modules', lambda: __import__('eaglegaze.models').__name__)
    check('gaze modules', lambda: __import__('eaglegaze.gaze_models').__name__)
    check('webview', lambda: __import__('webview').__name__)
    check('web files', web_files)
    check('HTTPS certificates', lambda: __import__('certifi').where())
    passed = all(value['ok'] for value in checks.values())
    Path(report).write_text(json.dumps({'ok': passed, 'checks': checks}, indent=2), encoding='utf-8')
    raise SystemExit(0 if passed else 1)


def main():
    multiprocessing.freeze_support()
    if '--self-test' in sys.argv:
        index = sys.argv.index('--self-test')
        if index + 1 >= len(sys.argv):
            raise SystemExit('--self-test requires a report path')
        self_test(sys.argv[index + 1])
    if '--serve' in sys.argv:
        from .web import main as serve
        serve([argument for argument in sys.argv[1:] if argument != '--serve'] + ['--no-browser'])
        return

    unblock_bundled_dlls()  # before pywebview loads .NET (Windows)
    import webview
    from .web import run

    port = free_port()
    url = f'http://127.0.0.1:{port}/'
    state = {'server': None, 'window': None, 'closing': False}
    ready = threading.Event()

    def on_ready(server):
        state['server'] = server
        ready.set()

    def on_stop():
        if state['window'] is not None and not state['closing']:
            state['window'].destroy()

    server_thread = threading.Thread(target=run, args=('127.0.0.1', port, False, on_ready, on_stop), daemon=True)
    server_thread.start()
    if not ready.wait(120) or not wait_for_server(url):
        raise SystemExit('EAGLE could not start its local server.')
    window = webview.create_window('EAGLE', url, width=1100, height=850, min_size=(750, 550))
    state['window'] = window
    window.events.closed += lambda: state.update(closing=True)
    storage = Path.home() / '.EAGLE' / 'webview'
    storage.mkdir(parents=True, exist_ok=True)
    webview.start(private_mode=False, storage_path=str(storage))
    state['closing'] = True
    if state['server'] is not None:
        threading.Thread(target=state['server'].shutdown, daemon=True).start()
        server_thread.join(5)
    os._exit(0)


if __name__ == '__main__':
    main()
