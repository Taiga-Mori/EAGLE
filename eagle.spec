# Build on each target OS: python -m PyInstaller --noconfirm eagle.spec
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files

root = Path(SPECPATH)
datas = [(str(root / 'assets'), 'assets'),
         (str(root / 'LICENSE'), '.'), (str(root / 'NOTICE'), '.')]
binaries = []
hiddenimports = ['eaglegaze.web', 'eaglegaze.desktop', 'lap']
for package in ('mediapipe', 'torchvision', 'transformers', 'onnxruntime', 'timm'):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h
for package in ('ultralytics', 'eaglegaze'):
    try:
        datas += collect_data_files(package, excludes=['realtime/**'])
    except ImportError:
        pass

a = Analysis([str(root / 'packaging' / 'EAGLE.py')], pathex=[str(root)],
    binaries=binaries, datas=datas, hiddenimports=hiddenimports,
    excludes=['eaglegaze.realtime'], noarchive=False)
pyz = PYZ(a.pure)
icon = str(root / 'assets' / ('icon_trans.icns' if sys.platform == 'darwin' else 'icon_trans.ico'))
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='EAGLE', console=False, icon=icon)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='EAGLE')
if sys.platform == 'darwin':
    app = BUNDLE(coll, name='EAGLE.app', icon=icon,
                 bundle_identifier='io.github.taiga-mori.eagle',
                 info_plist={'CFBundleName': 'EAGLE', 'CFBundleDisplayName': 'EAGLE',
                             'NSHighResolutionCapable': True, 'LSMinimumSystemVersion': '12.0'})
