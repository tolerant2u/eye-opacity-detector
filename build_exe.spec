# -*- mode: python ; coding: utf-8 -*-
# Spec-файл для сборки eye-opacity-detector в ОДИН exe (onefile) через PyInstaller.
# Модель, DirectML.dll, torch и все зависимости упаковываются внутрь одного файла.
# Сборка: .venv\Scripts\python.exe -m PyInstaller build_exe.spec --noconfirm

import os
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

block_cipher = None

# Собираем все подмодули torch — иначе PyInstaller их не найдёт
hidden_imports = []
hidden_imports += collect_submodules("torch")
hidden_imports += collect_submodules("torchvision")
hidden_imports += collect_submodules("PIL")
hidden_imports += collect_submodules("cv2")
hidden_imports += collect_submodules("numpy")
# segmentation_models_pytorch (U-Net с ResNet18) и его зависимости
hidden_imports += collect_submodules("segmentation_models_pytorch")
hidden_imports += [
    "timm",
    "huggingface_hub",
    "safetensors",
    "safetensors.torch",
]
hidden_imports += [
    "tkinter",
    "tkinter.filedialog",
    "tkinter.messagebox",
    "tkinter.ttk",
]

# Данные, которые нужно положить внутрь сборки (_internal)
datas = []
datas += collect_data_files("torch")
datas += collect_data_files("segmentation_models_pytorch")
# torch_directml загружает DirectML.dll из своей папки пакета (os.path.dirname(__file__)),
# поэтому кладём DLL в _internal/torch_directml/, иначе exe молча падает на CPU.
try:
    import importlib.util
    _dml_spec = importlib.util.find_spec("torch_directml")
    if _dml_spec and _dml_spec.origin:
        _dml_dll = os.path.join(os.path.dirname(_dml_spec.origin), "DirectML.dll")
        if os.path.exists(_dml_dll):
            datas.append((_dml_dll, "torch_directml"))
            print(f"INFO: DirectML.dll добавлен в сборку: {_dml_dll}")
        else:
            print(f"WARNING: DirectML.dll не найден: {_dml_dll}")
    else:
        print("WARNING: пакет torch_directml не найден")
except Exception as _e:
    print(f"WARNING: не удалось добавить DirectML.dll: {_e}")
# Модель кладём внутрь сборки — она будет частью дистрибутива
_model_path = os.path.join(os.path.dirname(os.path.abspath(SPEC)), "models", "unet_corneal_opacity.pt")
if os.path.exists(_model_path):
    datas.append((_model_path, "."))
else:
    print(f"WARNING: модель не найдена: {_model_path}")
# Фильтр входных снимков: MobileNetV2 (глаз/не глаз), YuNet (лица), порог в meta
for _aux_name in ("eye_gate_mobilenet_v2.pt", "eye_gate_meta.json", "face_detection_yunet_2023mar.onnx"):
    _aux_path = os.path.join(os.path.dirname(os.path.abspath(SPEC)), "models", _aux_name)
    if os.path.exists(_aux_path):
        datas.append((_aux_path, "."))
    else:
        print(f"WARNING: вспомогательный файл не найден: {_aux_path}")

a = Analysis(
    ["scripts/main.py"],
    pathex=["scripts"],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Исключаем лишнее — уменьшает размер
        "matplotlib",
        "scipy",
        "pandas",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "torch.test",
        "torch.utils.tensorboard",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# Onefile: все binaries/datas пакуются прямо в EXE (COLLECT не нужен).
# При запуске PyInstaller распаковывает содержимое во временную папку _MEIxxxx,
# поэтому первый старт занимает больше времени, чем у onedir-сборки.
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="eye_opacity_detector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # без консольного окна
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

