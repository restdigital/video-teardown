"""Crée le venv du skill (.venv-windows ou .venv-linux) et installe les paquets gratuits, puis les modèles.
Usage : python scripts/installer.py   (relançable : reprend où il s'est arrêté)"""
import platform, shutil, subprocess, sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
WIN = platform.system() == "Windows"
VENV = SKILL / (".venv-windows" if WIN else ".venv-linux")
PY = VENV / ("Scripts/python.exe" if WIN else "bin/python")


def pip(*args):
    print(">", "pip", *args, flush=True)
    return subprocess.call([str(PY), "-m", "pip", "install", "--disable-pip-version-check", *args])


if not PY.exists():
    if sys.version_info >= (3, 13):  # torch 2.5.1 n'a pas de roue pour 3.13+
        sys.exit("Lance l'installeur avec Python 3.10 à 3.12 (ex. py -3.12 scripts/installer.py, ou le python de uv).")
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
# torch : version CUDA si une carte NVIDIA est présente (Windows), sinon PyPI
if subprocess.call([str(PY), "-c", "import torch"], stderr=subprocess.DEVNULL) != 0:
    ok = 1
    if shutil.which("nvidia-smi"):
        ok = pip("torch==2.5.1", "torchaudio==2.5.1", "--index-url", "https://download.pytorch.org/whl/cu121")
    if ok != 0:
        pip("torch==2.5.1", "torchaudio==2.5.1")
pip("-r", str(SKILL / "scripts" / "requirements.txt"))
# AST sur GPU : onnxruntime-gpu 1.23 = CUDA 12, comme torch cu121 (1.24+ demande CUDA 13).
# faster-whisper tire onnxruntime (CPU) qui écrase la version GPU : on le retire puis on remet la GPU.
if shutil.which("nvidia-smi"):
    subprocess.call([str(PY), "-m", "pip", "uninstall", "-y", "onnxruntime"])
    pip("--force-reinstall", "--no-deps", "onnxruntime-gpu==1.23.2")
pip("--no-deps", "demucs==4.0.1", "rapidocr_onnxruntime")
subprocess.call([str(PY), str(SKILL / "scripts" / "telecharger_modeles.py")])
print("Installé. Python du skill :", PY)
