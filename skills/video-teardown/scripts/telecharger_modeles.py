"""Télécharge les modèles gratuits (Hugging Face, sans compte ni clé) dans ../modeles/. Reprend un téléchargement coupé."""
import shutil, sys, urllib.request
from pathlib import Path

M = Path(__file__).resolve().parent.parent / "modeles"
H = "https://huggingface.co"
FICHIERS = {
    "ast/model_quantized.onnx": f"{H}/Xenova/ast-finetuned-audioset-10-10-0.4593/resolve/main/onnx/model_quantized.onnx",
    **({"ast/model.onnx": f"{H}/Xenova/ast-finetuned-audioset-10-10-0.4593/resolve/main/onnx/model.onnx"}
       if shutil.which("nvidia-smi") else {}),  # 347 Mo, pleine précision : seule version qui va vite sur GPU
    "ast/config.json": f"{H}/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/main/config.json",
    "ast/preprocessor_config.json": f"{H}/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/main/preprocessor_config.json",
    "demucs/htdemucs.th": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",  # fichier officiel de Meta, empreinte vérifiée avant chargement (oreilles.py)
    **{f"whisper-small/{f}": f"{H}/Systran/faster-whisper-small/resolve/main/{f}"
       for f in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")},
}


def telecharger(rel, url):
    dest = M / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD")
    total = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
    deja = dest.stat().st_size if dest.exists() else 0
    if total and deja == total:
        print(f"déjà là : {rel}")
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={deja}-"} if deja else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if deja else "wb") as f:
        while bloc := r.read(1 << 20):
            f.write(bloc)
    print(f"ok : {rel} ({dest.stat().st_size // 1_000_000} Mo)")


if __name__ == "__main__":
    erreurs = 0
    for rel, url in FICHIERS.items():
        try:
            telecharger(rel, url)
        except Exception as e:
            erreurs += 1
            print(f"ÉCHEC {rel} : {e} (le reste de l'analyse marchera sans cette étape)")
    sys.exit(1 if erreurs else 0)
