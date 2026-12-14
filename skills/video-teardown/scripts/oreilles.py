"""OREILLES : niveaux, silences, séparation demucs, transcription, bruitages (AudioSet), musique, spectrogrammes."""
import gc, hashlib, json, os, re, subprocess
from pathlib import Path
import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # demucs .th sous torch >= 2.6

# Groupes AudioSet (indices de MIT/ast-finetuned-audioset-10-10-0.4593)
PAROLE = set(range(0, 8)) | {15}
MUSIQUE = set(range(137, 283)) | set(range(27, 38))
IGNORES = {500, 506, 507, 508, 509, 510, 511, 512, 513, 514, 518, 524, 525, 526}
# instruments souvent utilisés comme bruitages (impact, cloche, scratch...) : gardés mais marqués « ambigu »
AMBIGUS = {162, 164, 165, 166, 168, 171, 177, 178, 181, 200, 205, 206, 215, 218}
FR = {"Whoosh, swoosh, swish": "whoosh", "Thump, thud": "impact sourd", "Thunk": "impact sec", "Bang": "bang",
      "Burst, pop": "pop", "Boom": "boom", "Ding": "ding", "Ping": "ping", "Chime": "carillon", "Bell": "cloche",
      "Beep, bleep": "bip", "Clicking": "clic", "Click": "clic", "Boing": "boing", "Zing": "zing", "Whip": "fouet",
      "Slap, smack": "claque", "Whack, thwack": "coup", "Smash, crash": "fracas", "Breaking": "casse",
      "Glass": "verre", "Shatter": "verre brisé", "Explosion": "explosion", "Gunshot, gunfire": "coup de feu",
      "Laughter": "rires", "Giggle": "petit rire", "Crowd": "foule", "Cheering": "acclamations",
      "Applause": "applaudissements", "Screaming": "cri", "Shout": "cri", "Gasp": "souffle coupé",
      "Sound effect": "effet sonore", "Cash register": "caisse enregistreuse", "Coin (dropping)": "pièce",
      "Camera": "appareil photo", "Typing": "frappe clavier", "Walk, footsteps": "pas", "Door": "porte",
      "Slam": "claquement", "Knock": "toc", "Tap": "tape", "Squeak": "couinement", "Splash, splatter": "éclaboussure",
      "Rumble": "grondement", "Thunder": "tonnerre", "Wind": "vent", "Scratching (performance technique)": "scratch",
      "Bass drum": "grosse caisse / impact grave", "Cymbal": "cymbale", "Gong": "gong", "Drum": "tambour",
      "Crack": "craquement", "Crunch": "craquement", "Clang": "bruit métallique", "Jingle, tinkle": "tintement",
      "Tick": "tic", "Tick-tock": "tic-tac", "Alarm": "alarme", "Siren": "sirène", "Buzzer": "buzzer",
      "Telephone bell ringing": "sonnerie", "Ringtone": "sonnerie", "Fart": "pet", "Finger snapping": "claquement de doigts",
      "Clapping": "claps", "Heart sounds, heartbeat": "battement de coeur", "Static": "grésillement",
      "Sine wave": "bip sinus", "Chirp tone": "bip montant", "Pulse": "pulsation", "Throbbing": "pulsation",
      "Vibration": "vibration", "Whir": "vrombissement", "Hum": "bourdonnement", "Rustle": "froissement",
      "Arrow": "flèche / sifflement", "Sonar": "sonar", "Effects unit": "effet audio", "Plop": "plop",
      "Bouncing": "rebond", "Squish": "écrasement mou", "Pour": "versement", "Mechanisms": "mécanisme",
      "Ratchet, pawl": "cliquet", "Video game music": "musique de jeu vidéo", "Music": "musique", "Speech": "parole"}


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def extraire_audio(video, chemin, sr=44100, canaux=2):
    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-ac", str(canaux),
          "-ar", str(sr), "-c:a", "pcm_s16le", str(chemin)])
    return Path(chemin).exists()


def niveaux(wav):
    """EBU R128 : intégré, LRA, crête vraie, courbe momentanée/courte. VÉRIFIÉ (mesure ffmpeg)."""
    err = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav), "-af", "ebur128=peak=true",
                "-f", "null", "-"]).stderr
    courbe = []
    for m in re.finditer(r"t:\s*([\d.]+)\s+TARGET:.*?M:\s*(-?[\d.]+|-inf)\s+S:\s*(-?[\d.]+|-inf)", err):
        t, mo, s = m.groups()
        courbe.append((float(t), float(mo) if mo != "-inf" else -120.0, float(s) if s != "-inf" else -120.0))
    resume = err[err.rfind("Summary:"):] if "Summary:" in err else ""
    def lire(cle):
        m = re.search(cle + r"\s*(-?[\d.]+|-inf)", resume)
        return float(m.group(1)) if m and m.group(1) != "-inf" else None
    return {"lufs_integre": lire(r"I:"), "lra": lire(r"LRA:"), "crete_vraie_dbtp": lire(r"Peak:"),
            "lufs_momentane_max": max((c[1] for c in courbe), default=None),
            "lufs_court_max": max((c[2] for c in courbe), default=None)}, courbe


def silences(wav, seuil_db=-45, duree_min=0.3):
    err = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav), "-af",
                f"silencedetect=n={seuil_db}dB:d={duree_min}", "-f", "null", "-"]).stderr
    debuts = [float(x) for x in re.findall(r"silence_start:\s*(-?[\d.]+)", err)]
    fins = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)", err)]
    return [{"debut": round(max(d, 0), 2), "fin": round(f, 2)} for d, f in zip(debuts, fins)]


def appareil_torch(choix):
    import torch
    if choix == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def separer(wav, dossier_modeles, sortie, appareil="auto", toutes=False):
    """demucs htdemucs : voix / batterie / basse / autres -> voix.flac + sans_voix.flac. ESTIMÉ (séparation IA)."""
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    dev = appareil_torch(appareil)
    repo = Path(dossier_modeles) / "demucs"
    if (repo / "htdemucs.th").exists():
        # le chargement exécute du code (pickle) : on refuse tout fichier qui n'est pas celui de Meta
        if hashlib.sha256((repo / "htdemucs.th").read_bytes()).hexdigest() != "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4":
            raise RuntimeError("htdemucs.th : empreinte SHA-256 inattendue, fichier non chargé")
        modele = get_model("htdemucs", repo=repo)
    else:
        modele = get_model("htdemucs")
    modele.eval()
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    x = torch.from_numpy(x.T.copy())
    ref = x.mean(0)
    moy, ecart = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        src = apply_model(modele, ((x - moy) / ecart)[None], device=dev, split=True, overlap=0.25, progress=False)[0]
    src = src * ecart + moy
    noms = list(modele.sources)
    pistes = {n: src[i].numpy().T for i, n in enumerate(noms)}
    d = Path(sortie) / "pistes"
    d.mkdir(parents=True, exist_ok=True)
    sf.write(str(d / "voix.flac"), pistes["vocals"], sr)
    sans = sum(pistes[n] for n in noms if n != "vocals")
    sf.write(str(d / "sans_voix.flac"), np.clip(sans, -1, 1), sr)
    if toutes:
        for n in noms:
            if n != "vocals":
                sf.write(str(d / f"{n}.flac"), np.clip(pistes[n], -1, 1), sr)
    del modele, src, pistes
    gc.collect()
    return {"voix": d / "voix.flac", "sans_voix": d / "sans_voix.flac", "appareil": dev}


def transcrire(audio, modele, langue=None, appareil="auto"):
    """faster-whisper mot à mot. ESTIMÉ (reconnaissance vocale)."""
    import ctranslate2
    from faster_whisper import WhisperModel
    essais = []
    if appareil != "cpu" and ctranslate2.get_cuda_device_count() > 0:
        essais.append(("cuda", "float16"))
    essais.append(("cpu", "int8"))
    import librosa
    y = librosa.load(str(audio), sr=16000, mono=True)[0]  # tableau : évite av.open (PyAV récent incompatible)
    derniere = None
    for dev, ct in essais:
        try:
            m = WhisperModel(str(modele), device=dev, compute_type=ct)
            segs, info = m.transcribe(y, language=langue, word_timestamps=True, vad_filter=True, beam_size=5)
            mots, phrases = [], []
            for s in segs:
                phrases.append({"debut": round(s.start, 2), "fin": round(s.end, 2), "texte": s.text.strip()})
                for w in (s.words or []):
                    mots.append({"debut": round(w.start, 2), "fin": round(w.end, 2), "mot": w.word.strip(),
                                 "proba": round(w.probability, 2)})
            del m
            gc.collect()
            return {"langue": info.language, "proba_langue": round(info.language_probability, 2),
                    "appareil": dev, "phrases": phrases, "mots": mots}
        except Exception as e:  # cublas absent, etc. -> essai suivant
            derniere = e
    raise derniere


def classer_sons(audio, dossier_modeles, fenetre=1.0, pas=0.5, appareil="auto", lot=8):
    """AST AudioSet (527 classes) en ONNX, fenêtres de `fenetre` s tous les `pas` s. Retourne temps, probas, labels."""
    import librosa
    import torch  # avant onnxruntime : charge les DLL CUDA/cuDNN que onnxruntime-gpu réutilise
    import onnxruntime as ort
    d = Path(dossier_modeles) / "ast"
    labels = [v for _, v in sorted(json.load(open(d / "config.json", encoding="utf-8"))["id2label"].items(),
                                   key=lambda kv: int(kv[0]))]
    pp = json.load(open(d / "preprocessor_config.json", encoding="utf-8"))
    import torchaudio.compliance.kaldi as kaldi

    def fe(morceaux):  # identique à ASTFeatureExtractor (transformers), sans dépendre de transformers
        sortie = []
        for m in morceaux:
            fb = kaldi.fbank(torch.from_numpy(np.asarray(m, np.float32))[None], sample_frequency=16000,
                             window_type="hanning", num_mel_bins=pp.get("num_mel_bins", 128), htk_compat=True,
                             use_energy=False, dither=0.0, frame_shift=10).numpy()
            n = pp.get("max_length", 1024)
            fb = fb[:n] if len(fb) >= n else np.pad(fb, ((0, n - len(fb)), (0, 0)))
            sortie.append((fb - pp.get("mean", -4.2677393)) / (pp.get("std", 4.5689974) * 2))
        return np.stack(sortie).astype(np.float32)
    fournisseurs = ["CPUExecutionProvider"]
    if appareil != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        fournisseurs.insert(0, "CUDAExecutionProvider")
    # GPU : modèle pleine précision (le quantifié int8 retombe sur CPU, aussi lent qu'en CPU)
    onnx = d / "model.onnx" if len(fournisseurs) > 1 and (d / "model.onnx").exists() else d / "model_quantized.onnx"
    sess = ort.InferenceSession(str(onnx), providers=fournisseurs)
    nom_entree = sess.get_inputs()[0].name
    y, sr = librosa.load(str(audio), sr=16000, mono=True)
    duree = len(y) / sr
    centres = np.arange(pas / 2, duree, pas)
    morceaux = []
    for c in centres:
        a, b = int(max(0, c - fenetre / 2) * sr), int(min(duree, c + fenetre / 2) * sr)
        morceaux.append(y[a:b] if b - a > 400 else np.zeros(400, np.float32))
    probas = []
    for k in range(0, len(morceaux), lot):
        x = fe(morceaux[k:k + lot])
        try:
            sortie = sess.run(None, {nom_entree: x})[0]
        except Exception:
            sortie = np.concatenate([sess.run(None, {nom_entree: x[i:i + 1]})[0] for i in range(len(x))])
        probas.append(1 / (1 + np.exp(-sortie)))
    return centres, np.concatenate(probas) if probas else np.zeros((0, len(labels))), labels


def evenements(centres, probas, labels, seuil=0.12, facteur_pic=4.0, pas=0.5, plancher=0.07):
    """Bruitages : classes hors parole/musique/ambiance. « probable » si score >= seuil ;
    « faible » si plancher <= score < seuil ET score >= facteur_pic x sa médiane sur la vidéo (pic isolé)."""
    if len(probas) == 0:
        return []
    med = np.median(probas, axis=0)
    brut = []
    for i, c in enumerate(centres):
        for j in np.argsort(probas[i])[::-1][:12]:
            if j in PAROLE or j in IGNORES or (j in MUSIQUE and j not in AMBIGUS):
                continue
            s = float(probas[i, j])
            if s >= seuil or (s >= plancher and s >= facteur_pic * max(med[j], 1e-4)):
                brut.append((c, j, s))
    evts = []
    for c, j, s in sorted(brut, key=lambda e: (e[1], e[0])):
        dernier = next((e for e in reversed(evts) if e["idx"] == j), None)
        if dernier and c - dernier["_dernier"] <= pas * 1.01:
            dernier["fin"] = round(c + pas / 2, 2)
            dernier["_dernier"] = c
            if s > dernier["score"]:
                dernier["score"], dernier["pic"] = round(s, 3), round(c, 2)
        else:
            evts.append({"idx": int(j), "label": labels[j], "fr": FR.get(labels[j], labels[j]),
                         "debut": round(c - pas / 2, 2), "fin": round(c + pas / 2, 2), "pic": round(c, 2),
                         "score": round(s, 3), "ambigu": j in AMBIGUS, "_dernier": c})
    for e in evts:
        e.pop("_dernier")
        e["force"] = "probable" if e["score"] >= seuil else "faible"
    return sorted(evts, key=lambda e: e["debut"])


def attaques(audio):
    """Attaques fortes (transitoires) sur la piste sans voix. VÉRIFIÉ (mesure du signal), nature ESTIMÉE."""
    import librosa
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr)
    fr = librosa.onset.onset_detect(onset_envelope=env, sr=sr, backtrack=False)
    if len(fr) == 0:
        return []
    forces = env[fr]
    seuil = np.median(forces) + 1.5 * (np.median(np.abs(forces - np.median(forces))) * 1.4826)
    t = librosa.frames_to_time(fr, sr=sr)
    return [{"t": round(float(a), 3), "force": round(float(f), 2)} for a, f in zip(t, forces) if f >= seuil]


def musique(audio, centres, probas):
    """Tempo, temps, sections (librosa) + présence de musique (score AST « Music »). ESTIMÉ."""
    import librosa
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    duree = len(y) / sr
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    t_beats = librosa.frames_to_time(beats, sr=sr)
    sections = []
    try:
        hop = 512
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)
        feat = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1)])
        k = int(np.clip(round(duree / 8), 2, 8))
        bornes = librosa.segment.agglomerative(feat, k)
        tb = list(librosa.frames_to_time(bornes, sr=sr, hop_length=hop)) + [duree]
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        rms_db = 20 * np.log10(rms + 1e-6)
        for a, b in zip(tb[:-1], tb[1:]):
            fa, fb = int(a * sr / hop), max(int(b * sr / hop), int(a * sr / hop) + 1)
            sections.append({"debut": round(float(a), 2), "fin": round(float(b), 2),
                             "niveau_db": round(float(np.mean(rms_db[fa:fb])), 1)})
        if sections:
            ref = np.median([s["niveau_db"] for s in sections])
            for s in sections:
                s["energie"] = "forte" if s["niveau_db"] > ref + 3 else ("calme" if s["niveau_db"] < ref - 3 else "moyenne")
    except Exception as e:
        sections = [{"erreur": str(e)}]
    presence = []
    if len(probas):
        m = probas[:, 137]
        for c, s in zip(centres, m):
            presence.append((round(float(c), 2), round(float(s), 3)))
    part = float(np.mean(probas[:, 137] > 0.3)) if len(probas) else None
    genres = []
    if len(probas):
        moy = probas.mean(axis=0)
        genres = [int(j) for j in np.argsort(moy)[::-1] if j in MUSIQUE and j not in (137, 138)][:5]
    return {"tempo_bpm": round(tempo, 1), "temps": [round(float(t), 3) for t in t_beats], "sections": sections,
            "part_avec_musique": None if part is None else round(part, 2), "presence": presence, "_genres": genres}


def spectrogramme(audio, chemin, titre, coupes=(), evts=(), duree=None):
    import librosa, librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    d = duree or len(y) / sr
    fig, ax = plt.subplots(figsize=(min(max(12, d / 2.5), 32), 4.5), dpi=90)
    librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    for c in coupes:
        ax.axvline(c, color="cyan", lw=0.8, ls="--")
    for e in evts:
        ax.annotate(e["fr"][:14], (e["pic"], 9000), color="white", fontsize=7, rotation=90, va="top")
    ax.set_title(titre + "  (traits cyan = coupes)")
    ax.set_xticks(np.arange(0, d + 0.01, 1.0 if d <= 90 else 5.0))
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)
