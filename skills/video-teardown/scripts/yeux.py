"""YEUX : coupes, une image par plan, planches contact, mouvement de caméra, textes à l'écran."""
import json, os, subprocess, tempfile
from pathlib import Path
import numpy as np


def _run(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, encoding="utf-8", errors="replace")


def infos_video(video):
    d = json.loads(_run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video)]).stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    num, den = (v.get("avg_frame_rate", "0/1") if v else "0/1").split("/")
    return {
        "duree": float(d["format"]["duration"]),
        "largeur": v["width"] if v else 0, "hauteur": v["height"] if v else 0,
        "fps": round(float(num) / float(den), 3) if float(den) else 0.0,
        "codec_video": v["codec_name"] if v else None,
        "codec_audio": a["codec_name"] if a else None, "a_audio": a is not None,
    }


def scores_scene(video, tmp):
    """Score de changement d'image ffmpeg (0-1) pour chaque image."""
    _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), "-an", "-vf",
          "scale=192:-2,select='gte(scene,0)',metadata=print:key=lavfi.scene_score:file=scores.txt",
          "-f", "null", "-"], cwd=tmp)
    t, out = None, []
    for ligne in open(Path(tmp) / "scores.txt", encoding="utf-8"):
        if "pts_time:" in ligne:
            t = float(ligne.split("pts_time:")[1].split()[0])
        elif "scene_score=" in ligne and t is not None:
            out.append((t, float(ligne.split("=")[1])))
    return out


def transitions(video, fps_an=10, w=72, h=128):
    """Changements d'image progressifs (transition rapide, fondu, passage caméra 3D) ou flashs :
    distance de Bhattacharyya entre l'histogramme couleur des 0,3 s avant et des 0,3 s après. ESTIMÉ."""
    import cv2
    brut = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps_an},scale={w}:{h}",
                           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    im = np.frombuffer(brut, np.uint8)[: (len(brut) // (w * h * 3)) * w * h * 3].reshape(-1, h, w, 3)
    hs = []
    for f in im:
        x = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hs.append(x / max(x.sum(), 1))
    hs = np.array(hs, np.float32)
    g = np.zeros(len(hs))
    for i in range(3, len(hs) - 3):
        g[i] = cv2.compareHist(hs[i - 3:i].mean(0), hs[i + 1:i + 4].mean(0), cv2.HISTCMP_BHATTACHARYYA)
    return [(round((i + 0.5) / fps_an, 2), float(g[i])) for i in range(1, len(g) - 1)
            if g[i] == g[max(0, i - 5):i + 6].max() and g[i] > 0]


def detecter_coupes(scores, duree, seuil=0.3, ecart_min=0.15, trans=(), seuil_trans=0.5):
    cands = [(t, s) for t, s in scores if s >= seuil and t > 0.05]
    coupes = []
    for t, s in cands:
        if coupes and t - coupes[-1][0] < ecart_min:
            if s > coupes[-1][1]:
                coupes[-1] = (t, s)
            continue
        coupes.append((t, s))
    coupes = [(t, s, "franche") for t, s in coupes]
    for t, g in trans:  # progressives : seulement loin d'une coupe franche
        if g >= seuil_trans and 0.3 < t < duree - 0.3 and all(abs(t - c[0]) > 0.4 for c in coupes):
            coupes.append((t, g, "progressive ou flash"))
    coupes.sort()
    bornes = [0.0] + [t for t, _, _ in coupes] + [duree]
    plans = [{"n": i + 1, "debut": round(bornes[i], 3), "fin": round(bornes[i + 1], 3),
              "duree": round(bornes[i + 1] - bornes[i], 3)} for i in range(len(bornes) - 1)]
    return [{"t": round(t, 3), "score": round(s, 3), "type": ty} for t, s, ty in coupes], plans


def extraire_image(video, t, chemin, largeur=480):
    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
          "-frames:v", "1", "-vf", f"scale={largeur}:-2", "-q:v", "3", str(chemin)])
    return Path(chemin).exists()


def _police(taille):
    from PIL import ImageFont
    for nom in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=taille)
    except TypeError:
        return ImageFont.load_default()


def planche(images, etiquettes, chemin, colonnes=5, vignette=200):
    """Grille d'images avec une étiquette sous chacune."""
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert("RGB") for p in images]
    if not ims:
        return
    ratio = ims[0].height / ims[0].width
    w, h, bande = vignette, int(vignette * ratio), 26
    lignes = (len(ims) + colonnes - 1) // colonnes
    fond = Image.new("RGB", (colonnes * w, lignes * (h + bande)), (20, 20, 20))
    dessin, police = ImageDraw.Draw(fond), _police(16)
    for i, (im, et) in enumerate(zip(ims, etiquettes)):
        x, y = (i % colonnes) * w, (i // colonnes) * (h + bande)
        fond.paste(im.resize((w, h)), (x, y))
        dessin.text((x + 4, y + h + 3), et, fill=(255, 230, 0), font=police)
    fond.save(chemin, quality=85)


def images_par_plan(video, plans, dossier):
    d = Path(dossier) / "plans"
    d.mkdir(parents=True, exist_ok=True)
    for p in plans:
        chemin = d / f"plan_{p['n']:03d}.jpg"
        if extraire_image(video, p["debut"] + p["duree"] / 2, chemin):
            p["image"] = f"plans/{chemin.name}"
    faits = [p for p in plans if "image" in p]
    planches = []
    for k in range(0, len(faits), 20):
        lot = faits[k:k + 20]
        nom = f"planche_plans_{k // 20 + 1:02d}.jpg"
        planche([Path(dossier) / p["image"] for p in lot],
                [f"P{p['n']} {p['debut']:.1f}-{p['fin']:.1f}s" for p in lot], Path(dossier) / nom)
        planches.append(nom)
    return planches


def images_reguliere(video, duree, pas, tmp):
    """Images toutes les `pas` secondes (540 px de large) dans tmp ; retourne [(t, chemin)]."""
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf",
          f"fps=1/{pas},scale=540:-2", "-q:v", "3", str(Path(tmp) / "r_%05d.jpg")])
    fichiers = sorted(Path(tmp).glob("r_*.jpg"))
    return [(round(i * pas + pas / 2, 3), f) for i, f in enumerate(fichiers) if i * pas < duree]


def planches_temps(regulieres, dossier, chaque=1.0, pas=0.5):
    saut = max(1, int(round(chaque / pas)))
    choix = regulieres[::saut]
    noms = []
    for k in range(0, len(choix), 30):
        lot = choix[k:k + 30]
        nom = f"planche_temps_{k // 30 + 1:02d}.jpg"
        planche([f for _, f in lot], [f"{t:.1f}s" for t, _ in lot], Path(dossier) / nom, colonnes=6, vignette=170)
        noms.append(nom)
    return noms


def mouvement(video, infos, plans, fps_an=10, largeur=160):
    """Flux optique Farneback : translation globale (médiane) et zoom (composante radiale). ESTIMÉ."""
    import cv2
    h = int(round(infos["hauteur"] * largeur / max(infos["largeur"], 1) / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf",
                          f"fps={fps_an},scale={largeur}:{h},format=gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    taille = largeur * h
    yy, xx = np.mgrid[0:h, 0:largeur].astype(np.float32)
    rx, ry = xx - largeur / 2, yy - h / 2
    r2 = rx ** 2 + ry ** 2 + 1e-6
    mesures, prec, i = [], None, 0
    while True:
        brut = p.stdout.read(taille)
        if len(brut) < taille:
            break
        im = np.frombuffer(brut, np.uint8).reshape(h, largeur)
        t = (i + 0.5) / fps_an
        if prec is not None:
            f = cv2.calcOpticalFlowFarneback(prec, im, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fx, fy = f[..., 0], f[..., 1]
            dx, dy = float(np.median(fx)), float(np.median(fy))
            zoom = float(np.mean(((fx - dx) * rx + (fy - dy) * ry) / r2))
            mag = float(np.mean(np.hypot(fx, fy)))
            mesures.append((t, dx, dy, zoom, mag))
        prec, i = im, i + 1
    p.wait()
    for pl in plans:
        m = [x for x in mesures if pl["debut"] + 0.05 < x[0] < pl["fin"] - 0.05]
        if not m:
            pl["mouvement"] = "trop court"
            continue
        a = np.array(m)
        dx = np.mean(a[:, 1]) * fps_an / largeur * 100   # % de largeur par seconde
        dy = np.mean(a[:, 2]) * fps_an / largeur * 100
        z = np.mean(a[:, 3]) * fps_an * 100              # % d'agrandissement par seconde
        mag = np.mean(a[:, 4]) * fps_an / largeur * 100
        sec = np.std(a[:, 1]) * fps_an / largeur * 100
        etiq = []
        if z > 4: etiq.append("zoom avant")
        elif z < -4: etiq.append("zoom arrière")
        if abs(dx) > 6: etiq.append("panoramique vers la " + ("droite" if dx < 0 else "gauche"))
        if abs(dy) > 6: etiq.append("bascule vers le " + ("bas" if dy < 0 else "haut"))
        if sec > 25 and len(m) > 3: etiq.append("secousse")
        if not etiq:
            etiq.append("fixe" if mag < 4 else "caméra ~fixe, sujet en mouvement")
        pl["mouvement"] = ", ".join(etiq)
        pl["mvt_chiffres"] = {"dx_pct_s": round(float(dx), 1), "dy_pct_s": round(float(dy), 1),
                              "zoom_pct_s": round(float(z), 1), "agitation_pct_s": round(float(mag), 1)}
    return mesures


def ocr(regulieres, score_min=0.6):
    """Textes à l'écran (RapidOCR local). Retourne des segments fusionnés. ESTIMÉ."""
    from rapidocr_onnxruntime import RapidOCR
    moteur = RapidOCR()
    pas = regulieres[1][0] - regulieres[0][0] if len(regulieres) > 1 else 0.5
    par_image = []
    for t, f in regulieres:
        res, _ = moteur(str(f))
        textes = {}
        for boite, texte, score in (res or []):
            texte = " ".join(texte.split())
            latin = any(ch.isascii() and ch.isalnum() for ch in texte)
            etranger = any(ord(ch) > 0x2E80 for ch in texte)
            if float(score) >= score_min and sum(ch.isalnum() for ch in texte) >= 3 and latin and not etranger:
                ys = [pt[1] for pt in boite]
                textes[texte.upper()] = (texte, (min(ys) + max(ys)) / 2)
        par_image.append((t, textes))
    segments, ouverts = [], {}
    from difflib import SequenceMatcher
    for t, textes in par_image:
        for cle, (texte, y) in textes.items():
            if cle not in ouverts:  # lecture approximative du même texte (CANDES / CANDLES)
                proche = [k for k in ouverts if t - ouverts[k]["fin"] <= pas * 2.01
                          and SequenceMatcher(None, k, cle).ratio() >= 0.75]
                if proche:
                    cle = proche[0]
                    if len(texte) > len(ouverts[cle]["texte"]):
                        ouverts[cle]["texte"] = texte
            if cle in ouverts and t - ouverts[cle]["fin"] <= pas * 2.01:
                ouverts[cle]["fin"] = t
            else:
                if cle in ouverts:
                    segments.append(ouverts[cle])
                ouverts[cle] = {"texte": texte, "debut": t, "fin": t, "y": y}
    segments += ouverts.values()
    for s in segments:
        s["debut"], s["fin"] = round(s["debut"] - pas / 2, 2), round(s["fin"] + pas / 2, 2)
    return sorted(segments, key=lambda s: s["debut"])


def classer_textes(segments, mots):
    """Marque « sous-titre » un texte dont tous les mots sont prononcés à ±1,5 s ; sinon « texte incrusté »."""
    import re as _re
    norm = lambda x: _re.sub(r"[^a-z0-9àâçéèêëîïôûùüÿœ']", "", x.lower())
    for s in segments:
        dits = {norm(m["mot"]) for m in mots if s["debut"] - 1.5 <= m["debut"] <= s["fin"] + 1.5}
        jetons = [norm(w) for w in s["texte"].split() if norm(w)]
        colle = norm(s["texte"])
        ok = jetons and (all(j in dits for j in jetons) or any(colle == norm("".join(
            m["mot"] for m in mots[i:i + k])) for i in range(len(mots)) for k in (2, 3, 4)
            if s["debut"] - 1.5 <= mots[i]["debut"] <= s["fin"] + 1.5))
        s["type"] = "sous-titre" if ok else "texte incrusté"
    return segments
