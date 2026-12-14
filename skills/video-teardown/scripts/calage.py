"""CALAGE : où le monteur place chaque son (mot, coupe, temps musical, action visible), à quel niveau,
ce que fait la musique, et quand les sous-titres apparaissent par rapport au mot dit.
Test : python scripts/calage.py --selftest"""
import re, subprocess
from pathlib import Path
import numpy as np

X_MS = 80  # tolérance « sur » une cible (mot, coupe, temps, action) : ~2 images à 25-30 i/s
FUSION_S = 0.06  # un bruitage AST recalé à moins de 60 ms d'une attaque = le même son

# Heuristique de catégorie des mots (listes + suffixes), documentée dans SKILL.md.
ACTION = {
    "en": set("""shoot shot shoots shooting fire fired fires hit hits punch punched kick kicked grab grabbed grabs
throw threw throws tossed tosses toss break broke breaks smash smashed smashes slam slammed bang bangs banged
crash crashed run ran runs jump jumped fall fell falls drop dropped drops pull pulled pulls push pushed pushes
open opened opens close closed shut stab stabbed cut cuts kill killed attack attacked slap slapped snap snapped
swing swung sneak snuck climb climbed crawl crawled drive drove burst blew blow explode exploded explodes knock
knocked catch caught chase chased escape escaped rush rushed flip flipped spin spun spins lock locked tackle
tackled pick picked aim aimed reach reached slip slipped fly flew beat struck strike bite bit scream screamed
yell yelled shout shouted ring rang lights lit light swirls swirl rolls rolled bolt bolted pays paid nods nodded
loaded load loads dug dig digs smashes pulls stomp stomped slash slashed zap tap tapped click clicked""".split()),
    "fr": set("""tire tiré tirer frappe frappé frapper casse cassé casser ouvre ouvert ouvrir ferme fermé fermer saute
sauté sauter tombe tombé tomber court courir couru lance lancé lancer attrape attrapé pousse poussé explose explosé
claque claqué cogne cogné jette jeté jeter prend pris coupe coupé vole volé cache caché grimpe grimpé défonce
défoncé fonce foncé crie crié sonne sonné allume allumé balance balancé arrache arraché écrase écrasé""".split()),
}
NON_ACTION = set("""decided wanted needed seemed started noticed realized named used tried asked liked loved hated
thinking nothing something everything anything morning evening during being having ceiling building wedding
feeling meeting clothing painting ending thing king sibling interesting amazing called""".split())
OBJETS = {
    "en": set("""gun shotgun pistol rifle knife sword bomb dynamite door window car truck bike phone money cash coin
bag box bottle glass cup plate table chair bed key rope chain hammer axe bat ball rock stone brick wall gate fence
camera laptop computer tv ring watch wallet card bullet shell gas water ice cake food pizza egg toilet sink shower
mirror lamp alarm bell drum guitar piano helmet mask shoe boot hat safe vault drill chainsaw lighter match candle
cigarette needle pill plane boat train bus ladder shovel bucket pan pot fridge oven gold dust beam chunk stick
tunnel firecracker suit flake vein mine dollar buck""".split()),
    "fr": set("""pistolet fusil couteau épée bombe porte fenêtre voiture camion vélo téléphone argent pièce sac boîte
bouteille verre tasse assiette table chaise lit clé corde chaîne marteau hache batte balle pierre brique mur
caméra ordinateur bague montre portefeuille carte or poussière dynamite tunnel""".split()),
}
CHIFFRES = set("""one two three four five six seven eight nine ten eleven twelve thirteen fifteen twenty thirty forty
fifty hundred thousand million billion first second third un deux trois quatre cinq six sept huit neuf dix vingt
trente cent mille million milliard premier""".split())


def norm(x):
    return re.sub(r"[^a-z0-9àâçéèêëîïôûùüÿœ']", "", x.lower())


def categorie(mot, langue="en"):
    m = norm(mot).split("'")[0]
    if not m:
        return "autre"
    if re.search(r"\d", m) or m in CHIFFRES:
        return "chiffre"
    lg = langue if langue in ACTION else "en"
    if m in ACTION[lg]:
        return "verbe d'action"
    if lg == "en" and len(m) > 4 and m not in NON_ACTION and (m.endswith("ed") or m.endswith("ing")):
        return "verbe d'action"
    if m in OBJETS[lg] or m.rstrip("s") in OBJETS[lg] or m[:-1] in OBJETS[lg]:
        return "nom d'objet"
    return "autre"


def plus_proche(t, cibles):
    """(index, écart signé t - cible en s) de la cible la plus proche ; (None, None) si aucune."""
    if not len(cibles):
        return None, None
    c = np.asarray(cibles, float)
    i = int(np.argmin(np.abs(c - t)))
    return i, float(t - c[i])


def part_hasard(cibles, duree, tol):
    """Part du temps à moins de tol d'une cible : % qu'on obtiendrait en plaçant les sons au hasard."""
    if not len(cibles) or duree <= 0:
        return 0.0
    g = np.arange(0, duree, 0.01)
    c = np.sort(np.asarray(cibles, float))
    k = np.clip(np.searchsorted(c, g), 1, len(c) - 1) if len(c) > 1 else np.zeros(len(g), int)
    d = np.minimum(np.abs(g - c[k]), np.abs(g - c[np.maximum(k - 1, 0)]))
    return round(float(np.mean(d <= tol)) * 100, 1)


def grille_tempo(temps, duree):
    """Grille régulière (tempo médian, phase moyenne) : les temps librosa se collent aux attaques elles-mêmes,
    la grille non, donc « sur le temps » ne devient pas vrai par construction."""
    if len(temps) < 4:
        return list(temps)
    T = float(np.median(np.diff(temps)))
    ph = float(np.angle(np.mean(np.exp(2j * np.pi * np.asarray(temps) / T)))) / (2 * np.pi) * T % T
    return [round(float(x), 3) for x in np.arange(ph, duree, T)]


def diff_images(video, largeur=90):
    """Différence moyenne entre images consécutives (toutes les images), globale et par tiers (haut, milieu, bas)."""
    from yeux import infos_video
    info = infos_video(video)
    h = int(round(info["hauteur"] * largeur / max(info["largeur"], 1) / 2) * 2)
    brut = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"scale={largeur}:{h},format=gray",
                           "-f", "rawvideo", "-"], capture_output=True).stdout
    im = np.frombuffer(brut, np.uint8)[: len(brut) // (largeur * h) * largeur * h].reshape(-1, h, largeur).astype(np.int16)
    d = np.abs(np.diff(im, axis=0))
    tiers = [d[:, k * h // 3:(k + 1) * h // 3].mean(axis=(1, 2)) for k in range(3)]
    fps = info["fps"] or 30.0
    return {"fps": fps, "t": (np.arange(1, len(im)) / fps), "global": d.mean(axis=(1, 2)), "tiers": tiers}


def pics_visuels(dif, k=3.0):
    """Événements visuels : pics locaux de différence d'image (changement de plan, choc, mouvement brusque)."""
    g, t = dif["global"], dif["t"]
    if len(g) < 3:
        return []
    seuil = np.median(g) + k * 1.4826 * np.median(np.abs(g - np.median(g)))
    return [round(float(t[i]), 3) for i in range(1, len(g) - 1)
            if g[i] >= seuil and g[i] == g[max(0, i - 3):i + 4].max()]


def _rms_db(y, sr, a, b, mode="max", trame=0.02):
    a, b = max(0, int(a * sr)), min(len(y), int(b * sr))
    n = int(trame * sr)
    if b - a < n:
        return -120.0
    x = y[a:b - (b - a) % n].reshape(-1, n)
    r = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-6)
    return round(float(r.max() if mode == "max" else np.median(r)), 1)


def niveaux_autour(t, voix, sans, sr):
    son = _rms_db(sans, sr, t - 0.02, t + 0.15)
    avant = _rms_db(sans, sr, t - 0.6, t - 0.1, "mediane")
    apres = _rms_db(sans, sr, t + 0.25, t + 0.75, "mediane")
    v = _rms_db(voix, sr, t - 0.25, t + 0.25) if voix is not None else -120.0
    delta = apres - avant
    mus = ("coupe" if apres < -55 or delta < -20 else "baisse" if delta < -6 else "remonte" if delta > 6 else "continue")
    return {"son_db": son, "musique_avant_db": avant, "musique_apres_db": apres, "voix_db": v,
            "emergence_sur_musique_db": round(son - avant, 1), "son_moins_voix_db": round(son - v, 1) if v > -60 else None,
            "musique": mus}


def lister_sons(evenements, attaques, env_t=None, env=None):
    """Bruitages AST probables (instant recalé sur la plus forte attaque de leur fenêtre) + attaques fortes."""
    sons = []
    for e in [x for x in evenements if x["force"] == "probable"]:
        t = e["pic"]
        if env is not None and len(env):
            m = (env_t >= e["debut"]) & (env_t <= e["fin"])
            if m.any():
                t = float(env_t[m][np.argmax(env[m])])
        sons.append({"t": round(t, 3), "nom": e["fr"], "source": "AST", "ambigu": e["ambigu"], "score": e["score"]})
    for a in attaques:
        prem = next((s for s in sons if s["source"].startswith("AST") and abs(s["t"] - a["t"]) <= FUSION_S), None)
        if prem:
            prem["t"], prem["source"] = a["t"], "AST+attaque"
            continue
        nom = next((e["fr"] for e in evenements if e["debut"] <= a["t"] <= e["fin"]), "attaque forte (non nommée)")
        sons.append({"t": a["t"], "nom": nom, "source": "attaque", "ambigu": False, "score": None})
    # deux bruitages AST du même instant (porte + claquement) = un seul son, noms réunis
    uniq = []
    for s in sorted(sons, key=lambda s: s["t"]):
        if uniq and abs(s["t"] - uniq[-1]["t"]) <= FUSION_S and s["source"] != "attaque" and uniq[-1]["source"] != "attaque":
            if s["nom"] not in uniq[-1]["nom"]:
                uniq[-1]["nom"] += " + " + s["nom"]
            continue
        uniq.append(s)
    return uniq


def caler_sons(sons, mots, langue, coupes, temps, visuels):
    debuts = [m["debut"] for m in mots]
    act = [m["debut"] for m in mots if categorie(m["mot"], langue) == "verbe d'action"]
    for s in sons:
        i, e = plus_proche(s["t"], debuts)
        s["mot"] = None if i is None else {"mot": mots[i]["mot"], "categorie": categorie(mots[i]["mot"], langue),
                                           "ecart_ms": round(e * 1000)}
        for cle, liste in (("mot_action", act), ("coupe", coupes), ("temps_musical", temps), ("visuel", visuels)):
            _, e = plus_proche(s["t"], liste)
            s[cle + "_ecart_ms"] = None if e is None else round(e * 1000)
    return sons


def regles(sons, cibles, duree, tol_ms=X_MS):
    """Par cible : n, % de sons à ≤ tol_ms, % attendu au hasard, écart médian absolu et signé (+ = son après)."""
    r = {}
    for cle, liste in cibles.items():
        ec = [s[cle + "_ecart_ms"] for s in sons if s.get(cle + "_ecart_ms") is not None]
        if not ec:
            r[cle] = None
            continue
        a = np.abs(ec)
        r[cle] = {"n": len(ec), "pct_sur": round(float(np.mean(a <= tol_ms)) * 100, 1),
                  "pct_hasard": part_hasard(liste, duree, tol_ms / 1000), "mediane_abs_ms": round(float(np.median(a))),
                  "mediane_signee_ms": round(float(np.median(ec)))}
    return r


def apparition_textes(textes, dif, pas=0.5):
    """Instant d'apparition recalé à l'image : plus forte différence dans le tiers du texte, dans l'intervalle
    où l'OCR l'a vu apparaître (entre l'image d'avant et celle où il est lu)."""
    tiers = {"haut": 0, "milieu": 1, "bas": 2}
    for s in textes:
        t0 = s["debut"]
        if dif is None:
            s["apparition"], s["recale"] = t0, False
            continue
        g, t = dif["tiers"][tiers.get(s.get("position"), 2)], dif["t"]
        m = (t > t0 - pas / 2) & (t <= t0 + pas / 2 + 1e-6)
        s["apparition"], s["recale"] = (round(float(t[m][np.argmax(g[m])]), 3), True) if m.any() else (t0, False)
    return textes


def caler_sous_titres(textes, mots, tol_ms=X_MS):
    """Écart apparition du sous-titre - début du mot dit (premier mot du texte). Négatif = texte en avance."""
    lignes = []
    for s in [x for x in textes if x.get("type") == "sous-titre"]:
        jetons = [norm(w) for w in s["texte"].split() if norm(w)]
        colle = "".join(jetons)
        cands = [i for i, m in enumerate(mots) if abs(m["debut"] - s["apparition"]) <= 1.5 and (
            jetons and norm(m["mot"]) == jetons[0] or any(norm("".join(x["mot"] for x in mots[i:i + k])) == colle for k in (2, 3)))]
        if not cands:
            continue
        i = min(cands, key=lambda i: abs(mots[i]["debut"] - s["apparition"]))
        lignes.append({"texte": s["texte"], "apparition": s["apparition"], "recale": s["recale"], "mot": mots[i]["mot"],
                       "debut_mot": mots[i]["debut"], "ecart_ms": round((s["apparition"] - mots[i]["debut"]) * 1000)})
    if not lignes:
        return {"n": 0, "lignes": []}
    e = np.array([x["ecart_ms"] for x in lignes])
    return {"n": len(lignes), "pct_avance": round(float(np.mean(e < -tol_ms)) * 100, 1),
            "pct_a_temps": round(float(np.mean(np.abs(e) <= tol_ms)) * 100, 1),
            "pct_retard": round(float(np.mean(e > tol_ms)) * 100, 1), "mediane_ms": round(float(np.median(e))),
            "part_recalee_image": round(float(np.mean([x["recale"] for x in lignes])) * 100), "lignes": lignes}


def calage(D, video, out):
    """Point d'entrée appelé par analyser.py. Lit D (déjà rempli) et les pistes séparées de `out/pistes`."""
    import librosa, soundfile as sf
    p = Path(out) / "pistes"
    sans_f = p / "sans_voix.flac" if (p / "sans_voix.flac").exists() else p / "original.wav"
    sans, sr = sf.read(str(sans_f), dtype="float32", always_2d=True)
    sans = sans.mean(axis=1)
    voix = sf.read(str(p / "voix.flac"), dtype="float32", always_2d=True)[0].mean(axis=1) if (p / "voix.flac").exists() else None
    y = librosa.resample(sans, orig_sr=sr, target_sr=22050)
    env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=256)
    env_t = librosa.frames_to_time(np.arange(len(env)), sr=22050, hop_length=256)
    dif = diff_images(video)
    visuels = pics_visuels(dif)
    duree = D["infos"]["duree"]
    mots, langue = D["transcription"].get("mots", []), D["transcription"].get("langue", "en")
    coupes, temps = [c["t"] for c in D["coupes"]], grille_tempo(D["musique"].get("temps", []), D["infos"]["duree"])
    sons = caler_sons(lister_sons(D["evenements"], D["attaques"], env_t, env), mots, langue, coupes, temps, visuels)
    for s in sons:
        s.update(niveaux_autour(s["t"], voix, sans, sr))
        # demucs laisse passer des consonnes : son collé au début d'un mot et bien plus faible que la voix
        s["fuite_voix_probable"] = bool(s["source"] == "attaque" and s["mot"] and abs(s["mot"]["ecart_ms"]) <= 40
                                        and s["son_moins_voix_db"] is not None and s["son_moins_voix_db"] < -10)
    act = [m["debut"] for m in mots if categorie(m["mot"], langue) == "verbe d'action"]
    cibles = {"mot_action": act, "coupe": coupes, "temps_musical": temps, "visuel": visuels}
    propres = [s for s in sons if not s["fuite_voix_probable"]]
    nommes = [s for s in propres if s["source"] != "attaque"]
    cats = {}
    for s in propres:
        if s["mot"] and abs(s["mot"]["ecart_ms"]) <= X_MS:
            cats[s["mot"]["categorie"]] = cats.get(s["mot"]["categorie"], 0) + 1
    def med(cle, l):
        v = [s[cle] for s in l if s.get(cle) is not None]
        return round(float(np.median(v)), 1) if v else None
    mus = {}
    for s in propres:
        mus[s["musique"]] = mus.get(s["musique"], 0) + 1
    return {"tolerance_ms": X_MS, "nb_sons": len(sons), "nb_fuites_voix_probables": len(sons) - len(propres),
            "nb_evenements_visuels": len(visuels), "nb_mots_action": len(act), "evenements_visuels": visuels,
            "regles_tous": regles(propres, cibles, duree), "regles_nommes": regles(nommes, cibles, duree),
            "nb_nommes": len(nommes), "categories_mot_sous_le_son": cats,
            "niveaux_medians": {k: med(k, propres) for k in ("son_db", "musique_avant_db", "voix_db",
                                                                "emergence_sur_musique_db", "son_moins_voix_db")},
            "musique_pendant": mus, "sons": sons, "sous_titres": caler_sous_titres(apparition_textes([dict(x) for x in D["textes"]], dif), mots)}


def lignes_rapport(C):
    """Section Markdown « Calage » pour RAPPORT.md."""
    if not C:
        return ["## 3 bis. Calage des sons", "", "Étape calage absente ou en échec (voir État des étapes).", ""]
    X = C["tolerance_ms"]
    noms = {"mot_action": "un verbe d'action dit", "coupe": "une coupe", "temps_musical": "un temps de la grille de tempo",
            "visuel": "une action visible (pic d'image)"}
    L = ["## 3 bis. Calage : comment le monteur place chaque son", "",
         f"{C['nb_sons']} sons repérés (bruitages AST probables recalés + attaques fortes), dont {C['nb_fuites_voix_probables']} "
         f"écartés comme fuite probable de la voix (demucs). {C['nb_nommes']} sont nommés par AST. "
         f"{C['nb_evenements_visuels']} événements visuels, {C['nb_mots_action']} verbes d'action dits. Tolérance « sur » : {X} ms.", "",
         "| Le son tombe sur... | Tous les sons (% à ≤ X ms) | Hasard | Écart médian | Médiane signée (+ = son après) | Sons nommés AST (%) |",
         "|---|---|---|---|---|---|"]
    for k, nom in noms.items():
        a, b = C["regles_tous"].get(k), C["regles_nommes"].get(k)
        if not a:
            L.append(f"| {nom} | - | - | - | - | - |")
            continue
        L.append(f"| {nom} | {a['pct_sur']} % ({a['n']}) | {a['pct_hasard']} % | {a['mediane_abs_ms']} ms | {a['mediane_signee_ms']} ms | "
                 f"{b['pct_sur'] if b else '-'} % |")
    n = C["niveaux_medians"]
    L += ["", "Lecture : un % nettement au-dessus du « hasard » = règle du monteur ; proche du hasard = pas de règle.", "",
          f"Mot sous le son (à ≤ {X} ms) par catégorie : " + (", ".join(f"{k} {v}" for k, v in C["categories_mot_sous_le_son"].items()) or "aucun"), "",
          f"Niveaux médians (RMS, dBFS, pistes séparées) : son {n['son_db']} dB, musique juste avant {n['musique_avant_db']} dB, "
          f"voix autour {n['voix_db']} dB ; le son dépasse la musique de {n['emergence_sur_musique_db']} dB et la voix de {n['son_moins_voix_db']} dB.", "",
          "Musique pendant le son (avant -600/-100 ms vs après +250/+750 ms) : " + ", ".join(f"{k} {v}" for k, v in C["musique_pendant"].items()), ""]
    st = C["sous_titres"]
    if st["n"]:
        L += [f"Sous-titres : {st['n']} calés sur leur mot ; {st['pct_avance']} % en avance (> {X} ms avant le mot), {st['pct_a_temps']} % à ±{X} ms, "
              f"{st['pct_retard']} % en retard ; écart médian {st['mediane_ms']} ms (négatif = le texte arrive avant le mot). "
              "Apparition = image de plus forte variation dans le tiers du texte, entre deux lectures OCR (si le fond bouge plus que le texte, "
              "erreur possible jusqu'à ±250 ms ; mots de whisper à ±50-100 ms).", ""]
    L += ["| t (s) | Son | Source | Mot le plus proche (ms, catégorie) | Coupe | Beat | Visuel | Son / musique / voix (dB) | Musique |",
          "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:+d}"
    for s in C["sons"][:80]:
        m = s["mot"]
        mot = f"{m['mot']} {m['ecart_ms']:+d} ({m['categorie']})" if m else "-"
        L.append(f"| {s['t']:.2f} | {s['nom'][:30]}{' (fuite?)' if s['fuite_voix_probable'] else ''} | {s['source']} | {mot} | "
                 f"{f(s['coupe_ecart_ms'])} | {f(s['temps_musical_ecart_ms'])} | {f(s['visuel_ecart_ms'])} | "
                 f"{s['son_db']} / {s['musique_avant_db']} / {s['voix_db']} | {s['musique']} |")
    return L + [""]


def _selftest():
    """Données réelles copiées de ECOUTE-20261113_TRUkQ1wbV2E/donnees.json (VM, 17/11)."""
    mots = [{"debut": 0.0, "fin": 0.18, "mot": "He"}, {"debut": 0.18, "fin": 0.44, "mot": "loaded"},
            {"debut": 0.44, "fin": 0.62, "mot": "the"}, {"debut": 0.62, "fin": 0.9, "mot": "shotgun"},
            {"debut": 0.9, "fin": 1.2, "mot": "with"}]
    assert [categorie(m["mot"]) for m in mots] == ["autre", "verbe d'action", "autre", "nom d'objet", "autre"]
    assert categorie("10") == categorie("hundred") == "chiffre" and categorie("morning,") == "autre"
    evts = [{"fr": "porte", "debut": 1.5, "fin": 2.5, "pic": 1.75, "score": 0.232, "ambigu": False, "force": "probable"},
            {"fr": "claquement", "debut": 1.5, "fin": 2.0, "pic": 1.75, "score": 0.15, "ambigu": False, "force": "probable"},
            {"fr": "sonnerie", "debut": 0.0, "fin": 0.5, "pic": 0.25, "score": 0.078, "ambigu": False, "force": "faible"}]
    att = [{"t": 0.093, "force": 8.33}, {"t": 0.186, "force": 12.02}, {"t": 3.181, "force": 27.28}]
    sons = lister_sons(evts, att)
    assert [(s["t"], s["source"]) for s in sons] == [(0.093, "attaque"), (0.186, "attaque"), (1.75, "AST"), (3.181, "attaque")]
    assert sons[0]["nom"] == "sonnerie" and sons[2]["nom"] == "porte + claquement"
    caler_sons(sons, mots, "en", [3.2], [0.1, 0.7, 1.3, 1.9], [0.2, 3.17])
    assert sons[1]["mot"] == {"mot": "loaded", "categorie": "verbe d'action", "ecart_ms": 6}
    assert sons[3]["coupe_ecart_ms"] == -19 and sons[3]["visuel_ecart_ms"] == 11 and sons[0]["temps_musical_ecart_ms"] == -7
    r = regles(sons, {"mot_action": [0.18], "coupe": [3.2], "temps_musical": [0.1, 0.7, 1.3, 1.9], "visuel": [0.2, 3.17]}, 4.0)
    assert r["mot_action"]["pct_sur"] == 25.0 and r["coupe"]["mediane_abs_ms"] == 2232
    g = grille_tempo([0.1, 0.7, 1.3, 1.9], 3.0)
    assert len(g) == 5 and abs(g[0] - 0.1) < 1e-3 and abs(g[4] - 2.5) < 1e-3
    assert abs(part_hasard([1.0, 3.0], 4.0, 0.08) - 8.0) < 0.6
    st = caler_sous_titres([{"texte": "shotgun", "type": "sous-titre", "apparition": 0.5, "recale": False}], mots)
    assert st["n"] == 1 and st["lignes"][0]["ecart_ms"] == -120 and st["pct_avance"] == 100.0
    print("selftest calage : OK")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
