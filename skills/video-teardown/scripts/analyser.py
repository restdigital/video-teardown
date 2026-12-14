"""Analyse complète d'une vidéo : yeux (plans, images, mouvement, texte), oreilles (voix, musique, bruitages), synthèse.

Usage : python scripts/analyser.py <video.mp4> --sortie <dossier> [options]
"""
import argparse, csv, json, os, pickle, platform, subprocess, sys, tempfile, time, traceback
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
if (SKILL / "source.txt").exists():  # copie installée (~/.claude/skills...) : venv, modèles et code à jour restent à la source
    SKILL = Path((SKILL / "source.txt").read_text(encoding="utf-8").strip())
MODELES = SKILL / "modeles"


def _relancer_dans_venv():
    """Si un .venv du skill existe et qu'on n'y est pas, relance le script avec son Python."""
    cand = [os.environ.get("AVC_PYTHON", "")]
    if platform.system() == "Windows":
        cand.append(str(SKILL / ".venv-windows" / "Scripts" / "python.exe"))
    else:
        cand.append(str(SKILL / ".venv-linux" / "bin" / "python"))
    for c in cand:
        if c and Path(c).exists() and Path(c).resolve() != Path(sys.executable).resolve() \
                and not os.environ.get("AVC_DANS_VENV"):
            env = dict(os.environ, AVC_DANS_VENV="1")
            sys.exit(subprocess.call([c, str(SKILL / "scripts" / "analyser.py")] + sys.argv[1:], env=env))


_relancer_dans_venv()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import yeux, oreilles, calage  # noqa: E402


def journal(msg, f=None):
    ligne = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(ligne, flush=True)
    if f:
        with open(f, "a", encoding="utf-8") as h:
            h.write(ligne + "\n")


def fs(x, d=2):
    return f"{x:.{d}f}".replace(".", ",") if isinstance(x, (int, float)) else "-"


def proche(t, liste, tol):
    return min((abs(t - x) for x in liste), default=99) <= tol


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--modele-whisper", default=None, help="dossier faster-whisper ou nom (small, medium, large-v3)")
    ap.add_argument("--langue", default=None, help="fr, en... (auto par défaut)")
    ap.add_argument("--appareil", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seuil-coupe", type=float, default=0.30)
    ap.add_argument("--seuil-transition", type=float, default=0.5, help="0-1, changements progressifs (histogramme)")
    ap.add_argument("--seuil-son", type=float, default=0.12)
    ap.add_argument("--ocr-pas", type=float, default=0.5)
    ap.add_argument("--sans-ocr", action="store_true")
    ap.add_argument("--sans-separation", action="store_true")
    ap.add_argument("--toutes-pistes", action="store_true", help="garde aussi batterie/basse/autres")
    ap.add_argument("--refaire", default="", help="étapes à recalculer malgré le cache (ex. ocr,niveaux ou tout)")
    a = ap.parse_args()

    video = Path(a.video).resolve()
    out = Path(a.sortie).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "analyse.log"
    etat, D, t0 = {}, {"video": str(video), "date": time.strftime("%Y-%m-%d %H:%M")}, time.time()

    durees = {}
    refaire = set((a.refaire or "").split(","))
    cache = out / "cache"
    cache.mkdir(exist_ok=True)

    def etape(nom, fn, cle=""):
        t = time.time()
        fc = cache / f"{nom}{cle}.pkl"
        if fc.exists() and nom not in refaire and "tout" not in refaire and nom not in ("spectrogrammes", "timeline_png"):  # reprise : étape déjà faite
            r, duree_etape = pickle.loads(fc.read_bytes())
            etat[nom] = f"ok ({duree_etape:.0f} s, reprise)"
            durees[nom] = duree_etape
            return r
        journal(f"{nom}...", log)
        try:
            r = fn()
            fc.write_bytes(pickle.dumps((r, time.time() - t)))
            etat[nom] = f"ok ({time.time() - t:.0f} s)"
            durees[nom] = time.time() - t
            journal(f"{nom} : {etat[nom]}", log)
            return r
        except Exception as e:
            etat[nom] = f"ÉCHEC : {type(e).__name__}: {str(e)[:200]}"
            journal(f"{nom} : {etat[nom]}\n{traceback.format_exc()}", log)
            return None

    info = yeux.infos_video(video)
    D["infos"] = info
    duree = info["duree"]
    tmp = tempfile.TemporaryDirectory()

    # ---------- YEUX ----------
    scores = etape("coupes", lambda: yeux.scores_scene(video, tmp.name)) or []
    trans = etape("transitions", lambda: yeux.transitions(video)) or []
    coupes, plans = yeux.detecter_coupes(scores, duree, a.seuil_coupe, trans=trans, seuil_trans=a.seuil_transition)
    D["coupes"], D["plans"] = coupes, plans
    cle_plans = "_" + str(abs(hash(tuple(c["t"] for c in coupes))) % 10**8)  # cache lié au découpage
    r = etape("images_par_plan", lambda: (yeux.images_par_plan(video, plans, out), plans), cle=cle_plans)
    if r:
        D["planches_plans"], plans = r
        D["plans"] = plans
    reg = etape("images_regulieres", lambda: yeux.images_reguliere(video, duree, a.ocr_pas, (cache / "images").mkdir(exist_ok=True) or cache / "images")) or []
    D["planches_temps"] = etape("planches_temps", lambda: yeux.planches_temps(reg, out, 1.0, a.ocr_pas)) or []
    r = etape("mouvement", lambda: (yeux.mouvement(video, info, plans), plans), cle=cle_plans)
    if r:
        D["plans"] = plans = r[1]
    D["textes"] = [] if a.sans_ocr else [dict(x) for x in (etape("ocr", lambda: yeux.ocr(reg)) or [])]
    h540 = 540 * info["hauteur"] / max(info["largeur"], 1)
    for s in D["textes"]:
        r = s.pop("y", h540 / 2) / h540
        s["position"] = "haut" if r < 0.33 else ("bas" if r > 0.66 else "milieu")

    # ---------- OREILLES ----------
    wav = out / "pistes" / "original.wav"
    wav.parent.mkdir(exist_ok=True)
    if not info["a_audio"]:
        journal("pas de piste audio", log)
    elif etape("extraction_audio", lambda: oreilles.extraire_audio(video, wav)):
        r = etape("niveaux", lambda: oreilles.niveaux(wav))
        if r:
            D["niveaux"], courbe = r
        else:
            courbe = []
        D["silences"] = etape("silences", lambda: oreilles.silences(wav)) or []
        sep = None if a.sans_separation else etape(
            "separation_demucs", lambda: oreilles.separer(wav, MODELES, out, a.appareil, a.toutes_pistes))
        voix = sep["voix"] if sep else wav
        sans = sep["sans_voix"] if sep else wav
        D["separation"] = f"demucs htdemucs ({sep.get('appareil', '?')})" if sep else "aucune (analyse sur le mélange)"
        mw = a.modele_whisper or (str(MODELES / "whisper-small") if (MODELES / "whisper-small" / "model.bin").exists() else "small")
        D["modele_whisper"] = mw
        D["transcription"] = etape("transcription", lambda: oreilles.transcrire(voix, mw, a.langue, a.appareil)) or {"mots": [], "phrases": []}
        r = etape("bruitages_ast", lambda: oreilles.classer_sons(sans, MODELES, appareil=a.appareil))
        centres, probas, labels = r if r else (np.zeros(0), np.zeros((0, 527)), [])
        D["evenements"] = oreilles.evenements(centres, probas, labels, a.seuil_son) if labels else []
        D["attaques"] = etape("attaques", lambda: oreilles.attaques(sans)) or []
        D["musique"] = etape("musique", lambda: oreilles.musique(sans, centres, probas)) or {}
        if D["musique"].get("_genres") is not None and labels:
            D["musique"]["genres_probables"] = [labels[j] for j in D["musique"].pop("_genres")]
        # top 3 par fenêtre (toutes classes) pour la timeline
        top = []
        for i, c in enumerate(centres):
            js = np.argsort(probas[i])[::-1][:3]
            top.append((float(c), [(labels[j], float(probas[i, j])) for j in js]))
        cs = [c["t"] for c in coupes]
        etape("spectrogrammes", lambda: [
            oreilles.spectrogramme(wav, out / "spectro_original.png", "Mélange original", cs, D["evenements"], duree),
            sep and oreilles.spectrogramme(voix, out / "spectro_voix.png", "Voix (demucs)", cs, [], duree),
            sep and oreilles.spectrogramme(sans, out / "spectro_sans_voix.png", "Musique + bruitages (demucs)", cs, D["evenements"], duree)])
        etape("timeline_png", lambda: dessiner_timeline(out / "timeline.png", D, courbe, duree))
    else:
        top, courbe = [], []
    D.setdefault("transcription", {"mots": [], "phrases": []})
    D.setdefault("evenements", []); D.setdefault("attaques", []); D.setdefault("musique", {})
    yeux.classer_textes(D["textes"], D["transcription"].get("mots", []))
    D["calage"] = etape("calage", lambda: calage.calage(D, video, out)) if info["a_audio"] else None
    D["etat"] = etat
    D["duree_calcul_s"] = round(sum(durees.values()))
    coherence(D)
    with open(out / "donnees.json", "w", encoding="utf-8") as f:
        json.dump(D, f, ensure_ascii=False, indent=1, default=str)
    ecrire_csv(out / "timeline.csv", D, top, courbe, duree)
    ecrire_rapport(out / "RAPPORT.md", D)
    tmp.cleanup()
    journal(f"TERMINÉ en {D['duree_calcul_s']} s -> {out / 'RAPPORT.md'}", log)


def coherence(D):
    cs = [c["t"] for c in D["coupes"]]
    evts = [e for e in D["evenements"] if not e["ambigu"] and e["force"] == "probable"]
    att = [x["t"] for x in D["attaques"]]
    beats = D["musique"].get("temps", [])
    duree = D["infos"]["duree"]
    c = {}
    if cs:
        c["coupes_avec_bruitage_0_25s"] = sum(proche(t, [e["debut"] + 0.25 for e in evts] + [e["pic"] for e in evts], 0.5) for t in cs)
        c["coupes_avec_attaque_0_1s"] = sum(proche(t, att, 0.1) for t in cs)
        c["coupes_sur_temps_0_08s"] = sum(proche(t, beats, 0.08) for t in cs) if beats else None
        c["nb_coupes"] = len(cs)
        c["plans_par_minute"] = round(len(D["plans"]) / duree * 60, 1)
        c["duree_plan_moyenne"] = round(duree / max(len(D["plans"]), 1), 2)
    if att:
        c["attaques_fortes"] = len(att)
        c["attaques_sur_coupe_0_1s"] = sum(proche(t, cs, 0.1) for t in att)
        c["attaques_hors_temps_musique"] = sum(not proche(t, beats, 0.07) for t in att) if beats else None
    par_type = {}
    for e in [x for x in D["evenements"] if x["force"] == "probable"]:
        k = e["fr"] + (" (ambigu)" if e["ambigu"] else "")
        par_type.setdefault(k, []).append(e)
    c["bruitages_par_type"] = {k: {"nombre": len(v), "score_max": max(x["score"] for x in v),
                                   "pres_coupe_0_5s": sum(proche(x["pic"], cs, 0.5) for x in v),
                                   "instants": [x["pic"] for x in v][:12]}
                               for k, v in sorted(par_type.items(), key=lambda kv: -len(kv[1]))}
    c["bruitages_par_minute"] = round(len(evts) / duree * 60, 1)
    c["bruitages_faibles"] = sum(1 for e in D["evenements"] if e["force"] == "faible")
    st = [s for s in D["textes"] if s.get("type") == "sous-titre"]
    c["sous_titres"] = len(st)
    c["textes_incrustes"] = len(D["textes"]) - len(st)
    c["mots_par_sous_titre"] = round(np.mean([len(s["texte"].split()) for s in st]), 1) if st else 0
    mots = D["transcription"].get("mots", [])
    c["mots_par_minute"] = round(len(mots) / duree * 60, 1) if mots else 0
    D["coherence"] = c


def dessiner_timeline(chemin, D, courbe, duree):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(min(max(12, duree / 2.5), 32), 8), dpi=90, sharex=True,
                           gridspec_kw={"height_ratios": [1, 2, 1.2, 2]})
    for p in D["plans"]:
        ax[0].axvspan(p["debut"], p["fin"], color=("#4a90d9" if p["n"] % 2 else "#9ac2ef"))
        ax[0].text((p["debut"] + p["fin"]) / 2, 0.5, str(p["n"]), ha="center", va="center", fontsize=7)
    ax[0].set_yticks([]); ax[0].set_ylabel("plans")
    if courbe:
        a = np.array(courbe)
        ax[1].plot(a[:, 0], a[:, 1], lw=0.6, color="gray", label="LUFS momentané")
        ax[1].plot(a[:, 0], a[:, 2], lw=1.2, color="black", label="LUFS court")
        ax[1].set_ylim(-60, 0); ax[1].legend(fontsize=7, loc="lower right")
    ax[1].set_ylabel("LUFS")
    for w in D["transcription"].get("mots", []):
        ax[2].axvspan(w["debut"], w["fin"], color="#e07b39", alpha=0.6)
    for s in D["textes"]:
        ax[2].axvspan(s["debut"], s["fin"], ymin=0.0, ymax=0.3, color="#2e8b57", alpha=0.5)
    ax[2].set_yticks([]); ax[2].set_ylabel("voix (orange)\ntexte (vert)", fontsize=7)
    for e in D["evenements"]:
        ax[3].plot([e["debut"], e["fin"]], [e["score"]] * 2, lw=3, color="#888" if (e["ambigu"] or e["force"] == "faible") else "#c0392b")
        ax[3].text(e["pic"], e["score"] + 0.01, e["fr"][:12], fontsize=6, rotation=60)
    for x in D["attaques"]:
        ax[3].axvline(x["t"], ymax=0.08, color="purple", lw=0.8)
    ax[3].set_ylabel("bruitages (score)"); ax[3].set_ylim(0, max([0.4] + [e["score"] + 0.1 for e in D["evenements"]]))
    for c in D["coupes"]:
        for k in range(4):
            ax[k].axvline(c["t"], color="cyan", lw=0.7, ls="--")
    ax[3].set_xticks(np.arange(0, duree + 0.01, 1.0 if duree <= 90 else 5.0))
    ax[3].tick_params(axis="x", labelsize=7); ax[3].set_xlim(0, duree)
    fig.tight_layout(); fig.savefig(chemin); plt.close(fig)


def ecrire_csv(chemin, D, top, courbe, duree, pas=0.5):
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["t_debut", "plan", "coupe", "mots", "texte_ecran", "bruitages", "top3_audioset", "lufs_court"])
        t = 0.0
        while t < duree:
            b = t + pas
            plan = next((p["n"] for p in D["plans"] if p["debut"] <= t < p["fin"]), "")
            coupe = " ".join(fs(c["t"]) for c in D["coupes"] if t <= c["t"] < b)
            mots = " ".join(m["mot"] for m in D["transcription"].get("mots", []) if t <= m["debut"] < b)
            tex = " | ".join(s["texte"] for s in D["textes"] if s["debut"] < b and s["fin"] > t)
            br = ", ".join(f"{e['fr']} {e['score']:.2f}" for e in D["evenements"] if e["debut"] < b and e["fin"] > t)
            t3 = next((", ".join(f"{l} {s:.2f}" for l, s in v) for c, v in top if t <= c < b), "")
            lu = [c[2] for c in courbe if t <= c[0] < b]
            w.writerow([fs(t, 1), plan, coupe, mots, tex, br, t3, fs(max(lu), 1) if lu else ""])
            t = round(b, 3)


def ecrire_rapport(chemin, D):
    i, c, mu, tr = D["infos"], D["coherence"], D["musique"], D["transcription"]
    n = D.get("niveaux", {})
    L = [f"# Analyse complète : {Path(D['video']).name}", "",
         f"Date : {D['date']} · calcul : {D['duree_calcul_s']} s · séparation : {D.get('separation', '-')} · whisper : {Path(str(D.get('modele_whisper', '-'))).name}", "",
         "Étiquettes : **VÉRIFIÉ** = mesuré sur le fichier ; **ESTIMÉ** = sortie d'un modèle ou d'une heuristique, à confirmer en regardant/écoutant.", "",
         "## 1. Fiche technique (VÉRIFIÉ)", "",
         "| Durée | Image | i/s | Codecs | LUFS intégré | LRA | Crête vraie | LUFS court max |", "|---|---|---|---|---|---|---|---|",
         f"| {fs(i['duree'])} s | {i['largeur']}x{i['hauteur']} | {fs(i['fps'], 2)} | {i['codec_video']} / {i['codec_audio']} | "
         f"{fs(n.get('lufs_integre'), 1)} | {fs(n.get('lra'), 1)} LU | {fs(n.get('crete_vraie_dbtp'), 1)} dBTP | {fs(n.get('lufs_court_max'), 1)} |", "",
         "## 2. Résumé chiffré", "",
         "| Mesure | Valeur | Étiquette |", "|---|---|---|",
         f"| Plans / coupes | {len(D['plans'])} plans, {len(D['coupes'])} coupes dont {sum(1 for x in D['coupes'] if x.get('type') == 'franche')} franches et {sum(1 for x in D['coupes'] if x.get('type') != 'franche')} progressives ou flashs ({c.get('plans_par_minute', '-')} plans/min, {fs(c.get('duree_plan_moyenne'))} s en moyenne) | franches VÉRIFIÉ (score scène ffmpeg) ; progressives ESTIMÉ (histogramme, à confirmer sur planche_temps) |",
         f"| Coupes avec un bruitage probable à ±0,5 s | {c.get('coupes_avec_bruitage_0_25s', '-')} / {c.get('nb_coupes', 0)} | ESTIMÉ |",
         f"| Coupes avec une attaque forte à ±0,1 s | {c.get('coupes_avec_attaque_0_1s', '-')} / {c.get('nb_coupes', 0)} | VÉRIFIÉ (signal) |",
         f"| Coupes sur un temps de la musique (±80 ms) | {c.get('coupes_sur_temps_0_08s', '-')} / {c.get('nb_coupes', 0)} | ESTIMÉ (temps détectés) |",
         f"| Attaques fortes (piste sans voix) | {c.get('attaques_fortes', 0)} dont {c.get('attaques_sur_coupe_0_1s', '-')} sur une coupe, {c.get('attaques_hors_temps_musique', '-')} hors temps musique | VÉRIFIÉ / ESTIMÉ |",
         f"| Bruitages probables (score ≥ 0,12) | {sum(1 for e in D['evenements'] if not e['ambigu'] and e['force'] == 'probable')} ({c.get('bruitages_par_minute', 0)}/min) + {sum(1 for e in D['evenements'] if e['ambigu'] and e['force'] == 'probable')} ambigus ; {c.get('bruitages_faibles', 0)} pics faibles (0,07-0,12) | ESTIMÉ (AST AudioSet) |",
         f"| Paroles | {len(tr.get('mots', []))} mots ({c.get('mots_par_minute', 0)}/min), langue {tr.get('langue', '-')} | ESTIMÉ (whisper) |",
         f"| Musique | {fs(mu.get('tempo_bpm'), 0)} BPM, présente sur {fs((mu.get('part_avec_musique') or 0) * 100, 0)} % des fenêtres ; genres probables : {', '.join(mu.get('genres_probables', [])[:3]) or '-'} | ESTIMÉ |",
         f"| Textes à l'écran | {c.get('sous_titres', 0)} sous-titres ({c.get('mots_par_sous_titre', 0)} mots en moyenne), {c.get('textes_incrustes', 0)} textes incrustés (panneaux, titres, chiffres) | ESTIMÉ (OCR) |",
         f"| Silences (< -45 dB, ≥ 0,3 s) | {len(D.get('silences', []))} : " + ", ".join(f"{fs(s['debut'], 1)}-{fs(s['fin'], 1)} s" for s in D.get('silences', [])[:8]) + " | VÉRIFIÉ |", "",
         "## 3. Bruitages probables par type (ESTIMÉ, AST AudioSet sur la piste sans voix)", "",
         "| Type | Nombre | Score max | Près d'une coupe (±0,5 s) | Instants (s) |", "|---|---|---|---|---|"]
    for k, v in c.get("bruitages_par_type", {}).items():
        L.append(f"| {k} | {v['nombre']} | {fs(v['score_max'])} | {v['pres_coupe_0_5s']} | {', '.join(fs(x, 1) for x in v['instants'])} |")
    if not c.get("bruitages_par_type"):
        L.append("| aucun au-dessus du seuil | | | | |")
    faibles = [e for e in D["evenements"] if e["force"] == "faible"]
    if faibles:
        L += ["", "Pics faibles (à vérifier à l'écoute) : " + ", ".join(f"{e['fr']} {fs(e['pic'], 1)} s" for e in faibles[:40])]
    L += ["", "« ambigu » = classe d'instrument (grosse caisse, cymbale, cloche, scratch...) : bruitage OU élément de la musique, à trancher à l'écoute.", ""]
    L += calage.lignes_rapport(D.get("calage"))
    L += [
          "## 4. Timeline unifiée par plan", "",
          "Valeur de plan et description : **à remplir par l'agent** en regardant les planches (`planche_plans_*.jpg`).", "",
          "| Plan | Temps (s) | Durée | Mouvement (ESTIMÉ) | Valeur (agent) | Texte à l'écran | Paroles | Bruitages | Musique |",
          "|---|---|---|---|---|---|---|---|---|"]
    secs = [s for s in mu.get("sections", []) if "debut" in s]
    for p in D["plans"]:
        a, b = p["debut"], p["fin"]
        mots = " ".join(m["mot"] for m in tr.get("mots", []) if a <= m["debut"] < b)
        tex = " / ".join(f"{s['texte']} ({s['position']})" for s in D["textes"] if s["debut"] < b and s["fin"] > a and s.get("type") != "sous-titre")
        nst = sum(1 for s in D["textes"] if s["debut"] < b and s["fin"] > a and s.get("type") == "sous-titre")
        if nst:
            tex = (tex + " / " if tex else "") + f"[{nst} sous-titres]"
        br = ", ".join(f"{e['fr']}{'?' if e['ambigu'] else ''}{'' if e['force'] == 'probable' else ' (faible)'} {fs(e['pic'], 1)}" for e in D["evenements"] if e["debut"] < b and e["fin"] > a)
        se = next((f"section {k + 1} ({s.get('energie', '')})" for k, s in enumerate(secs) if s["debut"] <= a < s["fin"]), "")
        L.append(f"| {p['n']} | {fs(a)}-{fs(b)} | {fs(p['duree'])} | {p.get('mouvement', '-')} | ? | {tex[:120]} | {mots[:160]} | {br[:160]} | {se} |")
    L += ["", "## 5. Musique (ESTIMÉ)", "", f"Tempo : {fs(mu.get('tempo_bpm'), 1)} BPM, {len(mu.get('temps', []))} temps détectés.", "",
          "| Section | Temps (s) | Niveau moyen | Énergie |", "|---|---|---|---|"]
    for k, s in enumerate(secs):
        L.append(f"| {k + 1} | {fs(s['debut'])}-{fs(s['fin'])} | {fs(s['niveau_db'], 1)} dB | {s.get('energie', '')} |")
    L += ["", "## 6. Paroles horodatées (ESTIMÉ, whisper)", ""]
    for ph in tr.get("phrases", []):
        L.append(f"- {fs(ph['debut'])}-{fs(ph['fin'])} s : {ph['texte']}")
    if not tr.get("phrases"):
        L.append("- aucune parole détectée")
    L += ["", "Mot à mot (début, fin, probabilité) : `donnees.json` -> transcription.mots.", "",
          "## 7. Textes à l'écran (ESTIMÉ, OCR)", ""]
    for s in [x for x in D["textes"] if x.get("type") != "sous-titre"][:60]:
        L.append(f"- {fs(s['debut'], 1)}-{fs(s['fin'], 1)} s ({s['position']}) : {s['texte']}")
    L.append("")
    L.append("Sous-titres (texte qui reprend la voix) : " + " | ".join(s["texte"] for s in D["textes"] if s.get("type") == "sous-titre")[:1500])
    if not D["textes"]:
        L.append("- aucun texte lu (ou OCR désactivé) : vérifier sur les planches")
    L += ["", "## 8. Fichiers à regarder", "",
          "- `planche_plans_*.jpg` : une image au milieu de chaque plan (à lire avec Read), `plans/plan_NNN.jpg` en grand",
          "- `planche_temps_*.jpg` : une image par seconde (effets, zooms, textes animés)",
          "- `timeline.png` : plans, LUFS, voix/texte, bruitages et attaques (violet), coupes en cyan",
          "- `spectro_original.png`, `spectro_voix.png`, `spectro_sans_voix.png` : spectrogrammes avec coupes et bruitages",
          "- `timeline.csv` : une ligne par 0,5 s (plan, mots, texte, bruitages, top 3 AudioSet, LUFS)",
          "- `donnees.json` : tout en brut ; `pistes/voix.flac`, `pistes/sans_voix.flac` : pistes séparées à écouter", "",
          "## 9. État des étapes", ""]
    for k, v in D["etat"].items():
        L.append(f"- {k} : {v}")
    L += ["", "## 10. Ce que l'outil ne peut pas savoir", "",
          "- Le nom exact d'un morceau, de son artiste ou de la banque de sons : aucune reconnaissance d'empreinte (Shazam à faire par un humain).",
          "- Si un bruitage vient d'une banque ou de la scène d'origine : l'outil dit « un whoosh à 12,3 s », pas d'où il vient.",
          "- Les classes AudioSet sont apprises sur des sons de 10 s du monde réel : sons de synthèse, très courts ou sous la musique = ratés ou mal nommés. Un score 0,10 n'est pas une certitude.",
          "- La séparation demucs fuit : des bruitages percussifs restent dans la musique et inversement ; musique et bruitages ne sont PAS séparés physiquement, seulement distingués par classe.",
          "- Fondus, morphings et coupes sur deux images très proches peuvent échapper à la détection ; un flash peut être compté comme coupe.",
          "- Mouvement : un zoom numérique de montage et un vrai zoom caméra se ressemblent ; la valeur de plan (gros plan, plan large...) et le sens de l'image se jugent sur les planches.",
          "- OCR : textes stylisés, très animés ou en surimpression mobile mal lus ; vérifier sur les planches.",
          "- L'intention, l'humour, le rythme ressenti : à juger en regardant la vidéo."]
    Path(chemin).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
