# -*- coding: utf-8 -*-
"""Les outils communs des suites de la NOTE PDF des modules à cas du site (garde-corps, soudures, charges sur
plancher : api_web/note_cas.py) — tests/test_note_garde_corps.py, test_note_soudures.py, test_note_plancher.py.

- ``controles`` : TOUT ce que les trois notes ont en commun — un PDF A3 (la garde, le récapitulatif à plusieurs cas, les pages
  de chaque cas, celles du cas fait seul par le générateur), l'identification, le routeur et ses refus, les mutations, le
  navigateur ; une suite n'écrit que ses états et sa parité avec l'écran ;
- ``pages`` : le texte de chaque page d'un PDF (pdftotext -layout) ; ``texte_du_cas`` : ce qu'une note d'un seul cas écrit après sa garde ;
- ``polices`` : les polices que le PDF porte (pdffonts) ;
- ``ecran`` : le texte que l'écran du site montre (le cadre Résultat, sans balises ni dessins) ;
- ``sonde`` : la note faite COMME DANS LE NAVIGATEUR, dans un sous-processus calqué sur la sonde du paquet de la note
  (site/web/construire.py, ``_SONDE_NOTE``) : fontTools, les accélérateurs C de reportlab, streamlit et matplotlib
  refusés, le Pillow factice du site (site/note_pdf), les seules polices du paquet de la note (``NOTE_POLICES``) ;
  numpy est permis (le moteur de ces modules le charge déjà : ``avec_numpy`` du manifeste) et son chargement est dit.
  Elle rend les fichiers du dépôt que la NOTE charge en plus de ce que l'écran a chargé, les polices lues, et les PDF ;
- le relevé des fichiers du paquet (``releve_paquet``, ``paquet_integre``).
"""
import base64
import contextlib
import copy
import html
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUB = os.path.join(RACINE, "site", "note_pdf")
REFUS = ("fontTools", "_rl_accel", "rl_accel", "streamlit", "matplotlib")


def pages(octets: bytes, brut: bool = False):
    """Le texte de chaque page, dans l'ordre : mis en page (pdftotext -layout : la comparaison page à page), ou ``brut``
    (-raw : l'ordre du dessin, où une ligne coupée en deux reste d'un tenant, pour y lire une phrase)."""
    p = subprocess.run(["pdftotext", "-raw" if brut else "-layout", "-", "-"], input=octets, capture_output=True, check=True)
    return p.stdout.decode("utf-8").split("\f")[:-1]


def texte_du_cas(octets: bytes) -> str:
    """Ce qu'une note d'un seul cas écrit après sa garde, d'un seul tenant, dans l'ordre du dessin (pymupdf ; les espaces fines et insécables
    lues comme des espaces) : les suites des MOTEURS y cherchent les phrases et les nombres de leur cas."""
    import pymupdf
    with pymupdf.open(stream=octets, filetype="pdf") as d:
        return norm(" ".join(p.get_text() for p in list(d)[1:])).strip()


def polices(octets: bytes):
    """Les polices que le PDF porte (noms de base, sans le préfixe du sous-ensemble « ABCDEF+ »)."""
    fd, ch = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        with open(ch, "wb") as f:
            f.write(octets)
        p = subprocess.run(["pdffonts", ch], capture_output=True, text=True, check=True)
    finally:
        os.remove(ch)
    noms = set()
    for ligne in p.stdout.splitlines()[2:]:
        if ligne.strip():
            noms.add(ligne.split()[0].split("+")[-1])
    return sorted(noms)


def ecran(fragment: str) -> str:
    """Le texte d'un fragment de l'écran : sans dessins ni balises, entités relues, espaces regroupées."""
    h = re.sub(r"<svg.*?</svg>", " ", fragment, flags=re.S)
    h = re.sub(r"<(sub|sup)>(.*?)</\1>", r"\2", h)
    h = re.sub(r"<[^>]+>", " | ", h)
    return re.sub(r"\s+", " ", re.sub(r"(\s*\|\s*)+", " | ", html.unescape(h))).replace(" ", " ")


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


SONDE = r"""
import builtins, json, os, sys
RACINE, STUB, REFUS = {racine!r}, {stub!r}, {refus!r}
sys.path.insert(0, STUB); sys.path.insert(1, RACINE); os.chdir(RACINE)
class Refus:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in REFUS or name == "reportlab.lib._rl_accel":
            raise ImportError("refusé dans le navigateur : " + name)
sys.meta_path.insert(0, Refus())
lus = set(); _open = builtins.open
def espion(f, *a, **k):
    try: lus.add(os.path.abspath(f))
    except Exception: pass
    return _open(f, *a, **k)
builtins.open = espion
def depot():
    mods = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
    return {{os.path.relpath(f, RACINE) for f in mods | lus if f.startswith(RACINE + os.sep) and not f.endswith(".pyc")}}
import importlib
M = importlib.import_module("api_web." + {module!r})
with _open({etats!r}, encoding="utf-8") as f:
    etats = json.load(f)
for e in etats:
    e = M.normaliser(e)
    for i in range(len(e[{liste!r}])):
        e["actif"] = i
        M.resultat(e)
ecran = depot()
numpy_ecran = "numpy" in sys.modules
sorties = [M.telecharger(M.normaliser(e), "note_pdf", {infos!r})["base64"] for e in etats]
note = depot()
import PIL
print(json.dumps({{"note": sorted(f for f in note - ecran if not f.endswith(".ttf")), "numpy_ecran": numpy_ecran,
                   "numpy": "numpy" in sys.modules, "polices": sorted(os.path.basename(f) for f in lus if f.endswith(".ttf")),
                   "pil": PIL.__file__, "fonttools": "fontTools" in sys.modules,
                   "rl_accel": any(m.split(".")[-1] == "_rl_accel" for m in sys.modules), "sorties": sorties}}))
"""


def sonde(module: str, etats, infos, liste: str = "cas") -> dict:
    """La note de chaque état faite comme dans le navigateur (voir l'en-tête) ; {"erreur"} si elle échoue. ``liste`` : la
    clé des éléments de la note dans l'état du module (« cas » ; « elements » pour les barres en acier)."""
    sys.path.insert(0, os.path.join(RACINE, "site", "web"))
    try:
        import constantes_site as K   # (les polices du paquet de la note, sans charger le générateur)
    finally:
        sys.path.pop(0)
    dossier = tempfile.mkdtemp()
    try:
        for f in K.NOTE_POLICES:
            shutil.copy(os.path.join(RACINE, "ndc_pdf", "fonts", f), dossier)
        ch = os.path.join(dossier, "etats.json")
        with open(ch, "w", encoding="utf-8") as f:
            json.dump(etats, f, ensure_ascii=False)
        code = SONDE.format(racine=RACINE, stub=STUB, refus=REFUS, module=module, etats=ch, infos=infos, liste=liste)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=RACINE,
                           env={**os.environ, "NDC_FONT_DIR": dossier})
    finally:
        shutil.rmtree(dossier, ignore_errors=True)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"erreur": p.stderr[-1500:]}
    out["sorties"] = [base64.b64decode(s) for s in out["sorties"]]
    out["polices_paquet"] = list(K.NOTE_POLICES)
    return out


# ------------------------------------------------------------------ les contrôles communs aux trois modules
# ------------------------------------------------------------------ la bande 95–100 % d'une note SANS les taux
# (lot DH, étape 5, S3 point 11 — reliquat 63, décision du bureau du 23/12/2026) la bande 95 à 100 % (« Conforme, attention »,
# le vert foncé) EST un taux : sans les taux, l'état se dit et se colore comme à 55 %. Un cas par module qui a une note sans les
# taux (choix de profilé, cornières, soudures, assemblages), un état CONSTRUIT dans la bande — le corpus n'en avait aucun.
_BANDE = re.compile(r"(?i)\battention\b|à la limite")
MOTS_ETAT = ("CONFORME", "VÉRIFIÉ", "VÉRIFIÉE")


def etat_ecrit(octets: bytes) -> dict:
    """Ce que la note dit de son état : {"bande": [les mots de la bande lus], "pastilles": {(le mot, la couleur du fond)}} —
    la pastille : le mot seul sur sa ligne et le plus petit fond plein qui le porte."""
    import pymupdf
    bande, pastilles = [], set()
    with pymupdf.open(stream=octets, filetype="pdf") as d:
        for pg in d:
            fonds = [(g["rect"], g["fill"]) for g in pg.get_drawings() if g.get("fill")]
            for b in pg.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    t = norm("".join(s["text"] for s in ln["spans"])).strip()
                    bande += _BANDE.findall(t)
                    if t.split(",")[0] not in MOTS_ETAT:
                        continue
                    x0, y0, x1, y1 = ln["bbox"]
                    porte = [(r.width * r.height, f) for r, f in fonds if r.x0 <= x0 + 1 and x1 - 1 <= r.x1
                             and r.y0 <= (y0 + y1) / 2 <= r.y1 and r.height < 40]
                    f = min(porte)[1] if porte else None
                    pastilles.add((t, None if f is None else "#" + "".join(f"{round(c * 255):02x}" for c in f)))
    return {"bande": bande, "pastilles": pastilles}


def ecarts_bande(dans_la_bande: bytes, a_55: bytes) -> list:
    """Ce qu'une note sans les taux dit de la bande 95–100 % : ses mots, une pastille d'un autre mot ou d'une autre couleur
    que celle du même élément vers 55 % ; vide quand elle ne dit que « conforme »."""
    a, b = etat_ecrit(dans_la_bande), etat_ecrit(a_55)
    out = [("mot de la bande", x) for x in a["bande"]]
    if not a["pastilles"] or a["pastilles"] != b["pastilles"]:
        out.append(("pastille", sorted(a["pastilles"], key=str), sorted(b["pastilles"], key=str)))
    return out


def norm(t: str) -> str:
    """Un texte comparable : espaces insécables et fines en espaces, blancs regroupés."""
    return re.sub(r"\s+", " ", t.replace(" ", " ").replace(" ", " ").replace(" ", " "))


def present(nombre: str, texte: str) -> bool:
    """``nombre`` (« 64 % », « 0,495 kN·m ») figure dans ``texte`` comme un nombre entier : pas « 8 % » dans « 1,8 % »."""
    return re.search(r"(?<![\d,.])" + re.escape(norm(nombre)), norm(texte)) is not None


def lignes_resultat(resultat: str):
    """Les lignes du cadre Résultat : [(nom, pièce, niveau, taux affiché)]. Deux écritures, selon l'établi du module :
    ``commun.ligne_res`` (le taux sous le nom, avec la jauge) et, sur l'établi compact, ``commun.ligne_verif`` (le taux au
    bout de la première ligne ; ce que la vérification compare et sa jauge dessous)."""
    out = []
    if 'class="el gcl' in resultat:
        # (25/12/2026) le tableau du garde-corps refait — une grille : le nom, la pièce, le taux (« — » d'une pièce refusée)
        for m in re.finditer(r'<div class="el gcl[^"]*"[^>]*><b class="n">([^<]*)</b><span class="s">([^<]*)</span><span class="pct (\w+)"[^>]*>([^<]*)</span>', resultat):
            out.append((html.unescape(m.group(1)), html.unescape(m.group(2)), m.group(3), norm(html.unescape(m.group(4)))))
        return out
    if 'class="el vc' in resultat:
        # ligne par ligne : la première ligne ENTIÈRE, puis ce qu'elle porte au bout — un taux (« pct ») ou, quand la
        # vérification n'en a pas, son état en mots (« et-mot » : « non vérifié », « information »). Chercher le taux d'un
        # trait, sans borner la ligne, donnait à une ligne sans taux celui de la SUIVANTE (trouvé le 12/11/2026 par la
        # parité de la note du plancher : « Plateaux · information » lu « 32 % », le taux des filières)
        for m in re.finditer(r'<div class="el vc[^"]*"[^>]*><div class="l1"><b>([^<]+)</b>(.*?)</div><div class="l2">', resultat, re.S):
            l1 = m.group(2)
            d = re.search(r'<span class="(?:pct|et-mot) (\w+)"[^>]*>([^<]+)</span>$', l1)
            out.append((html.unescape(m.group(1)), ecran(l1[:d.start()] if d else l1).strip(" |"), d.group(1) if d else "",
                        norm(html.unescape(d.group(2))) if d else ""))
        return out
    for m in re.finditer(r'<div class="el[^"]*"[^>]*><div class="l1"><b>([^<]+)</b>(.*?)</div><div class="l2">.*?'
                         r'<span class="pct (\w+)"[^>]*>([^<]+)</span></div></div>', resultat, re.S):
        out.append((html.unescape(m.group(1)), ecran(m.group(2)).strip(" |"), m.group(3), norm(html.unescape(m.group(4)))))
    return out


def verdict(resultat: str):
    """Le VERDICT du résultat : (niveau, taux) — « — » sans taux (calcul impossible, vérification impossible), None sans verdict.
    (25/12/2026 — les lecteurs SUIVENT : le verdict est un MOT, ``commun.verdict_mot`` ; la grande pastille « η 78 % » n'existe plus.
    Son taux, plus jamais écrit en grand, reste dans l'infobulle du mot : c'est lui que la parité compare à celui de la note.)"""
    m = re.search(r'<span class="vd (\w+)"(?: title="([^"]*)")?>', resultat)
    return (m.group(1), norm(html.unescape(m.group(2))) if m.group(2) else "—") if m else None


def lignes_gouvernantes(resultat: str):
    """Les rangs (dans ``lignes_resultat``) des lignes du tableau du garde-corps qui portent le filet de ce qui gouverne."""
    return [i for i, m in enumerate(re.finditer(r'<div class="el gcl([^"]*)"', resultat)) if " gov" in m.group(1)]


def resultats_fenetres(volets: str):
    """Le résultat de chaque ligne de formule des fenêtres de calcul (« = 0,495 kN·m », la pastille « 63,2 % »)."""
    out = []
    for m in re.finditer(r'<div class="fx">(.*?)</div>', volets, re.S):
        r = re.findall(r'<span class="(?:r|chip \w+)"[^>]*>(.*?)</span>', m.group(1))
        if r:
            out.append((ecran(m.group(1)), norm(ecran(r[-1]).strip(" |"))))
    return out


def note_du_site(mod, etat: dict, infos=None, quoi: str = "note_pdf"):
    """La note demandée au ROUTEUR du site, comme la page : (sa réponse, les octets — None s'il refuse)."""
    from api_web import routeur as R
    r = json.loads(R.traiter(json.dumps({"module": mod.MODULE, "action": "telecharger", "etat": copy.deepcopy(etat), "quoi": quoi, "infos": infos or {}})))
    return r, base64.b64decode(r["fichier"]["base64"]) if r.get("ok") else None


def par_cas(mod, etat: dict, octets: bytes, infos):
    """Les pages de chaque cas dans la note entière : la garde d'abord (et, à plusieurs cas, le récapitulatif), puis, cas par cas, les pages
    de la note du cas faite SEULE par le générateur (sans sa garde) — [(début, n)] ; et les écarts de texte entre les deux."""
    from acier.note_a3 import recapitulatif as RC
    from api_web import note_cas as NC
    NT = importlib.import_module(mod.NOTE.module)
    tx = pages(octets)
    ecarts, p, debuts = [], 1 + RC.pages(len(etat["cas"])), []
    for i, c in enumerate(etat["cas"]):
        seul = pages(NT.generer_note(etat, c, NC.infos_du_document(mod.NOTE, etat, infos)))[1:]
        debuts.append((p, len(seul)))
        for j, t in enumerate(seul):
            if p + j >= len(tx) or tx[p + j] != t:
                ecarts.append(f"cas {i + 1} « {c.get('nom')} », page {j + 1} : le texte n'est pas celui du cas seul")
        p += len(seul)
    if p != len(tx):
        ecarts.append(f"{len(tx)} pages pour {p} attendues (la garde, le récapitulatif à plusieurs cas, les pages de chaque cas)")
    return debuts, ecarts


def ecarts_infos(octets: bytes, etat: dict, debuts, projet: str, partie: str, date: str, indice: str) -> list:
    """Les écarts d'identification : la garde porte le projet, la partie, la date et l'indice ; chaque page de calcul, la date et l'indice ;
    la première de chaque cas, « projet · partie » et le nom du cas."""
    tx, colle = [norm(t) for t in pages(octets)], lambda t: norm(t).replace(" ", "")
    out = [f"garde : {lab} {val} absent" for lab, val in (("PROJET", projet), ("PARTIE", partie), ("DATE", date), ("INDICE", indice))
           if colle(lab + val) not in colle(tx[0])]
    for c, (d0, n) in zip(etat["cas"], debuts):
        out += [f"{c['nom']}, page {j - d0 + 1} : « {date} · indice {indice} » absent" for j in range(d0, d0 + n) if f"{date} · indice {indice}" not in tx[j]]
        out += [f"{c['nom']} : « {x} » absent" for x in (f"{projet} · {partie}", f"{c['nom']} ·" if f"— {norm(c['nom'])} ·" in tx[d0] else f"{c['nom']} — ") if norm(x) not in tx[d0]]
    return out


def controles(chk, mod, etats: dict, multi: str, infos: dict, titre_du_cas, pages_max: int = 2):
    """Les contrôles communs (voir l'en-tête) ; rend ({nom: les octets de la note}, {nom: [(début, n) de chaque cas]}). ``multi`` : l'état
    d'au moins trois cas, celui des refus et des mutations ; ``titre_du_cas(etat, cas)`` : sa phrase au sommaire de la garde."""
    from acier.note_a3 import document as DOC
    from api_web import note_cas as NC
    NT = importlib.import_module(mod.NOTE.module)
    notes, debuts = {}, {}
    # 1. un PDF A3 : la garde, puis les pages de chaque cas, chacune celle du cas fait seul
    for nom, e in etats.items():
        r, octets = note_du_site(mod, e, infos)
        if octets is None:
            chk(f"{nom} : la note sort", False, r.get("erreur"))
            continue
        notes[nom] = octets
        debuts[nom], ecarts = par_cas(mod, e, octets, infos)
        garde = norm(pages(octets, brut=True)[0])
        manque = [x for c, (d, _n) in zip(e["cas"], debuts[nom]) for x in titre_du_cas(e, c).split(" · ") + [f"page {d + 1}"] if norm(x) not in garde]
        chk(f"{nom} : un PDF de {len(pages(octets))} pages (la garde, puis {' + '.join(str(n) for _d, n in debuts[nom])}), nommé d'après la note ; le sommaire "
            "nomme chaque cas par sa phrase et sa page ; chaque page est celle du cas fait seul par le générateur",
            octets[:5] == b"%PDF-" and r["fichier"]["nom"] == f"Note de calcul - {infos['nom']}.pdf" and r["fichier"]["type"] == "application/pdf"
            and all(1 <= n <= pages_max for _d, n in debuts[nom]) and not manque and not ecarts, (r["fichier"]["nom"], debuts[nom], manque[:3], ecarts[:3]))
    e, n_cas = etats[multi], len(etats[multi]["cas"])
    # 2. l'identification : celle de la note du site, jamais celle que porte l'état (un fichier ancien)
    ident = (infos["chantier"], infos["nom"], infos["date"], infos["indice"])
    ecarts = [(nom, x) for nom in notes for x in ecarts_infos(notes[nom], etats[nom], debuts[nom], *ident)]
    chk("le chantier, le nom, la date et l'indice de la note du site : sur la garde et sur les pages de chaque cas", not ecarts, ecarts[:4])
    _r, sans = note_du_site(mod, e, {"nom": infos["nom"], "indice": "C", "date": "03/03/2026"})
    ecarts = ecarts_infos(sans, e, debuts[multi], infos["nom"], mod.NOTE.titre, "03/03/2026", "C")
    chk(f"sans chantier : projet = le nom de la note, partie = « {mod.NOTE.titre} »", not ecarts, ecarts[:4])
    vieux = copy.deepcopy(etats[next(iter(etats))])
    for porteur in [vieux] + vieux["cas"]:
        porteur["identification"] = {"projet": "Projet du fichier", "partie": "Partie cachée", "indice": "Z"}
    r, octets = note_du_site(mod, vieux)
    t = norm(" ".join(pages(octets or sans)))
    chk("sans infos, le cas nomme la note, à l'indice A ; l'identification que porte l'état (un fichier ancien) ne s'imprime pas",
        r.get("ok") and r["fichier"]["nom"] == f"Note de calcul - {vieux['cas'][0]['nom']}.pdf" and "indice A" in t
        and not any(x in t for x in ("Projet du fichier", "Partie cachée", "indice Z")), r.get("erreur") or r["fichier"]["nom"])
    # 3. le routeur et ses refus
    longs = copy.deepcopy(e)
    longs["cas"][0]["nom"] = "Zone de stockage du bâtiment B, niveau +2, côté escalier"
    r, octets = note_du_site(mod, longs, {"nom": "Note <b> : P1/P2", "chantier": "C"})
    chk("le routeur rend la note en base 64 sous un nom de fichier sûr",
        r.get("ok") and not re.search(r'[<>:/\\|?*"]', r["fichier"]["nom"]) and octets[:5] == b"%PDF-", r.get("erreur") or r["fichier"]["nom"])
    recap = norm(pages(octets)[1])
    chk("le récapitulatif écrit le nom entier de chaque cas, même long", "…" not in recap and all(norm(c["nom"]) in recap for c in longs["cas"]), recap[:300])
    r, _o = note_du_site(mod, e, quoi="autre")
    chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)
    vrai = DOC.ranger

    def deborde(page, ouvrir, style=None):
        d, n = vrai(page, ouvrir, style)
        n.warnings.append("cadre 2, page 1 : 4 pt")
        return d, n
    with mutant(DOC, "ranger", deborde):
        refus = [note_du_site(mod, x, infos)[0] for x in (vieux, e)]
    chk(f"une note qui déborde de sa mise en page est refusée, jamais tronquée (un cas, puis {n_cas}) : le message nomme chaque cas",
        all(not r["ok"] and "ne tient pas" in r["erreur"] and "4 pt" in r["erreur"] for r in refus) and all(c["nom"] in refus[1]["erreur"] for c in e["cas"]),
        [r.get("erreur") for r in refus])
    # 4. les mutations
    vrai_doc = NT._document
    with mutant(NT, "_document", lambda etat, liste, infos_: vrai_doc(etat, liste[:-1], infos_)):
        mut = NC.pdf(mod.NOTE, copy.deepcopy(e), infos)
    chk("mutation « un cas oublié » : le contrôle des pages rougit", par_cas(mod, e, mut, infos)[1] != [])
    with mutant(NC, "infos_du_document", lambda gen, etat, infos_: {"indice": (infos_ or {}).get("indice")}):
        mut = NC.pdf(mod.NOTE, copy.deepcopy(e), infos)
    chk("mutation « infos mal transmises » : le contrôle de l'identification rougit", ecarts_infos(mut, e, debuts[multi], *ident) != [])
    # 5. comme dans le navigateur, et le paquet de la note
    s = sonde(mod.MODULE, list(etats.values()), infos)
    chk("navigateur : sans fontTools ni accélérateurs C, avec le Pillow factice et les polices du paquet, la note se fait",
        "erreur" not in s and s["fonttools"] is False and s["rl_accel"] is False and s["pil"].startswith(STUB), s.get("erreur") or s)
    if "erreur" not in s:
        chk("navigateur : le texte de chaque page est celui de la note faite en CPython", [pages(o) for o in s["sorties"]] == [pages(o) for o in notes.values()])
        pol = sorted({p for o in s["sorties"] for p in polices(o)})
        chk(f"navigateur : les polices de la note sont celles du paquet (et Helvetica, police standard non embarquée) : {pol}",
            set(pol) <= {f[:-4] for f in s["polices_paquet"]} | {"Helvetica"} and set(s["polices"]) <= set(s["polices_paquet"]), (pol, s["polices"]))
        chk("navigateur : numpy est déjà chargé par l'écran du module (avec_numpy) — la note ne l'ajoute pas", s["numpy_ecran"] is True or s["numpy"] is False)
        rel = releve_paquet(mod, s)
        chk(f"navigateur : les {len(rel['hors'])} fichiers que la note charge en plus sont ceux que le module déclare (``NOTE.fichiers``)",
            set(rel["hors"]) <= set(rel["declares"]) and not rel["non_charges"], rel)
    manque = paquet_integre(mod)
    chk("paquet de la note (note.zip) : il porte les fichiers que la note déclare", manque == [], manque)
    return notes, debuts


def fichiers_du_paquet_moteur() -> set:
    """Les fichiers que porte le paquet du MOTEUR : les noms de site/web/moteur/moteur.zip — la liste même que le
    manifeste répète (tests/test_site_web.py garde l'égalité : « le manifeste liste les fichiers du paquet »). Lue dans le
    paquet et non dans le manifeste (28/11/2026) : le manifeste porte aussi la VERSION du site, que change chaque
    feuille, script ou page ; une suite de note qui le lisait était rejouée à chaque changement d'écran."""
    with zipfile.ZipFile(os.path.join(RACINE, "site", "web", "moteur", "moteur.zip")) as z:
        return set(z.namelist())


def releve_paquet(mod, sortie: dict) -> dict:
    """Ce que la sonde dit des fichiers : {"hors": les fichiers que la note charge en plus de l'écran, hors du paquet
    du moteur (moteur.zip) et du paquet de la note de la poutre (ndc_pdf, Pillow factice) ; "declares" :
    ``mod.NOTE.fichiers`` ; "non_charges" : les déclarés que la note n'a pas chargés}."""
    moteur = fichiers_du_paquet_moteur()
    deja = {f for f in sortie["note"] if f.startswith(("ndc_pdf/", "site/note_pdf/"))}
    hors = sorted(set(sortie["note"]) - moteur - deja)
    return {"hors": hors, "declares": list(mod.NOTE.fichiers),
            "non_charges": [f for f in mod.NOTE.fichiers if f not in sortie["note"]]}


def paquet_integre(mod):
    """Après l'intégration (le module dans ``construire.NOTE_PDF``) : les fichiers déclarés absents du paquet de la note
    (note.zip) ; None tant que le module n'y est pas."""
    import io
    sys.path.insert(0, os.path.join(RACINE, "site", "web"))
    try:
        import construire as K
    finally:
        sys.path.pop(0)
    if mod.MODULE not in K.NOTE_PDF:
        return None
    octets, _ = K.paquet_note()
    noms = set(zipfile.ZipFile(io.BytesIO(octets)).namelist())
    return [f for f in mod.NOTE.fichiers if f not in noms]
