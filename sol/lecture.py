# -*- coding: utf-8 -*-
"""La lecture d'un essai AVANT l'analyseur de l'écran : quelle colonne est quoi, et dans quelle unité elle est écrite.

Ce fichier n'est PAS une copie de l'écran Streamlit (sol/base.py, sol/theorie.py, sol/imports.py et sol/rigidite.py le
sont, et ne se modifient pas) : il porte ce que le SITE ajoute, après le second audit du 23/12/2026
(docs/sol/RIGIDITE_SOL_MOTEUR.md § 13).

L'analyseur (sol/imports.py) prend toujours la profondeur en m, qc en MPa, fs en kPa (en MPa dans un GEF) et Rf en %.
L'unité écrite entre parenthèses y est effacée, celle de #COLUMNINFO lue puis oubliée : un essai en kg/cm² rendait un k dix
fois trop grand, sans un mot. Et une colonne y est reconnue au DÉBUT de son titre, dans l'ordre d'une table : le rapport de
frottement (« Friction ratio (%) », « Wrijvingsgetal (%) ») passait pour le frottement fs, l'effort total (« Qt (kN) »)
écrit avant qc pour qc.

Ici, l'essai est RÉÉCRIT aux colonnes et aux unités de l'analyseur, qui le lit ensuite comme avant :

  1. ``unite`` : l'unité d'un titre (« qc (kg/cm²) », « qc [bar] », « qc_MPa ») ou d'une case de la ligne d'unités d'un
     laboratoire — sa nature (pression, effort, longueur, rapport) et son facteur.
  2. ``colonnes`` : la colonne de chaque grandeur. Le titre le plus LONG d'abord (la table reste celle de l'analyseur), puis
     l'unité, qui tranche : une colonne en % n'est jamais fs, une colonne en kN n'est jamais qc.
  3. ``preparer`` (tableau collé, CSV, TXT, tableau d'un laboratoire) et ``preparer_gef`` : le texte réécrit, et ce qu'il
     faut en DIRE — les unités converties, celles qui sont supposées faute d'être écrites, fs tiré de Rf. Une unité
     inconnue est REFUSÉE avec son nom : la supposer rendait un k plausible et faux.
  4. ``plausible`` : les bornes physiques d'un essai au cône, pour l'unité que rien n'écrit.

Bibliothèque standard seule.
"""
import csv
import io
import re

from . import imports as SI
from . import qc_seul as Q

# ------------------------------------------------------------------ 1. les unités
PRESSIONS = {"mpa": ("MPa", 1.0), "mn/m2": ("MN/m²", 1.0), "n/mm2": ("N/mm²", 1.0), "kpa": ("kPa", 1.0e-3), "kn/m2": ("kN/m²", 1.0e-3),
             "bar": ("bar", 0.1), "dan/cm2": ("daN/cm²", 0.1), "kg/cm2": ("kg/cm²", 0.0980665), "t/m2": ("t/m²", 0.00980665)}      # en MPa
LONGUEURS = {"m": ("m", 1.0), "cm": ("cm", 0.01), "mm": ("mm", 0.001)}                                                     # en m
EFFORTS = ("kn", "mn", "n", "dan", "kg", "t")
RAPPORTS = ("%", "pct")
# des unités que ce module ne convertit pas : refusées, jamais supposées
AUTRES = ("pa", "hpa", "gpa", "mbar", "psi", "ksi", "psf", "ksf", "tsf", "atm", "ft", "feet", "inch", "deg", "°", "‰", "-")
FORME = re.compile(r"[a-zµ°%]{1,5}[23]?(/[a-zµ]{1,4}[23]?)+|[a-z]{1,2}[23]")           # « lb/ft2 », « cm2 » : écrit comme une unité
NATURES = {"z": "longueur", "qc": "pression", "fs": "pression", "rf": "rapport"}
BASES = {"z": "m", "qc": "MPa", "fs": "kPa", "rf": "%"}                                # ce que l'analyseur lit
FACTEURS = {"z": 1.0, "qc": 1.0, "fs": 1.0e-3, "rf": 1.0}                              # … dans les unités de PRESSIONS et de LONGUEURS
ATTENDUES = {"z": "m, cm ou mm", "qc": "MPa, MN/m², N/mm², kPa, bar, kg/cm² ou t/m²", "fs": "kPa, MPa, bar, kg/cm² ou t/m²", "rf": "%"}
QC_MAX = 60.0          # MPa : un cône ne mesure pas la moitié d'un essai au-dessus (le refus vient avant)
_PARENTHESES = re.compile(r"[\[\(]([^\[\]\(\)]*)[\]\)]")


def _norme(texte) -> str:
    """Une unité ramenée à UNE écriture : « Kg / cm² », « kgf/cm^2 », « kg/cm\ufffd » (un fichier de Windows relu en UTF-8 y
    perd son exposant) → « kg/cm2 »."""
    t = str(texte).strip().lower()
    for a, b in (("²", "2"), ("³", "3"), ("\ufffd", "2"), ("^", ""), (" ", ""), ("\xa0", ""), ("\u202f", "")):
        t = t.replace(a, b)
    t = re.sub(r"^bars$", "bar", t.strip("()[].,:;"))
    return re.sub(r"^(kgf|kp)(?=/|$)", "kg", re.sub(r"^tf(?=/|$)", "t", t))


def _connue(u: str):
    """(nature, libellé, facteur) d'une unité que ce module connaît, ou None."""
    if u in PRESSIONS:
        return ("pression",) + PRESSIONS[u]
    if u in LONGUEURS:
        return ("longueur",) + LONGUEURS[u]
    if u in EFFORTS:
        return ("effort", u, None)
    return ("rapport", "%", 1.0) if u in RAPPORTS else None


def unite(texte, g=None, seule: bool = False):
    """L'unité écrite dans un titre — entre parenthèses ou crochets, sinon son dernier mot (« qc_MPa ») — ou dans une case de
    la ligne d'unités (``seule`` : la case entière en est une). ``g`` : la grandeur de la colonne ; une profondeur se lit à
    son premier mot (« m sous TN »). ("inconnue", ce qui est écrit, None) pour une unité que ce module ne connaît pas ; None
    si aucune n'est écrite (« qc (moyen) »)."""
    brut = str(texte).strip()
    ecrits = _PARENTHESES.findall(brut)[::-1] + ([_PARENTHESES.sub("", brut) or brut] if seule else [])
    mots = [x for x in re.split(r"[\s_,;:=]+", _PARENTHESES.sub(" ", brut)) if x]
    fin = _norme(mots[-1]) if len(mots) > 1 else ""
    if g == "z":
        for c in ecrits + [fin]:
            tete = re.match(r"\s*([a-z]+)", c.lower())
            if tete and tete.group(1) in LONGUEURS:
                return _connue(tete.group(1))
    connue = next((u for u in (_connue(_norme(c)) for c in ecrits) if u), None)
    if connue is None and (fin == "%" or len(fin) > 1):        # (une lettre seule en fin de titre n'est pas une unité : « fs n »)
        connue = _connue(fin)
    if connue:
        return connue
    for c in ecrits:
        n = _norme(c)
        if n and (seule or n in AUTRES or FORME.fullmatch(n)) and _grandeur(c) is None:      # (« Rf (fs/qc) » : une formule, pas une unité)
            return ("inconnue", c.strip()[:20], None)
    return ("inconnue", mots[-1][:20], None) if len(fin) > 2 and fin in AUTRES else None


def _nature(u):
    return u[0] if u else None


# ------------------------------------------------------------------ 2. les colonnes
# les titres de l'analyseur (sa table, SI._ENTETES), le plus LONG d'abord : « friction ratio » avant « friction »,
# « wrijvingsgetal » avant « wrijving » ; les mots séparés comme on voudra (« friction_ratio », « frictionRatio »)
_TITRES = [(re.compile(r"[\s_\-]*".join(map(re.escape, cle.split()))), g, i) for cle, g, i in
           sorted(((cle, g, i) for g, cles in SI._ENTETES.items() for i, cle in enumerate(cles)), key=lambda x: -len(x[0]))]


def _grandeur(titre):
    """(grandeur, rang, ce qui suit le mot reconnu) d'un titre de colonne, ou None. Le rang est la confiance : un mot entier
    (« qc (MPa) ») avant un début de mot (« Zone » n'est pas « z »), puis l'ordre de la table (« qc » avant « qt »)."""
    t = re.sub(r"[\[\(].*?[\]\)]", "", str(titre).strip().lower()).strip()          # (le nettoyage de l'analyseur)
    for motif, g, i in _TITRES:
        m = motif.match(t)
        if m:
            suite = t[m.end():]
            entier = not suite[:1].isalpha() or _connue(_norme(suite)) is not None
            return g, (not entier, i), suite
    return None


def colonnes(titres, unites=None, cote=None):
    """({grandeur : (colonne, unité)}, [titres d'une colonne de qc écartée]) d'une ligne de titres. ``unites`` : {colonne :
    unité} de la ligne d'unités, pour les titres qui n'en portent pas ; ``cote`` : la colonne des cotes, jamais lue. L'unité
    tranche entre fs et Rf ; une colonne d'une autre nature (un effort en kN, un total) est écartée."""
    choix, ecartes = {}, []
    for j, titre in enumerate(titres):
        lu = _grandeur(titre)
        if lu is None or j == cote:
            continue
        g, rang, suite = lu
        u = unite(titre, g) or _connue(_norme(suite.strip(" /-_,"))) or (unites or {}).get(j)
        h = {"pression": "fs", "rapport": "rf"}.get(_nature(u), g) if g in ("fs", "rf") else g
        if _nature(u) not in (None, "inconnue", NATURES[h]) or (u is None and h != "z" and re.search(r"\btot", str(titre).lower())):
            ecartes += [str(titre).strip()] if g == "qc" else []
            continue
        cle = (_nature(u) == "inconnue", h != g, rang, j)
        if h not in choix or cle < choix[h][0]:
            choix[h] = (cle, j, u)
    return {g: (j, u) for g, (_cle, j, u) in choix.items()}, ecartes


def _verifier(cols: dict) -> dict:
    """Les colonnes retenues : une unité inconnue est REFUSÉE avec son nom — sauf celle de fs ou de Rf quand l'autre suffit."""
    out = dict(cols)
    for g, autre in (("fs", "rf"), ("rf", "fs")):
        if g in out and autre in out and _nature(out[g][1]) == "inconnue" and _nature(out[autre][1]) != "inconnue":
            del out[g]
    for g, (_j, u) in out.items():
        if _nature(u) == "inconnue":
            raise ValueError(f"unité de {({'z': 'la profondeur', 'rf': 'Rf'}).get(g, g)} non reconnue : «\u00a0{u[1]}\u00a0» (attendu : {ATTENDUES[g]})")
    return out


# ------------------------------------------------------------------ 3. le tableau, le fichier GEF
def _nombres(ligne) -> int:
    return sum(Q._nombre(c) is not None for c in ligne)


def _grilles(texte: str) -> list:
    """Les découpages du texte en colonnes (au moins deux), dans l'ordre des séparateurs de l'analyseur."""
    out = []
    for sep in (";", "\t", ",", "|"):
        ls = [l for l in csv.reader(io.StringIO(texte), delimiter=sep) if any(c.strip() for c in l)]
        if ls and max(len(l) for l in ls) >= 2:
            out.append(ls)
    return out


def _ligne_unites(ls: list, i: int):
    """({colonne : unité}, rang de la ligne qui la suit) : la ligne d'unités, entre les titres (rang ``i``) et la première
    mesure ; ({}, i + 1) s'il n'y en a pas."""
    titres = [(_grandeur(t) or (None,))[0] for t in ls[i]]
    for r in range(i + 1, min(i + 4, len(ls))):
        if _nombres(ls[r]) >= 2:
            break
        us = {j: unite(c, titres[j] if j < len(titres) else None, True) for j, c in enumerate(ls[r]) if c.strip()}
        if any(_nature(u) not in (None, "inconnue") for u in us.values()):
            return {j: u for j, u in us.items() if u and u[1] not in ("-", "—", "/")}, r + 1
    return {}, i + 1


def _croit(lignes: list) -> bool:
    """La première colonne est-elle une profondeur ? Au moins cinq nombres, qui croissent."""
    z = [abs(v) for v in (Q._nombre(l[0]) for l in lignes) if v is not None]
    return len(z) >= 5 and all(b > a for a, b in zip(z, z[1:]))


def _par_titres(grilles: list, cote, libre: bool):
    """((lignes, rang de la première mesure, colonnes) ou None, [titres d'une colonne de qc écartée]) : le découpage et la
    ligne de titres — parmi les quinze premières, comme l'analyseur — qui donnent le plus de grandeurs. ``libre`` : sans
    titre de profondeur, la première colonne en tient lieu si elle croît (« D ; TAW ; qc ; Qt » d'un laboratoire)."""
    mieux, sans_qc = None, []
    for ls in grilles:
        for i, titres in enumerate(ls[:15]):
            us, debut = _ligne_unites(ls, i)
            cols, ecartes = colonnes(titres, us, cote)
            if libre and "qc" in cols and "z" not in cols and cols["qc"][0] > 0 and _croit(ls[debut:]):
                cols["z"] = (0, unite(titres[0], "z") or us.get(0))
            if "qc" in cols and "z" in cols:
                if mieux is None or len(cols) > len(mieux[2]):
                    mieux = (ls, debut, cols)
                break
            sans_qc += ecartes if "z" in cols else []
    return mieux, sans_qc


def _par_position(grilles: list, cote):
    """Un tableau COLLÉ dont le titre de qc n'est pas reconnu mais dont les unités sont écrites (« Pointe (kg/cm²) ») : les
    colonnes dans l'ordre de l'écran — profondeur, qc, fs —, chacune à son unité ; un % est Rf, un effort n'est rien. None sans
    ligne de titres, ou si elle ne dit aucune unité."""
    ls = max(grilles, key=lambda g: sum(_nombres(l) >= 2 for l in g), default=[])
    premiere = next((i for i, l in enumerate(ls) if _nombres(l) >= 2), 0)
    for i in range(premiere - 1, max(-1, premiere - 4), -1):
        us, _ = _ligne_unites(ls, i)
        ecrites = {j: u for j, u in ((j, unite(t) or us.get(j)) for j, t in enumerate(ls[i])) if u}
        if ecrites:
            break
    else:
        return None
    cols, _ = colonnes(ls[i], us, cote)
    cols.setdefault("z", (0, unite(ls[i][0], "z") or us.get(0)))
    for j in range(1, max(len(l) for l in ls[premiere:])):
        if j == cote or j in [c for c, _u in cols.values()] or not any(j < len(l) and Q._nombre(l[j]) is not None for l in ls[premiere:]):
            continue
        g = {"rapport": "rf", "effort": None, "longueur": None}.get(_nature(ecrites.get(j)), "fs" if "qc" in cols else "qc")
        if g and g not in cols:
            cols[g] = (j, ecrites.get(j))
    return ls, premiere, cols


def _case(ligne: list, j: int, facteur: float) -> str:
    """Une case du tableau réécrit : le nombre, converti ; un texte tel quel (l'analyseur compte sa ligne comme ignorée)."""
    brut = ligne[j] if j < len(ligne) else ""
    v = Q._nombre(brut)
    if v is None:
        return re.sub(r'[;\r\n"]+', " ", brut).strip()
    return repr(v) if facteur == 1.0 else f"{v * facteur:.10g}"


def _dires(cols: dict, gef: bool = False) -> dict:
    """Ce que l'aperçu doit dire de la lecture : ``converties`` [(grandeur, unité écrite, unité lue)], ``supposees`` [(grandeur,
    unité)] — rien n'est écrit —, ``rf`` : fs est tiré de Rf. Un GEF donne fs en MPa (sa norme) ou en kPa : rien à dire."""
    out = {"converties": [], "supposees": [], "rf": "rf" in cols and "fs" not in cols}
    for g in ("z", "qc", "fs", "rf"):
        if g not in cols or (g == "rf" and "fs" in cols):
            continue
        u = cols[g][1]
        if u is None:
            out["supposees"] += [(g, "MPa" if gef and g == "fs" else BASES[g])] if g != "z" else []
        elif u[2] != FACTEURS[g] and not (gef and g == "fs" and u[2] == 1.0):
            out["converties"].append((g, u[1], BASES[g]))
    return out


def preparer(texte: str, libre: bool = True) -> dict:
    """Un tableau (collé, CSV, TXT) réécrit « Profondeur (m) ; qc (MPa) ; fs (kPa) ; Rf (%) » pour l'analyseur de l'écran.
    ``libre`` : un tableau COLLÉ, où l'écran lit aussi des colonnes sans titre, dans leur ordre ; sinon un FICHIER, que
    l'analyseur refuse sans titres de profondeur et de qc.

    Rend ``texte``, ``reconnu`` et ``surface`` (le tableau d'un laboratoire et la cote de son terrain :
    qc_seul.preparer_colle), et ce que l'aperçu doit dire (``_dires``). ValueError : une unité inconnue, ou aucune colonne de
    qc (« Qt (kN) » est un effort)."""
    texte = re.sub(r"\r\n?", "\n", texte)                                # (un « \r » seul, d'un vieux Mac, faisait tomber le lecteur CSV)
    lab = Q.preparer_colle(texte)
    grilles = _grilles(texte)
    lu, sans_qc = _par_titres(grilles, lab.get("cote"), libre)
    if lu is None and libre:
        lu = _par_position(grilles, lab.get("cote"))
    if (lu is None and sans_qc) or (lu is not None and "qc" not in lu[2]):
        raise ValueError(f"pas de colonne de résistance de pointe qc ({ATTENDUES['qc']})"
                         + (f" : «\u00a0{sans_qc[0][:40]}\u00a0» n'est pas une pression" if sans_qc else ""))
    if lu is None:                                                       # ni titre ni unité : l'analyseur lit seul
        return dict(lab, converties=[], supposees=[("qc", "MPa"), ("fs", "kPa")], rf=False)
    lignes, debut, cols = lu[0], lu[1], _verifier(lu[2])
    facteurs = {g: u[2] / FACTEURS[g] if u else 1.0 for g, (_j, u) in cols.items()}
    if libre and lab["reconnu"] and set(cols) == {"z", "qc"} and cols["qc"][0] == lab["qc"] and set(facteurs.values()) == {1.0}:
        return dict(lab, **_dires(cols))                                 # le tableau courant d'un laboratoire, en MPa : déjà prêt
    noms = [g for g in ("z", "qc", "fs", "rf") if g in cols]
    propre = [";".join({"z": "Profondeur (m)", "qc": "qc (MPa)", "fs": "fs (kPa)", "rf": "Rf (%)"}[g] for g in noms)]
    propre += [";".join(_case(l, cols[g][0], facteurs[g]) for g in noms) for l in lignes[debut:]]
    return dict(lab, texte="\n".join(propre), **_dires(cols))


def preparer_gef(texte: str) -> dict:
    """Un fichier GEF : l'unité d'une colonne est le deuxième champ de #COLUMNINFO. Une colonne écrite dans une autre unité que
    celle de l'analyseur (m, MPa pour qc ET pour fs, %) est convertie dans les données, où la valeur « vide » d'une colonne
    reste ce qu'elle est ; sinon le texte est rendu tel quel. Rend ``texte`` et ce que l'aperçu doit dire (``_dires``)."""
    coupe = re.split(r"(#EOH\s*=?\s*)", texte, maxsplit=1, flags=re.IGNORECASE)
    seps, vides, infos = {}, {}, {}
    for ligne in coupe[0].splitlines():                                  # (les lignes que SI.parse_gef lit, lues de même)
        m = re.match(r"\s*#\s*([A-Za-z]+)\s*=\s*(.*)", ligne)
        mot, val = (m.group(1).upper(), m.group(2).strip()) if m else ("", "")
        p = [x.strip() for x in val.split(",")]
        try:
            if mot in ("COLUMNSEPARATOR", "RECORDSEPARATOR"):
                seps[mot] = val[:1] or None
            elif mot == "COLUMNINFO" and len(p) >= 4:
                infos[SI._GEF_QTY.get(int(float(p[3])))] = (int(p[0]), p[1])
            elif mot == "COLUMNVOID" and len(p) >= 2:
                vides[int(p[0])] = float(p[1])
        except ValueError:
            pass
    cols = {}
    for g, info in (("z", infos.get("z_corr") or infos.get("z_brut")), ("qc", infos.get("qc")), ("fs", infos.get("fs")), ("rf", infos.get("rf"))):
        if info:
            u = (unite(info[1], g, True) or ("inconnue", info[1][:20], None)) if info[1] not in ("", "-") else None
            cols[g] = (info[0], u if _nature(u) in (None, NATURES[g]) else ("inconnue", info[1][:20], None))
    if len(coupe) != 3 or not {"z", "qc"} <= set(cols):                  # (l'analyseur le refuse, avec sa raison)
        return {"texte": texte, "converties": [], "supposees": [], "rf": False}
    cols = _verifier(cols)
    facteurs = {j: u[2] for j, u in cols.values() if u and u[2] != 1.0}
    if not facteurs:
        return dict({"texte": texte}, **_dires(cols, gef=True))
    sep, corps, out = seps.get("COLUMNSEPARATOR"), coupe[2].replace(seps.get("RECORDSEPARATOR") or "\n", "\n"), []
    for ligne in corps.splitlines():
        champs = [c for c in ligne.strip().split(sep) if c != ""] if sep else re.split(r"[;,\s]+", ligne.strip())
        for j, k in facteurs.items():
            v = Q._nombre(champs[j - 1]) if j <= len(champs) else None
            if v is not None and not (j in vides and abs(v - vides[j]) < 1e-9):
                champs[j - 1] = f"{v * k:.10g}"
        out.append((sep or " ").join(champs))
    return dict({"texte": coupe[0] + "#EOH=\n" + "\n".join(out) + "\n"}, **_dires(cols, gef=True))


# ------------------------------------------------------------------ 4. ce qu'un essai au cône peut mesurer
def plausible(points) -> dict:
    """Ces mesures sont-elles celles d'un cône dans un sol ? ``qc_haut`` : la moitié des qc dépasse ``QC_MAX`` ; ``rf`` : le
    rapport de frottement MÉDIAN (%, None sans frottement) ; ``rf_hors`` : il sort des bornes physiques que l'analyseur
    annonce (SI.RF_MIN_PLAUSIBLE, SI.RF_MAX_PLAUSIBLE) sans les employer."""
    qcs = sorted(p[1] for p in points)
    rfs = sorted(p[2] / (p[1] * 1000.0) * 100.0 for p in points if p[2] is not None and p[2] > 0 and p[1] > Q.QC_NUL)
    rf = rfs[len(rfs) // 2] if rfs else None
    return {"qc_haut": bool(qcs) and qcs[len(qcs) // 2] > QC_MAX, "rf": rf,
            "rf_hors": rf is not None and not SI.RF_MIN_PLAUSIBLE <= rf <= SI.RF_MAX_PLAUSIBLE}
