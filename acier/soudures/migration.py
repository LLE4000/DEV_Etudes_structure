# -*- coding: utf-8 -*-
"""La MIGRATION des notes de soudures : version 1 → version 2 (04/12/2026).

Une note (un fichier .stab, une note gardée par le navigateur, un JSON de l'écran Streamlit) porte ``version``. La version
2 change des résultats publiés (le constat de chaque part du chantier RS4) : une note de la version 1 reste LISIBLE, elle
est RECALCULÉE selon la version 2, et chaque cas garde sa CONVENTION D'ORIGINE identifiable —
``cas["origine"] = {"version": 1, "conventions": [...]}`` — pour que l'écran et la note puissent dire « recalculée selon
la version 2 » et pourquoi un ancien résultat a pu changer. Seules les conventions qui TOUCHENT ce cas sont nommées (un
arc, un tube rond, des tronçons, un doublon, un groupe en ligne oblique), plus les trois qui touchent tout cas.

La migration n'ôte AUCUNE clé (elle ajoute ``origine`` et ``referentiel``) ; la seule conversion est celle, plus ancienne,
de la clé « cordons » des cordons libres (des segments) en « elements », que ``etat.depuis_json`` faisait déjà.
Une note d'une version plus récente que le moteur est refusée (elle pourrait porter des clés qu'il ne comprend pas).
Bibliothèque standard seule.
"""
import math
from typing import Dict, List

from . import configurations as CF
from . import doublons as DB
from . import libres as LB
from . import referentiel as RF

VERSION = 2

# les conventions de la version 1 (texte court : l'écran et la note les citent). Ces textes sont FIGÉS : ``migrer`` les écrit
# dans chaque cas migré (« origine ») et une note enregistrée les garde — un texte reformulé ne serait plus reconnu par sa
# NATURE (ci-dessous) dans les notes déjà enregistrées ; tests/test_soudures_migration.py vérifie leur texte exact
PLAFOND = "plafond |σ⊥| ≤ 0,9·fu/γM2 appliqué aussi en compression"
STATUT = "statut lu sur le seul taux (« attention » dès 85 %)"
ARRONDI = "taux écrit à l'entier"
ARCS = "arcs en cordes de 15°"
ZERO_360 = "arc à cheval sur 0°/360° refusé"
CERCLE = "tube rond en 24 cordes"
COINS = "coins arrondis du tube en 4 cordes chacun"
PLEINE_TUBE = "pleine pénétration du tube : une seule ligne moyenne"
ESPACEMENT = "espacement des tronçons au-delà de la fig. 4.1 : « dépassé »"
DOUBLONS = "doublons non détectés : deux cordons sur la même face comptés deux fois"
LIGNE_OBLIQUE = "hors-plan d'un groupe en ligne oblique : M_x·Y/I_x − M_y·X/I_y"
CORDONS = "cordons libres : ancienne clé « cordons » (des segments)"
TOUJOURS = (PLAFOND, STATUT, ARRONDI)
# la NATURE de chaque convention, EXPLICITE (décision du bureau du 17/12/2026) :
# - « calcul » : elle change un chiffre ou un verdict du calcul — la note de la version 1 la cite (« conventions d'origine ») ;
# - « affichage » : elle ne change que ce qui s'écrit ou se lit — le statut lu sur le taux, l'écriture du taux, le nom d'une
#   clé du fichier — : la note ne la cite pas (avant, la note citait « « attention » dès 85 % » : un taux qui fuyait dans la
#   note SANS les taux). La carte de l'écran garde la liste entière : elle explique la version 1 à l'utilisateur.
# Chaque constante de ce module est classée (tests/test_soudures_migration.py le vérifie : une convention nouvelle sans
# nature rougit).
NATURE = {PLAFOND: "calcul", STATUT: "affichage", ARRONDI: "affichage", ARCS: "calcul", ZERO_360: "calcul", CERCLE: "calcul",
          COINS: "calcul", PLEINE_TUBE: "calcul", ESPACEMENT: "calcul", DOUBLONS: "calcul", LIGNE_OBLIQUE: "calcul",
          CORDONS: "affichage"}


def de_calcul(conventions) -> List[str]:
    """Les conventions de nature « calcul » d'une liste (celles que la note cite), dans leur ordre."""
    return [str(x) for x in conventions or [] if NATURE.get(x) == "calcul"]


def _troncons(p: Dict) -> bool:
    for k in ("troncons", "troncons_semelles", "troncons_ame"):
        t = p.get(k)
        if isinstance(t, dict) and int(t.get("n", 0) or 0) >= 1:
            return True
    return False


def _ligne_oblique(els: List[Dict]) -> bool:
    """Les éléments soudés sont des segments sur UNE droite oblique (ni parallèle à x, ni à y) : le cas que l'ancienne
    formule du hors-plan traitait mal (priorité 0 du chantier)."""
    segs = [el for el in els if LB.est_actif(el)]
    if not segs or any(el.get("type", "segment") != "segment" for el in segs):
        return False
    try:
        p = [(float(el["x1"]), float(el["y1"]), float(el["x2"]), float(el["y2"])) for el in segs]
    except (KeyError, TypeError, ValueError):
        return False
    x1, y1, x2, y2 = p[0]
    L = math.hypot(x2 - x1, y2 - y1)
    if L <= 0.0:
        return False
    dx, dy = (x2 - x1) / L, (y2 - y1) / L
    if abs(dx) <= 1e-9 or abs(dy) <= 1e-9:
        return False
    return all(abs(dx * (y - y1) - dy * (x - x1)) <= DB.TOL_POSITION for a, b, c, d in p for x, y in ((a, b), (c, d)))


def conventions(cas: Dict) -> List[str]:
    """Les conventions de la version 1 qui touchent ce cas (lues sur ses données, avant tout défaut)."""
    out = list(TOUJOURS)
    cfg, p = cas.get("config"), cas.get("params") or {}
    if _troncons(p):
        out.append(ESPACEMENT)
    if cfg == "C6":
        prof = str(p.get("profil", ""))
        out.append(CERCLE if prof.startswith("CHS") or prof.startswith("TUBE") else COINS)
        jon = p.get("jonction", "angle")
        if jon == "pleine" or (jon == "partielle" and _p_traverse(p)):
            out.append(PLEINE_TUBE)
    if cfg == "C8":
        brut = p.get("elements")
        if brut is None and "cordons" in p:
            out.append(CORDONS)
            brut = p.get("cordons") or []
        els = LB.elements_c8({"elements": brut or []})
        if any(el["type"] == "arc" and LB.est_actif(el) for el in els):
            out.append(ARCS)
        if any(el["type"] == "arc" and _franchit_zero(el) for el in els):
            out.append(ZERO_360)
        if any(LB.est_actif(el) and el.get("troncons", {}).get("n", 0) for el in els) and ESPACEMENT not in out:
            out.append(ESPACEMENT)
        try:
            if any(d["nature"] != DB.ADMIS for d in DB.detecter(els)):
                out.append(DOUBLONS)
        except (ValueError, KeyError, TypeError):
            pass                                            # une géométrie illisible : le calcul le refusera, en le nommant
        if _ligne_oblique(els):
            out.append(LIGNE_OBLIQUE)
    return out


def _p_traverse(p: Dict) -> bool:
    """Une pénétration partielle qui traverse la paroi du tube (p ≥ t) : une pleine pénétration (§4.7.1)."""
    try:
        t = float(CF._profil(p["profil"]).get("t", 0.0) or 0.0)
    except (ValueError, KeyError, TypeError):
        return False
    return t > 0 and float(p.get("p", 0.0)) >= t - 1e-9


def _franchit_zero(el: Dict) -> bool:
    try:
        a1, a2 = float(el.get("ang1", 0.0)), float(el.get("ang2", 360.0))
    except (TypeError, ValueError):
        return False
    return a2 < a1 and not el.get("balayage") and not el.get("longueur")


def version_de(d: Dict) -> int:
    """La version d'une note (1 si elle ne le dit pas) ; illisible : refus."""
    v = d.get("version", 1)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"version de la note illisible : {v!r}")
    if v > VERSION:
        raise ValueError(f"note de soudures de version {v}, plus récente que ce moteur (version {VERSION}) : ouvrir la note avec "
                         "la version du site qui l'a écrite")
    return v


def reprendre_c1(cas: Dict) -> None:
    """Un recouvrement C1 à deux frontaux « personnalisé » avant le 24/12/2026 (SOUD-14) : son frontal « bout de A » y a le côté +1,
    la gorge d'une pièce qui s'en irait du mauvais côté. Relu au côté −1, sous la pièce rapportée, comme « Personnaliser » le pose
    aujourd'hui (``configurations.c1``) ; le cas est modifié en place, tout autre cas est laissé tel quel."""
    p = cas.get("params") or {}
    g = p.get("gabarit")
    if cas.get("config") != "C8" or not isinstance(g, dict) or g.get("config") != "C1":
        return
    for el in p.get("elements") or []:
        if isinstance(el, dict) and el.get("nom") == "frontal (bout de A)" and el.get("cote") == 1 and "dessous" not in el:
            el.update({"cote": -1, "dessous": True})


def migrer(d: Dict) -> Dict:
    """La note ``d`` (un dictionnaire, modifié en place et rendu) portée à la version courante : chaque cas d'une version
    plus ancienne reçoit son ``origine`` (version, conventions) et son référentiel d'alors (l'édition 2005)."""
    v = version_de(d)
    if v < VERSION:
        for c in d.get("cas") or []:
            if isinstance(c, dict):
                c.setdefault("origine", {"version": v, "conventions": conventions(c)})
                c.setdefault("referentiel", RF.defaut())
    d["version"] = VERSION
    return d
