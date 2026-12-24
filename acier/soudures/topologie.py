# -*- coding: utf-8 -*-
"""La TOPOLOGIE des cordons libres (C8) que l'écran « phrase » dessine et règle (spécification de l'écran § 13, 04/12/2026) :

- les BORDS candidats d'un préréglage (``prereglages.py``) : chaque élément saisi, soudé ou non, sa géométrie déposée, ses
  cordons de calcul ;
- les PASSES : les éléments soudés d'un trait (une étiquette ``passe`` commune, ``libres.passes``) ou seuls, leur longueur
  déposée et efficace, fermées ou non ;
- les ANGLES : deux bords soudés qui se touchent par un bout ; « continu » quand ils sont de la même passe (soudé d'un
  trait, sans réduction au coin), « arrêté » sinon (chacun raccourci de a au coin, §4.5.1) ;
- ``basculer_angle`` : la passe d'un angle basculée — les étiquettes de passe des bords voisins réécrites (le moteur décide
  de ce qu'est une passe ; l'écran n'envoie que l'angle touché).

Rien n'est recalculé ici : la longueur efficace vient des cordons de calcul (``etat.verifier``). Bibliothèque standard seule.
Unités : mm, degrés.
"""
import math
from typing import Dict, List, Optional, Tuple

from . import libres as LB
from . import mecanique as MC
from . import trace as TR

TOL = TR.TOL_JONCTION


def _xy(p) -> Tuple[float, float]:
    return float(p[0]), float(p[1])


def geometrie(el: Dict) -> Optional[Dict]:
    """La géométrie DÉPOSÉE d'un élément : {"type": "segment", "p1", "p2"} ou {"type": "arc", "c", "r", "ang1", "balayage"}
    (degrés, sens trigonométrique, balayage signé) ; None pour un élément illisible."""
    try:
        if el.get("type") == "arc":
            bal = LB.balayage_element(el)
            return {"type": "arc", "c": [float(el["xc"]), float(el["yc"])], "r": float(el["r"]), "ang1": float(el["ang1"]), "balayage": bal}
        return {"type": "segment", "p1": [float(el["x1"]), float(el["y1"])], "p2": [float(el["x2"]), float(el["y2"])]}
    except (KeyError, TypeError, ValueError):
        return None


def bouts(geo: Dict) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Les deux bouts d'une géométrie déposée (un cercle fermé : deux fois le même point)."""
    if geo["type"] == "segment":
        return _xy(geo["p1"]), _xy(geo["p2"])
    c, r, a1, b = geo["c"], geo["r"], math.radians(geo["ang1"]), math.radians(geo["balayage"])
    return (c[0] + r * math.cos(a1), c[1] + r * math.sin(a1)), (c[0] + r * math.cos(a1 + b), c[1] + r * math.sin(a1 + b))


def longueur(geo: Dict) -> float:
    if geo["type"] == "segment":
        return math.hypot(geo["p2"][0] - geo["p1"][0], geo["p2"][1] - geo["p1"][1])
    return geo["r"] * math.radians(abs(geo["balayage"]))


def _proche(p, q) -> bool:
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= TOL


def bords(params: Dict, cordons: Optional[List[Dict]] = None) -> List[Dict]:
    """Les bords candidats (un élément saisi chacun, dans l'ordre) : {"index", "id", "nom", "geo", "soude", "a", "cote",
    "passe", "l_depose", "cordons" (les noms des cordons de calcul de ce bord)}."""
    out = []
    for i, el in enumerate(LB.elements_c8(params)):
        geo = geometrie(el)
        if geo is None:
            continue
        noms = [c["nom"] for c in (cordons or []) if c.get("element") == i]
        b = {"index": i, "id": str(el.get("id") or el.get("nom") or i), "nom": el.get("nom", ""), "geo": geo,
             "soude": LB.est_actif(el), "a": float(el.get("a", 0.0) or 0.0),
             "cote": int(el.get("cote", 1)) * (-1 if el.get("dessous") else 1),    # le côté du DESSIN (``etat._ligne_cordon``)
             "passe": str(el.get("passe") or ""), "l_depose": longueur(geo), "cordons": noms}
        ar = el.get("arete")
        if ar:                                   # (un bord soudé sur une partie : l'arête entière, et où la partie commence)
            b["arete"] = {"type": "segment", "p1": [float(ar["x1"]), float(ar["y1"])], "p2": [float(ar["x2"]), float(ar["y2"])]}
            b["debut"] = float((el.get("portion") or {}).get("debut_effectif") or 0.0)
        out.append(b)
    return out


def passes(params: Dict, cordons: Optional[List[Dict]] = None) -> List[Dict]:
    """Les PASSES soudées : {"id", "elements" (indices), "noms", "ferme", "l_depose", "l_eff"} — une passe par élément sans
    étiquette, une par suite d'éléments contigus de même étiquette (la règle du calcul, ``libres.passes``)."""
    els = LB.elements_c8(params)
    actifs = [(i, el) for i, el in enumerate(els) if LB.est_actif(el)]
    for i, el in actifs:
        el["_i"] = i
    out = []
    try:
        runs = LB.passes([el for _, el in actifs])
    except (ValueError, KeyError, TypeError):
        runs = []
    for run in runs:
        idx = [x[0]["_i"] for x in run]
        ms = [x[1] for x in run]
        L = sum(TR.longueur(m) for m in ms)
        ferme = len(ms) >= 1 and _proche(TR.fin(ms[-1]), TR.debut(ms[0])) and (len(ms) > 1 or ms[0]["type"] == "arc")
        # (24/12/2026) chaque soudure comptée une fois (``mecanique.l_eff_soudure``) — avant, les trois lignes d'une pleine
        # pénétration s'additionnaient : « L_eff 600 mm » pour une soudure de 200
        leff = MC.l_eff_soudure([c for c in (cordons or []) if c.get("element") in idx])
        lab = str(run[0][0].get("passe") or "")
        out.append({"id": lab or str(run[0][0].get("id") or run[0][0].get("nom") or idx[0]), "elements": idx,
                    "noms": [x[0].get("nom", "") for x in run], "ferme": bool(ferme), "l_depose": L, "l_eff": leff})
    for _, el in actifs:
        el.pop("_i", None)
    return out


def angles(params: Dict) -> List[Dict]:
    """Les ANGLES entre deux bords SOUDÉS qui se touchent par un bout (segments ou arcs) : {"id" (« haut-droite »),
    "elements": [i, j], "point", "continu"} — continu : les deux bords portent la même étiquette de passe."""
    els = LB.elements_c8(params)
    geos = [(i, el, geometrie(el)) for i, el in enumerate(els) if LB.est_actif(el)]
    geos = [(i, el, g) for i, el, g in geos if g is not None]
    out = []
    vus = set()
    for a in range(len(geos)):
        i, ei, gi = geos[a]
        for b in range(a + 1, len(geos)):
            j, ej, gj = geos[b]
            pts_i, pts_j = bouts(gi), bouts(gj)
            commun = next((p for p in pts_i for q in pts_j if _proche(p, q)), None)
            if commun is None or (gi["type"] == "arc" and _proche(*pts_i)) or (gj["type"] == "arc" and _proche(*pts_j)):
                continue
            # (07/12/2026) deux bords aux MÊMES bouts (une copie, un doublon) ne font pas un angle : ils se recouvrent — le
            # moteur le dit (doublons) ; avant, une marque d'angle ⊘ se dessinait au bout d'un cordon dupliqué
            if all(any(_proche(p, q) for q in pts_j) for p in pts_i) and gi["type"] == gj["type"]:
                continue
            cle = (round(commun[0], 6), round(commun[1], 6), i, j)
            if cle in vus:
                continue
            vus.add(cle)
            pi, pj = str(ei.get("passe") or ""), str(ej.get("passe") or "")
            id_i, id_j = str(ei.get("id") or ei.get("nom") or i), str(ej.get("id") or ej.get("nom") or j)
            out.append({"id": f"{id_i}-{id_j}", "elements": [i, j], "point": [commun[0], commun[1]], "continu": bool(pi) and pi == pj})
    return out


def basculer_angle(params: Dict, i: int, j: int) -> None:
    """Bascule l'angle des bords ``i`` et ``j`` (passe arrêtée ↔ soudé d'un trait) en réécrivant les étiquettes ``passe``
    des éléments : les bords soudés reliés par des angles continus forment une passe, étiquetée par le premier de ses bords."""
    els = params["elements"]
    ang = angles(params)
    cont = {(a["elements"][0], a["elements"][1]): a["continu"] for a in ang}
    cle = (min(i, j), max(i, j))
    if cle not in cont:
        raise ValueError(f"angle inconnu entre les bords {i} et {j}")
    cont[cle] = not cont[cle]
    _etiqueter(els, cont)


def toutes_passes(params: Dict, continu: bool) -> None:
    """Tous les angles d'un coup : une passe autour des angles (``continu``), ou une passe par bord."""
    cont = {(a["elements"][0], a["elements"][1]): bool(continu) for a in angles(params)}
    _etiqueter(params["elements"], cont)


def _etiqueter(els: List[Dict], cont: Dict) -> None:
    parent = list(range(len(els)))

    def racine(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b), c in cont.items():
        if c:
            parent[racine(b)] = racine(a)
    groupes: Dict[int, List[int]] = {}
    for k in range(len(els)):
        groupes.setdefault(racine(k), []).append(k)
    for g in groupes.values():
        actifs = [k for k in g if LB.est_actif(els[k])]
        lab = str(els[g[0]].get("id") or els[g[0]].get("nom") or g[0]) if len(actifs) > 1 else ""
        for k in g:
            if lab and k in actifs:
                els[k]["passe"] = lab
            else:
                els[k].pop("passe", None)
