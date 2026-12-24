# -*- coding: utf-8 -*-
"""Les PRÉRÉGLAGES des cordons libres (cahier § 3, spécification de l'écran § 8.1 ; 04/12/2026) : des générateurs
d'éléments C8, une pièce posée et ses BORDS candidats (un élément chacun, ``id`` stable), soudés (``actif``) ou non.

| tuile            | pièce                          | bords candidats (``id``)                   | soudés par défaut   |
|------------------|--------------------------------|--------------------------------------------|---------------------|
| ``ligne``        | plat b × h                     | haut, droite, bas, gauche                  | bas                 |
| ``paralleles``   | plat b × h                     | les mêmes                                  | haut, bas           |
| ``c_gauche``     | plat en C, ouvert à gauche     | haut, droite (la verticale), bas, gauche   | haut, droite, bas   |
| ``c_droit``      | plat en C, ouvert à droite     | haut, gauche (la verticale), bas, droite   | haut, gauche, bas   |
| ``rectangle``    | plat b × h                     | haut, droite, bas, gauche                  | tous                |
| ``tube``         | CHS, RHS, SHS du catalogue     | le pourtour ; ou faces et coins ; ou arcs  | tout autour         |
| ``profil``       | I/H du catalogue, ou plat b × t | semelles, bouts, congés, âme               | tout autour         |

- Le C : deux longueurs horizontales (l_haut, l_bas), une hauteur h, la verticale en x_v, trois gorges, et les PASSES :
  « separees » (le défaut, la note du bureau : trois passes, chacune raccourcie de a à ses deux bouts) ou « continue »
  (une passe autour des angles). Le C du bureau : ``c_gauche`` l 150, h 200, x_v 410, a 10 → L_eff 440 (480 d'un trait).
- Un plat est parcouru en tournant dans le sens HORAIRE (la pièce à droite : côté −1), comme le C de la recette.
- Un tube rond : un arc fermé, ou des ARCS (``arcs`` : départ ou centre en degrés, longueur développée en mm OU balayage
  en degrés, gorge), et « × 2 opposés » ; un tube carré ou rectangulaire : quatre faces et quatre coins exacts, une passe
  fermée (``configurations.contour_tube``) — des arcs y sont refusés (audit du 23/12/2026, SOUD-03 : la phrase écrivait
  « 2 × 40 mm opposés », le calcul prenait tout le pourtour).
- Un profilé I/H : son contour exact (semelles, bouts, congés de raccordement, âme), UNE passe fermée — huit passes séparées
  feraient tomber à tort les demi-semelles sous la longueur minimale.
- ``regenerer`` : changer une dimension refait les bords et GARDE l'état de chacun (soudé, gorge, tronçons…), par ``id``.
  (07/12/2026, relecture de l'écran) La gorge d'un TUBE ou d'un PROFILÉ vit dans ses dimensions (« a », et « a » de chaque
  arc) : elle n'est pas reprise de l'ancien élément — sinon la gorge saisie était écrite dans la phrase et ignorée par le
  calcul (a 3 écrit, a 4 calculé : du côté non sûr).
- ``appliquer`` : la tuile remplace la forme d'un cas et GARDE sa charge (le torseur du joint, au même point) et sa méthode.
- (04/12/2026, l'écran « phrase ») un plat se POSE par sa distance au point de charge ``e`` et son décalage ``dy``
  (``placer`` : R reste à l'origine, le plat bouge) ; un bord peut n'être soudé que sur une PARTIE de son arête
  (``portion`` : sa longueur, et son début, centré sinon — ``porter`` garde l'arête entière, pour le dessin).
Bibliothèque standard seule. Unités : mm, degrés.
"""
import copy
import math
from typing import Dict, List, Optional, Tuple

from acier.profiles.designation import ecrite

from . import configurations as CF
from .affichage import nombre
from .libres import CONTINU
from .personnaliser import efforts_c8

TUILES = {"ligne": "une ligne", "paralleles": "deux parallèles", "c_gauche": "C ouvert à gauche", "c_droit": "C ouvert à droite",
          "rectangle": "rectangle", "tube": "cercle et arcs (tube du catalogue)", "profil": "contour de profilé"}
DIMS = {
    "ligne": {"b": 100.0, "h": 200.0, "xc": 0.0, "yc": 0.0, "a": 5.0},
    "paralleles": {"b": 100.0, "h": 200.0, "xc": 0.0, "yc": 0.0, "a": 5.0},
    "rectangle": {"b": 100.0, "h": 200.0, "xc": 0.0, "yc": 0.0, "a": 5.0},
    # le C synthétique de la recette : verticale x = +50, horizontales de −50 à +50, h 200, a 5
    "c_gauche": {"l_haut": 100.0, "l_bas": 100.0, "h": 200.0, "x_v": 50.0, "y_c": 0.0, "a_haut": 5.0, "a_vert": 5.0, "a_bas": 5.0,
                 "passes": "separees"},
    "c_droit": {"l_haut": 100.0, "l_bas": 100.0, "h": 200.0, "x_v": -50.0, "y_c": 0.0, "a_haut": 5.0, "a_vert": 5.0, "a_bas": 5.0,
                "passes": "separees"},
    "tube": {"profil": "CHS 88.9x8", "a": 4.0, "arcs": None, "opposes": False},
    "profil": {"profil": "IPE 200", "a": 5.0},
}
SOUDES = {"ligne": ("bas",), "paralleles": ("haut", "bas"), "rectangle": ("haut", "droite", "bas", "gauche"),
          "c_gauche": ("haut", "droite", "bas"), "c_droit": ("haut", "gauche", "bas")}
# (04/12/2026, l'écran « phrase », spécification § 4.2) le PLACEMENT d'un plat par rapport au point de charge R = (0 ; 0),
# l'origine du repère du joint : « e », la distance horizontale de R au bord du plat le plus proche (R est du côté OUVERT
# d'un C, à gauche d'un plat), et « dy », la hauteur de R au-dessus du milieu du plat. Donnés, ils fixent x_v et y_c (le C)
# ou xc et yc (un plat) ; absents, ces clés valent telles quelles. Le C du bureau : l 150, h 200, e 260 → x_v 410.
PLATS = ("ligne", "paralleles", "rectangle", "c_gauche", "c_droit")
E_DEFAUT = 100.0                 # mm : la distance par défaut de R au plat, quand une tuile pose un plat neuf
# l'état d'un bord que « regenerer » garde quand les dimensions changent
ETAT_BORD = ("actif", "a", "troncons", "retours", "soudure", "t", "piece", "face", "paire", "passe", "portion")
# (07/12/2026) un tube, un profilé : leur gorge est une DIMENSION (« a », « a » d'un arc) — la seule source, jamais l'élément ; de même
# l'épaisseur de leur paroi, lue au catalogue
ETAT_BORD_TUBE = tuple(k for k in ETAT_BORD if k not in ("a", "t"))


def _seg(id_: str, nom: str, p1, p2, a: float, cote: int, actif: bool = True, **kw) -> Dict:
    el = {"type": "segment", "id": id_, "nom": nom, "x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]), "y2": float(p2[1]),
          "a": float(a), "cote": int(cote), "retours": False, "troncons": dict(CONTINU), "actif": bool(actif)}
    el.update(kw)
    return el


def _arc(id_: str, nom: str, c, r: float, ang1: float, balayage: float, a: float, cote: int = 1, actif: bool = True, **kw) -> Dict:
    el = {"type": "arc", "id": id_, "nom": nom, "xc": float(c[0]), "yc": float(c[1]), "r": float(r), "ang1": float(ang1),
          "ang2": float(ang1) + abs(float(balayage)), "balayage": float(balayage), "a": float(a), "cote": int(cote),
          "troncons": dict(CONTINU), "actif": bool(actif)}
    el.update(kw)
    return el


# ------------------------------------------------------------------ plats
def _plat(d: Dict, soudes) -> List[Dict]:
    b, h, xc, yc, a = float(d["b"]), float(d["h"]), float(d["xc"]), float(d["yc"]), float(d["a"])
    x0, x1, y0, y1 = xc - b / 2, xc + b / 2, yc - h / 2, yc + h / 2
    bords = (("haut", (x0, y1), (x1, y1)), ("droite", (x1, y1), (x1, y0)), ("bas", (x1, y0), (x0, y0)), ("gauche", (x0, y0), (x0, y1)))
    return [_seg(i, i, p1, p2, a, -1, i in soudes) for i, p1, p2 in bords]


def _c(d: Dict, ouvert: str) -> List[Dict]:
    """Le plat en C : la verticale en x_v (le côté fermé), les deux horizontales l_haut et l_bas vers le côté ouvert."""
    lh, lb, h, xv, yc = float(d["l_haut"]), float(d["l_bas"]), float(d["h"]), float(d["x_v"]), float(d["y_c"])
    yt, yb = yc + h / 2, yc - h / 2
    s = -1.0 if ouvert == "gauche" else 1.0                  # le sens des horizontales, de la verticale vers l'ouverture
    ah, av, ab = float(d["a_haut"]), float(d["a_vert"]), float(d["a_bas"])
    passe = {"passe": "C"} if d.get("passes", "separees") == "continue" else {}
    ferme = "droite" if ouvert == "gauche" else "gauche"
    if ouvert == "gauche":                                   # sens horaire autour du plat : haut →, verticale ↓, bas ←
        haut = _seg("haut", "haut", (xv + s * lh, yt), (xv, yt), ah, -1, **passe)
        vert = _seg(ferme, "verticale", (xv, yt), (xv, yb), av, -1, **passe)
        bas = _seg("bas", "bas", (xv, yb), (xv + s * lb, yb), ab, -1, **passe)
        ouv = _seg(ouvert, "côté ouvert", (xv + s * lb, yb), (xv + s * lh, yt), ah, -1, False)
        return [haut, vert, bas, ouv]
    vert = _seg(ferme, "verticale", (xv, yb), (xv, yt), av, -1, **passe)   # sens horaire : verticale ↑, haut →, bas ←
    haut = _seg("haut", "haut", (xv, yt), (xv + s * lh, yt), ah, -1, **passe)
    ouv = _seg(ouvert, "côté ouvert", (xv + s * lh, yt), (xv + s * lb, yb), ah, -1, False)
    bas = _seg("bas", "bas", (xv + s * lb, yb), (xv, yb), ab, -1, **passe)
    return [haut, vert, bas, ouv]


# ------------------------------------------------------------------ tubes
def est_rond(profil: str) -> bool:
    """Un tube ROND du catalogue : le seul dont le pourtour est un cercle, qui se soude par arcs."""
    ms = CF.contour_tube(CF._profil(profil))
    return len(ms) == 1 and ms[0]["type"] == "arc"


def balayage_arc(ar: Dict, R: float) -> float:
    """Le balayage (degrés) d'un arc de tube, dit par sa longueur développée (mm) OU par son balayage. Une note d'avant le
    24/12/2026 pouvait porter les deux (SOUD-15) : la longueur, celle que la phrase écrit."""
    if ar.get("longueur") is not None:
        return math.degrees(float(ar["longueur"]) / R)
    return float(ar.get("balayage") or 0.0)


def controler(pr: Optional[Dict]) -> None:
    """Une soudure de tube que ses cordons ne peuvent pas dire (une note d'avant : des arcs sur un tube carré, plus longs que
    le tour) est REFUSÉE au calcul, comme à la saisie (``_tube``) — ValueError."""
    if (pr or {}).get("nom") == "tube" and (pr.get("dims") or {}).get("arcs"):
        _tube(pr["dims"])


def _tube(d: Dict) -> Tuple[List[Dict], Dict]:
    rec = CF._profil(d["profil"])
    a = float(d.get("a", 4.0))
    ms = CF.contour_tube(rec)
    extra = {}
    t, prod = CF._paroi_profil(rec["nom"])
    extra.update({"tB": float(t), "produit_B": prod})
    arcs = d.get("arcs")
    if arcs and not est_rond(d["profil"]):
        raise ValueError(f"{ecrite(rec['nom'])} : des arcs se soudent sur un tube rond — un tube carré ou rectangulaire se soude tout autour")
    if est_rond(d["profil"]):
        m = ms[0]
        R = float(m["r"])
        if not arcs:
            return [_arc("pourtour", "pourtour", m["c"], R, 0.0, 360.0, a)], extra
        out = []
        for k, ar in enumerate(arcs, 1):
            bal = balayage_arc(ar, R)
            if bal > 360.0 + 1e-6:
                raise ValueError(f"arc {k} : {nombre(math.radians(bal) * R, 1)} mm, plus que le tour du tube ({nombre(2.0 * math.pi * R, 1)} mm)")
            ang1 = float(ar["centre"]) - bal / 2.0 if ar.get("centre") is not None else float(ar.get("depart", 0.0))
            ga = float(ar.get("a", a))
            out.append(_arc(f"arc {k}", f"arc {k}", m["c"], R, ang1, bal, ga))
            if d.get("opposes"):
                out.append(_arc(f"arc {k} opposé", f"arc {k} opposé", m["c"], R, ang1 + 180.0, bal, ga))
        return out, extra
    noms_coins = ("coin bas gauche", "coin bas droit", "coin haut droit", "coin haut gauche")
    noms_faces = ("face basse", "face droite", "face haute", "face gauche")
    out, kc, kf = [], 0, 0
    for m in ms:
        if m["type"] == "arc":
            out.append(_arc(noms_coins[kc % 4], noms_coins[kc % 4], m["c"], m["r"], math.degrees(m["t0"]), math.degrees(m["dt"]), a,
                            passe="pourtour"))
            kc += 1
        else:
            out.append(_seg(noms_faces[kf % 4], noms_faces[kf % 4], tuple(m["p1"]), tuple(m["p2"]), a, 1, passe="pourtour"))
            kf += 1
    return out, extra


# ------------------------------------------------------------------ profilés
def _profil(d: Dict) -> Tuple[List[Dict], Dict]:
    """Le contour EXACT d'un I/H (sens trigonométrique, la section à gauche : côté +1), une passe fermée ; ou un plat b × t
    debout (``profil`` = « plat »)."""
    a = float(d.get("a", 5.0))
    if d.get("profil") == "plat":
        b, t = float(d["b"]), float(d["t"])
        cs = (("bout bas", (-t / 2, -b / 2), (t / 2, -b / 2)), ("face droite", (t / 2, -b / 2), (t / 2, b / 2)),
              ("bout haut", (t / 2, b / 2), (-t / 2, b / 2)), ("face gauche", (-t / 2, b / 2), (-t / 2, -b / 2)))
        return [_seg(n, n, p1, p2, a, 1, passe="contour") for n, p1, p2 in cs], {"tB": t}
    rec = CF._profil(d["profil"])
    h, b, tw, tf, r = rec["h"], rec["b"], rec["tw"], rec["tf"], rec.get("r", rec.get("r1", 0.0)) or 0.0
    yb, yt = -h / 2, h / 2
    out: List[Dict] = []

    def s(n, p1, p2, **kw):
        out.append(_seg(n, n, p1, p2, a, 1, passe="contour", **kw))

    def c(n, centre, t0):
        if r > 1e-9:
            out.append(_arc(n, n, centre, r, t0, -90.0, a, passe="contour"))
    xi = tw / 2 + r
    # l'âme a SON épaisseur, t_B est celle de la semelle (relecture du 24/12/2026 : IPE 80, 3,8 mm, sous le domaine de la norme, n'était pas dit)
    ame = {"t": float(tw), "t_propre": True}
    s("semelle inf. ext.", (-b / 2, yb), (b / 2, yb))
    s("bout inf. droit", (b / 2, yb), (b / 2, yb + tf))
    s("semelle inf. int. droite", (b / 2, yb + tf), (xi, yb + tf))
    c("congé inf. droit", (xi, yb + tf + r), 270.0)
    s("âme droite", (tw / 2, yb + tf + r), (tw / 2, yt - tf - r), **ame)
    c("congé sup. droit", (xi, yt - tf - r), 180.0)
    s("semelle sup. int. droite", (xi, yt - tf), (b / 2, yt - tf))
    s("bout sup. droit", (b / 2, yt - tf), (b / 2, yt))
    s("semelle sup. ext.", (b / 2, yt), (-b / 2, yt))
    s("bout sup. gauche", (-b / 2, yt), (-b / 2, yt - tf))
    s("semelle sup. int. gauche", (-b / 2, yt - tf), (-xi, yt - tf))
    c("congé sup. gauche", (-xi, yt - tf - r), 90.0)
    s("âme gauche", (-tw / 2, yt - tf - r), (-tw / 2, yb + tf + r), **ame)
    c("congé inf. gauche", (-xi, yb + tf + r), 0.0)
    s("semelle inf. int. gauche", (-xi, yb + tf), (-b / 2, yb + tf))
    s("bout inf. gauche", (-b / 2, yb + tf), (-b / 2, yb))
    t, prod = CF._paroi_profil(rec["nom"])
    return out, {"tB": float(t), "produit_B": prod}


def placer(nom: str, d: Dict) -> Dict:
    """Les dimensions ``d`` d'un plat, PLACÉES par « e » et « dy » s'ils y sont (voir ``E_DEFAUT``) : x_v, y_c (le C) ou xc,
    yc (un plat) en sont déduits ; une autre tuile, ou des dimensions sans « e », sont rendues telles quelles."""
    if nom not in PLATS or d.get("e") is None:
        return d
    e, dy = float(d["e"]), float(d.get("dy") or 0.0)
    if nom in ("c_gauche", "c_droit"):
        lmax = max(float(d["l_haut"]), float(d["l_bas"]))
        d["x_v"] = e + lmax if nom == "c_gauche" else -(e + lmax)
        d["y_c"] = -dy
    else:
        d["xc"], d["yc"] = e + float(d["b"]) / 2.0, -dy
    return d


# ------------------------------------------------------------------ l'entrée
def prereglage(nom: str, dims: Optional[Dict] = None, etat: Optional[List[Dict]] = None) -> Dict:
    """Les paramètres C8 d'une tuile : {"elements", "prereglage": {"nom", "dims"}} (+ l'épaisseur et le produit de la pièce
    rapportée d'un tube ou d'un profilé, lus au catalogue). ``etat`` : les éléments d'avant — l'état de chaque bord de même
    ``id`` est gardé (``regenerer``). Une tuile inconnue ou un profilé inconnu : ValueError."""
    if nom not in TUILES:
        raise ValueError(f"préréglage inconnu « {nom} » ({', '.join(TUILES)})")
    d = placer(nom, dict(DIMS[nom], **(dims or {})))
    extra: Dict = {}
    if nom in ("ligne", "paralleles", "rectangle"):
        els = _plat(d, SOUDES[nom])
    elif nom in ("c_gauche", "c_droit"):
        els = _c(d, "gauche" if nom == "c_gauche" else "droite")
    elif nom == "tube":
        els, extra = _tube(d)
    else:
        els, extra = _profil(d)
    if etat:
        avant = {el.get("id"): el for el in etat if el.get("id")}
        garder = ETAT_BORD if nom in PLATS else ETAT_BORD_TUBE
        for el in els:
            vieux = avant.get(el["id"])
            if vieux:
                el.update({k: copy.deepcopy(vieux[k]) for k in garder if k in vieux})
    for el in els:
        if el.get("portion") and el.get("type") == "segment":
            porter(el)
    return dict({"elements": els, "prereglage": {"nom": nom, "dims": d}}, **extra)


def porter(el: Dict) -> None:
    """(04/12/2026, l'écran « phrase » : « une arête de 100 mm dont 40 sont soudés ») un bord soudé sur une PARTIE seulement :
    ``portion`` = {"longueur" (mm), "debut" (mm depuis le premier bout de l'arête ; absent : centrée)} — l'élément devient
    la partie soudée (le calcul ne voit qu'elle), l'arête entière est gardée (``arete``) pour le dessin. Une arête devenue
    plus courte que sa partie est soudée entière, et la longueur gardée est celle qui est déposée (24/12/2026)."""
    po = el["portion"]
    a = el.get("arete") or {k: el[k] for k in ("x1", "y1", "x2", "y2")}
    dx, dy = a["x2"] - a["x1"], a["y2"] - a["y1"]
    Lb = math.hypot(dx, dy)
    if Lb <= 0:
        return
    L = min(max(float(po.get("longueur") or Lb), 0.0), Lb)
    s0 = po.get("debut")
    s0 = (Lb - L) / 2.0 if s0 is None else min(max(float(s0), 0.0), Lb - L)
    ux, uy = dx / Lb, dy / Lb
    el["arete"] = dict(a)
    po["longueur"] = L
    el.update({"x1": a["x1"] + ux * s0, "y1": a["y1"] + uy * s0, "x2": a["x1"] + ux * (s0 + L), "y2": a["y1"] + uy * (s0 + L)})
    po["debut_effectif"] = s0


def regenerer(params: Dict, dims: Dict) -> Dict:
    """La même tuile aux dimensions ``dims`` (complétées par les précédentes) : les bords refaits, l'état de chacun gardé."""
    pr = params.get("prereglage") or {}
    if not pr.get("nom"):
        raise ValueError("régénérer : ces cordons ne viennent pas d'un préréglage")
    return prereglage(pr["nom"], dict(pr.get("dims") or {}, **dims), params.get("elements"))


def bords(params: Dict) -> List[Dict]:
    """Les bords candidats d'un préréglage : [{"index", "id", "nom", "soude"}] (un bord par élément)."""
    return [{"index": i, "id": el.get("id", ""), "nom": el.get("nom", ""), "soude": el.get("actif", True) is not False}
            for i, el in enumerate(params.get("elements") or [])]


def appliquer(cas: Dict, nom: str, dims: Optional[Dict] = None) -> Dict:
    """Le cas C8 de la tuile ``nom`` qui GARDE la charge du cas (le torseur du joint, au même point R, ou en G) et sa
    méthode. Un cas dont la géométrie est refusée garde ses efforts tels quels s'il est déjà en C8, sinon aucun."""
    try:
        eff, ref = efforts_c8(cas)
    except (ValueError, KeyError):
        eff = dict(cas.get("efforts") or {}) if cas.get("config") == "C8" else {k: 0.0 for k in ("N", "Vx", "Vy", "Mx", "My", "Mz")}
        ref = {k: (cas.get("params") or {}).get(k, 0.0) for k in ("xR", "yR", "zR")}
    params = dict(prereglage(nom, dims), **ref)
    for k in ("nuance_A", "nuance_B", "tA"):
        if (cas.get("params") or {}).get(k):
            params.setdefault(k, cas["params"][k])
    out = {"nom": cas.get("nom", ""), "config": "C8", "params": params, "efforts": eff, "methode": copy.deepcopy(cas["methode"])}
    for k in ("referentiel",):
        if k in cas:
            out[k] = copy.deepcopy(cas[k])
    return out
