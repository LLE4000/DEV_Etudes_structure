# -*- coding: utf-8 -*-
"""« PERSONNALISER » : un gabarit (C1 … C7) devient des CORDONS LIBRES (C8) qui le reproduisent EXACTEMENT — mêmes
cordons, mêmes pièces (épaisseurs, produits, nuances), mêmes repères et mêmes charges : même G, même J, mêmes taux
(10⁻⁹ près ; tests/test_soudures_mecanique.py le vérifie sur chaque gabarit). L'utilisateur part de là pour modifier un
bord, une gorge, un arc (cahier § 3, 04/12/2026).

Chaque gabarit est relu par SA règle de construction (``configurations.c1`` … ``c7``, ``jonction_T``) : un cordon droit
devient un segment (gorge, côté, retours, tronçons), un pourtour de tube un arc fermé ou une passe fermée de quatre côtés et
quatre coins (ses tronçons répartis sur toute la passe), une pénétration ou un bout à bout son type de soudure
(``libres.SOUDURES``), les deux faces d'un bout à bout leurs ``face`` distinctes (``doublons`` : deux soudures, pas un
doublon). Les efforts sont ceux du joint (le torseur ``Efforts`` du gabarit, au même point R, ou en G) ; les épaisseurs et
produits des pièces, ceux que le gabarit prend (``configurations.epaisseurs``) ; la réponse « recouvrement » du gabarit (C1 :
oui, βLw relu à chaque calcul ; les autres : non) ;
``t_min`` garde les limites de la fig. 4.1 ; ``gabarit`` garde la configuration d'origine (ses pièces, pour le dessin).

Ce qui ne se reprend pas est REFUSÉ en le nommant (ValueError) : la pleine pénétration d'un tube carré ou rectangulaire
(trois contours rentrés dont les coins dégénèrent). Bibliothèque standard seule.
"""
import copy
import math
from typing import Dict, List, Tuple

from . import configurations as CF
from . import libres as LB
from . import trace as TR
from .libres import CONTINU, _tr

Point = Tuple[float, float]


def _seg(nom: str, p1: Point, p2: Point, a: float, cote: int, retours: bool = False, troncons: Dict = None, **kw) -> Dict:
    el = {"type": "segment", "nom": nom, "x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]), "y2": float(p2[1]),
          "a": float(a), "cote": int(cote), "retours": bool(retours), "troncons": dict(troncons or CONTINU)}
    el.update(kw)
    return el


def _gauche(p1: Point, p2: Point) -> Point:
    """La normale à GAUCHE du sens p1 → p2 (e_z × e_a), unitaire — celle de ``configurations.jonction_T``."""
    dx, dy = float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])
    L = math.sqrt(dx * dx + dy * dy) or 1.0
    return (-dy / L, dx / L)


def elements_jonction_T(nom: str, p1: Point, p2: Point, t: float, jonction: str, a: float, p: float, renfort: float, deux: bool,
                        retours: bool, tr: Dict, faces: Tuple[str, str] = ("1", "2")) -> List[Dict]:
    """Les éléments des cordons du bord d'une pièce rapportée d'épaisseur t debout le long de son plan moyen p1 → p2 : la
    règle de ``configurations.jonction_T`` (cordons d'angle sur une ou deux faces ; pénétration partielle avec ou sans
    renfort ; la règle du T et la traversée en pleine pénétration ; la pleine pénétration au plan moyen)."""
    n = _gauche(p1, p2)
    f1 = ((p1[0] + n[0] * t / 2, p1[1] + n[1] * t / 2), (p2[0] + n[0] * t / 2, p2[1] + n[1] * t / 2), -1)
    f2 = ((p1[0] - n[0] * t / 2, p1[1] - n[1] * t / 2), (p2[0] - n[0] * t / 2, p2[1] - n[1] * t / 2), +1)
    nom1, nom2 = f"{nom} {faces[0]}".strip(), f"{nom} {faces[1]}".strip()
    pleine = [_seg(nom, p1, p2, t, -1, True, soudure="pleine", t=float(t))]
    if jonction == "pleine":
        return pleine
    if jonction == "partielle":
        p = float(p)
        CF.borne_penetration(nom, p, t)
        if deux and 2.0 * p >= t - 1e-9 and (t - 2.0 * p) <= min(t / 5.0, 3.0) + 1e-9:
            return pleine
        if not deux and p >= t - 1e-9:
            return pleine
        out = []
        for (q1, q2, cote), nm in ((f1, nom1), (f2, nom2)):
            if float(renfort) > 0:
                out.append(_seg(nm, q1, q2, p + float(renfort), cote, retours, tr))
            else:
                out.append(_seg(nm, q1, q2, p, cote, True, tr, soudure="partielle"))
            if not deux:
                break
        return out
    out = [_seg(nom1, f1[0], f1[1], a, f1[2], retours, tr)]
    if deux:
        out.append(_seg(nom2, f2[0], f2[1], a, f2[2], retours, tr))
    return out


# ------------------------------------------------------------------ chaque gabarit
def _c1(p: Dict) -> Tuple[List[Dict], Dict]:
    b, L, a = float(p["b"]), float(p["L_rec"]), float(p["a"])
    ret, tr = bool(p.get("retours", False)), _tr(p)
    els = []
    if p.get("lateraux", True):
        els += [_seg("latéral haut", (0, b / 2), (L, b / 2), a, -1, ret, tr), _seg("latéral bas", (0, -b / 2), (L, -b / 2), a, +1, ret, tr)]
    nf = int(p.get("frontaux", 1))
    # (``frontal`` : en travers de l'effort, il ne compte pas dans la longueur L_j du recouvrement — la règle de C1, §4.11)
    if nf >= 1:
        els.append(_seg("frontal (bout de B)", (0, -b / 2), (0, b / 2), a, -1, ret, frontal=True))
    if nf >= 2:
        els.append(_seg("frontal (bout de A)", (L, -b / 2), (L, b / 2), a, +1, ret, frontal=True))
    return els, {"recouvrement": True}


def _c2(p: Dict) -> Tuple[List[Dict], Dict]:
    return elements_jonction_T("cordon", (0.0, 0.0), (float(p["l"]), 0.0), float(p["tB"]), p.get("jonction", "angle"), float(p["a"]),
                               float(p.get("p", 6.0)), float(p.get("renfort", 0.0)), bool(p.get("deux_cordons", True)),
                               bool(p.get("retours", False)), _tr(p)), {}


def _c3(p: Dict) -> Tuple[List[Dict], Dict]:
    h = float(p["h"])
    return elements_jonction_T("cordon", (0.0, h / 2), (0.0, -h / 2), float(p["t"]), p.get("jonction", "angle"), float(p["a"]),
                               float(p.get("p", 6.0)), float(p.get("renfort", 0.0)), bool(p.get("deux_cordons", True)),
                               bool(p.get("retours", False)), _tr(p), faces=("droit", "gauche")), {}


def _c4(p: Dict) -> Tuple[List[Dict], Dict]:
    bx, by, a = float(p["bx"]), float(p["by"]), float(p["a"])
    ret, tr = bool(p.get("retours", False)), _tr(p)
    cotes = p.get("cotes", ["gauche"])
    els = [_seg(nom, p1, p2, a, cote, ret, tr) for nom, p1, p2, cote in
           (("gauche", (0, 0), (0, by), -1), ("droite", (bx, 0), (bx, by), +1), ("bas", (0, 0), (bx, 0), +1), ("haut", (0, by), (bx, by), -1))
           if nom in cotes]
    return els, {}


def _c5(p: Dict) -> Tuple[List[Dict], Dict]:
    rec = CF._profil(p["profil"])
    h, b, tw, tf, r = rec["h"], rec["b"], rec["tw"], rec["tf"], rec.get("r", rec.get("r1", 0.0))
    af, aw = float(p["a_f"]), float(p["a_w"])
    ret = bool(p.get("retours", True))
    trf, trw = _tr(p, "troncons_semelles"), _tr(p, "troncons_ame")
    jf, jw = p.get("jonction_semelles", "angle"), p.get("jonction_ame", "angle")
    pf, rf = float(p.get("p_f", 6.0)), float(p.get("renfort_f", 0.0))
    pw, rw = float(p.get("p_w", 4.0)), float(p.get("renfort_w", 0.0))
    deux = p.get("semelles", "deux faces") == "deux faces"
    x0 = tw / 2 + r
    interieurs = (("semelle sup. int. droite", (x0, h / 2 - tf), (b / 2, h / 2 - tf), +1),
                  ("semelle sup. int. gauche", (-b / 2, h / 2 - tf), (-x0, h / 2 - tf), +1),
                  ("semelle inf. int. droite", (x0, -h / 2 + tf), (b / 2, -h / 2 + tf), -1),
                  ("semelle inf. int. gauche", (-b / 2, -h / 2 + tf), (-x0, -h / 2 + tf), -1))
    tri = {"n": min(trf["n"], 1), "l": trf["l"]} if trf["n"] >= 1 else trf
    els: List[Dict] = []
    if jf == "angle":
        els += [_seg("semelle sup. ext.", (-b / 2, h / 2), (b / 2, h / 2), af, -1, ret, trf),
                _seg("semelle inf. ext.", (-b / 2, -h / 2), (b / 2, -h / 2), af, +1, ret, trf)]
        if deux:
            els += [_seg(nom, p1, p2, af, cote, ret, tri) for nom, p1, p2, cote in interieurs]
    elif jf == "partielle" and deux and not (2.0 * pf >= tf - 1e-9 and (tf - 2.0 * pf) <= min(tf / 5.0, 3.0) + 1e-9):
        for nom, y, sens in (("semelle sup.", h / 2 - tf / 2, +1), ("semelle inf.", -h / 2 + tf / 2, -1)):
            els += elements_jonction_T(nom, (-b / 2 * sens, y), (b / 2 * sens, y), tf, jf, af, pf, rf, False, ret, trf, faces=("ext.", "int."))
        for nom, p1, p2, cote in interieurs:
            els.append(_seg(nom, p1, p2, pf + rf, cote, ret, tri) if rf > 0 else _seg(nom, p1, p2, pf, cote, True, tri, soudure="partielle"))
    else:
        for nom, y, sens in (("semelle sup.", h / 2 - tf / 2, +1), ("semelle inf.", -h / 2 + tf / 2, -1)):
            els += elements_jonction_T(nom, (-b / 2 * sens, y), (b / 2 * sens, y), tf, jf, af, pf, rf, deux, ret, trf, faces=("ext.", "int."))
    if p.get("ame", True):
        d = h / 2 - tf - r
        if jw == "angle":
            els += [_seg("âme droite", (tw / 2, -d), (tw / 2, d), aw, +1, ret, trw), _seg("âme gauche", (-tw / 2, -d), (-tw / 2, d), aw, -1, ret, trw)]
        else:
            els += elements_jonction_T("âme", (0.0, d), (0.0, -d), tw, jw, aw, pw, rw, True, ret, trw, faces=("droite", "gauche"))
    return els, {}


def _c6(p: Dict) -> Tuple[List[Dict], Dict]:
    rec = CF._profil(p["profil"])
    a = float(p["a"])
    t = float(rec.get("t", 0.0) or 0.0)
    tr = _tr(p)
    jon = p.get("jonction", "angle")
    pen, renf = float(p.get("p", 4.0)), float(p.get("renfort", 0.0))
    calc = jon
    if jon == "partielle" and t > 0:
        CF.borne_penetration("pourtour", pen, t)
        if pen >= t - 1e-9:
            calc = "pleine"
    # le type de soudure du pourtour, sa gorge, et ses tronçons (une pleine pénétration n'en a pas : C6 les ignore)
    if calc == "pleine" and t > 0:
        sd, gorge, kw = "pleine", t, {"soudure": "pleine", "t": t}
    elif jon == "partielle" and t > 0:
        sd, gorge, kw = ("angle", pen + renf, {}) if renf > 0 else ("partielle", pen, {"soudure": "partielle"})
    else:
        sd, gorge, kw = "angle", a, {}
    ms = CF.contour_tube(rec)
    if len(ms) == 1 and ms[0]["type"] == "arc":
        m = ms[0]
        el = dict({"type": "arc", "nom": "pourtour", "xc": float(m["c"][0]), "yc": float(m["c"][1]), "r": float(m["r"]),
                   "ang1": math.degrees(m["t0"]), "ang2": math.degrees(m["t0"]) + 360.0, "a": float(gorge), "cote": 1,
                   "troncons": dict(tr) if sd != "pleine" else dict(CONTINU)}, **kw)
        return [el], {}
    if sd == "pleine":
        raise ValueError("Personnaliser : la pleine pénétration d'un tube carré ou rectangulaire reste dans son gabarit C6 (trois "
                         "contours rentrés dont les coins dégénèrent)")
    noms_coins = ("coin bas gauche", "coin bas droit", "coin haut droit", "coin haut gauche")
    noms_faces = ("face basse", "face droite", "face haute", "face gauche")
    els: List[Dict] = []
    k_coin = k_face = 0
    for m in ms:
        if m["type"] == "arc":
            nom = noms_coins[k_coin % 4]
            k_coin += 1
            els.append(dict({"type": "arc", "nom": nom, "xc": float(m["c"][0]), "yc": float(m["c"][1]), "r": float(m["r"]),
                             "ang1": math.degrees(m["t0"]), "ang2": math.degrees(m["t0"] + m["dt"]), "balayage": math.degrees(m["dt"]),
                             "a": float(gorge), "cote": 1, "passe": "pourtour", "troncons": dict(CONTINU)}, **kw))
        else:
            nom = noms_faces[k_face % 4]
            k_face += 1
            els.append(_seg(nom, tuple(m["p1"]), tuple(m["p2"]), gorge, 1, False, None, passe="pourtour", **kw))
    extra = {"passes": {"pourtour": {"troncons": dict(tr)}}} if tr["n"] >= 1 else {}
    return els, extra


def _c7(p: Dict) -> Tuple[List[Dict], Dict]:
    b, t = float(p["b"]), float(p["t"])
    p1, p2 = (0.0, -b / 2), (0.0, b / 2)
    pleine = [_seg("soudure bout à bout", p1, p2, t, +1, True, soudure="bout_pleine", t=t)]
    if p.get("penetration", "pleine") == "pleine":
        return pleine, {}
    pen = float(p["p"])
    deux = bool(p.get("deux_faces", True))
    CF.borne_penetration("soudure bout à bout", pen, t)
    if (deux and 2.0 * pen >= t - 1e-9) or (not deux and pen >= t - 1e-9):
        return pleine, {}
    # les deux faces d'un bout à bout : deux soudures au même tracé, des faces DISTINCTES déclarées (pas un doublon)
    els = [_seg("pénétration face 1", p1, p2, pen, +1, True, soudure="bout", face="face 1")]
    if deux:
        els.append(_seg("pénétration face 2", p1, p2, pen, +1, True, soudure="bout", face="face 2"))
    return els, {}


ELEMENTS = {"C1": _c1, "C2": _c2, "C3": _c3, "C4": _c4, "C5": _c5, "C6": _c6, "C7": _c7}


# ------------------------------------------------------------------ les efforts et les pièces
def efforts_c8(cas: Dict) -> Tuple[Dict, Dict]:
    """(efforts C8 en kN et kN·m, réglages du point R) : le torseur du JOINT du cas (``configurations.construire``), au même
    point R, ou réduit en G s'il y était saisi. Un cas dont la géométrie est refusée lève ValueError."""
    e = CF.construire(cas["config"], cas["params"], cas["efforts"])["efforts"]
    eff = {"N": e.N / 1e3, "Vx": e.Vx / 1e3, "Vy": e.Vy / 1e3, "Mx": e.Mx / 1e6, "My": e.My / 1e6, "Mz": e.Mz / 1e6}
    ref = {"xR": float(e.reference[0]), "yR": float(e.reference[1]), "zR": float(e.reference[2]), "efforts_en": "G" if e.au_centre else "R"}
    return eff, ref


def pieces_c8(cas: Dict) -> Dict:
    """Les pièces que le calcul prend du gabarit : nuances, épaisseurs et produits (A le support, B la pièce rapportée),
    l'hypothèse d'une épaisseur non saisie, la plus mince (``t_min``) et la configuration d'origine (``gabarit``)."""
    cfg, p = cas["config"], cas["params"]
    ep = CF.epaisseurs(cfg, p)
    out = {"nuance_A": p.get("nuance_A", "S235"), "nuance_B": p.get("nuance_B", "S235"),
           "gabarit": {"config": cfg, "params": copy.deepcopy(p)}}
    for k in ("A", "B"):
        if ep.get(k):
            out["t" + k], out["produit_" + k] = float(ep[k][0]), ep[k][1]
    if ep.get("hypothese"):
        out["hypothese_epaisseur"] = ep["hypothese"]
    t_min = CF.construire(cfg, p, cas["efforts"])["pieces"].get("t_min")
    if t_min:
        out["t_min"] = float(t_min)
    return out


def personnaliser(cas: Dict) -> Dict:
    """Le cas C8 qui reproduit le cas ``cas`` (un gabarit C1 … C7 ; un C8 est rendu tel quel, copié) : nouveau cas, le
    cas donné n'est pas modifié. ValueError : ce qui ne se reprend pas, nommé."""
    if cas["config"] == "C8":
        return copy.deepcopy(cas)
    if cas["config"] not in ELEMENTS:
        raise ValueError(f"Personnaliser : configuration inconnue « {cas['config']} »")
    els, extra = ELEMENTS[cas["config"]](cas["params"])
    eff, ref = efforts_c8(cas)
    # le gabarit sait s'il est un recouvrement (§4.11) : C1 oui, les autres non — comme dans son propre calcul
    params = dict({"elements": els, "recouvrement": False}, **ref, **pieces_c8(cas), **extra)
    out = {"nom": cas.get("nom", ""), "config": "C8", "params": params, "efforts": eff, "methode": copy.deepcopy(cas["methode"])}
    for k in ("referentiel", "origine"):
        if k in cas:
            out[k] = copy.deepcopy(cas[k])
    return out


def completer_recouvrement(p: Dict) -> None:
    """Une note d'avant le 24/12/2026 : le recouvrement (§4.11) y portait la longueur et la gorge du moment ({L_j, a}), et un
    gabarit personnalisé autre que C1 ne disait rien. Relue, elle porte la RÉPONSE seule : {L_j, a} est « oui » ; un C1 est
    « oui », ses frontaux marqués ; un autre gabarit « non » — sauf si un cordon y a été ajouté ou allongé depuis : la
    question se pose. Des cordons libres sans gabarit ni réponse : rien, la question se pose."""
    ancien = isinstance(p.get("recouvrement"), dict)
    if ancien:
        p["recouvrement"] = True
    g = p.get("gabarit")
    if ("recouvrement" in p and not ancien) or not isinstance(g, dict) or g.get("config") not in ELEMENTS:
        return
    try:
        origine, _ = ELEMENTS[g["config"]](g["params"])
    except (ValueError, KeyError, TypeError):
        return
    if g["config"] == "C1":
        lieux = [tuple(el[k] for k in ("x1", "y1", "x2", "y2")) for el in origine if el.get("frontal")]
        for el in p.get("elements") or []:
            if el.get("type") == "segment" and tuple(el.get(k) for k in ("x1", "y1", "x2", "y2")) in lieux:
                el["frontal"] = True
        p["recouvrement"] = True
    elif not ancien and LB.soude(p)[0] <= LB.soude({"elements": origine})[0] + 1e-6:
        p["recouvrement"] = False
