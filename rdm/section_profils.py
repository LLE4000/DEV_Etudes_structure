# -*- coding: utf-8 -*-
"""LES PROFILÉS DU CATALOGUE en contours EXACTS : segments et ARCS (congés, arrondis de bout d'aile, coins des creux,
cercles des tubes), reconstruits à partir des COTES du catalogue — et non de ses polygones (36 segments par congé, cercle
de 180 côtés « à aire égale »).

La source des cotes est le catalogue livré, ``acier/donnees/profiles.json`` (lu ici directement : acier/profiles charge
numpy, que le chemin de calcul du navigateur n'a pas). La CONSTRUCTION de chaque famille reprend celle de
acier/profiles/geometrie.py (contour_I, contour_I_conique, contour_U, contour_U_conique, contour_L,
contours_creux_rect, contours_creux_rond, arrondir, rayons_creux) et de acier/profiles/familles.py (forme de chaque famille,
pente et point de mesure de t_f des UPN) : ce sont des COPIES TENUES — tests/test_rdm_section_libre.py vérifie que chaque
point du polygone du catalogue est sur le contour exact, et que les tables ci-dessous sont celles de familles.py.

Repère : celui du catalogue, recentré sur le centre de la boîte du profilé (comme rdm/sections.profil) : le point de
référence d'un profilé est le centre de son rectangle enveloppe.
"""
import json
import math
import os
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from . import geometrie_plane as GP

CHEMIN_CATALOGUE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "acier", "donnees", "profiles.json")

# copie tenue de acier/profiles/familles.py (FAMILLES[...]["forme"] et ["norme_creux"]) — tests/test_rdm_section_libre.py
FORME_FAMILLE = {
    "IPE": "I", "IPE A": "I", "IPE O": "I", "HEA": "I", "HEB": "I", "HEM": "I", "HEAA": "I", "HL": "I", "HD": "I", "HP": "I",
    "IPN": "I_conique", "UPE": "U", "UPN": "U_conique", "L": "L", "LI": "L",
    "CHS": "creux_rond", "CHS-F": "creux_rond", "SHS": "creux_rect", "RHS": "creux_rect", "SHS-F": "creux_rect", "RHS-F": "creux_rect",
}
NORME_CREUX = {"SHS": "EN 10210", "RHS": "EN 10210", "SHS-F": "EN 10219", "RHS-F": "EN 10219"}
# copies tenues de acier/profiles/geometrie.py
PENTE_IPN = 0.14            # DIN 1025-1 : semelles des IPN, t_f mesurée à b/4 de l'âme
PENTE_UPN = 0.08            # DIN 1026-1 : UPN, h ≤ 300 mm
PENTE_UPN_GRAND = 0.05      # UPN 320 à 400


class ErreurProfil(ValueError):
    """Un profilé inconnu du catalogue, ou d'une famille sans construction."""


@lru_cache(maxsize=1)
def _catalogue() -> Dict[str, Dict]:
    with open(CHEMIN_CATALOGUE, "r", encoding="utf-8") as fh:
        return {p["nom"]: p for p in json.load(fh)["profils"]}


def fiche(nom: str) -> Dict:
    """L'enregistrement du catalogue (cotes en mm, propriétés en unités de catalogue : cm², cm⁴…)."""
    p = _catalogue().get(nom) if isinstance(nom, str) else None       # (un nom non textuel : inconnu, pas une erreur Python)
    if p is None:
        raise ErreurProfil(f"profilé inconnu du catalogue : « {nom} »")
    return p


def rayons_creux(t: float, norme: str) -> Tuple[float, float]:
    """Rayons extérieur et intérieur des coins d'un creux rectangulaire : EN 10210-2, 1,5·t et 1,0·t ; EN 10219-2,
    r_ext = 2·t (t ≤ 6), 2,5·t (t ≤ 10), 3·t, et r_int = r_ext − t."""
    if norme == "EN 10210":
        return 1.5 * t, 1.0 * t
    re = 2.0 * t if t <= 6.0 else (2.5 * t if t <= 10.0 else 3.0 * t)
    return re, re - t


# ================================================================================================ arrondir exactement
def arrondir(points: Sequence[GP.Point], rayons: Sequence[float]) -> List:
    """Le contour fermé dont chaque sommet de rayon > 0 devient un ARC tangent aux deux côtés qui s'y rencontrent
    (congé rentrant ou arrondi sortant : même construction que geometrie.arrondir, sans discrétisation)."""
    m = len(points)
    coins = []                                          # (point d'entrée, arc ou None, point de sortie)
    for i, p in enumerate(points):
        r = float(rayons[i]) if i < len(rayons) else 0.0
        if r <= 0.0:
            coins.append((p, None, p))
            continue
        q0, q1 = points[i - 1], points[(i + 1) % m]
        u = (p[0] - q0[0], p[1] - q0[1])
        v = (q1[0] - p[0], q1[1] - p[1])
        nu, nv = math.hypot(*u), math.hypot(*v)
        u, v = (u[0] / nu, u[1] / nu), (v[0] / nv, v[1] / nv)
        phi = math.acos(max(-1.0, min(1.0, -u[0] * v[0] - u[1] * v[1])))     # angle intérieur entre les deux côtés
        if phi < 1e-9 or abs(phi - math.pi) < 1e-9:
            coins.append((p, None, p))
            continue
        d = r / math.tan(phi / 2.0)
        bis = (v[0] - u[0], v[1] - u[1])
        nb = math.hypot(*bis)
        c = (p[0] + bis[0] / nb * r / math.sin(phi / 2.0), p[1] + bis[1] / nb * r / math.sin(phi / 2.0))
        t1 = (p[0] - u[0] * d, p[1] - u[1] * d)
        t2 = (p[0] + v[0] * d, p[1] + v[1] * d)
        a1 = math.atan2(t1[1] - c[1], t1[0] - c[0])
        a2 = math.atan2(t2[1] - c[1], t2[0] - c[0])
        da = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
        coins.append((t1, GP.Arc(c, r, a1, da, t1, t2), t2))
    aretes = []
    for i, (_, arc, sortie) in enumerate(coins):
        if arc is not None:
            aretes.append(arc)
        entree = coins[(i + 1) % m][0]
        if math.hypot(entree[0] - sortie[0], entree[1] - sortie[1]) > 0.0:
            aretes.append(GP.Segment(sortie, entree))
    return aretes


def _rectangle(b: float, h: float, r: float) -> List:
    return arrondir([(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)], [r, r, r, r])


def _retourner(aretes: Sequence) -> List:
    return [e.inverse() for e in reversed(aretes)]


def _corniere_mince(h: float, b: float, t: float, r1: float, r2: float) -> List:
    """Une cornière dont l'arrondi r2 dépasse l'épaisseur (L 45×45×3, 65×65×4, 75×75×4, 90×90×5) : l'arc du bout de chaque aile
    s'arrête à la face extérieure. (24/12/2026) Avant, il la traversait et revenait : une boucle de r2 − t = 0,5 mm hors de la
    cornière, une boîte de 45,5 mm pour 45, les modules du côté du talon 2 à 4 % trop petits, et la note « à signaler au bureau »."""
    a = math.asin((r2 - t) / r2)                         # l'arc part de la face extérieure, à cet angle au-dessus de son centre
    y, z, quart = b - r2 + r2 * math.cos(a), h - r2 + r2 * math.cos(a), math.pi / 2.0
    bout, haut = GP.Arc((b - r2, t - r2), r2, a, quart - a, (y, 0.0), (b - r2, t)), GP.Arc((t - r2, h - r2), r2, 0.0, quart - a, (t, h - r2), (0.0, z))
    conge = GP.Arc((t + r1, t + r1), r1, -quart, -quart, (t + r1, t), (t, t + r1))
    return [GP.Segment((0.0, 0.0), bout.a), bout, GP.Segment(bout.b, conge.a), conge, GP.Segment(conge.b, haut.a), haut, GP.Segment(haut.b, (0.0, 0.0))]


def contours_famille(famille: str, d: Dict[str, float]) -> List[List]:
    """Les contours exacts d'un profilé (repère de geometrie.py) : extérieur trigonométrique, trous horaires."""
    forme = FORME_FAMILLE.get(famille)
    if forme == "I":
        h, b, tw, tf, r = d["h"], d["b"], d["tw"], d["tf"], d.get("r", 0.0)
        pts = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -h / 2 + tf), (tw / 2, -h / 2 + tf), (tw / 2, h / 2 - tf), (b / 2, h / 2 - tf),
               (b / 2, h / 2), (-b / 2, h / 2), (-b / 2, h / 2 - tf), (-tw / 2, h / 2 - tf), (-tw / 2, -h / 2 + tf), (-b / 2, -h / 2 + tf)]
        return [arrondir(pts, [0, 0, 0, r, r, 0, 0, 0, 0, r, r, 0])]
    if forme == "I_conique":
        h, b, tw, tf, r1, r2 = d["h"], d["b"], d["tw"], d["tf"], d["r1"], d["r2"]
        e_bout, e_ame = tf - PENTE_IPN * (b / 4), tf + PENTE_IPN * (b / 4 - tw / 2)
        pts = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -h / 2 + e_bout), (tw / 2, -h / 2 + e_ame), (tw / 2, h / 2 - e_ame),
               (b / 2, h / 2 - e_bout), (b / 2, h / 2), (-b / 2, h / 2), (-b / 2, h / 2 - e_bout), (-tw / 2, h / 2 - e_ame),
               (-tw / 2, -h / 2 + e_ame), (-b / 2, -h / 2 + e_bout)]
        return [arrondir(pts, [0, 0, r2, r1, r1, r2, 0, 0, r2, r1, r1, r2])]
    if forme == "U":
        h, b, tw, tf, r = d["h"], d["b"], d["tw"], d["tf"], d.get("r", 0.0)
        pts = [(0.0, -h / 2), (b, -h / 2), (b, -h / 2 + tf), (tw, -h / 2 + tf), (tw, h / 2 - tf), (b, h / 2 - tf), (b, h / 2), (0.0, h / 2)]
        return [arrondir(pts, [0, 0, 0, r, r, 0, 0, 0])]
    if forme == "U_conique":
        h, b, tw, tf, r1, r2 = d["h"], d["b"], d["tw"], d["tf"], d["r1"], d["r2"]
        pente = PENTE_UPN if h <= 300.0 else PENTE_UPN_GRAND
        u = b / 2.0 if h <= 300.0 else (b - tw) / 2.0
        e_bout, e_ame = tf - pente * u, tf + pente * (b - tw - u)
        pts = [(0.0, -h / 2), (b, -h / 2), (b, -h / 2 + e_bout), (tw, -h / 2 + e_ame), (tw, h / 2 - e_ame), (b, h / 2 - e_bout),
               (b, h / 2), (0.0, h / 2)]
        return [arrondir(pts, [0, 0, r2, r1, r1, r2, 0, 0])]
    if forme == "L":
        h, b, t, r1, r2 = d["h"], d["b"], d["t"], d.get("r1", 0.0), d.get("r2", 0.0)
        if r2 > t:
            return [_corniere_mince(h, b, t, r1, r2)]
        return [arrondir([(0.0, 0.0), (b, 0.0), (b, t), (t, t), (t, h), (0.0, h)], [0, 0, r2, r1, r2, 0])]
    if forme == "creux_rond":
        R = d["d"] / 2.0
        return [GP.cercle((0.0, 0.0), R, 1), GP.cercle((0.0, 0.0), R - d["t"], -1)]
    if forme == "creux_rect":
        re, ri = rayons_creux(d["t"], NORME_CREUX[famille])
        return [_rectangle(d["b"], d["h"], re), _retourner(_rectangle(d["b"] - 2 * d["t"], d["h"] - 2 * d["t"], ri))]
    raise ErreurProfil(f"famille sans construction : « {famille} »")


def contours(nom: str) -> Tuple[List[List], Dict]:
    """Les contours exacts d'un profilé du catalogue, recentrés sur le centre de leur boîte, et sa fiche."""
    p = fiche(nom)
    cs = contours_famille(p["famille"], {k: float(v) for k, v in p["dims"].items()})
    b = GP.boite([e for c in cs for e in c])
    centre = GP.Placement(-(b[0] + b[1]) / 2.0, -(b[2] + b[3]) / 2.0)
    return [[e.placer(centre) for e in c] for c in cs], p
