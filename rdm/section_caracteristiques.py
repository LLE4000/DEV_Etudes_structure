# -*- coding: utf-8 -*-
"""LES CARACTÉRISTIQUES d'une section, tirées de sa FRONTIÈRE EXACTE (segments et arcs, matière à gauche — produite
par rdm/geometrie_frontiere.py) : aire, centre géométrique, inerties, axes principaux, rayons de giration, moment
polaire, masse et poids linéiques ; puis les FIBRES EXTRÊMES et les modules élastiques.

CONVENTIONS (celles de l'écran actuel) : y horizontal vers la droite, z vertical vers le haut.
  Iy = ∫(z − zG)² dA  (flexion autour de y : fibres haute et basse) ;
  Iz = ∫(y − yG)² dA  (flexion autour de z : fibres droite et gauche) ;
  Iyz = ∫(y − yG)(z − zG) dA  (``CONVENTION_IYZ``) ;
  axe principal 1 (I1, le plus grand) à l'angle α de y, sens trigonométrique : α = ½·atan2(−2·Iyz ; Iy − Iz) ;
  I1,2 = (Iy + Iz)/2 ± √(((Iy − Iz)/2)² + Iyz²) ; axe 2 perpendiculaire ; Ip,G = Iy + Iz = I1 + I2.
Unités : mm, mm², mm⁴, mm³ ; masse en kg/m (A·ρ), poids en kN/m (A·ρ·g).

MÉTHODE : les intégrales de Green exactes (rdm/geometrie_plane.py) en DEUX passages — l'aire et les moments statiques
rapportés au centre de la boîte donnent G ; les moments d'inertie sont ensuite intégrés directement autour de G (aucun
transport de Huygens à grands nombres qui se retranchent).

FIBRES : le point de la frontière finale le plus éloigné dans chaque direction — extrémités des arêtes et point extrême
d'un arc quand il est dans sa plage. Une fibre enlevée par un trou ou une coupe n'existe plus : celle qui reste est
trouvée. Chaque fibre rend son point (celui qui est le plus près de l'aplomb de G quand plusieurs l'atteignent), sa
distance v à G et le module W = I/v.
"""
import math
from typing import Dict, List, Sequence

from . import geometrie_plane as GP

CONVENTION_IYZ = ("Iyz = ∫(y − yG)·(z − zG) dA, y vers la droite, z vers le haut : positif quand la matière est surtout dans "
                  "les quadrants (+y ; +z) et (−y ; −z) autour de G")
CONVENTION_ALPHA = "α : angle de l'axe principal 1 (I1, le plus grand) depuis y, sens trigonométrique ; α = ½·atan2(−2·Iyz ; Iy − Iz)"
# deux inerties principales qui diffèrent de moins de SEUIL_ISOTROPE × leur moyenne : la section est isotrope (tout axe
# passant par G est principal ; α = 0 est retenu)
SEUIL_ISOTROPE = 1e-9
# un Iyz sous SEUIL_IYZ × (Iy + Iz) est un reste d'arrondi (section symétrique) : les axes principaux sont y et z, α vaut
# 0 ou +90° — jamais −90° au gré du signe de ce reste, qui échangerait les fibres « 1+ » et « 1- », « 2+ » et « 2- »
# (relevé par tests/test_rdm_section_recette.py : les trois membrures mises à l'échelle 10⁻³ rendaient W_el,2+ = 166,77
# au lieu de 79,97 cm³ ; 04/12/2026)
SEUIL_IYZ = 1e-12


def _centre_boite(b) -> GP.Point:
    return (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]))


def proprietes(aretes: Sequence, rho: float = 7850.0, g: float = 9.81) -> Dict:
    """Aire, G, inerties, axes principaux, rayons, Ip,G, masse et poids (voir l'en-tête) d'une frontière fermée."""
    b = GP.boite(aretes)
    o = _centre_boite(b)
    A, Qy, Qz, _, _, _ = GP.integrales(aretes, o)
    if not A > 0.0:
        raise ValueError("aire nulle ou négative")
    yG, zG = o[0] + Qy / A, o[1] + Qz / A
    A2, _, _, Jyy, Jzz, Jyz = GP.integrales(aretes, (yG, zG))
    Iy, Iz, Iyz = Jzz, Jyy, Jyz
    R = math.hypot((Iy - Iz) / 2.0, Iyz)
    moy = (Iy + Iz) / 2.0
    isotrope = R <= SEUIL_ISOTROPE * moy
    if isotrope:
        alpha = 0.0
    elif abs(Iyz) <= SEUIL_IYZ * (Iy + Iz):
        alpha = 0.0 if Iy >= Iz else 0.5 * math.pi
    else:
        alpha = 0.5 * math.atan2(-2.0 * Iyz, Iy - Iz)
    I1, I2 = (moy, moy) if isotrope else (moy + R, moy - R)
    return {"A": A, "yG": yG, "zG": zG, "Iy": Iy, "Iz": Iz, "Iyz": Iyz, "convention_Iyz": CONVENTION_IYZ,
            "I1": I1, "I2": I2, "alpha": alpha, "alpha_deg": math.degrees(alpha), "convention_alpha": CONVENTION_ALPHA,
            "isotrope": isotrope, "Ip": Iy + Iz,
            "iy": math.sqrt(Iy / A), "iz": math.sqrt(Iz / A), "i1": math.sqrt(I1 / A), "i2": math.sqrt(max(I2, 0.0) / A),
            "rho": rho, "g": g, "masse": A * 1e-6 * rho, "poids": A * 1e-6 * rho * g / 1000.0,
            "boite": list(b), "ecart_aire_deux_passages": A2 - A}


def _fibre(aretes: Sequence, u: GP.Point, G: GP.Point, inertie: float, nom_inertie: str, tol: float) -> Dict:
    """La fibre extrême dans la direction u (unitaire) : point, distance v à G (le long de u), module I/v."""
    m, pts = GP.extremum(aretes, u[0], u[1], tol)
    v = m - (u[0] * G[0] + u[1] * G[1])
    # parmi les points qui l'atteignent, celui le plus près de l'aplomb de G (le long de la fibre)
    perp = (-u[1], u[0])
    pg = perp[0] * G[0] + perp[1] * G[1]
    point = min(pts, key=lambda p: abs(perp[0] * p[0] + perp[1] * p[1] - pg))
    return {"direction": list(u), "point": list(point), "points": [list(p) for p in pts], "v": v,
            "inertie": nom_inertie, "W": inertie / v if v > 0.0 else None}


def fibres(aretes: Sequence, car: Dict, tol: float) -> Dict:
    """Les fibres extrêmes et les modules élastiques : haut, bas (Iy), droite, gauche (Iz), et selon les axes principaux
    — « 1+ », « 1- » le long de l'axe 2 (flexion autour de l'axe 1, I1), « 2+ », « 2- » le long de l'axe 1 (I2)."""
    G = (car["yG"], car["zG"])
    ca, sa = math.cos(car["alpha"]), math.sin(car["alpha"])
    dirs = {"haut": ((0.0, 1.0), car["Iy"], "Iy"), "bas": ((0.0, -1.0), car["Iy"], "Iy"),
            "droite": ((1.0, 0.0), car["Iz"], "Iz"), "gauche": ((-1.0, 0.0), car["Iz"], "Iz"),
            "1+": ((-sa, ca), car["I1"], "I1"), "1-": ((sa, -ca), car["I1"], "I1"),
            "2+": ((ca, sa), car["I2"], "I2"), "2-": ((-ca, -sa), car["I2"], "I2")}
    return {k: _fibre(aretes, u, G, I, nom, tol) for k, (u, I, nom) in dirs.items()}


def modules_elastiques(fib: Dict) -> Dict:
    """Wel aux quatre côtés et aux axes principaux (le minimum de chaque paire), mm³."""
    w = {k: f["W"] for k, f in fib.items()}
    out = {"Wel_y_haut": w["haut"], "Wel_y_bas": w["bas"], "Wel_z_droite": w["droite"], "Wel_z_gauche": w["gauche"],
           "Wel_1_pos": w["1+"], "Wel_1_neg": w["1-"], "Wel_2_pos": w["2+"], "Wel_2_neg": w["2-"]}
    for cle, (a, b) in (("Wel_y", ("haut", "bas")), ("Wel_z", ("droite", "gauche")), ("Wel_1", ("1+", "1-")), ("Wel_2", ("2+", "2-"))):
        vals = [w[a], w[b]]
        out[cle] = min(x for x in vals if x is not None) if any(x is not None for x in vals) else None
    return out


def caracteristiques(aretes: Sequence, rho: float = 7850.0, g: float = 9.81, tol: float = 0.0) -> Dict:
    """Propriétés, fibres et modules élastiques d'une frontière fermée."""
    car = proprietes(aretes, rho, g)
    fib = fibres(aretes, car, tol)
    car["fibres"] = fib
    car.update(modules_elastiques(fib))
    return car


def contributions(aretes: Sequence, origine: GP.Point) -> List[Dict]:
    """Ce que chaque arête apporte aux intégrales (rapportées à ``origine``) : de quoi refaire l'intégration à la main."""
    return [dict(zip(GP.MOMENTS, e.integrales(origine[0], origine[1])), arete=GP.vers_dict(e)) for e in aretes]
