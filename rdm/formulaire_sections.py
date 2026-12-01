# -*- coding: utf-8 -*-
"""LA FICHE « FORMULES DE SECTION » (docs/site/BIBLIOTHEQUE_AUTRES.md § 9.4) — ce que le calcul d'une section quelconque
(rdm/sections.py) écrit et évalue : les intégrales de Green d'un contour, le centre de gravité, Huygens-Steiner, les
axes principaux, les modules ; et les FORMES SIMPLES dont la formule fermée sert de contrôle.

Les formes simples sont évaluées DEUX fois : par leur formule écrite ici (rdm/formules.py) et par les intégrales de
Green du moteur sur leur contour (``formes_simples``). Un rectangle et un triangle sont des polygones : l'accord est
exact. Un rond est un polygone INSCRIT de 180 côtés : son aire est plus petite de (2π/n)²/6 ≈ 2,0·10⁻⁴ et son inertie
d'environ le double — l'écart est calculé et dit, jamais caché.
"""
import math
from typing import Dict, List

from rdm import formules as F
from rdm import sections as S

# les intégrales de Green d'un contour fermé de sommets (y_k, z_k), parcouru dans le sens trigonométrique, avec
# c_k = y_k·z_{k+1} − y_{k+1}·z_k (le sommet n + 1 est le premier) : ce que rdm/sections.integrales somme
GREEN = (
    ("A", "aire", "½·Σ c_k"),
    ("S_z", "moment statique (∫y dA)", "⅙·Σ (y_k + y_{k+1})·c_k"),
    ("S_y", "moment statique (∫z dA)", "⅙·Σ (z_k + z_{k+1})·c_k"),
    ("∫z² dA", "moment quadratique par rapport à l'axe y", "1/12·Σ (z_k² + z_k·z_{k+1} + z_{k+1}²)·c_k"),
    ("∫y² dA", "moment quadratique par rapport à l'axe z", "1/12·Σ (y_k² + y_k·y_{k+1} + y_{k+1}²)·c_k"),
    ("∫yz dA", "produit", "1/24·Σ (y_k·z_{k+1} + 2·y_k·z_k + 2·y_{k+1}·z_{k+1} + y_{k+1}·z_k)·c_k"),
)
# (forme, données en mm, grandeurs : symbole, formule, ce qu'on lit au moteur)
FORMES = (
    ("Rectangle b × h", "rectangle", {"b": 220.0, "h": 12.0}, (("A", "b·h"), ("I_y", "b·h³/12"), ("I_z", "h·b³/12"))),
    ("Triangle rectangle b × h (axes par G, parallèles aux côtés)", "triangle", {"b": 60.0, "h": 90.0},
     (("A", "b·h/2"), ("I_y", "b·h³/36"), ("I_z", "h·b³/36"), ("I_yz", "−b²·h²/72"))),
    ("Disque de diamètre d", "rond", {"d": 30.0}, (("A", "π·d²/4"), ("I_y", "π·d⁴/64"))),
    ("Couronne (tube) D × d", "couronne", {"D": 100.0, "d": 80.0}, (("A", "π·(D² − d²)/4"), ("I_y", "π·(D⁴ − d⁴)/64"))),
)
N_CERCLE = S.N_CERCLE


def _elements(forme: str, d: Dict[str, float]) -> List[Dict]:
    if forme == "rectangle":
        return [S.element(S.rectangle(d["b"], d["h"]), "rectangle")]
    if forme == "triangle":
        return [S.element(S.polygone([(0.0, 0.0), (d["b"], 0.0), (0.0, d["h"])]), "triangle")]
    if forme == "rond":
        return [S.element(S.rond(d["d"]), "rond")]
    return [S.element(S.rond(d["D"]), "tube"), S.element(S.rond(d["d"]), "trou", True)]


def ecart_polygone_inscrit(n: int = N_CERCLE) -> Dict[str, float]:
    """Les écarts RELATIFS exacts d'un polygone régulier inscrit de n côtés au cercle : aire n·sin(2π/n)/(2π) − 1,
    inertie polaire n·sin(2π/n)·(2 + cos(2π/n))/(6π) − 1."""
    t = 2.0 * math.pi / n
    return {"A": n * math.sin(t) / (2.0 * math.pi) - 1.0, "I": n * math.sin(t) * (2.0 + math.cos(t)) / (6.0 * math.pi) - 1.0}


def formes_simples() -> List[Dict]:
    """Chaque forme simple : sa formule écrite, évaluée, et le moteur (Green) sur son contour — [{forme, sym, formule,
    donnees, valeur, moteur, ecart}] (écart relatif). Le produit d'inertie du triangle est celui de ses axes par G
    parallèles aux côtés (le triangle a l'angle droit en bas à gauche, ses côtés vers +y et +z : I_yz = −b²·h²/72)."""
    out = []
    for nom, forme, d, grandeurs in FORMES:
        car = S.caracteristiques(_elements(forme, d), plastique=False)
        lu = {"A": car["A"], "I_y": car["Iy"], "I_z": car["Iz"], "I_yz": car["Iyz"]}
        for sym, f in grandeurs:
            val = F.evaluer(f, d)
            out.append({"forme": nom, "sym": sym, "formule": f, "donnees": dict(d), "valeur": val, "moteur": lu[sym],
                        "ecart": (lu[sym] - val) / val if val else lu[sym]})
    return out
