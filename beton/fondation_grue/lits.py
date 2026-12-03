# -*- coding: utf-8 -*-
"""Fondations de grues — les LITS DE BARRES tels que le plan les dessine (audit du 28/11/2026, FG-04 et FG-05).

Le classeur prend toutes les barres inférieures d'une pièce dans UN lit : d = h − c − Ø étrier − max(Ø₁ ; Ø₂)/2
(cellules G126 et G172). Rien ici ne change ce calcul : ce fichier dit seulement, hors classeur,

- la place qu'un lit de barres occupe dans la largeur (le contrôle du site « barres dans la largeur ») ;
- où tombe le centre de gravité des aciers tendus quand le second groupe part en 2ᵉ lit, comme les deux exports
  le dessinent (``export.modeles_rbar``, ``ouvrage._faces`` : « basSuivants ») — l'écart E17 de ``ecarts.py``.

L'espacement libre minimal entre deux barres est celui de l'EN 1992-1-1 § 8.2(2), max(k₁·Ø ; d_g + k₂ ; 20 mm), pris à
sa SOURCE UNIQUE (``beton.poutre.dispositions.s_min``), avec le plus gros granulat par défaut des poutres du site
(20 mm) — la même règle et le même défaut que le module Taux d'armature (``beton/taux/geometrie.py``) : le classeur
n'a pas de granulat. Bibliothèque standard seulement.
"""
import math

from beton.poutre import dispositions as DP
from beton.poutre.entree import DEFAUTS_DETAIL

D_GRANULAT = DEFAUTS_DETAIL["dg"]      # mm : le plus gros granulat supposé (défaut des poutres du site)


def espacement_libre(d1: float, d2: float) -> float:
    """L'espacement libre minimal (mm) entre deux barres (ou deux lits) de Ø d1 et d2 (mm)."""
    return DP.s_min(d1, d2, D_GRANULAT)


def place_lit(n: int, d: float) -> float:
    """La largeur (mm) qu'occupent ``n`` barres de Ø ``d`` côte à côte, à l'espacement libre minimal."""
    return n * d + max(n - 1, 0) * espacement_libre(d, d)


def largeur_utile(b_cm: float, enrobage: float, d_etrier: float) -> float:
    """La largeur (mm) entre les nus intérieurs de l'étrier : b − 2·c − 2·Ø étrier."""
    return b_cm * 10 - 2 * enrobage - 2 * d_etrier


def aire(n: int, d: float) -> float:
    return n * math.pi * (d / 2) ** 2


def deux_lits(h_cm: float, enrobage: float, d_etrier: float, g1: dict, g2: dict) -> dict:
    """La hauteur utile des aciers inférieurs quand le groupe 1 forme le 1ᵉʳ lit (contre l'étrier) et le groupe 2 le
    2ᵉ lit, posé au-dessus à l'espacement libre minimal. Rend {"d1", "d2", "s", "dG"} en mm (dG : au centre de gravité
    des deux lits, pondéré par les sections)."""
    d1 = h_cm * 10 - enrobage - d_etrier - g1["d"] / 2
    s = espacement_libre(g1["d"], g2["d"])
    d2 = d1 - g1["d"] / 2 - s - g2["d"] / 2
    a1, a2 = aire(g1["n"], g1["d"]), aire(g2["n"], g2["d"])
    return {"d1": d1, "d2": d2, "s": s, "dG": (a1 * d1 + a2 * d2) / (a1 + a2)}
