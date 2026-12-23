# -*- coding: utf-8 -*-
"""LES MODULES PLASTIQUES d'une section d'acier HOMOGÈNE et leurs AXES D'ÉGALES AIRES, par découpage EXACT de la
frontière finale (rdm/geometrie_frontiere.py) par une droite, et dichotomie.

    Wpl,y = ∫ |z − z_pl| dA, la droite horizontale z = z_pl partageant l'aire en deux moitiés ;
    Wpl,z = ∫ |y − y_pl| dA, la droite verticale y = y_pl.

L'AIRE ET LE MOMENT AU-DESSUS d'une droite z = c : les morceaux de la frontière situés au-dessus (segments et arcs coupés
exactement, rdm/geometrie_plane.morceaux_au_dessus), intégrés avec les formes « en dz » de Green (A = ∮ y dz,
Qz = ∮ y·z dz) — la fermeture le long de la droite n'y compte pas. Chaque pas de la dichotomie ne recoupe que la
frontière finale : le modèle n'est pas réévalué. La droite verticale se traite par l'échange y ↔ z.

Un PALIER (aucune matière entre deux niveaux, l'aire au-dessus y vaut exactement la moitié) : tout axe du palier donne
le même Wpl ; le milieu du palier est rendu, avec ses bornes.
"""
from typing import Dict, Sequence

from acier.ecriture import repete  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import geometrie_plane as GP

PAS_MAX = 200                # dichotomies au plus (une soixantaine suffit pour atteindre la précision des doubles)


def _transition(predicat, lo: float, hi: float) -> float:
    """Le point où ``predicat`` (vrai en bas, faux en haut) bascule, par dichotomie jusqu'au bit."""
    for _ in range(PAS_MAX):
        m = 0.5 * (lo + hi)
        if not lo < m < hi:
            break
        if predicat(m):
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def axe_egales_aires(aretes: Sequence, axe: str = "y") -> Dict:
    """L'axe d'égales aires et le module plastique pour la flexion autour de ``axe`` : « y » (droite horizontale
    z = c) ou « z » (droite verticale y = c). Rend {"Wpl", "axe" (c, mm), "A_dessus", "A_dessous", "S_dessus",
    "S_dessous" (moments statiques des deux moitiés par rapport à l'axe, positifs), "palier" ([c1, c2] ou None)} ;
    pour l'axe « z », « dessus » est le côté y > c (à droite)."""
    if axe == "z":
        pieces = [e.echanger().inverse() for e in aretes]          # y ↔ z, la matière remise à gauche
    elif axe == "y":
        pieces = list(aretes)
    else:
        raise ValueError(f"axe inconnu : {repete(axe)}")
    b = GP.boite(pieces)
    o = (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]))
    A, Qtot = GP.integrales_dz(pieces, o)
    taille = max(b[1] - b[0], b[3] - b[2])

    def dessus(c):
        return GP.integrales_dz(GP.morceaux_au_dessus(pieces, c), o)

    moitie = 0.5 * A
    c = _transition(lambda x: dessus(x)[0] > moitie, b[2], b[3])
    palier = None
    d = 1e-6 * taille
    eps = 1e-12 * A
    if abs(dessus(c - d)[0] - moitie) <= eps or abs(dessus(c + d)[0] - moitie) <= eps:
        c1 = _transition(lambda x: dessus(x)[0] > moitie + eps, b[2], b[3])
        c2 = _transition(lambda x: dessus(x)[0] >= moitie - eps, b[2], b[3])
        if c2 - c1 > d:
            palier = [c1, c2]
            c = 0.5 * (c1 + c2)
    a_h, q_h = dessus(c)
    s_h = q_h - (c - o[1]) * a_h
    a_b, q_b = A - a_h, Qtot - q_h
    s_b = (c - o[1]) * a_b - q_b
    return {"Wpl": s_h + s_b, "axe": c, "A_dessus": a_h, "A_dessous": a_b, "S_dessus": s_h, "S_dessous": s_b, "palier": palier,
            "ecart_moities": a_h - a_b}


def modules_plastiques(aretes: Sequence) -> Dict:
    """Wpl,y (axe horizontal z_pl) et Wpl,z (axe vertical y_pl), mm³ et mm, avec le détail de chaque axe."""
    y = axe_egales_aires(aretes, "y")
    z = axe_egales_aires(aretes, "z")
    return {"Wpl_y": y["Wpl"], "z_pl": y["axe"], "Wpl_z": z["Wpl"], "y_pl": z["axe"], "plastique_y": y, "plastique_z": z,
            "methode_plastique": "axe d'égales aires par dichotomie sur la frontière exacte découpée par une droite "
                                 "(segments et arcs coupés exactement) ; acier homogène"}

