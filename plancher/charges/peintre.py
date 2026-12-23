# -*- coding: utf-8 -*-
"""Peintre du SVG des dessins (plan, coupe, balayage) sur un canevas
reportlab : la note PDF montre LE MÊME dessin que l'écran, sans seconde
implémentation (R2 — source unique).

Le peintre lui-même est partagé par toutes les notes (``ndc_pdf/svg.py``) ;
ce module ne garde que ce qui est propre au plancher : ses motifs de
hachures (``fill="url(#chp_hc)"`` et ``url(#chp_hs)``) peints en aplats
clairs, comme dans les notes publiées, et les noms que l'écran et les tests
importent ici (``Mat``, ``transformation``, ``peindre_svg``,
``largeur_texte``, ``POLICE``).
"""
from typing import Optional

from ndc_pdf.svg import Mat, transformation, largeur_texte, POLICE, POLICE_GRAS  # noqa: F401
from ndc_pdf.svg import _bbox_svg as boite_svg
from ndc_pdf.svg import peindre_svg as _peindre_svg

MOTIFS = {"url(#chp_hc)": "#D7DBE1", "url(#chp_hs)": "#E8DDF8"}     # hachures du plan : aplats clairs


def peindre_svg(c, svg: str, x: float, y: float, w: float, h: float, marge: float = 2.0,
                police: str = POLICE, police_gras: str = POLICE_GRAS, motifs: Optional[dict] = None) -> float:
    """Peint ``svg`` dans le rectangle ``(x, y, w, h)`` du canevas, à l'échelle,
    centré ; rend l'échelle (points par unité SVG). Les motifs du plancher
    sont des aplats clairs."""
    return _peindre_svg(c, svg, x, y, w, h, marge, police, police_gras, {**MOTIFS, **(motifs or {})})


TEXTE_DESSIN = 6.1           # pt : aucun texte des dessins ne s'imprime plus petit (lot DH, étape 5, E2 ; avant, 2,7 pt au balayage)


def a_la_taille(composer, w: float, h: float, marge: float = 2.0) -> str:
    """Le dessin de ``composer(t)`` — ``t`` : la taille, en unités du dessin, sous laquelle aucun de ses textes ne descend —
    dont les textes s'impriment à ``TEXTE_DESSIN`` pt au moins dans la place ``w`` × ``h``. Sa boîte peut grandir avec ses
    textes : la taille se reprend une fois sur la boîte obtenue."""
    svg = composer(0.0)
    for _ in range(3):
        _x, _y, vw, vh = boite_svg(svg)
        svg, avant = composer(TEXTE_DESSIN / min((w - 2 * marge) / vw, (h - 2 * marge) / vh)), (vw, vh)
        if boite_svg(svg)[2:] == avant:
            break
    return svg
