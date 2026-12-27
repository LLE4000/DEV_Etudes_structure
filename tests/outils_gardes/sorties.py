# -*- coding: utf-8 -*-
"""LES TEXTES QUI SORTENT DE LEUR FEUILLE, à la largeur PRUDENTE (``api_web.commun.largeur_ecran`` : celle qui tient encore
avec la police de secours) — la garde Python de ce que le juge des dessins mesure au pixel dans le navigateur (« hors du
dessin », site/web/outils/juge_dessins.js), pour qu'une marge corrigée reste gardée sans navigateur.

(27/12/2026, réunion de l'étape 5 : le juge au pixel n'avait été joué que sur six modules ; joué sur tous, il a trouvé des
textes dont la place se comptait sur une largeur réduite — 90 %, 92 % de la taille écrite — ou au nombre de leurs lettres.)

Ce qu'elle ne juge PAS : un texte tourné (ou sous une autre transformation qu'une translation), un texte dont la taille vient
d'une feuille de style, un texte en plusieurs morceaux placés (``tspan`` avec ``x``), la hauteur."""
import re
import xml.etree.ElementTree as ET
from typing import List, Tuple

from api_web import commun as C

_TRANSLATION = re.compile(r"^\s*translate\(\s*([-\d.eE]+)(?:[\s,]+[-\d.eE]+)?\s*\)\s*$")


def _gras(poids: str) -> bool:
    return poids in ("bold", "bolder") or (poids.isdigit() and int(poids) >= 600)


def textes_sortis(svg: str, marge: float = 0.0) -> Tuple[List[Tuple[str, str, float]], int]:
    """Dans chaque composition (chaque ``<svg>`` qui porte un ``viewBox``), les textes dont l'étendue horizontale — depuis leur
    ancre, à la largeur prudente de leur taille et de leur graisse — dépasse le cadre de plus de ``marge`` :
    ([(classe de la composition, texte, dépassement)], le nombre de textes jugés)."""
    sortis: List[Tuple[str, str, float]] = []
    vus = 0

    def voir(e, dx, cadre, nom, herite):
        nonlocal vus
        balise = e.tag.rsplit("}", 1)[-1]
        if balise == "svg" and e.get("viewBox"):
            x0, _y0, w, _h = (float(v) for v in e.get("viewBox").replace(",", " ").split())
            cadre, nom, dx = (x0, x0 + w), e.get("class") or e.get("id") or "seul", 0.0
        tr = e.get("transform")
        if tr:
            m = _TRANSLATION.match(tr)
            if not m:
                return                                              # (tourné, mis à l'échelle : pas jugé)
            dx += float(m.group(1))
        herite = {k: e.get(k, herite.get(k)) for k in ("font-size", "font-weight", "text-anchor")}
        if balise == "text":
            t = "".join(e.itertext()).strip()
            if not t or cadre is None or herite["font-size"] is None or any(f.get("x") is not None for f in e.iter() if f is not e):
                return
            try:
                fs = float(herite["font-size"])
            except ValueError:
                return                                              # (« 75% », une unité : pas jugé)
            vus += 1
            w = C.largeur_ecran(t, fs, _gras(str(herite["font-weight"] or "")))
            x = dx + float(e.get("x") or 0.0)
            g, d = {"middle": (x - w / 2, x + w / 2), "end": (x - w, x)}.get(herite["text-anchor"] or "start", (x, x + w))
            trop = max(cadre[0] - g, d - cadre[1])
            if trop > marge:
                sortis.append((nom, t, round(trop, 1)))
            return
        for f in e:
            voir(f, dx, cadre, nom, herite)

    voir(ET.fromstring(svg.replace("&nbsp;", "\u00a0")), 0.0, None, "", {})
    return sortis, vus
