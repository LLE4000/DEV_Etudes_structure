# -*- coding: utf-8 -*-
"""La note de calcul A3 du choix de profilé — les VUES de la colonne grise (une responsabilité : ce que la note dessine
d'une barre, et comment le kit le lit).

Décisions du propriétaire du 12/12/2026 (pour toutes les notes du module acier) : à gauche, la colonne grise du DESSIN,
les vues aussi grandes que la colonne le permet, cotées, leur texte imprimé à 7 pt (jamais sous 6). Les vues sont
celles de l'écran, peintes telles quelles :

- la barre chargée (``dessin_barre.barre`` : ses cas de charge, ses appuis, ses maintiens, la portée, les enveloppes
  de M et de V) ;
- la section du profilé, cotée (``profil.vue_section`` ; un PRS : son croquis coté, ``dessin_profil.section_prs``).

En efforts imposés, la section seule (l'écran n'a pas de schéma statique). Une vue est un SVG ; le kit la refait à la
taille de texte qu'il demande (``Vue.fabrique(fs)``) : chaque taille de police du dessin de l'écran est multipliée
par le même facteur, la géométrie ne bouge pas (``DessinSVG``)."""
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from acier.note_a3.dessins import Dessinateur
from acier.note_a3.page import Vue
from ndc_pdf.svg import peindre_svg

from . import dessin_barre as DB
from . import profil as P

LARGEUR_BARRE = 400.0            # la scène de la barre (celle de la note A4 : ses textes y font 9 à 11,5 unités)
MARGE = 2.0                      # la marge du peintre autour d'un dessin (pt)
TITRE_BARRE, TITRE_SECTION = "Barre", "Section"
_TAILLE = re.compile(r'font-size="([0-9.]+)"')


@dataclass
class DessinSVG:
    """Un dessin de l'écran : son SVG, sa boîte (``viewBox`` : largeur, hauteur), la taille de son plus petit texte et
    le facteur appliqué aux tailles de police de l'écran (``k`` : 1, le dessin de l'écran)."""
    svg: str
    largeur: float
    hauteur: float
    plus_petit: float
    k: float = 1.0

    @property
    def fs(self):
        return self.plus_petit


def _boite(svg: str):
    vb = [float(t) for t in ET.fromstring(svg).get("viewBox").split()]
    return vb[2], vb[3]


def dessin(svg: str, fs: float = 0.0) -> DessinSVG:
    """Le dessin ``svg`` de l'écran, son plus petit texte porté à ``fs`` (unités du dessin ; 0 : tel quel) — toutes ses
    tailles de police multipliées par le même facteur."""
    tailles = [float(t) for t in _TAILLE.findall(svg)]
    p = min(tailles) if tailles else 10.0
    k = fs / p if fs else 1.0
    if k != 1.0:
        svg = _TAILLE.sub(lambda m: f'font-size="{round(float(m.group(1)) * k, 3)}"', svg)
    w, h = _boite(svg)
    return DessinSVG(svg, w, h, p * k, k)


class DessinateurSVG(Dessinateur):
    """Le dessinateur des vues de la note (le contrat de ``acier/note_a3/dessins.Dessinateur``) : un SVG, peint tel quel
    (``ndc_pdf.svg.peindre_svg``)."""
    marge = MARGE

    def boite(self, d):
        return d.largeur, d.hauteur

    def fs(self, d):
        return d.fs

    def plus_petit_texte(self, d):
        return d.plus_petit

    def peindre(self, d, dz, x, y, w, h):
        peindre_svg(d.c, dz.svg, x, y, w, h, marge=self.marge, riche=True)


def _section(el) -> str:
    return P.vue_section(el, "note_section", fiche=False)


def vues(el, r):
    """Les vues de la colonne grise (``page.Vue``) : la barre chargée puis la section ; en efforts imposés, la section."""
    out = []
    if el["mode"] == "chargee":
        svg_barre = DB.barre("note_barre", el, r, largeur=LARGEUR_BARRE, legende=False)
        out.append(Vue(TITRE_BARRE, lambda fs, s=svg_barre: dessin(s, fs)))
    svg_section = _section(el)
    out.append(Vue(TITRE_SECTION, lambda fs, s=svg_section: dessin(s, fs)))
    return out


def dessinateur():
    return DessinateurSVG()
