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

from acier.barre import ec3_deversement as DVR
from acier.note_a3.dessins import Dessinateur
from acier.note_a3.page import Vue
from ndc_pdf.svg import peindre_svg

from . import dessin_barre as DB
from . import dessin_profil as DP
from . import profil as P
from . import profil_mots as M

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


# (NA4 7/7) la barre en EFFORTS IMPOSÉS : la section seule laissait vide la moitié de la colonne grise
TITRE_EFFORTS = "Barre et efforts de calcul (ELU)"
W_EFF, H_EFF, FS_EFF = 300.0, 330.0, 11.0


def _ligne(x1, y1, x2, y2, couleur, lw=1.0, extra="") -> str:
    return (f'<line x1="{DP._f(x1)}" y1="{DP._f(y1)}" x2="{DP._f(x2)}" y2="{DP._f(y2)}" stroke="{couleur}" '
            f'stroke-width="{DP._f(lw)}"{extra}/>')


def svg_efforts(el) -> str:
    """La barre en efforts imposés, debout entre deux articulations : l'effort normal en tête (une flèche, vers la barre
    en compression), la forme du diagramme du moment autour de l'axe fort le long de la barre (constant, linéaire de
    rapport ψ ; une autre forme : son nom), et les efforts de CALCUL (ELU) saisis — ceux du chapitre « Efforts imposés »,
    les nuls tus. Un schéma : la barre n'est pas à l'échelle (ses longueurs de flambement sont au bandeau)."""
    e = (el.get("efforts") or {}).get("elu") or {}
    xb, yh, yb = 90.0, 70.0, 300.0
    out = [f'<rect x="{xb - 5}" y="{yh}" width="10" height="{yb - yh}" fill="{DP.ACIER}" stroke="{DP.ENCRE}" stroke-width="0.8"/>']
    for y in (yh, yb):
        out.append(f'<circle cx="{xb}" cy="{y}" r="4" fill="#FFFFFF" stroke="{DP.ENCRE}" stroke-width="1"/>')
    out.append(_ligne(xb - 14, yb + 12, xb + 14, yb + 12, DP.ENCRE, 1.2))
    out.append(_ligne(xb, yb + 4, xb, yb + 12, DP.ENCRE, 1.0))
    N = float(e.get("N") or 0.0)
    if abs(N) > 1e-9:
        y1, y2 = (yh - 50.0, yh - 6.0) if N > 0 else (yh - 6.0, yh - 50.0)
        out.append(DB._fleche(xb, y1, y2, DP.EFFORT, 1.4))
    # la forme du diagramme de My le long de la barre (à gauche) : M en tête, ψ·M en pied
    d = (el.get("diagramme") or {}).get("y") or {}
    forme, psi = d.get("forme"), float(d.get("psi", 1.0) if d.get("psi") is not None else 1.0)
    noms = dict(M.DIAGRAMMES)
    if abs(float(e.get("My") or 0.0)) > 1e-9 and forme in (DVR.CONSTANT, DVR.LINEAIRE):
        k = 30.0
        bas = k * (1.0 if forme == DVR.CONSTANT else psi)
        pts = f"{xb - 8},{yh} {xb - 8 - k},{yh} {xb - 8 - bas},{yb} {xb - 8},{yb}"
        out.append(f'<polygon points="{pts}" fill="{DP.ACCENT}" fill-opacity="0.12" stroke="{DP.ACCENT}" stroke-width="0.8"/>')
    # les efforts de calcul, à droite de la barre
    y = yh - 34.0
    for cle, sym, unite, _aide in M.EFFORTS:
        v = float(e.get(cle) or 0.0)
        if abs(v) <= 1e-9:
            continue
        couleur = DP.EFFORT if cle == "N" else DP.ENCRE
        out.append(DP._txt(xb + 22, y, f"{sym} = {DB._nb(v, 1)} {unite}", FS_EFF, ancre="start", couleur=couleur))
        y += 18.0
    if forme:
        texte = noms.get(forme, forme).lower().replace(" (ψ)", f", ψ = {DB._nb(psi, 2)}")
        out.append(DP._txt(xb + 22, max(y + 10.0, yh + 120.0), f"My : {texte}", FS_EFF, ancre="start", couleur=DP.ACCENT))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {DP._f(W_EFF)} {DP._f(H_EFF)}" width="100%" role="img" '
            f'aria-label="{TITRE_EFFORTS}">' + "".join(out) + "</svg>")


def vues(el, r):
    """Les vues de la colonne grise (``page.Vue``) : la barre chargée puis la section ; en efforts imposés, la barre et
    ses efforts de calcul (``svg_efforts``, NA4 7/7), puis la section."""
    out = []
    if el["mode"] == "chargee":
        svg_barre = DB.barre("note_barre", el, r, largeur=LARGEUR_BARRE, legende=False)
        out.append(Vue(TITRE_BARRE, lambda fs, s=svg_barre: dessin(s, fs)))
    else:
        svg_eff = svg_efforts(el)
        out.append(Vue(TITRE_EFFORTS, lambda fs, s=svg_eff: dessin(s, fs)))
    svg_section = _section(el)
    out.append(Vue(TITRE_SECTION, lambda fs, s=svg_section: dessin(s, fs)))
    return out


def dessinateur():
    return DessinateurSVG()
