# -*- coding: utf-8 -*-
"""Les DESSINS d'un boulon de la Bibliothèque Acier (rubrique « Boulons ») : la VUE DE CÔTÉ cotée (la vis — tête
hexagonale chanfreinée, tige lisse, partie filetée et ses filets, bout chanfreiné —, la rondelle sous la tête, deux
pièces serrées coupées au droit du trou, la rondelle et l'écrou chanfreiné des deux côtés, le plan de cisaillement entre
les deux pièces) et la VUE DE TÊTE (l'hexagone et le cône de son chanfrein, la face supérieure et son MARQUAGE — la
désignation et la classe choisies, le système d'un ensemble précontraint —, la rondelle derrière, le diamètre moyen d_m
de la résistance au poinçonnement).

Les cotes sont celles du moteur (acier/boulonnerie.cotes : la bibliothèque des assemblages et les cotes que deux tables
publiées donnent identiques) ; une cote non renseignée est DESSINÉE aux proportions de principe des dessins du module
Assemblages (``visserie_dessin`` : tête 0,63·d, écrou 0,9·d, rondelle max(2,5 ; 0,15·d), surplat 1,5·d) et ÉCRITE
« n.r. » : le dessin le dit alors schéma. L'épaisseur des pièces serrées est une convention de dessin (la longueur sous
tête moins les rondelles, l'écrou et une saillie de deux pas), jamais une donnée ; la partie filetée d'une vis ISO 4014
est placée pour que le plan de cisaillement tombe du côté choisi (sa longueur b n'est pas renseignée). Une grande
épaisseur serrée est rompue ; la cote L reste vraie. ``serrage`` dit ces conventions (la légende les écrit).

La mise en page (révision du 01/12/2026, retour du bureau sur les captures) : des cotes GRANDES et DÉGAGÉES — les
longueurs (L, k, m) au-dessus du boulon, d au bout de la vis, d_2, d_0 et p par des renvois sous les pièces, le nom du
plan de cisaillement posé sur un fond ; aucun texte sur le dessin, aucun coupé au bord : l'EMPRISE de chaque texte
entre dans la viewBox (``_Emprise`` ; verifier_site.js le mesure à l'écran, getBBox contre la viewBox, aux trois
formats). Flèches pleines ; traits de contour, de cote et de rappel d'épaisseur FIXE à l'écran
(« vector-effect="non-scaling-stroke" ») : nets à toutes les tailles. Un ombrage léger (dégradés) sur le fond papier de
la charte, blanc aux deux thèmes : le dessin se lit pareil en thème sombre.
"""
import math
from html import escape
from typing import Dict, List, Optional, Sequence

from acier.assemblages.poutre_poutre.doubles_cornieres.schemas import visserie_dessin

from .dessin_enrobage import Toile, _f, _indice, _mm
from .dessin_poutre import COTE, ENCRE

ACIER_TRAIT = "#2B3646"          # le contour de l'acier (vis, écrou, rondelles)
ACIER_FACE = "#E2E8F0"           # la face d'un hexagone vue de face (éclairée)
ACIER_FLANC = "#C2CCD9"          # ses faces de biais, le cône du chanfrein
PIECE = "#F4F6F9"                # les pièces serrées (coupées)
HACHURE = "#8A96A6"
FILET = "#5E6E83"                # les filets
ACCENT = "#2F6FDB"               # d_m, le plan de cisaillement
NR = "#8A5A00"                   # une cote non renseignée (n.r.)
PAPIER = "#FFFFFF"               # le fond du dessin (var(--paper) de la charte, blanc aux deux thèmes)
COTE_TRAIT = "#46566B"           # les traits de cote et leurs flèches
RAPPEL = "#7F8C9A"               # les traits de rappel
MARQUE = "#3B4859"               # les lettres en relief de la tête
SQ3 = math.sqrt(3.0)
# l'ombrage (dégradés verticaux d'un cylindre vu de côté ; radiaux de la tête vue de dessus)
TIGE = ((0, "#A3B1C3"), (0.3, "#EEF2F7"), (0.58, "#D2DBE6"), (1, "#95A4B7"))
FILETAGE = ((0, "#93A2B5"), (0.32, "#DCE3EC"), (0.6, "#B9C5D3"), (1, "#8595A9"))
RONDELLE_C = ((0, "#C0CAD7"), (0.45, "#F5F7FA"), (1, "#B8C3D0"))
FACE_TETE = ((0, "#F3F6F9"), (0.72, "#DFE6EE"), (1, "#CBD4E0"))
RONDELLE_T = ((0, "#F6F8FA"), (1, "#D6DDE6"))


def _g(cotes: List[Dict]) -> Dict:
    """Les cotes par clé ({clé: valeur ou None})."""
    return {c["cle"]: c["valeur"] for c in cotes}


def proportions(cotes: List[Dict]) -> Dict:
    """Les dimensions DESSINÉES : la cote quand elle est renseignée, sinon la proportion de principe (et le drapeau
    ``nr_<clé>`` ; ``schema`` si l'une au moins est tracée ainsi)."""
    v = _g(cotes)
    d = v["d"]
    k0, m0, h0, s0 = visserie_dessin(d)
    out = {"d": d, "d0": v["d0"], "p": v.get("p")}
    for cle, defaut in (("k", k0), ("m", m0), ("h", h0), ("s", s0), ("s_e", s0), ("d2", s0 * 1.25), ("dm", s0 * 1.05)):
        x = v.get(cle)
        out[cle] = x if x is not None else defaut
        out["nr_" + cle] = x is None
    out["schema"] = any(out["nr_" + c] for c in ("k", "m", "h", "s", "s_e", "d2"))
    return out


def serrage(cotes: List[Dict], L: float) -> Dict:
    """Les conventions de la vue de côté pour la longueur sous tête ``L`` : l'épaisseur serrée DESSINÉE (L moins les
    rondelles, l'écrou et une saillie de deux pas), ``court`` (L trop courte : pièces tracées à 0,6·d), ``rompu`` (une
    grande épaisseur, rompue à 2,6·d_2 ; L reste vraie), la longueur dessinée sous tête."""
    P = proportions(cotes)
    d, m, h, d2 = P["d"], P["m"], P["h"], P["d2"]
    p = P["p"] or 0.1 * d
    grip = L - 2 * h - m - 2 * p
    grip_d = max(grip, 0.6 * d)
    rompu = grip_d > 2.6 * d2
    grip_d = min(grip_d, 2.6 * d2)
    return {"court": grip < 0.6 * d, "rompu": rompu, "grip_d": grip_d, "p": p, "L_d": 2 * h + grip_d + m + 2 * p}


def _txt_cote(sym: str, ind: str, valeur: Optional[float], u: float) -> str:
    """« d₀ = 22 » ou « k n.r. »."""
    suite = f" = {_mm(valeur)}" if valeur is not None else " n.r."
    return _indice(sym, ind, suite, u) if ind else f"{sym}{suite}"


def _degrade(gid: str, arrets, radial: bool = False) -> str:
    """Un dégradé (vertical, ou radial éclairé du haut à gauche) pour l'ombrage léger."""
    stops = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in arrets)
    if radial:
        return f'<radialGradient id="{escape(gid)}" cx="0.42" cy="0.4" r="0.62">{stops}</radialGradient>'
    return f'<linearGradient id="{escape(gid)}" x1="0" y1="0" x2="0" y2="1">{stops}</linearGradient>'


def _hachures(ident: str, x1: float, y1: float, x2: float, y2: float, pas: float) -> str:
    """Un rectangle de pièce coupée, hachuré à 45° (les hachures découpées par un chemin de découpe d'identifiant
    ``<ident>_c`` : ``ident`` est propre à chaque rectangle du dessin, et le dessin propre à sa page)."""
    cid = f"{ident}_c"
    traits = []
    c = x1 - (y2 - y1)
    while c < x2:
        traits.append(f"M{_f(c)} {_f(y2)} L{_f(c + (y2 - y1))} {_f(y1)}")
        c += pas
    return (f'<clipPath id="{escape(cid)}"><rect x="{_f(x1)}" y="{_f(y1)}" width="{_f(x2 - x1)}" height="{_f(y2 - y1)}"/></clipPath>'
            f'<rect x="{_f(x1)}" y="{_f(y1)}" width="{_f(x2 - x1)}" height="{_f(y2 - y1)}" fill="{PIECE}"/>'
            f'<path d="{" ".join(traits)}" stroke="{HACHURE}" stroke-width="0.7" vector-effect="non-scaling-stroke" fill="none" '
            f'clip-path="url(#{escape(cid)})"/>'
            f'<rect x="{_f(x1)}" y="{_f(y1)}" width="{_f(x2 - x1)}" height="{_f(y2 - y1)}" fill="none" stroke="{ENCRE}" stroke-width="1.2" '
            f'vector-effect="non-scaling-stroke"/>')


class _Emprise:
    """Un dessin et son EMPRISE : ses traits extrêmes et CHACUN de ses textes, estimés au large — largeur
    ``Toile.largeur`` (0,56 corps par caractère), hauteur la cellule de la police (0,97 corps au-dessus de la ligne de
    base, 0,25 dessous, plus l'abaissement d'un indice). La viewBox les contient tous, avec une marge : le texte d'une
    cote n'est jamais coupé au bord du dessin. (Défaut du 01/12/2026, relevé sur la page : « m = 14,8 » coupé à droite
    du M16 — la viewBox ignorait le texte que la cote rejetait hors de ses traits ; verifier_site.js mesure chaque
    texte, getBBox contre la viewBox, aux trois formats.) Les primitives du dessin y vivent aussi : traits d'épaisseur
    fixe à l'écran, flèches pleines, cotes, rappels, renvois."""

    def __init__(self, ident: str, u: float):
        self.ident, self.u = ident, u
        self.T = Toile(u)
        self.g = self.T.g
        self.defs: List[str] = []
        self.x1 = self.y1 = math.inf
        self.x2 = self.y2 = -math.inf

    # ---------------------------------------------------------------- l'emprise
    def point(self, x: float, y: float) -> None:
        self.x1, self.x2 = min(self.x1, x), max(self.x2, x)
        self.y1, self.y2 = min(self.y1, y), max(self.y2, y)

    def boite(self, x: float, y: float, t: str, k: float, ancre: str = "middle", rot: Optional[float] = None):
        """La boîte estimée d'un texte posé en (x, y) (sa ligne de base), d'ancre ``ancre`` ; ``rot`` : −90 (couché, lu
        de bas en haut) ou None. (x1, y1, x2, y2)."""
        u = self.u
        w = self.T.largeur(t, k)
        haut, bas = 0.97 * u * k, 0.25 * u * k + (0.25 * u if "<tspan" in t else 0.0)
        g0, g1 = {"start": (0.0, w), "middle": (-w / 2, w / 2), "end": (-w, 0.0)}[ancre]
        if rot is None:
            return x + g0, y - haut, x + g1, y + bas
        return x - haut, y - g1, x + bas, y - g0          # −90° : (x + a, y + b) → (x + b, y − a)

    def texte(self, x: float, y: float, t: str, k: float, ancre: str = "middle", rot: Optional[float] = None) -> None:
        """Un texte compté dans l'emprise."""
        b = self.boite(x, y, t, k, ancre, rot)
        self.point(b[0], b[1])
        self.point(b[2], b[3])

    def viewbox(self, marge: float) -> str:
        return f"{_f(self.x1 - marge)} {_f(self.y1 - marge)} {_f(self.x2 - self.x1 + 2 * marge)} {_f(self.y2 - self.y1 + 2 * marge)}"

    def svg(self, titre: str) -> str:
        defs = f'<defs>{"".join(self.defs)}</defs>' if self.defs else ""
        return (f'<svg id="{escape(self.ident)}" class="bbl-svg" xmlns="http://www.w3.org/2000/svg" viewBox="{self.viewbox(self.u * 0.5)}" '
                f'width="100%" role="img" aria-label="{escape(titre)}">{defs}{"".join(self.g)}</svg>')

    # ---------------------------------------------------------------- les traits
    def trait(self, x1: float, y1: float, x2: float, y2: float, couleur: str = ACIER_TRAIT, px: float = 1.0) -> None:
        """Un trait d'épaisseur FIXE à l'écran (``px`` pixels, quelle que soit la taille du dessin)."""
        self.g.append(f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{couleur}" stroke-width="{_f(px)}" '
                      f'vector-effect="non-scaling-stroke"/>')

    def chemin(self, d: str, fond: str = "none", couleur: str = ACIER_TRAIT, px: float = 1.3) -> None:
        trait = f' stroke="{couleur}" stroke-width="{_f(px)}" stroke-linejoin="round" vector-effect="non-scaling-stroke"' if couleur else ""
        self.g.append(f'<path d="{d}" fill="{fond}"{trait}/>')

    def fleche(self, x: float, y: float, dx: float, dy: float) -> None:
        """Une flèche pleine, sa pointe en (x, y), pointée vers (dx, dy)."""
        a, b = self.u * 0.52, self.u * 0.17
        bx, by = x - dx * a, y - dy * a
        self.g.append(f'<path d="M{_f(x)} {_f(y)} L{_f(bx - dy * b)} {_f(by + dx * b)} L{_f(bx + dy * b)} {_f(by - dx * b)} Z" fill="{COTE_TRAIT}"/>')

    def rappel_v(self, x: float, y_objet: float, y_cote: float) -> None:
        """Un trait de rappel vertical : un jour de 0,25·u à l'objet, 0,25·u au-delà du trait de cote (assez court pour
        ne pas toucher le texte posé au-dessus de ce trait, quand il déborde de ses rappels)."""
        s = 1.0 if y_cote > y_objet else -1.0
        y_b = y_cote + s * self.u * 0.25
        self.trait(x, y_objet + s * self.u * 0.25, x, y_b, RAPPEL, 0.8)
        self.point(x, y_b)

    def rappel_h(self, y: float, x_objet: float, x_cote: float) -> None:
        s = 1.0 if x_cote > x_objet else -1.0
        x_b = x_cote + s * self.u * 0.25
        self.trait(x_objet + s * self.u * 0.25, y, x_b, y, RAPPEL, 0.8)
        self.point(x_b, y)

    # ---------------------------------------------------------------- les textes et les cotes
    def txt(self, x: float, y: float, t: str, k: float, ancre: str = "middle", couleur: str = ENCRE, rot: Optional[float] = None,
            italique: bool = False, fond: bool = False, gras: bool = False, attributs: str = "") -> None:
        """Un texte de la toile, compté dans l'emprise ; ``fond`` (texte droit) : un cartouche de la couleur du papier
        derrière lui — le trait qui le traverse s'interrompt au lieu de le barrer ; ``attributs`` : posés sur l'élément."""
        if fond and rot is None:
            u, w, fs = self.u, self.T.largeur(t, k), self.u * k
            g0 = {"start": 0.0, "middle": -w / 2, "end": -w}[ancre]
            self.g.append(f'<rect x="{_f(x + g0 - u * 0.15)}" y="{_f(y - fs * 0.8)}" width="{_f(w + u * 0.3)}" height="{_f(fs * 1.02)}" '
                          f'fill="{PAPIER}"/>')
        self.T.txt(x, y, t, k, ancre, couleur=couleur, gras=gras, rot=rot, italique=italique)
        if attributs:
            self.g[-1] = self.g[-1].replace("<text ", f"<text {attributs} ", 1)
        self.texte(x, y, t, k, ancre, rot)

    def cote_h(self, x1: float, x2: float, y: float, texte: str, k: float = 0.9, couleur: str = ENCRE, borne: Optional[float] = None) -> None:
        """Une cote horizontale : trait et flèches pleines (dedans ; dehors si la cote est trop courte), le texte TOUJOURS
        au-dessus du trait, centré — quitte à dépasser des traits de rappel ; ``borne`` : l'abscisse que le texte ne
        franchit pas à droite (un trait de rappel voisin)."""
        u = self.u
        self.trait(x1, y, x2, y, COTE_TRAIT, 0.9)
        if x2 - x1 > u * 1.5:
            self.fleche(x1, y, -1, 0)
            self.fleche(x2, y, 1, 0)
        else:
            self.trait(x1 - u * 1.2, y, x1, y, COTE_TRAIT, 0.9)
            self.trait(x2, y, x2 + u * 1.2, y, COTE_TRAIT, 0.9)
            self.fleche(x1, y, 1, 0)
            self.fleche(x2, y, -1, 0)
            self.point(x1 - u * 1.2, y)
            self.point(x2 + u * 1.2, y)
        xc = (x1 + x2) / 2
        if borne is not None:
            xc = min(xc, borne - self.T.largeur(texte, k) / 2)
        self.txt(xc, y - u * 0.5, texte, k, couleur=couleur)
        self.point(x1, y + u * 0.2)
        self.point(x2, y + u * 0.2)

    def cote_v(self, x: float, y1: float, y2: float, texte: str, k: float = 0.9, couleur: str = ENCRE, cote: str = "gauche") -> None:
        """Une cote verticale (y1 < y2). ``cote`` « gauche » : le texte couché, à gauche du trait s'il tient entre les
        traits de rappel, sinon à DROITE (il peut alors dépasser des rappels sans les croiser) ; « droite » : le texte
        droit, à droite du trait, à mi-hauteur."""
        u = self.u
        self.trait(x, y1, x, y2, COTE_TRAIT, 0.9)
        self.fleche(x, y1, 0, -1)
        self.fleche(x, y2, 0, 1)
        if cote == "gauche" and self.T.largeur(texte, k) + u * 0.6 < y2 - y1:
            self.txt(x - u * 0.3, (y1 + y2) / 2, texte, k, couleur=couleur, rot=-90)
        elif cote == "gauche":
            self.txt(x + u * (0.55 + 0.9 * k), (y1 + y2) / 2, texte, k, couleur=couleur, rot=-90)
        else:
            self.txt(x + u * 0.45, (y1 + y2) / 2 + u * 0.32, texte, k, "start", couleur=couleur)
        self.point(x + u * 0.2, y1)
        self.point(x + u * 0.2, y2)

    def renvoi(self, x0: float, y0: float, x1: float, y1: float, texte: str, k: float = 0.9, couleur: str = ENCRE, sens: int = 1):
        """Un renvoi : un point sur l'objet, un trait jusqu'en (x1, y1), un épaulement, le texte à droite (``sens`` 1)
        ou à gauche (−1). Rend la boîte du texte."""
        u = self.u
        self.g.append(f'<circle cx="{_f(x0)}" cy="{_f(y0)}" r="{_f(u * 0.15)}" fill="{couleur}"/>')
        self.trait(x0, y0, x1, y1, couleur, 0.9)
        self.trait(x1, y1, x1 + sens * u * 0.6, y1, couleur, 0.9)
        xt, ancre = x1 + sens * u * 0.8, ("start" if sens > 0 else "end")
        self.txt(xt, y1 + u * 0.32, texte, k, ancre, couleur=couleur)
        self.point(x0, y0)
        return self.boite(xt, y1 + u * 0.32, texte, k, ancre)


def _hexa_cote(D: _Emprise, xa: float, xb: float, e: float, gauche: bool, droite: bool) -> None:
    """Un hexagone vu de côté, sur angles (trois faces : celle du milieu, éclairée, entre ±e/4), de xa à xb ; ses bouts
    chanfreinés (``gauche``, ``droite``) : les coins coupés et, sur chaque face, l'arc que le chanfrein y trace."""
    dl = min(0.22 * (xb - xa), 0.09 * e) if gauche else 0.0
    dr = min(0.22 * (xb - xa), 0.09 * e) if droite else 0.0
    h, q = e / 2, e / 4

    def p(x, y):
        return f"{_f(x)} {_f(y)}"
    # la silhouette (les flancs), coins coupés aux bouts chanfreinés
    sil = (f"M{p(xa + dl, -h)} L{p(xb - dr, -h)} L{p(xb, -h + 1.3 * dr)} L{p(xb, h - 1.3 * dr)} L{p(xb - dr, h)} "
           f"L{p(xa + dl, h)} L{p(xa, h - 1.3 * dl)} L{p(xa, -h + 1.3 * dl)} Z")
    D.chemin(sil, ACIER_FLANC, None)
    # la face du milieu, éclairée ; ses bouts en arc (le chanfrein y touche le bout au milieu)
    face = (f"M{p(xa + dl, -q)} L{p(xb - dr, -q)} Q{p(xb + dr, 0)} {p(xb - dr, q)} L{p(xa + dl, q)} Q{p(xa - dl, 0)} {p(xa + dl, -q)} Z")
    D.chemin(face, ACIER_FACE, None)
    # les arêtes des faces et les arcs du chanfrein sur les faces de biais
    D.trait(xa + dl, -q, xb - dr, -q, ACIER_TRAIT, 0.9)
    D.trait(xa + dl, q, xb - dr, q, ACIER_TRAIT, 0.9)
    arcs = []
    if gauche:
        arcs += [f"M{p(xa + dl, -q)} Q{p(xa - dl, 0)} {p(xa + dl, q)}",
                 f"M{p(xa + dl, -q)} Q{p(xa + 0.1 * dl, -0.38 * e)} {p(xa, -h + 1.3 * dl)}",
                 f"M{p(xa + dl, q)} Q{p(xa + 0.1 * dl, 0.38 * e)} {p(xa, h - 1.3 * dl)}"]
    if droite:
        arcs += [f"M{p(xb - dr, -q)} Q{p(xb + dr, 0)} {p(xb - dr, q)}",
                 f"M{p(xb - dr, -q)} Q{p(xb - 0.1 * dr, -0.38 * e)} {p(xb, -h + 1.3 * dr)}",
                 f"M{p(xb - dr, q)} Q{p(xb - 0.1 * dr, 0.38 * e)} {p(xb, h - 1.3 * dr)}"]
    if arcs:
        D.chemin(" ".join(arcs), "none", ACIER_TRAIT, 0.8)
    D.chemin(sil, "none", ACIER_TRAIT, 1.3)
    D.point(xa, -h)
    D.point(xb, h)


def vue_cote(ident: str, cotes: List[Dict], L: float, vis: str, plan: str, grand: bool = False) -> str:
    """La vue de côté cotée (SVG) : L sous tête, k, m au-dessus ; d au bout de la vis ; d_2, d_0, p par des renvois
    sous les pièces ; la partie filetée selon le type de vis (ISO 4014 : depuis un point du paquet ; ISO 4017 : jusque
    sous la tête), le plan de cisaillement entre les deux pièces (dans le filetage ou dans la tige, ``plan``)."""
    v = _g(cotes)
    P = proportions(cotes)
    S = serrage(cotes, L)
    d, d0, k, m, h, d2 = P["d"], P["d0"], P["k"], P["m"], P["h"], P["d2"]
    e_t, e_e = 2 * P["s"] / SQ3, 2 * P["s_e"] / SQ3          # sur angles (hexagone régulier, vu sommet en haut)
    p, grip_d, L_d, rompu = S["p"], S["grip_d"], S["L_d"], S["rompu"]
    Hp = max(d2, e_t, e_e) / 2 * 1.15                        # demi-hauteur des pièces (coupées)
    W = k + L_d
    u = max(W / (17.0 if grand else 15.0), d * 0.2)
    D = _Emprise(ident, u)
    g = D.g
    x_pl1, x_pl2 = h, h + grip_d                              # les faces des pièces
    x_plan = h + grip_d / 2.0                                 # le plan de cisaillement (contact des deux pièces)
    x_ec = x_pl2 + h                                          # la face de l'écrou
    # la partie filetée : ISO 4017, jusque sous la tête ; ISO 4014, depuis un point du paquet choisi pour que le plan de
    # cisaillement tombe du côté demandé
    x_fil = 0.0 if vis == "4017" else (x_plan - grip_d * 0.22 if plan == "filet" else x_plan + grip_d * 0.22)
    c = min(d * 0.12, p * 0.9)                                # le chanfrein du bout de la vis
    gt, gf, gr = f"{ident}_gt", f"{ident}_gf", f"{ident}_gr"
    D.defs += [_degrade(gt, TIGE), _degrade(gf, FILETAGE), _degrade(gr, RONDELLE_C)]
    # --- les pièces serrées, coupées au droit du trou (deux, hachurées) : le jeu du trou d_0 autour de la tige d
    for i, (x1, x2) in enumerate(((x_pl1, x_plan), (x_plan, x_pl2))):
        for j, (y1, y2) in enumerate(((-Hp, -d0 / 2), (d0 / 2, Hp))):
            g.append(_hachures(f"{ident}_{i}{j}", x1, y1, x2, y2, u * 0.55))
    if rompu:
        for xr in (x_pl1 + grip_d * 0.25, x_pl1 + grip_d * 0.75):
            D.T.rupture(xr, -Hp - u * 0.3, xr, Hp + u * 0.3)
    # --- la vis : la tige lisse (claire), la partie filetée (plus sombre, ses filets, son fond de filet), le bout chanfreiné
    if x_fil > 0:
        g.append(f'<rect x="0" y="{_f(-d / 2)}" width="{_f(x_fil)}" height="{_f(d)}" fill="url(#{gt})"/>')
    g.append(f'<path d="M{_f(x_fil)} {_f(-d / 2)} L{_f(L_d - c)} {_f(-d / 2)} L{_f(L_d)} {_f(-d / 2 + c)} L{_f(L_d)} {_f(d / 2 - c)} '
             f'L{_f(L_d - c)} {_f(d / 2)} L{_f(x_fil)} {_f(d / 2)} Z" fill="url(#{gf})"/>')
    filets, x = [], x_fil + p * 0.5
    while x < L_d - c - p * 0.4:
        filets.append(f"M{_f(x)} {_f(-d / 2)} L{_f(x + p * 0.5)} {_f(d / 2)}")
        x += p
    if filets:
        D.chemin(" ".join(filets), "none", FILET, 0.7)
    racine = d * 0.85 / 2
    for y in (-racine, racine):
        D.trait(max(x_fil, 0.0), y, L_d - c, y, FILET, 0.8)
    if x_fil > 0:
        D.trait(x_fil, -d / 2, x_fil, d / 2, ACIER_TRAIT, 1.2)          # la limite du filetage
    D.chemin(f"M0 {_f(-d / 2)} L{_f(L_d - c)} {_f(-d / 2)} L{_f(L_d)} {_f(-d / 2 + c)} L{_f(L_d)} {_f(d / 2 - c)} L{_f(L_d - c)} {_f(d / 2)} L0 {_f(d / 2)}",
             "none", ACIER_TRAIT, 1.3)
    # --- les rondelles, la tête (chanfreinée côté dessus), l'écrou (chanfreiné des deux côtés)
    for xr in (0.0, x_pl2):
        g.append(f'<rect x="{_f(xr)}" y="{_f(-d2 / 2)}" width="{_f(h)}" height="{_f(d2)}" fill="url(#{gr})" stroke="{ACIER_TRAIT}" '
                 f'stroke-width="1.2" vector-effect="non-scaling-stroke"/>')
    _hexa_cote(D, -k, 0.0, e_t, True, False)
    _hexa_cote(D, x_ec, x_ec + m, e_e, True, True)
    # --- l'axe, le plan de cisaillement (au contact des deux pièces)
    # (l'axe dépasse la tête et le bout de la vis ; à droite, à peine : plus long, il entrait dans le texte couché de d)
    D.T.ligne(-k - u * 0.8, 0, L_d + u * 0.5, 0, COTE, 0.6, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")
    g.append(f'<line x1="{_f(x_plan)}" y1="{_f(-Hp - u * 0.25)}" x2="{_f(x_plan)}" y2="{_f(Hp + u * 0.25)}" stroke="{ACCENT}" '
             f'stroke-width="{_f(u * 0.1)}" stroke-dasharray="{_f(u * 0.5)} {_f(u * 0.22)}"/>')
    for xx, yy in ((-k - u * 0.8, -Hp - u * 0.25), (L_d + u * 0.8, Hp + u * 0.25)):
        D.point(xx, yy)
    # --- les cotes de longueur, AU-DESSUS : k (la tête) et m (l'écrou) sur une ligne, L sur la suivante
    y_km = -Hp - u * 2.0
    y_L = y_km - u * 1.9
    D.rappel_v(-k, -e_t / 2, y_km)
    D.rappel_v(0.0, -d2 / 2, y_L)
    D.rappel_v(x_ec, -e_e / 2, y_km)
    D.rappel_v(x_ec + m, -e_e / 2, y_km)
    D.rappel_v(L_d, -d / 2, y_L)
    # (le texte de k, plus large que la tête, déborde vers la gauche : jamais sur le rappel de L, en x = 0)
    D.cote_h(-k, 0.0, y_km, _txt_cote("k", "", v.get("k"), u), couleur=NR if P["nr_k"] else ENCRE, borne=-u * 0.3)
    # (le texte de m reste au-dessus de son trait, centré, même plus large que l'écrou — rejeté à droite, il sortait du
    #  dessin —, sans franchir le trait de rappel de L au bout de la vis)
    D.cote_h(x_ec, x_ec + m, y_km, _txt_cote("m", "", v.get("m"), u), couleur=NR if P["nr_m"] else ENCRE, borne=L_d - u * 0.3)
    D.cote_h(0.0, L_d, y_L, ("L = " + _mm(L)) + (" (rompue)" if rompu else ""))
    # --- d : au bout de la vis, le texte couché à gauche du trait
    x_d = L_d + u * 1.8
    for y in (-d / 2, d / 2):
        D.rappel_h(y, L_d - c, x_d)
    D.cote_v(x_d, -d / 2, d / 2, _txt_cote("d", "", v.get("d"), u))
    # --- les renvois, SOUS les pièces, dans la largeur du boulon (une marge de plus réduirait tout le dessin) : sur une
    # ligne d_2 (la rondelle sous la tête) puis d_0 (le bord du trou), à la suite ; sur la ligne d'en dessous p (le
    # filetage qui dépasse de l'écrou), son texte à gauche du renvoi, sous l'écrou ; jamais un texte sur un autre
    y_r = Hp + u * 1.8
    b2 = D.renvoi(h * 0.5, d2 / 2, u * 0.4, y_r, _txt_cote("d", "2", v.get("d2"), u), couleur=NR if P["nr_d2"] else ENCRE)
    # (le point de d_0 sur le bord du trou, à droite du texte de d_2 — son renvoi descend sans passer sur lui — et
    #  écarté du plan de cisaillement, dont le trait le confondrait)
    x_a = min(x_pl2 - u * 0.3, max(x_pl1 + (x_plan - x_pl1) * 0.3, b2[2] + u * 0.5))
    if abs(x_a - x_plan) < u * 0.6:
        x_a = x_plan + u * 0.6 if x_plan + u * 0.6 <= x_pl2 - u * 0.3 else x_plan - u * 0.6
    b0 = D.renvoi(x_a, d0 / 2, max(x_a + u * 0.5, b2[2] + u * 0.9), y_r, _txt_cote("d", "0", v.get("d0"), u))
    x_b = x_ec + m + (L_d - x_ec - m) * 0.5
    t_p, c_p = _txt_cote("p", "", v.get("p"), u), NR if v.get("p") is None else ENCRE
    if b0[2] + u * 0.3 < x_b - u * 0.5:
        D.renvoi(x_b, d / 2, x_b - u * 0.5, y_r + u * 1.5, t_p, couleur=c_p, sens=-1)
    else:                                       # (un serrage très court : le texte de d_0 passerait sous le renvoi)
        D.renvoi(x_b, d / 2, x_b + u * 0.5, y_r + u * 1.5, t_p, couleur=c_p)
    # --- le nom du plan de cisaillement, posé EN DERNIER sur un fond : plus large que les pièces d'un gros boulon court,
    # il peut croiser un trait de rappel (k, L, m), qui s'interrompt au lieu de le barrer
    # (au corps des cotes : plus petit, il tombait sous 12 px dans la fiche étroite de la tablette en portrait — trouvé
    #  par verifier_site.js)
    D.txt(x_plan, -Hp - u * 0.5, "plan de cisaillement", 0.9, couleur=ACCENT, fond=True)
    titre = (f"vue de côté : L {_mm(L)} mm, d {_mm(d)} mm, plan de cisaillement dans {'le filetage' if plan == 'filet' else 'la tige'}"
             + (" — schéma (cotes non renseignées tracées aux proportions de principe)" if P["schema"] else ""))
    return D.svg(titre)


def vue_tete(ident: str, cotes: List[Dict], grand: bool = False, marquage: Sequence[str] = ()) -> str:
    """La vue de tête (SVG) : l'hexagone de la tête (surplat s) et le cône de son chanfrein, la face supérieure et son
    MARQUAGE (``marquage`` : les lignes en relief — la désignation, la classe, le système d'un ensemble précontraint),
    la rondelle derrière (d_2), le diamètre moyen d_m (résistance au poinçonnement B_p,Rd, tableau 3.4) en trait mixte ;
    dans « Agrandir la fiche », la tige d et le trou d_0 (cachés, en tirets)."""
    v = _g(cotes)
    P = proportions(cotes)
    s, d2, dm, d, d0 = P["s"], P["d2"], P["dm"], P["d"], P["d0"]
    R = s / SQ3
    W = max(2 * R, d2)
    u = W / (8.0 if grand else 6.0)
    D = _Emprise(ident, u)
    g = D.g
    ft, fr = f"{ident}_ft", f"{ident}_fr"
    D.defs += [_degrade(ft, FACE_TETE, radial=True), _degrade(fr, RONDELLE_T, radial=True)]
    # la rondelle derrière, l'hexagone (le cône du chanfrein, plus sombre), la face supérieure dans le cercle du chanfrein
    g.append(f'<circle cx="0" cy="0" r="{_f(d2 / 2)}" fill="url(#{fr})" stroke="{ACIER_TRAIT}" stroke-width="1.2" vector-effect="non-scaling-stroke"/>')
    pts = " ".join(f"{_f(R * math.cos(math.radians(a)))},{_f(R * math.sin(math.radians(a)))}" for a in range(0, 360, 60))
    g.append(f'<polygon points="{pts}" fill="{ACIER_FLANC}" stroke="{ACIER_TRAIT}" stroke-width="1.3" stroke-linejoin="round" '
             f'vector-effect="non-scaling-stroke"/>')
    g.append(f'<circle cx="0" cy="0" r="{_f(s / 2 * 0.97)}" fill="url(#{ft})" stroke="{ACIER_TRAIT}" stroke-width="0.8" vector-effect="non-scaling-stroke"/>')
    g.append(f'<circle cx="0" cy="0" r="{_f(dm / 2)}" fill="none" stroke="{ACCENT}" stroke-width="{_f(u * 0.08)}" '
             f'stroke-dasharray="{_f(u * 0.55)} {_f(u * 0.18)} {_f(u * 0.08)} {_f(u * 0.18)}"/>')
    if grand:
        for r_, tir in ((d / 2, f"{_f(u * 0.3)} {_f(u * 0.2)}"), (d0 / 2, f"{_f(u * 0.12)} {_f(u * 0.12)}")):
            g.append(f'<circle cx="0" cy="0" r="{_f(r_)}" fill="none" stroke="{RAPPEL}" stroke-width="{_f(u * 0.045)}" stroke-dasharray="{tir}"/>')
    # les axes : hors de la face supérieure (ils barreraient le marquage) ; le vertical s'arrête juste sous la rondelle
    # (prolongé, il traversait le texte de la cote d_2, centré sur lui — « d₂ = 37 » se lisait « d₂ + 37 »)
    axe = f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}"
    r_f = s / 2 * 0.97
    for x1, x2 in ((-W / 2 - u * 0.4, -r_f), (r_f, W / 2 + u * 0.4)):
        D.T.ligne(x1, 0, x2, 0, COTE, 0.5, axe)
    D.T.ligne(0, -W / 2 - u * 0.4, 0, -r_f, COTE, 0.5, axe)
    D.T.ligne(0, r_f, 0, max(s / 2, d2 / 2) + u * 0.15, COTE, 0.5, axe)
    D.point(-W / 2 - u * 0.4, -W / 2 - u * 0.4)
    D.point(W / 2 + u * 0.4, W / 2)
    # le MARQUAGE de la face supérieure, en relief (un reflet clair décalé sous la lettre) : il tient dans le cercle de la
    # tige cachée (« Agrandir ») ou dans 80 % de la face
    lignes = [t for t in marquage if t]
    if lignes:
        r_m = d / 2 * 0.9 if grand else r_f * 0.8
        fm = min(u * 1.6, 2 * r_m * 0.9 / (0.62 * max(len(t) for t in lignes)), 2 * r_m * 0.82 / (1.2 * len(lignes)))
        k_m = fm / u
        y0 = -len(lignes) * 1.2 * fm / 2 + 0.92 * fm
        for i, t in enumerate(lignes):
            y = y0 + i * 1.2 * fm
            D.txt(fm * 0.06, y + fm * 0.06, escape(t), k_m, couleur=PAPIER, gras=True, attributs='aria-hidden="true"')
            D.txt(0.0, y, escape(t), k_m, couleur=MARQUE, gras=True, attributs=f'data-marquage="{i}"')
    # s : cote verticale entre les deux plats, à droite, son texte droit
    x_s = max(R, d2 / 2) + u * 1.3
    for y in (-s / 2, s / 2):
        D.rappel_h(y, R * 0.5, x_s)
    D.cote_v(x_s, -s / 2, s / 2, _txt_cote("s", "", v.get("s"), u), couleur=NR if P["nr_s"] else ENCRE, cote="droite")
    # d_2 : cote horizontale sous la rondelle, assez bas pour que son texte (au-dessus du trait) ne morde pas le cercle
    y_d2 = d2 / 2 + u * 1.6
    for x in (-d2 / 2, d2 / 2):
        D.rappel_v(x, 0.0, y_d2)
    D.cote_h(-d2 / 2, d2 / 2, y_d2, _txt_cote("d", "2", v.get("d2"), u), couleur=NR if P["nr_d2"] else ENCRE)
    # d_m : un renvoi depuis le cercle mixte, vers le haut à droite (il passe avant le trait de rappel du plat)
    a = math.radians(-62)
    x0, y0 = dm / 2 * math.cos(a), dm / 2 * math.sin(a)
    D.renvoi(x0, y0, x0 + u * 0.6, -W / 2 - u * 1.1, _txt_cote("d", "m", v.get("dm"), u), couleur=ACCENT)
    titre = (f"vue de tête : surplat {_mm(s)} mm" + (" (schéma)" if P["nr_s"] else "") + f", rondelle {_mm(d2)} mm, d_m {_mm(dm)} mm"
             + (f", marquage « {' '.join(lignes)} »" if lignes else ""))
    return D.svg(titre)
