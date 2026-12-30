# -*- coding: utf-8 -*-
"""L'encart « LA GORGE » (SVG) et la carte des taux (HTML) : l'encart montre
la section du cordon gouvernant — les deux pièces coupées, le cordon d'angle,
la pénétration partielle ou la pleine pénétration — et les composantes σ⊥,
τ⊥, τ∥ au point le plus chargé (EN 1993-1-8 fig. 4.5), avec le signe de σ⊥
(sortante : traction, entrante : compression).

Les vues des configurations (plan de joint, coupes, élévations) vivent dans
``schemas.py``, sur le kit de dessin des assemblages. Ici reste un petit
canevas SVG en pixels (hachures, flèches, textes à halo) pour l'encart.
Palette : pièces #F1F5F9 / #E2E8F0, trait #111827, hachures #6B7280, cordon
#D98A00, efforts #9C3341, taux vert / vert foncé / rouge (les seuils du site : affichage.bande).
"""
import textwrap
import itertools
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .affichage import bande, taux_texte

ENCRE, TRAIT, PIECE_A, PIECE_B, CORDON, EFFORT = "#111827", "#111827", "#E2E8F0", "#F1F5F9", "#D98A00", "#9C3341"
HACH, COTE, MUT, FOND = "#6B7280", "#374151", "#6B7280", "#FFFFFF"
OK, ATT, NOK = "#2E7D46", "#D98A00", "#9C3341"
POLICE = 'font-family="Inter, Segoe UI, Arial, sans-serif"'
_compteur = itertools.count(1)


def _fmt(v: float, n: int = 1) -> str:
    """Un nombre de l'encart : milliers séparés, virgule, signe moins typographique « − », jamais « −0,0 » (un zéro
    signé du calcul, τ⊥ = −6·10⁻¹⁵, s'écrivait « -0,0 »)."""
    t = f"{v:,.{n}f}".replace(",", " ").replace(".", ",")
    if t.startswith("-") and not t.strip("-0, "):
        t = t[1:]
    return t.replace("-", "−")


def _larg(t: str, taille: float) -> float:
    """Largeur estimée d'un texte (px) : 0,56 em par caractère."""
    return 0.56 * taille * len(t) + 2


# la bande 95–100 % : le vert foncé du site (charte.css, --att), comme la pastille de l'écran
VERT_FONCE = "#15803D"


def couleur_taux(t: Optional[float]) -> str:
    """La couleur d'un taux, sur le SEUL jeu de seuils du module, celui du site (``affichage.bande`` : vert en dessous de
    95 %, vert foncé de 95 à 100 %, rouge au-delà). Avant (constat du 03/12/2026) : vert jusqu'à 70 %, un dégradé vers
    l'ocre, rouge dès 100 % pile — un troisième jeu de seuils, et un 100,0 % admis peint en rouge."""
    return {"c": MUT, "p": OK, "f": VERT_FONCE, "r": NOK}[bande(t)]


class Canevas:
    """Un repère mm → px (y vers le haut), origine et échelle communes à tout le dessin."""

    def __init__(self, largeur_px: int, hauteur_px: int, xmin: float, xmax: float, ymin: float, ymax: float, marge: float = 40.0):
        self.W, self.H = largeur_px, hauteur_px
        self.ech = min((largeur_px - 2 * marge) / max(1e-9, xmax - xmin), (hauteur_px - 2 * marge) / max(1e-9, ymax - ymin))
        self.x0 = marge + ((largeur_px - 2 * marge) - (xmax - xmin) * self.ech) / 2 - xmin * self.ech
        self.y0 = marge + ((hauteur_px - 2 * marge) - (ymax - ymin) * self.ech) / 2 + ymax * self.ech
        self.p = f"s{next(_compteur)}_"
        self.out: List[str] = []

    def X(self, x: float) -> float:
        return self.x0 + x * self.ech

    def Y(self, y: float) -> float:
        return self.y0 - y * self.ech

    # ---------------------------------------------------------------- primitives
    def _defs(self) -> str:
        p = self.p
        return (f'<defs><pattern id="{p}hA" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">'
                f'<line x1="0" y1="0" x2="0" y2="7" stroke="{HACH}" stroke-width="0.7"/></pattern>'
                f'<pattern id="{p}hB" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(-45)">'
                f'<line x1="0" y1="0" x2="0" y2="7" stroke="{HACH}" stroke-width="0.7"/></pattern>'
                f'<pattern id="{p}hW" patternUnits="userSpaceOnUse" width="3.5" height="3.5" patternTransform="rotate(45)">'
                f'<line x1="0" y1="0" x2="0" y2="3.5" stroke="#8A5A00" stroke-width="0.8"/></pattern></defs>')

    def polygone(self, pts, fill=PIECE_B, stroke=TRAIT, sw=1.3, dash=None, opacity=1.0, hachure: Optional[str] = None):
        """Polygone en mm ; hachure "A" / "B" (pièces coupées) ou "W" (cordon coupé)."""
        d = " ".join(f"{self.X(x):.1f},{self.Y(y):.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<polygon points="{d}" fill="{fill}" stroke="none" fill-opacity="{opacity}"/>')
        if hachure:
            self.out.append(f'<polygon points="{d}" fill="url(#{self.p}h{hachure})" stroke="none"/>')
        self.out.append(f'<polygon points="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da} stroke-linejoin="round"/>')

    def ligne(self, p, q, stroke=TRAIT, sw=1.0, dash=None, cap="butt"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<line x1="{self.X(p[0]):.1f}" y1="{self.Y(p[1]):.1f}" x2="{self.X(q[0]):.1f}" y2="{self.Y(q[1]):.1f}" '
                        f'stroke="{stroke}" stroke-width="{sw}"{da} stroke-linecap="{cap}"/>')

    def texte(self, x, y, t, taille=11, fill=ENCRE, anc="middle", gras=False, dx=0.0, dy=0.0, rot=None, boite=False):
        self.texte_px(self.X(x) + dx, self.Y(y) + dy, t, taille, fill, anc, gras, rot, boite)

    def texte_px(self, px, py, t, taille=11, fill=ENCRE, anc="middle", gras=False, rot=None, boite=False):
        g = ' font-weight="600"' if gras else ""
        tr = f' transform="rotate({rot} {px:.1f} {py:.1f})"' if rot is not None else ""
        if boite:
            w = _larg(t, taille)
            bx = px - w / 2 if anc == "middle" else (px - 2 if anc == "start" else px - w + 2)
            self.out.append(f'<rect x="{bx:.1f}" y="{py - taille * 0.85:.1f}" width="{w:.1f}" height="{taille * 1.15:.1f}" rx="2" '
                            f'fill="{FOND}" fill-opacity="0.92"{tr}/>')
        self.out.append(f'<text x="{px:.1f}" y="{py:.1f}" font-size="{taille}" fill="{fill}" text-anchor="{anc}"{g}{tr}>{t}</text>')

    def fleche(self, p, q, label="", stroke=EFFORT, sw=2.2, taille=11.5, cote=+1):
        """Flèche droite de p vers q (mm), pointe en q ; libellé sur le côté ``cote``
        (+1 : à droite d'une flèche verticale, au-dessus d'une horizontale)."""
        self.fleche_px(self.X(p[0]), self.Y(p[1]), self.X(q[0]), self.Y(q[1]), label, stroke, sw, taille, cote)

    def fleche_px(self, x1, y1, x2, y2, label="", stroke=EFFORT, sw=2.2, taille=11.5, cote=+1):
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        ux, uy = dx / L, dy / L
        h = 9.0
        bx, by = x2 - ux * h, y2 - uy * h
        self.out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        self.out.append(f'<polygon points="{x2:.1f},{y2:.1f} {bx - uy * 4.2:.1f},{by + ux * 4.2:.1f} {bx + uy * 4.2:.1f},{by - ux * 4.2:.1f}" fill="{stroke}"/>')
        if not label:
            return
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if abs(uy) >= abs(ux):                      # flèche verticale : libellé à côté du fût
            self.texte_px(mx + cote * 9, my + 4, label, taille, stroke, "start" if cote > 0 else "end", True, boite=True)
        else:                                       # horizontale : au-dessus (cote +1) ou au-dessous
            self.texte_px(mx, my - 8 if cote > 0 else my + taille + 4, label, taille, stroke, "middle", True, boite=True)

    def symbole_normal(self, c, label="", sortant=True, stroke=EFFORT, taille=11.5, cote=+1):
        """⊙ (vers le lecteur) ou ⊗ (loin du lecteur) : effort normal au dessin."""
        cx, cy = self.X(c[0]), self.Y(c[1])
        self.out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="#fff" stroke="{stroke}" stroke-width="2"/>')
        if sortant:
            self.out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="{stroke}"/>')
        else:
            self.out.append(f'<path d="M{cx - 4:.1f},{cy - 4:.1f}L{cx + 4:.1f},{cy + 4:.1f}M{cx - 4:.1f},{cy + 4:.1f}L{cx + 4:.1f},{cy - 4:.1f}" stroke="{stroke}" stroke-width="2"/>')
        if label:
            self.texte_px(cx + cote * 12, cy + 4, label, taille, stroke, "start" if cote > 0 else "end", True, boite=True)

    def titre(self, t: str, sous: str = ""):
        self.texte_px(10, 15, t, 10.5, ENCRE, "start", True)
        if sous:
            self.texte_px(self.W - 10, 15, sous, 9.5, MUT, "end")

    def svg(self, fond: Optional[str] = FOND, cadre: bool = True) -> str:
        bg = f'<rect width="{self.W}" height="{self.H}" fill="{fond}"/>' if fond else ""
        fr = f'<rect x="0.5" y="0.5" width="{self.W - 1}" height="{self.H - 1}" fill="none" stroke="#CBD5E1" stroke-width="1"/>' if cadre else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.W} {self.H}" width="100%" style="max-width:{self.W}px;display:block" '
                f'{POLICE} font-size="11">' + bg + self._defs() + "".join(self.out) + fr + "</svg>")


# ====================================================================== encart « la gorge »
def encart_gorge(res: Dict, W: int = 320, H: int = 330) -> str:
    """La section du cordon gouvernant : les deux pièces coupées (hachurées),
    le triangle du cordon, le plan de gorge a (interrompu), σ⊥ normale à ce
    plan, τ⊥ dans ce plan, τ∥ le long du cordon (⊙ vers soi / ⊗), puis les
    valeurs et le critère de la méthode choisie."""
    g = res.get("gouvernant")
    cv = Canevas(W, H, 0, 100, 0, 100, marge=8)
    cv.titre("LA GORGE AU POINT GOUVERNANT")
    if not g:
        cv.texte(50, 55, "pas de cordon gouvernant", 10.5, ENCRE)
        return cv.svg()
    a = g["a"]
    cord = next((c for c in res.get("cordons", []) if c["nom"] == g["cordon"]), {})
    bout = bool(cord.get("bout_a_bout"))
    pleine = bool(cord.get("pleine"))
    t_piece = float(cord.get("t_piece") or a)
    coplanaire = pleine and res.get("config") == "C7"
    nom_ch = cord.get("chaine") or g["cordon"]
    sp, tp, tpar = g["sigma_perp"], g["tau_perp"], g["tau_par"]
    if coplanaire:
        # bout à bout coplanaire à pleine pénétration : le V sur toute l'épaisseur, la « gorge » est la section du plat
        cv.polygone([(4, 50), (48, 50), (42, 78), (4, 78)], PIECE_A, hachure="A")
        cv.polygone([(52, 50), (96, 50), (96, 78), (58, 78)], PIECE_B, hachure="B")
        cv.polygone([(48, 50), (52, 50), (58, 78), (42, 78)], CORDON, TRAIT, 0.8, hachure="W")
        cv.ligne((50, 50), (50, 78), ENCRE, 1.1, "3 2")
        cv.texte(50, 52, f"t = {_fmt(t_piece, 0)}", 9.5, ENCRE, "start", dx=10, dy=4, boite=True)
        mx, my = 50.0, 66.0
        cv.fleche((mx, my), (mx + (20 if sp >= 0 else -20), my), "σ⊥", EFFORT, 2.0, 10.5, cote=+1)
        cv.fleche((mx, my), (mx, my + (14 if tp >= 0 else -14)), "τ⊥", EFFORT, 2.0, 10.5, cote=+1)
        cv.symbole_normal((mx, my), "", tpar >= 0)
        cv.texte(50, 44, "pleine pénétration : la soudure vaut le plat, gorge = t", 9, MUT)
    elif pleine:
        # pièce debout soudée à pleine pénétration : toute l'épaisseur t est soudée, la « gorge » est la section de la pièce à sa racine
        cv.polygone([(4, 30), (70, 30), (70, 42), (4, 42)], PIECE_A, hachure="A")
        cv.polygone([(16, 54), (30, 54), (30, 96), (16, 96)], PIECE_B, hachure="B")
        cv.polygone([(8, 42), (38, 42), (30, 50), (30, 54), (16, 54), (16, 50)], CORDON, TRAIT, 0.9, hachure="W")
        cv.ligne((16, 42), (30, 42), ENCRE, 1.2, "3 2")
        cv.texte(30, 42, f"gorge = t = {_fmt(t_piece, 0)}", 9.5, ENCRE, "start", dx=10, dy=-4, boite=True)
        cv.texte(10, 35, "A", 9.5, MUT)
        cv.texte(23, 80, "B", 9.5, MUT)
        mx, my = 23.0, 42.0
        cv.symbole_normal((mx, my), "", tpar >= 0)
        q = (mx, my + (17 if sp >= 0 else -14))
        if sp >= 0:
            cv.fleche((mx, my + 3), q, "", EFFORT, 2.0)
        else:
            cv.fleche((mx, my - 3), q, "", EFFORT, 2.0)
        cv.texte(q[0], q[1], "σ⊥", 10.5, EFFORT, "start", True, dx=5, dy=(4 if sp >= 0 else -2), boite=True)
        q2 = (mx + (19 if tp >= 0 else -19), my)
        cv.fleche((mx + (3 if tp >= 0 else -3), my), q2, "", EFFORT, 2.0)
        cv.texte(q2[0], q2[1], "τ⊥", 10.5, EFFORT, "start" if tp >= 0 else "end", True, dx=(4 if tp >= 0 else -4), dy=-5, boite=True)
        cv.texte(39, 62, "τ∥", 10.5, EFFORT, "middle", True, boite=True)
        cv.texte(98, 90, nom_ch, 9.5, ENCRE, "end", True)
        cv.texte(98, 84, g["position"], 9.5, MUT, "end")
        cv.texte(98, 76, "η = " + taux_texte(g["taux"]), 11, couleur_taux(g["taux"]), "end", True)
        cv.texte(98, 68, "pleine pénétration", 9, MUT, "end")
        cv.texte(98, 62, "la soudure vaut la pièce", 9, MUT, "end")
    elif bout:
        # pénétration partielle : deux plats bout à bout, la gorge = la pénétration, normale à l'effort
        cv.polygone([(4, 50), (47, 50), (47, 78), (4, 78)], PIECE_A, hachure="A")
        cv.polygone([(53, 50), (96, 50), (96, 78), (53, 78)], PIECE_B, hachure="B")
        cv.polygone([(42, 78), (58, 78), (50, 62)], CORDON, TRAIT, 0.8, hachure="W")
        cv.ligne((50, 62), (50, 78), ENCRE, 1.1, "3 2")
        cv.texte(50, 64, f"p = a = {_fmt(cord.get('bande') or a, 1)}", 9.5, ENCRE, "start", dx=8, dy=4, boite=True)
        mx, my = 50.0, 70.0
        cv.fleche((mx, my), (mx + (20 if sp >= 0 else -20), my), "σ⊥", EFFORT, 2.0, 10.5, cote=+1)
        cv.fleche((mx, my), (mx, my + (16 if tp >= 0 else -16)), "τ⊥", EFFORT, 2.0, 10.5, cote=+1)
        cv.symbole_normal((mx, my), "", tpar >= 0)
        cv.texte(50, 44, "bout à bout, pénétration partielle : gorge ⊥ à N", 9, MUT)
    else:
        # pièce A horizontale en bas (support), pièce B debout, cordon dans le dièdre
        cv.polygone([(4, 30), (70, 30), (70, 42), (4, 42)], PIECE_A, hachure="A")
        cv.polygone([(16, 42), (30, 42), (30, 96), (16, 96)], PIECE_B, hachure="B")
        z = 34.0
        cv.polygone([(30, 42), (30 + z, 42), (30, 42 + z)], CORDON, TRAIT, 0.9, hachure="W")
        mx, my = 30 + z / 2, 42 + z / 2                       # milieu de la face du cordon
        cv.ligne((30, 42), (mx, my), ENCRE, 1.2, "3 2")       # le plan de gorge
        cv.texte(30 + z / 4, 42 + z / 4, f"a = {_fmt(a, 1)}", 9.5, ENCRE, "start", dx=6, dy=-3, boite=True)
        cv.texte(10, 35, "A", 9.5, MUT)
        cv.texte(23, 72, "B", 9.5, MUT)
        L = 17.0
        s1 = 1 if sp >= 0 else -1
        s2 = 1 if tp >= 0 else -1
        # σ⊥ normale au plan de gorge, depuis la face du cordon : sortante (traction) ou entrante (compression)
        q = (mx + L * 0.707, my - L * 0.707)
        if s1 > 0:
            cv.fleche((mx, my), q, "", EFFORT, 2.0)
        else:
            cv.fleche(q, (mx, my), "", EFFORT, 2.0)
        cv.texte(q[0], q[1], "σ⊥", 10.5, EFFORT, "start", True, dx=5, dy=4, boite=True)
        q2 = (mx + L * 0.707, my + L * 0.707)
        if s2 > 0:
            cv.fleche((mx, my), q2, "", EFFORT, 2.0)
        else:
            cv.fleche(q2, (mx, my), "", EFFORT, 2.0)
        cv.texte(q2[0], q2[1], "τ⊥", 10.5, EFFORT, "start", True, dx=5, dy=4, boite=True)
        cv.symbole_normal((mx, my), "", tpar >= 0)
        cv.texte(39, 74, "τ∥", 10.5, EFFORT, "middle", True, boite=True)
        cv.texte(98, 90, nom_ch, 9.5, ENCRE, "end", True)
        cv.texte(98, 84, g["position"], 9.5, MUT, "end")
        cv.texte(98, 76, "η = " + taux_texte(g["taux"]), 11, couleur_taux(g["taux"]), "end", True)
    # les valeurs
    lignes = [(f"σ⊥ = {_fmt(sp)}   τ⊥ = {_fmt(tp)}   τ∥ = {_fmt(tpar)} N/mm²", 9.5, ENCRE),
              (f"{'traction' if sp >= 0 else 'compression'} sur la gorge · τ∥ {'⊙ vers soi' if tpar >= 0 else '⊗ vers le fond'} · |f| = {_fmt(g['f'], 0)} N/mm", 8.8, MUT),
              (f"σ_c = √(σ⊥² + 3(τ⊥² + τ∥²)) = {_fmt(g['sigma_c'])} N/mm²", 9.5, ENCRE)]
    crit = g.get("critere", "")
    if crit:
        # (lot DH, étape 4, reliquat 42) le critère entier, renvoyé à la ligne au-delà de 72 caractères (il était coupé)
        lignes += [(t, 9.0, ENCRE) for t in textwrap.wrap(crit, 72)]
    a_droite = coplanaire or (bout and not pleine)                    # pas d'étiquettes à droite du dessin : une ligne de plus
    if a_droite:
        lignes.append((f"{nom_ch} · {g['position']} · η = {taux_texte(g['taux'])}", 10, couleur_taux(g["taux"])))
    for i, (t, taille, coul) in enumerate(lignes):
        cv.texte(50, 24 - i * 6.3, t, taille, coul, "middle", gras=(i == len(lignes) - 1 and a_droite))
    return cv.svg()


# ====================================================================== la légende des dessins
def legende() -> str:
    return ("Pièces au trait fort, sections hachurées, lignes de rupture où la pièce continue · cordons en bande ocre à leur taille a·√2, "
            "symbole de soudure EN 22553 (a : gorge, s : pénétration), interrompu gris : cordon qui ne compte pas · ◉ point gouvernant et son taux · "
            "G centre des gorges, R point de référence · flèches rouges : efforts dans le sens saisi (⊙ vers soi, ⊗ vers le fond, ⇒ vecteur moment, "
            "flèche courbe : moment dans le plan) · cotes en mm · encart : les composantes sur la gorge, EN 1993-1-8 fig. 4.5")
