# -*- coding: utf-8 -*-
"""Les dessins du module « Rigidité du sol » : les graphiques de l'écran Streamlit (modules/rigidite_sol.py, tracés par
matplotlib) refaits en SVG — axes, graduations, quadrillage, légendes — et les coupes à l'échelle (semelle sur son
profil, sondages côte à côte, plat en béton).

Rien n'est calculé ici : chaque série vient du moteur (sol/rigidite.py : donnees_diffusion, k_fonction_B, donnees_cpt,
theories, abaque, plat) ; ce fichier choisit les échelles et dessine. Les couleurs sont celles de l'écran Streamlit
(Δσ rouge, σ'v0 ardoise, critère vert, nappe bleue, k violet, qc bleu, fs ambre, Ic sarcelle) ; les traits, les cotes
et les textes suivent les dessins du garde-corps et de la poutre (encre #15181F, cotes grises, police système).

Tout texte qui vient de la note (nom de sondage, type de sol) est échappé ici.
"""
import math
import re
from dataclasses import dataclass
from html import escape, unescape
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rdm import placement as PL

from . import commun as C
from . import dessin_formats as DF
from .traits import centieme as _f

ENCRE, GRILLE, AXE, DOUX = "#15181F", "#E8EBF0", "#7F8C9A", "#5B6576"
ROUGE, ARDOISE, VERT, AMBRE, BLEU, VIOLET, BLEU_QC, SARCELLE = ("#b91c1c", "#334155", "#059669", "#b45309", "#2563eb", "#7c3aed",
                                                                 "#1d4ed8", "#0f766e")
BETON, MORTIER, PLAT = "#E6EAEF", "#D9CBB0", "#9AA6B5"
POLICE = "system-ui,Arial,sans-serif"


# ------------------------------------------------------------------ petits outils
# (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026) l'arrondi COMMUN : ce fichier arrondissait AU
# PAIR (« f"{x:,.{nd}f}" » : 2,005 m s'écrivait « 2 », 37,5 MPa « 38 ») et écrivait ses saisies avec les décimales d'un
# résultat. ``nombre`` est l'écrivain de l'écran (``commun.saisie(x, 0, nd)`` : demi vers l'extérieur, sans zéros
# inutiles, milliers à l'espace fine, le signe « − ») ; chaque appel est CLASSÉ — une SAISIE ``nombre(x, SAISIE)`` (ce
# que l'état garde), une COTE saisie ``_cote``, un RÉSULTAT ``nombre(x, nd)``, un MODULE selon sa nature ``_module``
SAISIE = 3                  # les décimales d'une saisie relue (la règle du site : commun.saisie, trois au plus)


def nombre(x: float, nd: int = 2) -> str:
    """Un nombre à la française pour une graduation ou une étiquette : virgule, espace fine des milliers, zéros inutiles
    retirés, arrondi demi vers l'extérieur à ``nd`` décimales au plus (``commun.saisie(x, 0, nd)``)."""
    return C.saisie(x, 0, nd)


def module(M: float) -> str:
    """Un module M CALCULÉ dans un dessin (M = a × qc, Robertson, sa borne haute) : entier à partir de 10 MPa, au dixième
    de 1 à 10, au centième en dessous — « M = 1 MPa » se lisait pareil pour 0,5 et pour 1,4 MPa (premier essai sans
    frottement, 03/12/2026)."""
    return nombre(M, 0 if M >= 10 else (1 if M >= 1 else 2))


def _module(x: Dict, M: float) -> str:
    """Le module d'une couche selon sa NATURE (décision du bureau du 19/12/2026, D9 a) : SAISI (la couche le porte :
    ``M_saisi``) tel que gardé, « M = 37,125 MPa » ; CALCULÉ par la règle du dessin (``module``)."""
    return nombre(M, SAISIE) if x.get("M_saisi") else module(M)


def _m(t: str) -> str:
    """Un texte FIXE du dessin (jamais un nom venu de la note) avec ses indices écrits en indice : « q_net » → q puis
    « net » abaissé et réduit, « σ'v0 » → σ' puis « v0 » en indice. Le décalage vertical est rendu par des tspan
    imbriqués (dy), lus par tous les navigateurs."""
    morceaux = re.split(r"(_[A-Za-z0-9]+)", t.replace("σ'v0", "σ'_v0"))
    out, ouverts = "", 0
    for m in morceaux:
        if m.startswith("_") and len(m) > 1:
            out += f'<tspan font-size="76%" dy="3.5">{m[1:]}</tspan><tspan dy="-3.5">'
            ouverts += 1
        else:
            out += m
    return out + "</tspan>" * ouverts


def _txt(x, y, t, taille=13.0, ancre="middle", couleur=ENCRE, gras=False, extra="") -> str:
    poids = ' font-weight="600"' if gras else ""
    return (f'<text x="{_f(x)}" y="{_f(y)}" text-anchor="{ancre}" font-size="{_f(taille)}" fill="{couleur}" '
            f'font-family="{POLICE}"{poids}{extra}>{t}</text>')


def _ligne(x1, y1, x2, y2, couleur=ENCRE, ep=1.0, tirets="", extra="") -> str:
    d = f' stroke-dasharray="{tirets}"' if tirets else ""
    return f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{couleur}" stroke-width="{_f(ep)}"{d}{extra}/>'


def _poly(points: Sequence[Tuple[float, float]], couleur, ep=1.5, tirets="", fond="none", opacite=1.0) -> str:
    if not points:
        return ""
    p = " ".join(f"{_f(x)},{_f(y)}" for x, y in points)
    d = f' stroke-dasharray="{tirets}"' if tirets else ""
    o = f' fill-opacity="{_f(opacite)}"' if fond != "none" and opacite != 1.0 else ""
    trait = f'stroke="{couleur}" stroke-width="{_f(ep)}"' if couleur != "none" else 'stroke="none"'
    return f'<polyline points="{p}" fill="{fond}"{o} {trait}{d} stroke-linejoin="round" stroke-linecap="round"/>'


def _pas(etendue: float, n: int) -> float:
    brut = etendue / max(n, 1)
    p = 10 ** math.floor(math.log10(brut))
    for m in (1, 2, 2.5, 5, 10):
        if brut <= m * p * (1 + 1e-9):
            return m * p
    return 10 * p


def graduations(lo: float, hi: float, n: int = 5) -> List[float]:
    """Des graduations « rondes » (1, 2, 2,5 ou 5 × 10ⁿ) qui couvrent [lo ; hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        hi = lo + 1.0
    s = _pas(hi - lo, n)
    a = math.floor(lo / s + 1e-9)
    b = math.ceil(hi / s - 1e-9)
    return [round(k * s, 10) for k in range(a, b + 1)]


def _nd(pas: float) -> int:
    """Le nombre de décimales d'une graduation de pas donné."""
    for nd in range(0, 5):
        if abs(round(pas * 10 ** nd) - pas * 10 ** nd) < 1e-6:
            return nd
    return 4


class Cadre:
    """Un graphique : un rectangle (x0, y0, l, h) en unités du dessin, deux échelles, l'axe vertical éventuellement
    retourné (la profondeur croît vers le bas), l'axe horizontal éventuellement logarithmique."""

    def __init__(self, x0, y0, l, h, xlo, xhi, ylo, yhi, y_bas=False, x_log=False):
        self.x0, self.y0, self.l, self.h = x0, y0, l, h
        self.xlo, self.xhi, self.ylo, self.yhi = xlo, xhi, ylo, yhi
        self.y_bas, self.x_log = y_bas, x_log

    def X(self, v: float) -> float:
        if self.x_log:
            a, b = math.log10(self.xlo), math.log10(self.xhi)
            return self.x0 + (math.log10(max(v, self.xlo)) - a) / (b - a) * self.l
        return self.x0 + (v - self.xlo) / (self.xhi - self.xlo) * self.l

    def Y(self, v: float) -> float:
        t = (v - self.ylo) / (self.yhi - self.ylo)
        return self.y0 + (t if self.y_bas else 1 - t) * self.h

    def clip(self, ident: str) -> str:
        return (f'<clipPath id="{ident}"><rect x="{_f(self.x0)}" y="{_f(self.y0)}" width="{_f(self.l)}" height="{_f(self.h)}"/>'
                f'</clipPath>')

    def axes(self, gx: Optional[List[float]], gy: Optional[List[float]], titre_x="", titre_y="", nd_x=None, nd_y=None,
             etiquettes_y=True, taille=12.0, ecart_y=48.0, bords=False) -> str:
        """Le quadrillage, le cadre, les graduations chiffrées, les titres des axes (``ecart_y`` : celui de l'axe vertical, à
        gauche du cadre) ; ``bords`` : la première et la dernière graduation s'écrivent en dedans du cadre (des panneaux
        serrés : le « 20 » de l'un ne touche pas le « 0 » du suivant)."""
        out = [f'<rect x="{_f(self.x0)}" y="{_f(self.y0)}" width="{_f(self.l)}" height="{_f(self.h)}" fill="#fff"/>']
        if gx:
            ndx = nd_x if nd_x is not None else _nd(gx[1] - gx[0] if len(gx) > 1 else 1)
            for v in gx:
                x = self.X(v)
                if self.x0 - .5 <= x <= self.x0 + self.l + .5:
                    out.append(_ligne(x, self.y0, x, self.y0 + self.h, GRILLE, 1))
                    out.append(_ligne(x, self.y0 + self.h, x, self.y0 + self.h + 5, AXE, 1))
                    ancre = "middle" if not bords else ("start" if x < self.x0 + 3 else ("end" if x > self.x0 + self.l - 3 else "middle"))
                    out.append(_txt(x, self.y0 + self.h + 19, nombre(v, ndx), taille, ancre, DOUX))
        if gy:
            ndy = nd_y if nd_y is not None else _nd(gy[1] - gy[0] if len(gy) > 1 else 1)
            for v in gy:
                y = self.Y(v)
                if self.y0 - .5 <= y <= self.y0 + self.h + .5:
                    out.append(_ligne(self.x0, y, self.x0 + self.l, y, GRILLE, 1))
                    out.append(_ligne(self.x0 - 5, y, self.x0, y, AXE, 1))
                    if etiquettes_y:
                        out.append(_txt(self.x0 - 8, y + 4, nombre(v, ndy), taille, "end", DOUX))
        out.append(f'<rect x="{_f(self.x0)}" y="{_f(self.y0)}" width="{_f(self.l)}" height="{_f(self.h)}" fill="none" '
                   f'stroke="{AXE}" stroke-width="1"/>')
        if titre_x:
            out.append(_txt(self.x0 + self.l / 2, self.y0 + self.h + 40, titre_x, taille + 0.5, couleur=ENCRE))
        if titre_y:
            xt, yt = self.x0 - ecart_y, self.y0 + self.h / 2
            out.append(_txt(xt, yt, titre_y, taille + 0.5, couleur=ENCRE, extra=f' transform="rotate(-90 {_f(xt)} {_f(yt)})"'))
        return "".join(out)


def _legende(x, y, entrees: List[Tuple[str, str]], largeur=None, taille=12.0, ancre_droite=True) -> str:
    """Une légende encadrée : [(échantillon SVG à dessiner dans 26 × 12, texte)] ; (x, y) est le coin haut droit
    (ou gauche)."""
    larg = largeur or max(120.0, max(len(t) for _, t in entrees) * taille * 0.53 + 46)
    h = 10 + len(entrees) * (taille + 7)
    x0 = x - larg if ancre_droite else x
    out = [f'<rect x="{_f(x0)}" y="{_f(y)}" width="{_f(larg)}" height="{_f(h)}" rx="6" fill="#fff" fill-opacity=".94" '
           f'stroke="{GRILLE}" stroke-width="1"/>']
    for i, (ech, t) in enumerate(entrees):
        yy = y + 8 + i * (taille + 7) + taille / 2
        out.append(f'<g transform="translate({_f(x0 + 10)} {_f(yy - 6)})">{ech}</g>')
        out.append(_txt(x0 + 44, yy + taille * 0.35, t, taille, "start"))
    return "".join(out)


def _legende_plate(x0, y, entrees: List[Tuple[str, str]], colonnes: int = 2, lcol: float = 300.0, taille: float = 11.5) -> str:
    """Une légende SANS cadre, sous le graphique, en colonnes : elle ne cache aucune courbe."""
    out = []
    for i, (ech, t) in enumerate(entrees):
        x, yy = x0 + (i % colonnes) * lcol, y + (i // colonnes) * (taille + 7)
        out.append(f'<g transform="translate({_f(x)} {_f(yy - 6)})">{ech}</g>' + _txt(x + 34, yy + taille * 0.35, t, taille, "start"))
    return "".join(out)


def _ech_trait(couleur, ep=2.0, tirets="") -> str:
    return _ligne(0, 6, 26, 6, couleur, ep, tirets)


def _ech_aire(couleur, opacite=.18, bord="") -> str:
    b = f' stroke="{bord}" stroke-width="1.4"' if bord else ""
    return f'<rect x="0" y="0" width="26" height="12" rx="2" fill="{couleur}" fill-opacity="{_f(opacite)}"{b}/>'


def _svg(ident: str, l: float, h: float, corps: str, label: str, defs: str = "") -> str:
    d = f"<defs>{defs}</defs>" if defs else ""
    return (f'<svg id="{escape(ident)}" class="sol-graphe" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(l)} {_f(h)}" '
            f'width="100%" role="img" aria-label="{escape(label)}">{d}{corps}</svg>')


def _boite(x, y, lignes: Sequence[str], couleur, fond, taille=12.0, ancre="end") -> str:
    """Une étiquette encadrée (un texte d'une ou deux lignes posé sur un fond clair), comme les annotations de l'écran
    Streamlit ; ``y`` : le bas du cadre."""
    larg = max(C.largeur_ecran(t, taille, True) for t in lignes) + 12
    x0 = x - larg if ancre == "end" else (x - larg / 2 if ancre == "middle" else x)
    h = taille + 8 + (taille + 4) * (len(lignes) - 1)
    return (f'<rect x="{_f(x0)}" y="{_f(y - taille - 5)}" width="{_f(larg)}" height="{_f(h)}" rx="4" fill="{fond}" stroke="{couleur}" stroke-width=".8"/>'
            + "".join(_txt(x0 + larg / 2, y - 1 + (taille + 4) * i, escape(t), taille, couleur=couleur, gras=True) for i, t in enumerate(lignes)))


def _coupe_nom(nom: str, n: int = 24) -> str:
    nom = nom or "—"
    return nom if len(nom) <= n else nom[:n - 1].rstrip() + "…"


def _nappe(x, y, couleur=BLEU, taille=11.0) -> str:
    """Le symbole de la nappe : un triangle pointe en bas posé sur le niveau, et le mot « nappe »."""
    return (f'<path d="M{_f(x - 6)} {_f(y - 10)} L{_f(x + 6)} {_f(y - 10)} L{_f(x)} {_f(y)} Z" fill="none" stroke="{couleur}" '
            f'stroke-width="1.3"/>' + _ligne(x - 4, y + 3, x + 4, y + 3, couleur, 1.1) + _ligne(x - 2, y + 6, x + 2, y + 6, couleur, 1.1)
            + _txt(x + 10, y - 2, "nappe", taille, "start", couleur))


# ------------------------------------------------------------------ les deux compositions
@dataclass(frozen=True)
class Feuille:
    """(étape 5, E2b) La feuille d'une COMPOSITION : sa largeur, sa hauteur (celle qu'une vue vise) ; ``etroite`` : le
    téléphone — la légende sous le graphique en une colonne, un titre ou une valeur longue sur deux lignes, la hauteur
    libre. Le plus petit texte d'une vue (11 unités sur la large, 10,5 sur l'étroite) fait 9 px au moins à l'écran.
    ``nue`` : sans titre — la page de la note PDF qui porte le dessin le dit déjà."""
    l: float
    h: float
    etroite: bool = False
    nue: bool = False


LARGE, DEBOUT, ETROITE = Feuille(700.0, 650.0), Feuille(700.0, 510.0), Feuille(400.0, 640.0, True)


def ecran(dessin: Callable, ident: str, *args, **mots) -> str:
    """Une vue de l'écran et ses trois compositions (``dessin_formats``) : ``dessin`` (``diffusion``, ``coupe``…) sur la
    feuille large, sur la basse (la tablette debout) et sur l'étroite."""
    large, debout, etroit = (dessin(f"{ident}_{nom}", *args, F=F, **mots) for nom, F in (("l", LARGE), ("m", DEBOUT), ("e", ETROITE)))
    m = re.search(r'aria-label="([^"]*)"', large)
    return DF.deux(ident, unescape(m.group(1)) if m else "", large, etroit, classe="sol-graphe", moyen=debout)


def _titre(F: Feuille, y: float, texte: str, taille: float = 13.5) -> Tuple[str, float]:
    """Le titre du dessin (texte brut, échappé ici) au milieu de la feuille, replié à sa largeur : (svg, y de sa dernière ligne)."""
    if F.nue:
        return "", y - 16.0
    out = ""
    for i, li in enumerate(C.replier(texte, F.l - 12, taille * 0.92, True)):
        y += taille * 1.25 if i else 0.0
        out += _txt(F.l / 2, y, escape(li), taille, gras=True)
    return out, y


def _placeur() -> PL.Placeur:
    """La règle de place libre (``rdm.placement``) à la métrique de l'écran."""
    return PL.Placeur(C.largeur_ecran)


def _pose(P: PL.Placeur, texte: str, taille: float, candidats, couleur=ENCRE, gras=False, brut: str = "") -> str:
    """Un texte à la première place libre (à défaut : à la première demandée) ; ``brut`` : son écriture SVG (indices)."""
    q = P.placer(texte, taille, candidats, gras=gras)
    x, y, ancre = (q.x, q.y, q.ancre) if q else candidats[0]
    return _txt(x, y, brut or escape(texte), taille, ancre, couleur, gras)


# ------------------------------------------------------------------ 1 · la diffusion de la contrainte (modes 1 et 2)
def _encre_sur(couleur: str) -> str:
    """L'encre lisible sur un fond : blanche sur une teinte sombre (le bas de la palette YlOrBr), noire sinon."""
    r, g, b = (int(couleur[k:k + 2], 16) / 255 for k in (1, 3, 5))
    return "#fff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else ENCRE


def _nom_replie(nom: str, large: float, taille: float, n: int) -> List[str]:
    """Le nom d'une couche ou d'un sondage sur ``n`` lignes au plus, chacune dans ``large`` ; ce qui n'y tient pas : « … » —
    sauf un nom à deux mots (« Argile ferme / raide »), dont le premier se lit seul (31/12/2026 : « Argile ferme / r… »)."""
    if n == 1 and " / " in (nom or "") and C.largeur_ecran(nom, taille * 0.94, True) > large:
        nom = nom.split(" / ")[0]
    lignes = C.replier(nom or "—", large, taille * 0.94, True)
    if len(lignes) > n:
        lignes = lignes[:n - 1] + [" ".join(lignes[n - 1:])]
    out = []
    for li in lignes:
        while len(li) > 2 and C.largeur_ecran(li, taille * 0.94, True) > large:
            li = li.rstrip("…")[:-1].rstrip() + "…"
        out.append(li)
    return out


def _nom_de_couche(x: float, ya: float, yb: float, nom: str, valeur: str, encre: str, couleur_valeur: str, large: float, occupe: Sequence[Tuple[float, float]],
                   taille: float = 11.5) -> str:
    """Le nom d'une couche et son module, au milieu de la plus haute part LIBRE de sa bande [ya ; yb] — ce qu'aucun trait ni
    aucune étiquette (``occupe`` : des intervalles de hauteur) ne traverse : l'un sous l'autre si elle les porte ; sinon de part et
    d'autre du trait qui la coupe, ou sur une ligne, le nom raccourci (« … ») s'il le faut — le module, lui, reste ; rien dans une
    bande trop mince."""
    libres, haut = [], ya
    for a, b in sorted((max(a, ya), min(b, yb)) for a, b in occupe if b > ya and a < yb):
        libres.append((haut, a))
        haut = max(haut, b)
    libres.append((haut, yb))
    parts = sorted(libres, key=lambda i: i[0] - i[1])
    a, b = parts[0]
    ym, h, fv = (a + b) / 2, b - a, taille - 0.5
    nom = "" if nom.strip() == "—" else nom
    if h >= 2.5 * taille:
        pas = 1.15 * taille
        noms = _nom_replie(nom, large - 6, taille, max(1, int((h - 4) / pas) - 1))[:3]
        y = ym - 3 - pas * (len(noms) - 1) / 2
        return ("".join(_txt(x, y + pas * i, escape(li), taille, couleur=encre, gras=True) for i, li in enumerate(noms))
                + _txt(x, y + pas * (len(noms) - 1) + 0.95 * taille + 4, valeur, fv, couleur=couleur_valeur))
    if h < 1.25 * taille:
        return ""

    def ligne(y: float, t: str, gras: bool, couleur: str) -> str:
        return _txt(x, y, escape(t), taille if gras else fv, couleur=couleur, gras=gras)
    if not nom:
        return ligne(ym + 0.36 * fv, valeur, False, couleur_valeur)
    if h >= 1.8 * taille:                                         # deux lignes serrées : 0,73 de haut chacune, 0,28 entre elles
        y = ym + 0.5 * (0.73 * taille - 0.28 * taille - 0.73 * fv)
        return ligne(y, _nom_replie(nom, large - 6, taille, 1)[0], True, encre) + ligne(y + 0.28 * taille + 0.73 * fv, valeur, False, couleur_valeur)
    une = f"{nom} · {valeur}"
    if C.largeur_ecran(une, fv, True) <= large - 6:
        return _txt(x, ym + 0.35 * taille, escape(une), fv, couleur=encre, gras=True)
    autre = next((p for p in parts[1:] if p[1] - p[0] >= 1.1 * taille), None)
    if autre:
        (a1, b1), (a2, b2) = sorted((parts[0], autre))
        return (ligne((a1 + b1) / 2 + 0.36 * taille, _nom_replie(nom, large - 6, taille, 1)[0], True, encre)
                + ligne((a2 + b2) / 2 + 0.36 * fv, valeur, False, couleur_valeur))
    court = "" if re.search(r"\d", nom) else _nom_replie(nom, large - 6 - C.largeur_ecran(f" · {valeur}", fv, True), fv, 1)[0]
    if len(court) >= 6:                                           # (« qc 2,1 MPa » ne se coupe pas : un nombre tronqué ment)
        return _txt(x, ym + 0.35 * taille, escape(f"{court} · {valeur}"), fv, couleur=encre, gras=True)
    return ligne(ym + 0.36 * fv, valeur, False, couleur_valeur)


def diffusion(ident: str, d: Dict, titre: str, F: Feuille = LARGE) -> str:
    """Le graphique de l'écran : à gauche le profil (couches sous l'assise, teinte selon log M), à droite Δσ, σ'v0,
    le critère d'arrêt et la profondeur d'influence ; ``d`` = rigidite.donnees_diffusion."""
    e, L = F.etroite, F.l
    crit = _m(f"critère d'arrêt : {nombre(d['critere'] * 100, 0)} % · σ'v0")
    leg = [(_ech_aire(ROUGE, .16), "Δσ mobilisée (comprime le sol)"), (_ech_trait(ROUGE, 2.4), "Δσ apportée par la fondation"),
           (_ech_trait(ARDOISE, 1.5, "8 5"), _m("σ'v0 en place")), (_ech_trait(VERT, 1.7, "2 4"), crit)]
    if d["nappe"] is not None:
        leg.append((_ech_trait(BLEU, 1.3, "7 4"), "nappe"))
    colonnes = 1 if e else 3
    rangs = (len(leg) + colonnes - 1) // colonnes
    y0 = 50.0 if e else 32.0
    hh = 430.0 if e else F.h - y0 - 56.0 - 18.5 * rangs
    ytop, ybot = d["z_haut"], d["z_max"]
    gy = [v for v in graduations(ytop if ytop < 0 else 0.0, ybot, 8) if ytop - 1e-9 <= v <= ybot + 1e-9]
    prof = Cadre(58, y0, 116, hh, 0, 1, ytop, ybot, y_bas=True) if e else Cadre(62, y0, 150, hh, 0, 1, ytop, ybot, y_bas=True)
    xs = [0.0] + d["delta_sigma"] + d["sigma_v0"] + d["critere_sigma"]
    gx = graduations(0.0, max(xs) * 1.04 if max(xs) > 0 else 1.0, 3 if e else 5)
    cad = Cadre(186, y0, 200, hh, 0.0, gx[-1], ytop, ybot, y_bas=True) if e else Cadre(232, y0, 446, hh, 0.0, gx[-1], ytop, ybot, y_bas=True)
    if e:
        out = [_titre(F, 18, titre)[0], _txt(prof.x0 + prof.l / 2, y0 - 10, "Profil", 12.5, gras=True)]
    else:
        out = [_txt(prof.x0 + prof.l / 2, y0 - 12, "Profil", 13.5, gras=True), _txt(cad.x0 + cad.l / 2, y0 - 12, escape(titre), 13.5, gras=True)]
    out.append(prof.axes(None, gy, "", "Profondeur sous l'assise [m]", ecart_y=44 if e else 48))
    xp = prof.x0 + prof.l / 2
    yn = prof.Y(d["nappe"]) if d["nappe"] is not None else None
    y_ass = prof.Y(0)
    # ce qui passe sur les bandes, en hauteur : le trait de l'assise et son nom, la nappe et la sienne, la fouille — le nom d'une
    # couche se pose hors d'eux (« qc 0,6 MPa » était barré par l'assise, son module caché par la couche du dessous)
    occupe = [(y_ass - 17, y_ass + 3)] + ([(yn - 17, yn + 7)] if yn is not None else [])
    fouille = d["D"] > 0 and y_ass - prof.Y(-d["D"]) > 22
    if fouille:
        P = _placeur()
        if yn is not None:
            P.occuper(PL.Boite(prof.x0, yn - 17, prof.x0 + prof.l, yn + 7))
        P.occuper(PL.Boite(prof.x0, y_ass - 17, prof.x0 + prof.l, y_ass + 3))
        ym = (prof.Y(-d["D"]) + y_ass) / 2
        fouille = P.placer("fouille", 11.5, [(xp, ym + 4 + dy, "middle") for dy in (0, -22, 22, -44, 44) if prof.Y(-d["D"]) + 9 <= ym + 4 + dy <= y_ass - 4])
        if fouille:
            occupe.append((fouille.y - 14, fouille.y + 6))
    noms = []
    for b in d["bandes"]:
        ya, yb = prof.Y(b["z0"]), prof.Y(b["z1"])
        out.append(f'<rect x="{_f(prof.x0)}" y="{_f(ya)}" width="{_f(prof.l)}" height="{_f(yb - ya)}" fill="{b["couleur"]}" '
                   f'stroke="#000" stroke-width=".7"/>')
        if b["etiquette"]:
            encre = _encre_sur(b["couleur"])
            m = f"M = {_module(b, b['M'])} MPa" if b["M"] else "⚠ M manquant"
            noms.append(_nom_de_couche(xp, ya, yb, b["nom"], m, encre, encre if b["M"] else AMBRE, prof.l, occupe))
    out.append(_ligne(prof.x0, y_ass, prof.x0 + prof.l, y_ass, "#111", 2.6))
    out += noms
    if fouille:
        out.append(f'<rect x="{_f(xp - 26)}" y="{_f(fouille.y - 14)}" width="52" height="18" rx="3" fill="#fff" fill-opacity=".85"/>'
                   + _txt(xp, fouille.y, "fouille", 11.5, couleur=DOUX))
    out.append(_txt(prof.x0 + prof.l - 4, y_ass - 5, "assise", 11.5, "end", gras=True))
    out.append(cad.axes(gx, gy, "Contrainte [kPa]", "", etiquettes_y=False, bords=e))        # (« 1 500 » sortait de la feuille du téléphone)
    clip = f"{ident}_clip"
    corps = []
    if d["z"]:
        zs = d["z"]
        aire = [(cad.X(0), cad.Y(zs[0]))] + [(cad.X(x), cad.Y(z)) for x, z in zip(d["delta_sigma"], zs)] + [(cad.X(0), cad.Y(zs[-1]))]
        corps.append(_poly(aire, "none", fond=ROUGE, opacite=.16))
        corps.append(_poly([(cad.X(x), cad.Y(z)) for x, z in zip(d["delta_sigma"], zs)], ROUGE, 2.4))
        corps.append(_poly([(cad.X(x), cad.Y(z)) for x, z in zip(d["sigma_v0"], zs)], ARDOISE, 1.5, "8 5"))
        corps.append(_poly([(cad.X(x), cad.Y(z)) for x, z in zip(d["critere_sigma"], zs)], VERT, 1.7, "2 4"))
    zi = d["z_influence"]
    tronque = d["tronque"]
    coul, fond = (AMBRE, "#fffbeb") if tronque else (VERT, "#ecfdf5")
    corps.append(_ligne(cad.x0, cad.Y(zi), cad.x0 + cad.l, cad.Y(zi), coul, 1.9, "8 5" if tronque else ""))
    out.append(f'<g clip-path="url(#{clip})">{"".join(corps)}</g>')
    out.append(_ligne(cad.x0, cad.Y(0), cad.x0 + cad.l, cad.Y(0), "#111", 2.6))
    if yn is not None:
        out.append(_ligne(prof.x0, yn, prof.x0 + prof.l, yn, BLEU, 1.6, "7 4") + _ligne(cad.x0, yn, cad.x0 + cad.l, yn, BLEU, 1.2, "7 4"))
        out.append(f'<rect x="{_f(prof.x0 + 4)}" y="{_f(yn - 16)}" width="58" height="15" rx="3" fill="#fff" fill-opacity=".85"/>'
                   + _nappe(prof.x0 + 14, yn - 2))
    lib = [f"profil interrompu à {nombre(zi, 2)} m", "k surestimé"] if tronque else ["profondeur d'influence", f"{nombre(zi, 2)} m"]
    if not e:
        lib = [" — ".join(lib) if tronque else "  ".join(lib)]
    yl = cad.Y(zi) - 7 - 16 * (len(lib) - 1)
    if yl < cad.y0 + 24:
        yl = cad.Y(zi) + 25
    out.append(_boite(cad.x0 + cad.l - 8, yl, lib, coul, fond, 12))
    y_leg = cad.y0 + cad.h + (62 if e else 58)
    out.append(_legende_plate(30 if e else prof.x0 - 30, y_leg, leg, colonnes, 222, 11.5))
    return _svg(ident, L, y_leg + 18.5 * (rangs - 1) + 10, "".join(out), f"Diffusion de la contrainte · {titre}", cad.clip(clip))


# ------------------------------------------------------------------ 2 · k selon la largeur de la fondation
def k_largeur(ident: str, d: Dict, k_projet: Optional[Tuple[float, float]] = None, F: Feuille = LARGE) -> str:
    """_fig_k_vs_B : k au centre pour 18 largeurs (bornes basse et haute, l'encadrement entre les deux), la largeur du
    projet en tirets ; ``d`` = rigidite.k_fonction_B."""
    e = F.etroite
    Bs, kb, kh = d["B"], d["k_bas"], d["k_haut"]
    ymax = max(kb + kh + [1e-6])
    gx = graduations(0.0, max(Bs) * 1.02, 4 if e else 7)
    gy = graduations(0.0, ymax * 1.08, 6)
    t, yt = _titre(F, 18, "k n'est pas une propriété du sol : il dépend de la fondation")
    y0 = yt + 14
    cad = Cadre(66, y0, 322, 300, gx[0], gx[-1], 0.0, gy[-1]) if e else Cadre(76, y0, 598, F.h - y0 - 50, gx[0], gx[-1], 0.0, gy[-1])
    out = [t, cad.axes(gx, gy, "Largeur de fondation B [m]", "k [MN/m³]")]
    clip = f"{ident}_clip"
    haut = [(cad.X(b), cad.Y(k)) for b, k in zip(Bs, kh)]
    bas = [(cad.X(b), cad.Y(k)) for b, k in zip(Bs, kb)]
    corps = [_poly(haut + bas[::-1] + [haut[0]], "none", fond=VIOLET, opacite=.16), _poly(bas, VIOLET, 2.0), _poly(haut, VIOLET, 2.0, "8 5")]
    xb = cad.X(d["B_projet"])
    corps.append(_ligne(xb, cad.y0, xb, cad.y0 + cad.h, "#94a3b8", 1.3, "6 4"))
    out.append(f'<g clip-path="url(#{clip})">{"".join(corps)}</g>')
    leg = [(_ech_aire(VIOLET, .16), "encadrement"), (_ech_trait(VIOLET, 2.0), "borne basse des modules"),
           (_ech_trait(VIOLET, 2.0, "8 5"), "borne haute des modules")]
    # la largeur du projet, contre son tireté : à droite, à gauche, plus bas quand les courbes ou la légende passent là
    P = _placeur()
    for pts in (haut, bas):
        DF.barrer(P, pts, 6.0)
    if not e:
        P.occuper(PL.Boite(cad.x0 + cad.l - 222, cad.y0 + 10, cad.x0 + cad.l - 10, cad.y0 + 76))
    DF.barrer(P, [(cad.x0, cad.y0), (cad.x0 + cad.l, cad.y0), (cad.x0 + cad.l, cad.y0 + cad.h), (cad.x0, cad.y0 + cad.h), (cad.x0, cad.y0)])
    tb = f"B = {nombre(d['B_projet'], SAISIE)} m (projet)"
    hauteurs = [cad.y0 + 18 + 24 * i for i in range(int((cad.h - 24) / 24))]
    out.append(_pose(P, tb, 12, [(xb + 6, y, "start") for y in hauteurs] + [(xb - 6, y, "end") for y in hauteurs], DOUX))
    for b, k in zip(Bs, kb):
        out.append(f'<circle cx="{_f(cad.X(b))}" cy="{_f(cad.Y(k))}" r="2.6" fill="{VIOLET}"/>')
    if k_projet:
        for k in k_projet:
            out.append(f'<circle cx="{_f(xb)}" cy="{_f(cad.Y(k))}" r="5" fill="#fff" stroke="{VIOLET}" stroke-width="2"/>')
    H = F.h
    if e:
        y_leg = cad.y0 + cad.h + 64
        out.append(_legende_plate(66, y_leg, leg, 1, 300, 11.5))
        H = y_leg + 18.5 * 2 + 10
    else:
        out.append(_legende(cad.x0 + cad.l - 10, cad.y0 + 10, leg, 212, 11.5))
    return _svg(ident, F.l, H, "".join(out), "k en fonction de la largeur de fondation", cad.clip(clip))


# ------------------------------------------------------------------ 3 · les courbes CPT et la classification
def cpt(ident: str, d: Dict, titre: str = "", decoupage: Optional[List[Dict]] = None, F: Feuille = LARGE) -> str:
    """_fig_cpt : qc, fs et Ic par couche (sans frottement, qc seul) en fonction de la profondeur, les bornes des zones de Robertson
    en pointillé, la nappe ; ``d`` = rigidite.donnees_cpt. ``decoupage`` (aperçu d'un import) : les limites des couches
    découpées, tracées en traits fins sur les trois panneaux."""
    a_fs = bool(d["fs"])
    a_ic, e = bool(d["ic"] or d.get("erreur")), F.etroite
    n = 1 + a_fs + a_ic
    zmax = max(d["z_max"], 0.5)
    gy = [v for v in graduations(0.0, zmax, 8) if v <= zmax + 1e-9]
    x0, larg_tot, ecart = (54.0, 338.0, 14.0) if e else (64.0, 620.0, 22.0)
    lp = (larg_tot - ecart * (n - 1)) / n
    out, defs = [], []
    yt = 6.0
    if titre:
        t, yt = _titre(F, 18, titre)
        out.append(t)
    y0 = yt + 24                                                  # (au-dessus des panneaux, les numéros des zones)
    zones = ["zones de Robertson (I_c) : 7 sable graveleux · 6 sable · 5 sable limoneux · 4 limon argileux · 3 argile · 2 sol organique"] * a_ic
    pied = C.replier(" · ".join(zones + ["tirets gris : limites des couches découpées"] * bool(decoupage)), F.l - 16, 11 * 0.92)
    hh = 470.0 if e else F.h - y0 - 46 - 15.5 * len(pied) - 4
    panneaux = []
    ng = 3 if e and a_fs else 4
    qmax = max(d["qc"] + [1e-6])
    gq = graduations(0.0, qmax * 1.02, ng)
    panneaux.append((_m("q_c [MPa]"), Cadre(x0, y0, lp, hh, 0.0, gq[-1], 0.0, zmax, y_bas=True), gq, [(d["qc"], d["z"], BLEU_QC)]))
    if a_fs:
        fmax = max(d["fs"] + [1e-6])
        gf = graduations(0.0, fmax * 1.02, ng)
        panneaux.append((_m("f_s [kPa]"), Cadre(x0 + lp + ecart, y0, lp, hh, 0.0, gf[-1], 0.0, zmax, y_bas=True), gf, [(d["fs"], d["z_fs"], AMBRE)]))
    ci = Cadre(x0 + (n - 1) * (lp + ecart), y0, lp, hh, 1.0, 4.0, 0.0, zmax, y_bas=True)
    panneaux += [(_m("I_c (Robertson)"), ci, [1.0, 2.0, 3.0, 4.0], [])] * a_ic
    for k, (titre_x, cad, gx, series) in enumerate(panneaux):
        clip = f"{ident}_c{k}"
        defs.append(cad.clip(clip))
        # (les graduations du bord : le « 0 » d'un panneau ne touche pas le « 20 » de son voisin)
        out.append(cad.axes(gx, gy, titre_x, "Profondeur [m]" if k == 0 else "", etiquettes_y=(k == 0), taille=11.0, ecart_y=38 if e else 48,
                            bords=ecart < 20))
        corps = []
        for c in decoupage or []:
            corps.append(_ligne(cad.x0, cad.Y(c["z1"]), cad.x0 + cad.l, cad.Y(c["z1"]), "#64748b", .9, "3 3"))
        for xs, zs, coul in series:
            corps.append(_poly([(cad.X(x), cad.Y(z)) for x, z in zip(xs, zs)], coul, 1.2))
        if cad is ci:
            for b, _ in d["bornes_sbt"]:
                corps.append(_ligne(cad.X(b), cad.y0, cad.X(b), cad.y0 + cad.h, "#94a3b8", 1, "2 3"))
            bornes = [1.0] + [b for b, _ in d["bornes_sbt"]] + [4.0]
            for j in range(len(bornes) - 1):
                xm = (cad.X(bornes[j]) + cad.X(min(bornes[j + 1], 4.0))) / 2
                out.append(_txt(xm, cad.y0 - 5, str(7 - j), 11, couleur="#64748b", gras=True))       # (dans le panneau, la courbe passait dessus)
            for ic, z0, z1 in d["ic"]:
                corps.append(_ligne(cad.X(ic), cad.Y(z0), cad.X(ic), cad.Y(z1), SARCELLE, 4.4, extra=' stroke-linecap="butt"'))
        if d["nappe"] is not None and d["nappe"] <= zmax:
            yn = cad.Y(d["nappe"])
            corps.append(_ligne(cad.x0, yn, cad.x0 + cad.l, yn, BLEU, 1.3, "7 4"))
        out.append(f'<g clip-path="url(#{clip})">{"".join(corps)}</g>')
    if d["nappe"] is not None and d["nappe"] <= zmax:
        yn = panneaux[0][1].Y(d["nappe"])
        out.append(f'<rect x="{_f(x0 + 3)}" y="{_f(yn - 16)}" width="58" height="15" rx="3" fill="#fff" fill-opacity=".85"/>'
                   + _nappe(x0 + 12, yn - 2))
    y = y0 + hh + 58
    for li in pied:
        out.append(_txt(F.l / 2, y, _m(li), 11, couleur=DOUX))
        y += 15.5
    if d.get("erreur"):
        out.append(_txt(ci.x0 + ci.l / 2, ci.y0 + ci.h / 2, _m("I_c non tracé :"), 12, couleur=AMBRE, gras=True))
        for i, li in enumerate(C.replier("découpage impossible", ci.l - 4, 12 * 0.92)):
            out.append(_txt(ci.x0 + ci.l / 2, ci.y0 + ci.h / 2 + 16 * (i + 1), li, 12, couleur=AMBRE))
    return _svg(ident, F.l, y - 15.5 + 8, "".join(out), "Courbes CPT et classification", "".join(defs))


# ------------------------------------------------------------------ 4 · la coupe : la semelle sur son profil, à l'échelle
_YLORBR = ("#ffffe5", "#fff7bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#993404", "#662506")


def _hachures(ident: str) -> str:
    return (f'<pattern id="{ident}_beton" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="10" height="10" fill="{BETON}"/><line x1="0" y1="0" x2="0" y2="10" stroke="#9AA6B5" stroke-width="1"/></pattern>')


def _cote_v(x, y1, y2, texte, taille=12.5, gauche=True, brut: str = "") -> str:
    """Une cote verticale : le texte tourné le long de la ligne — ou à l'horizontale, à côté, quand elle est trop courte pour
    le porter. ``brut`` : son écriture SVG (indices)."""
    t = 5.0
    out = (_ligne(x, y1, x, y2, AXE, 1) + _ligne(x - t, y1 + t, x + t, y1 - t, ENCRE, 1.2) + _ligne(x - t, y2 + t, x + t, y2 - t, ENCRE, 1.2))
    if y2 - y1 < C.largeur_ecran(texte, taille, True) + 4:
        return out + _txt(x - 9 if gauche else x + 9, (y1 + y2) / 2 + 0.35 * taille, brut or texte, taille, "end" if gauche else "start", gras=True)
    xt = x - 8 if gauche else x + 15
    return out + _txt(xt, (y1 + y2) / 2, brut or texte, taille, gras=True, extra=f' transform="rotate(-90 {_f(xt)} {_f((y1 + y2) / 2)})"')


def _cote_h(x1, x2, y, texte, taille=12.5) -> str:
    t = 5.0
    return (_ligne(x1, y, x2, y, AXE, 1) + _ligne(x1 - t, y + t, x1 + t, y - t, ENCRE, 1.2) + _ligne(x2 - t, y + t, x2 + t, y - t, ENCRE, 1.2)
            + _txt((x1 + x2) / 2, y - 7, texte, taille, gras=True))


def _teinte(M: float, lo: float, hi: float) -> str:
    """La teinte d'une couche selon log M, sur la palette YlOrBr du graphique de diffusion mais plus DOUCE (0,08 à
    0,50) : sur une coupe, la couche se lit sans écraser les cotes et les textes."""
    t = ((math.log10(max(M, .1)) - math.log10(max(lo, .1))) / ((math.log10(max(hi, .1)) - math.log10(max(lo, .1))) or 1)
         if M > 0 and hi > lo else 0.0)
    x = (0.08 + 0.42 * min(max(t, 0.0), 1.0)) * (len(_YLORBR) - 1)
    i = min(int(x), len(_YLORBR) - 2)
    a, b, u = _YLORBR[i], _YLORBR[i + 1], x - i
    return "#" + "".join(f"{round(int(a[k:k + 2], 16) * (1 - u) + int(b[k:k + 2], 16) * u):02x}" for k in (1, 3, 5))


def _etage(souhaits: Sequence[Tuple[float, float]], y_min: float, y_max: float) -> List[float]:
    """Le HAUT de textes empilés : ``souhaits`` [(haut voulu, hauteur)] de haut en bas ; chacun au plus près de sa place,
    sans que deux se touchent (les couches minces d'un profil : leurs noms se serrent dans la marge), entre ``y_min`` et
    ``y_max`` s'ils y tiennent."""
    ys: List[float] = []
    for i, (y, _h) in enumerate(souhaits):
        ys.append(max(y, ys[-1] + souhaits[i - 1][1]) if ys else max(y, y_min))
    bas = y_max
    for i in range(len(ys) - 1, -1, -1):                          # (trop bas : on remonte, du dernier au premier)
        ys[i] = min(ys[i], bas - souhaits[i][1])
        bas = ys[i]
    return ys


def coupe(ident: str, c: Dict, F: Feuille = LARGE) -> str:
    """La semelle (largeur B, assise D) posée sur le profil du sondage, À L'ÉCHELLE (une même échelle dans les deux
    sens) : les couches depuis le terrain naturel avec leur module, la nappe, la profondeur d'influence sous l'assise
    et la pression q. ``c`` : B, L, D, q, q_net, nappe (ou None), couches [{h, nom, M, M_haut}], z_infl (ou None),
    tronque, nom."""
    e = F.etroite
    B, D = c["B"], c["D"]
    H_prof = sum(x["h"] for x in c["couches"]) or 1.0
    zi = c.get("z_infl")
    # la profondeur dessinée : ce qui compte sous la semelle (la zone d'influence et un peu au-delà), pas tout le profil
    utile = max(D + 1.5 * zi, D + 2.5 * B, D + 3.0) if zi else max(D + 3.0 * B, D + 4.0)
    z_bas = min(H_prof, utile) if H_prof > 0 else utile
    z_bas = max(z_bas, D + (zi or 0.0) * 1.1, D + 0.5)
    coupe_profil = H_prof > z_bas + 1e-9
    # (trois fois B ; un radier : B et ce qu'il faut de sol de chaque côté — à trois fois 40 m, la coupe n'était qu'un trait)
    larg_m = max(min(3.0 * B, B + 1.5 * z_bas), 0.75 * z_bas, 4.0)
    out = []
    t, yt = _titre(F, 18, f"Coupe · {c.get('nom', '')} · semelle {nombre(B, SAISIE)} × {nombre(c['L'], SAISIE)} m")
    out.append(t)
    for li in C.replier("profondeurs en m sous le terrain naturel · même échelle dans les deux sens", F.l - 12, 11 * 0.92):
        yt += 16
        out.append(_txt(F.l / 2, yt, li, 11, couleur=DOUX))
    LW = F.l
    marge_g, marge_h, marge_b = (52.0 if e else 64.0), yt + 76.0, (32.0 if coupe_profil else 14.0)
    HW = marge_h + 440.0 + marge_b if e else F.h
    P = _placeur()                                                # (la règle de place libre : tout ce qui s'écrit s'y déclare)
    zone_l, zone_h = (204.0 if e else 400.0), HW - marge_h - marge_b
    ech = min(zone_l / larg_m, zone_h / z_bas)
    ep = min(max(0.25 * B, 0.3), 0.8)                             # (l'épaisseur dessinée de la semelle, en m)
    if D <= 0:
        # posée sur le terrain, elle et sa pression montent au-dessus de lui : la marge les suit (« q = … » s'écrivait sur la ligne du titre)
        haut = max(0.0, yt + 66.0 + ep * ech - marge_h)
        marge_h, zone_h = marge_h + haut, zone_h if e else zone_h - haut
        ech = min(zone_l / larg_m, zone_h / z_bas)
    if e:                                                         # (au téléphone, la feuille s'arrête au bas du profil)
        HW = marge_h + z_bas * ech + marge_b
    xc = marge_g + zone_l / 2
    X = lambda x: xc + x * ech  # noqa: E731 — l'axe de la semelle en x = 0
    Y = lambda z: marge_h + z * ech  # noqa: E731
    xg, xd = X(-zone_l / ech / 2), X(zone_l / ech / 2)
    Ms = [x["M"] for x in c["couches"] if x.get("M")]
    lo, hi = (min(Ms), max(Ms)) if Ms else (1.0, 100.0)
    cum, vues, niveaux = 0.0, [], [0.0]
    for x in c["couches"]:
        if x["h"] <= 0:
            continue
        z0, z1 = cum, cum + x["h"]
        cum = z1
        if z0 >= z_bas - 1e-9:
            break
        y1 = Y(min(z1, z_bas))
        M = x.get("M") or 0.0
        out.append(f'<rect x="{_f(xg)}" y="{_f(Y(z0))}" width="{_f(xd - xg)}" height="{_f(y1 - Y(z0))}" fill="{_teinte(M, lo, hi)}" '
                   f'stroke="#000" stroke-width=".6"/>')
        vues.append((x, Y(z0), y1, M))
        if z1 <= z_bas + 1e-9:
            niveaux.append(z1)
    # le nom de chaque couche et son module, à droite, face à sa bande ; sur une ligne quand la bande est mince — une couche
    # plus mince encore renvoie à son nom par un trait
    place = LW - xd - 18
    noms = [_nom_replie(x["nom"], place, 12, 3 if yb - ya >= 60 else 2 if yb - ya >= 46 else 1) for x, ya, yb, _M in vues]
    souhaits = [((ya + yb) / 2, 15.0 + 14.0 * len(n) if yb - ya >= 32 or e else 15.0) for (_x, ya, yb, _M), n in zip(vues, noms)]
    if sum(h for _y, h in souhaits) > Y(z_bas) - Y(0) + 24 and not e:   # (trop de couches : une ligne chacune)
        souhaits = [(y, 15.0) for y, _h in souhaits]
    # (au téléphone, la feuille est aussi haute qu'il faut : les noms descendent sous un profil bas, avec leur module)
    ys = _etage([(y - h / 2, h) for y, h in souhaits], Y(0) - 6, max(Y(z_bas) + 6, Y(0) - 6 + sum(h for _y, h in souhaits) if e else 0.0))
    ys_noms = ys
    for (x, ya, yb, M), nom, (_y, h), y in zip(vues, noms, souhaits, ys):
        mtxt = (f"M = {_module(x, M)}" + (f" – {_module(x, x['M_haut'])}" if x.get("M_haut") and x["M_haut"] > M else "") + " MPa") if M else "M manquant"
        ym = y + h / 2
        if h > 20:
            for i, li in enumerate(nom):
                out.append(_txt(xd + 12, y + 12 + 14 * i, escape(li), 12, "start", gras=True))
            out.append(_txt(xd + 12, y + 12 + 14 * len(nom), mtxt, 11.5, "start", ENCRE if M else AMBRE))
        else:
            une = f"{x['nom'] or '—'} · {mtxt}"
            une = une if C.largeur_ecran(une, 11.5, True) <= place else _nom_replie(x["nom"], place, 11.5, 1)[0]
            out.append(_txt(xd + 12, ym + 4, escape(une), 11.5, "start", gras=True))
        P.occuper(PL.Boite(xd + 9, y, LW, y + h))
        if abs(ym - (ya + yb) / 2) > 3 or yb - ya < 12:
            out.append(_ligne(xd, (ya + yb) / 2, xd + 9, ym, AXE, .8))
    # les profondeurs des limites, à gauche : serrées, elles se décalent, un trait les rend à leur niveau
    ys = _etage([(Y(z) - 6.25, 12.5) for z in niveaux], Y(0) - 12, Y(z_bas) + 12)
    for z, y in zip(niveaux, ys):
        yy = y + 6.25
        loin = abs(yy - Y(z)) > 1.5
        out.append((_ligne(xg - 2, Y(z), xg - 9, yy, AXE, .8) if loin else "") + _txt(xg - (12 if loin else 7), yy + 4, nombre(z, SAISIE), 11, "end", DOUX))
        P.occuper(PL.Boite(0, yy - 7, xg, yy + 7))
    if coupe_profil:
        yb_ = Y(z_bas)
        pas = (xd - xg) / 24
        zig = " ".join(f"{_f(xg + k * pas)},{_f(yb_ + (4 if k % 2 else -4))}" for k in range(25))
        out.append(f'<rect x="{_f(xg - 1)}" y="{_f(yb_ - 4)}" width="{_f(xd - xg + 2)}" height="12" fill="#fff"/>'
                   f'<polyline points="{zig}" fill="none" stroke="{ENCRE}" stroke-width="1.2"/>'
                   + _txt(LW / 2 if e else (xg + xd) / 2, yb_ + 24, f"profil saisi jusqu'à {nombre(H_prof, SAISIE)} m sous le TN (coupé ici)", 11, couleur=DOUX))
    # le terrain naturel, la fouille et la semelle
    fx0, fx1 = X(-B / 2), X(B / 2)
    jeu = 0.12 * B * ech
    if D > 0:
        out.append(f'<rect x="{_f(fx0 - jeu)}" y="{_f(Y(0))}" width="{_f(fx1 - fx0 + 2 * jeu)}" height="{_f(D * ech)}" fill="#fff"/>')
        ytop = Y(max(D - ep, 0.0))
    else:
        ytop = Y(-ep)
    out.append(f'<rect x="{_f(fx0)}" y="{_f(ytop)}" width="{_f(fx1 - fx0)}" height="{_f(Y(D) - ytop)}" fill="url(#{ident}_beton)" '
               f'stroke="{ENCRE}" stroke-width="2"/>')
    if D > 0 and D - ep > 0:
        lf = min(0.3 * B, 0.4) * ech
        out.append(f'<rect x="{_f((fx0 + fx1) / 2 - lf / 2)}" y="{_f(Y(0) - 10)}" width="{_f(lf)}" height="{_f(ytop - Y(0) + 10)}" '
                   f'fill="url(#{ident}_beton)" stroke="{ENCRE}" stroke-width="1.6"/>')
    out.append(_ligne(xg, Y(0), fx0 - (jeu if D > 0 else 0), Y(0), ENCRE, 2.2) + _ligne(fx1 + (jeu if D > 0 else 0), Y(0), xd, Y(0), ENCRE, 2.2))
    if D > 0:
        out.append(_ligne(fx0 - jeu, Y(0), fx0 - jeu, Y(D), ENCRE, 1.2, "4 3") + _ligne(fx1 + jeu, Y(0), fx1 + jeu, Y(D), ENCRE, 1.2, "4 3"))
    # la pression, son texte au milieu des couches (il est plus large qu'une petite semelle)
    ya = (Y(0) - 10 if D > 0 and D - ep > 0 else ytop) - 6
    for k in range(7):
        x = fx0 + (fx1 - fx0) * (k + .5) / 7
        out.append(_ligne(x, ya - 28, x, ya - 4, ROUGE, 1.6) + f'<path d="M{_f(x - 4)} {_f(ya - 10)} L{_f(x + 4)} {_f(ya - 10)} L{_f(x)} {_f(ya - 2)} Z" fill="{ROUGE}"/>')
    out.append(_ligne(fx0, ya - 28, fx1, ya - 28, ROUGE, 1.6))
    qt = f"q = {nombre(c['q'], SAISIE)} kPa" + (f" · q_net = {nombre(c['q_net'], 1)} kPa" if c.get("q_net") is not None else "")
    lq = C.largeur_ecran(qt, 12.5, True) / 2
    out.append(_txt(min(max((fx0 + fx1) / 2, lq + 6), LW - lq - 6), ya - 36, _m(qt), 12.5, couleur=ROUGE, gras=True))
    # les cotes et les noms des niveaux, sur les couches : chacun à une place libre (rdm.placement), sur un fond clair
    P.occuper(PL.Boite(fx0 - jeu, Y(0) - 60, fx1 + jeu, Y(D) + 2))
    DF.barrer(P, [(xg, Y(0)), (xd, Y(0))])
    yn = Y(c["nappe"]) if c.get("nappe") is not None and c["nappe"] <= z_bas else None
    yi = Y(D + zi) if zi is not None and zi > 0 else None
    for y in (yn, yi):
        if y is not None:
            DF.barrer(P, [(xg, y), (xd, y)], 3.0)

    # (ce que le dessin occupe vers le bas : une étiquette, un nom de couche sous le profil)
    bas = [HW] + [y + h + 4 for y, (_y, h) in zip(ys_noms, souhaits)]
    etiquettes: List[str] = []                                    # (peintes à la fin : une cote passait sur « B = 0,2 m » ou sur « nappe »)

    def etiquette(texte: str, taille: float, places, couleur=ENCRE, brut: str = "") -> str:
        q = P.placer(texte, taille, places, gras=True)
        x, y, ancre = (q.x, q.y, q.ancre) if q else places[0]
        bas.append(y + 0.5 * taille)
        w = C.largeur_ecran(texte, taille, True)
        x0 = x if ancre == "start" else (x - w if ancre == "end" else x - w / 2)
        return (f'<rect x="{_f(x0 - 3)}" y="{_f(y - taille)}" width="{_f(w + 6)}" height="{_f(taille * 1.35)}" rx="3" fill="#fff" fill-opacity=".85"/>'
                + _txt(x, y, brut or texte, taille, ancre, couleur, gras=True))

    if yi is not None:
        out.append(_ligne(xg, yi, xd, yi, AMBRE if c.get("tronque") else VERT, 1.8, "9 5"))
    if yn is not None:
        out.append(_ligne(xg, yn, xd, yn, BLEU, 1.5, "8 4"))
        # le symbole de la nappe : sur son trait, au bord gauche — au bord droit quand la fouille y passe
        xn = xg + 12 if xg + 66 < fx0 - jeu or c["nappe"] >= D else xd - 58
        P.occuper(PL.Boite(xn - 9, yn - 16, xn + 49, yn + 7))
        etiquettes.append(f'<rect x="{_f(xn - 9)}" y="{_f(yn - 16)}" width="58" height="15" rx="3" fill="#fff" fill-opacity=".85"/>' + _nappe(xn, yn - 2))
    # la largeur B sous la semelle ; la profondeur D à sa gauche ; la profondeur d'influence z, à droite, le long de sa hauteur
    yb = Y(D) + 24
    out.append(_ligne(fx0, Y(D) + 4, fx0, yb + 6, AXE, .8, "4 3") + _ligne(fx1, Y(D) + 4, fx1, yb + 6, AXE, .8, "4 3") + _cote_h(fx0, fx1, yb, "", 12.5))
    DF.barrer(P, [(fx0, yb), (fx1, yb)])
    xb = (fx0 + fx1) / 2
    etiquettes.append(etiquette(f"B = {nombre(B, SAISIE)} m", 12.5, [(xb, yb - 7, "middle"), (xb, yb + 17, "middle"), (xb, yb + 33, "middle"), (fx0 - 10, yb + 5, "end"),
                                                                    (xb, yb + 49, "middle")]))
    # (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : « TN », posé le dernier, n'avait que deux places ; sous un radier de
    #  40 m assis à 0,25 m, au téléphone, « D = 0,25 » avait pris la première et le dessin la seconde : « TN » s'écrivait SUR « D = 0,25 ».
    #  « TN » est posé avant « D = … », qui a douze places et une de plus au-dessus de lui, à gauche de la pression.)
    etiquettes.append(etiquette("TN", 12, [(xg + 6, Y(0) - 7, "start"), (xd - 6, Y(0) - 7, "end")]))
    if D > 0:
        xk = fx0 - jeu - 18
        if xk - 24 < xg - 40 or Y(D) - Y(0) < C.largeur_ecran(f"D = {nombre(D, SAISIE)}", 12.5, True) + 4:
            out.append(_cote_v(xk, Y(0), Y(D), "", 12.5))
            ym = (Y(0) + Y(D)) / 2 + 4
            etiquettes.append(etiquette(f"D = {nombre(D, SAISIE)}", 12.5, [(xk - 9, ym, "end"), (xk - 9, Y(D) + 14, "end"), (xk + 6, Y(D) + 17, "end"), (fx1 + jeu + 9, ym, "start"),
                                                                                (xk + 6, Y(D) + 34, "end"), (xk + 6, Y(D) + 50, "end"), (xk, Y(0) - 8, "middle"),
                                                                                (xk, Y(0) - 24, "middle"), (4.0, Y(0) - 12, "start"), (xg + 4, Y(0) - 9, "start"),
                                                                                (xg + 4, Y(0) - 25, "start"), (4.0, Y(0) - 27, "start"), (4.0, Y(z_bas) + 20, "start")]))
        else:
            out.append(_cote_v(xk, Y(0), Y(D), f"D = {nombre(D, SAISIE)}", 12.5))
            P.occuper(PL.Boite(xk - 20, Y(0), xk + 5, Y(D)))
    if yi is not None:
        xz = fx1 + 22
        tz = f"z = {nombre(zi, 2)} m"
        out.append(_cote_v(xz, Y(D), yi, "", 12.5))
        DF.barrer(P, [(xz, Y(D)), (xz, yi)], 9.0)
        ym = (Y(D) + yi) / 2 + 4
        etiquettes.append(etiquette(tz, 12.5, [(xz + 9, ym, "start"), (xz + 9, yi + 17, "start"), (xz + 9, yi - 7, "start"), (xz - 9, yi + 17, "end"),
                                                (xd, yi + 17, "end"), (xd, yi + 33, "end"), (xz - 9, ym, "end")]))
        coul = AMBRE if c.get("tronque") else VERT
        lib = "profil interrompu — k surestimé" if c.get("tronque") else "profondeur d'influence"
        etiquettes.append(etiquette(lib, 11.5 if e else 12, [(xg + 8, yi - 7, "start"), (xg + 8, yi + 17, "start"), (xd - 8, yi - 7, "end"), (xd - 8, yi + 17, "end"),
                                                      (xg + 8, yi + 33, "start"), (xg + 8, yi - 23, "start")], coul))
    out += etiquettes
    return _svg(ident, LW, max(bas), "".join(out), "Coupe de la semelle sur le profil", _hachures(ident))


# ------------------------------------------------------------------ 5 · les sondages côte à côte
def _cote(x: float) -> str:
    """Une COTE SAISIE (l'assise, le terrain d'un sondage) : au moins au centimètre, un niveau se lit avec ses deux
    décimales (« 78,50 »), et telle que saisie au-delà (« 50,405 », « −0,875 ») — ``commun.saisie(x, 2, 3)``."""
    return C.saisie(x, 2, SAISIE)


def sondages(ident: str, cols: List[Dict], D: float, nappe: Optional[float], cote: Optional[float] = None, F: Feuille = LARGE) -> str:
    """Les sondages de la fondation côte à côte, à la même échelle des profondeurs : les couches (teinte selon log M,
    commune à tous), l'assise, la nappe, et sous chaque colonne son k au centre. ``cols`` : nom, couches [{h, nom, M}],
    k (couple bas/haut) ou None (écarté), z_infl.

    ``cote`` (l'assise saisie en COTE, 03/12/2026) : chaque colonne porte alors ``terrain`` (la cote de son terrain) et
    ``D`` (sa profondeur d'assise) ; les colonnes sont CALÉES sur leur cote — le terrain le plus haut en tête, les autres
    descendus d'autant —, l'axe se lit en COTES, l'assise est UN trait, à sa cote, et la nappe (une profondeur sous chaque
    terrain) se repère sur chaque colonne.

    Au téléphone (la feuille étroite), trois colonnes au plus par rang ; sur la large, huit."""
    e = F.etroite
    par_rang = 3 if e else 8
    cale = cote is not None
    haut = max((c["terrain"] for c in cols), default=0.0) if cale else 0.0
    dec = [(haut - c["terrain"]) if cale else 0.0 for c in cols]          # ce dont chaque colonne descend sous la plus haute
    z_ass = (haut - cote) if cale else D
    Hmax = max([d + sum(x["h"] for x in c["couches"]) for c, d in zip(cols, dec)] + [z_ass + 1.0])
    Ms = [x["M"] for c in cols for x in c["couches"] if x.get("M")]
    lo, hi = (min(Ms), max(Ms)) if Ms else (1.0, 100.0)
    LW = F.l
    t, yt = _titre(F, 18, "Les sondages de la fondation · " + ("calés sur leur cote" if cale else "même échelle des profondeurs"))
    out = [t]
    pied = ("tirets verts : profondeur d'influence sous l'assise (centre, borne basse des modules)"
            + (" · tirets bleus : la nappe, sous chaque terrain" if cale and nappe is not None else ""))
    pied = C.replier(pied, LW - 16, 11 * 0.92)
    rangs = [list(range(i, min(i + par_rang, len(cols)))) for i in range(0, max(len(cols), 1), par_rang)]
    # la marge des repères (assise, nappe), à droite : le texte le plus large d'entre eux
    t_ass = f"assise {_cote(cote)}" if cale else f"assise {nombre(D, SAISIE)} m"
    x_g, marge = (46.0, 0.0) if e else (58.0, C.largeur_ecran(t_ass, 11.5, True) + 18)
    x_d = LW - marge - (8 if e else 0)
    ecart0 = (x_d - x_g - 8) / min(max(len(cols), 1), par_rang)
    t_nom = 12 if e or len(cols) > 5 else 12.5
    noms_col = [_nom_replie(c["nom"], ecart0 - 6, t_nom, 2) for c in cols]
    n_nom = max((len(n) for n in noms_col), default=1)
    y0 = yt + 22 + 14 * n_nom + (15 if e and cale else 0)
    pas_rang = 62 + 14 * n_nom + (15 if e and cale else 0)       # (d'un rang au suivant : les k, puis les noms)
    hh = 330.0 if e else F.h - y0 - 44 - 15.5 * len(pied) - 12
    for rang in rangs:
        Y = lambda z, y0=y0: y0 + z / Hmax * hh  # noqa: E731
        n = max(len(rang), 1)
        ecart = (x_d - x_g - 8) / n
        lc = min(140.0, ecart * (0.72 if e else 0.62))
        niveaux = ([v for v in graduations(haut - Hmax, haut, 8) if haut - Hmax - 1e-9 <= v <= haut + 1e-9] if cale
                   else [v for v in graduations(0.0, Hmax, 8) if v <= Hmax + 1e-9])
        for v in niveaux:                                         # (calé : l'axe se lit en COTES, des niveaux ronds)
            y = Y(haut - v if cale else v)
            out.append(_ligne(x_g, y, LW - 8, y, GRILLE, 1) + _txt(x_g - 6, y + 4, nombre(v, 1), 11, "end", DOUX))
        out.append(_txt(14, y0 + hh / 2, "Cote [m]" if cale else "Profondeur sous le TN [m]", 12, extra=f' transform="rotate(-90 14 {_f(y0 + hh / 2)})"'))
        # les repères : l'assise et la nappe — dans la marge de droite, ou au-dessus des colonnes du téléphone, en légende
        P = _placeur()
        out.append(_ligne(x_g, Y(z_ass), LW - 8, Y(z_ass), "#111", 1.8, "10 4"))
        a_nappe = nappe is not None and nappe <= Hmax and not cale
        if a_nappe:
            out.append(_ligne(x_g, Y(nappe), LW - 8, Y(nappe), BLEU, 1.4, "7 4"))
        if not e:
            DF.barrer(P, [(x_d, Y(z_ass)), (LW, Y(z_ass))], 2.0)
            if a_nappe:
                DF.barrer(P, [(x_d, Y(nappe)), (LW, Y(nappe))], 2.0)
            out.append(_pose(P, t_ass, 11.5, [(LW - 10, Y(z_ass) - 6, "end"), (LW - 10, Y(z_ass) + 15, "end"), (LW - 10, Y(z_ass) + 30, "end")], gras=True))
            if a_nappe:
                q = P.placer("▽ nappe", 11, [(LW - 60, Y(nappe) - 2, "start"), (LW - 60, Y(nappe) + 17, "start"), (LW - 60, Y(nappe) - 20, "start")])
                out.append(_nappe(LW - 52, q.y if q else Y(nappe)))
        for i, j in enumerate(rang):
            c = cols[j]
            xm = x_g + 8 + ecart * (i + .5)
            x0 = xm - lc / 2
            cum = dec[j]
            D_i = c.get("D", D) if cale else D
            # ce qui traverse la colonne : l'assise, la nappe, la profondeur d'influence — les noms des couches se posent entre eux
            traits = [Y(dec[j] + D_i), Y(z_ass)] + ([Y(dec[j] + nappe)] if nappe is not None else [])
            yi = Y(dec[j] + D_i + c["z_infl"]) if c.get("k") and c.get("z_infl") else None
            if yi is not None:
                traits.append(yi)
            occupe = [(y - 2, y + 2) for y in traits]
            noms = []
            for x in c["couches"]:
                if x["h"] <= 0:
                    continue
                z0, z1 = cum, cum + x["h"]
                cum = z1
                M = x.get("M") or 0.0
                coul = _teinte(M, lo, hi)
                out.append(f'<rect x="{_f(x0)}" y="{_f(Y(z0))}" width="{_f(lc)}" height="{_f(Y(z1) - Y(z0))}" fill="{coul}" stroke="#000" '
                           f'stroke-width=".6"/>')
                encre = _encre_sur(coul)
                valeur = f"M = {_module(x, M)} MPa" if M else "M manquant"
                if C.largeur_ecran(valeur, 10.5) > lc - 4:        # (une colonne étroite : l'unité est celle de M partout)
                    valeur = f"M {_module(x, M)}" if M else "—"
                noms.append(_nom_de_couche(xm, Y(z0), Y(z1), x["nom"], valeur, encre, encre if M else AMBRE, lc, occupe))
            out += noms
            for q_, li in enumerate(reversed(noms_col[j])):
                out.append(_txt(xm, y0 - (25 if e and cale else 10) - 14 * q_, escape(li), t_nom, gras=True))
            if cale:
                # la cote du terrain de ce sondage, sur son trait de surface ; sa nappe, à sa profondeur sous CE terrain
                out.append(_txt(xm, y0 - 12, f"terrain {_cote(c['terrain'])}", 11, couleur=DOUX) if e
                           else _txt(x0 + lc + 4, Y(dec[j]) + 4, _cote(c["terrain"]), 11, "start", DOUX))
                if nappe is not None and dec[j] + nappe <= Hmax:
                    out.append(_ligne(x0 - 7, Y(dec[j] + nappe), x0 + lc + 7, Y(dec[j] + nappe), BLEU, 1.4, "7 4"))
            if c.get("k"):
                kb, kh = c["k"]
                kt = f"k = {nombre(kb, 2)}" + (f" à {nombre(kh, 2)}" if abs(kh - kb) > 1e-9 else "")
                deux = C.largeur_ecran(kt, 12, True) > ecart - 6 and " à " in kt
                for q_, li in enumerate(kt.replace(" à ", "\nà ").split("\n") if deux else [kt]):
                    out.append(_txt(xm, y0 + hh + 20 + 15 * q_, li, 12, gras=True, couleur=VIOLET))
                if yi is not None and yi <= y0 + hh:
                    out.append(_ligne(x0 - 8, yi, x0 + lc + 8, yi, VERT, 1.8, "6 4"))
            else:
                for q_, li in enumerate(C.replier("écarté : aucun M", ecart - 4, 12 * 0.92, True)):
                    out.append(_txt(xm, y0 + hh + 20 + 15 * q_, li, 12, couleur=AMBRE, gras=True))
            # l'assise repérée sur le bord de la colonne
            ya = Y(dec[j] + D_i)
            out.append(_ligne(x0 - 7, ya, x0, ya, "#111", 2.2) + _ligne(x0 + lc, ya, x0 + lc + 7, ya, "#111", 2.2))
        y0 += hh + pas_rang
    y = y0 - pas_rang + 54
    leg = C.replier("k au centre, en MN/m³ · " + " ".join(pied), LW - 16, 11 * 0.92)
    if e:
        leg = C.replier(f"trait noir : {t_ass}" + (" · trait bleu : la nappe" if a_nappe else ""), LW - 16, 11 * 0.92) + leg
    for li in leg:
        out.append(_txt(LW / 2, y, li, 11, couleur=DOUX))
        y += 15.5
    return _svg(ident, LW, y - 15.5 + 8, "".join(out), "Sondages côte à côte")


# ------------------------------------------------------------------ 6 · mode 3 : k = q / w
def droite_qw(ident: str, x: Dict, F: Feuille = LARGE) -> str:
    """La loi de Winkler q = k·w : la droite par l'origine et le couple (w, q) saisi."""
    e = F.etroite
    LW, HW = F.l, 430.0 if e else F.h
    w, q, k = x["w"], x["q"], x["k_kNm3"]
    gx = graduations(0.0, w * 1.6 if w > 0 else 1.0, 4 if e else 6)
    gy = graduations(0.0, max(q * 1.6, 1.0), 6)
    cad = Cadre(66, 36, 318, 336, 0.0, gx[-1], 0.0, gy[-1]) if e else Cadre(80, 36, 592, HW - 86, 0.0, gx[-1], 0.0, gy[-1])
    out = [_titre(F, 20, "Loi de Winkler : q = k · w")[0], cad.axes(gx, gy, "Tassement w [mm]", "Pression q [kPa]")]
    clip = f"{ident}_clip"
    corps = []
    if k > 0:
        corps.append(_poly([(cad.X(0), cad.Y(0)), (cad.X(gx[-1]), cad.Y(k * gx[-1] / 1000.0))], VIOLET, 2.4))
    out.append(f'<g clip-path="url(#{clip})">{"".join(corps)}</g>')
    out.append(_ligne(cad.X(w), cad.Y(0), cad.X(w), cad.Y(q), DOUX, 1, "5 4") + _ligne(cad.X(0), cad.Y(q), cad.X(w), cad.Y(q), DOUX, 1, "5 4"))
    out.append(f'<circle cx="{_f(cad.X(w))}" cy="{_f(cad.Y(q))}" r="6" fill="#fff" stroke="{ROUGE}" stroke-width="2.4"/>')
    # le couple saisi, sous le point, à droite de son tireté : la droite passe au-dessus
    for i, t in enumerate((f"w = {nombre(w, SAISIE)} mm", f"q = {nombre(q, SAISIE)} kPa")):
        out.append(_txt(cad.X(w) + 10, cad.Y(q) + 24 + 17 * i, t, 12.5, "start", ROUGE, True))
    # la valeur de k, dans le coin que la droite laisse libre (en haut, à gauche)
    out.append(_boite(cad.x0 + 10, cad.y0 + 30, [f"k = {nombre(k / 1000.0, 2)} MN/m³"], VIOLET, "#f5f3ff", 13, "start"))
    return _svg(ident, LW, HW, "".join(out), "Loi de Winkler q = k·w", cad.clip(clip))


# ------------------------------------------------------------------ 7 · mode 4 : les théories comparées
def theories(ident: str, t: Dict, F: Feuille = LARGE) -> str:
    """Les cinq valeurs de k du mode 4 en barres horizontales, la valeur retenue (tassement calculé) mise en avant ; au
    téléphone, le nom de la méthode au-dessus de sa barre."""
    e, LW = F.etroite, F.l
    meth = t["methodes"]
    kmax = max([m["k"] for m in meth] + [1e-6])
    gx = graduations(0.0, kmax * (1.3 if e else 1.15), 4 if e else 5)
    ti, y = _titre(F, 18, "Cinq façons d'estimer k pour le même sol")
    out = [ti]
    dit = f"sol homogène E = {nombre(t['E'], SAISIE)} MPa · semelle {nombre(t['B'], SAISIE)} × {nombre(t['L'], SAISIE)} m · ν = {nombre(t['nu'], SAISIE)}"
    for li in C.replier(dit, LW - 12, 11.5 * 0.92):
        y += 17
        out.append(_txt(LW / 2, y, li, 11.5, couleur=DOUX))
    y0 = y + 16
    hb = 66.0 if e else (F.h - y0 - 46 - 26) / len(meth)
    cad = Cadre(16, y0, 366, hb * len(meth), 0.0, gx[-1], 0, len(meth)) if e else Cadre(250, y0, 420, hb * len(meth), 0.0, gx[-1], 0, len(meth))
    out.append(cad.axes(gx, None, "k [MN/m³]", ""))
    for i, m in enumerate(meth):
        ret = m["cle"] == "tassement"
        biais = m["cle"] == "ancienne"
        coul = VIOLET if ret else ("#FCD34D" if biais else "#A5B4C8")
        ym, h = (cad.y0 + i * hb + 38, 20.0) if e else (cad.y0 + i * hb + hb * 0.22, hb * 0.56)
        out.append(f'<rect x="{_f(cad.X(0))}" y="{_f(ym)}" width="{_f(max(cad.X(m["k"]) - cad.X(0), 1))}" height="{_f(h)}" rx="3" fill="{coul}"/>')
        if e:
            out.append(f'<rect x="{_f(cad.x0 + 1)}" y="{_f(ym - 33)}" width="{_f(cad.l - 2)}" height="30" fill="#fff"/>')
            out.append(_txt(cad.x0 + 6, ym - 20, escape(m["nom"]), 12, "start", ENCRE, ret) + _txt(cad.x0 + 6, ym - 6, escape(m["domaine"]), 11, "start", AMBRE if biais else DOUX))
        else:
            out.append(_txt(cad.x0 - 10, ym + h / 2 - 2, escape(m["nom"]), 12, "end", ENCRE, ret))
            out.append(_txt(cad.x0 - 10, ym + h / 2 + 13, escape(m["domaine"]), 11, "end", AMBRE if biais else DOUX))
        out.append(_txt(cad.X(m["k"]) + 7, ym + h / 2 + 5, nombre(m["k"], 2), 12.5, "start", VIOLET if ret else ENCRE, True))
    y = cad.y0 + cad.h + 62
    dit = f"retenue : tassement calculé · w = {nombre(t['tassement']['w_mm'], 1)} mm · profondeur d'influence {nombre(t['tassement']['z_influence'], 2)} m"
    for li in C.replier(dit, LW - 12, 11.5 * 0.92):
        out.append(_txt(LW / 2, y, li, 11.5, couleur=DOUX))
        y += 16
    return _svg(ident, LW, y - 16 + 9, "".join(out), "Comparaison des théories")


# ------------------------------------------------------------------ 8 · mode 5 : l'abaque des sols
def abaque(ident: str, a: Dict, F: Feuille = LARGE) -> str:
    """Les sols de la base : k de plaque 0,30 m (clair) et k corrigé pour la largeur B (foncé), en barres de plage sur
    une échelle logarithmique ; au téléphone, le nom du sol au-dessus de sa barre."""
    e, LW = F.etroite, F.l
    lignes = a["lignes"]
    n = len(lignes)
    vals = [v for x in lignes for v in (x["k_bas"], x["kp_max"]) if v > 0]
    lo = 10 ** math.floor(math.log10(min(vals))) if vals else 0.1
    hi = 10 ** math.ceil(math.log10(max(vals))) if vals else 1000.0
    t, y = _titre(F, 18, f"k de plaque 0,30 m et k corrigé pour B = {nombre(a['B'], SAISIE)} m (Terzaghi)")
    out = [t] + ([] if F.nue else [_txt(LW / 2, y + 17, "échelle logarithmique · k en MN/m³", 11, couleur=DOUX)])
    y -= 17 * F.nue                                               # (la note : l'axe et ses graduations le disent)
    leg = [(_ech_aire("#DDD6FE", 1), "k de plaque 0,30 m (tables)"), (_ech_aire(VIOLET, 1), f"k pour B = {nombre(a['B'], SAISIE)} m")]
    y0 = y + 28
    hl = 32.0 if e else min(23.0, (F.h - y0 - 74) / max(n, 1))
    cad = Cadre(20, y0, 360, n * hl, lo, hi, 0, n, x_log=True) if e else Cadre(256, y0, 420, n * hl, lo, hi, 0, n, x_log=True)
    gx = [10 ** x for x in range(int(round(math.log10(lo))), int(round(math.log10(hi))) + 1)]
    out.append(cad.axes(gx, None, "k [MN/m³]", "", nd_x=3))
    ep = 8.0 if e else hl - 8                                     # l'épaisseur de la barre claire ; la foncée en son milieu
    cat = None
    for i, x in enumerate(lignes):
        y = cad.y0 + i * hl
        if x["categorie"] != cat:
            cat = x["categorie"]
            if i:
                out.append(_ligne(8, y, cad.x0 + cad.l, y, "#CBD2DC", 1))
        yb = y + (20 if e else 4)
        if e:
            nom = escape(_coupe_nom(x["type"], 46))
            w = C.largeur_ecran(nom, 11.5) * 0.95
            out.append(f'<rect x="{_f(cad.x0 + 3)}" y="{_f(y + 4)}" width="{_f(w)}" height="14" fill="#fff"/>' + _txt(cad.x0 + 5, y + 15, nom, 11.5, "start"))
        else:
            out.append(_txt(cad.x0 - 9, y + hl / 2 + 4, escape(_coupe_nom(x["type"], 40)), 11.5 if hl >= 16 else 11, "end"))
        out.append(f'<rect x="{_f(cad.X(x["kp_min"]))}" y="{_f(yb)}" width="{_f(max(cad.X(x["kp_max"]) - cad.X(x["kp_min"]), 2))}" '
                   f'height="{_f(ep)}" rx="3" fill="#DDD6FE"/>')
        out.append(f'<rect x="{_f(cad.X(x["k_bas"]))}" y="{_f(yb + ep * 0.24)}" width="{_f(max(cad.X(x["k_haut"]) - cad.X(x["k_bas"]), 2))}" '
                   f'height="{_f(ep * 0.52)}" rx="2" fill="{VIOLET}"/>')
    y = cad.y0 + cad.h + 60
    out.append(_legende_plate(24 if e else 180, y, leg, 1 if e else 2, 250, 11.5))
    return _svg(ident, LW, y + (18.5 if e else 0) + 9, "".join(out), "Abaque des sols")


# ------------------------------------------------------------------ 9 · mode 6 : le plat en béton, à l'échelle
def plat(ident: str, p: Dict, F: Feuille = LARGE) -> str:
    """La coupe du contact d'un plat sur le béton, à l'échelle (mm) : le plat B, le lit de mortier t_g s'il y en a, la
    hauteur de béton mobilisée h_c = α·min(B, L) hachurée ; à droite la vue en plan B × L (dessous, au téléphone)."""
    e, LW = F.etroite, F.l
    B, L, hc = p["B"], p["L"], p["hc_m"] * 1000.0
    tg = p["tg"] if p["mortier"] else 0.0
    tp = max(min(B, L) * 0.08, 8.0)
    larg = max(B * 1.5, 120.0)
    haut = tp + tg + max(hc * 1.3, 0.4 * B, 40.0)
    t, yt = _titre(F, 18, "Raideur du contact : compression d'une hauteur de béton h_c")
    out = [t.replace("h_c", _m("h_c")), _txt(LW / 2, yt + 17, "coupe et vue en plan à l'échelle · cotes en mm", 11, couleur=DOUX)]
    zone_l, zone_h = (250.0, 250.0) if e else (340.0, F.h - yt - 17 - 78 - (56 if tg > 0 else 38))
    ech = min(zone_l / larg, zone_h / haut)
    x0 = (78.0 if e else 96.0) + (zone_l - larg * ech) / 2
    y0 = yt + 17 + 78
    X = lambda x: x0 + (x + larg / 2) * ech  # noqa: E731
    Y = lambda z: y0 + z * ech  # noqa: E731
    zb = tp + tg
    out.append(f'<rect x="{_f(X(-larg / 2))}" y="{_f(Y(zb))}" width="{_f(larg * ech)}" height="{_f((haut - zb) * ech)}" fill="{BETON}" '
               f'stroke="{ENCRE}" stroke-width="1.6"/>')
    out.append(f'<rect x="{_f(X(-B / 2))}" y="{_f(Y(zb))}" width="{_f(B * ech)}" height="{_f(min(hc, haut - zb) * ech)}" fill="url(#{ident}_beton)" '
               f'stroke="{ROUGE}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    if tg > 0:
        out.append(f'<rect x="{_f(X(-B / 2))}" y="{_f(Y(tp))}" width="{_f(B * ech)}" height="{_f(tg * ech)}" fill="{MORTIER}" stroke="{ENCRE}" '
                   f'stroke-width="1.2"/>')
    out.append(f'<rect x="{_f(X(-B / 2))}" y="{_f(Y(0))}" width="{_f(B * ech)}" height="{_f(tp * ech)}" fill="{PLAT}" stroke="{ENCRE}" '
               f'stroke-width="1.8"/>')
    for k in range(7):
        x = X(-B / 2 + B * (k + .5) / 7)
        out.append(_ligne(x, Y(0) - 32, x, Y(0) - 6, ROUGE, 1.6) + f'<path d="M{_f(x - 4)} {_f(Y(0) - 12)} L{_f(x + 4)} {_f(Y(0) - 12)} '
                                                                    f'L{_f(x)} {_f(Y(0) - 3)} Z" fill="{ROUGE}"/>')
    out.append(_cote_h(X(-B / 2), X(B / 2), Y(0) - 44, f"B = {nombre(B, SAISIE)}"))
    thc = f"h_c = {nombre(hc, 1)}"
    out.append(_cote_v(X(B / 2) + 26, Y(zb), Y(zb + min(hc, haut - zb)), thc.replace("_", ""), 12.5, gauche=False, brut=_m(thc)))
    # « plat » et « mortier », à gauche, face à leur lit — écartés quand les deux lits sont minces
    noms = [(Y(tp / 2) + 4, "plat")] + ([(Y(tp + tg / 2) + 4, f"mortier {nombre(tg, SAISIE)}")] if tg > 0 else [])
    if len(noms) == 2 and noms[1][0] - noms[0][0] < 15:
        noms = [(noms[1][0] - 15, "plat"), noms[1]]
    if len(noms) == 2 and noms[1][0] > Y(zb) - 2:                 # (« mortier … » reste au-dessus du béton)
        d = noms[1][0] - (Y(zb) - 4)
        noms = [(y - d, t_) for y, t_ in noms]
    for y, t_ in noms:
        out.append(_txt(X(-B / 2) - 8, y, t_, 12, "end", ENCRE, True))
    xl = LW / 2 if e else max(X(0), 170.0)
    y = Y(haut) + 22
    out.append(_txt(xl, y, _m(f"béton E_c = {nombre(p['E'], SAISIE)} GPa"), 12, couleur=ENCRE))
    y += 17
    out.append(_txt(xl, y, _m(f"h_c = α·min(B ; L) = {nombre(p['alpha'], SAISIE)} × {nombre(min(B, L), SAISIE)} mm"), 12, couleur=ENCRE))
    if tg > 0:
        y += 17
        out.append(_txt(xl, y, _m(f"mortier E_g = {nombre(p['Eg'], SAISIE)} GPa · t_g = {nombre(tg, SAISIE)} mm"), 12, couleur=ENCRE))
    # la vue en plan
    pl = 150.0 if e else 170.0
    e2 = pl / max(B, L)
    gx, gy = (LW / 2 - pl / 2 + 10, y + 54) if e else (500.0, yt + 17 + 58)
    px, py = gx + (pl - B * e2) / 2, gy + (pl - L * e2) / 2
    out.append(_txt(gx + pl / 2, (gy if e else py) - 24, "Vue en plan", 12.5, gras=True))
    out.append(f'<rect x="{_f(px)}" y="{_f(py)}" width="{_f(B * e2)}" height="{_f(L * e2)}" fill="{PLAT}" stroke="{ENCRE}" stroke-width="1.8"/>')
    tb = f"B = {nombre(B, SAISIE)}"
    yb = py + L * e2 + 26
    out.append(_cote_h(px, px + B * e2, yb, "" if B * e2 < C.largeur_ecran(tb, 12.5, True) else tb)
               + (_txt(px + B * e2 / 2, yb + 18, tb, 12.5, gras=True) if B * e2 < C.largeur_ecran(tb, 12.5, True) else "")
               + _cote_v(px - 20, py, py + L * e2, f"L = {nombre(L, SAISIE)}"))
    H = max(yb + 28, y + 12) if e else max(y + 12, yb + 28)
    return _svg(ident, LW, H, "".join(out), "Plat en béton", _hachures(ident))


# ------------------------------------------------------------------ les tableaux posés dans la toile
def tableau(classe: str, titre: str, entetes: List[str], lignes: List[List[str]], pied: str = "", alignes: str = "") -> str:
    """Un tableau HTML de la toile (vue « Tableau ») : en-têtes et cellules déjà mis en forme (HTML) ; ``alignes`` : une
    lettre par colonne, « g » à gauche, « d » à droite (par défaut : la première à gauche, les autres à droite)."""
    al = alignes or ("g" + "d" * (len(entetes) - 1))
    th = "".join(f'<th class="{"g" if a == "g" else "d"}">{h}</th>' for h, a in zip(entetes, al))
    tr = "".join("<tr>" + "".join(f'<td class="{"g" if a == "g" else "d"}">{c}</td>' for c, a in zip(li, al)) + "</tr>" for li in lignes)
    t = f'<div class="sol-t">{titre}</div>' if titre else ""
    p = f'<div class="sol-pied">{pied}</div>' if pied else ""
    return f'<table class="sol-tab {classe}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'.join([t, p])


def vue_tableaux(*blocs: str) -> str:
    """La vue d'un ou de plusieurs tableaux (un bloc HTML, pas un dessin) ; elle défile dans la feuille."""
    return f'<div class="sol-vue"><div class="sol-defile">{"".join(blocs)}</div></div>'
