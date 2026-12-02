# -*- coding: utf-8 -*-
"""Les DESSINS de la rubrique « Résistance des barres » de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3,
révision du 01/12/2026) : pour chaque famille, une VUE DE CÔTÉ et une COUPE cotées, avec le SENS de la traction (axiale,
aux deux bouts) et du cisaillement (transversal, de part et d'autre du plan cisaillé) — et, pour la tige filetée, le
PROFIL DU FILET agrandi.

- Tige filetée : le filet ISO DESSINÉ À SES COTES (``acier/tiges.geometrie``) — crête de P/8 sur d, flancs à 60°
  (30° de part et d'autre de la normale à l'axe), fond de P/6 sur d₃ ; le filet du dessous décalé d'un demi-pas (une
  hélice), les lignes de crête obliques sur la face vue ; le plan de cisaillement traverse le filetage. La coupe au plan
  cisaillé : d, d₃ (le noyau, hachuré) et d_s = (d₂ + d₃)/2, le diamètre de la section résistante A_s. Le profil du filet :
  deux pas, P, l'angle de 60°, les niveaux de d, d₂ et d₃.
- Tige DYWIDAG : un SCHÉMA DE PRINCIPE (le pas et le profil du filet ne sont pas publiés — dit sur le dessin) qui rend la
  barre reconnaissable : deux rangées de nervures de filet obliques sur deux faces opposées (la même hélice, interrompue),
  la bande lisse entre elles, Ø nominal et Ø sur filets (brochure, p. 3). Le cisaillement y est dessiné en tirets :
  « à vérifier selon le montage ».
- Fer à béton : un SCHÉMA DE PRINCIPE de barre à verrous « 2 chants » (memento Qualiroutes 4.24, p. 4) — deux nervures
  longitudinales, des verrous obliques ; la géométrie des verrous (hauteur, pas, angle) n'est pas sourcée : le dessin le
  dit. Le cisaillement suit le montage choisi : le plan du joint de reprise incliné de α sur la barre et le cisaillement le
  long du joint ; un goujon (méthode à définir) ; sinon « à définir ».

Les primitives (traits d'épaisseur fixe à l'écran, flèches de cote, cotes, rappels, renvois, textes et leur EMPRISE :
aucun texte coupé au bord, aucun sur un autre) sont celles des dessins des boulons (``dessin_biblio_boulon._Emprise``) :
une source. Fond papier blanc aux deux thèmes ; rien d'externe.
"""
import math
from typing import Dict, List, Tuple

from .dessin_biblio_boulon import (ACCENT, ACIER_FACE, ACIER_FLANC, ACIER_TRAIT, FILET, FILETAGE, HACHURE, NR, RAPPEL,
                                   TIGE, _degrade, _Emprise)
from .dessin_enrobage import _f, _indice, _mm
from .dessin_poutre import COTE, EFFORT, ENCRE

NERVURE = "#7D8CA0"            # les nervures et les verrous (un ton sous le filetage)
A_VERIFIER = "#8A96A6"         # un effort dont la capacité n'est pas établie : en tirets, gris
FOND_AS = "#DCE8FB"            # la section résistante A_s, sous le noyau hachuré


# ================================================================================================ les briques
def _force(D: _Emprise, x0: float, y0: float, x1: float, y1: float, couleur: str = EFFORT, tirets: bool = False) -> None:
    """Une FLÈCHE D'EFFORT de (x0, y0) à (x1, y1), sa pointe pleine en (x1, y1) : un trait épais d'épaisseur fixe à
    l'écran ; en tirets quand la capacité n'est pas établie. La pointe porte ``data-effort`` (« plein » ou « tirets ») :
    le harnais la retrouve et mesure sa taille À L'ÉCRAN."""
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    a, b = D.u * 0.7, D.u * 0.27
    bx, by = x1 - ux * a, y1 - uy * a
    t = f' stroke-dasharray="6 4"' if tirets else ""
    D.g.append(f'<line x1="{_f(x0)}" y1="{_f(y0)}" x2="{_f(bx)}" y2="{_f(by)}" stroke="{couleur}" stroke-width="2.4" '
               f'vector-effect="non-scaling-stroke" stroke-linecap="round"{t}/>')
    D.g.append(f'<path d="M{_f(x1)} {_f(y1)} L{_f(bx - uy * b)} {_f(by + ux * b)} L{_f(bx + uy * b)} {_f(by - ux * b)} Z" fill="{couleur}" '
               f'data-effort="{"tirets" if tirets else "plein"}"/>')
    for x, y in ((x0, y0), (x1, y1), (bx - uy * b, by + ux * b), (bx + uy * b, by - ux * b)):
        D.point(x, y)


def _traction(D: _Emprise, x_g: float, x_d: float, ecart: float, texte: str = "traction") -> None:
    """La traction, axiale, aux deux bouts de la barre (de ``x_g`` à gauche, de ``x_d`` à droite), le mot au-dessus de
    la flèche de droite."""
    u = D.u
    _force(D, x_g - u * 0.45, 0.0, x_g - u * 0.45 - ecart, 0.0)
    _force(D, x_d + u * 0.45, 0.0, x_d + u * 0.45 + ecart, 0.0)
    D.txt(x_d + u * 0.5, -u * 0.55, texte, 0.9, "start", couleur=EFFORT)


def _dents(x0: float, x1: float, P: float, phase: float, y_crete: float, y_fond: float) -> List[Tuple[float, float]]:
    """La silhouette d'un FILET ISO entre x0 et x1 : crête de P/8 centrée sur phase + k·P (à y_crete), flancs à 30° de
    la normale, fond de P/6 centré à mi-pas (à y_fond) — les sommets, coupés à x0 et x1."""
    s = []
    k = math.floor((x0 - phase) / P) - 1
    while True:
        xc = phase + k * P
        for dx, y in ((-P / 16, y_crete), (P / 16, y_crete), (P / 2 - P / 12, y_fond), (P / 2 + P / 12, y_fond)):
            s.append((xc + dx, y))
        if xc > x1 + P:
            break
        k += 1
    out: List[Tuple[float, float]] = []
    for (xa, ya), (xb, yb) in zip(s, s[1:]):
        if xb < x0 or xa > x1:
            continue
        if xa < x0 <= xb and xb > xa:
            out.append((x0, ya + (yb - ya) * (x0 - xa) / (xb - xa)))
        if x0 <= xa <= x1:
            out.append((xa, ya))
        if xa < x1 < xb:
            out.append((x1, ya + (yb - ya) * (x1 - xa) / (xb - xa)))
    if not out or out[-1][0] < x1:
        out.append((x1, out[-1][1] if out else y_crete))
    return out


def _chemin(points: List[Tuple[float, float]], ferme: bool = True) -> str:
    return "M" + " L".join(f"{_f(x)} {_f(y)}" for x, y in points) + (" Z" if ferme else "")


def _hachures_disque(D: _Emprise, ident: str, r: float, pas: float) -> None:
    """Un disque de rayon ``r`` coupé, hachuré à 45° (le noyau d'une barre en coupe)."""
    cid = f"{ident}_hc"
    traits, c = [], -2 * r
    while c < 2 * r:
        traits.append(f"M{_f(c - r)} {_f(r)} L{_f(c + r)} {_f(-r)}")
        c += pas
    D.g.append(f'<clipPath id="{cid}"><circle cx="0" cy="0" r="{_f(r)}"/></clipPath>'
               f'<path d="{" ".join(traits)}" stroke="{HACHURE}" stroke-width="0.7" vector-effect="non-scaling-stroke" fill="none" '
               f'clip-path="url(#{cid})"/>')


def _cercle(D: _Emprise, r: float, couleur: str = ACIER_TRAIT, px: float = 1.2, fond: str = "none", tirets: str = "") -> None:
    t = f' stroke-dasharray="{tirets}"' if tirets else ""
    D.g.append(f'<circle cx="0" cy="0" r="{_f(r)}" fill="{fond}" stroke="{couleur}" stroke-width="{_f(px)}" vector-effect="non-scaling-stroke"{t}/>')
    D.point(-r, -r)
    D.point(r, r)


def _renvois_droite(D: _Emprise, items: List[Tuple[float, float, str, str]], x_texte: float, y_haut: float, pas: float) -> None:
    """Des renvois rangés à DROITE d'une coupe, de haut en bas : (point visé x, y, texte, couleur) — un texte par ligne,
    ``pas`` entre deux lignes."""
    for i, (x0, y0, t, c) in enumerate(items):
        D.renvoi(x0, y0, x_texte, y_haut + i * pas, t, couleur=c)


# ================================================================================================ 1 · la tige filetée
def vue_tige(ident: str, g: Dict, grand: bool = False) -> str:
    """La vue de côté cotée d'une tige filetée (``g`` : ``tiges.geometrie``) : le filet ISO à ses cotes, le
    pas P, le diamètre d, les lignes de fond (d₃), le plan de cisaillement à travers le filetage, la traction et le
    cisaillement."""
    d, P, d3 = g["d"], g["P"], g["d3"]
    R, r3 = d / 2, d3 / 2
    L = 3.2 * d
    u = d * (0.22 if grand else 0.26)
    D = _Emprise(ident, u)
    gid = f"{ident}_gf"
    D.defs.append(_degrade(gid, FILETAGE))
    haut = _dents(0.0, L, P, 0.0, -R, -r3)
    bas = _dents(0.0, L, P, P / 2, R, r3)
    D.chemin(_chemin(haut + bas[::-1]), f"url(#{gid})", None)
    # les lignes de crête de l'hélice sur la face vue (de la crête du dessus à celle du dessous, un demi-pas plus loin), puis
    # les lignes de fond (d₃, en trait fin)
    lignes, k = [], 0
    while k * P <= L:
        x = k * P
        x2 = x + P / 2
        if x2 <= L:
            lignes.append(f"M{_f(x)} {_f(-R)} L{_f(x2)} {_f(R)}")
        k += 1
    D.chemin(" ".join(lignes), "none", FILET, 0.7)
    for y in (-r3, r3):
        D.trait(0.0, y, L, y, FILET, 0.6)
    D.chemin(_chemin(haut + bas[::-1]), "none", ACIER_TRAIT, 1.2)
    D.T.ligne(-u * 0.3, 0, L + u * 0.3, 0, COTE, 0.5, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")
    # le plan de cisaillement (il traverse le filetage), son nom à sa droite, au-dessus de la tige
    x_p = round(0.56 * L / P) * P + P / 4
    D.g.append(f'<line x1="{_f(x_p)}" y1="{_f(-R - u * 0.5)}" x2="{_f(x_p)}" y2="{_f(R + u * 0.5)}" stroke="{ACCENT}" '
               f'stroke-width="2" vector-effect="non-scaling-stroke" stroke-dasharray="7 4"/>')
    D.txt(x_p + u * 0.35, -R - u * 0.75, "plan de cisaillement", 0.9, "start", couleur=ACCENT, fond=True)
    # les efforts : la traction aux deux bouts ; le cisaillement de part et d'autre du plan (au-dessus à gauche, vers le
    # bas ; en dessous à droite, vers le haut)
    _traction(D, 0.0, L, u * 2.8)
    _force(D, x_p - u * 0.9, -R - u * 3.1, x_p - u * 0.9, -R - u * 0.25)
    _force(D, x_p + u * 0.9, R + u * 3.1, x_p + u * 0.9, R + u * 0.25)
    D.txt(x_p + u * 1.6, R + u * 2.7, "cisaillement", 0.9, "start", couleur=EFFORT)
    # le pas P, au-dessus, à gauche (entre deux crêtes) ; d par un renvoi sous la tige
    y_P = -R - u * 1.35
    for x in (P, 2 * P):
        D.rappel_v(x, -R, y_P)
    D.cote_h(P, 2 * P, y_P, "P = " + _mm(P))
    x_d = (round(0.2 * L / P) + 0.5) * P
    D.renvoi(x_d, R, x_d + u * 0.6, R + u * 1.9, "d = " + _mm(d))
    titre = (f"vue de côté de la tige M{_mm(d)} : filet ISO à 60°, pas {_mm(P)} mm, diamètre {_mm(d)} mm ; plan de cisaillement à "
             "travers le filetage ; traction axiale, cisaillement transversal")
    return D.svg(titre)


def coupe_tige(ident: str, g: Dict, grand: bool = False) -> str:
    """La coupe au plan de cisaillement : le cercle des crêtes (d), le noyau hachuré (d₃), le diamètre sur flancs (d₂,
    en tirets) et le cercle de la section résistante (d_s, son aire A_s)."""
    d, d2, d3, ds, As = g["d"], g["d2"], g["d3"], g["ds"], g["As"]
    R, r2, r3, rs = d / 2, d2 / 2, d3 / 2, ds / 2
    u = d * (0.13 if grand else 0.15)
    D = _Emprise(ident, u)
    D.g.append(f'<circle cx="0" cy="0" r="{_f(R)}" fill="{ACIER_FLANC}"/>')
    D.g.append(f'<circle cx="0" cy="0" r="{_f(rs)}" fill="{FOND_AS}"/>')
    D.g.append(f'<circle cx="0" cy="0" r="{_f(r3)}" fill="{ACIER_FACE}"/>')
    _hachures_disque(D, ident, r3, u * 0.55)
    _cercle(D, R, ACIER_TRAIT, 1.2)
    _cercle(D, r2, FILET, 0.8, tirets="5 3")
    _cercle(D, r3, ACIER_TRAIT, 1.0)
    _cercle(D, rs, ACCENT, 1.6, tirets="7 3")
    D.T.ligne(-R - u * 0.5, 0, R + u * 0.5, 0, COTE, 0.5, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")
    D.T.ligne(0, -R - u * 0.5, 0, R + u * 0.5, COTE, 0.5, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")

    def pt(r, deg):
        a = math.radians(deg)
        return r * math.cos(a), r * math.sin(a)
    x_t = R + u * 1.3
    items = [(*pt(R, -58), "d = " + _mm(d), ENCRE), (*pt(r2, -22), _indice("d", "2", " = " + _mm(round(d2, 2)), u), ENCRE),
             (*pt(rs, 14), _indice("d", "s", " = " + _mm(round(ds, 2)), u), ACCENT), (*pt(r3, 48), _indice("d", "3", " = " + _mm(round(d3, 2)), u), ENCRE)]
    _renvois_droite(D, items, x_t, -R * 0.95, u * 1.45)
    D.txt(0.0, R + u * 1.55, _indice("A", "s", f" = {_mm(As)} mm²", u), 0.95, couleur=ACCENT, gras=True)
    titre = (f"coupe de la tige M{_mm(d)} au plan de cisaillement : d {_mm(d)} mm, d₂ {_mm(round(d2, 2))} mm, d₃ {_mm(round(d3, 2))} mm, "
             f"d_s {_mm(round(ds, 2))} mm, A_s {_mm(As)} mm²")
    return D.svg(titre)


def profil_filet(ident: str, g: Dict, grand: bool = False) -> str:
    """Le PROFIL DU FILET ISO, agrandi, sur deux pas : la crête (P/8), les flancs à 60°, le fond (P/6) sur d₃ ; le pas
    P, l'angle de 60°, les niveaux de d, d₂ et d₃ (la matière est sous le profil, vers l'axe)."""
    d, P, d2, d3, H = g["d"], g["P"], g["d2"], g["d3"], g["H"]
    h3 = (d - d3) / 2
    y2 = (d - d2) / 2
    u = P * (0.18 if grand else 0.2)
    D = _Emprise(ident, u)
    x0, x1 = -P * 0.3, 2 * P + P * 0.3
    prof = _dents(x0, x1, P, 0.0, 0.0, h3)
    bas = h3 + u * 1.2
    gid = f"{ident}_gp"
    D.defs.append(_degrade(gid, FILETAGE))
    D.chemin(_chemin(prof + [(x1, bas), (x0, bas)]), f"url(#{gid})", None)
    D.chemin(_chemin(prof, ferme=False), "none", ACIER_TRAIT, 1.4)
    D.point(x0, bas)
    # les niveaux de d, d₂ et d₃ et leur nom, à droite
    for y, t, tir in ((0.0, "d = " + _mm(d), ""), (y2, _indice("d", "2", " = " + _mm(round(d2, 2)), u), "5 3"),
                      (h3, _indice("d", "3", " = " + _mm(round(d3, 2)), u), "")):
        D.g.append(f'<line x1="{_f(x0)}" y1="{_f(y)}" x2="{_f(x1 + u * 0.6)}" y2="{_f(y)}" stroke="{RAPPEL}" stroke-width="0.8" '
                   f'vector-effect="non-scaling-stroke"{(" stroke-dasharray=" + chr(34) + tir + chr(34)) if tir else ""}/>')
        D.txt(x1 + u * 0.85, y + u * 0.32, t, 0.85, "start")
    # l'angle de 60° entre les deux flancs du creux : un arc centré au sommet du triangle générateur (7H/8 sous d)
    xa, ya = P / 2, 7 * H / 8
    r_a = 0.55 * H
    pg = (xa - 0.5 * r_a, ya - math.sqrt(3) / 2 * r_a)
    pd = (xa + 0.5 * r_a, ya - math.sqrt(3) / 2 * r_a)
    D.g.append(f'<path d="M{_f(pg[0])} {_f(pg[1])} A{_f(r_a)} {_f(r_a)} 0 0 1 {_f(pd[0])} {_f(pd[1])}" fill="none" stroke="{ACCENT}" '
               f'stroke-width="1.3" vector-effect="non-scaling-stroke"/>')
    D.txt(xa, ya - r_a - u * 0.3, "60°", 0.85, couleur=ACCENT, fond=True)
    # le pas, au-dessus de deux crêtes
    y_P = -u * 1.4
    for x in (0.0, P):
        D.rappel_v(x, 0.0, y_P)
    D.cote_h(0.0, P, y_P, "P = " + _mm(P))
    titre = f"profil du filet ISO à 60° de la tige M{_mm(d)} : pas {_mm(P)} mm, d {_mm(d)}, d₂ {_mm(round(d2, 2))}, d₃ {_mm(round(d3, 2))} mm"
    return D.svg(titre)


# ================================================================================================ 2 · la tige DYWIDAG
def _pas_schema(d_nom: float) -> float:
    """Le pas DESSINÉ d'une tige DYWIDAG : une convention de dessin (0,6 · Ø), jamais une donnée — le pas n'est pas
    publié."""
    return 0.6 * d_nom


def vue_dywidag(ident: str, b: Dict, grand: bool = False) -> str:
    """La vue de côté d'une tige DYWIDAG (``b`` : ``acier/dywidag.barre``), en SCHÉMA DE PRINCIPE : deux rangées de
    nervures de filet obliques (la même hélice, interrompue par la bande lisse), le Ø nominal et le Ø sur filets, « pas
    non publié » ; la traction ; le cisaillement en tirets, « à vérifier »."""
    dn, df = b["d_nom"], b["d_filet"]
    r, Rf = dn / 2, df / 2
    p = _pas_schema(dn)
    L = 3.4 * dn
    u = dn * (0.23 if grand else 0.27)
    D = _Emprise(ident, u)
    gt = f"{ident}_gt"
    D.defs.append(_degrade(gt, TIGE))
    D.g.append(f'<rect x="0" y="{_f(-r)}" width="{_f(L)}" height="{_f(2 * r)}" fill="url(#{gt})"/>')
    # les nervures : la même hélice vue de face — un segment en haut (du bord jusqu'à 0,3·r), un segment en bas (de 0,3·r au
    # bord), un demi-pas plus loin ; elles dépassent de la silhouette (Ø sur filets) là où l'hélice la touche
    w = 0.2 * p
    k = 0
    nerv = []
    while k * p - p / 2 <= L:
        x = k * p
        for (ya, yb) in ((-r, -0.3 * r), (0.3 * r, r)):
            xa = x + (ya + r) / (2 * r) * p / 2
            xb = x + (yb + r) / (2 * r) * p / 2
            pts = [(xa, ya), (xa + w, ya), (xb + w, yb), (xb, yb)]
            if min(q[0] for q in pts) >= 0 and max(q[0] for q in pts) <= L:
                nerv.append(_chemin(pts))
        for (xs, ys, sens) in ((x, -r, -1), (x + p / 2, r, 1)):
            if xs - w * 0.2 >= 0 and xs + w * 1.2 <= L:
                nerv.append(_chemin([(xs - w * 0.15, ys), (xs + w * 0.1, ys + sens * (Rf - r)), (xs + w * 0.9, ys + sens * (Rf - r)),
                                     (xs + w * 1.15, ys)]))
                D.point(xs, ys + sens * (Rf - r))
        k += 1
    D.chemin(" ".join(nerv), NERVURE, ACIER_TRAIT, 0.9)
    D.trait(0.0, -r, L, -r, ACIER_TRAIT, 1.2)
    D.trait(0.0, r, L, r, ACIER_TRAIT, 1.2)
    for x in (0.0, L):
        D.trait(x, -r, x, r, ACIER_TRAIT, 1.2)
    D.T.ligne(-u * 0.3, 0, L + u * 0.3, 0, COTE, 0.5, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")
    # les cotes À GAUCHE, les efforts À DROITE (aucun texte barré) : le pas — dessiné, PAS publié — au-dessus des deux
    # premières nervures ; sous la barre, le Ø nominal (sur le noyau, entre deux nervures) puis le Ø sur filets (sous une
    # nervure)
    y_p = -Rf - u * 1.35
    xp0 = w * 0.5
    for x in (xp0, xp0 + p):
        D.rappel_v(x, -Rf, y_p)
    D.cote_h(xp0, xp0 + p, y_p, "pas : non publié", couleur=NR)
    x_n = p
    D.renvoi(x_n, r, x_n + u * 0.45, Rf + u * 1.6, f"Ø nominal {_mm(dn)}")
    x_f = p / 2 + w * 0.5
    D.renvoi(x_f, Rf, x_f - u * 0.15, Rf + u * 3.1, f"Ø sur filets {_mm(df)}")
    # les efforts : la traction ; le cisaillement en tirets, à vérifier (son nom sur deux lignes, contre la flèche du bas)
    _traction(D, 0.0, L, u * 2.8)
    x_c = 0.76 * L
    _force(D, x_c - u * 0.9, -Rf - u * 3.0, x_c - u * 0.9, -Rf - u * 0.25, A_VERIFIER, tirets=True)
    _force(D, x_c + u * 0.9, Rf + u * 3.0, x_c + u * 0.9, Rf + u * 0.25, A_VERIFIER, tirets=True)
    D.txt(x_c + u * 1.5, Rf + u * 1.9, "cisaillement", 0.9, "start", couleur=NR)
    D.txt(x_c + u * 1.5, Rf + u * 3.0, "à vérifier", 0.9, "start", couleur=NR)
    titre = (f"vue de côté de la tige DYWIDAG {b['reference']} (schéma de principe) : nervures de filet sur deux faces, bande lisse, "
             f"Ø nominal {_mm(dn)} mm, Ø sur filets {_mm(df)} mm, pas non publié ; traction ; cisaillement à vérifier selon le montage")
    return D.svg(titre)


def coupe_dywidag(ident: str, b: Dict, grand: bool = False) -> str:
    """La coupe d'une tige DYWIDAG (schéma) : le noyau (Ø nominal), les deux secteurs de nervures sur deux faces
    opposées (jusqu'au Ø sur filets), les deux bandes lisses entre elles."""
    dn, df = b["d_nom"], b["d_filet"]
    r, Rf = dn / 2, df / 2
    u = dn * (0.15 if grand else 0.17)
    D = _Emprise(ident, u)
    demi = 55.0                                     # demi-ouverture d'un secteur de nervures (schéma)

    def secteur(centre_deg: float) -> str:
        a0, a1 = math.radians(centre_deg - demi), math.radians(centre_deg + demi)
        p0 = (Rf * math.cos(a0), Rf * math.sin(a0))
        p1 = (Rf * math.cos(a1), Rf * math.sin(a1))
        q1 = (r * math.cos(a1), r * math.sin(a1))
        q0 = (r * math.cos(a0), r * math.sin(a0))
        return (f"M{_f(p0[0])} {_f(p0[1])} A{_f(Rf)} {_f(Rf)} 0 0 1 {_f(p1[0])} {_f(p1[1])} L{_f(q1[0])} {_f(q1[1])} "
                f"A{_f(r)} {_f(r)} 0 0 0 {_f(q0[0])} {_f(q0[1])} Z")
    D.chemin(secteur(-90.0) + " " + secteur(90.0), NERVURE, ACIER_TRAIT, 1.0)
    D.g.append(f'<circle cx="0" cy="0" r="{_f(r)}" fill="{ACIER_FACE}"/>')
    _hachures_disque(D, ident, r, u * 0.55)
    _cercle(D, r, ACIER_TRAIT, 1.2)
    D.point(-Rf, -Rf)
    D.point(Rf, Rf)
    # les cotes seules (les noms des parties sont dans la légende de la figure : un texte de chaque côté rapetissait tout le
    # dessin — 9 px à 249 px de large, mesuré le 01/12/2026) : Ø sur filets (verticale, à droite, à travers les nervures),
    # « sur filets » dessous ; Ø nominal (horizontale, dessous, à travers les bandes lisses)
    x_v = Rf + u * 1.3
    for y in (-Rf, Rf):
        D.rappel_h(y, 0.0, x_v)
    D.cote_v(x_v, -Rf, Rf, f"Ø {_mm(df)}", cote="droite")
    D.txt(x_v + u * 0.45, u * 1.45, "sur filets", 0.8, "start")
    y_h = Rf + u * 1.6
    for x in (-r, r):
        D.rappel_v(x, 0.0, y_h)
    D.cote_h(-r, r, y_h, f"Ø {_mm(dn)} nominal")
    titre = (f"coupe de la tige DYWIDAG {b['reference']} (schéma) : noyau Ø {_mm(dn)} mm, nervures de filet sur deux faces jusqu'à "
             f"Ø {_mm(df)} mm, deux bandes lisses")
    return D.svg(titre)


# ================================================================================================ 3 · le fer à béton
def vue_fer(ident: str, d: float, cas: str = "a_definir", alpha: float = 90.0, grand: bool = False) -> str:
    """La vue de côté d'une barre à verrous (SCHÉMA DE PRINCIPE « 2 chants ») : les deux nervures longitudinales (en haut
    et en bas), les verrous obliques entre elles ; la traction ; le cisaillement selon le montage — le plan du joint de
    reprise incliné de α sur la barre et le cisaillement le long du joint, ou le plan d'un goujon, ou « à définir »."""
    r = d / 2
    hr = 0.07 * d                                   # la saillie des nervures, au schéma
    c = 0.65 * d                                    # l'espacement des verrous, au schéma
    L = 3.4 * d
    u = d * (0.23 if grand else 0.27)
    D = _Emprise(ident, u)
    gt = f"{ident}_gt"
    D.defs.append(_degrade(gt, TIGE))
    D.g.append(f'<rect x="0" y="{_f(-r)}" width="{_f(L)}" height="{_f(2 * r)}" fill="url(#{gt})"/>')
    # les verrous : des croissants obliques, d'une nervure longitudinale à l'autre
    verrous, x = [], c * 0.45
    while x + 0.42 * d < L:
        x_h, x_b = x, x + 0.42 * d
        e = 0.16 * c
        verrous.append(f"M{_f(x_h)} {_f(-r + hr)} Q{_f((x_h + x_b) / 2 + e)} {_f(0)} {_f(x_b)} {_f(r - hr)} "
                       f"Q{_f((x_h + x_b) / 2 - e)} {_f(0)} {_f(x_h)} {_f(-r + hr)} Z")
        x += c
    D.chemin(" ".join(verrous), NERVURE, ACIER_TRAIT, 0.8)
    # les deux nervures longitudinales, en saillie sur la silhouette
    for y0, y1 in ((-r - hr, -r + hr * 0.6), (r - hr * 0.6, r + hr)):
        D.g.append(f'<rect x="0" y="{_f(y0)}" width="{_f(L)}" height="{_f(y1 - y0)}" fill="{NERVURE}" stroke="{ACIER_TRAIT}" '
                   f'stroke-width="0.9" vector-effect="non-scaling-stroke"/>')
        D.point(0.0, y0)
        D.point(L, y1)
    for xx in (0.0, L):
        D.trait(xx, -r - hr, xx, r + hr, ACIER_TRAIT, 1.2)
    D.T.ligne(-u * 0.3, 0, L + u * 0.3, 0, COTE, 0.5, f"{_f(u * 0.8)} {_f(u * 0.2)} {_f(u * 0.1)} {_f(u * 0.2)}")
    # (le Ø est coté sur la coupe ; « schéma de principe » est la légende de la figure, dans la fiche : la vue de côté ne
    #  porte que les efforts et le plan cisaillé — aucun texte n'y croise une flèche)
    _traction(D, 0.0, L, u * 2.8)
    # le cisaillement selon le montage
    x_j = 0.6 * L
    ext = r + u * 1.6
    if cas == "joint":
        a = math.radians(alpha)
        dx, dy = math.cos(a), -math.sin(a)          # la direction du joint (α sur l'axe de la barre)
        D.g.append(f'<line x1="{_f(x_j - dx * ext)}" y1="{_f(-dy * ext)}" x2="{_f(x_j + dx * ext)}" y2="{_f(dy * ext)}" stroke="{ACCENT}" '
                   f'stroke-width="2" vector-effect="non-scaling-stroke" stroke-dasharray="7 4"/>')
        D.point(x_j - dx * ext, -dy * ext)
        D.point(x_j + dx * ext, dy * ext)
        # le nom du joint au bout haut de son trait, l'angle α au-dessus (deux lignes : jamais l'une sur l'autre ; la fiche
        # dit « joint de reprise » en toutes lettres)
        xt, yt = x_j + dx * ext + u * 0.3, dy * ext
        D.txt(xt, yt - u * 0.25, "joint", 0.9, "start", couleur=ACCENT, fond=True)
        D.txt(xt, yt - u * 1.35, f"α = {_mm(alpha)}°", 0.85, "start", couleur=ACCENT, fond=True)
        # le cisaillement LE LONG du joint, de part et d'autre (au-dessus à gauche, en dessous à droite), hors de la barre
        n = u * 2.6
        ox = -u * 1.1
        yc = r + u * 1.9
        _force(D, x_j + ox + dx * n / 2, -yc + dy * n / 2, x_j + ox - dx * n / 2, -yc - dy * n / 2)
        _force(D, x_j - ox - dx * n / 2, yc - dy * n / 2, x_j - ox + dx * n / 2, yc + dy * n / 2)
        D.txt(x_j - ox + u * 0.9 + dx * n / 2, r + u * 2.6, "cisaillement", 0.9, "start", couleur=EFFORT)
    else:
        D.g.append(f'<line x1="{_f(x_j)}" y1="{_f(-ext)}" x2="{_f(x_j)}" y2="{_f(ext)}" stroke="{ACCENT if cas == "goujon" else A_VERIFIER}" '
                   f'stroke-width="2" vector-effect="non-scaling-stroke" stroke-dasharray="7 4"/>')
        D.point(x_j, -ext)
        D.point(x_j, ext)
        _force(D, x_j - u * 0.9, -r - u * 3.0, x_j - u * 0.9, -r - hr - u * 0.2, A_VERIFIER, tirets=True)
        _force(D, x_j + u * 0.9, r + u * 3.0, x_j + u * 0.9, r + hr + u * 0.2, A_VERIFIER, tirets=True)
        l1, l2 = ("goujon :", "méthode à définir") if cas == "goujon" else ("cisaillement :", "à définir")
        D.txt(x_j + u * 1.5, r + u * 1.9, l1, 0.9, "start", couleur=NR)
        D.txt(x_j + u * 1.5, r + u * 3.0, l2, 0.9, "start", couleur=NR)
    titre = (f"vue de côté d'une barre à verrous Ø {_mm(d)} (schéma de principe : deux nervures longitudinales, verrous obliques) ; traction ; "
             + ("cisaillement le long du joint de reprise" if cas == "joint" else ("goujon, méthode à définir" if cas == "goujon" else "cisaillement à définir selon le montage")))
    return D.svg(titre)


def coupe_fer(ident: str, d: float, grand: bool = False) -> str:
    """La coupe d'une barre à verrous (schéma) : le noyau hachuré (Ø nominal), les deux nervures longitudinales, le cercle
    des verrous en tirets."""
    r = d / 2
    hr = 0.07 * d
    u = d * (0.11 if grand else 0.12)
    D = _Emprise(ident, u)
    _cercle(D, r + hr, NERVURE, 0.8, tirets="4 3")
    for y0, y1 in ((-r - hr, -r + hr), (r - hr, r + hr)):
        D.g.append(f'<rect x="{_f(-0.16 * d)}" y="{_f(y0)}" width="{_f(0.32 * d)}" height="{_f(y1 - y0)}" rx="{_f(hr * 0.4)}" fill="{NERVURE}" '
                   f'stroke="{ACIER_TRAIT}" stroke-width="0.9" vector-effect="non-scaling-stroke"/>')
    D.g.append(f'<circle cx="0" cy="0" r="{_f(r)}" fill="{ACIER_FACE}"/>')
    _hachures_disque(D, ident, r, u * 0.55)
    _cercle(D, r, ACIER_TRAIT, 1.2)
    y_h = r + hr + u * 1.6
    for x in (-r, r):
        D.rappel_v(x, 0.0, y_h)
    D.cote_h(-r, r, y_h, f"Ø {_mm(d)} nominal")
    # (une seule étiquette, courte : les verrous sont dits par la légende de la figure)
    D.renvoi(0.16 * d * 0.6, -r - hr * 0.5, r + u * 0.7, -r - u * 0.6, "nervure")
    titre = f"coupe d'une barre à verrous Ø {_mm(d)} (schéma de principe) : noyau, deux nervures longitudinales, verrous"
    return D.svg(titre)
