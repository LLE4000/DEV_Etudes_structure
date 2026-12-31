# -*- coding: utf-8 -*-
"""LES TRAITS DES DESSINS SVG : une coordonnée, un trait, un texte et ses indices, les hachures de la matière — ce que les
dessins du site écrivent tous de la même façon (30/12/2026 : douze fichiers en avaient chacun leur copie). Rien n'est
calculé ici."""
import math
from html import escape
from typing import List, Optional, Sequence, Tuple

POLICE = "system-ui,-apple-system,'Segoe UI',Arial,sans-serif"


def centieme(x: float, nd: int = 2) -> str:
    """Une coordonnée ou une taille, sans zéro inutile."""
    s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def dixieme(x: float) -> str:
    return centieme(x, 1)


def ligne(x1, y1, x2, y2, couleur, lw, extra="") -> str:
    return (f'<line x1="{centieme(x1)}" y1="{centieme(y1)}" x2="{centieme(x2)}" y2="{centieme(y2)}" stroke="{couleur}" '
            f'stroke-width="{centieme(lw)}"{extra}/>')


def symbole(s: str, fs: float, indice: Optional[float] = None, bas: float = 0.32, virgule: bool = True) -> str:
    """Un texte « W_el,y = 389 » écrit avec ses indices (tspan décalé de ``bas``) et λ̄ surligné ; le texte est échappé.
    ``indice`` : la taille d'un indice (0,72 du corps à défaut — la note donne la sienne) ; ``virgule`` : la virgule qui
    finit un indice en fait partie."""
    out, i, s = "", 0, str(s)
    while i < len(s):
        j = s.find("_", i)
        if j < 0:
            out += escape(s[i:])
            break
        out += escape(s[i:j])
        k = j + 1
        while k < len(s) and (s[k].isalnum() or s[k] == ","):
            k += 1
        if not virgule and k > j + 1 and s[k - 1] == ",":
            k -= 1
        dy = bas * fs
        out += (f'<tspan font-size="{centieme(0.72 * fs if indice is None else indice)}" dy="{centieme(dy)}">{escape(s[j + 1:k])}</tspan>'
                f'<tspan dy="{centieme(-dy)}">\u200b</tspan>')
        i = k
    return out.replace("λ\u0304", '<tspan text-decoration="overline">λ</tspan>')


def texte(x, y, t, fs, ancre="middle", couleur="#15181F", gras=False, extra="", brut=False, indice=None, bas=0.32, virgule=True) -> str:
    """Un texte et ses indices (``symbole``) ; ``brut`` : tel quel."""
    poids = ' font-weight="650"' if gras else ""
    corps = t if brut else symbole(t, fs, indice, bas, virgule)
    return (f'<text x="{centieme(x)}" y="{centieme(y)}" text-anchor="{ancre}" font-size="{centieme(fs)}" fill="{couleur}" '
            f'font-family="{POLICE}"{poids}{extra}>{corps}</text>')


def hachures(anneaux: Sequence[Sequence[Tuple[float, float]]], pas: float) -> List[Tuple[float, float, float, float]]:
    """Hachures à 45° de la matière (règle pair-impair sur TOUS les contours : un trou reste blanc) : segments
    (x1, y1, x2, y2) sur les droites x + y = c, espacées de ``pas``."""
    aretes = [(r[i], r[(i + 1) % len(r)]) for r in anneaux for i in range(len(r))]
    cs = [x + y for r in anneaux for x, y in r]
    c0, c1 = min(cs), max(cs)
    d = pas * math.sqrt(2)
    out = []
    c = c0 + d / 2
    while c < c1:
        inter = []
        for (x1, y1), (x2, y2) in aretes:
            f1, f2 = x1 + y1 - c, x2 + y2 - c
            if (f1 < 0) != (f2 < 0):
                t = f1 / (f1 - f2)
                inter.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        inter.sort(key=lambda p: p[0])
        for k in range(0, len(inter) - 1, 2):
            (xa, ya), (xb, yb) = inter[k], inter[k + 1]
            if abs(xa - xb) > 1e-9:
                out.append((xa, ya, xb, yb))
        c += d
    return out
