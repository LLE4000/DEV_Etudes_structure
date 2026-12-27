# -*- coding: utf-8 -*-
"""Les dessins du module « Choix de profilé » : la SECTION du profilé retenu à l'échelle (contour exact du catalogue,
hachures, axes y-y et z-z, cotes h et b, repères t_w, t_f, r, la fiche des dimensions et des propriétés) ; et la
palette, les textes et les traits que le dessin de la barre (api_web/dessin_barre.py) lui emprunte.

Rien n'est calculé ici : le contour vient d'``acier/profiles`` (source unique, celle du catalogue et de son calcul).
Le style suit les dessins du garde-corps et de la poutre : traits noirs, acier gris hachuré à 45°, cotes fines à traits
obliques, efforts en rouge. Toutes les longueurs de la SECTION sont en mm de la scène, les épaisseurs de trait et les
textes proportionnels à la plus grande dimension : le dessin a la même allure de l'IPE 80 au HL 1100.
"""
import math
from dataclasses import dataclass
from html import escape
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from acier.profiles import familles as FA
from acier.profiles.designation import ecrite
from rdm import placement as PL

from . import commun as C
from . import dessin_formats as DF
from . import profil_mots as M

ENCRE, ACIER, HACH, COTE, AXE, EFFORT = "#15181F", "#DCE2E9", "#8794A3", "#5B6573", "#7A8290", "#9C3341"
GRIS, GRILLE, MUET, ACCENT, ETOILE = "#A7B0BD", "#E7EAEF", "#6B7280", "#2B4BCF", "#E0A100"
CISAILLEMENT = "#0F766E"         # l'effort tranchant (le diagramme de V de la barre) et le cisaillement (le dessin des contraintes)
# (« v » : à vérifier — une méthode hors de son domaine (lot A) : l'ocre de la pastille « v » de l'écran, jamais la couleur
# « conforme » ; copie NOMMÉE de --vrf et --vrf-encre de site/web/css/site.css, liée par tests/test_api_web_profil.py)
NIVEAU = {"p": ("#86EFAC", "#166534"), "f": ("#15803D", "#0F5A2C"), "r": ("#DC2626", "#991B1B"), "v": ("#B86E00", "#8A5A00")}
POLICE = "system-ui,-apple-system,'Segoe UI',Arial,sans-serif"


def _f(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _brut(x: float) -> str:
    """Une cote telle que le catalogue la donne, ou telle que SAISIE (les plats d'un PRS) : 190, 6,5, 18, 12,125 (sans
    zéro inutile ; ``commun.nb``, au millième au plus, demi vers l'extérieur). Lot DH, étape 4, P11 (constat C1) : deux
    décimales arrondies AU PAIR écrivaient « t₁ = 12,12 » pour 12,125 saisi et « h = 301,43 » sous le nom « PRS
    301,425×… »."""
    return C.nb(x, 3)


def _sym(s: str, fs: float, indice: Optional[float] = None) -> str:
    """Un symbole « W_el,y = 389 » écrit avec son indice (tspan décalé), le texte échappé ; ``indice`` : la taille de
    l'indice (0,72 du corps à défaut — la note donne la sienne, ``Ecriture.taille``)."""
    out, i = "", 0
    s = str(s)
    while i < len(s):
        j = s.find("_", i)
        if j < 0:
            out += escape(s[i:])
            break
        out += escape(s[i:j])
        k = j + 1
        while k < len(s) and (s[k].isalnum() or s[k] == ","):
            k += 1
        dy = 0.32 * fs
        out += f'<tspan font-size="{_f(0.72 * fs if indice is None else indice)}" dy="{_f(dy)}">{escape(s[j + 1:k])}</tspan><tspan dy="{_f(-dy)}">​</tspan>'
        i = k
    return out.replace("λ\u0304", '<tspan text-decoration="overline">λ</tspan>')


def _txt(x, y, t, fs, ancre="middle", couleur=ENCRE, gras=False, extra="", brut=False, indice=None) -> str:
    poids = ' font-weight="650"' if gras else ""
    corps = t if brut else _sym(t, fs, indice)
    return (f'<text x="{_f(x)}" y="{_f(y)}" text-anchor="{ancre}" font-size="{_f(fs)}" fill="{couleur}" '
            f'font-family="{POLICE}"{poids}{extra}>{corps}</text>')


def largeur_gras(texte: str, fs: float) -> float:
    """La largeur d'un texte gras, estimée (un dessin n'a pas la métrique de la police) : 0,58 du corps par caractère — celle du
    dessin de la barre et du dessin des contraintes."""
    return 0.58 * fs * len(texte)


# (lot DH, K1.1) la largeur qu'un texte de l'ÉCRAN prend au plus, pour la règle de place libre (``rdm/placement.py``) : la
# police de l'écran (system-ui) n'a pas de métrique ici — une estimation PRUDENTE, caractère par caractère, en cadratins
# (droit, gras), mesurée le 18/12/2026 au-dessus d'Inter (la police système du navigateur du harnais) et d'Arial (Liberation
# Sans) sur chaque texte des deux dessins ; DejaVu Sans, plus large, y tient à 2 % près. Un indice (« σ_adm,d ») est compté
# à la taille du texte. Elle remplace la marge que le dessin des contraintes ajoutait à son estimation (``MARGE_NOM`` : « la
# police réelle plus large que l'estimée », trouvé par le harnais) ; la note passe la métrique de SA police (Carlito,
# ``note_profil_vues``).
LARGEUR_ECRAN = {"nul": (0.0, 0.0), "etroit": (0.38, 0.41), "minuscule": (0.65, 0.69), "chiffre": (0.65, 0.68),
                 "signe": (0.67, 0.68), "capitale": (0.78, 0.80), "large": (1.0, 1.04)}
_NULS = frozenset("_\u200b\u200c\u200d\u2060")
_ETROITS = frozenset("fijlrtı .,:;'’·|()[]!\u00a0\u202f")
_LARGES = frozenset("mwMWœŒ%ψφ")


def _sorte(ch: str) -> str:
    """La sorte d'un caractère pour ``LARGEUR_ECRAN``."""
    if ch in _NULS:
        return "nul"
    if ch in _ETROITS:
        return "etroit"
    if ch in _LARGES:
        return "large"
    if ch.isdigit():
        return "chiffre"
    if ch.islower():
        return "minuscule"
    return "capitale" if ch.isupper() else "signe"


def largeur_ecran(texte: str, fs: float, gras: bool = False) -> float:
    """La largeur prudente d'un texte de l'écran (``LARGEUR_ECRAN``), gras ou non, à la taille ``fs``."""
    g = 1 if gras else 0
    return fs * sum(LARGEUR_ECRAN[_sorte(ch)][g] for ch in str(texte))


def _ligne(x1, y1, x2, y2, couleur, lw, extra="") -> str:
    return f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{couleur}" stroke-width="{_f(lw)}"{extra}/>'


# ------------------------------------------------------------------ la section
def _hachures(anneaux: Sequence[Sequence[Tuple[float, float]]], pas: float) -> List[Tuple[float, float, float, float]]:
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


def _cote(x1, y1, x2, y2, texte, u, cote_texte=-1.0) -> str:
    """Une cote : la ligne, deux traits obliques, le texte au milieu (au-dessus, ou à gauche si verticale)."""
    t = 1.3 * u
    lw = 0.22 * u
    out = _ligne(x1, y1, x2, y2, COTE, lw)
    for x, y in ((x1, y1), (x2, y2)):
        out += _ligne(x - t, y + t, x + t, y - t, ENCRE, 0.3 * u)
    fs = 4.4 * u
    if not texte:                                  # (le croquis d'un PRS place lui-même le texte de ses cotes)
        return out
    if abs(y1 - y2) < 1e-9:
        out += _txt((x1 + x2) / 2, y1 + (cote_texte * 1.6 * u if cote_texte < 0 else 5.4 * u), texte, fs)
    else:
        xt, yt = x1 - 1.6 * u, (y1 + y2) / 2
        out += _txt(xt, yt, texte, fs, extra=f' transform="rotate(-90 {_f(xt)} {_f(yt)})"')
    return out


def _attache(x1, y1, x2, y2, u) -> str:
    return _ligne(x1, y1, x2, y2, COTE, 0.16 * u, f' stroke-dasharray="{_f(1.1 * u)} {_f(0.8 * u)}"')


def _repere(xp, yp, xt, yt, texte, u) -> str:
    """Un repère : un point sur la pièce, un trait de rappel, le texte (t_w = 6,5)."""
    fs = 4.2 * u
    return (f'<circle cx="{_f(xp)}" cy="{_f(yp)}" r="{_f(0.55 * u)}" fill="{ENCRE}"/>'
            + f'<polyline points="{_f(xp)},{_f(yp)} {_f(xt - 0.8 * u)},{_f(yt)} {_f(xt)},{_f(yt)}" fill="none" stroke="{COTE}" stroke-width="{_f(0.18 * u)}"/>'
            + _txt(xt + 0.8 * u, yt + 0.36 * fs, texte, fs, ancre="start"))


def _tableau(x0, y0, titre, lignes, u, petit: float = 3.3) -> Tuple[str, float]:
    """Un petit tableau de la fiche : le titre en capitales, puis « symbole · valeur unité » ; rend (svg, hauteur). ``petit`` :
    la taille de son titre, en ``u`` (ses unités s'écrivent à 3,6 u au moins)."""
    fs = 4.1 * u
    pas = 6.4 * u
    largeur = 50 * u
    out = _txt(x0, y0, titre.upper(), petit * u, ancre="start", couleur=MUET, gras=True, extra=' letter-spacing="0.6"')
    out += _ligne(x0, y0 + 2.0 * u, x0 + largeur, y0 + 2.0 * u, GRILLE, 0.25 * u)
    y = y0 + 2.0 * u + pas
    for sym, val, unite in lignes:
        out += _txt(x0, y - 1.6 * u, sym, fs, ancre="start", couleur=MUET)
        out += _txt(x0 + 37 * u, y - 1.6 * u, val, fs, ancre="end", gras=True, brut=True)
        out += _txt(x0 + 38.6 * u, y - 1.6 * u, unite, max(3.6, petit) * u, ancre="start", couleur=MUET, brut=True)
        out += _ligne(x0, y + 0.4 * u, x0 + largeur, y + 0.4 * u, GRILLE, 0.16 * u)
        y += pas
    return out, y - y0


def section(ident: str, nom: str, sous_titre: str, famille: str, dims: Dict[str, float], dimensions: List[Tuple[str, str, str]],
            proprietes: List[Tuple[str, str, str]], efforts: str, fiche: bool = True, a_droite: bool = False,
            k: float = 1.0, petit: float = 3.3) -> str:
    """La section du profilé à l'échelle (mm), sa fiche dessous (la feuille est plus haute que large). ``dimensions`` et ``proprietes`` :
    [(symbole, valeur écrite, unité)] ; ``efforts`` : la ligne des efforts (texte), sous le dessin. ``fiche`` faux : le
    dessin seul (la note PDF écrit les dimensions et les propriétés à côté, avec ses propres tableaux) ; ``a_droite`` (étape 5,
    E2b) : la fiche à DROITE de la section — la composition large de l'écran : dessous, elle doublait la hauteur du dessin et
    ses textes tombaient à 6 px sur la tablette ; ``k`` : la taille de ses textes et de ses cotes ; ``petit`` : celle des
    titres de la fiche (en 1/100 de la section)."""
    anneaux = [[(float(p[0]), -float(p[1])) for p in r] for r in FA.contours(famille, dims)]
    xs = [x for r in anneaux for x, _ in r]
    ys = [y for r in anneaux for _, y in r]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    b, h = x1 - x0, y1 - y0
    u = max(b, h) / 100.0 * k
    g = []
    # la matière : remplie, hachurée, cernée
    d = " ".join("M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in r) + " Z" for r in anneaux)
    g.append(f'<path d="{d}" fill="{ACIER}" fill-rule="evenodd" stroke="none"/>')
    g.append("".join(_ligne(a, b_, c, d_, HACH, 0.17 * u) for a, b_, c, d_ in _hachures(anneaux, 2.3 * u)))
    g.append(f'<path d="{d}" fill="none" stroke="{ENCRE}" stroke-width="{_f(0.55 * u)}" stroke-linejoin="round"/>')
    # les axes par le centre de gravité (symétrie des I et H : l'origine du contour)
    tiret = f' stroke-dasharray="{_f(5 * u)} {_f(1.4 * u)} {_f(0.7 * u)} {_f(1.4 * u)}"'
    g.append(_ligne(x0 - 5 * u, 0, x1 + 5 * u, 0, AXE, 0.22 * u, tiret))
    g.append(_ligne(0, y0 - 5 * u, 0, y1 + 5 * u, AXE, 0.22 * u, tiret))
    g.append(_txt(x1 + 6.2 * u, 1.5 * u, "y", 4.4 * u, ancre="start", couleur=AXE, extra=' font-style="italic"'))
    g.append(_txt(1.6 * u, y0 - 5.6 * u, "z", 4.4 * u, ancre="start", couleur=AXE, extra=' font-style="italic"'))
    # les cotes : la hauteur à gauche (le diamètre d'un tube rond), la largeur dessous (un tube rond n'en a pas d'autre)
    xh = x0 - 11 * u
    g.append(_attache(x0 - 1.2 * u, y0, xh - 1.5 * u, y0, u) + _attache(x0 - 1.2 * u, y1, xh - 1.5 * u, y1, u))
    g.append(_cote(xh, y0, xh, y1, f"h = {_brut(dims['h'])}" if "h" in dims else f"d = {_brut(dims['d'])}", u))
    yb = y1 + 10 * u
    if "b" in dims:
        g.append(_attache(x0, y1 + 1.2 * u, x0, yb + 1.5 * u, u) + _attache(x1, y1 + 1.2 * u, x1, yb + 1.5 * u, u))
        g.append(_cote(x0, yb, x1, yb, f"b = {_brut(dims['b'])}", u, cote_texte=+1.0))
    # les repères des épaisseurs et du congé, alignés à droite de la section
    xr = x1 + 10 * u
    tw, tf, t = dims.get("tw"), dims.get("tf"), dims.get("t")
    reperes = []
    if tf:
        reperes.append((x1 - min(0.18 * b, 9 * u), y0 + tf / 2, f"t_f = {_brut(tf)}"))
    r = dims.get("r", dims.get("r1"))
    if r and tw and tf:
        a = r * (1 - math.sqrt(0.5))
        reperes.append((tw / 2 + a, y0 + tf + a, f"r = {_brut(r)}" if "r" in dims else f"r_1 = {_brut(r)}"))
    if tw:
        reperes.append((tw / 2, y0 + 0.36 * h, f"t_w = {_brut(tw)}"))
    if t and "d" in dims:                          # un tube rond : le repère sur la paroi, en haut à droite
        rm = (dims["d"] - t) / 2.0
        reperes.append((rm * math.cos(math.radians(40)), -rm * math.sin(math.radians(40)), f"t = {_brut(t)}"))
    elif t:                                        # un tube carré ou rectangulaire : sur la paroi de droite
        reperes.append((x1 - t / 2, y0 + 0.36 * h, f"t = {_brut(t)}"))
    yt = y0 - 1.0 * u
    for xp, yp, t in reperes:
        yt = max(yt + 7.2 * u, yp)
        g.append(_repere(xp, yp, xr, yt, t, u))
    # le nom au-dessus (au-dessus de l'axe z), les efforts dessous
    xc = (x0 + x1) / 2
    g.append(_txt(xc, y0 - 19 * u, ecrite(nom), 6.4 * u, gras=True))
    g.append(_txt(xc, y0 - 12.6 * u, sous_titre, 3.9 * u, couleur=MUET))
    if efforts:
        g.append(_txt(xc, yb + 15.5 * u, efforts, 4.4 * u, couleur=EFFORT, gras=True))
    # la fiche, SOUS la section : dimensions puis propriétés, côte à côte (la feuille est plus haute que large)
    yf = yb + (25 * u if efforts else 14 * u)
    xf = xc - 56 * u
    haut = y0 - 27 * u
    if fiche and a_droite:
        # à droite, l'une sous l'autre, centrées sur la hauteur du dessin
        textes = [f"x{t_}" for _xp, _yp, t_ in reperes] or ["x"]
        # (le nom de la famille est plus large qu'un profilé haut et mince : il a sa place des deux côtés — « Poutrelles IPE · EN 10365… »
        #  sortait de la feuille à gauche)
        demi = largeur_ecran(sous_titre, 3.9 * u) / 2 + 1.5 * u
        xf = max(xr + 7.6 * u + max(largeur_ecran(t_, 4.2 * u) for t_ in textes), x1 + 18 * u, xc + demi + 3 * u)
        dessin_bas = yb + (18 * u if efforts else 8 * u)
        h_tab = lambda n: (2.0 + 6.4 * (n + 1)) * u               # noqa: E731
        total = h_tab(len(dimensions)) + 5 * u + h_tab(len(proprietes))
        yt_ = max(haut + 6 * u, (haut + dessin_bas - total) / 2.0 + 4 * u)
        t1, h1 = _tableau(xf, yt_, "Dimensions", dimensions, u, petit)
        t2, h2 = _tableau(xf, yt_ + h1 + 5 * u, "Propriétés", proprietes, u, petit)
        g += [t1, t2]
        gauche, droite, bas = min(xh - 8 * u, xc - demi), xf + 52 * u, max(dessin_bas, yt_ + h1 + 5 * u + h2 - 4 * u)
    elif fiche:
        t1, h1 = _tableau(xf, yf, "Dimensions", dimensions, u, petit)
        t2, h2 = _tableau(xf + 62 * u, yf, "Propriétés", proprietes, u, petit)
        g += [t1, t2]
        gauche = min(xh - 8 * u, xf - 4 * u)
        droite = max(xr + 30 * u, xf + 116 * u)
        bas = yf + max(h1, h2) + 2 * u
    else:
        gauche, droite, bas = xh - 8 * u, xr + 30 * u, yf - 6 * u
    vb = f"{_f(gauche)} {_f(haut)} {_f(droite - gauche)} {_f(bas - haut)}"
    return (f'<svg id="{escape(ident)}" xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="100%" role="img" '
            f'aria-label="Section {escape(ecrite(nom))} à l\'échelle">{"".join(g)}</svg>')


def section_ecran(ident: str, nom: str, sous_titre: str, famille: str, dims: Dict[str, float], dimensions: List[Tuple[str, str, str]],
                  proprietes: List[Tuple[str, str, str]]) -> str:
    """(étape 5, E2b) La vue « Section » de l'écran : ses deux compositions — la fiche à droite de la section (le PC, la
    tablette), ou dessous (le téléphone)."""
    a = (nom, sous_titre, famille, dims, dimensions, proprietes, "")
    return DF.deux(ident, f"Section {ecrite(nom)} à l'échelle",
                   DF.assez_grand(lambda k: section(f"{ident}_l", *a, a_droite=True, k=k, petit=3.8), DF.LARGES, 1.0, 1.6),
                   DF.assez_grand(lambda k: section(f"{ident}_e", *a, k=k, petit=3.8), DF.ETROITES, 1.0, 1.8))


# ------------------------------------------------------------------ le croquis coté d'un PRS (brief v12 § 15.5, § 18.7)
LARGEUR_CAR = 0.56              # la largeur moyenne d'un caractère, en tailles de police (pour placer les textes sans recouvrement)


def _visible(t: str) -> str:
    """Le texte qu'on LIT d'un symbole (« t_w = 15 » → « tw = 15 ») : la place qu'il prend."""
    return t.replace("_", "")


def _marque_g(x: float, y: float, u: float) -> str:
    """Le centre de gravité : un cercle blanc barré d'une croix (un symbole, pas une couleur)."""
    r = 1.7 * u
    return (f'<g data-repere="G" data-cx="{_f(x)}" data-cy="{_f(y)}"><circle cx="{_f(x)}" cy="{_f(y)}" r="{_f(r)}" fill="#fff" '
            f'stroke="{ENCRE}" stroke-width="{_f(0.32 * u)}"/>'
            + _ligne(x - r, y, x + r, y, ENCRE, 0.26 * u) + _ligne(x, y - r, x, y + r, ENCRE, 0.26 * u) + "</g>")


def _marque_c(x: float, y: float, u: float) -> str:
    """Le centre de cisaillement : un losange plein (un autre symbole que celui de G), posé PAR-DESSUS : sur un PRS
    bisymétrique, C est en G — le losange se lit dans le cercle."""
    d = 1.25 * u
    return (f'<path data-repere="C" data-cx="{_f(x)}" data-cy="{_f(y)}" d="M{_f(x)},{_f(y - d)} L{_f(x + d)},{_f(y)} L{_f(x)},{_f(y + d)} '
            f'L{_f(x - d)},{_f(y)} Z" fill="{ACCENT}" stroke="{ENCRE}" stroke-width="{_f(0.2 * u)}"/>')


def section_prs(s: Dict, largeur=None, ident: str = "pf_section", tableau=None, a_droite: bool = False, k: float = 1.0,
                petit: float = 3.3, mesure: Optional[Callable[[str, float, bool], float]] = None) -> str:
    """Le CROQUIS COTÉ d'un PRS, à l'échelle (mm) : ses trois plats hachurés, les quatre cordons (côté s = a·√2), les axes
    y-y et z-z PAR LE CENTRE DE GRAVITÉ (un PRS monosymétrique ne l'a pas à mi-hauteur), le centre de gravité G et le
    centre de cisaillement C — chacun une lettre ET un symbole ; les cotes h, b₁, b₂ et les repères t₁, h_w × t_w, a,
    t₂ ; « mm » et la méthode sous le croquis. ``s`` : la section du moteur (acier/barre/prs.section_prs) ; ``largeur`` :
    la largeur du dessin (None : celle de la vue) ; ``tableau`` : [(symbole, valeur, unité, origine)] écrit dessous (la
    vue « Section » de l'écran : api_web/profil_prs.proprietes) — sans lui, le croquis seul (la note écrit son tableau) ;
    ``a_droite``, ``k``, ``petit`` : comme ``section`` (les compositions de l'écran, étape 5, E2b) ; ``mesure(texte, taille,
    gras)`` : la largeur du NOM pour le cadre du dessin — l'écran passe la prudente (``largeur_ecran``), la note garde
    l'estimation au nombre de lettres avec laquelle sa figure est composée.
    (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : au nombre de ses lettres, le nom « PRS 1232×420×8×12×160×40 »
    comptait 100 u ; la police de secours en écrit 115 : il sortait du dessin de 11 px, au PC et au téléphone.)
    Repère du dessin : x vers la droite depuis le plan de l'âme, y = −z (z depuis la face inférieure, vers le haut)."""
    p = s["prs"]
    b1, t1, hw, tw, b2, t2 = (float(p[k]) for k in ("b1", "t1", "hw", "tw", "b2", "t2"))
    h, zg, zc, sv = s["h"], s["z_g"], s["z_g"] + s["z_s"], float(s.get("s") or 0.0)
    bm = max(b1, b2)
    u = max(bm, h) / 100.0 * k
    boites: List[Tuple[float, float, float, float]] = []      # (x1, y1, x2, y2) des textes et des marques : le cadre du dessin
    g: List[str] = []

    def texte(x, y, t, fs, ancre="middle", couleur=ENCRE, gras=False, extra="", rot=False, brut=False, large=None):
        w = large if large is not None else len(_visible(t)) * LARGEUR_CAR * fs * (1.12 if gras else 1.0)
        x1 = x - w / 2 if ancre == "middle" else (x - w if ancre == "end" else x)
        boites.append((x - 0.8 * fs, y - w / 2, x + 0.2 * fs, y + w / 2) if rot else (x1, y - 0.8 * fs, x1 + w, y + 0.2 * fs))
        g.append(_txt(x, y, t, fs, ancre=ancre, couleur=couleur, gras=gras, extra=extra, brut=brut))

    # la matière : le contour du I, rempli, hachuré, cerné ; les joints des trois plats ; les cordons
    yh, yb = -(t2 + hw), -t2                                  # le dessous de la semelle haute, le dessus de la semelle basse
    contour = [(-b1 / 2, -h), (b1 / 2, -h), (b1 / 2, yh), (tw / 2, yh), (tw / 2, yb), (b2 / 2, yb), (b2 / 2, 0.0), (-b2 / 2, 0.0),
               (-b2 / 2, yb), (-tw / 2, yb), (-tw / 2, yh), (-b1 / 2, yh)]
    d = "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in contour) + " Z"
    g.append(f'<path d="{d}" fill="{ACIER}" stroke="none"/>')
    g.append("".join(_ligne(a, b_, c, d_, HACH, 0.17 * u) for a, b_, c, d_ in _hachures([contour], 2.3 * u)))
    g.append(f'<path d="{d}" fill="none" stroke="{ENCRE}" stroke-width="{_f(0.55 * u)}" stroke-linejoin="round"/>')
    g.append(_ligne(-tw / 2, yh, tw / 2, yh, ENCRE, 0.3 * u) + _ligne(-tw / 2, yb, tw / 2, yb, ENCRE, 0.3 * u))
    if sv > 0:
        for yj, sens in ((yh, 1.0), (yb, -1.0)):
            for cote in (1.0, -1.0):
                x0 = cote * tw / 2
                g.append(f'<path d="M{_f(x0)},{_f(yj)} L{_f(x0 + cote * sv)},{_f(yj)} L{_f(x0)},{_f(yj + sens * sv)} Z" fill="{ENCRE}"/>')
    # les axes PAR LE CENTRE DE GRAVITÉ ; G et C sur l'axe de symétrie (le plan de l'âme)
    tiret = f' stroke-dasharray="{_f(5 * u)} {_f(1.4 * u)} {_f(0.7 * u)} {_f(1.4 * u)}"'
    g.append(_ligne(-bm / 2 - 5 * u, -zg, bm / 2 + 5 * u, -zg, AXE, 0.22 * u, tiret + ' data-axe="y"'))
    g.append(_ligne(0, -h - 5 * u, 0, 5 * u, AXE, 0.22 * u, tiret + ' data-axe="z"'))
    texte(bm / 2 + 6.2 * u, -zg + 1.5 * u, "y", 4.4 * u, ancre="start", couleur=AXE, extra=' font-style="italic"')
    texte(1.6 * u, -h - 5.6 * u, "z", 4.4 * u, ancre="start", couleur=AXE, extra=' font-style="italic"')
    g.append(_marque_g(0.0, -zg, u))
    g.append(_marque_c(0.0, -zc, u))
    texte(-2.6 * u, -zg - 2.0 * u, "G", 4.4 * u, ancre="end", gras=True)
    texte(2.6 * u, -zc - 2.0 * u, "C", 4.4 * u, ancre="start", gras=True, couleur=ACCENT)
    # les cotes : h à gauche ; b₁ au-dessus, b₂ dessous
    xh = -bm / 2 - 11 * u
    g.append(_attache(-b1 / 2 - 1.2 * u, -h, xh - 1.5 * u, -h, u) + _attache(-b2 / 2 - 1.2 * u, 0.0, xh - 1.5 * u, 0.0, u))
    g.append(_cote(xh, -h, xh, 0.0, "", u))
    texte(xh - 1.6 * u, -h / 2, f"h = {_brut(h)}", 4.4 * u, extra=f' transform="rotate(-90 {_f(xh - 1.6 * u)} {_f(-h / 2)})"', rot=True)
    yc1, yc2 = -h - 12 * u, 10 * u
    g.append(_attache(-b1 / 2, -h - 1.2 * u, -b1 / 2, yc1 - 1.5 * u, u) + _attache(b1 / 2, -h - 1.2 * u, b1 / 2, yc1 - 1.5 * u, u))
    g.append(_cote(-b1 / 2, yc1, b1 / 2, yc1, "", u))
    texte(0.0, yc1 - 1.6 * u, f"b_1 = {_brut(b1)}", 4.4 * u)
    g.append(_attache(-b2 / 2, 1.2 * u, -b2 / 2, yc2 + 1.5 * u, u) + _attache(b2 / 2, 1.2 * u, b2 / 2, yc2 + 1.5 * u, u))
    g.append(_cote(-b2 / 2, yc2, b2 / 2, yc2, "", u))
    texte(0.0, yc2 + 5.4 * u, f"b_2 = {_brut(b2)}", 4.4 * u)
    # les repères, alignés à droite, de haut en bas : t₁, la gorge, l'âme, t₂
    gorge = f"a = {_brut(p['a'])}" if p.get("a") is not None else "a non saisie (s = 0)"
    # (le repère de l'âme, loin de l'axe y : son texte et la lettre « y » ne se touchent pas)
    places = [yb - f * hw for f in (0.38, 0.22, 0.6)]
    y_ame = next((y_ for y_ in places if abs(y_ + zg) >= 9 * u), max(places, key=lambda y_: abs(y_ + zg)))
    reperes = [(b1 / 2 - min(0.18 * b1, 9 * u), -h + t1 / 2, f"t_1 = {_brut(t1)}"),
               (tw / 2 + sv / 3, yh + sv / 3, gorge),
               (tw / 2, y_ame, f"h_w × t_w = {_brut(hw)} × {_brut(tw)}"),
               (b2 / 2 - min(0.18 * b2, 9 * u), -t2 / 2, f"t_2 = {_brut(t2)}")]
    xr, yt = bm / 2 + 11 * u, -h - 8.0 * u
    for xp, yp, t in reperes:
        yt = max(yt + 7.2 * u, yp)
        fs = 4.2 * u
        g.append(f'<circle cx="{_f(xp)}" cy="{_f(yp)}" r="{_f(0.55 * u)}" fill="{ENCRE}"/>'
                 f'<polyline points="{_f(xp)},{_f(yp)} {_f(xr - 0.8 * u)},{_f(yt)} {_f(xr)},{_f(yt)}" fill="none" stroke="{COTE}" stroke-width="{_f(0.18 * u)}"/>')
        texte(xr + 0.8 * u, yt + 0.36 * fs, t, fs, ancre="start")
    # le nom au-dessus ; sous le croquis, la légende des symboles, puis « mm » et la méthode
    # (à l'écran, un nom plus large que le croquis reste dans le cadre des cotes : il glisse vers la droite, où la place est libre, au
    #  lieu d'élargir le dessin vers la gauche — ses textes y perdaient 3 % de leur taille)
    nom, x_nom, w_nom = ecrite(s["nom"]), 0.0, None
    if mesure:
        w_nom = mesure(nom, 6.4 * u, True)
        x_nom = max(0.0, min(b[0] for b in boites) + w_nom / 2)
    texte(x_nom, yc1 - 14 * u, nom, 6.4 * u, gras=True, large=w_nom)
    texte(x_nom, yc1 - 8 * u, "PRS monosymétrique" if s["monosymetrique"] else "PRS bisymétrique", 3.9 * u, couleur=MUET)
    yl = max(yc2 + 12 * u, yt + 6 * u)
    x0 = -bm / 2 - 8 * u
    g.append(_marque_g(x0 + 1.7 * u, yl - 1.3 * u, u))
    texte(x0 + 4.6 * u, yl, "G : centre de gravité", 3.8 * u, ancre="start", couleur=MUET)
    x1 = x0 + 4.6 * u + len("G : centre de gravité") * LARGEUR_CAR * 3.8 * u + 4 * u
    if tableau:                                                   # (à l'écran : l'un sous l'autre, le dessin gagne en largeur)
        x1, yl = x0, yl + 5.6 * u
    g.append(_marque_c(x1 + 1.7 * u, yl - 1.3 * u, u))
    texte(x1 + 4.6 * u, yl, "C : centre de cisaillement", 3.8 * u, ancre="start", couleur=MUET)
    cotes_ = "Cotes en mm · trois plats, cordons non comptés (côté sûr)"
    y = yl + 6.2 * u
    for n, ligne in enumerate(C.replier(cotes_, 92.0 * u, 3.8 * u) if tableau else [cotes_]):
        y += 4.8 * u if n else 0.0
        texte(x0, y, ligne, 3.8 * u, ancre="start", couleur=MUET)
    if tableau:
        if a_droite:                                              # (la composition large de l'écran : à droite, à mi-hauteur)
            haut_, bas_ = min(b[1] for b in boites), max(b[3] for b in boites)
            x0 = max(b[2] for b in boites) + 5 * u
            y = max(haut_ + 3 * u, (haut_ + bas_ - (len(tableau) + 1) * 6.4 * u) / 2.0)
        else:
            x0, y = min([x0] + [b[0] for b in boites]), y + 9 * u
        texte(x0, y, "PROPRIÉTÉS", petit * u, ancre="start", couleur=MUET, gras=True, extra=' letter-spacing="0.6"', brut=True)
        fs, pas = 4.1 * u, 6.4 * u
        y += 2.0 * u
        # (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ : la colonne des origines commençait à 12,5 u de celle
        #  des unités, quelle que soit l'unité : « N/mm² » touchait « t₁ = 12 mm, tableau 3.3 ANB », à 1,5 px — à la tablette,
        #  avec Inter. Elle commence après la plus large des unités, à sa largeur PRUDENTE. La largeur du tableau reste à 0,86 de
        #  celle de sa plus longue origine : à sa largeur prudente entière, les textes du téléphone passaient sous 9 px — avec la
        #  police de secours, « annexe E ANB, semelle haute comprimée » finit au bord du dessin, sans en sortir : le juge le garde.)
        x_or = 45 * u + max(12.5 * u, max((largeur_ecran(un, 3.6 * u) for _s, _v, un, _o in tableau if un), default=0.0) + 1.2 * u)
        largeur_t = x_or + 0.5 * u + max(largeur_ecran(o, 3.6 * u) * 0.86 for *_r, o in tableau)
        g.append(_ligne(x0, y, x0 + largeur_t, y, GRILLE, 0.25 * u))
        y += pas
        for sym, val, unite, origine in tableau:
            texte(x0, y - 1.6 * u, sym, fs, ancre="start", couleur=MUET)
            texte(x0 + 43.5 * u, y - 1.6 * u, val, fs, ancre="end", gras=True, brut=True)
            if unite:
                texte(x0 + 45 * u, y - 1.6 * u, unite, 3.6 * u, ancre="start", couleur=MUET, brut=True)
            texte(x0 + x_or, y - 1.6 * u, origine, 3.6 * u, ancre="start", couleur=MUET)
            g.append(_ligne(x0, y + 0.4 * u, x0 + largeur_t, y + 0.4 * u, GRILLE, 0.16 * u))
            y += pas
        boites.append((x0, y, x0 + largeur_t, y))
    gauche = min([xh - 8 * u] + [b[0] for b in boites]) - 2 * u
    droite = max([bm / 2 + 8 * u] + [b[2] for b in boites]) + 2 * u
    haut = min(b[1] for b in boites) - 2 * u
    bas = max(b[3] for b in boites) + 2 * u
    vb = f"{_f(gauche)} {_f(haut)} {_f(droite - gauche)} {_f(bas - haut)}"
    larg = "100%" if largeur is None else _f(float(largeur))
    return (f'<svg id="{escape(ident)}" xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{larg}" role="img" '
            f'aria-label="Section {escape(ecrite(s["nom"]))} à l\'échelle, G et C repérés">{"".join(g)}</svg>')


def section_prs_ecran(s: Dict, ident: str, tableau) -> str:
    """(étape 5, E2b) Le croquis coté d'un PRS à l'écran : ses deux compositions (son tableau à droite, ou dessous)."""
    return DF.deux(ident, f"Section {ecrite(s['nom'])} à l'échelle, G et C repérés",
                   DF.assez_grand(lambda k: section_prs(s, None, f"{ident}_l", tableau, True, k, 3.8, largeur_ecran), DF.LARGES, 1.0, 1.6),
                   DF.assez_grand(lambda k: section_prs(s, None, f"{ident}_e", tableau, False, k, 3.8, largeur_ecran), DF.ETROITES, 1.0, 1.8))


# ------------------------------------------------------------------ les CONTRAINTES dans la section (mise à jour 1, étape 2)
# Un à trois VOLETS côte à côte. Un volet = LA COUPE du profilé, à l'échelle, peinte par bandes (la teinte monte avec la
# contrainte rapportée à sa limite), et LE DIAGRAMME de la contrainte le long de la hauteur : sa plus grande valeur en gras,
# sa limite en trait interrompu. Rien n'est recalculé ici : chaque volet lit les grandeurs de SA vérification
# (``v["section"]`` du moteur). L'unité est le point de la note ; à l'écran, le composer à 450 de large (hs = 110).
COMPRESSION, TRACTION, EQUIVALENTE = EFFORT, ACCENT, "#33415C"     # les couleurs des diagrammes du module (CISAILLEMENT : en tête)
N_BANDES = 40                    # les bandes d'une coupe peinte : le peintre du kit des notes ne peint pas de dégradé
K_LIMITE = 60.0                  # entre la base d'un diagramme et le trait de sa limite, au plus
ECART_VOLETS = 12.0              # entre deux volets
PART_COUPE = 0.37                # la largeur que la coupe peut prendre dans son volet, au plus
H_TETE, Y_CARTE = 15.0, 13.0     # la tête d'un volet (titre, lieu, filet) ; la ligne des valeurs au-dessus de la fibre haute
LIGNE_LIMITE = 9.5               # une LIGNE DE PLUS : un texte qui n'a pas de place libre sur sa ligne passe à la suivante, plus
                                 # loin du dessin (7 : les boîtes des lettres se touchaient encore à l'écran — le harnais)
LIGNES_MAX = 3                   # au plus trois lignes de plus (au-delà, la règle de place libre refuse : une faute du dessin)
FORMES_CONTRAINTES = ("I", "tube_carre", "tube_rect")    # les formes qui ont un dessin (un tube rond : aucun)
# les tailles de l'ÉCRAN des textes d'un volet (la note les porte à sa hiérarchie avant le placement : ``Ecriture.taille``)
T_TITRE, T_LIEU, T_VALEUR, T_LIMITE, T_AUTRE, T_MOT = 7.4, 5.8, 8.0, 6.2, 7.0, 5.4
INDICE, MONTEE = 0.72, 0.32      # un indice : 0,72 du corps, descendu de 0,32 du corps (``_sym``)


@dataclass(frozen=True)
class Ecriture:
    """COMMENT un dessin écrit ses textes, donné AVANT qu'il les pose (lot DH, K1.1 : plus aucune taille ni aucun texte ne
    change après le placement — la note les « harmonisait » après coup, et « comprimée » touchait « 27,71 ») :
    - ``taille(fs)`` : la taille FINALE d'un texte que l'écran écrit à ``fs`` (l'écran : ``fs`` ; la note : la hiérarchie de
      son kit, ``note_profil_vues.harmonisation``) ;
    - ``nombre(x)`` : l'écriture d'une valeur (l'écran : ``profil_mots.r1``, au dixième ; la note : quatre chiffres
      significatifs, ceux de ses lignes) ;
    - ``largeur(texte, taille, gras)`` : la mesure de l'appelant pour la règle de place libre (l'écran : ``largeur_ecran``,
      prudente ; la note : la métrique de sa police) ;
    - ``pt`` : la taille imprimée d'une unité du dessin (``rdm.placement``) ;
    - ``autre_fibre`` : la valeur de l'autre fibre s'écrit-elle (la note ne l'écrit pas : aucune de ses lignes ne la
      calcule, une valeur nue) ;
    - (étape 5, E2b — les compositions de l'écran ; la note garde les siennes) ``pas`` : l'interligne et les marges du dessin,
      qui grandissent avec ses textes ; ``volet`` : la largeur d'un volet seul, au plus ; ``limite`` : entre la base d'un
      diagramme et le trait de sa limite, au plus."""
    taille: Callable[[float], float] = (lambda fs: fs)
    nombre: Callable[[float], str] = M.r1
    largeur: Callable[[str, float, bool], float] = largeur_ecran
    pt: float = 1.0
    autre_fibre: bool = True
    pas: float = 1.0
    volet: float = 150.0
    limite: float = K_LIMITE


ECRAN = Ecriture()


def _teinte(couleur: str, t: float) -> str:
    """Du blanc (t = 0) à la couleur (t = 1) : une bande de la coupe."""
    c = [int(couleur[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 + (v - 255) * (0.08 + 0.92 * max(0.0, min(1.0, t)))):02X}" for v in c)


class Coupe:
    """La section vue par le dessin : des PLATS (x1, x2, z1, z2) en mm — x depuis l'axe de l'âme, z depuis la face
    inférieure —, à l'échelle, dans une hauteur ``hs`` et une largeur ``large`` au plus, depuis le bord gauche ``x0``.
    I et H laminés (les congés ne sont pas dessinés), PRS à semelles égales ou non, tubes carrés et rectangulaires."""

    def __init__(self, s: Dict, x0: float, y0: float, hs: float, large: float = 38.0):
        p = s.get("prs") if isinstance(s.get("prs"), dict) else None
        h = self.h = float(s["h"])
        if s["forme"] == "I":
            b1, t1, tw, b2, t2 = (float(p[k]) for k in ("b1", "t1", "tw", "b2", "t2")) if p else (float(s[k]) for k in ("b", "tf", "tw", "b", "tf"))
            self.plats = [(-b2 / 2, b2 / 2, 0.0, t2), (-tw / 2, tw / 2, t2, h - t1), (-b1 / 2, b1 / 2, h - t1, h)]
            self.t_bas, self.t_haut = t2, t1
            self.contours = [[(-b1 / 2, h), (b1 / 2, h), (b1 / 2, h - t1), (tw / 2, h - t1), (tw / 2, t2), (b2 / 2, t2), (b2 / 2, 0), (-b2 / 2, 0),
                              (-b2 / 2, t2), (-tw / 2, t2), (-tw / 2, h - t1), (-b1 / 2, h - t1)]]
        elif s["forme"] in ("tube_carre", "tube_rect"):
            b, t = float(s["b"]), float(s["t"])
            self.plats = [(-b / 2, b / 2, 0.0, t), (-b / 2, -b / 2 + t, t, h - t), (b / 2 - t, b / 2, t, h - t), (-b / 2, b / 2, h - t, h)]
            self.t_bas = self.t_haut = t
            self.contours = [[(-b / 2, 0), (b / 2, 0), (b / 2, h), (-b / 2, h)], [(-b / 2 + t, t), (b / 2 - t, t), (b / 2 - t, h - t), (-b / 2 + t, h - t)]]
        else:
            raise ValueError(f"pas de coupe peinte pour la forme « {s['forme']} »")
        self.zg, self.Iy, self.A = float(s.get("z_g") or h / 2.0), float(s["Iy"]), float(s["A"])
        b_max = max(x2 for _x1, x2, _z1, _z2 in self.plats) - min(x1 for x1, _x2, _z1, _z2 in self.plats)
        self.e = min(hs / h, large / b_max)                       # pt par mm
        self.hs = h * self.e
        self.y0 = y0 + (hs - self.hs) / 2.0
        self.xc, self.x1 = x0 + b_max * self.e / 2.0, x0 + b_max * self.e
        zs = sorted({round(h * i / N_BANDES, 6) for i in range(N_BANDES + 1)} | {self.t_bas, h - self.t_haut, round(self.zg, 6)})
        self.bandes = list(zip(zs[:-1], zs[1:]))                  # (une bande est dans UN étage de plats, d'UN côté de l'axe)

    def Y(self, z: float) -> float:
        """L'ordonnée du dessin d'une cote z (mm depuis la face inférieure)."""
        return self.y0 + (self.h - z) * self.e

    def ame(self, z: float) -> bool:
        return self.t_bas < z < self.h - self.t_haut

    def peinte(self, couleur_de) -> List[str]:
        """La coupe peinte bande par bande (``couleur_de(z)`` au milieu de la bande), puis son contour."""
        g = []
        for za, zb in self.bandes:
            zm = (za + zb) / 2.0
            for x1, x2, z1, z2 in self.plats:
                if z1 <= zm <= z2:
                    larg = max((x2 - x1) * self.e, 2.0)           # (un plat d'au moins 2 pt : une âme mince se voit)
                    g.append(f'<rect x="{self.xc + (x1 + x2) / 2 * self.e - larg / 2:.2f}" y="{self.Y(zb):.2f}" width="{larg:.2f}" '
                             f'height="{(zb - za) * self.e + 0.15:.2f}" fill="{couleur_de(zm)}"/>')
        for c in self.contours:
            g.append('<path d="M' + " L".join(f"{self.xc + x * self.e:.2f},{self.Y(z):.2f}" for x, z in c)
                     + f' Z" fill="none" stroke="{ENCRE}" stroke-width="0.45" stroke-linejoin="round"/>')
        return g

    def profil(self, xb: float, K: float, valeur, couleur_de) -> List[str]:
        """UN DIAGRAMME le long de la hauteur : depuis la base ``xb``, ``valeur(z)`` portée à droite (positive) ou à gauche
        (négative), ``K`` points par N/mm² ; chaque bande peinte par ``couleur_de(z)`` ; puis son contour et sa base."""
        g, bord, eps = [], [(xb, self.Y(0.0))], 1e-6 * self.h
        for za, zb in self.bandes:
            va, vb = valeur(za + eps), valeur(zb - eps)
            if abs(va) + abs(vb) > 0:
                g.append(f'<polygon points="{xb:.2f},{self.Y(za) + 0.1:.2f} {xb + va * K:.2f},{self.Y(za) + 0.1:.2f} {xb + vb * K:.2f},{self.Y(zb):.2f} '
                         f'{xb:.2f},{self.Y(zb):.2f}" fill="{couleur_de((za + zb) / 2)}"/>')
            bord += [(xb + va * K, self.Y(za)), (xb + vb * K, self.Y(zb))]
        bord.append((xb, self.Y(self.h)))
        g.append('<path d="M' + " L".join(f"{x:.2f},{y:.2f}" for x, y in bord) + f'" fill="none" stroke="{ENCRE}" stroke-width="0.6" stroke-linejoin="round"/>')
        g.append(_ligne(xb, self.y0 - 2.5, xb, self.y0 + self.hs + 2.5, ENCRE, 0.8))
        return g


class _Textes:
    """Les textes d'UNE RANGÉE de volets, posés par la règle de place libre (``rdm.placement``) à leur taille et dans leur
    écriture FINALES (``Ecriture``) : chaque texte sur la première place libre de sa ligne — contre TOUS les textes déjà
    posés dans la rangée, ceux du volet voisin compris —, sinon sur une LIGNE DE PLUS, plus loin du dessin
    (``LIGNE_LIMITE``), en haut ou en bas ; ``bas_lignes``, ``haut_lignes`` : les lignes de plus prises."""

    def __init__(self, E: Ecriture):
        self.E = E
        self.P = PL.Placeur(E.largeur, E.pt)
        self.bas_lignes, self.haut_lignes = 0, 0

    def taille(self, fs: float) -> float:
        return self.E.taille(fs)

    @staticmethod
    def _bas(texte: str, fs: float, fi: float) -> float:
        """Ce qu'un texte descend sous sa ligne de base, en fraction de son corps : un indice (``_sym``) descend de
        ``MONTEE`` du corps, sa propre descente en plus."""
        return max(PL.DESCENDANTE, MONTEE + PL.DESCENDANTE * fi / fs) if "_" in texte else PL.DESCENDANTE

    def occuper(self, x: float, y: float, texte: str, fs: float, ancre: str, gras: bool = False) -> None:
        """Un texte posé à une place fixe (le titre, le lieu) : il compte pour les suivants."""
        t, fi = self.taille(fs), self.taille(INDICE * fs)
        self.P.occuper(PL.boite(x, y, texte, t, ancre, self.E.largeur, gras, bas=self._bas(texte, t, fi)), t, texte)

    def poser(self, xs: Sequence[Tuple[float, str]], y: float, sens: int, texte: str, fs: float, couleur: str,
              gras: bool = False) -> str:
        """Le texte posé à la première place libre parmi ``xs`` [(x, ancre)] sur la ligne ``y``, puis sur une ligne de
        plus (``sens`` : −1, vers le haut ; +1, vers le bas), et ainsi de suite ; rend son élément SVG."""
        t, fi = self.taille(fs), self.taille(INDICE * fs)
        bas = self._bas(texte, t, fi)
        refus = None
        for n in range(LIGNES_MAX + 1):
            p = self.P.placer(texte, t, [(x, y + sens * n * LIGNE_LIMITE * self.E.pas, a) for x, a in xs], gras=gras, bas=bas)
            if p:
                if sens > 0:
                    self.bas_lignes = max(self.bas_lignes, n)
                else:
                    self.haut_lignes = max(self.haut_lignes, n)
                return _txt(p.x, p.y, texte, t, p.ancre, couleur, gras, indice=fi)
            refus = p
        raise ValueError(f"dessin des contraintes : {refus.raison}")


def _habillage(K_: Coupe, xb: float, kd: float, limite, x_fin: float, valeur: float, en_haut: bool, couleur: str,
               T: _Textes, ecrite: Optional[float] = None) -> List[str]:
    """Ce que les volets ont en commun : les rappels des deux fibres, l'axe du centre de gravité, LA LIMITE (``limite`` =
    (symbole, valeur)) en trait interrompu, et la plus grande valeur, en gras, près de sa fibre ; le nom de la limite est à
    l'autre bout de son trait. Chaque texte sur une place LIBRE (``T`` : la règle de place libre) : la valeur d'abord, puis
    le nom de la limite — sur une ligne de plus, loin de la coupe, quand la sienne est prise (la valeur de l'autre fibre,
    à gauche de la base). ``ecrite`` : la valeur à écrire quand l'appelant la donne (celle du moteur, que le dessin a
    redessinée : ``valeur``)."""
    y0, y1, yn = K_.y0, K_.y0 + K_.hs, K_.Y(K_.zg)
    xl = xb + limite[1] * kd
    g = [_ligne(K_.x1 + 2, y, xb - 1.5, y, GRIS, 0.3, ' stroke-dasharray="1.2 1.4"') for y in (y0, y1)]
    g.append(_ligne(K_.xc - (K_.x1 - K_.xc) - 2.0, yn, min(max(xl, xb + valeur * kd) + 5.0, x_fin), yn, AXE, 0.4, ' stroke-dasharray="5 1.6 1 1.6"'))
    g.append(_ligne(xl, y0 - 2.5, xl, y1 + 2.5, ENCRE, 0.7, ' stroke-dasharray="2.2 1.6"'))
    e_, d_ = 3.6 * T.E.pas, 8.8 * T.E.pas                          # (la ligne d'un texte au-dessus d'une fibre, au-dessous)
    y_val, y_lim = (y0 - e_, y1 + d_) if en_haut else (y1 + d_, y0 - e_)
    g.append(T.poser([(xb + 2.0, "start")], y_val, -1 if en_haut else 1, T.E.nombre(valeur if ecrite is None else ecrite), T_VALEUR,
                     couleur, True))
    nom = f"{limite[0]} = {T.E.nombre(limite[1])}"
    t = T.taille(T_LIMITE)
    demi = T.E.largeur(nom, t, True) / 2.0
    # (le nom de la limite reste à droite de la base — à gauche, à la même hauteur, s'écrit la valeur de l'autre fibre — et
    #  il ne sort pas du volet)
    x_nom = min(max(xl, xb + 1.0 + demi), x_fin - 1.0 - demi)
    g.append(T.poser([(x_nom, "middle")], y_lim, 1 if en_haut else -1, nom, T_LIMITE, ENCRE, True))
    return g


def _corps_titre(vo: Dict, w: float) -> float:
    """La taille (de l'écran) du titre d'un volet de largeur ``w`` : 7,4, moins quand le titre et le lieu n'y tiennent pas."""
    return min(T_TITRE, T_TITRE * (w - largeur_gras(vo.get("lieu") or "", T_LIEU) * 0.8 - 6.0) / largeur_gras(vo["titre"], T_TITRE))


ECART_LIEU = 0.5                 # entre la fin d'un titre et le début de son lieu, au moins : en corps du lieu
REDUCTION_TITRES = 0.7           # les titres d'une rangée ne rapetissent pas au-delà (un titre plus long : une faute du dessin)


def largeur_volet(n: int, largeur: float, au_plus: float = 150.0) -> float:
    """La largeur d'un volet d'une rangée de ``n`` sur ``largeur`` (un seul garde la largeur d'un volet de trois)."""
    return min((largeur - ECART_VOLETS * (n - 1)) / n, au_plus)


def reduction_titres(rangees: Sequence[Sequence[Dict]], largeur: float, E: Ecriture) -> float:
    """Ce dont les titres des volets d'un dessin rapetissent, TOUS ENSEMBLE — un dessin garde des titres de même taille, d'une
    rangée à l'autre — pour que chacun, à sa taille FINALE et à la mesure de ``E``, finisse ``ECART_LIEU`` avant son lieu
    (1 : rien). ``rangees`` : les volets de chaque rangée, sur ``largeur``.
    (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : ``_corps_titre`` compte à la taille de l'ancien écran et à 0,58
    corps par lettre ; l'écran écrit ses textes 1,1 fois plus grands : avec la police de secours, « Contrainte équivalente »
    finissait 4 unités APRÈS le début de « x = 4,48 m », au PC.)"""
    lieu = E.taille(T_LIEU)

    def deborde(k: float) -> bool:
        for volets in rangees:
            w = largeur_volet(len(volets), largeur, E.volet)
            if any(vo.get("lieu") and E.largeur(vo["titre"], E.taille(_corps_titre(vo, w) * k), True) + E.largeur(vo["lieu"], lieu, False)
                   + ECART_LIEU * lieu > w for vo in volets):
                return True
        return False
    k = 1.0
    while k > REDUCTION_TITRES and deborde(k):
        k -= 0.02
    return k


def etendue_tailles(volets: Sequence[Dict], largeur: float) -> Tuple[float, float]:
    """(la plus petite, la plus grande) des tailles de l'ÉCRAN des textes du dessin d'une rangée de ``volets`` sur
    ``largeur`` — ce que la note porte à sa hiérarchie AVANT de placer (``note_profil_vues.ecriture_contraintes``). La plus
    grande : la valeur (``T_VALEUR``) ; la plus petite : l'indice du nom d'une limite (« σ_adm,d »), ou le titre d'un volet
    réduit pour tenir — les autres textes (``T_AUTRE``, ``T_MOT``), qu'un volet n'écrit pas toujours, sont entre les deux.
    ``tests/test_note_profil.py`` § 8 la confronte aux tailles du dessin de l'écran."""
    w = largeur_volet(len(volets), largeur)
    tailles = [T_VALEUR, T_LIMITE]                             # (la valeur et le nom de la limite : chaque volet les écrit)
    for vo in volets:
        c = _corps_titre(vo, w)
        tailles += [c] + ([INDICE * c] if "_" in vo["titre"] else [])
        if vo.get("lieu"):
            tailles += [T_LIEU] + ([INDICE * T_LIEU] if "_" in vo["lieu"] else [])
        if "_" in vo["limite"][0]:
            tailles.append(INDICE * T_LIMITE)
    return min(tailles), max(tailles)


def _volet(s: Dict, vo: Dict, xo: float, w: float, hs: float, decale: float, T: "_Textes", corps: float) -> List[str]:
    """UN VOLET, depuis l'abscisse ``xo``, sur la largeur ``w`` : sa tête (son titre au corps ``corps``, son lieu à droite, un
    filet), la coupe peinte, le diagramme. Ses textes sont posés par ``T``, la règle de place libre de sa rangée (les lignes de
    plus qu'ils prennent y sont comptées). ``vo`` = {"genre", "titre", "lieu", "limite": (symbole, valeur), et les grandeurs du
    genre ; "valeur" : la valeur à écrire quand l'appelant la donne — la note, celle de la vérification} :
        « sigma » : "N" (N, > 0 : compression), "My" (N·mm, > 0 : fibre haute comprimée) ; et "sigma" (N/mm²) quand la
                    formule de la vérification amplifie la contrainte (φ, PE) : le profil est mis à l'échelle de cette valeur ;
                    "N_reel" (N) : l'effort normal de la section quand le dessin ne le porte pas (σ_M, la flexion de l'Eurocode 3)
                    — les mots « comprimée » et « tendue » disent l'état réel ;
        « tau »   : "tau" (N/mm²) ;
        « eq »    : "sigma" (N/mm², la contrainte normale DE LA FORMULE, à la fibre extrême), "tau" (N/mm²), "N" et "My" (la
                    forme de σ(z), à l'échelle de la formule).
    Ses textes à leur taille et dans leur écriture FINALES (``T.E``), chacun sur une place libre."""
    lim, x_fin, E, m = vo["limite"], xo + w, T.E, T.E.pas
    g = [_txt(xo, 8.0 * m, vo["titre"], T.taille(corps), "start", ENCRE, True, indice=T.taille(INDICE * corps))]
    T.occuper(xo, 8.0 * m, vo["titre"], corps, "start", True)
    if vo.get("lieu"):
        g.append(_txt(x_fin, 8.0 * m, vo["lieu"], T.taille(T_LIEU), "end", MUET, indice=T.taille(INDICE * T_LIEU)))
        T.occuper(x_fin, 8.0 * m, vo["lieu"], T_LIEU, "end")
    g.append(_ligne(xo, 11.2 * m, x_fin, 11.2 * m, GRIS, 0.45))
    K_ = Coupe(s, xo + 3.0, (H_TETE + Y_CARTE) * m + decale, hs, PART_COUPE * w)       # (``decale`` : la place des lignes de plus au-dessus)
    y0, y1, place = K_.y0, K_.y0 + K_.hs, x_fin - 4.0 - K_.x1 - 7.0
    if vo["genre"] == "sigma":
        def phys(z: float) -> float:                              # > 0 : compression
            return vo.get("N", 0.0) / K_.A + vo["My"] * (z - K_.zg) / K_.Iy
        k = vo["sigma"] / max(abs(phys(K_.h)), abs(phys(0.0))) if vo.get("sigma") else 1.0              # (une formule qui amplifie)

        def sig(z: float) -> float:
            return k * phys(z)
        haut, bas = sig(K_.h), sig(0.0)
        # la fibre qui gouverne : la plus sollicitée ; à valeurs égales (une section symétrique, à l'arrondi près), la COMPRIMÉE
        ecart = abs(haut) - abs(bas)
        en_haut = ecart > 0 if abs(ecart) > 1e-9 * max(abs(haut), abs(bas), 1.0) else haut >= bas
        gouv, autre = (haut, bas) if en_haut else (bas, haut)
        sens = 1.0 if gouv >= 0 else -1.0                         # la fibre qui gouverne se dessine à droite de la base
        gauche = abs(autre) if autre * gouv < 0 else 0.0
        kd = min(E.limite / lim[1], place / (max(abs(gouv), lim[1]) + gauche))
        xb = K_.x1 + 7.0 + gauche * kd

        def col(z: float) -> str:
            return _teinte(COMPRESSION if sig(z) > 0 else TRACTION, abs(sig(z)) / lim[1])
        g += K_.peinte(col) + K_.profil(xb, kd, lambda z: sens * sig(z), col)
        # l'autre fibre : sa valeur, de son côté de la base — quand le profil est celui des efforts (k = 1). Remis à l'échelle de la
        # formule (φ, PE ; ou une formule qui somme les valeurs absolues), elle ne serait la valeur d'aucune formule : elle n'est
        # pas écrite (relecture : « 43,1 » écrit sur une fibre à 32,8) ; la note ne l'écrit pas (``Ecriture.autre_fibre``)
        if E.autre_fibre and abs(autre) > 1e-9 and abs(k - 1.0) <= 5e-4:
            texte = E.nombre(abs(autre))
            x_a, ancre = (xb - 2.0, "end") if gauche else (xb + 2.0 + abs(autre) * kd, "start")
            if not gauche and x_a + E.largeur(texte, T.taille(T_AUTRE), True) > x_fin - 1.0:   # (du même signe, presque aussi
                x_a, ancre = x_fin - 1.0, "end"                                              #  grande : elle sortirait du volet)
            y_a = (y1 + 8.8 * m if en_haut else y0 - 3.6 * m) if gauche else (y1 - 2.0 if en_haut else y0 + 7.0 * m)
            g.append(T.poser([(x_a, ancre)], y_a, 1 if en_haut else -1, texte, T_AUTRE, COMPRESSION if autre > 0 else TRACTION, True))
        g += _habillage(K_, xb, kd, lim, x_fin, abs(gouv), en_haut, COMPRESSION if gouv > 0 else TRACTION, T, vo.get("valeur"))
        # les deux mots (lisible en noir et blanc) disent l'état RÉEL de la fibre : σ_M (H-DEV) et σ de l'Eurocode 3 dessinent la
        # flexion seule — sous N, une fibre « tendue » par la flexion peut être comprimée ; elle n'a alors pas de mot (relecture).
        # Le mot se pose APRÈS les valeurs, sur une place libre : centré sur la coupe, sinon contre le bord du volet, sinon sur
        # une ligne de plus (lot DH, K1.1 : « comprimée » touchait « 27,71 », tirage 41 de la note)
        n_reel = vo.get("N_reel", vo.get("N", 0.0))

        def reel(z: float) -> float:
            return n_reel / K_.A + vo["My"] * (z - K_.zg) / K_.Iy
        for v, z, y, cote in ((haut, K_.h, y0 - 3.6 * m, -1), (bas, 0.0, y1 + 7.8 * m, 1)):
            if abs(v) > 1e-9 and v * reel(z) > 0:
                mot = "comprimée" if v > 0 else "tendue"          # (une coupe élancée : le mot ne sort pas du volet, à gauche)
                lm = E.largeur(mot, T.taille(T_MOT), False)
                g.append(T.poser([(max(K_.xc, xo + 1.0 + lm / 2.0), "middle"), (xo + 1.0, "start")], y, cote, mot, T_MOT, MUET))
    elif vo["genre"] == "tau":
        t_ = abs(vo["tau"])

        def tau(z: float) -> float:
            return t_ if K_.ame(z) else 0.0
        xb = K_.x1 + 7.0
        kd = min(E.limite / lim[1], place / max(t_, lim[1]))

        def col(z: float) -> str:
            return _teinte(CISAILLEMENT, tau(z) / lim[1]) if K_.ame(z) else "#FFFFFF"
        g += K_.peinte(col) + K_.profil(xb, kd, tau, col) + _habillage(K_, xb, kd, lim, x_fin, t_, True, CISAILLEMENT, T, vo.get("valeur"))
    else:
        # σ(z) = N/A + M_y·(z − z_g)/I_y, à l'échelle de la formule (φ, PE) ; τ sur toute la hauteur : le maximum du dessin est σ_eq
        # de la formule. (La relecture : σ·(z − z_g)/c perdait N/A — sous N seul, σ_eq tombait à √3·τ au centre de gravité.)
        t_ = abs(vo["tau"])

        def phys(z: float) -> float:
            return vo.get("N", 0.0) / K_.A + vo.get("My", 0.0) * (z - K_.zg) / K_.Iy
        p_max = max(abs(phys(K_.h)), abs(phys(0.0)))
        k = vo["sigma"] / p_max if p_max > 1e-12 else 0.0

        def eq(z: float) -> float:
            return math.hypot(k * phys(z), math.sqrt(3.0) * t_)
        haut, bas = eq(K_.h), eq(0.0)
        # la valeur en gras à la fibre la plus sollicitée ; à valeurs égales, à la plus COMPRIMÉE — celle du volet « Flexion »
        ecart = haut - bas
        en_haut = ecart > 0 if abs(ecart) > 1e-9 * max(haut, bas, 1.0) else phys(K_.h) >= phys(0.0)
        xb = K_.x1 + 7.0
        kd = min(E.limite / lim[1], place / max(haut, bas, lim[1]))

        def col(z: float) -> str:
            return _teinte(EQUIVALENTE, eq(z) / lim[1])
        g += K_.peinte(col) + K_.profil(xb, kd, eq, col) + _habillage(K_, xb, kd, lim, x_fin, max(haut, bas), en_haut, EQUIVALENTE, T,
                                                                      vo.get("valeur"))
    return g


def _rangee(s: Dict, volets: Sequence[Dict], largeur: float, hs: float, E: Ecriture = ECRAN, k_titres: Optional[float] = None) -> Tuple[List[str], float]:
    """Les éléments d'UNE rangée de volets côte à côte sur ``largeur`` (un filet entre deux), et sa hauteur. Un seul volet garde la
    largeur d'un volet de trois : il ne s'étire pas. Ses textes : une règle de place libre pour toute la rangée (``_Textes``).
    ``k_titres`` : la réduction des titres du dessin (``reduction_titres``) ; None : celle de cette rangée seule."""
    n, ligne = len(volets), LIGNE_LIMITE * E.pas
    w = largeur_volet(n, largeur, E.volet)
    hs = Coupe(s, 0.0, 0.0, hs, PART_COUPE * w).hs                # (un profilé large : sa coupe est moins haute, le dessin aussi)

    k_titres = reduction_titres([volets], largeur, E) if k_titres is None else k_titres
    corps = [_corps_titre(vo, w) * k_titres for vo in volets]

    def poser(decale: float) -> Tuple[List[str], _Textes]:
        T = _Textes(E)
        g_: List[str] = []
        for i, vo in enumerate(volets):
            g_ += _volet(s, vo, i * (w + ECART_VOLETS), w, hs, decale, T, corps[i])
        return g_, T
    # (des lignes de plus : sous un volet, la rangée grandit ; au-dessus, TOUTE la rangée descend d'autant — ses coupes restent
    #  alignées. Une première passe les compte, la rangée assez bas pour qu'aucune ne bute sur la tête des volets ; la seconde
    #  pose les mêmes textes aux mêmes places relatives, la rangée descendue de ce qu'elles demandent)
    _g, T1 = poser(LIGNES_MAX * ligne)
    decale = T1.haut_lignes * ligne
    g, T = poser(decale)
    H = (H_TETE + Y_CARTE) * E.pas + decale + hs + 12.0 * E.pas + T.bas_lignes * ligne
    for i in range(1, len(volets)):
        xo = i * (w + ECART_VOLETS)
        g.append(_ligne(xo - ECART_VOLETS / 2, 2.0, xo - ECART_VOLETS / 2, H - 2.0, GRIS, 0.35))
    return g, H


def _svg_contraintes(ident: str, largeur: float, H: float, corps: str) -> str:
    return (f'<svg id="{ident}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {largeur:.2f} {H:.2f}" width="100%" role="img" '
            f'aria-label="Les contraintes dans la section : la coupe peinte et le diagramme le long de la hauteur">{corps}</svg>')


def contraintes(ident: str, s: Dict, volets: Sequence[Dict], largeur: float, hs: float = 96.0, ecriture: Ecriture = ECRAN) -> str:
    """LE DESSIN DES CONTRAINTES (mise à jour 1, étape 2) : ``volets`` (un à trois) côte à côte sur ``largeur`` ; ``hs`` : la
    hauteur de la coupe ; ``ecriture`` : la taille finale de ses textes, l'écriture de ses nombres, la mesure de leur largeur
    (``Ecriture`` : l'écran par défaut ; la note donne la sienne). L'unité est le point de la note : dans une colonne de note,
    la largeur de la colonne (hs = 84) ; à l'écran, 450 (hs = 110)."""
    g, H = _rangee(s, volets, largeur, hs, ecriture)
    return _svg_contraintes(ident, largeur, H, "".join(g))


def contraintes_rangees(ident: str, s: Dict, rangees: Sequence[Tuple[str, Sequence[Dict]]], largeur: float, hs: float = 110.0,
                        ecriture: Ecriture = ECRAN) -> str:
    """Les volets de PLUSIEURS méthodes, une rangée par méthode (« Les deux », à l'écran) : ``rangees`` = [(nom de la méthode,
    volets)] ; le nom n'est écrit, au-dessus de sa rangée, que s'il y a plus d'une rangée."""
    if len(rangees) == 1:
        return contraintes(ident, s, rangees[0][1], largeur, hs, ecriture)
    g, y = [], 0.0
    k_titres = reduction_titres([volets for _nom, volets in rangees], largeur, ecriture)
    for nom, volets in rangees:
        g.append(_txt(0.0, y + 9.0 * ecriture.pas, nom, ecriture.taille(8.0), "start", MUET, True))
        y += 13.0 * ecriture.pas
        r, H = _rangee(s, volets, largeur, hs, ecriture, k_titres)
        g.append(f'<g transform="translate(0 {y:.2f})">{"".join(r)}</g>')
        y += H + 6.0
    return _svg_contraintes(ident, largeur, y - 6.0, "".join(g))


def _ecriture_ecran(k: float, petit: float, volet: float = 150.0, limite: float = K_LIMITE) -> Ecriture:
    """L'écriture d'une composition de l'écran : les tailles ``k`` fois celles de l'ancien dessin, ``petit`` au moins ; un
    indice (moins de 5,4 à l'ancienne taille) suit son texte."""
    return Ecriture(taille=lambda fs: k * fs if fs < 5.35 else max(petit, k * fs), pas=k, volet=volet, limite=limite)


def contraintes_ecran(ident: str, s: Dict, rangees: Sequence[Tuple[str, Sequence[Dict]]]) -> str:
    """(étape 5, E2b) La vue « Contraintes » de l'écran : ses deux compositions — les volets d'une méthode côte à côte (le PC,
    la tablette), ou l'un sous l'autre sur toute la largeur (le téléphone : trois volets sur 358 px s'y écrivaient en 4 px)."""
    def large(k: float) -> str:
        return contraintes_rangees(f"{ident}_l", s, rangees, 450.0, 96.0, _ecriture_ecran(1.1 * k, 7.2 * k))

    def etroit(k: float) -> str:
        E = _ecriture_ecran(1.32 * k, 9.4 * k, 345.0, 150.0)
        # une rangée par volet ; le nom de sa méthode au-dessus de la première, quand il y en a plusieurs
        g, y = [], 0.0
        for nom, volets in rangees:
            if len(rangees) > 1:
                g.append(_txt(0.0, y + 9.0 * E.pas, nom, E.taille(8.0), "start", MUET, True))
                y += 14.0 * E.pas
            for vo in volets:
                r_, H = _rangee(s, [vo], 345.0, 104.0, E)
                g.append(f'<g transform="translate(0 {y:.2f})">{"".join(r_)}</g>')
                y += H + 8.0
        return _svg_contraintes(f"{ident}_e", 345.0, y - 6.0, "".join(g))
    return DF.deux(ident, "Les contraintes dans la section : la coupe peinte et le diagramme le long de la hauteur",
                   DF.assez_grand(large, DF.LARGES, 1.0, 1.15), DF.assez_grand(etroit, DF.ETROITES, 1.0, 1.15))


# ------------------------------------------------------------------ les volets d'une méthode, lus sur ses vérifications
TITRES_VOLETS = {"sigma": "Flexion", "tau": "Cisaillement", "eq": "Contrainte équivalente"}
# la vérification qui porte le volet « Flexion » de chaque méthode, dans l'ordre de préférence (le déversement des classeurs, sinon
# — ou sous un effort normal, que σ_M ne porte pas — la contrainte normale ; l'Eurocode 3 : la flexion, quand elle est vérifiée en
# élastique — le moteur ne rend sa section qu'alors)
FLEXION_DE = {"historique": ("H-DEV", "H-SIGMA"), "ec3": ("E-My",)}
LIMITES_FLEXION = {"H-DEV": "σ_adm,d", "H-SIGMA": "σ_adm", "E-My": "f_y/γ_M0"}


def volets(k: str, x: Dict, s: Dict) -> Dict[str, Dict]:
    """Les volets de la méthode ``k`` (son résultat ``x``) : {"sigma" | "tau" | "eq" : volet}, chacun avec l'``id`` de la
    vérification qui le porte. RIEN N'EST RECALCULÉ : chaque volet lit les grandeurs que sa vérification rend de SA section
    (``v["section"]`` du moteur) et sa limite. Aucun volet pour une forme sans coupe peinte (un tube rond), ni pour une section
    en flexion d'axe faible (M_z ≠ 0) ; ni cisaillement ni équivalente pour une section cisaillée selon y (V_y ≠ 0)."""
    if (s or {}).get("forme") not in FORMES_CONTRAINTES:
        return {}
    par_id = {v["id"]: v for v in x.get("verifications") or ()}

    def droite(v: Optional[Dict], cisaille: bool = False) -> Optional[Dict]:
        # (M_z ≠ 0 : pas de dessin ; V_y ≠ 0 n'écarte que le cisaillement et l'équivalente — τ = τ_z + τ_y ne se dessine pas
        #  comme V_z/A_âme — la flexion σ(z) n'en dépend pas : relecture)
        sec = (v or {}).get("section")
        return sec if sec and not sec.get("Mz") and not (cisaille and sec.get("Vy")) else None

    def lieu(v: Dict) -> Optional[str]:
        return f"x = {M.m(v['x'])} m" if v.get("x") is not None else None
    out: Dict[str, Dict] = {}
    for id_ in FLEXION_DE.get(k, ()):
        v = par_id.get(id_)
        sec = droite(v)
        if sec is None or not sec.get("sigma") or (not sec.get("My") and not sec.get("N")):
            continue
        if id_ == "H-DEV" and sec.get("N"):
            # σ_M (H-DEV) ne porte pas N : sous un effort normal, son dessin ne serait pas σ(z) = N/A + M_y·(z − z_g)/I_y — la
            # flexion est alors celle de la contrainte normale, qui le porte (relecture : une fibre comprimée dessinée tendue)
            continue
        lim = v["limite"] if id_ != "E-My" else sec.get("limite")
        if not lim:
            continue
        # σ_M (H-DEV, sans effort normal) et σ de l'Eurocode 3 (M_Ed·z/I_y, § 2.3) : la flexion seule — "N_reel" garde N pour les
        # mots ; H-SIGMA : N/A + M_y·(z − z_g)/I_y, à l'échelle de la formule (φ, PE l'amplifient)
        out["sigma"] = {"genre": "sigma", "titre": TITRES_VOLETS["sigma"], "lieu": lieu(v), "id": id_, "limite": (LIMITES_FLEXION[id_], lim),
                        "N": sec["N"] if id_ == "H-SIGMA" else 0.0, "N_reel": sec["N"] or 0.0, "My": sec["My"], "sigma": sec["sigma"]}
        break
    v = par_id.get("H-EQ") if k == "historique" else None
    sec = droite(v, cisaille=True)
    if sec is not None and sec.get("sigma") is not None and sec.get("tau") is not None and sec.get("repere_tau") and v["limite"]:
        out["tau"] = {"genre": "tau", "titre": TITRES_VOLETS["tau"], "lieu": lieu(v), "id": "H-EQ", "tau": sec["tau"],
                      "limite": ("σ_adm/√3", sec["repere_tau"])}
        out["eq"] = {"genre": "eq", "titre": TITRES_VOLETS["eq"], "lieu": lieu(v), "id": "H-EQ", "sigma": sec["sigma"], "tau": sec["tau"],
                     "N": sec.get("N") or 0.0, "My": sec.get("My") or 0.0, "limite": ("σ_adm", v["limite"])}
    return out


def volets_du_bloc(k: str, v: Dict, vs: Dict[str, Dict]) -> List[Dict]:
    """Les volets qu'un bloc de la NOTE pose sous ses formules : « Flexion » sous la vérification qui la porte ; « Cisaillement »
    et « Équivalente » côte à côte sous la contrainte équivalente. Dans la note, un volet n'écrit pas son abscisse : la première
    ligne du bloc la dit."""
    if v["id"] == "H-EQ" and "eq" in vs:
        return [dict(vs["tau"], lieu=None), dict(vs["eq"], lieu=None, titre="Équivalente")]
    if "sigma" in vs and vs["sigma"]["id"] == v["id"]:
        return [dict(vs["sigma"], lieu=None)]
    return []
