# -*- coding: utf-8 -*-
"""Maquette « garde-corps : proposition » — les DESSINS proposés.

Chaque dessin est calculé depuis le résultat du moteur (``acier.garde_corps.etat.verifier``) : la
géométrie (montants, travées, barreaux, platine, ancrages), les efforts, les moments et les flèches
sont ceux du calcul, jamais recopiés à la main. Ce module ne change rien au moteur ni au site : il
montre ce que les vues du module pourraient devenir (une feuille = l'élévation + UN détail).

Notation des textes : ``{q_h}`` s'écrit q en italique, h en indice ; ``{H}`` s'écrit H en italique.
"""
import html
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from acier.garde_corps import schemas as SC

ENCRE, COTE, ATTACHE, GRIS = "#15181F", "#33415C", "#93A6B5", "#6E7480"
CHARGE, ACCENT, SAISIE, SOUDURE = "#9C3341", "#2B4BCF", "#0B3D91", "#D98A00"
EP_DALLE = 180.0          # l'épaisseur dessinée du support (celle des vues du moteur)

STYLE = """
*{vector-effect:non-scaling-stroke}
text{font-family:Inter,system-ui,Arial,sans-serif;fill:#15181F}
.a1{fill:#C3CED7}.a2{fill:#E6ECF0}.a3{fill:#fff}
.n{stroke:#15181F;stroke-width:1.1}
.m{stroke:#9AA5B4;stroke-width:.9;fill:#F4F6F8}
.s1{stroke:#2B4BCF;stroke-width:1.2;fill:#E4EAFE}
.s2{stroke:#2B4BCF;stroke-width:2.1;fill:#C5D1FC}
.bn{fill:#3F4A5C;stroke:none}.bm{fill:#B7C0CC;stroke:none}.bs1{fill:#7C92E6;stroke:none}.bs2{fill:#2B4BCF;stroke:none}
.cn{fill:#5B6676;stroke:#15181F;stroke-width:.9}.cm{fill:#C3CAD4;stroke:#9AA5B4;stroke-width:.8}
.cs1,.cs2{fill:#2B4BCF;stroke:#1E3AA8;stroke-width:1}
.vide{fill:#fff;stroke:none}
.be{fill:#EEEBE3;stroke:none}.bel{stroke:#15181F;stroke-width:1.1;fill:none}
.an{stroke:#15181F;stroke-width:1.1;fill:none}.an.m{stroke:#9AA5B4}.an.s1{stroke:#2B4BCF;stroke-width:1.3}.an.s2{stroke:#2B4BCF;stroke-width:2.1}
.ec{fill:#15181F;stroke:none}.ec.m{fill:#9AA5B4}.ec.s1,.ec.s2{fill:#2B4BCF}
.co{stroke:#33415C;stroke-width:.8;fill:none}
.ext{stroke:#93A6B5;stroke-width:.5;fill:none}
.axe{stroke:#6E7480;stroke-width:.6;stroke-dasharray:8 2.5 2 2.5;fill:none}
.tc{fill:#33415C}.ted{fill:#0B3D91;font-weight:650}.tg{fill:#6E7480}.tn{fill:#6E7480}.tf{fill:#2B4BCF;font-weight:700}.tnok{fill:#DC2626;font-weight:700}
.tt{fill:#15181F;font-weight:650}.tl{fill:#8B95A7;font-weight:650;letter-spacing:.06em}
.ch{stroke:#9C3341;stroke-width:1.5;fill:none}.chf{fill:#9C3341;stroke:none}.tch{fill:#9C3341;font-weight:650}
.chz{fill:#9C3341;fill-opacity:.1;stroke:#9C3341;stroke-width:1.1}
.rz{stroke:#1B7F4E;stroke-width:1.5;fill:none}.rzf{fill:#1B7F4E;stroke:none}.trz{fill:#1B7F4E;font-weight:650}
.df{stroke:#2B4BCF;stroke-width:1.2;stroke-dasharray:5 3;fill:none}
.barre{stroke:#2B4BCF;stroke-width:4;stroke-linecap:round;fill:none}
.sol{stroke:#15181F;stroke-width:1.2;fill:none}.solh{stroke:#7F8C9A;stroke-width:.7;fill:none}
.ap{fill:#fff;stroke:#15181F;stroke-width:1.1}
.sou{fill:#D98A00;stroke:#A86B00;stroke-width:.6}
.cadre{fill:#FAFBFD;stroke:#E5E8ED;stroke-width:1}
.fond{fill:#fff;fill-opacity:.9;stroke:none}
.sep{stroke:#E5E8ED;stroke-width:1;fill:none}
.man{fill:#FEF3C7;stroke:#F2C94C;stroke-width:.8}.tman{fill:#92400E;font-weight:650}
"""


# ------------------------------------------------------------------ les nombres et les textes

def nb(x: float, n: int = 2, mini: Optional[int] = None) -> str:
    """Un nombre à la française : la virgule, l'espace fine des milliers ; ``mini`` : les zéros de fin ôtés jusque-là."""
    s = f"{x:,.{n}f}".replace(",", "\u202f").replace(".", ",")
    if mini is not None and "," in s:
        ent, dec = s.split(",")
        dec = dec.rstrip("0").ljust(mini, "0")
        s = ent + ("," + dec if dec else "")
    return s


def nom_section(nom: str) -> str:
    """« RHS 50x25x2.5 (froid) » → « RHS 50×25×2,5 (froid) »."""
    s = re.sub(r"(?<=\d)x(?=\d)", "×", nom or "")
    return re.sub(r"(?<=\d)\.(?=\d)", ",", s)


def _tspans(t: str, fs: float) -> str:
    out, pend = [], 0.0
    for i, bloc in enumerate(re.split(r"\{([^}]*)\}", t)):
        if not bloc:
            continue
        dy = f' dy="{pend:.2f}"' if pend else ""
        if i % 2 == 0:
            out.append(f"<tspan{dy}>{html.escape(bloc, quote=False)}</tspan>" if pend else html.escape(bloc, quote=False))
            pend = 0.0
        else:
            base, _, ind = bloc.partition("_")
            out.append(f'<tspan font-style="italic"{dy}>{html.escape(base)}</tspan>')
            pend = 0.0
            if ind:
                d = 0.26 * fs
                out.append(f'<tspan dy="{d:.2f}" font-size="{0.74 * fs:.2f}">{html.escape(ind)}</tspan>')
                pend = -d
    return "".join(out)


def _largeur(t: str, fs: float) -> float:
    """La largeur approchée d'un texte (pour son fond blanc) : les accolades et les indices comptés à part."""
    brut = re.sub(r"\{([^}_]*)_?([^}]*)\}", lambda m: m.group(1) + m.group(2)[: max(1, int(len(m.group(2)) * 0.74))], t)
    return 0.56 * fs * len(brut)


class Dessin:
    """Un dessin SVG en pixels d'écran (1 unité = 1 px à la largeur voulue)."""

    def __init__(self, w: float, h: float, ident: str, label: str = ""):
        self.w, self.h, self.id, self.label, self.o = float(w), float(h), ident, label, []

    def a(self, s: str):
        self.o.append(s)
        return self

    def rect(self, x, y, w, h, c, r: float = 0.0, extra: str = ""):
        if w < 0:
            x, w = x + w, -w
        if h < 0:
            y, h = y + h, -h
        rr = f' rx="{r:.1f}"' if r else ""
        return self.a(f'<rect class="{c}" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"{rr}{extra}/>')

    def trait(self, pts: Sequence[Tuple[float, float]], c: str):
        return self.a(f'<path class="{c}" d="M' + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + '"/>')

    def poly(self, pts: Sequence[Tuple[float, float]], c: str):
        return self.a(f'<path class="{c}" d="M' + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + ' Z"/>')

    def cercle(self, x, y, r, c):
        return self.a(f'<circle class="{c}" cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}"/>')

    def texte(self, x, y, t, c="tc", fs=10.5, anc="middle", rot: Optional[float] = None, fond: bool = False):
        if fond:
            lw = _largeur(t, fs) + 6
            x0 = x - lw / 2 if anc == "middle" else (x - 3 if anc == "start" else x - lw + 3)
            tr = f' transform="rotate({rot:.1f} {x:.2f} {y:.2f})"' if rot else ""
            self.a(f'<rect class="fond" x="{x0:.2f}" y="{y - 0.82 * fs:.2f}" width="{lw:.2f}" height="{1.2 * fs:.2f}" rx="2"{tr}/>')
        tr = f' transform="rotate({rot:.1f} {x:.2f} {y:.2f})"' if rot else ""
        return self.a(f'<text class="{c}" x="{x:.2f}" y="{y:.2f}" font-size="{fs:.2f}" text-anchor="{anc}"{tr}>{_tspans(t, fs)}</text>')

    def texte2(self, x, y, parts: Sequence[Tuple[str, str]], fs=10.5, anc="start"):
        """Un texte en plusieurs parties (texte, classe), sur une ligne."""
        corps = "".join(f'<tspan class="{c}"' + (' dx="5"' if i else "") + f">{_tspans(t, fs)}</tspan>" for i, (t, c) in enumerate(parts))
        return self.a(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{fs:.2f}" text-anchor="{anc}">{corps}</text>')

    def fleche(self, x0, y0, x1, y1, c="ch", cf="chf", tete: float = 6.5):
        """Une flèche de (x0, y0) vers (x1, y1) : la pointe en (x1, y1)."""
        L = math.hypot(x1 - x0, y1 - y0) or 1.0
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        bx, by = x1 - ux * tete, y1 - uy * tete
        self.trait([(x0, y0), (bx + ux * 0.5, by + uy * 0.5)], c)
        return self.poly([(x1, y1), (bx - uy * tete * 0.36, by + ux * tete * 0.36), (bx + uy * tete * 0.36, by - ux * tete * 0.36)], cf)

    # --- les cotes
    def cote_h(self, x0, x1, y, t, depuis: Optional[float] = None, c="tc", fs=10.0, dessous: bool = False):
        self.trait([(x0 - 4, y), (x1 + 4, y)], "co")
        for x in (x0, x1):
            self.trait([(x - 3, y + 3), (x + 3, y - 3)], "co")
            if depuis is not None:
                self.trait([(x, depuis), (x, y + (4 if y > depuis else -4))], "ext")
        if t:
            self.texte((x0 + x1) / 2, y + fs + 1.5 if dessous else y - 3.5, t, c, fs)

    def chaine_h(self, xs: Sequence[float], y, textes: Sequence[str], depuis: Optional[float] = None, c="tc", fs=10.0):
        self.trait([(xs[0] - 4, y), (xs[-1] + 4, y)], "co")
        for x in xs:
            self.trait([(x - 3, y + 3), (x + 3, y - 3)], "co")
            if depuis is not None:
                self.trait([(x, depuis), (x, y + 4)], "ext")
        for a, b, t in zip(xs, xs[1:], textes):
            self.texte((a + b) / 2, y - 3.5, t, c, fs)

    def cote_v(self, y0, y1, x, t, depuis: Optional[float] = None, c="tc", fs=10.0, droite: bool = False):
        self.trait([(x, y0 - 4), (x, y1 + 4)], "co")
        for y in (y0, y1):
            self.trait([(x - 3, y + 3), (x + 3, y - 3)], "co")
            if depuis is not None:
                self.trait([(depuis, y), (x + (4 if x > depuis else -4), y)], "ext")
        if t:
            xt = x + fs + 0.5 if droite else x - 4
            self.texte(xt, (y0 + y1) / 2, t, c, fs, rot=-90)

    def petite_cote_v(self, y0, y1, x, t, depuis: Optional[float] = None, c="tc", fs=10.0):
        """Une cote verticale trop courte pour son texte : le texte à côté, horizontal."""
        self.trait([(x, y0 - 7), (x, y1 + 7)], "co")
        for y in (y0, y1):
            self.trait([(x - 3, y + 3), (x + 3, y - 3)], "co")
            if depuis is not None:
                self.trait([(depuis, y), (x + (4 if x > depuis else -4), y)], "ext")
        self.texte(x + 6, (y0 + y1) / 2 + 0.35 * fs, t, c, fs, anc="start")

    def zone(self, nom: str, x, y, w, h):
        """Une zone invisible, repérable dans la page (``data-pin``) : les repères numérotés des planches s'y accrochent."""
        return self.a(f'<rect data-pin="{nom}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="none"/>')

    def svg(self, classe: str = "") -> str:
        defs = (f'<defs><pattern id="{self.id}-h" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                f'<line x1="0" y1="0" x2="0" y2="7" stroke="#B5AD9C" stroke-width=".8"/></pattern>'
                f'<linearGradient id="{self.id}-f" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/>'
                f'<stop offset=".45" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff" stop-opacity="1"/></linearGradient></defs>')
        style = "".join(f"#{self.id} {r.strip()}}}" for r in STYLE.strip().split("}") if r.strip())
        cl = f' class="{classe}"' if classe else ""
        return (f'<svg id="{self.id}"{cl} xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w:.0f} {self.h:.0f}" width="100%" '
                f'preserveAspectRatio="xMidYMid meet" role="img" aria-label="{html.escape(self.label)}"><style>{style}</style>{defs}'
                + "".join(self.o) + "</svg>")


# ------------------------------------------------------------------ les pièces communes

def _etat(sel: Optional[str], el: str, focus: bool = False) -> str:
    """La classe d'une pièce : n (rien de choisi), m (une autre est choisie), s1 (du groupe choisi), s2 (la pièce vérifiée)."""
    if sel is None:
        return "n"
    if el != sel:
        return "m"
    return "s2" if focus else "s1"


def _dalle(d: Dessin, x1: float, x2: float, y: float, h: float, rompu=("G", "D")):
    """Le support : une bande de béton hachurée qui s'efface vers le bas (son épaisseur n'est pas une donnée), les bouts rompus."""
    d.rect(x1, y, x2 - x1, h, "be")
    d.a(f'<rect x="{x1:.2f}" y="{y:.2f}" width="{x2 - x1:.2f}" height="{h:.2f}" fill="url(#{d.id}-h)"/>')
    d.a(f'<rect x="{x1 - 1:.2f}" y="{y:.2f}" width="{x2 - x1 + 2:.2f}" height="{h + 1:.2f}" fill="url(#{d.id}-f)"/>')
    d.trait([(x1, y), (x2, y)], "bel")
    for cote, x in (("G", x1), ("D", x2)):
        if cote in rompu:
            d.trait([(x, y - 3), (x, y + 0.2 * h), (x - 3.5, y + 0.32 * h), (x + 3.5, y + 0.44 * h), (x, y + 0.56 * h), (x, y + 0.7 * h)], "ext")


def _section(d: Dessin, sec: Dict, cx: float, cy: float, k: float, etat: str, larg: str = "b"):
    """Une section COUPÉE, centrée : ``larg`` dit quelle dimension est horizontale à l'écran (« b » ou « h »)."""
    h, b = SC._dim_sec(sec)
    w_, h_ = (b, h) if larg == "b" else (h, b)
    t = float(sec.get("t") or 0.0)
    c = {"n": "cn", "m": "cm", "s1": "cs1", "s2": "cs2"}[etat]
    if sec.get("d") and not sec.get("h"):
        r = float(sec["d"]) / 2
        d.cercle(cx, cy, max(1.2, k * r), c)
        if t:
            d.cercle(cx, cy, max(0.4, k * (r - t)), "vide")
        return
    d.rect(cx - k * w_ / 2, cy - k * h_ / 2, max(1.5, k * w_), max(1.5, k * h_), c)
    if t and k * (w_ - 2 * t) > 1.0 and k * (h_ - 2 * t) > 1.0:
        d.rect(cx - k * (w_ - 2 * t) / 2, cy - k * (h_ - 2 * t) / 2, k * (w_ - 2 * t), k * (h_ - 2 * t), "vide")


def _geo(res: Dict) -> Dict:
    """Les grandeurs géométriques communes à l'élévation et à la coupe (les mêmes que les vues du moteur)."""
    geo = res["geometrie"]
    sec_p = res.get("section_montant") or {}
    sec_l = (res.get("lisse") or {}).get("section") or {}
    rp = res.get("remplissage") or {}
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ_fix = fx.get("type", "platine")
    hp, b_post = SC._dim_sec(sec_p)
    h_mc, b_mc = SC._dim_sec(sec_l)
    tp = float(pl.get("tp") or 10.0) if typ_fix in ("platine", "soudee") else 0.0
    g = dict(H=float(geo["H"]), Lt=float(geo["L_total"]), montants=geo["montants"], travees=geo["travees"], sec_p=sec_p, sec_l=sec_l, rp=rp,
             typ=rp.get("type"), typ_fix=typ_fix, hp=hp, b_post=b_post, h_mc=h_mc, b_mc=b_mc, tp=tp,
             lp=float(pl.get("lp") or 150.0), bp=float(pl.get("bp") or 150.0), ex=float(pl.get("ex") or 100.0), ey=float(pl.get("ey") or 100.0),
             n_r=int(pl.get("n_tendus") or 2), d_a=float(pl.get("d") or 12.0))
    g["y_pl"] = -tp
    g["y_mc"] = g["y_pl"] - g["H"]
    g["y_haut"] = g["y_mc"] + h_mc / 2
    g["h_bas"] = float(rp["h_bas"]) if rp.get("h_bas") is not None else 100.0
    g["y_lb"] = g["h_lb"] = None
    if g["typ"] in ("barreaux", "panneau") and rp.get("section_basse"):
        g["h_lb"], g["b_lb"] = SC._dim_sec(rp["section_basse"])
        g["y_lb"] = g["y_pl"] - g["h_bas"]
    g["y_bas"] = (g["y_lb"] - g["h_lb"] / 2) if g["y_lb"] is not None else g["y_pl"]
    return g


def montant_verifie(res: Dict) -> Dict:
    """La vérification du montant que le résultat retient (celui dont le taux est le plus élevé) : son nom, sa position, ses efforts, sa flèche."""
    for e in res.get("elements", []):
        if e["cle"] == "montant":
            return e["detail"]
    g = SC._montant_gouvernant(res) or {}
    for v in res.get("montants") or []:
        if v.get("nom") == g.get("nom"):
            return v
    return (res.get("montants") or [{}])[0]


def travee_verifiee(res: Dict) -> Dict:
    """La travée dessinée comme vérifiée : la plus longue, à droite du montant vérifié s'il y en a une."""
    tr = res["geometrie"]["travees"]
    Lmax = max(t["L"] for t in tr)
    x = montant_verifie(res).get("x", 0.0)
    for t in tr:
        if abs(t["L"] - Lmax) < 1e-6 and abs(t["x0"] - x) < 1e-6:
            return t
    return next(t for t in tr if abs(t["L"] - Lmax) < 1e-6)


# ------------------------------------------------------------------ l'élévation

def elevation(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float, sel: Optional[str] = None, aa: bool = False,
              cote_eb: bool = False, cotes: bool = True) -> Dict:
    """L'élévation : le support, les platines et leurs ancrages, les montants, la lisse basse, le remplissage, la main courante.
    ``sel`` : la pièce choisie (montant, lisse, barreau, fixation) — elle seule est en couleur, la pièce vérifiée en plus fort."""
    g = _geo(res)
    H, Lt, tp = g["H"], g["Lt"], g["tp"]
    dm = 170.0
    mg, md = (58.0, 72.0 if cote_eb else 30.0) if cotes else (8.0, 8.0)
    mt = 44.0 if cote_eb else 30.0
    mb = 50.0 if cotes else 6.0
    k = min((w - mg - md) / (Lt + 2 * dm), (h - mt - mb) / (H + tp + EP_DALLE))
    ox = x0 + mg + (w - mg - md - k * (Lt + 2 * dm)) / 2 + k * dm
    oy = y0 + mt + k * (H + tp) + max(0.0, h - mt - mb - k * (H + tp + EP_DALLE)) / 2
    X = lambda x: ox + k * x
    Y = lambda y: oy + k * y
    y_pl, y_mc, y_haut, y_bas, y_lb = g["y_pl"], g["y_mc"], g["y_haut"], g["y_bas"], g["y_lb"]
    mv = montant_verifie(res)
    tv = travee_verifiee(res)
    w_post = max(g["b_post"], 3.0 / k)
    _dalle(d, X(-dm), X(Lt + dm), Y(0), k * EP_DALLE)
    # les ancrages et les platines
    for m in g["montants"]:
        e = _etat(sel, "fixation", m["nom"] == mv.get("nom"))
        if g["typ_fix"] == "platine":
            for i in range(g["n_r"]):
                xa = X(m["x"] + (i - (g["n_r"] - 1) / 2) * g["ey"])
                d.trait([(xa, Y(y_pl) - 2.2), (xa, Y(min(8 * g["d_a"], 0.8 * EP_DALLE)))], "an " + e)
                d.rect(xa - 2.2, Y(y_pl) - 2.6, 4.4, 2.6, "ec " + e)
        if g["typ_fix"] in ("platine", "soudee"):
            d.rect(X(m["x"] - g["lp"] / 2), Y(y_pl), k * g["lp"], max(2.0, k * tp), "a1 " + e)
    # la lisse basse, le remplissage
    if y_lb is not None:
        d.rect(X(-w_post / 2), Y(y_lb - g["h_lb"] / 2), k * (Lt + w_post), max(2.0, k * g["h_lb"]), "a2 " + _etat(sel, "lisse_basse"))
    xs_b: List[float] = []
    x_foc = None
    rp = g["rp"]
    if g["typ"] == "barreaux" and rp.get("verif"):
        eb = float(rp["entraxe"])
        wb = SC._dim_sec(rp.get("section"))[1]
        xs_b = SC._xs_barreaux(g["travees"], eb, w_post, 0.0)
        dans = [x for x in xs_b if tv["x0"] < x < tv["x0"] + tv["L"]]
        x_foc = min(dans, key=lambda x: abs(x - (tv["x0"] + tv["L"] / 2))) if dans else None
        for x in xs_b:
            e = _etat(sel, "barreau", x == x_foc)
            lw = max(1.5 if e != "s2" else 2.6, k * wb)
            d.rect(X(x) - lw / 2, Y(y_haut), lw, Y(y_bas) - Y(y_haut), "b" + e)
    elif g["typ"] == "lisses" and rp.get("verif"):
        el, nl = float(rp["entraxe"]), int(rp.get("n") or 1)
        hl = SC._dim_sec(rp.get("section"))[0]
        for i in range(1, nl + 1):
            y = y_mc + i * el
            if y < y_pl - 40:
                d.rect(X(-w_post / 2), Y(y - hl / 2), k * (Lt + w_post), max(2.0, k * hl), "a2 " + _etat(sel, "barreau"))
    elif g["typ"] == "panneau":
        for t in g["travees"]:
            xa, xb = X(t["x0"] + w_post / 2 + 25), X(t["x0"] + t["L"] - w_post / 2 - 25)
            ya, yb = Y(y_haut + 25), Y(y_bas - 25)
            d.rect(xa, ya, xb - xa, yb - ya, "a3 " + _etat(sel, "barreau"))
            d.trait([(xa + 6, ya + 22), (xa + 22, ya + 6)], "ext")
            d.trait([(xa + 12, ya + 30), (xa + 30, ya + 12)], "ext")
    # les montants, puis la main courante
    for m in g["montants"]:
        d.rect(X(m["x"]) - k * w_post / 2, Y(y_haut), k * w_post, Y(y_pl) - Y(y_haut), "a1 " + _etat(sel, "montant", m["nom"] == mv.get("nom")))
    y_mc1 = Y(y_mc - g["h_mc"] / 2)
    d.rect(X(-w_post / 2), y_mc1, k * (Lt + w_post), max(2.5, k * g["h_mc"]), "a2 " + _etat(sel, "lisse"))
    if sel == "lisse":
        d.rect(X(tv["x0"]), y_mc1, k * tv["L"], max(2.5, k * g["h_mc"]), "a2 s2")
    taux = {e["cle"]: e["taux"] for e in res.get("elements") or []}
    pire = taux.get("montant", 0.0) if sel == "montant" else max([taux.get(c, 0.0) for c in ("soudure", "ancrage", "platine")] or [0.0])
    for m in g["montants"]:
        foc = sel in ("montant", "fixation") and m["nom"] == mv.get("nom")
        d.texte(X(m["x"]), y_mc1 - 7, m["nom"], ("tnok" if pire > 1.0 else "tf") if foc else "tn", 10.0 if foc else 9.5)
    # la coupe A-A
    if aa:
        xc = X(SC._x_coupe(res))
        d.trait([(xc, y_mc1 - 20), (xc, Y(0) + k * EP_DALLE * 0.55)], "axe")
        d.texte(xc + 8, y_mc1 - 14, "A", "tt", 10.5)
        d.texte(xc + 8, Y(0) + k * EP_DALLE * 0.55, "A", "tt", 10.5)
    # l'entraxe des barreaux et la hauteur de la lisse basse, quand le remplissage est choisi
    if cote_eb and x_foc is not None and len(xs_b) > 1:
        eb = float(rp["entraxe"])
        xa, xb = X(x_foc), X(x_foc + eb)
        yc = y_mc1 - 22
        for x in (xa, xb):
            d.trait([(x, y_mc1 - 2), (x, yc - 4)], "ext")
            d.trait([(x - 3, yc + 3), (x + 3, yc - 3)], "co")
        d.trait([(xa - 9, yc), (xb + 9, yc)], "co")
        d.texte(xb + 13, yc + 3.5, "{e_b} " + nb(eb, 0), "ted", 10.0, anc="start", fond=True)
        if y_lb is not None:
            d.petite_cote_v(Y(y_lb), Y(y_pl), X(Lt) + 16, "{h_bas} " + nb(g["h_bas"], 0), depuis=X(Lt) + 4, c="ted")
    # les cotes : la hauteur, les travées, la longueur
    if cotes:
        d.cote_v(Y(y_mc), Y(y_pl), X(0) - 34, "{H} " + nb(H, 0), depuis=X(0) - k * w_post / 2 - 3, c="ted")
        yb1 = Y(0) + k * EP_DALLE * 0.62 + 14
        xs = [X(t["x0"]) for t in g["travees"]] + [X(g["travees"][-1]["x0"] + g["travees"][-1]["L"])]
        d.chaine_h(xs, yb1, [nb(t["L"], 0) for t in g["travees"]], depuis=Y(0) + 5)
        d.cote_h(X(0), X(Lt), yb1 + 19, "{L} " + nb(Lt, 0), depuis=yb1 + 4, c="ted")
    return dict(k=k, X=X, Y=Y, g=g, x_foc=x_foc)


# ------------------------------------------------------------------ la coupe

def coupe(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float, sel: Optional[str] = None, charges: Sequence[str] = (),
          cotes: bool = True, noms: bool = True, cotes_sol: bool = False, haut: Optional[float] = None) -> Dict:
    """La coupe A-A, vue de bout : le support, la platine et ses ancrages, le montant et un barreau vus de côté, la main
    courante et la lisse basse coupées. ``charges`` : celles qui se dessinent (qh, qv, Qr, qr), là où elles agissent."""
    g = _geo(res)
    H, tp = g["H"], g["tp"]
    ch = res["charges"]
    xd = max(g["bp"], g["hp"], g["b_mc"] + 20.0) / 2 + 95.0
    mg = 62.0 if cotes else (40.0 if charges else 8.0)
    md = 170.0 if noms else 10.0
    mt, mb = (haut if haut is not None else (46.0 if "qv" in charges else 14.0)), (30.0 if cotes_sol else 8.0)
    k = min((w - mg - md) / (2 * xd), (h - mt - mb) / (H + tp + EP_DALLE + g["h_mc"] / 2))
    ox = x0 + mg + (w - mg - md) / 2
    oy = y0 + mt + k * (H + tp + g["h_mc"] / 2) + max(0.0, h - mt - mb - k * (H + tp + EP_DALLE + g["h_mc"] / 2)) / 2
    X = lambda x: ox + k * x
    Y = lambda y: oy + k * y
    y_pl, y_mc, y_haut, y_bas, y_lb = g["y_pl"], g["y_mc"], g["y_haut"], g["y_bas"], g["y_lb"]
    _dalle(d, X(-xd), X(xd), Y(0), k * EP_DALLE)
    ef = _etat(sel, "fixation", True)
    if g["typ_fix"] == "platine":
        for sg in (-1, 1):
            xa = X(sg * g["ex"] / 2)
            d.trait([(xa, Y(y_pl) - 3), (xa, Y(min(8 * g["d_a"], 0.8 * EP_DALLE)))], "an " + ef)
            d.rect(xa - max(2.2, k * 9), Y(y_pl) - max(2.6, k * 9), 2 * max(2.2, k * 9), max(2.6, k * 9), "ec " + ef)
    if g["typ_fix"] in ("platine", "soudee"):
        d.rect(X(-g["bp"] / 2), Y(y_pl), k * g["bp"], max(2.0, k * tp), "a1 " + ef)
    if g["montants"]:
        d.rect(X(-g["hp"] / 2), Y(y_haut), k * g["hp"], Y(y_pl) - Y(y_haut), "a1 " + _etat(sel, "montant", True))
    rp = g["rp"]
    hb = 0.0
    if g["typ"] == "barreaux" and rp.get("verif"):
        hb = SC._dim_sec(rp.get("section"))[0]
        d.rect(X(-hb / 2), Y(y_haut), max(2.0, k * hb), Y(y_bas) - Y(y_haut), "a2 " + _etat(sel, "barreau", True))
    elif g["typ"] == "panneau":
        d.rect(X(-6), Y(y_haut), max(2.0, k * 12), Y(y_bas) - Y(y_haut), "a3 " + _etat(sel, "barreau", True))
    elif g["typ"] == "lisses" and rp.get("verif"):
        el, nl = float(rp["entraxe"]), int(rp.get("n") or 1)
        for i in range(1, nl + 1):
            y = y_mc + i * el
            if y < y_pl - 40:
                _section(d, rp["section"], X(0), Y(y), k, _etat(sel, "barreau", True))
    _section(d, g["sec_l"], X(0), Y(y_mc), k, _etat(sel, "lisse", True))
    if y_lb is not None:
        _section(d, rp["section_basse"], X(0), Y(y_lb), k, _etat(sel, "lisse_basse", True))
    # les charges : de l'intérieur (à gauche) vers le vide
    xg = X(-max(g["b_mc"], g["hp"]) / 2) - 4
    la = min(34.0, max(20.0, 0.5 * (xg - x0)))
    fs = 10.5
    if "qh" in charges:
        sym = "{P}" if ch.get("mode") == "P" else "{q_h}"
        d.fleche(xg - la, Y(y_mc), xg, Y(y_mc))
        d.texte(xg - la, Y(y_mc) - 5, sym, "tch", fs, anc="start")
    if "qv" in charges:
        yt = Y(y_mc - g["h_mc"] / 2) - 3
        d.fleche(X(0), yt - la, X(0), yt)
        d.texte(X(0) + 6, yt - la + 8, "{q_v}", "tch", fs, anc="start")
    y_r = (Y(y_haut) + Y(y_bas)) / 2
    xr = X(-max(hb, 8.0) / 2) - 4 if g["typ"] != "lisses" else xg
    if "Qr" in charges:
        d.fleche(xr - la, y_r, xr, y_r)
        d.texte(xr - la, y_r - 5, "{Q_r}", "tch", fs, anc="start")
    if "qr" in charges:
        ya, yb = Y(y_haut) + 3, Y(y_bas) - 3
        n = max(4, int((yb - ya) / 16))
        lr = 0.62 * la
        d.rect(xr - lr, ya, lr, yb - ya, "chz")
        for i in range(n + 1):
            y = ya + i * (yb - ya) / n
            d.fleche(xr - lr, y, xr, y, tete=5.0)
        d.texte(xr - lr - 4, (ya + yb) / 2 + 3, "{q_r}", "tch", fs, anc="end")
    # les noms des pièces, du côté du vide : chacune nommée une fois
    if noms:
        xn = X(xd) + 10
        lignes = [(Y(y_mc), "Main courante", nom_section(g["sec_l"].get("nom", "")), X(g["b_mc"] / 2))]
        if g["typ"] == "barreaux" and rp.get("section"):
            lignes.append((y_r - 22, "Barreaux", nom_section(rp["section"]["nom"]) + " · {e_b} " + nb(float(rp["entraxe"]), 0), X(hb / 2)))
        if g["montants"]:
            lignes.append((y_r + 26, "Montant", nom_section(g["sec_p"].get("nom", "")), X(g["hp"] / 2)))
        if y_lb is not None:
            lignes.append((Y(y_lb) - 6, "Lisse basse", nom_section(rp["section_basse"]["nom"]), X(g["b_lb"] / 2)))
        if g["typ_fix"] == "platine":
            lignes.append((Y(0) + 13, "Platine", f"{nb(g['bp'], 0)} × {nb(g['lp'], 0)} × {nb(tp, 0)} · {g['n_r']} × 2 ancrages", X(g["bp"] / 2)))
        for y, nom, detail, xp in lignes:
            d.trait([(xp + 3, y), (xn - 4, y)], "ext")
            d.texte2(xn, y + 3.5, [(nom, "tt"), (detail, "tg")], 10.5)
    if cotes:
        d.cote_v(Y(y_mc), Y(y_pl), X(-xd) - 26, "{H} " + nb(H, 0), depuis=X(-g["b_mc"] / 2) - 3, c="ted")
        if y_lb is not None:
            d.trait([(X(-xd) + 14, Y(y_lb) - 7), (X(-xd) + 14, Y(y_pl) + 7)], "co")
            for y in (Y(y_lb), Y(y_pl)):
                d.trait([(X(-xd) + 11, y + 3), (X(-xd) + 17, y - 3)], "co")
            d.trait([(X(-g["b_lb"] / 2) - 3, Y(y_lb)), (X(-xd) + 10, Y(y_lb))], "ext")
            d.texte(X(-xd) + 8, (Y(y_lb) + Y(y_pl)) / 2 + 3.5, "{h_bas} " + nb(g["h_bas"], 0), "ted", 10.0, anc="end")
    if cotes_sol:
        yb = Y(0) + k * EP_DALLE * 0.7 + 16
        d.cote_h(X(-g["bp"] / 2), X(g["bp"] / 2), yb, "{b_p} " + nb(g["bp"], 0), depuis=Y(0) + 4, c="ted")
    return dict(k=k, X=X, Y=Y, g=g)


# ------------------------------------------------------------------ les quatre cas de charge

CAS = [("1", "qh", "{q_h}", "kN/m", "main courante, vers le vide"), ("2", "qv", "{q_v}", "kN/m", "main courante, vers le bas"),
       ("3", "Qr", "{Q_r}", "kN", "un point du remplissage"), ("4", "qr", "{q_r}", "kN/m²", "tout le remplissage")]
NOMS_ELEMENTS = {"montant": "Montant", "lisse": "Main courante", "barreau": "Barreaux", "lisse_inter": "Lisses", "console": "Console",
                 "soudure": "Soudure", "ancrage": "Ancrages", "platine": "Platine"}


def taux_par_cas(res: Dict) -> Dict[str, Tuple[float, str]]:
    """Pour chaque cas de charge, le taux le plus élevé qu'il donne et la pièce qui le porte (les taux par cas du moteur ;
    pour la fixation, son taux est rangé dans le cas qui la gouverne)."""
    out: Dict[str, Tuple[float, str]] = {}
    for e in res.get("elements", []):
        det = e.get("detail") or {}
        nom = NOMS_ELEMENTS.get(e["cle"], e["cle"])
        if e["cle"] == "montant" and det.get("nom"):
            nom += " " + det["nom"]
        par_cas = det.get("cas_taux") or ({str(det.get("cas_charge")): e["taux"]} if det.get("cas_charge") else {})
        for cas, t in par_cas.items():
            if cas not in out or t > out[cas][0]:
                out[cas] = (float(t), nom)
    return out


def cas_de_charge(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float, manuel: Sequence[str] = ()):
    """Les quatre cas de charge, côte à côte : une coupe par cas, la seule charge du cas dessinée là où elle agit."""
    ch = res["charges"]
    par_cas = taux_par_cas(res)
    actifs = [c for c in CAS if c[0] in ("1", "2") or res.get("remplissage")]
    n = len(actifs)
    esp = 8.0
    lw = (w - esp * (n - 1)) / n
    for i, (num, cle, sym, unite, ou) in enumerate(actifs):
        xa = x0 + i * (lw + esp)
        d.rect(xa, y0, lw, h, "cadre", r=8)
        val = ch["P"] if (cle == "qh" and ch.get("mode") == "P") else ch[cle]
        sym_ = "{P}" if (cle == "qh" and ch.get("mode") == "P") else sym
        d.texte(xa + 11, y0 + 19, f"Cas {num}", "tt", 11.5, anc="start")
        d.texte(xa + 11, y0 + 35, f"{sym_} = {nb(val, 2)} {'kN' if sym_ == '{P}' else unite}", "tch", 11.5, anc="start")
        d.texte(xa + 11, y0 + 49, ou, "tg", 9.5, anc="start")
        if cle in manuel:
            d.rect(xa + lw - 52, y0 + 8, 44, 16, "man", r=8)
            d.texte(xa + lw - 30, y0 + 19.5, "manuel", "tman", 9.0)
        coupe(d, res, xa + 4, y0 + 56, lw - 8, h - 56 - 44, charges=(cle,), cotes=False, noms=False, haut=44.0)
        if num in par_cas:
            t, nom = par_cas[num]
            d.trait([(xa + 10, y0 + h - 38), (xa + lw - 10, y0 + h - 38)], "sep")
            d.texte(xa + 11, y0 + h - 23, "le plus sollicité", "tg", 9.0, anc="start")
            d.texte2(xa + 11, y0 + h - 9, [(nom, "tt"), (f"{nb(100 * t, 0)} %", "tt")], 10.5)


# ------------------------------------------------------------------ les schémas statiques

def _encastrement(d: Dessin, x: float, y: float, l: float = 46.0):
    d.trait([(x - l / 2, y), (x + l / 2, y)], "sol")
    for i in range(8):
        xa = x - l / 2 + 3 + i * (l - 6) / 7
        d.trait([(xa, y), (xa - 5, y + 6)], "solh")


def _appui(d: Dessin, x: float, y: float, sens: str = "bas", t: float = 9.0):
    """Un appui simple : un triangle dont la pointe touche la barre en (x, y)."""
    if sens == "bas":
        d.poly([(x, y), (x - t * 0.62, y + t), (x + t * 0.62, y + t)], "ap")
        d.trait([(x - t, y + t + 2.5), (x + t, y + t + 2.5)], "solh")
    else:                                       # « droite » : l'appui est à droite de la barre
        d.poly([(x, y), (x + t, y - t * 0.62), (x + t, y + t * 0.62)], "ap")
        d.trait([(x + t + 2.5, y - t), (x + t + 2.5, y + t)], "solh")


def _vue_section(d: Dessin, sec: Dict, cx: float, cy: float, taille: float, larg: str, charges: Sequence[Tuple[str, str]],
                 lignes: Sequence[str], titre: str):
    """La section à l'échelle, les charges qui la sollicitent (« gauche » : horizontale, « haut » : verticale), ses cotes, ses modules."""
    h, b = SC._dim_sec(sec)
    w_, h_ = (b, h) if larg == "b" else (h, b)
    k = taille / max(w_, h_, 1.0)
    k = min(k, 2.4)
    d.texte(cx, cy - k * h_ / 2 - 34, titre, "tl", 9.0)
    _section(d, sec, cx, cy, k, "s2", larg)
    for sens, sym in charges:
        if sens == "gauche":
            d.fleche(cx - k * w_ / 2 - 32, cy, cx - k * w_ / 2 - 4, cy)
            d.texte(cx - k * w_ / 2 - 34, cy - 5, sym, "tch", 10.5, anc="start")
        else:
            d.fleche(cx, cy - k * h_ / 2 - 26, cx, cy - k * h_ / 2 - 4)
            d.texte(cx + 6, cy - k * h_ / 2 - 16, sym, "tch", 10.5, anc="start")
    d.cote_h(cx - k * w_ / 2, cx + k * w_ / 2, cy + k * h_ / 2 + 14, nb(w_, 0), depuis=cy + k * h_ / 2 + 3, dessous=True)
    d.cote_v(cy - k * h_ / 2, cy + k * h_ / 2, cx + k * w_ / 2 + 14, nb(h_, 0), depuis=cx + k * w_ / 2 + 3, droite=True)
    y = cy + k * h_ / 2 + 46
    d.texte(cx, y, nom_section(sec.get("nom", "")), "tt", 11.0)
    for i, t in enumerate(lignes):
        d.texte(cx, y + 15 + 14 * i, t, "tg", 10.0)


def _titre_col(d: Dessin, x: float, y: float, t: str):
    d.texte(x, y, t, "tl", 9.0)


def statique_montant(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float):
    """Le montant vérifié : une console encastrée au pied, la charge en tête, sa déformée, son moment, sa section."""
    v = montant_verifie(res)
    ch = res["charges"]
    H, P, M, f, flim = float(v["H"]), float(v["P1"]), float(v["M1"]), float(v["fleche"]), float(v["fleche_lim"])
    cas = str(v.get("cas_charge", "1"))
    c1, c2, c3 = x0 + 0.30 * w, x0 + 0.555 * w, x0 + 0.835 * w
    yb, yt = y0 + h - 40, y0 + 52
    _titre_col(d, c1, y0 + 14, f"SCHÉMA · CAS {cas}")
    _titre_col(d, c2, y0 + 14, "MOMENT")
    # le schéma
    _encastrement(d, c1, yb)
    d.trait([(c1, yb), (c1, yt)], "barre")
    amp = 30.0
    pts = [(c1 + amp * (3 * s * s - s ** 3) / 2, yb - s * (yb - yt)) for s in [i / 24 for i in range(25)]]
    d.trait(pts, "df")
    d.fleche(c1 - 50, yt, c1 - 4, yt)
    if ch.get("mode") == "P":
        d.texte(c1 - 52, yt - 7, "{P} = " + nb(P / 1e3, 2) + " kN", "tch", 11.0, anc="start")
    else:
        d.texte(c1 - 4, yt - 21, "{P} = " + nb(P / 1e3, 2) + " kN", "tch", 11.0, anc="end")
        d.texte(c1 - 4, yt - 8, "{q_h} × " + nb(float(v.get("trib1", 0.0)) / 1e3, 2) + " m", "tg", 9.5, anc="end")
    d.texte(c1 + amp + 8, yt + 4, "{f} = " + nb(f, 1) + " mm", "tnok" if f > flim else "tf", 11.0, anc="start")
    d.texte(c1 + amp + 8, yt + 18, "limite " + nb(flim, 1) + " mm", "tg", 9.5, anc="start")
    d.cote_v(yt, yb, c1 - 74, "{H} " + nb(H, 0), depuis=c1 - 8, c="ted")
    # le moment : nul en tête, maximal au pied
    mx = min(58.0, 0.16 * w)
    d.poly([(c2 - mx / 2, yt), (c2 - mx / 2, yb), (c2 + mx / 2, yb)], "chz")
    d.trait([(c2 - mx / 2, yt), (c2 - mx / 2, yb)], "co")
    d.texte(c2 - mx / 2, yb + 15, "{M} = " + nb(M / 1e6, 3) + " kN·m", "tch", 11.0, anc="start")
    d.texte(c2 - mx / 2, yb + 28, "{P} × {H}, au pied", "tg", 9.5, anc="start")
    # la section : h dans le sens de la charge
    sec = res.get("section_montant") or {}
    _vue_section(d, sec, c3, y0 + 0.44 * h, 62.0, "h", [("gauche", "{P}")],
                 ["{W} = " + nb(float(v["Wy"]) / 1e3, 2) + " cm³" + ((" · {I} = " + nb(float(sec["Iy"]), 2) + " cm⁴") if sec.get("Iy") else "")], "SECTION")


def statique_lisse(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float):
    """La main courante : une travée entre deux montants, la charge linéaire, sa déformée, son moment, sa section."""
    li = res["lisse"]
    v = li.get("verif") or next(e["detail"] for e in res["elements"] if e["cle"] == "lisse")
    ch = res["charges"]
    tv = travee_verifiee(res)
    L = float(v.get("L") or tv["L"])
    cas = str(v.get("cas_charge", "1"))
    sym, q, sens = ("{q_v}", ch["qv"], "haut") if cas == "2" else ("{q_h}", ch["qh"], "gauche")
    M = max(abs(float(v.get("M1", 0.0))), abs(float(v.get("M2", 0.0))))
    f, flim = float(v["fleche"]), float(v["fleche_lim"])
    xa, xb = x0 + 0.09 * w, x0 + 0.60 * w
    dec = max(0.0, (h - 262.0) / 2)                  # le schéma et son moment, centrés dans la hauteur du détail
    yl = y0 + 86 + dec
    c3 = x0 + 0.835 * w
    _titre_col(d, (xa + xb) / 2, y0 + 14 + dec, f"SCHÉMA · CAS {cas}" + (" · VUE DE DESSUS" if cas != "2" else ""))
    # la charge répartie
    n = 12
    d.rect(xa, yl - 30, xb - xa, 24, "chz")
    for i in range(n + 1):
        x = xa + i * (xb - xa) / n
        d.fleche(x, yl - 30, x, yl - 5, tete=5.0)
    d.texte((xa + xb) / 2, yl - 37, sym + " = " + nb(q, 2) + " kN/m", "tch", 11.0)
    d.trait([(xa, yl), (xb, yl)], "barre")
    noms = [m["nom"] for m in res["geometrie"]["montants"] if abs(m["x"] - tv["x0"]) < 1e-6 or abs(m["x"] - tv["x0"] - tv["L"]) < 1e-6]
    for x, nom, anc, dx in zip((xa, xb), (noms + ["", ""])[:2], ("end", "start"), (-13, 13)):
        _appui(d, x, yl + 2.5)
        d.texte(x + dx, yl + 12, nom, "tn", 9.5, anc=anc)
    # la déformée (flèche au milieu) et la portée
    amp = 15.0
    pts = [(xa + s * (xb - xa), yl + amp * (16 / 5) * (s - 2 * s ** 3 + s ** 4)) for s in [i / 24 for i in range(25)]]
    d.trait(pts, "df")
    d.texte((xa + xb) / 2, yl + amp + 15, "{f} = " + nb(f, 2) + " mm · limite " + nb(flim, 1) + " mm", "tnok" if f > flim else "tf", 10.5)
    d.cote_h(xa, xb, yl + 52, "{L} " + nb(L, 0), depuis=yl + 16)
    # le moment
    ym = yl + 76
    mh = min(44.0, y0 + h - 34 - ym)
    _titre_col(d, xa - 4, ym + 4, "")
    par = [(xa + s * (xb - xa), ym + mh * 4 * s * (1 - s)) for s in [i / 24 for i in range(25)]]
    d.poly(par, "chz")
    d.trait([(xa, ym), (xb, ym)], "co")
    d.texte((xa + xb) / 2, ym + mh + 15, "{M} = " + nb(M / 1e6, 3) + " kN·m", "tch", 11.0)
    d.texte((xa + xb) / 2, ym + mh + 28, li.get("formule_M", "") or ("{q} × {L}² / 8, à mi-travée" if (li.get("appuis") or "deux") == "deux" else "main courante continue"), "tg", 9.5)
    sec = li.get("section") or {}
    lignes = []
    if v.get("Wz"):
        lignes.append("{W_z} = " + nb(float(v["Wz"]) / 1e3, 2) + " cm³ sous {q_h}")
    if v.get("Wy"):
        lignes.append("{W_y} = " + nb(float(v["Wy"]) / 1e3, 2) + " cm³ sous {q_v}")
    _vue_section(d, sec, c3, y0 + 0.42 * h, 62.0, "b", [("gauche", "{q_h}"), ("haut", "{q_v}")], lignes, "SECTION")


def statique_barreau(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float):
    """Un barreau : une barre sur deux appuis (lisse basse, main courante), la charge du cas qui gouverne, son moment, sa section."""
    rp = res["remplissage"]
    v = rp["verif"]
    ch = res["charges"]
    L, M, f, flim = float(v["L"]), float(v["M1"]), float(v["fleche"]), float(v["fleche_lim"])
    cas = str(v.get("cas_charge", "3"))
    c1, c2, c3 = x0 + 0.27 * w, x0 + 0.555 * w, x0 + 0.835 * w
    yb, yt = y0 + h - 40, y0 + 44
    ym = (yb + yt) / 2
    _titre_col(d, c1, y0 + 14, f"SCHÉMA · CAS {cas}")
    _titre_col(d, c2, y0 + 14, "MOMENT")
    d.trait([(c1, yb), (c1, yt)], "barre")
    _appui(d, c1 + 2.5, yt, "droite")
    _appui(d, c1 + 2.5, yb, "droite")
    d.texte(c1 + 20, yt + 3.5, "main courante", "tn", 9.5, anc="start")
    d.texte(c1 + 20, yb + 3.5, "lisse basse", "tn", 9.5, anc="start")
    amp = 22.0
    mx = min(58.0, 0.16 * w)
    if cas == "3":                                   # la charge ponctuelle à mi-portée
        pts = [(c1 + amp * (3 * s - 4 * s ** 3 if s <= 0.5 else 3 * (1 - s) - 4 * (1 - s) ** 3), yb - s * (yb - yt)) for s in [i / 24 for i in range(25)]]
        d.fleche(c1 - 50, ym, c1 - 4, ym)
        d.texte(c1 - 4, ym - 8, "{Q_r} = " + nb(ch["Qr"], 2) + " kN", "tch", 11.0, anc="end")
        d.poly([(c2 - mx / 2, yt), (c2 + mx / 2, ym), (c2 - mx / 2, yb)], "chz")
        formule = "{Q_r} × {L} / 4, à mi-portée"
    else:                                            # la pression répartie, ramenée au barreau
        pts = [(c1 + amp * (16 / 5) * (s - 2 * s ** 3 + s ** 4), yb - s * (yb - yt)) for s in [i / 24 for i in range(25)]]
        d.rect(c1 - 30, yt, 24, yb - yt, "chz")
        for i in range(9):
            y = yt + i * (yb - yt) / 8
            d.fleche(c1 - 30, y, c1 - 5, y, tete=5.0)
        d.texte(c1 - 34, ym + 3, "{q_r} × {e_b}", "tch", 11.0, anc="end")
        d.poly([(c2 - mx / 2, yt)] + [(c2 - mx / 2 + mx * 4 * s * (1 - s), yb - s * (yb - yt)) for s in [i / 24 for i in range(25)]][::-1], "chz")
        formule = "{q} × {L}² / 8, à mi-portée"
    d.trait(pts, "df")
    d.texte(c1 + amp + 8, ym - 2, "{f} = " + nb(f, 1) + " mm", "tnok" if f > flim else "tf", 11.0, anc="start")
    d.texte(c1 + amp + 8, ym + 12, "limite " + nb(flim, 1) + " mm", "tg", 9.5, anc="start")
    d.cote_v(yt, yb, c1 - 96, "{L} " + nb(L, 0), depuis=c1 - 8)
    d.trait([(c2 - mx / 2, yt), (c2 - mx / 2, yb)], "co")
    d.texte(c2 - mx / 2, yb + 15, "{M} = " + nb(M / 1e6, 3) + " kN·m", "tch", 11.0, anc="start")
    d.texte(c2 - mx / 2, yb + 28, formule, "tg", 9.5, anc="start")
    lignes = ["{W} = " + nb(float(v["Wy"]) / 1e3, 2) + " cm³"]
    dv = v.get("deversement") or {}
    if dv.get("chi_LT"):
        lignes.append("déversement : {χ_LT} = " + nb(float(dv["chi_LT"]), 2))
    _vue_section(d, rp["section"], c3, y0 + 0.42 * h, 62.0, "h", [("gauche", "{Q_r}" if cas == "3" else "{q_r}")], lignes, "SECTION")


# ------------------------------------------------------------------ la fixation

def fixation(d: Dessin, res: Dict, x0: float, y0: float, w: float, h: float):
    """Le pied du montant vérifié : de côté (les efforts, le couple traction des ancrages / compression) et en plan (la platine)."""
    g = _geo(res)
    fx = res["fixation"]
    p = fx.get("platine") or {}
    bp, lp, tp, ex, ey, hp, b_post, d_a = g["bp"], g["lp"], g["tp"], g["ex"], g["ey"], g["hp"], g["b_post"], g["d_a"]
    M, V, Z, Ft, z = float(p.get("M", 0.0)), float(p.get("V", 0.0)), float(p.get("Z", 0.0)), float(p.get("Ft", 0.0)), float(p.get("z", 0.0))
    a = float((((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}).get("a") or 4.0)
    # --- de côté
    c1 = x0 + 0.29 * w
    k = min(1.15, (0.44 * w) / (bp + 150.0), (h - 96) / (tp + 150.0 + 70.0))
    ys = y0 + h - 30 - k * 70.0
    X = lambda x: c1 + k * x
    _titre_col(d, c1, y0 + 14, "LE PIED, DE CÔTÉ · CAS " + str(p.get("cas_charge", "1")))
    _dalle(d, X(-bp / 2 - 70), X(bp / 2 + 70), ys, k * 70.0)
    yp = ys - k * tp
    ypied = yp - k * 150.0
    for sg in (-1, 1):
        xa = X(sg * ex / 2)
        d.trait([(xa, yp - k * 9), (xa, ys + k * 60.0)], "an " + ("s2" if sg < 0 else "n"))
        d.rect(xa - k * 9, yp - k * 9, 2 * k * 9, k * 9, "ec " + ("s2" if sg < 0 else "n"))
    d.rect(X(-bp / 2), yp, k * bp, k * tp, "a1 n")
    d.rect(X(-hp / 2), ypied, k * hp, yp - ypied, "a1 n")
    d.trait([(X(-hp / 2) - 4, ypied + 3), (X(-hp / 6), ypied - 3), (X(hp / 6), ypied + 3), (X(hp / 2) + 4, ypied - 3)], "ext")
    for sg in (-1, 1):
        zz = k * a * math.sqrt(2)
        d.poly([(X(sg * hp / 2), yp), (X(sg * hp / 2) + sg * zz, yp), (X(sg * hp / 2), yp - zz)], "sou")
    # les efforts au pied, la traction des ancrages, la compression
    d.fleche(X(-hp / 2) - 46, ypied + 26, X(-hp / 2) - 4, ypied + 26)
    d.texte(X(-hp / 2) - 5, ypied + 19, "{V} = " + nb(V / 1e3, 2) + " kN", "tch", 10.5, anc="end")
    r = 17.0
    xm, ymm = X(0), ypied + 26
    d.a(f'<path class="ch" d="M{xm - r:.2f} {ymm - 34:.2f} A{r:.1f} {r:.1f} 0 0 1 {xm + r:.2f} {ymm - 34:.2f}"/>')
    d.poly([(xm + r + 1, ymm - 28), (xm + r - 4.5, ymm - 36), (xm + r + 4.5, ymm - 37)], "chf")
    d.texte(xm + r + 8, ymm - 36, "{M} = " + nb(M / 1e6, 3) + " kN·m", "tch", 10.5, anc="start")
    xt, xc = X(-ex / 2), X(hp / 2)
    d.fleche(xt, yp - k * 9 - 4, xt, yp - k * 9 - 34, "rz", "rzf")
    d.texte(xt - 7, yp - k * 9 - 24, "{Z} = " + nb(Z / 1e3, 2) + " kN", "trz", 10.5, anc="end")
    d.texte(xt - 7, yp - k * 9 - 11, f"{g['n_r']} × {nb(Ft / 1e3, 2)} kN", "tg", 9.5, anc="end")
    d.fleche(xc + 14, yp - 32, xc + 14, yp - 2, "rz", "rzf")
    d.texte(xc + 21, yp - 15, "compression", "tg", 9.5, anc="start")
    yz = ys + k * 70.0 * 0.5 + 22
    d.cote_h(xt, xc, yz, "{z} " + nb(z, 0), depuis=ys + 6)
    # --- en plan
    c2 = x0 + 0.74 * w
    kp = min(1.0, (0.36 * w) / (bp + 60.0), (h - 110) / (lp + 20.0))
    yc = y0 + 34 + kp * lp / 2 + 8
    _titre_col(d, c2, y0 + 14, "LA PLATINE, EN PLAN")
    PX = lambda x: c2 + kp * x
    PY = lambda y: yc + kp * y
    d.rect(PX(-bp / 2), PY(-lp / 2), kp * bp, kp * lp, "a2 n")
    zz = kp * a * math.sqrt(2)
    d.rect(PX(-hp / 2) - zz, PY(-b_post / 2) - zz, kp * hp + 2 * zz, kp * b_post + 2 * zz, "sou")
    _section(d, g["sec_p"], PX(0), PY(0), kp, "n", "h")
    for sx in (-1, 1):
        for i in range(g["n_r"]):
            ya = PY((i - (g["n_r"] - 1) / 2) * ey)
            d.cercle(PX(sx * ex / 2), ya, max(3.0, kp * d_a * 0.62), "ap" if sx > 0 else "a3 s2")
    d.texte(PX(-ex / 2), PY(-lp / 2) - 6, "tendus", "tf", 9.5)
    d.fleche(PX(-bp / 2) - 40, PY(0), PX(-bp / 2) - 6, PY(0))
    d.texte(PX(-bp / 2) - 42, PY(0) - 6, "{q_h}", "tch", 10.5, anc="start")
    yb1 = PY(lp / 2) + 16
    d.cote_h(PX(-ex / 2), PX(ex / 2), yb1, "{e_x} " + nb(ex, 0), depuis=PY(lp / 2) + 3, c="ted")
    d.cote_h(PX(-bp / 2), PX(bp / 2), yb1 + 19, "{b_p} " + nb(bp, 0), depuis=yb1 + 4, c="ted")
    xr1 = PX(bp / 2) + 16
    d.cote_v(PY(-ey * (g["n_r"] - 1) / 2), PY(ey * (g["n_r"] - 1) / 2), xr1, "{e_y} " + nb(ey, 0), depuis=PX(bp / 2) + 3, c="ted", droite=True)
    d.cote_v(PY(-lp / 2), PY(lp / 2), xr1 + 19, "{l_p} " + nb(lp, 0), depuis=xr1 + 4, c="ted", droite=True)
    d.texte(c2, yb1 + 44, f"platine {nb(bp, 0)} × {nb(lp, 0)} × {nb(tp, 0)} · cordon {{a}} = {nb(a, 0)} mm", "tg", 10.0)


# ------------------------------------------------------------------ la feuille : l'élévation + UN détail

DETAILS = {"coupe": "Coupe A-A", "charges": "Les cas de charge", "montant": "Montant", "lisse": "Main courante", "barreau": "Barreau", "fixation": "Fixation"}


def titre_detail(res: Dict, detail: str) -> str:
    if detail == "montant":
        return "MONTANT " + str(montant_verifie(res).get("nom", "")) + " · le plus sollicité"
    if detail == "lisse":
        tv = travee_verifiee(res)
        noms = [m["nom"] for m in res["geometrie"]["montants"] if abs(m["x"] - tv["x0"]) < 1e-6 or abs(m["x"] - tv["x0"] - tv["L"]) < 1e-6]
        return "MAIN COURANTE · travée " + " – ".join(noms)
    if detail == "barreau":
        return "BARREAU · entre la lisse basse et la main courante"
    if detail == "fixation":
        return "FIXATION · pied du montant " + str(montant_verifie(res).get("nom", ""))
    if detail == "charges":
        return "LES CAS DE CHARGE · chaque charge agit seule"
    return "COUPE A-A"


def feuille(res: Dict, W: float, Ht: float, detail: str = "coupe", sel: Optional[str] = None, ident: str = "gp", manuel: Sequence[str] = ()) -> str:
    """La feuille proposée : l'élévation en haut, UN détail en dessous (côte à côte sur une toile large)."""
    d = Dessin(W, Ht, ident, "Garde-corps : élévation et " + DETAILS.get(detail, detail).lower())
    large = W >= 1.75 * Ht
    if large:
        we = 0.50 * W
        ze = (0.0, 0.0, we, Ht)
        zd = (we + 14.0, 4.0, W - we - 14.0, Ht - 8.0)
        d.trait([(we + 4, 10), (we + 4, Ht - 10)], "sep")
    else:
        he = min(0.44 * Ht, 0.52 * W)
        ze = (0.0, 0.0, W, he)
        zd = (0.0, he + 6.0, W, Ht - he - 6.0)
        d.trait([(12, he + 2), (W - 12, he + 2)], "sep")
    elevation(d, res, *ze, sel=sel, aa=(detail == "coupe"), cote_eb=(sel == "barreau"))
    d.zone("elevation", *ze)
    d.zone("detail", *zd)
    x, y, w, h = zd
    d.texte(x + 14, y + 20, titre_detail(res, detail), "tt", 11.0, anc="start")
    y, h = y + 26, h - 26
    if detail == "coupe":
        coupe(d, res, x + 0.16 * w, y, 0.76 * w, h, sel=sel, charges=("qh", "qv", "Qr"), cotes=True, noms=True, cotes_sol=True)
    elif detail == "charges":
        cas_de_charge(d, res, x + 10, y + 4, w - 20, h - 10, manuel=manuel)
    elif detail == "montant":
        statique_montant(d, res, x, y, w, h)
    elif detail == "lisse":
        statique_lisse(d, res, x, y, w, h)
    elif detail == "barreau":
        statique_barreau(d, res, x, y, w, h)
    elif detail == "fixation":
        fixation(d, res, x, y, w, h)
    return d.svg()
