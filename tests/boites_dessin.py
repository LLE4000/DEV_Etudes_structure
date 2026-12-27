# -*- coding: utf-8 -*-
"""LES BOÎTES DES LETTRES : où tombe l'encre de chaque texte d'un dessin de l'écran, sans navigateur (lot DH, étape 5, E2b ;
docs/site/DESSINS_ECRAN.md, § 4). Le juge au pixel est au harnais (« dessins:<clé> ») ; celui-ci passe en quelques secondes sur CHAQUE
état et CHAQUE composition (tests/test_dessins_ecran.py), au moment où le moteur dessine.

LES FAUTES, en px de l'écran, à la place la plus serrée de la composition :
  « touchent »  les cadres d'encre de deux textes se recouvrent de plus de TOLERANCE dans les deux sens ; ou ils sont trop proches (la règle du
                juge au pixel) : l'un sur l'autre à moins de DESSUS, côte à côte à moins de COTE_A_COTE de la plus petite taille ;
  « hors »      l'encre d'un texte sort du cadre du dessin (le navigateur la coupe) ;
  « couvert »   une forme PLEINE (un rectangle, un disque) ou des TRAITS (une courbe, une ligne) peints après le texte en couvrent plus de
                COUVERT ;
  « traversé »  un trait, même fin (TRAIT_VU), peint après le texte, le barre sur plus de TRAVERSE de sa petite dimension : une déformée sur
                « L/300 = 13,3 mm », la ligne d'attache d'une cote sur « N = 40 kN ». Peint AVANT, le trait passe derrière le texte ou son détour.
Ce qu'il ne voit pas : une lettre perdue sur sa couleur, un texte oblique contre un autre, un bouton de la page — au juge au pixel.

LES LETTRES : tests/donnees/inter_lettres.json, l'avance et le cadre d'encre de chaque caractère dans les quatre graisses d'Inter ; une lettre
surlignée (le λ d'un élancement réduit) porte sa barre, à SURLIGNE de sa taille au-dessus de sa ligne. La règle
qui PLACE les textes les mesure autrement (``api_web.commun.largeur_ecran``, une largeur prudente) : la règle et la mesure restent deux
sources."""
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

TOLERANCE = 0.6          # px
COUVERT = 0.15           # la part de la boîte du texte (copie nommée : site/web/outils/juge_dessins.js, 1 − VISIBLE)
COTE_A_COTE, DESSUS = 1 / 6, 0.5     # une part de la plus petite taille ; px (copies nommées : site/web/outils/juge_dessins.js)
SURLIGNE = 1.07          # em : le haut de la barre « overline », au-dessus de la montante (deux photos du 24/12/2026 : 1,07 et 1,07)
TRAVERSE, TRAIT_VU = 0.35, 0.25     # la part de la petite dimension du texte ; px : un trait plus fin ne se voit pas
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "donnees", "inter_lettres.json"), encoding="utf-8") as _f:
    LETTRES = json.load(_f)
GRAISSES = (400, 500, 600, 700)
INCONNU = [620, 40, 0, 580, 730]                                 # (un signe hors de la police : une lettre moyenne)
ID = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
MUETS = ("defs", "style", "title", "desc", "clippath", "mask", "pattern", "marker", "symbol")          # (HTMLParser : en minuscules)
_CADRE = re.compile(r'<svg\b[^>]*?\sviewBox="([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)"')


class Lecteur(HTMLParser):
    """Un dessin se lit comme la page le lit : du HTML (« & » seul, « data-sd-g » sans valeur) ; ses balises doivent se fermer."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.racine, self.pile = None, []

    def handle_starttag(self, balise, attributs):
        if self.racine is not None and not self.pile:
            raise ValueError(f"<{balise}> après la fin du dessin")
        e = ET.Element(balise, {k: v or "" for k, v in attributs})
        if self.pile:
            self.pile[-1].append(e)
        else:
            self.racine = e
        self.pile.append(e)

    def handle_startendtag(self, balise, attributs):
        self.handle_starttag(balise, attributs)
        self.pile.pop()

    def handle_endtag(self, balise):
        if not self.pile or self.pile[-1].tag != balise:
            raise ValueError(f"</{balise}> ne ferme pas <{self.pile[-1].tag if self.pile else '?'}>")
        self.pile.pop()

    def handle_data(self, texte):
        if self.pile:
            e = self.pile[-1]
            if len(e):
                e[-1].tail = (e[-1].tail or "") + texte
            else:
                e.text = (e.text or "") + texte


def arbre(svg: str):
    x = Lecteur()
    x.feed(svg)
    x.close()
    if x.racine is None or x.pile:
        raise ValueError(f"dessin sans fin : <{x.pile[-1].tag if x.pile else '?'}> reste ouvert")
    return x.racine


def encre(texte: str, graisse: float):
    """(avance, cadre de l'encre x0, y0, x1, y1), en em, y vers le bas, la ligne de base à 0 ; None : un blanc."""
    t = LETTRES[str(min(GRAISSES, key=lambda g: abs(g - graisse)))]
    x, cadre = 0.0, None
    for c in texte:
        a = t.get(c, [0] if c in "\u200b\u2060\u0304\n" else INCONNU)
        if len(a) == 5:
            q = (x + a[1], -a[4], x + a[3], -a[2])
            cadre = q if cadre is None else (min(cadre[0], q[0]), min(cadre[1], q[1]), max(cadre[2], q[2]), max(cadre[3], q[3]))
        x += a[0]
    return x / 1000, tuple(v / 1000 for v in cadre) if cadre else None


def _fois(a, b):
    return (a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
            a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5])


def _matrice(t: str):
    m = ID
    for nom, args in re.findall(r"(\w+)\(([^)]*)\)", t or ""):
        v = [float(x) for x in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?", args)]
        if nom == "translate":
            m = _fois(m, (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0))
        elif nom == "scale":
            m = _fois(m, (v[0], 0, 0, v[-1], 0, 0))
        elif nom == "matrix":
            m = _fois(m, tuple(v))
        elif nom == "rotate":
            a, (cx, cy) = math.radians(v[0]), (v[1:3] if len(v) == 3 else (0.0, 0.0))
            m = _fois(_fois(_fois(m, (1, 0, 0, 1, cx, cy)), (math.cos(a), math.sin(a), -math.sin(a), math.cos(a), 0, 0)), (1, 0, 0, 1, -cx, -cy))
    return m


def _boite(m, x0, y0, x1, y1):
    p = [(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    return min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)


def _longueur(x, corps: float, defaut: float) -> float:
    """« 12 », « 12px », « 70% », « .3em » → unités du dessin."""
    m = re.match(r"\s*(-?(?:\d+\.?\d*|\.\d+))\s*(%|em)?", x or "")
    return defaut if not m else float(m.group(1)) * {None: 1.0, "%": corps / 100, "em": corps}[m.group(2)]


def _propriete(e, cle):
    m = re.search(rf"(?:^|;)\s*{cle}\s*:\s*([^;]+)", e.get("style") or "")
    return m.group(1).strip() if m else e.get(cle)


def _graisse(x, defaut):
    return defaut if x is None else {"bold": 700, "normal": 400}.get(x) or _longueur(x, 0, defaut)


def _texte(e, h):
    """[(le texte d'une ligne, le cadre de son encre)] d'un <text> : ses tspan (indices, décalages, lignes : un « x » à eux)."""
    lignes = [[_longueur(e.get("x"), 0, 0.0), []]]
    dy = 0.0

    def bout(t, corps, graisse, barre):
        t = re.sub(r"\s+", " ", t or "")
        if t:
            lignes[-1][1].append((t, corps, graisse, dy, barre))

    def va(n, corps, graisse, barre=False):
        nonlocal dy
        bout(n.text, corps, graisse, barre)
        for c in n:
            f, g = _longueur(_propriete(c, "font-size"), corps, corps), _graisse(_propriete(c, "font-weight"), graisse)
            if c.get("x") is not None:
                lignes.append([_longueur(c.get("x"), 0, 0.0), []])
            dy += _longueur(c.get("dy"), f, 0.0)
            if c.get("dx"):
                lignes[-1][1].append(("", _longueur(c.get("dx"), f, 0.0), None, 0.0, False))
            avant, dy = dy, dy + (0.25 * f if _propriete(c, "baseline-shift") == "sub" else 0.0)
            va(c, f, g, barre or "overline" in (_propriete(c, "text-decoration") or ""))
            dy = avant if _propriete(c, "baseline-shift") == "sub" else dy
            bout(c.tail, corps, graisse, barre)
    va(e, h["corps"], h["graisse"])
    out, y = [], _longueur(e.get("y"), 0, 0.0) + (0.36 * h["corps"] if h["base"] in ("central", "middle") else 0.0)
    for x, bouts in lignes:
        if not "".join(b[0] for b in bouts).strip():
            continue
        bouts[0] = (bouts[0][0].lstrip(), *bouts[0][1:])
        bouts[-1] = (bouts[-1][0].rstrip(), *bouts[-1][1:])
        avance = sum(f if g is None else encre(t, g)[0] * f for t, f, g, _d, _b in bouts)
        px, cadre = {"end": x - avance, "middle": x - avance / 2}.get(h["ancre"], x), None
        for t, f, g, d, barre in bouts:
            if g is None:
                px += f
                continue
            a, q = encre(t, g)
            if q:
                q = (min(q[0], 0.0), -SURLIGNE, max(q[2], a), q[3]) if barre else q
                q = (px + q[0] * f, y + d + q[1] * f, px + q[2] * f, y + d + q[3] * f)
                cadre = q if cadre is None else (min(cadre[0], q[0]), min(cadre[1], q[1]), max(cadre[2], q[2]), max(cadre[3], q[3]))
            px += a * f
        if cadre:
            out.append(("".join(b[0] for b in bouts), cadre))
    return out


def _points(e):
    """Les points d'une ligne du dessin (une courbe de Bézier, un arc : ses bouts)."""
    if e.tag == "line":
        return [[tuple(_longueur(e.get(a), 0, 0.0) for a in ("x1", "y1")), tuple(_longueur(e.get(a), 0, 0.0) for a in ("x2", "y2"))]]
    if e.tag in ("polyline", "polygon"):
        v = [float(x) for x in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?", e.get("points") or "")]
        p = list(zip(v[::2], v[1::2]))
        return [p + p[:1] if e.tag == "polygon" else p]
    out, x, y = [], 0.0, 0.0
    for c, args in re.findall(r"([MLHVCSQTAZ])([^MLHVCSQTAZ]*)", e.get("d") or "", re.I):
        v, rel, c = [float(a) for a in re.findall(r"-?(?:\d+\.?\d*|\.\d+)", args)], c.islower(), c.upper()
        if c == "Z" and out:
            x, y = out[-1][0]
            out[-1].append((x, y))
            continue
        n = {"H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7}.get(c, 2)
        for i in range(0, len(v) - n + 1, n):
            a, (bx, by) = v[i:i + n], (x, y) if rel else (0.0, 0.0)
            x, y = (a[0] + bx, y) if c == "H" else (x, a[0] + by) if c == "V" else (a[-2] + bx, a[-1] + by)
            if c == "M" and i == 0:
                out.append([])
            if out:
                out[-1].append((x, y))
    return out


def _dedans(b, p, q) -> float:
    """La longueur du segment p–q dans la boîte ``b``."""
    t0, t1 = 0.0, 1.0
    for o, d, lo, hi in ((p[0], q[0] - p[0], b[0], b[2]), (p[1], q[1] - p[1], b[1], b[3])):
        if abs(d) < 1e-9:
            if not lo < o < hi:
                return 0.0
            continue
        u, v = sorted(((lo - o) / d, (hi - o) / d))
        t0, t1 = max(t0, u), min(t1, v)
    return max(0.0, t1 - t0) * math.hypot(q[0] - p[0], q[1] - p[1])


def relever(svg: str):
    """([(rang, texte, corps, cadre d'encre, droit, le <text>)], [(rang, cadre, nom de la forme)], [(rang, cadre, points, épaisseur)]), dans
    l'ordre où ils se peignent."""
    textes, formes, traits, rang = [], [], [], 0

    def va(e, m, h):
        nonlocal rang
        rang += 1
        if e.tag in MUETS or _propriete(e, "display") == "none" or _propriete(e, "visibility") == "hidden":
            return
        m = _fois(m, _matrice(e.get("transform"))) if e.get("transform") else m
        h = {"corps": _longueur(_propriete(e, "font-size"), h["corps"], h["corps"]), "graisse": _graisse(_propriete(e, "font-weight"), h["graisse"]),
             "ancre": _propriete(e, "text-anchor") or h["ancre"], "base": _propriete(e, "dominant-baseline") or h["base"],
             "fond": _propriete(e, "fill") or h["fond"], "opacite": h["opacite"] * _longueur(_propriete(e, "opacity"), 1, 1.0),
             "trait": _propriete(e, "stroke") or h["trait"], "ep": _longueur(_propriete(e, "stroke-width"), 0, h["ep"])}
        if e.tag == "text":
            for t, b in _texte(e, h):
                textes.append((rang, t, h["corps"] * math.hypot(m[0], m[1]), _boite(m, *b), abs(m[1]) < 1e-6 or abs(m[0]) < 1e-6, id(e)))
            return
        if h["fond"] not in ("none", "transparent") and not h["fond"].startswith("url") and h["opacite"] * _longueur(_propriete(e, "fill-opacity"), 1, 1.0) > 0.5:
            v = {a: _longueur(e.get(a), 0, 0.0) for a in ("x", "y", "width", "height", "cx", "cy", "r", "rx", "ry")}
            if e.tag == "rect":
                formes.append((rang, _boite(m, v["x"], v["y"], v["x"] + v["width"], v["y"] + v["height"]), "rectangle"))
            elif e.tag in ("circle", "ellipse"):                 # (le carré dans le disque : ce qu'il couvre à coup sûr)
                rx, ry = 0.7 * (v["r"] or v["rx"]), 0.7 * (v["r"] or v["ry"])
                formes.append((rang, _boite(m, v["cx"] - rx, v["cy"] - ry, v["cx"] + rx, v["cy"] + ry), "disque"))
        if e.tag in ("line", "polyline", "polygon", "path") and h["trait"] != "none" and h["opacite"] * _longueur(_propriete(e, "stroke-opacity"), 1, 1.0) > 0.5:
            ep = h["ep"] * math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) * (0.6 if (_propriete(e, "stroke-dasharray") or "none") != "none" else 1.0)
            for p in _points(e):
                p = [(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]) for x, y in p]
                if len(p) > 1:
                    traits.append((rang, (min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)), p, ep))
        for c in e:
            va(c, m, h)
    va(arbre(svg), ID, {"corps": 16.0, "graisse": 400.0, "ancre": "start", "base": "", "fond": "#000", "opacite": 1.0, "trait": "none", "ep": 1.0})
    return textes, formes, traits


def juger(svg: str, places, tolerance: float = TOLERANCE) -> list:
    """[« faute »] d'une composition (son ``<svg viewBox=…>``), à la plus serrée de ses ``places`` (largeur, hauteur en px)."""
    x0, y0, l, h = map(float, _CADRE.search(svg).groups())
    k = min(min(pl / l, ph / h) for pl, ph in places)
    textes, formes, traits = relever(svg)
    out = []
    for i, (rang, t, corps, a, droit, e) in enumerate(textes):
        d = max(x0 - a[0], a[2] - x0 - l, y0 - a[1], a[3] - y0 - h) * k
        if d > tolerance:
            out.append(f"« {t} » hors du dessin ({d:.1f} px)")
        if not droit:
            continue
        for _r, u, corps2, b, droit2, e2 in textes[i + 1:]:
            # (un texte doublé — son halo, puis lui — en est un seul)
            if not droit2 or e == e2 or (t == u and abs(a[0] - b[0]) < 0.1 * corps and abs(a[1] - b[1]) < 0.1 * corps):
                continue
            dx, dy = (min(a[2], b[2]) - max(a[0], b[0])) * k, (min(a[3], b[3]) - max(a[1], b[1])) * k
            em = min(corps, corps2) * k
            if dx > tolerance and dy > tolerance:
                out.append(f"« {t} » / « {u} » se touchent ({dx:.1f} × {dy:.1f} px)")
            elif dx > tolerance and dy > -DESSUS:
                out.append(f"« {t} » / « {u} » se touchent (l'un sur l'autre : {max(0.0, -dy):.1f} px)")
            elif dy > 0.25 * em and dx > -COTE_A_COTE * em:
                out.append(f"« {t} » / « {u} » se touchent (côte à côte : {max(0.0, -dx):.1f} px)")
        aire = (a[2] - a[0]) * (a[3] - a[1])
        for r, b, quoi in formes:
            dx, dy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if r > rang and dx > 0 and dy > 0 and dx * dy > COUVERT * aire:
                out.append(f"« {t} » couvert à {100 * dx * dy / aire:.0f} % par un {quoi}")
        sur = [(ep, sum(_dedans(a, p, q) for p, q in zip(pts, pts[1:]))) for r, b, pts, ep in traits
               if r > rang and b[0] < a[2] and b[2] > a[0] and b[1] < a[3] and b[3] > a[1]]
        encre_ = sum(ep * d for ep, d in sur)
        if encre_ > COUVERT * aire:
            out.append(f"« {t} » couvert à {min(100, 100 * encre_ / aire):.0f} % par un trait")
        elif any(ep * k >= TRAIT_VU and d > TRAVERSE * min(a[2] - a[0], a[3] - a[1]) for ep, d in sur):
            out.append(f"« {t} » traversé par un trait peint après lui")
    return out
