# -*- coding: utf-8 -*-
"""LE CROQUIS de la note PDF des soudures (spécification de l'écran § 17) : la SCÈNE (``scene.py``, commune à l'écran et à
la note) peinte à l'ÉCHELLE sur la toile ReportLab du kit ``ndc_pdf`` — le second peintre de la scène, le premier étant le
SVG de l'écran (``api_web/soudures_dessin.py``). Les deux lisent les mêmes objets et les mêmes textes (``scene.etiquettes``,
ici la vue « note » : l'assemblage ET les efforts sur un seul dessin) ; ``tests/test_soudures_scene.py`` les lie.

Ce qui est peint, vu depuis +z : les pièces (le support en fond, la pièce rapportée au trait), chaque cordon DÉPOSÉ (bande
de largeur a·√2 hors de la pièce, ses bouts non efficaces hachurés) et sa portion EFFICACE (pleine), les angles (⊘ passe
arrêtée, ● d'un trait), les cotes saisies, la ligne de charge, la charge en R (pointe pleine, valeur signée), G, le bras
coté, le moment en G, quelques flux q (chevrons ouverts, à l'échelle commune), le hors-plan (⊙/⊗, l'axe neutre), les points
critiques ◉ et TOUS leurs ex æquo, les doublons (portion commune hachurée), le repère. L'élévation d'une pièce posée et la
coupe de deux plats se posent à côté, dans leur encart.

Monochrome lisible : la charge a une pointe pleine, un flux un chevron ouvert ; un bout non efficace est hachuré ; ⊙/⊗
sont des symboles ; le texte dit le reste. Rien n'est calculé ici (R3) : les nombres sont ceux du moteur, placés par la
scène. Unités : la scène en mm (y vers le haut), la toile en points (pt).

La note A3 (NA4 4/7, gabarit des notes acier) le peint dans sa colonne grise, aussi grand que la colonne le permet :
``libre`` (l'échelle qui remplit le cadre, pas une échelle normalisée) et ``kt``, le facteur de TOUS ses textes (les
étiquettes de la scène, placées à cette taille, les noms, le repère, les marges des cotes), que la mise en page règle pour
que le plus petit (``PETIT`` × kt) s'imprime à 7 pt. Par défaut (kt = 1, échelle normalisée) le croquis est celui d'avant.

(Lot DH, K1.3 ; décision du bureau du 17/12/2026 : UNE règle de place libre, que chaque dessin importe sans la changer)
Ce que le croquis peint à une place FIXE — le repère (« x », « y », « z » et leurs flèches, ``_repere``), les noms des pièces (« âme »,
« platine », ``_noms_pieces``), les ⊙/⊗ du flux (``_symboles_hors_plan``) — est décrit UNE fois et sert deux fois : au
peintre, et à la scène qui place ses étiquettes en s'en tenant à l'écart lisible de la règle de place libre
(``mise_en_place`` : ``scene.etiquettes(..., fixes=...)``, ``rdm/placement.py``). Le nom de l'axe neutre est une
étiquette de la scène, posée à une place libre seulement ; sans place, la légende le nomme (``legende``). Avant, peint à
un bout de l'axe, il sortait du cadre (coupé ou invisible dans 106 notes) ; un taux couvrait « âme », « x » ou « z ».
"""
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ndc_pdf import fonts as FT
from ndc_pdf.kit import hx
from ndc_pdf.svg import largeur_texte
from rdm import placement as PL

from . import scene as SC

PT_PAR_MM = 72.0 / 25.4
# les échelles d'un croquis (1:n) : la plus grande de la série où tout tient
ECHELLES = (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 500)
TAILLE = 7.0                          # pt : le corps des étiquettes du croquis
F_ETIQ = TAILLE / SC.CORPS["critique"]  # une étiquette de la scène (corps de l'écran, px) → la note (pt)
# le plus petit texte du croquis : celui des étiquettes les plus petites de la scène (un nom, une pastille) — les noms des
# pièces, le repère, « axe neutre », les textes des encarts s'écrivent à cette taille (NA4 4/7 : 5,8 et 6 pt avant)
PETIT = F_ETIQ * SC.CORPS["nom"]
_INDICE = re.compile(r"(?<=[^\W\d_])_(?=[^\W_])")      # l'indice d'un symbole de la scène (« M_z ») : écrit en ligne
INK, MUT, GRIS_F = "#15181F", "#6E7480", "#EEF0F4"
CORDON, CORDON_C = "#B07A1E", "#FBF3E2"     # ocre : le cordon efficace (plein) ; ses bouts non efficaces (hachés)
ROUGE, TEAL, VIOLET, DOUBLON = "#9C3341", "#1D6F66", "#5B4A8A", "#B4293A"
POLICE, POLICE_G = "Carlito", "Carlito-Bold"


class Toile:
    """La transformation scène (mm) → page (pt) d'un croquis, et ses primitives (``d`` None : la géométrie seule,
    ``mise_en_place``)."""

    def __init__(self, d, s: float, cx_mm: float, cy_mm: float, cx: float, cy: float, kt: float = 1.0):
        self.d, self.c, self.s, self.kt = d, (d.c if d is not None else None), s, kt      # kt : le facteur de tous les textes
        self.cx_mm, self.cy_mm, self.cx, self.cy = cx_mm, cy_mm, cx, cy

    def P(self, p: Sequence[float]) -> Tuple[float, float]:
        return self.cx + (p[0] - self.cx_mm) * self.s, self.cy + (p[1] - self.cy_mm) * self.s

    def mm(self, p: Sequence[float]) -> Tuple[float, float]:
        """Le point de la page ``p`` (pt), en mm de la scène (l'inverse de ``P``)."""
        return self.cx_mm + (p[0] - self.cx) / self.s, self.cy_mm + (p[1] - self.cy) / self.s

    def trait(self, col: str, lw: float, tirets=None) -> None:
        self.c.setStrokeColor(hx(col))
        self.c.setLineWidth(lw)
        if tirets:
            self.c.setDash(list(tirets), 0)
        else:
            self.c.setDash()

    def ligne(self, a, b, col: str = INK, lw: float = 0.6, tirets=None, mm: bool = True) -> None:
        (x1, y1), (x2, y2) = (self.P(a), self.P(b)) if mm else (a, b)
        self.trait(col, lw, tirets)
        self.c.line(x1, y1, x2, y2)
        self.c.setDash()

    def chemin(self, pts: Sequence[Sequence[float]], ferme: bool = True, mm: bool = True):
        p = self.c.beginPath()
        for i, q in enumerate(pts):
            x, y = self.P(q) if mm else q
            (p.lineTo if i else p.moveTo)(x, y)
        if ferme:
            p.close()
        return p

    def poly(self, pts, fond: Optional[str] = None, col: Optional[str] = None, lw: float = 0.6, tirets=None, ferme: bool = True,
             mm: bool = True) -> None:
        if len(pts) < 2:
            return
        if fond:
            self.c.setFillColor(hx(fond))
        if col:
            self.trait(col, lw, tirets)
        self.c.drawPath(self.chemin(pts, ferme, mm), stroke=1 if col else 0, fill=1 if fond else 0)
        self.c.setDash()

    def hachures(self, pts, col: str, pas: float = 2.2, lw: float = 0.45, angle: float = 45.0) -> None:
        """Des hachures dans le polygone ``pts`` (mm) : des droites parallèles découpées par le polygone (clip)."""
        if len(pts) < 3:
            return
        xs = [self.P(q) for q in pts]
        x1, y1 = min(x for x, _ in xs), min(y for _, y in xs)
        x2, y2 = max(x for x, _ in xs), max(y for _, y in xs)
        c = self.c
        c.saveState()
        c.clipPath(self.chemin(pts), stroke=0, fill=0)
        self.trait(col, lw)
        a = math.radians(angle)
        u = (math.cos(a), math.sin(a))
        n = (-u[1], u[0])
        diag = math.hypot(x2 - x1, y2 - y1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        k = -diag / 2
        while k <= diag / 2:
            ox, oy = mx + n[0] * k, my + n[1] * k
            c.line(ox - u[0] * diag, oy - u[1] * diag, ox + u[0] * diag, oy + u[1] * diag)
            k += pas
        c.restoreState()

    def cercle(self, p, r_pt: float, fond: Optional[str] = None, col: Optional[str] = None, lw: float = 0.6, mm: bool = True) -> None:
        x, y = self.P(p) if mm else p
        if fond:
            self.c.setFillColor(hx(fond))
        if col:
            self.trait(col, lw)
        self.c.circle(x, y, r_pt, stroke=1 if col else 0, fill=1 if fond else 0)

    def fleche(self, a, b, col: str, lw: float = 1.0, tete: float = 4.6, pleine: bool = True, tirets=None, mm: bool = True) -> None:
        """Une flèche de a vers b : pointe PLEINE (une charge) ou chevron OUVERT (un flux), lisibles en noir et blanc."""
        (x1, y1), (x2, y2) = (self.P(a), self.P(b)) if mm else (a, b)
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 0.6:
            return
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = min(tete, L * 0.6)
        g = (x2 - ux * t - uy * t * 0.42, y2 - uy * t + ux * t * 0.42)
        dr = (x2 - ux * t + uy * t * 0.42, y2 - uy * t - ux * t * 0.42)
        self.trait(col, lw, tirets)
        if pleine:
            self.c.line(x1, y1, x2 - ux * t * 0.8, y2 - uy * t * 0.8)
            self.c.setDash()
            self.poly([g, (x2, y2), dr], fond=col, mm=False)
        else:
            self.c.line(x1, y1, x2, y2)
            self.c.setDash()
            self.trait(col, lw)
            self.c.line(g[0], g[1], x2, y2)
            self.c.line(dr[0], dr[1], x2, y2)

    def texte(self, p, txt: str, taille: float, col: str = INK, gras: bool = False, align: str = "center", mm: bool = True) -> None:
        """Un texte de ``taille`` pt (× ``kt``) ; une étiquette de la scène passe par ``etiquette``, déjà à sa taille."""
        x, y = self.P(p) if mm else p
        self._texte(x, y, txt, taille * self.kt, col, gras, align)

    def _texte(self, x: float, y: float, txt: str, taille: float, col: str, gras: bool, align: str) -> None:
        self.d.t(x, y - taille * 0.34, txt, POLICE_G if gras else POLICE, taille, col, align)

    def etiquette(self, lab: Dict, col: str = INK, gras: bool = False, fond: Optional[str] = "#FFFFFF", bord: Optional[str] = None) -> None:
        """Une étiquette placée par la scène : son fond (blanc, sous le texte : lisible sur une hachure), son texte — un
        indice de la scène écrit en ligne (« M_z » → « Mz », comme les formules de la note ; l'écran le met en indice)."""
        taille = lab["corps"] * F_ETIQ * self.kt
        x, y = self.P((lab["x"], lab["y"]))
        texte = _INDICE.sub("", lab["texte"])
        w = self.d.w(texte, POLICE_G if gras else POLICE, taille) + 3.0
        h = taille + 2.4
        if fond or bord:
            if fond:
                self.c.setFillColor(hx(fond))
            if bord:
                self.trait(bord, 0.4)
            self.c.roundRect(x - w / 2, y - h / 2, w, h, 1.2, stroke=1 if bord else 0, fill=1 if fond else 0)
        self._texte(x, y, texte, taille, col, gras, "center")


def echelle(e: Sequence[float], w: float, h: float, marges: Dict[str, float]) -> Tuple[float, int]:
    """(s pt/mm, n) : la plus grande échelle normalisée 1:n de ``ECHELLES`` où l'étendue ``e`` (mm) tient dans w × h moins les
    marges (pt) ; au-delà de la série, l'échelle qui tient, arrondie au-dessous."""
    bw, bh = max(e[2] - e[0], 1.0), max(e[3] - e[1], 1.0)
    s_max = min((w - marges["l"] - marges["r"]) / bw, (h - marges["t"] - marges["b"]) / bh)
    for n in ECHELLES:
        if PT_PAR_MM / n <= s_max:
            return PT_PAR_MM / n, n
    n = math.ceil(PT_PAR_MM / max(s_max, 1e-9))
    return PT_PAR_MM / n, n


# ------------------------------------------------------------------ le croquis
MARGES = {"l": 26.0, "r": 30.0, "t": 34.0, "b": 34.0}      # pt : la place des cotes et des étiquettes autour de l'étendue


def marges(kt: float = 1.0) -> Dict[str, float]:
    """La place des cotes et des étiquettes autour de l'étendue, pour des textes au facteur ``kt``."""
    return {k: v * kt for k, v in MARGES.items()}


def hauteur_libre(sc: Dict, w: float, kt: float = 1.0) -> float:
    """La hauteur (pt) du croquis de largeur ``w`` peint à l'échelle LIBRE (celle qui remplit la largeur) et aux textes
    ``kt`` : l'étendue à cette échelle, marges comprises (la note A3)."""
    e = sc.get("etendue")
    if not e:
        return 110.0 * kt
    m = marges(kt)
    s = (w - m["l"] - m["r"]) / max(e[2] - e[0], 1.0)
    return max(e[3] - e[1], 1.0) * s + m["t"] + m["b"]


def hauteur(sc: Dict, w: float, h_max: float, h_min: float = 110.0) -> float:
    """La hauteur (pt) qu'il faut au croquis de largeur ``w`` : celle de l'étendue à son échelle, marges comprises — le
    croquis ne prend pas plus de place qu'il n'en a besoin (la place qu'il laisse va au tableau des cordons)."""
    e = sc.get("etendue")
    if not e:
        return h_min
    s, _n = echelle(e, w, h_max, MARGES)
    return min(h_max, max(h_min, (e[3] - e[1]) * s + MARGES["t"] + MARGES["b"]))


def calcule(sc: Dict) -> bool:
    """Le cas est-il calculé (G, ses efforts, ses flux et ses points critiques se dessinent) ?"""
    return sc["G"] is not None and sc.get("statut") in ("conforme", "non_conforme", "a_verifier")


def largeur(texte: str, taille: float, gras: bool = False) -> float:
    """La largeur d'un texte du croquis dans SA police (Carlito, ``ndc_pdf.svg.largeur_texte``), dans l'unité de
    ``taille`` : la mesure que le croquis donne à la règle de place libre pour ce qu'il peint à une place fixe."""
    FT.register_all()
    return largeur_texte(texte, taille, gras)


def _rect_mm(T: Toile, x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float, float]:
    """Un rectangle de la page (pt), en mm de la scène."""
    a, b = T.mm((x0, y0)), T.mm((x1, y1))
    return a[0], a[1], b[0], b[1]


def _encre(T: Toile, p: Sequence[float], texte: str, taille: float, ancre: str, gras: bool = False) -> Tuple[float, float, float, float]:
    """La boîte d'encre (mm) d'un texte que ``Toile.texte`` écrit au point ``p`` de la page (pt), ``taille`` pt, ancré
    « center », « left » ou « right » : sa ligne de base 0,34 corps sous ``p`` (``Toile._texte``), sa hauteur celle de la
    règle de place libre (``rdm.placement`` : ASCENDANTE au-dessus, DESCENDANTE dessous), sa largeur Carlito."""
    w = largeur(texte, taille, gras)
    x0 = p[0] - w / 2 if ancre == "center" else (p[0] if ancre == "left" else p[0] - w)
    yb = p[1] - taille * 0.34
    return _rect_mm(T, x0, yb - PL.DESCENDANTE * taille, x0 + w, yb + PL.ASCENDANTE * taille)


def _places_fixes(T: Toile, sc: Dict, x: float, y: float, cadre, calc: bool) -> List[Tuple[Tuple[float, float, float, float], float, str]]:
    """Ce que le croquis peint à une place FIXE, que la scène évite (``scene.etiquettes(..., fixes=...)``, lot DH, K1.3) :
    [((x0, y0, x1, y1) mm, taille mm, texte)] — les noms des pièces et ceux du repère (leur encre), les flèches et le ⊙ du
    repère, les ⊙/⊗ du flux (des symboles sans texte, taille 0). Les mêmes fonctions les peignent (``_pieces``,
    ``_axes``, ``_flux``) : une place, une source."""
    t = PETIT * T.kt
    out = []
    for nom, p, ancre in _noms_pieces(T, sc, cadre):
        if nom:
            out.append((_encre(T, T.P(p), nom, t, ancre), t / T.s, nom))
    rp = _repere(sc, x, y, T.kt)
    for nom, p, ancre in rp["textes"]:
        out.append((_encre(T, p, nom, t, ancre, gras=True), t / T.s, nom))
    dt = 3.0 * 0.42 + 0.3                               # (la demi-largeur d'une pointe de flèche du repère, son trait)
    for (ax, ay), (bx, by) in rp["fleches"]:
        out.append((_rect_mm(T, min(ax, bx) - dt, min(ay, by) - dt, max(ax, bx) + dt, max(ay, by) + dt), 0.0, ""))
    (cx, cy), r = rp["rond"]
    out.append((_rect_mm(T, cx - r - 0.3, cy - r - 0.3, cx + r + 0.3, cy + r + 0.3), 0.0, ""))
    if calc:
        for P, rz, _sort in _symboles_hors_plan(sc):
            px, py = T.P(P)
            out.append((_rect_mm(T, px - rz - 0.3, py - rz - 0.3, px + rz + 0.3, py + rz + 0.3), 0.0, ""))
    return out


def mise_en_place(sc: Dict, x: float, y: float, w: float, h: float, kt: float = 1.0, libre: bool = False) -> Optional[Dict]:
    """La GÉOMÉTRIE du croquis, sans rien peindre : l'échelle, la toile, le cadre, les places fixes et les étiquettes que
    la scène place en les évitant (vue « note »). ``peindre`` la peint ; la note la demande d'abord (``note_a3_vues``) pour
    savoir si sa légende doit nommer l'axe neutre. None : rien à dessiner."""
    e = sc.get("etendue")
    if not e:
        return None
    mg = marges(kt)
    if libre:
        s, n = min((w - mg["l"] - mg["r"]) / max(e[2] - e[0], 1.0), (h - mg["t"] - mg["b"]) / max(e[3] - e[1], 1.0)), None
    else:
        s, n = echelle(e, w, h, mg)
    T = Toile(None, s, (e[0] + e[2]) / 2, (e[1] + e[3]) / 2, x + (w + mg["l"] - mg["r"]) / 2, y + (h + mg["b"] - mg["t"]) / 2, kt)
    k = 1.0 / s                                             # mm par pt
    cadre = [T.cx_mm - (T.cx - x - 2) * k, T.cy_mm - (T.cy - y - 2) * k, T.cx_mm + (x + w - T.cx - 2) * k, T.cy_mm + (y + h - T.cy - 2) * k]
    calc = calcule(sc)
    fixes = _places_fixes(T, sc, x, y, cadre, calc)
    labs = SC.etiquettes(sc, "note", k * F_ETIQ * kt, cadre, fixes=fixes, pt=s)
    return {"s": s, "echelle": n, "toile": (T.cx_mm, T.cy_mm, T.cx, T.cy, kt), "cadre": cadre, "fixes": fixes, "etiquettes": labs,
            "calcule": calc, "rect": (x, y, w, h), "legende": legende(sc, calc, labs)}


def peindre(d, sc: Dict, x: float, y: float, w: float, h: float, kt: float = 1.0, libre: bool = False, taux: bool = True,
            place: Optional[Dict] = None) -> Dict:
    """Peint le croquis de la scène ``sc`` dans le rectangle (x, y, w, h) de la page (pt, origine en bas à gauche) ; ``kt``
    : le facteur de tous les textes ; ``libre`` : l'échelle qui remplit le cadre (la note A3), sinon la plus grande échelle
    normalisée qui tient ; ``taux`` faux (la note sans les taux) : les points critiques restent marqués ◉, sans leur taux ;
    ``place`` : la ``mise_en_place`` de CE rectangle, déjà faite (sinon, elle se fait ici).
    Rend {"echelle": n (1:n, None à l'échelle libre), "etiquettes": celles de la scène, "s": pt par mm, "legende": les
    symboles dessinés}."""
    place = place or mise_en_place(sc, x, y, w, h, kt, libre)
    if place is None:
        return {"echelle": None, "etiquettes": [], "s": None, "legende": set()}
    s, n, cadre, labs, calc = place["s"], place["echelle"], place["cadre"], place["etiquettes"], place["calcule"]
    T = Toile(d, s, *place["toile"])
    par = {lab["cle"]: lab for lab in labs if taux or not lab["cle"].startswith("critique:")}
    T.c.saveState()
    pp = T.c.beginPath()
    pp.rect(x, y, w, h)
    T.c.clipPath(pp, stroke=0, fill=0)
    _pieces(T, sc, cadre)
    _cordons(T, sc)
    _doublons(T, sc)
    _angles(T, sc)
    _cotes(T, sc, par)
    if calc:
        _ligne_de_charge(T, sc, cadre)
        _bras(T, sc, par)
        _flux(T, sc)
        _hors_plan(T, sc, cadre, par)
        _g(T, sc, par)
        _moment_G(T, sc, par)
    if sc["sorte"] in ("tube", "profil"):
        _charge_tube(T, sc, par)
    else:
        _charge(T, sc, par)
    if calc:
        _critiques(T, sc, par)
    for lab in labs:
        if lab["cle"] == "profil":
            # (07/12/2026) sur le fond de la platine, la couleur de la platine sous le nom : l'axe neutre ne le barre plus
            # (« CHS 8|8,9×4 » sur la première épreuve du montant)
            T.etiquette(lab, MUT, fond=GRIS_F if _sur_support(sc, lab) else "#FFFFFF")
        elif lab["cle"].startswith("doublon:"):
            T.etiquette(lab, DOUBLON, True)
        elif lab["cle"].startswith("morceau:"):
            T.etiquette(lab, MUT, bord="#C7CED8")
    _axes(T, sc, x, y)
    T.c.restoreState()
    return {"echelle": n, "etiquettes": labs, "s": s, "legende": place["legende"]}


def _sur_support(sc: Dict, lab: Dict) -> bool:
    """L'étiquette est-elle posée sur la platine (ou la paroi) dessinée en fond ?"""
    for pc in sc["pieces"]:
        if pc["sorte"] == "carre":
            x1, y1, x2, y2 = pc["boite"]
            if x1 <= lab["x"] <= x2 and y1 <= lab["y"] <= y2:
                return True
    return False


def legende(sc: Dict, calc: bool, labs: Optional[Sequence[Dict]] = None) -> set:
    """Les symboles que ce croquis dessine : la légende ne nomme qu'eux (pas de texte inutile). ``labs`` : les étiquettes
    placées (``mise_en_place``) — (lot DH, K1.3) l'axe neutre dessiné dont le nom n'a pas trouvé de place libre sur le
    dessin est nommé par la légende (« axe ») ; (étape 4, reliquat 32) de même G et le bras (« g », « bras ») ; sans
    ``labs`` (la hauteur prévue d'une vue), leurs noms sont supposés posés."""
    out = set()
    if sc["cordons"]:
        out.add("efficace")
        if any(_a_des_bouts(c) for c in sc["cordons"]):
            out.add("bout")
    if any(not a["continu"] for a in sc["angles"]):
        out.add("arret")
    if any(a["continu"] for a in sc["angles"]):
        out.add("continu")
    if calc and sc["critiques"]:
        out.add("critique")
    ch = sc.get("charge") or {}
    if ch and not ch.get("vide") and (ch.get("composantes") or ch.get("plan")):
        out.add("charge")
    if calc and sc["stations"]:
        out.add("flux")
        if any(abs(st["q"][2]) > 1e-9 for st in sc["stations"]):
            out.add("horsplan")
    hp = sc.get("hors_plan") or {}
    if calc and hp.get("axe_neutre") and labs is not None and not any(lab["cle"] == "axe:neutre" for lab in labs):
        out.add("axe")
    # (lot DH, étape 4, P8 — reliquat 32) G et le bras sans place libre sur le dessin : la légende les nomme
    if calc and labs is not None:
        if sc.get("G") is not None and not any(lab["cle"] == "g" for lab in labs):
            out.add("g")
        if sc.get("bras") and not any(lab["cle"] == "bras" for lab in labs):
            out.add("bras")
    if sc["cotes"]:
        out.add("cotes")
    if sc["doublons"]:
        out.add("doublon")
    return out


def _a_des_bouts(c: Dict) -> bool:
    """Un cordon dont la portion efficace est plus courte que la bande déposée (des bouts non efficaces hachurés)."""
    def long(g):
        if g["type"] == "segment":
            return math.hypot(g["p2"][0] - g["p1"][0], g["p2"][1] - g["p1"][1])
        return abs(g["r"] * math.radians(g["balayage"]))
    return sum(long(g) for g in c["efficaces"]) < long(c["geo"]) - 1e-6


def _fond(sc: Dict, pc: Dict, cadre, s: float) -> Optional[Tuple[float, float, float, float]]:
    """Le rectangle (mm) d'une pièce peinte en fond, rogné au cadre — « fond » : la boîte du plat élargie de 18 pt ;
    « carre » : sa boîte ; None : pas un fond (ou rien à peindre)."""
    if pc["sorte"] == "fond":
        plat = next((q for q in sc["pieces"] if q["cle"] == "plat"), None)
        if not plat or not plat.get("points"):
            return None
        bx = SC.boite(plat["points"])
        m = 18.0 / s
        return max(bx[0] - m, cadre[0]), max(bx[1] - m, cadre[1]), min(bx[2] + m, cadre[2]), min(bx[3] + m, cadre[3])
    if pc["sorte"] == "carre":
        x1, y1, x2, y2 = pc["boite"]
        return max(x1, cadre[0]), max(y1, cadre[1]), min(x2, cadre[2]), min(y2, cadre[3])
    return None


def _nom_piece(T: Toile, sc: Dict, pc: Dict, cadre) -> Optional[Tuple[str, Tuple[float, float], str]]:
    """Le nom d'une pièce, à sa place FIXE : (nom, point (mm), ancre) — un support en haut à gauche de son fond, deux plats
    (« plat ×2 ») en haut au milieu ; None : la pièce ne s'écrit pas (un plat seul : la phrase le dit)."""
    f = _fond(sc, pc, cadre, T.s)
    if f is not None:
        return pc["nom"], (f[0] + 3.0 / T.s, f[3] - 6.0 * T.kt / T.s), "left"
    if pc["sorte"] == "polygone" and pc.get("points") and pc["cle"] == "plat" and pc.get("nom") != "plat":
        bx = SC.boite(pc["points"])
        return pc["nom"], ((bx[0] + bx[2]) / 2, bx[3] - 7.0 * T.kt / T.s), "center"
    return None


def _noms_pieces(T: Toile, sc: Dict, cadre) -> List[Tuple[str, Tuple[float, float], str]]:
    """Les noms des pièces que ``_pieces`` peint, à leur place fixe : ce que la scène évite (``_places_fixes``)."""
    return [n for n in (_nom_piece(T, sc, pc, cadre) for pc in sc["pieces"]) if n is not None]


def _pieces(T: Toile, sc: Dict, cadre) -> None:
    for pc in sc["pieces"]:
        f = _fond(sc, pc, cadre, T.s)
        if pc["sorte"] in ("fond", "carre"):
            if f is None:
                continue
            T.poly([(f[0], f[1]), (f[2], f[1]), (f[2], f[3]), (f[0], f[3])], fond=GRIS_F)
        elif pc["sorte"] == "polygone" and pc.get("points"):
            T.poly(pc["points"], fond="#FFFFFF", col=INK, lw=0.8)
        nom = _nom_piece(T, sc, pc, cadre)
        if nom:
            T.texte(nom[1], nom[0], PETIT, MUT, align=nom[2])
        if pc["sorte"] == "anneau":
            r, ri = pc["r_ext"], pc["r_int"]
            T.cercle(pc["c"], r * T.s, fond="#D9DDE4", col=INK, lw=0.8)
            T.cercle(pc["c"], ri * T.s, fond="#FFFFFF", col=INK, lw=0.8)


def _cordons(T: Toile, sc: Dict) -> None:
    """Chaque cordon : la bande DÉPOSÉE (ses bouts non efficaces hachurés), puis ses portions EFFICACES, pleines."""
    for c in sc["cordons"]:
        larg = max(c["a"] * SC.RACINE2, 2.4 / T.s)
        bande = SC.bande(c["geo"], c["cote"], larg)
        T.poly(bande, fond=CORDON_C)
        T.hachures(bande, CORDON, pas=1.8, lw=0.4)
        for e_ in c["efficaces"]:
            T.poly(SC.bande(e_, c["cote"], larg), fond=CORDON)
        T.poly(bande, col=CORDON, lw=0.4)


def _doublons(T: Toile, sc: Dict) -> None:
    for dbl in sc["doublons"]:
        for po in dbl["portions"]:
            b = SC.bande(po, 1, max(4.0 / T.s, 1e-6))
            T.poly(b, fond="#FFFFFF", col=DOUBLON, lw=0.8)
            T.hachures(b, DOUBLON, pas=1.6, lw=0.6)


def _angles(T: Toile, sc: Dict) -> None:
    for a in sc["angles"]:
        P = a["point"]
        if a["continu"]:
            T.cercle(P, 1.9, fond=INK)
        else:
            T.cercle(P, 2.8, fond="#FFFFFF", col=INK, lw=0.6)
            x, y = T.P(P)
            T.ligne((x - 2.1, y - 2.1), (x + 2.1, y + 2.1), INK, 0.6, mm=False)


def _cotes(T: Toile, sc: Dict, par: Dict) -> None:
    for c in sc["cotes"]:
        lab = par.get(f"cote:{c['cle']}")
        if not lab:
            continue
        nrm = c["normale"]
        if abs(nrm[0]) > 0.5:
            dd = lab["x"] - c["p1"][0]
            a, b = (c["p1"][0] + dd, c["p1"][1]), (c["p2"][0] + dd, c["p2"][1])
        else:
            dd = lab["y"] - c["p1"][1]
            a, b = (c["p1"][0], c["p1"][1] + dd), (c["p2"][0], c["p2"][1] + dd)
        k = 1.0 / T.s
        for q, qq in ((c["p1"], a), (c["p2"], b)):
            T.ligne((q[0] + nrm[0] * 2 * k, q[1] + nrm[1] * 2 * k), (qq[0] + nrm[0] * 2.5 * k, qq[1] + nrm[1] * 2.5 * k), MUT, 0.35)
        T.ligne(a, b, INK, 0.45)
        ux, uy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(ux, uy) or 1.0
        ux, uy = ux / ln, uy / ln
        for q in (a, b):                    # les traits obliques des bouts de cote
            T.ligne((q[0] - (ux + uy) * 2 * k, q[1] - (uy - ux) * 2 * k), (q[0] + (ux + uy) * 2 * k, q[1] + (uy - ux) * 2 * k), INK, 0.7)
        T.etiquette(lab, INK)


def _ligne_de_charge(T: Toile, sc: Dict, cadre) -> None:
    lc = sc.get("ligne_charge")
    ch = sc.get("charge") or {}
    if not lc or ch.get("en_G") or sc["sorte"] not in ("plat", "libre", "gabarit"):
        return
    R, dr = lc["point"], lc["direction"]
    e = sc["etendue"]
    ext = 0.75 * max(e[2] - e[0], e[3] - e[1])          # (d'un bord à l'autre du dessin, pas de la colonne)
    T.ligne((R[0] - dr[0] * ext, R[1] - dr[1] * ext), (R[0] + dr[0] * ext, R[1] + dr[1] * ext), ROUGE, 0.45, (6, 2, 1.2, 2))


def _bras(T: Toile, sc: Dict, par: Dict) -> None:
    b, lab = sc.get("bras"), par.get("bras")
    if not b or not lab:
        return
    vv, off = lab["vv"], lab["decalage"]
    Hh, Gp = b["pied"], b["G"]
    a_, b_ = (Hh[0] + vv[0] * off, Hh[1] + vv[1] * off), (Gp[0] + vv[0] * off, Gp[1] + vv[1] * off)
    T.ligne(Hh, a_, VIOLET, 0.35)
    T.ligne(Gp, b_, VIOLET, 0.35)
    mil = ((a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2)
    T.fleche(mil, a_, VIOLET, 0.5, 3.2)
    T.fleche(mil, b_, VIOLET, 0.5, 3.2)
    T.etiquette(lab, VIOLET)


def _symbole(st: Dict, qmax: float) -> Optional[Tuple[float, bool]]:
    """Le symbole hors plan d'une station : (rayon en pt, sort) — ⊙ (vers l'observateur) ou ⊗, son diamètre proportionnel
    à q_n ; None sous 3 % du plus grand flux."""
    q = st["q"]
    if abs(q[2]) > qmax * 0.03:
        return 1.4 + 3.2 * abs(q[2]) / qmax, q[2] > 0
    return None


def _symboles_hors_plan(sc: Dict) -> List[Tuple[Sequence[float], float, bool]]:
    """Les ⊙/⊗ du flux : [(point (mm), rayon (pt), sort)] — ``_flux`` les peint, la scène les évite (``_places_fixes``)."""
    qmax = max([st["q_n"] for st in sc["stations"]] + [1e-9])
    return [(st["point"],) + sy for st, sy in ((st, _symbole(st, qmax)) for st in sc["stations"]) if sy is not None]


def _flux(T: Toile, sc: Dict) -> None:
    """Les flux q aux stations du moteur (jamais une flèche inventée) : un chevron ouvert, à l'échelle commune ; le hors-plan
    en ⊙ (vers l'observateur) ou ⊗, son diamètre proportionnel à q_n (``_symbole``)."""
    lq = sc.get("longueur_q") or 0.0
    qmax = max([st["q_n"] for st in sc["stations"]] + [1e-9])
    for st in sc["stations"]:
        P, q = st["point"], st["q"]
        if math.hypot(q[0], q[1]) * lq * T.s >= 2.0:
            T.fleche(P, (P[0] + q[0] * lq, P[1] + q[1] * lq), TEAL, 0.7, 3.4, pleine=False)
        sy = _symbole(st, qmax)
        if sy is not None:
            rz, sort = sy
            T.cercle(P, rz, fond="#FFFFFF", col=TEAL, lw=0.6)
            if sort:
                T.cercle(P, max(0.6, rz * 0.3), fond=TEAL)
            else:
                x, y = T.P(P)
                r = rz * 0.68
                T.ligne((x - r, y - r), (x + r, y + r), TEAL, 0.6, mm=False)
                T.ligne((x - r, y + r), (x + r, y - r), TEAL, 0.6, mm=False)


def _hors_plan(T: Toile, sc: Dict, cadre, par: Dict) -> None:
    """L'axe neutre d'une flexion hors plan, en trait mixte ; son nom, une étiquette de la scène (lot DH, K1.3) posée à une
    place LIBRE dans le cadre — sans place, la légende le nomme (``legende``). (Avant, peint à un bout de l'axe prolongé, il
    sortait du cadre, coupé, ou passait sous un taux.)"""
    hp = sc.get("hors_plan")
    if not hp or not hp.get("axe_neutre"):
        return
    p1, p2 = hp["axe_neutre"]
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    ln = math.hypot(dx, dy) or 1.0
    ext = 0.35 * max(cadre[2] - cadre[0], cadre[3] - cadre[1])
    a = (p1[0] - dx / ln * ext * 0.2, p1[1] - dy / ln * ext * 0.2)
    b = (p2[0] + dx / ln * ext * 0.2, p2[1] + dy / ln * ext * 0.2)
    T.ligne(a, b, VIOLET, 0.5, (6, 2, 1.2, 2))
    lab = par.get("axe:neutre")
    if lab:
        T.etiquette(lab, VIOLET)


def _g(T: Toile, sc: Dict, par: Dict) -> None:
    G = sc["G"]
    T.cercle(G, 3.0, fond="#FFFFFF", col=INK, lw=0.6)
    x, y = T.P(G)
    T.ligne((x - 4.6, y), (x + 4.6, y), INK, 0.6, mm=False)
    T.ligne((x, y - 4.6), (x, y + 4.6), INK, 0.6, mm=False)
    if par.get("g"):
        _renvoi(T, G, par["g"], 5.0)
        T.etiquette(par["g"], INK, True)


def _moment_G(T: Toile, sc: Dict, par: Dict) -> None:
    MG, lab = sc.get("moment_G"), par.get("mg")
    if not MG or abs(MG[2]) <= 1.0 or not lab:
        return
    G = sc["G"]
    x, y = T.P(G)
    rr = 9.5
    a1, a2 = math.radians(200), math.radians(500)
    pts = [(x + rr * math.cos(a1 + (a2 - a1) * i / 30), y + rr * math.sin(a1 + (a2 - a1) * i / 30)) for i in range(31)]
    if MG[2] < 0:
        pts.reverse()
    T.poly(pts[:-2], col=ROUGE, lw=0.9, ferme=False, mm=False)
    T.fleche(pts[-3], pts[-1], ROUGE, 0.9, 3.6, mm=False)
    _renvoi(T, G, lab, rr + 1.0, ROUGE)
    T.etiquette(lab, ROUGE, True)


def _renvoi(T: Toile, ancre, lab: Dict, r0: float, col: str = INK) -> None:
    """Un trait de renvoi de l'objet à son étiquette quand la scène a dû la poser loin (plus de 14 pt) : du bord du symbole
    (``r0`` pt autour de l'ancre) au bord le plus proche de l'étiquette."""
    ax, ay = T.P(ancre)
    lx, ly = T.P((lab["x"], lab["y"]))
    taille = lab["corps"] * F_ETIQ * T.kt
    w = T.d.w(lab["texte"], POLICE_G, taille) / 2 + 2.0
    h = taille / 2 + 1.5
    bx, by = min(max(ax, lx - w), lx + w), min(max(ay, ly - h), ly + h)
    dist = math.hypot(bx - ax, by - ay)
    if dist <= 14.0 + r0:
        return
    ux, uy = (bx - ax) / dist, (by - ay) / dist
    T.ligne((ax + ux * r0, ay + uy * r0), (bx, by), col, 0.35, mm=False)


def _charge(T: Toile, sc: Dict, par: Dict) -> None:
    """La charge d'une pièce plane : R, ses flèches signées (pointe pleine), ⊙/⊗ pour N, l'arc d'un moment ; les textes aux
    places que la scène leur a données (« charge:… »)."""
    ch = sc.get("charge")
    if not ch:
        return
    R = ch["R"]
    lg = SC.LONGUEUR_CHARGE * F_ETIQ * T.kt / T.s
    comps = {c["cle"]: c for c in ch["composantes"]}
    if not ch["vide"]:
        plan = ch.get("plan") or [0.0, 0.0]
        if comps.get("Vy") or comps.get("Vx"):
            if comps.get("Vy"):
                s_ = 1.0 if comps["Vy"]["valeur"] > 0 else -1.0
                T.fleche(R, (R[0], R[1] + s_ * lg), ROUGE, 1.3, 5.2)
            if comps.get("Vx"):
                s_ = 1.0 if comps["Vx"]["valeur"] > 0 else -1.0
                T.fleche(R, (R[0] + s_ * lg, R[1]), ROUGE, 1.3, 5.2)
        elif math.hypot(plan[0], plan[1]) > 1e-9:            # un gabarit : la force dans le plan du joint
            nF = math.hypot(plan[0], plan[1])
            T.fleche(R, (R[0] + plan[0] / nF * lg, R[1] + plan[1] / nF * lg), ROUGE, 1.3, 5.2)
        hors = comps["N"]["valeur"] if comps.get("N") and sc["sorte"] != "gabarit" else (ch.get("hors") or 0.0)
        if abs(hors) > 1e-9:
            T.cercle(R, 3.6, fond="#FFFFFF", col=ROUGE, lw=0.9)
            if hors > 0:
                T.cercle(R, 1.1, fond=ROUGE)
            else:
                x, y = T.P(R)
                T.ligne((x - 2.4, y - 2.4), (x + 2.4, y + 2.4), ROUGE, 0.8, mm=False)
                T.ligne((x - 2.4, y + 2.4), (x + 2.4, y - 2.4), ROUGE, 0.8, mm=False)
        if comps.get("Mz"):
            x, y = T.P(R)
            rr = 8.0
            pts = [(x + rr * math.cos(math.radians(a)), y + rr * math.sin(math.radians(a))) for a in range(120, 421, 10)]
            if comps["Mz"]["valeur"] < 0:
                pts.reverse()
            T.poly(pts[:-1], col=ROUGE, lw=0.9, ferme=False, mm=False)
            T.fleche(pts[-2], pts[-1], ROUGE, 0.9, 3.4, mm=False)
    T.cercle(R, 1.9, fond="#FFFFFF", col=ROUGE, lw=0.9)
    for cle, lab in par.items():
        if cle.startswith("charge:"):
            T.etiquette(lab, ROUGE, cle != "charge:R", fond=None if cle == "charge:R" else "#FFFFFF")


def _charge_tube(T: Toile, sc: Dict, par: Dict) -> None:
    """La charge d'un montant, vue de dessus : la force dans le plan du joint en tirets (elle est à sa hauteur), ⊙/⊗ le long
    de l'axe ; son texte à la place de la scène."""
    ch = sc.get("charge")
    if not ch or ch["vide"]:
        return
    F = ch.get("plan") or [0.0, 0.0]
    nF = math.hypot(F[0], F[1])
    if nF > 1e-9:
        lg = 30.0 / T.s
        d_ = (F[0] / nF, F[1] / nF)
        T.fleche((-d_[0] * lg / 2, -d_[1] * lg / 2), (d_[0] * lg / 2, d_[1] * lg / 2), ROUGE, 1.2, 5.0, tirets=(3, 1.6))
    elif abs(ch.get("hors") or 0.0) > 1e-9:
        T.cercle((0.0, 0.0), 3.6, fond="#FFFFFF", col=ROUGE, lw=0.9)
        if ch["hors"] > 0:
            T.cercle((0.0, 0.0), 1.1, fond=ROUGE)
        else:
            x, y = T.P((0.0, 0.0))
            T.ligne((x - 2.4, y - 2.4), (x + 2.4, y + 2.4), ROUGE, 0.8, mm=False)
            T.ligne((x - 2.4, y + 2.4), (x + 2.4, y - 2.4), ROUGE, 0.8, mm=False)
    if par.get("charge"):
        T.etiquette(par["charge"], ROUGE, True)


def _critiques(T: Toile, sc: Dict, par: Dict) -> None:
    """Les points critiques ◉ et TOUS leurs ex æquo ; l'étiquette d'un ex æquo posée sur celle du premier ne s'écrit pas."""
    vus: List[Dict] = []
    for c in sc["critiques"]:
        T.cercle(c["point"], 3.1, fond="#FFFFFF", col=INK, lw=0.9)
        T.cercle(c["point"], 1.2, fond=INK)
        lab = par.get(f"critique:{c['i']}")
        if not lab:
            continue
        cache = any(abs(b["x"] - lab["x"]) < (b["w"] + lab["w"]) / 2 and abs(b["y"] - lab["y"]) < (b["h"] + lab["h"]) / 2 for b in vus)
        vus.append(lab)
        if not cache:
            T.etiquette(lab, INK, True, bord="#B7BFCB")


def _repere(sc: Dict, x: float, y: float, kt: float) -> Dict:
    """Le repère, en bas à gauche du cadre (pt de la page) : x →, y ↑, z ⊙ (vers l'observateur) — les noms du moteur
    (``noms_axes``) ; il suit ses textes (``kt``). ``_axes`` le peint, la scène l'évite (``_places_fixes``)."""
    n = sc.get("noms_axes") or ["x", "y", "z"]
    k = kt
    o = (x + 8.0 * k, y + 8.0 * k)
    L = 13.0 * k
    return {"fleches": [(o, (o[0] + L, o[1])), (o, (o[0], o[1] + L))],
            "textes": [(n[0], (o[0] + L + 3.2 * k, o[1]), "center"), (n[1], (o[0], o[1] + L + 3.6 * k), "center"),
                       (n[2], (o[0] + L + 7.6 * k, o[1] + 8.0 * k), "left")],
            "rond": ((o[0] + L + 4.0 * k, o[1] + 8.0 * k), 2.0 * k)}


def _axes(T: Toile, sc: Dict, x: float, y: float) -> None:
    """Le repère (``_repere``) : ses deux flèches, « x » et « y », le ⊙ de z puis son nom."""
    rp = _repere(sc, x, y, T.kt)
    for a, b in rp["fleches"]:
        T.fleche(a, b, MUT, 0.6, 3.0, mm=False)
    for nom, p, ancre in rp["textes"][:2]:
        T.texte(p, nom, PETIT, MUT, True, align=ancre, mm=False)
    c, r = rp["rond"]
    T.cercle(c, r, fond="#FFFFFF", col=MUT, lw=0.5, mm=False)
    T.cercle(c, 0.6 * T.kt, fond=MUT, mm=False)
    nom, p, ancre = rp["textes"][2]
    T.texte(p, nom, PETIT, MUT, True, align=ancre, mm=False)


# ------------------------------------------------------------------ les encarts : l'élévation d'une pièce posée, la coupe de deux plats
def peindre_elevation(d, enc: Dict, sc: Dict, texte_charge: str, x: float, y: float, w: float, h: float, kt: float = 1.0,
                      titre: bool = True) -> None:
    """L'élévation d'un montant (une pose) : le support, la pièce le long de son axe, la cote de hauteur z (saisie), la force
    globale à sa hauteur (pointe pleine, son texte signé). Un schéma, pas une échelle : la hauteur est cotée. ``kt`` : le
    facteur des textes ; ``titre`` faux : la note A3 pose le titre au-dessus de la vue."""
    T = Toile(d, 1.0, 0.0, 0.0, 0.0, 0.0, kt)
    c = d.c
    pose = enc.get("pose", "debout")
    if titre:
        d.t(x, y + h - 6.5, "élévation", POLICE, PETIT * kt, MUT)
    # le pied, la direction de l'axe (dans le plan d'élévation X horizontal, Z vertical)
    ax = {"debout": (0.0, 1.0), "paroi": (1.0, 0.0), "sous_face": (0.0, -1.0)}.get(pose)
    if ax is None:
        a = math.radians(float(enc.get("angle") or 30.0))
        ax = (math.sin(a), math.cos(a))
    L = min(h - 30.0, w - 30.0) * 0.78
    if pose == "paroi":
        pied = (x + 12.0, y + h / 2 - 4)
        c.setFillColor(hx(GRIS_F))
        c.rect(pied[0] - 6, y + 12, 6, h - 30, stroke=0, fill=1)
    elif pose == "sous_face":
        pied = (x + w / 2, y + h - 18.0)
        c.setFillColor(hx(GRIS_F))
        c.rect(x + 10, pied[1], w - 20, 6, stroke=0, fill=1)
    else:
        pied = (x + w / 2 - 6, y + 14.0)
        c.setFillColor(hx(GRIS_F))
        c.rect(x + 10, pied[1] - 6, w - 20, 6, stroke=0, fill=1)
    tete = (pied[0] + ax[0] * L, pied[1] + ax[1] * L)
    nrm = (-ax[1], ax[0])
    dm = 4.2
    T.poly([(pied[0] + nrm[0] * dm, pied[1] + nrm[1] * dm), (tete[0] + nrm[0] * dm, tete[1] + nrm[1] * dm),
            (tete[0] - nrm[0] * dm, tete[1] - nrm[1] * dm), (pied[0] - nrm[0] * dm, pied[1] - nrm[1] * dm)], fond="#FFFFFF", col=INK, lw=0.7,
           mm=False)
    # la cote de hauteur, parallèle à l'axe, du côté opposé à la force
    F = enc.get("F") or [0.0, 0.0, 0.0]
    fx, fz = float(F[0]), float(F[2])
    cote_s = -1.0 if (fx * nrm[0] + fz * nrm[1]) > 0 else 1.0
    o = 11.0 * cote_s
    a_, b_ = (pied[0] + nrm[0] * o, pied[1] + nrm[1] * o), (tete[0] + nrm[0] * o, tete[1] + nrm[1] * o)
    T.ligne(a_, b_, INK, 0.45, mm=False)
    for q in (a_, b_):
        T.ligne((q[0] - (ax[0] + nrm[0]) * 1.8, q[1] - (ax[1] + nrm[1]) * 1.8), (q[0] + (ax[0] + nrm[0]) * 1.8, q[1] + (ax[1] + nrm[1]) * 1.8),
                INK, 0.7, mm=False)
    m = ((a_[0] + b_[0]) / 2 + nrm[0] * 6 * cote_s, (a_[1] + b_[1]) / 2 + nrm[1] * 6 * cote_s)
    z = float(enc.get("z") or 0.0)
    T.texte(m, "z " + SC._nb(z), PETIT, INK, True, mm=False)
    nF = math.hypot(fx, fz)
    if nF > 1e-9 and not enc.get("en_G"):
        u = (fx / nF, fz / nF)
        T.fleche((tete[0] - u[0] * 20, tete[1] - u[1] * 20), tete, ROUGE, 1.1, 4.4, mm=False)
        T.texte((tete[0] - u[0] * 20 + (2 if u[0] >= 0 else -2), tete[1] - u[1] * 20 + 6.5 * kt), texte_charge, PETIT, ROUGE, True,
                align="left" if u[0] < 0 else "right", mm=False)
    T.cercle(tete, 1.6, fond="#FFFFFF", col=ROUGE, lw=0.8, mm=False)


def peindre_coupe(d, enc: Dict, x: float, y: float, w: float, h: float, kt: float = 1.0, titre: bool = True) -> None:
    """La coupe de deux plats, vue de dessus : l'âme entre ses deux plats (avant, arrière), nommés ; dessous, le partage
    « ½ chacun », son refus (« N +5 kN : partage ✕ ») ou « efforts de chaque plat ». ``kt`` : le facteur des textes ;
    ``titre`` faux : la note A3 pose le titre au-dessus de la vue."""
    T = Toile(d, 1.0, 0.0, 0.0, 0.0, 0.0, kt)
    if titre:
        d.t(x, y + h - 6.5, "coupe · vue de dessus", POLICE, PETIT * kt, MUT)
    cx = x + w / 2
    y1, y2 = y + 22.0, y + h - 16.0
    ep, tp = 7.0, 4.0
    T.poly([(cx - ep / 2, y1 - 6), (cx + ep / 2, y1 - 6), (cx + ep / 2, y2 + 6), (cx - ep / 2, y2 + 6)], fond="#D9DDE4", col=MUT, lw=0.4, mm=False)
    for s_, nom in ((-1.0, "avant"), (1.0, "arrière")):
        xa = cx + s_ * ep / 2
        xb = xa + s_ * tp
        T.poly([(min(xa, xb), y1 + 8), (max(xa, xb), y1 + 8), (max(xa, xb), y2 - 8), (min(xa, xb), y2 - 8)], fond="#FFFFFF", col=INK, lw=0.7, mm=False)
        d.t(xb + s_ * 4, (y1 + y2) / 2 - 2, "plat " + nom, POLICE, PETIT * kt, INK, "left" if s_ > 0 else "right")
    d.t(cx, y2 + 3 + 6 * kt, "âme", POLICE, PETIT * kt, MUT, "center")
    refus = enc.get("refus_court")
    if enc.get("mode") == "par_plat":
        txt, col = "efforts de chaque plat", INK
    elif refus:
        txt, col = f"{refus} : partage ✕", ROUGE
    else:
        txt, col = "½ chacun", INK
    d.t(cx, y + 2, txt, POLICE_G, 6.6 * kt, col, "center")
