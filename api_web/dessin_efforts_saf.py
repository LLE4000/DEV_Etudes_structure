# -*- coding: utf-8 -*-
"""Les DIAGRAMMES ENVELOPPES des bandes d'intégration de la note du « Générateur SAF — Fondation de grue » (lot 5, cahier des
charges du 15/11/2026, § 10.5, page Efforts) : M(s) avec M+ et M−, et en trait interrompu ce que reprend le treillis en bas
et en haut (m_Rd × la largeur de béton sous la bande : ``b["beton"]``) ; V(s) avec son signe (V max au-dessus de l'axe, V min
en dessous) et les abscisses où V se lit (à d du nu des zones chargées). Les valeurs les plus fortes PAR MÈTRE DE BÉTON sont
écrites sur le diagramme.

Le dessin est fait EN POINTS : la note le pose à sa largeur exacte (une colonne), son texte fait donc 7,5 pt imprimé (§ 10.3 :
7 pt au moins). Ce fichier ne calcule rien : il dessine l'enveloppe des efforts (``saf.fondation_grue.efforts.enveloppe``)."""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rdm.placement import ASCENDANTE, DESCENDANTE, Boite
from saf.fondation_grue import efforts as EF

from . import commun as C
from .dessin_saf import Etiquettes

POLICE = "Carlito, Calibri, sans-serif"
ENCRE, GRIS, GRILLE = "#15181f", "#6e7480", "#dee0e7"
M_PLUS, M_MOINS = "#1f5fa8", "#b45309"
TREILLIS = "#0f766e"
TRANCHANT, LECTURE = "#374151", "#9a3412"
CHARGE, PLOT = "#f1e7d6", "#e5e7eb"
TXT = 7.5                       # pt : le plus petit texte du diagramme
N = C.NBSP


def _t(x: float, y: float, txt: str, taille: float = TXT, couleur: str = ENCRE, ancre: str = "start", gras: bool = False) -> str:
    g = ' font-weight="600"' if gras else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{taille:.1f}" font-family="{POLICE}" text-anchor="{ancre}" fill="{couleur}"{g}>'
            f'{C.esc(txt)}</text>')


def _pas(etendue: float, n: int = 5) -> float:
    """Un pas « rond » (1, 2, 5 × 10ⁿ) pour environ ``n`` graduations."""
    brut = max(etendue, 1e-9) / n
    p = 10 ** np.floor(np.log10(brut))
    for f in (1, 2, 5, 10):
        if brut <= f * p + 1e-12:
            return float(f * p)
    return float(10 * p)


def _troncons(masque: np.ndarray) -> List[Tuple[int, int]]:
    out, i, n = [], 0, len(masque)
    while i < n:
        if masque[i]:
            j = i
            while j + 1 < n and masque[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _t_lisere(x: float, y: float, txt: str, t: float, couleur: str = ENCRE, ancre: str = "start", gras: bool = False, angle: float = 0.0) -> str:
    """Une étiquette du diagramme, sur un liseré blanc qui la détache des courbes."""
    g = ' font-weight="600"' if gras else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{t:.1f}" font-family="{POLICE}"{g} text-anchor="{ancre}" '
            f'fill="#ffffff" stroke="#ffffff" stroke-width="2.2" stroke-linejoin="round">{C.esc(txt)}</text>' + _t(x, y, txt, t, couleur, ancre, gras))


class _Cadre:
    """Le repère d'un diagramme : s (m) en abscisse, la grandeur en ordonnée (vers le haut) ; ``et`` : ses étiquettes, rangées
    ensemble à la fin (``dessin_saf.Etiquettes`` ; le diagramme est dessiné en points : 1 pt par unité)."""

    def __init__(self, w: float, h: float, L: float, ymin: float, ymax: float, gauche: float = 40.0, haut: float = 16.0, bas: float = 22.0):
        self.w, self.h, self.L = w, h, L
        self.x0, self.x1, self.y0, self.y1 = gauche, w - 8.0, haut, h - bas
        self.ymin, self.ymax = ymin, ymax
        self.et = Etiquettes(1.0, _t_lisere)

    def X(self, s: float) -> float:
        return self.x0 + (self.x1 - self.x0) * s / self.L

    def Y(self, v: float) -> float:
        return self.y1 - (self.y1 - self.y0) * (v - self.ymin) / (self.ymax - self.ymin)

    def svg(self, out: Sequence[str]) -> str:
        """Le diagramme, ses étiquettes à leur place."""
        self.et.feuille = Boite(0.0, 0.0, self.w, self.h)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w:.0f} {self.h:.0f}" width="{self.w:.0f}" height="{self.h:.0f}">'
                f'{self.et.ecrire("".join(out))}</svg>')


def _ligne_graduation(c: _Cadre, y: float) -> float:
    """La ligne de base de la valeur d'une graduation tracée à la hauteur ``y`` : centrée sur son trait — sauf sur le bord HAUT du
    cadre, où elle touchait l'unité écrite au-dessus de l'axe (« 200 » sous « kN » : V(s) d'une bande, dalle tournée de 90° —
    réunion de l'étape 5, 26/12/2026). Elle y reste à un demi-point imprimé sous l'unité (la règle « l'un sur l'autre » des
    dessins, rdm/placement.DESSUS) : 1,3 pt plus bas, au plus."""
    return max(y + 2.6, c.y0 - 5 + (ASCENDANTE + DESCENDANTE) * TXT + 0.6)


def _axes(c: _Cadre, unite: str) -> str:
    """La grille, l'axe des s (m) et l'axe des valeurs, gradués."""
    out = []
    ps = 1.0 if c.L <= 10 else 2.0
    s = 0.0
    while s <= c.L + 1e-9:
        x = c.X(s)
        out.append(f'<line x1="{x:.1f}" y1="{c.y0:.1f}" x2="{x:.1f}" y2="{c.y1:.1f}" stroke="{GRILLE}" stroke-width="0.4"/>')
        out.append(_t(x, c.y1 + 9.5, C.nb(s), TXT, GRIS, "middle"))
        s += ps
    out.append(_t(c.x1, c.y1 + 19.0, "s (m)", TXT, GRIS, "end"))
    pv = _pas(c.ymax - c.ymin, 4)
    v = np.ceil(c.ymin / pv) * pv
    while v <= c.ymax + 1e-9:
        y = c.Y(v)
        out.append(f'<line x1="{c.x0:.1f}" y1="{y:.1f}" x2="{c.x1:.1f}" y2="{y:.1f}" stroke="{GRILLE}" stroke-width="0.4"/>')
        out.append(_t(c.x0 - 3, _ligne_graduation(c, y), C.fr(v + 0.0, 0), TXT, GRIS, "end"))
        v += pv
    y0 = c.Y(0.0)
    out.append(f'<line x1="{c.x0:.1f}" y1="{y0:.1f}" x2="{c.x1:.1f}" y2="{y0:.1f}" stroke="{ENCRE}" stroke-width="0.7"/>')
    out.append(_t(c.x0 - 3, c.y0 - 5, unite, TXT, GRIS, "end"))
    return c.et.occuper("".join(out))


def _courbe(c: _Cadre, s: np.ndarray, v: np.ndarray, couleur: str, plein: bool = True) -> str:
    pts = " ".join(f"{c.X(a):.1f},{c.Y(b):.1f}" for a, b in zip(s, v))
    c.et.ligne([(c.X(a), c.Y(b)) for a, b in zip(s, v)])
    out = ""
    if plein:
        poly = f"{c.X(s[0]):.1f},{c.Y(0):.1f} {pts} {c.X(s[-1]):.1f},{c.Y(0):.1f}"
        out += f'<polygon points="{poly}" fill="{couleur}" fill-opacity="0.12" stroke="none"/>'
    return out + f'<polyline points="{pts}" fill="none" stroke="{couleur}" stroke-width="1.1" stroke-linejoin="round"/>'


def _zones(c: _Cadre, b: Dict) -> str:
    """Les zones chargées (sous les pieds, avec leur nom) et l'axe dans un plot coulé en place."""
    out = []
    s = b["s"]
    for i0, i1 in _troncons(np.asarray(b["dans_plot"], bool)):
        out.append(f'<rect x="{c.X(s[i0]):.1f}" y="{c.y0:.1f}" width="{c.X(s[i1]) - c.X(s[i0]):.1f}" height="{c.y1 - c.y0:.1f}" fill="{PLOT}"/>')
    pieds = b["pieds"]
    for k, (s1, s2) in enumerate(b["charge"]):
        a, z = max(0.0, s1), min(b["L"], s2)
        out.append(f'<rect x="{c.X(a):.1f}" y="{c.y1 - 3:.1f}" width="{max(c.X(z) - c.X(a), 0.8):.1f}" height="3" fill="{M_MOINS}" fill-opacity="0.55"/>')
        c.et.contour([(c.X(a), c.y1 - 3), (c.X(z), c.y1 - 3), (c.X(z), c.y1), (c.X(a), c.y1)], plein=True)
        if k < len(pieds):
            out.append(c.et.occuper(_t(c.X((a + z) / 2), c.y0 - 5, f"P{pieds[k] + 1}", TXT, GRIS, "middle")))
    return "".join(out)


def _etiquette(c: _Cadre, s: float, v: float, txt: str, couleur: str, dessus: bool) -> str:
    """Une valeur écrite près de son point, dans le cadre : vers le milieu du diagramme, hors de la courbe ; prise, de l'autre
    côté du point, puis un peu plus loin de lui."""
    x, y = c.X(s), c.Y(v)
    sens = (1, -1) if x < (c.x0 + c.x1) / 2 else (-1, 1)
    places = [(x + 4 * d, min(max(yy, c.y0 + 8), c.y1 - 3), "start" if d > 0 else "end", 0.0)
              for e in (0, 5, 10) for yy in ((y - 4 - e, y + 9 + e) if dessus else (y + 9 + e, y - 4 - e)) for d in sens]
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.8" fill="{couleur}"/>' + c.et.poser(txt, TXT, places, 1, couleur=couleur, gras=True))


def _nom_du_trait(c: _Cadre, v: float, txt: str, couleur: str, droite: bool = False, trait: Optional[Sequence] = None) -> str:
    """Le nom d'un trait interrompu (le treillis), sur le trait côté extérieur, à un bout du diagramme (``droite`` : ce bout-là
    d'abord), à défaut ailleurs le long du trait ou de l'autre côté. ``trait`` : ses points quand il n'est PAS droit (il suit
    la largeur de béton devant une encoche, un bord oblique) — ``v`` n'est alors sa hauteur qu'au bout choisi, et son nom y
    reste : ailleurs il nommerait un trait qui n'y passe pas, d'une valeur qui n'est pas la sienne."""
    y, w = c.Y(v), c.x1 - c.x0
    cotes = (y - 2.5, y + 8.5) if v > 0 else (y + 8.5, y - 2.5)
    bouts = [(c.x0 + 2, "start"), (c.x1 - 2, "end")]
    bouts = bouts[::-1] if droite else bouts
    if trait is not None:
        c.et.legers.extend(zip(trait, trait[1:]))
        return c.et.poser(txt, TXT, [(x, yy, a, 0.0) for yy in cotes for x, a in bouts[:1]], 2, couleur=couleur)
    places = [(x, yy, a, 0.0) for yy in cotes for x, a in bouts]
    places += [(c.x0 + w * k / 20.0, yy, "middle", 0.0) for yy in cotes for k in (10, 9, 11, 8, 12, 7, 13, 6, 14, 5, 15, 4, 16, 3, 17)]
    c.et.legers.append(((c.x0, y), (c.x1, y)))
    return c.et.poser(txt, TXT, places, 2, couleur=couleur)


def _au_beton(c: _Cadre, b: Dict, v: float, couleur: str) -> str:
    """Le trait interrompu d'une résistance ``v`` (kN·m par mètre) le long de la bande : × la largeur de BÉTON sous elle — une
    droite, sauf devant une encoche ou un bord oblique."""
    lb, s = np.asarray(b["beton"], float), np.asarray(b["s"], float)
    pts = [(0.0, lb[0]), (b["L"], lb[0])] if float(lb.max() - lb.min()) < 1e-9 else list(zip(s, lb))
    return (f'<polyline points="{" ".join(f"{c.X(x):.1f},{c.Y(v * l):.1f}" for x, l in pts)}" fill="none" stroke="{couleur}" '
            'stroke-width="0.9" stroke-dasharray="4 2.5"/>')


def moments(b: Dict, mrd_inf: Optional[float], mrd_sup: Optional[float], ech_inf: float = 1.0, ech_sup: float = 1.0, w: float = 380.0,
            h: float = 150.0) -> str:
    """M(s) de la bande ``b`` (kN·m sur sa largeur de béton) : M+ et M− en enveloppe (× l'échelle SCIA de la face, § 8.2), le
    treillis du bas (+ m_Rd × b) et du haut (− m_Rd × b) en trait interrompu — sans m_Rd (hors du moteur Dalles), pas de trait —,
    M+ et M− les plus forts par mètre écrits (hors des plots coulés)."""
    s, lb = np.asarray(b["s"], float), np.asarray(b["beton"], float)
    mp, mn = np.asarray(b["Mmax"], float) * ech_inf, np.asarray(b["Mmin"], float) * ech_sup
    pm, nm = EF.par_metre(b, "Mmax") * ech_inf, EF.par_metre(b, "Mmin") * ech_sup
    traits = [] if mrd_inf is None or mrd_sup is None else [(mrd_inf, "treillis bas"), (-mrd_sup, "treillis haut")]
    tb, th = (traits[0][0] * float(lb.max()), traits[1][0] * float(lb.max())) if traits else (0.0, 0.0)
    ymax = max(float(mp.max()), tb, 0.0) * 1.18 or 1.0
    ymin = min(float(mn.min()), th, 0.0) * 1.18 or -1.0
    c = _Cadre(w, h, b["L"], ymin, ymax)
    out = [_zones(c, b), _axes(c, "kN·m"), _courbe(c, s, mp, M_PLUS), _courbe(c, s, mn, M_MOINS)]
    hors = ~np.asarray(b["dans_plot"], bool)
    ip = int(np.argmax(np.where(hors, pm, -np.inf))) if hors.any() else None
    im = int(np.argmin(np.where(hors, nm, np.inf))) if hors.any() else None
    droit = float(lb.max() - lb.min()) < 1e-9
    for t, mot in traits:
        out.append(_au_beton(c, b, t, TREILLIS))
        # (le texte du treillis du côté OPPOSÉ à la valeur écrite de sa face : à droite tous les deux, ils se recouvraient
        #  — revue du 15/11/2026)
        i_ = ip if t > 0 else im
        gauche = i_ is not None and s[i_] > b["L"] / 2
        v = t * float(lb[len(lb) // 8 if gauche else -1 - len(lb) // 8])
        out.append(_nom_du_trait(c, v, f"{mot} {C.fr(v, 1)}", TREILLIS, droite=not gauche,
                                 trait=None if droit else [(c.X(x), c.Y(t * l)) for x, l in zip(s, lb)]))
    if hors.any():
        out.append(_etiquette(c, s[ip], mp[ip], f"M+ {C.fr(mp[ip], 1)} ({C.fr(pm[ip], 1)}/m)", M_PLUS, True))
        out.append(_etiquette(c, s[im], mn[im], f"M− {C.fr(mn[im], 1)} ({C.fr(nm[im], 1)}/m)", M_MOINS, False))
    return c.svg(out)


COUVERT = "#0f766e"             # ce que reprennent les armatures (le treillis, puis le treillis + le renfort)


def _resistance(L: float, mrd: float, renforts: Sequence[Dict]) -> List[Tuple[float, float]]:
    """Les points (s, kN·m/m) de ce que reprennent les armatures d'une face le long de la bande : le treillis (``mrd``),
    et sur chaque renfort le treillis + le renfort (``mRd_pose``), atteint à un ancrage de chacune de ses extrémités — en
    rampe sur l'ancrage (la barre ne reprend tout qu'ancrée) ; au bord de la dalle, pas de rampe (``bord0``, ``bord1``)."""
    pts = [(0.0, mrd)]
    for r in renforts:
        a, z, an, T = r["s0"], r["s1"], max(r["ancrage"], 1e-9), r["mRd_pose"]

        def val(x, a=a, z=z, an=an, T=T, r=r):
            k = min(1.0, 1.0 if r["bord0"] else (x - a) / an, 1.0 if r["bord1"] else (z - x) / an)
            return mrd + (T - mrd) * max(k, 0.0)
        mid = (a + z) / 2
        xs = sorted({a, z, min(a + an, mid), max(z - an, mid)})
        pts.append((a, mrd))
        pts += [(x, val(x)) for x in xs]
        pts.append((z, mrd))
    pts.append((L, mrd))
    return pts


def _au_pas(pts: List[Tuple[float, float]], b: Dict) -> List[Tuple[float, float]]:
    """La ligne brisée (s, kN·m/m) coupée à chaque abscisse où la largeur de béton sous la bande change (rien, quand elle est
    partout la même)."""
    lb = np.asarray(b["beton"], float)
    if float(lb.max() - lb.min()) < 1e-9:
        return pts
    s = np.asarray(b["s"], float)
    coupes = [float(x) for x in s[1:-1][(np.diff(lb)[1:] != 0) | (np.diff(lb)[:-1] != 0)]]
    out = []
    for (x1, v1), (x2, v2) in zip(pts, pts[1:]):
        out.append((x1, v1))
        out += [(x, v1 + (v2 - v1) * (x - x1) / (x2 - x1)) for x in coupes if x1 < x < x2]
    return out + [pts[-1]]


def couverture(b: Dict, cov: Dict, ech_inf: float = 1.0, ech_sup: float = 1.0, w: float = 380.0, h: float = 160.0,
               barres: Optional[Dict[str, str]] = None) -> str:
    """La COUVERTURE de M(s) de la bande ``b`` (lot 6) : M+ et M− en enveloppe (× l'échelle SCIA de la face), et ce que ses
    armatures reprennent (``saf.fondation_grue.sections.couverture``, × la largeur de béton) — le treillis, et sur chaque renfort
    le treillis + le renfort, en rampe sur l'ancrage. Là où la courbe des moments passe au-delà, les armatures ne la couvrent
    pas. ``barres`` : {repère: « 4 Ø12 »}, écrit sur chaque renfort."""
    s = np.asarray(b["s"], float)
    mp, mn = np.asarray(b["Mmax"], float) * ech_inf, np.asarray(b["Mmin"], float) * ech_sup

    def beton(x: float) -> float:
        return float(np.interp(x, s, b["beton"]))
    lignes = {face: [(x, v * beton(x) * (1.0 if face == "inf" else -1.0)) for x, v in _au_pas(_resistance(b["L"], cov[face]["mRd"], cov[face]["renforts"]), b)]
              for face in ("inf", "sup")}
    ymax = max(float(mp.max()), max(v for _, v in lignes["inf"]), 0.0) * 1.22 or 1.0
    ymin = min(float(mn.min()), min(v for _, v in lignes["sup"]), 0.0) * 1.22 or -1.0
    c = _Cadre(w, h, b["L"], ymin, ymax)
    out = [_zones(c, b), _axes(c, "kN·m"), _courbe(c, s, mp, M_PLUS), _courbe(c, s, mn, M_MOINS)]
    for face in ("inf", "sup"):
        pts = " ".join(f"{c.X(x):.1f},{c.Y(v):.1f}" for x, v in lignes[face])
        out.append(f'<polyline points="{pts}" fill="none" stroke="{COUVERT}" stroke-width="1.0" stroke-dasharray="4 2.5" stroke-linejoin="round"/>')
        haut = face == "inf"
        mrd = cov[face]["mRd"] * beton(0.0) * (1.0 if haut else -1.0)
        # (le treillis écrit au bord gauche, les renforts sur leur palier : rien ne se recouvre)
        c.et.ligne([(c.X(x), c.Y(v)) for x, v in lignes[face]])
        out.append(_nom_du_trait(c, mrd, f"treillis {C.fr(mrd, 1)}", COUVERT))
        for r in cov[face]["renforts"]:
            T = r["mRd_pose"] * beton((r["s0"] + r["s1"]) / 2) * (1.0 if haut else -1.0)
            x = c.X((r["s0"] + r["s1"]) / 2)
            mot = f"{r['rep']}" + (f" {barres[r['rep']]}" if barres and r["rep"] in barres else "") + f" : {C.fr(T, 1)}"
            loin = [c.Y(T) + (-2.5 - e if haut else 8.5 + e) for e in (0.0, 5.0, 10.0)] + [c.Y(T) + (8.5 if haut else -2.5)]
            out.append(c.et.poser(mot, TXT, [(x + dx, y, a, 0.0) for y in loin for dx, a in ((0.0, "middle"), (-8.0, "start"), (8.0, "end"))], 1,
                                  couleur=COUVERT))
    return c.svg(out)


def legende_couverture(w: float = 380.0, plot: bool = False) -> str:
    """La légende du diagramme de couverture : une ligne ; une seconde avec des plots coulés en place (``plot``) — dans leur
    zone grise, M n'est pas comparé au treillis : le plot est hors du principe, son ferraillage est à prévoir."""
    items = [(M_PLUS, "M+ (bas tendu)", ""), (M_MOINS, "M− (haut tendu)", ""),
             (COUVERT, "ce que reprennent le treillis et les renforts (× b)", "4 2.5")]
    out, x = [], 2.0
    for coul, mot, tirets in items:
        da = f' stroke-dasharray="{tirets}"' if tirets else ""
        out.append(f'<line x1="{x:.1f}" y1="8" x2="{x + 14:.1f}" y2="8" stroke="{coul}" stroke-width="1.4"{da}/>')
        out.append(_t(x + 17, 10.6, mot, TXT, ENCRE))
        x += 22 + len(mot) * 3.6
    h = 16
    if plot:
        out.append(f'<rect x="2" y="20" width="14" height="8" fill="{PLOT}"/>')
        out.append(_t(19, 27.2, "plot coulé en place : hors du principe, son ferraillage est à prévoir", TXT, ENCRE))
        h = 31
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h}" width="{w:.0f}" height="{h}">{"".join(out)}</svg>'


def tranchant(b: Dict, w: float = 380.0, h: float = 130.0, d_v: Optional[float] = None) -> str:
    """V(s) de la bande ``b`` (kN sur sa largeur de béton) AVEC SON SIGNE, comme M(s) : l'enveloppe V max au-dessus de l'axe, V min
    en dessous (V a le signe de dM/ds : positif avant un pied, négatif après) ; les abscisses où V se lit (à d du nu des
    zones chargées : bords des tronçons « ok_v ») ; « V à d » écrit sur la courbe où il est lu (``i_V_d`` : le plus grand
    de |V max| et |V min| par mètre de béton à ces abscisses)."""
    s = np.asarray(b["s"], float)
    vp, vn = np.asarray(b["Vmax"], float), np.asarray(b["Vmin"], float)
    ok = np.asarray(b["ok_v"], bool)
    ymax = max(float(vp.max()), 0.0, 1.0) * 1.2
    ymin = min(float(vn.min()), 0.0, -1.0) * 1.2
    c = _Cadre(w, h, b["L"], ymin, ymax)
    out = [_zones(c, b), _axes(c, "kN"), _courbe(c, s, vp, TRANCHANT), _courbe(c, s, vn, TRANCHANT)]
    for i0, i1 in _troncons(ok):
        for i in (i0, i1):
            if 0 < i < len(s) - 1:
                x = c.X(s[i])
                out.append(f'<line x1="{x:.1f}" y1="{c.y0:.1f}" x2="{x:.1f}" y2="{c.y1:.1f}" stroke="{LECTURE}" stroke-width="0.8" stroke-dasharray="2 2"/>')
                c.et.legers.append(((x, c.y0), (x, c.y1)))
                # (« d » À CÔTÉ de son trait, du côté où V se lit — sur lui, le trait barrait la lettre ; au bord, de l'autre côté)
                cote = 1 if i == i0 else -1
                if not c.x0 <= x + cote * (2.5 + 0.6 * TXT) <= c.x1:
                    cote = -cote
                out.append(c.et.occuper(_t(x + 2.5 * cote, c.y0 + 7.5, "d", TXT, LECTURE, "start" if cote > 0 else "end")))
    if b.get("V_d") is not None and ok.any():
        iv = b["i_V_d"]
        haut = vp[iv] >= -vn[iv]                          # (la courbe où la valeur est lue : V max, ou V min)
        out.append(_etiquette(c, s[iv], vp[iv] if haut else vn[iv], f"V à d {C.fr(b['V_d'], 1)} ({C.fr(b['V_d'] / b['b_V_d'], 1)}/m)",
                              LECTURE, haut))
    return c.svg(out)


def legende(w: float = 380.0) -> str:
    """La légende commune des diagrammes (une ligne)."""
    items = [(M_PLUS, "M+ (bas tendu)", ""), (M_MOINS, "M− (haut tendu)", ""), (TREILLIS, "ce que reprend le treillis (m_Rd × b)", "4 2.5"),
             (LECTURE, "abscisses de V à d", "2 2")]
    out, x = [], 2.0
    for coul, mot, tirets in items:
        da = f' stroke-dasharray="{tirets}"' if tirets else ""
        out.append(f'<line x1="{x:.1f}" y1="8" x2="{x + 14:.1f}" y2="8" stroke="{coul}" stroke-width="1.4"{da}/>')
        # (« m_Rd » : son indice composé, comme dans les formules — un septième dixième du corps, un cinquième plus bas)
        out.append(_t(x + 17, 10.6, mot, TXT, ENCRE).replace(
            "m_Rd", f'm<tspan dy="{0.2 * TXT:.2f}" font-size="{0.7 * TXT:.2f}">Rd</tspan><tspan dy="{-0.2 * TXT:.2f}">\u200b</tspan>'))
        x += 22 + len(mot) * 3.6
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} 16" width="{w:.0f}" height="16">{"".join(out)}</svg>'
