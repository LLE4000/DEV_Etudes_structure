# -*- coding: utf-8 -*-
"""LE CONTRÔLE INDÉPENDANT renvoyé pour la note : la section recalculée par un AUTRE chemin de code, et sa convergence.

1. LE POLYGONE FIN (``polygone_fin``, ``convergence``). Chaque forme placée est remplacée par un polygone INSCRIT (n côtés
   par tour, davantage sur un arc de moins de 45° ; un cercle n'a qu'UNE liste de sommets, pour toutes les formes qui le
   touchent : ``_Cercle``) ; la matière
   est recalculée par BANDES HORIZONTALES — à chaque hauteur, les intervalles de chaque forme (règle pair-impair), puis la
   règle de l'historique faite sur des intervalles (chaque pièce moins les outils qui la visent, puis la réunion) ; Simpson
   sur chaque bande comprise entre deux sommets ou deux croisements (exact pour le polygone) ; les fibres, sur les droites qui
   bordent la matière de la bande. Ni arc exact, ni formule de Green, ni arrangement : seules les formes placées sont communes
   avec le calcul exact. Rejoué pour n = 64, 256 et 1 024 côtés par tour, l'écart au calcul exact décroît comme 1/n² (polygone
   inscrit) : la convergence se lit sur A, I et W, et l'extrapolation de Richardson (en n⁻², rapport 4) en donne la limite.
2. LA FORME FERMÉE quand le document décrit un cas reconnu (rdm/section_formes_fermees.py).
Unités : mm, mm², mm⁴, mm³.
"""
import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import section_formes_fermees as FF
from . import section_libre as SL
from .section_formes_fermees import GRANDEURS, SEUIL_FERMEE, _ecarts

TOURS = (64, 256, 1024)                  # côtés par tour du polygone inscrit
# l'écart au calcul exact au-delà duquel le contrôle n'est pas tenu : au plus fin des polygones (relatif, sur A, I, W)
SEUIL_POLYGONE = 1e-4
TOL_SOMMET = 1e-9                        # deux points d'un cercle aussi voisins (× la taille de la section) : le même sommet
COPEAU = 1e-9                            # une bande ou un intervalle plus mince (× la taille de la section) n'est pas de la matière
ARC_PLAT = math.pi / 4.0                 # un cercle dont aucun arc n'atteint cette ouverture a une grille plus serrée


# ================================================================================================ intervalles
def _union(listes: Sequence[Sequence[Tuple[float, float]]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a, b in sorted(iv for li in listes for iv in li):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _moins(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """a privé de b (b : intervalles triés et disjoints)."""
    out = []
    for y0, y1 in a:
        cur = y0
        for u0, u1 in b:
            if u1 <= cur or u0 >= y1:
                continue
            if u0 > cur:
                out.append((cur, u0))
            cur = max(cur, u1)
            if cur >= y1:
                break
        if cur < y1:
            out.append((cur, y1))
    return out


# ================================================================================================ 1 · polygone fin
class _Cercle:
    """Les SOMMETS d'un cercle, UNE liste pour toutes les formes qui le touchent : les angles k·2π/n et les bouts de TOUS ses
    arcs. Deux formes qui partagent un cercle — une entaille et son tube — y ont les mêmes cordes, au bit près. (24/12/2026)
    Avant, un arc ne connaissait que ses propres bouts : au bord d'une entaille, la corde de l'entaille n'était pas celle du
    tube, et ce copeau déplaçait la fibre extrême d'un tube ouvert d'un demi-tour (W à 3·10⁻² : « le contrôle ne tient pas »
    à tort). Un angle est ramené dans le tour avant le sinus et le cosinus."""

    def __init__(self, c: Tuple[float, float], r: float):
        self.c, self.r = c, r
        self.bouts: List[Tuple[float, Tuple[float, float]]] = []
        self.arcs: List[Tuple[float, float]] = []                       # (le plus petit angle, l'ouverture)
        self.sommets: List[Tuple[float, Tuple[float, float]]] = []
        self.plat = False                                               # aucun arc n'atteint ARC_PLAT : la grille est resserrée

    def finir(self, n_tour: int, tol: float) -> None:
        """La liste triée : la grille des n angles, un bout à moins de ``tol`` (mm) d'un angle de la grille prenant sa place.
        (24/12/2026) Un cercle dont aucun arc n'atteint 45° (une tôle cintrée) resserre sa grille : son plus grand arc a le quart des
        côtés d'un tour, et seuls les angles de ses arcs sont gardés. Avant, même à 1 024 côtés par tour, il n'avait que quelques cordes."""
        grand = max(th for _, th in self.arcs)
        self.plat = 0.0 < grand < ARC_PLAT
        n = math.ceil(n_tour / 4.0 * 2.0 * math.pi / grand) if self.plat else n_tour
        pas = 2.0 * math.pi / n
        ks = {k % n for a, th in self.arcs for k in range(math.floor(a / pas), math.ceil((a + th) / pas) + 1)} if self.plat else range(n)
        grille = {k: (k * pas, (self.c[0] + self.r * math.cos(k * pas), self.c[1] + self.r * math.sin(k * pas))) for k in ks}
        autres = []
        for t, p in self.bouts:
            t %= 2.0 * math.pi
            k = int(round(t / pas)) % n
            if k in grille and math.dist(p, grille[k][1]) <= tol:
                grille[k] = (grille[k][0], p)
            elif all(math.dist(p, q) > tol for _, q in autres):
                autres.append((t, p))
        self.sommets = sorted(list(grille.values()) + autres)

    def rang(self, p: Tuple[float, float]) -> int:
        """Le rang du sommet le plus proche du point ``p`` du cercle."""
        i, n = bisect.bisect(self.sommets, (math.atan2(p[1] - self.c[1], p[0] - self.c[0]) % (2.0 * math.pi),)), len(self.sommets)
        return min(((i + d) % n for d in (-1, 0, 1)), key=lambda j: math.dist(p, self.sommets[j][1]))


def _cercles(contours: Sequence[Sequence], n_tour: int, tol: float) -> List[_Cercle]:
    """Les cercles des arcs de tous les contours (même centre et même rayon à ``tol`` mm près : un seul)."""
    out: List[_Cercle] = []
    for e in (e for contour in contours for e in contour if e.est_arc):
        c = _cercle(e, out, tol)
        if c is None:
            c = _Cercle(e.c, e.r)
            out.append(c)
        c.bouts += [(e.t0, e.a), (e.t0 + e.dt, e.b)]
        c.arcs.append((min(e.t0, e.t0 + e.dt), abs(e.dt)))
    for c in out:
        c.finir(n_tour, tol)
    return out


def _cercle(e, cercles: Sequence[_Cercle], tol: float) -> Optional[_Cercle]:
    return next((c for c in cercles if abs(c.r - e.r) <= tol and math.dist(c.c, e.c) <= tol), None)


def _anneau(contour: Sequence, o: Tuple[float, float], cercles: Sequence[_Cercle], tol: float) -> List[Tuple[float, float]]:
    """Le polygone INSCRIT d'un contour (sommets rapportés à o) : un segment garde son départ, un arc prend les sommets de son
    cercle (``_Cercle``) d'un bout à l'autre."""
    pts = []
    for k, e in enumerate(contour):
        arc = e if e.est_arc else contour[k - 1] if contour[k - 1].est_arc else None      # le départ, au bout de cet arc
        c = None if arc is None else _cercle(arc, cercles, tol)
        i0 = None if c is None else c.rang(e.a)
        p = e.a if c is None else c.sommets[i0][1]
        pts.append((p[0] - o[0], p[1] - o[1]))
        if not e.est_arc:
            continue
        n, sens = len(c.sommets), 1 if e.dt > 0.0 else -1
        m = (sens * (c.rang(e.b) - i0)) % n or (n if abs(e.dt) > math.pi else 0)
        pts.extend((q[0] - o[0], q[1] - o[1]) for _, q in (c.sommets[(i0 + sens * j) % n] for j in range(1, m)))
    return pts


def polygone_fin(modele, n_tour: int) -> Dict:
    """A, G, I_y, I_z, I_yz et les modules des quatre côtés de la matière, recalculés sur des polygones inscrits de
    ``n_tour`` côtés par tour, par bandes horizontales (voir l'en-tête). Une bande va d'un sommet au suivant ; elle est
    recoupée où deux bords de formes différentes se croisent : ses intervalles y gardent les mêmes bords, Simpson y est
    exact, et les fibres (sommets et croisements) sont celles du polygone."""
    bb = modele.arrangement.boite_modele
    o = (0.5 * (bb[0] + bb[1]), 0.5 * (bb[2] + bb[3]))
    regions: Dict[int, Tuple] = {}
    aretes = []
    evenements = set()
    tol, copeau = TOL_SOMMET * modele.arrangement.taille, COPEAU * modele.arrangement.taille
    cercles = _cercles([c for inst in modele.instances for c in inst["contours"]], n_tour, tol)
    for inst in modele.instances:
        r = inst["region"]
        if inst["demi_plan"] is not None:
            (qy, qz), d = inst["demi_plan"]
            regions[r] = ("demi", (qy - o[0], qz - o[1]), d)
            if abs(d[1]) < 1e-15:
                evenements.add(qz - o[1])
            continue
        regions[r] = ("poly",)
        for c in inst["contours"]:
            pts = _anneau(c, o, cercles, tol)
            for k in range(len(pts)):
                (y0, z0), (y1, z1) = pts[k], pts[(k + 1) % len(pts)]
                evenements.add(z0)
                if z0 != z1:
                    aretes.append((z0, z1, y0, y1, r) if z0 < z1 else (z1, z0, y1, y0, r))
    demis = [(r, reg[1], reg[2]) for r, reg in regions.items() if reg[0] == "demi" and abs(reg[2][1]) >= 1e-15]
    pieces = [(p["region"], list(p["outils"])) for p in modele.pieces]
    zs = sorted(evenements)
    aretes.sort(key=lambda a: a[0])
    actives: Dict[int, List] = {r: [] for r in regions}
    tot = [0.0] * 6
    ext = [math.inf, -math.inf, math.inf, -math.inf]

    def y_bord(a, z):
        za, zb, ya, yb = a[0], a[1], a[2], a[3]
        return ya + (z - za) * (yb - ya) / (zb - za)

    def y_demi(q, d, z):
        return q[0] + (z - q[1]) * d[0] / d[1]

    def intervalles(r, z, zm):
        reg = regions[r]
        if reg[0] == "poly":
            ys = sorted(y_bord(a, z) for a in actives[r])
            return [(ys[i], ys[i + 1]) for i in range(0, len(ys) - 1, 2)]
        (qy, qz), (dy, dz) = reg[1], reg[2]
        if abs(dz) < 1e-15:                                     # droite horizontale : à gauche de +y, z > q_z
            return [(-math.inf, math.inf)] if (zm - qz) * dy > 0.0 else []
        yb_ = y_demi(reg[1], reg[2], z)
        return [(-math.inf, yb_)] if dz > 0.0 else [(yb_, math.inf)]

    def matiere(z, zm):
        res = []
        for rp, outils in pieces:
            a = intervalles(rp, z, zm)
            if not a:
                continue
            ts = [x for x in (intervalles(t, z, zm) for t in outils) if x]
            res.append(_moins(a, _union(ts)) if ts else a)
        return _union(res)

    def f(z, ivs):
        a = sum(y1 - y0 for y0, y1 in ivs)
        qy = sum((y1 * y1 - y0 * y0) / 2.0 for y0, y1 in ivs)
        jyy = sum((y1 ** 3 - y0 ** 3) / 3.0 for y0, y1 in ivs)
        return (a, qy, z * a, jyy, z * z * a, z * qy)

    def abscisses(z):
        """L'abscisse, à la hauteur z, de chaque bord qui traverse la bande (toujours dans le même ordre)."""
        return [y_bord(a, z) for r in actives for a in actives[r]] + [y_demi(q, d, z) for _, q, d in demis]

    def fibres(u, zm, v, ivs):
        """Les fibres de la bande : ses deux hauteurs, et les bouts des deux DROITES qui bordent la matière à gauche et à droite.
        (24/12/2026) Avant, elles se lisaient sur les intervalles du bout : une pointe taillée par un outil y est un intervalle nul,
        que l'arrondi perdait ; et le copeau d'arrondi laissé par un outil qui affleure la pièce passait pour sa face (``COPEAU``)."""
        larges = [iv for iv in ivs if iv[1] - iv[0] > copeau]
        if v - u <= copeau or not larges:
            return
        ext[2], ext[3] = min(ext[2], u), max(ext[3], v)
        for p, m, q in zip(abscisses(u), abscisses(zm), abscisses(v)):
            if m == larges[0][0]:
                ext[0] = min(ext[0], p, q)
            if m == larges[-1][1]:
                ext[1] = max(ext[1], p, q)

    def croisements(za, zb):
        """Les hauteurs, dans la bande, où deux bords de formes différentes se croisent."""
        bords = [(r, y_bord(a, za), y_bord(a, zb)) for r in actives for a in actives[r]]
        bords += [(r, y_demi(q, d, za), y_demi(q, d, zb)) for r, q, d in demis]
        out = set()
        for i in range(len(bords)):
            ri, a0, a1 = bords[i]
            for j in range(i + 1, len(bords)):
                rj, b0, b1 = bords[j]
                if ri == rj:
                    continue
                d0, d1 = a0 - b0, a1 - b1
                if d0 * d1 < 0.0:
                    out.add(za + (zb - za) * d0 / (d0 - d1))
        return sorted(z for z in out if za < z < zb)

    k = 0
    for za, zb in zip(zs, zs[1:]):
        if zb <= za:
            continue
        while k < len(aretes) and aretes[k][0] <= za:
            actives[aretes[k][4]].append(aretes[k])
            k += 1
        for r in actives:
            if actives[r]:
                actives[r] = [a for a in actives[r] if a[1] > za]
        bornes = [za] + croisements(za, zb) + [zb]
        for u, v in zip(bornes, bornes[1:]):
            if v <= u:
                continue
            zm = 0.5 * (u + v)
            im = matiere(zm, zm)
            f0, f1, f2 = f(u, matiere(u, zm)), f(zm, im), f(v, matiere(v, zm))
            fibres(u, zm, v, im)
            h = (v - u) / 6.0
            for j in range(6):
                tot[j] += h * (f0[j] + 4.0 * f1[j] + f2[j])
    A, Qy, Qz, Jyy, Jzz, Jyz = tot
    if not A > 0.0:
        return {"n": n_tour, "A": 0.0}
    yg, zg = Qy / A, Qz / A
    Iy, Iz, Iyz = Jzz - A * zg * zg, Jyy - A * yg * yg, Jyz - A * yg * zg
    return {"n": n_tour, "A": A, "yG": yg + o[0], "zG": zg + o[1], "Iy": Iy, "Iz": Iz, "Iyz": Iyz,
            "Wel_y_haut": Iy / (ext[3] - zg), "Wel_y_bas": Iy / (zg - ext[2]),
            "Wel_z_droite": Iz / (ext[1] - yg), "Wel_z_gauche": Iz / (yg - ext[0]),
            "boite": [ext[0] + o[0], ext[1] + o[0], ext[2] + o[1], ext[3] + o[1]], "arcs_plats": any(c.plat for c in cercles)}


def convergence(modele, exact: Dict, tours: Sequence[int] = TOURS) -> Dict:
    """Le polygone fin à plusieurs finesses, ses écarts au calcul exact, l'extrapolation de Richardson et le verdict."""
    lignes = []
    for n in tours:
        v = polygone_fin(modele, n)
        v["ecarts"] = _ecarts(v, exact)
        lignes.append(v)
    rich = None
    if len(lignes) >= 2 and lignes[-1].get("A") and lignes[-2].get("A"):
        a, b = lignes[-2], lignes[-1]
        q = (b["n"] / a["n"]) ** 2
        rich = {k: (q * b[k] - a[k]) / (q - 1.0) for k in GRANDEURS}
        rich["ecarts"] = _ecarts(rich, exact)
    dernier = lignes[-1].get("ecarts") or {}
    pire = max((e for k, e in dernier.items() if e is not None and k in ("A", "Iy", "Iz", "Wel_y_haut", "Wel_y_bas",
                                                                        "Wel_z_droite", "Wel_z_gauche")), default=None)
    # (24/12/2026) sous l'écart d'une forme fermée, il n'y a plus que l'arrondi, qui ne décroît pas : une section sans arc est exacte
    # dès 64 côtés, et la note disait « NE CONVERGE PAS »
    decroit = all((lignes[i + 1]["ecarts"]["A"] or 0.0) <= max((lignes[i]["ecarts"]["A"] or 0.0) * 1.0001, SEUIL_FERMEE)
                  for i in range(len(lignes) - 1)) if all(li.get("ecarts") for li in lignes) else False
    return {"methode": "polygone inscrit (n côtés par tour) et bandes horizontales, Simpson entre deux sommets ; rien de "
                       "commun avec le calcul exact que les formes placées",
            "lignes": lignes, "richardson": rich, "ecart_max": pire, "converge": bool(decroit and pire is not None and pire <= SEUIL_POLYGONE),
            "seuil": SEUIL_POLYGONE}


# ================================================================================================ le contrôle complet
def controler(document: Dict, exact: Optional[Dict] = None, tours: Sequence[int] = TOURS) -> Dict:
    """Le contrôle indépendant d'une section : {"polygone": convergence du polygone fin, "forme_fermee": le cas reconnu
    ou None, "tenu": les deux contrôles tiennent}. ``exact`` : le résultat de rdm/section_libre.calculer (recalculé s'il
    manque)."""
    if exact is None:
        exact = SL.calculer(document)
    if not exact.get("ok"):
        return {"polygone": None, "forme_fermee": None, "tenu": False, "raison": "section refusée : rien à contrôler"}
    m = SL.Modele(document)
    ref = {k: exact[k] for k in GRANDEURS}
    ref["taille"] = m.arrangement.taille
    poly = convergence(m, ref, tours)
    ff = FF.forme_fermee(document, ref)
    return {"polygone": poly, "forme_fermee": ff, "tenu": bool(poly["converge"] and (ff is None or ff["tenu"]))}
