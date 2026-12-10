# -*- coding: utf-8 -*-
"""L'ÉVALUATION EXACTE DE LA FRONTIÈRE d'une matière définie par union, soustraction et coupe de régions primitives
(contours de segments et d'arcs, demi-plans) — la géométrie que le calcul, le dessin et la note exploitent ensemble.

LA MÉTHODE (un « arrangement » des arêtes, puis un classement) :
  1. toutes les arêtes de toutes les régions sont COUPÉES à leurs points communs (rdm/geometrie_intersections.py :
     croisements, contacts, tangences, chevauchements colinéaires et co-circulaires) ; les points plus proches que la
     tolérance sont un même SOMMET ;
  2. les morceaux géométriquement IDENTIQUES (mêmes sommets, même milieu) forment un GROUPE : une arête commune à deux
     régions n'est qu'un morceau (DÉDOUBLONNAGE) ;
  3. pour chaque groupe, l'appartenance à chaque région de part et d'autre du morceau est connue EXACTEMENT : pour une
     région dont la frontière porte le morceau, par son orientation (la région est à gauche de ses arêtes) ; pour les
     autres, par le nombre d'enroulement au milieu du morceau (rayon horizontal, règle demi-ouverte : un sommet posé sur
     le rayon ne compte qu'une fois). Aucun point « décalé » n'est inventé ;
  4. l'expression de la matière (une fonction des appartenances, fournie par l'appelant) est évaluée à gauche et à
     droite : un morceau qui SÉPARE matière et vide est gardé, orienté matière à GAUCHE ; les autres disparaissent
     (frontières internes d'une union, outil hors de la matière, trou déjà vide…) ;
  5. les morceaux gardés sont ASSEMBLÉS en boucles (à chaque sommet, le virage le plus à gauche : la matière reste
     longée), puis les morceaux voisins alignés ou sur le même cercle sont refondus (dessin et note).

L'étape 1-3 est faite UNE fois (``Arrangement``) ; le classement (``Arrangement.matiere``) se rejoue pour toute
expression — l'effet de chaque opération de l'historique se mesure sans recouper les arêtes.

TOLÉRANCE NOMMÉE : ``TOLERANCE_RELATIVE`` × la taille du modèle (la plus grande dimension de la boîte des régions
fermées) = la longueur ``tol`` sous laquelle deux points, deux droites ou deux cercles sont confondus. Les données d'un
bureau d'études sont au dixième de millimètre : 10⁻⁹ × 1 000 mm = 1 µm·10⁻³, très au-dessus du bruit de l'arithmétique
(10⁻¹³ mm) et très au-dessous de toute épaisseur réelle.
"""
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import geometrie_plane as GP
from .geometrie_intersections import boites_se_touchent, intersections

TOLERANCE_RELATIVE = 1e-9
# la distance des points de visée qui départagent les arêtes à un sommet (virage le plus à gauche), relative au modèle
VISEE_RELATIVE = 1e-4


# ================================================================================================ une région primitive
class Region:
    """Une région primitive : des contours fermés (la région à GAUCHE de chaque arête : extérieur trigonométrique, trous
    horaires) ou un DEMI-PLAN (la région à gauche de la droite (point, direction))."""

    def __init__(self, contours: Sequence[Sequence] = (), demi_plan: Optional[Tuple[GP.Point, GP.Point]] = None):
        self.contours = [list(c) for c in contours]
        self.demi_plan = demi_plan
        self.aretes = [e for c in self.contours for e in c]
        self.boite = GP.boite(self.aretes) if self.aretes else None
        self._monotones = _monotones(self.aretes)

    def enroulement(self, p: GP.Point) -> int:
        """Le nombre d'enroulement des contours autour de p (rayon horizontal vers +y, règle demi-ouverte)."""
        b = self.boite
        if b is None or p[0] > b[1] or p[1] < b[2] or p[1] > b[3]:
            return 0
        py, pz = p
        w = 0
        for ya, za, yb, zb, arc in self._monotones:
            if (za > pz) != (zb > pz):
                if arc is None:
                    y = ya + (pz - za) * (yb - ya) / (zb - za)
                else:
                    cy, cz, r, cote = arc
                    y = cy + cote * math.sqrt(max(r * r - (pz - cz) ** 2, 0.0))
                if y > py:
                    w += 1 if zb > za else -1
        return w

    def contient(self, p: GP.Point) -> bool:
        if self.demi_plan is not None:
            (qy, qz), (dy, dz) = self.demi_plan
            return dy * (p[1] - qz) - dz * (p[0] - qy) > 0.0
        return self.enroulement(p) != 0


def _monotones(aretes: Sequence) -> List[Tuple]:
    """Les arêtes découpées en morceaux MONOTONES en z (un arc aux angles π/2 et 3π/2) : (y_a, z_a, y_b, z_b, arc) où arc
    = None pour un segment, (centre y, centre z, rayon, côté ±1 du centre) pour un arc."""
    out = []
    for e in aretes:
        if not e.est_arc:
            out.append((e.a[0], e.a[1], e.b[0], e.b[1], None))
            continue
        us = sorted({u for t in (math.pi / 2.0, 3.0 * math.pi / 2.0)
                     for u in [e.contient_angle(t)] if u is not None and 0.0 < u < 1.0})
        bornes = [0.0] + us + [1.0]
        for k in range(len(bornes) - 1):
            pa, pb = e.point(bornes[k]), e.point(bornes[k + 1])
            tm = e.t0 + 0.5 * (bornes[k] + bornes[k + 1]) * e.dt
            out.append((pa[0], pa[1], pb[0], pb[1], (e.c[0], e.c[1], e.r, 1.0 if math.cos(tm) >= 0.0 else -1.0)))
    return out


# ================================================================================================ les sommets
class _Sommets:
    """Les sommets de l'arrangement : un point à moins de ``tol`` d'un sommet connu EST ce sommet (grille de pas tol)."""

    def __init__(self, tol: float):
        self.tol = tol
        self.points: List[GP.Point] = []
        self._grille: Dict[Tuple[int, int], List[int]] = {}

    def numero(self, p: GP.Point) -> int:
        h = self.tol
        i, j = math.floor(p[0] / h), math.floor(p[1] / h)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for k in self._grille.get((i + di, j + dj), ()):
                    q = self.points[k]
                    if math.hypot(p[0] - q[0], p[1] - q[1]) <= h:
                        return k
        self.points.append((float(p[0]), float(p[1])))
        self._grille.setdefault((i, j), []).append(len(self.points) - 1)
        return len(self.points) - 1


def _droite_dans_boite(q: GP.Point, d: GP.Point, b: Tuple[float, float, float, float]):
    """Le segment de la droite (q, d) intérieur à la boîte b (Liang-Barsky), orienté selon d ; None s'il n'y en a pas."""
    lo, hi = -math.inf, math.inf
    for k, (mn, mx) in enumerate(((b[0], b[1]), (b[2], b[3]))):
        if abs(d[k]) < 1e-300:
            if not mn <= q[k] <= mx:
                return None
            continue
        t1, t2 = (mn - q[k]) / d[k], (mx - q[k]) / d[k]
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    if not lo < hi:
        return None
    return GP.Segment((q[0] + lo * d[0], q[1] + lo * d[1]), (q[0] + hi * d[0], q[1] + hi * d[1]))


# ================================================================================================ l'arrangement
class Arrangement:
    """Les arêtes de toutes les régions, coupées, dédoublonnées et classées (voir l'en-tête)."""

    def __init__(self, regions: Sequence[Region], tol: Optional[float] = None):
        self.regions = list(regions)
        fermees = [r.boite for r in self.regions if r.boite is not None]
        if fermees:
            bb = (min(b[0] for b in fermees), max(b[1] for b in fermees), min(b[2] for b in fermees), max(b[3] for b in fermees))
        else:
            bb = (0.0, 0.0, 0.0, 0.0)
        self.boite_modele = bb
        self.taille = max(bb[1] - bb[0], bb[3] - bb[2], 1e-6)
        self.tol = tol if tol is not None else TOLERANCE_RELATIVE * self.taille
        marge = 0.05 * self.taille + 100.0 * self.tol
        cadre = (bb[0] - marge, bb[1] + marge, bb[2] - marge, bb[3] + marge)
        aretes: List[Tuple[object, int]] = []
        for i, r in enumerate(self.regions):
            if r.demi_plan is not None:
                s = _droite_dans_boite(r.demi_plan[0], r.demi_plan[1], cadre) if fermees else None
                if s is not None:
                    aretes.append((s, i))
            else:
                aretes.extend((e, i) for e in r.aretes)
        self.sommets = _Sommets(self.tol)
        self._morceaux = self._couper(aretes)
        self.groupes = self._grouper(self._morceaux)
        self._cotes = [self._appartenances(g) for g in self.groupes]

    # ---------------------------------------------------------------------------------------------- 1 · couper
    def _couper(self, aretes: Sequence[Tuple[object, int]]) -> List[Tuple[object, int, int, int]]:
        tol, S = self.tol, self.sommets
        coupes: List[List[Tuple[float, int]]] = [[(0.0, S.numero(e.a)), (1.0, S.numero(e.b))] for e, _ in aretes]
        boites = [e.boite() for e, _ in aretes]
        for k1 in range(len(aretes)):
            e1, i1 = aretes[k1]
            for k2 in range(k1 + 1, len(aretes)):
                e2, i2 = aretes[k2]
                if i1 == i2 or not boites_se_touchent(boites[k1], boites[k2], tol):
                    continue
                for s, u, p in intersections(e1, e2, tol):
                    n = S.numero(p)
                    coupes[k1].append((s, n))
                    coupes[k2].append((u, n))
        morceaux = []
        for (e, i), cs in zip(aretes, coupes):
            debut, fin = cs[0][1], cs[1][1]
            pos = [(0.0, debut), (1.0, fin)]
            for s, n in cs[2:]:
                if e.est_arc:                                   # la position, relue sur le sommet retenu
                    s = min(max(e.parametre(S.points[n]), 0.0), 1.0)
                pos.append((s, n))
            pos.sort(key=lambda x: x[0])
            ordre: List[Tuple[float, int]] = []
            for s, n in pos:
                if ordre and ordre[-1][1] == n:
                    continue
                ordre.append((s, n))
            if len(ordre) >= 2 and ordre[-1][1] != fin:         # (un sommet confondu avec la fin, rangé avant elle)
                ordre = [x for x in ordre if x[1] != fin] + [(1.0, fin)]
            for (s0, n0), (s1, n1) in zip(ordre, ordre[1:]):
                if n0 != n1 and s1 > s0:
                    morceaux.append((e.entre(s0, s1, S.points[n0], S.points[n1]), n0, n1, i))
        return morceaux

    # ---------------------------------------------------------------------------------------------- 2 · grouper
    def _grouper(self, morceaux) -> List[Dict]:
        par_cle: Dict[Tuple[int, int], List[Dict]] = {}
        groupes: List[Dict] = []
        for e, n0, n1, i in morceaux:
            m = e.milieu()
            cle = (min(n0, n1), max(n0, n1))
            for g in par_cle.get(cle, ()):
                if math.hypot(m[0] - g["milieu"][0], m[1] - g["milieu"][1]) <= self.tol:
                    g["membres"].append((i, n0 == g["n0"]))
                    break
            else:
                g = {"arete": e, "n0": n0, "n1": n1, "milieu": m, "membres": [(i, True)]}
                par_cle.setdefault(cle, []).append(g)
                groupes.append(g)
        return groupes

    # ---------------------------------------------------------------------------------------------- 3 · appartenances
    def _appartenances(self, g: Dict) -> Tuple[List[bool], List[bool]]:
        """(à gauche, à droite) du morceau : l'appartenance à chaque région."""
        delta: Dict[int, int] = {}
        for i, meme in g["membres"]:
            delta[i] = delta.get(i, 0) + (1 if meme else -1)
        gauche, droite = [], []
        for i, r in enumerate(self.regions):
            d = delta.get(i)
            if d is None:
                v = r.contient(g["milieu"])
                gauche.append(v)
                droite.append(v)
            elif d > 0:
                gauche.append(True)
                droite.append(False)
            elif d < 0:
                gauche.append(False)
                droite.append(True)
            else:                                                # aller et retour confondus : une fente d'épaisseur nulle
                v = r.contient(_decale(g["arete"], self.tol * 1e3))
                gauche.append(v)
                droite.append(v)
        return gauche, droite

    # ---------------------------------------------------------------------------------------------- 4 · classer
    def matiere(self, expression: Callable[[Sequence[bool]], bool]) -> List[Tuple[object, int, int]]:
        """Les morceaux qui séparent la matière du vide, orientés matière à gauche : [(arête, sommet de départ, d'arrivée)]."""
        out = []
        for g, (gauche, droite) in zip(self.groupes, self._cotes):
            mg, md = bool(expression(gauche)), bool(expression(droite))
            if mg == md:
                continue
            if mg:
                out.append((g["arete"], g["n0"], g["n1"]))
            else:
                out.append((g["arete"].inverse(), g["n1"], g["n0"]))
        return out

    # ---------------------------------------------------------------------------------------------- 5 · boucles
    def boucles(self, morceaux: Sequence[Tuple[object, int, int]]) -> List[Dict]:
        """Les boucles fermées de la frontière : [{"aretes", "A" (aire signée : > 0 extérieur, < 0 trou), "ouverte"}]."""
        sortants: Dict[int, List[int]] = {}
        for k, (_, n0, _) in enumerate(morceaux):
            sortants.setdefault(n0, []).append(k)
        utilise = [False] * len(morceaux)
        h = VISEE_RELATIVE * self.taille
        out = []
        for depart in range(len(morceaux)):
            if utilise[depart]:
                continue
            chaine, k, ouverte = [], depart, False
            while True:
                utilise[k] = True
                chaine.append(morceaux[k][0])
                e, _, n1 = morceaux[k]
                if n1 == morceaux[depart][1]:
                    break
                cands = [j for j in sortants.get(n1, ()) if not utilise[j]]
                if not cands:
                    ouverte = True
                    break
                k = _plus_a_gauche(e, [(j, morceaux[j][0]) for j in cands], h)
            aretes = fusionner(chaine, self.tol)
            out.append({"aretes": aretes, "A": GP.integrales(aretes, _centre(self.boite_modele))[0], "ouverte": ouverte})
        return out

    def evaluer(self, expression: Callable[[Sequence[bool]], bool]) -> Dict:
        """La frontière de la matière : morceaux, boucles et composantes (voir ``composantes``)."""
        morceaux = self.matiere(expression)
        bcl = self.boucles(morceaux)
        return {"morceaux": [m[0] for m in morceaux], "boucles": bcl, "composantes": composantes(bcl)}


def _centre(b) -> GP.Point:
    return (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]))


def _decale(e, d: float) -> GP.Point:
    """Un point à la distance d à GAUCHE du milieu de l'arête (secours d'une fente d'épaisseur nulle)."""
    m = e.milieu()
    t = e.direction(0.5)
    return (m[0] - d * t[1], m[1] + d * t[0])


def _visee(e, depuis_fin: bool, h: float) -> GP.Point:
    """La direction (unitaire) d'un point de l'arête situé à la distance ≈ h de son extrémité (début, ou fin)."""
    n = e.longueur()
    s = min(h / n, 0.5) if n > 0.0 else 0.5
    origine, cible = (e.b, e.point(1.0 - s)) if depuis_fin else (e.a, e.point(s))
    dy, dz = cible[0] - origine[0], cible[1] - origine[1]
    m = math.hypot(dy, dz) or 1.0
    return (dy / m, dz / m)


def _plus_a_gauche(entrant, candidats: Sequence[Tuple[int, object]], h: float) -> int:
    """Au sommet d'arrivée de ``entrant``, le candidat du virage le plus à gauche : le premier rencontré en tournant
    dans le sens horaire depuis la direction de retour (la matière, à gauche, reste longée)."""
    r = _visee(entrant, True, h)
    a_retour = math.atan2(r[1], r[0])
    meilleur, choix = None, candidats[0][0]
    for j, e in candidats:
        d = _visee(e, False, h)
        th = (a_retour - math.atan2(d[1], d[0])) % GP.DEUX_PI
        if th <= 1e-12:
            th += GP.DEUX_PI
        if meilleur is None or th < meilleur:
            meilleur, choix = th, j
    return choix


# ================================================================================================ refondre, regrouper
def _prolonge(e, f, tol: float) -> bool:
    """f prolonge-t-elle e (même droite, même sens ; ou même cercle, même sens, balayage total ≤ 2π) ?"""
    if e.est_arc != f.est_arc:
        return False
    if e.est_arc:
        return (math.hypot(e.c[0] - f.c[0], e.c[1] - f.c[1]) <= tol and abs(e.r - f.r) <= tol and e.dt * f.dt > 0.0
                and abs(e.dt + f.dt) <= GP.DEUX_PI + 1e-12)
    dy, dz = e.b[0] - e.a[0], e.b[1] - e.a[1]
    n = math.hypot(dy, dz)
    if n == 0.0:
        return False
    ecart = abs(dy * (f.b[1] - e.a[1]) - dz * (f.b[0] - e.a[0])) / n
    return ecart <= tol and dy * (f.b[0] - f.a[0]) + dz * (f.b[1] - f.a[1]) > 0.0


def _joindre(e, f):
    if e.est_arc:
        return GP.Arc(e.c, e.r, e.t0, e.dt + f.dt, e.a, f.b)
    return GP.Segment(e.a, f.b)


def fusionner(aretes: Sequence, tol: float) -> List:
    """Les arêtes d'une boucle, les voisines alignées (ou sur le même cercle, même sens) refondues en une."""
    out: List = []
    for e in aretes:
        if out and _prolonge(out[-1], e, tol):
            out[-1] = _joindre(out[-1], e)
        else:
            out.append(e)
    while len(out) > 1 and _prolonge(out[-1], out[0], tol):
        out[0] = _joindre(out.pop(), out[0])
    return out


def composantes(boucles: Sequence[Dict]) -> List[Dict]:
    """Les morceaux de matière : chaque boucle extérieure (aire > 0) avec ses trous (aire < 0) — un trou va à la plus
    petite boucle extérieure qui le contient (un îlot dans un trou est sa propre composante)."""
    ext = sorted((k for k, b in enumerate(boucles) if b["A"] > 0.0), key=lambda k: boucles[k]["A"])
    regions = {k: Region([boucles[k]["aretes"]]) for k in ext}
    out = {k: {"exterieur": k, "trous": [], "A": boucles[k]["A"]} for k in ext}
    for k, b in enumerate(boucles):
        if b["A"] >= 0.0 or not b["aretes"]:
            continue
        m = b["aretes"][0].milieu()
        for j in ext:
            if regions[j].enroulement(m) != 0:
                out[j]["trous"].append(k)
                out[j]["A"] += b["A"]
                break
    return [out[k] for k in sorted(out, key=lambda k: -boucles[k]["A"])]
