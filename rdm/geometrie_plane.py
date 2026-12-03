# -*- coding: utf-8 -*-
"""GÉOMÉTRIE PLANE EXACTE : les deux primitives d'une frontière (segment et arc de cercle), leur placement (translation,
rotation, miroir) et leurs INTÉGRALES DE GREEN EXACTES — aucun arc n'est discrétisé.

Repère : y horizontal vers la droite, z vertical vers le haut ; un angle se compte depuis +y, sens trigonométrique.
Unités : mm, mm², mm³, mm⁴. Bibliothèque standard seule (le site exécute ce moteur dans le navigateur).

UNE ARÊTE est orientée, de ``a`` vers ``b``. Un contour de matière laisse la matière à GAUCHE : extérieur dans le sens
trigonométrique, trou dans le sens horaire.

Un ARC est donné par son centre ``c``, son rayon ``r``, son angle de départ ``t0`` et son BALAYAGE SIGNÉ ``dt`` (positif :
sens trigonométrique ; |dt| ≤ 2π). Ses extrémités ``a`` et ``b`` sont gardées telles quelles : deux arêtes voisines partagent
EXACTEMENT le même sommet, et le polygone des sommets se referme au bit près.

LES INTÉGRALES (``integrales``) : A = ∫dA, Qy = ∫y dA, Qz = ∫z dA, Jyy = ∫y² dA, Jzz = ∫z² dA, Jyz = ∫yz dA, rapportées à
une origine O choisie (le centre de la boîte du modèle : pas de grands nombres qui se retranchent).
  - segment : la formule de Green du polygone (la même que rdm/sections.integrales), écrite pour une arête ;
  - arc : la CORDE (formule du segment) PLUS le SEGMENT CIRCULAIRE signé compris entre la corde et l'arc, en forme fermée :
    secteur (intégrales polaires) moins triangle (centre, a, b). La boucle « arc puis corde retour » est fermée : son
    intégrale ne dépend pas de la forme différentielle choisie, c'est une intégrale de surface. Exact pour tout balayage.
La somme sur un contour fermé donne les intégrales de la surface entourée, signées par l'orientation.

LE DÉCOUPAGE PAR UNE DROITE HORIZONTALE (``morceaux_au_dessus`` et ``integrales_dz``) sert au module plastique : avec les
formes « en dz » de Green (A = ∮ y dz, Qz = ∮ y·z dz), la corde de fermeture posée SUR la droite z = c ne compte pas (dz = 0) ;
il suffit donc d'intégrer les morceaux de la frontière situés au-dessus, sans reconstruire de contour.
"""
import math
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]
MOMENTS = ("A", "Qy", "Qz", "Jyy", "Jzz", "Jyz")
DEUX_PI = 2.0 * math.pi


# ================================================================================================ le placement
class Placement:
    """Le placement d'une forme : miroir (y → −y en repère local), puis rotation ``angle`` (radians, sens
    trigonométrique) autour de l'origine locale, puis translation (ty ; tz). Un point local x devient
    T + R(angle)·M^miroir·x."""
    __slots__ = ("ty", "tz", "angle", "miroir", "_c", "_s")

    def __init__(self, ty: float = 0.0, tz: float = 0.0, angle: float = 0.0, miroir: bool = False):
        self.ty, self.tz, self.angle, self.miroir = float(ty), float(tz), float(angle), bool(miroir)
        self._c, self._s = math.cos(self.angle), math.sin(self.angle)

    def vecteur(self, v: Point) -> Point:
        y, z = v
        if self.miroir:
            y = -y
        return (self._c * y - self._s * z, self._s * y + self._c * z)

    def point(self, p: Point) -> Point:
        y, z = self.vecteur(p)
        return (self.ty + y, self.tz + z)

    def angle_polaire(self, t: float) -> float:
        """L'image d'une direction d'angle t : π − t sous le miroir, puis + angle."""
        return (math.pi - t if self.miroir else t) + self.angle

    def apres(self, premier: "Placement") -> "Placement":
        """Le placement « premier, puis self » : self(premier(x))."""
        ty, tz = self.point((premier.ty, premier.tz))
        angle = self.angle + (-premier.angle if self.miroir else premier.angle)
        return Placement(ty, tz, angle, self.miroir != premier.miroir)

    def inverse(self) -> "Placement":
        """Le placement réciproque : x = M^m·R(−angle)·(y − T)."""
        a = self.angle if self.miroir else -self.angle
        t = Placement(0.0, 0.0, a, self.miroir).vecteur((self.ty, self.tz))
        return Placement(-t[0], -t[1], a, self.miroir)

    @staticmethod
    def rotation_autour(centre: Point, angle: float) -> "Placement":
        """La rotation d'angle ``angle`` (radians) autour du point ``centre``."""
        c, s = math.cos(angle), math.sin(angle)
        return Placement(centre[0] - (c * centre[0] - s * centre[1]), centre[1] - (s * centre[0] + c * centre[1]), angle)

    @staticmethod
    def symetrie_axe(point: Point, angle: float) -> "Placement":
        """La symétrie par rapport à la droite passant par ``point``, de direction ``angle`` (radians) :
        S = R(2·angle + π)·M autour de ce point."""
        rot = 2.0 * angle + math.pi
        s = Placement(0.0, 0.0, rot, True)
        img = s.point(point)
        return Placement(point[0] - img[0], point[1] - img[1], rot, True)


# ================================================================================================ intégrales d'une corde
def _corde(y0: float, z0: float, y1: float, z1: float) -> Tuple[float, ...]:
    """Green pour UNE arête droite (polygone : somme sur les côtés), coordonnées déjà rapportées à l'origine."""
    c = y0 * z1 - y1 * z0
    return (c / 2.0,
            (y0 + y1) * c / 6.0,
            (z0 + z1) * c / 6.0,
            (y0 * y0 + y0 * y1 + y1 * y1) * c / 12.0,
            (z0 * z0 + z0 * z1 + z1 * z1) * c / 12.0,
            (2.0 * y0 * z0 + y0 * z1 + y1 * z0 + 2.0 * y1 * z1) * c / 24.0)


def _corde_dz(y0: float, z0: float, y1: float, z1: float) -> Tuple[float, float]:
    """Formes « en dz » sur une arête droite : A = ∫ y dz, Qz = ∫ y·z dz (une arête horizontale ne compte pas)."""
    dz = z1 - z0
    return (dz * (y0 + y1) / 2.0, dz * (2.0 * y0 * z0 + y0 * z1 + y1 * z0 + 2.0 * y1 * z1) / 6.0)


def _segment_circulaire(r: float, t0: float, dt: float) -> Tuple[float, ...]:
    """Les intégrales SIGNÉES (rapportées au centre du cercle) du segment circulaire compris entre l'arc (t0 → t0 + dt)
    et sa corde : secteur moins triangle (centre, a, b). Signe : celui de dt."""
    t1 = t0 + dt
    s0, c0, s1, c1 = math.sin(t0), math.cos(t0), math.sin(t1), math.cos(t1)
    r2 = r * r
    r3, r4 = r2 * r, r2 * r2
    d2 = 2.0 * math.cos(t0 + t1) * math.sin(dt)             # sin 2t1 − sin 2t0
    secteur = (r2 * dt / 2.0,
               r3 / 3.0 * (s1 - s0),
               r3 / 3.0 * (c0 - c1),
               r4 / 4.0 * (dt / 2.0 + d2 / 4.0),
               r4 / 4.0 * (dt / 2.0 - d2 / 4.0),
               r4 / 8.0 * (s1 * s1 - s0 * s0))
    y0, z0, y1, z1 = r * c0, r * s0, r * c1, r * s1
    triangle = _corde(y0, z0, y1, z1)                      # les côtés passant par le centre ne comptent pas
    return tuple(a - b for a, b in zip(secteur, triangle))


def _transporter(m: Sequence[float], cy: float, cz: float) -> Tuple[float, ...]:
    """Des intégrales rapportées à un point P (le centre d'un cercle) vers celles rapportées à l'origine O, P étant
    en (cy ; cz) depuis O : y → y + cy, z → z + cz."""
    A, Qy, Qz, Jyy, Jzz, Jyz = m
    return (A, Qy + cy * A, Qz + cz * A, Jyy + 2.0 * cy * Qy + cy * cy * A, Jzz + 2.0 * cz * Qz + cz * cz * A,
            Jyz + cy * Qz + cz * Qy + cy * cz * A)


def _angle_dans(t: float, t0: float, dt: float, tol_angle: float) -> Optional[float]:
    """La position (0 à 1) de la direction t sur l'arc (t0 ; dt), à ``tol_angle`` près ; None si elle n'y est pas."""
    if abs(dt) >= DEUX_PI - tol_angle:
        d = ((t - t0) if dt > 0 else (t0 - t)) % DEUX_PI
        return d / abs(dt)
    d = ((t - t0) if dt > 0 else (t0 - t)) % DEUX_PI
    if d <= abs(dt) + tol_angle:
        return min(d / abs(dt), 1.0)
    if d >= DEUX_PI - tol_angle:
        return 0.0
    return None


# ================================================================================================ le segment
class Segment:
    """Une arête droite orientée de ``a`` vers ``b``."""
    __slots__ = ("a", "b")
    est_arc = False

    def __init__(self, a: Point, b: Point):
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))

    def __repr__(self):
        return f"Segment({self.a}, {self.b})"

    def point(self, s: float) -> Point:
        if s <= 0.0:
            return self.a
        if s >= 1.0:
            return self.b
        return (self.a[0] + s * (self.b[0] - self.a[0]), self.a[1] + s * (self.b[1] - self.a[1]))

    def milieu(self) -> Point:
        return self.point(0.5)

    def longueur(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    def direction(self, s: float = 0.0) -> Point:
        n = self.longueur() or 1.0
        return ((self.b[0] - self.a[0]) / n, (self.b[1] - self.a[1]) / n)

    def inverse(self) -> "Segment":
        return Segment(self.b, self.a)

    def boite(self) -> Tuple[float, float, float, float]:
        return (min(self.a[0], self.b[0]), max(self.a[0], self.b[0]), min(self.a[1], self.b[1]), max(self.a[1], self.b[1]))

    def placer(self, p: Placement) -> "Segment":
        return Segment(p.point(self.a), p.point(self.b))

    def parametre(self, q: Point) -> float:
        dy, dz = self.b[0] - self.a[0], self.b[1] - self.a[1]
        n2 = dy * dy + dz * dz
        return 0.0 if n2 == 0.0 else ((q[0] - self.a[0]) * dy + (q[1] - self.a[1]) * dz) / n2

    def entre(self, s0: float, s1: float, pa: Point, pb: Point) -> "Segment":
        """Le morceau de s0 à s1, d'extrémités imposées pa et pb (les sommets partagés)."""
        return Segment(pa, pb)

    def integrales(self, oy: float = 0.0, oz: float = 0.0) -> Tuple[float, ...]:
        return _corde(self.a[0] - oy, self.a[1] - oz, self.b[0] - oy, self.b[1] - oz)

    def integrales_dz(self, oy: float = 0.0, oz: float = 0.0) -> Tuple[float, float]:
        return _corde_dz(self.a[0] - oy, self.a[1] - oz, self.b[0] - oy, self.b[1] - oz)

    def extremum(self, uy: float, uz: float) -> Tuple[float, List[Point]]:
        """Le maximum de u·p sur l'arête et les points qui l'atteignent."""
        va, vb = uy * self.a[0] + uz * self.a[1], uy * self.b[0] + uz * self.b[1]
        if va > vb:
            return va, [self.a]
        if vb > va:
            return vb, [self.b]
        return va, [self.a, self.b]

    def coupes_horizontales(self, c: float) -> List[float]:
        """Les positions (0 à 1, extrémités exclues) où l'arête traverse la droite z = c."""
        za, zb = self.a[1], self.b[1]
        if (za - c) * (zb - c) < 0.0:
            return [(c - za) / (zb - za)]
        return []

    def echanger(self) -> "Segment":
        """L'image par l'échange y ↔ z (une symétrie : l'orientation des contours s'inverse)."""
        return Segment((self.a[1], self.a[0]), (self.b[1], self.b[0]))


# ================================================================================================ l'arc
class Arc:
    """Un arc de centre ``c``, de rayon ``r``, de l'angle ``t0`` sur un balayage signé ``dt`` (radians, |dt| ≤ 2π)."""
    __slots__ = ("c", "r", "t0", "dt", "a", "b")
    est_arc = True

    def __init__(self, c: Point, r: float, t0: float, dt: float, a: Optional[Point] = None, b: Optional[Point] = None):
        self.c = (float(c[0]), float(c[1]))
        self.r, self.t0, self.dt = float(r), float(t0), float(dt)
        self.a = (float(a[0]), float(a[1])) if a is not None else self._sur(self.t0)
        self.b = (float(b[0]), float(b[1])) if b is not None else self._sur(self.t0 + self.dt)

    def __repr__(self):
        return f"Arc(c={self.c}, r={self.r}, t0={math.degrees(self.t0):.6g}°, dt={math.degrees(self.dt):.6g}°)"

    def _sur(self, t: float) -> Point:
        return (self.c[0] + self.r * math.cos(t), self.c[1] + self.r * math.sin(t))

    def point(self, s: float) -> Point:
        if s <= 0.0:
            return self.a
        if s >= 1.0:
            return self.b
        return self._sur(self.t0 + s * self.dt)

    def milieu(self) -> Point:
        return self._sur(self.t0 + 0.5 * self.dt)

    def longueur(self) -> float:
        return self.r * abs(self.dt)

    def direction(self, s: float = 0.0) -> Point:
        t = self.t0 + s * self.dt
        sg = 1.0 if self.dt >= 0 else -1.0
        return (-sg * math.sin(t), sg * math.cos(t))

    def inverse(self) -> "Arc":
        return Arc(self.c, self.r, self.t0 + self.dt, -self.dt, self.b, self.a)

    def contient_angle(self, t: float, tol_angle: float = 0.0) -> Optional[float]:
        return _angle_dans(t, self.t0, self.dt, tol_angle)

    def boite(self) -> Tuple[float, float, float, float]:
        ys, zs = [self.a[0], self.b[0]], [self.a[1], self.b[1]]
        for k in range(4):
            t = k * math.pi / 2.0
            if _angle_dans(t, self.t0, self.dt, 0.0) is not None:
                p = self._sur(t)
                ys.append(p[0])
                zs.append(p[1])
        return (min(ys), max(ys), min(zs), max(zs))

    def placer(self, p: Placement) -> "Arc":
        return Arc(p.point(self.c), self.r, p.angle_polaire(self.t0), -self.dt if p.miroir else self.dt,
                   p.point(self.a), p.point(self.b))

    def parametre(self, q: Point) -> float:
        t = math.atan2(q[1] - self.c[1], q[0] - self.c[0])
        d = ((t - self.t0) if self.dt > 0 else (self.t0 - t)) % DEUX_PI
        if abs(self.dt) < DEUX_PI and d > abs(self.dt) + 0.5 * (DEUX_PI - abs(self.dt)):
            d -= DEUX_PI                                   # juste avant le départ : légèrement négatif
        return d / abs(self.dt) if self.dt else 0.0

    def entre(self, s0: float, s1: float, pa: Point, pb: Point) -> "Arc":
        """Le morceau de s0 à s1, d'extrémités imposées pa et pb (les sommets partagés)."""
        return Arc(self.c, self.r, self.t0 + s0 * self.dt, (s1 - s0) * self.dt, pa, pb)

    def integrales(self, oy: float = 0.0, oz: float = 0.0) -> Tuple[float, ...]:
        corde = _corde(self.a[0] - oy, self.a[1] - oz, self.b[0] - oy, self.b[1] - oz)
        seg = _transporter(_segment_circulaire(self.r, self.t0, self.dt), self.c[0] - oy, self.c[1] - oz)
        return tuple(x + y for x, y in zip(corde, seg))

    def integrales_dz(self, oy: float = 0.0, oz: float = 0.0) -> Tuple[float, float]:
        A, _, Qz, _, _, _ = _transporter(_segment_circulaire(self.r, self.t0, self.dt), self.c[0] - oy, self.c[1] - oz)
        ca, cq = _corde_dz(self.a[0] - oy, self.a[1] - oz, self.b[0] - oy, self.b[1] - oz)
        return (A + ca, Qz + cq)

    def extremum(self, uy: float, uz: float) -> Tuple[float, List[Point]]:
        """Le maximum de u·p sur l'arc : aux extrémités, ou au point du cercle de direction u s'il est dans l'arc."""
        cands = [self.a, self.b]
        n = math.hypot(uy, uz)
        if n > 0.0 and _angle_dans(math.atan2(uz, uy), self.t0, self.dt, 0.0) is not None:
            cands.append(self._sur(math.atan2(uz, uy)))
        vals = [uy * p[0] + uz * p[1] for p in cands]
        m = max(vals)
        return m, [p for p, v in zip(cands, vals) if v == m]

    def coupes_horizontales(self, c: float) -> List[float]:
        """Les positions (0 à 1, extrémités exclues) où l'arc traverse la droite z = c (tangence exclue)."""
        s = (c - self.c[1]) / self.r if self.r else 2.0
        if not -1.0 < s < 1.0:
            return []
        out = []
        for t in (math.asin(s), math.pi - math.asin(s)):
            u = _angle_dans(t, self.t0, self.dt, 0.0)
            if u is not None and 0.0 < u < 1.0:
                out.append(u)
        return sorted(out)

    def echanger(self) -> "Arc":
        """L'image par l'échange y ↔ z : un angle t devient π/2 − t, le balayage change de signe."""
        return Arc((self.c[1], self.c[0]), self.r, math.pi / 2.0 - self.t0, -self.dt, (self.a[1], self.a[0]), (self.b[1], self.b[0]))



# ================================================================================================ sur plusieurs arêtes
def integrales(aretes: Sequence, origine: Point = (0.0, 0.0)) -> Tuple[float, ...]:
    """La somme des intégrales des arêtes (contours fermés : intégrales de la surface, signées)."""
    tot = [0.0] * 6
    for e in aretes:
        for k, v in enumerate(e.integrales(origine[0], origine[1])):
            tot[k] += v
    return tuple(tot)


def boite(aretes: Sequence) -> Tuple[float, float, float, float]:
    """(y_min, y_max, z_min, z_max) exacts (les arcs comptent leurs points extrêmes)."""
    bs = [e.boite() for e in aretes]
    if not bs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(b[0] for b in bs), max(b[1] for b in bs), min(b[2] for b in bs), max(b[3] for b in bs))


def extremum(aretes: Sequence, uy: float, uz: float, tol: float = 0.0) -> Tuple[float, List[Point]]:
    """Le maximum de u·p sur les arêtes et les points (distincts à ``tol`` près) qui l'atteignent à ``tol`` près."""
    meilleurs: List[Tuple[float, Point]] = []
    for e in aretes:
        v, pts = e.extremum(uy, uz)
        meilleurs.extend((v, p) for p in pts)
    if not meilleurs:
        raise ValueError("aucune arête")
    m = max(v for v, _ in meilleurs)
    pts: List[Point] = []
    for v, p in meilleurs:
        if v >= m - tol and all(math.hypot(p[0] - q[0], p[1] - q[1]) > tol for q in pts):
            pts.append(p)
    return m, pts


def morceaux_au_dessus(aretes: Sequence, c: float) -> List:
    """Les morceaux des arêtes situés dans le demi-plan z ≥ c (découpage exact des segments et des arcs). Les points de
    coupe sont posés EXACTEMENT sur la droite (z = c) : la corde de fermeture, horizontale, ne compte pas en dz."""
    out = []
    for e in aretes:
        us = e.coupes_horizontales(c)
        bornes = [0.0] + us + [1.0]
        pts = [e.a] + [_sur_droite(e.point(u), c) for u in us] + [e.b]
        for k in range(len(bornes) - 1):
            m = e.point(0.5 * (bornes[k] + bornes[k + 1])) if e.est_arc else (
                0.5 * (pts[k][0] + pts[k + 1][0]), 0.5 * (pts[k][1] + pts[k + 1][1]))
            if m[1] >= c:
                out.append(e if len(bornes) == 2 else e.entre(bornes[k], bornes[k + 1], pts[k], pts[k + 1]))
    return out


def _sur_droite(p: Point, c: float) -> Point:
    return (p[0], c)


def integrales_dz(aretes: Sequence, origine: Point = (0.0, 0.0)) -> Tuple[float, float]:
    """(A, Qz) par les formes en dz de Green, sur des morceaux de frontière (voir l'en-tête)."""
    A = Q = 0.0
    for e in aretes:
        a, q = e.integrales_dz(origine[0], origine[1])
        A += a
        Q += q
    return A, Q


# ================================================================================================ arcs en bulge
def arc_par_bulge(a: Point, b: Point, bulge: float):
    """L'arête de a à b de « bulge » tan(θ/4) (polyligne DXF) : θ angle au centre signé (positif : sens
    trigonométrique) ; bulge nul : un segment."""
    if bulge == 0.0:
        return Segment(a, b)
    dy, dz = b[0] - a[0], b[1] - a[1]
    corde = math.hypot(dy, dz)
    if corde == 0.0:
        raise ValueError("deux sommets confondus sous un arc")
    theta = 4.0 * math.atan(bulge)
    k = (1.0 - bulge * bulge) / (4.0 * bulge)              # (corde/2)·cot(θ/2) / corde
    cy, cz = 0.5 * (a[0] + b[0]) - dz * k, 0.5 * (a[1] + b[1]) + dy * k
    r = corde * (1.0 + bulge * bulge) / (4.0 * abs(bulge))
    return Arc((cy, cz), r, math.atan2(a[1] - cz, a[0] - cy), theta, a, b)


def bulge(e) -> float:
    """Le « bulge » d'une arête : tan(θ/4), 0 pour un segment."""
    return math.tan(e.dt / 4.0) if e.est_arc else 0.0


def cercle(centre: Point, r: float, sens: int = 1) -> List[Arc]:
    """Un cercle complet en DEUX demi-arcs (départ à 0 rad), sens +1 trigonométrique, −1 horaire."""
    a0 = Arc(centre, r, 0.0, sens * math.pi)
    a1 = Arc(centre, r, sens * math.pi, sens * math.pi, a0.b, a0.a)
    return [a0, a1]


def contour_placer(aretes: Sequence, p: Placement) -> List:
    """Les arêtes d'un contour fermé, placées ; sous un miroir, le contour est retourné (la matière reste à gauche)."""
    out = [e.placer(p) for e in aretes]
    if p.miroir:
        out = [e.inverse() for e in reversed(out)]
    return out


def vers_dict(e) -> dict:
    """Une arête pour l'écran et la note (mm, degrés)."""
    if not e.est_arc:
        return {"type": "segment", "de": list(e.a), "a": list(e.b)}
    return {"type": "arc", "de": list(e.a), "a": list(e.b), "centre": list(e.c), "rayon": e.r,
            "debut": math.degrees(e.t0), "balayage": math.degrees(e.dt), "bulge": bulge(e)}
