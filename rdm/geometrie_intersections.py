# -*- coding: utf-8 -*-
"""LES INTERSECTIONS de deux arêtes (rdm/geometrie_plane.py) : segment-segment, segment-arc, arc-arc, y compris les
CHEVAUCHEMENTS (deux segments sur la même droite, deux arcs sur le même cercle), les CONTACTS (une extrémité posée sur
l'autre arête) et les TANGENCES (un seul point).

Chaque fonction rend la liste des points communs, chacun avec sa position sur chaque arête : [(s, u, point)], s sur la
première (0 à 1), u sur la seconde. Pour un chevauchement, ce sont les extrémités de la partie commune : découper les
deux arêtes en ces points suffit à rendre les morceaux communs IDENTIQUES (ils seront dédoublonnés ensuite).

TOLÉRANCE : ``tol`` est une LONGUEUR (mm), fixée par l'appelant relativement à la taille du modèle
(rdm/geometrie_frontiere.py, ``TOLERANCE_RELATIVE``). Deux points plus proches que tol sont un seul point ; une extrémité
à moins de tol d'une arête est posée sur elle ; deux droites ou deux cercles qui s'écartent de moins de tol sont confondus ;
un cercle à moins de tol d'une droite (ou d'un autre cercle) la touche en UN point. Les tangences se décident sur les
distances (et non sur un discriminant presque nul, qui donnerait deux points écartés de √(tol·r)).
"""
import math
from typing import List, Tuple

Commun = Tuple[float, float, Tuple[float, float]]


def _dist(p, q) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _sur_segment(e, p, tol: float):
    """La position de p sur le segment e s'il en est à moins de tol (extrémités comprises), sinon None."""
    s = e.parametre(p)
    n = e.longueur()
    if n == 0.0:
        return None
    if s < -tol / n or s > 1.0 + tol / n:
        return None
    q = e.point(min(max(s, 0.0), 1.0))
    return min(max(s, 0.0), 1.0) if _dist(p, q) <= tol else None


def _sur_arc(e, p, tol: float):
    """La position de p sur l'arc e s'il en est à moins de tol, sinon None."""
    if abs(_dist(p, e.c) - e.r) > tol:
        return None
    u = e.contient_angle(math.atan2(p[1] - e.c[1], p[0] - e.c[0]), tol / e.r if e.r else 0.0)
    if u is None:
        return None
    return u


def sur_arete(e, p, tol: float):
    """La position (0 à 1) de p sur l'arête e s'il en est à moins de tol, sinon None."""
    return _sur_arc(e, p, tol) if e.est_arc else _sur_segment(e, p, tol)


def _contacts(e, f, tol: float) -> List[Commun]:
    """Les extrémités de l'une posées sur l'autre (contacts en T, extrémités communes, bouts d'un chevauchement)."""
    out = []
    for p in (e.a, e.b):
        u = sur_arete(f, p, tol)
        if u is not None:
            s = 0.0 if p is e.a else 1.0
            out.append((s, u, p))
    for p in (f.a, f.b):
        s = sur_arete(e, p, tol)
        if s is not None:
            u = 0.0 if p is f.a else 1.0
            out.append((s, u, p))
    return out


def segment_segment(e, f, tol: float) -> List[Commun]:
    out = _contacts(e, f, tol)
    ry, rz = e.b[0] - e.a[0], e.b[1] - e.a[1]
    sy, sz = f.b[0] - f.a[0], f.b[1] - f.a[1]
    ne, nf = math.hypot(ry, rz), math.hypot(sy, sz)
    if ne == 0.0 or nf == 0.0:
        return out
    rxs = ry * sz - rz * sy
    qy, qz = f.a[0] - e.a[0], f.a[1] - e.a[1]
    # parallèles à tol près (sin θ · max(ne, nf) ≤ tol) : seuls les contacts comptent (chevauchement compris)
    if abs(rxs) <= tol * min(ne, nf):
        return out
    s = (qy * sz - qz * sy) / rxs
    u = (qy * rz - qz * ry) / rxs
    if -tol / ne <= s <= 1.0 + tol / ne and -tol / nf <= u <= 1.0 + tol / nf:
        s, u = min(max(s, 0.0), 1.0), min(max(u, 0.0), 1.0)
        out.append((s, u, e.point(s)))
    return out


def _droite_cercle(a, b, c, r: float, tol: float):
    """Les points communs de la DROITE (a, b) et du cercle (c, r), avec leur position t sur la droite (a : 0, b : 1)."""
    dy, dz = b[0] - a[0], b[1] - a[1]
    n2 = dy * dy + dz * dz
    if n2 == 0.0:
        return []
    t_pied = ((c[0] - a[0]) * dy + (c[1] - a[1]) * dz) / n2
    pied = (a[0] + t_pied * dy, a[1] + t_pied * dz)
    h = _dist(pied, c)
    if h > r + tol:
        return []
    if abs(h - r) <= tol:
        return [(t_pied, pied)]
    k = math.sqrt(max(r * r - h * h, 0.0)) / math.sqrt(n2)
    return [(t_pied - k, (pied[0] - k * dy, pied[1] - k * dz)), (t_pied + k, (pied[0] + k * dy, pied[1] + k * dz))]


def segment_arc(e, f, tol: float) -> List[Commun]:
    out = _contacts(e, f, tol)
    n = e.longueur()
    if n == 0.0:
        return out
    for t, p in _droite_cercle(e.a, e.b, f.c, f.r, tol):
        if -tol / n <= t <= 1.0 + tol / n:
            u = f.contient_angle(math.atan2(p[1] - f.c[1], p[0] - f.c[0]), tol / f.r)
            if u is not None:
                out.append((min(max(t, 0.0), 1.0), u, p))
    return out


def arc_arc(e, f, tol: float) -> List[Commun]:
    out = _contacts(e, f, tol)
    d = _dist(e.c, f.c)
    if d <= tol:
        return out                                          # concentriques : confondus (contacts) ou disjoints
    if d > e.r + f.r + tol or d < abs(e.r - f.r) - tol:
        return out
    # les points se calculent depuis le cercle de PLUS PETIT rayon (p ; l'autre : q) : un arc presque plat a un rayon et
    # un centre immenses, et r² − a² pris sur lui retrancherait deux nombres de 10¹¹ mm² — la demi-corde commune y
    # perdait 10⁻⁶ mm, plus que la tolérance (relevé par tests/test_rdm_section_hasard.py, 04/12/2026)
    (pc, pr), (qc, qr) = sorted(((e.c, e.r), (f.c, f.r)), key=lambda x: x[1])
    ux, uz = (qc[0] - pc[0]) / d, (qc[1] - pc[1]) / d
    if abs(d - (e.r + f.r)) <= tol or abs(d - abs(e.r - f.r)) <= tol:
        # tangence : le point de contact sur la ligne des centres (extérieure : vers q ; intérieure : à l'opposé)
        sg = 1.0 if abs(d - (e.r + f.r)) <= tol else -1.0
        pts = [(pc[0] + sg * pr * ux, pc[1] + sg * pr * uz)]
    else:
        a = (pr * pr - (qr - d) * (qr + d)) / (2.0 * d)    # (p_r² − q_r² + d²)/2d
        h = math.sqrt(max(pr * pr - a * a, 0.0))
        m = (pc[0] + a * ux, pc[1] + a * uz)
        pts = [(m[0] - h * uz, m[1] + h * ux), (m[0] + h * uz, m[1] - h * ux)]
    for p in pts:
        s = e.contient_angle(math.atan2(p[1] - e.c[1], p[0] - e.c[0]), tol / e.r)
        u = f.contient_angle(math.atan2(p[1] - f.c[1], p[0] - f.c[0]), tol / f.r)
        if s is not None and u is not None:
            out.append((s, u, p))
    return out


def intersections(e, f, tol: float) -> List[Commun]:
    """Les points communs des arêtes e et f (voir l'en-tête), positions sur e puis sur f."""
    if e.est_arc and f.est_arc:
        return arc_arc(e, f, tol)
    if e.est_arc:
        return [(s, u, p) for u, s, p in segment_arc(f, e, tol)]
    if f.est_arc:
        return segment_arc(e, f, tol)
    return segment_segment(e, f, tol)


def boites_se_touchent(b1, b2, tol: float) -> bool:
    return not (b1[1] < b2[0] - tol or b2[1] < b1[0] - tol or b1[3] < b2[2] - tol or b2[3] < b1[2] - tol)

