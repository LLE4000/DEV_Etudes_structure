# -*- coding: utf-8 -*-
"""Fondation de grue — la GÉOMÉTRIE en plan : polygones, pieds du châssis, plaques d'appui, plots, bandes d'intégration,
contour décalé. Bibliothèque standard seule ; les points sont des couples (x, y) en mètres.

Les règles sont celles du calcul de référence (tests/fondation_grue_ref.py), reprises à l'identique :
- un point est DANS un polygone par le lancer de rayon (un point sur le bord peut tomber d'un côté ou de l'autre) ;
- un polygone est « dans la dalle » si, rétréci de 1 mm vers son centre, tous ses sommets sont dans le contour et aucun
  de ses côtés ne coupe un côté du contour (bord sur bord admis) ;
- les pieds sont numérotés P1 (haut-gauche), P2 (haut-droite), P3 (bas-droite), P4 (bas-gauche), sens horaire vu du
  dessus, châssis non tourné ; les coins d'une plaque : haut-gauche puis sens horaire (avant rotation), comme le fichier
  SAF du bureau.
"""
import math
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]
TOLERANCE = 1e-3                 # 1 mm : bord sur bord admis, deux nœuds confondus


def dans_polygone(x: float, y: float, poly: Sequence[Point]) -> bool:
    """Le point (x, y) est-il dans le polygone ? (lancer de rayon, la règle du calcul de référence)"""
    dedans = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            dedans = not dedans
    return dedans


def tourner(cx: float, cy: float, pts: Sequence[Point], beta_deg: float) -> List[Point]:
    """Les points ``pts`` (repère local) tournés de β autour de l'origine, puis posés en (cx, cy)."""
    t = math.radians(beta_deg)
    c, s = math.cos(t), math.sin(t)
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def pieds(cx: float, cy: float, a: float, b: float, beta_deg: float = 0.0) -> List[Point]:
    """Les centres des pieds P1 à P4 d'un châssis d'entraxes a (selon x) et b (selon y), centré en (cx, cy)."""
    return tourner(cx, cy, [(-a / 2, b / 2), (a / 2, b / 2), (a / 2, -b / 2), (-a / 2, -b / 2)], beta_deg)


def rectangle(x: float, y: float, ap: float, bp: float, beta_deg: float = 0.0) -> List[Point]:
    """Les coins d'un rectangle ap × bp centré en (x, y) : haut-gauche puis sens horaire (avant rotation)."""
    return tourner(x, y, [(-ap / 2, bp / 2), (ap / 2, bp / 2), (ap / 2, -bp / 2), (-ap / 2, -bp / 2)], beta_deg)


BASE_DIFFUSION = 0.50   # m : la plaque d'où la réaction se diffuse dans le plot, quel que soit l'appui (lot 5, § 6)


def diffusion_45(surface: Sequence[Point], h_plot: float, a_plot: float, b_plot: float, beta_deg: float = 0.0,
                 base: float = BASE_DIFFUSION) -> List[Point]:
    """Un plot (préfabriqué OU coulé en place) : la zone où la réaction du pied arrive sur la dalle — diffusée à 45° dans
    la hauteur du plot depuis une plaque de ``base`` × ``base`` (0,50 × 0,50 m, quel que soit l'appui : réel, rectangle,
    platine à 45°, platine ronde ; lot 5, § 6). Un carré centré sur la surface d'appui (son centre de gravité :
    l'excentrement compris), côtés parallèles aux axes du châssis (donc aux côtés du plot), de côté = base + 2 × hauteur
    du plot, sans dépasser le plot (chaque côté borné par a ou b du plot). Plot de 0,35 m : 1,20 m ; de 0,20 m : 0,90 m ;
    plot de 0,80 × 0,80 × 0,20 : 0,80 m (la référence, ``diffusion_45``, test T16)."""
    xc, yc = centre_gravite(surface)
    c = base + 2.0 * h_plot
    return rectangle(xc, yc, min(c, a_plot), min(c, b_plot), beta_deg)


def cotes_paralleles(poly: Sequence[Point], beta_deg: float = 0.0, tol: float = 1e-6) -> bool:
    """Tous les côtés du polygone sont-ils parallèles aux axes d'un châssis tourné de β (donc aux bandes) ?"""
    t = math.radians(beta_deg)
    c, s = math.cos(t), math.sin(t)
    for (x1, y1), (x2, y2) in zip(poly, list(poly[1:]) + [poly[0]]):
        ex, ey = x2 - x1, y2 - y1
        u, v = ex * c + ey * s, -ex * s + ey * c
        if min(abs(u), abs(v)) > tol:
            return False
    return True


def nu_charge(surface: Sequence[Point], beta_deg: float = 0.0) -> List[Point]:
    """LE NU d'une zone chargée, d'où se compte « V à d » (EN 1992-1-1 § 6.2.1(8)). Des côtés parallèles aux bandes : la
    surface elle-même. Sinon — une platine à 45°, un octogone, une platine ronde en 48 côtés —, le carré de MÊME AIRE, au même
    centre de gravité, côtés parallèles au châssis : la règle déjà prise pour une platine ronde (``chassis.lire``). La pointe
    d'une platine à 45° n'est pas son nu : V s'y lisait 6 à 12 cm trop loin et manquait de 6 à 14,5 % (audit du 24/12/2026,
    GRUE-11)."""
    if cotes_paralleles(surface, beta_deg):
        return [tuple(p) for p in surface]
    c = math.sqrt(aire(surface))
    return rectangle(*centre_gravite(surface), c, c, beta_deg)


def aire_signee(poly: Sequence[Point]) -> float:
    """L'aire signée (formule du lacet) : positive dans le sens trigonométrique."""
    n = len(poly)
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))


def aire(poly: Sequence[Point]) -> float:
    return abs(aire_signee(poly))


def centre(poly: Sequence[Point]) -> Point:
    """Le centre d'une surface d'appui : la moyenne de ses sommets (la règle du calcul de référence)."""
    n = len(poly)
    return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)


def centre_gravite(poly: Sequence[Point]) -> Point:
    """Le centre de GRAVITÉ d'une surface (formule du lacet) : le centre d'un plot et de son carré de diffusion — la règle
    du calcul de référence du lot 4 (``centre_poly``). Égal à la moyenne des sommets pour un rectangle ou un polygone
    régulier ; différent pour une platine dissymétrique de la bibliothèque."""
    n = len(poly)
    A = 0.0; sx = 0.0; sy = 0.0
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        A += c; sx += (x0 + x1) * c; sy += (y0 + y1) * c
    if abs(A) < 1e-15:
        return centre(poly)
    return (sx / (3.0 * A), sy / (3.0 * A))


def sens_trigo(poly: Sequence[Point]) -> List[Point]:
    """Le polygone dans le sens trigonométrique, en gardant son premier sommet."""
    p = [tuple(q) for q in poly]
    return p if aire_signee(p) >= 0 else [p[0]] + p[:0:-1]


def sens_horaire(poly: Sequence[Point]) -> List[Point]:
    """Le polygone dans le sens horaire, en gardant son premier sommet."""
    p = [tuple(q) for q in poly]
    return p if aire_signee(p) <= 0 else [p[0]] + p[:0:-1]


def _croise(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Les segments p1-p2 et q1-q2 se coupent-ils franchement ?"""
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return o(q1, q2, p1) * o(q1, q2, p2) < 0 and o(p1, p2, q1) * o(p1, p2, q2) < 0


def se_recoupe(poly: Sequence[Point]) -> bool:
    """Un côté du polygone en coupe-t-il un autre ? (un contour mal dessiné, un décalage trop grand)"""
    n = len(poly)
    return any(_croise(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n])
               for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1))


def dans_dalle(contour: Sequence[Point], poly: Sequence[Point], tol: float = TOLERANCE) -> bool:
    """Le polygone (plaque ou plot) est-il entièrement dans la dalle ? Bord sur bord admis : il est d'abord rétréci de
    ``tol`` vers son centre ; puis tous ses sommets sont dans le contour et aucun de ses côtés n'en coupe un côté."""
    cx, cy = centre(poly)
    Q = []
    for x, y in poly:
        d = math.hypot(x - cx, y - cy)
        f = 1 - tol / max(d, tol)
        Q.append((cx + (x - cx) * f, cy + (y - cy) * f))
    if not all(dans_polygone(x, y, contour) for x, y in Q):
        return False
    n, m = len(contour), len(Q)
    return not any(_croise(Q[i], Q[(i + 1) % m], contour[j], contour[(j + 1) % n]) for i in range(m) for j in range(n))


def distance_point_segment(p: Point, a: Point, b: Point) -> float:
    ex, ey = b[0] - a[0], b[1] - a[1]
    L2 = ex * ex + ey * ey
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L2))
    return math.hypot(p[0] - (a[0] + t * ex), p[1] - (a[1] + t * ey))


def distance_au_bord(contour: Sequence[Point], poly: Sequence[Point]) -> float:
    """La plus petite distance entre un polygone et le contour : ses sommets aux bords du contour, et les sommets du
    contour à ses côtés."""
    n, m = len(contour), len(poly)
    d = min(distance_point_segment(q, contour[i], contour[(i + 1) % n]) for q in poly for i in range(n))
    return min(d, min(distance_point_segment(v, poly[i], poly[(i + 1) % m]) for v in contour for i in range(m)))


def distance_plaques_bord(contour: Sequence[Point], plaques: Sequence[Sequence[Point]]) -> Tuple[float, bool]:
    """(la distance mini entre les plaques et le contour, les plaques sont toutes dans la dalle)."""
    return min(distance_au_bord(contour, pl) for pl in plaques), all(dans_dalle(contour, pl) for pl in plaques)


def se_chevauchent(p: Sequence[Point], q: Sequence[Point], tol: float = TOLERANCE) -> bool:
    """Deux polygones CONVEXES (deux plots) se chevauchent-ils ? (axes séparateurs ; bord sur bord admis à ``tol``)"""
    for poly in (p, q):
        n = len(poly)
        for i in range(n):
            ex, ey = poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]
            L = math.hypot(ex, ey)
            if L == 0:
                continue
            nx, ny = -ey / L, ex / L
            pa = [x * nx + y * ny for x, y in p]
            qa = [x * nx + y * ny for x, y in q]
            if max(pa) <= min(qa) + tol or max(qa) <= min(pa) + tol:
                return False
    return True


def morceaux_droite(contour: Sequence[Point], p0: Point, d: Point, axe: bool = False) -> List[Tuple[float, float]]:
    """Les morceaux [(t1, t2)] de la droite p0 + t·d qui sont dans le contour, dans l'ordre des t. ``axe`` : la droite est l'axe d'une
    bande — un bord qui la longe ne la coupe pas (il y a du béton d'un côté), et deux morceaux qui se touchent n'en font qu'un (la
    pointe d'une entaille posée sur elle)."""
    ts = []
    n = len(contour)
    for i in range(n):
        a, b = contour[i], contour[(i + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]
        den = d[0] * (-ey) - d[1] * (-ex)
        if abs(den) < 1e-12:
            continue
        rx, ry = a[0] - p0[0], a[1] - p0[1]
        t = (rx * (-ey) - ry * (-ex)) / den
        s = (d[0] * ry - d[1] * rx) / den
        if -1e-9 <= s <= 1 + 1e-9:
            ts.append(t)
    ts = sorted(set(round(t, 9) for t in ts))
    out: List[Tuple[float, float]] = []
    for t1, t2 in zip(ts[:-1], ts[1:]):
        mx, my = p0[0] + d[0] * (t1 + t2) / 2, p0[1] + d[1] * (t1 + t2) / 2
        if not any(dans_polygone(mx - e * d[1], my + e * d[0], contour) for e in ((0.0, 1e-6, -1e-6) if axe else (0.0,))):
            continue
        if axe and out and t1 - out[-1][1] < 1e-8:
            out[-1] = (out[-1][0], t2)
        else:
            out.append((t1, t2))
    return out


NOMS_BANDES = (("BX1", (0, 1), "x"), ("BX2", (3, 2), "x"), ("BY1", (0, 3), "y"), ("BY2", (1, 2), "y"))


def bandes_integration(contour: Sequence[Point], centres: Sequence[Point], beta_deg: float = 0.0, largeur: float = 1.0) -> List[dict]:
    """Les bandes d'intégration qui passent par les centres des surfaces d'appui (P1 à P4), le long des axes du châssis, limitées à la
    dalle : BX1 (P1-P2), BX2 (P4-P3), BY1 (P1-P4), BY2 (P2-P3). Largeur totale symétrique. Quand l'axe sort de la dalle entre les deux
    pieds (une encoche), chaque morceau de béton qui porte un pied est une bande, nommée avec lui : BX1-P1, BX1-P2 (audit du
    24/12/2026, GRUE-13 : la bande disparaissait du calcul sans un mot).
    Chaque bande : {nom, debut, fin, largeur, pieds (ceux qu'elle porte, indices 0 à 3)}."""
    t = math.radians(beta_deg)
    axes = {"x": (math.cos(t), math.sin(t)), "y": (-math.sin(t), math.cos(t))}
    out = []
    for nom, (i, j), axe in NOMS_BANDES:
        u = axes[axe]
        p0 = centres[i]
        tj = (centres[j][0] - p0[0]) * u[0] + (centres[j][1] - p0[1]) * u[1]
        for t1, t2 in morceaux_droite(contour, p0, u, axe=True):
            pieds = tuple(k for k, tk in ((i, 0.0), (j, tj)) if t1 <= tk <= t2)
            if pieds:
                out.append({"nom": nom if len(pieds) == 2 else f"{nom}-P{pieds[0] + 1}", "debut": (p0[0] + u[0] * t1, p0[1] + u[1] * t1),
                            "fin": (p0[0] + u[0] * t2, p0[1] + u[1] * t2), "largeur": largeur, "pieds": pieds})
    return out


def nom_axe(nom: str) -> str:
    """« BX1 » pour la bande BX1 et pour ses morceaux BX1-P1 et BX1-P2."""
    return nom.split("-")[0]


def pieds_sans_bande(bandes: Sequence[dict]) -> List[Tuple[str, int]]:
    """[(la bande, le pied)] : les pieds qu'une de leurs deux bandes ne porte pas — aucun quand les quatre pieds sont dans la dalle.
    La garde de « ce qui n'est pas vérifié se dit » : ``armatures.calculer`` en fait une alerte, jamais « Conforme »."""
    return [(nom, k) for nom, pieds, _ in NOMS_BANDES for k in pieds
            if not any(nom_axe(b["nom"]) == nom and k in b["pieds"] for b in bandes)]


def decaler(contour: Sequence[Point], e: float) -> List[Point]:
    """Le contour décalé de ``e`` vers l'extérieur (coins en onglet : chaque sommet va à l'intersection de ses deux
    côtés décalés) — l'anneau D2 du SAF (2 cm), l'agrandissement de « Proposer ». Le contour rendu a le sens et le
    premier sommet du contour donné."""
    signe = 1.0 if aire_signee(contour) >= 0 else -1.0
    n = len(contour)
    out = []
    for i in range(n):
        p, q, r = contour[i - 1], contour[i], contour[(i + 1) % n]
        # les normales extérieures des deux côtés qui se rejoignent en q
        normales = []
        for a, b in ((p, q), (q, r)):
            ex, ey = b[0] - a[0], b[1] - a[1]
            L = math.hypot(ex, ey)
            normales.append((signe * ey / L, -signe * ex / L))
        (n1x, n1y), (n2x, n2y) = normales
        den = 1 + n1x * n2x + n1y * n2y
        if den < 1e-9:                                           # demi-tour : pas d'onglet
            out.append((q[0] + e * n1x, q[1] + e * n1y))
        else:
            out.append((q[0] + e * (n1x + n2x) / den, q[1] + e * (n1y + n2y) / den))
    return out


def boite(poly: Sequence[Point]) -> Tuple[float, float, float, float]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def petit_grand(poly: Sequence[Point]) -> Tuple[float, float]:
    """(le petit, le grand côté) de la plus petite boîte autour d'un polygone, parallèle à l'un de ses côtés : 7,40 × 8,00 m pour une
    dalle de 8,00 × 7,40 m, droite ou tournée."""
    boites = []
    for (x1, y1), (x2, y2) in zip(poly, list(poly[1:]) + [poly[0]]):
        e = math.hypot(x2 - x1, y2 - y1)
        if e > 1e-9:
            c, s = (x2 - x1) / e, (y2 - y1) / e
            u, v = [x * c + y * s for x, y in poly], [-x * s + y * c for x, y in poly]
            boites.append(sorted((max(u) - min(u), max(v) - min(v))))
    a, b = min(boites, key=lambda z: z[0] * z[1])
    return a, b


def perimetre(poly: Sequence[Point]) -> float:
    """Le périmètre d'un polygone fermé (m)."""
    n = len(poly)
    return sum(math.dist(poly[i], poly[(i + 1) % n]) for i in range(n))
