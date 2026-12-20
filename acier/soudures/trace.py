# -*- coding: utf-8 -*-
"""Le tracé des cordons : un CHEMIN fait de morceaux EXACTS — des segments et des arcs de cercle — devient les cordons du
calcul (droits ou en arc), et une soudure DISCONTINUE devient des tronçons régulièrement répartis sur son chemin.

Un morceau : {"type": "segment", "p1": (x, y), "p2": (x, y)} ou {"type": "arc", "c": (x_c, y_c), "r": r, "t0": θ₀,
"dt": Δ} (radians, Δ signé : > 0 dans le sens trigonométrique ; |Δ| = 2π : le cercle fermé). Un chemin se donne par ses
morceaux, ou par une liste de points (une polyligne : ses segments). Les abscisses curvilignes sont VRAIES : un arc
mesure r·|Δ| (avant le 03/12/2026, un arc était une polyligne de cordes de 15° au plus et un tube rond 24 cordes —
constat 3 du cahier ; ``arc.py``).

- chaîne OUVERTE (une passe : cordon courbe, tronçon, cordons contigus soudés d'un trait) : la longueur efficace l − 2a
  (EN 1993-1-8 §4.5.1) s'obtient en RACCOURCISSANT le chemin de a à chaque bout ; ses morceaux sont ``continu`` (pas de
  longueur minimale propre) et la chaîne entière doit avoir l − 2a ≥ max(30 mm ; 6a), sinon tous ses morceaux sont
  exclus (``exclu``). Une subdivision du chemin (un sommet, la couture d'un cercle) ne crée PAS de bout ;
- chaîne FERMÉE (pourtour) : pas de bout, longueur entière ;
- tronçons : n tronçons de longueur l_t sur un chemin — aux deux extrémités et régulièrement entre sur un chemin
  ouvert, régulièrement répartis à partir du point haut sur un chemin fermé. L'espacement est rendu pour le contrôle
  §4.3.2.2 (fig. 4.1).

Le côté de la pièce rapportée est celui de ``cordon_angle`` : +1 à gauche du sens de parcours (l'intérieur d'un
pourtour parcouru dans le sens trigonométrique), −1 à droite. Unités : mm ; degrés pour les angles saisis.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .affichage import ecart, saisie
from .arc import DEUX_PI, CordonArc, normaliser_balayage
from .cordon import A_MIN, L_MIN_ABS, Cordon, cordon_angle, cordon_bout_a_bout_T

Point = Tuple[float, float]
TOL_JONCTION = 1e-4            # deux bouts plus proches que 0,1 µm se joignent (passes, couture d'un cercle)


# ------------------------------------------------------------------ morceaux
def segment(p1, p2) -> Dict:
    return {"type": "segment", "p1": np.array([float(p1[0]), float(p1[1])]), "p2": np.array([float(p2[0]), float(p2[1])])}


def morceau_arc(centre, r: float, t0: float, dt: float) -> Dict:
    return {"type": "arc", "c": (float(centre[0]), float(centre[1])), "r": float(r), "t0": float(t0), "dt": float(dt)}


def _est_polyligne(chemin: Sequence) -> bool:
    return not chemin or not isinstance(chemin[0], dict)


def _pts(points: Sequence) -> List[np.ndarray]:
    out = []
    for p in points:
        q = np.asarray(p, dtype=float)
        out.append(np.array([q[0], q[1]]))
    return out


def morceaux(chemin: Sequence, ferme: bool = False) -> List[Dict]:
    """Les morceaux d'un chemin donné par ses points (polyligne ; fermée : le segment de retour ajouté) ou par ses
    morceaux (rendus tels quels ; fermé : un segment de retour seulement si le dernier bout ne rejoint pas le premier)."""
    if _est_polyligne(chemin):
        pts = _pts(chemin)
        seg = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        if ferme and len(pts) > 1:
            seg.append((pts[-1], pts[0]))
        return [{"type": "segment", "p1": p, "p2": q} for p, q in seg]
    ms = list(chemin)
    if ferme and ms:
        a, b = debut(ms[0]), fin(ms[-1])
        if _ecart(a, b) > TOL_JONCTION:
            ms.append(segment(b, a))
    return ms


def longueur(m: Dict) -> float:
    if m["type"] == "arc":
        return m["r"] * abs(m["dt"])
    return float(np.linalg.norm(m["p2"] - m["p1"]))


# Un SEGMENT garde la représentation d'avant (ses deux points en tableaux numpy, ceux de ``_pts`` : mêmes nombres au bit
# près pour les chemins droits) ; un ARC est écrit en bibliothèque standard (tuples, module math).
def _xy_arc(m: Dict, t: float) -> Tuple[float, float]:
    return (m["c"][0] + m["r"] * math.cos(t), m["c"][1] + m["r"] * math.sin(t))


def debut(m: Dict):
    """Le premier point du morceau (un tuple pour un arc, le tableau du segment sinon) : lu par ses composantes."""
    return _xy_arc(m, m["t0"]) if m["type"] == "arc" else m["p1"]


def fin(m: Dict):
    """Le dernier point du morceau (comme ``debut``)."""
    return _xy_arc(m, m["t0"] + m["dt"]) if m["type"] == "arc" else m["p2"]


def _ecart(p, q) -> float:
    """La distance de deux points du plan, lus par leurs composantes (tuple ou tableau)."""
    return math.hypot(float(q[0]) - float(p[0]), float(q[1]) - float(p[1]))


def point_morceau(m: Dict, u: float):
    """Le point d'abscisse u (mm) le long du morceau, 0 ≤ u ≤ longueur."""
    if m["type"] == "arc":
        return _xy_arc(m, m["t0"] + math.copysign(u / m["r"], m["dt"]))
    d = longueur(m)
    t = 0.0 if d <= 0 else u / d
    return m["p1"] + (m["p2"] - m["p1"]) * min(max(t, 0.0), 1.0)


def sous_morceau(m: Dict, u0: float, u1: float) -> Dict:
    """Le morceau entre les abscisses u0 < u1 (mm)."""
    if m["type"] == "arc":
        sg = 1.0 if m["dt"] >= 0 else -1.0
        return morceau_arc(m["c"], m["r"], m["t0"] + sg * u0 / m["r"], sg * (u1 - u0) / m["r"])
    return {"type": "segment", "p1": point_morceau(m, u0), "p2": point_morceau(m, u1)}


def inverser(m: Dict) -> Dict:
    """Le morceau parcouru dans l'autre sens."""
    if m["type"] == "arc":
        return morceau_arc(m["c"], m["r"], m["t0"] + m["dt"], -m["dt"])
    return {"type": "segment", "p1": m["p2"], "p2": m["p1"]}


# ------------------------------------------------------------------ chemins
def longueur_chemin(chemin: Sequence, ferme: bool = False) -> float:
    return sum(longueur(m) for m in morceaux(chemin, ferme))


def point_chemin(chemin: Sequence, ferme: bool, s: float):
    """Point d'abscisse curviligne s (mm) sur le chemin ; s est ramené dans [0, L] par périodicité sur un chemin fermé,
    borné sur un chemin ouvert (un tableau sur un segment, un tuple sur un arc : lu par ses composantes)."""
    ms = morceaux(chemin, ferme)
    L = sum(longueur(m) for m in ms)
    if L <= 0:
        return debut(ms[0]) if ms else _pts(chemin)[0]
    s = s % L if ferme else min(max(0.0, s), L)
    acc = 0.0
    for m in ms:
        d = longueur(m)
        if s <= acc + d + 1e-9:
            return point_morceau(m, s - acc)
        acc += d
    return debut(ms[0]) if ferme else fin(ms[-1])


def _sous_polyligne(points: Sequence, ferme: bool, s0: float, s1: float) -> List[np.ndarray]:
    """Les points de la polyligne entre s0 et s1 : les deux bouts interpolés et les sommets entre (le calcul d'avant le
    03/12/2026, gardé tel quel pour les chemins droits : mêmes nombres au bit près)."""
    L = longueur_chemin(points, ferme)
    if L <= 0 or s1 <= s0:
        return [point_chemin(points, ferme, s0)]
    if ferme:
        base = s0 % L
        s1 = base + (s1 - s0)
        s0 = base
    else:
        s0, s1 = max(0.0, s0), min(L, s1)
    out = [point_chemin(points, ferme, s0)]
    acc = 0.0
    segs = [(m["p1"], m["p2"]) for m in morceaux(points, ferme)]
    tours = 2 if ferme else 1
    for _ in range(tours):
        for p, q in segs:
            d = float(np.linalg.norm(q - p))
            s_fin = acc + d
            if s0 < s_fin < s1 - 1e-9:
                out.append(q.copy())
            acc = s_fin
    out.append(point_chemin(points, ferme, s1))
    propre = [out[0]]
    for p in out[1:]:
        if float(np.linalg.norm(p - propre[-1])) > 1e-9:
            propre.append(p)
    return propre


def sous_chemin(chemin: Sequence, ferme: bool, s0: float, s1: float) -> List[Dict]:
    """Les morceaux du chemin entre les abscisses s0 et s1 (s1 > s0 ; sur un chemin fermé l'intervalle peut franchir
    l'origine). Deux arcs du même cercle qui se suivent (la couture d'un cercle) se fondent en un seul : une subdivision
    ne crée pas de bout."""
    if _est_polyligne(chemin):
        pts = _sous_polyligne(chemin, ferme, s0, s1)
        if len(pts) < 2:
            return [{"type": "segment", "p1": pts[0], "p2": pts[0].copy()}]
        return [{"type": "segment", "p1": pts[i], "p2": pts[i + 1]} for i in range(len(pts) - 1)]
    ms = morceaux(chemin, ferme)
    L = sum(longueur(m) for m in ms)
    if L <= 0 or s1 <= s0:
        p = point_chemin(ms, ferme, s0)
        return [segment(p, p)]
    if ferme:
        base = s0 % L
        s0, s1 = base, base + (s1 - s0)
    else:
        s0, s1 = max(0.0, s0), min(L, s1)
    out: List[Dict] = []
    acc = 0.0
    for _ in range(2 if ferme else 1):
        for m in ms:
            d = longueur(m)
            u0, u1 = max(s0 - acc, 0.0), min(s1 - acc, d)
            if u1 - u0 > 1e-9:
                out.append(sous_morceau(m, u0, u1))
            acc += d
    return _fondre(out)


def _meme_cercle(a: Dict, b: Dict) -> bool:
    return (a["type"] == b["type"] == "arc" and math.hypot(a["c"][0] - b["c"][0], a["c"][1] - b["c"][1]) <= TOL_JONCTION
            and abs(a["r"] - b["r"]) <= TOL_JONCTION and (a["dt"] >= 0) == (b["dt"] >= 0)
            and _ecart(fin(a), debut(b)) <= TOL_JONCTION)


def _fondre(ms: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for m in ms:
        if out and _meme_cercle(out[-1], m):
            p = out[-1]
            out[-1] = morceau_arc(p["c"], p["r"], p["t0"], normaliser_balayage(p["dt"] + m["dt"]))
        else:
            out.append(m)
    return out


def abscisse_pres(chemin: Sequence, ferme: bool, P) -> float:
    """Abscisse curviligne du point du chemin le plus proche de P."""
    P = np.asarray(P, dtype=float)[:2]
    best, s_best, acc = None, 0.0, 0.0
    for m in morceaux(chemin, ferme):
        d = longueur(m)
        if d <= 0:
            continue
        if m["type"] == "arc":
            sg = 1.0 if m["dt"] >= 0 else -1.0
            phi = math.atan2(float(P[1]) - m["c"][1], float(P[0]) - m["c"][0])
            u = (sg * (phi - m["t0"])) % DEUX_PI * m["r"]          # abscisse sur le cercle, dans le sens de l'arc
            if u > d:                                              # hors de l'arc : le bout le plus proche
                u = d if (u - d) <= (DEUX_PI * m["r"] - u) else 0.0
            dist = _ecart(point_morceau(m, u), P)
            if best is None or dist < best:
                best, s_best = dist, acc + u
        else:
            p, q = m["p1"], m["p2"]
            t = float(np.dot(P - p, q - p)) / d ** 2
            t = min(max(t, 0.0), 1.0)
            dist = float(np.linalg.norm(p + (q - p) * t - P))
            if best is None or dist < best:
                best, s_best = dist, acc + t * d
        acc += d
    return s_best


def points_chemin(chemin: Sequence, ferme: bool = False, pas_deg: float = 3.0) -> List[Tuple[float, float]]:
    """Une polyligne qui DESSINE le chemin : les sommets des segments, les arcs échantillonnés au pas ``pas_deg`` (le pas
    du dessin ; il ne touche aucun calcul). Un chemin fermé ne répète pas son premier point."""
    out: List[Tuple[float, float]] = []
    for m in morceaux(chemin, ferme):
        if m["type"] == "arc":
            n = max(2, int(math.ceil(abs(math.degrees(m["dt"])) / pas_deg)))
            pts = [_xy_arc(m, m["t0"] + m["dt"] * k / n) for k in range(n + 1)]
        else:
            pts = [m["p1"], m["p2"]]
        for p in pts:
            q = (float(p[0]), float(p[1]))
            if not out or math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-9:
                out.append(q)
    if ferme and len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-6:
        out.pop()
    return out


# ------------------------------------------------------------------ arcs saisis (degrés)
def balayage_degres(ang1: float, ang2: float) -> float:
    """Le balayage (degrés, > 0 : sens trigonométrique) d'un arc saisi de ang1 à ang2 dans le sens trigonométrique :
    ang2 − ang1, un tour au plus (≥ 360 : le cercle fermé) ; une fin AVANT le début franchit 0° (350 → 10 : 20°,
    saisie à cheval sur 0°/360° — refusée avant le 03/12/2026) ; un balayage nul est refusé."""
    d = float(ang2) - float(ang1)
    if d >= 360.0 - 1e-9:
        return 360.0
    if d > 1e-9:
        return d
    if d < -1e-9:
        r = d % 360.0
        return 360.0 if r <= 1e-9 or r >= 360.0 - 1e-9 else r
    raise ValueError("arc : l'angle de fin est égal à l'angle de début (balayage nul)")


def arc(centre: Point, r: float, ang1: float, ang2: Optional[float] = None, balayage: Optional[float] = None) -> List[Dict]:
    """Le chemin d'un arc de cercle EXACT (un morceau) : de ang1 à ang2 dans le sens trigonométrique
    (``balayage_degres``), ou de ang1 sur un ``balayage`` SIGNÉ (degrés, |balayage| ≥ 360 : un tour)."""
    dt = math.radians(balayage_degres(ang1, ang2) if balayage is None else max(-360.0, min(360.0, float(balayage))))
    return [morceau_arc(centre, r, math.radians(float(ang1)), normaliser_balayage(dt))]


def est_ferme_arc(ang1: float, ang2: float) -> bool:
    return balayage_degres(ang1, ang2) >= 360.0 - 1e-9


def est_tour(dt_deg: float) -> bool:
    return abs(float(dt_deg)) >= 360.0 - 1e-9


# ------------------------------------------------------------------ chaînes et tronçons
GENRE_ARC = {cordon_angle: "angle", cordon_bout_a_bout_T: "bout_T"}


def _cordon(m: Dict, constructeur, nom: str, a: float, cote: int, **kw):
    if m["type"] == "arc":
        genre = GENRE_ARC.get(constructeur)
        if genre is None:
            raise ValueError(f"{nom} : un arc ne se soude pas avec ce type de soudure")
        kw = {k: v for k, v in kw.items() if k != "bout_a_bout"}
        return CordonArc(nom, m["c"], m["r"], m["t0"], m["dt"], float(a), cote=int(cote), genre=genre,
                         bout_a_bout=(genre != "angle"), **kw)
    return constructeur(nom, tuple(m["p1"]), tuple(m["p2"]), a, cote=cote, **kw)


def chaine(nom: str, chemin: Sequence, a: float, cote: int = +1, ferme: bool = False, constructeur=cordon_angle,
           **kw) -> List:
    """Les cordons d'une chaîne (droits ou en arc) : ouverte → raccourcie de a à chaque bout (l_eff = l − 2a), exclue si
    l − 2a < max(30 mm ; 6a) ; fermée → entière. ``constructeur`` : cordon_angle (défaut) ou une soudure bout à bout en
    T ; une chaîne à pleine pénétration (``pleine=True``) n'est ni raccourcie ni exclue."""
    ms = morceaux(chemin, ferme)
    L = sum(longueur(m) for m in ms)
    exclu = False
    pleine = bool(kw.get("pleine"))
    if ferme or pleine:
        eff = ms
    else:
        l_eff = L - 2.0 * a
        exclu = l_eff < max(L_MIN_ABS, 6.0 * a) - 1e-9 or a < A_MIN - 1e-9
        eff = sous_chemin(chemin if _est_polyligne(chemin) else ms, False, a, L - a) if l_eff > 1e-9 else []
    eff = [m for m in eff if longueur(m) > 1e-9]
    cs = []
    for i, m in enumerate(eff):
        nom_i = nom if len(eff) == 1 else f"{nom} ({i + 1})"
        cs.append(_cordon(m, constructeur, nom_i, a, cote, continu=True, chaine=nom, ferme=ferme, l_chaine=L, exclu=exclu, **kw))
    if not cs:  # chaîne dégénérée : un cordon nul, exclu (posé au premier point du chemin)
        p = _pts(chemin)[0] if _est_polyligne(chemin) else debut(ms[0])
        x, y = float(p[0]), float(p[1])
        cs.append(constructeur(nom, (x, y), (x + 1e-3, y), a, cote=cote, continu=True, chaine=nom,
                               ferme=ferme, l_chaine=L, exclu=True, **kw))
    return cs


def abscisses_troncons(L: float, ferme: bool, n: int, l_t: float, s_origine: float = 0.0) -> List[float]:
    """Abscisses de début des n tronçons de longueur l_t : ouvert → aux deux bouts et régulièrement entre ; fermé →
    régulièrement, le premier centré sur s_origine. Refus si les tronçons ne tiennent pas sur le chemin."""
    n = int(n)
    if n < 1 or l_t <= 0:
        raise ValueError("tronçons : n ≥ 1 et longueur > 0 exigés")
    if n * l_t > L + 1e-9:
        raise ValueError(f"tronçons : {n} × {saisie(l_t)} mm = {ecart(n * l_t, L)} mm ne tiennent pas sur {saisie(L)} mm")
    if ferme:
        return [(s_origine - l_t / 2.0 + k * L / n) % L for k in range(n)]
    if n == 1:
        return [(L - l_t) / 2.0]
    return [k * (L - l_t) / (n - 1) for k in range(n)]


def espacement_troncons(L: float, ferme: bool, n: int, l_t: float) -> Optional[float]:
    """Espace libre entre deux tronçons consécutifs (None pour un tronçon seul sur un chemin ouvert)."""
    n = int(n)
    if ferme:
        return L / n - l_t
    return None if n < 2 else (L - n * l_t) / (n - 1)


def tronconner(nom: str, chemin: Sequence, a: float, cote: int, n: int, l_t: float, ferme: bool = False,
               s_origine: float = 0.0, constructeur=cordon_angle, **kw) -> List:
    """Les cordons des n tronçons de longueur l_t répartis sur le chemin ; chaque tronçon est une chaîne ouverte
    « nom · tronçon k »."""
    L = longueur_chemin(chemin, ferme)
    cs: List = []
    for k, s0 in enumerate(abscisses_troncons(L, ferme, n, l_t, s_origine), 1):
        sous = sous_chemin(chemin, ferme, s0, s0 + l_t)
        poly = [m["p1"] for m in sous] + [sous[-1]["p2"]] if all(m["type"] == "segment" for m in sous) else sous
        cs += chaine(f"{nom} · tronçon {k}", poly, a, cote, ferme=False, constructeur=constructeur, **kw)
    return cs


def cordons_droits_ou_troncons(nom: str, p1, p2, a: float, cote: int, retours: bool, troncons: Optional[Dict] = None,
                               constructeur=cordon_angle, **kw) -> List[Cordon]:
    """Un cordon droit continu (retours d'angle possibles), ou ses tronçons si ``troncons`` = {"n": ≥ 1, "l": mm}."""
    tr = troncons or {}
    n = int(tr.get("n", 0) or 0)
    if n >= 1:
        return tronconner(nom, [p1, p2], a, cote, n, float(tr["l"]), ferme=False, constructeur=constructeur, **kw)
    return [constructeur(nom, p1, p2, a, cote=cote, retours=retours, **kw)]


def chaine_ou_troncons(nom: str, chemin: Sequence, a: float, cote: int, ferme: bool, troncons: Optional[Dict] = None,
                       s_origine: float = 0.0, constructeur=cordon_angle, **kw) -> List:
    """Une chaîne entière, ou ses tronçons si ``troncons`` = {"n": ≥ 1, "l": mm}."""
    tr = troncons or {}
    n = int(tr.get("n", 0) or 0)
    if n >= 1:
        return tronconner(nom, chemin, a, cote, n, float(tr["l"]), ferme=ferme, s_origine=s_origine, constructeur=constructeur, **kw)
    return chaine(nom, chemin, a, cote, ferme=ferme, constructeur=constructeur, **kw)
