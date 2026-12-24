# -*- coding: utf-8 -*-
"""Fondation de grue — les EFFORTS ELS pour le principe d'armatures (lot 5, cahier des charges du 15/11/2026, § 7 et
annexe A, ``efforts``).

Aucun calcul en plus : les moments et les efforts tranchants se LISENT dans les solutions déjà calculées pour la contrainte
de contact (``verification.calculer`` : poids propre + plots + réactions, toutes les positions de tous les jeux, sol en
compression seule) — pour chaque k coché « SCIA », puis l'ENVELOPPE. Pas de superposition : chaque cas est un calcul non
linéaire complet. Les formules sont celles du calcul de référence (tests/fondation_grue_ref.py, annexe A : ``champs_noeuds``,
``integrer_bande``, ``efforts``) ; tests/test_saf_grue_efforts.py vérifie l'égalité cas par cas. PAS DE TORSION : les
moments sont mx et my, comme la carte 2D de SCIA et les bandes (lot 5, § 2 : la torsion est retirée, décision en attente).

    champs_noeuds(d, x)                         -> (M (nn × 3 : mx, my, mxy), V (nn × 2 : vx, vy)) aux nœuds
    integrer_bande(d, val, p0, u, t0, t1, s)    -> l'intégrale sur la largeur EXACTE (bords interpolés), à chaque abscisse
    zones_chargees(modele)                      -> la zone chargée de chaque pied (pour V à d)
    enveloppe(modele, resultats, d_v)           -> les efforts des bandes, les moments au point des nœuds, les extrêmes

Convention : m > 0 = fibre INFÉRIEURE tendue. Unités : kNm/m, kN/m aux nœuds ; kNm, kN intégrés sur une bande.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geometrie as G
from .plaque import _base, dans_polygone

_COINS = [(0, 0), (1, 0), (1, 1), (0, 1)]
PAS_S = 0.25                     # le pas en s le long d'une bande : maille / 4 (§ 4.3)
# V près d'un bord (``tranchant``, audit du 24/12/2026)
RACINE_10 = math.sqrt(10.0)      # la couche de bord d'une plaque épaisse (Reissner) : exp(−√10·x / h)
PRES_OBLIQUE = (0.5, 1.5)        # mailles d'un bord oblique : V s'y tire des moments en deçà, de ses dérivées au-delà
MOYENNE = 0.50                   # m : un moment AU POINT au bord d'un plot coulé ou à un angle rentrant (``lecture_au_point``)
ECHELLE, BOUT = 2.5, 2.0         # mailles : la moyenne de la largeur maillée, de part et d'autre ; le bout d'une bande sur un bord oblique


def _trapeze(F: np.ndarray, t: np.ndarray) -> np.ndarray:
    """L'intégrale par les trapèzes le long du dernier axe (numpy.trapezoid, sans dépendre de sa version)."""
    dt = np.diff(t)
    return ((F[..., 1:] + F[..., :-1]) * dt).sum(axis=-1) / 2.0


def _garde(d) -> np.ndarray:
    """La grille des éléments GARDÉS de la dalle (ny × nx)."""
    g = getattr(d, "_garde_grille", None)
    if g is None:
        g = np.zeros((d.ny, d.nx), bool)
        g[d.J, d.I] = True
        d._garde_grille = g
    return g


def _moments_au_coin(d, ue: np.ndarray, De, ci: int) -> np.ndarray:
    """mx, my, mxy (n × 3) au coin ``ci`` (``_COINS``) d'éléments de déplacements ``ue`` et de rigidité ``De``."""
    u, v = _COINS[ci]
    _, _, _, pxx, pyy, pxy = _base(u * d.a, v * d.b)
    c = ue @ (np.vstack([pxx, pyy, pxy]) @ d.Ci).T
    return np.stack([-De * (c[:, 0] + d.nu * c[:, 1]), -De * (c[:, 1] + d.nu * c[:, 0]), -De * (1 - d.nu) * c[:, 2]], 1)


def champs_noeuds(d, x: np.ndarray, seuls=None) -> Tuple[np.ndarray, np.ndarray]:
    """Moments mx, my, mxy (kNm/m) et efforts tranchants vx, vy (kN/m) aux NŒUDS (§ 4.2). Les moments sont pris aux coins
    des éléments, puis moyennés sur les éléments voisins ; les efforts tranchants au centre des éléments
    (vx = −D (w,xxx + w,xyy), vy = −D (w,yyy + w,xxy)), puis moyennés aux nœuds. Nœuds hors de la dalle : 0. ``seuls`` : les
    éléments retenus (un masque ; tous par défaut)."""
    nn = d.ndof // 3
    edofs, De = (d.edofs, d.De) if seuls is None else (d.edofs[seuls], d.De[seuls])
    en = edofs[:, 0::3] // 3
    X, Y = d.a / 2, d.b / 2
    z = np.zeros(12)
    pxxx, pxxy, pxyy, pyyy = z.copy(), z.copy(), z.copy(), z.copy()
    pxxx[6], pxxx[10] = 6, 6 * Y
    pxxy[7], pxxy[10] = 2, 6 * X
    pxyy[8], pxyy[11] = 2, 6 * Y
    pyyy[9], pyyy[11] = 6, 6 * X
    ue = x[edofs]
    vx = -De * (ue @ ((pxxx + pxyy) @ d.Ci))
    vy = -De * (ue @ ((pyyy + pxxy) @ d.Ci))
    M = np.zeros((nn, 3))
    V = np.zeros((nn, 2))
    cnt = np.zeros(nn)
    for ci in range(4):
        np.add.at(M, en[:, ci], _moments_au_coin(d, ue, De, ci))
        np.add.at(V, en[:, ci], np.stack([vx, vy], 1))
        np.add.at(cnt, en[:, ci], 1)
    ok = cnt > 0
    M[ok] /= cnt[ok, None]
    V[ok] /= cnt[ok, None]
    return M, V


def _interp(d, val: np.ndarray, X, Y) -> np.ndarray:
    """L'interpolation bilinéaire d'un champ aux nœuds, aux points (X, Y) ; un point hors des éléments de la dalle : 0."""
    nnx = d.nx + 1
    fx = (np.asarray(X, float) - d.x0) / d.a
    fy = (np.asarray(Y, float) - d.y0) / d.b
    i = np.clip(np.floor(fx).astype(int), 0, d.nx - 1)
    j = np.clip(np.floor(fy).astype(int), 0, d.ny - 1)
    u, v = fx - i, fy - j
    dedans = (fx >= -1e-9) & (fx <= d.nx + 1e-9) & (fy >= -1e-9) & (fy <= d.ny + 1e-9) & _garde(d)[j, i]
    n00 = j * nnx + i
    r = (1 - u) * (1 - v) * val[n00] + u * (1 - v) * val[n00 + 1] + u * v * val[n00 + 1 + nnx] + (1 - u) * v * val[n00 + nnx]
    return np.where(dedans, r, 0.0)


def integrer_bande(d, val: np.ndarray, p0, u, t0: float, t1: float, s: np.ndarray, nt=None) -> np.ndarray:
    """L'intégrale, sur la largeur t ∈ [t0, t1] — EXACTE, les bords interpolés (§ 4.3, test T15 : la méthode « centres
    d'éléments dans la bande » perd 20 % à la maille de 0,20 m) —, du champ aux nœuds ``val``, à chaque abscisse s le long
    de l'axe p0 + s·u. Rend un tableau de la taille de ``s``."""
    u = np.asarray(u, float)
    n = np.array([-u[1], u[0]])
    if nt is None:
        nt = 2 * int(np.ceil((t1 - t0) / min(d.a, d.b) * 8)) + 1
    t = np.linspace(t0, t1, nt)
    S, T = np.meshgrid(np.asarray(s, float), t, indexing="ij")
    X = p0[0] + S * u[0] + T * n[0]
    Y = p0[1] + S * u[1] + T * n[1]
    F = _interp(d, val, X.ravel(), Y.ravel()).reshape(S.shape)
    return _trapeze(F, t)


def rot_moments(M: np.ndarray, u) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Les moments dans le repère (u, n) : m_uu, m_nn, m_un (§ 4.3 : m_uu = mx·cos² + my·sin² + 2·mxy·sin·cos)."""
    c, s_ = u[0], u[1]
    mx, my, mxy = M[:, 0], M[:, 1], M[:, 2]
    muu = mx * c * c + my * s_ * s_ + 2 * mxy * c * s_
    mnn = mx * s_ * s_ + my * c * c - 2 * mxy * c * s_
    mun = (my - mx) * c * s_ + mxy * (c * c - s_ * s_)
    return muu, mnn, mun


def zones_chargees(modele: Dict) -> List:
    """Le NU de la zone chargée de chaque pied (V à d, lot 5, § 6) : celui de la surface d'appui (``geometrie.nu_charge`` : le
    carré de même aire d'une platine tournée par rapport aux bandes) ; sous un plot préfabriqué, du carré de diffusion ;
    sous un plot coulé en place, du plot entier. LA source de la lecture de V à d : le calcul, l'aide « Dans SCIA », le
    dessin de V(s) et la note la lisent."""
    pl = modele.get("plots")
    if pl and pl["type"] == "coule":
        return pl["polys"]
    if pl:
        return pl["diffusion"]
    return [G.nu_charge(p, modele.get("beta", 0.0)) for p in modele["plaques"]]


def carre_du_nu(modele: Dict) -> Optional[float]:
    """Le côté (m) du carré de même aire qui sert de nu aux surfaces d'appui (``zones_chargees``) ; None quand le nu est la
    surface elle-même, ou un plot."""
    p = modele["plaques"][0]
    return None if modele.get("plots") or G.cotes_paralleles(p, modele.get("beta", 0.0)) else math.sqrt(G.aire(p))


FACES = ("inf_x", "inf_y", "sup_x", "sup_y")


def lecture_v(s: np.ndarray, charge: Sequence[Tuple[float, float]], d_v: float) -> np.ndarray:
    """Les abscisses où V se lit : à d_v ou plus du bord de chaque zone chargée [(s1, s2)] de la bande."""
    return np.all([(s <= s1 - d_v + 1e-9) | (s >= s2 + d_v - 1e-9) for s1, s2 in charge], axis=0)


def beton_de_bande(contour: Sequence, p0, u, L: float, b: float, s: np.ndarray) -> Dict[str, np.ndarray]:
    """Le BÉTON sous une bande, à chaque abscisse s, le long de sa normale n = (−u_y, u_x) : {"beton" (sa largeur, m), "t1", "t2"
    (où il commence et où il finit, m depuis l'axe), "x1", "x2" (la distance du côté +b/2, du côté −b/2 au bord libre le plus
    proche de ceux que la coupe traverse, perpendiculairement à lui ; 0 : ce côté est hors de la dalle), "pente1", "pente2" (celle de
    ce bord sur l'axe de la bande, dt/ds : 0 pour un bord parallèle), "porte" (assez de béton pour y lire un effort par
    mètre : le quart de la bande — l'axe est dans la dalle, il ne manque qu'à la pointe d'un angle aigu)}. La largeur qui
    RÉSISTE est celle du béton (EN 1992-1-1 § 6.2.2), jamais celle d'une bande qui déborde (audit du 24/12/2026, GRUE-12)."""
    x = np.clip(np.asarray(s, float), 1e-6, L - 1e-6)
    q = [((c[0] - p0[0]) * u[0] + (c[1] - p0[1]) * u[1], -(c[0] - p0[0]) * u[1] + (c[1] - p0[1]) * u[0]) for c in contour]
    bords = [(sa, ta, sb, (tb - ta) / (sb - sa)) for (sa, ta), (sb, tb) in zip(q, q[1:] + q[:1]) if abs(sb - sa) > 1e-12]
    coupes = np.array([np.where((sa > x) != (sb > x), ta + (x - sa) * pente, np.nan) for sa, ta, sb, pente in bords])
    rang = np.argsort(coupes, axis=0)                     # (les NaN à la fin ; un contour fermé est coupé un nombre pair de fois)
    T, P = np.take_along_axis(coupes, rang, 0), np.array([pente for *_, pente in bords])[rang]
    k = 2 * (len(T) // 2)
    A, B, PA, PB = T[0:k:2], T[1:k:2], P[0:k:2], P[1:k:2]  # les morceaux de béton [A, B] le long de la normale, la pente de leurs bords
    a, z = np.maximum(A, -b / 2), np.minimum(B, b / 2)
    il_y_en_a = z > a + 1e-9
    rien = ~il_y_en_a.any(axis=0)
    beton = np.where(il_y_en_a, z - a, 0.0).sum(axis=0)
    beton = np.where(np.abs(beton - b) < 1e-9, b, beton)  # (toute la bande : sa largeur, au bit près)
    out = {"beton": beton, "porte": beton >= b / 4 - 1e-9, "t1": np.where(rien, 0.0, np.where(il_y_en_a, a, np.inf).min(axis=0)),
           "t2": np.where(rien, 0.0, np.where(il_y_en_a, z, -np.inf).max(axis=0))}
    ici = np.arange(len(x))
    for i, t, bout, hors in ((1, b / 2, PB, np.where(il_y_en_a, z, -np.inf).argmax(axis=0)), (2, -b / 2, PA, np.where(il_y_en_a, a, np.inf).argmin(axis=0))):
        dans = (A < t) & (t < B)
        xa, xb = np.where(dans, (t - A) / np.hypot(1.0, PA), 0.0), np.where(dans, (B - t) / np.hypot(1.0, PB), 0.0)
        j, la = dans.argmax(axis=0), dans.any(axis=0)
        out[f"x{i}"] = np.minimum(xa, xb).max(axis=0)
        out[f"pente{i}"] = np.where(la, np.where(xa < xb, PA, PB)[j, ici], np.where(rien, 0.0, bout[hors, ici]))
    return out


def torsion_passee(x: np.ndarray, h: float) -> np.ndarray:
    """La part f du moment de torsion m_sn qui reste dans la dalle à la distance x d'un bord libre : une plaque épaisse l'annule au
    bord sur une couche en exp(−√10·x / h) (Reissner), où la plaque mince le garde entier. f = 0 au bord et hors de la dalle, 1 à
    partir de h (il y manquerait 4 % : la même loi, ramenée à 1, sans saut)."""
    return np.minimum(1.0, (1.0 - np.exp(-RACINE_10 * np.maximum(x, 0.0) / h)) / (1.0 - math.exp(-RACINE_10)))


def geometrie_bandes(modele: Dict, d_v: float) -> List[Dict]:
    """Pour chaque bande : son axe (p0, u), sa longueur, ses abscisses s (pas maille / 4), le béton sous elle
    (``beton_de_bande``), les abscisses où V se lit (à d ou plus du nu des zones chargées de ses pieds), celles où l'axe est
    dans un plot coulé en place, et "f1", "f2" : la part du moment de torsion qui passe dans la dalle sur chacun de ses deux
    côtés (``torsion_passee`` ; 1 à h ou plus d'un bord libre)."""
    zch = zones_chargees(modele)
    pl = modele.get("plots")
    coules = pl["polys"] if pl and pl["type"] == "coule" else []
    maille, h = modele.get("maille", 0.25), modele["h"]
    out = []
    for bd in modele["bandes"]:
        p0, p1 = np.asarray(bd["debut"], float), np.asarray(bd["fin"], float)
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        s = np.arange(0.0, L + 1e-9, maille * PAS_S)
        inter = []
        for i in bd["pieds"]:
            proj = [float((np.asarray(v, float) - p0) @ u) for v in zch[i]]
            inter.append((min(proj), max(proj)))
        dans_pl = np.zeros(len(s), bool)                 # l'axe de la bande dans un plot coulé en place
        for q in coules:
            dans_pl |= dans_polygone(p0[0] + s * u[0], p0[1] + s * u[1], q)
        be = beton_de_bande(modele["contour"], p0, u, L, bd["largeur"], s)
        out.append({"bande": bd, "p0": p0, "u": u, "L": L, "s": s, "charge": inter, "dans_plot": dans_pl, "d_v": d_v, **be,
                    "ok_v": lecture_v(s, inter, d_v) & be["porte"],
                    "f1": torsion_passee(be["x1"], h), "f2": torsion_passee(be["x2"], h)})
    return out


def sur_la_maille(modele: Dict, d, geo: List[Dict]) -> List[Dict]:
    """Ce que la GRILLE ajoute à la géométrie des bandes (audit du 24/12/2026, GRUE-07 et GRUE-12). Quand tous les bords la suivent,
    rien ne change ; sinon :

        "echelle" : la largeur de béton ÷ celle des éléments gardés sous la bande, en moyenne sur 2,5 mailles de part et d'autre (un
                    bord hors de la grille est maillé à une demi-maille près : l'effort par mètre est celui des éléments, la
                    largeur celle du béton) ;
        "c1", "c2": où la torsion se lit pour le côté +b/2, pour le côté −b/2 (m depuis l'axe) : sur le côté, ou au premier point
                    maillé en rentrant dans la bande quand il est hors des éléments (donc au bord, pour une bande qui déborde ; au-delà
                    de l'axe quand le bord maillé y tombe : le fond d'une encoche à quelques centimètres des appuis) ;
        "part"    : la part de V qui se tire des MOMENTS près d'un bord OBLIQUE, maillé en escalier : les dérivées troisièmes de w
                    n'y convergent pas. 1 à moins d'une demi-maille du bord, 0 au-delà d'une maille et demie, sans saut ;
        "bouts"   : (au début, à la fin) la longueur où V descend en ligne droite à 0, sa valeur au bord libre, quand la bande
                    finit sur un bord oblique : deux mailles, jamais au-delà du nu intérieur du premier pied ;
        "coins"   : [(s, demi-longueur, sens)] des angles RENTRANTS sous la bande (le bout d'une encoche), où ``_au_coin`` lit V :
                    la demi-longueur est une maille, ou h/2 ; sens : +1 si la section se réduit après le coin, −1 avant, 0 si elle
                    ne change pas."""
    c = modele["contour"]
    obliques = [(np.asarray(p, float), np.asarray(q, float)) for p, q in zip(c, list(c[1:]) + [c[0]])
                if abs(p[0] - q[0]) > 1e-9 and abs(p[1] - q[1]) > 1e-9]
    un = np.ones((d.nx + 1) * (d.ny + 1))
    a = max(d.a, d.b)
    rentre = np.linspace(1e-6, 1.5 * a, 13)               # (1e-6 : un côté exactement sur le bord d'un élément est dedans)
    out = []
    for g in geo:
        b, u, p0, s, L = g["bande"]["largeur"], g["u"], g["p0"], g["s"], g["L"]
        n = np.array([-u[1], u[0]])
        cotes = []
        for signe, bord in ((1.0, g["t2"]), (-1.0, g["t1"])):
            T = bord[:, None] - signe * np.minimum(rentre[None, :], np.maximum(signe * bord + b / 2, 0.0)[:, None])
            dans = _interp(d, un, p0[0] + s[:, None] * u[0] + T * n[0], p0[1] + s[:, None] * u[1] + T * n[1]) > 0.5
            cotes.append(np.where(dans.any(axis=1), T[np.arange(len(s)), dans.argmax(axis=1)], bord))
        ech, part, bouts = np.ones(len(s)), np.zeros(len(s)), [0.0, 0.0]
        larg = integrer_bande(d, un, p0, u, -b / 2, b / 2, s)
        if np.abs(larg - g["beton"]).max() > 1e-6:
            fen = np.ones(2 * max(1, int(round(ECHELLE * a / max(s[1] - s[0], 1e-9)))) + 1)
            ech = np.convolve(g["beton"], fen)[len(fen) // 2:][:len(s)] / np.maximum(np.convolve(larg, fen)[len(fen) // 2:][:len(s)], 1e-9)
        if obliques:
            loin = np.full(len(s), np.inf)
            for t in np.linspace(-b / 2, b / 2, 5):
                P = p0[None, :] + s[:, None] * u[None, :] + np.clip(t, g["t1"], g["t2"])[:, None] * n[None, :]
                loin = np.minimum(loin, np.min([_distance(P, p, q) for p, q in obliques], axis=0))
            part = np.clip((PRES_OBLIQUE[1] - loin / a) / (PRES_OBLIQUE[1] - PRES_OBLIQUE[0]), 0.0, 1.0)
            nus = (min((s2 for _, s2 in g["charge"]), default=L), L - max((s1 for s1, _ in g["charge"]), default=0.0))
            for i, (bout, nu) in enumerate(zip((p0, p0 + L * u), nus)):
                if min(float(_distance(bout[None, :], p, q)[0]) for p, q in obliques) < 1e-6:
                    bouts[i] = max(0.0, min(BOUT * a, nu))
        coins, w = [], max(a, modele["h"] / 2)
        for q in angles_rentrants(c):
            sq, tq = float((np.asarray(q) - p0) @ u), float((np.asarray(q) - p0) @ n)
            if abs(tq) < b / 2 + a / 2 and -w < sq < L + w:
                avant, apres = (float(np.interp(np.clip(sq + e, 0.0, L), s, g["beton"])) for e in (-w, w))
                coins.append((sq, w, 0 if abs(tq) > b / 2 or abs(apres - avant) < 1e-6 else 1 if apres < avant else -1))
        out.append(dict(g, echelle=ech, part=part, bouts=tuple(bouts), c1=cotes[0], c2=cotes[1], coins=sorted(coins)))
    return out


def _distance(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """La distance de chaque point (n × 2) au segment ab."""
    e = b - a
    t = np.clip((P - a) @ e / max(float(e @ e), 1e-18), 0.0, 1.0)
    return np.hypot(*(P - (a + t[:, None] * e)).T)


def tranchant(d, V: np.ndarray, M: np.ndarray, g: Dict, mun: np.ndarray, Mi: np.ndarray) -> np.ndarray:
    """V(s) d'une bande (kN, sur son béton), avec son signe : l'intégrale de l'effort de la plaque mince sur la largeur (annexe A),
    moins ce que la plaque mince concentre au bord libre. Elle y laisse courir, LE LONG DU BORD, un effort égal au moment de torsion
    m_τν pris dans le repère de ce bord (τ le long, ν en travers), que l'intégrale ne voit pas ; dans la dalle il passe sur une couche
    de l'ordre de h/2 (``torsion_passee`` : f), que la coupe traverse tout entière, quel que soit l'angle du bord et de la bande :

        V(s) = ∫ (vx·ux + vy·uy) dt − (1 − f₁)·m_τν(+b/2) + (1 − f₂)·m_τν(−b/2)
             = [M(s + δ) − M(s − δ)] ÷ 2δ + m₁ − m₂ − (1 − f₁)·m_τν(+b/2) + (1 − f₂)·m_τν(−b/2)

    m₁, m₂ : la torsion m_sn dans le repère de la bande sur un côté qui est dans la dalle, m_τν sur un côté qui est au bord. Pour un bord
    parallèle à la bande, m_τν = m_sn. Les deux lignes sont le même effort (l'équilibre d'une tranche de la bande) : la première quand
    les bords suivent la grille — à h ou plus d'un bord, V est celui de l'annexe A, inchangé —, la seconde près d'un bord oblique
    (``g["part"]``), où les dérivées troisièmes ne convergent pas ; δ : une maille (d si d est plus petit : la différence ne mord pas
    sur la zone chargée). L'échelle béton ÷ maille ne porte que sur l'intégrale : ce qui court au bord ne dépend pas de la largeur.
    Une coupe entière partagée en bandes équilibre la statique : le terme d'un côté commun s'annule entre les deux bandes (audit du
    24/12/2026, GRUE-07, GRUE-12, GRUE-16 ; relecture : le bord traversé de biais, l'encoche)."""
    u, p0, b, s, part = g["u"], g["p0"], g["bande"]["largeur"], g["s"], g["part"]
    n = np.array([-u[1], u[0]])
    m, bord = [], []
    for i in ("1", "2"):
        X, Y = (p0[k] + s * u[k] + g["c" + i] * n[k] for k in (0, 1))
        m.append(_interp(d, mun, X, Y))
        bord.append(_torsion_au_bord(d, M, u, g["pente" + i], X, Y, m[-1]))
        m[-1] = np.where(g["x" + i] > 0, m[-1], bord[-1])
    Vi = integrer_bande(d, V[:, 0] * u[0] + V[:, 1] * u[1], p0, u, -b / 2, b / 2, s)
    if (part > 0).any() and len(s) > 2:
        k = max(1, min(int(round(1.0 / PAS_S)), int(g["d_v"] / (s[1] - s[0]) + 1e-9)))
        i1, i2 = np.maximum(np.arange(len(s)) - k, 0), np.minimum(np.arange(len(s)) + k, len(s) - 1)
        Vi = (1.0 - part) * Vi + part * ((Mi[i2] - Mi[i1]) / (s[i2] - s[i1]) + m[0] - m[1])
    Vi = _au_coin(s, Vi * g["echelle"] - (1.0 - g["f1"]) * bord[0] + (1.0 - g["f2"]) * bord[1], g["coins"])
    for l, x in zip(g["bouts"], (s, g["L"] - s)):            # (V est nul au bord libre où la bande finit)
        if l > 0:
            Vi = np.where(x < l, np.interp(l if x is s else g["L"] - l, s, Vi) * np.maximum(x, 0.0) / l, Vi)
    return Vi


def _torsion_au_bord(d, M: np.ndarray, u, pente: np.ndarray, X: np.ndarray, Y: np.ndarray, msn: np.ndarray) -> np.ndarray:
    """m_τν aux points (X, Y), dans le repère du bord de pente ``pente`` sur l'axe u de la bande ; ``msn`` pour un bord parallèle."""
    biais = np.abs(pente) > 1e-9
    if not biais.any():
        return msn
    r = np.hypot(1.0, pente)
    c, s_ = (u[0] - pente * u[1]) / r, (u[1] + pente * u[0]) / r
    mx, my, mxy = (_interp(d, M[:, k], X, Y) for k in range(3))
    return np.where(biais, (my - mx) * c * s_ + mxy * (c * c - s_ * s_), msn)


def _au_coin(s: np.ndarray, Vi: np.ndarray, coins: Sequence) -> np.ndarray:
    """V près d'un angle rentrant. Dans la dalle, V (en kN) y passe sans saut, et la section se réduit d'un coup : l'effort par mètre y
    est le plus fort. Une plaque mince en fait un pic qui monte sans fin quand la maille s'affine (un creux d'un côté, une pointe de
    l'autre). V se lit donc à une demi-longueur w du coin, de part et d'autre, et va en ligne droite jusqu'à sa valeur au coin : celle de
    la section RÉDUITE, prolongée jusqu'à lui si elle y monte ; la droite entre les deux lectures si la section ne change pas."""
    out = Vi.copy()
    for i, (sc, w, sens) in enumerate(coins):
        a0 = max(s[0], sc - w, *(q + r / 2 for q, r, _ in coins[:i] if q + r > sc - w))
        a1 = min(s[-1], sc + w, *(q - r / 2 for q, r, _ in coins[i + 1:] if q - r < sc + w))
        v0, v1 = np.interp([a0, a1], s, Vi)
        pres, loin = (v1, float(np.interp(min(s[-1], a1 + w), s, Vi))) if sens > 0 else (v0, float(np.interp(max(s[0], a0 - w), s, Vi)))
        vc = pres + (pres - loin if abs(pres) > abs(loin) and pres * loin > 0 else 0.0) if sens else np.interp(sc, [a0, a1], [v0, v1])
        out = np.where((s > a0) & (s < a1), np.interp(s, [a0, sc, a1], [v0, vc, v1]), out)
    return out


def angles_rentrants(contour: Sequence) -> List[Tuple[float, float]]:
    """Les sommets RENTRANTS du contour (l'angle d'une dalle en L, ceux d'une encoche)."""
    c = G.sens_trigo(contour)
    return [q for p, q, r in zip(c[-1:] + c[:-1], c, c[1:] + c[:1])
            if (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]) < -1e-9]


def lecture_au_point(modele: Dict, d) -> Dict:
    """Comment les moments AU POINT se lisent aux nœuds — les cartes, les zones rouges, les renforts locaux, la hauteur de béton
    (audit du 24/12/2026, GRUE-18). Au coin d'un plot coulé (une partie plus épaisse), comme à un angle rentrant du contour, le
    moment d'une plaque est un pic qui monte sans fin quand la maille s'affine, et la moyenne au nœud y mélangeait la dalle et le
    plot. Il se lit donc CÔTÉ DALLE, et en MOYENNE sur 0,50 m en travers des barres (la largeur des bandes) à moins de 0,50 m
    d'un plot coulé ou d'un angle rentrant — la fenêtre s'arrête au coin, elle ne le passe pas : le long du bord du plot, ou de
    l'angle vers l'intérieur de la dalle — ; ailleurs, au nœud. Rend {"minces" (les éléments de la dalle hors des plots coulés ;
    None : tous), "actif" (nny × nnx : les nœuds qui en touchent un ; les autres sont dans un plot, où la section est plus haute),
    "zone" (nny × nnx : les nœuds lus en moyenne ; None : aucun), "y", "x" (``_fenetres`` de m_x, le long de y ; de m_y),
    "moyennes" (où : « plots », « angles »)}."""
    nnx, nny = d.nx + 1, d.ny + 1
    pl = modele.get("plots")
    coules = pl["polys"] if pl and pl["type"] == "coule" else []
    minces = d.De <= d.D * (1 + 1e-9) if coules else np.ones(len(d.De), bool)
    actif = np.zeros(nnx * nny, bool)
    actif[np.unique(d.edofs[minces][:, 0::3] // 3)] = True
    rentrants = angles_rentrants(modele["contour"])
    out = {"minces": minces if coules else None, "actif": actif.reshape(nny, nnx), "zone": None,
           "moyennes": [mot for mot, ou in (("plots", coules), ("angles", rentrants)) if ou]}
    if not coules and not rentrants:
        return out
    X, Y = d.x0 + np.arange(nnx) * d.a, d.y0 + np.arange(nny) * d.b
    P = np.column_stack([np.tile(X, nny), np.repeat(Y, nnx)])
    segs = [(np.asarray(p, float), np.asarray(q, float)) for c in coules for p, q in zip(c, list(c[1:]) + [c[0]])] + \
        [(np.asarray(p, float), np.asarray(p, float)) for p in rentrants]
    out["zone"] = (np.min([_distance(P, p, q) for p, q in segs], axis=0) <= MOYENNE + 1e-9).reshape(nny, nnx) & out["actif"]
    g = np.zeros((d.ny + 2, d.nx + 2), int)               # (les éléments minces, une rangée vide autour)
    g[d.J[minces] + 1, d.I[minces] + 1] = 1
    # le coin tel qu'il est maillé : le nœud entouré de trois éléments minces le plus proche (le plus proche tout court, à défaut)
    coins = (g[:-1, :-1] + g[:-1, 1:] + g[1:, :-1] + g[1:, 1:]) == 3
    cy, cx = np.zeros((nny, nnx), bool), np.zeros((nny, nnx), bool)
    for q in [p for c in coules for p in c] + rentrants:
        loin = np.hypot((X[None, :] - q[0]) / d.a, (Y[:, None] - q[1]) / d.b)
        jc, ic = np.unravel_index(int(np.argmin(np.where(coins & (loin < 1.5), loin - 10.0, loin))), loin.shape)
        cy[jc, np.abs(X - X[ic]) <= MOYENNE + 1e-9] = True
        cx[np.abs(Y - Y[jc]) <= MOYENNE + 1e-9, ic] = True
    out["y"] = _fenetres((g[1:-1, :-1] + g[1:-1, 1:]) > 0, cy, d.b)
    out["x"] = _fenetres(((g[:-1, 1:-1] + g[1:, 1:-1]) > 0).T, cx.T, d.a)
    return out


def _fenetres(bord: np.ndarray, coupe: np.ndarray, pas: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Les fenêtres de 0,50 m le long de lignes de nœuds : ``bord`` (n − 1 × lignes) dit si l'arête j → j + 1 est dans la dalle,
    ``coupe`` (n × lignes) les nœuds qu'une fenêtre ne passe pas. Rend [(a, b), (a, b)] : pour chaque nœud, sa fenêtre [a, b] en
    pas, centrée sur lui et décalée pour rester sur son tronçon — deux pour un nœud de coupe : celle d'avant, celle d'après."""
    n = len(bord) + 1
    bas, haut = np.empty(coupe.shape), np.empty(coupe.shape)
    bas[0], haut[-1] = 0, n - 1
    for j in range(1, n):
        bas[j] = np.where(bord[j - 1], np.where(coupe[j - 1], j - 1, bas[j - 1]), j)
        haut[-1 - j] = np.where(bord[-j], np.where(coupe[-j], n - j, haut[-j]), n - 1 - j)
    ici, m = np.arange(n)[:, None], MOYENNE / pas
    out = []
    for lo, hi in ((bas, np.where(coupe, ici, haut)), (np.where(coupe, ici, bas), haut)):
        a = np.clip(ici - m / 2, lo, np.maximum(lo, hi - m))
        out.append((a, np.minimum(a + m, hi)))
    return out


def _moyenne(debut: np.ndarray, fin: np.ndarray, fenetres) -> np.ndarray:
    """La moyenne exacte, sur la fenêtre de chaque nœud, d'un champ linéaire le long de chaque arête (``debut``, ``fin`` : ses deux
    valeurs ; n − 1 × lignes) ; la plus forte des deux pour un nœud de coupe ; NaN pour un nœud sans fenêtre."""
    cumul = np.vstack([np.zeros((1, debut.shape[1])), np.cumsum((debut + fin) / 2, axis=0)])

    def primitive(t):
        j = np.minimum(np.floor(t + 1e-9).astype(int), len(debut) - 1)
        r = t - j
        v0, v1 = np.take_along_axis(debut, j, 0), np.take_along_axis(fin, j, 0)
        return np.take_along_axis(cumul, j, 0) + v0 * r + (v1 - v0) * r * r / 2
    v = [np.where(b - a > 1e-9, (primitive(b) - primitive(a)) / np.maximum(b - a, 1e-9), np.nan) for a, b in fenetres]
    v = [np.where(np.isnan(x), y, x) for x, y in ((v[0], v[1]), (v[1], v[0]))]
    return np.where(np.abs(v[0]) >= np.abs(v[1]), v[0], v[1])


def moments_au_point(d, M: np.ndarray, x: np.ndarray, lecture: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """(m_x, m_y) au point (nny × nnx, kNm/m) d'un cas (``M`` : ses moments aux nœuds, ``x`` : ses déplacements), lus comme le dit
    ``lecture_au_point`` ; dans un plot coulé, le moment du plot (hors des extrêmes)."""
    forme = (d.ny + 1, d.nx + 1)
    mx, my = M[:, 0].reshape(forme), M[:, 1].reshape(forme)
    if lecture["minces"] is not None:
        S = champs_noeuds(d, x, lecture["minces"])[0]
        mx, my = (np.where(lecture["actif"], S[:, i].reshape(forme), v) for i, v in ((0, mx), (1, my)))
    if lecture["zone"] is None:
        return mx, my
    e = slice(None) if lecture["minces"] is None else lecture["minces"]
    I, J, ue, De = d.I[e], d.J[e], x[d.edofs[e]], d.De[e]
    coin = [_moments_au_coin(d, ue, De, ci) for ci in range(4)]
    out = []
    # (m_x le long de y : une arête verticale est le bord gauche de l'élément de droite (coins 0, 3) et le bord droit de celui de
    #  gauche (coins 1, 2) ; m_y le long de x : le bas de l'élément du dessus (0, 1), le haut de celui du dessous (3, 2))
    for m, comp, sens, cotes, forme_ in ((mx, 0, "y", ((J, I, 0, 3), (J, I + 1, 1, 2)), (d.ny, d.nx + 1)),
                                         (my.T, 1, "x", ((I, J, 0, 1), (I, J + 1, 3, 2)), (d.nx, d.ny + 1))):
        debut, fin, n = np.zeros(forme_), np.zeros(forme_), np.zeros(forme_)
        for j, i, c0, c1 in cotes:
            np.add.at(debut, (j, i), coin[c0][:, comp])
            np.add.at(fin, (j, i), coin[c1][:, comp])
            np.add.at(n, (j, i), 1.0)
        v = _moyenne(debut / np.maximum(n, 1.0), fin / np.maximum(n, 1.0), lecture[sens])
        zone = lecture["zone"] if comp == 0 else lecture["zone"].T
        out.append(np.where(zone & ~np.isnan(v), v, m))
    return out[0], out[1].T


EGALITE_CAS = 1e-6              # deux cas « égaux » à 10⁻⁶ près (relatif) : le bruit du calcul entre deux positions symétriques


def _mieux(rb: Dict, cle: str, v: float, plus: bool, cas: str, k: float) -> None:
    """Retient (valeur, cas, k) si ``v`` dépasse franchement la valeur gardée — à égalité (10⁻⁶ près, relatif : deux positions
    symétriques diffèrent du bruit du calcul, qui n'est pas celui de l'annexe), le PREMIER cas dans l'ordre des jeux, des
    positions et des k garde la place, comme dans l'annexe A."""
    ref = rb["dim"][cle][0]
    tol = EGALITE_CAS * max(1.0, abs(ref)) if np.isfinite(ref) else 0.0
    if (v > ref + tol) if plus else (v < ref - tol):
        rb["dim"][cle] = (float(v), cas, k)


def par_metre(rb: Dict, cle: str) -> np.ndarray:
    """Un effort d'une bande (« Mmax », « Mmin », « Vabs ») par mètre de BÉTON sous elle, à chaque abscisse (0 où il n'y a pas
    assez de béton pour le lire : ``beton_de_bande``, "porte")."""
    return np.where(rb["porte"], rb[cle] / np.maximum(rb["beton"], 1e-9), 0.0)


def enveloppe(modele: Dict, resultats: Sequence[Dict], d_v: float) -> Optional[Dict]:
    """Les efforts ELS de la fondation, en ENVELOPPE de tous les cas de tous les ``resultats`` (un par k coché « SCIA » :
    ``verification.calculer``, avec ses cas et les déplacements de chaque cas). ``d_v`` : la distance à laquelle V se lit
    du bord des zones chargées (h − 6 cm, la valeur de l'annexe A).

    Rend {"bandes": [par bande : "nom", "debut", "fin", "s" (m), "Mmax", "Mmin" (kNm, intégrés sur le béton de la bande), "Vmax",
           "Vmin" (kN : l'enveloppe de V AVEC SON SIGNE — ``tranchant`` ; M > 0 fibre inférieure tendue, V a le signe de dM/ds :
           positif avant un pied, négatif après), "Vabs" (kN : max(Vmax, −Vmin), l'enveloppe de |V|),
           "ok_v", "dans_plot", "charge", "largeur", "p0", "u", "L", "pieds" ; "beton" (la largeur de BÉTON sous la bande, m),
           "porte", "t1", "t2" (``beton_de_bande``) ; "M_plus", "M_moins" (hors des plots coulés : au nu du plot), "m_plus", "m_moins" (les
           plus forts PAR MÈTRE DE BÉTON, kNm/m ; "i_m_plus", "i_m_moins" : leur rang dans "s" — devant une encoche, ce n'est pas celui de
           M_plus, M_moins), "M_plus_plot", "M_moins_plot" (dans les plots coulés, pour information, ou
           None), "V_d" (le plus grand |V| par mètre de béton à d_v ou plus du nu des zones chargées, en kN ; None quand AUCUNE
           abscisse n'y est — V à d ne se lit pas, ce qui n'est pas « V = 0 »), "b_V_d" (la largeur de béton où il est lu),
           "i_V_d" (son rang dans "s"), "cas_M_plus", "cas_M_moins", "cas_V_d" ((nom du cas, k) de chaque valeur par mètre, ou None)],
          "noeuds": {"inf_x" (mx maxi), "sup_x" (mx mini), "inf_y", "sup_y"} (kNm/m, nny × nnx : les moments au point, comme
                    la carte 2D de SCIA — au bord d'un plot coulé et à un angle rentrant, ``lecture_au_point``),
          "extremes": {"inf_x", "inf_y" (maxi), "sup_x", "sup_y" (mini)} (hors des plots coulés), "cas_extremes" (idem :
                    (cas, k)),
          "grille": {"nx", "ny" (nœuds par ligne et par colonne), "x0", "y0", "a", "b", "actif"}, "pieds", "largeur",
          "d_v", "nu_carre" (``carre_du_nu``), "moyennes" (``lecture_au_point``), "ks"} — None sans résultat."""
    res = None
    for r in resultats:
        d = r["dalle"]
        nnx, nny = d.nx + 1, d.ny + 1
        if res is None:                                    # (le même maillage pour tous les k : la géométrie une fois)
            geo = sur_la_maille(modele, d, geometrie_bandes(modele, d_v))
            lecture = lecture_au_point(modele, d)
            actif = lecture["actif"]
            plus, moins = np.full((nny, nnx), -np.inf), np.full((nny, nnx), np.inf)
            res = {"bandes": [{"nom": g["bande"]["nom"], "debut": g["bande"]["debut"], "fin": g["bande"]["fin"], "s": g["s"],
                               "Mmax": np.full(len(g["s"]), -np.inf), "Mmin": np.full(len(g["s"]), np.inf),
                               "Vmax": np.full(len(g["s"]), -np.inf), "Vmin": np.full(len(g["s"]), np.inf),
                               "Vabs": np.zeros(len(g["s"])), "ok_v": g["ok_v"], "dans_plot": g["dans_plot"], "charge": g["charge"],
                               "largeur": g["bande"]["largeur"], "p0": g["p0"], "u": g["u"], "L": g["L"], "pieds": g["bande"]["pieds"],
                               "beton": g["beton"], "porte": g["porte"], "t1": g["t1"], "t2": g["t2"],
                               "dim": {"M_plus": (-np.inf, None, None), "M_moins": (np.inf, None, None), "V_d": (-np.inf, None, None)}}
                              for g in geo],
                   "noeuds": {"inf_x": plus.copy(), "sup_x": moins.copy(), "inf_y": plus.copy(), "sup_y": moins.copy()},
                   "extremes": {"inf_x": -np.inf, "inf_y": -np.inf, "sup_x": np.inf, "sup_y": np.inf},
                   "cas_extremes": {k_: None for k_ in FACES},
                   "grille": {"nx": nnx, "ny": nny, "x0": d.x0, "y0": d.y0, "a": d.a, "b": d.b, "actif": actif},
                   "pieds": [G.centre_gravite(p) for p in modele["plaques"]], "largeur": modele["bandes"][0]["largeur"] if modele["bandes"] else None,
                   "d_v": d_v, "nu_carre": carre_du_nu(modele), "moyennes": lecture["moyennes"], "ks": []}
        res["ks"].append(r["k"])
        no, ex, cx = res["noeuds"], res["extremes"], res["cas_extremes"]
        # (les cas parcourus JEU PAR JEU, dans l'ordre des positions — l'ordre de l'annexe A : à égalité, deux positions
        # symétriques (3.b et 3.g) donnent la même valeur, et le cas dimensionnant retenu est le premier de cet ordre)
        for c, x in sorted(zip(r["cas"], r["deplacements"]), key=lambda t: (t[0]["jeu"], t[0]["nom"].split(".")[-1])):
            M, V = champs_noeuds(d, x)
            for rb, g in zip(res["bandes"], geo):
                u, p0, b = g["u"], g["p0"], g["bande"]["largeur"]
                muu, _, mun = rot_moments(M, u)
                Mi = integrer_bande(d, muu, p0, u, -b / 2, b / 2, g["s"])
                Vi = tranchant(d, V, M, g, mun, Mi)
                Mi = Mi * g["echelle"]
                rb["Mmax"] = np.maximum(rb["Mmax"], Mi)
                rb["Mmin"] = np.minimum(rb["Mmin"], Mi)
                # (V avec son signe, sans valeur absolue ; la dérivée de M(s) seule perdrait le terme en mxy : V à d tomberait de
                #  84 à 54 kN sur la dalle 10,70 — ``tranchant`` l'ajoute)
                rb["Vmax"] = np.maximum(rb["Vmax"], Vi)
                rb["Vmin"] = np.minimum(rb["Vmin"], Vi)
                rb["Vabs"] = np.maximum(rb["Vabs"], np.abs(Vi))
                hp = ~g["dans_plot"] & g["porte"]
                if hp.any():                                       # (par mètre de BÉTON, comme V)
                    par_m = Mi[hp] * (b / g["beton"][hp])
                    _mieux(rb, "M_plus", float(par_m.max()), True, c["nom"], r["k"])
                    _mieux(rb, "M_moins", float(par_m.min()), False, c["nom"], r["k"])
                if g["ok_v"].any():                            # (V par mètre de BÉTON : ramené à la largeur entière de la bande)
                    _mieux(rb, "V_d", float((np.abs(Vi)[g["ok_v"]] * (b / g["beton"][g["ok_v"]])).max()), True, c["nom"], r["k"])
            mx, my = moments_au_point(d, M, x, lecture)
            no["inf_x"] = np.maximum(no["inf_x"], mx)
            no["sup_x"] = np.minimum(no["sup_x"], mx)
            no["inf_y"] = np.maximum(no["inf_y"], my)
            no["sup_y"] = np.minimum(no["sup_y"], my)
            if actif.any():
                for cle, m_, plus_ in (("inf_x", mx, True), ("sup_x", mx, False), ("inf_y", my, True), ("sup_y", my, False)):
                    v = float(m_[actif].max() if plus_ else m_[actif].min())
                    if (v > ex[cle] + 1e-9) if plus_ else (v < ex[cle] - 1e-9):
                        ex[cle], cx[cle] = v, (c["nom"], r["k"])
    if res is None:
        return None
    for rb in res["bandes"]:
        hp, dp = ~rb["dans_plot"], rb["dans_plot"]
        rb["M_plus"] = float(rb["Mmax"][hp].max()) if hp.any() else None
        rb["M_moins"] = float(rb["Mmin"][hp].min()) if hp.any() else None
        ip, im = int(np.argmax(np.where(hp, par_metre(rb, "Mmax"), -np.inf))), int(np.argmin(np.where(hp, par_metre(rb, "Mmin"), np.inf)))
        rb["i_m_plus"], rb["m_plus"] = (ip, float(par_metre(rb, "Mmax")[ip])) if hp.any() else (None, None)
        rb["i_m_moins"], rb["m_moins"] = (im, float(par_metre(rb, "Mmin")[im])) if hp.any() else (None, None)
        rb["M_plus_plot"] = float(rb["Mmax"][dp].max()) if dp.any() else None
        rb["M_moins_plot"] = float(rb["Mmin"][dp].min()) if dp.any() else None
        i = int(np.argmax(np.where(rb["ok_v"], par_metre(rb, "Vabs"), -np.inf))) if rb["ok_v"].any() else None
        rb["i_V_d"], rb["V_d"], rb["b_V_d"] = (i, float(rb["Vabs"][i]), float(rb["beton"][i])) if i is not None else (None, None, None)
        dim = rb.pop("dim")
        rb["cas_M_plus"], rb["cas_M_moins"], rb["cas_V_d"] = (dim[c][1:] if dim[c][1] is not None else None for c in ("M_plus", "M_moins", "V_d"))
    return res
