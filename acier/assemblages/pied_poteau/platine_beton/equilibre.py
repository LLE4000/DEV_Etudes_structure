# -*- coding: utf-8 -*-
"""Équilibre d'une platine rigide sous N + Mx + My — deux modèles, aucun maillage.

ÉLASTIQUE (répartition) : lit de ressorts de raideur ``kc`` SANS TRACTION sur
l'aire efficace, tiges = ressorts de raideur ``kb`` EN TRACTION SEULEMENT ;
inconnue : le plan de pénétration w = a + bx·x + by·y ; trois équations
(N, Mx, My), le minimum d'une énergie convexe, trouvé par Newton (intégrales
et raideur exactes sur les polygones de contact). C'est le modèle
qu'EN 1992-4 (section 6) impose pour dériver les efforts dans les fixations :
platine rigide, théorie de l'élasticité.

PLASTIQUE (résistance) : bloc à ``fjd`` sur la partie comprimée de l'aire
efficace, tiges du côté tendu À LEUR RÉSISTANCE (champ extrémal du théorème
statique : contraintes bornées, équilibre linéaire → le domaine des charges
équilibrables est convexe et sa frontière est tracée par ces champs
« tout ou rien ») ; balayage de l'orientation de l'axe neutre → frontière du
domaine (Mx, My) résistant à N. Une tige située exactement sur l'axe neutre
porte la fraction que l'équilibre de N impose.

NIVEAU 1 (verdict) : capacité uniaxiale au modèle de la Table 6.7
d'EN 1993-1-8 — résultante comprimée au centre de la bande de la paroi
comprimée, tiges du côté opposé réparties linéairement depuis ce centre,
plafonnées — puis interaction LINÉAIRE des deux axes, conservative par
convexité.

Unités internes : N, mm, N·mm, MPa, N/mm³. Signes : N > 0 compression ;
Mx > 0 comprime y > 0 ; My > 0 comprime x > 0.
"""
import math
from functools import lru_cache

from .geometrie import aire, clip, moments

TWO_PI = 2 * math.pi
DEUX_COTES = "tiges des deux côtés tendues"          # la branche du niveau 1, nommée aussi par la note


# ------------------------------------------------------------ élastique
def _pression(rects, a, bx, by):
    """Pour w = a + bx·x + by·y : (∫w, ∫w·x, ∫w·y) sur la partie w ≥ 0 de
    chaque rectangle, et les polygones de contact."""
    nn = math.hypot(bx, by)
    F = Sx = Sy = 0.0
    polys = []
    for (x0, y0, x1, y1) in rects:
        poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        part = (poly if a > 0 else []) if nn < 1e-15 else clip(poly, bx, by, -a)
        if len(part) < 3:
            continue
        A, sx, sy, ixx, ixy, iyy = moments(part)
        F += a * A + bx * sx + by * sy
        Sx += a * sx + bx * ixx + by * ixy
        Sy += a * sy + bx * ixy + by * iyy
        polys.append(part)
    return F, Sx, Sy, polys


def _resoudre3(J, r):
    """Résolution de J·du = r (3 × 3) par élimination de Gauss avec pivot."""
    M = [row[:] + [r[i]] for i, row in enumerate(J)]
    for c in range(3):
        p = max(range(c, 3), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < 1e-300:
            raise ZeroDivisionError("jacobien singulier")
        M[c], M[p] = M[p], M[c]
        for i in range(3):
            if i != c:
                f = M[i][c] / M[c][c]
                for j in range(c, 4):
                    M[i][j] -= f * M[c][j]
    return [M[i][3] / M[i][i] for i in range(3)]


L_REF = 200.0      # mm : les rotations comptées en pénétration à 200 mm de l'axe (conditionnement du système)
W_MAXI = 1e6       # mm : au-delà, l'énergie descend sans fin — aucun équilibre


def elastique(rects, tiges, kc, kb, N, Mx, My, iter_max=300):
    """Répartition élastique. ``rects`` : aire efficace ; ``tiges`` : [(x, y)] ;
    ``kc`` (N/mm³), ``kb`` (N/mm). Retourne un dict : ``ok``, ``a, bx, by``,
    ``contact`` (polygones), ``A_c``, ``C`` (N), ``xC, yC``, ``T`` (N par tige),
    ``pmax`` (MPa), ``iter``.

    L'équilibre est le minimum de ½·kc·∫max(0 ; w)² + ½·kb·Σmax(0 ; −w)² −
    (N·a + My·bx + Mx·by), convexe : son gradient est ce qui manque à
    l'équilibre, sa dérivée seconde la raideur de ce qui travaille (contact et
    tiges tendues). Newton, le pas réduit tant que l'ÉNERGIE ne baisse pas ;
    platine soulevée (N < 0) : départ toutes tiges tendues, sans contact. Sans
    équilibre possible l'énergie descend sans fin : ``ok`` faux. Jusqu'au
    24/12/2026 le pas était réduit sur le RÉSIDU, qui peut monter quand le
    dernier bout d'appui disparaît : un pied soulevé avec un petit moment sur
    dix était refusé, « équilibre introuvable »."""
    A_tot = sum((x1 - x0) * (y1 - y0) for (x0, y0, x1, y1) in rects)
    res = dict(ok=True, a=0.0, bx=0.0, by=0.0, contact=[], A_c=0.0, C=0.0, xC=0.0, yC=0.0,
               T=[0.0] * len(tiges), pmax=0.0, iter=0)
    if abs(N) < 1e-9 and abs(Mx) < 1e-9 and abs(My) < 1e-9:
        return res
    efforts = (N, My, Mx)                                             # les travaux de a, bx, by
    ech = (max(abs(N), 1e3), max(abs(My), 1e5), max(abs(Mx), 1e5))

    def etat(u):
        """``(énergie, gradient, dérivée seconde)`` au plan ``u`` = (a, bx, by)."""
        a, bx, by = u
        plat = math.hypot(bx, by) < 1e-15
        W = -sum(f * x for f, x in zip(efforts, u))
        g = [-f for f in efforts]
        H = [[0.0] * 3 for _ in range(3)]
        for (x0, y0, x1, y1) in rects:
            poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            part = (poly if a > 0 else []) if plat else clip(poly, bx, by, -a)
            if len(part) < 3:
                continue
            A, sx, sy, ixx, ixy, iyy = moments(part)
            for i, ligne in enumerate(((A, sx, sy), (sx, ixx, ixy), (sy, ixy, iyy))):
                f = kc * (ligne[0] * a + ligne[1] * bx + ligne[2] * by)
                W += 0.5 * f * u[i]
                g[i] += f
                for j in range(3):
                    H[i][j] += kc * ligne[j]
        for (x, y) in tiges:
            w = a + bx * x + by * y
            if w < 0:
                e = (1.0, x, y)
                W += 0.5 * kb * w * w
                for i in range(3):
                    g[i] += kb * w * e[i]
                    for j in range(3):
                        H[i][j] += kb * e[i] * e[j]
        return W, g, H

    def norme(g):
        return max(abs(g[i]) / ech[i] for i in range(3))

    S = (1.0, L_REF, L_REF)
    if N < 0 and tiges:
        u = [N / (kb * len(tiges)), 0.0, 0.0]
    else:
        u = [N / (kc * A_tot) if (N > 0 and A_tot > 0) else 1e-3, 0.0, 0.0]
    W, g, H = etat(u)
    k = 0
    for k in range(1, iter_max + 1):
        if norme(g) < 1e-10:
            break
        K = [[H[i][j] / (S[i] * S[j]) for j in range(3)] for i in range(3)]
        t = 1e-9 * (K[0][0] + K[1][1] + K[2][2] + kb)                  # une direction sans raideur ne bloque pas le calcul
        for i in range(3):
            K[i][i] += t
        d = _resoudre3(K, [-g[i] / S[i] for i in range(3)])
        du = [d[i] / S[i] for i in range(3)]
        pente = sum(g[i] * du[i] for i in range(3))                    # < 0 : la direction descend
        pas = 1.0
        for _ in range(60):
            v = [u[i] + pas * du[i] for i in range(3)]
            W2, g2, H2 = etat(v)
            if W2 <= W + 1e-4 * pas * pente + 1e-12 * abs(W):
                break
            pas *= 0.5
        else:
            break
        u, W, g, H = v, W2, g2, H2
        if max(abs(u[i]) * S[i] for i in range(3)) > W_MAXI:
            break
    res["ok"] = norme(g) <= 1e-6
    a, bx, by = u
    F, Sx, Sy, polys = _pression(rects, a, bx, by)
    C = kc * F
    res.update(a=a, bx=bx, by=by, contact=polys, iter=k,
               A_c=sum(moments(p)[0] for p in polys), C=C,
               xC=(kc * Sx / C) if C > 1e-9 else 0.0, yC=(kc * Sy / C) if C > 1e-9 else 0.0,
               T=[max(0.0, -kb * (a + bx * x + by * y)) for (x, y) in tiges],
               pmax=max([kc * (a + bx * x + by * y) for p in polys for (x, y) in p] or [0.0]))
    return res


# ------------------------------------------------------------- plastique
def _bloc(rects, nx, ny, d, fjd):
    """Bloc à fjd sur la partie nx·x + ny·y ≥ d de l'aire efficace : (C, ∫σx, ∫σy)."""
    C = Sx = Sy = 0.0
    for (x0, y0, x1, y1) in rects:
        part = clip([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], nx, ny, d)
        if len(part) >= 3:
            A, sx, sy, *_ = moments(part)
            C += fjd * A
            Sx += fjd * sx
            Sy += fjd * sy
    return C, Sx, Sy


def point_frontiere(rects, tiges, FtRd, N, fjd, theta, iter_bis=48):
    """Pour une normale d'axe neutre ``theta`` (vers le côté comprimé) : la
    profondeur ``d`` qui équilibre N, puis (Mx, My) résistants. None si N ne
    peut pas être équilibré dans cette orientation. Un point déjà calculé est
    gardé : les directions lues et le domaine tracé parcourent les mêmes
    orientations (30/12/2026 ; 1 044 points demandés, 282 différents)."""
    p = _point(tuple(map(tuple, rects)), tuple(map(tuple, tiges)), tuple(FtRd), N, fjd, theta, iter_bis)
    return p and dict(p, T=list(p["T"]))


@lru_cache(maxsize=1024)
def _point(rects, tiges, FtRd, N, fjd, theta, iter_bis):
    """``point_frontiere``, sans la mémoire. N(d) ne découpe que les rectangles
    que l'axe neutre traverse : les autres sont entiers, ou absents."""
    nx, ny = math.cos(theta), math.sin(theta)
    coins = [((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for (x0, y0, x1, y1) in rects]
    vals = [[nx * x + ny * y for x, y in c] for c in coins]
    pieces = [(c, min(v), max(v), aire(c)) for c, v in zip(coins, vals)]
    axes = [nx * x + ny * y for (x, y) in tiges]
    vals = [v for vs in vals for v in vs] + axes
    lo, hi = min(vals) - 1.0, max(vals) + 1.0

    def Nres(d):
        """Le bloc comprimé, moins les tiges du côté tendu (nx·x + ny·y < d,
        strictement) à leur résistance — champ extrémal. Le saut de N(d) au
        passage d'une tige est exactement en d = projection de la tige ; la
        fraction de force qu'impose l'équilibre de N y est placée plus bas."""
        C = 0.0
        for c, bas, haut, entier in pieces:
            if bas - d >= 0:
                C += fjd * entier
            elif haut - d >= 0:
                C += fjd * aire(clip(c, nx, ny, d))
        return C - sum([F if d - e > 0.0 else 0.0 for F, e in zip(FtRd, axes)])

    if N > Nres(lo) + 1e-6 or N < Nres(hi) - 1e-6:
        return None
    for _ in range(iter_bis):
        mid = 0.5 * (lo + hi)
        if Nres(mid) > N:
            lo = mid
        else:
            hi = mid
    d = 0.5 * (lo + hi)
    C, Sx, Sy = _bloc(rects, nx, ny, d, fjd)
    # tiges franchement tendues, franchement comprimées, ou SUR l'axe neutre
    # (à 1e-6 mm près — la bissection converge à 1e-11) : l'équilibre de N
    # tombe alors dans le saut, et ces tiges portent la fraction qui manque
    T, axe = [], []
    for i, (x, y) in enumerate(tiges):
        e = d - (nx * x + ny * y)
        if e > 1e-6:
            T.append(FtRd[i])
        else:
            T.append(0.0)
            if e > -1e-6:
                axe.append(i)
    reste = C - sum(T) - N
    for i in axe:
        part = min(max(reste, 0.0), FtRd[i])
        T[i] = part
        reste -= part
    Mx = Sy - sum(t * y for (x, y), t in zip(tiges, T))
    My = Sx - sum(t * x for (x, y), t in zip(tiges, T))
    return dict(theta=theta, d=d, Mx=Mx, My=My, C=C, T=T)


def domaine(rects, tiges, FtRd, N, fjd, n_theta=180):
    """La frontière du domaine (Mx, My) résistant à N : liste de points."""
    pts = []
    for k in range(n_theta):
        p = point_frontiere(rects, tiges, FtRd, N, fjd, TWO_PI * k / n_theta)
        if p is not None:
            pts.append(p)
    return pts


def _intersection_rayon(pa, pb, phi):
    """Intersection du rayon de direction ``phi`` (depuis l'origine) avec la
    corde [pa, pb] de la frontière — la corde d'un domaine convexe est à
    l'intérieur du domaine : le point rendu est admissible."""
    ux, uy = math.cos(phi), math.sin(phi)
    ax, ay = pa["Mx"], pa["My"]
    dx, dy = pb["Mx"] - ax, pb["My"] - ay
    det = ux * (-dy) - uy * (-dx)
    if abs(det) < 1e-12:
        return pa
    r = (ax * (-dy) - ay * (-dx)) / det
    t = (ux * ay - uy * ax) / det
    t = min(1.0, max(0.0, t))
    p = dict(pa)
    p.update(Mx=ax + t * dx, My=ay + t * dy, theta=(pa["theta"], pb["theta"]), corde=t, r=r)
    return p


def capacite_direction(rects, tiges, FtRd, N, fjd, phi, n=180):
    """Le point de la frontière dans la direction ``phi`` du plan (Mx, My).

    La direction du moment tourne avec l'axe neutre, par arcs (bloc qui
    glisse) et par SAUTS (une tige change de côté : face droite du domaine).
    On encadre ``phi`` entre deux points échantillonnés, on resserre
    l'encadrement par bissection sur l'angle de l'axe neutre, puis on coupe
    le rayon par la corde restante — exacte sur une face, intérieure (donc
    sûre) sur un arc."""
    def pt(theta):
        return point_frontiere(rects, tiges, FtRd, N, fjd, theta % TWO_PI)

    def ecart(p):
        return (math.atan2(p["My"], p["Mx"]) - phi + math.pi) % TWO_PI - math.pi

    ech = []
    for k in range(n):
        p = pt(TWO_PI * k / n)
        if p is not None:
            ech.append((TWO_PI * k / n, p))
    if not ech:
        return None
    for i in range(len(ech)):
        (ta, pa), (tb, pb) = ech[i], ech[(i + 1) % len(ech)]
        ea, eb = ecart(pa), ecart(pb)
        if abs(ea) < 1e-12:
            return pa
        if ea * eb < 0 and abs(ea - eb) < math.pi:
            lo, hi = ta, (tb if tb > ta else tb + TWO_PI)
            plo, phi_ = pa, pb
            elo = ea
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                pm = pt(mid)
                if pm is None:
                    break
                em = ecart(pm)
                if abs(em) < 1e-12:
                    return pm
                if (em < 0) == (elo < 0):
                    lo, plo, elo = mid, pm, em
                else:
                    hi, phi_ = mid, pm
            return _intersection_rayon(plo, phi_, phi)
    return min(ech, key=lambda e: abs(ecart(e[1])))[1]


# --------------------------------------------------------------- niveau 1
def deux_cotes(proj, FtRd, F):
    """Toutes les tiges tirent, sans contact : la traction de chacune (N) quand la
    somme vaut ``F``, pour le plus grand moment — les plus opposées au côté
    comprimé d'abord, à leur résistance, le reste sur les suivantes. ``proj`` :
    la position de chaque tige vers le côté comprimé. None : elles ne suffisent
    pas."""
    T, reste = [0.0] * len(proj), F
    for i in sorted(range(len(proj)), key=lambda i: proj[i]):
        T[i] = min(reste, FtRd[i])
        reste -= T[i]
    return T if reste <= 1e-9 * F else None


def capacite_niveau1(sens, zC, FC_Rd, tiges, FtRd, N):
    """Capacité uniaxiale au modèle de la Table 6.7 (EN 1993-1-8 §6.2.8.3),
    généralisé à plusieurs rangées : résultante comprimée au centre de la
    bande comprimée (bras ``zC``, résistance ``FC_Rd``), tiges du côté opposé
    réparties linéairement depuis ce centre, la plus éloignée plafonnée à sa
    résistance ; si N > FC,Rd, les deux parois comprimées se partagent N ; si
    l'arrachement dépasse ce que retient le côté opposé, les tiges des deux
    côtés tirent (``deux_cotes`` : le cas du tableau que le modèle ignorait
    jusqu'au 24/12/2026, M_Rd = 0), sans dépasser le moment du bord de ce cas.
    ``sens`` = (nx, ny) du côté comprimé. Retourne ``(M_Rd, branche)`` en N·mm."""
    nx, ny = sens
    proj = [nx * x + ny * y for (x, y) in tiges]
    tendues = [i for i, p in enumerate(proj) if p < 0]
    if tendues:
        p_far = min(proj[i] for i in tendues)
        Tcap = [0.0] * len(tiges)
        for i in tendues:
            Tcap[i] = min(FtRd[i], FtRd[i] * (zC - proj[i]) / (zC - p_far)) if zC - p_far > 0 else FtRd[i]
    else:
        Tcap = [0.0] * len(tiges)
    S_T = sum(Tcap)
    M_T = sum(Tcap[i] * (-proj[i]) for i in range(len(tiges)))
    if N <= FC_Rd:
        lam_max = 1.0 if S_T <= 0 else min(1.0, (FC_Rd - N) / S_T)
        lam_min = 0.0 if N >= 0 else (float("inf") if S_T <= 0 else -N / S_T)
        if lam_min > lam_max + 1e-12:
            T = deux_cotes(proj, FtRd, -N)
            if T is None:
                return 0.0, "tiges insuffisantes pour le soulèvement"
            return max(0.0, min(M_T, -sum(t * p for t, p in zip(T, proj)))), DEUX_COTES
        lam = lam_max
        M = (N + lam * S_T) * zC + lam * M_T
        return M, ("tiges à leur résistance" if lam >= 1 - 1e-9 else "béton comprimé (une paroi)")
    if N <= 2 * FC_Rd:
        return (2 * FC_Rd - N) * zC, "béton comprimé (deux parois)"
    return 0.0, "compression supérieure à 2·FC,Rd"
