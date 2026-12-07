# -*- coding: utf-8 -*-
"""UN SECOND ORACLE, PAR BANDES VERTICALES, pour la relecture adverse de la section quelconque (refonte, partie 4/4) —
aucun import du moteur (rdm/), ni de l'oracle par tranches horizontales de la partie 3 (tests/oracle_section.py).

LA MATIÈRE EST DÉCRITE À LA MAIN, pas par le document v2 : des FEUILLES (régions primitives — boucles de segments et
d'arcs lues par PARITÉ, demi-plans) et une EXPRESSION booléenne sur leurs appartenances. Chaque cas de la relecture
écrit donc deux fois sa géométrie : le document pour le moteur, les feuilles pour l'oracle.

L'INTÉGRATION : la droite verticale y = x coupe chaque feuille en intervalles (traversées exactes des segments et des
cercles) ; l'expression combine les intervalles. Entre deux ÉVÉNEMENTS — abscisses des sommets, des points extrêmes et
du centre de chaque cercle, de TOUS les croisements deux à deux des supports (droites, cercles) et de leurs points de
plus courte distance (tangences) — l'ordre des traversées ne change pas : x ↦ (∫dz, ∫z dz, ∫z² dz) est analytique sur
la bande, au plus en racine carrée à ses bords (tangente verticale d'un cercle). Le changement x = a + (b − a)(1 − cos φ)/2
la rend analytique ; Gauss-Legendre en φ, 12 et 24 points comparés, la bande coupée en deux sinon.

LES FIBRES : max de u·(p − G) sur la matière = la géométrie tournée pour que u soit +z, puis le plus haut point : sur une
bande, le bord haut est un segment ou un arc, son maximum est à un événement ou au-dessus d'un centre de cercle ; il est
lu de part et d'autre à 10⁻¹² × la taille (coins) et à 10⁻⁶ × la taille (pointes de tangence, dont l'épaisseur est en ε²).

LES AXES PLASTIQUES : aire cumulée bande par bande, dichotomie dans la bande qui porte la moitié (l'axe vertical ;
l'horizontal par l'échange y ↔ z).
"""
import math

DEUX_PI = 2.0 * math.pi


# ================================================================================================ Gauss-Legendre
def _gauss(n):
    xs, ws = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        xs.append(x)
        ws.append(2.0 / ((1.0 - x * x) * dp * dp))
    return xs, ws


_GAUSS = {n: _gauss(n) for n in (12, 24)}


# ================================================================================================ courbes
class Segment:
    def __init__(self, p, q):
        self.p, self.q = (float(p[0]), float(p[1])), (float(q[0]), float(q[1]))

    def traverse(self, x):
        (y0, z0), (y1, z1) = self.p, self.q
        if (y0 < x < y1) or (y1 < x < y0):
            return [z0 + (x - y0) * (z1 - z0) / (y1 - y0)]
        return []

    def bouts(self):
        return [self.p, self.q]

    def support(self):
        return ("droite", self.p, (self.q[0] - self.p[0], self.q[1] - self.p[1]))


class Arc:
    """Arc de centre c, rayon R, de l'angle t0 sur un balayage signé dt (|dt| ≥ 2π : le cercle entier) ; a, b : ses
    bouts imposés (les sommets qu'il partage avec ses voisins)."""

    def __init__(self, c, R, t0=0.0, dt=DEUX_PI, a=None, b=None):
        self.c, self.R, self.t0, self.dt = (float(c[0]), float(c[1])), float(R), float(t0), float(dt)
        self._a, self._b = a, b
        self._m = None

    def point(self, t):
        return (self.c[0] + self.R * math.cos(t), self.c[1] + self.R * math.sin(t))

    def bouts(self):
        if abs(self.dt) >= DEUX_PI:
            return []
        return [self._a if self._a is not None else self.point(self.t0),
                self._b if self._b is not None else self.point(self.t0 + self.dt)]

    def _morceaux(self):
        """Les morceaux MONOTONES en x (coupés aux angles multiples de π) : (x_bas, x_haut, signe de z − cz) ; les
        bouts gardent les abscisses de ``bouts`` — la règle stricte des traversées est celle des segments voisins."""
        if self._m is not None:
            return self._m
        cx, R = self.c[0], self.R
        if abs(self.dt) >= DEUX_PI:
            self._m = [(cx - R, cx + R, 1.0), (cx - R, cx + R, -1.0)]
            return self._m
        ta, tb = (self.t0, self.t0 + self.dt) if self.dt > 0 else (self.t0 + self.dt, self.t0)
        pa, pb = self.bouts() if self.dt > 0 else self.bouts()[::-1]
        coupes, k = [], math.floor(ta / math.pi) + 1
        while k * math.pi < tb:
            coupes.append(k * math.pi)
            k += 1
        angles = [ta] + coupes + [tb]
        xs = [pa[0]] + [cx + R * (1.0 if round(t / math.pi) % 2 == 0 else -1.0) for t in coupes] + [pb[0]]
        self._m = [(min(xs[i], xs[i + 1]), max(xs[i], xs[i + 1]), 1.0 if math.sin(0.5 * (angles[i] + angles[i + 1])) > 0 else -1.0)
                   for i in range(len(angles) - 1)]
        return self._m

    def traverse(self, x):
        out = []
        for lo, hi, sg in self._morceaux():
            if lo < x < hi:
                u = x - self.c[0]
                out.append(self.c[1] + sg * math.sqrt(max((self.R - u) * (self.R + u), 0.0)))
        return out

    def support(self):
        return ("cercle", self.c, self.R)


# ================================================================================================ feuilles
class Boucles:
    """Une région lue par PARITÉ sur toutes ses courbes (boucles simples, disjointes ou emboîtées)."""

    def __init__(self, courbes):
        self.courbes = list(courbes)

    def intervalles(self, x):
        zs = sorted(z for c in self.courbes for z in c.traverse(x))
        if len(zs) % 2:
            raise ValueError(f"parité impaire en x = {x!r}")
        return [(zs[k], zs[k + 1]) for k in range(0, len(zs), 2)]


class DemiPlan:
    """{p : n·p > d}."""

    def __init__(self, n, d):
        self.n, self.d = (float(n[0]), float(n[1])), float(d)
        self.courbes = []

    def intervalles(self, x):
        ny, nz = self.n
        if nz == 0.0:
            return [(-math.inf, math.inf)] if ny * x > self.d else []
        z0 = (self.d - ny * x) / nz
        return [(z0, math.inf)] if nz > 0 else [(-math.inf, z0)]


def demi_plan_garde(point, angle_deg, cote):
    """Le demi-plan GARDÉ : à gauche (« gauche ») ou à droite (« droite ») de la droite (point, direction angle)."""
    a = math.radians(angle_deg)
    d = (math.cos(a), math.sin(a))
    n = (-d[1], d[0]) if cote == "gauche" else (d[1], -d[0])
    return DemiPlan(n, n[0] * point[0] + n[1] * point[1])


def rectangle(cy, cz, b, h, rot_deg=0.0):
    a = math.radians(rot_deg)
    c, s = math.cos(a), math.sin(a)
    pts = [(cy + c * y - s * z, cz + s * y + c * z) for y, z in ((-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2))]
    return Boucles([Segment(pts[k], pts[(k + 1) % 4]) for k in range(4)])


def disque(c, R):
    return Boucles([Arc(c, R)])


def anneau(c, R, r):
    return Boucles([Arc(c, R), Arc(c, r)])


def secteur(c, ri, re, t0, t1):
    """Le secteur de couronne ri ≤ ρ ≤ re, t0 ≤ t ≤ t1 (radians, t1 > t0) ; ri = 0 : secteur de disque."""
    pe0, pe1 = (c[0] + re * math.cos(t0), c[1] + re * math.sin(t0)), (c[0] + re * math.cos(t1), c[1] + re * math.sin(t1))
    if ri > 0:
        pi0, pi1 = (c[0] + ri * math.cos(t0), c[1] + ri * math.sin(t0)), (c[0] + ri * math.cos(t1), c[1] + ri * math.sin(t1))
        return Boucles([Arc(c, re, t0, t1 - t0, pe0, pe1), Segment(pe1, pi1), Arc(c, ri, t0, t1 - t0, pi0, pi1), Segment(pi0, pe0)])
    return Boucles([Arc(c, re, t0, t1 - t0, pe0, pe1), Segment(pe1, c), Segment(c, pe0)])


def contour_bulges(sommets, bulges):
    """Une boucle de sommets et de « bulges » (tan(θ/4), θ l'angle au centre signé) — formules refaites ici : rayon
    corde/(2|sin(θ/2)|), centre sur la médiatrice à (corde/2)/tan(θ/2) à GAUCHE de la corde."""
    cs, n = [], len(sommets)
    for i in range(n):
        p, q = sommets[i], sommets[(i + 1) % n]
        b = bulges[i] if i < len(bulges) else 0.0
        if b == 0.0:
            cs.append(Segment(p, q))
            continue
        theta = 4.0 * math.atan(b)
        corde = math.hypot(q[0] - p[0], q[1] - p[1])
        R = corde / (2.0 * abs(math.sin(theta / 2.0)))
        t = ((q[0] - p[0]) / corde, (q[1] - p[1]) / corde)
        h = (corde / 2.0) / math.tan(theta / 2.0)
        c = ((p[0] + q[0]) / 2 - h * t[1], (p[1] + q[1]) / 2 + h * t[0])
        cs.append(Arc(c, R, math.atan2(p[1] - c[1], p[0] - c[0]), theta, (float(p[0]), float(p[1])), (float(q[0]), float(q[1]))))
    return Boucles(cs)


def transformer(feuilles, f, rot=None, echange=False):
    """Les feuilles transformées par f (point → point) : une rotation d'angle ``rot`` (radians) suivie d'une
    translation, ou l'échange y ↔ z (``echange``)."""
    out = []
    for fe in feuilles:
        if isinstance(fe, DemiPlan):
            n = fe.n
            if echange:
                out.append(DemiPlan((n[1], n[0]), fe.d))
                continue
            c, s = math.cos(rot), math.sin(rot)
            n2 = (c * n[0] - s * n[1], s * n[0] + c * n[1])
            q = f((fe.d * n[0] / (n[0] ** 2 + n[1] ** 2), fe.d * n[1] / (n[0] ** 2 + n[1] ** 2)))
            out.append(DemiPlan(n2, n2[0] * q[0] + n2[1] * q[1]))
            continue
        cs = []
        for c in fe.courbes:
            if isinstance(c, Segment):
                cs.append(Segment(f(c.p), f(c.q)))
                continue
            bt = c.bouts()
            a2, b2 = (f(bt[0]), f(bt[1])) if bt else (None, None)
            if echange:
                cs.append(Arc(f(c.c), c.R, math.pi / 2 - c.t0, -c.dt, a2, b2))
            else:
                cs.append(Arc(f(c.c), c.R, c.t0 + rot, c.dt, a2, b2))
        out.append(Boucles(cs))
    return out


# ================================================================================================ la combinaison
def combiner(listes, expr):
    """Les intervalles où l'expression est vraie, à partir des intervalles de chaque feuille sur la droite."""
    bornes = sorted({v for L in listes for iv in L for v in iv if math.isfinite(v)})
    out = []
    for a, b in zip(bornes, bornes[1:]):
        if not b > a:
            continue
        m = 0.5 * (a + b)
        if expr([any(lo < m < hi for lo, hi in L) for L in listes]):
            if out and out[-1][1] == a:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
    return out


def _communs(s1, s2):
    """Les points communs de deux supports (droite (point, direction) ou cercle (centre, rayon)) et leurs points de
    plus courte distance (une tangence calculée à l'arrondi près n'a pas de point commun)."""
    if s1[0] == "cercle" and s2[0] == "droite":
        s1, s2 = s2, s1
    out = []
    if s1[0] == "droite" and s2[0] == "droite":
        (p, d), (q, e) = s1[1:], s2[1:]
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) > 1e-300:
            t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
            out.append((p[0] + t * d[0], p[1] + t * d[1]))
        return out
    if s1[0] == "droite":
        (p, d), (c, R) = s1[1:], s2[1:]
        n2 = d[0] ** 2 + d[1] ** 2
        t = ((c[0] - p[0]) * d[0] + (c[1] - p[1]) * d[1]) / n2
        f = (p[0] + t * d[0], p[1] + t * d[1])
        out.append(f)
        h2 = R * R - ((f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2)
        if h2 > 0:
            k = math.sqrt(h2 / n2)
            out += [(f[0] + k * d[0], f[1] + k * d[1]), (f[0] - k * d[0], f[1] - k * d[1])]
        return out
    (c, R), (e, r) = s1[1:], s2[1:]
    dd = math.hypot(e[0] - c[0], e[1] - c[1])
    if dd == 0.0:
        return out
    u = ((e[0] - c[0]) / dd, (e[1] - c[1]) / dd)
    out += [(c[0] + R * u[0], c[1] + R * u[1]), (c[0] - R * u[0], c[1] - R * u[1]), (e[0] + r * u[0], e[1] + r * u[1]), (e[0] - r * u[0], e[1] - r * u[1])]
    a = (R * R - r * r + dd * dd) / (2 * dd)
    h2 = R * R - a * a
    if h2 > 0:
        h = math.sqrt(h2)
        m = (c[0] + a * u[0], c[1] + a * u[1])
        out += [(m[0] - h * u[1], m[1] + h * u[0]), (m[0] + h * u[1], m[1] - h * u[0])]
    return out


# ================================================================================================ la matière
class Matiere:
    def __init__(self, feuilles, expr):
        self.feuilles, self.expr = list(feuilles), expr
        courbes = [c for f in self.feuilles for c in f.courbes]
        pts = [p for c in courbes for p in c.bouts()]
        coins = pts + [(c.c[0] + sy * c.R, c.c[1] + sz * c.R) for c in courbes if isinstance(c, Arc) for sy in (-1, 1) for sz in (-1, 1)]
        self.boite = (min(p[0] for p in coins), max(p[0] for p in coins), min(p[1] for p in coins), max(p[1] for p in coins))
        self.taille = max(self.boite[1] - self.boite[0], self.boite[3] - self.boite[2])
        sup = [c.support() for c in courbes]
        for f in self.feuilles:
            if isinstance(f, DemiPlan):
                n2 = f.n[0] ** 2 + f.n[1] ** 2
                sup.append(("droite", (f.d * f.n[0] / n2, f.d * f.n[1] / n2), (-f.n[1], f.n[0])))
        ev = {p[0] for p in pts}
        for c in courbes:
            if isinstance(c, Arc):
                ev.update((c.c[0] - c.R, c.c[0] + c.R, c.c[0]))
        for f in self.feuilles:
            if isinstance(f, DemiPlan) and f.n[1] == 0.0:
                ev.add(f.d / f.n[0])
        for i in range(len(sup)):
            for j in range(i + 1, len(sup)):
                if sup[i] != sup[j]:
                    ev.update(p[0] for p in _communs(sup[i], sup[j]) if math.isfinite(p[0]))
        lo, hi = self.boite[0] - 1e-9 * self.taille, self.boite[1] + 1e-9 * self.taille
        self.evenements = sorted(x for x in ev if lo <= x <= hi)
        self.centres = [c.c[0] for c in courbes if isinstance(c, Arc)]

    def intervalles(self, x):
        try:
            return combiner([f.intervalles(x) for f in self.feuilles], self.expr)
        except ValueError:
            # x tombé EXACTEMENT sur l'abscisse d'un sommet (bande de largeur nulle à l'arrondi près) : un pas de côté
            for d in (1e-13, -1e-13, 1e-11, -1e-11):
                try:
                    return combiner([f.intervalles(x + d * self.taille) for f in self.feuilles], self.expr)
                except ValueError:
                    continue
            raise

    # ---------------------------------------------------------------------------------------------- intégrales
    def _bande(self, a, b, o, n):
        xs, ws = _GAUSS[n]
        tot = [0.0] * 6
        for xi, wi in zip(xs, ws):
            phi = 0.5 * math.pi * (xi + 1.0)
            x = a + (b - a) * (1.0 - math.cos(phi)) / 2.0
            w = wi * 0.25 * math.pi * (b - a) * math.sin(phi)
            y = x - o[0]
            L = M = N = 0.0
            for z0, z1 in self.intervalles(x):
                z0, z1 = z0 - o[1], z1 - o[1]
                L += z1 - z0
                M += (z1 * z1 - z0 * z0) / 2.0
                N += (z1 ** 3 - z0 ** 3) / 3.0
            for k, v in enumerate((L, y * L, M, y * y * L, N, y * M)):
                tot[k] += w * v
        return tot

    def _bande_adaptee(self, a, b, o, prof=0):
        t1, t2 = self._bande(a, b, o, 12), self._bande(a, b, o, 24)
        e = (b - a) * self.taille
        if ((abs(t1[0] - t2[0]) <= 1e-14 * e and abs(t1[4] - t2[4]) <= 1e-14 * e * self.taille ** 2)
                or prof > 30 or b - a < 1e-12 * self.taille):
            return t2
        m = 0.5 * (a + b)
        return [u + v for u, v in zip(self._bande_adaptee(a, m, o, prof + 1), self._bande_adaptee(m, b, o, prof + 1))]

    def integrales(self, o=None):
        """(A, ∫(y − oy), ∫(z − oz), ∫(y − oy)², ∫(z − oz)², ∫(y − oy)(z − oz)), et l'origine o."""
        if o is None:
            o = (0.5 * (self.boite[0] + self.boite[1]), 0.5 * (self.boite[2] + self.boite[3]))
        tot, self.par_bande = [0.0] * 6, []
        for a, b in zip(self.evenements, self.evenements[1:]):
            if b - a <= 1e-14 * self.taille:
                continue
            t = self._bande_adaptee(a, b, o)
            self.par_bande.append((a, b, t[0], t[1] + o[0] * t[0]))
            tot = [u + v for u, v in zip(tot, t)]
        return tot, o

    def caracteristiques(self):
        (A, Qy, Qz, _, _, _), o = self.integrales()
        G = (o[0] + Qy / A, o[1] + Qz / A)
        (_, _, _, Jyy, Jzz, Jyz), _ = self.integrales(G)
        R = math.hypot((Jzz - Jyy) / 2.0, Jyz)
        return {"A": A, "yG": G[0], "zG": G[1], "Iy": Jzz, "Iz": Jyy, "Iyz": Jyz, "I1": (Jzz + Jyy) / 2.0 + R,
                "I2": (Jzz + Jyy) / 2.0 - R, "Ip": Jzz + Jyy}

    # ---------------------------------------------------------------------------------------------- plastique
    def _a_gauche(self, c, o):
        """Aire et ∫ y dA à GAUCHE de la droite y = c."""
        A = Q = 0.0
        for a, b, Ab, Qb in self.par_bande:
            if b <= c:
                A, Q = A + Ab, Q + Qb
            elif a < c and c - a > 1e-14 * self.taille:
                t = self._bande_adaptee(a, c, o)
                A, Q = A + t[0], Q + t[1] + o[0] * t[0]
        return A, Q

    def plastique_vertical(self):
        """(W_pl autour de l'axe vertical d'égales aires, abscisse de cet axe)."""
        (A, Qy, _, _, _, _), o = self.integrales()
        lo, hi = self.boite[0], self.boite[1]
        for _ in range(80):
            m = 0.5 * (lo + hi)
            if not lo < m < hi:
                break
            if self._a_gauche(m, o)[0] < A / 2:
                lo = m
            else:
                hi = m
        c = 0.5 * (lo + hi)
        Ag, Qg = self._a_gauche(c, o)
        return (c * Ag - Qg) + (Qy + o[0] * A - Qg - c * (A - Ag)), c


# ================================================================================================ fibres et résultat
def haut(m):
    """La cote la plus haute de la matière (et le point) : lue de part et d'autre des événements et des centres."""
    best, arg = -math.inf, None
    for x in set(m.evenements) | set(m.centres):
        for d in (1e-12, -1e-12, 1e-6, -1e-6):
            iv = m.intervalles(x + d * m.taille)
            if iv and iv[-1][1] > best:
                best, arg = iv[-1][1], (x, iv[-1][1])
    return best, arg


def fibre(m, u, G):
    """v = max u·(p − G) sur la matière (u unitaire) : la géométrie tournée pour que u soit +z."""
    phi = math.pi / 2 - math.atan2(u[1], u[0])
    c, s = math.cos(phi), math.sin(phi)

    def f(p):
        return (c * p[0] - s * p[1], s * p[0] + c * p[1])
    h, _ = haut(Matiere(transformer(m.feuilles, f, rot=phi), m.expr))
    return h - f(G)[1]


def tout(m, plastique=True):
    """A, G, Iy, Iz, Iyz, I1, I2, Ip, les quatre fibres (v) et, si demandé, Wpl,y, z_pl, Wpl,z, y_pl."""
    r = m.caracteristiques()
    G = (r["yG"], r["zG"])
    r["v"] = {k: fibre(m, u, G) for k, u in (("haut", (0.0, 1.0)), ("bas", (0.0, -1.0)), ("droite", (1.0, 0.0)), ("gauche", (-1.0, 0.0)))}
    if plastique:
        r["Wpl_z"], r["y_pl"] = m.plastique_vertical()
        r["Wpl_y"], r["z_pl"] = Matiere(transformer(m.feuilles, lambda p: (p[1], p[0]), echange=True), m.expr).plastique_vertical()
    return r
