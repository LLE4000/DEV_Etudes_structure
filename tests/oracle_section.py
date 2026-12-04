# -*- coding: utf-8 -*-
"""ORACLE INDÉPENDANT de la section quelconque : la matière d'un document v2 intégrée PAR TRANCHES horizontales exactes.

Aucun import du moteur (rdm/) : les formes, les placements, les répétitions, les cibles et la règle de la matière sont
RÉÉCRITS ici depuis le contrat du document (chantier « sections_moteur », § Le document), et le calcul suit un autre
chemin que le moteur (qui assemble une frontière exacte et l'intègre par Green).

LA MÉTHODE
- Chaque objet (chaque copie d'une répétition) devient une RÉGION : des arêtes (segments, arcs de cercle) dont
  l'intérieur se lit par PARITÉ le long d'une droite horizontale, ou un demi-plan (coupe).
- Sur la droite z = c, les traversées de chaque région se calculent EXACTEMENT (droite × segment, droite × cercle). Entre
  deux traversées consécutives, le milieu dit l'appartenance à chaque région, et la RÈGLE DU DOCUMENT dit s'il y a
  matière : chaque pièce moins les outils venus après elle qui la visent, puis la réunion des pièces. D'où la tranche :
  des intervalles [y0, y1] et leurs intégrales Σ(y1 − y0), Σ(y1² − y0²)/2, Σ(y1³ − y0³)/3.
- Entre deux ÉVÉNEMENTS (cotes des sommets, des points hauts et bas des cercles, des intersections de toutes les arêtes
  deux à deux, tangences comprises), la structure de la tranche ne change pas : l'intégrale en z se fait par
  Gauss-Legendre après le changement de variable z = a + (b − a)·(1 − cos θ)/2, qui rend analytiques les racines des
  cercles aux bornes — d'où une précision voisine de celle des doubles (vérifiée contre les formes fermées par
  tests/test_rdm_section_recette.py).
- Fibres extrêmes : l'événement le plus haut sous lequel une tranche porte de la matière ; les autres directions par
  rotation de toute la géométrie (droite : +90° ; axes principaux : −α).
- Modules plastiques : l'aire et le moment au-dessus d'une droite (mêmes quadratures, l'intervalle coupé recalculé) et
  dichotomie sur l'axe d'égales aires.

Unités : mm, mm², mm⁴, mm³ (comme le document). Bibliothèque standard seule.
"""
import bisect
import math

DEUX_PI = 2.0 * math.pi
N_NOEUDS = 17          # nœuds de Gauss-Legendre par intervalle entre deux événements (impair : le milieu en est un)
TRANCHE_FINE = 1e-9    # un intervalle de matière plus étroit que TRANCHE_FINE × taille est un artefact d'arrondi (deux
                       # bords confondus calculés par deux chemins) : il ne fait pas une fibre
EVENEMENTS_CONFONDUS = 1e-12   # deux événements plus proches que ce facteur × taille n'en font qu'un

# cotes recopiées du catalogue (acier/donnees/profiles.json ; le test vérifie la copie) : I (h, b, tw, tf, r), O (d, t)
PROFILS = {"HEA 200": ("I", 190.0, 200.0, 6.5, 10.0, 18.0),
           "IPE 300": ("I", 300.0, 150.0, 7.1, 10.7, 15.0),
           "HEB 300": ("I", 300.0, 300.0, 11.0, 19.0, 27.0),
           "CHS 508x10": ("O", 508.0, 10.0)}


class FormeImpossible(ValueError):
    """Une forme que le contrat déclare impossible (épaisseur, largeur d'entaille…)."""


# ================================================================================================ quadrature
def _gauss_legendre(n):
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


def _noeuds(n):
    """(u_i, v_i) : ∫_a^b f(z) dz ≈ (b − a)·Σ v_i·f(a + (b − a)·u_i), avec z = a + (b − a)(1 − cos θ)/2."""
    xs, ws = _gauss_legendre(n)
    out = []
    for x, w in zip(xs, ws):
        t = math.pi * (x + 1.0) / 2.0
        out.append(((1.0 - math.cos(t)) / 2.0, w * (math.pi / 2.0) * math.sin(t) / 2.0))
    return sorted(out)


NOEUDS = _noeuds(N_NOEUDS)


# ================================================================================================ repères
class Repere:
    """x ↦ T + M·x, M orthogonale (une rotation, précédée ou non du miroir y → −y)."""
    __slots__ = ("m", "t")

    def __init__(self, m=(1.0, 0.0, 0.0, 1.0), t=(0.0, 0.0)):
        self.m, self.t = tuple(m), (float(t[0]), float(t[1]))

    @staticmethod
    def objet(pos, rot_deg, miroir):
        """Le placement du contrat : miroir (y → −y local), rotation (degrés, trigonométrique), translation."""
        c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
        return Repere((-c, -s, -s, c) if miroir else (c, -s, s, c), pos)

    @staticmethod
    def rotation(phi, centre=(0.0, 0.0)):
        c, s = math.cos(phi), math.sin(phi)
        return Repere((c, -s, s, c), (centre[0] - (c * centre[0] - s * centre[1]), centre[1] - (s * centre[0] + c * centre[1])))

    @staticmethod
    def symetrie(point, angle):
        """La symétrie d'axe : la droite par ``point`` de direction ``angle`` (radians)."""
        c, s = math.cos(2.0 * angle), math.sin(2.0 * angle)
        m = (c, s, s, -c)
        return Repere(m, (point[0] - (c * point[0] + s * point[1]), point[1] - (s * point[0] - c * point[1])))

    def vecteur(self, v):
        a, b, c, d = self.m
        return (a * v[0] + b * v[1], c * v[0] + d * v[1])

    def point(self, p):
        x = self.vecteur(p)
        return (self.t[0] + x[0], self.t[1] + x[1])

    def apres(self, premier):
        """self ∘ premier."""
        a, b, c, d = self.m
        e, f, g, h = premier.m
        return Repere((a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h), self.point(premier.t))

    def det(self):
        a, b, c, d = self.m
        return a * d - b * c


def placer(arete, rep):
    """Une arête (« s », y0, z0, y1, z1) ou (« a », cy, cz, r, t0, dt) dans un repère."""
    if arete[0] == "s":
        p, q = rep.point(arete[1:3]), rep.point(arete[3:5])
        return ("s", p[0], p[1], q[0], q[1])
    _, cy, cz, r, t0, dt = arete
    c = rep.point((cy, cz))
    d = rep.vecteur((math.cos(t0), math.sin(t0)))
    return ("a", c[0], c[1], r, math.atan2(d[1], d[0]), dt * rep.det())


# ================================================================================================ formes locales
def _segment(p, q):
    return ("s", p[0], p[1], q[0], q[1])


def _cercle(r, c=(0.0, 0.0)):
    return ("a", c[0], c[1], r, 0.0, DEUX_PI)


def _rectangle(b, h):
    p = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]
    return [_segment(p[k], p[(k + 1) % 4]) for k in range(4)]


def _rectangle_arrondi(b, h, rc):
    if rc <= 0.0:
        return _rectangle(b, h)
    y, z = b / 2, h / 2
    out = []
    coins = (((y - rc, -z + rc), -math.pi / 2), ((y - rc, z - rc), 0.0), ((-y + rc, z - rc), math.pi / 2), ((-y + rc, -z + rc), math.pi))
    for k, (c, t0) in enumerate(coins):
        out.append(("a", c[0], c[1], rc, t0, math.pi / 2))
        c2, t2 = coins[(k + 1) % 4]
        p = (c[0] + rc * math.cos(t0 + math.pi / 2), c[1] + rc * math.sin(t0 + math.pi / 2))
        q = (c2[0] + rc * math.cos(t2), c2[1] + rc * math.sin(t2))
        if math.hypot(q[0] - p[0], q[1] - p[1]) > 0.0:
            out.append(_segment(p, q))
    return out


def _secteur(c, ri, re, milieu, ouverture):
    if ouverture >= DEUX_PI:
        return [_cercle(re, c)] + ([_cercle(ri, c)] if ri > 0.0 else [])
    t0 = milieu - ouverture / 2.0
    ext = ("a", c[0], c[1], re, t0, ouverture)
    pa = (c[0] + re * math.cos(t0), c[1] + re * math.sin(t0))
    pb = (c[0] + re * math.cos(t0 + ouverture), c[1] + re * math.sin(t0 + ouverture))
    if ri > 0.0:
        qa = (c[0] + ri * math.cos(t0), c[1] + ri * math.sin(t0))
        qb = (c[0] + ri * math.cos(t0 + ouverture), c[1] + ri * math.sin(t0 + ouverture))
        return [ext, _segment(pb, qb), ("a", c[0], c[1], ri, t0 + ouverture, -ouverture), _segment(qa, pa)]
    return [ext, _segment(pb, c), _segment(c, pa)]


def _profil_i(h, b, tw, tf, r):
    """Un I à congés (quarts de cercle exacts), centré."""
    zi = h / 2 - tf
    a = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -zi), (tw / 2 + r, -zi)]
    out = [_segment(a[0], a[1]), _segment(a[1], a[2]), _segment(a[2], a[3])]
    out.append(("a", tw / 2 + r, -zi + r, r, -math.pi / 2, -math.pi / 2))
    out.append(_segment((tw / 2, -zi + r), (tw / 2, zi - r)))
    out.append(("a", tw / 2 + r, zi - r, r, math.pi, -math.pi / 2))
    out += [_segment((tw / 2 + r, zi), (b / 2, zi)), _segment((b / 2, zi), (b / 2, h / 2)), _segment((b / 2, h / 2), (-b / 2, h / 2)),
            _segment((-b / 2, h / 2), (-b / 2, zi)), _segment((-b / 2, zi), (-tw / 2 - r, zi))]
    out.append(("a", -tw / 2 - r, zi - r, r, math.pi / 2, -math.pi / 2))
    out.append(_segment((-tw / 2, zi - r), (-tw / 2, -zi + r)))
    out.append(("a", -tw / 2 - r, -zi + r, r, 0.0, -math.pi / 2))
    out += [_segment((-tw / 2 - r, -zi), (-b / 2, -zi)), _segment((-b / 2, -zi), (-b / 2, -h / 2))]
    return out


def arc_bulge(p, q, bulge):
    """L'arête de p à q de « bulge » tan(θ/4) (θ signé, positif : sens trigonométrique), à la manière d'un polyligne DXF."""
    if bulge == 0.0:
        return _segment(p, q)
    theta = 4.0 * math.atan(bulge)
    dy, dz = q[0] - p[0], q[1] - p[1]
    corde = math.hypot(dy, dz)
    r = corde / (2.0 * abs(math.sin(theta / 2.0)))
    h = (corde / 2.0) / math.tan(theta / 2.0)                # décalage signé du centre, vers la GAUCHE de p → q
    c = ((p[0] + q[0]) / 2.0 - h * dz / corde, (p[1] + q[1]) / 2.0 + h * dy / corde)
    return ("a", c[0], c[1], r, math.atan2(p[1] - c[1], p[0] - c[0]), theta)


def _hote(forme_hote):
    """(R, r) du tube hôte d'une entaille."""
    if forme_hote.get("type") == "tube":
        d, t = float(forme_hote["d"]), float(forme_hote["t"])
    elif forme_hote.get("type") == "profil" and PROFILS.get(forme_hote.get("nom"), ("",))[0] == "O":
        _, d, t = PROFILS[forme_hote["nom"]]
    else:
        raise FormeImpossible("hôte non tubulaire")
    if not 0.0 < t < d / 2.0:
        raise FormeImpossible("tube hôte impossible")
    return d / 2.0, d / 2.0 - t


def _entaille(f, R, r):
    a = math.radians(float(f.get("angle", 90.0)))
    largeur = float(f["largeur"])
    mesure, rayon, flancs = f.get("mesure", "arc"), f.get("rayon", "ext"), f.get("flancs", "radiaux")
    rho = {"ext": R, "moy": (R + r) / 2.0, "int": r}[rayon] if isinstance(rayon, str) else float(rayon)
    if flancs == "radiaux":
        if mesure == "arc":
            theta = largeur / rho
        else:
            if largeur >= 2.0 * rho:
                raise FormeImpossible("corde plus longue que le diamètre")
            theta = 2.0 * math.asin(largeur / (2.0 * rho))
        if theta >= DEUX_PI:
            raise FormeImpossible("entaille plus large que le tube")
        return _secteur((0.0, 0.0), r, R, a, theta)
    if mesure == "arc" and largeur / (2.0 * rho) > math.pi / 2.0:
        raise FormeImpossible("un arc plus long que le demi-cercle ne cote pas une fente")
    w = largeur if mesure == "corde" else 2.0 * rho * math.sin(largeur / (2.0 * rho))
    if w >= 2.0 * r:
        raise FormeImpossible("fente plus large que le diamètre intérieur")
    xi, xo = math.sqrt(r * r - w * w / 4.0), math.sqrt(R * R - w * w / 4.0)
    ao, ai = math.asin(w / (2.0 * R)), math.asin(w / (2.0 * r))
    loc = [_segment((xi, -w / 2), (xo, -w / 2)), ("a", 0.0, 0.0, R, -ao, 2.0 * ao), _segment((xo, w / 2), (xi, w / 2)),
           ("a", 0.0, 0.0, r, ai, -2.0 * ai)]
    rot = Repere.rotation(a)
    return [placer(e, rot) for e in loc]


def forme_locale(forme):
    """Les arêtes locales d'une forme (parité : un tube est ses deux cercles), ou ("demi", point, normale) d'une coupe :
    la partie ENLEVÉE est {p : normale·(p − point) > 0}."""
    t = forme.get("type")
    if t in ("plat", "rect"):
        return _rectangle(float(forme["b"]), float(forme["h"]))
    if t == "rond":
        return [_cercle(float(forme["d"]) / 2.0)]
    if t == "tube":
        d, e = float(forme["d"]), float(forme["t"])
        if not 0.0 < e < d / 2.0:
            raise FormeImpossible("épaisseur impossible")
        return [_cercle(d / 2.0), _cercle(d / 2.0 - e)]
    if t == "tube_rect":
        b, h, e = float(forme["b"]), float(forme["h"]), float(forme["t"])
        re = float(forme.get("r_ext", 0.0))
        ri = float(forme.get("r_int", max(re - e, 0.0)))
        return _rectangle_arrondi(b, h, re) + _rectangle_arrondi(b - 2 * e, h - 2 * e, ri)
    if t == "secteur":
        c = forme.get("centre", (0.0, 0.0))
        return _secteur((float(c[0]), float(c[1])), float(forme.get("r_int", 0.0)), float(forme["r_ext"]),
                        math.radians(float(forme.get("angle", 90.0))), math.radians(min(float(forme["ouverture"]), 360.0)))
    if t == "contour":
        s = [(float(p[0]), float(p[1])) for p in forme["sommets"]]
        bs = [float(x) for x in (forme.get("bulges") or [])] + [0.0] * len(s)
        return [arc_bulge(s[i], s[(i + 1) % len(s)], bs[i]) for i in range(len(s)) if s[i] != s[(i + 1) % len(s)]]
    if t == "profil":
        p = PROFILS[forme["nom"]]
        if p[0] == "I":
            return _profil_i(*p[1:])
        return [_cercle(p[1] / 2.0), _cercle(p[1] / 2.0 - p[2])]
    if t == "demi_plan":
        q = forme.get("point", (0.0, 0.0))
        a = math.radians(float(forme.get("angle", 0.0)))
        d = (math.cos(a), math.sin(a))
        n = (-d[1], d[0]) if forme.get("enleve", "gauche") == "gauche" else (d[1], -d[0])
        return ("demi", (float(q[0]), float(q[1])), n)
    raise FormeImpossible(f"forme inconnue : {t!r}")


# ================================================================================================ le document
def _mouvements(rep):
    if not rep:
        return [Repere()]
    if rep["type"] == "polaire":
        c = rep.get("centre", (0.0, 0.0))
        return [Repere.rotation(math.radians(k * float(rep["pas"])), (float(c[0]), float(c[1]))) for k in range(int(rep["n"]))]
    if rep["type"] == "lineaire":
        dy, dz = float(rep["pas"][0]), float(rep["pas"][1])
        return [Repere((1.0, 0.0, 0.0, 1.0), (k * dy, k * dz)) for k in range(int(rep["n"]))]
    axe = rep.get("axe") or {}
    p = axe.get("point", (0.0, 0.0))
    return [Repere(), Repere.symetrie((float(p[0]), float(p[1])), math.radians(float(axe.get("angle", 0.0))))]


class Region:
    """Une région placée : des arêtes (intérieur par parité) ou un demi-plan."""
    __slots__ = ("aretes", "demi", "objet", "copie", "rang", "role")

    def __init__(self, aretes=None, demi=None, **k):
        self.aretes, self.demi = aretes or [], demi
        for c, v in k.items():
            setattr(self, c, v)


def regions(document):
    """Les régions du document (une par instance, dans l'ordre de l'historique) et la règle de la matière :
    [(région d'une pièce, [régions des outils venus après elle qui la visent])]."""
    objets = list(document.get("objets") or [])
    par_id = {o["id"]: o for o in objets}
    regs = []
    for rang, o in enumerate(objets):
        forme = o["forme"]
        base = Repere()
        if forme.get("type") == "entaille":
            hote = par_id[forme["hote"]]
            base = Repere.objet(hote.get("pos", (0.0, 0.0)), float(hote.get("rot", 0.0)), bool(hote.get("miroir", False)))
            R, r = _hote(hote["forme"])
            loc = _entaille(forme, R, r)
        else:
            loc = forme_locale(forme)
        propre = Repere.objet(o.get("pos", (0.0, 0.0)), float(o.get("rot", 0.0)), bool(o.get("miroir", False)))
        for k, m in enumerate(_mouvements(o.get("repeter"))):
            # la répétition se lit dans le repère du placement de l'objet — celui du tube hôte pour une entaille : le
            # motif suit son tube (contrat du document, relecture adverse du 04/12/2026)
            rep = base.apres(m.apres(propre))
            info = dict(objet=o["id"], copie=k, rang=rang, role=o.get("role", "plein"))
            if isinstance(loc, tuple):
                regs.append(Region(demi=(rep.point(loc[1]), rep.vecteur(loc[2])), **info))
            else:
                regs.append(Region([placer(e, rep) for e in loc], **info))
    regle = []
    for i, p in enumerate(regs):
        if p.role != "plein":
            continue
        outils = []
        for j, t in enumerate(regs):
            if t.role == "plein" or t.rang <= p.rang:
                continue
            cibles = par_id[t.objet].get("cibles")
            if cibles is None or p.objet in cibles:
                outils.append(j)
        regle.append((i, outils))
    return regs, regle


# ================================================================================================ intersections (événements)
def _boite(e):
    """La boîte exacte d'une arête (un arc : ses bouts et ceux de ses quatre points cardinaux qu'il parcourt)."""
    if e[0] == "s":
        return (min(e[1], e[3]), max(e[1], e[3]), min(e[2], e[4]), max(e[2], e[4]))
    _, cy, cz, r, t0, dt = e
    pts = [(cy + r * math.cos(t0), cz + r * math.sin(t0)), (cy + r * math.cos(t0 + dt), cz + r * math.sin(t0 + dt))]
    pts += [(cy + r * math.cos(k * math.pi / 2), cz + r * math.sin(k * math.pi / 2)) for k in range(4) if _dans_arc(k * math.pi / 2, t0, dt)]
    return (min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts))


def _droite_cercle(p, d, c, r, tol):
    n = math.hypot(d[0], d[1])
    u = (d[0] / n, d[1] / n)
    s = (c[0] - p[0]) * u[0] + (c[1] - p[1]) * u[1]
    f = (p[0] + s * u[0], p[1] + s * u[1])
    h = math.hypot(c[0] - f[0], c[1] - f[1])
    if h > r + tol:
        return []
    if h >= r - tol:
        return [f]
    k = math.sqrt((r - h) * (r + h))
    return [(f[0] - k * u[0], f[1] - k * u[1]), (f[0] + k * u[0], f[1] + k * u[1])]


def _cercle_cercle(c1, r1, c2, r2, tol):
    dy, dz = c2[0] - c1[0], c2[1] - c1[1]
    d = math.hypot(dy, dz)
    if d <= tol or d > r1 + r2 + tol or d < abs(r1 - r2) - tol:
        return []
    u = (dy / d, dz / d)
    if abs(d - (r1 + r2)) <= tol or abs(d - abs(r1 - r2)) <= tol:
        s = r1 if abs(d - (r1 + r2)) <= tol or r1 > r2 else -r1
        return [(c1[0] + s * u[0], c1[1] + s * u[1])]
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    m = (c1[0] + a * u[0], c1[1] + a * u[1])
    return [(m[0] - h * u[1], m[1] + h * u[0]), (m[0] + h * u[1], m[1] - h * u[0])]


def _porteur(e):
    """La droite (point, direction) ou le cercle (centre, rayon) qui porte une arête."""
    if e[0] == "s":
        return ("d", (e[1], e[2]), (e[3] - e[1], e[4] - e[2]))
    return ("c", (e[1], e[2]), e[3])


def _intersections(p1, p2, tol):
    if p1[0] == "d" and p2[0] == "d":
        (a, d1), (b, d2) = p1[1:], p2[1:]
        x = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(x) <= 1e-14 * math.hypot(*d1) * math.hypot(*d2):
            return []
        s = ((b[0] - a[0]) * d2[1] - (b[1] - a[1]) * d2[0]) / x
        return [(a[0] + s * d1[0], a[1] + s * d1[1])]
    if p1[0] == "c" and p2[0] == "c":
        return _cercle_cercle(p1[1], p1[2], p2[1], p2[2], tol)
    if p1[0] == "c":
        p1, p2 = p2, p1
    return _droite_cercle(p1[1], p1[2], p2[1], p2[2], tol)


def _sur(e, p, tol):
    """Le point p est-il sur l'arête e (à tol près) ?"""
    if e[0] == "s":
        _, y0, z0, y1, z1 = e
        dy, dz = y1 - y0, z1 - z0
        L = math.hypot(dy, dz)
        s = ((p[0] - y0) * dy + (p[1] - z0) * dz) / (L * L)
        s = min(max(s, 0.0), 1.0)
        return math.hypot(p[0] - (y0 + s * dy), p[1] - (z0 + s * dz)) <= tol
    _, cy, cz, r, t0, dt = e
    if abs(math.hypot(p[0] - cy, p[1] - cz) - r) > tol:
        return False
    d = ((math.atan2(p[1] - cz, p[0] - cy) - t0) if dt > 0.0 else (t0 - math.atan2(p[1] - cz, p[0] - cy))) % DEUX_PI
    return d <= abs(dt) + tol / r or d >= DEUX_PI - tol / r


def _bouts(e):
    if e[0] == "s":
        return [(e[1], e[2]), (e[3], e[4])]
    _, cy, cz, r, t0, dt = e
    return [(cy + r * math.cos(t0), cz + r * math.sin(t0)), (cy + r * math.cos(t0 + dt), cz + r * math.sin(t0 + dt))]


def contour_simple(forme):
    """Un contour à « bulges » est-il SIMPLE (aucune arête n'en touche une autre, hors du sommet que deux voisines
    partagent) ? Rend (True, None) ou (False, point de contact)."""
    aretes = forme_locale(forme)
    bs = [_boite(e) for e in aretes]
    taille = max(max(b[1] for b in bs) - min(b[0] for b in bs), max(b[3] for b in bs) - min(b[2] for b in bs))
    tol = 1e-9 * taille
    n = len(aretes)
    for i in range(n):
        for j in range(i + 1, n):
            communs = ([_bouts(aretes[i])[1]] if j == i + 1 else []) + ([_bouts(aretes[0])[0]] if i == 0 and j == n - 1 else [])
            candidats = _intersections(_porteur(aretes[i]), _porteur(aretes[j]), tol) + _bouts(aretes[i]) + _bouts(aretes[j])
            for q in candidats:
                if _sur(aretes[i], q, tol) and _sur(aretes[j], q, tol) and not any(math.hypot(q[0] - c[0], q[1] - c[1]) <= 1e3 * tol for c in communs):
                    return False, q
    return True, None


# ================================================================================================ les tranches
def _dans_arc(t, t0, dt):
    if abs(dt) >= DEUX_PI - 1e-12:
        return True
    d = ((t - t0) if dt > 0.0 else (t0 - t)) % DEUX_PI
    return d <= abs(dt)


def _traversees(aretes, z):
    ys = []
    for e in aretes:
        if e[0] == "s":
            _, y0, z0, y1, z1 = e
            if (z0 < z) != (z1 < z):
                ys.append(y0 + (z - z0) * (y1 - y0) / (z1 - z0))
        else:
            _, cy, cz, r, t0, dt = e
            h = z - cz
            if -r < h < r:
                k = math.sqrt((r - h) * (r + h))
                if _dans_arc(math.atan2(h, -k), t0, dt):
                    ys.append(cy - k)
                if _dans_arc(math.atan2(h, k), t0, dt):
                    ys.append(cy + k)
    ys.sort()
    return ys


class Tranches:
    """La matière d'un document (ou d'une liste de régions) coupée en tranches horizontales, dans un repère tourné de
    ``phi`` (radians, sens trigonométrique) autour de l'origine."""

    def __init__(self, document=None, phi=0.0, regs=None, regle=None):
        if document is not None:
            regs, regle = regions(document)
        rot = Repere.rotation(phi)
        self.phi = phi
        self.regs = []
        for g in regs:
            if g.demi is not None:
                self.regs.append(Region(demi=(rot.point(g.demi[0]), rot.vecteur(g.demi[1])), objet=g.objet, copie=g.copie,
                                        rang=g.rang, role=g.role))
            else:
                self.regs.append(Region([placer(e, rot) for e in g.aretes], objet=g.objet, copie=g.copie, rang=g.rang, role=g.role))
        self.regle = regle
        pleines = [e for i, _ in regle for e in self.regs[i].aretes]
        if not pleines:
            self.vide = True
            return
        self.vide = False
        bs = [_boite(e) for e in pleines]
        self.boite = (min(b[0] for b in bs), max(b[1] for b in bs), min(b[2] for b in bs), max(b[3] for b in bs))
        self.taille = max(self.boite[1] - self.boite[0], self.boite[3] - self.boite[2])
        self._evenements()
        self._couper()

    # ---------------------------------------------------------------- la règle sur une droite
    def _materiel(self, app):
        for i, outils in self.regle:
            if app[i] and not any(app[t] for t in outils):
                return True
        return False

    def tranche(self, z):
        """Les intervalles de matière [y0, y1] sur la droite horizontale z."""
        trav = [None if g.demi is not None else _traversees(g.aretes, z) for g in self.regs]
        coupes = set()
        for g, ys in zip(self.regs, trav):
            if ys:
                coupes.update(ys)
            elif g.demi is not None:
                (qy, qz), (ny, nz) = g.demi
                if ny != 0.0:
                    coupes.add(qy - nz * (z - qz) / ny)
        ys = sorted(coupes)
        out = []
        for y0, y1 in zip(ys, ys[1:]):
            if not y1 > y0:
                continue
            m = 0.5 * (y0 + y1)
            app = []
            for g, t in zip(self.regs, trav):
                if g.demi is not None:
                    (qy, qz), (ny, nz) = g.demi
                    app.append(ny * (m - qy) + nz * (z - qz) > 0.0)
                else:
                    app.append((len(t) - bisect.bisect_right(t, m)) % 2 == 1)
            if self._materiel(app):
                if out and out[-1][1] == y0:
                    out[-1][1] = y1
                else:
                    out.append([y0, y1])
        return out

    # ---------------------------------------------------------------- événements et quadrature
    def _evenements(self):
        tol = 1e-9 * self.taille
        ev = {self.boite[2], self.boite[3]}
        aretes = [e for g in self.regs for e in g.aretes]
        porteurs = []
        for e in aretes:
            if e[0] == "s":
                ev.update((e[2], e[4]))
            else:
                _, cy, cz, r, t0, dt = e
                ev.update((cz - r, cz + r, cz + r * math.sin(t0), cz + r * math.sin(t0 + dt)))
            porteurs.append((_porteur(e), _boite(e)))
        for g in self.regs:
            if g.demi is not None:
                (qy, qz), (ny, nz) = g.demi
                if abs(ny) <= 1e-15 * math.hypot(ny, nz):
                    ev.add(qz)
                porteurs.append((("d", (qy, qz), (-nz, ny)), None))
        for i in range(len(porteurs)):
            for j in range(i + 1, len(porteurs)):
                (p1, b1), (p2, b2) = porteurs[i], porteurs[j]
                if b1 is not None and b2 is not None and (b1[0] > b2[1] + tol or b2[0] > b1[1] + tol or b1[2] > b2[3] + tol or b2[2] > b1[3] + tol):
                    continue
                for q in _intersections(p1, p2, tol):
                    if all(b is None or (b[0] - tol <= q[0] <= b[1] + tol and b[2] - tol <= q[1] <= b[3] + tol) for b in (b1, b2)):
                        ev.add(q[1])
        ev = sorted(z for z in ev if self.boite[2] <= z <= self.boite[3])
        net = [ev[0]]
        for z in ev[1:]:
            if z - net[-1] > EVENEMENTS_CONFONDUS * self.taille:
                net.append(z)
        self.evenements = net

    def _quadrature(self, a, b):
        """Les tranches de l'intervalle [a, b] et leurs poids. Un cercle dont le point haut ou bas tombe JUSTE au-delà
        d'une borne (la racine y est singulière) ralentirait Gauss-Legendre : l'intervalle est recoupé à d, 3d, 7d…
        de cette borne (d : la distance de la singularité), chaque morceau voit alors sa singularité de loin."""
        pts = {a, b}
        L = b - a
        for s in self.singularites:
            d = (a - s) if s <= a else (s - b) if s >= b else 0.0
            if not EVENEMENTS_CONFONDUS * self.taille < d < L / 2.0:
                continue
            base, sens, x = (a, 1.0, d) if s <= a else (b, -1.0, d)
            while x < L / 2.0:
                pts.add(base + sens * x)
                x = 2.0 * x + d
        bornes = sorted(pts)
        return [(p + (q - p) * u, (q - p) * v, self.tranche(p + (q - p) * u)) for p, q in zip(bornes, bornes[1:]) for u, v in NOEUDS]

    def _couper(self):
        self.singularites = sorted({e[2] + s * e[3] for g in self.regs for e in g.aretes if e[0] == "a" for s in (-1.0, 1.0)})
        self.intervalles = [self._quadrature(a, b) for a, b in zip(self.evenements, self.evenements[1:])]

    # ---------------------------------------------------------------- intégrales
    @staticmethod
    def _sommer(tranches, o):
        A = Sy = Sz = Jyy = Jzz = Jyz = 0.0
        for z, w, its in tranches:
            zz = z - o[1]
            l = m1 = m2 = 0.0
            for y0, y1 in its:
                a, b = y0 - o[0], y1 - o[0]
                l += b - a
                m1 += (b * b - a * a) / 2.0
                m2 += (b * b * b - a * a * a) / 3.0
            A += w * l
            Sy += w * m1
            Sz += w * zz * l
            Jyy += w * m2
            Jzz += w * zz * zz * l
            Jyz += w * zz * m1
        return A, Sy, Sz, Jyy, Jzz, Jyz

    def moments(self, origine=(0.0, 0.0)):
        """(A, Sy, Sz, Jyy, Jzz, Jyz) rapportés à ``origine`` (repère tourné)."""
        tot = [0.0] * 6
        for its in self.intervalles:
            for k, x in enumerate(self._sommer(its, origine)):
                tot[k] += x
        return tuple(tot)

    def caracteristiques(self):
        """A, yG, zG, Iy = ∫(z − zG)², Iz = ∫(y − yG)², Iyz = ∫(y − yG)(z − zG) (repère tourné)."""
        if getattr(self, "_car", None) is None:
            self._car = self._caracteristiques()
        return self._car

    def _caracteristiques(self):
        if self.vide:
            return {"A": 0.0}
        o = ((self.boite[0] + self.boite[1]) / 2.0, (self.boite[2] + self.boite[3]) / 2.0)
        A, Sy, Sz, _, _, _ = self.moments(o)
        if not A > 0.0:
            return {"A": A}
        G = (o[0] + Sy / A, o[1] + Sz / A)
        _, _, _, Jyy, Jzz, Jyz = self.moments(G)
        return {"A": A, "yG": G[0], "zG": G[1], "Iy": Jzz, "Iz": Jyy, "Iyz": Jyz}

    def _porte(self, its):
        seuil = TRANCHE_FINE * self.taille
        return any(y1 - y0 > seuil for _, _, t in its for y0, y1 in t)

    def haut(self):
        """La cote de la fibre la plus haute (repère tourné)."""
        for k in range(len(self.intervalles) - 1, -1, -1):
            if self._porte(self.intervalles[k]):
                return self.evenements[k + 1]
        return None

    def bas(self):
        for k, its in enumerate(self.intervalles):
            if self._porte(its):
                return self.evenements[k]
        return None

    def dessus(self, c, o=0.0):
        """Aire et moment statique ∫(z − o) dA de la matière au-dessus de la droite z = c."""
        A = S = 0.0
        for k, (a, b) in enumerate(zip(self.evenements, self.evenements[1:])):
            if b <= c:
                continue
            its = self.intervalles[k] if a >= c else self._quadrature(c, b)
            for z, w, t in its:
                l = sum(y1 - y0 for y0, y1 in t)
                A += w * l
                S += w * (z - o) * l
        return A, S

    def plastique(self):
        """L'axe horizontal d'égales aires et le module plastique Wpl = ∫|z − c| dA (repère tourné)."""
        car = self.caracteristiques()
        A, zG = car["A"], car["zG"]
        lo, hi = self.bas(), self.haut()
        for _ in range(200):
            m = 0.5 * (lo + hi)
            if not lo < m < hi:
                break
            if self.dessus(m, zG)[0] > A / 2.0:
                lo = m
            else:
                hi = m
        c = 0.5 * (lo + hi)
        a_h, s_h = self.dessus(c, zG)
        s_tot = 0.0                                   # ∫(z − zG) dA = 0 par définition de G
        a_b, s_b = A - a_h, s_tot - s_h
        return {"axe": c, "Wpl": (s_h - (c - zG) * a_h) + ((c - zG) * a_b - s_b), "A_dessus": a_h}


# ================================================================================================ le résultat complet
class Oracle:
    """Ce que l'oracle dit d'un document : A, G, Iy, Iz, Iyz, Ip ; la fibre extrême et l'inertie selon N'IMPORTE QUELLE
    direction (chaque direction par sa propre géométrie tournée : rien n'est déduit d'une formule de rotation) ; les
    modules élastiques des quatre côtés, les modules plastiques et leurs axes ; I1, I2 et α (α = ½·atan2(−2·Iyz ; Iy − Iz),
    l'axe de l'inertie MAXIMALE, vérifié en relisant l'inertie dans le repère tourné)."""

    def __init__(self, document, plastique=True, principaux=True):
        self.document = document
        self._reperes = {}
        t0 = self.repere(0.0)
        self.car = car = {"A": 0.0, "vide": True}
        if t0.vide:
            return
        car.update(t0.caracteristiques())
        if not car["A"] > 1e-9 * t0.taille ** 2:
            return
        car["vide"] = False
        self.G = (car["yG"], car["zG"])
        car["Ip"] = car["Iy"] + car["Iz"]
        car["v"] = {nom: self.selon(u)["v"] for nom, u in (("haut", (0.0, 1.0)), ("bas", (0.0, -1.0)), ("droite", (1.0, 0.0)), ("gauche", (-1.0, 0.0)))}
        car["Wel_y_haut"], car["Wel_y_bas"] = car["Iy"] / car["v"]["haut"], car["Iy"] / car["v"]["bas"]
        car["Wel_z_droite"], car["Wel_z_gauche"] = car["Iz"] / car["v"]["droite"], car["Iz"] / car["v"]["gauche"]
        if plastique:
            py, pz = t0.plastique(), self.repere(math.pi / 2.0).plastique()
            car["Wpl_y"], car["z_pl"] = py["Wpl"], py["axe"]
            car["Wpl_z"], car["y_pl"] = pz["Wpl"], pz["axe"]       # +90° : z' = y, la droite y = c devient z' = c
        if principaux:
            Iy, Iz, Iyz = car["Iy"], car["Iz"], car["Iyz"]
            car["anisotropie"] = math.hypot((Iy - Iz) / 2.0, Iyz) / ((Iy + Iz) / 2.0)
            car["alpha"] = 0.5 * math.atan2(-2.0 * Iyz, Iy - Iz)
            c1 = self.repere(-car["alpha"]).caracteristiques()      # l'axe 1 horizontal : I1 = ∫z'² dA s'y lit
            car["I1"], car["I2"], car["I12"] = c1["Iy"], c1["Iz"], c1["Iyz"]

    def __getitem__(self, cle):
        return self.car[cle]

    def repere(self, phi):
        """Les tranches de la géométrie tournée de ``phi`` (gardées)."""
        if phi not in self._reperes:
            self._reperes[phi] = Tranches(self.document, phi)
        return self._reperes[phi]

    def selon(self, u):
        """La fibre extrême dans la direction ``u`` : {"v" = max u·(p − G) sur la matière, "I" = ∫(u·(p − G))² dA,
        l'inertie de la flexion qu'elle borde}. La géométrie est tournée de φ (R(φ)·u = +z) : la fibre est le haut
        de ses tranches ; −u en est le bas (même repère)."""
        n = math.hypot(u[0], u[1])
        phi = math.remainder(math.pi / 2.0 - math.atan2(u[1] / n, u[0] / n), DEUX_PI)
        haut = True
        if phi > math.pi / 2.0:
            phi, haut = phi - math.pi, False
        elif phi <= -math.pi / 2.0:
            phi, haut = phi + math.pi, False
        t = self.repere(phi)
        g = Repere.rotation(phi).point(self.G)
        return {"v": (t.haut() - g[1]) if haut else (g[1] - t.bas()), "I": t.caracteristiques()["Iy"]}


# ================================================================================================ la comparaison au moteur
def comparer(r, o):
    """Les écarts NORMÉS entre un résultat du moteur (le contrat de rdm.section_libre.calculer) et l'oracle : aire,
    inerties et modules relatifs ; G et fibres rapportés à la taille du modèle ; Iyz, I1, I2 rapportés à Ip. Chaque
    fibre du moteur est relue dans SA direction (point de vue de l'oracle : la géométrie tournée vers elle)."""
    taille = o.repere(0.0).taille
    ip = o["Iy"] + o["Iz"]
    e = {"A": abs(r["A"] - o["A"]) / o["A"], "yG": abs(r["yG"] - o["yG"]) / taille, "zG": abs(r["zG"] - o["zG"]) / taille,
         "Iy": abs(r["Iy"] - o["Iy"]) / o["Iy"], "Iz": abs(r["Iz"] - o["Iz"]) / o["Iz"], "Iyz": abs(r["Iyz"] - o["Iyz"]) / ip,
         "Ip": abs(r["Ip"] - ip) / ip}
    for k, f in r["fibres"].items():
        s = o.selon(f["direction"])
        e["v " + k] = abs(f["v"] - s["v"]) / taille
        e["W " + k] = abs(f["W"] - s["I"] / s["v"]) / (s["I"] / s["v"])
        e["I " + k] = abs({"Iy": r["Iy"], "Iz": r["Iz"], "I1": r["I1"], "I2": r["I2"]}[f["inertie"]] - s["I"]) / ip
    for k in ("Wpl_y", "Wpl_z"):
        if k in o.car:
            e[k] = abs(r[k] - o[k]) / o[k]
    if "I1" in o.car:
        e["I1"], e["I2"] = abs(r["I1"] - o["I1"]) / ip, abs(r["I2"] - o["I2"]) / ip
    return e
