# -*- coding: utf-8 -*-
"""LES FORMES du document « section quelconque » v2, en contours EXACTS dans leur repère LOCAL (le point de référence de la
forme à l'origine ; rdm/section_document.py les place ensuite). Longueurs en mm, angles en degrés depuis +y, sens
trigonométrique.

    plat, rect  {b, h}                     rectangle b (selon y) × h (selon z), centré
    rond        {d}                        disque, centré
    tube        {d, t}                     anneau EXACT (cercle extérieur, cercle intérieur), centré : une seule pièce
    tube_rect   {b, h, t, r_ext[, r_int]}  creux rectangulaire, coins en arcs ; r_int = max(r_ext − t, 0) par défaut
    secteur     {centre, r_int, r_ext, angle, ouverture}   secteur de couronne (r_int = 0 : de disque), centré sur la
                                           direction « angle », d'ouverture « ouverture »
    entaille    {hote, angle, largeur, mesure, rayon, flancs}   relative à un tube hôte (repère : centre du tube) — voir
                                           ``entaille``
    contour     {sommets: [[y, z]…], bulges: […]}   contour fermé ; arête i du sommet i au suivant, « bulge » tan(θ/4)
                                           (θ angle au centre signé, comme un polyligne DXF ; 0 : segment)
    demi_plan   {point, angle, enleve}     la droite passant par « point », de direction « angle » ; « enleve » :
                                           « gauche » ou « droite » de cette direction
    profil      {famille, nom}             profilé du catalogue, congés et coins en arcs exacts (rdm/section_profils.py),
                                           centré sur sa boîte

Chaque forme rend {"contours": [[arêtes]…] (la forme à GAUCHE), "demi_plan": None ou (point, direction : la partie
enlevée à gauche), "info": {…}}. Une donnée impossible lève ``ErreurForme`` avec sa raison et, si elle existe, la ZONE à
marquer sur le dessin.
"""
import math
from typing import Dict, List, Optional, Sequence

from acier.ecriture import exacte, repete
from acier.formats import f_ecart

from . import geometrie_plane as GP
from . import section_profils as PR
from .geometrie_frontiere import TOLERANCE_RELATIVE
from .geometrie_intersections import intersections

TYPES = ("plat", "rect", "rond", "tube", "tube_rect", "secteur", "entaille", "contour", "demi_plan", "profil")
MESURES = ("arc", "corde")
RAYONS = ("ext", "moy", "int")
# un arc de contour dont le rayon dépasse RAYON_MAX_RELATIF × la taille du contour est « presque plat » : il devient la
# ligne brisée de ses cordes (``arc_tres_plat``). À 10⁵ × la taille, les points calculés depuis le centre perdent
# 10⁵ × 1,1·10⁻¹⁶ = 10⁻¹¹ × la taille, cent fois sous la tolérance (10⁻⁹) ; et la flèche d'un tel arc sur toute la
# taille, 1,25·10⁻⁶ × la taille, demande au plus ⌈√5000⌉ = 71 cordes
RAYON_MAX_RELATIF = 1e5
# une cote (longueur, coordonnée, rayon d'arc) au-delà de COTE_MAX mm est hors d'échelle : refusée avec sa raison, au
# lieu de déborder des doubles dans les puissances quatrièmes (1e200 mm : OverflowError, le calcul s'arrêtait) ;
# 10⁹ mm = 1 000 km, très au-delà de toute section, et (10⁹)⁴ = 10³⁶ reste loin du plafond des doubles (10³⁰⁸)
COTE_MAX = 1e9
FLANCS = ("radiaux", "paralleles")
COTES_ENLEVES = ("gauche", "droite")


class ErreurForme(ValueError):
    """Une forme impossible : ``zone`` (point [y, z] local, ou None) dit où la marquer."""

    def __init__(self, message: str, zone: Optional[Sequence[float]] = None):
        super().__init__(message)
        self.zone = list(zone) if zone is not None else None


# (lot DH, étape 5, K4.5 — reliquat 52) chaque nombre d'un refus s'écrit par l'écrivain du moteur (``acier.ecriture``) : une
# donnée du dessin telle que saisie (``exacte`` : « t = 5,5 mm ≥ d/2 = 5 mm »), une valeur d'une autre sorte par ``repete`` ;
# avant, à la façon de Python (« t = 5.5 mm », « reçu -20 mm »), lu tel quel à l'écran de l'éditeur
def _calcule(x: float, ref: float) -> str:
    """Une longueur CALCULÉE qu'un refus compare à ``ref`` : au dixième de millimètre, plus s'il faut pour l'en départager
    (``acier.formats.f_ecart``) — jamais « fente de 1000 mm plus large que … 1000 mm »."""
    return f_ecart(x, ref)


def _nombre(f: Dict, cle: str, defaut: Optional[float] = None) -> float:
    v = f.get(cle, defaut)
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ErreurForme(f"{cle} : nombre attendu (reçu {repete(v)})") from None
    if not math.isfinite(x):
        raise ErreurForme(f"{cle} : nombre fini attendu")
    if abs(x) > COTE_MAX:
        raise ErreurForme(f"{cle} = {exacte(x)} hors d'échelle (au plus {exacte(COTE_MAX)} en valeur absolue)")
    return x


def _positif(f: Dict, cle: str, defaut: Optional[float] = None) -> float:
    x = _nombre(f, cle, defaut)
    if x <= 0.0:
        raise ErreurForme(f"{cle} doit être positif (reçu {exacte(x)} mm)")
    return x


def _point(v, cle: str) -> GP.Point:
    """Un point [y, z] de deux nombres FINIS dans l'échelle (un sommet infini ou NaN arrêtait le calcul : la grille des
    sommets ne range pas NaN)."""
    try:
        p = (float(v[0]), float(v[1]))
    except (TypeError, ValueError, IndexError):
        raise ErreurForme(f"{cle} : point [y, z] attendu (reçu {repete(v)})") from None
    if not all(math.isfinite(x) and abs(x) <= COTE_MAX for x in p):
        raise ErreurForme(f"{cle} : point [y, z] de nombres finis attendu, au plus {exacte(COTE_MAX)} mm (reçu {repete(p[0])} ; {repete(p[1])})")
    return p


def _bulges(bulges, n: int) -> List[float]:
    """Les « bulges » d'un contour de n sommets : une liste de nombres finis (absents : 0, un segment)."""
    if bulges is None:
        return [0.0] * n
    if not isinstance(bulges, (list, tuple)):
        raise ErreurForme(f"bulges : liste de nombres attendue (reçu {repete(bulges)})")
    bs = []
    for i, b in enumerate(bulges):
        try:
            x = float(b)
        except (TypeError, ValueError):
            raise ErreurForme(f"bulge de l'arête {i + 1} : nombre attendu (reçu {repete(b)})") from None
        if not math.isfinite(x):
            raise ErreurForme(f"bulge de l'arête {i + 1} : nombre fini attendu")
        bs.append(x)
    return bs + [0.0] * n


def _sortie(contours: List[List], info: Optional[Dict] = None, demi_plan=None) -> Dict:
    return {"contours": contours, "demi_plan": demi_plan, "info": info or {}}


# ================================================================================================ formes simples
def rectangle(b: float, h: float) -> List:
    p = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]
    return [GP.Segment(p[k], p[(k + 1) % 4]) for k in range(4)]


def secteur_couronne(centre: GP.Point, r_int: float, r_ext: float, milieu: float, ouverture: float) -> List[List]:
    """Le secteur de couronne r_int ≤ ρ ≤ r_ext, d'angles milieu ± ouverture/2 (radians) ; ouverture ≥ 2π : la couronne
    (ou le disque) entière."""
    if ouverture >= GP.DEUX_PI:
        cs = [GP.cercle(centre, r_ext, 1)]
        if r_int > 0.0:
            cs.append(GP.cercle(centre, r_int, -1))
        return cs
    t0 = milieu - ouverture / 2.0
    ext = GP.Arc(centre, r_ext, t0, ouverture)
    if r_int > 0.0:
        inte = GP.Arc(centre, r_int, t0 + ouverture, -ouverture)
        return [[ext, GP.Segment(ext.b, inte.a), inte, GP.Segment(inte.b, ext.a)]]
    return [[ext, GP.Segment(ext.b, centre), GP.Segment(centre, ext.a)]]


def entaille(f: Dict, R: float, r: float) -> Dict:
    """L'entaille d'un tube (rayons R et r, centre à l'origine) : la partie de la PAROI qu'elle enlève, exactement.

    - ``angle`` : direction de son axe (degrés depuis +y) ; ``largeur`` (mm) ;
    - ``mesure`` « arc » ou « corde », au ``rayon`` « ext » (R), « moy » ((R + r)/2), « int » (r) ou donné (mm) ;
    - ``flancs`` « radiaux » : secteur de couronne d'angle θ (arc : θ = largeur/ρ ; corde : θ = 2·asin(largeur/2ρ)) ;
      « paralleles » : fente de largeur constante w traversant la paroi (corde : w = largeur, à tout rayon ; arc :
      w = 2ρ·sin(largeur/2ρ)), bornée par les deux cercles.
    ``info`` rend θ (radiaux) ou w (parallèles), ρ, la corde et l'arc mesurés à ρ : la cote du dessin."""
    a = math.radians(_nombre(f, "angle", 90.0))
    largeur = _positif(f, "largeur")
    mesure = f.get("mesure", "arc")
    flancs = f.get("flancs", "radiaux")
    rayon = f.get("rayon", "ext")
    if mesure not in MESURES:
        raise ErreurForme(f"mesure inconnue : {repete(mesure)} (arc ou corde)")
    if flancs not in FLANCS:
        raise ErreurForme(f"flancs inconnus : {repete(flancs)} (radiaux ou paralleles)")
    rho = {"ext": R, "moy": (R + r) / 2.0, "int": r}.get(rayon) if rayon in RAYONS else _positif({"rayon": rayon}, "rayon")
    zone = (R * math.cos(a), R * math.sin(a))
    if flancs == "radiaux":
        if mesure == "arc":
            theta = largeur / rho
        else:
            if largeur >= 2.0 * rho:
                raise ErreurForme(f"corde de {exacte(largeur)} mm plus longue que le diamètre au rayon {exacte(rho)} mm", zone)
            theta = 2.0 * math.asin(largeur / (2.0 * rho))
        if theta >= GP.DEUX_PI:
            raise ErreurForme("entaille plus large que le tube (tour complet)", zone)
        contours = secteur_couronne((0.0, 0.0), r, R, a, theta)
        info = {"flancs": "radiaux", "theta": theta, "rho": rho, "corde": 2.0 * rho * math.sin(theta / 2.0), "arc": rho * theta}
    else:
        if mesure == "corde":
            w = largeur
        else:
            if largeur / (2.0 * rho) > math.pi / 2.0:
                raise ErreurForme(f"arc de {exacte(largeur)} mm plus long que le demi-cercle au rayon {exacte(rho)} mm", zone)
            w = 2.0 * rho * math.sin(largeur / (2.0 * rho))
        if w >= 2.0 * r:
            raise ErreurForme(f"fente de {_calcule(w, 2 * r)} mm plus large que le diamètre intérieur ({exacte(2 * r)} mm)", zone)
        xi, xo = math.sqrt(r * r - w * w / 4.0), math.sqrt(R * R - w * w / 4.0)
        ao, ai = math.asin(w / (2.0 * R)), math.asin(w / (2.0 * r))
        rot = GP.Placement(0.0, 0.0, a)
        ext = GP.Arc((0.0, 0.0), R, -ao, 2.0 * ao, (xo, -w / 2.0), (xo, w / 2.0))
        inte = GP.Arc((0.0, 0.0), r, ai, -2.0 * ai, (xi, w / 2.0), (xi, -w / 2.0))
        aretes = [GP.Segment(inte.b, ext.a), ext, GP.Segment(ext.b, inte.a), inte]
        contours = [[e.placer(rot) for e in aretes]]
        info = {"flancs": "paralleles", "w": w, "rho": rho, "corde": w, "arc": 2.0 * rho * math.asin(min(w / (2.0 * rho), 1.0))}
    info.update({"angle": a, "R": R, "r": r, "mesure": mesure, "rayon": rayon})
    return _sortie(contours, info)


def arc_tres_plat(a: GP.Point, b: GP.Point, bulge: float, tol: float) -> List:
    """L'arc de « bulge » ``bulge`` de a à b, quand il est PRESQUE PLAT, en LIGNE BRISÉE de ses cordes : chaque corde
    s'écarte de l'arc de moins de tol/4 (n cordes, flèche totale f : n = ⌈√(4f/tol)⌉ ; une seule — le segment — quand la
    flèche est sous tol/4). Les sommets intermédiaires sont des points EXACTS de l'arc, calculés dans le repère de la
    corde (milieu M, direction ξ de a vers b, normale e du côté du bombé) : p(φ) = M + R·sin φ·ξ + 2R·sin((h+φ)/2)·
    sin((h−φ)/2)·e, φ de −h à h, h = 2·atan|bulge| le demi-angle au centre — aucun centre lointain n'y entre."""
    dy, dz = b[0] - a[0], b[1] - a[1]
    corde = math.hypot(dy, dz)
    fleche = 0.5 * corde * abs(bulge)
    n = max(1, math.ceil(math.sqrt(4.0 * fleche / tol))) if tol > 0.0 else 1
    if n == 1:                                             # flèche sous tol/4 : le segment (R n'est pas calculé)
        return [GP.Segment(a, b)]
    h = 2.0 * math.atan(abs(bulge))
    R = corde / (2.0 * math.sin(h))
    xi = (dy / corde, dz / corde)
    e = (xi[1], -xi[0]) if bulge > 0.0 else (-xi[1], xi[0])     # bulge > 0 : arc trigonométrique, bombé à DROITE de a → b
    m = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    pts = [a]
    for i in range(1, n):
        phi = -h + 2.0 * h * i / n
        x, w = R * math.sin(phi), 2.0 * R * math.sin(0.5 * (h + phi)) * math.sin(0.5 * (h - phi))
        pts.append((m[0] + x * xi[0] + w * e[0], m[1] + x * xi[1] + w * e[1]))
    pts.append(b)
    return [GP.Segment(pts[k], pts[k + 1]) for k in range(n)]


def contour_bulges(sommets: Sequence, bulges: Optional[Sequence] = None) -> List:
    """Les arêtes d'un contour fermé donné par ses sommets et ses « bulges », la matière remise à GAUCHE ; un contour
    qui se recoupe est refusé (ErreurForme, avec le point de croisement).

    Un arc PRESQUE PLAT (rayon au-delà de RAYON_MAX_RELATIF × la taille du contour) devient la ligne brisée de ses
    cordes, à moins du quart de la tolérance de l'arc (``arc_tres_plat``) : un tel arc a un centre si lointain que ses
    points, calculés depuis lui, perdent R × 10⁻¹⁶ — au-delà de la tolérance. Un carré de 100 mm dont un côté a un
    « bulge » de 10⁻¹² (flèche 5·10⁻¹¹ mm) était coupé faux (A à 1,5·10⁻⁶ près ; 2·10⁻³ à 10⁻¹⁴), signalé « recouvert
    par lui-même », ou refusé « le contour se recoupe » (bulge −10⁻⁹, 10⁻¹⁶) ; relevé par la relecture adverse, 04/12/2026."""
    if not isinstance(sommets, (list, tuple)):
        raise ErreurForme(f"sommets : liste de points [y, z] attendue (reçu {repete(sommets)})")
    pts = [_point(p, "sommet") for p in sommets]
    bs = _bulges(bulges, len(pts))
    taille = max((max(p[k] for p in pts) - min(p[k] for p in pts) for k in (0, 1)), default=0.0) if pts else 0.0
    aretes = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if a == b:
            continue
        if bs[i] == 0.0:
            aretes.append(GP.Segment(a, b))
            continue
        corde = math.hypot(b[0] - a[0], b[1] - a[1])
        rayon = corde * (1.0 + bs[i] * bs[i]) / (4.0 * abs(bs[i]))
        # (un arc MINEUR seulement, |bulge| < 1 : il reste près de sa corde, la boîte des sommets mesure le contour)
        if abs(bs[i]) < 1.0 and rayon > RAYON_MAX_RELATIF * max(taille, corde):
            aretes.extend(arc_tres_plat(a, b, bs[i], TOLERANCE_RELATIVE * max(taille, corde)))
            continue
        if not rayon <= COTE_MAX:                           # un arc MAJEUR presque fermé, de rayon démesuré
            raise ErreurForme(f"arête {i + 1} : arc de rayon hors d'échelle (bulge {exacte(bs[i])})", a)
        aretes.append(GP.arc_par_bulge(a, b, bs[i]))
    if not aretes or (len(aretes) < 3 and not any(e.est_arc for e in aretes)):
        raise ErreurForme("un contour a au moins trois sommets (ou des arcs)")
    bb = GP.boite(aretes)
    tol = TOLERANCE_RELATIVE * max(bb[1] - bb[0], bb[3] - bb[2], 1e-6)
    n = len(aretes)
    for i in range(n):
        for j in range(i + 1, n):
            # le sommet que deux arêtes voisines PARTAGENT n'est pas un croisement : il se reconnaît à sa DISTANCE (la
            # tolérance du modèle), pas à la position sur l'arête — un arc presque plat (grand rayon) rend ce sommet à
            # 10⁻¹¹ mm près, soit une position à 10⁻¹² de son bout sur une arête courte (refus à tort, 04/12/2026)
            communs = ([aretes[i].b] if j == i + 1 else []) + ([aretes[0].a] if i == 0 and j == n - 1 else [])
            for s, u, p in intersections(aretes[i], aretes[j], tol):
                if not any(math.hypot(p[0] - c[0], p[1] - c[1]) <= tol for c in communs):
                    raise ErreurForme(f"le contour se recoupe (arêtes {i + 1} et {j + 1})", p)
    if GP.integrales(aretes, (0.5 * (bb[0] + bb[1]), 0.5 * (bb[2] + bb[3])))[0] < 0.0:
        aretes = [e.inverse() for e in reversed(aretes)]
    return aretes


# ================================================================================================ la forme d'un objet
def contours_forme(forme: Dict, hote: Optional[Dict] = None) -> Dict:
    """Les contours locaux d'une forme du document (voir l'en-tête). ``hote`` : {"R", "r"} du tube hôte d'une entaille."""
    if not isinstance(forme, dict):
        raise ErreurForme("forme absente")
    t = forme.get("type")
    if t in ("plat", "rect"):
        return _sortie([rectangle(_positif(forme, "b"), _positif(forme, "h"))])
    if t == "rond":
        return _sortie([GP.cercle((0.0, 0.0), _positif(forme, "d") / 2.0, 1)])
    if t == "tube":
        d, ep = _positif(forme, "d"), _positif(forme, "t")
        if ep >= d / 2.0:
            raise ErreurForme(f"épaisseur impossible : t = {exacte(ep)} mm ≥ d/2 = {exacte(d / 2)} mm", (d / 2.0, 0.0))
        return _sortie([GP.cercle((0.0, 0.0), d / 2.0, 1), GP.cercle((0.0, 0.0), d / 2.0 - ep, -1)], {"R": d / 2.0, "r": d / 2.0 - ep})
    if t == "tube_rect":
        b, h, ep = _positif(forme, "b"), _positif(forme, "h"), _positif(forme, "t")
        re = _nombre(forme, "r_ext", 0.0)
        ri = _nombre(forme, "r_int", max(re - ep, 0.0))
        if 2.0 * ep >= min(b, h):
            raise ErreurForme(f"épaisseur impossible : 2·t = {exacte(2 * ep)} mm ≥ {exacte(min(b, h))} mm", (b / 2.0, 0.0))
        if not 0.0 <= re <= min(b, h) / 2.0 or not 0.0 <= ri <= min(b, h) / 2.0 - ep:
            raise ErreurForme("rayon de coin impossible", (b / 2.0, h / 2.0))
        return _sortie([PR._rectangle(b, h, re), PR._retourner(PR._rectangle(b - 2 * ep, h - 2 * ep, ri))])
    if t == "secteur":
        c = _point(forme.get("centre", (0.0, 0.0)), "centre")
        re, ri = _positif(forme, "r_ext"), _nombre(forme, "r_int", 0.0)
        o = _positif(forme, "ouverture")
        if ri < 0.0:
            raise ErreurForme(f"rayon intérieur négatif ({exacte(ri)} mm)", c)
        if ri >= re:
            raise ErreurForme(f"rayons impossibles : intérieur {exacte(ri)} mm ≥ extérieur {exacte(re)} mm", c)
        return _sortie(secteur_couronne(c, ri, re, math.radians(_nombre(forme, "angle", 90.0)), math.radians(min(o, 360.0))))
    if t == "entaille":
        if not hote:
            raise ErreurForme("entaille sans tube hôte")
        return entaille(forme, hote["R"], hote["r"])
    if t == "contour":
        return _sortie([contour_bulges(forme.get("sommets") or [], forme.get("bulges"))])
    if t == "demi_plan":
        q = _point(forme.get("point", (0.0, 0.0)), "point")
        a = math.radians(_nombre(forme, "angle", 0.0))
        enleve = forme.get("enleve", "gauche")
        if enleve not in COTES_ENLEVES:
            raise ErreurForme(f"côté enlevé inconnu : {repete(enleve)} (gauche ou droite)")
        sg = 1.0 if enleve == "gauche" else -1.0
        return _sortie([], {"enleve": enleve}, (q, (sg * math.cos(a), sg * math.sin(a))))
    if t == "profil":
        nom = forme.get("nom")
        try:
            cs, p = PR.contours(nom)
        except PR.ErreurProfil as e:
            raise ErreurForme(str(e)) from None
        if forme.get("famille") not in (None, p["famille"]):
            raise ErreurForme(f"« {nom} » n'est pas de la famille {forme.get('famille')}")
        return _sortie(cs, {"fiche": p})
    raise ErreurForme(f"forme inconnue : {repete(t)}")
