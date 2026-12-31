# -*- coding: utf-8 -*-
"""Les CONTOURS des profilés d'acier (mm) : laminés (I, H, U, cornières), creux (ronds, carrés, rectangulaires) et
reconstitués, construits depuis leurs dimensions, congés et arrondis discrétisés à ``N_ARC`` segments par arc.

En bibliothèque standard : un contour est la liste de ses points (y, z), y horizontal et z vertical, fermée implicitement ;
l'extérieur tourne dans le sens trigonométrique, un trou dans l'autre. (30/12/2026, audit A5 : ces constructions étaient dans
``geometrie.py``, qui CALCULE avec numpy — et chaque écran qui dessine un profilé du catalogue chargeait numpy pour cela.)
Leurs propriétés se calculent là-bas ; ``familles.contours`` choisit la construction de chaque famille."""
import math
from typing import List, Optional, Sequence, Tuple

from acier import ecriture as ECR

N_ARC = 36                  # segments par arc de congé (erreur d'aire d'un quart de cercle ≈ 2,5·10⁻⁴·r²)
PENTE_IPN = 0.14            # pente intérieure des semelles IPN (DIN 1025-1)
PENTE_UPN = 0.08            # pente intérieure des semelles UPN (DIN 1026-1), h ≤ 300
PENTE_UPN_GRAND = 0.05      # UPN 320 à 400

Point = Tuple[float, float]
Contour = List[Point]


def _unite(a: Point, b: Point) -> Point:
    """Le vecteur unitaire de ``a`` vers ``b``."""
    y, z = b[0] - a[0], b[1] - a[1]
    n = math.sqrt(y * y + z * z)
    return y / n, z / n


def arrondir(points: Sequence[Point], rayons: Sequence[float], n: int = N_ARC) -> Contour:
    """Contour fermé dont chaque sommet de rayon > 0 est remplacé par un arc
    tangent aux deux côtés qui s'y rencontrent (congé rentrant comme
    arrondi sortant : même construction). Les sommets sont donnés dans
    l'ordre du contour ; le résultat est la liste de ses points (y, z), fermée
    implicitement (le dernier point ne répète pas le premier)."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    m = len(pts)
    out: Contour = []
    for i, p in enumerate(pts):
        r = float(rayons[i]) if i < len(rayons) else 0.0
        if r <= 0.0:
            out.append(p)
            continue
        u, v = _unite(pts[i - 1], p), _unite(p, pts[(i + 1) % m])
        cos_phi = min(1.0, max(-1.0, -u[0] * v[0] - u[1] * v[1]))
        phi = math.acos(cos_phi)                      # angle intérieur entre les deux côtés
        if phi < 1e-9 or abs(phi - math.pi) < 1e-9:
            out.append(p)
            continue
        d = r / math.tan(phi / 2.0)                   # distance des points de tangence au sommet
        bis = _unite(u, v)
        e = r / math.sin(phi / 2.0)
        centre = (p[0] + bis[0] * e, p[1] + bis[1] * e)
        t1 = (p[0] - u[0] * d, p[1] - u[1] * d)
        t2 = (p[0] + v[0] * d, p[1] + v[1] * d)
        a1 = math.atan2(t1[1] - centre[1], t1[0] - centre[0])
        a2 = math.atan2(t2[1] - centre[1], t2[0] - centre[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1):
            a = a1 + da * k / n
            out.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)))
    return out


def cercle(rayon: float, centre: Point = (0.0, 0.0), n: int = 180, sens: int = 1) -> Contour:
    """Contour circulaire discrétisé (n segments), sens +1 trigonométrique,
    −1 horaire (trou). Le rayon est corrigé pour que l'aire du polygone
    soit celle du disque (r_p = r·√(2π/(n·sin(2π/n))))."""
    rp = rayon * math.sqrt(2 * math.pi / (n * math.sin(2 * math.pi / n)))
    angles = [k * (2 * math.pi / n) * sens for k in range(n)]
    return [(centre[0] + rp * math.cos(a), centre[1] + rp * math.sin(a)) for a in angles]


def contour_I(h: float, b: float, tw: float, tf: float, r: float = 0.0) -> Contour:
    """I ou H à ailes parallèles (IPE, HE, HD, HL, HP, PRS avec r = 0) :
    quatre congés de rayon r à la jonction âme-semelle."""
    pts = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -h / 2 + tf), (tw / 2, -h / 2 + tf),
           (tw / 2, h / 2 - tf), (b / 2, h / 2 - tf), (b / 2, h / 2), (-b / 2, h / 2),
           (-b / 2, h / 2 - tf), (-tw / 2, h / 2 - tf), (-tw / 2, -h / 2 + tf), (-b / 2, -h / 2 + tf)]
    ray = [0, 0, 0, r, r, 0, 0, 0, 0, r, r, 0]
    return arrondir(pts, ray)


def contour_I_conique(h: float, b: float, tw: float, tf: float, r1: float, r2: float,
                      pente: float = PENTE_IPN) -> Contour:
    """I à semelles coniques (IPN) : faces intérieures des semelles inclinées
    de ``pente``, épaisseur t_f mesurée à b/4 de l'axe de l'âme (DIN 1025-1),
    congé r1 à l'âme, arrondi r2 au bout de la semelle."""
    e_bout = tf - pente * (b / 4)                 # épaisseur au bout de la semelle
    e_ame = tf + pente * (b / 4 - tw / 2)         # épaisseur contre l'âme
    pts = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -h / 2 + e_bout), (tw / 2, -h / 2 + e_ame),
           (tw / 2, h / 2 - e_ame), (b / 2, h / 2 - e_bout), (b / 2, h / 2), (-b / 2, h / 2),
           (-b / 2, h / 2 - e_bout), (-tw / 2, h / 2 - e_ame), (-tw / 2, -h / 2 + e_ame), (-b / 2, -h / 2 + e_bout)]
    ray = [0, 0, r2, r1, r1, r2, 0, 0, r2, r1, r1, r2]
    return arrondir(pts, ray)


def contour_U(h: float, b: float, tw: float, tf: float, r: float = 0.0) -> Contour:
    """U à ailes parallèles (UPE) : dos de l'âme en y = 0, ailes vers y > 0 ;
    deux congés r à la jonction âme-semelle. Le contour est rendu tel quel
    (le centre de gravité est calculé ensuite)."""
    pts = [(0.0, -h / 2), (b, -h / 2), (b, -h / 2 + tf), (tw, -h / 2 + tf),
           (tw, h / 2 - tf), (b, h / 2 - tf), (b, h / 2), (0.0, h / 2)]
    ray = [0, 0, 0, r, r, 0, 0, 0]
    return arrondir(pts, ray)


def contour_U_conique(h: float, b: float, tw: float, tf: float, r1: float, r2: float,
                      pente: float, u: Optional[float] = None) -> Contour:
    """U à semelles coniques (UPN) : t_f mesurée à la distance ``u`` du bout
    de la semelle — b/2 par défaut (DIN 1026-1, UPN 50 à 300 à 8 % : c'est
    cette convention qui retrouve les aires publiées, UPN 200 → 32,2 cm²
    contre 32,6 si t_f était prise au milieu de la partie inclinée) ;
    (b − t_w)/2 pour les UPN 320 à 400 à 5 % (UPN 400 → 91,6 cm² publié
    91,5). Congé r1 à l'âme, arrondi r2 au bout de la semelle."""
    u = b / 2.0 if u is None else u
    e_bout = tf - pente * u
    e_ame = tf + pente * (b - tw - u)
    pts = [(0.0, -h / 2), (b, -h / 2), (b, -h / 2 + e_bout), (tw, -h / 2 + e_ame),
           (tw, h / 2 - e_ame), (b, h / 2 - e_bout), (b, h / 2), (0.0, h / 2)]
    ray = [0, 0, r2, r1, r1, r2, 0, 0]
    return arrondir(pts, ray)


def contour_L(h: float, b: float, t: float, r1: float = 0.0, r2: float = 0.0) -> Contour:
    """Cornière : aile verticale de hauteur h (le long de z), aile horizontale
    de largeur b (le long de y), épaisseur t ; congé r1 au talon, arrondis r2
    aux bouts des ailes (EN 10056-1). Talon extérieur à l'origine."""
    pts = [(0.0, 0.0), (b, 0.0), (b, t), (t, t), (t, h), (0.0, h)]
    ray = [0, 0, r2, r1, r2, 0]
    return arrondir(pts, ray)


def contour_rectangle(b: float, h: float, r: float = 0.0, sens: int = 1) -> Contour:
    """Rectangle b × h centré, coins arrondis de rayon r ; sens −1 pour un
    trou (contour horaire)."""
    pts = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]
    c = arrondir(pts, [r, r, r, r])
    return c if sens > 0 else c[::-1]


def rayons_creux(t: float, norme: str) -> Tuple[float, float]:
    """Rayons extérieur et intérieur des coins d'un creux carré ou
    rectangulaire : EN 10210-2 (fini à chaud) r_ext = 1,5·t, r_int = 1,0·t ;
    EN 10219-2 (formé à froid) r_ext = 2·t (t ≤ 6), 2,5·t (6 < t ≤ 10),
    3·t (t > 10), r_int = r_ext − t."""
    if norme == "EN 10210":
        return 1.5 * t, 1.0 * t
    if norme == "EN 10219":
        re = 2.0 * t if t <= 6.0 else (2.5 * t if t <= 10.0 else 3.0 * t)
        return re, re - t
    raise ValueError(f"norme de creux inconnue : {ECR.repete(norme)}")


def contours_creux_rect(b: float, h: float, t: float, r_ext: float, r_int: float) -> List[Contour]:
    """Creux rectangulaire : contour extérieur (trigonométrique) et trou (horaire)."""
    return [contour_rectangle(b, h, r_ext, +1), contour_rectangle(b - 2 * t, h - 2 * t, r_int, -1)]


def contours_creux_rond(d: float, t: float) -> List[Contour]:
    """Creux circulaire : cercle extérieur et trou."""
    return [cercle(d / 2, sens=+1), cercle(d / 2 - t, sens=-1)]
