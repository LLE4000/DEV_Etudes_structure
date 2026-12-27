# -*- coding: utf-8 -*-
"""LES FORMES FERMÉES du contrôle indépendant (rdm/section_controle.py) : quand le DOCUMENT décrit un cas reconnu, la
section est recalculée par des formules écrites ici, sans le calcul exact ni sa géométrie :
  - « pièces simples séparées » : plats, ronds, tubes sans outil, boîtes disjointes — Huygens-Steiner sur les formes
    fermées (b·h³/12, π·R⁴/4, π(R⁴ − r⁴)/4), fibres aux coins et aux points extrêmes des cercles ;
  - « tube entaillé » : un tube et des entailles à flancs radiaux qui ne se chevauchent pas — l'anneau moins des
    secteurs de couronne (intégrales polaires) ; fibres sur les arcs extérieurs qui restent ;
  - « rectangles alignés » : plats et trous rectangulaires à 0°/90°, coupes horizontales ou verticales — la grille des
    rectangles, chaque case pleine ou vide, intégrée exactement (le « Plat percé » du cahier) ;
  - « profilé entier » : les valeurs du catalogue (ses congés en 36 segments : écart attendu de l'ordre de 10⁻⁴).
La règle de l'historique (une pièce perd les outils venus après elle qui la visent) y est réécrite pour la grille.
Unités : mm, mm², mm⁴, mm³.
"""
import math
from typing import Dict, Optional, Sequence, Tuple

from acier.ecriture import exacte  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import section_document as SD
from . import section_profils as PR

GRANDEURS = ("A", "yG", "zG", "Iy", "Iz", "Iyz", "Wel_y_haut", "Wel_y_bas", "Wel_z_droite", "Wel_z_gauche")
SEUIL_FERMEE = 1e-9                      # une forme fermée tient à 10⁻⁹ du calcul exact
SEUIL_CATALOGUE = 5e-4                   # le catalogue discrétise ses congés (36 segments) et ses cercles
VOISINES = 1e-9                          # mm (rad pour les entailles) : deux bords aussi voisins sont le même


# ================================================================================================ les écarts
def _ecart(v, ref, echelle: float) -> Optional[float]:
    """L'écart relatif (une grandeur nulle par symétrie, comme I_yz ou y_G, se rapporte à l'échelle donnée)."""
    if v is None or ref is None:
        return None
    return abs(v - ref) / max(abs(ref), echelle)


def _ecarts(vals: Dict, exact: Dict) -> Dict:
    echelles = {"yG": exact["taille"], "zG": exact["taille"], "Iyz": max(abs(exact["Iy"]), abs(exact["Iz"]))}
    return {k: _ecart(vals.get(k), exact.get(k), echelles.get(k, 0.0) or 1e-300) for k in GRANDEURS}



# ================================================================================================ les cas reconnus
def _tenseur(A: float, c: Tuple[float, float], Iy: float, Iz: float, Iyz: float, p) -> Tuple:
    """Les intégrales (A, Qy, Qz, Jyy, Jzz, Jyz) à l'origine d'une forme d'aire A, de centre local c et d'inerties propres
    locales, placée par p (miroir, rotation, translation)."""
    Jyy, Jzz, Jyz = Iz, Iy, Iyz
    if p.miroir:
        Jyz = -Jyz
    ca, sa = math.cos(p.angle), math.sin(p.angle)
    gyy = ca * ca * Jyy + sa * sa * Jzz - 2.0 * sa * ca * Jyz
    gzz = sa * sa * Jyy + ca * ca * Jzz + 2.0 * sa * ca * Jyz
    gyz = sa * ca * (Jyy - Jzz) + (ca * ca - sa * sa) * Jyz
    gy, gz = p.point(c)
    return (A, A * gy, A * gz, gyy + A * gy * gy, gzz + A * gz * gz, gyz + A * gy * gz)


def _secteur(ri: float, re: float, p1: float, p2: float) -> Tuple:
    """Intégrales à son centre du secteur de couronne ri ≤ ρ ≤ re, p1 ≤ φ ≤ p2 (polaires)."""
    d2, d3, d4 = (re ** 2 - ri ** 2) / 2.0, (re ** 3 - ri ** 3) / 3.0, (re ** 4 - ri ** 4) / 4.0
    dp = p2 - p1
    s1, c1, s2, c2 = math.sin(p1), math.cos(p1), math.sin(p2), math.cos(p2)
    return (d2 * dp, d3 * (s2 - s1), d3 * (c1 - c2), d4 * (dp / 2.0 + (math.sin(2 * p2) - math.sin(2 * p1)) / 4.0),
            d4 * (dp / 2.0 - (math.sin(2 * p2) - math.sin(2 * p1)) / 4.0), d4 * (s2 * s2 - s1 * s1) / 2.0)


def _transport(m: Sequence[float], cy: float, cz: float) -> Tuple:
    A, Qy, Qz, Jyy, Jzz, Jyz = m
    return (A, Qy + cy * A, Qz + cz * A, Jyy + 2 * cy * Qy + cy * cy * A, Jzz + 2 * cz * Qz + cz * cz * A, Jyz + cy * Qz + cz * Qy + cy * cz * A)


def _resultat(tot: Sequence[float], ext: Sequence[float]) -> Dict:
    """Les grandeurs du contrôle depuis les intégrales à l'origine et la boîte (y_min, y_max, z_min, z_max)."""
    A, Qy, Qz, Jyy, Jzz, Jyz = tot
    yg, zg = Qy / A, Qz / A
    Iy, Iz, Iyz = Jzz - A * zg * zg, Jyy - A * yg * yg, Jyz - A * yg * zg
    return {"A": A, "yG": yg, "zG": zg, "Iy": Iy, "Iz": Iz, "Iyz": Iyz, "Wel_y_haut": Iy / (ext[3] - zg), "Wel_y_bas": Iy / (zg - ext[2]),
            "Wel_z_droite": Iz / (ext[1] - yg), "Wel_z_gauche": Iz / (yg - ext[0])}


def _pieces_simples(doc: Dict) -> Optional[Dict]:
    """Plats, ronds, tubes, sans outil, boîtes disjointes : Huygens-Steiner sur les formes fermées."""
    insts = SD.instances(doc)
    if not insts or any(i["role"] != "plein" or i["forme"].get("type") not in ("plat", "rect", "rond", "tube") for i in insts):
        return None
    tot = [0.0] * 6
    boites = []
    for i in insts:
        f, p = i["forme"], i["placement"]
        t = f["type"]
        if t in ("plat", "rect"):
            b, h = float(f["b"]), float(f["h"])
            m = _tenseur(b * h, (0.0, 0.0), b * h ** 3 / 12.0, h * b ** 3 / 12.0, 0.0, p)
            coins = [p.point((sy * b / 2.0, sz * h / 2.0)) for sy in (-1, 1) for sz in (-1, 1)]
            boites.append(("poly", coins))
        else:
            R = float(f["d"]) / 2.0
            r = R - float(f["t"]) if t == "tube" else 0.0
            if not 0.0 <= r < R:
                return None
            m = _tenseur(math.pi * (R * R - r * r), (0.0, 0.0), math.pi * (R ** 4 - r ** 4) / 4.0, math.pi * (R ** 4 - r ** 4) / 4.0, 0.0, p)
            boites.append(("cercle", p.point((0.0, 0.0)), R))
        tot = [x + y for x, y in zip(tot, m)]
    bx = []
    for b in boites:
        if b[0] == "poly":
            bx.append((min(q[0] for q in b[1]), max(q[0] for q in b[1]), min(q[1] for q in b[1]), max(q[1] for q in b[1]), b))
        else:
            bx.append((b[1][0] - b[2], b[1][0] + b[2], b[1][1] - b[2], b[1][1] + b[2], b))
    for i in range(len(bx)):
        for j in range(i + 1, len(bx)):
            if min(bx[i][1], bx[j][1]) - max(bx[i][0], bx[j][0]) > 1e-9 and min(bx[i][3], bx[j][3]) - max(bx[i][2], bx[j][2]) > 1e-9:
                return None
    ext = [min(b[0] for b in bx), max(b[1] for b in bx), min(b[2] for b in bx), max(b[3] for b in bx)]
    out = _resultat(tot, ext)                       # fibres exactes : coins des plats, points extrêmes des cercles
    out.update({"cas": "pieces_simples", "description": f"{len(insts)} pièce(s) simple(s) séparée(s) : formes fermées et Huygens-Steiner"})
    return out


def _ouvertures(intervalles: Sequence[Tuple[float, float]]) -> list:
    """Les ouvertures (départ, angle) d'entailles triées par leur départ : celles qui se touchent, à ``VOISINES`` près, n'en font qu'une."""
    out = []
    for a0, th in intervalles:
        if out and a0 - out[-1][0] - out[-1][1] <= VOISINES:
            out[-1] = (out[-1][0], a0 + th - out[-1][0])
        else:
            out.append((a0, th))
    if len(out) > 1 and out[0][0] + 2.0 * math.pi - out[-1][0] - out[-1][1] <= VOISINES:      # la dernière touche la première
        a0, th = out.pop()
        out[0] = (a0, th + out[0][1])
    return out


def _tube_entaille(doc: Dict) -> Optional[Dict]:
    """Un tube et des entailles à flancs radiaux qui ne se chevauchent pas : anneau moins secteurs de couronne."""
    objets = doc["objets"]
    pleins = [o for o in objets if o["role"] == "plein"]
    if len(pleins) != 1 or pleins[0].get("repeter"):
        return None
    tube = pleins[0]
    f = tube["forme"]
    if f.get("type") == "tube":
        R, r = float(f["d"]) / 2.0, float(f["d"]) / 2.0 - float(f["t"])
    elif f.get("type") == "profil" and PR.FORME_FAMILLE.get(PR.fiche(f.get("nom"))["famille"]) == "creux_rond":
        dims = PR.fiche(f["nom"])["dims"]
        R, r = float(dims["d"]) / 2.0, float(dims["d"]) / 2.0 - float(dims["t"])
    else:
        return None
    outils = [o for o in objets if o is not tube]
    if not outils:
        return None
    for o in outils:
        g = o["forme"]
        if (o["role"] != "trou" or g.get("type") != "entaille" or g.get("hote") != tube["id"] or g.get("flancs", "radiaux") != "radiaux"
                or (o.get("cibles") is not None and tube["id"] not in o["cibles"]) or objets.index(o) < objets.index(tube)):
            return None
    insts = SD.instances(doc)
    pt = next(i for i in insts if i["objet"] == tube["id"])["placement"]
    C = pt.point((0.0, 0.0))
    intervalles = []
    for i in insts:
        if i["objet"] == tube["id"]:
            continue
        g = i["forme"]
        p = i["placement"]
        c = p.point((0.0, 0.0))
        if math.hypot(c[0] - C[0], c[1] - C[1]) > 1e-9 * R:
            return None
        rayon = g.get("rayon", "ext")
        rho = {"ext": R, "moy": (R + r) / 2.0, "int": r}.get(rayon) if isinstance(rayon, str) else float(rayon)
        larg = float(g["largeur"])
        if g.get("mesure", "arc") == "arc":
            th = larg / rho
        else:
            if larg >= 2.0 * rho:
                return None
            th = 2.0 * math.asin(larg / (2.0 * rho))
        a = p.angle_polaire(math.radians(float(g.get("angle", 90.0))))
        intervalles.append(((a - th / 2.0) % (2.0 * math.pi), th))
    intervalles.sort()
    for k in range(len(intervalles)):
        a0, t0 = intervalles[k]
        a1 = intervalles[(k + 1) % len(intervalles)][0] + (2.0 * math.pi if k == len(intervalles) - 1 else 0.0)
        if a0 + t0 > a1 + 1e-12 or t0 >= 2.0 * math.pi:
            return None
    anneau = (math.pi * (R * R - r * r), 0.0, 0.0, math.pi * (R ** 4 - r ** 4) / 4.0, math.pi * (R ** 4 - r ** 4) / 4.0, 0.0)
    loc = list(anneau)
    for a0, th in intervalles:
        s = _secteur(r, R, a0, a0 + th)
        loc = [x - y for x, y in zip(loc, s)]
    tot = _transport(loc, C[0], C[1])
    # fibres : sur les arcs extérieurs qui restent ; une direction dans une entaille : le coin le plus avancé de ses bords, extérieur
    # (R·cos Δ) ou, au-delà d'un quart de tour, INTÉRIEUR (r·cos Δ, moins négatif) — (24/12/2026) l'intérieur était oublié, et
    # la note d'un tube ouvert d'un demi-tour ou plus disait « à signaler au bureau » d'un calcul juste. De même le bord commun de
    # deux entailles qui se touchent : ce n'est plus de la matière (``_ouvertures``)
    ext, ouvertures = [], _ouvertures(intervalles)
    for uy, uz, sg in ((1.0, 0.0, 1), (-1.0, 0.0, -1), (0.0, 1.0, 1), (0.0, -1.0, -1)):
        phi = math.atan2(uz, uy) % (2.0 * math.pi)
        dedans = any(((phi - a0) % (2.0 * math.pi)) < th for a0, th in ouvertures)
        if not dedans:
            best = R
        else:
            best = max(math.cos(b - phi) * x for a0, th in ouvertures for b in (a0, a0 + th) for x in (R, r))
        ext.append((C[0] if uy else C[1]) + sg * best)
    out = _resultat(tot, [ext[1], ext[0], ext[3], ext[2]])
    out.update({"cas": "tube_entaille", "description": f"anneau R = {exacte(R)}, r = {exacte(r)} mm moins {len(intervalles)} secteur(s) de couronne "
                                                       "(intégrales polaires)"})
    return out


def _lignes(valeurs) -> list:
    """Les lignes de la grille, triées ; deux lignes à ``VOISINES`` l'une de l'autre n'en font qu'une. (24/12/2026) Avant, un trou qui
    affleure la pièce laissait, à l'arrondi près, une case de 10⁻¹⁴ mm au bord enlevé : la fibre y restait, et la note disait
    « à signaler au bureau » d'un calcul juste."""
    out = []
    for v in sorted(valeurs):
        if not out or v - out[-1] > VOISINES:
            out.append(v)
    return out


def _rectangles_alignes(doc: Dict) -> Optional[Dict]:
    """Plats et trous rectangulaires à 0°/90°, coupes horizontales ou verticales : la grille exacte des rectangles."""
    insts = SD.instances(doc)
    if not insts or not any(i["role"] == "plein" for i in insts):
        return None
    regions = []
    ys, zs = set(), set()
    for i in insts:
        f, p = i["forme"], i["placement"]
        q = (math.degrees(p.angle) % 90.0)
        if min(q, 90.0 - q) > 1e-9:
            return None
        if f.get("type") in ("plat", "rect"):
            b, h = float(f["b"]), float(f["h"])
            c = [p.point((sy * b / 2.0, sz * h / 2.0)) for sy in (-1, 1) for sz in (-1, 1)]
            y0, y1, z0, z1 = min(x[0] for x in c), max(x[0] for x in c), min(x[1] for x in c), max(x[1] for x in c)
            regions.append(("rect", (y0, y1, z0, z1)))
            ys.update((y0, y1))
            zs.update((z0, z1))
        elif f.get("type") == "demi_plan" and i["role"] == "coupe":
            q0 = (float(f.get("point", (0.0, 0.0))[0]), float(f.get("point", (0.0, 0.0))[1]))
            a = math.radians(float(f.get("angle", 0.0)))
            sg = 1.0 if f.get("enleve", "gauche") == "gauche" else -1.0
            d = p.vecteur((sg * math.cos(a), sg * math.sin(a)))
            if p.miroir:
                d = (-d[0], -d[1])
            qq = p.point(q0)
            if abs(d[0]) > 1e-12 and abs(d[1]) > 1e-12:
                return None
            regions.append(("demi", qq, d))
            (ys if abs(d[1]) > abs(d[0]) else zs).add(qq[0] if abs(d[1]) > abs(d[0]) else qq[1])
        else:
            return None
    # la règle de l'historique, réécrite ici : une pièce perd les outils venus après elle qui la visent
    pieces = []
    for k, i in enumerate(insts):
        if i["role"] != "plein":
            continue
        outils = [j for j, t in enumerate(insts) if t["role"] != "plein" and t["rang"] > i["rang"]
                  and (t["cibles"] is None or i["objet"] in t["cibles"])]
        pieces.append((k, outils))

    def dedans(k, y, z):
        reg = regions[k]
        if reg[0] == "rect":
            y0, y1, z0, z1 = reg[1]
            return y0 < y < y1 and z0 < z < z1
        (qy, qz), (dy, dz) = reg[1], reg[2]
        return dy * (z - qz) - dz * (y - qy) > 0.0
    Y, Z = _lignes(ys), _lignes(zs)
    tot = [0.0] * 6
    ext = [math.inf, -math.inf, math.inf, -math.inf]
    for y0, y1 in zip(Y, Y[1:]):
        for z0, z1 in zip(Z, Z[1:]):
            ym, zm = 0.5 * (y0 + y1), 0.5 * (z0 + z1)
            if not any(dedans(k, ym, zm) and not any(dedans(t, ym, zm) for t in outils) for k, outils in pieces):
                continue
            dy, dz = y1 - y0, z1 - z0
            cel = (dy * dz, dz * (y1 * y1 - y0 * y0) / 2.0, dy * (z1 * z1 - z0 * z0) / 2.0, dz * (y1 ** 3 - y0 ** 3) / 3.0,
                   dy * (z1 ** 3 - z0 ** 3) / 3.0, (y1 * y1 - y0 * y0) * (z1 * z1 - z0 * z0) / 4.0)
            tot = [x + c for x, c in zip(tot, cel)]
            ext = [min(ext[0], y0), max(ext[1], y1), min(ext[2], z0), max(ext[3], z1)]
    if not tot[0] > 0.0:
        return None
    out = _resultat(tot, ext)
    out.update({"cas": "rectangles_alignes", "description": f"grille exacte de {len(Y) - 1} × {len(Z) - 1} cases (rectangles alignés)"})
    return out


def _profil_entier(doc: Dict) -> Optional[Dict]:
    """Un profilé du catalogue seul et entier, tourné d'un multiple de 90° : les valeurs du catalogue."""
    insts = SD.instances(doc)
    if len(insts) != 1 or insts[0]["forme"].get("type") != "profil":
        return None
    i = insts[0]
    fi = PR.fiche(i["forme"]["nom"])
    p = i["placement"]
    q = math.degrees(p.angle) % 180.0
    if min(q, 180.0 - q) < 1e-9:
        tourne = False
    elif abs(q - 90.0) < 1e-9:
        tourne = True
    else:
        return None
    forme = PR.FORME_FAMILLE.get(fi["famille"])
    d = fi["dims"]
    centre = {"U": (float(d["b"]) / 2.0, 0.0), "U_conique": (float(d["b"]) / 2.0, 0.0),
              "L": (float(d["b"]) / 2.0, float(d["h"]) / 2.0)}.get(forme, (0.0, 0.0))
    Iy, Iz = fi["Iy"] * 1e4, fi["Iz"] * 1e4
    wy, wz = fi.get("Wel_y"), fi.get("Wel_z")
    if forme == "L" and float(d["r2"]) > float(d["t"]):
        # (24/12/2026) une cornière où r2 > t (rdm/section_profils._corniere_mince) : l'arrondi atteint la face extérieure à
        # r2 − √(r2² − (r2 − t)²) du bout de l'aile, 0,02 à 0,04 mm ; le catalogue compte l'aile entière
        moins = float(d["r2"]) - math.sqrt(float(d["r2"]) ** 2 - (float(d["r2"]) - float(d["t"])) ** 2)
        centre = (centre[0] - moins / 2.0, centre[1] - moins / 2.0)
        wy, wz = Iy / (float(d["h"]) - moins - fi["zc"]) / 1e3, Iz / (float(d["b"]) - moins - fi["yc"]) / 1e3
    g = p.point((fi["yc"] - centre[0], fi["zc"] - centre[1]))
    if tourne:
        Iy, Iz, wy, wz = Iz, Iy, wz, wy
    out = {"A": fi["A"] * 100.0, "yG": g[0], "zG": g[1], "Iy": Iy, "Iz": Iz,
           "cas": "profil_entier", "description": f"valeurs du catalogue ({fi['nom']}, congés en 36 segments)"}
    if wy is not None:
        out["Wel_y_min"] = wy * 1e3                     # le catalogue donne le module MINIMAL des deux côtés
    if wz is not None:
        out["Wel_z_min"] = wz * 1e3
    return out


def forme_fermee(document: Dict, exact: Dict) -> Optional[Dict]:
    """La forme fermée du cas reconnu (voir l'en-tête) et ses écarts au calcul exact ; None si aucun cas ne l'est."""
    try:
        doc, _ = SD.lire(document)
    except SD.ErreurDocument:
        return None
    for f in (_tube_entaille, _rectangles_alignes, _pieces_simples, _profil_entier):
        try:
            v = f(doc)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, PR.ErreurProfil):
            v = None
        if v is None:
            continue
        v["ecarts"] = {k: e for k, e in _ecarts(v, exact).items() if k in v}
        if "Wel_y_min" in v:
            v["ecarts"]["Wel_y_min"] = _ecart(v["Wel_y_min"], min(exact["Wel_y_haut"], exact["Wel_y_bas"]), 1e-300)
        if "Wel_z_min" in v:
            v["ecarts"]["Wel_z_min"] = _ecart(v["Wel_z_min"], min(exact["Wel_z_droite"], exact["Wel_z_gauche"]), 1e-300)
        v["ecart_max"] = max(e for e in v["ecarts"].values() if e is not None)
        v["seuil"] = SEUIL_CATALOGUE if v["cas"] == "profil_entier" else SEUIL_FERMEE
        v["tenu"] = v["ecart_max"] <= v["seuil"]
        return v
    return None
