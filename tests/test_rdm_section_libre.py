# -*- coding: utf-8 -*-
"""Le NOYAU EXACT de la section quelconque (refonte, partie 1) : géométrie plane (rdm/geometrie_plane.py), intersections
(rdm/geometrie_intersections.py), frontière exacte (rdm/geometrie_frontiere.py), formes et profilés en arcs exacts
(rdm/section_formes.py, rdm/section_profils.py), document v2 (rdm/section_document.py), caractéristiques, fibres,
modules élastiques et plastiques (rdm/section_caracteristiques.py, rdm/section_plastique.py, rdm/section_libre.py).

    /usr/bin/python3.12 tests/test_rdm_section_libre.py

Chaque ORACLE est écrit ICI, sans le moteur : formes fermées (rectangles, secteurs de couronne, anneaux, segments de
disque, intégrales polaires) ou polygone fin découpé par une routine du test, extrapolé (Richardson). Exactitude visée :
10⁻⁹ relatif sur les cas analytiques (le cahier tolère 0,1 %). Puis les mutations (une zone commune comptée deux fois, un
trou retiré deux fois, une fibre enlevée gardée, un arc discrétisé) : chacune doit faire rougir un contrôle.
"""
import math
import os
import subprocess
import sys
import time

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from rdm import geometrie_frontiere as GF  # noqa: E402
from rdm import geometrie_intersections as GI  # noqa: E402
from rdm import geometrie_plane as GP  # noqa: E402
from rdm import section_caracteristiques as SC  # noqa: E402
from rdm import section_document as SD  # noqa: E402
from rdm import section_formes as SF  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_profils as PR  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def pres(a, b, rel=1e-9, absolu=0.0):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


def doc(*objets, **cles):
    d = {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": list(objets)}
    d.update(cles)
    return d


def plein(i, forme, **k):
    return dict({"id": i, "role": "plein", "forme": forme}, **k)


def trou(i, forme, **k):
    return dict({"id": i, "role": "trou", "forme": forme}, **k)


# ------------------------------------------------------------------ oracles du test (aucun import du moteur)
def green(pts):
    """A, Sy, Sz, Jyy, Jzz, Jyz d'un polygone (formule de Green écrite ici)."""
    A = Sy = Sz = Jyy = Jzz = Jyz = 0.0
    for i in range(len(pts)):
        y1, z1 = pts[i]
        y2, z2 = pts[(i + 1) % len(pts)]
        c = y1 * z2 - y2 * z1
        A += c
        Sy += (y1 + y2) * c
        Sz += (z1 + z2) * c
        Jyy += (y1 * y1 + y1 * y2 + y2 * y2) * c
        Jzz += (z1 * z1 + z1 * z2 + z2 * z2) * c
        Jyz += (2 * y1 * z1 + y1 * z2 + y2 * z1 + 2 * y2 * z2) * c
    return [A / 2, Sy / 6, Sz / 6, Jyy / 12, Jzz / 12, Jyz / 24]


def centrees(m):
    """(A, yG, zG, Iy, Iz, Iyz) depuis des intégrales à l'origine."""
    A, Sy, Sz, Jyy, Jzz, Jyz = m
    yG, zG = Sy / A, Sz / A
    return A, yG, zG, Jzz - A * zG * zG, Jyy - A * yG * yG, Jyz - A * yG * zG


def secteur(r_int, r_ext, p1, p2, cy=0.0, cz=0.0):
    """Secteur de couronne EXACT (polaires) : intégrales à l'origine."""
    d2, d3, d4 = (r_ext ** 2 - r_int ** 2) / 2, (r_ext ** 3 - r_int ** 3) / 3, (r_ext ** 4 - r_int ** 4) / 4
    dp = p2 - p1
    s1, c1, s2, c2 = math.sin(p1), math.cos(p1), math.sin(p2), math.cos(p2)
    A, qy, qz = d2 * dp, d3 * (s2 - s1), d3 * (c1 - c2)
    iyy = d4 * (dp / 2 + (math.sin(2 * p2) - math.sin(2 * p1)) / 4)
    izz = d4 * (dp / 2 - (math.sin(2 * p2) - math.sin(2 * p1)) / 4)
    iyz = d4 * (s2 ** 2 - s1 ** 2) / 2
    return [A, qy + cy * A, qz + cz * A, iyy + 2 * cy * qy + cy * cy * A, izz + 2 * cz * qz + cz * cz * A, iyz + cy * qz + cz * qy + cy * cz * A]


def somme(*ms, signes=None):
    out = [0.0] * 6
    for k, m in enumerate(ms):
        s = 1.0 if signes is None else signes[k]
        for j in range(6):
            out[j] += s * m[j]
    return out


def decoupe(pts, q, d):
    """Sutherland-Hodgman écrit ici : la partie du polygone à DROITE de la droite (q, d) (cross(d, p − q) ≤ 0)."""
    out = []
    n = len(pts)
    f = [-(d[0] * (p[1] - q[1]) - d[1] * (p[0] - q[0])) for p in pts]
    for i in range(n):
        p, r = pts[i], pts[(i + 1) % n]
        if f[i] >= 0:
            out.append(p)
        if (f[i] >= 0) != (f[(i + 1) % n] >= 0):
            t = f[i] / (f[i] - f[(i + 1) % n])
            out.append((p[0] + t * (r[0] - p[0]), p[1] + t * (r[1] - p[1])))
    return out


def hea_polygone(h, b, tw, tf, r, n):
    """Un I à congés, centré, en polygone INSCRIT (n segments par congé), construit ici sans le moteur."""
    pts = []

    def conge(cy, cz, a0, a1):
        for k in range(n + 1):
            a = a0 + (a1 - a0) * k / n
            pts.append((cy + r * math.cos(a), cz + r * math.sin(a)))
    zi = h / 2 - tf                                             # face intérieure des semelles
    pts += [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -zi)]
    conge(tw / 2 + r, -zi + r, -math.pi / 2, -math.pi)          # bas droite (congé rentrant : l'angle décroît)
    conge(tw / 2 + r, zi - r, math.pi, math.pi / 2)             # haut droite
    pts += [(b / 2, zi), (b / 2, h / 2), (-b / 2, h / 2), (-b / 2, zi)]
    conge(-tw / 2 - r, zi - r, math.pi / 2, 0.0)                # haut gauche
    conge(-tw / 2 - r, -zi + r, 0.0, -math.pi / 2)              # bas gauche
    pts.append((-b / 2, -zi))
    return pts


# ================================================================================================ 1 · primitives et intégrales
print("=== 1 · Primitives, placements, intégrales exactes")
rect = SF.rectangle(200.0, 10.0)
A, yG, zG, Iy, Iz, Iyz = centrees(GP.integrales(rect))
chk("rectangle 200 × 10 en quatre segments : A = b·h, I_y = b·h³/12, I_z = h·b³/12, I_yz = 0",
    pres(A, 2000.0) and pres(Iy, 200 * 1000 / 12) and pres(Iz, 10 * 200 ** 3 / 12) and abs(Iyz) < 1e-6)
cer = GP.cercle((30.0, -40.0), 25.0, 1)
A, yG, zG, Iy, Iz, Iyz = centrees(GP.integrales(cer, (30.0, -40.0)))
chk("cercle de rayon 25 en deux demi-arcs EXACTS : A = π·r², I = π·r⁴/4, centre exact (aucune discrétisation)",
    pres(A, math.pi * 625) and pres(Iy, math.pi * 25 ** 4 / 4, 1e-12) and pres(Iz, Iy, 1e-12) and abs(yG) < 1e-12 and abs(Iyz) < 1e-6, (A, Iy))
ok = True
for (cy, cz, r, t0, dt) in ((12.0, -7.0, 40.0, 0.3, 1.1), (-80.0, 55.0, 13.0, -2.0, 3.0), (5.0, 5.0, 100.0, 2.5, -4.0), (0.0, 0.0, 7.0, 6.0, 0.2)):
    arc = GP.Arc((cy, cz), r, t0, dt)
    boucle = [arc, GP.Segment(arc.b, (cy, cz)), GP.Segment((cy, cz), arc.a)]
    ref = secteur(0.0, r, t0, t0 + dt, cy, cz)
    for o in ((0.0, 0.0), (40.0, -3.0)):
        m = GP.integrales(boucle, o)
        mo = secteur(0.0, r, t0, t0 + dt, cy - o[0], cz - o[1])
        ok &= all(pres(x, y, 1e-12, 1e-9 * r ** 4) for x, y in zip(m, mo))
    ok &= all(pres(x, y, 1e-12, 1e-9 * r ** 4) for x, y in zip(GP.integrales(boucle), ref))
chk("secteur (arc + deux rayons) quelconque, balayage positif ou négatif, à toute origine : les six intégrales = les polaires exactes à 10⁻¹²", ok)
demi = SF.contour_bulges([(-50.0, 0.0), (50.0, 0.0)], [0.0, 1.0])
A, yG, zG, Iy, Iz, Iyz = centrees(GP.integrales(demi))
chk("contour à « bulge » 1 (demi-disque Ø 100) : A = π·r²/2, z_G = 4r/3π, I_y = (π/8 − 8/9π)·r⁴",
    pres(A, math.pi * 1250) and pres(zG, 200 / (3 * math.pi)) and pres(Iy, (math.pi / 8 - 8 / (9 * math.pi)) * 50 ** 4), (A, zG, Iy))
e = GP.arc_par_bulge((1.0, 0.0), (0.0, 1.0), math.tan(math.pi / 8))
chk("bulge tan(θ/4) d'un quart de cercle CCW de (1 ; 0) à (0 ; 1) : centre (0 ; 0), rayon 1, θ = +90°",
    pres(e.r, 1.0, 1e-12) and abs(e.c[0]) < 1e-12 and abs(e.c[1]) < 1e-12 and pres(e.dt, math.pi / 2, 1e-12) and pres(GP.bulge(e), math.tan(math.pi / 8), 1e-12))
P = GP.Placement(10.0, -4.0, 0.7, True)
Q = GP.Placement(-3.0, 8.0, -1.9, False)
pt = (3.0, 5.0)
chk("placements : composition (Q après P), réciproque, symétrie d'axe (involution, point de l'axe fixe)",
    all(abs(a - b) < 1e-12 for a, b in zip(Q.apres(P).point(pt), Q.point(P.point(pt))))
    and all(abs(a - b) < 1e-12 for a, b in zip(P.inverse().point(P.point(pt)), pt))
    and all(abs(a - b) < 1e-12 for a, b in zip(GP.Placement.symetrie_axe((2.0, 1.0), 0.4).point(GP.Placement.symetrie_axe((2.0, 1.0), 0.4).point(pt)), pt))
    and all(abs(a - b) < 1e-12 for a, b in zip(GP.Placement.symetrie_axe((2.0, 1.0), 0.4).point((2.0 + 3 * math.cos(0.4), 1.0 + 3 * math.sin(0.4))),
                                                (2.0 + 3 * math.cos(0.4), 1.0 + 3 * math.sin(0.4)))))
arc = GP.Arc((3.0, 4.0), 10.0, 0.2, 1.3)
ok = True
for P_ in (P, Q):
    a2 = arc.placer(P_)
    ok &= all(abs(x - y) < 1e-12 for s_ in (0.0, 0.37, 1.0) for x, y in zip(a2.point(s_), P_.point(arc.point(s_)))) and pres(a2.r, 10.0)
chk("un arc placé (rotation, miroir) passe par les images de ses points", ok)

# ================================================================================================ 2 · intersections
print("\n=== 2 · Intersections")
S_, A_ = GP.Segment, GP.Arc
r = GI.intersections(S_((0, 0), (10, 0)), S_((5, -5), (5, 5)), 1e-9)
chk("segment × segment, croisement : un point (5 ; 0), positions 0,5 et 0,5", len(r) == 1 and pres(r[0][0], 0.5) and pres(r[0][1], 0.5), r)
r = GI.intersections(S_((0, 0), (10, 0)), S_((4, 0), (20, 0)), 1e-9)
chk("segments colinéaires qui se chevauchent : les deux bouts de la partie commune (4 et 10)",
    sorted(round(p[2][0], 9) for p in r) == [4.0, 10.0], r)
r = GI.intersections(S_((0, 0), (10, 0)), S_((3, 0), (3, 7)), 1e-9)
chk("contact en T (extrémité posée sur l'autre segment) : un point, position 0,3", len(r) >= 1 and all(pres(p[0], 0.3) for p in r), r)
r = GI.intersections(S_((-20, 3), (20, 3)), A_((0, 0), 5.0, 0.0, math.pi), 1e-9)
chk("segment × demi-cercle : deux points (±4 ; 3)", sorted(round(p[2][0], 9) for p in r) == [-4.0, 4.0], r)
r = GI.intersections(S_((-20, 5), (20, 5)), A_((0, 0), 5.0, 0.0, math.pi), 1e-9)
chk("segment TANGENT à un arc : un seul point (0 ; 5)", len(r) == 1 and abs(r[0][2][0]) < 1e-9 and pres(r[0][2][1], 5.0), r)
r = GI.intersections(A_((0, 0), 5.0, -math.pi / 2, math.pi), A_((6, 0), 5.0, math.pi / 2, math.pi), 1e-9)
chk("arc × arc : deux points (3 ; ±4)", sorted((round(p[2][0], 9), round(p[2][1], 9)) for p in r) == [(3.0, -4.0), (3.0, 4.0)], r)
r = GI.intersections(A_((0, 0), 5.0, -1.0, 2.0), A_((10, 0), 5.0, 2.0, 2.5), 1e-9)
chk("arcs tangents extérieurement : un point (5 ; 0)", len(r) == 1 and pres(r[0][2][0], 5.0) and abs(r[0][2][1]) < 1e-9, r)
r = GI.intersections(A_((0, 0), 10.0, -1.0, 2.0), A_((5, 0), 5.0, -1.5, 3.0), 1e-9)
chk("arcs tangents intérieurement : un point (10 ; 0)", len(r) == 1 and pres(r[0][2][0], 10.0) and abs(r[0][2][1]) < 1e-9, r)
r = GI.intersections(A_((0, 0), 10.0, 0.0, 2.0), A_((0, 0), 10.0, 1.0, 2.0), 1e-9)
chk("arcs co-circulaires qui se chevauchent : les deux bouts de la partie commune (angles 1 et 2 rad)",
    sorted(round(math.atan2(p[2][1], p[2][0]), 9) for p in r) == [1.0, 2.0], r)

# ================================================================================================ 3 · la frontière
print("\n=== 3 · Évaluation de la frontière (union, soustraction, coupe)")
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50])))
chk("deux pleins 100 × 100 décalés de (50 ; 50) : la zone commune compte UNE fois — A = 175,00 cm² (l'ancien moteur : 200)",
    pres(r["A"], 17500.0) and len(r["frontiere"]["boucles"]) == 1, r["A"])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 200, "h": 100}), trou(2, {"type": "rect", "b": 40, "h": 40}),
                    trou(3, {"type": "rect", "b": 40, "h": 40}, pos=[20, 0])))
chk("deux trous 40 × 40 décalés de 20 dans un plat 200 × 100 : enlevés UNE fois — A = 176,00 cm² (l'ancien moteur : 168)", pres(r["A"], 17600.0), r["A"])
r = SL.calculer(doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 40})))
chk("îlot Ø 40 dans le vide d'un tube Ø 100 × 10 : A = π/4·(100² − 80² + 40²), aucune alerte, deux morceaux de matière",
    pres(r["A"], math.pi / 4 * (100 ** 2 - 80 ** 2 + 40 ** 2)) and not r["signalements"] and len(r["frontiere"]["composantes"]) == 2,
    (r["A"], r["signalements"]))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 20}), trou(2, {"type": "rond", "d": 20})))
chk("trou TANGENT aux deux bords (rond Ø 20 dans un plat 100 × 20) : A = 2 000 − 100π, deux morceaux qui se touchent, boucles fermées",
    pres(r["A"], 2000 - 100 * math.pi) and len(r["frontiere"]["composantes"]) == 2 and not any(b["ouverte"] for b in r["frontiere"]["boucles"]),
    r["frontiere"]["composantes"])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 40}), trou(2, {"type": "rond", "d": 20}, pos=[0, 10])))
chk("trou tangent intérieurement au bord haut : A = 4 000 − 100π, fibre haute à z = 20", pres(r["A"], 4000 - 100 * math.pi) and pres(r["fibres"]["haut"]["point"][1], 20.0))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 10}), plein(2, {"type": "plat", "b": 100, "h": 10}, pos=[100, 0])))
chk("deux plats bord à bord : l'arête commune disparaît (une boucle de QUATRE côtés après refonte), A = 2 000",
    pres(r["A"], 2000.0) and len(r["frontiere"]["boucles"]) == 1 and len(r["frontiere"]["boucles"][0]["aretes"]) == 4, r["frontiere"]["boucles"])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [-50, -50], "angle": 45, "enleve": "gauche"}}))
chk("coupe par la diagonale (la droite passe par deux sommets) : un triangle, A = 5 000, z_G = −50/3",
    pres(r["A"], 5000.0) and pres(r["zG"], -50 / 3) and pres(r["yG"], 50 / 3), (r["A"], r["yG"], r["zG"]))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rect", "b": 300, "h": 300})))
chk("suppression totale : section vide REFUSÉE (ok = False, signalement « section_vide »)",
    r["ok"] is False and any(s["code"] == "section_vide" for s in r["signalements"]), r["signalements"])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rond", "d": 20}, pos=[300, 0])))
chk("outil hors de la matière : rien n'est enlevé (A = 10 000)", pres(r["A"], 10000.0))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rond", "d": 30}), trou(3, {"type": "rond", "d": 30})))
chk("deux trous confondus : enlevés une fois", pres(r["A"], 10000 - math.pi * 225))
r = SL.calculer(doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 40}), trou(3, {"type": "rect", "b": 200, "h": 10}, cibles=[1])))
def bande(rho, hh=5.0):
    """L'aire du disque de rayon rho comprise dans la bande |z| ≤ hh : 2·hh·√(ρ² − hh²) + 2·ρ²·asin(hh/ρ)."""
    return 2 * hh * math.sqrt(rho * rho - hh * hh) + 2 * rho * rho * math.asin(hh / rho)


fente = bande(50.0) - bande(40.0)
chk("trou ciblant le seul tube : l'îlot n'est pas percé (A = tube − fente dans la paroi + îlot entier)",
    r["ok"] and pres(r["A"], math.pi / 4 * (100 ** 2 - 80 ** 2 + 40 ** 2) - fente, 1e-9), (r["A"], math.pi / 4 * (100 ** 2 - 80 ** 2 + 40 ** 2) - fente))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rond", "d": 30}, cibles=[]), trou(3, {"type": "rond", "d": 10}, cibles=[9])))
chk("trou à cibles vides : n'enlève rien ; cible inconnue : signalée « cible_absente »",
    pres(r["A"], 10000.0) and any(s["code"] == "cible_absente" and s["objet"] == 3 for s in r["signalements"]), r["signalements"])
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rond", "d": 30}), plein(3, {"type": "rond", "d": 10})))
chk("une pièce posée APRÈS un trou n'est pas percée par lui (historique) : A = 10 000 − π·15² + π·5²", pres(r["A"], 10000 - math.pi * 225 + math.pi * 25))

# ================================================================================================ 4 · formes
print("\n=== 4 · Formes du document")
R0, r0 = 60.0, 50.0
r = SL.calculer(doc(plein(1, {"type": "secteur", "r_int": 40, "r_ext": 50, "angle": 0, "ouverture": 60})))
m = centrees(secteur(40, 50, -math.pi / 6, math.pi / 6))
chk("secteur de couronne À CHEVAL sur 0° : A, y_G, I_y, I_z exacts ; fibre droite au point de l'arc à 0° (50 ; 0)",
    pres(r["A"], m[0]) and pres(r["yG"], m[1]) and pres(r["Iy"], m[3]) and pres(r["Iz"], m[4]) and pres(r["fibres"]["droite"]["point"][0], 50.0)
    and abs(r["fibres"]["droite"]["point"][1]) < 1e-12, (r["A"], m[0]))
r = SL.calculer(doc(plein(1, {"type": "secteur", "r_ext": 30, "angle": 90, "ouverture": 90, "centre": [10, 0]})))
m = centrees(secteur(0, 30, math.pi / 4, 3 * math.pi / 4, 10.0, 0.0))
chk("secteur de disque (r_int = 0) décentré : A, G, I exacts", pres(r["A"], m[0]) and pres(r["yG"], m[1]) and pres(r["zG"], m[2]) and pres(r["Iy"], m[3]))
b_, h_, t_, re_ = 200.0, 100.0, 8.0, 16.0
r = SL.calculer(doc(plein(1, {"type": "tube_rect", "b": b_, "h": h_, "t": t_, "r_ext": re_})))
ri_ = re_ - t_
chk("tube rectangulaire à coins en arcs : A = b·h − (4 − π)·r_ext² − [(b − 2t)(h − 2t) − (4 − π)·r_int²]",
    pres(r["A"], b_ * h_ - (4 - math.pi) * re_ ** 2 - ((b_ - 2 * t_) * (h_ - 2 * t_) - (4 - math.pi) * ri_ ** 2)), r["A"])
r = SL.calculer(doc(plein(1, {"type": "tube", "d": 100, "t": 50})))
chk("tube d'épaisseur impossible (t ≥ d/2) : objet écarté, signalement « forme_invalide » avec sa zone",
    r["ok"] is False and any(s["code"] == "forme_invalide" and s["objet"] == 1 and s["zone"] for s in r["signalements"]), r["signalements"])
r = SL.calculer(doc(plein(1, {"type": "contour", "sommets": [[0, 0], [100, 0], [0, 100], [100, 100]]})))
chk("contour qui se RECOUPE (nœud papillon) : refusé, signalé avec le point de croisement (50 ; 50)",
    r["ok"] is False and any(s["code"] == "forme_invalide" and "recoupe" in s["message"] and s["zone"] and pres(s["zone"][0], 50.0) for s in r["signalements"]),
    r["signalements"])
pts = [[0, 0], [100, 0], [100, 60], [0, 60]]
r = SL.calculer(doc(plein(1, {"type": "contour", "sommets": pts, "bulges": [0, 0, 1, 0]})))
chk("contour libre avec un arc (rectangle 100 × 60 coiffé d'un demi-disque Ø 100 par « bulge » 1) : A = 6 000 + π·50²/2 ; fibre haute 110",
    pres(r["A"], 6000 + math.pi * 1250) and pres(r["fibres"]["haut"]["point"][1], 110.0) and pres(r["fibres"]["haut"]["point"][0], 50.0), r["fibres"]["haut"])
r = SL.calculer(doc(plein(1, {"type": "contour", "sommets": list(reversed(pts)), "bulges": [-1, 0, 0, 0]})))
chk("le même contour donné dans le sens horaire : remis matière à gauche, mêmes A et fibre", pres(r["A"], 6000 + math.pi * 1250)
    and pres(r["fibres"]["haut"]["point"][1], 110.0))
r = SL.calculer(doc(plein(1, {"type": "profil", "famille": "HEA", "nom": "HEA 200"})))
HEA = (190.0, 200.0, 6.5, 10.0, 18.0)                          # HEA 200 : h, b, tw, tf, r (catalogue)
h, b, tw, tf, rr = HEA
chk("HEA 200 en ARCS EXACTS : A = 2·b·tf + (h − 2tf)·tw + (4 − π)·r² au bit près ; une boucle de 16 arêtes (12 droites, 4 congés)",
    pres(r["A"], 2 * b * tf + (h - 2 * tf) * tw + (4 - math.pi) * rr * rr, 1e-13) and len(r["frontiere"]["boucles"][0]["aretes"]) == 16, r["A"])
po = [green(hea_polygone(*HEA, n)) for n in (400, 800)]
ex = [(4 * y - x) / 3 for x, y in zip(*po)]                                       # Richardson : erreur en n⁻²
A_, yG_, zG_, Iy_, Iz_, _ = centrees(ex)
chk("HEA 200 : I_y, I_z = polygone fin écrit ici, extrapolé (Richardson) à 10⁻¹⁰", pres(r["Iy"], Iy_, 1e-10) and pres(r["Iz"], Iz_, 1e-10), (r["Iy"], Iy_))
from acier.profiles import catalogue as KA  # noqa: E402  (numpy : le test seulement)
from acier.profiles import familles as FA  # noqa: E402
from acier.profiles import geometrie as GE  # noqa: E402

chk("copie tenue : la forme de chaque famille, la norme des creux, les pentes des IPN et UPN, la masse volumique par défaut = "
    "acier/profiles (familles.py, geometrie.py)",
    all(FA.FAMILLES[f]["forme"] == PR.FORME_FAMILLE[f] for f in PR.FORME_FAMILLE)
    and all(FA.FAMILLES[f].get("norme_creux") == PR.NORME_CREUX[f] for f in PR.NORME_CREUX)
    and set(f for f, _ in KA.familles_presentes()) <= set(PR.FORME_FAMILLE)
    and (GE.PENTE_IPN, GE.PENTE_UPN, GE.PENTE_UPN_GRAND) == (PR.PENTE_IPN, PR.PENTE_UPN, PR.PENTE_UPN_GRAND)
    and all(GE.rayons_creux(t, n) == PR.rayons_creux(t, n) for t in (2.0, 6.0, 6.5, 10.0, 12.5) for n in ("EN 10210", "EN 10219"))
    and SD.RHO_DEFAUT == GE.RHO_ACIER)


def _distance(p, aretes):
    best = math.inf
    for e in aretes:
        if e.est_arc:
            t = math.atan2(p[1] - e.c[1], p[0] - e.c[0])
            d = abs(math.hypot(p[0] - e.c[0], p[1] - e.c[1]) - e.r) if e.contient_angle(t, 1e-9) is not None else min(
                math.hypot(p[0] - e.a[0], p[1] - e.a[1]), math.hypot(p[0] - e.b[0], p[1] - e.b[1]))
        else:
            q = e.point(min(max(e.parametre(p), 0.0), 1.0))
            d = math.hypot(p[0] - q[0], p[1] - q[1])
        best = min(best, d)
    return best


# (24/12/2026) QUATRE CORNIÈRES où l'arrondi du bout, r2, dépasse l'épaisseur t (L 45×45×3, 65×65×4, 75×75×4, 90×90×5). Le contour nominal
# s'y recoupe : l'arc traverse la face extérieure à e = r2 − √(r2² − (r2 − t)²) du bout de l'aile, puis revient par une boucle de
# r2 − t = 0,5 mm hors de la cornière. Le contour de l'éditeur s'arrête à cette face. À la main, L 45×45×3 (r2 = 3,5) :
#   e = 3,5 − √(12,25 − 0,25) = 0,0359 mm ; boîte 45 − 0,0359 = 44,964 mm (la boucle : 45,5) ;
#   W du côté du talon = I_y/z_c = 4,9258/1,18392 = 4,161 cm³ (la boucle, 0,5 mm plus loin : 3,992, 4 % trop petit).
def bout_d_aile(d):
    """Ce qui manque au bout de l'aile (mm) quand r2 > t ; 0 sinon."""
    r2_, t_ = d.get("r2", 0.0), d.get("t", 0.0)
    return r2_ - math.sqrt(r2_ * r2_ - (r2_ - t_) ** 2) if r2_ > t_ > 0 else 0.0


pire, n_pr, boucles = (0.0, ""), 0, {}
for p in KA.profils():
    if FA.FAMILLES[p["famille"]]["forme"] == "creux_rond":
        continue
    exact = PR.contours_famille(p["famille"], {k: float(v) for k, v in p["dims"].items()})
    moins = bout_d_aile(p["dims"]) if FA.FAMILLES[p["famille"]]["forme"] == "L" else 0.0
    for ring, cont in zip(FA.contours(p["famille"], p["dims"]), exact):
        for q in ring:
            if moins and (min(q[0], q[1]) < 1e-9 and max(q[0], q[1]) > p["dims"]["h"] - moins):      # (la boucle du polygone nominal)
                boucles[p["nom"]] = boucles.get(p["nom"], 0) + 1
                continue
            dq = _distance((float(q[0]), float(q[1])), cont)
            if dq > pire[0]:
                pire = (dq, p["nom"])
    n_pr += 1
chk(f"copie tenue : chaque point des polygones du catalogue ({n_pr} profilés ouverts et creux rectangulaires) est SUR le contour exact "
    f"(pire écart {pire[0]:.1e} mm) — sauf la boucle des quatre cornières où r2 > t", pire[0] < 1e-9 and n_pr > 1000
    and sorted(boucles) == ["L 45x45x3", "L 65x65x4", "L 75x75x4", "L 90x90x5"], (pire, boucles))
faux = []
for nom in sorted(boucles):
    p, rp = PR.fiche(nom), SL.calculer(doc(plein(1, {"type": "profil", "nom": nom})), controle=True)
    tourne = SL.calculer(doc(plein(1, {"type": "profil", "nom": nom}, rot=90)), controle=True)
    large = rp["boite"][1] - rp["boite"][0]
    if not (abs(large - (p["dims"]["b"] - bout_d_aile(p["dims"]))) < 1e-9 and abs(rp["yG"] - rp["boite"][0] - p["yc"]) < 2e-3 and pres(rp["A"], p["A"] * 100, 1e-4)
            and pres(rp["Wel_y_bas"], p["Iy"] * 1e4 / p["zc"], 3e-4) and pres(rp["Wel_y"], p["Wel_y"] * 1e3, 1.5e-3) and rp["controle"]["tenu"] and tourne["controle"]["tenu"]):
        faux.append((nom, large, rp["A"], rp["Wel_y_bas"], rp["Wel_y"], rp["controle"]["forme_fermee"]))
chk("les quatre cornières où r2 > t : la boîte s'arrête au bout de l'aile (44,964 mm pour 45×45×3, avant 45,5), G, A et le module du talon "
    "(4,161 cm³, avant 3,992) sont ceux du catalogue, et le contrôle de la note TIENT", not faux, faux)
pire = {}
for nom in list(PR._catalogue())[::9]:
    rp = SL.calculer(doc(plein(1, {"type": "profil", "nom": nom})))
    p = PR.fiche(nom)
    for k, v, f in (("A", rp["A"], 100), ("Iy", rp["Iy"], 1e4), ("Iz", rp["Iz"], 1e4), ("Wel_y", rp["Wel_y"], 1e3), ("Wpl_y", rp["Wpl_y"], 1e3), ("Wpl_z", rp["Wpl_z"], 1e3)):
        if p.get(k):
            pire[k] = max(pire.get(k, 0.0), abs(v / f / p[k] - 1))
chk(f"un profilé sur neuf du catalogue : A, I, W_el, W_pl à 3·10⁻⁴ près du catalogue (ses congés en 36 segments ; pire {max(pire.values()):.1e})",
    max(pire.values()) < 3e-4, pire)
rp = SL.calculer(doc(plein(1, {"type": "profil", "nom": "CHS 114.3x5"})))
chk("CHS du catalogue en cercles exacts : A = π·(R² − r²) (le catalogue : polygone « à aire égale », même A à 10⁻⁵)",
    pres(rp["A"], math.pi * (57.15 ** 2 - 52.15 ** 2), 1e-13) and abs(rp["A"] / 100 / PR.fiche("CHS 114.3x5")["A"] - 1) < 1e-5)

# ================================================================================================ 5 · le document
print("\n=== 5 · Document : placements, répétitions, opérations de l'éditeur")
d0 = doc(plein(1, {"type": "profil", "nom": "L 100x100x10"}, pos=[30, -20]), trou(2, {"type": "rond", "d": 12}, pos=[10, 0]))
r0 = SL.calculer(d0)
ok = True
for ang in (17.0, 90.0, 233.0):
    d1 = SD.tourner_autour(SD.tourner_autour(d0, 1, [5, 7], ang), 2, [5, 7], ang)
    r1 = SL.calculer(d1)
    a = math.radians(ang)
    c2, s2 = math.cos(2 * a), math.sin(2 * a)
    Iy_t = (r0["Iy"] + r0["Iz"]) / 2 + (r0["Iy"] - r0["Iz"]) / 2 * c2 + r0["Iyz"] * s2      # matière tournée de a : I_y' = ∫(y·s + z·c)²
    Iyz_t = (r0["Iz"] - r0["Iy"]) / 2 * s2 + r0["Iyz"] * c2
    G_t = GP.Placement.rotation_autour((5.0, 7.0), a).point((r0["yG"], r0["zG"]))
    ok &= (pres(r1["A"], r0["A"], 1e-12) and pres(r1["Ip"], r0["Ip"], 1e-12) and pres(r1["I1"], r0["I1"], 1e-11) and pres(r1["I2"], r0["I2"], 1e-11)
           and pres(r1["Iy"], Iy_t, 1e-10) and abs(r1["Iyz"] - Iyz_t) < 1e-10 * r0["Ip"] and abs(r1["yG"] - G_t[0]) < 1e-9 and abs(r1["zG"] - G_t[1]) < 1e-9)
chk("rotation autour d'un point choisi (17°, 90°, 233°) : A, Ip, I1, I2 invariants ; I_y, I_yz suivent la loi de rotation du tenseur ; G tourne", ok)
d1 = SD.retourner_autour(SD.retourner_autour(d0, 1, [0, 0], 90), 2, [0, 0], 90)
r1 = SL.calculer(d1)
chk("miroir par l'axe z : I_y, I_z inchangés, I_yz change de signe, y_G aussi",
    pres(r1["Iy"], r0["Iy"]) and pres(r1["Iz"], r0["Iz"]) and pres(r1["Iyz"], -r0["Iyz"], 1e-9) and pres(r1["yG"], -r0["yG"], 1e-9) and pres(r1["zG"], r0["zG"]))
d1 = doc(*[dict(o, pos=[o["pos"][0] + 123.4, o["pos"][1] - 56.7]) for o in d0["objets"]])
r1 = SL.calculer(d1)
chk("translation de tous les objets : G suit, inerties et modules inchangés (10⁻¹²)",
    pres(r1["yG"], r0["yG"] + 123.4, 1e-12) and pres(r1["zG"], r0["zG"] - 56.7, 1e-12) and pres(r1["Iy"], r0["Iy"], 1e-11) and pres(r1["Wpl_z"], r0["Wpl_z"], 1e-10))
r1 = SL.calculer(dict(d0, unite="cm"))
chk("changement d'unité (« cm ») : les longueurs du document restent en mm, résultats identiques", r1["A"] == r0["A"] and r1["Iy"] == r0["Iy"] and r1["unite"] == "cm")
dchs = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
           trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": "arc", "rayon": "ext", "flancs": "radiaux"}, cibles=[1],
                repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
rc = SL.calculer(dchs)
rd = SL.calculer(SD.detacher(dchs, 2))
chk("détacher les copies d'une répétition polaire : trois objets indépendants, mêmes A, I_y, I_z, W", len(SD.detacher(dchs, 2)["objets"]) == 4
    and pres(rd["A"], rc["A"], 1e-13) and pres(rd["Iy"], rc["Iy"], 1e-12) and pres(rd["Wel_y_haut"], rc["Wel_y_haut"], 1e-12))
dm = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}, pos=[200, -300]),
         trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150}, cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
rm = SL.calculer(dm)
# (le centre de la répétition d'une entaille se lit dans le repère de son tube — contrat revu par la relecture adverse du
# 04/12/2026 : avant, il fallait le déplacer avec le tube, et un tube déplacé seul perdait deux entailles sur trois)
chk("l'entaille suit son tube : le tube seul déplacé de (200 ; −300), son motif (centre [0, 0] du tube) suit → mêmes A, I ; G déplacé d'autant",
    pres(rm["A"], rc["A"], 1e-13) and pres(rm["Iy"], rc["Iy"], 1e-11) and pres(rm["yG"], 200.0, 1e-12) and pres(rm["zG"], -300.0, 1e-12))
dmod = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
           trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 200}, cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
th2 = 200 / 550
chk("modifier l'entaille d'origine (150 → 200 mm) met à jour les trois copies : A = (1 − 3θ/2π)·π(R² − r²)",
    pres(SL.calculer(dmod)["A"], (1 - 3 * th2 / (2 * math.pi)) * math.pi * (550 ** 2 - 539.8 ** 2)))
dcat = doc(plein(1, {"type": "profil", "nom": "CHS 508x10"}, pos=[40, 60]),
           trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 60}, cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
th3 = 60 / 254.0
chk("entaille sur un tube rond du CATALOGUE (CHS 508 × 10) : même construction, A = (1 − 3θ/2π)·π(R² − r²), centre suivi",
    pres(SL.calculer(dcat)["A"], (1 - 3 * th3 / (2 * math.pi)) * math.pi * (254 ** 2 - 244 ** 2)) and pres(SL.calculer(dcat)["yG"], 40.0, 1e-12),
    SL.calculer(dcat)["signalements"])
chk("détacher écrit des nombres nets dans le document (120°, pas 119,99999999999999°)",
    [o["rot"] for o in SD.detacher(dchs, 2)["objets"][1:]] == [0.0, 120.0, 240.0], [o.get("rot") for o in SD.detacher(dchs, 2)["objets"]])
A40 = math.pi * (20.0 ** 2 - 17.0 ** 2)
A3 = 2 * math.pi * (25.0 ** 2 - 22.0 ** 2) + A40
rl = SL.calculer(doc(plein(1, {"type": "tube", "d": 50, "t": 3}, pos=[-150, 0], repeter={"type": "lineaire", "n": 2, "pas": [300, 0]}),
                     plein(3, {"type": "tube", "d": 40, "t": 3}, pos=[0, 250])))
rmi = SL.calculer(doc(plein(1, {"type": "tube", "d": 50, "t": 3}, pos=[-150, 0], repeter={"type": "miroir", "axe": {"point": [0, 0], "angle": 90}}),
                      plein(3, {"type": "tube", "d": 40, "t": 3}, pos=[0, 250])))
chk("trois membrures par répétition LINÉAIRE et par répétition MIROIR : mêmes A, G, I que les trois tubes posés un à un",
    pres(rl["A"], A3, 1e-12) and pres(rl["zG"], 250 * A40 / A3, 1e-12) and pres(rmi["Iz"], rl["Iz"], 1e-12) and pres(rmi["Iy"], rl["Iy"], 1e-12)
    and pres(rmi["A"], A3, 1e-12), (rl["A"], A3))

# ================================================================================================ 6 · les trois preuves du cahier (§ 6)
print("\n=== 6 · Les trois preuves du cahier (§ 6), contre les formes fermées")


def plat_perce(y2):
    """Le plat 200 × 20 et ses deux évidements 22 × 20 traversants : intervalles de matière, Steiner (oracle)."""
    u = []
    for a, b in sorted([(y2 - 11, y2 + 11), (39.0, 61.0)]):
        a, b = max(a, -100.0), min(b, 100.0)
        if a >= b:
            continue
        if u and a <= u[-1][1]:
            u[-1] = (u[-1][0], max(u[-1][1], b))
        else:
            u.append((a, b))
    mat, x = [], -100.0
    for a, b in u:
        if a > x:
            mat.append((x, a))
        x = max(x, b)
    if x < 100:
        mat.append((x, 100.0))
    A = sum(20 * (b - a) for a, b in mat)
    yG = sum(20 * (b - a) * (a + b) / 2 for a, b in mat) / A
    Iz = sum(20 * (b - a) ** 3 / 12 + 20 * (b - a) * ((a + b) / 2 - yG) ** 2 for a, b in mat)
    return {"A": A, "yG": yG, "Iz": Iz, "Iy": sum((b - a) * 8000 / 12 for a, b in mat), "yd": mat[-1][1], "yg": mat[0][0]}


DOC_PLAT = {y2: doc(plein(1, {"type": "plat", "b": 200, "h": 20}), trou(2, {"type": "rect", "b": 22, "h": 20}, pos=[y2, 0]),
                    trou(3, {"type": "rect", "b": 22, "h": 20}, pos=[50, 0])) for y2 in (100.0, 50.0, 89.0)}
for y2, att in ((100.0, (33.40, -12.811, 970.05)), (50.0, (35.60, -6.180, 1207.96)), (89.0, (31.20, -19.603, 751.37))):
    r, f = SL.calculer(DOC_PLAT[y2]), plat_perce(y2)
    chk(f"Plat percé, 2ᵉ évidement à y = {y2:+g} : A, y_G, I_z, I_y, W_el,z (deux côtés) = oracle à 10⁻⁹ ; cahier {att[0]:.2f} cm², {att[1]} mm, {att[2]} cm⁴",
        pres(r["A"], f["A"]) and abs(r["yG"] - f["yG"]) < 1e-9 and pres(r["Iz"], f["Iz"]) and pres(r["Iy"], f["Iy"])
        and pres(r["Wel_z_droite"], f["Iz"] / (f["yd"] - f["yG"])) and pres(r["Wel_z_gauche"], f["Iz"] / (f["yG"] - f["yg"]))
        and abs(r["A"] / 100 - att[0]) < 5e-3 and abs(r["yG"] - att[1]) < 5e-4 and abs(r["Iz"] / 1e4 - att[2]) < 5e-3,
        (r["A"], r["yG"], r["Iz"]))
r = SL.calculer(DOC_PLAT[89.0])
chk("Plat percé à y = +89 : la fibre droite ENLEVÉE n'est pas gardée — bord droit à 78 mm, W_el,z,droit = 76,98 cm³ (le site audité : 62,8)",
    r["fibres"]["droite"]["point"][0] == 78.0 and abs(r["Wel_z_droite"] / 1e3 - 76.98) < 5e-3, r["fibres"]["droite"])

R, th = 550.0, 150.0 / 550.0
for t, attA, attI in ((10.2, 303.744, 450971.49), (10.0, 297.843, 442370.86)):
    ri = R - t
    fct = 1 - 3 * th / (2 * math.pi)
    A, I = fct * math.pi * (R ** 2 - ri ** 2), fct * math.pi * (R ** 4 - ri ** 4) / 4
    d = doc(plein(1, {"type": "tube", "d": 1100, "t": t}),
            trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": "arc", "rayon": "ext", "flancs": "radiaux"}, cibles=[1],
                 repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
    r = SL.calculer(d)
    zh = R * math.cos(th / 2)
    chk(f"CHS Ø 1 100 × {t} entaillé (3 × 150 mm d'arc extérieur, flancs radiaux) : A = f·π(R² − r²), I_y = I_z = f·π(R⁴ − r⁴)/4, I_yz ≈ 0, "
        f"G ≈ 0, Ip = 2I à 10⁻⁹ ; cahier {attA} cm², {attI} cm⁴",
        pres(r["A"], A) and pres(r["Iy"], I) and pres(r["Iz"], I) and abs(r["Iyz"]) < 1e-12 * I and abs(r["yG"]) < 1e-9 and abs(r["zG"]) < 1e-9
        and pres(r["Ip"], 2 * I) and abs(r["A"] / 100 - attA) < 5e-4 and abs(r["Iy"] / 1e4 - attI) < 5e-3, (r["A"], A, r["Iy"], I))
    if t == 10.2:
        chk("CHS entaillé : fibre haute SUR L'ARC, au coin de l'entaille, z = R·cos(θ/2) = 544,894 mm ; W_el,y,haut = 8 276,31 cm³ ; "
            "les trois autres = I/R = 8 199,48 cm³ ; Ip,G = 901 942,98 cm⁴",
            pres(r["fibres"]["haut"]["point"][1], zh, 1e-12) and pres(r["Wel_y_haut"], I / zh) and all(pres(r[k], I / R) for k in ("Wel_y_bas", "Wel_z_droite", "Wel_z_gauche"))
            and abs(r["fibres"]["haut"]["point"][1] - 544.894) < 5e-4 and abs(r["Wel_y_haut"] / 1e3 - 8276.31) < 5e-3
            and abs(r["Wel_y_bas"] / 1e3 - 8199.48) < 5e-3 and abs(r["Ip"] / 1e4 - 901942.98) < 5e-3, r["fibres"]["haut"])
        CHS = r
        for mesure, rayon in (("corde", "ext"), ("arc", "moy"), ("arc", "int"), ("arc", 520.0)):
            rho = {"ext": R, "moy": R - t / 2, "int": ri}.get(rayon, rayon)
            thv = 2 * math.asin(75 / rho) if mesure == "corde" else 150 / rho
            f2 = 1 - 3 * thv / (2 * math.pi)
            d2 = doc(plein(1, {"type": "tube", "d": 1100, "t": t}),
                     trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": mesure, "rayon": rayon}, cibles=[1],
                          repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
            r2 = SL.calculer(d2)
            chk(f"variante « {mesure} au rayon {rayon} » : θ = {math.degrees(thv):.4f}° ; A, I, fibre haute R·cos(θ/2) exacts",
                pres(r2["A"], f2 * math.pi * (R ** 2 - ri ** 2)) and pres(r2["Iy"], f2 * math.pi * (R ** 4 - ri ** 4) / 4)
                and pres(r2["fibres"]["haut"]["point"][1], R * math.cos(thv / 2), 1e-12), (r2["A"],))
        for mesure, w in (("corde", 150.0), ("arc", 2 * R * math.sin(150 / (2 * R)))):
            d3 = doc(plein(1, {"type": "tube", "d": 1100, "t": t}),
                     trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150, "mesure": mesure, "rayon": "ext", "flancs": "paralleles"}, cibles=[1],
                          repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))
            r3 = SL.calculer(d3)

            def lunule(rho):                       # le disque de rayon rho entre les deux flancs |y'| ≤ w/2, du côté de l'entaille
                return rho * rho * math.asin(w / 2 / rho) + (w / 2) * math.sqrt(rho * rho - w * w / 4)
            chk(f"entaille à flancs PARALLÈLES (largeur en {mesure}) : fente w = {w:.4f} mm, A = π(R² − r²) − 3·(lunule(R) − lunule(r)), "
                "fibre haute √(R² − w²/4)",
                pres(r3["A"], math.pi * (R ** 2 - ri ** 2) - 3 * (lunule(R) - lunule(ri))) and pres(r3["fibres"]["haut"]["point"][1], math.sqrt(R * R - w * w / 4), 1e-12),
                (r3["A"],))

T3 = ((50.0, 3.0, -150.0, 0.0), (50.0, 3.0, 150.0, 0.0), (40.0, 3.0, 0.0, 250.0))
DOC_MEMB = doc(*[plein(k + 1, {"type": "tube", "d": D, "t": tt}, pos=[y, z]) for k, (D, tt, y, z) in enumerate(T3)])
r = SL.calculer(DOC_MEMB)
ann = [(math.pi * ((D / 2) ** 2 - (D / 2 - tt) ** 2), math.pi * ((D / 2) ** 4 - (D / 2 - tt) ** 4) / 4, y, z) for D, tt, y, z in T3]
A = sum(a for a, _, _, _ in ann)
zG = sum(a * z for a, _, _, z in ann) / A
Iy = sum(i + a * (z - zG) ** 2 for a, i, _, z in ann)
Iz = sum(i + a * y * y for a, i, y, _ in ann)
chk("trois membrures (2 CHS 50 × 3 en (∓150 ; 0), CHS 40 × 3 en (0 ; 250)) : trois ANNEAUX + Steiner — A, G, I_y, I_z, I_yz, Ip,G à 10⁻⁹ ; "
    "cahier 12,34646 cm², (0 ; 70,61069) mm, 1 594,47064 / 2 023,90957 / 3 618,38021 cm⁴",
    pres(r["A"], A) and abs(r["yG"]) < 1e-9 and pres(r["zG"], zG) and pres(r["Iy"], Iy) and pres(r["Iz"], Iz) and abs(r["Iyz"]) < 1e-12 * Iy
    and pres(r["Ip"], Iy + Iz) and abs(r["A"] / 100 - 12.34646) < 5e-6 and abs(r["zG"] - 70.61069) < 5e-6 and abs(r["Iy"] / 1e4 - 1594.47064) < 5e-6
    and abs(r["Iz"] / 1e4 - 2023.90957) < 5e-6 and abs(r["Ip"] / 1e4 - 3618.38021) < 5e-6, (r["A"], r["zG"], r["Iy"], r["Iz"]))
chk("trois membrures : W_el,y haut / bas = I_y/(270 − z_G) / I_y/(z_G + 25) ; W_el,z = I_z/175 des deux côtés ; masse A·ρ = 9,692 kg/m ; poids A·ρ·g",
    pres(r["Wel_y_haut"], Iy / (270 - zG)) and pres(r["Wel_y_bas"], Iy / (zG + 25)) and pres(r["Wel_z_droite"], Iz / 175) and pres(r["Wel_z_gauche"], Iz / 175)
    and abs(r["Wel_y_haut"] / 1e3 - 79.97) < 5e-3 and abs(r["Wel_y_bas"] / 1e3 - 166.77) < 5e-3 and abs(r["Wel_z_droite"] / 1e3 - 115.65) < 5e-3
    and pres(r["masse"], A * 1e-6 * 7850) and abs(r["masse"] - 9.692) < 5e-4 and pres(r["poids"], A * 1e-6 * 7850 * 9.81 / 1000))
MEMB = r

# ================================================================================================ 7 · fibres et axes principaux
print("\n=== 7 · Fibres extrêmes et axes principaux")
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 120, "h": 40}, rot=30)))
chk("plat 120 × 40 tourné de 30° : I1 = 40·120³/12, I2 = 120·40³/12, axe 1 (le grand côté… l'axe local z) à α = −60° ; W_el,1 = I1/60, "
    "W_el,2 = I2/20 (fibres le long des axes principaux) ; fibre haute à v = 60·sin 30° + 20·cos 30°",
    pres(r["I1"], 40 * 120 ** 3 / 12) and pres(r["I2"], 120 * 40 ** 3 / 12) and abs(r["alpha_deg"] + 60.0) < 1e-9
    and pres(r["Wel_1"], 40 * 120 ** 3 / 12 / 60) and pres(r["Wel_2"], 120 * 40 ** 3 / 12 / 20)
    and pres(r["fibres"]["haut"]["v"], 60 * math.sin(math.radians(30)) + 20 * math.cos(math.radians(30))), (r["I1"], r["alpha_deg"], r["Wel_1"]))
chk("la fibre rend son POINT (pour le dessin) : W_el,y,haut du CHS entaillé — point au coin de l'entaille (R·sin(θ/2) ; R·cos(θ/2)), v = z − z_G",
    abs(abs(CHS["fibres"]["haut"]["point"][0]) - R * math.sin(th / 2)) < 1e-9 and pres(CHS["fibres"]["haut"]["v"], CHS["fibres"]["haut"]["point"][1] - CHS["zG"]),
    CHS["fibres"]["haut"])
chk("convention de I_yz écrite dans le résultat", "∫(y − yG)·(z − zG) dA" in CHS["convention_Iyz"])
chk("tolérance NOMMÉE et relative à la taille du modèle : 10⁻⁹ × 1 100 mm pour le CHS entaillé",
    CHS["tolerance"]["relative"] == GF.TOLERANCE_RELATIVE == 1e-9 and pres(CHS["tolerance"]["longueur"], 1.1e-6, 1e-12), CHS["tolerance"])
import json  # noqa: E402

chk("le résultat se sérialise en JSON (le contrat de l'éditeur) : frontière en arêtes {segment | arc}, instances placées",
    json.loads(json.dumps(CHS))["frontiere"]["boucles"][0]["aretes"][0]["type"] in ("segment", "arc") and len(CHS["instances"]) == 4)

# ================================================================================================ 8 · modules plastiques
print("\n=== 8 · Axes d'égales aires et modules plastiques")
r = SL.calculer(DOC_PLAT[100.0])
chk("Plat percé à y = +100 : W_pl,z = 151,765 cm³ (axe à −16,5 mm), W_pl,y = 16,7 cm³ — intervalles à la main",
    pres(r["Wpl_z"], 151765.0) and abs(r["y_pl"] + 16.5) < 1e-9 and pres(r["Wpl_y"], 16700.0), (r["Wpl_z"], r["y_pl"]))


def disque_dessus(rho, zc, c):
    """Aire et moment ∫z dA de la partie d'un disque au-dessus de z = c (segment de disque, forme fermée)."""
    dd = c - zc
    if dd >= rho:
        return 0.0, 0.0
    if dd <= -rho:
        return math.pi * rho * rho, math.pi * rho * rho * zc
    a = rho * rho * math.acos(dd / rho) - dd * math.sqrt(rho * rho - dd * dd)
    return a, 2.0 / 3.0 * (rho * rho - dd * dd) ** 1.5 + zc * a


def dessus_membrures(c):
    Aa = Sa = 0.0
    for D, tt, y, z in T3:
        a1, s1 = disque_dessus(D / 2, z, c)
        a2, s2 = disque_dessus(D / 2 - tt, z, c)
        Aa, Sa = Aa + a1 - a2, Sa + s1 - s2
    return Aa, Sa


lo, hi = -25.0, 270.0
for _ in range(200):
    mm = (lo + hi) / 2
    lo, hi = (mm, hi) if dessus_membrures(mm)[0] > A / 2 else (lo, mm)
zp = (lo + hi) / 2
Ah, Sh = dessus_membrures(zp)
wy = (Sh - zp * Ah) + (zp * (A - Ah) - (A * zG - Sh))
wz = 2 * ann[0][0] * 150 + 4.0 / 3.0 * (20.0 ** 3 - 17.0 ** 3)
chk("trois membrures : z_pl et W_pl,y par les segments de disque (formes fermées), W_pl,z = 2·A·150 + 4/3·(R³ − r³) — 10⁻⁹ ; carte 97,998 / 137,005 cm³",
    abs(MEMB["z_pl"] - zp) < 1e-9 and pres(MEMB["Wpl_y"], wy) and pres(MEMB["Wpl_z"], wz) and abs(MEMB["Wpl_y"] / 1e3 - 97.998) < 5e-4
    and abs(MEMB["Wpl_z"] / 1e3 - 137.005) < 5e-4, (MEMB["Wpl_y"], wy, MEMB["Wpl_z"], wz))
ri = R - 10.2
arcs = [(math.radians(c) + th / 2, math.radians(c) + math.radians(120) - th / 2) for c in (90, 210, 330)]
wz = 0.0
for a, b in arcs:
    bornes = sorted({a, b} | {x for k in range(-1, 3) for x in (-math.pi / 2 + 2 * math.pi * k, math.pi / 2 + 2 * math.pi * k) if a < x < b})
    for u, v in zip(bornes, bornes[1:]):
        if math.cos((u + v) / 2) > 0:
            wz += (R ** 3 - ri ** 3) / 3 * (math.sin(v) - math.sin(u))
wz *= 2


def dessus_chs(c):
    """Aire et moment au-dessus de z = c des trois secteurs de couronne : intégrales POLAIRES fermées en φ (la borne
    radiale est r, R ou c/sin φ ; primitives de c²/(2 sin²φ) et c³/sin²φ)."""
    Aa = Sa = 0.0
    for a, b in arcs:
        cuts = {a, b} | {x for rr_ in (ri, R) if abs(c) < rr_ for ph in (math.asin(c / rr_), math.pi - math.asin(c / rr_))
                         for k in range(-1, 3) for x in [ph + 2 * math.pi * k] if a < x < b} | {math.pi * k for k in range(-1, 4) if a < math.pi * k < b}
        cs = sorted(cuts)
        for u, v in zip(cs, cs[1:]):
            s = math.sin((u + v) / 2)
            rc = c / s
            if s > 0:
                hi_, lo_ = R, ("c" if rc > ri else ri)
                if rc >= R:
                    continue
            else:
                hi_, lo_ = ("c" if rc < R else R), ri
                if rc <= ri:
                    continue

            def pa(bn, x):
                return -c * c / 2 / math.tan(x) if bn == "c" else bn * bn / 2 * x

            def ps(bn, x):
                return -c ** 3 / 3 / math.tan(x) if bn == "c" else -bn ** 3 / 3 * math.cos(x)
            Aa += (pa(hi_, v) - pa(hi_, u)) - (pa(lo_, v) - pa(lo_, u))
            Sa += (ps(hi_, v) - ps(hi_, u)) - (ps(lo_, v) - ps(lo_, u))
    return Aa, Sa


lo, hi = -R, R
for _ in range(200):
    mm = (lo + hi) / 2
    lo, hi = (mm, hi) if dessus_chs(mm)[0] > CHS["A"] / 2 else (lo, mm)
zp = (lo + hi) / 2
Ah, Sh = dessus_chs(zp)
wy = (Sh - zp * Ah) + (zp * (CHS["A"] - Ah) + Sh)
chk("CHS entaillé : W_pl,z (symétrie, axe y = 0) et W_pl,y (axe z_pl par les intégrales POLAIRES fermées) à 10⁻⁹ ; carte 10 632,07 / 10 439,51 cm³",
    pres(CHS["Wpl_z"], wz) and abs(CHS["y_pl"]) < 1e-9 and abs(CHS["z_pl"] - zp) < 1e-9 and pres(CHS["Wpl_y"], wy)
    and abs(CHS["Wpl_z"] / 1e3 - 10632.07) < 5e-3 and abs(CHS["Wpl_y"] / 1e3 - 10439.51) < 5e-3, (CHS["Wpl_y"], wy, CHS["z_pl"], zp))
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 10}, pos=[0, 50]), plein(2, {"type": "plat", "b": 100, "h": 10}, pos=[0, -50])))
chk("deux plats écartés (vide entre eux à mi-aire) : un PALIER d'axes d'égales aires, son milieu rendu (z = 0), W_pl,y = A·100/2",
    r["plastique_y"]["palier"] is not None and abs(r["z_pl"]) < 1e-9 and pres(r["Wpl_y"], 2000.0 * 50.0), r["plastique_y"])

# ================================================================================================ 9 · coupe oblique d'un HEA
print("\n=== 9 · Coupe oblique d'un HEA (oracle : polygone indépendant, découpé ici, extrapolé)")
q, ang = (12.0, 20.0), math.radians(30.0)
r = SL.calculer(doc(plein(1, {"type": "profil", "nom": "HEA 200"}), {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": list(q), "angle": 30, "enleve": "gauche"}}))
dd = (math.cos(ang), math.sin(ang))
po = []
for n in (500, 1000):
    pts = decoupe(hea_polygone(*HEA, n), q, dd)
    po.append(green(pts))
ex = [(4 * y - x) / 3 for x, y in zip(*po)]
A_, yG_, zG_, Iy_, Iz_, Iyz_ = centrees(ex)
pts = decoupe(hea_polygone(*HEA, 1000), q, dd)
zmax = max(p[1] for p in pts)
chk("HEA 200 coupé par une droite à 30° (la partie gauche enlevée) : A, G, I_y, I_z, I_yz = polygone fin (Richardson) à 10⁻⁹ ; fibre haute sur le contour coupé",
    pres(r["A"], A_, 1e-10) and abs(r["yG"] - yG_) < 1e-8 and abs(r["zG"] - zG_) < 1e-8 and pres(r["Iy"], Iy_, 1e-9) and pres(r["Iz"], Iz_, 1e-9)
    and pres(r["Iyz"], Iyz_, 1e-9) and pres(r["fibres"]["haut"]["point"][1], zmax, 1e-12), (r["A"], A_, r["Iy"], Iy_, r["fibres"]["haut"], zmax))
chk("les congés suivent le contour coupé : la frontière garde des ARCS", any(e["type"] == "arc" for bcl in r["frontiere"]["boucles"] for e in bcl["aretes"]))
q, ang = (0.0, -75.0), math.radians(10.0)
r = SL.calculer(doc(plein(1, {"type": "profil", "nom": "HEA 200"}), {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": list(q), "angle": 10, "enleve": "gauche"}}))
dd = (math.cos(ang), math.sin(ang))
po = [green(decoupe(hea_polygone(*HEA, n), q, dd)) for n in (2000, 4000)]
ex = [(4 * y - x) / 3 for x, y in zip(*po)]
A_, yG_, zG_, Iy_, Iz_, Iyz_ = centrees(ex)
arcs_coupes = [e for bcl in r["frontiere"]["boucles"] for e in bcl["aretes"] if e["type"] == "arc"]
chk("HEA 200 coupé à 10° À TRAVERS les deux congés du bas : A, G, I = polygone fin (Richardson) à 10⁻⁸ ; deux morceaux d'arc gardés, "
    "chacun plus court qu'un quart de cercle",
    pres(r["A"], A_, 1e-8) and abs(r["zG"] - zG_) < 1e-6 and pres(r["Iy"], Iy_, 1e-8) and pres(r["Iz"], Iz_, 1e-8) and pres(r["Iyz"], Iyz_, 1e-7)
    and len(arcs_coupes) == 2 and all(abs(e["balayage"]) < 90.0 - 1e-6 for e in arcs_coupes), (r["A"], A_, r["Iy"], Iy_, arcs_coupes))

# ================================================================================================ 10 · temps, numpy, mutations
print("\n=== 10 · Temps de calcul, chemin sans numpy, mutations")
temps = {}
for nom, d in (("Plat percé", DOC_PLAT[89.0]), ("CHS entaillé", dchs), ("trois membrures", DOC_MEMB)):
    meilleur = math.inf
    for _ in range(3):
        t0 = time.perf_counter()
        SL.calculer(d)
        meilleur = min(meilleur, time.perf_counter() - t0)
    temps[nom] = round(meilleur * 1000, 1)
chk(f"les trois cas du § 6 en moins de 300 ms chacun en CPython (ms : {temps})", max(temps.values()) < 300.0, temps)
sonde = ("import sys\nclass R:\n    def find_spec(self, n, p=None, t=None):\n"
         "        if n.split('.')[0] in ('numpy','scipy','streamlit','matplotlib','reportlab','pandas'):\n"
         "            raise ImportError(n)\nsys.meta_path.insert(0, R())\n"
         f"sys.path.insert(0, {RACINE!r})\nfrom rdm import section_libre as SL\n"
         "d = {'version': 2, 'objets': [{'id': 1, 'forme': {'type': 'profil', 'nom': 'HEA 200'}}, {'id': 2, 'forme': {'type': 'tube', 'd': 1100, 't': 10.2}},"
         " {'id': 3, 'role': 'trou', 'forme': {'type': 'entaille', 'hote': 2, 'angle': 90, 'largeur': 150}, 'cibles': [2]}]}\n"
         "r = SL.calculer(d)\nprint(r['ok'], 'numpy' in sys.modules, r['A'])")
rr_ = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True)
chk("le chemin de production (profilé du catalogue compris) charge et calcule SANS numpy ni scipy (sous-processus qui les refuse)",
    rr_.returncode == 0 and rr_.stdout.split()[:2] == ["True", "False"], (rr_.stdout, rr_.stderr[-300:]))


def controles():
    """Les contrôles qui doivent voir chaque mutation."""
    a = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50])))
    b2 = SL.calculer(doc(plein(1, {"type": "plat", "b": 200, "h": 100}), trou(2, {"type": "rect", "b": 40, "h": 40}),
                         trou(3, {"type": "rect", "b": 40, "h": 40}, pos=[20, 0])))
    c = SL.calculer(DOC_PLAT[89.0])
    d = SL.calculer(dchs)
    return (pres(a["A"], 17500.0) and pres(b2["A"], 17600.0) and c["fibres"]["droite"]["point"][0] == 78.0
            and pres(d["A"], CHS["A"]) and pres(d["Iy"], CHS["Iy"]))


chk("les contrôles des mutations passent sur le moteur intact", controles())


def mut_union(self, jusqu_a=None):
    """Mutation : chaque pièce évaluée SEULE (moins ses outils) et les frontières mises bout à bout — la zone commune à
    deux pièces comptée deux fois."""
    morceaux = []
    for p in self._pieces:
        outils = p["outils"]
        expr = (lambda reg, ts: lambda app: app[reg] and not any(app[t] for t in ts))(p["region"], outils)
        morceaux += [m[0] for m in self.arrangement.matiere(expr)]
    return {"morceaux": morceaux, "boucles": [], "composantes": []}


def mut_trous(self, jusqu_a=None):
    """Mutation : la réunion des pièces, puis CHAQUE outil retiré séparément (sa part dans la matière) — la zone commune
    à deux trous retirée deux fois."""
    pieces = [p["region"] for p in self._pieces]
    morceaux = [m[0] for m in self.arrangement.matiere(lambda app: any(app[r] for r in pieces))]
    for t in {o for p in self._pieces for o in p["outils"]}:
        cibles = [p["region"] for p in self._pieces if t in p["outils"]]
        expr = (lambda tt, cs: lambda app: app[tt] and any(app[c] for c in cs))(t, cibles)
        morceaux += [m[0].inverse() for m in self.arrangement.matiere(expr)]
    return {"morceaux": morceaux, "boucles": [], "composantes": []}


ESPION = []                                                      # le dernier modèle construit (pour la mutation des fibres)
vrai_init = SL.Modele.__init__


def init_espion(self, document):
    vrai_init(self, document)
    ESPION[:] = [self]


def mut_fibre(aretes, car, tol):
    """Mutation : les fibres cherchées sur les contours ENTIERS des pièces pleines — une fibre enlevée gardée."""
    tous = [e for i in ESPION[0].instances if i["role"] == "plein" for c in i["contours"] for e in c]
    return vraie_fibres(tous, car, tol)


def mut_arc(self, oy=0.0, oz=0.0):
    """Mutation : l'arc discrétisé en 36 segments (polygone inscrit)."""
    pts = [self.point(k / 36) for k in range(37)]
    tot = [0.0] * 6
    for p1, p2 in zip(pts, pts[1:]):
        for k, v in enumerate(GP.Segment(p1, p2).integrales(oy, oz)):
            tot[k] += v
    return tuple(tot)


vraie_fibres = SC.fibres
for nom, cible, attr, mutant in (("une zone commune comptée deux fois", SL.Modele, "frontiere", mut_union),
                                 ("un trou retiré deux fois (zone commune de deux trous)", SL.Modele, "frontiere", mut_trous),
                                 ("une fibre enlevée gardée (contours entiers des pièces)", SC, "fibres", mut_fibre),
                                 ("un arc discrétisé (36 segments)", GP.Arc, "integrales", mut_arc)):
    vrai = getattr(cible, attr)
    setattr(cible, attr, mutant)
    SL.Modele.__init__ = init_espion
    try:
        vu = not controles()
    except Exception:
        vu = True
    finally:
        setattr(cible, attr, vrai)
        SL.Modele.__init__ = vrai_init
    chk(f"mutation « {nom} » : vue par les contrôles", vu)
chk("le moteur est rétabli après les mutations", controles())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
