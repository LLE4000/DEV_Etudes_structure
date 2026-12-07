# -*- coding: utf-8 -*-
"""Les ARCS EXACTS des soudures (constat 3 du cahier, 03/12/2026), les PASSES (§4.5.1), la charge au POINT RÉEL et les
POSES du tube (C6). Chaque attendu est écrit ICI, en forme fermée ou par une intégration indépendante (Simpson, un
échantillonnage dense) — jamais lu au moteur ; chaque correction dit l'ancien résultat (les cordes) et le nouveau.

1. l'arc exact : L, A, G, I_x, I_y, I_xy, J contre Simpson ; le cercle fermé (A = 2πra, J = 2πar³) ; le CHS 88,9 en
   torsion (J 220,726845 cm⁴, q 825,6585 N/mm, η 99,3113 %, conforme) — et l'ancien polygone de 24 cordes rejoué ;
2. le tronçon de 40 mm centré sur +y (L_eff 32, A 128, y_G 43,4963) en C6 ET en C8, par angles, longueur développée ou
   balayage ; 38 mm admis (L_eff 30), 37 mm refusé avec la longueur EXACTE ; à cheval sur 0°/360° ; deux arcs opposés ;
   un angle quelconque ; le tronçon sous V horizontal (le côté non sûr d'avant) ;
3. les maximums de CHAQUE critère sur le vrai arc (repère de gorge tournant) : précision ≤ 10⁻⁴ démontrée contre un
   échantillonnage de 200 001 points ; sans la recherche intérieure, l'erreur dépasse 10⁻⁴ (mutation) ;
4. le pas du DESSIN ne touche aucun résultat ;
5. les passes : le C du bureau en trois passes (440 mm) et en une passe continue (480 mm), un élément saisi à l'envers,
   une passe fermée, un élément désactivé, des tronçons refusés sur une passe ;
6. la charge au point réel et les poses du tube : le montant de 1 000 mm, le même torseur saisi en G, la caméra, la
   pose inclinée de 30° sous charges du chantier fixes, une base personnalisée contrôlée, « contre paroi », « sous-face ».

Lancement : python3 tests/test_soudures_arcs.py
"""
import copy
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import arc as AR  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import schemas as SC  # noqa: E402

OK, KO = [], []
S2 = math.sqrt(2.0)
FU, BW, GM2 = 360.0, 0.8, 1.25                       # S235, épaisseur ≤ 40 mm (EN 1993-1-8 tableau 4.1 ; ANB γM2)
FVW = FU / (math.sqrt(3.0) * BW * GM2)               # 207,846 N/mm²
LIM_C, LIM_P = FU / (BW * GM2), 0.9 * FU / GM2       # 360 et 259,2 N/mm²


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, rel=1e-9, ab=0.0):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


def verif(cfg, params=None, efforts=None, ec="simplifiee", **meth):
    c = ET.nouveau_cas(cfg)
    c["params"].update(copy.deepcopy(params or {}))
    if efforts is not None:
        c["efforts"] = dict(efforts)
    c["methode"].update({"ec": ec, **meth})
    return ET.verifier(c)


Z6 = {"N": 0, "Vz": 0, "Vy": 0, "My": 0, "Mz": 0, "T": 0}
Z8 = {"N": 0, "Vx": 0, "Vy": 0, "Mx": 0, "My": 0, "Mz": 0}
R_CHS = 88.9 / 2                                     # rayon de racine du CHS 88,9 (face extérieure du tube)


# ====================================================================== oracle : un arc intégré par Simpson
def simpson_arc(cx, cy, r, t1, t2, a, n=2000):
    """(A, ∫x dA, ∫y dA) et la fonction des moments seconds autour de (x_G ; y_G), par Simpson composite (n pair)."""
    lo, hi = min(t1, t2), max(t1, t2)
    h = (hi - lo) / n
    w = [1 if i in (0, n) else (4 if i % 2 else 2) for i in range(n + 1)]
    ts = [lo + i * h for i in range(n + 1)]
    k = a * r * h / 3.0

    def integ(fn):
        return k * sum(wi * fn(cx + r * math.cos(t), cy + r * math.sin(t)) for wi, t in zip(w, ts))
    return integ


def proprietes_oracle(arcs, segments=()):
    """A, G, I_x, I_y, I_xy d'un groupe d'arcs (Simpson) et de segments (formules exactes du segment droit)."""
    fns = [simpson_arc(*ar) for ar in arcs]
    A = sum(f(lambda x, y: 1.0) for f in fns) + sum(a * math.dist(p, q) for p, q, a in segments)
    Sx = sum(f(lambda x, y: x) for f in fns) + sum(a * math.dist(p, q) * (p[0] + q[0]) / 2 for p, q, a in segments)
    Sy = sum(f(lambda x, y: y) for f in fns) + sum(a * math.dist(p, q) * (p[1] + q[1]) / 2 for p, q, a in segments)
    xG, yG = Sx / A, Sy / A
    Ix = sum(f(lambda x, y: (y - yG) ** 2) for f in fns)
    Iy = sum(f(lambda x, y: (x - xG) ** 2) for f in fns)
    Ixy = sum(f(lambda x, y: (x - xG) * (y - yG)) for f in fns)
    for p, q, a in segments:
        L = math.dist(p, q)
        x1, y1, x2, y2 = p[0] - xG, p[1] - yG, q[0] - xG, q[1] - yG
        Ix += a * L * (y1 * y1 + y1 * y2 + y2 * y2) / 3
        Iy += a * L * (x1 * x1 + x1 * x2 + x2 * x2) / 3
        Ixy += a * L * (2 * x1 * y1 + x1 * y2 + x2 * y1 + 2 * x2 * y2) / 6
    return {"A": A, "xG": xG, "yG": yG, "Ix": Ix, "Iy": Iy, "Ixy": Ixy, "J": Ix + Iy}


# ====================================================================== 1. l'arc exact
print("=== 1. L'arc exact : intégrales en formes fermées, le cercle, le CHS en torsion ===")
from acier.soudures import cordon as CO  # noqa: E402
chk("arc.py (bibliothèque standard) garde deux copies NOMMÉES de cordon.py : la gorge minimale 3 mm (§4.5.2(2)) et la longueur "
    "minimale 30 mm (§4.5.1(2)) — ce contrôle les lie", AR.A_MIN == CO.A_MIN == 3.0 and AR.L_MIN_ABS == CO.L_MIN_ABS == 30.0,
    (AR.A_MIN, CO.A_MIN, AR.L_MIN_ABS, CO.L_MIN_ABS))
for cx, cy, r, t0, dt, a in ((0.0, 0.0, 44.45, 0.3, 1.1, 4.0), (120.0, -35.0, 80.0, 2.0, -2.7, 6.0), (-10.0, 40.0, 25.0, 5.5, 6.1, 3.0)):
    ca = AR.CordonArc("x", (cx, cy), r, t0, dt, a, continu=True)
    o = proprietes_oracle([(cx, cy, r, t0, t0 + dt, a)])
    sx, sy = ca.moments()
    A = ca.aire()
    ix, iy, ixy = ca.inerties(sx / A, sy / A)
    chk(f"arc c ({cx:g} ; {cy:g}), r {r:g}, départ {math.degrees(t0):.0f}°, balayage {math.degrees(dt):.0f}° : L = r·|Δ|, A, G, I_x, I_y, I_xy "
        "en formes fermées = Simpson (10⁻⁹)",
        pres(ca.longueur, r * abs(dt), 1e-15) and pres(A, o["A"]) and pres(sx / A, o["xG"]) and pres(sy / A, o["yG"])
        and pres(ix, o["Ix"]) and pres(iy, o["Iy"]) and pres(ixy, o["Ixy"], 1e-9, 1e-6 * o["J"]),
        (A, o["A"], ix, o["Ix"], iy, o["Iy"], ixy, o["Ixy"]))
for r, a in ((44.45, 4.0), (50.0, 5.0)):
    rr = verif("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": r, "ang1": 0, "ang2": 360, "a": a, "cote": 1}]}, dict(Z8, N=10))
    pr = rr["proprietes"]
    chk(f"cercle complet r = {r:g}, a = {a:g} : A = 2πra, J = 2πar³, G au centre, une chaîne d'un seul cordon (avant : 24 cordes, "
        "A −0,285 %, J −1,418 %)",
        pres(pr["A_w"], 2 * math.pi * r * a, 1e-12) and pres(pr["J"], 2 * math.pi * a * r ** 3, 1e-12) and abs(pr["xG"]) < 1e-9
        and abs(pr["yG"]) < 1e-9 and len(rr["cordons"]) == 1, (pr["A_w"], pr["J"]))

r = verif("C6", {"profil": "CHS 88.9x8", "a": 4, "tp": 15}, dict(Z6, T=10.25))
J_ex = 2 * math.pi * R_CHS ** 3 * 4
q_ex = 10.25e6 / (2 * math.pi * R_CHS ** 2)
eta_ex = q_ex / (FVW * 4)
chk("C6 CHS 88,9 × 8, a 4, T 10,25 kN·m, simplifiée : J = 2πar³ = 220,726845 cm⁴, q = T/(2πr²) = 825,6585 N/mm, η = 99,3113 % CONFORME "
    "(avant : J 217,597, q 837,53, η 100,74 % non conforme)",
    pres(r["proprietes"]["J"] / 1e4, 220.726845, 1e-8) and pres(r["proprietes"]["J"], J_ex, 1e-12) and pres(r["gouvernant"]["f"], q_ex, 1e-12)
    and pres(q_ex, 825.6585, 1e-7) and pres(r["taux_max"], eta_ex, 1e-12) and pres(eta_ex, 0.993113, 1e-6) and r["statut"] == ET.CONFORME,
    (r["proprietes"]["J"], r["gouvernant"]["f"], r["taux_max"], r["statut"]))
chk("… le repère de gorge TOURNE : en tout point σ⊥ = τ⊥ = 0 (bornes absolues 10⁻⁹) et τ∥ = q/a ; la directionnelle vaut la simplifiée "
    "(avant : σ⊥ = τ⊥ = ±19,33 N/mm² parasites, directionnelle 100,45 %)",
    all(abs(p["sigma_perp"]) < 1e-9 and abs(p["tau_perp"]) < 1e-9 and pres(abs(p["tau_par"]), q_ex / 4, 1e-12) for p in r["points"])
    and pres(r["comparaison"]["directionnelle"], eta_ex, 1e-12), str(r["comparaison"]))
# l'ancien calcul rejoué : le même cercle en 24 cordes (une passe fermée de 24 segments, cordons libres) — ce que le moteur
# rendait avant ; le test d'au-dessus le refuse
cordes = []
for k in range(24):
    t1, t2 = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24
    cordes.append({"type": "segment", "nom": f"corde {k + 1}", "x1": R_CHS * math.cos(t1), "y1": R_CHS * math.sin(t1),
                   "x2": R_CHS * math.cos(t2), "y2": R_CHS * math.sin(t2), "a": 4, "cote": 1, "passe": "polygone"})
rp = verif("C8", {"elements": cordes}, dict(Z8, Mz=10.25))
chk("mutation — le polygone de 24 cordes d'avant, rejoué : J 217,597 cm⁴, η 100,7397 % NON CONFORME ; il ne passe pas les contrôles "
    "exacts ci-dessus",
    pres(rp["proprietes"]["J"] / 1e4, 217.597161, 1e-8) and pres(rp["taux_max"], 1.007397, 1e-6) and rp["statut"] == ET.NON_CONFORME
    and not pres(rp["proprietes"]["J"], J_ex, 1e-4), (rp["proprietes"]["J"], rp["taux_max"]))

# ====================================================================== 2. le tronçon de 40 mm
print("\n=== 2. Le tronçon de 40 mm centré sur +y (CHS 88,9, a 4), 38 et 37 mm, 359° → 0°, deux arcs, un angle quelconque ===")
phi = 16.0 / R_CHS                                   # demi-angle de l'arc EFFICACE : (40 − 2a)/2 = 16 mm
yG_ex = R_CHS * math.sin(phi) / phi
r = verif("C6", {"profil": "CHS 88.9x8", "a": 4, "troncons": {"n": 1, "l": 40}}, dict(Z6, Vz=1))
chk("C6, un tronçon de 40 mm : L_eff = 32, A = 128 mm², y_G = r·sin φ/φ = 43,4963 mm (avant : 43,2535, le polygone tire G vers le centre)",
    pres(r["proprietes"]["l_total"], 32.0, 1e-12) and pres(r["proprietes"]["A_w"], 128.0, 1e-12) and pres(r["proprietes"]["yG"], yG_ex, 1e-12)
    and pres(yG_ex, 43.4963, 1e-6) and abs(r["proprietes"]["xG"]) < 1e-9, (r["proprietes"]["A_w"], r["proprietes"]["yG"]))
chk("… l'espacement d'un tronçon seul sur le pourtour : 2πr − 40 = 239,29 mm (avant : 238,49, le périmètre du polygone), écrit 279 mm de pourtour",
    pres(r["pieces"]["perimetre"] - 40, 2 * math.pi * R_CHS - 40, 1e-12) and any("pourtour de 279 mm" in m for m in r["messages"]),
    str(r["messages"]))
el40 = {"type": "arc", "xc": 0, "yc": 0, "r": R_CHS, "ang1": 90 - math.degrees(20 / R_CHS), "ang2": 90 + math.degrees(20 / R_CHS), "a": 4, "cote": 1}
variantes = {"angles": el40, "longueur développée": dict(el40, ang2=None, longueur=40.0),
             "balayage signé": dict(el40, ang2=None, balayage=math.degrees(40 / R_CHS)),
             "sens horaire (longueur −40, côté −1)": dict(el40, ang1=90 + math.degrees(20 / R_CHS), ang2=None, longueur=-40.0, cote=-1)}
res40 = {k: verif("C8", {"elements": [v]}, dict(Z8, Vx=1)) for k, v in variantes.items()}
chk("C8, le même arc de 40 mm saisi par ses angles, sa longueur développée, son balayage signé ou dans le sens horaire : A = 128, y_G = 43,4963, "
    "même taux",
    all(pres(x["proprietes"]["A_w"], 128.0, 1e-12) and pres(x["proprietes"]["yG"], yG_ex, 1e-12) for x in res40.values())
    and all(pres(x["taux_max"], res40["angles"]["taux_max"], 1e-12) for x in res40.values()),
    {k: (x["proprietes"]["A_w"], x["proprietes"]["yG"], x["taux_max"]) for k, x in res40.items()})
for L, admis in ((38.0, True), (37.0, False)):
    r6 = verif("C6", {"profil": "CHS 88.9x8", "a": 4, "troncons": {"n": 1, "l": L}}, dict(Z6, Vz=1))
    r8 = verif("C8", {"elements": [dict(el40, ang2=None, ang1=90 - math.degrees(L / 2 / R_CHS), longueur=L)]}, dict(Z8, Vx=1))
    if admis:
        chk("38 mm déposés : L_eff = 30 = max(30 ; 6a), le seuil est atteint → ADMIS en C6 et en C8 (avant : C8 refusé, sa corde 37,93 mm)",
            all(x["statut"] != ET.IMPOSSIBLE and pres(x["proprietes"]["l_total"], 30.0, 1e-12) for x in (r6, r8)), (r6["messages"], r8["messages"]))
    else:
        chk("37 mm déposés : L_eff = 29 < 30 → REFUSÉ en C6 et en C8, le message dit la longueur EXACTE (l = 37 mm, l − 2a = 29 mm < 30 mm)",
            all(x["statut"] == ET.IMPOSSIBLE and any("ne compte pas" in m and "l = 37 mm" in m and "l − 2a = 29 mm < 30 mm" in m
                                                     for m in x["messages"]) for x in (r6, r8)), (r6["messages"][:1], r8["messages"][:1]))
d = math.degrees(20 / R_CHS)
r0 = verif("C8", {"elements": [dict(el40, ang1=360 - d, ang2=d)]}, dict(Z8, Vx=1))
chk("à cheval sur 0°/360° : 359,7° → 25,8° saisi tel quel (ang2 < ang1 : avant REFUSÉ) → l'arc de 40 mm centré sur 0°, x_G = 43,4963, y_G = 0",
    r0["statut"] != ET.IMPOSSIBLE and pres(r0["proprietes"]["A_w"], 128.0, 1e-12) and pres(r0["proprietes"]["xG"], yG_ex, 1e-12)
    and abs(r0["proprietes"]["yG"]) < 1e-9, (r0["messages"], r0.get("proprietes")))
r2 = verif("C8", {"elements": [el40, dict(el40, ang1=el40["ang1"] + 180, ang2=el40["ang2"] + 180)]}, dict(Z8, Vx=1))
chk("deux arcs opposés identiques : G au centre du cercle, A = 2 × 128",
    pres(r2["proprietes"]["A_w"], 256.0, 1e-12) and abs(r2["proprietes"]["xG"]) < 1e-9 and abs(r2["proprietes"]["yG"]) < 1e-9, str(r2["proprietes"]))
r137 = verif("C8", {"elements": [dict(el40, ang1=137 - d, ang2=137 + d)]}, dict(Z8, Vx=1))
chk("un arc centré sur 137° : G = 43,4963·(cos 137° ; sin 137°) = (−31,8112 ; 29,6644) (avant : (−31,6744 ; 29,5368))",
    pres(r137["proprietes"]["xG"], yG_ex * math.cos(math.radians(137)), 1e-12) and pres(r137["proprietes"]["yG"], yG_ex * math.sin(math.radians(137)), 1e-12),
    (r137["proprietes"]["xG"], r137["proprietes"]["yG"]))
# le tronçon sous un effort horizontal V_y (C6 : V_x du joint) en R = 0 — l'arc tiré vers le centre d'avant SOUS-estimait
rv = verif("C6", {"profil": "CHS 88.9x8", "a": 4, "troncons": {"n": 1, "l": 40}}, dict(Z6, Vy=1))
F, A = 1000.0, 128.0
Iy_a = 4 * R_CHS ** 3 * (phi - math.sin(phi) * math.cos(phi))                 # ∫X² dA, X = r·cos θ (x_G = 0)
Ix_a = 4 * R_CHS ** 3 * (phi + math.sin(phi) * math.cos(phi)) - A * yG_ex ** 2  # ∫(Y − y_G)² dA
J = Ix_a + Iy_a
MzG = (0.0 - 0.0) * 0.0 - (0.0 - yG_ex) * F           # M_z,G = (R − G) × F, R = 0, F = (F ; 0) : +y_G·F
best = 0.0
for k in range(200001):
    t = math.pi / 2 - phi + 2 * phi * k / 200000
    X, Y = R_CHS * math.cos(t), R_CHS * math.sin(t) - yG_ex
    fx, fy = 4 * (F / A - MzG * Y / J), 4 * (MzG * X / J)
    best = max(best, math.hypot(fx, fy))
chk("C6 tronçon de 40 mm sous V_y = +1 kN (horizontal), simplifiée : η = |f|max/(f_vw,d·a) = 31,4165 % au bout de l'arc efficace "
    "(avant : 31,2874 %, non conservatif de 0,41 %)",
    pres(rv["comparaison"]["simplifiee"], best / (FVW * 4), 1e-9) and pres(rv["comparaison"]["simplifiee"], 0.31416512, 1e-6)
    and rv["gouvernant"]["position"] in ("θ = 69,4°", "θ = 110,6°"), (rv["comparaison"], rv["gouvernant"]["position"]))
chk("… directionnelle avec le repère de gorge tournant : 25,7439 % (avant : 25,6799 %)", pres(rv["comparaison"]["directionnelle"], 0.25743896, 1e-6),
    str(rv["comparaison"]))

# ====================================================================== 3. les maximums sur le vrai arc
print("\n=== 3. Les maximums de chaque critère sur le vrai arc : précision ≤ 10⁻⁴ démontrée ===")
ELS = [{"type": "arc", "nom": "arc A", "xc": 0.0, "yc": 0.0, "r": 80.0, "ang1": 20.0, "ang2": 160.0, "a": 5.0, "cote": 1},
       {"type": "arc", "nom": "arc B", "xc": 30.0, "yc": -40.0, "r": 60.0, "ang1": 200.0, "balayage": -120.0, "a": 6.0, "cote": -1},
       {"type": "segment", "nom": "plat", "x1": -100.0, "y1": -120.0, "x2": 100.0, "y2": -120.0, "a": 4.0, "cote": 1}]
EFF = {"N": 30.0, "Vx": 20.0, "Vy": -35.0, "Mx": 4.0, "My": -3.0, "Mz": 6.0}
REF = (40.0, 25.0, 60.0)
rr = verif("C8", {"elements": ELS, "xR": REF[0], "yR": REF[1], "zR": REF[2]}, EFF, ec="directionnelle")


def arc_eff(el):
    """(c_x, c_y, r, θ début, θ fin, a, côté, sgn) de l'arc EFFICACE (raccourci de a à chaque bout, passe ouverte)."""
    r_, a = el["r"], el["a"]
    t0 = math.radians(el["ang1"])
    dt = math.radians(el["balayage"]) if "balayage" in el else math.radians(el["ang2"] - el["ang1"])
    sg = 1.0 if dt > 0 else -1.0
    return (el["xc"], el["yc"], r_, t0 + sg * a / r_, t0 + dt - sg * a / r_, a, el["cote"], sg)


arcs = [arc_eff(e) for e in ELS[:2]]
seg = ((-100.0 + 4.0, -120.0), (100.0 - 4.0, -120.0), 4.0)
o = proprietes_oracle([ar[:6] for ar in arcs], [seg])
pr = rr["proprietes"]
chk("groupe asymétrique (deux arcs, dont un horaire, et un plat) : A, G, I_x, I_y, I_xy du moteur = Simpson indépendant (10⁻⁹)",
    all(pres(pr[k1], o[k2], 1e-9, 1e-9 * o["J"]) for k1, k2 in (("A_w", "A"), ("xG", "xG"), ("yG", "yG"), ("Ix", "Ix"), ("Iy", "Iy"), ("Ixy", "Ixy"))),
    (pr, o))
# l'oracle : le système du cahier (I_y·b + I_xy·c = −M_y,G ; I_xy·b + I_x·c = M_x,G), puis f et sa décomposition dans le
# repère TOURNANT de chaque arc, échantillonné en 200 001 points
Fv = (EFF["Vx"] * 1e3, EFF["Vy"] * 1e3, EFF["N"] * 1e3)
M = (EFF["Mx"] * 1e6, EFF["My"] * 1e6, EFF["Mz"] * 1e6)
d_ = (REF[0] - o["xG"], REF[1] - o["yG"], REF[2])
MG = (M[0] + d_[1] * Fv[2] - d_[2] * Fv[1], M[1] + d_[2] * Fv[0] - d_[0] * Fv[2], M[2] + d_[0] * Fv[1] - d_[1] * Fv[0])
det = o["Iy"] * o["Ix"] - o["Ixy"] ** 2
b = (-MG[1] * o["Ix"] - MG[0] * o["Ixy"]) / det
c = (o["Iy"] * MG[0] + o["Ixy"] * MG[1]) / det


def taux_arc(cx, cy, r_, t1, t2, a, cote, sg, n=200000):
    best_d, best_s, arg = 0.0, 0.0, None
    for k in range(n + 1):
        t = t1 + (t2 - t1) * k / n
        X, Y = cx + r_ * math.cos(t) - o["xG"], cy + r_ * math.sin(t) - o["yG"]
        f = (a * (Fv[0] / o["A"] - MG[2] * Y / o["J"]), a * (Fv[1] / o["A"] + MG[2] * X / o["J"]), a * (Fv[2] / o["A"] + b * X + c * Y))
        nn = (cote * sg * math.cos(t), cote * sg * math.sin(t))              # hors de la pièce : u_A = n, u_B = z
        ea = (-sg * math.sin(t), sg * math.cos(t))
        fn = f[0] * nn[0] + f[1] * nn[1]
        sp, tp, tl = (f[2] - fn) / (a * S2), (fn + f[2]) / (a * S2), (f[0] * ea[0] + f[1] * ea[1]) / a
        td = max(math.sqrt(sp * sp + 3 * (tp * tp + tl * tl)) / LIM_C, max(sp, 0.0) / LIM_P)
        ts = math.sqrt(f[0] ** 2 + f[1] ** 2 + f[2] ** 2) / (FVW * a)
        if td > best_d:
            best_d, arg = td, k / n
        best_s = max(best_s, ts)
    return best_d, best_s, arg


oracle = [taux_arc(*ar) for ar in arcs]
for (nom, (td, ts, arg)) in zip(("arc A", "arc B"), oracle):
    pts = [p for p in rr["points"] if p["cordon"] == nom]
    md, ms_ = max(p["taux_directionnelle"] for p in pts), max(p["taux_simplifiee"] for p in pts)
    chk(f"{nom} : le plus grand taux directionnel et simplifié du moteur = l'échantillonnage dense à ≤ 10⁻⁴ (écarts {abs(md - td) / td:.1e} et "
        f"{abs(ms_ - ts) / ts:.1e}) ; maximum directionnel à s = {arg:.3f} de l'arc",
        pres(md, td, 1e-4) and pres(ms_, ts, 1e-4) and md >= td * (1 - 1e-12) and ms_ >= ts * (1 - 1e-12), (md, td, ms_, ts))
interieurs = [p for p in rr["points"] if p["cordon"] == "arc A" and 1e-6 < p["s"] < 1 - 1e-6 and abs(p["s"] - 0.5) > 1e-6]
chk("le cas a des maximums INTÉRIEURS (ni un bout ni le milieu de l'arc) : la recherche sur le vrai arc sert", len(interieurs) >= 1,
    str([(p["s"], p["position"]) for p in rr["points"] if p["cordon"] == "arc A"]))
# mutation : sans recherche intérieure (les bouts et le milieu seulement, comme un segment), l'arc A est sous-estimé
garde = AR.ProfilArc.extremums
AR.ProfilArc.extremums = lambda self, fixes=(): []
try:
    rm = verif("C8", {"elements": ELS, "xR": REF[0], "yR": REF[1], "zR": REF[2]}, EFF, ec="directionnelle")
finally:
    AR.ProfilArc.extremums = garde
md_m = max(p["taux_directionnelle"] for p in rm["points"] if p["cordon"] == "arc A")
chk(f"mutation — bouts et milieu seulement : le taux directionnel de l'arc A est sous-estimé de {(oracle[0][0] - md_m) / oracle[0][0]:.1e} > 10⁻⁴ "
    "(le contrôle de précision ci-dessus rougirait)", (oracle[0][0] - md_m) / oracle[0][0] > 1e-4, (md_m, oracle[0][0]))

# ====================================================================== 4. le pas du dessin
print("\n=== 4. Le pas du dessin n'agit sur aucun résultat ===")
cas_d = ("C6", {"profil": "CHS 114.3x5", "troncons": {"n": 4, "l": 60}}, {"N": 50, "Vz": 20, "Vy": 0, "My": 5, "Mz": 0, "T": 0})
pas0 = SC.PAS_DESSIN_DEG
ra = verif(*cas_d, ec="directionnelle")
sa = SC.svg(SC.vues(ra)[0][2])
SC.PAS_DESSIN_DEG = 0.5
try:
    rb = verif(*cas_d, ec="directionnelle")
    sb = SC.svg(SC.vues(rb)[0][2])
finally:
    SC.PAS_DESSIN_DEG = pas0
cle = lambda r: [(p["cordon"], p["s"], p["taux"], p["f"], p["sigma_perp"]) for p in r["points"]] + [r["taux_max"], r["statut"]]  # noqa: E731
chk("pas du dessin 3° → 0,5° : les points, taux et statuts identiques au bit près ; le dessin a plus de sommets ; le ◉ écrit le même taux",
    cle(ra) == cle(rb) and len(sb) > len(sa) and "◉ " in sa and sa[sa.index("◉ "):sa.index("◉ ") + 12] == sb[sb.index("◉ "):sb.index("◉ ") + 12],
    (len(sa), len(sb)))

# ====================================================================== 5. les passes
print("\n=== 5. Les passes (§4.5.1) : le C du bureau en trois passes ou en une ===")
C = [{"type": "segment", "nom": "haut", "x1": 260, "y1": 100, "x2": 410, "y2": 100, "a": 10, "cote": -1},
     {"type": "segment", "nom": "verticale", "x1": 410, "y1": 100, "x2": 410, "y2": -100, "a": 10, "cote": -1},
     {"type": "segment", "nom": "bas", "x1": 410, "y1": -100, "x2": 260, "y2": -100, "a": 10, "cote": -1}]
E_C = dict(Z8, Vy=-32.5)
r3 = verif("C8", {"elements": C}, E_C)
chk("trois passes (le défaut, la note du bureau) : L_eff = 130 + 180 + 130 = 440 mm, x_G = 365,6818, J = 40 504 621 mm⁴, simplifiée 22,1443 %",
    pres(r3["proprietes"]["l_total"], 440.0, 1e-12) and pres(r3["proprietes"]["xG"], 365.681818, 1e-8) and pres(r3["proprietes"]["J"], 40504621.21, 1e-9)
    and pres(r3["taux_max"], 0.2214428, 1e-6), str(r3["proprietes"]))
# une passe continue : 500 mm soudés d'un trait, raccourcis de a aux deux bouts libres → haut 270..410 (140), verticale 200, bas 140
a = 10.0
A1 = a * 480
xG1 = a * (140 * 340 * 2 + 200 * 410) / A1
Ix1 = 2 * a * 140 * 100 ** 2 + a * 200 ** 3 / 12
Iy1 = 2 * a * (140 ** 3 / 12 + 140 * (340 - xG1) ** 2) + a * 200 * (410 - xG1) ** 2
J1 = Ix1 + Iy1
MzG = (0 - xG1) * (-32.5e3)                           # M_z,G = (R − G) × F = (−x_G)·F_y = +x_G·32,5 kN
fx = a * (-MzG * (100 - 0) / J1)
fy = a * (-32.5e3 / A1 + MzG * (270 - xG1) / J1)
eta1 = math.hypot(fx, fy) / (FVW * a)
r1 = verif("C8", {"elements": [dict(e, passe="C") for e in C]}, E_C)
chk(f"une passe continue autour des angles (« passe » C sur les trois) : L_eff = 480 mm, x_G = {xG1:.4f}, J = {J1:.0f} mm⁴, simplifiée "
    f"{100 * eta1:.3f} % (aux pointes libres x = 270) — choix explicite",
    pres(r1["proprietes"]["l_total"], 480.0, 1e-12) and pres(r1["proprietes"]["xG"], xG1, 1e-12) and pres(r1["proprietes"]["J"], J1, 1e-12)
    and pres(r1["taux_max"], eta1, 1e-12) and pres(eta1, 0.20508, 1e-4) and any("passe « C »" in m and "l_eff = 480 mm" in m for m in r1["messages"]),
    (r1["proprietes"], r1["taux_max"], r1["messages"]))
inv = [C[0], C[1], dict(C[2], x1=260, x2=410, cote=1, passe="C")]
inv = [dict(e, passe="C") for e in inv]
ri = verif("C8", {"elements": inv}, E_C)
chk("un élément de la passe saisi à l'envers (bas de 260 à 410, sa pièce gardée du même côté : côté +1) : retourné, mêmes résultats",
    pres(ri["proprietes"]["l_total"], 480.0, 1e-12) and pres(ri["taux_max"], r1["taux_max"], 1e-12), (ri["proprietes"]["l_total"], ri["taux_max"]))
rect = [{"type": "segment", "nom": n, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "a": 5, "cote": 1, "passe": "R"}
        for n, (x1, y1, x2, y2) in (("b", (0, 0, 200, 0)), ("d", (200, 0, 200, 100)), ("h", (200, 100, 0, 100)), ("g", (0, 100, 0, 0)))]
rr_ = verif("C8", {"elements": rect}, dict(Z8, Mz=5))
chk("une passe FERMÉE (rectangle 200 × 100 d'un trait) : aucun bout, L_eff = le périmètre 600 mm",
    pres(rr_["proprietes"]["l_total"], 600.0, 1e-12) and any("passe fermée" in m for m in rr_["messages"]), (rr_["proprietes"]["l_total"], rr_["messages"]))
rh = verif("C8", {"elements": [dict(e, passe="C") for e in C[:1]] + [dict(C[1], passe="C", actif=False)] + [dict(C[2], passe="C")]}, E_C)
chk("la verticale DÉSACTIVÉE (« actif » faux : ses données gardées) : la passe s'interrompt, deux horizontales raccourcies chacune à ses deux "
    "bouts — G_x = 335, M_z,G = +10,8875 kN·m (la recette)",
    pres(rh["proprietes"]["l_total"], 260.0, 1e-12) and pres(rh["proprietes"]["xG"], 335.0, 1e-12)
    and pres(rh["torseur_G"]["M_G"][2], 10.8875e6, 1e-12), (rh["proprietes"], rh["torseur_G"]))
rt = verif("C8", {"elements": [dict(C[0], passe="C", troncons={"n": 2, "l": 40}), dict(C[1], passe="C")]}, E_C)
chk("des tronçons sur une passe de plusieurs éléments : refus nommé (une soudure discontinue est faite de passes séparées)",
    rt["statut"] == ET.IMPOSSIBLE and any("passe « C »" in m and "tronçons" in m for m in rt["messages"]), str(rt["messages"]))

# ====================================================================== 6. la charge au point réel et les poses
print("\n=== 6. La charge au point réel et les poses du tube (C6) ===")
P6 = {"profil": "CHS 88.9x8", "a": 4}
# le montant : CHS 88,9 × 8 entièrement soudé, a 4, debout ; F_x = +1 kN au sommet (z = 1 000 mm) sur son axe
J_m, A_m = 2 * math.pi * 4 * R_CHS ** 3, 2 * math.pi * R_CHS * 4
f_m = math.hypot(1e3 / A_m * 4, 1e6 * R_CHS / (J_m / 2) * 4)      # au point le plus tendu : V/A et M·r/I_y, I_y = J/2
rm = verif("C6", dict(P6, repere="chantier", zR=1000.0), {"FX": 1.0})
chk("montant de 1 000 mm, F_X = +1 kN du chantier au sommet (pose debout) : F = (1 000 ; 0 ; 0) N, M_y,G = +1 kN·m au centre des gorges ; "
    "simplifiée 19,3826 %",
    pres(rm["torseur_G"]["M_G"][1], 1e6, 1e-12) and abs(rm["torseur_G"]["M_G"][0]) < 1e-6 and abs(rm["torseur_G"]["M_G"][2]) < 1e-6
    and pres(rm["torseur_G"]["F"][0], 1e3, 1e-12) and pres(rm["taux_max"], f_m / (FVW * 4), 1e-9) and pres(rm["taux_max"], 0.193826, 1e-5),
    (rm["torseur_G"], rm["taux_max"]))
chk("… directionnelle 15,6491 % (la recette)", pres(rm["comparaison"]["directionnelle"], 0.156491, 1e-5), str(rm["comparaison"]))
rg = verif("C6", dict(P6, repere="chantier", efforts_en="G"), {"FX": 1.0, "MY": 1.0})
chk("le même torseur saisi EN G (F_X = 1 kN, M_Y = 1 kN·m, sans transport) : mêmes points, mêmes taux (10⁻¹²)",
    rg["torseur_G"]["transport"] == [0.0, 0.0, 0.0] and len(rg["points"]) == len(rm["points"])
    and all(pres(p["taux"], q["taux"], 1e-12, 1e-15) for p, q in zip(rg["points"], rm["points"])), (rg["taux_max"], rm["taux_max"]))
rpr = verif("C6", dict(P6, zR=1000.0), dict(Z6, Vy=1.0))
chk("la même charge dans le repère du PROFILÉ (V_y = +1 kN, horizontal, au point z = 1 000) : mêmes résultats (la pose debout aligne profilé et chantier)",
    pres(rpr["taux_max"], rm["taux_max"], 1e-12) and pres(rpr["torseur_G"]["M_G"][1], 1e6, 1e-12), (rpr["taux_max"], rpr["torseur_G"]))
rc = verif("C6", dict(P6, repere="chantier", zR=1000.0, camera={"azimut": 40.0, "site": 25.0}), {"FX": 1.0})
chk("tourner la CAMÉRA (une donnée de vue, pas du calcul) ne change aucun résultat", cle(rc) == cle(rm), str(rc["taux_max"]))
inc = dict(P6, repere="chantier", zR=1000.0, inclinaison={"axe": "Y", "angle": 30.0})
r30 = verif("C6", inc, {"FX": 1.0})
c30, s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
chk("pose INCLINÉE de 30° autour de Y sous la même charge du chantier F_X = 1 kN : F du joint = (866,03 ; 0 ; +500) N, M_y,G = 0,8660 kN·m, "
    "simplifiée 17,0011 % (la pose change le résultat, la caméra non)",
    pres(r30["torseur_G"]["F"][0], 1e3 * c30, 1e-12) and abs(r30["torseur_G"]["F"][1]) < 1e-9 and pres(r30["torseur_G"]["F"][2], 1e3 * s30, 1e-12)
    and pres(r30["torseur_G"]["M_G"][1], 1e6 * c30, 1e-12) and pres(r30["taux_max"], 0.170011, 1e-5) and not pres(r30["taux_max"], rm["taux_max"], 1e-3),
    (r30["torseur_G"], r30["taux_max"]))
chk("… directionnelle 13,7283 % (la recette)", pres(r30["comparaison"]["directionnelle"], 0.137283, 1e-5), str(r30["comparaison"]))
base = {"u": [round(c30, 3), 0, round(-s30, 3)], "v": [0, 1, 0], "n": [round(s30, 3), 0, round(c30, 3)]}
rb_ = verif("C6", dict(P6, repere="chantier", zR=1000.0, pose="perso", base=base), {"FX": 1.0})
chk("la même pose saisie en base PERSONNALISÉE (u, v, n à trois décimales : contrôlée à 10⁻³, rendue orthonormée directe) : mêmes résultats à 10⁻³",
    pres(rb_["taux_max"], r30["taux_max"], 1e-3) and rb_["pieces"]["repere"]["pose"] == "perso", (rb_["taux_max"], r30["taux_max"]))
for quoi, b_ in (("non unitaire", {"u": [2, 0, 0], "v": [0, 1, 0], "n": [0, 0, 1]}), ("non orthogonale", {"u": [1, 0.2, 0], "v": [0, 1, 0], "n": [0, 0, 1]}),
                 ("indirecte (u × v = −n)", {"u": [0, 1, 0], "v": [1, 0, 0], "n": [0, 0, 1]})):
    rx = verif("C6", dict(P6, repere="chantier", pose="perso", base=b_), {"FX": 1.0})
    chk(f"base personnalisée {quoi} : REFUS nommé (« base du joint »)", rx["statut"] == ET.IMPOSSIBLE and any("base du joint" in m for m in rx["messages"]),
        str(rx["messages"]))
rp_ = verif("C6", dict(P6, repere="chantier", pose="paroi", zR=500.0), {"FZ": -1.0})
chk("tube CONTRE PAROI (n = X, v = Z vers le haut), poids F_Z = −1 kN au bout (500 mm) : V_y du joint = −1 kN, M_x,G = +0,5 kN·m (tend le haut)",
    pres(rp_["torseur_G"]["F"][1], -1e3, 1e-12) and pres(rp_["torseur_G"]["M_G"][0], 5e5, 1e-12) and abs(rp_["torseur_G"]["F"][2]) < 1e-9,
    str(rp_["torseur_G"]))
rs_ = verif("C6", dict(P6, repere="chantier", pose="sous_face"), {"FZ": -1.0})
chk("SOUS-FACE (le tube pend, n = −Z), poids F_Z = −1 kN : N du joint = +1 kN, une traction (le tube s'arrache de la platine)",
    pres(rs_["torseur_G"]["F"][2], 1e3, 1e-12) and rs_["pieces"]["repere"]["libelle_pose"] == "sous-face", str(rs_["torseur_G"]))
rn = verif("C6", dict(P6, pose="bancale"), dict(Z6, N=1))
chk("une pose inconnue : refus nommé", rn["statut"] == ET.IMPOSSIBLE and any("pose du tube inconnue" in m for m in rn["messages"]), str(rn["messages"]))
rd = verif("C6", {"profil": "CHS 88.9x8", "a": 4}, {"N": 50, "Vz": 20, "Vy": 0, "My": 5, "Mz": 0, "T": 0})
rd2 = verif("C6", {"profil": "CHS 88.9x8", "a": 4, "pose": "paroi"}, {"N": 50, "Vz": 20, "Vy": 0, "My": 5, "Mz": 0, "T": 0})
chk("les efforts du PROFILÉ (le défaut, les notes d'avant) suivent le tube : la pose n'y change rien", cle(rd) == cle(rd2), (rd["taux_max"], rd2["taux_max"]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", i)
sys.exit(1 if KO else 0)
