# -*- coding: utf-8 -*-
"""La MÉCANIQUE exposée des soudures, deux plats, le référentiel, les préréglages et « Personnaliser » (RS4, part 3,
04/12/2026). Les attendus sont écrits ICI : les chiffres du cahier (§ 6, confirmés par un recalcul indépendant), et un
ORACLE qui refait le groupe et le flux sans le moteur — A, G, I d'un segment en formes fermées, d'un arc par Simpson
(2 001 points), q = a·[F/A + (b·X + c·Y)·e_z + (M_z,G/J)·e_z × (X ; Y)], intégré par Simpson le long de chaque cordon.

1. le TRANSPORT et le flux : le C du bureau (x_G 365,6818, J 40 504 621, M_z,G +11,88466 kN·m ; aux deux pointes libres
   q = (∓293,415 ; −354,608), 460,260 N/mm, q direct + q moment) ; le C synthétique (376,97 N/mm) ; la ligne de charge ;
   le montant de 1 000 mm (M_y,G = (R − G) × F) ; les POINTS EX ÆQUO (les deux pointes, quel que soit l'ordre de saisie) ;
   les stations des flèches ;
2. les BILANS ∫q = F, ∫(P − G) × q = M_G (résidus normalisés ≤ 10⁻⁹) et les résultantes par cordon contre l'oracle, sur
   une géométrie sans symétrie (segments, arc, gorges inégales, six composantes) ; un couple pur ; zéro charge ;
   rotation de 30° + translation ; mutation (le transport doublé) ;
3. DEUX PLATS : symétrie établie (½ F_x, ½ F_y, ½ M_z, total ET par plat), refus du partage (non déclaré, N ≠ 0, z_R ≠ 0),
   efforts de chaque plat (le plus grave gouverne) ; sans réglage, aucun ÷ 2 ;
4. le RÉFÉRENTIEL figé (édition 2005 + AC:2009 par défaut, 2024 « à confirmer », refus d'une inconnue), hypothèses du
   bureau « à confirmer », lecture indicative distincte, hors domaine ;
5. les PRÉRÉGLAGES (sept tuiles, bords candidats, régénération qui garde l'état, la tuile garde la charge) et la recette
   « horizontales seules / verticale seule / verticale sous M_y refusée » ;
6. « PERSONNALISER » C1 … C7 → C8 : mêmes G, J et taux à 10⁻⁹ sur chaque gabarit et ses variantes ; le refus nommé ;
7. l'attribut « actif » et les clés v2 gardées par l'écran (normalisation, saisie, contrôle).

Lancement : python3 tests/test_soudures_mecanique.py
"""
import copy
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import mecanique as MC  # noqa: E402
from acier.soudures import personnaliser as PZ  # noqa: E402
from acier.soudures import prereglages as PR  # noqa: E402
from acier.soudures import referentiel as RF  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO = [], []
FU, BW, GM2 = 360.0, 0.8, 1.25
FVW = FU / (math.sqrt(3.0) * BW * GM2)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, rel=1e-9, ab=0.0):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


def vpres(u, v, rel=1e-9, ab=0.0):
    return len(u) == len(v) and all(pres(a, b, rel, ab) for a, b in zip(u, v))


Z8 = {"N": 0, "Vx": 0, "Vy": 0, "Mx": 0, "My": 0, "Mz": 0}


def cas8(elements, efforts, ec="simplifiee", **params):
    c = ET.nouveau_cas("C8")
    c["params"]["elements"] = copy.deepcopy(elements)
    c["params"].update(dict({"xR": 0.0, "yR": 0.0, "zR": 0.0}, **params))
    c["efforts"] = dict(Z8, **efforts)
    c["methode"]["ec"] = ec
    return c


# ---------------------------------------------------------------------- l'oracle (sans le moteur)
def morceaux_effectifs(el):
    """Le cordon EFFICACE d'un élément seul dans sa passe (raccourci de a à chaque bout) : ("seg", P1, P2, a) ou
    ("arc", xc, yc, r, t1, t2, a) — angles en radians, t2 − t1 signé."""
    a = float(el["a"])
    if el["type"] == "segment":
        x1, y1, x2, y2 = (float(el[k]) for k in ("x1", "y1", "x2", "y2"))
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        return ("seg", (x1 + a * ux, y1 + a * uy), (x2 - a * ux, y2 - a * uy), a)
    r = float(el["r"])
    t0 = math.radians(float(el["ang1"]))
    dt = math.radians(float(el["balayage"]) if el.get("balayage") is not None else (float(el["ang2"]) - float(el["ang1"])) % 360.0)
    sg = 1.0 if dt >= 0 else -1.0
    return ("arc", float(el["xc"]), float(el["yc"]), r, t0 + sg * a / r, t0 + dt - sg * a / r, a)


def points_simpson(m, n=2000):
    """[(x, y, poids·ds)] de Simpson sur le cordon efficace (n pair)."""
    out = []
    for i in range(n + 1):
        w = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        s = i / n
        if m[0] == "seg":
            (x1, y1), (x2, y2) = m[1], m[2]
            L = math.hypot(x2 - x1, y2 - y1)
            out.append((x1 + s * (x2 - x1), y1 + s * (y2 - y1), w * L / (3.0 * n)))
        else:
            _, xc, yc, r, t1, t2, _ = m
            t = t1 + s * (t2 - t1)
            out.append((xc + r * math.cos(t), yc + r * math.sin(t), w * r * abs(t2 - t1) / (3.0 * n)))
    return out


def oracle(elements, F, M_R, R):
    """Le groupe et le flux, recalculés : A, G, I_x, I_y, I_xy, J, M_G, puis par cordon ∫q ds et ∫(P − G) × q ds."""
    ms = [morceaux_effectifs(el) for el in elements]
    pts = [(m, points_simpson(m)) for m in ms]
    A = sum(m[-1] * w for m, ps in pts for _, _, w in ps)
    xG = sum(m[-1] * x * w for m, ps in pts for x, _, w in ps) / A
    yG = sum(m[-1] * y * w for m, ps in pts for _, y, w in ps) / A
    Ix = sum(m[-1] * (y - yG) ** 2 * w for m, ps in pts for _, y, w in ps)
    Iy = sum(m[-1] * (x - xG) ** 2 * w for m, ps in pts for x, _, w in ps)
    Ixy = sum(m[-1] * (x - xG) * (y - yG) * w for m, ps in pts for x, y, w in ps)
    d = (R[0] - xG, R[1] - yG, R[2])
    MG = (M_R[0] + d[1] * F[2] - d[2] * F[1], M_R[1] + d[2] * F[0] - d[0] * F[2], M_R[2] + d[0] * F[1] - d[1] * F[0])
    det = Ix * Iy - Ixy ** 2
    b = -(MG[1] * Ix + MG[0] * Ixy) / det
    c = (MG[0] * Iy + MG[1] * Ixy) / det
    m_ = MG[2] / (Ix + Iy)
    par = []
    for m, ps in pts:
        a = m[-1]
        Fi, Mi = [0.0] * 3, [0.0] * 3
        for x, y, w in ps:
            X, Y = x - xG, y - yG
            q = (a * (F[0] / A - m_ * Y), a * (F[1] / A + m_ * X), a * (F[2] / A + b * X + c * Y))
            for k in range(3):
                Fi[k] += q[k] * w
            Mi[0] += Y * q[2] * w
            Mi[1] += -X * q[2] * w
            Mi[2] += (X * q[1] - Y * q[0]) * w
        par.append((Fi, Mi))
    return {"A": A, "xG": xG, "yG": yG, "Ix": Ix, "Iy": Iy, "Ixy": Ixy, "J": Ix + Iy, "MG": MG, "par": par}


# ====================================================================== 1. transport, flux, ex æquo, stations
print("=== 1. Le transport et le flux : le C du bureau, le C synthétique, le montant ===")
C = [{"type": "segment", "nom": "haut", "x1": 260, "y1": 100, "x2": 410, "y2": 100, "a": 10, "cote": -1},
     {"type": "segment", "nom": "verticale", "x1": 410, "y1": 100, "x2": 410, "y2": -100, "a": 10, "cote": -1},
     {"type": "segment", "nom": "bas", "x1": 410, "y1": -100, "x2": 260, "y2": -100, "a": 10, "cote": -1}]
r = ET.verifier(cas8(C, {"Vy": -32.5}))
pr, t = r["proprietes"], r["torseur"]
chk("le C du bureau : L_eff 440, A 4 400 mm², x_G 365,6818, J 40 504 621 mm⁴ (le cahier § 6)",
    pres(pr["l_total"], 440, 1e-12) and pres(pr["A_w"], 4400, 1e-12) and pres(pr["xG"], 365.681818, 1e-8) and pres(pr["J"], 40504621.21, 1e-9), pr)
chk("le transport, une seule fois : R (0 ; 0 ; 0), G (365,68 ; 0 ; 0), R − G, (R − G) × F = (0 ; 0 ; +11,88466 kN·m) = M_G",
    t["R"] == [0.0, 0.0, 0.0] and pres(t["G"][0], pr["xG"], 1e-15) and vpres(t["R_moins_G"], [-pr["xG"], 0.0, 0.0], 1e-15)
    and pres(t["transport"][2], 11.88466e6, 1e-6) and vpres(t["M_G"], t["transport"], 1e-15, 1e-9) and t["en_G"] is False
    and r["torseur_G"] is t, t)
lc = r["ligne_charge"]
chk("la ligne de charge : par R, direction (0 ; −1), pied (0 ; 0), bras +365,68 mm (bras × |F| = M_z,G)",
    vpres(lc["direction"], [0.0, -1.0], 1e-15) and vpres(lc["pied"], [0.0, 0.0], 0, 1e-12) and pres(lc["bras"] * lc["force"], t["M_G"][2], 1e-12), lc)
cr = r["critiques"]
chk("les points critiques : LES DEUX pointes libres (x = 270, haut et bas), ex æquo — nommées « bout libre »",
    sorted((c["point"][0], c["point"][1]) for c in cr) == [(270.0, -100.0), (270.0, 100.0)] and all(c["bout_libre"] for c in cr),
    [(c["nom"], c["point"]) for c in cr])
h = next((c for c in cr if c["point"][1] > 0), None)
qn = math.hypot(293.415, 354.608)
chk("au point haut : q = (−293,415 ; −354,608 ; 0) N/mm, |q| 460,260 ; q direct (0 ; −73,864) = a·F/A ; q moment = q − q direct",
    h is not None and pres(h["q"][0], -293.415, 2e-6) and pres(h["q"][1], -354.608, 2e-6) and pres(h["q_n"], 460.260, 1e-6)
    and vpres(h["q_direct"], [0.0, 10 * -32.5e3 / 4400, 0.0], 1e-12, 1e-12)
    and vpres([h["q_direct"][k] + h["q_moment"][k] for k in range(3)], h["q"], 1e-12, 1e-12), h)
chk("… simplifiée 22,144 %, directionnelle 19,833 % (le cahier)", pres(r["taux_max"], 0.22144, 1e-4) and pres(r["comparaison"]["directionnelle"], 0.19833, 1e-4),
    r["comparaison"])
ri = ET.verifier(cas8(list(reversed(C)), {"Vy": -32.5}))
chk("l'ordre de saisie retourné : les MÊMES deux points critiques (avant, le premier maximum strict dépendait de l'ordre)",
    sorted(tuple(c["point"]) for c in ri["critiques"]) == sorted(tuple(c["point"]) for c in cr)
    and r["gouvernant"]["point"] != ri["gouvernant"]["point"], (r["gouvernant"]["point"], ri["gouvernant"]["point"]))
st = r["stations"]
chk("les stations des flèches : 3 par segment (bouts EFFICACES et milieu) — haut de x = 270 à 400 ; une échelle commune 1·2·5×10ⁿ ≥ |q|max",
    len(st) == 9 and [s["point"][0] for s in st if s["cordon"] == "haut"] == [270.0, 335.0, 400.0]
    and r["echelle_q"] == 500.0 and all(s["q_n"] <= r["echelle_q"] for s in st), [(s["cordon"], s["point"]) for s in st])
CS = [{"type": "segment", "nom": "verticale", "x1": 50, "y1": 100, "x2": 50, "y2": -100, "a": 5, "cote": -1},
      {"type": "segment", "nom": "haut", "x1": -50, "y1": 100, "x2": 50, "y2": 100, "a": 5, "cote": -1},
      {"type": "segment", "nom": "bas", "x1": 50, "y1": -100, "x2": -50, "y2": -100, "a": 5, "cote": -1}]
rs = ET.verifier(cas8(CS, {"Vy": -50, "Mz": 5}, ec="directionnelle"))
b_ = next((c for c in rs["critiques"] if c["point"][1] < 0), {})
chk("le C synthétique : A 1 850, x_G 25,6757, M_z,G +6,28378 kN·m, J 13 620 822 ; pointe basse gauche q (+230,67 ; −298,16), 376,97 N/mm ; 32,27 %",
    pres(rs["proprietes"]["A_w"], 1850, 1e-12) and pres(rs["proprietes"]["xG"], 25.6757, 1e-5) and pres(rs["torseur"]["M_G"][2], 6.28378e6, 1e-6)
    and pres(rs["proprietes"]["J"], 13620822, 1e-7) and pres(b_.get("q", [0])[0], 230.67, 1e-4) and pres(b_.get("q", [0, 0])[1], -298.16, 1e-4)
    and pres(b_.get("q_n"), 376.97, 1e-4) and pres(rs["taux_max"], 0.3227, 1e-3), (rs["proprietes"], b_))
rm = ET.verifier(dict(ET.nouveau_cas("C6"), params=dict(ET.nouveau_cas("C6")["params"], profil="CHS 88.9x8", a=4.0, repere="chantier", zR=1000.0),
                      efforts={"FX": 1.0}))
chk("le montant de 1 000 mm (F_X +1 kN au sommet) : (R − G) × F = (0 ; +1 kN·m ; 0) — le transport ; axes « X, Y, Z » (debout)",
    vpres(rm["torseur"]["transport"], [0.0, 1e6, 0.0], 1e-12, 1e-6) and pres(rm["torseur"]["M_G"][1], 1e6, 1e-12)
    and rm["noms_axes"] == ["X", "Y", "Z"] and rm["ligne_charge"]["bras"] == 0.0, (rm["torseur"], rm["noms_axes"]))
st6 = [s for s in rm["stations"]]
chk("un cercle fermé : 5 stations sans répéter la couture ; le hors-plan : l'axe neutre passe par G, le côté tendu vers −X",
    len(st6) == 5 and rm["hors_plan"] is not None and pres(rm["hors_plan"]["vers_traction"][0], -1.0, 1e-12)
    and abs(rm["hors_plan"]["s0"]) < 1e-12, (len(st6), rm["hors_plan"]))
rg = ET.verifier(dict(ET.nouveau_cas("C6"), params=dict(ET.nouveau_cas("C6")["params"], profil="CHS 88.9x8", a=4.0, efforts_en="G"),
                      efforts={"N": 0, "Vz": 0, "Vy": 0, "My": 1.0, "Mz": 0, "T": 0}))
chk("un torseur saisi EN G : en_G vrai, R = G, aucun transport", rg["torseur"]["en_G"] is True and vpres(rg["torseur"]["transport"], [0, 0, 0], 0, 1e-9),
    rg["torseur"])
rp = ET.verifier(dict(ET.nouveau_cas("C6"), params=dict(ET.nouveau_cas("C6")["params"], pose="sous_face")))
chk("les noms d'axes d'une pose « sous-face » (u = X, v = −Y, n = −Z) : X, v, n ; une pièce plane (C8) : x, y, z",
    rp["noms_axes"] == ["X", "v", "n"] and r["noms_axes"] == ["x", "y", "z"], (rp["noms_axes"], r["noms_axes"]))

# ====================================================================== 2. les bilans contre l'oracle
print("\n=== 2. Les bilans ∫q = F, ∫(P − G) × q = M_G et les résultantes par cordon (oracle de Simpson) ===")
GEO = [{"type": "segment", "nom": "a", "x1": 0, "y1": 0, "x2": 120, "y2": 30, "a": 4, "cote": 1},
       {"type": "arc", "nom": "b", "xc": 60, "yc": 80, "r": 50, "ang1": 200, "ang2": 20, "a": 6, "cote": -1},
       {"type": "segment", "nom": "c", "x1": -30, "y1": 90, "x2": -10, "y2": 160, "a": 3, "cote": 1}]
EFF = {"N": 12, "Vx": 7, "Vy": -9, "Mx": 3, "My": -2, "Mz": 4}
REF = (15.0, -20.0, 60.0)
rb = ET.verifier(cas8(GEO, EFF, xR=REF[0], yR=REF[1], zR=REF[2]))
o = oracle(GEO, (7e3, -9e3, 12e3), (3e6, -2e6, 4e6), REF)
pb = rb["proprietes"]
chk("géométrie SANS symétrie (deux segments, un arc 200° → 20°, gorges 4, 6, 3) : A, G, I_x, I_y, I_xy contre l'oracle (10⁻⁷)",
    all(pres(pb[k], o[k2], 1e-7) for k, k2 in (("A_w", "A"), ("xG", "xG"), ("yG", "yG"), ("Ix", "Ix"), ("Iy", "Iy"), ("Ixy", "Ixy"))), (pb, o))
bl = rb["bilans"]
chk(f"les bilans normalisés des six composantes : force {bl['force']:.1e}, moment {bl['moment']:.1e} (≤ 10⁻⁹), « ok »",
    bl["ok"] and bl["force"] <= 1e-9 and bl["moment"] <= 1e-9 and vpres(bl["F"], [7e3, -9e3, 12e3], 1e-12), bl)
ok_par = all(vpres(row["F_integre"], o["par"][i][0], 1e-7, 1e-6) and vpres(row["M_G_integre"], o["par"][i][1], 1e-7, 1e-3)
             for i, row in enumerate(rb["cordons"]))
chk("les résultantes F_x, F_y, F_z de CHAQUE cordon et leur moment en G = l'oracle (Simpson, 2 001 points ; 10⁻⁷)", ok_par,
    [(row["F_integre"], o["par"][i][0]) for i, row in enumerate(rb["cordons"])])
chk("… et la somme des résultantes = F, la somme des moments en G = M_G (de l'oracle)",
    vpres(bl["F_integre"], [7e3, -9e3, 12e3], 1e-9, 1e-6) and vpres(bl["M_G_integre"], list(o["MG"]), 1e-7, 1e-3), (bl, o["MG"]))
rc = ET.verifier(cas8(C, {"Mz": 5}))
chk("un COUPLE pur (M_z 5 kN·m, F = 0) : échelle des forces M/ρ, résidus ≤ 10⁻⁹ ; les résultantes des cordons se compensent",
    rc["bilans"]["ok"] and rc["bilans"]["echelle_force"] > 0 and vpres(rc["bilans"]["F_integre"], [0, 0, 0], 0, 1e-6), rc["bilans"])
r0 = ET.verifier(cas8(C, {}))
chk("ZÉRO charge : zéro sollicitation (taux 0, flux 0), bilans faits, l'échelle des flèches absente",
    r0["taux_max"] == 0.0 and all(s["q_n"] == 0.0 for s in r0["stations"]) and r0["bilans"]["ok"] and r0["echelle_q"] is None, r0["taux_max"])
ang = math.radians(30.0)


def tourner(p, dx=1000.0, dy=-500.0):
    return (p[0] * math.cos(ang) - p[1] * math.sin(ang) + dx, p[0] * math.sin(ang) + p[1] * math.cos(ang) + dy)


CR = []
for el in CS:
    (x1, y1), (x2, y2) = tourner((el["x1"], el["y1"])), tourner((el["x2"], el["y2"]))
    CR.append(dict(el, x1=x1, y1=y1, x2=x2, y2=y2))
Rr = tourner((0.0, 0.0))
rr = ET.verifier(cas8(CR, {"Vx": 50 * math.sin(ang), "Vy": -50 * math.cos(ang), "Mz": 5}, ec="directionnelle", xR=Rr[0], yR=Rr[1]))
gG = tourner((rs["proprietes"]["xG"], rs["proprietes"]["yG"]))
qb = next((c for c in rr["critiques"] if math.hypot(c["point"][0] - tourner((-45.0, -100.0))[0], c["point"][1] - tourner((-45.0, -100.0))[1]) < 1e-6), {})
qrot = (b_["q"][0] * math.cos(ang) - b_["q"][1] * math.sin(ang), b_["q"][0] * math.sin(ang) + b_["q"][1] * math.cos(ang))
chk("ROTATION de 30° + translation (+1 000 ; −500) du C synthétique, de ses charges et de R : J, |q|, taux identiques ; G suit ; q tourne de "
    "30° ; I_xy ≠ 0", pres(rr["proprietes"]["J"], rs["proprietes"]["J"], 1e-9) and pres(rr["taux_max"], rs["taux_max"], 1e-9)
    and vpres([rr["proprietes"]["xG"], rr["proprietes"]["yG"]], list(gG), 1e-12) and abs(rr["proprietes"]["Ixy"]) > 1e3
    and vpres(qb.get("q", [0, 0])[:2], list(qrot), 1e-9) and rr["bilans"]["ok"], (rr["proprietes"], qb.get("q"), qrot))
vrai = MC.transport


def transport_double(g, e):
    t_ = vrai(g, e)
    t_["M_G"] = [2 * x for x in t_["M_G"]]
    return t_


MC.transport = transport_double
try:
    rx = ET.verifier(cas8(C, {"Vy": -32.5}))
finally:
    MC.transport = vrai
chk("mutation : le transport rendu DOUBLE (le défaut de la priorité 0 : bilan = 2·M_G) — les contrôles du transport rougissent",
    not pres(rx["torseur"]["M_G"][2], 11.88466e6, 1e-6), rx["torseur"]["M_G"])

# ====================================================================== 3. deux plats
print("\n=== 3. Deux plats, un de chaque côté de l'âme ===")
CP = PR.prereglage("c_gauche", {"l_haut": 150, "l_bas": 150, "h": 200, "x_v": 410, "a_haut": 10, "a_vert": 10, "a_bas": 10})


def deux(eff, dp, **p):
    c = cas8(CP["elements"], eff, **p)
    c["params"]["deux_plats"] = dp
    return ET.verifier(c)


r_un = ET.verifier(cas8(CP["elements"], {"Vy": -65}))
r_s = deux({"Vy": -65}, {"mode": "symetrie", "symetrie_etablie": True})
chk("sans réglage « deux plats », AUCUN ÷ 2 implicite : V_y −65 kN sur le groupe → 2 × 22,144 %",
    pres(r_un["taux_max"], 2 * 0.2214428, 1e-6) and r_un["deux_plats"] is None, r_un["taux_max"])
chk("2 plats, symétrie ÉTABLIE : chaque plat sous ½ (V_y −32,5 kN) → 22,144 % ; le résultat dit la charge TOTALE (−65) ET par plat (−32,5)",
    pres(r_s["taux_max"], 0.2214428, 1e-6) and r_s["deux_plats"]["total"]["efforts"]["Vy"] == -65
    and r_s["deux_plats"]["par_plat"][0]["efforts"]["Vy"] == -32.5 and r_s["deux_plats"]["mode"] == "symetrie", r_s["deux_plats"])
r_n = deux({"Vy": -65}, {"mode": "symetrie"})
chk("symétrie NON déclarée : partage refusé, « à corriger », aucun taux, la proposition « efforts de chaque plat » (½ dans le plan)",
    r_n["statut"] == ET.A_CORRIGER and r_n["taux_max"] is None and "symétrie non déclarée" in r_n["deux_plats"]["refus"]
    and r_n["deux_plats"]["proposition"][0]["efforts"]["Vy"] == -32.5, r_n["deux_plats"])
r_N = deux({"Vy": -65, "N": 5}, {"mode": "symetrie", "symetrie_etablie": True})
chk("N = +5 kN (hors du plan de symétrie) : « Partage ½ refusé : N = +5 kN sort du plan de symétrie » ; la proposition laisse N à l'utilisateur",
    r_N["statut"] == ET.A_CORRIGER and "N = +5 kN sort du plan de symétrie" in r_N["deux_plats"]["refus"]
    and r_N["deux_plats"]["proposition"][1]["efforts"]["N"] == 0.0 and r_N["controles"][0]["cle"] == "deux_plats", r_N["deux_plats"]["refus"])
r_z = deux({"Vy": -65}, {"mode": "symetrie", "symetrie_etablie": True}, zR=50.0)
chk("V_y posé à z_R = 50 mm : M_x,G = −z_R·F_y = +3,25 kN·m hors du plan — partage refusé",
    r_z["statut"] == ET.A_CORRIGER and "M_x,G = +3,25 kN·m" in r_z["deux_plats"]["refus"], r_z["deux_plats"]["refus"])
r_p = deux({}, {"mode": "par_plat", "plats": [{"nom": "plat avant", "efforts": dict(Z8, Vy=-40)}, {"nom": "plat arrière", "efforts": dict(Z8, Vy=-25)}]})
chk("efforts de CHAQUE plat (−40 et −25 kN) : chacun vérifié, le plus chargé gouverne (« plat avant », 40/32,5 × 22,144 %), total −65",
    r_p["deux_plats"]["gouverne"] == "plat avant" and pres(r_p["taux_max"], 0.2214428 * 40 / 32.5, 1e-6)
    and r_p["deux_plats"]["total"]["efforts"]["Vy"] == -65 and len(r_p["deux_plats"]["par_plat"]) == 2, r_p["deux_plats"])
r_m = deux({}, {"mode": "par_plat", "plats": [{"nom": "plat avant", "efforts": dict(Z8, Vy=-40)}]})
chk("un seul bloc d'efforts : « à corriger » (deux blocs attendus)", r_m["statut"] == ET.A_CORRIGER, r_m["deux_plats"])

# ====================================================================== 4. le référentiel
print("\n=== 4. Le référentiel figé ===")
c3 = ET.nouveau_cas("C3")
r3 = ET.verifier(c3)
rf = r3["referentiel"]
chk("un cas neuf FIGE son référentiel : NBN EN 1993-1-8:2005 + AC:2009, ANB (γM2 = 1,25)",
    c3["referentiel"] == {"edition": "2005", "annexe": "ANB"} and rf["texte_edition"] == "NBN EN 1993-1-8:2005 + AC:2009"
    and "γM2 = 1,25" in rf["texte_annexe"], rf)
chk("le résultat dit nuances, épaisseurs, produits des DEUX pièces, f_u et β_w retenus, γM2",
    rf["pieces"]["A"]["nuance"] == "S235" and rf["pieces"]["A"]["t"] == 15.0 and rf["pieces"]["B"]["t"] == 10.0
    and rf["fu"] == 360.0 and rf["bw"] == 0.8 and rf["gamma_M2"] == 1.25, rf)
chk("à confirmer : le plafond σ⊥ (ANB, édition 2024) ; hors domaine : non coplanaire, fatigue, pièces flexibles",
    K.SOURCE_PLAFOND in rf["a_confirmer"] and len(rf["hors_domaine"]) == 3 and any("fatigue" in x for x in rf["hors_domaine"]), rf["a_confirmer"])
chk("la méthode du bureau : efforts de service non pondérés ; k en kgf/(mm·cm) et admissible = k·g/10 marqués « à confirmer » ; la lecture "
    "indicative f_vw,d/γF DISTINCTE (une division par 1,5 ne reconstitue pas une combinaison de service)",
    [h_["a_confirmer"] for h_ in rf["bureau"]] == [False, True, True] and "k·g/10" in rf["bureau"][2]["texte"]
    and "ne reconstitue pas" in rf["lecture_indicative"], rf["bureau"])
c24 = ET.nouveau_cas("C3")
c24["referentiel"] = {"edition": "2024"}
r24 = ET.verifier(c24)
chk("l'édition 2024 choisie : « applicabilité à confirmer : ANB et transition », une réserve ouverte (à vérifier), le calcul de 2005",
    r24["statut"] == ET.A_VERIFIER and any(c["cle"] == "edition" and c["etat"] == "manquant" for c in r24["controles"])
    and pres(r24["taux_max"], r3["taux_max"], 1e-15), (r24["statut"], [c["texte"] for c in r24["controles"] if c["cle"] == "edition"]))
cx = ET.nouveau_cas("C3")
cx["referentiel"] = {"edition": "1993"}
rx_ = ET.verifier(cx)
chk("une édition inconnue : refus nommé", rx_["statut"] == ET.IMPOSSIBLE and any("édition inconnue" in m for m in rx_["messages"]), rx_["messages"])

# ====================================================================== 5. les préréglages
print("\n=== 5. Les préréglages ===")
chk("sept tuiles (ligne, deux parallèles, C gauche, C droit, rectangle, tube, profilé) ; « Personnaliser » à part",
    set(PR.TUILES) == {"ligne", "paralleles", "c_gauche", "c_droit", "rectangle", "tube", "profil"}, list(PR.TUILES))
r3p = ET.verifier(cas8(CP["elements"], {"Vy": -32.5}))
CC = PR.prereglage("c_gauche", dict(CP["prereglage"]["dims"], passes="continue"))
r1p = ET.verifier(cas8(CC["elements"], {"Vy": -32.5}))
chk("le C du bureau en préréglage : trois passes (le défaut) L_eff 440, 22,144 % ; une passe continue 480, 20,508 % ; « gauche » candidat non soudé",
    pres(r3p["proprietes"]["l_total"], 440, 1e-12) and pres(r3p["taux_max"], 0.2214428, 1e-6) and pres(r1p["proprietes"]["l_total"], 480, 1e-12)
    and pres(r1p["taux_max"], 0.20508, 1e-4) and [b["soude"] for b in PR.bords(CP)] == [True, True, True, False], [b for b in PR.bords(CP)])
hz = copy.deepcopy(CP["elements"])
hz[1]["actif"] = False
rh = ET.verifier(cas8(hz, {"Vy": -32.5}))
vt = copy.deepcopy(CP["elements"])
vt[0]["actif"] = vt[2]["actif"] = False
rv = ET.verifier(cas8(vt, {"Vy": -32.5}))
rvm = ET.verifier(cas8(vt, {"My": 1}))
chk("les horizontales seules (la verticale décochée, ses données gardées) : G_x 335, M_z,G +10,8875 kN·m ; la verticale seule : 410, +13,325",
    pres(rh["proprietes"]["xG"], 335, 1e-12) and pres(rh["torseur"]["M_G"][2], 10.8875e6, 1e-12) and pres(rv["proprietes"]["xG"], 410, 1e-12)
    and pres(rv["torseur"]["M_G"][2], 13.325e6, 1e-12) and hz[1]["a"] == 10.0, (rh["proprietes"]["xG"], rv["proprietes"]["xG"]))
chk("la verticale seule sous M_y (autour de son propre axe) : REFUS, direction (0 ; 1)", rvm["statut"] == ET.IMPOSSIBLE
    and any("direction (0,00 ; 1,00)" in m for m in rvm["messages"]), rvm["messages"])
reg = copy.deepcopy(CP)
reg["elements"][1]["a"] = 6.0
reg["elements"][3]["actif"] = True
nv = PR.regenerer(reg, {"h": 300})
chk("régénérer (h 200 → 300) refait les bords et GARDE l'état de chacun (la verticale a 6, le côté ouvert soudé)",
    nv["elements"][1]["a"] == 6.0 and nv["elements"][3]["actif"] is True and nv["elements"][0]["y1"] == 150.0 and nv["prereglage"]["dims"]["h"] == 300,
    [(e["id"], e["a"], e["actif"]) for e in nv["elements"]])
arc = PR.prereglage("tube", {"profil": "CHS 88.9x8", "a": 4, "arcs": [{"centre": 90, "longueur": 40}]})
ra = ET.verifier(cas8(arc["elements"], {"Vx": 1}))
arc2 = PR.prereglage("tube", {"profil": "CHS 88.9x8", "a": 4, "arcs": [{"centre": 90, "longueur": 40}], "opposes": True})
ra2 = ET.verifier(cas8(arc2["elements"], {"Vx": 1}))
chk("tube, un arc de 40 mm centré sur +y : L_eff 32, A 128, y_G 43,4963 ; « × 2 opposés » : G au centre ; la paroi B lue au catalogue (t 8)",
    pres(ra["proprietes"]["A_w"], 128, 1e-12) and pres(ra["proprietes"]["yG"], 43.4963, 1e-6) and abs(ra2["proprietes"]["yG"]) < 1e-9
    and abs(ra2["proprietes"]["xG"]) < 1e-9 and arc["tB"] == 8.0, (ra["proprietes"], ra2["proprietes"]))
sh = PR.prereglage("tube", {"profil": "SHS 100x100x5", "a": 4})
rsh = ET.verifier(cas8(sh["elements"], {"Vx": 1}))
r6 = ET.verifier(ET.nouveau_cas("C6"))
chk("tube carré : quatre faces et quatre coins EXACTS, une passe fermée — mêmes A et J que le gabarit C6",
    len(sh["elements"]) == 8 and all(e["passe"] == "pourtour" for e in sh["elements"]) and pres(rsh["proprietes"]["A_w"], r6["proprietes"]["A_w"], 1e-12)
    and pres(rsh["proprietes"]["J"], r6["proprietes"]["J"], 1e-12), (rsh["proprietes"]["J"], r6["proprietes"]["J"]))
ipe = PR.prereglage("profil", {"profil": "IPE 200", "a": 5})
rip = ET.verifier(cas8(ipe["elements"], {"Vx": 1}))
h_, b2, tw, tf, rr_ = 200.0, 100.0, 5.6, 8.5, 12.0
perim = 2 * b2 + 4 * tf + 2 * (b2 - tw - 2 * rr_) + 2 * (h_ - 2 * tf - 2 * rr_) + 2 * math.pi * rr_
chk(f"le contour de l'IPE 200 (semelles, bouts, quatre congés r 12, âme), UNE passe fermée : périmètre {perim:.3f} mm, A = 5·périmètre",
    len(ipe["elements"]) == 16 and pres(rip["proprietes"]["l_total"], perim, 1e-12) and pres(rip["proprietes"]["A_w"], 5 * perim, 1e-12)
    and abs(rip["proprietes"]["xG"]) < 1e-9 and abs(rip["proprietes"]["yG"]) < 1e-9, (rip["proprietes"]["l_total"], perim))
app = PR.appliquer(ET.nouveau_cas("C3"), "ligne")
chk("une tuile GARDE la charge du cas ouvert (la console C3 : V 60 kN à e = 150 → V_y −60 kN au point (0 ; 0 ; 150)) et sa méthode",
    app["efforts"]["Vy"] == -60.0 and app["params"]["zR"] == 150.0 and app["methode"] == ET.nouveau_cas("C3")["methode"], (app["efforts"], app["params"]["zR"]))

# ====================================================================== 6. personnaliser
print("\n=== 6. « Personnaliser » : chaque gabarit devient des cordons libres EXACTS ===")


def ecart(c):
    r0 = ET.verifier(c)
    r1 = ET.verifier(PZ.personnaliser(c))
    p0, p1 = r0["proprietes"], r1["proprietes"]
    rho = math.sqrt(p0["J"] / p0["A_w"])
    e = [abs(p0[k] - p1[k]) / s_ for k, s_ in (("A_w", p0["A_w"]), ("xG", rho), ("yG", rho), ("Ix", p0["J"]), ("Iy", p0["J"]), ("Ixy", p0["J"]), ("J", p0["J"]))]
    e += [abs(r0["comparaison"][k] - r1["comparaison"][k]) / max(abs(r0["comparaison"][k]), 1e-300) for k in r0["comparaison"]]
    return max(e), r0, r1


VARIANTES = [("C1", {}), ("C1", {"troncons": {"n": 3, "l": 30}, "frontaux": 2, "retours": True}), ("C1", {"L_rec": 1200, "a": 4}),
             ("C2", {}), ("C2", {"jonction": "pleine"}), ("C2", {"jonction": "partielle", "p": 4, "tB": 12}),
             ("C2", {"jonction": "partielle", "p": 5, "tB": 10}),
             ("C3", {}), ("C3", {"troncons": {"n": 2, "l": 40}}), ("C3", {"jonction": "pleine"}),
             ("C4", {}), ("C4", {"cotes": ["gauche", "droite", "haut", "bas"], "troncons": {"n": 2, "l": 40}}),
             ("C5", {}), ("C5", {"jonction_semelles": "partielle", "p_f": 3}), ("C5", {"jonction_semelles": "partielle", "p_f": 3, "renfort_f": 2}),
             ("C5", {"jonction_semelles": "pleine", "jonction_ame": "partielle", "p_w": 3}), ("C5", {"troncons_semelles": {"n": 2, "l": 30}}),
             ("C6", {}), ("C6", {"profil": "CHS 88.9x8", "a": 4, "troncons": {"n": 4, "l": 40}}), ("C6", {"profil": "CHS 88.9x8", "jonction": "pleine"}),
             ("C6", {"profil": "CHS 88.9x8", "jonction": "partielle", "p": 3}), ("C6", {"troncons": {"n": 4, "l": 40}}),
             ("C6", {"jonction": "partielle", "p": 3}),
             ("C6", {"profil": "RHS 200x100x8", "repere": "chantier", "zR": 500, "inclinaison": {"axe": "Y", "angle": 30}, "_eff": {"FX": 3, "FZ": -2}}),
             ("C6", {"efforts_en": "G"}), ("C7", {}), ("C7", {"penetration": "partielle", "p": 4}), ("C7", {"penetration": "partielle", "p": 4, "deux_faces": False})]
pire, details = 0.0, []
for cfg, prm in VARIANTES:
    c = ET.nouveau_cas(cfg)
    prm = dict(prm)
    eff = prm.pop("_eff", None)
    c["params"].update(prm)
    if eff:
        c["efforts"].update(eff)
    e_, r0, r1 = ecart(c)
    pire = max(pire, e_)
    details.append((cfg, prm, f"{e_:.1e}", r0["statut"], r1["statut"]))
chk(f"{len(VARIANTES)} gabarits et variantes (défauts C1 … C7, tronçons, recouvrement long, pénétrations, pleines, tubes ronds et carrés, "
    f"repère du chantier incliné, torseur en G) : A, G, I, J et les quatre lectures à 10⁻⁹ près (pire {pire:.1e})", pire <= 1e-9, details)
chk("… et le même statut, gabarit par gabarit (C5 par tronçons excepté : chaque élément C8 dit son tronçon seul)",
    all(d[3] == d[4] for d in details if not (d[0] == "C5" and "troncons_semelles" in d[1])), [d for d in details if d[3] != d[4]])
c7 = PZ.personnaliser(dict(ET.nouveau_cas("C7"), params=dict(ET.nouveau_cas("C7")["params"], penetration="partielle", p=4)))
r7 = ET.verifier(c7)
chk("C7 à pénétration des deux faces : deux soudures au même tracé, FACES déclarées (« face 1 », « face 2 ») — admises, pas un doublon",
    [e["face"] for e in c7["params"]["elements"]] == ["face 1", "face 2"] and r7["doublons"] and r7["doublons"][0]["nature"] == "admis", r7["doublons"])
c6 = ET.nouveau_cas("C6")
c6["params"]["jonction"] = "pleine"
try:
    PZ.personnaliser(c6)
    refus = None
except ValueError as x:
    refus = str(x)
chk("ce qui ne se reprend pas est refusé en le NOMMANT (la pleine pénétration d'un tube carré)", refus is not None and "tube carré" in refus, refus)
# (04/12/2026) une pleine pénétration de cordons libres SANS l'épaisseur des pièces : pas de f_y (il dépend de l'épaisseur),
# refus nommé — avant, une exception de formatage (TypeError) interrompait la vérification sans verdict lisible
c8p = ET.nouveau_cas("C8")
c8p["params"]["elements"] = [{"type": "segment", "x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": 5.0, "cote": 1, "soudure": "pleine", "t": 10.0}]
c8p["efforts"] = {"N": 0, "Vx": 0, "Vy": -250, "Mx": 0, "My": 0, "Mz": 0}
try:
    r8p = ET.verifier(c8p)
except Exception as x:          # (le défaut d'avant : l'exception remonte)
    r8p = {"statut": None, "messages": [f"exception {type(x).__name__} : {x}"]}
chk("C8 pleine pénétration sans épaisseur des pièces : « Calcul impossible », la raison nommée (§4.7.1, épaisseurs A et B), aucun taux",
    r8p["statut"] == ET.IMPOSSIBLE and any(m.startswith("Refus : pleine pénétration (cordon 1) sans l'épaisseur des pièces") for m in r8p["messages"])
    and r8p.get("taux_max") is None, r8p["messages"])
c8p["params"].update({"tA": 10.0, "tB": 10.0})
r8p = ET.verifier(c8p)
eta_pleine = math.sqrt(3.0) * 250e3 / (10.0 * 200.0) / 235.0       # τ∥ = V/(t·l) au métal de base, f_y = 235 (t = 10), γM0 = 1
chk("… et avec tA = tB = 10 mm : la section t × l au métal de base, √3·V/(t·l)/f_y = 92,1304 %",
    r8p["statut"] == ET.CONFORME and abs(r8p["taux_max"] - eta_pleine) <= 1e-9 * eta_pleine, (r8p["statut"], r8p["taux_max"], eta_pleine))
c4 = PZ.personnaliser(ET.nouveau_cas("C4"))
c4["params"]["elements"][1]["actif"] = False
chk("un C4 personnalisé se modifie (le bord « haut » décoché : un autre résultat), son gabarit gardé pour le dessin",
    ET.verifier(c4)["taux_max"] != ET.verifier(ET.nouveau_cas("C4"))["taux_max"] and c4["params"]["gabarit"]["config"] == "C4", c4["params"]["gabarit"]["config"])

# ====================================================================== 7. actif, clés v2 à l'écran
print("\n=== 7. « actif » et les clés v2 gardées par l'écran ===")
e = S.nouvel_etat()
e["cas"][0] = cas8([dict(C[0], passe="C", piece="plat avant", id="haut"), dict(C[1], passe="C", actif=False), dict(C[2], passe="C")], {"Vy": -32.5})
e = S.normaliser(e)
els = ET.cas_actif(e)["params"]["elements"]
chk("la relecture de l'écran GARDE les clés v2 (passe, pièce, id, actif) — avant, elle les jetait",
    els[0].get("passe") == "C" and els[0].get("piece") == "plat avant" and els[0].get("id") == "haut" and els[1].get("actif") is False, els[:2])
S.modifier(e, ["params", "elements", "0", "x1", ], 250)
els = ET.cas_actif(e)["params"]["elements"]
chk("une saisie de coordonnée garde les clés v2 de la ligne", els[0].get("passe") == "C" and els[0]["x1"] == 250.0 and els[1].get("actif") is False, els[0])
msg = S.modifier(e, ["params", "elements", "1", "actif"], True)
chk("« actif » se saisit (la verticale recochée : elle soude de nouveau)", msg is None and ET.cas_actif(e)["params"]["elements"][1]["actif"] is True, msg)
msg = S.modifier(e, ["params", "elements", "2", "soudure"], "inconnue")
chk("un type de soudure inconnu est refusé à la saisie", msg is not None and "inconnu" in msg, msg)
bad = copy.deepcopy(e)
ET.cas_actif(bad)["params"]["elements"][0]["actif"] = "oui"
try:
    S.normaliser(bad)
    refus = None
except ValueError as x:
    refus = str(x)
chk("une note dont « actif » n'est pas une case est refusée (nommée)", refus is not None and "actif" in refus, refus)

# ====================================================================== 8. le flux d'une soudure à pénétration (RS5, 07/12/2026)
print("\n=== 8. le flux d'une soudure à PÉNÉTRATION : la soudure entière, pas sa ligne la plus chargée ===")
# (point ouvert de la relecture du 04/12/2026) une partielle p 6 de 200 mm et un cordon a 5, V_y −50 kN : ses trois lignes de
# Simpson (face p/6, milieu 2p/3, racine p/6) portent 1/6, 2/3, 1/6 du flux — la soudure entière, × 1,5 sa ligne du milieu
cp = cas8([{"type": "segment", "nom": "p", "x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": 6.0, "cote": 1, "soudure": "partielle"},
           {"type": "segment", "nom": "q", "x1": 80.0, "y1": -100.0, "x2": 80.0, "y2": 100.0, "a": 5.0, "cote": -1}], {"Vy": -50})
rp = ET.verifier(cp)


def _flux_soudure(r, nom):
    """L'oracle d'ici : la somme des flux des trois lignes à la même station, recalculée par le champ du moteur aux points
    des lignes (``Champ.q`` est déjà comparé à l'oracle du § 1)."""
    lignes = [c for c in r["cordons"] if c.get("chaine") == nom]
    G =(r["proprietes"]["xG"], r["proprietes"]["yG"])
    A, J = r["proprietes"]["A_w"], r["proprietes"]["J"]
    F, MG = r["torseur"]["F"], r["torseur"]["M_G"]
    out = []
    for f in (0.0, 0.5, 1.0):
        q = [0.0, 0.0, 0.0]
        for c in lignes:
            x = c["p1"][0] + f * (c["p2"][0] - c["p1"][0])
            y = c["p1"][1] + f * (c["p2"][1] - c["p1"][1])
            X, Y = x - G[0], y - G[1]
            q[0] += c["a"] * (F[0] / A - MG[2] / J * Y)
            q[1] += c["a"] * (F[1] / A + MG[2] / J * X)
        out.append(math.hypot(q[0], q[1]))
    return out


attendu = _flux_soudure(rp, "p")
chp = next(c for c in rp["chaines"] if c["nom"] == "p")
elp = next(e for e in rp["elements"] if e["nom"] == "p")
stp = [s for s in rp["stations"] if s["chaine"] == "p"]
chk(f"la sollicitation de la soudure p : q_max {chp['q_max']:.2f} N/mm = la somme de ses trois lignes ({max(attendu):.2f}) — avant 132,96, "
    "sa ligne du milieu (× 1,5 manquait)", pres(chp["q_max"], max(attendu)) and pres(elp["q_max"], max(attendu)) and pres(chp["q_max"], 199.44197496616124, 1e-9),
    (chp["q_max"], elp.get("q_max"), attendu))
chk("ses flèches : trois stations (pas neuf traits d'un tiers à deux tiers du flux), à la face, le flux de la soudure entière",
    len(stp) == 3 and all(s["cordon"] == "p (face)" for s in stp) and vpres([s["q_n"] for s in stp], attendu, 1e-9),
    [(s["cordon"], s["q_n"]) for s in stp])
chk("les taux n'en dépendent pas (chaque ligne vérifiée avec sa gorge) ; le cordon d'angle voisin est inchangé",
    rp["taux_texte"] == "16,2 %" and len([s for s in rp["stations"] if s["chaine"] == "q"]) == 3, rp["taux_texte"])
chk("chaque point vérifié porte la décomposition de son flux (q direct + q moment = q), celle de ses points critiques",
    all(vpres([p["q_direct"][i] + p["q_moment"][i] for i in range(3)], p["q"], 1e-12, 1e-9) for p in rp["points"])
    and all(vpres(rp["points"][c["id"]]["q"], c["q"], 1e-12) for c in rp["critiques"]), rp["points"][0].keys())
vrai_se = MC.soudures_entieres
MC.soudures_entieres = lambda sts, rows: sts
try:
    rmut = ET.verifier(cp)
finally:
    MC.soudures_entieres = vrai_se
chk("mutation « le flux de la ligne la plus chargée » (avant) : le contrôle rougit",
    not pres(next(c for c in rmut["chaines"] if c["nom"] == "p")["q_max"], max(attendu)), next(c for c in rmut["chaines"] if c["nom"] == "p")["q_max"])

print("\n=== 24/12/2026 · un effort normal centré n'a pas d'axe neutre (un résidu d'arrondi en traçait un à 10¹⁷ mm) ===")
# F_z = N seul, au centre de cordons symétriques : s = F_z/A partout, b = c = 0 à l'arrondi près (10⁻²⁰ avec 10 à 90 tronçons). La note traçait
# l'axe hors du papier et le nommait dans sa légende ; l'écran posait « face tendue » et « face comprimée » sur un joint tout entier tendu.
fautes, n_axes = [], 0
for cfg, params in (("C2", {"l": 600.0}), ("C2", {"l": 6000.0}), ("C2", {"l": 600.0, "jonction": "partielle", "p": 4.0}), ("C6", {"profil": "CHS 168.3x10"}), ("C5", {"profil": "HEB 300"})):
    for n in (0, 3, 10, 30, 40, 90):
        for N in (50.0, 100.0, 37.3):
            cas = ET.nouveau_cas(cfg)
            cas["params"].update(params, **({"troncons": {"n": n, "l": 60.0}} if n else {}))
            cas["efforts"] = dict({k: 0.0 for k in cas["efforts"]}, N=N)
            hp = ET.verifier(cas).get("hors_plan") or {}
            n_axes += 1
            if hp.get("axe_neutre") or hp.get("vers_traction"):
                fautes.append((cfg, params, n, N, hp["axe_neutre"]))
chk(f"N seul ({n_axes} soudures, continues et par 3 à 90 tronçons) : ni axe neutre ni côté tendu", not fautes, (len(fautes), fautes[:2]))
cas = ET.nouveau_cas("C8")
cas["efforts"] = dict({k: 0.0 for k in cas["efforts"]}, N=50.0, Mx=0.001)
chk("… et une vraie flexion, si petite soit-elle devant N, garde le sien", bool((ET.verifier(cas).get("hors_plan") or {}).get("axe_neutre")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:600])
sys.exit(1 if KO else 0)
