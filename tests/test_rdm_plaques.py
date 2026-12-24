# -*- coding: utf-8 -*-
"""Le moteur des PLAQUES RECTANGULAIRES (rdm/plaques.py, docs/site/BIBLIOTHEQUE_AUTRES.md § 4).

    /usr/bin/python3.12 tests/test_rdm_plaques.py

Ce que la suite prouve, par des contrôles INDÉPENDANTS des séries du moteur :
  1. les valeurs PUBLIÉES (Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, 2ᵉ éd., ν = 0,3) : copies
     nommées, avec leur tableau ;
  2. chaque solution VÉRIFIE le problème : D·∇⁴w = q à l'intérieur et les conditions de chaque bord (flèche, rotation,
     moment, effort tranchant de Kirchhoff), mesurés par DIFFÉRENCES FINIES sur la seule fonction w(x, y) — une fonction
     qui satisfait l'équation et toutes les conditions aux limites EST la solution (unicité) ;
  3. les méthodes s'accordent où elles se recouvrent : Navier = Lévy (plaque appuyée), Lévy = superposition (plaques de
     Lévy sans bord libre), Lévy en x = Lévy en y ;
  4. les limites de poutre (plaque très allongée), les symétries, la linéarité, les refus ;
  5. des mutations du moteur, que les contrôles 1 et 2 voient ;
  6. la RECHERCHE du maximum : chaque maximum publié est celui de la LECTURE DENSE du même champ (figée par
     outils/oracle_plaques.py), à rdm/plaques.BORNE_RECHERCHE près — dont quatre bosses en CRÊTE OBLIQUE (ELAA 1 × 6,
     LEAA 1 × 10, AALE 10 × 1, AAEL 5 × 1 : relecture du 17/12/2026) ; des champs connus (deux bosses, un sommet sur un
     bord) ; les recherches d'avant, remises, sont vues (dont l'affinage coordonnée par coordonnée, trois tours, qui ne
     remontait pas une crête oblique : ELAA 1 × 6, Mx 1,14·10⁻⁶ sous la lecture dense) ;
  7. le MOMENT DE TORSION (24/12/2026) : M_max est le plus grand moment PRINCIPAL de la plaque, jamais moins qu'une lecture
     indépendante du champ (les 26 jeux de bords calculés, a/b de 0,1 à 10) ; les forces de coin publiées ; l'ÉQUILIBRE de la
     plaque, coins compris. À la main, trois appuis et un bord libre (y = b), a = 2 m, b = 0,4 m, t = 30 mm, q = 200 kN/m²,
     ν = 0,3 : la charge fait q·a·b²/2 = 200 × 2 × 0,16/2 = 32,0 kN·m autour du bord y = 0, tenus par les deux petits côtés
     seuls ; leurs forces de coin (2·M_xy = 31,9 kN au bout du bord libre) en portent 2 × 31,9 × 0,4 = 25,5, soit 80 %.
     Donc |M_xy| ≈ 16 kN·m/m quand M_x et M_y ne passent pas 10,3 : au point (0,206 ; 0,342), M_x = 6,118, M_y = 1,234,
     M_xy = 14,225 → M = 3,676 + √(2,442² + 14,225²) = 18,11 kN·m/m, σ = 6 × 18,11 × 1000/30² = 120,7 MPa ; au coin
     (0 ; 0), M_xy = 16,85 → von Mises 6 × √3 × 16,85 × 1000/30² = 194,6 MPa. Avant : 10,28 et 68,5 MPa.
"""
import math
import os
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from rdm import plaques as PL  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def B(code):
    """« AAEL » → bords gauche (x = 0), droit (x = a), bas (y = 0), haut (y = b)."""
    return dict(zip(PL.COTES, code))


def calc(code, a=1.0, b=1.0, nu=0.3, q=1.0):
    return PL.calculer(a, b, B(code), q, 210000.0, nu, 10.0)


# ================================================================================================ 1 · valeurs publiées
print("=== 1 · Valeurs publiées (Timoshenko & Woinowsky-Krieger, ν = 0,3)")
# (nom, bords, a, b, {grandeur: (valeur publiée, tolérance absolue)}) — la tolérance est UNE unité du dernier chiffre publié ;
# DEUX pour deux moments d'encastrement (−0,0571 et −0,0697) : les tableaux de 1959 sont calculés avec peu de termes, et la
# solution du moteur, qui vérifie l'équation et les bords (contrôle 2), donne −0,05699 et −0,06984
PUBLIE = [
    ("tableau 8 — quatre bords appuyés, carrée", "AAAA", 1, 1, {"alpha": (0.00406, 1e-5), "bx": (0.0479, 1e-4), "by": (0.0479, 1e-4)}),
    ("tableau 8 — quatre bords appuyés, b/a = 2", "AAAA", 1, 2, {"alpha": (0.01013, 1e-5), "bx": (0.1017, 1e-4), "by": (0.0464, 1e-4)}),
    ("tableau 8 — quatre bords appuyés, b/a = 1,5", "AAAA", 1, 1.5, {"alpha": (0.00772, 1e-5), "bx": (0.0812, 1e-4), "by": (0.0498, 1e-4)}),
    ("tableau 35 — quatre bords encastrés, carrée", "EEEE", 1, 1, {"alpha": (0.00126, 1e-5), "enc_x0": (-0.0513, 1e-4), "enc_y0": (-0.0513, 1e-4)}),
    ("tableau 35 — quatre bords encastrés, b/a = 2", "EEEE", 1, 2, {"alpha": (0.00254, 1e-5), "enc_x0": (-0.0829, 1e-4), "enc_y0": (-0.0571, 2e-4),
                                                                   "bx": (0.0412, 1e-4), "by": (0.0158, 1e-4)}),
    ("tableau 29 — deux bords opposés appuyés, deux encastrés, carrée", "AAEE", 1, 1, {"alpha": (0.00192, 1e-5), "enc_y0": (-0.0697, 2e-4),
                                                                                    "bx": (0.0244, 1e-4), "by": (0.0332, 1e-4)}),
    ("tableau 30 — trois bords appuyés, un encastré, carrée", "AAEA", 1, 1, {"alpha_c": (0.0028, 1e-4), "enc_y0": (-0.084, 1e-3),
                                                                           "bx": (0.034, 1e-3), "by": (0.039, 1e-3)}),
    ("§ 46 — trois bords appuyés, un libre, carrée (milieu du bord libre)", "AAAL", 1, 1, {"lib_w": (0.01286, 1e-5), "lib_M": (0.112, 1e-3)}),
    ("§ 47 — deux appuyés, un encastré, le bord opposé libre, carrée", "AAEL", 1, 1, {"lib_w": (0.0113, 1e-4), "lib_M": (0.0972, 1e-4),
                                                                                    "enc_y0": (-0.119, 1e-3)}),
]
for nom, code, a, b, att in PUBLIE:
    r = calc(code, a, b)
    obt = {"alpha": r["w_max"]["alpha"], "alpha_c": r["centre"]["w"] * r["D"] / r["L"] ** 4, "bx": r["centre"]["beta_x"], "by": r["centre"]["beta_y"]}
    for e in r["encastrements"]:
        obt["enc_" + e["cote"]] = e["milieu"] / r["L"] ** 2
    for e in r["libres"]:
        obt["lib_w"], obt["lib_M"] = e["alpha"], e["beta"]
    ecarts = {k: (round(obt[k], 5), v) for k, (v, tol) in att.items() if abs(obt[k] - v) > tol * 1.01}
    chk(f"{nom} : " + ", ".join(f"{k} = {v}" for k, (v, _) in att.items()), not ecarts, ecarts)
# la plaque encastrée carrée : la valeur moderne du moment au centre (0,02291 ; le tableau 35 de 1959 porte 0,0231)
r = calc("EEEE")
chk("quatre bords encastrés, carrée : w = 0,0012653·q·a⁴/D, M_bord = −0,051334·q·a², M_centre = 0,022905·q·a² "
    "(Taylor & Govindjee, 2004 ; le tableau 35 arrondit le centre à 0,0231)",
    abs(r["w_max"]["alpha"] - 0.0012653) < 2e-7 and abs(r["encastrements"][0]["beta"] + 0.051334) < 2e-5 and abs(r["centre"]["beta_x"] - 0.022905) < 2e-6,
    (r["w_max"]["alpha"], r["encastrements"][0]["beta"], r["centre"]["beta_x"]))

# ================================================================================================ 2 · l'équation et les bords
print("\n=== 2 · Chaque solution vérifie D·∇⁴w = q et ses conditions aux limites (différences finies sur w seul)")


def residus(code, a, b, nu=0.3):
    """Les plus grands écarts, RELATIFS, de la solution au problème posé : équation (13 points), puis par bord la flèche,
    la rotation (encastré), le moment (appuyé, libre) et l'effort tranchant de Kirchhoff (libre). q = D = 1."""
    S = PL._resoudre_plaque(a, b, B(code), nu)
    w = lambda x, y: S.brut(x, y)["w"]                                                                   # noqa: E731
    L = min(a, b)
    h = L / 50.0
    ech_w = max(abs(w(a * i / 8, b * j / 8)) for i in range(9) for j in range(9)) or 1.0
    out = {"equation": 0.0}
    for fx, fy in ((0.5, 0.5), (0.3, 0.6), (0.7, 0.25), (0.2, 0.2), (0.8, 0.8)):
        x, y = fx * a, fy * b
        lap2 = (20 * w(x, y) - 8 * (w(x + h, y) + w(x - h, y) + w(x, y + h) + w(x, y - h))
                + 2 * (w(x + h, y + h) + w(x - h, y + h) + w(x + h, y - h) + w(x - h, y - h))
                + w(x + 2 * h, y) + w(x - 2 * h, y) + w(x, y + 2 * h) + w(x, y - 2 * h)) / h ** 4
        out["equation"] = max(out["equation"], abs(lap2 - 1.0))
    for cote in PL.COTES:
        typ = S.bords[cote]
        le_long_x = cote in ("y0", "yb")
        Lb = a if le_long_x else b
        pire = {"w": 0.0, "rotation": 0.0, "moment": 0.0, "tranchant": 0.0}
        for fs in (0.25, 0.5, 0.7):
            s = fs * Lb

            def pt(n_, t_=0.0):
                """Le point à la distance n_ du bord (vers l'intérieur), décalé de t_ le long du bord."""
                if cote == "y0":
                    return s + t_, n_
                if cote == "yb":
                    return s + t_, b - n_
                if cote == "x0":
                    return n_, s + t_
                return a - n_, s + t_
            # dérivées normales (vers l'intérieur) par différences décentrées d'ordre 4 ; dérivée tangentielle centrée d'ordre 4
            W = [w(*pt(k * h)) for k in range(7)]
            d1 = (-25 * W[0] + 48 * W[1] - 36 * W[2] + 16 * W[3] - 3 * W[4]) / (12 * h)
            d2 = (45 * W[0] - 154 * W[1] + 214 * W[2] - 156 * W[3] + 61 * W[4] - 10 * W[5]) / (12 * h ** 2)
            d3 = (-49 * W[0] + 232 * W[1] - 461 * W[2] + 496 * W[3] - 307 * W[4] + 104 * W[5] - 15 * W[6]) / (8 * h ** 3)

            def w_tt(n_):
                return (-w(*pt(n_, 2 * h)) + 16 * w(*pt(n_, h)) - 30 * w(*pt(n_)) + 16 * w(*pt(n_, -h)) - w(*pt(n_, -2 * h))) / (12 * h ** 2)
            wtt = w_tt(0.0)
            tt = [w_tt(k * h) for k in range(5)]
            wttn = (-25 * tt[0] + 48 * tt[1] - 36 * tt[2] + 16 * tt[3] - 3 * tt[4]) / (12 * h)        # la dérivée normale de w_tt
            if typ in ("A", "E"):
                pire["w"] = max(pire["w"], abs(W[0]) / ech_w)
            if typ == "E":
                pire["rotation"] = max(pire["rotation"], abs(d1) / (ech_w / L))
            if typ in ("A", "L"):
                pire["moment"] = max(pire["moment"], abs(d2 + nu * wtt) / (ech_w / L ** 2))
            if typ == "L":
                pire["tranchant"] = max(pire["tranchant"], abs(d3 + (2 - nu) * wttn) / (ech_w / L ** 3))
        for k, v in pire.items():
            out[f"{cote}:{k}"] = v
    return out


TOL = {"equation": 5e-3, "w": 1e-6, "rotation": 2e-3, "moment": 1e-2, "tranchant": 5e-2}
for code, a, b in (("AAAA", 1, 1.4), ("EEEE", 1, 1), ("EEEE", 1.6, 1), ("AAEE", 1, 1.3), ("EEAA", 1.2, 1), ("AAEA", 1, 1), ("EAAA", 1, 1.5),
                   ("AAAL", 1, 1), ("AALA", 1, 1.2), ("AAEL", 1, 1), ("AALE", 1.3, 1), ("AALL", 1, 0.8), ("LAAA", 1, 1), ("ELAA", 1, 1.2),
                   ("LLAA", 0.9, 1), ("EAEA", 1, 1), ("AEAE", 1, 1.4), ("EEEA", 1, 1), ("EAEE", 1.5, 1), ("AEEA", 1, 1.2)):
    rs = residus(code, a, b)
    faux = {k: f"{v:.1e}" for k, v in rs.items() if v > TOL[k.split(":")[-1]]}
    chk(f"{code} {a} × {b} : équation (écart {rs['equation']:.0e}) et conditions des quatre bords tenues", not faux, faux)

# ================================================================================================ 3 · méthodes
print("\n=== 3 · Les méthodes s'accordent où elles se recouvrent")
for a, b in ((1, 1), (1, 1.7), (2.2, 1)):
    r = calc("AAAA", a, b)
    nv = r["controles"]["navier"]
    chk(f"plaque appuyée {a} × {b} : Navier (double série) = Lévy au centre (w à {nv['ecart_w']:.0e}, M à {nv['ecart_M']:.0e})",
        nv["ecart_w"] < 1e-6 and nv["ecart_M"] < 1e-4, nv)
for code, a, b in (("AAEE", 1, 1), ("AAEA", 1, 1.3), ("EEAA", 1.4, 1), ("AEAA", 1, 1), ("AAAA", 1, 1.2)):
    S1 = PL._resoudre_plaque(a, b, B(code), 0.3)
    S2 = PL._resoudre_plaque(a, b, B(code), 0.3, forcer="superposition")
    pire = 0.0
    for fx, fy in ((0.5, 0.5), (0.3, 0.7), (0.8, 0.2)):
        c1, c2 = S1.champ(fx * a, fy * b), S2.champ(fx * a, fy * b)
        pire = max(pire, abs(c1["w"] - c2["w"]) / abs(c1["w"]), abs(c1["Mx"] - c2["Mx"]) / 0.05, abs(c1["My"] - c2["My"]) / 0.05)
    chk(f"{code} {a} × {b} : Lévy (méthode {S1.methode}) = superposition (méthode {S2.methode}), w et moments à {pire:.0e}",
        S1.methode == "levy" and S2.methode == "superposition" and pire < 2e-4, pire)
r1, r2 = calc("AAEL", 1, 1.3), calc("ELAA", 1.3, 1)
chk("la plaque tournée d'un quart de tour (Lévy en x ↔ Lévy en y) donne les mêmes coefficients",
    abs(r1["w_max"]["alpha"] - r2["w_max"]["alpha"]) < 1e-9 and abs(r1["centre"]["beta_x"] - r2["centre"]["beta_y"]) < 1e-9
    and abs(r1["encastrements"][0]["beta"] - r2["encastrements"][0]["beta"]) < 1e-9, (r1["w_max"]["alpha"], r2["w_max"]["alpha"]))
r1, r2 = calc("EAEA", 1, 1.4), calc("AEAE", 1, 1.4)
chk("plaque retournée (encastrements aux bords opposés) : même flèche maximale, au point symétrique",
    abs(r1["w_max"]["alpha"] - r2["w_max"]["alpha"]) < 1e-8 and abs(r1["w_max"]["x"] + r2["w_max"]["x"] - 1) < 1e-3
    and abs(r1["w_max"]["y"] + r2["w_max"]["y"] - 1.4) < 1e-3)

# ================================================================================================ 4 · limites, propriétés, refus
print("\n=== 4 · Limites de poutre, linéarité, refus")
r = calc("AAAA", 1, 8)
chk("plaque appuyée très allongée (b/a = 8) : la bande sur deux appuis — w = 5/384·q·a⁴/D, M = q·a²/8",
    abs(r["centre"]["w"] * r["D"] - 5 / 384) < 2e-5 and abs(r["centre"]["Mx"] - 1 / 8) < 2e-4, (r["centre"]["w"] * r["D"], r["centre"]["Mx"]))
r = calc("EEAA", 1, 8)
chk("bande encastrée (longs bords encastrés, b/a = 8) : w = 1/384·q·a⁴/D, M_enc = −q·a²/12, M_centre = q·a²/24",
    abs(r["centre"]["w"] * r["D"] - 1 / 384) < 2e-5 and abs(r["encastrements"][0]["milieu"] + 1 / 12) < 2e-4 and abs(r["centre"]["Mx"] - 1 / 24) < 2e-4,
    (r["centre"]["w"] * r["D"], r["encastrements"][0]["milieu"], r["centre"]["Mx"]))
r = calc("AALL", 1, 1, nu=0.0)
chk("deux bords appuyés, deux libres, ν = 0 : flexion cylindrique — exactement la poutre (5/384, 1/8) en tout point",
    abs(r["centre"]["w"] * r["D"] - 5 / 384) < 1e-9 and abs(r["libres"][0]["w"] * r["D"] - 5 / 384) < 1e-9 and abs(r["centre"]["Mx"] - 1 / 8) < 1e-9
    and abs(r["centre"]["My"]) < 1e-9, (r["centre"]["w"] * r["D"], r["centre"]["My"]))
r1, r3 = calc("EAEL", 1, 1, q=1.0) if False else calc("AAEL"), calc("AAEL", q=3.0)
chk("linéarité : q × 3 → flèches et moments × 3, coefficients inchangés",
    abs(r3["w_max"]["valeur"] - 3 * r1["w_max"]["valeur"]) < 1e-12 and abs(r3["centre"]["Mx"] - 3 * r1["centre"]["Mx"]) < 1e-12
    and abs(r3["w_max"]["alpha"] - r1["w_max"]["alpha"]) < 1e-12)
rn = calc("AAEL", q=-2.0)
chk("charge vers le haut : flèche et moments changent de signe, coefficients inchangés",
    rn["w_max"]["valeur"] < 0 and abs(rn["w_max"]["alpha"] - r1["w_max"]["alpha"]) < 1e-12 and abs(rn["centre"]["Mx"] + 2 * r1["centre"]["Mx"]) < 1e-12)
r = PL.calculer(2.0, 3.0, B("AAAA"), 5.0, 210000.0, 0.3, 12.0)
D_main = 210000.0 * 12.0 ** 3 / (12 * (1 - 0.09)) * 1e-6
chk("unités : D = E·t³/(12·(1 − ν²)) = 33,23 kN·m (210 000 MPa, 12 mm) ; σ = 6·M/t² ; w = α·q·L⁴/D (calcul à la main)",
    abs(r["D"] - D_main) < 1e-9 and abs(D_main - 33.2308) < 1e-3 and abs(r["sigma_max"] - 6 * r["M_abs_max"] * 1000 / 144) < 1e-9
    and abs(r["w_max"]["valeur"] - r["w_max"]["alpha"] * 5.0 * 2.0 ** 4 / D_main) < 1e-12, (r["D"], r["sigma_max"]))
chk("avertissements : flèche > t/2 signalée (hors petites flèches) ; plaque épaisse (t > L/10) signalée",
    "grande_fleche" in r["avertissements"] and "epaisse" in PL.calculer(0.5, 0.5, B("AAAA"), 1.0, 210000.0, 0.3, 80.0)["avertissements"]
    and not PL.calculer(1.0, 1.0, B("AAAA"), 1.0, 210000.0, 0.3, 20.0)["avertissements"], r["avertissements"])
for code, mot in (("ELLL", "libre"), ("EAEL", "libre"), ("EELE", "libre"), ("LLLL", "libres"), ("ALEA", "libre"), ("ELAL", "libres")):
    try:
        calc(code)
        chk(f"refus : {code}", False, "accepté")
    except PL.NonPrisEnCharge as ex:
        chk(f"refus dit : {code} — {str(ex)[:60]}…", mot in str(ex) and "Lévy" in str(ex))
for nom, args in (("a nul", (0.0, 1.0, B("AAAA"), 1.0, 210000.0, 0.3, 10.0)), ("ν = 0,5", (1.0, 1.0, B("AAAA"), 1.0, 210000.0, 0.5, 10.0)),
                  ("bord inconnu", (1.0, 1.0, B("AAAX"), 1.0, 210000.0, 0.3, 10.0)), ("rapport 20", (20.0, 1.0, B("AAAA"), 1.0, 210000.0, 0.3, 10.0)),
                  ("q non fini", (1.0, 1.0, B("AAAA"), float("inf"), 210000.0, 0.3, 10.0))):
    try:
        PL.calculer(*args)
        chk(f"refus : {nom}", False, "accepté")
    except PL.ErreurDonnees as ex:
        chk(f"refus : {nom} ({ex})", True)


def fleche(a, b):
    """La flèche maximale (mm) d'une plaque sur quatre appuis, 5 kN/m² et 10 mm ; None quand elle est refusée."""
    try:
        return PL.calculer(a, b, B("AAAA"), 5.0, 210000.0, 0.3, 10.0)["w_max"]["valeur"]
    except PL.ErreurDonnees:
        return None


# (3 / 0,3 vaut 10,000000000000002 en binaire : la plaque de 0,30 × 3,00 m était refusée, celle de 3,00 × 0,30 m calculée ; 10 × 0,36 vaut
#  3,5999999999999996, moins que 3,6 : la borne a donc une tolérance)
bornes = [(0.3, 3.0), (0.36, 3.6), (0.57, 5.7), (0.7, 7.0)]
couples = [(fleche(a, b), fleche(b, a)) for a, b in bornes]
chk("rapport des côtés 1 à 10, bornes comprises et dans les deux sens : 0,3 × 3, 0,36 × 3,6, 0,57 × 5,7 et 0,7 × 7 m, la même flèche ; 1 × 10,01 m refusé dans les deux sens",
    all(u and v and abs(u / v - 1) < 1e-6 for u, v in couples) and fleche(1.0, 10.01) is None and fleche(10.01, 1.0) is None, (bornes, couples))
compte = {"levy": 0, "superposition": 0, "refus": 0}
for c in (x + y + z + t for x in "AEL" for y in "AEL" for z in "AEL" for t in "AEL"):
    try:
        compte[PL.classer(B(c))] += 1
    except PL.NonPrisEnCharge:
        compte["refus"] += 1
# (à la main : sans bord libre 2⁴ = 16 plaques, dont 4 + 4 − 1 = 7 de Lévy → 9 par superposition ; avec bord libre, Lévy
#  demande deux bords opposés appuyés : (3² − 2²) × 2 = 10 ; reste 81 − 17 − 9 = 55)
chk("les 81 combinaisons de bords : 17 par Lévy, 9 par superposition, 55 refusées (bord libre sans deux voisins appuyés) — aucune sans réponse",
    compte == {"levy": 17, "superposition": 9, "refus": 55}, compte)

# ================================================================================================ 5 · mutations
print("\n=== 5 · Mutations (les contrôles 1 et 2 doivent les voir)")
src = open(os.path.join(RACINE, "rdm", "plaques.py"), encoding="utf-8").read()
MUT = [
    ("bord libre : (2 − ν) devenu (1 − ν) dans l'effort tranchant", "d3[k] - (2 - nu) * a2 * d1[k]", "d3[k] - (1 - nu) * a2 * d1[k]", ("AAAL", 1, 1), "tranchant"),
    ("bord libre : moment sans le terme en ν", "[d2[k] - nu * a2 * f[k] for k in range(4)], nu * a2 * p)", "[d2[k] for k in range(4)], 0.0)", ("AAAL", 1, 1), "moment"),
    ("bord encastré : rotation remplacée par la courbure", 'return [(f, -p), (d1, 0.0)]', 'return [(f, -p), (d2, 0.0)]', ("AAEA", 1, 1), "rotation"),
    ("solution de la bande : 4/π⁵ devenu 4/π⁴", "p = 4.0 * Ls ** 4 / (math.pi ** 5 * mm ** 5)", "p = 4.0 * Ls ** 4 / (math.pi ** 4 * mm ** 5)", ("AAEA", 1, 1), "w"),
    ("superposition : couplage des bords perpendiculaires au carré manquant", "g = sg * be[n] * (2.0 / a) * al[k] / (al[k] ** 2 + be[n] ** 2) ** 2",
     "g = sg * be[n] * (2.0 / a) * al[k] / (al[k] ** 2 + be[n] ** 2)", ("EEEE", 1, 1), "rotation"),
    ("superposition : signe du bord opposé perdu", "A[li][idx[(\"xa\", n)]] -= g * (-1.0) ** h", "A[li][idx[(\"xa\", n)]] -= g", ("EEEE", 1, 1.3), "rotation"),
]
espace_test = {"B": B, "math": math}
for nom, avant, apres, (code, a, b), quoi in MUT:
    assert src.count(avant) == 1, nom
    espace = {"__name__": "rdm_plaques_mute"}
    exec(compile(src.replace(avant, apres), "plaques_mute.py", "exec"), espace)
    reel = PL._resoudre_plaque
    try:
        PL._resoudre_plaque = espace["_resoudre_plaque"]
        try:
            rs = residus(code, a, b)
            vu = any(v > TOL[k.split(":")[-1]] for k, v in rs.items() if k.split(":")[-1] == quoi or k == "equation")
        except ArithmeticError:
            vu = True
    finally:
        PL._resoudre_plaque = reel
    chk(f"mutation « {nom} » : le contrôle de {quoi} la voit ({code})", vu)
chk("après les mutations, le moteur est revenu (0,00406)", abs(calc("AAAA")["w_max"]["alpha"] - 0.00406) < 1e-5)

import subprocess  # noqa: E402

sonde = ("import sys\nclass R:\n    def find_spec(self, n, p=None, t=None):\n"
         "        if n.split('.')[0] in ('numpy','scipy','streamlit','matplotlib','reportlab','pandas'):\n"
         "            raise ImportError(n)\nsys.meta_path.insert(0, R())\n"
         f"sys.path.insert(0, {RACINE!r})\nfrom rdm import plaques as P\n"
         "print(round(P.calculer(1.0, 1.0, dict(zip(P.COTES, 'EEEE')), 1.0, 210000.0, 0.3, 10.0)['w_max']['alpha'], 5))")
rr = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True)
chk("le moteur charge et résout sans numpy ni scipy (bibliothèque standard seule)", rr.returncode == 0 and rr.stdout.strip() == "0.00127", rr.stderr[-300:])

# ================================================================================================ 6 · la recherche du maximum
print("\n=== 6 · La RECHERCHE du maximum, contre la lecture dense du même champ")
# La référence est figée dans tests/donnees/plaques_maxima_denses.json par outils/oracle_plaques.py (lancé à la main, hors
# suite : numpy n'y sert pas, c'est la durée) : le MÊME champ lu sur 201 × 201 points, bords compris, chaque maximum local
# affiné ; le long d'un bord, 2 001 points. Ce qu'on éprouve est la RECHERCHE (_maximum, _maximum_ligne), pas la série
# (contrôles 1 à 3). Chaque maximum publié doit être celui de la lecture dense à PL.BORNE_RECHERCHE près (relatif) : la
# recherche d'avant manquait le maximum posé SUR un bord libre (la section d'or rendait le milieu de son dernier
# intervalle, jamais un bord) et une ondulation d'encastrement entre deux points d'une grille de 33.
import json  # noqa: E402

import hashlib  # noqa: E402

DENSE = json.load(open(os.path.join(RACINE, "tests", "donnees", "plaques_maxima_denses.json"), encoding="utf-8"))
with open(os.path.join(RACINE, "outils", "oracle_plaques.py"), "rb") as fh_:
    emp_oracle = hashlib.sha256(fh_.read()).hexdigest()
chk("la lecture dense figée est celle d'outils/oracle_plaques.py (l'empreinte sha256 du fichier)",
    DENSE.get("empreinte_oracle_py") == emp_oracle, f"{DENSE.get('empreinte_oracle_py')} ≠ {emp_oracle} : relancer l'oracle")


def ecarts_denses(mod, cas):
    """[(écart relatif, quoi)] du maximum publié par le module ``mod`` (ses noms) à la lecture dense de ``cas`` ; positif : la
    recherche rend MOINS que la lecture dense (le défaut non conservatif). Un maximum nul (My à ν = 0) se rapporte à
    l'échelle."""
    r = mod["calculer"](cas["a"], cas["b"], B(cas["bords"]), cas["q"], cas["E"], cas["nu"], cas["t"])
    arm = mod["armatures"](r)
    out = []
    for comp, cle, pub in [(c, k, r[k]["valeur"]) for c, k in (("w", "w_max"), ("Mx", "Mx_max"), ("My", "My_max"))] + [
            ("M1", "M_max", abs(r["M_max"]["valeur"])), ("Mxy", "Mxy_max", r["Mxy_max"]["valeur"]), ("vm", "von Mises", mod["von_mises"](r)["valeur"]),
            ("ax", "|Mx| + |Mxy|", arm["x"]["valeur"]), ("ay", "|My| + |Mxy|", arm["y"]["valeur"])]:
        ref = cas[comp]["valeur"]
        ech = abs(r["w_max"]["valeur"]) if comp == "w" else r["M_abs_max"]
        out.append(((ref - pub) * (1.0 if ref >= 0 else -1.0) / max(abs(ref), 1e-9 * ech), cle))
    for e in r["encastrements"]:
        ref = cas["encastrements"][e["cote"]]["valeur"]
        out.append(((abs(ref) - abs(e["valeur"])) / abs(ref), "encastrement " + e["cote"]))
    for li in r["libres"]:
        ref = cas["libres"][li["cote"]]["w"]
        out.append(((abs(ref) - abs(li["w"])) / abs(ref), "bord libre " + li["cote"]))
    assert len(out) == 8 + len(cas["encastrements"]) + len(cas["libres"]), cas["nom"]
    return out


pire, pire_arm = (0.0, "", ""), (0.0, "", "")
for cas in DENSE["cas"]:
    ec = [x for x in ecarts_denses(vars(PL), cas) if " + " not in x[1]]
    e, quoi = max(ec, key=lambda t: abs(t[0]))
    chk(f"{cas['nom']} : {len(ec)} maximums publiés = la lecture dense (pire {e:+.1e}, {quoi})", abs(e) <= PL.BORNE_RECHERCHE, ec)
    pire = max(pire, (abs(e), cas["nom"], quoi))
    pire_arm = max(pire_arm, max((abs(x), cas["nom"], q) for x, q in ecarts_denses(vars(PL), cas) if " + " in q))
chk(f"la borne écrite tient : pire écart {pire[0]:.1e} ({pire[1]}, {pire[2]}) ≤ BORNE_RECHERCHE = {PL.BORNE_RECHERCHE:g}",
    len(DENSE["cas"]) >= 26 and pire[0] <= PL.BORNE_RECHERCHE)
chk(f"les moments des armatures, |M| + |M_xy| : pire écart {pire_arm[0]:.1e} ({pire_arm[1]}, {pire_arm[2]}) ≤ BORNE_ARMATURES = {PL.BORNE_ARMATURES:g}",
    pire_arm[0] <= PL.BORNE_ARMATURES)
r = PL.calculer(1.0, 1.0, B("AAAL"), 10.0, 210000.0, 0.3, 200.0)
chk("AAAL 1 × 1 : la flèche maximale est lue SUR le bord libre (y = b), au milieu, et c'est celle du bord libre",
    r["w_max"]["y"] == 1.0 and abs(r["w_max"]["x"] - 0.5) < 1e-9 and r["w_max"]["valeur"] == r["libres"][0]["w"], r["w_max"])


# la FORME de la recherche, sur des champs CONNUS : deux bosses ; la plus haute (1,02) est étroite et tombe entre quatre
# points de la grille, où elle ne paraît que 0,21 ; l'autre (1,00) est lue sur un point de la grille. Le maximum est 1,02,
# au centre de la bosse étroite — une recherche qui n'affine que le meilleur point de la grille rend 1,00.
def bosses(x, y):
    return math.exp(-((x - 0.25) ** 2 + (y - 0.25) ** 2) / 0.02) + 1.02 * math.exp(-((x - 0.725) ** 2 + (y - 0.725) ** 2) / 0.0008)


def bosses_ligne(n):
    """Sur [0 ; 1] et une grille de n pas : la bosse étroite (1,02) centrée au milieu d'un pas, vue à 0,47 sur ses deux
    points voisins ; l'autre (1,00) en s = 0,25."""
    c = (round(0.73 * n) + 0.5) / n
    return (lambda s: math.exp(-(s - 0.25) ** 2 / 0.02) + 1.02 * math.exp(-(s - c) ** 2 / ((0.5 / n) ** 2 / 0.76))), c


def au_bord(x, y):
    """Une bosse posée SUR le bord y = 1, son sommet en x = 0,7125, entre deux points de la grille : le maximum (2) est sur
    le bord, et la recherche doit l'y lire (y = 1 exactement)."""
    return math.exp(-(x - 0.7125) ** 2 / 0.02) * (1.0 + y)


def crete(x, y):
    """Une CRÊTE OBLIQUE étroite (à 45°, mille fois plus raide en travers que le long d'elle) : son sommet (1) en
    (0,615 ; 0,385), entre les points de la grille. Les seules recherches en x et en y y avancent à petits pas, sans la
    remonter (8·10⁻⁴ sous le sommet) : la direction conjuguée la remonte en un cycle (17/12/2026)."""
    return 1.0 - 1000.0 * (x - y - 0.23) ** 2 - (x + y - 1.0) ** 2


def forme_vue(mod):
    """[(ce qui est faux, détail)] de la recherche du module ``mod`` sur les champs connus ; vide si elle est sûre."""
    faux = []
    G = [[au_bord(i / 20, j / 20) for i in range(21)] for j in range(21)]
    v, x, y = mod["_maximum"](au_bord, 1.0, 1.0, G)
    if not (abs(v - 2.0) < 1e-12 and y == 1.0 and abs(x - 0.7125) < 1e-4):
        faux.append(("au bord", (v, x, y)))
    G = [[bosses(i / 20, j / 20) for i in range(21)] for j in range(21)]
    v, x, y = mod["_maximum"](bosses, 1.0, 1.0, G)
    if not (abs(v - bosses(0.725, 0.725)) < 1e-9 and abs(x - 0.725) < 1e-4 and abs(y - 0.725) < 1e-4):
        faux.append(("plaque", (v, x, y)))
    G = [[crete(i / 20, j / 20) for i in range(21)] for j in range(21)]
    v, x, y = mod["_maximum"](crete, 1.0, 1.0, G)
    if not (abs(v - 1.0) < 1e-9 and abs(x - 0.615) < 1e-4 and abs(y - 0.385) < 1e-4):
        faux.append(("crête", (v, x, y)))
    g, c = bosses_ligne(mod["N_BORD"])
    s, vs = mod["_maximum_ligne"](g, 1.0)
    if not (abs(vs - g(c)) < 1e-9 and abs(s - c) < 1e-4):
        faux.append(("bord", (s, vs, c)))
    return faux


chk("champs connus : de deux bosses, la plus haute, étroite, entre les points de la grille, est trouvée — sur la plaque"
    " (1,02 en (0,725 ; 0,725)) et le long d'un bord ; le sommet d'une bosse posée sur un bord est lu SUR le bord (2, y = 1) ;"
    " une crête oblique étroite est remontée (1 en (0,615 ; 0,385))",
    forme_vue(vars(PL)) == [], forme_vue(vars(PL)))

# la recherche d'AVANT (f946767), remise dans une copie du module : les contrôles ci-dessus doivent la voir
ORIGINE_OR = '''def _or(f, u, v, it=40):
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = v - g * (v - u), u + g * (v - u)
    fc, fd = f(c), f(d)
    for _ in range(it):
        if fc > fd:
            v, d, fd = d, c, fc
            c = v - g * (v - u)
            fc = f(c)
        else:
            u, c, fc = c, d, fd
            d = u + g * (v - u)
            fd = f(d)
    return (u + v) / 2.0


'''
ORIGINE_MAXIMUM = '''def _maximum(f, a, b, grille):
    n = len(grille) - 1
    _, i, j = max((grille[j][i], i, j) for j in range(n + 1) for i in range(n + 1))
    x, y = a * i / n, b * j / n
    hx, hy = a / n, b / n
    for _ in range(2):
        x = _or(lambda s: f(s, y), max(0.0, x - hx), min(a, x + hx), 22)
        y = _or(lambda s: f(x, s), max(0.0, y - hy), min(b, y + hy), 22)
    return f(x, y), x, y


'''
# l'affinage de 74bdead (lot DH, étape 2) : coordonnée par coordonnée, trois tours — une crête oblique n'est pas remontée
ORIGINE_DH_MAXIMUM = '''def _maximum(f, a, b, grille):
    n = len(grille) - 1
    hx, hy = a / n, b / n
    points = [(grille[j][i], i, j) for j in range(n + 1) for i in range(n + 1)]
    v0, i0, j0 = max(points)
    meilleur = (v0, a * i0 / n, b * j0 / n)
    locaux = [(v, i, j) for v, i, j in points
              if all(v >= grille[jj][ii] for jj in range(max(0, j - 1), min(n, j + 1) + 1) for ii in range(max(0, i - 1), min(n, i + 1) + 1))]
    for _v, i, j in _candidats(locaux):
        x, y = a * i / n, b * j / n
        for _ in range(3):
            x = _or(lambda s: f(s, y), max(0.0, x - hx), min(a, x + hx), ITERATIONS_OR)
            y = _or(lambda s: f(x, s), max(0.0, y - hy), min(b, y + hy), ITERATIONS_OR)
        v = f(x, y)
        if v > meilleur[0]:
            meilleur = (v, x, y)
    return meilleur


'''
ORIGINE_LIGNE = '''def _maximum_ligne(g, L):
    s = max((L * i / 32 for i in range(33)), key=g)
    s = _or(g, max(0.0, s - L / 32), min(L, s + L / 32), 30)
    return s, g(s)


'''


def remplacer(texte, debut, fin, nouveau):
    i, j = texte.index(debut), texte.index(fin)
    assert texte.count(debut) == 1 and texte.count(fin) == 1 and i < j, (debut, fin)
    return texte[:i] + nouveau + texte[j:]


src = open(os.path.join(RACINE, "rdm", "plaques.py"), encoding="utf-8").read()
CAS_DENSES = {c["nom"].split(" (")[0]: c for c in DENSE["cas"]}


def vu_dense(cle_cas, quoi):
    def voir(mod):
        ec = dict((q, e) for e, q in ecarts_denses(mod, CAS_DENSES[cle_cas]))
        return ec[quoi] > PL.BORNE_RECHERCHE, f"{cle_cas}, {quoi} : écart {ec[quoi]:+.1e}"
    return voir


def vu_forme(mod):
    faux = forme_vue(mod)
    return bool(faux), f"champs connus : {faux}"


ORIGINE = remplacer(src, "def _or(", "def _candidats(", ORIGINE_OR)
for nom, mute, voir in (
        ("la recherche d'origine (le meilleur point de la grille seul, la section d'or rendant le milieu de son intervalle)",
         remplacer(ORIGINE, "def _maximum(", "def _maximum_ligne(", ORIGINE_MAXIMUM), vu_dense("AAAL 1 × 1", "w_max")),
        ("la recherche d'origine le long d'un bord (33 points, le meilleur seul)",
         remplacer(ORIGINE, "def _maximum_ligne(", "# " + "=" * 96 + " la porte", ORIGINE_LIGNE), vu_dense("EAEA 4 × 1, ν = 0,45", "encastrement y0")),
        ("le seul meilleur maximum local affiné (CANDIDATS = 1)", src.replace("\nCANDIDATS = 3 ", "\nCANDIDATS = 1 ", 1), vu_forme),
        ("l'affinage coordonnée par coordonnée, trois tours (74bdead : la crête oblique d'ELAA 1 × 6 n'est pas remontée)",
         remplacer(src, "def _segment(", "def _maximum_ligne(", ORIGINE_DH_MAXIMUM), vu_dense("ELAA 1 × 6", "Mx_max")),
        # (Traitement de l'étape 2, le harnais SUIT l'affinage en 2D — rouge de la batterie du 17/12/2026 : ces deux mutations
        #  n'étaient plus vues.) Sans la direction conjuguée, les cycles resserrés finissent par rejoindre la crête
        #  d'ELAA 1 × 6 (−1,1·10⁻¹⁴) : la mutation se voit sur la crête oblique ÉTROITE des champs connus (8·10⁻⁴), où les
        #  seules recherches en x et en y n'avancent plus. « La section d'or sans ses bouts » n'est plus un défaut : chaque
        #  recherche de l'affinage rend le meilleur point lu, jamais moins que son départ (``_segment``), et le long d'un
        #  bord la grille est gardée — un sommet sur un bord, lu sur la grille, y reste (mesuré : champs connus exacts ; sur
        #  les 24 lectures denses, 7,3·10⁻¹² au pire, sous la borne) ; la mutation est retirée.
        ("l'affinage sans la direction conjuguée (les seules recherches en x et en y, cycle après cycle)",
         src.replace("            v, x, y = _segment(f, a, b, v, x, y, dx * k, dy * k)\n", "            pass\n", 1), vu_forme)):
    assert mute != src, nom
    espace = {"__name__": "rdm_plaques_mute"}
    exec(compile(mute, "plaques_mute.py", "exec"), espace)
    vu, detail = voir(espace)
    chk(f"mutation « {nom} » : vue ({detail})", vu, detail)

# ================================================================================================ 7 · le moment de torsion
print("\n=== 7 · Le moment de torsion, le moment principal, les forces de coin")
P1 = (2.0, 0.4, "AAAL", 200.0, 210000.0, 0.3, 30.0)                       # l'état à la main de l'en-tête


def plaque(mod, a, b, code, q, E, nu, t, **k):
    return mod["calculer"](a, b, B(code), q, E, nu, t, **k)


def lu_principal(c):
    """Le plus grand |moment| du champ ``c`` lu en un point, par ses DIRECTIONS : M_θ = M_x·cos²θ + M_y·sin²θ + 2·M_xy·sinθ·cosθ,
    à l'angle où il est extrême (tan 2θ = 2·M_xy/(M_x − M_y)) et à la perpendiculaire — sans la formule du moteur."""
    th = math.atan2(2.0 * c["Mxy"], c["Mx"] - c["My"]) / 2.0
    return max(abs(c["Mx"] * math.cos(u) ** 2 + c["My"] * math.sin(u) ** 2 + 2.0 * c["Mxy"] * math.sin(u) * math.cos(u)) for u in (th, th + math.pi / 2.0))


def fautes_etat(mod):
    """L'état à la main : M_max, σ_max, von Mises, |M| + |M_xy|, contre des éléments finis indépendants (Bogner-Fox-Schmit,
    40 × 14 mailles, 23/12/2026 : 18,110 ; |M_xy| 16,857 ; σ_vM 194,7 ; |M_x| + |M_xy| 21,235), à 0,1 % près."""
    r = plaque(mod, *P1)
    lus = {"M_max": (r["M_max"]["valeur"], 18.110), "sigma": (r["sigma_max"], 120.73), "M_xy": (r["Mxy_max"]["valeur"], 16.857),
           "von Mises": (mod["von_mises"](r)["sigma"], 194.7), "armatures x": (mod["armatures"](r)["x"]["valeur"], 21.235)}
    return [(k, round(v, 3), ref) for k, (v, ref) in lus.items() if abs(v - ref) > 1e-3 * ref]


chk("trois appuis, un bord libre, 2 × 0,4 m, t = 30 mm, 200 kN/m² : M_max = 18,11 kN·m/m, σ_max = 120,7 MPa, |M_xy| = 16,85, σ_vM = 194,6 MPa, "
    "|M_x| + |M_xy| = 21,2 — les éléments finis indépendants, à 0,1 % (avant : 10,28 et 68,5 MPa)", not fautes_etat(vars(PL)), fautes_etat(vars(PL)))
r = plaque(vars(PL), 4.0, 1.2, "AAAL", 10.0, 33000.0, 0.2, 120.0)
r6 = plaque(vars(PL), 6.0, 1.2, "AAAL", 10.0, 33000.0, 0.2, 120.0)
chk("dalle de palier C30/37, t = 120 mm, 10 kN/m², bord libre de 4 m puis de 6 m (b = 1,2) : M_max = 5,11 puis 8,05 kN·m/m, |M_x| + |M_xy| = 6,30 puis 9,30 "
    "(éléments finis : 5,118 ; 8,052 ; 6,299 ; 9,302)",
    abs(r["M_max"]["valeur"] - 5.118) < 0.01 and abs(r6["M_max"]["valeur"] - 8.052) < 0.01 and abs(PL.armatures(r)["x"]["valeur"] - 6.299) < 0.01
    and abs(PL.armatures(r6)["x"]["valeur"] - 9.302) < 0.01, (r["M_max"]["valeur"], r6["M_max"]["valeur"]))
RAPPORTS_EF = {2.5: 1.023, 3.0: 1.123, 4.0: 1.417, 6.0: 2.133, 10.0: 3.659}         # éléments finis : M principal / max(|M_x| ; |M_y|)
CODES_CALCULES = [c for c in ("".join(x) for x in __import__("itertools").product("AEL", repeat=4))
                  if "L" not in c or c[:2] == "AA" or c[2:] == "AA"]


def fautes_principal(mod):
    """Les 26 jeux de bords calculés × a/b de 0,1 à 10, le champ lu sur une grille de 26 × 23 points qui n'est pas celle du
    moteur : M_max n'est jamais sous le moment principal lu, ni sous un moment déjà nommé ; et il n'est au-dessus de ceux-ci
    (de plus de 1 %) que sur trois appuis et un bord libre d'au moins 2,5 fois l'autre côté, dans le rapport des éléments finis."""
    faux = []
    for code in CODES_CALCULES:
        for rap in (0.1, 0.25, 0.4, 1.0, 2.5, 4.0, 10.0):
            a, b = (rap, 1.0) if rap >= 1.0 else (1.0, 1.0 / rap)
            if mod is not vars(PL) and faux:                                              # (une mutation : la première faute suffit)
                return faux
            r = plaque(mod, a, b, code, 1.0, 210000.0, 0.3, 20.0, K=10, N=10)            # (ce qu'on éprouve : la recherche, sur 10 harmoniques)
            S = r["solution"]
            lu = max(lu_principal(S.champ(a * i / 25.0, b * j / 22.0)) for i in range(26) for j in range(23))
            nommes = max([abs(r["Mx_max"]["valeur"]), abs(r["My_max"]["valeur"])] + [abs(e["valeur"]) for e in r["encastrements"]] + [abs(e["M"]) for e in r["libres"]])
            M = abs(r["M_max"]["valeur"])
            if M < lu * (1.0 - 1e-9) or M < nommes * (1.0 - 1e-12):
                faux.append((code, rap, "sous le champ lu", round(M, 5), round(lu, 5), round(nommes, 5)))
            seul = code.count("A") == 3 and "L" in code                                   # le bord libre long : son côté, 2,5 fois l'autre
            long_ = seul and (rap if code.index("L") >= 2 else 1.0 / rap) >= 2.5 - 1e-9
            if not long_ and M > 1.01 * nommes:
                faux.append((code, rap, "au-dessus des moments nommés", round(M / nommes, 3)))
            if long_ and abs(M / nommes - RAPPORTS_EF[max(rap, 1.0 / rap)]) > 0.01 * M / nommes:
                faux.append((code, rap, "rapport", round(M / nommes, 3)))
            if abs(r["sigma_max"] - 6.0 * M * 1000.0 / 400.0) > 1e-9 * r["sigma_max"]:
                faux.append((code, rap, "sigma"))
    return faux


t_ = __import__("time").time()
faux = fautes_principal(vars(PL))
chk(f"les {len(CODES_CALCULES)} jeux de bords calculés × 7 rapports a/b (0,1 à 10) : M_max ≥ le moment principal lu sur une autre grille et ≥ chaque moment "
    f"nommé ; il ne les dépasse que sur trois appuis et un long bord libre (× 1,02 à a = 2,5·b, × 1,42 à 4, × 3,66 à 10 : les éléments finis) "
    f"[{__import__('time').time() - t_:.0f} s]", len(CODES_CALCULES) == 26 and not faux, faux[:4])

def coin_navier(b, nu):
    """La force de coin d'une plaque 1 × b sur quatre appuis (q = 1), par la double série de NAVIER écrite ici : R = 2·(1 − ν)·D·
    ∂²w/∂x∂y au coin = 32·(1 − ν)/(π⁴·b)·ΣΣ 1/(m² + n²/b²)², m et n impairs. Carrée, ν = 0,3 : 0,065·q·a², la valeur publiée
    (Timoshenko & Woinowsky-Krieger, tableau 8)."""
    return 32.0 * (1.0 - nu) / (math.pi ** 4 * b) * sum(1.0 / (m * m + n_ * n_ / (b * b)) ** 2 for m in range(1, 200, 2) for n_ in range(1, 400, 2))


NAVIER = {(b, nu): coin_navier(b, nu) for b, nu in ((1.0, 0.3), (1.5, 0.3), (2.0, 0.2), (4.0, 0.0))}


def fautes_coin(mod):
    faux = []
    for (b, nu), ref in NAVIER.items():
        R = [c["R"] for c in plaque(mod, 1.0, b, "AAAA", 1.0, 210000.0, nu, 10.0)["coins"]]
        if len(R) != 4 or any(abs(-x - ref) > 1e-3 * ref for x in R):                    # vers le bas : le coin tend à se soulever
            faux.append((b, nu, [round(x, 5) for x in R], round(ref, 5)))
    return faux


chk(f"quatre appuis, b/a = 1 ; 1,5 ; 2 ; 4 : la force de chacun des quatre coins, vers le BAS, est celle de la double série de Navier "
    f"({NAVIER[1.0, 0.3]:.4f}·q·a² pour la carrée à ν = 0,3 ; publié : 0,065)".replace("0.0", "0,0"),
    not fautes_coin(vars(PL)) and abs(NAVIER[1.0, 0.3] - 0.065) < 5e-4, fautes_coin(vars(PL)))


def fautes_equilibre(mod):
    """L'ÉQUILIBRE de la plaque, sans rien du moteur que son champ : la réaction répartie d'un bord (Kirchhoff) est V = ∂M_n/∂n +
    2·∂M_xy/∂s ; avec les forces de coin nommées, Σ = q·a·b, et leurs moments autour des axes x = 0 et y = 0 sont ceux de la
    charge (moins le moment d'un bord encastré sur l'axe). Dérivées centrées, intégrales de Simpson ; à 0,3 % près."""
    faux = []
    for code, a, b, nu in (("AAAL", 2.0, 0.4, 0.3), ("AAAL", 1.0, 2.0, 0.2), ("AAAA", 1.0, 1.5, 0.3), ("AALL", 2.0, 1.0, 0.3), ("ALAA", 1.0, 3.0, 0.3), ("AAEL", 2.0, 1.0, 0.3)):
        r = plaque(mod, a, b, code, 5.0, 210000.0, nu, 10.0)
        S, n_ = r["solution"], 160
        ha, hb = 1e-4 * a, 1e-4 * b
        d = lambda f, x, y, hx, hy: (f(x + hx, y + hy) - f(x - hx, y - hy)) / (2.0 * (hx + hy))                       # noqa: E731
        ch = lambda k: (lambda x, y: S.champ(x, y)[k])                                                                 # noqa: E731
        simpson = lambda g, L: L / (3.0 * n_) * sum((1 if i in (0, n_) else 4 if i % 2 else 2) * g(L * i / n_) for i in range(n_ + 1))   # noqa: E731
        somme = mx = my = 0.0
        for cote, sens in (("x0", 1.0), ("xa", -1.0), ("y0", 1.0), ("yb", -1.0)):
            if S.bords[cote] == "L":
                continue
            en_x = cote in ("x0", "xa")
            fixe = {"x0": 0.0, "xa": a, "y0": 0.0, "yb": b}[cote]
            V = ((lambda s, x=fixe: sens * (d(ch("Mx"), x, s, ha, 0.0) + 2.0 * d(ch("Mxy"), x, s, 0.0, hb))) if en_x
                 else (lambda s, y=fixe: sens * (d(ch("My"), s, y, 0.0, hb) + 2.0 * d(ch("Mxy"), s, y, ha, 0.0))))
            Lb = b if en_x else a
            R = simpson(V, Lb)
            somme += R
            bras = simpson(lambda s: s * V(s), Lb)
            mx, my = mx + (bras if en_x else R * fixe), my + (R * fixe if en_x else bras)
        for c in r["coins"]:
            somme, mx, my = somme + c["R"], mx + c["R"] * c["y"], my + c["R"] * c["x"]
        if S.bords["y0"] == "E":
            mx += simpson(lambda s: S.champ(s, 0.0)["My"], a) * -1.0
        att = (5.0 * a * b, 5.0 * a * b * b / 2.0, 5.0 * a * a * b / 2.0)
        for quoi, v, ref in zip(("somme", "moments autour de y = 0", "moments autour de x = 0"), (somme, mx, my), att):
            if abs(v - ref) > 3e-3 * ref:
                faux.append((code, a, b, quoi, round(v, 4), round(ref, 4)))
    return faux


chk("l'ÉQUILIBRE de six plaques : réactions des bords + forces de coin = q·a·b, et leurs moments autour des deux axes sont ceux de la charge (trois "
    "appuis et un bord libre : 32 kN·m pour 200 kN/m² sur 2 × 0,4 m)", not fautes_equilibre(vars(PL)), fautes_equilibre(vars(PL)))
rp, rn = plaque(vars(PL), *P1), plaque(vars(PL), *(P1[:3] + (-200.0,) + P1[4:]))
rt = plaque(vars(PL), 0.4, 2.0, "ALAA", 200.0, 210000.0, 0.3, 30.0)
chk("charge vers le haut : M_max et les forces de coin changent de signe ; plaque tournée d'un quart de tour : les mêmes valeurs, aux points tournés",
    abs(rn["M_max"]["valeur"] + rp["M_max"]["valeur"]) < 1e-9 and all(abs(x["R"] + y["R"]) < 1e-9 for x, y in zip(rp["coins"], rn["coins"]))
    and abs(rt["M_max"]["valeur"] - rp["M_max"]["valeur"]) < 1e-8 and abs(rt["M_max"]["y"] - rp["M_max"]["x"]) < 1e-3
    and abs(rt["M_max"]["x"] - rp["M_max"]["y"]) < 1e-3 and sorted(round(c["R"], 6) for c in rt["coins"]) == sorted(round(c["R"], 6) for c in rp["coins"]),
    (rn["M_max"], rt["M_max"]))
chk("sur un bord encastré, pas de force de coin (M_xy y est nul) ; quatre bords encastrés : aucune",
    not calc("EEEE")["coins"] and [c["cotes"] for c in calc("EAEA")["coins"]] == [("xa", "yb")] and max(abs(calc("EEAA")["solution"].champ(0.0, y / 9.0)["Mxy"]) for y in range(10)) < 1e-9)
jum = []
for code, a, b in (("AAAA", 3.0, 1.0), ("EEEE", 2.0, 1.5), ("AAEE", 4.0, 1.2), ("AAEA", 4.0, 1.2), ("AAEL", 4.0, 1.2), ("AEEE", 1.0, 3.0), ("AAAL", 2.0, 0.4), ("ALAA", 1.0, 3.0)):
    r = PL.calculer(a, b, B(code), 10.0, 33000.0, 0.2, 100.0)
    jum += [(code, k, r[k]["x"], r[k]["y"]) for k in ("w_max", "Mx_max", "My_max", "Mxy_max", "M_max")
            if (code[0] == code[1] and r[k]["x"] > a / 2 * (1 + 1e-9)) or (code[2] == code[3] and r[k]["y"] > b / 2 * (1 + 1e-9))]
chk("plaque symétrique : de deux points jumeaux à égalité, chaque maximum nomme le plus à gauche, puis le plus bas (l'arrondi n'en décide pas)", not jum, jum[:4])
# l'écriture FACTORISÉE du champ (Famille.derivees) contre la somme terme à terme des quatre fonctions de base (_base)
ec = 0.0
for code, a, b in (("AAAL", 2.0, 0.4), ("EEEE", 1.5, 1.0), ("EEEE", 10.0, 1.0), ("ELAA", 1.0, 6.0)):
    for F in PL._resoudre_plaque(a, b, B(code), 0.3).familles:
        ref, lu = [], []
        for fs, fr in ((0.0, 0.0), (0.13, 0.81), (0.5, 1.0), (0.37, 0.42), (1.0, 0.0), (0.92, 0.07)):
            s, rr = fs * F.Ls, fr * F.Lr
            o = dict.fromkeys(("ws", "wrr", "wsr", "wrrr", "wssr"), 0.0)
            for al, p, c in F.termes:
                f0, d1, d2, d3 = (sum(ci * x for ci, x in zip(c, xs)) for xs in PL._base(al, F.Lr, rr))
                si, co = math.sin(al * s), math.cos(al * s)
                o["ws"] += al * (f0 + (0.0 if F.bande else p)) * co
                o["wrr"] += d2 * si
                o["wsr"] += al * d1 * co
                o["wrrr"] += d3 * si
                o["wssr"] -= al * al * d1 * si
            if F.bande:
                o["ws"] += (4 * s ** 3 - 6 * F.Ls * s * s + F.Ls ** 3) / 24.0
            d_ = F.derivees(s, rr) if F.dans_x else F.derivees(rr, s)
            ref.append(o)
            lu.append(d_)
        for k in ref[0]:
            ech = max(abs(o[k]) for o in ref) or 1.0
            ec = max(ec, max(abs(o[k] - d_[k]) for o, d_ in zip(ref, lu)) / ech)
chk(f"le champ, écrit en facteur, est la somme terme à terme des fonctions de base (écart {ec:.0e})", ec < 1e-10, ec)

ANCIEN_CAND = ('    out["M_abs_max"] = pr["valeur"]\n',
               '    out["M_abs_max"] = max([abs(out["Mx_max"]["valeur"]), abs(out["My_max"]["valeur"])] + [abs(e["valeur"]) for e in out["encastrements"]]\n'
               '                           + [abs(e["M"]) for e in out["libres"]])\n    out["M_max"]["valeur"] = out["M_abs_max"]\n')
for nom, avant, apres, voir in (
        ("M_max et σ_max pris sur |M_x| et |M_y| seuls (la recherche d'avant le 24/12/2026)", *ANCIEN_CAND, fautes_etat),
        ("la même, vue par la lecture du champ sur les 26 jeux de bords", *ANCIEN_CAND, fautes_principal),
        ("von Mises : 3·M_xy² devenu M_xy²", "+ 3.0 * c[\"Mxy\"] ** 2", "+ c[\"Mxy\"] ** 2", fautes_etat),
        ("la force de coin toujours vers le bas", '"R": 2.0 * sx * sy * M}', '"R": -2.0 * abs(M)}', fautes_equilibre),
        ("la force de coin prise à M_xy (la moitié)", '"R": 2.0 * sx * sy * M}', '"R": sx * sy * M}', fautes_coin),
        ("les armatures sans M_xy", 'abs(c[k]) + abs(c["Mxy"])', "abs(c[k])", fautes_etat)):
    assert src.count(avant) == 1, nom
    espace = {"__name__": "rdm_plaques_mute"}
    exec(compile(src.replace(avant, apres), "plaques_mute.py", "exec"), espace)
    faux = voir(espace)
    chk(f"mutation « {nom} » : vue ({str(faux[:1])[:120]})", bool(faux))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
