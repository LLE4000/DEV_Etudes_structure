# -*- coding: utf-8 -*-
"""Le moteur des FICHES du Formulaire (docs/site/BIBLIOTHEQUE_AUTRES.md § 9) : rdm/formules.py (la formule écrite,
évaluée), rdm/formulaire_poutres.py, rdm/formulaire_plaques.py, rdm/formulaire_sections.py.

    /usr/bin/python3.12 tests/test_rdm_formulaire.py

Ce que la suite prouve, par des calculs INDÉPENDANTS des formules des fiches :
  1. l'évaluateur lit la notation de l'écran (·, ², √, ^1,5, min, π, E·I) et refuse ce qui n'est pas une formule ;
  2. CHAQUE formule de CHAQUE fiche de poutre (réactions, V, M, θ, w par tronçon, valeurs remarquables, extremums)
     redonne la résolution générale (rdm/poutres.resoudre) sur des dizaines de jeux tirés au hasard, charges vers le haut
     comprises ; les variantes imposent leur position de charge ;
  3. les valeurs PUBLIÉES, réécrites ici (copies nommées) : les coefficients des poutres continues à travées égales
     (fractions des tables), leurs flèches (tables usuelles), les tableaux de Timoshenko pour les plaques ;
  4. la RECETTE de la demande du 01/12/2026 (§ 6) : poutre 6 m, 20 kN au milieu, IPE 300 ; 2 × 6 m et 4 × 6 m sous
     10 kN/m ; plaque 2,00 × 1,50 m ; section HEA 200 + plat 220 × 12 ;
  5. des mutations (une formule fausse, un coefficient faux, une plaque fausse), qui rougissent.
"""
import math
import os
import random
import sys
from fractions import Fraction

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from rdm import formulaire_plaques as FPL  # noqa: E402
from rdm import formulaire_poutres as FP  # noqa: E402
from rdm import formulaire_sections as FS  # noqa: E402
from rdm import formules as F  # noqa: E402
from rdm import plaques as PL  # noqa: E402
from rdm import poutres as P  # noqa: E402
from rdm import sections as S  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def leve(f, *a, **k):
    try:
        f(*a, **k)
    except Exception as ex:                             # noqa: BLE001 — on veut savoir CE qui est levé
        return ex
    return None


# ================================================================================================ 1 · l'évaluateur
print("=== 1 · L'évaluateur de formules (rdm/formules.py)")
V = {"P": 20.0, "L": 6.0, "a": 2.0, "b": 4.0, "q": 10.0, "x": 1.5, "c": 2.0, "E·I": 17548.65, "R_A": 13.0, "M_A": -4.0}
CAS = [("P·b/L", 20 * 4 / 6), ("P·L³/(48·E·I)", 20 * 6 ** 3 / (48 * 17548.65)), ("5·q·L⁴/(384·E·I)", 5 * 10 * 6 ** 4 / (384 * 17548.65)),
       ("P·c·(L² − c²)^1,5/(9·√3·E·I·L)", 20 * 2 * (36 - 4) ** 1.5 / (9 * math.sqrt(3) * 17548.65 * 6)), ("−P·a·(L² − a² − 3·(L − x)²)/(6·E·I·L)",
       -20 * 2 * (36 - 4 - 3 * 4.5 ** 2) / (6 * 17548.65 * 6)), ("min(a ; b)", 2.0), ("max(a ; b)", 4.0), ("√((L² − b²)/3)", math.sqrt(20 / 3)),
       ("q·(L/2 − x)", 15.0), ("−q·(L − x)²/2", -101.25), ("π·a⁴/64", math.pi * 16 / 64), ("{a + [b·(L)]}", 26.0), ("2^−1", 0.5),
       ("M_A + R_A·x", -4 + 13 * 1.5), ("(39 + 55·√33)·q·L⁴/(65536·E·I)", (39 + 55 * math.sqrt(33)) * 10 * 6 ** 4 / (65536 * 17548.65)), ("1,5·2", 3.0)]
faux = [(f, F.evaluer(f, V), v) for f, v in CAS if abs(F.evaluer(f, V) - v) > 1e-12 * max(1.0, abs(v))]
chk(f"{len(CAS)} formules écrites comme à l'écran (·, ², ³, ⁴, √, ^1,5, min, max, π, crochets, E·I d'un seul tenant, moins unaire) : la valeur calculée à la main",
    not faux, faux)
chk("« E·I » est UN identifiant ; « E·t³ » en fait deux ; min et max ne sont pas des variables",
    F.identifiants("P·L³/(48·E·I)") == ["P", "L", "E·I"] and F.identifiants("E·t³/(12·(1 − ν²))") == ["E", "t", "ν"] and F.identifiants("min(a ; b)") == ["a", "b"])
refus = {f: leve(F.evaluer, f, V) for f in ("P·", "(a + b", "P·z", "a b", "P / (L − L)", "√(a − b)", "import os", "P·b/L)")}
chk("refusés avec leur raison : formule incomplète, parenthèse non fermée, variable absente, deux termes sans opérateur, division par zéro, racine "
    "d'un négatif, du texte Python, une parenthèse de trop", all(isinstance(e, F.ErreurFormule) for e in refus.values()), {k: str(v)[:50] for k, v in refus.items()})

# ================================================================================================ 2 · les fiches de poutres
print("\n=== 2 · Chaque fiche de poutre contre la résolution générale (rdm/poutres.resoudre)")
random.seed(1122026)
SIMPLES = [k for k, f in FP.FICHES.items() if "general" in f]
total, jeux, pb = 0, 0, []
for fid in SIMPLES:
    fi = FP.FICHES[fid]
    for _ in range(40):
        L = random.uniform(0.8, 14.0)
        d = {"L": L}
        if fi["charge"] == "P":
            d["P"] = random.choice((-1, 1)) * random.uniform(0.5, 120.0)
            d["a"] = random.uniform(0.03, 0.97) * L
        else:
            d["q"] = random.choice((-1, 1)) * random.uniform(0.5, 40.0)
        EI = random.uniform(200.0, 80000.0)
        for var in [v[0] for v in fi["variantes"]] or [None]:
            try:
                total += len(FP.verifier(fid, d, EI, var))
                jeux += 1
            except FP.ErreurControle as ex:
                pb.append((fid, var, str(ex)[:120]))
chk(f"{len(SIMPLES)} fiches à une travée, variantes comprises, {jeux} jeux tirés au hasard (charges vers le bas ET vers le haut, a de 3 % à 97 % de L) : "
    f"les {total} comparaisons (réactions, moments d'encastrement, V, M, θ, w en cinq points de chaque tronçon, valeurs remarquables et leurs "
    "positions, extremums) sont à 10⁻⁷ près", not pb and total > 20000, pb[:3])
chk("les fiches couvrent les cas demandés : deux appuis (ponctuelle centrée ou à la distance a, répartie), console, encastrée–appuyée, bi-encastrée, "
    "continue 3 appuis / 2 travées et 5 appuis / 4 travées (et 4 et 6 appuis), la méthode générale",
    {"appuis_P", "appuis_q", "console_P", "console_q", "enc_app_q", "enc_app_P", "bi_enc_q", "bi_enc_P", "continue_2_q", "continue_4_q", "continue_3_q",
     "continue_5_q", "generale"} <= set(FP.FICHES) and [v[0] for v in FP.FICHES["appuis_P"]["variantes"]] == ["milieu", "a"])
# chaque tronçon écrit son domaine, les tronçons couvrent la poutre bout à bout
couv = []
for fid in SIMPLES:
    tr = FP.FICHES[fid]["general"]["troncons"]
    if tr[0]["de"] != "0" or tr[-1]["a"] != "L" or any(t["a"] != u["de"] for t, u in zip(tr, tr[1:])) or not all("≤ x ≤" in t["domaine"] for t in tr):
        couv.append(fid)
chk("chaque fiche découpe la poutre en tronçons bout à bout, de x = 0 à x = L, chacun avec son domaine écrit (« 0 ≤ x ≤ a »)", not couv, couv)
# un exemple par fiche : la formule ÉVALUÉE par le moteur et la valeur rendue sont la même chose
ex = FP.exemple("appuis_P", "milieu", 210000.0 * 8356.5 * 1e-5)
lu = {q["sym"]: q["valeur"] for q in ex["lignes"]}
chk("recette · deux appuis, 6 m, 20 kN au milieu, IPE 300 (E = 210 GPa, I_y = 8 356,5 cm⁴) : R_A = R_B = 10 kN, M_max = P·L/4 = 30 kN·m, "
    "w_max = P·L³/(48·E·I) = 5,13 mm, θ_A = P·L²/(16·E·I)",
    abs(lu["R_A"] - 10) < 1e-12 and abs(lu["R_B"] - 10) < 1e-12 and abs(lu["M_max"] - 30) < 1e-12 and round(lu["w_max"] * 1000, 2) == 5.13
    and abs(lu["w_max"] - 20 * 216 / (48 * 17548.65)) < 1e-15 and abs(lu["θ_A"] - 20 * 36 / (16 * 17548.65)) < 1e-15, lu)
ex = FP.exemple("appuis_P", "a", 17548.65)
lu = {q["nom"]: q["valeur"] for q in ex["lignes"]}
chk("recette · charge excentrée a = 2 m (b = 4 m) : R_A = P·b/L = 13,33 kN, R_B = 6,67 kN, M_max = P·a·b/L = 26,67 kN·m sous la charge ; la flèche "
    "maximale est celle « a ≤ b » (la seule applicable), à x = L − √((L² − a²)/3) = 2,73 m",
    abs(lu["réaction en A"] - 40 / 3) < 1e-12 and abs(lu["réaction en B"] - 20 / 3) < 1e-12 and abs(lu["moment maximal, sous la charge"] - 160 / 6) < 1e-12
    and "flèche maximale (a ≥ b)" not in lu and abs(next(q["x_val"] for q in ex["lignes"] if q["sym"] == "w_max") - (6 - math.sqrt(32 / 3))) < 1e-12, lu)
# ---- la mutation : une formule fausse dans une fiche rougit
memo = FP.FICHES["appuis_P"]["particulier"]["milieu"]
try:
    grp = tuple(dict(q, f="P·L/5") if q["sym"] == "M_max" else q for q in memo[1])
    FP.FICHES["appuis_P"]["particulier"]["milieu"] = (memo[0], grp)
    e = leve(FP.exemple, "appuis_P", "milieu", 17548.65)
    chk("mutation « M_max = P·L/5 » dans la fiche : le moteur refuse l'exemple (ErreurControle), la résolution générale le contredit",
        isinstance(e, FP.ErreurControle) and "M_max" in str(e), e)
finally:
    FP.FICHES["appuis_P"]["particulier"]["milieu"] = memo
memo_t = FP.FICHES["bi_enc_P"]["general"]["troncons"]
try:
    FP.FICHES["bi_enc_P"]["general"]["troncons"] = (dict(memo_t[0], w=memo_t[0]["w"].replace("6·E·I", "5·E·I")), memo_t[1])
    e = leve(FP.verifier, "bi_enc_P", {"P": 20.0, "L": 6.0, "a": 2.0}, 17548.65, "a")
    chk("mutation « w(x) du tronçon AC d'une bi-encastrée divisé par 5·E·I » : la comparaison par tronçon la voit", isinstance(e, FP.ErreurControle) and "tronçon AC" in str(e), e)
finally:
    FP.FICHES["bi_enc_P"]["general"]["troncons"] = memo_t
chk("après les mutations, les fiches redonnent la résolution générale", leve(FP.exemple, "appuis_P", "milieu", 17548.65) is None
    and leve(FP.verifier, "bi_enc_P", {"P": 20.0, "L": 6.0, "a": 2.0}, 17548.65, "a") is None)

# ================================================================================================ 3 · poutres continues
print("\n=== 3 · Poutres continues à travées égales : coefficients exacts, tables publiées, recette")
# (copies nommées : les tables usuelles des formulaires — réactions en q·L, moments sur appuis en q·L², moments de travée)
PUBLIE = {2: {"R": ("3/8", "5/4", "3/8"), "M": ("0", "-1/8", "0"), "Mt": ("9/128", "9/128")},
          3: {"R": ("2/5", "11/10", "11/10", "2/5"), "M": ("0", "-1/10", "-1/10", "0"), "Mt": ("2/25", "1/40", "2/25")},
          4: {"R": ("11/28", "8/7", "13/14", "8/7", "11/28"), "M": ("0", "-3/28", "-1/14", "-3/28", "0"), "Mt": ("121/1568", "57/1568", "57/1568", "121/1568")},
          5: {"R": ("15/38", "43/38", "37/38", "37/38", "43/38", "15/38"), "M": ("0", "-2/19", "-3/38", "-3/38", "-2/19", "0"),
              "Mt": ("225/2888", "12/361", "7/152", "12/361", "225/2888")}}
ecarts = {}
for n_, att in PUBLIE.items():
    c = FP.continue_egales(n_)
    for cle in ("R", "M"):
        if [Fraction(x) for x in att[cle]] != c[cle]:
            ecarts[(n_, cle)] = [str(x) for x in c[cle]]
    if [Fraction(x) for x in att["Mt"]] != [m_ for m_, _ in c["Mt"]]:
        ecarts[(n_, "Mt")] = [str(m_) for m_, _ in c["Mt"]]
chk("2 à 5 travées égales, charge uniforme partout : réactions, moments sur appuis et moments maximaux de travée EXACTEMENT les fractions des tables "
    "(3/8, 5/4 ; 2/5, 11/10 ; 11/28, 8/7, 13/14 ; 15/38, 43/38, 37/38 ; −1/8 ; −1/10 ; −3/28, −1/14 ; −2/19, −3/38 ; 9/128…)", not ecarts, ecarts)
# les flèches maximales des tables (coefficient de q·L⁴/E·I, travée de rive) : 2 travées q·L⁴/185 ; 3 : 0,0069 ; 4 : 0,0065
fl = {n_: FP.continue_egales(n_)["w"][0] for n_ in (2, 3, 4)}
chk("flèche maximale de la travée de rive (tables usuelles) : 2 travées 0,00542·q·L⁴/E·I à 0,4215·L (q·L⁴/185), 3 travées 0,0069 à 0,446·L, "
    "4 travées 0,0065 à 0,440·L", abs(fl[2][0] - 0.0054161) < 1e-6 and abs(fl[2][1] - 0.4215) < 1e-4 and abs(fl[3][0] - 0.0069) < 5e-5
    and abs(fl[3][1] - 0.446) < 1e-3 and abs(fl[4][0] - 0.0065) < 5e-5 and abs(fl[4][1] - 0.440) < 1e-3, fl)
e2 = FP.exemple_continue(2, 10.0, 6.0, 17548.65)
R2 = [round(a["R"], 2) for a in e2["sol"].appuis]
chk("recette · 2 × 6 m sous 10 kN/m : réactions 22,50 / 75,00 / 22,50 kN, moment sur l'appui central −45,00 kN·m, moment de travée POSITIF (9/128·q·L² = 25,31)",
    R2 == [22.5, 75.0, 22.5] and round(e2["sol"].appuis[1]["M"], 2) == -45.0 and all(t["M_max"][0] > 25.3 for t in e2["sol"].extremes["travees"]), (R2, e2["sol"].extremes["travees"]))
e4 = FP.exemple_continue(4, 10.0, 6.0, 17548.65)
R4 = [round(a["R"], 2) for a in e4["sol"].appuis]
chk("recette · 4 × 6 m sous 10 kN/m : réactions 23,57 / 68,57 / 55,71 / 68,57 / 23,57 kN (au centième) ; Σ R = 240 kN", R4 == [23.57, 68.57, 55.71, 68.57, 23.57]
    and abs(sum(a["R"] for a in e4["sol"].appuis) - 240.0) < 1e-9, R4)
memo_c = FP.continue_egales
try:
    def faux_coef(n_):
        c = memo_c(n_)
        return dict(c, R=[c["R"][0] * Fraction(101, 100)] + c["R"][1:])
    FP.continue_egales = faux_coef
    e = leve(FP.exemple_continue, 4, 10.0, 6.0, 17548.65)
    chk("mutation « R_A × 1,01 dans les coefficients » : la résolution générale le contredit (ErreurControle)", isinstance(e, FP.ErreurControle) and "R_A" in str(e), e)
finally:
    FP.continue_egales = memo_c
# la méthode générale : formulaire de la travée isostatique (ROTATIONS) contre rotations_formulaire du moteur
pb = []
for _ in range(200):
    L = random.uniform(1, 12)
    a_ = random.uniform(0.05, 0.95) * L
    v = random.uniform(-50, 50)
    for nom, t, fR, fA, fB in FP.ROTATIONS:
        if t == "q":
            mo, var = {"type": "q", "a": 0.0, "b": L, "q1": v, "q2": v}, {"q": v, "L": L}
        elif t == "tri":
            mo, var = {"type": "trap", "a": 0.0, "b": L, "q1": 0.0, "q2": v}, {"q": v, "L": L}
        elif t == "P":
            mo, var = {"type": "P", "v": v, "a": a_}, {"P": v, "L": L, "a": a_, "b": L - a_}
        else:
            mo, var = {"type": "C", "v": v, "a": a_}, {"C": v, "L": L, "a": a_, "b": L - a_}
        R_A, _R_B, wA, wB = P.rotations_formulaire(mo, L)
        for f, att in ((fR, R_A), (fA, wA), (fB, wB)):
            if abs(F.evaluer(f, var) - att) > 1e-9 * max(1.0, abs(att)):
                pb.append((nom, f))
chk("la table de la travée isostatique de la méthode générale (q, P en a, couple en a, triangle) redonne rotations_formulaire du moteur — 200 jeux",
    not pb, pb[:3])
g = FP.exemple_generale(17548.65)
lu = {q["sym"]: q["valeur"] for q in g["lignes"]}
MB = -10 * (125 + 343) / (8 * 12)
chk("méthode générale, deux travées inégales 5 m + 7 m sous 10 kN/m : M_B = −q·(L₁³ + L₂³)/(8·(L₁ + L₂)) = −48,75 kN·m (à la main), réactions 15,25 / "
    "76,71 / 28,04 kN, l'équation des trois moments du moteur (second membre −1 170 kN·m²)",
    abs(lu["M_B"] - MB) < 1e-9 and abs(lu["R_A"] - (25 + MB / 5)) < 1e-9 and abs(lu["R_C"] - (35 + MB / 7)) < 1e-9 and abs(g["equation"]["second"] + 1170) < 1e-9, lu)

# ================================================================================================ 4 · plaques
print("\n=== 4 · Plaques : la table des coefficients contre le calculateur et contre Timoshenko")
pb = []
for code in FPL.CODES:
    for li in FPL.table(code):
        res = PL.calculer(1.0, li["rapport"], FPL.bords_de(code), 1.0, 210000.0, 0.3, 10.0)
        att = {"alpha": res["w_max"]["alpha"], "bx": res["centre"]["beta_x"], "by": res["centre"]["beta_y"], "bxy": res["Mxy_max"]["beta"]}
        for e in res["encastrements"]:
            att["b" + ("x0" if e["cote"] == "x0" else "y0" if e["cote"] == "y0" else e["cote"])] = e["beta"] if code == "EAEA" else e["milieu"] / res["L"] ** 2
        for e in res["libres"]:
            att["bx_lib"] = e["beta"]
        for k, v in att.items():
            if k in li and abs(li[k] - v) > 2e-6 * max(1.0, abs(v)) + 1e-8:
                pb.append((code, li["rapport"], k, li[k], v))
        if abs(li["x_w"] - res["w_max"]["x"]) > 2e-3 or abs(li["y_w"] - res["w_max"]["y"]) > 2e-3 * li["rapport"]:
            pb.append((code, li["rapport"], "position", (li["x_w"], li["y_w"]), (res["w_max"]["x"], res["w_max"]["y"])))
chk(f"les cinq préréglages × {len(FPL.RAPPORTS)} rapports b/a : α, β au centre, β des bords encastrés et du bord libre, β_xy du plus fort moment de torsion "
    "(quatre appuis, trois appuis + un libre, deux encastrés adjacents), position de la flèche maximale = le calculateur (plaques.calculer)",
    not pb and all("bxy" in FPL.ligne(c, 1.0) for c in ("AAAA", "AAAL", "EAEA")), pb[:3])
# copies nommées : Timoshenko & Woinowsky-Krieger (ν = 0,3), à une unité du dernier chiffre publié (deux pour deux cases de 1959)
PUB = [("AAAA", 1.0, "alpha", 0.00406, 1e-5), ("AAAA", 1.5, "alpha", 0.00772, 1e-5), ("AAAA", 2.0, "alpha", 0.01013, 1e-5), ("AAAA", 2.0, "bx", 0.1017, 1e-4),
       ("AAAA", 2.0, "by", 0.0464, 1e-4), ("EEEE", 1.0, "alpha", 0.00126, 1e-5), ("EEEE", 1.0, "bx0", -0.0513, 1e-4), ("EEEE", 2.0, "alpha", 0.00254, 1e-5),
       ("EEEE", 2.0, "bx0", -0.0829, 1e-4), ("EEEE", 2.0, "by0", -0.0571, 2e-4), ("AAEE", 1.0, "alpha", 0.00192, 1e-5), ("AAEE", 1.0, "by0", -0.0697, 2e-4),
       ("AAAL", 1.0, "alpha", 0.01286, 1e-5), ("AAAL", 1.0, "bx_lib", 0.112, 1e-3),
       ("AAAA", 1.0, "bxy", 0.0325, 5e-4)]                # (24/12/2026) la force de coin publiée, R = 2·M_xy = 0,065·q·a² (tableau 8)
pb = [(c, r_, k, round(FPL.ligne(c, r_)[k], 5), v) for c, r_, k, v, tol in PUB if abs(FPL.ligne(c, r_)[k] - v) > tol * 1.01]
chk(f"{len(PUB)} valeurs publiées (Timoshenko & Woinowsky-Krieger, tableaux 8, 35, 29 et § 46) retrouvées dans les tables des fiches", not pb, pb)
pos = FPL.ligne("EAEA", 1.0)
chk("deux encastrés adjacents, carrée : la flèche maximale n'est PAS au centre (x = y ≈ 0,564·a, vers le coin appuyé) ; trois appuis + un libre : au milieu du "
    "bord libre (y = b)", pos["x_w"] > 0.55 and abs(pos["x_w"] - pos["y_w"]) < 1e-3 and FPL.ligne("AAAL", 1.0)["y_w"] == 1.0, pos)
r1 = PL.calculer(2.0, 1.5, FPL.bords_de("AAAA"), 5.0, 210000.0, 0.3, 10.0)
r2 = PL.calculer(2.0, 1.5, FPL.bords_de("EEEE"), 5.0, 210000.0, 0.3, 10.0)
chk("recette · plaque 2,00 × 1,50 m, 10 mm, acier (E = 210 GPa, ν = 0,30), 5 kN/m² : 8,73 mm sur quatre appuis (au-delà de t/2 : l'alerte de "
    "domaine est levée), 2,59 mm sur quatre encastrements", round(r1["w_max"]["valeur"] * 1000, 2) == 8.73 and "grande_fleche" in r1["avertissements"]
    and round(r2["w_max"]["valeur"] * 1000, 2) == 2.59, (r1["w_max"]["valeur"], r2["w_max"]["valeur"]))
memo_r = PL._resoudre_plaque
try:
    FPL.ligne.cache_clear()

    def plaque_fausse(*a, **k):
        S_ = memo_r(*a, **k)
        S_.familles[0].termes = [(al, p * 1.01, [x * 1.01 for x in c]) for al, p, c in S_.familles[0].termes]
        S_.familles[0].bande = False
        return S_
    PL._resoudre_plaque = plaque_fausse
    pb = [(c, r_, k) for c, r_, k, v, tol in PUB if abs(FPL.ligne(c, r_)[k] - v) > tol * 1.01]
    chk("mutation « les séries de la plaque faussées » : les valeurs publiées ne sont plus retrouvées", len(pb) >= 5, pb)
finally:
    PL._resoudre_plaque = memo_r
    FPL.ligne.cache_clear()
chk("après la mutation, la table redonne le tableau 8 (0,00406)", abs(FPL.ligne("AAAA", 1.0)["alpha"] - 0.00406) < 1e-5)
chk("un rapport hors du domaine du moteur (a/b > 10) est refusé, comme au calculateur", isinstance(leve(FPL.ligne, "AAAA", 0.05), PL.ErreurDonnees))
# la fiche qui CHERCHE un maximum (EAEA : la flèche depuis une grille 7 × 7, les moments d'encastrement le long des deux bords
# encastrés) contre la LECTURE DENSE du même champ (tests/donnees/plaques_maxima_denses.json, outils/oracle_plaques.py) : la
# recherche est celle du calculateur (plaques._maximum, _maximum_ligne), sa borne écrite est plaques.BORNE_RECHERCHE
import json  # noqa: E402

FICHES_DENSES = json.load(open(os.path.join(RACINE, "tests", "donnees", "plaques_maxima_denses.json"), encoding="utf-8"))["fiches"]
pb, pire = [], 0.0
for f in FICHES_DENSES:
    li = FPL.ligne(f["code"], f["rapport"])
    for k in ("alpha", "bx0", "by0"):
        e = (abs(f[k]) - abs(li[k])) / abs(f[k])
        pire = max(pire, abs(e))
        if abs(e) > PL.BORNE_RECHERCHE:
            pb.append((f["code"], f["rapport"], k, li[k], f[k], e))
chk(f"fiche EAEA × {len(FICHES_DENSES)} rapports : α, β d'encastrement x0 et y0 = la lecture dense, à {PL.BORNE_RECHERCHE:g} près "
    f"(pire {pire:.1e})", not pb and {f["rapport"] for f in FICHES_DENSES} == set(FPL.RAPPORTS), pb)

# ================================================================================================ 5 · sections
print("\n=== 5 · Sections : formes simples et section de référence")
fs = FS.formes_simples()
exactes = [x for x in fs if x["forme"].startswith(("Rectangle", "Triangle"))]
ronds = [x for x in fs if not x["forme"].startswith(("Rectangle", "Triangle"))]
ec = FS.ecart_polygone_inscrit()
chk(f"rectangle et triangle (des polygones) : les {len(exactes)} formules fermées (b·h³/12, b·h³/36, −b²·h²/72…) = les intégrales de Green du moteur, "
    "à 10⁻¹² près", all(abs(x["ecart"]) < 1e-12 for x in exactes), [(x["forme"][:9], x["sym"], x["ecart"]) for x in exactes if abs(x["ecart"]) >= 1e-12])
chk(f"disque et couronne : l'écart du moteur à π·d²/4 et π·d⁴/64 est EXACTEMENT celui du polygone inscrit de 180 côtés "
    f"({ec['A'] * 100:.4f} % sur A, {ec['I'] * 100:.4f} % sur I)",
    all(abs(x["ecart"] - (ec["A"] if x["sym"] == "A" else ec["I"])) < 1e-9 for x in ronds) and -3e-4 < ec["A"] < -1e-4, [(x["sym"], x["ecart"]) for x in ronds])
hea = S.element(S.profil("HEA 200")[0], "HEA 200")
plat = S.element(S.transformer(S.rectangle(220, 12), 0, False, 0, 101), "plat")
car = S.caracteristiques([hea, plat])
chk("recette · HEA 200 + plat 220 × 12 à z = 101 mm : A = 80,23 cm², I_y = 5 502,5 cm⁴ (aux arrondis près)",
    round(car["A"] / 100, 2) == 80.23 and abs(car["Iy"] / 1e4 - 5502.5) < 0.05, (car["A"], car["Iy"]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
