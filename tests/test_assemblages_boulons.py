# -*- coding: utf-8 -*-
"""Les boulons des six attaches articulées : les corrections du 24/12/2026 (docs/assemblages/ECARTS_ET_CORRECTIONS.md
§10) hors du trou (``test_assemblages_trous.py``) — chacune par son recalcul à la main, ses bornes et la RELATION
GÉNÉRALE qui aurait trouvé l'erreur, balayée sur les attaches qui ont la ligne.

RECALCULS DE RÉFÉRENCE (à la main ; γM0 = 1,00, γM2 = 1,25, γM3,ser = 1,10 ; aciers du tableau 3.3 ANB)

  1) Doubles cornières sur l'aile d'un HEM 160 S355 (bP = 166), HEB 500 S355 (tw = 14,5), L150×150×15 S235 (rc = 16),
     gA = 60, hc = 290 ; M12 8.8, 4 rangées sur le poteau, p1 = 70, e1 = 40 ; VEd = 5, NEd = 321 kN (ELU).
       p3 = 14,5 + 2 × 60 = 134,5 ; m = (134,5 − 14,5 − 2 × 15 − 1,6 × 16)/2 = 32,2 mm
       emin, la plus petite pince des DEUX pièces (EN 1993-1-8 Figure 6.8) : aile A, 150 − 60 = 90 ; aile du poteau,
       (166 − 134,5)/2 = 15,75 ; n = min(90 ; 15,75 ; 1,25 × 32,2) = 15,75 mm
       Σleff = 2 × 40 + 3 × 70 = 290 ; Mpl = 0,25 × 290 × 15² × 235 = 3,8334 kNm ; Ft,Rd = 0,9 × 800 × 84,3/1,25 =
       48,557 kN ; ΣFt,Rd = 8 × 48,557 = 388,45 kN
       FT,2 = (2 × 3833,4 + 15,75 × 388,45)/(32,2 + 15,75) = 287,5 kN ; 321/287,5 = 111,7 %    (avant : 99,8 %)
  2) Platine d'about sur l'aile d'un HEM 180 S355 (bP = 186), IPE 360 S355 (tw = 8), platine 220 × 260 × 20 S355
     (fy = 345), p3 = 130, a = 6 ; 3 rangées M20 8.8 ; VEd = 50, NEd = 550 kN.
       m = (130 − 8)/2 − 0,8 × 6 × √2 = 54,21 ; n = min(65 ; (186 − 130)/2 = 28 ; 1,25·m) = 28 mm ; Σleff = hp = 220
       Mpl = 0,25 × 220 × 20² × 345 = 7,590 kNm ; ΣFt,Rd = 6 × 141,12 = 846,72 kN
       FT,2 = (2 × 7590 + 28 × 846,72)/(54,21 + 28) = 473,0 kN ; 550/473,0 = 116,3 %           (avant : 93,4 %)
  3) Platine sur l'aile d'un HEB 300, 6 rangées M12 8.8 à 90 mm, βLf appliqué ; VEd = 270, NEd = 225 kN.
       βLf = 1 − (450 − 15 × 12)/(200 × 12) = 0,8875 (EN 1993-1-8 §3.8(1) : Fv,Rd de TOUS les boulons)
       22,5/(0,8875 × 32,371) + 18,75/(1,4 × 48,557) = 0,7832 + 0,2758 = 105,9 %                 (avant : 97,1 %)
  4) Platine sur l'aile d'un HEB 300, 2 rangées M20 10.9, catégorie B, μ = 0,2, kser = 0,7 ; VEd = 150, NEd = 170 kN.
       §3.9.2 : Ft,Ed,ser = 0,7 × 42,5 = 29,75 kN ; Fs,Rd,ser = 0,2 × (171,5 − 0,8 × 29,75)/1,10 = 26,85 kN pour
       0,7 × 37,5 = 26,25 kN : 97,7 %                                             (avant, traction de l'ELU : 105,0 %)
  5) Plat d'âme à UNE rangée (n1 = 1) : recouvrement simple, Fb,ver,Rd ≤ 1,5·fu·d·t/γM2 (§3.6.1(10), éq. 3.2).
       IPE 300 S235 (tw = 7,1), plat 130 × 200 × 8 S235, 2 files M20 10.9 à 70, e2,b = 60, gh = 10, VEd = 40 kN :
       Fz = 40/2 + 40 × 105 × 35/2450 = 80 kN ; 1,5 × 360 × 20 × 7,1/1,25 = 61,34 kN : 130,4 %   (avant : 79,5 %)
       le même sur poteau, plat de 10, M24, VEd = 50 : 100 kN pour 73,61 kN : 135,8 %             (avant : 98,5 %)
       IPE 300 S355 sur IPE 500, plat 120 × 150 × 10, M20 8.8, p2 = 60, e2,b = 40, VEd = 50 kN :
       Fz = 25 + 50 × 80/60 = 91,67 kN ; 1,5 × 470 × 20 × 7,1/1,25 = 80,09 kN : 114,5 %           (avant : 97,4 %)
       sur poteau, e2,b = 45, plat 120 × 160 × 10, VEd = 48 : 24 + 48 × 85/60 = 92,0 kN : 114,9 % (avant : 97,8 %)
       doubles cornières, groupe P à une rangée : l'aile A et l'élément porteur, le même plafond
  6) Doubles cornières, poutre grugée à deux files, section à la 2e file (MSB P5 §4.2.3.2) :
       IPE 400 sur IPE 450, V = 370 kN, |MEd| = 4 : 370 × (10 + 40 + 60)/1000 + 4 = 44,70 kNm pour 41,96 : 106,5 %
       IPE 400 sur poteau, V = 380 kN, |MEd| = 8 : 41,80 + 8 = 49,80 kNm pour 42,62 : 116,9 %
                                                                             (avant, sans |MEd| : 97,0 et 98,1 %)

Mutations (29, jouées dans une copie détachée le 24/12/2026, chacune rougit ici) : la pince de l'aile retirée de n, dans
le calcul et dans la note (platine, cornières) ; βLf retiré de l'interaction (poutre, poteau, note) ; kser retiré de la
traction (poutre, poteau, note) ; le plafond d'une rangée retiré (deux plats, deux cornières), posé aussi au groupe S, son
1,5 changé, oublié par la note ; |MEd| retiré de la 2e file (poutre, poteau) ; l'avis de compression, puis sa raison,
retirés (poutre, poteau) ; le point dit deux fois ; la borne de μ, ks, kser et krot retirée ; l'avis μ > 0,5 retiré ; une
valeur non finie, puis un d0 ≤ d, admis à la relecture ; γM3 écrit à la place de γM3,ser en catégorie B.

Lancement : /usr/bin/python3.12 tests/test_assemblages_boulons.py (depuis la racine).
"""
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from acier.bibliotheques import DB, find  # noqa: E402
from api_web import assemblages as A  # noqa: E402
import note_a3_evaluateur as EV  # noqa: E402
from acier.assemblages import frottement as FR  # noqa: E402
from acier.assemblages import sci as SCI  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import developpement as DV_DC  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import developpement as DV_PA  # noqa: E402
from acier.assemblages.poutre_poutre.platine_about import developpement as DV_PL  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import developpement as DV_DCP  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import developpement as DV_PAP  # noqa: E402
from acier.assemblages.poutre_poteau.platine_about_poteau import developpement as DV_PLP  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


SIX = ("plat_ame", "doubles_cornieres", "platine_about", "plat_ame_poteau", "doubles_cornieres_poteau", "platine_about_poteau")
DV = dict(plat_ame=DV_PA, doubles_cornieres=DV_DC, platine_about=DV_PL, plat_ame_poteau=DV_PAP,
          doubles_cornieres_poteau=DV_DCP, platine_about_poteau=DV_PLP)
SANS_FORMULE = {"wa", "waS", "waP"}          # la gorge minimale (3 mm) : un critère, sans formule (test_note_a3_substitutions)


def etat(cle, **v):
    e = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0, "note_taux": True}
    e["assemblages"][0]["values"].update(v)
    return e


def calcul(cle, **v):
    return A.moteur(A.CONFIGS[cle], etat(cle, **v)["assemblages"][0]["values"])


def taux(R, k):
    return round(100 * R.ck[k].eta, 1)


def troncon_T(Mpl1, Mpl2, SFt, m, n, ew):
    """Le tronçon en T du Tableau 6.2 (méthode 2), écrit à part du moteur : (FT,1, FT,2, FT,3), en kN."""
    return ((8 * n - 2 * ew) * Mpl1 / (2 * m * n - ew * (m + n)) / 1e3, (2 * Mpl2 / 1e3 + n * SFt) / (m + n), SFt)


# ================================================================================================ 1 · emin
print("=== 1. Le bras n du tronçon en T : la plus petite pince des DEUX pièces serrées (Figure 6.8) ===")
CORN = dict(profil_P="HEM 160", nuance_P="S355", profil_S="HEB 500", nuance_S="S355", corn_u="L150x150x15", nuance_C="S235", gA_u=60.0, LC_u=290.0,
            boulon_u="M12", classe_boulon="8.8", n1P_u=4.0, n2P_u="1", p1P_u=70.0, e1P_u=40.0, n1S_u=4.0, n2S_u="2", p1S_u=70.0, p2_S=60.0,
            e1S_u=40.0, e2b_u=45.0, z_C=60.0, V_Ed=5.0, N_Ed=321.0)
R1 = calcul("doubles_cornieres_poteau", **CORN)
mpl = 0.25 * 290 * 15 ** 2 * 235
f = troncon_T(mpl, mpl, 8 * 0.9 * 800 * 84.3 / 1.25 / 1e3, 32.2, 15.75, 24 / 4)
chk("cornières sur HEM 160 : n = 15,75 mm (le bout de l'aile), FT,Rd = FT,2 = 287,5 kN, 111,7 %, non vérifié",
    pres(R1.n_T, 15.75) and pres(R1.FT_Rd, min(f)) and pres(R1.FT_Rd, 287.5, 1e-3) and taux(R1, "tsA") == 111.7 and not R1.verified,
    (R1.n_T, R1.FT_Rd, f, R1.statut))
PLAT = dict(profil_P="HEM 180", nuance_P="S355", profil_S="IPE 360", nuance_S="S355", hp_u=220.0, bp_u=260.0, tp_u=20.0, nuance_pl="S355", p3_u=130.0,
            a_w=6.0, z_C=60.0, n1_u=3.0, boulon_u="M20", classe_boulon="8.8", p1_u=70.0, e1_u=40.0, V_Ed=50.0, N_Ed=550.0)
R2 = calcul("platine_about_poteau", **PLAT)
mpl = 0.25 * 220 * 20 ** 2 * 345
f = troncon_T(mpl, mpl, 6 * 141.12, 61 - 0.8 * 6 * math.sqrt(2), 28.0, 37 / 4)
chk("platine sur HEM 180 : n = 28 mm (le bout de l'aile), FT,Rd = FT,2 = 473,0 kN, 116,3 %, non vérifié",
    pres(R2.nT, 28.0) and pres(R2.FT_Rd, min(f)) and pres(R2.FT_Rd, 473.03, 1e-4) and taux(R2, "ptT") == 116.3 and not R2.verified,
    (R2.nT, R2.FT_Rd, f, R2.statut))
rng = random.Random(24122026)
fautes, commande, modes = [], 0, [0, 0, 0]
for _ in range(400):
    b = rng.choice(["M12", "M16", "M20", "M24"])
    commun = dict(boulon_u=b, classe_boulon=rng.choice(["8.8", "10.9"]), profil_P=rng.choice(["HEM 160", "HEM 180", "HEB 200", "HEB 300", "HEA 260"]),
                  profil_S=rng.choice(["IPE 360", "IPE 500", "HEB 500"]), N_Ed=float(rng.choice([80, 200, 400])), V_Ed=20.0,
                  nat_N=rng.choice(["Traction ELU", "Tying"]))
    aile = rng.random() < 0.8
    E_ = A.CONFIGS["platine_about_poteau"].E
    commun["nat_N"] = E_.NAT_TYING if commun["nat_N"] == "Tying" else E_.NAT_ELU
    commun["appui"] = E_.APPUI_AILE if aile else E_.APPUI_AME
    p3 = rng.choice([90.0, 110.0, 130.0, 140.0])
    P = calcul("platine_about_poteau", p3_u=p3, bp_u=p3 + 2 * rng.choice([30.0, 45.0, 65.0]), tp_u=rng.choice([8.0, 12.0, 20.0]),
               n1_u=3.0, p1_u=70.0, e1_u=40.0, hp_u=220.0, **commun)
    Q = calcul("doubles_cornieres_poteau", corn_u=rng.choice(["L100x100x10", "L150x150x15"]), gA_u=rng.choice([55.0, 60.0, 75.0]),
               n1P_u=3.0, p1P_u=70.0, e1P_u=40.0, n1S_u=3.0, p1S_u=70.0, e1S_u=40.0, LC_u=220.0, n2P_u=rng.choice(["1", "2"]), p2_P=60.0, **commun)
    for nom, R, n, m, e2, eP in (("platine", P, P.nT, P.m_T, P.e_2, (P.b_P - P.p_3) / 2),
                                 ("cornières", Q, Q.n_T, Q.m_T, Q.e2a_P, (Q.b_P - Q.p_3) / 2 - (Q.n2_P - 1) * 60)):
        attendu = min(e2, max(eP, 1e-6), 1.25 * m) if aile else min(e2, 1.25 * m)
        if m <= 1e-6 or attendu <= 1e-6:
            continue
        commande += aile and eP < min(e2, 1.25 * m)
        t, fy, fu, l2 = (R.t_p, R.fy_L, R.fu_L, R.leff2_T) if nom == "platine" else (R.t_C, R.fy_C, R.fu_C, R.leff_T)
        f, gb = (fu / 1.1, 1.1) if R.tying else (fy, 1.25)                         # chaînage : fu/γMu ; ELU : fy/γM0
        M1, M2, SFt = 0.25 * R.leff_T * t * t * f, 0.25 * l2 * t * t * f, 6 * 0.9 * R.f_ub * R.As_b / gb / 1e3
        ew = R.d_w / 4
        FT = list(troncon_T(M1, M2, SFt, m, attendu, ew))
        if 2 * m * attendu - ew * (m + attendu) <= 0:
            FT[0] = 4 * M1 / m / 1e3                                               # la méthode 1, quand la 2 dégénère
        modes[FT.index(min(FT))] += 1
        if not pres(n, attendu) or not pres(R.FT_Rd, min(FT)):
            fautes.append((nom, commun, n, attendu, R.FT_Rd, FT))
chk(f"sur 400 états de chaque attache : n = min(e2 ; pince de l'aile du poteau ; 1,25·m) sur l'aile, min(e2 ; 1,25·m) dans "
    f"l'âme, et FT,Rd est la plus petite des trois du Tableau 6.2 avec ce n ({commande} fois, le bout de l'aile commande ; "
    f"modes 1, 2, 3 : {modes})", not fautes and commande >= 60 and min(modes[:2]) >= 40, fautes[:2])
hausse = {}                                          # pièce mince : la même formule, avec un n plus petit, relève FT,1
for b in DB["boulons"]:
    n, ew = 1.2 * b["d0"], b["dw"] / 4
    hausse[b["n"]] = max(troncon_T(1e6, 1e6, 1, m, n, ew)[0] / troncon_T(1e6, 1e6, 1, m, 1.25 * m, ew)[0]
                         for m in [n / 1.25 + 5 * i for i in range(200)]) - 1
chk("mode 1 (pièce mince) : une pince admise, 1,2·d0 au moins, relève FT,1 de 12 % au plus, pour tout m et tout boulon (registre, B3)",
    0.10 < max(hausse.values()) <= 0.12, hausse)
fautes = []
for tp in (8.0, 12.0, 20.0, 25.0):
    suite = [calcul("platine_about_poteau", **dict(PLAT, tp_u=tp, bp_u=bp)) for bp in (160.0, 170.0, 186.0, 200.0, 230.0, 260.0, 300.0)]
    hors = [R for R in suite if R.b_p >= 186.0]
    if any(R.nT > 28.0 + 1e-9 for R in suite) or any(not pres(R.FT_Rd, hors[0].FT_Rd) for R in hors if pres(R.leff_T, hors[0].leff_T)):
        fautes.append((tp, [(R.b_p, R.nT, R.FT_Rd) for R in suite]))
chk("élargir la platine au-delà de l'aile du poteau n'augmente plus la résistance en traction (quatre épaisseurs)", not fautes, fautes[:2])

# ================================================================================================ 2 · βLf et la traction
print("=== 2. Cisaillement et traction : βLf dans l'interaction (§3.8(1)) ===")
LONG = dict(profil_P="HEB 300", nuance_P="S355", profil_S="IPE 600", nuance_S="S355", hp_u=500.0, bp_u=150.0, tp_u=10.0, nuance_pl="S355", p3_u=110.0,
            a_w=6.0, z_C=50.0, n1_u=6.0, boulon_u="M12", classe_boulon="8.8", p1_u=90.0, e1_u=25.0, opt_blf="Oui", V_Ed=270.0, N_Ed=225.0)
R3 = calcul("platine_about_poteau", **LONG)
fv, ft = 0.6 * 800 * 84.3 / 1.25 / 1e3, 0.9 * 800 * 84.3 / 1.25 / 1e3
chk("platine sur poteau, Lj = 450 mm : βLf = 0,8875, interaction 0,7832 + 0,2758 = 105,9 %, non vérifié",
    pres(R3.bLf, 0.8875) and pres(R3.ck["bvt"].Ed, 22.5 / (0.8875 * fv) + 18.75 / (1.4 * ft)) and taux(R3, "bvt") == 105.9
    and not R3.verified, (R3.bLf, R3.ck["bvt"].Ed))
LIGNE = dict(platine_about=("bvt", "Fv_Ed", "bLf"), platine_about_poteau=("bvt", "Fv_Ed", "bLf"),
             doubles_cornieres=("bi_P", "F_P", "bLf_P"), doubles_cornieres_poteau=("bi_P", "F_P", "bLf_P"))


def long_(cle, b, n1, p1, **v):
    u = dict(profil_S="IPE 600", boulon_u=b, N_Ed=1e-6, V_Ed=300.0, **v)
    if "platine" in cle:
        u.update(n1_u=float(n1), p1_u=p1, e1_u=40.0, hp_u=80.0 + (n1 - 1) * p1)
    else:
        u.update(n1P_u=float(n1), n1S_u=float(n1), p1P_u=p1, p1S_u=p1, e1P_u=40.0, e1S_u=40.0, LC_u=80.0 + (n1 - 1) * p1)
    return calcul(cle, **u)


fautes, reduits, vus = [], 0, 0
for cle, (k, fed, blf) in LIGNE.items():
    for b in ("M12", "M16", "M20"):
        for n1, p1 in ((2, 60.0), (5, 90.0), (6, 90.0), (8, 100.0)):
            for opt in ("Oui", "Non"):
                R = long_(cle, b, n1, p1, opt_blf=opt)
                vus += 1
                reduits += R[blf] < 1
                attendu = R[fed] / (R.Fv_Rd * R[blf])
                if not pres(R.ck[k].Ed, attendu, 1e-6) or (R[blf] < 1) != (opt == "Oui" and (n1 - 1) * p1 > 15 * R.d_b):
                    fautes.append((cle, b, n1, p1, opt, R.ck[k].Ed, attendu))
chk(f"NEd → 0 : l'interaction rejoint le cisaillement seul, βLf compris — les quatre attaches qui ont cette ligne ({vus} états, "
    f"βLf < 1 dans {reduits})", not fautes and reduits >= 20, fautes[:3])

# ================================================================================================ 3 · le glissement à l'ELS
print("=== 3. Catégorie B : le glissement se vérifie à l'ELS, traction comprise (§3.9.2) ===")
GLB = dict(profil_P="HEB 300", nuance_P="S355", profil_S="IPE 400", nuance_S="S355", hp_u=150.0, bp_u=210.0, tp_u=12.0, nuance_pl="S355", p3_u=110.0,
           a_w=6.0, z_C=50.0, n1_u=2.0, boulon_u="M20", classe_boulon="10.9", p1_u=70.0, e1_u=40.0, cat="B", mu_s=0.2, k_ser=0.7,
           V_Ed=150.0, N_Ed=170.0)
R4 = calcul("platine_about_poteau", **GLB)
fs = 0.2 * (0.7 * 1000 * 245 / 1e3 - 0.8 * 0.7 * 42.5) / 1.10
chk("platine sur poteau : Fs,Rd,ser = 0,2 × (171,5 − 0,8 × 29,75)/1,10 = 26,85 kN pour 26,25 : 97,7 %",
    pres(R4.ck["gl"].Rd, fs) and pres(R4.ck["gl"].Ed, 0.7 * 37.5) and taux(R4, "gl") == 97.7, (R4.ck["gl"].Ed, R4.ck["gl"].Rd))
R4C = calcul("platine_about_poteau", **dict(GLB, cat="C"))
chk("… catégorie C : l'ELU, sans kser", pres(R4C.ck["gl"].Rd, 0.2 * (171.5 - 0.8 * 42.5) / 1.25) and pres(R4C.ck["gl"].Ed, 37.5),
    (R4C.ck["gl"].Ed, R4C.ck["gl"].Rd))
fautes, vus = [], 0
for cle in LIGNE:
    k = "gl" if "platine" in cle else "gl_P"
    for V, N_ in ((100.0, 0.0), (120.0, 60.0), (60.0, 150.0), (200.0, 90.0)):
        for ks_ in (0.6, 0.7, 0.85, 1.0):
            a = calcul(cle, cat="B", classe_boulon="10.9", k_ser=ks_, V_Ed=V, N_Ed=N_)
            z = calcul(cle, cat="B", classe_boulon="10.9", k_ser=1.0, V_Ed=V * ks_, N_Ed=N_ * ks_)
            vus += 1
            if not pres(a.ck[k].eta, z.ck[k].eta):
                fautes.append((cle, V, N_, ks_, a.ck[k].eta, z.ck[k].eta))
chk(f"kser = k donne le même glissement que VEd et NEd multipliés par k (kser = 1), sur les quatre attaches ({vus} états)",
    not fautes, fautes[:3])

# ================================================================================================ 4 · une seule rangée
print("=== 4. Une seule rangée, un seul plan : Fb,ver,Rd ≤ 1,5·fu·d·t/γM2 (§3.6.1(10)) ===")
UNE = dict(profil_S="IPE 300", nuance_S="S235", nuance_pl="S235", n1_u=1.0, n2_u="2", e1_u=65.0, hp_u=130.0, tp_u=8.0, bp_u=200.0, p2_u=70.0,
           e2b_u=60.0, boulon_u="M20", classe_boulon="10.9", V_Ed=40.0, a_w=6.0)
R5 = calcul("plat_ame", **dict(UNE, d_nt=50.0))
chk("poutre–poutre : 80 kN pour 1,5 × 360 × 20 × 7,1/1,25 = 61,34 kN : 130,4 %, non vérifié",
    pres(R5.Fz_b, 80.0) and pres(R5.Fbv_S, 1.5 * 360 * 20 * 7.1 / 1.25 / 1e3) and taux(R5, "pdS") == 130.4 and not R5.verified,
    (R5.Fz_b, R5.Fbv_S, R5.ck["pdS"].eta))
R5P = calcul("plat_ame_poteau", **dict(UNE, tp_u=10.0, boulon_u="M24", V_Ed=50.0))
chk("sur poteau : 100 kN pour 73,61 kN : 135,8 %, non vérifié",
    pres(R5P.Fz_b, 100.0) and pres(R5P.Fbv_S, 1.5 * 360 * 24 * 7.1 / 1.25 / 1e3) and taux(R5P, "pdS") == 135.8 and not R5P.verified,
    (R5P.Fz_b, R5P.Fbv_S, R5P.ck["pdS"].eta))

R5B = calcul("plat_ame", profil_P="IPE 500", profil_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=40.0, e1_u=60.0, hp_u=120.0,
             bp_u=150.0, tp_u=10.0, z_C=55.0, a_w=6.0, V_Ed=50.0)
R5C = calcul("plat_ame_poteau", profil_S="IPE 300", n1_u=1.0, n2_u="2", p2_u=60.0, e2b_u=45.0, e1_u=60.0, hp_u=120.0, bp_u=160.0,
             tp_u=10.0, V_Ed=48.0)
chk("S355, M20 8.8 : 91,67 kN pour 80,09 kN (114,5 %) ; sur poteau, 92,0 kN (114,9 %) — non vérifiés",
    pres(R5B.Fz_b, 25 + 50 * 80 / 60) and pres(R5B.Fbv_S, 1.5 * 470 * 20 * 7.1 / 1.25 / 1e3) and taux(R5B, "pdS") == 114.5
    and pres(R5C.Fz_b, 24 + 48 * 85 / 60) and taux(R5C, "pdS") == 114.9 and not R5B.verified and not R5C.verified,
    (R5B.Fz_b, R5B.Fbv_S, R5B.ck["pdS"].eta, R5C.Fz_b, R5C.ck["pdS"].eta))


def tableau_34(R, t, fu, e1, e2, p1, p2, n1, n2):
    """Fb,Rd du Tableau 3.4, vertical et horizontal, écrit à part du moteur (kN)."""
    d, d0, fub = R.d_b, R.d_0, R.f_ub
    abv = min([e1 / 3 / d0, fub / fu, 1] + ([p1 / 3 / d0 - 0.25] if n1 > 1 else []))
    k1v = min([2.8 * e2 / d0 - 1.7, 2.5] + ([1.4 * p2 / d0 - 1.7] if n2 > 1 else []))
    abh = min([e2 / 3 / d0, fub / fu, 1] + ([p2 / 3 / d0 - 0.25] if n2 > 1 else []))
    k1h = min([2.8 * e1 / d0 - 1.7, 2.5] + ([1.4 * p1 / d0 - 1.7] if n1 > 1 else []))
    kt = 0.8 if R.d_0 > find(DB["boulons"], R.boulon)["d0"] else 1
    f0 = fu * d * t / R.u.gamma_M2 / 1e3
    return k1v * abv * f0 * kt, k1h * abh * f0 * kt, 1.5 * f0


fautes, plafonnes, vus = [], 0, 0
for cle in ("plat_ame", "plat_ame_poteau"):
    for n1 in (1, 2, 3):
        for b in ("M16", "M20", "M24"):
            for e1 in (40.0, 65.0):
                for d0 in (None, find(DB["boulons"], b)["d0"] + 3.0):
                    R = calcul(cle, n1_u=float(n1), n2_u="2", p2_u=70.0, p1_u=70.0, e1_u=e1, hp_u=2 * e1 + (n1 - 1) * 70.0, bp_u=200.0,
                               e2b_u=60.0, boulon_u=b, classe_boulon="10.9", d0_u=d0, V_Ed=60.0)
                    pieces = (("L", R.t_p, R.fu_L, min(R.e_1, R.e1bot), R.e2_p), ("S", R.tw_S, R.fu_S, R.e1b_S, R.e2b))
                    for K, t, fu, ea, eb in pieces:
                        v, h, plafond = tableau_34(R, t, fu, ea, eb, 70.0, 70.0, n1, 2)
                        vus += 1
                        plafonnes += n1 == 1 and max(v, h) > plafond
                        if n1 == 1:
                            v = min(v, plafond)
                        if not (pres(R["Fbv_" + K], v) and pres(R["Fbh_" + K], h)):
                            fautes.append((cle, n1, b, e1, d0, K, R["Fbv_" + K], v, R["Fbh_" + K], h))
chk(f"plats d'âme : à une rangée, Fb,ver,Rd plafonnée, Fb,hor,Rd inchangée ; à deux ou trois, le Tableau 3.4 tel quel "
    f"({vus} pièces, {plafonnes} plafonnées)", not fautes and plafonnes >= 10, fautes[:2])
fautes, plafonnes, vus = [], 0, 0
for cle in ("doubles_cornieres", "doubles_cornieres_poteau"):
    for n1 in (1, 2, 3):
        for b in ("M16", "M20", "M24"):
            for tc in ("L150x150x12", "L120x120x12"):
                for n2P in ("1", "2"):
                    u = dict(n1P_u=float(n1), n1S_u=float(n1), n2S_u="2", p2_S=60.0, n2P_u=n2P, p2_P=60.0, corn_u=tc, e1P_u=60.0, e1S_u=60.0,
                             p1P_u=80.0, p1S_u=80.0, LC_u=120.0 + (n1 - 1) * 80.0, boulon_u=b, z_C=60.0, V_Ed=80.0)
                    R = calcul(cle, **u)
                    vus += 1
                    f1 = 1.5 * R.fu_C * R.d_b * R.t_C / R.u.gamma_M2 / 1e3
                    fp = 1.5 * R.fu_P * R.d_b * (R.get("t_appui") or R.tw_P) / R.u.gamma_M2 / 1e3
                    libre = {K: R["k1v_" + K] * R["abv_" + K] / 1.5 for K in "ABSP"}         # Tableau 3.4 / plafond
                    for K, pl in (("A", f1), ("P", fp)):
                        attendu = pl * (min(libre[K], 1) if n1 == 1 else libre[K])
                        plafonnes += n1 == 1 and libre[K] > 1
                        if not pres(R["Fbv_" + K], attendu) or (("Fb1_" + K) in R) != (n1 == 1):
                            fautes.append((cle, n1, b, K, R["Fbv_" + K], attendu))
                    if not pres(R.Fbv_B, f1 * libre["B"]) or not pres(R.Fbh_A, R.k1h_A * R.abh_A * f1 / 1.5):
                        fautes.append((cle, n1, b, "B ou horizontal", R.Fbv_B, R.Fbh_A))
chk(f"doubles cornières : le groupe P à une rangée est plafonné (aile A et élément porteur) ; le groupe S (deux plans), "
    f"l'horizontale et les rangées multiples ne changent pas ({vus} états, {plafonnes} plafonds)", not fautes and plafonnes >= 10, fautes[:3])

# ================================================================================================ 4 bis · la 2e file
print("=== 4 bis. Poutre grugée à deux files : le moment saisi s'ajoute à la 2e file (MSB P5 §4.2.3.2) ===")
DEUX = dict(corn_u="L150x150x12", LC_u=290.0, n1S_u=4.0, n1P_u=4.0, p1S_u=70.0, p1P_u=70.0, e1S_u=40.0, e1P_u=40.0, n2S_u="2", p2_S=60.0,
            e2b_u=40.0, gA_u=60.0, l_n=160.0, profil_S="IPE 400")
R6 = calcul("doubles_cornieres", **dict(DEUX, profil_P="IPE 450", d_nt=50.0, z_C=55.0, V_Ed=370.0, M_Ed=4.0))
R6P = calcul("doubles_cornieres_poteau", **dict(DEUX, d_nt=40.0, z_C=50.0, V_Ed=380.0, M_Ed=8.0))
chk("cornières poutre–poutre : 40,70 + 4 = 44,70 kNm, 106,5 % ; sur poteau : 41,80 + 8 = 49,80 kNm, 116,9 % — non vérifiés",
    pres(R6.ck["m2"].Ed, 370 * 0.110 + 4) and taux(R6, "m2") == 106.5 and pres(R6P.ck["m2"].Ed, 380 * 0.110 + 8)
    and taux(R6P, "m2") == 116.9 and not R6.verified and not R6P.verified,
    (R6.ck["m2"].Ed, R6.ck["m2"].eta, R6P.ck["m2"].Ed, R6P.ck["m2"].eta))
fautes = []
for cle in ("plat_ame", "plat_ame_poteau", "doubles_cornieres", "doubles_cornieres_poteau"):
    base = (dict(DEUX, profil_P="IPE 450") if cle == "doubles_cornieres" else dict(DEUX)) if "cornieres" in cle else dict(
        profil_S="IPE 400", n1_u=4.0, n2_u="2", p2_u=60.0, p1_u=70.0, e1_u=40.0, hp_u=290.0, bp_u=170.0, e2b_u=40.0, l_n=160.0)
    base.update(d_nt=45.0, z_C=55.0)
    for V in (80.0, 250.0):
        z = calcul(cle, **dict(base, V_Ed=V, M_Ed=0.0))
        for M_ in (4.0, -4.0, 9.5):
            R = calcul(cle, **dict(base, V_Ed=V, M_Ed=M_))
            if not (R.ck["m2"].active and z.ck["m2"].active and pres(R.ck["m2"].Ed - z.ck["m2"].Ed, abs(M_))
                    and pres(R.ck["mN"].Ed - z.ck["mN"].Ed, abs(M_)) and pres(z.ck["m2"].Ed, V * 0.110)):
                fautes.append((cle, V, M_, R.ck["m2"].active, R.ck["m2"].Ed, z.ck["m2"].Ed))
chk("les quatre attaches grugées à deux files : MEd saisi = m donne m kNm de plus à la 2e file, comme au bout du grugeage",
    not fautes, fautes[:3])

# ================================================================================================ 5 · la compression
print("=== 5. Platines d'about sous une compression NEd : dite, jamais calculée (choix du bureau) ===")
MOT = SCI.COMPRESSION
fautes = []
for cle in ("platine_about", "platine_about_poteau"):
    R0 = calcul(cle, V_Ed=100.0, N_Ed=0.0)
    for N_ in (-0.1, -80.0, -800.0, -5000.0):
        R = calcul(cle, V_Ed=100.0, N_Ed=N_)
        if ([(c.key, c.Ed, c.Rd) for c in R.checks if c.active] != [(c.key, c.Ed, c.Rd) for c in R0.checks if c.active]
                or R.a_verifier != MOT or MOT not in R.statut or not R.verified or A.niveau_R(R) != "v" or R.justifier_detail
                or any(x.id == "N_comp" for x in R.alerts)):                      # (le statut le dit : pas une fois de plus)
            fautes.append((cle, N_, R.statut, [x.id for x in R.alerts]))
        R = calcul(cle, V_Ed=5000.0, N_Ed=N_)                                     # non vérifiée : l'avis, avec l'effort
        a = [x for x in R.alerts if x.id == "N_comp"]
        titre, detail = A.CONFIGS[cle].N.ligne_alerte(a[0], R) if a else ("", "")
        if R.verified or MOT in R.statut or len(a) != 1 or a[0].block or titre.lower() != MOT.lower() or "NEd = −" not in detail:
            fautes.append((cle, N_, R.statut, titre, detail))
    for N_ in (0.0, 60.0):
        R = calcul(cle, V_Ed=100.0, N_Ed=N_)
        if any(x.id == "N_comp" for x in R.alerts) or MOT in R.justifier:
            fautes.append((cle, N_, R.statut))
chk("NEd < 0 : les mêmes vérifications qu'à NEd = 0 ; le point est dit une fois — la raison du statut, ou l'avis d'une attache non "
    "vérifiée — et rien à NEd ≥ 0",
    not fautes, fautes[:3])

# ================================================================================================ 6 · μ, ks, kser, krot
print("=== 6. Les coefficients qui ne dépassent pas 1 : refusés à la saisie et à l'ouverture d'une note ===")
SEPT = SIX + ("eclisses",)
fautes, admis, vus = [], [], 0
for cle in SEPT:
    cfg = A.CONFIGS[cle]
    for k in ("mu_s", "k_s", "k_ser", "k_rot"):
        if k not in cfg.E.CHAMPS:
            continue
        for x, bon in (("3", False), ("10", False), ("1,01", False), ("0", False), ("-0,3", False), ("0,05", True), ("0,5", True), ("1", True)):
            e = etat(cle, cat="B")
            u = e["assemblages"][0]["values"]
            avant = dict(u)
            msg = A.modifier(e, ["v", k], x)
            vus += 1
            if (msg is None) != bon or (not bon and u != avant):
                fautes.append((cle, k, x, msg))
            u[k] = float(x.replace(",", "."))                             # la même valeur dans une note RELUE
            if any(c == k for c, _m in A.saisies_refusees(cfg, u)) != (not bon):
                fautes.append((cle, k, x, "note relue", A.saisies_refusees(cfg, u)))
    u = etat(cle, cat="A", mu_s=3.0)["assemblages"][0]["values"]
    if A.saisies_refusees(cfg, u):
        admis.append((cle, A.saisies_refusees(cfg, u)))
chk(f"μ, ks, le rapport ELS/ELU et la réduction du groupe P : ]0 ; 1] sur les sept attaches boulonnées ({vus} saisies)", not fautes, fautes[:3])
chk("en catégorie A, un μ qui ne sert pas ne bloque pas une note relue", not admis, admis)
fautes, abimees = [], 0
for cle in SEPT:                                                          # une note abîmée : NaN, l'infini (le moteur les lirait 0)
    cfg = A.CONFIGS[cle]
    for x in (float("nan"), float("inf"), float("-inf")):
        e = etat(cle)
        u = A._actif(e)["values"]
        champs = [k for k, f_ in cfg.E.CHAMPS.items() if f_["t"] == "n" and k not in cfg.listes and cfg.E.champ_visible(u, k)]
        abimees += len(champs)
        for k in champs:
            e2 = etat(cle, **{k: x})
            try:
                refus = dict(A.saisies_refusees(cfg, A._actif(e2)["values"]))
                b = A._bilan(cfg, A._actif(e2))
            except (ValueError, OverflowError) as err:                    # (un nombre de rangées NaN : l'arrondi lève)
                fautes.append((cle, k, x, type(err).__name__))
                continue
            if k not in refus or A._nom_champ(cfg, k) not in refus[k] or b["niveau"] in ("p", "f") or b["taux"] is not None:
                fautes.append((cle, k, x, refus.get(k), b["statut"]))
chk(f"une valeur non finie dans une note relue : refusée avec le nom du champ, le verdict est suspendu — chaque champ numérique "
    f"visible des sept attaches ({abimees} valeurs)", not fautes and abimees >= 300, (abimees, fautes[:3]))
fautes, vus = [], 0
for cle in A.ordre():                                                     # l'épaisseur et la largeur d'une platine ou d'un plat, le massif d'un pied
    cfg = A.CONFIGS[cle]
    for k in ("tp_u", "bp_u", "lp_u", "hc_u", "hef"):
        for x in (0.0, -5.0) if k in cfg.E.CHAMPS else ():
            e = etat(cle)
            avant = dict(A._actif(e)["values"])
            msg = A.modifier(e, ["v", k], str(x).replace(".", ","))
            b = A._bilan(cfg, A._actif(etat(cle, **{k: x})))
            vus += 1
            if "une valeur strictement positive est attendue" not in str(msg) or A._actif(e)["values"] != avant or b["niveau"] in ("p", "f") or b["taux"] is not None:
                fautes.append((cle, k, x, msg, b["statut"], b["taux"]))
chk(f"une cote nulle ou négative (tp, bp ; lp, hef, hc du pied) : refusée du même mot à la saisie, le verdict d'une note relue est suspendu ({vus} saisies)",
    not fautes and vus == 26, (vus, fautes[:4]))
fautes = []
for cle in SIX:                                                           # le trou imposé où le boulon n'entre pas
    cfg = A.CONFIGS[cle]
    for b, d in (("M16", 16), ("M20", 20), ("M27", 27)):
        for x, bon in ((d - 1, False), (d, False), (5, False), (d + 0.5, True), (d + 2, True)):
            e = etat(cle, boulon_u=b)
            msg = A.modifier(e, ["v", "d0_u"], str(x).replace(".", ","))
            relue = [m for k, m in A.saisies_refusees(cfg, A._actif(etat(cle, boulon_u=b, d0_u=float(x)))["values"]) if k == "d0_u"]
            if (msg is None) != bon or bool(relue) == bon or (not bon and b not in msg):
                fautes.append((cle, b, x, msg, relue))
chk("un trou imposé qui n'est pas plus grand que le boulon : refusé à la saisie et à l'ouverture d'une note, avec le boulon nommé",
    not fautes, fautes[:3])
fautes = []
for cle in SEPT:
    N_ = A.CONFIGS[cle].N
    for cat in ("A", "B", "C"):
        for mu in (0.2, 0.5, 0.51, 0.8, 1.0):
            R = calcul(cle, cat=cat, mu_s=mu, classe_boulon="10.9")
            a = [x for x in R.alerts if x.id == "mu_haut"]
            lu = [N_.ligne_alerte(x, R) for x in a]
            if len(a) != (1 if (cat != "A" and mu > 0.5) else 0) or any(x.block for x in a) \
                    or any(x != (FR.TITRES["mu_haut"], f"μ = {str(mu).replace('.0', '').replace('.', ',')}") for x in lu):
                fautes.append((cle, cat, mu, [x.id for x in R.alerts], lu))
chk("μ entre 0,5 et 1 (au-dessus du Tableau 3.7) : un avis, sous le même titre et avec sa valeur, en catégories B et C — et seulement "
    "là ; les sept attaches boulonnées", not fautes, fautes[:3])

# ================================================================================================ 7 · l'écran et la note
print("=== 7. L'écran et la note : la formule écrite est celle du calcul, elle se refait à la main ===")
CAS = dict(doubles_cornieres_poteau=[("le bout de l'aile commande", R1), ("chaînage", calcul("doubles_cornieres_poteau", **dict(
               CORN, nat_N=A.CONFIGS["doubles_cornieres_poteau"].E.NAT_TYING))),
               ("dans l'âme", calcul("doubles_cornieres_poteau", appui=A.CONFIGS["doubles_cornieres_poteau"].E.APPUI_AME, profil_P="HEB 400", N_Ed=80.0)),
               ("βLf et catégorie B", long_("doubles_cornieres_poteau", "M12", 6, 90.0, opt_blf="Oui", cat="B", k_ser=0.7, classe_boulon="10.9")),
               ("moment à la 2e file", R6P), ("groupe P à une rangée", calcul(
                   "doubles_cornieres_poteau", n1P_u=1.0, n1S_u=1.0, n2S_u="2", p2_S=60.0, corn_u="L150x150x12", e1P_u=60.0, e1S_u=60.0,
                   LC_u=120.0, z_C=60.0, V_Ed=60.0))],
           platine_about_poteau=[("le bout de l'aile commande", R2), ("chaînage", calcul("platine_about_poteau", **dict(
               PLAT, nat_N=A.CONFIGS["platine_about_poteau"].E.NAT_TYING))), ("dans l'âme", calcul(
                   "platine_about_poteau", appui=A.CONFIGS["platine_about_poteau"].E.APPUI_AME, profil_P="HEB 400", N_Ed=80.0)),
               ("βLf", R3), ("glissement ELS", R4), ("glissement ELU", R4C), ("compression", calcul("platine_about_poteau", N_Ed=-800.0))],
           platine_about=[("βLf", long_("platine_about", "M12", 6, 90.0, opt_blf="Oui", d_nt=0.0)),
                          ("glissement ELS", calcul("platine_about", cat="B", classe_boulon="10.9", k_ser=0.7, N_Ed=60.0)),
                          ("compression", calcul("platine_about", N_Ed=-800.0))],
           plat_ame=[("une rangée", R5), ("une rangée, trou de 25", calcul("plat_ame", **dict(UNE, d_nt=50.0, d0_u=25.0)))],
           doubles_cornieres=[("moment à la 2e file", R6), ("groupe P à une rangée", calcul(
               "doubles_cornieres", n1P_u=1.0, n1S_u=1.0, n2S_u="2", p2_S=60.0, corn_u="L150x150x12", e1P_u=60.0, e1S_u=60.0, LC_u=120.0,
               z_C=60.0, V_Ed=60.0))],
           plat_ame_poteau=[("une rangée", R5P), ("une rangée, chaînage", calcul("plat_ame_poteau", **dict(
               UNE, N_Ed=40.0, nat_N=A.CONFIGS["plat_ame_poteau"].E.NAT_TYING)))])
for cle, cas in CAS.items():
    EV.verifier_developpements(cle, DV[cle].developpement, cas, chk, SANS_FORMULE)


def ligne_note(cle, R, k, nom):
    """La ligne ``nom`` du développement de la vérification ``k`` : (formule, valeurs, résultat), telle qu'imprimée."""
    from acier.note_a3 import developpement as D
    dev = DV[cle].developpement(R, R.ck[k])
    for s in D.substitutions(dev):
        if s.nom == nom:
            return " ".join(x for x in D.colonnes(s) if x)
    return ""


LUES = [("doubles_cornieres_poteau", R1, "tsA", "n", "min(e2 ; e ; 1,25·m)"), ("platine_about_poteau", R2, "ptT", "n", "min(e2 ; e ; 1,25·m)"),
        ("platine_about_poteau", R3, "bvt", "Σ", "Fv,Ed/(βLf·Fv,Rd)"), ("platine_about_poteau", R4, "gl", "Fs,Rd", "0,8·Ft,Ed·kser"),
        ("plat_ame", R5, "pdS", "Fb,ver,Rd", "min(k1,ver·αb,ver ; 1,5)·fu·d·tw/γM2"),
        ("plat_ame_poteau", R5P, "pdS", "Fb,ver,Rd", "min(k1,ver·αb,ver ; 1,5)·fu·d·tw/γM2"),
        ("doubles_cornieres", CAS["doubles_cornieres"][1][1], "pdA", "Fb,ver,Rd", "min(k1,ver·αb,ver ; 1,5)·fu·d·tc/γM2"),
        ("doubles_cornieres", R6, "m2", "MEd", "+ |MEd,parasite|"), ("doubles_cornieres_poteau", R6P, "m2", "MEd", "+ |MEd,parasite|")]
lus = [(cle, k, nom, ligne_note(cle, R, k, nom)) for cle, R, k, nom, _ in LUES]
chk("la note écrit les formules corrigées (n, l'interaction, le glissement, le plafond d'une rangée, la 2e file)",
    all(re.sub(r"\s", "", motif) in re.sub(r"\s", "", x[3]) for (_c, _R, _k, _n, motif), x in zip(LUES, lus)), lus)
FENETRES = [(R1, "tsA", ("n = min(e2 ; e ; 1,25·m)", "e = 15,8 mm", "n = 15,8 mm")), (R2, "ptT", ("n = min(e2 ; e ; 1,25·m)", "e = 28,0 mm", "n = 28,0 mm")),
            (R3, "bvt", ("Fv,Ed/(βLf·Fv,Rd)", "βLf = 0,887")), (R4, "gl", ("0,8·Ft,Ed·kser", "kser = 0,70")),
            (R5, "pdS", ("Fb,ver,Rd ≤ 1,5·fu·d·tw/γM2", "une rangée, un plan (§3.6.1(10)) : rondelles sous la tête et sous l'écrou", "1,5·fu·d·t/γM2 = 61,3 kN")),
            (R5P, "pdS", ("Fb,ver,Rd ≤ 1,5·fu·d·tw/γM2", "1,5·fu·d·t/γM2 = 73,6 kN")),
            (R6P, "m2", ("+ |MEd|", "|MEd| = 8,00 kNm", "gh + e2,b + p2 = 110 mm"))]
manque = [(k, m) for R, k, motifs in FENETRES for m in motifs if m not in R.ck[k].formula + " | " + R.ck[k].vals]
chk("la fenêtre de calcul écrit la même formule et la valeur de chaque terme", not manque, manque)
fautes, lignes = [], 0
for cle in SIX:                                                           # le γ écrit au glissement est celui du calcul
    for cat in "BC":
        R = calcul(cle, cat=cat, classe_boulon="10.9", N_Ed=60.0)
        for k in ("gl", "gl_S", "gl_P"):
            if k in R.ck and R.ck[k].active:
                f, traction = R.ck[k].formula, k == "gl_P" or "platine" in cle
                lignes += 1
                if ("/γM3,ser" in f) != (cat == "B") or "/γM3" not in f or ("·kser" in f) != (cat == "B" and traction):
                    fautes.append((cle, cat, k, f))
chk(f"glissement : la formule de la fenêtre porte γM3,ser (et kser sur la traction) en catégorie B, γM3 en catégorie C ({lignes} lignes)",
    not fautes and lignes == 16, (lignes, fautes[:3]))


def fenetre(cle, R, c):
    """Une vérification dans sa fenêtre de calcul, en texte nu : la formule générale, puis « symbole = valeur »."""
    aide, lignes = A.CONFIGS[cle].formules(R, c)
    return " | ".join([A.indices(aide)] + [" = ".join(list(x["parts"]) + [x["res"]]) for x in lignes]).replace("_", "")


def nombre(x, nd=0):
    return f"{x:.{nd}f}".replace(".", ",") if nd else f"{x:g}".replace(".", ",")


# la relation générale : un facteur dont dépend Ed ou Rd d'une ligne est NOMMÉ, avec sa valeur, dans la fenêtre de cette ligne
# (deux calculs qui ne diffèrent que par lui, sur les six attaches)
GLISSE = dict(classe_boulon="10.9", N_Ed=40.0, V_Ed=90.0)
FACTEURS = [("k_ser", 0.7, 0.6, "kser", dict(GLISSE, cat="B")), ("mu_s", 0.35, 0.45, "μ", dict(GLISSE, cat="B")),
            ("mu_s", 0.35, 0.45, "μ", dict(GLISSE, cat="C")), ("k_s", 0.85, 0.75, "ks", dict(GLISSE, cat="C")),
            ("k_rot", 0.85, 0.75, "k", dict(V_Ed=90.0)), ("opt_blf", "Oui", "Non", "βLf", dict(N_Ed=40.0))]
fautes, touchees = [], {}
for cle in SIX:
    E_ = A.CONFIGS[cle].E.CHAMPS
    longs = dict(profil_S="IPE 600", boulon_u="M12", **({"n1_u": 6.0, "p1_u": 90.0, "e1_u": 25.0, "hp_u": 500.0} if "n1_u" in E_ else dict(
        n1P_u=6.0, n1S_u=6.0, p1P_u=90.0, p1S_u=90.0, e1P_u=25.0, e1S_u=25.0, LC_u=500.0)))
    for champ, x, y, nom, v in FACTEURS:
        if champ not in E_:
            continue
        a, b = (calcul(cle, **dict(v, **(longs if champ == "opt_blf" else {}), **{champ: z})) for z in (x, y))
        for ca, cb in zip(a.checks, b.checks):
            if not (ca.active and cb.active) or (pres(ca.Ed, cb.Ed) and pres(ca.Rd, cb.Rd)):
                continue
            t = fenetre(cle, a, ca)
            touchees[champ] = touchees.get(champ, 0) + 1
            valeur = ("0,887", "0,888") if champ == "opt_blf" else (nombre(x), nombre(x, 2))
            if nom not in t or not any(z in t for z in valeur):
                fautes.append((cle, ca.key, champ, t))
chk(f"un facteur qui change une ligne (kser, μ, ks, krot, βLf) est écrit dans sa fenêtre, avec sa valeur : {touchees}",
    not fautes and min(touchees.get(k, 0) for k in ("k_ser", "mu_s", "k_s", "k_rot", "opt_blf")) >= 2, fautes[:3])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
