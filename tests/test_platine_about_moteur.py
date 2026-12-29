# -*- coding: utf-8 -*-
"""Moteur de l'assemblage par platine d'about de hauteur partielle.

Chaque garantie rougit si on la retire :
  1. EXEMPLE PUBLIÉ (MSB Part 5 §2.4, Worked Example: Partial depth end
     plate — IPE A 550 S275, platine 430×200×12 S275, 12 M20 8.8, p3 = 140,
     VEd = 550 kN, tying 275 kN) : les valeurs imprimées, EN DIRECT, effort
     tranchant ET tying.
  2. RÈGLES DU GUIDE : groupe de boulons du SCI P358 Check 8 (UNE pression
     diamétrale, la plus petite, comparée à 0,8·Fv,Rd — règle retenue le
     27/11/2026 ; l'ancienne, trois branches du MSB plafonnées, reste
     testée comme fonction), rupture de bloc k = 1 / 0,5 selon
     hp ≥ 1,36·p3, coefficients de pleine résistance 0,46 / 0,48 / 0,55,
     ductilité tp ≤ 0,36·d·√(fub/fy).
  3. TRONÇON EN T : les DEUX ailes portées par une seule résistance (pas de
     ×2), mode 1 par la méthode 2, Σleff = hp sur les détails courants ;
     ELU (fy/γM0) ≠ tying (fu/γMu) ; tying vérifié SEUL.
  4. CAS PAR DÉFAUT : ancres partagées avec les deux autres modules.
  5. ALERTES ET DOMAINE ; 6. PRÉDIM ; 7. ROBUSTESSE ; 8. RÉGRESSION FIGÉE.

Lancement : python3 tests/test_platine_about_moteur.py
"""
import json
import math
import os
import random
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages.poutre_poutre.platine_about import moteur  # noqa: E402
from acier.assemblages import mecanique as MEC  # noqa: E402

# Lot A (16/11/2026) : les exemples publiés et les calculs à la main ci-dessous gardent LEUR matériau (EN 1993-1-1
# tableau 3.1, sans épaisseur : S355 355/510, S275 275/430 — la table du corrigé de référence) ; ce sont des
# validations de FORMULES. Les notes prennent la table belge (tableau 3.3 ANB), contrôlée à la section « Lot A ».
sys.path.insert(0, os.path.join(RACINE, "tests"))
import lot_a_materiau as LA  # noqa: E402
from acier.bibliotheques import PERSO  # noqa: E402


def calcul_main(u=None):
    """Le moteur sur le matériau des calculs à la main de cette suite (validation de formules)."""
    return moteur.compute(u, LA.TABLEAU_3_1)
from acier.assemblages.poutre_poutre.platine_about.benchmark import WE, run_bench  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, tol):
    return abs(a - b) <= tol * abs(b)


S3 = math.sqrt(3)

# ================================================================
print("=== 1. Exemple publié : MSB Part 5 §2.4 (platine d'about partielle) ===")
R = calcul_main(WE)
chk("géométrie : e2 = (200 − 140)/2 = 30, e1' = 40, 12 boulons", R.e_2 == 30 and R.e1bot == 40 and R.n_b == 12)
# LE HARNAIS SUIT (lot de clôture du 27/11/2026) : il figeait l'aire hp·tw du MSB (614 kN) ; le bureau a retenu
# Av = 0,9·hp·tw (SCI P358 Check 4) — 0,9 × 614,4 = 553,0 kN ; l'aire TENDUE reste tw·hp (3870 mm²)
chk("âme portée : 0,9·hp·tw·fy/√3 = 553 kN (Av = 0,9 × 3870 = 3483 mm² ; le MSB imprime 614 kN sans le 0,9)",
    pres(R.ck["vwS"].Rd, 0.9 * 430 * 9 * 275 / S3 / 1000, 1e-12) and pres(R.ck["vwS"].Rd / 0.9, 614, 0.01)
    and pres(R.Av_w, 3483, 1e-12) and R.At_w == 3870, str(R.ck["vwS"].Rd))
chk("un boulon : Fv,Rd = 94 kN", pres(R.Fv_Rd, 94, 0.01), str(R.Fv_Rd))
chk("pression diamétrale, boulons d'extrémité = 107 kN (source : αb arrondi à 0,61)", pres(R.Fbb_L, 107, 0.01),
    str(R.Fbb_L))
chk("pression diamétrale, boulons intérieurs = 142 kN", pres(R.Fbi_L, 142, 0.01), str(R.Fbi_L))
chk("groupe : Fb,Rd,min > 0,8·Fv,Rd → 0,8·n·Fv,Rd = 902 kN (les deux guides s'accordent ici)",
    pres(R.ck["bg"].Rd, 902, 0.01) and R.branche_g.startswith("0,8"), str(R.ck["bg"].Rd))
chk("platine : min(brut ; net ; bloc) = rupture de bloc 1182 kN",
    pres(min(R.ck["pcg"].Rd, R.ck["pcn"].Rd, R.ck["pcb"].Rd), 1182, 0.01)
    and R.ck["pcb"].Rd < R.ck["pcg"].Rd < R.ck["pcn"].Rd)
chk("bloc avec k = 1 car hp = 430 ≥ 1,36·p3 = 190,4 (avec k = 0,5 on tomberait à ≈ 1103)",
    R.k_bloc == 1 and R.hp_136)
chk("tying – platine en flexion = 493 kN (source : m arrondi à 59)", pres(R.ck["ptT"].Rd, 493, 0.01),
    str(R.ck["ptT"].Rd))
chk("tying – âme de la poutre en traction tw·hp·fu/γMu = 1513 kN", pres(R.ck["tnS"].Rd, 1513, 0.01),
    str(R.ck["tnS"].Rd))
chk("pleine résistance S275 : a ≥ 0,48·tw (4,32 mm ≤ 5,6)", pres(R.k_plein, 0.48, 0.005)
    and pres(R.a_plein, 0.48 * 9, 0.005) and not any(a.id == "a_rec" for a in R.alerts))
chk("dimensionnante en cisaillement : âme de la poutre, 550/553 = 0,995 (0,90 avant le 0,9 du SCI)",
    R.gov.key == "vwS" and pres(R.eta_max, 550 / (0.9 * 614.4450), 1e-4) and R.verified, R.gov.key)
chk("tying 275/493 = 0,56 (sans interaction avec VEd : vérifié seul)",
    pres(R.ck["ptT"].eta, 0.559, 0.01) and not R.ck["bvt"].active and R.Ft_Ed == 0)
chk("ductilité : tp = 12 ≤ 0,36·20·√(800/275) = 12,28 mm (de justesse, comme le guide)",
    pres(R.tp_max, 12.28, 0.001) and R.rec_tp)
B = run_bench()
chk("benchmark : statut VALIDÉ, pire écart ≤ 1 %", B["ok"] and B["statut"] == "VALIDÉ" and B["worst"] <= 0.01,
    f"{B['statut']} {B['worst']}")

# ================================================================
print("\n=== 2. Règles du guide ===")
# GROUPE DE BOULONS — SCI P358 Check 8, règle RETENUE (27/11/2026) : une seule pression diamétrale, la plus petite
from acier.assemblages import sci as SCI  # noqa: E402
chk("SCI Check 8 : Fb,Rd ≤ 0,8·Fv,Rd → n·Fb,Rd ; sinon 0,8·n·Fv,Rd — la plus petite pression de la liste",
    SCI.groupe_boulons(100, [60, 80, 95], 6) == (6 * 60, "n·Fb,Rd (plus petite pression diamétrale)")
    and SCI.groupe_boulons(100, [85, 80, 95], 6) == (6 * 80, "n·Fb,Rd (plus petite pression diamétrale)")
    and SCI.groupe_boulons(100, [85, 81, 95], 6) == (0.8 * 6 * 100, "0,8·n·Fv,Rd (cisaillement des boulons)"))
# l'élément PORTEUR entre dans le minimum : âme porteuse de 5 mm S235 sous une platine de 10 mm S355
_Rm = calcul_main(dict(profil_P=PERSO, hP_u=390, bP_u=300, twP_u=5, tfP_u=19, rP_u=27, nuance_P="S275"))
chk("l'élément porteur entre dans le minimum (âme porteuse de 5 mm : Fb,Rd,2 = 2,5·0,659·430·20·5/1,25 = 56,7 kN "
    "< 0,8·Fv,Rd = 75,3 → 6 × 56,7 = 340,1 kN)",
    pres(_Rm.Fbi_P, 2.5 * (60 / 66 - 0.25) * 430 * 20 * 5 / 1.25 / 1000, 1e-12) and _Rm.Fb_min == _Rm.Fbi_P
    and pres(_Rm.ck["bg"].Rd, 6 * _Rm.Fbi_P, 1e-12) and _Rm.branche_g.startswith("n·Fb,Rd"),
    f"{_Rm.Fbi_P} {_Rm.ck['bg'].Rd} {_Rm.branche_g}")
# ANCIENNE règle (MSB P5 §2.2.4, trois branches plafonnées) : la fonction reste, pour le test ancien / nouveau
# (tests/test_assemblages_cloture.py) ; le calcul ne l'appelle plus. (29/12/2026, étape 5 : elle n'a plus qu'UNE
# définition, mecanique.groupe_boulons — la copie de ce moteur est partie.)
chk("branche ΣFb,Rd si (Fb,Rd)max ≤ Fv,Rd",
    MEC.groupe_boulons(100, 60, 80, 2, 4) == (2 * 60 + 4 * 80, "ΣFb,Rd (pression diamétrale)"))
chk("branche ns·(Fb,Rd)min entre les deux (sous le plafond)",
    MEC.groupe_boulons(80, 50, 90, 2, 4) == (6 * 50, "ns·(Fb,Rd)min"))
chk("branche 0,8·ns·Fv,Rd si Fv,Rd ≤ (Fb,Rd)min",
    MEC.groupe_boulons(50, 60, 80, 2, 4)[0] == 0.8 * 6 * 50)
# PLAFOND (correction du 25/11/2026, audit — le harnais SUIT : il figeait « le 0,8 seulement en troisième branche »,
# qui rendait 563 kN à tp = 11,1 mm et 452 kN à tp = 11,2 mm)
chk("plafond 0,8·ns·Fv,Rd dans les trois branches : 6 × 60 = 360 ramené à 336, ΣFb = 582 ramené à 480",
    MEC.groupe_boulons(70, 60, 80, 2, 4) == (0.8 * 6 * 70, "0,8·ns·Fv,Rd (cisaillement des boulons)")
    and MEC.groupe_boulons(100, 95, 98, 2, 4)[0] == 0.8 * 6 * 100)
_serie = [calcul_main(dict(tp_u=t)).ck["bg"].Rd for t in (8, 9, 10, 11, 11.1, 11.2, 12, 14, 16)]
chk("le groupe ne DESCEND jamais quand la platine s'épaissit (tp de 8 à 16 mm, cas par défaut)",
    all(b >= a - 1e-9 for a, b in zip(_serie, _serie[1:])), str(_serie))
R0 = calcul_main(dict())
chk("cas par défaut : Fb,Rd,min = Fb,ext 91,66 > 0,8·Fv,Rd = 75,26 → 0,8·6·94,08 = 451,58 kN (la même valeur "
    "que l'ancienne règle plafonnée)",
    R0.branche_g == "0,8·n·Fv,Rd (cisaillement des boulons)" and pres(R0.ck["bg"].Rd, 0.8 * 6 * 94.08, 1e-12)
    and pres(6 * R0.Fbb_L, 549.96, 1e-4) and R0.Fbb_L < R0.Fv_Rd < R0.Fbi_L, f"{R0.branche_g} {R0.ck['bg'].Rd}")
# RUPTURE DE BLOC d'une platine DISSYMÉTRIQUE (correction du 25/11/2026, audit) : le plan cisaillé va vers la plus
# PETITE pince — 2 rangées M20, p1 = 60, pinces 35 (haut) / 95 (bas), tp = 10, e2 = 30, S355 (355/510) :
#   Ant = 10·(30 − 11) = 190 ; Anv = 10·(35 + 60 − 1,5·22) = 620 → 2·(510·190/1,25 + 355·620/√3)/1000 = 409,19 kN
#   (avec hp − e1 : Anv = 1 220 → 655,14 kN, soit +60 %)
Rd_ = calcul_main(dict(n1_u=2, p1_u=60, e1_u=35, hp_u=190))
Rm_ = calcul_main(dict(n1_u=2, p1_u=60, e1_u=95, hp_u=190))
chk("rupture de bloc, platine dissymétrique 35 / 95 : Anv = tp·(e1,min + (n1 − 1)·p1 − (n1 − 0,5)·d0) = 620 mm², "
    "VRd,b = 409,19 kN — et le MÊME bloc pinces échangées (95 / 35)",
    Rd_.e1bot == 95 and Rd_.Anv_p == 620 and pres(Rd_.ck["pcb"].Rd, 2 * (510 * 190 / 1.25 + 355 * 620 / S3) / 1000, 1e-12)
    and pres(Rd_.ck["pcb"].Rd, 409.19, 1e-4) and Rm_.e1bot == 35 and Rm_.Anv_p == 620
    and pres(Rm_.ck["pcb"].Rd, Rd_.ck["pcb"].Rd, 1e-12), f"{Rd_.Anv_p} {Rd_.ck['pcb'].Rd} {Rm_.Anv_p}")
chk("rupture de bloc : la formule affichée nomme e1,min et l'écrit", "e1,min" in Rd_.ck["pcb"].formula
    and "e1,min = 35,0 mm" in Rd_.ck["pcb"].vals, Rd_.ck["pcb"].vals)
# le PRÉDIMENSIONNEMENT allonge la pince basse dès que hp ≥ 0,6·h commande : sa « rupture de bloc » compte le même plan
from acier.assemblages.poutre_poutre.platine_about.entrees import MODE_PREDIM as _MP  # noqa: E402
Rp_ = calcul_main(dict(profil_S="IPE 600", profil_P="HEA 800", nuance_pl="S235", V_Ed=600, d_nt=45, l_n=160, mode_calc=_MP))
_pk = Rp_.pd.pick
_blo = next(q[1] for q in _pk.prop.reqs if q[0] == "Rupture de bloc")
chk("prédimensionnement (IPE 600 sur HEA 800, platine S235, VEd = 600) : pince basse plus longue que la haute, et "
    "l'épaisseur nécessaire au bloc est celle du plan e1 + (n1 − 1)·p1",
    Rp_.e1bot > Rp_.e_1 and pres(_blo, 600e3 / (2 * (Rp_.k_bloc * Rp_.fu_L * (_pk.e2 - 0.5 * _pk.b["d0"]) / Rp_.u.gamma_M2n
                                                 + Rp_.fy_L * (_pk.e1 + (_pk.n - 1) * _pk.p1 - (_pk.n - 0.5) * _pk.b["d0"]) / S3 / Rp_.u.gamma_M0)), 1e-9),
    f"{Rp_.e_1} {Rp_.e1bot} {_blo}")
# TRONÇON EN T d'une platine à UNE rangée (correction du 25/11/2026, audit) : Σleff ne dépasse jamais hp
R1_ = calcul_main(dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=60, d_nt=0, l_n=0, d_top=60))
chk("platine à UNE rangée, hp = 100 : Σleff,2 = e1 + e1' = hp = 100 mm (139 mm avant la correction) — pour toute pince",
    pres(R1_.leff2_T, 100.0, 1e-12) and R1_.leff_T <= 100.0 + 1e-9
    and all(calcul_main(dict(n1_u=1, hp_u=h, e1_u=e, N_Ed=60, d_nt=0, l_n=0, d_top=60)).leff2_T <= h + 1e-9
            for h, e in ((80, 30), (100, 30), (120, 40), (160, 60), (190, 35))), f"{R1_.leff_T} {R1_.leff2_T}")
Rk = calcul_main(dict(p3_u=140, bp_u=200, hp_u=180, n1_u=2, p1_u=80, e1_u=50))
chk("rupture de bloc : hp = 180 < 1,36·140 → k = 0,5 (§3.10.2(3))", Rk.k_bloc == 0.5 and not Rk.hp_136)
Ant, Anv = Rk.Ant_p, Rk.Anv_p
chk("… VRd,b = 2·(0,5·fu·Ant/γM2 + fy·Anv/√3)",
    pres(Rk.ck["pcb"].Rd, 2 * (0.5 * 510 * Ant / 1.25 + 355 * Anv / S3) / 1000, 1e-12))
chk("coefficients de pleine résistance du guide : 0,46 / 0,48 / 0,55 (S235 / S275 / S355)",
    all(pres(moteur.coef_pleine_resistance(fy, fu, bw, 1.25), k, 0.01)
        for fy, fu, bw, k in ((235, 360, 0.8, 0.46), (275, 430, 0.85, 0.48), (355, 510, 0.9, 0.55))))
chk("ductilité : 0,36·d·√(fub/fy) — 10,8 mm en S355, 12,28 mm en S275 (M20 8.8)",
    pres(moteur.tp_ductile(20, 800, 355), 10.808, 1e-3) and pres(moteur.tp_ductile(20, 800, 275), 12.280, 1e-3))
chk("cisaillement brut de la platine : 2·(hp·tp/1,27)·fy/√3 (exemple : 1290 kN)",
    pres(R.ck["pcg"].Rd, 2 * 430 * 12 / 1.27 * 275 / S3 / 1000, 1e-12) and pres(R.ck["pcg"].Rd, 1290, 0.001))
chk("cisaillement net : 2·tp·(hp − n1·d0)·fu/(√3·γM2) (exemple : 1420 kN)",
    pres(R.ck["pcn"].Rd, 1420, 0.001))

# ================================================================
print("\n=== 3. Tronçon en T (traction) ===")
m = (140 - 9) / 2 - 0.8 * 5.6 * math.sqrt(2)
chk("m = (p3 − tw)/2 − 0,8·a·√2 ; n = e2 = 30 ; ew = dw/4", pres(R.m_T, m, 1e-12) and R.nT == 30
    and R.ew_T == 37 / 4)
chk("Σleff = hp = 430 sur l'exemple (rangées en groupe, bords libres)", R.leff_T == 430)
Mpl = 0.25 * 430 * 144 * 430 / 1.1
FT1 = (8 * 30 - 2 * 9.25) * Mpl / (2 * m * 30 - 9.25 * (m + 30)) / 1000
chk("mode 1 par la méthode 2, résistance des DEUX ailes (pas de ×2) = 491,86 kN",
    pres(R.FT1, FT1, 1e-12) and R.FT_Rd == min(R.FT1, R.FT2, R.FT3) and pres(R.FT_Rd, FT1, 1e-12))
chk("mode 3 = ΣFt,Rd des 12 boulons avec γMu", pres(R.FT3, 12 * 0.9 * 800 * 245 / 1.1 / 1000, 1e-12))
Re = calcul_main(dict(WE, nat_N="ELU fondamental"))
chk("ELU : fy/γM0 et γM2 (FT,1 = 491,86 × 275/430 × 1,1 ; FT,3 avec γM2)",
    pres(Re.FT1, FT1 * 275 / 430 * 1.1, 1e-9) and pres(Re.FT3, 12 * 0.9 * 800 * 245 / 1.25 / 1000, 1e-12))
chk("ELU : interaction cisaillement + traction active, tying inactif",
    Re.ck["bvt"].active and not Re.ck["wT"].active
    and pres(Re.ck["bvt"].Ed, (550 / 12) / Re.Fv_Rd + (275 / 12) / (1.4 * Re.Ft_Rd), 1e-12))
# LE HARNAIS SUIT (27/11/2026) : il figeait la longueur 2·hp = 860 mm ; la longueur EFFICACE est 2·(hp − 2a) =
# 2 × (430 − 11,2) = 837,6 mm (EN 1993-1-8 §4.5.1(1)) — +2,7 % sur l'effort par unité de longueur
_LW = 2 * (430 - 2 * 5.6)
chk("ELU : âme portée tw·hp·fy/γM0 (aire TENDUE, sans 0,9) ; cordons sous la résultante √(qz² + qx²) sur "
    "ℓw = 2·(hp − 2a) = 837,6 mm",
    pres(Re.ck["tnS"].Rd, 9 * 430 * 275 / 1000, 1e-12) and pres(Re.Lw, 837.6, 1e-12)
    and pres(Re.ck["w"].Ed, math.hypot(550000 / _LW, 275000 / _LW), 1e-12))
chk("tying : cordon sous NEd seul avec γMu, sur la même longueur efficace", R.ck["wT"].active
    and pres(R.ck["wT"].Ed, 275000 / _LW, 1e-12) and pres(R.ck["w"].Ed, 550000 / _LW, 1e-12))
chk("NEd en compression : sans effet (transmis par contact)",
    not any(calcul_main(dict(N_Ed=-80)).ck[k].active for k in ("bvt", "ptT", "pp", "tnS")))

# ================================================================
print("\n=== 4. Cas par défaut : ancres partagées ===")
chk("défaut VÉRIFIÉ ; la gorge minimale (60 %) n'est PAS dimensionnante", R0.verified and R0.gov.key != "wa"
    and R0.ck["wa"].eta == 0.6, R0.gov.key)
chk("grugeage : MEd = VEd·(tp + c) = 125 × 0,160 = 20 kNm ; Mv,N,Rd = 49,479 (ancre des deux autres modules)",
    pres(R0.ck["mN"].Ed, 20.0, 1e-12) and pres(R0.ck["mN"].Rd, 49.4789861999044, 1e-9))
chk("âme portée : 0,9 × 8,5 × 190 × 355/√3 = 297,9 kN (331,0 avant le 0,9 du SCI)",
    pres(R0.ck["vwS"].Rd, 0.9 * 8.5 * 190 * 355 / S3 / 1000, 1e-12))
# LE HARNAIS SUIT (27/11/2026) : il figeait Av = tw·hp = 2090 mm² (les pinces de la platine) ; le SCI (Check 10)
# mesure la section sur l'élément PORTEUR : et = min(e1,t = 85 ; 5d = 100), eb = min(e1,b = 185 ; p3/2 = 45 ; 100)
chk("âme porteuse : cisaillement local Av = tw·(et + 2·p1 + eb) = 11 × (85 + 120 + 45) = 2750 mm², Ed = VEd/2",
    R0.et_P == 85 and R0.eb_P == 45 and R0.Av_P == 2750 and R0.ck["vlP"].Ed == 62.5
    and pres(R0.ck["vnP"].Rd, (2750 - 3 * 22 * 11) * 510 / S3 / 1.25 / 1000, 1e-12), f"{R0.et_P} {R0.eb_P} {R0.Av_P}")
chk("pression diamétrale de l'âme porteuse : αb = p1/3d0 − 1/4, k1 = 2,5 (pas de bord libre)",
    pres(R0.abi_P, 60 / 66 - 0.25, 1e-12) and R0.k1_P == 2.5)
chk("pleine résistance S355 (platine) / S355 (âme) : 0,554·8,5 = 4,71 mm ≤ a = 5", pres(R0.a_plein, 4.7067, 1e-3)
    and not R0.alerts)

# ================================================================
print("\n=== 5. Alertes et domaine ===")


def ids(u):
    return {a.id for a in moteur.compute(u).alerts}


chk("hp = 140 : pince basse < 1,2·d0 → bloquant", "e1bot" in ids(dict(hp_u=140)))
chk("bp = 140 : e2 = 25 < 26,4 → bloquant (Tableau 3.3)", "e2p" in ids(dict(bp_u=140)))
chk("p3 = 55 : la rondelle chevauche le cordon → bloquant", "p3_cordon" in ids(dict(p3_u=55, bp_u=120)))
chk("platine hors de l'âme droite de la porteuse → bloquant", "pl_web" in ids(dict(z_C=50, hp_u=320, d_nb=0))
    or "h_dispo" in ids(dict(z_C=50, hp_u=320)))
chk("c < (b − tw)/2 − tp : grugeage trop court → bloquant", "ln_min" in ids(dict(l_n=120)))
chk("tp = 12 en S355 (> 10,8 mm) : ductilité (recommandation, non bloquante)",
    "tp_duct" in ids(dict(tp_u=12)) and moteur.compute(dict(tp_u=12)).geo_ok)
chk("tp = 6 : platine < 8 mm déconseillée", "tp_min" in ids(dict(tp_u=6)))
chk("hp < 0,6·h : maintien en torsion", "hp_rec" in ids(dict(hp_u=170)))
chk("a = 4 < 0,8 × 5,11 = 4,09 mm : gorge sous le DÉTAIL ÉPROUVÉ (0,8 × la pleine résistance, SCI Check 2) ; "
    "a = 4,1 : plus d'avis", "a_rec" in ids(dict(a_w=4)) and "a_rec" not in ids(dict(a_w=4.1)))
chk("NEd > 0 : flexion transversale de l'âme porteuse signalée (non vérifiée)", "NEd" in ids(dict(N_Ed=40)))
chk("Tableau 3.3 : e1, e2, p1 et p3 (= p2) contrôlés", [x.id for x in R0.dist] == ["e1p", "e2p", "p1", "p3"]
    and all(x.ok for x in R0.dist))

# ================================================================
print("\n=== 6. Prédimensionnement ===")
# LE HARNAIS SUIT (27/11/2026) : à 250 kN l'âme portée (0,9·hp·tw du SCI) passe à 91 % sur hp = 175 — au-dessus du
# taux cible de 90 % : plus de proposition sous la cible ; 240 kN (87,5 %) la garde
Rp = moteur.compute(dict(mode_calc="PRÉDIMENSIONNEMENT", V_Ed=240))
chk("proposition complète (V = 240 kN ; à 250 kN l'âme portée dépasse le taux cible avec le 0,9 du SCI)",
    Rp.pd.found and Rp.pd.msg == "Proposition complète"
    and not moteur.compute(dict(mode_calc="PRÉDIMENSIONNEMENT", V_Ed=250)).pd.found, Rp.pd.msg)
chk("au moins deux rangées, hp ≥ 0,6·h, p3 ≥ 90, 8 mm ≤ tp ≤ limite de ductilité",
    Rp.pd.n >= 2 and Rp.pd.hp >= 0.6 * Rp.h_S and Rp.pd.p3 >= 90
    and 8 <= Rp.pd.tp <= moteur.tp_ductile(Rp.d_b, Rp.f_ub, Rp.fy_L) + 1e-9)
u2 = moteur.apply_solution(dict(V_Ed=240), Rp.pd.pick)
chk("apply_solution : mode VÉRIFICATION, boulon, rangées, p3, hp, tp, bp, a recopiés",
    u2["mode_calc"] == "VÉRIFICATION" and u2["boulon_u"] == Rp.pd.boulon and u2["n1_u"] == Rp.pd.n
    and u2["p3_u"] == Rp.pd.p3 and u2["hp_u"] == Rp.pd.hp and u2["tp_u"] == Rp.pd.tp and u2["a_w"] == Rp.pd.a)
Rv = moteur.compute(u2)
chk("la solution recopiée est vérifiée en détail, sans alerte", Rv.verified and not Rv.alerts,
    (Rv.gov.key if Rv.gov else "") + str([a.id for a in Rv.alerts]))

# ================================================================
print("\n=== 7. Robustesse (300 tirages aléatoires) ===")
rng = random.Random(11)
nerr = 0
for i in range(300):
    try:
        moteur.compute(dict(
            hp_u=rng.choice([0, 60, 140, 190, 260, 400]), tp_u=rng.choice([0, 6, 8, 10, 15, 20]),
            bp_u=rng.choice([0, 60, 100, 150, 220]), z_C=rng.choice([0, 20, 50, 90]),
            n1_u=rng.randint(0, 8), p1_u=rng.choice([0, 40, 60, 90]), p3_u=rng.choice([0, 50, 90, 140]),
            e1_u=rng.choice([0, 25, 35, 60]), a_w=rng.choice([0, 3, 5, 8]),
            d_nt=rng.choice([0, 30, 50]), d_nb=rng.choice([0, 40]), l_n=rng.choice([0, 100, 150]),
            V_Ed=rng.choice([0, 50, 125, 400, 900]), N_Ed=rng.choice([-60, 0, 80]),
            nat_N=rng.choice(["ELU fondamental", "Tying (accidentel)"]),
            boulon_u=rng.choice(["M12", "M16", "M20", "M24", "M30"]), classe_boulon=rng.choice(["4.6", "8.8", "10.9"]),
            cat=rng.choice(["A", "B", "C"]), trou=rng.choice(["Normal", "Surdimensionné"]),
            profil_S=rng.choice(["IPE 200", "HEA 300", "HEB 500", "IPE 600"]),
            profil_P=rng.choice(["HEA 400", "HEB 600", "IPE 300"]),
            mode_calc=rng.choice(["VÉRIFICATION", "PRÉDIMENSIONNEMENT"])))
    except Exception as e:  # noqa: BLE001
        nerr += 1
        if nerr == 1:
            print("      première exception :", type(e).__name__, e, "au tirage", i)
chk("aucune exception sur 300 tirages", nerr == 0, str(nerr))

# ================================================================
print("\n=== 8. Régression figée (tests/ref_platine_about.json) ===")
# (24/12/2026, le harnais SUIT : « surdim_d0 » porte l'avis du §3.6.1(4) — trou surdimensionné en catégorie A — et
#  devient « à vérifier » ; ses vérifications et ses taux ne changent pas)
with open("tests/ref_platine_about.json", encoding="utf-8") as fh:
    REF = json.load(fh)
ndiff = 0
nverif = 0
for nom, cas in REF.items():
    Rr = moteur.compute(cas["inp"])
    actives = {c.key for c in Rr.checks if c.active}
    if actives != set(cas["checks"]):
        ndiff += 1
        print("   ", nom, "vérifications actives divergentes", sorted(actives ^ set(cas["checks"])))
    for k, (ed, rd, eta) in cas["checks"].items():
        nverif += 1
        c = Rr.ck.get(k)
        if c is None or not c.active or abs(c.Ed - ed) > 1e-9 * max(1, abs(ed)) \
           or abs(c.Rd - rd) > 1e-9 * max(1, abs(rd)) or abs(c.eta - eta) > 1e-12 * max(1, abs(eta)):
            ndiff += 1
            print("   ", nom, k, "attendu", (ed, rd, eta), "obtenu",
                  (c.Ed, c.Rd, c.eta) if c and c.active else "inactif")
    for k, v in cas["scal"].items():
        if abs(Rr[k] - v) > 1e-9 * max(1, abs(v)):
            ndiff += 1
            print("   ", nom, "scalaire", k, "attendu", v, "obtenu", Rr[k])
    if (Rr.gov.key if Rr.gov else None) != cas["gov"] or Rr.verified != cas["verified"] \
       or sorted(a.id for a in Rr.alerts) != cas["alerts"] or Rr.a_verifier != cas["a_verifier"]:
        ndiff += 1
        print("   ", nom, "synthèse divergente")
chk(f"RÉGRESSION CALCUL : 0 différence sur les {len(REF)} cas figés ({nverif} vérifications)", ndiff == 0,
    str(ndiff))

# ================================================================
print("\n=== 9. Lot A : f_y et f_u de chaque pièce selon SON épaisseur (tableau 3.3 ANB) ===")
# NBN EN 1993-1-1 ANB:2018 3.2.1(1) (option a) ; profilé : max(tf, tw) ; platine : son épaisseur. La note neuve :
# poutre principale HEA 400 (tf = 19 mm) → f_y = 345 ; f_u = 470 partout (3 à 100 mm).
LA.jouer(chk, moteur.compute, attendus=[
    ("note neuve", {}, {"P": (19, LA.FY_S355_40, LA.FU_S355), "L": (10, LA.FY_S355, LA.FU_S355)}),
    ("IPE 600 portée par un HEB 600 (tf = 19 et 30 mm)", dict(profil_S="IPE 600", profil_P="HEB 600", V_Ed=250),
     {"S": (19, LA.FY_S355_40, LA.FU_S355), "P": (30, LA.FY_S355_40, LA.FU_S355)}),
    ("platine de 20 mm", dict(tp_u=20), {"L": (20, LA.FY_S355_40, LA.FU_S355)}),
    ("platine de 70 mm S355", dict(tp_u=70), {"L": (70, LA.FY_S355_80, LA.FU_S355)}),
    ("S460 N/NL (tableau 3.4 ANB)", dict(nuance_S="S460 N/NL", profil_S="IPE 600"), {"S": (19, LA.FY_S460_40, LA.FU_S460)}),
], ligne_fu=("note neuve", {}, "pcn"),
   grugeage=(dict(profil_S="IPE 600", profil_P="HEB 600", nuance_S="S275", d_nt=40, l_n=120, V_Ed=250), "S"),
   perso=(dict(nuance_pl=PERSO, fy_u=300, fu_u=420, bw_u=0.85, tp_u=20), "L", 300, 420, "platine de 20 mm, f_y et f_u saisis tels quels"),
   hors_table=(dict(tp_u=300), "platine"))

# reprise A2 (NON CONSERVATIF au commit de base) : la gorge de PLEINE RÉSISTANCE prend la f_y de l'ÂME à t = t_w,
# pas la plus petite f_y du profilé — une f_y plus basse rendrait cette exigence de sur-résistance moins sévère
from acier.assemblages.poutre_poutre.platine_about.entrees import MODE_PREDIM  # noqa: E402
LA.jouer_gorge(chk, moteur.compute, {"mode_calc": MODE_PREDIM})

# 3e passe (D1) : l'AIDE du champ « Gorge a » imprime les coefficients que l'avis a_rec calcule — elle disait
# 0,46 / 0,48 / 0,55·tw (f_u de l'EN), plus faible que la règle du site en S275 et S355 (côté non sûr).
# (27/12/2026, étape 3 de la migration : le « ? » de la carte et la rubrique Méthode sont partis avec Streamlit)
from acier.assemblages.poutre_poutre.platine_about import entrees as E_  # noqa: E402
LA.jouer_aide_gorge(chk, moteur.compute, (E_,), lambda: {"écran du site (aide du champ)": E_.CHAMPS["a_w"]["h"]})

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
