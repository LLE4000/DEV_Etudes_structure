# -*- coding: utf-8 -*-
"""Le TROU des boulons des six attaches articulées (``acier/assemblages/trous.py`` ; 24/12/2026,
docs/assemblages/ECARTS_ET_CORRECTIONS.md §10) : le JEU d0 − d décide des résistances, jamais le mot choisi ; un trou
où le boulon n'entre pas est refusé ; le trou IMPOSÉ suit le boulon partout où l'écran le change.

RECALCUL DE RÉFÉRENCE (à la main). Platine d'about sur l'aile d'un HEB 300 S355, IPE 400 S355, p3 = 110, a = 5,
zp = 60, filetage dans le plan de cisaillement, γM2 = 1,25 ; fu de la platine : 470 N/mm² (S355), 360 (S235).

  a) M12 8.8 dans un trou de 14 mm (2 mm de jeu : EN 1993-1-8 §3.6.1(5)) ; 5 rangées, p1 = 45, e1 = 25 ; platine
     240 × 160 × 8 S355 ; VEd = 245 kN.
       Fv,Rd du Tableau 3.4 = 0,6 × 800 × 84,3/1,25 = 32,371 kN ; × 0,85 = 27,515 kN
       condition du §3.6.1(5) : αb = min(25/(3 × 14) ; 45/(3 × 14) − 0,25) = 0,5952 ; k1 = min(2,8 × 25/14 − 1,7 ;
       1,4 × 110/14 − 1,7 ; 2,5) = 2,5 ; Fb,Rd = 2,5 × 0,5952 × 470 × 12 × 8/1,25 = 53,71 kN ≥ 27,515 : tenue
       FRd = 0,8 × 10 × 27,515 = 220,12 kN ; η = 245/220,12 = 111,3 %           (avant : 245/258,97 = 94,6 %)
  b) M20 8.8 dans un trou de 26 mm (normal : 22), dit « Normal » ; 3 rangées, p1 = 80, e1 = 40 ; platine
     240 × 190 × 8 S235 ; VEd = 335 kN.
       αb = 40/(3 × 26) = 0,5128 ; k1 = min(2,8 × 40/26 − 1,7 ; 1,4 × 110/26 − 1,7 ; 2,5) = 2,5
       Fb,Rd = 0,8 × 2,5 × 0,5128 × 360 × 20 × 8/1,25 = 47,26 kN (Tableau 3.4, note 1)
       FRd = 6 × 47,26 = 283,57 kN ; η = 335/283,57 = 118,1 %                   (avant : 335/354,46 = 94,5 %)
  c) M20 8.8 dans un trou de 24 mm, catégorie A : Fv,Rd du Tableau 3.4 ne vaut que pour un trou normal
     (§3.6.1(4)) — l'attache reste « À VÉRIFIER ».
  d) IPE 400 S355 sur HEB 300 S355, platine 290 × 170 × 12 S355, p3 = 120, a = 5, zp = 50, 5 rangées M16 10.9,
     p1 = 60, e1 = 25, VEd = 390 kN, trou imposé (18 mm). Le M27 demande un trou de 30 :
       αb = min(25/90 ; 60/90 − 0,25) = 0,2778 ; k1 = 2,8 × 25/30 − 1,7 = 0,6333
       Fb,Rd = 0,6333 × 0,2778 × 470 × 27 × 12/1,25 = 21,43 kN ; FRd = 10 × 21,43 = 214,3 kN ; η = 182,0 %, et trois
       distances sous le Tableau 3.3 (25 < 36 deux fois, 60 < 66)     (avant, avec le trou du M16 : « vérifié », 84,8 %)
  e) Chaînage (γMu = 1,10), M12 8.8 dans 14 mm : Fv,Rd,u = 0,85 × 0,6 × 800 × 84,3/1,10 = 31,268 kN par plan.
     Plat d'âme sur HEB 300, 4 boulons à un plan, NEd = 100 kN : 25/31,268 = 80,0 % ; doubles cornières, 4 boulons à deux
     plans, NEd = 150 kN : 37,5/62,535 = 60,0 %                            (sans les 0,85 : 68,0 et 51,0 %)
  f) Plat d'âme, IPE 200 S235 (tw = 5,6) grugée de 40 sur IPE 400 ; plat 114 × 100 × 10, 3 rangées M12 8.8 dans 14 mm,
     p1 = 32, e1 = 25, e2,b = 35, VEd = 20 kN. L'âme portée porte 24,3 kN par boulon sous 27,515 (le plat : 65,5) : la
     condition du §3.6.1(5) manque, l'attache reste « À VÉRIFIER ».
  g) M20 dans 30 mm, catégorie C (ks = 0,85) : 10 mm de jeu, quand le trou surdimensionné de l'EN 1090-2 en a 4 (3 pour le
     M12, 6 pour le M24, 8 au-delà) : ni les 0,8 ni ks = 0,85 ne le couvrent, l'attache reste « À VÉRIFIER ».

Mutations (20, jouées dans une copie détachée le 24/12/2026, chacune rougit ici) : le cas du trou rendu sur le mot ; 0,85
retiré ; 0,8 retiré ; un M12 au-delà de 2 mm qui reprend Fv,Rd entier ; le refus de d0 ≤ d retiré ; ``trous.diametre`` qui
rend le d0 saisi pour tout boulon ; le menu, puis la liste, qui gardent l'ancien trou ; ``trous.reporter`` retiré de chacun
des six moteurs ; ``condition_m12`` muette ; la raison sur Fv,Rd, puis celle sur ks, retirées ; un point dit deux fois ; la
limite « par plan » écrite deux fois ; la réduction de Fb,Rd oubliée par la fenêtre de calcul.

Lancement : /usr/bin/python3.12 tests/test_assemblages_trous.py (depuis la racine).
"""
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from acier.assemblages import trous as TR  # noqa: E402
from parite_double_corniere import materiau_du_corrige  # noqa: E402
from acier.bibliotheques import DB, PERSO, find  # noqa: E402
from api_web import assemblages as A  # noqa: E402
from api_web import commun as C  # noqa: E402
import note_a3_evaluateur as EV  # noqa: E402
from acier.note_a3 import composer as C3  # noqa: E402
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
BOULONS = DB["boulons"]
M = {b["n"]: b for b in BOULONS}
SANS_FORMULE = {"wa", "waS", "waP"}          # la gorge minimale (3 mm) : un critère, sans formule (test_note_a3_substitutions)


def etat(cle, **v):
    """Une note du site : l'assemblage ``cle`` ouvert, ses saisies par défaut et ``v``."""
    e = {"version": 1, "assemblages": [A.nouvel_assemblage(cle)], "actif": 0, "note_taux": True}
    e["assemblages"][0]["values"].update(v)
    return e


def saisies(e):
    return e["assemblages"][0]["values"]


def calcul(cle, u):
    return A.moteur(A.CONFIGS[cle], u)


def fv_rd(R):
    return R.Fv_Rd


def dit(R, avis, raison):
    """Combien de fois l'attache dit le point : la raison dans son statut (« à vérifier »), l'avis dans sa liste."""
    return (raison in R.statut) + sum(a.id == avis for a in R.alerts)


def fb_rd(cle, R):
    """Les pressions diamétrales d'un boulon que l'attache nomme."""
    if cle == "platine_about":
        return [R.Fbb_L, R.Fbi_L, R.Fbi_P]
    if cle == "platine_about_poteau":
        return [R.Fbb_L, R.Fbi_L, R.Fb_P]
    K = ("L", "S") if cle.startswith("plat_") else ("B", "A", "S", "P")
    return [R[d + "_" + k] for d in ("Fbv", "Fbh") for k in K]


IPE = dict(profil_P="HEB 300", nuance_P="S355", profil_S="IPE 400", nuance_S="S355")
CAS_A = dict(IPE, z_C=60.0, a_w=5.0, p3_u=110.0, classe_boulon="8.8", boulon_u="M12", d0_u=14.0, n1_u=5.0, p1_u=45.0, e1_u=25.0,
             hp_u=240.0, bp_u=160.0, tp_u=8.0, nuance_pl="S355", V_Ed=245.0)
CAS_B = dict(IPE, z_C=60.0, a_w=5.0, p3_u=110.0, classe_boulon="8.8", boulon_u="M20", d0_u=26.0, n1_u=3.0, p1_u=80.0, e1_u=40.0,
             hp_u=240.0, bp_u=190.0, tp_u=8.0, nuance_pl="S235", V_Ed=335.0)
CAS_D = dict(IPE, z_C=50.0, a_w=5.0, p3_u=120.0, classe_boulon="10.9", boulon_u="M16", n1_u=5.0, p1_u=60.0, e1_u=25.0,
             hp_u=290.0, bp_u=170.0, tp_u=12.0, nuance_pl="S355", V_Ed=390.0)

print("=== 1. Les états du constat, recalculés à la main (docstring) ===")
Ra = calcul("platine_about_poteau", saisies(etat("platine_about_poteau", **CAS_A)))
fv_a = 0.6 * 800 * 84.3 / 1.25 / 1000
chk("a) M12 dans 14 mm : Fv,Rd = 0,85 × 32,371 = 27,515 kN, groupe 0,8 × 10 × Fv,Rd = 220,12 kN, 111,3 %",
    pres(Ra.Fv_Rd, 0.85 * fv_a) and pres(Ra.FRd_g, 8 * 0.85 * fv_a) and round(100 * Ra.ck["bg"].eta, 1) == 111.3
    and Ra.cas_trou == TR.M12, (Ra.Fv_Rd, Ra.FRd_g, Ra.ck["bg"].eta))
fb_a = 2.5 * (25 / 42) * 470 * 12 * 8 / 1.25 / 1000
chk("a) … la condition du §3.6.1(5) est tenue (53,71 kN de portance par boulon ≥ 27,515) : aucun avis sur le trou",
    pres(Ra.Fb_min, fb_a) and not Ra.m12_ko and not [a for a in Ra.alerts if a.id.startswith(("trou", "d0"))], Ra.Fb_min)
Rb = calcul("platine_about_poteau", saisies(etat("platine_about_poteau", **CAS_B)))
fb_b = 0.8 * 2.5 * (40 / 78) * 360 * 20 * 8 / 1.25 / 1000
chk("b) M20 dans 26 mm, dit « Normal » : Fb,Rd × 0,8 = 47,26 kN, groupe 6 × Fb,Rd = 283,57 kN, 118,1 %",
    pres(Rb.Fbb_L, fb_b) and pres(Rb.FRd_g, 6 * fb_b) and round(100 * Rb.ck["bg"].eta, 1) == 118.1, (Rb.Fbb_L, Rb.FRd_g))
Rc = calcul("platine_about", saisies(etat("platine_about", trou="Surdimensionné", d0_u=24.0)))
chk("c) M20 dans 24 mm en catégorie A : « À VÉRIFIER », la raison nomme Fv,Rd et sa clause ; l'avis ne la redit pas",
    Rc.verified and Rc.statut == "ASSEMBLAGE À VÉRIFIER (" + TR.RAISON_CIS + ")" and dit(Rc, "trou_cis", TR.RAISON_CIS) == 1
    and "§3.6.1(4)" in TR.RAISON_CIS, (Rc.statut, [a.id for a in Rc.alerts]))
Rn = calcul("platine_about", saisies(etat("platine_about", d0_u=24.0, V_Ed=2000.0)))
chk("… le même trou, attache NON VÉRIFIÉE (2 000 kN) : le statut ne porte pas de raison, l'avis donne d0 et le trou normal",
    not Rn.verified and [a.why for a in Rn.alerts if a.id == "trou_cis"] == ["d0 = 24 mm (trou normal du M20 : 22 mm)."]
    and dit(Rn, "trou_cis", TR.RAISON_CIS) == 1, (Rn.statut, [a.id for a in Rn.alerts]))
M12_14 = dict(boulon_u="M12", classe_boulon="8.8", d0_u=14.0)
fvu = 0.85 * 0.6 * 800 * 84.3 / 1.10 / 1000
Re = calcul("plat_ame_poteau", saisies(etat("plat_ame_poteau", **M12_14, profil_S="IPE 400", n1_u=4.0, p1_u=60.0, e1_u=40.0, hp_u=260.0,
                                             e2b_u=45.0, tp_u=10.0, V_Ed=60.0, N_Ed=100.0, nat_N=A.CONFIGS["plat_ame_poteau"].E.NAT_TYING)))
Re2 = calcul("doubles_cornieres_poteau", saisies(etat(
    "doubles_cornieres_poteau", **M12_14, corn_u="L150x150x12", LC_u=260.0, n1S_u=4.0, n1P_u=4.0, p1S_u=60.0, p1P_u=60.0, e1S_u=40.0,
    e1P_u=40.0, V_Ed=60.0, N_Ed=150.0, nat_N=A.CONFIGS["doubles_cornieres_poteau"].E.NAT_TYING)))
chk("e) chaînage, M12 dans 14 mm : Fv,Rd,u porte ses 0,85 — 25/31,268 = 80,0 % (plat), 37,5/62,535 = 60,0 % (cornières)",
    pres(Re.ck["bvT"].Rd, fvu) and round(100 * Re.ck["bvT"].eta, 1) == 80.0 and pres(Re2.ck["bvT_S"].Rd, 2 * fvu)
    and round(100 * Re2.ck["bvT_S"].eta, 1) == 60.0, (Re.ck["bvT"].Rd, Re2.ck["bvT_S"].Rd))
Rf = calcul("plat_ame", saisies(etat("plat_ame", **M12_14, profil_S="IPE 200", nuance_S="S235", profil_P="IPE 400", d_nt=40.0, z_C=45.0, n1_u=3.0,
                                      p1_u=32.0, e1_u=25.0, e2b_u=35.0, hp_u=114.0, bp_u=100.0, tp_u=10.0, V_Ed=20.0)))
chk("f) M12 dans 14 mm, l'âme portée seule sous le cisaillement (24,3 kN pour 27,5 ; le plat : 65,5) : « À VÉRIFIER »",
    Rf.statut == "ASSEMBLAGE À VÉRIFIER (" + TR.RAISON_M12 + ")" and [round(Rf.F_b / Rf["ipd_" + K], 1) for K in "SL"] == [24.3, 65.5], Rf.statut)
for cat, attendu in (("A", True), ("B", True), ("C", False)):
    R = calcul("platine_about", saisies(etat("platine_about", d0_u=24.0, cat=cat, k_s=0.85)))
    Rk = calcul("platine_about", saisies(etat("platine_about", d0_u=24.0, cat=cat, k_s=0.85, V_Ed=2000.0)))
    chk(f"… catégorie {cat} : le point sur Fv,Rd est dit, une fois, quand la catégorie la vérifie (A et B, Tableau 3.2)",
        [dit(x, "trou_cis", TR.RAISON_CIS) for x in (R, Rk)] == [int(attendu)] * 2, [(x.statut, [a.id for a in x.alerts]) for x in (R, Rk)])

Rg = calcul("doubles_cornieres_poteau", saisies(etat("doubles_cornieres_poteau", boulon_u="M20", d0_u=30.0, cat="C", k_s=0.85, mu_s=0.5, V_Ed=40.0)))
chk("g) M20 dans 30 mm, catégorie C : 29,8 %, « À VÉRIFIER » avec la même raison — l'EN 1090-2 arrête le trou surdimensionné du M20 à 24 mm",
    Rg.statut == "ASSEMBLAGE À VÉRIFIER (" + TR.RAISON_CIS + ")" and round(100 * Rg.eta_max, 1) == 29.8 and dit(Rg, "trou_cis", TR.RAISON_CIS) == 1,
    (Rg.statut, Rg.eta_max))
# relation générale : la raison sur Fv,Rd selon le JEU et la catégorie (EN 1090-2 Tableau 11 : jeu normal, jeu surdimensionné, en mm)
EN_1090 = {"M12": (1, 3), "M16": (2, 4), "M20": (2, 4), "M22": (2, 4), "M24": (2, 6), "M27": (3, 8), "M30": (3, 8), "M36": (3, 8)}
fautes, vus = [], [0, 0]
for cle in SIX:
    for b in BOULONS:
        normal, surdim = EN_1090[b["n"]]
        normal = 2 if b["n"] == "M12" else normal                          # (M12 à 2 mm : le cas du §3.6.1(5), qui a sa raison)
        for jeu in (normal, normal + 0.5, surdim, surdim + 0.5, surdim + 4):
            for cat in "ABC":
                R = calcul(cle, saisies(etat(cle, boulon_u=b["n"], d0_u=float(b["d"] + jeu), cat=cat, k_s=0.85, V_Ed=20.0)))
                attendu = jeu > (surdim if cat == "C" else normal)
                vus[attendu] += 1
                if dit(R, "trou_cis", TR.RAISON_CIS) != int(attendu) or (attendu and TR.RAISON_CIS not in R.justifier):
                    fautes.append((cle, b["n"], jeu, cat, R.statut, [a.id for a in R.alerts]))
chk(f"Fv,Rd hors du Tableau 3.4 : dit une fois au-delà du trou normal en catégories A et B, au-delà du trou surdimensionné en C, et "
    f"seulement là ({sum(vus)} états, {vus[1]} dits)", not fautes and min(vus) >= 200, (vus, fautes[:3]))

print("=== 2. Le jeu décide, jamais le mot — les six attaches, tous les boulons ===")
ecarts, facteurs, refus, monotone, nb = [], [], [], [], 0
for cle in SIX:
    for b in BOULONS:
        avant = None
        for d0 in (b["d"] - 1.0, float(b["d"]), b["d"] + 0.5, b["d"] + 1.0, b["d"] + 2.0, b["d"] + 3.0, b["d"] + 4.0, b["d"] + 8.0):
            RR = [calcul(cle, saisies(etat(cle, boulon_u=b["n"], d0_u=d0, trou=mot))) for mot in ("Normal", "Surdimensionné")]
            nb += 1
            a, z = RR
            if [(c.key, c.Ed, c.Rd) for c in a.checks] != [(c.key, c.Ed, c.Rd) for c in z.checks] or a.statut != z.statut \
                    or [x.id for x in a.alerts] != [x.id for x in z.alerts]:
                ecarts.append((cle, b["n"], d0))
            petit = any(x.id == "d0_petit" and x.block for x in a.alerts)
            if petit != (d0 <= b["d"]) or (petit and a.verified):
                refus.append((cle, b["n"], d0))
            # les facteurs, contre le même trou calculé sans eux (Tableau 3.4)
            k_v = 0.85 if (b["n"] == "M12" and d0 > 13) else 1
            fv = (a.a_v * a.f_ub * a.A_cis / a.u.gamma_M2 / 1000) * k_v
            grand = d0 > b["d0"] and not (b["n"] == "M12" and d0 <= 14)
            if not pres(fv_rd(a), fv) or a.k_trou != (0.8 if grand else 1):
                facteurs.append((cle, b["n"], d0, a.Fv_Rd, fv, a.k_trou))
            # un trou plus grand n'augmente JAMAIS une résistance de boulon ni de portance
            if d0 > b["d"]:
                r = [fv_rd(a)] + fb_rd(cle, a)
                if avant and any(x > y * (1 + 1e-12) for x, y in zip(r, avant) if y > 0):
                    monotone.append((cle, b["n"], d0, r, avant))
                avant = r
chk(f"le même trou donne les mêmes vérifications, le même statut et les mêmes alertes quel que soit le mot ({nb} états)",
    not ecarts and nb == 6 * 8 * 8, ecarts[:4])
chk("d0 ≤ d : refusé par les six moteurs (alerte bloquante, jamais vérifié) ; d0 > d : jamais refusé pour cela", not refus, refus[:4])
chk("Fv,Rd × 0,85 pour le M12 au-delà de 13 mm, × 1 ailleurs ; Fb,Rd × 0,8 au-delà du trou normal (M12 : au-delà de 14)",
    not facteurs, facteurs[:3])
chk("un trou plus grand n'augmente jamais Fv,Rd ni une pression diamétrale", not monotone, monotone[:2])
fautes, vus = [], 0                              # le chaînage prend les mêmes résistances, à γMu
for cle, k, plans, pieces in (("plat_ame_poteau", "bvT", 1, dict(L=1, S=1)), ("doubles_cornieres_poteau", "bvT_S", 2, dict(B=2, S=1))):
    for b in BOULONS:
        for d0 in (b["d"] + 1.0, b["d"] + 2.0, b["d"] + 4.0):
            R = calcul(cle, saisies(etat(cle, boulon_u=b["n"], d0_u=d0, N_Ed=100.0, nat_N=A.CONFIGS[cle].E.NAT_TYING)))
            vus += 1
            attendu = min([plans * R.Fv_Rd] + [m * R["Fbh_" + K] for K, m in pieces.items()]) * R.u.gamma_M2 / R.u.gamma_Mu
            if not R.ck[k].active or not pres(R.ck[k].Rd, attendu):
                fautes.append((cle, b["n"], d0, R.ck[k].Rd, attendu))
chk(f"chaînage : par boulon, la plus petite de Fv,Rd et des Fb,hor,Rd de l'ELU, au même trou, × γM2/γMu ({vus} états)", not fautes, fautes[:3])
cls = {c: calcul("plat_ame", saisies(etat("plat_ame", boulon_u="M12", d0_u=14.0, classe_boulon=c))).k_jeu for c in ("4.6", "5.6", "8.8", "10.9")}
chk("les 0,85 du §3.6.1(5) : classes 8.8 et 10.9 ; ni 4.6 ni 5.6", cls == {"4.6": 1, "5.6": 1, "8.8": 0.85, "10.9": 0.85}, cls)

print("=== 3. M12 à 2 mm de jeu : la portance du groupe doit atteindre son cisaillement ===")
# (une pince courte sur une pièce mince : e1 = 17 mm ≥ 1,2·d0, αb = 17/42 — la pression diamétrale passe sous Fv,Rd)
manques, tenues, faux = 0, 0, []
for cle in SIX:
    for t in (4.0, 6.0, 8.0, 12.0):
        for c, e1_ in (("8.8", 17.0), ("8.8", 40.0), ("10.9", 25.0)):
            v = dict(boulon_u="M12", d0_u=14.0, classe_boulon=c)
            v.update({"corn_u": PERSO, "k1_u": 100.0, "k2_u": 100.0, "kt_u": t, "kr_u": 12.0, "e1S_u": e1_, "e1P_u": e1_}
                     if "cornieres" in cle else {"tp_u": t, "e1_u": e1_})
            R = calcul(cle, saisies(etat(cle, **v)))
            if "platine" in cle:
                paires = [(R.Fb_min, R.Fv_Rd * R.bLf)]
            elif "plat_" in cle:
                paires = [(min(R.F_b / R.ipd_L, R.F_b / R.ipd_S), R.Fv_Rd * R.bLf)]
            else:
                paires = [(min(R.F_S / R.ipd_B, R.F_S / R.ipd_S), 2 * R.Fv_Rd * R.bLf_S),
                          (min(R.F_P / R.ipd_A, R.F_P / R.ipd_P), R.Fv_Rd * R.bLf_P)]
            manque = any(p < v_ * (1 - 1e-9) for p, v_ in paires)
            avis = dit(R, "trou_m12", TR.RAISON_M12)
            manques, tenues = manques + manque, tenues + (not manque)
            if avis != int(manque) or (manque and R.verified and TR.RAISON_M12 not in R.statut) or (manque and TR.RAISON_M12 not in R.justifier):
                faux.append((cle, t, c, e1_, manque, avis, R.statut))
chk(f"le point est dit une fois (raison « à vérifier », ou avis) quand la condition manque, et seulement alors ({manques} manques, "
    f"{tenues} tenues)",
    not faux and manques >= 6 and tenues >= 6, faux[:3])

# … chaque pièce serrée compte : un état où ELLE SEULE passe sous le cisaillement, dans chaque attache
AME_POTEAU = A.CONFIGS["platine_about_poteau"].E.APPUI_AME


def piece_plate(t, **v):
    return dict(M12_14, V_Ed=40.0, tp_u=t, n1_u=3.0, p1_u=32.0, e1_u=30.0, hp_u=124.0, **v)


def cornieres(t, S=(3.0, 32.0, 30.0), P=(3.0, 32.0, 30.0), **v):
    return dict(M12_14, V_Ed=40.0, corn_u=PERSO, k1_u=100.0, k2_u=100.0, kt_u=t, kr_u=12.0, LC_u=124.0, n1S_u=S[0], p1S_u=S[1], e1S_u=S[2],
                n1P_u=P[0], p1P_u=P[1], e1P_u=P[2], **v)


LARGE, MINCE = (2.0, 44.0, 40.0), dict(profil_S="IPE 200", nuance_S="S235")
FAIBLES = dict(plat_ame=dict(L=piece_plate(4.0), S=piece_plate(12.0, **MINCE)), plat_ame_poteau=dict(L=piece_plate(4.0), S=piece_plate(12.0, **MINCE)),
               platine_about=dict(L=piece_plate(4.0), P=piece_plate(12.0, profil_P="IPE 200", nuance_P="S235")),
               platine_about_poteau=dict(L=piece_plate(4.0), P=piece_plate(12.0, profil_P="HEA 100", nuance_P="S235", appui=AME_POTEAU)))
for cle, porteur in (("doubles_cornieres", dict(profil_P="IPE 200", nuance_P="S235")),
                     ("doubles_cornieres_poteau", dict(profil_P="HEA 100", nuance_P="S235", appui=AME_POTEAU))):
    FAIBLES[cle] = dict(B=cornieres(4.0, P=LARGE, profil_S="HEM 200"), A=cornieres(4.0, S=LARGE, profil_S="HEM 200"), S=cornieres(12.0, **MINCE),
                        P=cornieres(12.0, profil_S="HEM 200", **porteur))


def sous_le_cisaillement(cle, R):
    """Les pièces serrées dont la pression diamétrale (un boulon) reste sous le cisaillement de leur groupe."""
    if "platine" in cle:
        P = [(dict(L=min(R.Fbb_L, R.Fbi_L), P=R.Fb_P if "poteau" in cle else R.Fbi_P), R.Fv_Rd * R.bLf)]
    elif "plat_" in cle:
        P = [({K: R.F_b / R["ipd_" + K] for K in "LS"}, R.Fv_Rd * R.bLf)]
    else:
        P = [({K: R.F_S / R["ipd_" + K] for K in "BS"}, 2 * R.Fv_Rd * R.bLf_S), ({K: R.F_P / R["ipd_" + K] for K in "AP"}, R.Fv_Rd * R.bLf_P)]
    return [K for d, f in P for K, x in d.items() if x < f * (1 - 1e-9)]


fautes, vus = [], 0
for cle, pieces in FAIBLES.items():
    for K, v in pieces.items():
        R = calcul(cle, saisies(etat(cle, **{k: x for k, x in v.items() if k in A.CONFIGS[cle].E.CHAMPS})))
        vus += 1
        if sous_le_cisaillement(cle, R) != [K] or dit(R, "trou_m12", TR.RAISON_M12) != 1:
            fautes.append((cle, K, sous_le_cisaillement(cle, R), R.statut, [a.id for a in R.alerts]))
chk(f"§3.6.1(5) : une seule pièce trop faible suffit, quelle qu'elle soit ({vus} pièces des six attaches)", not fautes and vus == 16, fautes[:3])

print("=== 4. ks d'un trou surdimensionné (Tableau 3.6 : 0,85) ===")
ks = {}
for cat in ("A", "B", "C"):
    for k in (1.0, 0.85, 0.7):
        for d0 in (22.0, 24.0):
            for V in (100.0, 5000.0):                      # vérifiée : la raison du statut ; non vérifiée : l'avis
                R = calcul("platine_about_poteau", saisies(etat("platine_about_poteau", cat=cat, k_s=k, d0_u=d0, V_Ed=V)))
                ks[(cat, k, d0, V)] = dit(R, "trou_ks", TR.RAISON_KS)
chk("ks > 0,85 avec un trou surdimensionné : dit une fois en catégories B et C, vérifiée ou non, et seulement là",
    {k: v for k, v in ks.items() if v} == {(c, 1.0, 24.0, V): 1 for c in "BC" for V in (100.0, 5000.0)}, ks)

print("=== 5. L'écran : le trou imposé suit le boulon (menu, liste, solution) ===")


def lignes_liste(e):
    """La liste des boulons telle que l'écran la rend : {boulon: (d0 écrit, taux écrit, niveau, phrase)}."""
    out = {}
    h = A.selecteur(e, "boulon")
    for nom, prop, reste in re.findall(r'data-choix="([^"]+)" data-prop="([^"]*)">(.*?)</button>', h, re.S):
        d0 = re.search(r"= ([\d,]+) mm", re.sub(r"&lt;[^&]*&gt;", "", prop))
        chip = re.search(r'class="chip (\w)[^"]*"[^>]*>(.*?)</span>', reste, re.S)
        out[nom] = (float(d0.group(1).replace(",", ".")), re.sub(r"<[^>]+>|\s|%", "", chip.group(2)), chip.group(1),
                    html.unescape(html.unescape(prop)))
    return out


fautes = dict(menu=[], liste=[], ligne=[], temoin=[], ecart=[])
for cle in SIX:
    for depart in ("M16", "M20", "M24"):
        for d0_saisi in (None, "+2"):
            for b in BOULONS:
                def ouvrir():
                    e = etat(cle, boulon_u=depart)
                    A.modifier(e, ["d0_impose"], True)
                    if d0_saisi:
                        A.modifier(e, ["v", "d0_u"], str(M[depart]["d0"] + 2))
                    return e
                attendu = b["d0"] + (2 if d0_saisi else 0)
                e1, e2 = ouvrir(), ouvrir()
                A.modifier(e1, ["v", "boulon_u"], b["n"])                     # le menu « Boulon »
                A.choisir_section(e2, "boulon", b["n"])                        # un clic dans la liste
                R1 = calcul(cle, saisies(e1))
                if saisies(e1)["d0_u"] != attendu or not R1.d_0 > R1.d_b:
                    fautes["menu"].append((cle, depart, b["n"], saisies(e1)["d0_u"], attendu))
                if saisies(e2) != saisies(e1):
                    fautes["liste"].append((cle, depart, b["n"], saisies(e2)["d0_u"]))
                if d0_saisi is None:                                            # case cochée sans rien changer = décochée
                    e0 = etat(cle, boulon_u=b["n"])
                    R0 = calcul(cle, saisies(e0))
                    if [(c.key, c.Ed, c.Rd) for c in R0.checks] != [(c.key, c.Ed, c.Rd) for c in R1.checks] or R0.statut != R1.statut:
                        fautes["temoin"].append((cle, depart, b["n"]))
                elif R1.cas_trou != TR.GRAND:
                    fautes["ecart"].append((cle, depart, b["n"], R1.cas_trou))
        # chaque ligne de la liste : le d0 et le taux qu'elle ÉCRIT sont ceux que le clic donne
        for plus in (0, 2):
            e = etat(cle, boulon_u=depart, d0_u=float(M[depart]["d0"] + plus))
            for nom, (d0, taux, niveau, prop) in lignes_liste(e).items():
                f = json.loads(json.dumps(e))
                A.choisir_section(f, "boulon", nom)
                R = calcul(cle, saisies(f))
                ecrit = re.sub(r"\s|%", "", str(C.pct(min(A.eta_R(R), 9.99))))
                if d0 != R.d_0 or taux != ecrit or niveau != A.niveau_R(R) or R.statut.lower() not in prop:
                    fautes["ligne"].append((cle, depart, plus, nom, d0, R.d_0, taux, ecrit, niveau, A.niveau_R(R)))
chk("le menu Boulon : le trou imposé garde son écart au trou normal, et le boulon y entre (6 attaches × 3 départs × 8 boulons)",
    not fautes["menu"], fautes["menu"][:3])
chk("la liste des boulons écrit exactement ce que le menu écrit", not fautes["liste"], fautes["liste"][:3])
chk("« trou imposé » coché sans rien changer : les mêmes vérifications que décoché, quel que soit le boulon choisi ensuite",
    not fautes["temoin"], fautes["temoin"][:3])
chk("un trou surdimensionné le reste quand le boulon change", not fautes["ecart"], fautes["ecart"][:3])
chk("chaque ligne de la liste : le d0, le taux, la couleur et la phrase écrits sont ceux du calcul après le choix",
    not fautes["ligne"], fautes["ligne"][:3])
fautes = []                                      # l'exception du M12 (14 mm) n'est pas un écart à reporter ; 15 mm en est un
for cle in SIX:
    for b in BOULONS:
        for d0_u, attendu in ((14.0, b["d0"]), (15.0, b["d0"] + 2)):
            for geste in ("menu", "liste"):
                e = etat(cle, boulon_u="M12", d0_u=d0_u)
                if geste == "menu":
                    A.modifier(e, ["v", "boulon_u"], b["n"])
                else:
                    A.choisir_section(e, "boulon", b["n"])
                if saisies(e)["d0_u"] != (d0_u if b["n"] == "M12" else attendu):
                    fautes.append((cle, b["n"], d0_u, geste, saisies(e)["d0_u"]))
chk("M12 dans 14 mm, puis un autre boulon : son trou normal (M20 : 22 mm) ; dans 15 mm, le trou garde ses 2 mm d'écart", not fautes, fautes[:3])
e = etat("platine_about_poteau", **CAS_D)
A.modifier(e, ["d0_impose"], True)
liste = lignes_liste(e)["M27"]
A.choisir_section(e, "boulon", "M27")
Rd = calcul("platine_about_poteau", saisies(e))
chk("d) l'état du constat : M16 → M27, d0 = 30 mm, « Non vérifié » à 182,0 % (la liste le dit aussi), trois distances "
    "sous le Tableau 3.3", saisies(e)["d0_u"] == 30.0 and round(100 * Rd.eta_max, 1) == 182.0 and not Rd.verified
    and liste[0] == 30.0 and liste[2] == "r" and "non vérifié" in liste[3]
    and sorted((x.val, x.min) for x in Rd.dist if not x.ok) == [(25.0, 36.0), (25.0, 36.0), (60.0, 66.0)],
    (saisies(e)["d0_u"], Rd.eta_max, liste))

# les solutions vérifiées : case cochée sans rien changer = case décochée, et chaque solution écrit le trou de SON boulon
fautes, vues = [], 0
for cle in SIX:
    cfg = A.CONFIGS[cle]
    e0, e1 = etat(cle, boulon_u="M16"), etat(cle, boulon_u="M16", d0_u=18.0)
    X0, X1 = A.chercher_solutions(cfg, saisies(e0)), A.chercher_solutions(cfg, saisies(e1))
    if [(cfg.predim["nom"](s.u), s.R.eta_max) for s in X0.solutions] != [(cfg.predim["nom"](s.u), s.R.eta_max) for s in X1.solutions]:
        fautes.append((cle, "solutions différentes", [cfg.predim["nom"](s.u) for s in X1.solutions]))
    for s in X1.solutions:
        vues += 1
        u = dict(saisies(e1))
        u.update(A.changements(cfg, u, s.u))
        R = calcul(cle, u)
        if u["d0_u"] != find(BOULONS, u["boulon_u"])["d0"] or not pres(R.eta_max, s.R.eta_max) or not R.verified:
            fautes.append((cle, cfg.predim["nom"](s.u), u["d0_u"], R.eta_max, s.R.eta_max))
chk(f"les solutions vérifiées, trou imposé au départ : les mêmes que sans, chacune avec le trou de son boulon ({vues} solutions)",
    not fautes and vues >= 20, fautes[:3])
# … et la pré-estimation du moteur (une ligne par boulon et par rangées) prend ce même trou
fautes, vues = [], 0
for cle in SIX:
    cfg = A.CONFIGS[cle]
    mot = cfg.predim["moteur"]
    for d0_u in (None, 18.0, 20.0):
        u = saisies(etat(cle, boulon_u="M16", d0_u=d0_u))
        for r in calcul(cle, u).pd.rows:
            vues += 1
            attendu = r.b["d0"] + (2 if d0_u == 20.0 else 0)
            v = mot.apply_solution(u, r) if r.prop else None
            if r.d0 != attendu or (v is not None and (v["d0_u"] != (attendu if d0_u else None) or v["boulon_u"] != r.b["n"])):
                fautes.append((cle, d0_u, r.b["n"], r.d0, attendu))
chk(f"le prédimensionnement : chaque ligne est calculée avec le trou qu'elle écrira ({vues} lignes)", not fautes, fautes[:3])

print("=== 6. Doubles cornières poutre–poutre : le corrigé de référence garde sa règle ===")
with open("acier/reference/reference_double_corniere.json", encoding="utf-8") as fh:
    CORRIGE = materiau_du_corrige(json.load(fh))
MDC = A.CONFIGS["doubles_cornieres"].predim["moteur"]
A0 = MDC.compute(dict(d0_u=26, trou="Normal"), CORRIGE)
A1 = MDC.compute(dict(d0_u=26, trou="Surdimensionné"), CORRIGE)
A2 = MDC.compute(dict(d0_u=20, boulon_u="M20"), CORRIGE)
chk("ÉCART ASSUMÉ : rejoué sur le corrigé, le facteur suit le MOT (1 et 0,8 pour le même trou), sans alerte ni scalaire "
    "de plus ; hors du corrigé, il suit le jeu", (A0.k_trou, A1.k_trou, A2.k_trou) == (1, 0.8, 1)
    and not [k for R in (A0, A1, A2) for k in ("cas_trou", "k_jeu", "m12_ko") if k in R]
    and not [a for R in (A0, A1, A2) for a in R.alerts if a.id in TR.TITRES]
    and MDC.compute(dict(d0_u=26, trou="Normal")).k_trou == 0.8)

print("=== 7. L'écran et la note : la réduction s'écrit, et le calcul se refait ===")
CAS = {"M12 à 2 mm": dict(boulon_u="M12", d0_u=14.0), "M12 au-delà": dict(boulon_u="M12", d0_u=15.0),
       "M20 dans 24": dict(d0_u=24.0), "M20 dans 24, chaînage": dict(d0_u=24.0, N_Ed=100.0)}


def fenetres(cle, e):
    """Les fenêtres de calcul de l'écran (HTML), pour la note ``e``."""
    R = calcul(cle, saisies(e))
    return A.volets(A.pour(A.CONFIGS[cle], R), R, saisies(e), e["assemblages"][0])


for cle in SIX:
    cas = []
    for nom, v in CAS.items():
        if "chaînage" in nom:
            if "poteau" not in cle:
                continue
            v = dict(v, nat_N=A.CONFIGS[cle].E.NAT_TYING)
        cas.append((nom, calcul(cle, saisies(etat(cle, **v)))))
    EV.verifier_developpements(cle, DV[cle].developpement, cas, chk, SANS_FORMULE)
    EV.verifier_limites(cle, DV[cle].limites, cas, chk)
    plan = [C3.limites([x]).pieces[0][1][0][1] for _n, R in cas for x in DV[cle].limites(R) if x.usage == "cisaillement, par plan"]
    chk(cle + " : la limite « par plan » s'écrit une fois, avec ses 0,85 et leur raison",
        len(plan) == len(cas) and all(x.count("αv·fub/γM2") == 1 for x in plan)
        and plan[0].startswith("αv·fub/γM2·0,85 (jeu 2 mm) = 0,6 × 800/1,25 × 0,85") and "0,85" not in plan[2], plan)
    lus = {}
    for d0_u in (13.5, 14.0, 15.0, 16.0):
        e = etat(cle, boulon_u="M12", d0_u=d0_u)
        R = calcul(cle, saisies(e))
        ecrits = [repr(DV[cle].developpement(R, c)) for c in R.checks if c.active] + [repr(DV[cle].limites(R)),
                                                                                 re.sub(r"<[^>]+>", "", fenetres(cle, e))]
        lus[d0_u] = {x for t in ecrits for x in re.findall(r"0,85 \(jeu ([\d,]+) mm\)", t)}
    chk(cle + " : le jeu écrit à côté du 0,85 est celui du trou calculé, dans la note comme dans la fenêtre",
        lus == {13.5: {"1,5"}, 14.0: {"2"}, 15.0: {"3"}, 16.0: {"4"}}, lus)
    textes = {nom: " ".join(c.vals for c in R.checks if c.active) for nom, R in cas}
    chk(cle + " : la fenêtre de calcul nomme le trou et son facteur",
        "réduction de Fv,Rd = 0,85 (trou de 14 mm, §3.6.1(5))" in textes["M12 à 2 mm"]
        and "réduction de Fb,Rd = 0,8 (trou de 24 mm, Tab. 3.4)" in textes["M20 dans 24"]
        and "réduction de Fb,Rd" not in textes["M12 à 2 mm"] and "réduction de Fv,Rd" not in textes["M20 dans 24"]
        and "réduction de Fv,Rd = 0,85 (trou de 15 mm" in textes["M12 au-delà"]
        and "réduction de Fb,Rd = 0,8 (trou de 15 mm" in textes["M12 au-delà"], textes)
    N = A.CONFIGS[cle].N
    R = calcul(cle, saisies(etat(cle, boulon_u="M27", d0_u=18.0)))
    a = next(a for a in R.alerts if a.id == "d0_petit")
    chk(cle + " : le refus se lit (titre et chiffres)",
        N.ligne_alerte(a, R) == ("Impossible — trou plus petit que le boulon", "d0 = 18 mm pour un M27 (trou normal du M27 : 30 mm)"),
        N.ligne_alerte(a, R))

# un mot français n'est pas un symbole : « jeu » s'écrivait « j » indice « eu ». Tout ce que les fenêtres de calcul des sept
# attaches mettent en indice, en minuscules, est un symbole de la méthode — un symbole nouveau se range ici et dans
# ``commun.SYMBOLES`` (le jeu fermé de la règle des indices : un mot n'y entre pas)
# (réunion de l'étape 5 — la suite SUIT : « l_n » et « e_t » (la portée nette et la pince des cornières), « e_col » (le jeu au poteau), « d_w »
#  (la rondelle), « k_b » (la raideur d'un boulon) prennent leur indice dans les fenêtres, comme partout où ils s'écrivent — cinq symboles de la
#  méthode que la règle commune reconnaît à leur forme, pas cinq mots)
SYMBOLES = frozenset("""beff bp dc dh dm dn dw eb ecol et ew fcd fck fjd fu fub fuk fy fyb fyk gh hb hc hef hp hw kb kc krot ks kser leff lf ln nc np ns
    ntrous qn qx qz rc tb tc tf tg tp tw wmax xg xmax ymax zb zp zt""".split())
VARIANTES = ({}, dict(cat="B", classe_boulon="10.9", N_Ed=60.0, k_ser=0.7), dict(boulon_u="M12", d0_u=16.0, opt_blf="Oui"), dict(n1_u=1.0, n1P_u=1.0),
             dict(fix_P="Soudée", fix_S="Soudée", N_Ed=30.0), dict(appui="Âme du poteau", N_Ed=60.0, nat_N="Tying (accidentel)"),
             dict(d_nt=50.0, l_n=150.0, n2_u="2", n2S_u="2"))
vus, faits = {}, set()
for cle in A.ordre():
    for v in VARIANTES:
        v = {k: x for k, x in v.items() if k in A.CONFIGS[cle].E.CHAMPS}
        if (cle, str(v)) in faits:
            continue
        faits.add((cle, str(v)))
        for m in re.finditer(r"(?<![\w.,>])([a-z])<sub>([a-zà-ü]+)</sub>", fenetres(cle, etat(cle, **v))):
            vus.setdefault(m.group(1) + m.group(2), (cle, v))
chk(f"aucun mot français n'est coupé en symbole indicé dans les fenêtres de calcul ({len(faits)} états, {len(vus)} symboles)",
    not set(vus) - SYMBOLES and len(set(vus) & SYMBOLES) >= 40, {k: x for k, x in vus.items() if k not in SYMBOLES} or sorted(SYMBOLES - set(vus)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
