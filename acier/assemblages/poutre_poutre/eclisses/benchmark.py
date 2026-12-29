# -*- coding: utf-8 -*-
"""Benchmark du joint par éclisses : la note de calcul du bureau et trois exemples publiés, rejoués EN DIRECT par le
moteur — puis un calcul à la main indépendant du cas du bureau.

- ``NOTE``  : la note du bureau (HEA 280 S235, couvre-joints extérieurs, 28 boulons M20) — ses onze taux, au point de
              pourcentage près. Un point reste OUVERT (les éclisses d'âme) : il est nommé, avec ce qu'il faut pour le
              trancher ;
- ``BENCH`` : SCI P398 annexe D (le joint de poutre : modèle des efforts, groupe d'âme, couvre-joints, éclisses),
              SCI P358 §6.9 exemple 3 (joint de poteau : fourrure, flambement entre boulons, bloc) et « Steel Buildings
              in Europe », SSB05 annexe A (membrure tendue, catégorie C) ;
- ``VALID`` : le cas du bureau recalculé à la main, formule par formule.

Seuils des exemples publiés : écart ≤ 1 % OK ; 1 à 3 % à expliquer ; > 3 % à vérifier. Un écart qui porte une
explication (``exp``) ne compte pas comme inattendu : ce sont des fautes d'arithmétique IMPRIMÉES dans les sources
(relevées feuille par feuille), jamais une formule ajustée. Les exemples sont rejoués avec LEURS coefficients (annexe
britannique : γM2 = 1,1 sur les sections nettes ; valeurs recommandées pour le SSB05) et LEUR acier.
"""
import math

from acier.bibliotheques import PERSO
from acier.js import mx
from acier.assemblages import materiau as MT
from .moteur import compute
from .entrees import EXT, defaults

S3 = math.sqrt(3)

# ---------------------------------------------------------------- la note de calcul du bureau
# HEA 280 S235 · N = 0 · V = 88 kN · M = 22,88 kN·m à l'axe du joint · jeu 10 mm ; couvre-joints extérieurs 290 × 280 ×
# 15 ; par semelle et par côté 2 files × 2 rangées (e1 40, p1 60, e2 80, w 120) ; 2 éclisses 290 × 190 × 8, par côté
# 3 rangées × 2 colonnes (p1 65, p2 60, 40 de l'about, 40 du bout) ; 28 M20 8.8, filetage dans les plans, catégorie A.
BUREAU = dict(defaults(), profil_P="HEA 280", nuance_P="S235", g_j=10, sym="Oui", dis_s=EXT, tpe_s=15, bpe_s=280, nuance_s="S235",
              nf_s="2", nr_s=2, e1_s=40, e1b_s=40, p1_s=60, w_s=120, tp_w=8, hp_w=190, nuance_w="S235", nr_w=3, nc_w=2,
              p1_w=65, p2_w=60, e2b_w=40, e2_w=40, boulon_u="M20", classe_boulon="8.8", filet="Oui", cat="A",
              combis=[{"nom": "ELU", "N": 0.0, "V": 88.0, "M": 22.88}], opt_mx="Non", els="Non", t_fo=0)
TOLERANCE_NOTE = 1.0           # point de pourcentage : la note donne ses taux à l'unité
OUVERT_ECLISSES = ("La note donne 47 % ; le moteur 49,2 % (σ et τ sur la section NETTE des éclisses au droit de la première "
                   "colonne, à 45 mm de l'axe du joint : M = Mw + V × 0,045). On retrouve 47,1 % avec un bras de 40 mm "
                   "compté de l'ABOUT de la poutre — alors que le groupe de boulons de la même note compte son "
                   "excentricité depuis l'AXE. Le côté sûr est gardé ; pour trancher : la page de la note qui vérifie "
                   "les éclisses d'âme.")


def eta(*cles):
    """Le taux (en %) de la plus chargée des vérifications ``cles``."""
    return lambda R: 100 * max(R.ck[k].eta for k in cles if R.ck[k].active)


NOTE = dict(
    titre="Note de calcul du bureau — joint par couvre-joints boulonnés d'un HEA 280",
    data="HEA 280 S235, N = 0, V = 88 kN, M = 22,88 kN·m à l'axe, jeu 10 mm ; couvre-joints extérieurs 290 × 280 × 15 ; "
         "2 éclisses 290 × 190 × 8 ; 28 M20 8.8 ; moment des sections pris à l'axe du joint, comme la note",
    inp=BUREAU,
    rows=[["Cisaillement des boulons de semelle", 24, eta("bv_f"), ""],
          ["Pression diamétrale dans les semelles", 20, eta("pdf_f"), ""],
          ["Sections tendues (semelle, section nette)", 11, eta("stn_f"), ""],
          ["Couvre-joint comprimé", 9, eta("cce_f"), ""],
          ["Rupture de bloc des semelles (semelle et couvre-joint)", 13, eta("cbe_f", "sbl_f"), ""],
          ["Cisaillement des boulons d'âme", 19, eta("bv_w"), ""],
          ["Pression diamétrale dans l'âme", 51, eta("pd_a"), ""],
          ["Pression diamétrale dans les éclisses", 35, eta("pd_e"), ""],
          ["Éclisses d'âme", 47, eta("evm"), OUVERT_ECLISSES],
          ["Profilés au droit du joint (âme, cisaillement net)", 46, eta("avn"), ""],
          ["Taux maximal", 51, lambda R: 100 * R.eta_max, ""]])

# ---------------------------------------------------------------- SCI P398, annexe D, exemple D.1
P398 = dict(defaults(), profil_P=PERSO, hP_u=453.4, bP_u=189.9, twP_u=8.5, tfP_u=12.7, rP_u=10.2, nuance_P="S275", g_j=10, sym="Oui",
            dis_s=EXT, tpe_s=12, bpe_s=180, nuance_s="S275", nf_s="2", nr_s=3, e1_s=60, e1b_s=55, p1_s=80, w_s=120,
            tp_w=10, hp_w=340, nuance_w="S275", nr_w=3, nc_w=2, p1_w=120, p2_w=85, e2b_w=65, e2_w=50,
            boulon_u="M20", classe_boulon="8.8", filet="Oui", cat="B", mu_s=0.5, k_s=1, k_els=1.5,
            gamma_M1=1.0, gamma_M2n=1.1, gamma_M3s=1.1, combis=[{"nom": "ELU", "N": -150.0, "V": 150.0, "M": 200.0}])
# d'où viennent les f_y / f_u des deux exemples britanniques, et ce qu'en fait une note (``materiau.texte_exemple``)
SOURCE_BS = ("BS EN 10025-2, les valeurs de la source — annexe britannique", "une note prend le tableau 3.3 ANB")
MAT_P398 = MT.fixe({"S275": (275.0, 410.0)})
SRC_P398 = dict(
    titre="Joints in Steel Construction: Moment-Resisting Joints to Eurocode 3 (P398) — Appendix D, Example D.1 "
          "« Splice between UKB beam sections », feuilles 1 à 12 (p. 129-140) ; méthode : §4.1 à 4.3 (p. 51-60)",
    org="The Steel Construction Institute (SCI) et The British Constructional Steelwork Association (BCSA)",
    annee="2013",
    norme="BS EN 1993-1-8 et BS EN 1993-1-1 avec l'annexe britannique : γM2 = 1,1 sur les sections nettes et le terme "
          "f_u de la rupture de bloc, γM1 = 1,0 — repris pour comparer les valeurs imprimées",
    url="https://steelconstruction.info/upload/Wiki-Files/5/5d/SCI_P398.pdf")
E_166 = "La feuille 5 imprime 16,6 pour 150 × (0,07 + 0,085/2) = 16,875 kN·m ; les valeurs suivantes en héritent."
E_BLOC = ("La feuille 8 évalue A_nv avec 4 rangées alors que le joint en a 3 (n1,fp = 3, 220 mm sur la figure) : 1020 kN "
          "imprimé, 799 kN avec les 3 rangées déclarées — la valeur de l'outil.")
E_MODELE = ("Le guide retire la part de l'âme (1 − Iw/I = 0,811) ; l'outil, comme la note du bureau, donne TOUT le moment aux "
            "semelles (variante prudente admise p. 52) : la ligne compare la valeur de l'outil multipliée par 0,811.")


def _rives(R, piece):
    return next(b["Veff"] for b in R.grp.s["res_" + piece]["blocs"] if b["nom"].startswith("deux rives"))


# ---------------------------------------------------------------- SCI P358, §6.9, exemple 3 (joint de poteau)
P358 = dict(defaults(), profil_P=PERSO, hP_u=254.1, bP_u=254.6, twP_u=8.6, tfP_u=14.2, rP_u=12.7, nuance_P="S355", g_j=10, sym="Oui",
            dis_s=EXT, tpe_s=12, bpe_s=250, nuance_s="S275", nf_s="2", nr_s=4, e1_s=50, e1b_s=50, p1_s=80, w_s=150, t_fo=30,
            tp_w=8, hp_w=150, nuance_w="S275", nr_w=2, nc_w=2, p1_w=80, p2_w=80, e2b_w=50, e2_w=40,
            boulon_u="M24", classe_boulon="8.8", filet="Oui", cat="A", gamma_M1=1.0, gamma_M2n=1.1,
            combis=[{"nom": "ELU", "N": -1767.0, "V": 8.0, "M": 15.0}])
MAT_P358 = MT.fixe({"S275": (275.0, 410.0), "S355": (355.0, 470.0)})
SRC_P358 = dict(
    titre="Joints in Steel Construction: Simple Joints to Eurocode 3 (P358) — §6.9, Example 3 « Column splice – "
          "Non-bearing splice », feuilles 1 à 10 (p. 217-226)",
    org="The Steel Construction Institute (SCI) et The British Constructional Steelwork Association (BCSA)",
    annee="2014 (réimpression)",
    norme="BS EN 1993-1-8 avec l'annexe britannique (γM2 = 1,1 sur les sections nettes, γM1 = 1,0)",
    url="https://steelconstruction.info/upload/Wiki-Files/a/a9/SCI_P358.pdf")

E_BP = ("La source arrondit βp à 0,77 (9 × 24/(8 × 24 + 3 × 30) = 0,766) et imprime 105 kN pour 0,77 × 135,6 = 104,4 kN ; "
        "l'outil garde βp = 0,766 : 103,8 kN.")

# ---------------------------------------------------------------- SSB05, annexe A (membrure IPE 330 tendue)
SSB05 = dict(defaults(), profil_P="IPE 330", nuance_P="S355", g_j=5, sym="Oui", dis_s=EXT, tpe_s=14, bpe_s=160, nuance_s="S355",
             nf_s="2", nr_s=3, e1_s=35, e1b_s=67.5, p1_s=70, w_s=100, tp_w=7, hp_w=270, nuance_w="S355", nr_w=3, nc_w=2,
             p1_w=95, p2_w=70, e2b_w=47.5, e2_w=35, boulon_u="M22", classe_boulon="10.9", filet="Non", cat="C", mu_s=0.5, k_s=1,
             gamma_M1=1.0, combis=[{"nom": "ELU", "N": 1567.4, "V": 0.0, "M": 0.0}])
MAT_SSB05 = MT.fixe({"S355": (355.0, 510.0)})
SRC_SSB05 = dict(
    titre="Steel Buildings in Europe — Single-Storey Steel Buildings — Part 5: Detailed Design of Trusses, Appendix A "
          "« Worked Example – Design of a continuous chord connection using splice plate connections » (p. 5-54 à 5-77)",
    org="ArcelorMittal, Peiner Träger, Corus — contenu technique CTICM et SCI (projet RFCS SECHALO, RFS2-CT-2008-0030)",
    annee="2010",
    norme="EN 1993-1-8 et EN 1993-1-1, valeurs recommandées (γM2 = 1,25) ; S355 pris à f_u = 510 N/mm², comme la source",
    url="https://sections.arcelormittal.com/repo/Sections/EN/5_15_SSB05%20Detailed%20Design%20of%20Trusses.pdf")
E_8454 = "La source imprime 84,54 pour 1,0 × 1 × 0,5 × 212,1/1,25 = 84,84 kN."
E_9032 = ("La source évalue le couvre-joint de 14 mm avec l'épaisseur de la semelle (11,5 mm) : 90,32 kN imprimé, "
          "109,96 kN avec 14 mm — ses vérifications de section nette et de bloc prennent bien 14 mm.")
E_826 = "La source imprime 826,24 pour 510 × 414/1,25 + 355 × 3392,5/√3 = 864,24 kN."

BENCH = [
    dict(id="BM1", src=SRC_P398, mat=MAT_P398, source=SOURCE_BS,
         titre="SCI P398, exemple D.1 — joint d'une poutre 457 × 191 × 67 UKB S275 : M = 200 kN·m, V = 150 kN, "
               "N = 150 kN de compression",
         data="457×191×67 UKB S275 (h 453,4, b 189,9, tw 8,5, tf 12,7, r 10,2) ; couvre-joints extérieurs 180 × 12 × 560, "
              "6 boulons par côté (3 rangées × 2 files, e1 60, p1 80, w 120) ; 2 éclisses 410 × 340 × 10, 6 boulons par côté "
              "(3 rangées × 2 colonnes, p1 120, p2 85) ; M20 8.8 précontraints, catégorie B (μ = 0,5)",
         inp=P398, rows=[
             ["feuille 3", "Part de l'âme dans le moment Iw/I", 0.189, lambda R: R.kM_w, "-", ""],
             ["feuille 3", "Part de l'âme dans l'effort normal Aw/A", 0.426, lambda R: R.kN_w, "-", ""],
             ["feuille 3", "Effort d'une semelle dû au moment, (1 − Iw/I)·M/(h − tf)", 368,
              lambda R: (1 - R.kM_w) * 200e3 / (R.h_P - R.tf_P), "kN", E_MODELE],
             ["feuille 3", "Moment repris par l'âme Mw", 37.8, lambda R: abs(R.cas[0].M_w), "kNm", ""],
             ["feuille 3", "Effort normal repris par l'âme", 63.9, lambda R: abs(R.cas[0].N_w), "kN", ""],
             ["feuille 5", "Inertie polaire du groupe d'âme Σ(x² + z²)", 68400, lambda R: R.ame.J, "mm²", ""],
             ["feuille 5", "Moment d'excentricité V·e", 16.6, lambda R: R.cas[0].Mg - abs(R.cas[0].M_w), "kNm", E_166],
             ["feuille 6", "Boulon d'âme le plus chargé Fv,Ed", 121, lambda R: R.cas[0].Fb, "kN", E_166],
             ["feuille 4", "Cisaillement d'un boulon, un plan", 94.1, lambda R: R.Fv_Rd, "kN", ""],
             ["feuille 4", "Cisaillement d'un boulon, deux plans", 188, lambda R: R.ame.Fv_b, "kN", ""],
             ["feuille 4", "Glissement à l'ELS, une surface", 62.4, lambda R: R.grp.s.Fs_b, "kN", ""],
             ["feuille 4", "Glissement à l'ELS, deux surfaces", 125, lambda R: R.ame.Fs_b, "kN", ""],
             ["feuille 7", "Boulons d'une semelle n·Fv,Rd", 565, lambda R: R.grp.s.nb * R.grp.s.Fv_b, "kN", ""],
             ["feuille 7", "Couvre-joint tendu – section nette Nu,Rd", 547, lambda R: R.grp.s.res_e["Nu"], "kN", ""],
             ["feuille 7", "Couvre-joint tendu – section brute Npl,Rd", 594, lambda R: R.grp.s.res_e["Npl"], "kN", ""],
             ["feuille 8", "Couvre-joint – rupture de bloc (les deux rives)", 1020, lambda R: _rives(R, "e"), "kN", E_BLOC],
             ["feuille 9", "Couvre-joint comprimé – élancement réduit entre boulons", 0.24,
              lambda R: R.grp.s.res_e["fl"]["lam"], "-", ""],
             ["feuille 9", "Couvre-joint comprimé – Nb,Rd", 582, lambda R: R.grp.s.res_e["Nc"], "kN", ""],
             ["feuille 10", "Éclisses – cisaillement de la section brute", 850, lambda R: R.ame.Vg, "kN", ""],
             ["feuille 10", "Éclisses – cisaillement de la section nette", 1180, lambda R: R.ame.Vn, "kN", ""],
             ["feuille 11", "Éclisses – rupture de bloc", 1040, lambda R: R.ame.Vb, "kN", ""],
             ["feuille 12", "Éclisses – flexion + effort normal (taux)", 0.55, lambda R: R.ck["efn"].eta, "-", ""]]),
    dict(id="BM2", src=SRC_P358, mat=MAT_P358, source=SOURCE_BS,
         titre="SCI P358, §6.9 exemple 3 — joint de poteau sans contact : les pièces d'un couvre-joint sur fourrure",
         data="254×254×73 UKC S355 (h 254,1, b 254,6, tw 8,6, tf 14,2) ; couvre-joints extérieurs 250 × 12 S275 sur fourrures "
              "de 30 mm, 8 boulons par côté (4 rangées × 2 files, e1 50, p1 80, w 150, 110 au droit du joint) ; 2 éclisses "
              "150 × 8 S275 (2 × 2 boulons) ; M24 8.8 non précontraints. Seules les RÉSISTANCES sont comparées : le modèle "
              "des efforts d'un poteau n'est pas celui d'une poutre",
         inp=P358, rows=[
             ["feuille 5", "Fourrure de 30 mm : βp = 9d/(8d + 3tp)", 0.77, lambda R: R.grp.s.bp, "-", ""],
             ["feuille 5", "Cisaillement d'un boulon avec fourrure", 105, lambda R: R.grp.s.Fv_b, "kN", E_BP],
             ["feuille 5", "Pression diamétrale dans le couvre-joint (k1 = 2,5 ; αb = 0,64)", 151,
              lambda R: R.grp.s.res_e["pd"]["Fb"], "kN", ""],
             ["feuille 5", "Groupe de boulons d'une semelle n·Fv,Rd", 840, lambda R: R.grp.s.nb * R.grp.s.Fv_b, "kN", E_BP],
             ["feuille 4", "Couvre-joint comprimé – flambement entre boulons Nb,Rd", 817, lambda R: R.grp.s.res_e["Nc"], "kN", ""],
             ["feuille 9", "Couvre-joint tendu – section brute", 825, lambda R: R.grp.s.res_e["Npl"], "kN", ""],
             ["feuille 9", "Couvre-joint tendu – section nette", 797, lambda R: R.grp.s.res_e["Nu"], "kN", ""],
             ["feuille 9", "Couvre-joint – rupture de bloc (les deux rives)", 1089, lambda R: _rives(R, "e"), "kN", ""],
             ["feuille 6", "Boulon d'âme, deux plans", 272, lambda R: R.ame.Fv_b, "kN", ""],
             ["feuille 6", "Pression diamétrale dans les deux éclisses (k1 = 2,07 ; αb = 0,51)", 133,
              lambda R: 2 * R.ame.pe["Fbh"], "kN", ""]]),
    dict(id="BM3", src=SRC_SSB05, mat=MAT_SSB05,
         titre="SSB05, annexe A — joint d'une membrure IPE 330 tendue (N = 1567,4 kN), catégorie C : les semelles",
         data="IPE 330 S355 ; couvre-joints extérieurs 160 × 14, 6 boulons M22 10.9 par côté (3 rangées × 2 files, e1 35, "
              "p1 70, w 100, pince à l'about 67,5), tige lisse dans le plan de cisaillement, μ = 0,5. Les boulons d'âme de la "
              "source (M18) ne sont pas dans la bibliothèque : seules les semelles sont comparées ; le petit moment d'axe "
              "faible de la source (+2 % sur le boulon le plus chargé) n'est pas modélisé",
         inp=SSB05, rows=[
             ["p. 5-60", "Effort normal de l'âme N·Aw/A", 576.4, lambda R: R.cas[0].N_w, "kN", ""],
             ["p. 5-60", "Effort normal d'une semelle (congés avec les semelles)", 495.5, lambda R: R.cas[0].F_s, "kN", ""],
             ["p. 5-72", "Précontrainte Fp,C d'un M22 10.9", 212.1, lambda R: R.Fp_C, "kN", ""],
             ["p. 5-72", "Glissement d'un boulon de semelle (une surface)", 84.54, lambda R: R.grp.s.Fs_b, "kN", E_8454],
             ["p. 5-74", "Cisaillement d'un boulon (tige lisse)", 182.46, lambda R: R.Fv_Rd, "kN", ""],
             ["p. 5-73", "k1 des boulons de semelle (e2 = 30)", 1.80, lambda R: R.grp.s.pf["k1"], "-", ""],
             ["p. 5-73", "Pression diamétrale dans la semelle, boulon intérieur", 134.19, lambda R: R.grp.s.pf["Fb"], "kN", ""],
             ["p. 5-74", "Pression diamétrale dans le couvre-joint, boulon d'extrémité", 90.32,
              lambda R: R.grp.s.res_e["pd"]["Fb"], "kN", E_9032],
             ["p. 5-75", "Couvre-joint – section nette (catégorie C) Anet·fy/γM0", 556.64, lambda R: R.grp.s.res_e["Nnet"], "kN", ""],
             ["p. 5-76", "Semelle – rupture de bloc (les deux rives)", 826.24, lambda R: R.grp.s.blocs_f[0]["Veff"], "kN", E_826],
             ["p. 5-76", "Couvre-joint – rupture de bloc centrée", 865.60, lambda R: _rives(R, "e"), "kN", ""]]),
]

# ---------------------------------------------------------------- le cas du bureau, à la main
_F = 22.88e3 / (270 - 13)                                            # effort d'une semelle
_FV = 0.6 * 800 * 245 / 1.25 / 1000                                  # un plan
_IW, _I = 8 * 244 ** 3 / 12, 136733182.0                             # âme entre semelles ; I du profilé (avec congés)
_MG = 22.88 * _IW / _I + 88 * 0.075                                  # moment du groupe d'âme
_J = 6 * 30 ** 2 + 4 * 65 ** 2
_FZ, _FX = 88 / 6 + _MG * 1000 * 30 / _J, _MG * 1000 * 65 / _J
_WN = 2 * (8 * 190 ** 3 / 12 - 2 * 8 * 22 * 65 ** 2 - 3 * 8 * 22 ** 3 / 12) / 95     # module net des deux éclisses
_SIG, _TAU = (22.88 * _IW / _I + 88 * 0.045) * 1e6 / _WN, 88e3 / (2 * 8 * (190 - 66))

VALID = [
    dict(id="VAL-A", titre="Le cas de la note du bureau, recalculé à la main (formules écrites en clair)",
         inp=BUREAU, rows=[
             ["Effort d'une semelle M/(h − tf)", _F, lambda R: R.cas[0].F_i, "kN"],
             ["Cisaillement d'un boulon, un plan", _FV, lambda R: R.Fv_Rd, "kN"],
             ["Pression diamétrale dans la semelle : 2,5 × (40/66) × 360 × 20 × 13/1,25", 2.5 * (40 / 66) * 360 * 20 * 13 / 1.25 / 1000,
              lambda R: R.grp.s.pf["Fb"], "kN"],
             ["Semelle – section nette 0,9 × (280 − 44) × 13 × 360/1,25", 0.9 * 236 * 13 * 360 / 1.25 / 1000,
              lambda R: R.grp.s.Nu_f, "kN"],
             ["Couvre-joint – section brute 280 × 15 × 235", 280 * 15 * 235 / 1000, lambda R: R.grp.s.res_e["Npl"], "kN"],
             ["Couvre-joint – bloc central : 360 × 98 × 15/1,25 + 235 × 2 × 67 × 15/√3",
              (360 * 98 * 15 / 1.25 + 235 * 2 * 67 * 15 / S3) / 1000, lambda R: R.grp.s.res_e["blocs"][0]["Veff"], "kN"],
             ["Semelle – bloc des deux rives : 360 × 2 × 69 × 13/1,25 + 235 × 2 × 67 × 13/√3",
              (360 * 2 * 69 * 13 / 1.25 + 235 * 2 * 67 * 13 / S3) / 1000, lambda R: R.grp.s.blocs_f[0]["Veff"], "kN"],
             ["Moment du groupe d'âme Mw + V·e", _MG, lambda R: R.cas[0].Mg, "kNm"],
             ["Inertie polaire 6 × 30² + 4 × 65²", _J, lambda R: R.ame.J, "mm²"],
             ["Boulon d'âme le plus chargé", math.hypot(_FZ, _FX), lambda R: R.cas[0].Fb, "kN"],
             ["Pression diamétrale de l'âme, verticale : 2,118 × 0,735 × 360 × 20 × 8/1,25",
              (1.4 * 60 / 22 - 1.7) * (65 / 66 - 0.25) * 360 * 20 * 8 / 1.25 / 1000, lambda R: R.ame.pa["Fbv"], "kN"],
             ["Pression diamétrale de l'âme, horizontale : 2,436 × 0,606 × 360 × 20 × 8/1,25",
              (1.4 * 65 / 22 - 1.7) * (40 / 66) * 360 * 20 * 8 / 1.25 / 1000, lambda R: R.ame.pa["Fbh"], "kN"],
             ["Éclisses – Von Mises sur la section nette à 45 mm de l'axe", math.hypot(_SIG, S3 * _TAU), lambda R: R.ck["evm"].Ed, "MPa"],
             ["Âme – cisaillement net (244 − 66) × 8 × 235/√3", 178 * 8 * 235 / S3 / 1000, lambda R: R.ame.Vn_a, "kN"]]),
]


def run_bench():
    """Rejoue la note du bureau, les exemples publiés et le calcul à la main ; rend ``note``, ``bench``, ``valid``,
    ``worst``, ``ok`` et ``statut`` (« VALIDÉ » / « À CONTRÔLER »)."""
    R = compute(NOTE["inp"])
    lignes, n_note = [], 0
    for lab, attendu, f, ouvert in NOTE["rows"]:
        v = f(R)
        dans = abs(v - attendu) <= TOLERANCE_NOTE + 1e-9
        if not dans and not ouvert:
            n_note += 1
        lignes.append(dict(lab=lab, ref=attendu, val=v, ec=v - attendu, st="OK" if dans else ("Point ouvert" if ouvert else "À vérifier"),
                           exp=ouvert))
    out, worst, n_unexp = [], 0, 0
    for b in BENCH:
        R = compute(b["inp"], b["mat"])
        rows = []
        for page, lab, ref, f, unit, exp in b["rows"]:
            v = f(R)
            ec = (v - ref) / ref
            a = abs(ec)
            if a <= 0.01:
                st = "OK"
            elif a <= 0.03:
                st = "Écart expliqué" if exp else "À expliquer"
            else:
                st = "Écart > 3 % documenté" if exp else "À vérifier"
            if a > 0.01 and not exp:
                n_unexp += 1
            worst = mx(worst, a)
            rows.append(dict(page=page, lab=lab, ref=ref, val=v, unit=unit, ec=ec, st=st, exp=exp))
        # (chaque cas dit le matériau de SON exemple et sa source, lus sur son calcul — une note, elle, prend la table du site)
        out.append(dict(id=b["id"], titre=b["titre"], data=MT.avec_exemple(b["data"], R, b.get("source", MT.SOURCE_EXEMPLES)),
                        rows=rows, src=b["src"]))
    val, nv = [], 0
    for c in VALID:
        R = compute(c["inp"])
        rows = []
        for lab, main, f, unit in c["rows"]:
            v = f(R)
            ec = (v - main) / main if main else v
            if abs(ec) > 0.001:
                nv += 1
            rows.append(dict(lab=lab, hand=main, val=v, unit=unit, ec=ec, st="OK" if abs(ec) <= 0.001 else "À vérifier"))
        val.append(dict(id=c["id"], titre=MT.avec_exemple(c["titre"], R, MT.SOURCE_TABLE), rows=rows))
    ok = n_unexp == 0 and nv == 0 and n_note == 0
    return dict(note=dict(titre=NOTE["titre"], data=NOTE["data"], rows=lignes), bench=out, valid=val, worst=worst, ok=ok,
                statut="VALIDÉ" if ok else "À CONTRÔLER")
