# -*- coding: utf-8 -*-
"""Les EXEMPLES du joint de continuité par éclisses que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/eclisses.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO
from .entrees import EXT, defaults

# ---------------------------------------------------------------- la note de calcul du bureau
# HEA 280 S235 · N = 0 · V = 88 kN · M = 22,88 kN·m à l'axe du joint · jeu 10 mm ; couvre-joints extérieurs 290 × 280 ×
# 15 ; par semelle et par côté 2 files × 2 rangées (e1 40, p1 60, e2 80, w 120) ; 2 éclisses 290 × 190 × 8, par côté
# 3 rangées × 2 colonnes (p1 65, p2 60, 40 de l'about, 40 du bout) ; 28 M20 8.8, filetage dans les plans, catégorie A.
BUREAU = dict(defaults(), profil_P="HEA 280", nuance_P="S235", g_j=10, sym="Oui", dis_s=EXT, tpe_s=15, bpe_s=280, nuance_s="S235",
              nf_s="2", nr_s=2, e1_s=40, e1b_s=40, p1_s=60, w_s=120, tp_w=8, hp_w=190, nuance_w="S235", nr_w=3, nc_w=2,
              p1_w=65, p2_w=60, e2b_w=40, e2_w=40, boulon_u="M20", classe_boulon="8.8", filet="Oui", cat="A",
              combis=[{"nom": "ELU", "N": 0.0, "V": 88.0, "M": 22.88}], opt_mx="Non", els="Non", t_fo=0)

# ---------------------------------------------------------------- SCI P398, annexe D, exemple D.1
P398 = dict(defaults(), profil_P=PERSO, hP_u=453.4, bP_u=189.9, twP_u=8.5, tfP_u=12.7, rP_u=10.2, nuance_P="S275", g_j=10, sym="Oui",
            dis_s=EXT, tpe_s=12, bpe_s=180, nuance_s="S275", nf_s="2", nr_s=3, e1_s=60, e1b_s=55, p1_s=80, w_s=120,
            tp_w=10, hp_w=340, nuance_w="S275", nr_w=3, nc_w=2, p1_w=120, p2_w=85, e2b_w=65, e2_w=50,
            boulon_u="M20", classe_boulon="8.8", filet="Oui", cat="B", mu_s=0.5, k_s=1, k_els=1.5,
            gamma_M1=1.0, gamma_M2n=1.1, gamma_M3s=1.1, combis=[{"nom": "ELU", "N": -150.0, "V": 150.0, "M": 200.0}])

# ---------------------------------------------------------------- SCI P358, §6.9, exemple 3 (joint de poteau)
P358 = dict(defaults(), profil_P=PERSO, hP_u=254.1, bP_u=254.6, twP_u=8.6, tfP_u=14.2, rP_u=12.7, nuance_P="S355", g_j=10, sym="Oui",
            dis_s=EXT, tpe_s=12, bpe_s=250, nuance_s="S275", nf_s="2", nr_s=4, e1_s=50, e1b_s=50, p1_s=80, w_s=150, t_fo=30,
            tp_w=8, hp_w=150, nuance_w="S275", nr_w=2, nc_w=2, p1_w=80, p2_w=80, e2b_w=50, e2_w=40,
            boulon_u="M24", classe_boulon="8.8", filet="Oui", cat="A", gamma_M1=1.0, gamma_M2n=1.1,
            combis=[{"nom": "ELU", "N": -1767.0, "V": 8.0, "M": 15.0}])

# ---------------------------------------------------------------- SSB05, annexe A (membrure IPE 330 tendue)
SSB05 = dict(defaults(), profil_P="IPE 330", nuance_P="S355", g_j=5, sym="Oui", dis_s=EXT, tpe_s=14, bpe_s=160, nuance_s="S355",
             nf_s="2", nr_s=3, e1_s=35, e1b_s=67.5, p1_s=70, w_s=100, tp_w=7, hp_w=270, nuance_w="S355", nr_w=3, nc_w=2,
             p1_w=95, p2_w=70, e2b_w=47.5, e2_w=35, boulon_u="M22", classe_boulon="10.9", filet="Non", cat="C", mu_s=0.5, k_s=1,
             gamma_M1=1.0, combis=[{"nom": "ELU", "N": 1567.4, "V": 0.0, "M": 0.0}])


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="SCI P398, exemple D.1 — joint d'une poutre 457 × 191 × 67 UKB S275 : M = 200 kN·m, V = 150 kN, "
                         "N = 150 kN de compression",
         inp=P398),
    dict(id="BM2",
         titre="SCI P358, §6.9 exemple 3 — joint de poteau sans contact : les pièces d'un couvre-joint sur fourrure",
         inp=P358),
    dict(id="BM3", titre="SSB05, annexe A — joint d'une membrure IPE 330 tendue (N = 1567,4 kN), catégorie C : les semelles",
         inp=SSB05),
]
