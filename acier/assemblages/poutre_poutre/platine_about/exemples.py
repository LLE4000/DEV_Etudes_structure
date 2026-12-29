# -*- coding: utf-8 -*-
"""Les EXEMPLES de la platine d'about (poutre sur poutre) que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/platine_about.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO
from .entrees import NAT_TYING

# Exemple publié : IPE A 550 S275 portée ; l'exemple ne définit PAS
# l'élément porteur — âme de 15 mm S275 retenue (celle du benchmark du plat
# d'âme), sans effet sur les valeurs comparées. e1 = 40 et p1 = 70 sont
# reconstitués de hp = 430 et de 6 rangées (40 + 5 × 70 + 40).
WE = dict(profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275",
          profil_P=PERSO, hP_u=800, bP_u=300, twP_u=15, tfP_u=30, rP_u=27, nuance_P="S275",
          nuance_pl="S275", d_top=60, d_nt=0, d_nb=0, l_n=0, z_C=50,
          hp_u=430, tp_u=12, bp_u=200, boulon_u="M20", classe_boulon="8.8",
          n1_u=6, p1_u=70, e1_u=40, p3_u=140, a_w=5.6,
          V_Ed=550, N_Ed=275, nat_N=NAT_TYING, gamma_Mu=1.1)

# Exemple 1 du SCI P358 (platines d'about, p. 32-43) : deux poutres S275 grugées (50 × 110) sur l'âme d'une
# 610×229×140 UKB, platines 200 mm de large, M20 8.8, p3 = 140, e1 = 40, p1 = 70, soudures de 6 mm (a = 4,24).
# Le matériau du guide (S275 : fy 275 / 265 au-delà de 16 mm, fu 410, βw 0,85) EST la table du site ; seul
# γM2 des sections nettes est celui de l'annexe britannique (1,1), repris ici pour comparer les valeurs imprimées.
_SCI_P = dict(profil_P=PERSO, hP_u=617.2, bP_u=230.2, twP_u=13.1, tfP_u=22.1, rP_u=12.7, nuance_P="S275")
_SCI_C = dict(nuance_pl="S275", boulon_u="M20", classe_boulon="8.8", p1_u=70, e1_u=40, p3_u=140, bp_u=200, a_w=4.24,
              d_top=0, d_nt=50, d_nb=0, l_n=110, z_C=50, gamma_M2n=1.1)
SCI_1A = dict(_SCI_P, profil_S=PERSO, hS_u=412.8, bS_u=179.5, twS_u=9.5, tfS_u=16.0, rS_u=10.2, nuance_S="S275",
              n1_u=4, hp_u=290, tp_u=10, V_Ed=340, **_SCI_C)
SCI_1B = dict(_SCI_P, profil_S=PERSO, hS_u=533.1, bS_u=209.3, twS_u=10.1, tfS_u=15.6, rS_u=12.7, nuance_S="S275",
              n1_u=6, hp_u=430, tp_u=12, V_Ed=550, **_SCI_C)


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="§2.4 Worked Example: Partial depth end plate — VEd = 550 kN et force de "
                         "chaînage (tying) 275 kN, platine 430 × 200 × 12 S275, 12 boulons M20 8.8",
         inp=WE),
    dict(id="BM2", titre="SCI P358, platines d'about, exemple 1 — poutre 406×178×74 UKB grugée, VEd = 340 kN, "
                         "platine 290 × 200 × 10, 8 boulons M20 8.8",
         inp=SCI_1A),
    dict(id="BM3", titre="SCI P358, platines d'about, exemple 1 — poutre 533×210×92 UKB grugée, VEd = 550 kN, "
                         "platine 430 × 200 × 12, 12 boulons M20 8.8",
         inp=SCI_1B),
]
