# -*- coding: utf-8 -*-
"""Les EXEMPLES du plat d'âme (poutre sur poutre) que l'écran propose de charger (rubrique « Options ») : pour chacun,
son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs à la
main, le rejeu — est dans ``tests/bancs_assemblages/plat_ame.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO

WE = dict(profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275",
          profil_P=PERSO, hP_u=800, bP_u=300, twP_u=15, tfP_u=30, rP_u=27, nuance_P="S275",
          nuance_pl="S275", d_top=60, d_nt=0, d_nb=0, l_n=0, g_h=10, z_C=50,
          hp_u=360, tp_u=10, bp_u=160, boulon_u="M20", classe_boulon="8.8",
          n1_u=5, n2_u=2, p1_u=70, p2_u=60, e1_u=40, e2b_u=40, V_Ed=350, gamma_M1=1.0)

# Exemple 1 du SCI P358 (plats d'âme, p. 137-153) : deux poutres S275 grugées (50 × 110) sur l'âme d'une
# 610×229×140 UKB, plats de 10 mm S275, M20 8.8, p1 = 70, e1 = 40, e2,b = 40, gh = 10, soudures de 8 mm (a = 5,6).
# Le matériau du guide EST la table du site ; γM2 des sections nettes (1,1) et γM1 (1,0) sont ceux de l'annexe
# britannique, repris pour comparer les valeurs imprimées.
_SCI_P = dict(profil_P=PERSO, hP_u=617.2, bP_u=230.2, twP_u=13.1, tfP_u=22.1, rP_u=12.7, nuance_P="S275")
_SCI_C = dict(nuance_pl="S275", d_top=0, d_nt=50, d_nb=0, l_n=110, g_h=10, z_C=50, tp_u=10, boulon_u="M20", classe_boulon="8.8",
              p1_u=70, p2_u=60, e1_u=40, e2b_u=40, gamma_M1=1.0, gamma_M2n=1.1, a_w=5.6)
SCI_1A = dict(_SCI_P, profil_S=PERSO, hS_u=412.8, bS_u=179.5, twS_u=9.5, tfS_u=16.0, rS_u=10.2, nuance_S="S275",
              n1_u=4, n2_u=1, hp_u=290, bp_u=100, V_Ed=200, **_SCI_C)
SCI_1B = dict(_SCI_P, profil_S=PERSO, hS_u=533.1, bS_u=209.3, twS_u=10.1, tfS_u=15.6, rS_u=12.7, nuance_S="S275",
              n1_u=5, n2_u=2, hp_u=360, bp_u=160, V_Ed=350, **_SCI_C)


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="§3.4 Worked Example: Fin Plate — VEd = 350 kN, 2 files de boulons, z = 80 mm, "
                         "p. 5-38 à 5-45",
         inp=WE),
    dict(id="BM2", titre="SCI P358, plats d'âme, exemple 1 — poutre 406×178×74 UKB grugée, UNE file, "
                         "VEd = 200 kN, plat 290 × 100 × 10",
         inp=SCI_1A),
    dict(id="BM3", titre="SCI P358, plats d'âme, exemple 1 — poutre 533×210×92 UKB grugée, DEUX files, "
                         "VEd = 350 kN, plat 360 × 160 × 10 : grugeage court (xN = 10 mm < 2d)",
         inp=SCI_1B),
    dict(id="BM4", titre="SCI P358, Table 5.2 — coefficient de déversement χLT du plat long (expression 6.56 de "
                         "l'EN 1993-1-1, αLT = 0,76)",
         inp={}),
]
