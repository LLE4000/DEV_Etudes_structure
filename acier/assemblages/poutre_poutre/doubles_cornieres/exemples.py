# -*- coding: utf-8 -*-
"""Les EXEMPLES des doubles cornières (poutre sur poutre) que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/doubles_cornieres.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO, ORI_S

IPEA = dict(profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275", nuance_C="S275",
            profil_P=PERSO, hP_u=800, bP_u=300, twP_u=15, tfP_u=30, rP_u=27, nuance_P="S275", d_top=60,
            d_nt=0, d_nb=0, l_n=0, g_h=10, boulon_u="M20", classe_boulon="8.8", z_C=50, e2b_u=40)


def mix(*ds):
    o = {}
    for d in ds:
        o.update(d)
    return o


BM1 = mix(IPEA, dict(corn_u=PERSO, k1_u=90, k2_u=90, kt_u=10, kr_u=11, V_Ed=450, LC_u=430, n1S_u=6, n2S_u=1,
                     p1S_u=70, e1S_u=40, n1P_u=6, n2P_u=1, p1P_u=70, e1P_u=40, gA_u=50))
BM4 = mix(IPEA, dict(corn_u=PERSO, k1_u=160, k2_u=90, kt_u=10, kr_u=11, orient=ORI_S, V_Ed=350, LC_u=360,
                     n1S_u=5, n2S_u=2, p1S_u=70, p2_S=60, e1S_u=40, n1P_u=5, n2P_u=1, p1P_u=70, e1P_u=40, gA_u=50))


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="§4.4 Worked Example: Angle Web Cleats – effort tranchant VEd = 450 kN, p. 5-68 à 5-77",
         inp=BM1),
    dict(id="BM2", titre="§4.4 même exemple – résistances en traction (tying FEd = 370 kN), p. 5-80 à 5-82. Le guide utilise γMu = 1,1 sur fu : reproduit avec γM2 (sections nettes) = 1,1",
         inp=mix(BM1, dict(N_Ed=370, gamma_M2n=1.1))),
    dict(id="BM3", titre="§4.4 même exemple – tronçon en T équivalent des cornières (tying), p. 5-78 à 5-79. Le guide utilise fu/γMu : reproduit avec un acier de cornière personnalisé fy = fu = 430 MPa et γM0 = γM2 = 1,1",
         inp=mix(BM1, dict(N_Ed=370, nuance_C=PERSO, fy_u=430, fu_u=430, bw_u=0.85, gamma_M0=1.1, gamma_M2=1.1))),
    dict(id="BM4", titre="§3.4 Worked Example: Fin Plate (VEd = 350 kN, 2 files de boulons, z = 80 mm), p. 5-38 à 5-45 – transposé : le plat de 10 mm (1 plan de cisaillement) est remplacé par 2 cornières de 10 mm (2 plans) ; les valeurs de la source relatives au plat et aux boulons sont multipliées par 2, celles de l'âme sont inchangées",
         inp=BM4),
]
