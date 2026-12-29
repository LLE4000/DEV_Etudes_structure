# -*- coding: utf-8 -*-
"""Les EXEMPLES des doubles cornières (poutre sur poteau) que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/doubles_cornieres_poteau.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO
from .entrees import APPUI_AILE, APPUI_AME, NAT_TYING

# --- les données de l'exemple publié, reprises telles quelles du module
# --- poutre–poutre, SUPPORT remplacé : un poteau PERSO dont l'aile a
# --- l'épaisseur de l'âme support de l'exemple (15 mm) et sa nuance (S275).
# --- Aucune des seize valeurs publiées ne dépend du support ; hP, bP, twP et
# --- rP ne servent qu'au dessin, au gauge minimal et — en cas (b) — au
# --- cisaillement local, inactif ici.
WE = dict(appui=APPUI_AILE,
          profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275", nuance_C="S275",
          profil_P=PERSO, hP_u=300, bP_u=300, twP_u=11, tfP_u=15, rP_u=27, nuance_P="S275",
          d_nt=0, d_nb=0, l_n=0, g_h=10, boulon_u="M20", classe_boulon="8.8", z_C=50, e2b_u=40,
          corn_u=PERSO, k1_u=90, k2_u=90, kt_u=10, kr_u=11, V_Ed=450, LC_u=430,
          n1S_u=6, n2S_u=1, p1S_u=70, e1S_u=40, n1P_u=6, n2P_u=1, p1P_u=70, e1P_u=40, gA_u=50)
# tying de l'exemple publié : l'ancre des modes 1 / 2 / 3
WE_T = dict(WE, N_Ed=370, nuance_C=PERSO, fy_u=430, fu_u=430, bw_u=0.85, gamma_M0=1.1, gamma_M2=1.1)

# --- BM2 : le cas par défaut (appui sur l'aile) — aucune entrée à forcer
BM2 = {}
# --- BM3 : appui sur l'aile, TYING NEd = 300 kN
BM3 = dict(N_Ed=300, nat_N=NAT_TYING)
# --- BM4 : appui dans l'âme, L90×90×9 (une L100 ne passe pas)
BM4 = dict(appui=APPUI_AME, corn_u="L90x90x9")


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="HÉRITAGE — §4.4 Worked Example: Angle Web Cleats sur un POTEAU (appui sur "
                         "l'aile), VEd = 450 kN, p. 5-68 à 5-77",
         inp=WE),
    dict(id="BM1'", titre="HÉRITAGE — TYING du même exemple publié (p. 5-78/79) : l'ANCRE des modes "
                          "1 / 2 / 3 du tronçon en T, la formule même que l'AILE DU POTEAU réutilise. "
                          "Le guide applique fu/γMu : reproduit avec un acier de cornière PERSO "
                          "fy = fu = 430 MPa et γM0 = γM2 = 1,1",
         inp=WE_T),
    dict(id="BM2", titre="Cas (a) AILE — le cas par défaut du module : le côté poteau n'apporte que "
                         "la PRESSION DIAMÉTRALE de l'aile (t = tfP), sans pince d'extrémité verticale",
         inp=BM2),
    dict(id="BM3", titre="Cas (a) TYING, NEd = 300 kN — le tronçon en T des ailes A et celui de "
                         "l'AILE DU POTEAU : les CORNIÈRES gouvernent (rapport 1,915)",
         inp=BM3),
    dict(id="BM4", titre="Cas (b) ÂME DU POTEAU — 2 L90×90×9 : une L100 NE PASSE PAS "
                         "(4,3 + 100 = 104,3 > 104 mm), une L90 passe (94,3 mm)",
         inp=BM4),
]
