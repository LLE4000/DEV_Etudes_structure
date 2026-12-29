# -*- coding: utf-8 -*-
"""Les EXEMPLES de la platine d'about (poutre sur poteau) que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/platine_about_poteau.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO
from .entrees import APPUI_AILE, APPUI_AME, NAT_TYING

# Exemple 2 du SCI P358 (platines d'about, p. 44-49) : chaînage de 175 kN, poutre 406×178×74 UKB S275 sur l'ÂME d'un
# poteau 305×305×137 UKC S275, platine 290×150×10, 4 rangées × 2 M20 8.8, p3 = 90, soudures de 6 mm (a = 4,24).
SCI_2 = dict(appui=APPUI_AME, profil_P=PERSO, hP_u=320.5, bP_u=309.2, twP_u=13.8, tfP_u=21.7, rP_u=15.2, nuance_P="S275",
             profil_S=PERSO, hS_u=412.8, bS_u=179.5, twS_u=9.5, tfS_u=16.0, rS_u=10.2, nuance_S="S275",
             nuance_pl="S275", boulon_u="M20", classe_boulon="8.8", n1_u=4, p1_u=70, e1_u=40, p3_u=90, bp_u=150, hp_u=290,
             tp_u=10, a_w=4.24, d_nt=0, d_nb=0, l_n=0, z_C=50, V_Ed=0, N_Ed=175, nat_N=NAT_TYING, gamma_Mu=1.1, gamma_M2n=1.1)

# --- les données de l'exemple publié, reprises telles quelles du module
# --- poutre–poutre, SUPPORT remplacé : un poteau PERSO dont l'aile a
# --- l'épaisseur de l'âme support de l'exemple (15 mm) et sa nuance (S275).
# --- Aucune des neuf valeurs publiées ne dépend du support ; hP, bP, twP et
# --- rP ne servent qu'au dessin, au gauge et — en cas (b) — au cisaillement
# --- local (inactif ici).
WE = dict(appui=APPUI_AILE,
          profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275",
          profil_P=PERSO, hP_u=300, bP_u=300, twP_u=11, tfP_u=15, rP_u=27, nuance_P="S275",
          nuance_pl="S275", d_nt=0, d_nb=0, l_n=0, z_C=50,
          hp_u=430, tp_u=12, bp_u=200, boulon_u="M20", classe_boulon="8.8",
          n1_u=6, p1_u=70, e1_u=40, p3_u=140, a_w=5.6,
          V_Ed=550, N_Ed=275, nat_N=NAT_TYING, gamma_Mu=1.1)

# --- BM2 : le cas par défaut (appui sur l'aile) — aucune entrée à forcer
BM2 = {}
# --- BM3 : le cas par défaut en TYING (NEd = 250 kN seul, γMu = 1,1)
BM3 = dict(N_Ed=250, nat_N=NAT_TYING)
# --- BM4 : appui dans l'âme — platine 290 × 190 × 10, p3 = 110
BM4 = dict(appui=APPUI_AME, bp_u=190, p3_u=110)


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="HÉRITAGE — §2.4 Worked Example: Partial depth end plate sur un POTEAU (appui "
                         "sur l'aile), VEd = 550 kN et force de chaînage 275 kN",
         inp=WE),
    dict(id="BM2", titre="Cas (a) AILE — le cas par défaut du module : la pression diamétrale de l'aile "
                         "est la SEULE vérification du poteau à l'ELU",
         inp=BM2),
    dict(id="BM3", titre="Cas (a) TYING (NEd = 250 kN seul, γMu = 1,1) — les DEUX tronçons en T : "
                         "celui de la platine et celui de l'AILE DU POTEAU, le composant NEUF",
         inp=BM3),
    dict(id="BM4", titre="Cas (b) ÂME DU POTEAU — la platine 290 × 220 du cas (a) NE TIENT PAS entre les "
                         "congés (198 mm) : p3 = 110 et bp = 190",
         inp=BM4),
    dict(id="BM5", titre="SCI P358, platines d'about, exemple 2 — CHAÎNAGE de 175 kN sur l'ÂME d'un poteau "
                         "305×305×137 UKC : platine, âme portée et âme du poteau hors de son plan",
         inp=SCI_2),
]
