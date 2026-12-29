# -*- coding: utf-8 -*-
"""Les EXEMPLES du plat d'âme (poutre sur poteau) que l'écran propose de charger (rubrique « Options ») : pour chacun,
son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs à la
main, le rejeu — est dans ``tests/bancs_assemblages/plat_ame_poteau.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from acier.bibliotheques import PERSO
from .entrees import APPUI_AILE, APPUI_AME

# --- les données de l'exemple publié, reprises telles quelles du module
# --- poutre–poutre, SUPPORT remplacé : un poteau PERSO dont l'aile a
# --- l'épaisseur de l'âme support de l'exemple (15 mm) et sa nuance (S275).
# --- Aucune des dix valeurs publiées ne dépend du support : hP, bP, twP et
# --- rP sont donc libres (ils ne servent qu'au dessin et, en cas (b), au
# --- cisaillement local — inactif ici).
WE = dict(appui=APPUI_AILE,
          profil_S=PERSO, hS_u=547, bS_u=210, twS_u=9, tfS_u=15.7, rS_u=24, nuance_S="S275",
          profil_P=PERSO, hP_u=300, bP_u=300, twP_u=11, tfP_u=15, rP_u=27, nuance_P="S275",
          nuance_pl="S275", d_nt=0, d_nb=0, l_n=0, g_h=10, z_C=50,
          hp_u=360, tp_u=10, bp_u=160, boulon_u="M20", classe_boulon="8.8",
          n1_u=5, n2_u="2", p1_u=70, p2_u=60, e1_u=40, e2b_u=40, V_Ed=350, gamma_M1=1.0)

# --- BM2 : le cas par défaut (appui sur l'aile) — aucune entrée à forcer
BM2 = {}
# --- BM3 : appui dans l'âme, variante b1 (about au-delà des bouts d'aile)
BM3 = dict(appui=APPUI_AME, g_h=155, bp_u=245)
# --- BM3' : le même, redimensionné
BM3P = dict(appui=APPUI_AME, g_h=155, boulon_u="M24", n1_u=5, n2_u="2", p1_u=60,
            p2_u=60, hp_u=320, tp_u=12, bp_u=295)
# --- BM4 : appui dans l'âme, about au contact (la poutre passe entre les ailes)
BM4 = dict(appui=APPUI_AME)

# Exemple 2 du SCI P358 (plats d'âme, p. 152-159) : chaînage de 175 kN, poutre 406×178×74 UKB S275 sur l'ÂME d'un
# poteau 305×305×137 UKC S275, plat 290×100×10, 4 M20 8.8 sur une file, soudures de 8 mm (a = 5,6).
SCI_2 = dict(appui=APPUI_AME, profil_P=PERSO, hP_u=320.5, bP_u=309.2, twP_u=13.8, tfP_u=21.7, rP_u=15.2, nuance_P="S275",
             profil_S=PERSO, hS_u=412.8, bS_u=179.5, twS_u=9.5, tfS_u=16.0, rS_u=10.2, nuance_S="S275",
             nuance_pl="S275", d_nt=0, d_nb=0, l_n=0, g_h=10, z_C=50, hp_u=290, tp_u=10, bp_u=100, boulon_u="M20",
             classe_boulon="8.8", n1_u=4, n2_u=1, p1_u=70, e1_u=40, e2b_u=40, a_w=5.6, V_Ed=0, N_Ed=175,
             nat_N="Tying (accidentel)", gamma_Mu=1.1, gamma_M2n=1.1)


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="BM1", titre="HÉRITAGE — §3.4 Worked Example: Fin Plate sur un POTEAU (appui sur l'aile), "
                         "VEd = 350 kN, 2 files de boulons, z = 80 mm, p. 5-38 à 5-45",
         inp=WE),
    dict(id="BM2", titre="Cas (a) AILE — le cas par défaut du module : aucune vérification locale de "
                         "l'aile, le groupe « Poteau porteur » est VIDE",
         inp=BM2),
    dict(id="BM3", titre="Cas (b) ÂME, variante b1 (la poutre reste au-delà des bouts d'aile) — "
                         "l'attache NE PASSE PAS : deux taux au-dessus de 1",
         inp=BM3),
    dict(id="BM3'", titre="Cas (b) ÂME, variante b1 REDIMENSIONNÉE — les deux taux de l'étude "
                          "reviennent sous 1 ; l'outil trouve DEUX autres défauts, voir les deux "
                          "dernières lignes",
         inp=BM3P),
    dict(id="BM4", titre="Cas (b) ÂME, about au contact de l'âme (b0 / b2) — tous les taux de BM2 "
                         "reviennent, et le cisaillement local de l'âme du poteau s'ajoute",
         inp=BM4),
    dict(id="BM5", titre="SCI P358, plats d'âme, exemple 2 — CHAÎNAGE de 175 kN sur l'ÂME d'un poteau "
                         "305×305×137 UKC : plat, boulons, âme portée et âme du poteau hors de son plan",
         inp=SCI_2),
]
