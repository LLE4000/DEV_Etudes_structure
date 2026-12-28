# -*- coding: utf-8 -*-
"""LES ARMATURES que plusieurs modules proposent — écrites une fois (migration, étape 4, 28/12/2026).

    NUANCES               f_yk (N/mm²) : B400 et B500 — la poutre, la dalle, la prédalle, les ancrages, les données béton
    DIAMETRES_COURANTS    Ø (mm) : les barres de la poutre, de la dalle et de la prédalle
    DIAMETRES_EN_10080    Ø (mm) : la série des aciers à béton (EN 10080 ; NBN A 24-302) — le taux d'armature et les
                          fondations de grue
    MASSE_VOLUMIQUE       7 850 kg/m³ (EN 1992-1-1 §3.2.7(3)) — le taux d'armature de la poutre, les aciers d'armature

La SÉRIE des diamètres est celle du tableau des armatures du bureau (``beton/armatures/tableau.DIAMETRES`` : douze
diamètres, de 6 à 40 mm, et sa masse volumique à lui, 7 860 kg/m³ — l'en-tête de son image). Une liste propre à UN module
reste chez lui, avec sa raison (les étriers et les armatures latérales de la poutre, les cadres du taux d'armature, les
barres d'une nappe de dalle, les renforts du générateur SAF). Les tableaux de la NIT 260 (ancrages) et la gamme publiée
d'un producteur gardent les diamètres de LEUR source.

``tests/test_bibliotheques_sources.py`` fige chaque liste — contenu et ordre —, vérifie que toutes celles que le site
propose sont prises dans la série, et refuse qu'une liste commune soit réécrite dans un module. Ce fichier n'importe
rien : un module qui ne veut qu'une liste ne charge pas le moteur du tableau des armatures.
"""
NUANCES = (400, 500)
DIAMETRES_COURANTS = (6, 8, 10, 12, 16, 20, 25, 32, 40)
DIAMETRES_EN_10080 = (6, 8, 10, 12, 14, 16, 20, 25, 28, 32, 40)
MASSE_VOLUMIQUE = 7850.0
