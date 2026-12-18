# -*- coding: utf-8 -*-
"""Résistance des matériaux — les moteurs de la bibliothèque « Autres » (docs/site/BIBLIOTHEQUE_AUTRES.md) :

    rdm/poutres.py    formulaire de poutres droites (formules fermées, superposition, théorème des trois moments)
    rdm/plaques.py    plaques rectangulaires minces sous charge uniforme (séries de Navier et de Lévy, superposition)
    rdm/sections.py   caractéristiques d'une section quelconque (polygones, Huygens-Steiner, axes principaux)
    rdm/placement.py  la règle de place libre des textes d'un dessin (lot DH, K1.1) : celle des dessins du choix de profilé
                      et du croquis des soudures — sans écran ni police (la largeur d'un texte est donnée par l'appelant)

Aucun écran ici : l'écran (api_web/biblio_autres.py) choisit, compose et formate ce que ces moteurs calculent et nomment.
"""
