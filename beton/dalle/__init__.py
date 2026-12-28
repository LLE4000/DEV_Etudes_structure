# -*- coding: utf-8 -*-
"""Dalle en béton armé (méthode du bureau) : le calcul extrait de l'écran Streamlit ``modules/dalle.py`` v2.2 (dalle
bidirectionnelle), retiré le 27/12/2026 — ``tests/test_dalle_moteur.py`` garde ce que ce moteur donnait ce jour-là, quand il avait la parité avec l'écran (parité gelée).

    from beton.dalle import moteur
    res = moteur.verifier(moteur.nouvelle_dalle())

- ``entree``  : listes, bornes et valeurs par défaut de l'écran, classes de béton, normalisation ;
- ``moteur``  : couches (treillis, barres, n barres), centre de gravité, calcul des sections, vérifications, sélecteur
  de la nappe de base — et le FORMAT complet (entrée, sortie) dans sa docstring ;
- ``fichier`` : la lecture d'un fichier de l'écran Streamlit (« dalle_ba.json », migration v1 comprise).
La base des treillis soudés est ``beton/treillis.py`` (partagée avec les prédalles).
"""
from .moteur import (  # noqa: F401 — l'API
    candidats_base,
    classes_beton,
    nom_section_suivant,
    normaliser,
    nouvelle_dalle,
    nouvelle_section,
    verifier,
)
