# -*- coding: utf-8 -*-
"""Poutre en béton armé (méthode du bureau) : le calcul extrait de l'écran Streamlit ``modules/poutre.py`` v2.40,
retiré le 27/12/2026 — ``tests/test_poutre_moteur.py`` garde ce que ce moteur donnait ce jour-là, quand il avait la parité avec l'écran (parité gelée).

    from beton.poutre import moteur
    res = moteur.verifier(moteur.nouvelle_poutre())

- ``entree``    : listes et valeurs par défaut du module, classes de béton, normalisation ;
- ``geometrie`` : position des lits, centre de gravité, aires, étriers ;
- ``moteur``    : calcul des sections, vérifications, sélecteur d'armatures — et le FORMAT complet
  (entrée, sortie) dans sa docstring.
"""
from .moteur import (  # noqa: F401 — l'API
    candidats_armatures,
    classes_beton,
    nom_section_suivant,
    normaliser,
    nouvelle_poutre,
    nouvelle_section,
    verifier,
)
