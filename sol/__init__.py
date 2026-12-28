# -*- coding: utf-8 -*-
"""Rigidité du sol (coefficient de réaction de Winkler) : le calcul de l'écran Streamlit ``modules/rigidite_sol.py``
v5.0, retiré le 27/12/2026 — ``tests/test_sol_moteur.py`` garde ce que ce paquet donnait ce jour-là, quand il avait la
parité avec l'écran (parité gelée).

- ``base``     : la base des sols ;
- ``theorie``  : diffusion de Boussinesq/Newmark, tassement par tranches, Robertson ;
- ``imports``  : lecture des essais GEF et CSV, exports CSV (sans les PDF) ;
- ``rigidite`` : ce que l'ÉCRAN fait de ces briques — sondages et couches, préremplissage par type de sol, import d'un
  essai, k encadré et zoné, enveloppe, panneau SCIA, données des graphiques, et les cinq autres modes de l'écran
  (vérification rapide, théories, abaque, plat en béton) — avec son format complet dans sa docstring.

Bibliothèque standard seule : le paquet se charge et calcule dans le navigateur (Pyodide).
"""
