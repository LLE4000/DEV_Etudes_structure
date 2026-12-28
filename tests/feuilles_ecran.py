# -*- coding: utf-8 -*-
"""Une feuille du site telle que le NAVIGATEUR l'applique, pour les suites qui y lisent une taille, une graisse ou une
famille de police.

Depuis le 28/12/2026 (charte de l'écran, ``docs/site/CHARTE_GRAPHIQUE.md``) une feuille écrit le NOM d'un jeton —
``font-size: var(--t-texte)`` —, plus sa valeur. Une suite qui lie une taille de l'écran à une constante du moteur, ou
qui tient une règle au mot près, doit lire la VALEUR : ``appliquee`` remplace chaque jeton de la typographie par la
sienne (``outils/charte_ecran.resolue`` — le remplacement est exact : un jeton n'a qu'une valeur, la garde
``tests/test_charte_ecran.py`` le tient).

    import feuilles_ecran as FE
    texte = FE.appliquee(open(".../site/web/css/etabli.css").read())
"""
import importlib.util
import os

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("charte_ecran", os.path.join(RACINE, "outils", "charte_ecran.py"))
CHARTE_ECRAN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHARTE_ECRAN)
JETONS = CHARTE_ECRAN.jetons(CHARTE_ECRAN.lire(CHARTE_ECRAN.CHARTE, RACINE))


def appliquee(texte: str) -> str:
    """Le texte d'une feuille, chaque ``var(--jeton)`` de la typographie remplacé par la valeur du jeton."""
    return CHARTE_ECRAN.resolue(texte, JETONS)
