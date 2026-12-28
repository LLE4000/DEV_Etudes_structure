# -*- coding: utf-8 -*-
"""LES CLASSES DE BÉTON du site — leur seule source (migration, étape 4, 28/12/2026).

Deux choses, et rien d'autre :

1. LE LECTEUR de ``beton_classes.json`` (racine du dépôt) : le tableau du BUREAU — pour chaque classe, f_ck et
   f_ck,cube, et les coefficients de sa méthode (τ_lim, α_b, μ pour B500 et B400). Tout le site passe par lui : la
   poutre, la dalle et la prédalle, leurs notes PDF, les charges sur plancher, les données béton. Avant, cinq fichiers
   ouvraient le tableau chacun pour soi.

       lues()    le tableau, lu UNE fois — en lecture seule : qui le modifie le modifie pour tout le site
       table()   une copie, que l'appelant peut modifier

2. LES NOMS des classes de résistance du tableau 3.1 de l'EN 1992-1-1 (``ec2.CLASSES_3_1``, C12/15 à C90/105), et les
   listes que les modules y choisissent : une liste de classes ne s'écrit plus à la main, elle se désigne par ses deux
   bouts — ``plage("C20/25", "C50/60")``.

       nom(fck, fck_cube)          « C30/37 »
       NOMS_3_1                    les quatorze noms, dans l'ordre du tableau
       RESISTANCES_3_1             {nom: (f_ck, f_ck,cube)} en MPa
       plage(premiere, derniere)   les noms du tableau, de l'un à l'autre compris

``tests/test_bibliotheques_sources.py`` fige le contenu et l'ordre de chaque liste, lie le tableau du bureau au
tableau 3.1, et refuse un second lecteur du fichier.

Bibliothèque standard seule : le module tourne dans le navigateur (Pyodide).
"""
import copy
import functools
import json
import os

from . import ec2 as EC

CHEMIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "beton_classes.json")
FICHIER = os.path.basename(CHEMIN)


# ============================================================ le tableau du bureau
@functools.lru_cache(maxsize=1)
def lues() -> dict:
    """Le tableau du bureau, lu une fois : ``{"C30/37": {"fck", "fck_cube", "tau_lim", "alpha_b", "mu_a500",
    "mu_a400"}, …}``. En LECTURE SEULE."""
    with open(CHEMIN, "r", encoding="utf-8") as f:
        return json.load(f)


def table() -> dict:
    """Une copie du tableau du bureau : la modifier ne touche pas ce que le site calcule."""
    return copy.deepcopy(lues())


# ============================================================ les noms du tableau 3.1
def nom(fck, fck_cube) -> str:
    """Le nom d'une classe de résistance : « C30/37 » (f_ck sur cylindre / f_ck,cube sur cube, en MPa)."""
    return f"C{fck}/{fck_cube}"


RESISTANCES_3_1 = {nom(fck, cube): (fck, cube) for fck, cube in EC.CLASSES_3_1}
NOMS_3_1 = tuple(RESISTANCES_3_1)


def plage(premiere: str, derniere: str) -> tuple:
    """Les classes du tableau 3.1, de ``premiere`` à ``derniere`` comprises, dans l'ordre du tableau."""
    return NOMS_3_1[NOMS_3_1.index(premiere):NOMS_3_1.index(derniere) + 1]
