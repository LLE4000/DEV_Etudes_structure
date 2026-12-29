# -*- coding: utf-8 -*-
"""γM1 des assemblages : le déversement du plat d'âme long, le flambement d'un couvre-joint comprimé entre ses boulons.

UNE valeur par défaut pour tout le site : celle de l'annexe belge, lue sur le texte (NBN EN 1993-1-1 ANB:2018, 6.1(1)B) et
écrite une seule fois, dans la table des barres (``acier/barre/parametres.py``). Jusqu'au 24/12/2026, le plat d'âme, le plat
sur poteau et le joint par éclisses écrivaient 1,10, de mémoire, sous le nom de la même annexe
(docs/assemblages/ECARTS_ET_CORRECTIONS.md § 11). Une note enregistrée garde la valeur qu'elle porte.
"""
from acier.assemblages import ed_saisi as ES
from acier.barre import parametres as PA
from acier.js import N

DEFAUT = PA.valeur("gamma_M1")
AIDE = PA.PARAMETRES["gamma_M1"]["source"] + " : " + ES.saisie(DEFAUT, 2) + "."


def mention(cle: str, valeur) -> str:
    """« (ANB) » derrière un coefficient (``cle`` : « gamma_M0 », « gamma_M1 »), dans les hypothèses d'une note : le nom de l'annexe
    ne suit que SA valeur. Une autre — saisie, ou gardée par une note d'avant — s'écrit seule."""
    return " (ANB)" if N(valeur) == PA.valeur(cle) else ""


def texte(gamma_M1) -> str:
    """« γM1 = 1,00 (ANB) » (``mention``)."""
    return "γM1 = " + ES.saisie(N(gamma_M1), 2) + mention("gamma_M1", gamma_M1)
