# -*- coding: utf-8 -*-
"""LES NOMS D'AVANT — la table du routeur lue À L'ENVERS (migration, étape 4-B, 29/12/2026).

``api_web.routeur.RENOMMAGES`` donne, pour chaque clé d'état renommée ce jour-là, son chemin et son nom d'aujourd'hui ; le
routeur la lit dans UN sens : une note d'avant → les noms d'aujourd'hui. Ici, l'autre sens — un état d'aujourd'hui → la
même note telle qu'elle s'écrivait avant — par la même table et par elle seule. Deux usages :

- ``tests/test_cles_renommees.py`` y fabrique les notes d'avant qu'il fait relire au site ;
- les témoins qui ne se REFONT pas ont figé les noms d'avant — le gel de parité (``tests/parite_gelee`` : sa référence, les
  écrans Streamlit, n'existe plus). Ce qu'une suite leur présente porte donc ces noms-là ; les VALEURS, elles, sont celles
  du site d'aujourd'hui : un écart reste un écart.

Ce fichier n'est pas une suite (pas de « test_ » devant son nom) ; ``tests/test_cles_renommees.py`` le tient : l'aller et
le retour d'une note d'avant écrite à la main la rendent telle quelle.
"""
import copy

from api_web.routeur import RENOMMAGES

VALEURS = "assemblages/*/values"      # où pendent les saisies d'un assemblage, dans l'état du module


def noeuds(etat, parents):
    """Les dictionnaires au bout du chemin ``parents`` (« * » : chaque élément d'une liste) — le parcours de la table."""
    ns = [etat]
    for p in parents:
        ns = [x for n in ns if isinstance(n, list) for x in n] if p == "*" else [n[p] for n in ns if isinstance(n, dict) and p in n]
    return [n for n in ns if isinstance(n, dict)]


def lignes(module, sous=""):
    """[(parents, clé d'avant, nom d'aujourd'hui, le chemin tel que la table l'écrit)] du module ; avec ``sous``, les seules
    lignes qui pendent à ce chemin, ``parents`` comptés depuis lui."""
    tete = sous.split("/") if sous else []
    return [(c.split("/")[len(tete):-1], c.split("/")[-1], nom, c) for c, nom in RENOMMAGES[module].items()
            if c.split("/")[:len(tete)] == tete]


def d_avant(module, x, sous=""):
    """``x`` sous ses noms d'AVANT le 29/12/2026, chaque clé à sa place, les valeurs intactes (une copie) : ``x`` est un état
    du module ou, avec ``sous``, ce qui pend à ce chemin (``VALEURS`` : les saisies d'un assemblage, entières ou en partie)."""
    x = copy.deepcopy(x)
    for parents, cle, nom, _ in lignes(module, sous):
        for n in noeuds(x, parents):
            if nom in n:
                rendu = [(cle if k == nom else k, v) for k, v in n.items()]
                n.clear()
                n.update(rendu)
    return x


def saisies_d_avant(u):
    """Les saisies d'un assemblage (son ``values``, entier ou en partie) sous leurs noms d'avant."""
    return d_avant("assemblages", u, VALEURS)


def champ_d_avant(k):
    """Le nom d'avant d'UN champ d'assemblage (lui-même s'il n'a pas été renommé)."""
    return next(iter(saisies_d_avant({k: None})))
