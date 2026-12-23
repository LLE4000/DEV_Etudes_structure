# -*- coding: utf-8 -*-
"""Le signe « − » des nombres que le moteur de la SAF écrit (lot DH, étape 4, reliquat 38 — décision du bureau du
19/12/2026) : « -5,0 » devient « −5,0 », un zéro n'a pas de signe.

COPIE NOMMÉE de ``acier.ecriture.signe`` : le moteur de la SAF ne charge que la bibliothèque standard et ses paquets
(saf, grues, beton) — tests/test_saisies_beton.py les lie, texte par texte."""

MOINS = "\u2212"                        # le signe moins (U+2212) : jamais le trait d'union


def signe(s: str) -> str:
    """Le trait d'union d'un nombre écrit (« -1,50 ») devient le signe moins « − » ; un zéro n'a pas de signe (« -0,00 »
    s'écrit « 0,00 ») ; un texte qui ne commence pas par « - » est rendu tel quel."""
    if not s.startswith("-"):
        return s
    return s[1:] if not s.strip("-0,") else MOINS + s[1:]
