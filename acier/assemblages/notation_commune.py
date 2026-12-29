# -*- coding: utf-8 -*-
"""Ce que les fichiers de notation des assemblages ont en COMMUN.

Chaque ``notation.py`` garde ses textes : ses notations, sa légende, les titres de ses alertes. La LOGIQUE qui les lit
était recopiée à l'identique d'un fichier à l'autre ; elle est ici, une fois (migration, étape 5, 29/12/2026).
"""
import re

from acier.formats import F
from acier.assemblages import ed_saisi as ES


def premiere_phrase(txt):
    m = re.match(r"(.+?\.)(?:\s|$)", txt)
    return (m.group(1) if m else txt).rstrip(".")


def alertes(titres):
    """Les deux lectures d'une alerte, depuis les ``titres`` de l'assemblage (``TITRES_ALERTES``) :
    ``titre_alerte(a)`` et ``ligne_alerte(a, R)``."""

    def titre_alerte(a):
        if a.id.startswith("dist_"):
            return "Tab. 3.3 — " + a.msg.split(" : ", 1)[1].rstrip(".") if " : " in a.msg else a.msg
        return titres.get(a.id, a.msg)

    def ligne_alerte(a, R):
        """``(titre, détail)`` — le détail est la première phrase chiffrée, ou la
        ligne du Tableau 3.3 (valeur, limite)."""
        if a.id.startswith("dist_"):
            for x in R.dist:
                if x.alert == a.id:
                    if x.val < x.min - 0.001:
                        det = ES.nombre(x.val, 1) + " mm < " + F(x.kmin, 1) + "·d0 = " + F(x.min, 1) + " mm"
                    else:
                        det = ES.nombre(x.val, 1) + " mm > " + F(x.max, 0) + " mm"
                    return titre_alerte(a), det
        return titre_alerte(a), premiere_phrase(a.why) if a.why else ""

    return titre_alerte, ligne_alerte
