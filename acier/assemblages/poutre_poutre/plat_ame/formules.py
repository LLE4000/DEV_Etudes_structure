# -*- coding: utf-8 -*-
"""Formules et substitutions numériques des vérifications du plat d'âme.

Chaque vérification imprime : sa formule générale, ses valeurs introduites
(``vals`` composées par le moteur — jamais recalculées ici), puis la ligne
« η = Ed/Rd = … ». Un test recompose la ligne du taux et vérifie qu'elle
correspond à ``eta`` du moteur."""
from acier.formats import F, pct
from acier.assemblages import ed_saisi as ES


def textes(R, c):
    """Les lignes imprimées pour la vérification ``c``."""
    nd = 3 if c.unit == "-" else 2
    un = "" if c.unit == "-" else " " + c.unit
    out = [c.formula]
    if c.vals:
        out.append(c.vals)
    # (lot DH, étape 4, R10) l'Ed que le moteur nomme saisi s'écrit tel que saisi (``ES.ed``)
    out.append("η = " + ES.ed(c, nd) + un + " / " + F(c.Rd, nd) + un + " = " + pct(c.eta, 1)
               + (" ≤ 100 %" if c.ok else " > 100 %"))
    return out
