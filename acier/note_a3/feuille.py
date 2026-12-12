# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la FEUILLE (une responsabilité : le papier, ses marges, ses trois colonnes).

Décisions du propriétaire du 10/12/2026 (A3 paysage pour tout le document : garde, récapitulatif, calcul, plan de
principe) et du 12/12/2026 (« dans la note de calcul, il y a trois colonnes ») : sur la page 1, à gauche la colonne
GRISE du dessin, puis deux colonnes de calcul encadrées ; une page de suite n'a pas de colonne grise : trois colonnes
de calcul sur toute la largeur."""
from reportlab.lib.pagesizes import A3, landscape

A3L = landscape(A3)          # le papier de TOUT le document A3 (garde, récapitulatif, notes, plans)
M = 22                       # la marge de la charte (celle du bandeau des notes A4)
BAS = 40                     # le bas du corps ; au-dessous, les deux lignes du pied
GAP = 14                     # entre deux colonnes
L_GAUCHE = 318               # la colonne grise : le dessin
PAD = 9                      # le retrait du contenu dans un cadre


def colonnes_calcul(W):
    """``(xs, largeur)`` des deux colonnes de calcul de la page 1 (``W`` : la largeur de la page)."""
    w_c = (W - 2 * M - L_GAUCHE - 2 * GAP) / 2
    return [M + L_GAUCHE + GAP, M + L_GAUCHE + GAP + w_c + GAP], w_c


def colonnes_suite(W):
    """``(xs, largeur)`` des trois colonnes de calcul d'une page de suite."""
    w3 = (W - 2 * M - 2 * GAP) / 3
    return [M + j * (w3 + GAP) for j in range(3)], w3
