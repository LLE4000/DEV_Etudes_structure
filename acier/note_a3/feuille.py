# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la FEUILLE (une responsabilité : le papier, ses marges, ses trois colonnes, et ce
qu'on y écrit).

Décisions du propriétaire du 10/12/2026 (A3 paysage pour tout le document : garde, récapitulatif, calcul, plan de
principe) et du 12/12/2026 (« dans la note de calcul, il y a trois colonnes ») : sur la page 1, à gauche la colonne
GRISE du dessin, puis deux colonnes de calcul encadrées ; une page de suite n'a pas de colonne grise : trois colonnes
de calcul sur toute la largeur.

Décision du 13/12/2026 (les moments en « kNm » dans toutes les notes acier) : le kit écrit sur une ``Ecriture`` — la
toile du client (``ndc_pdf.kit.Doc``) dont chaque texte passe par la règle des unités du kit
(``developpement.unites``) ; les écrans n'en savent rien."""
from reportlab.lib.pagesizes import A3, landscape

from acier.note_a3.developpement import unites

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


class Ecriture:
    """La toile ``d`` telle que le kit y écrit : chaque texte écrit (``t``), mesuré (``w``), replié (``wrap``) ou
    raccourci (``fit``) l'est avec les unités de l'A3 (``developpement.unites`` : « kN·m » → « kNm », « MPa » →
    « N/mm² ») — la mesure et le dessin lisent le même texte ; le reste de la toile passe tel quel. Les dessins peints
    en SVG (``ndc_pdf.svg``) écrivent sur la toile brute : leur client leur applique la même règle."""

    def __init__(self, d):
        self._d = d

    def __getattr__(self, nom):
        return getattr(self._d, nom)

    def t(self, x, y, s, *a, **k):
        return self._d.t(x, y, unites(s), *a, **k)

    def w(self, s, *a, **k):
        return self._d.w(unites(s), *a, **k)

    def wrap(self, s, *a, **k):
        return self._d.wrap(unites(s), *a, **k)

    def fit(self, s, *a, **k):
        return self._d.fit(unites(s), *a, **k)


def ecriture(d):
    """``d`` sous la règle des unités de l'A3 (``Ecriture``), une seule fois."""
    return d if isinstance(d, Ecriture) else Ecriture(d)
