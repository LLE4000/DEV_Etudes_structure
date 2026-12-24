# -*- coding: utf-8 -*-
"""Le FROTTEMENT des boulons précontraints (catégories B et C) : l'avis d'un μ au-dessus du Tableau 3.7 — une seule
source pour les assemblages boulonnés (24/12/2026 ; docs/assemblages/ECARTS_ET_CORRECTIONS.md §10).

EN 1993-1-8 §3.9.1(1) : μ vient du Tableau 3.7 (0,5 à 0,2 selon la classe de la surface) ou d'essais. L'écran refuse une
valeur hors de ]0 ; 1] (``api_web/assemblages.py``) ; entre 0,5 et 1, elle est admise et l'attache le dit. Le calcul ne
change pas.

Pur : bibliothèque standard seulement."""
from acier.assemblages import ed_saisi as ES

MU_TABLEAU = 0.5                 # la plus grande valeur du Tableau 3.7 (surfaces de classe A)
TITRES = {"mu_haut": "μ au-dessus du Tableau 3.7 (0,5) : essais à fournir"}


def alertes(u):
    """L'avis, au format des moteurs (catégories B et C seulement : μ ne sert pas en catégorie A)."""
    return [dict(id="mu_haut", c=u.cat != "A" and u.mu_s > MU_TABLEAU + 1e-9, b=0,
                 m="Coefficient de frottement au-dessus du Tableau 3.7 (0,5) : essais à fournir (EN 1993-1-8 §3.9.1).",
                 f=["mu_s"], d=[], e=[], w="μ = " + ES.saisie(u.mu_s) + ".")]
