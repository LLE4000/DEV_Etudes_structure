# -*- coding: utf-8 -*-
"""Le FROTTEMENT des boulons précontraints (catégories B et C) : l'avis d'un μ au-dessus du Tableau 3.7, et ce que la
fenêtre de calcul écrit d'un glissement — une seule source pour les assemblages boulonnés (24/12/2026 ;
docs/assemblages/ECARTS_ET_CORRECTIONS.md §10).

EN 1993-1-8 §3.9.1(1) : μ vient du Tableau 3.7 (0,5 à 0,2 selon la classe de la surface) ou d'essais. L'écran refuse une
valeur hors de ]0 ; 1] (``api_web/assemblages.py``) ; entre 0,5 et 1, elle est admise et l'attache le dit. Le calcul ne
change pas.

Pur : bibliothèque standard seulement."""
from acier.assemblages import ed_saisi as ES
from acier.formats import F

MU_TABLEAU = 0.5                 # la plus grande valeur du Tableau 3.7 (surfaces de classe A)
TITRES = {"mu_haut": "μ au-dessus du Tableau 3.7 (0,5) : essais à fournir"}


def alertes(u):
    """L'avis, au format des moteurs (catégories B et C seulement : μ ne sert pas en catégorie A)."""
    return [dict(id="mu_haut", c=u.cat != "A" and u.mu_s > MU_TABLEAU + 1e-9, b=0,
                 m="Coefficient de frottement au-dessus du Tableau 3.7 (0,5) : essais à fournir (EN 1993-1-8 §3.9.1).",
                 f=["mu_s"], d=[], e=[], w="μ = " + ES.saisie(u.mu_s) + ".")]


def formule(u, ed, traction=False):
    """La formule d'un glissement, celle du calcul : ``ed``, le nom de l'effort d'un boulon à l'ELU ; ``traction`` : la ligne
    retire 0,8·Ft,Ed (§3.9.2). Catégorie B : à l'ELS — γM3,ser, et les efforts de l'ELU × kser."""
    els = u.cat == "B"
    fpc = "(Fp,C − 0,8·Ft,Ed" + ("·kser" if els else "") + ")" if traction else "Fp,C"
    return ("Fs,Rd = ks·n·μ·" + fpc + "/" + ("γM3,ser" if els else "γM3") + " ; Fp,C = 0,7·fub·As"
            + (" ; Fs,Ed = kser·" + ed if els else ""))


def valeurs(u, ed, F_Ed, Fp_C, Ft_Ed=None):
    """Les valeurs de cette formule, de quoi la refaire à la main (``Ft_Ed`` : la traction d'un boulon à l'ELU)."""
    return ("ks = " + ES.saisie(u.k_s) + " ; μ = " + ES.saisie(u.mu_s) + " ; Fp,C = " + F(Fp_C, 1) + " kN"
            + ("" if Ft_Ed is None else " ; Ft,Ed = " + F(Ft_Ed, 2) + " kN")
            + (" ; " + ed + " = " + F(F_Ed, 2) + " kN ; kser = " + ES.saisie(u.k_ser, 2) if u.cat == "B" else "")
            + " ; catégorie " + u.cat)
