# -*- coding: utf-8 -*-
"""Un RECOUVREMENT SIMPLE à UNE SEULE rangée de boulons (EN 1993-1-8 §3.6.1(10), éq. (3.2)) : Fb,Rd de chaque boulon ne
dépasse pas 1,5·fu·d·t/γM2, et des rondelles se posent sous la tête et sous l'écrou — une seule source pour les moteurs,
l'écran et la note (24/12/2026 ; docs/assemblages/ECARTS_ET_CORRECTIONS.md §10).

- OÙ : les plats d'âme à une rangée (n1 = 1 : le plat et l'âme portée) et le groupe P des doubles cornières à une rangée
  (l'aile A et l'élément porteur). L'effort VERTICAL n'y croise qu'une rangée : c'est Fb,ver,Rd qui est plafonnée. À
  l'horizontale (NEd), la même rangée de deux boulons en compte deux : Fb,hor,Rd ne change pas.
- ET les semelles du joint par éclisses (un couvre-joint d'un seul côté, une rangée par côté du joint), dans le sens de la
  poutre : ``eclisses/pieces.py`` lit ici ``K`` et ``MOT``.
- PAS la platine d'about : l'âme soudée la tient, et la procédure du SCI P358 que le bureau suit traite n1 = 1 sans ce
  plafond. PAS le groupe S des cornières : deux plans de cisaillement, l'âme y est tenue des deux côtés.
- Un plat à deux rangées ou plus suit le Tableau 3.4 seul ; le prédimensionnement ne propose jamais une rangée.
- Les doubles cornières poutre–poutre rejouées sur le corrigé de référence gardent sa règle, sans plafond.

La pièce ``K`` d'un calcul ``R`` est plafonnée quand ``R`` porte ``Fb1_K`` (la valeur du plafond, kN).

Pur : bibliothèque standard seulement."""
from acier.formats import F
from acier.js import dv, mn

K = 1.5
MOT = "une rangée, un plan (§3.6.1(10)) : rondelles sous la tête et sous l'écrou"
# la règle dans l'onglet Méthode des quatre attaches qui l'ont (« {UNE_RANGEE} » dans leurs ``methode.py``)
METHODE = """à UNE seule rangée (recouvrement simple), `Fb,ver,Rd ≤ 1,5·fu·d·t/γM2` et des
  rondelles sous la tête et sous l'écrou (§3.6.1(10))"""


def plafond(fu, d, t, gM2):
    """1,5·fu·d·t/γM2, en kN."""
    return dv(K * fu * d * t, gM2) / 1000


def poser(R, piece, fu, d, t, gM2):
    """Plafonne ``R.Fbv_<piece>`` et garde le plafond (``R.Fb1_<piece>``)."""
    R["Fb1_" + piece] = plafond(fu, d, t, gM2)
    R["Fbv_" + piece] = mn(R["Fbv_" + piece], R["Fb1_" + piece])


def plafonnee(R, piece):
    """La pièce est-elle plafonnée dans ce calcul ?"""
    return ("Fb1_" + piece) in R


# ---- ce que l'écran et la note en écrivent ----------------------------------------------------------------------------
def formule(R, piece, t):
    """La suite de la formule de Fb,Rd (``t`` : le symbole de l'épaisseur), ou rien."""
    return (" ; Fb,ver,Rd ≤ 1,5·fu·d·" + t + "/γM2 ; " + MOT) if plafonnee(R, piece) else ""


def valeur(R, piece):
    """La valeur du plafond parmi les valeurs d'une vérification, ou rien."""
    return (" ; 1,5·fu·d·t/γM2 = " + F(R["Fb1_" + piece], 1) + " kN") if plafonnee(R, piece) else ""


def gabarit(R, piece, k1, ab, kt=""):
    """Le gabarit d'une substitution de Fb,ver,Rd : ``k1*ab*fu*d*t/γM2`` (× ``kt``), plafonné si la pièce l'est."""
    if plafonnee(R, piece):
        return "min(" + k1 + "*" + ab + kt + ", 1.5)*fu*d*t/gM2/1000"
    return k1 + "*" + ab + "*fu*d*t/gM2/1000" + kt


def ou(R, piece):
    """Ce que la ligne « où / quoi » de la note ajoute, ou rien."""
    return (" · " + MOT) if plafonnee(R, piece) else ""
