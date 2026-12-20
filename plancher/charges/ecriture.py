# -*- coding: utf-8 -*-
"""Charges sur plancher — l'écriture d'une valeur SAISIE dans un texte du moteur (messages, hypothèses, plan, coupe,
résumés) et dans la note PDF (lot DH, K5.3c ; décision du bureau du 16/12/2026 : une saisie se relit telle que saisie).

- ``saisie(x, nd)`` : la valeur telle que l'état la GARDE — au moins ``nd`` décimales (le style « 7,20 m »), plus si la
  saisie en a, trois au plus (demi vers l'extérieur au-delà) ; les milliers séparés par l'espace fine insécable. 7,205 →
  « 7,205 » (deux décimales écrivaient « 7,21 », et une filière de 3,605 m « 3,60 » : la valeur avait l'air ronde) ;
  7,2 → « 7,20 » ; 51,125 à une décimale → « 51,125 » ; 785 à zéro → « 785 ». COPIE NOMMÉE de
  ``api_web.commun.saisie(x, nd, 3)`` (l'écran écrit par elle) : le moteur n'importe pas l'écran ;
  tests/test_audit_plancher.py les lie, valeur par valeur. Bâtie sur ``acier.formats.nb`` (appelé, jamais modifié), la
  copie nommée de ``api_web.commun.nb``.
- ``charge(P, phi)`` : la charge d'un appui que le plan et la coupe écrivent, P·φ — la SAISIE P quand φ = 1 (c'est
  elle), un produit sinon, écrit comme un résultat (``acier.formats.F``, kN entiers).

Les nombres CALCULÉS gardent leur règle : ``acier.formats.F`` et les formateurs de résultats de la note et du plan.
Bibliothèque standard et ``acier.formats`` seulement.
"""
import math
import numbers

from acier import formats as FMT

FINE = "\u202f"              # l'espace fine insécable entre les milliers (api_web.commun.FINE)
DECIMALES = 3                # au plus trois décimales, comme api_web.commun.saisie(x, nd, 3)


def _grouper(ent: str) -> str:
    """La partie entière en tranches de trois chiffres, séparées par l'espace fine insécable (api_web.commun._grouper)."""
    signe, chiffres = ("-", ent[1:]) if ent.startswith("-") else ("", ent)
    tranches = []
    while len(chiffres) > 3:
        chiffres, tranches = chiffres[:-3], [chiffres[-3:]] + tranches
    return signe + FINE.join([chiffres] + tranches)


def saisie(x, nd: int = 0) -> str:
    """Une valeur SAISIE écrite telle que l'état la garde : au moins ``nd`` décimales, trois au plus ; « » sans valeur,
    « — » si elle n'est pas un nombre fini ; jamais « -0 »."""
    if x is None:
        return ""
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        return "—"
    s = FMT.nb(float(x), max(DECIMALES, int(nd)))
    ent, _, dec = s.partition(",")
    if nd > 0:
        dec = dec.ljust(int(nd), "0")
    return _grouper(ent) + ("," + dec if dec else "")


def charge(P, phi=1.0) -> str:
    """La charge d'un appui, P·φ (kN) : la saisie P quand φ = 1, le produit (un résultat, entier) sinon."""
    if phi is None or phi == 1.0:
        return saisie(P, 0)
    if P is None or isinstance(P, bool) or not isinstance(P, numbers.Real) or not math.isfinite(P * phi):
        return "—"
    return FMT.F(P * phi, 0)
