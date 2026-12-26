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
- ``metres(x)`` (lot DH, étape 4, R8 — décision du bureau du 19/12/2026) : une POSITION en mètres par la règle des mètres
  du site — telle que saisie quand elle tombe sur le millimètre (« 2,005 »), deux décimales sinon (une position calculée
  par un répartiteur). COPIE NOMMÉE de ``api_web.commun.metres`` : tests/test_audit_plancher.py les lie valeur par valeur.
- ``dimension(valeurs, unite, nd)`` (reliquat 15) : une dimension « a × b (× c) unité » d'un tenant — l'espace insécable
  autour de « × » et devant l'unité : une fin de ligne ne coupe plus « 300 × ⏎ 300 mm ». L'écrivain unique des
  dimensions du plancher (moteur, note, écran).

Le signe moins « − » est celui du moteur (``acier.ecriture.signe``, lot DH, étape 4, reliquat 38) : ``saisie`` est
l'écrivain « comme saisi » du moteur (``acier.ecriture.saisie``), appelé — plus une copie qui écrivait « -2,35 ».
Les nombres CALCULÉS gardent leur règle : ``acier.formats.F`` et les formateurs de résultats de la note et du plan.
Bibliothèque standard, ``acier.formats`` et ``acier.ecriture`` seulement.
"""
import math
import numbers

from acier import ecriture as EW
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
    « — » si elle n'est pas un nombre fini ; le signe « − » ; jamais « -0 » (``acier.ecriture.saisie``)."""
    if x is None:
        return ""
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        return "—"
    return EW.saisie(float(x), int(nd), max(DECIMALES, int(nd)))


SUR_LE_MM = 1e-6             # |1000·x − round(1000·x)| au plus : la valeur tombe sur le millimètre (api_web.commun.SUR_LE_MM)


def metres(x) -> str:
    """Une position (m) par la règle des mètres : « 2,005 » (sur le millimètre : telle que saisie), « 2,00 », « 1,67 »
    (calculée) ; « — » sans valeur."""
    if x is None or isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        return "—"
    v = float(x)
    if EW.hors_mm(v):                                  # (enregistrée avant la règle du millimètre : jamais arrondie)
        return EW.saisie(v, 2, 6)
    return EW.saisie(v, 2, 3 if abs(1000.0 * v - round(1000.0 * v)) <= SUR_LE_MM else 2)


NBSP = "\u00a0"              # l'espace insécable : autour de « × » et devant l'unité d'une dimension


def dimension(valeurs, unite: str = "", nd: int = 0) -> str:
    """« 300 × 300 mm », « 1,20 × 1,20 m », « 3,5 × 3,5 × 0,25 m » : chaque valeur telle que saisie (``saisie``), d'un
    tenant (l'insécable autour de « × » et devant l'unité)."""
    t = f"{NBSP}×{NBSP}".join(saisie(v, nd) for v in valeurs)
    return f"{t}{NBSP}{unite}" if unite else t


def resultat(x, nd: int = 2) -> str:
    """Un RÉSULTAT à ``nd`` décimales : la virgule, les milliers à l'espace fine (« 1 234,50 » — reliquat 16 : l'espace
    ordinaire laissait la ligne se couper dans un nombre), le signe « − » (reliquat 38) ; « — » sans valeur. Une petite
    valeur que ``nd`` décimales réduiraient à un seul chiffre utile en garde trois (étape 5, S3 point 7 : 0,0432 kN à une
    décimale s'écrivait « 0,0 » — ``acier.ecriture.decimales_utiles``)."""
    if x is None or isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
        return "—"
    nd = EW.decimales_utiles(float(x), int(nd), 2)
    return EW.saisie(float(x), nd, nd)


def charge(P, phi=1.0) -> str:
    """La charge d'un appui, P·φ (kN) : la saisie P quand φ = 1, le produit (un résultat, entier) sinon."""
    if phi is None or phi == 1.0:
        return saisie(P, 0)
    if P is None or isinstance(P, bool) or not isinstance(P, numbers.Real) or not math.isfinite(P * phi):
        return "—"
    return EW.signe(FMT.F(P * phi, 0))
