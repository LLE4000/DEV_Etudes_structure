# -*- coding: utf-8 -*-
"""Béton — la valeur REFUSÉE, telle qu'un message de refus la répète (lot DH, étape 4, K4.5 — décision du bureau du
19/12/2026).

Un refus répétait la saisie à la façon de Python : « nombre ≥ 0 attendu (reçu -20.0) », « entier attendu (reçu 2.5) »,
« retour des barres : 5000.5 hors du domaine », « 'abc' », « nan ». Désormais, une seule écriture :

    repete(x)     un nombre : l'écriture de la saisie et du signe (``nombre``) — « −20 », « 2,5 »,
                  « 5 000,5 » ; une valeur non finie : « une valeur non finie » ; un texte : entre « » ; vrai ou faux :
                  « vrai », « faux » ; rien : « rien » ; une liste, un objet : « une liste », « un objet » (jamais le
                  texte de Python)
    nombre(x)     une borne ou une limite d'un message : l'écrivain de la saisie (« 0,5 », jamais « 0.5 »)

Bibliothèque standard seule : les moteurs béton (poutre, dalles, prédalle, taux) ne chargent qu'elle — ``nombre`` et
``repete`` sont donc les COPIES NOMMÉES des écrivains du moteur, ``acier.ecriture.exacte`` et ``acier.ecriture.repete``
(que les moteurs béton n'importent pas) ; tests/test_saisies_beton.py les lie, valeur par valeur. (Lot DH, étape 5 : douze
chiffres significatifs, plus « six décimales » — une valeur refusée n'est jamais arrondie à une valeur admise : « f_yk =
500 : hors des nuances » pour 500,0000001 ; la cornière avait la sienne, ``entree._lu``, c'est la même.)"""
import decimal
import math
import numbers

NON_FINIE = "une valeur non finie"
FINE = "\u202f"                         # l'espace fine insécable des milliers (acier.ecriture.FINE)
MOINS = "\u2212"                        # le signe moins (acier.ecriture.MOINS)
CHIFFRES = 12                           # les chiffres significatifs d'une valeur répétée (acier.ecriture.CHIFFRES_EXACTS)


def _fixe(x: float, nd: int) -> str:
    """``x`` à ``nd`` décimales, point décimal, arrondi DEMI VERS L'EXTÉRIEUR sur la valeur binaire exacte (la règle des
    moteurs, ``acier.formats.fixe``)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 420
        q = decimal.Decimal(x).quantize(decimal.Decimal(1).scaleb(-nd), rounding=decimal.ROUND_HALF_UP)
    return format(q, "f")


def nombre(x) -> str:
    """Une borne, une limite d'un message, une saisie répétée : « 0,5 », « 5 000 », « −20 » — douze chiffres
    significatifs, sans zéros inutiles, les milliers à l'espace fine, le signe « − », jamais « −0 » ; « » sans valeur, « — » non finie."""
    if x is None:
        return ""
    x = int(x) if isinstance(x, numbers.Integral) else float(x)
    if not math.isfinite(x):
        return "—"
    entiers = len(_fixe(abs(x), 0)) if abs(x) >= 1.0 else 1
    s = _fixe(x, max(0, CHIFFRES - entiers))
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    negatif, s = s.startswith("-"), s.lstrip("-")
    ent, virgule, dec = s.partition(".")
    tranches = []
    while len(ent) > 3:
        ent, tranches = ent[:-3], [ent[-3:]] + tranches
    t = FINE.join([ent] + tranches) + ("," + dec if virgule else "")
    return MOINS + t if negatif and t.strip("0,") else t


def repete(x, longueur: int = 60) -> str:
    """La valeur refusée, répétée par le message (voir l'en-tête) ; un texte long est coupé à ``longueur`` caractères,
    et la coupure se dit (« … »)."""
    if x is None:
        return "rien"
    if isinstance(x, bool):
        return "vrai" if x else "faux"
    if isinstance(x, numbers.Real):
        return nombre(x) if math.isfinite(x) else NON_FINIE
    if isinstance(x, str):
        return f"« {x if len(x) <= longueur else x[:longueur] + '…'} »"
    if isinstance(x, (list, tuple)):
        return "une liste"
    if isinstance(x, dict):
        return "un objet"
    return f"« {type(x).__name__} »"
