# -*- coding: utf-8 -*-
"""Béton — la valeur REFUSÉE, telle qu'un message de refus la répète (lot DH, étape 4, K4.5 — décision du bureau du
19/12/2026).

Un refus répétait la saisie à la façon de Python : « nombre ≥ 0 attendu (reçu -20.0) », « entier attendu (reçu 2.5) »,
« retour des barres : 5000.5 hors du domaine », « 'abc' », « nan ». Désormais, une seule écriture :

    repete(x)     un nombre : l'écrivain de la saisie et du signe du moteur (``acier.ecriture.saisie``) — « −20 », « 2,5 »,
                  « 5 000,5 » ; une valeur non finie : « une valeur non finie » ; un texte : entre « » ; vrai ou faux :
                  « vrai », « faux » ; rien : « rien » ; une liste, un objet : « une liste », « un objet » (jamais le
                  texte de Python)
    nombre(x)     une borne ou une limite d'un message : l'écrivain de la saisie (« 0,5 », jamais « 0.5 »)

Bibliothèque standard seule : les moteurs tournent dans le navigateur."""
import math
import numbers

from acier import ecriture as EC

NON_FINIE = "une valeur non finie"


def nombre(x) -> str:
    """Une borne, une limite d'un message : « 0,5 », « 5 000 », « −20 »."""
    return EC.saisie(x, 0, 6)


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
