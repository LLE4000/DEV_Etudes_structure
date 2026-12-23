# -*- coding: utf-8 -*-
"""Fondations de grues — les ÉCRIVAINS des nombres du module : une grandeur, un écrivain (lot DH, étape 4, K4.3 —
décision du bureau du 19/12/2026).

Une même grandeur s'écrivait de deux ou trois façons dans une même note : la hauteur utile « d = 832.3 mm » (son
étiquette), « = 832 mm » (sa formule), « (hauteur utile : 832 mm) » (un écart), « × 832,3 » (dans la formule de Ω) ;
M max,éq « = 943 kN·m » (sa formule) et « 943,0 kN·m » (un écart) ; Ω « = 3777 mm2 » (sa formule) et « 3 777 » (le
tableau) ; l'abscisse « x = 0,96 m » à côté de « × 0,955 ». Chaque grandeur a désormais SON écrivain, appelé partout où
elle s'écrit — étiquette, formule (son résultat et chaque terme qui la porte), tableau, écart, écran et note :

    exacte(x)            ce qui EST une saisie ou s'en DÉDUIT exactement : une dimension, une cote du plan, la hauteur
                         utile d (h − c − Ø…, au dixième de mm) — ses décimales jusqu'à trois, les milliers à l'espace
                         fine, le signe « − » : l'écrivain « comme saisi » du moteur (``acier.ecriture.saisie``), sur
                         ``acier.formats.nb`` ; « — » sans valeur
    metres(x)            une ABSCISSE en mètres : la règle des mètres du site — au millimètre quand la valeur y tombe
                         (« 0,955 », « 6,00 »), deux décimales sinon (une position calculée). COPIE NOMMÉE
                         d'``api_web.commun.metres`` (le moteur n'importe pas l'écran) : tests/test_saisies_beton.py les
                         lie valeur par valeur
    resultat(x, nd)      le RÉSULTAT d'une formule (M max,éq, Ω…) : ``nd`` décimales au plus, sans zéros inutiles (la
                         règle des substitutions : « 943 », pas « 943,0 »), les milliers à l'espace fine (« 3 777 ») ;
                         la formule, le tableau et l'écart l'écrivent par lui
    decimales_exactes(x), decimales_metres(x)    les décimales de ces écritures (le terme d'une substitution)

Bibliothèque standard seule : le moteur tourne dans le navigateur."""
import math
import numbers

from acier import ecriture as EC

SUR_LE_MM = 1e-6       # |1000·x − round(1000·x)| au plus : la valeur tombe sur le millimètre (api_web.commun.SUR_LE_MM)

# les décimales des résultats qu'une formule, un tableau et un écart écrivent ensemble : un moment au dixième de kN·m
# (M max, M max,éq), une section d'acier au mm² (Ω), une hauteur utile CALCULÉE au dixième de mm (celle du centre de
# gravité de deux lits, une moyenne pondérée : elle ne se déduit pas exactement des saisies, ``exacte`` ne l'écrit pas)
ND_MOMENT, ND_SECTION, ND_HAUTEUR = 1, 0, 1


def _fini(x) -> bool:
    return x is not None and not isinstance(x, bool) and isinstance(x, numbers.Real) and math.isfinite(x)


def exacte(x) -> str:
    """Une saisie, ou ce qui s'en déduit exactement (la hauteur utile d) : « 832,3 », « 1 102,35 » ; « — » sans valeur."""
    return EC.saisie(x, 0, 3) if _fini(x) else "—"


def decimales_exactes(x) -> int:
    """Les décimales qu'``exacte`` écrit (0 à 3)."""
    return EC.decimales(x, 0, 3) if _fini(x) else 0


def metres(x) -> str:
    """Une abscisse (m) par la règle des mètres du site : « 0,955 » (au millimètre), « 6,00 », « 2,22 » (calculée)."""
    if not _fini(x):
        return "—"
    v = float(x)
    return EC.saisie(v, 2, 3 if abs(1000.0 * v - round(1000.0 * v)) <= SUR_LE_MM else 2)


def decimales_metres(x) -> int:
    """Les décimales que ``metres`` écrit (2 ou 3)."""
    return len(metres(x).partition(",")[2]) if _fini(x) else 0


def resultat(x, nd: int) -> str:
    """Le résultat d'une formule à ``nd`` décimales au plus, sans zéros inutiles, les milliers à l'espace fine :
    « 943 », « 937,4 », « 3 777 » ; « — » sans valeur."""
    return EC.saisie(x, 0, max(0, int(nd))) if _fini(x) else "—"
