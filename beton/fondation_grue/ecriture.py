# -*- coding: utf-8 -*-
"""Fondations de grues — l'ÉCRITURE d'une formule : la même dans la fenêtre de calcul de l'écran et dans la note PDF.

``formules.py`` dit de QUELS termes et par QUEL gabarit une valeur du classeur se retrouve. Ce fichier en fait ce qui
s'imprime — « symbole = expression = valeurs = résultat » — avec le kit des substitutions des notes
(``acier/assemblages/poutre_poutre/doubles_cornieres/formules.py`` ; il se charge sans numpy). Une seule écriture pour
l'écran et pour la note (R2) :

    sub(fx) -> Sub                                la substitution du kit pour une formule du moteur (un terme
                                                  qui EST une saisie — ``fx["saisis"]`` — s'écrit tel que saisi)
    morceaux(fx) -> ([nom, littéral, numérique], résultat)      sans doublon, comme le kit
    litteral(fx) -> str                           l'expression en symboles (la colonne « Formule » d'un tableau)
    numerique(fx) -> str                          l'expression en valeurs imprimées
    resultat(fx) -> str                           le résultat et son unité
    relire(texte) -> float                        la VALEUR d'une expression imprimée

Une grandeur, un écrivain (lot DH, étape 4, K4.3 — décision du bureau du 19/12/2026) : un terme qui porte une grandeur
NOMMÉE par la formule (``fx["ecritures"]`` : la hauteur utile d, l'abscisse x, M max,éq, Ω inf — ``formules._fx``)
s'écrit par l'écrivain de cette grandeur (``nombres.py``), exactement comme son étiquette, son résultat, le tableau et
l'écart l'écrivent — « 943 × 10⁶ », « 0,25 × 3 777 », jamais « 942,98 » ni « 3776,7 » ; les autres termes gardent la
règle des substitutions (cinq chiffres significatifs, sans milliers). Le RÉSULTAT d'une formule prend les milliers à
l'espace fine (« = 3 777 mm² » comme le tableau, reliquat 16) — ``nombres.resultat``. ``numerique`` est la forme
numérique du kit (``acier.substitution.numerique``, appelée par ses morceaux : gabarit, habillage, parenthèses) dont
seul l'écrivain d'un terme nommé change : sans terme nommé, elle EST celle du kit (tests/test_saisies_beton.py).

``relire`` est la preuve de l'écriture : ``tests/test_fondation_grue_moteur.py`` relit la chaîne IMPRIMÉE de chaque
formule et exige la valeur du gabarit — un « × 10³ » imprimé « × 100 » (trouvé le 11/11/2026) ne passe plus.

Une retouche à ce que le kit écrit : « /(V_max) » devient « /V_max » — les parenthèses qui restent autour d'un symbole
seul quand le facteur d'unité (« × 10³ ») est ôté de la forme littérale.
"""
import math
import re

from acier import ecriture as EC
from acier import substitution as SU
from acier.assemblages.poutre_poutre.doubles_cornieres import formules as KIT

from . import nombres as N

# « /(symbole) » : un seul symbole entre parenthèses derrière une barre de fraction (ni opérateur, ni espace dedans)
_PARENTHESES_INUTILES = re.compile(r"/\(([^()\s·×+−/*-]+)\)")
_FONCTIONS = {"sqrt": math.sqrt, "max": max, "min": min, "abs": abs, "pi": math.pi}


def decimales(v) -> int:
    """Les décimales d'un terme imprimé : CINQ chiffres significatifs (le kit en met quatre). Un calcul refait à la main
    avec les nombres imprimés retombe ainsi sur le résultat imprimé (« 1032,4 × 1,15 − … = 468,3 » et non « 1032 × … »),
    et un terme se lit comme le résultat qui l'a donné deux lignes plus haut (« 1101,4 kN »)."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v == 0 or abs(v - round(v)) < 1e-9:
        return 0
    return max(0, min(5, 4 - int(math.floor(math.log10(abs(v))))))


def decimales_saisie(v) -> int:
    """Les décimales d'un terme qui EST une saisie (``fx["saisis"]``, ``formules.SAISIS``) : celles de la saisie, écrite
    telle que saisie — « 889,125 », jamais « 889,13 » (garde des saisies relues). L'écrivain « comme saisi » du moteur,
    appelé (``acier.ecriture.decimales`` : une source pour les fondations de grue, les soudures et l'écran — lot DH,
    étape 4)."""
    return EC.decimales(v)


# les écrivains des grandeurs nommées (``formules._fx`` les attache à leurs termes) : (texte, décimales)
_ECRIVAINS = {"exacte": (N.exacte, N.decimales_exactes), "metres": (N.metres, N.decimales_metres),
              "moment": (lambda v: N.resultat(v, N.ND_MOMENT), lambda v: N.ND_MOMENT),
              "section": (lambda v: N.resultat(v, N.ND_SECTION), lambda v: N.ND_SECTION)}


def _decimales_terme(fx: dict, t) -> int:
    nomme = (fx.get("ecritures") or {}).get(t[0])
    if nomme:
        return _ECRIVAINS[nomme][1](t[2])
    return decimales_saisie(t[2]) if t[0] in set(fx.get("saisis") or ()) else decimales(t[2])


def sub(fx: dict) -> KIT.Sub:
    return KIT.Sub(fx["nom"], fx["gabarit"], {t[0]: (t[1], t[2], _decimales_terme(fx, t)) for t in fx["termes"]},
                   fx["resultat"], fx["unite"], fx["nd"])


def _retoucher(expression: str) -> str:
    return _PARENTHESES_INUTILES.sub(r"/\1", expression)


def litteral(fx: dict) -> str:
    """L'expression en symboles, sans les facteurs d'unités."""
    return _retoucher(KIT.litteral(sub(fx)))


def numerique(fx: dict) -> str:
    """L'expression en valeurs, telles qu'elles sont imprimées : un terme nommé par l'écrivain de sa grandeur
    (``fx["ecritures"]``), les autres par le kit (cinq chiffres significatifs : ``decimales`` ; une saisie telle que
    saisie). La forme du kit (``acier.substitution.numerique``), son terme près."""
    s, nommes = sub(fx), fx.get("ecritures") or {}
    if not nommes:
        return KIT.numerique(s)
    t = re.sub(r"(?<=[*/])1000(?![0-9.])", SU._KILO, s.template)

    def rep(m):
        ident = m.group(1)
        if ident in SU._FONCTIONS or ident not in s.vals:
            return ident
        if ident in nommes:
            return _ECRIVAINS[nommes[ident]][0](s.vals[ident][1])
        return SU.terme(s.vals[ident])
    return SU.parentheses(SU._habiller(SU._IDENT.sub(rep, t), True))


def resultat(fx: dict) -> str:
    """Le résultat et son unité : « 3 777 mm² », « 943 kN·m » (``nombres.resultat`` : sans zéros inutiles, les milliers
    à l'espace fine) ; un taux, comme le kit."""
    s = sub(fx)
    if s.nd == -1:
        return SU.resultat(s)
    nd = SU.decimales(s.res) if s.nd is None else s.nd
    return N.resultat(s.res, nd) + (" " + s.unit if s.unit else "")


def morceaux(fx: dict):
    """``([nom, littéral, numérique], résultat avec son unité)`` : les membres à joindre par « = » ; un membre qui
    répéterait le précédent ne s'écrit pas (une formule sans gabarit : le nom et le résultat) — la règle du kit
    (``acier.substitution.morceaux``) sur la forme numérique et le résultat de ce fichier."""
    res = resultat(fx)
    if not fx["gabarit"]:
        return [fx["nom"]], res
    lit, num = litteral(fx), _retoucher(numerique(fx))
    parts = [fx["nom"]]
    if lit != fx["nom"]:
        parts.append(lit)
    if num != lit and num != res.rsplit(" ", 1)[0] and num != SU.fmt(fx["resultat"], fx["nd"]):
        parts.append(num)
    return parts, res


def relire(texte: str) -> float:
    """La valeur d'une expression numérique IMPRIMÉE (« 989,6 × 10³ × 100/100 », « √(425,9 × 10⁶/(…)) », « |−71,23| »).
    La virgule décimale est entre deux chiffres ; celle qui sépare deux arguments est suivie d'un espace."""
    t = texte.replace("\u202f", "").replace("\u00a0", "")
    t = t.replace("10³", "1000").replace("10⁶", "1e6")
    t = t.replace("^1,5", "**1.5").replace("²", "**2").replace("³", "**3").replace("⁴", "**4")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = t.replace("×", "*").replace("·", "*").replace("−", "-").replace("π", "pi")
    t = re.sub(r"√(\d+(?:\.\d+)?)", r"sqrt(\1)", t).replace("√(", "sqrt(")
    t = re.sub(r"\|([^|]*)\|", r"abs(\1)", t)
    return float(eval(t, {"__builtins__": {}}, dict(_FONCTIONS)))  # noqa: S307 — une expression que ce paquet a écrite
