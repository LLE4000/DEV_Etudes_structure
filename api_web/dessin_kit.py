# -*- coding: utf-8 -*-
"""LES DESSINS DU KIT, composés pour l'écran (lot DH, étape 5, E2b ; règle : ``docs/site/DESSINS_ECRAN.md``).

La cornière, les assemblages et le garde-corps partagent leurs dessins avec leurs notes : des scènes (``Dessin`` : le kit de
``acier/assemblages/poutre_poutre/doubles_cornieres/schemas.py``) que chaque support peint à sa façon. À l'écran, la même scène se
lit sur trois feuilles — le PC et la tablette couchée, la tablette debout (basse et large), le téléphone (étroit) : ici, ses
textes sont grandis jusqu'à 9 px sur chacune, AVANT que ses étiquettes se rangent (la passe commune, ``acier/etiquettes.py`` :
``serrer`` puis, au rendu, ``degager``). La pièce, ses cotes et ses gestes ne changent pas ; une feuille où le dessin se lit déjà
garde le dessin tel quel.

Rien n'est calculé ici : ni une cote, ni un effort.
"""
from dataclasses import replace
from typing import Callable, Sequence, Tuple

from . import commun as C
from . import dessin_formats as DF

try:
    from acier import etiquettes as ET
except ImportError:              # (avant la fusion de l'étape 5 : la passe des étiquettes n'est pas encore dans cette copie)
    ET = None

ESSAIS = 4                       # (le dessin s'agrandit avec ses textes : deux ou trois passes le ramènent à 9 px)


def _agrandi(dessin, taille_min: float):
    """La scène dont aucun texte n'est sous ``taille_min`` (ses unités), sa boîte serrée contre ses formes et ses textes."""
    if not dessin.cartouche:
        return ET.serrer(dessin, C.largeur_ecran, taille_min)
    # (les lignes sous l'élévation : elles comptent dans la boîte, à leur place)
    tout = ET.serrer(replace(dessin, cotes=list(dessin.cotes) + list(dessin.cartouche)), C.largeur_ecran, taille_min)
    n = len(dessin.cotes)
    return replace(tout, cotes=tout.cotes[:n], cartouche=tout.cotes[n:])


def composition(dessin, rendre: Callable[..., str], ident: str, places: Sequence[Tuple[float, float]]) -> str:
    """Le dessin pour ces ``places`` : tel quel s'il s'y lit, sinon grandi jusqu'à ce que son plus petit texte y fasse 9 px."""
    svg = rendre(dessin, ident)
    voulu = DF.PETIT * 1.01
    for _ in range(ESSAIS):
        t = DF.taille(svg, places)
        if t >= DF.PETIT:
            break
        neuf = rendre(_agrandi(dessin, DF.plus_petit(svg) * voulu / t), ident)
        if DF.taille(neuf, places) <= t:                          # (la feuille ne suit plus : on garde le meilleur)
            break
        svg = neuf
    return svg


def compositions(ident: str, titre: str, dessin, rendre: Callable[..., str]) -> str:
    """Le dessin d'une vue de l'écran, ses compositions (``dessin_formats.deux``) ; ``rendre(dessin, ident)`` : son peintre SVG (une
    vue qui n'est pas un seul dessin — un bloc de la page — est rendue telle quelle)."""
    seul = rendre(dessin, ident)
    if ET is None or not seul.lstrip().startswith("<svg"):
        return seul
    large = composition(dessin, rendre, f"{ident}_l", DF.PC)
    debout = composition(dessin, rendre, f"{ident}_m", DF.DEBOUT)
    etroit = composition(dessin, rendre, f"{ident}_e", DF.ETROITES)
    meme = lambda a, b, na, nb: a.replace(f"{ident}_{na}", "") == b.replace(f"{ident}_{nb}", "")  # noqa: E731
    if meme(large, etroit, "l", "e") and meme(large, debout, "l", "m"):
        return seul
    return DF.deux(ident, titre, large, etroit, moyen="" if meme(large, debout, "l", "m") else debout)
