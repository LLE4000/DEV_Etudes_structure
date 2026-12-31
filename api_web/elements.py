# -*- coding: utf-8 -*-
"""LES ÉLÉMENTS D'UNE NOTE — la liste des poutres, des barres, des cornières… d'une note, celui qui est ouvert
(``etat["actif"]``) et les quatre gestes de l'écran : ouvrir, ajouter, copier, supprimer (30/12/2026 : quinze modules
écrivaient les mêmes). Un module garde ce qui lui est propre : son élément neuf et le nom de ses copies.

    EL.gerer(etat, "poutres", action, index, lambda ps: MO.nouvelle_poutre(EL.nom_libre(ps, "P")), "Poutre", D.NOM_MAX)
"""
import copy
import math
from typing import Callable, Dict, List, Optional, Sequence, Union


def rang(x, els: Sequence) -> int:
    """Le rang d'un élément, lu sans faire tomber la note : un nombre fini, ramené dans la liste ; sinon le premier."""
    lisible = isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    return min(max(0, int(x) if lisible else 0), len(els) - 1)


def nom_libre(els: Sequence[Dict], prefixe: str, cle: str = "nom") -> str:
    """Le nom d'un élément ajouté : « P3 » pour le troisième, ou le premier que la note ne porte pas."""
    pris = {e.get(cle) for e in els}
    k = len(els) + 1
    while f"{prefixe}{k}" in pris:
        k += 1
    return f"{prefixe}{k}"


def gerer(etat: Dict, cle: str, action: str, index: Optional[int], neuf: Callable[[List[Dict]], Dict],
          copie: Union[str, Callable[[Dict, List[Dict]], str]], nom_max: Optional[int] = None, a_la_fin: bool = False) -> None:
    """Un geste sur la liste ``etat[cle]`` : « activer » (ouvrir), « ajouter » (``neuf(liste)``, à la fin), « dupliquer »
    (l'élément ``index``, l'ouvert à défaut ; la copie s'insère juste après) et « supprimer » (jamais le dernier). L'élément
    ajouté ou copié s'ouvre. ``copie`` : le nom de la copie, ``copie(élément, liste)``, ou le mot qui remplace un nom vide
    (« P1 (copie) », coupé à ``nom_max``). ``a_la_fin`` : la copie est celle de l'élément OUVERT, posée en fin de liste."""
    els = etat[cle]
    if action == "activer":
        etat["actif"] = rang(index, els)
    elif action == "ajouter":
        els.append(neuf(els))
        etat["actif"] = len(els) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None or a_la_fin else rang(index, els)
        e = copy.deepcopy(els[i])
        e["nom"] = copie(e, els) if callable(copie) else f"{e.get('nom') or copie} (copie)"[:nom_max]
        i = len(els) if a_la_fin else i + 1
        els.insert(i, e)
        etat["actif"] = i
    elif action == "supprimer" and len(els) > 1:
        i = rang(index, els)
        del els[i]
        if etat["actif"] > i or etat["actif"] >= len(els):
            etat["actif"] = max(0, etat["actif"] - 1)


def refuser_plus_recente(version, connue: int) -> None:
    """Une note enregistrée par une version plus récente du site est refusée : rien n'est deviné."""
    if isinstance(version, (int, float)) and not isinstance(version, bool) and version > connue:
        raise ValueError(f"note enregistrée par une version plus récente du site (version {version}) : elle ne se relit pas ici")
