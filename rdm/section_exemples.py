# -*- coding: utf-8 -*-
"""LES HUIT EXEMPLES de « Section quelconque », en documents v2 (rdm/section_document.py) — une seule source pour le
menu de l'écran, les essais et la note. Les six premiers ont la géométrie des exemples de l'écran actuel (leurs
anciennes adresses relues par rdm/section_migration.vers_document donnent les mêmes caractéristiques) ; les deux
derniers sont ceux du cahier (§ 6) : le CHS Ø 1 100 × 10,2 à trois entailles de 150 mm en arc extérieur, et les trois
membrures (deux CHS 50 × 3 à 300 d'entraxe, un CHS 40 × 3 sur leur médiatrice à 250 au-dessus de leurs centres).

Les clés sont celles du menu (data-sq-exemple) ; le libellé de chaque exemple est écrit par api_web (R3).
"""
import copy
from typing import Dict, List

from .section_document import G_DEFAUT, RHO_DEFAUT, VERSION

CLES = ("hea_plat", "demi_hea", "caisson", "prs", "2upn", "plat_perce", "chs_entaille", "trois_membrures")


def _doc(objets: List[Dict]) -> Dict:
    return {"version": VERSION, "rho": RHO_DEFAUT, "g": G_DEFAUT, "unite": "mm", "objets": objets}


def _plat(i: int, b: float, h: float, y: float, z: float, role: str = "plein") -> Dict:
    return {"id": i, "role": role, "forme": {"type": "plat", "b": b, "h": h}, "pos": [y, z]}


_EXEMPLES = {
    "hea_plat": _doc([{"id": 1, "role": "plein", "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 200"}, "pos": [0.0, 0.0]},
                      _plat(2, 220.0, 12.0, 0.0, 101.0)]),
    "demi_hea": _doc([{"id": 1, "role": "plein", "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 300"}, "pos": [0.0, 0.0]},
                      {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [0.0, 0.0], "angle": 0.0, "enleve": "droite"},
                       "cibles": [1]}]),
    "caisson": _doc([_plat(1, 300.0, 10.0, 0.0, 95.0), _plat(2, 300.0, 10.0, 0.0, -95.0),
                     _plat(3, 10.0, 180.0, 145.0, 0.0), _plat(4, 10.0, 180.0, -145.0, 0.0)]),
    "prs": _doc([_plat(1, 200.0, 15.0, 0.0, 157.5), _plat(2, 10.0, 300.0, 0.0, 0.0), _plat(3, 200.0, 15.0, 0.0, -157.5)]),
    "2upn": _doc([{"id": 1, "role": "plein", "forme": {"type": "profil", "famille": "UPN", "nom": "UPN 200"}, "pos": [42.5, 0.0],
                   "repeter": {"type": "miroir", "axe": {"point": [0.0, 0.0], "angle": 90.0}}}]),
    "plat_perce": _doc([_plat(1, 200.0, 20.0, 0.0, 0.0), _plat(2, 22.0, 20.0, -50.0, 0.0, "trou"), _plat(3, 22.0, 20.0, 50.0, 0.0, "trou")]),
    "chs_entaille": _doc([{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 1100.0, "t": 10.2}, "pos": [0.0, 0.0]},
                          {"id": 2, "role": "trou", "forme": {"type": "entaille", "hote": 1, "angle": 90.0, "largeur": 150.0, "mesure": "arc",
                                                              "rayon": "ext", "flancs": "radiaux"},
                           "cibles": [1], "repeter": {"type": "polaire", "n": 3, "centre": [0.0, 0.0], "pas": 120.0}}]),
    "trois_membrures": _doc([{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50.0, "t": 3.0}, "pos": [-150.0, 0.0],
                              "repeter": {"type": "miroir", "axe": {"point": [0.0, 0.0], "angle": 90.0}}},
                             {"id": 2, "role": "plein", "forme": {"type": "tube", "d": 40.0, "t": 3.0}, "pos": [0.0, 250.0],
                              "lien": {"type": "mediatrice", "a": [1, 0], "b": [1, 1], "hauteur": 250.0, "decalage": 0.0}}]),
}


def exemple(cle: str) -> Dict:
    """Le document de l'exemple ``cle`` (une COPIE : l'éditeur peut la modifier) ; KeyError si la clé est inconnue."""
    return copy.deepcopy(_EXEMPLES[cle])


def exemples() -> Dict[str, Dict]:
    """Les huit exemples, dans l'ordre du menu (des copies)."""
    return {k: exemple(k) for k in CLES}
