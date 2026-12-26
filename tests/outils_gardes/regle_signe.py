# -*- coding: utf-8 -*-
"""LA RÈGLE DU SIGNE MOINS (lot DH, étape 5, reliquats 38 et 57 ; décision du bureau du 23/12/2026) — écrite UNE fois, lue
par les deux gardes : l'ÉCRAN, le routeur et le moteur (tests/test_point_decimal.py) et les NOTES
(tests/outils_notes/juge_point.py, au corpus). Ses CAS sont rejoués par les deux.

Un nombre négatif que l'œil lit porte le signe moins « − » (U+2212), jamais le trait d'union du clavier : « −2,64 MPa »,
« (−200 mm) ». Est une FAUTE un trait d'union « - » :
- suivi d'un CHIFFRE et qui ne suit ni un chiffre, ni « ) », ni une lettre : « N = -100 kN », « (-200 mm) » ;
- entre deux espaces, l'OPÉRATEUR d'une soustraction entre deux nombres : « 40 - 6,0 », « (a + 2) - (3) ».
N'en sont pas, par construction : un nom ou une référence (« ECH-12 », « 132hc-chassis »), une norme (« EN 1993-1-8 »), une
date (« 2026-12-23 »), un intervalle collé (« 0-5 »), une phrase coupée par un tiret (« dalle - 20 cm » : une lettre avant).

Mesuré au corpus complet des notes de la fin de l'étape 4 (2 860 documents) : 2 lieux, dans un seul document, l'étalon figé
du kit (ndc_pdf/data.py, « d u = 40 - 6,0 ») — la garde des notes l'exclut PAR SON NOM. La VALEUR d'un champ de saisie garde
le trait d'union que le clavier donne (``api_web/commun.num``) : ce n'est pas un texte écrit par le site, la garde de l'écran
ne la lit pas."""
import re

TRAIT_UNION = re.compile(r"(?<![\d)\w])-(?=\d)|(?<=[\d)] )-(?= [\d(])")
_INSECABLES = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2009": " "})


def fautes(texte: str) -> list:
    """[(début, fin)] des traits d'union qui tiennent lieu de signe moins dans ``texte`` (mêmes positions)."""
    return [m.span() for m in TRAIT_UNION.finditer((texte or "").translate(_INSECABLES))]


# les cas de la règle : (texte, traits d'union fautifs)
CAS = [
    ("N = -100 kN", 1),
    ("(-200 mm)", 1),
    ("à N = −100 kN, M = -2,64 MPa", 1),
    ("d u = 40 - 6,0 = 34 mm", 1),
    ("(a + 2) - (3)", 1),
    ("Largeur B : au moins 0,2 (saisi : -20)", 1),
    ("× -1,5 ; [-2 ; -3]", 3),
    ("−2,35", 0),
    ("40 − 6,0", 0),
    ("EN 1993-1-8 § 6.2.4", 0),
    ("ECH-12 · GWW1 - Greenwood", 0),
    ("liebherr-132hc-chassis-600", 0),
    ("2026-12-23", 0),
    ("0-5 m", 0),
    ("dalle - 20 cm", 0),
    ("", 0),
]
