# -*- coding: utf-8 -*-
"""Les ÉCRIVAINS PARTAGÉS des textes du moteur (lot DH, étape 4, tête — décision du bureau du 19/12/2026).

Une écriture, une source : avant, le moteur avait deux copies non liées d'un écrivain « comme saisi » (les décimales
d'une saisie dans les substitutions des soudures, ``acier/soudures/affichage.decimales_saisie``, et dans celles des
fondations de grue, ``beton/fondation_grue/ecriture.decimales_saisie``), et l'écran une troisième
(``api_web/commun.saisie``) ; ``acier.formats.nb`` écrit « 125 » là où l'écran écrit « 125,0 kN ».

- ``saisie(x, nd=0, dec=3)`` : une valeur SAISIE telle que l'état la garde — au moins ``nd`` décimales (le style de la
  ligne : « 125,0 »), celles de la saisie jusqu'à ``dec`` (« 125,125 » ; demi vers l'extérieur au-delà), les milliers
  séparés par l'espace fine insécable (« 1 234,5 ») ; « » sans valeur, « — » si non finie ; jamais « -0 ».
- ``decimales(x, nd=0, dec=3)`` : les décimales de cette écriture, pour un gabarit qui écrit le nombre lui-même (le kit
  des substitutions : « γM2 = 1,375 », jamais « 1,38 »).
- ``signe(s)`` : LE signe moins des nombres que le moteur écrit (reliquat 38) — le trait d'union d'``acier.formats``
  (« -1,50 ») devient le signe moins « − » (U+2212) ; un zéro n'a pas de signe (« -0,00 » s'écrit « 0,00 »). ``saisie``
  le pose ; les soudures l'appellent (``acier/soudures/affichage.signe``) ; les autres textes du moteur l'appellent à
  leur tour (étape 4, chaque part dans ses modules). Jamais dans la VALEUR d'un champ, que le moteur relit (« - »).

Sur ``acier.formats.nb`` (appelé, jamais modifié). Bibliothèque standard seule : le moteur tourne dans le navigateur.
``api_web/commun.saisie`` et ``commun._signe`` (l'écran) en sont les COPIES NOMMÉES, liées valeur par valeur par
tests/test_api_web_ecritures.py (§ 1 ter) : l'écran ne charge pas ce fichier — l'ajouter à ``api_web/commun.py``, que
charge chaque module, le mettrait dans l'empreinte de TOUS les modules (site/web/construire.py, ``versions_modules``), et
leurs pastilles « Vérifié » tomberaient sans qu'un calcul ait changé (la raison des copies nommées ``acier.formats.fixe``
et ``nb``).
"""
from acier.formats import nb as _nb

FINE = "\u202f"                         # espace fine insécable : entre les milliers
MOINS = "\u2212"                        # le signe moins (U+2212) : jamais le trait d'union d'``acier.formats``


def signe(s: str) -> str:
    """LE signe des nombres que le moteur écrit : le trait d'union d'``acier.formats`` (« -1,50 ») devient le signe moins
    « − » ; un zéro n'a pas de signe (« -0,00 » s'écrit « 0,00 »). Un texte qui ne commence pas par « - » est rendu tel
    quel (« — », « 12,5 », « −3 »)."""
    if not s.startswith("-"):
        return s
    return s[1:] if not s.strip("-0,") else MOINS + s[1:]


def _grouper(ent: str) -> str:
    """La partie entière en tranches de trois chiffres, séparées par l'espace fine insécable (le signe gardé devant)."""
    moins, chiffres = ("-", ent[1:]) if ent.startswith("-") else ("", ent)
    tranches = []
    while len(chiffres) > 3:
        chiffres, tranches = chiffres[:-3], [chiffres[-3:]] + tranches
    return moins + FINE.join([chiffres] + tranches)


def saisie(x, nd: int = 0, dec: int = 3) -> str:
    """Une valeur SAISIE écrite « comme saisie » : au moins ``nd`` décimales, celles de la saisie jusqu'à ``dec`` (jamais
    moins que ``nd``), les milliers à l'espace fine insécable — ``saisie(125, 1)`` : « 125,0 » ; ``saisie(125.125, 1)`` :
    « 125,125 » ; ``saisie(1234.5, 2)`` : « 1 234,50 » ; ``saisie(6.0004, 2)`` : « 6,00 » ; ``saisie(-0.875, 2)`` :
    « −0,875 » (``signe``). « » sans valeur, « — » si non finie."""
    dec = max(int(dec), int(nd))
    s = _nb(x, dec)
    if s in ("", "—"):
        return s
    ent, virgule, d = s.partition(",")
    if nd > 0:
        virgule, d = ",", d.ljust(int(nd), "0")
    return signe(_grouper(ent) + virgule + d)


def decimales(x, nd: int = 0, dec: int = 3) -> int:
    """Les décimales que ``saisie(x, nd, dec)`` écrit : au moins ``nd``, plus si la saisie en a, ``dec`` au plus (jamais
    moins que ``nd``) — k = 100,125 : 3 ; γM2 = 1,375 à deux décimales au moins : 3 ; 1,35 : 2. Une valeur absente ou non
    finie : ``nd``."""
    return max(int(nd), len(saisie(x, nd, dec).partition(",")[2]))
