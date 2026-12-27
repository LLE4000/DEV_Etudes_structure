# -*- coding: utf-8 -*-
"""LE RAPPORT DE FLÈCHE, écrit UNE fois pour tout le site (lot DH, K6.1) : « L/n », suivi de « , L = base » quand L n'est
pas la portée unique de l'élément — le choix de profilé (écran et note), la bibliothèque « Autres » (poutres et plaques),
le bois (écran, dessin et note).

LA RÈGLE (décisions du propriétaire des 14/12 et 15/12/2026, étendue à tout le site le 16/12/2026) :
- n est la flèche rapportée à SA longueur, L/|f| : une travée à sa portée, une console et un débord à
  ``rdm.poutres.FACTEUR_BOUT_LIBRE`` × leur longueur (la convention a sa source dans le moteur, K6.0 ; ce fichier
  l'ÉCRIT, il ne la décide pas) ; un élément qui a plusieurs zones écrit le PLUS PETIT des L_i/|f_i| ;
- la base dit de quoi L est la longueur : « L = 2 × 2,00 m » (une console, un débord), « L = L2 = 3,00 m » (une travée
  d'une barre qui en a plusieurs), « L = 6,00 m » (la travée unique d'une barre à débord), « L = b = 2,00 m » (le petit
  côté d'une plaque) ; rien quand L est LA portée de l'élément (des travées toutes égales, ni console ni débord) ;
- un très grand rapport s'écrit « L/> 100 000 », décidé sur le nombre ÉCRIT (``fr(n, 0)`` ≥ 100 000 : 99 999,6 s'écrirait
  « L/100 000 ») ;
- une LIMITE de flèche (« L/300 », une valeur de norme) s'écrit de même, par ``limite``.
Chaque morceau est d'un tenant : ses espaces deviennent insécables (``NB``) — ni « L/… » ni la base ne se coupent en fin
de ligne, dans une note comme à l'écran (relecture NA8, 15/12/2026 : à 320 px, le pied se coupait en « L = 2 × » /
« 3,00 m ») ; la ligne ne peut se replier qu'après leur virgule.

UN FICHIER VERSIONNÉ, et non api_web/commun.py : « L/… » est un résultat affiché, il compte dans l'empreinte de chaque
module qui l'écrit (site/web/construire.py, la version d'un module) ; commun.py est l'habillage commun, hors version.
La longueur de la base est une SAISIE : elle s'écrit par la règle de saisie (``commun.saisie``, K5.1).

tests/test_api_web_ecritures.py fige les sorties ; tests/test_notation_fleche.py (la garde de classe) refuse un « L/{…} »,
un « 2L » ou un rapport rendu hors de ces fonctions.
"""
import re
from typing import Dict, Optional, Sequence

from . import commun as C

NB = C.NBSP
TRES_GRAND = 100000            # au-delà (le nombre ÉCRIT), le rapport s'écrit « L/> 100 000 »


def longueur_base(x: float) -> str:
    """La longueur écrite dans la BASE (m) : la valeur SAISIE par la règle de saisie (``commun.saisie(x, 2, 3)``) — deux
    décimales au moins, comme le bandeau de la note (« 2,00 »), trois quand la saisie a un millimètre (0,125 →
    « 0,125 » : deux décimales écriraient « 0,13 », et L/… ne se relirait plus sur la base), jamais plus."""
    return C.saisie(x, 2, 3)


def rapport(n: Optional[float]) -> str:
    """« L/610 » ; « L/> 100 000 » au-delà de 100 000 ÉCRIT ; « » sans rapport (aucune flèche vers le bas)."""
    if not n or not C._fini(n):
        return ""
    ecrit = C.fr(n, 0)
    if int(ecrit.replace(C.FINE, "")) >= TRES_GRAND:
        return f"L/>{NB}{C.fr(TRES_GRAND, 0)}"
    return f"L/{ecrit}"


def base_fleche(fl: Dict, travees: Sequence = ()) -> str:
    """La BASE du « L/… » : de quoi L est la longueur (décisions du propriétaire des 14/12 et 15/12/2026 : « la longueur
    s'écrit, par exemple « L/383, L = 2 × 2,00 m » »). ``fl`` : la zone que le moteur (ou l'écran, parmi les extrêmes que
    le moteur a nommés) NOMME — ``L_ref``, ``portee`` (vrai : L est LA portée de l'élément, rien ne s'écrit), ``longueur``
    (la saisie), ``origine`` (« travee », « cote » d'une plaque, sinon un bout libre), ``travee`` (son numéro),
    ``cote`` (« a » ou « b »), ``facteur`` ; ``travees`` : les portées de l'élément (une, ou L1, L2…)."""
    if not fl.get("L_ref") or fl.get("portee"):
        return ""
    lg = longueur_base(fl["longueur"])
    if fl["origine"] == "travee":
        nom = f"L{fl['travee']} = " if len(travees) > 1 else ""
        return f"L = {nom}{lg}{NB}m"
    if fl["origine"] == "cote":
        return f"L = {fl['cote']} = {lg}{NB}m"
    return f"L = {C.nb(fl['facteur'])} × {lg}{NB}m"


def html(texte: str) -> str:
    """Le même texte à l'écran (HTML, échappé) : l'indice d'une travée abaissé — « L = L<sub>2</sub> = 6,00 m », comme son dessin."""
    return re.sub(r"\bL(\d)(?=[ \u00a0]=)", r"L<sub>\1</sub>", C.esc(texte))          # (le texte est lié par des insécables)


def _avec_base(texte: str, fl: Optional[Dict], travees: Sequence) -> str:
    """« L/… » puis sa base, chacun d'un tenant (leurs espaces insécables), séparés par une virgule."""
    return ", ".join(t.replace(" ", NB) for t in (texte, base_fleche(fl, travees) if fl else "") if t)


def rapport_fleche(fl: Dict, travees: Sequence = ()) -> str:
    """« L/599 » ; « L/383, L = 2 × 2,00 m » (``base_fleche``) ; vide sans rapport. UNE source : l'écran et la note du
    choix de profilé, la bibliothèque (poutres et plaques) écrivent ce texte, aux mêmes octets."""
    if not fl.get("rapport"):
        return ""
    return _avec_base(rapport(fl["rapport"]), fl, travees)


def limite(n, fl: Optional[Dict] = None, travees: Sequence = (), lettre: str = "L") -> str:
    """Une LIMITE de flèche : « L/300 » (une valeur de norme, EN 1995-1-1 tableau 7.2 pour le bois), ou un seuil
    (« L/100 », hors des petites déformations) ; avec ``fl``, sa base (« L/100, L = 2 × 2,00 m »).

    (lot DH, étape 4, P9 — K6.2, décision du bureau du 19/12/2026 ; ajout ADDITIF) ``lettre`` : la longueur à laquelle la
    limite se rapporte, « L » par défaut — « H » pour le montant d'un garde-corps (une console de hauteur H), « e » pour sa
    console au mur ; n s'écrit TEL QUE SAISI (``commun.saisie`` : « H/100,125 » ; ``fr(n, 0)`` l'arrondissait à « 100 ») —
    un entier s'écrit comme avant, à l'octet (tests/test_api_web_ecritures.py le prouve pour le bois, le profil et la
    bibliothèque)."""
    return _avec_base(f"{lettre}/{C.saisie(n, 0)}", fl, travees)
