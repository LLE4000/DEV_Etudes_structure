# -*- coding: utf-8 -*-
"""L'écriture d'un TAUX et sa COULEUR, une seule fois pour tout le module des soudures : l'écran du site
(api_web/soudures.py), le marqueur ◉ des dessins (schemas.py), l'encart de la gorge (dessin.py) et la note PDF (note.py)
la lisent ici (constat 5 du cahier, 03/12/2026).

Avant : quatre écritures (entier « demi vers l'extérieur » puis maintenu dans sa bande à l'écran, entier « au pair » du
◉ et du PDF, une décimale dans les formules) et trois jeux de seuils de couleur (0,85 au moteur et au PDF, 0,95 à
l'écran, 0,70 dans l'encart). À 100,04 %, la note imprimait « 100 % NON CONFORME » ; à 94,75 %, l'écran disait 94 % et
le ◉ 95 %.

Règle : UNE décimale, arrondie demi vers l'extérieur (``acier.formats.F``, la règle des moteurs du site) ; DEUX quand
l'arrondi à une décimale cacherait le franchissement d'un seuil de couleur (99,96 → « 99,96 % », 100,04 → « 100,04 % ») ;
si deux ne suffisent pas, le côté du seuil est écrit (« > 100,00 % », « < 100,00 % »). Au-delà de 999 % : « > 999 % ».
Le statut ne se décide JAMAIS sur ce texte : il se décide sur la valeur brute (``controles``).

Les seuils de couleur sont ceux du site, en source unique (``acier/garde_corps/membres``, tranchés par le bureau le
06/11/2026 : rouge au-dessus de 100 %, vert foncé de 95 à 100 %, vert pâle en dessous) — ceux de ``api_web.commun.niveau``.
La bande 95–100 % est une couleur, pas un statut : le mot « ATTENTION » n'est plus un verdict.

Et la gorge qu'affiche une ligne de calcul (``gorge_soudure``) : celle de la soudure, pas le poids de la ligne.

LES NOMBRES DES TEXTES DU MOTEUR (lot DH, étape 3, P7 — décision du bureau du 17/12/2026) : le moteur des soudures écrit
ses nombres à la française AU MOMENT où il compose un message, un contrôle, un refus ou une note — jamais au point,
rattrapé après coup. Quatre écritures, sur ``acier.formats`` (appelé, jamais modifié), et UNE fonction qui pose le signe
« − » (``signe``) — aucun site ne le remplace lui-même :
- ``nombre(x, nd)`` : un RÉSULTAT à ``nd`` décimales au moins, et à trois chiffres utiles au moins (la règle partagée
  ``acier.ecriture.decimales_utiles`` : étape 5, décision du bureau du 23/12/2026) — « M_x = −1,50 kN·m », « M_x = 0,0675 kN·m » (à
  deux décimales, « 0,07 » : 3,7 % d'écart pour qui relit le calcul), « direction (1,00 ; 0,00) » ;
- ``saisie(x)`` : une SAISIE (une longueur, une gorge, un coefficient) telle que tapée (``nb``, trois décimales au plus) —
  « tronçons de 37,5 mm », « a = 2,5 » ;
- ``ecart(x, limite)`` : une valeur COMPARÉE à une limite : écrite comme une saisie quand elle en est une, au dixième
  quand elle est CALCULÉE (étape 5, décision du bureau du 23/12/2026 : l'espacement des tronçons d'un arc s'écrit
  « 75,7 mm », plus « 75,664 mm »), et toujours avec les décimales qui la départagent de la limite (``f_ecart``) :
  « l − 2a = 29,996 mm < 30 mm », jamais « 30 mm < 30 mm » ;
- ``signee(x)`` : une composante qui porte toujours son signe (« N = +5,5 kN »).
"""
import math
from typing import Dict, Optional

from acier import ecriture as EC
from acier.formats import F, f_ecart, nb
from acier.garde_corps import membres as ME

SEUIL_ATTENTION, SEUIL_NOK = ME.SEUIL_ATTENTION, ME.SEUIL_NOK
PLAFOND = 999.0                       # % : au-delà, « > 999 % » (comme acier.formats.pct et la pastille du site)
NBSP = " "


def bande(t: Optional[float]) -> str:
    """La couleur d'un taux, codée comme celle du site (``api_web.commun.niveau``) : « r » au-dessus de 100 %, « f » de 95 à
    100 % (95 inclus), « p » en dessous ; « c » sans taux. Un taux non fini (NaN, ∞) est rouge : jamais admis."""
    if t is None:
        return "c"
    if not math.isfinite(t) or t > SEUIL_NOK:
        return "r"
    return "f" if t >= SEUIL_ATTENTION else "p"


def signe(s: str) -> str:
    """LE signe des nombres que le moteur des soudures écrit : le trait d'union d'``acier.formats`` (« -1,50 ») devient le
    signe moins « − » ; un zéro n'a pas de signe (« -0,00 » s'écrit « 0,00 »). Le seul endroit des soudures qui le pose :
    il appelle l'écrivain du signe du moteur (``acier.ecriture.signe``, lot DH, étape 4 — une source pour tous les
    modules)."""
    return EC.signe(s)


def nombre(x: float, nd: int) -> str:
    """Un RÉSULTAT à ``nd`` décimales au moins et trois chiffres utiles au moins : virgule, signe « − » (« −1,50 »,
    « 0,0675 », « 0,825 »), les milliers à l'espace fine (« 1 250 N/mm » ; étape 5, S3 point 10 : ``acier.ecriture.milliers``) ;
    « — » s'il n'est pas fini (les décimales : ``acier.ecriture.decimales_utiles``)."""
    return signe(EC.milliers(F(x, EC.decimales_utiles(x, nd))))


def saisie(x: float, dec: int = 3) -> str:
    """Une SAISIE telle que tapée (``acier.formats.nb`` : ``dec`` décimales au plus, sans zéros de fin), les milliers à l'espace
    fine : « 37,5 », « 2,5 », « 100,125 », « −20 », « 1 190 »."""
    return signe(EC.milliers(nb(x, dec)))


DECIMALES_ECART = 10                  # au plus : au-delà, la comparaison du moteur les tient pour égales (1e-9 près)


def ecart(x: float, limite: float) -> str:
    """Une valeur COMPARÉE à ``limite`` : écrite comme une saisie (``saisie``), sauf quand cette écriture tombe sur celle de
    la limite alors que la valeur ne l'est pas — alors avec les décimales qui les départagent (``acier.formats.f_ecart``) :
    « 29,996 » contre 30, jamais « 30 » ; « 27,5 » contre 30. Quand six décimales ne les départagent pas encore (une gorge
    tapée 2,9999999 mm contre 3 mm : ``f_ecart`` écrivait « 3,000000 mm < 3 mm »), les décimales qui les départagent,
    jusqu'à ``DECIMALES_ECART`` (constat de relecture du 18/12/2026 : jamais « a < a »). Une valeur CALCULÉE (qui ne tombe
    pas sur le millième : ``est_saisie``) : au dixième, plus de décimales seulement pour dire sa relation à la limite
    (étape 5, S3 point 7 bis : jamais les décimales d'une saisie)."""
    if x is not None and limite is not None and x != limite and math.isfinite(x) and not est_saisie(x):
        return signe(EC.milliers(F(x, EC.decimales_ecart(x, EC.lu(saisie(limite)), 1, F, DECIMALES_ECART))))
    s = saisie(x)
    if x is None or limite is None or x == limite or s != saisie(limite):
        return s
    e = signe(f_ecart(x, limite))
    # (lot DH, étape 4, reliquat 49) la VALEUR écrite comparée à celle de la limite au MÊME nombre de décimales : quand
    # elles diffèrent, « e » départage déjà (« 2,999999 » contre 3, six décimales qui suffisent — la condition d'avant,
    # e ≠ F(x, 6), en ajoutait une : « 2,9999990 ») ; quand elles sont égales (« 3,000000 » pour 2,9999999, « −0,000000 »
    # pour −1e-7 contre 0), les décimales qui départagent, au-delà de six
    d = len(e.partition(",")[2])
    if _valeur_ecrite(e) != _valeur_ecrite(F(limite, d)):
        return EC.milliers(e)
    for n in range(d + 1, DECIMALES_ECART + 1):
        if F(x, n) != F(limite, n):
            return signe(EC.milliers(F(x, n)))
    return s                          # le bruit d'un calcul (8,7 − 2 × 3,48 contre 1,74) : tenues pour égales, écrites égales (étape 5)


def _valeur_ecrite(t: str) -> float:
    """La valeur qu'un nombre écrit donne à lire (« −0,000000 » se lit 0)."""
    return float(t.replace("−", "-").replace(",", "."))


def signee(x: float, dec: int = 2) -> str:
    """Une composante qui porte toujours son signe : « +5,5 », « −3,25 », « +0 » (``saisie`` à ``dec`` décimales au plus ;
    plus quand elles ne lui laisseraient pas trois chiffres utiles : « +0,0675 »)."""
    s = saisie(x, EC.decimales_utiles(x, dec))
    return s if s.startswith("−") else "+" + s


# LA SAISIE RELUE (lot DH, étape 3, P7 — la saisie relue telle que saisie) : une valeur que l'utilisateur a tapée (une
# longueur, une gorge, un effort, un coefficient) se relit telle qu'il l'a tapée, au millième ; une valeur CALCULÉE (un
# effort tourné dans le repère du joint, la longueur d'un arc) garde la règle d'un résultat
GRILLE = 1e-6                         # |1000·x − round(1000·x)| au plus : la valeur tombe sur le millième (une saisie)


def est_saisie(x) -> bool:
    """La valeur tombe sur le millième : une saisie, ou ce qui s'en déduit exactement (80,125 kN ; 100,5 mm ; b − 2a)."""
    return x is not None and math.isfinite(float(x)) and abs(1000.0 * float(x) - round(1000.0 * float(x))) <= GRILLE


def decimales_saisie(x: float, nd: int = 0) -> int:
    """Les décimales qui écrivent une SAISIE telle que tapée dans une ligne de calcul : au moins ``nd`` (le style de la
    ligne), plus si la saisie en a, trois au plus — k = 100,125 kg/(mm·cm) s'écrit « 100,125 » dans τadm = k·g/10 (à zéro
    décimale, « 100 » : la formule ne redonnait plus son résultat), γM2 = 1,375 « 1,375 » (« 1,38 »). L'écrivain « comme
    saisi » du moteur, appelé (``acier.ecriture.decimales`` : une source pour les soudures, les fondations de grue et
    l'écran — lot DH, étape 4)."""
    return EC.decimales(x, nd)


def effort(x: float, nd: int) -> str:
    """Un effort RELU (kN, kN·m) : tel que saisi quand il tombe sur le millième (au moins ``nd`` décimales : « 80,125 »,
    « 80,0 ») ; un résultat sinon (``nombre`` : un effort tourné dans le repère du joint, « 70,71 » ; un petit moment,
    « 0,0675 »). Signe « − »."""
    if est_saisie(x):
        return signe(EC.milliers(F(x, decimales_saisie(x, nd))))
    return nombre(x, nd)


def _texte(x: float, nd: int) -> str:
    """``x`` (en %) à ``nd`` décimales EXACTEMENT, virgule, signe « − » (jamais « −0 ») : un taux a sa règle (une décimale,
    deux au seuil), pas celle des petites valeurs (``nombre``)."""
    return signe(F(x, nd))


def taux_nombre(t: Optional[float]) -> Optional[float]:
    """Le taux tel que ``taux_texte`` l'écrit, en nombre (en %) : 61,2 ; 99,96 ; 100,04 — ce que le résumé d'une note
    (.stab) garde, pour que l'accueil et la liste écrivent le même chiffre. Quand deux décimales ne suffisent pas, les
    décimales qui départagent (100,004). None sans taux ; ∞ au-delà de tout."""
    if t is None:
        return None
    if not math.isfinite(t):
        return math.inf if (math.isinf(t) and t > 0) else None
    x = t * 100.0
    nd = _decimales(t)
    if nd is None:
        nd = next((k for k in range(3, 7) if not _cache_seuil(t, _arrondi(x, k) / 100.0, SEUIL_NOK)), 6)
    return _arrondi(x, nd)


def _arrondi(x: float, nd: int) -> float:
    """``x`` arrondi à ``nd`` décimales comme il s'écrit (demi vers l'extérieur, ``acier.formats.F``)."""
    return float(F(x, nd).replace(",", "."))


def _decimales(t: float) -> Optional[int]:
    """1 ; 2 quand l'écriture à une décimale tomberait SUR un seuil de couleur que la valeur brute ne touche pas (ou le
    passerait) ; None quand deux décimales cachent encore le franchissement de 100 % (le côté du seuil s'écrit alors).
    Au seuil de 95 %, une COULEUR et non un verdict, deux décimales suffisent toujours."""
    x = t * 100.0
    if not any(_cache_seuil(t, _arrondi(x, 1) / 100.0, s) for s in (SEUIL_ATTENTION, SEUIL_NOK)):
        return 1
    return None if _cache_seuil(t, _arrondi(x, 2) / 100.0, SEUIL_NOK) else 2


def _cache_seuil(brut: float, ecrit: float, seuil: float) -> bool:
    """Vrai si la valeur écrite ne dit pas de quel côté du seuil est la valeur brute : écrite égale au seuil alors que
    la brute ne l'est pas, ou écrite de l'autre côté. (Le seuil d'attention est inclusif : 95 % est vert foncé ; celui
    de non-conformité exclusif : 100 % est admis.)"""
    if seuil == SEUIL_NOK:
        cote_brut, cote_ecrit = brut > seuil, ecrit > seuil
    else:
        cote_brut, cote_ecrit = brut >= seuil, ecrit >= seuil
    return cote_brut != cote_ecrit or (abs(ecrit - seuil) < 1e-12 and brut != seuil)


def taux_texte(t: Optional[float], nbsp: bool = False) -> str:
    """LE taux écrit : « 61,2 % », « 99,96 % », « 100,04 % » ; « — » sans taux ; « > 999 % » au-delà. ``nbsp`` : l'espace
    avant « % » insécable (l'écran du site)."""
    esp = NBSP if nbsp else " "
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return "—"
    if math.isinf(t) or t * 100.0 > PLAFOND:
        return f">{esp}{PLAFOND:.0f}{esp}%"
    nd = _decimales(t)
    if nd is not None:
        return f"{_texte(t * 100.0, nd)}{esp}%"
    # deux décimales cachent encore le franchissement de 100 % : le côté du seuil, écrit (100,004 % → « > 100,00 % »)
    return f"{'>' if t > SEUIL_NOK else '<'}{esp}{_texte(SEUIL_NOK * 100.0, 2)}{esp}%"


def gorge_soudure(c: Dict) -> float:
    """La gorge qu'AFFICHE une ligne de calcul du résultat (``etat.verifier`` : ``cordons``, ``cordons_saisis``) : celle de
    la SOUDURE — t pour une pleine pénétration (l'épaisseur de la pièce), p pour une ligne de la bande d'une pénétration
    partielle —, jamais le poids p/6 ou 2p/3 de la ligne ; a sinon. Les chaînes du résultat et l'étiquette des dessins la
    lisent ici (04/12/2026 : l'étiquette d'une pénétration partielle p = 6 écrivait « a 4 », le poids de la ligne du milieu)."""
    if c.get("pleine"):
        return c.get("t_piece") or c["a"]
    return c.get("bande") or c["a"]
