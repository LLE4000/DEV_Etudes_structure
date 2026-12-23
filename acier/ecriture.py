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
- ``calculee(x, nd, seuil=3)`` et ``decimales_utiles`` : une valeur CALCULÉE — ``nd`` décimales au moins, et trois chiffres
  utiles (étape 5, décision du bureau du 23/12/2026 : « M = 0,0675 kN·m », plus « 0,07 »).

Sur ``acier.formats.nb`` (appelé, jamais modifié). Bibliothèque standard seule : le moteur tourne dans le navigateur.
``api_web/commun.saisie`` et ``commun._signe`` (l'écran) en sont les COPIES NOMMÉES, liées valeur par valeur par
tests/test_api_web_ecritures.py (§ 1 ter) : l'écran ne charge pas ce fichier — l'ajouter à ``api_web/commun.py``, que
charge chaque module, le mettrait dans l'empreinte de TOUS les modules (site/web/construire.py, ``versions_modules``), et
leurs pastilles « Vérifié » tomberaient sans qu'un calcul ait changé (la raison des copies nommées ``acier.formats.fixe``
et ``nb``).
"""
import math

from acier.formats import F as _F, nb as _nb

FINE = "\u202f"                         # espace fine insécable : entre les milliers
MOINS = "\u2212"                        # le signe moins (U+2212) : jamais le trait d'union d'``acier.formats``


def signe(s: str) -> str:
    """LE signe des nombres que le moteur écrit : le trait d'union d'``acier.formats`` (« -1,50 ») devient le signe moins
    « − » ; un zéro n'a pas de signe (« -0,00 » s'écrit « 0,00 »). Un texte qui ne commence pas par « - » est rendu tel
    quel (« — », « 12,5 », « −3 »)."""
    if not s.startswith("-"):
        return s
    return s[1:] if not s.strip("-0,") else MOINS + s[1:]


def grouper(ent: str) -> str:
    """La partie entière en tranches de trois chiffres, séparées par l'espace fine insécable (le signe gardé devant)."""
    moins, chiffres = ("-", ent[1:]) if ent.startswith("-") else ("", ent)
    tranches = []
    while len(chiffres) > 3:
        chiffres, tranches = chiffres[:-3], [chiffres[-3:]] + tranches
    return moins + FINE.join([chiffres] + tranches)


def milliers(s: str) -> str:
    """Un nombre ÉCRIT (« 1437,9 », « −4300,0 »), ses milliers à l'espace fine insécable (« 1 437,9 », « −4 300,0 ») ; tout
    autre texte (« — », « > 999 % ») tel quel. Lot DH, étape 5, S3 point 10 (décision du bureau du 23/12/2026) : les termes
    des formules se lisaient « 1004 × … = 1 057,8 kN » à côté du tableau qui écrit « 1 004 »."""
    s = str(s)
    tete = s[:1] if s[:1] in ("-", MOINS) else ""
    ent, virgule, d = s[len(tete):].partition(",")
    return tete + grouper(ent) + virgule + d if ent.isdigit() else s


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
    return signe(grouper(ent) + virgule + d)


def decimales(x, nd: int = 0, dec: int = 3) -> int:
    """Les décimales que ``saisie(x, nd, dec)`` écrit : au moins ``nd``, plus si la saisie en a, ``dec`` au plus (jamais
    moins que ``nd``) — k = 100,125 : 3 ; γM2 = 1,375 à deux décimales au moins : 3 ; 1,35 : 2. Une valeur absente ou non
    finie : ``nd``."""
    return max(int(nd), len(saisie(x, nd, dec).partition(",")[2]))


# ------------------------------------------------------------------ UNE PETITE VALEUR CALCULÉE GARDE TROIS CHIFFRES UTILES
# (lot DH, étape 5, S3 point 7 — décision du bureau du 23/12/2026, reliquat 61 e) Un nombre fixe de décimales perd une petite
# valeur : 0,0675 kN·m à deux décimales s'écrivait « 0,07 », 3,7 % d'écart pour qui relit le calcul à la main ; une flèche de
# 0,00686 mm, « 0,007 ». UNE règle : ``nd`` décimales au moins, et assez pour ``CHIFFRES`` chiffres significatifs quand
# ``nd`` en laisserait moins de ``seuil`` — trois pour l'écrivain des efforts (``acier/soudures/affichage.nombre``,
# ``effort``) et pour une FORMULE (le kit des substitutions : la ligne suivante reprend le résultat) ; deux pour un résultat
# seul dans un tableau ou une phrase (le plancher, le béton, la flèche du choix de profilé), où seule une valeur réduite à UN
# chiffre utile (ou à « 0,0 ») était perdue — mesuré au corpus des notes.
CHIFFRES = 3                            # chiffres utiles d'une petite valeur calculée
MAXI_UTILES = 6                         # un millionième et moins : le bruit ou le plancher d'un calcul nul (« 0,00 »)
EXACTE = 1e-9                           # relatif : l'écriture EST la valeur (0,2 s'écrit « 0,20 », jamais « 0,200 »)


def chiffres_utiles(s) -> int:
    """Les chiffres significatifs d'un nombre ÉCRIT : « 0,0675 » en a 3, « 0,07 » un, « 0,00 » aucun, « 12,30 » quatre."""
    return len("".join(c for c in str(s) if c.isdigit()).lstrip("0"))


def decimales_utiles(x, nd: int, seuil: int = CHIFFRES) -> int:
    """Les décimales qui écrivent la valeur CALCULÉE ``x`` : ``nd``, ou plus quand ``nd`` ne lui laisserait pas ``seuil``
    chiffres significatifs — alors ``CHIFFRES`` : 0,0675 → 4 ; 0,825 → 3 ; 12,345 → 2 (``nd`` = 2). On s'arrête à la première
    écriture exacte (0,2 → 2). ``nd`` pour une valeur nulle, absente, non finie, ou d'un millionième au plus (``MAXI_UTILES``
    décimales) : le bruit d'un calcul nul (1e-13 s'écrit « 0,00 »), le plancher d'une géométrie dégénérée (le bras nul d'un
    boulon posé sur le cordon, 1e-6 mm au moteur, s'écrit « 0 mm »)."""
    nd = int(nd)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return nd
    if not math.isfinite(v) or abs(v) <= 10.0 ** -MAXI_UTILES:
        return nd
    for d in range(nd, MAXI_UTILES + 1):
        s = _F(v, d)
        if chiffres_utiles(s) >= (seuil if d == nd else CHIFFRES) or abs(lu(s) - v) <= EXACTE * max(1.0, abs(v)):
            return d
    return nd


def calculee(x, nd: int, seuil: int = CHIFFRES) -> str:
    """Une valeur CALCULÉE écrite : ``decimales_utiles`` décimales, la virgule, le signe « − » — ``calculee(0.0675, 2)`` :
    « 0,0675 » ; ``calculee(-0.825, 2)`` : « −0,825 » ; ``calculee(12.345, 2)`` : « 12,35 » ; ``calculee(0.2, 2)`` : « 0,20 » ;
    ``calculee(0.808, 1, 2)`` : « 0,808 » ; ``calculee(2.84, 1, 2)`` : « 2,8 ». « — » si elle manque ou n'est pas finie."""
    return signe(_F(x, decimales_utiles(x, nd, seuil)))


# ------------------------------------------------------------------ UNE RELATION ÉCRITE DIT CELLE DU MOTEUR
# (lot DH, étape 4, Traitement — constats de relecture « calcul » 1 à 3 et « écritures » 2 ; R10, décision du bureau du
# 19/12/2026 ; la règle de ``acier.formats.f_ecart`` et de ``api_web/commun.ecart`` : jamais « a < a ») Une relation écrite
# entre deux nombres (« Ed ≤ Rd », « p max ≤ fjd », « gauge p3 ≥ … ») est lue par ses NOMBRES : ils doivent la dire. Le
# moteur écrit un Ed saisi tel que saisi (R10) et le Rd calculé à la précision de sa ligne : « N_Ed 937,43 ≤ N_b,z,Rd
# 937,4 » se lisait faux pour N_b,z,Rd = 937,4403 (le moteur dit OK). Le côté CALCULÉ prend alors les décimales qui disent
# la relation à l'autre côté tel qu'il est ÉCRIT.
MAXI_ECART = 6                          # au-delà, les deux valeurs sont tenues pour égales (comme ``f_ecart``)


def lu(s):
    """La valeur d'un nombre ÉCRIT (« 1 234,5 », « −0,875 ») ; None s'il n'en est pas un."""
    try:
        return float(str(s).replace(MOINS, "-").replace(FINE, "").replace("\u00a0", "").replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def decimales_ecart(x, ref, nd: int, ecrire, maxi: int = MAXI_ECART) -> int:
    """Les décimales (``nd`` au moins) auxquelles ``ecrire(x, d)`` — l'écrivain du côté CALCULÉ — dit la relation de ``x``
    à ``ref``, la valeur ÉCRITE de l'autre côté (une saisie telle que saisie) : « 937,44 » pour 937,4403 à côté de
    « 937,43 » (937,4 les aurait inversés). ``nd`` si l'un manque ou n'est pas fini ; ``maxi`` au plus."""
    try:
        x, ref = float(x), float(ref)
    except (TypeError, ValueError):
        return nd
    if x != x or ref != ref or x in (float("inf"), float("-inf")) or ref in (float("inf"), float("-inf")):
        return nd
    vrai = (x > ref) - (x < ref)
    for d in range(int(nd), int(maxi) + 1):
        v = lu(ecrire(x, d))
        if v is not None and ((v > ref) - (v < ref)) == vrai:
            return d
    return int(maxi)


def relation(a, b, nd: int = 1):
    """La RELATION de deux valeurs CALCULÉES et leurs écritures : (« ≤ » quand a ≤ b, « > » sinon ; a écrit ; b écrit),
    les deux aux MÊMES décimales — ``nd``, ou plus quand ``nd`` les écrirait égales sous « > » (« p max = 20,45 MPa > fjd
    = 20,40 MPa », jamais « 20,4 > 20,4 ») ; écrites aux mêmes décimales, leur ordre écrit est celui des valeurs. Le signe
    « − » (``signe``). Lot DH, étape 4, Traitement — constat de relecture « écritures » 2 : « p max = 21,91 MPa ≤ fjd =
    20,4 MPa » était écrit en dur, quels que soient ses nombres."""
    rel = "≤" if a <= b else ">"
    d = int(nd)
    while rel == ">" and d < MAXI_ECART and _F(a, d) == _F(b, d):
        d += 1
    return rel, signe(_F(a, d)), signe(_F(b, d))
