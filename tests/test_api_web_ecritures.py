# -*- coding: utf-8 -*-
"""LES ÉCRITURES COMMUNES du site, figées (lot DH, K5.1 et K6.1) : chaque sortie est écrite ici à l'OCTET (insécables
comprises) — une retouche du formateur qui change un octet rougit, et ce fichier dit pourquoi.

1. LA RÈGLE DE SAISIE (``api_web/commun.py`` : ``saisie``, ``num``). Une valeur saisie se relit telle que l'état la GARDE :
   ``saisie(x, nd, dec)`` l'écrit avec au moins ``nd`` décimales, plus si la saisie en a, jusqu'à ``dec`` — c'est ``nb``
   avec un minimum, les milliers séparés comme ``fr`` les sépare (décision du 17/12/2026 : « 1 234,5 », jamais « -0 ») ; le
   CHAMP (``num``) ne montre jamais moins de décimales que la valeur gardée, jusqu'à six, et garde ses milliers. Par le
   routeur, comme l'écran : les champs du plan (s_s 200,5 « 201 » → « 200,5 »…).
1 ter. L'ÉCRIVAIN « COMME SAISI » DU MOTEUR (``acier/ecriture.saisie``, lot DH, étape 4) : UNE fonction, que les
   substitutions des soudures et des fondations de grue appellent (un témoin le prouve) ; ``commun.saisie`` en est la
   COPIE NOMMÉE (l'écran ne charge pas le fichier du moteur : il entrerait dans l'empreinte de tous les modules), liée ici
   valeur par valeur — une copie qui perdrait ses milliers rougit.
1 bis. LES ABSCISSES ET LES LONGUEURS EN MÈTRES du choix de profilé (``commun.metres``, décision du 17/12/2026) : l'écriture
   de la saisie quand la valeur tombe sur le millimètre, deux décimales sinon ; sa COPIE NOMMÉE du moteur
   (``acier/barre/longueurs.metres`` : le moteur n'importe pas l'écran) écrit les mêmes octets, valeur par valeur.
2. LE RAPPORT DE FLÈCHE (``api_web/fleche.py``) : « L/n », suivi de « , L = base » quand L n'est pas la portée unique ;
   « L/> 100 000 » décidé sur le nombre ÉCRIT ; la longueur de la base par la règle de saisie. Ce que la règle NA8
   (``profil_mots.longueur_base`` jusqu'au 16/12/2026) écrivait autrement est dit cas par cas : une longueur au dixième de
   millimètre dont l'arrondi à trois décimales finit par 0 (6,0004 : « 6,000 » → « 6,00 ») — la règle de saisie gagne ; un
   très grand rapport (« L/13 477 379 » → « L/> 100 000 »). Une longueur de plus de 1 000 m s'écrit « 1 234,50 », ses
   milliers séparés (la règle de saisie du 17/12/2026). Les autres sorties du choix de profilé sont les mêmes octets.
3. LA BIBLIOTHÈQUE « Autres » et LE BOIS, par le routeur : la poutre continue 8 + 2 m (le plus petit L_i/|f_i| : L/763,
   la ligne « f_max » garde la plus grande flèche et son x, la flèche de la travée qui gouverne entre parenthèses —
   décision du bureau du 16/12/2026), 6 + 4 m, la console (sa base), la plaque (sa base, L = min(a ; b) gardée), le très
   grand rapport ; l'avertissement « Flèche supérieure à L/100 » décidé sur la travée qui gouverne (la continue 8 + 2 m
   assouplie : L/76 sur la travée 2, quand l'ancienne règle écrivait « L/136 », sans avertissement — relecture du
   17/12/2026) ; la note du bois écrit le rapport obtenu, comme l'écran.

La garde de classe (tests/test_notation_fleche.py) refuse qu'on écrive « L/… » hors de ``api_web/fleche.py`` ; la garde des
saisies (tests/test_saisies_relues.py) refuse un champ qui ne montre pas la valeur gardée.

    /usr/bin/python3.12 tests/test_api_web_ecritures.py            (une dizaine de secondes)
"""
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from api_web import commun as C  # noqa: E402
from api_web import fleche as FL  # noqa: E402

OK, KO = [], []
N, F = "\u00a0", "\u202f"            # l'espace insécable, l'espace fine insécable (les milliers)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:3000].replace("\n", "\n        | ")))


def table(nom, f, cas):
    """Chaque (entrée, sortie attendue) de ``cas`` : ``f(*entrée)`` écrit EXACTEMENT la sortie."""
    faux = [(e, f(*e), s) for e, s in cas if f(*e) != s]
    chk(f"{nom} : {len(cas)} sorties figées à l'octet", not faux, faux)


# ====================================================================== 1. la règle de saisie
print("=== 1 · la règle de saisie (commun.saisie, commun.num)")
table("saisie(x, nd, dec) : au moins nd décimales, plus si la saisie en a, jusqu'à dec — jamais moins", C.saisie, [
    ((6, 2, 3), "6,00"), ((0.125, 2, 3), "0,125"), ((6.005, 2, 3), "6,005"), ((6.0049, 2, 3), "6,005"), ((2.5, 2, 3), "2,50"),
    ((0.05, 2, 3), "0,05"), ((0.001, 2, 3), "0,001"), ((0.1234, 2, 3), "0,123"),
    # (ce que la règle NA8 écrivait autrement : « 6,000 », « 2,100 » — la règle de saisie gagne)
    ((6.0004, 2, 3), "6,00"), ((2.1004, 2, 3), "2,10"),
    # (décision du 17/12/2026 : les milliers séparés comme ceux d'un résultat, « 1 234,5 » — avant : « 1234,50 », « 210000 »)
    # (lot DH, étape 4, T2 : le signe moins « − » d'un nombre écrit — avant : « -1 234,5 », « -0,375 » ; le champ garde « - »)
    ((1234.5, 2, 3), f"1{F}234,50"), ((1234.5, 1, 3), f"1{F}234,5"), ((-1234.5, 0, 3), f"−1{F}234,5"),
    ((420.125, 1, 3), "420,125"), ((1000.25, 1, 3), f"1{F}000,25"), ((999.9996, 0, 3), f"1{F}000"),
    ((125, 1, 3), "125,0"), ((125.125, 1, 3), "125,125"), ((-0.375, 0, 6), "−0,375"), ((-0.0001, 2, 3), "0,00"),
    ((200.5, 0, 3), "200,5"), ((210000, 0, 3), f"210{F}000"), ((None, 2, 3), ""), ((float("inf"), 2, 3), "—"), ((1.5, 3, 1), "1,500"),
])
# l'écriture d'une saisie et celle d'un résultat posent les mêmes milliers : un effort saisi de 1 000 kN ou plus s'écrit
# comme la résistance de sa ligne
chk("saisie et fr : les mêmes milliers (« 1 234,5 » des deux côtés ; « 12 345 678,125 »)",
    C.saisie(1234.5, 1, 3) == C.fr(1234.5, 1) and C.saisie(12345678.125, 0, 3) == f"12{F}345{F}678,125"
    and C.saisie(-1234.5, 1, 3) == C.fr(-1234.5, 1))
_VALEUR = re.compile(r'value="([^"]*)"')


def champ(valeur, dec=3, entier=False):
    return html.unescape(_VALEUR.search(C.num(["x"], valeur, "", dec=dec, entier=entier)).group(1))


table("num : le CHAMP montre la valeur gardée (jusqu'à six décimales ; dec n'en retire plus)", champ, [
    ((200.5, 0), "200,5"), ((20.5, 0), "20,5"), ((1.125, 2), "1,125"), ((-0.375, 2), "-0,375"), ((5.125,), "5,125"),
    ((38.96, 1), "38,96"), ((12.25, 1), "12,25"), ((8.125, 2), "8,125"), ((6.0049, 3), "6,0049"), ((0.05125 * 100,), "5,125"),
    ((1234.5,), f"1{F}234,5"), ((6.0000001,), "6"), ((1.23456789,), "1,234568"), ((1.5, 0, True), "2"), ((None,), ""),
    # (le champ garde SES milliers, posés sur la valeur et non sur son écriture — décision du 17/12/2026 : un champ garde
    #  C.num) : 999,9999996 s'écrit « 1000 » sans espace, comme avant (une écriture de texte en mettrait une : « 1 000 »)
    ((999.9999996,), "1000"), ((210000,), f"210{F}000"), ((-1234.5,), f"-1{F}234,5"),
])

# ====================================================================== 1 ter. l'écrivain « comme saisi » du moteur
# (lot DH, étape 4, tête — T1) UNE fonction du moteur, acier/ecriture.saisie (et ses décimales, ``decimales``), que les
# substitutions des soudures (affichage.decimales_saisie) et des fondations de grue (ecriture.decimales_saisie)
# APPELLENT ; l'écran en garde la COPIE NOMMÉE (commun.saisie : l'importer ajouterait acier/ecriture.py à l'empreinte de
# tous les modules), liée ici valeur par valeur.
print("\n=== 1 ter · l'écrivain « comme saisi » du moteur (acier/ecriture.saisie) et sa copie nommée (commun.saisie)")
from acier import ecriture as EC  # noqa: E402
from acier.soudures import affichage as AFF  # noqa: E402
from beton.fondation_grue import ecriture as WG  # noqa: E402

table("acier/ecriture.saisie(x, nd, dec) : au moins nd décimales, celles de la saisie jusqu'à dec, milliers fins", EC.saisie, [
    ((125, 1), "125,0"), ((125.125, 1), "125,125"), ((420.125, 1), "420,125"), ((28.125, 1), "28,125"), ((6.125, 1), "6,125"),
    ((1234.5, 2), f"1{F}234,50"), ((6.0004, 2), "6,00"), ((6.0049, 2), "6,005"), ((1.375, 2), "1,375"), ((0.925, 2), "0,925"),
    ((210000, 0), f"210{F}000"), ((None, 2), ""), ((float("nan"), 1), "—"), ((1.5, 3, 1), "1,500"), ((-0.0001, 2), "0,00")])
_GRILLE_S = ([k / 1000 for k in range(-3000, 3001, 7)] + [k / 8 for k in range(-400, 400)] + [k * 1.0009 for k in range(-2000, 2000, 3)]
             + [1234.5, -1234.5, 12345678.125, 999.9996, 999.9999996, 0.0005, 1e-7, -1e-7, 2.9999995, 0.0, -0.0, 7, -7, 10 ** 6]
             + [None, float("nan"), float("inf"), -float("inf")])
_ecarts_s = [(x, nd, dec, C.saisie(x, nd, dec), EC.saisie(x, nd, dec)) for x in _GRILLE_S for nd in range(0, 5) for dec in (0, 1, 2, 3, 6)
             if C.saisie(x, nd, dec) != EC.saisie(x, nd, dec)]
chk(f"la COPIE NOMMÉE de l'écran (commun.saisie) écrit les mêmes octets que acier/ecriture.saisie sur {len(_GRILLE_S)} valeurs × "
    "5 minimums × 5 maximums (signes, milliers, zéros, absentes, non finies)", not _ecarts_s, _ecarts_s[:10])
chk("l'espace des milliers est la même des deux côtés (commun.FINE = ecriture.FINE, U+202F)", C.FINE == EC.FINE == F)
_ecarts_d = [(x, nd) for x in _GRILLE_S for nd in range(0, 5)
             if EC.decimales(x, nd) != max(nd, len(EC.saisie(x, nd).partition(",")[2]))]
chk("ecriture.decimales dit les décimales que ecriture.saisie écrit (au moins nd ; nd pour une valeur absente)", not _ecarts_d, _ecarts_d[:5])
_vraie_d = EC.decimales
EC.decimales = lambda x, nd=0, dec=3: 17
try:
    _lies = (AFF.decimales_saisie(1.375, 2), WG.decimales_saisie(889.125))
finally:
    EC.decimales = _vraie_d
chk("UNE source : les décimales d'une saisie des soudures (affichage.decimales_saisie) et des fondations de grue "
    "(ecriture.decimales_saisie) sont celles de acier/ecriture (l'écrivain remplacé par un témoin : les deux le rendent)",
    _lies == (17, 17), _lies)
chk("… et elles écrivent ce qu'elles écrivaient : γM2 1,375 → 3 décimales, k 100,125 → 3, 1,35 à deux au moins → 2, "
    "889,125 → 3, 20 → 0", (AFF.decimales_saisie(1.375, 2), AFF.decimales_saisie(100.125), AFF.decimales_saisie(1.35, 2),
                             WG.decimales_saisie(889.125), WG.decimales_saisie(20)) == (3, 3, 2, 3, 0))
# mutation : une copie de l'écran qui perd ses milliers → la liaison rougit
_mute = [x for x in _GRILLE_S if C._saisie_seule(x, 1, 3) != EC.saisie(x, 1, 3)]
chk(f"mutation — une copie de l'écran sans ses milliers (commun._saisie_seule) : la liaison rougit ({len(_mute)} valeurs diffèrent)",
    len(_mute) > 0)

# ---- (T2, reliquat 38) LE SIGNE « − » : l'écrivain du moteur (acier/ecriture.signe), que les soudures appellent, et sa
# copie nommée de l'écran (commun._signe), que fr, nb et saisie appellent ; la VALEUR d'un champ garde « - » ; les
# lecteurs d'un nombre affiché (commun.lire_nombre ; js/commun.valeurSaisie, tests/test_site_js.py) lisent les deux
print("\n=== 1 ter (suite) · le signe « − » (acier/ecriture.signe, commun._signe) ; le champ garde « - » ; les lecteurs lisent les deux")
M_ = "\u2212"
table("ecriture.signe : le trait d'union d'un nombre écrit devient « − » ; un zéro perd son signe ; le reste tel quel", EC.signe, [
    (("-1,50",), f"{M_}1,50"), (("-0,00",), "0,00"), (("-0",), "0"), (("1,50",), "1,50"), (("—",), "—"), (("",), ""),
    ((f"-1{F}234,5",), f"{M_}1{F}234,5"), ((f"{M_}3",), f"{M_}3"), (("-",), "")])
_chaines = (["-1,50", "-0,00", "-0", "-0,000001", "1,50", "—", "", f"-1{F}234,5", f"{M_}3", "-", "-,5", "--2", "x-2", "-12 345"]
            + [C._nb(x, d) for x in _GRILLE_S for d in (0, 1, 3)] + [C._fixe(x, 2) for x in _GRILLE_S if x is not None and x == x
                                                                      and abs(x) != float("inf")])
_ecarts_sg = [t for t in _chaines if C._signe(t) != EC.signe(t)]
chk(f"la COPIE NOMMÉE de l'écran (commun._signe) écrit le signe comme acier/ecriture.signe sur {len(_chaines)} textes", not _ecarts_sg,
    _ecarts_sg[:10])
# (lot DH, étape 4, Traitement — T2, constat « écritures » 4) la COPIE NOMMÉE du moteur des poutres bois (ses sources
# n'importent que la bibliothèque standard), liée valeur par valeur ; et ses messages l'écrivent (« (reçu : −20) »)
from bois.poutre import entree as BE  # noqa: E402
_ecarts_bois = [t for t in _chaines if BE.signe(t) != EC.signe(t)]
chk(f"la COPIE NOMMÉE du bois (bois/poutre/entree.signe) écrit le signe comme acier/ecriture.signe sur {len(_chaines)} textes",
    not _ecarts_bois, _ecarts_bois[:10])
# (étape 5, 24/12/2026) … et sa COPIE NOMMÉE de l'écrivain « comme saisi » (une longueur redite par un message : l'entraxe, le débord)
from bois.poutre import moteur as BMO  # noqa: E402
_finies = [x for x in _GRILLE_S if x is not None and x == x and abs(x) != float("inf")]
_ecarts_bs = [(x, nd, BMO._saisie(x, nd), EC.saisie(x, nd)) for x in _finies for nd in (0, 1, 2, 3) if BMO._saisie(x, nd) != EC.saisie(x, nd)]
chk(f"la COPIE NOMMÉE du bois (bois/poutre/moteur._saisie) écrit les mêmes octets que acier/ecriture.saisie sur {len(_finies)} valeurs × 4 minimums",
    not _ecarts_bs, _ecarts_bs[:10])
try:
    BE.normaliser(dict(BE.nouvelle_poutre(), L=-20))
    _msg_bois = ""
except ValueError as e:
    _msg_bois = str(e)
chk("… et un refus du bois répète la valeur avec « − » (« (reçu : −20) », jamais « -20 »)", f"(reçu : {M_}20)" in _msg_bois, _msg_bois)
# (lot DH, étape 5) ses COPIES NOMMÉES de la valeur qu'un refus répète (``exacte``, ``repete``), liées de même ; et ses refus la
# répètent exacte, jamais à la façon de Python (avant : « (reçu : 1,23457e+07) », « (reçu : 30) » pour 30,0000001, « (reçu : list) »)
_REPETES = ([x for x in _GRILLE_S if x is not None and x == x and abs(x) != float("inf")]
            + [30.0000001, 355.0000001, 99.99999999999, 999999999999.95, 123456789012.5, 1 / 3, 1e30, -4e-7, 4e-13, 10 ** 30, -(10 ** 30)])
_ecarts_bx = [(x, BE.exacte(x), EC.exacte(x)) for x in _REPETES if BE.exacte(x) != EC.exacte(x)]
_ecarts_bx += [(str(x)[:40], BE.repete(x), EC.repete(x)) for x in _REPETES + [None, True, False, float("nan"), float("inf"), "abc", "", "x" * 80,
                                                                             [1, 2], (), {"a": 1}, object()] if BE.repete(x) != EC.repete(x)]
chk(f"les COPIES NOMMÉES du bois (bois/poutre/entree.exacte et repete) écrivent les mêmes octets que acier/ecriture sur {len(_REPETES)} valeurs, "
    "et sur douze saisies de toute sorte", not _ecarts_bx, _ecarts_bx[:6])


def _refus_bois(**champs):
    try:
        BE.normaliser(dict(BE.nouvelle_poutre(), **champs))
    except ValueError as e_:
        return str(e_)
    return ""


_REFUS_BOIS = [(dict(L=12345678), f"entre 0,5 et 30 m (reçu : 12{F}345{F}678)"), (dict(L=30.0000001), "entre 0,5 et 30 m (reçu : 30,0000001)"),
               (dict(h=3000, standard=False), f"entre 40 et 2{F}500 mm (reçu : 3{F}000)"), (dict(charges=[1]), "(reçu : une liste)"),
               (dict(b="abc"), "La largeur b (« abc ») contredit")]
_mal_dits = [(att, _refus_bois(**k)) for k, att in _REFUS_BOIS if att not in _refus_bois(**k)]
chk("… un refus du bois répète la saisie exacte : « (reçu : 12 345 678) », « (reçu : 30,0000001) », « (reçu : une liste) »", not _mal_dits, _mal_dits)
_vraie_e = BE.exacte
BE.exacte = lambda x: f"{x:.6g}".replace(".", ",")
try:
    _rouge_e = [att for k, att in _REFUS_BOIS if att not in _refus_bois(**k)]
finally:
    BE.exacte = _vraie_e
chk(f"mutation — l'écriture à six chiffres rendue au bois : {len(_rouge_e)} refus sur {len(_REFUS_BOIS)} rougissent", len(_rouge_e) >= 3, _rouge_e)
# (même Traitement) l'entier que l'enrobage refuse : « reçu −20 ». Étape 5 : sa copie à lui (``entier_ecrit``) a disparu — la copie des
# moteurs béton, ``beton.refus.nombre``, liée valeur par valeur par tests/test_saisies_beton.py (K4.5), l'écrit, milliers compris
from beton.enrobage import entree as ENR  # noqa: E402
_msgs_enr = []
for _x in (-20, 7000000000, 10 ** 400, -(10 ** 400)):
    try:
        ENR._entier(_x, "Ø max des armatures principales", 6, 50)
        _msgs_enr.append("")
    except ValueError as e:
        _msgs_enr.append(str(e))
chk("un refus de l'enrobage répète la valeur avec « − » et ses milliers (« reçu −20 », « reçu 7 000 000 000 mm » ; 10⁴⁰⁰ : « un nombre démesuré »), "
    "par l'écrivain des moteurs béton", f"reçu {M_}20)" in _msgs_enr[0] and f"reçu 7{F}000{F}000{F}000 mm)" in _msgs_enr[1]
    and all("reçu un nombre démesuré)" in m for m in _msgs_enr[2:]) and not hasattr(ENR, "entier_ecrit"), _msgs_enr)
# (même Traitement, constat « écritures » 4) les autres écrivains du moteur que le signe touchait : la cornière (ses textes et
# ses refus : « Y − dy − d0/2 = −34 mm »), le taux d'armature (« lit : −20 hors du domaine »), un maintien hors de la barre
from acier.corniere import entree as CNE  # noqa: E402
from beton.taux import entree as TXE  # noqa: E402
from acier.barre import entree as BRE, statique as BST  # noqa: E402
# (lot DH, étape 5) la valeur qu'un refus répète a UNE source, ``acier.ecriture.exacte`` : ``entree._exact`` en était une autre
from acier import ecriture as ECR_  # noqa: E402
chk("la cornière écrit un négatif avec « − » (``_g``, ``ecriture.exacte``, ``_f`` : « −34 », « −20 », « −11,5 »)",
    (CNE._g(-34.0), ECR_.exacte(-20.0), CNE._f(-11.5, 1)) == (f"{M_}34", f"{M_}20", f"{M_}11,5") and not hasattr(CNE, "_exact"),
    (CNE._g(-34.0), ECR_.exacte(-20.0), CNE._f(-11.5, 1)))
try:
    TXE._entier(-20, "barres n° 1 · lit", "lit")
    _msg_tx = ""
except ValueError as e:
    _msg_tx = str(e)
_b = BRE.nouvelle_barre("B1")
_b["maintiens"] = [{"x": -20, "genre": BST.GENRES_MAINTIEN[0]}]
try:
    BRE.normaliser(_b)
    _msg_br = ""
except Exception as e:  # noqa: BLE001
    _msg_br = str(e)
chk("… le taux d'armature (« lit : −20 hors du domaine ») et le maintien d'une barre (« maintien à −20 m ») aussi",
    f"lit : {M_}20 hors du domaine" in _msg_tx and f"maintien à {M_}20 m" in _msg_br, (_msg_tx, _msg_br))
chk("UNE source dans le moteur : le signe des soudures (affichage.signe) est celui de acier/ecriture",
    AFF.signe("-1,50") == EC.signe("-1,50") == f"{M_}1,50" and AFF.signe("-0,00") == "0,00"
    and AFF.signe.__code__.co_names.count("signe") == 1 and "EC" in AFF.signe.__code__.co_names)
table("commun.fr, nb, saisie, metres, qte : un négatif écrit « − » (avant : « -10,1 », « -2,35 », « -0,875 »)",
      lambda f, *a: f(*a), [
          ((C.fr, -10.1, 1), f"{M_}10,1"), ((C.fr, -1234.5, 1), f"{M_}1{F}234,5"), ((C.fr, -0.04, 1), "0,0"), ((C.nb, -2.35), f"{M_}2,35"),
          ((C.nb, -0.0004), "0"), ((C.saisie, -0.875, 2, 3), f"{M_}0,875"), ((C.metres, -0.875), f"{M_}0,875"),
          ((C.metres, -2.2222), f"{M_}2,22"), ((C.fr, 10.1, 1), "10,1"), ((C.nb, 2.35), "2,35")])
chk("… et la VALEUR d'un champ garde le trait d'union (« -0,375 », « -1 234,5 », un entier « -5 ») : le moteur la relit",
    (champ(-0.375, 2), champ(-1234.5), champ(-5, 0, True)) == ("-0,375", f"-1{F}234,5", "-5"),
    (champ(-0.375, 2), champ(-1234.5), champ(-5, 0, True)))
table("commun.lire_nombre lit le signe « − » que l'écran écrit (un nombre copié d'un texte et collé dans un champ) — avant : None",
      C.lire_nombre, [((f"{M_}0,875",), -0.875), (("-0,875",), -0.875), ((f"{M_}1{F}234,5",), -1234.5), ((f"{M_}20",), -20.0),
                      (("0,5",), 0.5), ((f"{M_}",), None), (("abc",), None)])
chk("lire_auto (un champ « vide = automatique ») le lit aussi", C.lire_auto(f"{M_}3,5") == -3.5, C.lire_auto(f"{M_}3,5"))
# mutation : une écriture de l'écran qui garde le trait d'union → la liaison du signe rougit
chk("mutation — un fr qui garde le trait d'union (« -10,1 ») : le contrôle du signe de l'écran rougit",
    (C._grouper(C._fixe(-10.1, 1).partition(".")[0]) + ",1") != f"{M_}10,1")

# ====================================================================== 1 bis. les abscisses et les longueurs en mètres
print("\n=== 1 quater · un texte du MOTEUR posé dans la page (commun.milliers, indices, phrase, terme_fx ; lot DH, étape 5)")
table("milliers(texte) : un nombre d'au moins quatre chiffres a son espace fine, une puissance comprise ; jamais une norme, une désignation, "
      "une date, une édition", C.milliers, [
          (("J = 22300 mm²",), f"J = 22{F}300 mm²"), (("0,04 × 1000 × 200",), f"0,04 × 1{F}000 × 200"), (("0,45 × 1100³/(3 × 210000)",), f"0,45 × 1{F}100³/(3 × 210{F}000)"),
          (("η = 1557,4 %",), f"η = 1{F}557,4 %"), (("= 2000 mm",), f"= 2{F}000 mm"), (("R·2000",), f"R·2{F}000"), (("12 345 mm",), "12 345 mm"),
          # (24/12/2026 : « 42,5/68438 » restait collé, « 5/ » pris pour le jour d'une date)
          (("× 42,5/68438 ; 63,82/1870",), f"× 42,5/68{F}438 ; 63,82/1{F}870"), (("150/6 + 3/1250",), f"150/6 + 3/1{F}250"),
          (("EN 1993-1-8:2005, DIN 1025/1026, ISO 7089",), "EN 1993-1-8:2005, DIN 1025/1026, ISO 7089"), (("HEA 1000, 1000 AA, Panneau 1250×625×18",), "HEA 1000, 1000 AA, Panneau 1250×625×18"),
          (("New Steel Construction, mai 2018)",), "New Steel Construction, mai 2018)"), (("10/11/2026, 11/2026, Ergon 2018 · M_Rd, (Clapeyron, 1857)",), "10/11/2026, 11/2026, Ergon 2018 · M_Rd, (Clapeyron, 1857)"),
          # (l'édition d'une norme et son amendement ; la même forme avec un nombre se groupe)
          (("EN 1993-1-8, 2005 + AC:2009, 2004 + A1 ; 2005 + 12 = 2017 mm",), f"EN 1993-1-8, 2005 + AC:2009, 2004 + A1 ; 2{F}005 + 12 = 2{F}017 mm"),
      ])
table("indices(texte) : le symbole des moteurs de l'acier prend son indice, un mot, un sigle, une nuance, une unité non", C.indices, [
    (("VEd ≤ Fv,Rd = 0,6·fub·A/γM2",), "V_Ed ≤ F_v,Rd = 0,6·f_ub·A/γ_M2"), (("Mj,Rd non défini",), "M_j,Rd non défini"), (("Ft,1 et FT,2",), "F_t,1 et F_T,2"),
    (("assemblage long, rive, droit, l'axe, trous",), "assemblage long, rive, droit, l'axe, trous"), (("EN 1993, HEA 300, S355, C30/37, M20, 12 kNm, 345 MPa",), "EN 1993, HEA 300, S355, C30/37, M20, 12 kNm, 345 MPa"),
    (("Fz² ≤ N⁰Rk,c",), "F_z² ≤ N_Rk,c⁰"), (("σ'v0",), "σ'_v0"),
    # (24/12/2026) un symbole et son argument, une fonction ; « et » : la pince, puis la conjonction
    (("Mw(x) ≤ FT,Rd(rangée), FC,Rd ; ln(0,76) ; max(e1,t)",), "M_w(x) ≤ F_T,Rd(rangée), F_C,Rd ; ln(0,76) ; max(e_1,t)"),
    (("w·(et + eb), et = min(e1 ; 5d) et le reste",), "w·(e_t + e_b), e_t = min(e_1 ; 5d) et le reste"), (("Mmax·1000/YH ; FT1 = 352",), "M_max·1000/YH ; F_T1 = 352"),
])
table("phrase(texte) : échappée, ses symboles indexés, ses milliers séparés", C.phrase, [
    (("fub = 1000 N/mm² < fu & VEd",), f"f<sub>ub</sub> = 1{F}000 N/mm² &lt; f<sub>u</sub> &amp; V<sub>Ed</sub>"),
    (("V_ELS à y_G",), "V<sub>ELS</sub> à y<sub>G</sub>")])
chk("une ligne de calcul écrit ses termes comme son résultat (« 0,04 × 1 000 × 200 = 8 000 mm² »), un taux de quatre chiffres aussi (« 1 455,3 % »)",
    f"<span>0,04 × 1{F}000 × 200</span>" in C.lignes_fx([{"parts": ["A_s,max", "0,04·b·h", "0,04 × 1000 × 200"], "res": f"8{F}000 mm²"}])
    and [C.pc(v) for v in (64, 63.7, 1455.3, 2018)] == ["64", "63,7", f"1{F}455,3", f"2{F}018"],
    (C.lignes_fx([{"parts": ["A_s,max", "0,04·b·h", "0,04 × 1000 × 200"], "res": "8000 mm²"}]), C.pc(1455.3), C.pc(2018)))

print("\n=== 1 bis · les abscisses et les longueurs en mètres du choix de profilé (commun.metres, longueurs.metres)")
from acier.barre import longueurs as LG  # noqa: E402
table("metres : la saisie quand la valeur tombe sur le millimètre, deux décimales sinon", C.metres, [
    ((6.125,), "6,125"), ((0.125,), "0,125"), ((3.125,), "3,125"), ((6,), "6,00"), ((6.005,), "6,005"), ((0.505,), "0,505"),
    ((6.505,), "6,505"), ((0.505 + 6.0,), "6,505"), ((3.111,), "3,111"), ((0.0,), "0,00"), ((-0.0,), "0,00"),
    # (une position CALCULÉE : deux décimales — l'extrême de la console de 4 m, une fraction de portée, L/9)
    ((40 / 18,), "2,22"), ((28 / 9,), "3,11"), ((6.3105,), "6,31"), ((6.0004,), "6,00"), ((1234.5678,), f"1{F}234,57"),
    ((1234.5,), f"1{F}234,50"), ((None,), "—"), ((float("nan"),), "—"), ((float("inf"),), "—")])
_GRILLE = ([k / 1000 for k in range(-2000, 12001, 7)] + [k / 1000 + 1e-7 for k in range(0, 3000, 13)]
           + [k / 9 for k in range(-50, 400)] + [k * 0.0625 for k in range(0, 300)] + [1e6 + 0.125, 123456.7891, -5e-10, 3.0000000002]
           + [2.2222222, 6.25 + 6.253e-4, 1e-12, None, float("nan"), float("inf"), -float("inf")])
_ecarts = [(x, C.metres(x), LG.metres(x)) for x in _GRILLE if C.metres(x) != LG.metres(x)]
chk(f"la COPIE NOMMÉE du moteur (acier/barre/longueurs.metres) écrit les mêmes octets que commun.metres sur {len(_GRILLE)} valeurs "
    "(saisies au millimètre, positions calculées, signes, milliers, absentes)", not _ecarts, _ecarts[:10])
chk("le seuil « tombe sur le millimètre » est le même des deux côtés (commun.SUR_LE_MM = longueurs.SUR_LE_MM)",
    C.SUR_LE_MM == LG.SUR_LE_MM, (C.SUR_LE_MM, LG.SUR_LE_MM))
# par le routeur, comme l'écran : les champs du plan (K5.1), chacun depuis un départ où il existe
from outils_gardes import rejeu as RJ  # noqa: E402

M_ = RJ.cas_reference()


def montre(cle, nom, chemin, valeur, pas=()):
    if nom is None:
        etat = RJ.req(cle, {"action": "nouveau"})["etat"]
    else:
        etat = RJ.rejouer(cle, next(c for c in M_.CAS[cle] if c["nom"] == nom)["pas"])[0]
    for ch, v in pas:
        etat = RJ.req(cle, {"action": "modifier", "etat": etat, "chemin": ch.split("/"), "valeur": v})["etat"]
    r = RJ.req(cle, {"action": "modifier", "etat": etat, "chemin": chemin.split("/"), "valeur": valeur})
    if not r.get("ok") or r.get("message"):
        return f"refus : {r.get('message') or r.get('erreur')}"
    return RJ.champs(r).get(chemin, {}).get("valeur")


T1 = "T1 du cahier : grue tour 125 EC-B (> 39 m HSC), 8 mois, montage et démontage forcés"
POTEAU = "poteau-poutre en efforts imposés (HEB 200, 5 m : service 300 kN et 20 kN·m, ELU 420 kN et 28 kN·m)"
# (lot DH, étape 4, P11, reliquat 37 — décision du bureau du 19/12/2026 ; le contrôle SUIT) la portée du choix de profilé
# tapée « 6,0049 » n'est plus gardée : une longueur en mètres se saisit au millimètre, au-delà elle est REFUSÉE avec son
# message (api_web/profil._au_mm) — contrôlé plus bas ; l'écrivain du champ garde ses décimales (la table de num ci-dessus)
ROUTEUR = [("profil", None, "appuis/ss", "200,5", (), "201"), ("profil", None, "appuis/c", "20,5", (), "21"),
           ("profil", POTEAU, "historique/Cd", "1,125", (), "1,13"),
           ("fondation_grue", None, "conception/niveaux/dessus_m", "-0,375", (), "-0,38"),
           ("saf", None, "armatures/enrobage", "5,125", (), "5,12"),
           ("prix_grues", T1, "g/hsc_m", "38,96", (), "39"), ("prix_grues", T1, "g/voie_m", "12,25", (("g/chassis", "roulant"),), "12,3"),
           ("prix_grues", T1, "g/heures_jour", "8,125", (), "8,13")]
faux = []
for cle, nom, chemin, valeur, pas, avant in ROUTEUR:
    vu = montre(cle, nom, chemin, valeur, pas)
    if vu != valeur:
        faux.append((cle, chemin, valeur, vu))
chk(f"par le routeur, les {len(ROUTEUR)} champs du plan montrent la valeur tapée : " + " ; ".join(
    f"{c} {ch} « {a} » → « {v} »" for c, _n, ch, v, _p, a in ROUTEUR), not faux, faux)
_refus37 = montre("profil", None, "travees/0", "6,0049")
chk("par le routeur, une portée du choix de profilé tapée au-delà du millimètre (« 6,0049 ») est refusée avec son message "
    "(reliquat 37)", str(_refus37).startswith("refus : Saisie refusée : portée : « 6,0049 » — une longueur se saisit au millimètre"),
    _refus37)
# une valeur CONVERTIE posée dans un champ (le Générateur SAF garde la limite en kg/cm² et la montre dans l'unité choisie,
# arrondie À LA SOURCE à nd + 3 décimales, saf_saisie._limite) : le champ montre cette valeur — avant, ``dec`` la coupait à
# trois décimales (kPa « 49,033 », MPa « 0,049 » ; une saisie de 1,2345 kg/cm² se relisait « 1,234 »)
_saf = RJ.req("saf", {"action": "nouveau"})["etat"]
_lim = []
for _depart in (None, "1,2345"):
    _e = _saf if _depart is None else RJ.req("saf", {"action": "modifier", "etat": _saf, "chemin": ["limite"], "valeur": _depart})["etat"]
    _lim.append(tuple(RJ.champs(RJ.req("saf", {"action": "modifier", "etat": _e, "chemin": ["options", "unite"], "valeur": u}))
                      .get("limite", {}).get("valeur") for u in ("kgcm2", "kpa", "mpa")))
chk("SAF, la limite dans chaque unité (kg/cm², kPa, MPa) : 0,5 kg/cm² « 0,5 » · « 49,0333 » · « 0,049033 » ; 1,2345 kg/cm² tapé "
    "« 1,2345 » · « 121,0631 » · « 0,121063 » (avant : « 49,033 », « 0,049 » ; « 1,234 »)",
    _lim == [("0,5", "49,0333", "0,049033"), ("1,2345", "121,0631", "0,121063")], _lim)

# ====================================================================== 2. le rapport de flèche
print("\n=== 2 · le rapport de flèche (api_web/fleche.py)")
table("longueur_base : la longueur de la base, par la règle de saisie (saisie(x, 2, 3))", FL.longueur_base, [
    ((2,), "2,00"), ((3,), "3,00"), ((0.125,), "0,125"), ((0.05,), "0,05"), ((0.1234,), "0,123"), ((0.001,), "0,001"),
    ((6.0004,), "6,00"), ((1234.5,), f"1{F}234,50")])
table("rapport : « L/n », « L/> 100 000 » décidé sur le nombre ÉCRIT (99 999,6 s'écrirait « 100 000 »)", FL.rapport, [
    ((610.2,),  "L/610"), ((1364.0,), f"L/1{F}364"), ((763.3153,), "L/763"), ((99999.4,), f"L/99{F}999"),
    ((99999.5,), f"L/>{N}100{F}000"), ((99999.6,), f"L/>{N}100{F}000"), ((100000.0,), f"L/>{N}100{F}000"),
    ((2021756.0,), f"L/>{N}100{F}000"), ((13477379.0,), f"L/>{N}100{F}000"), ((None,), ""), ((0.0,), ""), ((float("inf"),), "")])
CONSOLE = {"rapport": 315.0, "L_ref": 4.0, "longueur": 2.0, "origine": "console", "travee": None, "facteur": 2, "portee": False}
TRAVEE2 = {"rapport": 763.3, "L_ref": 2.0, "longueur": 2.0, "origine": "travee", "travee": 2, "facteur": 1, "portee": False}
PORTEE = {"rapport": 599.4, "L_ref": 6.0, "longueur": 6.0, "origine": "travee", "travee": 1, "facteur": 1, "portee": True}
DEBORD = {"rapport": 383.2, "L_ref": 4.0, "longueur": 2.0, "origine": "debord_droit", "travee": None, "facteur": 2, "portee": False}
SEULE = {"rapport": 814.0, "L_ref": 6.0, "longueur": 6.0, "origine": "travee", "travee": 1, "facteur": 1, "portee": False}
PLAQUE = {"rapport": 62.2, "L_ref": 2.0, "longueur": 2.0, "origine": "cote", "cote": "b", "portee": False}
table("rapport_fleche : « L/n », sa base d'un tenant (insécables), séparée par la virgule", FL.rapport_fleche, [
    ((CONSOLE, [2.0]), f"L/315, L{N}={N}2{N}×{N}2,00{N}m"), ((TRAVEE2, [8.0, 2.0]), f"L/763, L{N}={N}L2{N}={N}2,00{N}m"),
    ((PORTEE, [6.0]), "L/599"), ((DEBORD, [6.0]), f"L/383, L{N}={N}2{N}×{N}2,00{N}m"), ((SEULE, [6.0]), f"L/814, L{N}={N}6,00{N}m"),
    ((PLAQUE, ()), f"L/62, L{N}={N}b{N}={N}2,00{N}m"), ((dict(PLAQUE, rapport=2021756.0), ()), f"L/>{N}100{F}000, L{N}={N}b{N}={N}2,00{N}m"),
    ((dict(DEBORD, longueur=0.125, L_ref=0.25), [6.0]), f"L/383, L{N}={N}2{N}×{N}0,125{N}m"), ((dict(CONSOLE, rapport=None), [2.0]), "")])
table("limite : « L/300 » (une valeur de norme), « L/100, L = 2 × 2,00 m » (un seuil, avec sa base)", FL.limite, [
    ((300,), "L/300"), ((250,), "L/250"), ((100, CONSOLE, [2.0]), f"L/100, L{N}={N}2{N}×{N}2,00{N}m"),
    ((100, TRAVEE2, [8.0, 2.0]), f"L/100, L{N}={N}L2{N}={N}2,00{N}m")])
# (lot DH, étape 4, P9 — K6.2) l'ajout ADDITIF du garde-corps : la lettre de la longueur (« H » d'un montant, « e » d'une console)
# et n tel que saisi ; les entiers ci-dessus (le bois, le profil, la bibliothèque) s'écrivent comme avant, à l'octet
table("limite (garde-corps) : « H/100 » d'un montant, « e/100 » d'une console, n tel que saisi (« L/100,125 », avant « L/100 »)",
      lambda n, lettre="L": FL.limite(n, lettre=lettre), [((100, "H"), "H/100"), ((100, "e"), "e/100"), ((100.125,), "L/100,125"),
                                                         ((1000, "H"), f"H/1{F}000")])
from api_web import profil_mots as PM  # noqa: E402
chk("le choix de profilé n'en garde que deux enveloppes : profil_mots.rapport_fleche et base_fleche écrivent les octets du formateur",
    PM.rapport_fleche(DEBORD, [6.0]) == FL.rapport_fleche(DEBORD, [6.0]) and PM.base_fleche(TRAVEE2, [8, 2]) == FL.base_fleche(TRAVEE2, [8, 2])
    and not hasattr(PM, "longueur_base"))

# ====================================================================== 3. la bibliothèque et le bois, par le routeur
print("\n=== 3 · la bibliothèque « Autres » et le bois, par le routeur")


def texte(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h or ""))).strip()


def consulter(rub, prm):
    return RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": rub, "params": prm})


EX = json.load(open(os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json"), encoding="utf-8"))["cas"]


def poutre(prm):
    rep = consulter("poutres", prm)
    t = texte(rep["tableau"])
    i = t.find("f max")
    return t[i:t.find(" Feuille de calcul", i)], texte(rep["bande"]).split(" Hypothèses")[0]


ATTENDU = {
    # (lot DH, étape 5 : la travée a son indice, « L = L₂ » — lu « L 2 » ici, comme « f max »)
    "continue82": ("f max flèche −5,87 mm x = 4,62 m · L/763, L = L 2 = 2,00 m (2,62 mm en x = 9,02 m)",
                   "−5,87 mm f max flèche maximale en x = 4,62 m · L/763, L = L 2 = 2,00 m (2,62 mm en x = 9,02 m) · E·I = 2 100,0 kN·m²"),
    "continue64": ("f max flèche 4,58 mm x = 8,10 m · L/873, L = L 2 = 4,00 m",
                   "4,58 mm f max flèche maximale en x = 8,10 m · L/873, L = L 2 = 4,00 m · E·I = 21 000,0 kN·m²"),
    "console2": ("f max flèche 12,70 mm x = 2,00 m · L/315, L = 2 × 2,00 m",
                 "12,70 mm f max flèche maximale en x = 2,00 m · L/315, L = 2 × 2,00 m · E·I = 2 100,0 kN·m²"),
}
AVANT = {"continue82": "L/1 364", "continue64": "L/1 309", "console2": "2L/315"}
for cle, (ligne, bande) in ATTENDU.items():
    lu = poutre(EX[f"bibliotheque/{cle}"]["params"])
    chk(f"poutre {cle} : la ligne « f_max » et la bande — « {ligne[13:]} » (avant : « {AVANT[cle]} »)", lu == (ligne, bande), lu)
souple = texte(consulter("poutres", dict(EX["bibliotheque/console2"]["params"], I=200))["bande"])
chk("console E·I = 420 kN·m² : « L/63, L = 2 × 2,00 m » et « Flèche supérieure à L/100, L = 2 × 2,00 m : hors du domaine… » "
    "(avant : « 2L/63 », « 2L/100 »)", "· L/63, L = 2 × 2,00 m ·" in souple and "Flèche supérieure à L/100, L = 2 × 2,00 m : hors du domaine" in souple
    and "2L" not in souple, souple)
# (relecture du 17/12/2026) l'avertissement « Flèche supérieure à L/100 » est décidé sur le rapport de la travée qui
# GOUVERNE, comme la bande l'écrit : la continue 8 + 2 m assouplie (E·I = 210 kN·m²) l'a — L/76 sur la travée 2 —, quand la
# plus grande flèche rapportée à la plus grande travée (l'ancienne règle) écrirait « L/136 », sans avertissement
souple82 = texte(consulter("poutres", dict(EX["bibliotheque/continue82"]["params"], I=100))["bande"]).split(" Hypothèses")[0]
chk("continue 8 + 2 m, E·I = 210 kN·m² : la bande et l'avertissement « Flèche supérieure à L/100, L = L2 = 2,00 m » à l'octet "
    "(l'ancienne règle : « L/136 », sans avertissement)",
    souple82 == ("−58,65 mm f max flèche maximale en x = 4,62 m · L/76, L = L 2 = 2,00 m (26,20 mm en x = 9,02 m) · E·I = 210,0 kN·m² "
                 "Flèche supérieure à L/100, L = L 2 = 2,00 m : hors du domaine des petites déformations, le résultat n'est qu'indicatif."),
    souple82)
egales = poutre({"modele": "continue", "nt": 2, "L1": 6, "L2": 6, "rig": "libre", "E": 210000, "I": 10000, "g": "f"})[1]
chk("continue 6 + 6 m (une seule portée) : « L/1 795 », sans base ni parenthèse", "· L/1 795 · E·I" in egales and "L =" not in egales, egales)
tg = poutre({"modele": "appuis", "L1": 1, "v1": 0.0001, "rig": "libre", "E": 210000, "I": 100000, "g": "f"})[1]
chk("très grand rapport d'une poutre : « L/> 100 000 » (avant : rien)", "· L/> 100 000 · E·I" in tg, tg)
for nom, prm, att in (("plaque 3 × 2 m", {"a": 3, "b": 2, "g": "w"}, "· L/62, L = b = 2,00 m ·"),
                      ("plaque 2 × 3 m", {"a": 2, "b": 3, "g": "w"}, "· L/62, L = a = 2,00 m ·"),
                      ("plaque 4 × 1 m L-A-L-A", {"a": 4, "b": 1, "t": 200, "bx0": "L", "bxa": "L", "by0": "A", "byb": "A", "g": "w"},
                       "· L/> 100 000, L = b = 1,00 m ·")):
    b_ = texte(consulter("plaques", prm)["bande"])
    chk(f"{nom} : la bande écrit sa base « {att[2:-2]} »", att in b_, b_)
from bois.poutre import moteur as BMO  # noqa: E402
from bois.poutre import note as BNT  # noqa: E402
r_ = BMO.verifier(BMO.nouvelle_poutre())
ver_ = [BNT._verdict(r_, v)["texte"] for v in r_["verifications"] if v["groupe"] == BMO.ELS]
chk("la note du bois écrit le rapport obtenu, comme l'écran : « w_inst = 6,56 mm (L/610) ≤ L/300 = 13,33 mm », « w_net,fin = 8,99 mm "
    "(L/445) ≤ L/250 = 16,00 mm »", ver_ == [f"$w_{{inst}}$ = 6,56{N}mm (L/610) ≤ L/300 = 13,33{N}mm",
                                             f"$w_{{net,fin}}$ = 8,99{N}mm (L/445) ≤ L/250 = 16,00{N}mm"], ver_)
ecran_ = [texte(x) for x in re.findall(r'<span class="cmp">(.*?)</span>', RJ.req("bois", {"action": "nouveau"})["resultat"]) if "L/" in x]
chk("l'écran du bois, les mêmes rapports : « w inst = 6,56 (L/610) ≤ L/300 = 13,33 mm »",
    ecran_ == ["w inst = 6,56 (L/610) ≤ L/300 = 13,33 mm", "w net,fin = 8,99 (L/445) ≤ L/250 = 16,00 mm"], ecran_)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
