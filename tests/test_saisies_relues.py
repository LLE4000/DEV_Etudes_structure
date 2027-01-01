# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « la saisie relue telle que saisie » (lot DH, classe 5 ; plan G2, K5.1 à K5.3, K4.9) — un DIFFÉRENTIEL.

Le défaut de la classe : une valeur TAPÉE est réécrite avec le formateur d'un RÉSULTAT (deux décimales en m, une en kN,
aucune en mm) dans un en-tête, un dessin, un bandeau, un résumé, la note — ou dans son propre champ. 6,005 m s'écrit
« 6,00 m » (arrondi vers le bas : la valeur a l'air ronde) ; le Prix des grues arrondit AU PAIR (12,25 → « 12,2 ») ; un
débord de 0,505 s'écrit de trois façons dans la même note (« 0,51 », « 0,50 » — une différence de positions —,
« 0,505 »). Chercher une écriture arrondie nouvelle ne suffit pas : « 6,00 » était déjà là avant la saisie.

LE DIFFÉRENTIEL, champ par champ (tests/outils_gardes/rejeu.py ; chaque champ numérique de chaque module, depuis la note
neuve, la fin de chaque cas de référence et les départs EN PLUS d'un champ qui n'existe que dans une variante — la voie
du Prix des grues — ; un champ répété ne compte qu'une fois ; le Prix des grues avec son carnet) :
1. AVANT, la valeur b du champ : chaque LIEU où b s'écrit (le fragment, la surface, les deux mots qui précèdent le nombre
   et son rang parmi eux ; dans la note PDF, la ligne) ;
2. une SONDE b + Δ (Δ = 1, ou 10 au-delà de 1 000) dit lesquels de ces lieux RÉPÈTENT la saisie (ils l'écrivent exactement)
   — les autres sont des rencontres (un « 6 » qui n'a rien à voir) ; une SECONDE sonde b + 2Δ confirme chaque lieu jugé
   fautif (un nombre venu au même rang par hasard ne suit pas deux sondes) ; un renvoi de norme n'est pas lu ;
3. la SAISIE b + δ (δ selon l'unité : 0,005 et 0,25 pour un mètre — l'arrondi vers le bas, l'arrondi au pair —, 0,5 pour
   un mm ou un cm, 0,125 sinon), tapée EN FRANÇAIS : chaque lieu qui répète la saisie doit écrire b + δ EXACTEMENT (une
   écriture plus longue de zéros est la même valeur), et le champ doit MONTRER la valeur gardée.
Chaque champ (un gabarit) est sondé UNE fois, depuis le départ où sa valeur est NON NULLE et s'écrit le plus souvent
(constat de relecture du 16/12/2026 : un champ sondé depuis 0 — un débord nul, un effort nul — n'a pas d'écho : la cote
d'un débord n'existe pas à débord nul ; les départs EN PLUS du choix de profilé lui donnent des débords et des efforts
non nuls). Un champ qui n'a AUCUN écho depuis son départ n'est pas jugé : il est COMPTÉ et NOMMÉ. La note PDF des 12
modules qui en font est relue de même, pour les champs dont la valeur s'y écrit.
Les fautes de 38a8e33 sont au registre (tests/donnees/registres/saisies_relues.json), qui ne peut que rétrécir.

    /usr/bin/python3.12 tests/test_saisies_relues.py            (quelques minutes : voir « Durée »)
    /usr/bin/python3.12 tests/test_saisies_relues.py profil     (une passe RESTREINTE à des modules)
"""
import collections
import copy
import re
import sys
import os
import time
from decimal import Decimal

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402

NOM = "saisies_relues"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:4000].replace("\n", "\n        | ")))


# ====================================================================== les écarts δ, selon l'unité (écrits une fois)
def deltas(unite: str) -> tuple:
    """Les écarts tapés : 0,005 et 0,25 pour un mètre (l'arrondi vers le BAS à deux décimales, l'arrondi AU PAIR à une),
    0,5 pour un mm ou un cm (l'arrondi à l'entier), 0,125 sinon — un effort, une charge, un coefficient, des heures, des
    degrés (à deux décimales « ,13 » ou « ,12 » au pair ; à une, « ,1 » ; à l'entier, rien)."""
    u = (unite or "").strip()
    if u == "m":
        return (Decimal("0.005"), Decimal("0.25"))
    if u in ("mm", "cm"):
        return (Decimal("0.5"),)
    return (Decimal("0.125"),)


# les lieux JUSTIFIÉS : un nombre égal à la saisie qui n'EST pas la saisie relue — une valeur CALCULÉE, ou une écriture
# qu'une décision du bureau garde ; (module, gabarit du champ — une expression —, mots qui précèdent — une expression —,
# raison[, VOISINAGE]). Le voisinage (une expression, facultative) se lit sur le texte qui ENTOURE le nombre écrit
# (``VOISIN`` caractères de part et d'autre au plus, dans son texte), le nombre remplacé par « ⟦⟧ » : il dit le CONTEXTE
# d'une écriture — une substitution de formule, une ligne « Ed ≤ Rd » —, jamais un lieu un à un. Une entrée s'y ajoute avec
# sa raison, jamais pour faire taire une faute ; une entrée qui n'excuse plus rien en sort (lot DH, étape 3, 18/12/2026 :
# les cinq abscisses et longueurs « CALCULÉES » du choix de profilé — x à l'appui, au bout d'un débord, L y, L z, L d —
# s'écrivent désormais comme la saisie dont elles se déduisent, ``commun.metres`` : elles ne justifiaient plus rien).
# Les efforts SAISIS du choix de profilé (efforts imposés, N d'un cas) : leurs substitutions et leurs lignes « Ed ≤ Rd »
EFFORTS_PROFIL = r"efforts/(?:service|elu)/(?:N|My|Mz|Vz|Vy)|cas/#/N"
# Les efforts SAISIS des soudures (``acier.soudures.configurations.EFFORTS``, et ceux d'un montant posé dans les axes du chantier)
# : leurs SUBSTITUTIONS de formule dans la note (décision R2 du 18/12/2026 : la même règle que les autres modules, par
# EFFORTS_SUBSTITUES) ; la saisie RELUE (tableaux, en-têtes, dessins, hypothèses) s'écrit, elle, telle que saisie
EFFORTS_SOUDURES = r"efforts/(?:N|V|Va|Vp|Vx|Vy|Vz|H|M|Mx|My|Mz|T|FX|FY|FZ|MX|MY|MZ)"
# (lot DH, étape 3, 18/12/2026 : la règle des SUBSTITUTIONS vaut pour TOUS les modules — UNE règle, bornée aux champs
#  d'EFFORTS de chaque module, jamais un champ « libre » : une désignation « HEB 140 × 3,60 m » n'est pas une substitution.
#  Les efforts SAISIS des assemblages — efforts de la note, combinaisons — n'y entrent que pour leurs substitutions : leurs
#  lignes « Ed ≤ Rd » restent jugées.)
EFFORTS_ASSEMBLAGES = r"v/(?:[HMNTV]_Ed|M[xy]_Ed|V[xy]_Ed|combis/#/[MNV])"
# les CHARGES saisies du plancher (P d'un étançon ou d'un appui d'engin, p d'une file d'étais, q d'un stock, charges
# présentes) : la substitution du poinçonnement (« v Ed = β·γ Q·P/(u 1·d) = 1 × 1,5 × 20,13 × 10³ / (2 736 × 170) »)
EFFORTS_PLANCHER = r"charges/#/(?:P(?:/#)?|p|q)|plancher/q_presentes"
# les efforts SAISIS de la cornière (lot DH, étape 4, P8 — décision D7 a du plan : la même règle que les autres modules) :
# la réaction R et la réaction R_ELU saisie ; leurs SUBSTITUTIONS de formule dans la note (« = 35,13 × (85 − 15/2)/10³ »,
# « = 52,69/35,13 ») gardent la règle des formules. H (la traction de l'ancrage) n'est pas un champ : un effort CALCULÉ,
# que la garde ne sonde pas. L'écran écrit, lui, la saisie telle que saisie jusque dans ses substitutions (``_v``,
# api_web/corniere.py) ; la saisie RELUE (tableaux, en-têtes, dessins, hypothèses) s'écrit telle que saisie partout.
EFFORTS_CORNIERE = r"R|R_ELU"
# les CHARGES saisies du garde-corps (01/01/2027, sa note en A3) : la substitution de ses chapitres (« = 0,5 × 900/10³ ») est celle de la
# charge qui GOUVERNE — q_h au départ, q_r ou q_v sous leurs sondes ; la saisie RELUE est au tableau des charges (« 0,625 kN/m² »)
EFFORTS_GARDE_CORPS = r"charges/q[hvr]"
EFFORTS_SUBSTITUES = (("profil", EFFORTS_PROFIL), ("assemblages", EFFORTS_ASSEMBLAGES), ("plancher", EFFORTS_PLANCHER),
                      ("soudures", EFFORTS_SOUDURES), ("corniere", EFFORTS_CORNIERE), ("garde_corps", EFFORTS_GARDE_CORPS))
# le voisinage d'une substitution : le nombre PRIS DANS UNE FORMULE NUMÉRIQUE, lié par un opérateur (/ × + −, ou le « · »
# collé) à un AUTRE NOMBRE. Resserrée le 19/12/2026 (lot DH, étape 4, P8 — reliquat 44) : l'ancienne règle (un opérateur,
# « ( » ou « ; » d'un côté, un opérateur de l'autre) excusait aussi « efforts (⟦⟧) », le dernier terme d'un couple
# « (5,5 ; ⟦⟧) » et « V_Ed = ⟦⟧ − V_Rd » (un nombre lié à un SYMBOLE) — ses trois contre-exemples, joués par
# ``CAS_SUBSTITUTION``. Une des quatre formes :
#  (a) un « = » AVANT lui dans son voisinage, et un opérateur qui le lie à un nombre d'un côté (« = 52,69/35,13 »,
#      « = 1,5 × 35,13 », « = |35,13| × 10³ / 4500 ») ;
#  (b) lié à un nombre de CHAQUE côté — un terme au milieu d'une formule longue, dont le « = » est hors de son voisinage
#      (« … − 1)/12) + 10,13 × 50/(118,5 × 3) ») — ET un « = » avant lui dans son TEXTE ENTIER, sans deux-points entre les
#      deux (lot DH, étape 5, S3 point 4 — reliquat 55 ; décision du bureau du 23/12/2026 : sans lui, trois efforts dits l'un
#      après l'autre passaient pour une formule, « NEd / VEd / MEd : 300 / ⟦⟧ / 5 kN », « Efforts 125 − ⟦⟧ − 20 ») ;
#  (c) au DÉBUT de son texte, l'opérateur collé (la case des valeurs remplacées d'une note A3, « 420,1/1661 » ;
#      la suite d'une formule coupée) — « 200,1 / 523,4 kN », l'Ed et le Rd d'une vérification, a ses espaces ;
#  (d) lié à un nombre à gauche, un opérateur à la FIN de son texte (une formule coupée après l'opérateur,
#      « … + 300,1 × » ⏎ « 0,3997 ») ;
#  (e) lié à un nombre de chaque côté dans LA SUITE D'UNE FORMULE COUPÉE, seule sur sa ligne (27/12/2026, réunion de l'étape 5 —
#      la sonde se trompait : depuis qu'une formule trop longue d'une note A3 se coupe devant un opérateur au lieu de se réduire,
#      sa suite est un texte à elle, sans « = » : « 1)/12) + 10,13 × 50/(118,5 × 3) », « 145/204 938 541 + 30,13 × 10⁶ × »).
#      Reconnue à ce que son texte ENTIER n'a aucune lettre, et porte un « × » ET un autre opérateur (/ + −) : ni les cotes d'une
#      pièce (« 300 × 430,5 × 15 »), ni des efforts dits l'un après l'autre (« 12 + 7,5 + 7 », « 300 / 125 / 5 ») n'en sont une.
# Mesuré sur la passe ENTIÈRE du 19/12/2026 (924 lieux jugés, tous les modules) : seules les 9 substitutions de la
# cornière, qui entre dans EFFORTS_SUBSTITUES, changent de sort ; aucun lieu d'un autre module. Ni un libellé (« NEd 300 ·
# Mx 50 · My 30 », « E1 · 45 kN » : le « · » entre deux espaces sépare), ni la ligne d'une vérification (« Cisaillement
# brut 200,1 / 523,4 kN 38,2 % » : sans « = » ; « η = 125,13 kN / 613,3 kN » : l'unité sépare le nombre de l'opérateur)
# ne sont des substitutions.
_FIN_NOMBRE = r"[\d)|²³]"                     # la fin d'un nombre (ou d'un groupe) à gauche
_OPERATEUR = r"(?:\s*[/×+−]\s*|·)"             # un opérateur, ou le « · » collé
_DEBUT_NOMBRE = r"[(|√]*[−-]?\d"               # le début d'un nombre (ou d'un groupe) à droite
SUBSTITUTION_B = _FIN_NOMBRE + _OPERATEUR + r"[(|]*⟦⟧[)|²³]*" + _OPERATEUR + _DEBUT_NOMBRE                                # (b)
_EGAL_AVANT = re.compile(r"=[^:]*\Z")
SUBSTITUTION = "|".join("(?:" + forme + ")" for forme in (
    r"\A(?=[^⟦]*=)[\s\S]*?(?:" + _FIN_NOMBRE + _OPERATEUR + r"[(|]*⟦⟧|⟦⟧[)|²³]*" + _OPERATEUR + _DEBUT_NOMBRE + ")",   # (a)
    r"\A[(|]*⟦⟧[)|²³]*[/×·]" + _DEBUT_NOMBRE,                                                                       # (c)
    _FIN_NOMBRE + _OPERATEUR + r"[(|]*⟦⟧[)|²³]*\s*[/×+−]\s*\Z"))                                                    # (d)


def suite_de_formule(entier: str) -> bool:
    """La forme (e) : le texte entier est-il la SUITE d'une formule coupée — aucune lettre, un « × » et un autre opérateur ?"""
    return not any(c.isalpha() for c in entier) and "×" in entier and bool(re.search(r"[/+−]", entier))


def substitution(voisinage: str, entier: str = None) -> bool:
    """Le nombre « ⟦⟧ » est-il pris dans une formule numérique ? Les formes (a), (c), (d) se lisent sur son ``voisinage`` ; un
    terme au milieu d'une formule demande en plus, dans son TEXTE ENTIER (``entier``, où il est remplacé par « ⟦⟧ » ; à défaut,
    le voisinage), un « = » avant lui (b), ou que ce texte, donné, soit la suite d'une formule coupée (e)."""
    if re.search(SUBSTITUTION, voisinage):
        return True
    if not re.search(SUBSTITUTION_B, voisinage):
        return False
    return bool(_EGAL_AVANT.search((entier or voisinage).partition("⟦⟧")[0])) or (entier is not None and suite_de_formule(entier))


# les cas de la règle (voisinage, excusé ?[, texte entier]) : les formes RÉELLES d'une substitution, puis ce qui n'en est pas
# une — les trois contre-exemples du reliquat 44 d'abord, puis ceux du reliquat 55 (des efforts dits l'un après l'autre)
CAS_SUBSTITUTION = [
    ("= ⟦⟧/1835", True), ("ψ = 1 − 1,5 × ⟦⟧ / 4722,6", True), ("= ⟦⟧ × 10³/(453,4 − 12,7)", True),
    ("= 5 × ⟦⟧/1550 × 10³", True), ("= 52,69/⟦⟧", True), ("= 1,5 × ⟦⟧", True), ("= ⟦⟧ × (85 − 15/2)/10³", True),
    ("A = |⟦⟧| × 10³ / 4500", True), ("= √(⟦⟧² + 3 × 7,8²)", True), ("M = ⟦⟧·0,5", True),
    ("1)/12) + ⟦⟧ × 50/(108,6 × 4)", True, "σ = 200,1 × 10³/(2 × (270 − 1)/12) + ⟦⟧ × 50/(108,6 × 4) = 12,3 N/mm²"),
    ("⟦⟧/(0,84 × 151/1) + 1,068", True), ("10³) × 10³/(270 − 13) + ⟦⟧ ×", True),
    ("1)/12) + ⟦⟧ × 50/(118,5 × 3)", True, "1)/12) + ⟦⟧ × 50/(118,5 × 3)"),                    # (e) la suite d'une formule coupée
    ("145/204 938 541 + ⟦⟧ × 10⁶ ×", True, "145/204 938 541 + ⟦⟧ × 10⁶ ×"),
    ("1)/12) + ⟦⟧ × 50/(118,5 × 3)", False),                                                  # … jamais sans son texte entier
    ("300 × ⟦⟧ × 15", False, "300 × ⟦⟧ × 15"), ("12 + ⟦⟧ + 7", False, "12 + ⟦⟧ + 7"), ("300 / ⟦⟧ / 5", False, "300 / ⟦⟧ / 5"),
    ("Platine 300 × ⟦⟧ × 15 + 2", False, "Platine 300 × ⟦⟧ × 15 + 2"),
    ("NEd / VEd / MEd : 300 / ⟦⟧ / 5 kN", False), ("Efforts 125 − ⟦⟧ − 20", False), ("R1 + R2 : 12 + ⟦⟧ + 7 kN", False),
    ("MEd : 300 / ⟦⟧ / 5 kN", False, "L = 6,00 m, NEd / VEd / MEd : 300 / ⟦⟧ / 5 kN"),
    ("efforts (⟦⟧)", False), ("(5,5 ; ⟦⟧)", False), ("V_Ed = ⟦⟧ − V_Rd", False),
    ("Cisaillement brut ⟦⟧ / 523,4 kN 38,2 %", False), ("Traction nette — ⟦⟧ / 839,2 kN 2,4 %", False),
    ("⟦⟧ / 613,3 kN", False), ("η = ⟦⟧ kN / 613,3 kN = 0,204", False), ("VEd = ⟦⟧ kN ≤ 0,5·Vpl,N,Rd : ρ = 1", False),
    ("NEd ⟦⟧ · Mx 50 · My 30", False), ("E1 · ⟦⟧ kN", False), ("= max(12,5 ; ⟦⟧)", False),
    ("R = ⟦⟧ kN · b = L = 300 mm", False)]
RAISON_SUBSTITUTION = (
    "une SUBSTITUTION de formule (« = 420,1/1835 », « 1 − 1,5 × 300,13 / 4722,6 », « = 200,1 × 10³/(453,4 − 12,7) », "
    "« = 5 × 80,13/1550 × 10³ ») : "
    "chaque nombre y est écrit à la précision des nombres de sa ligne — quatre ou cinq chiffres significatifs, la règle "
    "d'écriture des formules (acier/barre/ecriture.py à l'écran, la note A3, les formules des assemblages) — le calcul "
    "refait à la main retombe sur le résultat écrit ; y écrire la seule saisie à sa précision mélangerait deux précisions "
    "sur une ligne (décision du 17/12/2026, étendue à tous les modules le 18/12/2026)")
JUSTIFIES = [
    # (second audit, 24/12/2026) la note du Générateur SAF : ses blocs qui COMMENCENT par un nombre sont comptés ensemble ; un bloc de plus en page 7,
    # et le rang du côté a d'un plot tombe sur celui de b. La note écrit « 2,005 × 2,00 × 0,35 » : a tel que saisi
    ("saf", "grue/plots/a", r"^$", "le côté b du plot, écrit après a (« 2,005 × 2,00 × 0,35 ») : la saisie a est relue telle quelle, juste avant", r"\d,\d+ × ⟦⟧ × "),
    # (lot DH, étape 4, P11 — décision du bureau du 19/12/2026) l'entrée « flambement · L · cr / k·L / Lcr » est SORTIE :
    # la longueur de flambement s'écrit par commun.metres, la saisie quand elle tombe sur le millimètre (« L cr = 1,0 ×
    # 4,005 = 4,005 m ») ; elle excusait « 4,00 m » à côté de « L = 4,005 m ».
    # (décision du 17/12/2026, lot DH, étape 3 : « les substitutions de formule et les lignes Ed ≤ Rd sont justifiées »)
    *[(module, champs, r"", RAISON_SUBSTITUTION, substitution) for module, champs in EFFORTS_SUBSTITUES],
    # (lot DH, étape 4, R10 — décision du bureau du 18/12/2026) l'entrée « Ed ≤ Rd » du choix de profilé est SORTIE : l'Ed
    # que le moteur NOMME saisi (« ed_saisi ») s'écrit tel que saisi dans la ligne d'une vérification, la table de sa
    # fenêtre, la fin de chapitre et la case Ed de la note (« N Ed 420,125 ≤ … ») ; elle n'excusait que des efforts
    # imposés (56 lieux, écran et note). Les SUBSTITUTIONS restent justifiées (ci-dessus).
    ("assemblages", "v/hp_u", r"Σleff$",
     "la longueur efficace Σl_eff d'un tronçon en T (EN 1993-1-8 § 6.2.4) : CALCULÉE, égale à la hauteur de la platine "
     "quand toute la platine travaille"),
    # (24/12/2026) la traction d'une tige du pied de poteau, pas une relecture de My : à l'exemple VAL-A (My = 30 kNm), avec la
    # raideur corrigée des tiges, T = 30,3 kN ; elle suit les deux sondes par rencontre (My = 31 → 31,1 ; 32 → 31,8 ; mais 20 → 23,6
    # et 40 → 38,5)
    ("assemblages", "v/My_Ed", r"T$",
     "la TRACTION d'une tige du pied de poteau (« T = 30 kN », vue en plan) : un effort CALCULÉ, écrit au kilonewton comme tout "
     "effort du dessin ; à VAL-A il vaut My et le suit au voisinage, My lui-même s'écrit « Mx 50 · My 30 »", r"T\s?=\s?⟦⟧\s?kN"),
    # (lot DH, étape 4, P10 — K5.3c, décision du bureau du 19/12/2026) un TAUX de la poutre béton, pas une relecture de h :
    # la part A_s,néc / A_s d'une armature que gouverne A_s,min,pl = 0,0013·b·h — proportionnelle à h, elle suit les deux
    # sondes (h = 61 → 61 %, h = 62 → 62 %) ; écrite en % entier (« Armature supérieure 2Ø16 60 % »), comme tout taux
    ("poutre", "h", r"", "un TAUX (A_s,néc / A_s, en %) que gouverne A_s,min = 0,0013·b·h : proportionnel à h, il en suit les "
     "sondes ; écrit en % entier comme tout taux de l'écran, ce n'est pas la saisie h relue", r"⟦⟧\s?%"),
    ("age", "temperature/T", r"^(?:T moy|C min|C max|durcissement moyen)$",
     "la SYNTHÈSE de l'historique de température (moyenne, minimum, maximum, température moyenne de durcissement) : des "
     "valeurs CALCULÉES, égales à la saisie quand la température est constante"),
    # (lot DH, étape 4, P11 — décision du bureau du 19/12/2026) l'âge ÉQUIVALENT des éprouvettes : chaque saisie de l'âge
    # du béton s'écrit telle que saisie (la température, l'âge de l'essai et sa résistance, la marge, chaque objectif) ;
    # t_T, lui, est calculé
    # (lot DH, étape 4, P11 — reliquat 48) un nombre SEUL dans son bloc de la note du bois : le NUMÉRO d'un chapitre
    # (« 4 » avant « Compression à l'appui — §6.1.5 », « 2 » à la page 2), égal à la portée quand elle est entière ; la
    # portée elle-même s'écrit « L = 4,005 m » (bandeau, dessin, panneau, substitutions), relue
    ("bois", "L", r"^$", "le NUMÉRO d'un chapitre de la note, seul dans son bloc : égal à la portée L quand elle est "
     "entière (4 m, 2 m), ce n'est pas L relue", r"^⟦⟧$"),
    # … et la portée EN MILLIMÈTRES d'une substitution de flèche, avec ses milliers et son exposant (« 5 · q · 4 250⁴ / 384 ·
    # E · I ») : la lecture du PDF colle l'exposant au dernier groupe (« 4 2504 ») et lit « 4 » seul — L y est écrite entière
    ("bois", "L", r"^$", "la portée en mm d'une substitution de flèche (« 4 250⁴ ») : l'exposant collé au dernier groupe par la "
     "lecture du PDF, le premier groupe lu seul — L y est écrite entière", r"· ⟦⟧ \d{4} / \d"),
    ("age", "essai/age", r"^t T$",
     "l'âge ÉQUIVALENT t_T des éprouvettes (Σ k(T)·Δt) : une valeur CALCULÉE, écrite au centième de jour comme tout âge "
     "équivalent de l'écran ; égale à l'âge réel de l'essai à 20 °C, où k = 1", r"t T = ⟦⟧ j"),
    # (lot DH, K5.3c, 18/12/2026) les valeurs CALCULÉES du plancher égales à une saisie
    ("plancher", "charges/#/P", r"(?:^| )objets?$",
     "le TOTAL de l'en-tête des vues (« 1 objet · 30 kN d'engins et d'étançons ») : une SOMME calculée, écrite à "
     "l'entier comme sur l'écran d'origine ; égale à la saisie quand une seule charge est posée",
     r"objets? · ⟦⟧ kN d'engins"),
    ("plancher", "plancher/hourdis/b_element", r"^Q (?:q·b|L)$",
     "la charge linéique w_Q = q·b d'un élément de hourdis, son résultat (« w Q = q·b = 1 × 1,205 = 1,21 kN/m ») et sa "
     "substitution (« V Q = w Q·L/2 = 1,21 × 7,2 / 2 ») : un PRODUIT calculé, écrit comme un résultat ; égal à la "
     "largeur b quand q = 1 kN/m²",
     r"q·b = [^⟦]*= ⟦⟧ kN/m|w Q ·L/2 = ⟦⟧ ×"),
    # (lot DH, étape 4, R8 — décision du bureau du 19/12/2026) la POSITION ne se justifie plus : écrite par la règle des
    # mètres (telle que saisie sur le millimètre, sans répartiteur ; deux décimales quand un répartiteur la calcule), elle
    # se relit — une position réécrite « 2,00 » pour 2,005 saisi redevient une faute ; seule la CHARGE (P·φ, les parts)
    # reste justifiée
    ("plancher", r"charges/#/P(?:/#)?", r"",
     "la position et la charge d'une EMPREINTE APRÈS RÉPARTITION, une ligne des deux tableaux du modèle — les charges "
     "concentrées d'un élément de hourdis (« x m · P kN · M kN·m »), les largeurs b m, b v de la dalle (« x m · y m · P kN · "
     "t y m … ») : le modèle CALCULÉ du moteur (parts de l'annexe C, levier sur deux éléments, plateau, filière, P·φ), écrit "
     "comme un résultat ; égal à la saisie pour un étançon posé sans répartiteur, φ = 1",
     r"⟦⟧ m (?:[\d,–]+ m )?[\d  ,]+ kN|m ⟦⟧ m [\d  ,]+ kN|m ⟦⟧ kN [\d  ,−-]+ (?:kN·m|m)"),
    # (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026) la LIMITE d'une couche du DÉCOUPAGE d'un essai
    # (son aperçu, « 1,31 – 2,00 », et la ligne qui suit le repère de l'assise) : le tableau des couches se remplit au
    # CENTIMÈTRE (sol/qc_seul.lignes_tableau, sol/frottement : h = round(z1, 2) − round(z0, 2)), le découpage coupe à
    # l'assise ARRONDIE au centimètre ; l'assise elle-même s'écrit telle que saisie, sur son repère (« assise de la fondation
    # · 2,005 m »)
    ("sol", "D", r"fondation m$",
     "la LIMITE d'une couche du découpage d'un essai, au centimètre comme le tableau qu'il remplit (sol/qc_seul."
     "lignes_tableau) : CALCULÉE, égale à l'assise quand elle tombe sur le centimètre ; le repère de l'assise, juste avant, "
     "l'écrit telle que saisie", r"fondation · [\d  ,]+ m ⟦⟧ – "),
] + [
    # (lot DH, K5.3c, 18/12/2026) l'abscisse d'un AUTRE objet : un étançon posé SUR une filière a l'abscisse de la filière ;
    # le message « hors de la filière », paru sous une sonde, décale le rang des « en x » de la page 1 de la note, et le
    # nombre lu à ce rang est l'abscisse de l'autre objet, écrite comme SA saisie (le voisinage dit lequel). Elle remplace
    # l'entrée « en x » de la part B (16/12/2026, « la position CALCULÉE du moment maximal ») : cette position s'écrit à
    # l'écran comme la saisie (« M P en x = 2,005 m », trois décimales) et n'excusait rien ; elle taisait ce lieu-ci.
    ("plancher", gabarit, r"(?:^|\s)en x$",
     f"l'abscisse d'un AUTRE objet ({autre}), écrite comme sa propre saisie : l'étançon posé sur la filière a la même "
     "abscisse qu'elle, et le message « hors de la filière » paru sous la sonde décale le rang des « en x »", voisinage)
    for gabarit, autre, voisinage in (("charges/#/x", "la filière, dans le message « hors de la filière »", r"filière en x = ⟦⟧"),
                                      ("filieres/#/x", "une charge, dans la liste des charges", r"en x ⟦⟧, y"))
]


# (lot DH, étape 5, S3 point 4 ; reliquat 54) les trois derniers lieux du registre qui ne sont PAS des relectures, chacun par son NOM
JUSTIFIES += [
    ("saf", "dalle/Ly", r"^$",
     "la cote de l'AUTRE côté de la dalle (L_x = 10,00 m) sur les cartes des moments de la note : chaque cote de L_y s'écrit "
     "exactement, à une autre place du même dessin (``nommer_les_seuls`` le compte)", r"^⟦⟧ \(la saisie, exacte, à une autre place\)$"),
    ("saf", "grue/plots/b", r"^$",
     "le côté a d'un plot, le PREMIER nombre de son étiquette « a × b × h » sur les cartes de la note (« 2,00 × 2,005 × 0,35 ») : b est "
     "le deuxième, écrit exactement ; le rang du nombre bouge avec le dessin", r"^⟦⟧ × [\d,]+ × [\d,]+$"),
]


VOISIN = 24                           # le voisinage d'un nombre écrit : 24 caractères de part et d'autre, au plus
AVANT = 60                            # où se cherchent ses deux mots : 60 caractères avant lui, un nombre y comptant pour un


def justifie(module: str, gabarit: str, mots: str, voisinage: str = "", entier: str = None):
    """La raison qui justifie un lieu (son champ, les mots qui précèdent le nombre, son voisinage, son texte entier), ou None.
    Le voisinage d'une entrée : une expression, ou une fonction (``substitution``) qui lit aussi le texte entier."""
    for j in JUSTIFIES:
        m, g, e, r = j[:4]
        v = j[4] if len(j) > 4 else None
        if m == module and re.fullmatch(g, gabarit) and re.search(e, mots) \
                and (v is None or (v(voisinage, entier) if callable(v) else re.search(v, voisinage))):
            return r
    return None


REFUSES = []                 # (les départs en plus refusés par le routeur : « module · nom : message »)
# les départs EN PLUS de la note neuve et des cas de référence : un champ qui n'existe que dans une variante
# (module → [(nom, cas de référence de départ, pas ajoutés)])
DEPARTS_EN_PLUS = {
    # (lot DH, K5.3c, 18/12/2026 — un angle mort : l'entraxe des étais n'existe qu'avec des étais, et aucun départ n'en
    # posait ; ses lieux — « portée réduite à 4,20 m », L_ét — n'étaient jamais relus)
    "plancher": [("prédalle à chape durcie, étais à 4,2 m, étançon de 20 kN en x = 2 m",
                  "exemple prédalle sans chape durcie (refus P-7)",
                  [{"action": "modifier", "chemin": ["plancher", "predalle", "chape_durcie"], "valeur": True},
                   {"action": "modifier", "chemin": ["plancher", "predalle", "portee_etayee"], "valeur": "4,2"},
                   {"action": "modifier", "chemin": ["charges", "0", "x"], "valeur": "2"},
                   {"action": "modifier", "chemin": ["charges", "0", "P"], "valeur": "20"}])],
    # (constat de relecture du 16/12/2026) le choix de profilé : des débords et des efforts NON NULS — la cote d'un débord
    # n'existe pas à débord nul, un effort nul n'a pas d'écho
    "profil": [("R2 avec un débord de 0,5 m de chaque côté",
                "R2 du cahier des charges (IPE 300, 6 m sans maintien, G : 2,42 kN/m et 10 kN, Q : 15 kN à mi-portée)",
                [{"action": "modifier", "chemin": ["debords", "0"], "valeur": "0,5"},
                 {"action": "modifier", "chemin": ["debords", "1"], "valeur": "0,5"}]),
               ("poteau-poutre, efforts non nuls dans les deux plans et longueur Lc saisie",
                "poteau-poutre en efforts imposés (HEB 200, 5 m : service 300 kN et 20 kN·m, ELU 420 kN et 28 kN·m)",
                [{"action": "modifier", "chemin": ["efforts", "service", "Mz"], "valeur": "4"},
                 {"action": "modifier", "chemin": ["efforts", "elu", "Mz"], "valeur": "6"},
                 {"action": "modifier", "chemin": ["efforts", "service", "Vy"], "valeur": "2"},
                 {"action": "modifier", "chemin": ["efforts", "elu", "Vy"], "valeur": "3"},
                 {"action": "modifier", "chemin": ["Lc"], "valeur": "4"}]),
               # (vérification du plan de l'étape 3, constat C13 : un champ n'est sondé que depuis UN départ — un lieu absent de
               #  ce départ n'est pas vu) une travée non ronde, son maintien, un débord non rond : les positions qui s'en
               #  déduisent (l'appui, les bornes des charges et des tronçons) s'écrivent depuis lui
               ("note neuve, travée 6,005 avec son maintien, débord droit 0,125", "note neuve",
                [{"action": "modifier", "chemin": ["travees", "0"], "valeur": "6,005"},
                 {"action": "modifier", "chemin": ["debords", "1"], "valeur": "0,125"}]),
               # (constat de relecture du 18/12/2026) une barre à UNE travée, de portée RONDE : « travees/# » est sondé
               # depuis elle (un départ en plus sonde les champs qu'il pose) — la portée du bandeau de la note, « Deux
               # appuis L = … m », la place du défaut (5) du propriétaire, que la poutre continue (L1, L2) ne relit pas
               ("barre à une travée de 6 m (la portée du bandeau de la note)", "note neuve",
                [{"action": "modifier", "chemin": ["travees", "0"], "valeur": "6"}]),
               # (lot DH, étape 4, P11 — vérification du plan, constat C1, bloquant ; décision du bureau du 19/12/2026) le
               # PRS : AUCUN départ ne posait un PRS, aucun de ses champs n'était sondé (le reliquat 20, « a = 5,3 mm » pour
               # 5,25, n'en était que la partie visible). Un PRS MONOSYMÉTRIQUE (semelle haute 200 × 12 sur les plats d'un
               # IPE 300 : âme 278,6 × 7,1, semelle basse 150 × 10,7 — des plats non ronds) avec sa gorge (a = 5 mm) : chaque
               # plat et la gorge sont sondés depuis lui, à l'écran et dans la note ; ses bords oxycoupés : la méthode ELS
               # calcule aussi (ses formules écrivent les plats en cm)
               ("un PRS monosymétrique non rond avec sa gorge (a = 5 mm, semelle haute 200 × 12, bords oxycoupés)", "note neuve",
                [{"action": "modifier", "chemin": ["prs"], "valeur": "prs"},
                 {"action": "modifier", "chemin": ["prs", "a"], "valeur": "5"},
                 {"action": "modifier", "chemin": ["prs", "b1"], "valeur": "200"},
                 {"action": "modifier", "chemin": ["prs", "t1"], "valeur": "12"},
                 {"action": "modifier", "chemin": ["prs", "bords"], "valeur": "oxycoupes"}])],
    # (lot DH, étape 4, P11 — décision du bureau du 19/12/2026) le flambement : le coefficient k SAISI et la longueur de
    # flambement SAISIE n'existent qu'avec leurs appuis (« Coefficient k saisi », « Longueur L_cr saisie ») — aucun départ
    # ne les posait, aucun de leurs lieux n'était relu
    "flambement": [("k saisi autour de y (0,85), L_cr saisie autour de z (3,5 m)", "note neuve",
                    [{"action": "modifier", "chemin": ["axes", "y", "appuis"], "valeur": "k"},
                     {"action": "modifier", "chemin": ["axes", "y", "k"], "valeur": "0,85"},
                     {"action": "modifier", "chemin": ["axes", "z", "appuis"], "valeur": "L"},
                     {"action": "modifier", "chemin": ["axes", "z", "Lcr"], "valeur": "3,5"}])],
    "prix_grues": [("T1 sur châssis roulant, voie de 12 m (le champ « Voie » n'existe que là)",
                    "T1 du cahier : grue tour 125 EC-B (> 39 m HSC), 8 mois, montage et démontage forcés",
                    [{"action": "modifier", "chemin": ["g", "chassis"], "valeur": "roulant"},
                     {"action": "modifier", "chemin": ["g", "voie_m"], "valeur": "12"}]),
                   # (lot DH, étape 4, P11 — K5.3d/K4.9 ; décision du bureau du 19/12/2026) les champs du Prix des grues
                   # qu'AUCUN départ ne sondait : la durée saisie en MOIS ou en JOURS (le cas T1 compte par dates), le
                   # télescopage (0 dans T1 : SANS ÉCHO), le prix du kWh du chantier, et la grue mobile grutier compris
                   # (logique MA : les jours, les heures facturées, le déplacement). Chacun relu tel que saisi, à l'écran
                   # et dans la note ; la mutation de ``prix_grues_commun.nombre`` (l'arrondi au pair rendu) y rougit
                   ("T1 en mois saisis (8 mois), un télescopage de 2 jours, le prix du kWh du chantier",
                    "T1 du cahier : grue tour 125 EC-B (> 39 m HSC), 8 mois, montage et démontage forcés",
                    [{"action": "modifier", "chemin": ["g", "periode", "mode"], "valeur": "mois"},
                     {"action": "modifier", "chemin": ["g", "periode", "mois"], "valeur": "8"},
                     {"action": "modifier", "chemin": ["g", "telescopage", "nombre"], "valeur": "1"},
                     {"action": "modifier", "chemin": ["g", "telescopage", "jours"], "valeur": "2"},
                     {"action": "modifier", "chemin": ["g", "electricite", "prix_kwh"], "valeur": "0,5"}]),
                   ("T1 en jours saisis (160 jours)",
                    "T1 du cahier : grue tour 125 EC-B (> 39 m HSC), 8 mois, montage et démontage forcés",
                    [{"action": "modifier", "chemin": ["g", "periode", "mode"], "valeur": "jours"},
                     {"action": "modifier", "chemin": ["g", "periode", "jours"], "valeur": "160"}]),
                   ("grue mobile grutier compris (Loueur B, LTM 1040) : 3 jours, 9 h par jour, déplacement de 2 h",
                    "note neuve (la base de test jointe)",
                    [{"action": "modifier", "chemin": ["g", "cas"], "valeur": "Grue mobile - Loueur B"},
                     {"action": "modifier", "chemin": ["g", "grue"], "valeur": "G026"},
                     {"action": "modifier", "chemin": ["g", "periode", "jours"], "valeur": "3"},
                     {"action": "modifier", "chemin": ["g", "heures_jour"], "valeur": "9"},
                     {"action": "modifier", "chemin": ["g", "quantites", "DEPL"], "valeur": "2"}])],
}


def _poser(**champs) -> list:
    """Les pas « modifier » des champs ``v/<nom>`` d'un assemblage (une valeur tapée en français)."""
    return [{"action": "modifier", "chemin": ["v", k], "valeur": v} for k, v in champs.items()]


# (lot DH, étape 4, P8 — vérification du plan, constat C1 et décision D1 a ; décision du bureau du 19/12/2026) LES CHAMPS
# COMMUNS DES ASSEMBLAGES SONDÉS DEPUIS CHAQUE TYPE. Un champ n'était sondé que depuis UN départ : la hauteur des cornières
# hc (v/LC_u) depuis la seule note neuve, une doubles cornières poutre-poutre (l'écran d'api_web/assemblages_poutre.py) —
# la même ligne des doubles cornières sur poteau (api_web/assemblages_poteau.py) n'était relue depuis aucun départ, et une
# faute y restait verte ; V_Ed, N_Ed, H_Ed, M_Ed, k_rot, γM2, tp de même (un départ chacun). Un départ EN PLUS par type
# (les huit), depuis son départ « neuf » : il pose ses champs communs, des efforts NON NULS et RONDS (un effort nul n'a pas
# d'écho ; un départ non rond ne voit pas une écriture arrondie) — chaque champ posé est sondé depuis lui (voir
# ``differentiel``). La règle « tout champ aussi depuis la note neuve » reste à l'étape 5 (reliquats 35 et 48).
_COMMUNS_DC = dict(V_Ed="125", N_Ed="20", H_Ed="10", M_Ed="5", k_rot="0,8", gamma_M2="1,25")
DEPARTS_EN_PLUS["assemblages"] = [
    ("doubles cornières (poutre-poutre), champs communs non nuls", "note neuve (doubles cornières)",
     _poser(LC_u="190", **_COMMUNS_DC)),
    ("doubles cornières sur poteau, champs communs non nuls", "doubles_cornieres_poteau : neuf",
     _poser(LC_u="290", **_COMMUNS_DC)),
    ("plat d'âme (poutre-poutre), champs communs non nuls", "plat_ame : neuf",
     _poser(V_Ed="125", N_Ed="20", M_Ed="5", gamma_M2="1,25", tp_u="10")),
    ("plat d'âme sur poteau, champs communs non nuls", "plat_ame_poteau : neuf",
     _poser(V_Ed="125", N_Ed="20", M_Ed="5", gamma_M2="1,25", tp_u="10")),
    ("platine d'about (poutre-poutre), champs communs non nuls", "platine_about : neuf",
     _poser(V_Ed="125", N_Ed="20", gamma_M2="1,25", tp_u="10")),
    ("platine d'about sur poteau, champs communs non nuls", "platine_about_poteau : neuf",
     _poser(V_Ed="125", N_Ed="20", gamma_M2="1,25", tp_u="10")),
    ("pied de poteau, champs communs non nuls", "platine_beton : neuf",
     _poser(N_Ed="300", T_Ed="5", Mx_Ed="50", My_Ed="30", Vx_Ed="10", Vy_Ed="40", gamma_M2="1,25", tp_u="25")),
    ("joint par éclisses, champs communs", "eclisses : neuf (le joint de la note du bureau, deux combinaisons)",
     _poser(gamma_M2="1,25")),
]
# (lot DH, étape 4, P9 — K4.4/K5.3b, D4 a ; décision du bureau du 19/12/2026) LE GARDE-CORPS : deux angles morts mesurés par la
# vérification du plan (constat C4). N_Rd et V_Rd d'une cheville n'étaient sondés que depuis l'ELS (la note neuve), où les
# lignes de vérification écrivent N_Rd/γ_F (calculée) : leur relecture comme LIMITE d'une ligne en Eurocode (« Traction 4,95 ≤
# 9,1 kN » pour 9,125 saisi) n'était jamais vue ; la flèche admissible SAISIE en mm (« Flèche 7,01 ≤ 10,3 mm » pour 10,25)
# non plus — aucun départ n'est en mm. Deux départs EN PLUS, chacun avec des valeurs RONDES (un départ non rond ne voit pas une
# écriture arrondie) : ils sondent les champs qu'ils posent
DEPARTS_EN_PLUS["garde_corps"] = [
    ("Eurocode, chevilles : N_Rd et V_Rd, limites des lignes de vérification", "note neuve",
     [{"action": "modifier", "chemin": ["methode", "mode"], "valeur": "eurocode"},
      {"action": "modifier", "chemin": ["fixation", "ancrage", "NRd"], "valeur": "9"},
      {"action": "modifier", "chemin": ["fixation", "ancrage", "VRd"], "valeur": "12"}]),
    ("flèche admissible saisie en mm (10 mm), limite des lignes « Flèche »", "note neuve",
     [{"action": "modifier", "chemin": ["methode", "fleche_mode"], "valeur": "mm"},
      {"action": "modifier", "chemin": ["methode", "fleche_val"], "valeur": "10"}]),
    # (25/12/2026 — constat de l'écran refait) le x de la flèche admise (« H/100 ») n'était sondé que depuis le départ où « 100 » s'écrivait le
    # plus souvent À L'ÉCRAN : « Eurocode, fixation latérale », de justesse (39 échos pour 38). L'écran refait les met à égalité (44 partout), le
    # premier départ l'emporte, et la faute CONNUE de la note PDF — « 100,125 » écrit « 100 » (registre, K4.4/K5.3b) — n'était plus vue : la garde
    # se taisait sur elle sans que rien ne soit corrigé. Ce départ pose le champ là où la note l'écrit : il y est relu, quel que soit l'écran.
    ("Eurocode, fixation latérale : le x de la flèche admise (100), limite écrite dans la note", "Eurocode, fixation latérale",
     [{"action": "modifier", "chemin": ["methode", "fleche_val"], "valeur": "100"}]),
]
# (même constat, la cornière) l'entraxe des ancrages, « vide = automatique » : vide dans chaque départ, il n'était jamais
# sondé — sa relecture (« s = … (saisi) », l'entraxe du dessin et de la note) jamais vue
DEPARTS_EN_PLUS["corniere"] = [
    ("note neuve, entraxe des ancrages saisi (100 mm)", "note neuve",
     [{"action": "modifier", "chemin": ["entraxe"], "valeur": "100"}]),
]


# ====================================================================== les nombres d'un texte, et leurs lieux
_NOMBRE = re.compile(r"(?<![\w.,])([-−]?\d{1,3}(?:[   ]\d{3})+(?:,\d+)?|[-−]?\d+(?:,\d+)?)(?![\d]|,\d)")
_MOT = re.compile(r"[^\W\d_][\w'’·-]*")


def valeur(ecrit: str):
    try:
        return Decimal(ecrit.replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "."))
    except Exception:  # noqa: BLE001
        return None


# un RENVOI n'est pas un nombre lu : « EN 1993-1-5 », « § 6.2 », « 6.1(1) », « ANB:2018 », « NBN B 51-001 », « (7.2) »
_RENVOI_AVANT = re.compile(r"(?:\b(?:EN|NBN|ISO|DIN|NF|prEN|ANB|B)|§|n°|[Tt]ableaux?|[Ff]ig\.|[Aa]nnexes?|[Aa]rt\.)\s?$|\d\s?[-–:]$|\($")
_RENVOI_APRES = re.compile(r"^(?:\.\d|[-–:]\d|\(\d|\))")


def lieux(items) -> dict:
    """{lieu: (écrit, valeur, voisinage, texte entier)} : chaque nombre d'une liste de (chemin, surface, texte) — un renvoi de norme ôté.
    Un LIEU : le chemin, la surface, les deux mots qui précèdent le nombre, et son rang parmi les nombres de même voisinage
    (son identité ne change pas) ; le VOISINAGE : le texte qui l'entoure, ``VOISIN`` caractères de part et d'autre au plus,
    le nombre remplacé par « ⟦⟧ » (ce que lit une entrée de ``JUSTIFIES``) ; le TEXTE ENTIER, de même.
    LES DEUX MOTS se cherchent dans les ``AVANT`` caractères qui précèdent le nombre, UN NOMBRE Y COMPTANT POUR UN (27/12/2026,
    réunion de l'étape 5 — la sonde se trompait) : comptée en caractères bruts, la fenêtre reculait d'un cran quand la saisie
    s'écrivait un chiffre plus long (« 10,005 » pour « 10,00 »), un mot en sortait, et les cotes d'un plan — toutes lues à la
    suite des mêmes mots, « P4 P4 10,005 10,005 10,00 10,00 » — changeaient de rang : la cote de L_y était jugée à la place de
    celle de L_x."""
    out, rangs = {}, collections.Counter()
    for ch, surface, t in items:
        avant = []                                           # les nombres déjà lus de ce texte : (début, fin)
        for m in _NOMBRE.finditer(t or ""):
            debut, reste = m.start(), AVANT                  # (où la fenêtre commence ; ce qu'il lui reste à prendre)
            for a, b in reversed(avant):
                if reste <= debut - b:                       # elle finit dans le texte qui sépare deux nombres
                    break
                reste -= debut - b + 1                       # ce texte, puis le nombre : UN caractère
                debut = a
            debut = max(0, debut - reste)
            avant.append((m.start(), m.end()))
            if _RENVOI_AVANT.search(t[max(0, m.start() - 12):m.start()]) or _RENVOI_APRES.match(t[m.end():m.end() + 3]):
                continue
            mots = _MOT.findall(t[debut:m.start()])[-2:]
            sig = (ch, surface, " ".join(mots))
            rangs[sig] += 1
            v = valeur(m.group(1))
            if v is not None:
                voisin = t[max(0, m.start() - VOISIN):m.start()] + "⟦⟧" + t[m.end():m.end() + VOISIN]
                out[sig + (rangs[sig],)] = (m.group(1), v, voisin, t[:m.start()] + "⟦⟧" + t[m.end():])
    return out


def _texte(cle, rep, etat, avec_note):
    items = [x for x in RJ.lus(rep) if x[1] in ("écran", "infobulle", "message")]
    if avec_note:
        items += [(p, "note", t) for p, t in RJ.note(cle, etat)]
    return items


def saisie_fr(v: Decimal) -> str:
    return format(v.normalize(), "f").replace(".", ",") if v != v.to_integral() else str(int(v))


# ====================================================================== le juge (une fonction pure : les cas de la règle la rejouent)
def juger(avant: dict, sonde: dict, apres: dict, b: Decimal, sonde_v: Decimal, p: Decimal, tout: bool = False) -> list:
    """[(lieu, écrit)] : les lieux qui RÉPÈTENT la saisie — b y est écrit avant, la sonde b ± D y est écrite EXACTEMENT
    (un pas entier : tout formateur l'écrit tel quel) — et n'écrivent pas p = b + δ EXACTEMENT après. Seule une écriture
    ARRONDIE de p est jugée (à δ au plus de p) : un autre nombre venu à ce rang n'est pas la saisie. ``tout`` : chaque lieu
    qui répète la saisie, sans juger (la question « la note répète-t-elle la saisie ? »)."""
    d = abs(p - b)
    echo = [k for k, x in avant.items() if x[1] == b and k in sonde and sonde[k][1] == sonde_v]
    if tout:
        return [(k, sonde[k][0]) for k in echo]
    out = []
    for k in echo:
        if k in apres:
            e, v = apres[k][:2]
            if v != p and abs(v - p) <= d:
                out.append((k, e))
    return out


SEUL, AILLEURS = "⟦⟧", " (la saisie, exacte, à une autre place)"


def nommer_les_seuls(apres: dict, sonde: dict, sonde_v: Decimal, p: Decimal) -> dict:
    """``apres``, le voisinage d'un nombre SEUL dans son bloc dit par ce que le COMPTE prouve (lot DH, étape 5 ; reliquat 54). La cote
    d'un dessin n'a pas de mot qui la nomme : son lieu n'est que son RANG, et le rang bouge avec le dessin — « 10,00 » lu au rang d'une
    cote de L_y est la cote de L_x. Quand la saisie s'écrit EXACTEMENT, seule dans son bloc sur la même surface, autant de fois que sous
    la sonde, aucune de ses relectures n'est fausse : le voisinage devient « ⟦⟧ (la saisie, exacte, à une autre place) », ce que lit une
    entrée de ``JUSTIFIES``. Une cote de moins (« 10,00 » POUR 10,005), et le lieu garde son voisinage nu : il reste une faute."""
    def seuls(lus, v):
        return collections.Counter(k[:3] for k, x in lus.items() if x[1] == v and x[2] == SEUL)
    n_s, n_p = seuls(sonde, sonde_v), seuls(apres, p)
    return {k: (x[:2] + (SEUL + AILLEURS,) + x[3:] if x[2] == SEUL and n_s[k[:3]] and n_p[k[:3]] >= n_s[k[:3]] else x) for k, x in apres.items()}


def _cas_du_juge() -> list:
    """Les trois motifs de la classe, sur des textes écrits ici : (nom, avant, sonde, après, b, sonde, p, attendu)."""
    D = Decimal(1)
    return [
        ("l'arrondi vers le BAS : 6,005 m écrit « 6,00 m »",
         "Deux appuis L = 6,00 m", "Deux appuis L = 7,00 m", "Deux appuis L = 6,00 m",
         Decimal("6"), Decimal("7"), Decimal("6.005"), ["6,00"]),
        ("l'arrondi AU PAIR : 12,25 écrit « 12,2 »",
         "Flèche 12 m · tarif 12,0", "Flèche 13 m · tarif 13,0", "Flèche 12,25 m · tarif 12,2",
         Decimal("12"), Decimal("13"), Decimal("12.25"), ["12,2"]),
        ("la différence de POSITIONS : 0,505 écrit « 0,51 », « 0,50 » et « 0,505 »",
         "débord 0,50 m · porte-à-faux 0,50 m · saillie 0,5 m", "débord 1,50 m · porte-à-faux 1,50 m · saillie 1,5 m",
         "débord 0,51 m · porte-à-faux 0,50 m · saillie 0,505 m",
         Decimal("0.5"), Decimal("1.5"), Decimal("0.505"), ["0,51", "0,50"]),
        ("une écriture plus longue de zéros est la même valeur ; un nombre qui ne suit pas la sonde n'est pas jugé",
         "L = 6 m · 6 appuis", "L = 7 m · 6 appuis", "L = 6,0050 m · 6 appuis",
         Decimal("6"), Decimal("7"), Decimal("6.005"), []),
        ("une rencontre n'est pas un écho : un « 0 » qui devient 0,5127 sous la sonde N = 1 n'est pas jugé",
         "N = 0 kN · e = 0 · k = 0", "N = 1 kN · e = 0,5127 · k = 0", "N = 0,13 kN · e = 0,5127 · k = 0",
         Decimal("0"), Decimal("1"), Decimal("0.125"), ["0,13"]),
    ]


# ====================================================================== le différentiel
SANS_ECHO = []                        # les champs sondés dont AUCUN lieu ne répète la saisie (non jugés, nommés)


def differentiel(modules=None, progres=print):
    """(fautes {clé: n}, exemples {clé: texte}, comptes) — chaque lieu qui répète une saisie et ne l'écrit pas exactement,
    chaque champ qui ne montre pas la valeur gardée."""
    from api_web import registre as REG
    M = RJ.cas_reference()
    notes = RJ.notes_pdf()
    fautes, exemples = collections.Counter(), {}
    comptes = collections.Counter()
    t00 = time.time()

    def faute(k, ex):
        fautes[k] += 1
        exemples.setdefault(k, ex)

    for cle in [m for m in (modules or REG.cles()) if m in REG.cles()]:
        departs = [("note neuve", None)]
        for case in M.CAS.get(cle, []):
            if case["sorte"] == M.REF:
                etat, rep, _ = RJ.rejouer(cle, case["pas"])
                if rep is not None and rep.get("ok") and etat is not None:
                    departs.append((case["nom"], etat))
        n_base = len(departs)                     # (les départs d'avant DEPARTS_EN_PLUS : ceux du premier choix)
        for nom_d, depuis, pas in DEPARTS_EN_PLUS.get(cle, []):
            etat, rep, _ = RJ.rejouer(cle, next(c for c in M.CAS[cle] if c["nom"] == depuis)["pas"] + pas)
            if rep is not None and rep.get("ok") and not rep.get("message") and etat is not None:
                departs.append((nom_d, etat))
            else:
                comptes["départs en plus refusés"] += 1
                REFUSES.append(f"{cle} · {nom_d} : {str((rep or {}).get('message') or (rep or {}).get('erreur') or '')[:120]}")
        # chaque champ (un gabarit) est sondé depuis le départ où sa valeur s'écrit le plus souvent (écran, infobulles,
        # messages) : là où ses échos sont les plus nombreux ; ET, s'il diffère, depuis le meilleur départ où sa valeur
        # n'est pas nulle (constat de relecture du 16/12/2026 : à 0, la cote d'un débord n'existe pas, un effort nul n'a
        # pas d'écho). Le second départ AJOUTE des lieux, il n'en retire aucun : une faute vue depuis l'un reste vue.
        choix, choix_echos, bases = {}, {}, {}
        for i_d, (nom_d, etat0) in enumerate(departs):
            base = RJ.req(cle, {"action": "nouveau"} if etat0 is None else {"action": "calculer", "etat": etat0})
            if not base.get("ok"):
                continue
            bases[i_d] = (nom_d, base)
            ecran = lieux([x for x in RJ.lus(base) if x[1] in ("écran", "infobulle", "message")])
            for chemin, ch in RJ.champs(base).items():
                if ch["verrou"] or ch["sorte"] == "entier" or not ch["valeur"]:
                    continue
                b = valeur(ch["valeur"])
                if b is None:
                    continue
                g = RJ.gabarit(chemin)
                # (un départ où la valeur n'est PAS nulle d'abord, puis le plus d'échos à l'écran)
                n_echos = sum(1 for v in ecran.values() if v[1] == b)
                score = (b != 0, n_echos)
                if g not in choix or score > choix[g][0]:
                    choix[g] = (score, i_d, chemin, ch, b)
                if i_d < n_base and (g not in choix_echos or n_echos > choix_echos[g][0]):
                    choix_echos[g] = (n_echos, i_d, chemin, ch, b)
        taches = []
        for g in sorted(choix):
            premier = choix_echos.get(g)
            if premier is not None:
                taches.append((g, premier))
            if premier is None or choix[g][1] != premier[1]:
                taches.append((g, choix[g]))
        # (constat de relecture du 18/12/2026) un départ EN PLUS sonde AUSSI chaque champ qu'il pose (les chemins de ses pas
        # « modifier ») : il existe pour lui. Avant, « travees/# » n'était sondé que depuis la poutre continue (le plus
        # d'échos à l'écran) : la portée d'une barre à UNE travée, au bandeau de la note (« Deux appuis L = … m », la place
        # même du défaut (5) du propriétaire), n'était relue depuis aucun départ (le départ « barre à une travée de 6 m »
        # du choix de profilé la pose). Un départ dont la valeur n'est pas RONDE (6,005) ne voit pas une écriture à deux
        # décimales : le lieu n'y répète pas la saisie — le départ qui pose un champ pour le sonder lui donne une valeur ronde.
        deja = {(g, t[1]) for g, t in taches}
        for i_d in range(n_base, len(departs)):
            if i_d not in bases:
                continue
            nom_d = departs[i_d][0]
            pas_d = next((p for n, _d, p in DEPARTS_EN_PLUS.get(cle, []) if n == nom_d), [])
            poses = {RJ.gabarit("/".join(str(x) for x in q["chemin"])) for q in pas_d if q.get("action") == "modifier"}
            champs_d = RJ.champs(bases[i_d][1])
            for chemin, ch in champs_d.items():
                g = RJ.gabarit(chemin)
                if g not in poses or (g, i_d) in deja or ch["verrou"] or ch["sorte"] == "entier" or not ch["valeur"]:
                    continue
                b = valeur(ch["valeur"])
                if b is None or b == 0:
                    continue
                deja.add((g, i_d))
                taches.append((g, ((True, 0), i_d, chemin, ch, b)))
        notes_de = {}
        vues_du_champ = collections.defaultdict(set)     # les fautes déjà vues pour un champ (depuis un autre départ)
        sans_echo = collections.Counter()
        for g, (_score, i_d, chemin, ch, b) in taches:
            nom_d, base = bases[i_d]
            etat0 = base["etat"]
            comptes["champs"] += 1
            # la note du départ, relue pour ce champ si b s'y écrit
            avec_note = cle in notes
            if avec_note and i_d not in notes_de:
                notes_de[i_d] = [(pg, "note", t) for pg, t in RJ.note(cle, etat0)]
            avant = lieux([x for x in RJ.lus(base) if x[1] in ("écran", "infobulle", "message")] + (notes_de.get(i_d, []) if avec_note else []))
            if avec_note and not any(k[1] == "note" and v[1] == b for k, v in avant.items()):
                avec_note = False
            # la SONDE : les lieux qui répètent la saisie
            D = Decimal(10) if abs(b) >= 1000 else Decimal(1)
            mx = valeur(ch["max"]) if ch["max"] else None
            mn = valeur(ch["min"]) if ch["min"] else None
            sonde_v = b - D if (mx is not None and b + D > mx) else b + D
            r = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat0), "chemin": chemin.split("/"), "valeur": saisie_fr(sonde_v)})
            if not r.get("ok") or r.get("message"):
                comptes["champs sans sonde (la sonde est refusée)"] += 1
                continue
            sonde = lieux(_texte(cle, r, r["etat"], avec_note))
            echos = juger(avant, sonde, {}, b, sonde_v, b, tout=True)
            if not echos:                         # (aucun lieu ne répète la saisie : le champ n'est pas jugé — dit)
                sans_echo[g] += 1
                if sans_echo[g] == sum(1 for g2, _t in taches if g2 == g):
                    comptes["champs sans écho (non jugés)"] += 1
                    SANS_ECHO.append(f"{cle} · {g} (b = {saisie_fr(b)}, depuis « {nom_d} »)")
            if avec_note and not any(k[1] == "note" for k, _e in echos):
                avec_note = False                 # (aucun lieu de la note ne répète la saisie : la note n'est plus relue)
            confirme = None                       # la seconde sonde, tirée seulement si une faute est vue
            for d in deltas(ch["unite"]):
                pv = b + d
                if mx is not None and pv > mx:
                    pv = b - d
                if mn is not None and pv < mn:
                    continue
                tape = saisie_fr(pv)
                r = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat0), "chemin": chemin.split("/"), "valeur": tape})
                if not r.get("ok") or r.get("message"):
                    comptes["saisies refusées"] += 1
                    continue
                comptes["saisies"] += 1
                if avec_note:
                    comptes["saisies relues aussi dans la note"] += 1
                ou = f"{cle} · {chemin} = « {tape} » (depuis « {nom_d} »)"
                montre = RJ.champs(r).get(chemin, {}).get("valeur")
                k_champ = f"{cle} · le champ {g} ne montre pas la valeur gardée (δ = {d})"
                if montre is not None and valeur(montre) != pv and not any(k == k_champ for _i, k in vues_du_champ[g]):
                    vues_du_champ[g].add((i_d, k_champ))
                    faute(k_champ, f"{ou} : le champ montre « {montre} »")
                apres = nommer_les_seuls(lieux(_texte(cle, r, r["etat"], avec_note)), sonde, sonde_v, pv)
                vues = juger(avant, sonde, apres, b, sonde_v, pv)
                if vues and confirme is None:
                    # la SECONDE sonde (b ± 2D) : un écho la suit aussi ; une rencontre de rang, rarement
                    sv2 = b - 2 * D if (mx is not None and b + 2 * D > mx) else b + 2 * D
                    r2 = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat0), "chemin": chemin.split("/"), "valeur": saisie_fr(sv2)})
                    confirme = (lieux(_texte(cle, r2, r2["etat"], avec_note)) if r2.get("ok") and not r2.get("message") else {}, sv2)
                for k, e in vues:
                    if k not in confirme[0] or confirme[0][k][1] != confirme[1]:
                        comptes["lieux écartés par la seconde sonde"] += 1
                        continue
                    if justifie(cle, g, k[2], apres[k][2], apres[k][3]):
                        comptes["lieux justifiés (JUSTIFIES)"] += 1
                        continue
                    k_faute = f"{cle} · {k[1]} · champ {g} · « {k[2]} » (δ = {d})"
                    if any(k2 == k_faute and i2 != i_d for i2, k2 in vues_du_champ[g]):
                        continue                  # (déjà vue depuis l'autre départ du champ : comptée une fois)
                    vues_du_champ[g].add((i_d, k_faute))
                    faute(k_faute, f"{ou} : écrit « {e} » au lieu de « {tape} »")
        progres(f"     {cle} : {time.time() - t00:.0f} s")
    return fautes, exemples, comptes


def main(argv) -> int:
    t0 = time.time()
    # (la règle des lieux et le juge eux-mêmes)
    l = lieux([("x", "écran", "Deux appuis L = 6,00 m · débord 0,13 m · 1 364 kN")])
    chk("la lecture des nombres : « 6,00 », « 0,13 », « 1 364 », chacun à son lieu",
        sorted(v[0] for v in l.values()) == ["0,13", "1 364", "6,00"], l)
    chk("δ selon l'unité : m → 0,005 et 0,25 ; mm et cm → 0,5 ; kN, h/j, ° et sans unité → 0,125",
        (deltas("m"), deltas("mm"), deltas("cm"), deltas("kN"), deltas("h/j"), deltas("°"), deltas("")) ==
        ((Decimal("0.005"), Decimal("0.25")), (Decimal("0.5"),), (Decimal("0.5"),)) + ((Decimal("0.125"),),) * 4)
    for nom, av, so, ap, b, sv, pv, att in _cas_du_juge():
        vu = [e for _k, e in juger(lieux([("x", "écran", av)]), lieux([("x", "écran", so)]), lieux([("x", "écran", ap)]),
                                   b, sv, pv)]
        chk(f"le juge : {nom}", vu == att, vu)
    # une cote seule dans son bloc : son rang bouge, son compte non (« L_x 10,00 » au rang de « L_y 10,005 »)
    def cotes(*xs):
        return lieux([("p.7", "note", x) for x in xs])
    _so, _p = cotes("0", "10,00", "11,00", "11,00"), Decimal("10.005")
    _bon, _faux = cotes("10,00", "156", "10,005", "10,005"), cotes("10,00", "156", "10,00", "10,005")
    chk("une cote SEULE dans son bloc : la saisie écrite exactement autant de fois que sous la sonde → « 10,00 », au rang d'une autre, est nommé ; "
        "une cote de moins (« 10,00 » pour 10,005) → il reste jugé",
        all(x[2] == SEUL + AILLEURS for x in nommer_les_seuls(_bon, _so, Decimal(11), _p).values())
        and all(x[2] == SEUL for x in nommer_les_seuls(_faux, _so, Decimal(11), _p).values())
        and justifie("saf", "dalle/Ly", "", SEUL + AILLEURS) is not None and justifie("saf", "dalle/Ly", "", SEUL) is None, (_bon, _faux))
    for voisinage, excuse, *entier in CAS_SUBSTITUTION:
        chk(f"SUBSTITUTION : « {entier[0] if entier else voisinage} » {'excusé' if excuse else 'jugé'}",
            substitution(voisinage, *entier) == excuse)
    # les cotes d'un plan, lues à la suite des mêmes mots : leurs lieux ne dépendent pas de la longueur des nombres écrits
    def rangs(nombre):
        return sorted(k[2:] for k in lieux([("plan", "écran", "Plot P4 " + " ".join([nombre] * 12) + " m")]))
    chk("LES DEUX MOTS d'un lieu : douze cotes à la suite de « Plot P4 » gardent ces deux mots et leurs rangs, écrites « 10,00 » ou "
        "« 10,005 » (comptée en caractères bruts, la fenêtre perdait « Plot » à la dixième, plus tôt pour un nombre plus long)",
        rangs("10,00") == rangs("10,005") == [("Plot P4", i) for i in range(1, 13)], (rangs("10,00"), rangs("10,005")))
    _loin = lieux([("x", "écran", "Hauteur utile de la section " + "· " * 30 + "12,5 mm")])
    chk("… et un nombre à plus de 60 caractères de tout mot n'en porte toujours aucun", [k[2] for k in _loin] == [""], list(_loin))
    modules = [a for a in argv if not a.startswith("-")] or None
    fautes, exemples, comptes = differentiel(modules)
    print(f"     {comptes['champs']} champs sondés ({comptes['champs sans sonde (la sonde est refusée)']} sans sonde) ; "
          f"{comptes['saisies']} saisies relues, dont {comptes['saisies relues aussi dans la note']} dans la note PDF ; "
          f"{sum(fautes.values())} lieux qui ne relisent pas la saisie, en {len(fautes)} fautes distinctes")
    print(f"     {len(SANS_ECHO)} champ(s) SANS ÉCHO depuis leur départ (aucun lieu ne répète la saisie) : non jugés"
          + "".join(f"\n        {x}" for x in SANS_ECHO))
    # (lot DH, étape 4, Traitement — constat de relecture « gardes » 8 a) un départ EN PLUS que le routeur refuse ne relit
    # plus ses champs : la garde se tairait sur eux — elle le dit, par son nom
    chk(f"chaque départ EN PLUS (DEPARTS_EN_PLUS) est accepté par le routeur : ses champs sont relus — "
        f"{len(REFUSES)} refusé(s)", not REFUSES, REFUSES[:8])
    dans = None if modules is None else (lambda k: k.split(" · ", 1)[0] in modules)
    RG.controler(chk, NOM, dict(fautes), lambda k: f"{k}   [{exemples.get(k, '')[:160]}]", perimetre=dans)
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
