# -*- coding: utf-8 -*-
"""Le JUGE du texte hors de propos (lot DH, G1) — écrit UNE fois, indépendant des textes qu'il juge : il lit les lignes
du PDF rendu (``lecture_pdf.lignes``), comme l'œil.

DANS UNE NOTE SANS LES TAUX (une note A3 rendue avec ``sans_taux``) :
- ni « % », ni le mot « taux », ni « attention », ni « dès » suivi d'un nombre, ni « à l'entier » ;
- PAR VALEUR : aucun nombre décimal égal, à ``TOLERANCE`` près (0,001), à un taux η de la MÊME note rendue avec les
  taux (chaque « x % » qu'elle imprime, lu x/100) — c'est la seule garde qui voit « Σ = 0,74 » ou « max(0,5637 ;
  0,3579) » ; un nombre d'un seul chiffre après la virgule (« 0,5 ») n'est pas lu, ni un taux nul (une coïncidence
  avec un taux rond serait trop probable : « 0,00 » d'une coordonnée), ni ce qui n'est pas un taux par sa FORME
  (``facteur`` : un facteur « 355/1,00 », une quantité « 3,00 m », la constante d'une formule « p1/(3·d0) − 0,25 » ;
  ``excuse`` : la valeur DONNÉE à un coefficient nommé, « Cyy = 1,003 », « γM1 = 1,00 », et sa reprise dans une
  substitution, « √(0,7116² − 0,1499) » ; la composante d'un vecteur unitaire, « n = (0,7071 ; 0 ; 0,7071) ») ;
- PAR LA FORME (lot DH, étape 3, Q2 — décision Q-I a ; hors des genres de ``PAS_ENCORE_PAR_LA_FORME``, le cliquet) :
  aucun rapport écrit par sa valeur là où la note sans les taux d'une interaction ne l'écrit pas — une fin
  « sollicitant : Σ = 0,74 », une case Ed sans unité au récapitulatif, une ligne « η… = 0,46 » (``par_forme``) : la
  seule garde qui voit la somme de (7.2), « η2 + 0,8·η1 », qu'aucun taux imprimé n'égale ;
DANS TOUTES LES NOTES :
- aucun « de le » ni « à le » devant un nom (devant un infinitif, « de le calculer », c'est du français) ;
- aucun REPÈRE INTERNE (décision Q3 a du chef de lot : on retire les identifiants, pas le sens) : « P-<chiffres> »,
  « tranché(e)(s) par le bureau le », « module » suivi d'un nom propre de module ou d'un nom entre guillemets,
  « l'outil », « l'application », un chemin de fichier « x/y.py », une cellule de classeur (« classeur C19 »,
  « cellule C19 »).
Le texte est NORMALISÉ avant d'être jugé (constat de relecture du 16/12/2026) : les tirets (‐ ‑ ‒ –) et les espaces
insécables comptent pour un tiret et une espace ; un repère que la fin de ligne coupe (« tranché par le ⏎ bureau le »)
est lu sur le texte RECOLLÉ de son repli (``Doc.wrap``, ``riche``, un ``Paragraph``…).

CE QUI EST JUGÉ ne change pas : chaque ligne lue, et les repères que la fin de ligne coupe (``reperes_coupes``). La
forme et les excuses lisent aussi ce que l'œil voit AUTOUR d'une ligne : sa rangée de calcul (le symbole de sa formule,
``symbole_de_rangee``), la ligne d'avant d'un même texte, les cases de sa ligne de base.

L'IDENTITÉ D'UNE FAUTE (lot DH, étape 3, P0 — décision D8 b du 17/12/2026) : UNE faute par VALEUR fautive (chaque
« % », chaque « taux », chaque repère, chaque taux écrit en décimal d'une ligne : une ligne qui en porte deux en donne
deux), identifiée par (document, motif, contexte) — le CONTEXTE de la valeur dans le TEXTE ENTIER auquel elle appartient
(``texte_entier`` : le texte d'un repli recollé, ou le texte posé d'un seul tenant), en MOTS, chiffres masqués : les mots
de la règle unique du point (``regle_point.mots_autour``, le principe de la garde du point du moteur). Avant, une faute
était identifiée par le texte de sa LIGNE lue : un repli qui déplaçait un mot renommait la faute sans qu'aucune ne change
(84 entrées renommées sur 467 notes re-rendues : vérification du plan de l'étape 3). Un repère coupé par la fin de ligne
porte le motif de son repère, sans « (coupé par la fin de ligne) » : qu'une fin de ligne le coupe ou non, c'est la même
faute, au même endroit de son texte entier. Le texte d'un cartouche ne sort pas des suites (``registre.masque``)."""
import bisect
import collections
import re

import motifs_chemins as MCH
from outils_gardes import regle_point as RP

TOLERANCE = 0.001
PLANCHER = 0.005              # un taux nul (« 0,0 % ») ne se lit pas par valeur : « 0,00 » est partout (une coordonnée…)
_POURCENT = re.compile(r"(?<![\d,])(\d{1,4}(?:,\d+)?)\s?%")
_DECIMAL = re.compile(r"(?<![\d,.\w])(\d{1,3},\d{2,})(?![\d,]|\s?%)")
_MOTS_SANS = [
    ("« % » dans une note sans les taux", re.compile(r"%")),
    ("le mot « taux » dans une note sans les taux", re.compile(r"\btaux\b", re.I)),
    ("« attention » dans une note sans les taux", re.compile(r"\battention\b", re.I)),
    ("« dès » suivi d'un nombre dans une note sans les taux", re.compile(r"\bdès\s+\d")),
    ("« à l'entier » dans une note sans les taux", re.compile(r"\bà l['’]entier\b")),
]
_DE_LE = re.compile(r"(?<![\w’'])(de|à) le\s+([^\s,;:.]+)", re.I)
_INFINITIF = re.compile(r"(?:er|ir|re|oir)$")
_REPERES = [
    ("repère interne « P-n »", re.compile(r"(?<![\w-])P-\d+\b")),
    ("repère interne « tranché par le bureau le »", re.compile(r"tranché(?:e|s|es)? par le bureau le\b", re.I)),
    ("repère interne « module » + nom de module",
     re.compile(r"\bmodules?\s+(?:[A-ZÉÈÀ][\w’'-]|[«\"“]\s*[\w’'-])")),
    ("repère interne « l'outil »", re.compile(r"\bl['’]outil\b", re.I)),
    ("repère interne « l'application »", re.compile(r"\bl['’]application\b", re.I)),
    ("repère interne : chemin de fichier", re.compile(r"(?<![\w/])[\w-]+(?:/[\w-]+)+\.py\b")),
    # (lot DH, étape 4, P8 — constat C21) « feuille P8 » nomme la feuille du classeur comme « classeur P8 » ; ni le papier
    # (« feuille A3 »), ni la feuille d'une nuance (« la feuille S355 du classeur du déversement » : ses mots dans la note
    # du choix de profilé, décision du 17/12/2026, K2.4) — la batterie de P8 a trouvé le motif trop large
    ("repère interne : cellule de classeur",
     re.compile(r"\bclasseur(?:\s+[A-Z]{1,3}\d{1,5})+\b|\bcellules?\s+[A-Z]{1,3}\d{1,5}\b"
                r"|\bfeuilles?\s+(?!A\d\b|S\d{3}\b)[A-Z]{1,3}\d{1,5}\b")),
    # (constat de relecture du 18/12/2026 : le choix de profilé écrivait « (DÉCISION BUREAU n° 4 : § 6.3.2.3 décide) »,
    #  « Pour information (décision du bureau n° 3, non retenue) » ; un refus des soudures, « l'écran Streamlit » — la
    #  décision s'écrit dans la doc du module, jamais à l'écran ni dans une note)
    ("repère interne « décision du bureau »", re.compile(r"\bd[ée]cisions?\s+(?:du\s+)?bureau\b", re.I)),
    ("repère interne « brief »", re.compile(r"\bbrief\b", re.I)),
    ("repère interne « l'écran Streamlit »", re.compile(r"\bStreamlit\b", re.I)),
]
# (lot DH, étape 4, Traitement du 22/12/2026 — E5 et E6 K2.6, décisions du 19/12/2026) des repères que les NOTES seules
# lisent, MESURÉS au corpus complet avant d'entrer (ils n'y trouvent rien : docs/site/mesures/2026-12-23_*) — la garde de
# l'écran (tests/test_reperes_ecrans.py) importe ``_REPERES`` seul : l'écran du bois et de l'âge écrit encore « Non couvert
# par ce module », le sol ses modules de déformation (reliquats 58 et 59, étape 5) :
# - « module » AU SENS DE L'OUTIL, quelle que soit la casse : précédé d'un déterminant (« du module », « ce module »,
#   « les modules ») ; ce qui n'en est pas, par NATURE : une grandeur (module d'élasticité, de Young, de déformation, de
#   cisaillement, de réaction, de section, modules efficaces ou plastiques…), « les modules déduits d'un CPT » (la SAF),
#   le texte d'un lien « Ouvrir le module … » ;
# - une CELLULE de classeur dans la prose, entre parenthèses : « (C119, … ) », « Zone 3 (C187) » ; les COLONNES du classeur
#   de la grue restent (l'état du classeur après son verdict : « OK (G147) », « PAS OK (G147) », « LIMITE (G147) »,
#   « A VERIFIER (G147) »), et ce qui n'est pas une cellule par nature : le repère d'une barre de la SAF après son
#   diamètre (« 2 Ø16 (R12) »), une NUANCE d'acier (« (S355) ») et une PUBLICATION du SCI (« (P358, S355) », « h/tw,lim »
#   des doubles cornières) — la mesure au corpus complet les avait lues, 988 lieux : aucun n'était une cellule
_CELLULE = r"(?!S(?:235|275|355|420|450|460)\b|P3\d\d\b)[A-Z]{1,2}\d{2,4}"
_REPERES_NOTES = [
    ("repère interne « module » au sens de l'outil",
     # (31/12/2026, la note de la rigidité du sol) les « bornes basse et haute des modules » et « un module M » sont ceux d'un sol
     re.compile(r"(?i)(?<!ouvrir )(?<!borne basse )(?<!borne haute )"
                r"\b(?:du|le|les|ce|ces|cet|au|aux|un|des|chaque|son|ses|notre|nos|votre|vos|tous\s+les)"
                r"\s+modules?\b(?!\s+(?:M|d['’]\s*élasticité|de\s+young|d['’]\s*young|de\s+déformation|de\s+réaction|"
                r"de\s+cisaillement|de\s+flexion|d['’]\s*inertie|élastiques?|plastiques?|efficaces?|pressiométriques?|"
                r"œdométriques?|oedométriques?|sécants?|tangents?|de\s+résistance|de\s+section|déduits\s+d['’]un\s+CPT)\b)")),
    ("repère interne : cellule de classeur dans la prose",
     re.compile(r"(?<!\bOK )(?<!\bLIMITE )(?<!\bVERIFIER )(?<!\bVÉRIFIER )(?<!Ø\d )(?<!Ø\d\d )"
                r"\((?:" + _CELLULE + r")(?:\s*[,;:]\s*(?:" + _CELLULE + r"|…))*\s*(?:,\s*…\s*)?\)")),
    # (lot DH, étape 5, S3 point 12 — reliquat 64, décision du bureau du 23/12/2026) un CHEMIN DU DÉPÔT : les deux motifs de
    # tests/motifs_chemins.py, la source que lit aussi la garde de l'écran — la filière du plancher écrivait
    # « acier/donnees/profiles.json » pour source, que seule la note de la Section quelconque cherchait
    *MCH.MOTIFS_ECRAN,
    # (même étape, vu sur la page) le CODE d'un essai du cahier des charges, entre parenthèses et suivi de deux-points :
    # « Tableau des bandes (T14 : le cas et le k de chaque valeur) », huit notes SAF ; mesuré au corpus complet (2 860
    # documents) : aucun autre lieu. Une nuance d'acier n'en est pas un (« (S235 : 360 N/mm²) »)
    ("repère interne : code d'un cahier des charges", re.compile(r"\((?!S\d{3}\b)[A-Z]{1,2}\d{1,3} ?:(?!\d)")),
]
REPERES_NOTES = _REPERES + _REPERES_NOTES
_NORMES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u00a0": " ", "\u202f": " ",
                         "\u2009": " ", "\u2007": " "})


def normaliser(t):
    """Le texte tel que le juge le lit : tirets et espaces insécables ramenés au tiret et à l'espace."""
    return t.translate(_NORMES)


_FOIS = "×·/*÷"
_GROUPE_FACTEUR = re.compile(r"(?:[×·/*÷]|√)\s*\(\s*[−-]?\s*$")   # « 1/(0,8079 + … », « × (−0,7071) », « √(0,8079² »
_OPERATEUR = re.compile(r"\s*[−+-]\s*$")


def _terme_precedent(avant):
    """Le terme qui précède « ± » à la fin de ``avant`` (parenthèses comprises : « 118,5/(3 × 22) »)."""
    m = _OPERATEUR.search(avant)
    if not m:
        return None
    k, prof = m.start() - 1, 0
    while k >= 0:
        ch = avant[k]
        if ch == ")":
            prof += 1
        elif ch == "(":
            if prof == 0:
                break
            prof -= 1
        elif prof == 0 and ch in ";=:":
            break
        k -= 1
    return avant[k + 1:m.start()]


def facteur(t, i, j):
    """Le nombre ``t[i:j]`` n'est-il PAS un taux par sa FORME ? Un taux écrit en décimal est un résultat ou un terme
    (« Σ = 0,74 », « max(0,5637 ; 0,3579) », « 0,47 + 0,30 ») : sans dimension, jamais multiplié ni divisé. Ne le sont
    donc pas, quelle que soit leur valeur :
    - un FACTEUR (multiplié ou divisé : « 355/1,00 », « 0,25·Σleff », « 2,5 × 0,5833 × 470 »), y compris en tête d'un
      groupe multiplié, divisé ou sous un radical (« 1/(0,8079 + … », « × (−0,7071) », « √(0,8079² ») ;
    - une QUANTITÉ, suivie de son unité (« 3,00 m », « 2,31 mm » : un mot qui n'est pas un mot-outil) ;
    - la CONSTANTE d'une formule, ajoutée à un quotient (« p1/(3·d0) − 0,25 »).
    Un nombre égal à un taux sous l'une de ces formes n'est qu'une coïncidence de valeur."""
    from outils_notes.juge_coupures import MOTS_OUTILS
    avant = t[:i].rstrip()
    apres = t[j:].lstrip()
    if (avant[-1:] in _FOIS and avant[-1:] != "") or (apres[:1] in _FOIS and apres[:1] != ""):
        return True
    if _GROUPE_FACTEUR.search(t[:i]):
        return True
    mot = apres.replace("\u00a0", " ").split(" ")[0] if apres else ""
    if mot[:1].isalpha() and mot.lower().strip(".,;:()") not in MOTS_OUTILS:
        return True
    terme = _terme_precedent(t[:i])
    return bool(terme and "/" in terme)


def _lignes(doc):
    """[(page, texte, masque)] : les lignes lues ; ``masque`` (celle d'un cartouche) : le registre n'écrit que son
    empreinte."""
    from outils_notes.registre import masque
    out = []
    for p in doc.lecture:
        for ln in p["lignes"]:
            car = any(p["etiquettes"][i]["zone"] == "cartouche" for i in ln[5])
            out.append((p["n"], ln[4], masque if car else None))
    return out


def taux_de(doc):
    """Les taux η qu'une note AVEC les taux imprime : chaque « x % », lu x/100."""
    out = set()
    for _n, t, _m in _lignes(doc):
        for m in _POURCENT.finditer(t):
            v = round(float(m.group(1).replace(",", ".")) / 100.0, 6)
            if v >= PLANCHER:
                out.add(v)
    return out


def reperes_coupes(rel):
    """Les repères internes qu'une FIN DE LIGNE coupe : lus sur le texte recollé de chaque repli, absents de chacune de
    ses lignes. [(motif, texte recollé autour du repère, repli, rang de la ligne, début du repère dans cette ligne, repère,
    au cartouche)]."""
    cart = {k for k, z in enumerate(rel.get("zones", ())) if z["nom"] == "cartouche"}
    au_cartouche = {t[5] for t in rel.get("textes", ()) if t[7] in cart}
    out = []
    for k, rp in enumerate(rel.get("replis", ())):
        ls = [normaliser(x) for x in rp["lignes"]]
        if len(ls) < 2:
            continue
        car = any(x in au_cartouche for x in rp["lignes"])
        for i, (a, b) in enumerate(zip(ls, ls[1:])):
            colle = a + " " + b
            for motif, rx in REPERES_NOTES:
                for m in rx.finditer(colle):
                    if not (m.start() < len(a) < m.end()):    # le repère enjambe la fin de ligne…
                        continue
                    # … et AUCUNE des deux lignes ne le montre seule (sinon la ligne l'a déjà dit : « classeur C55 C25 ⏎
                    # C24 » se lit dans la première)
                    if any(x.end() > m.start() for x in rx.finditer(a)) or \
                            any(x.start() < m.end() - len(a) - 1 for x in rx.finditer(b)):
                        continue
                    t = colle[max(0, m.start() - 40):m.end() + 40].strip()
                    out.append((motif, t, k, i, m.start(), m.group(0), car))
    return out


MOTIF_TAUX = "taux écrit en décimal (égal à un taux de la note avec les taux)"
MOTIF_FORME = "rapport écrit par sa valeur (lu par sa forme)"
MOTIF_DE_LE = "« de le » / « à le » devant un nom"


def valeurs(t, sans, etas, precedent=""):
    """Les VALEURS fautives d'une ligne lue (normalisée) : [(motif, début, fin)] — chaque « % », chaque mot, chaque taux
    écrit en décimal, chaque « de le », chaque repère (une ligne qui en porte deux en donne deux). ``precedent`` (lot DH,
    étape 4, P8 — la LIGNE LOGIQUE, décision D5 a) : la ligne d'avant du même texte quand elle finit par un signe
    binaire (« p1/(3·d0) − » ⏎ « 0,25 ») — la forme d'un nombre se lit avec elle ; « Σ = » ⏎ « 0,7412 » (un « = »
    n'est pas un signe binaire) reste lu seul, en faute."""
    out = []
    if sans:
        for motif, rx in _MOTS_SANS:
            out += [(motif, m.start(), m.end()) for m in rx.finditer(t)]
        if etas:
            k0 = len(precedent) + 1 if precedent else 0
            logique = (precedent + " " + t) if precedent else t
            for m in _DECIMAL.finditer(t):
                if facteur(logique, k0 + m.start(), k0 + m.end()):
                    continue
                x = float(m.group(1).replace(",", "."))
                if x >= PLANCHER and any(abs(x - e) <= TOLERANCE for e in etas):
                    out.append((MOTIF_TAUX, m.start(1), m.end(1)))
    for m in _DE_LE.finditer(t):
        if not _INFINITIF.search(m.group(2).lower()):
            out.append((MOTIF_DE_LE, m.start(), m.end()))
    for motif, rx in REPERES_NOTES:
        out += [(motif, m.start(), m.end()) for m in rx.finditer(t)]
    return out


# ------------------------------------------------------------------ PAR LA FORME (lot DH, étape 3, Q2 — décision Q-I a)
# La note sans les taux d'une INTERACTION (décision du bureau du 16/12/2026, « somme sans sa valeur ») écrit ses efforts et
# ses résistances, jamais le rapport : la ligne de la somme dit « ≤ 1 » (ou « > 1 »), la fin « Σ ≤ 1 : OK », le
# récapitulatif « Σ » et « 1 » ; un rapport repris par une autre formule s'y écrit en quotient. Le juge PAR VALEUR ne voit
# un rapport que s'il est égal à un taux imprimé par la note avec les taux : la somme de (7.2), « η2 + 0,8·η1 », n'en est
# pas un (au corpus figé de P0, la valeur ne voyait ni 78 fins de (7.2), ni 80 cases Ed du récapitulatif, ni 75 résultats
# de lignes η). Le juge lit donc aussi la FORME, dans les notes sans les taux des genres où la note est faite ainsi :
# - une FIN d'interaction écrite par sa valeur : « sollicitant : <somme> = <nombre> » sans unité (la résistance d'une
#   interaction est sa limite : « résistant : limite = 1 ») ;
# - une case Ed SANS UNITÉ d'une interaction au récapitulatif : un nombre seul, suivi d'un nombre seul (sa limite) puis du
#   verdict, sur la même ligne de base ;
# - une ligne « η… = <nombre> » ou « η… = <nombre> (§ n) » : un texte, ou une ligne de calcul dont la formule commence
#   par « η… = » et dont le résultat est un nombre.
# Ces fautes portent le motif ``MOTIF_FORME`` ; une valeur déjà vue par sa valeur garde son motif (une faute par valeur).
#
# LES GENRES QUE LA FORME NE JUGE PAS ENCORE : leur note sans les taux écrit encore la valeur de ses interactions (la note
# n'y est pas encore faite ainsi). Une faute que la forme y trouverait ne pourrait ni s'inscrire (une faute nouvelle ne
# s'inscrit jamais) ni se corriger dans cette étape. LE CLIQUET : cette liste ne fait que RÉTRÉCIR —
# ``tests/test_sans_taux_valeurs.py`` la lit et la compare, par git, à celle du commit qui l'a créée ; un genre en sort
# dans le commit qui y fait la note sans les taux d'une interaction.
# Mesuré le 18/12/2026 sur les 1 192 notes sans les taux du corpus figé de P0 (profil, assemblages, cornière, soudures) :
# la forme trouve 235 valeurs de plus dans le choix de profilé (corrigées par la note sans les taux de ses interactions),
# 27 dans les assemblages, aucune dans la cornière ni dans les soudures (leurs notes n'écrivent aucune interaction).
# Le 19/12/2026 (lot DH, étape 4, P8 — K2.5 des assemblages) : « assemblages » en sort — la note sans les taux de leurs
# interactions est faite (la somme « ≤ 1 », la fin « Σ ≤ 1 : OK », au récapitulatif « Σ » et « 1 », un rapport repris en
# quotient : ``acier/assemblages/note_a3_textes.interaction_sans``) ; ses coefficients que la forme lirait pour un
# rapport sont des EXCEPTIONS NOMMÉES (``EXCEPTIONS_FORME``).
PAS_ENCORE_PAR_LA_FORME = {}


# ce que la forme TROUVERAIT dans les notes sans les taux des genres de la liste (``fautes`` le compte, sans en faire des
# fautes) : un genre où elle ne trouve plus rien sort de la liste — la garde le lit sur le corpus complet
TROUVEES_PAS_ENCORE = collections.Counter()


def par_la_forme(doc):
    """Le juge lit-il la FORME dans ``doc`` ? Une note SANS les taux d'un genre hors de ``PAS_ENCORE_PAR_LA_FORME``."""
    return doc.meta.get("sans") is True and (doc.meta.get("genre") or "") not in PAS_ENCORE_PAR_LA_FORME


_NOMBRE = r"[−-]?\d+(?:,\d+)?"
_FIN = re.compile(r"\bsollicitant\s*:\s*(?P<somme>[^=:]+?)\s*=\s*(?P<v>" + _NOMBRE + r")(?![\d,])(?P<apres>.*)$")
# « η… = <nombre> » : le nombre est TOUT le membre de droite (« η2 = 97,82/199,8 (§ 12) », un quotient, n'en est pas un)
_ETA = re.compile(r"(?<![^\s(;])η[\w,′]+?\s*=\s*(?P<v>" + _NOMBRE + r")(?![\d,])(?!\s*[/×÷*^+−-])(?!·)")
_SEUL = re.compile(r"^(?P<v>" + _NOMBRE + r")$")
_RESULTAT = re.compile(r"^=\s*(?P<v>" + _NOMBRE + r")(?![\d,])")
_TETE = re.compile(r"^(?P<sym>[^\s=]{1,30}?)\s=\s")
# (constat de relecture du 18/12/2026) la tête d'une rangée de SOMME de rapports — « η2 + 0,8·η1 = … » (7.2), « Σ = … » :
# son symbole a des espaces ; sans lui, la recherche remontait la colonne et ne trouvait la somme que par la ligne d'AU-DESSUS
_TETE_SOMME = re.compile(r"^(?P<sym>(?:η[\w,′]*|Σ)(?:\s*[+−]\s*(?:[\d,]+·)?η[\w,′]*)+|Σ)\s=\s")
_SOMME_SYMBOLE = re.compile(r"(?:η[\w,′]*|Σ)(?:\s*[+−]\s*(?:[\d,]+·)?η[\w,′]*)+|Σ")
_SYMBOLE_AVANT = re.compile(r"(?:^|[\s(;·])(?P<sym>[^\s=;()·]{1,30})\s*=\s*$")
_DERNIER_MOT = re.compile(r"(?:^|[\s·;])(?P<sym>[^\W\d][^\s=;()·]{0,29})\s*$")
_ETA_SYMBOLE = re.compile(r"η[\w,′]+")
# la LIMITE d'une interaction (sa « résistance ») et le VERDICT d'une ligne du récapitulatif
_LIMITE = re.compile(r"^1(?:,0+)?$|^1,40*$")
_VERDICT = re.compile(r"^(?:OK|NON OK|bloqué|non couvert|hors domaine|hors verdict)$")
# les COEFFICIENTS NOMMÉS (constat C7 : les coïncidences du choix de profilé — « Cyy = 1,003 », « γM1 = 1,00 »,
# « β = 1,00 », « λ̄LT,0 = 0,20 »…) : un nombre qui leur est DONNÉ n'est pas un taux, quelle que soit sa valeur.
# (Lot DH, étape 4, P8 — reliquats 28 et 45, décision D3 a) une liste FERMÉE de symboles, jamais une initiale : « C… »
# et « k… » excusaient « Cu = 0,7400 » ou « kη = 0,7400 », qui sont des fautes. Les symboles RELEVÉS : ceux que l'excuse
# par l'initiale excusait au corpus figé de l'étape 3 (mesuré le 19/12/2026 sur les notes sans les taux rendues à
# cd0250f : 18 valeurs, 11 symboles, toutes du choix de profilé — B′z, Cyy, a, ΦLT, β, γM1, λ̄0,lim, λ̄F, φd, φy, φz),
# leurs symboles jumeaux dans la même formule (Czy, B′y, γM0, γM2, λ̄LT,0), et ceux de la décision D3 (αb, αb,ver,
# αb,b, ψs,N,g, ρ). Un symbole nouveau s'ajoute ici, nommé — le Traitement mesure la liste au corpus complet. (Étape 5 :
# les cas de référence de tous les modules au corpus donnent deux coïncidences, αb,hor = 0,7576 — le jumeau horizontal
# d'αb,ver — et l'élancement réduit λ̄d = 1,476 de la méthode NBN B 51-002.)
COEFFICIENTS = frozenset((
    "a", "β", "γM0", "γM1", "γM2", "Cyy", "Czy", "B′y", "B′z", "ΦLT", "φd", "φy", "φz", "λ̄F", "λ̄0,lim", "λ̄LT,0",
    "αb", "αb,ver", "αb,hor", "αb,b", "λ̄d", "ψs,N,g", "ρ",
))


class _Liste:
    """``COEFFICIENT.fullmatch(s)`` : le symbole ``s`` est-il dans la liste fermée (la forme d'appel d'avant, gardée)."""

    @staticmethod
    def fullmatch(s):
        return s in COEFFICIENTS


COEFFICIENT = _Liste()
# (lot DH, étape 4, P8 — reliquat 27, décision D4 a) les coefficients que la FORME lirait pour un rapport (« η… =
# nombre ») : des EXCEPTIONS NOMMÉES — (genre, chapitre, symbole, formule de sa ligne, raison). La forme excuse la
# valeur d'une ligne dont le symbole ET la formule sont ceux de l'exception, jamais une valeur seule — et, sur cette
# ligne, la seule valeur DONNÉE à ce symbole : « (η1 = 0,7) · η2 = 0,74 » garde sa faute sur η2 (lot DH, étape 4,
# Traitement — constat de relecture « gardes » 5 : la ligne entière était excusée). Le chapitre dit où vit l'exception ;
# le juge ne le lit pas (une ligne lue ne porte pas son chapitre) : c'est le symbole et la formule qui la nomment.
EXCEPTIONS_FORME = (
    ("assemblages", "Âme du poteau en traction (platine d'about sur poteau)", "η1",
     r"^η1 = \(\(n1 − 1\)·p1 − n1·d0/2\)/",
     "coefficient géométrique de la ligne de rupture de l'âme (SCI P358), pas un rapport : il peut être négatif"),
    ("assemblages", "Âme du poteau (plat d'âme sur poteau)", "η1", r"^η1 = hp/dc\b",
     "coefficient géométrique hp/dc (SCI P358), pas un rapport"),
    ("assemblages", "Limites — adhérence de la crosse (pied de poteau)", "η1", r"\(η1 = 0,7\)",
     "coefficient d'adhérence de la crosse (EN 1992-1-1 §8.4.2), pas un rapport"),
)
EXCEPTEES = collections.Counter()      # (genre, chapitre) → les valeurs que la forme y a excusées (la mesure)
# les composantes d'un VECTEUR UNITAIRE écrit entre parenthèses (« n = (0,7071 ; 0 ; 0,7071) » des soudures) ; « max(… ;
# …) » n'en est pas un (une fonction : une lettre devant la parenthèse)
_VECTEUR = re.compile(r"(?<![\w)])\(\s*(" + _NOMBRE + r")\s*;\s*(" + _NOMBRE + r")(?:\s*;\s*(" + _NOMBRE + r"))?\s*\)")
_TOL_UNITAIRE = 0.002


def _f(s):
    return float(s.replace("−", "-").replace(",", "."))


class Lignes:
    """Les lignes lues HORIZONTALES d'une page (une rangée de calcul se lit ainsi), rangées par ligne de base (y vers le
    bas) — ``entre(y0, y1)`` : celles dont la ligne de base est entre y0 et y1."""

    def __init__(self, page):
        self.lignes = sorted((ln for ln in page["lignes"] if tuple(ln[6]) == (1.0, 0.0)), key=lambda x: x[1])
        self.ys = [x[1] for x in self.lignes]
        self.largeur = page.get("w") or 0.0
        self.etiquettes = page.get("etiquettes") or []

    def dessin(self, r):
        """La ligne lue ``r`` est-elle écrite dans un DESSIN (la zone de chacune de ses étiquettes) ?"""
        return bool(r[5]) and all(self.etiquettes[e].get("zone") == "dessin" for e in r[5])

    def entre(self, y0, y1):
        return self.lignes[bisect.bisect_left(self.ys, y0):bisect.bisect_right(self.ys, y1)]

    def base(self, r):
        """Les lignes sur la ligne de base de ``r`` (± 0,35 de la taille), elle exceptée."""
        tol = 0.35 * r[3]
        return [x for x in self.entre(r[1] - tol - 2, r[1] + tol + 2)
                if x is not r and abs(x[1] - r[1]) <= 0.35 * max(x[3], r[3])]


def symbole_de_rangee(L, r):
    """Le symbole de la formule de la RANGÉE de calcul dont ``r`` est le résultat (``tete_de_rangee``), ou None."""
    x = tete_de_rangee(L, r)
    return x[0] if x else None


def tete_de_rangee(L, r):
    """(symbole, texte de sa ligne) de la formule de la RANGÉE de calcul dont ``r`` (une ligne lue : un résultat posé
    seul, « = 1,003 ») est le résultat, lu comme l'œil le lit : en remontant la rangée depuis la ligne de base du résultat, la ligne à sa
    gauche qui commence par « <symbole> = » (la colonne « formule » : la première ligne de son repli). La rangée s'arrête
    à la ligne de base qui porte, au-dessus, quelque chose dans la colonne du résultat (le résultat de la rangée d'avant,
    une fin, un titre). La colonne de calcul d'une note A3 tient dans le tiers de sa page. None : pas de rangée."""
    t = r[3]
    tol, pas = 0.35 * t, 1.6 * t
    bord = r[2] - 0.34 * L.largeur
    y = r[1]
    for k in range(16):
        ici = L.entre(y - tol, y + tol)
        if k and any(x[2] > r[0] + 0.5 and x[0] < r[2] + 2 for x in ici):
            return None
        for x in sorted((x for x in ici if x is not r and x[2] <= r[0] + 0.5 and x[0] >= bord), key=lambda x: x[0]):
            m = _TETE_SOMME.match(normaliser(x[4])) or _TETE.match(normaliser(x[4]))
            if m:
                return m.group("sym"), normaliser(x[4])
        haut = [x[1] for x in L.entre(y - pas, y - tol - 1e-9) if x[2] <= r[0] + 0.5 and x[0] >= bord]
        if not haut:
            return None
        y = max(haut)
    return None


_TETE_COLONNE = re.compile(r"^(?P<sym>[^\s=]{1,30}) =$")


def symbole_de_colonne(L, r):
    """(Lot DH, étape 4, P8 — reliquat 28) Le symbole de l'EN-TÊTE de la colonne d'un tableau dont ``r`` (un nombre posé
    seul) est une case, lu comme l'œil le lit : en remontant la colonne (les lignes qui recouvrent ``r`` en x), par-dessus
    les cases des rangées d'avant (des nombres) et les lignes de l'en-tête (sa formule, son unité), la ligne « <symbole> = »
    (« ρ = » au-dessus de « (bras + Δy)/(YH + Δy) » : la colonne ρ du tableau des sections de la cornière). Une ligne
    plus large que trois cases (un titre, une phrase) arrête la remontée ; un NOMBRE retrouvé au-dessus des lignes de
    l'en-tête aussi (lot DH, étape 4, Traitement — constat de relecture « gardes » 6) : c'est la case d'un AUTRE tableau,
    posé au-dessus — une colonne « η » (en-tête sans « = ») sous un tableau « ρ = » n'hérite pas de l'excuse de ρ. None :
    pas d'en-tête."""
    large = 3.0 * max(r[2] - r[0], 1.0)
    au_dessus = sorted((x for x in L.lignes if x[1] < r[1] - 0.5 * r[3] and x[0] < r[2] and x[2] > r[0]),
                       key=lambda x: -x[1])
    entete = False                         # (passé dans les lignes de l'en-tête : une case au-dessus est un autre tableau)
    for x in au_dessus[:10]:
        tx = normaliser(x[4]).strip()
        m = _TETE_COLONNE.match(tx)
        if m:
            return m.group("sym")
        if x[2] - x[0] > large:
            return None
        if _SEUL.match(tx):
            if entete:
                return None
        else:
            entete = True
    return None


def _ligne_au_dessus(L, r):
    """La ligne lue juste au-dessus de ``r``, au même début (la ligne d'avant d'un même repli), ou None."""
    t = r[3]
    cands = [x for x in L.entre(r[1] - 1.7 * t, r[1] - 0.6 * t) if abs(x[0] - r[0]) <= 2.0]
    return max(cands, key=lambda x: x[1]) if cands else None


def _seule(t):
    """La ligne lue n'est-elle qu'un nombre, ou qu'un résultat (« = 0,74 ») ?"""
    m = _RESULTAT.match(t)
    return bool(_SEUL.match(t) or (m and t[m.end():].strip() == ""))


def symbole_de_valeur(L, r, t, i):
    """Le symbole auquel la valeur ``t[i:…]`` de la ligne lue ``r`` (texte normalisé ``t``) est DONNÉE, ou None :
    « <symbole> = <valeur> » sur la même ligne ; au début d'une ligne (« = 1,003 · Czy = … »), le dernier mot de la
    ligne d'avant du même texte (« … · Cyy ») ; un résultat posé seul (« = 1,003 »), le symbole de sa rangée."""
    avant = t[:i]
    if avant.strip() != "=":
        m = _SYMBOLE_AVANT.search(avant)
        return m.group("sym") if m else None
    if _seule(t):
        return symbole_de_rangee(L, r)
    h = _ligne_au_dessus(L, r)
    if h is not None and not _RESULTAT.match(normaliser(h[4])):
        m = _DERNIER_MOT.search(normaliser(h[4]))
        if m:
            return m.group("sym")
    return None


def _composantes(t):
    """Les composantes (textes, sans signe) des vecteurs unitaires écrits entre parenthèses dans ``t``, et leurs
    étendues : ([(début, fin)], {texte})."""
    etendues, textes = [], set()
    for m in _VECTEUR.finditer(t):
        xs = [g for g in m.groups() if g is not None]
        if abs(sum(_f(x) ** 2 for x in xs) - 1.0) <= _TOL_UNITAIRE:
            etendues.append((m.start(), m.end()))
            textes |= {x.lstrip("−-") for x in xs}
    return etendues, textes


def valeurs_nommees(lecture, etas):
    """Les valeurs (leur texte) que la note DONNE à un coefficient nommé — « Cyy = 1,003 », le résultat de la rangée
    de B′z — et les composantes de ses vecteurs unitaires, parmi les nombres égaux à un taux (les seuls qu'il faut
    excuser) : une substitution qui les REPREND (« √(0,7116² − 0,1499) », « 247,9 × ⏎ 0,7071)/6 ») ne dit pas un taux."""
    out = set()
    for page in lecture:
        L = Lignes(page)
        for ln in L.lignes:
            t = normaliser(ln[4])
            out |= _composantes(t)[1]
            for m in _DECIMAL.finditer(t):
                x = float(m.group(1).replace(",", "."))
                if not any(abs(x - e) <= TOLERANCE for e in etas):
                    continue
                s = symbole_de_valeur(L, ln, t, m.start(1))
                if s and COEFFICIENT.fullmatch(s):
                    out.add(m.group(1))
    return out


def excuse(L, r, t, i, j, nommees=frozenset()):
    """Pourquoi la valeur ``t[i:j]`` n'est PAS un taux par sa FORME, ou None :
    - elle est la composante d'un VECTEUR UNITAIRE écrit entre parenthèses ;
    - un COEFFICIENT NOMMÉ (``COEFFICIENT``) la reçoit (« Cyy = 1,003 », le résultat de la rangée de Cyy) ;
    - SANS symbole à elle, prise dans une substitution (ni seule sur sa ligne, ni la valeur d'une fin), elle REPREND la
      valeur d'un coefficient nommé ou d'une composante de la note (``nommees`` : ``valeurs_nommees``) ;
    - seule sur sa ligne, elle est écrite dans un DESSIN (une cote, la valeur d'un diagramme : « 1,306 », le cisaillement
      du diagramme des contraintes d'un PRS) — mesuré le 18/12/2026 : au corpus figé de P0, les 5 seules valeurs relevées
      dans un dessin sont celles-là."""
    if any(a < i < b for a, b in _composantes(t)[0]):
        return "composante d'un vecteur unitaire"
    if _SEUL.match(t) and L.dessin(r):
        return "valeur d'un dessin"
    if _SEUL.match(t):
        c = symbole_de_colonne(L, r)
        if c and COEFFICIENT.fullmatch(c):
            return "coefficient nommé (en-tête de sa colonne)"
    s = symbole_de_valeur(L, r, t, i)
    if s:
        return "coefficient nommé" if COEFFICIENT.fullmatch(s) else None
    if _seule(t) or any(m.start("v") == i for m in _FIN.finditer(t)):
        return None
    if t[i:j] in nommees:
        return "valeur nommée reprise dans une substitution"
    return None


def _exception(genre, texte, symbole):
    """L'exception NOMMÉE (``EXCEPTIONS_FORME``) du genre ``genre`` dont la formule est celle de ``texte`` (la ligne de la
    formule d'une rangée, ou la ligne lue) ET le symbole celui de la valeur jugée (``symbole`` : « η1 » ; un autre
    symbole de la même ligne, « η2 », n'est jamais excusé) : (genre, chapitre), ou None."""
    for g, chapitre, sym, rx, _raison in EXCEPTIONS_FORME:
        if g == genre and symbole == sym and re.search(rx, texte or ""):
            return g, chapitre
    return None


def par_forme(L, r, t, genre=None):
    """Les valeurs d'une ligne lue que la FORME dit écrites à la place d'un rapport : [(début, fin, sorte)] — sauf le
    coefficient d'une EXCEPTION NOMMÉE (``EXCEPTIONS_FORME`` : compté dans ``EXCEPTEES``)."""
    out = []
    m = _FIN.search(t)
    if m:
        apres = m.group("apres").lstrip()
        if apres == "" or apres[:1] in "·;" or apres.startswith("résistant"):
            out.append((m.start("v"), m.end("v"), "fin d'une interaction"))
    for m in _ETA.finditer(t):
        e = _exception(genre, t, t[m.start():m.start("v")].split("=")[0].strip())
        if e:
            EXCEPTEES[e] += 1
            continue
        out.append((m.start("v"), m.end("v"), "η… = nombre"))
    m = _SEUL.match(t)
    if m:
        droite = sorted((x for x in L.base(r) if x[0] > r[2]), key=lambda x: x[0])
        if len(droite) >= 2 and _LIMITE.match(normaliser(droite[0][4])) \
                and _VERDICT.match(normaliser(droite[1][4]).strip()):
            out.append((m.start("v"), m.end("v"), "case Ed d'une interaction"))
    m = _RESULTAT.match(t)
    if m and t[m.end():].strip() == "":
        x = tete_de_rangee(L, r)
        if x and (_ETA_SYMBOLE.fullmatch(x[0]) or _SOMME_SYMBOLE.fullmatch(x[0])):
            e = _exception(genre, x[1], x[0])
            if e:
                EXCEPTEES[e] += 1
            else:
                out.append((m.start("v"), m.end("v"), "η… = nombre"))
    return out


_SIGNES_BINAIRES = ("−", "+", "-", "×", "·", "/", "*", "÷")
_DEBUT_DECIMAL = re.compile(r"^\(*\d{1,3},\d")


def precedent_logique(L, r, t):
    """(Lot DH, étape 4, P8 — la LIGNE LOGIQUE) La ligne d'avant du même texte quand la ligne lue ``r`` (texte ``t``)
    commence par un nombre et qu'elle finit par un signe binaire (« p1/(3·d0) − » ⏎ « 0,25 », « … × » ⏎ « 0,3997 ») :
    son texte ; "" sinon."""
    if not _DEBUT_DECIMAL.match(t):
        return ""
    h = _ligne_au_dessus(L, r)
    if h is None:
        return ""
    th = normaliser(h[4]).rstrip()
    return th if th.endswith(_SIGNES_BINAIRES) else ""


def valeurs_page(page, sans, etas, forme=False, excuses=True, nommees=frozenset(), genre=None):
    """Les valeurs fautives de chaque ligne lue d'une page : [(ligne, motif, début, fin)] — ``valeurs`` de chaque ligne,
    sauf un taux écrit en décimal que la forme EXCUSE (``excuse`` ; ``nommees`` : ``valeurs_nommees`` de la note) ; plus,
    quand ``forme`` (une note sans les taux d'un genre que la forme juge : ``par_la_forme``), les valeurs que la FORME dit
    écrites à la place d'un rapport et que la valeur n'a pas vues (``MOTIF_FORME``). ``excuses`` (mesure) : False pour le
    juge d'avant."""
    out = []
    L = None
    for ln in page["lignes"]:
        t = normaliser(ln[4])
        horiz = tuple(ln[6]) == (1.0, 0.0)
        prec = ""
        if sans and etas and horiz and _DEBUT_DECIMAL.match(t):
            L = L or Lignes(page)
            prec = precedent_logique(L, ln, t)
        vs = valeurs(t, sans, etas, prec)
        if excuses and horiz and any(mo == MOTIF_TAUX for mo, _a, _b in vs):
            L = L or Lignes(page)
            vs = [(mo, a, b) for mo, a, b in vs if mo != MOTIF_TAUX or excuse(L, ln, t, a, b, nommees) is None]
        if forme and sans and horiz:
            L = L or Lignes(page)
            vus = {a for mo, a, b in vs if mo == MOTIF_TAUX}
            vs += [(MOTIF_FORME, a, b) for a, b, _s in par_forme(L, ln, t, genre) if a not in vus]
        out += [(ln, mo, a, b) for mo, a, b in vs]
    return out


def _etendue(w, k, v):
    """La fin, dans le texte entier ``w``, de la valeur ``v`` (lue normalisée) qui y commence en ``k`` ; None quand elle
    déborde de ce texte (une valeur lue à cheval sur deux textes posés sur la même ligne)."""
    i = k
    for c in v:
        if c == " ":
            if i >= len(w) or not w[i].isspace():
                return None
            while i < len(w) and w[i].isspace():
                i += 1
        elif i < len(w) and normaliser(w[i]) == c:
            i += 1
        else:
            return None
    return i


def contexte(w, k, v):
    """Le contexte (``regle_point.contexte``) de la valeur ``v`` lue, placée en ``k`` dans son texte entier ``w``."""
    fin = _etendue(w, k, v)
    w2 = w[:k] + v + ("" if fin is None else w[fin:])
    return RP.contexte(w2, k, k + len(v))


def fautes(doc, avec=None):
    """Les fautes d'un document : [(motif, identité, page, {valeur, lu, sorte, ligne})] — une par VALEUR fautive ;
    ``avec`` : la même note AVEC les taux quand ``doc`` est la note sans les taux. L'identité : le contexte de la valeur
    dans son texte entier, en mots (``regle_point.mots_autour``) ; « lu » : ce contexte tel quel ; « ligne » : la ligne
    lue (ou le texte recollé autour d'un repère coupé) — ce qui est JUGÉ, jamais son identité."""
    from outils_notes import texte_entier as TE
    from outils_notes.registre import masque
    out = []
    sans = doc.meta.get("sans") is True
    etas = sorted(taux_de(avec)) if (sans and avec is not None) else []
    tx = None

    def dire(motif, ctx, page, valeur, sorte, car, ligne):
        ident = RP.mots_autour(ctx)
        info = {"valeur": valeur, "lu": ctx, "sorte": sorte, "ligne": ligne}
        if car:                                          # (le texte d'un cartouche ne sort pas des suites)
            ident = info["lu"] = info["ligne"] = masque(ident)
        out.append((motif, ident, page, info))

    for motif, t, k, i, d, v, car in reperes_coupes(doc.releve):
        tx = tx or TE.Textes(doc)
        w, _debuts = tx.repli(k)
        p = tx.place_dans_repli(k, i, d)
        dire(motif, contexte(w, p, v), None, v, "repère coupé par la fin de ligne", car, t)
    forme = par_la_forme(doc)
    nommees = valeurs_nommees(doc.lecture, etas) if etas else frozenset()
    pas_encore = sans and not forme and (doc.meta.get("genre") or "") in PAS_ENCORE_PAR_LA_FORME
    for pg in doc.lecture:
        if pas_encore:
            TROUVEES_PAS_ENCORE[doc.meta["genre"]] += sum(
                1 for _l, mo, _a, _b in valeurs_page(pg, sans, etas, True, nommees=nommees, genre=doc.meta.get("genre"))
                if mo == MOTIF_FORME)
        for ln, motif, a, b in valeurs_page(pg, sans, etas, forme, nommees=nommees, genre=doc.meta.get("genre")):
            t = normaliser(ln[4])
            tx = tx or TE.Textes(doc)
            w, k, sorte = tx.entier(pg, ln, a)
            dire(motif, contexte(w, k, t[a:b]), pg["n"], t[a:b], sorte, tx.cartouche(pg, ln, a), ln[4])
    return out


# les cas de la règle elle-même (les gardes les rejouent : une forme oubliée rougit) — (texte, motifs attendus)
CAS = [
    ("(P-2, tranché par le bureau le 02/11/2026)", ["repère interne « P-n »", "repère interne « tranché par le bureau le »"]),
    ("décision tranchée par le bureau le 03/11/2026", ["repère interne « tranché par le bureau le »"]),
    ("voir P\u20112 et P\u20133", ["repère interne « P-n »"]),
    ("calculé par le module « soudures »", ["repère interne « module » + nom de module"]),
    ("lu dans la cellule C19 du classeur", ["repère interne : cellule de classeur"]),
    ("lu dans le classeur C19", ["repère interne : cellule de classeur"]),
    ("méthode historique (feuille P8 du classeur)", ["repère interne : cellule de classeur"]),
    ("la feuille de calcul jointe", []),
    ("la feuille S355 du classeur du déversement prenait 157 N/mm²", []),
    ("imprimée sur une feuille A3", []),
    # (constat de relecture du 18/12/2026) les repères du choix de profilé et des soudures
    ("Pour information (décision du bureau n° 3, non retenue)", ["repère interne « décision du bureau »"]),
    ("selon les décisions bureau du 12/11", ["repère interne « décision du bureau »"]),
    ("méthode ELS du brief", ["repère interne « brief »"]),
    ("refusé par l'écran Streamlit", ["repère interne « l'écran Streamlit »"]),
    ("le bureau d'études retient la variante", []),
    ("le module d'élasticité E = 210 000 N/mm²", []),
    ("de le calculer", []),
]


def regle(t):
    """Les motifs de repère interne et de « de le » d'une ligne (la règle seule, pour ses cas)."""
    t = normaliser(t)
    out = [m for m, rx in _REPERES if rx.search(t)]
    if any(not _INFINITIF.search(m.group(2).lower()) for m in _DE_LE.finditer(t)):
        out.append("« de le » / « à le » devant un nom")
    return out


def regle_notes(t):
    """La règle des NOTES (ses cas) : ``regle`` et les repères que seules les notes lisent (``_REPERES_NOTES``)."""
    return regle(t) + [m for m, rx in _REPERES_NOTES if rx.search(normaliser(t))]


# (Traitement de l'étape 4) les cas des repères que seules les notes lisent — (texte, motifs attendus)
CAS_NOTES = [
    ("Le module est celui du classeur", ["repère interne « module » au sens de l'outil"]),
    ("calculé par ce module", ["repère interne « module » au sens de l'outil"]),
    ("hors du domaine du module", ["repère interne « module » au sens de l'outil"]),
    ("le module d'élasticité E = 210 000 N/mm²", []),
    ("le module de Young du bois", []),
    ("Les modules déduits d'un CPT sont des corrélations", []),
    ("Au centre, borne basse des modules ; une ligne sur 1", []),
    ("Borne haute des modules (M haut de l'import)", []),
    ("Aucune couche n'a une épaisseur et un module M.", []),
    ("la borne des modules du site", ["repère interne « module » au sens de l'outil"]),
    ("aire et modules efficaces (EN 1993-1-5)", []),
    ("Ouvrir le module Poutres béton armé", ["repère interne « module » + nom de module"]),
    ("Module", []),
    ("écart lu dans le classeur (C119, C120)", ["repère interne : cellule de classeur dans la prose"]),
    ("Zone 3 (C187)", ["repère interne : cellule de classeur dans la prose"]),
    ("valeurs (C119, …)", ["repère interne : cellule de classeur dans la prose"]),
    ("néc. 203,4 > posé 203,2 mm² · PAS OK (G147)", []),
    ("100,3 % · OK (G147)", []),
    ("LIMITE (G147)", []),
    ("bas Ø12/15 + 2 Ø16 (R12)", []),
    ("traction (EC3)", []),
    ("SOUDURE — DEUX CORDONS LE LONG DE LA PLATINE (C6)", []),
    ("h/tw,lim (P358, S355)", []),
    ("Tableau des bandes (T14 : le cas et le k de chaque valeur)", ["repère interne : code d'un cahier des charges"]),
    ("Tableau des bandes (le cas et le k de chaque valeur)", []),
    ("Cordons (S235 : 360 N/mm²)", []),
    ("w,lim : c ≤ K·h/(h/tw)³ avec K = 110000 (S355)", []),
    ("la feuille du classeur du déversement prenait 157 N/mm² (S355).", []),
    ("écart lu dans le classeur (C119, C120) pour l'acier S355", ["repère interne : cellule de classeur dans la prose"]),
    ("Filière F1 : HEB 140 S235, source : acier/donnees/profiles.json",
     ["repère interne : chemin d'un fichier du dépôt (toute extension)", "repère interne : chemin d'un module du dépôt"]),
    ("Filière F1 : HEB 140 S235, source : catalogue des profilés du site", []),
    ("https://www.exemple.be/acier/donnees.pdf", []),
    ("NBN EN 1993-1-1/A1, I_T/I_p, N/mm²", []),
]


def correction(doc, motif):
    """La correction du plan (ou la question en attente) qui retirera la faute."""
    if motif in (MOTIF_TAUX, MOTIF_FORME):
        return "K2.5"
    if motif.startswith("repère interne"):
        return "K2.6"
    if motif.startswith("« de le »"):
        return "K2.4"
    return {"soudures": "K2.1", "assemblages": "K2.2"}.get(doc.meta["genre"], "hors plan")
