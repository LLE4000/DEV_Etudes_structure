# -*- coding: utf-8 -*-
"""Le gabarit des notes acier — la note SANS les taux (une responsabilité : ce qui s'écrit à la place d'un taux).

Demande du propriétaire (25/11/2026) : « afficher les pourcentages de résultats dans la note de calcul ou pas. […] Si
je dimensionne tout, je n'ai pas envie qu'on voie en un clin d'œil que j'ai dimensionné tout à 60 % » —
``infos["sans_taux"]`` (``SANS_TAUX``), recopié dans ``doc_meta``. La note garde alors tout ce qui PROUVE — Ed, Rd, le
verdict de chaque vérification (``verdict`` : « OK » / « NON OK »), la vérification dimensionnante — et n'écrit plus un
seul pourcentage (décision du 10/12/2026 : pas même un seuil, « HEd > 0,1·VEd » — ``masquer``).

Ces règles servent les notes A4 des assemblages (``acier/assemblages/note_kit.py`` les rend lisibles sous leurs noms)
et toutes les notes A3 du module acier."""
import re

from acier.substitution import fmt

SANS_TAUX = "sans_taux"                     # la clé de ``infos`` (l'écran du site) et de ``doc_meta`` (les notes)


def sans_taux(doc):
    """La note s'écrit-elle SANS les taux ? (``doc`` : le ``doc_meta`` d'une note, ou les ``infos`` qu'elle reçoit.)"""
    return bool((doc or {}).get(SANS_TAUX))


def verdict(ok):
    """Ce que la colonne η d'un tableau dit à la place d'un taux."""
    return "OK" if ok else "NON OK"


# « η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 % » : la ligne qui finit une vérification, dans les six moteurs
_ETA_COMPAREE = re.compile(r"η = (?P<ed>[^=;]+?) / (?P<rd>[^=;]+?) = (?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%\s*(?P<op>≤|>)\s*100\s*%")
# « … = 27,0 % », « → 85 % », « (85 %) » : un taux en fin d'égalité ou entre parenthèses (les lignes substituées des doubles
# cornières, les tableaux « calcul à la main » du pied de poteau)
_TAUX_FINAL = re.compile(r"\s*(?:=|→)\s*(?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%|\s*\((?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%\)")


# « béton d'ancrage à 107,7 %, hors périmètre » : un taux dit dans une phrase (le motif « à vérifier » du pied de poteau)
_TAUX_DIT = re.compile(r"\s+à\s+(?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%")
# un seuil écrit en pourcentage d'une grandeur (« 10 % de VEd ») : sans les taux, il s'écrit en fraction (« 0,1·VEd »)
_SEUIL = re.compile(r"(\d+(?:,\d+)?)\s*%\s+de\s+")


def masquer_taux(texte):
    """Un texte de la note SANS ses taux : « η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 % » devient « 66,70 kN ≤ 83,07 kN »
    (la comparaison reste, le pourcentage part) ; ailleurs, le « = 27,0 % », le « → 85 % », le « (85 %) » ou le
    « à 107,7 % » est retiré. Un SEUIL (« au-delà de 100 % ») n'est pas un taux : il reste."""
    t = _ETA_COMPAREE.sub(lambda m: m.group("ed").strip() + " " + m.group("op") + " " + m.group("rd").strip(), texte)
    return _TAUX_DIT.sub("", _TAUX_FINAL.sub("", t))


def masquer(texte, sans):
    """Un texte libre d'une note A3 SANS les taux : ses pourcentages retirés (``masquer_taux``) et un seuil en
    pourcentage d'une grandeur écrit en fraction (« HEd > 10 % de VEd » → « HEd > 0,1·VEd ») — la note sans les taux
    n'écrit plus un seul « % » (décision du 10/12/2026). Avec les taux (``sans`` faux) : le texte tel quel."""
    if not sans:
        return texte
    return _SEUIL.sub(lambda m: fmt(float(m.group(1).replace(",", ".")) / 100) + "·", masquer_taux(texte))
