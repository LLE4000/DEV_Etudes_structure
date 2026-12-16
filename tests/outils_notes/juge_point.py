# -*- coding: utf-8 -*-
"""Le JUGE du point décimal dans les notes (lot DH, G1) — écrit UNE fois, indépendant des formateurs qu'il juge : il
LIT LE PDF RENDU (``lecture_pdf.lignes``) — la récidive de PL-E14 (« γQ = 1.5 » du plancher, déclaré corrigé le
28/11/2026) venait d'un test qui vérifiait le convertisseur sur une phrase recopiée, sans lire la note.

LA RÈGLE, mécanique : tout « chiffres.chiffres » que l'œil lit comme un nombre est une faute, HORS D'UN MARQUEUR. Les
marqueurs, écrits ici UNE fois :
- « § » (« § 6.2 », « §4.5.3 ») ;
- « tableau(x) », « Tab. », « fig. » / « figure(s) », « expression(s) », en capitales ou non, dont la liste qui suit
  (« tableaux 3.3 ANB et 3.4 ANB », « tableau 3.3 ANB ; 3.8 et 3.10 ANB », « expressions (6.61) et (6.62) ») ;
- une CLASSE DE BOULON (``CLASSES_BOULON`` : 8.8, 10.9…) près de son boulon (« M20 8.8 », « boulons 10.9 »,
  « 8.8 non précontraints »), et la liste qui la suit (« boulons 8.8 ou 10.9 ») ;
- un nom de produit nommé (``PRODUITS``, aucun aujourd'hui).
Ne sont pas des nombres : une suite de plus de deux groupes (« 4.5.3.2 », une date « 16.12.2026 »), un groupe collé à
une lettre (« v2.1 », « 6.10a ») — sauf une lettre d'UNITÉ collée après lui (« 4.50m », « 2.5t », « 1.5h » : ``UNITES_COLLEES``,
constat de relecture du 16/12/2026). Une référence de norme écrite sans son marqueur (« (6.61) » seul, « 6.1(1) ») EST
une faute : le marqueur se met (« expression (6.61) », « § 6.1(1) ») — comptée à part (``MOTIF_REFERENCE``), le plan
ne prévoyant que les nombres."""
import re

CLASSES_BOULON = frozenset(("4.6", "4.8", "5.6", "5.8", "6.8", "8.8", "10.9", "12.9"))
UNITES_COLLEES = frozenset("mths")              # une lettre seule collée APRÈS un nombre : son unité, pas un repère
PRODUITS = ()
_CANDIDAT = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?!\d|\.\d)")
_MARQUEUR = re.compile(r"(?:§\s*|\b(?i:tableaux?|tab\.|fig\.|figures?|expressions?)\s*)"
                       r"(?:[(\[]?[\d.]+[a-zA-Z]?[)\]]?\s*(?:ANB\s*(?:;\s*)?)?(?:,|et|à|ou|/)?\s*)*[(\[]?$")
_SUITE_DE_CLASSES = re.compile(r"(?:\b(?:4\.6|4\.8|5\.6|5\.8|6\.8|8\.8|10\.9|12\.9)\s*(?:,|ou|et|/)\s*)+$")
_PRES_BOULON = re.compile(r"(?:\bM\d{1,2}|\bboulons?|\bclasse|\bvis|\btiges?|\bHR)\W{0,3}(?:\w+\W{1,3}){0,2}$", re.I)
_DESIGNATION = re.compile(r"\b(?:CHS|RHS|SHS|HD|HE|L|UPN|UPE|IPE|HEA|HEB|HEM|T|Ø)\s?\d+(?:[.,]\d+)?\s?[x×]", re.I)


def candidats(t):
    """Les « chiffres.chiffres » d'une ligne que l'œil lit comme un nombre : (début, fin, texte)."""
    out = []
    for m in _CANDIDAT.finditer(t):
        i, j = m.start(), m.end()
        avant = t[i - 1] if i else ""
        apres = t[j:j + 2]
        if avant.isalpha() and avant not in "Øøx×":
            continue                                      # collé à une lettre : un identifiant (« v2.1 »)
        if apres[:1].isalpha() and not apres[1:2].isalpha() and not (apres[:1] in "x×" and apres[1:2].isdigit()) \
                and apres[:1] not in UNITES_COLLEES:
            continue                                      # « 6.10a » : un repère, pas un nombre (« 48.3x2.5 », « 4.50m » en sont)
        out.append((i, j, m.group(0)))
    return out


def marque(t, i, j, nombre):
    """Le nombre ``t[i:j]`` est-il dans un marqueur nommé ?"""
    avant = t[max(0, i - 60):i]
    if _MARQUEUR.search(avant):
        return True
    if nombre in CLASSES_BOULON and (_PRES_BOULON.search(t[max(0, i - 25):i]) or re.match(r"\s*(?:non\s+)?précontraint",
                                                                                            t[j:j + 20])):
        return True
    m = _SUITE_DE_CLASSES.search(t[max(0, i - 30):i]) if nombre in CLASSES_BOULON else None
    if m:                                                 # « boulons 8.8 ou 10.9 » : la liste suit sa première classe
        s0 = m.start() + max(0, i - 30)
        premiere = re.match(r"\d+\.\d+", t[s0:]).group(0)
        return marque(t, s0, s0 + len(premiere), premiere)
    return any(p in t for p in PRODUITS)


def fautes(doc):
    """Les fautes d'un document : [(motif, texte, page, où)] — une par ligne fautive."""
    from outils_notes.registre import masque
    out = []
    for p in doc.lecture:
        for ln in p["lignes"]:
            t = ln[4]
            if "." not in t:
                continue
            nb = [c for c in candidats(t) if not marque(t, c[0], c[1], c[2])]
            if nb:
                car = any(p["etiquettes"][i]["zone"] == "cartouche" for i in ln[5])
                motif = MOTIF_REFERENCE if all(reference(t, c[0], c[1]) for c in nb) else MOTIF_NOMBRE
                out.append((motif, masque(t) if car else t, p["n"], tuple(c[2] for c in nb)))
    return out


MOTIF_NOMBRE = "nombre écrit au point décimal"

# les cas de la règle elle-même (les gardes les rejouent) — (ligne, nombres fautifs attendus)
CAS = [
    ("γQ = 1.5 sur les charges variables", ["1.5"]),
    ("longueur L = 4.50m entre appuis", ["4.50"]),
    ("un engin de 2.5t", ["2.5"]),
    ("combinaison 6.10a, expression (6.10b)", []),
    ("EN 1993-1-8 § 6.2.4 et tableau 3.4", []),
    ("boulons M20 8.8 et 10.9", []),
    ("version v2.1 · 16.12.2026", []),
    ("CHS 48.3x2.5", ["48.3", "2.5"]),
]


def regle(t):
    """Les nombres fautifs d'une ligne (la règle seule, pour ses cas)."""
    return [c[2] for c in candidats(t) if not marque(t, c[0], c[1], c[2])]
MOTIF_REFERENCE = "référence écrite au point sans son marqueur"


def reference(t, i, j):
    """Le « chiffres.chiffres » a-t-il la FORME d'une référence (entre parenthèses : « (6.61) » ; suivi de son alinéa :
    « 6.1(1) », « 8.2(2) ») ? C'est une faute aussi — le marqueur (« expression », « § ») se met — mais pas un
    nombre : la garde les compte à part, le plan ne prévoit que les nombres (K4.1 à K4.7)."""
    avant = t[:i].rstrip()
    return (avant.endswith("(") and t[j:].lstrip().startswith(")")) or bool(re.match(r"\(\d", t[j:]))


CORRECTIONS = {"soudures": "K4.1", "plancher": "K4.2", "fondation_grue": "K4.3", "garde_corps": "K4.4", "saf": "K4.6"}


def correction(doc, motif, texte=""):
    """La correction du plan : une désignation de profilé écrite au point → K4.7 ; sinon selon le module de la note ;
    une référence sans son marqueur : « hors plan » (le plan ne la prévoit pas)."""
    if motif == MOTIF_REFERENCE:
        return "hors plan"
    if _DESIGNATION.search(texte):
        return "K4.7"
    from outils_notes import juge_dessins as JD
    return CORRECTIONS.get(JD.genre(doc), "hors plan")
