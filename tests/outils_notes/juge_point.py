# -*- coding: utf-8 -*-
"""Le JUGE du point décimal dans les notes (lot DH, G1) — il LIT LE PDF RENDU (``lecture_pdf.lignes``) : la récidive de
PL-E14 (« γQ = 1.5 » du plancher, déclaré corrigé le 28/11/2026) venait d'un test qui vérifiait le convertisseur sur une
phrase recopiée, sans lire la note.

UNE SEULE RÈGLE DU POINT (lot DH, étape 2, 17/12/2026) : quels nombres d'une ligne sont des fautes, c'est la règle de
tests/outils_gardes/regle_point.py qui le dit — la même que celle de l'écran, du routeur et du moteur
(tests/test_point_decimal.py) : ses marqueurs (§, tableau, fig., annexe, expression, éq., une classe de boulon près de son
boulon, un produit nommé…), ses numéros d'expression NOMMÉS (« (6.61) » ; « valeur retenue (0.85) » est une faute), ses
renvois après une norme (« EN 1993-1-5, 6.1(1) », « EC2 8.2(2) »), une liste de renvois qui s'arrête au premier nombre
suivi d'une unité (« fig. 4.1 et 2.5 m »). Ses CAS (``regle_point.CAS``) sont rejoués par les DEUX gardes, ligne par
ligne, par la fonction même qui juge une note (``nombres``). Avant, ce juge avait ses propres marqueurs : deux règles
pour une seule information, qui divergeaient (une liste après « fig. » courait jusqu'à « 2.5 m », « (6.61) » était une
faute ici et un renvoi à l'écran).

Ce qui reste ICI est propre au PDF : la LIGNE lue (chaque ligne de chaque page, telle que l'œil la lit, en travers
comprise), le CARTOUCHE masqué (son texte ne sort jamais : ``registre.masque``), et la CLASSIFICATION des lignes
fautives : une ligne dont TOUTES les fautes ont la FORME d'une référence (``reference`` : « (6.61) » entre parenthèses,
« 6.1(1) » suivi de son alinéa) est « référence écrite au point sans son marqueur » (``MOTIF_REFERENCE``, « hors plan » :
le marqueur se met, « expression (6.61) », « § 6.1(1) ») ; toute autre, « nombre écrit au point décimal »
(``MOTIF_NOMBRE``, la correction K4.x de son module). Le motif fait partie de la clé d'une faute au registre : une ligne
encore fautive garde son motif (« 6.1(1)) » en tête de ligne, coupé de son « EN 1993-1-5, » par la fin de ligne)."""
import re

from outils_gardes import regle_point as RP

MOTIF_NOMBRE = "nombre écrit au point décimal"
MOTIF_REFERENCE = "référence écrite au point sans son marqueur"
_DESIGNATION = re.compile(r"\b(?:CHS|RHS|SHS|HD|HE|L|UPN|UPE|IPE|HEA|HEB|HEM|T|Ø)\s?\d+(?:[.,]\d+)?\s?[x×]", re.I)

# les cas de la règle : ceux de la règle UNIQUE (les deux gardes les rejouent)
CAS = RP.CAS


def nombres(t):
    """Les nombres FAUTIFS d'une ligne lue, par la règle unique : [(début des chiffres, fin, nombre)] — le début saute le
    signe (« (−1.50) » n'a pas la forme d'une référence)."""
    return [(i + (1 if n[:1] in "-−" else 0), j, n) for i, j, n, _c, s in RP.lus(t) if s == "faute"]


def regle(t):
    """Les nombres fautifs d'une ligne (pour les cas de la règle) — la fonction même qui juge une note."""
    return [n for _i, _j, n in nombres(t)]


def reference(t, i, j):
    """Le « chiffres.chiffres » ``t[i:j]`` a-t-il la FORME d'une référence (entre parenthèses : « (6.61) » ; suivi de son
    alinéa : « 6.1(1) », « 8.2(2) ») ? C'est une faute quand la règle ne l'excuse pas — le marqueur (« expression »,
    « § ») se met —, mais pas un nombre : la garde la compte à part, le plan ne prévoit que les nombres (K4.1 à K4.7)."""
    avant = t[:i].rstrip()
    return (avant.endswith("(") and t[j:].lstrip().startswith(")")) or bool(re.match(r"\(\d", t[j:]))


def fautes(doc):
    """Les fautes d'un document : [(motif, texte, page, nombres)] — une par ligne fautive."""
    from outils_notes.registre import masque
    out = []
    for p in doc.lecture:
        for ln in p["lignes"]:
            t = ln[4]
            if "." not in t:
                continue
            nb = nombres(t)
            if nb:
                car = any(p["etiquettes"][i]["zone"] == "cartouche" for i in ln[5])
                motif = MOTIF_REFERENCE if all(reference(t, i, j) for i, j, _n in nb) else MOTIF_NOMBRE
                out.append((motif, masque(t) if car else t, p["n"], tuple(n for _i, _j, n in nb)))
    return out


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
