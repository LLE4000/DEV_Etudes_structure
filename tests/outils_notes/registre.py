# -*- coding: utf-8 -*-
"""Les REGISTRES des gardes de classe des notes (lot DH, G1) : ``tests/donnees/registres/<garde>.json``.

Un registre est la liste des fautes CONNUES du 38a8e33 (document, motif, texte de la ligne ou du dessin fautif), chacune
marquée de la correction du plan qui la retirera (K3.1, K1.2…) ou de la question qui l'attend (« en attente de Q2 »).
Une garde rougit sur une faute ABSENTE du registre (une nouvelle) ET sur une entrée qui NE SE REPRODUIT PLUS (une
faute corrigée doit quitter le registre) : le registre ne peut que RÉTRÉCIR. Il est écrit la première fois par
``tests/outils_notes/ecrire_registres.py`` (hors suite) ; une suite ne l'écrit jamais.

Format : un tableau JSON trié, UNE entrée par ligne — {"document", "motif", "texte", "correction", "page"} ; seuls
« document », « motif » et « texte » identifient une faute (la page est dite pour la retrouver). Une même faute
écrite deux fois dans un document compte deux fois.

DÉPÔT PUBLIC : un registre ne recopie jamais le texte d'un cartouche — le juge le remplace par son empreinte
(``masque``) — ni un montant (``public`` : « [montant] € »)."""
import collections
import hashlib
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(os.path.dirname(ICI), "donnees", "registres")
GARDES = ("coupures_notes", "textes_dessins", "sans_taux_valeurs", "point_decimal_notes")


def chemin(nom):
    return os.path.join(DOSSIER, nom + ".json")


def cle(e):
    return (e["document"], e["motif"], e["texte"])


def charger(nom):
    """Les entrées du registre ``nom`` ; [] s'il n'existe pas."""
    p = chemin(nom)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


_MONTANT = re.compile(r"(?:\d[\d\u00a0\u202f .,]*\d|\d)\s?(?:€|EUR\b)")


def masque(texte):
    """Le texte d'un CARTOUCHE (nom, chantier, objet…) ne se recopie pas dans un registre : son empreinte le remplace —
    la faute reste identifiée (le même texte donne la même empreinte), le texte ne sort pas des suites."""
    return "« texte du cartouche » #" + hashlib.sha1(texte.encode("utf-8")).hexdigest()[:12]


def public(texte):
    """Le texte d'une faute tel qu'un registre l'écrit : sans montant (« [montant] € »)."""
    return _MONTANT.sub("[montant] €", texte)


def entrees(fautes):
    """Les fautes d'une garde ([(document, motif, texte, page, correction)]) en entrées de registre, triées."""
    out = [{"document": d, "motif": m, "texte": public(t), "correction": c, "page": p} for d, m, t, p, c in fautes]
    out.sort(key=lambda e: (e["document"], e["motif"], e["texte"], e["page"] or 0))
    return out


def ecrire(nom, liste):
    """Écrit le registre (l'outil hors suite seulement) : un tableau JSON, une entrée par ligne, trié."""
    os.makedirs(DOSSIER, exist_ok=True)
    lignes = [json.dumps(e, ensure_ascii=False, sort_keys=False) for e in liste]
    with open(chemin(nom), "w", encoding="utf-8") as fh:
        fh.write("[\n" + ",\n".join(lignes) + ("\n" if lignes else "") + "]\n")


def comparer(actuelles, registre):
    """(nouvelles, disparues) : les fautes absentes du registre, et les entrées du registre qui ne se reproduisent plus
    (en multiensemble)."""
    a = collections.Counter(cle(e) for e in actuelles)
    r = collections.Counter(cle(e) for e in registre)
    nouvelles = sorted((a - r).elements())
    disparues = sorted((r - a).elements())
    return nouvelles, disparues


def comptes(liste, champ):
    return collections.Counter(e[champ] for e in liste)
