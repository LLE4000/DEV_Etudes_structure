# -*- coding: utf-8 -*-
"""Les REGISTRES des gardes de classe des notes (lot DH, G1) : ``tests/donnees/registres/<garde>.json``.

Un registre est la liste des fautes CONNUES du 38a8e33 (document, motif, texte : voir plus bas) — de l'étape 3 du lot DH
pour les deux registres recréés —, chacune marquée de la correction du plan qui la retirera (K3.1, K1.2…) ou de la
question qui l'attend (« en attente de Q2 »).
Une garde rougit sur une faute ABSENTE du registre (une nouvelle) ET sur une entrée qui NE SE REPRODUIT PLUS (une
faute corrigée doit quitter le registre) : le registre ne peut que RÉTRÉCIR. Il est écrit la première fois par
``tests/outils_notes/ecrire_registres.py`` (hors suite) ; une suite ne l'écrit jamais.

Format : un tableau JSON trié, UNE entrée par ligne — {"document", "motif", "texte", "correction", "page", "genre",
"origine" [, "lu"]} ; « document », « motif » et « texte » CHIFFRES MASQUÉS identifient une faute (constat de relecture du
16/12/2026 : un nombre calculé qui change ne renomme plus une faute — c'est la PLACE qui est fautive, comme pour la garde
du point du moteur) ; la page et l'origine (la ligne de la suite qui a demandé la note) sont dites pour la retrouver.
Une même faute écrite deux fois dans un document compte deux fois.

LE « TEXTE » D'UNE FAUTE, selon la garde :
- la garde des COUPURES : les deux lignes de la coupure (« a ⏎ b ») ou le texte tronqué ; celle des DESSINS : la paire de
  textes ou le texte caché — ce sont les lignes et les textes eux-mêmes que ces gardes jugent ;
- les gardes du POINT DÉCIMAL et des notes SANS LES TAUX (lot DH, étape 3, P0 — décision D8 b du 17/12/2026) : le
  CONTEXTE de la faute dans le TEXTE ENTIER auquel elle appartient (``texte_entier`` : le texte d'un repli recollé, ou le
  texte posé d'un seul tenant), en mots, chiffres masqués (``regle_point.mots_autour``, le principe de la garde du point
  du moteur) — une entrée par NOMBRE ou VALEUR fautive ; « lu » dit ce contexte tel quel, pour la retrouver. Avant, ces
  deux gardes identifiaient une faute par le texte de sa LIGNE lue : un repli qui déplaçait un mot la renommait (nouvelle
  et disparue à la fois) sans qu'aucune faute ne change, et une ligne lue peut joindre deux colonnes. Leurs registres ont
  été RECRÉÉS par l'outil sur le corpus complet (retirés puis recréés : la seule recréation de l'étape).

LE REGISTRE NE GRANDIT PAS (constats de relecture des 16 et 18/12/2026) : chaque faute (genre, motif, texte chiffres
masqués) y figure au plus autant de fois qu'au PLUS BAS qu'elle a atteint dans les versions versées depuis la
(re)création du registre (lu par git, version par version, le même mécanisme que les gardes du moteur :
``tests/outils_gardes/registre.versions`` ; une entrée RETIRÉE ne se ré-inscrit pas) — et un registre n'est recréé que
par un commit nommé (``tests/outils_gardes/registre.RECREATIONS``). Le document n'entre pas dans cette comparaison : un
document RENOMMÉ (``ecrire_registres.py --suivre``) garde ses fautes ; une faute ajoutée à la main, elle, fait grandir
son compte.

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


_CHIFFRES = re.compile(r"\d+")


def sans_chiffres(t):
    """Le texte d'une faute, chaque suite de chiffres écrite « # » (« 174,3 ⏎ N/mm² » → « #,# ⏎ N/mm² »)."""
    return _CHIFFRES.sub("#", t)


def cle(e):
    return (e["document"], e["motif"], sans_chiffres(e["texte"]))


def cle_compte(e):
    """L'identité d'une faute pour « le registre ne grandit pas » : sans le document (un document renommé garde ses
    fautes)."""
    return (e.get("genre") or "", e["motif"], sans_chiffres(e["texte"]))


def grandit(nom, registre=None):
    """[(clé, compte d'aujourd'hui, le plus bas versé)] des fautes plus nombreuses dans le registre d'aujourd'hui que le
    PLUS BAS qu'elles ont atteint dans les versions versées depuis la (re)création du registre (constat de relecture du
    18/12/2026 : comparé à la seule création, une entrée retirée se ré-inscrivait sans un rouge) — et, clé « (re)création
    non nommée », chaque recréation qui n'est pas dans ``outils_gardes.registre.RECREATIONS`` ; None : l'histoire n'est
    pas lisible (pas versé, pas de git)."""
    from outils_gardes import registre as RGG
    rel = os.path.relpath(chemin(nom), os.path.dirname(os.path.dirname(ICI))).replace(os.sep, "/")
    vs = RGG.versions(rel)
    if not vs:
        return None
    try:
        bas = plus_bas([json.loads(t) for t in vs])
    except ValueError:
        return None
    a = collections.Counter(cle_compte(e) for e in (registre if registre is not None else charger(nom)))
    out = sorted((k, n, bas.get(k, 0)) for k, n in a.items() if n > bas.get(k, 0))
    return out + [(("(re)création non nommée", h[:12], ""), 1, 0) for h in RGG.creations_non_nommees(rel)]


def plus_bas(versions):
    """(une fonction pure) {clé de compte: le plus petit compte} sur des registres versés, du premier (la (re)création) au
    dernier : une clé absente d'une version y compte 0."""
    bas = None
    for reg in versions:
        c = collections.Counter(cle_compte(e) for e in reg)
        bas = dict(c) if bas is None else {k: min(v, c.get(k, 0)) for k, v in bas.items()}
    return bas or {}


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
    la faute reste identifiée (le même texte, chiffres masqués, donne la même empreinte : une date ou un indice qui
    change ne renomme pas la faute), le texte ne sort pas des suites."""
    return "« texte du cartouche » #" + hashlib.sha1(sans_chiffres(texte).encode("utf-8")).hexdigest()[:12]


def public(texte):
    """Le texte d'une faute tel qu'un registre l'écrit : sans montant (« [montant] € »)."""
    return _MONTANT.sub("[montant] €", texte)


def entrees(fautes):
    """Les fautes d'une garde ([(document, motif, texte, page, correction, genre, origine [, lu])]) en entrées de
    registre, triées ; « lu » (le contexte tel quel d'une faute identifiée par son contexte) n'est qu'une information pour
    la retrouver — il n'entre pas dans son identité."""
    out = []
    for f in fautes:
        d, m, t, p, c, g, o = f[:7]
        e = {"document": d, "motif": m, "texte": public(t), "correction": c, "page": p, "genre": g, "origine": o}
        if len(f) > 7:
            e["lu"] = public(f[7])
        out.append(e)
    out.sort(key=lambda e: (e["document"], e["motif"], e["texte"], e["page"] or 0, e.get("lu") or ""))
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
