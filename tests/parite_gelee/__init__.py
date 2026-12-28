# -*- coding: utf-8 -*-
"""LA PARITÉ GELÉE : ce que le site calculait le jour où les écrans Streamlit ont été retirés.

Jusqu'au 27/12/2026, des suites de PARITÉ comparaient, cas par cas, ce que calcule le site à ce que calculait l'écran
Streamlit du même module (la référence d'origine du bureau). Les écrans sont retirés (migration vers le seul site,
étape 3) : la comparaison ne peut plus se rejouer. Ce qu'elle prouvait est gardé ainsi :

- au commit ``COMMIT`` — le DERNIER qui porte les écrans — toutes les suites de parité sont vertes : sur chacun de leurs
  cas, le site donne ce que donne l'écran (``docs/site/mesures/2026-12-27_retrait_streamlit.md``) ;
- l'EMPREINTE de ce que le site donne sur ces mêmes cas a été prise sur ce code (``tests/parite_gelee/<suite>.json``) ;
- chaque suite compare désormais le site à cette empreinte. Un écart veut dire : sur ce cas, le site ne donne plus ce
  que donnait Streamlit.

Une empreinte est un SHA-256 (16 caractères) de l'objet écrit de façon canonique : les flottants au BIT près
(``float.hex``), les clés triées. Elle ne dit pas ce qui a changé, seulement que quelque chose a changé ; pour le voir,
``GEL_VOIR=<clé>`` écrit l'objet d'une clé (à comparer à celui d'un arbre d'avant, ``git worktree add … COMMIT``).

Le gel ne se refait pas : sa référence n'existe plus. Un changement VOULU du calcul se porte ainsi, cas par cas :
``GEL_PARITE=regeler GEL_RAISON="…" python3 tests/test_<suite>.py`` remplace les seules empreintes qui diffèrent et
écrit dans le fichier (``revisions``) la raison, la date, les clés touchées et l'empreinte qu'avait chacune AVANT — la
revue les lit, et le gel du premier jour se retrouve toujours en défaisant les révisions (``origine``).

À côté des gels, le dossier porte des RELEVÉS : ce que les écrans affichaient ou écrivaient et que le site ne recalcule
pas (leurs saisies, leurs fichiers, leurs phrases), copié sur eux une dernière fois. Chaque relevé dit ``quoi``, à quel
``commit`` et quel jour (``releve``).

Ce fichier n'est pas une suite (pas de « test_ » devant son nom) ; ``tests/test_parite_gelee.py`` le garde : il tient le
SCEAU de chaque gel du premier jour et de chaque relevé — un fichier refait ou retouché sans révision écrite le rougit.
"""
import hashlib
import json
import numbers
import os
import time

DOSSIER = os.path.dirname(os.path.abspath(__file__))
COMMIT = "a5c3cf62"      # le dernier commit qui porte les écrans Streamlit : la parité y est verte
LONGUEUR = 16            # caractères gardés du SHA-256


def canonique(x):
    """``x`` en valeurs JSON, sans ambiguïté : un flottant par son écriture hexadécimale (au bit près ; numpy compris, non
    finis compris), un entier tel quel, un dictionnaire par ses clés en texte, une liste ou un tuple en liste, un
    ensemble trié. Tout autre type est REFUSÉ : ce qu'on fige se choisit."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Real):
        x = float(x)
        return "f:" + (x.hex() if x == x and abs(x) != float("inf") else repr(x))
    if isinstance(x, dict):
        d = {str(k): canonique(v) for k, v in x.items()}
        if len(d) != len(x):
            raise TypeError("gel : deux clés du dictionnaire s'écrivent pareil")
        return d
    if isinstance(x, (list, tuple)):
        return [canonique(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((canonique(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False))
    raise TypeError(f"gel : un objet de type {type(x).__name__} ne se fige pas (passer ses valeurs)")


def ecrit(x):
    """L'écriture canonique de ``x`` (le texte dont on prend l'empreinte)."""
    return json.dumps(canonique(x), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def empreinte(x):
    return hashlib.sha256(ecrit(x).encode("utf-8")).hexdigest()[:LONGUEUR]


class Gel:
    """Le gel d'une suite : ``tenir(cle, objet)`` dit si l'objet a l'empreinte gelée sous ``cle`` (et note la clé comme
    jouée) ; ``egal`` compare sans noter (les mutations) ; ``bilan()`` rend (jouées, écarts, gelées non rejouées)."""

    def __init__(self, nom):
        self.nom = nom
        self.chemin = os.path.join(DOSSIER, nom + ".json")
        self.mode = os.environ.get("GEL_PARITE", "")                 # « geler », « regeler » ou rien
        self.voir = os.environ.get("GEL_VOIR", "")
        if self.mode not in ("", "geler", "regeler"):
            raise ValueError(f"GEL_PARITE={self.mode!r} : « geler » ou « regeler »")
        self.fichier = None
        if os.path.exists(self.chemin):
            with open(self.chemin, encoding="utf-8") as fh:
                self.fichier = json.load(fh)
        if self.mode == "geler" and self.fichier is not None:
            raise ValueError(f"{self.chemin} existe : un gel ne se refait pas (GEL_PARITE=regeler, avec GEL_RAISON)")
        if self.mode != "geler" and self.fichier is None:
            raise FileNotFoundError(f"{self.chemin} : le gel de la suite manque")
        if self.mode == "regeler" and not os.environ.get("GEL_RAISON", "").strip():
            raise ValueError("GEL_PARITE=regeler demande GEL_RAISON=« pourquoi le calcul change »")
        self.gele = dict(self.fichier["cas"]) if self.fichier else {}
        self.joues, self.ecarts = {}, []

    def egal(self, cle, objet):
        """L'objet a-t-il l'empreinte gelée sous ``cle`` ? (sans rien noter : une mutation rejoue des clés déjà jouées ;
        pendant qu'on gèle, la référence est l'empreinte que ce passage vient de prendre)"""
        return (self.joues if self.mode else self.gele).get(cle) == empreinte(objet)

    def tenir(self, cle, objet):
        if cle in self.joues:
            raise ValueError(f"gel « {self.nom} » : la clé {cle!r} est jouée deux fois")
        e = self.joues[cle] = empreinte(objet)
        if self.voir and self.voir == cle:
            print(f"GEL_VOIR {cle} : {ecrit(objet)}")
        if self.mode:
            return True
        if self.gele.get(cle) != e:
            self.ecarts.append(cle)
            return False
        return True

    def bilan(self):
        """(nombre de clés jouées, clés en écart, clés gelées que la suite n'a PAS rejouées). En mode « geler » ou
        « regeler », écrit le fichier."""
        manquantes = sorted(set(self.gele) - set(self.joues))
        if self.mode == "geler":
            self._ecrire({"suite": self.nom, "commit": COMMIT, "quand": time.strftime("%d/%m/%Y"),
                          "quoi": "empreintes de ce que le site donne sur les cas de la parité avec Streamlit",
                          "cas": dict(sorted(self.joues.items())), "revisions": []})
        elif self.mode == "regeler":
            changees = sorted(k for k, e in self.joues.items() if self.gele.get(k) != e)
            if changees or manquantes:
                f = dict(self.fichier, cas=dict(sorted(self.joues.items())))
                # « avant » : l'empreinte qu'avait chaque clé touchée (None : la clé est neuve) — de quoi défaire la révision
                f["revisions"] = list(self.fichier.get("revisions") or []) + [
                    {"quand": time.strftime("%d/%m/%Y"), "raison": os.environ["GEL_RAISON"].strip(),
                     "cles": changees + [f"(retirée) {k}" for k in manquantes],
                     "avant": {k: self.gele.get(k) for k in changees + manquantes}}]
                self._ecrire(f)
            manquantes = []
        return len(self.joues), list(self.ecarts), manquantes

    def _ecrire(self, f):
        with open(self.chemin, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(f, fh, ensure_ascii=False, indent=0, sort_keys=False)
            fh.write("\n")


def origine(fichier):
    """Les empreintes du PREMIER jour d'un gel (le contenu de son fichier) : celles d'aujourd'hui, les révisions défaites
    de la dernière à la première."""
    cas = dict(fichier["cas"])
    for revision in reversed(fichier.get("revisions") or []):
        for cle, e in revision["avant"].items():
            if e is None:
                cas.pop(cle, None)
            else:
                cas[cle] = e
    return cas


def conclure(chk, gel, minimum):
    """Le contrôle de fin d'une suite : au moins ``minimum`` empreintes jouées, aucune en écart, aucune du gel oubliée."""
    n, ecarts, manquantes = gel.bilan()
    chk(f"parité gelée ({gel.nom}) : {n} empreintes du site sont celles du jour du retrait de Streamlit (commit {COMMIT}) — "
        f"aucune en écart, aucune du gel laissée de côté", n >= minimum and not ecarts and not manquantes,
        f"{n} jouées (minimum {minimum}) ; écarts : {ecarts[:5]} ; non rejouées : {manquantes[:5]}")
