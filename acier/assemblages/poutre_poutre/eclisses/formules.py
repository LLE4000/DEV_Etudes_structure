# -*- coding: utf-8 -*-
"""Formules et substitutions numériques des vérifications du joint par éclisses.

Le moteur (``verifs.py``) compose, pour chaque vérification, ses lignes « grandeur = formule = valeurs = résultat »
en DONNÉES SIMPLES (``R.subs``) ; ce fichier les rend en substitutions du kit de la famille
(``doubles_cornieres.formules`` : ``Sub``, ``rendre``, ``morceaux``, ``verifier``) et y ajoute la ligne du taux. Rien
n'est recalculé : ``verifier`` réévalue chaque gabarit avec les nombres tels qu'ils sont imprimés et retrouve le
résultat du moteur — un test le rejoue sur toutes les lignes de tous les cas."""
from acier.formats import F, pct
from ..doubles_cornieres import formules as KIT

Sub, rendre, morceaux, verifier = KIT.Sub, KIT.rendre, KIT.morceaux, KIT.verifier


def _sub(d):
    return Sub(nom=d["nom"], template=d["template"], vals={k: tuple(v) for k, v in d["vals"].items()}, res=d["res"],
               unit=d["unit"], nd=d["nd"])


def lignes(R, c):
    """Les lignes de substitutions de la vérification ``c`` (listes de ``Sub``), la ligne du taux en dernier."""
    L = [[_sub(d) for d in ligne] for ligne in R.subs.get(c.key, [])]
    if not c.active:
        return L
    if not (L and L[-1] and L[-1][-1].nom == "η"):
        L.append([Sub("η", "Ed/Rd", dict(Ed=("Ed", c.Ed, 3 if c.unit == "-" else 2), Rd=("Rd", c.Rd, 3 if c.unit == "-" else 2)),
                      c.eta, "", -1)])
    return L


def toutes(R):
    """Toutes les substitutions imprimées d'un calcul : [(clé de la vérification, Sub)]."""
    return [(c.key, s) for c in R.checks if c.active for ligne in lignes(R, c) for s in ligne]


def textes(R, c):
    """Les lignes imprimées de la vérification ``c`` (export texte) : la formule générale, le cas qui la gouverne, ses
    substitutions, puis « η = Ed / Rd = … »."""
    nd = 3 if c.unit == "-" else 2
    un = "" if c.unit == "-" else " " + c.unit
    out = [c.formula]
    if c.vals:
        out.append(c.vals)
    out += [" ; ".join(rendre(s) for s in ligne if s.nom != "η") for ligne in lignes(R, c)]
    out.append("η = " + F(c.Ed, nd) + un + " / " + F(c.Rd, nd) + un + " = " + pct(c.eta, 1) + (" ≤ 100 %" if c.ok else " > 100 %"))
    return [x for x in out if x]
