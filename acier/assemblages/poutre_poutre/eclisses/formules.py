# -*- coding: utf-8 -*-
"""Formules et substitutions numériques des vérifications du joint par éclisses.

Le moteur (``verifs.py``) compose, pour chaque vérification, ses lignes « grandeur = formule = valeurs = résultat »
en DONNÉES SIMPLES (``R.subs``) ; ce fichier les rend en substitutions du kit de la famille
(``doubles_cornieres.formules`` : ``Sub``, ``rendre``, ``morceaux``, ``verifier``) et y ajoute la ligne du taux. Rien
n'est recalculé : ``verifier`` réévalue chaque gabarit avec les nombres tels qu'ils sont imprimés et retrouve le
résultat du moteur — un test le rejoue sur toutes les lignes de tous les cas."""
from dataclasses import dataclass

from acier.formats import F, pct
from acier.assemblages import ed_saisi as ES
from ..doubles_cornieres import formules as KIT

Sub, verifier = KIT.Sub, KIT.verifier


@dataclass
class SubEcrite(Sub):
    """Une substitution dont le moteur écrit la forme LITTÉRALE (``lit`` : « J = Σx² + Σy² », « Inet = 2·tp·(hp³/12 −
    d0·Σy² − n·d0³/12) ») : une somme terme à terme dont le gabarit nommerait chaque terme « n·x² + n·y² », un même
    symbole pour deux nombres (NA4). L'écran l'imprime telle quelle, comme la note A3 — une source, ``verifs``."""
    lit: str = ""


def _sub(d):
    vals = {k: tuple(v) for k, v in d["vals"].items()}
    if d.get("lit"):
        return SubEcrite(nom=d["nom"], template=d["template"], vals=vals, res=d["res"], unit=d["unit"], nd=d["nd"],
                         lit=d["lit"])
    return Sub(nom=d["nom"], template=d["template"], vals=vals, res=d["res"], unit=d["unit"], nd=d["nd"])


def morceaux(s):
    """``KIT.morceaux``, la forme littérale écrite par le moteur à la place de celle du gabarit (``SubEcrite``)."""
    parts, res = KIT.morceaux(s)
    lit = getattr(s, "lit", "")
    if lit and len(parts) > 1 and parts[1] == KIT.litteral(s):
        parts[1] = lit
    return parts, res


def rendre(s):
    """« J = Σx² + Σy² = 6 × 30² + 4 × 65² = 22300 mm² » (``morceaux``)."""
    parts, res = morceaux(s)
    return " = ".join(parts + [res])


def lignes(R, c):
    """Les lignes de substitutions de la vérification ``c`` (listes de ``Sub``), la ligne du taux en dernier."""
    L = [[_sub(d) for d in ligne] for ligne in R.subs.get(c.key, [])]
    if not c.active:
        return L
    if not (L and L[-1] and L[-1][-1].nom == "η"):
        # (lot DH, étape 4, R10) l'Ed que le moteur nomme saisi s'écrit tel que saisi (``ES.decimales``)
        nd = 3 if c.unit == "-" else 2
        L.append([Sub("η", "Ed/Rd", dict(Ed=("Ed", c.Ed, ES.decimales(c, nd)), Rd=("Rd", c.Rd, nd)), c.eta, "", -1)])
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
    out.append("η = " + ES.ed(c, nd) + un + " / " + F(c.Rd, nd) + un + " = " + pct(c.eta, 1) + (" ≤ 100 %" if c.ok else " > 100 %"))
    return [x for x in out if x]
