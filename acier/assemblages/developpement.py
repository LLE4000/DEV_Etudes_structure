# -*- coding: utf-8 -*-
"""Le DÉVELOPPEMENT d'une vérification d'assemblage, tel que la note A3 l'imprime — écrit par le MOTEUR de chaque type
(``<type>/developpement.py``), jamais par la note.

Pour chaque vérification active, le type écrit un ``Developpement`` :

- ``ou`` : la ligne « où / quoi » — la pièce, l'endroit, l'effort qui la charge ;
- ``lignes`` : les lignes de calcul dans l'ordre d'impression. Une ligne est une SUBSTITUTION (``Sub``, le kit des
  doubles cornières : « symbole = formule » | « = valeurs remplacées » | « = résultat unité », voir ``colonnes``),
  un ``Texte`` (une donnée ou un critère sans calcul) ou le petit tableau ``Directions`` des deux directions ;
- ``fin`` : la dernière ligne nette — le sollicitant et le résistant, nommés, et le taux (que la note tait « sans
  taux »).

… et, pour l'assemblage, ses ``Limite`` : « fy/γM0 = 355/1 = 355,0 N/mm² », par pièce et par usage.

La règle qui garde tout : chaque « valeurs remplacées » (``colonnes(s)[1]``), ÉVALUÉE telle qu'elle est imprimée,
redonne le résultat du moteur (``s.res``) à l'arrondi d'affichage près — tests/test_note_a3_substitutions.py, sur le
cas par défaut, les exemples publiés et les cas gelés des quatre variantes. Le résultat d'une ligne est une grandeur
du moteur (``R``, ``c.Ed``, ``c.Rd``) ou, pour un intermédiaire que ``R`` ne garde pas, la grandeur que le type nomme
dans son ``developpement.py`` (même formule que le moteur, prouvée par la ligne qui l'emploie).

Ces fichiers ne sont lus que par la note : l'écran garde ``formules.py`` (ses textes sont photographiés par la
référence gelée), et l'empreinte de calcul des modules du site n'en dépend pas."""
import re
from dataclasses import dataclass, field

from acier.formats import pct
from acier.assemblages.poutre_poutre.doubles_cornieres.formules import Sub, fmt, litteral, numerique

__all__ = ["Sub", "Texte", "Directions", "Fin", "Developpement", "Limite", "valeur", "fin", "colonnes", "resultat_a3",
           "substitutions", "gamma_net", "developpements", "fmt"]


@dataclass
class Texte:
    """Une ligne sans calcul : une donnée composée (« boulon le plus sollicité : rangée 1, file 1 »), un critère
    (« xN = 30 mm < 2d = 40 mm : grugeage court »)."""
    texte: str


@dataclass
class Directions:
    """Le petit tableau des deux directions (pression diamétrale) : ``titres`` (« vertical », « horizontal ») ;
    ``lignes`` : ``[(symbole, Sub de la 1re direction, Sub de la 2e), …]`` — chaque case est une substitution."""
    titres: tuple
    lignes: list = field(default_factory=list)


@dataclass
class Fin:
    """La dernière ligne : ``quoi`` (« boulon le plus sollicité »), le sollicitant ``ed`` et le résistant ``rd``
    (des grandeurs nommées : ``c.Ed`` et ``c.Rd``), le taux ``eta`` (« η = Ed/Rd », un pourcentage)."""
    quoi: str
    ed: Sub
    rd: Sub
    eta: Sub


@dataclass
class Developpement:
    cle: str
    ou: str
    lignes: list
    fin: Fin


@dataclass
class Limite:
    """Une limite de la tête de la note : ``piece`` (« Plat d'âme S355, t = 10 mm »), ``usage`` (« flexion,
    traction »), ``sub`` (« fy/γM0 = 355/1 = 355,0 N/mm² »)."""
    piece: str
    usage: str
    sub: Sub


def valeur(nom, res, unit="", nd=None):
    """Une grandeur nommée, sans gabarit (« βLf = 1 », « a = 6 mm »)."""
    return Sub(nom, None, {}, res, unit, nd)


def fin(c, quoi, ed, rd):
    """La dernière ligne d'une vérification : ``ed`` et ``rd`` sont les symboles de ``c.Ed`` et ``c.Rd``. Une
    résistance nulle n'a pas de division à écrire : le taux est alors celui que le moteur pose (∞, ou 0)."""
    un = "" if c.unit == "-" else c.unit
    nd = 3 if c.unit == "-" else None
    eta = (Sub("η", "Ed/Rd", dict(Ed=(ed, c.Ed), Rd=(rd, c.Rd)), c.eta, "", -1) if c.Rd > 0
           else valeur("η", c.eta, "", -1))
    return Fin(quoi, valeur(ed, c.Ed, un, nd), valeur(rd, c.Rd, un, nd), eta)


def gamma_net(u):
    """Le symbole du coefficient des sections nettes : « γM2 » quand il vaut γM2 (cas courant), « γM2,net » sinon
    (exemple britannique : 1,1 pour les sections nettes, 1,25 pour les boulons)."""
    return ("γM2" if abs(u.g_M2n - u.g_M2) < 1e-12 else "γM2,net", u.g_M2n)


_SEPARATEUR = re.compile(r",\s+")


def _sep(t):
    """Dans un min() ou un max(), les arguments séparés par « ; » : la virgule décimale ne s'y confond plus."""
    return _SEPARATEUR.sub(" ; ", t)


def resultat_a3(s):
    """Le résultat d'une ligne, imprimé comme un terme (quatre chiffres significatifs, ``formules.fmt``) : la valeur
    qu'une ligne suivante reprend est celle-là, au chiffre près ; un taux : une décimale (``pct``)."""
    if s.nd == -1:
        return pct(s.res, 1)
    return fmt(s.res) + (" " + s.unit if s.unit else "")


def colonnes(s):
    """Les trois colonnes d'une ligne : (« Fv,Rd = αv·fub·A/γM2 », « = 0,6 × 800 × 245/1,25/10³ », « = 94,08 kN »).
    Une grandeur sans gabarit : (« βLf », "", « = 1 »). La colonne du milieu est ce que le test ÉVALUE."""
    res = "= " + resultat_a3(s)
    if not s.template:
        return s.nom, "", res
    lit = _sep(litteral(s))
    num = _sep(numerique(s))
    gauche = s.nom if lit == s.nom else s.nom + " = " + lit
    milieu = "" if (num == lit or num == fmt(s.res)) else "= " + num
    return gauche, milieu, res


def substitutions(dev):
    """Toutes les substitutions d'un développement : ses lignes, les cases de ses tableaux, sa dernière ligne."""
    for x in dev.lignes:
        if isinstance(x, Sub):
            yield x
        elif isinstance(x, Directions):
            for _sym, a, b in x.lignes:
                yield a
                yield b
    yield dev.fin.ed
    yield dev.fin.rd
    yield dev.fin.eta


def developpements(R, developpement):
    """``[(vérification, Developpement), …]`` des vérifications actives, dans l'ordre du moteur."""
    return [(c, developpement(R, c)) for c in R.checks if c.active]
