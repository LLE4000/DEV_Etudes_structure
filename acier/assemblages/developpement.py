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

… et, pour l'assemblage, ses ``Limite`` : « fy/γM0 = 355/1,00 = 355,0 N/mm² », par pièce et par usage — la forme
des notes du bureau : le coefficient partiel à deux décimales, la limite à une (``SubFixe``).

La règle qui garde tout : chaque « valeurs remplacées » (``colonnes(s)[1]``), ÉVALUÉE telle qu'elle est imprimée,
redonne le résultat du moteur (``s.res``) à l'arrondi d'affichage près — tests/test_note_a3_substitutions.py, sur le
cas par défaut, les exemples publiés et les cas gelés des quatre variantes. Le résultat d'une ligne est une grandeur
du moteur (``R``, ``c.Ed``, ``c.Rd``) ou, pour un intermédiaire que ``R`` ne garde pas, la grandeur que le type nomme
dans son ``developpement.py`` (même formule que le moteur, prouvée par la ligne qui l'emploie).

Un TAUX s'écrit comme l'écran du site l'affiche (décision du propriétaire du 10/12/2026 : une décimale, « le
formateur du site ») : ``taux_vu`` est la règle de ``api_web.assemblages.taux_c`` — un taux que le moteur déclare
vérifié ne passe pas 100 %, et l'arrondi ne quitte pas la bande de sa couleur (100,02 % NON OK s'écrit 100,1 %, jamais
« 100,0 % » qui se lirait admis ; 94,995 % s'écrit 94,9 %, pas 95,0 %).

Ces fichiers ne sont lus que par la note : l'écran garde ``formules.py`` (ses textes sont photographiés par la
référence gelée), et l'empreinte de calcul des modules du site n'en dépend pas."""
import math
import re
from dataclasses import dataclass, field, replace

from acier.formats import F, fixe
from acier.garde_corps import membres as ME
from acier.assemblages.poutre_poutre.doubles_cornieres.formules import Sub, fmt, litteral, numerique

__all__ = ["Sub", "SubFixe", "Taux", "Texte", "Directions", "Fin", "Developpement", "Limite", "valeur", "fin",
           "colonnes", "resultat_a3", "substitutions", "gamma_net", "developpements", "fmt", "taux_vu", "pct_vu"]

# au-delà, un taux s'écrit « > 999 % » (la valeur exacte n'apprend rien ; acier.formats.pct, api_web.commun)
PLAFOND = 9.99


@dataclass
class SubFixe(Sub):
    """Une substitution écrite à décimales FIXES, zéros gardés : chaque terme donné avec ses décimales
    (``(symbole, valeur, décimales)``) et le résultat à ``nd`` décimales — « fy/γM0 = 355/1,00 = 355,0 » (les limites)."""


@dataclass
class Taux(Sub):
    """Le taux d'une vérification (``nd`` = −1) : ``ok`` est le verdict du moteur (``c.ok``), que la règle de l'écran
    du site lit (``taux_vu``)."""
    ok: bool = True


def taux_vu(eta, ok=True, nd=1):
    """Le taux AFFICHÉ, en % arrondi à ``nd`` décimales — la règle de l'écran du site, copie NOMMÉE de
    ``api_web.assemblages.taux_c`` (``eta_vu`` puis ``taux`` : ``commun.pct``, plafonné à 999 %) ; la note ne lit pas
    l'écran (le paquet de la note et le moteur n'importent pas api_web) — tests/test_note_a3.py § 6 les lie, aux bords
    des bandes. Un taux déclaré vérifié (``ok``) ne passe pas 100 % ; l'arrondi (demi vers l'extérieur, ``fixe``) ne
    quitte pas la bande de la couleur (les seuils : ``membres.statut``). None : None."""
    if eta is None or not isinstance(eta, (int, float)) or math.isnan(eta):
        return None
    if ok and math.isfinite(eta) and eta > 1:
        eta = 1.0
    if not math.isfinite(eta) or eta > PLAFOND:
        eta = PLAFOND
    k = 10 ** nd
    v = float(fixe(eta * 100, nd))
    st = ME.statut(eta)
    if st == ME.NOK:
        v = max(v, 100 + 1 / k)
    elif st == ME.ATTENTION:
        v = min(max(v, 95.0), 100.0)
    else:
        v = min(v, 95 - 1 / k)
    return round(v, nd)


def pct_vu(eta, ok=True, nd=1):
    """Un taux écrit (« 35,4 % ») par la règle de l'écran du site (``taux_vu``) ; au-delà de l'échelle, « > 999 % » ;
    « — » s'il manque."""
    v = taux_vu(eta, ok, nd)
    if v is None:
        return "—"
    if not math.isfinite(eta) or eta > PLAFOND:
        return "> 999 %"
    return F(v, nd) + " %"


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
    résistance nulle n'a pas de division à écrire : le taux est alors celui que le moteur pose (∞, ou 0). Le taux
    garde le verdict du moteur (``Taux.ok``) pour s'écrire comme l'écran du site (``taux_vu``)."""
    un = "" if c.unit == "-" else c.unit
    nd = 3 if c.unit == "-" else None
    ok = bool(c.ok)
    eta = (Taux("η", "Ed/Rd", dict(Ed=(ed, c.Ed), Rd=(rd, c.Rd)), c.eta, "", -1, ok) if c.Rd > 0
           else Taux("η", None, {}, c.eta, "", -1, ok))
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
    qu'une ligne suivante reprend est celle-là, au chiffre près ; une ``SubFixe`` : ses ``nd`` décimales, zéros
    gardés (« 355,0 ») ; un taux : une décimale, par la règle de l'écran du site (``pct_vu``)."""
    if s.nd == -1:
        return pct_vu(s.res, getattr(s, "ok", True))
    if isinstance(s, SubFixe) and s.nd is not None:
        return F(s.res, s.nd) + (" " + s.unit if s.unit else "")
    return fmt(s.res) + (" " + s.unit if s.unit else "")


# un entier que rien n'imprime : la place d'un terme à décimales fixes, le temps que ``numerique`` écrive les autres
_REPERE = 7_340_000


def _numerique(s):
    """La forme numérique (``formules.numerique``) ; d'une ``SubFixe``, chaque terme à décimales données garde ses
    zéros (« 1,00 ») : il est posé par un entier repère, puis remplacé par son écriture (``F``)."""
    if not isinstance(s, SubFixe):
        return numerique(s)
    vals, ecrits = {}, {}
    for i, (k, v) in enumerate(s.vals.items()):
        if len(v) > 2 and v[2] is not None:
            vals[k] = (v[0], _REPERE + i)
            ecrits[str(_REPERE + i)] = F(v[1], v[2])
        else:
            vals[k] = v
    t = numerique(replace(s, vals=vals))
    for repere, ecrit in ecrits.items():
        t = t.replace(repere, ecrit)
    return t


def colonnes(s):
    """Les trois colonnes d'une ligne : (« Fv,Rd = αv·fub·A/γM2 », « = 0,6 × 800 × 245/1,25/10³ », « = 94,08 kN »).
    Une grandeur sans gabarit : (« βLf », "", « = 1 »). La colonne du milieu est ce que le test ÉVALUE. Un taux
    hors échelle n'est pas une égalité : « > 999 % », sans « = »."""
    r = resultat_a3(s)
    res = r if r.startswith(">") else "= " + r
    if not s.template:
        return s.nom, "", res
    lit = _sep(litteral(s))
    num = _sep(_numerique(s))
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
