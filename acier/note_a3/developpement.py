# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le CONTRAT du DÉVELOPPEMENT d'une vérification, tel que la note A3 l'imprime :
écrit par le MOTEUR de chaque module client (le ``developpement.py`` du type), jamais par la note.

Pour chaque vérification active, le client écrit un ``Developpement`` :

- ``ou`` : la ligne « où / quoi » — la pièce, l'endroit, l'effort qui la charge ;
- ``lignes`` : les lignes de calcul dans l'ordre d'impression. Une ligne est une SUBSTITUTION (``Sub``, le moteur des
  substitutions ``acier/substitution.py`` : « symbole = formule » | « = valeurs remplacées » | « = résultat unité »,
  voir ``colonnes``), un ``Texte`` (une donnée ou un critère sans calcul) ou le petit tableau ``Directions`` des deux
  directions ;
- ``fin`` : la dernière ligne nette — le sollicitant et le résistant, nommés, et le taux (que la note tait « sans
  taux »).

… et ses ``Limite`` : « fy/γM0 = 355/1,00 = 355,0 N/mm² », par pièce et par usage — la forme des notes du bureau :
le coefficient partiel à deux décimales, la limite à une (``SubFixe``). Elles font le chapitre 1 de la note (décision
du 12/12/2026).

La règle qui garde tout : chaque « valeurs remplacées » (``colonnes(s)[1]``), ÉVALUÉE telle qu'elle est imprimée,
redonne le résultat du moteur (``s.res``) à l'arrondi d'affichage près — l'évaluateur indépendant des tests
(``tests/note_a3_evaluateur.py``), que chaque client rejoue sur ses cas (assemblages :
tests/test_note_a3_substitutions.py). Le résultat d'une ligne est une grandeur du moteur ou, pour un intermédiaire que
le moteur ne garde pas, la grandeur que le client nomme dans son ``developpement.py`` (même formule que le moteur,
prouvée par la ligne qui l'emploie) — une COPIE NOMMÉE, listée par le client.

Un taux s'écrit par la règle de l'écran du site (``acier/note_a3/taux.py``). Ces fichiers ne sont lus que par les
notes : l'écran garde ses propres textes, et l'empreinte de calcul des modules du site n'en dépend pas.

LA NOTE SANS LES TAUX D'UNE INTERACTION (lot DH, étape 3, K2.5 — décision du bureau du 16/12/2026, la réponse 3 du
propriétaire : « Somme sans sa valeur » ; « efforts et résistances écrits, sans calculer le rapport : 12,3/(1,4 × 45,2)
+ 8,1/37,6 ≤ 1 : OK »). Une interaction s'écrit avec des RAPPORTS (Ed/Rd, des taux sans « % ») : la note sans les taux
ne doit en écrire aucun en valeur. Le contrat permet au client de les MARQUER — c'est OPTIONNEL : un client qui ne marque
rien écrit ses deux notes exactement comme avant (les assemblages, la cornière, les soudures l'adopteront à leur tour) :

- ``SubRapport`` : la ligne d'un RAPPORT (n = NEd/Npl,Rd, npl, η1, η2) — la note sans les taux l'écrit SANS SA VALEUR
  (formule et substitution restent ; ``sans`` : un rapport qui en reprend d'autres, ses termes en quotient) ;
- ``SubReprise`` : une formule qui REPREND un rapport (MN,y,Rd reprend n ; Cyy, Czy reprennent npl) — la note sans les
  taux écrit ``sans`` : la même ligne, le rapport écrit en QUOTIENT à la place de sa valeur (``sans_taux.en_quotient``) ;
- ``SubSomme`` : la SOMME d'une interaction (« Σ = … », « η2 + 0,8·η1 ») — sans les taux, sa troisième colonne est la
  relation à sa limite, celle du MOTEUR (« ≤ 1 », « > 1 »), jamais sa valeur ; ``sans`` : ses termes qui sont des
  rapports, en quotient ; ``seulement_sans`` : une somme que la note avec les taux n'écrit pas (celle de (7.2), dont le
  taux est la dernière ligne) ;
- ``Interaction`` (``Developpement.interaction``) : la somme, sa limite et la comparaison du moteur — la dernière ligne
  sans les taux (« Σ ≤ 1 : OK ») et les colonnes Ed et Rd du récapitulatif (« Σ », « 1 ») ;
- ``Texte.sans`` : le texte d'une ligne dans la note sans les taux quand il diffère (un renvoi qui reprend un rapport,
  écrit en quotient) ; vide, la ligne n'y est pas écrite (un message d'information du moteur qui dit un rapport).
Ce qui s'écrit à la place du rapport : ``acier/note_a3/sans_taux.py`` ; la composition : ``composer.py``. La note AVEC
les taux ne change pas d'un caractère : chaque ligne marquée y est la ligne d'avant."""
import math
import re
from dataclasses import dataclass, field, replace
from typing import Optional

from acier import ecriture as EC
from acier.formats import F
from acier.substitution import Sub, fmt, litteral, numerique
from acier.note_a3.taux import pct_vu

__all__ = ["Sub", "SubFixe", "SubSaisie", "SubLit", "SubRapport", "SubReprise", "SubSomme", "Interaction", "Taux", "Texte",
           "Directions", "Fin", "Developpement", "Limite", "valeur", "saisie", "decimales_saisie", "fin", "renvoi", "colonnes", "resultat_a3",
           "unite", "substitutions", "developpements", "fmt"]


@dataclass
class SubFixe(Sub):
    """Une substitution écrite à décimales FIXES, zéros gardés : chaque terme donné avec ses décimales
    (``(symbole, valeur, décimales)``) et le résultat à ``nd`` décimales — « fy/γM0 = 355/1,00 = 355,0 » (les limites)."""


@dataclass
class SubSaisie(Sub):
    """(lot DH, étape 4, R10) Une grandeur SAISIE, sans gabarit, écrite TELLE QUE SAISIE : avec les décimales de la saisie
    (l'écrivain « comme saisi » du moteur, ``acier.ecriture.decimales`` : au moins ``nd``, trois au plus), à la manière de
    la note — zéros inutiles ôtés et sans milliers, comme tout nombre de la note et comme la résistance de sa ligne
    (« 1835 ») : l'Ed d'une ligne « Ed ≤ Rd » que le moteur nomme saisi (« NEd = 420,125 kN », « 28,125 kNm », « 290 kN » ;
    quatre chiffres significatifs écrivaient « 420,1 », « 28,13 » sous « N = 420,125 kN » de la page 2). La case Ed du
    récapitulatif la lit aussi (``resultat_a3``), et la ligne du taux qui la reprend l'écrit à l'identique (« η =
    420,125/1835 » : un symbole s'imprime partout comme sur sa ligne, tests/note_a3_evaluateur.py)."""


@dataclass
class SubLit(Sub):
    """Une substitution dont la forme LITTÉRALE est écrite par le moteur (``lit``) quand le gabarit ne la dit pas : une
    somme terme à terme, « J = Σx² + Σy² » | « = 6 × 45² + 4 × 60² » (le gabarit nomme chaque terme : « n·x² + n·y² »).
    La colonne du milieu reste la forme numérique du gabarit, celle que l'évaluateur des tests évalue."""
    lit: str = ""


@dataclass
class SubRapport(SubLit):
    """(K2.5) La ligne d'un RAPPORT Ed/Rd (« n = NEd/Npl,Rd = 400/1835 », « η2 = FEd/FRd ») : son résultat est un taux sans
    « % ». Avec les taux, une ligne ordinaire ; sans les taux, sa formule et sa substitution, SANS sa valeur.
    ``sans`` (lot DH, étape 4, K2.5 des assemblages) : un rapport qui en REPREND d'autres — un max de rapports, « βN =
    max(ηcône ; ηarr.) » — s'écrit, sans les taux, max des QUOTIENTS (« = max(48,2/85,6 ; 48,2/120,4) »,
    ``sans_taux.en_quotient``), jamais max de leurs valeurs."""
    sans: Optional[Sub] = None


@dataclass
class SubReprise(SubLit):
    """(K2.5) Une formule qui REPREND un rapport (« MN,y,Rd = Mpl,y,Rd·(1 − n)/(1 − 0,5·a) ») : avec les taux, la ligne
    telle quelle ; sans les taux, ``sans`` — la même, le rapport écrit en quotient à la place de sa valeur (« = 151 ×
    (1 − 400/1835)/(1 − 0,5 × 0,2316) »), son résultat inchangé (``sans_taux.en_quotient``)."""
    sans: Optional[Sub] = None


@dataclass
class SubSomme(SubLit):
    """(K2.5) La SOMME d'une interaction, comparée à sa limite (``Developpement.interaction``) : avec les taux, la ligne
    telle quelle (« Σ = … = 0,6938 ») ; sans les taux, sa troisième colonne est la relation du moteur et la limite
    (« ≤ 1 ») — ``sans`` : la ligne, ses termes qui sont des rapports écrits en quotient ; ``seulement_sans`` : une somme
    que la note avec les taux n'écrit pas (celle de (7.2) : son taux, « η = (η2 + 0,8·η1)/1,4 », est la dernière ligne)."""
    sans: Optional[Sub] = None
    seulement_sans: bool = False


@dataclass
class Interaction:
    """(K2.5) Ce qu'une interaction écrit à la place de sa valeur dans la note SANS les taux : ``somme`` (son nom, tel que
    la note l'écrit : « Σ », « η2 + 0,8·η1 »), ``limite`` (écrite : « 1 », « 1,4 ») et ``tient`` — la comparaison du
    MOTEUR, Ed ≤ Rd (jamais une réévaluation de la substitution imprimée : une somme de 1,0003 peut s'y relire 0,9998).
    La dernière ligne : « Σ ≤ 1 : OK » ; le récapitulatif : « Σ » et « 1 »."""
    somme: str
    limite: str
    tient: bool


@dataclass
class Taux(Sub):
    """Le taux d'une vérification (``nd`` = −1) : ``ok`` est le verdict du moteur (``c.ok``), que la règle de l'écran
    du site lit (``taux_vu``)."""
    ok: bool = True


@dataclass
class Texte:
    """Une ligne sans calcul : une donnée composée (« boulon le plus sollicité : rangée 1, file 1 »), un critère
    (« xN = 30 mm < 2d = 40 mm : grugeage court »). ``sans`` (K2.5) : son texte dans la note SANS les taux quand il diffère
    (un renvoi qui reprend un rapport, écrit en quotient) ; "" : la ligne n'y est pas écrite (un message d'information
    du moteur qui dit un rapport) ; None : le même texte."""
    texte: str
    sans: Optional[str] = None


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
    interaction: Optional[Interaction] = None       # (K2.5) une interaction : sa note SANS les taux (voir l'en-tête)


@dataclass
class Limite:
    """Une limite du chapitre 1 de la note (« Limites ») : ``piece`` (« Plat d'âme S355, t = 10 mm »), ``usage`` (« flexion,
    traction »), ``sub`` (« fy/γM0 = 355/1 = 355,0 N/mm² »)."""
    piece: str
    usage: str
    sub: Sub


def renvoi(cle):
    """Un RENVOI au chapitre de la vérification ``cle`` (« … (§ 4) ») : la composition le numérote
    (``composer.renvoyer``) ; écrit par titre, il désignait plusieurs chapitres (relecture NA3 du 13/12/2026)."""
    return "§⟨" + cle + "⟩"


def valeur(nom, res, unit="", nd=None):
    """Une grandeur nommée, sans gabarit (« βLf = 1 », « a = 6 mm »)."""
    return Sub(nom, None, {}, res, unit, nd)


def saisie(nom, res, unit="", nd=0):
    """(R10) Une grandeur SAISIE, sans gabarit, écrite telle que saisie (``SubSaisie``) : « NEd = 420,125 kN »."""
    return SubSaisie(nom, None, {}, res, unit, nd)


def decimales_saisie(s):
    """(R10) Les décimales qu'une ``SubSaisie`` écrit (``acier.ecriture.decimales``) : celles qu'un terme qui la reprend
    porte (``(symbole, valeur, décimales)``), pour s'imprimer à l'identique."""
    return EC.decimales(s.res, s.nd or 0, 3)


def fin(c, quoi, ed, rd):
    """La dernière ligne d'une vérification ``c`` du moteur (ce qu'elle porte : ``Ed``, ``Rd``, ``eta``, ``ok``,
    ``unit``) : ``ed`` et ``rd`` sont les symboles de ``c.Ed`` et ``c.Rd``. Une
    résistance nulle, ou un sollicitant infini (aucune épaisseur ne suffit), n'a pas de division à écrire : le taux est
    alors celui que le moteur pose (∞, ou 0). Le taux garde le verdict du moteur (``Taux.ok``) pour s'écrire comme
    l'écran du site (``taux_vu``)."""
    un = "" if c.unit == "-" else c.unit
    nd = 3 if c.unit == "-" else None
    ok = bool(c.ok)
    eta = (Taux("η", "Ed/Rd", dict(Ed=(ed, c.Ed), Rd=(rd, c.Rd)), c.eta, "", -1, ok) if c.Rd > 0 and math.isfinite(c.Ed)
           else Taux("η", None, {}, c.eta, "", -1, ok))
    f = Fin(quoi, valeur(ed, c.Ed, un, nd), valeur(rd, c.Rd, un, nd), eta)
    # (lot DH, étape 4, R10) une vérification dont le moteur NOMME l'Ed saisi (``ed_saisi`` : les assemblages,
    # ``acier/assemblages/ed_saisi.py``) l'écrit tel que saisi
    return ed_tel_que_saisi(f, c.Ed) if getattr(c, "ed_saisi", False) else f


def ed_tel_que_saisi(f, ed):
    """(R10) La dernière ligne ``f`` dont l'Ed ``ed`` est une SAISIE que le moteur nomme : l'Ed s'écrit tel que saisi
    (``SubSaisie`` : « NEd = 420,125 kN » en fin de chapitre et dans la case Ed du récapitulatif ; quatre chiffres
    significatifs écrivaient « 420,1 ») ; la ligne du taux qui le reprend l'écrit à l'identique (« η = 420,125/1835 » : un
    symbole s'imprime partout comme sur sa ligne — la garde de cohérence des notes A3, tests/note_a3_evaluateur.py,
    refusait « P = 290 » dans η sous « 290,0 »). L'écriture UNIQUE des clients du gabarit (le choix de profilé, les
    assemblages)."""
    e = saisie(f.ed.nom, ed, f.ed.unit)
    eta = f.eta
    if "Ed" in (eta.vals or {}):
        eta = replace(eta, vals=dict(eta.vals, Ed=(eta.vals["Ed"][0], eta.vals["Ed"][1], decimales_saisie(e))))
    return Fin(f.quoi, e, f.rd, eta)


_SEPARATEUR = re.compile(r",\s+")


def _sep(t):
    """Dans un min() ou un max(), les arguments séparés par « ; » : la virgule décimale ne s'y confond plus."""
    return _SEPARATEUR.sub(" ; ", t)


# les unités telles que l'A3 les écrit : les contraintes en N/mm², partout (NA2 ; relecture NA3 du 13/12/2026 : le
# joint par éclisses et le pied de poteau écrivaient « MPa » sous un chapitre des limites en N/mm²) — 1 MPa = 1 N/mm²,
# seul le mot change ; les moments en « kNm », comme les notes du bureau (décision du propriétaire du 13/12/2026, pour
# toutes les notes acier ; les écrans gardent « kN·m »)
UNITES_A3 = {"MPa": "N/mm²", "kN·m": "kNm"}
# une unité de ``UNITES_A3`` dans une phrase : le mot entier (« kN·m/m » oui, « kN·mm » non)
_MOT_UNITE = r"(?<![\w·/]){}(?![\w²³])"


def unite(u):
    """L'unité ``u`` telle que l'A3 l'écrit (``UNITES_A3``)."""
    return UNITES_A3.get(u, u)


def unites(texte):
    """``texte`` (une phrase, une case, une étiquette de dessin) avec les unités de l'A3 (``UNITES_A3``) : LA règle que
    le papier des notes acier applique à tout ce qu'il écrit (``feuille.Ecriture``)."""
    if not isinstance(texte, str) or not texte:
        return texte
    for u, a3 in UNITES_A3.items():
        if u in texte:
            texte = re.sub(_MOT_UNITE.format(re.escape(u)), a3, texte)
    return texte


def _zero(t):
    """« −0 » (un zéro signé, « |−0| ») s'écrit « 0 »."""
    return re.sub(r"−0(,0+)?(?![\d,])", lambda m: "0" + (m.group(1) or ""), t)


def resultat_a3(s):
    """Le résultat d'une ligne, imprimé comme un terme (quatre chiffres significatifs, ``substitution.fmt``) : la valeur
    qu'une ligne suivante reprend est celle-là, au chiffre près ; une ``SubFixe`` : ses ``nd`` décimales, zéros
    gardés (« 355,0 ») ; un taux : une décimale, par la règle de l'écran du site (``pct_vu``). L'unité : celle de l'A3
    (``unite`` : N/mm², jamais MPa)."""
    un = unite(s.unit)
    if s.nd == -1:
        # (un client dont l'écran écrit ses taux par sa propre règle — les soudures : ``affichage.taux_texte``, deux
        # décimales quand une seule cacherait le franchissement de 100 % — la donne : ``s.ecrire()``)
        return s.ecrire() if hasattr(s, "ecrire") else pct_vu(s.res, getattr(s, "ok", True))
    if isinstance(s, SubFixe) and s.nd is not None:
        return _zero(F(s.res, s.nd)) + (" " + un if un else "")
    if isinstance(s, SubSaisie):
        # (R10) une saisie relue telle que saisie : les décimales de l'écrivain du moteur, l'écriture de la note
        return _zero(fmt(s.res, decimales_saisie(s))) + (" " + un if un else "")
    return _zero(fmt(s.res)) + (" " + un if un else "")


# un entier que rien n'imprime : la place d'un terme à décimales fixes, le temps que ``numerique`` écrive les autres
_REPERE = 7_340_000

# un FACTEUR D'UNITÉS en puissance de dix autre que 10⁶ (« *1e3 », « /1e5 », « *1e1 ») — le moteur des barres en écrit
# de 10¹ à 10⁸ (``acier/barre/formules.py``) ; ``acier/substitution.py``, que lisent aussi les écrans, n'en connaît que
# deux (« 1000 » et « 1e6 ») : ôté de la forme littérale, écrit « 10⁵ » (« 10 » pour 10¹) dans la forme numérique, à la
# place d'un entier repère (NA4 3/7). Une puissance de π (« pi**2 ») s'écrit « π² » : ``substitution._habiller`` ne
# reconnaît π que devant un caractère qui n'est pas un chiffre (« ² » en est un).
_DIX = re.compile(r"(?<![\w.])1e([0-57-9])(?![\w.])")
_FACTEUR_DIX = re.compile(r"\s*[*/]\s*1e[0-57-9](?![\w.])")
_REPERE_DIX = 7_350_000
_EXPOSANTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SEUL = re.compile(r"/\(([^()\s·×+−/*-]+)\)")            # « /(Iy) » : les parenthèses d'un facteur ôté
_PI_PUISSANCE = re.compile(r"(?<![A-Za-z])pi(?=[²³⁴^])")


def dix(n):
    """Une puissance de dix écrite : « 10 » (10¹), « 10⁵ »."""
    return "10" if n == 1 else "10" + str(n).translate(_EXPOSANTS)


def _litteral(s):
    """La forme littérale (``substitution.litteral``), sans les facteurs d'unités en puissance de dix ni la parenthèse
    qu'ils laissent (« M·z/(I) » → « M·z/I ») ; π devant son exposant."""
    t = s.template
    if not (_DIX.search(t) or "pi**" in t):
        return litteral(s)
    sans = _FACTEUR_DIX.sub("", t)
    lit = litteral(replace(s, template=sans))
    if sans != t:
        lit = _SEUL.sub(r"/\1", lit)
    return _PI_PUISSANCE.sub("π", lit)


def _numerique(s):
    """La forme numérique (``_numerique_termes``), un facteur d'unités en puissance de dix écrit « 10ⁿ » (posé par un
    entier repère, puis remplacé), π devant son exposant."""
    t = s.template
    if not (_DIX.search(t) or "pi**" in t):
        return _numerique_termes(s)
    ecrits = {}

    def repere(m):
        k = str(_REPERE_DIX + int(m.group(1)))
        ecrits[k] = dix(int(m.group(1)))
        return k
    texte = _numerique_termes(replace(s, template=_DIX.sub(repere, t)))
    for k, ecrit in ecrits.items():
        texte = texte.replace(k, ecrit)
    return _PI_PUISSANCE.sub("π", texte)


def _numerique_termes(s):
    """La forme numérique (``substitution.numerique``) ; d'une ``SubFixe``, chaque terme à décimales données garde ses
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
    lit = _sep(getattr(s, "lit", "") or _litteral(s))
    num = _zero(_sep(_numerique(s)))
    gauche = s.nom if lit == s.nom else s.nom + " = " + lit
    milieu = "" if (num == lit or num == fmt(s.res)) else "= " + num
    return gauche, milieu, res


def substitutions(dev):
    """Toutes les substitutions d'un développement : ses lignes — et, d'une ligne marquée (K2.5), celle que la note SANS
    les taux écrit (le rapport repris en quotient) : l'évaluateur des tests les prouve toutes —, les cases de ses
    tableaux, sa dernière ligne."""
    for x in dev.lignes:
        if isinstance(x, Sub):
            yield x
            if getattr(x, "sans", None) is not None:
                yield x.sans
        elif isinstance(x, Directions):
            for _sym, a, b in x.lignes:
                yield a
                yield b
    yield dev.fin.ed
    yield dev.fin.rd
    yield dev.fin.eta


def developpements(R, developpement):
    """``[(vérification, Developpement), …]`` des vérifications actives (``R.checks`` : celles que le moteur pose,
    ``c.active``), dans l'ordre du moteur."""
    return [(c, developpement(R, c)) for c in R.checks if c.active]
