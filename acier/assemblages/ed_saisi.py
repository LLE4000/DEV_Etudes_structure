# -*- coding: utf-8 -*-
"""L'Ed SAISI d'une vérification des assemblages (lot DH, étape 4, P8 — R10 ; décision du bureau du 19/12/2026).

Dans une ligne « Ed ≤ Rd » — la ligne d'une vérification à l'écran, la matrice des cornières, la ligne « η = Ed/Rd » de
sa fenêtre, la fin de son chapitre et la case Ed du récapitulatif de la note —, un Ed qui EST une saisie s'écrit TEL QUE
SAISI (les décimales de l'écrivain « comme saisi » du moteur, ``acier.ecriture`` : « 200,125 kN », jamais « 200,1 » à
côté de « VEd = 200,125 kN » du bandeau) ; un Ed CALCULÉ garde sa règle (au dixième à l'écran, quatre chiffres
significatifs dans la note).

Le moteur le NOMME (la frontière : le moteur nomme, l'écran et la note choisissent) : chaque type déclare, dans son
moteur, les vérifications dont l'Ed EST un effort saisi (``ED_SAISIS`` : clé de la vérification → champ de la saisie,
« cgB » → « V_Ed » ; ou une fonction ``(R, c) → valeur saisie``, le joint par éclisses : l'effort de la combinaison qui
gouverne) ; ``nommer`` pose ``ed_saisi`` sur chacune, vrai quand son Ed VAUT la saisie (|valeur|, à 1e-9 près) — une
part d'effort (V/2), une résultante, une traction déduite d'un moment ne passent pas. Une vérification que la table ne
nomme pas est nommée saisie quand son Ed VAUT un effort saisi de SA unité (``EFFORTS`` : la traction d'un tronçon en T
qui reprend tout NEd, l'effort transmis à l'aile du poteau) : sa valeur EST la saisie, écrite comme elle. Jamais deviné
à l'écran (décision D6 de la vérification du plan).

Bibliothèque standard ; ``acier.formats`` appelé, jamais modifié."""
import math
from typing import Callable, Dict, Optional, Union

from acier import ecriture as EC
from acier.formats import F

Source = Union[str, Callable]


def _valeur(R, c, source: Source) -> Optional[float]:
    """La valeur SAISIE que nomme ``source`` pour la vérification ``c`` (un champ de ``R.u``, ou une fonction)."""
    try:
        v = source(R, c) if callable(source) else R.u.get(source)
        return None if v is None else float(v)
    except (TypeError, ValueError, AttributeError, KeyError):
        return None


def seule(*composantes) -> Optional[float]:
    """La saisie d'une RÉSULTANTE (√(Vx² + Vy²)) : la seule composante non nulle, ou None — la résultante de deux
    composantes non nulles est calculée (la règle du choix de profilé, ``acier/barre/moteur.ed_saisi``)."""
    non_nulles = [x for x in composantes if x]
    return non_nulles[0] if len(non_nulles) == 1 else None


def egal(ed, saisie) -> bool:
    """L'Ed vaut-il la saisie (en valeur absolue, à 1e-9 près) ?"""
    if ed is None or saisie is None or not (math.isfinite(ed) and math.isfinite(saisie)):
        return False
    return math.isclose(abs(ed), abs(saisie), rel_tol=1e-9, abs_tol=1e-12)


# les efforts SAISIS des types, par unité de l'Ed (les champs de ``R.u``)
EFFORTS = {"kN": ("V_Ed", "N_Ed", "H_Ed", "Vx_Ed", "Vy_Ed"), "kNm": ("M_Ed", "Mx_Ed", "My_Ed", "T_Ed"),
           "kN·m": ("M_Ed", "Mx_Ed", "My_Ed", "T_Ed")}


def nommer(R, table: Dict[str, Source]) -> None:
    """Pose ``ed_saisi`` sur chaque vérification de ``R.checks`` : vrai quand ``table`` nomme la saisie de son Ed et que
    son Ed la vaut, ou — la table ne la nommant pas — quand son Ed vaut un effort saisi de son unité (``EFFORTS``) ; faux
    sinon (une vérification sans objet, un Ed calculé)."""
    for c in R.checks:
        source = table.get(c.key)
        sources = (source,) if source is not None else EFFORTS.get(c.unit, ())
        c.ed_saisi = bool(c.active and any(egal(c.Ed, _valeur(R, c, s)) for s in sources))


def selon(x, saisie_v, nd: int) -> str:
    """Une grandeur CALCULÉE qui peut VALOIR une saisie (le moment ramené à l'axe de la platine quand l'effort y est
    appliqué, la torsion autour du centre d'un groupe centré, la force de chaînage, la longueur efficace égale à la
    hauteur de la platine) : écrite comme la saisie quand elle la vaut (``egal``), à ``nd`` décimales sinon (``F``,
    comme avant)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    try:
        s = None if saisie_v is None else float(saisie_v)
    except (TypeError, ValueError):
        s = None
    return saisie(v, nd) if egal(v, s) else F(v, nd)


def decimales(c, nd: int) -> int:
    """Les décimales de l'Ed écrit : celles de la saisie (``acier.ecriture.decimales`` : ``nd`` au moins, trois au plus)
    quand le moteur le nomme saisi ; ``nd`` sinon."""
    return EC.decimales(c.Ed, nd, 3) if getattr(c, "ed_saisi", False) else nd


def ed(c, nd: int) -> str:
    """L'Ed d'une ligne « Ed ≤ Rd » écrit comme sa ligne (``F``, sans milliers, comme son Rd) : tel que saisi quand le
    moteur le nomme saisi (« 200,125 », « 125,0 » à une décimale), à ``nd`` décimales sinon."""
    return F(c.Ed, decimales(c, nd))


def saisie(x, nd: int = 0) -> str:
    """Une SAISIE relue dans un texte du moteur des assemblages (le bandeau des efforts de la note, une hypothèse, un
    cartouche, un texte de dessin) : les décimales de la saisie (``acier.ecriture.decimales`` : ``nd`` au moins, trois au
    plus — « VEd 200,125 kN », « hc 190,5 mm », « γM2 1,375 »), les milliers à l'espace fine comme tout nombre des notes
    (« NEd 1 567,4 kN » ; lot DH, étape 5, S3 point 10), le signe moins « − » (``acier.ecriture.signe``). « — » si non finie. Lot DH, étape 4,
    K5.3a : ``F(x, 1)`` écrivait « 200,1 », ``F(x, 0)`` « 191 » pour 190,5."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return EC.signe(EC.milliers(F(v, EC.decimales(v, nd, 3))))


def nombre(x, nd: int) -> str:
    """Un nombre CALCULÉ qui peut être négatif (une pince e1 = −25,0 mm, un moment), à ``nd`` décimales (``F``), avec LE
    signe moins des textes du moteur (``acier.ecriture.signe`` : « −25,0 », jamais le trait d'union « -25,0 » ; lot DH,
    étape 4, T2)."""
    return EC.signe(F(x, nd))


def ed_rd(c):
    """« Ed / Rd unité » d'une vérification, tels que le moteur les donne — l'écriture UNIQUE des lignes de l'écran et de
    la matrice des huit types (elle était recopiée dans chaque ``synthese.py``, qui la réexporte désormais) : un taux
    (unité « - ») à trois décimales, un effort à une ; l'Ed tel que saisi quand le moteur le nomme saisi (``ed``)."""
    nd = 3 if c.unit == "-" else 1
    e = ed(c, nd)
    # (lot DH, étape 4, Traitement — constat de relecture « calcul » 1 ; R10, décision du bureau du 19/12/2026) l'Ed tel que
    # saisi à côté d'un Rd au dixième pouvait se lire faux (« 468,01 kN · 468,0 kN · 100 % » pour VRd,g = 468,0174 : OK) :
    # le Rd prend alors les décimales qui disent la relation du moteur (« 468,02 » ; ``acier.ecriture.decimales_ecart``)
    nr = EC.decimales_ecart(c.Rd, EC.lu(e), nd, F) if getattr(c, "ed_saisi", False) else nd
    # (27/12/2026, réunion de l'étape 5 — trouvé par la garde du point décimal, règle du signe moins) une résistance NÉGATIVE
    # (aucun boulon ne loge dans la semelle d'un IPE 80 : la section nette l'est) s'écrivait au trait d'union, « > -116,3 kN »
    return e, EC.signe(F(c.Rd, nr)), ("" if c.unit == "-" else c.unit)
