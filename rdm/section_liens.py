# -*- coding: utf-8 -*-
"""LES LIENS du document « section quelconque » v2 : une pièce dont la position est DÉDUITE de celle d'autres pièces,
et qui les suit quand elles bougent.

    "lien": {"type": "mediatrice", "a": [objet, copie], "b": [objet, copie], "hauteur": 250.0, "decalage": 0.0}

« médiatrice » : le centre de la pièce est à ``hauteur`` (mm) de la LIGNE DES CENTRES de a et b, compté sur leur
médiatrice — positif à GAUCHE de a → b (au-dessus quand a est à gauche de b) —, puis décalé de ``decalage`` (mm) le
long de a → b depuis leur milieu (0 : sur la médiatrice). Une référence est un identifiant (l'original, copie 0) ou
[identifiant, copie].

LA RÉSOLUTION se fait à la LECTURE du document (rdm/section_document.lire), avant tout calcul : chaque lien, dans
l'ordre de leurs dépendances, pose sa pièce par ``section_document.poser_sur_mediatrice`` — ``pos`` devient la
PROJECTION NOMMÉE du lien (R2 : une seule règle, celle de poser_sur_mediatrice ; tests/test_rdm_section_liens.py les
lie à 10⁻⁹ près). Déplacer une pièce liée (section_document : tourner, retourner, régler un entraxe, poser) règle son
lien (``recaler``) : sa nouvelle place devient sa hauteur et son décalage. Un lien qui ne se résout pas est dit :
  - « lien_rompu » — le lien est RETIRÉ du document lu, la pièce garde sa place : une référence absente (objet
    supprimé, copie disparue), un lien illisible, un lien circulaire, un lien posé sur une entaille (elle se place par
    son angle sur son tube) ;
  - « lien_indefini » — le lien est GARDÉ et la pièce ne bouge pas : les deux centres sont confondus, leur médiatrice
    n'existe pas ; elle reviendra quand ils se sépareront.
Chaque signalement porte sa ``raison`` (un code) et les références en cause : le texte est composé par api_web (R3).

« Rompre la symétrie » du tube haut des membrures : un DÉCALAGE non nul (le lien reste ; « Détacher » le retire).
Le décalage garde la chaîne des cotes du plan (« 250 au-dessus des centres », « décalage 25 »), garde le suivi des
tubes bas, et se défait en tapant 0 ; détacher le lien perd ces deux cotes et le suivi.
"""
import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import section_document as SD

TYPES = ("mediatrice",)
# les raisons d'un lien rompu (le lien est retiré du document lu)
RAISONS = ("illisible", "reference_absente", "circulaire", "entaille")
# une coordonnée posée par un lien, sous NET_RELATIF × l'échelle du lien (entraxe, centres, hauteur, décalage), est un
# reste d'arrondi (cos 90° n'est pas nul en double : 2,8·10⁻¹⁴ mm au lieu de 0) : elle est écrite 0 — 10⁻¹² est mille
# fois sous la tolérance géométrique (rdm/geometrie_frontiere.TOLERANCE_RELATIVE)
NET_RELATIF = 1e-12


def _ref(v) -> Optional[Tuple[int, int]]:
    """(objet, copie) d'une référence lisible : un identifiant entier, ou [identifiant, copie ≥ 0] ; sinon None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v, 0
    if (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
            and v[1] >= 0):
        return int(v[0]), int(v[1])
    return None


def lire_lien(brut) -> Optional[Dict]:
    """Le lien normalisé {type, a: [objet, copie], b, hauteur, decalage} (hauteur et décalage : 0 par défaut), ou None
    s'il est illisible."""
    if not isinstance(brut, dict) or brut.get("type") not in TYPES:
        return None
    a, b = _ref(brut.get("a")), _ref(brut.get("b"))
    h, e = SD._nombre(brut.get("hauteur"), 0.0), SD._nombre(brut.get("decalage"), 0.0)
    if a is None or b is None or h is None or e is None:
        return None
    return {"type": "mediatrice", "a": [a[0], a[1]], "b": [b[0], b[1]], "hauteur": h, "decalage": e}


def _signal(code: str, o: Dict, raison: str, references: Sequence) -> Dict:
    """Un signalement de lien : la raison (un code) et les références en cause ; le texte vient d'api_web (R3)."""
    return {"code": code, "message": None, "objet": o["id"], "zone": [float(x) for x in o.get("pos") or (0.0, 0.0)],
            "raison": raison, "references": [list(r) for r in references]}


def _existe(par_id: Dict[int, Dict], ref: Sequence[int]) -> bool:
    o = par_id.get(ref[0])
    return o is not None and 0 <= ref[1] < len(SD.mouvements(o.get("repeter")))


def _ordre(liens: Dict[int, Dict]) -> Tuple[List[int], set]:
    """L'ordre de résolution (une pièce après les pièces liées qu'elle vise) et les pièces d'un cycle."""
    etat: Dict[int, int] = {}
    ordre: List[int] = []
    cycle: set = set()

    def visiter(i: int, pile: List[int]) -> None:
        if etat.get(i) == 2:
            return
        if etat.get(i) == 1:
            cycle.update(pile[pile.index(i):])
            return
        etat[i] = 1
        pile.append(i)
        for d in (liens[i]["a"][0], liens[i]["b"][0]):
            if d == i:
                cycle.add(i)
            elif d in liens:
                visiter(d, pile)
        pile.pop()
        etat[i] = 2
        ordre.append(i)

    for i in liens:
        visiter(i, [])
    return [i for i in ordre if i not in cycle], cycle


# ================================================================================================ la résolution
def resoudre(doc: Dict) -> List[Dict]:
    """Résout les liens d'un document LU (rdm/section_document.lire) : pose chaque pièce liée par
    ``poser_sur_mediatrice`` (son ``pos`` devient la projection du lien), normalise les liens gardés, retire les liens
    rompus. Modifie ``doc`` ; rend les signalements."""
    objets = doc["objets"]
    if not any("lien" in o for o in objets):
        return []
    par_id = {o["id"]: o for o in objets}
    sig: List[Dict] = []
    liens: Dict[int, Dict] = {}
    for o in objets:
        if "lien" not in o:
            continue
        li = lire_lien(o.pop("lien"))
        if li is None:
            sig.append(_signal("lien_rompu", o, "illisible", []))
        elif o["forme"].get("type") == "entaille":
            sig.append(_signal("lien_rompu", o, "entaille", []))
        else:
            absentes = [r for r in (li["a"], li["b"]) if not _existe(par_id, r)]
            if absentes:
                sig.append(_signal("lien_rompu", o, "reference_absente", absentes))
            else:
                liens[o["id"]] = li
    ordre, cycle = _ordre(liens)
    for i in [i for i in liens if i in cycle]:
        sig.append(_signal("lien_rompu", par_id[i], "circulaire", [liens[i]["a"], liens[i]["b"]]))
        del liens[i]
    if not liens:
        return sig
    # le travail se fait sur une copie SANS liens : poser_sur_mediatrice relit le document (centre, lire) et ne doit pas
    # y retrouver les liens qu'on est en train de résoudre
    travail = {"version": SD.VERSION, "rho": doc["rho"], "g": doc["g"], "unite": doc["unite"], "objets": copy.deepcopy(objets)}
    for i in ordre:
        li = liens[i]
        try:
            travail = SD.poser_sur_mediatrice(travail, i, li["a"], li["b"], li["hauteur"], li["decalage"])
        except SD.ErreurDocument:                          # les deux centres sont confondus : la médiatrice n'existe pas
            sig.append(_signal("lien_indefini", par_id[i], "centres_confondus", [li["a"], li["b"]]))
    poses = {x["id"]: x for x in travail["objets"]}
    for i, li in liens.items():
        o = par_id[i]
        p = [float(poses[i]["pos"][0]), float(poses[i]["pos"][1])]
        echelle = max(abs(p[0]), abs(p[1]), abs(li["hauteur"]), abs(li["decalage"]), 1e-300)
        o["pos"] = [0.0 if abs(x) <= NET_RELATIF * echelle else x for x in p]
        o["lien"] = li
    return sig


# ================================================================================================ géométrie d'un lien
def mediatrice(ca: Sequence[float], cb: Sequence[float]) -> Optional[Dict]:
    """La ligne des centres de a et b : milieu, direction u (de a vers b), normale n (u tourné de +90° : la « hauteur »
    positive), entraxe ; None si les centres sont confondus."""
    dy, dz = cb[0] - ca[0], cb[1] - ca[1]
    d = math.hypot(dy, dz)
    if d == 0.0:
        return None
    u = (dy / d, dz / d)
    return {"milieu": (0.5 * (ca[0] + cb[0]), 0.5 * (ca[1] + cb[1])), "direction": u, "normale": (-u[1], u[0]), "entraxe": d}


def coordonnees(ca: Sequence[float], cb: Sequence[float], p: Sequence[float]) -> Optional[Tuple[float, float]]:
    """(hauteur, décalage) du point p par rapport à a et b (la règle de ``section_document.cote_mediatrice``)."""
    m = mediatrice(ca, cb)
    if m is None:
        return None
    v = (p[0] - m["milieu"][0], p[1] - m["milieu"][1])
    u, n = m["direction"], m["normale"]
    return n[0] * v[0] + n[1] * v[1], u[0] * v[0] + u[1] * v[1]


def _centres(doc: Dict) -> Dict[Tuple[int, int], Tuple[float, float]]:
    return {(i["objet"], i["copie"]): i["placement"].point((0.0, 0.0)) for i in SD.instances(doc)}


def liens(doc: Dict) -> List[Dict]:
    """Les liens RÉSOLUS d'un document lu, pour les cotes et le dessin : [{objet, type, a, b, hauteur, decalage,
    centre_a, centre_b, milieu, direction, normale, pied (milieu + décalage·u), centre (pied + hauteur·n), entraxe}] —
    mm ; un lien indéfini (centres confondus) n'a que ses données."""
    out: List[Dict] = []
    centres = None
    for o in doc["objets"]:
        li = o.get("lien")
        if not li:
            continue
        if centres is None:
            centres = _centres(doc)
        ca, cb = centres.get(tuple(li["a"])), centres.get(tuple(li["b"]))
        x = {"objet": o["id"], "type": li["type"], "a": list(li["a"]), "b": list(li["b"]), "hauteur": li["hauteur"],
             "decalage": li["decalage"]}
        m = mediatrice(ca, cb) if ca is not None and cb is not None else None
        if m is not None:
            u, n = m["direction"], m["normale"]
            pied = (m["milieu"][0] + li["decalage"] * u[0], m["milieu"][1] + li["decalage"] * u[1])
            x.update({"centre_a": list(ca), "centre_b": list(cb), "milieu": list(m["milieu"]), "direction": list(u),
                      "normale": list(n), "pied": list(pied), "centre": list(centres[(o["id"], 0)]), "entraxe": m["entraxe"]})
        out.append(x)
    return out


# ================================================================================================ ce que l'éditeur fait aux liens
def recaler(objet_brut: Dict, lu: Dict, centre: Sequence[float]) -> None:
    """Après le déplacement d'une pièce liée : la hauteur et le décalage de son lien (``objet_brut["lien"]``) sont
    ceux de sa nouvelle place ``centre`` (mm), lus sur les centres de ses références dans le document lu ``lu`` — la
    pièce reste là où on l'a mise, et suit toujours ses références."""
    li = lire_lien(objet_brut.get("lien"))
    if li is None:
        return
    c = _centres(lu)
    ca, cb = c.get(tuple(li["a"])), c.get(tuple(li["b"]))
    if ca is None or cb is None:
        return
    hd = coordonnees(ca, cb, centre)
    if hd is None:
        return
    objet_brut["lien"] = dict(objet_brut["lien"], hauteur=SD._net(hd[0]), decalage=SD._net(hd[1]))


def renommer_copies(doc: Dict, ident: int, nouveaux: Sequence[int]) -> None:
    """Après ``detacher(ident)`` : les liens qui visaient la copie k (k ≥ 1) de ``ident`` visent le nouvel objet
    ``nouveaux[k − 1]`` (copie 0). Modifie ``doc``."""
    for o in doc.get("objets") or []:
        li = o.get("lien") if isinstance(o, dict) else None
        if not isinstance(li, dict):
            continue
        for cle in ("a", "b"):
            r = _ref(li.get(cle))
            if r is not None and r[0] == ident and 1 <= r[1] <= len(nouveaux):
                li[cle] = [nouveaux[r[1] - 1], 0]
