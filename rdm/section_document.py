# -*- coding: utf-8 -*-
"""LE DOCUMENT « section quelconque » v2 — le contrat avec l'éditeur — et ce qu'on en tire avant tout calcul : les
objets lus et contrôlés, leurs PLACEMENTS, leurs RÉPÉTITIONS liées développées en instances, et les opérations de
l'éditeur sur le document (détacher une copie, tourner ou retourner autour d'un point choisi).

    {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm",
     "objets": [                                   # l'ordre est l'HISTORIQUE
       {"id": 1, "role": "plein", "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 200"},
        "pos": [0, 0], "rot": 0, "miroir": false},
       {"id": 3, "role": "trou", "forme": {"type": "entaille", "hote": 2, ...}, "cibles": [2],
        "repeter": {"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}},
       {"id": 4, "role": "coupe", "forme": {"type": "demi_plan", "point": [0, 50], "angle": 0, "enleve": "gauche"},
        "cibles": [1]}]}

RÔLES : « plein » ajoute de la matière (union) ; « trou » enlève l'intersection de sa forme avec la matière de ses
``cibles`` ; « coupe » enlève un demi-plan de ses ``cibles``. ``cibles`` absent : toutes les pièces posées AVANT
l'outil dans l'historique ; une liste vide : aucune.

PLACEMENT (repère local de la forme → section) : miroir (y → −y), puis rotation ``rot`` (degrés, trigonométrique) autour
du point de référence, puis translation ``pos`` de ce point. Une entaille est placée dans le REPÈRE DE SON TUBE HÔTE
(origine au centre du tube, axes tournés avec lui) : elle suit son tube quand on le déplace ou le tourne.

RÉPÉTITIONS LIÉES (``repeter``) : « polaire » {n, centre, pas (degrés)}, « lineaire » {n, pas: [dy, dz]}, « miroir »
{axe: {point, angle}} (l'original et son image). Les copies sont DÉRIVÉES de l'original : le modifier les met à jour ;
``detacher`` les rend indépendantes. Une cible qui nomme l'original vise aussi ses copies.

Longueurs en mm, quelle que soit ``unite`` (elle ne change que la saisie et l'affichage) ; rho en kg/m³ ; g en m/s².
"""
import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometrie_plane as GP
from . import section_profils as PR

VERSION = 2
ROLES = ("plein", "trou", "coupe")
REPETITIONS = ("polaire", "lineaire", "miroir")
UNITES = ("mm", "cm", "m")
RHO_DEFAUT = 7850.0          # kg/m³ — acier, EN 1991-1-1 tableau A.4 (la valeur de acier/profiles/geometrie.RHO_ACIER)
G_DEFAUT = 9.81              # m/s²
N_COPIES_MAX = 360


class ErreurDocument(ValueError):
    """Un document illisible dans son ensemble (pas un objet seul : celui-là est signalé et écarté)."""


def document_vide() -> Dict:
    return {"version": VERSION, "rho": RHO_DEFAUT, "g": G_DEFAUT, "unite": "mm", "objets": []}


def _signal(code: str, message: str, objet=None, zone=None) -> Dict:
    return {"code": code, "message": message, "objet": objet, "zone": zone}


def _nombre(v, defaut: float) -> Optional[float]:
    if v is None:
        return defaut
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _point(v) -> Optional[GP.Point]:
    try:
        p = (float(v[0]), float(v[1]))
    except (TypeError, ValueError, IndexError):
        return None
    return p if all(math.isfinite(x) for x in p) else None


# ================================================================================================ lire
def lire(document: Dict) -> Tuple[Dict, List[Dict]]:
    """Le document contrôlé (une COPIE, valeurs par défaut posées) et les signalements des objets écartés."""
    if not isinstance(document, dict):
        raise ErreurDocument("document attendu (dictionnaire)")
    if document.get("version", VERSION) != VERSION:
        raise ErreurDocument(f"version {document.get('version')!r} : ce moteur lit la version {VERSION}")
    sig: List[Dict] = []
    doc = {"version": VERSION, "rho": RHO_DEFAUT, "g": G_DEFAUT, "unite": document.get("unite", "mm"), "objets": []}
    for cle, defaut in (("rho", RHO_DEFAUT), ("g", G_DEFAUT)):
        x = _nombre(document.get(cle), defaut)
        if x is None or x <= 0.0:
            sig.append(_signal("donnee_invalide", f"{cle} : nombre positif attendu ; {defaut:g} retenu"))
            x = defaut
        doc[cle] = x
    if doc["unite"] not in UNITES:
        sig.append(_signal("donnee_invalide", f"unité inconnue {doc['unite']!r} : mm retenu"))
        doc["unite"] = "mm"
    vus = set()
    for brut in document.get("objets") or []:
        o, raison = _lire_objet(brut)
        if o is None:
            sig.append(_signal("objet_illisible", raison, brut.get("id") if isinstance(brut, dict) else None))
            continue
        if o["id"] in vus:
            sig.append(_signal("objet_illisible", f"identifiant {o['id']} en double : le second est écarté", o["id"]))
            continue
        vus.add(o["id"])
        doc["objets"].append(o)
    return doc, sig


def _lire_objet(brut) -> Tuple[Optional[Dict], str]:
    if not isinstance(brut, dict):
        return None, "objet attendu (dictionnaire)"
    o = copy.deepcopy(brut)
    if not isinstance(o.get("id"), int) or isinstance(o.get("id"), bool):
        return None, f"identifiant entier attendu (reçu {o.get('id')!r})"
    o.setdefault("role", "plein")
    if o["role"] not in ROLES:
        return None, f"rôle inconnu {o['role']!r} (plein, trou ou coupe)"
    if not isinstance(o.get("forme"), dict):
        return None, "forme absente"
    pos = _point(o.get("pos", (0.0, 0.0)))
    rot = _nombre(o.get("rot"), 0.0)
    if pos is None or rot is None:
        return None, "pos [y, z] et rot (degrés) : nombres attendus"
    o["pos"], o["rot"], o["miroir"] = [pos[0], pos[1]], rot, bool(o.get("miroir", False))
    c = o.get("cibles")
    if c is not None and (not isinstance(c, (list, tuple)) or not all(isinstance(x, int) and not isinstance(x, bool) for x in c)):
        return None, "cibles : liste d'identifiants attendue"
    if o.get("repeter") is not None and not _repetition_lisible(o["repeter"]):
        return None, "répétition illisible (polaire {n, centre, pas}, lineaire {n, pas: [dy, dz]}, miroir {axe: {point, angle}})"
    return o, ""


def _repetition_lisible(r) -> bool:
    if not isinstance(r, dict) or r.get("type") not in REPETITIONS:
        return False
    if r["type"] == "miroir":
        axe = r.get("axe") or {}
        return isinstance(axe, dict) and _point(axe.get("point", (0.0, 0.0))) is not None and _nombre(axe.get("angle"), 0.0) is not None
    n = r.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= N_COPIES_MAX:
        return False
    if r["type"] == "polaire":
        return _point(r.get("centre", (0.0, 0.0))) is not None and _nombre(r.get("pas"), None) is not None
    return _point(r.get("pas")) is not None


# ================================================================================================ placements
def placement_local(objet: Dict) -> GP.Placement:
    """Le placement propre d'un objet : point de référence en pos, rotation rot, miroir (défauts : 0, 0, non)."""
    pos = objet.get("pos") or (0.0, 0.0)
    return GP.Placement(float(pos[0]), float(pos[1]), math.radians(float(objet.get("rot") or 0.0)), bool(objet.get("miroir", False)))


def mouvements(repeter: Optional[Dict]) -> List[GP.Placement]:
    """Les déplacements rigides des copies (le premier, l'identité, est l'original)."""
    if not repeter:
        return [GP.Placement()]
    t = repeter["type"]
    if t == "polaire":
        c = _point(repeter.get("centre", (0.0, 0.0)))
        return [GP.Placement.rotation_autour(c, math.radians(k * float(repeter["pas"]))) for k in range(repeter["n"])]
    if t == "lineaire":
        dy, dz = _point(repeter["pas"])
        return [GP.Placement(k * dy, k * dz) for k in range(repeter["n"])]
    axe = repeter.get("axe") or {}
    return [GP.Placement(), GP.Placement.symetrie_axe(_point(axe.get("point", (0.0, 0.0))), math.radians(float(axe.get("angle", 0.0))))]


def _base(objet: Dict, par_id: Dict[int, Dict]) -> GP.Placement:
    """Le repère dans lequel l'objet est placé : la section, ou le repère du tube hôte d'une entaille."""
    f = objet["forme"]
    if f.get("type") == "entaille":
        h = par_id.get(f.get("hote"))
        if h is not None and h is not objet:
            return placement_local(h)
    return GP.Placement()


def placement(objet: Dict, par_id: Dict[int, Dict]) -> GP.Placement:
    """Le placement de l'original d'un objet dans la section."""
    return _base(objet, par_id).apres(placement_local(objet))


def hote_entaille(objet: Dict, par_id: Dict[int, Dict]) -> Tuple[Optional[Dict], str]:
    """Le tube hôte d'une entaille — une forme « tube », ou un tube rond du catalogue (CHS, CHS-F) : {"R", "r"} ; ou
    None et la raison."""
    h = par_id.get(objet["forme"].get("hote"))
    if h is None or h is objet:
        return None, f"tube hôte {objet['forme'].get('hote')!r} absent"
    f = h["forme"]
    try:
        if f.get("type") == "profil" and PR.FORME_FAMILLE.get(PR.fiche(f.get("nom"))["famille"]) == "creux_rond":
            f = dict(PR.fiche(f.get("nom"))["dims"])
        elif f.get("type") != "tube":
            return None, f"l'hôte {h['id']} n'est pas un tube (forme {f.get('type')!r})"
        d, t = float(f["d"]), float(f["t"])
    except (KeyError, TypeError, ValueError):
        return None, f"le tube hôte {h['id']} n'a pas de d et t lisibles"
    if not 0.0 < t < d / 2.0:
        return None, f"le tube hôte {h['id']} a une épaisseur impossible"
    return {"R": d / 2.0, "r": d / 2.0 - t}, ""


def instances(doc: Dict) -> List[Dict]:
    """Les instances du document lu, dans l'ordre de l'historique (les copies juste après leur original) :
    {"objet", "copie", "rang", "role", "forme", "placement", "cibles" (None : toutes les pièces d'avant)}."""
    par_id = {o["id"]: o for o in doc["objets"]}
    out = []
    for rang, o in enumerate(doc["objets"]):
        p = placement(o, par_id)
        for k, m in enumerate(mouvements(o.get("repeter"))):
            out.append({"objet": o["id"], "copie": k, "rang": rang, "role": o["role"], "forme": o["forme"],
                        "placement": m.apres(p), "cibles": None if o.get("cibles") is None else set(o["cibles"])})
    return out


# ================================================================================================ opérations de l'éditeur
def _objet(doc: Dict, ident: int) -> Dict:
    """L'objet ``ident`` du document (une copie de travail), ses champs de placement complétés par leurs défauts."""
    for o in doc.get("objets") or []:
        if isinstance(o, dict) and o.get("id") == ident:
            o.setdefault("pos", [0.0, 0.0])
            o.setdefault("rot", 0.0)
            o.setdefault("miroir", False)
            return o
    raise ErreurDocument(f"objet {ident} absent")


def _reposer(o: Dict, q: GP.Placement, base: GP.Placement) -> None:
    """Écrit dans l'objet le placement global q, exprimé dans son repère de base."""
    loc = base.inverse().apres(q)
    o["pos"] = [_net(loc.ty), _net(loc.tz)]
    o["rot"] = _net(math.degrees(loc.angle))
    o["miroir"] = loc.miroir


def _net(x: float) -> float:
    """Un nombre écrit dans le document, à 12 chiffres significatifs (119,99999999999999° → 120°) : l'écart, 10⁻¹²
    relatif, est très au-dessous de la tolérance géométrique."""
    return float(f"{x:.12g}") + 0.0


def detacher(document: Dict, ident: int) -> Dict:
    """Un nouveau document où les copies de l'objet ``ident`` sont des objets INDÉPENDANTS (nouveaux identifiants, juste
    après l'original) ; les cibles qui nommaient l'original nomment aussi les nouveaux objets."""
    doc = copy.deepcopy(document)
    o = _objet(doc, ident)
    rep = o.pop("repeter", None)
    if not rep:
        return doc
    par_id = {x["id"]: x for x in doc["objets"]}
    base = _base(o, par_id)
    p = base.apres(placement_local(o))
    neuf = max(x["id"] for x in doc["objets"]) + 1
    copies = []
    for m in mouvements(rep)[1:]:
        c = copy.deepcopy(o)
        c["id"] = neuf
        neuf += 1
        _reposer(c, m.apres(p), base)
        copies.append(c)
    k = doc["objets"].index(o)
    doc["objets"][k + 1:k + 1] = copies
    for x in doc["objets"]:
        if x.get("cibles") and ident in x["cibles"]:
            x["cibles"] = list(x["cibles"]) + [c["id"] for c in copies]
    return doc


def _transformer_objet(document: Dict, ident: int, t: GP.Placement) -> Dict:
    doc = copy.deepcopy(document)
    o = _objet(doc, ident)
    par_id = {x["id"]: x for x in doc["objets"]}
    base = _base(o, par_id)
    _reposer(o, t.apres(base.apres(placement_local(o))), base)
    rep = o.get("repeter")
    if rep:                                               # le motif entier suit : centre, pas, axe
        sens = -1.0 if t.miroir else 1.0
        if rep["type"] == "polaire":
            rep["centre"] = list(t.point(_point(rep.get("centre", (0.0, 0.0)))))
            rep["pas"] = sens * float(rep["pas"])
        elif rep["type"] == "lineaire":
            rep["pas"] = list(t.vecteur(_point(rep["pas"])))
        else:
            axe = rep.setdefault("axe", {})
            a = math.radians(float(axe.get("angle", 0.0)))
            axe["point"] = list(t.point(_point(axe.get("point", (0.0, 0.0)))))
            axe["angle"] = math.degrees(t.angle_polaire(a))
    return doc


def tourner_autour(document: Dict, ident: int, centre: Sequence[float], angle: float) -> Dict:
    """Un nouveau document où l'objet ``ident`` (et son motif répété) a tourné de ``angle`` degrés autour de
    ``centre`` : pos et rot mis à jour."""
    return _transformer_objet(document, ident, GP.Placement.rotation_autour(_point(centre), math.radians(angle)))


def retourner_autour(document: Dict, ident: int, point: Sequence[float], angle: float) -> Dict:
    """Un nouveau document où l'objet ``ident`` (et son motif) est retourné par la symétrie d'axe (point, angle en
    degrés) : pos, rot et miroir mis à jour."""
    return _transformer_objet(document, ident, GP.Placement.symetrie_axe(_point(point), math.radians(angle)))
