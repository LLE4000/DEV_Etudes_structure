# -*- coding: utf-8 -*-
"""LE DOCUMENT « section quelconque » v2 — le contrat avec l'éditeur — et ce qu'on en tire avant tout calcul : les
objets lus et contrôlés, leurs PLACEMENTS, leurs RÉPÉTITIONS liées développées en instances, et les opérations de
l'éditeur sur le document (détacher une copie, tourner ou retourner autour d'un point choisi, régler un entraxe, poser
une pièce sur la médiatrice de deux autres).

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
``detacher`` les rend indépendantes. Une cible qui nomme l'original vise aussi ses copies. Le centre, le pas et l'axe
se lisent dans le MÊME repère que le placement de l'objet : la section, ou le repère du tube hôte pour une entaille —
« la même, trois fois autour du centre du tube » s'écrit centre [0, 0], et le motif suit son tube.

LIENS (``lien``, rdm/section_liens.py) : {"type": "mediatrice", "a": [objet, copie], "b": [objet, copie], "hauteur",
"decalage"} — la pièce est posée sur la médiatrice de deux centres et les suit. ``lire`` les résout : le ``pos`` d'une
pièce liée est la PROJECTION de son lien (poser_sur_mediatrice), un lien rompu est retiré et signalé.

Longueurs en mm, quelle que soit ``unite`` (elle ne change que la saisie et l'affichage) ; rho en kg/m³ ; g en m/s².
"""
import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

from acier.ecriture import exacte, repete  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import geometrie_plane as GP
from . import section_profils as PR
from .section_formes import COTE_MAX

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
    """Un nombre fini dans l'échelle (|x| ≤ COTE_MAX, rdm/section_formes.py), ou None : l'objet est alors illisible (une
    position de 10²⁰⁰ mm faisait déborder les doubles et arrêtait le calcul)."""
    if v is None:
        return defaut
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and abs(x) <= COTE_MAX else None


def _point(v) -> Optional[GP.Point]:
    try:
        p = (float(v[0]), float(v[1]))
    except (TypeError, ValueError, IndexError):
        return None
    return p if all(math.isfinite(x) and abs(x) <= COTE_MAX for x in p) else None


# ================================================================================================ lire
def lire(document: Dict) -> Tuple[Dict, List[Dict]]:
    """Le document contrôlé (une COPIE, valeurs par défaut posées, LIENS RÉSOLUS : c'est le document normalisé que
    l'éditeur reprend) et les signalements des objets écartés et des liens rompus."""
    if not isinstance(document, dict):
        raise ErreurDocument("document attendu (dictionnaire)")
    if document.get("version", VERSION) != VERSION:
        raise ErreurDocument(f"version {repete(document.get('version'))} : ce moteur lit la version {VERSION}")
    sig: List[Dict] = []
    doc = {"version": VERSION, "rho": RHO_DEFAUT, "g": G_DEFAUT, "unite": document.get("unite", "mm"), "objets": []}
    for cle, defaut in (("rho", RHO_DEFAUT), ("g", G_DEFAUT)):
        x = _nombre(document.get(cle), defaut)
        if x is None or x <= 0.0:
            sig.append(_signal("donnee_invalide", f"{cle} : nombre positif attendu ; {exacte(defaut)} retenu"))
            x = defaut
        doc[cle] = x
    if doc["unite"] not in UNITES:
        sig.append(_signal("donnee_invalide", f"unité inconnue {repete(doc['unite'])} : mm retenu"))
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
    # les LIENS (rdm/section_liens.py) sont résolus ici, avant tout calcul : la place d'une pièce liée est la projection
    # de son lien (import ici : section_liens s'appuie sur ce module)
    from . import section_liens
    sig.extend(section_liens.resoudre(doc))
    return doc, sig


def _lire_objet(brut) -> Tuple[Optional[Dict], str]:
    if not isinstance(brut, dict):
        return None, "objet attendu (dictionnaire)"
    o = copy.deepcopy(brut)
    if not isinstance(o.get("id"), int) or isinstance(o.get("id"), bool):
        return None, f"identifiant entier attendu (reçu {repete(o.get('id'))})"
    o.setdefault("role", "plein")
    if o["role"] not in ROLES:
        return None, f"rôle inconnu {repete(o['role'])} (plein, trou ou coupe)"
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


def _hote(forme: Dict, par_id: Dict[int, Dict]) -> Optional[Dict]:
    """L'objet hôte nommé par une entaille (un identifiant entier), ou None — une valeur d'un autre type (une liste,
    qu'un dictionnaire ne sait pas chercher) arrêtait le calcul."""
    h = forme.get("hote")
    return par_id.get(h) if isinstance(h, int) and not isinstance(h, bool) else None


def _base(objet: Dict, par_id: Dict[int, Dict]) -> GP.Placement:
    """Le repère dans lequel l'objet est placé : la section, ou le repère du tube hôte d'une entaille."""
    f = objet["forme"]
    if f.get("type") == "entaille":
        h = _hote(f, par_id)
        if h is not None and h is not objet:
            return placement_local(h)
    return GP.Placement()


def placement(objet: Dict, par_id: Dict[int, Dict]) -> GP.Placement:
    """Le placement de l'original d'un objet dans la section."""
    return _base(objet, par_id).apres(placement_local(objet))


def hote_entaille(objet: Dict, par_id: Dict[int, Dict]) -> Tuple[Optional[Dict], str]:
    """Le tube hôte d'une entaille — une forme « tube », ou un tube rond du catalogue (CHS, CHS-F) : {"R", "r"} ; ou
    None et la raison."""
    h = _hote(objet["forme"], par_id)
    if h is None or h is objet:
        return None, f"tube hôte {repete(objet['forme'].get('hote'))} absent"
    f = h["forme"]
    try:
        if f.get("type") == "profil" and PR.FORME_FAMILLE.get(PR.fiche(f.get("nom"))["famille"]) == "creux_rond":
            f = dict(PR.fiche(f.get("nom"))["dims"])
        elif f.get("type") != "tube":
            return None, f"l'hôte {h['id']} n'est pas un tube (forme {repete(f.get('type'))})"
        d, t = float(f["d"]), float(f["t"])
    except (KeyError, TypeError, ValueError):
        return None, f"le tube hôte {h['id']} n'a pas de d et t lisibles"
    if not 0.0 < t < d / 2.0:
        return None, f"le tube hôte {h['id']} a une épaisseur impossible"
    return {"R": d / 2.0, "r": d / 2.0 - t}, ""


def instances(doc: Dict) -> List[Dict]:
    """Les instances du document lu, dans l'ordre de l'historique (les copies juste après leur original) :
    {"objet", "copie", "rang", "role", "forme", "placement", "cibles" (None : toutes les pièces d'avant)}.

    La copie k est placée par base ∘ mouvement_k ∘ placement propre : la RÉPÉTITION se lit dans le même repère que le
    placement de l'objet — la section, ou le repère du TUBE HÔTE pour une entaille (centre polaire [0, 0] = le centre
    du tube). Le motif entier suit donc son tube : déplacé, tourné ou retourné, le tube garde ses trois entailles. (Lue
    dans le repère de la section, la répétition laissait les copies autour de l'ANCIEN centre quand le tube bougeait :
    le CHS 1 100 × 10,2 déplacé de 2 m ne gardait qu'une entaille sur trois, A 303,744 → 334,060 cm², du côté de
    l'insécurité ; relevé par la relecture adverse, 04/12/2026.)"""
    par_id = {o["id"]: o for o in doc["objets"]}
    out = []
    for rang, o in enumerate(doc["objets"]):
        base, propre = _base(o, par_id), placement_local(o)
        for k, m in enumerate(mouvements(o.get("repeter"))):
            out.append({"objet": o["id"], "copie": k, "rang": rang, "role": o["role"], "forme": o["forme"],
                        "placement": base.apres(m.apres(propre)), "cibles": None if o.get("cibles") is None else set(o["cibles"])})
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


# les formes symétriques par rapport à leur axe vertical LOCAL : le miroir (y → −y local) ne les change pas
SYMETRIQUES = ("tube", "rond", "plat", "rect", "tube_rect")


def _pose_nette(o: Dict) -> None:
    """La pose d'une copie détachée, écrite nette : la rotation ramenée dans [0 ; 360[ (le miroir d'une paire symétrique
    donnait « 360° ») et pas de miroir sur une forme qui n'en change pas (un tube « retourné » est le même tube) — même
    géométrie, à 10⁻¹² près."""
    o["rot"] = _net(float(o.get("rot") or 0.0) % 360.0) % 360.0
    if o.get("miroir") and (o.get("forme") or {}).get("type") in SYMETRIQUES:
        o["miroir"] = False


def _net(x: float) -> float:
    """Un nombre écrit dans le document, à 12 chiffres significatifs (119,99999999999999° → 120°) : l'écart, 10⁻¹²
    relatif, est très au-dessous de la tolérance géométrique."""
    return float(f"{x:.12g}") + 0.0


def _lu(document: Dict) -> Optional[Dict]:
    """Le document LU (liens résolus : la place d'une pièce liée est la projection de son lien), ou None s'il est
    illisible."""
    try:
        return lire(document)[0]
    except ErreurDocument:
        return None


def appliquer_liens(document: Dict) -> Dict:
    """Le document (le même objet, modifié) où chaque pièce liée est ÉCRITE à la place que lui donne son lien, et où un
    lien rompu est retiré — les autres champs restent tels quels. Toute opération de l'éditeur rend un document ainsi
    tenu : si une référence disparaît ensuite (pièce supprimée), la pièce liée garde sa dernière place, au lieu de
    revenir à un ``pos`` périmé."""
    objets = document.get("objets") if isinstance(document, dict) else None
    if not objets or not any(isinstance(o, dict) and "lien" in o for o in objets):
        return document
    lu = _lu(document)
    if lu is None:
        return document
    par_lu = {x["id"]: x for x in lu["objets"]}
    for o in objets:
        if not (isinstance(o, dict) and "lien" in o and o.get("id") in par_lu):
            continue
        x = par_lu[o["id"]]
        if x.get("lien"):
            o["pos"] = list(x["pos"])
        else:
            o.pop("lien")
    return document


def _source(doc: Dict, lu: Optional[Dict], ident: int) -> Tuple[Dict, Dict[int, Dict]]:
    """L'objet ``ident`` tel que le calcul le place (celui du document lu, quand il y est lisible), et les objets dans
    lesquels chercher son hôte : un ``pos`` brut d'une pièce liée peut être périmé, celui du document lu ne l'est pas."""
    par_lu = {x["id"]: x for x in lu["objets"]} if lu is not None else {}
    if ident in par_lu:
        return par_lu[ident], par_lu
    return _objet(doc, ident), {x["id"]: x for x in doc["objets"]}


def detacher(document: Dict, ident: int) -> Dict:
    """Un nouveau document où les copies de l'objet ``ident`` sont des objets INDÉPENDANTS (nouveaux identifiants, juste
    après l'original) ; les cibles qui nommaient l'original nomment aussi les nouveaux objets, et les LIENS qui visaient
    une copie visent le nouvel objet (rdm/section_liens.py). Une copie détachée ne garde pas le lien de l'original :
    elle reste à sa place."""
    doc = copy.deepcopy(document)
    o = _objet(doc, ident)
    rep = o.pop("repeter", None)
    if not rep:
        return doc
    src, par_id = _source(doc, _lu(document), ident)
    base = _base(src, par_id)
    propre = placement_local(src)
    neuf = max(x["id"] for x in doc["objets"]) + 1
    copies = []
    for m in mouvements(rep)[1:]:
        c = copy.deepcopy(o)
        c.pop("lien", None)
        c["id"] = neuf
        neuf += 1
        _reposer(c, base.apres(m.apres(propre)), base)          # la règle de ``instances`` : base ∘ mouvement ∘ propre
        _pose_nette(c)
        copies.append(c)
    k = doc["objets"].index(o)
    doc["objets"][k + 1:k + 1] = copies
    for x in doc["objets"]:
        if x.get("cibles") and ident in x["cibles"]:
            x["cibles"] = list(x["cibles"]) + [c["id"] for c in copies]
    from . import section_liens
    section_liens.renommer_copies(doc, ident, [c["id"] for c in copies])
    return appliquer_liens(doc)


def _transformer_objet(document: Dict, ident: int, t: GP.Placement) -> Dict:
    """Un nouveau document où l'objet ``ident`` (et son motif répété) a subi le déplacement rigide ``t``. Une pièce
    LIÉE garde son lien, réglé sur sa nouvelle place (rdm/section_liens.recaler) : elle reste où on l'a mise et suit
    toujours ses références."""
    doc = copy.deepcopy(document)
    o = _objet(doc, ident)
    lu = _lu(document)
    src, par_id = _source(doc, lu, ident)
    base = _base(src, par_id)
    _reposer(o, t.apres(base.apres(placement_local(src))), base)
    if o.get("lien") and src.get("lien") and lu is not None:
        from . import section_liens
        section_liens.recaler(o, lu, base.apres(placement_local(o)).point((0.0, 0.0)))
    rep = o.get("repeter")
    if rep:                                               # le motif entier suit : centre, pas, axe
        t = base.inverse().apres(t.apres(base))           # le mouvement lu dans le repère de la répétition (``instances``)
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
    return appliquer_liens(doc)


def tourner_autour(document: Dict, ident: int, centre: Sequence[float], angle: float) -> Dict:
    """Un nouveau document où l'objet ``ident`` (et son motif répété) a tourné de ``angle`` degrés autour de
    ``centre`` : pos et rot mis à jour."""
    return _transformer_objet(document, ident, GP.Placement.rotation_autour(_point(centre), math.radians(angle)))


def retourner_autour(document: Dict, ident: int, point: Sequence[float], angle: float) -> Dict:
    """Un nouveau document où l'objet ``ident`` (et son motif) est retourné par la symétrie d'axe (point, angle en
    degrés) : pos, rot et miroir mis à jour."""
    return _transformer_objet(document, ident, GP.Placement.symetrie_axe(_point(point), math.radians(angle)))


# ================================================================================================ entraxe et médiatrice
Reference = Union[int, Sequence[int]]


def _ref(ref: Reference) -> Tuple[int, int]:
    """(objet, copie) d'une référence : un identifiant (l'original, copie 0) ou [identifiant, copie]."""
    if isinstance(ref, int) and not isinstance(ref, bool):
        return ref, 0
    try:
        return int(ref[0]), int(ref[1])
    except (TypeError, ValueError, IndexError):
        raise ErreurDocument(f"référence illisible : {repete(ref)} (identifiant, ou [identifiant, copie])") from None


def centre(document: Dict, ref: Reference) -> GP.Point:
    """Le point de référence PLACÉ d'un objet ou d'une de ses copies : le centre d'un plat, d'un rond, d'un tube ; le
    centre de la boîte d'un profilé ; l'origine d'un contour."""
    doc, _ = lire(document)
    o, k = _ref(ref)
    for inst in instances(doc):
        if inst["objet"] == o and inst["copie"] == k:
            return inst["placement"].point((0.0, 0.0))
    raise ErreurDocument(f"objet {o} (copie {k}) absent")


def entraxe(document: Dict, a: Reference, b: Reference) -> float:
    """La distance des centres de deux pièces (mm) : l'« entraxe » coté sur le dessin."""
    p, q = centre(document, a), centre(document, b)
    return math.hypot(q[0] - p[0], q[1] - p[1])


def _deplacer(document: Dict, ident: int, dy: float, dz: float) -> Dict:
    return _transformer_objet(document, ident, GP.Placement(dy, dz))


def regler_entraxe(document: Dict, a: Reference, b: Reference, valeur: float, fixe: str = "a") -> Dict:
    """Un nouveau document où l'entraxe de a et b vaut ``valeur`` (mm), le long de la droite qui joint leurs centres :
    ``fixe`` « a » (b se déplace), « b » (a se déplace) ou « milieu » (les deux, symétriquement). Deux copies d'une même
    répétition LINÉAIRE : c'est son PAS qui change, et le motif reste lié. Une copie d'un autre objet ne se déplace pas
    seule : la détacher d'abord."""
    if not valeur > 0.0:
        raise ErreurDocument("un entraxe est positif")
    if fixe not in ("a", "b", "milieu"):
        raise ErreurDocument(f"fixe : « a », « b » ou « milieu » (reçu {repete(fixe)})")
    (oa, ka), (ob, kb) = _ref(a), _ref(b)
    pa, pb = centre(document, a), centre(document, b)
    d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if d == 0.0:
        raise ErreurDocument("les deux centres sont confondus : la direction de l'entraxe n'existe pas")
    u = ((pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d)
    if oa == ob:
        o = _objet(copy.deepcopy(document), oa)
        rep = o.get("repeter") or {}
        if rep.get("type") != "lineaire" or ka == kb:
            raise ErreurDocument("deux copies du même objet : seul l'entraxe d'une répétition linéaire se règle (son pas)")
        pas = _point(rep["pas"])
        f = valeur / d
        neuf_pas = (pas[0] * f, pas[1] * f)
        k0 = {"a": ka, "b": kb, "milieu": 0.5 * (ka + kb)}[fixe]
        doc = copy.deepcopy(document)
        _objet(doc, oa)["repeter"]["pas"] = [_net(neuf_pas[0]), _net(neuf_pas[1])]
        # le pas se lit dans le repère de la répétition (celui du tube hôte pour une entaille) : le décalage aussi
        base = _base(o, {x["id"]: x for x in doc["objets"]})
        dy, dz = base.vecteur((k0 * (pas[0] - neuf_pas[0]), k0 * (pas[1] - neuf_pas[1])))
        return _deplacer(doc, oa, dy, dz)
    delta = valeur - d
    doc = copy.deepcopy(document)
    for o, k, s in ((oa, ka, -1.0), (ob, kb, 1.0)):
        part = {"a": (0.0, 1.0), "b": (1.0, 0.0), "milieu": (0.5, 0.5)}[fixe][0 if s < 0 else 1]
        if part == 0.0:
            continue
        if k != 0:
            raise ErreurDocument(f"la copie {k} de l'objet {o} suit son original : la détacher d'abord")
        doc = _deplacer(doc, o, s * part * delta * u[0], s * part * delta * u[1])
    return doc


def cote_mediatrice(document: Dict, ident: Reference, a: Reference, b: Reference) -> Dict:
    """Où est le centre de ``ident`` par rapport à a et b : « hauteur » (mm) depuis leur ligne des centres, positive à
    GAUCHE de a → b (au-dessus quand a est à gauche de b), et « decalage » (mm) le long de a → b depuis leur milieu —
    nul quand la pièce est sur la médiatrice."""
    pa, pb, p = centre(document, a), centre(document, b), centre(document, ident)
    d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if d == 0.0:
        raise ErreurDocument("les deux centres sont confondus : leur médiatrice n'existe pas")
    u = ((pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d)
    m = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
    v = (p[0] - m[0], p[1] - m[1])
    return {"hauteur": -u[1] * v[0] + u[0] * v[1], "decalage": u[0] * v[0] + u[1] * v[1], "milieu": list(m), "direction": list(u)}


def poser_sur_mediatrice(document: Dict, ident: int, a: Reference, b: Reference, hauteur: float, decalage: float = 0.0) -> Dict:
    """Un nouveau document où le centre de l'objet ``ident`` (et son motif) est SUR la médiatrice des centres de a et
    b, à ``hauteur`` (mm) de leur ligne des centres, puis décalé de ``decalage`` (mm) le long de a → b (voir
    ``cote_mediatrice`` pour les signes) : la pièce s'accroche sans que ses coordonnées soient calculées à la main.
    C'est aussi la règle qui résout un LIEN « médiatrice » (rdm/section_liens.py) : une seule source."""
    c = cote_mediatrice(document, ident, a, b)
    u = c["direction"]
    n = (-u[1], u[0])
    cible = (c["milieu"][0] + hauteur * n[0] + decalage * u[0], c["milieu"][1] + hauteur * n[1] + decalage * u[1])
    p = centre(document, ident)
    return _deplacer(document, ident, cible[0] - p[0], cible[1] - p[1])
