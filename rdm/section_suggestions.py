# -*- coding: utf-8 -*-
"""LES PROPOSITIONS après la dernière opération (spec § 6.4) : le moteur reconnaît une répétition ou une symétrie
ÉVIDENTE, l'écran la montre en fantômes avec sa pilule « ✓ ×3 autour du centre − + ✕ » ; rien quand rien n'est
évident (une proposition fausse coûte plus qu'elle ne rapporte).

  - une ENTAILLE ou un TROU sur un tube, hors de son centre → « polaire » : n fois autour du centre du tube (n : le
    dernier n d'une répétition polaire de la section, sinon 3 ; pas : 360°/n) ;
  - une PIÈCE posée hors de l'axe z, d'un seul côté, la section sans elle étant symétrique par rapport à z (ou vide)
    → « miroir » autour de l'axe z.
Pas de proposition pour un objet déjà répété ou lié, pour une coupe, ni pour un trou au centre de son tube.

UNE PROPOSITION : {type: polaire | miroir, objet, n, pas (degrés), centre (dans le repère de la répétition de l'objet :
celui du tube hôte pour une entaille — [0, 0] —, la section sinon), centre_section et pas_section (dans la section :
les fantômes), axe {point, angle} (miroir), repeter (la répétition prête à écrire dans l'objet), hote (le tube),
cle (« <id>:polaire », « <id>:miroir » : stable, l'écran se souvient d'un refus)}. Aucun texte (R3).

LA SYMÉTRIE se juge sur la FRONTIÈRE EXACTE de la section sans la pièce (classée sur l'arrangement déjà calculé) : tout
point d'essai de la frontière (extrémités, milieux et quarts de chaque arête), retourné par y → −y, doit être sur la
frontière à ``SYMETRIE_RELATIVE`` × la taille près.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometrie_plane as GP
from . import section_document as SD
from . import section_profils as PR

N_DEFAUT = 3
# un point d'essai retourné à plus de SYMETRIE_RELATIVE × la taille de la frontière : la section n'est pas symétrique
SYMETRIE_RELATIVE = 1e-6
# un point de référence à moins de CENTRE_RELATIF × la taille d'un axe ou d'un centre est DESSUS
CENTRE_RELATIF = 1e-9
AXE_Z = {"point": [0.0, 0.0], "angle": 90.0}


def _dernier_n(doc: Dict, sauf: int) -> int:
    for o in reversed(doc["objets"]):
        rep = o.get("repeter") or {}
        if o["id"] != sauf and rep.get("type") == "polaire":
            return int(rep["n"])
    return N_DEFAUT


def _tube(inst: Dict) -> Optional[float]:
    """Le rayon extérieur d'une pièce TUBE (forme « tube » ou CHS du catalogue), sinon None."""
    f = inst["forme"]
    if f.get("type") == "tube":
        return float(f["d"]) / 2.0
    fiche = inst["info"].get("fiche") if f.get("type") == "profil" else None
    if fiche and PR.FORME_FAMILLE.get(fiche.get("famille")) == "creux_rond":
        return float(fiche["dims"]["d"]) / 2.0
    return None


def suggestions(modele, resultat: Optional[Dict] = None) -> List[Dict]:
    """La proposition (une liste de zéro ou une) après la dernière opération du document du modèle."""
    doc = modele.document
    if not doc["objets"]:
        return []
    o = doc["objets"][-1]
    if o.get("repeter") or o.get("lien") or o["role"] == "coupe":
        return []
    insts = {(i["objet"], i["copie"]): i for i in modele.instances}
    inst = insts.get((o["id"], 0))
    if inst is None:
        return []
    tol = CENTRE_RELATIF * modele.arrangement.taille
    if o["role"] == "trou":
        return _polaire(modele, doc, o, inst, insts, tol)
    return _miroir(modele, o, inst, tol)


def _polaire(modele, doc: Dict, o: Dict, inst: Dict, insts: Dict, tol: float) -> List[Dict]:
    n = _dernier_n(doc, o["id"])
    f = o["forme"]
    if f.get("type") == "entaille":
        par_id = {x["id"]: x for x in doc["objets"]}
        h, _ = SD.hote_entaille(o, par_id)
        if h is None:
            return []
        hote = f["hote"]
        base = SD._base(o, par_id)
        centre, centre_section = [0.0, 0.0], base.point((0.0, 0.0))
        sens = -1.0 if base.miroir else 1.0
    else:
        c = inst["placement"].point((0.0, 0.0))
        hote, centre_section = None, None
        for t in modele.instances:                       # le tube visé qui porte le trou (le dernier posé avant lui)
            R = _tube(t) if t["role"] == "plein" and t["rang"] < inst["rang"] and t["copie"] == 0 else None
            if R is None or (o.get("cibles") is not None and t["objet"] not in o["cibles"]):
                continue
            ct = t["placement"].point((0.0, 0.0))
            d = math.hypot(c[0] - ct[0], c[1] - ct[1])
            if tol < d < R:
                hote, centre_section = t["objet"], ct
        if hote is None:
            return []
        centre, sens = list(centre_section), 1.0
    pas = 360.0 / n
    rep = {"type": "polaire", "n": n, "centre": [float(centre[0]), float(centre[1])], "pas": pas}
    return [{"type": "polaire", "objet": o["id"], "n": n, "pas": pas, "centre": rep["centre"],
             "centre_section": [float(centre_section[0]), float(centre_section[1])], "pas_section": sens * pas,
             "hote": hote, "repeter": rep, "cle": f"{o['id']}:polaire"}]


def _miroir(modele, o: Dict, inst: Dict, tol: float) -> List[Dict]:
    c = inst["placement"].point((0.0, 0.0))
    b = GP.boite([e for ct in inst["contours"] for e in ct]) if inst["contours"] else None
    if b is None or abs(c[0]) <= tol or (b[0] < -tol and b[1] > tol):
        return []                                        # sur l'axe, ou à cheval sur lui : rien d'évident
    if inst["rang"] > 0 and not symetrique(modele, inst["rang"] - 1):
        return []
    rep = {"type": "miroir", "axe": dict(AXE_Z)}
    return [{"type": "miroir", "objet": o["id"], "n": 2, "axe": dict(AXE_Z), "repeter": rep, "cle": f"{o['id']}:miroir"}]


# ================================================================================================ la symétrie
def _distance(e, p: Sequence[float]) -> float:
    """La distance du point p à l'arête (segment ou arc) exacte."""
    if not e.est_arc:
        s = min(max(e.parametre(p), 0.0), 1.0)
        q = e.point(s)
        return math.hypot(p[0] - q[0], p[1] - q[1])
    t = math.atan2(p[1] - e.c[1], p[0] - e.c[0])
    if e.contient_angle(t, 0.0) is not None:
        return abs(math.hypot(p[0] - e.c[0], p[1] - e.c[1]) - e.r)
    return min(math.hypot(p[0] - e.a[0], p[1] - e.a[1]), math.hypot(p[0] - e.b[0], p[1] - e.b[1]))


def symetrique(modele, jusqu_a: Optional[int] = None, axe_y: float = 0.0) -> bool:
    """La matière après les opérations de rang ≤ ``jusqu_a`` (toutes par défaut) est-elle symétrique par rapport à
    l'axe vertical y = ``axe_y`` ? Vide : oui. Voir l'en-tête pour la méthode."""
    aretes = [m[0] for m in modele.arrangement.matiere(modele.expression(jusqu_a))]
    if not aretes:
        return True
    b = GP.boite(aretes)
    seuil = SYMETRIE_RELATIVE * max(b[1] - b[0], b[3] - b[2], 1e-300)
    if abs((b[0] + b[1]) - 2.0 * axe_y) > seuil:
        return False
    for e in aretes:
        for s in (0.0, 0.25, 0.5, 0.75):
            p = e.point(s)
            q = (2.0 * axe_y - p[0], p[1])
            if min(_distance(f, q) for f in aretes) > seuil:
                return False
    return True
