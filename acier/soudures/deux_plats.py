# -*- coding: utf-8 -*-
"""DEUX PLATS, un de chaque côté de l'âme (cahier § 1, scénario 2 ; 04/12/2026). Les cordons du cas décrivent UN plat ;
``params["deux_plats"]`` dit comment les actions se partagent entre les deux — jamais de ÷ 2 implicite :

- « symetrie » (« 2 plats, symétrie établie ») : géométrie, chargement et rigidités symétriques, DÉCLARÉS
  (``symetrie_etablie``) ; les efforts saisis sont ceux du GROUPE ENTIER ; chaque plat est vérifié sous la MOITIÉ de F_x,
  F_y et M_z — ce partage n'est admis que si le torseur reste dans le plan de symétrie, F_z = M_x,G = M_y,G = 0 (au centre
  des gorges : un effort dans le plan posé à une hauteur z_R ≠ 0 fléchit hors du plan). Sinon (ou sans la déclaration) :
  REFUS du partage, statut « à corriger », il faut les actions de CHAQUE plat ;
- « par_plat » : les actions de chaque plat (``plats`` = deux blocs {"nom", "efforts"}), chacun vérifié ; le plus grave
  gouverne (``controles.GRAVITE``, puis le plus grand taux).

Le résultat porte la charge TOTALE et la charge PAR PLAT (``deux_plats``), pour l'écran, le .stab et le PDF (« actions du
groupe entier », « ½ par plat (symétrie établie) », « actions de chaque plat »). La répartition hors plan par un modèle
tenant compte de la distance entre les plans n'est pas offerte (limite ouverte).

Le partage est dit À UN SEUL ENDROIT (``partage``). « Personnaliser » le CONSOMME (``separer``, audit du 23/12/2026,
SOUD-19 et SOUD-09) : des cordons libres n'ont pas de « deux plats », la charge qu'ils montrent est celle qui se calcule —
un cas sous la moitié des efforts (symétrie établie), ou un cas par plat (efforts de chaque plat). Bibliothèque standard
seule.
"""
import copy
import math
from typing import Callable, Dict, List, Optional

from . import configurations as CF
from . import controles as CT
from . import libres as LB
from .affichage import signee

SYMETRIE, PAR_PLAT = "symetrie", "par_plat"
MODES = {SYMETRIE: "2 plats, symétrie établie : chaque plat sous ½ F_x, ½ F_y, ½ M_z",
         PAR_PLAT: "2 plats, efforts de chaque plat"}
NOMS = ("plat avant", "plat arrière")
TOL = 1e-9


class PartageRefuse(ValueError):
    """Le partage des efforts entre les deux plats n'est pas admis : son texte dit pourquoi, et ce qu'il faut donner."""


def reglage(cas: Dict) -> Optional[Dict]:
    """Le réglage « deux plats » d'un cas, ou None (un seul groupe)."""
    dp = (cas.get("params") or {}).get("deux_plats")
    return dp if isinstance(dp, dict) and dp.get("mode") else None


def un_plat(cas: Dict) -> Dict:
    """Le cas sans son réglage « deux plats » : les cordons d'UN plat (copie)."""
    c = copy.deepcopy(cas)
    c["params"].pop("deux_plats", None)
    return c


def _torseur(cas: Dict):
    """Le torseur du joint d'un cas. Celui de cordons libres ne dépend que de la charge saisie (``libres.efforts_joint``) : un
    tracé que le moteur refuse n'empêche pas de la partager."""
    if cas["config"] == "C8":
        return LB.efforts_joint(cas["params"], cas["efforts"])[0]
    return CF.construire(cas["config"], cas["params"], cas["efforts"])["efforts"]


def hors_plan(e) -> Dict[str, float]:
    """Les composantes HORS du plan de symétrie du torseur total ``e``, au centre des gorges (N, N·mm) : F_z, M_x,G = M_x −
    z_R·F_y, M_y,G = M_y + z_R·F_x — elles ne dépendent pas de G quand F_z = 0 ; un torseur saisi en G : M_x, M_y."""
    z = 0.0 if e.au_centre else float(e.reference[2])
    return {"N": float(e.N), "Mx_G": float(e.Mx) - z * float(e.Vy), "My_G": float(e.My) + z * float(e.Vx)}


def _refus(cas: Dict, base_res: Dict, texte: str) -> Dict:
    """Le partage refusé : le verdict est INTERROMPU (« à corriger »), la géométrie gardée pour le dessin."""
    from .etat import interrompre                         # (un import tardif : etat importe ce module)
    ctl = CT.controle(CT.DONNEES, "deux_plats", texte, CT.DEPASSE, "", court="partage ½ refusé : les efforts de chaque plat")
    res = interrompre(base_res, [ctl])
    res["deux_plats"] = {"mode": reglage(cas)["mode"], "libelle": MODES.get(reglage(cas)["mode"], ""), "refus": texte,
                         "total": {"efforts": dict(cas["efforts"])}, "par_plat": None, "gouverne": None,
                         "proposition": proposer_par_plat(cas)}
    return res


def proposer_par_plat(cas: Dict) -> List[Dict]:
    """Les deux blocs « efforts de chaque plat » à remplir : le moteur propose la MOITIÉ des efforts DANS le plan (cordons
    libres : V_x, V_y, M_z) et laisse à l'utilisateur le hors plan (N, M_x, M_y à zéro). Ailleurs, la moitié de chaque
    effort saisi (une proposition, jamais un calcul fait en silence)."""
    e = cas.get("efforts") or {}
    if cas.get("config") == "C8":
        moitie = {k: (0.5 * float(e.get(k, 0.0) or 0.0) if k in ("Vx", "Vy", "Mz") else 0.0) for k in ("N", "Vx", "Vy", "Mx", "My", "Mz")}
    else:
        moitie = {k: 0.5 * float(v or 0.0) for k, v in e.items()}
    return [{"nom": n, "efforts": dict(moitie)} for n in NOMS]


def partage(cas: Dict) -> List[Dict]:
    """Ce que porte CHAQUE plat : [{"nom", "efforts"}] — un bloc pour deux plats symétriques (le même plat deux fois, sous la
    MOITIÉ de chaque effort), deux blocs pour « efforts de chaque plat ». ``PartageRefuse`` : le partage n'est pas admis (son
    texte est celui de la carte) ; une autre ValueError, KeyError : la géométrie ou les efforts d'un gabarit sont refusés."""
    dp = reglage(cas)
    mode = dp["mode"]
    if mode not in MODES:
        raise PartageRefuse(f"deux plats : mode inconnu « {mode} » ({', '.join(MODES)})")
    if mode == PAR_PLAT:
        plats = dp.get("plats")
        if not isinstance(plats, list) or len(plats) != 2 or not all(isinstance(p, dict) and isinstance(p.get("efforts"), dict) for p in plats):
            raise PartageRefuse("Efforts de chaque plat : deux blocs attendus (" + ", ".join(NOMS) + ")")
        return [{"nom": p.get("nom") or NOMS[k], "efforts": {kk: float(v or 0.0) for kk, v in p["efforts"].items()}} for k, p in enumerate(plats)]
    e = _torseur(cas)
    if not dp.get("symetrie_etablie"):
        raise PartageRefuse("Partage ½ refusé : symétrie non déclarée (géométrie, chargement et rigidités) — donner les efforts de "
                            "chaque plat")
    hp = hors_plan(e)
    echF = max(1.0, math.sqrt(e.Vx ** 2 + e.Vy ** 2 + e.N ** 2))
    echM = max(1.0, math.sqrt(e.Mx ** 2 + e.My ** 2 + e.Mz ** 2) + echF * math.sqrt(sum(float(r) ** 2 for r in e.reference)))
    bornes = (("N", hp["N"], TOL * echF, 1e3, "kN"), ("M_x,G", hp["Mx_G"], TOL * echM, 1e6, "kN·m"),
              ("M_y,G", hp["My_G"], TOL * echM, 1e6, "kN·m"))
    hors = [(nom, v / div, u) for nom, v, tol, div, u in bornes if abs(v) > tol]
    if hors:
        quoi = ", ".join(f"{n} = {signee(v)} {u}" for n, v, u in hors)          # « N = +5,5 kN » (``affichage``)
        raise PartageRefuse(f"Partage ½ refusé : {quoi} sort du plan de symétrie — donner les efforts de chaque plat")
    return [{"nom": "plat ×2", "efforts": {k: 0.5 * float(v or 0.0) for k, v in cas["efforts"].items()}}]


def separer(cas: Dict) -> List[Dict]:
    """Le cas à deux plats dit SANS réglage : ce que ses cordons portent, un cas par plat différent (copies) — symétrie
    établie : un seul, sous la moitié de chaque effort ; efforts de chaque plat : deux. Même calcul qu'avant, et la charge
    montrée est la charge calculée. Avant (audit du 23/12/2026, SOUD-19), « Personnaliser » gardait le réglage caché : la
    charge saisie ensuite n'entrait pas dans le calcul (V_y −65 kN montré, 19,8 % rendus pour −32,5 ; 39,7 % sous −65).
    Le nom du cas le dit (« S1 par plat » ; « S1 avant », « S1 arrière »). ``PartageRefuse`` et les refus du moteur : ceux de
    ``partage``."""
    if not reglage(cas):
        return [copy.deepcopy(cas)]
    plats = partage(cas)
    noms = [str(p["nom"]).replace("plat ", "") for p in plats] if len(plats) > 1 else ["par plat"]
    return [dict(un_plat(cas), nom=f"{cas.get('nom') or ''} {n}".strip(), efforts=p["efforts"]) for n, p in zip(noms, plats)]


def sans_charge(res: Dict) -> bool:
    """Le résultat d'un plat dont tous les efforts sont nuls (``controles.efforts_nuls``)."""
    return any(c["cle"] == "efforts" for c in res.get("controles") or [])


def gouvernant(resultats: List[Dict]) -> int:
    """Le rang du résultat le plus grave (``controles.GRAVITE``, puis le plus grand taux) : celui du plat qui gouverne. Un plat sans
    charge ne gouverne pas un plat chargé (relecture du 24/12/2026 : « à vérifier », il cachait le taux de l'autre, « 0,0 % » au
    lieu de 47,0 %)."""
    return min(range(len(resultats)), key=lambda k: (sans_charge(resultats[k]), CT.GRAVITE.index(resultats[k]["statut"]), -(resultats[k]["taux_max"] or 0.0)))


def verifier(cas: Dict, verifier_un: Callable[[Dict], Dict]) -> Dict:
    """La vérification d'un cas à deux plats (en-tête du fichier). ``verifier_un`` : ``etat.verifier`` pour un plat."""
    mode = reglage(cas)["mode"]
    base = un_plat(cas)
    try:
        plats = partage(cas)
    except (ValueError, KeyError) as x:
        res = verifier_un(base)
        # (la géométrie ou les efforts refusés par le moteur : son refus, pas celui du partage)
        return _refus(cas, res, str(x)) if isinstance(x, PartageRefuse) and res["statut"] != CT.IMPOSSIBLE else res
    resultats = [verifier_un(dict(copy.deepcopy(base), efforts=dict(p["efforts"]))) for p in plats]
    g = gouvernant(resultats)
    res = resultats[g]
    if mode == SYMETRIE:
        if res["statut"] != CT.IMPOSSIBLE:
            res["deux_plats"] = {"mode": SYMETRIE, "libelle": MODES[SYMETRIE], "refus": None, "facteur": 0.5,
                                 "total": {"efforts": dict(base["efforts"])},
                                 "par_plat": [dict(plats[0], statut=res["statut"], taux_max=res["taux_max"])], "gouverne": plats[0]["nom"]}
        return res
    vides = [p["nom"] for p, r in zip(plats, resultats) if r is not res and sans_charge(r) and not sans_charge(res)]
    if vides and res["statut"] != CT.IMPOSSIBLE:
        res["controles"] = res["controles"] + [CT.controle(CT.DONNEES, f"efforts:{n}", f"{n} : aucune charge saisie, rien n'y est vérifié", CT.MANQUANT, court=f"{n} : aucune charge")
                                               for n in vides]
        res["statut"] = CT.statut(res["controles"], True)
        res["libelle"] = CT.LIBELLES[res["statut"]]
    total: Dict[str, float] = {}
    for p in plats:
        for kk, v in p["efforts"].items():
            total[kk] = total.get(kk, 0.0) + v
    res["deux_plats"] = {"mode": PAR_PLAT, "libelle": MODES[PAR_PLAT], "refus": None, "total": {"efforts": total},
                         "par_plat": [dict(p, statut=r["statut"], taux_max=r["taux_max"]) for p, r in zip(plats, resultats)],
                         "gouverne": plats[g]["nom"]}
    return res
