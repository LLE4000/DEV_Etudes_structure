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
tenant compte de la distance entre les plans n'est pas offerte (limite ouverte). Bibliothèque standard seule.
"""
import copy
import math
from typing import Callable, Dict, List, Optional

from . import configurations as CF
from . import controles as CT

SYMETRIE, PAR_PLAT = "symetrie", "par_plat"
MODES = {SYMETRIE: "2 plats, symétrie établie : chaque plat sous ½ F_x, ½ F_y, ½ M_z",
         PAR_PLAT: "2 plats, efforts de chaque plat"}
NOMS = ("plat avant", "plat arrière")
TOL = 1e-9


def reglage(cas: Dict) -> Optional[Dict]:
    """Le réglage « deux plats » d'un cas, ou None (un seul groupe)."""
    dp = (cas.get("params") or {}).get("deux_plats")
    return dp if isinstance(dp, dict) and dp.get("mode") else None


def _fr(x: float) -> str:
    s = f"{x:+.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "−")


def hors_plan(cas: Dict) -> Dict[str, float]:
    """Les composantes HORS du plan de symétrie du torseur total, au centre des gorges (N, N·mm) : F_z, M_x,G = M_x −
    z_R·F_y, M_y,G = M_y + z_R·F_x — elles ne dépendent pas de G quand F_z = 0 ; un torseur saisi en G : M_x, M_y."""
    e = CF.construire(cas["config"], cas["params"], cas["efforts"])["efforts"]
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


def verifier(cas: Dict, verifier_un: Callable[[Dict], Dict]) -> Dict:
    """La vérification d'un cas à deux plats (en-tête du fichier). ``verifier_un`` : ``etat.verifier`` pour un plat."""
    dp = reglage(cas)
    base = copy.deepcopy(cas)
    base["params"].pop("deux_plats", None)
    mode = dp["mode"]
    if mode not in MODES:
        res = verifier_un(base)
        return _refus(cas, res, f"deux plats : mode inconnu « {mode} » ({', '.join(MODES)})")
    if mode == SYMETRIE:
        try:
            hp = hors_plan(base)
        except (ValueError, KeyError):
            return verifier_un(base)                       # la géométrie ou les efforts sont refusés : le refus du moteur
        if not dp.get("symetrie_etablie"):
            return _refus(cas, verifier_un(base), "Partage ½ refusé : symétrie non déclarée (géométrie, chargement et rigidités) — "
                          "donner les efforts de chaque plat")
        e = CF.construire(base["config"], base["params"], base["efforts"])["efforts"]
        echF = max(1.0, math.sqrt(e.Vx ** 2 + e.Vy ** 2 + e.N ** 2))
        echM = max(1.0, math.sqrt(e.Mx ** 2 + e.My ** 2 + e.Mz ** 2) + echF * math.sqrt(sum(float(r) ** 2 for r in e.reference)))
        bornes = (("N", hp["N"], TOL * echF, 1e3, "kN"), ("M_x,G", hp["Mx_G"], TOL * echM, 1e6, "kN·m"),
                  ("M_y,G", hp["My_G"], TOL * echM, 1e6, "kN·m"))
        hors = [(nom, v / div, u) for nom, v, tol, div, u in bornes if abs(v) > tol]
        if hors:
            quoi = ", ".join(f"{n} = {_fr(v)} {u}" for n, v, u in hors)
            return _refus(cas, verifier_un(base), f"Partage ½ refusé : {quoi} sort du plan de symétrie — donner les efforts de "
                          "chaque plat")
        plat = copy.deepcopy(base)
        plat["efforts"] = {k: 0.5 * float(v or 0.0) for k, v in base["efforts"].items()}
        res = verifier_un(plat)
        res["deux_plats"] = {"mode": SYMETRIE, "libelle": MODES[SYMETRIE], "refus": None, "facteur": 0.5,
                             "total": {"efforts": dict(base["efforts"])}, "par_plat": [{"nom": "plat ×2", "efforts": dict(plat["efforts"]),
                                                                                     "statut": res["statut"], "taux_max": res["taux_max"]}],
                             "gouverne": "plat ×2"}
        return res
    plats = dp.get("plats")
    if not isinstance(plats, list) or len(plats) != 2 or not all(isinstance(p, dict) and isinstance(p.get("efforts"), dict) for p in plats):
        return _refus(cas, verifier_un(base), "Efforts de chaque plat : deux blocs attendus (" + ", ".join(NOMS) + ")")
    resultats = []
    for k, p in enumerate(plats):
        c = copy.deepcopy(base)
        c["efforts"] = {kk: float(v or 0.0) for kk, v in p["efforts"].items()}
        resultats.append((p.get("nom") or NOMS[k], c["efforts"], verifier_un(c)))
    nom_g, _, res = min(resultats, key=lambda x: (CT.GRAVITE.index(x[2]["statut"]), -(x[2]["taux_max"] or 0.0)))
    total = {}
    for _, eff, _ in resultats:
        for kk, v in eff.items():
            total[kk] = total.get(kk, 0.0) + v
    res["deux_plats"] = {"mode": PAR_PLAT, "libelle": MODES[PAR_PLAT], "refus": None, "total": {"efforts": total},
                         "par_plat": [{"nom": n, "efforts": eff, "statut": r["statut"], "taux_max": r["taux_max"]} for n, eff, r in resultats],
                         "gouverne": nom_g}
    return res
