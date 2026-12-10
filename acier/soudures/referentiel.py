# -*- coding: utf-8 -*-
"""Le RÉFÉRENTIEL d'un cas, FIGÉ dans la note (cahier § 5, 04/12/2026) : l'édition de la norme, l'annexe nationale, les
nuances et les épaisseurs des deux pièces, f_u, β_w, γ_M2 — ce que la note doit dire pour être relue dans dix ans — et
les hypothèses de la méthode du bureau dont la source écrite manque (« à confirmer »).

Le cas garde ``referentiel`` = {"edition", "annexe"} (``depuis_json`` le complète : une note d'avant a été calculée
selon l'édition 2005) ; le reste se lit sur le cas lui-même (nuances, épaisseurs, méthode) et sur l'acier retenu
(``etat.acier_cordon``). L'édition 2024 se choisit, mais son applicabilité en Belgique dépend de l'ANB et de la stratégie
de transition (fiche NBN) : le calcul reste celui de l'édition 2005 et une RÉSERVE est ouverte (statut « à vérifier »).
Bibliothèque standard seule.
"""
import copy
from typing import Dict, List, Optional

from . import controles as CT
from . import criteres as K

EDITIONS = {"2005": "NBN EN 1993-1-8:2005 + AC:2009",
            "2024": "NBN EN 1993-1-8:2024"}
EDITION_DEFAUT = "2005"
APPLICABILITE_2024 = "applicabilité à confirmer : ANB et transition"
ANNEXES = {"ANB": "annexe nationale belge (NBN EN 1993-1-8 ANB) : γM2 = 1,25"}
ANNEXE_DEFAUT = "ANB"
DEFAUT = {"edition": EDITION_DEFAUT, "annexe": ANNEXE_DEFAUT}

# ce que le module ne couvre pas, dit clairement
HORS_DOMAINE = ("groupe non coplanaire (cordons hors d'un même plan de joint) : aucun solveur validé",
                "fatigue",
                "pièces flexibles : la répartition élastique suppose des pièces rigides")
# ce qui n'a pas pu être relu sur le texte
A_CONFIRMER = (K.SOURCE_PLAFOND,
               "édition 2024 : " + APPLICABILITE_2024 + " ; ses règles ne sont pas vérifiées ici")
# la méthode du bureau : ses hypothèses, celles sans source écrite marquées « à confirmer »
BUREAU = ({"texte": "efforts de service, non pondérés", "a_confirmer": False},
          {"texte": "k en kgf par mm de gorge et par cm de cordon (k = 100 : valeur du bureau)", "a_confirmer": True},
          {"texte": "admissible = k·g/10 N/mm² (g = 9,81 N/kg ; 10 N/kg en option, la pratique)", "a_confirmer": True})
LECTURE_INDICATIVE = ("lecture indicative de l'EC3 au niveau de service : f_vw,d/γF (γF = 1,5) — distincte de la méthode du "
                      "bureau : une division forfaitaire par 1,5 ne reconstitue pas les combinaisons de service d'un chantier")


def du_cas(cas: Dict) -> Dict:
    """Le référentiel figé d'un cas, complété par le défaut ; une édition ou une annexe inconnue est refusée."""
    ref = dict(DEFAUT, **(cas.get("referentiel") or {}))
    if ref["edition"] not in EDITIONS:
        raise ValueError(f"référentiel : édition inconnue « {ref['edition']} » ({', '.join(EDITIONS)})")
    if ref["annexe"] not in ANNEXES:
        raise ValueError(f"référentiel : annexe inconnue « {ref['annexe']} » ({', '.join(ANNEXES)})")
    return ref


def defaut() -> Dict:
    return copy.deepcopy(DEFAUT)


def controles(ref: Dict) -> List[Dict]:
    """La réserve d'une édition dont l'applicabilité n'est pas établie (l'édition 2024) : la donnée MANQUE (« à
    vérifier »), le calcul suit l'édition 2005."""
    if ref.get("edition") == "2024":
        return [CT.controle(CT.DONNEES, "edition", f"édition 2024 choisie, {APPLICABILITE_2024} — le calcul suit les règles de "
                            f"l'édition {EDITIONS[EDITION_DEFAUT]}", CT.MANQUANT, EDITIONS["2024"],
                            court=f"édition 2024 : {APPLICABILITE_2024}")]
    return []


def bloc(cas: Dict, acier: Optional[Dict], methode) -> Dict:
    """Le référentiel du RÉSULTAT : l'édition et l'annexe figées, puis ce que le calcul a pris — nuance, épaisseur et
    produit de chaque pièce, f_u et β_w de la pièce la plus faible, γM2 ; la méthode et ses hypothèses ; ce qui reste à
    confirmer et ce qui est hors du domaine."""
    ref = du_cas(cas)
    out = {"edition": ref["edition"], "texte_edition": EDITIONS[ref["edition"]], "annexe": ref["annexe"],
           "texte_annexe": ANNEXES[ref["annexe"]], "gamma_M2": float(methode.gamma_M2),
           "methode": "méthode ELS du bureau (efforts de service)" if methode.mode == K.ELS else "EC3, ELU (efforts de calcul)",
           "a_confirmer": list(A_CONFIRMER), "hors_domaine": list(HORS_DOMAINE),
           "bureau": [dict(h) for h in BUREAU], "lecture_indicative": LECTURE_INDICATIVE}
    if ref["edition"] == "2024":
        out["applicabilite"] = APPLICABILITE_2024
    if acier:
        out.update({"fu": acier["fu"], "bw": acier["bw"], "nuance_ref": acier["nuance_ref"], "piece_fu": acier["piece_fu"],
                    "pieces": {k: {"nuance": acier[k]["n"], "t": acier[k]["t"], "produit": acier[k]["produit"], "fu": acier[k]["fu"],
                                   "fy": acier[k]["fy"]} for k in ("A", "B")}})
    return out
