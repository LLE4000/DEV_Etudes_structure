# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Tableau des armatures » (31/12/2026) — ``api_web/note_planches.py``.

Une planche par repère : à gauche la nappe d'un mètre (ou les diamètres à l'échelle, pour des barres) et la disposition retenue, à
droite la section retenue face à la section requise, le tableau du bureau avec sa case marquée, puis les formules. Les nombres, les
formules et les dessins sont ceux de l'écran (``api_web/armatures.py``, ``beton/armatures``)."""
from typing import Callable, Dict, List, Optional

from beton.armatures import dessins as DS
from beton.armatures import moteur as MO
from beton.armatures import tableau as T
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI

from . import armatures as A
from . import commun as C
from . import note_planches as NP

NOTE = NP.Note("Tableau des armatures", "reperes", "aucun repère", FI.PlancheAFigures.LEGENDE_GARDE)
H_DESSIN = 260.0


def tableau(retenue: Callable[[int, str], bool]) -> Dict:
    """Le tableau du bureau ; ``retenue`` (Ø, colonne) : les cases marquées."""
    tab, colonnes = T.tableau(), [f"n{n}" for n in T.NOMBRES] + [f"e{e}" for e in T.ESPACEMENTS_FIXES]
    n, w = len(T.NOMBRES), (NP.LARGE - 50) / (len(T.NOMBRES) + len(T.ESPACEMENTS_FIXES))
    cols = FI.colonnes(NP.LARGE, ("Ø", 18, "left"), *((f"{k} barre{'s' if k > 1 else ''}", w, "right") for k in T.NOMBRES), ("kg/m", 32, "right"),
                       *(("e fixe", w, "right") for _e in T.ESPACEMENTS_FIXES))
    lignes = [[("lab", "$e$"), *(("num", e) for e in tab["espacements_n_txt"]), ("num", ""), *(("num", str(e)) for e in T.ESPACEMENTS_FIXES)]]
    for li in tab["lignes"]:
        cases = [NP.case(C.fr(v, 0), retenue(li["d"], c)) for c, v in zip(colonnes, li["barres_arrondi"] + li["fixes_arrondi"])]
        lignes.append([("lab", str(li["d"]), True), *cases[:n], ("num", li["masse_txt"]), *cases[n:]])
    pied = f"n barres : leur section en mm² ; lues par mètre, à l'espacement $e$ (cm), en mm²/m. Masse d'une barre : ρ = {C.fr(T.MASSE_VOLUMIQUE, 0)} kg/m³."
    return {"titre": T.TITRE_ECRAN, "items": [("tab", cols, lignes, pied)]}


def _planche(r: Dict, res: Dict, i: int) -> Dict:
    x, b = res["disposition"], res["besoin"]
    req, u, nom = b["As_req"], x["unite"], r.get("nom") or f"Repère {i + 1}"
    section = f"{A._As(x, req)} {u}"
    if req > 0:
        etat = NP.BANDES[C.niveau(x["taux"])]
        tete = {"titre": "Section requise", "items": [("k", 0)], "verdicts": [
            {"texte": RI.auto(f"A_s = {section} {'≥' if x['suffit'] else '<'} A_s,req = {A._req(req)} {u}"), "etat": etat, "riche": True, "cale": A._pct_txt(x["taux"])}]}
    else:
        tete = NP.retenu("Section", f"A_s · {x['nom']}", section)
    if x["mode"] == "barres":
        dispo, dessin = [("Barres", "", x["nom"], "")], NP.panneau("DIAMÈTRES À L'ÉCHELLE", (DS.diametres("note", x["d"]), 1.0), hmax=H_DESSIN)
    else:
        dispo = [("Nappe", "", x["nom"], ""), ("Jour entre barres", "", C.fr(x["jour"], 0), "mm")]
        dessin = NP.panneau("NAPPE D'UN MÈTRE", (DS.nappe("note", x["d"], x["e"], *A.nappe_txt(x)), 1.0), hmax=H_DESSIN)
    blocs = [("DISPOSITION", dispo), ("BESOIN", [("Section requise", "A_{s,req}", A._req(req), u)] if req > 0 else [("Aucune section requise", "", "", "")])]
    calculs = [{"titre": t, "items": NP.formules(li)} for t, li in A.detail(res, x)[:2]]
    dits = [a["message"] for a in res["avertissements"] if a["code"] != "insuffisante"]      # (la bande du résultat le dit)
    return NP.planche(nom, x["nom"], blocs, larges=[tete, tableau(lambda d, c: x["dans_tableau"] and (d, c) == (x["d"], x["colonne"]))], verifs=[*NP.colonnes(*([c] for c in calculs)), NP.textes("À savoir", dits)],
                      etat=NP.ETATS[C.niveau(x["taux"])] if req > 0 else "", acier=section, **dessin)


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, MO.calculer, _planche)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
