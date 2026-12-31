# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Enrobage » (31/12/2026) — ``api_web/note_planches.py``.

Dès deux éléments, le tableau des enrobages ; puis une planche par élément : à gauche son dessin coté et ses données, à droite la
durabilité, le feu et l'enrobage retenu — le tableau de la norme avec la case lue, puis les formules. Une consultation : aucun
verdict. Les nombres, les formules et le dessin sont ceux de l'écran (``api_web/enrobage.py``, ``dessin_enrobage.py``)."""
from typing import Dict, List, Optional, Sequence

from beton.enrobage import donnees as D
from beton.enrobage import moteur as M
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI

from . import commun as C
from . import dessin_enrobage as DE
from . import enrobage as E
from . import note_planches as NP

NOTE = NP.Note("Enrobage", "elements", "aucun élément", "Enrobages nominaux : EN 1992-1-1 §4.4.1 (durabilité) et EN 1992-1-2 (feu). Valeurs ANB à valider par l'ingénieur.")
H_COUPE = 250.0


def _nom(e: Dict, i: int) -> str:
    return e.get("nom") or f"Élément {i + 1}"


def _table(entete: str, colonnes: Sequence[str], lignes: List, w: float = NP.COLONNE) -> tuple:
    """Un tableau de la norme, large de ``w`` : (sa ligne, [(sa case, retenue)])."""
    larg = (w - 46) / len(colonnes)
    cols = FI.colonnes(w, (entete, 46, "left"), *((c, larg, "right") for c in colonnes))
    return ("tab", cols, [[("lab", nom, any(on for _t, on in cases), all(on for _t, on in cases))] + [NP.case(t, on) for t, on in cases] for nom, cases in lignes])


def durabilite(res: Dict) -> Dict:
    d = res["durabilite"]
    ici = (d["classe_structurale"], d["classe_exposition"])
    table = _table("$c_{min,dur}$ (mm)", D.EXPO_CLASSES, [(s, [(str(v), (s, x) == ici) for x, v in zip(D.EXPO_CLASSES, D.C_MIN_DUR[s])]) for s in D.CLASSES_STRUCTURALES])
    return {"titre": "Durabilité — §4.4.1", "entier": 0.7, "items": [table, *NP.formules(E.calcul_dur(res)[1])]}


def table_feu(t: str, duree: str, largeur: Optional[int] = None, w: float = NP.COLONNE) -> tuple:
    """Les distances à l'axe d'un type d'élément ; la durée marquée, et la largeur quand elle est donnée."""
    if t not in D.TYPES_VARIANTES:
        tab = D.FEU_DALLE if t == "Dalle" else D.FEU_VOILE
        return _table("", D.R_LEVELS, [("$a$ (mm)", [(str(tab[r]), r == duree) for r in D.R_LEVELS])], w)
    tab = D.FEU_POUTRE if t == "Poutre" else D.FEU_POTEAU
    n = max(len(v) for v in tab.values())
    return _table("b / a (mm)", [""] * n, [
        (r, [(f"{b} / {a}", r == duree and largeur in (None, b)) for b, a in tab[r]] + [("—", False)] * (n - len(tab[r]))) for r in D.R_LEVELS], w)


def _feu(res: Dict) -> Dict:
    f = res["feu"]
    _titre, lignes, notes = E.calcul_feu(res)
    notes = notes[1:] if f["sans_valeur"] else notes              # (le résultat le dit déjà)
    return {"titre": f"Feu {f['r']} — EN 1992-1-2 {f['section']}", "entier": 0.7, 
            "items": [table_feu(res["element"]["type"], f["r"], f["b_min"]), *NP.formules(lignes), *(("pr", RI.auto(x)) for x in notes)]}


def _planche(e: Dict, res: Dict, i: int) -> Dict:
    el, f = res["element"], res["feu"]
    blocs = [("ÉLÉMENT", [("Type", "", el["type"], ""), ("Position", "", el["position"], ""), ("Barres", "Ø", str(el["diam_barre"]), "mm"),
                          ("Étrier, cadre", "Ø", str(el["diam_etrier"]), "mm")]),
             ("ENVIRONNEMENT", [("Exposition", "", el["classe_expo"], ""), ("Classe structurale", "", el["classe_struct"], ""),
                                ("Tolérance", RI.tex("Δc_dev"), str(el["delta_dev"]), "mm")] + ([("Feu", "", f["r"], "")] if f else [])
              + ([("Largeur", "b", f"≥ {f['b_min']}", "mm")] if f and f["b_min"] else []))]
    c = f"{C.nb(res['c_nom'], 1)} mm"
    titre, lignes, notes = E.calcul_retenu(res)
    deux = f and not f["sans_valeur"]
    fin = NP.retenu(titre, " = ".join(lignes[0]["parts"]) + (f" · gouverné par {E.GOUV[res['gouvernant']]}" if deux else ""), c, *([] if deux else notes))
    svg, _ = FI.lisible(lambda k: DE.coupe("note", res), NP.S.coupe_w, H_COUPE, 6.0)
    dits = [a["message"] for a in res["avertissements"] if a["code"] != "source_feu"]
    return NP.planche(_nom(e, i), f"{el['type']} · {el['classe_expo']}" + (f" · {f['r']}" if f else ""), blocs, acier=f"Enrobage {c}",
                      larges=[fin], verifs=NP.colonnes([durabilite(res)], [f and _feu(res), NP.textes("Hypothèses", dits)]),
                      **NP.panneau(E.TITRES_VUE[el["type"]].upper(), (svg, 1.0), hmax=H_COUPE))


def _recapitulatif(elements: List[Dict], rs: List[Dict]) -> Dict:
    cols = FI.colonnes(NP.PAGE, ("Élément", 170, "left"), ("Type", 60, "left"), ("Exposition", 60, "left"), ("Classe", 40, "left"), ("Barres", 40, "right"),
                       ("Étrier", 40, "right"), ("$c_{nom,dur}$ (mm)", 70, "right"), ("Feu", 40, "right"), ("$c_{nom,feu}$ (mm)", 70, "right"), ("$c_{nom}$ (mm)", 60, "right"))
    lignes = []
    for i, (e, r) in enumerate(zip(elements, rs)):
        el, f = r["element"], r["feu"]
        lignes.append([("lab", RI.auto(_nom(e, i)), True), ("lab", el["type"]), ("lab", el["classe_expo"]), ("lab", el["classe_struct"]), ("num", f"Ø{el['diam_barre']}"),
                       ("num", f"Ø{el['diam_etrier']}"), ("num", C.nb(r["c_nom_dur"], 1)), ("num", f["r"] if f else "—"),
                       ("num", C.nb(r["c_nom_feu"], 1) if f and not f["sans_valeur"] else "—"), NP.case(C.nb(r["c_nom"], 1), True)])
    return NP.planche("Tableau des enrobages", f"{len(rs)} éléments", [], verifs=[{"titre": "Enrobages nominaux", "items": [("tab", cols, lignes)]}], bande=False, n_cols=1)


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, M.calculer, _planche, _recapitulatif)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
