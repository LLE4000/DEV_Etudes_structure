# -*- coding: utf-8 -*-
"""LES FORMULES D'UNE SECTION EN BÉTON ARMÉ que la dalle, la prédalle et la poutre écrivent de la même façon : leurs
données, l'effort saisi, les sections d'armatures minimales et maximales (30/12/2026 : chaque module portait la sienne).
Un fichier VERSIONNÉ, et non ``commun.py`` : une formule affichée compte dans l'empreinte de chaque module qui l'écrit.
"""
from typing import Dict, List, Optional

from .commun import nb


def donnee(x: Optional[float]) -> str:
    """Une DONNÉE d'une formule (effort, dimension, coefficient) écrite sans la dénaturer : 12,96 reste 12,96, 0,1709 reste
    0,1709, 200 reste 200 ; seules les grandeurs calculées longues (f_yd = 333,33…) sont arrondies."""
    return "—" if x is None else nb(round(x, 1), 1) if abs(x) >= 100 else nb(round(x, 2), 2) if abs(x) >= 10 else nb(round(x, 4), 4)


def effort_saisi(x: Optional[float]) -> str:
    """Un EFFORT SAISI (M, V de la section) dans une formule : tel que saisi, sans séparateur de milliers comme les autres
    valeurs de la ligne (« 120,125 × 10⁶ », jamais « 120,1 » — lot DH, étape 4, K5.3c)."""
    return "—" if x is None else nb(x, 3)


def fx_armatures(k: str, t: Dict, mm2) -> Optional[List[str]]:
    """Les formules des sections d'armatures minimales et maximales, écrites de la même façon par la dalle, la prédalle et la
    poutre : [symbole, expression, valeurs] ; ``t`` : les termes de la formule ``k`` du moteur ; ``mm2`` : l'écriture d'une
    section (mm²). None pour une autre formule."""
    v = donnee
    if k == "As_min_ec":
        return ["A_s,min,EC", "0,26·f_ctm / f_yk·b·h", f"0,26 × {v(t['fctm'])} / {v(t['fyk'])} × {v(t['b'])} × {v(t['h'])}"]
    if k == "As_min_plancher":
        return ["A_s,min,pl", "0,0013·b·h", f"0,0013 × {v(t['b'])} × {v(t['h'])}"]
    if k == "As_min_opposee":
        return ["A_s,min,opp", "0,25·A_s,req,opp", f"0,25 × {mm2(t['As_req_opp'])}"]
    if k == "As_min":
        return ["A_s,min", "max(A_s,min,EC ; A_s,min,pl ; A_s,min,opp)",
                f"max({mm2(t['As_min_ec'])} ; {mm2(t['As_min_plancher'])} ; {mm2(t['As_min_opposee'])})"]
    if k == "besoin":
        return ["A_s,nécessaire", "max(A_s,req ; A_s,min)", f"max({mm2(t['As_req'])} ; {mm2(t['As_min'])})"]
    if k == "As_max":
        return ["A_s,max", "0,04·b·h", f"0,04 × {v(t['b'])} × {v(t['h'])}"]
    return None
