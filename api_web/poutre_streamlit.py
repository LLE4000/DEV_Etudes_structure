# -*- coding: utf-8 -*-
"""Les VALEURS de l'ancien écran pour une poutre du site (``beton/poutre``, normalisée) : les clés ``b<i>_…`` et
``b<i>_sec<j>_…`` que l'écran Streamlit ``modules/poutre.py`` tenait en mémoire.

``valeurs(poutre)`` : ce que cet écran aurait eu en mémoire — la note PDF du site (api_web/note_poutre.py) le donne au
générateur validé de la note (``modules/export_pdf.py``), qui lit ces clés.

Le sens inverse — ouvrir sur le site un fichier « poutre_ba.json » de l'ancienne application — est retiré (migration,
étape 4, 28/12/2026 : décision du propriétaire).
"""
from typing import Dict, List, Tuple

from beton.poutre import entree as EN
from beton.poutre import moteur as MO

TYPES_LIGNE = {"etrier": "Étrier (2 brins)", "epingle": "Épingle (1 brin)"}   # les libellés du module (_brins_from_type)


def _ks(base: str, bid: int, sid: int) -> str:
    return f"b{bid}_sec{sid}_{base}"


def valeurs(p: Dict, bid: int = 1) -> Tuple[List[Dict], Dict]:
    """(beams, values) de l'écran Streamlit pour UNE poutre NORMALISÉE du site (``bid`` : son numéro dans la note).

    La position de CHAQUE lit passe par les surcharges de l'écran (enrob_calc_*_override, dist_*_l*_override) avec l'axe
    de calcul du moteur du site (règle du 13/11/2026, beton/position.py) ; les centres de gravité imposés par ycdg_* ; les barres entourées
    d'un cadre partiel par shear_line*_from / _to (celles que le moteur a retenues)."""
    calc = MO.verifier(p)
    v = {"gamma_s": p["gamma_s"], "jeu_enrobage_cm": p["jeu_premier_lit"], "jeu_entre_lits_cm": p["jeu_entre_lits"],
         "techno_d_mm": p.get("peau_d") or EN.DEFAUTS_DETAIL["peau_d"],
         "techno_s_max_cm": p.get("peau_smax") or EN.DEFAUTS_DETAIL["peau_smax"],
         f"meta_beam_nom_{bid}": p.get("nom") or f"Poutre {bid}",
         f"b{bid}_beton": p["beton"], f"b{bid}_fyk": p["fyk"], f"b{bid}_b": p["b"], f"b{bid}_h": p["h"],
         f"b{bid}_enrobage_beton": p["enrobage"]}
    sections = []
    for j, (s, rs) in enumerate(zip(p["sections"], calc["sections"])):
        sid = j + 1
        sections.append({"id": sid, "nom": s["nom"]})
        v[f"meta_b{bid}_nom_{sid}"] = s["nom"]
        for k in ("M_inf", "M_sup", "V"):
            v[_ks(k, bid, sid)] = s[k]
        for face in ("inf", "sup"):
            v[_ks(f"nlits_{face}", bid, sid)] = len(s[face])
            for i, (lit, geo) in enumerate(zip(s[face], rs["geometrie"][face]["lits"]), start=1):
                suf = "" if i == 1 else f"_l{i}"
                v[_ks(f"n_as_{face}{suf}", bid, sid)] = lit["n"]
                v[_ks(f"ø_as_{face}{suf}", bid, sid)] = lit["d"]
                # chaque lit passe par la surcharge de l'écran avec l'axe de CALCUL du moteur du site (la règle de
                # position du 13/11/2026, beton/position.py : jeu de pose et arrondi) — le générateur ne refait plus
                # la position d'un lit par sa règle d'avant (_auto_dist_lit)
                cle = f"enrob_calc_{face}" if i == 1 else f"dist_{face}_l{i}"
                v[_ks(f"{cle}_override", bid, sid)] = True
                v[_ks(cle, bid, sid)] = geo["distance"]
            yG = s[f"yG_{face}"]
            v[_ks(f"ycdg_auto_{face}", bid, sid)] = yG is None
            v[_ks(f"ycdg_{face}", bid, sid)] = "" if yG is None else repr(float(yG))
        v[_ks("shear_n_lines", bid, sid)] = len(s["etriers"])
        for i, (e, cd) in enumerate(zip(s["etriers"], rs["geometrie"]["etriers"]["cadres"])):
            v[_ks(f"shear_line{i}_type", bid, sid)] = TYPES_LIGNE[e["type"]]
            v[_ks(f"shear_line{i}_d", bid, sid)] = e["d"]
            if e["type"] == "epingle":
                v[_ks(f"shear_line{i}_from", bid, sid)] = cd["de"]
                v[_ks(f"shear_line{i}_to", bid, sid)] = cd["de"]
            elif not cd["complet"]:
                v[_ks(f"shear_line{i}_from", bid, sid)] = cd["de"]
                v[_ks(f"shear_line{i}_to", bid, sid)] = cd["a"]
        v[_ks("shear_pas", bid, sid)] = s["pas"]
    return [{"id": bid, "nom": p.get("nom") or f"Poutre {bid}", "sections": sections}], v
