# -*- coding: utf-8 -*-
"""L'assise saisie en COTE : chaque sondage calculé à SA profondeur d'assise.

Ce fichier n'est PAS une copie de l'écran Streamlit (sol/base.py, sol/theorie.py, sol/imports.py et sol/rigidite.py le
sont, et ne se modifient pas) : il porte ce que le SITE ajoute, après le premier cas réel du 02/12/2026
(docs/sol/RIGIDITE_SOL_MOTEUR.md § 11).

L'écran calcule tous les sondages d'une fondation à la MÊME profondeur d'assise D, comptée sous le terrain naturel de
chacun. Sur un terrain qui n'est pas plan, une même profondeur ne tombe pas à la même cote : sur le premier cas réel,
quatre sondages dont les surfaces s'étagent sur 38 cm — la dalle, elle, est à UNE cote — et k s'en écartait jusqu'à 7 %.
Ici l'assise est une cote, chaque sondage garde celle de son terrain, et sa profondeur d'assise en découle :
D = terrain − assise.

  1. ``profondeur`` : D d'un sondage, ou None si l'assise est au-dessus de son terrain.
  2. ``resultats`` : ce que rend rigidite.resultats_profil, chaque sondage à SA profondeur. Le calcul d'un sondage est
     celui du moteur (un passage de resultats_profil par sondage, seul) ; l'ASSEMBLAGE de l'ensemble — sondages écartés
     ou incalculables, lignes SCIA, enveloppe, profils trop courts, zonage — est refait ici : une COPIE NOMMÉE de la fin
     de resultats_profil, que tests/test_sol_cotes.py lie à l'original (à profondeurs égales, le même résultat, clé pour
     clé).

Bibliothèque standard seule.
"""
from . import rigidite as R
from . import theorie as ST


def profondeur(terrain: float, assise: float):
    """La profondeur d'assise sous un sondage dont le terrain est à la cote ``terrain`` : terrain − assise (au
    millimètre) ; None si l'assise est AU-DESSUS du terrain — la fondation n'y serait pas dans le sol."""
    d = round(float(terrain) - float(assise), 3)
    return d if d >= 0 else None


def resultats(f: dict, assises: list) -> dict:
    """``f`` : la fondation du moteur ; ``assises`` : la profondeur d'assise de chaque sondage, dans leur ordre.

    Rend le dictionnaire de rigidite.resultats_profil (mêmes clés, mêmes valeurs quand toutes les profondeurs valent
    ``f["D"]``), plus ``assises`` (la liste reçue) et, sur chaque résultat, ``D`` : sa profondeur d'assise. Les
    ``parametres`` restent ceux de la fondation (B, L, q, nappe, critère…) ; leur ``D`` est celui de ``f`` — à ne lire
    que si les profondeurs sont égales."""
    assises = [float(d) for d in assises]
    if len(assises) != len(f["sondages"]):
        raise ValueError("une profondeur d'assise par sondage")
    # ---- le moteur, un sondage à la fois, à sa profondeur
    parts = [R.resultats_profil(dict(f, D=d, sondages=[s])) for s, d in zip(f["sondages"], assises)]
    p = R.parametres(f)
    res, ecartes = [], []
    for i, part in enumerate(parts):
        for r in part["resultats"]:
            r["index"], r["D"] = i, assises[i]
            res.append(r)
        ecartes += part["ecartes"]
    out = {"parametres": p, "resultats": res, "ecartes": ecartes, "incalculables": [], "scia": [], "enveloppe": None, "courts": None,
           "zonage": [], "position": f["position"], "assises": assises}
    if not res:
        return out
    out["incalculables"] = [n for part in parts for n in part["incalculables"]]
    out["scia"] = [x for part in parts for x in part["scia"]]
    # ---- l'assemblage (la fin de rigidite.resultats_profil, sur l'ensemble des sondages)
    pos = f["position"]
    ks = [r["zones"][pos]["k_bas_MNm3"] for r in res] + [r["zones"][pos]["k_haut_MNm3"] for r in res]
    ks = [v for v in ks if v > 0]
    n_inc = len(out["incalculables"])
    lib_env = ("Enveloppe tous sondages" if not (ecartes or n_inc)
               else f"Enveloppe des {len(res) - n_inc} sondages calculés sur {len(res) + len(ecartes)}")
    if ks and max(ks) - min(ks) > 1e-6:
        out["enveloppe"] = {"libelle": lib_env, "unique": False, "k_min": min(ks), "k_max": max(ks)}
    elif ks:
        out["enveloppe"] = {"libelle": lib_env, "unique": True, "k_min": ks[0], "k_max": ks[0]}
    courts = [r for r in res if "épuisé" in r["convergence"] or "plafond" in r["convergence"]]
    if courts:
        # (le profil se saisit depuis le terrain : il doit descendre à D + 2,5·B sous CELUI du sondage le plus profond assis)
        out["courts"] = {"noms": [r["nom"] for r in courts], "manque": max(r["z_infl"] for r in courts), "B": p["B"],
                         "profondeur_conseillee": 2.5 * p["B"], "profondeur_conseillee_tn": max(r["D"] for r in courts) + 2.5 * p["B"]}
    for pz, lab in ST.POSITIONS.items():
        vals = [r["zones"][pz] for r in res]
        out["zonage"].append({"position": pz, "libelle": lab, "k_bas": min(v["k_bas_MNm3"] for v in vals),
                              "k_haut": max(v["k_haut_MNm3"] for v in vals)})
    return out
