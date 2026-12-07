# -*- coding: utf-8 -*-
"""Fabrique de VRAIES notes .stab de la version 1, avec le code d'AVANT (révision 8fdd7c2, extraite par git archive dans
le dossier donné) : les états sont faits par l'API du site d'alors (nouvel_etat, modifier — les gestes de l'écran), le
résumé par son ``resultat``, l'enveloppe .stab par la règle de site/web/js/notes.js (exporter) ; le fichier Streamlit par
``etat.vers_json``. Les résultats du moteur d'alors (statut, taux par cas) sont écrits à côté.

    python3.12 fabriquer_v1.py <dossier du code d'avant> <dossier de sortie>
"""
import json
import os
import sys

ANCIEN, SORTIE = sys.argv[1], sys.argv[2]
os.chdir(ANCIEN)
sys.path.insert(0, ANCIEN)

from api_web import soudures as S  # noqa: E402  (le code d'avant)
from acier.soudures import etat as ET  # noqa: E402

os.makedirs(SORTIE, exist_ok=True)
T0 = 1764806400000                    # 04/12/2025, 00:00 UTC : une date fixe (le fichier est figé)


def mod(e, chemin, valeur):
    m = S.modifier(e, chemin, valeur)
    if m:
        raise RuntimeError(f"saisie refusée {chemin} = {valeur!r} : {m}")


def c8(e, elements, efforts, xR=0.0, yR=0.0, zR=0.0):
    """Le cas ouvert passé en C8 : ses cordons saisis ligne par ligne, ses efforts, son point R (les gestes de l'écran)."""
    mod(e, ["config"], "C8")
    for k in ("N", "Vx", "Vy", "Mx", "My", "Mz"):
        mod(e, ["efforts", k], efforts.get(k, 0.0))
    for k, v in (("xR", xR), ("yR", yR), ("zR", zR)):
        mod(e, ["params", k], v)
    cas = ET.cas_actif(e)
    while len(cas["params"]["elements"]) < len(elements):
        mod(e, ["params", "elements", "+"], elements[len(cas["params"]["elements"])]["type"])
        cas = ET.cas_actif(e)
    while len(cas["params"]["elements"]) > len(elements):
        mod(e, ["params", "elements", str(len(cas["params"]["elements"]) - 1), "-"], 1)
        cas = ET.cas_actif(e)
    for i, el in enumerate(elements):
        mod(e, ["params", "elements", str(i), "type"], el["type"])
        for k, v in el.items():
            if k == "type":
                continue
            if k == "troncons":
                for kk in ("n", "l"):
                    mod(e, ["params", "elements", str(i), "troncons", kk], v[kk])
            else:
                mod(e, ["params", "elements", str(i), k], v)


def cas_simple(e, cfg, params=None, efforts=None, methode=None):
    mod(e, ["config"], cfg)
    for k, v in (params or {}).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                mod(e, ["params", k, kk], vv)
        else:
            mod(e, ["params", k], v)
    for k, v in (efforts or {}).items():
        mod(e, ["efforts", k], v)
    for k, v in (methode or {}).items():
        mod(e, ["methode", k], v)


def stab(nom_fichier, e, nom):
    """L'enveloppe d'un fichier .stab (site/web/js/notes.js, exporter) autour de l'état ; le résumé du site d'alors."""
    r = S.resultat(e)
    note = {"id": nom_fichier[:12], "module": "soudures", "nom": nom, "chantier": "", "dossier": "", "indice": "A", "cree": T0,
            "modifie": T0, "etat": e, "resume": r["resume"], "vignette": ""}
    with open(os.path.join(SORTIE, nom_fichier), "w", encoding="utf-8") as f:
        f.write(json.dumps({"format": "stab", "version": 1, "note": note}, ensure_ascii=False, indent=1))
    return [{"nom": c.get("nom"), "statut": (res := ET.verifier(c))["statut"], "taux_max": res["taux_max"],
             "messages": res["messages"]} for c in e["cas"]]


resultats = {}
SEG = {"type": "segment", "x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": 5.0, "cote": 1}

# 1. le doublon du cahier : deux copies du même segment, V_y = −250 kN (63,31 % « conforme » d'alors)
e = S.nouvel_etat()
c8(e, [dict(SEG, nom="cordon 1"), dict(SEG, nom="cordon 2")], {"Vy": -250.0})
resultats["doublon.stab"] = stab("doublon.stab", e, "Doublon")

# 2. la gorge comprimée : deux lignes x = ±50, N −376,2, V_x +376,2 (108,03 % d'alors, plafond |σ⊥|)
e = S.nouvel_etat()
c8(e, [dict(SEG, x1=-50.0, x2=-50.0, nom="gauche"), dict(SEG, x1=50.0, x2=50.0, nom="droite")], {"N": -376.2, "Vx": 376.2})
resultats["compression.stab"] = stab("compression.stab", e, "Compression")

# 3. le CHS en torsion, méthode simplifiée (100,74 % « non conforme » d'alors, 24 cordes) ; un second cas : un tronçon
e = S.nouvel_etat()
cas_simple(e, "C6", {"profil": "CHS 88.9x8", "a": 4.0}, {"N": 0.0, "Vz": 0.0, "Vy": 0.0, "My": 0.0, "Mz": 0.0, "T": 10.25},
           {"ec": "simplifiee"})
S.gerer_elements(e, "ajouter")
cas_simple(e, "C6", {"profil": "CHS 88.9x8", "a": 4.0, "troncons": {"on": True, "n": 1, "l": 40.0}},
           {"N": 0.0, "Vz": 1.0, "Vy": 0.0, "My": 0.0, "Mz": 0.0, "T": 0.0}, {"ec": "simplifiee"})
resultats["tube.stab"] = stab("tube.stab", e, "Tube")

# 4. des arcs (cordes de 15° d'alors) et un segment oblique sous un moment selon son axe (0,0 % « ok » d'alors)
e = S.nouvel_etat()
c8(e, [{"type": "arc", "nom": "arc", "xc": 0.0, "yc": 0.0, "r": 44.45, "ang1": 64.21, "ang2": 115.79, "a": 4.0, "cote": 1},
       {"type": "arc", "nom": "cercle", "xc": 200.0, "yc": 0.0, "r": 50.0, "ang1": 0.0, "ang2": 360.0, "a": 5.0, "cote": 1,
        "troncons": {"n": 4, "l": 40.0}}], {"Vy": -10.0, "Mz": 1.0})
S.gerer_elements(e, "ajouter")
c8(e, [dict(SEG, x1=0.0, y1=0.0, x2=100.0, y2=100.0, nom="oblique")], {"Mx": 1.0, "My": -1.0})
resultats["arcs.stab"] = stab("arcs.stab", e, "Arcs")

# 5. une note de plusieurs gabarits et méthodes (les défauts, ELS, g = 10, tronçons, pleine pénétration)
e = S.nouvel_etat()
S.gerer_elements(e, "ajouter")
cas_simple(e, "C5", {"troncons_semelles": {"on": True, "n": 2, "l": 30.0}}, None, {"mode": "els", "g": 10.0})
S.gerer_elements(e, "ajouter")
cas_simple(e, "C6", {"jonction": "pleine"})
S.gerer_elements(e, "ajouter")
cas_simple(e, "C1", {"L_rec": 1200.0, "a": 4.0, "frontaux": 2})
S.gerer_elements(e, "ajouter")
cas_simple(e, "C7", {"penetration": "partielle", "p": 4.0})
S.gerer_elements(e, "activer", 0)
resultats["gabarits.stab"] = stab("gabarits.stab", e, "Gabarits")

# 6. le fichier JSON de l'écran Streamlit (etat.vers_json), une console C3 et un gousset C4
e = ET.nouvel_etat()
c = ET.nouveau_cas("C4")
e["cas"].append(c)
with open(os.path.join(SORTIE, "streamlit.json"), "w", encoding="utf-8") as f:
    f.write(ET.vers_json(e))
resultats["streamlit.json"] = [{"nom": c.get("nom"), "statut": (res := ET.verifier(c))["statut"], "taux_max": res["taux_max"],
                                "messages": res["messages"]} for c in e["cas"]]

with open(os.path.join(SORTIE, "resultats_v1.json"), "w", encoding="utf-8") as f:
    f.write(json.dumps({"revision": "8fdd7c2", "moteur": "acier/soudures (version 1 des notes)", "fichiers": resultats},
                       ensure_ascii=False, indent=1))
print(json.dumps({k: [(x["nom"], x["statut"], x["taux_max"]) for x in v] for k, v in resultats.items()}, ensure_ascii=False, indent=1))
