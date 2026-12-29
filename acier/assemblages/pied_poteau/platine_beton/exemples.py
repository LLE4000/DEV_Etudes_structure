# -*- coding: utf-8 -*-
"""Les EXEMPLES du pied de poteau que l'écran propose de charger (rubrique « Options ») : pour chacun, son
identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs à la main,
le rejeu — est dans ``tests/bancs_assemblages/platine_beton.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
import json
import os

FICHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "docs", "validation",
                      "exemples_publies.json")


def fiches_publiees():
    """Les fiches d'exemples publiés (docs/validation/exemples_publies.json) :
    celles qui sont complètes alimentent BENCH, les autres sont listées
    « à compléter »."""
    try:
        with open(FICHES, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return list(data.get("fiches", []))


# l'identifiant, le titre et les saisies de chaque exemple : les fiches publiées complètes, puis les calculs
# à la main de la vérification complète
EXEMPLES = [dict(id=f["id"], titre=f["titre"], inp=dict(f.get("inp", {})))
            for f in fiches_publiees() if f.get("complet") and f.get("rows")] + [
    dict(id="VAL-A", titre="Cas par défaut (HEA 300, platine 500×500×25 S355, 4 × M24 8.8 en coin, C30/37, "
                           "massif 900×900×600, N = 300 kN, Mx = 50 kNm, My = 30 kNm, Vy = 40 kN)",
         inp={}),
    dict(id="VAL-B", titre="Répartition élastique de l'exemple de l'étude (grille de ressorts autonome, 24/12/2026) — massif "
                           "large, fjd = 34 MPa, c = 46 mm, kc = Ecm/(1,275·√(beff·leff)), kb = E·As/Lb par tige",
         inp=dict(bc_u=3000, lc_u=3000, hc_u=2000)),
]
