# -*- coding: utf-8 -*-
"""La dalle BIDIRECTIONNELLE dans sa note : les NIVEAUX des armatures (api_web/note_dalle.py + ndc_pdf).

(27/12/2026, migration vers le seul site, étape 3.) Cette suite pilotait l'ÉCRAN Streamlit de la dalle (les quatre
familles d'armatures à l'écran, le renfort « n barres », la migration d'un état v1, la note par le bouton de
l'application, la bascule de direction, la hauteur gouvernante) : l'écran est retiré avec l'application, ses contrôles
avec lui (docs/site/mesures/2026-12-27_retrait_streamlit.md en tient le compte) — le même moteur est tenu, pour le
site, par tests/test_dalle_moteur.py (parité gelée) et tests/test_note_dalle.py. Reste le point 5, qui ne passait pas
par l'écran : il lit la planche de la note et ``_coupe_dalle_depuis_R``, la fonction du kit que la note du site appelle.
Le numéro est celui d'avant le retrait : un contrôle gardé garde son nom.

(29/12/2026, étape 5 — la suite SUIT.) La planche venait de ``_collecter_resultats``, le second calcul de l'ancien
écran (modules/export_pdf_dalle.py), sur ses clés ``dal1_sec1_…`` : il est retiré, la note lit le moteur. Le MÊME cas
est saisi comme à l'écran du site (api_web/dalle.modifier), au jeu de pose nul qu'il avait ; la planche est celle de
``api_web.note_dalle.resultats``, la note celle de ``api_web.note_dalle.pdf``. Les contrôles et leurs noms restent.

Garantie, qui rougit si on la retire :
  5. NIVEAUX : une même couche d'armatures est au MÊME niveau dans les
     deux schémas (filante dans l'un, en points dans l'autre), et deux
     axes ne se confondent jamais (écart >= (Øa+Øb)/2) ; un renfort
     « n barres » (3 Ø12 : As = n·aire/(b/100)) posé à une DISTANCE D'AXE
     SAISIE garde ce niveau dans les deux vues et dans la note.

Lancement : python tests/test_dalle_bidir.py (depuis la racine).
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


print("=== 5. Niveaux d'armatures identiques entre les deux schémas ===")
# Le cas du retour bureau : un RENFORT Ø12 en Y inf, X différencié —
# la barre doit être au même niveau vue filante (schéma principal) et
# vue en points (schéma secondaire).
from api_web import dalle as P  # noqa: E402
from api_web import note_dalle as N  # noqa: E402
from ndc_pdf.data import _coupe_dalle_depuis_R  # noqa: E402

S0 = ["sections", 0]
e5 = P.nouvel_etat()                     # 100 × 20 cm, enrobage 3 cm, C30/37, B500, γs 1,5, principale Y
for chemin, valeur in (
        (["jeu_premier_lit"], "0"),
        (S0 + ["Mx_inf"], 28), (S0 + ["Mx_sup"], 12), (S0 + ["My_inf"], 35), (S0 + ["My_sup"], 9), (S0 + ["V"], 60),
        # renfort « n barres » (3 Ø12) posé à un niveau SAISI (8,0 cm d'axe)
        (S0 + ["faces", "inf_y", "couches", "+"], 1), (S0 + ["faces", "inf_y", "couches", 1, "dist"], "8,0"),
        (S0 + ["faces", "sup_y", "couches", 0, "treillis"], "8/8/150/150"),
        (S0 + ["faces", "sup_x", "couches", 0, "type"], "barres"), (S0 + ["faces", "sup_x", "couches", 0, "d"], 10),
        (S0 + ["faces", "sup_x", "couches", 0, "esp"], 200)):
    refus = P.modifier(e5, chemin, valeur)
    assert refus is None, (chemin, valeur, refus)
R5 = N.resultats(e5)[0]["R"]
geo5 = R5["dirs"]["y"]["geo_inf"]
chk("export : couche « n barres » = 3 Ø12 -> 339 mm²/m",
    geo5["couches"][1]["valeur"] == "3 Ø12"
    and abs(geo5["couches"][1]["As_pm"] - 339.29) < 0.5)
chk("export : niveau saisi respecté (e = 8,0 cm) et CDG pondéré",
    abs(geo5["couches"][1]["e"] - 8.0) < 1e-9
    and abs(geo5["e_cdg"] - 4.858) < 0.01)
coupe = _coupe_dalle_depuis_R(R5)
chk("cas différencié : deux schémas", len(coupe["schemas"]) == 2)
sch_p, sch_s = coupe["schemas"]
# coupe PERPENDICULAIRE : dans son schéma la direction montrée est en
# POINTS ; dans l'autre schéma elle file. Mêmes niveaux dans les deux.
for face in ("inf", "sup"):
    pp = [c["e"] for c in sch_p[f"points_{face}"]]
    fs = [c["e"] for c in sch_s[f"filants_{face}"]]
    chk(f"{face} : la dir. principale au même niveau en points (P) et filante (S)",
        pp == fs, f"{pp} vs {fs}")
    fp = [c["e"] for c in sch_p[f"filants_{face}"]]
    ps = [c["e"] for c in sch_s[f"points_{face}"]]
    chk(f"{face} : la dir. secondaire au même niveau filante (P) et en points (S)",
        fp == ps, f"{fp} vs {ps}")
# jamais poussé vers l'enrobage : niveau dessiné >= distance d'axe réelle,
# couche par couche (le renfort du retour bureau partait sous le treillis)
chk("aucune couche poussée vers l'enrobage (e dessiné >= e réel)",
    all(c["e"] >= float(g["e"]) * 10.0 - 1e-9
        for face, dk, cle in (("inf", "y", "points_inf"), ("sup", "y", "points_sup"),
                              ("inf", "x", "filants_inf"), ("sup", "x", "filants_sup"))
        for c, g in zip(sch_p[cle],
                        R5["dirs"][dk]["geo_inf" if face == "inf" else "geo_sup"]["couches"])))
# deux axes ne se confondent jamais : écart >= (Øa+Øb)/2 sur chaque face
for face in ("inf", "sup"):
    axes = sorted((c["e"], c["dia"]) for c in
                  sch_p[f"filants_{face}"] + sch_p[f"points_{face}"])
    chk(f"{face} : écart physique (Øa+Øb)/2 entre axes voisins",
        all(b[0] - a[0] >= (a[1] + b[1]) / 2.0 - 1e-9
            for a, b in zip(axes, axes[1:])),
        str(axes))
# le renfort au niveau SAISI dans les DEUX schémas (80 mm), et « n »
# transmis pour que le dessin répartisse 3 barres dans la bande
chk("schémas : renfort à 80 mm (niveau saisi) dans les deux vues",
    abs(sch_p["points_inf"][1]["e"] - 80.0) < 1e-6
    and abs(sch_s["filants_inf"][1]["e"] - 80.0) < 1e-6)
chk("schémas : n = 3 transmis au dessin (coupé dans SON schéma)",
    sch_p["points_inf"][1]["n"] == 3)
# et la note complète porte le libellé « 3 Ø12 »
t5n = pymupdf.open(stream=N.pdf(e5, {"date": "31/08/2026"}), filetype="pdf")[1].get_text()
chk("note : « 3 Ø12 » dans le détail retenu et la légende",
    t5n.count("3 Ø12") >= 2 and "1125" in t5n.replace(" ", "").replace(" ", ""))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
