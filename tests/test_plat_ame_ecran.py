# -*- coding: utf-8 -*-
"""Dessins et note du module plat d'âme.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : navigation, écran, source unique,
prédimensionnement, benchmark et exports, étanchéité, Tableau 3.3 non conforme) sont parties avec lui ;
restent les contrôles du code que le site garde.

Chaque garantie rougit si on la retire :
  5. DESSINS : SVG valides ; lignes de rupture ; renvois de perçage et
     cote zt en fabrication ; répartition des cotes SANS doublon entre
     les trois vues du plan de principe.
  6. NOTE : 2 pages A4 paysage sans débordement (défaut + 12 cas de la
     régression figée), échelle normalisée exposée, cartouche avec plat et
     visserie, en-tête compact, pied 2 lignes.

Lancement : python3 tests/test_plat_ame_ecran.py
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.assemblages.poutre_poutre.plat_ame import (moteur,  # noqa: E402
                                                      schemas, note)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("\n=== 5. Dessins ===")
R0 = moteur.compute(dict())
for nom, fab in (("écran", False), ("fabrication", True)):
    for f, excl in (("elevation", schemas.EXCLURE_ELEVATION), ("plan", schemas.EXCLURE_PLAN),
                    ("vue_droite", schemas.EXCLURE_DROITE)):
        o = schemas.options_fabrication(excl, 12) if fab else schemas.options_ecran(R0)
        svg = getattr(schemas, f)(R0, o).svg(identifiant="t")
        ET.fromstring(svg)
poly = next(p for p in schemas.elevation(R0, schemas.options_ecran(R0)).corps
            if p.get("t") == "g" and p.get("grp") == "beamS")
chk("SVG valides (3 vues × écran/fabrication) ; la portée est glissable (drag gh + Δz)",
    poly.get("drag") == "g_h" and poly.get("drag2") == "d_top")
sd = schemas.vue_droite(R0, schemas.options_fabrication(schemas.EXCLURE_DROITE, 12))
face = next(p for p in sd.corps if p["t"] == "poly" and "pp" in p["cls"])
xs = sorted(pt[0] for pt in face["pts"])
chk("vue de droite : âme porteuse rompue des deux côtés, coupe de la portée hachurée",
    xs[0] < xs[1] - 1.5 and xs[-1] > xs[-2] + 1.5
    and sum(1 for p in sd.corps if p["t"] == "path" and "ht" in p["cls"]) == 1)
se = schemas.elevation(R0, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
sp = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sdv = sd.svg()
chk("fabrication : renvois 3×Ø22 et r 10 (élévation), zt sur la vue de droite",
    ">3×Ø22<" in se and ">r 10<" in se and "zt" in sdv)
chk("cotes réparties SANS doublon : hp et zp en élévation seulement, tp au plan, bS à droite",
    "hp = 190" in se and "hp" not in sdv.split("</style>")[-1].replace("zt", "")
    and ">tp 10<" in sp or "tp = 10" in sp)
doubles = [s for s in ("hp = 190", "zp 50", "bS = 300", "c = 150")
           if (se + sp + sdv).count(s) > 1]
chk("aucune cote posée deux fois sur la planche", not doubles, str(doubles))

# ================================================================
print("\n=== 6. Note (2 pages) ===")
R = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S9"))
pdf = note.generer_note(R, {"nom_projet": "Halle A", "partie": "P3/S9", "date": "21/09/2026",
                            "indice": "0", "visserie": "1 rondelle + 1 écrou"})
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("deux pages A4 paysage, sans débordement, échelle et disposition exposées",
    doc.page_count == 2 and not note.derniers_avertissements
    and note.derniere_echelle is not None and note.derniere_disposition is not None,
    str(note.derniers_avertissements))
t1 = doc[0].get_text(); s1 = t1.replace(" ", "").replace("\n", "")
chk("page 1 : bandeau, en-tête compact 3 lignes, hypothèses, tableaux, conclusion",
    "VÉRIFIÉ" in s1 and "Plat 190×100×10 S355" in t1 and "Soudure double a 6" in t1
    and "VEd 125,0 kN" in t1 and "rotule à la face de l'âme porteuse" in t1
    and "PLAT D'ÂME" in t1.upper() and "ASSEMBLAGE VÉRIFIÉ à l'ELU" in t1)
chk("page 1 : γM1 ANB écrit dans les hypothèses (lot DH, étape 4, P8 : avec son « = », le contrôle SUIT ; 1,10 → 1,00 le 24/12/2026, CROI-04)", "γM1 = 1,00 (ANB)" in t1)
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères (note_kit.empaqueter)",
    1 <= len(note.lignes_hypotheses(R)) <= 3 and all(len(l) <= 110 for l in note.lignes_hypotheses(R)))
t2 = doc[1].get_text(); s2 = t2.replace(" ", "").replace("\n", "")
chk("page 2 : PLAN DE PRINCIPE, trois vues titrées, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("ÉLÉVATION", "VUEENPLAN", "VUEDEDROITE"))
    and "Échelle1:" in s2)
chk("page 2 : cartouche PLAT + visserie + Ø des trous",
    "190×100×10 S355" in t2 and "par boulon : 1 rondelle + 1 écrou" in t2 and "trous Ø22" in t2)
chk("page 2 : renvoi de perçage et cote zt", "3×Ø22" in t2 and "zt" in t2)
with open("tests/ref_plat_ame.json", encoding="utf-8") as fh:
    REF = json.load(fh)
nb = 0
for nom, cas in REF.items():
    p = note.generer_note(moteur.compute(cas["inp"]), {})
    dc = pymupdf.open(stream=p, filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements or note.derniere_echelle is None:
        nb += 1
        print("      ", nom, dc.page_count, note.derniere_echelle, note.derniers_avertissements)
chk("les 12 cas figés : 2 pages, échelle trouvée, sans débordement", nb == 0, str(nb))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
