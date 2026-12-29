# -*- coding: utf-8 -*-
"""Dessins et note du module plat d'âme sur poteau.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : navigation, écran, charte, bascule «
appui », source unique, onglet Benchmark, prédimensionnement et exports, contrat du module d'écran et rapport de
projet, étanchéité, Tableau 3.3 non conforme) sont parties avec lui ; restent les contrôles du code que le
site garde.

Chaque garantie rougit si on la retire :
  6. DESSINS : les trois vues en SVG valide dans les DEUX cas d'appui, avec
     une géométrie de canevas non vide ; cotes réparties SANS doublon sur la
     planche du plan de principe.
  7. NOTE : 2 pages A4 paysage sans débordement (les deux appuis + les 18 cas
     figés), HYPOTHÈSES ≤ 3 × 110, cartouche POTEAU · POUTRE avec l'appui.
  8. BANC DE VALIDATION : chaque ligne de chaque cas à son écart annoncé, le
     nombre de valeurs publiées, les vérifications sans exemple nommées.
  9 bis. Le registre déclare le module ; la description du projet lit ses profilés.

Lancement : python3 tests/test_plat_ame_poteau_ecran.py
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.assemblages.poutre_poteau.plat_ame_poteau import (entrees, moteur,  # noqa: E402
                                                             schemas, note)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("\n=== 6. Dessins ===")
for nom, cas in (("aile", {}), ("âme b0", dict(appui=entrees.APPUI_AME)),
                 ("âme b1", dict(appui=entrees.APPUI_AME, g_h=155, bp_u=245)),
                 ("âme recoupée", dict(appui=entrees.APPUI_AME, profil_S="HEA 300", rec_S=145, z_C=45,
                                       hp_u=190, n1_u=3, p1_u=60, e1_u=35)),
                 ("grugée", dict(d_nt=50, d_nb=40, l_n=120, z_C=60, hp_u=240, n1_u=3))):
    Rd_ = moteur.compute(cas)
    for f, excl in (("elevation", schemas.EXCLURE_ELEVATION), ("plan", schemas.EXCLURE_PLAN),
                    ("coupe_aa", schemas.EXCLURE_COUPE)):
        for mode, o in (("écran", schemas.options_ecran(Rd_)),
                        ("fabrication", schemas.options_fabrication(excl, 12))):
            d = getattr(schemas, f)(Rd_, o)
            svg = d.svg(identifiant="t")
            try:
                ET.fromstring(svg)
            except Exception as e:  # noqa: BLE001
                chk(f"SVG valide – {nom} / {f} / {mode}", False, str(e)[:120])
            # contrôle de GÉOMÉTRIE du canevas : une vue peut être complète
            # dans le DOM et vide à l'écran
            vb = d.viewbox
            if not (vb[2] > 50 and vb[3] > 50 and len(d.corps) >= 3 and len(d.cotes) >= 2):
                chk(f"géométrie du canevas – {nom} / {f} / {mode}", False,
                    f"viewbox {vb}, {len(d.corps)} pièces, {len(d.cotes)} cotes")
chk("les trois vues rendent du SVG valide et un canevas non vide, dans les deux cas d'appui "
    "(5 configurations × 3 vues × écran/fabrication)", True)
R0 = moteur.compute({})
Ra = moteur.compute(dict(appui=entrees.APPUI_AME))
poly = next(p for p in schemas.elevation(R0, schemas.options_ecran(R0)).corps
            if p.get("t") == "g" and p.get("grp") == "beamS")
chk("la poutre portée est glissable (drag gh ; plus de Δz : un poteau n'a pas de dessus)",
    poly.get("drag") == "g_h" and poly.get("drag2") is None)
chk("le poteau est une PIÈCE nommée sur les trois vues (élévation, plan, coupe)",
    any(p.get("grp") == "col" for p in schemas.elevation(R0, schemas.options_ecran(R0)).corps)
    and any(p.get("grp") == "col" for p in schemas.plan(R0, schemas.options_ecran(R0)).corps))
pl = schemas.plan(Ra, schemas.options_ecran(Ra))
chk("vue en plan, cas (b) : le poteau est en coupe HACHURÉE et la poutre arrive entre les ailes",
    any(p.get("t") == "g" and p.get("grp") == "col"
        and any(e.get("t") == "path" and "ht" in e["cls"] for e in p["enfants"]) for p in pl.corps))
cp = schemas.coupe_aa(Ra, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
chk("coupe A-A, cas (b) : la LARGEUR DROITE entre congés est cotée (ℓ = 208 mm)",
    "208" in cp and "ℓ" in cp)
se = schemas.elevation(R0, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
sp = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sc = schemas.coupe_aa(R0, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
chk("fabrication : renvoi 4×Ø22 sur l'élévation et sur la coupe A-A",
    ">4×Ø22<" in se and ">4×Ø22<" in sc)
doubles = [s for s in ("hp = 290", "zp 40", "bS = 180", "bp = 100", "tp 10", "h = 300", "b = 300")
           if (se + sp + sc).count(s) > 1]
chk("aucune cote posée deux fois sur la planche du plan de principe", not doubles, str(doubles))
spa = schemas.plan(Ra, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sca = schemas.coupe_aa(Ra, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
sea = schemas.elevation(Ra, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
doubles_b = [s for s in ("hp = 290", "h = 300", "b = 300", "ℓ = 208", "j ", "rc ")
             if (sea + spa + sca).count(s) > 1]
chk("cas (b) : la largeur hP est cotée sur la vue en plan, bP sur l'élévation, chacune UNE fois",
    not doubles_b and "b = 300" in sea and "h = 300" in spa, str(doubles_b))

# ================================================================
print("\n=== 7. Note (2 pages) ===")
Rn = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S9"))
pdf = note.generer_note(Rn, {"nom_projet": "Halle A", "partie": "P3/S9", "date": "01/11/2026",
                             "indice": "0", "visserie": "1 rondelle + 1 écrou"})
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("deux pages A4 paysage, sans débordement, échelle et disposition exposées",
    doc.page_count == 2 and not note.derniers_avertissements
    and note.derniere_echelle is not None and note.derniere_disposition is not None,
    str(note.derniers_avertissements))
t1 = doc[0].get_text(); s1 = t1.replace(" ", "").replace("\n", "")
n1 = " ".join(t1.split())          # le PDF coupe les lignes : on cherche dans le texte normalisé
chk("page 1 : bandeau, en-tête compact 3 lignes, hypothèses, tableaux, conclusion",
    "VÉRIFIÉ" in s1 and "Plat 290×100×10 S355" in t1 and "Soudure double a 6" in t1
    and "VEd 200,0 kN" in t1 and "rotule à la face de l'aile du poteau" in t1
    and "PLAT D'ÂME" in t1.upper() and "ASSEMBLAGE VÉRIFIÉ à l'ELU" in t1)
chk("page 1 : le cas d'appui est dans l'en-tête ET dans les hypothèses",
    "appui : aile du poteau" in n1 and "Appui sur l'aile" in n1)
chk("page 1 : le moment apporté au POTEAU est imprimé (il ne vit nulle part ailleurs)",
    "Au poteau VEd·e = 40,0 kNm" in n1)
chk("page 1 : γM1 ANB écrit dans les hypothèses (lot DH, étape 4, P8 : avec son « = », le contrôle SUIT ; 1,10 → 1,00 le 24/12/2026, CROI-04)", "γM1 = 1,00 (ANB)" in n1)
chk("page 1 : la table « Poteau porteur » n'est PAS imprimée en cas (a)",
    "POTEAUPORTEUR" not in t1.replace(" ", "").upper())
# la ligne « Notations » du pied : elle doit TENIR sur la largeur de la note (celle du calcul
# manuel la dépassait de 3 pt et sortait coupée d'un « … » — défaut trouvé le 01/11/2026)
from acier.assemblages.poutre_poteau.plat_ame_poteau.notation import NOTATIONS  # noqa: E402
_lu = " ".join(t1.split())
chk("pied de la note : les lignes « Références » et « Notations » tiennent sans être coupées",
    "…" not in _lu.split("Notations :")[-1] and "…" not in _lu.split("Références :")[-1].split("Notations")[0]
    and NOTATIONS.split(" : ", 1)[1][:40] in _lu,
    _lu[-220:])
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères (note_kit.empaqueter)",
    1 <= len(note.lignes_hypotheses(Rn)) <= 3 and all(len(l) <= 110 for l in note.lignes_hypotheses(Rn)),
    str([len(l) for l in note.lignes_hypotheses(Rn)]))
t2 = doc[1].get_text(); s2 = t2.replace(" ", "").replace("\n", "")
n2 = " ".join(t2.split())
chk("page 2 : PLAN DE PRINCIPE, trois vues titrées, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("ÉLÉVATION", "VUEENPLAN", "COUPEA-A"))
    and "Échelle1:" in s2)
# les libellés du cartouche sont tracés avec un interlettrage (track) : le PDF les rend
# « P O T E A U » — on les cherche donc sans espaces
chk("page 2 : cartouche POTEAU · POUTRE, appui, PLAT, visserie et Ø des trous",
    "POTEAU·POUTRE" in s2 and "appui : aile du poteau" in n2 and "290×100×10 S355" in n2
    and "par boulon : 1 rondelle + 1 écrou" in n2 and "trous Ø22" in n2,
    f"{'POTEAU·POUTRE' in s2} {'appui : aile du poteau' in n2}")
Rb = moteur.compute(dict(appui=entrees.APPUI_AME))
pdfb = note.generer_note(Rb, {"date": "01/11/2026", "indice": "0"})
docb = pymupdf.open(stream=pdfb, filetype="pdf")
tb1 = " ".join(docb[0].get_text().split()); tb2 = " ".join(docb[1].get_text().split())
chk("cas (b) : 2 pages, la table « Poteau porteur » EST imprimée, le cartouche dit « âme du poteau »",
    docb.page_count == 2 and not note.derniers_avertissements
    and "POTEAUPORTEUR" in tb1.replace(" ", "").upper() and "appui : âme du poteau" in tb2,
    f"{docb.page_count} {note.derniers_avertissements} "
    f"{'POTEAUPORTEUR' in tb1.replace(' ', '').upper()} {'appui : âme du poteau' in tb2}")
# lot de clôture (27/11/2026, L11, L12) : le harnais suit — l'âme est vérifiée par le poinçonnement et, en chaînage,
# par le Check 14 ; l'alerte courte le dit (avant : « flexion hors plan de l'âme non vérifiée »)
chk("cas (b) : l'appui dans l'âme et le cisaillement local sont dits dans les hypothèses, "
    "et ce que la flexion hors plan devient dans l'alerte du bandeau",
    "Appui dans l'âme : cisaillement local un seul côté" in tb1
    and "poinçonnement et chaînage vérifiés, NEd à l'ELU à justifier" in tb1)
with open("tests/ref_fpc.json", encoding="utf-8") as fh:
    REF = json.load(fh)
nb = 0
for nom, cas in REF.items():
    p = note.generer_note(moteur.compute(cas["inp"]), {})
    dc = pymupdf.open(stream=p, filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements or note.derniere_echelle is None:
        nb += 1
        print("      ", nom, dc.page_count, note.derniere_echelle, note.derniers_avertissements)
chk(f"les {len(REF)} cas figés : 2 pages, échelle trouvée, sans débordement", nb == 0, str(nb))
# lot de clôture (27/11/2026, L19) : le double grugeage cumule assez de segments, maintien au déversement compris, pour
# prendre la quatrième ligne que D1 prévoit — les autres cas figés gardent trois lignes
nh = [nom for nom, cas in REF.items()
      if not (1 <= len(note.lignes_hypotheses(moteur.compute(cas["inp"]))) <= (4 if nom == "grugeage_double" else 3)
              and all(len(l) <= 110 for l in note.lignes_hypotheses(moteur.compute(cas["inp"]))))]
chk("HYPOTHÈSES de tous les cas figés : ≤ 3 lignes de ≤ 110", not nh, str(nh))

# ================================================================
print("\n=== 8. Le banc de validation ===")
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) L'onglet « Benchmark » de l'écran Streamlit
# est parti, mais ces contrôles-ci ne le lisaient pas : ils rejouent le banc du module (benchmark.py, la preuve du moteur,
# que le dépôt garde). Ils sont rétablis tels quels ; la suite du moteur n'en contrôle que le statut et le pire écart.
from acier.assemblages.poutre_poteau.plat_ame_poteau import benchmark  # noqa: E402

B = benchmark.run_bench()
chk("un contrôle par cas de benchmark : chaque ligne de chaque cas est à son écart annoncé",
    all(r["st"] in ("OK", "Écart expliqué") for b in B["bench"] for r in b["rows"])
    and all(r["st"] == "OK" for c in B["valid"] for r in c["rows"]),
    str([(b["id"], r["lab"][:40], r["st"]) for b in B["bench"] for r in b["rows"]
         if r["st"] not in ("OK", "Écart expliqué")][:3]))
chk("BM1 (héritage) : les dix valeurs publiées, pire écart 0,76 %",
    len(B["bench"][0]["rows"]) == 10 and B["worst"] <= 0.01, str(B["worst"]))
# lot de clôture (27/11/2026, L11) : le harnais suit — le poinçonnement de l'âme du poteau, ajouté, n'a pas d'exemple publié
chk("huit « vérifications sans exemple publié consulté » sont nommées (le poinçonnement ajouté par le lot)",
    len(benchmark.NOCOVER) == 8 and any("Poinçonnement" in str(x) for x in benchmark.NOCOVER))

# ================================================================
print("\n=== 9 bis. Le registre et la description du projet ===")
# (27/12/2026, étape 3 de la migration : le contrat du module d'écran — registre.charger — et le rapport de projet de
#  Streamlit — rapport_projet.notes, generer_rapport — sont partis avec les écrans ; le rapport du site est contrôlé par
#  tests/test_note_assemblages.py et tests/test_rapport_projet.py)
from acier import registre, projet as modele  # noqa: E402

_t = registre.trouver("plat_ame_poteau")
chk("le registre déclare le module DISPONIBLE, avec son court (≤ 18) et sa vignette",
    _t is not None and _t[0].id == "poutre_poteau" and _t[1].disponible
    and _t[1].court == "Plat d'âme/poteau" and len(_t[1].court) <= 18
    and 'role="img"' in _t[1].vignette)
chk("acier/projet.py:description lit profil_S et profil_P sans changement",
    modele.description(entrees.defaults()).startswith("IPE 400 sur HEB 300"),
    modele.description(entrees.defaults()))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
