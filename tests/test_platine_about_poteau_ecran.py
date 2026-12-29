# -*- coding: utf-8 -*-
"""Dessins et note du module platine d'about sur poteau.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : navigation, écran, charte, bascule «
appui », source unique, onglet Benchmark, prédimensionnement et exports, contrat du module d'écran et rapport de
projet, étanchéité, Tableau 3.3 non conforme) sont parties avec lui ; restent les contrôles du code que le
site garde.

Chaque garantie rougit si on la retire :
  6. DESSINS : les trois vues en SVG valide dans les DEUX cas d'appui, avec
     une géométrie de canevas non vide ; cotes réparties SANS doublon sur la
     planche du plan de principe.
  7. NOTE A3 (celle que le site imprime ; 29/12/2026, étape 5 — la suite SUIT : la mise en page A4 est retirée) :
     une page de calcul puis le plan de principe, sans débordement (les deux appuis + les 19 cas figés),
     HYPOTHÈSES ≤ 3 × 110, cartouche POTEAU · POUTRE avec l'appui.
  8. BANC DE VALIDATION : chaque ligne de chaque cas à son écart annoncé, le
     nombre de valeurs publiées, les vérifications sans exemple nommées.
  9 bis. Le registre déclare le module ; la description du projet lit ses profilés.

Lancement : python3 tests/test_platine_about_poteau_ecran.py
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages.poutre_poteau.platine_about_poteau import (entrees, moteur,  # noqa: E402
                                                                  schemas, note_a3 as N3)
from note_a3_lue import lire  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("\n=== 6. Dessins ===")
for nom, cas in (("aile", {}), ("âme", dict(appui=entrees.APPUI_AME, bp_u=190, p3_u=110)),
                 ("âme recoupée", dict(appui=entrees.APPUI_AME, bp_u=190, p3_u=110, profil_S="HEA 300",
                                       rec_S=145, z_C=45, hp_u=190, n1_u=3, p1_u=60, e1_u=35)),
                 ("grugée", dict(d_nt=50, d_nb=40, l_n=120, z_C=60, hp_u=240, n1_u=3)),
                 ("1 rangée", dict(n1_u=1, hp_u=180, e1_u=40, z_C=60))):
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
Ra = moteur.compute(dict(appui=entrees.APPUI_AME, bp_u=190, p3_u=110))
chk("le poteau est une PIÈCE nommée sur l'élévation et sur la vue en plan",
    any(p.get("grp") == "col" for p in schemas.elevation(R0, schemas.options_ecran(R0)).corps)
    and any(p.get("grp") == "col" for p in schemas.plan(R0, schemas.options_ecran(R0)).corps))
pl = schemas.plan(Ra, schemas.options_ecran(Ra))
chk("vue en plan, cas (b) : le poteau est en coupe HACHURÉE (la poutre arrive entre les ailes)",
    any(p.get("t") == "g" and p.get("grp") == "col"
        and any(e.get("t") == "path" and "ht" in e["cls"] for e in p["enfants"]) for p in pl.corps))
cp = schemas.coupe_aa(Ra, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
chk("coupe A-A, cas (b) : la LARGEUR DROITE entre congés est cotée (ℓ = 208 mm)",
    "208" in cp and "ℓ" in cp)
se = schemas.elevation(R0, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
sp = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sc = schemas.coupe_aa(R0, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
chk("fabrication : renvoi 8×Ø22 sur l'élévation et sur la coupe A-A",
    ">8×Ø22<" in se and ">8×Ø22<" in sc)
doubles = [s for s in ("hp = 290", "zp 40", "bS = 180", "bp = 220", "tp 10", "p3 = 140",
                       "h = 300", "b = 300", "e = 80")
           if (se + sp + sc).count(s) > 1]
chk("aucune cote posée deux fois sur la planche du plan de principe", not doubles, str(doubles))
sea = schemas.elevation(Ra, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
spa = schemas.plan(Ra, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sca = schemas.coupe_aa(Ra, schemas.options_fabrication(schemas.EXCLURE_COUPE, 12)).svg()
doubles_b = [s for s in ("hp = 290", "h = 300", "b = 300", "ℓ = 208", "p3 = 110", "j ", "rc ")
             if (sea + spa + sca).count(s) > 1]
chk("cas (b) : la largeur hP est cotée sur la vue en plan, bP sur l'élévation, chacune UNE fois",
    not doubles_b and "b = 300" in sea and "h = 300" in spa, str(doubles_b))

# ================================================================
print("\n=== 7. Note A3 ===")
Rn = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S9", id_red="J. Dupont"))
L = lire(N3, Rn, {"nom_projet": "Halle A", "partie": "P3/S9", "date": "02/11/2026",
                  "indice": "0", "visserie": "1 rondelle + 1 écrou"})
chk("A3 paysage : une page de calcul puis le plan de principe, sans débordement, échelle et disposition exposées",
    not L.defauts() and L.rendu.note.pages == 1, str(L.defauts()))
t1 = L.pages[0]; s1 = t1.replace(" ", "").replace("\n", "")
n1 = " ".join(t1.split())          # le PDF coupe les lignes : on cherche dans le texte normalisé
chk("page 1 : bandeau, en-tête compact 3 lignes, hypothèses, chapitres, conclusion",
    "VÉRIFIÉ" in s1 and "Platine 290×220×10 S355" in t1 and "Soudure double a 5" in t1
    and "VEd 200,0 kN" in t1 and "PLATINE D'ABOUT" in t1.upper()
    and "ASSEMBLAGE VÉRIFIÉ à l'ELU" in n1)
chk("page 1 : le cas d'appui est dans l'en-tête ET dans les hypothèses",
    "appui : aile du poteau" in n1 and "rotule à la face de l'aile du poteau" in n1)
chk("page 1 : le groupe CENTRÉ et le moment apporté au POTEAU sont imprimés",
    "groupe centré" in n1 and "au poteau VEd·e = 32,0 kNm" in n1)
# (29/12/2026 — la suite SUIT : la note A4 écrivait « γM0 1,00 (ANB) » à ses hypothèses ; la note A3 écrit γM0 avec sa
#  valeur au tableau des limites de calcul, et n'en répète pas l'origine — constat porté à la relecture de l'étape 7)
chk("page 1 : les limites de calcul écrivent γM0 avec sa valeur", "fy/γM0 = 355/1,00" in n1)
chk("page 1 : le groupe « Poteau porteur » EST imprimé (la platine est boulonnée)",
    "POTEAUPORTEUR" in t1.replace(" ", "").upper())
chk("page 1 : le gauge p3 est dans l'en-tête des fixations", "p3 140" in n1)
# la ligne « Notations » : elle doit TENIR sur la largeur de sa colonne
from acier.assemblages.poutre_poteau.platine_about_poteau.notation import NOTATIONS  # noqa: E402
chk("légendes de la page 1 : les lignes « Références » et « Notations » tiennent sans être coupées",
    "…" not in n1.split("Notations :")[-1]
    and "…" not in n1.split("Références :")[-1].split("Notations")[0]
    and NOTATIONS.split(" : ", 1)[1][:40] in n1, n1[-220:])
hyp = N3.TYPE.hypotheses(Rn)
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères, imprimées sur la page 1 (note_a3_mots.hypotheses)",
    1 <= len(hyp) <= 3 and all(len(l) <= 110 for l in hyp) and all(l in n1 for l in hyp),
    str([len(l) for l in hyp]))
t2 = L.plan; s2 = t2.replace(" ", "").replace("\n", "")
n2 = " ".join(t2.split())
chk("plan de principe : trois vues titrées, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("ÉLÉVATION", "VUEENPLAN", "COUPEA-A"))
    and "Échelle1:" in s2)
# les libellés du cartouche sont tracés avec un interlettrage (track) : le PDF les rend
# « P O T E A U » — on les cherche donc sans espaces
chk("plan de principe : cartouche POTEAU · POUTRE, appui, PLATINE, visserie, Ø des trous et RÉDACTEUR",
    "POTEAU·POUTRE" in s2 and "appui : aile du poteau" in n2 and "290×220×10 S355" in n2
    and "par boulon : 1 rondelle + 1 écrou" in n2 and "trous Ø22" in n2 and "J. Dupont" in n2,
    f"{'POTEAU·POUTRE' in s2} {'appui : aile du poteau' in n2} {'J. Dupont' in n2}")
Rb = moteur.compute(dict(appui=entrees.APPUI_AME, bp_u=190, p3_u=110))
Lb = lire(N3, Rb, {"date": "02/11/2026", "indice": "0"})
tb1 = " ".join(Lb.pages[0].split()); tb2 = " ".join(Lb.plan.split())
# lot de clôture (27/11/2026, L12) : le harnais suit — l'âme est vérifiée au chaînage (Check 14) ; l'alerte courte le dit
# (avant : « flexion hors plan de l'âme non vérifiée ») ; (29/12/2026) sur la note A3, elle s'écrit aux réserves de la conclusion
chk("cas (b) : la note tient, le cartouche dit « âme du poteau », le cisaillement local est dans les "
    "hypothèses et ce que la flexion hors plan devient dans les réserves de la conclusion",
    not Lb.defauts()
    and "appui : âme du poteau" in tb2
    and "Appui dans l'âme : cisaillement local un seul côté" in tb1
    and "Réserves : Appui dans l'âme : flexion hors plan vérifiée en chaînage seulement" in Lb.calc,
    f"{Lb.defauts()}")
with open("tests/ref_pac.json", encoding="utf-8") as fh:
    REF = json.load(fh)
nb, nh = 0, []
for nom, cas in REF.items():
    Rc = moteur.compute(cas["inp"])
    Lc = lire(N3, Rc)
    if Lc.defauts():
        nb += 1
        print("      ", nom, Lc.defauts())
    hc = N3.TYPE.hypotheses(Rc)
    if not (1 <= len(hc) <= 3 and all(len(l) <= 110 for l in hc)):
        nh.append(nom)
chk(f"les {len(REF)} cas figés : des pages de calcul puis le plan de principe, échelle trouvée, sans débordement",
    nb == 0 and len(REF) == 19, f"{nb} {len(REF)}")
chk("HYPOTHÈSES de tous les cas figés : ≤ 3 lignes de ≤ 110", not nh, str(nh))

# ================================================================
print("\n=== 8. Le banc de validation ===")
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) L'onglet « Benchmark » de l'écran Streamlit
# est parti, mais ces contrôles-ci ne le lisaient pas : ils rejouent le banc du module (tests/bancs_assemblages/platine_about_poteau.py, la preuve du moteur,
# que le dépôt garde). Ils sont rétablis tels quels ; la suite du moteur n'en contrôle que le statut et le pire écart.
from bancs_assemblages import platine_about_poteau as benchmark  # noqa: E402

B = benchmark.run_bench()
chk("un contrôle par cas de benchmark : chaque ligne de chaque cas est à son écart annoncé",
    all(r["st"] in ("OK", "Écart expliqué") for b in B["bench"] for r in b["rows"])
    and all(r["st"] == "OK" for c in B["valid"] for r in c["rows"]),
    str([(b["id"], r["lab"][:40], r["st"]) for b in B["bench"] for r in b["rows"]
         if r["st"] not in ("OK", "Écart expliqué")][:3]))
chk("BM1 (héritage) : les neuf valeurs publiées, pire écart 0,95 %",
    len(B["bench"][0]["rows"]) == 9 and B["worst"] <= 0.01, str(B["worst"]))
chk("sept « vérifications sans exemple publié consulté » sont nommées", len(benchmark.NOCOVER) == 7)

# ================================================================
print("\n=== 9 bis. Le registre et la description du projet ===")
# (27/12/2026, étape 3 de la migration : le contrat du module d'écran — registre.charger — et le rapport de projet de
#  Streamlit — rapport_projet.notes, generer_rapport — sont partis avec les écrans ; le rapport du site est contrôlé par
#  tests/test_note_assemblages.py et tests/test_rapport_projet.py)
from acier import registre, projet as modele  # noqa: E402

_t = registre.trouver("platine_about_poteau")
chk("le registre déclare le module DISPONIBLE, avec son court (≤ 18) et sa vignette",
    _t is not None and _t[0].id == "poutre_poteau" and _t[1].disponible
    and _t[1].court == "Platine/poteau" and len(_t[1].court) <= 18
    and 'role="img"' in _t[1].vignette)
chk("acier/projet.py:description lit profil_S et profil_P sans changement",
    modele.description(entrees.defaults()).startswith("IPE 400 sur HEB 300"),
    modele.description(entrees.defaults()))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
