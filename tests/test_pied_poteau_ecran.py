# -*- coding: utf-8 -*-
"""Dessins et note du module pied de poteau — lot B.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : navigation, écran, source unique,
benchmark et exports, projet, étanchéité, charte ergonomique, Tableau 3.3 non conforme) sont parties avec lui ;
restent les contrôles du code que le site garde.

(28/12/2026) Cinq contrôles des parties « Projet » et « Charte ergonomique » ne tenaient pas à l'écran — ils lisaient
seulement leurs entrées dans sa session — : la ligne qui décrit un pied, le rédacteur au cartouche, les lignes
d'hypothèses de la note. Ils sont rétablis ici sur les valeurs par défaut du moteur (parties 5 et 7).

Chaque garantie rougit si on la retire :
  4. DESSINS : SVG valides (3 vues × écran/fabrication + domaine) ; la
     répartition est dessinée (zone comprimée, axe neutre, résultante,
     effort de la tige tendue) ; poignées des files et des rangées ; chaque
     cote de fabrication posée UNE fois sur la planche ; domaine : niveau 2
     (polygone) et niveau 1 (losange).
  5. NOTE : 2 pages A4 paysage sans débordement (défaut + cas figés),
     échelle normalisée, cartouche TIGES + visserie, conclusion EC3 / EC2 /
     EC2-4 avec γM0 ANB et αcc ; le rédacteur au cartouche du plan ;
     HYPOTHÈSES : les trois lignes exactes du défaut, les variantes, et sur
     les cas figés ≤ 3 lignes ≤ 110 sans segment perdu.
  7. PROJET : la ligne qui décrit un pied (profilé, platine, massif, efforts).

Lancement : python3 tests/test_pied_poteau_ecran.py
"""
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.assemblages.pied_poteau.platine_beton import (moteur,  # noqa: E402
                                                          schemas, note)
from acier.assemblages.pied_poteau.platine_beton.entrees import (FORME_RHS, TYPE_CROSSE, TYPE_ETA,  # noqa: E402
                                                                 PERIM_TOUT, MODE_COMPLET, defaults)
from acier import projet as modele  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("\n=== 4. Dessins ===")
R0 = moteur.compute(dict())
for nom, fab in (("écran", False), ("fabrication", True)):
    for f, excl in (("coupe_aa", schemas.EXCLURE_AA), ("plan", schemas.EXCLURE_PLAN), ("coupe_bb", schemas.EXCLURE_BB)):
        o = schemas.options_fabrication(excl, 12) if fab else schemas.options_ecran(R0)
        ET.fromstring(getattr(schemas, f)(R0, o).svg(identifiant="t"))
ET.fromstring(schemas.domaine(R0).svg(identifiant="d"))
chk("SVG valides (3 vues × écran/fabrication + domaine)", True)
sp = schemas.plan(R0, schemas.options_ecran(R0)).svg()
chk("vue en plan écran : zone comprimée (ct), axe neutre (an), résultante (pt), aire efficace (ae), "
    "effort des tiges tendues « T = 30,3 kN » et « T = 1,6 kN », « C = 331,9 kN »",     # (24/12/2026, la suite SUIT la raideur d'une tige ; étape 5 : au dixième)
    all(x in sp for x in ('class="ct"', 'class="an"', 'class="pt"', 'class="ae"', ">T = 30,3 kN<", ">T = 1,6 kN<", ">C = 331,9 kN<")))
chk("vue en plan écran : poignées des rangées et des files (data-action), pièces cliquables",
    all(x in sp for x in ('data-action="n_ay:+1"', 'data-action="n_ay:-1"', 'data-action="n_ax:+1"',
                          'data-group="col"', 'data-group="plate"', 'data-group="anchors"',
                          'data-group="pedestal"', 'data-group="efforts"')))
chk("vue en plan écran : les cotes de niveau 2 (pinces ex, ey ; b, h ; bande c) n'apparaissent qu'au niveau 2",
    ">ex 50<" not in sp and ">c 59,4<" not in sp and ">ex 50<" in schemas.plan(R0, schemas.options_ecran(R0, 2)).svg()
    and ">c 59,4<" in schemas.plan(R0, schemas.options_ecran(R0, 2)).svg())
se = schemas.coupe_aa(R0, schemas.options_ecran(R0)).svg()
chk("coupe A-A écran : mortier (gr), béton (be), tiges (tg), cordon (wb) et symbole « a 8 » éditable",
    all(x in se for x in ('class="gr"', 'class="be"', 'class="tg"', 'class="wb"', 'data-key="a_w"')))
f = 2.4 * 15
sa = schemas.coupe_aa(R0, schemas.options_fabrication(schemas.EXCLURE_AA, f)).svg()
sb = schemas.coupe_bb(R0, schemas.options_fabrication(schemas.EXCLURE_BB, f)).svg()
sf = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, f)).svg()
cotes = ("bp = 500", "lp = 500", "wx = 400", "wy = 400", "bc = 900", "lc = 900", "tp 25", "tg 30", "hef = 300",
         "dh 40", "ex 50", "ey 50", "b = 300", "h = 290")
planche = sa + sb + sf
doubles = [c for c in cotes if planche.count(">" + c + "<") > 1]
absentes = [c for c in cotes if planche.count(">" + c + "<") == 0]
chk("plan de principe : chaque cote posée UNE fois sur la planche (bp, lp, wx, wy, bc, lc, tp, tg, hef, dh, "
    "ex, ey, b, h)", not doubles and not absentes, f"doubles {doubles} absentes {absentes}")
chk("plan de principe : ni poignées, ni étiquette des efforts, ni cote cliquable",
    "data-action" not in planche and "data-group" not in planche and "data-key" not in planche)
dom = schemas.domaine(R0)
d2 = [p for p in dom.corps if p["t"] == "poly" and "d2" in p["cls"]]
d1 = [p for p in dom.corps if p["t"] == "poly" and "d1" in p["cls"]]
chk("domaine : polygone du niveau 2 (≥ 60 sommets), losange du niveau 1, point des efforts appliqués",
    len(d2) == 1 and len(d2[0]["pts"]) >= 60 and len(d1) == 1 and len(d1[0]["pts"]) == 4
    and any(p["t"] == "circle" and "pt" in p["cls"] for p in dom.corps))
Rr = moteur.compute(dict(forme=FORME_RHS, profil_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450, lp_u=450,
                         tp_u=20, n_ay=3, w_x=350, w_y=360, N_Ed=-150, Mx_Ed=40, My_Ed=10, Vy_Ed=30,
                         bc_u=1200, lc_u=1200, hc_u=800))
spr = schemas.plan(Rr, schemas.options_ecran(Rr)).svg()
chk("profil creux, soulèvement : vide intérieur, six tiges, quatre tiges tendues étiquetées",
    spr.count('class="bo"') == 7 and spr.count(">T = ") == 4)

# ================================================================
print("\n=== 5. Note (2 pages) ===")
# (24/12/2026, le harnais SUIT la raideur des tiges : Mx = 55 au lieu de 50 — le béton d'ancrage y dépasse encore 100 %)
R = moteur.compute(dict(id_projet="Halle A", id_rep="PP1", Mx_Ed=55))
pdf = note.generer_note(R, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026",
                            "indice": "0", "visserie": "1 rondelle + 1 écrou + contre-écrou"})
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("deux pages A4 paysage, sans débordement, échelle et disposition exposées",
    doc.page_count == 2 and not note.derniers_avertissements
    and note.derniere_echelle is not None and note.derniere_disposition is not None,
    str(note.derniers_avertissements))
t1 = doc[0].get_text(); s1 = t1.replace(" ", "").replace("\n", "")
chk("page 1 : bandeau, en-tête compact (poteau, platine, massif, tiges, efforts), hypothèses, tableaux",
    "VÉRIFIÉ" in s1 and "NONVÉRIFIÉ" not in s1 and "Poteau HEA 300 S355" in t1 and "Platine 500×500×25 S355" in t1
    and "Massif 900×900×600 C30/37 fissuré" in t1 and "Tiges 4 × M24 8.8" in t1 and "NEd 300,0 kN" in t1
    and "AireeﬃcaceEC3§6.2.5" in s1.replace("ffi", "ﬃ") or "AireefficaceEC3§6.2.5" in s1)
chk("page 1 : vue en plan (répartition), coupe A-A, domaine et conclusion EC3 / EC2 / EC2-4 (γM0 ANB, αcc)",
    "RÉPARTITION" in s1 and "COUPEA-A" in s1 and "DOMAINE(Mx,My)" in s1
    and "selonEN1993-1-8§6.2.5et§6.2.8" in s1 and "(γM0:ANBbelge;αcc=0,85)" in s1
    and "PIEDDEPOTEAUÀVÉRIFIER:bétond'ancrageà105,1%,horspérimètreEC3" in s1)       # lot B : le harnais suit
chk("page 1 : le calcul de la platine à la main (moment pris de chaque côté, section au nu, épaisseur requise) et les "
    "ancrages en information",
    "ÉPAISSEURDELAPLATINE" in s1 and "M=T·m=40,0×45,9=1,84kNm" in s1 and "mEd=∫p·sds=13,2" in s1
    and "face y=−h/2:M=ΣT·m=1,84kNm".replace(" ", "") in s1 and "Mpl=21,13kNm" in s1
    and "max(tc;tN;tM;tT;tS)=14,9mmpourtp=25mm" in s1 and "INFORMATION,HORSVERDICT" in s1)
Rc = moteur.compute(dict(perim=PERIM_TOUT, id_rep="PP1", Mx_Ed=55))
pc_ = note.generer_note(Rc, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026", "indice": "0"})
sc = pymupdf.open(stream=pc_, filetype="pdf")[0].get_text().replace(" ", "").replace("\n", "")
chk("périmètre complet : conclusion EC3 + EC2 + EC2-4, NON VÉRIFIÉ, 2 pages sans débordement",
    "NONVÉRIFIÉ" in sc and "selonEN1993-1-8§6.2.8,EN1992-1-1§6.7etEN1992-4" in sc and "HORSVERDICT" not in sc
    and not note.derniers_avertissements)
t2 = doc[1].get_text(); s2 = t2.replace(" ", "").replace("\n", "")
chk("page 2 : PLAN DE PRINCIPE, coupe A-A, vue en plan, coupe B-B, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("COUPEA-A", "VUEENPLAN", "COUPEB-B")) and "Échelle1:" in s2)
chk("page 2 : cartouche TIGES + visserie + Ø des trous + hef, PLATINE + mortier",
    "500×500×25 S355" in t2 and "par tige : 1 rondelle + 1 écrou + contre-écrou" in t2 and "trous Ø26" in t2
    and "hef 300" in t2 and "mortier 30 mm" in t2)
CAS = {"massif1400": dict(bc_u=1400, lc_u=1400, hc_u=800),
       "rhs_soul": dict(forme=FORME_RHS, profil_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450, lp_u=450, tp_u=20,
                        n_ay=3, w_x=350, w_y=360, N_Ed=-150, Mx_Ed=40, My_Ed=10, Vy_Ed=30, bc_u=1200, lc_u=1200, hc_u=800),
       "crosse": dict(typ_a=TYPE_CROSSE, hef=500, bc_u=1400, lc_u=1400, hc_u=900),
       "gros": dict(profil_c="HEB 400", bp_u=700, lp_u=800, tp_u=40, w_x=560, w_y=660, n_ay=3, ancr="M30",
                    bc_u=1600, lc_u=1800, hc_u=1000, hef=500, d_h=60, N_Ed=1200, Mx_Ed=350, My_Ed=60, Vy_Ed=150),
       "quatre_rangees": dict(n_ay=4, w_y=420, lp_u=560, bc_u=1200, lc_u=1300, hc_u=800, N_Ed=600, Mx_Ed=120),
       "N_seul": dict(Mx_Ed=0, My_Ed=0, Vy_Ed=0, bc_u=1200, lc_u=1200)}
nb = 0
for nom, cas in CAS.items():
    p = note.generer_note(moteur.compute(cas), {})
    dc = pymupdf.open(stream=p, filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements or note.derniere_echelle is None:
        nb += 1
        print("      ", nom, dc.page_count, note.derniere_echelle, note.derniers_avertissements)
chk(f"les {len(CAS)} cas figés : 2 pages, échelle trouvée, sans débordement", nb == 0, str(nb))
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) Les contrôles qui suivent vivaient dans la
# partie « Charte ergonomique », partie avec l'écran Streamlit parce que ses entrées étaient LUES dans sa session ; leur
# sujet — le cartouche et les hypothèses de la note — est du code que le site garde. Ils sont rétablis sur les valeurs par
# défaut du moteur : les mêmes entrées, les mêmes lignes attendues au caractère près. L'export texte, lui, est parti.
Rr = moteur.compute(dict(id_red="J. Dupont"))
pr = pymupdf.open(stream=note.generer_note(Rr, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026",
                                                "indice": "0"}), filetype="pdf")
chk("le rédacteur saisi est imprimé au cartouche du plan (p. 2) (amendement 3)",
    "J.Dupont" in pr[1].get_text().replace(" ", ""))
chk("HYPOTHÈSES du défaut : trois lignes exactes (charte §11), ≤ 110 caractères ; « Aire efficace EC3 §6.2.5 » gardé",
    note.lignes_hypotheses(R0) == [
        "Périmètre EN 1993-1-8 : platine, tiges, poteau, cordons, appui fjd ; béton d'ancrage EN 1992-4 en information.",
        "Aire efficace EC3 §6.2.5 : c = 59 mm, Aeff = 1294 cm², fjd = 20,4 MPa (βj 2/3) ; platine rigide, ΣT = 32 kN.",
        "Verdict niveau 1 ; tiges coulées (ψM,N = 1) ; γM0 1,00 · γM2 1,25 · γc 1,50 · γMc 1,50."],
    str(note.lignes_hypotheses(R0)))
chk("variantes : périmètre complet (ligne 1), crosse et scellée (ligne 3)",
    note.lignes_hypotheses(moteur.compute(dict(perim=PERIM_TOUT)))[0]
    == "Périmètre complet : EN 1993-1-8 et EN 1992-4, béton d'ancrage dans le verdict."
    and note.lignes_hypotheses(moteur.compute(dict(typ_a=TYPE_CROSSE)))[2]
    == "Verdict niveau 1 ; tiges à crosse (adhérence) ; γM0 1,00 · γM2 1,25 · γc 1,50 · γMc 1,50."
    and "tiges scellées (ETA)" in note.lignes_hypotheses(moteur.compute(dict(typ_a=TYPE_ETA)))[2])
pertes, trop = [], []
for nom, cas in CAS.items():
    Rc = moteur.compute(cas)
    ls = note.lignes_hypotheses(Rc)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append(nom)
    txt = " ".join(ls)
    for sg in note.segments_hypotheses(Rc):
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
chk(f"les {len(CAS)} cas figés : ≤ 3 lignes ≤ 110, aucun segment perdu (2 pages sans débordement : section 5)",
    not trop and not pertes, str([trop, pertes]))

# ================================================================
print("\n=== 7. Projet ===")
# (28/12/2026, rétabli de même) la ligne qui décrit un pied — celle de la liste du projet Streamlit, que le site écrit
# sous le titre de son premier dessin (api_web/assemblages.phrase) et au récapitulatif du document.
_ligne = modele.description(dict(defaults(), mode=MODE_COMPLET))
chk("la liste décrit un pied : profilé, platine, massif, N, Mx, My, Vy",
    _ligne.startswith("HEA 300 · platine 500×500×25 · massif 900×900")
    and "Mx = 50 kNm" in _ligne and "Vy = 40 kN" in _ligne, _ligne)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
