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
  5. NOTE A3 (celle que le site imprime ; 29/12/2026, étape 5 — la suite SUIT : la mise en page A4 est retirée) :
     des pages de calcul puis le plan de principe, sans débordement (défaut + cas figés),
     échelle normalisée, cartouche TIGES + visserie, conclusion EC3 / EC2 /
     EC2-4, ANB aux références et αcc aux limites ; le rédacteur au cartouche du plan ;
     HYPOTHÈSES : les trois lignes exactes du défaut, les variantes, et sur
     les cas figés ≤ 3 lignes ≤ 110 sans segment sobre perdu.
  7. PROJET : la ligne qui décrit un pied (profilé, platine, massif, efforts).

Lancement : python3 tests/test_pied_poteau_ecran.py
"""
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages import note_a3_mots as MOTS  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import (moteur,  # noqa: E402
                                                          schemas, note, note_a3 as N3)
from note_a3_lue import lire  # noqa: E402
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
print("\n=== 5. Note A3 ===")
# (24/12/2026, le harnais SUIT la raideur des tiges : Mx = 55 au lieu de 50 — le béton d'ancrage y dépasse encore 100 %)
R = moteur.compute(dict(id_projet="Halle A", id_rep="PP1", Mx_Ed=55))
L = lire(N3, R, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026",
                 "indice": "0", "visserie": "1 rondelle + 1 écrou + contre-écrou"})
chk("A3 paysage : deux pages de calcul puis le plan de principe, sans débordement, échelle et disposition exposées",
    not L.defauts() and L.rendu.note.pages == 2, str(L.defauts()))
t1 = L.pages[0]; s1 = t1.replace(" ", "").replace("\n", "")
n1 = " ".join(t1.split())          # le PDF coupe les lignes : on cherche dans le texte normalisé
colle = L.calc.replace(" ", "")    # (les titres de groupe sont tracés avec un interlettrage : on les cherche sans espaces)
# (29/12/2026 — la suite SUIT : le bandeau de la note A3 dit « À VÉRIFIER » quand le béton d'ancrage, hors périmètre,
#  dépasse 100 % ; celui de la note A4 disait « VÉRIFIÉ » et laissait l'avertissement à la conclusion)
chk("page 1 : bandeau « À VÉRIFIER » (béton d'ancrage hors périmètre au-delà de 100 %), en-tête compact (poteau, "
    "platine, massif, tiges, efforts), hypothèses",
    "ÀVÉRIFIER" in s1 and "NONVÉRIFIÉ" not in s1
    and "à vérifier : béton d'ancrage à 105,1 %, hors périmètre EC3" in n1 and "Poteau HEA 300 S355" in t1
    and "Platine 500×500×25 S355" in t1
    and "Massif 900×900×600 C30/37 fissuré" in t1 and "Tiges 4 × M24 8.8" in t1 and "NEd 300,0 kN" in t1
    and "Aire efficace EC3 §6.2.5" in n1)
chk("page 1 : vue en plan (la répartition : résultante C, tiges tendues T, axe neutre) et coupe A-A ; au pied du calcul, "
    "la conclusion EC3 et le béton d'ancrage en information ; ANB aux références, αcc aux limites",
    "VUEENPLAN" in s1 and "COUPEA-A" in s1 and "C = 340,0 kN" in n1 and "T = 34,9 kN" in n1 and " AN " in n1
    and ("PIED DE POTEAU À VÉRIFIER : béton d'ancrage à 105,1 %, hors périmètre EC3 ; vérifié à l'ELU selon "
         "EN 1993-1-8 §6.2.5 et §6.2.8 pour le reste.") in L.calc
    and "Réserves : Béton d'ancrage (EN 1992-4) donné en information, hors verdict." in L.calc
    and "ANB = annexe nationale belge" in n1 and "fcd = αcc·fck/γc = 0,85 × 30/1,50" in n1)       # lot B : le harnais suit
# (29/12/2026 — la suite SUIT : la note A4 dessinait le domaine (Mx, My) à sa page 1 ; la note A3 n'en imprime pas le
#  dessin, que l'écran garde : elle en écrit le chapitre, en information, avec son taux)
chk("le niveau 2 (domaine exact à N donné) est écrit en information, avec son taux",
    "Niveau 2 : domaine exact (information)" in L.calc and "η = MEd/MRd(φ) = 62,65/173,1 = 36,2 %" in L.calc)
chk("le calcul de la platine (débord comprimé, tronçon en T, section au nu du poteau, épaisseur requise), chapitre par "
    "chapitre, et les ancrages en information",
    {"pc", "pt", "pts", "tpq"} <= L.chapitres
    and "η = mEd/mRd = 13,18/35,94 = 36,7 %" in L.calc
    and "Mpl = 0,25·b·tp²·fy/γM0 = 0,25 × 391,9 × 25² × 345/1/10⁶ = 21,13 kNm" in L.calc
    and "η = M/Mpl = 1,836/21,13 = 8,7 %" in L.calc
    and "treq = max(tc ; tN ; tM ; tT ; tS) = max(14,93 ; 4 ; 11,63 ; 7,766 ; 7,266) = 14,93 mm" in L.calc
    and "η = treq/tp = 14,93/25 = 59,7 %" in L.calc and "ANCRAGES—INFORMATION,HORSVERDICT" in colle)
Rc = moteur.compute(dict(perim=PERIM_TOUT, id_rep="PP1", Mx_Ed=55))
Lp = lire(N3, Rc, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026", "indice": "0"})
sc = Lp.calc.replace(" ", "")
chk("périmètre complet : conclusion EC3 + EC2 + EC2-4, NON VÉRIFIÉ, sans débordement ; plus rien « hors verdict »",
    "NONVÉRIFIÉ" in Lp.pages[0].replace(" ", "").replace("\n", "")
    and "PIED DE POTEAU NON VÉRIFIÉ à l'ELU selon EN 1993-1-8 §6.2.8, EN 1992-1-1 §6.7 et EN 1992-4." in Lp.calc
    and "horsverdict" not in sc.lower() and not Lp.defauts(), str(Lp.defauts()))
t2 = L.plan; s2 = t2.replace(" ", "").replace("\n", "")
n2 = " ".join(t2.split())
chk("plan de principe : coupe A-A, vue en plan, coupe B-B, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("COUPEA-A", "VUEENPLAN", "COUPEB-B")) and "Échelle1:" in s2)
chk("plan de principe : cartouche TIGES + visserie + Ø des trous + hef, PLATINE + mortier",
    "500×500×25 S355" in n2 and "par tige : 1 rondelle + 1 écrou + contre-écrou" in n2 and "trous Ø26" in n2
    and "hef 300" in n2 and "mortier 30 mm" in n2)
CAS = {"massif1400": dict(bc_u=1400, lc_u=1400, hc_u=800),
       "rhs_soul": dict(forme=FORME_RHS, profil_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450, lp_u=450, tp_u=20,
                        n_ay=3, w_x=350, w_y=360, N_Ed=-150, Mx_Ed=40, My_Ed=10, Vy_Ed=30, bc_u=1200, lc_u=1200, hc_u=800),
       "crosse": dict(typ_a=TYPE_CROSSE, hef=500, bc_u=1400, lc_u=1400, hc_u=900),
       "gros": dict(profil_c="HEB 400", bp_u=700, lp_u=800, tp_u=40, w_x=560, w_y=660, n_ay=3, ancr="M30",
                    bc_u=1600, lc_u=1800, hc_u=1000, hef=500, d_h=60, N_Ed=1200, Mx_Ed=350, My_Ed=60, Vy_Ed=150),
       "quatre_rangees": dict(n_ay=4, w_y=420, lp_u=560, bc_u=1200, lc_u=1300, hc_u=800, N_Ed=600, Mx_Ed=120),
       "N_seul": dict(Mx_Ed=0, My_Ed=0, Vy_Ed=0, bc_u=1200, lc_u=1200)}
RCAS = {nom: moteur.compute(cas) for nom, cas in CAS.items()}
nb = 0
for nom, Rk in RCAS.items():
    Lk = lire(N3, Rk)
    if Lk.defauts():
        nb += 1
        print("      ", nom, Lk.defauts())
chk(f"les {len(CAS)} cas figés : des pages de calcul puis le plan de principe, échelle trouvée, sans débordement",
    nb == 0 and len(CAS) == 6, f"{nb} {len(CAS)}")
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) Les contrôles qui suivent vivaient dans la
# partie « Charte ergonomique », partie avec l'écran Streamlit parce que ses entrées étaient LUES dans sa session ; leur
# sujet — le cartouche et les hypothèses de la note — est du code que le site garde. Ils sont rétablis sur les valeurs par
# défaut du moteur : les mêmes entrées. L'export texte, lui, est parti.
# (29/12/2026 — la suite SUIT : ils lisent désormais la note A3 ; ses lignes d'hypothèses sont SOBRES — c, Aeff, fjd, ΣT
#  se lisent aux chapitres, γM0 et γM2 au tableau des limites)
Rr = moteur.compute(dict(id_red="J. Dupont"))
Lr = lire(N3, Rr, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026", "indice": "0"})
chk("le rédacteur saisi est imprimé à la page 1 et au cartouche du plan (amendement 3)",
    "J. Dupont" in " ".join(Lr.pages[0].split()) and "J.Dupont" in Lr.plan.replace(" ", ""))
hyp = N3.type_de(R0).hypotheses(R0)
chk("HYPOTHÈSES du défaut : trois lignes exactes, ≤ 110 caractères, imprimées sur la page 1 ; « Aire efficace EC3 §6.2.5 » gardé",
    hyp == [
        "Périmètre EN 1993-1-8 : platine, tiges, poteau, cordons, appui fjd ; béton d'ancrage EN 1992-4 en information.",
        "Aire efficace EC3 §6.2.5 (βj 2/3) ; platine rigide ; verdict niveau 1 ; tiges coulées (ψM,N = 1).",
        "γc 1,50 · γMc 1,50."]
    and all(x in " ".join(Lr.pages[0].split()) for x in hyp),
    str(hyp))


def _hyp(**entrees):
    Rv = moteur.compute(dict(**entrees))
    return N3.type_de(Rv).hypotheses(Rv)


chk("variantes : périmètre complet (ligne 1), crosse et scellée (ligne 2)",
    _hyp(perim=PERIM_TOUT)[0]
    == "Périmètre complet : EN 1993-1-8 et EN 1992-4, béton d'ancrage dans le verdict."
    and _hyp(typ_a=TYPE_CROSSE)[1]
    == "Aire efficace EC3 §6.2.5 (βj 2/3) ; platine rigide ; verdict niveau 1 ; tiges à crosse (adhérence)."
    and "tiges scellées (ETA)" in _hyp(typ_a=TYPE_ETA)[1])
pertes, trop = [], []
for nom, Rk in RCAS.items():
    ls = N3.type_de(Rk).hypotheses(Rk)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append(nom)
    txt = " ".join(ls)
    for sg in MOTS.segments_sobres(note.segments_hypotheses(Rk)):
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
chk(f"les {len(CAS)} cas figés : ≤ 3 lignes ≤ 110, aucun segment sobre perdu (pages sans débordement : ci-dessus)",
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
