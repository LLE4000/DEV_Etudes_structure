# -*- coding: utf-8 -*-
"""Note et description du CALCUL MANUEL de la platine — lot D.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : ouverture, source unique, bascule de
mode, onglets, rapport de projet de Streamlit, étanchéité, charte de l'écran, Tableau 3.3 non conforme) sont
parties avec lui ; restent les contrôles du code que le site garde. Le jeu de départ est celui que l'écran
tenait après « Réinitialiser » : les défauts du moteur et le repère « A1 » (comparé clé pour clé le jour du
retrait).

Chaque garantie rougit si on la retire :
  5. NOTE PDF : 2 pages sans débordement, plan de principe à l'échelle.
  6. PROJET : la description de la liste dit un calcul manuel.
  8. NOTE (charte du 31/10/2026, §4.5) : rédacteur au cartouche ; HYPOTHÈSES ≤ 3 × 110 (défaut, variantes,
     VAL-M1 à VAL-M4) ; conclusion qui dit le critère ; le calcul à la main dit le taux du critère retenu.

Lancement : python3 tests/test_platine_manuelle_ecran.py
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.assemblages.pied_poteau.platine_beton import note  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.calcul import compute  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import note as NM, benchmark as BM  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.entrees import CRIT_EC3, APPUI_PLEIN, defaults  # noqa: E402
from acier import projet as modele  # noqa: E402
from acier.formats import F as _F, pct as _pct  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


u0 = dict(defaults(), id_rep="A1")
R0 = compute(u0)

# ================================================================
print("\n=== 5. Note PDF ===")
R = R0
pdf = note.generer_note(R, {"nom_projet": "Essai", "partie": "A1", "date": "31/10/2026", "indice": "0", "visserie": ""})
doc = pymupdf.open(stream=pdf, filetype="pdf")
p1 = doc[0].get_text()
p2 = doc[1].get_text() if doc.page_count > 1 else ""
chk("deux pages A4 paysage, sans débordement", doc.page_count == 2 and not note.derniers_avertissements,
    str(note.derniers_avertissements)[:200])
# Le peintre PDF du kit pose les glyphes un à un : pymupdf les relit séparés d'espaces — on compare sans
# espaces ni retours, comme tests/test_pied_poteau_ecran.py.
s1 = p1.replace(" ", "").replace("\n", "")
chk("page 1 : titre « calcul manuel de la platine », VÉRIFIÉ ηmax, hypothèses, les quatre critères, le calcul à la main "
    "(boulon 1 : T, appui, m), section au nu, bande au nu",
    all(x in s1 for x in ("calculmanueldelaplatine", "VÉRIFIÉηmax", "HYPOTHÈSES", "ÉPAISSEURREQUISEETSESQUATRECRITÈRES",
                          "LECALCULÀLAMAIN", "Boulon1T=", "sectionaunu", "bandeaunu")), s1[:300])
chk("page 2 : PLAN DE PRINCIPE à l'échelle, vue en plan, coupes, cartouche avec les perçages",
    all(x in p2.replace(" ", "").upper() for x in ("PLANDEPRINCIPE", "COUPEA-A", "VUEENPLAN", "ÉCHELLE"))
    and note.derniere_echelle is not None, p2[:300])

# ================================================================
print("\n=== 6. Projet ===")
desc = modele.description(u0)
chk("la liste décrit un calcul manuel : élément, platine, boulons", "calcul manuel" in desc and "HEA 300" in desc
    and "4 boulons" in desc, desc)

# ================================================================
print("\n=== 8. La note (charte §4.5, amendements 1 à 4) ===")
# --- note : rédacteur, hypothèses, conclusion
Rr = compute(dict(u0, id_red="J. Dupont"))
pr = pymupdf.open(stream=note.generer_note(Rr, {"nom_projet": "Halle A", "partie": "A1", "date": "31/10/2026",
                                                "indice": "0"}), filetype="pdf")
# (27/12/2026 : l'export texte est parti avec Streamlit ; reste le cartouche de la note)
chk("le rédacteur saisi est imprimé au cartouche du plan (p. 2) (amendement 3)",
    "J.Dupont" in pr[1].get_text().replace(" ", ""))
hyp = NM.lignes_hypotheses(R0)
chk("HYPOTHÈSES du défaut : trois lignes exactes (charte §11, CHARTE_decisions), ≤ 110 caractères",
    hyp == ["Calcul manuel — critère élastique (Von Mises ≤ fy/γM0) ; appui : bande c = 59 mm (EC3 §6.2.5).",
            "Platine rigide, lit sans traction (kc 109 N/mm³, kb 227 kN/mm) ; bras m à l'appui, cordon 9,1 mm déduit.",
            "Leff ≤ L/2 + m ; tiges, appui : information ; γM0 1,00 (ANB) · γM2 1,25 · γc 1,50 (αcc 0,85)."], str(hyp))
v_pl = NM.lignes_hypotheses(compute(dict(u0, crit=CRIT_EC3)))[0]
v_plein = NM.lignes_hypotheses(compute(dict(u0, appui=APPUI_PLEIN)))[0]
R43 = compute(dict(u0, tp_u=43, crit=CRIT_EC3))
v_43 = NM.lignes_hypotheses(R43)[0]
chk("variantes : plastique, toute la platine, bande c à trois chiffres (forme courte : sans « (EC3 §6.2.5) »)",
    v_pl == "Calcul manuel — critère plastique EN 1993-1-8 (Mpl, console élastique) ; appui : bande c = 59 mm (EC3 §6.2.5)."
    and v_plein.endswith("; appui : toute la platine (rigide).")
    and R43.c >= 99.5 and v_43.endswith("; appui : bande c = " + str(round(R43.c)) + " mm.") and len(v_43) <= 110,
    str([v_pl, v_plein, v_43]))
pertes, trop, deb = [], [], []
for c in BM.CAS:
    Rc = compute(dict(c["inp"]))
    segs = NM.segments_hypotheses(Rc)
    ls = NM.lignes_hypotheses(Rc)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append(c["id"])
    txt = " ".join(ls)
    for sg in segs:
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((c["id"], formes[-1][:30]))
    dc = pymupdf.open(stream=note.generer_note(Rc, {}), filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements:
        deb.append(c["id"])
chk("les 4 cas figés (VAL-M1 à VAL-M4) : ≤ 3 lignes ≤ 110, aucun segment perdu, note de 2 pages sans débordement",
    not trop and not pertes and not deb, str([trop, pertes, deb]))
s_el = pymupdf.open(stream=note.generer_note(R0, {}), filetype="pdf")[0].get_text().replace(" ", "").replace("\n", "")
s_pl = pymupdf.open(stream=note.generer_note(compute(dict(u0, crit=CRIT_EC3)), {}), filetype="pdf")[0].get_text() \
    .replace(" ", "").replace("\n", "")
chk("CONCLUSION de la note : elle dit le critère retenu (« selon Von Mises ≤ fy/γM0 (critère élastique) » au défaut, "
    "« selon EN 1993-1-8 §6.2.4 (tronçons en T) » en plastique)",
    "selonVonMises≤fy/γM0(critèreélastique)" in s_el and "selonEN1993-1-8§6.2.4(tronçonsenT)" not in s_el
    and "selonEN1993-1-8§6.2.4(tronçonsenT)" in s_pl)
# Le calcul à la main de la NOTE dit le taux du critère retenu (relecture du 01/11/2026) : sous le défaut
# élastique, « Boulon 1 … → FT,Rd = 149 kN (mode 2) → 26 % » et « Section … Mpl = 5,17 kNm → 47 % » contredisaient
# la table des critères (54 %). Le texte de la page est relu sans espaces (ni insécables) : « σvm=188MPa≤… ».
s_el, s_pl = s_el.replace("\xa0", ""), s_pl.replace("\xa0", "")


def segment(s, debut, fins=("Section", "Bandecomprimée", "Trous", "Épaisseurrequise")):
    """Le texte d'une ligne du calcul à la main : de ``debut`` à la ligne suivante."""
    i = s.find(debut)
    if i < 0:
        return ""
    j = min([k for k in (s.find(f, i + len(debut)) for f in fins) if k > 0] or [len(s)])
    return s[i:j]


def sans_esp(x):
    return x.replace(" ", "")


pt0, ps0 = R0.pire_tige, R0.pire_section
nb_el = segment(s_el, f"Boulon{pt0['i'] + 1}T=")
ns_el = segment(s_el, "Section" + sans_esp(ps0["nom"].replace("élément ", "É")) + ":")
chk("note, élastique : la ligne Boulon 1 dit « σvm = 129 MPa ≤ fy/γM0 = 345 MPa → 37 % » (plus « → 18 % ») et la "
    "ligne Section « σvm = 111 MPa ≤ 345 MPa → 32 % » (plus « Mpl = 5,17 kNm → »)",
    sans_esp(f"σvm = {_F(pt0['svm'], 0)} MPa ≤ fy/γM0 = {_F(R0.ck['ptl'].Rd, 0)} MPa → {_pct(pt0['eta'], 0)}") in nb_el
    and sans_esp(f"→ {_pct(pt0['T'] / pt0['FT_Rd'], 0)}") not in nb_el and "(plastique,information)" in nb_el
    and sans_esp(f"σvm = {_F(ps0['svm'], 0)} MPa ≤ {_F(R0.ck['pts'].Rd, 0)} MPa → {_pct(ps0['eta'], 0)}") in ns_el
    and sans_esp(f"Mpl = {_F(ps0['Mpl'], 2)} kNm →") not in ns_el
    and _pct(pt0["eta"], 0) == "37 %" and _pct(ps0["eta"], 0) == "32 %", nb_el + " | " + ns_el)
Rpl0 = compute(dict(u0, crit=CRIT_EC3))
ptl0 = Rpl0.pire_tige
nb_pl = segment(s_pl, f"Boulon{ptl0['i'] + 1}T=")
chk("note, plastique : la ligne Boulon 1 porte T/FT,Rd — « FT,Rd = 149 kN (mode 2) → 18 % »",
    sans_esp(f"FT,Rd = {_F(ptl0['FT_Rd'], 0)} kN (mode {str(ptl0['mode_ts']).split(' ')[0]}) → {_pct(ptl0['eta'], 0)}") in nb_pl
    and _pct(ptl0["T"] / ptl0["FT_Rd"], 0) == _pct(ptl0["eta"], 0) == "18 %" and "σvm" not in nb_pl, nb_pl)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
