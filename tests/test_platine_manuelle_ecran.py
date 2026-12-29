# -*- coding: utf-8 -*-
"""Note et description du CALCUL MANUEL de la platine — lot D.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : ouverture, source unique, bascule de
mode, onglets, rapport de projet de Streamlit, étanchéité, charte de l'écran, Tableau 3.3 non conforme) sont
parties avec lui ; restent les contrôles du code que le site garde. Le jeu de départ est celui que l'écran
tenait après « Réinitialiser » : les défauts du moteur et le repère « A1 » (comparé clé pour clé le jour du
retrait).

Chaque garantie rougit si on la retire :
  5. NOTE A3 (celle que le site imprime ; 29/12/2026, étape 5 — la suite SUIT : la mise en page A4 est retirée) :
     une page de calcul puis le plan de principe, sans débordement, à l'échelle.
  6. PROJET : la description de la liste dit un calcul manuel.
  8. NOTE (charte du 31/10/2026, §4.5) : rédacteur au cartouche ; HYPOTHÈSES ≤ 3 × 110 (défaut, variantes,
     VAL-M1 à VAL-M4) ; conclusion qui dit le critère ; le calcul de la platine dit le taux du critère retenu.

Lancement : python3 tests/test_platine_manuelle_ecran.py
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages import note_a3_mots as MOTS  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import note_a3 as N3  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.calcul import compute  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import note as NM  # noqa: E402
from bancs_assemblages import platine_manuelle as BM  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.entrees import CRIT_EC3, APPUI_PLEIN, defaults  # noqa: E402
from acier import projet as modele  # noqa: E402
from acier.formats import F as _F, pct as _pct  # noqa: E402
from note_a3_lue import lire  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


u0 = dict(defaults(), id_rep="A1")
R0 = compute(u0)

# ================================================================
print("\n=== 5. Note A3 ===")
R = R0
L = lire(N3, R, {"nom_projet": "Essai", "partie": "A1", "date": "31/10/2026", "indice": "0", "visserie": ""})
chk("A3 paysage : une page de calcul puis le plan de principe, sans débordement",
    not L.defauts() and L.rendu.note.pages == 1, str(L.defauts())[:200])
# Les titres de la colonne du dessin sont tracés avec un interlettrage : on compare sans espaces ni retours, comme
# tests/test_pied_poteau_ecran.py.
s1 = L.pages[0].replace(" ", "").replace("\n", "")
# (29/12/2026 — la suite SUIT : la note A4 rangeait « L'ÉPAISSEUR REQUISE ET SES QUATRE CRITÈRES » et « LE CALCUL À LA
#  MAIN » dans deux tableaux ; la note A3 en fait des chapitres, écrits par le moteur)
chk("page 1 : titre « calcul manuel de la platine », VÉRIFIÉ ηmax, hypothèses ; l'épaisseur requise et ses quatre "
    "critères, puis le calcul chapitre par chapitre (boulon 1 : bras m, section au nu, bande au nu)",
    all(x in s1 for x in ("calculmanueldelaplatine", "VÉRIFIÉηmax", "HYPOTHÈSES"))
    and {"tpq", "ptl", "pts", "pc"} <= L.chapitres
    and "treq = max(tT ; tS ; tc ; tb) = max(17,38 ; 16,34 ; 14,28 ; 4) = 17,38 mm" in L.calc
    and "Boulon 1 :" in L.calc and "m = 65,28 mm (de la tige à l'appui, cordon déduit)" in L.calc
    and "Tendue — section au nu de la paroi" in L.calc and "Comprimée — bande au nu de la face" in L.calc, s1[:300])
chk("dernière page : PLAN DE PRINCIPE à l'échelle, vue en plan, coupes, cartouche avec les perçages",
    all(x in L.plan.replace(" ", "").upper() for x in ("PLANDEPRINCIPE", "COUPEA-A", "VUEENPLAN", "COUPEB-B", "ÉCHELLE1:",
                                                       "PERÇAGESCOTÉSDEPUISLESBORDS"))
    and L.rendu.plan.echelle is not None, L.plan[:300])

# ================================================================
print("\n=== 6. Projet ===")
desc = modele.description(u0)
chk("la liste décrit un calcul manuel : élément, platine, boulons", "calcul manuel" in desc and "HEA 300" in desc
    and "4 boulons" in desc, desc)

# ================================================================
print("\n=== 8. La note (charte §4.5, amendements 1 à 4) ===")
# --- note : rédacteur, hypothèses, conclusion
# (29/12/2026 — la suite SUIT : ces contrôles lisent la note A3 ; ses lignes d'hypothèses sont SOBRES — γM0 et γM2 se
#  lisent au tableau des limites, « fy/γM0 = 345/1,00 » et « fu/γM2 = 470/1,25 »)
Rr = compute(dict(u0, id_red="J. Dupont"))
Lr = lire(N3, Rr, {"nom_projet": "Halle A", "partie": "A1", "date": "31/10/2026", "indice": "0"})
# (27/12/2026 : l'export texte est parti avec Streamlit ; reste le cartouche de la note)
chk("le rédacteur saisi est imprimé au cartouche du plan (dernière page) (amendement 3)",
    "J.Dupont" in Lr.plan.replace(" ", ""))
hyp = N3.type_de(R0).hypotheses(R0)
chk("HYPOTHÈSES du défaut : trois lignes exactes (charte §11, CHARTE_decisions), ≤ 110 caractères, imprimées sur la "
    "page 1 ; γM0 et γM2 avec leur valeur aux limites",
    hyp == ["Calcul manuel — critère élastique (Von Mises ≤ fy/γM0) ; appui : bande c = 59 mm (EC3 §6.2.5).",
            "Platine rigide, lit sans traction (kc 109 N/mm³, kb 227 kN/mm) ; bras m à l'appui, cordon 9,1 mm déduit.",
            "Leff ≤ L/2 + m ; tiges, appui : information ; γc 1,50 (αcc 0,85)."]
    and all(x in " ".join(L.pages[0].split()) for x in hyp)
    and "fy/γM0 = 345/1,00" in L.calc and "fu/γM2 = 470/1,25" in L.calc, str(hyp))


def _hyp(**entrees):
    Rv = compute(dict(u0, **entrees))
    return Rv, N3.type_de(Rv).hypotheses(Rv)


v_pl = _hyp(crit=CRIT_EC3)[1][0]
v_plein = _hyp(appui=APPUI_PLEIN)[1][0]
R43, l43 = _hyp(tp_u=43, crit=CRIT_EC3)
v_43 = l43[0]
chk("variantes : plastique, toute la platine, bande c à trois chiffres (forme courte : sans « (EC3 §6.2.5) »)",
    v_pl == "Calcul manuel — critère plastique EN 1993-1-8 (Mpl, console élastique) ; appui : bande c = 59 mm (EC3 §6.2.5)."
    and v_plein.endswith("; appui : toute la platine (rigide).")
    and R43.c >= 99.5 and v_43.endswith("; appui : bande c = " + str(round(R43.c)) + " mm.") and len(v_43) <= 110,
    str([v_pl, v_plein, v_43]))
pertes, trop, deb = [], [], []
for c in BM.CAS:
    Rc = compute(dict(c["inp"]))
    ls = N3.type_de(Rc).hypotheses(Rc)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append(c["id"])
    txt = " ".join(ls)
    for sg in MOTS.segments_sobres(NM.segments_hypotheses(Rc)):
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((c["id"], formes[-1][:30]))
    Lc = lire(N3, Rc)
    if Lc.defauts() or Lc.rendu.note.pages != 1:
        deb.append(c["id"])
chk(f"les {len(BM.CAS)} cas figés (VAL-M1 à VAL-M4) : ≤ 3 lignes ≤ 110, aucun segment sobre perdu, une page de calcul et "
    "le plan, sans débordement",
    not trop and not pertes and not deb and len(BM.CAS) == 4, str([trop, pertes, deb]))
Rpl0 = compute(dict(u0, crit=CRIT_EC3))
Lpl = lire(N3, Rpl0)
chk("CONCLUSION de la note : elle dit le critère retenu (« selon Von Mises ≤ fy/γM0 (critère élastique) » au défaut, "
    "« selon EN 1993-1-8 §6.2.4 (tronçons en T) » en plastique)",
    "selon Von Mises ≤ fy/γM0 (critère élastique)" in L.calc and "selon EN 1993-1-8 §6.2.4 (tronçons en T)" not in L.calc
    and "selon EN 1993-1-8 §6.2.4 (tronçons en T)" in Lpl.calc and "(critère élastique)" not in Lpl.calc)


# Le calcul de la platine dit le taux du critère retenu (relecture du 01/11/2026) : sous le défaut élastique, la note A4
# écrivait « Boulon 1 … → FT,Rd = 149 kN (mode 2) → 26 % » et « Section … Mpl = 5,17 kNm → 47 % », qui contredisaient la
# table des critères (54 %).
# (29/12/2026 — la suite SUIT : la note A3 écrit ces deux vérifications en chapitres ; sous le critère élastique elle ne
#  donne plus FT,Rd « (plastique, information) » que la ligne de la note A4 ajoutait — le chapitre ne porte que le critère
#  retenu)
def chapitre(lue, debut, fin):
    """Le texte d'un chapitre de la note lue : de son titre ``debut`` au titre ``fin`` du suivant."""
    i = lue.calc.find(debut)
    j = lue.calc.find(fin, i + len(debut)) if i >= 0 else -1
    return lue.calc[i:j] if 0 <= i < j else ""


def vu(x):
    return x.replace("\xa0", " ")


T_BOULON, T_SECTION, T_BANDE = ("Tendue — tronçon en T du boulon le plus sollicité", "Tendue — section au nu de la paroi",
                                "Comprimée — bande au nu de la face")
pt0, ps0 = R0.pire_tige, R0.pire_section
nb_el, ns_el = chapitre(L, T_BOULON, T_SECTION), chapitre(L, T_SECTION, T_BANDE)
chk("note, élastique : le chapitre du boulon 1 dit « σVM = … = 129,1 N/mm² η = σVM/(fy/γM0) = 129,1/345 = 37,4 % » (plus "
    "« η = T/FT,Rd ») et celui de la section « η = σVM/(fy/γM0) = 111,3/345 = 32,2 % » (plus « Mpl = »)",
    "= 129,1 N/mm² η = σVM/(fy/γM0) = 129,1/345 = 37,4 %" in nb_el and "FT,Rd" not in nb_el
    and f"Boulon {pt0['i'] + 1} :" in nb_el
    and "= 111,3 N/mm² η = σVM/(fy/γM0) = 111,3/345 = 32,2 %" in ns_el and "Mpl" not in ns_el
    and _F(pt0["svm"], 1) == "129,1" and _F(R0.ck["ptl"].Rd, 0) == "345" and vu(_pct(pt0["eta"], 1)) == "37,4 %"
    and _F(ps0["svm"], 1) == "111,3" and _F(R0.ck["pts"].Rd, 0) == "345" and vu(_pct(ps0["eta"], 1)) == "32,2 %",
    nb_el[-200:] + " | " + ns_el[-200:])
ptl0, psl0 = Rpl0.pire_tige, Rpl0.pire_section
nb_pl, ns_pl = chapitre(Lpl, T_BOULON, T_SECTION), chapitre(Lpl, T_SECTION, T_BANDE)
chk("note, plastique : le chapitre du boulon 1 porte T/FT,Rd — « FT,Rd = min(FT,1 ; FT,2 ; FT,3) = … = 148,7 kN "
    "η = T/FT,Rd = 26,73/148,7 = 18,0 % » — et celui de la section M/Mpl « η = M/Mpl = 1,094/5,17 = 21,2 % »",
    "FT,Rd = min(FT,1 ; FT,2 ; FT,3) = min(215,6 ; 148,7 ; 188,3) = 148,7 kN η = T/FT,Rd = 26,73/148,7 = 18,0 %" in nb_pl
    and "σVM" not in nb_pl and str(ptl0["mode_ts"]).split(" ")[0] == "2"
    and "η = M/Mpl = 1,094/5,17 = 21,2 %" in ns_pl and "σVM" not in ns_pl
    and _F(ptl0["FT_Rd"], 1) == "148,7" and vu(_pct(ptl0["T"] / ptl0["FT_Rd"], 1)) == vu(_pct(ptl0["eta"], 1)) == "18,0 %"
    and _F(psl0["Mpl"], 2) == "5,17" and vu(_pct(psl0["eta"], 1)) == "21,2 %", nb_pl[-200:] + " | " + ns_pl[-200:])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
