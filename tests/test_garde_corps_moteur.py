# -*- coding: utf-8 -*-
"""Tests du moteur « Garde-corps » v2 (acier/garde_corps, sans Streamlit). Chaque garantie
rougit si on la retire :

  1. GÉOMÉTRIE : répartition régulière, entraxes saisis (un poteau central à deux distances
     différentes), longueurs tributaires, montant d'angle d'un L et d'un U, extrémité ancrée
     dans le mur (le mur reprend la demi-travée), phrase.
  2. TYPES ET CHARGES : les cinq types du menu fixent système et remplissage ; les quatre
     charges nommées (q_h, q_v, Q_r, q_r) avec leur origine ; catégories du Tableau 6.12 ;
     valeur libre ; mode P ; cas distincts par défaut, cumul en option.
  3. MÉCANIQUE : console (M = P·H, V = P, f = PH³/3EI), poutre sur deux appuis (qL²/8, QL/4,
     5qL⁴/384EI, somme / max), poutre continue (travées les plus défavorables : 0,125 / 0,1167 /
     0,1206 qL²), vérification de section, limites ELS et Eurocode, statuts.
  4. BIBLIOTHÈQUE : creux du catalogue, plats et ronds de stock, sections libres, axe fort =
     sens de h, aire de cisaillement entière pour un plein, spécifications, refus.
  5. VÉRIFICATION COMPLÈTE : le montant sous q_h seule (cas 1) gouverne, le cas 2 (q_v seule)
     est calculé ; main courante : cas 1 et 2 séparés, le pire ; cumul : efforts additionnés ;
     continuité ; angle vérifié dans les deux orientations ; barreaux à portée DÉDUITE de H,
     h_bas et des sections, cas 3 (Q_r) et 4 (q_r) ; lisses intermédiaires ; panneau ; masse.
  6. FIXATION : cas de soudure (C6 tube, C3 plat, C8 libre) et ses efforts sous le cas de charge
     qui gouverne (N = 0 sous q_h seule), platine (bras de levier, Z, F_t, F_v, boulon
     EN 1993-1-8, cheville ETA, interaction, ELS /γ_F, flexion, épaisseur requise, refus),
     système mur (console sous q_v, platine tirée sous q_h : enveloppe des deux modèles), scellé.
  7. CANDIDATS PAR RÔLE : montant, main courante, barreaux, lisses intermédiaires, console ;
     tri par masse ; le plus léger qui tient ; application de la section au rôle.
  8. ÉTAT ET JSON : nouveau cas, fichier v1 relu (type déduit, portée des barreaux déduite),
     aller-retour.

Lancement : python3 tests/test_garde_corps_moteur.py (depuis la racine).
"""
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.garde_corps import bibliotheque as BI  # noqa: E402
from acier.garde_corps import charges as CH  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import geometrie as GE  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.garde_corps import types as TY  # noqa: E402
from acier.profiles import catalogue as CAT  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cas(type_=TY.TYPE_DEFAUT, **kw):
    c = ET.nouveau_cas(None, type_)
    for k, v in kw.items():
        if isinstance(v, dict):
            c[k] = {**c[k], **v}
        else:
            c[k] = v
    return c


# ================================================================
print("\n=== 1. Géométrie ===")
chk("répartition régulière : 3600 à l'entraxe maxi 1000 → 4 travées de 900", GE.entraxes_reguliers(3600, 1000) == [900.0] * 4)
chk("3600 à 1200 → 3 travées exactes ; 3601 → 4 travées", len(GE.entraxes_reguliers(3600, 1200)) == 3 and len(GE.entraxes_reguliers(3601, 1200)) == 4)
g = GE.geometrie_defaut()
g["troncons"][0] = {"L": 3600, "s_max": 1000, "entraxes": []}
a = GE.analyser(g)
chk("droit, 4 travées : 5 montants, tributaires 450 / 900 / 900 / 900 / 450, s_max 900, L 3600",
    a["n_montants"] == 5 and [m["trib1"] for m in a["montants"]] == [450, 900, 900, 900, 450] and a["s_max"] == 900 and a["L_total"] == 3600)
g["troncons"][0]["entraxes"] = [1200, 900]
a = GE.analyser(g)
chk("entraxes saisis 1200 + 900 : trois montants à x = 0, 1200, 2100, tributaires 600 / 1050 / 450",
    [m["x"] for m in a["montants"]] == [0, 1200, 2100] and [m["trib1"] for m in a["montants"]] == [600, 1050, 450] and a["s_max"] == 1200)
g["fin"] = "mur"
a = GE.analyser(g)
chk("fin ancrée dans le mur : plus de dernier montant, le mur reprend la demi-travée 450",
    a["n_montants"] == 2 and a["reprises_mur"] == [{"ou": "fin", "x": 2100, "trib": 450.0}] and a["montants"][-1]["trib1"] == 1050)
g["fin"] = "montant"
g["forme"] = "L"
g["troncons"][1] = {"L": 2000, "s_max": 1000, "entraxes": []}
a = GE.analyser(g)
coin = [m for m in a["montants"] if m["coin"]]
chk("en L : un montant d'angle à la jonction, une demi-travée de chaque tronçon dans deux directions (450 et 500)",
    len(coin) == 1 and coin[0]["x"] == 2100 and coin[0]["trib1"] == 450 and coin[0]["trib2"] == 500 and a["n_montants"] == 5)
g["forme"] = "U"
g["troncons"][2] = {"L": 1500, "s_max": 1000, "entraxes": []}
a = GE.analyser(g)
chk("en U : deux montants d'angle, longueur développée 5600", a["n_coins"] == 2 and a["L_total"] == 5600)
chk("la phrase nomme la forme, les travées et les angles", "en U" in GE.phrase(g, a) and "d'angle" in GE.phrase(g, a))
g2 = GE.geometrie_defaut()
g2["troncons"][0] = {"L": 1000, "s_max": 1000, "entraxes": []}
g2["debut"] = g2["fin"] = "mur"
a2 = GE.analyser(g2)
chk("une seule travée ancrée aux deux bouts : SANS montant, la main courante porte de mur à mur (aucun refus, deux reprises de demi-travée)",
    not a2["messages"] and a2["sans_montant"] and not a2["montants"] and len(a2["reprises_mur"]) == 2 and all(pres(r["trib"], 500.0) for r in a2["reprises_mur"])
    and "sans montant" in GE.phrase(g2, a2))

# ================================================================
print("\n=== 2. Types et charges ===")
chk("cinq types : barreaudage (défaut), lisses, panneau, main courante seule, murale", list(TY.TYPES) == ["barreaudage", "lisses", "panneau", "main_courante", "murale"]
    and TY.TYPE_DEFAUT == "barreaudage")
for ty, (sysm, rp) in {"barreaudage": ("montants", "barreaux"), "lisses": ("montants", "lisses"), "panneau": ("montants", "panneau"),
                       "main_courante": ("montants", "aucun"), "murale": ("mur", "aucun")}.items():
    c = ET.nouveau_cas("t", ty)
    chk(f"type « {ty} » : système {sysm}, remplissage {rp}, retrouvé par type_de", c["geometrie"]["systeme"] == sysm and c["remplissage"]["type"] == rp and TY.type_de(c) == ty)
c = ET.nouveau_cas()
c["remplissage"]["type"] = "lisses"
chk("un remplissage changé à la main redéfinit le type déduit (lisses)", TY.type_de(c) == "lisses")
chk("sections par défaut : montant et main courante RHS 50x30x3, barreaux Plat 30x8, lisse basse RHS 50x25x2.5 (froid)",
    c["montant"]["section"] == {"nom": "RHS 50x30x3"} and c["lisse"]["section"] == {"nom": "RHS 50x30x3"} and c["remplissage"]["section"] == {"nom": "Plat 30x8"}
    and c["remplissage"]["section_basse"] == {"nom": "RHS 50x25x2.5 (froid)"} and c["lisse"]["appuis"] == "deux")
chk("catégorie A : 0,5 kN/m ; C2-C4 : 1,0 ; C5 : 3,0 ; E : 2,0 (valeurs recommandées du Tableau 6.12)",
    CH.qh_de_categorie("A") == 0.5 and CH.qh_de_categorie("C2-C4") == 1.0 and CH.qh_de_categorie("C5") == 3.0 and CH.qh_de_categorie("E") == 2.0)
ch = CH.normaliser({"categorie": "D", "qh": 7.0})
chk("une catégorie impose sa valeur (D : 1,0 malgré 7 saisi) ; la valeur libre la garde", ch["qh"] == 1.0 and CH.normaliser({"categorie": "perso", "qh": 0.8})["qh"] == 0.8)
chk("défauts : q_v 0,5 kN/m, q_r 0,5 kN/m², Q_r 0,5 kN, mode q, cas distincts (cumul False)", ch["qv"] == 0.5 and ch["qr"] == 0.5 and ch["Qr"] == 0.5 and ch["mode"] == "q" and ch["cumul"] is False)
tab = CH.tableau(ch)
chk("les quatre charges nommées, numérotées 1 à 4 : q_h, q_v, Q_r, q_r avec valeur, unité et norme",
    [t["n"] for t in tab] == [1, 2, 3, 4] and [t["symbole"] for t in tab] == ["q_h", "q_v", "Q_r", "q_r"] and tab[0]["valeur"] == 1.0 and tab[0]["unite"] == "kN/m"
    and "Tab. 6.12" in tab[0]["norme"] and "Q_k,h2" in tab[2]["norme"] and tab[3]["unite"] == "kN/m²")     # (suit, second audit : « Q_kh,2 »)
chk("mode P : la charge 1 devient P par montant (saisie directe)", CH.tableau(CH.normaliser({"mode": "P", "P": 1.2}))[0]["symbole"] == "P" and CH.tableau(CH.normaliser({"mode": "P", "P": 1.2}))[0]["valeur"] == 1.2)
chk("la phrase des cas : distincts par défaut, cumulés en option", "distincts" in CH.phrase_cumul(ch) and "cumulées" in CH.phrase_cumul({**ch, "cumul": True}))

# ================================================================
print("\n=== 3. Mécanique ===")
E = 210000.0
c0 = ME.console(450.0, 0.0, 450.0, 1100.0, E, 115857.0, 115857.0)
chk("console : M = P·H = 495 000 N·mm, V = P, f = PH³/(3EI)", pres(c0["M1"], 495000.0) and c0["V1"] == 450.0 and pres(c0["f"], 450 * 1100 ** 3 / (3 * E * 115857)))
p = ME.poutre(0.5, 300.0, 900.0, E, 76200.0)
chk("poutre sur deux appuis : qL²/8 + QL/4, V = qL/2 + Q/2, f = 5qL⁴/384EI + QL³/48EI",
    pres(p["M"], 0.5 * 900 ** 2 / 8 + 300 * 900 / 4) and pres(p["V"], 225 + 150) and pres(p["f"], 5 * 0.5 * 900 ** 4 / (384 * E * 76200) + 300 * 900 ** 3 / (48 * E * 76200)))
pm = ME.poutre(0.5, 300.0, 900.0, E, 76200.0, "max")
chk("combinaison « max » : le plus grand des deux cas", pres(pm["M"], 67500.0) and pres(pm["V"], 225.0))
pc2, pc3, pc5 = (ME.poutre_continue(0.5, 0.0, 900.0, n, E, 76200.0) for n in (2, 3, 5))
# (second audit, 23/12/2026 — le harnais suit) la charge sur les travées les plus défavorables : 0,00541 → 0,00916 ; 0,100 → 0,1167 ;
# 0,107 → 0,1206 (toutes les travées chargées à la fois avant ; recalcul : tests/test_garde_corps_charges.py § 2)
chk("poutre continue : 2 travées 0,125 qL², 0,625 qL, 0,00916 qL⁴/EI ; 3 travées 0,1167 ; ≥ 4 travées 0,1206 (charge sur les travées les plus défavorables)",
    pres(pc2["M"], 0.125 * 0.5 * 900 ** 2) and pres(pc2["V"], 0.625 * 0.5 * 900) and pres(pc2["f"], 0.00916 * 0.5 * 900 ** 4 / (E * 76200))
    and pres(pc3["M"], 0.1167 * 0.5 * 900 ** 2) and pres(pc5["M"], 0.1206 * 0.5 * 900 ** 2))
pcQ = ME.poutre_continue(0.0, 300.0, 900.0, 3, E, 76200.0)
chk("continue : une charge ponctuelle garde QL/4 et QL³/48EI (côté sûr) ; une travée = deux appuis", pres(pcQ["M"], 300 * 900 / 4) and pres(pcQ["f"], 300 * 900 ** 3 / (48 * E * 76200))
    and pres(ME.poutre_continue(0.5, 0.0, 900.0, 1, E, 76200.0)["M"], 0.5 * 900 ** 2 / 8))
sec = BI.section({"nom": "CHS 48.3x3.2"})
meth = ME.methode_defaut()
v = ME.verifier_section(sec, 495000.0, 0.0, 450.0, 450.0, 0.0, 8.206, 1100.0, meth, 235.0)
chk("vérification ELS : σ = M/W + N/A, τ = V/A_v, flèche/(L/100) ; σ_adm = f_y/1,5 = 156,67, τ_adm = σ_adm/√3 = 90,45 (dérivées de la nuance, plus 160 ni 90) ; η = max",
    pres(v["sigma"], 495000 / (sec["Wel_y"] * 1e3) + 450 / (sec["A"] * 1e2)) and pres(v["tau"], 450 / (sec["Avz"] * 1e2))
    and pres(v["fleche_lim"], 11.0) and pres(v["lim_sigma"], 235 / 1.5) and pres(v["lim_tau"], 235 / 1.5 / math.sqrt(3)) and v["coef_lim"] == 1.5
    and pres(v["taux_max"], 8.206 / 11.0) and v["critere"] == "fleche")
chk("contrainte équivalente σ_eq = √(σ² + 3τ²) ≤ σ_adm : calculée, son taux η_eq ≥ η_σ, et c'est elle qui est nommée quand les contraintes gouvernent",
    pres(v["sigma_eq"], math.sqrt(v["sigma"] ** 2 + 3 * v["tau"] ** 2)) and pres(v["taux"]["sigma_eq"], v["sigma_eq"] / (235 / 1.5))
    and v["taux"]["sigma_eq"] >= v["taux"]["sigma"]
    and ME.verifier_section(sec, 495000.0, 0.0, 450.0, 450.0, 0.0, 1.0, 1100.0, meth, 235.0)["critere"] == "sigma_eq"
    and ME.critere_texte("sigma_eq") == "σ équivalente")
chk("S355 : σ_adm = 355/1,5 = 236,7 et τ_adm = 136,6 suivent la nuance ; γ_adm modifiable (1,6 → 146,9)",
    pres(ME.limites(meth, 355.0)["sigma"], 355 / 1.5) and pres(ME.limites(meth, 355.0)["tau"], 355 / 1.5 / math.sqrt(3))
    and pres(ME.limites({**meth, "gamma_adm": 1.6}, 235.0)["sigma"], 235 / 1.6))
me = {**meth, "mode": "eurocode"}
ve = ME.verifier_section(sec, 495000.0, 0.0, 450.0, 450.0, 0.0, 8.206, 1100.0, me, 235.0)
chk("Eurocode : γ_Q = 1,5 sur σ et τ, limites fy/γM0 = 235 et fy/√3, la flèche reste de service",
    pres(ve["sigma"], 1.5 * v["sigma"]) and pres(ve["tau"], 1.5 * v["tau"]) and pres(ve["lim_sigma"], 235.0) and pres(ve["lim_tau"], 235 / math.sqrt(3))
    and pres(ve["fleche"], v["fleche"]) and pres(ve["fleche_lim"], v["fleche_lim"]))
chk("flèche en mm : la limite est la valeur saisie", pres(ME.fleche_limite({**meth, "fleche_mode": "mm", "fleche_val": 25.0}, 1100.0), 25.0))
chk("statuts (code couleur du bureau, 06/11/2026) : < 0,95 ok (vert pâle), de 0,95 inclus à 1 attention (vert foncé), > 1 nok (rouge), None refus",
    ME.statut(0.9) == "ok" and ME.statut(0.949) == "ok" and ME.statut(0.95) == "attention" and ME.statut(1.0) == "attention" and ME.statut(1.01) == "nok"
    and ME.statut(None) == "refus" and ME.SEUIL_ATTENTION == 0.95)

# ================================================================
print("\n=== 4. Bibliothèque ===")
std = BI.standards()
n_creux = sum(1 for r in CAT.profils() if r["famille"] in BI.FAMILLES_CREUX)
chk(f"tous les creux du catalogue ({n_creux}) + plats et ronds de stock = {len(std)} sections standard",
    sum(1 for s in std.values() if s["groupe"] == "creux") == n_creux and len(std) == n_creux + len(BI.PLATS_STOCK) + len(BI.RONDS_STOCK))
rec = CAT.par_nom()["RHS 60x40x3"]
s = BI.section({"nom": "RHS 60x40x3"})
chk("un creux du catalogue garde ses nombres (Wel_y, Avz, masse) et h = 60 est l'axe fort",
    pres(s["Wel_y"], rec["Wel_y"]) and pres(s["Avz"], rec["Avz"]) and pres(s["masse"], rec["masse"]) and s["h"] == 60 and s["Wel_y"] > s["Wel_z"])
pl = BI.section({"nom": "Plat 50x10"})
chk("Plat 50×10 : A = 5 cm², W_el,y = b·h²/6 = 4,167 cm³, I_y = 10,42 cm⁴, aire de cisaillement entière, standard",
    pres(pl["A"], 5.0) and pres(pl["Wel_y"], 10 * 50 ** 2 / 6 / 1e3) and pres(pl["Iy"], 10 * 50 ** 3 / 12 / 1e4) and pres(pl["Avz"], 5.0) and pl["standard"])
ro = BI.section({"nom": "Rond Ø12"})
chk("Rond Ø12 : A = π·6², W = π·12³/32", pres(ro["A"], math.pi * 36 / 100, 1e-4) and pres(ro["Wel_y"], math.pi * 12 ** 3 / 32 / 1e3, 1e-3))
tl = BI.section({"famille": "TUBE", "dims": {"d": 48.3, "t": 3.2}})
chk("section libre TUBE 48,3 × 3,2 : les mêmes nombres que le CHS 48.3x3.2 du catalogue, non standard",
    pres(tl["A"], sec["A"], 1e-4) and pres(tl["Wel_y"], sec["Wel_y"], 1e-4) and not tl["standard"] and tl["nom"] == "Tube Ø48.3x3.2")
cs = BI.section({"famille": "CAISSON", "dims": {"h": 60, "b": 40, "t": 3}})
chk("CAISSON 60×40×3 à coins vifs : A = 60·40 − 54·34 = 5,64 cm²", pres(cs["A"], (60 * 40 - 54 * 34) / 100))
chk("spécification : standard → {nom}, libre → {famille, dims}", BI.spec_de(s) == {"nom": "RHS 60x40x3"} and BI.spec_de(tl) == {"famille": "TUBE", "dims": {"d": 48.3, "t": 3.2}})
try:
    BI.section({"nom": "IPE 200"})
    chk("une section hors bibliothèque est refusée", False)
except ValueError:
    chk("une section hors bibliothèque est refusée", True)
try:
    BI.section({"famille": "TUBE", "dims": {"d": 20, "t": 12}})
    chk("un tube de paroi trop épaisse est refusé", False)
except ValueError:
    chk("un tube de paroi trop épaisse est refusé", True)
cat = BI.catalogue(["creux"], masse_max=10.0)
chk("catalogue filtré : creux seulement, ≤ 10 kg/m, par masse croissante",
    all(BI.groupe_de(x) == "creux" and x["masse"] <= 10 for x in cat) and [x["masse"] for x in cat] == sorted(x["masse"] for x in cat) and len(cat) > 50)

# ================================================================
print("\n=== 5. Vérification complète ===")
c0 = ET.nouveau_cas()
r = ET.verifier(c0)
sec_m = r["section_montant"]
# (audit du 28/11/2026, GC-13 — le harnais suit) les barreaux plats de champ sont vérifiés au DÉVERSEMENT : le Plat 30x8 passe de
# 63 % à 78 % et gouverne l'ensemble ; le montant M2 reste le montant gouvernant (64 %, flèche, cas 1)
# (second audit, 23/12/2026 — le harnais suit) sans la charge ponctuelle en tête de la NBN B 03-004, le statut n'est plus « ok » tout court
chk("cas par défaut (barreaudage, RHS 50x30x3) : conforme (la charge ponctuelle en tête, non prise, reste à vérifier : « ok » → « attention »), 5 montants, "
    "le montant M2 gouverne les montants par la flèche sous le cas 1 (q_h seule) ; l'ensemble est gouverné par les barreaux au déversement (GC-13)",
    r["statut"] == "attention" and r["a_verifier"] == [CH.Q_NON_PRISE] and r["type"] == "barreaudage" and len(r["montants"]) == 5 and r["gouvernant"]["cle"] == "barreau" and r["montant"]["nom"] == "M2"
    and r["montant"]["verif"]["critere"] == "fleche" and r["montant"]["verif"]["cas_charge"] == "1" and r["remplissage"]["verif"]["critere"] == "deversement")
m2 = r["montant"]["verif"]
chk("montant M2 sous q_h seule : P = 0,45 kN, N = 0, M = 0,495 kN·m, σ = M/W_el,y = 91,2 N/mm², f = 7,01 mm ≤ 11 ; le cas 2 (q_v seule) est calculé et faible",
    pres(m2["P1"], 450.0) and m2["N"] == 0.0 and pres(m2["M1"], 495000.0) and pres(m2["sigma"], 495000 / (sec_m["Wel_y"] * 1e3)) and pres(m2["fleche"], 7.01, 2e-3)
    and pres(m2["fleche_lim"], 11.0) and "2" in m2["cas_taux"] and m2["cas_taux"]["2"] < 0.02 and pres(m2["N_v"], 450.0))
li = r["lisse"]["verif"]
chk("main courante : portée 900 sur deux appuis, cas 1 (q_h) et cas 2 (q_v) séparés, le pire gouverne (σ = M_h/W_el,z, pas de somme)",
    pres(li["L"], 900.0) and li["appuis"] == "deux" and pres(li["Mh"], 0.5 * 900 ** 2 / 8) and pres(li["Mv"], li["Mh"]) and li["cas_charge"] == "1"
    and pres(li["sigma"], li["Mh"] / (r["lisse"]["section"]["Wel_z"] * 1e3)) and set(li["cas_taux"]) == {"1", "2", "4"} and pres(li["taux_max"], max(li["cas_taux"].values())))
# (le harnais suit, GC-05) la main courante reçoit aussi sa part de la pression q_r des barreaux (cas 4) : {"1", "2"} → {"1", "2", "4"}
b = r["remplissage"]["verif"]
chk("barreaux Plat 30×8 à 110 : portée DÉDUITE 950 = 1100 − h_bas 100 − 25 − 25 ; le cas 3 (Q_r = 0,5 kN) gouverne (M = QL/4) devant le cas 4 (q_r·e)",
    pres(r["remplissage"]["L"], 950.0) and b["cas_charge"] == "3" and pres(b["M1"], 500 * 950 / 4) and b["cas_taux"]["4"] < b["cas_taux"]["3"])
chk("la lisse basse est une section du cas (non calculée), à h_bas = 100 mm", r["remplissage"]["section_basse"]["nom"] == "RHS 50x25x2.5 (froid)" and r["remplissage"]["h_bas"] == 100.0)
chk("les éléments : montant, main courante, barreaux, soudure, chevilles, platine ; une masse indicative",
    [e["cle"] for e in r["elements"]] == ["montant", "lisse", "barreau", "soudure", "ancrage", "platine"] and 50 < r["masse"] < 200)
rC = ET.verifier(cas(lisse={"appuis": "continue"}))
lc = rC["lisse"]["verif"]
chk("main courante continue sur 4 travées : M_h = 0,1206 qL² (0,107 avant le second audit), η plus faible que sur deux appuis", lc["appuis"] == "continue" and lc["n_travees"] == 4
    and pres(lc["kM"], 0.1206) and pres(lc["Mh"], 0.1206 * 0.5 * 900 ** 2) and lc["taux_max"] < li["taux_max"])
rK = ET.verifier(cas(charges={"cumul": True}))
mk, lk = rK["montant"]["verif"], rK["lisse"]["verif"]
chk("cumul : montant sous q_h et q_v (cas 1+2 : σ = M/W + N/A), main courante biaxiale (σ = M_v/W_y + M_h/W_z)",
    mk["cas_charge"] == "1+2" and pres(mk["N"], 450.0) and pres(mk["sigma"], m2["sigma"] + 450 / (sec_m["A"] * 1e2)) and lk["cas_charge"] == "1+2"
    and pres(lk["sigma"], lk["Mv"] / (r["lisse"]["section"]["Wel_y"] * 1e3) + lk["Mh"] / (r["lisse"]["section"]["Wel_z"] * 1e3)))
cL = cas(geometrie={"forme": "L"}, montant={"section": {"nom": "RHS 60x40x3"}})
rL = ET.verifier(cL)
gL = rL["montant"]["verif"]
chk("en L avec un RHS 60×40 : le montant d'angle gouverne, vérifié dans l'orientation la pire (P selon b)",
    gL["coin"] and gL.get("orientation_inversee") and gL["P2"] > 0 and gL["taux_max"] > max(v["taux_max"] for v in rL["montants"] if not v["coin"]))
rP = ET.verifier(cas(charges={"mode": "P", "P": 1.0}))
chk("mode P direct : chaque montant reçoit 1 kN, la main courante l'équivalent P/s = 1,11 kN/m",
    all(pres(v["P1"], 1000.0) for v in rP["montants"]) and pres(rP["lisse"]["verif"]["qh"], 1000 / 900))
rI = ET.verifier(ET.nouveau_cas("l", "lisses"))
chk("type lisses : lisses intermédiaires sur la portée s_max, charge q_r·e = 0,165 kN/m ou Q_r (cas 3 / 4)", rI["remplissage"]["verif"]["L"] == 900
    and pres(rI["remplissage"]["verif"]["q"], 0.5 * 330 / 1e3) and any(e["cle"] == "lisse_inter" for e in rI["elements"]) and rI["remplissage"]["verif"]["cas_charge"] in ("3", "4"))
rPan = ET.verifier(ET.nouveau_cas("p", "panneau"))
chk("type panneau : pas d'élément de remplissage vérifié, une lisse basse, un message pour le fournisseur",
    not any(e["cle"] in ("barreau", "lisse_inter") for e in rPan["elements"]) and rPan["remplissage"].get("section_basse") and any("fournisseur" in m for m in rPan["messages"]))
chk("H > 1,20 m : message (bras de levier pris tel quel, côté sûr)", any("1,20 m" in m or "1.20 m" in m for m in ET.verifier(cas(geometrie={"H": 1300.0}))["messages"]))
chk("fin ancrée dans le mur : le message donne l'effort repris par le mur", any("mur" in m and "kN" in m for m in ET.verifier(cas(geometrie={"fin": "mur"}))["messages"]))

# ================================================================
print("\n=== 6. Fixation ===")
fx = r["fixation"]
sres = fx["soudure"]["res"]
chk("RHS du catalogue : cas C6 tube sur platine sous le cas 1 : N = 0, V_z = 0,45, M_y = −0,495 kN·m",
    sres["config"] == "C6" and fx["soudure"]["cas_charge"] == "1" and pres(fx["soudure"]["cas"]["efforts"]["N"], 0.0) and pres(fx["soudure"]["cas"]["efforts"]["Vz"], 0.45)
    and pres(fx["soudure"]["cas"]["efforts"]["My"], -0.495))
chk("la soudure est jugée par la méthode ELS du bureau (k = 100) quand le garde-corps l'est", sres["methode"].mode == "els" and sres["methode"].k == 100.0 and fx["soudure"]["taux"] > 0.4)
chk("le groupe de cordons fait le tour du RHS 50 × 30 : A_w ≈ périmètre × a", pres(sres["proprietes"]["A_w"], sres["pieces"]["perimetre"] * 4.0, 0.02))
rPl = ET.verifier(cas(montant={"section": {"nom": "Plat 50x10"}}))
cs3 = rPl["fixation"]["soudure"]["cas"]
chk("plat : cas C3 console fléchie, h = 50, t = 10, e = H = 1100, V = P, N = 0 sous q_h seule", cs3["config"] == "C3" and cs3["params"]["h"] == 50 and cs3["params"]["t"] == 10
    and cs3["params"]["e"] == 1100 and pres(cs3["efforts"]["V"], 0.45) and pres(cs3["efforts"]["N"], 0.0))
rT = ET.verifier(cas(montant={"section": {"famille": "TUBE", "dims": {"d": 48.3, "t": 3.2}}}))
cs8 = rT["fixation"]["soudure"]["cas"]
rChs = ET.verifier(cas(montant={"section": {"nom": "CHS 48.3x3.2"}}))
chk("tube libre : cas C8, un arc de 360° de rayon d/2, V_y = P, M_x = −P·H ; même taux que le C6 du CHS (±5 %)",
    cs8["config"] == "C8" and cs8["params"]["elements"][0]["type"] == "arc" and pres(cs8["params"]["elements"][0]["r"], 24.15)
    and pres(cs8["efforts"]["Vy"], 0.45) and pres(cs8["efforts"]["Mx"], -0.495) and pres(rT["fixation"]["soudure"]["taux"], rChs["fixation"]["soudure"]["taux"], 0.05))
rCa = ET.verifier(cas(montant={"section": {"famille": "CAISSON", "dims": {"h": 60, "b": 40, "t": 3}}}))
chk("caisson libre : cas C8, quatre segments sur le contour 40 × 60, A_w = 200·a", rCa["fixation"]["soudure"]["cas"]["config"] == "C8"
    and len(rCa["fixation"]["soudure"]["cas"]["params"]["elements"]) == 4 and pres(rCa["fixation"]["soudure"]["res"]["proprietes"]["A_w"], 200 * 4.0, 0.05))
pl = fx["platine"]
chk("platine sous le cas 1 (N = 0) : z = e_x/2 + h_p/2 = 75, Z = M/z = 6,6 kN, F_t = Z/2, F_v = V/4",
    pl["cas_charge"] == "1" and pres(pl["z"], 75.0) and pres(pl["Z"], 495000 / 75.0) and pres(pl["Ft"], pl["Z"] / 2) and pres(pl["Fv"], 450 / 4))
chk("cheville ETA en ELS : N_Rd/γ_F = 9/1,5 = 6 kN, interaction (β_N)^1,5 + (β_V)^1,5",
    pres(pl["FtRd"], 6000.0) and pres(pl["inter"], (pl["Ft"] / 6000) ** 1.5 + (pl["Fv"] / 8000) ** 1.5))
# (la suite suit, audit du 23/12/2026, CORN-01) les ailes de la platine, tordues par M/2 chacune, gouvernent : t_req 5,87 → 6,04 mm
chk("flexion de la platine : m = e_x/2 − h_p/2 − 0,8·a·√2 = 20,5, b_eff = min(l_p ; 2·min(2πm ; 4m + 1,25e)) = 150, σ_p = 6·Z·m/(b·t²) ; "
    "ses ailes (m_y = 30,5 > m) : √3·M/(b_p·t_p²), t_req",
    pres(pl["m"], 50 - 25 - 0.8 * 4 * math.sqrt(2)) and pres(pl["b_eff"], 150.0) and pres(pl["sigma_p"], 6 * pl["Z"] * pl["m"] / (150 * 100))
    and pres(pl["my"], 50 - 15 - 0.8 * 4 * math.sqrt(2)) and pres(pl["sigma_ailes"], math.sqrt(3) * 495000 / (150 * 100))
    and pres(pl["tp_req"], math.sqrt(math.sqrt(3) * 495000 / (150 * 235 / 1.5))))
plK = rK["fixation"]["platine"]
# (le harnais suit, GC-E08) en cumul, la platine garde AUSSI le cas 1 seul : la compression de q_v, favorable aux ancrages, se retire —
# avant, seul le cas 1+2 était joué, Z = (495000 − 450·25)/75 = 6450 N, moins que les cas distincts (6600 N)
chk("cumul : la platine garde le cas 1 seul (q_v favorable retirée) : Z = M/z = 6600 N, autant qu'en cas distincts (et non 6450 N avec N = 0,45 kN)",
    plK["cas_charge"] == "1" and pres(plK["Z"], 495000 / 75.0))
rB = ET.verifier(cas(fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "type": "boulon", "boulon": "M12", "classe_boulon": "8.8"}}))
pb = rB["fixation"]["platine"]
chk("boulon M12 8.8 (Tab. 3.4) : F_t,Rd = 0,9·800·84,3/1,25 = 48,5 kN, /1,5 en ELS ; interaction F_v/F_v,Rd + F_t/(1,4·F_t,Rd)",
    pres(pb["FtRd"], 0.9 * 800 * 84.3 / 1.25 / 1.5) and pres(pb["FvRd"], 0.6 * 800 * 84.3 / 1.25 / 1.5) and pres(pb["inter"], pb["Fv"] / pb["FvRd"] + pb["Ft"] / (1.4 * pb["FtRd"])))
rE = ET.verifier(cas(methode={"mode": "eurocode"}, fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "type": "boulon"}}))
pe = rE["fixation"]["platine"]
chk("Eurocode : efforts × 1,5 et résistances entières (F_t,Rd = 48,5 kN) ; la soudure en directionnelle",
    pres(pe["M"], 1.5 * 495000) and pres(pe["FtRd"], 0.9 * 800 * 84.3 / 1.25) and rE["fixation"]["soudure"]["res"]["methode"].mode == "eurocode")
rX = ET.verifier(cas(fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "ex": 40.0}}))
chk("rangées trop proches (e_x ≤ h_p) : refus de la platine, message", rX["fixation"]["platine"]["taux_max"] is None and any("Refus" in m for m in rX["messages"]))
rS = ET.verifier(cas(fixation={"type": "soudee"}))
chk("montant soudé sur un plat existant : soudure vérifiée, pas de platine", rS["fixation"]["soudure"] is not None and rS["fixation"]["platine"] is None)
rZ = ET.verifier(cas(fixation={"type": "scellee"}))
chk("montant scellé : aucune fixation vérifiée, message", rZ["fixation"]["soudure"] is None and any("scellé" in m for m in rZ["messages"]))
cW = ET.nouveau_cas("m", "murale")
rW = ET.verifier(cW)
cw = rW["console"]["verif"]
chk("murale : la main courante est principale, la console est fléchie par q_v seule (cas 2 : M = R_v·e, N = 0) et tirée par q_h seule (cas 1 : σ = R_h/A)",
    rW["lisse"]["role"] == "principal" and rW["montant"] is None and cw["cas_charge"] == "2" and pres(cw["Rv"], 450.0) and pres(cw["M1"], 450 * 100) and cw["N"] == 0.0
    and pres(cw["Rh"], 450.0) and "1" in cw["cas_taux"])
pw = rW["fixation"]["platine"]
chk("console au mur : la platine est jugée sous le pire des cas — ici q_v (Z = M/z = 0,6 kN) devant q_h (couple de boulons N_t/2 = 0,225 kN)",
    pw["cas_charge"] == "2" and pres(pw["Z"], 45000 / 75.0) and pw["N"] == 0.0)
chk("console : cas de soudure C3 avec V = R_v sous le cas 2", rW["fixation"]["soudure"]["cas"]["config"] == "C3" and pres(rW["fixation"]["soudure"]["cas"]["efforts"]["V"], 0.45))
rWK = ET.verifier(cas("murale", charges={"cumul": True}))
chk("murale cumulée : la platine est tirée (N_t = R_h) et fléchie en même temps, enveloppe des deux modèles",
    rWK["fixation"]["platine"]["N"] < 0 and pres(rWK["fixation"]["platine"]["Z"], max((45000 + 450 * 25) / 75.0, 45000 / 100 + 225)))

# ================================================================
print("\n=== 7. Candidats par rôle ===")
chk("rôles du cas : barreaudage → montant, main courante, barreaux ; lisses → … lisses intermédiaires ; murale → main courante, console",
    ET.roles_du_cas(c0) == ["montant", "lisse", "barreau"] and ET.roles_du_cas(ET.nouveau_cas("l", "lisses")) == ["montant", "lisse", "lisse_inter"]
    and ET.roles_du_cas(cW) == ["lisse", "console"])
cands = ET.candidats(c0, "montant", ["creux"])
chk("les candidats montants creux, par masse croissante, chacun avec son taux", len(cands) > 100 and [x["masse"] for x in cands] == sorted(x["masse"] for x in cands)
    and all(0 <= x["taux"] for x in cands))
best = ET.plus_leger(cands)
chk("le plus léger tube qui tient comme montant : CHS 48.3x2.5 (η 91 %)", best["section"]["nom"] == "CHS 48.3x2.5" and best["taux"] <= 1.0
    and all(x["taux"] > 1.0 for x in cands[:cands.index(best)]))
chk("le RHS 50x30x3 du cas est un candidat au même taux que la vérification", any(x["section"]["nom"] == "RHS 50x30x3" and pres(x["taux"], r["montant"]["verif"]["taux_max"]) for x in cands))
cb = ET.candidats(c0, "barreau", ["plats", "ronds"], 15.0)
chk("candidats barreaux (plats et ronds) : jugés sur la portée déduite 950 sous Q_r ; le plus léger qui tient est un plat", cb and ET.plus_leger(cb)["section"]["famille"] == "PLAT"
    and any(x["section"]["nom"] == "Plat 30x8" and pres(x["taux"], r["remplissage"]["verif"]["taux_max"]) for x in cb))
cl = ET.candidats(c0, "lisse", ["creux"])
chk("candidats main courante : jugés comme lisse sur deux appuis (cas 1 ou 2)", cl and any(x["section"]["nom"] == "RHS 50x30x3" and pres(x["taux"], li["taux_max"]) for x in cl))
cc = ET.candidats(cW, "console", ["plats"])
chk("candidats console (murale) : jugés comme console", cc and any(x["section"]["nom"] == "Plat 50x10" and pres(x["taux"], cw["taux_max"]) for x in cc))
c1 = ET.nouveau_cas()
ET.appliquer_section(c1, best["section"], "montant")
ET.appliquer_section(c1, BI.section({"nom": "Rond Ø14"}), "barreau")
ET.appliquer_section(c1, BI.section({"nom": "CHS 42.4x3.2"}), "lisse")
chk("appliquer une section par rôle écrit sa spécification au bon endroit", c1["montant"]["section"] == {"nom": "CHS 48.3x2.5"} and c1["remplissage"]["section"] == {"nom": "Rond Ø14"}
    and c1["lisse"]["section"] == {"nom": "CHS 42.4x3.2"})

# ================================================================
print("\n=== 8. État et JSON ===")
e0 = ET.nouvel_etat()
txt = ET.vers_json(e0)
e1 = ET.depuis_json(txt)
chk("aller-retour JSON : un cas identique, version 3", e1["cas"][0] == e0["cas"][0] and e1["actif"] == 0 and e1["version"] == 3)
vieux = json.dumps({"cas": [{"nom": "ancien", "geometrie": {"forme": "L", "troncons": [{"L": 3000}]}, "charges": {"categorie": "D"},
                             "remplissage": {"type": "lisses", "L": 900}}]})
e2 = ET.depuis_json(vieux)
c2 = e2["cas"][0]
chk("un fichier v1 est relu : trois tronçons, q_h de la catégorie D, type déduit « lisses », sections et fixation par défaut, méthode ELS, cas distincts",
    len(c2["geometrie"]["troncons"]) == 3 and c2["geometrie"]["troncons"][0]["L"] == 3000 and c2["charges"]["qh"] == 1.0 and c2["type"] == "lisses"
    and c2["montant"]["section"] == {"nom": "RHS 50x30x3"} and c2["fixation"]["type"] == "platine" and c2["methode"]["mode"] == "els" and c2["charges"]["cumul"] is False)
chk("un cas complété se vérifie", ET.verifier(c2)["statut"] in ("ok", "attention", "nok"))
try:
    ET.depuis_json("{}")
    chk("un fichier sans cas est refusé", False)
except ValueError:
    chk("un fichier sans cas est refusé", True)

# ================================================================
print("\n=== 9. Fixation latérale (nez de dalle), sans montant, rampant, plateforme industrielle ===")
cLat = cas(fixation={"type": "laterale"})
rLat = ET.verifier(cLat)
vLat, plLat, sLat = rLat["montant"]["verif"], rLat["fixation"]["platine"], rLat["fixation"]["soudure"]
chk("platine latérale : le montant est vérifié sur H + d_h = 1150 (console jusqu'au haut de la platine), H = 1100 reste la hauteur de la main courante",
    pres(vLat["H"], 1150.0) and pres(rLat["geometrie"]["H"], 1100.0) and pres(rLat["geometrie"]["H_post"], 1150.0) and rLat["geometrie"]["laterale"] and pres(vLat["M1"], 450 * 1150))
chk("… au centre de la platine : M = P·(H + d_h + b_p/2) = 0,45 × 1225 = 0,551 kN·m, arrachement P = 0,45 kN, V = 0 sous le cas 1",
    plLat["mode"] == "laterale" and pres(plLat["M"], 450 * 1225) and pres(plLat["P"], 450.0) and pres(plLat["V"], 0.0) and plLat["cas_charge"] == "1")
chk("… couple d'ancrages : z = e_x = 100, Z = M/z + P/2 = 5512,5 + 225 = 5737,5 N, F_t = Z/2, F_v = 0",
    pres(plLat["z"], 100.0) and pres(plLat["Z"], 450 * 1225 / 100 + 225) and pres(plLat["Ft"], plLat["Z"] / 2) and pres(plLat["Fv"], 0.0))
chk("… platine en console horizontale : m = e_y/2 − b/2 − 0,8·a·√2 = 50 − 15 − 4,525 = 30,5, e = (b_p − e_x)/2 = 25, b_eff = min(b_p ; 2·min(2πm ; 4m + 1,25e)) = 150, σ_p, t_req",
    pres(plLat["m"], 50 - 15 - 0.8 * 4 * math.sqrt(2)) and pres(plLat["e_bord"], 25.0) and pres(plLat["b_eff"], 150.0)
    and pres(plLat["sigma_p"], 6 * plLat["Z"] * plLat["m"] / (150 * 100)) and pres(plLat["tp_req"], math.sqrt(6 * plLat["Z"] * plLat["m"] / (150 * 235 / 1.5))))
chk("… soudure : cas C8, deux cordons longitudinaux de 150 (la hauteur de la platine) à ±15 (b/2), efforts au point à y_P = 1225 (N = P, V_y = −N_v), le point haut gouverne",
    sLat["res"]["config"] == "C8" and len(sLat["cas"]["params"]["elements"]) == 2
    and all(pres(abs(e["x1"]), 15.0) and pres(abs(e["y1"] - e["y2"]), 150.0) for e in sLat["cas"]["params"]["elements"])
    and pres(sLat["cas"]["params"]["yR"], 1225.0) and pres(sLat["cas"]["efforts"]["N"], 0.45) and pres(sLat["cas"]["efforts"]["Vy"], 0.0) and sLat["position"] == "haut")
chk("… les éléments : montant (sur 1150), main courante, barreaux, soudure, chevilles, « Platine latérale 150 × 150 × 10 »",
    [e["cle"] for e in rLat["elements"]] == ["montant", "lisse", "barreau", "soudure", "ancrage", "platine"] and any("Platine latérale" in e["libelle"] for e in rLat["elements"])
    and rLat["montants"][1]["taux_max"] > r["montants"][1]["taux_max"])
# (le harnais suit, GC-01) la fixation est vérifiée sur CHAQUE montant : en mode q, un montant courant porte plus que l'angle ; en
# mode P (le même P à chaque montant, P₂ = P à l'angle), c'est l'angle — sa torsion se lit sur le résultat qui gouverne
cLatL = cas(geometrie={"forme": "L"}, fixation={"type": "laterale"}, charges={"mode": "P", "P": 1.0})
rLatL = ET.verifier(cLatL)
plL = rLatL["fixation"]["platine"]
chk("montant d'angle en latéral : P₂ (dans le plan de la platine) fait du cisaillement et une torsion M_z = P₂·y_P reprise par les ancrages (F_v,tors > 0) et par les cordons (V_x, torsion transportée)",
    rLatL["montant"]["verif"]["coin"] and plL["Fv_tors"] > 0 and pres(plL["Mz"], rLatL["montant"]["verif"]["P_h2"] * (1150 + 75))
    and pres(rLatL["fixation"]["soudure"]["cas"]["efforts"]["Vx"], rLatL["montant"]["verif"]["P_h2"] / 1e3))
rImp = ET.verifier(cas(fixation={"type": "laterale", "ancrage": {**FX.fixation_defaut()["ancrage"], "n_par_rangee": 3}}))
chk("latéral avec 3 chevilles par rangée : refus (les colonnes vont par paires de part et d'autre du montant)", rImp["fixation"]["platine"]["taux_max"] is None
    and any("paires" in m for m in rImp["messages"]))
rSer = ET.verifier(cas(fixation={"type": "laterale", "ancrage": {**FX.fixation_defaut()["ancrage"], "ey": 40.0}}))
chk("latéral avec e_y = 40 ≤ b + d_0 : refus", rSer["fixation"]["platine"]["taux_max"] is None and any("e_y" in m for m in rSer["messages"]))
rLatB = ET.verifier(cas(fixation={"type": "laterale", "ancrage": {**FX.fixation_defaut()["ancrage"], "type": "boulon"}}))
chk("latéral par boulons M12 8.8 : F_t,Rd = 0,9·f_ub·A_s/γ_M2/γ_F, interaction des boulons", pres(rLatB["fixation"]["platine"]["FtRd"], 0.9 * 800 * 84.3 / 1.25 / 1.5)
    and "F_v/F_v,Rd" in rLatB["fixation"]["platine"]["formule_inter"])
rLatM = ET.verifier(cas("murale", fixation={"type": "laterale"}))
# (le harnais suit, GC-12) au mur, la platine latérale n'a pas d'objet : la console est vérifiée sur sa platine boulonnée (avant : rien n'était vérifié)
chk("au mur, la platine latérale n'a pas d'objet : message, la console est vérifiée sur sa platine boulonnée",
    rLatM["fixation"]["platine"] is not None and rLatM["fixation"]["platine"]["taux_max"] is not None and rLatM["fixation"]["type"] == "platine"
    and any("latérale" in m and "platine boulonnée" in m for m in rLatM["messages"]))
cSM = cas(geometrie={"debut": "mur", "fin": "mur", "troncons": [{"L": 2500, "s_max": 3000, "entraxes": []}, {"L": 2400, "s_max": 1000, "entraxes": []}, {"L": 3600, "s_max": 1000, "entraxes": []}]})
rSM = ET.verifier(cSM)
chk("sans montant (loggia 2,50 m de mur à mur) : la main courante est principale sur L = 2500, pas de montant, éléments lisse et barreaux, aucune fixation, réactions aux murs en messages",
    rSM["statut"] == "attention" and rSM["a_verifier"] == [CH.Q_NON_PRISE] and rSM["lisse"]["role"] == "principal" and pres(rSM["lisse"]["L"], 2500.0) and rSM["montant"] is None and not rSM["montants"]
    and [e["cle"] for e in rSM["elements"]] == ["lisse", "barreau"] and rSM["fixation"]["soudure"] is None and rSM["geometrie"]["sans_montant"]
    and sum(1 for m in rSM["messages"] if "il reprend H = 0,625 kN et V = 0,625 kN" in m) == 2 and rSM["section_montant"]["nom"] == "RHS 50x30x3")
chk("sans montant : les rôles de la bibliothèque sont la main courante et les barreaux, et les candidats de la main courante se calculent",
    ET.roles_du_cas(cSM) == ["lisse", "barreau"] and len(ET.candidats(cSM, "lisse", ["creux"], 15.0)) > 20 and ET.candidats(cSM, "montant") == [])
cRp = cas(geometrie={"pente": 32.0})
rRp = ET.verifier(cRp)
chk("rampant (pente 32°) : la mécanique ne change pas (entraxes mesurés suivant la pente), la phrase le dit, la pente est bornée à 60°",
    pres(rRp["taux_max"], r["taux_max"]) and "rampant, pente 32°" in rRp["geometrie"]["phrase"] and rRp["geometrie"]["pente"] == 32.0
    and ET.normaliser_cas(cas(geometrie={"pente": 90.0}))["geometrie"]["pente"] == 60.0)
chk("catégorie « plateforme industrielle (machines) » : q_h = 0,30 kN/m, origine EN ISO 14122-3 à confirmer", CH.qh_de_categorie("ind") == 0.3
    and "EN ISO 14122-3" in CH.tableau(CH.normaliser({"categorie": "ind"}))[0]["norme"] and "confirmer" in CH.origine_qh(CH.normaliser({"categorie": "ind"})))
# (le contrôle suit, second audit du 23/12/2026 : le type « panneau (verre, tôle, câbles) » promettait un calcul que le module ne fait pas —
# la tension des câbles tire sur les montants d'extrémité ; tests/test_garde_corps_charges.py § 5)
chk("aucun type n'annonce des câbles ; l'aide du panneau et des lisses dit leur calcul à part", not any("câble" in t["libelle"] for t in TY.TYPES.values())
    and all(TY.TYPES[k]["description"].endswith("Câbles tendus : calcul à part, leur tension tire sur les montants d'extrémité.") for k in ("panneau", "lisses")))


# ================================================================
print("\n=== 10. Relecture 3.1 : axes du remplissage, efforts d'ancrage nommés ===")
rL2 = ET.verifier(cas("lisses", geometrie={"forme": "L"}, montant={"section": {"nom": "RHS 60x40x3"}}, lisse={"appuis": "continue"}))
vli = rL2["remplissage"]["verif"]
secL = rL2["remplissage"]["section"]
chk("une lisse intermédiaire est posée h vertical : la poussée horizontale fléchit l'AXE FAIBLE (M₂ sur W_el,z, I_z, V sur A_v,y) — 27,5 % et non 18 % sur l'axe fort",
    vli["axe"] == "faible" and vli["M1"] == 0.0 and vli["M2"] > 0 and pres(vli["sigma"], vli["M2"] / (secL["Wel_z"] * 1e3))
    and pres(vli["fleche"], 500.0 * 900.0 ** 3 / (48 * 210000 * secL["Iz"] * 1e4)) and pres(vli["tau"], vli["V2"] / (secL["Avy"] * 1e2)) and 0.27 < vli["taux_max"] < 0.28)
vbb = ET.verifier(cas())["remplissage"]["verif"]
chk("un barreau plat est de champ : h = 30 dans le sens de la poussée, axe fort (W_el = 8·30²/6 = 1200, I = 18 000)",
    vbb["axe"] == "fort" and vbb["M2"] == 0.0 and pres(vbb["Wy"], 1200.0) and pres(vbb["sigma"], vbb["M1"] / 1200.0))
chk("ME.verifier_barre(axe='faible') met M sur l'axe faible, axe='fort' (défaut) sur l'axe fort",
    ET.verifier_barre(secL, 0.0, 500.0, 900.0, ME.methode_defaut(), 235.0, axe="faible")["M2"] > 0
    and ET.verifier_barre(secL, 0.0, 500.0, 900.0, ME.methode_defaut(), 235.0)["M1"] > 0)
rP = ET.verifier(cas(charges={"mode": "P", "P": 1.2, "cumul": True}))
chk("les efforts à l'ancrage nomment la nature de N : « N = 0,23 kN (compression) » sous q_h + q_v cumulées (plus de signe nu)",
    "N = 0,45 kN (compression)" in rP["fixation"]["soudure"]["efforts_txt"] and "N = 0,00 kN" in ET.verifier(cas())["fixation"]["soudure"]["efforts_txt"])
# (le harnais suit, GC-01) la soudure de CHAQUE montant est vérifiée : celle de M2 (N = q_v·900 = 0,45 kN) gouverne, plus celle de M1 (0,23 kN)
chk("le libellé de l'élément ancrage est court : « Ancrages · 2 × 2 chevilles M12 » (les résistances restent dans les hypothèses)",
    any(e["libelle"] == "Ancrages · 2 × 2 chevilles M12" for e in ET.verifier(cas())["elements"]) and "(N_Rd 9 kN, V_Rd 12 kN)" in FX.texte_ancrage(FX.fixation_defaut()["ancrage"]))

print("\n=== 10. Lot A : chaque pièce à l'acier de SON épaisseur (NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a) ===")
import contextlib  # noqa: E402

from acier import materiaux as MA  # noqa: E402
from acier.soudures import etat as SET  # noqa: E402


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def ctl_pieces() -> bool:
    """Un montant Plat 80x20 (S235) : f_y = 225 (tableau 3.3 ANB, 16 < t ≤ 40 mm) pour LUI, 235 pour la main courante
    RHS 50x30x3 (3 mm) ; une platine de 20 mm : 225 pour sa flexion ; la valeur retenue de l'ensemble = la plus petite
    (σ_adm = 225/1,5 = 150) ; et chaque taux suit sa f_y."""
    r = ET.verifier(cas(montant={"section": {"nom": "Plat 80x20"}}))
    rp = ET.verifier(cas(fixation={**FX.fixation_defaut(), "platine": {**FX.fixation_defaut()["platine"], "tp": 20.0}}))
    r0 = ET.verifier(cas())
    vm, vl = r["montant"]["verif"], r["lisse"]["verif"]
    pl, pl0 = rp["fixation"]["platine"], r0["fixation"]["platine"]
    return (pres(vm["fy"], 225.0) and pres(vm["lim_sigma"], 150.0) and pres(vl["fy"], 235.0) and pres(r["acier"]["fy"], 225.0)
            and pres(r["limites"]["sigma"], 150.0) and "16 < t ≤ 40 mm" in ET.origine_retenue(r["acier"])
            # (la suite suit, audit du 23/12/2026, CORN-01) les ailes gouvernent la platine par défaut : σ_ailes au lieu de σ_p
            and pres(pl["fy"], 225.0) and pres(pl["lim_sigma"], 150.0) and pres(pl["taux_platine"], pl["sigma_ailes"] / 150.0)
            and pres(pl0["fy"], 235.0) and pres(pl0["taux_platine"], pl0["sigma_ailes"] / (235.0 / 1.5))
            and pres(r0["acier"]["fy"], 235.0) and ET.origine_retenue(r0["acier"]) == "")


def ctl_soudure_S355() -> bool:
    """La soudure du montant (Eurocode) en S355 : f_u = 470 (tableau 3.3 ANB, 3 ≤ t ≤ 100 mm ; l'EN donnait 510), la
    platine de 10 mm étant la pièce la plus faible ; la note retient f_u = 470."""
    r = ET.verifier(cas(methode={"mode": "eurocode", "nuance": "S355"}))
    s = r["fixation"]["soudure"]["res"]
    return pres(s["acier"]["fu"], 470.0) and pres(s["resistances"]["f_vw_d"], 470.0 / (math.sqrt(3) * 0.9 * 1.25)) and pres(r["acier"]["fu"], 470.0)


chk("chaque élément à SA f_y : montant Plat 80x20 → 225, main courante RHS 50x30x3 → 235, platine de 20 mm → 225 ; valeur retenue de l'ensemble 225 (σ_adm 150) et sa provenance dite",
    ctl_pieces())
chk("soudure du montant en S355 (Eurocode) : f_u = 470 et f_vw,d = 241,2 N/mm² (au lieu de 510 et 261,7)", ctl_soudure_S355())
cs = FX.cas_soudure(BI.section({"nom": "Plat 50x10"}), 0.0, 1.0, 0.0, 1000.0, FX.fixation_defaut()["soudure"], 20.0, ME.methode_defaut(), "S235")
chk("plat soudé (C3 sur un plat) : la platine de 20 mm est la pièce A de la soudure (t_A = t_p), f_y min 225 pour une pleine pénétration",
    cs["config"] == "C3" and pres(cs["params"]["tA"], 20.0) and pres(SET.acier_cordon(cs["params"], "C3")["fy_min"], 225.0))
cl = FX.cas_soudure_laterale(BI.section({"nom": "CHS 48.3x3.2"}), 1.0, 0.0, 0.0, 600.0, FX.fixation_defaut()["soudure"], 150.0, 12.0, ME.methode_defaut(), "S355")
chk("platine latérale (C8) : les épaisseurs connues passent au moteur des soudures (t_A = 12 de la platine, t_B = 3,2 du tube)",
    pres(cl["params"]["tA"], 12.0) and pres(cl["params"]["tB"], 3.2) and SET.acier_cordon(cl["params"], "C8")["A"]["t"] == 12.0)
chk("épaisseur d'une section : paroi d'un tube (et son produit), plus petite dimension d'un plat, diamètre d'un rond",
    BI.epaisseur(BI.section({"nom": "CHS 48.3x3.2"})) == (3.2, "creux_chaud") and BI.epaisseur(BI.section({"nom": "Plat 30x8"})) == (8.0, "lamine")
    and BI.epaisseur(BI.section({"nom": "Rond Ø20"})) == (20.0, "lamine")
    and BI.epaisseur(BI.section({"nom": next(n for n, s in BI.standards().items() if s["famille"] == "RHS-F")}))[1] == "creux_froid")
rr = ET.verifier(cas(fixation={**FX.fixation_defaut(), "platine": {**FX.fixation_defaut()["platine"], "tp": 300.0}}))
chk("une platine de 300 mm (au-delà du tableau 3.3 ANB) : refus nommé, aucune valeur inventée",
    rr["statut"] == ET.REFUS and any("3.3 ANB" in m for m in rr["messages"]) and rr["acier"]["fy"] is not None)
# la vérification n'emploie jamais l'acier SANS pièce (le nombre du nom, réservé aux libellés de l'écran Streamlit)
vrai_acier = ET.acier


def acier_strict(meth, sec=None, t=None, produit="lamine", piece=""):
    if sec is None and t is None:
        raise AssertionError("acier sans pièce dans la vérification")
    return vrai_acier(meth, sec, t, produit, piece)


with mutant(ET, "acier", acier_strict):
    try:
        for c_ in (cas(), cas("murale"), cas(methode={"mode": "eurocode"}), cas(fixation={**FX.fixation_defaut(), "type": "laterale"})):
            ET.verifier(c_)
            ET.candidats(c_, "montant", masse_max=5.0)
        jamais_sans_piece = True
    except AssertionError:
        jamais_sans_piece = False
chk("la vérification et les candidats n'emploient jamais l'acier sans pièce (le nombre du nom n'entre dans aucune résistance)", jamais_sans_piece)
# les mutations : chacune doit faire rougir le contrôle qui la surveille
with mutant(ET.MA, "fy", lambda n, t, produit="lamine": MA.nominale(n)):
    chk("mutation « f_y nominale quelle que soit l'épaisseur » : le contrôle des pièces rougit", not ctl_pieces())
with mutant(ET, "acier_retenu", lambda pieces: dict(vrai_acier(ME.methode_defaut(), t=3.0), pieces=[])):
    chk("mutation « valeur retenue = la pièce la plus mince » : le contrôle des pièces rougit", not ctl_pieces())
with mutant(SET.MA, "fu", lambda n, t, produit="lamine": 510.0 if "S355" in n else 360.0):
    chk("mutation « f_u du tableau 3.1 de l'EN (510 en S355) » : le contrôle de la soudure rougit", not ctl_soudure_S355())

print("\n=== 11. Lot A, deuxième passe : épaisseur requise de la platine (S4), limite commune (S6), produit des tubes (S7) ===")
from acier.flambement import section as SEC  # noqa: E402
from acier.garde_corps import methode as MTH  # noqa: E402


def platine_tp(qh: float, tp: float, ey: float = 80.0):
    """La platine jouée à l'épaisseur t_p, ses ancrages à e_y (80 mm : elle travaille de face, m = m_y ; 100 : ses ailes gouvernent)."""
    c = cas()
    c["charges"].update(categorie="perso", qh=qh)
    c["fixation"] = {**FX.fixation_defaut(), "platine": {**FX.fixation_defaut()["platine"], "tp": tp}, "ancrage": {**FX.fixation_defaut()["ancrage"], "ey": ey}}
    return ET.verifier(c)["fixation"]["platine"]


def ctl_tp_requis() -> bool:
    """S4 : l'épaisseur requise se lit à la f_y de SON épaisseur. Platine S235 de 15 mm (f_y 235) sous q_h = 4,2 kN/m :
    à 235, t_req = 17,02 mm — mais à 17 mm f_y = 225 (tableau 3.3 ANB, 16 < t ≤ 40) : t_req = 17,02·√(235/225) = 17,40 mm
    (σ_adm 150). Le taux de la platine (sa propre f_y) ne change pas ; une platine de 20 mm (déjà à 225) et une de 10 mm
    sous la charge par défaut (t_req 5,87 mm) non plus.
    (La suite suit, audit du 23/12/2026, CORN-01) Ces platines-là travaillent de face : leurs ancrages à e_y = 80 mm. À 100 mm, leurs
    ailes gouvernent, à la même règle : M = 4,2·0,9·1,1 = 4,158 kN·m, √(√3·M/(150 × 156,7)) = 17,51 → √(√3·M/(150 × 150)) = 17,89 mm."""
    p15, p20, p10, pa = platine_tp(4.2, 15.0), platine_tp(4.2, 20.0), platine_tp(0.5, 10.0), platine_tp(4.2, 15.0, 100.0)
    t235 = math.sqrt(6 * p15["Mp"] / (p15["b_eff"] * 235.0 / 1.5))
    return (16.0 < t235 < 17.1 and pres(p15["tp_req"], math.sqrt(6 * p15["Mp"] / (p15["b_eff"] * 225.0 / 1.5))) and pres(p15["lim_req"], 150.0)
            and abs(p15["tp_req"] - 17.40) < 0.005 and pres(p15["taux_platine"], p15["sigma_p"] / (235.0 / 1.5))
            and pres(p20["tp_req"], p15["tp_req"]) and pres(p20["lim_req"], 150.0)
            and pres(p10["tp_req"], math.sqrt(6 * p10["Mp"] / (p10["b_eff"] * 235.0 / 1.5))) and pres(p10["lim_req"], 235.0 / 1.5)
            and abs(pa["tp_req"] - math.sqrt(math.sqrt(3) * 4.158e6 / (150 * 150.0))) < 0.005 and abs(pa["tp_req"] - 17.89) < 0.005 and pres(pa["lim_req"], 150.0))


def ctl_limite_commune() -> bool:
    """S6 : σ_adm dépend de la nuance ET de l'épaisseur de chaque pièce — le texte de méthode le dit, et la limite
    commune (la valeur retenue, la plus faible) se dit telle quand les pièces n'ont pas la même f_y (Plat 80x20 : 225 ;
    main courante : 235) ; rien quand toutes ont la même (le cas par défaut)."""
    p = next(s for s in MTH.SECTIONS if s["titre"].startswith("Vérification à l'ELS"))["paragraphes"][0]
    r = ET.verifier(cas(montant={"section": {"nom": "Plat 80x20"}}))
    return ("dérivées de la nuance et de l'épaisseur de chaque pièce (tableau 3.3 ANB" in p and "156,7 N/mm² pour le S235 jusqu'à 16 mm" in p
            and ET.texte_limite_commune(r["acier"]) == " (valeur la plus faible ; chaque élément à la sienne)"
            and ET.texte_limite_commune(ET.verifier(cas())["acier"]) == "")


def ctl_produit_tubes() -> bool:
    """S7 (R2) : la correspondance famille → produit des tubes du garde-corps est FABRICATION de acier/flambement/section.py."""
    return (set(BI.CREUX_CHAUD) == {f for f, v in SEC.FABRICATION.items() if v == "creux_chaud"}
            and set(BI.CREUX_FROID) == {f for f, v in SEC.FABRICATION.items() if v == "creux_froid"}
            and all(BI.epaisseur(BI.section({"nom": n}))[1] == SEC.produit(CAT.par_nom()[n])
                    for n, s in BI.standards().items() if s["famille"] in SEC.FABRICATION and BI.est_creux(s)))


chk("S4 · épaisseur requise de la platine à la f_y de SON épaisseur (15 mm sous q_h 4,2 : 17,02 → 17,40 mm, σ_adm 150) ; taux inchangé",
    ctl_tp_requis())
chk("S6 · σ_adm dérivée de la nuance ET de l'épaisseur de chaque pièce ; la limite commune se dit « la plus faible » quand les pièces diffèrent",
    ctl_limite_commune())
chk("S7 · le produit des tubes du garde-corps (fini à chaud, formé à froid) est celui de section.FABRICATION", ctl_produit_tubes())
with mutant(FX, "tp_requis", lambda Mp, b, lim, lim_de=None: (math.sqrt(6 * Mp / (b * lim["sigma"])), lim)):
    chk("mutation « épaisseur requise à la f_y de la platine actuelle » (le défaut d'avant) : le contrôle rougit", not ctl_tp_requis())
with mutant(ET, "texte_limite_commune", lambda ac: ""):
    chk("mutation « limite commune sans le dire » : le contrôle rougit", not ctl_limite_commune())
with mutant(BI, "CREUX_FROID", ("CHS-F", "SHS-F")):
    chk("mutation « une copie de la correspondance qui oublie le RHS-F » : le contrôle rougit", not ctl_produit_tubes())

print("\n=== 12. Lot A, troisième passe (E6) : une hauteur négative est refusée, par un message nommé ===")
import inspect  # noqa: E402
import textwrap  # noqa: E402


def fonction_mutee(fn, remplacements):
    """``fn`` réécrite dans SA source (mutation de SOURCE) : chaque « avant » de ``remplacements`` doit y figurer une fois,
    sinon la mutation est périmée et la suite s'arrête."""
    src = textwrap.dedent(inspect.getsource(fn))
    for avant, apres in remplacements:
        if src.count(avant) != 1:
            raise AssertionError(f"mutation périmée : « {avant} » ({src.count(avant)} fois dans {fn.__name__})")
        src = src.replace(avant, apres)
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src, fn.__code__.co_filename, "exec"), ns)
    return ns[fn.__name__]


def ctl_hauteur_negative() -> bool:
    """E6 : H = −1100 mm (et −1 mm) : refus nommé « Refus : hauteur négative (H = -1100 mm) », aucun élément vérifié, aucun
    taux — le moteur rendait un calcul (M = P·H < 0, flèche admissible H/100 < 0, « > 999 % », « Non conforme ») ; H =
    1100 mm (et la hauteur vide, prise par défaut) : le calcul de toujours."""
    def avec_h(h):
        c = cas()
        c["geometrie"] = {**c["geometrie"], "H": h}
        return ET.verifier(c)
    r, r1, r0, rv = avec_h(-1100.0), avec_h(-1.0), avec_h(1100.0), avec_h(None)
    # lot B (brief v12 § 19.2) : le nombre s'écrit à la française (signe « − ») — le harnais suit ; (étape 5, E3 — la suite SUIT) un
    # refus répète la hauteur comme son champ l'écrit, les milliers séparés (``acier.ecriture.exacte`` : « −1 100 », avant « −1100 »)
    return (r["statut"] == ET.REFUS and "Refus : hauteur négative (H = −1\u202f100 mm)" in r["messages"] and r["taux_max"] is None
            and not r["elements"] and r["montant"] is None and r1["statut"] == ET.REFUS
            and "Refus : hauteur négative (H = −1 mm)" in r1["messages"]
            and r0["statut"] != ET.REFUS and r0["taux_max"] is not None and rv["statut"] != ET.REFUS
            and pres(rv["taux_max"], r0["taux_max"]) and not any("hauteur négative" in m for m in r0["messages"]))


chk("E6 · hauteur négative (H = −1100 mm, −1 mm) : refus nommé, aucun calcul rendu ; H = 1100 mm inchangé", ctl_hauteur_negative())
with mutant(ET, "_verifier", fonction_mutee(ET._verifier, [("    if H <= 0:\n", "    if False:\n"),
                                                            ('    if ana["messages"] or H <= 0:\n', '    if ana["messages"]:\n')])):
    chk("mutation de source « hauteur négative calculée » (le défaut d'avant) : le contrôle rougit", not ctl_hauteur_negative())

print("\n=== 13. Lot B (brief v12 § 19.1 point 8, § 19.2) : hauteur nulle refusée, champ vide = 1 100 mm dit, nombres à la française ===")


def ctl_hauteur_nulle_vide() -> bool:
    """H = 0 : refus nommé « Refus : hauteur nulle (H = 0 mm) », comme une hauteur négative (il était pris pour 1 100 mm
    sans message) ; champ VIDE (None ou « ») : 1 100 mm, et le message le dit ; H = −1100,5 : « H = −1 100,5 mm » (et non
    « -1100.5 »)."""
    def avec_h(h):
        c = cas()
        c["geometrie"] = {**c["geometrie"], "H": h}
        return ET.verifier(c)
    r0, rv, rs, rd, r5 = avec_h(0.0), avec_h(None), avec_h(""), avec_h(1100.0), avec_h(-1100.5)
    return (r0["statut"] == ET.REFUS and "Refus : hauteur nulle (H = 0 mm)" in r0["messages"] and r0["taux_max"] is None
            and not r0["elements"]
            and rv["statut"] != ET.REFUS and rv["geometrie"]["H"] == 1100.0 and rv["geometrie"]["H_defaut"]
            and ET.MSG_H_DEFAUT in rv["messages"] and ET.MSG_H_DEFAUT == "Hauteur non saisie : H = 1\u202f100 mm par défaut"
            and rs["geometrie"]["H_defaut"] and pres(rv["taux_max"], rd["taux_max"])
            and not rd["geometrie"]["H_defaut"] and ET.MSG_H_DEFAUT not in rd["messages"]
            and "Refus : hauteur négative (H = −1\u202f100,5 mm)" in r5["messages"])


chk("H = 0 refusé (« hauteur nulle ») ; champ vide : 1 100 mm, message « Hauteur non saisie : H = 1 100 mm par défaut » ; "
    "H = −1 100,5 mm écrit à la française", ctl_hauteur_nulle_vide())
with mutant(ET, "_verifier", fonction_mutee(ET._verifier, [("    if H <= 0:\n", "    if H < 0:\n"),
                                                            ('    if ana["messages"] or H <= 0:\n', '    if ana["messages"] or H < 0:\n')])):
    chk("mutation de source « hauteur nulle calculée » (le défaut d'avant) : le contrôle rougit", not ctl_hauteur_nulle_vide())
with mutant(ET, "_verifier", fonction_mutee(ET._verifier, [("        out[\"messages\"].append(MSG_H_DEFAUT)\n", "        pass\n")])):
    chk("mutation de source « champ vide pris en silence » : le contrôle rougit", not ctl_hauteur_nulle_vide())
with mutant(ET, "_verifier", fonction_mutee(ET._verifier, [("(H = {EC.exacte(H)} mm)", "(H = {H:g} mm)")])):
    chk("mutation de source « H = -1100.5 mm » (point décimal) : le contrôle rougit", not ctl_hauteur_nulle_vide())


def ctl_refus_virgule() -> bool:
    """Lot B (brief v12 § 19.2) : une platine de 260,5 mm au-delà du tableau 3.3 ANB — le refus de la table à la virgule."""
    c = cas()
    c["fixation"]["platine"]["tp"] = 260.5
    return "Refus : S235 laminé de 260,5 mm : le tableau 3.3 ANB s'arrête à 250 mm (f_y)" in ET.verifier(c)["messages"]


chk("platine de 260,5 mm : « Refus : S235 laminé de 260,5 mm : le tableau 3.3 ANB s'arrête à 250 mm (f_y) » (et non 260.5)",
    ctl_refus_virgule())


def ctl_refus_grand() -> bool:
    """Une platine de 1 234 567,5 mm : le refus la redit telle que tapée — la table l'écrivait à six chiffres."""
    c = cas()
    c["fixation"]["platine"]["tp"] = 1234567.5
    return "Refus : S235 laminé de 1\u202f234\u202f567,5 mm : le tableau 3.3 ANB s'arrête à 250 mm (f_y)" in ET.verifier(c)["messages"]   # (espaces fines)


chk("platine de 1 234 567,5 mm : « Refus : S235 laminé de 1 234 567,5 mm : … » (et non « 1.23457e+06 mm », ni « 1,23457e+06 »)", ctl_refus_grand())
# (27/12/2026, réunion de l'étape 5 — la suite SUIT) l'épaisseur refusée est redite comme saisie par ``etat.acier``
# (``ecriture.exacte`` : « 1 234 567,5 mm », que la table écrivait « 1.23457e+06 ») : c'est cet écrivain que la mutation retire
with mutant(ET.EC, "exacte", lambda x: f"{x:g}"):
    chk("mutation « refus de la table relayé tel quel (260.5 mm, 1.23457e+06 mm) » : les deux contrôles rougissent",
        not ctl_refus_virgule() and not ctl_refus_grand())


def ctl_nombres_limites() -> bool:
    """Lot B (contre-vérification du bloc) : H = −0,04 mm s'écrit « H = −0,04 mm » (et non « −0 mm », la même famille
    que « 80 mm > 80 mm ») ; H = 0, « H = 0 mm » (et non « 0,000000 ») ; une platine de −2,5 mm, « épaisseur invalide :
    −2,5 mm » (et non le repr « -2.5 »)."""
    def avec(h=1100.0, tp=None):
        c = cas()
        c["geometrie"] = {**c["geometrie"], "H": h}
        if tp is not None:
            c["fixation"]["platine"]["tp"] = tp
        return ET.verifier(c)["messages"]
    return ("Refus : hauteur négative (H = −0,04 mm)" in avec(-0.04) and "Refus : hauteur nulle (H = 0 mm)" in avec(0.0)
            and "Refus : l'épaisseur de platine t_p = −2,5 mm — la valeur doit être positive" in avec(tp=-2.5))
    # (le harnais suit, GC-E07) une platine d'épaisseur négative est refusée par son NOM avant le calcul (etat.controle_cas)


chk("H = −0,04 mm écrit « −0,04 » (pas « −0 ») ; H = 0 : « 0 mm » ; platine de −2,5 mm : « épaisseur invalide : −2,5 mm » "
    "(pas « -2.5 »)", ctl_nombres_limites())
import acier.ecriture as ECR  # noqa: E402
import acier.formats as FMT  # noqa: E402
# (étape 5, E3 — la suite SUIT : la hauteur refusée est répétée par ``acier.ecriture.exacte``, plus par ``f_ecart`` ; la mutation
#  vise l'écrivain d'aujourd'hui. Celle des textes comparés par ``f_ecart`` (« −0 » ≠ « 0 ») n'a plus d'objet ici : ``exacte``
#  n'arrondit pas)
with mutant(ECR, "exacte", lambda x: FMT.f0(x)):
    chk("mutation « f0 seul » (« H = −0 mm ») : le contrôle rougit", not ctl_nombres_limites())
# (le harnais suit, GC-E07) l'épaisseur négative est refusée par etat.controle_saisie, qui écrit le nombre par etat._nb
with mutant(ET, "_nb", lambda x: repr(x)):
    chk("mutation « t_p = -2.5 » (repr) : le contrôle rougit", not ctl_nombres_limites())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
