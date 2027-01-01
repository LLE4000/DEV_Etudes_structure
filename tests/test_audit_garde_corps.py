# -*- coding: utf-8 -*-
"""Audit du 28/11/2026 — module Garde-corps : chaque constat corrigé a sa section, sur un cas chiffré, l'ANCIEN et le
NOUVEAU résultat écrits dans l'intitulé du contrôle. Chaque contrôle rougit si on retire sa correction (essai fait sur une
copie des fichiers, rapport de l'audit). Les défauts non conservatifs d'abord (GC-01, GC-02/E04, GC-E01, puis les majeurs),
puis le reste. Les choix de modèle (GC-08/E03 P-5, GC-E09 cas 3, GC-14, GC-E22, GC-E24) ne sont pas codés : ils sont écrits
dans docs/acier/GARDE_CORPS.md (« Audit du 28/11/2026 — choix à trancher par le bureau »).

    /usr/bin/python3.12 tests/test_audit_garde_corps.py
"""
import copy
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.garde_corps import bibliotheque as BI  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import formules as FO  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from api_web import garde_corps as G  # noqa: E402
from api_web import routeur as R  # noqa: E402
from note_cas_outils import texte_du_cas  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:300]}]" if info and not cond else ""))


def pres(a, b, tol=2e-3):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cas(type_="barreaudage", **kw):
    c = ET.nouveau_cas("Essai", type_)
    for k, v in kw.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


def taux(r, cle):
    return next((e["taux"] for e in r["elements"] if e["cle"] == cle), None)


def saisir(*pas, etat=None):
    e = etat or G.nouvel_etat()
    for ch, v in pas:
        m = G.modifier(e, ch, v)
        assert m is None, (ch, v, m)
    return e


def texte_note(c):
    """Ce que la note PDF du garde-corps écrit. (01/01/2027 — la suite SUIT la note A3 : le cas et l'endroit sous le titre de chaque chapitre.)"""
    return texte_du_cas(NT.generer_note(ET.nouvel_etat(), c, {"nom_projet": "Audit", "partie": "GC", "indice": "A", "date": "28/11/2026"}))


def troncons(*ls):
    """Trois tronçons (L, s_max, entraxes) — les absents à 3600 / 1000."""
    out = [{"L": L, "s_max": s, "entraxes": list(e)} for L, s, e in ls]
    while len(out) < 3:
        out.append({"L": 3600.0, "s_max": 1000.0, "entraxes": []})
    return out


L_3000 = troncons((3000.0, 1000.0, ()), (3000.0, 1000.0, ()))

# ====================================================================== non conservatifs
print("=== GC-01 · la fixation de CHAQUE montant (non conservatif, critique) ===")
c01 = cas(geometrie={"forme": "L", "troncons": L_3000}, charges={"categorie": "D"}, montant={"section": {"nom": "RHS 60x40x4"}},
          fixation={"platine": {"bp": 200.0, "lp": 150.0, "tp": 10.0}, "ancrage": {**FX.fixation_defaut()["ancrage"], "ex": 120.0}})
r01 = ET.verifier(c01)
pl01 = r01["fixation"]["platine"]
chk("GC-01 · L 3000/1000 + 3000/1000, catégorie D, RHS 60x40x4, b_p 200, e_x 120 : ancrages 72,0 % (sur l'angle M4, F_t = 4,32 kN) → 103,3 % "
    "sur le montant courant M2 (F_t = 6,11 kN), platine 56,2 % → 79,5 %, statut « ok » → « nok »",
    pres(pl01["taux_boulons"], 1.0334) and pres(pl01["Ft"], 6111.1) and pl01["element"] == "M2" and pres(taux(r01, "platine"), 0.7949)
    and r01["statut"] == "nok", (pl01["taux_boulons"], pl01["Ft"], pl01.get("element"), r01["statut"]))
r01l = ET.verifier(cas(geometrie={"forme": "L", "troncons": L_3000}, fixation={"type": "laterale"}))
chk("GC-01 · la même L en fixation latérale, catégorie A : ancrages 26,6 % (angle) → 53,1 % (montant courant)",
    pres(r01l["fixation"]["platine"]["taux_boulons"], 0.5312) and r01l["fixation"]["platine"]["element"] != r01l["montant"]["nom"],
    (r01l["fixation"]["platine"]["taux_boulons"], r01l["fixation"]["platine"].get("element")))

print("\n=== GC-02 / GC-E04 · la charge Q de la main courante jusqu'aux appuis (non conservatif, critique) ===")
r02 = ET.verifier(cas(charges={"Q": 1.0}))
m02 = r02["montant"]["verif"]
# (03/12/2026, constat 3 du cahier — le harnais suit : la soudure du tube a ses coins EXACTS, quatre quarts de cercle au lieu
# de seize cordes ; −0,28 % sur le taux de la soudure : 191,47 → 190,93 %, 92,39 → 92,13 %)
chk("GC-02 · défaut + Q = 1 kN (« somme ») : montant P₁ = 450 → 1450 N, η 63,7 % → 205,3 %, soudure 59,3 → 190,9 %, ancrages 55,0 → 236,9 %, « ok » → « nok »",
    pres(m02["P1"], 1450.0) and pres(m02["taux_max"], 2.0534) and pres(taux(r02, "soudure"), 1.9093) and pres(taux(r02, "ancrage"), 2.3689)
    and r02["statut"] == "nok", (m02["P1"], m02["taux_max"], taux(r02, "soudure"), taux(r02, "ancrage")))
r02m = ET.verifier(cas(charges={"Q": 1.0}, methode={"comb": "max"}))
chk("GC-02 · Q = 1 kN en « max » (Q seule, cas à part) : montant P₁ = 450 → 1000 N, η 63,7 % → 141,6 %",
    pres(r02m["montant"]["verif"]["P1"], 1000.0) and pres(r02m["montant"]["verif"]["taux_max"], 1.416), r02m["montant"]["verif"]["P1"])
r02w = ET.verifier(cas("murale", charges={"Q": 1.0}))
chk("GC-E04 · murale + Q = 1 kN : la console d'appui est tirée par R_h = 450 → 1450 N (sa platine aussi)",
    max(e[2] for v in r02w["consoles"] for e in v["efforts_fixation"]) == 1450.0 and pres(r02w["fixation"]["platine"]["Z"], 1450.0 / 2),
    [max(e[2] for e in v["efforts_fixation"]) for v in r02w["consoles"]])
c02s = cas(geometrie={"debut": "mur", "fin": "mur", "troncons": troncons((3600.0, 4000.0, ()))}, charges={"Q": 1.0})
r02s = ET.verifier(c02s)
chk("GC-E04 · sans montant 3,60 m + Q = 1 kN : chaque mur reprend H = 0,90 → 1,90 kN (Q contre le mur), nommé par le moteur et lu par la note",
    [round(x["H"]) for x in r02s["reactions_murs"]] == [1900, 1900] and "il reprend H = 1,90 kN" in " ".join(r02s["messages"])
    and "il reprend H = 1,90 kN" in texte_note(c02s), r02s["reactions_murs"])

print("\n=== GC-E01 · une soudure refusée ne disparaît plus (non conservatif, critique) ===")
r_e01 = ET.verifier(cas(fixation={"soudure": {**FX.fixation_defaut()["soudure"], "a": 2.5}}))
chk("GC-E01 · gorge a = 2,5 mm : statut « ok » (63,7 %, sans soudure, aucun message) → « refus », « aucun cordon utile » en tête des messages",
    r_e01["statut"] == ET.REFUS and r_e01["messages"][0].startswith("Refus : soudure — aucun cordon utile"), (r_e01["statut"], r_e01["messages"][:2]))
r_e01t = ET.verifier(cas(fixation={"soudure": {**FX.fixation_defaut()["soudure"], "troncons": {"n": 1, "l": 10.0}}}))
chk("GC-E01 · un seul tronçon de 10 mm : « ok » → « refus »", r_e01t["statut"] == ET.REFUS, r_e01t["statut"])
e_e01 = saisir((["fixation", "soudure", "a"], "2,5"))
out = G.resultat(e_e01, avec_optimaux=False)
chk("GC-E01 · l'écran : « Fixation Conforme · 55 % » → « Calcul impossible » et le motif", "Calcul impossible" in out["resultat"] and "aucun cordon utile" in out["resultat"])
t_e01 = texte_note(e_e01["cas"][0])
chk("GC-E01 · la note : « CONFORME » et « … ancrage vérifiés » → « CALCUL IMPOSSIBLE », le motif, et plus « ancrage vérifiés »",
    "aucun cordon utile" in t_e01 and "ancrage vérifiés" not in t_e01 and "CONFORME" not in t_e01.replace("NON CONFORME", ""), t_e01[:200])

print("\n=== GC-E05 · une fixation refusée ne se dit plus « Conforme » (non conservatif, majeur) ===")
r_e05 = ET.verifier(cas(fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "ex": 40.0}}))
chk("GC-E05 · e_x = 40 mm < h_p = 50 mm : statut « ok » (89 % en panneau, 64 % ici) → « refus », le motif en tête",
    r_e05["statut"] == ET.REFUS and "e_x = 40 mm" in r_e05["messages"][0], (r_e05["statut"], r_e05["messages"][:1]))
r_e05l = ET.verifier(cas(fixation={"type": "laterale", "ancrage": {**FX.fixation_defaut()["ancrage"], "n_par_rangee": 3}}))
chk("GC-E05 · latéral, 3 chevilles par rangée : « Conforme · 21 % » → « refus » (par paires)", r_e05l["statut"] == ET.REFUS and "paires" in r_e05l["messages"][0])

print("\n=== GC-03 / GC-E02 · la platine tirée : l'enveloppe M/e_x + N_t/2 (non conservatif, majeur) ===")
r03 = ET.verifier(cas("murale", charges={"categorie": "C5"}))
p03 = r03["fixation"]["platine"]
z03 = next(s for s in FO.platine(r03)["subs"] if s.nom == "Z")
# (la suite suit, audit du 23/12/2026, CORN-17) la platine arrachée fait levier : Q = 1350·(40,475²/2 − 525)/(25·40,475 + 25²/3 + 525) = 227 N,
# F_t = 675 + 227/2 = 789 N, 13,1 % (Z ne change pas)
chk("GC-03 · murale C5, cas 1 (M = 0, N_t = 2,7 kN) : Z = 900 → 1350 N (N_t/2), F_t = 450 → 675 N + Q/2 = 789 N, η_t 7,5 → 13,1 % ; la ligne Z de la note se ré-évalue (False → True)",
    p03["cas_charge"] == "1" and pres(p03["Z"], 1350.0) and pres(p03["levier"]["Q"], 227.44) and pres(p03["Ft"], 788.72) and pres(p03["taux_t"], 0.13145) and FO.verifier(z03)[0],
    (p03["Z"], p03["levier"], p03["Ft"], FO.verifier(z03)))
p03k = ET.verifier(cas("murale", charges={"categorie": "C5", "cumul": True}))["fixation"]["platine"]
chk("GC-E02 · murale C5 cumulée : Z = (45000 + 2700·25)/75 = 1500 → max(1500 ; 45000/100 + 1350) = 1800 N", pres(p03k["Z"], 1800.0), p03k["Z"])

print("\n=== GC-04 / GC-E12 · la soudure d'un plat d'angle porte P₂ (non conservatif, majeur) ===")
c04 = cas(geometrie={"forme": "L", "troncons": L_3000}, montant={"section": {"nom": "Plat 80x20"}}, fixation={"type": "soudee"})
s04 = ET.verifier(c04)["fixation"]["soudure"]
chk("GC-04 · L 3000 + 3000, montant Plat 80x20 soudé, angle P₁ = P₂ = 0,25 kN : soudure C3 32,85 % (P₂ ignoré) → C8 sur le contour 76,65 %",
    s04["cas"]["config"] == "C8" and pres(s04["taux"], 0.7665), (s04["cas"]["config"], s04["taux"]))
sec60 = BI.section({"nom": "Plat 60x12"})
t_e12 = FX.verifier_soudure(FX.cas_soudure(sec60, 0.0, 0.225, 0.2, 1100.0, FX.fixation_defaut()["soudure"], 10.0, ME.methode_defaut(), "S235"))["taux"]
t_e12_0 = FX.verifier_soudure(FX.cas_soudure(sec60, 0.0, 0.225, 0.0, 1100.0, FX.fixation_defaut()["soudure"], 10.0, ME.methode_defaut(), "S235"))["taux"]
chk("GC-E12 · Plat 60x12, P₁ = 0,225, P₂ = 0,2 kN, L = 1100 : 52,6 % → 130,4 % ; sans P₂, 52,6 % (C3, inchangé)", pres(t_e12, 1.3043) and pres(t_e12_0, 0.5256), (t_e12, t_e12_0))

print("\n=== GC-05 · la pression q_r du remplissage jusqu'aux montants et à la fixation (non conservatif, majeur) ===")
r05 = ET.verifier(cas(charges={"qr": 1.5}))
m05 = r05["montant"]["verif"]
chk("GC-05 · barreaudage, q_r = 1,5 kN/m² : montant sans cas 4 (63,7 %) → cas 4 à 91,9 % (R = 641 N à 1100 et à 100 mm, M = 0,770 kN·m), soudure 59,3 → 92,1 % (coins exacts), ancrages 55,0 → 85,5 %",
    pres(m05["cas_taux"].get("4"), 0.9190) and m05["cas_charge"] == "4" and pres(m05["M1"], 769500.0) and pres(taux(r05, "soudure"), 0.9213)
    and pres(taux(r05, "ancrage"), 0.8550), (m05["cas_taux"], m05["M1"], taux(r05, "soudure"), taux(r05, "ancrage")))
li05 = r05["lisse"]["verif"]
chk("GC-05 · la main courante reprend sa part q₄ = q_r·L_b/2 = 0,7125 N/mm (cas 4) : absente → présente", pres(li05["q4"], 0.7125) and "4" in li05["cas_taux"], li05.get("q4"))
chk("GC-05 · q_r = 0,5 (défaut) : le cas 4 ne gouverne pas, le montant reste à 63,7 %", pres(ET.verifier(cas())["montant"]["verif"]["taux_max"], 0.6373))

print("\n=== GC-06 · main courante continue : la réaction de la poutre continue sur les montants (non conservatif, majeur) ===")
# (second audit, 23/12/2026 — le harnais suit) la réaction se prend la charge sur les travées LES PLUS DÉFAVORABLES : 1,143 → 1,223·q·L
# (137/112) sur quatre travées, 1,10 → 1,20 sur trois (recalcul : tests/test_garde_corps_charges.py § 2)
m06 = ET.verifier(cas(lisse={"appuis": "continue"}))["montant"]["verif"]
chk("GC-06 · défaut en continue (4 × 900) : M2 P₁ = 450 → 550,4 N (1,223·q·L ; 514,3 avant le second audit), η 63,7 % → 78,0 %", pres(m06["P1"], 550.45) and pres(m06["taux_max"], 0.7795)
    and pres(m06["kR"], 137 / 112), (m06["P1"], m06["taux_max"]))
c06w = ET.verifier(cas("murale", lisse={"appuis": "continue"}))
chk("GC-06 · murale en continue : la console C2 R_v = 450 → 550,4 N", pres(max(v["Rv"] for v in c06w["consoles"]), 550.45), [v["Rv"] for v in c06w["consoles"]])
R06 = ME.reactions_continue([1.0] * 3)
chk("GC-06 · trois moments, travées égales, la pire disposition : 0,45 / 1,2 / 1,2 / 0,45 qL ; deux travées 1,25 qL", [round(x, 4) for x in R06] == [0.45, 1.2, 1.2, 0.45]
    and pres(ME.reactions_continue([1.0, 1.0])[1], 1.25))

print("\n=== GC-13 · le déversement des barreaux plats de champ (non conservatif, majeur) ===")
v13 = ET.verifier_barre(BI.section({"nom": "Plat 30x6"}), 0.055, 500.0, 950.0, ME.methode_defaut(), 235.0)
dv13 = v13.get("deversement") or {}
chk("GC-13 · barreau Plat 30x6, L = 950, Q_r = 0,5 kN : 84,2 % (σ_eq) → 118,6 % (M_cr = 0,587 kN·m, λ_LT = 0,600, χ_LT = 0,710, courbe d)",
    pres(v13["taux_max"], 1.1859, 3e-3) and v13["critere"] == "deversement" and pres(dv13.get("Mcr", 0.0), 587029.0)
    and pres(dv13.get("lambda_LT", 0.0), 0.6002) and pres(dv13.get("chi_LT", 0.0), 0.7099),
    (v13["taux_max"], dv13))
cb = sorted(ET.candidats(cas(), "barreau", ["plats", "ronds"], 15.0), key=lambda x: x["masse"])
chk("GC-13 · le plus léger barreau qui tient (défaut) : Plat 30x6 (84 %) → Plat 30x8 (77,9 %)", ET.plus_leger(cb)["section"]["nom"] == "Plat 30x8"
    and pres(ET.plus_leger(cb)["taux"], 0.7793), ET.plus_leger(cb)["section"]["nom"])
# le déversement se calcule par deux modules purs (acier.barre.mcr, acier.flambement.normes.phi_chi) : membres reste sans numpy
# — la note du bois l'importe (les seuils du code couleur) et ne doit pas charger numpy (tests/test_note_bois.py) ; un premier
# essai par acier.barre.ec3_deversement (qui charge numpy par acier.barre.section) l'avait fait rougir
import subprocess  # noqa: E402
p13 = subprocess.run([sys.executable, "-c", "import sys; import acier.garde_corps.membres; print('numpy' in sys.modules)"], cwd=RACINE,
                     capture_output=True, text=True)
chk("GC-13 · le moteur du déversement (membres) ne charge pas numpy : la note du bois, qui l'importe, reste pure",
    p13.stdout.strip() == "False", (p13.stdout.strip(), p13.stderr[-200:]))

print("\n=== GC-E08 · « cumul » côté sûr : la fixation garde q_h seule (non conservatif, mineur) ===")
r_e08 = ET.verifier(cas(charges={"cumul": True, "qv": 2.0}))
# (la suite suit, audit du 23/12/2026, CORN-01) la torsion des ailes gouverne la platine par défaut : 34,5 → 36,5 %, en cas distincts aussi
chk("GC-E08 · cumul, q_v = 2 kN/m : ancrages 50,0 → 55,0 %, platine 31,4 → 36,5 % (autant qu'en cas distincts)",
    pres(taux(r_e08, "ancrage"), 0.55) and pres(taux(r_e08, "platine"), 0.3648) and pres(taux(ET.verifier(cas()), "platine"), 0.3648)
    and r_e08["fixation"]["platine"]["cas_charge"] == "1", (taux(r_e08, "ancrage"), taux(r_e08, "platine")))

print("\n=== GC-07 / GC-E10 · main courante continue : par tronçon, travées égales (non conservatif, mineur) ===")
li07 = ET.verifier(cas(lisse={"appuis": "continue"}, geometrie={"troncons": troncons((1800.0, 1000.0, (1200.0, 600.0)))}))
chk("GC-07 · entraxes [1200, 600] en continue : f_h = 0,00541·qL⁴/EI = 0,450 mm (−25 %) → deux appuis, 5qL⁴/384EI = 1,082 mm (≥ 0,603 exact), un message",
    li07["lisse"]["appuis"] == "deux" and pres(li07["lisse"]["verif"]["fh"], 1.0825) and any("travées d'un tronçon ne sont pas égales" in m for m in li07["messages"]),
    li07["lisse"]["verif"]["fh"])
li10 = ET.verifier(cas(lisse={"appuis": "continue"}, geometrie={"forme": "U", "troncons": troncons((2700.0, 900.0, ()), (2000.0, 1000.0, ()), (2700.0, 900.0, ()))}))
chk("GC-E10 · U [3 × 900, 2 × 1000, 3 × 900] en continue : M_h = 0,100·qL² = 50 000 → 0,125·qL² = 62 500 N·mm (le tronçon de la plus grande portée, 2 travées)",
    pres(li10["lisse"]["verif"]["Mh"], 62500.0) and li10["lisse"]["n_travees"] == 2, (li10["lisse"]["verif"]["Mh"], li10["lisse"]["n_travees"]))

# ====================================================================== fonctionnels et textes
print("\n=== GC-09 / GC-E18 · les ancrages dans la platine, hors du cordon (fonctionnel, majeur) ===")
r09 = ET.verifier(cas(fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "ex": 200.0}}))
chk("GC-09 · b_p = 150, e_x = 200 (ancrages hors de la platine) : « ok », platine 71 % → refus (pince e₁ = −25 mm < 1,2·d₀)",
    r09["statut"] == ET.REFUS and "pince e₁" in r09["messages"][0], r09["messages"][:1])
r09b = ET.verifier(cas(fixation={"platine": {"bp": 150.0, "lp": 110.0, "tp": 10.0}}))
chk("GC-09 · l_p = 110, e_y = 100 (trou à 5 mm du bord) : « ok » → refus (pince e₂ = 5 mm < 16,8 mm)", r09b["statut"] == ET.REFUS and "pince e₂" in r09b["messages"][0] and "= 5 mm < 1,2·d₀ = 16,8 mm" in r09b["messages"][0], r09b["messages"][:1])
r09c = ET.verifier(cas(fixation={"type": "laterale", "platine": {"bp": 150.0, "lp": 120.0, "tp": 10.0, "d_h": 50.0},
                                 "ancrage": {**FX.fixation_defaut()["ancrage"], "ey": 110.0}}))
chk("GC-09 · latéral l_p = 120, e_y = 110 (pince de 5 mm) : « ok » (69,7 %) → refus", r09c["statut"] == ET.REFUS and "pince e₂" in r09c["messages"][0])
r_e18 = ET.verifier(cas(fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "ex": 52.0}}))
chk("GC-E18 · e_x = 52 (trou sur le cordon) : platine « 0 % », ancrages 80,9 %, message caché → refus nommé, visible",
    r_e18["statut"] == ET.REFUS and "mordent le pied du montant" in r_e18["messages"][0], r_e18["messages"][:1])
# (second audit, 23/12/2026 — suit) « ok » → « attention » : la charge ponctuelle en tête, non prise, reste à vérifier
chk("GC-09 · le cas par défaut reste vérifié (pinces de 25 mm ≥ 16,8)", ET.verifier(cas())["statut"] == ET.ATTENTION and ET.verifier(cas(charges={"Q": 0.5}, methode={"comb": "max"}))["statut"] == ET.OK)

print("\n=== GC-E06 · main courante murale ancrée aux deux bouts, une travée (fonctionnel, majeur) ===")
e_e06 = saisir((["type"], "murale"), (["geometrie", "debut"], "mur"), (["geometrie", "fin"], "mur"), (["geometrie", "troncons", 0, "L"], "900"))
try:
    r_e06 = ET.verifier(e_e06["cas"][0])
    G.resultat(e_e06, avec_optimaux=True)
    ok_e06 = r_e06["lisse"]["role"] == "principal" and len(r_e06["reactions_murs"]) == 2 and ET.roles_du_cas(e_e06["cas"][0]) == ["lisse"]
    t_e06 = texte_note(e_e06["cas"][0])
except Exception as x:  # noqa: BLE001
    ok_e06, t_e06 = False, repr(x)
chk("GC-E06 · murale, début et fin au mur, L = 900 : « ValueError : max() iterable argument is empty » → calcul de mur à mur, deux réactions, écran et note",
    ok_e06 and "de mur à mur" in t_e06, t_e06[:200])

print("\n=== GC-10 · la note : une ligne d'efforts par pièce de l'ancrage (cohérence écran / PDF) ===")
t10 = texte_note(cas("murale", charges={"categorie": "C5"}))
chk("GC-10 · murale C5 : « Gouverne : cas 1 … N = 0,00 kN, V = 0,45 kN » (les efforts du cas 2 de la soudure) → « Soudure — gouverne : cas 2 … V = 0,45 kN » "
    "et « Platine — gouverne : cas 1 … N = 2,70 kN (traction) »",
    re.search(r" Soudure · [^%]* % Cas 2 · qv seule ; à la platine de la console C2 : N = 0,00 kN, V = 0,45 kN", t10)
    and re.search(r" Platine 150 × 150 × 10 [^%]* % Cas 1 · qh seule ; à la platine de la console C2 : N = 2,70 kN \(traction\)", t10), re.findall(r"Cas \d · [^(]*", t10))

print("\n=== GC-11 · entraxes imposés : une virgule décimale n'invente plus une travée de 5 mm ===")
e11 = G.nouvel_etat()
m11 = G.modifier(e11, ["geometrie", "troncons", "0", "entraxes"], "1200,5 900")
# (lot DH, étape 4, P9, 22/12/2026 — le harnais suit, D11) le champ s'écrit à la française : « , » est la virgule DÉCIMALE
# quand un chiffre la suit (« 1200,5 » n'est jamais lu 1200 et 5) ; avant D11, la virgule séparait et la travée de 5 mm
# était refusée — aujourd'hui elle n'existe plus : [1200,5 ; 900]
chk("GC-11 · « 1200,5 900 » : [1200, 5, 900] sans message → refusé (une travée de 5 mm) ; depuis D11 → [1200,5 ; 900], sans message",
    m11 is None and e11["cas"][0]["geometrie"]["troncons"][0]["entraxes"] == [1200.5, 900.0], (m11, e11["cas"][0]["geometrie"]["troncons"][0]["entraxes"]))
e11b = G.nouvel_etat()
chk("GC-11 · « 1200, 900 » reste [1200, 900] ; « 1,2 1,5 » (des mètres) est refusé",
    G.modifier(e11b, ["geometrie", "troncons", "0", "entraxes"], "1200, 900") is None and e11b["cas"][0]["geometrie"]["troncons"][0]["entraxes"] == [1200.0, 900.0]
    and G.modifier(G.nouvel_etat(), ["geometrie", "troncons", "0", "entraxes"], "1,2 1,5") is not None)

print("\n=== GC-12 · main courante murale + « Latérale » : la console garde sa platine, vérifiée ===")
r12 = ET.verifier(cas("murale", charges={"categorie": "C5"}, fixation={"type": "laterale"}))
# (la suite suit, audit du 23/12/2026) ancrages 11,25 → 13,1 % (CORN-17, le levier), platine 7,1 → 14,0 % (CORN-01, ses ailes : 3·2700·40,475/(150 × 100) = 21,9 N/mm²)
chk("GC-12 · murale C5 en « laterale » : rien de vérifié (lisse, console seules) → soudure 13,8 %, ancrages 13,1 %, platine 14,0 %",
    pres(taux(r12, "soudure"), 0.1381) and pres(taux(r12, "ancrage"), 0.13145) and pres(taux(r12, "platine"), 0.1395)
    and any("vérifiée sur sa platine boulonnée" in m for m in r12["messages"]), [e["cle"] for e in r12["elements"]])

print("\n=== GC-15 · lisses intermédiaires : n × e_l face à la hauteur ===")
r15 = ET.verifier(cas("lisses", remplissage={"n_lisses": 5, "entraxe_lisses": 330.0}))
chk("GC-15 · 5 lisses à 330 mm sous H = 1100 : « ok » sans message → refus (H − n·e_l = −550 mm)", r15["statut"] == ET.REFUS and "−550 mm" in r15["messages"][0], r15["messages"][:1])
chk("GC-15 · 2 lisses à 330 mm : aucun refus", ET.verifier(cas("lisses"))["statut"] != ET.REFUS)

print("\n=== GC-E07 · plus de plantage brut pour t_p = 0, γ_F = 0, γ_M2 = 0, γ_adm < 0 ===")
e7 = []
for ch, v, mode in ((["fixation", "platine", "tp"], "0", "els"), (["methode", "gamma_F"], "0", "els"), (["methode", "gamma_M2"], "0", "eurocode"), (["methode", "gamma_adm"], "-1", "els")):
    et = G.nouvel_etat()
    G.modifier(et, ["methode", "mode"], mode)
    rep = json.loads(R.traiter(json.dumps({"module": "garde_corps", "action": "modifier", "etat": et, "chemin": ch, "valeur": v})))
    m = G.modifier(copy.deepcopy(et), ch, v)
    e7.append((ch[-1], rep.get("ok"), m))
chk("GC-E07 · par le routeur : « ValueError : could not convert string to float », « ZeroDivisionError », « math domain error » → un refus nommé, l'état intact",
    all(ok and m and m.startswith("Refus") for _, ok, m in e7), e7)
c7 = cas()
c7["fixation"]["platine"]["tp"] = 0.0
r7 = ET.verifier(c7)
chk("GC-E07 · au calcul d'un fichier, t_p = 0 : la platine à t_p = 0 et la soudure à 10 mm (deux lectures) → refus nommé", r7["statut"] == ET.REFUS and "t_p = 0" in r7["messages"][0])

print("\n=== GC-E11 · le modèle de la main courante et la combinaison de Q sur le site ===")
f11 = G.formulaire(G.nouvel_etat())
f11q = G.formulaire(saisir((["charges", "Q"], "1")))
chk("GC-E11 · la rubrique Tronçons : aucun champ « lisse/appuis » → « 2 appuis | Continue » ; avec Q > 0, « methode/comb »",
    'data-chemin="lisse/appuis"' in f11 and 'data-chemin="methode/comb"' not in f11 and 'data-chemin="methode/comb"' in f11q)
out11 = G.resultat(saisir((["lisse", "appuis"], "continue")), avec_optimaux=False)
chk("GC-E11 · un état en continue : la ligne Main courante dit « continue » (avant : coupé à la section)", "· continue" in out11["resultat"])

print("\n=== GC-E13 / GC-E14 · saisies hors domaine et valeurs nulles : refus nommés ===")
e13 = G.nouvel_etat()
G.modifier(e13, ["fixation", "type"], "laterale")
bornes = [(["fixation", "platine", "d_h"], "-100"), (["methode", "fleche_val"], "1"), (["remplissage", "entraxe"], "-10"), (["remplissage", "n_lisses"], "-3"),
          (["remplissage", "h_bas"], "2000"), (["fixation", "console", "e"], "-50"), (["geometrie", "troncons", 0, "s_max"], "0"), (["fixation", "ancrage", "ey"], "0"),
          (["methode", "E"], "0"), (["remplissage", "entraxe_lisses"], "0")]
res13 = [(ch[-1], G.modifier(copy.deepcopy(e13), ch, v)) for ch, v in bornes]
chk("GC-E13 / GC-E14 · d_h = −100 (montant 69,7 → 53,0 %), x = 1 (f_adm = L), e_b = −10, n = −3, h_bas = 2000, e = −50, s = 0, e_y = 0, E = 0, e_l = 0 : "
    "acceptés en silence → refusés par leur nom",
    all(m and m.startswith("Refus") for _, m in res13), [x for x in res13 if not x[1]])
c13 = cas(fixation={"type": "laterale", "platine": {**FX.fixation_defaut()["platine"], "d_h": -100.0}})
chk("GC-E13 · un fichier à d_h = −100 : montant 53,0 % (plus favorable) → refus", ET.verifier(c13)["statut"] == ET.REFUS)
r14 = ET.verifier(cas(methode={"fleche_mode": "mm", "fleche_val": 0.0}))
chk("GC-E14 · flèche « en mm » à 0 : 100 mm admis en silence (montant 58,3 %) → refus", r14["statut"] == ET.REFUS and "flèche admissible" in r14["messages"][0])

print("\n=== GC-E15 · la flèche « en mm » ===")
e15 = saisir((["methode", "fleche_mode"], "mm"))
chk("GC-E15 · passer en « mm » : la valeur 100 (L/100) restait, 100 mm admis → 11 mm (H/100, la flèche admise du montant ne change pas)",
    e15["cas"][0]["methode"]["fleche_val"] == 11.0, e15["cas"][0]["methode"]["fleche_val"])
saisir((["methode", "fleche_val"], "20"), etat=e15)
chk("GC-E15 · l'en-tête de la rubrique : « flèche L/20 » pour 20 mm → « flèche 20 mm »", "flèche 20 mm" in G.formulaire(e15) and "flèche L/20" not in G.formulaire(e15))
# (lot DH, étape 4, P9 — NON CONSERVATIF, décision du bureau du 19/12/2026) la valeur dérivée au changement de mode s'arrondit
# DU CÔTÉ SÛR : jamais une flèche admise plus grande qu'avant le changement (l'arrondi au plus proche admettait jusqu'à
# 0,05 mm de trop)
e15b = saisir((["methode", "fleche_val"], "300"), (["methode", "fleche_mode"], "mm"))
f15b = e15b["cas"][0]["methode"]["fleche_val"]
chk("NON CONSERVATIF · H = 1 100, x = 300, passer en « mm » : 3,7 mm admis (round(H/x, 1), plus que H/x = 3,667) → 3,6 mm "
    "(arrondi vers le bas au dixième)", f15b == 3.6 and f15b <= 1100.0 / 300.0, f15b)
e15c = saisir((["methode", "fleche_mode"], "mm"), (["methode", "fleche_val"], "3,7"), (["methode", "fleche_mode"], "L/x"))
x15c = e15c["cas"][0]["methode"]["fleche_val"]
chk("NON CONSERVATIF · H = 1 100, 3,7 mm, revenir en « L/x » : x = 297 (H/297 = 3,704 mm > 3,7) → x = 298 (H/298 = 3,691 mm, "
    "arrondi vers le haut)", x15c == 298.0 and 1100.0 / x15c <= 3.7, x15c)
derivees = [(H, v, G.fleche_derivee(H, v, "mm"), G.fleche_derivee(H, v, "L/x")) for H in (900.0, 1000.0, 1100.0, 1100.5, 1234.0)
            for v in (7.0, 99.0, 100.0, 150.0, 200.0, 250.0, 300.0, 333.0, 3.3, 3.7, 10.25, 11.0)]
chk("NON CONSERVATIF · 60 couples (H, valeur), dans les deux sens : la flèche admise dérivée ne dépasse jamais l'ancienne, et à moins d'un "
    "dixième de mm (mm) ou d'un pas de x (L/x)",
    all(f <= H / v and H / v - f < 0.1 + 1e-9 and H / x <= v and x - H / v < 1.0 for H, v, f, x in derivees),
    [d for d in derivees if not (d[2] <= d[0] / d[1] and d[0] / d[3] <= d[1])][:3])

print("\n=== GC-E16 · h_bas = 0 : une seule lecture ===")
c16 = cas(geometrie={"H": 1300.0}, remplissage={"h_bas": 0.0})
r16 = ET.verifier(c16)
chk("GC-E16 · H = 1300, h_bas = 0 : calcul à 0 mais « h_bas = 100 mm » imprimé → h_bas = 0 partout (portée 1250 mm)",
    r16["remplissage"]["h_bas"] == 0.0 and pres(r16["remplissage"]["L"], 1250.0) and "hbas = 0 mm" in texte_note(c16), r16["remplissage"]["h_bas"])

print("\n=== GC-E17 · le résumé de la note avec un garde-corps refusé ===")
e17 = G.nouvel_etat()
G.gerer_elements(e17, "ajouter")
G.modifier(e17, ["geometrie", "H"], "0")
rs17 = G.resume_note(e17, [ET.verifier(c) for c in e17["cas"]])
chk("GC-E17 · deux garde-corps, le second à H = 0 : résumé « Conforme » → « Calcul impossible »", rs17["statut"] == "Calcul impossible" and rs17["niveau"] == "x", rs17)

print("\n=== GC-E19 · nombres à la française et symboles composés à l'écran ===")
r19 = ET.verifier(cas(geometrie={"H": 1300.0}))
chk("GC-E19 · H = 1300 : « au plus à 1.20 m … H = 1.30 m » → « 1,20 m … 1,30 m »", any("au plus à 1,20 m" in m and "H = 1,30 m" in m for m in r19["messages"]), r19["messages"])
out19 = G.resultat(saisir((["type"], "panneau")), avec_optimaux=False)
chk("GC-E19 · panneau : « Q_r = 0,5 kN et q_r = 0,5 kN/m² » bruts à l'écran → Q<sub>r</sub>, q<sub>r</sub>", "Q<sub>r</sub>" in out19["resultat"] and "Q_r" not in out19["resultat"])

print("\n=== GC-E20 · l'aide de H et le résumé des charges ===")
f20 = G.formulaire(saisir((["fixation", "type"], "laterale")))
chk("GC-E20 · latéral : l'aide de H « au-dessus de la platine » → « au-dessus du dessus de la dalle »", "main courante au-dessus du dessus de la dalle" in f20
    and "main courante au-dessus de la platine" not in f20)
f20p = G.formulaire(saisir((["charges", "mode_P"], True), (["charges", "P"], "1,2")))
chk("GC-E20 · mode P = 1,2 kN : résumé « A · habitation · q_h 0,5 kN/m » → « P 1,20 kN par montant » (les décimales de son champ)", "P 1,20 kN par montant" in f20p)

print("\n=== GC-16 · sans remplissage, ni Q_r ni q_r ===")
rW16 = ET.verifier(cas("murale", charges={"categorie": "C5"}))
# (25/12/2026 — le harnais SUIT : l'écran refait dit les charges à DEUX endroits, la rubrique « Charges » et le dessin « Charges » ; la ligne
#  de texte sous le bloc, ``_charges_txt``, n'existe plus. Le contrôle lit ces deux endroits, et son témoin : avec des barreaux, Q_r et q_r y sont.)
def charges_ecran(*saisies):
    """(la rubrique des données, les infobulles des charges du dessin « Charges ») d'un garde-corps saisi."""
    r_ = G.resultat(saisir(*saisies), avec_optimaux=False)
    return r_["donnees"], re.findall(r"<title>(Charge[^<]*|Pression[^<]*)</title>", next(v["svg"] for v in r_["vues"] if v["cle"] == "coupe"))


f16, d16 = charges_ecran((["type"], "murale"), (["charges", "categorie"], "C5"))
f16b, d16b = charges_ecran((["charges", "categorie"], "C5"))
chk("GC-16 · murale C5 : l'écran listait « Q r 0,5 kN · q r 0,5 kN/m² » → q_h et q_v seules, dans la rubrique comme sur le dessin (avec des barreaux, Q_r et q_r y sont)",
    rW16["statut"] != ET.REFUS and "Q<sub>r</sub>" not in f16 and "q<sub>r</sub>" not in f16 and "q<sub>v</sub>" in f16 and "q<sub>h</sub>" in f16
    and d16 and not any("remplissage" in x for x in d16) and any("verticale" in x for x in d16) and any("horizontale" in x for x in d16)
    and "Q<sub>r</sub>" in f16b and "q<sub>r</sub>" in f16b and sum("remplissage" in x for x in d16b) == 4, (d16, d16b))
t16 = texte_note(cas("murale", charges={"categorie": "C5"}))
chk("GC-16 · la note : « quatre cas de charge » et les lignes Qr, qr → deux charges, qh et qv, sans Qr ni qr (le tableau, l'élévation, la règle des cas, les notations)",
    "1 qh — " in t16 and "2 qv — " in t16 and not re.search(r"\b[Qq]r\b", t16) and "charge ponctuelle horizontale sur le remplissage" not in t16
    and "pression horizontale répartie sur le remplissage" not in t16)

print("\n=== GC-E21 · refus de hauteur : un message, pas de masse ===")
e21 = saisir((["geometrie", "H"], "0"))
out21 = G.resultat(e21, avec_optimaux=False)["resultat"]
# (25/12/2026 — le harnais SUIT : le motif s'écrit sans « Refus : », en tête de phrase — « Hauteur nulle (H = 0 mm) » ; le pied dit « Masse de l'acier »)
chk("GC-E21 · H = 0 : le refus deux fois et « Masse indicative 0 kg » → une fois (« Calcul impossible », son motif), sans masse",
    out21.count("auteur nulle") == 1 and out21.count("Calcul impossible") == 1 and "Refus" not in out21 and "Masse" not in out21, out21.count("auteur nulle"))
chk("GC-E21 · la note du cas refusé : « REMPLISSAGE sans remplissage » → le remplissage du type (barreaux verticaux)", "barreaux verticaux" in texte_note(e21["cas"][0]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
