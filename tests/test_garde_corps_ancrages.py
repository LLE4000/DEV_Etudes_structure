# -*- coding: utf-8 -*-
"""Second audit du 23/12/2026 — garde-corps, la PLATINE et ses ANCRAGES. Une section par constat corrigé : le recalcul à la
main dans la docstring, l'ANCIEN et le NOUVEAU résultat dans l'intitulé, puis la relation générale (écarter les ancrages,
en ajouter, épaissir la platine) balayée sur plusieurs états. Chaque contrôle rougit si on retire sa correction (mutations
jouées sur une copie). La méthode et ses limites : docs/acier/GARDE_CORPS.md, § 2, § 10.2 et § 13.

    /usr/bin/python3.12 tests/test_garde_corps_ancrages.py
"""
import html
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import formules as FO  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from acier.garde_corps import schemas as SC  # noqa: E402
from api_web import garde_corps as G  # noqa: E402
from note_cas_outils import texte_du_cas  # noqa: E402

OK, KO = [], []
S_ADM = 235.0 / 1.5                                      # σ_adm du S235 jusqu'à 16 mm, à l'ELS


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def pres(a, b, tol=1e-3):
    return a is not None and b is not None and abs(a - b) <= tol * max(1e-9, abs(a), abs(b))


def cas(type_="barreaudage", fix=None, pl=None, anc=None, soud=None, console=None, montant=None, lisse=None, **kw):
    """Un garde-corps neuf ; ``fix`` le type de fixation, ``pl``, ``anc``, ``soud``, ``console`` ses champs ; ``montant`` et
    ``lisse`` les sections par leur nom ; le reste par groupe (charges, geometrie, methode)."""
    c = ET.nouveau_cas("Essai", type_)
    f = c["fixation"]
    f["type"] = fix or f["type"]
    for cle, champs in (("platine", pl), ("ancrage", anc), ("soudure", soud), ("console", console)):
        f[cle].update(champs or {})
    for cle, nom in (("montant", montant), ("lisse", lisse)):
        if nom:
            c[cle]["section"] = {"nom": nom}
    for k, v in kw.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


def taux(r, cle):
    return next((e["taux"] for e in r["elements"] if e["cle"] == cle), None)


def ecrites(r):
    """Les lignes de la platine et de ses ancrages (la fenêtre de calcul et la note) : {nom: ligne}, et celles qui ne se
    ré-évaluent pas à la valeur du moteur."""
    subs = FO.platine(r)["subs"]
    return {s.nom: s for s in subs}, [FO.rendre(s) for s in subs if not FO.verifier(s)[0]]


# une platine jouée seule : un montant (h_p dans le sens de l'effort, b), une platine, des ancrages, les efforts à son pied
MONTANTS = {"RHS 50x30x3": (50.0, 30.0), "RHS 60x40x4": (60.0, 40.0), "Plat 60x12": (60.0, 12.0), "SHS 100x100x4": (100.0, 100.0)}
EFFORTS = {"M": (0.495e6, 0.0, 450.0), "N_t": (0.0, -2700.0, 0.0), "M + N_t": (0.12e6, -2700.0, 0.0), "M + N": (0.495e6, 900.0, 450.0)}


def dalle(post, eff, bp, lp, tp, ex, ey, n=2, **anc):
    (hp, b), (M, N, V) = MONTANTS[post], EFFORTS[eff]
    a = {**FX.fixation_defaut()["ancrage"], "ex": ex, "ey": ey, "n_par_rangee": n, **anc}
    return FX.platine_boulonnee(M, N, V, hp, b, {"bp": bp, "lp": lp, "tp": tp}, a, 4.0, ME.methode_defaut(), 235.0)


def laterale(post, P, bp, lp, tp, ex, ey, n=2, **anc):
    a = {**FX.fixation_defaut()["ancrage"], "ex": ex, "ey": ey, "n_par_rangee": n, **anc}
    return FX.platine_laterale(P * 1225.0, P, 0.0, 0.0, MONTANTS[post][1], {"bp": bp, "lp": lp, "tp": tp, "d_h": 50.0}, a, 4.0, ME.methode_defaut(), 235.0)


D_H = 0.8 * 4.0 * math.sqrt(2.0)                         # 0,8·a·√2 d'un cordon d'angle de 4 mm : 4,525 mm

print("=== CORN-01 · les ailes de la platine, de part et d'autre du montant (non conservatif, majeur) ===")


def ctl_ailes():
    """Garde-corps neuf (RHS 50x30x3, H = 1100, q_h = 0,5 kN/m, s = 900 : M = 0,5·0,9·1,1 = 0,495 kN·m), platine
    110 × 340 × 5, e_x 76, e_y 300, cordon de 4 : m = 38 − 25 − 4,525 = 8,475 mm de face, m_y = 150 − 15 − 4,525 = 130,475 mm.
    L'ancrage est bien plus loin du nu latéral : chaque aile porte M/2 en torsion, τ = M/(b_p·t_p²) = 495000/(110 × 25) =
    180 N/mm², √3·τ = 311,8 N/mm², sur 156,7 : 199,0 %. t_req = √(√3·495000/(110 × 156,67)) = 7,05 mm."""
    r = ET.verifier(cas(pl={"bp": 110.0, "lp": 340.0, "tp": 5.0}, anc={"ex": 76.0, "ey": 300.0}))
    p = r["fixation"]["platine"]
    main = math.sqrt(3.0) * 495000.0 / (110.0 * 25.0)
    chk("platine 110 × 340 × 5, e_x 76, e_y 300 : « Conforme » 96 % (de face seulement) → « Non conforme », torsion des ailes 311,8 N/mm² = 199,0 %, "
        "t_req 7,05 mm",
        pres(p.get("my"), 150.0 - 15.0 - D_H) and pres(p.get("sigma_ailes"), main) and pres(main, 311.77) and pres(taux(r, "platine"), 1.9900) and pres(p["taux_face"], 0.9578)
        and pres(p["tp_req"], math.sqrt(math.sqrt(3.0) * 495000.0 / (110.0 * S_ADM))) and p["critere_platine"] == "torsion" and r["statut"] == "nok",
        (taux(r, "platine"), p.get("sigma_ailes"), p["tp_req"], r["statut"]))
    r = ET.verifier(cas(montant="RHS 60x40x4", charges={"categorie": "D"}, pl={"bp": 120.0, "lp": 340.0, "tp": 7.0}, anc={"ex": 86.0, "ey": 300.0, "NRd": 18.0}))
    chk("commerces, RHS 60x40x4, platine 120 × 340 × 7 : « Conforme » 84 % → √3·990000/(120 × 49) = 291,6 N/mm², 186,1 %", pres(taux(r, "platine"), 1.8613) and r["statut"] == "nok",
        taux(r, "platine"))
    r = ET.verifier(cas(montant="RHS 60x40x4", charges={"categorie": "D"}, pl={"bp": 160.0, "lp": 210.0, "tp": 8.0}, anc={"ex": 110.0, "ey": 160.0, "NRd": 15.0}))
    r2 = ET.verifier(cas(pl={"lp": 200.0, "tp": 6.0}, anc={"ey": 150.0}))
    chk("les deux états du constat, à la limite : platine 160 × 210 × 8 (commerces) 68,0 → 106,9 %, platine 150 × 200 × 6 71,9 → 101,3 %",
        pres(taux(r, "platine"), 1.0686) and pres(taux(r2, "platine"), 1.0134) and r["statut"] == r2["statut"] == "nok", (taux(r, "platine"), taux(r2, "platine")))


def ctl_ailes_tirees():
    """Console au mur (Plat 50x10, b = 10), N_t = 3,6 kN (C5, q_h = 3 kN/m sur 1,2 m), M = 0, platine 150 × 250 × 6, e_y 200 :
    m_y = 100 − 5 − 4,525 = 90,475 mm ; chaque aile fléchit sous N_t/2 : σ = 6·1800·90,475/(150 × 36) = 180,9 N/mm², 115,5 %
    (la plaque sur contact : 58 à 67 % — l'appui du bord soulage l'aile, il n'est pas compté)."""
    r = ET.verifier(cas("murale", lisse="RHS 60x40x4", charges={"categorie": "C5"}, geometrie={"troncons": [{"L": 3600.0, "s_max": 1200.0, "entraxes": []}] * 3},
                        pl={"lp": 250.0, "tp": 6.0}, anc={"ey": 200.0}))
    p = r["fixation"]["platine"]
    chk("console murale C5, platine 150 × 250 × 6, e_y 200 : platine 17 % → 6·1800·90,475/(150 × 36) = 180,9 N/mm², 115,5 %",
        p["cas_charge"] == "1" and pres(p.get("my"), 90.475) and pres(p.get("sigma_ailes"), 6 * 1800 * 90.4745 / 5400.0) and pres(taux(r, "platine"), 1.1549)
        and p["critere_platine"] == "flexion", (taux(r, "platine"), p.get("sigma_ailes")))
    # les deux à la fois : √((3·N_t·m_y)² + 3·M²)/(b_p·t_p²)
    p = dalle("RHS 50x30x3", "M + N_t", 150.0, 250.0, 8.0, 100.0, 200.0)
    chk("moment et arrachement ensemble : σ_ailes = √((3·N_t·m_y)² + 3·M²)/(b_p·t_p²), le plus grand des deux taux gardé",
        pres(p.get("sigma_ailes"), math.hypot(3 * 2700 * (100 - 15 - D_H), math.sqrt(3) * 0.12e6) / (150 * 64)) and pres(p["taux_platine"], max(p["taux_face"], p["taux_ailes"])),
        (p.get("sigma_ailes"), p["taux_platine"]))


def ctl_neuf():
    """L'état neuf : m_y = 50 − 15 − 4,525 = 30,5 > m = 20,5 mm ; √3·495000/(150 × 100) = 57,16 N/mm², 36,5 % (de face
    34,5 %) ; les ancrages (55,0 %), le montant (63,7 %), le barreau qui gouverne (77,9 %) et le verdict ne bougent pas."""
    r = ET.verifier(cas())
    chk("garde-corps neuf : platine 34,5 → 36,5 %, t_req 5,87 → 6,04 mm ; ancrages 55,0 %, taux (77,9 %) inchangés ; « attention » : la charge en tête, non prise, reste à vérifier",
        pres(taux(r, "platine"), 0.36484) and pres(taux(r, "ancrage"), 0.55) and pres(r["fixation"]["platine"]["tp_req"], 6.040) and r["statut"] == "attention"
        and pres(taux(r, "montant"), 0.6373) and pres(r["taux_max"], 0.77928), (taux(r, "platine"), taux(r, "ancrage"), r["taux_max"]))
    p = dalle("RHS 50x30x3", "M", 200.0, 120.0, 10.0, 150.0, 70.0)
    chk("platine haute et étroite (m = 45,5 > m_y = 15,5 mm) : seule la bande de face travaille, rien de changé", not p["ailes"] and "taux_ailes" not in p
        and pres(p["taux_platine"], p["taux_face"]))


def ctl_ecarter():
    """La relation : à platine donnée, écarter les ancrages (e_y) ne fait JAMAIS baisser le taux de la platine ; et la platine
    qui s'allonge avec eux (l_p = e_y + 50, le constat) ne passe plus de 54 à 36 % : elle reste à √3·495000/(150 × 64) =
    89,3 N/mm² = 57,0 %."""
    t = [dalle("RHS 50x30x3", "M", 150.0, ey + 50.0, 8.0, 100.0, ey)["taux_platine"] for ey in (100.0, 150.0, 200.0, 250.0, 300.0)]
    chk("RHS 50x30x3, b_p 150, t_p 8, e_y de 100 à 300 mm (l_p = e_y + 50) : 54, 40, 36, 36, 36 % → 57,0 % partout, jamais de baisse",
        all(pres(x, 0.57006) for x in t), t)
    baisses, n_etats = [], 0
    for post in MONTANTS:
        for eff in EFFORTS:
            for n, lp in ((2, 300.0), (3, 360.0), (4, 420.0)):
                for bp, ex, tp in ((150.0, 110.0, 8.0), (200.0, 150.0, 10.0)):
                    prec, ey = 0.0, 40.0
                    while (lp - (n - 1) * ey) / 2 >= 17.0:
                        p = dalle(post, eff, bp, lp, tp, ex, ey, n)
                        if p["taux_max"] is not None:
                            n_etats += 1
                            if p["taux_platine"] < prec - 1e-9:
                                baisses.append((post, eff, n, bp, ey, prec, p["taux_platine"]))
                            prec = p["taux_platine"]
                        ey += 10.0
    chk(f"écarter les ancrages ne baisse jamais le taux de la platine ({n_etats} états : quatre montants, quatre efforts, deux à quatre par rangée)",
        n_etats > 800 and not baisses, (n_etats, baisses[:3]))


ctl_ailes()
ctl_ailes_tirees()
ctl_neuf()
ctl_ecarter()

print("\n=== CORN-16 et CORN-02 · trois ou quatre ancrages par rangée : les voisins du montant tirent (non conservatif, majeur) ===")


def ctl_partage_dalle():
    """Platine sur la dalle, garde-corps neuf : Z = 495000/75 = 6600 N.
    1) 150 × 260 × 8, quatre par rangée à 70 mm, N_Rd 3 kN (2 kN en service) : les deux du milieu, F_t = 3300 N, 165 % en
       traction (la plaque : 2,24 à 2,67 kN, 112 à 134 %) ; avant 1650 N.
    2) 150 × 250 × 8, trois par rangée à 100 mm, N_Rd 3,8 kN : celui du milieu prend 89,6 % de la rangée (les raideurs, section
       RELECTURE), F_t = 5915 N (la plaque : 3,53 à 4,42 kN) ; avant 2200 N.
    3) commerces, RHS 60x40x4 (z = 55 + 30 = 85, Z = 990000/85 = 11647 N), 160 × 380 × 10, quatre à 110 mm, N_Rd 5 kN :
       F_t = 5824 N (la plaque : 3,92 à 4,64 kN) ; avant 2912 N.
    Tous les ancrages comptent au cisaillement : F_v = 450/8 = 56 N (premier état)."""
    r1 = ET.verifier(cas(pl={"lp": 260.0, "tp": 8.0}, anc={"n_par_rangee": 4, "ey": 70.0, "NRd": 3.0}))
    r2 = ET.verifier(cas(pl={"lp": 250.0, "tp": 8.0}, anc={"n_par_rangee": 3, "NRd": 3.8}))
    r3 = ET.verifier(cas(montant="RHS 60x40x4", charges={"categorie": "D"}, pl={"bp": 160.0, "lp": 380.0}, anc={"n_par_rangee": 4, "ex": 110.0, "ey": 110.0, "NRd": 5.0}))
    p1, p2, p3 = (r["fixation"]["platine"] for r in (r1, r2, r3))
    chk("quatre par rangée : F_t = Z/4 = 1,65 kN, « Conforme » 83 % → Z/2 = 3,30 kN, traction 165 %, « Non conforme » ; F_v = V/8 inchangé",
        pres(p1["Ft"], 3300.0) and p1["n_t"] == 2 and pres(p1["taux_t"], 1.65) and pres(p1["Fv"], 450.0 / 8) and r1["statut"] == "nok", (p1["Ft"], p1["taux_t"], r1["statut"]))
    chk("trois par rangée : F_t = Z/3 = 2,20 kN, « Conforme » 87 % → celui du milieu, 0,896·Z = 5,92 kN, « Non conforme »",
        pres(p2["Ft"], 5915.1) and p2["n_t"] == 1 and r2["statut"] == "nok", (p2["Ft"], r2["statut"]))
    chk("quatre par rangée, commerces : F_t = 2,91 → 5,82 kN, « Conforme » 87 % → « Non conforme »", pres(p3["Ft"], 990000 / 85.0 / 2) and r3["statut"] == "nok", (p3["Ft"], r3["statut"]))


def ctl_partage_laterale():
    """Latérale, C5 (q_h = 3 kN/m sur 0,9 m : P = 2,7 kN), RHS 100x50x5, platine 200 × 290 × 8, e_x 150, quatre par rangée à
    80 mm, N_Rd 10 : M = 2,7·(1,1 + 0,05 + 0,1) = 3,375 kN·m, Z = 3375/150 + 1,35 = 23,85 kN ; les deux colonnes voisines du
    montant : F_t = 11,93 kN sur 6,67 (179 % ; la plaque : 9,50 kN, 142 %) ; avant Z/4 = 5,96 kN, 89 %, « Conforme »."""
    r = ET.verifier(cas(fix="laterale", montant="RHS 100x50x5", lisse="RHS 60x40x4", charges={"categorie": "C5"}, pl={"bp": 200.0, "lp": 290.0, "tp": 8.0},
                        anc={"n_par_rangee": 4, "ex": 150.0, "ey": 80.0, "NRd": 10.0}))
    p = r["fixation"]["platine"]
    chk("latérale C5 à quatre par rangée : F_t = Z/4 = 5,96 kN, « Conforme » 89 % → Z/2 = 11,93 kN, traction 178,9 %, platine 74,7 → 113,6 %, « Non conforme »",
        pres(p["Z"], 23850.0) and pres(p["Ft"], 11925.0) and pres(p["taux_t"], 1.78875) and pres(taux(r, "platine"), 1.1362) and r["statut"] == "nok",
        (p["Z"], p["Ft"], taux(r, "platine"), r["statut"]))
    # le défaut : Z = 450·1225/100 + 225 = 5737,5 N ; m = 50 − 15 − 4,525 = 30,475, b_eff = 150 : 6·5737,5·30,475/(150 × 100) = 69,9 N/mm²
    r = ET.verifier(cas(fix="laterale"))
    p = r["fixation"]["platine"]
    chk("latérale à deux par rangée (le défaut) : rien ne bouge — F_t = Z/2, platine 44,6 % (choix du bureau : la bande de la colonne porte tout Z)",
        pres(p["Z"], 5737.5) and pres(p["Ft"], p["Z"] / 2) and pres(taux(r, "platine"), 6 * 5737.5 * 30.4745 / 15000.0 / S_ADM) and pres(taux(r, "ancrage"), 0.47813),
        (taux(r, "platine"), taux(r, "ancrage")))


def ctl_montant_large():
    """Trois ancrages à 50 mm au droit d'un SHS 100 (|y| ≤ 50) : le montant les tire ensemble, F_t = Z/3 (la plaque : 0,89·Z/3) ;
    à 60 mm, les deux du bord sortent du montant : celui du milieu prend un peu plus que sa part, de 1/3 à 1/2 de Z."""
    a, b = dalle("SHS 100x100x4", "M", 220.0, 220.0, 10.0, 170.0, 50.0, 3), dalle("SHS 100x100x4", "M", 220.0, 220.0, 10.0, 170.0, 60.0, 3)
    chk("trois ancrages au droit d'un montant large : F_t = Z/3 (inchangé) ; écartés au-delà de ses faces, celui du milieu en prend plus", a["n_t"] == 3 and pres(a["Ft"], a["Z"] / 3)
        and b["n_t"] == 1 and b["Z"] / 3 < b["Ft"] < b["Z"] / 2, (a["n_t"], b["n_t"], b["Ft"] / b["Z"]))
    chk("deux par rangée : toujours les deux, un seul : lui ; jamais plus que la rangée",
        all(FX.ancrages_tendus(2, ey, b_) == 2 and FX.ancrages_tendus(1, ey, b_) == 1 for ey in (40.0, 100.0, 300.0) for b_ in (10.0, 30.0, 100.0))
        and all(FX.ancrages_tendus(n, ey, b_) <= n for n in (3, 4) for ey in (10.0, 40.0, 300.0) for b_ in (10.0, 100.0, 300.0)))


def ctl_ajouter():
    """La relation : ajouter deux ancrages en bout de rangée (les colonnes voisines du montant à leur place) ne fait baisser
    ni la traction ni le taux de la platine, sur la dalle comme en latérale — ils ne prennent que du cisaillement."""
    fautes, n_etats = [], 0
    for post in MONTANTS:
        for bp, ex, tp in ((150.0, 110.0, 8.0), (200.0, 150.0, 10.0)):
            for ey in (45.0, 60.0, 80.0, 110.0):
                for lp in (3 * ey + 40.0, 3 * ey + 100.0):
                    paires = [("dalle " + eff, *(dalle(post, eff, bp, lp, tp, ex, ey, n) for n in (2, 4))) for eff in EFFORTS]
                    paires.append(("latérale", *(laterale(post, 450.0, bp, lp, tp, ex, ey, n) for n in (2, 4))))
                    for nom, p2, p4 in paires:
                        if p2["taux_max"] is None or p4["taux_max"] is None:
                            continue
                        n_etats += 1
                        if p4["taux_t"] < p2["taux_t"] - 1e-9 or p4["taux_platine"] < p2["taux_platine"] - 1e-9 or p4["Fv"] > p2["Fv"] / 2 + 1e-9:
                            fautes.append((nom, post, ey, lp, p2["taux_t"], p4["taux_t"], p2["taux_platine"], p4["taux_platine"]))
    chk(f"passer de deux à quatre par rangée ne baisse ni la traction ni la platine ({n_etats} états, dalle et latérale)", n_etats > 200 and not fautes, (n_etats, fautes[:3]))


ctl_partage_dalle()
ctl_partage_laterale()
ctl_montant_large()
ctl_ajouter()

print("\n=== CORN-17 · l'effet de levier d'une platine arrachée (non conservatif, majeur) ===")
MURALE_C5 = dict(type_="murale", lisse="RHS 60x40x4", charges={"categorie": "C5"}, geometrie={"troncons": [{"L": 3600.0, "s_max": 1200.0, "entraxes": []}] * 3})


def ctl_levier():
    """Console murale C5 : N_t = 3,6 kN, M = 0 ; platine 150 × 250 × 6, e_x 100, e_y 200, N_Rd 2 kN (1,333 en service).
    Par côté F = 1800 N ; m = 90,475 mm du nu à l'ancrage, e = (250 − 200)/2 = 25 mm de l'ancrage au bord ;
    r = E·b_p·t_p³/(24·k·e) = 210000·150·216/(24·100000·25) = 113,4 mm² ;
    Q = 1800·(90,475²/2 − 113,4)/(25·90,475 + 25²/3 + 113,4) = 1800·3979,4/2583,6 = 2772,5 N ;
    F_t = (1800 + 2772,5)/2 = 2286 N, 171,5 % (la plaque : 1,79 à 2,50 kN) ; avant 900 N, 67,5 %, « Conforme »."""
    r = ET.verifier(cas(pl={"lp": 250.0, "tp": 6.0}, anc={"ey": 200.0, "NRd": 2.0, "VRd": 3.0}, **MURALE_C5))
    p = r["fixation"]["platine"]
    rr = 210000.0 * 150.0 * 216.0 / (24 * 100000.0 * 25.0)
    Q = 1800.0 * (90.4745 ** 2 / 2 - rr) / (25 * 90.4745 + 25 ** 2 / 3 + rr)
    chk("console murale C5, platine 150 × 250 × 6 : F_t = 0,90 kN, « Conforme » 68 % → levier Q = 2,77 kN, F_t = 2,29 kN, traction 171,5 %, « Non conforme »",
        pres(rr, 113.4) and pres(Q, 2772.5) and pres(p["levier"]["Q"], Q) and pres(p["Ft"], 900.0 + Q / 2) and pres(p["taux_t"], 1.7147) and r["statut"] == "nok",
        (p["levier"], p["Ft"], r["statut"]))
    r = ET.verifier(cas(pl={"lp": 200.0, "tp": 6.0}, anc={"ey": 150.0, "NRd": 2.0, "VRd": 3.0}, **MURALE_C5))
    chk("la variante l_p 200, e_y 150 : F_t = 0,90 → 1,83 kN, « Conforme » 68 % → « Non conforme »", pres(r["fixation"]["platine"]["Ft"], 1832.9) and r["statut"] == "nok",
        r["fixation"]["platine"]["Ft"])
    r = ET.verifier(cas(anc={"NRd": 1.5, "VRd": 3.0}, **MURALE_C5))
    chk("la platine neuve (150 × 150 × 10) : F_t = 0,90 → 1,05 kN (+ 17 %)", pres(r["fixation"]["platine"]["Ft"], 1051.6), r["fixation"]["platine"]["Ft"])
    # une platine haute et étroite travaille de face : m = 75 − 25 − 4,525 = 45,5, e = 25, largeur l_p = 100, deux ancrages
    r = ET.verifier(cas(pl={"bp": 200.0, "lp": 100.0, "tp": 6.0}, anc={"ex": 150.0, "ey": 60.0, "NRd": 2.0, "VRd": 3.0}, **MURALE_C5))
    p, rr = r["fixation"]["platine"], 210000.0 * 100.0 * 216.0 / (24 * 100000.0 * 25.0)
    Q = 1800.0 * (45.4745 ** 2 / 2 - rr) / (25 * 45.4745 + 25 ** 2 / 3 + rr)
    chk("une platine haute et étroite (b_p 200, l_p 100) : le levier se prend de face, F_t = 0,90 → 1,51 kN (la plaque : 1,57 à 1,77)", not p["ailes"] and pres(p["Ft"], 900.0 + Q / 2)
        and pres(p["Ft"], 1507.2), p["Ft"])


def ctl_levier_bornes():
    """Q ≥ 0 ; une platine épaissie en a de moins en moins, puis plus du tout (m²/2 ≤ r) ; un boulon, rigide (r = 0), en a
    toujours, et plus qu'une cheville ; sans arrachement (N ≥ 0), F_t = Z/n_t : le levier d'un moment est dit, pas compté."""
    fautes, n_etats, nuls = [], 0, 0
    for post in MONTANTS:
        for eff in ("N_t", "M + N_t"):
            for bp, lp, ex, ey in ((150.0, 250.0, 110.0, 200.0), (200.0, 160.0, 150.0, 110.0), (150.0, 300.0, 110.0, 250.0)):
                prec = float("inf")
                for tp in (5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0):
                    p, pb = dalle(post, eff, bp, lp, tp, ex, ey), dalle(post, eff, bp, lp, tp, ex, ey, type="boulon")
                    if p["taux_max"] is None:
                        continue
                    n_etats += 1
                    q, qb = p["levier"]["Q"], pb["levier"]["Q"]
                    nuls += q == 0.0
                    if not (0.0 <= q <= prec + 1e-9 and qb >= q - 1e-9 and qb > 0 and pb["levier"]["r"] == 0.0 and pres(p["Ft"], p["Z"] / 2 + q / 2)):
                        fautes.append((post, eff, bp, lp, tp, q, prec, qb))
                    prec = q
    chk(f"le levier baisse quand la platine épaissit, jusqu'à zéro ({nuls} états) ; un boulon rigide en a plus qu'une cheville ({n_etats} états)", n_etats > 150 and nuls > 10 and not fautes,
        (n_etats, nuls, fautes[:3]))
    p = [dalle("RHS 50x30x3", eff, 150.0, 250.0, 6.0, 100.0, 200.0) for eff in ("M", "M + N")]
    chk("sans arrachement : pas de levier dans F_t (F_t = Z/n_t)", all(x["levier"]["Q"] == 0.0 and pres(x["Ft"], x["Z"] / 2) for x in p))


def ctl_souple():
    """Sous un MOMENT, le levier n'est pas compté, il est JUGÉ : « à vérifier » quand m²/2 dépasse 3·r ET que F_t·(1 + F_Q/F) dépasse la
    résistance (relecture du 24/12/2026 ; avant, l'avertissement paraissait à côté de « Conforme … ancrage vérifiés », et 39 fois sur
    42 pour des ancrages sous 40 %). Platine neuve étirée, 150 × 250, e_y 200, N_Rd/γ_F = 6 kN, F_t = 3,3 kN : m_y = 80,475, e = 25.
    t_p 11 : r = 210000·150·1331/(24·10⁵·25) = 698,8 ; F_Q/F = (3238,1 − 698,8)/(25·80,475 + 208,3 + 698,8) = 0,870 : 6,17 kN, dit ;
    t_p 12 : r = 907,2, 0,745 : 5,76 kN, tu — « t_p ≥ 12 mm » (13 mm quand m²/2 seul jugeait)."""
    def dit(tp, **anc):
        r = ET.verifier(cas(pl={"lp": 250.0, "tp": tp}, anc={"ey": 200.0, **anc}))
        return [m for m in r["messages"] if "souple" in m]
    chk("platine sur dalle 150 × 250, e_y 200 : « platine souple » à vérifier à 8 et 11 mm, avec t_p ≥ 12 mm ; plus à 12 mm ; ni pour l'état neuf, ni sous 14 % (N_Rd 36)",
        len(dit(8.0)) == len(dit(11.0)) == 1 and dit(8.0)[0].startswith(ET.A_VERIFIER) and "t_p ≥ 12 mm" in dit(8.0)[0] and not dit(12.0)
        and not [m for m in ET.verifier(cas())["messages"] if "souple" in m] and not dit(8.0, NRd=36.0, VRd=36.0), (dit(8.0), dit(12.0), dit(8.0, NRd=36.0, VRd=36.0)))
    fautes, n_dits, n_tus = [], 0, 0
    for post in MONTANTS:
        for bp, lp, ex, ey, n in ((110.0, 340.0, 80.0, 300.0, 2), (150.0, 250.0, 100.0, 200.0, 2), (150.0, 150.0, 110.0, 100.0, 2), (200.0, 160.0, 150.0, 110.0, 2), (220.0, 260.0, 180.0, 100.0, 3)):
            for tp in (5.0, 6.0, 8.0, 10.0, 12.0, 15.0):
                for NRd in (6.0, 9.0, 15.0):
                    p = dalle(post, "M", bp, lp, tp, ex, ey, n, NRd=NRd)
                    if p["taux_max"] is None:
                        continue
                    lv = p["levier"]
                    g_l = 1 + max(0.0, (lv["m"] ** 2 / 2 - lv["r"]) / (lv["e"] * lv["m"] + lv["e"] ** 2 / 3 + lv["r"]))
                    T, R = p["Ft"] * g_l * 1.5, NRd * 1e3
                    attendu = lv["m"] ** 2 / 2 > 3 * lv["r"] + 1e-6 and max(T / R, (T / R) ** 1.5 + (p["Fv"] / p["FvRd"]) ** 1.5) > 1
                    n_dits, n_tus = n_dits + attendu, n_tus + (lv["m"] ** 2 / 2 > 3 * lv["r"] and not attendu)
                    if attendu != bool(p.get("t_souple")):
                        fautes.append((post, bp, lp, tp, NRd, lv, p.get("t_souple")))
                    elif attendu:
                        a_t, avant = (dalle(post, "M", bp, lp, float(x), ex, ey, n, NRd=NRd).get("t_souple") for x in (p["t_souple"], p["t_souple"] - 1))
                        if a_t or not avant:
                            fautes.append((post, bp, lp, tp, NRd, p["t_souple"], a_t, avant))
    chk(f"« platine souple » si et seulement si m²/2 > 3·r et F_t·(1 + F_Q/F) dépasse la résistance ; l'épaisseur dite la lève au millimètre ({n_dits} dites, {n_tus} platines minces sans objet)",
        n_dits > 40 and n_tus > 20 and not fautes, (n_dits, n_tus, fautes[:3]))


ctl_levier()
ctl_levier_bornes()
ctl_souple()

print("\n=== Les lignes écrites (la fenêtre de calcul et la note) se refont ===")


def ctl_ecritures():
    """Chaque ligne de la platine et de ses ancrages se ré-évalue à la valeur du moteur, et le taux affiché est écrit."""
    etats = {
        "ailes en torsion": (cas(pl={"lp": 250.0, "tp": 8.0}, anc={"ey": 200.0}), {"η_ailes": "σ_ailes/σ_adm", "σ_ailes": "√3·M/(b_p·t_p²)", "t_req": "√(√3·M/(b_p·σ_adm))", "F_t": "Z/n"}),
        "quatre par rangée": (cas(pl={"lp": 260.0, "tp": 8.0}, anc={"n_par_rangee": 4, "ey": 70.0}), {"F_t": "Z/n_t", "b_eff": "min(l_p, n_t·"}),
        "arrachée": (cas(pl={"lp": 250.0, "tp": 6.0}, anc={"ey": 200.0}, **MURALE_C5),
                     {"F_Q": "N_t/2·(m_y²/2 − r_Q)/(e_Q·m_y + e_Q²/3 + r_Q)", "r_Q": "E·b_p·t_p³/(24·k_a·e_Q)", "F_t": "Z/n + F_Q/2", "σ_ailes": "3·N_t·m_y/(b_p·t_p²)", "m_y": "e_y/2 − b/2 − 0,8·a·√2"}),
        "arrachée, boulons": (cas(pl={"lp": 250.0, "tp": 6.0}, anc={"ey": 200.0, "type": "boulon"}, **MURALE_C5), {"F_Q": "N_t/2·(m_y²/2)/(e_Q·m_y + e_Q²/3)"}),
        "arrachée de face": (cas(pl={"bp": 200.0, "lp": 100.0, "tp": 6.0}, anc={"ex": 150.0, "ey": 60.0}, **MURALE_C5), {"r_Q": "E·l_p·t_p³/(12·n·k_a·e_Q)", "F_t": "(Z + F_Q)/n"}),
        "arrachée et fléchie": (cas("murale", charges={"cumul": True, "categorie": "C5"}, pl={"lp": 250.0}, anc={"ey": 200.0}), {"σ_ailes": "√((3·N_t·m_y)² + 3·M²)/(b_p·t_p²)"}),
        "Eurocode": (cas(methode={"mode": "eurocode"}, pl={"lp": 250.0}, anc={"ey": 200.0}), {"η_ailes": "σ_ailes/σ_lim"}),
        "latérale": (cas(fix="laterale", pl={"lp": 290.0}, anc={"n_par_rangee": 4, "ey": 80.0}), {"F_t": "Z/n_t", "b_eff": "min(b_p, n_t·"}),
        "latérale mince": (cas(fix="laterale", pl={"bp": 250.0, "lp": 230.0, "tp": 6.0}, anc={"ex": 200.0, "ey": 180.0}),
                           {"r_Q": "E·b_p·t_p³/(24·k_a·e_Q)", "F_Q": "Z/n·(m²/2 − r_Q)/(e_Q·m + e_Q²/3 + r_Q)", "F_t": "Z/n + F_Q", "M_p": "Z·m"}),
        "latérale mince, boulons, à l'angle": (cas(fix="laterale", pl={"bp": 250.0, "lp": 230.0, "tp": 6.0}, anc={"ex": 200.0, "ey": 180.0, "type": "boulon"},
                                                   geometrie={"forme": "L"}, charges={"mode": "P", "P": 1.0}),
                                               {"T": "Z/n + M_y/(2·e_y)", "F_Q": "T·(m²/2)/(e_Q·m + e_Q²/3)", "F_t": "T + F_Q", "M_p": "n·T·m"}),
        "trois par rangée": (cas(anc={"n_par_rangee": 3, "ey": 50.0}),
                             {"ℓ_1": "√(m² + (e_y − b/2 − 0,8·a·√2)²)", "k_0": "1/(4·m³/(E·min(b_p/2, m + 25)·t_p³) + 1/k_a)",
                              "k_1": "1/(4·ℓ_1³/(E·min(b_p/2, ℓ_1 + 25)·t_p³) + 1/k_a)", "F_t": "Z·k_0/(k_0 + 2·k_1)"}),
        "trois par rangée, au mur": (cas(pl={"lp": 250.0, "tp": 5.0, "bp": 200.0}, anc={"n_par_rangee": 3, "ey": 100.0, "ex": 150.0}, **MURALE_C5),
                                     {"r_Q": "E·l_p·t_p³/(12·n·k_a·e_Q)", "F_t": "(Z + F_Q)·k_0/(k_0 + 2·k_1)"}),
        "trois par rangée, boulons": (cas(anc={"n_par_rangee": 3, "ey": 50.0, "type": "boulon"}), {"k_0": "1/(4·m³/(E·min(b_p/2, m + 25)·t_p³))"}),
    }
    for nom, (c, attendu) in etats.items():
        r = ET.verifier(c)
        lignes, fausses = ecrites(r)
        manque = [(k, v, FO.rendre(lignes[k]) if k in lignes else None) for k, v in attendu.items() if k not in lignes or v not in FO.rendre(lignes[k]).replace(" ", " ")]
        eta = lignes.get("η_ailes") or lignes.get("η_p")
        noms = [s.nom for s in FO.platine(r)["subs"]]
        chk(f"{nom} : {len(lignes)} lignes ré-évaluées, les formules attendues, chaque ligne une fois, le taux de la platine écrit", not fausses and not manque and eta is not None
            and pres(eta.res, taux(r, "platine")) and len(noms) == len(set(noms)), (fausses[:2], manque[:2], [x for x in set(noms) if noms.count(x) > 1]))


ctl_ecritures()


def note(e) -> str:
    """Ce que la note PDF du garde-corps écrit, les blancs regroupés. (01/01/2027 — la suite SUIT la note A3 : une page, sans la méthode ; chaque
    chapitre porte le cas et l'endroit qui le gouvernent sous son titre, le récapitulatif l'effet, la résistance et le taux à une décimale.)"""
    return texte_du_cas(NT.generer_note(e, ET.cas_actif(e), {"nom_projet": "Essai", "partie": "Garde-corps", "indice": "A", "date": "24/12/2026"}))


def ecran(e) -> dict:
    """Ce que l'écran montre : la colonne des résultats et les fenêtres de calcul, sans leurs balises."""
    r = G.resultat(e, avec_optimaux=False)
    return {k: " ".join(html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(div|p|b|span|td|tr|h\d)>", " ", r[k]))).replace("\u202f", " ").replace("\xa0", " ").split()) for k in ("resultat", "volets")}


def saisir(*pas):
    e = G.nouvel_etat()
    for ch, v in pas:
        m = G.modifier(e, ch.split("/"), v)
        assert m is None, (ch, v, m)
    return e


def ctl_vu_partout():
    """La vérification nouvelle et l'avertissement se voient à l'écran (la ligne du résultat, la fenêtre de calcul) et dans la
    note (le bloc ANCRAGE, le récapitulatif) — l'avertissement une seule fois, avec ce qui reste à vérifier : sous le verdict à
    l'écran, dans la conclusion de la note, dont le bandeau dit « À VÉRIFIER »."""
    e = saisir(("fixation/platine/lp", "250"), ("fixation/platine/tp", "8"), ("fixation/ancrage/ey", "200"))
    ec, p1 = ecran(e), note(e)
    # (25/12/2026 — la suite SUIT : l'avertissement tient sur UNE ligne sous le verdict, « Platine souple », sa raison dans la bulle d'aide
    #  (un appui, sur les trois formats), et un bouton le règle : il porte la platine à l'épaisseur que le moteur nomme, ``t_souple``)
    brut = G.resultat(e)["resultat"]
    t_s = ET.verifier(G._cas(e))["fixation"]["t_souple"]
    ligne = re.search(r'<div class="et-avis">.*?<span class="aide" title="([^"]*)">Platine souple</span><button type="button" class="btn sm" data-agir '
                      r'data-chemin="fixation/platine/tp" data-valeur="(\d+)"[^>]*>([^<]*)</button></div>', brut, re.S)
    chk("à l'écran : « Platine … Ailes 89,3 ≤ 156,7 N/mm² », la fenêtre de calcul nomme « Platine · ailes » et écrit σ ailes, l'avertissement est dit "
        "(une ligne, une fois : « Platine souple », sa raison dans la bulle, le bouton à l'épaisseur du moteur)",
        "Platine 150 × 250 × 8" in ec["resultat"] and "Ailes 89,3 ≤ 156,7 N/mm²" in ec["resultat"] and "Platine · ailes" in ec["volets"] and "57,0" in ec["volets"]
        and ec["resultat"].count("Platine souple") == 1 and ec["resultat"].count("souple") == 1 and bool(ligne) and t_s == 12
        and html.unescape(ligne.group(1)).startswith("son bord fait levier, les ancrages peuvent dépasser leur résistance")
        and ligne.group(2) == str(t_s) and ligne.group(3).replace("\u00a0", " ") == f"Épaissir à {t_s} mm", (ec["resultat"][:300], ligne and ligne.groups()))
    m_ = G.modifier(e, ["fixation", "platine", "tp"], ligne.group(2) if ligne else "12")
    apres = G.resultat(e)["resultat"]
    chk("« Épaissir à 12 mm » règle l'avertissement d'un appui : la platine passe à 12 mm, « Platine souple » n'est plus dit (et sans lui, plus de bouton)",
        m_ is None and "souple" not in apres and 'data-chemin="fixation/platine/tp"' not in apres and "150 × 250 × 12" in apres, apres.count("souple"))
    e = saisir(("fixation/platine/lp", "250"), ("fixation/platine/tp", "8"), ("fixation/ancrage/ey", "200"))
    chk("dans la note : les ailes en torsion, ηailes = 57,0 %, le taux de la platine au récapitulatif, l'avertissement une fois",
        "ηailes = σailes/σadm = 89,3/156,7 = 57,0 %" in p1 and "Platine 150 × 250 × 8 89,3 N/mm² 156,7 N/mm² 57,0 %" in p1 and p1.count("souple") == 1
        and "À vérifier : charge ponctuelle en tête non prise" in p1 and "À vérifier : platine souple : son bord fait levier" in p1 and "À VÉRIFIER" in p1, p1[-900:])


ctl_vu_partout()

print("\n=== CORN-18 · en latérale, la charge verticale agit dans l'axe du montant, à t_p + h/2 du béton (non conservatif, mineur) ===")


def ctl_excentricite():
    """Latéral neuf (RHS 50x30x3, t_p 10, d_h 50, b_p 150, e_x 100), q_h et q_v cumulées, q_v = 1 kN/m, N_Rd 4,5 kN (3,0 en
    service) : P = 0,45 kN à y_P = 1100 + 50 + 75 = 1225 mm, N_v = 1 × 0,9 = 0,90 kN dans l'axe du tube, à 10 + 25 = 35 mm du
    nez de dalle : M = 551,25 + 31,5 = 582,75 kN·mm ; Z = 5827,5 + 225 = 6052,5 N, F_t = 3026 N (avant 2869) ;
    (3026/3000)^1,5 + (225/8000)^1,5 = 1,0131 + 0,0047 = 101,8 %.
    La soudure, au plan des cordons (à h/2 = 25 mm) : M_x = 551,25 + 22,5 = 573,75 kN·mm sur deux cordons verticaux de
    150 − 2·4 = 142 mm, a 4 : W = 2·4·142²/6 = 26885 mm³, A = 1136 mm² ; σ = 21,34 + 0,40, τ = 0,79 N/mm² ;
    |f| = 4·√(21,74² + 0,79²) = 87,0 N/mm sur 392,4 : 22,2 % (21,3 sans le bras)."""
    r = ET.verifier(cas(fix="laterale", charges={"cumul": True, "qv": 1.0}, anc={"NRd": 4.5}))
    p, s = r["fixation"]["platine"], r["fixation"]["soudure"]
    chk("latéral neuf, cumul, q_v 1 kN/m, N_Rd 4,5 : F_t = 2,87 → 3,03 kN, ancrages 95,6 → 101,8 %, « Conforme, attention » → « Non conforme »",
        p["cas_charge"] == "1+2" and pres(p["M"], 582750.0) and pres(p["Ft"], 3026.25) and pres(taux(r, "ancrage"), 1.0179) and r["statut"] == "nok",
        (p["cas_charge"], p["M"], p["Ft"], taux(r, "ancrage"), r["statut"]))
    f = 4 * math.hypot(573750.0 / (8 * 142 ** 2 / 6) + 450 / 1136.0, 900 / 1136.0)
    chk("la soudure reçoit N_v·h/2 : 21,3 → 22,2 %", pres(s["taux"], f / (100 * 9.81 / 10 * 4), 5e-3) and pres(f, 87.0, 2e-3), (s["taux"], f / 392.4))
    r = ET.verifier(cas(fix="laterale", charges={"cumul": True}))
    chk("latéral neuf en cumul : ancrages 47,8 → 49,1 %, platine 44,6 → 45,9 % (+ 2,9 %)", pres(taux(r, "ancrage"), 0.47813 + 0.45 * 35 / 100 / 2 / 6) and pres(taux(r, "platine"), 0.45867),
        (taux(r, "ancrage"), taux(r, "platine")))
    r = ET.verifier(cas(fix="laterale", montant="RHS 100x50x5", charges={"cumul": True, "categorie": "D", "qv": 1.0}, pl={"tp": 15.0}, anc={"NRd": 9.5, "ey": 110.0}))
    chk("RHS 100x50x5, t_p 15, commerces, q_v 1 : + 5,1 % — ancrages 90,6 → 95,2 %, « attention »", pres(r["fixation"]["platine"]["Ft"], (0.9 * 1225 + 0.9 * 65) / 100 * 500 + 225)
        and pres(taux(r, "ancrage"), 0.9521) and r["statut"] == "attention", (r["fixation"]["platine"]["Ft"], taux(r, "ancrage")))
    r = ET.verifier(cas(fix="laterale"))
    chk("sans cumul, sous q_h seule : rien ne bouge (47,8 et 44,6 %, soudure 21,3 %)", pres(taux(r, "ancrage"), 0.47813) and pres(taux(r, "platine"), 0.44642) and pres(taux(r, "soudure"), 0.21305),
        (taux(r, "ancrage"), taux(r, "platine"), taux(r, "soudure")))


def ctl_equilibre():
    """La relation : le couple des ancrages équilibre TOUTES les charges par rapport au plan du béton, M = P·y_P + N_v·(t_p + h/2),
    quels que soient le montant, l'épaisseur et q_v ; et plus de charge verticale ne soulage jamais une platine latérale.
    À l'angle, P₂ agit au même bras : M_y = P₂·(t_p + h/2), qui tire une colonne, F_t = Z/2 + M_y/(2·e_y) ; la platine fléchit de ce
    côté, sous le même ancrage : M_p = 2·F_t·m."""
    fautes, n_etats = [], 0
    for post, h, b in (("RHS 50x30x3", 50.0, 30.0), ("RHS 100x50x5", 100.0, 50.0), ("CHS 48.3x3.2", 48.3, 48.3), ("Plat 80x15", 80.0, 15.0)):
        for tp in (8.0, 15.0):
            prec = 0.0
            for qv in (0.0, 0.5, 1.0, 2.0):
                r = ET.verifier(cas(fix="laterale", montant=post, charges={"cumul": True, "qv": qv}, pl={"tp": tp, "lp": 180.0}, anc={"ey": 120.0}))
                p = r["fixation"]["platine"]
                n_etats += 1
                if not (pres(p["M"], 450.0 * 1225 + 900 * qv * (tp + h / 2)) and pres(p["T"], (p["M"] / 100 + 225) / 2) and p["Ft"] >= max(prec, p["T"]) - 1e-9
                        and pres(r["fixation"]["soudure"]["cas"]["params"]["zR"], h / 2)):
                    fautes.append((post, tp, qv, p["M"], p["Ft"], prec))
                prec = p["Ft"]
    chk(f"M = P·y_P + N_v·(t_p + h/2) et la soudure à z = h/2 ({n_etats} états) ; F_t ne baisse jamais quand q_v augmente", n_etats == 32 and not fautes, fautes[:3])
    a = {**FX.fixation_defaut()["ancrage"], "ex": 200.0, "ey": 140.0}
    args = (1000.0 * 1275, 1000.0, 1000.0, 1000.0 * 1275, 60.0, {"bp": 250.0, "lp": 200.0, "tp": 10.0, "d_h": 50.0}, a, 4.0, ME.methode_defaut(), 235.0, "angle", None)
    p0, p = FX.platine_laterale(*args), FX.platine_laterale(*args, 1000.0 * 60)
    chk("montant d'angle, P₂ = 1 kN à 10 + 50 = 60 mm du béton : M_y = 60 kN·mm, F_t = 3,44 → 3,44 + 60/(2 × 140)·10³ = 3,65 kN, la platine 37,4 → 39,7 % (+ 6,2 %)",
        pres(p0["Ft"], 3437.5) and pres(p["Ft"], 3437.5 + 60000 / 280.0) and pres(p0["taux_platine"], 0.3737) and pres(p["Mp"], 2 * p["Ft"] * p["m"])
        and pres(p["taux_platine"], 0.3737 * p["Ft"] / 3437.5) and pres(p["Fv"], p0["Fv"]), (p0["Ft"], p["Ft"], p0["taux_platine"], p["taux_platine"]))


def ctl_excentricite_ecrite():
    """La fenêtre de calcul et la note écrivent M et M_y ; le bras m se cote jusqu'à la colonne voisine du montant (à quatre par
    rangée, il était tracé jusqu'à la plus lointaine, avec la valeur de la plus proche)."""
    r = ET.verifier(cas(fix="laterale", charges={"cumul": True}))
    lignes, fausses = ecrites(r)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : un nombre d'au moins quatre chiffres porte l'espace de ses milliers,
    #  dans une ligne de calcul comme ailleurs : « 1 225 », espace fine insécable)
    chk("en cumul : « M = P·y_P + N_v·(t_p + h/2) = 0,45 × 1 225/10³ + 0,45 × (10 + 50/2)/10³ = 0,567 kN·m »",
        not fausses and FO.rendre(lignes["M"]) == "M = P·y_P + N_v·(t_p + h/2) = 0,45 × 1\u202f225/10³ + 0,45 × (10 + 50/2)/10³ = 0,567 kN·m", (FO.rendre(lignes["M"]) if "M" in lignes else None, fausses))
    r = ET.verifier(cas(fix="laterale", geometrie={"forme": "L"}, charges={"mode": "P", "P": 1.0}, anc={"VRd": 4.0}))
    lignes, fausses = ecrites(r)
    chk("à l'angle : M_y = P₂·(t_p + h/2), F_t = Z/n + M_y/(2·e_y) et M_p = n·F_t·m écrits, chaque ligne ré-évaluée",
        not fausses and "M_y = P₂·(t_p + h/2) = 1 × (10 + 50/2)/10³" in FO.rendre(lignes.get("M_y", lignes["Z"])) and "F_t = Z/n + M_y/(2·e_y)" in FO.rendre(lignes["F_t"])
        and "M_p = n·F_t·m" in FO.rendre(lignes["M_p"]), ([FO.rendre(s) for s in lignes.values()][:16], fausses))
    r = ET.verifier(cas(fix="laterale", pl={"lp": 290.0}, anc={"n_par_rangee": 4, "ey": 80.0}))
    m, longueurs = r["fixation"]["platine"]["m"], []
    for cle, _, d in SC.vues(r):
        for g in d.cotes if cle in ("platine", "pied") else []:
            ext = next((x["lignes"] for x in g.get("enfants", []) if x.get("cls") == ["ext"]), None) if "calc" in g.get("cls", []) else None
            if ext and cle == "platine" and ext[0][0][0] > 0:
                longueurs.append(ext[1][0][0] - ext[0][0][0])                      # la vue de face : m court le long de l_p
            elif ext and cle == "pied":
                longueurs.append(ext[1][0][1] - ext[0][0][1])                      # la coupe horizontale
    chk("quatre par rangée : la cote m se trace à sa valeur, jusqu'à la colonne voisine (avant : jusqu'à la dernière), sur les deux vues",
        len(longueurs) == 2 and all(pres(x, m) for x in longueurs), (m, longueurs))


ctl_excentricite()
ctl_equilibre()
ctl_excentricite_ecrite()

print("\n=== CORN-10 · « Ancrages » et « Platine » : chacun le plus grand taux de SA pièce, sur tous les montants et tous les cas ===")


def ctl_deux_pires():
    """L latérale (3 600 en 4 travées, 2 400 en 3), commerces (q_h = 1 kN/m), RHS 50x30x3, N_Rd 15, V_Rd 4 (10 et 2,667 kN en service).
    Les ancrages gouvernent au montant d'ANGLE M5 : P₁ = 0,45, P₂ = 0,40 kN à y_P = 1225 mm ; Z = 5512,5 + 225 = 5737,5 N ;
    F_t = 2868,75 + 0,40·35/(2 × 100)·10³ = 2938,75 N ; torsion 0,40·1225 = 490 kN·mm, r = 70,71, Σr² = 20000 :
    F_v = 100 + 1732,4 = 1832,4 N ; (0,29388)^1,5 + (0,68716)^1,5 = 0,1593 + 0,5696 = 72,9 % (72,3 % sans le bras de P₂, CORN-18).
    La platine se pose sur l'un ou l'autre nez de dalle (CORN-09) : P₁ = 0,40, P₂ = 0,45 kN ; Z = 4900 + 200 = 5100 N ; F_t = 2550 + 78,75 =
    2628,75 N ; F_v = 112,5 + 551,25·70,71/20 = 2061,5 N ; 0,1348 + 0,6797 = 81,4 %, la pire des deux.
    La platine gouverne au montant courant M2 : P = 0,90 kN, Z = 11475 N, 89,3 %. L'écran lisait les DEUX taux sur M2 : 57,4 %."""
    c = cas(fix="laterale", geometrie={"forme": "L"}, charges={"categorie": "D"}, anc={"NRd": 15.0, "VRd": 4.0})
    r = ET.verifier(c)
    an, pl = r["fixation"]["ancrage"], r["fixation"]["flexion"]
    main = (2628.75 / 10000) ** 1.5 + ((112.5 + 551250 * math.hypot(50, 50) / 20000) / (4000 / 1.5)) ** 1.5
    chk("L latérale, commerces : « Ancrages 57,4 % » (ceux de M2) → 81,4 % (M5, l'angle, avec sa torsion, la pire de ses deux orientations) ; la platine reste à 89,3 % (M2)",
        an["element"] == "M5" and pl["element"] == "M2" and pres(taux(r, "ancrage"), main) and pres(main, 0.8145) and pres(taux(r, "platine"), 0.8928)
        and r["fixation"]["platine"] is pl, (an["element"], pl["element"], taux(r, "ancrage"), taux(r, "platine")))
    r2 = ET.verifier(cas(fix="laterale", montant="RHS 100x60x5", geometrie={"forme": "L"}, charges={"mode": "P", "P": 1.0}, pl={"bp": 250.0, "lp": 200.0},
                         anc={"ex": 200.0, "ey": 140.0, "NRd": 36.0}))
    chk("L, charge P = 1 kN par montant, RHS 100x60x5 : « Ancrages 14,3 % » (M1) → 35,8 % (M5, l'angle) ; platine 37,4 % (M1) → 39,7 % (M5, sa part de P₂, CORN-18)",
        r2["fixation"]["ancrage"]["element"] == "M5" and pres(taux(r2, "ancrage"), 0.3576) and pres(taux(r2, "platine"), 0.3737 * (1 + 60 / 280 / 3.4375)),
        (taux(r2, "ancrage"), taux(r2, "platine")))
    return c


def joues(c):
    """(Le résultat du garde-corps, toutes les platines jouées pour lui : chaque montant, chaque cas.)"""
    vraies, toutes = (FX.platine_boulonnee, FX.platine_laterale), []

    def espion(f):
        def g(*a, **k):
            toutes.append(f(*a, **k))
            return toutes[-1]
        return g
    FX.platine_boulonnee, FX.platine_laterale = (espion(f) for f in vraies)
    try:
        return ET.verifier(c), toutes
    finally:
        FX.platine_boulonnee, FX.platine_laterale = vraies


def ctl_pire_de_chaque_piece():
    """La relation, sur des états tirés : le taux affiché d'une pièce est le plus grand de ceux joués, le verdict aussi ; la
    platine ne se sépare de ses ancrages que si son taux est PLUS GRAND ailleurs (en cumul, les cas 1 et 1 + 2 tordent ses ailes
    également : la note nommait trois gouvernants)."""
    h, fautes, muets, n_etats, n_autres, n_cis = random.Random(1010), [], [], 0, 0, 0
    for _ in range(160):
        type_ = h.choice(("barreaudage", "barreaudage", "lisses", "murale", "main_courante"))
        lat = type_ != "murale" and h.random() < 0.6
        c = cas(type_, fix="laterale" if lat else "platine", montant=None if type_ == "murale" else h.choice(("RHS 60x40x4", "RHS 100x50x5", "SHS 60x60x5", "Plat 80x20")),
                geometrie={"forme": h.choice(("droit", "L", "U"))}, charges={"cumul": h.random() < 0.4, "categorie": h.choice(("A", "C5", "D")), "qr": h.choice((0.5, 3.0)), "qv": h.choice((0.5, 2.0))},
                pl={"bp": h.choice((160.0, 220.0)), "lp": h.choice((260.0, 420.0)), "tp": h.choice((8.0, 12.0, 20.0))},
                anc={"ex": h.choice((110.0, 125.0)), "ey": h.choice((90.0, 120.0)), "n_par_rangee": h.choice((2, 2, 4)), "NRd": h.choice((9.0, 30.0)), "VRd": h.choice((3.0, 12.0)),
                     "type": h.choice(("cheville", "cheville", "boulon"))},
                soud={"jonction": h.choice(("angle", "angle", "partielle"))})
        r, toutes = joues(c)
        toutes = [p for p in toutes if p.get("taux_max") is not None]
        if not toutes or taux(r, "platine") is None:
            continue
        n_etats += 1
        an, pl = r["fixation"]["ancrage"], r["fixation"]["flexion"]
        n_autres += an is not pl
        if an is not pl and an["taux_platine"] >= pl["taux_platine"]:
            fautes.append(("deux gouvernants au même taux", an["element"], an["cas_charge"], pl["element"], pl["cas_charge"]))
        if not (taux(r, "ancrage") == max(p["taux_boulons"] for p in toutes) and taux(r, "platine") == max(p["taux_platine"] for p in toutes)):
            fautes.append((c["geometrie"]["forme"], c["fixation"]["type"], taux(r, "ancrage"), taux(r, "platine")))
        if ecrites(r)[1]:
            fautes.append(("écrit", c["geometrie"]["forme"], c["fixation"]["type"], ecrites(r)[1][:1]))
        # (CORN-12) le taux affiché des ancrages est celui d'une ligne écrite : traction, cisaillement ou interaction
        subs = {s.nom: s.res for s in FO.platine(r)["subs"]}
        n_cis += subs.get("η_v", 0.0) > max(subs["η_t"], subs["η_inter"])
        if max(subs.get(k, 0.0) for k in ("η_t", "η_v", "η_inter")) != taux(r, "ancrage") or subs.get("η_ailes", subs.get("η_p", 0.0)) != taux(r, "platine"):
            muets.append((c["geometrie"]["forme"], c["fixation"]["type"], taux(r, "ancrage"), taux(r, "platine"), {k: v for k, v in subs.items() if k.startswith("η")}))
    chk(f"chaque taux affiché est le plus grand de sa pièce, chaque ligne écrite se refait ({n_etats} états tirés, dont {n_autres} où la platine et ses ancrages gouvernent à deux endroits)",
        n_etats > 100 and n_autres > 5 and not fautes, (n_etats, n_autres, fautes[:3]))
    chk(f"CORN-12 · le taux affiché des ancrages, et celui de la platine, est toujours celui d'une ligne écrite ({n_cis} états où le cisaillement seul gouverne)",
        n_cis > 5 and not muets, (n_cis, muets[:3]))


def ctl_deux_pires_ecrits(c):
    """L'écran et la note nomment le montant de chacun ; la platine reprend SA ligne Z."""
    r = ET.verifier(c)
    b = FO.platine(r)
    e = G.nouvel_etat()
    e["cas"][0] = c
    ec, t = ecran(e), note(e)
    chk("la fenêtre de calcul : « Ancrages — efforts, montant M5 », « Platine en flexion, montant M2 » et sa ligne Z = 11,475 kN ; « Traction et cisaillement 0,81 ≤ 1,00 »",
        [t for t, _ in b["groupes"]] == ["Ancrages — efforts, montant M5", "Ancrages — résistances et taux", "Platine en flexion, montant M2"]
        # (25/12/2026 — la suite SUIT : la ligne du tableau nomme son critère en un mot, « Interaction », puis la comparaison)
        and b["groupes"][2][1][0].nom == "Z" and pres(b["groupes"][2][1][0].res, 11.475) and "81 % Interaction 0,81 ≤ 1,00" in ec["resultat"], ([t for t, _ in b["groupes"]], ec["resultat"][-400:]))
    chk("la note : la platine « au centre de la platine M2 », les ancrages « … M5 », F_v,tors = P₂·y_P·r/Σr² écrit, 81,4 % au récapitulatif",
        re.search(r"Platine latérale 150 × 150 × 10 [^%]* % Cas 1 · qh seule ; au centre de la platine M2 :", t)
        and re.search(r"Ancrages · 2 × 2 chevilles M12 [^%]* % Cas 1 · qh seule ; au centre de la platine M5 :", t)
        # (26/12/2026, réunion de l'étape 5 — la suite SUIT : les milliers séparés dans la note, « 1 225 », « 20 000 »)
        and "Fv,tors = P₂·yP·r/Σr² = 0,45 × 1 225 × 70,71/20 000 = 1,949 kN" in t and "81,4 %" in t, t[-1500:])


ctl_deux_pires_ecrits(ctl_deux_pires())
ctl_pire_de_chaque_piece()

print("\n=== CORN-12 · le cisaillement des ancrages, vérifié seul, s'écrit ===")


def ctl_cisaillement():
    """Console au mur e = 60 mm, q_v = 2 kN/m sur 0,9 m : R_v = 2 × 0,9 = 1,80 kN sur quatre chevilles, F_v = 0,45 kN ;
    V_Rd/γ_F = 3/1,5 = 2,00 kN : η_v = 22,5 % (EN 1992-4 §7.2.2). Interaction (0,72/10)^1,5 + (0,45/2)^1,5 = 12,6 %,
    traction 7,2 % : le cisaillement seul gouverne, et rien n'écrivait 22,5 %. Un boulon : F_v/F_v,Rd."""
    e = saisir(("type", "murale"), ("fixation/console/e", "60"), ("charges/qv", "2"), ("fixation/ancrage/NRd", "15"), ("fixation/ancrage/VRd", "3"))
    r = ET.verifier(e["cas"][0])
    ec, p1 = ecran(e), note(e)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la limite d'une ligne du tableau s'écrit comme sur sa ligne de calcul,
    #  sans décimale ajoutée — « 2 kN », « 11 mm » (``api_web.garde_corps._tableau`` : ``C.saisie(vl, 0, …)``) ; elle s'écrivait
    #  « 2,0 kN » au tableau seulement : une grandeur, une écriture sur son écran)
    chk("console courte : « Ancrages 23 % — Traction et cisaillement 0,13 ≤ 1,00 » → « Cisaillement 0,45 ≤ 2 kN », « Ancrages · cisaillement 22,5 » dans la fenêtre de calcul",
        pres(taux(r, "ancrage"), 0.225) and "Cisaillement 0,45 ≤ 2 kN" in ec["resultat"] and "Ancrages · cisaillement" in ec["volets"] and "22,5" in ec["volets"], ec["resultat"][-500:])
    chk("la note : ηv = Fv/VRd = 0,45/2 = 22,5 %", "ηv = Fv/VRd = 0,45/2 = 22,5 %" in p1, p1[-900:])
    lignes = ecrites(ET.verifier(cas(anc={"type": "boulon"})))[0]
    chk("un boulon : η_v = F_v/F_v,Rd ; sans cisaillement (platine arrachée), pas de ligne", "η_v = F_v/F_v,Rd = " in FO.rendre(lignes["η_v"]) and "η_v" not in ecrites(ET.verifier(cas(**MURALE_C5)))[0],
        FO.rendre(lignes["η_v"]) if "η_v" in lignes else None)


ctl_cisaillement()

print("\n=== CORN-14 · le trou d'une cheville vient du diamètre écrit dans son nom (non conservatif, mineur) ===")
TROUS = {"cheville M12": (12, 14), "cheville M16": (16, 18), "HST3 M16x140": (16, 18), "tige HM 20 + résine": (20, 22), "cheville m10": (10, 12), "M8": (8, 10), "M24": (24, 26),
         "M30": (30, 33), "M12 ou M16": (16, 18), "goujon-M20": (20, 22),
         # sans diamètre lisible : M12, comme avant
         "": (12, 14), "cheville": (12, 14), "FAZ II 12/30": (12, 14), "M6": (12, 14), "M160": (12, 14), "HIT-RE 500 V4": (12, 14), "ALUM16": (12, 14)}


def ctl_trou():
    """Platine 134 × 134, e_x = e_y = 100 : la pince vaut (134 − 100)/2 = 17 mm. M12 : trou de 14 mm, 1,2·14 = 16,8 mm,
    admise. M16 : 18 mm, 21,6 mm ; M20 : 22 mm, 26,4 mm : refusées (EN 1993-1-8 Tab. 3.3)."""
    def r(nom, **kw):
        return ET.verifier(cas(pl={"bp": 134.0, "lp": 134.0}, anc={"nom": nom}, **kw))
    r12, r16, r20 = r("cheville M12"), r("cheville M16"), r("cheville M20")
    chk("pince de 17 mm : « cheville M16 », « M20 » acceptées avec un trou de 14 mm → refusées (17 mm < 1,2·d₀ = 21,6 et 26,4 mm) ; M12 admise",
        r12["statut"] == "attention" and r16["statut"] == r20["statut"] == ET.REFUS and "= 17 mm < 1,2·d₀ = 21,6 mm" in r16["messages"][0] and "= 17 mm < 1,2·d₀ = 26,4 mm" in r20["messages"][0],
        (r12["statut"], r16["messages"][:1], r20["messages"][:1]))
    lus = {nom: FX.percage({"type": "cheville", "nom": nom}) for nom in TROUS}
    chk(f"{len(TROUS)} noms : le diamètre et le trou lus ; sans diamètre lisible, M12 et 14 mm", all(lus[k] == (float(d), float(d0)) for k, (d, d0) in TROUS.items()),
        {k: v for k, v in lus.items() if v != tuple(map(float, TROUS[k]))})
    trous = {b: FX.percage({"type": "boulon", "boulon": b, "classe_boulon": "8.8", "nom": "cheville M30"}) for b in FX.boulons()}
    chk("un boulon garde le trou de la bibliothèque (M12 : 13 mm), quel que soit le nom de la cheville", trous["M12"] == (12.0, 13.0) and trous["M16"] == (16.0, 18.0), trous)
    # en latérale : e_y = 60, b = 30, cordon de 4 : 15 mm du nu à l'axe ; M16 : 9 + 5,66 = 14,7 admis ; M20 : 11 + 5,66 = 16,7 refusé
    lat = {nom: ET.verifier(cas(fix="laterale", anc={"ey": 60.0, "nom": nom}))["statut"] for nom in ("cheville M12", "cheville M16", "cheville M20")}
    chk("latérale : les trous qui mordent le cordon et les pinces lisent le même trou (M20 refusée, M12 et M16 admises)",
        lat == {"cheville M12": "attention", "cheville M16": "attention", "cheville M20": ET.REFUS}, lat)
    fautes = []
    for bp in (120.0, 130.0, 134.0, 140.0, 146.0, 150.0, 160.0):
        for ex in (80.0, 90.0, 100.0, 110.0):
            tient = [dalle("RHS 50x30x3", "M", bp, bp, 12.0, ex, 80.0, nom=f"M{d}")["taux_max"] is not None for d in (8, 10, 12, 16, 20, 24)]
            if any(b and not a for a, b in zip(tient, tient[1:])):
                fautes.append((bp, ex, tient))
    chk("une cheville plus grosse n'est jamais admise là où une plus petite est refusée (28 platines, M8 à M24)", not fautes, fautes[:3])


def trou_du_champ(form):
    """Ce que l'écran écrit au bout du champ du nom de la cheville, libellé « Cheville » (25/12/2026 — la suite SUIT : « Cheville, trou de
    14 mm » était le LIBELLÉ, sur deux lignes dans la colonne des données ; le trou se lit désormais en gris au bout du champ, comme une unité)."""
    m = re.search(r'<label><span>Cheville</span></label><div class="field text"><input data-chemin="fixation/ancrage/nom"[^>]*><span class="u">([^<]*)</span></div>', form)
    return m.group(1) if m else None


def ctl_trou_ecrit():
    """Le trou s'écrit à côté du nom, à l'écran et dans la note, et les dessins le montrent."""
    e = saisir(("fixation/ancrage/nom", "cheville M16"))
    r = ET.verifier(e["cas"][0])
    form, p1 = G.formulaire(e), note(e)
    cercles = [x for d in (d for cle, _, d in SC.vues(r) if cle == "platine") for x in d.corps if x.get("t") == "circle" and "bo" in x.get("cls", [])]
    chk("« cheville M16 » : « trou de 18 mm » au bout du champ « Cheville », « 2 × 2 chevilles M16, trou de 18 mm » dans la note, quatre trous de 18 mm au dessin",
        trou_du_champ(form) == "trou de 18 mm" and "2 × 2 chevilles M16, trou de 18 mm (NRd 9 kN" in p1 and len(cercles) == 4 and all(pres(x["r"], 9.0) for x in cercles),
        (p1[p1.find("chevilles"):][:90], [x.get("r") for x in cercles]))
    chk("par défaut : « Cheville », « trou de 14 mm » au bout de son champ, rien d'autre ne bouge",
        trou_du_champ(G.formulaire(G.nouvel_etat())) == "trou de 14 mm" and pres(ET.verifier(cas())["taux_max"], 0.77928))


ctl_trou()
ctl_trou_ecrit()

print("\n=== Relecture du 24/12/2026 · le levier en latérale, trois ancrages par rangée, la platine souple, une lettre par grandeur ===")
LATERALE_MINCE = dict(fix="laterale", pl={"bp": 250.0, "lp": 230.0, "tp": 6.0})
# (montant : b ; par rangée, b_p, l_p, t_p, e_x, e_y ; traction de l'ancrage le plus tendu rapportée à T, dans la plaque du relecteur — béton en
# appui simple, chevilles de 100 kN/mm)
PLAQUES_LATERALES = ((12.0, 2, 160.0, 195.0, 6.0, 110.0, 155.0, 1.57), (48.3, 2, 255.0, 230.0, 6.0, 205.0, 180.0, 1.56), (40.0, 2, 180.0, 265.0, 8.0, 140.0, 185.0, 1.32),
                     (40.0, 2, 224.0, 205.0, 5.0, 190.0, 125.0, 1.29), (12.0, 2, 245.0, 245.0, 10.0, 205.0, 165.0, 1.29), (40.0, 2, 239.0, 185.0, 6.0, 205.0, 125.0, 1.27),
                     (40.0, 4, 175.0, 295.0, 15.0, 125.0, 85.0, 0.77))
# (montant : h, b ; b_p, l_p, t_p, e_x, e_y ; part de l'ancrage du milieu dans la rangée, la même plaque)
PLAQUES_A_TROIS = ((60.0, 40.0, 160.0, 290.0, 8.0, 110.0, 120.0, 0.708), (50.0, 30.0, 150.0, 250.0, 10.0, 100.0, 100.0, 0.596), (60.0, 40.0, 160.0, 200.0, 10.0, 110.0, 75.0, 0.519),
                   (50.0, 30.0, 150.0, 150.0, 8.0, 100.0, 50.0, 0.468), (50.0, 30.0, 150.0, 130.0, 8.0, 100.0, 40.0, 0.393), (60.0, 40.0, 160.0, 150.0, 10.0, 110.0, 50.0, 0.378),
                   (50.0, 30.0, 150.0, 150.0, 15.0, 100.0, 50.0, 0.289))


def ctl_levier_lateral():
    """Latérale neuve, platine 230 × 250 × 6, e_x 200, e_y 180, N_Rd 2,5 kN (1,667 en service) : M = 450·(1100 + 50 + 125) = 573750 N·mm,
    Z = 573750/200 + 225 = 3093,75 N, T = Z/2 = 1546,9 N, 92,8 %, « Conforme » avant. m = 90 − 15 − 4,525 = 70,475, e = 25 ;
    r = 210000·250·216/(24·10⁵·25) = 189 mm² ; F_Q = 1546,9·(70,475²/2 − 189)/(25·70,475 + 208,3 + 189) = 1643,7 N ; F_t = 3190,6 N, 191,4 % en
    traction (deux plaques : 127 à 129 % avec des chevilles de 30 kN/mm, 159 à 165 % à 100). La platine garde Z·m : le levier la soulage au nu."""
    r = ET.verifier(cas(**LATERALE_MINCE, anc={"ex": 200.0, "ey": 180.0, "NRd": 2.5}))
    p, m = r["fixation"]["platine"], 90.0 - 15.0 - D_H
    rr = 210000.0 * 250.0 * 216.0 / (24 * 1e5 * 25.0)
    Q = 1546.875 * (m * m / 2 - rr) / (25 * m + 625 / 3 + rr)
    chk("latérale 230 × 250 × 6, N_Rd 2,5 : F_t = 1,55 kN, « Conforme » 93 % → levier F_Q = 1,64 kN, F_t = 3,19 kN, traction 191 %, « Non conforme » ; platine 92,8 % inchangée",
        pres(rr, 189.0) and pres(Q, 1643.7) and pres(p["T"], 1546.875) and pres(p["Ft"], 1546.875 + Q) and pres(p["taux_t"], 1.9144) and r["statut"] == "nok"
        and pres(taux(r, "platine"), 6 * 3093.75 * m / (250 * 36) / S_ADM), (p["levier"], p["Ft"], r["statut"], taux(r, "platine")))
    r = ET.verifier(cas(fix="laterale"))
    chk("la latérale neuve (150 × 150 × 10) ne bouge pas : pas de levier (m²/2 < r), pas une ligne de plus",
        r["fixation"]["platine"]["levier"]["Q"] == 0.0 and pres(taux(r, "ancrage"), 0.47813) and "F_Q" not in ecrites(r)[0], r["fixation"]["platine"]["levier"])
    trop_bas = []
    for b, n, bp, lp, tp, ex, ey, plaque in PLAQUES_LATERALES:
        a = {**FX.fixation_defaut()["ancrage"], "ex": ex, "ey": ey, "n_par_rangee": n}
        p = FX.platine_laterale(1.225e6, 1e3, 0.0, 0.0, b, {"bp": bp, "lp": lp, "tp": tp}, a, 4.0, ME.methode_defaut(), 235.0)
        if p["Ft"] < plaque * p["T"]:
            trop_bas.append((b, bp, lp, tp, p["Ft"] / p["T"], plaque))
    chk(f"jamais moins que la plaque ({len(PLAQUES_LATERALES)} platines latérales, jusqu'à 1,57·T)", not trop_bas, trop_bas)
    fautes, n_etats, nuls = [], 0, 0
    for post in MONTANTS:
        for bp, lp, ex, ey, n in ((250.0, 230.0, 200.0, 180.0, 2), (150.0, 220.0, 100.0, 170.0, 2), (200.0, 420.0, 150.0, 130.0, 4)):
            prec = float("inf")
            for tp in (5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0):
                p, pb = laterale(post, 450.0, bp, lp, tp, ex, ey, n), laterale(post, 450.0, bp, lp, tp, ex, ey, n, type="boulon")
                if p["taux_max"] is None:
                    continue
                n_etats, q, qb = n_etats + 1, p["levier"]["Q"], pb["levier"]["Q"]
                nuls += q == 0.0
                if not (0.0 <= q <= prec + 1e-9 and qb >= q - 1e-9 and qb > 0 and pres(p["Ft"], p["Z"] / 2 + q) and pres(p["Mp"], p["Z"] * p["m"]) and p["taux_platine"] == pb["taux_platine"]):
                    fautes.append((post, bp, lp, tp, q, prec, qb))
                prec = q
    chk(f"en latérale aussi, le levier baisse quand la platine épaissit, jusqu'à zéro ({nuls} états) ; un boulon rigide en a plus ; la platine, elle, n'en dépend pas ({n_etats} états)",
        n_etats > 60 and nuls > 10 and not fautes, (n_etats, nuls, fautes[:3]))


def ctl_a_trois():
    """Garde-corps neuf auquel on AJOUTE un ancrage au milieu de chaque rangée (e_y 100 → 50) : Z = 6600 N. m = 50 − 25 − 4,525 = 20,475 ;
    ℓ₁ = √(20,475² + (50 − 15 − 4,525)²) = 36,713. k₀ = 1/(4·20,475³/(210000·45,475·1000) + 10⁻⁵) = 73,6 kN/mm ;
    k₁ = 1/(4·36,713³/(210000·61,713·1000) + 10⁻⁵) = 39,6 kN/mm ; F_t = 6600·73,6/(73,6 + 2·39,6) = 3179 N : 53,0 %
    (deux par rangée : 55,0 ; la rangée entière sur celui du milieu : 110 ; la plaque : 32 à 44)."""
    r = ET.verifier(cas(anc={"n_par_rangee": 3, "ey": 50.0}))
    p = r["fixation"]["ancrage"]
    k0, k1 = (1 / (4 * l ** 3 / (210000.0 * (l + 25.0) * 1000.0) + 1e-5) for l in (20.4745, 36.7126))
    chk("garde-corps neuf, un ancrage ajouté au milieu de chaque rangée : ancrages 55 → 115 %, « Non conforme » → 53,0 %, « Conforme » ; la platine garde Z entier (45,7 %)",
        pres(k0, 73560.0) and pres(k1, 39570.0) and pres(p["Ft"], 6600.0 * k0 / (k0 + 2 * k1)) and pres(taux(r, "ancrage"), 0.5299) and pres(taux(r, "platine"), 0.45739) and r["statut"] == "attention",
        (p["partage"], p["Ft"], taux(r, "ancrage"), taux(r, "platine"), r["statut"]))
    trop_bas = []
    for h, b, bp, lp, tp, ex, ey, plaque in PLAQUES_A_TROIS:
        part = FX.partage_a_trois(ex / 2 - h / 2 - D_H, ey - b / 2 - D_H, bp, tp, 210000.0, FX.K_CHEVILLE)["part"]
        if not plaque <= part <= 2 * plaque:
            trop_bas.append((h, bp, lp, tp, ey, part, plaque))
    chk(f"jamais moins que la plaque, ni plus du double ({len(PLAQUES_A_TROIS)} platines à trois par rangée)", not trop_bas, trop_bas)
    # la part du milieu : 1/3 quand les trois sont au droit du montant (sans saut avec Z/3), elle monte quand ceux du bord s'écartent, baisse quand la
    # platine épaissit ; et la platine, vérifiée avec Z entier sur l'ancrage du milieu, couvre ses ailes sous ce que ceux du bord prennent
    fautes, ailes, n_etats, n_tient = [], [], 0, 0
    for post in MONTANTS:
        hp, b = MONTANTS[post]
        for eff in EFFORTS:
            for bp, ex in ((150.0, 110.0), (220.0, 170.0)):
                par_tp = {}
                for tp in (5.0, 8.0, 12.0, 20.0):
                    prec = 1 / 3
                    for ey in (30.0, 40.0, 50.5, 60.0, 80.0, 120.0, 200.0):
                        p = dalle(post, eff, bp, 2 * ey + 60.0, tp, ex, ey, 3)
                        if p["taux_max"] is None:
                            continue
                        part = p["Ft"] / (p["Z"] + p["levier"]["Q"])
                        n_etats += 1
                        if part < prec - 1e-9 or part > 1 or part > par_tp.get(ey, 1.0) + 1e-9 or (ey <= b / 2 + D_H and not pres(part, 1 / 3)):
                            fautes.append((post, eff, bp, tp, ey, part, prec, par_tp.get(ey)))
                        prec, par_tp[ey] = part, part
                        if p["taux_platine"] <= 1:
                            n_tient += 1
                            bord, Nt = (1 - part) * p["Z"] and (1 - part), max(0.0, -p["N"])
                            s = math.hypot(3 * bord * Nt * max(0.0, ey - b / 2 - D_H), math.sqrt(3) * bord * p["M"]) / (bp * tp ** 2)
                            if s > p["lim_sigma"]:
                                ailes.append((post, eff, bp, tp, ey, s))
    chk(f"la part du milieu va de 1/3 à 1, sans saut au droit du montant ; elle monte avec e_y et baisse avec t_p ({n_etats} états)", n_etats > 500 and not fautes, (n_etats, fautes[:3]))
    chk(f"une platine à trois par rangée dite tenir tient aussi dans ses ailes, sous la part des ancrages du bord ({n_tient} états)", n_tient > 200 and not ailes, (n_tient, ailes[:3]))


def ctl_souple_verdict():
    """Une cheville que son levier mène trop loin n'est jamais dite « Conforme » : platine 180 × 250 × 6, e_x 130, e_y 200, N_Rd 5 kN (3,333 en service),
    Q = 0,5 kN posée à part : F_t = 550000/90/2 = 3056 N, 91,7 % ; m_y = 80,475, r = 210000·180·216/(24·10⁵·25) = 136,1 ;
    F_t·(1 + F_Q/F) = 3056·2,3165 = 7078 N (la plaque : 3,45 à 4,69 kN, 103 à 141 %).
    Au mur, console murale D de 120 mm, q_v 1 kN/m, 150 × 250 × 5, N_Rd 2 kN : l'arrachement gouverne (67,9 %, son levier compté), mais la charge
    verticale mène à 1,86 kN sur 1,33 — l'avertissement, lu dans le seul cas affiché, s'y perdait."""
    c = cas(pl={"bp": 180.0, "lp": 250.0, "tp": 6.0}, anc={"ex": 130.0, "ey": 200.0, "NRd": 5.0}, charges={"Q": 0.5}, methode={"comb": "max"})
    r, e = ET.verifier(c), G.nouvel_etat()
    e["cas"][0] = c
    p, ec, p1 = r["fixation"]["ancrage"], ecran(e), note(e)
    chk("platine 180 × 250 × 6, N_Rd 5 : bandeau « CONFORME η max 92 % » au-dessus de « les ancrages peuvent tirer plus que F_t » → « À vérifier », à l'écran, dans la note et son bandeau",
        pres(p["Ft"], 3055.6) and pres(taux(r, "ancrage"), 0.91667) and r["statut"] == "attention" and r["fixation"]["statut"] == "attention" and len(r["a_verifier"]) == 1
        and "platine souple" in r["a_verifier"][0] and G.resume_note(e, [r])["statut"] == "À vérifier" and "À VÉRIFIER" in p1 and "À vérifier : platine souple" in p1
        and "CONFORME η" not in p1, (r["statut"], r["a_verifier"], p1[:400]))
    r = ET.verifier(cas("murale", lisse="RHS 60x40x4", charges={"categorie": "D", "qv": 1.0, "Q": 0.5}, console={"e": 120.0}, pl={"lp": 250.0, "tp": 5.0}, anc={"ey": 200.0, "NRd": 2.0}))
    chk("au mur, l'arrachement affiché (cas 1) ne cache plus la charge verticale : 68 %, « Conforme » → « À vérifier », platine souple",
        r["fixation"]["ancrage"]["cas_charge"] == "1+Q" and pres(taux(r, "ancrage"), 0.679) and [x for x in r["a_verifier"] if "souple" in x] and r["statut"] == "attention",
        (r["fixation"]["ancrage"]["cas_charge"], taux(r, "ancrage"), r["a_verifier"], r["statut"]))


def ctl_lettres():
    """Une lettre, une valeur, sur la page d'un montant et de sa fixation : la charge ponctuelle Q et le levier s'appelaient tous deux « Q » (1 kN et
    1,326 kN), et r disait deux grandeurs en latérale à l'angle. Hors M, V, N (chaque pièce sous son cas) et e (la longueur d'une console au mur ;
    la distance au bord de la platine, le symbole du tableau 6.6)."""
    etats = {"murale avec Q": cas("murale", charges={"Q": 1.0, "categorie": "D"}, pl={"lp": 250.0, "tp": 8.0}, anc={"ey": 200.0}),
             "latérale mince, à l'angle": cas(**LATERALE_MINCE, anc={"ex": 200.0, "ey": 180.0}, geometrie={"forme": "L"}, charges={"mode": "P", "P": 1.0}),
             "trois par rangée, Q": cas(anc={"n_par_rangee": 3, "ey": 50.0}, charges={"Q": 1.0})}
    for nom, c in etats.items():
        r, vus = ET.verifier(c), {}
        for s in (x for bloc in (FO.montant, FO.console, FO.platine) for x in bloc(r)["subs"]):
            for sym, v in [(s.nom, s.res)] + [x[:2] for x in s.vals.values()]:
                vus.setdefault(sym, []).append(v)
        doubles = {k: sorted(set(v)) for k, v in vus.items() if k not in ("M", "V", "N", "e") and not all(pres(x, v[0], 1e-2) for x in v)}
        chk(f"{nom} : aucune lettre ne dit deux grandeurs ({len(vus)} symboles)", len(vus) > 25 and not doubles, doubles)
    q = [s for s in FO.platine(ET.verifier(etats["murale avec Q"]))["subs"] if s.nom == "F_Q"]
    chk("murale D, Q = 1 kN, platine 150 × 250 × 8 : le levier s'écrit F_Q = 1,326 kN", len(q) == 1 and pres(q[0].res, 1.3262), q and q[0].res)


ctl_levier_lateral()
ctl_a_trois()
ctl_souple_verdict()
ctl_lettres()

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
