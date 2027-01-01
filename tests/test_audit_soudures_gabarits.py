# -*- coding: utf-8 -*-
"""Soudures — les corrections du SECOND AUDIT (23/12/2026) : les gabarits C1 … C7, les contrôles, et la soudure du
garde-corps. Une section par constat ; l'état du constat, l'ANCIEN et le NOUVEAU résultat dans l'intitulé, le recalcul qui
fait foi écrit ici, à la main, sans le moteur ; puis la relation générale balayée sur plusieurs états. Chaque section
rougit quand on retire sa correction (mutations jouées sur une copie, consignées dans docs/acier/SOUDURES.md § 16).

    /usr/bin/python3.12 tests/test_audit_soudures_gabarits.py
"""
import copy
import html
import json
import math
import os
import random
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.garde_corps import bibliotheque as BI  # noqa: E402
from acier.garde_corps import etat as GE  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import formules as GF  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.garde_corps import note as GN  # noqa: E402
from acier.garde_corps import schemas as GS  # noqa: E402
from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import personnaliser as PZ  # noqa: E402
from acier.soudures import scene as SN  # noqa: E402
from acier.soudures import schemas as SC  # noqa: E402
from api_web import garde_corps as GW  # noqa: E402
from api_web import soudures as S  # noqa: E402

T0 = time.time()
OK, KO = [], []
LIM_C, LIM_P = 360.0 / (0.8 * 1.25), 0.9 * 360.0 / 1.25          # S235 : f_u/(β_w·γM2) = 360 ; 0,9·f_u/γM2 = 259,2 N/mm²


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


def pres(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def cas(cfg, params=None, efforts=None, methode=None):
    """Un cas du gabarit ``cfg`` ; ses efforts : ceux de ``efforts``, les autres nuls."""
    c = ET.nouveau_cas(cfg)
    c["params"].update(copy.deepcopy(params or {}))
    c["efforts"] = dict({k: 0.0 for k in c["efforts"]}, **(efforts or {}))
    c["methode"].update(methode or {})
    return c


def verif(cfg, params=None, efforts=None, methode=None):
    return ET.verifier(cas(cfg, params, efforts, methode))


def ecran(c):
    """L'écran d'un cas : (sa sortie, le texte de la carte)."""
    e = S.nouvel_etat()
    e["cas"][0] = copy.deepcopy(c)
    r = S.resultat(S.normaliser(e))
    return r, texte(r["resultat"])


def texte(html_):
    import html
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", html_)))


def note_de(c) -> str:
    """Le texte de la note PDF d'un cas, sans ses blancs (la ligne se coupe où elle veut)."""
    with pymupdf.open(stream=NT.generer_note(ET.nouvel_etat(), c, {}), filetype="pdf") as d:
        return serre("".join(p.get_text() for p in d))


def serre(s: str) -> str:
    return "".join(s.replace(" ", " ").split())


def reserves(r):
    return [c["cle"] for c in r["controles"] if c["etat"] != CT.OK and c["famille"] != CT.RESISTANCE]


# ====================================================================== SOUD-01 — C7 soudé d'une seule face
print("\n=== SOUD-01 — bout à bout partiel d'UNE seule face : l'excentricité (t − p)/2 comptée et dite ===")
# Recalcul (EN 1993-1-8 §4.3.4, §4.12) : le métal fondu est la bande [t/2 − p ; t/2] de l'épaisseur, une section b × p dont
# le centre est à e = (t − p)/2 du plan moyen où passe N. À la racine, σ⊥ = N/(b·p) + 6·N·e/(b·p²) ; M, dans le plan du
# plat, y ajoute 6·M/(p·b²) au bord y < 0. b 200, t 10, p 4, N 40 kN : 50 + 225 = 275 N/mm², 275/259,2 = 106,1 %.
C7_1 = {"b": 200.0, "t": 10.0, "penetration": "partielle", "p": 4.0, "deux_faces": False}
r = verif("C7", C7_1, {"N": 40.0})
chk("SOUD-01 · C7 b 200, t 10, p 4, une face, N +40 — avant : 19,3 % « Conforme » (σ⊥ 50) ; après : σ⊥ = 50 + 225 = 275 N/mm², 106,1 %, non conforme",
    pres(max(p["sigma_perp"] for p in r["points"]), 275.0) and pres(r["taux_max"], 275.0 / LIM_P) and r["statut"] == ET.NOK and r["taux_texte"] == "106,1 %",
    (r["statut"], r["taux_texte"]))
c2 = {"l": 200.0, "tB": 10.0, "tA": 10.0, "jonction": "partielle", "renfort": 0.0, "deux_cordons": False}
ecarts, main, monotone = [], [], []
for b, t in ((200.0, 10.0), (100.0, 6.0), (150.0, 12.0), (300.0, 25.0)):
    prec = None
    for k in range(9):
        p = 3.0 + (t - 3.0) * k / 8.0                         # de 3 mm à t compris (p = t : pleine pénétration, §4.7.1)
        for N, V in ((0.4 * b, 0.0), (-0.4 * b, 0.0), (0.2 * b, 0.1 * b)):
            r7 = verif("C7", {"b": b, "t": t, "penetration": "partielle", "p": p, "deux_faces": False}, {"N": N, "V": V})
            r2 = verif("C2", dict(c2, l=b, tB=t, tA=t, p=p), {"N": N, "Va": V})
            ecarts.append((abs(r7["taux_max"] - r2["taux_max"]), b, t, p, N, V))
            if N > 0 and V == 0 and p < t:
                M = 0.02 * b * b * p / 1e3                    # kN·m : 6·M/(p·b²) = 120 N/mm²
                att = N * 1e3 / (b * p) + 6.0 * N * 1e3 * (t - p) / 2.0 / (b * p * p)
                main += [abs(r7["taux_max"] - att / LIM_P),
                         abs(verif("C7", {"b": b, "t": t, "penetration": "partielle", "p": p, "deux_faces": False}, {"N": N, "M": M})["taux_max"]
                             - (att + 6e6 * M / (p * b * b)) / LIM_P)]
                monotone.append(prec is None or r7["taux_max"] < prec)
                prec = r7["taux_max"]
chk(f"SOUD-01 · C7 et C2 soudés d'une seule face, mêmes b, t, p, N, V : le même taux à 10⁻⁹ ({len(ecarts)} états, p de 3 mm à t, N des deux signes)",
    max(ecarts)[0] <= 1e-9, max(ecarts))
chk(f"SOUD-01 · N/(b·p) + 6·N·e/(b·p²) + 6·M/(p·b²) à la main ({len(main)} états) ; le taux baisse quand p grandit", max(main) <= 1e-9 and all(monotone),
    (max(main), monotone))
rm = verif("C7", C7_1, {"M": 1.0})
r2f = verif("C7", dict(C7_1, deux_faces=True), {"N": 40.0, "V": 10.0, "M": 1.0})
chk("SOUD-01 · M > 0 tend toujours le bord y < 0 (« bas ») ; soudé des deux faces, rien ne change : σ⊥ = N/(2·b·p) + 6M/(2·p·b²) = 43,75 N/mm²",
    max(rm["points"], key=lambda p: p["sigma_perp"])["position"] == "bas" and pres(max(p["sigma_perp"] for p in r2f["points"]), 25.0 + 18.75),
    r2f["taux_texte"])
C1 = cas("C7", C7_1, {"N": 15.0, "V": 20.0, "M": 0.5})
ra, rb = ET.verifier(C1), ET.verifier(PZ.personnaliser(C1))
chk("SOUD-01 · « Personnaliser » reprend la bande : mêmes G, J et quatre lectures à 10⁻⁹ — avant : 19,3 % encore, « Conforme »",
    all(pres(ra["comparaison"][k], rb["comparaison"][k]) for k in ra["comparaison"]) and all(pres(ra["proprietes"][k], rb["proprietes"][k]) for k in ("xG", "yG", "J"))
    and pres(ET.verifier(PZ.personnaliser(cas("C7", C7_1, {"N": 40.0})))["taux_max"], 275.0 / LIM_P), (ra["comparaison"], rb["comparaison"]))
sortie, carte = ecran(cas("C7", C7_1, {"N": 40.0}))
pdf = note_de(cas("C7", C7_1, {"N": 40.0}))
chk("SOUD-01 · l'écran et la note disent « une face » (la phrase), l'excentricité de 3 mm (§4.12) et le repère du joint ; la note l'écrit : "
    "My,G = 0,12 kNm, σ⊥ = 275",
    "partielle p 4 · une face" in sortie["resume"]["phrase"] and "(t − p)/2 = 3 mm" in carte and "§4.12" in carte
    and serre("à (t − p)/2 = 3 mm du métal fondu (EN 1993-1-8 §4.12)") in pdf and "=0,12kNm" in pdf and "=275N/mm²" in pdf, carte[:900])
chk("SOUD-01 · les efforts réduits de l'écran nomment le repère de CE cas : N reste N, V → V_y, M → −M_x (deux faces : N → V_x)",
    S.SM.correspondance_axes("C7", C1["params"]) == [("N", "N", 1), ("V", "V_y", 1), ("M", "M_x", -1)] and S.SM.correspondance_axes("C7")[0] == ("N", "V_x", 1),
    S.SM.correspondance_axes("C7", C1["params"]))


def bande_du_plan(params):
    """La bande de la soudure et les légendes de la vue en plan du kit (« wb » : la soudure)."""
    d = SC.vues(verif("C7", params, {"N": 40.0, "V": 12.0, "M": 1.5}))[0][2]
    svg = SC.svg(d, "x")
    return sorted(set(re.findall(r'class="wb"[^>]*', svg))), sorted(set(re.findall(r"(?:N|V|M) = [^<]*", svg)))


chk("SOUD-01 · le dessin garde ses pièces : la même bande et les mêmes légendes (N, V, M) en plan qu'à deux faces",
    bande_du_plan(C7_1) == bande_du_plan(dict(C7_1, deux_faces=True)) and len(bande_du_plan(C7_1)[1]) == 3, bande_du_plan(C7_1))


def vieux_c7(a=4.0, en="R", autre=None):
    """Un C7 d'une seule face « personnalisé » AVANT la correction, tel qu'une note l'a gardé : une ligne au plan moyen, N en V_x, M en M_z."""
    els = [{"type": "segment", "nom": "pénétration face 1", "x1": 0.0, "y1": -100.0, "x2": 0.0, "y2": 100.0, "a": a, "cote": 1, "retours": True,
            "troncons": {"n": 0, "l": 60.0}, "soudure": "bout", "face": "face 1"}] + ([autre] if autre else [])
    c_ = cas("C8", {"elements": els, "xR": 0.0, "yR": 0.0, "zR": 0.0, "efforts_en": en, "tA": 10.0, "tB": 10.0, "produit_A": "lamine", "produit_B": "lamine",
                    "t_min": 10.0, "gabarit": {"config": "C7", "params": dict(C7_1, nuance_A="S235", nuance_B="S235")}}, {"Vx": 40.0, "Vy": 12.0, "Mz": 0.5})
    e_ = S.nouvel_etat()
    e_["cas"][0] = c_
    return c_, S.normaliser(e_)["cas"][0]


v7, n7 = vieux_c7()
r7a, r7b = ET.verifier(n7), verif("C7", C7_1, {"N": 40.0, "V": 12.0, "M": 0.5})
en_g, p5, plus = vieux_c7(en="G")[1], vieux_c7(a=5.0)[1], vieux_c7(autre=dict(CF.ELEMENT_SEGMENT, nom="cordon 2", x1=30.0, x2=30.0))[1]
e_ = S.nouvel_etat()
e_["cas"][0] = copy.deepcopy(n7)
chk("SOUD-01 · une note enregistrée avant la correction (C7 d'une seule face, déjà « personnalisé », 26,5 % « Conforme ») est relue avec sa bande : le taux du "
    "gabarit à 10⁻⁹, sous la même charge ; relue deux fois : pareil ; un assemblage complété à la main n'est pas touché",
    pres(ET.verifier(v7)["taux_max"], (50.0 + 18.75) / LIM_P) and pres(r7a["taux_max"], r7b["taux_max"]) and r7a["statut"] == ET.NOK and S.normaliser(e_)["cas"][0] == n7
    and pres(ET.verifier(en_g)["taux_max"], r7b["taux_max"]) and pres(ET.verifier(p5)["taux_max"], verif("C7", dict(C7_1, p=5.0), {"N": 40.0, "V": 12.0, "M": 0.5})["taux_max"])
    and plus["params"]["elements"][0]["soudure"] == "bout", (ET.verifier(v7)["taux_max"], r7a["taux_max"], r7b["taux_max"], plus["params"]["elements"][0]))


def face_2(efforts=None, retirer=False, **change):
    """Un C7 des deux faces « personnalisé » dont la face 2 est changée, ou retirée : (statut, taux, réserves du §4.12)."""
    c_ = PZ.personnaliser(cas("C7", dict(C7_1, deux_faces=True), {"N": 40.0}))
    c_["efforts"].update(efforts or {})
    c_["params"]["elements"][1].update(change)
    if retirer:
        del c_["params"]["elements"][1]
    r_ = ET.verifier(c_)
    return r_["statut"], r_["taux_texte"], [x["court"] for x in r_["controles"] if x["cle"].startswith("une_face")]


SEULE = ["bout à bout partiel sans la même pénétration en face : excentricité locale à justifier (§4.12(2))"]
vus = {"retirée": face_2(retirer=True), "éteinte": face_2(actif=False), "plus courte": face_2(y2=0.0), "moins profonde": face_2(a=3.0)}
sans = {"entière": face_2(), "le long": face_2({"Vx": 0.0, "Vy": 40.0}, retirer=True), "comprimée": face_2({"Vx": -40.0})}
chk("SOUD-01 · un C7 des deux faces « personnalisé » dont une face est retirée ou éteinte — avant : 19,3 % « Conforme » sans un mot ; après : le même taux, « à vérifier » "
    "(§4.12(2)) ; la face 2 plus courte ou moins profonde : de même ; les deux faces, ou un effort le long de la soudure : rien",
    vus["retirée"] == vus["éteinte"] == (CT.A_VERIFIER, "19,3 %", SEULE) and all(v[2] == SEULE for v in vus.values()) and not any(v[2] for v in sans.values()), (vus, sans))


# ====================================================================== SOUD-10 — des tronçons sur une pénétration qui traverse
print("\n=== SOUD-10 — pénétration partielle PAR TRONÇONS qui traverse la pièce : refusée, jamais comptée continue ===")
# Recalcul (EN 1993-1-8 §4.7.1) : une pénétration qui traverse vaut la pièce sur la longueur réellement soudée. C2 l 600, t 10,
# p 6 des deux faces (2p = 12 ≥ 10), 3 × 60, N 450 kN : 450e3/(10 × 180) = 250 N/mm² > f_y = 235, 106,4 % — le moteur
# comptait 600 mm, 31,9 %. Une soudure bout à bout ne se pose pas par tronçons (§4.3.4) : refus nommé.
TR3, C2P = {"n": 3, "l": 60.0}, {"l": 600.0, "tB": 10.0, "tA": 12.0, "jonction": "partielle", "p": 6.0, "renfort": 0.0}
REFUS_TR = "ne se pose pas par tronçons (EN 1993-1-8 §4.3.4) : souder en continu, ou réduire p"


def refusee(r_):
    return r_["statut"] == ET.REFUS and r_["taux_max"] is None and REFUS_TR in r_["messages"][-1]


ETATS10 = [("C2 l 600, t 10, p 6, 3 × 60, N 450", "31,9 %", "cordon : p₁ + p₂ = 12 mm ≥ t = 10 mm", cas("C2", dict(C2P, troncons=TR3), {"N": 450.0})),
           ("C5 HEB 200 sans âme, semelles p 7,5, 2 × 60, N 900", "63,8 %", "semelle sup. : p₁ + p₂ = 15 mm ≥ t = 15 mm",
            cas("C5", {"profil": "HEB 200", "ame": False, "jonction_semelles": "partielle", "p_f": 7.5, "troncons_semelles": {"n": 2, "l": 60.0}}, {"N": 900.0})),
           ("C5 par défaut, âme p 4 (t_w 5,6), 2 × 40, N 200", "32,8 %", "âme : p₁ + p₂ = 8 mm ≥ t = 5,6 mm",
            cas("C5", {"jonction_ame": "partielle", "troncons_ame": {"n": 2, "l": 40.0}}, {"N": 200.0})),
           ("C3 h 400, t 10, p 6, 3 × 60, V 150", "45,3 %", "cordon : p₁ + p₂ = 12 mm ≥ t = 10 mm",
            cas("C3", {"h": 400.0, "jonction": "partielle", "p": 6.0, "troncons": TR3}, {"V": 150.0})),
           ("C6 CHS 168,3 × 5, p 5, 3 × 40, N 150", "24,9 %", "pourtour : p = t = 5 mm",
            cas("C6", {"profil": "CHS 168.3x5", "jonction": "partielle", "p": 5.0, "troncons": {"n": 3, "l": 40.0}}, {"N": 150.0}))]
for nom, avant, quoi, c in ETATS10:
    r = ET.verifier(c)
    try:
        PZ.personnaliser(c)
        perso = "accepté"
    except ValueError as x:
        perso = str(x)
    chk(f"SOUD-10 · {nom} — avant : {avant}, la longueur entière comptée ; après : refus nommé « {quoi} … », « Personnaliser » aussi",
        refusee(r) and quoi in r["messages"][-1] and quoi in perso and REFUS_TR in perso, (r["statut"], r["messages"], perso))
# la relation générale : la longueur comptée ne dépasse jamais n × l par face soudée, ou le cas est refusé
grille, traverse, faux = 0, 0, []
for n in (2, 3):
    tr_ = {"n": n, "l": 60.0}
    for k in range(15):
        p = 3.0 + 0.5 * k                                      # 3 à 10 mm
        for nom, c, t, deux, faces in (
                ("C2 deux faces", cas("C2", dict(C2P, p=p, troncons=tr_), {"N": 100.0}), 10.0, True, 2 * n),
                ("C2 une face", cas("C2", dict(C2P, p=p, troncons=tr_, deux_cordons=False), {"Va": 50.0}), 10.0, False, n),
                ("C3 deux faces", cas("C3", {"h": 400.0, "jonction": "partielle", "p": p, "troncons": tr_}, {"V": 50.0}), 10.0, True, 2 * n),
                ("C5 semelles", cas("C5", {"profil": "HEM 300", "ame": False, "jonction_semelles": "partielle", "p_f": 2.0 * p, "troncons_semelles": tr_},
                                    {"N": 100.0}), 39.0, True, 2 * n + 4),       # (la face intérieure : un tronçon par demi-semelle)
                ("C5 âme", cas("C5", {"profil": "HEB 300", "jonction_ame": "partielle", "p_w": p, "troncons_ame": tr_, "jonction_semelles": "pleine"},
                               {"N": 100.0}), 11.0, True, 2 * n),
                ("C6", cas("C6", {"profil": "CHS 168.3x10", "jonction": "partielle", "p": p, "troncons": tr_}, {"N": 100.0}), 10.0, False, n)):
            pp = 2.0 * p if nom == "C5 semelles" else p
            trav = 2.0 * pp >= t if deux else pp >= t
            for c_ in (c, None):
                if c_ is None:
                    if trav:
                        continue
                    c_ = PZ.personnaliser(c)
                r = ET.verifier(c_)
                L = sum(ch["l_eff"] for ch in r["chaines"] if nom != "C5 âme" or ch["nom"].startswith("âme"))
                grille += 1
                traverse += trav
                if refusee(r) != trav or (not trav and r["chaines"] and L > faces * 60.0 + 1e-9):
                    faux.append((nom, n, p, c_["config"], r["statut"], L))
chk(f"SOUD-10 · C2, C3, C5 (semelles, âme), C6 et leurs cas personnalisés, p de part et d'autre de t/2 ({grille} états, {traverse} traversants) : "
    "refusé si et seulement si la pénétration traverse ; sinon la longueur comptée ne dépasse jamais n × l par face", not faux and traverse > 50, faux[:4])
r0, rp = ET.verifier(cas("C2", dict(C2P, l=200.0), {"N": 40.0, "M": 1.0})), ET.verifier(cas("C2", dict(C2P, jonction="pleine", troncons=TR3), {"N": 450.0}))
chk("SOUD-10 · rien d'autre ne bouge : p 6 en continu reste une pleine pénétration (136,2 %) ; « pleine » n'a pas de tronçons (son champ n'est pas montré)",
    r0["taux_texte"] == "136,2 %" and r0["pleine"] and rp["taux_texte"] == "31,9 %" and [ch["l_eff"] for ch in rp["chaines"]] == [600.0], (r0["taux_texte"], rp["taux_texte"]))
c10 = cas("C2", dict(C2P, p=4.0, troncons={"n": 2, "l": 60.0}), {"N": 50.0})
info = S._info_role(c10, ET.verifier(c10), "gorge-p")
cand = {x["valeur"]: x for x in S.candidats_gorge(c10, info)}
_, carte = ecran(ETATS10[0][3])
chk("SOUD-10 · le sélecteur de pénétration ne propose plus ce que le refus écarte (p ≥ t/2 = 5 mm par tronçons) ; la carte dit pourquoi, et la note",
    all((x["taux"] is None and not x["tient"]) == (v < 3.0 or v >= 5.0) for v, x in cand.items()) and cand[4.0]["tient"]
    and "Calcul impossible" in carte and "ne se pose pas par tronçons" in carte and serre("ne se pose pas par tronçons") in note_de(ETATS10[0][3]),
    ({v: x["taux"] for v, x in cand.items()}, carte[:500]))


# ====================================================================== SOUD-08 — la soudure du garde-corps
print("\n=== SOUD-08 — garde-corps : une pénétration partielle ou pleine vaut son métal, plus un cordon d'angle posé sur la face ===")
# Recalcul (EN 1993-1-8 §4.7.1, §4.7.2), une section debout sur sa platine, M = P·L au pied :
# - partielle, p : le métal fondu est l'anneau [face − p ; face]. Rond Ø30, p 5 : W = π·(15⁴ − 10⁴)/(4·15) = 2127 mm³ ; travées de
#   700, q_h 0,5·1,5 = 0,75 kN/m, H 1,10 m : M = 0,5775 kN·m, σ⊥ = 271,5 N/mm², 271,5/259,2 = 104,7 %. Plat 80 × 20 d'angle, p 5 :
#   W₁ = (20·80³ − 10·70³)/(6·80) = 14 188 mm³, W₂ = (80·20³ − 70·10³)/(6·20) = 4 750 mm³ ; M₁ = M₂ = 0,495 kN·m : 139,1 N/mm², 53,7 % ;
# - pleine : la soudure vaut la section du montant, √(σ² + 3τ²)/f_y. Rond Ø30 : σ = 217,9 N/mm², f_y 225 (16 < t ≤ 40 mm) : 96,8 %.
TUBE = {"famille": "TUBE", "dims": {"d": 48.3, "t": 3.2}}


def garde_corps(sec, jon, p="5", a="4", typ="soudee", forme="droit", L="2100", smax="700", H="1100", qh=None, fleche=None, mode="eurocode", troncons=None):
    """(l'état saisi à l'écran, le résultat) d'un garde-corps : section du montant, jonction, fixation."""
    e = GW.nouvel_etat()
    suite = [(("geometrie", "forme"), forme), (("geometrie", "H"), H), (("methode", "mode"), mode), (("fixation", "type"), typ)]
    suite += [(("geometrie", "troncons", i, k), v) for i in "01" for k, v in (("L", L), ("s_max", smax))]
    suite += [(("fixation", "soudure", "a"), a), (("fixation", "soudure", "jonction"), "partielle"), (("fixation", "soudure", "p"), p),
              (("fixation", "soudure", "renfort"), "0"), (("fixation", "soudure", "jonction"), jon)]
    suite += [(("charges", "qh"), qh)] if qh else []
    suite += [(("methode", "fleche_mode"), "mm"), (("methode", "fleche_val"), fleche)] if fleche else []
    for ch, v in suite:
        GW.modifier(e, list(ch), v)
    if isinstance(sec, str):
        GW.choisir_section(e, "montant", sec)
    else:
        GE.appliquer_section(e["cas"][0], BI.section(sec), "montant")
    if troncons:
        e["cas"][0]["fixation"]["soudure"]["troncons"] = troncons
    # (réunion du garde-corps, 24/12/2026) la charge ponctuelle en tête, posée à part et trop faible pour gouverner : sans elle, l'état
    # dit aussi « charge ponctuelle non prise » (CORN-05), et ces contrôles ne verraient plus ce que la SOUDURE lui fait
    e["cas"][0]["charges"]["Q"], e["cas"][0]["methode"]["comb"] = 0.01, "max"
    return e, GE.verifier(e["cas"][0])


def soudure(r_):
    return (r_["fixation"] or {}).get("soudure") or {}


ETATS08 = [("Rond Ø30, travées de 700, p 5", "64,0 %", 1.0474, ("Rond Ø30", "partielle"), {}),
           ("Rond Ø30, travées de 300, p 6", "22,8 %", 0.41386, ("Rond Ø30", "partielle"), {"p": "6", "L": "2100", "smax": "300"}),
           ("Rond Ø30, « pleine »", "10,7 %", 0.96831, ("Rond Ø30", "pleine"), {}),
           ("Plat 80x20 d'angle (L 2400 + 2400, travées de 1200, q_h 1), p 5", "42,4 %", 0.53665, ("Plat 80x20", "partielle"),
            {"forme": "L", "L": "2400", "smax": "1200", "qh": "1"}),
           ("Plat 60x12 d'angle, « pleine » (M₂ compté)", "34,1 %", 1.02394, ("Plat 60x12", "pleine"), {"forme": "L"}),
           ("tube 48,3 × 3,2 saisi par ses dimensions, travées de 1000, p 3", "58,6 %", 0.69881, (TUBE, "partielle"), {"p": "3", "L": "3000", "smax": "1000"})]
for nom, avant, attendu, (sec, jon), kw in ETATS08:
    s08 = soudure(garde_corps(sec, jon, **kw)[1])
    chk(f"SOUD-08 · {nom} — avant : {avant} ; après : {100 * attendu:.1f} %".replace(".", ","), pres(s08.get("taux"), attendu, 2e-4), s08.get("taux"))
# le verdict d'ensemble que l'erreur inversait : la flèche saisie en millimètres ne gouverne plus
for sec, sm, avant, attendu in (("Plat 60x15", "1000", "95,3 %", 1.0837), ("Plat 70x15", "1200", "96,9 %", 1.0859)):
    e8, r8 = garde_corps(sec, "partielle", "3", forme="L", L=str(2 * int(sm)), smax=sm, H="1000", fleche="25")
    chk(f"SOUD-08 · {sec}, L de travées {sm}, H 1000, p 3, flèche 25 mm — avant : ensemble {avant} « Conforme, attention » ; après : la soudure gouverne, "
        f"{100 * attendu:.1f} %, non conforme".replace(".", ","), pres(r8["taux_max"], attendu, 2e-4) and r8["statut"] == "nok" and r8["gouvernant"]["cle"] == "soudure"
        and GW.resultat(e8)["resume"]["statut"] == "Non conforme", (r8["taux_max"], r8["statut"], r8["gouvernant"]))


def metal(sec, p):
    """(A, W₁ dans le sens de h, W₂ dans le sens de b) du métal [face − p ; face] d'une section, à la main (p la demi-épaisseur :
    toute la section pleine)."""
    if sec["forme"] in ("plein_rond", "creux_rond"):
        R = sec["d"] / 2.0
        q = R - p
        W = math.pi / 4.0 * (R ** 4 - q ** 4) / R
        return math.pi * (R * R - q * q), W, W
    h, b = sec["h"], sec["b"]
    hi, bi = h - 2.0 * p, b - 2.0 * p
    return b * h - bi * hi, (b * h ** 3 - bi * hi ** 3) / (6.0 * h), (h * b ** 3 - hi * bi ** 3) / (6.0 * b)


def taux_main(sec, p, N, P1, P2, L, pleine, els, tp=10.0):
    """Le taux à la main : σ = N/A ± (M₁/W₁ + M₂/W₂) (un rond : la résultante), τ = √(P₁² + P₂²)/A."""
    A, W1, W2 = metal(sec, p)
    rond = sec["forme"] in ("plein_rond", "creux_rond")
    sM = 1e3 * L * (math.hypot(P1, P2) / W1 if rond else P1 / W1 + P2 / W2)
    tau = 1e3 * math.hypot(P1, P2) / A
    out = 0.0
    for sg in (1.0, -1.0):
        s = 1e3 * N / A + sg * sM
        if pleine:                                               # f_y (S235) de la plus épaisse des deux pièces ; en service, f_y/1,5
            fy = 235.0 if max(BI.epaisseur(sec)[0], tp) <= 16.0 else 225.0
            out = max(out, math.sqrt(s * s + 3.0 * tau * tau) / (fy / 1.5 if els else fy))
        elif els:                                                # k = 100 kg/(mm·cm) : 98,1 N/mm²
            out = max(out, math.hypot(s, tau) / 98.1)
        else:
            out = max(out, math.sqrt(s * s + 3.0 * tau * tau) / LIM_C, s / LIM_P)
    return out


ELS08, EC08 = ME.methode_defaut(), dict(ME.methode_defaut(), mode="eurocode")
SECS08 = [BI.section({"nom": f"Rond Ø{d}"}) for d in BI.RONDS_STOCK] + [BI.section({"nom": f"Plat {h}x{b}"}) for h, b in BI.PLATS_STOCK]
SECS08 += [BI.section({"famille": "TUBE", "dims": {"d": d, "t": t}}) for d, t in ((33.7, 3.2), (48.3, 5.0), (60.3, 4.0))]
SECS08 += [BI.section({"famille": "CAISSON", "dims": {"h": h, "b": b, "t": t}}) for h, b, t in ((60, 40, 4), (50, 50, 5), (80, 40, 6), (40, 80, 3.5))]
ecarts, n_, refus_ = [], 0, []
for sec in SECS08:
    t, plein = BI.epaisseur(sec)[0], not BI.est_creux(sec)
    lim = t / 2.0 if plein else t                                 # la pénétration qui traverse : t/2 par face, ou la paroi
    for p in sorted({3.0, 0.6 * lim, 0.95 * lim, lim, t}):
        for jon in ("partielle",) + (("pleine",) if p == t else ()):
            for N, P1, P2 in ((0.0, 0.3, 0.2), (0.8, 0.2, 0.3), (-0.8, 0.3, 0.05)):
                for m_ in (EC08, ELS08):
                    res8 = FX.verifier_soudure(FX.cas_soudure(sec, N, P1, P2, 900.0, {"jonction": jon, "p": p, "renfort": 0.0}, 10.0, m_, "S235"))
                    trav = jon == "pleine" or p >= lim - 1e-9
                    if p > t + 1e-9 or (not trav and p < 3.0 - 1e-9):
                        refus_.append(res8["taux"] is None)          # plus que la pièce, ou une gorge sous 3 mm
                        continue
                    n_ += 1
                    att = taux_main(sec, lim if trav else p, N, P1, P2, 900.0, trav, m_ is ELS08)
                    ecarts.append((abs((res8["taux"] or 0.0) / att - 1.0), sec["nom"], jon, p, N, m_["mode"], res8["taux"], att))
chk(f"SOUD-08 · toutes les sections pleines du stock, des tubes et des caissons hors catalogue, p de 3 mm à t, trois torseurs, deux méthodes ({n_} soudures) : "
    f"le taux est M/W de l'anneau (ou de la section) à 10⁻⁵ ; {len(refus_)} refus attendus", max(ecarts)[0] < 1e-5 and all(refus_) and n_ > 1000, max(ecarts))
# la platine latérale : deux bandes de p mm (ou les deux parois, ou toute la largeur) sur la hauteur l de la platine
faux = []
for nom in ("CHS 48.3x3.2", "SHS 50x50x4", "Plat 50x10", "Rond Ø30"):
    sec = BI.section({"nom": nom})
    t, plein = BI.epaisseur(sec)[0], not BI.est_creux(sec)
    b = FX.largeur_contact(sec)
    for jon, larg in (("partielle", 2.0 * 3.0), ("pleine", b if plein else 2.0 * t)):
        for P, Nv in ((1.5, 0.0), (0.6, 2.0)):
            res8 = FX.verifier_soudure(FX.cas_soudure_laterale(sec, P, 0.0, Nv, 1175.0, {"jonction": jon, "p": 3.0, "renfort": 0.0}, 150.0, 10.0, EC08, "S235"))
            A, W = larg * 150.0, larg * 150.0 ** 2 / 6.0
            s, tau = 1e3 * P / A + 1e3 * P * 1175.0 / W, 1e3 * Nv / A
            s2 = 1e3 * P / A - 1e3 * P * 1175.0 / W
            fy = 235.0 if max(t, 10.0) <= 16.0 else 225.0
            att = (max(math.sqrt(x * x + 3.0 * tau * tau) for x in (s, s2)) / fy if jon == "pleine" else
                   max(s / LIM_P, max(math.sqrt(x * x + 3.0 * tau * tau) for x in (s, s2)) / LIM_C))
            if not pres(res8["taux"], att, 1e-9):
                faux.append((nom, jon, P, Nv, res8["taux"], att))
chk("SOUD-08 · platine latérale : deux bandes de 3 mm, les deux parois ou toute la largeur sur l = 150 mm, M = P·y_P — le même taux qu'à la main à 10⁻⁹", not faux, faux[:3])
# un tube, qu'il soit pris au catalogue (C6) ou saisi par ses dimensions (cordons libres) : la même soudure, le même refus
faux = []
for jon, p in (("partielle", "3"), ("partielle", "3.2"), ("pleine", "3")):
    for mode in ("eurocode", "els"):
        x, y = (soudure(garde_corps(s_, jon, p, mode=mode)[1]) for s_ in ("CHS 48.3x3.2", TUBE))
        if not pres(x["taux"], y["taux"]) or x["cas"]["config"] != "C6" or y["cas"]["config"] != "C8":
            faux.append((jon, p, mode, x["taux"], y["taux"]))
e8, r8 = garde_corps(TUBE, "partielle", "6")
rc = garde_corps("CHS 48.3x3.2", "partielle", "6")[1]
MSG8 = "Refus : soudure — pourtour : pénétration p = 6 mm plus grande que l'épaisseur t = 3,2 mm de la pièce"
# (25/12/2026 — la suite SUIT l'écran refait du garde-corps, charte E19) un refus se lit sous le verdict : le MOT « Calcul
# impossible », puis le motif du moteur mot pour mot, sans son en-tête « Refus : » (le mot du verdict le dit déjà)
carte8 = texte(GW.resultat(e8)["resultat"])
chk("SOUD-08 · le même tube au catalogue (C6) ou saisi par ses dimensions : le même taux à 10⁻⁹ ; p 6 dans une paroi de 3,2 — avant : 29,3 % ; après : le "
    "refus du gabarit, mot pour mot, et le garde-corps refusé (« Calcul impossible », le motif sous le verdict)",
    not faux and r8["statut"] == GE.REFUS and r8["messages"][0].startswith(MSG8) and r8["messages"][0] == rc["messages"][0]
    and carte8.startswith(" G1 Calcul impossible ") and "S" + MSG8.removeprefix("Refus : s") in carte8 and "Refus :" not in carte8,
    (faux, r8["statut"], r8["messages"][:2], rc["messages"][:1], carte8[:260]))
rl = garde_corps("CHS 48.3x3.2", "partielle", "6", typ="laterale")[1]
rt = [garde_corps("Rond Ø30", j_, p_, troncons={"n": 3, "l": 20.0})[1] for j_, p_ in (("partielle", "15"), ("pleine", "5"))]
chk("SOUD-08 · platine latérale, p 6 dans la paroi de 3,2 : refusé aussi ; des tronçons sur une pénétration qui traverse (Ø30, p 15) : refusés ; « pleine » "
    "n'a pas de tronçons", rl["statut"] == GE.REFUS and "p = 6 mm plus grande" in rl["messages"][0] and rt[0]["statut"] == GE.REFUS and REFUS_TR in rt[0]["messages"][0]
    and pres(soudure(rt[1])["taux"], 0.96831, 2e-4), (rl["messages"][:1], rt[0]["messages"][:1], soudure(rt[1]).get("taux")))
# rien d'autre ne bouge : le cordon d'angle
faux = []
for sec, forme, typ, att in (("Rond Ø30", "droit", "soudee", 0.79959), ("Plat 60x12", "L", "soudee", 0.62911), ("CHS 48.3x3.2", "droit", "soudee", 0.30772),
                             ("Plat 60x12", "droit", "soudee", 0.47257), ("Rond Ø30", "droit", "laterale", 0.09579)):
    t_ = soudure(garde_corps(sec, "angle", typ=typ, forme=forme)[1])["taux"]
    if not pres(t_, att, 2e-4):
        faux.append((sec, forme, typ, t_, att))
chk("SOUD-08 · le cordon d'angle a 4 ne change pas : Rond Ø30 80,0 %, Plat 60x12 d'angle 62,9 %, CHS 48,3 × 3,2 30,8 %, Plat 60x12 droit 47,3 %, latérale 9,6 %", not faux, faux)


def pied(r_):
    """L'étiquette de la soudure sur la coupe de la fixation, et (la ligne « m » de la platine refaite, la valeur écrite)."""
    svg = next(v[2] for v in GS.vues(r_) if v[0] == "pied").svg()
    etiq = [re.sub(r"<[^>]+>", "", x) for x in re.findall(r"<text[^>]*>(.*?)</text>", svg, flags=re.S)]
    m = next(x for x in GF.platine(r_)["subs"] if x.nom == "m")
    return [x for x in etiq if re.fullmatch(r"[as] [0-9,]+", x)], (GF.verifier(m)[1], m.res)


ra, rp8 = garde_corps("Rond Ø30", "angle", a="6", typ="platine")[1], garde_corps("Rond Ø30", "partielle", typ="platine")[1]
(ea, (ma, za)), (ep, (mp_, zp)) = pied(ra), pied(rp8)
chk("SOUD-08 · la coupe sur la fixation écrit la soudure choisie (Rond Ø30, a 6 ou p 5) — avant : « a 4 » dans tous les cas ; la ligne « m » se refait à la main "
    "(e_x/2 − h_p/2 − 0,8·a·√2 = 28,2 mm avec a 6, 35 mm sans cordon d'angle)", ea == ["a 6"] and ep == ["s 5"] and pres(za, 35.0 - 4.8 * math.sqrt(2.0))
    and pres(zp, 35.0) and pres(ma, za, 1e-3) and pres(mp_, zp, 1e-3), (ea, ep, ma, za, mp_, zp))
with pymupdf.open(stream=GN.generer_note(garde_corps("Rond Ø30", "partielle")[0]), filetype="pdf") as d8:
    pdf = serre("".join(p_.get_text() for p_ in d8))
with pymupdf.open(stream=GN.generer_note(garde_corps("Rond Ø30", "pleine")[0]), filetype="pdf") as d8:
    pdf2 = serre("".join(p_.get_text() for p_ in d8))
chk("SOUD-08 · la note l'écrit et se refait : A_w = π·(15² − 10²) = 393 mm², σ⊥ = 271,5, 104,7 % ; en pleine pénétration A_w = π·15² = 707 mm² (deux termes, "
    "le centre n'a pas de longueur), 217,9/225 = 96,8 %", all(x in pdf for x in ("=393mm²", "271,5N/mm²", "104,7%")) and all(x in pdf2 for x in ("=707mm²", "217,9/225", "96,8%"))
    and "×0=707" not in pdf2, (pdf[1500:2300], pdf2[1500:2300]))


# ====================================================================== SOUD-14 — C1 à deux frontaux : le signe du « bout de A »
print("\n=== SOUD-14 — recouvrement à deux frontaux : le cordon « bout de A » est tendu comme celui du bout de B ===")
# Recalcul (EN 1993-1-8 fig. 4.5) : b 100, a 5, l_eff = 90 mm, L 120, N +100 kN : f_x = 100e3/(2 × 90) = 555,6 N/mm. B s'en va vers +x, A vers
# −x : chaque gorge est tendue, σ⊥ = f_x/(√2·a) = +78,6 N/mm² au bout de B (x = 0) COMME au bout de A (x = L, sous B, normale (x + z)/√2).
# « Personnaliser », puis M_y : f_z = M_y/(L·l) au bout de B, −f_z au bout de A ; au bout de A σ⊥ = (f_x − f_z)/(√2·a) et
# |τ⊥| = (f_x + f_z)/(√2·a). M_y 4 kN·m : f_z = 370,4 ; σ⊥ 26,2, τ⊥ 131,0 : √(26,2² + 3 × 131,0²)/360 = 63,4 % (le moteur échangeait les
# deux au bout de A : 50,5 % pour l'ensemble).
C1F = {"b": 100.0, "L_rec": 120.0, "tA": 10.0, "tB": 10.0, "a": 5.0, "frontaux": 2, "lateraux": False}


def sigma_tau(r_, nom):
    p_ = next(x for x in r_["points"] if nom in x["cordon"] and x["position"] == "milieu")
    return p_["sigma_perp"], p_["tau_perp"]


def frontaux_main(Vx, My, a=5.0, l=90.0, L=120.0):
    fx, fz, out = 1e3 * Vx / (2.0 * l), 1e6 * My / (L * l), 0.0
    for z in (fz, -fz):                                          # le bout de B, puis le bout de A : la même normale (x + z)/√2
        s, tau = (fx + z) / (math.sqrt(2.0) * a), (z - fx) / (math.sqrt(2.0) * a)
        out = max(out, math.sqrt(s * s + 3.0 * tau * tau) / LIM_C, s / LIM_P)
    return out


r14 = [verif("C1", C1F, {"N": N}) for N in (100.0, -100.0)]
v14 = 100e3 / 180.0 / (5.0 * math.sqrt(2.0))
chk("SOUD-14 · C1 b 100, a 5, deux frontaux, N ±100 — avant : bout de B +78,6 et bout de A −78,6 N/mm² ; après : +78,6 sur les deux en traction, −78,6 en "
    "compression ; le taux ne change pas (43,6 %)", all(pres(sigma_tau(r_, n)[0], sg * v14) and pres(abs(sigma_tau(r_, n)[1]), v14)
                                                       for r_, sg in zip(r14, (1.0, -1.0)) for n in ("bout de B", "bout de A"))
    and [r_["taux_texte"] for r_ in r14] == ["43,6 %", "43,6 %"], [(sigma_tau(r_, "bout de A"), r_["taux_texte"]) for r_ in r14])
lus = [verif("C1", dict(C1F, lateraux=True), {"N": 100.0, "V": V})["taux_texte"] for V in (0.0, 40.0)] + [verif("C1", {}, {"N": 100.0})["taux_texte"]]
chk("SOUD-14 · en C1, aucun taux ne change : quatre cordons 24,1 %, avec V 40 25,3 %, le défaut 31,0 %", lus == ["24,1 %", "25,3 %", "31,0 %"], lus)


def libre14(effs, lateraux=False, b=100.0, L=120.0, a=5.0):
    """Le recouvrement à deux frontaux « personnalisé » (N 100), sous les six composantes ``effs`` au milieu du recouvrement."""
    c_ = PZ.personnaliser(cas("C1", dict(C1F, b=b, L_rec=L, a=a, tA=20.0, tB=20.0, lateraux=lateraux), {"N": 100.0}))
    c_["efforts"].update({k: 0.0 for k in c_["efforts"]})
    c_["efforts"].update(effs)
    return c_


lus = [ET.verifier(libre14({"Vx": 100.0, "My": M}))["taux_max"] for M in (2.0, 4.0, 6.0, 8.0, -4.0)]
chk("SOUD-14 · « Personnaliser », puis M_y 2, 4, 6, 8 — avant : 40,4, 50,5, 60,6, 70,7 % ; après : 52,5, 63,4, 75,6, 88,5 %, la statique des deux gorges à la main",
    all(pres(x, frontaux_main(100.0, M)) for x, M in zip(lus, (2.0, 4.0, 6.0, 8.0, -4.0))) and [f"{100 * x:.1f}" for x in lus[:4]] == ["52.5", "63.4", "75.6", "88.5"], lus)
# la relation générale : le joint RETOURNÉ (A et B échangés, un demi-tour autour de y : x → L − x, z → −z) est le même joint
random.seed(14)
ecarts = []
for _ in range(200):
    e_ = {"Vx": random.uniform(-150, 150), "Vy": random.uniform(-50, 50), "N": random.uniform(-100, 100), "Mx": random.uniform(-3, 3),
          "My": random.uniform(-6, 6), "Mz": random.uniform(-3, 3)}
    kw = {"b": random.choice((100.0, 150.0)), "L": random.choice((120.0, 200.0)), "a": random.choice((4.0, 6.0))}
    t1 = ET.verifier(libre14(e_, **kw))["taux_max"]
    t2 = ET.verifier(libre14(dict(e_, Vy=-e_["Vy"], My=-e_["My"]), **kw))["taux_max"]
    ecarts.append((abs(t1 / t2 - 1.0), kw, e_, t1, t2))
    if _ % 2:                                                    # avec les latéraux : chaque point des deux frontaux, depuis sa force f
        for p_ in ET.verifier(libre14(e_, lateraux=True, **kw))["points"]:
            if "frontal" in p_["cordon"]:
                fx, fy, fz = p_["f_vec"]
                s, tau, tl = (fx + fz) / (math.sqrt(2.0) * p_["a"]), (fz - fx) / (math.sqrt(2.0) * p_["a"]), fy / p_["a"]
                ecarts.append((abs(p_["taux_directionnelle"] - max(math.sqrt(s * s + 3.0 * (tau * tau + tl * tl)) / LIM_C, s / LIM_P)), kw, e_, p_["cordon"], s))
chk(f"SOUD-14 · six composantes au hasard : le joint retourné (A et B échangés) a le même taux (200 tirages), et chaque point des deux frontaux a "
    f"σ⊥ = (f_x + f_z)/(√2·a) ({len(ecarts) - 200} points) — avant : jusqu'à −39 %", max(ecarts, key=lambda x: x[0])[0] < 1e-9, max(ecarts, key=lambda x: x[0]))
# le dessin garde la bande dehors (x > L), dans le gabarit, dans les cordons libres, et après la relecture de l'écran
c14 = libre14({"Vx": 100.0})
e14 = S.nouvel_etat()
e14["cas"][0] = copy.deepcopy(c14)
relu = S.normaliser(e14)["cas"][0]
cotes = []
for c_ in (cas("C1", C1F, {"N": 100.0}), c14, relu):
    row = next(x for x in ET.verifier(c_)["cordons"] if "bout de A" in x["nom"])
    cotes.append((row["u_A"][0], min(x for x, _ in SN.bande(SN.geo_depose(row), SN._cote_de(row), 7.0)[2:]) > 120.0))
chk("SOUD-14 · la bande du « bout de A » se dessine toujours à x > L : gabarit, cordons libres, note relue par l'écran", cotes == [(1.0, True)] * 3, cotes)
vieux = copy.deepcopy(c14)
for el in vieux["params"]["elements"]:
    if el["nom"] == "frontal (bout de A)":
        el.update({"cote": 1})
        del el["dessous"]
vieux["efforts"]["My"] = 4.0
e14["cas"][0] = vieux
chk("SOUD-14 · une note enregistrée avant la correction (C1 personnalisé, côté +1) est relue au bon côté : M_y 4 rend 63,4 %",
    pres(ET.verifier(S.normaliser(e14)["cas"][0])["taux_max"], frontaux_main(100.0, 4.0)), ET.verifier(S.normaliser(e14)["cas"][0])["taux_max"])


# ====================================================================== SOUD-07 — une pénétration partielle par tronçons se dit
print("\n=== SOUD-07 — pénétration partielle par tronçons : déclarée partout, « à vérifier » en nommant le §4.3.4 ===")
# EN 1993-1-8 §4.3.4 : pas de soudures bout à bout discontinues ; §4.3.2.2 : un tronçon à chaque bout de la pièce, l'espacement de la
# fig. 4.1, l'ambiance. C5 HEB 300, semelles p 6 (t_f 19), 3 × 60 sur b 300 : espacement (300 − 180)/2 = 60 mm.


def tr(n, l=60.0):
    return {"n": n, "l": l}


C5P = {"jonction_semelles": "partielle", "p_f": 6.0}
PARTIELLES = [("C5 semelles", lambda n: cas("C5", dict(C5P, profil="HEB 300", troncons_semelles=tr(n)), {"N": 100.0, "My": 20.0})),
              ("C5 semelles, extérieur seul", lambda n: cas("C5", dict(C5P, profil="HEB 300", semelles="extérieur", troncons_semelles=tr(n)), {"N": -100.0})),
              ("C5 âme", lambda n: cas("C5", {"profil": "HEB 300", "jonction_ame": "partielle", "p_w": 3.0, "troncons_ame": tr(n)}, {"N": 100.0})),
              ("C2", lambda n: cas("C2", {"l": 300.0, "tA": 20.0, "tB": 19.0, "jonction": "partielle", "p": 6.0, "troncons": tr(n)}, {"N": 100.0, "M": 0.0})),
              ("C3", lambda n: cas("C3", {"h": 300.0, "t": 19.0, "jonction": "partielle", "p": 6.0, "troncons": tr(n)}, {"V": 60.0})),
              ("C6", lambda n: cas("C6", {"profil": "CHS 168.3x10", "jonction": "partielle", "p": 5.0, "troncons": tr(n)}, {"N": 0.2}))]
faux = []
for nom, faire in PARTIELLES:
    for n in (1, 2, 3):
        c0 = faire(n)
        # (« C5 semelles » des deux faces, « personnalisé » : la face intérieure, un tronçon par demi-semelle, devient quatre cordons libres d'un seul
        #  tronçon, « non conforme » — en cordon d'angle aussi, avant cet audit ; non repris ici)
        for c_ in (c0,) if nom == "C5 semelles" else (c0, PZ.personnaliser(c0)):
            r = ET.verifier(c_)
            cles = [x["cle"].split(":")[0] for x in r["controles"]]
            ouvert = nom != "C6"
            attendu = {"bout_a_bout", "ambiance"} | ({"bouts"} if n == 1 and ouvert else {"secteur"} if n == 1 else {"espacement"})
            if not attendu <= set(cles) or r["statut"] != (CT.NON_CONFORME if n == 1 and ouvert else CT.A_VERIFIER) \
                    or not any("§4.3.4" in x["texte"] for x in r["controles"]):
                faux.append((nom, n, c_["config"], r["statut"], cles))
chk("SOUD-07 · C2, C3, C5 (semelles, âme), C6, et « personnalisés » : bout à bout discontinu (§4.3.4), ambiance, espacement ou bouts ; un seul tronçon sur un "
    "chemin ouvert : non conforme — avant : C5 muet, « Conforme », et le §4.3.4 cité nulle part (33 états)", not faux, faux[:3])
r7 = [ET.verifier(c_) for c_ in (PARTIELLES[0][1](3), cas("C5", dict(C5P, profil="HEB 400", troncons_semelles=tr(2)), {"N": 100.0}),
                                 cas("C5", dict(C5P, profil="HEB 400", troncons_semelles=tr(1)), {"N": 100.0}))]
chk("SOUD-07 · les états du constat : HEB 300, 3 × 60 26,6 % « à vérifier » ; HEB 400, 2 × 60 8,4 % « à vérifier », 1 × 60 9,6 % « non conforme » — avant : trois "
    "« Conforme » ; les taux ne changent pas", [(x["taux_texte"], x["statut"]) for x in r7] == [("26,6 %", CT.A_VERIFIER), ("8,4 %", CT.A_VERIFIER), ("9,6 %", CT.NON_CONFORME)],
    [(x["taux_texte"], x["statut"]) for x in r7])
ra = ET.verifier(cas("C5", {"profil": "HEB 300", "troncons_semelles": tr(3)}, {"N": 100.0}))
rc = ET.verifier(cas("C5", dict(C5P, profil="HEB 300"), {"N": 100.0}))
chk("SOUD-07 · rien pour un cordon d'angle par tronçons, ni pour une partielle continue", not any("bout_a_bout" in x["cle"] for r_ in (ra, rc) for x in r_["controles"])
    and rc["statut"] == ET.OK, (reserves(ra), reserves(rc)))
_, carte = ecran(PARTIELLES[0][1](3))
pdf = note_de(PARTIELLES[0][1](3))
chk("SOUD-07 · la réserve se lit sur la carte et dans la note", "bout à bout discontinue" in carte and "§4.3.4" in carte and serre("semelles : soudure bout à bout discontinue, écartée "
    "par le §4.3.4") in pdf, carte[:600])


# ====================================================================== SOUD-12 — l'épaisseur de la fig. 4.1
print("\n=== SOUD-12 — l'espacement des tronçons se compare à la plus mince des DEUX pièces assemblées ===")
# Fig. 4.1 : min(200 ; 12·t) et min(200 ; 16·t). HEB 300 (t_f 19) sur une platine de 6, 2 × 100 sur b 300 : t = 6, 72 et 96 mm, espacement 100.


def limites_ecrites(r_, quoi):
    """(état, 12 t, 16 t, t) du contrôle d'espacement de la soudure ``quoi``, lus dans son texte."""
    x = next(c_ for c_ in r_["controles"] if c_["cle"] == f"espacement:{quoi}")
    m = re.search(r"12 t = ([0-9,]+).*?16 t = ([0-9,]+).*?pour t = ([0-9,]+)", x["texte"])
    return (x["etat"],) + tuple(float(v.replace(",", ".")) for v in m.groups())


r12 = ET.verifier(cas("C5", {"profil": "HEB 300", "tp": 6.0, "ame": False, "troncons_semelles": tr(2, 100.0)}, {"N": 100.0}))
p12 = PZ.personnaliser(cas("C2", {"l": 300.0, "tA": 12.0, "tB": 12.0, "troncons": tr(2, 100.0)}, {"N": 50.0, "M": 0.0}))
avant = limites_ecrites(ET.verifier(p12), "cordon 1")
p12["params"]["tA"] = 6.0
chk("SOUD-12 · HEB 300 sur platine de 6, 2 × 100 — avant : « ok », 12 t = 132 pour t = 11 (l'âme) ; après : t = 6, 72 et 96 mm, « à vérifier » ; C2 12/12 "
    "« personnalisé », puis t_A 6 : 144 → 72 mm", limites_ecrites(r12, "semelles") == (CT.A_VERIFIER_DETAIL, 72.0, 96.0, 6.0) and avant == (CT.OK, 144.0, 192.0, 12.0)
    and limites_ecrites(ET.verifier(p12), "cordon 1") == (CT.A_VERIFIER_DETAIL, 72.0, 96.0, 6.0), (limites_ecrites(r12, "semelles"), avant))
faux, n_ = [], 0
for prof in ("IPE 400", "HEA 200", "HEB 300", "HEM 200"):
    rec = CF._profil(prof)
    for tp in (6.0, 10.0, 20.0):
        c0 = cas("C5", {"profil": prof, "tp": tp, "troncons_semelles": tr(2, 40.0), "troncons_ame": tr(2, 40.0)}, {"N": 50.0})
        for c_, sem, ame in ((c0, "semelles", "âme"), (PZ.personnaliser(c0), "semelle sup. ext.", "âme droite")):
            r = ET.verifier(c_)
            for quoi, t in ((sem, rec["tf"]), (ame, rec["tw"])):
                n_ += 1
                if limites_ecrites(r, quoi)[3] != round(min(t, tp), 3):
                    faux.append((prof, tp, quoi, limites_ecrites(r, quoi), min(t, tp)))
for t, tp in ((10.0, 6.0), (5.0, 15.0), (6.3, 6.0)):
    r = ET.verifier(cas("C6", {"profil": f"SHS 200x200x{t:g}", "tp": tp, "troncons": tr(5)}, {"N": 50.0}))
    n_ += 1
    if limites_ecrites(r, "pourtour")[3] != min(t, tp):
        faux.append(("C6", t, tp, limites_ecrites(r, "pourtour")))
chk(f"SOUD-12 · platine d'about (semelle : min(t_f, t_p) ; âme : min(t_w, t_p)), tube : min(t, t_p), et leurs cordons libres ({n_} soudures) — avant : la platine oubliée, "
    "la semelle lue sur l'âme", not faux, faux[:3])
etats12 = set()
for tA, tB in ((12.0, 6.0), (6.0, 12.0)):
    c0 = cas("C2", {"l": 300.0, "tA": tA, "tB": tB, "troncons": tr(2, 100.0)}, {"N": 50.0, "M": 0.0})
    etats12 |= {limites_ecrites(ET.verifier(c0), "cordons de la jonction"), limites_ecrites(ET.verifier(PZ.personnaliser(c0)), "cordon 2")}
chk("SOUD-12 · mêmes épaisseurs, même espacement : le même contrôle en C2 et dans ses cordons libres ; « t_min » n'est plus gardé", etats12 == {(CT.A_VERIFIER_DETAIL, 72.0, 96.0, 6.0)}
    and "t_min" not in p12["params"], etats12)


# ====================================================================== SOUD-13 — une seule face, tirée hors du plan
print("\n=== SOUD-13 — semelles « Extérieur seul » tendues, cordon d'angle seul tiré hors du plan : l'excentricité locale se dit ===")
# EN 1993-1-8 §4.12(2). HEB 200, a 6, M_y 20 kN·m : la semelle tendue passe son effort à t_f/2 = 7,5 mm de sa face, à côté du cordon. En C2 le
# même cordon d'une seule face est refusé (moment sans inertie) ; ici l'âme retient la semelle : « à vérifier », le taux inchangé.
EXT = {"profil": "HEB 200", "semelles": "extérieur", "a_f": 6.0}
UNE = "excentricité locale à justifier (§4.12(2))"


def une_face(r_):
    return [x["cle"] for x in r_["controles"] if x["cle"].startswith("une_face")]


r13 = [verif("C5", dict(EXT, ame=False), {"My": 20.0}), verif("C5", dict(EXT, ame=False, jonction_semelles="partielle", p_f=5.0), {"My": 20.0}),
       verif("C5", EXT, {"My": 40.0})]
chk("SOUD-13 · HEB 200, extérieur seul, M_y 20 — avant : 32,7 % et 40,6 % « Conforme » ; après : les mêmes taux, « à vérifier » (§4.12(2)) ; âme soudée, M_y 40 : 61,4 %, de même",
    [(x["taux_texte"], x["statut"], une_face(x)) for x in r13] == [(t_, CT.A_VERIFIER, ["une_face:semelles"]) for t_ in ("32,7 %", "40,6 %", "61,4 %")]
    and all(any(UNE in x["court"] for x in r_["controles"]) for r_ in r13), [(x["taux_texte"], x["statut"], reserves(x)) for x in r13])
rien = {"deux faces": verif("C5", dict(EXT, semelles="deux faces"), {"My": 40.0}), "semelles comprimées": verif("C5", EXT, {"N": -100.0}),
        "pleine": verif("C5", dict(EXT, jonction_semelles="pleine"), {"My": 40.0}), "p = t_f": verif("C5", dict(EXT, jonction_semelles="partielle", p_f=15.0), {"My": 40.0})}
chk("SOUD-13 · deux faces, semelles seulement comprimées, pleine pénétration, p = t_f : aucune réserve", not any(une_face(x) for x in rien.values()),
    {k: une_face(x) for k, x in rien.items()})
c13 = PZ.personnaliser(cas("C5", EXT, {"My": 40.0}))
deux = copy.deepcopy(c13)
yi = CF._profil("HEB 200")["h"] / 2 - CF._profil("HEB 200")["tf"]
deux["params"]["elements"] += [dict(CF.ELEMENT_SEGMENT, nom=f"face int. {i}", x1=-100.0, y1=sg * yi, x2=100.0, y2=sg * yi, a=6.0, cote=int(sg)) for i, sg in enumerate((1.0, -1.0))]
chk("SOUD-13 · « Personnaliser » garde la réserve ; elle tombe quand la face intérieure est soudée", une_face(ET.verifier(c13)) == ["une_face:semelles"] and not une_face(ET.verifier(deux)),
    (reserves(ET.verifier(c13)), reserves(ET.verifier(deux))))


def ligne(N, efforts_en="G", autres=(), **kw):
    c_ = cas("C8", {"elements": [dict(CF.ELEMENT_SEGMENT, nom="cordon 1", x1=0.0, y1=-100.0, x2=0.0, y2=100.0, a=5.0, **kw)] + list(autres), "efforts_en": efforts_en, "tA": 10.0,
                    "tB": 10.0}, {"N": N, "Vy": 10.0})
    return ET.verifier(c_)


autre = dict(CF.ELEMENT_SEGMENT, nom="cordon 2", x1=10.0, y1=-100.0, x2=10.0, y2=100.0, a=5.0, cote=-1)
alignes = [dict(CF.ELEMENT_SEGMENT, nom="cordon 2", x1=0.0, y1=150.0, x2=0.0, y2=250.0, a=5.0)]
gousset = cas("C4", {"cotes": ["gauche"], "xV": 0.0, "yV": 100.0, "by": 200.0}, {"N": 20.0})
chk("SOUD-13 · un cordon d'angle seul (cordons libres, un gousset soudé d'un seul côté, deux cordons alignés) tiré hors du plan : « à vérifier » — avant : « Conforme » ; comprimé, "
    "dans le plan, ou un second cordon en face : rien", all(une_face(x) == ["une_face:cordon"] for x in (ligne(20.0), ligne(20.0, autres=alignes), ligne(20.0, troncons=tr(2)), ET.verifier(gousset)))
    and not any(une_face(x) for x in (ligne(-20.0), ligne(0.0), ligne(20.0, autres=[autre]))), [reserves(x) for x in (ligne(20.0), ET.verifier(gousset), ligne(-20.0))])
c3 = [cas("C3", {"deux_cordons": d_}, {"V": 10.0}) for d_ in (False, True)]
chk("SOUD-13 · une console soudée d'un seul cordon d'angle le dit aussi (le haut est tiré hors du plan), et ses cordons libres de même ; soudée des deux faces : rien ; le "
    "taux ne change pas (19,9 %)", [une_face(ET.verifier(x)) for x in (c3[0], PZ.personnaliser(c3[0]), c3[1], PZ.personnaliser(c3[1]))] == [["une_face:cordon"]] * 2 + [[]] * 2
    and ET.verifier(c3[0])["taux_texte"] == "19,9 %", [(reserves(ET.verifier(x)), ET.verifier(x)["taux_texte"]) for x in c3])
arc = S.etat_montant(soudure="arc")
arc_p = copy.deepcopy(arc)
S.modifier(arc_p, ["prereglage"], "perso")
chk("SOUD-13 · un tube rond soudé par un seul arc (tuile « cercle et arcs ») garde ses réserves à lui, sans celle-ci en double — « personnalisé » non plus",
    reserves(ET.verifier(arc["cas"][0])) == ["tube_partiel", "secteur"] and not une_face(ET.verifier(arc_p["cas"][0])),
    (reserves(ET.verifier(arc["cas"][0])), reserves(ET.verifier(arc_p["cas"][0]))))
_, carte = ecran(cas("C5", EXT, {"My": 40.0}))
chk("SOUD-13 · la réserve se lit sur la carte et dans la note", UNE in carte and serre(UNE.replace("(§", "(EN 1993-1-8 §")) in note_de(cas("C5", EXT, {"My": 40.0})), carte[:500])


# ====================================================================== SOUD-11 — les pièces minces
print("\n=== SOUD-11 — une pièce sous 4 mm (2,5 mm pour un profil creux) est hors du domaine de la norme : « à vérifier » ===")
# EN 1993-1-8 §4.1(1) ; en dessous, l'EN 1993-1-3. Le calcul et le taux ne changent pas.


def mince(r_):
    return next((x["texte"] for x in r_["controles"] if x["cle"] == "epaisseur"), None)


faux = []
for t in (1.5, 2.0, 3.9, 4.0, 10.0):
    for nom, r_, sym in (("C1", verif("C1", {"tA": t, "tB": 10.0, "a": 3.0}, {"N": 40.0}), "t_A"), ("C1", verif("C1", {"tA": 10.0, "tB": t, "a": 3.0}, {"N": 40.0}), "t_B"),
                         ("C2", verif("C2", {"tA": 10.0, "tB": t, "a": 3.0}, {"N": 20.0}), "t_B"), ("C3", verif("C3", {"t": t, "a": 3.0}, {"V": 5.0}), "t"),
                         ("C4", verif("C4", {"t": t, "a": 3.0}, {"V": 5.0}), "t"), ("C5", verif("C5", {"tp": t, "a_f": 3.0, "a_w": 3.0}, {"N": 20.0}), "t_p"),
                         ("C6", verif("C6", {"tp": t, "a": 3.0}, {"N": 20.0}), "t_p"), ("C7", verif("C7", {"t": t}, {"N": 20.0}), "t"),
                         ("C8", ET.verifier(PZ.personnaliser(cas("C2", {"tA": 10.0, "tB": t, "a": 3.0}, {"N": 20.0}))), "t_B")):
        m = mince(r_)
        ecrit = f"{sym} = {t:g} mm < 4 mm".replace(".", ",")
        if (m is not None) != (t < 4.0) or (m and (ecrit not in m or "§4.1(1)" not in m or "EN 1993-1-3" not in m or r_["statut"] == ET.OK)):
            faux.append((nom, t, m, r_["statut"]))
chk("SOUD-11 · C1 à C8, t de 1,5 à 10 : la réserve apparaît sous 4 mm seulement, avec son symbole et le renvoi (45 états) — avant : « Conforme » sans un mot", not faux, faux[:3])
m6 = {n: mince(verif("C6", {"profil": n, "a": 3.0}, {"N": 10.0})) for n in ("SHS 40x40x2 (froid)", "CHS 48.3x2.5", "SHS 100x100x5")}
r80 = verif("C5", {"profil": "IPE 80", "a_f": 3.0, "a_w": 3.0}, {"N": 10.0})
r80s = verif("C5", {"profil": "IPE 80", "a_f": 3.0, "ame": False}, {"N": 10.0})
chk("SOUD-11 · un tube se compare à 2,5 mm (SHS 40×40×2 : dit ; CHS 48,3 × 2,5 : rien) ; IPE 80 : l'âme de 3,8 mm, quand elle est soudée",
    "t = 2 mm < 2,5 mm (profil creux)" in (m6["SHS 40x40x2 (froid)"] or "") and m6["CHS 48.3x2.5"] is None and m6["SHS 100x100x5"] is None
    and "t_w = 3,8 mm < 4 mm" in (mince(r80) or "") and mince(r80s) is None, (m6, mince(r80), mince(r80s)))
MINCE = "À vérifier — Soudure : paroi t = 2 mm < 2,5 mm (profil creux) : hors du domaine de l'EN 1993-1-8 (§4.1(1)), voir l'EN 1993-1-3"
e11, g11 = garde_corps("SHS 40x40x2 (froid)", "angle", smax="500")                      # (5 travées de 420 ; les barreaux gouvernent, à 77,9 %)
r11 = GW.resultat(e11)
carte11 = texte(r11["resultat"])
with pymupdf.open(stream=GN.generer_note(e11), filetype="pdf") as d11:
    note11 = serre("".join(p.get_text() for p in d11))
# (25/12/2026 — la suite SUIT l'écran refait du garde-corps, charte E16 et E18) le verdict est le MOT « À vérifier » en tête ;
# la réserve tient en UNE ligne sous lui — son OBJET se lit, sa RAISON (le renvoi à la norme) est dans la bulle que la ligne
# ouvre : les deux, bout à bout, sont le message du moteur, mot pour mot ; le taux de la soudure se lit sur SA ligne (17 %)
OBJET11, RAISON11 = "Soudure : paroi t = 2 mm < 2,5 mm (profil creux)", "hors du domaine de l'EN 1993-1-8 (§4.1(1)), voir l'EN 1993-1-3"
brut11 = html.unescape(r11["resultat"])
chk("SOUD-11 · garde-corps, montant SHS 40×40×2 (froid), travées de 500 — avant : « Conforme » sans un mot ; après : la réserve, et « À vérifier » là où se lit le résultat "
    "(moteur « attention », le mot du verdict, la ligne sous lui et le résumé de l'écran, bandeau de la note), sans changer aucun taux",
    MINCE in g11["messages"] and MINCE == f"À vérifier — {OBJET11} : {RAISON11}" and f'<span class="aide" title="{RAISON11}">{OBJET11}</span>' in brut11
    and carte11.startswith(" G1 À vérifier ") and "Soudure gorge a = 4 mm 17 %" in carte11
    and ME.statut(g11["taux_max"]) == GE.OK and g11["statut"] == g11["fixation"]["statut"] == GE.ATTENTION and pres(g11["taux_max"], 0.77928, 2e-4)
    and pres(soudure(g11)["taux"], 0.28373 * 420 / 700, 2e-4) and r11["resume"]["statut"] == "À vérifier"
    and serre("À VÉRIFIER") in note11 and serre("CONFORME") not in note11
    and serre("À vérifier : Soudure : paroi t = 2 mm < 2,5 mm (profil creux)") in note11, (g11["messages"], g11["statut"], g11["taux_max"], soudure(g11)["taux"], r11["resume"], carte11[:420]))
chk("SOUD-11 · garde-corps, un tube de 3 mm, saisi par ses dimensions ou pris au catalogue : rien, « ok »",
    not any(m.startswith(GE.A_VERIFIER) or x["statut"] != ME.statut(x["taux_max"]) for s_ in ({"famille": "TUBE", "dims": {"d": 48.3, "t": 3.0}}, "RHS 50x30x3")
            for x in [garde_corps(s_, "angle", smax="500")[1]] for m in x["messages"] + [""]))
e11, g11 = garde_corps("Plat 80x20", "angle", smax="500", troncons={"n": 1, "l": 60.0})
r11 = GW.resultat(e11)
chk("SOUD-11 · l'ensemble n'est jamais dit meilleur que sa fixation : une règle de la soudure violée à faible taux (Plat 80×20, un seul tronçon centré, 37,8 %, "
    "§4.3.2.2(4)) — avant : fixation « non conforme », ensemble « Conforme » 77,9 % ; après : non conforme", g11["fixation"]["statut"] == g11["statut"] == GE.NOK
    # (25/12/2026 — la suite SUIT l'écran refait, charte E20) « Non conforme » est le mot du verdict ; sa RAISON, la règle
    # violée, se lit en rouge sous lui ; la soudure garde sa ligne et son taux (38 % — « par 1 tronçon », au singulier)
    and pres(g11["taux_max"], 0.77928, 2e-4) and r11["resume"]["statut"] == "Non conforme" and texte(r11["resultat"]).startswith(" G1 Non conforme ")
    and "un seul tronçon, centré : un tronçon est exigé à chaque bout de la pièce" in texte(r11["resultat"])
    and '<div class="et-avis grave">' in r11["resultat"] and "Soudure gorge a = 4 mm, par 1 tronçon de 60 mm 38 %" in texte(r11["resultat"]),
    (g11["fixation"]["statut"], g11["statut"], g11["taux_max"], r11["resume"], texte(r11["resultat"])[:300]))


# ====================================================================== SOUD-17 — les tubes à coins formés à froid
print("\n=== SOUD-17 — un tube carré ou rectangulaire formé à froid : l'aptitude de l'acier près des coins est une hypothèse dite ===")
# EN 1993-1-8 §4.14 : à moins de 5·t d'un coin formé à froid, le soudage demande un rayon et une paroi du tableau 4.2, ou un acier apte.
FROID = "acier apte au soudage près de ses coins, à confirmer (EN 1993-1-8 §4.14)"
faux = []
for nom, attendu in (("SHS 100x100x5 (froid)", True), ("RHS 100x50x4 (froid)", True), ("CHS 60.3x4 (froid)", False), ("SHS 100x100x5", False)):
    c_ = cas("C6", {"profil": nom, "a": 4.0}, {"N": 50.0})
    for x in (c_, PZ.personnaliser(c_)):
        r = ET.verifier(x)
        if (FROID in (ET.texte_hypothese(r["acier"]) or "")) != attendu or r["statut"] != ET.OK:
            faux.append((nom, x["config"], ET.texte_hypothese(r["acier"]), r["statut"]))
c17 = cas("C6", {"profil": "SHS 100x100x5 (froid)", "a": 4.0}, {"N": 50.0})
chk("SOUD-17 · C6 et ses cordons libres : la ligne §4.14 pour un tube à coins formé à froid seulement, à l'écran et dans la note ; aucun verdict ne change", not faux
    and FROID in texte("".join(str(v) for v in ecran(c17)[0].values())) and serre(FROID) in note_de(c17), faux)
faux = []
for nom, attendu in (("SHS 60x60x5 (froid)", True), ("RHS 50x30x3", False), ("Plat 60x12", False)):
    for typ in ("soudee", "laterale"):
        e17, g17 = garde_corps(nom, "angle", typ=typ)
        with pymupdf.open(stream=GN.generer_note(e17), filetype="pdf") as d8:
            pdf = serre("".join(p_.get_text() for p_ in d8))
        vu = texte("".join(str(v) for v in GW.resultat(e17).values()))
        if (FROID in vu, serre(FROID) in pdf) != (attendu, attendu) or any("4.14" in m for m in g17["messages"]):
            faux.append((nom, typ, FROID in vu, serre(FROID) in pdf, g17["messages"]))
chk("SOUD-17 · garde-corps, montant SHS 60×60×5 (froid), sur platine ou en nez de dalle : la ligne est dans les hypothèses de l'écran et de la note, pas dans les réserves ; "
    "tube à chaud, plat : absente", not faux, faux[:2])


# ====================================================================== RÉUNION — ce que les deux parts se demandent l'une à l'autre
print("\n=== RÉUNION — les gabarits et les gestes de l'écran, réunis (24/12/2026) : une épaisseur, une pièce, un refus, chacun lu à un seul endroit ===")


def gestes(base, *suite):
    """La note après ces saisies de l'écran ; un refus s'arrête là, avec son texte."""
    e = copy.deepcopy(base)
    for ch, v in suite:
        e = S.normaliser(e)
        m = S.modifier(e, ch.split("/"), v)
        assert type(m) is not str, (ch, v, m)
    return S.normaliser(e)


# Un bout à bout d'une seule face « personnalisé » : la bande [t/2 − p ; t/2] de la plus mince des DEUX pièces. b 200, p 4, N 40 kN : t 6 → e = 1 mm,
# 50 + 6·40e3·1/(200·16) = 125 N/mm², 125/259,2 = 48,2 % ; t 10 → 275 N/mm², 106,1 %.
e7 = gestes(S.nouvel_etat(), ("config", "C7"), ("params/b", "200"), ("params/t", "10"), ("params/penetration", "partielle"), ("params/p", "4"),
            ("params/deux_faces", False), ("efforts/N", "40"), ("prereglage", "perso"))
lus, faux = {}, []
for cle in ("tA", "tB"):
    for t in ("3", "4", "4,5", "6", "10", "20"):
        r_ = ET.verifier(S.SM._cas(gestes(e7, (f"params/{cle}", t))))
        att = verif("C7", dict(C7_1, t=min(10.0, float(t.replace(",", ".")))), {"N": 40.0})
        lus[cle, t] = r_["taux_texte"]
        if r_["statut"] != att["statut"] or (att["taux_max"] is None) != (r_["taux_max"] is None) or (att["taux_max"] and not pres(r_["taux_max"], att["taux_max"])):
            faux.append((cle, t, r_["taux_texte"], r_["statut"], att["taux_texte"], att["statut"]))
chk("RÉUNION · C7 b 200, t 10, p 4, une face, N 40, « personnalisé », puis t_A ou t_B de 3 à 20 — avant : t_A oublié (t_A 6 : 106,1 % ; t_A 3 < p : calculé), t_B 20 pris seul "
    "(250,8 %) ; après : le gabarit de la plus mince des deux (48,2 % ; refus ; 106,1 %)", not faux and lus["tA", "6"] == lus["tB", "6"] == "48,2 %"
    and lus["tA", "20"] == lus["tB", "20"] == "106,1 %" and lus["tA", "3"] is None, (faux[:3], lus))
# Garde-corps, platine latérale : la pénétration d'une barre pleine se mesure dans la largeur du contact b, pas dans la plus petite dimension.
# Deux bandes de p à ±b/2, longues de l_w = 300 : σ⊥ = N/(2·p·l_w) + 6·N·y/(2·p·l_w²).
faux, n_ = [], 0
for h, b in ((60.0, 20.0), (20.0, 60.0), (30.0, 30.0), (12.0, 80.0)):
    for k in range(7):
        p_ = 3.0 + (b / 2.0 - 3.0) * k / 6.0                          # de 3 mm à b/2 compris (traverse : pleine pénétration)
        r_ = ET.verifier(FX.cas_soudure_laterale(BI.section({"famille": "PLAT", "dims": {"h": h, "b": b}}), 1.0, 0.0, 0.0, 500.0, {"jonction": "partielle", "p": p_, "renfort": 0.0},
                                                 300.0, 10.0, {"mode": "eurocode", "gamma_M2": 1.25}, "S235"))
        s_ = 1000.0 / (2 * p_ * 300.0) + 6.0 * 1000.0 * 500.0 / (2 * p_ * 300.0 ** 2)
        n_ += 1
        if not (r_["pleine"] if 2 * p_ >= b - 1e-9 else r_["taux_max"] is not None and pres(r_["taux_max"], s_ / LIM_P, 1e-6)):
            faux.append((h, b, p_, r_["taux_texte"], s_ / LIM_P, r_["messages"][-1:]))
chk(f"RÉUNION · garde-corps en nez de dalle, barre pleine soudée dans sa largeur ({n_} états) : le taux du recalcul, pleine pénétration à p = b/2 — sans l'épaisseur propre du cordon, "
    "un plat 20 × 60, p 25, était refusé (« p plus grande que t = 20 »)", not faux, faux[:3])
refus_ = [ET.verifier(c_)["messages"][-1].split(" : ", 1)[1].split(" : ", 1)[1] for c_ in (ETATS10[0][3], PZ.personnaliser(dict(ETATS10[0][3], params=dict(ETATS10[0][3]["params"], p=4.0))))
          for _ in [c_["params"].get("elements") and [el.update(a=6.0) for el in c_["params"]["elements"]]]]
chk("RÉUNION · des tronçons sur une pénétration qui traverse : le même refus, mot pour mot, en C2 et dans ses cordons libres portés de p 4 à p 6", len(set(refus_)) == 1
    and REFUS_TR in refus_[0] and "p₁ + p₂ = 12 mm ≥ t = 10 mm" in refus_[0], refus_)


def renommer(c_):
    """Le même cas, chaque cordon libre renommé à l'écran (« cordon A », « cordon B »…)."""
    c_ = copy.deepcopy(c_)
    for k, el in enumerate(c_["params"]["elements"]):
        el["nom"] = f"cordon {chr(65 + k)}"
    return c_


def reserves_sans_nom(r_):
    return sorted((x["cle"].split(":")[0], x["etat"], "".join(re.findall(r"pour t = [0-9,]+|t_w = [0-9,]+ mm", x["texte"]))) for x in r_["controles"]
                  if x["famille"] not in (CT.RESISTANCE, CT.PIECE))


faux = []
for prm, eff in (({"profil": "HEB 200", "troncons_semelles": tr(2, 40.0), "troncons_ame": tr(2, 40.0)}, {"N": 20.0}), (dict(EXT), {"My": 40.0}),
                 ({"profil": "IPE 80", "a_f": 3.0, "a_w": 3.0}, {"N": 10.0}), (dict(EXT, jonction_semelles="partielle", p_f=5.0), {"My": 40.0})):
    p_ = PZ.personnaliser(cas("C5", prm, eff))
    if reserves_sans_nom(ET.verifier(renommer(p_))) != reserves_sans_nom(ET.verifier(p_)):
        faux.append((prm, reserves_sans_nom(ET.verifier(p_)), reserves_sans_nom(ET.verifier(renommer(p_)))))
chk("RÉUNION · un C5 « personnalisé » dont les cordons sont renommés garde ses contrôles : l'espacement comparé à t_w, l'âme mince, la semelle d'une seule face — avant : lus sur le nom "
    "(l'âme passait à t_f, les deux réserves tombaient)", not faux, faux[:2])
p80 = PZ.personnaliser(cas("C5", {"profil": "IPE 80", "a_f": 3.0, "a_w": 3.0}, {"N": 10.0}))
sans_ame = copy.deepcopy(p80)
for el in sans_ame["params"]["elements"]:
    el["actif"] = not el["nom"].startswith("âme")
ligne3 = gestes(S.nouvel_etat(), ("config", "C2"), ("params/jonction", "pleine"), ("efforts/N", "10"), ("prereglage", "perso"), ("params/elements/0/t", "3"))
chk("RÉUNION · IPE 80 « personnalisé » : l'âme de 3,8 mm éteinte ne compte plus, comme « âme soudée » décochée ; une épaisseur de 3 mm saisie sur la ligne d'une pleine pénétration "
    "se compare aux 4 mm du domaine — avant : la réserve restait, la seconde manquait", "t_w = 3,8 mm < 4 mm" in (mince(ET.verifier(p80)) or "") and mince(ET.verifier(sans_ame)) is None
    and "t = 3 mm < 4 mm" in (mince(ET.verifier(S.SM._cas(ligne3))) or ""), (mince(ET.verifier(p80)), mince(ET.verifier(sans_ame)), mince(ET.verifier(S.SM._cas(ligne3)))))


# ====================================================================== RELECTURE — ce que la relecture indépendante a trouvé dans les gabarits
print("\n=== RELECTURE (24/12/2026) — une seule face sous un moment, les notes d'avant, l'âme d'un contour, deux contrôles qui manquaient ===")
# (1) Une pénétration partielle d'UNE seule face compte l'excentricité (t − p)/2 d'un effort normal (SOUD-01), pas celle d'une traction qui varie le
# long d'elle : N total nul sous un moment, le torseur n'en dit rien. §4.12(2) : la réserve d'un cordon d'angle (SOUD-13), sans toucher au taux.
# C7 b 200, t 10, p 4, M 4 : 6·4e6/(4·200²) = 150 N/mm², 150/259,2 = 57,9 % ; C3 h 200, e 150, V 20 : 6·20e3·150/(4·200²) = 112,5, 43,4 % ;
# C2 l 200, N 40 donné au centre de la soudure : 40e3/(4·200) = 50, 19,3 %.
C2_1, C3_1 = {"l": 200.0, "tB": 10.0, "tA": 10.0, "jonction": "partielle", "p": 4.0, "deux_cordons": False}, {"h": 200.0, "t": 10.0, "e": 150.0, "jonction": "partielle", "p": 4.0, "deux_cordons": False}


def en_G(c_, **change):
    """Le cas « personnalisé », sa charge « réduite en G »."""
    q = PZ.personnaliser(c_)
    q["params"]["efforts_en"] = "G"
    q["efforts"].update(change)
    return q


vus, faux = {}, []
for nom, c_, att in (("C7 M 4", cas("C7", C7_1, {"M": 4.0}), 150.0), ("C7 M 2", cas("C7", C7_1, {"M": 2.0}), 75.0), ("C7 N −20, M 4", cas("C7", C7_1, {"N": -20.0, "M": 4.0}), None),
                     ("C3 V 20", cas("C3", C3_1, {"V": 20.0}), 112.5), ("C3 V 10", cas("C3", C3_1, {"V": 10.0}), 56.25), ("C2 en G", en_G(cas("C2", C2_1, {"N": 40.0})), 50.0),
                     ("C7 en G", en_G(cas("C7", C7_1, {"N": 40.0})), 50.0)):
    for perso in ((False, True) if c_["config"] != "C8" else (False,)):
        r_ = ET.verifier(PZ.personnaliser(c_) if perso else c_)
        vus[nom, perso] = (r_["taux_texte"], r_["statut"], une_face(r_))
        if r_["statut"] != CT.A_VERIFIER or une_face(r_) != ["une_face:bande"] or (att and not pres(r_["taux_max"], att / LIM_P)):
            faux.append((nom, perso, vus[nom, perso]))
chk("RELECTURE · pénétration partielle d'une seule face tendue par un moment (C7 sous M, C3 sous V·e) ou par une charge donnée en G, gabarit et « personnalisé » — avant : 57,9, 28,9, "
    "43,4, 21,7 et 19,3 % « Conforme » ; après : les mêmes taux, « à vérifier » (§4.12(2))", not faux, faux[:3])
rien = {"C7 N": verif("C7", C7_1, {"N": 30.0}), "C7 V": verif("C7", C7_1, {"V": 60.0}), "C2 N et M (autour de la soudure)": verif("C2", C2_1, {"N": 10.0, "M": 0.02}), "C3 N": verif("C3", C3_1, {"N": 15.0}),
        "C7 comprimé partout": verif("C7", C7_1, {"N": -60.0, "M": 0.5}), "C7 deux faces": verif("C7", dict(C7_1, deux_faces=True), {"M": 4.0}), "C3 deux faces": verif("C3", dict(C3_1, deux_cordons=True), {"V": 20.0}),
        "C7 pleine": verif("C7", dict(C7_1, penetration="pleine"), {"M": 4.0}), "C3 p = t": verif("C3", dict(C3_1, p=10.0), {"V": 20.0}), "C2 comprimé en G": ET.verifier(en_G(cas("C2", C2_1, {"N": -40.0})))}
chk("RELECTURE · … un effort normal (compté), un effort le long de la soudure, une compression partout, deux faces, une pleine pénétration : aucune réserve", not any(une_face(x) for x in rien.values()),
    {k: une_face(x) for k, x in rien.items() if une_face(x)})
# la relation générale, au hasard : la réserve vient si et seulement si la traction varie le long de la bande (M en travers d'elle), ou si N > 0 est donné en G
random.seed(12)
faux, n_, dits = [], 0, 0
for _ in range(300):
    N, V, M = (random.choice((0.0, 1.0)) * random.uniform(-30.0, 30.0), random.uniform(-20.0, 20.0), random.choice((0.0, 1.0)) * random.uniform(-2.0, 2.0))
    p_, en = random.uniform(3.0, 9.5), random.choice(("R", "G"))
    c_ = PZ.personnaliser(cas("C7", dict(C7_1, p=p_), {"N": N, "V": V, "M": M}))
    c_["params"]["efforts_en"] = en
    r_ = ET.verifier(c_)
    # la force par mm au bord le plus tendu : N/b + 6·|M|/b²
    att = N / 200.0 + 6e3 * abs(M) / 200.0 ** 2 > 1e-9 and (abs(M) > 0.0 or (en == "G" and N > 0.0))
    n_, dits = n_ + 1, dits + att
    if (une_face(r_) == ["une_face:bande"]) != att:
        faux.append((N, V, M, p_, en, une_face(r_)))
chk(f"RELECTURE · … {n_} bandes au hasard ({dits} avec la réserve) : elle vient si et seulement si la traction vient d'un moment, ou d'un effort normal donné en G", not faux and 60 < dits < 240, faux[:3])
_, carte = ecran(cas("C7", C7_1, {"M": 4.0}))
pdf = note_de(cas("C7", C7_1, {"M": 4.0}))
MOT = "pénétration d'une seule face, tendue par un moment : excentricité locale à justifier"
chk("RELECTURE · … la réserve se lit sur la carte et dans la note ; le repère du cas dit que l'excentricité de N et V est comptée, plus « les efforts »", MOT in carte and serre(MOT) in pdf
    and serre("N et V passent au plan moyen du plat, à (t − p)/2 = 3 mm du métal fondu (EN 1993-1-8 §4.12), excentricité comptée") in pdf, carte[:600])


# (2) Les notes d'AVANT. ``ancienne`` : ce que « Personnaliser » écrivait avant le 24/12/2026 — une pénétration qui traverse en pleine pénétration sur
# toute la longueur, sans ses tronçons ; ni étiquette, ni épaisseur, ni réponse au recouvrement
def ancienne(c_, pleine=False, renommee=False, faire=None):
    q = copy.deepcopy(c_["params"])
    if pleine:
        q.update({k: "pleine" for k in ("jonction", "jonction_semelles", "jonction_ame") if q.get(k) == "partielle"})
    v = PZ.personnaliser(dict(c_, params=q))
    v["params"].pop("recouvrement", None)
    v["params"]["gabarit"]["params"] = copy.deepcopy(c_["params"])
    for i, el in enumerate(v["params"]["elements"]):
        for k in ("id", "piece", "t_propre", "p", "frontal") + (() if el.get("soudure") == "pleine" else ("t",)):
            el.pop(k, None)
        if el.pop("dessous", None):
            el["cote"] = 1                                       # (SOUD-14 : le côté d'alors)
        if renommee:
            el["nom"] = f"soudure {i + 1}"
    if faire:
        faire(v)
    e = S.nouvel_etat()
    e["cas"][0] = v
    return v, S.normaliser(json.loads(json.dumps(e)))


def relue(c_):
    """Le cas ``c_`` tel que l'écran le rouvre."""
    e = S.nouvel_etat()
    e["cas"][0] = copy.deepcopy(c_)
    return S.normaliser(json.loads(json.dumps(e)))["cas"][0]


faux = []
for nom, taux, _, c_ in ETATS10:
    for renommee in (False, True):
        v, n = ancienne(c_, True, renommee)
        r_ = ET.verifier(n["cas"][0])
        tr_ = max((x for x in (c_["params"].get(k) for k in ("troncons", "troncons_semelles", "troncons_ame")) if x), key=lambda x: x["n"])
        ecrit = f"{tr_['n']} tronçons de {tr_['l']:g} mm — une soudure bout à bout ne se pose pas par tronçons (EN 1993-1-8 §4.3.4) : souder en continu"
        els = n["cas"][0]["params"]["elements"]
        k = next((i for i, el in enumerate(els) if el["troncons"]["n"] and el["soudure"] == "pleine"), None)
        don = S.resultat(copy.deepcopy(n))["donnees"]
        # l'ingénieur la soude en continu (n = 0) : le calcul d'avant, et une nouvelle lecture n'y revient pas
        m_ = copy.deepcopy(n)
        for i, el in enumerate(els):
            if el["troncons"]["n"] and el.get("soudure") == "pleine":
                assert S.modifier(m_, ["params", "elements", str(i), "troncons", "n"], "0") is None
        m_ = S.normaliser(S.normaliser(m_))
        if not (ET.verifier(v)["taux_texte"] == taux and r_["statut"] == ET.REFUS and ecrit in r_["messages"][-1] and k is not None and f'data-chemin="params/elements/{k}/troncons/n"' in don
                and ET.verifier(m_["cas"][0])["taux_texte"] == taux):
            faux.append((nom, renommee, ET.verifier(v)["taux_texte"], r_["statut"], r_["taux_texte"], r_["messages"][-1:], k, ET.verifier(m_["cas"][0])["taux_texte"]))
chk("RELECTURE · une note d'avant, pénétration par tronçons qui traverse, « personnalisée » (cinq gabarits, noms d'origine ou changés) — avant : 24,9 à 63,8 % « Conforme », la longueur entière comptée ; "
    "après : refusée en nommant ses tronçons (§4.3.4), qui se corrigent sur sa carte", not faux, faux[:2])
faux = []
for renommee in (False, True):
    for lateraux in (False, True):
        for My in (4.0, -4.0):
            c_ = cas("C1", dict(C1F, tA=20.0, tB=20.0, lateraux=lateraux), {"N": 100.0})
            v, n = ancienne(c_, False, renommee, lambda q: q["efforts"].update(My=My))
            att = ET.verifier(libre14({"Vx": 100.0, "My": My}, lateraux))
            r_ = ET.verifier(n["cas"][0])
            if not pres(r_["taux_max"], att["taux_max"]) or r_["statut"] != att["statut"] or (My > 0.0 and pres(ET.verifier(v)["taux_max"], att["taux_max"], 1e-3)):
                faux.append((renommee, lateraux, My, ET.verifier(v)["taux_texte"], r_["taux_texte"], att["taux_texte"]))
neuf = PZ.personnaliser(cas("C1", dict(C1F, tA=20.0, tB=20.0), {"N": 100.0}))
neuf["params"]["elements"].append(dict(CF.ELEMENT_SEGMENT, nom="à moi", x1=120.0, y1=-20.0, x2=120.0, y2=20.0, a=5.0, cote=1))
chk("RELECTURE · une note d'avant d'un C1 à deux frontaux : le « bout de A » reconnu à sa place, même renommé (avant : l'ancien signe gardé, 50,5 % au lieu de 63,4 %) ; un cordon posé à la main au même "
    "endroit garde son côté", not faux and relue(neuf)["params"]["elements"][-1]["cote"] == 1, faux[:3])
faux = []
for prm, eff in ((dict(EXT), {"My": 40.0}), ({"profil": "IPE 80", "a_f": 3.0, "a_w": 3.0}, {"N": 10.0}), (dict(EXT, jonction_semelles="partielle", p_f=5.0), {"My": 40.0}),
                 (dict(EXT, jonction_semelles="partielle", p_f=5.0, renfort_f=3.0, semelles="deux faces", jonction_ame="partielle", p_w=3.0), {"My": 40.0}),
                 ({"profil": "HEB 200", "troncons_semelles": tr(2, 40.0), "troncons_ame": tr(2, 40.0)}, {"N": 20.0})):
    att = ET.verifier(PZ.personnaliser(cas("C5", prm, eff)))
    for renommee in (False, True):
        r_ = ET.verifier(ancienne(cas("C5", prm, eff), False, renommee)[1]["cas"][0])
        if reserves_sans_nom(r_) != reserves_sans_nom(att) or not pres(r_["taux_max"], att["taux_max"]):
            faux.append((prm, renommee, r_["taux_texte"], att["taux_texte"], reserves_sans_nom(r_), reserves_sans_nom(att)))
tube = ancienne(cas("C6", {"profil": "CHS 88.9x4", "a": 4.0}, {"N": 10.0}), False, True, lambda q: q["params"]["elements"][0].update(ang2=120.0))[1]
chk("RELECTURE · une note d'avant d'un C5 (semelle d'une seule face, âme mince, renfort, tronçons) ou d'un tube dont l'arc est raccourci, cordons renommés : les réserves du gabarit — avant : lues sur le nom",
    not faux and reserves(ET.verifier(tube["cas"][0])) == ["tube_partiel", "secteur"], (faux[:2], reserves(ET.verifier(tube["cas"][0]))))
# (3) l'âme du profilé d'une tuile « contour » : 3,8 mm pour un IPE 80, sous les 4 mm du domaine
fiche = {}
for nom in ("IPE 80", "IPE 100", "HEA 100"):
    e = gestes(S.nouvel_etat(), ("prereglage", "profile"), ("profil", nom), ("a", "3"), ("efforts/FZ", "10"))
    vieux = copy.deepcopy(e)
    for el in vieux["cas"][0]["params"]["elements"]:
        el.pop("t", None), el.pop("t_propre", None)
    fiche[nom] = [(ET.verifier(x["cas"][0])["taux_texte"], ET.verifier(x["cas"][0])["statut"], mince(ET.verifier(x["cas"][0]))) for x in
                  (e, gestes(e, ("prereglage", "perso")), S.normaliser(vieux), gestes(e, ("profil", "IPE 200")), gestes(e, ("profil", "IPE 200"), ("profil", nom)))]
D80 = "t_w = 3,8 mm < 4 mm : pièce plus mince que le domaine de l'EN 1993-1-8 (§4.1(1)) — tôles minces : EN 1993-1-3"
chk("RELECTURE · la tuile « contour de profilé », IPE 80, a 3, F_Z 10 : 4,0 % « à vérifier », l'âme de 3,8 mm (avant : « Conforme » sans un mot) ; « personnalisée », rouverte d'une note d'avant : de même ; "
    "un IPE 200 choisi : la réserve tombe, et revient avec l'IPE 80 ; IPE 100, HEA 100 : rien",
    [x[1:] for x in fiche["IPE 80"]] == [(CT.A_VERIFIER, D80)] * 3 + [(CT.CONFORME, None), (CT.A_VERIFIER, D80)] and {x[0] for x in fiche["IPE 80"][:3]} == {"4,0 %"}
    and all(x[1:] == (CT.CONFORME, None) for n in ("IPE 100", "HEA 100") for x in fiche[n]), fiche)
# (4) deux contrôles qui manquaient. Le SIGNE de M dans la reprise d'une ancienne note C7 : au bord, 6·M/(p·b²) tend y < 0 ; avec la charge à y_R = 20 mm,
# M ramené au milieu vaut 0,5 − 40·0,02 = −0,3 kN·m (0,5 + 0,8 = 1,3 avec l'autre signe)
v7, n7 = vieux_c7()
v7["params"]["yR"] = 20.0
ra, rb = ET.verifier(relue(v7)), verif("C7", C7_1, {"N": 40.0, "V": 12.0, "M": -0.3})
v8 = vieux_c7()[0]
v8["efforts"].update({"Vx": 0.0, "Vy": 0.0, "Mz": 2.0})
bords = [max(ET.verifier(x)["points"], key=lambda q: q["sigma_perp"])["point"][1] for x in (v8, relue(v8), cas("C7", C7_1, {"M": 2.0}))]
chk("RELECTURE · une note d'avant d'un C7 d'une seule face garde le SIGNE de M : la charge à 20 mm du milieu rend le gabarit sous M = 0,5 − 0,8 = −0,3 kN·m ; M > 0 tend toujours le bord y < 0",
    pres(ra["taux_max"], rb["taux_max"]) and bords == [-100.0] * 3, (ra["taux_texte"], rb["taux_texte"], bords))


def polygone(pts):
    """(A, x_G, y_G, I_x, I_y au centre) d'un polygone parcouru dans le sens trigonométrique, à la main (Green)."""
    A = Sx = Sy = Ix = Iy = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        k = x1 * y2 - x2 * y1
        A, Sx, Sy = A + k / 2, Sx + k * (x1 + x2) / 6, Sy + k * (y1 + y2) / 6
        Ix, Iy = Ix + k * (y1 * y1 + y1 * y2 + y2 * y2) / 12, Iy + k * (x1 * x1 + x1 * x2 + x2 * x2) / 12
    return A, Sx, Sy, Ix, Iy


def rentre(pts, d):
    """Le polygone rentré de d : chaque sommet à l'intersection des deux côtés voisins rentrés."""
    out, n = [], len(pts)
    for i in range(n):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[(i + 1) % n]
        a, b = (x1 - x0, y1 - y0), (x2 - x1, y2 - y1)
        na, nb = (-a[1] / math.hypot(*a), a[0] / math.hypot(*a)), (-b[1] / math.hypot(*b), b[0] / math.hypot(*b))
        ca, cb, det = na[0] * x1 + na[1] * y1 + d, nb[0] * x1 + nb[1] * y1 + d, na[0] * nb[1] - na[1] * nb[0]
        out.append(((ca * nb[1] - cb * na[1]) / det, (na[0] * cb - nb[0] * ca) / det))
    return out


# L'ONGLET d'un angle qui n'est pas droit : l'anneau [face − p ; face] d'un contour fermé vaut le polygone moins le polygone rentré de p, aire et inerties
faux = []
for nom, pts in (("losange à 60°", [(0.0, 0.0), (100.0, 0.0), (150.0, 50.0 * math.sqrt(3.0)), (50.0, 50.0 * math.sqrt(3.0))]), ("triangle 90 × 120 × 150", [(0.0, 0.0), (120.0, 0.0), (0.0, 90.0)]),
                 ("trapèze", [(0.0, 0.0), (160.0, 0.0), (110.0, 80.0), (30.0, 80.0)]), ("rectangle", [(0.0, 0.0), (100.0, 0.0), (100.0, 60.0), (0.0, 60.0)])):
    for p_ in (3.0, 5.0, 8.0):
        c_ = cas("C8", {"elements": [dict(CF.ELEMENT_SEGMENT, nom=f"côté {i + 1}", x1=a[0], y1=a[1], x2=b[0], y2=b[1], a=p_, cote=1, soudure="partielle", passe="contour")
                                     for i, (a, b) in enumerate(zip(pts, pts[1:] + pts[:1]))], "tA": 20.0, "tB": 20.0}, {"N": 50.0})
        lu, dehors, dedans = ET.verifier(c_).get("proprietes") or {}, polygone(pts), polygone(rentre(pts, p_))
        A, Sx, Sy, Ix, Iy = (u - v for u, v in zip(dehors, dedans))
        att = (A, Sx / A, Sy / A, Ix - Sy * Sy / A, Iy - Sx * Sx / A)
        if not all(pres(u, v, 1e-9) for u, v in zip((lu.get(k) for k in ("A_w", "xG", "yG", "Ix", "Iy")), att)):
            faux.append((nom, p_, lu, att))
chk("RELECTURE · la bande d'un contour fermé à 60°, d'un triangle, d'un trapèze (p 3, 5, 8) : l'aire, le centre et les inerties de l'anneau à 10⁻⁹, le métal de chaque coin compté une fois", not faux, faux[:2])


# ====================================================================== bilan
print(f"\nDurée : {time.time() - T0:.1f} s")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("  -", n, "|", str(i)[:300])
sys.exit(1 if KO else 0)
