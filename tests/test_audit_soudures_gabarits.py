# -*- coding: utf-8 -*-
"""Soudures — les corrections du SECOND AUDIT (23/12/2026) : les gabarits C1 … C7, les contrôles, et la soudure du
garde-corps. Une section par constat ; l'état du constat, l'ANCIEN et le NOUVEAU résultat dans l'intitulé, le recalcul qui
fait foi écrit ici, à la main, sans le moteur ; puis la relation générale balayée sur plusieurs états. Chaque section
rougit quand on retire sa correction (mutations jouées sur une copie, consignées dans docs/acier/SOUDURES.md § 16).

    /usr/bin/python3.12 tests/test_audit_soudures_gabarits.py
"""
import copy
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

from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import controles as CT  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import personnaliser as PZ  # noqa: E402
from acier.soudures import schemas as SC  # noqa: E402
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
    S.correspondance_axes("C7", C1["params"]) == [("N", "N", 1), ("V", "V_y", 1), ("M", "M_x", -1)] and S.correspondance_axes("C7")[0] == ("N", "V_x", 1),
    S.correspondance_axes("C7", C1["params"]))


def bande_du_plan(params):
    """La bande de la soudure et les légendes de la vue en plan du kit (« wb » : la soudure)."""
    d = SC.vues(verif("C7", params, {"N": 40.0, "V": 12.0, "M": 1.5}))[0][2]
    svg = SC.svg(d, "x")
    return sorted(set(re.findall(r'class="wb"[^>]*', svg))), sorted(set(re.findall(r"(?:N|V|M) = [^<]*", svg)))


chk("SOUD-01 · le dessin garde ses pièces : la même bande et les mêmes légendes (N, V, M) en plan qu'à deux faces",
    bande_du_plan(C7_1) == bande_du_plan(dict(C7_1, deux_faces=True)) and len(bande_du_plan(C7_1)[1]) == 3, bande_du_plan(C7_1))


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
           ("C5 par défaut, âme p 4 (t_w 5,6), 2 × 40, N 200", "71,3 %", "âme : p₁ + p₂ = 8 mm ≥ t = 5,6 mm",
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


# ====================================================================== bilan
print(f"\nDurée : {time.time() - T0:.1f} s")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("  -", n, "|", str(i)[:300])
sys.exit(1 if KO else 0)
