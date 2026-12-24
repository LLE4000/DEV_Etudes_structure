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


# ====================================================================== bilan
print(f"\nDurée : {time.time() - T0:.1f} s")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("  -", n, "|", str(i)[:300])
sys.exit(1 if KO else 0)
