# -*- coding: utf-8 -*-
"""Soudures — les corrections de l'AUDIT du 28/11/2026, une section par constat, chaque contrôle sur un cas chiffré avec
l'ANCIEN résultat (avant la correction) et le NOUVEAU écrits dans son intitulé. Chaque section rougit quand on retire sa
correction (essai fait sur une copie des fichiers, consigné dans docs/acier/SOUDURES.md § 10).

Les défauts non conservatifs d'abord (SDR-01 : la pénétration partielle en T posée sur la face du plat ; SDR-02 : le
recouvrement trop long, βLw = 0 ; SDR-03 : une pénétration plus profonde que la pièce ; SDR-04 : la face intérieure des
semelles à travers l'âme ; SDR-07 : l'espacement des tronçons au-delà de 12 t), puis les autres (SDR-09 à SDR-19).

    /usr/bin/python3.12 tests/test_audit_soudures.py
"""
import copy
import json
import math
import os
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
from acier.soudures import affichage as AF  # noqa: E402
from acier.soudures import formules as FO  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures.groupe import Groupe  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO = [], []
LIM_DIR = 360.0 / (0.8 * 1.25)            # S235 : f_u/(β_w·γM2)
LIM_PERP = 0.9 * 360.0 / 1.25             # S235 : 0,9·f_u/γM2


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def pres(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def cas(cfg, params=None, efforts=None, methode=None):
    c = ET.nouveau_cas(cfg)
    c["params"].update(params or {})
    c["efforts"].update(efforts or {})
    c["methode"].update(methode or {})
    return c


def verif(cfg, params=None, efforts=None, methode=None):
    return ET.verifier(cas(cfg, params, efforts, methode))


def etat(cfg, params=None, efforts=None):
    e = S.nouvel_etat()
    ET.changer_config(e["cas"][0], cfg)
    e["cas"][0]["params"].update(params or {})
    e["cas"][0]["efforts"].update(efforts or {})
    return S.normaliser(e)


def smax(r):
    return max(abs(p["sigma_perp"]) for p in r["points"])


def texte_pdf(pdf: bytes, page=None) -> str:
    """Le texte de la note (NA4 4/7, le test SUIT la note A3 : la garde, puis les pages du cas) ; ``page`` : une page."""
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return d[page].get_text() if page is not None else "\n".join(p.get_text() for p in d)


def serre(s: str) -> str:
    return "".join(s.replace(" ", " ").split())


def note_de(c) -> bytes:
    return NT.generer_note(ET.nouvel_etat(), c, {})


# ====================================================================== SDR-01 — pénétration partielle en T : la bande DANS le plat
print("\n=== SDR-01 — jonction en T à pénétration partielle : la gorge dans l'épaisseur du plat, pas sur sa face ===")
P01 = {"l": 200, "tB": 10, "tA": 12, "jonction": "partielle", "renfort": 0}
r = verif("C2", dict(P01, p=4), {"N": 40, "M": 1})
I_bande = 2 * 200 * (5 ** 3 - 1 ** 3) / 3                    # deux bandes [1 ; 5] mm : 2·l·((t/2)³ − (t/2 − p)³)/3
s_max = 40e3 / 1600 + 1e6 * 5 / I_bande                       # fibre extrême, la face du plat
chk("SDR-01 · C2 l 200, t_B 10, p 4 des deux faces, N 40, M 1 — avant : I_x = 40 000 mm⁴ (gorges à la face, 2·p·l·(t/2)²), "
    "η = 57,9 % ; après : I_x = 16 533 mm⁴ (la bande [t/2 − p ; t/2]), |σ⊥|max = 327,4 N/mm² à la face, η = 126,3 %",
    pres(r["proprietes"]["Ix"], I_bande, 1e-9) and pres(smax(r), s_max, 1e-9) and pres(r["taux_max"], s_max / LIM_PERP, 1e-9)
    and r["statut"] == ET.NOK, (r["proprietes"]["Ix"], smax(r), r["taux_max"]))
chk("SDR-01 · même cas : UNE soudure de gorge p = 4 par face (deux chaînes « cordon 1 » / « cordon 2 », l = l_eff = 200), A_w = 2·p·l = 1 600 mm² "
    "— sous N seul, σ⊥ = N/(2·p·l) = 25,0 N/mm² comme avant",
    [(c["nom"], c["a"], c["l"], c["l_eff"], c["segments"]) for c in r["chaines"]] == [("cordon 1", 4.0, 200.0, 200.0, 1), ("cordon 2", 4.0, 200.0, 200.0, 1)]
    and pres(r["proprietes"]["A_w"], 1600.0, 1e-9) and pres(smax(verif("C2", dict(P01, p=4), {"N": 40, "M": 0})), 25.0, 1e-9), r["chaines"])
bornes = []
for p in (3.0, 3.5, 4.0, 4.5, 4.99):                          # (p < 3 mm : gorge sous le minimum, la soudure ne compte pas)
    rp = verif("C2", dict(P01, p=p), {"N": 0, "M": 1})
    bornes.append((p, rp["proprietes"]["Ix"]))
chk("SDR-01 · borne physique : pour p de 3 à 4,99 mm, I_x(partielle) ≤ l·t³/12 = 16 667 mm⁴ (le métal fondu est DANS le plat) — "
    "avant : 30 000 mm⁴ à p = 3, 49 900 mm⁴ à p = 4,99, trois fois le plat",
    all(ix <= 200 * 10 ** 3 / 12 + 1e-6 for _, ix in bornes), bornes)
r499, r5 = verif("C2", dict(P01, p=4.99), {"N": 40, "M": 1}), verif("C2", dict(P01, p=5.0), {"N": 40, "M": 1})
chk("SDR-01 · continuité avec la règle du T : |σ⊥|max à p = 4,99 = celui de la section pleine à p = 5 (320 N/mm²) à 1 % près — "
    "avant : 120 N/mm² (η 46,4 %) contre 320 (η 136,2 %)",
    pres(smax(r499), 320.0, 0.01) and pres(smax(r5), 320.0, 1e-9) and r5["pleine"], (smax(r499), smax(r5)))
r6 = verif("C6", {"profil": "CHS 48.3x3.2", "jonction": "partielle", "p": 3, "renfort": 0}, {"N": 0, "Vz": 0, "Vy": 0, "My": 0.5, "Mz": 0, "T": 0})
R = 48.3 / 2
s_anneau = 0.5e6 * R / (math.pi * (R ** 4 - (R - 3) ** 4) / 4)
chk("SDR-01 · C6 CHS 48,3 × 3,2 (taille de garde-corps), p 3, M_y 0,5 kN·m — avant : σ = 92,3 N/mm² (gorge sur le pourtour extérieur) ; "
    "après : la couronne [r − p ; r] de la paroi, σ = M·R/I_couronne = 109,8 N/mm² à la discrétisation près (24 cordes, 2 %)",
    pres(smax(r6), s_anneau, 0.02) and len(r6["chaines"]) == 1 and pres(r6["chaines"][0]["a"], 3.0), (smax(r6), s_anneau))
e01 = etat("C2", dict(P01, p=3), {"N": 40, "M": 1})
info = S._info_role(e01["cas"][0], ET.verifier(e01["cas"][0]), "gorge-p")
cand = {c["valeur"]: c["taux"] for c in S.candidats_gorge(e01["cas"][0], info) if c["taux"] is not None}
chk("SDR-01 · le sélecteur de pénétration du même T (N 40, M 1) — avant : p = 3 « tient » à 77,2 %, p = 4 à 57,9 %, ★ p = 3 ; "
    "après : p = 3 → 136,5 %, p = 4 → 126,3 %, aucune « plus petite pénétration qui tient »",
    pres(cand[3.0], 1.3651, 1e-3) and pres(cand[4.0], 1.2632, 1e-3) and S.gorge_optimale(e01["cas"][0], info) is None, cand)
subs = [s for r_ in (r, r6) for s in FO.toutes(r_)["groupe"] + FO.toutes(r_)["point"] + FO.toutes(r_)["critere"]]
chk("SDR-01 · les formules de ces cas (trois lignes de bande par face) se ré-évaluent toutes (formules.verifier)",
    subs and all(FO.verifier(s)[0] for s in subs), [FO.rendre(s) for s in subs if not FO.verifier(s)[0]][:2])

# ====================================================================== SDR-02 — recouvrement trop long : βLw ≤ 0
print("\n=== SDR-02 — recouvrement très long (L_rec ≥ 900·a) : βLw = 0, refus nommé au lieu d'un « ok » NaN ===")
for L, a in ((4500, 5), (2700, 3)):
    r = verif("C1", {"L_rec": L, "a": a})
    chk(f"SDR-02 · C1 L_rec {L}, a {a} (L_j = 900·a) — avant : statut « ok », taux NaN, « βLw = 0.000 appliqué » ; après : REFUS nommé "
        "« recouvrement trop long … §4.11 »", r["statut"] == ET.REFUS and r["taux_max"] is None
        and any(m.startswith("Refus") and "trop long" in m and "§4.11" in m for m in r["messages"]), r["messages"])
r = verif("C1", {"L_rec": 4499, "a": 5})
chk("SDR-02 · C1 L_rec 4 499 : βLw = 2,7·10⁻⁴, NOK à 3 183 % — avant comme après", r["statut"] == ET.NOK and pres(r["taux_max"], 31.8345, 1e-4), r["taux_max"])
# (03/12/2026) le statut se lit sur les contrôles (acier/soudures/controles.py) : un taux non fini y DÉPASSE toujours
chk("SDR-02 · un taux NaN n'est jamais « ok » : controles.depasse(NaN) — avant (etat._statut) : « ok » ; après : dépassé, « non conforme »",
    CT.depasse(float("nan")) and CT.depasse(float("inf")) and CT.statut(CT.resistance([{"cordon": "c", "position": "haut", "taux": float("nan"),
                                                                                       "critere": "σ_c", "pleine": False}], {}), True) == ET.NOK)
try:
    out = S.resultat(etat("C1", {"L_rec": 4500}))
    ecran = ("Calcul impossible" in out["resultat"] and "trop long" in out["resultat"], out["resume"]["niveau"])
except Exception as x:                       # noqa: BLE001 — l'ancien écran levait ValueError
    ecran = (False, repr(x))
chk("SDR-02 · l'écran du site sur L_rec 4 500 — avant : ValueError « invalid literal for int() … '—' » ; après : « Calcul impossible », "
    "la raison écrite, résumé de niveau « x »", ecran == (True, "x"), ecran)
e2 = etat("C1", {"L_rec": 120})
e2["cas"].append(copy.deepcopy(e2["cas"][0]))
e2["cas"][1]["nom"] = "long"
e2["cas"][1]["params"]["L_rec"] = 4500.0
e2["actif"] = 0
try:
    out2 = S.resultat(S.normaliser(e2))
    # (07/12/2026, RS5 — le test SUIT la disposition « phrase » : plus de bandeau de statut ; le statut de la NOTE, celui
    #  de son cas le plus grave, est celui du résumé, que l'établi montre sur la note)
    statut2 = re.sub(r"<[^>]+>", "", out2["statut_html"]) + " " + str(out2["resume"].get("statut"))
except Exception as x:                       # noqa: BLE001
    statut2 = repr(x)
chk("SDR-02 · une note de deux cas (le sain ouvert, le trop long à côté) — avant : statut de la note « Conforme » ; après : « Calcul impossible »",
    "Calcul impossible" in statut2 and "Conforme" not in statut2, statut2)
chk("SDR-02 · un nombre non fini à côté d'une formule s'écrit « — » (_fr_moteur) — avant : ValueError",
    S.SM._fr_moteur(float("nan"), 1) == "—" and S.SM._fr_moteur(float("inf"), 0) == "—" and S.SM._fr_moteur(490.5, 0) == "491")
try:
    pdf = S.telecharger(etat("C1", {"L_rec": 4500}), "note_pdf", {"nom": "x"})
    note_ok = isinstance(pdf, dict) and pdf.get("type") == "application/pdf"
except Exception as x:                       # noqa: BLE001
    note_ok = repr(x)
chk("SDR-02 · la note PDF du recouvrement trop long — avant : ValueError « cannot convert float NaN to integer » ; après : produite (CALCUL IMPOSSIBLE)",
    note_ok is True, note_ok)

# ====================================================================== SDR-03 — p ≤ t
print("\n=== SDR-03 — une pénétration ne dépasse pas l'épaisseur ; p = t d'une face est une pleine pénétration ===")
r = verif("C7", {"penetration": "partielle", "deux_faces": False, "p": 16}, {"N": 200})
chk("SDR-03 · C7 b 150, t 12, une face, p 16 — avant : accepté, η = 32,2 % ; après : REFUS « p ≤ t »",
    r["statut"] == ET.REFUS and any("p ≤ t" in m for m in r["messages"]), r["messages"])
r, rp = verif("C7", {"penetration": "partielle", "deux_faces": False, "p": 12}, {"N": 200}), verif("C7", {"penetration": "pleine"}, {"N": 200})
chk("SDR-03 · C7 une face, p 12 = t, N 200 — avant : 42,9 % (critère du cordon, plus fort que la pleine) ; après : 47,3 % = la pleine pénétration (f_y), note §4.7.1",
    r["pleine"] and pres(r["taux_max"], rp["taux_max"], 1e-12) and pres(r["taux_max"], 200e3 / 1800 / 235, 1e-9)
    and any("traverse la pièce" in m and "§4.7.1" in m for m in r["messages"]), (r["taux_max"], r["messages"][:1]))
ef6 = {"N": 200, "Vz": 0, "Vy": 0, "My": 0, "Mz": 0, "T": 0}
r, rp = verif("C6", {"jonction": "partielle", "p": 5}, ef6), verif("C6", {"jonction": "pleine"}, ef6)
# (03/12/2026, constat 3 du cahier — le harnais suit : 45,853 % avec les coins en 4 cordes et une ligne moyenne ; les coins
# exacts et la paroi en trois anneaux de Simpson : N/(t·[4·(b − 2r_e) + 2π·(r_e − t/2)])/f_y, r_e = 7,5 mm → 45,828 %)
taux_shs = 200e3 / (5 * (4 * (100 - 2 * 7.5) + 2 * math.pi * (7.5 - 2.5))) / 235
chk("SDR-03 · C6 SHS 100 × 100 × 5, p 5 = t, N 200 — avant : 39,9 % ; après : 45,8 % = la pleine pénétration (coins exacts) ; p 8 > t : REFUS (avant 16,6 % à p 12)",
    pres(r["taux_max"], rp["taux_max"], 1e-12) and pres(r["taux_max"], taux_shs, 1e-12) and verif("C6", {"jonction": "partielle", "p": 8}, ef6)["statut"] == ET.REFUS,
    (r["taux_max"], rp["taux_max"], taux_shs))
r, rp = verif("C3", {"jonction": "partielle", "p": 10, "deux_cordons": False}, {"V": 60}), verif("C3", {"jonction": "pleine"}, {"V": 60})
chk("SDR-03 · C3 une face, p 10 = t, V 60 — avant : 52,1 % ; après : 61,6 % = la pleine pénétration",
    pres(r["taux_max"], rp["taux_max"], 1e-12) and pres(r["taux_max"], 0.61555, 1e-4), (r["taux_max"], rp["taux_max"]))
chk("SDR-03 · deux faces, p 11 > t = 10 (C2), et semelles d'un IPE 200 en face extérieure p_f 14 > t_f 8,5 (C5) — avant : acceptés ; après : REFUS",
    verif("C2", {"jonction": "partielle", "p": 11})["statut"] == ET.REFUS
    and verif("C5", {"jonction_semelles": "partielle", "semelles": "extérieur", "p_f": 14})["statut"] == ET.REFUS)
out = S.resultat(etat("C7", {"penetration": "partielle", "deux_faces": False, "p": 5}, {"N": 600}))
chk("SDR-03 · l'écran de C7 (une face, p 5, N 600) — avant : « La plus petite pénétration qui tient : 16 mm · 96 % » sur un plat de 12 ; "
    "après : aucune (la pleine elle-même est à 141,8 %)", "La plus petite pénétration qui tient" not in out["resultat"],
    re.findall(r"La plus petite[^<\"]*", out["resultat"]))
e3 = etat("C6", {"jonction": "partielle", "p": 4}, {"N": 800})
h3 = S.selecteur(e3, "gorge-p")
vals3 = [float(v.replace(",", ".")) for v in re.findall(r'data-choix="p = ([\d,]+) mm"', h3)]
chk("SDR-03 · le sélecteur de C6 SHS 100 × 100 × 5 (N 800) — avant : ★ p = 8 mm sur une paroi de 5 ; après : aucune ligne p > t = 5",
    vals3 and max(vals3) <= 5.0 + 1e-9, vals3)

# ====================================================================== SDR-04 — C5 : la face intérieure des semelles hors de l'âme
print("\n=== SDR-04 — C5 en pénétration partielle : la face intérieure des semelles s'arrête à t_w/2 + r ===")
r = verif("C5", {"jonction_semelles": "partielle", "p_f": 3}, {"N": 0, "Vz": 0, "Vy": 0, "My": 30, "Mz": 0, "T": 0})
inte = [c for c in r["chaines"] if " int." in c["nom"]]
xs = sorted({round(abs(x), 1) for c in r["cordons"] if " int." in c["chaine"] for x in (c["p1"][0], c["p2"][0])})
chk("SDR-04 · IPE 200, p_f 3, M_y 30 — avant : deux cordons intérieurs de 100 mm (−50 → 50, à travers l'âme et les congés), η = 84,5 % ; "
    "après : quatre de 35,2 mm (|x| de 14,8 à 50), η = 95,2 %",
    len(inte) == 4 and all(pres(c["l"], 35.2, 1e-9) for c in inte) and xs == [14.8, 50.0] and pres(r["taux_max"], 0.95219, 1e-4),
    ([(c["nom"], c["l"]) for c in inte], xs, r["taux_max"]))
r = verif("C5", {"jonction_semelles": "partielle", "p_f": 3, "renfort_f": 3}, {"N": 0, "Vz": 0, "Vy": 0, "My": 30, "Mz": 0, "T": 0})
chk("SDR-04 · avec renfort (p_f 3 + a_r 3, gorge 6) : les segments intérieurs de 35,2 mm < 6a = 36 ne comptent pas — avant : un cordon de 100 mm "
    "à travers l'âme, η = 47,7 % ; après : exclus et nommés, η = 80,3 %",
    any("int." in m and "ne compte pas" in m for m in r["messages"]) and pres(r["taux_max"], 0.8028, 1e-3), (r["taux_max"], r["messages"][:2]))

# ====================================================================== SDR-07 — espacement : 12 t en compression ou cisaillement
# (03/12/2026, constat 4 du cahier) les limites de la fig. 4.1 visent les éléments composés : au-delà, un CONTRÔLE « détail à vérifier »
# (le statut le dit : « à vérifier »), plus un « DÉPASSÉ » dans un message que le statut ignorait
print("\n=== SDR-07 — espacement des tronçons : les deux limites (12 t en compression ou cisaillement, 16 t en traction), « détail à vérifier » ===")
r = verif("C2", {"l": 250, "troncons": {"n": 2, "l": 50}}, {"N": 0, "Va": 50, "Vp": 0, "M": 0})
m7 = next(m for m in r["messages"] if "discontinue" in m)
c7 = next(c for c in r["controles"] if c["cle"].startswith("espacement"))
chk("SDR-07 · C2 l 250, 2 tronçons de 50 (espacement 150 mm, t = 10) — avant (28/11) : « DÉPASSÉ en compression ou en cisaillement » ; après "
    "(03/12) : le message dit « 12 t = 120 en compression ou cisaillement », le contrôle « au-delà de 120 mm … admis en traction seule », à vérifier",
    "12 t = 120 en compression ou cisaillement" in m7 and "DÉPASSÉ" not in m7 and c7["etat"] == "a_verifier"
    and "au-delà de 120 mm (compression ou cisaillement), admis en traction seule" in c7["texte"] and r["statut"] == ET.A_VERIFIER, (m7, c7))
r = verif("C2", {"l": 270, "troncons": {"n": 2, "l": 50}}, {"N": 50, "Va": 0, "Vp": 0, "M": 0})
c7b = next(c for c in r["controles"] if c["cle"].startswith("espacement"))
r = verif("C2", {"l": 200, "troncons": {"n": 2, "l": 50}}, {"N": 50, "Va": 0, "Vp": 0, "M": 0})
c7c = next(c for c in r["controles"] if c["cle"].startswith("espacement"))
chk("SDR-07 · espacement 170 > 16 t = 160 : « au-delà de 160 mm (traction) comme de 120 mm » (avant : « — DÉPASSÉ ») ; espacement 100 ≤ 12 t : « ok »",
    c7b["etat"] == "a_verifier" and "au-delà de 160 mm (traction) comme de 120 mm" in c7b["texte"] and c7c["etat"] == "ok", (c7b["texte"][-90:], c7c["etat"]))
t7 = " ".join(texte_pdf(note_de(cas("C2", {"l": 250, "troncons": {"n": 2, "l": 50}}, {"N": 0, "Va": 50, "Vp": 0, "M": 0}))).split())
chk("SDR-07 · la conclusion de la note (espacement 150) — avant : « … §4.3.2.2 : à revoir. » sous une pastille CONFORME ; après : pastille "
    "« À VÉRIFIER », « À vérifier : … au-delà de la fig. 4.1, détail à vérifier »",
    "À vérifier :" in t7 and "fig. 4.1, détail à vérifier" in t7 and "À VÉRIFIER" in t7 and "à revoir" not in t7, t7[-300:])

# ====================================================================== SDR-09 — C7 : le sens de M
print("\n=== SDR-09 — C7 : l'aide du moment dit le bord que le moteur tend ===")
r = verif("C7", None, {"N": 0, "V": 0, "M": 10})
bas = [p for p in r["points"] if p["position"] == "bas"][0]
aide_M = next(x[3] for x in CF.EFFORTS["C7"] if x[0] == "M")
chk("SDR-09 · C7 M 10 : σ⊥ = +222,2 N/mm² (traction) au point « bas », y = −75 ; l'aide — avant : « > 0 : tend le bord y > 0 » ; après : « y < 0, en bas du dessin »",
    bas["sigma_perp"] > 0 and bas["point"][1] < 0 and "y < 0" in aide_M and "y > 0" not in aide_M, aide_M)

# ====================================================================== SDR-11 — la note d'un SHS par quatre tronçons
print("\n=== SDR-11 — la note PDF d'un SHS par quatre tronçons tient dans sa page ===")
e11 = etat("C6", {"troncons": {"n": 4, "l": 40}})
try:
    d11 = S.telecharger(e11, "note_pdf", {"nom": "x"})
    ok11 = isinstance(d11, dict) and d11.get("type") == "application/pdf"
except ValueError as x:
    ok11 = str(x)[:120]
p11 = NT.generer_note(ET.nouvel_etat(), e11["cas"][0], {})
# (NA4 4/7, suit la note A3 : une page de calcul, rangée par le kit — avant, la note « à la main » et sa taille « normale »)
chk("SDR-11 · C6 SHS 100 × 100 × 5 par 4 tronçons de 40 — avant : refusée, « ne tient pas dans sa mise en page (page 1, colonne 576 : 7 pt) » ; "
    "après : produite, sans débordement, sur une page de calcul", ok11 is True and not NT.derniers_avertissements
    and NT.derniers_rendus[0].note.pages == 1, (ok11, NT.derniers_avertissements, NT.derniers_rendus[0].note.pages))
t11 = " ".join(texte_pdf(p11).split())
r11 = ET.verifier(e11["cas"][0])
# (NA4 4/7, suit la note A3 : le tableau des cordons donne chaque tronçon et son taux à son point le plus chargé — l'annexe A1 de
#  tous les points n'existe plus ; avant, en RS5 : « A1 TOUS LES POINTS VÉRIFIÉS », poursuivie sur une page de suite)
manque11 = [c["nom"] for c in r11["cordons"] if c["nom"] not in t11 or AF.taux_texte(c["taux"]) not in t11]
chk(f"SDR-11 · la note tient ; le tableau des cordons donne les {len(r11['cordons'])} tronçons et leur taux", not manque11, manque11)

# ====================================================================== SDR-12 — l'écriture de la note
print("\n=== SDR-12 — l'écriture de la note PDF : carrés de négatifs, décimales, taux, titres, en-tête ===")
# (07/12/2026, RS5 — suit la note « à la main » : les mêmes règles d'écriture, la note neuve les tient — le carré d'un négatif entre
#  parenthèses, une grandeur reprise dans une formule avec les décimales de sa ligne (deux, comme la carte), le max des taux en
#  pourcentage, des titres entiers, les indices sans souligné ; le cartouche d'avant est devenu le bandeau (la phrase entière)
#  et l'annexe A2 (l'acier de référence entier))
# (NA4 4/7, le test SUIT la note A3 — les mêmes règles d'écriture, au gabarit des notes acier : les valeurs remplacées de chaque
#  ligne écrites à quatre chiffres significatifs, une grandeur reprise comme sa ligne l'imprime ; deux vérifications pour la
#  méthode directionnelle (la comparaison et le plafond de σ⊥), chacune son taux, au lieu de « η = max(ηc ; η⊥) » ; les titres
#  des chapitres ; l'acier de référence dans les hypothèses ; la page du cas suit la garde)
# (02/01/2027, le test SUIT « les données, puis les résolutions dans l'ordre » : celle qui décide, le tableau de toutes, le détail des
#  autres ; les mots de la phrase de l'écran sont les données, sous le dessin ; les lectures des autres méthodes à l'écran seul)
p3 = note_de(cas("C3"))
t1 = " ".join(texte_pdf(p3, 1).replace("\u202f", " ").split())
chk("SDR-12 · note C3 : « |q| = √(qx² + qy² + qz²) = √(0² + (−157,9)² + 747,9²) » — avant : « −157,9² » (se lit −(157,9²)), comme l'écran du site",
    "√(0² + (−157,9)² + 747,9²)" in t1 and "+ −157,9²" not in t1, t1[t1.find("|q|"):t1.find("|q|") + 160])
# (NA4 7/7, suit la note : la projection écrite depuis q et le repère du cordon, « τ∥ = (qx·ex + qy·ey + qz·ez)/a »)
tau_ = re.search(r"τ∥ = \(qx·ex \+ qy·ey \+ qz·ez\)/a = \([^=]*\)/5 = ([−\d,]+) N/mm²", t1)
chk("SDR-12 · σc reprend τ∥ comme sa ligne l'imprime : « τ∥ = (qx·ex + qy·ey + qz·ez)/a = (…)/5 = 31,58 N/mm² », « √(105,8² + 3 × "
    "(105,8² + 31,58²)) »",
    tau_ is not None and f"3 × (105,8² + {tau_.group(1)}²)) = 218,5 N/mm²" in t1, (tau_.group(0) if tau_ else None))
ix_, iy_ = (re.search(nom_ + r" = Σ [^=]*= [^=]*= ([\d,]+) cm⁴", t1) for nom_ in ("Ix", "Iy"))
chk("SDR-12 · J reprend Ix et Iy comme leurs lignes les impriment : « J = Ix + Iy = 571,6 + 4,75 = 576,3 cm⁴ »",
    ix_ is not None and iy_ is not None and f"J = Ix + Iy = {ix_.group(1)} + {iy_.group(1)} = 576,3 cm⁴" in t1,
    (ix_ and ix_.group(1), iy_ and iy_.group(1)))
chk("SDR-12 · deux vérifications, chacune son taux — « η = σc/(fu/(βw·γM2)) = 218,5/360 = 60,7 % » et « η = max(σ⊥ ; 0)/(0,9·fu/γM2) = "
    "105,8/259,2 = 40,8 % » ; aucune fraction pour un taux (avant : « max(0,6069, 0,4081) »)",
    "η = σc/(fu/(βw·γM2)) = 218,5/360 = 60,7 %" in t1 and "η = max(σ⊥ ; 0)/(0,9·fu/γM2) = 105,8/259,2 = 40,8 %" in t1 and "0,6069" not in t1)
titres = ("1Limites", "2Cordons", "3Groupedecordons", "4TransportenG", "5Forceparmmaupointquigouverne", "6Contraintesdansleplandegorge",
          "7Contraintedecomparaison", "8Vérifications", "9Contraintenormaleσ⊥")
chk("SDR-12 · titres entiers (avant : « CORDONS — gorge, longueur efficace, forc… », « … — Eurocod… »)",
    all(x in serre(t1) for x in titres) and "…" not in t1, [x for x in titres if x not in serre(t1)])
t_s, t_e = (" ".join(texte_pdf(note_de(cas("C3", None, None, m_)), 1).split()) for m_ in ({"ec": "simplifiee"}, {"mode": "els"}))
chk("SDR-12 · le texte écrit « fvw,d », « γF », « Fw,Rd » sans souligné — avant : « f_vw,d », « γ_F »",
    "fu/(√3·βw·γM2)/γF" in t_e and "Fw,Rd = fvw,d·a" in t_s and "f_vw" not in t1 + t_s + t_e and "γ_F" not in t1 + t_s + t_e)
p5, p7 = note_de(cas("C5")), note_de(cas("C7"))
c5, a7 = " ".join(texte_pdf(p5, 1).split()), " ".join(texte_pdf(p7, 1).split())
# (NA5 4/4, le test SUIT la décision du 13/12/2026 : les moments de toutes les notes acier en « kNm », la règle du kit
#  ``developpement.unites`` ; l'écran garde « kN·m »)
from acier.note_a3.developpement import unites as _unites_a3  # noqa: E402
chk("SDR-12 · note C5 : la phrase entière, une donnée par ligne (« semelles a 5 · âme a 4 », « Vz +60 kN · My +30 kNm »…) ; le titre ne redit pas "
    "la pièce que le nom du cas dit déjà — avant, le cartouche : « â… »",
    all(_unites_a3(x) in c5 for x in ("Dimensions IPE 200 · platine 15", "Cordons semelles a 5 · âme a 4", "Charge Vz +60 kN · My +30 kN·m",
                                      "Méthode EC3 directionnelle", "Acier S235")) and c5.count("Platine d'about de profilé") == 1
    and "…" not in c5 and "kN·m" not in c5, c5[:300])
chk("SDR-12 · hypothèses C7 : l'acier de référence entier (nuance, pièce, épaisseur, tableau) — avant, le cartouche : « acier A S235 / B S2… »",
    "Acier de référence S235, la pièce la plus faible (pièce B, S235 de 12 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB)" in a7
    and "S2…" not in a7, a7[:300])
chk("SDR-12 · note C7 : la pièce à pleine pénétration, « Pièce soudée EN 1993-1-8 §4.7.1 », titres entiers — avant : « … — Pleine pénétra… » coupé",
    "Cequidécide·Pièceàpleinepénétration6Piècesoudée" in serre(a7) and "EN 1993-1-8 §4.7.1" in a7 and "…" not in a7)

# ====================================================================== SDR-14 — messages et aides
print("\n=== SDR-14 — messages et aides : le cordon nommé, l'excentricité dite, βLw écrit, le sens de V ===")
r = verif("C8", {"elements": [{"type": "segment", "x1": 0, "y1": 0, "x2": 0, "y2": 0, "a": 5}]})
chk("SDR-14 · C8, un segment P1 = P2 — avant : « Refus : vecteur nul » ; après : « Refus : cordon 1 : longueur nulle (P1 = P2) »",
    r["statut"] == ET.REFUS and "Refus : cordon 1 : longueur nulle (P1 = P2)" in r["messages"], r["messages"])
r = verif("C2", {"deux_cordons": False}, {"N": 40, "Va": 0, "Vp": 0, "M": 0})
chk("SDR-14 · C2 d'une seule face, N 40, M 0 — avant : « … pas d'inertie pour M_x (flexion autour de son propre axe) » ; après : le moment "
    "dit (M_x = −0,20 kN·m, l'effort à t/2), §4.12, « souder les deux faces »",
    any("M_x = −0,20 kN·m" in m and "t/2" in m and "§4.12" in m and "souder les deux faces" in m for m in r["messages"]), r["messages"])
# (lot DH, étape 4, P8 — reliquat 40) la NOTE écrit ce moment en ligne, « Mx = −0,20 kNm », comme ses symboles (« Mz,G »)
# — l'écran l'écrit Mₓ (``api_web/soudures._texte_indices``) ; jamais « M_x » ; mutation : ``note_calcul.ecrire`` neutre → rouge
from acier.soudures import note_calcul as _NC40  # noqa: E402
_c40 = cas("C2", {"deux_cordons": False}, {"N": 40, "Va": 0, "Vp": 0, "M": 0})
_t40 = " ".join(texte_pdf(note_de(_c40), 1).split())
_ecrire40 = _NC40.ecrire
_NC40.ecrire = lambda texte: texte
try:
    _m40 = " ".join(texte_pdf(note_de(_c40), 1).split())
finally:
    _NC40.ecrire = _ecrire40
chk("reliquat 40 · la note de C2 d'une seule face écrit « Mx = −0,20 kNm » (en ligne, comme « Mz,G »), jamais « M_x » ; "
    "mutation (l'écriture neutre) → « M_x » revient",
    "Mx = −0,20 kNm" in _t40 and "M_x" not in _t40 and "M_x = −0,20" in _m40, _t40[:200])
r = verif("C1", {"L_rec": 1000, "frontaux": 0})
fp = FO.point(r, r["gouvernant"])
# (lot DH, étape 5, S3 point 7 — la suite SUIT : un résultat de formule garde trois chiffres utiles, « 43,3 N/mm », avant « 43 »)
chk("SDR-14 · C1 L_rec 1 000 (βLw = 0,933) — avant : « |f| = √(43,29² + 0² + 0²) » sans βLw (a·N/A_w = 40,40) ; après : « |f|₁ = √(40,4² …) = 40,4 », "
    "puis « |f| = |f|₁/β_Lw = 40,4/0,933 = 43,3 N/mm », chaque ligne ré-évaluée",
    # (24/12/2026, SOUD-16) βLw s'écrit avec sa formule, entre les deux : « 1,2 − 0,2 × 1 000/(150 × 5) = 0,933 »
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : une formule sépare ses milliers, « 1 000/(150 × 5) », part E3b)
    [s.nom for s in fp[:3]] == ["|f|₁", "β_Lw", "|f|"] and "1,2 − 0,2 × 1\u202f000/(150 × 5) = 0,933" in FO.rendre(fp[1])
    and "40,4/0,933 = 43,3 N/mm" in FO.rendre(fp[2]) and all(FO.verifier(s)[0] for s in fp),
    [FO.rendre(s) for s in fp[:3]])
aides = {x[0]: x[3] for x in CF.EFFORTS["C5"]}
chk("SDR-14 · C5 : l'aide de V_z dit son sens positif — avant : « Cisaillement selon l'âme (axe fort). » ; après : « … > 0 vers le haut du dessin »",
    "> 0 vers le haut du dessin" in aides["Vz"] and "> 0 vers la droite du dessin" in aides["Vy"], aides["Vz"])
r = verif("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": -50, "ang1": 0, "ang2": 360, "a": 5, "cote": 1}]})
chk("SDR-14 · C8, un arc de rayon −50 — avant : accepté (le même cercle, η 44,7 %) ; après : REFUS « rayon … un arc a un rayon positif »",
    r["statut"] == ET.REFUS and any("arc 1 : rayon r = −50 mm" in m for m in r["messages"]), r["messages"])

# ====================================================================== SDR-15 — documentation
print("\n=== SDR-15 — documentation : la note PDF est sur le site ; la convention de n_t ===")
site = open("docs/acier/SOUDURES_SITE.md", encoding="utf-8").read()
etude = open("docs/acier/SOUDURES_ETUDE.md", encoding="utf-8").read()
chk("SDR-15 · SOUDURES_SITE — avant : « Jamais note.py (reportlab) », « la note PDF (hors périmètre du site : bouton grisé) » ; après : la note faite par le générateur validé",
    "Jamais `note.py`" not in site and "hors périmètre du site : bouton grisé" not in site and "api_web/note_cas.py" in site)
chk("SDR-15 · SOUDURES_ETUDE §2.1 — avant : « n_t = (u_A − u_B)/√2 » ; après : « n_t = (u_B − u_A)/√2 » (P-12)",
    "**n_t = (u_A − u_B)/√2**" not in etude and "**n_t = (u_B − u_A)/√2**" in etude)

# ====================================================================== SDR-18 — le sélecteur de tube
print("\n=== SDR-18 — le sélecteur de tube de C6 : la géométrie d'un cordon et les propriétés d'un groupe calculées une fois ===")
# (03/12/2026 — le harnais suit : le premier cordon d'un SHS est un coin, un ARC exact dont le repère tourne ; un côté droit
# est un segment, qui garde ses vecteurs)
c = next(c for c in CF.construire("C6", copy.deepcopy(CF.PARAMS_DEFAUT["C6"]), CF.EFFORTS_DEFAUT["C6"])["cordons"] if not c.est_arc)
chk("SDR-18 · un cordon garde ses vecteurs (e_a, n_t, t_⊥, longueur) — avant : recalculés à chaque lecture (186 tubes × 300 lignes de gorge)",
    c.e_a is c.e_a and c.n_t is c.n_t and c.t_perp is c.t_perp and not c.e_a.flags.writeable)
g = Groupe(CF.construire("C6", copy.deepcopy(CF.PARAMS_DEFAUT["C6"]), CF.EFFORTS_DEFAUT["C6"])["cordons"])
appels = []
vrai = Groupe._proprietes if hasattr(Groupe, "_proprietes") else None
if vrai is not None:
    Groupe._proprietes = lambda self: appels.append(1) or vrai(self)
try:
    g.proprietes()
    g.forces(CF.construire("C6", copy.deepcopy(CF.PARAMS_DEFAUT["C6"]), CF.EFFORTS_DEFAUT["C6"])["efforts"])
finally:
    if vrai is not None:
        Groupe._proprietes = vrai
chk("SDR-18 · les propriétés d'un groupe se calculent une fois, ``forces`` les relit — avant : deux fois par vérification", vrai is not None and len(appels) == 1, appels)
e18 = etat("C6")
S.selecteur(e18, "profil", ["CHS"])
t0 = time.process_time()
h18 = S.selecteur(e18, "profil", ["CHS"])
duree = time.process_time() - t0
chk(f"SDR-18 · sélecteur [CHS] de C6 (186 tubes recalculés) — avant : 2,3 s mesurées sur cette machine ; après : {duree:.2f} s (≤ 2 s de "
    "calcul)", duree <= 2.0 and h18.count('class="pk-row') >= 150, duree)

# ====================================================================== SDR-10 — l'alias « S355 (fu 490) »
print("\n=== SDR-10 — « S355 (fu 490) » dit la ligne de l'ANB qu'il suit (f_u = 470) ===")
r = verif("C3", {"nuance_A": "S355 (fu 490)", "nuance_B": "S355 (fu 490)"})
chk("SDR-10 · C3 en « S355 (fu 490) » : f_u = 470, comme S355 (la décision écrite, inchangée) ; le texte — avant : « pièce B, S355 (fu 490) de 10 mm : … » ; "
    "après : « S355 (fu 490) (lue comme S355JR) »",
    pres(r["acier"]["fu"], 470.0) and "S355 (fu 490) (lue comme S355JR)" in ET.texte_fu(r["acier"])
    and "lue comme" not in ET.texte_fu(verif("C3", {"nuance_A": "S355", "nuance_B": "S355"})["acier"]), ET.texte_fu(r["acier"]))

# ====================================================================== SDR-19 — un NaN brut dans la requête
print("\n=== SDR-19 — un NaN brut dans la requête est refusé, nommé ===")
e19 = S._etat_demo("C3")        # (07/12/2026, RS5 : la note neuve n'a plus de cas par défaut — la console C3 d'avant, posée)
brut = '{"module": "soudures", "action": "modifier", "etat": ' + json.dumps(e19) + ', "chemin": ["efforts", "V"], "valeur": NaN}'
o19 = json.loads(RT.traiter(brut))
chk("SDR-19 · « valeur »: NaN (JSON brut) — avant : {ok: false, « ValueError : invalid literal for int() … '—' »} ; après : refusé, « Nombre illisible », "
    "la note intacte (V = 60)", o19.get("ok") is True and "Nombre illisible" in (o19.get("message") or "") and o19["etat"]["cas"][0]["efforts"]["V"] == 60.0,
    {k: o19.get(k) for k in ("ok", "erreur", "message")})
chk("SDR-19 · resume.gouvernant est du texte brut, à échapper à l'affichage, comme dans tous les modules : dit dans la docstring de resume_note",
    "TEXTE BRUT" in (S.SR.resume_note.__doc__ or ""))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
