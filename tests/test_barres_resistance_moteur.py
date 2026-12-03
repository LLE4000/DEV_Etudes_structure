# -*- coding: utf-8 -*-
"""Les MOTEURS de la rubrique « Résistance des barres » de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3,
révisions du 01/12/2026 et du 02/12/2026) : acier/tiges.py (tiges filetées), acier/dywidag.py (tiges de coffrage
DYWIDAG et MUKUSOL), beton/bibliotheque/fers.py (fers à béton HA). Chaque valeur attendue est écrite ou recalculée ICI, à part du
code (math seul) ; le tableau de contre-calcul est docs/validation/barres_resistance_2026-12-01.md (révision du 02/12/2026).

1. Le filetage ISO : d₂ = d − 0,649519·P, d₃ = d − 1,226869·P (H = √3/2·P), A_s = π/4·((d₂ + d₃)/2)² arrondie à trois
   chiffres significatifs — redonne À L'IDENTIQUE les A_s de acier/donnees/bibliotheques.json (M12 à M36) et celles de deux
   tables publiées (relevé du 01/12/2026 : blue-prints 0.8.0, ``BoltSize`` ; eurocodepy 2027.0.13, ``Athread``) pour les
   treize diamètres M8 à M36 ; le pas des diamètres communs est celui de la bibliothèque des boulons (une source).
2. Les classes du tableau 3.1 (EN 1993-1-8:2005) : f_ub = 100 × le premier nombre, f_yb = f_ub × le second / 10 — les
   sept lignes du tableau (relevé : blue-prints 0.8.0 ``Table3Dot1NominalValuesBolts``) et les quatre classes de
   bibliotheques.json ; α_v du tableau 3.4 (0,6 : 4.6, 5.6, 8.8 ; 0,5 : 4.8, 5.8, 6.8, 10.9).
3. Les résistances (tableau 3.4, γ_M2 = 1,25) : F_t,Rd = 0,9·f_ub·A_s/γ_M2 et F_v,Rd = α_v·f_ub·A_s/γ_M2 recalculées pour
   13 diamètres × 7 classes × 3 filetages (§3.6.1(3) : × 0,85 pour un filet taillé non conforme) ; une tige M12 à M36 de
   classe 4.6, 5.6, 8.8 ou 10.9 au filet roulé = le boulon de même nom, plan dans le filetage (acier/boulonnerie).
4. La vérification d'une tige (la demande : « un cas courant, un cas à la limite et un dépassement ») : M16 8.8 roulé,
   30/45 kN → η = 0,853 (courant) ; M20 8.8 roulé, 47,04/98,784 kN → interaction 1,000, vérifiée (limite) ; M20 8.8,
   F_t,Ed = F_t,Rd et F_v,Ed = 0 → traction 1,000 (limite) ; M20 8.8, 75/50 kN → interaction 1,050, dépassée — les deux
   rapports simples sous 1 ; M20 8.8 taillé non conforme, 47,04/98,784 → 1,176 (le facteur compte) ; en attente sans effort.
5. Coffrage (DYWIDAG, MUKUSOL) : chaque valeur de la brochure (p. 3) relue dans la table du moteur ; A · f_tk = 194,4 /
   345,6 / 606,7 kN (−2,3 %, −0,2 %, −0,1 % de « Max Load ») ; A · 900 ; le rapport (un constat) ; les accessoires (p. 7
   à 10 : 30, 90, 160, 250 kN ; l'accessoire gouverne la 26 FA) ; aucun cisaillement, aucune résistance ELU ; les libellés
   d'origine (« Working Load », « Max Load ») et les liens publics.
6. Fers à béton : A_s = π·Ø²/4, N_Rd = A_s·500/1,15, N_ser = A_s·500/1,5 (γ_s du bureau = le défaut des modules béton),
   N_k = A_s·500 ; BE 500 S remplit la classe B (Riva : k 1,08, A_gt 5 %) ; la barre seule (ni ancrage ni joint).
7. Les AUTRES BASES (révision du 02/12/2026) : les valeurs caractéristiques (F_Rk = γ_M2 · F_Rd ; N_k = γ_s · N_Rd) ;
   l'admissible du BUREAU — tige : F_Rd / γ_F, γ_F = 1,5 LIÉ à la règle des boulons et chevilles du module Garde-corps ;
   fer : A_s · f_yk / 1,5 (pas N_Rd / 1,5) ; et le DOMAINE du facteur 1,5, mesuré : exact pour des actions variables,
   du côté sûr avec une action permanente défavorable, non conservatif en soulèvement.
8. Mutations : chaque constante abîmée fait rougir son contrôle.

    /usr/bin/python3.12 tests/test_barres_resistance_moteur.py
"""
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import boulonnerie as BO  # noqa: E402
from acier import dywidag as DY  # noqa: E402
from acier import tiges as TF  # noqa: E402
from acier.garde_corps import membres as GCM  # noqa: E402
from beton.bibliotheque import fers as FE  # noqa: E402
from beton.poutre import entree as PE  # noqa: E402
from bois.poutre import donnees as BOIS  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


GAMMA_M2 = 1.25                    # l'ANB belge (relu à part : acier/soudures/criteres.GAMMA_M2 doit le valoir)
with open(os.path.join(RACINE, "acier", "donnees", "bibliotheques.json"), encoding="utf-8") as f:
    FICHIER = json.load(f)
BOULONS = {int(b["d"]): b for b in FICHIER["boulons"]}
CLASSES_JSON = {c["n"]: c for c in FICHIER["classes"]}
# RELEVÉ du 01/12/2026 (hors dépôt) : les sections résistantes A_s (mm²) que DEUX tables publiées donnent identiques —
# blue-prints 0.8.0 (structural_sections/fasteners/bolts.py, ``_BOLT_PARAMETERS``) et eurocodepy 2027.0.13
# (data/eurocodes.json, ``Bolts.Diameters.*.Athread``, en cm²)
AS_PUBLIEES = {8: 36.6, 10: 58.0, 12: 84.3, 14: 115.0, 16: 157.0, 18: 192.0, 20: 245.0, 22: 303.0, 24: 353.0, 27: 459.0, 30: 561.0,
               33: 694.0, 36: 817.0}
# le pas gros (ISO 261) de ces diamètres — deux tables publiées concordantes (bd-warehouse 0.4.0, BOSL2)
PAS_PUBLIES = {8: 1.25, 10: 1.5, 12: 1.75, 14: 2.0, 16: 2.0, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 33: 3.5, 36: 4.0}
# le tableau 3.1 de l'EN 1993-1-8:2005 (f_yb, f_ub, MPa) — relevé : blue-prints 0.8.0 (table_3_1.py) ; eurocodepy le
# recoupe pour 4.6, 5.6, 6.8, 8.8, 10.9
TABLEAU_31 = {"4.6": (240, 400), "4.8": (320, 400), "5.6": (300, 500), "5.8": (400, 500), "6.8": (480, 600), "8.8": (640, 800), "10.9": (900, 1000)}
# α_v, plan dans le filetage (tableau 3.4) — relevé : blue-prints 0.8.0 (table_3_4.py, ``ALPHA_V_THREADED``)
ALPHA_V_34 = {"4.6": 0.6, "4.8": 0.5, "5.6": 0.6, "5.8": 0.5, "6.8": 0.5, "8.8": 0.6, "10.9": 0.5}


# ============================================================================================ 1. le filetage ISO
print("=== 1 · Le filetage ISO : d₂, d₃, A_s")


def as_ici(d: float, P: float) -> float:
    """A_s recalculée ICI : les constantes de l'ISO 724 / ISO 898-1 écrites à six décimales, l'arrondi à trois chiffres
    significatifs fait par format."""
    d2 = d - 0.649519 * P
    d3 = d - 1.226869 * P
    x = math.pi / 4 * ((d2 + d3) / 2) ** 2
    return float(f"{x:.3g}") if x >= 100 else float(f"{x:.3g}")


chk("la gamme : M8 à M36, treize diamètres, ceux des deux tables publiées", list(TF.DIAMETRES) == sorted(AS_PUBLIEES), TF.DIAMETRES)
chk("le pas de chaque diamètre = le pas gros des deux tables publiées ; celui des diamètres communs EST celui de la bibliothèque des boulons",
    TF.PAS == PAS_PUBLIES and all(TF.PAS[d] == BO.PAS[d] for d in BO.PAS), TF.PAS)
geo = {d: TF.geometrie(d) for d in TF.DIAMETRES}
chk("d₂ = d − 0,649519·P et d₃ = d − 1,226869·P (H = √3/2·P ; d₂ = d − 0,75·H, d₃ = d − 1,25·H − H/6), à la sixième décimale des constantes",
    all(abs(g["d2"] - (d - 0.649519 * g["P"])) < 1e-6 * g["P"] and abs(g["d3"] - (d - 1.226869 * g["P"])) < 1e-6 * g["P"] for d, g in geo.items()))
chk("A_s recalculée ici (formule, trois chiffres significatifs) = A_s du moteur, pour les treize diamètres",
    all(as_ici(d, g["P"]) == g["As"] for d, g in geo.items()), {d: (as_ici(d, g["P"]), g["As"]) for d, g in geo.items()})
chk("A_s du moteur = les A_s de DEUX tables publiées (blue-prints 0.8.0, eurocodepy 2027.0.13) pour les treize diamètres",
    all(geo[d]["As"] == a for d, a in AS_PUBLIEES.items()), {d: (geo[d]["As"], a) for d, a in AS_PUBLIEES.items() if geo[d]["As"] != a})
chk("A_s du moteur = A_s de acier/donnees/bibliotheques.json, à l'identique, pour M12 à M36 (les huit boulons des assemblages)",
    all(geo[d]["As"] == float(b["As"]) for d, b in BOULONS.items()) and len(BOULONS) == 8, {d: (geo[d]["As"], b["As"]) for d, b in BOULONS.items()})
chk("l'arrondi à trois chiffres reste loin d'une moitié (le plus près : M24, 352,504 → 353) : aucun diamètre ne dépend du sens de l'arrondi",
    all(abs((g["As_exacte"] / 10 ** (math.floor(math.log10(g["As_exacte"])) - 2)) % 1 - 0.5) > 0.0035 for g in geo.values()))
chk("la section du diamètre nominal (A = π·d²/4) dépasse A_s, et d₃ < d_s < d₂ < d", all(g["A"] > g["As"] and g["d3"] < g["ds"] < g["d2"] < g["d"] for g in geo.values()))
try:
    TF.geometrie(26)
    chk("un diamètre hors de la gamme (M26) est refusé", False)
except ValueError:
    chk("un diamètre hors de la gamme (M26) est refusé", True)
chk("« m20 », « M 20 », « 20 » se lisent M20 ; « M26 » est refusé", TF.diametre("m20") == TF.diametre("M 20") == TF.diametre("20") == 20)

# ============================================================================================ 2. les classes
print("\n=== 2 · Les classes : le tableau 3.1, α_v du tableau 3.4")
chk("les sept classes du tableau 3.1, dans son ordre", TF.CLASSES == tuple(TABLEAU_31))
chk("f_yb et f_ub lus dans la DÉSIGNATION = le tableau 3.1 (sept lignes)",
    all((TF.f_yb(c), TF.f_ub(c)) == (float(a), float(b)) for c, (a, b) in TABLEAU_31.items()), {c: (TF.f_yb(c), TF.f_ub(c)) for c in TF.CLASSES})
chk("… et = les classes 4.6, 5.6, 8.8, 10.9 de bibliotheques.json (f_yb, f_ub, α_v)",
    all(TF.f_yb(n) == c["fyb"] and TF.f_ub(n) == c["fub"] and TF.alpha_v(n) == c["av"] for n, c in CLASSES_JSON.items()) and len(CLASSES_JSON) == 4)
chk("α_v dans le filetage = le tableau 3.4 (0,6 : 4.6, 5.6, 8.8 ; 0,5 : 4.8, 5.8, 6.8, 10.9)", all(TF.alpha_v(c) == a for c, a in ALPHA_V_34.items()))
from acier.soudures import criteres as CR  # noqa: E402
chk("γ_M2 du moteur des soudures (ANB belge) = 1,25", CR.GAMMA_M2 == GAMMA_M2)

# ============================================================================================ 3. les résistances
print("\n=== 3 · Les résistances : tableau 3.4, §3.6.1(3)")
K_FIL = {"roule": 1.0, "taille": 1.0, "non_conforme": 0.85}
ecarts = []
for d in TF.DIAMETRES:
    for c, (fyb, fub) in TABLEAU_31.items():
        As = AS_PUBLIEES[d]
        for fil, k in K_FIL.items():
            x = TF.resistances(d, c, fil, GAMMA_M2)
            ft = k * 0.9 * fub * As / GAMMA_M2 / 1000
            fv = k * ALPHA_V_34[c] * fub * As / GAMMA_M2 / 1000
            if abs(x["Ft_Rd"] - ft) > 1e-9 or abs(x["Fv_Rd"] - fv) > 1e-9:
                ecarts.append((d, c, fil, x["Ft_Rd"], ft, x["Fv_Rd"], fv))
chk("F_t,Rd = k·0,9·f_ub·A_s/γ_M2 et F_v,Rd = k·α_v·f_ub·A_s/γ_M2 (k = 1 roulé ou taillé EN 1090, 0,85 taillé non conforme) — "
    "13 diamètres × 7 classes × 3 filetages recalculés ici", not ecarts, ecarts[:3])
r20 = TF.resistances(20, "8.8", "roule", GAMMA_M2)
chk("la recette des boulons : M20 8.8 → F_t,Rd = 141,12 kN, F_v,Rd = 94,08 kN", abs(r20["Ft_Rd"] - 141.12) < 1e-9 and abs(r20["Fv_Rd"] - 94.08) < 1e-9, r20)
meme = [(d, c) for d, b in BOULONS.items() for c in CLASSES_JSON
        if abs(TF.resistances(d, c, "roule", GAMMA_M2)["Ft_Rd"] - BO.resistances(b["n"], c, GAMMA_M2, "filet")["Ft_Rd"]) > 1e-12
        or abs(TF.resistances(d, c, "roule", GAMMA_M2)["Fv_Rd"] - BO.resistances(b["n"], c, GAMMA_M2, "filet")["Fv_Rd"]) > 1e-12]
chk("une tige M12 à M36 de classe 4.6, 5.6, 8.8 ou 10.9 au filet roulé = le boulon de même nom, plan dans le filetage (32 cas)", not meme, meme)
nc = TF.resistances(16, "8.8", "non_conforme", GAMMA_M2)
chk("M16 8.8 taillé non conforme : 0,85 × 90,43 = 76,87 kN en traction, 0,85 × 60,29 = 51,24 kN en cisaillement",
    abs(nc["Ft_Rd"] - 0.85 * 90.432) < 1e-9 and abs(nc["Fv_Rd"] - 0.85 * 60.288) < 1e-9 and nc["k_filetage"] == 0.85, nc)
ap = TF.applicabilite("8.8", "roule")
chk("l'applicabilité : la classe, le filetage, le plan dans le filetage (méthode applicable) ; les trous à jeu normal (à vérifier) ; "
    "l'ancrage dans le béton (hors méthode)", [a["etat"] for a in ap] == ["ok", "ok", "ok", "verifier", "hors"]
    and TF.applicabilite("8.8", "non_conforme")[1]["etat"] == "reduit", ap)
chk("l'inox : nommé, « À confirmer », aucune capacité (aucune fonction ne le calcule)",
    TF.INOX == ("A2-70", "A4-70", "A4-80") and "À confirmer" in TF.RAISON_INOX and all(i not in TF.CLASSES for i in TF.INOX))

# ============================================================================================ 4. la vérification
print("\n=== 4 · La vérification d'une tige : un cas courant, deux à la limite, deux dépassements, l'attente")


def verifie(d, classe, fil, Fv, Ft):
    x = TF.resistances(d, classe, fil, GAMMA_M2)
    return TF.verifier(Fv, Ft, x["Fv_Rd"], x["Ft_Rd"])


def etas(v):
    return {c["cle"]: c["eta"] for c in v["controles"]}


# (les valeurs attendues : calculées ICI, à part)
v1 = verifie(16, "8.8", "roule", 30.0, 45.0)
e1 = etas(v1)
chk("COURANT — M16 8.8 roulé, F_v,Ed = 30, F_t,Ed = 45 kN : 30/60,288 = 0,498 ; 45/90,432 = 0,498 ; 0,498 + 45/(1,4 × 90,432) = 0,853 — vérifiée",
    v1["etat"] == "ok" and abs(e1["cisaillement"] - 30 / 60.288) < 1e-12 and abs(e1["traction"] - 45 / 90.432) < 1e-12
    and abs(e1["interaction"] - (30 / 60.288 + 45 / (1.4 * 90.432))) < 1e-12 and v1["gouvernant"] == "interaction", (v1["etat"], e1))
v2 = verifie(20, "8.8", "roule", 47.04, 98.784)
chk("LIMITE — M20 8.8 roulé, F_v,Ed = 47,04 (F_v,Rd/2), F_t,Ed = 98,784 (0,7·F_t,Rd) : interaction 0,5 + 0,5 = 1,000 — vérifiée (≤ 1, sans tolérance)",
    v2["etat"] == "ok" and abs(etas(v2)["interaction"] - 1.0) < 1e-12 and etas(v2)["interaction"] <= 1.0, etas(v2))
v2b = verifie(20, "8.8", "roule", 0.0, 141.12)
chk("LIMITE — M20 8.8 roulé, F_v,Ed = 0, F_t,Ed = F_t,Rd = 141,12 : traction 1,000 — vérifiée ; interaction 1/1,4 = 0,714",
    v2b["etat"] == "ok" and etas(v2b)["traction"] == 1.0 and abs(etas(v2b)["interaction"] - 1 / 1.4) < 1e-12 and v2b["gouvernant"] == "traction", etas(v2b))
v3 = verifie(20, "8.8", "roule", 75.0, 50.0)
chk("DÉPASSEMENT — M20 8.8, 75/50 kN : 75/94,08 = 0,797, 50/141,12 = 0,354, mais 0,797 + 50/(1,4 × 141,12) = 1,050 > 1 — non vérifiée, l'interaction gouverne",
    v3["etat"] == "nok" and abs(etas(v3)["interaction"] - (75 / 94.08 + 50 / (1.4 * 141.12))) < 1e-12 and etas(v3)["cisaillement"] < 1
    and etas(v3)["traction"] < 1 and v3["gouvernant"] == "interaction", etas(v3))
v4 = verifie(20, "8.8", "non_conforme", 47.04, 98.784)
chk("DÉPASSEMENT — la même limite, filet taillé non conforme (× 0,85) : 47,04/79,968 + 98,784/(1,4 × 119,952) = 1,176 — non vérifiée",
    v4["etat"] == "nok" and abs(etas(v4)["interaction"] - (47.04 / (0.85 * 94.08) + 98.784 / (1.4 * 0.85 * 141.12))) < 1e-12, etas(v4))
chk("EN ATTENTE tant qu'un effort manque (0 est un effort)", verifie(16, "8.8", "roule", None, 10.0)["etat"] == "attente"
    and verifie(16, "8.8", "roule", 10.0, None)["etat"] == "attente" and verifie(16, "8.8", "roule", 0.0, 0.0)["etat"] == "ok")
chk("la vérification d'une tige EST celle des boulons (une source : acier/boulonnerie.verifier)",
    TF.verifier(75.0, 50.0, 94.08, 141.12) == BO.verifier(75.0, 50.0, 94.08, 141.12))

# ============================================================================================ 5. DYWIDAG
print("\n=== 5 · Coffrage : la brochure relue, le recalcul, aucun cisaillement")
# la brochure « DYWIDAG Form Ties », p. 3, transcrite ICI à part : (référence, Ø nominal, Ø filets, nuance, max, service, kg/m)
BROCHURE_P3 = [("15 FA 0105", 15, 17, "St 900/1100", 190, 90, 1.44), ("20 FA 0105", 20, 23, "St 900/1100", 345, 160, 2.51),
               ("26 FA 0105", 26.5, 31, "St 900/1100", 606, 283, 4.46), ("12 FS 0000", 12, 14, None, 60, 30, 1.04),
               ("15 FS 0000", 15, 17, None, 170, 80, 1.50), ("15 VA 0000", 15, 17, None, 140, 70, 1.58),
               ("20 FS 0000", 20, 23, None, 275, 140, 2.60), ("26 ES 0000", 26.5, 30, None, 500, 240, 4.56)]
lus = [(b["reference"], b["d_nom"], b["d_filet"], b["nuance"], b["F_max"], b["F_service"], b["masse"]) for b in DY.gamme()]
chk("les huit références de la gamme de coffrage, chaque valeur publiée (Ø, nuance, charge maximale, charge de service, masse) relue",
    lus == [(r, float(a), float(f), n, float(m), float(s), k) for r, a, f, n, m, s, k in BROCHURE_P3], [x for x, y in zip(lus, BROCHURE_P3) if x[0] != y[0] or x[1:] != tuple(y[1:])][:2])
attendu = {"15 FA 0105": (194.39, -2.26), "20 FA 0105": (345.58, -0.17), "26 FA 0105": (606.70, -0.12)}
rec = {r: DY.recalcul(r) for r in attendu}
chk("A · f_tk (f_tk = 1 100 N/mm², Ø nominal) = 194,39 / 345,58 / 606,70 kN, soit −2,26 % / −0,17 % / −0,12 % de la charge maximale publiée",
    all(abs(rec[r]["F_tk"] - math.pi * d ** 2 / 4 * 1100 / 1000) < 1e-9 and abs(rec[r]["F_tk"] - a) < 0.005 and abs(rec[r]["ecart"] * 100 - e) < 0.005
        for (r, (a, e)), d in zip(attendu.items(), (15, 20, 26.5))), {r: (x["F_tk"], x["ecart"]) for r, x in rec.items()})
chk("A · 900 (la limite de la désignation St 900/1100, calculée, non publiée) = 159,04 / 282,74 / 496,39 kN",
    all(abs(rec[r]["F_yk"] - math.pi * d ** 2 / 4 * 900 / 1000) < 1e-9 for r, d in zip(attendu, (15, 20, 26.5))))
chk("MUKUSOL (nuance non publiée) : rien ne se recalcule", all(DY.recalcul(r)["F_tk"] is None and DY.recalcul(r)["F_yk"] is None
                                                             for r in ("12 FS 0000", "15 FS 0000", "15 VA 0000", "20 FS 0000", "26 ES 0000")))
chk("le rapport charge maximale / charge de service : 2,11 · 2,16 · 2,14 (Threadbar), 1,96 à 2,13 (MUKUSOL) — un constat",
    all(abs(DY.recalcul(r)["rapport"] - m / s) < 1e-12 for r, _a, _f, _n, m, s, _k in BROCHURE_P3)
    and 1.96 < min(m / s for *_x, m, s, _k in BROCHURE_P3) and max(m / s for *_x, m, s, _k in BROCHURE_P3) < 2.16)
chk("les accessoires « sauf mention » (p. 7 à 10) : 12 F 30, 15 F 90, 20 F 160, 26 E 250 kN ; la 26 FA (283 kN) est limitée par eux, la 26 ES "
    "(240 kN) non ; la 15 VA (inox) : aucune série — à confirmer",
    DY.ACCESSOIRES == {"12 F": 30.0, "15 F": 90.0, "20 F": 160.0, "26 E": 250.0} and DY.accessoires("26 FA 0105")["gouverne"] == "accessoire"
    and DY.accessoires("26 ES 0000")["gouverne"] == "barre" and DY.accessoires("15 FA 0105")["gouverne"] == "egal"
    and DY.accessoires("15 VA 0000")["serie"] is None)
chk("le cisaillement : aucune capacité de la tige (le fabricant l'exclut, p. 12 et 15 — le cône d'escalade est un accessoire, hors de la fiche) ; "
    "aucune résistance ELU dans la table",
    "p. 12" in DY.CISAILLEMENT_P12 and "p. 15" in DY.CISAILLEMENT_P15 and not hasattr(DY, "cone_escalade")
    and not any(k for b in DY.gamme() for k in b if "Rd" in k or "elu" in k.lower() or "cis" in k.lower()))
chk("les libellés D'ORIGINE (p. 3) : « Working Load » (la charge admissible du fabricant) et « Max Load » ; les liens publics de la brochure et du "
    "produit (concrete.dywidag.com), l'édition (© 2023)",
    DY.LIBELLE_ADMISSIBLE == "Working Load" and DY.LIBELLE_MAX == "Max Load"
    and [d["url"] for d in DY.DOCUMENTS] == ["https://concrete.dywidag.com/en/files/dywidag-formties-brochure",
                                             "https://concrete.dywidag.com/en/products/dywidag-formties/threadbars/dywidag-threadbar"]
    and "© 2023" in DY.DOCUMENTS[0]["edition"])
try:
    DY.barre("32 FA 0105")
    chk("une référence absente de la brochure est refusée", False)
except ValueError:
    chk("une référence absente de la brochure est refusée", True)

# ============================================================================================ 6. les fers à béton
print("\n=== 6 · Les fers à béton HA : traction, méthode du bureau, valeur caractéristique ; la barre seule")
ecarts = []
for d in FE.DIAMETRES:
    for k, fyk in (("BE500S", 500), ("B400", 400)):
        t = FE.traction(d, k)
        As = math.pi * d * d / 4
        if abs(t["As"] - As) > 1e-9 or abs(t["N_Rd"] - As * fyk / 1.15 / 1000) > 1e-9 or abs(t["N_ser"] - As * fyk / 1.5 / 1000) > 1e-9:
            ecarts.append((d, k, t["N_Rd"], t["N_ser"]))
chk("A_s = π·Ø²/4, N_Rd = A_s·f_yk/1,15 (ELU), N_ser = A_s·f_yk/1,5 (méthode du bureau) — 12 diamètres × 2 nuances recalculés ici", not ecarts, ecarts[:3])
t16 = FE.traction(16, "BE500S")
chk("Ø 16 BE 500 S : A_s = 201,06 mm², N_Rd = 87,42 kN, N_ser = 67,02 kN",
    abs(t16["As"] - 201.0619) < 1e-4 and abs(t16["N_Rd"] - 87.4182) < 1e-4 and abs(t16["N_ser"] - 67.0206) < 1e-4, t16)
chk("γ_s du bureau (1,5) = le « coefficient acier ELS » par défaut des modules béton ; γ_s de l'ELU = 1,15",
    FE.GAMMA_S_BUREAU == PE.DEFAUTS_POUTRE["gamma_s"] == 1.5 and FE.GAMMA_S == 1.15)
chk("BE 500 S : les valeurs caractéristiques de Riva (k 1,08, A_gt 5 %, R_e 500) remplissent la classe B de l'annexe C (k ≥ 1,08, ε_uk ≥ 5 %)",
    FE.riva_remplit_classe_b() and FE.ductilite("BE500S")["classe"] == "B" and FE.ductilite("B400") is None)
chk("la gamme BE 500 S publiée par Riva (8, 10, 12, 14, 16, 20, 25, 28, 32, 40) : Ø 6 et Ø 30, du tableau du bureau, hors de cette gamme",
    [d for d in FE.DIAMETRES if not FE.traction(d, "BE500S")["dans_gamme_riva"]] == [6, 30])
chk("la barre SEULE : ni longueur d'ancrage ni cisaillement de joint dans le moteur des fers (l'outil des ancrages de la Bibliothèque Béton armé "
    "les vérifie ; interface.py a quitté le dépôt)",
    not hasattr(FE, "ancrage") and not hasattr(FE, "cisaillement") and not os.path.exists(os.path.join(RACINE, "beton", "bibliotheque", "interface.py")))
chk("les documents publics des fers (Riva, édition 04/2021 ; SPW, Qualiroutes 4.24) et leurs liens ; l'EN 1992-1-1 sans lien (texte payant)",
    [d["url"] for d in FE.DOCUMENTS["BE500S"] if d["url"]] == [FE.RIVA_URL, FE.QUALIROUTES_URL] and FE.RIVA_URL.endswith("RivaAcier.pdf")
    and all(d["url"] is None for d in FE.DOCUMENTS["commun"]))

# ============================================================================================ 7. les autres bases
print("\n=== 7 · Les autres bases : caractéristique, admissible Bureau, le domaine du facteur 1,5")
ecarts = []
for d in TF.DIAMETRES:
    for c in TF.CLASSES:
        for fil, k in (("roule", 1.0), ("non_conforme", 0.85)):
            x = TF.resistances(d, c, fil, GAMMA_M2)
            As, fub, av = AS_PUBLIEES[d], TABLEAU_31[c][1], ALPHA_V_34[c]
            if (abs(x["Ft_Rk"] - k * 0.9 * fub * As / 1000) > 1e-9 or abs(x["Fv_Rk"] - k * av * fub * As / 1000) > 1e-9
                    or abs(x["Ft_adm"] - k * 0.9 * fub * As / GAMMA_M2 / 1.5 / 1000) > 1e-9 or abs(x["Fv_adm"] - k * av * fub * As / GAMMA_M2 / 1.5 / 1000) > 1e-9):
                ecarts.append((d, c, fil))
chk("tige — F_t,Rk = k·0,9·f_ub·A_s et F_v,Rk = k·α_v·f_ub·A_s (CARACTÉRISTIQUES, γ = 1) ; F_t,adm = F_t,Rd/1,5 et F_v,adm = F_v,Rd/1,5 (BUREAU) — "
    "13 diamètres × 7 classes × 2 filetages recalculés ici", not ecarts, ecarts[:3])
x16 = TF.resistances(16, "8.8", "roule", GAMMA_M2)
chk("M16 8.8 roulé : F_t,Rk = 113,04 kN, F_v,Rk = 75,36 kN ; F_t,Rd = 90,43, F_v,Rd = 60,29 ; F_t,adm = 60,29, F_v,adm = 40,19 kN",
    [round(x16[k], 2) for k in ("Ft_Rk", "Fv_Rk", "Ft_Rd", "Fv_Rd", "Ft_adm", "Fv_adm")] == [113.04, 75.36, 90.43, 60.29, 60.29, 40.19],
    [round(x16[k], 3) for k in ("Ft_Rk", "Fv_Rk", "Ft_Rd", "Fv_Rd", "Ft_adm", "Fv_adm")])
chk("le γ_F du bureau de la tige EST la règle des boulons et chevilles du module Garde-corps (copie NOMMÉE, liée ici) : 1,5",
    TF.GAMMA_F_BUREAU == GCM.methode_defaut()["gamma_F"] == 1.5 and x16["gamma_F_bureau"] == 1.5)
t16 = FE.traction(16, "BE500S")
chk("fer — N_k = A_s · f_yk = 100,53 kN (caractéristique) ; le Bureau A_s · f_yk / 1,5 = 67,02 kN n'est PAS N_Rd / 1,5 = 58,28 kN (13 % de moins, "
    "A_s · f_yk / 1,725)",
    abs(t16["N_k"] - math.pi * 64 * 500 / 1000) < 1e-9 and round(t16["N_k"], 2) == 100.53 and round(t16["N_ser"], 2) == 67.02
    and round(t16["N_Rd"] / 1.5, 2) == 58.28 and abs(t16["N_Rd"] / 1.5 - math.pi * 64 * 500 / 1.725 / 1000) < 1e-9
    and abs(1 - (t16["N_Rd"] / 1.5) / t16["N_ser"] - 0.1304) < 1e-4)


def elu(G: float, Q: float, g_sup: float = 1.35, g_inf: float = 1.0, gQ: float = 1.5) -> float:
    """L'effort ELU (6.10) d'un effort G (permanent) + Q (variable) : la permanente défavorable × 1,35, favorable × 1,0."""
    return (g_sup if G >= 0 else g_inf) * G + gQ * Q


# LE DOMAINE DU FACTEUR 1,5 (la demande du propriétaire) : vérifier F_ser ≤ F_Rd / 1,5 revient à vérifier 1,5·F_ser ≤ F_Rd ;
# c'est la vérification ELU quand F_Ed = 1,5·F_ser — mesuré ici sur des efforts écrits à la main
cas = {"variable seule": (0.0, 10.0), "permanente + variable": (6.0, 4.0), "soulèvement retenu par le poids propre": (-4.0, 10.0)}
rapports = {n: elu(G, Q) / (G + Q) for n, (G, Q) in cas.items()}
chk("le facteur 1,5 : EXACT pour une action variable seule (F_Ed / F_ser = 1,500), du côté sûr avec une permanente défavorable (1,410), "
    "NON CONSERVATIF quand une permanente favorable réduit l'effort (soulèvement 10 − 4 : F_Ed / F_ser = 1,833 > 1,5)",
    abs(rapports["variable seule"] - 1.5) < 1e-12 and abs(rapports["permanente + variable"] - 1.41) < 1e-12
    and abs(rapports["soulèvement retenu par le poids propre"] - 11.0 / 6.0) < 1e-12, rapports)
F_Rd = 9.75                                   # une tige qui reprend 9,75 kN à l'ELU : 6,50 kN admissibles au Bureau
chk("… et le cas qui trompe : F_ser = 6 kN ≤ F_adm = 9,75 / 1,5 = 6,50 kN (« vérifié » au Bureau) alors que F_Ed = 1,5 × 10 − 1,0 × 4 = 11 kN > "
    "9,75 kN (DÉPASSÉ à l'ELU) — la règle se donne avec son domaine, jamais comme une conversion",
    6.0 <= F_Rd / TF.GAMMA_F_BUREAU and elu(-4.0, 10.0) > F_Rd and "non conservative" in TF.DOMAINE_BUREAU and "soulèvement" in TF.DOMAINE_BUREAU)

# LE DOMAINE DE LA RÈGLE DU FER (03/12/2026, accord du propriétaire : la valeur ne change pas, sa limite s'écrit).
# N_adm = A_s·f_yk / 1,5 et N_Rd = A_s·f_yk / γ_s : la règle ne couvre l'ELU que si N_Ed / N_ser ≤ 1,5 / γ_s = 1,304
t16 = FE.traction(16, "BE500S")
chk("fer : la valeur du Bureau ne change pas (Ø16 : 67,02 kN) ; le plus grand rapport ELU / service qu'elle couvre vaut 1,5 / γ_s = 1,304",
    abs(t16["N_ser"] - 67.0206) < 1e-4 and abs(FE.RAPPORT_LIMITE_BUREAU - 1.5 / 1.15) < 1e-12
    and t16["rapport_limite_bureau"] == FE.RAPPORT_LIMITE_BUREAU, (t16["N_ser"], FE.RAPPORT_LIMITE_BUREAU))
chk("fer : l'ELU n'admet que 64,75 kN de service avec des actions permanentes seules (N_Rd / 1,35) et 58,28 kN avec des variables seules "
    "(N_Rd / 1,5) — tous deux SOUS les 67,02 kN du Bureau",
    round(t16["N_ser_elu_G"], 2) == 64.75 and round(t16["N_ser_elu_Q"], 2) == 58.28 and t16["N_ser_elu_Q"] < t16["N_ser_elu_G"] < t16["N_ser"],
    (t16["N_ser_elu_G"], t16["N_ser_elu_Q"], t16["N_ser"]))
chk("fer : ce que la règle admet de trop — 3,5 % à 1,35, 15 % à 1,5, rien à 1,30 ; le texte du domaine dit ces trois nombres",
    abs(FE.exces_bureau(1.35) - 0.035) < 1e-12 and abs(FE.exces_bureau(1.5) - 0.15) < 1e-12 and FE.exces_bureau(1.30) == 0.0
    and all(x in FE.DOMAINE_BUREAU for x in ("1,30", "3,5 %", "15 %")), (FE.exces_bureau(1.35), FE.exces_bureau(1.5), FE.DOMAINE_BUREAU))
chk("… et le cas qui trompe : 67 kN de service PERMANENTS ≤ 67,02 kN (« vérifié » au Bureau) alors que N_Ed = 1,35 × 67 = 90,45 kN > "
    "N_Rd = 87,42 kN (DÉPASSÉ à l'ELU)",
    67.0 <= t16["N_ser"] and abs(elu(67.0, 0.0) - 90.45) < 1e-9 and elu(67.0, 0.0) > t16["N_Rd"] and round(t16["N_Rd"], 2) == 87.42, t16["N_Rd"])

# LE RAPPORT CALCULÉ (03/12/2026) : sur les charges de l'ouvrage, le rapport ELU / service peut remplacer 1,5 — pour une
# RÉSISTANCE de calcul (la tige) ; il est celui de la combinaison 6.10 quand toutes les actions sont défavorables
chk("tige : le rapport calculé vaut 1,5 sans permanente, 1,35 sans variable, 1,40 pour deux tiers de permanentes — et c'est le rapport "
    "de la combinaison 6.10 (6 kN permanents + 4 kN variables : 1,41) ; le texte dit 1,35, 1,5 et 1,40",
    TF.rapport_elu_service(0.0) == 1.5 and TF.rapport_elu_service(1.0) == 1.35
    and abs(TF.rapport_elu_service(TF.PART_PERMANENTE_EXEMPLE) - 1.40) < 1e-12
    and abs(TF.rapport_elu_service(0.6) - elu(6.0, 4.0) / 10.0) < 1e-12
    and all(x in TF.RAPPORT_CALCULE for x in ("1,35", "1,5", "1,40")), TF.rapport_elu_service(TF.PART_PERMANENTE_EXEMPLE))
r64 = TF.rapport_elu_service(0.6)
chk("tige : F_Rd / rapport est EXACTEMENT la vérification ELU (9,75 kN à l'ELU, 6 + 4 kN de service : 9,75 / 1,41 = 6,915 kN admis pour "
    "10 kN demandés, comme 14,1 kN > 9,75 kN à l'ELU) ; avec 1,5, la règle reste du côté sûr (6,50 kN)",
    abs((10.0 / (F_Rd / r64)) - (elu(6.0, 4.0) / F_Rd)) < 1e-12 and F_Rd / TF.GAMMA_F_BUREAU < F_Rd / r64, (F_Rd / r64, elu(6.0, 4.0)))
try:
    TF.rapport_elu_service(1.2)
    hors = False
except ValueError:
    hors = True
chk("tige : une part permanente hors de [0 ; 1] est refusée (une permanente favorable n'entre pas dans ce rapport)", hors)
chk("les coefficients d'actions sont les mêmes partout — tige, fer, poutre bois : 1,35 et 1,5 (EN 1990 tableau A1.2(B))",
    (TF.GAMMA_G_ELU, TF.GAMMA_Q_ELU) == (FE.GAMMA_G_ELU, FE.GAMMA_Q_ELU) == (BOIS.GAMMA_G, BOIS.GAMMA_Q) == (1.35, 1.5),
    (TF.GAMMA_G_ELU, TF.GAMMA_Q_ELU, FE.GAMMA_G_ELU, FE.GAMMA_Q_ELU, BOIS.GAMMA_G, BOIS.GAMMA_Q))

# ============================================================================================ 8. mutations
print("\n=== 8 · Mutations : chaque constante abîmée fait rougir son contrôle")


class Abime:
    def __init__(self, mod, **attrs):
        self.mod, self.attrs, self.avant = mod, attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.avant[k] = getattr(self.mod, k)
            setattr(self.mod, k, v)

    def __exit__(self, *_):
        for k, v in self.avant.items():
            setattr(self.mod, k, v)


with Abime(TF, CHIFFRES_A_S=4):
    chk("mutation « A_s à quatre chiffres » : A_s ne redonne plus bibliotheques.json", any(TF.geometrie(d)["As"] != float(b["As"]) for d, b in BOULONS.items()))
with Abime(TF, PAS={**TF.PAS, 14: 1.5}):
    chk("mutation « le pas fin du M14 » : A_s du M14 n'est plus celle des tables publiées", TF.geometrie(14)["As"] != AS_PUBLIEES[14])
with Abime(TF, ALPHA_V={**TF.ALPHA_V, "4.8": 0.6}):
    chk("mutation « α_v = 0,6 pour la 4.8 » : le contrôle du tableau 3.4 rougit", not all(TF.alpha_v(c) == a for c, a in ALPHA_V_34.items()))
with Abime(TF, FILETAGES={**TF.FILETAGES, "non_conforme": (TF.FILETAGES["non_conforme"][0], 1.0, TF.FILETAGES["non_conforme"][2])}):
    chk("mutation « le filet non conforme sans 0,85 » : la tige taillée non conforme vaut la roulée",
        abs(TF.resistances(16, "8.8", "non_conforme", GAMMA_M2)["Ft_Rd"] - 0.85 * 90.432) > 1e-6)
with Abime(DY, F_TK=1000.0):
    chk("mutation « f_tk = 1 000 » : le recalcul de la 20 FA s'écarte de la charge publiée", abs(DY.recalcul("20 FA 0105")["ecart"]) > 0.05)
with Abime(TF, GAMMA_F_BUREAU=1.4):
    chk("mutation « le γ_F du bureau = 1,4 » : le lien avec le module Garde-corps rougit", TF.GAMMA_F_BUREAU != GCM.methode_defaut()["gamma_F"])
_res = TF.resistances
with Abime(TF, resistances=lambda d, c, f, g: dict(_res(d, c, f, g), Ft_Rk=_res(d, c, f, g)["Ft_Rd"])):
    chk("mutation « la valeur caractéristique prise pour la valeur de calcul » : F_t,Rk ne vaut plus 113,04 kN",
        round(TF.resistances(16, "8.8", "roule", GAMMA_M2)["Ft_Rk"], 2) != 113.04)
with Abime(FE, GAMMA_S_BUREAU=1.4):
    chk("mutation « γ_s du bureau = 1,4 » : N_ser ne vaut plus A_s·f_yk/1,5", abs(FE.traction(16, "BE500S")["N_ser"] - 67.0206) > 0.1)
with Abime(FE, GAMMA_G_ELU=1.5):
    chk("mutation « γ_G = 1,5 dans le domaine du fer » : l'effort de service admis par l'ELU en permanent n'est plus 64,75 kN",
        round(FE.traction(16, "BE500S")["N_ser_elu_G"], 2) != 64.75)
with Abime(FE, RAPPORT_LIMITE_BUREAU=1.5):
    chk("mutation « le rapport limite du fer = 1,5 » (la règle de la tige prise pour celle du fer) : plus aucun excès à 1,35 ni à 1,5",
        FE.exces_bureau(1.35) == 0.0 and FE.exces_bureau(1.5) == 0.0)
with Abime(TF, GAMMA_G_ELU=1.5):
    chk("mutation « γ_G = 1,5 dans le rapport calculé » : deux tiers de permanentes ne donnent plus 1,40",
        abs(TF.rapport_elu_service(TF.PART_PERMANENTE_EXEMPLE) - 1.40) > 1e-9)
chk("après les mutations, les moteurs sont revenus", TF.geometrie(14)["As"] == 115.0 and abs(DY.recalcul("20 FA 0105")["ecart"]) < 0.005
    and abs(FE.traction(16, "BE500S")["N_ser"] - 67.0206) < 1e-4 and round(FE.traction(16, "BE500S")["N_ser_elu_G"], 2) == 64.75
    and abs(FE.exces_bureau(1.35) - 0.035) < 1e-12)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
