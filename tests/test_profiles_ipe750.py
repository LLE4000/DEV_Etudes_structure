# -*- coding: utf-8 -*-
"""La CORRECTION des cinq IPE 750 du catalogue des profilés (01/12/2026 ; docs/validation/profiles_ipe750_2026-12-01.md,
docs/acier/PROFILES.md, docs/site/BIBLIOTHEQUES.md § 2.3).

La source des dimensions (steelsnakes 0.0.1a11) portait r = 17 mm pour les cinq IPE 750 ; le fabricant (ArcelorMittal,
« Sections and Merchant bars — Sales programme 2024-1 », p. 48) imprime r = 20 mm, et d = h − 2·t_f − 2·r = 679 mm qui le
confirme. Seul le rayon change ; TOUTES les propriétés sont recalculées par la méthode du dépôt
(``tools/transcrire_profiles.corriger`` → ``recalculer`` → ``acier/profiles/familles.calculer``), comme les 1 414 autres.

1. Ancien → nouveau : les valeurs d'avant (r = 17) et d'après (r = 20) des cinq, écrites ici à part ; le fichier porte
   les nouvelles, sous les mêmes noms, aux mêmes rangs, avec la remarque qui le dit (``note``).
2. Les 1 414 AUTRES profilés n'ont pas bougé : empreinte de leur contenu et des noms dans l'ordre, prises AVANT la
   correction (c89ea61).
3. Les valeurs livrées SONT la méthode du dépôt : recalculées ici (géométrie, puis Saint-Venant — scipy s'il est là,
   sinon le solveur du moteur), elles redonnent le fichier.
4. Contre le fabricant (p. 48-49, écrites ici à part, unités du catalogue ; I_w en 10³ cm⁶) : dimensions exactes, d,
   I_y, W_el, W_pl, A_v,z, I_z à 0,1 % (l'ancien rayon en laissait jusqu'à 2 %) ; les écarts qui restent ont leur
   CAUSE, mesurée : I_t (Saint-Venant contre la formule du fabricant, ≤ 0,5 %), I_w (I_z entier contre celui des
   semelles seules, + 0,3 à + 0,4 % — la formule du fabricant redonne ses chiffres), A (imprimé p. 48 avec r = 17 :
   incohérence interne du catalogue), i (tronqué au millimètre), G (masse nominale).
5. La méta du catalogue dit la correction ; l'outil de transcription la refait (dims_laminés, ``CORRECTION_IPE_750``).
6. Mutations : un IPE 750 remis à r = 17, un autre profilé touché, une valeur recopiée du fabricant — chacune rougit.

    /usr/bin/python3.12 tests/test_profiles_ipe750.py
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from acier.profiles import familles as F  # noqa: E402

_spec = importlib.util.spec_from_file_location("transcrire_profiles", os.path.join(RACINE, "tools", "transcrire_profiles.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


CHEMIN = os.path.join(RACINE, "acier", "donnees", "profiles.json")
with open(CHEMIN, encoding="utf-8") as fh:
    CATALOGUE = json.load(fh)
with open(os.path.join(RACINE, "tests", "donnees", "profiles_avant_2026-12-24.json"), encoding="utf-8") as fh:
    DEPUIS = {p["nom"]: p for p in json.load(fh)["profils"]}
NOMS = ["IPE 750x134", "IPE 750x147", "IPE 750x173", "IPE 750x196", "IPE 750x220"]
RANGS = [18, 19, 20, 21, 22]
DIMS = {"IPE 750x134": (750.0, 264.0, 12.0, 15.5), "IPE 750x147": (753.0, 265.0, 13.2, 17.0), "IPE 750x173": (762.0, 267.0, 14.4, 21.6),
        "IPE 750x196": (770.0, 268.0, 15.6, 25.4), "IPE 750x220": (779.0, 266.0, 16.5, 30.0)}
# AVANT (r = 17 mm), le fichier de c89ea61 — et APRÈS (r = 20 mm), écrits ici à part
ANCIEN = {
    "IPE 750x134": {"A": 170.604, "masse": 133.924, "perimetre": 2.50281, "Iy": 150708.0, "Wel_y": 4018.89, "Wpl_y": 4644.8, "iy": 29.7217, "Avz": 95.8937, "Avy": 84.3237, "Iz": 4766.26, "Wel_z": 361.08, "Wpl_z": 568.462, "iz": 5.2856, "It": 119.661, "Iw": 6428380.0, "d_ame": 685.0, "cf_tf": 7.03226, "cw_tw": 57.0833},
    "IPE 750x147": {"A": 187.492, "masse": 147.181, "perimetre": 2.51041, "Iy": 166068.0, "Wel_y": 4410.83, "Wpl_y": 5110.0, "iy": 29.7613, "Avz": 105.416, "Avy": 92.5837, "Iz": 5289.45, "Wel_z": 399.204, "Wpl_z": 630.815, "iz": 5.31146, "It": 157.198, "Iw": 7163180.0, "d_ame": 685.0, "cf_tf": 6.40588, "cw_tw": 51.8939},
    "IPE 750x173": {"A": 221.335, "masse": 173.748, "perimetre": 2.53401, "Iy": 205829.0, "Wel_y": 5402.33, "Wpl_y": 6218.38, "iy": 30.495, "Avz": 116.445, "Avy": 117.828, "Iz": 6873.44, "Wel_z": 514.865, "Wpl_z": 809.916, "iz": 5.57266, "It": 270.76, "Iw": 9419920.0, "d_ame": 684.8, "cf_tf": 5.06019, "cw_tw": 47.5556},
    "IPE 750x196": {"A": 250.823, "masse": 196.896, "perimetre": 2.55161, "Iy": 240284.0, "Wel_y": 6241.14, "Wpl_y": 7174.28, "iy": 30.9513, "Avz": 127.277, "Avy": 138.628, "Iz": 8175.02, "Wel_z": 610.076, "Wpl_z": 958.802, "iz": 5.70901, "It": 406.759, "Iw": 11331200.0, "d_ame": 685.2, "cf_tf": 4.29921, "cw_tw": 43.9231},
    "IPE 750x220": {"A": 280.719, "masse": 220.364, "perimetre": 2.55981, "Iy": 278210.0, "Wel_y": 7142.74, "Wpl_y": 8197.83, "iy": 31.4811, "Avz": 136.269, "Avy": 162.084, "Iz": 9441.32, "Wel_z": 709.874, "Wpl_z": 1113.27, "iz": 5.79937, "It": 607.54, "Iw": 13241500.0, "d_ame": 685.0, "cf_tf": 3.59167, "cw_tw": 41.5152},
}
NOUVEAU = {
    "IPE 750x134": {"A": 171.558, "masse": 134.673, "perimetre": 2.49765, "Iy": 151899.0, "Wel_y": 4050.64, "Wpl_y": 4678.5, "iy": 29.7559, "Avz": 97.7776, "Avy": 85.2776, "Iz": 4767.87, "Wel_z": 361.203, "Wpl_z": 569.627, "iz": 5.27178, "It": 124.668, "Iw": 6430550.0, "d_ame": 679.0, "cf_tf": 6.83871, "cw_tw": 56.5833},
    "IPE 750x147": {"A": 188.446, "masse": 147.93, "perimetre": 2.50525, "Iy": 167259.0, "Wel_y": 4442.46, "Wpl_y": 5143.7, "iy": 29.7921, "Avz": 107.39, "Avy": 93.5376, "Iz": 5291.21, "Wel_z": 399.336, "Wpl_z": 632.038, "iz": 5.29888, "It": 163.124, "Iw": 7165560.0, "d_ame": 679.0, "cf_tf": 6.22941, "cw_tw": 51.4394},
    "IPE 750x173": {"A": 222.289, "masse": 174.497, "perimetre": 2.52885, "Iy": 207019.0, "Wel_y": 5433.56, "Wpl_y": 6252.07, "iy": 30.5173, "Avz": 118.695, "Avy": 118.782, "Iz": 6875.35, "Wel_z": 515.008, "Wpl_z": 811.196, "iz": 5.56146, "It": 279.202, "Iw": 9422530.0, "d_ame": 678.8, "cf_tf": 4.9213, "cw_tw": 47.1389},
    "IPE 750x196": {"A": 251.777, "masse": 197.645, "perimetre": 2.54645, "Iy": 241475.0, "Wel_y": 6272.09, "Wpl_y": 7207.99, "iy": 30.9691, "Avz": 129.755, "Avy": 139.582, "Iz": 8177.09, "Wel_z": 610.23, "Wpl_z": 960.139, "iz": 5.6989, "It": 417.735, "Iw": 11334000.0, "d_ame": 679.2, "cf_tf": 4.1811, "cw_tw": 43.5385},
    "IPE 750x220": {"A": 281.673, "masse": 221.113, "perimetre": 2.55465, "Iy": 279401.0, "Wel_y": 7173.31, "Wpl_y": 8231.53, "iy": 31.495, "Avz": 139.023, "Avy": 163.038, "Iz": 9443.51, "Wel_z": 710.038, "Wpl_z": 1114.65, "iz": 5.79021, "It": 621.87, "Iw": 13244500.0, "d_ame": 679.0, "cf_tf": 3.49167, "cw_tw": 41.1515},
}
# le FABRICANT : ArcelorMittal, Sections and Merchant bars 2024-1, p. 48 (G kg/m, d mm, A cm², AL m²/m) et p. 49 (I cm⁴,
# W cm³, i cm, A_v,z cm², I_t cm⁴, I_w 10³ cm⁶) — les valeurs utiles seulement, relevées le 01/12/2026
FABRICANT = {
    "IPE 750x134": {"G": 134, "r": 20, "d": 679.0, "A": 170.6, "AL": 2.498, "Iy": 151890, "Wel_y": 4050, "Wpl_y": 4678, "iy": 29.7, "Avz": 97.77, "Iz": 4767, "Wel_z": 361.2, "Wpl_z": 569.6, "iz": 5.2, "It": 124.9, "Iw": 6410},
    "IPE 750x147": {"G": 147, "r": 20, "d": 679.0, "A": 187.5, "AL": 2.505, "Iy": 167250, "Wel_y": 4442, "Wpl_y": 5143, "iy": 29.7, "Avz": 107.3, "Iz": 5291, "Wel_z": 399.3, "Wpl_z": 632.0, "iz": 5.2, "It": 163.2, "Iw": 7140},
    "IPE 750x173": {"G": 173, "r": 20, "d": 679.0, "A": 221.3, "AL": 2.529, "Iy": 207010, "Wel_y": 5433, "Wpl_y": 6251, "iy": 30.5, "Avz": 118.6, "Iz": 6875, "Wel_z": 515.0, "Wpl_z": 811.1, "iz": 5.5, "It": 278.7, "Iw": 9390},
    "IPE 750x196": {"G": 196, "r": 20, "d": 679.0, "A": 250.8, "AL": 2.546, "Iy": 241470, "Wel_y": 6271, "Wpl_y": 7207, "iy": 30.9, "Avz": 129.7, "Iz": 8177, "Wel_z": 610.2, "Wpl_z": 960.1, "iz": 5.6, "It": 416.5, "Iw": 11290},
    "IPE 750x220": {"G": 220, "r": 20, "d": 679.0, "A": 280.7, "AL": 2.555, "Iy": 279390, "Wel_y": 7173, "Wpl_y": 8231, "iy": 31.4, "Avz": 139.0, "Iz": 9443, "Wel_z": 710.0, "Wpl_z": 1114, "iz": 5.7, "It": 620.5, "Iw": 13190},
}
# les empreintes des 1 414 autres profilés (contenu, clés triées) et des 1 419 noms dans l'ordre, prises AVANT la correction
EMPREINTE_AUTRES = "b944a06259b7cad3d6b0e4444039d0f3e610690ca7cd4ddd63c3aa4d78a928c3"
EMPREINTE_NOMS = "236d7685dea75b29836564583591b6a68de25eb3e2a00a6d5aed82ea45226b15"


def ecart(a, b):
    return abs(a / b - 1.0)


def ecarts_fichier(cat) -> list:
    """Le fichier porte-t-il les NOUVELLES valeurs des cinq, sous leur nom, à leur rang, avec r = 20 et la remarque ?"""
    out = []
    for nom, rang in zip(NOMS, RANGS):
        rec = cat["profils"][rang]
        h, b, tw, tf = DIMS[nom]
        if rec["nom"] != nom or rec["famille"] != "IPE" or rec["dims"] != {"h": h, "b": b, "tw": tw, "tf": tf, "r": 20.0}:
            out.append((nom, "nom, rang, dimensions", rec["nom"], rec["dims"]))
        if any(rec.get(k) != v for k, v in NOUVEAU[nom].items()):
            out.append((nom, "valeurs", {k: (rec.get(k), v) for k, v in NOUVEAU[nom].items() if rec.get(k) != v}))
        if "ArcelorMittal" not in rec.get("note", "") or "17 mm" not in rec.get("note", ""):
            out.append((nom, "note", rec.get("note")))
    return out


def empreintes(cat) -> tuple:
    # (24/12/2026, suit) les lignes corrigées depuis reprennent leur ancien enregistrement : l'empreinte reste celle de c89ea61 ;
    # leurs nouvelles valeurs sont tenues par tests/test_profiles_torsion.py
    autres = [DEPUIS.get(p["nom"], p) for p in cat["profils"] if not p["nom"].startswith("IPE 750")]
    a = hashlib.sha256(json.dumps(autres, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    n = hashlib.sha256("\n".join(p["nom"] for p in cat["profils"]).encode()).hexdigest()
    return len(autres), a, n


# ============================================================================================ 1. ancien → nouveau
print("=== 1 · Les cinq IPE 750 : r = 17 → 20 mm, toutes les propriétés recalculées")
ec = ecarts_fichier(CATALOGUE)
chk("le fichier porte les NOUVELLES valeurs des cinq (A, masse, surface, I, W, i, A_v, I_t, I_w, d, c/t), sous leur nom et à leur rang "
    "(18 à 22), r = 20 mm, et la remarque qui dit l'ancien rayon et la source", not ec, ec[:2])
ch = {nom: {k: f"{ANCIEN[nom][k]:g} → {NOUVEAU[nom][k]:g}" for k in ("A", "Iy", "Avz", "It", "Iw")} for nom in NOMS}
chk("ancien → nouveau (écrits à part) : chaque grandeur qui dépend du congé a CHANGÉ ; I_y du 750 × 134 150 708 → 151 899 cm⁴, "
    "I_t 119,66 → 124,67 cm⁴, A_v,z 95,89 → 97,78 cm²", all(ANCIEN[n][k] != NOUVEAU[n][k] for n in NOMS for k in ANCIEN[n])
    and NOUVEAU["IPE 750x134"]["Iy"] == 151899.0 and ANCIEN["IPE 750x134"]["Iy"] == 150708.0, ch)
# l'ajout d'aire de quatre congés : 4·(1 − π/4)·(20² − 17²) mm² = 0,9527 cm², identique pour les cinq
dA = 4 * (1 - math.pi / 4) * (20 ** 2 - 17 ** 2) / 100
chk(f"l'aire gagnée est celle de quatre congés de 20 au lieu de 17 mm : {dA:.4f} cm² pour chacun des cinq",
    all(abs(NOUVEAU[n]["A"] - ANCIEN[n]["A"] - dA) < 2e-3 for n in NOMS), [round(NOUVEAU[n]["A"] - ANCIEN[n]["A"], 4) for n in NOMS])

# ============================================================================================ 2. les 1 414 autres
print("\n=== 2 · Les 1 414 autres profilés n'ont pas bougé")
n_autres, e_autres, e_noms = empreintes(CATALOGUE)
chk("1 414 autres profilés, leur contenu identique à celui d'avant la correction (empreinte prise sur c89ea61 ; les lignes corrigées depuis, "
    "le 24/12/2026, reprises telles qu'elles étaient)",
    n_autres == 1414 and e_autres == EMPREINTE_AUTRES, (n_autres, e_autres))
chk("les 1 419 noms (les identifiants) dans le même ordre", len(CATALOGUE["profils"]) == 1419 and e_noms == EMPREINTE_NOMS, e_noms)

# ============================================================================================ 3. la méthode du dépôt
print("\n=== 3 · Les valeurs livrées sont celles de la méthode du dépôt")
pires = []
for nom in NOMS:
    h, b, tw, tf = DIMS[nom]
    q = F.calculer("IPE", {"h": h, "b": b, "tw": tw, "tf": tf, "r": 20.0}, torsion_exacte=False)
    for k in ("A", "masse", "perimetre", "Iy", "Wel_y", "Wpl_y", "iy", "Avz", "Avy", "Iz", "Wel_z", "Wpl_z", "iz", "Iw", "d_ame", "cf_tf", "cw_tw"):
        pires.append((ecart(q[k], NOUVEAU[nom][k]), nom, k))
pires.sort(reverse=True)
chk("les cinq recalculés par acier/profiles/familles.calculer (r = 20) : chaque propriété géométrique redonne le fichier à 10⁻⁵ près "
    "(son arrondi à six chiffres)", pires[0][0] < 1e-5, pires[:3])
solveur = T.solveur_scipy()
it = {nom: F.calculer("IPE", dict(zip(("h", "b", "tw", "tf"), DIMS[nom]), r=20.0), torsion_exacte=True, solveur=solveur)["It"] for nom in NOMS}
chk(f"I_t par Saint-Venant (différences finies, {'solveur direct scipy' if solveur else 'solveur du moteur'}) : les cinq redonnent le fichier à 10⁻⁵ près",
    all(ecart(it[n], NOUVEAU[n]["It"]) < 1e-5 for n in NOMS), {n: round(it[n], 4) for n in NOMS})

# ============================================================================================ 4. contre le fabricant
print("\n=== 4 · Contre le catalogue du fabricant (ArcelorMittal 2024-1, p. 48-49)")
PRECISES = ("Iy", "Wel_y", "Wpl_y", "Avz", "Iz", "Wel_z", "Wpl_z")
pire = max((ecart(NOUVEAU[n][k], FABRICANT[n][k]), n, k) for n in NOMS for k in PRECISES)
pire_av = max((ecart(ANCIEN[n][k], FABRICANT[n][k]), n, k) for n in NOMS for k in PRECISES)
chk(f"I_y, W_el, W_pl, A_v,z, I_z des cinq à 0,1 % du fabricant après correction (pire : {pire[1]} {pire[2]} {pire[0] * 100:.3f} %) ; avec "
    f"l'ancien rayon jusqu'à {pire_av[0] * 100:.2f} % ({pire_av[1]} {pire_av[2]})", pire[0] < 1e-3 and pire_av[0] > 0.015, (pire, pire_av))
chk("d = h − 2·t_f − 2·r = 679 mm imprimé (le fabricant confirme r = 20 ; 685 avec r = 17) ; la surface AL imprimée retrouvée à 0,02 %",
    all(abs(NOUVEAU[n]["d_ame"] - FABRICANT[n]["d"]) <= 0.25 and abs(ANCIEN[n]["d_ame"] - FABRICANT[n]["d"]) >= 5.75 for n in NOMS)
    and all(ecart(NOUVEAU[n]["perimetre"], FABRICANT[n]["AL"]) < 2e-4 for n in NOMS))
chk("I_t : à 0,5 % du fabricant (−0,19 à +0,30 %) — CAUSE : la méthode, Saint-Venant exact contre la formule approchée du fabricant ; "
    "avec l'ancien rayon −2,1 à −4,2 %", all(ecart(NOUVEAU[n]["It"], FABRICANT[n]["It"]) < 5e-3 for n in NOMS)
    and all(ANCIEN[n]["It"] < 0.98 * FABRICANT[n]["It"] for n in NOMS), {n: round((NOUVEAU[n]["It"] / FABRICANT[n]["It"] - 1) * 100, 3) for n in NOMS})
# I_w du fabricant = I_z des SEULES semelles (2·t_f·b³/12) × (h − t_f)²/4 ; le catalogue du dépôt prend I_z entier
iw_semelles = {n: 2 * (DIMS[n][3] / 10) * (DIMS[n][1] / 10) ** 3 / 12 * ((DIMS[n][0] - DIMS[n][3]) / 10) ** 2 / 4 / 1e3 for n in NOMS}
chk("I_w : + 0,32 à + 0,41 % au-dessus du fabricant — CAUSE : la méthode ; la formule du fabricant (I_z des semelles seules × (h − t_f)²/4, "
    "recalculée ici) redonne ses chiffres à 0,1 %, celle du dépôt prend I_z entier (inchangée dans ce lot, docs/validation/profiles_ipe750_2026-12-01.md)",
    all(ecart(iw_semelles[n], FABRICANT[n]["Iw"]) < 1e-3 for n in NOMS)
    and all(0.003 < NOUVEAU[n]["Iw"] / 1e3 / FABRICANT[n]["Iw"] - 1 < 0.005 for n in NOMS),
    {n: (round(iw_semelles[n], 1), FABRICANT[n]["Iw"], round(NOUVEAU[n]["Iw"] / 1e3, 1)) for n in NOMS})
chk("A : l'aire IMPRIMÉE p. 48 est celle de l'ancien rayon (r = 17 : à 0,02 % près), pas celle de r = 20 (+ 0,35 à + 0,56 %) — CAUSE : "
    "incohérence interne du catalogue du fabricant (son I_y, son d, son A_v,z et son AL sont ceux de r = 20) ; l'aire livrée est celle du contour",
    all(ecart(ANCIEN[n]["A"], FABRICANT[n]["A"]) < 2e-4 and 0.003 < NOUVEAU[n]["A"] / FABRICANT[n]["A"] - 1 < 0.006 for n in NOMS))
chk("i_y, i_z : imprimés TRONQUÉS au millimètre (29,7 pour 29,76 ; 5,2 pour 5,27) — retrouvés par troncature des valeurs livrées",
    all(math.floor(NOUVEAU[n]["iy"] * 10) / 10 == FABRICANT[n]["iy"] or math.floor(NOUVEAU[n]["iy"] * 10 + 1e-9) / 10 == FABRICANT[n]["iy"] for n in NOMS)
    and all(math.floor(NOUVEAU[n]["iz"] * 10) / 10 == FABRICANT[n]["iz"] for n in NOMS),
    {n: (NOUVEAU[n]["iy"], FABRICANT[n]["iy"], NOUVEAU[n]["iz"], FABRICANT[n]["iz"]) for n in NOMS})
chk("G : le fabricant imprime la masse de la désignation (134, 147…) ; la masse livrée est A × 7 850 kg/m³ (134,67…), à 0,9 % au plus",
    all(ecart(NOUVEAU[n]["masse"], FABRICANT[n]["G"]) < 9e-3 and abs(NOUVEAU[n]["masse"] - NOUVEAU[n]["A"] * 0.785) < 1e-3 for n in NOMS))

# ============================================================================================ 5. la méta, l'outil
print("\n=== 5 · La méta du catalogue et l'outil de transcription")
m = CATALOGUE["meta"]
cor = m.get("corrections", [])
# (24/12/2026, suit) la version 2 du 01/12/2026 est suivie d'autres corrections (tests/test_profiles_torsion.py) : la trace de celle-ci
# reste la première, et elle seule nomme les cinq
chk("la méta : la trace de la correction du 01/12/2026 (date, profilés, r 17 → 20, source, mesure), la première et la seule des cinq, la source "
    "dans la liste, la mesure dans « contrôle »", m["version"] == T.VERSION and cor[0]["date"] == "2026-12-01" and cor[0]["profils"] == NOMS
    and [c for c in cor if set(c["profils"]) & set(NOMS)] == cor[:1]
    and (cor[0]["avant"], cor[0]["apres"], cor[0]["champ"]) == (17.0, 20.0, "r") and "ArcelorMittal" in cor[0]["source"]
    and any("ArcelorMittal" in s and "IPE 750" in s for s in m["sources_dimensions"]) and cor[0]["mesure"] in m["controle"]
    and os.path.isfile(os.path.join(RACINE, cor[0]["mesure"])), m.get("corrections"))
chk("l'outil de transcription refait la correction (CORRECTION_IPE_750 : les cinq, r 17 → 20, la même remarque) ; sa version : 3 depuis le "
    "24/12/2026",
    T.CORRECTION_IPE_750["profils"] == NOMS and (T.CORRECTION_IPE_750["avant"], T.CORRECTION_IPE_750["apres"]) == (17.0, 20.0)
    and all(CATALOGUE["profils"][i]["note"] == T.CORRECTION_IPE_750["note"] for i in RANGS) and T.VERSION == 3)
rec0 = copy.deepcopy(CATALOGUE["profils"][RANGS[0]])
neuf = T.recalculer(rec0, {**rec0["dims"], "_note": T.CORRECTION_IPE_750["note"]}, solveur=solveur)
chk("tools/transcrire_profiles.recalculer redonne l'enregistrement livré, à l'octet (même méthode, même arrondi, même ordre des clés)",
    json.dumps(neuf, ensure_ascii=False) == json.dumps(CATALOGUE["profils"][RANGS[0]], ensure_ascii=False))

# ------------------------------------------------------------------ à l'écran : la Bibliothèque Acier (aperçu, fiche)
import html  # noqa: E402
import re  # noqa: E402

from api_web import biblio_acier as B  # noqa: E402


def cotes(h_: str, ident: str) -> list:
    m = re.search(rf'<svg id="{ident}".*?</svg>', h_, re.S)
    return [re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", t))) for t in re.findall(r"<text[^>]*>(.*?)</text>", m.group(0) if m else "", re.S)]


vus = {}
for nom in NOMS:
    o = B.consulter("profils", {"familles": "IPE", "profil": nom})
    vus[nom] = (cotes(o["bande"], "bib_apr"), cotes(o["pourquoi"], "bib_sec"), html.unescape(re.sub(r"<[^>]+>", "", o["pourquoi"])))
chk("à l'écran (Bibliothèque Acier) : l'aperçu ET la fiche de chacun dessinent la section à sa hauteur exacte (h = 779 pour le 750 × 220) "
    "avec r = 20 ; la fiche dit la remarque (r = 20 mm du fabricant, 17 dans l'ancienne source)",
    all(f"h={DIMS[n][0]:g}" in vus[n][0] and f"h={DIMS[n][0]:g}" in vus[n][1] and "r=20" in vus[n][0] and "r=20" in vus[n][1]
        and T.CORRECTION_IPE_750["note"].replace("_", "") in vus[n][2] for n in NOMS) and "h=779" in vus["IPE 750x220"][1],
    {n: [x for x in vus[n][1] if x.startswith(("h=", "r="))] for n in NOMS})

# ============================================================================================ 6. mutations
print("\n=== 6 · Mutations")
m1 = copy.deepcopy(CATALOGUE)
m1["profils"][RANGS[2]]["dims"]["r"] = 17.0
m1["profils"][RANGS[2]].update(ANCIEN["IPE 750x173"])
chk("mutation « IPE 750x173 remis à r = 17 (ses anciennes valeurs) » : le contrôle du fichier rougit", bool(ecarts_fichier(m1)))
m2 = copy.deepcopy(CATALOGUE)
next(p for p in m2["profils"] if p["nom"] == "IPE 600")["Iy"] += 1.0
chk("mutation « I_y de l'IPE 600 + 1 cm⁴ » : l'empreinte des 1 414 autres rougit", empreintes(m2)[1] != EMPREINTE_AUTRES)
m3 = copy.deepcopy(CATALOGUE)
m3["profils"][RANGS[0]]["Iy"] = float(FABRICANT["IPE 750x134"]["Iy"])
chk("mutation « I_y du 750 × 134 recopié du fabricant (151 890) » : le contrôle du fichier rougit — les valeurs livrées sont calculées, jamais recopiées",
    bool(ecarts_fichier(m3)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
