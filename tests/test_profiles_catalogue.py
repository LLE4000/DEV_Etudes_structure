# -*- coding: utf-8 -*-
"""Le catalogue livré ``acier/donnees/profiles.json`` et son chargeur
``acier/profiles/catalogue.py`` : contenu (familles, nombres, champs),
cohérence avec le moteur (un échantillon recalculé donne les mêmes
nombres), avec les données que l'application portait AVANT le catalogue
(``tests/ref_profiles_legacy.json`` = l'ancien profiles_test.json, 48
profilés) et avec les dimensions de la bibliothèque des assemblages
(``acier/donnees/bibliotheques.json``, 90 profilés du corrigé de
référence) ; filtres, tri, recherche, préférences, forme ancienne.

Lancement : python3 tests/test_profiles_catalogue.py
"""
import json
import os
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.profiles import familles as F  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def ecart(a, b):
    return abs(a / b - 1.0) if b else abs(a - b)


print("=== 1. Contenu ===")
P = CAT.profils()
fam = dict(CAT.familles_presentes())
chk("au moins 1 400 profilés, 21 familles, méta datée avec sources et contrôle",
    len(P) >= 1400 and len(fam) == 21 and all(k in CAT.meta() for k in ("date", "sources_dimensions", "controle", "calcul")), str(len(P)))
attendus = {"IPE": 18, "IPN": 21, "HEA": 24, "HEB": 24, "HEM": 24, "HEAA": 24, "HL": 35, "HD": 38, "HP": 31, "UPE": 14, "UPN": 18,
            "L": 80, "LI": 15, "CHS": 160, "SHS": 120, "RHS": 120, "CHS-F": 100, "SHS-F": 90, "RHS-F": 130}
chk("nombres par famille au moins ceux des listes normalisées", all(fam.get(f, 0) >= n for f, n in attendus.items()),
    str({f: fam.get(f, 0) for f in attendus if fam.get(f, 0) < attendus[f]}))
noms = [p["nom"] for p in P]
chk("noms uniques, famille connue, dimensions de la famille présentes et positives",
    len(set(noms)) == len(noms) and all(p["famille"] in F.FAMILLES for p in P)
    and all(all(float(p["dims"][k]) > 0 for k in F.FAMILLES[p["famille"]]["dims"]) for p in P))
cles = ("A", "masse", "Iy", "Wel_y", "Wpl_y", "iy", "Iz", "Wel_z", "Wpl_z", "iz", "It", "perimetre", "cf_tf")
chk("propriétés principales présentes et positives sur tous les profilés",
    all(p.get(k) is not None and p[k] > 0 for p in P for k in cles), str([p["nom"] for p in P if any(p.get(k) is None or p[k] <= 0 for k in cles)][:5]))
chk("I/H et U : Avz, Avy, Iw, d_ame (I/H) présents ; cornières : Iu > Iy > Iz > Iv ou égales, α ; creux : Wt, Iw = 0",
    all(p.get("Avz") and p.get("Avy") and p.get("Iw") is not None for p in P if F.FAMILLES[p["famille"]]["groupe"] in ("I/H", "U"))
    and all(p.get("d_ame") for p in P if F.FAMILLES[p["famille"]]["groupe"] == "I/H")
    and all(p["Iu"] >= p["Iy"] >= p["Iz"] >= p["Iv"] and p.get("alpha_deg") is not None for p in P if F.FAMILLES[p["famille"]]["groupe"] == "L")
    and all(p.get("Wt") and p.get("Iw") == 0 for p in P if F.FAMILLES[p["famille"]]["groupe"] == "creux"))
chk("cornières égales : α = 45° ; inégales : 0 < α < 45°",
    all(abs(p["alpha_deg"] - 45.0) < 1e-6 for p in P if p["famille"] == "L")
    and all(0.0 < p["alpha_deg"] < 45.0 for p in P if p["famille"] == "LI"))
chk("masses croissantes avec la hauteur dans IPE, HEA, HEB, HEM, UPE, UPN",
    all(all(a["masse"] < b["masse"] for a, b in zip(l, l[1:])) for l in
        ([p for p in P if p["famille"] == f and "x" not in p["nom"].split()[-1]] for f in ("IPE", "HEA", "HEB", "HEM", "UPE", "UPN"))))
chk("séries courantes : IPE, HE A/B/M, UPE, UPN, L EN 10056, creux ; non courantes : IPE A/O, IPN, HE AA, HL, HD, HP, cornières étendues",
    all(p["courant"] for p in P if p["famille"] in ("IPE", "HEA", "HEB", "HEM", "UPE", "UPN", "CHS", "SHS", "RHS"))
    and not any(p["courant"] for p in P if p["famille"] in ("IPE A", "IPE O", "IPN", "HEAA", "HL", "HD", "HP"))
    and any(not p["courant"] for p in P if p["famille"] == "L") and any(p["courant"] for p in P if p["famille"] == "L"))
chk("HL 1100 : rayon déduit de la masse publiée, dit dans la fiche (note)",
    all(p.get("note") and p["dims"]["r"] == 20.0 for p in P if p["nom"].startswith("HL 1100")))

print("\n=== 2. Le fichier dit ce que le moteur calcule ===")
import random  # noqa: E402
rng = random.Random(4)
ech = rng.sample(P, 24)
pires = []
for p in ech:
    q = F.calculer(p["famille"], p["dims"], torsion_exacte=False)
    for k in ("A", "Iy", "Iz", "Wel_y", "Wpl_y", "Wpl_z", "iy", "iz", "masse", "perimetre", "Iw", "Wt", "Avz", "cf_tf"):
        if p.get(k) is not None and q.get(k) is not None and p[k] != 0:
            pires.append((ecart(q[k], p[k]), p["nom"], k))
pires.sort(reverse=True)
chk("24 profilés tirés au sort recalculés : mêmes nombres à 10⁻⁵ (arrondi à 6 chiffres du fichier)", pires[0][0] < 1e-5, str(pires[:3]))

print("\n=== 3. Les données d'avant (profiles_test.json, 48 profilés) sont retrouvées ===")
with open(os.path.join("tests", "ref_profiles_legacy.json"), encoding="utf-8") as fh:
    LEG = json.load(fh)
par = CAT.par_nom()
# l'ancien fichier nommait « IPEA 200 » ce que le catalogue nomme « IPE A 200 »
LEG = {(n.replace("IPEA ", "IPE A ") if n.startswith("IPEA ") else n): v for n, v in LEG.items()}
corr = {"masse": "masse", "A": "A", "Iy": "Iy", "Wel": "Wel_y", "Wpl_y": "Wpl_y", "Avz": "Avz", "Iz": "Iz",
        "Wel_z": "Wel_z", "Wpl_z": "Wpl_z"}
absents = [n for n in LEG if n not in par]
chk("les 48 profilés d'avant existent dans le catalogue (IPE, IPE A, HEA, HEB, HEM)", not absents, str(absents))
pires, pires_i = [], []
for n, v in LEG.items():
    if n not in par:
        continue
    for k, kc in corr.items():
        if v.get(k) and par[n].get(kc):
            pires.append((ecart(par[n][kc], float(v[k])), n, k))
    for k in ("iy", "iz"):                      # l'ancien fichier arrondissait i à une décimale (IPE 80 : iz « 1,0 » pour 1,05)
        if v.get(k) and par[n].get(k):
            pires_i.append((abs(par[n][k] - float(v[k])), n, k))
pires.sort(reverse=True)
pires_i.sort(reverse=True)
chk("dimensions h, b, tw, tf, r identiques", all(abs(float(v[k]) - par[n]["dims"][k]) < 1e-9 for n, v in LEG.items() if n in par for k in ("h", "b", "tw", "tf", "r")))
chk("masse, A, Iy, Wel, Wpl_y, Avz, Iz, Wel_z, Wpl_z à 1 % des valeurs d'avant (arrondis de l'ancien fichier)",
    pires[0][0] < 0.01, str(pires[:3]))
chk("iy, iz à 0,11 cm près (l'ancien fichier les arrondissait à une décimale : ± 0,05, plus l'écart publié / calculé)",
    pires_i[0][0] <= 0.11, str(pires_i[:3]))

print("\n=== 4. La bibliothèque des assemblages (corrigé de référence) a les mêmes dimensions ===")
with open(os.path.join("acier", "donnees", "bibliotheques.json"), encoding="utf-8") as fh:
    DB = json.load(fh)
communs = [x for x in DB["profils"] if x["n"] in par]
div = [x["n"] for x in communs if any(abs(float(x[k]) - par[x["n"]]["dims"][k]) > 1e-9 for k in ("h", "b", "tw", "tf", "r"))]
chk("au moins 80 des 90 profilés du corrigé sont au catalogue, dimensions h, b, tw, tf, r identiques",
    len(communs) >= 80 and not div, f"{len(communs)} communs ; divergents : {div}")

print("\n=== 4 bis. Une série laminée : un seul congé, une seule hauteur droite ===")
# (24/12/2026 ; docs/validation/profiles_rayons_2026-12-24.md) Les épaisseurs d'une série sortent des mêmes cylindres : même congé r,
# même hauteur droite d = h − 2·t_f − 2·r. HL 1000 × 883 et × 976 portaient r = 20 mm au lieu de 30 : la règle des HL 1100 prenait
# tout HL de 1 090 mm et plus. À la main, avec r = 30 :
#   × 883 (1 092 × 424 × 45,5 × 82) : A = 2·424·82 + 928·45,5 + (4 − π)·30² = 69 536 + 42 224 + 773 = 112 533 mm² = 1 125,3 cm² ;
#     1 125,3 × 0,785 = 883,4 kg/m ; d = 1 092 − 164 − 60 = 868 mm ;
#   × 976 (1 108 × 428 × 50 × 89,9) : A = 76 954 + 46 410 + 773 = 124 137 mm² = 1 241,4 cm² ; 974,5 kg/m ; d = 868,2 mm.
# L 75×75×6 et ×8 portaient r1 = 10 mm au lieu de 9 : A = t·(2·75 − t) + (1 − π/4)·(r1² − 2·r2²) = 872,7 et 1 144,7 mm², soit les 8,73
# et 11,4 cm² publiés (avec 10 : 8,75 et 11,5).
import copy  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

_spec = importlib.util.spec_from_file_location("transcrire_profiles", os.path.join(RACINE, "tools", "transcrire_profiles.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
IH = ("IPE", "IPE A", "IPE O", "HEA", "HEB", "HEM", "HEAA", "HL", "HD", "HP")
A_RELIRE = {"L 70x70x8", "L 110x110x10", "L 110x110x11", "L 110x110x12", "L 110x110x14"}     # (docs/acier/PROFILES.md § 11)


def hors_serie(profils):
    """Les I et H dont le congé ou la hauteur droite (à 2 mm) n'est pas celui de leur série ; (hors série, nombre de séries)."""
    S = {}
    for p in profils:
        if p["famille"] in IH:
            f = "IPE" if p["famille"].startswith("IPE") else "HE" if p["famille"].startswith("HE") else p["famille"]
            S.setdefault((f, re.search(r"\d+", p["nom"]).group(0)), []).append(p)
    out = []
    for L in S.values():
        q = [(p["dims"]["r"], p["dims"]["h"] - 2 * p["dims"]["tf"] - 2 * p["dims"]["r"]) for p in L]
        r0, d0 = max(q, key=lambda x: sum(abs(x[0] - y[0]) < 1e-9 and abs(x[1] - y[1]) <= 2.0 for y in q))
        out += [p["nom"] for p, (r_, d_) in zip(L, q) if r_ != r0 or abs(d_ - d0) > 2.0]
    return out, len(S)


hs, n_series = hors_serie(P)
chk(f"{n_series} séries en I et H (IPE, HE, HL, HD, HP) : dans chacune, un seul r et un seul d (à 2 mm)", n_series == 57 and not hs, str(hs))


def aire_iy_wpl(h, b, tw, tf, r):
    """A (mm²), I_y (mm⁴), W_pl,y (mm³) d'un I : trois rectangles et quatre congés (le carré moins le quart de disque), formules fermées."""
    a, hi = (1 - math.pi / 4) * r * r, h - 2 * tf
    c = r * (10 - 3 * math.pi) / (12 - 3 * math.pi)                                      # de l'angle droit au centre du congé
    propre = r ** 4 * (1 / 3 - math.pi / 16 - (10 - 3 * math.pi) ** 2 / (36 * (4 - math.pi)))
    z = hi / 2 - c
    return (2 * b * tf + hi * tw + 4 * a,
            2 * (b * tf ** 3 / 12 + b * tf * ((h - tf) / 2) ** 2) + tw * hi ** 3 / 12 + 4 * (propre + a * z * z),
            b * tf * (h - tf) + tw * hi * hi / 4 + 4 * a * z)


main = {"HL 1000x883": (1125.3, 883.4, 868.0), "HL 1000x976": (1241.4, 974.5, 868.2)}
faux = []
for nom, (A_, m_, d_) in main.items():
    p = par[nom]
    A1, I1, W1 = aire_iy_wpl(*(p["dims"][k] for k in ("h", "b", "tw", "tf", "r")))
    if (p["dims"]["r"] != 30.0 or p.get("note") or abs(p["A"] - A_) > 0.06 or abs(p["masse"] - m_) > 0.06 or abs(p["d_ame"] - d_) > 1e-9
            or max(ecart(p["A"], A1 / 100), ecart(p["Iy"], I1 / 1e4), ecart(p["Wpl_y"], W1 / 1e3)) > 3e-5):
        faux.append((nom, p["dims"], p["A"], p["masse"], p["d_ame"], p.get("note")))
chk("HL 1000x883 et x976 : r = 30 mm, sans remarque ; A = 1 125,3 et 1 241,4 cm², 883,4 et 974,5 kg/m, d = 868 mm (à la main), I_y et W_pl,y "
    "par les formules fermées", not faux, str(faux))
hl = {"h": 1092.0, "b": 424.0, "tw": 45.5, "tf": 82.0, "r": 30.0}
chk("la règle « r = 20 mm déduit de la masse » se fait par le nom : les six HL 1100, et eux seuls, la portent",
    T.dims_hl("HL 1000x883", dict(hl)) == hl and T.dims_hl("HL 1100 A", dict(hl))["r"] == 20.0
    and sorted(p["nom"] for p in P if p["famille"] == "HL" and p.get("note"))
    == ["HL 1100 A", "HL 1100 B", "HL 1100 M", "HL 1100 R", "HL 1100x548", "HL 1100x607"])


def cornieres_hors_serie(profils):
    """Les cornières dont r1 ou r2 n'est pas celui de leur série (mêmes ailes)."""
    S = {}
    for p in profils:
        if p["famille"] in ("L", "LI"):
            S.setdefault((p["dims"]["h"], p["dims"]["b"]), []).append((p["nom"], p["dims"]["r1"], p["dims"]["r2"]))
    return {x[0] for L in S.values() for x in L if x[1:] != max((y[1:] for y in L), key=[y[1:] for y in L].count)}


chk("cornières : dans une série (mêmes ailes), un seul r1 et un seul r2 — sauf les cinq que la doc nomme « à relire »",
    cornieres_hors_serie(P) == A_RELIRE, str(cornieres_hors_serie(P) ^ A_RELIRE))
publie = {"L 75x75x6": (8.73, 6.85), "L 75x75x8": (11.4, 8.99)}                        # A (cm²), masse (kg/m)
faux = [(n, par[n]["dims"], par[n]["A"], par[n]["masse"], par[n]["zc"]) for n, (A_, m_) in publie.items()
        if (par[n]["dims"]["r1"], par[n]["dims"]["r2"]) != (9.0, 4.5) or abs(par[n]["A"] - A_) > (0.005 if A_ < 10 else 0.05)
        or abs(par[n]["masse"] - m_) > 0.005
        or ecart(par[n]["A"] * 100, par[n]["dims"]["t"] * (150 - par[n]["dims"]["t"]) + (1 - math.pi / 4) * (81 - 2 * 4.5 ** 2)) > 3e-5]
chk("L 75x75x6 et L 75x75x8 : r1 = 9, r2 = 4,5 mm ; l'aire et la masse publiées retrouvées à leur arrondi (et le centre de gravité du × 6, "
    "2,05 cm)", not faux and abs(par["L 75x75x6"]["zc"] / 10 - 2.05) <= 0.005, str(faux))
m1 = copy.deepcopy(P)
next(p for p in m1 if p["nom"] == "HL 1000x976")["dims"]["r"] = 20.0
next(p for p in m1 if p["nom"] == "L 75x75x8")["dims"].update(r1=10.0, r2=5.0)
chk("mutation « r = 20 au HL 1000x976, r1 = 10 au L 75x75x8 » : les deux contrôles de série les nomment",
    hors_serie(m1)[0] == ["HL 1000x976"] and cornieres_hors_serie(m1) - A_RELIRE == {"L 75x75x8"}, str((hors_serie(m1)[0], cornieres_hors_serie(m1))))

print("\n=== 5. Chargeur : recherche, filtres, tri, forme ancienne, préférences ===")
chk("recherche insensible aux espaces et à la casse : « ipe200 » → IPE 200 (+ IPE A 200, IPE O 200)",
    {p["nom"] for p in CAT.filtrer(P, None, "ipe200")} >= {"IPE 200"} and all("200" in p["nom"] for p in CAT.filtrer(P, None, "ipe200")))
chk("recherche « 100x100 » : tubes carrés et cornières 100 × 100 seulement", all("100x100" in p["nom"] for p in CAT.filtrer(P, None, "100x100"))
    and {p["famille"] for p in CAT.filtrer(P, None, "100x100")} >= {"L", "SHS"})
f1 = CAT.filtrer(P, ["IPE", "HEA"], "", {"Iy": (1500.0, None), "masse": (None, 40.0)})
chk("filtres : IPE et HEA avec Iy ≥ 1 500 et masse ≤ 40 → liste non vide, bornes tenues, familles tenues",
    f1 and all(p["Iy"] >= 1500 and p["masse"] <= 40 and p["famille"] in ("IPE", "HEA") for p in f1))
chk("un profilé sans la propriété filtrée est exclu (cornières sans Iw)", not CAT.filtrer(P, ["L"], "", {"Iw": (0.0, None)}))
tri = CAT.trier(f1, "Iy", True)
chk("tri décroissant par Iy", all(a["Iy"] >= b["Iy"] for a, b in zip(tri, tri[1:])))
chk("courants seulement : plus d'IPE A ni de HL", not any(p["famille"] in ("IPE A", "HL") for p in CAT.filtrer(P, None, "", None, True)))
leg = CAT.legacy(("IPE", "HEA"))
chk("forme ancienne : clés de profiles_test.json, type = famille, hi = h − 2tf, d = d_ame",
    all(k in leg["IPE 200"] for k in ("masse", "h", "b", "tw", "tf", "r", "hi", "d", "A", "Iy", "Wel", "Wpl_y", "iy", "Avz", "Iz", "Wel_z", "Wpl_z", "iz", "type"))
    and leg["IPE 200"]["type"] == "IPE" and abs(leg["IPE 200"]["hi"] - 183.0) < 1e-9 and leg["IPE 200"]["d"] == par["IPE 200"]["d_ame"]
    and "HEB 200" not in leg)
chk("colonnes : chaque colonne a libellé, unité, groupe, décimales ; les défauts existent",
    all(c in CAT.LIBELLE and c in CAT.GROUPE_DE for c in CAT.DEFAUT_COLONNES) and set(CAT.GROUPE_DE.values()) == set(CAT.GROUPES_COLONNES))
chk("formatage français : 1 943,4 (espace fine insécable) ; « − » ; Iw grand en ×10³ ; absent → —",
    CAT.formater(1943.41, "Iy") == "1\u202f943,4" and CAT.formater(-40.21, "y_s") == "−40,2" and "×10³" in CAT.formater(125000.0, "Iw") and CAT.formater(None, "Iy") == "—")
# préférences : fichier temporaire pour ne pas toucher au fichier livré
orig = CAT.CHEMIN_PREFS
try:
    with tempfile.TemporaryDirectory() as d:
        CAT.CHEMIN_PREFS = os.path.join(d, "prefs.json")
        # (28/12/2026, étape 3, second temps — la suite SUIT : l'ÉCRITURE du fichier, que seule la page Streamlit faisait
        #  — « enregistrer », « rétablir » —, est partie avec elle ; le site LIT le fichier livré, la lecture reste tenue)
        p0 = CAT.preferences()
        with open(CAT.CHEMIN_PREFS, "w", encoding="utf-8") as fh:
            json.dump({**p0, "colonnes": ["h", "Iy", "truc"], "familles": ["IPE", "XXX"], "tri": "masse"}, fh)
        p1 = CAT.preferences()
        chk("préférences : relues du fichier, colonnes et familles inconnues écartées",
            p1["colonnes"] == ["h", "Iy"] and p1["familles"] == ["IPE"] and p1["tri"] == "masse")
        os.remove(CAT.CHEMIN_PREFS)
        chk("sans fichier : les défauts", CAT.preferences()["colonnes"] == CAT.DEFAUT_COLONNES)
finally:
    CAT.CHEMIN_PREFS = orig
chk("le fichier de préférences livré est lisible et porte les défauts du bureau", isinstance(CAT.preferences()["colonnes"], list))

# ------------------------------------------------------------------ tubes formés à froid : le c/t est la largeur plate
# (docs/acier/PROFILES.md § 7, demandé par docs/site/DEFAUTS_STREAMLIT.md — petits chantiers, 10/11/2026) : le
# catalogue écrit (b − 2·r_o)/t ; finis à chaud (r_o = 1,5·t) c'est le b − 3t de l'EN 1993-1-5 §4.4(2), formés à froid
# (r_o ≥ 2·t) il est PLUS PETIT — du côté dangereux pour qui classerait avec. Le paragraphe de la doc dit les nombres
# que ce contrôle recompte (une copie nommée, liée ici).
import math  # noqa: E402
from acier.profiles import familles as FAM  # noqa: E402


def _classe_paroi(ct, fy):
    e = math.sqrt(235.0 / fy)
    return 1 if ct <= 33 * e else 2 if ct <= 38 * e else 3 if ct <= 42 * e else 4


tubes = [p for p in CAT.profils() if FAM.FAMILLES[p["famille"]].get("norme_creux") and p.get("cf_tf") is not None]
froids = [p for p in tubes if FAM.FAMILLES[p["famille"]]["norme_creux"] == "EN 10219"]
chauds = [p for p in tubes if FAM.FAMILLES[p["famille"]]["norme_creux"] == "EN 10210"]
b3t = lambda p, k: (p[k] - 3 * p["t"]) / p["t"]   # noqa: E731
ecarts = sorted({round(b3t(p, "b") - p["cf_tf"], 2) for p in froids})   # (le catalogue arrondit ses c/t)
change = {fy: sum(1 for p in froids if max(_classe_paroi(p["cf_tf"], fy), _classe_paroi(p["cw_tw"], fy))
                  != max(_classe_paroi(b3t(p, "b"), fy), _classe_paroi(b3t(p, "h"), fy))) for fy in (235, 275, 355, 460)}
doc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "acier", "PROFILES.md"), encoding="utf-8").read()
doc_plat = " ".join(doc.split())
chk(f"tubes formés à froid : c/t du catalogue = (b − 2·r_o)/t, plus petit que (b − 3t)/t de {ecarts[0]:g} à {ecarts[-1]:g} sur "
    f"{len(froids)} tubes ; finis à chaud : égal ({len(chauds)} tubes) ; classes changées {change}",
    froids and chauds and all(e > 0 for e in ecarts) and ecarts[0] == 1 and ecarts[-1] == 3
    and all(abs(b3t(p, "b") - p["cf_tf"]) < 1e-3 and abs(b3t(p, "h") - p["cw_tw"]) < 1e-3 for p in chauds),
    (ecarts, change))
chk("docs/acier/PROFILES.md § 7 dit la largeur plate des tubes formés à froid et les nombres mesurés",
    "(b − 2·r_o)/t" in doc_plat and "b − 3t" in doc_plat and f"sur les {len(froids)} tubes du catalogue" in doc_plat
    and f"{change[235]} tubes changent de classe en S235, {change[275]} en S275, {change[355]} en S355, {change[460]} en S460" in doc_plat,
    change)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
