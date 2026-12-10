# -*- coding: utf-8 -*-
"""LA RECETTE du moteur de la section quelconque (refonte, partie 3/4) : tout ce que liste le chantier « sections_moteur »
(§ Tests), contre un ORACLE INDÉPENDANT écrit dans les tests — aucun appel au moteur pour l'attendu.

    /usr/bin/python3.12 tests/test_rdm_section_recette.py

DEUX ORACLES, par deux autres chemins que le moteur (qui assemble une frontière exacte et l'intègre par Green) :
  - les FORMES FERMÉES écrites ici : intervalles du « Plat percé », anneaux et secteurs de couronne, profil en I à
    congés, lunules des fentes à flancs parallèles, demi-disques ; elles portent les chiffres du cahier (§ 6) ;
  - l'INTÉGRATION PAR TRANCHES de tests/oracle_section.py : la matière lue droite par droite (traversées exactes, règle
    du document réécrite d'après le contrat), intégrée en z par Gauss-Legendre entre les événements ; elle sait lire tout
    document (coupes obliques, arcs à cheval sur 0°, fibres selon les axes principaux, axes plastiques). Elle est
    d'abord ÉPROUVÉE sur les formes fermées (§ 0), puis sert de référence.
Exactitude exigée : 10⁻⁹ relatif sur A, I, W, Wpl ; 10⁻⁹ × la taille du modèle sur G et les fibres (le cahier tolère
0,1 % et 0,1 mm). Les ÉCARTS trouvés par cette recette et par tests/test_rdm_section_hasard.py — un arc presque plat
refusé à tort, ses inerties fausses de 10⁻³, ses points communs avec un cercle faux de 6·10⁻⁷ mm, les fibres principales
d'une section symétrique échangées au gré d'un arrondi — sont corrigés dans le moteur et gardés ici (§ 3). Puis les
MUTATIONS : chacune doit faire rougir au moins un contrôle (§ 4) ; enfin le chemin de production chargé SANS numpy ni
scipy (§ 5).
"""
import json
import math
import os
import subprocess
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.normpath(os.path.join(ICI, ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)

import oracle_section as OR  # noqa: E402  (l'oracle : aucun import du moteur)
from rdm import geometrie_frontiere as GF  # noqa: E402
from rdm import geometrie_intersections as GI  # noqa: E402
from rdm import geometrie_plane as GP  # noqa: E402
from rdm import section_caracteristiques as SC  # noqa: E402
from rdm import section_formes as SF  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_migration as SM  # noqa: E402

OK, KO = [], []
TABLEAU = []                     # (cas, attendu, obtenu, écart) : le tableau du rapport


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def doc(*objets, **cles):
    d = {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": list(objets)}
    d.update(cles)
    return d


def plein(i, forme, **k):
    return dict({"id": i, "role": "plein", "forme": forme}, **k)


def trou(i, forme, **k):
    return dict({"id": i, "role": "trou", "forme": forme}, **k)


def coupe(i, point, angle, enleve, **k):
    return dict({"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": list(point), "angle": angle, "enleve": enleve}}, **k)


_ORACLES = {}


def oracle(d):
    """L'oracle d'un document (gardé : il ne dépend pas du moteur, les mutations le réutilisent)."""
    cle = json.dumps(d, sort_keys=True)
    if cle not in _ORACLES:
        _ORACLES[cle] = OR.Oracle(d)
    return _ORACLES[cle]


PIRE = {"ecart": 0.0, "cas": ""}


def confronter(nom, d, seuil=1e-9):
    """Le moteur contre l'oracle par tranches, grandeur par grandeur et fibre par fibre (directions du moteur)."""
    r, o = SL.calculer(d), oracle(d)
    if not r["ok"]:
        chk(nom + " : le moteur calcule", False, r["signalements"])
        return r, o
    e = OR.comparer(r, o)
    k = max(e, key=e.get)
    if e[k] > PIRE["ecart"]:
        PIRE.update(ecart=e[k], cas=f"{nom} ({k})")
    chk(f"{nom} : A, G, Iy, Iz, Iyz, Ip, I1, I2, les huit fibres (v, W), Wpl,y, Wpl,z = oracle par tranches (pire {k} {e[k]:.1e})",
        e[k] <= seuil, {kk: f"{v:.1e}" for kk, v in e.items() if v > seuil})
    return r, o


def ligne(cas, attendu, obtenu, ecart):
    TABLEAU.append((cas, attendu, obtenu, ecart))


# ================================================================================================ 0 · l'oracle éprouvé
print("=== 0 · L'oracle par tranches, éprouvé sur les formes fermées")
o = OR.Oracle(doc(plein(1, {"type": "plat", "b": 200, "h": 10}, pos=[17, -3])))
chk("rectangle 200 × 10 décentré : A, G, Iy = b·h³/12, Iz = h·b³/12, Wpl,y = b·h²/4, fibres ±5 et ±100 à 10⁻¹⁴",
    rel(o["A"], 2000) < 1e-14 and abs(o["yG"] - 17) < 1e-12 and rel(o["Iy"], 200 * 1000 / 12) < 1e-14 and rel(o["Iz"], 10 * 200 ** 3 / 12) < 1e-14
    and rel(o["Wpl_y"], 200 * 100 / 4) < 1e-14 and abs(o["v"]["haut"] - 5) < 1e-12 and abs(o["v"]["gauche"] - 100) < 1e-12, o.car)
R, r = 550.0, 539.8
o = OR.Oracle(doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2})))
chk("anneau mince Ø 1 100 × 10,2 (les racines des deux cercles, proches) : A = π(R² − r²), I = π(R⁴ − r⁴)/4, Wpl = 4(R³ − r³)/3 à 10⁻¹³",
    rel(o["A"], math.pi * (R * R - r * r)) < 1e-13 and rel(o["Iy"], math.pi * (R ** 4 - r ** 4) / 4) < 1e-13
    and rel(o["Wpl_y"], 4 * (R ** 3 - r ** 3) / 3) < 1e-13, (rel(o["A"], math.pi * (R * R - r * r)), rel(o["Iy"], math.pi * (R ** 4 - r ** 4) / 4)))


def secteur_polaire(ri, re, p1, p2):
    """A, ∫y, ∫z, ∫y², ∫z², ∫yz d'un secteur de couronne (centre à l'origine) : intégrales polaires."""
    d2, d3, d4 = (re ** 2 - ri ** 2) / 2, (re ** 3 - ri ** 3) / 3, (re ** 4 - ri ** 4) / 4
    return (d2 * (p2 - p1), d3 * (math.sin(p2) - math.sin(p1)), d3 * (math.cos(p1) - math.cos(p2)),
            d4 * ((p2 - p1) / 2 + (math.sin(2 * p2) - math.sin(2 * p1)) / 4), d4 * ((p2 - p1) / 2 - (math.sin(2 * p2) - math.sin(2 * p1)) / 4),
            d4 * (math.sin(p2) ** 2 - math.sin(p1) ** 2) / 2)


m = secteur_polaire(40, 50, -math.pi / 6, math.pi / 6)
o = OR.Oracle(doc(plein(1, {"type": "secteur", "r_int": 40, "r_ext": 50, "angle": 0, "ouverture": 60})))
yG = m[1] / m[0]
chk("secteur de couronne À CHEVAL sur 0° : A, y_G, Iy, Iz (intégrales polaires) ; fibre droite 50 − y_G",
    rel(o["A"], m[0]) < 1e-13 and abs(o["yG"] - yG) < 1e-12 and rel(o["Iy"], m[4]) < 1e-13 and rel(o["Iz"], m[3] - m[0] * yG ** 2) < 1e-12
    and abs(o["v"]["droite"] - (50 - yG)) < 1e-12, (o["A"], m[0]))


def hea_fermee(h, b, tw, tf, rc):
    """A, Iy, Iz d'un I à congés : semelles + âme + 4 congés (carré r × r moins quart de disque), formes fermées."""
    A = 2 * b * tf + (h - 2 * tf) * tw + (4 - math.pi) * rc * rc
    z1 = h / 2 - tf
    cz = z1 - rc
    conge_z = rc * (z1 ** 3 - (z1 - rc) ** 3) / 3 - (cz * cz * math.pi * rc * rc / 4 + 2 * cz * rc ** 3 / 3 + math.pi * rc ** 4 / 16)
    Iy = 2 * (b * tf ** 3 / 12 + b * tf * (h / 2 - tf / 2) ** 2) + tw * (h - 2 * tf) ** 3 / 12 + 4 * conge_z
    cy = tw / 2 + rc
    conge_y = rc * (cy ** 3 - (tw / 2) ** 3) / 3 - (cy * cy * math.pi * rc * rc / 4 - 2 * cy * rc ** 3 / 3 + math.pi * rc ** 4 / 16)
    Iz = 2 * tf * b ** 3 / 12 + (h - 2 * tf) * tw ** 3 / 12 + 4 * conge_y
    return A, Iy, Iz


HEA = (190.0, 200.0, 6.5, 10.0, 18.0)
A_hea, Iy_hea, Iz_hea = hea_fermee(*HEA)
o = OR.Oracle(doc(plein(1, {"type": "profil", "famille": "HEA", "nom": "HEA 200"})))
chk("HEA 200 (congés en quarts de cercle) : A, Iy, Iz = formes fermées (semelles, âme, congés) à 10⁻¹⁴",
    rel(o["A"], A_hea) < 1e-14 and rel(o["Iy"], Iy_hea) < 1e-14 and rel(o["Iz"], Iz_hea) < 1e-14, (o["A"], A_hea, o["Iy"], Iy_hea))
cat = {p["nom"]: p for p in json.load(open(os.path.join(RACINE, "acier", "donnees", "profiles.json"), encoding="utf-8"))["profils"]}
chk("les cotes recopiées dans l'oracle (HEA 200, IPE 300, HEB 300, CHS 508 × 10) sont celles du catalogue (acier/donnees/profiles.json)",
    all(tuple(cat[n]["dims"][k] for k in ("h", "b", "tw", "tf", "r")) == v[1:] for n, v in OR.PROFILS.items() if v[0] == "I")
    and (cat["CHS 508x10"]["dims"]["d"], cat["CHS 508x10"]["dims"]["t"]) == OR.PROFILS["CHS 508x10"][1:])

# ================================================================================================ 1 · les trois preuves du cahier
print("\n=== 1 · Les trois preuves du cahier (§ 6)")


def plat_perce(y2):
    """Le plat 200 × 20 et ses évidements 22 × 20 traversants (le 3ᵉ à +50) : les intervalles de matière à la main."""
    trous = sorted((max(a, -100.0), min(b, 100.0)) for a, b in ((y2 - 11, y2 + 11), (39.0, 61.0)) if min(b, 100.0) > max(a, -100.0))
    mat, x = [], -100.0
    for a, b in trous:
        if a > x:
            mat.append((x, a))
        x = max(x, b)
    if x < 100.0:
        mat.append((x, 100.0))
    A = sum(20 * (b - a) for a, b in mat)
    yG = sum(20 * (b - a) * (a + b) / 2 for a, b in mat) / A
    Iz = sum(20 * (b - a) ** 3 / 12 + 20 * (b - a) * ((a + b) / 2 - yG) ** 2 for a, b in mat)
    Iy = sum((b - a) * 20 ** 3 / 12 for a, b in mat)
    reste, ypl = A / 2 / 20, None                       # l'axe vertical d'égales aires
    for a, b in mat:
        if reste <= b - a:
            ypl = a + reste
            break
        reste -= b - a

    def absol(a, b, c):
        if c <= a:
            return ((b - c) ** 2 - (a - c) ** 2) / 2
        if c >= b:
            return ((c - a) ** 2 - (c - b) ** 2) / 2
        return ((c - a) ** 2 + (b - c) ** 2) / 2
    return {"A": A, "yG": yG, "Iy": Iy, "Iz": Iz, "yd": mat[-1][1], "yg": mat[0][0], "y_pl": ypl,
            "Wpl_z": 20 * sum(absol(a, b, ypl) for a, b in mat), "Wpl_y": sum(b - a for a, b in mat) * 100.0}


DOC_PLAT = {y2: doc(plein(1, {"type": "plat", "b": 200, "h": 20}), trou(2, {"type": "rect", "b": 22, "h": 20}, pos=[y2, 0]),
                    trou(3, {"type": "rect", "b": 22, "h": 20}, pos=[50, 0])) for y2 in (100.0, 50.0, 89.0)}
CAHIER_PLAT = {100.0: (33.40, -12.811, 970.05), 50.0: (35.60, -6.180, 1207.96), 89.0: (31.20, -19.603, 751.37)}
for y2, (cA, cy, cI) in CAHIER_PLAT.items():
    r, o = confronter(f"Plat percé, 2ᵉ évidement à y = {y2:+g}", DOC_PLAT[y2])
    f = plat_perce(y2)
    chk(f"Plat percé à y = {y2:+g} : A, y_G, Iz, Iy, W_el,z (deux côtés), W_pl (y et z, axe y_pl) = intervalles à la main (10⁻¹²) ; "
        f"cahier {cA:.2f} cm², {cy} mm, {cI} cm⁴",
        rel(r["A"], f["A"]) < 1e-12 and abs(r["yG"] - f["yG"]) < 1e-12 and rel(r["Iz"], f["Iz"]) < 1e-12 and rel(r["Iy"], f["Iy"]) < 1e-12
        and rel(r["Wel_z_droite"], f["Iz"] / (f["yd"] - f["yG"])) < 1e-12 and rel(r["Wel_z_gauche"], f["Iz"] / (f["yG"] - f["yg"])) < 1e-12
        and rel(r["Wpl_z"], f["Wpl_z"]) < 1e-12 and abs(r["y_pl"] - f["y_pl"]) < 1e-9 and rel(r["Wpl_y"], f["Wpl_y"]) < 1e-12
        and abs(r["A"] / 100 - cA) < 5e-3 and abs(r["yG"] - cy) < 5e-4 and abs(r["Iz"] / 1e4 - cI) < 5e-3,
        (r["A"], f["A"], r["yG"], f["yG"], r["Iz"], f["Iz"], r["Wpl_z"], f["Wpl_z"]))
    ligne(f"Plat percé y₂ = {y2:+g} : A ; y_G ; I_z", f"{cA:.2f} cm² ; {cy} mm ; {cI} cm⁴",
          f"{r['A'] / 100:.4f} ; {r['yG']:.5f} ; {r['Iz'] / 1e4:.4f}", f"{max(rel(r['A'], f['A']), rel(r['Iz'], f['Iz'])):.0e}")
r = SL.calculer(DOC_PLAT[89.0])
f = plat_perce(89.0)
chk("Plat percé à y = +89 : la fibre droite ENLEVÉE n'est pas gardée — bord droit à +78 mm, W_el,z,droit = 76,98 cm³ (le site audité : 62,8)",
    r["fibres"]["droite"]["point"][0] == 78.0 and f["yd"] == 78.0 and abs(r["Wel_z_droite"] / 1e3 - 76.98) < 5e-3, r["fibres"]["droite"])
ligne("Plat percé y₂ = +89 : bord droit ; W_el,z,droit", "78 mm ; 76,98 cm³", f"{r['fibres']['droite']['point'][0]:g} ; {r['Wel_z_droite'] / 1e3:.4f}",
      f"{rel(r['Wel_z_droite'], f['Iz'] / (f['yd'] - f['yG'])):.0e}")

R, TH = 550.0, 150.0 / 550.0


def chs(t, largeur=150.0, mesure="arc", rayon="ext", flancs="radiaux"):
    return doc(plein(1, {"type": "tube", "d": 1100, "t": t}),
               trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": largeur, "mesure": mesure, "rayon": rayon, "flancs": flancs},
                    cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}))


def abs_cos(a, b):
    """∫|cos φ| dφ sur [a, b] (coupé aux changements de signe)."""
    bornes = sorted({a, b} | {math.pi / 2 + k * math.pi for k in range(-4, 6) if a < math.pi / 2 + k * math.pi < b})
    return sum(abs(math.sin(v) - math.sin(u)) for u, v in zip(bornes, bornes[1:]))


CHS = {}
for t, cA, cI in ((10.2, 303.744, 450971.49), (10.0, 297.843, 442370.86)):
    ri = R - t
    fct = 1 - 3 * TH / (2 * math.pi)
    A, I = fct * math.pi * (R ** 2 - ri ** 2), fct * math.pi * (R ** 4 - ri ** 4) / 4
    r, o = confronter(f"CHS Ø 1 100 × {t} entaillé", chs(t))
    CHS[t] = r
    zh = R * math.cos(TH / 2)
    arcs = [(math.radians(c) + TH / 2, math.radians(c + 120) - TH / 2) for c in (90, 210, 330)]
    wz = 2 * (R ** 3 - ri ** 3) / 3 * sum(abs_cos(a, b) for a, b in arcs) / 2
    chk(f"CHS Ø 1 100 × {t} (3 × 150 mm d'arc extérieur, flancs radiaux) : A = f·π(R² − r²), Iy = Iz = f·π(R⁴ − r⁴)/4, Iyz = 0, Ip = 2I, "
        f"fibre haute R·cos(θ/2), W_el haut I/z_h et les trois autres I/R, W_pl,z = (R³ − r³)/3·∫|cos φ| (10⁻¹²) ; cahier {cA} cm², {cI} cm⁴",
        rel(r["A"], A) < 1e-12 and rel(r["Iy"], I) < 1e-12 and rel(r["Iz"], I) < 1e-12 and abs(r["Iyz"]) < 1e-12 * I and rel(r["Ip"], 2 * I) < 1e-12
        and rel(r["fibres"]["haut"]["point"][1], zh) < 1e-13 and rel(r["Wel_y_haut"], I / zh) < 1e-12
        and all(rel(r[k], I / R) < 1e-12 for k in ("Wel_y_bas", "Wel_z_droite", "Wel_z_gauche")) and rel(r["Wpl_z"], wz) < 1e-12
        and abs(r["A"] / 100 - cA) < 5e-4 and abs(r["Iy"] / 1e4 - cI) < 5e-3, (r["A"], A, r["Iy"], I, r["Wpl_z"], wz))
    ligne(f"CHS 1 100 × {t} entaillé : A ; I_y = I_z", f"{cA} cm² ; {cI:,.2f} cm⁴".replace(",", " "), f"{r['A'] / 100:.5f} ; {r['Iy'] / 1e4:.4f}",
          f"{max(rel(r['A'], A), rel(r['Iy'], I)):.0e}")
r = CHS[10.2]
I = (1 - 3 * TH / (2 * math.pi)) * math.pi * (R ** 4 - (R - 10.2) ** 4) / 4
chk("CHS 10,2 au cahier : Ip,G = 901 942,98 cm⁴ ; fibre haute 544,894 mm ; W_el,y,haut = 8 276,31 cm³ ; les trois autres 8 199,48 cm³",
    abs(r["Ip"] / 1e4 - 901942.98) < 5e-3 and abs(r["fibres"]["haut"]["point"][1] - 544.894) < 5e-4 and abs(r["Wel_y_haut"] / 1e3 - 8276.31) < 5e-3
    and all(abs(r[k] / 1e3 - 8199.48) < 5e-3 for k in ("Wel_y_bas", "Wel_z_droite", "Wel_z_gauche")))
ligne("CHS 10,2 : Ip,G ; fibre haute", "901 942,98 cm⁴ ; 544,894 mm", f"{r['Ip'] / 1e4:.4f} ; {r['fibres']['haut']['point'][1]:.5f}",
      f"{max(rel(r['Ip'], 2 * I), rel(r['fibres']['haut']['point'][1], R * math.cos(TH / 2))):.0e}")
ligne("CHS 10,2 : W_el haut ; bas = droite = gauche", "8 276,31 ; 8 199,48 cm³", f"{r['Wel_y_haut'] / 1e3:.4f} ; {r['Wel_y_bas'] / 1e3:.4f}",
      f"{max(rel(r['Wel_y_haut'], I / (R * math.cos(TH / 2))), rel(r['Wel_y_bas'], I / R)):.0e}")
o = oracle(chs(10.2))
chk("CHS 10,2 : W_pl,y et W_pl,z reconfirmés par l'oracle (tranches, axe d'égales aires par dichotomie) : carte 10 439,51 / 10 632,07 cm³ ; "
    "axe z_pl = 37,123 mm",
    abs(o["Wpl_y"] / 1e3 - 10439.51) < 5e-3 and abs(o["Wpl_z"] / 1e3 - 10632.07) < 5e-3 and rel(r["Wpl_y"], o["Wpl_y"]) < 1e-12
    and abs(r["z_pl"] - o["z_pl"]) < 1e-8 and abs(o["z_pl"] - 37.123) < 5e-4, (o["Wpl_y"], o["Wpl_z"], o["z_pl"]))
ligne("CHS 10,2 : W_pl,y ; W_pl,z", "10 439,51 ; 10 632,07 cm³", f"{r['Wpl_y'] / 1e3:.3f} ; {r['Wpl_z'] / 1e3:.3f}",
      f"{max(rel(r['Wpl_y'], o['Wpl_y']), rel(r['Wpl_z'], o['Wpl_z'])):.0e}")

# les variantes de la cote (carte § C.1) : corde, rayon moyen ; puis les flancs parallèles
A0 = CHS[10.2]["A"]
ri = R - 10.2
for mesure, rayon, theta, att_pct, att_zh in (("corde", "ext", 2 * math.asin(75 / R), -0.047, 544.862), ("arc", "moy", 150 / (R - 5.1), -0.140, None)):
    r, o = confronter(f"CHS entaillé, largeur en {mesure} au rayon « {rayon} »", chs(10.2, mesure=mesure, rayon=rayon))
    fct = 1 - 3 * theta / (2 * math.pi)
    pct = 100 * (r["A"] / A0 - 1)
    chk(f"variante « {mesure} au rayon {rayon} » : θ = {theta:.6f} rad, A = f·π(R² − r²) (10⁻¹²), {pct:+.4f} % sur A (carte {att_pct:+.3f} %)"
        + (f", fibre haute R·cos(θ/2) = {att_zh} mm" if att_zh else ""),
        rel(r["A"], fct * math.pi * (R ** 2 - ri ** 2)) < 1e-12 and round(pct, 3) == att_pct
        and (att_zh is None or abs(r["fibres"]["haut"]["point"][1] - att_zh) < 5e-4)
        and abs(r["instances"][1]["info"]["theta"] - theta) < 1e-14, (pct, r["instances"][1]["info"]))
    ligne(f"CHS 10,2, cote en {mesure} au rayon {rayon} : écart sur A" + (" ; fibre haute" if att_zh else ""),
          f"{att_pct:+.3f} %".replace(".", ",") + (f" ; {att_zh} mm" if att_zh else ""),
          f"{pct:+.4f} %" + (f" ; {r['fibres']['haut']['point'][1]:.4f}" if att_zh else ""), f"{rel(r['A'], fct * math.pi * (R ** 2 - ri ** 2)):.0e}")


def lunule(rho, w):
    """L'aire du disque de rayon rho comprise dans la bande |y'| ≤ w/2 (côté de l'entaille)."""
    return rho * rho * math.asin(w / 2 / rho) + (w / 2) * math.sqrt(rho * rho - w * w / 4)


for mesure, w in (("corde", 150.0), ("arc", 2 * R * math.sin(150 / (2 * R)))):
    r, o = confronter(f"CHS entaillé à flancs PARALLÈLES (largeur en {mesure})", chs(10.2, mesure=mesure, flancs="paralleles"))
    Aw = math.pi * (R ** 2 - ri ** 2) - 3 * (lunule(R, w) - lunule(ri, w))
    chk(f"flancs PARALLÈLES ({mesure}) : fente w = {w:.4f} mm, A = π(R² − r²) − 3·(lunule(R) − lunule(r)), fibre haute √(R² − w²/4) (10⁻¹²)",
        rel(r["A"], Aw) < 1e-12 and rel(r["fibres"]["haut"]["point"][1], math.sqrt(R * R - w * w / 4)) < 1e-13, (r["A"], Aw))

T3 = ((50.0, 3.0, -150.0, 0.0), (50.0, 3.0, 150.0, 0.0), (40.0, 3.0, 0.0, 250.0))
DOC_MEMB = doc(*[plein(k + 1, {"type": "tube", "d": D, "t": tt}, pos=[y, z]) for k, (D, tt, y, z) in enumerate(T3)])
r, o = confronter("trois membrures", DOC_MEMB)
MEMB = r
ann = [(math.pi * ((D / 2) ** 2 - (D / 2 - tt) ** 2), math.pi * ((D / 2) ** 4 - (D / 2 - tt) ** 4) / 4, y, z) for D, tt, y, z in T3]
A = sum(a for a, _, _, _ in ann)
zG = sum(a * z for a, _, _, z in ann) / A
Iy = sum(i + a * (z - zG) ** 2 for a, i, _, z in ann)
Iz = sum(i + a * y * y for a, i, y, _ in ann)
wz = 2 * ann[0][0] * 150 + 4 / 3 * (20.0 ** 3 - 17.0 ** 3)
chk("trois membrures : trois ANNEAUX + Steiner — A, G, Iy, Iz, Iyz = 0, Ip, W_el (270 − z_G, z_G + 25, 175), masse A·ρ, poids A·ρ·g, "
    "W_pl,z = 2·A₅₀·150 + 4/3·(R³ − r³) (10⁻¹²) ; cahier 12,34646 cm², z_G 70,61069 mm, 1 594,47064 / 2 023,90957 / 3 618,38021 cm⁴, "
    "79,97 / 166,77 / 115,65 cm³, 9,692 kg/m",
    rel(r["A"], A) < 1e-12 and abs(r["yG"]) < 1e-12 and abs(r["zG"] - zG) < 1e-12 and rel(r["Iy"], Iy) < 1e-12 and rel(r["Iz"], Iz) < 1e-12
    and abs(r["Iyz"]) < 1e-12 * Iy and rel(r["Ip"], Iy + Iz) < 1e-12 and rel(r["Wel_y_haut"], Iy / (270 - zG)) < 1e-12
    and rel(r["Wel_y_bas"], Iy / (zG + 25)) < 1e-12 and rel(r["Wel_z_droite"], Iz / 175) < 1e-12 and rel(r["Wel_z_gauche"], Iz / 175) < 1e-12
    and rel(r["masse"], A * 1e-6 * 7850) < 1e-12 and rel(r["poids"], A * 1e-6 * 7850 * 9.81 / 1000) < 1e-12 and rel(r["Wpl_z"], wz) < 1e-12
    and abs(r["A"] / 100 - 12.34646) < 5e-6 and abs(r["zG"] - 70.61069) < 5e-6 and abs(r["Iy"] / 1e4 - 1594.47064) < 5e-6
    and abs(r["Iz"] / 1e4 - 2023.90957) < 5e-6 and abs(r["Ip"] / 1e4 - 3618.38021) < 5e-6 and abs(r["Wel_y_haut"] / 1e3 - 79.97) < 5e-3
    and abs(r["Wel_y_bas"] / 1e3 - 166.77) < 5e-3 and abs(r["Wel_z_droite"] / 1e3 - 115.65) < 5e-3 and abs(r["masse"] - 9.692) < 5e-4,
    (r["A"], A, r["zG"], zG, r["Iy"], Iy))
chk("trois membrures : W_pl,y reconfirmé par l'oracle (tranches) : carte 97,998 cm³, axe z_pl = 13,617 mm ; W_pl,z 137,005 cm³",
    abs(o["Wpl_y"] / 1e3 - 97.998) < 5e-4 and rel(r["Wpl_y"], o["Wpl_y"]) < 1e-12 and abs(o["z_pl"] - 13.617) < 5e-4
    and abs(r["Wpl_z"] / 1e3 - 137.005) < 5e-4, (o["Wpl_y"], o["z_pl"]))
ligne("Trois membrures : A ; z_G", "12,34646 cm² ; 70,61069 mm", f"{r['A'] / 100:.6f} ; {r['zG']:.6f}", f"{max(rel(r['A'], A), abs(r['zG'] - zG) / 400):.0e}")
ligne("Trois membrures : I_y ; I_z ; Ip,G", "1 594,47064 ; 2 023,90957 ; 3 618,38021 cm⁴", f"{r['Iy'] / 1e4:.6f} ; {r['Iz'] / 1e4:.6f} ; {r['Ip'] / 1e4:.6f}",
      f"{max(rel(r['Iy'], Iy), rel(r['Iz'], Iz)):.0e}")
ligne("Trois membrures : W_el haut ; bas ; droite = gauche", "79,97 ; 166,77 ; 115,65 cm³",
      f"{r['Wel_y_haut'] / 1e3:.4f} ; {r['Wel_y_bas'] / 1e3:.4f} ; {r['Wel_z_droite'] / 1e3:.4f}", f"{rel(r['Wel_y_haut'], Iy / (270 - zG)):.0e}")
ligne("Trois membrures : masse ; W_pl,y ; W_pl,z", "9,692 kg/m ; 97,998 ; 137,005 cm³", f"{r['masse']:.5f} ; {r['Wpl_y'] / 1e3:.4f} ; {r['Wpl_z'] / 1e3:.4f}",
      f"{max(rel(r['Wpl_y'], o['Wpl_y']), rel(r['Wpl_z'], wz)):.0e}")

# ================================================================================================ 2 · la liste du chantier
print("\n=== 2 · Coupe oblique, trous tangents, suppression totale, unité, rotation, translation, recouvrements, îlot, arcs")
HEA_DOC = plein(1, {"type": "profil", "famille": "HEA", "nom": "HEA 200"})
for nom, q, ang in (("à 30° par l'âme", (12.0, 20.0), 30), ("à 10° À TRAVERS les deux congés du bas", (0.0, -75.0), 10)):
    d = doc(HEA_DOC, coupe(2, q, ang, "gauche"))
    r, o = confronter(f"HEA 200 coupé {nom}", d)
    arcs = [e for b in r["frontiere"]["boucles"] for e in b["aretes"] if e["type"] == "arc"]
    chk(f"HEA 200 coupé {nom} : les congés suivent le contour coupé (la frontière garde {len(arcs)} arcs), fibre haute sur le contour coupé",
        len(arcs) >= 2 and abs(r["fibres"]["haut"]["v"] - o["v"]["haut"]) < 1e-9 * 200)


def decoupe(pts, q, d):
    """Sutherland-Hodgman : la partie d'un polygone à DROITE de la droite (q, d)."""
    out, n = [], len(pts)
    f = [-(d[0] * (p[1] - q[1]) - d[1] * (p[0] - q[0])) for p in pts]
    for i in range(n):
        if f[i] >= 0:
            out.append(pts[i])
        if (f[i] >= 0) != (f[(i + 1) % n] >= 0):
            t = f[i] / (f[i] - f[(i + 1) % n])
            out.append((pts[i][0] + t * (pts[(i + 1) % n][0] - pts[i][0]), pts[i][1] + t * (pts[(i + 1) % n][1] - pts[i][1])))
    return out


def polygone_hea(n):
    """Le HEA 200 en polygone INSCRIT très fin (n côtés par congé), écrit ici."""
    h, b, tw, tf, rc = HEA
    zi, pts = h / 2 - tf, []

    def conge(cy, cz, a0, a1):
        pts.extend((cy + rc * math.cos(a0 + (a1 - a0) * k / n), cz + rc * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1))
    pts += [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, -zi)]
    conge(tw / 2 + rc, -zi + rc, -math.pi / 2, -math.pi)
    conge(tw / 2 + rc, zi - rc, math.pi, math.pi / 2)
    pts += [(b / 2, zi), (b / 2, h / 2), (-b / 2, h / 2), (-b / 2, zi)]
    conge(-tw / 2 - rc, zi - rc, math.pi / 2, 0.0)
    conge(-tw / 2 - rc, -zi + rc, 0.0, -math.pi / 2)
    pts.append((-b / 2, -zi))
    return pts


def aire_polygone(pts):
    return sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))) / 2


a1, a2 = (aire_polygone(decoupe(polygone_hea(n), (0.0, -75.0), (math.cos(math.radians(10)), math.sin(math.radians(10))))) for n in (2000, 4000))
o = oracle(doc(HEA_DOC, coupe(2, (0.0, -75.0), 10, "gauche")))
chk("HEA coupé à 10° : l'oracle par tranches et un polygone inscrit très fin (4 000 côtés par congé, Richardson) donnent la même aire à 10⁻¹¹",
    rel(o["A"], (4 * a2 - a1) / 3) < 1e-11, (o["A"], (4 * a2 - a1) / 3))

r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 20}), trou(2, {"type": "rond", "d": 20})))
confronter("trou TANGENT aux deux bords (rond Ø 20 dans un plat 100 × 20)", doc(plein(1, {"type": "plat", "b": 100, "h": 20}), trou(2, {"type": "rond", "d": 20})))
chk("trou tangent aux deux bords : A = 2 000 − 100π, deux morceaux qui se touchent, toutes les boucles fermées",
    rel(r["A"], 2000 - 100 * math.pi) < 1e-12 and len(r["frontiere"]["composantes"]) == 2 and not any(b["ouverte"] for b in r["frontiere"]["boucles"]))
d = doc(plein(1, {"type": "plat", "b": 100, "h": 40}), trou(2, {"type": "rond", "d": 20}, pos=[0, 10]))
r, _ = confronter("trou tangent intérieurement au bord haut", d)
chk("trou tangent intérieurement : A = 4 000 − 100π, la fibre haute reste à z = 20 (le bord garde sa matière hors du point de contact)",
    rel(r["A"], 4000 - 100 * math.pi) < 1e-12 and r["fibres"]["haut"]["point"][1] == 20.0)
r = SL.calculer(doc(plein(1, {"type": "plat", "b": 100, "h": 40}), trou(2, {"type": "rond", "d": 20}, pos=[0, 30])))
chk("trou tangent EXTÉRIEUREMENT (il touche le bord en un point) : rien n'est enlevé, « outil sans effet » signalé",
    r["A"] == 4000.0 and any(s["code"] == "outil_sans_effet" and s["objet"] == 2 for s in r["signalements"]), r["signalements"])
d = doc(plein(1, {"type": "rond", "d": 20}), plein(2, {"type": "rond", "d": 20}, pos=[20, 0]))
r, _ = confronter("deux ronds tangents", d)
chk("deux ronds pleins tangents : A = 2·100π, aucun « recouvrement » (le contact n'a pas d'aire)",
    rel(r["A"], 200 * math.pi) < 1e-12 and not any(s["code"] == "recouvrement" for s in r["signalements"]), r["signalements"])

for nom, d in (("un trou plus grand que la pièce", doc(plein(1, {"type": "plat", "b": 100, "h": 100}), trou(2, {"type": "rect", "b": 300, "h": 300}))),
               ("une coupe qui enlève tout", doc(plein(1, {"type": "plat", "b": 100, "h": 100}), coupe(2, (0, 60), 0, "droite")))):
    r = SL.calculer(d)
    vide = next((s for s in r["signalements"] if s["code"] == "section_vide"), None)
    chk(f"suppression totale ({nom}) : section vide REFUSÉE — ok faux, « section_vide » bloquant, marqué sur l'outil 2, pas de note",
        r["ok"] is False and vide is not None and vide["niveau"] == "bloquant" and vide["objet"] == 2 and r["note_possible"] is False
        and "A" not in r and oracle(d)["vide"], (r["signalements"]))

# le changement d'unité : « unite » ne change que l'affichage ; une HOMOTHÉTIE suit les lois d'échelle
LONGUEURS = ("b", "h", "d", "t", "r_ext", "r_int", "largeur")


def homothetie(d, k):
    """Le même document à l'échelle k (toutes les longueurs ; angles et « bulges » inchangés)."""
    d = json.loads(json.dumps(d))
    for o_ in d["objets"]:
        f_ = o_["forme"]
        for c in LONGUEURS:
            if c in f_:
                f_[c] *= k
        if isinstance(f_.get("rayon"), (int, float)):
            f_["rayon"] *= k
        for c in ("centre", "point"):
            if c in f_:
                f_[c] = [x * k for x in f_[c]]
        if "sommets" in f_:
            f_["sommets"] = [[x * k for x in p] for p in f_["sommets"]]
        if "pos" in o_:
            o_["pos"] = [x * k for x in o_["pos"]]
        rep = o_.get("repeter")
        if rep:
            if "centre" in rep:
                rep["centre"] = [x * k for x in rep["centre"]]
            if rep["type"] == "lineaire":
                rep["pas"] = [x * k for x in rep["pas"]]
            if "axe" in rep:
                rep["axe"]["point"] = [x * k for x in rep["axe"]["point"]]
    return d


def _local(p, pos=(-30.0, -25.0), rot=11.0):
    """Un point du repère local de la cornière DOC_ARCS, dans la section."""
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    return [pos[0] + c * p[0] - s_ * p[1], pos[1] + s_ * p[0] + c * p[1]]


DOC_ARCS = doc(plein(1, {"type": "contour", "sommets": [[0, 0], [120, 0], [120, 12], [12, 12], [12, 90], [0, 90]], "bulges": [0, 0, 0, -0.15, 0, 0.2]},
                     pos=[-30, -25], rot=11),
               trou(2, {"type": "rond", "d": 8}, pos=_local((60, 6))), coupe(3, _local((105, 0)), 75, "droite"))
r = SL.calculer(DOC_ARCS)
chk("la cornière à arcs, percée et coupée (servira aux contrôles d'unité, d'échelle, de rotation) : le trou et la coupe enlèvent de la matière",
    r["ok"] and not r["signalements"] and [op["effet"] for op in r["operations"]] == ["ajoute", "enleve", "enleve"], (r["signalements"], [op["effet"] for op in r["operations"]]))
confronter("cornière à arcs, percée et coupée", DOC_ARCS)
for nom, d in (("unité cm", dict(DOC_PLAT[89.0], unite="cm")), ("unité m", dict(chs(10.2), unite="m"))):
    r0, r1 = SL.calculer(dict(d, unite="mm")), SL.calculer(d)
    chk(f"changement d'unité ({nom}) : les longueurs du document restent en mm ; A, I, W, Wpl et fibres IDENTIQUES ; l'unité est rendue pour l'affichage",
        all(r0[k] == r1[k] for k in ("A", "yG", "zG", "Iy", "Iz", "Iyz", "Wel_y_haut", "Wpl_y", "Wpl_z")) and r1["unite"] == d["unite"])
pire_h = 0.0
for nom, d in (("Plat percé +89", DOC_PLAT[89.0]), ("CHS entaillé", chs(10.2)), ("trois membrures", DOC_MEMB), ("contour à arcs coupé", DOC_ARCS)):
    r0 = SL.calculer(d)
    for k in (1e-3, 1e3):
        r1 = SL.calculer(homothetie(d, k))
        lois = [rel(r1["A"], r0["A"] * k ** 2), abs(r1["yG"] - r0["yG"] * k) / (k * 1000), abs(r1["zG"] - r0["zG"] * k) / (k * 1000),
                rel(r1["Iy"], r0["Iy"] * k ** 4), rel(r1["Iz"], r0["Iz"] * k ** 4), abs(r1["Iyz"] - r0["Iyz"] * k ** 4) / (r0["Ip"] * k ** 4),
                rel(r1["Wpl_y"], r0["Wpl_y"] * k ** 3), rel(r1["Wpl_z"], r0["Wpl_z"] * k ** 3), rel(r1["masse"], r0["masse"] * k ** 2)]
        lois += [rel(r1["fibres"][f]["W"], r0["fibres"][f]["W"] * k ** 3) for f in r0["fibres"]]
        pire_h = max(pire_h, max(lois))
chk(f"changement d'échelle (×10⁻³ et ×10³ : les mêmes sections en m ou en µm saisies en mm) : A·k², G·k, I·k⁴, W·k³, W_pl·k³, masse·k² "
    f"— aucune tolérance absolue cachée (pire {pire_h:.1e})", pire_h < 1e-11)


def tourner(d, P, phi):
    """Le document entier tourné de phi degrés autour de P (d'après le contrat : pos, rot, centres et axes des
    répétitions ; une entaille, placée dans le repère de son tube, le suit sans être touchée)."""
    d = json.loads(json.dumps(d))
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))

    def pt(p):
        return [P[0] + c * (p[0] - P[0]) - s * (p[1] - P[1]), P[1] + s * (p[0] - P[0]) + c * (p[1] - P[1])]
    for o_ in d["objets"]:
        rep = o_.get("repeter")
        if rep:
            if "centre" in rep:
                rep["centre"] = pt(rep["centre"])
            if rep["type"] == "lineaire":
                rep["pas"] = [c * rep["pas"][0] - s * rep["pas"][1], s * rep["pas"][0] + c * rep["pas"][1]]
            if "axe" in rep:
                rep["axe"]["point"] = pt(rep["axe"]["point"])
                rep["axe"]["angle"] = rep["axe"].get("angle", 0) + phi
        if o_["forme"]["type"] == "entaille":
            continue
        o_["pos"] = pt(o_.get("pos", [0, 0]))
        o_["rot"] = o_.get("rot", 0) + phi
    return d


DOC_ROT = doc(*DOC_ARCS["objets"], plein(4, {"type": "tube", "d": 60, "t": 5}, pos=[90, 40], repeter={"type": "lineaire", "n": 2, "pas": [0, 70]}),
              trou(5, {"type": "entaille", "hote": 4, "angle": 30, "largeur": 20, "mesure": "corde", "flancs": "paralleles"}, cibles=[4]))
o0 = oracle(DOC_ROT)
pire_r, P = 0.0, (5.0, 7.0)
for phi in (17.0, 90.0, 233.0):
    d = tourner(DOC_ROT, P, phi)
    r, _ = confronter(f"document à arcs, trous, coupe, répétition et entaille, tourné de {phi:g}° autour de (5 ; 7)", d)
    a = math.radians(phi)
    m2, d2 = (o0["Iy"] + o0["Iz"]) / 2, (o0["Iy"] - o0["Iz"]) / 2
    Iy_t = m2 + d2 * math.cos(2 * a) + o0["Iyz"] * math.sin(2 * a)
    Iz_t = m2 - d2 * math.cos(2 * a) - o0["Iyz"] * math.sin(2 * a)
    Iyz_t = -d2 * math.sin(2 * a) + o0["Iyz"] * math.cos(2 * a)
    G_t = (P[0] + math.cos(a) * (o0["yG"] - P[0]) - math.sin(a) * (o0["zG"] - P[1]), P[1] + math.sin(a) * (o0["yG"] - P[0]) + math.cos(a) * (o0["zG"] - P[1]))
    da = math.remainder(math.radians(r["alpha_deg"]) - (o0["alpha"] + a), math.pi)
    pire_r = max(pire_r, rel(r["A"], o0["A"]), rel(r["Ip"], o0["Ip"]), abs(r["I1"] - o0["I1"]) / o0["Ip"], abs(r["I2"] - o0["I2"]) / o0["Ip"],
                 rel(r["Iy"], Iy_t), rel(r["Iz"], Iz_t), abs(r["Iyz"] - Iyz_t) / o0["Ip"], abs(r["yG"] - G_t[0]) / 300, abs(r["zG"] - G_t[1]) / 300, abs(da))
chk(f"rotation (17°, 90°, 233° autour d'un point) : A, Ip, I1, I2 INVARIANTS ; Iy, Iz, Iyz suivent la loi du tenseur, G tourne, α tourne "
    f"de l'angle (mod 180°) — attendus tirés de l'oracle du document NON tourné (pire {pire_r:.1e})", pire_r < 1e-9)
d = json.loads(json.dumps(DOC_ROT))
for o_ in d["objets"]:
    if o_["forme"]["type"] != "entaille":
        o_["pos"] = [o_.get("pos", [0, 0])[0] + 123.4, o_.get("pos", [0, 0])[1] - 56.7]
    rep = o_.get("repeter") or {}
    if "centre" in rep:
        rep["centre"] = [rep["centre"][0] + 123.4, rep["centre"][1] - 56.7]
r, _ = confronter("le même document translaté de (123,4 ; −56,7)", d)
chk("translation : G suit (123,4 ; −56,7), inerties, modules et W_pl inchangés (attendus de l'oracle non translaté)",
    abs(r["yG"] - o0["yG"] - 123.4) < 1e-9 and abs(r["zG"] - o0["zG"] + 56.7) < 1e-9 and rel(r["Iy"], o0["Iy"]) < 1e-9
    and rel(r["Wpl_z"], o0["Wpl_z"]) < 1e-9 and rel(r["Wel_y_haut"], o0["Wel_y_haut"]) < 1e-9)

d = doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50]))
r, _ = confronter("deux pleins 100 × 100 décalés de (50 ; 50)", d)
chk("deux pleins qui se recouvrent : la zone commune compte UNE fois — A = 175,00 cm² (l'ancien moteur : 200,00) ; le recouvrement est dit "
    "(information, 25,00 cm², marqué dans la zone commune)",
    rel(r["A"], 17500.0) < 1e-14 and any(s["code"] == "recouvrement" and s["niveau"] == "information" and abs(s["aire"] - 2500) < 1e-9
                                         and 0 < s["zone"][0] < 50 and 0 < s["zone"][1] < 50 for s in r["signalements"]), r["signalements"])
ligne("Deux pleins 100 × 100 décalés de 50 : A", "175,00 cm²", f"{r['A'] / 100:.2f}", f"{rel(r['A'], 17500.0):.0e}")
d = doc(plein(1, {"type": "plat", "b": 200, "h": 100}), trou(2, {"type": "rect", "b": 40, "h": 40}), trou(3, {"type": "rect", "b": 40, "h": 40}, pos=[20, 0]))
r, _ = confronter("deux trous 40 × 40 décalés de 20", d)
chk("deux trous qui se recouvrent : la zone commune n'est enlevée qu'UNE fois — A = 176,00 cm² (l'ancien moteur : 168,00)", rel(r["A"], 17600.0) < 1e-14)
ligne("Deux trous 40 × 40 décalés de 20 : A", "176,00 cm²", f"{r['A'] / 100:.2f}", f"{rel(r['A'], 17600.0):.0e}")
for nom, d, A in (("îlot Ø 40 au centre du vide d'un tube Ø 100 × 10", doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 40})),
                   math.pi / 4 * (100 ** 2 - 80 ** 2 + 40 ** 2)),
                  ("îlot Ø 40 qui touche la paroi intérieure en un point", doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 40}, pos=[20, 0])),
                   math.pi / 4 * (100 ** 2 - 80 ** 2 + 40 ** 2)),
                  ("îlot Ø 80 qui remplit EXACTEMENT le vide", doc(plein(1, {"type": "tube", "d": 100, "t": 10}), plein(2, {"type": "rond", "d": 80})), math.pi * 2500)):
    r, _ = confronter(nom, d)
    chk(f"{nom} : A exacte, AUCUN signalement (pas de fausse alerte « comptée deux fois »)", rel(r["A"], A) < 1e-13 and not r["signalements"],
        (r["A"], A, r["signalements"]))

for nom, f_, cote, pt_ in (("secteur de couronne centré sur 0°", {"type": "secteur", "r_int": 40, "r_ext": 50, "angle": 0, "ouverture": 60}, "droite", (50.0, 0.0)),
                           ("secteur de couronne centré sur 180° (la coupure de atan2)", {"type": "secteur", "r_int": 40, "r_ext": 50, "angle": 180, "ouverture": 60},
                            "gauche", (-50.0, 0.0)),
                           ("demi-disque à « bulge » −1, l'arc à cheval sur 0°", {"type": "contour", "sommets": [[0, -30], [0, 30]], "bulges": [0, -1]},
                            "droite", (30.0, 0.0))):
    r, _ = confronter(f"arc à cheval : {nom}", doc(plein(1, f_)))
    chk(f"arc à cheval : {nom} — la fibre {cote} est le point INTÉRIEUR de l'arc {pt_}", abs(r["fibres"][cote]["point"][0] - pt_[0]) < 1e-12
        and abs(r["fibres"][cote]["point"][1] - pt_[1]) < 1e-12, r["fibres"][cote])
r = SL.calculer(doc(plein(1, {"type": "contour", "sommets": [[0, -30], [0, 30]], "bulges": [0, -1]})))
chk("demi-disque : A = π·r²/2, y_G = 4r/3π (forme fermée)", rel(r["A"], math.pi * 450) < 1e-14 and abs(r["yG"] - 40 / math.pi) < 1e-12)

d = doc(plein(1, {"type": "contour", "sommets": [[-50, -20], [50, -20], [50, 20], [-50, 20]], "bulges": [0, 1, 0, 1]}))
r, _ = confronter("contour libre : stade (deux demi-cercles par « bulge » 1)", d)
dm = math.pi * 400 / 2
Iz_st = 40 * 100 ** 3 / 12 + 2 * (dm * 50 ** 2 + 2 * 50 * 2 * 20 ** 3 / 3 + math.pi * 20 ** 4 / 8)
chk("stade : A = 100·40 + π·20², Iy = 100·40³/12 + π·20⁴/4, Iz = 40·100³/12 + 2·(demi-disque transporté), fibre droite à 70 (point intérieur de l'arc)",
    rel(r["A"], 4000 + math.pi * 400) < 1e-14 and rel(r["Iy"], 100 * 40 ** 3 / 12 + math.pi * 20 ** 4 / 4) < 1e-13 and rel(r["Iz"], Iz_st) < 1e-13
    and r["fibres"]["droite"]["point"] == [70.0, 0.0], (r["Iz"], Iz_st))
hs = 0.5 * 4 * math.atan(0.3)
d = doc(plein(1, {"type": "contour", "sommets": [[0, 0], [100, 0], [100, 60], [0, 60]], "bulges": [0, 0, -0.3, 0]}))
r, _ = confronter("contour libre : rectangle à bord haut CREUSÉ (« bulge » négatif)", d)
rc = 50 / math.sin(hs)
chk("bord creusé : A = 6 000 − segment circulaire r²·(h − sin h·cos h), h = 2·atan(0,3), r = 50/sin h", rel(r["A"], 6000 - rc * rc * (hs - math.sin(hs) * math.cos(hs))) < 1e-13)

# l'annulation (l'historique rejoué) et la réouverture d'une ancienne section
DOC_HIST = doc(plein(1, {"type": "tube", "d": 1100, "t": 10.2}),
               trou(2, {"type": "entaille", "hote": 1, "angle": 90, "largeur": 150}, cibles=[1], repeter={"type": "polaire", "n": 3, "centre": [0, 0], "pas": 120}),
               plein(3, {"type": "plat", "b": 300, "h": 20}, pos=[0, -560]), coupe(4, (0, -555), 0, "droite"),
               trou(5, {"type": "rond", "d": 30}, pos=[-100, -560]))
rh = SL.calculer(DOC_HIST)
cumul, pire_a = 0.0, 0.0
for k in range(1, 6):
    dk = doc(*DOC_HIST["objets"][:k])
    r, _ = confronter(f"historique annulé jusqu'à l'opération {k}", dk)
    cumul += rh["operations"][k - 1]["A"]
    pire_a = max(pire_a, rel(cumul, oracle(dk)["A"]))
chk(f"annuler une opération = le document sans elle (chaque état = oracle) ; la somme des lignes du tableau jusqu'à l'opération k = l'aire "
    f"de l'état k (pire {pire_a:.1e})", pire_a < 1e-12)
params = {"n": "3", "k1": "plat", "b1": "200", "h1": "20", "y1": "0", "z1": "0", "k2": "plat", "b2": "22", "h2": "20", "y2": "50", "z2": "0", "v2": "true",
          "k3": "plat", "b3": "22", "h3": "20", "y3": "50", "z3": "0", "v3": "true"}
dv2, _ = SM.vers_document(params)
r = SL.calculer(dv2)
e = SM.ecarts(params)
chk("réouverture de l'ancienne adresse du « Plat percé » (y₂ = +50) : le document v2 donne A = 35,60 cm² (oracle), l'écart est dit "
    "« 31,20 → 35,60 cm² »", rel(r["A"], plat_perce(50.0)["A"]) < 1e-14 and "31,20 → 35,60" in (e["message"] or ""), e["message"])

# ================================================================================================ 3 · les écarts trouvés et corrigés
print("\n=== 3 · Les écarts trouvés par l'oracle, corrigés dans le moteur (et gardés ici)")
FLAT = {"type": "contour", "sommets": [[-43.413, -28.691], [14.793, -58.646], [17.381, -61.215], [40.581, -27.079], [48.528, -23.6]],
        "bulges": [0.20209629774982357, 0, 0, 0, -0.00141078342582876]}
DOC_FLAT = doc(plein(1, FLAT, pos=[-26.46, -50.0], rot=28.997))
r = SL.calculer(DOC_FLAT)
chk("écart 1 (rdm/section_formes.contour_bulges) : un contour SIMPLE dont une arête est un arc presque plat (« bulge » −0,0014, rayon 16 m) "
    "était refusé « se recoupe » — le sommet partagé, rendu à 10⁻¹¹ mm près, se reconnaît maintenant à sa distance",
    r["ok"] and not r["signalements"] and OR.contour_simple(FLAT)[0], r["signalements"])
confronter("écart 1 : le contour à arc presque plat", DOC_FLAT)
d = doc(plein(1, {"type": "tube", "d": 180.28, "t": 5}, pos=[30, 95], repeter={"type": "polaire", "n": 2, "centre": [25.5, 40], "pas": 90}),
        plein(2, {"type": "contour", "sommets": [[0.501, -15.487], [-7.138, 9.625], [6.452, 14.22]], "bulges": [-5.43e-05, 0, 0]}))
confronter("écart 2 (rdm/geometrie_plane : segment circulaire) : un arc de « bulge » 5·10⁻⁵ (rayon 120 m) — I_z était faux de 1,4·10⁻³", d)
d = doc(plein(1, {"type": "contour", "sommets": [[0, 0], [100, 0], [100, 50], [0, 50]], "bulges": [0, 0, 1e-5, 0]}, pos=[1000, 2000]))
r = SL.calculer(d)
hb = 2 * math.atan(1e-5)                                   # demi-angle ; rayon 50/sin h = 2,5 km ; flèche 50·10⁻⁵ = 0,5 µm
rb = 50 / math.sin(hb)
Aseg = rb * rb * (2 / 3 * hb ** 3 - 2 / 15 * hb ** 5 + 4 / 315 * hb ** 7)
chk("écart 2 : rectangle 100 × 50 au bord bombé de « bulge » 10⁻⁵ (rayon 2,5 km, flèche 0,5 µm) posé loin de l'origine : A = 5 000 + "
    "segment r²·(2h³/3 − 2h⁵/15 + …) à 10⁻¹⁴", rel(r["A"], 5000 + Aseg) < 1e-14, (r["A"], 5000 + Aseg))
confronter("écart 2 : bord bombé de « bulge » 10⁻⁵ loin de l'origine", d)
DOC_BOMBE = d
ech = {k: SL.calculer(homothetie(DOC_MEMB, k)) for k in (1e-3, 1.0, 1e3)}
chk("écart 3 (rdm/section_caracteristiques : α) : une section SYMÉTRIQUE a α = 0 ou +90° exactement, à toute échelle — les trois membrures "
    "(Iy < Iz) : α = 90°, « 2+ » est la fibre du HAUT (W_el,2+ = Iy/(270 − z_G) = 79,97 cm³), « 1+ » celle de gauche (I_z/175) ; elles "
    "s'échangeaient au gré du signe d'un Iyz d'arrondi (×10⁻³ et ×10³ : 166,77 au lieu de 79,97)",
    all(r_["alpha_deg"] == 90.0 and rel(r_["Wel_2_pos"], Iy * k ** 4 / ((270 - zG) * k)) < 1e-12 and rel(r_["Wel_1_pos"], Iz * k ** 3 / 175) < 1e-12
        and r_["fibres"]["1+"]["direction"][0] == -1.0 for k, r_ in ech.items()),
    [(k, r_["alpha_deg"], r_["Wel_2_pos"]) for k, r_ in ech.items()])
ARC_ROND = doc(plein(1, {"type": "contour", "sommets": [[53.464, 49.503], [22.979, 83.281], [-72.877, -3.491]], "bulges": [0, 0.0001, 0]},
                     rot=-99.305, miroir=True),
               plein(3, {"type": "rond", "d": 40}, pos=[20.0, -40.0], rot=45, repeter={"type": "lineaire", "n": 2, "pas": [-40, -40]}))
confronter("écart 4 (rdm/geometrie_intersections.arc_arc) : un arc presque plat (« bulge » 10⁻⁴, rayon 320 m) coupé par deux ronds Ø 40 — "
           "A était faux de 1,1·10⁻⁹", ARC_ROND)
grand = GP.arc_par_bulge((-72.877, -3.491), (22.979, 83.281), 1e-4)
pire_i = 0.0
for c in ((-30.0, 30.0), (0.0, 50.0), (-50.0, 18.0)):
    for p_ in GI.intersections(grand, GP.Arc(c, 20.0, 0.0, 2 * math.pi), 1e-7):
        pire_i = max(pire_i, abs(math.hypot(p_[2][0] - grand.c[0], p_[2][1] - grand.c[1]) - grand.r), abs(math.hypot(p_[2][0] - c[0], p_[2][1] - c[1]) - 20.0))
chk(f"écart 4 : les points communs d'un cercle de 320 m et d'un cercle de 20 mm sont SUR les deux cercles (pire {pire_i:.1e} mm ; avant : 6·10⁻⁷ mm, "
    "plus que la tolérance de 1,3·10⁻⁷ mm) — la demi-corde commune se calcule depuis le petit cercle", pire_i < 1e-9)
xs, ws = OR._gauss_legendre(60)
pire_s = 0.0
for h in [10 ** (-k / 2) for k in range(0, 15)] + [1.0 - 1e-9, 1.0, 1.0 + 1e-9, 1.7, 2.6, math.pi]:
    ref = [0.0] * 4
    for x, w in zip(xs, ws):
        phi, dphi = h * x, h * w
        ec = 2 * math.sin((h + phi) / 2) * math.sin((h - phi) / 2)              # cos φ − cos h, sans soustraction
        for j, fv in enumerate((ec * math.cos(phi), ec * ec / 2 * math.cos(phi), math.sin(phi) ** 2 * math.cos(phi) * ec, ec ** 3 / 3 * math.cos(phi))):
            ref[j] += fv * dphi
    pire_s = max(pire_s, max(rel(a, b) for a, b in zip(GP.segment_local(1.0, h), ref)))
chk(f"écart 2 : le segment circulaire du moteur (série sous 1 rad, formes fermées au-delà) = l'intégrale en φ écrite ici (Gauss, 60 points, "
    f"intégrande sans soustraction), de h = 10⁻⁷ à π, de part et d'autre du seuil (pire {pire_s:.1e})", pire_s < 5e-15)

# ================================================================================================ 4 · mutations
print("\n=== 4 · Mutations : chacune doit faire rougir au moins un contrôle")
CONTROLES = [("deux pleins recouverts", doc(plein(1, {"type": "plat", "b": 100, "h": 100}), plein(2, {"type": "plat", "b": 100, "h": 100}, pos=[50, 50]))),
             ("Plat percé +50 (trous confondus)", DOC_PLAT[50.0]), ("Plat percé +89 (fibre enlevée)", DOC_PLAT[89.0]),
             ("CHS entaillé", chs(10.2)), ("trois membrures", DOC_MEMB), ("arc presque plat", DOC_FLAT),
             ("bord bombé loin de l'origine", DOC_BOMBE), ("arc presque plat coupé par deux ronds", ARC_ROND)]


def controles():
    """Les contrôles rouges : le moteur contre l'oracle (10⁻⁹), et les étiquettes des fibres principales à trois échelles."""
    rouges = []
    for nom, dc in CONTROLES:
        try:
            rc_ = SL.calculer(dc)
            if not rc_["ok"] or max(OR.comparer(rc_, oracle(dc)).values()) > 1e-9:
                rouges.append(nom)
        except Exception as ex:                                  # noqa: BLE001  (une mutation qui casse est vue aussi)
            rouges.append(f"{nom} ({type(ex).__name__})")
    for k in (1e-3, 1.0, 1e3):
        rc_ = SL.calculer(homothetie(DOC_MEMB, k))
        if not rel(rc_["Wel_2_pos"], Iy * k ** 4 / ((270 - zG) * k)) < 1e-12:
            rouges.append(f"« 2+ » des membrures à l'échelle {k:g}")
    return rouges


chk("les contrôles des mutations passent sur le moteur intact", not controles(), controles())
MODELE = []
vrai_frontiere, vrai_fibres = SL.Modele.frontiere, SC.fibres


def mut_union(self, jusqu_a=None):
    """Chaque pièce évaluée SEULE (moins ses outils), les frontières mises bout à bout : la zone commune comptée deux fois."""
    morceaux = []
    for p in self.pieces:
        morceaux += self.arrangement.matiere((lambda reg, ts: lambda app: app[reg] and not any(app[t] for t in ts))(p["region"], p["outils"]))
    b = self.arrangement.boucles(morceaux)
    return {"morceaux": [m_[0] for m_ in morceaux], "boucles": b, "composantes": GF.composantes(b)}


def mut_trous(self, jusqu_a=None):
    """La réunion des pièces, puis CHAQUE outil retiré à part : la zone commune de deux trous retirée deux fois."""
    pieces = [p["region"] for p in self.pieces]
    morceaux = list(self.arrangement.matiere(lambda app: any(app[x] for x in pieces)))
    for t in sorted({o_ for p in self.pieces for o_ in p["outils"]}):
        cibles = [p["region"] for p in self.pieces if t in p["outils"]]
        morceaux += [(m_[0].inverse(), m_[2], m_[1]) for m_ in self.arrangement.matiere((lambda tt, cs: lambda app: app[tt] and any(app[c] for c in cs))(t, cibles))]
    b = self.arrangement.boucles(morceaux)
    return {"morceaux": [m_[0] for m_ in morceaux], "boucles": b, "composantes": GF.composantes(b)}


def mut_frontiere_espion(self, jusqu_a=None):
    MODELE[:] = [self]
    return vrai_frontiere(self, jusqu_a)


def mut_fibre(aretes, car, tol):
    """Les fibres cherchées sur les contours ENTIERS des pièces pleines (l'ancien moteur) : une fibre enlevée gardée."""
    tous = [e_ for i_ in MODELE[0].instances if i_["role"] == "plein" for c_ in i_["contours"] for e_ in c_]
    return vrai_fibres(tous, car, tol)


def mut_arc(n):
    def integrales(self, oy=0.0, oz=0.0):
        """L'arc discrétisé en n segments (polygone inscrit)."""
        pts = [self.point(k / n) for k in range(n + 1)]
        tot = [0.0] * 6
        for p1, p2 in zip(pts, pts[1:]):
            for j, v in enumerate(GP.Segment(p1, p2).integrales(oy, oz)):
                tot[j] += v
        return tuple(tot)
    return integrales


def ancien_segment(arc, oy, oz):
    """L'ANCIEN segment circulaire (avant l'écart 2) : secteur moins triangle autour du CENTRE, puis transport."""
    r_, t0, dt = arc.r, arc.t0, arc.dt
    t1 = t0 + dt
    s0, c0, s1, c1 = math.sin(t0), math.cos(t0), math.sin(t1), math.cos(t1)
    d2 = 2.0 * math.cos(t0 + t1) * math.sin(dt)
    sec = (r_ * r_ * dt / 2, r_ ** 3 / 3 * (s1 - s0), r_ ** 3 / 3 * (c0 - c1), r_ ** 4 / 4 * (dt / 2 + d2 / 4), r_ ** 4 / 4 * (dt / 2 - d2 / 4),
           r_ ** 4 / 8 * (s1 * s1 - s0 * s0))
    tri = GP._corde(r_ * c0, r_ * s0, r_ * c1, r_ * s1)
    A_, Qy, Qz, Jyy, Jzz, Jyz = (x - y for x, y in zip(sec, tri))
    cy, cz = arc.c[0] - oy, arc.c[1] - oz
    return (A_, Qy + cy * A_, Qz + cz * A_, Jyy + 2 * cy * Qy + cy * cy * A_, Jzz + 2 * cz * Qz + cz * cz * A_, Jyz + cy * Qz + cz * Qy + cy * cz * A_)


vrai_proprietes = SC.proprietes


def ancien_alpha(aretes, rho=7850.0, g=9.81):
    """L'ANCIEN α (avant l'écart 3) : ½·atan2(−2·Iyz ; Iy − Iz) même quand Iyz n'est qu'un reste d'arrondi."""
    car = vrai_proprietes(aretes, rho, g)
    if not car["isotrope"]:
        car["alpha"] = 0.5 * math.atan2(-2.0 * car["Iyz"], car["Iy"] - car["Iz"])
        car["alpha_deg"] = math.degrees(car["alpha"])
    return car


def ancien_arc_arc(e, f, tol):
    """L'ANCIEN arc × arc (avant l'écart 4) : la demi-corde commune calculée sur le PREMIER cercle, quel qu'il soit."""
    out = GI._contacts(e, f, tol)
    d_ = GI._dist(e.c, f.c)
    if d_ <= tol or d_ > e.r + f.r + tol or d_ < abs(e.r - f.r) - tol:
        return out
    ux, uz = (f.c[0] - e.c[0]) / d_, (f.c[1] - e.c[1]) / d_
    if abs(d_ - (e.r + f.r)) <= tol or abs(d_ - abs(e.r - f.r)) <= tol:
        sg = -1.0 if (abs(d_ - abs(e.r - f.r)) <= tol and f.r > e.r) else 1.0
        pts = [(e.c[0] + sg * e.r * ux, e.c[1] + sg * e.r * uz)]
    else:
        a_ = (e.r * e.r - f.r * f.r + d_ * d_) / (2.0 * d_)
        h_ = math.sqrt(max(e.r * e.r - a_ * a_, 0.0))
        m_ = (e.c[0] + a_ * ux, e.c[1] + a_ * uz)
        pts = [(m_[0] - h_ * uz, m_[1] + h_ * ux), (m_[0] + h_ * uz, m_[1] - h_ * ux)]
    for q in pts:
        s_ = e.contient_angle(math.atan2(q[1] - e.c[1], q[0] - e.c[0]), tol / e.r)
        u_ = f.contient_angle(math.atan2(q[1] - f.c[1], q[0] - f.c[0]), tol / f.r)
        if s_ is not None and u_ is not None:
            out.append((s_, u_, q))
    return out


vrai_contour = SF.contour_bulges


def ancien_contour(sommets, bulges=None):
    """L'ANCIEN contrôle du contour (avant l'écart 1) : le sommet partagé reconnu à sa POSITION sur l'arête (10⁻¹²)."""
    aretes = vrai_contour(sommets, bulges)
    bb = GP.boite(aretes)
    tol = GF.TOLERANCE_RELATIVE * max(bb[1] - bb[0], bb[3] - bb[2], 1e-6)
    n = len(aretes)
    for i in range(n):
        for j in range(i + 1, n):
            for s, u, p in GI.intersections(aretes[i], aretes[j], tol):
                commun = ((j == i + 1 and (s >= 1 - 1e-12 and u <= 1e-12 or s <= 1e-12 and u >= 1 - 1e-12))
                          or (i == 0 and j == n - 1 and (s <= 1e-12 and u >= 1 - 1e-12 or s >= 1 - 1e-12 and u <= 1e-12)))
                if not commun:
                    raise SF.ErreurForme("le contour se recoupe", p)
    return aretes


MUTATIONS = [("une zone commune comptée deux fois", [(SL.Modele, "frontiere", mut_union)]),
             ("un trou retiré deux fois (zone commune de deux trous)", [(SL.Modele, "frontiere", mut_trous)]),
             ("une fibre enlevée gardée (contours entiers des pièces)", [(SL.Modele, "frontiere", mut_frontiere_espion), (SC, "fibres", mut_fibre)]),
             ("un arc discrétisé en 36 segments", [(GP.Arc, "integrales", mut_arc(36))]),
             ("un arc discrétisé FIN (1 024 segments : 10⁻⁶ sur I)", [(GP.Arc, "integrales", mut_arc(1024))]),
             ("la fibre cherchée aux seules extrémités des arêtes (le point haut d'un arc oublié)",
              [(GP.Arc, "extremum", lambda self, uy, uz: max(((uy * p[0] + uz * p[1], [p]) for p in (self.a, self.b)), key=lambda x: x[0]))]),
             ("l'écart 2 rétabli (segment circulaire autour du centre lointain)", [(GP, "_segment_circulaire", ancien_segment)]),
             ("l'écart 1 rétabli (sommet partagé reconnu à sa position)", [(SF, "contour_bulges", ancien_contour)]),
             ("l'écart 3 rétabli (α au gré du signe d'un Iyz d'arrondi)", [(SC, "proprietes", ancien_alpha)]),
             ("l'écart 4 rétabli (demi-corde commune prise sur le grand cercle)", [(GI, "arc_arc", ancien_arc_arc)])]
for nom, patchs in MUTATIONS:
    vrais = [(cible, attr, getattr(cible, attr)) for cible, attr, _ in patchs]
    for cible, attr, mutant in patchs:
        setattr(cible, attr, mutant)
    try:
        rouges = controles()
    finally:
        for cible, attr, vrai in vrais:
            setattr(cible, attr, vrai)
    chk(f"mutation « {nom} » : vue ({', '.join(rouges) or 'AUCUN contrôle rouge'})", bool(rouges))
chk("le moteur est rétabli après les mutations", not controles())

# ================================================================================================ 5 · sans numpy ni scipy
print("\n=== 5 · Le chemin de production chargé et calculé SANS numpy ni scipy")
MODULES = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(RACINE, "rdm")) if f.startswith(("geometrie_", "section_")) and f.endswith(".py"))
sonde = ("import json, sys\nclass Refus:\n    def find_spec(self, nom, chemin=None, cible=None):\n"
         "        if nom.split('.')[0] in ('numpy', 'scipy'):\n            raise ImportError(nom + ' refusé')\n        return None\n"
         f"sys.meta_path.insert(0, Refus())\nsys.path.insert(0, {RACINE!r})\nimport importlib\n"
         f"for m in {MODULES!r}:\n    importlib.import_module('rdm.' + m)\n"
         "from rdm import section_libre as SL, section_controle as SCO, section_migration as SM\n"
         "d = {'version': 2, 'objets': [{'id': 1, 'forme': {'type': 'profil', 'nom': 'HEA 200'}},"
         " {'id': 2, 'role': 'coupe', 'forme': {'type': 'demi_plan', 'point': [12, 20], 'angle': 30, 'enleve': 'gauche'}},"
         " {'id': 3, 'forme': {'type': 'tube', 'd': 1100, 't': 10.2}, 'pos': [0, 800]},"
         " {'id': 4, 'role': 'trou', 'forme': {'type': 'entaille', 'hote': 3, 'angle': 90, 'largeur': 150}, 'cibles': [3],"
         " 'repeter': {'type': 'polaire', 'n': 3, 'centre': [0, 800], 'pas': 120}},"
         " {'id': 5, 'forme': {'type': 'contour', 'sommets': [[300, 0], [400, 0], [400, 60]], 'bulges': [0, 0.2, 0]}}]}\n"
         "r = SL.calculer(d)\nc = SCO.controler({'version': 2, 'objets': [d['objets'][0]]}, tours=(64,))\n"
         "v, _ = SM.vers_document({'n': '2', 'k1': 'profil', 'f1': 'HEA', 'p1': 'HEA 200', 'k2': 'plat', 'b2': '220', 'h2': '12'})\n"
         "e = SM.ecarts({'n': '3', 'k1': 'plat', 'b1': '200', 'h1': '20', 'k2': 'plat', 'b2': '22', 'h2': '20', 'y2': '50', 'z2': '0', 'v2': 'true',"
         " 'k3': 'plat', 'b3': '22', 'h3': '20', 'y3': '50', 'z3': '0', 'v3': 'true'})\n"
         "print(json.dumps({'ok': r['ok'], 'A': r['A'], 'controle': bool(c), 'v2': len(v['objets']), 'message': e['message'],"
         " 'numpy': sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'scipy'))}))")
t0 = time.perf_counter()
p = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True, timeout=300)
try:
    sortie = json.loads(p.stdout.strip().splitlines()[-1])
except (ValueError, IndexError):
    sortie = {}
chk(f"les {len(MODULES)} modules du moteur (rdm/geometrie_*, rdm/section_*) se chargent sous un import qui REFUSE numpy et scipy ; "
    "calcul (profilé du catalogue, coupe, tube entaillé, contour à arc), contrôle indépendant, relecture d'une ancienne adresse et ses écarts "
    f"aboutissent ; aucun module numpy ni scipy chargé ({time.perf_counter() - t0:.1f} s)",
    p.returncode == 0 and sortie.get("ok") is True and sortie.get("controle") and sortie.get("v2") == 2 and "35,60" in (sortie.get("message") or "")
    and sortie.get("numpy") == [], (p.stdout[-300:], p.stderr[-500:]))
chk("la liste des modules du moteur est complète (20 fichiers : géométrie, formes, profilés, document, caractéristiques, plastique, "
    "opérations, torsion, contrôle, formes fermées, migration, calcul ; et, pour l'éditeur et la note, liens, fibres d'origine, cotes et "
    "accroches, propositions, scène, exemples)", len(MODULES) == 20 and "section_libre" in MODULES and "geometrie_plane" in MODULES
    and {"section_liens", "section_fibres", "section_cotes", "section_suggestions", "section_scene", "section_exemples"} <= set(MODULES), MODULES)

# ================================================================================================ bilan
print(f"\nPire écart moteur / oracle sur tous les documents confrontés : {PIRE['ecart']:.1e} ({PIRE['cas']})")
print("\nTABLEAU | cas | attendu (cahier, carte) | obtenu (moteur) | écart à la forme fermée ou à l'oracle")
for li in TABLEAU:
    print("TABLEAU | " + " | ".join(li))
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
