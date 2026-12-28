# -*- coding: utf-8 -*-
"""Moteur « Poutre béton armé » (beton/poutre) : la PARITÉ GELÉE avec l'écran Streamlit modules/poutre.py v2.40, la
référence d'origine. Chaque contrôle rougit si l'on retire ce qu'il protège.

(27/12/2026, migration vers le seul site, étape 3) L'écran est retiré avec l'application. Jusque-là cette suite chargeait
chaque poutre dans l'état du module, exécutait son calcul et son code d'écran, et comparait tout au moteur à 1e-9 près.
Ce qu'elle prouvait est gardé ainsi : sur les mêmes poutres (les 75 cas, bornes exactes comprises), la sortie ENTIÈRE du
moteur est comparée à son empreinte de ce jour-là, où chaque grandeur était celle du module (tests/parite_gelee).

  1. Données : classes_beton() est beton_classes.json ; nouvelle_poutre(), nouvelle_section() et nom_section_suivant()
     étaient les défauts du module, lus dans son état : gelés.
  2. À la main : deux sections recalculées ici avec les formules du bureau, écrites en N et en mm.
  3. Parité gelée (plus de 40 poutres, sections multiples) : toutes les grandeurs, la géométrie des lits, les états, les
     taux, les motifs, le statut et la vérification gouvernante de chaque poutre.
  4. Couverture : chaque bande de τ, chaque état, chaque motif de non-conformité, chaque terme de As,min,
     les bornes exactes (≤ et non <)… sont effectivement atteints par les cas.
  5. Sélecteur d'armatures : chaque disposition (aire, taux, états) gelée, et ce qu'elle dégrade relu par verifier().
  6. Format : JSON, normalisation (défauts, ValueError hors du domaine de l'écran), avertissement.
  7. Pureté : le moteur se charge et calcule dans un sous-processus où sys.meta_path REFUSE streamlit,
     pandas, reportlab (et numpy, matplotlib, scipy, pymupdf) et n'y charge que la bibliothèque standard,
     sous Python 3.12 et sous 3.13 (celui de Pyodide) s'il est installé — résultats identiques.
  9. Taux d'armature simplifié (l'option de l'écran) : gelé, cas par cas.

    /usr/bin/python3.12 tests/test_poutre_moteur.py
"""
import ast
import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from beton.donnees import classes as CB  # noqa: E402
from beton.poutre import entree as E  # noqa: E402
from beton.poutre import moteur as M  # noqa: E402
from parite_gelee import Gel, conclure  # noqa: E402

OK, KO = [], []
GEL = Gel("poutre_moteur")


def lire(*chemin):
    """Le texte d'un fichier du dépôt ("" s'il n'existe pas)."""
    f = os.path.join(RACINE, *chemin)
    if not os.path.exists(f):
        return ""
    with open(f, encoding="utf-8") as fh:
        return fh.read()


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


TOL = 1e-9
ECART = {"max": 0.0, "n": 0, "bit": 0}


def _nombre(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def egal(a, b):
    """1e-9 relatif pour deux nombres ; égalité stricte pour le reste (textes, booléens, None)."""
    if not (_nombre(a) and _nombre(b)):
        return a == b
    ECART["n"] += 1
    if a == b:
        ECART["bit"] += 1
        return True
    e = abs(a - b) / max(abs(a), abs(b))
    ECART["max"] = max(ECART["max"], e)
    return e <= TOL


def ecarts_json(a, b, chemin="", out=None):
    """Les écarts entre deux sorties JSON : mêmes clés, mêmes longueurs, nombres à 1e-9."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{chemin} : clés {sorted(set(a) ^ set(b))}")
        for k in sorted(set(a) & set(b)):
            ecarts_json(a[k], b[k], f"{chemin}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{chemin} : {len(a)} ≠ {len(b)} éléments")
        for i, (x, y) in enumerate(zip(a, b)):
            ecarts_json(x, y, f"{chemin}[{i}]", out)
    elif not egal(a, b):
        out.append(f"{chemin} : {a!r} ≠ {b!r}")
    return out


# ------------------------------------------------------------------ les cas, au format du moteur
def sec(nom, M_inf=0.0, M_sup=0.0, V=0.0, inf=((2, 16),), sup=((2, 16),), et=(("etrier", 10),), pas=30.0,
        yG_inf=None, yG_sup=None):
    return {"nom": nom, "M_inf": M_inf, "M_sup": M_sup, "V": V,
            "inf": [{"n": n, "d": d} for n, d in inf], "sup": [{"n": n, "d": d} for n, d in sup],
            "etriers": [{"type": t, "d": d} for t, d in et], "pas": pas, "yG_inf": yG_inf, "yG_sup": yG_sup}


def poutre(nom, sections, **kw):
    p = {"nom": nom, "sections": sections}
    p.update(kw)
    return M.normaliser(p)


CL = M.classes_beton()
L2 = ((2, 16), (2, 16))
CAS = [  # (description, poutre)
    ("défauts du module (nouvelle_poutre)", M.nouvelle_poutre()),
    ("V1 du site 30×50 : travée A et appui B (étrier + épingle)",
     poutre("V1", [sec("A", 122, 0, 60, ((3, 20),), ((2, 16),), (("etrier", 8),), 20),
                   sec("B", 0, 95, 120, ((2, 20),), ((4, 16),), (("etrier", 8), ("epingle", 8)), 10)],
            b=30, h=50, jeu_entre_lits=1.5)),
    ("travée seule (M_inf), C25/30, B500, V = 0",
     poutre("T1", [sec("A", 85, 0, 0, ((3, 16),), ((2, 12),))], b=25, h=50, beton="C25/30")),
    ("même travée en B400 (μ_a400)",
     poutre("T1-B400", [sec("A", 85, 0, 0, ((3, 16),), ((2, 12),))], b=25, h=50, beton="C25/30", fyk=400)),
    ("appui seul (M_sup) avec effort tranchant",
     poutre("A1", [sec("A", 0, 140, 150, ((2, 12),), ((4, 20),), (("etrier", 8),), 15)], b=30, h=55)),
    ("travée et appui sur la même section, étrier + épingle Ø10",
     poutre("TA", [sec("A", 90, 140, 180, ((3, 20),), ((3, 25),), (("etrier", 10), ("epingle", 10)), 12)],
            b=35, h=60)),
    ("moments nuls, effort tranchant seul",
     poutre("V", [sec("A", 0, 0, 80, pas=20)], b=25, h=45)),
    ("deux lits inférieurs (2Ø20 + 2Ø16), jeu entre lits 2 cm",
     poutre("2L", [sec("A", 220, 0, 140, ((2, 20), (2, 16)), ((2, 12),), (("etrier", 10),), 15)],
            b=30, h=60, jeu_entre_lits=2.0)),
    # (le jeu entre lits de l'audit : 1 cm, le défaut d'alors — 2,5 cm depuis le 13/11/2026 ; voir H2b)
    ("audit C-1 : trois lits en bas, la famille la plus exigeante gouverne la hauteur",
     poutre("C-1", [sec("A", 150, 160, 120, ((2, 16),) * 3, ((2, 16),))], b=30, h=60, jeu_entre_lits=1.0)),
    ("quatre lits en bas, deux en haut, deux étriers Ø12, grande section",
     poutre("4L", [sec("A", 600, 250, 400, ((3, 25), (3, 25), (2, 20), (2, 16)), ((3, 20), (2, 16)),
                       (("etrier", 12), ("etrier", 12)), 10)], b=40, h=80)),
]
for beton in CL:  # les cinq bétons : bandes de τ différentes pour le même V
    CAS.append((f"béton {beton}, V = 170 kN",
                poutre(f"B-{beton}", [sec("A", 150, 60, 170, ((4, 20),), ((2, 16),), (("etrier", 10),), 12)],
                       b=30, h=50, beton=beton)))
CAS += [
    ("γs = 1,15 (fyd = 435 N/mm²)", poutre("GS115", [sec("A", 150, 50, 160, ((3, 20),), ((2, 12),), pas=15)],
                                          b=30, h=50, gamma_s=1.15)),
    ("γs = 1,35, B400, C35/45", poutre("GS135", [sec("A", 110, 40, 140, ((3, 20),), ((2, 12),), pas=18)],
                                       b=30, h=50, gamma_s=1.35, fyk=400, beton="C35/45")),
    ("enrobage 2,5 cm, jeu premier lit 0,5 cm", poutre("E25", [sec("A", 100, 30, 90, ((3, 16),), ((2, 12),), pas=20)],
                                                      b=25, h=50, enrobage=2.5, jeu_premier_lit=0.5)),
    ("enrobage 5 cm, jeu premier lit 1 cm, jeu entre lits nul, deux lits",
     poutre("E5", [sec("A", 180, 0, 100, ((3, 20), (3, 16)), ((2, 12),), pas=20)], b=30, h=60, enrobage=5.0,
            jeu_premier_lit=1.0, jeu_entre_lits=0.0)),
    ("enrobage 4 cm, jeu entre lits 2,5 cm, deux lits en haut",
     poutre("E4", [sec("A", 60, 200, 150, ((2, 16),), ((3, 20), (2, 20)), pas=15)], b=30, h=60, enrobage=4.0,
            jeu_entre_lits=2.5)),
    ("étriers Ø6", poutre("ET6", [sec("A", 40, 0, 35, ((2, 12),), ((2, 10),), (("etrier", 6),), 15)], b=20, h=35)),
    ("étrier Ø12 + deux épingles Ø8 (le Ø max place le lit 1)",
     poutre("ET12", [sec("A", 160, 0, 200, ((4, 20),), ((2, 12),), (("etrier", 12), ("epingle", 8), ("epingle", 8)), 15)],
            b=35, h=55)),
    ("τ dans la bande I (pas besoin d'étriers)", poutre("TAU-I", [sec("A", 80, 0, 50, ((3, 16),), pas=25)], b=30, h=50)),
    ("τ dans la bande II (besoin d'étriers)", poutre("TAU-II", [sec("A", 80, 0, 100, ((3, 16),), pas=20)], b=30, h=50)),
    ("τ dans la bande IV (barres inclinées : warn)", poutre("TAU-IV", [sec("A", 80, 0, 200, ((3, 16),), pas=10)], b=30, h=50)),
    ("τ au-delà de τ_adm,IV (inacceptable)", poutre("TAU-X", [sec("A", 80, 0, 300, ((3, 16),), pas=8)], b=30, h=50)),
    ("pas trop grand : pas > s_th", poutre("PAS", [sec("A", 80, 0, 100, ((3, 16),), et=(("etrier", 8),), pas=20)], b=30, h=50)),
    ("s_max gouverne : pas de 32 cm > 30 cm", poutre("SMAX", [sec("A", 80, 0, 50, ((3, 16),), pas=32)], b=30, h=50)),
    ("borne naturelle : pas = s_max = 30 cm", poutre("SMAX30", [sec("A", 80, 0, 50, ((3, 16),), pas=30)], b=30, h=50)),
    ("hauteur insuffisante (20 × 40, M = 100)", poutre("HMIN", [sec("A", 100, 0, 40, ((4, 20),))], b=20, h=40)),
    ("acier insuffisant (2Ø16 pour M = 150)", poutre("ASINS", [sec("A", 150, 0, 60, ((2, 16),))], b=30, h=50)),
    ("acier excessif : As > As,max (15 × 25, 6Ø20)", poutre("ASMAX", [sec("A", 20, 0, 10, ((6, 20),), ((2, 8),), (("etrier", 6),), 10)],
                                                         b=15, h=25)),
    ("As,min de la face sup. = 0,25·As,req de la face inf.", poutre("OPP", [sec("A", 200, 0, 0, ((4, 20),), ((2, 16),))], b=30, h=50)),
    ("géométrie impossible en flexion : y_G > h (h = 8 cm, quatre lits)",
     poutre("GEO", [sec("A", 5, 0, 2, L2 * 2, ((2, 8),), (("etrier", 6),), 10)], b=20, h=8)),
    ("géométrie impossible au cisaillement : h = 5 cm, lit 1 à 5,0 cm (d = 0)",
     poutre("GEO5", [sec("A", 0, 0, 3, ((2, 16),), ((2, 16),), (("etrier", 10),), 10)], b=20, h=5)),
    # d ≤ 0 donne d = 0,1 cm dans les formules : s_max = 0,075 cm refuse déjà tout pas réaliste, As,req explose dès
    # que M > 0 ; ces deux cas sont ceux où SEUL le contrôle de d refuse (pas de 0,05 cm ; aucun moment)
    ("d = 0 et pas de 0,05 cm : seul le contrôle de d refuse le pas",
     poutre("GEO5P", [sec("A", 0, 0, 3, ((2, 16),), ((2, 16),), (("etrier", 10),), 0.05)], b=20, h=5)),
    ("y_G > h sans moment (h = 6 cm, quatre lits 2Ø6) : seul le contrôle de d refuse la face",
     poutre("GEO6", [sec("A", 0, 0, 0, ((2, 6),) * 4, ((2, 6),), (("etrier", 6),), 10)], b=20, h=6)),
    ("y_G imposés en bas et en haut", poutre("YG", [sec("A", 120, 80, 90, ((3, 20), (2, 16)), ((3, 16),), pas=20,
                                                       yG_inf=7.37, yG_sup=4.83)], b=30, h=55)),
    ("enrobage nul : le module le lit 3,0 cm", poutre("E0", [sec("A", 90, 20, 70, ((3, 16),), ((2, 12),), pas=20)],
                                                   b=30, h=50, enrobage=0.0)),
    ("grande poutre 100 × 120, Ø32 et Ø40",
     poutre("XL", [sec("A", 1500, 400, 900, ((6, 32), (6, 32), (4, 40)), ((4, 25),),
                       (("etrier", 12), ("etrier", 12), ("epingle", 12), ("epingle", 12)), 12)], b=100, h=120)),
    ("petite poutre 15 × 25, étrier Ø6", poutre("XS", [sec("A", 8, 0, 15, ((2, 10),), ((2, 8),), (("etrier", 6),), 10)],
                                                b=15, h=25)),
    ("valeurs non entières (22,5 × 47,5 ; M = 37,25 ; pas 17,5)",
     poutre("DEC", [sec("A", 37.25, 12.75, 48.4, ((3, 12),), ((2, 10),), (("etrier", 8),), 17.5)], b=22.5, h=47.5,
            enrobage=2.75, jeu_premier_lit=0.25, jeu_entre_lits=1.25)),
    ("égalité M_inf = M_sup sur les mêmes lits : l'inférieure gouverne la hauteur",
     poutre("EGAL", [sec("A", 80, 80, 60, ((3, 16),), ((3, 16),), pas=20)], b=30, h=50)),
    ("M_sup gouverne la hauteur", poutre("MSUP", [sec("A", 50, 150, 100, ((2, 16),), ((4, 20),), pas=15)], b=30, h=55)),
    ("cinq sections aux statuts mêlés (ok, warn, nok, V = 0)",
     poutre("MIX", [sec("A", 80, 0, 50, ((3, 16),), pas=25), sec("B", 80, 0, 200, ((3, 16),), pas=10),
                    sec("C", 150, 0, 60, ((2, 16),)), sec("D", 60, 0, 0, ((3, 12),)),
                    sec("E", 0, 120, 140, ((2, 12),), ((4, 16),), (("etrier", 8),), 12)], b=30, h=50)),
    ("deux sections, poutre « warn » (barres inclinées, rien de non conforme)",
     poutre("WARN", [sec("A", 80, 0, 200, ((3, 16),), pas=10), sec("B", 50, 0, 40, ((3, 16),), pas=25)], b=30, h=50)),
]


def aleatoire(rng, k):
    """Une poutre tirée au sort (graine fixe) : dimensions, matériaux, jeux, lits, étriers, efforts."""
    b, h = float(rng.choice(range(15, 65, 5))), float(rng.choice(range(25, 105, 5)))
    beton, fyk = rng.choice(sorted(CL)), rng.choice((400, 500))
    p = {"nom": f"Aléa {k}", "b": b, "h": h, "beton": beton, "fyk": fyk, "gamma_s": rng.choice((1.15, 1.3, 1.5)),
         "enrobage": rng.choice((2.0, 2.5, 3.0, 3.5, 4.0, 5.0)), "jeu_premier_lit": rng.choice((0.0, 0.5, 1.0)),
         "jeu_entre_lits": rng.choice((0.0, 1.0, 1.5, 2.0)), "sections": []}
    m_ref = (8.5 * h) ** 2 * CL[beton]["alpha_b"] * 10 * b * CL[beton][f"mu_a{fyk}"] / 1e6     # ≈ M qui remplit h
    v_ref = 0.064 * CL[beton]["fck_cube"] / 1.05 * 0.75 * b * h * 100 / 1e3                    # V à τ_adm,IV
    for i in range(rng.randint(1, 3)):
        def lits():
            return [(rng.randint(2, 6), rng.choice(E.DIAMETRES[1:-1])) for _ in range(rng.choices((1, 2, 3, 4), (6, 3, 1, 1))[0])]
        et = [("etrier" if j == 0 else rng.choice(("etrier", "epingle")), rng.choice(E.DIAMETRES_ETRIERS))
              for j in range(rng.randint(1, 3))]
        p["sections"].append(sec("ABC"[i], round(rng.uniform(0, 1.3 * m_ref), 2) if rng.random() < 0.85 else 0.0,
                                 round(rng.uniform(0, 0.6 * m_ref), 2) if rng.random() < 0.5 else 0.0,
                                 round(rng.uniform(0, 1.2 * v_ref), 1) if rng.random() < 0.85 else 0.0,
                                 lits(), lits(), et, float(rng.choice(range(5, 36))),
                                 yG_inf=round(rng.uniform(3.5, 9.0), 2) if rng.random() < 0.1 else None))
    return M.normaliser(p)


RNG = random.Random(20261106)
CAS += [(f"tirage {k:02d} (graine 20261106)", aleatoire(RNG, k)) for k in range(1, 25)]


def cas(debut):
    """La poutre du cas dont la description commence par ``debut``."""
    return next(p for d, p in CAS if d.startswith(debut))

# ------------------------------------------------------------------ 1. données
print("=== 1. Données : classes de béton, défauts du module ===")
FICHIER = json.loads(lire("beton_classes.json"))
chk("classes_beton() rend beton_classes.json, lu par le lecteur unique (beton/donnees/classes.py)",
    M.classes_beton() == FICHIER and os.path.samefile(CB.CHEMIN, os.path.join(RACINE, "beton_classes.json")))
copie = M.classes_beton()
copie["C30/37"]["alpha_b"] = 1.0
chk("classes_beton() rend une copie : la modifier ne change pas le calcul",
    M.classes_beton() == FICHIER and M.verifier(M.nouvelle_poutre())["materiaux"]["alpha_b"] == FICHIER["C30/37"]["alpha_b"])

# (27/12/2026 : ces défauts étaient LUS dans l'état du module — _ensure_global_defaults, _init_beams_if_needed,
#  _ensure_defaults_for_beam, _add_section, _next_section_name — et comparés ; le module retiré, ils sont gelés)
chk("les listes du moteur étaient celles du module (Ø, Ø d'étriers, lits par face) : gelées",
    GEL.tenir("données · listes", [list(E.DIAMETRES), list(E.DIAMETRES_ETRIERS), E.MAX_LITS]))
# (la règle de position du 13/11/2026, beton/position.py : le jeu de pose du bureau vaut 1 cm — le module disait 0 —
#  et l'arrondi est une clé nouvelle ; le jeu entre lits vaut 2,5 cm — le module disait 1 cm, sous le minimum de
#  l'EC2 8.2(2) pour deux lits Ø16, décision du propriétaire du 13/11/2026 ; tout le reste était l'état du module)
neuve = M.nouvelle_poutre()
chk("nouvelle_poutre() : le jeu de pose du bureau (1 cm) et l'arrondi (0,5 cm) de la règle du 13/11/2026 ; le jeu entre "
    "lits de 2,5 cm (le module : 1 cm)", neuve["jeu_premier_lit"] == 1.0 and neuve["arrondi"] == 0.5 and neuve["jeu_entre_lits"] == 2.5,
    (neuve["jeu_premier_lit"], neuve.get("arrondi"), neuve["jeu_entre_lits"]))
neuve = {k: v for k, v in neuve.items() if k not in ("jeu_premier_lit", "arrondi", "jeu_entre_lits")}
chk("nouvelle_poutre() était l'état du module au premier affichage (20 × 40, C30/37, B500, γs 1,5, 2Ø16, étrier Ø10…), "
    "hors jeu de pose, arrondi et jeu entre lits : gelée", GEL.tenir("données · nouvelle_poutre", neuve) and neuve["b"] == 20 and neuve["h"] == 40)
chk("nouvelle_section() était la section que le bouton ➕ du module ajoutait, et nom_section_suivant() sa lettre : gelées",
    GEL.tenir("données · nouvelle_section", M.nouvelle_section(M.nom_section_suivant(M.nouvelle_poutre()))))
for noms in (["A", "B", "D"], ["B"], [chr(65 + i) for i in range(26)], [" A ", "C"]):
    obtenu = M.nom_section_suivant({"sections": [{"nom": n} for n in noms]})
    chk(f"nom_section_suivant({noms if len(noms) < 5 else 'A…Z'}) = {obtenu!r} comme _next_section_name : gelé",
        GEL.tenir(f"données · nom_section_suivant({'/'.join(noms)})", obtenu), obtenu)

# ------------------------------------------------------------------ 2. à la main
print("\n=== 2. Contrôles à la main (formules du bureau écrites en N et en mm) ===")


def arr5(x_mm):
    """Arrondi aux 5 mm supérieurs."""
    return math.ceil(x_mm / 5.0) * 5.0


def proche(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def fr(x, nd):
    """Un nombre à la française, pour les libellés."""
    return f"{x:.{nd}f}".replace(".", ",")


# H1 : la section A de V1 — C30/37 (fck 30, fck,cube 37, α_b 12,96, μ_a500 0,1709), B500, γs 1,5, 300 × 500 mm,
#      enrobage 30 mm, étrier Ø8, 3Ø20 en bas, 2Ø16 en haut, M_inf = 122 kN·m, V = 60 kN, pas 200 mm
r1 = M.verifier(cas("V1 du site"))["sections"][0]
g1 = r1["grandeurs"]
v1 = {v["cle"]: v for v in r1["verifications"]}
fyd = 500 / 1.5
# la règle de position du 13/11/2026 (beton/position.py) : ⌈c + Ø étrier + Ø/2 + jeu de pose⌉ au pas de 5 mm, une fois
e_inf, e_sup = arr5(30 + 8 + 20 / 2 + 10), arr5(30 + 8 + 16 / 2 + 10)  # ⌈58⌉ = 60 et ⌈56⌉ = 60 mm
hu = math.sqrt(122e6 / (12.96 * 300 * 0.1709))                          # mm
As_req = 122e6 / (fyd * 0.9 * (500 - e_inf))                            # mm²
fctm = 0.30 * 30 ** (2 / 3)
As_min_inf = max(0.26 * fctm / 500 * 300 * 500, 0.0013 * 300 * 500, 0.25 * 0.0)
As_min_sup = max(0.26 * fctm / 500 * 300 * 500, 0.0013 * 300 * 500, 0.25 * As_req)
As3, As2 = 3 * math.pi * 20 ** 2 / 4, 2 * math.pi * 16 ** 2 / 4
tau, tau_1 = 60e3 / (0.75 * 300 * 500), 0.016 * 37 / 1.05
s_th = 2 * math.pi * 8 ** 2 / 4 * fyd * (500 - min(e_inf, e_sup)) / 60e3    # mm
s_lim = min(s_th, min(0.75 * (500 - min(e_inf, e_sup)), 300.0))
chk("H1 lits : axe de calcul à 60 mm en bas (⌈30 + 8 + 10 + 10 (jeu)⌉₅ = ⌈58⌉₅) et en haut (⌈30 + 8 + 8 + 10⌉₅ = ⌈56⌉₅)",
    proche(g1["dist_lit1_inf"] * 10, e_inf) and proche(g1["dist_lit1_sup"] * 10, e_sup), (g1["dist_lit1_inf"], g1["dist_lit1_sup"]))
chk(f"H1 hauteur : h_min = √(M/(α_b·b·μ)) + y_G = {fr(hu / 10, 2)} + 6,0 = {fr(hu / 10 + 6, 2)} cm, taux h_min/h",
    proche(g1["h_min"], hu / 10 + e_inf / 10) and proche(v1["hauteur"]["taux"], (hu + e_inf) / 500), g1["h_min"])
chk(f"H1 As,req = M/(fyd·0,9·d) = {fr(As_req, 1)} mm², taux = As,req/As = {fr(As_req / As3, 4)}",
    proche(g1["As_req_inf"], As_req) and proche(v1["inf"]["taux"], As_req / As3), (g1["As_req_inf"], v1["inf"]["taux"]))
chk(f"H1 As,min : {fr(As_min_inf, 2)} mm² en bas, {fr(As_min_sup, 2)} mm² en haut (0,25·As,req inf. = {fr(0.25 * As_req, 2)})",
    proche(g1["As_min_inf"], As_min_inf) and proche(g1["As_min_sup"], As_min_sup) and proche(v1["sup"]["taux"], As_min_sup / As2),
    (g1["As_min_inf"], g1["As_min_sup"]))
chk(f"H1 τ = V/(0,75·b·h) = {fr(tau, 4)} ≤ τ_adm,I = 0,016·37/1,05 = {fr(tau_1, 4)} N/mm² : bande I, taux τ/τ_adm,I",
    proche(g1["tau"], tau) and g1["bande_tau"] == "I" and proche(v1["tau"]["taux"], tau / tau_1) and v1["tau"]["etat"] == "ok")
chk(f"H1 s_th = Ast·fyd·d/V = {fr(s_th / 10, 3)} cm, s_lim = min(s_th ; 30 cm), taux = 20/s_lim",
    proche(g1["s_th"] * 10, s_th) and proche(g1["s_lim"] * 10, s_lim) and proche(v1["pas"]["taux"], 200 / s_lim)
    and g1["s_th_tronque"] == math.floor(s_th) / 10, (g1["s_th"], g1["s_th_tronque"]))

# H2 : audit C-1 — 300 × 600, trois lits 2Ø16 en bas (y_G = 85 mm), un lit en haut (60 mm) ; M_inf = 150 < M_sup =
#      160 kN·m, mais c'est M_inf qui exige le plus : 47,5 + 8,5 = 56,0 cm > 49,1 + 6,0 = 55,1 cm. Les lits du bas, aux
#      positions RÉELLES 48, 74 et 100 mm (30 + 10 + 8 ; + 8 + 10 + 8 ; + 26), à ⌈réel + 10⌉₅ = 60, 85, 110 mm
r2 = M.verifier(cas("audit C-1"))["sections"][0]
g2 = r2["grandeurs"]
r1 = 30 + 10 + 8                                                         # étrier Ø10 par défaut, Ø16 / 2
lits = [arr5(r + 10) for r in (r1, r1 + 8 + 10 + 8, r1 + 2 * (8 + 10 + 8))]   # 60, 85, 110 mm
hu150, hu160 = (math.sqrt(m * 1e6 / (12.96 * 300 * 0.1709)) for m in (150, 160))
chk("H2 lits du bas à 60, 85, 110 mm (calcul) ; y_G = 85 mm", [round(x["distance"] * 10, 9) for x in r2["geometrie"]["inf"]["lits"]] == lits
    and proche(g2["yG_inf"] * 10, sum(lits) / 3), r2["geometrie"]["inf"]["lits"])
chk(f"H2 la famille inférieure gouverne : {fr(hu150 / 10, 2)} + 8,5 = {fr((hu150 + 85) / 10, 2)} cm > {fr((hu160 + 60) / 10, 2)} cm",
    g2["face_hauteur"] == "inf" and proche(g2["h_min"], (hu150 + 85) / 10) and g2["M_hauteur"] == 150, (g2["face_hauteur"], g2["h_min"]))
# H2b : le JEU ENTRE LITS du bureau, 2,5 cm (décision du 13/11/2026) — deux lits 2Ø16 en bas d'une poutre neuve : réels
#       48 mm (30 + 10 + 8) et 48 + 8 + 25 + 8 = 89 mm, soit 25 mm LIBRES (le minimum de l'EC2 8.2(2) : max(Ø ; d_g + 5 ;
#       20) pour d_g = 20 mm) ; axes de calcul ⌈réel + 10⌉₅ = 60 et 100 mm
p2b = M.nouvelle_poutre()
p2b["sections"][0]["inf"] = [{"n": 2, "d": 16}, {"n": 2, "d": 16}]
l2b = M.verifier(p2b)["sections"][0]["geometrie"]["inf"]["lits"]
chk("H2b deux lits 2Ø16 au jeu du bureau (2,5 cm) : réels 48 et 89 mm (25 mm libres), calcul 60 et 100 mm",
    [round(x["reel"] * 10, 9) for x in l2b] == [48.0, 89.0] and [round(x["distance"] * 10, 9) for x in l2b] == [60.0, 100.0]
    and round((l2b[1]["reel"] - l2b[0]["reel"]) * 10 - 16, 9) == 25.0, l2b)
tau2 = 120e3 / (0.75 * 300 * 600)
chk(f"H2 τ = {fr(tau2, 4)} N/mm² entre τ_adm,I et τ_adm,II = 0,032·37/1,05 : bande II, état ok",
    proche(g2["tau"], tau2) and g2["bande_tau"] == "II" and proche(g2["tau_lim"], 0.032 * 37 / 1.05))

# ------------------------------------------------------------------ 3. parité gelée
def faits(p, res):
    """Ce que le cas atteint (couverture), lu dans la sortie du moteur — celle que la parité gelée tient."""
    out = {f"béton {p['beton']}", f"B{p['fyk']}", f"γs {p['gamma_s']}", f"enrobage {p['enrobage']}",
           f"jeu 1 {p['jeu_premier_lit']}", f"jeu L {p['jeu_entre_lits']}", f"poutre {res['statut']}"}
    if len(p["sections"]) > 1:
        out.add("plusieurs sections")
    for s, es in zip(p["sections"], res["sections"]):
        g = es["grandeurs"]
        v = {x["cle"]: x for x in es["verifications"]}
        out |= {f"lits {len(s['inf'])}", f"lits {len(s['sup'])}", f"statut {es['statut']}", f"hauteur {g['face_hauteur']}"}
        out |= {f"étrier Ø{e['d']}" for e in s["etriers"]} | {e["type"] for e in s["etriers"]}
        out |= {f"{len(s['etriers'])} lignes"} if len(s["etriers"]) > 1 else set()
        out |= {f"motif {m}" for x in v.values() for m in x["motifs"]}
        out |= {f"état {k} {x['etat']}" for k, x in v.items()} | {f"taux {k} > 1" for k, x in v.items() if x["taux"] > 1}
        out |= {f"As,min {g[f'As_min_terme_{f}']}" for f in ("inf", "sup")}
        out |= {f"y_G imposé {f}" for f in ("inf", "sup") if g[f"yG_impose_{f}"]}
        if not s["M_inf"] and not s["M_sup"]:
            out.add("sans moment")
        if not s["V"]:
            out.add("V = 0")
        else:
            out.add(f"bande {g['bande_tau']}")
            out.add("s_lim = s_th" if g["s_th"] < g["s_max"] else "s_lim = s_max")
            if v["tau"]["etat_bande"] != v["tau"]["etat"]:
                out.add("écran τ ≠ état (d = 0)")
        for x in v.values():  # une borne exacte : le taux vaut 1 pile et l'état reste « ok » (≤, pas <)
            if x["taux"] == 1.0 and x["etat"] != "nok":
                out.add(f"borne {x['cle']}" + (f" {g['bande_tau']}" if x["cle"] == "tau" else ""))
    if res["avertissements"]:
        out |= {f"avertissement {a['code']}" for a in res["avertissements"]}
    return out


def avec(p, **sections):
    """Une copie de p dont la première section reçoit ``sections`` (et la poutre, les clés b/h)."""
    q = copy.deepcopy(p)
    for k, x in sections.items():
        (q if k in ("b", "h") else q["sections"][0])[k] = x
    return q


print("\n=== 3. Parité gelée avec modules/poutre.py, cas par cas (grandeurs, états, taux) ===")
# les bornes EXACTES : pas = s_lim et h = h_min ont été construits le jour du retrait avec le module lui-même (son code
# d'écran, mot pour mot) — ses deux valeurs sont écrites ici au bit près ; τ = τ_adm,I/II/IV se construit sans lui
base = cas("pas trop grand")
CAS.append(("borne exacte : pas = s_th (construit avec le module)", avec(base, pas=float.fromhex("0x1.d7d348bd51d05p+3"))))
CAS.append(("borne exacte : h = h_min (construit avec le module)", avec(base, h=float.fromhex("0x1.45968cbef3070p+5"))))
for bande, k in (("I", 0.016), ("II", 0.032), ("IV", 0.064)):
    cible, den = k * 37 / 1.05, 0.75 * 30.0 * 50.0 * 100
    V0 = cible * den / 1e3
    essais = [V0]
    for sens in (math.inf, -math.inf):
        V = V0
        for _ in range(64):
            V = math.nextafter(V, sens)
            essais.append(V)
    V = next((x for x in essais if x * 1e3 / den == cible), None)
    if V is not None:
        CAS.append((f"borne exacte : τ = τ_adm,{bande} (V = {V!r})", avec(base, V=V, pas=5.0)))
    else:
        print(f"     (aucun V flottant ne donne τ = τ_adm,{bande} exactement pour 30 × 50 : borne non construite)")

COUV = set()
for k, (desc, p) in enumerate(CAS):
    res = M.verifier(p)
    COUV |= faits(p, res)
    n_g = sum(len(es["grandeurs"]) for es in res["sections"])
    chk(f"cas {k + 1:02d} · {desc} — {len(p['sections'])} section(s), {n_g} grandeurs, états, taux : ce que le moteur donnait "
        "le jour du retrait", GEL.tenir(f"parité · cas {k + 1:02d} · {desc}", {"poutre": p, "resultat": res}))
chk(f"{len(CAS)} poutres ({sum(len(p['sections']) for _, p in CAS)} sections) tenues par le gel : au moins 40",
    len(CAS) >= 40)

print("\n=== 4. Couverture : ce que les cas atteignent réellement ===")
ATTENDUS = (
    ["bande I", "bande II", "bande IV", "bande hors", "V = 0", "sans moment", "plusieurs sections"]
    + [f"état {k} {e}" for k in ("hauteur", "inf", "sup", "pas") for e in ("ok", "nok")]
    + ["état tau ok", "état tau warn", "état tau nok", "statut ok", "statut warn", "statut nok",
       "poutre ok", "poutre warn", "poutre nok"]
    + [f"motif {m}" for m in ("hauteur_insuffisante", "d_utile_negatif", "acier_insuffisant", "acier_excessif",
                              "barres_inclinees", "cisaillement_excessif", "pas_trop_grand")]
    + [f"taux {k} > 1" for k in ("hauteur", "inf", "sup", "tau", "pas")]
    + ["As,min ec", "As,min plancher", "As,min opposee", "s_lim = s_th", "s_lim = s_max",
       "hauteur inf", "hauteur sup", "hauteur None", "écran τ ≠ état (d = 0)"]
    + ["lits 1", "lits 2", "lits 3", "lits 4", "epingle", "3 lignes"] + [f"étrier Ø{d}" for d in E.DIAMETRES_ETRIERS]
    + [f"béton {b}" for b in CL] + ["B400", "B500", "γs 1.15", "γs 1.35", "γs 1.5"]
    + ["enrobage 0.0", "enrobage 2.5", "enrobage 4.0", "enrobage 5.0", "jeu 1 0.5", "jeu 1 1.0", "jeu L 0.0",
       "jeu L 2.0", "jeu L 2.5", "y_G imposé inf", "y_G imposé sup", "avertissement enrobage_nul"]
    + ["borne pas", "borne hauteur", "borne tau I", "borne tau II", "borne tau IV"])
manque = [a for a in ATTENDUS if a not in COUV]
chk(f"les cas atteignent les {len(ATTENDUS)} situations attendues (bandes, états, motifs, termes, bornes…)",
    not manque, manque)

print("\n=== 5. Sélecteur d'armatures : chaque disposition gelée (elle était repassée par le module) ===")

def non_conformes(p_, i_, face_):
    """Ce que verifier() dit non conforme dans une section, hors de l'acier et du lit de la face que l'on choisit."""
    r_ = M.verifier(p_)["sections"][i_]
    return ({v["cle"] for v in r_["verifications"] if v["etat"] == M.NOK and v["cle"] != face_}
            | {it["cle"] for it in r_["dispositions"]["items"] if it["etat"] == "nok" and not (it["face"] == face_ and it["cle"] in ("lit", "cadre"))})

for desc, nom, face in (("V1 du site", "A", "inf"), ("V1 du site", "B", "sup"), ("même travée en B400", "A", "inf"),
                        ("audit C-1", "A", "inf"), ("y_G imposés", "A", "sup"), ("cinq sections", "E", "sup")):
    p = cas(desc)
    cands = M.candidats_armatures(p, nom, face)
    sid = [s["nom"] for s in p["sections"]].index(nom) + 1
    ecarts = []
    tenu = GEL.tenir(f"sélecteur · {p['nom']} · section {nom} · {face}", cands)
    couples = [(c["n"], c["d"]) for c in cands]
    forme = (len(cands) == 30 and sorted(couples) == [(n, d) for n in range(2, 7) for d in (10, 12, 16, 20, 25, 32)]
             and all(d in E.DIAMETRES for _, d in couples)
             and [c["aire"] for c in cands] == sorted(c["aire"] for c in cands))
    # (le harnais SUIT, audit du 23/12/2026, BETO-05 : l'optimal ne rend rien non conforme. Dans ces six cas, la plus petite
    #  aire « ok » convient : elle le reste. Ce qu'une disposition dégrade est relu ici par verifier(), sur une copie)
    premier_ok = next((c for c in cands if c["ok"]), None)
    avant = non_conformes(p, sid - 1, face)
    for c in cands:
        q = copy.deepcopy(p)
        q["sections"][sid - 1][face] = [{"n": c["n"], "d": c["d"]}]
        if set(c["degrade"]) != non_conformes(q, sid - 1, face) - avant:
            ecarts.append(f"{c['nom']}.degrade : {c['degrade']}")
    actuel = p["sections"][sid - 1][face]
    retenue = [f"{x['n']}Ø{x['d']}" for x in actuel if len(actuel) == 1 and 2 <= x["n"] <= 6 and x["d"] in M.CANDIDATS_D]
    marques = (sum(c["optimal"] for c in cands) == (premier_ok is not None) and (premier_ok is None or premier_ok["optimal"])
               and [c["nom"] for c in cands if c["retenue"]] == retenue)
    chk(f"sélecteur {p['nom']} · section {nom} · {face} : 30 dispositions (n 2…6, Ø 10…32) triées par aire, "
        f"optimal = {premier_ok['nom'] if premier_ok else 'aucune'} ; aire, taux, états : ceux du jour du retrait",
        not ecarts and forme and marques and tenu, (ecarts[:4], forme, marques, tenu))

# ------------------------------------------------------------------ 6. format
print("\n=== 6. Format : JSON, normalisation, domaine de l'écran ===")
tous = [M.verifier(p) for _, p in CAS]
chk("la sortie de verifier() est du JSON strict (sans NaN) et se relit à l'identique",
    all(json.loads(json.dumps(r, allow_nan=False)) == r for r in tous))
chk("normaliser() est idempotente et {} donne nouvelle_poutre()",
    all(M.normaliser(M.normaliser(p)) == M.normaliser(p) for _, p in CAS) and M.normaliser({}) == M.nouvelle_poutre())
entree = copy.deepcopy(cas("V1 du site"))
M.verifier(entree)
M.candidats_armatures(entree, "A", "inf")
chk("verifier() et candidats_armatures() ne modifient pas la poutre reçue", entree == cas("V1 du site"))
chk("les types d'étriers du module (« Étrier », « Épingle ») sont admis",
    M.normaliser(avec(M.nouvelle_poutre(), etriers=[{"type": "Étrier", "d": 8}, {"type": "Épingle", "d": 8}]))
    ["sections"][0]["etriers"] == [{"type": "etrier", "d": 8}, {"type": "epingle", "d": 8}])
chk("sans nom, une section prend la première lettre libre",
    [s["nom"] for s in M.normaliser({"sections": [{"nom": "A"}, {}, {"nom": "C"}, {}]})["sections"]] == ["A", "B", "C", "D"])
REFUS = (("largeur nulle", {"b": 0}), ("hauteur négative", {"h": -40}), ("classe inconnue", {"beton": "C16/20"}),
         ("nuance 450", {"fyk": 450}), ("γs nul", {"gamma_s": 0}), ("enrobage négatif", {"enrobage": -1}),
         ("jeu négatif", {"jeu_entre_lits": -0.5}), ("largeur en texte", {"b": "30"}), ("hauteur booléenne", {"h": True}),
         ("largeur infinie", {"b": float("inf")}), ("clé inconnue", {"largeur": 30}), ("aucune section", {"sections": []}),
         ("moment négatif", {"sections": [{"M_inf": -10}]}), ("V négatif", {"sections": [{"V": -1}]}),
         ("Ø14 (non proposé)", {"sections": [{"inf": [{"n": 2, "d": 14}]}]}), ("aucun lit", {"sections": [{"inf": []}]}),
         ("cinq lits", {"sections": [{"inf": [{"n": 2, "d": 16}] * 5}]}), ("zéro barre", {"sections": [{"sup": [{"n": 0, "d": 16}]}]}),
         ("2,5 barres", {"sections": [{"sup": [{"n": 2.5, "d": 16}]}]}), ("étrier Ø14", {"sections": [{"etriers": [{"type": "etrier", "d": 14}]}]}),
         ("type « cadre »", {"sections": [{"etriers": [{"type": "cadre", "d": 8}]}]}), ("aucun étrier", {"sections": [{"etriers": []}]}),
         ("pas nul", {"sections": [{"pas": 0}]}), ("y_G nul", {"sections": [{"yG_inf": 0}]}),
         ("clé de section inconnue", {"sections": [{"Minf": 10}]}), ("clé de lit inconnue", {"sections": [{"inf": [{"n": 2, "o": 16}]}]}))
refusees = []
for nom, champ in REFUS:
    try:
        M.verifier(dict(M.nouvelle_poutre(), **champ))
        refusees.append(f"{nom} : accepté")
    except ValueError:
        pass
    except Exception as e:  # noqa: BLE001 — une autre exception n'est pas un refus : c'est une panne
        refusees.append(f"{nom} : {type(e).__name__} {e}")
chk(f"{len(REFUS)} saisies hors du domaine de l'écran lèvent ValueError (jamais de substitution silencieuse)",
    not refusees, refusees)
for nom, appel in (("face inconnue", lambda: M.candidats_armatures(M.nouvelle_poutre(), "A", "milieu")),
                   ("section inconnue", lambda: M.candidats_armatures(M.nouvelle_poutre(), "Z", "inf"))):
    try:
        appel()
        chk(f"candidats_armatures : {nom} → ValueError", False)
    except ValueError:
        chk(f"candidats_armatures : {nom} → ValueError", True)
r_e0 = M.verifier(dict(cas("V1 du site"), enrobage=0.0))
r_e3 = M.verifier(dict(cas("V1 du site"), enrobage=3.0))
chk("enrobage nul : avertissement « enrobage_nul » et calcul à 3,0 cm (comme le module) ; aucun à 3,0 cm",
    [a["code"] for a in r_e0["avertissements"]] == ["enrobage_nul"] and not r_e3["avertissements"]
    and r_e0["sections"][0]["grandeurs"]["enrobage_calcul"] == 3.0
    and r_e0["sections"][0]["grandeurs"]["h_min"] == r_e3["sections"][0]["grandeurs"]["h_min"])
# « formule = valeurs = résultat » : chaque résultat se retrouve à partir des seuls termes que le moteur donne
FORMULES = {
    "hu_min": lambda t: math.sqrt(t["M"] * 1e6 / (t["alpha_b"] * t["b"] * t["mu"])) / 10,     # b en mm → cm
    "h_min": lambda t: t["hu_min"] + t["yG"],
    "As_req": lambda t: t["M"] * 1e6 / (t["fyd"] * t["k"] * t["d"] * 10),                     # d en cm → mm²
    "As_min_ec": lambda t: t["k"] * t["fctm"] / t["fyk"] * t["b"] * t["h"],
    "As_min_plancher": lambda t: t["k"] * t["b"] * t["h"],
    "As_min_opposee": lambda t: t["k"] * t["As_req_opp"],
    "As_min": lambda t: max(t["As_min_ec"], t["As_min_plancher"], t["As_min_opposee"]),
    "besoin": lambda t: max(t["As_req"], t["As_min"]),
    "As_max": lambda t: t["k"] * t["b"] * t["h"],
    "tau": lambda t: t["V"] * 1e3 / (t["k"] * t["b"] * t["h"]),
    "tau_lim": lambda t: t["k"] * t["fck_cube"] / t["gamma"],
    "s_th": lambda t: t["Ast"] * t["fyd"] * t["d"] / (t["V"] * 1e3),                           # d en cm → cm
    "s_max": lambda t: min(t["k"] * t["d"], t["plafond"]),
    "s_lim": lambda t: min(t["s_th"], t["s_max"]),
    "d": lambda t: t["h"] - t["yG"],
}


def axe_attendu(f):
    """L'axe de calcul d'un lit recalculé ICI, sans beton/position.py : Σ termes (la position réelle) + jeu, arrondi au
    pas SUPÉRIEUR (le quotient arrondi à 1e-6 : 6,0 / 0,5 = 12,000000000000002 n'est pas 12,5)."""
    det = f["detail"]
    brut = sum(x["valeur"] for x in f["termes"]) + det["jeu"]
    return math.ceil(round(brut / det["pas"], 6)) * det["pas"] if det["pas"] else brut
VALEUR_LIMITE = {"hauteur": ("h_min", None), "inf": ("besoin", None), "sup": ("besoin", None), "tau": ("tau", "tau_lim"),
                 "pas": (None, "s_lim")}
fautes, n_formules = [], 0
for (desc, p), res in zip(CAS, tous):
    for s in res["sections"]:
        for v in s["verifications"]:
            resultats = {}
            for f in v["formules"]:
                n_formules += 1
                t = {x["symbole"]: x["valeur"] for x in f["termes"]}
                resultats[f["cle"]] = f["resultat"]
                attendu = axe_attendu(f) if f["cle"] == "e" else FORMULES[f["cle"]](t)
                if not proche(attendu, f["resultat"]):
                    fautes.append(f"{p['nom']}/{s['nom']}/{f['cle']} : {attendu!r} ≠ {f['resultat']!r}")
                if "resultat_tronque" in f and f["resultat_tronque"] != math.floor(f["resultat"] * 10) / 10:
                    fautes.append(f"{p['nom']}/{s['nom']}/{f['cle']} : tronqué {f['resultat_tronque']!r}")
            cv, cl = VALEUR_LIMITE[v["cle"]]
            if (cv and v["valeur"] != resultats[cv]) or (cl and v["limite"] != resultats[cl]) or v["taux"] != v["valeur"] / v["limite"]:
                fautes.append(f"{p['nom']}/{s['nom']}/{v['cle']} : valeur, limite et taux ≠ formules")
chk(f"« formule = valeurs = résultat » : les {n_formules} formules se recalculent à partir de leurs seuls termes, "
    "et valeur / limite = taux", not fautes and n_formules > 1000, fautes[:4])

doc = lire("docs", "beton", "POUTRE_MOTEUR.md")
cles = sorted(tous[1]["sections"][0]["grandeurs"])
sans_doc = [k for k in cles if f"`{k}`" not in doc or k not in M.__doc__]
chk(f"les {len(cles)} grandeurs sont nommées dans la docstring du moteur ET dans docs/beton/POUTRE_MOTEUR.md",
    not sans_doc, sans_doc)

# ------------------------------------------------------------------ 7. pureté
print("\n=== 7. Pureté : le moteur se charge et calcule SANS streamlit, avec la seule bibliothèque standard ===")
def _importations(sous_dossier):
    """(fichier, module importé) pour chaque importation absolue des sources de beton/<sous_dossier>."""
    out = []
    for dossier, _, fichiers in os.walk(os.path.join(RACINE, "beton", sous_dossier)):
        for f in fichiers:
            if f.endswith(".py"):
                arbre = ast.parse(lire(os.path.relpath(os.path.join(dossier, f), RACINE)))
                for n in ast.walk(arbre):
                    noms = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                        [n.module] if isinstance(n, ast.ImportFrom) and n.level == 0 else []
                    out += [(os.path.relpath(os.path.join(dossier, f), RACINE), x.split(".")[0]) for x in noms]
    return out


# le moteur POUTRE : la seule bibliothèque standard (le paquet beton/ porte aussi d'autres moteurs du site, dont
# beton/maturite qui emploie numpy, permis sur le site : la règle propre au moteur poutre ne s'étend pas à eux)
non_std = [f"{f}: {x}" for f, x in _importations("poutre") if x not in sys.stdlib_module_names | {"beton"}]
chk("aucun fichier de beton/poutre/ n'importe autre chose que la bibliothèque standard (lecture des sources)", not non_std, non_std)
# tout beton/ : jamais une bibliothèque absente du navigateur (règle du site, docs/site/MODULES_SITE.md §1)
REFUSEES = {"streamlit", "pandas", "matplotlib", "scipy", "reportlab", "PIL", "fitz", "requests"}
refusees = [f"{f}: {x}" for f, x in _importations("") if x in REFUSEES]
chk("aucun fichier de beton/ n'importe une bibliothèque absente du navigateur (streamlit, pandas, matplotlib…)",
    not refusees, refusees)

SOUS_PROCESSUS = r'''
import json, sys
avant = set(sys.modules)
INTERDITS = ("streamlit", "pandas", "reportlab", "numpy", "matplotlib", "scipy", "pymupdf", "fitz")
class Refus:
    """Refuse tout chargement des bibliothèques interdites."""
    def find_spec(self, nom, chemin=None, cible=None):
        if nom.split(".")[0] in INTERDITS:
            raise ImportError("chargement refusé : " + nom)
        return None
sys.meta_path.insert(0, Refus())
try:
    import streamlit  # noqa: F401
    refus = False
except ImportError:
    refus = True
sys.path.insert(0, sys.argv[1])
from beton.poutre import moteur as M
poutres = json.loads(sys.stdin.read())
sortie = {"refus": refus, "version": list(sys.version_info[:2]), "res": [M.verifier(p) for p in poutres],
          "cands": M.candidats_armatures(poutres[1], "A", "inf")}
charges = {m.split(".")[0] for m in set(sys.modules) - avant}
sortie["tiers"] = sorted(charges - set(sys.stdlib_module_names) - {"beton"})
sortie["interdits"] = sorted(m for m in sys.modules if m.split(".")[0] in INTERDITS)
print(json.dumps(sortie))
'''
poutres = [p for _, p in CAS]
attendu = {"res": json.loads(json.dumps(tous)), "cands": json.loads(json.dumps(M.candidats_armatures(poutres[1], "A", "inf")))}
interpretes = [sys.executable] + [x for x in (shutil.which("python3.13"), "/usr/bin/python3.13")
                                  if x and os.path.exists(x) and os.path.realpath(x) != os.path.realpath(sys.executable)][:1]
for exe in interpretes:
    pr = subprocess.run([exe, "-I", "-c", SOUS_PROCESSUS, RACINE], input=json.dumps(poutres), capture_output=True, text=True,
                        check=False)
    if pr.returncode != 0:
        chk(f"{exe} : le moteur se charge et calcule sans streamlit", False, pr.stderr.strip().splitlines()[-3:])
        continue
    out = json.loads(pr.stdout)
    v = ".".join(map(str, out["version"]))
    chk(f"Python {v} : streamlit, pandas, reportlab, numpy… REFUSÉS par sys.meta_path, et le moteur calcule quand même "
        f"({len(out['res'])} poutres, le sélecteur)", out["refus"] and not out["interdits"], (out["refus"], out["interdits"]))
    chk(f"Python {v} : le moteur n'a chargé que la bibliothèque standard", not out["tiers"], out["tiers"])
    diff = ecarts_json({"res": out["res"], "cands": out["cands"]}, attendu)
    chk(f"Python {v} : résultats identiques à ceux de ce processus", not diff, diff[:3])
if len(interpretes) == 1:
    print("     (python3.13 absent : le calcul sous la version de Pyodide n'est pas rejoué sur cette machine)")

print("\n=== 8. Hauteur sans plafond (09/11/2026 : un voile de 3 m et plus se calcule comme une poutre) ===")
# L'écran Streamlit plafonnait « Haut. (cm) » à 300, puis ne l'a plus fait (09/11/2026) ; il est retiré : reste le moteur du site.
p4 = M.verifier(E.normaliser(poutre("VOILE", [sec("A", 900, 0, 600, ((2, 16),))], b=25, h=400)))
chk("le moteur du site calcule une poutre de 4 m (h = 400 cm)", p4["sections"][0]["geometrie"] is not None)
p5 = M.verifier(E.normaliser(poutre("LARGE", [sec("A", 900, 0, 600, ((2, 16),))], b=250, h=60)))
chk("le moteur du site calcule une poutre de 2,50 m de large (b = 250 cm)", p5["sections"][0]["geometrie"] is not None)

# ------------------------------------------------------------------ 9. le taux d'armature simplifié (option)
print("\n=== 9. Taux d'armature simplifié : beton/poutre/taux.py, l'option de l'écran Streamlit — gelé ===")
# L'option « Taux d'armature » du module (_taux_armature_section, _section_poids_vol, _beam_totals) était rejouée sur chaque
# cas, avec trois jeux de réglages et des longueurs de section (certaines absentes) ; les cadres posés aux MÊMES barres dans
# les deux écrans : toute la largeur, ou — dès 4 barres au lit 1 inférieur — un second cadre intérieur (barres 2 à n − 1) ;
# une épingle sur la barre du milieu. Le module retiré, ce que le moteur en donnait est gelé, cas par cas. Les contrôles À
# LA MAIN sont dans tests/test_poutre_taux.py.
REGLAGES_TA = ({}, {"majoration": 0.0, "retour": 8.0, "arrondi": 1}, {"majoration": 12.5, "retour": 15.0, "arrondi": 10})
ecarts_ta, n_sec_ta, n_poutres_ta, n_int_ta, n_peau_ta = [], 0, 0, 0, 0
for k, (desc, p0) in enumerate(CAS):
    regl = REGLAGES_TA[k % len(REGLAGES_TA)]
    p = copy.deepcopy(p0)
    for s in p["sections"]:
        n1, fermes = s["inf"][0]["n"], 0
        for e in s["etriers"]:
            e.pop("de", None)
            e.pop("a", None)
            if e["type"] == "etrier":
                fermes += 1
                if fermes == 2 and n1 >= 4:      # le second cadre : intérieur
                    e["de"], e["a"] = 2, n1 - 1
                    n_int_ta += 1
    longueurs = [round(1.5 + 0.75 * ((k + i) % 5), 2) if (k + i) % 4 else None for i in range(len(p["sections"]))]
    for s, lg in zip(p["sections"], longueurs):
        if lg:
            s["longueur"] = lg
    p["taux"] = dict(regl, actif=True)
    res = M.verifier(p)["taux_armature"]
    n_sec_ta += len(res["sections"])
    n_peau_ta += sum(any(x["famille"] == "laterales" for x in sec["lignes"]) for sec in res["sections"])
    n_poutres_ta += res["poutre"] is not None
    if not GEL.tenir(f"taux · cas {k + 1:02d} · {desc}", {"poutre": p, "taux": res}):
        ecarts_ta.append(desc)
chk(f"taux d'armature : {n_sec_ta} sections ({n_int_ta} avec un cadre intérieur, {n_peau_ta} avec des armatures de peau) et "
    f"{n_poutres_ta} poutres, trois jeux de réglages — masse majorée, volume, taux arrondi et totaux de la poutre : ceux du "
    "jour du retrait, où ils étaient ceux du module à 1e-9 près",
    not ecarts_ta and n_sec_ta >= 40 and n_poutres_ta >= 20 and n_int_ta >= 3 and n_peau_ta >= 5,
    (ecarts_ta[:3], n_sec_ta, n_poutres_ta, n_int_ta, n_peau_ta))
chk("option éteinte : la clé « taux_armature » est absente du moteur", "taux_armature" not in M.verifier(cas("V1 du site")))

# ------------------------------------------------------------------ la parité gelée : le bilan
print("\n=== La parité gelée : le bilan ===")
conclure(chk, GEL, 150)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
