# -*- coding: utf-8 -*-
"""LES FICHES DES PLAQUES RECTANGULAIRES sous charge uniforme (docs/site/BIBLIOTHEQUE_AUTRES.md § 9.3) — bibliothèque
standard seule.

Une fiche par PRÉRÉGLAGE de bords de l'écran (quatre appuis, quatre encastrements, deux appuis + deux encastrements, trois
appuis + un bord libre, deux encastrements adjacents) : sa méthode (série de Navier, de Lévy, superposition de
Timoshenko) et sa référence, ses points de lecture, et une TABLE DE COEFFICIENTS α et β en fonction du rapport des
côtés b/a, calculée par le moteur des plaques (rdm/plaques.py) — les mêmes séries que le calculateur :

    w = α·q·L⁴/D,   M = β·q·L²,   L = min(a ; b) (le petit côté),   D = E·t³/(12·(1 − ν²)),   ν = 0,3 pour la table.

Les valeurs publiées (Timoshenko & Woinowsky-Krieger, tableaux 8, 29, 35, § 46) sont comparées dans
tests/test_rdm_plaques.py ; tests/test_rdm_formulaire.py compare cette table au calculateur (``plaques.calculer``).
"""
import math
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from acier.ecriture import repete  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)
from rdm import plaques as PL

NU_TABLE = 0.3
RAPPORTS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)           # b/a, a selon x
DOMAINE = (0.1, 10.0)                                   # a/b accepté par le moteur (plaques.calculer)
COTES_NOMS = {"x0": ("gauche", "x = 0"), "xa": ("droit", "x = a"), "y0": ("bas", "y = 0"), "yb": ("haut", "y = b")}

# (code des bords gauche, droit, bas, haut ; titre ; méthode ; référence ; ce que la table donne ; le point de lecture)
PRESETS = {
    "AAAA": {"titre": "Quatre bords simplement appuyés", "court": "4 appuis", "methode": "navier",
             "reference": "Timoshenko & Woinowsky-Krieger, § 28 (Navier) et § 30 (Lévy), tableau 8",
             "lecture": "Flèche, M_x et M_y maximaux au CENTRE (x = a/2, y = b/2), par symétrie ; M_xy maximal aux quatre COINS.",
             "colonnes": ("alpha", "bx", "by", "bxy"), "coin": (0.0, 0.0)},
    "EEEE": {"titre": "Quatre bords encastrés", "court": "4 encastrés", "methode": "superposition",
             "reference": "Timoshenko & Woinowsky-Krieger, § 44, tableau 35 ; valeurs modernes : Taylor & Govindjee (2004)",
             "lecture": "Flèche et moments de travée au CENTRE ; moments d'encastrement au MILIEU de chaque bord (les plus forts).",
             "colonnes": ("alpha", "bx", "by", "bx0", "by0")},
    "AAEE": {"titre": "Deux bords opposés appuyés (x = 0, x = a), deux encastrés (y = 0, y = b)", "court": "2 appuis + 2 encastrés",
             "methode": "levy", "reference": "Timoshenko & Woinowsky-Krieger, § 41 (Lévy), tableau 29",
             "lecture": "Flèche et moments de travée au CENTRE ; moment d'encastrement au MILIEU des bords y = 0 et y = b.",
             "colonnes": ("alpha", "bx", "by", "by0")},
    "AAAL": {"titre": "Trois bords appuyés, le bord y = b libre", "court": "3 appuis + 1 libre", "methode": "levy",
             "reference": "Timoshenko & Woinowsky-Krieger, § 46 (Lévy, un bord libre)",
             "lecture": "Le maximum n'est PAS au centre : flèche et moment M_x maximaux au MILIEU DU BORD LIBRE (x = a/2, y = b) ; "
                        "M_xy maximal aux COINS du bord appuyé (x = 0 et x = a, y = 0).",
             "colonnes": ("alpha", "bx_lib", "alpha_c", "bx", "by", "bxy"), "coin": (0.0, 0.0)},
    "EAEA": {"titre": "Deux bords adjacents encastrés (x = 0, y = 0), les deux autres appuyés", "court": "2 encastrés adjacents",
             "methode": "superposition", "reference": "Timoshenko & Woinowsky-Krieger, §§ 42-45 (superposition) ; pas de tableau publié cité",
             "lecture": "Le maximum n'est PAS au centre : il glisse vers le coin appuyé (x = a, y = b), où M_xy est maximal ; sa position est donnée "
                        "par rapport.",
             "colonnes": ("alpha", "pos", "bx0", "by0", "bxy"), "coin": (1.0, 1.0)},
}
CODES = tuple(PRESETS)
FICHE_DEFAUT = "AAAA"
NOMS_COLONNES = {"alpha": ("α", "flèche maximale"), "alpha_c": ("α_c", "flèche au centre"), "bx": ("β_x", "M_x au centre"),
                 "by": ("β_y", "M_y au centre"), "bx0": ("β_x,bord", "M_x d'encastrement, bord x = 0"),
                 "by0": ("β_y,bord", "M_y d'encastrement, bord y = 0"), "bx_lib": ("β_x,lib", "M_x au milieu du bord libre"),
                 "bxy": ("β_xy", "M_xy au coin de deux bords appuyés"),
                 "pos": ("x/a ; y/b", "position de la flèche maximale")}
METHODES = {
    "navier": ("Double série de Navier (§ 28)",
               ("w(x, y) = 16·q/(π⁶·D) · Σ_m Σ_n sin(m·π·x/a)·sin(n·π·y/b) / (m·n·(m²/a² + n²/b²)²), m, n = 1, 3, 5, …",
                "M_x = −D·(∂²w/∂x² + ν·∂²w/∂y²) ; M_y = −D·(∂²w/∂y² + ν·∂²w/∂x²)",
                "Elle est calculée en plus de la série de Lévy (ci-dessous) ; l'écart entre les deux s'affiche.")),
    "levy": ("Série simple de Lévy (§§ 30, 41-48)",
             ("w = Σ_m [p_m + Y_m(y)]·sin(m·π·x/a), m = 1, 3, 5, … ; p_m = 4·q·a⁴/(π⁵·m⁵·D) : la bande x = 0…a sous q",
              "Y_m(y) = C₁·e^(−α·y) + C₂·α·y·e^(−α·y) + C₃·e^(−α·(b − y)) + C₄·α·(b − y)·e^(−α·(b − y)), α = m·π/a",
              "Les quatre constantes viennent des deux bords y = 0 et y = b : appui (w = 0, M_y = 0), encastrement (w = 0, ∂w/∂y = 0), "
              "bord libre (M_y = 0, effort tranchant de Kirchhoff V_y = 0) — un système 4 × 4 exact par harmonique (30 harmoniques).")),
    "superposition": ("Superposition de Timoshenko (§§ 42-45)",
                      ("w = w_appuyée(q) + Σ_bords encastrés Σ_m E_m·w_m : la plaque appuyée sous q, plus des moments répartis "
                       "M(s) = Σ_m E_m·sin(m·π·s/ℓ) le long de chaque bord encastré",
                       "Les coefficients E_m annulent la rotation de chaque bord encastré : un système linéaire (36 termes par bord).",
                       "Les séries de la plaque appuyée sont celles de Lévy ; le calcul est refait avec la moitié des termes, et l'écart s'affiche.")),
}


def code_bords(bords: Dict[str, str]) -> str:
    return "".join(bords[c] for c in PL.COTES)


def bords_de(code: str) -> Dict[str, str]:
    return dict(zip(PL.COTES, code))


def _max_bord(S, a: float, b: float, cote: str, comp: str) -> Tuple[float, float]:
    """(moment le plus fort en valeur absolue le long du bord ``cote``, abscisse le long du bord) — unités q = 1."""
    long_x = cote in ("y0", "yb")
    Lb = a if long_x else b
    fixe = {"x0": 0.0, "xa": a, "y0": 0.0, "yb": b}[cote]
    pt = (lambda s: (s, fixe)) if long_x else (lambda s: (fixe, s))
    # (lot DH, 16/12/2026) la recherche SÛRE du moteur (rdm/plaques._maximum_ligne : la grille du bord, chaque maximum
    #  local qui peut gagner affiné, bouts compris, jamais moins que la grille) — borne mesurée : tests/test_rdm_formulaire.py
    s, _ = PL._maximum_ligne(lambda u: abs(S.champ(*pt(u))[comp]), Lb)
    return S.champ(*pt(s))[comp], s


@lru_cache(maxsize=64)
def ligne(code: str, rapport: float, nu: float = NU_TABLE) -> Dict:
    """Les coefficients d'UNE plaque a = 1, b = ``rapport`` (q = D = 1) : α, β et les points de lecture de la fiche
    ``code``. Normalisation : L = min(a ; b) — α = w/L⁴, β = M/L² (unités q = D = 1)."""
    a, b = 1.0, float(rapport)
    if not DOMAINE[0] <= a / b <= DOMAINE[1]:
        raise PL.ErreurDonnees("rapport des côtés hors du domaine (0,1 ≤ a/b ≤ 10)")
    S = PL._resoudre_plaque(a, b, bords_de(code), nu)
    L = min(a, b)
    c = S.champ(a / 2, b / 2)
    out = {"rapport": b, "L": L, "alpha_c": c["w"] / L ** 4, "bx": c["Mx"] / L ** 2, "by": c["My"] / L ** 2,
           "x_w": a / 2, "y_w": b / 2}
    out["alpha"] = out["alpha_c"]
    if code == "AAAL":
        bl = S.champ(a / 2, b)
        out.update(alpha=bl["w"] / L ** 4, bx_lib=bl["Mx"] / L ** 2, x_w=a / 2, y_w=b)
    elif code == "EAEA":
        n = 6
        grille = [[S.champ(a * i / n, b * j / n)["w"] for i in range(n + 1)] for j in range(n + 1)]
        w, x, y = PL._maximum(lambda u, v: S.champ(u, v)["w"], a, b, grille)
        out.update(alpha=w / L ** 4, x_w=x, y_w=y)
    if "bx0" in PRESETS[code]["colonnes"] or "by0" in PRESETS[code]["colonnes"]:
        for cote, comp, cle in (("x0", "Mx", "bx0"), ("y0", "My", "by0")):
            if code[PL.COTES.index(cote)] == "E":
                if code == "EAEA":
                    m, s = _max_bord(S, a, b, cote, comp)
                else:
                    m, s = S.champ(*((0.0, b / 2) if cote == "x0" else (a / 2, 0.0)))[comp], (b / 2 if cote == "x0" else a / 2)
                out[cle] = m / L ** 2
                out[cle + "_s"] = s
    if "coin" in PRESETS[code]:
        fx, fy = PRESETS[code]["coin"]
        out["bxy"] = abs(S.champ(fx * a, fy * b)["Mxy"]) / L ** 2
    return out


def table(code: str, rapports: Sequence[float] = RAPPORTS, nu: float = NU_TABLE) -> List[Dict]:
    """La table des coefficients d'un préréglage, rapport par rapport (b/a, a selon x)."""
    if code not in PRESETS:
        raise PL.ErreurDonnees(f"préréglage inconnu : {repete(code)}")
    return [ligne(code, float(r), nu) for r in rapports]


# les refus du moteur, et les limites qu'il signale (les mêmes mots que rdm/plaques.calculer)
LIMITES = (
    "Plaque mince : t ≤ L/10 environ — au-delà, l'écran signale une plaque épaisse (la déformation d'effort tranchant est négligée).",
    "Petites flèches : w ≤ t/2 environ — au-delà, l'effet de membrane raidit la plaque et la flèche affichée est majorée ; l'écran le signale.",
    "Rapport des côtés : 0,1 ≤ a/b ≤ 10 — au-delà, la plaque porte dans un seul sens : c'est une poutre (une bande).",
    "Charge uniforme sur toute la plaque ; coins maintenus sur les bords appuyés (une plaque appuyée tend à se soulever aux coins).",
)
NON_CALCULABLES = ("Un bord libre dont les deux bords voisins ne sont pas tous deux simplement appuyés (console, coin libre, trois bords "
                   "encastrés et un libre…) : pas de solution de Lévy, et la superposition ne sait pas écrire un bord libre — "
                   "le calculateur REFUSE ces cas et n'affiche aucune valeur approchée (un calcul aux éléments finis ou un tableau "
                   "spécialisé est nécessaire).")
