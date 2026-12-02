# -*- coding: utf-8 -*-
"""Le CISAILLEMENT LE LONG D'UNE SURFACE DE REPRISE — EN 1992-1-1:2004 §6.2.5 : la part des armatures qui traversent
l'interface (joint de reprise de bétonnage, béton coulé contre un béton durci). La seule source du dépôt pour ce calcul
(relevé du 01/12/2026 : aucun module ne le faisait — ni la prédalle, ni la dalle).

    v_Rdi = c · f_ctd + μ · σ_n + ρ · f_yd · (μ · sin α + cos α) ≤ 0,5 · ν · f_cd          (6.25)

Ce fichier rend la PART D'UNE BARRE : A_s · f_yd · (μ · sin α + cos α) (kN), pour la surface choisie (μ, §6.2.5(2)) et
l'angle α entre la barre et le plan du joint (45° ≤ α ≤ 90°, §6.2.5(1), figure 6.9). Il ne vérifie PAS le joint : la
cohésion c · f_ctd, le frottement μ · σ_n, la borne 0,5 · ν · f_cd et l'aire A_i du joint en font partie — l'écran le
rappelle. (Les valeurs de c ne sont pas écrites ici : la part de la barre n'en dépend pas.)

μ (§6.2.5(2)) : très lisse 0,5 ; lisse 0,6 ; rugueuse 0,7 ; à clés 0,9 — recoupé par la table 8.2 de l'EN 1992-1-1:2023
(μ_v identiques, relevé du 01/12/2026 dans eurocodepy 2027.0.13) ; le texte de 2004 n'est pas dans le dépôt.
Bibliothèque standard seule.
"""
import math
from typing import Dict

SOURCE = "EN 1992-1-1:2004 §6.2.5, éq. (6.25) — μ selon la surface, §6.2.5(2) ; 45° ≤ α ≤ 90°, §6.2.5(1) et figure 6.9"
# (clé, libellé, μ, ce qui caractérise la surface — §6.2.5(2), en abrégé)
SURFACES = {
    "tres_lisse": ("très lisse", 0.5, "coulée contre un coffrage en acier, en plastique ou en bois spécialement préparé"),
    "lisse": ("lisse", 0.6, "coffrage glissant ou extrudé, ou surface libre laissée sans traitement après vibration"),
    "rugueuse": ("rugueuse", 0.7, "rugosité d'au moins 3 mm à environ 40 mm d'intervalle (striée, granulats dégagés…)"),
    "indentee": ("à clés", 0.9, "surface à clés (indentée) conforme à la figure 6.10"),
}
# AUCUNE surface par défaut (relecture du 02/12/2026) : une capacité seulement pour un cas DÉFINI — la surface d'un joint
# se choisit, dans l'ordre ci-dessus (très lisse d'abord) ; une surface supposée donnerait une valeur qu'on n'a pas choisie
SURFACE_DEFAUT = None
ALPHA_MIN, ALPHA_MAX = 45.0, 90.0       # degrés
# 90° proposé en premier : pour μ < 1, μ · sin α + cos α est le plus petit à 90° (la proposition la moins favorable)
ALPHA_DEFAUT = 90.0


def mu(surface: str) -> float:
    if surface not in SURFACES:
        raise ValueError(f"surface inconnue : {surface!r} ({', '.join(SURFACES)})")
    return SURFACES[surface][1]


def facteur(surface: str, alpha_deg: float) -> float:
    """μ · sin α + cos α (sans dimension)."""
    if not ALPHA_MIN <= alpha_deg <= ALPHA_MAX:
        raise ValueError(f"α = {alpha_deg:g}° : hors de 45° à 90° (§6.2.5(1))")
    a = math.radians(alpha_deg)
    return mu(surface) * math.sin(a) + math.cos(a)


def part_barre(As_mm2: float, fyd_MPa: float, surface: str, alpha_deg: float) -> Dict:
    """La part d'une barre de section ``As_mm2`` (mm²) au cisaillement de l'interface : A_s · f_yd · (μ · sin α +
    cos α), en kN — et ses termes. La barre doit être ancrée de part et d'autre du joint (elle développe f_yd)."""
    m = mu(surface)
    k = facteur(surface, alpha_deg)
    return {"surface": surface, "mu": m, "alpha": float(alpha_deg), "facteur": k, "As": As_mm2, "fyd": fyd_MPa,
            "V": As_mm2 * fyd_MPa * k / 1000.0}
