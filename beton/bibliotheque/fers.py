# -*- coding: utf-8 -*-
"""Les FERS À BÉTON de la rubrique « Résistance des barres » de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3,
révision du 01/12/2026) : ce qu'une barre d'armature reprend, avec l'hypothèse qui le permet.

- La NUANCE belge : BE 500 S (NBN A 24-302), barre à verrous soudable, acier à HAUTE ductilité (memento technique
  Qualiroutes 4.24, SPW, décembre 2020, p. 4 : BE 500 S, BE 500 TS, BE 500 RS, BE 500 ES ; DE 500 BS est à basse
  ductilité). Ses valeurs publiées (Riva Acier, « Aciers pour béton armé soudables en barres à verrous », édition
  04/2021, p. 2 à 4) : R_e,réel = 500 MPa (caractéristique et minimale), R_m,réel = 550 MPa, R_m/R_e ≥ 1,08
  (caractéristique ; 1,05 minimale), A_gt ≥ 5,0 %, diamètres 8, 10, 12, 14, 16, 20, 25, 28, 32 et 40 mm. Pour le calcul :
  f_yk = 500 MPa, B500 de classe de ductilité B de l'EN 1992-1-1 (annexe C : k ≥ 1,08, ε_uk ≥ 5 %, ``aciers.DUCTILITE``).
  B400 : la nuance des modules béton du site (``aciers.NUANCES``) ; sa désignation belge n'est pas sourcée.
- La TRACTION : N_Rd = A_s · f_yd, f_yd = f_yk / γ_s, γ_s = 1,15 (EN 1992-1-1 tableau 2.1N, ``ec2.GAMMA_S``) — la
  résistance de calcul à l'ELU ; N_ser = A_s · f_yk / 1,5 — la méthode du BUREAU (« coefficient acier ELS » des modules
  béton, ``beton/donnees/consultation.GAMMA_S_BUREAU``, sur des efforts de service). Aucune conversion de l'une à l'autre.
  A_s = π · Ø²/4 (``beton/armatures/tableau.aire``).
- L'ANCRAGE (l'hypothèse) : la barre développe N_Rd si elle est ancrée sur l_bd de part et d'autre de la section
  considérée — l_bd par le moteur des ancrages (``beton/bibliotheque/ancrages.calculer`` : barre droite tendue, σ_sd =
  f_yd, conditions d'adhérence choisies), pour la classe de béton choisie.
- Le CISAILLEMENT, selon le montage — AUCUN par défaut : sans cas, à définir ; « joint de reprise » (EN 1992-1-1
  §6.2.5, la part de la barre : ``beton/bibliotheque/interface.part_barre``), une valeur seulement quand la surface est
  CHOISIE (aucune n'est supposée ; α = 90° proposé) ; « goujon » (effet de goujon) : aucune méthode dans les normes
  applicables en Belgique que ce site puisse citer — méthode à définir, aucune valeur.
Bibliothèque standard seule.
"""
import math
from typing import Dict, Optional

from beton.armatures import tableau as T
from beton.bibliotheque import aciers as SA
from beton.bibliotheque import ancrages as AN
from beton.bibliotheque import interface as IF
from beton.donnees import consultation as K
from beton.donnees import ec2 as EC

RIVA = "Riva Acier, « Aciers pour béton armé soudables en barres à verrous », édition 04/2021"
QUALIROUTES = "SPW, memento technique Qualiroutes 4.24 « Armatures pour béton armé », décembre 2020"
# (clé, nom, f_yk, norme, ce que la nuance est pour l'EN 1992-1-1, sources)
NUANCES = {
    "BE500S": {"nom": "BE 500 S", "fyk": 500, "norme": "NBN A 24-302", "classe": "B",
               "ec2": "B500 classe B (haute ductilité)",
               "produit": "barre à verrous soudable, haute ductilité",
               "sources": (f"{RIVA}, p. 2 et 3 : R_e,réel 500 MPa, R_m,réel 550 MPa, R_m/R_e ≥ 1,08 (caractéristique), A_gt ≥ 5,0 % ; "
                           f"{QUALIROUTES}, p. 4 : BE 500 S = acier à haute ductilité, profil « 2 ou 4 chants »",)},
    "B400": {"nom": "B400", "fyk": 400, "norme": "EN 1992-1-1 (annexe C)", "classe": None,
             "ec2": "B400 (la nuance des modules béton du site)",
             "produit": "nuance B400 — désignation belge non sourcée (À confirmer)",
             "sources": ("EN 1992-1-1:2004 §3.2.2 et annexe C — beton/bibliotheque/aciers.py",)},
}
NUANCE_DEFAUT = "BE500S"
# ce que Riva publie pour BE 500 S (p. 2 à 4) — gardé pour le contrôle et la fiche
RIVA_BE500S = {"Re": 500.0, "Rm": 550.0, "k_carac": 1.08, "k_min": 1.05, "Agt": 5.0, "A5d_min": 14.0, "A10d_min": 10.0,
               "diametres": (8, 10, 12, 14, 16, 20, 25, 28, 32, 40)}
DIAMETRES = T.DIAMETRES                 # 6 à 40 mm : le tableau des armatures du bureau
DIAMETRE_DEFAUT = 16
GAMMA_S = EC.GAMMA_S                    # 1,15 — ELU
GAMMA_S_BUREAU = K.GAMMA_S_BUREAU       # 1,5 — « coefficient acier ELS » de la méthode du bureau
BETON_DEFAUT = AN.DEFAUTS["classe"]     # la classe de l'ancrage par défaut : celle du moteur des ancrages
CLASSES_BETON = AN.CLASSES

# le cisaillement selon le montage
CAS = {"a_definir": "À définir selon le montage", "joint": "Joint de reprise (EN 1992-1-1 §6.2.5, éq. 6.25)",
       "goujon": "Goujon (effet de goujon)"}
CAS_DEFAUT = "a_definir"
GOUJON = ("Effet de goujon : aucune méthode dans les normes applicables en Belgique que ce site puisse citer (EN 1992-1-1 "
          "n'en donne pas pour une barre isolée) — méthode à définir, À confirmer ; aucune valeur")


def nuance(cle: str) -> Dict:
    if cle not in NUANCES:
        raise ValueError(f"nuance inconnue : {cle!r} ({', '.join(NUANCES)})")
    return NUANCES[cle]


def traction(d: float, cle_nuance: str) -> Dict:
    """La barre Ø ``d`` (mm) de la nuance ``cle_nuance`` en traction : A_s, f_yk, f_yd, N_Rd (ELU) et N_ser (méthode
    du bureau), kN."""
    n = nuance(cle_nuance)
    As = T.aire(d)
    fyk = float(n["fyk"])
    fyd = fyk / GAMMA_S
    return {"d": float(d), "As": As, "fyk": fyk, "fyd": fyd, "gamma_s": GAMMA_S, "N_Rd": As * fyd / 1000.0,
            "gamma_s_bureau": GAMMA_S_BUREAU, "f_bureau": fyk / GAMMA_S_BUREAU, "N_ser": As * fyk / GAMMA_S_BUREAU / 1000.0,
            "dans_gamme_riva": (cle_nuance == "BE500S" and int(d) in RIVA_BE500S["diametres"])}


def ancrage(d: float, cle_nuance: str, classe_beton: str, conditions: str = "bonnes") -> Dict:
    """La longueur d'ancrage l_bd qui permet à la barre de développer f_yd (barre droite tendue, σ_sd = f_yd) — le
    moteur des ancrages, pour cette classe de béton et ces conditions d'adhérence. mm ; « retenue » au cm supérieur."""
    res = AN.calculer({"phi": d, "classe": classe_beton, "fyk": nuance(cle_nuance)["fyk"], "conditions": conditions})
    return {"lbd": res["lbd"]["valeur"], "lbd_retenue": AN.arrondi_cm(res["lbd"]["valeur"]), "classe": classe_beton,
            "conditions": conditions, "fbd": res["adherence"]["fbd"], "lb_rqd": res["lb_rqd"], "res": res}


def cisaillement(cas: str, d: float, cle_nuance: str, surface: Optional[str] = IF.SURFACE_DEFAUT, alpha: float = IF.ALPHA_DEFAUT) -> Dict:
    """Le cisaillement de la barre selon le montage : ``etat`` « a_definir » (aucun cas ; ou un joint de reprise dont la
    surface n'est pas choisie : ``manque`` = « surface »), « valeur » (joint de reprise, surface choisie : la part de la
    barre, V en kN) ou « a_confirmer » (goujon : aucune méthode citée). Aucune surface n'est supposée."""
    if cas not in CAS:
        raise ValueError(f"cas de cisaillement inconnu : {cas!r} ({', '.join(CAS)})")
    if cas == "a_definir":
        return {"cas": cas, "etat": "a_definir", "V": None}
    if cas == "goujon":
        return {"cas": cas, "etat": "a_confirmer", "V": None, "raison": GOUJON}
    if not surface:
        # la méthode est connue (§6.2.5), le cas ne l'est pas encore : aucune valeur tant que la surface n'est pas choisie
        return {"cas": cas, "etat": "a_definir", "V": None, "manque": "surface"}
    t = traction(d, cle_nuance)
    p = IF.part_barre(t["As"], t["fyd"], surface, alpha)
    return {"cas": cas, "etat": "valeur", **p}


def masse(d: float) -> float:
    """La masse d'un mètre de barre (kg/m), celle du tableau des armatures du bureau (ρ = 7 860 kg/m³)."""
    return T.masse_lineique(d)


def ductilite(cle_nuance: str) -> Optional[Dict]:
    """Les exigences de la classe de ductilité de l'EN 1992-1-1 que la nuance remplit (annexe C, ``aciers.DUCTILITE``) ;
    None si elle n'est pas établie par une source."""
    c = nuance(cle_nuance)["classe"]
    return None if c is None else {"classe": c, **SA.DUCTILITE[c]}


def riva_remplit_classe_b() -> bool:
    """Les valeurs CARACTÉRISTIQUES publiées par Riva pour BE 500 S remplissent la classe B de l'annexe C (k ≥ 1,08,
    ε_uk ≥ 5 %) : le contrôle de la correspondance BE 500 S ↔ B500B."""
    b = SA.DUCTILITE["B"]
    return RIVA_BE500S["k_carac"] >= b["k_min"] and RIVA_BE500S["Agt"] >= b["eps_uk_min"] and math.isclose(RIVA_BE500S["Re"], 500.0)
