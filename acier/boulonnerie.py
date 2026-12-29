# -*- coding: utf-8 -*-
"""La BOULONNERIE de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3, révision du 01/12/2026) : le moteur de
la rubrique « Boulons » — l'écran (api_web/biblio_boulons.py) CHOISIT parmi ce que ce fichier nomme, COMPOSE ses phrases
et FORMATE ses nombres ; il ne recalcule rien.

1. Les COTES d'un boulon classique (vis à tête hexagonale ISO 4014 ou ISO 4017, écrou ISO 4032, rondelle ISO 7089,
   filetage métrique ISO à pas gros). D'abord ce que le site a déjà : ``acier/donnees/bibliotheques.json`` (d, d_0, A,
   A_s, d_m, d_w — la bibliothèque des moteurs d'assemblage). Ensuite, pour une cote absente du site, une valeur n'est
   écrite ici QUE si deux tables publiées indépendantes la donnent identique (relevé du 01/12/2026, hors dépôt, aucune
   table recopiée) :
     - A : bd_warehouse 0.4.0 (paquet pip), data/hex_head_parameters.csv (colonnes iso4014:k, iso4014:s, iso4017:k,
       iso4017:s), data/hex_nut_parameters.csv (iso4032:m, iso4032:s), data/plain_washer_parameters.csv
       (iso7089:d2, iso7089:h), le pas dans la désignation (« M20-2.5 ») ;
     - B : BOSL2, livré dans solidpython2 2.1.3 (paquet pip), screws.scad : la table ``metric_hex`` (tête hexagonale :
       surplat, hauteur ; aucune norme nommée), la table ``ISO_table`` de ``_nut_info_metric`` (« ISO 4032 », surplat
       et hauteur maximale), la table ``ISO_thread`` (pas gros) ; metric_screws.scad (``get_metric_bolt_head_size``,
       ``get_metric_iso_coarse_thread_pitch``).
   Toute autre cote est « non renseignée » (None) avec la raison : une seule table (k et s des M22 et M27, la longueur
   filetée b de l'ISO 4014), deux tables qui divergent (s du M12 : 18 contre 19 ; k du M36 : 22,5 contre 22,92 ; k de
   l'ISO 4017 : 7,79… contre 7,5… ; l'épaisseur h de la rondelle : 2,7… contre 2,5… de la table du module Cornières).
   La mémoire n'est jamais une source. Les ensembles précontraignables EN 14399 (HR, HV) n'ont AUCUNE cote ici : d,
   d_0, A, A_s et le pas sont ceux du filetage, communs ; les autres sont non renseignées.
2. La VÉRIFICATION d'un boulon en cisaillement et en traction (EN 1993-1-8:2005, tableau 3.4) : trois contrôles
   séparés — F_v,Ed / F_v,Rd ≤ 1, F_t,Ed / F_t,Rd ≤ 1, F_v,Ed / F_v,Rd + F_t,Ed / (1,4·F_t,Rd) ≤ 1 —, en précision
   complète, le taux gouvernant, un verdict qui ne porte que sur le boulon, EN ATTENTE tant qu'un effort manque (0 est
   un effort). Les résistances sont celles des moteurs d'assemblage (acier/resistances.py).
3. Le GLISSEMENT d'un boulon précontraint (EN 1993-1-8:2005 §3.9.1 et §3.9.2) : catégorie B (à l'ELS, γ_M3,ser) ou C
   (à l'ELU, γ_M3), F_p,C = 0,7·f_ub·A_s, F_s,Rd = k_s·n·μ·(F_p,C − 0,8·F_t,Ed)/γ_M3 ; « à compléter » tant que μ, le
   nombre de plans de frottement ou k_s manque.

Bibliothèque standard seule (le moteur de la rubrique se charge sans numpy).
"""
import math
from typing import Dict, List, Optional, Sequence

from acier import ecriture as ECR
from acier import bibliotheques as BQ
from acier import resistances as RS
from acier.js import dv, mx

# Les deux formules que les moteurs d'assemblage écrivent EN LIGNE (platine d'about : contrôles « gl » et « bvt ») :
# la résistance au glissement sous traction (§3.9.2) et l'interaction cisaillement–traction (tableau 3.4). Copies
# NOMMÉES, liées à ces contrôles par tests/test_api_web_bibliotheque_boulons.py. (Écrites ICI et non dans
# acier/resistances.py : y ajouter une fonction change l'empreinte du calcul des modules qui le chargent — assemblages,
# soudures, garde-corps, js/versions.js — et ferait tomber leurs vérifications sans que leur calcul change.)
K_GLISSEMENT_TRACTION = 0.8     # §3.9.2 : F_p,C − 0,8·F_t,Ed
K_VT = 1.4                      # tableau 3.4, cisaillement et traction combinés : F_t,Ed/(1,4·F_t,Rd)


def Fs_Rd(k_s, n, mu, Fp_C_, g_M3, Ft_Ed=0.0):
    """Résistance au glissement d'un boulon précontraint : k_s·n·μ·(F_p,C − 0,8·F_t,Ed)/γ_M3, kN — §3.9.1 (3.6) sans
    traction ; sous traction concomitante, §3.9.2 (3.8a) en catégorie B (F_t,Ed,ser, γ_M3,ser) ou (3.8b) en catégorie C
    (F_t,Ed, γ_M3). Jamais négative : une traction qui décomprime le paquet ne laisse aucun frottement (la règle
    du moteur de la platine d'about, « mx(0, Fp,C − 0,8·Ft,Ed) »). Arithmétique des moteurs (acier/js.py)."""
    return dv(k_s * n * mu * mx(0, Fp_C_ - K_GLISSEMENT_TRACTION * Ft_Ed), g_M3)


def interaction_vt(Fv_Ed, Fv_Rd_, Ft_Ed, Ft_Rd_):
    """Cisaillement et traction combinés (tableau 3.4) : F_v,Ed/F_v,Rd + F_t,Ed/(1,4·F_t,Rd) — à comparer à 1."""
    return dv(Fv_Ed, Fv_Rd_) + dv(Ft_Ed, K_VT * Ft_Rd_)

# ================================================================================================ 1 · les cotes
# Le « système » d'un boulon classique : la vis (deux types), l'écrou, la rondelle, le filetage.
VIS = {"4014": ("ISO 4014", "vis à tête hexagonale partiellement filetée"),
       "4017": ("ISO 4017", "vis à tête hexagonale entièrement filetée")}
VIS_DEFAUT = "4014"
ECROU = ("ISO 4032", "écrou hexagonal")
RONDELLE = ("ISO 7089", "rondelle plate, série normale")
FILETAGE = "filetage métrique ISO à pas gros"
SYSTEMES_PRECONTRAINTS = {"hr": ("EN 14399-3", "système HR"), "hv": ("EN 14399-4", "système HV")}
SYSTEME_DEFAUT = "hr"
# Les classes précontraignables de chaque système (EN 1993-1-8 §3.1.2(2) : 8.8 et 10.9, en ensemble conforme serré de façon
# contrôlée) : l'EN 14399-3 (HR) définit les deux, l'EN 14399-4 (HV) la 10.9 seulement. (24/12/2026) Avant, une seule liste valait
# pour les deux systèmes, et l'écran désignait un ensemble HV 8.8, qui n'existe pas.
CLASSES_PRECONTRAINTES = {"hr": ("8.8", "10.9"), "hv": ("10.9",)}

# Les valeurs (mm), diamètre nominal d → cote ; un diamètre absent : cote non renseignée. Chaque table : les deux
# sources concordantes A et B nommées dans l'en-tête.
# le pas du filetage à pas gros — A (désignations « M12-1.75 » … « M36-4 ») et B (ISO_thread, colonne « coarse » ;
# get_metric_iso_coarse_thread_pitch) : les huit diamètres
PAS = {12: 1.75, 16: 2.0, 20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 36: 4.0}
# la tête de la vis : hauteur k (nominale) et surplat s — A (iso4014:k, iso4014:s ; iso4017:s) et B (metric_hex ; pour
# le surplat du M36, get_metric_bolt_head_size). M12 : s 18 (A) contre 19 (B) ; M22, M27 : A seule ; M36 : k 22,5 (A)
# contre 22,92 (B, metric_screws) ; ISO 4017 : k 7,79 · 10,29 · 12,85 … (A) contre 7,5 · 10 · 12,5 … (B).
TETE = {
    "4014": {"k": {12: 7.5, 16: 10.0, 20: 12.5, 24: 15.0, 30: 18.7}, "s": {16: 24.0, 20: 30.0, 24: 36.0, 30: 46.0, 36: 55.0}},
    "4017": {"k": {}, "s": {16: 24.0, 20: 30.0, 24: 36.0, 30: 46.0, 36: 55.0}},
}
# l'écrou ISO 4032 : hauteur m (maximale) et surplat s — A (iso4032:m, iso4032:s) et B (ISO_table « ISO 4032 », colonnes
# width et « normal max ») : les huit diamètres
ECROU_4032 = {"m": {12: 10.8, 16: 14.8, 20: 18.0, 22: 19.4, 24: 21.5, 27: 23.8, 30: 25.6, 36: 31.0},
              "s": {12: 18.0, 16: 24.0, 20: 30.0, 22: 34.0, 24: 36.0, 27: 41.0, 30: 46.0, 36: 55.0}}

# les raisons d'une cote non renseignée (le texte que la fiche écrit)
_RAISONS = {
    ("s", 12): "deux tables publiées divergent (18 et 19 mm)",
    ("k", 36): "deux tables publiées divergent (22,5 et 22,92 mm)",
    ("k", "4017"): "deux tables publiées divergent (l'une donne à l'ISO 4017 une autre hauteur qu'à l'ISO 4014, l'autre "
                   "non)",
    "une": "une seule table publiée la donne",
    "b": "longueur filetée de l'ISO 4014 : une seule table publiée la donne",
    # (la table des rondelles du module Cornières, acier/corniere/entree.RONDELLES, écrit 2,5 mm pour le M12 ; une table
    #  publiée, 2,7 mm : rien ne tranche, la cote reste non renseignée ici — docs/site/BIBLIOTHEQUES.md § 2.3)
    "h": "deux tables divergent (2,5 et 2,7 mm pour le M12)",
    "en14399": "aucune table des ensembles EN 14399 dans le site",
}
SOURCE_SITE = "la bibliothèque des assemblages du site"
# (« bd-warehouse » : le nom du paquet tel que pip le lit aussi ; un tiret bas deviendrait un indice à l'écran)
SOURCE_DEUX = "deux tables publiées concordantes (relevé du 01/12/2026 : bd-warehouse 0.4.0 et BOSL2)"


def boulon(nom: str) -> Dict:
    """Le boulon ``nom`` de la bibliothèque des assemblages (« M20 ») : {n, d, d0, As, A, dm, dw}. ValueError s'il n'y est
    pas."""
    return BQ.find(BQ.DB["boulons"], nom)


def classe(nom: str) -> Dict:
    """La classe ``nom`` (« 8.8 ») : {n, fyb, fub, av}. ValueError si elle n'y est pas."""
    return BQ.find(BQ.DB["classes"], nom)


def _cote(cle: str, symbole: str, nom: str, piece: str, valeur: Optional[float], source: str, raison: str = "") -> Dict:
    """Une cote : sa valeur (mm, None si non renseignée), la pièce, la norme ou la source, et la raison d'un manque."""
    return {"cle": cle, "symbole": symbole, "nom": nom, "piece": piece, "valeur": None if valeur is None else float(valeur),
            "unite": "mm", "source": source, "raison": "" if valeur is not None else raison}


def _raison_tete(cote: str, vis: str, d: int) -> str:
    if vis == "4017" and cote == "k":
        return _RAISONS[("k", "4017")]
    if cote == "s" and d == 12:
        return _RAISONS[("s", 12)]
    if cote == "k" and d == 36:
        return _RAISONS[("k", 36)]
    return _RAISONS["une"]


def cotes(nom: str, vis: str = VIS_DEFAUT, precontraint: bool = False) -> List[Dict]:
    """Les cotes du boulon ``nom`` dans le système choisi : vis ``vis`` (« 4014 », « 4017 ») avec écrou ISO 4032 et
    rondelle ISO 7089 ; ou, ``precontraint``, un ensemble EN 14399 — dont seules les cotes du filetage sont connues.
    Une liste ordonnée (la fiche les écrit dans cet ordre) ; une cote inconnue a ``valeur`` None et sa ``raison``."""
    if vis not in VIS:
        raise ValueError(f"type de vis inconnu : {ECR.repete(vis)} ({', '.join(VIS)})")
    b = boulon(nom)
    d = int(b["d"])
    norme_vis = VIS[vis][0]
    out = [
        _cote("d", "d", "diamètre nominal", "vis", b["d"], SOURCE_SITE),
        _cote("p", "p", "pas du filetage", "filetage", PAS.get(d), f"{FILETAGE} — {SOURCE_DEUX}", _RAISONS["une"]),
        _cote("d0", "d_0", "diamètre du trou (trou normal)", "trou", b["d0"], SOURCE_SITE),
    ]
    if precontraint:
        raison = _RAISONS["en14399"]
        out += [_cote(c, s, n, piece, None, "EN 14399", raison) for c, s, n, piece in (
            ("k", "k", "hauteur de tête", "vis"), ("s", "s", "surplat de la tête", "vis"),
            ("b", "b", "longueur filetée", "vis"), ("m", "m", "hauteur de l'écrou", "écrou"),
            ("s_e", "s", "surplat de l'écrou", "écrou"), ("d2", "d_2", "diamètre extérieur de la rondelle", "rondelle"),
            ("h", "h", "épaisseur de la rondelle", "rondelle"), ("dm", "d_m", "diamètre moyen de la tête ou de l'écrou", "vis"))]
        return out
    tete = TETE[vis]
    out += [
        _cote("k", "k", "hauteur de tête", "vis", tete["k"].get(d), f"{norme_vis} — {SOURCE_DEUX}", _raison_tete("k", vis, d)),
        _cote("s", "s", "surplat de la tête", "vis", tete["s"].get(d), f"{norme_vis} — {SOURCE_DEUX}", _raison_tete("s", vis, d)),
        # la longueur filetée : ISO 4017, filetée jusque sous la tête (le type de vis) ; ISO 4014, une seule table
        _cote("b", "b", "longueur filetée", "vis", None, norme_vis,
              "filetée jusque sous la tête (ISO 4017) : b suit la longueur" if vis == "4017" else _RAISONS["b"]),
        _cote("m", "m", "hauteur de l'écrou (maximale)", "écrou", ECROU_4032["m"].get(d), f"{ECROU[0]} — {SOURCE_DEUX}", _RAISONS["une"]),
        _cote("s_e", "s", "surplat de l'écrou", "écrou", ECROU_4032["s"].get(d), f"{ECROU[0]} — {SOURCE_DEUX}", _RAISONS["une"]),
        # d_w de la bibliothèque des assemblages EST le d_2 de l'ISO 7089 (les deux tables publiées le donnent aussi)
        _cote("d2", "d_2", "diamètre extérieur de la rondelle", "rondelle", b["dw"], f"{RONDELLE[0]} — {SOURCE_SITE} (d_w)"),
        _cote("h", "h", "épaisseur de la rondelle", "rondelle", None, RONDELLE[0], _RAISONS["h"]),
        _cote("dm", "d_m", "diamètre moyen de la tête ou de l'écrou (poinçonnement)", "vis", b["dm"], SOURCE_SITE),
    ]
    return out


def ensemble(classe_: str, systeme: str) -> tuple:
    """(norme, système) de l'ensemble précontraignable de classe ``classe_`` ; ValueError si la classe n'est pas dans ce système."""
    if classe_ not in CLASSES_PRECONTRAINTES[systeme]:
        norme, sys_ = SYSTEMES_PRECONTRAINTS[systeme]
        raise ValueError(f"classe {classe_} absente du {sys_} ({norme} : {' ou '.join(CLASSES_PRECONTRAINTES[systeme])})")
    return SYSTEMES_PRECONTRAINTS[systeme]


def reference(nom: str, classe_: str, vis: str, L: Optional[float], precontraint: bool = False, systeme: str = SYSTEME_DEFAUT) -> str:
    """La référence produit (« Vis ISO 4014 – M20 × 80 – 8.8 ; écrou ISO 4032 – M20 ; rondelle ISO 7089 – 20 ») ; un
    ensemble précontraint : « Ensemble EN 14399-3 (système HR) – M20 × 80 – 8.8 » (une classe absente du système est refusée)."""
    b = boulon(nom)
    lg = f" × {L:g}" if L else ""
    if precontraint:
        norme, sys_ = ensemble(classe_, systeme)
        return f"Ensemble vis-écrou-rondelles {norme} ({sys_}) – {nom}{lg} – {classe_}"
    return (f"Vis {VIS[vis][0]} – {nom}{lg} – {classe_} ; écrou {ECROU[0]} – {nom} ; "
            f"rondelle {RONDELLE[0]} – {int(b['d'])}")


# ================================================================================================ 2 · la vérification
# Le plan de cisaillement : dans le filetage (A_s, α_v de la classe) ou dans la tige lisse (A, α_v = 0,6 pour toute
# classe) — EN 1993-1-8 tableau 3.4. Les moteurs d'assemblage écrivent la même règle (« a_v = av if filet == 'Oui' else
# 0.6 ; A = As if filet == 'Oui' else A ») : copie NOMMÉE, tests/test_api_web_bibliotheque_boulons.py la lie à leur
# résultat.
PLANS = {"filet": "dans le filetage", "tige": "dans la tige lisse"}
ALPHA_V_TIGE = 0.6


def resistances(nom: str, classe_: str, gamma_M2: float, plan: str = "filet") -> Dict:
    """F_t,Rd et F_v,Rd (kN, un plan de cisaillement) du boulon ``nom`` de classe ``classe_`` — par les fonctions des
    moteurs d'assemblage (acier/resistances.py) — et leurs hypothèses : α_v et l'aire du plan."""
    if plan not in PLANS:
        raise ValueError(f"plan de cisaillement inconnu : {ECR.repete(plan)} ({', '.join(PLANS)})")
    b, c = boulon(nom), classe(classe_)
    av = float(c["av"]) if plan == "filet" else ALPHA_V_TIGE
    aire = float(b["As"]) if plan == "filet" else float(b["A"])
    return {"Ft_Rd": RS.Ft_Rd(float(c["fub"]), float(b["As"]), gamma_M2),
            "Fv_Rd": RS.Fv_Rd(av, float(c["fub"]), aire, gamma_M2),
            "alpha_v": av, "aire": aire, "aire_nom": "A_s" if plan == "filet" else "A", "plan": plan, "gamma_M2": gamma_M2,
            "fub": float(c["fub"]), "fyb": float(c["fyb"]), "As": float(b["As"]), "A": float(b["A"])}


def _controle(cle: str, eta: Optional[float]) -> Dict:
    return {"cle": cle, "eta": eta, "ok": None if eta is None else bool(eta <= 1.0)}


def verifier(Fv_Ed: Optional[float], Ft_Ed: Optional[float], Fv_Rd: float, Ft_Rd: float) -> Dict:
    """Les trois contrôles du tableau 3.4 pour un boulon (efforts PAR BOULON, kN, de la même combinaison à l'ELU) :
    « cisaillement », « traction », « interaction », chacun {cle, eta, ok} — un contrôle dont un effort manque a ``eta``
    None. ``etat`` : « attente » tant qu'un effort manque (None ; 0 est un effort), sinon « ok » si les TROIS passent
    (η ≤ 1, en précision complète, sans tolérance) ou « nok ». ``gouvernant`` : la clé du plus grand taux (None en
    attente). Le verdict ne porte que sur le boulon."""
    for v in (Fv_Ed, Ft_Ed):
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError(f"effort par boulon invalide : {ECR.repete(v)} (un nombre positif ou nul, en kN)")
    ctl = [_controle("cisaillement", None if Fv_Ed is None else Fv_Ed / Fv_Rd),
           _controle("traction", None if Ft_Ed is None else Ft_Ed / Ft_Rd),
           _controle("interaction", None if (Fv_Ed is None or Ft_Ed is None) else interaction_vt(Fv_Ed, Fv_Rd, Ft_Ed, Ft_Rd))]
    if any(c["eta"] is None for c in ctl):
        return {"etat": "attente", "controles": ctl, "gouvernant": None, "eta": None}
    g = max(ctl, key=lambda c: c["eta"])
    return {"etat": "ok" if all(c["ok"] for c in ctl) else "nok", "controles": ctl, "gouvernant": g["cle"], "eta": g["eta"]}


# ================================================================================================ 3 · le glissement
# Les catégories d'assemblage résistant au glissement (tableau 3.2) : B à l'ELS, C à l'ELU.
CATEGORIES = {"B": "ELS", "C": "ELU"}
# γ_M3 (glissement à l'ELU) et γ_M3,ser (à l'ELS) : les valeurs que prennent les moteurs d'assemblage du site (« gamma_M3 »
# et « gamma_M3s » par défaut, EN 1993-1-8 tableau 2.1) — copie NOMMÉE, liée à leurs défauts par
# tests/test_api_web_bibliotheque_boulons.py.
GAMMA_M3 = 1.25
GAMMA_M3_SER = 1.10
# k_s d'un trou NORMAL (tableau 3.6) : 1,0 — le couple « trou normal, k_s = 1 » des moteurs d'assemblage. Les autres
# lignes du tableau 3.6 ne sont pas transcrites (aucune seconde source) : k_s se saisit.
TROUS = {"normal": ("trou normal", 1.0), "autre": ("trou surdimensionné ou oblong — k_s du tableau 3.6 à saisir", None)}
TROU_DEFAUT = "normal"


def gamma_M3(categorie: str) -> float:
    """Le coefficient partiel du glissement : γ_M3,ser en catégorie B (ELS), γ_M3 en catégorie C (ELU)."""
    if categorie not in CATEGORIES:
        raise ValueError(f"catégorie inconnue : {ECR.repete(categorie)} (B ou C)")
    return GAMMA_M3_SER if categorie == "B" else GAMMA_M3


def precontrainte(nom: str, classe_: str, systeme: str = SYSTEME_DEFAUT) -> float:
    """F_p,C = 0,7·f_ub·A_s (§3.9.1(2)), kN — par la fonction des moteurs d'assemblage. ValueError si la classe n'existe pas
    dans le ``systeme`` (``ensemble``)."""
    ensemble(classe_, systeme)
    return RS.Fp_C(float(classe(classe_)["fub"]), float(boulon(nom)["As"]))


def glissement(categorie: str, Fp_C: float, k_s: Optional[float], n: Optional[float], mu: Optional[float],
               Fv_Ed: Optional[float], Ft_Ed: Optional[float]) -> Dict:
    """La résistance au glissement et son contrôle (efforts PAR BOULON, kN, de l'état limite de la catégorie : ELS en
    B, ELU en C). ``manques`` : les données de frottement ou de géométrie absentes (μ, n, k_s) — l'``etat`` est alors
    « completer » et aucune résistance n'est donnée. Sinon ``Fs_Rd_0`` (sans traction) et ``Fs_Rd`` (avec F_t,Ed s'il
    est donné, la réduction du §3.9.2), puis « attente » tant que F_v,Ed ou F_t,Ed manque (0 est un effort), « ok » ou
    « nok » (F_v,Ed ≤ F_s,Rd, précision complète)."""
    for v in (Fv_Ed, Ft_Ed):
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError(f"effort par boulon invalide : {ECR.repete(v)} (un nombre positif ou nul, en kN)")
    g = gamma_M3(categorie)
    manques = [s for s, v in (("μ", mu), ("n", n), ("k_s", k_s)) if v is None]
    out = {"categorie": categorie, "etat_limite": CATEGORIES[categorie], "gamma": g, "Fp_C": Fp_C, "k_s": k_s, "n": n, "mu": mu,
           "manques": manques, "Fs_Rd_0": None, "Fs_Rd": None, "eta": None, "Ft_Ed": Ft_Ed, "Fv_Ed": Fv_Ed}
    if manques:
        out["etat"] = "completer"
        return out
    out["Fs_Rd_0"] = Fs_Rd(k_s, n, mu, Fp_C, g, 0.0)
    out["Fs_Rd"] = Fs_Rd(k_s, n, mu, Fp_C, g, Ft_Ed or 0.0)
    if Fv_Ed is None or Ft_Ed is None:
        out["etat"] = "attente"
        return out
    out["eta"] = Fv_Ed / out["Fs_Rd"] if out["Fs_Rd"] > 0 else (math.inf if Fv_Ed > 0 else 0.0)
    out["etat"] = "ok" if out["eta"] <= 1.0 else "nok"
    return out


def matrice(classes: Sequence[str], gamma_M2: float, plan: str = "filet") -> List[Dict]:
    """La matrice diamètre × classe : pour chaque boulon de la bibliothèque, ses résistances dans chaque classe
    [{nom, cases: {classe: resistances(...)}}] — ce que la rubrique écrit dans ses cases."""
    return [{"nom": b["n"], "cases": {c: resistances(b["n"], c, gamma_M2, plan) for c in classes}} for b in BQ.DB["boulons"]]
