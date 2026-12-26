# -*- coding: utf-8 -*-
"""LES FICHES DU FORMULAIRE DE POUTRES (docs/site/BIBLIOTHEQUE_AUTRES.md § 9) — bibliothèque standard seule.

Une FICHE est un cas de charge classique d'une poutre droite de rigidité E·I constante : son schéma d'appuis, son
chargement, ses variantes (charge centrée ou à la distance a), ses réactions, puis, PAR TRONÇON, l'effort tranchant
V(x), le moment M(x), la rotation θ(x) = w′(x) et la flèche w(x), et ses valeurs remarquables (extremums et leurs
positions). Chaque formule est écrite UNE fois, ici, dans la notation de l'écran ; c'est CE texte que le moteur évalue
(rdm/formules.py) pour l'exemple numérique — l'écran ne recopie ni ne recalcule rien.

DEUX CALCULS INDÉPENDANTS : ``verifier`` compare chaque formule d'une fiche, en plusieurs points de chaque tronçon, à la
résolution générale (rdm/poutres.resoudre : paramètres initiaux, trois moments) ; un écart lève ErreurControle — à
chaque exemple affiché, et sur des dizaines de jeux de données dans tests/test_rdm_formulaire.py.

LES POUTRES CONTINUES À TRAVÉES ÉGALES (charge uniforme sur toutes les travées) ont leurs coefficients EXACTS
(fractions) : ``continue_egales`` résout le théorème des trois moments en nombres rationnels, M_{i−1} + 4·M_i + M_{i+1}
= −q·L²/2 ; la résolution générale (en flottants) les recoupe.

CONVENTIONS (celles de rdm/poutres.py) : x depuis l'appui A ; charge vers le bas positive ; V = somme des forces à gauche
de la section ; M positif s'il tend la fibre inférieure ; flèche w positive vers le bas, E·I·w″ = −M ; rotation
θ = w′ (positive quand la poutre descend vers la droite). Unités : kN, m, kN·m, E·I en kN·m² ; w en m, θ en rad.
"""
import math
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from acier.ecriture import exacte  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)
from rdm import formules as F
from rdm import poutres as P

TOL = 1e-7                     # tolérance relative des comparaisons à la résolution générale
GENRES = {"R": "F", "Me": "M", "V": "F", "M": "M", "θ": "rot", "w": "w"}      # genre d'une grandeur → sa dimension
UNITES = {"F": "kN", "M": "kN·m", "rot": "rad", "w": "m"}


class ErreurControle(ArithmeticError):
    """Une formule de fiche ne redonne pas la résolution générale : la fiche n'est pas rendue."""


def Q(sym: str, nom: str, f: str, genre: str, x: Optional[str] = None, ou: str = "", si: Optional[str] = None,
      ext: Optional[str] = None, si_txt: str = "") -> Dict:
    """Une grandeur de fiche : ``sym`` son symbole, ``nom``, ``f`` sa formule (rdm/formules), ``genre`` (R réaction, Me
    moment d'encastrement, V, M, θ, w), ``x`` la formule de sa position, ``ou`` le texte de la position, ``si`` une formule
    qui doit être ≥ 0 pour que la grandeur s'applique (``si_txt`` le dit), ``ext`` l'extremum de la résolution générale
    qu'elle doit égaler (M_max, M_min, w_max)."""
    return {"sym": sym, "nom": nom, "f": f, "genre": genre, "x": x, "ou": ou, "si": si, "ext": ext, "si_txt": si_txt}


def T(nom: str, de: str, a: str, domaine: str, V: str, M: str, th: str, w: str) -> Dict:
    """Un tronçon : son nom, ses bornes (formules), son domaine écrit, puis V(x), M(x), θ(x), w(x)."""
    return {"nom": nom, "de": de, "a": a, "domaine": domaine, "V": V, "M": M, "θ": th, "w": w}


DONNEES_P = (("P", "charge ponctuelle, vers le bas", "kN"), ("L", "portée", "m"), ("a", "distance de la charge à l'appui A", "m"),
             ("b", "distance de la charge à l'appui B : b = L − a", "m"))
DONNEES_Q = (("q", "charge répartie uniforme, vers le bas", "kN/m"), ("L", "portée", "m"))
COMMUNES = (("E·I", "rigidité de flexion (module d'Young × moment d'inertie)", "kN·m²"), ("x", "abscisse de la section, depuis A", "m"))
VALIDITE = ("Poutre droite, rigidité E·I constante, matériau élastique linéaire.",
            "Petites déformations, sections planes (Euler-Bernoulli) : la déformation d'effort tranchant est négligée.",
            "Appuis ponctuels indéformables, sans dénivellation ; encastrements parfaits.")

# ================================================================================================ le catalogue
FICHES: Dict[str, Dict] = {
    # ------------------------------------------------------------------------ deux appuis
    "appuis_P": {
        "schema": "appuis", "charge": "P", "modele": "appuis", "titre": "Deux appuis · charge ponctuelle", "appuis": "2 appuis · 1 travée",
        "donnees": DONNEES_P, "validite": ("0 < a < L ; la charge est centrée quand a = L/2.",) + VALIDITE,
        "variantes": (("milieu", "Centrée", "a = L/2", "L/2"), ("a", "À la distance a", "0 < a < L", None)),
        "particulier": {"milieu": ("Charge centrée · a = b = L/2", (
            Q("R_A", "réaction en A", "P/2", "R"), Q("R_B", "réaction en B", "P/2", "R"),
            Q("M_max", "moment maximal, sous la charge", "P·L/4", "M", "L/2", "x = L/2", ext="M_max"),
            Q("w_max", "flèche maximale, sous la charge", "P·L³/(48·E·I)", "w", "L/2", "x = L/2", ext="w_max"),
            Q("θ_A", "rotation en A (θ_B = −θ_A)", "P·L²/(16·E·I)", "θ", "0", "x = 0")))},
        "general": {"titre": "Charge à la distance a de l'appui A", "derives": (("b", "L − a"), ("c", "min(a ; b)")),
                    "reactions": (Q("R_A", "réaction en A", "P·b/L", "R"), Q("R_B", "réaction en B", "P·a/L", "R")),
                    "troncons": (T("AC", "0", "a", "0 ≤ x ≤ a", "P·b/L", "P·b·x/L", "P·b·(L² − b² − 3·x²)/(6·E·I·L)",
                                   "P·b·x·(L² − b² − x²)/(6·E·I·L)"),
                                 T("CB", "a", "L", "a ≤ x ≤ L", "−P·a/L", "P·a·(L − x)/L", "−P·a·(L² − a² − 3·(L − x)²)/(6·E·I·L)",
                                   "P·a·(L − x)·(L² − a² − (L − x)²)/(6·E·I·L)")),
                    "remarquables": (
                        Q("M_max", "moment maximal, sous la charge", "P·a·b/L", "M", "a", "x = a", ext="M_max"),
                        Q("w(a)", "flèche sous la charge", "P·a²·b²/(3·E·I·L)", "w", "a", "x = a"),
                        Q("w_max", "flèche maximale (a ≥ b)", "P·b·(L² − b²)^1,5/(9·√3·E·I·L)", "w", "√((L² − b²)/3)", "x = √((L² − b²)/3)",
                          si="a − b", ext="w_max", si_txt="si a ≥ b"),
                        Q("w_max", "flèche maximale (a ≤ b)", "P·a·(L² − a²)^1,5/(9·√3·E·I·L)", "w", "L − √((L² − a²)/3)",
                          "x = L − √((L² − a²)/3)", si="b − a", ext="w_max", si_txt="si a ≤ b"),
                        Q("θ_A", "rotation en A", "P·a·b·(L + b)/(6·E·I·L)", "θ", "0", "x = 0"),
                        Q("θ_B", "rotation en B", "−P·a·b·(L + a)/(6·E·I·L)", "θ", "L", "x = L"))},
        "exemples": {"milieu": {"P": 20.0, "L": 6.0, "a": 3.0}, "a": {"P": 20.0, "L": 6.0, "a": 2.0}},
    },
    "appuis_q": {
        "schema": "appuis", "charge": "q", "modele": "appuis", "titre": "Deux appuis · charge répartie", "appuis": "2 appuis · 1 travée",
        "donnees": DONNEES_Q, "validite": ("Charge uniforme sur toute la portée.",) + VALIDITE, "variantes": (), "particulier": {},
        "general": {"titre": "Charge uniforme sur toute la portée", "derives": (),
                    "reactions": (Q("R_A", "réaction en A", "q·L/2", "R"), Q("R_B", "réaction en B", "q·L/2", "R")),
                    "troncons": (T("AB", "0", "L", "0 ≤ x ≤ L", "q·(L/2 − x)", "q·x·(L − x)/2", "q·(L³ − 6·L·x² + 4·x³)/(24·E·I)",
                                   "q·x·(L³ − 2·L·x² + x³)/(24·E·I)"),),
                    "remarquables": (
                        Q("M_max", "moment maximal, à mi-portée", "q·L²/8", "M", "L/2", "x = L/2", ext="M_max"),
                        Q("w_max", "flèche maximale, à mi-portée", "5·q·L⁴/(384·E·I)", "w", "L/2", "x = L/2", ext="w_max"),
                        Q("θ_A", "rotation en A", "q·L³/(24·E·I)", "θ", "0", "x = 0"),
                        Q("θ_B", "rotation en B", "−q·L³/(24·E·I)", "θ", "L", "x = L"))},
        "exemples": {"": {"q": 10.0, "L": 6.0}},
    },
    # ------------------------------------------------------------------------ console
    "console_P": {
        "schema": "console", "charge": "P", "modele": "console", "titre": "Console · charge ponctuelle", "appuis": "1 encastrement (A) · 1 travée, bout libre en B",
        "donnees": (("P", "charge ponctuelle, vers le bas", "kN"), ("L", "longueur de la console", "m"), ("a", "distance de la charge à l'encastrement A", "m")),
        "validite": ("0 < a ≤ L ; la charge est au bout libre quand a = L.",) + VALIDITE,
        "variantes": (("bout", "Au bout libre", "a = L", "L"), ("a", "À la distance a", "0 < a ≤ L", None)),
        "particulier": {"bout": ("Charge au bout libre · a = L", (
            Q("R_A", "réaction en A", "P", "R"),
            Q("M_A", "moment d'encastrement", "−P·L", "Me", ext="M_min"),
            Q("w_max", "flèche au bout libre", "P·L³/(3·E·I)", "w", "L", "x = L", ext="w_max"),
            Q("θ_B", "rotation au bout libre", "P·L²/(2·E·I)", "θ", "L", "x = L")))},
        "general": {"titre": "Charge à la distance a de l'encastrement", "derives": (),
                    "reactions": (Q("R_A", "réaction en A", "P", "R"), Q("M_A", "moment d'encastrement", "−P·a", "Me", ext="M_min")),
                    "troncons": (T("AC", "0", "a", "0 ≤ x ≤ a", "P", "−P·(a − x)", "P·x·(2·a − x)/(2·E·I)", "P·x²·(3·a − x)/(6·E·I)"),
                                 T("CB", "a", "L", "a ≤ x ≤ L", "0", "0", "P·a²/(2·E·I)", "P·a²·(3·x − a)/(6·E·I)")),
                    "remarquables": (
                        Q("w(a)", "flèche sous la charge", "P·a³/(3·E·I)", "w", "a", "x = a"),
                        Q("w_max", "flèche au bout libre", "P·a²·(3·L − a)/(6·E·I)", "w", "L", "x = L", ext="w_max"),
                        Q("θ_B", "rotation au bout libre", "P·a²/(2·E·I)", "θ", "L", "x = L"))},
        "exemples": {"bout": {"P": 10.0, "L": 3.0, "a": 3.0}, "a": {"P": 10.0, "L": 3.0, "a": 2.0}},
    },
    "console_q": {
        "schema": "console", "charge": "q", "modele": "console", "titre": "Console · charge répartie", "appuis": "1 encastrement (A) · 1 travée, bout libre en B",
        "donnees": (("q", "charge répartie uniforme, vers le bas", "kN/m"), ("L", "longueur de la console", "m")),
        "validite": ("Charge uniforme sur toute la longueur.",) + VALIDITE, "variantes": (), "particulier": {},
        "general": {"titre": "Charge uniforme sur toute la longueur", "derives": (),
                    "reactions": (Q("R_A", "réaction en A", "q·L", "R"), Q("M_A", "moment d'encastrement", "−q·L²/2", "Me", ext="M_min")),
                    "troncons": (T("AB", "0", "L", "0 ≤ x ≤ L", "q·(L − x)", "−q·(L − x)²/2", "q·x·(3·L² − 3·L·x + x²)/(6·E·I)",
                                   "q·x²·(6·L² − 4·L·x + x²)/(24·E·I)"),),
                    "remarquables": (
                        Q("w_max", "flèche au bout libre", "q·L⁴/(8·E·I)", "w", "L", "x = L", ext="w_max"),
                        Q("θ_B", "rotation au bout libre", "q·L³/(6·E·I)", "θ", "L", "x = L"))},
        "exemples": {"": {"q": 10.0, "L": 3.0}},
    },
    # ------------------------------------------------------------------------ encastrée–appuyée
    "enc_app_q": {
        "schema": "enc_app", "charge": "q", "modele": "enc_app", "titre": "Encastrée–appuyée · charge répartie", "appuis": "1 encastrement (A) + 1 appui (B) · 1 travée",
        "donnees": DONNEES_Q, "validite": ("Charge uniforme sur toute la portée.",) + VALIDITE, "variantes": (), "particulier": {},
        "general": {"titre": "Charge uniforme sur toute la portée", "derives": (),
                    "reactions": (Q("R_A", "réaction en A", "5·q·L/8", "R"), Q("R_B", "réaction en B", "3·q·L/8", "R"),
                                  Q("M_A", "moment d'encastrement", "−q·L²/8", "Me", ext="M_min")),
                    "troncons": (T("AB", "0", "L", "0 ≤ x ≤ L", "q·(5·L/8 − x)", "q·(4·x − L)·(L − x)/8", "q·x·(6·L² − 15·L·x + 8·x²)/(48·E·I)",
                                   "q·x²·(L − x)·(3·L − 2·x)/(48·E·I)"),),
                    "remarquables": (
                        Q("M_max", "moment maximal en travée", "9·q·L²/128", "M", "5·L/8", "x = 5·L/8", ext="M_max"),
                        Q("M(L/4)", "moment nul (point d'inflexion)", "0", "M", "L/4", "x = L/4"),
                        Q("w_max", "flèche maximale", "(39 + 55·√33)·q·L⁴/(65536·E·I)", "w", "(15 − √33)·L/16", "x = (15 − √33)·L/16 ≈ 0,578·L",
                          ext="w_max"),
                        Q("θ_B", "rotation en B", "−q·L³/(48·E·I)", "θ", "L", "x = L"))},
        "exemples": {"": {"q": 10.0, "L": 6.0}},
    },
    "enc_app_P": {
        "schema": "enc_app", "charge": "P", "modele": "enc_app", "titre": "Encastrée–appuyée · charge ponctuelle", "appuis": "1 encastrement (A) + 1 appui (B) · 1 travée",
        "donnees": DONNEES_P, "validite": ("0 < a < L, a compté depuis l'encastrement A.",) + VALIDITE,
        "variantes": (("milieu", "Centrée", "a = L/2", "L/2"), ("a", "À la distance a", "0 < a < L", None)),
        "particulier": {"milieu": ("Charge centrée · a = b = L/2", (
            Q("R_A", "réaction en A", "11·P/16", "R"), Q("R_B", "réaction en B", "5·P/16", "R"),
            Q("M_A", "moment d'encastrement", "−3·P·L/16", "Me", ext="M_min"),
            Q("M_C", "moment sous la charge", "5·P·L/32", "M", "L/2", "x = L/2", ext="M_max"),
            Q("w_C", "flèche sous la charge", "7·P·L³/(768·E·I)", "w", "L/2", "x = L/2"),
            Q("w_max", "flèche maximale", "P·L³/(48·√5·E·I)", "w", "L − L/√5", "x = L·(1 − 1/√5) ≈ 0,553·L", ext="w_max")))},
        "general": {"titre": "Charge à la distance a de l'encastrement A", "derives": (("b", "L − a"),),
                    "reactions": (Q("R_A", "réaction en A", "P·b·(3·L² − b²)/(2·L³)", "R"), Q("R_B", "réaction en B", "P·a²·(3·L − a)/(2·L³)", "R"),
                                  Q("M_A", "moment d'encastrement", "−P·a·b·(L + b)/(2·L²)", "Me", ext="M_min")),
                    "troncons": (T("AC", "0", "a", "0 ≤ x ≤ a", "R_A", "M_A + R_A·x", "−(M_A·x + R_A·x²/2)/(E·I)", "−(M_A·x²/2 + R_A·x³/6)/(E·I)"),
                                 T("CB", "a", "L", "a ≤ x ≤ L", "−R_B", "R_B·(L − x)", "(P·(x − a)²/2 − M_A·x − R_A·x²/2)/(E·I)",
                                   "(P·(x − a)³/6 − M_A·x²/2 − R_A·x³/6)/(E·I)")),
                    "remarquables": (
                        Q("M_C", "moment sous la charge (maximal en travée)", "P·a²·b·(3·L − a)/(2·L³)", "M", "a", "x = a", ext="M_max"),
                        Q("θ_B", "rotation en B", "−P·a²·b/(4·E·I·L)", "θ", "L", "x = L"))},
        "exemples": {"milieu": {"P": 20.0, "L": 6.0, "a": 3.0}, "a": {"P": 20.0, "L": 6.0, "a": 2.0}},
    },
    # ------------------------------------------------------------------------ bi-encastrée
    "bi_enc_q": {
        "schema": "bi_enc", "charge": "q", "modele": "bi_enc", "titre": "Bi-encastrée · charge répartie", "appuis": "2 encastrements (A, B) · 1 travée",
        "donnees": DONNEES_Q, "validite": ("Charge uniforme sur toute la portée.",) + VALIDITE, "variantes": (), "particulier": {},
        "general": {"titre": "Charge uniforme sur toute la portée", "derives": (),
                    "reactions": (Q("R_A", "réaction en A", "q·L/2", "R"), Q("R_B", "réaction en B", "q·L/2", "R"),
                                  Q("M_A", "moment d'encastrement en A", "−q·L²/12", "Me", ext="M_min"),
                                  Q("M_B", "moment d'encastrement en B", "−q·L²/12", "Me")),
                    "troncons": (T("AB", "0", "L", "0 ≤ x ≤ L", "q·(L/2 − x)", "q·(6·L·x − 6·x² − L²)/12", "q·x·(L − x)·(L − 2·x)/(12·E·I)",
                                   "q·x²·(L − x)²/(24·E·I)"),),
                    "remarquables": (
                        Q("M_max", "moment maximal en travée", "q·L²/24", "M", "L/2", "x = L/2", ext="M_max"),
                        Q("M(x_0)", "moment nul (points d'inflexion)", "0", "M", "(3 − √3)·L/6", "x = (3 ∓ √3)·L/6 ≈ 0,211·L et 0,789·L"),
                        Q("w_max", "flèche maximale", "q·L⁴/(384·E·I)", "w", "L/2", "x = L/2", ext="w_max"))},
        "exemples": {"": {"q": 10.0, "L": 6.0}},
    },
    "bi_enc_P": {
        "schema": "bi_enc", "charge": "P", "modele": "bi_enc", "titre": "Bi-encastrée · charge ponctuelle", "appuis": "2 encastrements (A, B) · 1 travée",
        "donnees": DONNEES_P, "validite": ("0 < a < L.",) + VALIDITE,
        "variantes": (("milieu", "Centrée", "a = L/2", "L/2"), ("a", "À la distance a", "0 < a < L", None)),
        "particulier": {"milieu": ("Charge centrée · a = b = L/2", (
            Q("R_A", "réaction en A (= R_B)", "P/2", "R"), Q("M_A", "moment d'encastrement (= M_B)", "−P·L/8", "Me", ext="M_min"),
            Q("M_C", "moment sous la charge", "P·L/8", "M", "L/2", "x = L/2", ext="M_max"),
            Q("w_max", "flèche maximale, sous la charge", "P·L³/(192·E·I)", "w", "L/2", "x = L/2", ext="w_max")))},
        "general": {"titre": "Charge à la distance a de l'appui A", "derives": (("b", "L − a"),),
                    "reactions": (Q("R_A", "réaction en A", "P·b²·(3·a + b)/L³", "R"), Q("R_B", "réaction en B", "P·a²·(a + 3·b)/L³", "R"),
                                  Q("M_A", "moment d'encastrement en A", "−P·a·b²/L²", "Me"), Q("M_B", "moment d'encastrement en B", "−P·a²·b/L²", "Me")),
                    "troncons": (T("AC", "0", "a", "0 ≤ x ≤ a", "R_A", "M_A + R_A·x", "P·b²·x·(2·a·L − (3·a + b)·x)/(2·E·I·L³)",
                                   "P·b²·x²·(3·a·L − (3·a + b)·x)/(6·E·I·L³)"),
                                 T("CB", "a", "L", "a ≤ x ≤ L", "−R_B", "M_B + R_B·(L − x)", "−P·a²·(L − x)·(2·b·L − (3·b + a)·(L − x))/(2·E·I·L³)",
                                   "P·a²·(L − x)²·(3·b·L − (3·b + a)·(L − x))/(6·E·I·L³)")),
                    "remarquables": (
                        Q("M_C", "moment sous la charge (maximal en travée)", "2·P·a²·b²/L³", "M", "a", "x = a", ext="M_max"),
                        Q("w(a)", "flèche sous la charge", "P·a³·b³/(3·E·I·L³)", "w", "a", "x = a"),
                        Q("w_max", "flèche maximale (a ≥ b)", "2·P·a³·b²/(3·E·I·(3·a + b)²)", "w", "2·a·L/(3·a + b)", "x = 2·a·L/(3·a + b)",
                          si="a − b", ext="w_max", si_txt="si a ≥ b"),
                        Q("w_max", "flèche maximale (a ≤ b)", "2·P·a²·b³/(3·E·I·(a + 3·b)²)", "w", "L − 2·b·L/(a + 3·b)",
                          "x = L − 2·b·L/(a + 3·b)", si="b − a", ext="w_max", si_txt="si a ≤ b"))},
        "exemples": {"milieu": {"P": 20.0, "L": 6.0, "a": 3.0}, "a": {"P": 20.0, "L": 6.0, "a": 2.0}},
    },
}
# les poutres continues à travées égales et la méthode générale ont leur propre rendu (coefficients exacts, équations)
CONTINUES = (2, 3, 4, 5)
for _n in CONTINUES:
    FICHES[f"continue_{_n}_q"] = {"schema": f"continue_{_n}", "charge": "q", "modele": "continue", "n": _n,
                                  "titre": f"Continue · {_n + 1} appuis / {_n} travées égales · charge répartie",
                                  "appuis": f"{_n + 1} appuis · {_n} travées égales", "variantes": (), "exemples": {"": {"q": 10.0, "L": 6.0}}}
FICHES["generale"] = {"schema": "generale", "charge": "general", "modele": "continue", "titre": "Méthode générale · superposition et trois moments",
                      "appuis": "travées inégales, charges quelconques", "variantes": (), "exemples": {"": {"q": 10.0, "L_1": 5.0, "L_2": 7.0}}}
FICHE_DEFAUT = "appuis_P"


def variante(fid: str, var: Optional[str]) -> str:
    """La variante lue (la première de la fiche si ``var`` n'en est pas une ; « » pour une fiche sans variante)."""
    vs = [v[0] for v in FICHES[fid]["variantes"]]
    if not vs:
        return ""
    return var if var in vs else vs[0]


def donnees_de_variante(fid: str, var: Optional[str], donnees: Dict[str, float]) -> Dict[str, float]:
    """Les données d'une variante : une variante qui IMPOSE la position de la charge (centrée : a = L/2 ; au bout libre :
    a = L) la pose ; « à la distance a » garde celle des données."""
    var = variante(fid, var)
    d = dict(donnees)
    for k, _nom, _txt, impose in FICHES[fid]["variantes"]:
        if k == var and impose:
            d["a"] = F.evaluer(impose, d)
    return d


# ================================================================================================ l'évaluation
def valeurs_de(fid: str, donnees: Dict[str, float], EI: float) -> Dict[str, float]:
    """Les variables d'une fiche pour ces données : les données, les grandeurs dérivées (b = L − a…), E·I, puis les
    réactions et moments d'encastrement (les tronçons s'en servent : « M_A + R_A·x »)."""
    fi = FICHES[fid]
    v = {k: float(x) for k, x in donnees.items()}
    v["E·I"] = float(EI)
    g = fi["general"]
    for sym, f in g["derives"]:
        v[sym] = F.evaluer(f, v)
    for q in g["reactions"]:
        v[q["sym"]] = F.evaluer(q["f"], v)
    return v


def applicable(q: Dict, v: Dict[str, float]) -> bool:
    return q["si"] is None or F.evaluer(q["si"], v) >= -1e-12 * max(1.0, abs(v.get("L", 1.0)))


def charges_de(fid: str, donnees: Dict[str, float]) -> Tuple[List[float], List[Dict]]:
    """(portées, charges) de la résolution générale pour une fiche à une travée."""
    fi = FICHES[fid]
    L = float(donnees["L"])
    if fi["charge"] == "P":
        return [L], [{"type": "P", "v": float(donnees["P"]), "a": float(donnees["a"])}]
    return [L], [{"type": "q", "v": float(donnees["q"]), "a": 0.0, "b": L}]


def _general(sol, genre: str, sym: str, x: Optional[float]) -> float:
    """La valeur de la résolution générale pour une grandeur de ce genre, en x."""
    app = {a["nom"]: a for a in sol.appuis}
    if genre == "R":
        return app[sym.split("_")[1]]["R"]
    if genre == "Me":
        return app[sym.split("_")[1]]["M"]
    e = sol.evaluer(x)
    fin = x >= sol.L
    if genre == "V":
        return e["V_g"] if fin else e["V_d"]
    if genre == "M":
        return e["M_g"] if fin else e["M_d"]
    if genre == "θ":
        return e["EIrot"] / sol.EI
    return e["EIf"] / sol.EI


def _echelle(fid: str, v: Dict[str, float], genre: str) -> float:
    """L'échelle d'une comparaison : la force (P ou q·L), × L pour un moment, × L²/E·I pour une rotation, × L³/E·I pour
    une flèche."""
    L = v["L"]
    Fo = abs(v["P"]) if "P" in v else abs(v["q"]) * L
    return Fo * {"F": 1.0, "M": L, "rot": L * L / v["E·I"], "w": L ** 3 / v["E·I"]}[GENRES[genre]]


def verifier(fid: str, donnees: Dict[str, float], EI: float, var: Optional[str] = None, points: int = 5) -> List[Dict]:
    """Chaque formule de la fiche (réactions, V, M, θ, w de chaque tronçon en ``points`` sections, valeurs remarquables
    et leurs positions, extremums) comparée à la résolution générale : [{nom, formule, valeur, generale, ecart, ok}].
    Un écart au-delà de TOL × l'échelle lève ErreurControle. La variante impose sa position de charge (centrée, au
    bout libre) : ses formules particulières ne valent que là."""
    fi = FICHES[fid]
    donnees = donnees_de_variante(fid, var, donnees)
    Ls, ch = charges_de(fid, donnees)
    sol = P.resoudre(fi["modele"], Ls, ch, EI)
    v = valeurs_de(fid, donnees, EI)
    out: List[Dict] = []

    # une charge vers le HAUT (négative) retourne les extremums : le « maximum » de la fiche est le minimum de la poutre
    renverse = (v.get("P", v.get("q", 0.0)) or 0.0) < 0
    inverse = {"M_max": "M_min", "M_min": "M_max", "w_max": "w_min", "w_min": "w_max"}

    def comparer(nom, f, genre, sym, x, valeur=None, ext=None):
        val = F.evaluer(f, dict(v, x=x if x is not None else 0.0)) if valeur is None else valeur
        if ext:
            ext = inverse[ext] if renverse else ext
            gen = {"M_max": sol.extremes["M_max"][0], "M_min": sol.extremes["M_min"][0], "w_max": sol.extremes["EIf_max"][0] / EI,
                   "w_min": sol.extremes["EIf_min"][0] / EI}[ext]
        else:
            gen = _general(sol, genre, sym, x)
        ech = _echelle(fid, v, genre)
        ecart = abs(val - gen)
        out.append({"nom": nom, "formule": f, "valeur": val, "generale": gen, "ecart": ecart, "ok": ecart <= TOL * ech})

    g = fi["general"]
    groupes = [g["reactions"], g["remarquables"]]
    var = variante(fid, var)
    if var in fi["particulier"]:
        groupes.append(fi["particulier"][var][1])
    for grp in groupes:
        for q in grp:
            if not applicable(q, v):
                continue
            x = F.evaluer(q["x"], v) if q["x"] else (0.0 if q["sym"].endswith("_A") else sol.L)
            comparer(q["sym"], q["f"], q["genre"], q["sym"], x)
            if q["ext"]:
                comparer(f"{q['sym']} (extremum)", q["f"], q["genre"], q["sym"], x, ext=q["ext"])
    for t in g["troncons"]:
        x0, x1 = F.evaluer(t["de"], v), F.evaluer(t["a"], v)
        if x1 - x0 <= 1e-9 * max(1.0, sol.L):            # un tronçon vide (la charge au bout libre d'une console)
            continue
        for k in range(points):
            x = x0 + (x1 - x0) * (k + 0.5) / points
            for genre in ("V", "M", "θ", "w"):
                comparer(f"{genre}(x) tronçon {t['nom']}, x = {exacte(x)}", t[genre], genre, "", x)
    faux = [c for c in out if not c["ok"]]
    if faux:
        raise ErreurControle(f"fiche {fid} : formule ≠ résolution générale — "
                             + " ; ".join(f"{c['nom']} : {exacte(c['valeur'])} ≠ {exacte(c['generale'])}" for c in faux[:4]))
    return out


def exemple(fid: str, var: Optional[str], EI: float) -> Dict:
    """L'exemple numérique d'une fiche : ses données, la résolution générale (pour les diagrammes), chaque grandeur
    évaluée par SA formule (réactions, tronçons aux bornes, valeurs remarquables applicables) — après ``verifier``."""
    fi = FICHES[fid]
    var = variante(fid, var)
    donnees = dict(fi["exemples"][var])
    verifier(fid, donnees, EI, var)
    Ls, ch = charges_de(fid, donnees)
    sol = P.resoudre(fi["modele"], Ls, ch, EI)
    v = valeurs_de(fid, donnees, EI)
    g = fi["general"]
    lignes = []
    grp = list(fi["particulier"][var][1]) if var in fi["particulier"] else list(g["reactions"]) + list(g["remarquables"])
    for q in grp:
        if not applicable(q, v):
            continue
        x = F.evaluer(q["x"], v) if q["x"] else None
        lignes.append(dict(q, valeur=F.evaluer(q["f"], dict(v, x=x if x is not None else 0.0)), x_val=x))
    return {"fiche": fid, "var": var, "donnees": donnees, "variables": v, "sol": sol, "lignes": lignes, "charges": ch, "portees": Ls}


# ================================================================================================ les poutres continues
def continue_egales(n: int) -> Dict:
    """Poutre continue de ``n`` travées ÉGALES (portée L), E·I constant, charge uniforme q sur TOUTES les travées — les
    coefficients EXACTS, en fractions, de q·L (réactions, efforts tranchants), q·L² (moments) et L (positions) :

        trois moments, travées égales : M_{i−1} + 4·M_i + M_{i+1} = −q·L²/2, M_0 = M_n = 0 (appuis de rive) ;
        travée j : V_g = q·L/2 + (M_d − M_g)/L, V_d = V_g − q·L ; R_i = V_g,i+1 − V_d,i ;
        moment maximal en travée en x_0 = V_g/q : M_t = M_g + V_g²/(2·q).

    Les flèches maximales par travée (coefficient de q·L⁴/E·I et position) viennent de la résolution générale."""
    if n not in CONTINUES:
        raise ValueError(f"de 2 à 5 travées égales : {n}")
    m = n - 1
    # élimination de Gauss (matrice tridiagonale 4 sur la diagonale, 1 à côté), en nombres rationnels
    diag = [Fraction(4)] * m
    sec = [Fraction(-1, 2)] * m
    for i in range(1, m):
        f = Fraction(1) / diag[i - 1]
        diag[i] -= f
        sec[i] -= f * sec[i - 1]
    Mi = [Fraction(0)] * m
    for i in range(m - 1, -1, -1):
        Mi[i] = (sec[i] - (Mi[i + 1] if i < m - 1 else 0)) / diag[i]
    M = [Fraction(0)] + Mi + [Fraction(0)]
    Vg = [Fraction(1, 2) + (M[j + 1] - M[j]) for j in range(n)]
    Vd = [x - 1 for x in Vg]
    R = [Vg[0]] + [Vg[j + 1] - Vd[j] for j in range(n - 1)] + [-Vd[-1]]
    Mt = [(M[j] + Vg[j] ** 2 / 2, Vg[j]) for j in range(n)]
    sol = P.resoudre("continue", [1.0] * n, [{"type": "q", "v": 1.0, "a": 0.0, "b": float(n)}], 1.0)
    w = [(tt["f_max"][0], tt["f_max"][1] - j) for j, tt in enumerate(sol.extremes["travees"])]
    # contrôles exacts : Σ R = n·q·L ; moments par rapport à A : Σ R_i·i·L = q·(n·L)²/2 ; et l'équation de chaque appui
    eq = all(M[i - 1] + 4 * M[i] + M[i + 1] == Fraction(-1, 2) for i in range(1, n))
    if sum(R) != n or sum(r * i for i, r in enumerate(R)) != Fraction(n * n, 2) or not eq:
        raise ErreurControle(f"poutre continue de {n} travées : coefficients incohérents")
    return {"n": n, "M": M, "R": R, "Vg": Vg, "Vd": Vd, "Mt": Mt, "w": w}


def exemple_continue(n: int, q: float, L: float, EI: float) -> Dict:
    """L'exemple d'une fiche de poutre continue à travées égales : la résolution générale (rdm/poutres) et les
    coefficients exacts, COMPARÉS — réactions, moments sur appuis, moments maximaux en travée ; un écart lève
    ErreurControle."""
    c = continue_egales(n)
    sol = P.resoudre("continue", [L] * n, [{"type": "q", "v": q, "a": 0.0, "b": n * L}], EI)
    ech_F, ech_M = abs(q) * L, abs(q) * L * L
    faux = []
    for i, a in enumerate(sol.appuis):
        if abs(a["R"] - float(c["R"][i]) * q * L) > TOL * ech_F:
            faux.append(f"R_{a['nom']}")
        if abs(a["M"] - float(c["M"][i]) * q * L * L) > TOL * ech_M:
            faux.append(f"M_{a['nom']}")
    for j, tt in enumerate(sol.extremes["travees"]):
        if abs(tt["M_max"][0] - float(c["Mt"][j][0]) * q * L * L) > TOL * ech_M:
            faux.append(f"M_t,{j + 1}")
    if faux:
        raise ErreurControle(f"poutre continue de {n} travées : coefficients ≠ résolution générale ({', '.join(faux)})")
    return {"coef": c, "sol": sol, "q": q, "L": L, "EI": EI}


# formules par travée d'une poutre continue (x depuis l'appui de gauche de la travée ; M_g, M_d : moments sur ses appuis)
TRAVEE_CONTINUE = {
    "V": "V_g − q·x",
    "M": "M_g + V_g·x − q·x²/2",
    "θ": "(q·(L³ − 6·L·x² + 4·x³)/24 + M_g·(2·L² − 6·L·x + 3·x²)/(6·L) + M_d·(L² − 3·x²)/(6·L))/(E·I)",
    "w": "(q·x·(L³ − 2·L·x² + x³)/24 + M_g·x·(L − x)·(2·L − x)/(6·L) + M_d·x·(L² − x²)/(6·L))/(E·I)",
    "V_g": "q·L/2 + (M_d − M_g)/L",
}
# (écrites pour l'appui B, entre les travées 1 et 2 ; de même à chaque appui intermédiaire — rdm/poutres.resoudre les pose)
TROIS_MOMENTS = "M_A·L_1 + 2·M_B·(L_1 + L_2) + M_C·L_2 = −6·(E·I·ω_B,1 + E·I·ω_A,2)"
TROIS_MOMENTS_EGALES = "M_A + 4·M_B + M_C = −q·L²/2"

# ================================================================================================ la méthode générale
# la travée isostatique (sur deux appuis) : réaction en A et rotations aux appuis, multipliées par E·I — les formules de
# rotations_formulaire (rdm/poutres.py), écrites ici pour l'écran ; tests/test_rdm_formulaire.py les évalue contre elle
ROTATIONS = (
    ("q sur toute la travée", "q", "q·L/2", "q·L³/24", "q·L³/24"),
    ("P en a (b = L − a)", "P", "P·b/L", "P·a·b·(L + b)/(6·L)", "P·a·b·(L + a)/(6·L)"),
    ("couple C en a (horaire)", "C", "−C/L", "C·(3·b² − L²)/(6·L)", "C·(L² − 3·a²)/(6·L)"),
    ("triangle 0 → q sur toute la travée", "tri", "q·L/6", "7·q·L³/360", "8·q·L³/360"),
)
# l'exemple de la méthode générale : deux travées INÉGALES sous charge uniforme (M_A = M_C = 0)
GENERALE = (
    Q("M_B", "moment sur l'appui B (trois moments, M_A = M_C = 0)", "−q·(L_1³ + L_2³)/(8·(L_1 + L_2))", "Me"),
    Q("R_A", "réaction en A", "q·L_1/2 + M_B/L_1", "R"),
    Q("R_B", "réaction en B", "q·(L_1 + L_2)/2 − M_B/L_1 − M_B/L_2", "R"),
    Q("R_C", "réaction en C", "q·L_2/2 + M_B/L_2", "R"),
)


def exemple_generale(EI: float) -> Dict:
    """L'exemple de la méthode générale (deux travées inégales) : chaque grandeur par SA formule, comparée à la
    résolution générale (un écart lève ErreurControle)."""
    d = dict(FICHES["generale"]["exemples"][""])
    q, L1, L2 = d["q"], d["L_1"], d["L_2"]
    sol = P.resoudre("continue", [L1, L2], [{"type": "q", "v": q, "a": 0.0, "b": L1 + L2}], EI)
    app = {a["nom"]: a for a in sol.appuis}
    v = dict(d, **{"E·I": EI})
    lignes = []
    for g in GENERALE:
        val = F.evaluer(g["f"], v)
        v[g["sym"]] = val
        gen = app[g["sym"][2:]]["M" if g["genre"] == "Me" else "R"]
        if abs(val - gen) > TOL * abs(q) * (L1 + L2) * (L1 + L2 if g["genre"] == "Me" else 1.0):
            raise ErreurControle(f"méthode générale : {g['sym']} = {exacte(val)} ≠ {exacte(gen)}")
        lignes.append(dict(g, valeur=val, x_val=None))
    return {"donnees": d, "variables": v, "sol": sol, "lignes": lignes, "equation": sol.equations[0]}
