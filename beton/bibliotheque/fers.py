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
  résistance de calcul à l'ELU, SOUS RÉSERVE D'UN ANCRAGE SUFFISANT (la longueur d'ancrage se vérifie dans l'outil
  « Ancrages » de la Bibliothèque Béton armé : l'écran y renvoie, le diamètre choisi) ; N_ser = A_s · f_yk / 1,5 — la
  valeur ADMISSIBLE de la méthode du BUREAU pour les armatures (« coefficient acier ELS » des modules Poutre, Dalle et
  Prédalle, ``beton/donnees/consultation.GAMMA_S_BUREAU``, sur des efforts de SERVICE) : le 1,5 porte sur f_yk, PAS sur
  N_Rd (N_Rd / 1,5 = A_s · f_yk / 1,725 n'est pas la règle du bureau pour les armatures) ; N_k = A_s · f_yk — la valeur CARACTÉRISTIQUE,
  sans coefficient partiel, jamais un seuil. Aucune conversion de l'une à l'autre. A_s = π · Ø²/4
  (``beton/armatures/tableau.aire``).
- La barre SEULE (révision du 02/12/2026) : ni longueur d'ancrage, ni cisaillement d'un joint de reprise — ce sont des
  vérifications du béton armé, pas de la barre (l'ancienne part de la barre au joint, EN 1992-1-1 §6.2.5, a quitté le
  dépôt avec ``beton/bibliotheque/interface.py`` ; l'historique la garde).
Bibliothèque standard seule.
"""
import math
from typing import Dict, Optional

from beton import refus as RF
from beton.armatures import tableau as T
from beton.bibliotheque import aciers as SA
from beton.donnees import consultation as K
from beton.donnees import ec2 as EC

RIVA = "Riva Acier, « Aciers pour béton armé soudables en barres à verrous », édition 04/2021"
QUALIROUTES = "SPW, memento technique Qualiroutes 4.24 « Armatures pour béton armé », décembre 2020"
# les documents publics (vérifiés le 02/12/2026 : ils répondent)
RIVA_URL = "https://www.rivagroup.com/items/430/allegati/3/AciersPourBetonArmeSoudablesEnBarresAVerrous_RivaAcier.pdf"
QUALIROUTES_URL = ("https://infrastructures.wallonie.be/files/PDF/POUVOIR%20LOCAL/1-ROUTES/1-2-Qualite-et-construction/"
                   "1-2-2-Produits-Qualliroutes/mementos/Mementos%202020-2021/memo_4_24_2020_TS_A4.pdf")
# (clé, nom, f_yk, norme, ce que la nuance est pour l'EN 1992-1-1, sources)
NUANCES = {
    "BE500S": {"nom": "BE 500 S", "fyk": 500, "norme": "NBN A 24-302", "classe": "B",
               "ec2": "B500 classe B (haute ductilité)",
               "produit": "barre à verrous soudable, haute ductilité",
               "sources": (f"{RIVA}, p. 2 et 3 : R_e,réel 500 MPa, R_m,réel 550 MPa, R_m/R_e ≥ 1,08 (caractéristique), A_gt ≥ 5,0 % ; "
                           f"{QUALIROUTES}, p. 4 : BE 500 S = acier à haute ductilité, profil « 2 ou 4 chants »",)},
    "B400": {"nom": "B400", "fyk": 400, "norme": "EN 1992-1-1 (annexe C)", "classe": None,
             "ec2": "B400 (la nuance des calculs en béton armé du site)",
             "produit": "nuance B400 — désignation belge non sourcée (À confirmer)",
             "sources": ("EN 1992-1-1:2004 §3.2.2 et annexe C",)},
}
NUANCE_DEFAUT = "BE500S"
# ce que Riva publie pour BE 500 S (p. 2 à 4) — gardé pour le contrôle et la fiche
RIVA_BE500S = {"Re": 500.0, "Rm": 550.0, "k_carac": 1.08, "k_min": 1.05, "Agt": 5.0, "A5d_min": 14.0, "A10d_min": 10.0,
               "diametres": (8, 10, 12, 14, 16, 20, 25, 28, 32, 40)}
DIAMETRES = T.DIAMETRES                 # 6 à 40 mm : le tableau des armatures du bureau
DIAMETRE_DEFAUT = 16
GAMMA_S = EC.GAMMA_S                    # 1,15 — ELU
GAMMA_S_BUREAU = K.GAMMA_S_BUREAU       # 1,5 — « coefficient acier ELS » de la méthode du bureau
REGLE_BUREAU = ("règle du bureau pour les armatures (« coefficient acier ELS » de la poutre, de la dalle et de la prédalle) : "
                "f_yk / 1,5, comparée à l'effort de service")
# LE DOMAINE de cette règle pour un fer (03/12/2026, accord du propriétaire : la valeur ne change pas, sa limite s'écrit).
# N_adm = A_s · f_yk / 1,5 et N_Rd = A_s · f_yk / γ_s : vérifier N_ser ≤ N_adm ne couvre l'ELU (N_Ed ≤ N_Rd) que si
# N_Ed / N_ser ≤ 1,5 / γ_s = 1,304. Au-delà, la règle admet trop d'effort de service : (N_Ed / N_ser) / 1,304 − 1, soit
# 3,5 % avec des actions permanentes seules (γ_G = 1,35) et 15 % avec des actions variables seules (γ_Q = 1,5). À l'ELS,
# f_yk / 1,5 reste sous 0,8 · f_yk (EN 1992-1-1 §7.2(5), k_3 recommandé). γ_G et γ_Q : copies NOMMÉES de l'EN 1990
# (tableau A1.2(B)), que tests/test_barres_resistance_moteur.py lie à celles de acier/tiges.py et de bois/poutre/donnees.py.
GAMMA_G_ELU, GAMMA_Q_ELU = 1.35, 1.5
RAPPORT_LIMITE_BUREAU = GAMMA_S_BUREAU / GAMMA_S        # 1,304 : le plus grand rapport ELU / service que la règle couvre
DOMAINE_BUREAU = ("ne couvre l'ELU que si l'effort ELU ne dépasse pas 1,30 fois l'effort de service (1,5 / γ_s) ; au-delà elle "
                  "admet trop d'effort de service : 3,5 % avec des actions permanentes seules (1,35), 15 % avec des actions "
                  "variables seules (1,5)")


def exces_bureau(rapport_elu_service: float) -> float:
    """Ce que la règle du bureau admet DE TROP en effort de service quand l'effort ELU vaut ``rapport_elu_service`` fois
    l'effort de service (0 si la règle couvre l'ELU) : 0,035 à 1,35 ; 0,15 à 1,5."""
    return max(0.0, rapport_elu_service / RAPPORT_LIMITE_BUREAU - 1.0)

# Ce que la fiche cite, document par document : (organisme, document, édition, ce qui y est lu, lien). Les normes sont des
# textes payants (NBN) : aucun lien.
DOCUMENTS = {
    "BE500S": (
        {"organisme": "NBN", "document": "NBN A 24-302, barres à verrous soudables BE 500 S", "edition": "",
         "lieu": "la nuance belge (certification BENOR)", "url": None},
        {"organisme": "Riva Acier", "document": "« Aciers pour béton armé soudables en barres à verrous »", "edition": "édition 04/2021",
         "lieu": "p. 2 et 3 : R_e 500 MPa, R_m 550 MPa, R_m/R_e ≥ 1,08, A_gt ≥ 5 % ; gamme des diamètres", "url": RIVA_URL},
        {"organisme": "SPW (Wallonie)", "document": "memento technique Qualiroutes 4.24 « Armatures pour béton armé »",
         "edition": "décembre 2020", "lieu": "p. 4 : BE 500 S, acier à haute ductilité", "url": QUALIROUTES_URL},
    ),
    "B400": (),
    "commun": (
        {"organisme": "NBN (CEN)", "document": "NBN EN 1992-1-1, calcul des structures en béton", "edition": "2004, et son annexe nationale (ANB)",
         "lieu": "§3.2.2 (f_yk) ; tableau 2.1N (γ_s = 1,15) ; annexe C (classe de ductilité B)", "url": None},
    ),
}


def nuance(cle: str) -> Dict:
    if cle not in NUANCES:
        raise ValueError(f"nuance inconnue : {RF.repete(cle)} ({', '.join(NUANCES)})")
    return NUANCES[cle]


def traction(d: float, cle_nuance: str) -> Dict:
    """La barre Ø ``d`` (mm) de la nuance ``cle_nuance`` en traction : A_s, f_yk, f_yd, N_Rd (ELU, sous réserve d'un ancrage
    suffisant), N_ser (admissible du bureau, sur un effort de service) et N_k (caractéristique, jamais un seuil), kN ; et
    le DOMAINE de N_ser : l'effort de service que l'ELU admet avec des actions permanentes seules (N_Rd / 1,35) et avec des
    actions variables seules (N_Rd / 1,5), tous deux SOUS N_ser."""
    n = nuance(cle_nuance)
    As = T.aire(d)
    fyk = float(n["fyk"])
    fyd = fyk / GAMMA_S
    N_Rd = As * fyd / 1000.0
    return {"d": float(d), "As": As, "fyk": fyk, "fyd": fyd, "gamma_s": GAMMA_S, "N_Rd": N_Rd,
            "gamma_s_bureau": GAMMA_S_BUREAU, "f_bureau": fyk / GAMMA_S_BUREAU, "N_ser": As * fyk / GAMMA_S_BUREAU / 1000.0,
            "rapport_limite_bureau": RAPPORT_LIMITE_BUREAU, "N_ser_elu_G": N_Rd / GAMMA_G_ELU, "N_ser_elu_Q": N_Rd / GAMMA_Q_ELU,
            "N_k": As * fyk / 1000.0,
            "dans_gamme_riva": (cle_nuance == "BE500S" and int(d) in RIVA_BE500S["diametres"])}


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
