# -*- coding: utf-8 -*-
"""Les TIGES FILETÉES de la Bibliothèque Acier (rubrique « Résistance des barres », docs/site/BIBLIOTHEQUES.md § 2.3,
révision du 01/12/2026) : le moteur de la famille « Tige filetée » — l'écran (api_web/biblio_barres.py) CHOISIT parmi ce
que ce fichier nomme, COMPOSE ses phrases et FORMATE ses nombres.

1. La GÉOMÉTRIE du filetage métrique ISO à pas gros, calculée (rien n'est recopié d'une table de sections) :
     H  = (√3 / 2) · P                       hauteur du triangle générateur (profil à 60°)
     d₂ = d − 0,75 · H  = d − 0,649519 · P   diamètre sur flancs
     d₁ = d − 1,25 · H  = d − 1,082532 · P   diamètre intérieur de base
     d₃ = d₁ − H / 6    = d − 1,226869 · P   diamètre à fond de filet de la vis
     A_s = π/4 · ((d₂ + d₃) / 2)²            section résistante (EN ISO 898-1), arrondie à TROIS CHIFFRES SIGNIFICATIFS,
                                             la présentation des sections nominales de l'EN ISO 898-1
   Le pas P : celui de la bibliothèque des boulons (``acier/boulonnerie.PAS``, M12 à M36) et, pour les diamètres qu'elle
   n'a pas (M8, M10, M14, M18, M33), le pas gros que DEUX tables publiées donnent identique (relevé du 01/12/2026, hors
   dépôt : bd-warehouse 0.4.0, désignations « M8-1.25 » … ; BOSL2, table ``ISO_thread``, colonne « coarse »).
   Les A_s ainsi calculées redonnent EXACTEMENT celles de ``acier/donnees/bibliotheques.json`` (M12 à M36) et celles de
   deux tables publiées (blue-prints 0.8.0, ``BoltSize`` ; eurocodepy 2027.0.13, ``Bolts.Diameters.Athread``) pour les
   treize diamètres : tests/test_barres_resistance_moteur.py.
2. Les CLASSES de qualité du tableau 3.1 de l'EN 1993-1-8:2005 (4.6, 4.8, 5.6, 5.8, 6.8, 8.8, 10.9) : f_ub et f_yb lus
   dans la DÉSIGNATION (EN ISO 898-1 : le premier nombre est le centième de R_m,nom, le second dix fois le rapport
   R_eL,nom / R_m,nom) — la règle redonne les sept lignes du tableau 3.1 et les quatre classes de bibliotheques.json.
   α_v (plan de cisaillement dans le filetage) : 0,6 pour 4.6, 5.6, 8.8 ; 0,5 pour 4.8, 5.8, 6.8, 10.9 (tableau 3.4).
3. Les RÉSISTANCES (tableau 3.4, γ_M2 de l'ANB) par les fonctions des moteurs d'assemblage (``acier/resistances``,
   NON modifié) : F_t,Rd = 0,9·f_ub·A_s/γ_M2 ; F_v,Rd = α_v·f_ub·A_s/γ_M2 par plan. Une tige est filetée sur toute sa
   longueur : son plan de cisaillement traverse TOUJOURS le filetage (A_s, α_v de la classe). Le filetage (§3.6.1(3)) :
   roulé selon les normes de référence du groupe 4, ou taillé conforme à l'EN 1090 — les valeurs du tableau ; taillé NON
   conforme — × 0,85.
4. L'APPLICABILITÉ de la méthode (assemblage acier–acier) : la classe, le filetage, le plan de cisaillement, les trous
   à jeu normal (§3.6.1(4)), le domaine (un ancrage dans le béton relève de l'EN 1992-4 et de l'évaluation technique du
   produit, pas du tableau 3.4).
5. La VÉRIFICATION d'une tige (F_v,Ed, F_t,Ed par tige, même combinaison ELU) : celle des boulons, ``boulonnerie.verifier``
   (trois contrôles, en attente tant qu'un effort manque) — une source.
6. Les AUTRES BASES, rendues par ``resistances`` à côté des résistances de calcul (révision du 02/12/2026) :
   - la valeur CARACTÉRISTIQUE, sans coefficient partiel : la formule du tableau 3.4 avec γ_M2 = 1 (F_t,Rk = 0,9·f_ub·A_s,
     F_v,Rk = α_v·f_ub·A_s, le facteur du filetage compris) — elle se lit dans le détail, JAMAIS comme un seuil : comparer
     un effort de service à F_Rk ne laisse aucune marge ;
   - la valeur ADMISSIBLE DU BUREAU : la règle des boulons et des chevilles de la vérification à l'ELS du module
     Garde-corps (docs/acier/GARDE_CORPS.md § 3 : « résistances de calcul / γ_F », γ_F = 1,5 ; la Cornière fait de même :
     R_ELU = 1,5·R pour ses chevilles) — F_adm = F_Rd / γ_F, à comparer à un effort de SERVICE par tige. Elle équivaut à
     vérifier γ_F·F_ser ≤ F_Rd : EXACTE quand l'effort ELU vaut 1,5 fois l'effort de service (actions variables seules,
     γ_Q = 1,5), du côté sûr quand une action permanente DÉFAVORABLE y participe (γ_G = 1,35 < 1,5), NON CONSERVATIVE
     quand une action permanente FAVORABLE réduit l'effort (γ_G,inf = 1,0 : un soulèvement retenu par le poids propre). Ce
     n'est pas une conversion générale de l'ELU à l'ELS.

L'inox (EN ISO 3506, EN 1993-1-4) n'a AUCUNE capacité ici : ni ses valeurs ni les règles de l'EN 1993-1-4 et de son
annexe nationale ne sont vérifiées dans le site (``INOX`` : « À confirmer »). Bibliothèque standard seule.
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional

from acier import ecriture as ECR
from acier import boulonnerie as BO
from acier import resistances as RS

# ================================================================================================ 1 · la géométrie
FILETAGE_ISO = "filetage métrique ISO à pas gros"
# le pas gros des diamètres que la bibliothèque des boulons n'a pas — deux tables publiées concordantes (en-tête)
PAS_EN_PLUS = {8: 1.25, 10: 1.5, 14: 2.0, 18: 2.5, 33: 3.5}
# (écrite sans tiret bas : elle s'affiche, et l'écran lirait « ISO_thread » comme un indice)
SOURCE_PAS_PLUS = ("pas gros ISO (ISO 261) : deux tables publiées concordantes, relevé du 01/12/2026 — bd-warehouse 0.4.0 "
                   "(désignations « M8-1.25 » …) et BOSL2 (table des pas gros de screws.scad)")
PAS = {**BO.PAS, **PAS_EN_PLUS}
DIAMETRES = tuple(sorted(PAS))                 # 8 à 36 mm
CHIFFRES_A_S = 3                               # A_s nominale : trois chiffres significatifs (EN ISO 898-1)
SOURCE_A_S = ("A_s = π/4 · ((d₂ + d₃)/2)² (EN ISO 898-1), arrondie à trois chiffres significatifs — redonne "
              "acier/donnees/bibliotheques.json (M12 à M36) et deux tables publiées (blue-prints 0.8.0, eurocodepy 2027.0.13)")


def designation(d: int) -> str:
    """« M16 »."""
    return f"M{int(d)}"


def diametre(nom: str) -> int:
    """« M16 » (ou « m16 », « 16 ») → 16 ; ValueError hors de la gamme."""
    s = str(nom).strip().upper().lstrip("M").strip()
    try:
        d = int(s)
    except ValueError:
        raise ValueError(f"tige inconnue : {ECR.repete(nom)}")
    if d not in PAS:
        raise ValueError(f"tige inconnue : {ECR.repete(nom)} (M{DIAMETRES[0]} à M{DIAMETRES[-1]})")
    return d


def _trois_chiffres(x: float, n: Optional[int] = None) -> float:
    """``x`` arrondi à ``n`` chiffres significatifs (``CHIFFRES_A_S`` par défaut, lu à l'appel), la moitié vers le haut,
    sur sa valeur décimale exacte."""
    n = CHIFFRES_A_S if n is None else n
    e = math.floor(math.log10(abs(x))) - n + 1
    q = Decimal(1).scaleb(e)
    return float(Decimal(x).quantize(q, rounding=ROUND_HALF_UP))


def geometrie(d: int) -> Dict:
    """La géométrie du filetage de la tige M``d`` : d, P, H, d₂, d₁, d₃, d_s = (d₂ + d₃)/2, A_s exacte et nominale,
    A (section du diamètre nominal, pour mémoire). mm, mm²."""
    if d not in PAS:
        raise ValueError(f"tige M{d} : diamètre hors de la gamme (M{DIAMETRES[0]} à M{DIAMETRES[-1]})")
    P = PAS[d]
    H = math.sqrt(3.0) / 2.0 * P
    d2 = d - 0.75 * H
    d1 = d - 1.25 * H
    d3 = d1 - H / 6.0
    ds = (d2 + d3) / 2.0
    As_exacte = math.pi / 4.0 * ds * ds
    return {"d": float(d), "P": P, "H": H, "d2": d2, "d1": d1, "d3": d3, "ds": ds, "As_exacte": As_exacte,
            "As": _trois_chiffres(As_exacte), "A": math.pi * d * d / 4.0,
            "source_pas": (BO.SOURCE_DEUX if d in BO.PAS else SOURCE_PAS_PLUS)}


# ================================================================================================ 2 · les classes
CLASSES = ("4.6", "4.8", "5.6", "5.8", "6.8", "8.8", "10.9")      # EN 1993-1-8:2005, tableau 3.1
# la note du tableau 3.1 permet à une annexe nationale d'exclure des classes : celles que la bibliothèque des assemblages
# n'avait pas, dont l'admission par l'ANB belge n'est pas relue (« À confirmer »)
CLASSES_ANB_A_CONFIRMER = ("4.8", "5.8", "6.8")
# α_v, plan de cisaillement dans le filetage (tableau 3.4) ; dans la tige lisse, 0,6 pour toute classe (sans objet ici :
# une tige filetée n'a pas de tige lisse)
ALPHA_V = {"4.6": 0.6, "5.6": 0.6, "8.8": 0.6, "4.8": 0.5, "5.8": 0.5, "6.8": 0.5, "10.9": 0.5}
SOURCE_CLASSES = ("f_ub et f_yb : la désignation de la classe (EN ISO 898-1 : f_ub = 100 × premier nombre, f_yb = f_ub × second "
                  "nombre / 10), soit le tableau 3.1 de l'EN 1993-1-8:2005 ; α_v : tableau 3.4")


def f_ub(classe: str) -> float:
    """Résistance ultime nominale (MPa) : cent fois le premier nombre de la classe (« 8.8 » → 800)."""
    if classe not in CLASSES:
        raise ValueError(f"classe inconnue : {ECR.repete(classe)} ({', '.join(CLASSES)})")
    return 100.0 * int(classe.split(".")[0])


def f_yb(classe: str) -> float:
    """Limite d'élasticité nominale (MPa) : f_ub × le second nombre / 10 (« 8.8 » → 640)."""
    return f_ub(classe) * int(classe.split(".")[1]) / 10.0


def alpha_v(classe: str) -> float:
    if classe not in ALPHA_V:
        raise ValueError(f"classe inconnue : {ECR.repete(classe)}")
    return ALPHA_V[classe]


# ================================================================================================ 3 · le filetage, les résistances
# §3.6.1(3) : (clé, libellé court, facteur, ce que dit la règle)
K_TAILLE_NON_CONFORME = 0.85
FILETAGES = {
    "roule": ("roulé", 1.0, "filet roulé, tige conforme aux normes de référence du groupe 4 (§1.2.4) : valeurs du tableau 3.4"),
    "taille": ("taillé · EN 1090", 1.0, "filet taillé conforme à l'EN 1090 : valeurs du tableau 3.4"),
    "non_conforme": ("taillé · non conforme", K_TAILLE_NON_CONFORME,
                     "filet taillé NON conforme à l'EN 1090 : valeurs du tableau 3.4 multipliées par 0,85"),
}
FILETAGE_DEFAUT = "roule"
SOURCE_FILETAGE = "EN 1993-1-8:2005 §3.6.1(3)"


def facteur_filetage(filetage: str) -> float:
    if filetage not in FILETAGES:
        raise ValueError(f"filetage inconnu : {ECR.repete(filetage)} ({', '.join(FILETAGES)})")
    return FILETAGES[filetage][1]


# la règle du BUREAU pour les boulons et les chevilles (point 6 de l'en-tête) : F_adm = F_Rd / γ_F, sur des efforts de
# SERVICE — copie NOMMÉE de ``acier/garde_corps/membres.methode_defaut()["gamma_F"]`` (la lire ici chargerait tout le
# module Garde-corps) ; tests/test_barres_resistance_moteur.py les lie
GAMMA_F_BUREAU = 1.5
REGLE_BUREAU = ("règle du bureau pour les boulons et les chevilles (vérification à l'ELS du garde-corps et de la cornière) : "
                "résistance de calcul / γ_F, γ_F = 1,5, comparée à l'effort de service")
DOMAINE_BUREAU = ("valable si l'effort ELU ne dépasse pas 1,5 fois l'effort de service : exacte pour des actions variables seules, "
                  "du côté sûr avec des actions permanentes défavorables, non conservative quand une action permanente favorable "
                  "réduit l'effort (soulèvement retenu par le poids propre)")
# LE RAPPORT CALCULÉ (03/12/2026, accord du propriétaire). Le 1,5 est le plus grand rapport de l'effort ELU à l'effort de
# service quand toutes les actions sont défavorables. Calculé sur les charges de l'ouvrage, ce rapport vaut
# (γ_G · G + γ_Q · Q) / (G + Q) : de 1,35 (permanentes seules) à 1,5 (variables seules), 1,40 pour deux tiers de
# permanentes. F_Rd / rapport est alors EXACTEMENT la vérification ELU, et il peut remplacer 1,5. Sur une RÉSISTANCE
# seulement : diviser un EFFORT ELU par 1,5 pour revenir au service n'est pas du côté sûr (docs/validation/
# barres_refonte_2026-12-02.md, révision du 03/12/2026). γ_G et γ_Q : copies NOMMÉES de l'EN 1990 (tableau A1.2(B)), liées
# par tests/test_barres_resistance_moteur.py à celles de beton/bibliotheque/fers.py et de bois/poutre/donnees.py.
GAMMA_G_ELU, GAMMA_Q_ELU = 1.35, 1.5
PART_PERMANENTE_EXEMPLE = 2.0 / 3.0


def rapport_elu_service(part_permanente: float) -> float:
    """Le rapport de l'effort ELU à l'effort de service pour des actions toutes DÉFAVORABLES dont la part permanente est
    ``part_permanente`` (0 à 1) : (γ_G · G + γ_Q · Q) / (G + Q) — 1,5 sans permanente, 1,35 sans variable."""
    if not 0.0 <= part_permanente <= 1.0:
        raise ValueError(f"part permanente hors de [0 ; 1] : {ECR.repete(part_permanente)}")
    return GAMMA_G_ELU * part_permanente + GAMMA_Q_ELU * (1.0 - part_permanente)


RAPPORT_CALCULE = ("le rapport de l'effort ELU à l'effort de service, calculé sur les charges de l'ouvrage, peut remplacer 1,5 : "
                   "de 1,35 (actions permanentes seules) à 1,5 (actions variables seules), 1,40 pour deux tiers de permanentes")


def resistances(d: int, classe: str, filetage: str, gamma_M2: float) -> Dict:
    """F_t,Rd et F_v,Rd (kN, un plan de cisaillement, dans le filetage) de la tige M``d`` de classe ``classe`` —
    par les fonctions des moteurs d'assemblage (``acier/resistances``), le facteur du filetage (§3.6.1(3)) appliqué
    aux deux ; et leurs hypothèses. Les autres bases (point 6 de l'en-tête) : F_t,Rk et F_v,Rk (caractéristiques, γ = 1),
    F_t,adm et F_v,adm (admissibles du bureau, F_Rd / γ_F)."""
    g = geometrie(d)
    k = facteur_filetage(filetage)
    fub, av = f_ub(classe), alpha_v(classe)
    Ft0 = RS.Ft_Rd(fub, g["As"], gamma_M2)
    Fv0 = RS.Fv_Rd(av, fub, g["As"], gamma_M2)
    Ft_Rd, Fv_Rd = k * Ft0, k * Fv0
    return {"Ft_Rd": Ft_Rd, "Fv_Rd": Fv_Rd, "Ft_Rd_tableau": Ft0, "Fv_Rd_tableau": Fv0, "k_filetage": k,
            "alpha_v": av, "fub": fub, "fyb": f_yb(classe), "As": g["As"], "gamma_M2": gamma_M2, "filetage": filetage,
            "classe": classe, "d": d, "P": g["P"],
            "Ft_Rk": k * RS.Ft_Rd(fub, g["As"], 1.0), "Fv_Rk": k * RS.Fv_Rd(av, fub, g["As"], 1.0),
            "gamma_F_bureau": GAMMA_F_BUREAU, "Ft_adm": Ft_Rd / GAMMA_F_BUREAU, "Fv_adm": Fv_Rd / GAMMA_F_BUREAU}


# ================================================================================================ 4 · l'applicabilité
# (clé, état, texte) — état : « ok » (la méthode s'applique), « reduit » (elle s'applique, réduite), « verifier » (une
# condition que l'écran ne peut pas contrôler), « hors » (hors du domaine de la méthode)
def applicabilite(classe: str, filetage: str) -> List[Dict]:
    """Ce qui fait que le tableau 3.4 s'applique (ou non) à la tige choisie, pour un assemblage ACIER–ACIER — une ligne
    courte par condition, sa règle à part."""
    k = facteur_filetage(filetage)
    av = f"{alpha_v(classe):g}".replace(".", ",")
    texte_filet = {"roule": "filet roulé : valeurs du tableau 3.4", "taille": "filet taillé conforme à l'EN 1090 : valeurs du tableau 3.4",
                   "non_conforme": "filet taillé NON conforme à l'EN 1090 : valeurs × 0,85"}[filetage]
    return [
        {"cle": "classe", "etat": "ok", "texte": f"classe {classe} du tableau 3.1 (f_yb = {f_yb(classe):g}, f_ub = {f_ub(classe):g} MPa)",
         "regle": "§3.1.1, tableau 3.1"},
        {"cle": "filetage", "etat": "ok" if k == 1.0 else "reduit", "texte": texte_filet, "regle": "§3.6.1(3)"},
        {"cle": "plan", "etat": "ok", "texte": f"plan de cisaillement dans le filetage (tige filetée sur toute sa longueur) : A_s, α_v = {av}",
         "regle": "tableau 3.4"},
        {"cle": "trous", "etat": "verifier", "texte": "trous à jeu normal (EN 1090-2) : à vérifier sur l'assemblage", "regle": "§3.6.1(4)"},
        {"cle": "domaine", "etat": "hors", "texte": "ancrage dans le béton : hors de cette méthode — EN 1992-4 et l'ETA du produit",
         "regle": "EN 1992-4"},
    ]


# ================================================================================================ 5 · la vérification
def verifier(Fv_Ed: Optional[float], Ft_Ed: Optional[float], Fv_Rd: float, Ft_Rd: float) -> Dict:
    """Les trois contrôles du tableau 3.4 pour UNE tige (efforts par tige, kN, même combinaison ELU) : ceux des
    boulons, une source (``acier/boulonnerie.verifier``)."""
    return BO.verifier(Fv_Ed, Ft_Ed, Fv_Rd, Ft_Rd)


# ================================================================================================ l'inox : à confirmer
# Les classes de l'EN ISO 3506 (A2-70, A4-70, A4-80) : ni leurs valeurs, ni les règles de l'EN 1993-1-4 et de son annexe
# nationale ne sont vérifiées dans le site — aucune capacité (« À confirmer »), aucune valeur inventée.
# ================================================================================================ les références
# Ce que la fiche cite, document par document : (organisme, document, édition, ce qui y est lu, lien). Les normes sont des
# textes payants (NBN) : aucun lien ; les deux tables du pas gros sont nommées dans SOURCE_PAS_PLUS.
DOCUMENTS = (
    {"organisme": "NBN (CEN)", "document": "NBN EN 1993-1-8, calcul des assemblages", "edition": "2005 + AC:2009, et son annexe nationale (ANB)",
     "lieu": "tableau 3.1 (classes) ; tableau 3.4 (F_t,Rd, F_v,Rd, interaction) ; §3.6.1(3) (filetage) ; γ_M2 = 1,25 (ANB)", "url": None},
    {"organisme": "NBN (ISO)", "document": "NBN EN ISO 898-1, éléments de fixation en acier", "edition": "2013",
     "lieu": "désignation des classes (f_ub, f_yb) ; section résistante A_s = π/4·((d₂ + d₃)/2)²", "url": None},
    {"organisme": "ISO", "document": "ISO 261 et ISO 724, filetage métrique ISO", "edition": "",
     "lieu": "pas gros ; diamètres d₂ et d₃ du profil de base", "url": None},
)

INOX = ("A2-70", "A4-70", "A4-80")
RAISON_INOX = ("inox (EN ISO 3506) : les valeurs de f_yb et f_ub et les règles de l'EN 1993-1-4 et de son annexe nationale ne sont "
               "pas transcrites dans le site — À confirmer, aucune capacité")
