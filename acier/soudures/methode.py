# -*- coding: utf-8 -*-
"""Les textes de méthode, écrits une fois : l'onglet Méthode de l'écran et la
page 2 de la note les lisent ici."""
from typing import Dict, List

from acier import materiaux as MA
from acier.bibliotheques import DB, find
from acier.formats import F

from .affichage import nombre, saisie
from .criteres import (G_KG, GAMMA_F_EQUIV, GAMMA_M2, K_BUREAU, PLAFOND_COMPRESSION, SOURCE_PLAFOND, k_equivalent_eurocode,
                       tau_adm_bureau)

# L'équivalent Eurocode de la règle du bureau, CALCULÉ (jamais écrit en dur) : f_vw,d/γ_F avec la f_u de la table unique
# du site (acier/materiaux.py, NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a ; tableau 3.3 ANB : f_u constante de 3 à
# 100 mm — 360, 410, 470 N/mm² ; l'EN donnait 430 et 510 en S275 et S355) et le β_w de l'EN 1993-1-8, tableau 4.1.
T_FU = 10.0                   # une épaisseur de la bande 3 ≤ t ≤ 100 mm, où f_u ne change pas
NUANCES_EQUIV = ("S235", "S275", "S355")


def equivalent(nuance: str, g: float = G_KG) -> Dict[str, float]:
    """``criteres.k_equivalent_eurocode`` d'une nuance : f_u de 3 à 100 mm (tableau 3.3 ANB), β_w de la bibliothèque."""
    return k_equivalent_eurocode(MA.fu(nuance, T_FU), find(DB["aciers"], nuance)["bw"], GAMMA_M2, GAMMA_F_EQUIV, g)


def marge_bureau(nuance: str, g: float = G_KG) -> float:
    """De combien la règle du bureau (k·g/10, k = 100 kg/(mm·cm)) est plus sûre que l'équivalent Eurocode : 1 − τ_bureau/τ_EC."""
    return 1.0 - tau_adm_bureau(K_BUREAU, g) / equivalent(nuance, g)["tau_N_mm2"]


def _fr(x: float, nd: int = 1) -> str:
    """Un nombre des textes de méthode, à la française (``affichage.nombre``)."""
    return nombre(x, nd)


def _pour_cent(t: float) -> str:
    """Un pour cent des textes de méthode, à l'entier (« 29 % ») : un taux, pas une petite valeur calculée."""
    return f"{F(100.0 * t, 0)} %"


EQ = {n: equivalent(n) for n in NUANCES_EQUIV}

SECTIONS: List[Dict] = [
    {"titre": "Le cordon et sa gorge",
     "paragraphes": [
         "Un cordon d'angle est un segment de gorge a posé dans le dièdre de deux faces perpendiculaires. Il reçoit une "
         "force par unité de longueur f (N/mm) que le calcul décompose sur sa gorge selon la figure 4.5 de l'EN 1993-1-8 : "
         "σ⊥ normale au plan de gorge, τ⊥ dans la gorge en travers de l'axe, τ∥ dans la gorge le long de l'axe. Le plan de "
         "gorge passe par la racine et coupe l'angle droit en deux ; la géométrie du cordon (ses deux ailes) décide des "
         "signes, pas une règle de pouce : une force en travers dans le plan de joint et un arrachement donnent toutes deux "
         "|σ⊥| = |τ⊥| = f/(a·√2), mais ne se combinent pas de la même façon.",
         "Longueur efficace l_eff = l − 2a sans retours d'angle (§4.5.1) ; un cordon ne compte que si l_eff ≥ max(30 mm ; 6a) "
         "et a ≥ 3 mm (§4.5.2). Bout à bout à pénétration partielle : cordon de gorge égale à la pénétration (§4.7.2), gorge "
         "perpendiculaire à l'effort normal. En T, sans cordon de renfort, la soudure occupe la bande de pénétration dans "
         "l'épaisseur de la pièce, de la face à la racine (trois lignes de gorge, comme la pleine pénétration) ; une pénétration "
         "ne dépasse pas l'épaisseur (p ≤ t), et p = t d'une seule face est une pleine pénétration. Soudés d'une seule face, une pièce "
         "debout et un bout à bout comptent l'excentricité entre l'effort et le métal fondu (§4.12).",
         "Soudure discontinue : un cordon droit, un arc ou un pourtour peut être posé par tronçons (n tronçons de l mm, aux deux "
         "bouts et régulièrement entre ; sur un pourtour, régulièrement à partir du haut) — on n'est pas obligé de souder partout. "
         "Chaque tronçon est raccourci de a à chaque bout et doit respecter l − 2a ≥ max(30 mm ; 6a) ; un tronçon est exigé à "
         "chaque bout de la pièce (§4.3.2.2(4)) ; pas de soudure discontinue en ambiance corrosive (§4.3.2.2(1)), ambiance à "
         "confirmer. Les limites d'espacement de la fig. 4.1 (≤ min(200 mm ; 12 t en compression ou cisaillement ; 16 t en "
         "traction), t la plus mince des deux pièces) visent les éléments composés : au-delà, le détail est « à vérifier », pas "
         "« dépassé ». Une pénétration partielle par tronçons est une soudure bout à bout discontinue, que le §4.3.4 écarte : « à "
         "vérifier » ; elle est refusée quand elle traverse la pièce. Un secteur unique sur "
         "le pourtour d'un tube demande sa propre justification (excentricité locale, §4.12(2) ; la dispense du §4.12(3) vaut "
         "pour un cordon sur tout le pourtour). Un arc est intégré exactement (longueur r·Δ, centre et inertie en formes fermées) "
         "et son repère de gorge tourne avec lui ; le pourtour d'un tube est fait d'arcs et de côtés droits exacts. Une passe "
         "(cordons contigus soudés d'un trait) n'est raccourcie qu'à ses deux bouts libres (§4.5.1).",
     ]},
    {"titre": "Le groupe de cordons",
     "paragraphes": [
         "Les cordons sont traités comme des lignes d'aire a·dl (méthode élastique classique) : aire A_w, centre G, inerties "
         "I_x, I_y, I_xy et inertie polaire J des gorges. Les six composantes d'effort données au point de référence sont "
         "transportées en G ; la force par unité de longueur en un point d'un cordon de gorge a vaut "
         "f = a·[F/A_w + σ_flexion·e_z + (M_z/J)·e_z × GP], avec σ_flexion linéaire (axes quelconques, I_xy compris) et la "
         "torsion proportionnelle au rayon. Sur un segment, f varie linéairement : ses deux extrémités efficaces et son milieu "
         "suffisent ; sur un arc, le repère de gorge tourne : ses bouts, son milieu et le maximum intérieur de chaque critère "
         "sont cherchés. Le point le plus chargé gouverne. Des gorges différentes prennent des forces proportionnelles à leur "
         "gorge, à contrainte égale.",
     ]},
    {"titre": "Eurocode : EN 1993-1-8 §4.5.3",
     "paragraphes": [
         f"Méthode directionnelle (§4.5.3.2) : √(σ⊥² + 3·(τ⊥² + τ∥²)) ≤ fu/(βw·γM2) et, en traction, σ⊥ ≤ 0,9·fu/γM2, avec fu "
         "et βw de l'acier de référence du cordon — la pièce la plus faible (Tab. 4.1 : βw = 0,8 pour S235, 0,85 pour S275, 0,9 pour "
         f"S355, 1,0 pour S420 et S460) — et γM2 = {_fr(GAMMA_M2, 2)} (ANB belge). Les efforts sont des efforts de calcul (ELU).",
         "Le plafond σ⊥ ≤ 0,9·fu/γM2 est signé : " + SOURCE_PLAFOND + ". En compression, le critère combiné seul s'applique ; "
         "le contact réel entre les pièces relève de l'hypothèse de transfert. Option nommée, désactivée par défaut : "
         + PLAFOND_COMPRESSION + ".",
         "Méthode simplifiée (§4.5.3.3) : |f| ≤ F_w,Rd = f_vw,d·a avec f_vw,d = fu/(√3·βw·γM2), quelle que soit la direction de "
         "f. Toujours du côté sûr par rapport à la directionnelle ; proposée en option.",
         "Pleine pénétration (§4.7.1) : la soudure vaut la pièce la plus faible ; la pièce est vérifiée élastiquement "
         "(√(σ² + 3τ²) ≤ fy/γM0). Assemblage long par recouvrement (§4.11) : βLw,1 = 1,2 − 0,2·L_j/(150a) ≤ 1 quand L_j > 150a.",
     ]},
    {"titre": "Méthode ELS du bureau",
     "paragraphes": [
         f"Efforts de service, sans coefficient de charge. La résultante par unité de longueur est comparée à k·a avec "
         f"k = {saisie(K_BUREAU)} kg par mm de gorge et par cm de cordon par défaut, soit k·g/10 = {_fr(K_BUREAU * G_KG / 10)} N/mm² "
         f"sur la gorge (g = {_fr(G_KG, 2)} N/kg ; 10 N/kg en option). La page affiche à côté ce que l'Eurocode donne au même niveau "
         f"de service, f_vw,d/γ_F avec γ_F = {_fr(GAMMA_F_EQUIV)} : {_fr(EQ['S235']['tau_N_mm2'])} N/mm² pour le S235 "
         f"({_fr(EQ['S235']['k_kg_mm_cm'], 0)} kg/(mm·cm) à 9,81 N/kg, {_fr(equivalent('S235', 10.0)['k_kg_mm_cm'], 0)} à 10 N/kg), "
         f"{_fr(EQ['S275']['tau_N_mm2'])} pour le S275, {_fr(EQ['S355']['tau_N_mm2'])} pour le S355 (f_u de 3 à 100 mm, tableau 3.3 ANB : "
         f"{', '.join(saisie(MA.fu(n, T_FU)) for n in NUANCES_EQUIV)} N/mm²) — et un bouton pour prendre cette valeur. Sur du S235, la "
         f"règle du bureau ({_fr(tau_adm_bureau(K_BUREAU, G_KG))} N/mm² à {_fr(G_KG, 2)} N/kg) est plus sûre de "
         f"{_pour_cent(marge_bureau('S235'))} ; sur du S355, de {_pour_cent(marge_bureau('S355'))}.",
         "Les deux méthodes ne se comparent qu'à efforts égaux : la carte résultat donne le taux selon l'autre méthode avec "
         "les mêmes efforts, à titre indicatif ; le bureau décide de la nature des efforts qu'il saisit.",
     ]},
    {"titre": "Ce que la vérification ne couvre pas",
     "paragraphes": [
         "Le composant vérifié est la gorge des cordons. Pas de fatigue, pas d'aciers au-delà du S460 ni d'inoxydable, pas de "
         "répartition plastique entre cordons, pas de vérification des pièces assemblées hors du bout à bout à pleine pénétration "
         "(la pièce, la platine, les ancrages et leur support sont à vérifier par ailleurs), pas de groupe non coplanaire, "
         "pas de pièce flexible. Ni la borne 0,25·b ni la longueur d'au moins 0,75·b des tronçons d'extrémité d'un élément composé "
         "(fig. 4.1) ne sont contrôlées. L'excentricité des plats d'un recouvrement simple n'est pas prise en compte (pratique "
         "usuelle). Les gorges proposées restent sous la borne de bonne pratique a ≤ 0,7·t_min (ce n'est pas une clause de l'EC3).",
         "Trois cas restent « à vérifier » ou à confirmer : une pièce de moins de 4 mm (2,5 mm pour la paroi d'un profil creux), qui "
         "relève de l'EN 1993-1-3 (§4.1(1)) ; les semelles d'une platine d'about soudées de l'extérieur seul, ou un cordon d'angle "
         "seul, tirés hors du plan, et un cordon libre bout à bout d'une seule face : leur excentricité locale n'est pas comptée "
         "(§4.12(2)) ; un tube carré ou rectangulaire formé à froid : l'aptitude de son acier au soudage près des coins (§4.14).",
     ]},
]

REFERENCES = [
    "EN 1993-1-8:2005 §4.3 (cordons), §4.5.1 (longueur efficace), §4.5.2 (gorge), §4.5.3.2 (méthode directionnelle), "
    "§4.5.3.3 (méthode simplifiée), §4.7 (soudures bout à bout), §4.11 (assemblages longs), Tab. 4.1 (βw)",
    "NBN EN 1993-1-8 ANB : γM2 = 1,25",
    "Pratique du bureau : k = 100 kg par mm de gorge et par cm de cordon (efforts de service)",
    "Méthode élastique des groupes de cordons (répartition linéaire en flexion, polaire en torsion)",
]
