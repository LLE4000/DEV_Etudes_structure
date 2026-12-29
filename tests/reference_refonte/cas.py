# -*- coding: utf-8 -*-
"""Les CAS de ``tests/test_reference_refonte.py``, module par module : des suites de requêtes du routeur
(``api_web/routeur.traiter``), rejouées sur l'API JSON. Une requête sans « etat » reprend l'état rendu par la
précédente ; la première est en général « nouveau » (la note neuve) ou « calculer » sur une note d'exemple.

Par module : au moins trois cas de RÉFÉRENCE (note neuve, exemple publié ou réaliste, cas chargé près de 100 %) et au
moins trois cas LIMITES (valeur minimale ou nulle admise, valeur hors domaine refusée avec message, élément ajouté ou
supprimé, géométrie non conforme, champ vide « à compléter », note abîmée…). ``attendu`` dit ce que le cas doit
montrer ; le test le contrôle, au gel comme à chaque comparaison.

D'où viennent les cas (inventaire du 07/11/2026) : les exemples publiés des benchmarks (assemblages : BM1… de chaque
configuration, VAL-A/B et VAL-M1… du pied de poteau, chargés par « exemple » comme l'onglet Benchmark de Streamlit),
les notes d'exemple des modules (``api_web/age._etat_releve``/``_etat_meteo``, ``api_web/plancher.exemple``,
``api_web/taux._RICHE`` et ``_RECUE``), les requêtes propres du parcours (``PARCOURS`` des modules : refus, relevés, fichiers)
et les cas limites des suites ``tests/test_api_web_<clé>.py``. Les charges « près de 100 % » ont été réglées par
dichotomie sur le moteur du jour (07/11/2026) puis arrondies.
"""
import copy
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from api_web import age as AGE  # noqa: E402
from api_web import plancher as PL  # noqa: E402
from api_web import sol as SOL  # noqa: E402
from api_web import taux as TX  # noqa: E402

CAS = {}
REF, LIM = "référence", "limite"


def cas(cle, nom, sorte, pas, attendu=None, selecteurs=False, fichiers=False):
    """Un cas : ``sorte`` REF ou LIM ; ``pas`` : les requêtes ; ``attendu`` : {"message": True} (la dernière requête
    est refusée avec un message), {"erreur": True} (le routeur rend une erreur), {"taux": [min, max]},
    {"niveau": "pf"}, {"elements": n}, {"avis": "texte"}, {"texte": "texte"}, {"sans_message": True} ;
    ``selecteurs`` / ``fichiers`` : photographier aussi chaque sélecteur annoncé / chaque fichier à télécharger."""
    if any(c["nom"] == nom for c in CAS.get(cle, [])):
        raise ValueError(f"{cle} : deux cas nommés « {nom} »")
    CAS.setdefault(cle, []).append({"nom": nom, "sorte": sorte, "pas": copy.deepcopy(pas), "attendu": attendu or {},
                                    "selecteurs": selecteurs, "fichiers": fichiers})


def neuf():
    return {"action": "nouveau"}


def mod(chemin, valeur, **k):
    return dict({"action": "modifier", "chemin": chemin.split("/") if isinstance(chemin, str) else list(chemin), "valeur": valeur}, **k)


def act(action, **k):
    return dict({"action": action}, **k)


def calc(etat):
    return {"action": "calculer", "etat": copy.deepcopy(etat)}


ABIMEE = {"action": "calculer", "etat": {"version": 99, "elements": "abîmé", "cas": None, "poutres": None}}


# ====================================================================== poutre (béton armé)
cas("poutre", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
_P_REAL = [neuf(), mod("b", "30"), mod("h", "60"), mod("beton", "C25/30"), mod("sections/0/inf/0/n", "3"),
           mod("sections/0/inf/0/d", "20"), mod("sections/0/M_inf", "120"), mod("sections/0/V", "40"), mod("sections/0/pas", "20")]
cas("poutre", "poutre 30 × 60 réaliste (3Ø20, M = 120 kN·m, V = 40 kN, étriers à 20 cm)", REF, _P_REAL, {"niveau": "p"}, selecteurs=True)
# (la règle de position du 13/11/2026 — le jeu de pose de 1 cm — porte la hauteur de 142 kN·m à 102 % : le moment ramené à 136 kN·m,
#  la hauteur à 99,6 %, l'espacement des étriers à 100 %)
cas("poutre", "chargée près de 100 % (M = 136 kN·m, V = 60 kN)", REF, _P_REAL[:6] + [mod("sections/0/V", "60"), mod("sections/0/M_inf", "136")],
    {"taux": [95, 100]})
cas("poutre", "deux sections (sur appui M_sup = 90 kN·m)", REF,
    _P_REAL + [mod("sections/+", None), mod("sections/1/M_sup", "90"), mod("sections/1/sup/0/n", "3")])
cas("poutre", "moments nuls (valeur minimale admise)", LIM, [neuf(), mod("sections/0/M_inf", "0"), mod("sections/0/V", "0")],
    {"sans_message": True})
cas("poutre", "largeur négative refusée", LIM, [neuf(), mod("b", "-20")], {"message": True})
cas("poutre", "nombre illisible refusé", LIM, [neuf(), mod("h", "quarante")], {"message": True})
# (audit du 23/12/2026, BETO-06 : « 2,5 » barres en devenaient 2, sans un mot)
cas("poutre", "nombre de barres décimal refusé", LIM, [neuf(), mod("sections/0/inf/0/n", "2,5")], {"message": True})
cas("poutre", "dernier lit non retiré", LIM, [neuf(), mod("sections/0/inf/0/-", None)], {"message": True})
cas("poutre", "surchargée (M = 400 kN·m)", LIM, _P_REAL[:6] + [mod("sections/0/M_inf", "400")], {"niveau": "r"})
cas("poutre", "poutres ajoutée, copiée, la première supprimée", LIM,
    [neuf(), mod("sections/0/M_inf", "40"), act("ajouter"), mod("b", "25"), act("dupliquer"), act("supprimer", index=0)],
    {"elements": 2})
cas("poutre", "8Ø32 dans 20 cm : barres qui ne tiennent pas (rouge sous 100 %)", LIM,
    [neuf(), mod("sections/0/inf/0/n", "8"), mod("sections/0/inf/0/d", "32")], {"niveau": "r"})
cas("poutre", "note abîmée", LIM, [ABIMEE])
# l'option « Taux d'armature » (10/11/2026, docs/site/LOT_Q_QUATRE_MODULES.md § 6.1) : éteinte, les cas d'avant ne
# gagnent que sa case ; allumée, la ligne de chaque section, le taux de la poutre et leurs fenêtres de calcul
cas("poutre", "taux d'armature : deux sections de 4 m et 2 m (option allumée, 30 × 60)", REF,
    _P_REAL + [mod("sections/+", None), mod("sections/1/M_sup", "90"), mod("sections/1/sup/0/n", "3"), mod("taux/actif", True),
               mod("sections/0/longueur", "4"), mod("sections/1/longueur", "2")], {"sans_message": True})
cas("poutre", "taux d'armature : majoration de 80 % refusée, puis une section sans longueur", LIM,
    [neuf(), mod("taux/actif", True), mod("taux/retour", "12"), mod("taux/majoration", "80")], {"message": True})

# ====================================================================== dalle
cas("dalle", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
_D_REAL = [neuf(), mod("h", "22"), mod("sections/0/My_inf", "30"), mod("sections/0/Mx_inf", "15"), mod("sections/0/V", "60")]
cas("dalle", "dalle 22 cm réaliste (M_y = 30, M_x = 15 kN·m/m)", REF, _D_REAL, {"niveau": "p"})
# (la règle de position du 13/11/2026 : d = 20 − 4,5 = 15,5 cm — 38,5 kN·m/m donnait 105 % ; 36 kN·m/m : A_s,req = 36·10⁶ / (300 × 155)
#  = 774 mm² sur 785, 99 %)
cas("dalle", "chargée près de 100 % (M_y = 36 kN·m/m)", REF, [neuf(), mod("sections/0/My_inf", "36")], {"taux": [95, 100]})
cas("dalle", "barres Ø12/150 en nappe inférieure Y", REF, _D_REAL + [act("choisir", role="inf_y-0", nom="Ø12/150")])
cas("dalle", "moment négatif refusé (PARCOURS)", LIM, [neuf(), mod("sections/0/Mx_inf", "-20")], {"message": True})
cas("dalle", "espacement de 600 mm refusé", LIM, [neuf(), mod("sections/0/faces/inf_x/couches/0/type", "barres"),
                                                        mod("sections/0/faces/inf_x/couches/0/esp", "600")], {"message": True})
cas("dalle", "distance vidée : automatique", LIM, [neuf(), mod("sections/0/faces/sup_x/couches/0/dist", "")], {"sans_message": True})
cas("dalle", "section ajoutée, dalle ajoutée", LIM, [neuf(), mod("sections/+", None), mod("sections/1/My_inf", "30"), act("ajouter")],
    {"elements": 2})
# (« Reprendre une note Streamlit » retirée le 13/11/2026 : le chemin d'hier est refusé comme tout champ inconnu)
cas("dalle", "reprise Streamlit retirée : chemin refusé", LIM, [neuf(), mod("fichier_streamlit", {"nom": "abime.json", "texte": "{pas du json"})],
    {"message": True})
# (DAL5b, 13/11/2026 : un treillis soudé posé tel qu'il est — ses fils en contact, le renfort principal SUR le treillis ; une
#  prédalle garde son treillis inférieur DANS la peau, ses fils X soudés sur les fils Y)
cas("dalle", "treillis + renfort principal 3 Ø16 posé sur le treillis (DAL5b)", REF,
    _D_REAL + [mod("sections/0/faces/inf_y/couches/+", "1"), mod("sections/0/faces/inf_y/couches/1/d", "16")], {"niveau": "p"})
cas("dalle", "prédalle 22 cm : le treillis inférieur dans la peau (DAL5b)", REF, _D_REAL + [mod("type", "predalle")], {"niveau": "p"})
# Les PRÉDALLES par l'écran des dalles (lot 2, 13/11/2026) : les cas de l'ancien module « predalle », rejoués là où l'écran
# les calcule vraiment — le type « Prédalle » des dalles (l'ancien module calculait les axes par la seule règle de son
# moteur, sans la pose du site : une règle que plus aucun écran ne montrait ; ses photos sont retirées avec lui). Base :
# la prédalle neuve de l'ancien module, h = 22 cm, h_p = 6 cm.
_P_NEUVE = [neuf(), mod("type", "predalle"), mod("h", "22")]
_P_REAL = [neuf(), mod("type", "predalle"), mod("h", "24"), mod("sections/0/My_inf", "40"), mod("sections/0/Mx_inf", "15"),
           mod("sections/0/V", "50")]
cas("dalle", "prédalle · note neuve (h = 22, h_p = 6)", REF, _P_NEUVE)
cas("dalle", "prédalle · 24 cm réaliste", REF, _P_REAL, {"niveau": "p"})
# (la règle de position : d = 22 − 4,5 = 17,5 cm — 43 kN·m/m donnait 104 % ; 40,5 : A_s,req = 40,5·10⁶ / (300 × 175) = 771 mm², 98 %)
cas("dalle", "prédalle · chargée près de 100 % (M_y = 40,5 kN·m/m)", REF, _P_NEUVE + [mod("sections/0/My_inf", "40,5")], {"taux": [95, 100]})
cas("dalle", "prédalle · barres Ø12/150 en armature inférieure Y", REF, _P_REAL + [act("choisir", role="inf_y-0", nom="Ø12/150")])
cas("dalle", "prédalle · plus épaisse que la dalle : refusée", LIM, _P_NEUVE + [mod("h_pre", "21")], {"message": True})
cas("dalle", "prédalle · dalle de 6 cm refusée", LIM, _P_NEUVE + [mod("h", "6")], {"message": True})
cas("dalle", "prédalle · distance vidée : automatique", LIM, _P_NEUVE + [mod("sections/0/faces/sup_x/couches/0/dist", "")],
    {"sans_message": True})
cas("dalle", "prédalle · couche de la prédalle déplacée (dist = 8 cm)", LIM, _P_NEUVE + [mod("sections/0/faces/inf_x/couches/0/dist", "8")])
cas("dalle", "prédalle · une dalle ajoutée", LIM, _P_NEUVE + [act("ajouter"), mod("sections/0/My_inf", "30")], {"elements": 2})
# (audit du 23/12/2026, BETO-01 : un moment qui tend la face supérieure SECONDAIRE se vérifie au joint, dans le béton coulé en
#  place seul — d = 20 − 6 − 5,5 = 8,5 cm, 165 % ; joints remplis de béton, toute l'épaisseur : 97 %)
_P_JOINT = [neuf(), mod("type", "predalle"), mod("h", "20"), mod("h_pre", "6"), mod("sections/0/Mx_sup", "33"), mod("sections/0/My_inf", "20"), mod("sections/0/Mx_inf", "12")]
cas("dalle", "prédalle · la face supérieure au joint (M⁻ secondaire de 33 kN·m/m)", REF, _P_JOINT, {"niveau": "r"})
cas("dalle", "prédalle · la même, joints remplis de béton", REF, _P_JOINT + [mod("joint_rempli", True)], {"taux": [95, 100]})

# (prédalle : l'ancien module « predalle », son écran retiré le 13/11/2026 — ses cas passent par l'écran des dalles,
#  type « Prédalle », ci-dessus)

# ====================================================================== garde-corps
cas("garde_corps", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("garde_corps", "lisses, en L, catégorie C1", REF, [neuf(), mod("type", "lisses"), mod("geometrie/forme", "L"), mod("charges/categorie", "C1")])
cas("garde_corps", "chargé près de 100 % (catégorie libre, q_h = 0,78 kN/m)", REF, [neuf(), mod("charges/categorie", "perso"), mod("charges/qh", "0,78")], {"taux": [95, 100]})
cas("garde_corps", "Eurocode, fixation latérale", REF, [neuf(), mod("methode/mode", "eurocode"), mod("fixation/type", "laterale")])
cas("garde_corps", "hauteur négative : non calculable", LIM, [neuf(), mod("geometrie/H", "-1100")], {"niveau": "x"})
cas("garde_corps", "tronçon de longueur nulle : calcul impossible", LIM, [neuf(), mod("geometrie/troncons/0/L", "0")], {"niveau": "x"})
cas("garde_corps", "hauteur illisible refusée", LIM, [neuf(), mod("geometrie/H", "abc")], {"message": True})
# lot B (brief v12 § 19.1 point 8) : 0 mm refusé comme une hauteur négative ; un champ vidé prend 1 100 mm et le dit
cas("garde_corps", "hauteur nulle : non calculable", LIM, [neuf(), mod("geometrie/H", "0")], {"niveau": "x"})
cas("garde_corps", "hauteur vidée : 1 100 mm par défaut, dit", LIM, [neuf(), mod("geometrie/H", "")])
cas("garde_corps", "charge horizontale nulle (catégorie libre)", LIM, [neuf(), mod("charges/categorie", "perso"), mod("charges/qh", "0")])
cas("garde_corps", "surchargé (q_h = 3 kN/m)", LIM, [neuf(), mod("charges/categorie", "perso"), mod("charges/qh", "3")], {"niveau": "r"})
cas("garde_corps", "garde-corps ajouté", LIM, [neuf(), act("ajouter"), mod("geometrie/H", "1000")], {"elements": 2})

# ====================================================================== cornière (refonte du 10/11/2026 : la méthode du classeur)
# (les cas du modèle lame — V, e, charge… — n'existent plus : les photos sont regelées, CORNIERE_DECISIONS § 7)
from api_web import corniere as COR  # noqa: E402

cas("corniere", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("corniere", "cas de contrôle du classeur (R = 42,76 kN, R_ELU = 68,9, sans jeu : 88,86 % en section 3)", REF,
    [neuf(), mod("R", "42,76"), mod("R_ELU", "68,9"), mod("dx", "0"), mod("dy", "0")], {"taux": [88, 89]})
cas("corniere", "mode équilibre", REF, [neuf(), mod("mode", "equilibre")])
cas("corniere", "configuration B (aile horizontale en haut : section nette, pression sur le support)", REF, [neuf(), mod("configuration", "B")],
    {"niveau": "r"})
cas("corniere", "ailes inégales L 150×100×12, 150 à l'horizontale (Y = 65)", REF, [neuf(), mod("Y", "65"), mod("profil", "L 150×100×12")])
# (R = 36 kN avant la révision § 9 : les jeux par défaut 20/10 donnaient 98,5 % ; avec 10/5 il faut 40 kN pour 96,2 %)
cas("corniere", "chargée près de 100 % (R = 40 kN)", REF, [neuf(), mod("R", "40")], {"taux": [95, 100]})
cas("corniere", "charge dans l'angle refusée (X = 10)", LIM, [neuf(), mod("X", "10")], {"message": True})
cas("corniere", "cornière trop petite pour la charge refusée (L 45×45×4,5)", LIM, [neuf(), mod("profil", "L 45×45×4,5")], {"message": True})
cas("corniere", "largeur d'appui a = 100 mm (L_eff)", LIM, [neuf(), mod("a", "100")])
cas("corniere", "saisie libre (les dimensions de la cornière affichée)", LIM, [neuf(), mod("standard", "saisie"), mod("r", "0")])
cas("corniere", "ancrage bas (Y = 40, sans jeu) : la garde rougit", LIM, [neuf(), mod("dx", "0"), mod("dy", "0"), mod("d", "10"), mod("Y", "40")],
    {"texte": "Équilibre P1"})
cas("corniere", "note v1 (modèle lame) rouverte : l'avis d'ouverture", LIM, [calc(COR.NOTE_V1)], {"avis": "modèle lame"})
cas("corniere", "cornière ajoutée, la première supprimée", LIM, [neuf(), act("ajouter"), mod("R", "20"), act("ajouter"), act("supprimer", index=0)],
    {"elements": 2})
# la révision § 9 (10/11 soir) : l'état limite ELU (R saisie à l'ELU, f_y/γ_M0, coef et R_ELU sans effet), le support poutre
# (ses deux étendues, les distances aux bords en information), l'entraxe et le type d'ancrage, un entraxe refusé
cas("corniere", "ELU : R = 60 kN saisie à l'ELU (f_y/γ_M0 = 355, coef et R_ELU sans effet)", REF, [neuf(), mod("etat_limite", "ELU"), mod("R", "60")],
    {"taux": [95, 100]})
cas("corniere", "A sur poutre, 160 mm au-dessus et 120 au-dessous (bords de la poutre en information)", REF,
    [neuf(), mod("support", "poutre"), mod("support_haut", "160"), mod("support_bas", "120")])
cas("corniere", "B sur poutre (150/150 : le contact du bout libre sur la poutre)", LIM, [neuf(), mod("configuration", "B"), mod("support", "poutre")], {"niveau": "r"})
cas("corniere", "entraxe 80 mm, boulons traversants, deux rondelles, profondeur 200", LIM,
    [neuf(), mod("entraxe", "80"), mod("type_ancrage", "traversant"), mod("rondelles", "2"), mod("profondeur", "200")])
# (audit du 28/11/2026, F3 : le minimum est p₂ = 2,4·d0 — le cas s'appelait « s < 2,2·d0 »)
cas("corniere", "entraxe 30 mm refusé (s < 2,4·d0, EN 1993-1-8 Tableau 3.3, p₂)", LIM, [neuf(), mod("entraxe", "30")], {"message": True})

# ====================================================================== bois (refait le 10/11/2026 sur l'Eurocode 5)
# (les cas de la copie de l'écran Streamlit — flèches 1 000 fois trop grandes, une seule combinaison, « duree » choisie à
# la main — n'existent plus : les photos sont regelées, docs/site/LOT_Q_QUATRE_MODULES.md § 1 ; les taux annoncés sont
# ceux du moteur du 10/11/2026, recalculés à la main dans tests/test_poutre_bois_moteur.py)
from api_web import bois as BO  # noqa: E402

cas("bois", "note neuve", REF, [neuf()], {"taux": [56, 56], "niveau": "p"}, selecteurs=True, fichiers=True)
cas("bois", "gîte de plancher 63 × 175 C24 à 40 cm d'entraxe, 3,60 m, 1,2 + 2,0 kN/m² (habitation)", REF,
    [neuf(), act("choisir", role="section", nom="63 × 175"), mod("L", "3,6"), mod("charges/mode", "surfacique"), mod("charges/g", "1,2"), mod("charges/q", "2")],
    {"taux": [90, 92], "niveau": "p", "sans_message": True})
cas("bois", "chargée près de 100 % (Q = 2,06 kN/m : flèche finale nette)", REF, [neuf(), mod("charges/Q", "2,06")], {"taux": [95, 100], "niveau": "f"})
cas("bois", "G seule gouverne toute la note (2,5 m, G = 7, Q = 1 kN/m : flexion, k_mod permanent)", REF,
    [neuf(), mod("L", "2,5"), mod("charges/G", "7"), mod("charges/Q", "1")], {"taux": [106, 107], "niveau": "r"})
cas("bois", "G seule gouverne l'ELU, la flèche finale la note (G = 3, Q = 0,5 kN/m)", REF, [neuf(), mod("charges/G", "3"), mod("charges/Q", "0,5")],
    {"taux": [153, 154], "niveau": "r"})
cas("bois", "déversement : 45 × 245 sur 5 m, maintenue aux appuis seulement (k_crit = 0,398)", REF,
    [neuf(), act("choisir", role="section", nom="45 × 245"), mod("L", "5"), mod("maintien/type", "appuis")], {"taux": [244, 245], "niveau": "r"})
cas("bois", "entretoises à 1,25 m (45 × 245 sur 5 m)", REF,
    [neuf(), act("choisir", role="section", nom="45 × 245"), mod("L", "5"), mod("maintien/type", "entretoises"), mod("maintien/entraxe", "1,25")],
    {"taux": [137, 138]})
cas("bois", "lamellé-collé GL24h 140 × 560 sur 8 m (G = 3, Q = 4 kN/m, appui de 160 mm)", REF,
    [neuf(), mod("bois", "GL24h"), act("choisir", role="section", nom="140 × 560"), mod("L", "8"), mod("charges/G", "3"), mod("charges/Q", "4"),
     mod("appui/a", "160")], {"niveau": "p", "sans_message": True}, selecteurs=True)
cas("bois", "l'appui gouverne (100 × 300 sur 3 m, 8 + 12 kN/m, a = 40 mm)", REF,
    [neuf(), act("choisir", role="section", nom="100 × 300"), mod("L", "3"), mod("charges/G", "8"), mod("charges/Q", "12"), mod("appui/a", "40")],
    {"taux": [269, 270], "niveau": "r"})
# (24/11/2026) les feuillus et les essences : un chêne D30 (k_c,90 = 1,0 à l'appui, « D30 chêne » en tête), un azobé D70 bas (ρ_k > 700 : k_h = 1)
cas("bois", "chêne D30 100 × 200 sur 5 m (G = 2, Q = 3, appui de 120 mm) : feuillu, k_c,90 = 1, la flexion ne tient pas", REF,
    [neuf(), mod("essence", "chene"), act("choisir", role="section", nom="100 × 200"), mod("L", "5"), mod("charges/G", "2"), mod("charges/Q", "3"),
     mod("appui/a", "120")], {"niveau": "r", "sans_message": True}, selecteurs=True)
cas("bois", "azobé D70 sur mesure 100 × 120 sur 2 m, maintenu aux appuis (ρ_k = 800 : k_h = 1)", REF,
    [neuf(), mod("essence", "azobe"), mod("bois", "D70"), mod("standard", "mesure"), mod("b", "100"), mod("h", "120"), mod("L", "2"), mod("charges/G", "5"),
     mod("charges/Q", "5"), mod("maintien/type", "appuis")], {})
cas("bois", "chevron de toiture 63 × 175 à 60 cm, 3,50 m, classe de service 2, neige (court terme)", REF,
    [neuf(), act("choisir", role="section", nom="63 × 175"), mod("L", "3,5"), mod("service", "2"), mod("charges/mode", "surfacique"), mod("charges/g", "0,9"),
     mod("charges/q", "0,5"), mod("charges/entraxe", "0,6"), mod("charges/nature", "neige")], {"niveau": "p"})
cas("bois", "classe de service 3 (k_mod 0,5 et 0,65, k_def 2 : la flèche finale passe de 56 à 92 %)", REF, [neuf(), mod("service", "3")],
    {"taux": [91, 92], "niveau": "p"})
cas("bois", "effet système (45 × 220 à 60 cm d'entraxe)", REF,
    [neuf(), act("choisir", role="section", nom="45 × 220"), mod("charges/mode", "surfacique"), mod("charges/entraxe", "0,6"), mod("systeme", True)])
cas("bois", "nature « autre » : instantané, ψ₂ = 0,5", REF, [neuf(), mod("charges/nature", "autre"), mod("charges/duree", "instantane"), mod("charges/psi2", "0,5")],
    {"sans_message": True})
cas("bois", "lamellé cambré GL28c 160 × 640 sur 10 m (G = 4, Q = 5 kN/m, appui 200 mm, contre-flèche 20 mm)", REF,
    [neuf(), mod("bois", "GL28c"), act("choisir", role="section", nom="160 × 640"), mod("L", "10"), mod("charges/G", "4"), mod("charges/Q", "5"),
     mod("appui/a", "200"), mod("contre_fleche", "20")], {"sans_message": True})
cas("bois", "section sur mesure 62,5 × 187,5", REF, [neuf(), mod("standard", "mesure"), mod("b", "62,5"), mod("h", "187,5")], {"sans_message": True})
cas("bois", "portée de 0,2 m refusée (PARCOURS)", LIM, [neuf(), mod("L", "0,2")], {"message": True})
cas("bois", "charge variable négative refusée", LIM, [neuf(), mod("charges/Q", "-3")], {"message": True})
cas("bois", "appui de 20 mm (valeur minimale admise)", LIM, [neuf(), mod("appui/a", "20")], {"sans_message": True})
cas("bois", "appui de 19 mm refusé", LIM, [neuf(), mod("appui/a", "19")], {"message": True})
cas("bois", "ψ₂ = 0,7 refusé en habitation (fixé par la nature de Q)", LIM, [neuf(), mod("charges/psi2", "0,7")], {"message": True})
cas("bois", "entretoises à 9 m sur une portée de 4 m refusées", LIM, [neuf(), mod("maintien/type", "entretoises"), mod("maintien/entraxe", "9")],
    {"message": True})
cas("bois", "section d'un autre type refusée par le sélecteur (120 × 400 en bois massif)", LIM, [neuf(), act("choisir", role="section", nom="120 × 400")],
    {"erreur": True})
cas("bois", "sans charge variable (Q = 0 : la combinaison G + Q disparaît)", LIM, [neuf(), mod("charges/Q", "0")], {"sans_message": True, "niveau": "p"})
cas("bois", "aucune charge (G = Q = 0, poids propre non compté) : 0 %, et c'est dit", LIM,
    [neuf(), mod("charges/G", "0"), mod("charges/Q", "0"), mod("charges/poids_propre", False)], {"taux": [0, 0], "avis": "Aucune charge"})
cas("bois", "appuis rapprochés (100 × 300 sur 0,65 m) : k_c,90 ramené à 1, et c'est dit", LIM,
    [neuf(), act("choisir", role="section", nom="100 × 300"), mod("L", "0,65")], {"avis": "Appuis rapprochés"})
cas("bois", "compression d'appui retirée de la note : la ligne reste, « non vérifié »", LIM, [neuf(), mod("appui/verifier", False)], {"avis": "retirée de la"})
cas("bois", "très au-delà (12 m, 20 + 30 kN/m : plus de 999 %)", LIM, [neuf(), mod("L", "12"), mod("charges/G", "20"), mod("charges/Q", "30")],
    {"niveau": "r"})
cas("bois", "du massif au lamellé-collé : la section 75 × 225 gardée sur mesure, l'avis", LIM, [neuf(), mod("bois", "GL24h")], {"avis": "sur mesure"})
cas("bois", "note v1 (copie de l'écran Streamlit) rouverte : les noms gardés, l'avis d'ouverture", LIM, [calc(BO.NOTE_V1)],
    {"avis": "les données sont à ressaisir", "elements": 2})
cas("bois", "poutres ajoutée, copiée, la première supprimée", LIM,
    [neuf(), mod("charges/Q", "1,5"), act("ajouter"), mod("L", "3"), act("dupliquer"), act("supprimer", index=0)], {"elements": 2})
cas("bois", "note sans poutre : une note neuve", LIM, [ABIMEE], {"taux": [56, 56]})
cas("bois", "note abîmée (« poutres » n'est pas une liste)", LIM, [{"action": "calculer", "etat": {"version": 2, "poutres": "abîmé"}}], {"erreur": True})
cas("bois", "note d'une version plus récente refusée", LIM, [{"action": "calculer", "etat": {"version": 3, "poutres": [{"nom": "Demain"}]}}], {"erreur": True})

# ====================================================================== flambement
cas("flambement", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("flambement", "IPE 400, S355, maintiens z", REF, [neuf(), mod("profil", "IPE 400"), mod("nuance", "S355"), mod("axes/z/maintiens", "2")])
cas("flambement", "chargé près de 100 % (N = 780 kN)", REF, [neuf(), mod("N", "780")], {"taux": [95, 100]})
cas("flambement", "encastrée-libre, L 6 m", REF, [neuf(), mod("axes/y/appuis", "EL"), mod("axes/z/appuis", "EL"), mod("L", "6")])
cas("flambement", "effort négatif refusé (PARCOURS)", LIM, [neuf(), mod("N", "-5")], {"message": True})
cas("flambement", "effort nul (valeur minimale admise)", LIM, [neuf(), mod("N", "0")], {"sans_message": True})
cas("flambement", "longueur nulle refusée (PARCOURS)", LIM, [neuf(), mod("L", "0")], {"message": True})
cas("flambement", "γ_M1 = 0,9 refusé (PARCOURS)", LIM, [neuf(), mod("gamma_M1", "0,9")], {"message": True})
cas("flambement", "famille des cornières (PARCOURS)", LIM, [neuf(), mod("famille", "L")])
cas("flambement", "barre ajoutée", LIM, [neuf(), act("ajouter"), mod("N", "300")], {"elements": 2})

# ====================================================================== choix de profilé — la vérification d'une barre en acier
# (lot 6 des barres acier, 14/11/2026 : le module passe du moteur acier/choix_profil — Eurocode élastique, efforts
#  donnés — au moteur acier/barre — méthode historique et Eurocode 3, barre chargée ou efforts imposés. Ses cas sont
#  ceux du nouvel écran ; l'ancienne note de la version 1 y est relue.)
cas("profil", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("profil", "R2 du cahier des charges (IPE 300, 6 m sans maintien, G : 2,42 kN/m et 10 kN, Q : 15 kN à mi-portée)", REF,
    [neuf(), mod("poids_propre", False), mod("maintiens/0/-", "1"), mod("cas/0/charges/0/v", "2,42"), mod("cas/0/charges/+", "P"),
     mod("cas/1/charges/0/type", "P"), mod("cas/1/charges/0/v", "15")], {"niveau": "r"}, selecteurs=True)
# (intégration du lot B) la méthode ELS des classeurs (B1) porte 6,5 m à 113 % : la portée passe à 6,2 m (98 %)
cas("profil", "chargée près de 100 % (portée de 6,2 m)", REF, [neuf(), mod("travees/0", "6,2")], {"taux": [95, 100]})
cas("profil", "poteau-poutre en efforts imposés (HEB 200, 5 m : service 300 kN et 20 kN·m, ELU 420 kN et 28 kN·m)", REF,
    [neuf(), mod("mode", "efforts"), act("choisir", role="profil", nom="HEB 200"), mod("flambement/y/L", "5"), mod("flambement/z/L", "5"),
     mod("efforts/service/N", "300"), mod("efforts/service/My", "20"), mod("efforts/service/Vz", "30"), mod("efforts/elu/N", "420"),
     mod("efforts/elu/My", "28"), mod("efforts/elu/Vz", "42")])
cas("profil", "poutre continue de 2 × 5 m, neige en plus, semelle haute tenue", REF,
    [neuf(), mod("travees/0", "5"), mod("modele", "continue"), mod("cas/+", "1"), mod("cas/2/nature", "neige"), mod("cas/2/nom", "S"),
     mod("cas/2/charges/0/v", "3"), mod("maintiens/0/genre", "haut"), mod("maintiens/0/x", "2,5")])
cas("profil", "Eurocode 3 seul, tube carré en S355", REF,
    [neuf(), mod("methodes", "ec3"), mod("nuance", "S355"), act("choisir", role="profil", nom="SHS 200x200x8"), mod("cas/0/N", "200")])
cas("profil", "note de la version 1 relue (efforts de calcul, Eurocode seul)", REF,
    [calc({"version": 1, "actif": 0, "elements": [{"nom": "P1", "acier": "S355", "familles": ["HEB"], "My": 60.0, "Vz": 40.0, "avec_N": True,
                                                   "N": 600.0, "flambement": True, "Lcr_y": 6.0, "Lcr_z": 3.0, "courbe": "c", "profil": "HEB 200"}]})])
# (lot 4, 14/11/2026 : l'âme et ses raidisseurs — EN 1993-1-5)
cas("profil", "poutre de reprise HEB 300, 4 m : 675 kN de calcul à mi-portée — un raidisseur sous la charge (2 plats 140 × 15)", REF,
    [neuf(), act("choisir", role="profil", nom="HEB 300"), mod("travees/0", "4"), mod("appuis/ss", "200"), mod("cas/0/charges/0/type", "P"),
     mod("cas/0/charges/0/v", "300"), mod("cas/1/charges/0/type", "P"), mod("cas/1/charges/0/v", "180")], {"niveau": "r"})
cas("profil", "charge posée au droit de l'appui du milieu d'une poutre continue (HEA 200, 2 × 5 m) : force transmise, type (b)", REF,
    [neuf(), act("choisir", role="profil", nom="HEA 200"), mod("modele", "continue"), mod("travees/0", "5"), mod("travees/1", "5"),
     mod("appuis/ss", "80"), mod("appuis/c", "20"), mod("cas/0/charges/+", "P"), mod("cas/0/charges/1/a", "5"), mod("cas/0/charges/1/v", "20"),
     mod("cas/0/charges/1/ss", "100")])
# (lot A : η = 1,00 pour un laminé — ANB:2011, 5.1(2) — l'IPE 750x147 ne voile plus (h_w/t_w = 54,5 < 72ε/η = 58,6) ; le cas
#  passe à l'IPE 750x134 (59,9), qui garde le voilement par cisaillement)
cas("profil", "âme élancée (IPE 750x134 en S355, 8 m, 60 kN/m) : voilement par cisaillement vérifié, raidisseurs aux appuis", REF,
    [neuf(), act("choisir", role="profil", nom="IPE 750x134"), mod("nuance", "S355"), mod("travees/0", "8"), mod("cas/0/charges/0/v", "60")],
    {"texte": "Voilement de l'âme par cisaillement"})
# l'ancien cas « âme élancée » est GARDÉ, sous un nom qui dit ce qu'il montre depuis le lot A : il porte les plus forts
# écarts de l'âme (F_Rd aux appuis 403,7 → 245,3 kN, V_pl,z,Rd 2 334 → 2 100 kN, plus de voilement par cisaillement)
cas("profil", "IPE 750x147 en S355, 8 m, 60 kN/m : âme non élancée (η = 1,00 d'un laminé), raidisseurs aux appuis", REF,
    [neuf(), act("choisir", role="profil", nom="IPE 750x147"), mod("nuance", "S355"), mod("travees/0", "8"), mod("cas/0/charges/0/v", "60")],
    # (intégration du lot B, point 9) « (appui A, appui B) » seul passait pour des plats comme pour une décision impossible :
    # le cas dit ce que l'âme demande depuis le lot B — s_s ET c (type (c) : F_Rd dépend de c), non saisis, à saisir
    # (mise à jour 1, § 1.4 : le harnais suit) le bloc du haut retiré emportait la ligne « Âme · … (appui A, appui B) » : la carte
    # de l'âme dit chaque appui et ce qu'il demande
    {"texte": "décision impossible : s s et c à saisir", "avis": "Appui A, appui B : décision impossible : s s et c à saisir"})
cas("profil", "appuis par l'âme : rien n'appuie sur l'âme, le bloc s'efface", REF, [neuf(), mod("appuis/mode", "ame")])
cas("profil", "longueur d'appui négative refusée", LIM, [neuf(), mod("appuis/ss", "-3")], {"message": True})
cas("profil", "longueur d'appui d'une charge ponctuelle au centre de cisaillement : gardée, sans effet", LIM,
    [neuf(), mod("cas/0/charges/+", "P"), mod("cas/0/charges/1/ss", "120"), mod("niveau", "centre")], {"sans_message": True})
cas("profil", "portée négative refusée (PARCOURS)", LIM, [neuf(), mod("travees/0", "-1")], {"message": True})
cas("profil", "charge hors de la barre refusée", LIM, [neuf(), mod("cas/0/charges/0/b", "9")], {"message": True})
cas("profil", "longueur de flambement illisible refusée (PARCOURS)", LIM, [neuf(), mod("flambement/y/L", "abc")], {"message": True})
cas("profil", "efforts imposés sans effort : données incomplètes", LIM, [neuf(), mod("mode", "efforts")], {"niveau": "n"})
cas("profil", "sans maintien : la méthode historique refuse la barre", LIM, [neuf(), mod("maintiens/0/-", "1")], {"niveau": "r"})
cas("profil", "charge nulle (valeur minimale admise)", LIM, [neuf(), mod("cas/1/charges/0/v", "0")], {"sans_message": True})
cas("profil", "barre ajoutée", LIM, [neuf(), act("ajouter"), mod("travees/0", "4")], {"elements": 2})
# (lot A) le domaine des méthodes : une nuance que la NBN B 51-001 ne couvre pas (AE235 à AE355) — la méthode historique
# est « hors domaine », la note « à vérifier » ; une console comprimée et fléchie — (6.61)/(6.62) non couvertes
cas("profil", "S460 : la méthode historique hors de son domaine (calcul pour information)", LIM, [neuf(), mod("nuance", "S460")],
    {"niveau": "v", "texte": "Hors domaine"})
cas("profil", "console comprimée et fléchie : l'interaction (6.61)/(6.62) non couverte", LIM,
    [neuf(), mod("modele", "console"), mod("travees/0", "2"), mod("cas/0/N", "50")], {"niveau": "v", "texte": "(6.61), (6.62) non couvert"})

# ====================================================================== soudures
# (04/12/2026, l'écran « phrase », décision § 18.2) la note neuve n'a plus de cas par défaut (la feuille des préréglages) :
# les cas de la console C3 la posent d'abord, par son gabarit
cas("soudures", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
# (24/12/2026, CROI-07) un gabarit posé par l'écran n'a plus de charge d'exemple : la même charge est SAISIE, le calcul est le même ; et
# un gabarit sans charge est « Charge à poser »
cas("soudures", "C1 en ELS", REF, [neuf(), mod("config", "C1"), mod("efforts/N", "80"), mod("methode/mode", "els")])
cas("soudures", "chargé près de 100 % (V = 97 kN)", REF, [neuf(), mod("config", "C3"), mod("efforts/V", "97")], {"taux": [95, 100]})
cas("soudures", "C3 sur poteau HEA, pénétration partielle", REF, [neuf(), mod("config", "C3"), mod("efforts/V", "60"), mod("params/poteau_famille", "HEA"), mod("params/jonction", "partielle")])
cas("soudures", "gorge nulle refusée", LIM, [neuf(), mod("config", "C3"), mod("efforts/V", "60"), mod("params/a", "0")], {"message": True})
cas("soudures", "console de 10 mm : calcul impossible", LIM, [neuf(), mod("config", "C3"), mod("efforts/V", "60"), mod("params/h", "10")], {"niveau": "x"})
cas("soudures", "effort nul", LIM, [neuf(), mod("config", "C3"), mod("efforts/V", "0")])
cas("soudures", "soudure discontinue (tronçons)", LIM, [neuf(), mod("config", "C3"), mod("efforts/V", "60"), mod("params/troncons/on", True)])
cas("soudures", "cas ajouté, configuration C5", LIM, [neuf(), act("ajouter"), mod("config", "C5"), mod("efforts/Vz", "60"), mod("efforts/My", "30")], {"elements": 2})
cas("soudures", "rectangle chargé, puis gabarit C2 : charge à poser", LIM, [neuf(), mod("prereglage", "rectangle"), mod("efforts/Vy", "-250"), mod("config", "C2")], {"niveau": "c"})

# ====================================================================== charges sur plancher
# Décision de l'ingénieur du 11/11/2026 : un cas neuf part du SP 200-4X du catalogue Ergon (le hourdis « le plus banal ») ;
# la fiche générique « à renseigner » reste au menu, et c'est elle qui garde l'état « à compléter ».
cas("plancher", "note neuve (SP 200-4X du catalogue, poids propre seul)", REF, [neuf()], {"niveau": "p"}, selecteurs=True, fichiers=True)
cas("plancher", "fiche générique à renseigner (à compléter)", LIM,
    [neuf(), mod("plancher/hourdis/type_cat", "Hourdis générique 200 · à renseigner")], {"niveau": "c"})
cas("plancher", "exemple hourdis (engin, plateaux, filière)", REF, [calc(PL.exemple("hourdis"))], selecteurs=True)
cas("plancher", "exemple dalle (télescopique à roues)", REF, [calc(PL.exemple("dalle"))])
cas("plancher", "exemple prédalle sans chape durcie (refus P-7)", REF, [calc(PL.exemple("predalle"))])
cas("plancher", "hourdis : filière retirée (non conforme)", LIM,
    [calc(PL.exemple("hourdis")), mod("appuis/4/repartiteur", "aucun"), mod("filieres/0/-", "1")])
cas("plancher", "portée négative refusée", LIM, [neuf(), mod("plancher/L", "-7")], {"message": True})
cas("plancher", "charge ponctuelle ajoutée puis dupliquée", LIM, [neuf(), mod("charges/+", "ponctuel"), mod("charges/0/P", "30"),
                                                                    mod("charges/0/dupliquer", "1")])
cas("plancher", "hourdis en service, sens 2", LIM, [calc(PL.exemple("hourdis")), mod("plancher/hourdis/nature", "service"), mod("plancher/sens", "2")])
cas("plancher", "cas ajouté", LIM, [neuf(), act("ajouter")], {"elements": 2})

# ====================================================================== maturité du béton (âge) — refait le 10/11/2026 sur la norme
# (les cas de l'écran d'avant — âge choisi ①, seuil ②, classe pour un délai ③, comparateur ④ — n'existent plus : les photos
# sont regelées, docs/site/LOT_Q_QUATRE_MODULES.md § 2 ; les échéances annoncées sont celles du moteur du 10/11/2026,
# recalculées à la main dans tests/test_maturite_moteur.py : 70 % de f_ck du C30/37 « moyen » à 20 °C = J + 10,7)
cas("age", "note neuve (C30/37, béton moyen, 20 °C, décoffrage à 70 % de f_ck : J + 10,7)", REF, [neuf()], {"sans_message": True},
    selecteurs=True, fichiers=True)
cas("age", "ciment N au lieu du béton moyen (J + 6,5)", REF, [neuf(), mod("durcissement/choix", "ciment:N")], {"sans_message": True})
cas("age", "décoffrage prévu à J + 11 : près de 100 % (la variante prudente ne tient pas)", REF, [neuf(), mod("objectifs/0/age", "11")],
    {"taux": [98, 99], "niveau": "f"})
cas("age", "relevé collé (Namur), coulé le 02/11/2026 à 16 h", REF, [calc(AGE._etat_releve())])
cas("age", "météo importée (Bruxelles), décoffrage à J + 3", REF, [calc(AGE._etat_meteo(True))], selecteurs=True)
cas("age", "trois objectifs datés et modèles (hors gel, reprise), coulé le 05/11/2026 à 7 h", REF,
    [neuf(), mod("date", "05/11/2026"), mod("heure", "7"), mod("temperature/T", "8"), mod("objectifs/+", "hors_gel"), mod("objectifs/+", "reprise"),
     mod("objectifs/0/age", "14"), mod("objectifs/2/age", "4")], selecteurs=True)
cas("age", "essai sur cube (21,6 MPa à J + 7) et courbe calée, loi EC2", REF,
    [neuf(), mod("loi/mode", "ec2"), mod("essai/actif", True), mod("essai/mpa", "21,6"), mod("essai/caler", True)])
cas("age", "relevé illisible refusé (PARCOURS)", LIM, [calc(AGE._etat_releve()), mod("temperature/releve", "12\nabc\n13")], {"message": True})
cas("age", "fichier illisible refusé (PARCOURS)", LIM, [neuf(), mod("temperature/fichier", {"nom": "faux.csv", "texte": "douze"})], {"message": True})
cas("age", "température de −20 °C (valeur minimale admise : la loi belge compte encore)", LIM, [neuf(), mod("temperature/T", "-20")])
cas("age", "température de −21 °C refusée", LIM, [neuf(), mod("temperature/T", "-21")], {"message": True})
cas("age", "cible au-dessus de la classe (40 MPa sur un C30/37) : non atteignable", LIM,
    [neuf(), mod("objectifs/0/mode", "mpa"), mod("objectifs/0/mpa", "40")])
cas("age", "le dernier objectif ne se retire pas", LIM, [neuf(), mod("objectifs/0/-", "1")], {"message": True})
cas("age", "météo : lieu introuvable (PARCOURS)", LIM, [calc(AGE._etat_meteo()), mod("temperature/meteo", AGE._meteo_exemple(trouve=False))],
    {"message": True})
cas("age", "note du module d'avant relue (noms gardés)", LIM, [calc(AGE.NOTE_V1)], {"elements": 2})
cas("age", "coulage ajouté", LIM, [neuf(), act("ajouter"), mod("beton", "C40/50")], {"elements": 2})

# ====================================================================== tableau des armatures
cas("armatures", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("armatures", "nappe, A_s,req = 754 mm²/m (Ø12/15 = 753,98 : juste insuffisant)", REF, [neuf(), mod("mode", "nappe"), mod("As_req", "754")])
cas("armatures", "barres, A_s,req = 440 mm² (4Ø12 tient à 97 %)", REF, [neuf(), mod("As_req", "440")])
cas("armatures", "barres, Ø20 imposé, 2 400 mm²", REF, [neuf(), mod("d", "20"), mod("As_req", "2400"), mod("n_max", "8")])
cas("armatures", "A_s,req nul", LIM, [neuf(), mod("As_req", "0")])
cas("armatures", "A_s,req négatif refusé", LIM, [neuf(), mod("As_req", "-5")], {"message": True})
cas("armatures", "zéro barre refusé", LIM, [neuf(), mod("n", "0")], {"message": True})
cas("armatures", "Ø min plus grand que Ø max", LIM, [neuf(), mod("d_min", "32"), mod("d_max", "10")])
cas("armatures", "repère ajouté", LIM, [neuf(), act("ajouter"), mod("As_req", "900")], {"elements": 2})

# ====================================================================== catalogue des profilés
cas("catalogue", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("catalogue", "recherche « IPE 3 », fiche IPE 300", REF, [neuf(), mod("recherche", "IPE 3"), act("choisir", role="fiche", nom="IPE 300")])
cas("catalogue", "filtre I_y ≥ 20 000 cm⁴, tri par masse", REF, [neuf(), mod("filtres/0/cle", "Iy"), mod("filtres/0/min", "20000"), mod("tri", "masse")])
cas("catalogue", "profilé reconstitué PRS 600 × 300", REF, [neuf(), mod("perso/dims/PRS/h", "600"), mod("perso/dims/PRS/b", "300"), mod("perso/+", "1")])
cas("catalogue", "filtre illisible refusé", LIM, [neuf(), mod("filtres/0/cle", "h"), mod("filtres/0/min", "abc")], {"message": True})
cas("catalogue", "PRS d'âme nulle refusé", LIM, [neuf(), mod("perso/dims/PRS/tw", "0")], {"message": True})
cas("catalogue", "recherche sans résultat", LIM, [neuf(), mod("recherche", "ZZZ 999")])
cas("catalogue", "toutes les familles décochées sauf CHS", LIM,
    [neuf()] + [mod(f"familles/{f}", False) for f in ("IPE", "HEA", "HEB", "HEM", "UPE", "UPN", "L", "LI", "SHS", "RHS")])
cas("catalogue", "recherche ajoutée", LIM, [neuf(), act("ajouter"), mod("recherche", "HEB")], {"elements": 2})

# ====================================================================== données béton
cas("donnees_beton", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("donnees_beton", "aciers B400", REF, [neuf(), mod("rubrique", "aciers"), act("choisir", role="ligne", nom="B400")])
cas("donnees_beton", "enrobages : XD3/XS3, R120", REF, [neuf(), mod("rubrique", "enrobages"), act("choisir", role="ligne", nom="XD3/XS3"),
                                                       mod("enrobages/r", "R120")])
cas("donnees_beton", "armatures Ø40", REF, [neuf(), mod("rubrique", "armatures"), act("choisir", role="ligne", nom="Ø40")])
cas("donnees_beton", "classes du bureau", REF, [neuf(), mod("classes/groupe", "bureau")])
cas("donnees_beton", "ancrages : tableaux à venir", LIM, [neuf(), mod("rubrique", "ancrages")])
cas("donnees_beton", "résistance au feu R240 (PARCOURS)", LIM, [neuf(), mod("rubrique", "enrobages"), mod("enrobages/r", "R240")])
cas("donnees_beton", "rubrique inconnue refusée", LIM, [neuf(), mod("rubrique", "pas-une-rubrique")], {"message": True})
cas("donnees_beton", "consultation ajoutée", LIM, [neuf(), act("ajouter"), mod("rubrique", "aciers")], {"elements": 2})

# ====================================================================== enrobage
cas("enrobage", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("enrobage", "poteau extérieur XC4 / S4", REF, [neuf(), mod("type", "Poteau"), mod("position", "Extérieur"), mod("classe_expo", "XC4"),
                                                  mod("classe_struct", "S4")])
cas("enrobage", "poutre XD3/XS3, feu R120", REF, [neuf(), mod("classe_expo", "XD3/XS3"), mod("feu", True), act("choisir", role="feu", nom="b ≥ 300 mm")])
cas("enrobage", "voile, Δc_dev = 0", REF, [neuf(), mod("type", "Voile"), mod("delta_dev", "0")])
cas("enrobage", "barre Ø4 refusée (PARCOURS)", LIM, [neuf(), mod("diam_barre", "4")], {"message": True})
cas("enrobage", "barre Ø20,5 refusée (PARCOURS)", LIM, [neuf(), mod("diam_barre", "20,5")], {"message": True})
cas("enrobage", "étrier Ø0 (valeur minimale admise)", LIM, [neuf(), mod("diam_etrier", "0")], {"sans_message": True})
cas("enrobage", "étrier négatif refusé (PARCOURS)", LIM, [neuf(), mod("diam_etrier", "-2")], {"message": True})
cas("enrobage", "élément ajouté", LIM, [neuf(), act("ajouter"), mod("type", "Dalle")], {"elements": 2})

# ====================================================================== rigidité du sol
cas("sol", "note neuve", REF, [neuf()], selecteurs=True, fichiers=True)
cas("sol", "essai collé (PARCOURS)", REF, [neuf(), mod("sondages/0/colle", "0,5;2,1;30\n1,0;2,4;35\n1,5;3,0;40\n2,0;5,2;41\n2,5;6,0;44\n3,0;8,0;50\n")])
cas("sol", "méthodes rapide, théories, abaque, plat", REF, [neuf(), mod("mode", "theories")])
cas("sol", "plaque (mode plat)", REF, [neuf(), mod("mode", "plat")])
cas("sol", "nappe active à 1,5 m, angle", REF, [neuf(), mod("nappe_active", True), mod("nappe", "1,5"), mod("position", "angle")])
cas("sol", "semelle de 0,2 m (borne basse admise)", LIM, [neuf(), mod("B", "0,2")], {"sans_message": True})
cas("sol", "semelle de 0,1 m refusée (PARCOURS)", LIM, [neuf(), mod("B", "0,1")], {"message": True})
cas("sol", "essai illisible collé (PARCOURS)", LIM, [neuf(), mod("sondages/0/colle", "rien de lisible")])
cas("sol", "largeur négative refusée", LIM, [neuf(), mod("B", "-2")], {"message": True})
cas("sol", "fichier GEF illisible (PARCOURS)", LIM, [neuf(), mod("sondages/0/fichier", {"nom": "faux.gef", "texte": "pas un essai"})], {"message": True})
cas("sol", "couche retirée, sondage ajouté", LIM, [neuf(), mod("sondages/0/couches/2/-", 1), mod("sondages/+", 1)])
cas("sol", "fondation ajoutée", LIM, [neuf(), act("ajouter"), mod("B", "3")], {"elements": 2})
# 03/12/2026 · l'écran trié (docs/sol/RIGIDITE_SOL_MOTEUR.md § 9) : les couches sont des LIGNES repliées — leurs champs ne se
# voient que dans la ligne ouverte, que les cas d'avant n'ouvrent pas — et l'essai SANS frottement (cône mécanique) se
# découpe sur qc seul. Ces cas-ci photographient ce que les douze premiers ne montrent plus, ou pas encore.
_S_QC = [neuf(), mod("D", "2"), mod("sondages/0/colle", SOL._essai_qc_demo())]
_S_VERSE = _S_QC + [mod("sondages/0/import/valider", 1)]
cas("sol", "une couche ouverte : ses champs et le bouton du module prudent", REF, [neuf(), mod("ouverte", "0/1")],
    {"sans_message": True})
cas("sol", "essai sans frottement collé : l'aperçu des couches (PARCOURS)", REF, _S_QC, {"sans_message": True})
cas("sol", "essai sans frottement versé au tableau : k entre deux bornes", REF, _S_VERSE, {"avis": "aux DEUX bornes"})
cas("sol", "essai sans frottement, une couche ouverte : M = a × qc et sa borne haute", REF, _S_VERSE + [mod("ouverte", "0/2")],
    {"sans_message": True})
cas("sol", "assise déplacée après le découpage : les couches ne résument plus l'essai (PARCOURS)", LIM,
    _S_VERSE + [mod("B", "0,6"), mod("L", "0,6"), mod("D", "7")], {"avis": "ne résument plus l'essai"})
cas("sol", "… puis « Redécouper l'essai » : l'aperçu revient (PARCOURS)", LIM,
    _S_VERSE + [mod("B", "0,6"), mod("L", "0,6"), mod("D", "7"), mod("sondages/0/redecouper", 1)], {"sans_message": True})
cas("sol", "charge plus légère que les terres enlevées : la pression nette est nulle", LIM, _S_VERSE + [mod("q", "10")])
cas("sol", "… puis la pression brute", LIM, _S_VERSE + [mod("q", "10"), mod("q_net", "false")])
cas("sol", "rapport a hors du domaine refusé (PARCOURS)", LIM, _S_QC + [mod("qc_seul/a_haut", "12")], {"message": True})
# 03/12/2026 · l'essai À FROTTEMENT, vérifié pour la fondation (docs/sol/RIGIDITE_SOL_MOTEUR.md § 10) : coupé à l'assise, affiné,
# nommé par sa classe de Robertson ; la fondation qui change ; le préforage ; le sol organique et son geste.
_S_FS = [neuf(), mod("sondages/0/colle", SOL._essai_fs_demo("croit"))]
_S_FS_VERSE = _S_FS + [mod("sondages/0/import/valider", 1)]
_S_TOURBE = [neuf(), mod("sondages/0/colle", SOL._essai_fs_demo("tourbe")), mod("sondages/0/import/valider", 1)]
cas("sol", "essai à frottement collé : ses couches vérifiées sous le nom de leur sol, l'assise marquée (PARCOURS)", REF, _S_FS,
    {"sans_message": True})
cas("sol", "essai à frottement versé au tableau : le module vient de Robertson", REF, _S_FS_VERSE, {"avis": "Robertson"})
cas("sol", "essai à frottement, une couche ouverte : Ic, classe, rapport M / qc", REF, _S_FS_VERSE + [mod("ouverte", "0/1")],
    {"sans_message": True})
cas("sol", "essai à frottement découpé pour un radier, puis une semelle de 1 m : les couches ne résument plus l'essai (PARCOURS)", LIM,
    [neuf(), mod("B", "6,3"), mod("L", "17,5"), mod("D", "2,25")] + _S_FS_VERSE[1:] + [mod("B", "1"), mod("L", "1")],
    {"avis": "ne résument plus l'essai"})
cas("sol", "essai à frottement préforé, assise au-dessus de la première mesure : k non calculable (PARCOURS)", LIM,
    [neuf(), mod("D", "0,8"), mod("sondages/0/colle", SOL._essai_fs_demo("prefore")), mod("sondages/0/import/valider", 1)],
    {"avis": "k non calculable"})
cas("sol", "essai à frottement, tourbe : la couche organique ouverte et son geste (PARCOURS)", LIM, _S_TOURBE + [mod("ouverte", "0/2")],
    {"sans_message": True})
cas("sol", "… le geste fait : M = 0,5 à 0,7 × qc (PARCOURS)", LIM,
    _S_TOURBE + [mod("ouverte", "0/2"), mod("sondages/0/couches/2/organique", 1)], {"sans_message": True})
# 03/12/2026 · l'assise saisie en COTE (docs/sol/RIGIDITE_SOL_MOTEUR.md § 11) : le tableau du laboratoire donne la cote du
# terrain (52,40) ; en cote, chaque sondage est calculé à sa profondeur (terrain − assise).
_S_COTE = [neuf(), mod("D", "2"), mod("sondages/0/colle", SOL._essai_qc_demo(laboratoire=True)), mod("sondages/0/import/valider", 1),
           mod("cotes/mode", "cote")]
cas("sol", "assise en cote sur la note neuve : la même fondation, dite en cote (PARCOURS)", REF, [neuf(), mod("cotes/mode", "cote")],
    {"sans_message": True})
cas("sol", "tableau du laboratoire versé, puis l'assise en cote : elle part de 50,40", REF, _S_COTE, {"sans_message": True})
cas("sol", "… la cote de l'assise descend à 50,00 : la profondeur suit (PARCOURS)", REF, _S_COTE + [mod("cotes/assise", "50")],
    {"sans_message": True})
cas("sol", "deux sondages à des cotes différentes : chacun à sa profondeur, la vue calée sur les cotes", REF,
    _S_COTE + [mod("sondages/0/copie", 1), mod("cotes/terrains/2", "53")], {"sans_message": True})
cas("sol", "un terrain sous l'assise : à compléter (PARCOURS)", LIM, _S_COTE + [mod("cotes/terrains/1", "49")], {"avis": "SOUS l'assise"})
cas("sol", "cote hors domaine refusée (PARCOURS)", LIM, _S_COTE + [mod("cotes/assise", "20000")], {"message": True})

# ====================================================================== taux d'armature
# refait le 10/11/2026 (Lot Q, docs/site/LOT_Q_QUATRE_MODULES.md § 3) : un QUANTITATIF, sans taux d'utilisation — pas de
# cas « près de 100 % » ; la note neuve porte la poutre type (85,8 kg/m³, recalculée à la main dans tests/test_api_web_taux.py)
cas("taux", "note neuve : la poutre type (85,8 kg/m³)", REF, [neuf()], {"texte": "85,8"}, fichiers=True)
cas("taux", "riche : cadre, cadre intérieur et épingle, retours, peau, portion sans étriers", REF, [calc(TX._note(**TX._RICHE))],
    {"texte": "Sans étriers de 2,00 à 3,00"}, fichiers=True)
cas("taux", "poutre reçue de « Poutres béton armé » (provenance)", REF, [calc(TX._note(**TX._RECUE))], {"texte": "reçue de la poutre V1, le 10/11/2026"})
cas("taux", "deux talons et leur cadre", REF, [neuf(), mod("forme", "deux_talons")], {"sans_message": True})
cas("taux", "14 m : recouvrements de 50 Ø, les zones d'about suivent", REF, [neuf(), mod("L", "14")], {"texte": "Ont suivi"})
cas("taux", "largeur de 5 cm refusée", LIM, [neuf(), mod("b", "5")], {"message": True})
cas("taux", "deux zones qui se recouvrent refusées", LIM, [calc(TX._note(**TX._RICHE)), mod("zones/1/de", "1,5")], {"message": True})
cas("taux", "type employé par une zone : retrait refusé (PARCOURS)", LIM, [neuf(), mod("types/0/-", "1")], {"message": True})
cas("taux", "toutes les zones retirées : sans étriers", LIM, [neuf(), mod("zones/0/-", "1"), mod("zones/0/-", "1"), mod("zones/0/-", "1")],
    {"texte": "Sans étriers sur toute la longueur"})
cas("taux", "ancienne note (v1) : noms gardés, avis", LIM, [calc(TX.NOTE_V1)], {"texte": "Ancienne note"})
cas("taux", "poutre ajoutée (PARCOURS)", LIM, [neuf(), act("ajouter")], {"elements": 2})

# ====================================================================== assemblages : huit configurations, deux modes du pied
_TYPES = ("doubles_cornieres", "plat_ame", "platine_about", "plat_ame_poteau", "doubles_cornieres_poteau", "platine_about_poteau",
          "platine_beton")
MANUEL = "Calcul manuel de la platine (boulons et éléments libres)"


def _relue_sans_V():
    """Une note relue (fichier .stab) dont V_Ed est vide : le site la garde à corriger et suspend le verdict."""
    from api_web import assemblages as AS
    e = AS.nouvel_etat()
    e["assemblages"][0]["values"]["V_Ed"] = None
    return e


def _relue_en_predim():
    """Une note enregistrée par l'ancien écran en MODE prédimensionnement (retiré le 25/11/2026) : le site la relit en
    vérification, la proposition du moteur recopiée (ce que faisait « Appliquer »)."""
    from api_web import assemblages as AS
    e = AS.nouvel_etat()
    e["assemblages"][0]["values"]["mode_calc"] = "PRÉDIMENSIONNEMENT"
    return e


COMPLET = "Vérification complète EN 1993-1-8 + EN 1992-4 (grille régulière)"
cas("assemblages", "note neuve (doubles cornières)", REF, [neuf()], selecteurs=True, fichiers=True)
for _t in _TYPES[1:]:
    cas("assemblages", f"{_t} : neuf", REF, [neuf(), mod("type", _t)], selecteurs=True)
for _t, _ex in (("doubles_cornieres", "BM1"), ("doubles_cornieres", "BM4"), ("plat_ame", "BM1"), ("platine_about", "BM1"),
                ("plat_ame_poteau", "BM2"), ("plat_ame_poteau", "BM4"), ("doubles_cornieres_poteau", "BM3"),
                ("platine_about_poteau", "BM4"), ("platine_beton", "VAL-A"), ("platine_beton", "VAL-M1"), ("platine_beton", "VAL-M3")):
    cas("assemblages", f"{_t} : exemple publié {_ex}", REF, [neuf(), mod("type", _t), mod("exemple", _ex)])
cas("assemblages", "pied de poteau : vérification complète (grille régulière)", REF, [neuf(), mod("type", "platine_beton"), mod("v/mode", COMPLET)],
    selecteurs=True)
# (lot A : f_u selon le tableau 3.3 ANB, 470 au lieu de 510 en S355 — trois charges redescendues dans la bande [95, 100] %)
# (lot de clôture du 27/11/2026 : deux charges redescendues dans la bande — plat d'âme 152 → 132 kN, le cas par défaut
#  tient désormais les pinces de 2d ; platine d'about sur poteau 510 → 450 kN, l'âme portée est cisaillée sur 0,9·hp·tw)
for _t, _v in (("doubles_cornieres", "152"), ("plat_ame", "132"), ("platine_about", "290"), ("plat_ame_poteau", "285"),
               ("doubles_cornieres_poteau", "341"), ("platine_about_poteau", "450")):
    cas("assemblages", f"{_t} : chargé près de 100 % (V_Ed = {_v} kN)", REF, [neuf(), mod("type", _t), mod("v/V_Ed", _v)], {"taux": [95, 100]})
cas("assemblages", "platine_beton : chargé près de 100 % (N_Ed = 1 770 kN, calcul manuel)", REF, [neuf(), mod("type", "platine_beton"), mod("v/N_Ed", "1770")],
    {"taux": [95, 100]})
cas("assemblages", "platine_beton : chargé près de 100 % (N_Ed = 1 610 kN, vérification complète)", REF,
    [neuf(), mod("type", "platine_beton"), mod("v/mode", COMPLET), mod("v/N_Ed", "1610")], {"taux": [95, 100]})
# (25/11/2026, revue de l'écran demandée par le propriétaire) le MODE prédimensionnement n'existe plus : les solutions,
# VÉRIFIÉES par le calcul complet (acier/assemblages/propositions.py), s'ouvrent du résultat — sa capture (doubles
# cornières, HEA 300 sur HEA 400, V_Ed = 200 kN : « AUCUNE combinaison » hier) ; un plat d'âme allongé à 0,6·h ; le cas
# sans solution (« changer le profilé ») ; la bascule refusée ; une note d'hier relue
cas("assemblages", "doubles cornières : V_Ed = 200 kN, la solution conseillée recopiée (4×2 M16 · L150x90x10)", REF,
    [neuf(), mod("v/V_Ed", "200"), act("choisir", role="solution", nom="4×2 M16 · L150x90x10")], {"niveau": "p", "taux": [88, 90]},
    selecteurs=True)
cas("assemblages", "plat d'âme : V_Ed = 30 kN, la solution conseillée recopiée (2 M20 · plat 175×90×8, haut de 0,6·h)", REF,
    [neuf(), mod("type", "plat_ame"), mod("v/V_Ed", "30"), act("choisir", role="solution", nom="2 M20 · plat 175×90×8")],
    {"niveau": "p", "sans_message": True})
cas("assemblages", "platine d'about : V_Ed = 400 kN, aucune solution (changer le profilé de la poutre portée)", LIM,
    [neuf(), mod("type", "platine_about"), mod("v/V_Ed", "400")], {"niveau": "r"}, selecteurs=True)
cas("assemblages", "bascule vers le mode prédimensionnement refusée (le mode n'existe plus)", LIM,
    [neuf(), mod("v/mode_calc", "PRÉDIMENSIONNEMENT")], {"message": True})
cas("assemblages", "note enregistrée en mode prédimensionnement, relue en vérification (proposition du moteur recopiée)", LIM,
    [calc(_relue_en_predim())], {"niveau": "f"})
cas("assemblages", "effort tranchant nul", LIM, [neuf(), mod("v/V_Ed", "0")])
cas("assemblages", "effort illisible refusé", LIM, [neuf(), mod("v/V_Ed", "beaucoup")], {"message": True})
cas("assemblages", "longueur de cornière vidée refusée", LIM, [neuf(), mod("v/LC_u", "")], {"message": True})
cas("assemblages", "profilé personnalisé, hauteur vidée (à compléter)", LIM, [neuf(), mod("v/profil_S", "Personnalisé"), mod("v/hS_u", "")],
    {"niveau": "c"})
cas("assemblages", "note relue avec V_Ed vide (verdict suspendu)", LIM, [calc(_relue_sans_V())], {"niveau": "c"})
cas("assemblages", "pinces trop courtes (e1 = 10 mm)", LIM, [neuf(), mod("v/e1S_u", "10")])
cas("assemblages", "plat d'âme : configuration changée, valeurs gardées", LIM, [neuf(), mod("v/V_Ed", "90"), mod("type", "plat_ame")])
cas("assemblages", "pied : tige retirée (calcul manuel)", LIM, [neuf(), mod("type", "platine_beton"), mod("v/tiges/3/-", 1)])
cas("assemblages", "pied : traction N = −100 kN (vérification complète)", LIM,
    [neuf(), mod("type", "platine_beton"), mod("v/mode", COMPLET), mod("v/N_Ed", "-100")])
cas("assemblages", "assemblage ajouté (platine d'about)", LIM, [neuf(), act("ajouter"), mod("type", "platine_about")], {"elements": 2})
cas("assemblages", "note abîmée", LIM, [ABIMEE])
# (03/12/2026) la HUITIÈME configuration, du site seul : le joint de continuité par éclisses boulonnées (N, V, M par
# combinaisons). Le menu Configuration passe de sept à huit options : les photos des cas ci-dessus ont été regelées ce
# jour-là, sans --accepter (aucun écart de calcul) ; ceux-ci s'y ajoutent
_ECL = [neuf(), mod("type", "eclisses")]
cas("assemblages", "eclisses : neuf (le joint de la note du bureau, deux combinaisons)", REF, _ECL, {"taux": [49, 51]}, selecteurs=True)
for _ex in ("BUREAU", "BM1", "BM2", "BM3"):
    cas("assemblages", f"eclisses : exemple {_ex}", REF, _ECL + [mod("exemple", _ex)])
cas("assemblages", "eclisses : chargé près de 100 % (M = 95 kN·m)", REF, _ECL + [mod("v/combis/0/M", "95")], {"taux": [95, 100]})
cas("assemblages", "eclisses : M = 120 kN·m, la solution qui garde les M20 recopiée (36 M20 · semelles 2 × 3 · âme 3 × 2)", REF,
    _ECL + [mod("v/combis/0/M", "120"), mod("solution", "36 M20 · semelles 2 × 3 · âme 3 × 2")], {"taux": [85, 92]})
cas("assemblages", "eclisses : semelles différentes (extérieur + intérieur en bas), catégorie C, service vérifié", REF,
    _ECL + [mod("v/sym", False), mod("v/dis_i", "Extérieur + intérieur"), mod("v/w_i", "140"), mod("v/cat", "C"), mod("v/classe_boulon", "10.9"),
            mod("v/els", True)], {"niveau": "pf"})
cas("assemblages", "eclisses : traction N = 300 kN et compression N = −300 kN", REF,
    _ECL + [mod("v/combis/0/N", "300"), mod("v/combis/1/N", "-300")], {"niveau": "pf"})
cas("assemblages", "eclisses : pince trop courte (e1 = 20 mm), à corriger", LIM, _ECL + [mod("v/e1_s", "20")], {"niveau": "r"})
cas("assemblages", "eclisses : M = 400 kN·m, V = 300 kN, aucune solution (la poutre ne suffit pas)", LIM,
    _ECL + [mod("v/combis/0/M", "400"), mod("v/combis/0/V", "300")], {"niveau": "r"}, selecteurs=True)
cas("assemblages", "eclisses : IPE 80, aucun boulon ne loge dans la semelle", LIM, _ECL + [mod("v/profil_P", "IPE 80")], {"niveau": "r"})
cas("assemblages", "eclisses : moment illisible refusé", LIM, _ECL + [mod("v/combis/0/M", "beaucoup")], {"message": True})
cas("assemblages", "eclisses : la dernière combinaison ne se retire pas", LIM, _ECL + [mod("v/combis/1/-", 1), mod("v/combis/0/-", 1)],
    {"message": True})
cas("assemblages", "eclisses : neuf rangées de semelle refusées (huit au plus)", LIM, _ECL + [mod("v/nr_s", "9")], {"message": True})
cas("assemblages", "eclisses : venu des doubles cornières, le rédacteur gardé, les pinces du prédimensionnement du joint", LIM,
    [neuf(), mod("v/id_red", "LL"), mod("v/V_Ed", "90"), mod("type", "eclisses")], {"taux": [49, 51]})


# ====================================================================== fondations de grues (module né le 11/11/2026)
# (les quatre classeurs validés par le bureau, repris par « exemple » ; les taux annoncés sont ceux des classeurs, que
# tests/test_fondation_grue_moteur.py tient cellule par cellule ; « v » : le classeur dit LIMITE, ou le cisaillement
# est en zone 3 — docs/beton/FONDATIONS_GRUE.md)
_FG = [neuf(), mod("exemple", "GWW")]
cas("fondation_grue", "note neuve (8 pieux sur semelles, valeurs du classeur BASE)", REF, [neuf()], {"taux": [100, 100], "niveau": "v"}, fichiers=True)
cas("fondation_grue", "classeur BASE", REF, [neuf(), mod("exemple", "BASE")], {"taux": [100, 100], "niveau": "v", "sans_message": True})
cas("fondation_grue", "classeur Greenwood (GWW)", REF, _FG, {"taux": [98, 98], "niveau": "v", "sans_message": True}, fichiers=True)
cas("fondation_grue", "classeur de la variante 4 pieux (cadre)", REF, [neuf(), mod("exemple", "VAR4")], {"taux": [90, 90], "niveau": "p", "sans_message": True},
    fichiers=True)
cas("fondation_grue", "classeur de la variante 8 pieux (poutres primaires à 45°)", REF, [neuf(), mod("exemple", "VAR8")],
    {"taux": [96, 97], "niveau": "f", "sans_message": True}, fichiers=True)
cas("fondation_grue", "Greenwood contre une paroi de pieux sécants", REF, _FG + [mod("cote_b", "paroi")], {"taux": [98, 98], "niveau": "v"})
cas("fondation_grue", "Greenwood, un second groupe de barres (2Ø16) et un 7e cas de la grue (900 + 900 kN)", REF,
    _FG + [mod("support/inf/1/n", "2"), mod("charges/cas/+", "1"), mod("charges/cas/6/A", "900"), mod("charges/cas/6/B", "900")], {"sans_message": True},
    fichiers=True)
cas("fondation_grue", "pieu PAS OK (capacité 40 T) : l'export vers RBAR est bloqué", LIM, _FG + [mod("pieux/capacite", "40")],
    {"niveau": "r", "texte": "Fichier pour RBAR bloqué"}, fichiers=True)
cas("fondation_grue", "cisaillement au-delà de la zone 3 (poutre support de 60 cm de large)", LIM, _FG + [mod("support/b", "60")], {"niveau": "r"})
cas("fondation_grue", "géométrie non respectée (entredistance des pieux 150 cm < 3 Ø)", LIM, _FG + [mod("pieux/entraxe", "150")], {"texte": "Non respecté"})
cas("fondation_grue", "un seul cas de la grue", LIM, _FG + [mod("charges/cas/1/-", "1")] * 5, {"sans_message": True})
cas("fondation_grue", "excentricité hors domaine refusée (e = 80 cm : le pied sortirait de la portée)", LIM, [neuf(), mod("e_support", "80")], {"message": True})
cas("fondation_grue", "diamètre hors de la liste refusé (Ø17)", LIM, [neuf(), mod("support/inf/0/d", "17")], {"message": True})
cas("fondation_grue", "le dernier cas de la grue ne se retire pas", LIM, _FG + [mod("charges/cas/1/-", "1")] * 5 + [mod("charges/cas/0/-", "1")], {"message": True})
# les options de conception du plan (12/11/2026, beton/fondation_grue/conception.py) : elles ne changent aucun calcul ;
# elles changent le fichier « rbar.ouvrage » (photographié : fichiers=True) — docs/beton/FONDATIONS_GRUE_OUVRAGE.md
cas("fondation_grue", "options de conception : retours arrêtés à 10 cm sous la face opposée, mise en page du châssis 8,00 m", REF,
    _FG + [mod("conception/support/retour", "arret"), mod("conception/semelle/retour", "arret"), mod("conception/mise_en_page", "800")],
    {"taux": [98, 98], "niveau": "v", "sans_message": True}, fichiers=True)
cas("fondation_grue", "retour plus haut que la poutre : le fichier pour RBAR est bloqué", LIM, _FG + [mod("conception/support/retour_mm", "650")],
    {"taux": [98, 98], "avis": "ne tient pas dans la hauteur"}, fichiers=True)
cas("fondation_grue", "option de conception hors domaine refusée (longueur scellée plus longue que la barre)", LIM,
    [neuf(), mod("conception/perfos/scelle_mm", "900")], {"message": True})
cas("fondation_grue", "fondation ajoutée, passée en cadre de 4 pieux", LIM, [neuf(), act("ajouter"), mod("type", "cadre4")], {"elements": 2})
cas("fondation_grue", "note abîmée (châssis négatif)", LIM, [calc({"version": 1, "fondations": [{"type": "semelles8", "chassis": -5}], "actif": 0})],
    {"erreur": True})

# ---- le GÉNÉRATEUR SAF, fondation de grue (14/11/2026, docs/saf/GENERATEUR_SAF.md) : la dalle type du cahier des charges
# (8,00 × 8,00 × 0,50 m, C30/37, châssis saisi 6 × 6 m, appuis 0,50 × 0,50 m, les trois jeux de réactions) — la contrainte
# de contact face à la limite, par raideur de sol (k = 2 ; 5 ; 10 cochés « SCIA », 20 et 30 affichés). Les fichiers
# (le SAF .xlsx, la note PDF : binaires — lot 5) ne sont pas photographiés ici : tests/test_api_web_saf.py compare le SAF
# à l'octet au moteur, tests/test_saf_grue_note.py lit la note page par page.
_SAF_JEUX = [(350, 440, 440, 350), (150, 150, 550, 550), (135, 100, 800, 135)]
_SAF = [neuf()] + [p for j, P in enumerate(_SAF_JEUX) for p in ([mod("reactions/+", "1")] if j else []) + [mod(f"reactions/{j}/P/{i}", str(v)) for i, v in enumerate(P)]]
cas("saf", "note neuve (poids propre seul, export éteint)", REF, [neuf()], {"niveau": "n"}, selecteurs=True)
cas("saf", "dalle type, trois jeux de réactions (cahier des charges § 11)", REF, _SAF, {"taux": [224, 226], "niveau": "r", "sans_message": True})
cas("saf", "dalle type sous une limite de 1,15 kg/cm² (près de 100 %)", REF, _SAF + [mod("limite", "1,15")], {"taux": [97, 99], "niveau": "f"})
# (relecture du lot 4 : le résumé de la note est le plus défavorable du sol ET du ferraillage — ici le sol à 98 %, un
# treillis à 100 % : le résumé dit 100 %, toujours « conforme, attention »)
cas("saf", "la dalle de « Proposer » pour h = 0,50 m : 10,70 × 10,70 m sous la limite", REF, _SAF + [mod("dalle/Lx", "10,7"), mod("dalle/Ly", "10,7")],
    {"taux": [97, 100], "niveau": "f"})
cas("saf", "châssis Liebherr 132 HC de la bibliothèque, appuis réels à 45°", REF,
    [neuf(), act("choisir", role="chassis", nom="Liebherr Châssis 132 HC – 4,6 m × 4,6 m")] + _SAF[1:], {"niveau": "r", "sans_message": True})
cas("saf", "dalle 10 × 10, plots coulés en place 2,00 × 2,00 × 0,35", REF, _SAF + [mod("grue/plots/type", "coule"), mod("dalle/Lx", "10"), mod("dalle/Ly", "10")],
    {"niveau": "r", "sans_message": True})
cas("saf", "une surface d'appui hors de la dalle : calcul impossible, export éteint", LIM, _SAF + [mod("grue/position", [1.05, 0.0])], {"niveau": "x"})
cas("saf", "deux valeurs de k égales refusées", LIM, [neuf(), mod("sol/k/1/k", "2")], {"message": True})
cas("saf", "L_x illisible refusée", LIM, [neuf(), mod("dalle/Lx", "abc")], {"message": True})
cas("saf", "nom de 61 caractères refusé", LIM, [neuf(), mod("nom", "x" * 61)], {"message": True})
cas("saf", "contour : le dernier sommet de trop ne se retire pas (trois au moins)", LIM,
    [neuf(), mod("dalle/forme", "contour"), mod("dalle/sommets/0/-", "1"), mod("dalle/sommets/0/-", "1")], {"message": True})
cas("saf", "un jeu ajouté puis retiré, une valeur de k ajoutée", LIM, _SAF + [mod("reactions/+", "1"), mod("reactions/3/-", "1"), mod("sol/k/+", "1")],
    {"niveau": "r", "sans_message": True})
cas("saf", "fondation ajoutée (deux fondations dans la note)", LIM, _SAF + [act("ajouter")], {"elements": 2})
cas("saf", "note abîmée (épaisseur négative)", LIM, [calc({"version": 1, "fondations": [{"dalle": {"h": -1}}], "actif": 0})], {"erreur": True})

# ---- PRIX DES GRUES (15/11/2026, docs/site/PRIX_GRUES.md) : un module à CARNET — la base des prix n'est pas dans la note,
# l'écran la joint à chaque requête ; ici la base de TEST du dépôt (tests/carnets_essai.py : montants fictifs, loueurs A/B/C),
# le jour des écussons figé au 14/11/2026 (en tête de test_reference_refonte.py). Le cas T1 est le test d'acceptation du
# cahier (§ 13.1), joué comme un utilisateur (les choix Oui/Non des postes : tests/test_api_web_prix_grues.py) ; ses
# deux prix forcés sont ceux de la base de test (une seule source : ils changent avec elle).
with open(os.path.join(RACINE, "tests", "donnees", "prix_grues_base_test.json"), encoding="utf-8") as _f:
    _PG_FORCES = {k: f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")
                  for k, v in json.load(_f)["tests_acceptation"][0]["prix_forces"].items()}
_PG_T1 = [neuf(), mod("g/cas", "Grue tour - Loueur A"), mod("g/grue", "G004"), mod("g/periode/mode", "dates"),
          mod("g/periode/debut", "2025-09-01"), mod("g/periode/fin", "2026-05-01"), mod("g/hsc_m", "25"), mod("g/conduite", "cabine"),
          mod("g/quantites/TW_CH", "5"), mod("g/forces/MONT/prix", _PG_FORCES["MONT"]), mod("g/forces/MONT/justification", "devis du loueur"),
          mod("g/forces/DEMONT/prix", _PG_FORCES["DEMONT"]), mod("g/forces/DEMONT/justification", "devis du loueur")]
cas("prix_grues", "note neuve (la base de test jointe)", REF, [neuf()], {"sans_message": True})
cas("prix_grues", "T1 du cahier : grue tour 125 EC-B (> 39 m HSC), 8 mois, montage et démontage forcés", REF, _PG_T1, {"sans_message": True})
cas("prix_grues", "Base des prix : le dossier du Loueur A et l'échange de son fichier", REF,
    [neuf(), mod("page", "base"), mod("vb/loueur", "Loueur A"), mod("vb/prep/retour", "15/12/2026")], {"sans_message": True})
cas("prix_grues", "Fondations : la grille des grues tour avec démolition", REF, [neuf(), mod("page", "fondations"), mod("vf/demolition", "avec")])
cas("prix_grues", "repère vide refusé", LIM, [neuf(), mod("nom", "  ")], {"message": True})
cas("prix_grues", "prix forcé illisible refusé", LIM, _PG_T1[:3] + [mod("g/forces/MONT/prix", "beaucoup")], {"message": True})
cas("prix_grues", "contrôle d'import sans fichier refusé", LIM, [neuf(), mod("page", "import")], {"message": True})
cas("prix_grues", "grue ajoutée (deux grues dans le projet)", LIM, _PG_T1 + [act("ajouter")], {"elements": 2})
