# -*- coding: utf-8 -*-
"""Les LISTES et les réglages du générateur du site (site/web/construire.py) que les suites de tests lisent SEULES :
les modules absorbés (REDIRECTIONS), les établis compacts, les modules qui font leur note PDF et la recette de leur note
« riche » (NOTES_RELEVE), le paquet de la note (polices, refus, sources), les paquets empaquetés entiers, les modules à
gabarit.

Une SOURCE : construire.py les importe d'ici (``construire.NOTE_PDF`` est cet objet-ci). Ce fichier est à part pour
qu'une suite qui n'a besoin que d'une liste ne charge pas le générateur — dont l'import lit les fichiers de TOUS les
modules (api_web/registre.py, pour les adresses) : elle serait rejouée au moindre changement d'un module qu'elle ne
calcule pas (docs/TESTS.md, « Travailler sur un module », 28/11/2026). Bibliothèque standard seule ; rien n'est lu ni
importé du dépôt ici. Hors du paquet du moteur, et jamais publié (site/web/.assetsignore).
"""
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))

# Les modules ABSORBÉS par un autre (docs/site/DALLES_FUSION.md § 2.4) : ancien module → module qui le sert. Leur page
# est une REDIRECTION vers celle du module qui les sert, qui garde l'adresse (?note=…, ?nom=…) : une ancienne note
# s'ouvre dans le module fusionné. Ils ne sont plus au registre (leur écran est retiré : le routeur ne les sert plus), sont
# masqués de l'accueil (MASQUES, site/web/modules_site.py), et js/modules.js les porte avec « vers » — la table
# d'alias que js/notes.js lit pour ouvrir leurs notes par la bonne page.
REDIRECTIONS = {"predalle": "dalle"}

# L'établi COMPACT (l'arborescence de la note à gauche, le dessin et son en-tête au centre, un bloc de résultats par
# section à droite), sur ces modules seulement (docs/site/REFONTE_ETABLI.md) : les modules béton armé, leurs fonctions
# aux mêmes places (api_web/etabli_compact.py) ; les autres gardent l'établi d'avant. (Ouvrir un calcul n'écrit rien —
# décision D1 — vaut pour TOUS les modules depuis le 10/11/2026 : chaque carte de l'accueil ouvre le calcul directement,
# la note est provisoire jusqu'à la première modification, « Enregistrer comme note… » est sur toute page d'établi :
# ``page_module``.)
ETABLI_COMPACT = ("poutre", "dalle", "corniere", "bois", "age", "taux", "fondation_grue", "garde_corps", "flambement", "profil", "sol", "soudures", "plancher", "assemblages", "saf", "prix_grues")
# … et parmi eux, ceux dont la colonne de gauche est COMPACTE (docs/site/DALLES_FUSION.md § 1, revue avec l'ingénieur
# le 09/11/2026) : ni titre « Données », ni en-tête « POUTRES (n) », ni arborescence — l'en-tête du panneau porte la
# LIGNE de l'élément ouvert (son nom qu'un clic modifie, la liste des éléments, copier, supprimer : le moteur la rend
# avec ``etabli_compact.arbre(…, compact=True)``, js/etabli.js la pose dans l'emplacement ``.et-elt``) à côté
# d'« Annuler » et « Rétablir » (tests/test_site_web.py lie ce tuple à ce que le moteur rend).
ARBRE_COMPACT = ("dalle", "poutre", "corniere", "bois", "age", "taux", "fondation_grue", "garde_corps", "flambement", "profil", "sol", "soudures", "plancher", "assemblages", "saf", "prix_grues")
# … et parmi eux, ceux dont « Annuler », « Rétablir » et « Replier les données » sont en haut à gauche du DESSIN, près du
# titre de la section, au PC et à la tablette (la dalle, demande du propriétaire du 13/11/2026 — docs/site/DALLES_FUSION.md
# § 8.2 ; la poutre au lot 4, la discipline commune E15) : la ligne de l'élément garde la place pour son nom, à droite le
# cadenas, copier, supprimer. Au téléphone, le dessin est un onglet à part : les trois restent dans l'en-tête des données
# (css/etabli.css choisit, selon le format).
OUTILS_AU_DESSIN = ("dalle", "poutre")
# … et parmi eux, ceux dont l'écran est la disposition « PHRASE » (une phrase en tête, le dessin, une seule carte : le
# cahier de l'écran des soudures, docs/acier/SOUDURES_SITE.md, 04/12/2026) : le <body> porte data-disposition="phrase",
# que la feuille du module lit (css/modules/<clé>.css) et qui fait charger à l'établi, ET À LUI SEUL, la couche
# d'interaction du module (js/<clé>.js, monterPhrase) — rien d'autre ne change pour les autres modules.
DISPOSITION_PHRASE = ("soudures",)

# … et parmi eux, ceux dont le site fait la NOTE PDF (le module rend « telecharger note_pdf », docs/site/MODULES_SITE.md
# § 4 quinquies — décision de l'ingénieur du 09/11/2026 : les notes PDF de Streamlit passent sur le site) : leur bouton
# « Note PDF » s'allume sur leur page, compacte ou non, aux trois emplacements (``allumer_note_pdf``) ; les autres le
# gardent grisé, « bientôt ». Chaque clé a sa note « riche » dans ``NOTES_RELEVE`` (le relevé du paquet de la note).
NOTE_PDF = ("poutre", "dalle", "garde_corps", "soudures", "plancher", "assemblages", "corniere", "fondation_grue", "profil", "saf", "prix_grues",
            "bois", "taux", "age")

# les paquets de calcul propres au site, empaquetés ENTIERS (un import paresseux n'y manque jamais) ; acier et plancher,
# qui portent aussi les écrans Streamlit, sont relevés fichier par fichier
PAQUETS_ENTIERS = ("api_web", "beton", "bois", "sol", "flambement", "rdm", "saf", "grues")

NOTE_SOURCES = os.path.join(RACINE, "site", "note_pdf")
NOTE_POLICES = ("Carlito-Regular.ttf", "Carlito-Bold.ttf", "Carlito-Italic.ttf", "Poppins-Medium.ttf",
                "DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
# refusés pendant la note (comme dans le navigateur : rien de tout cela n'y est) ; numpy est PERMIS — le travailleur le
# charge à la demande — et son chargement est relevé
NOTE_REFUS = ("fontTools", "_rl_accel", "rl_accel", "streamlit", "matplotlib", "pandas", "scipy", "pymupdf", "fitz")
# La note « riche » de chaque module de NOTE_PDF : du code qui pose ``etat`` par les MÊMES fonctions que l'écran (les
# états proposés par les lots qui ont porté chaque note, docs/site/MODULES_SITE.md § 4 quinquies) ; elle doit passer
# par les chemins rares de sa note (plusieurs éléments, les deux types, les deux modes…), sinon un fichier manquerait
# au navigateur. tests/test_site_web.py rejoue chacune, paquets déballés seuls.
NOTES_RELEVE = {
    "poutre": """
from api_web import poutre as P
etat = P.nouvel_etat()
for ch, v in ((["sections", 0, "M_inf"], 120), (["sections", 0, "V"], 80), (["sections", 0, "inf", "+"], 1), (["sections", 0, "etriers", "+"], "epingle"),
              (["sections", "+"], 1), (["sections", 1, "M_sup"], 90), (["sections", 0, "laterales", "n"], 1)):
    P.modifier(etat, ch, v)
P.gerer_elements(etat, "dupliquer")
""",
    # une dalle coulée (renfort, treillis par nappe, deux sections) puis une prédalle (renfort secondaire)
    "dalle": """
from api_web import dalle as P
etat = P.nouvel_etat()
for ch, v in ((["sections", 0, "My_inf"], 28), (["sections", 0, "Mx_sup"], 12), (["sections", 0, "V"], 60), (["enrobage"], 0),
              (["sections", 0, "faces", "inf_x", "couches", "+"], 1), (["sections", 0, "faces", "inf_x", "couches", 1, "type"], "barres"),
              (["sections", 0, "nappes", "sup", "treillis"], "8/10/100/150"), (["sections", "+"], 1), (["sections", 1, "My_sup"], 30)):
    assert P.modifier(etat, ch, v) is None, ch
P.gerer_elements(etat, "ajouter")
for ch, v in ((["type"], "predalle"), (["sections", 0, "My_inf"], 22), (["sections", 0, "faces", "inf_y", "couches", "+"], 1)):
    assert P.modifier(etat, ch, v) is None, ch
""",
    # une fixation latérale à l'Eurocode, puis un garde-corps mural, puis un garde-corps en U avec « Cumuler qh et qv » :
    # sa note a une PAGE DE SUITE (le récapitulatif de la page 1, la bibliothèque de la page 2 : acier/garde_corps/note.Suite),
    # un chemin que les deux premiers ne prennent pas (relecture du 09/11/2026)
    "garde_corps": """
from api_web import garde_corps as G
etat = G.nouvel_etat()
for ch, v in ((["fixation", "type"], "laterale"), (["methode", "mode"], "eurocode")):
    assert G.modifier(etat, ch, v) is None, ch
G.gerer_elements(etat, "ajouter")
assert G.modifier(etat, ["type"], "murale") is None
G.gerer_elements(etat, "ajouter")
for ch, v in ((["geometrie", "forme"], "U"), (["charges", "cumul"], True)):
    assert G.modifier(etat, ch, v) is None, ch
""",
    # la console C3 (Eurocode), puis une C5 sur IPE 300 à l'ELS. (04/12/2026, l'écran « phrase ») La note neuve n'a plus de
    # cas par défaut (décision § 18.2 : la feuille des préréglages) : la C3 d'avant y est POSÉE, par le même chemin que
    # l'écran — sinon la recette relevait un cas vide et ne passait plus par la méthode Eurocode.
    "soudures": """
from api_web import soudures as S
etat = S.nouvel_etat()
# (24/12/2026 : un gabarit choisi attend SA charge, sinon la note n'imprime aucun calcul)
for ch, v in ((["config"], "C3"), (["efforts", "V"], "60")):
    assert S.modifier(etat, ch, v) is None, ch
S.gerer_elements(etat, "ajouter")
for ch, v in ((["config"], "C5"), (["params", "profil"], "IPE 300"), (["methode", "mode"], "els"), (["efforts", "My"], "40"), (["efforts", "Vz"], "80")):
    assert S.modifier(etat, ch, v) is None, ch
""",
    # le hourdis d'exemple, puis la dalle coulée d'exemple (ses fiches réunies)
    "plancher": """
import copy
from api_web import plancher as PL
etat, d = PL.exemple("hourdis"), PL.exemple("dalle")
etat["cas"] += copy.deepcopy(d["cas"])
for k in ("engins", "repartiteurs", "hourdis"):
    etat["fiches"][k] += [f for f in d["fiches"][k] if f not in etat["fiches"][k]]
""",
    # les huit configurations et le pied de poteau dans ses deux modes : tous les générateurs, en A3 (lot NA3 du
    # 12/12/2026 : toute note d'assemblages est en A3, acier/assemblages/note_a3.py)
    "assemblages": """
from api_web import note_assemblages as NA
etat = NA.etat_releve()
""",
    # deux cornières d'appui (intégration du 10/11/2026, docs/acier/CORNIERE_MOTEUR.md § 12) : la première en configuration
    # A, méthode historique, avec R_ELU saisie et la largeur d'appui a (la ligne L_eff) ; la seconde retournée (B, mode
    # équilibre verrouillé) avec l'ancrage à Y = 45 et sans jeu dy — la section nette, les formules de B, la garde du site
    "corniere": """
from api_web import corniere as K
etat = K.nouvel_etat()
for ch, v in ((["R"], "42,76"), (["R_ELU"], "68,9"), (["a"], "100")):
    assert K.modifier(etat, ch, v) is None, ch
K.gerer_elements(etat, "ajouter")
for ch, v in ((["configuration"], "B"), (["dy"], "0"), (["Y"], "45"), (["support"], "poutre"), (["support_haut"], "160"),
              (["support_bas"], "150"), (["type_ancrage"], "chimique")):
    assert K.modifier(etat, ch, v) is None, ch
K.gerer_elements(etat, "ajouter")
for ch, v in ((["etat_limite"], "ELU"), (["R"], "60"), (["mode"], "equilibre"), (["type_ancrage"], "traversant"), (["entraxe"], "80"),
              (["rondelles"], "2"), (["profondeur"], "200")):
    assert K.modifier(etat, ch, v) is None, ch
""",
    # trois fondations de grue (docs/beton/FONDATIONS_GRUE.md § 6) : le classeur Greenwood avec une paroi de pieux sécants du
    # côté b, un second groupe de barres et un septième cas de la grue ; la variante 4 pieux avec un pieu PAS OK (les
    # bandes rouges, la conclusion « non conforme ») ; la variante 8 pieux — les trois schémas, leurs dessins, leurs tableaux
    "fondation_grue": """
from api_web import fondation_grue as FG
etat = FG.nouvel_etat()
for ch, v in ((["exemple"], "GWW"), (["cote_b"], "paroi"), (["support", "inf", "1", "n"], "2"), (["charges", "cas", "+"], "1"),
              (["charges", "cas", "6", "B"], "900"), (["charges", "cas", "6", "A"], "350")):
    assert FG.modifier(etat, ch, v) is None, ch
FG.gerer_elements(etat, "ajouter")
for ch, v in ((["exemple"], "VAR4"), (["pieux", "capacite"], "500")):
    assert FG.modifier(etat, ch, v) is None, ch
FG.gerer_elements(etat, "ajouter")
assert FG.modifier(etat, ["exemple"], "VAR8") is None
""",
    # trois barres en acier (docs/acier/BARRES_ACIER.md) : une barre chargée aux deux méthodes (une charge ponctuelle sur
    # la charge répartie, le dessin de la barre et ses enveloppes, la comparaison, les paramètres à confirmer) ; un poteau
    # en efforts imposés, comprimé et fléchi, en tube rectangulaire (la section dessinée, le flambement, l'annexe A et
    # ses longues formules coupées) ; une poutre continue à l'Eurocode seul (trois travées, les indices des portées)
    # le Générateur SAF : la dalle type sur un châssis de la bibliothèque, des plots, une note de raideur du sol reprise (son
    # annexe) ; puis une fondation en contour, châssis saisi de 4 × 4 m tourné de 30° (il tient dans la dalle), sans réaction (le
    # poids propre seul) ; la note s'ouvre sur la première (le harnais lit son verdict et le retrouve dans la note)
    "saf": """
from api_web import saf as P, sol as SOL
etat = P._avec(dalle={"Lx": 9.0, "Ly": 9.0}, grue={"chassis": "liebherr-132hc-chassis-4600", "plots": {"type": "coule", "a": 2.0, "b": 2.0, "h": 0.35}})
for ch, v in ((["projet", "projet"], "Projet"), (["projet", "grue"], "132 HC"), (["sol", "reprise"], {"nom": "Sol", "chantier": "", "etat": SOL.nouvel_etat()})):
    assert P.modifier(etat, ch, v) is None, ch
P.gerer_elements(etat, "ajouter")
for ch, v in ((["dalle", "forme"], "contour"), (["dalle", "sommet", "+"], {"x": 4.0, "y": 10.0}), (["grue", "a"], "4"), (["grue", "b"], "4"),
              (["grue", "beta"], 30), (["grue", "rect", "angle"], "45")):
    assert P.modifier(etat, ch, v) is None, ch
etat["actif"] = 0
""",
    # le Prix des grues : son rapport a besoin de la BASE (le carnet du module) — une mini-base FICTIVE, écrite ici (jamais
    # un fichier de prix : il entrerait dans le paquet du site), jointe à la requête comme l'écran la joint
    "prix_grues": """
import json as _j
from api_web import prix_grues as P
BASE = {"version": "relevé", "loueurs": [{"id": "A", "nom": "Loueur", "role": "", "contact": {}, "catalogues": ["Tour"], "questions": []}],
        "cas": [{"nom": "Tour", "code_calcul": "T", "loueur": "Loueur", "type": "Grue tour"}],
        "champs_grues": {"T": [{"cle": "location_jour_chassis_standard", "libelle": "Location", "unite": "€/J", "categorie": "prix",
                                "fourni_par": "loueur du catalogue", "essentiel": True}]},
        "grues": [{"id": "G1", "cas": "Tour", "modele": "Grue", "location_jour_chassis_standard": 1.0, "annee_tarif": 2026}],
        "postes": [{"code": "GRUTIER", "poste": "Grutier", "unite": "€/h", "prix_par_cas": {"Tour": 1.0}}],
        "postes_par_logique": {"T": ["GRUTIER"]}, "parametres": [], "fondations_tableau": []}
carnet = [BASE]      # (un module à carnet : la recette le déclare, le relevé le joint à la requête, comme l'écran)
etat = P.nouvel_etat()
etat["grues"][0].update(cas="Tour", grue="G1", periode={"mode": "mois", "mois": 2})
P.gerer_elements(etat, "ajouter")
etat["grues"][1].update(grue="G1", forces={"GRUTIER": {"prix": 2, "justification": ""}})
etat["actif"] = 0
""",
    "profil": """
from api_web import profil as P
etat = P.nouvel_etat()
assert P.modifier(etat, ["cas", 1, "charges", "+"], "P") is None
P.gerer_elements(etat, "ajouter")
for ch, v in ((["mode"], "efforts"), (["efforts", "elu", "N"], "400"), (["efforts", "elu", "My"], "45"), (["efforts", "elu", "Vz"], "30"),
              (["efforts", "service", "N"], "290"), (["efforts", "service", "My"], "32"), (["efforts", "service", "Vz"], "21")):
    assert P.modifier(etat, ch, v) is None, ch
P.choisir_section(etat, "profil", "RHS 300x100x8")
P.gerer_elements(etat, "ajouter")
for ch, v in ((["modele"], "continue"), (["travees", "+"], 1), (["methodes"], "ec3")):
    assert P.modifier(etat, ch, v) is None, ch
""",
    # trois poutres bois (docs/bois/POUTRE_BOIS_MOTEUR.md § 10) : une solive C24 en charges SURFACIQUES (g, q, entraxe) ; un
    # linteau en CHÊNE D30 (feuillu : k_c,90 = 1, k_h sans majoration), maintenu aux appuis seulement (le déversement), poids
    # propre non compté, qui ne tient pas ; une poutre GL28c SUR MESURE, entretoisée, classe de service 2, effet système, appui
    # non vérifié, contre-flèche (w_net,fin), limites L/400 et L/300 — les trois types de bois, les deux modes de charge, chaque
    # branche de la planche. La note s'ouvre sur la solive (le harnais lit son verdict et le retrouve dans la note)
    "bois": """
from api_web import bois as B
etat = B.nouvel_etat()
for ch, v in ((["nom"], "Solive S1"), (["charges", "mode"], "surfacique"), (["charges", "g"], "1,8"), (["charges", "q"], "2,5"),
              (["charges", "entraxe"], "0,5")):
    assert B.modifier(etat, ch, v) is None, ch
B.gerer_elements(etat, "ajouter")
for ch, v in ((["nom"], "Linteau chêne"), (["essence"], "chene"), (["L"], "3"), (["charges", "G"], "4"), (["charges", "Q"], "6"),
              (["charges", "nature"], "C"), (["charges", "poids_propre"], False), (["appui", "a"], "120"), (["maintien", "type"], "appuis")):
    assert B.modifier(etat, ch, v) is None, ch
B.gerer_elements(etat, "ajouter")
for ch, v in ((["nom"], "Poutre GL"), (["bois"], "GL28c"), (["standard"], "mesure"), (["b"], "140"), (["h"], "450"), (["L"], "6"),
              (["charges", "G"], "3"), (["charges", "Q"], "5"), (["charges", "nature"], "B"), (["maintien", "type"], "entretoises"),
              (["maintien", "entraxe"], "2,5"), (["service"], "2"), (["systeme"], True), (["appui", "verifier"], False),
              (["contre_fleche"], "10"), (["lim_inst"], "400"), (["lim_fin"], "300")):
    assert B.modifier(etat, ch, v) is None, ch
etat["actif"] = 0
""",
    "taux": """
from api_web import taux as T
etat = T._note(L=14.0, **T._RECUE)
etat["poutres"] = [T.nouvel_etat()["poutres"][0], T._note(nom="V1", forme="deux_talons", **T._TALONS, **T._RICHE)["poutres"][0], etat["poutres"][0]]
etat = T.normaliser(etat)
""",
    "age": """
from api_web import age as A
etat = A._etat_meteo(True)
etat["coulages"] += A._etat_releve(essai={"actif": True, "age": 3.0, "eprouvette": "cube", "mpa": 18.0, "caler": True})["coulages"] + A.nouvel_etat()["coulages"]
etat["coulages"][2].update(date="2026-01-12", objectifs=[A.EN.nouvel_objectif("Décoffrage"), A.EN.nouvel_objectif("Désétaiement")])
etat["coulages"][2]["temperature"]["T"] = -2.0
for o, age in zip(etat["coulages"][2]["objectifs"], (50.0, 40.0)):
    o["age"] = age
etat = A.normaliser(etat)
""",
}

# les modules qui ont un GABARIT DU BUREAU (lot 6 : api_web/gabarit.py — le module déclare GABARIT), dans l'ordre de la page
MODULES_GABARIT = ("poutre", "dalle")
