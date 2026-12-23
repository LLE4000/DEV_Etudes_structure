# -*- coding: utf-8 -*-
"""Les TEXTES du module « Prix des grues » qui se lisent à l'impression (cahier § 11.1, § 11.3) : l'encadré « Ce qui est
calculé » de chaque logique et la présentation de l'outil (bouton « ? »). Une seule source pour le rapport PDF et l'écran.

Aucun prix ici : le taux de la contribution environnementale vient de la base (``contribution``) ; les jours facturés par
mois et les heures normales viennent des réglages (``jours_par_mois``, ``heures_normales``) — un texte figé à « × 20 » ou
« 8 h » contredisait les hypothèses dès que le réglage changeait (audit du 28/11/2026, PG-13)."""
from typing import Dict, List, Optional

from grues.prix import base as B
from grues.prix.periode import JOURS_PAR_MOIS

from . import prix_grues_commun as PC

HEURES_NORMALES = B.reglages({})["heures_normales"]      # (la valeur par défaut du réglage, lue dans le moteur)

# (la logique MA se compte en JOURS : la ligne des mois ne la concerne pas)
COMMUN = "Mois = mois complets + fraction du mois entamé. Jours facturés = mois × {jpm}."

LOGIQUES: Dict[str, List[str]] = {
    "T": ["Location : prix par jour selon le châssis × jours facturés. Châssis hors standard : prix par semaine × semaines. "
          "Châssis roulant : + le châssis, les rails au mètre, leur pose et leur transport.",
          "Électricité : consommation kWh/mois × prix du kWh × mois ; sinon forfait par jour.",
          "Montage et démontage : forfaits du loueur, transport compris.",
          "Accessoires : prix par jour × jours facturés ; montage et démontage au forfait.",
          "Grutier : heures par jour × jours × taux ; au-delà de {hn} h par jour, taux des heures sup.",
          "Fondation : prix réels de nos chantiers pour la même grue et le même type de fondation ; sinon le tableau.",
          "Total arrondi à l'euro, séparé en matériel et main-d'œuvre."],
    "R": ["Location : prix par jour × jours facturés.",
          "Électricité : kWh/mois × prix du kWh × mois si la consommation est connue ; sinon forfait par jour.",
          "Montage, démontage, transport des poids de test : forfaits du loueur.",
          "Conduite : télécommande par défaut.",
          "Accessoires, grutier, fondation et total : comme la grue tour."],
    "MS": ["Location : prix par jour × jours facturés (sans opérateur ; avec opérateur si on le choisit, et alors sans ligne grutier).",
           "Transport et montage, démontage : forfaits du loueur.",
           "Carburant : selon le tarif du loueur.",
           "Grutier : heures par jour × jours × taux ; au-delà de {hn} h, taux des heures sup.",
           "Total arrondi à l'euro, séparé en matériel et main-d'œuvre."],
    "MA": ["Location : prix horaire × heures facturées par jour × jours. Minimum 5 h jusqu'à 80 t, 8 h au-delà, {hn} h par jour sur plusieurs jours.",
           "Heures au-delà de {hn} h : supplément heures sup.",
           "Déplacement de la grue : prix horaire × heures de trajet et de montage sur place.",
           "Déplacement du personnel : prix par trajet, si la location dure plus d'un jour.",
           "Ballast : transport au forfait, majoré le samedi, le dimanche et la nuit.",
           "Nuit, samedi, dimanche, férié : supplément horaire. Rigger, chef de levage et services si on les choisit.",
           "Contribution environnementale : {contribution} des lignes du loueur.",
           "Total arrondi à l'euro."],
}
NOMS = {"T": "Grue tour (T)", "R": "Grue à montage rapide (R)", "MS": "Grue mobile, grutier à part (MS)", "MA": "Grue mobile, grutier compris (MA)"}

# (la demande au chantier — le fichier envoyé, renvoyé, importé — n'est pas encore faite : docs/site/PRIX_GRUES.md § 7.1 ;
#  « bientôt » se retire quand elle le sera, comme sur les boutons de la page Fondations ; PG-14)
PRESENTATION = [
    ("Ce qu'il fait.", "Il calcule le prix d'une grue pour un chantier : grue tour, grue à montage rapide ou grue mobile. On choisit la grue, "
                       "les dates et les heures du grutier. Il sort le prix détaillé, poste par poste, avec la source de chaque prix."),
    ("D'où viennent les prix.", "Des loueurs : une fois par an, on leur envoie un fichier Excel avec nos grues et nos prix, ils le corrigent "
                                "et on le réimporte. Des fondations réellement payées sur nos chantiers : on leur enverra un fichier Excel "
                                "pré-rempli, ils le renverront avec les montants (bientôt). De nos réglages : prix de l'électricité, jours "
                                "par mois, taux."),
    ("Comment on sait si c'est fiable.", "Chaque prix porte un écusson : À jour, À vérifier ou Pas à jour."),
    ("Ce qu'on en fait.", "On chiffre l'installation de chantier, on imprime le rapport pour le faire valider, et on garde le prix de chaque "
                          "grue, chantier par chantier."),
]
CYCLES = [("Loueurs", ["fichier envoyé au loueur", "rempli par le loueur", "importé et contrôlé", "prix à jour"]),
          ("Fondations (bientôt)", ["fichier envoyé au chantier", "renvoyé", "importé et validé", "prix de la fondation à jour"])]


def _nombre(x, defaut: float) -> str:
    """« 20 », « 21,5 » : un RÉGLAGE (une saisie de la Base des prix) écrit tel que gardé, par l'écrivain du module
    (``prix_grues_commun.nombre`` : « {v:g} » puis « . » → « , » en écrivait un troisième, sans les milliers ; lot DH,
    étape 4, P11 — K5.3d/K4.9)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        v = float(defaut)
    if v != v or v <= 0:
        v = float(defaut)
    return PC.nombre(v, PC.SAISIE)


def ce_qui_est_calcule(logique: str, contribution: Optional[str] = None, jours_par_mois=None, heures_normales=None) -> List[str]:
    """Le texte de l'encadré d'une logique : la ligne des mois (pas pour MA, comptée en jours), puis le bloc de la logique —
    le taux de la contribution environnementale lu dans la base (inconnu : « un pourcentage »), les jours facturés par mois
    et les heures normales lus dans les réglages."""
    f = {"contribution": contribution or "un pourcentage", "jpm": _nombre(jours_par_mois, JOURS_PAR_MOIS),
         "hn": _nombre(heures_normales, HEURES_NORMALES)}
    bloc = [t.format(**f) for t in LOGIQUES.get(logique, [])]
    return ([] if logique == "MA" else [COMMUN.format(**f)]) + bloc
