# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF, sur le site, des modules dont la note est faite de CAS : « Garde-corps », « Soudures », « Charges sur plancher ».

Le générateur d'un module (``acier/garde_corps/note.py``, ``acier/soudures/note.py``, ``plancher/charges/note.py``) fait le document
ENTIER (``generer_document`` : la garde, le récapitulatif quand la note a plusieurs cas, puis la note A3 de chacun, ``acier/note_a3``),
dans le navigateur (Pyodide), sur l'état de la note du site — qui EST l'état du moteur. Il refait le calcul de chaque cas par la même
fonction que l'écran (``etat.verifier``, ``verification.verifier``) : tests/test_note_garde_corps.py, test_note_soudures.py et
test_note_plancher.py prouvent que la note dit les chiffres que l'écran affiche (taux, verdicts, efforts, profils).

Une note qui DÉBORDE est REFUSÉE avec un message (la règle de la note de la poutre, api_web/note_poutre.py) : ce qui sort d'une colonne
serait perdu sans un mot — jamais une note tronquée.

L'IDENTIFICATION de la garde et de l'en-tête (projet, partie, indice, date) est TOUJOURS celle de la NOTE du site (R2 : une seule source ;
son nom, son chantier, son indice, la date du jour que la page envoie), avec la correspondance de la note de la poutre : projet = le
chantier, à défaut le nom de la note ; partie = le nom de la note quand il y a un chantier, sinon le titre du module ; indice = celui de
la note, « A » à défaut ; date = celle de la page, à défaut celle du jour. L'identification que porte l'état du moteur (``identification``
des soudures, de chaque cas du plancher) ne s'imprime PAS sur le site, et l'écran du site ne la montre plus (décision du 09/11/2026 :
avant, le champ « Indice » des soudures et du plancher, « 0 » par défaut, passait devant l'indice de la note).

(01/01/2027 : le garde-corps et le plancher sont passés au gabarit A3, comme les soudures en décembre 2026 ; les copies de leurs boucles de
mise en page A4 — taille de la feuille, pages de suite, pose des pages de plusieurs cas — sont parties avec elles.)
"""
import copy
import importlib
from typing import Dict, List, NamedTuple, Optional, Tuple

from . import note_commune as NCO


# ce que l'écran d'un module dit à la place des anciens champs « Identification de la note » (soudures, plancher)
AIDE_IDENTIFICATION = ("L'en-tête et le cartouche de la note PDF portent le nom, le chantier, l'indice et la date de "
                       "cette note du site — ceux du cartouche des dessins —, comme pour tous les modules : une seule source.")


# le PEINTRE DES SCÈNES du kit des notes — ``schemas_peintre.peindre`` des assemblages, que les notes des soudures, des
# garde-corps et des cornières d'appui réemploient. Chaque note le déclare elle-même, par cette liste (une seule : les
# trois notes la citent). (28/12/2026 : il importait ``texte.py``, l'export texte du rapport détaillé de l'écran
# Streamlit, que la liste déclarait avec lui ; le rapport et l'export sont partis, le peintre n'importe plus que les
# dessins du moteur.)
PEINTRE_SCENES: Tuple[str, ...] = ("acier/assemblages/schemas_peintre.py",)
# le gabarit A3 des notes acier (acier/note_a3, son kit) : les notes des cornières, des profils et des modules à cas le chargent
KIT_A3: Tuple[str, ...] = tuple("acier/note_a3/" + f for f in (
    "__init__.py", "cartouche.py", "composer.py", "conclusion.py", "dessins.py", "developpement.py", "document.py",
    "feuille.py", "mise_en_page.py", "page.py", "recapitulatif.py", "sans_taux.py", "tableau_calcul.py", "taux.py"))


class Generateur(NamedTuple):
    """Ce que le site sait du générateur de la note d'un module."""
    module: str                         # le module Python du générateur (« acier.garde_corps.note »)
    titre: str                          # le titre du module : la partie sans chantier, le nom du fichier sans nom de note
    # les fichiers du dépôt que la NOTE charge en plus de l'écran du module et du paquet de la note de la poutre
    # (ndc_pdf, le Pillow factice) : le paquet de la note (site/web/construire.py, note.zip) les embarque. La liste est
    # PROUVÉE complète par la sonde « comme dans le navigateur » de tests/test_note_<module>.py
    fichiers: Tuple[str, ...] = ()


def nom_note(gen: Generateur, etat: Dict, infos: Optional[Dict]) -> str:
    """Le nom de la note : celui que la note du site porte ; à défaut, le nom du cas quand il est seul, le titre du
    module sinon."""
    return NCO.nom_note(infos, etat["cas"], gen.titre)


def infos_du_document(gen: Generateur, etat: Dict, infos: Optional[Dict]) -> Dict:
    """Les « infos » que le générateur attend ({"nom_projet", "partie", "indice", "date"}) : TOUJOURS celles de la note du site (voir
    l'en-tête du fichier) ; l'identification que porte l'état d'un cas n'y entre pas."""
    return NCO.infos_doc(nom_note(gen, etat, infos), infos, gen.titre)


def refus_debordement(warn: List[str]) -> ValueError:
    """``warn`` nomme chaque cas qui déborde (« C1 : … »)."""
    return ValueError("La note ne tient pas dans sa mise en page (" + " ; ".join(warn) + ") : elle ne sort pas tronquée. Ce n'est pas un "
                      "texte saisi trop long : la mise en page du générateur de la note de ce module ne prévoit pas assez de place pour le "
                      "contenu de ce cas (sa configuration). À signaler au bureau ; l'écran garde tout le calcul.")


def pdf(gen: Generateur, etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de toute la note : le document entier du générateur."""
    NT = importlib.import_module(gen.module)
    octets = NT.generer_document(etat, infos_du_document(gen, etat, infos))
    if NT.derniers_avertissements:
        raise refus_debordement(NT.derniers_avertissements)
    return octets


def fichier(gen: Generateur, etat: Dict, infos: Optional[Dict] = None) -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le routeur le contrôle). Le nom est
    celui de la note du site, comme pour la poutre : « Note de calcul - <nom>.pdf »."""
    return NCO.fichier(nom_note(gen, etat, infos), pdf(gen, copy.deepcopy(etat), dict(infos or {})))
