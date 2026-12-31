# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Cornières d'appui » sur le site : la PLOMBERIE entre la note du site et le
générateur ``acier/corniere/note_a3.py`` (décisions du 10/11/2026, ``docs/acier/CORNIERE_DECISIONS.md`` § 5 ; le
gabarit A3 des notes acier depuis le lot NA4, décisions du propriétaire du 12/12/2026).

Le générateur fait TOUTE la note en un document A3 paysage : la garde du gabarit (projet, partie, date, indice,
sommaire), puis, par cornière, ses pages de calcul (une quand c'est possible) et son plan de principe, sur l'état de la
note du site ({"version": 2, "cornieres": [...], "actif": 0}) — qui EST l'entrée du moteur : la note refait le calcul de
chaque cornière par ``moteur.verifier``, la fonction de l'écran (parité prouvée par tests/test_note_corniere.py : les
taux, moments, efforts et formules de la note sont ceux du moteur).

L'identification de la garde, des en-têtes et des cartouches, et le nom du fichier : ``api_web/note_commune.py``.

``api_web/corniere.telecharger(etat, "note_pdf", infos)`` appelle ``fichier`` par import paresseux ; le routeur
contrôle le fichier rendu (commun.refus_fichier). Une cornière hors domaine, ou une note qui ne tiendrait pas dans sa
mise en page, est REFUSÉE avec le message du générateur (ValueError) : jamais une note tronquée ni un chiffre faux.
"""

import copy
from typing import Dict, Optional, Tuple

from . import note_commune as NCO
from .note_cas import KIT_A3, PEINTRE_SCENES

TITRE = "Cornières d'appui"
# les fichiers du dépôt que la NOTE charge en plus de l'écran du module et du paquet de la note de la poutre (ndc_pdf, le
# Pillow factice, reportlab) : le paquet de la note (site/web/construire.paquet_note, note.zip) les embarque. La liste
# est PROUVÉE complète par la sonde « comme dans le navigateur » de tests/test_note_corniere.py.
# Le gabarit A3 des notes acier (acier/note_a3, son kit) et les briques de dessin des assemblages qu'il réemploie (le
# dessinateur des schémas, les échelles normalisées du plan de principe) en font partie depuis le lot NA4.
FICHIERS: Tuple[str, ...] = (("acier/corniere/note_a3.py", "acier/corniere/note_a3_textes.py", "acier/corniere/note_a3_plan.py",
                              "acier/corniere/note_a3_sections.py", "acier/corniere/note_a3_carte.py",
                              "acier/corniere/developpement.py",
                              "acier/corniere/developpement_sections.py", "acier/corniere/formules.py", "acier/assemblages/note_a3_plan.py",
                              "acier/assemblages/note_a3_mots.py", "acier/assemblages/note_kit.py",
                              "acier/assemblages/poutre_poutre/doubles_cornieres/note.py") + KIT_A3 + PEINTRE_SCENES)


def infos_doc(etat: Dict, infos: Optional[Dict]) -> Dict:
    return NCO.infos_doc(NCO.nom_note(infos, etat.get("cornieres"), TITRE), infos, TITRE)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de toute la note : la garde, puis la note de chaque cornière, dans l'ordre de la liste."""
    from acier.corniere import note_a3 as NT
    return NT.generer_note(etat, infos_doc(etat, infos))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NCO.fichier(NCO.nom_note(infos, etat.get("cornieres"), TITRE), pdf(copy.deepcopy(etat), infos))
