# -*- coding: utf-8 -*-
"""La NOTE DE CALCUL PDF du module « Poutres bois » sur le site : la PLOMBERIE entre la note du site et le générateur
``bois/poutre/note.py`` (24/11/2026).

Le générateur fait TOUTE la note en un document : la page de garde du site (projet, partie, date, indice, sommaire —
la garde des notes Poutre, Dalle et Cornières), puis une planche A4 paysage par poutre (deux quand elle se poursuit),
sur l'état de la note du site ({"version": 2, "poutres": [...], "actif": 0}) — qui EST l'entrée du moteur : la note
refait le calcul de chaque poutre par ``moteur.verifier``, la fonction de l'écran (parité prouvée par
tests/test_note_bois.py : les taux, efforts, contraintes et flèches de la note sont ceux du moteur).

L'identification de la garde et des en-têtes, et le nom du fichier : ``api_web/note_commune.py``.

``api_web/bois.telecharger(etat, "note_pdf", infos)`` appelle ``fichier`` ; le routeur contrôle le fichier rendu
(commun.refus_fichier). Une poutre hors domaine, ou une planche qui ne tiendrait pas même poursuivie, est REFUSÉE avec
le message du générateur (ValueError) : jamais une note tronquée ni un chiffre faux.
"""

import copy
from typing import Dict, Optional, Tuple

from . import note_commune as NCO

TITRE = "Poutres bois"
# les fichiers du dépôt que la NOTE charge en plus de l'écran du module et des paquets : AUCUN — le générateur
# (bois/poutre/note.py) est dans le paquet du MOTEUR (``bois`` est un paquet empaqueté entier, construire.PAQUETS_ENTIERS),
# les seuils des taux et l'arrondi (acier/garde_corps/membres.py, acier/js.py) y sont déjà par l'écran, et le kit (ndc_pdf)
# est tout le paquet de la note. Prouvé par le relevé « comme dans le navigateur » de tests/test_note_bois.py.
FICHIERS: Tuple[str, ...] = ()


def infos_doc(etat: Dict, infos: Optional[Dict]) -> Dict:
    return NCO.infos_doc(NCO.nom_note(infos, etat.get("poutres"), TITRE), infos, TITRE)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de toute la note : la garde, puis la planche de chaque poutre, dans l'ordre de la liste."""
    from bois.poutre import note as NT
    return NT.generer_note(etat, infos_doc(etat, infos))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NCO.fichier(NCO.nom_note(infos, etat.get("poutres"), TITRE), pdf(copy.deepcopy(etat), infos))
