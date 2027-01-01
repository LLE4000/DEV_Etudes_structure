# -*- coding: utf-8 -*-
"""La note de calcul PDF « Charges sur plancher » — le DOCUMENT (une responsabilité : la garde et la note de chaque cas sur le papier
A3, en un PDF ; le générateur que le site et son bouton « Note PDF » appellent).

(01/01/2027, demande du propriétaire) Le gabarit A3 des notes acier (``acier/note_a3``), comme les soudures et les garde-corps : la
page de garde, le récapitulatif quand la note a plusieurs planchers, puis la note de chacun (``note_a3_textes.page``). Avant : deux
pages A4 paysage par cas, la seconde de méthode, sans garde.

``generer_note(etat, cas=None, infos=None) -> bytes`` : la note d'UN cas (le cas actif par défaut), sa garde comprise ;
``generer_document(etat, infos=None)`` : la note de TOUS les cas de l'état (le site : ``api_web/note_cas.pdf``). ``infos`` =
{nom_projet, partie, indice, date}. ``derniers_avertissements`` : les débordements (vide si tout tient ; le site refuse alors la
note, jamais tronquée) ; ``derniers_rendus`` : ce qui a été imprimé (pour les tests)."""
from typing import Dict, List, Optional

from acier.note_a3 import document as DOC

from . import etat as ET
from . import note_a3_textes as TX

TITRE = TX.TITRE
Calcul = TX.Calcul


def _document(etat: Dict, liste: List[Dict], infos: Optional[Dict]) -> bytes:
    global derniers_rendus, derniers_avertissements
    meta = DOC.doc_meta(infos)
    octets, derniers_rendus, derniers_avertissements = DOC.des_cas(
        meta, TITRE, [Calcul(etat, cas) for cas in liste], lambda c: [lambda: TX.page(c, meta)], Calcul.titre,
        "Récapitulatif des planchers", TX.COLONNES_RECAP, TX.ligne_recap)
    return octets


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) d'UN plancher — le cas actif par défaut : la garde, puis ses pages de calcul."""
    return _document(etat, [cas or ET.cas_actif(etat)], infos)


def generer_document(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) de TOUS les planchers de l'état, dans leur ordre : la garde, puis la note de chacun."""
    return _document(etat, list(etat.get("cas") or []), infos)


derniers_rendus: List[DOC.Rendu] = []
derniers_avertissements: List[str] = []
