# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des soudures — le DOCUMENT (une responsabilité : la garde et la note de chaque cas sur le
papier A3, en un PDF ; le générateur que le site et son bouton « Note PDF » appellent).

Décisions du propriétaire (10/12/2026 et 12/12/2026, pour toutes les notes du module acier ; lot NA4 4/7) : TOUT le
document en A3 paysage ; la garde du gabarit (``acier/note_a3/document.garde`` : sans la légende des couleurs, son
sommaire donne la phrase et la page de chaque cas) ; le RÉCAPITULATIF du document quand il a plusieurs cas (décision
du 13/12/2026 : la règle et le dessin du kit, ``recapitulatif``) ; puis, PAR CAS, une note au gabarit A3 (``note_a3_textes.page``) —
ses pages de calcul, rangées par le kit (``mise_en_page.ranger`` : une page quand c'est possible, la colonne grise en
page 1 seulement). Plusieurs cas : une note par cas, à la suite, comme les assemblages. Les soudures n'ont pas de
planche à l'échelle : pas de page de plan. (Avant : une feuille A4 paysage et ses annexes par cas, la note « à la main »
du 07/12/2026.)

Le document est dessiné en UN seul PDF : la disposition de chaque note est d'abord choisie sur un brouillon (``ranger``),
puis redessinée telle quelle à sa place dans le document (``NoteA3(page, air=…, recap_entier=…)``).

``generer_note(etat, cas=None, infos=None) -> bytes`` : la note d'UN cas (le cas actif par défaut), sa garde comprise ;
``generer_document(etat, infos=None)`` : la note de TOUS les cas de l'état (le site : ``api_web/note_cas.pdf``). ``infos`` = {nom_projet, partie, indice, date[,
sans_taux]}. ``derniers_avertissements`` : les débordements (vide si tout tient ; le site refuse alors la note, jamais
tronquée) ; ``derniers_rendus`` : ce qui a été imprimé (pour les tests)."""
from typing import Dict, List, Optional

from acier.note_a3 import document as DOC
from acier.note_a3 import sans_taux as SX

from . import etat as ET
from . import note_calcul as NC
from . import note_a3_textes as TX
from . import scene as SCN

TITRE_GARDE = TX.TITRE
STATUTS = NC.STATUTS


class Calcul:
    """Ce que la note imprime d'un cas, calculé une fois : le résultat du moteur, la scène commune à l'écran."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.res = ET.verifier(cas)
        SP, _ = NC.site()
        self.sc = SCN.scene(cas, self.res, {"charge_absente": SP.charge_absente(cas)})


def _document(etat: Dict, liste: List[Dict], infos: Optional[Dict]) -> bytes:
    global derniers_rendus, derniers_avertissements
    meta = DOC.doc_meta(infos)
    octets, derniers_rendus, derniers_avertissements = DOC.des_cas(
        meta, TITRE_GARDE, [Calcul(etat, cas) for cas in liste],
        lambda c: [lambda f=forme: TX.page(c.cas, c.res, c.sc, meta, f) for forme in TX.formes(c.res)],
        lambda c: NC.titre(c.cas, c.res), "Récapitulatif des soudures", TX.COLONNES_RECAP,
        lambda c: TX.ligne_recap(c.cas, c.res, SX.sans_taux(meta)))
    return octets


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) d'UN cas — le cas actif par défaut : la garde, puis ses pages de calcul."""
    return _document(etat, [cas or ET.cas_actif(etat)], infos)


def generer_document(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) de TOUS les cas de l'état, dans leur ordre : la garde, puis la note de chaque cas."""
    return _document(etat, list(etat.get("cas") or []), infos)


derniers_rendus: List[DOC.Rendu] = []
derniers_avertissements: List[str] = []
