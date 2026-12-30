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
from dataclasses import dataclass
from typing import Dict, List, Optional

from ndc_pdf.fonts import string_width
from ndc_pdf.styles import Encre
from acier.note_a3 import document as DOC
from acier.note_a3 import sans_taux as SX
from acier.note_a3.feuille import A3L
from acier.note_a3.mise_en_page import NoteA3, ranger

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


@dataclass
class Rendu:
    """Ce que la note d'un cas a imprimé : son nom, le calcul, la ``Page`` composée, la mise en page de son calcul
    (``note`` : blocs, lignes, pages, dessins posés) et sa première page dans le document."""
    nom: str
    calc: Calcul
    page: object
    note: NoteA3
    debut: int


PLACE_SOMMAIRE = A3L[0] - 2 * 52 - 26            # pt : du titre d'une ligne du sommaire à la marge droite (``ndc_pdf.styles.garde_lignes``)


def _au_sommaire(titre: str) -> Dict[str, str]:
    """Le titre d'un cas sur sa ligne du sommaire ; la fin d'une phrase plus longue que la ligne passe dessous, coupée entre deux mots de la
    phrase (24/12/2026 : une platine d'about soudée par tronçons sortait de la page)."""
    mots = titre.split(" · ")
    n = len(mots)
    while n > 1 and string_width(" · ".join(mots[:n]), Encre.f_h, 11) > PLACE_SOMMAIRE:
        n -= 1
    return {"titre": " · ".join(mots[:n]), "sous": " · ".join(mots[n:])}


def _document(etat: Dict, liste: List[Dict], infos: Optional[Dict]) -> bytes:
    global derniers_rendus, derniers_avertissements
    meta = DOC.doc_meta(infos)
    calculs, notes = [], []
    for cas in liste:
        calc = Calcul(etat, cas)
        # (24/12/2026) la première forme qui tient (``TX.formes``) : un groupe de beaucoup de lignes de gorge — une pénétration partielle
        # en a trois par cordon, et chaque tronçon les siennes — dépassait sa colonne, et la note ne sortait pas
        for forme in TX.formes(calc.res):
            p = TX.page(cas, calc.res, calc.sc, meta, forme)
            _d, n = ranger(p, DOC.brouillon)
            if not n.warnings:
                break
        calculs.append(calc)
        notes.append((p, n))
    sommaire = [dict(_au_sommaire(NC.titre(calc.cas, calc.res)), pages=n.pages) for calc, (_p, n) in zip(calculs, notes)]
    octets, posees = DOC.reunir(meta, TITRE_GARDE, sommaire, notes, "Récapitulatif des soudures", TX.COLONNES_RECAP,
                                [TX.ligne_recap(calc.cas, calc.res, SX.sans_taux(meta)) for calc in calculs])
    noms = [calc.cas.get("nom") for calc in calculs]
    derniers_rendus = [Rendu(str(nom or ""), calc, p, note, debut)
                       for nom, calc, (p, _n), (note, debut, _w) in zip(noms, calculs, notes, posees)]
    derniers_avertissements = [f"{nom or 'cas'} : {w}" for nom, (_p, n) in zip(noms, notes) for w in n.warnings]
    derniers_avertissements += [f"{nom or 'cas'} : {w}" for nom, (_p, n), (_note, _debut, ws) in zip(noms, notes, posees)
                                for w in ws if w not in n.warnings]
    return octets


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) d'UN cas — le cas actif par défaut : la garde, puis ses pages de calcul."""
    return _document(etat, [cas or ET.cas_actif(etat)], infos)


def generer_document(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note (bytes PDF) de TOUS les cas de l'état, dans leur ordre : la garde, puis la note de chaque cas."""
    return _document(etat, list(etat.get("cas") or []), infos)


derniers_rendus: List[Rendu] = []
derniers_avertissements: List[str] = []
