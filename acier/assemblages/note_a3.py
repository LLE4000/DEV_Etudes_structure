# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — le DOCUMENT (une responsabilité : quelles notes, sur quel papier).

Décisions du propriétaire (10/12/2026) : des notes d'assemblage aussi claires que celles du bureau, en A3 paysage,
avec la charte du site ; TOUT le document en A3 paysage (page de garde, récapitulatif, pages de calcul, plan de
principe). Depuis le lot NA3 (12/12/2026), les HUIT types sont convertis (``TYPES``) : les doubles cornières, le plat
d'âme et la platine d'about, poutre–poutre et poutre–poteau, le joint par éclisses et le pied de poteau (ses deux
modes) — tout document d'assemblages sort en A3.

Un document ne MÉLANGE pas les formats (``en_a3``) : un type qui n'aurait pas sa note A3 garderait TOUT son document
dans l'ancienne A4 (aucun aujourd'hui). La règle est lue par les deux assembleurs du document — le rapport de projet
de Streamlit (``acier/rapport_projet.py``) et la note du site (``api_web/note_assemblages.py``) —, qui appellent le
MÊME générateur : le ``note_a3.py`` voisin du ``note.py`` du type (``generer_note(R, infos, chemin)``, la signature de
la note A4).

La note A3 d'un assemblage (``generer``) suit le GABARIT A3 des notes acier (``acier/note_a3`` : le kit partagé,
dont les assemblages sont un client — décisions du 12/12/2026 : le dessin coté prend la colonne grise de la page 1,
« 1 Limites » est le chapitre 1 de la deuxième colonne, une page de calcul quand c'est possible) : la ou les pages de
calcul (``note_a3_textes`` compose, le kit dessine), puis le PLAN DE PRINCIPE du type — le plan de production : mêmes
vues, mêmes échelles normalisées (la plus grande qui fait tenir les trois vues), même cartouche, qui dit « A3
paysage » — TOUJOURS sur sa propre page, après le calcul, sans aucun calcul dessus (« il y a évidemment une deuxième
page avec le plan de production. Il ne faut pas tout contracter en un. » ; ``note_a3_plan`` : les dessins de la note
et le plan sur l'A3).

Un assemblage SEUL (le bouton « Note PDF » de l'écran Streamlit de son type) est un document d'un assemblage : la
même règle (``note_seule``) — le site et Streamlit impriment la même note."""
import importlib
from dataclasses import dataclass, field
from typing import Callable

from acier.note_a3 import document as DOC
from acier.note_a3.mise_en_page import NoteA3
from acier.assemblages import note_a3_textes as TX
from acier.assemblages import note_a3_verdict as VD
from acier.assemblages import une_rangee as UR
from acier.assemblages.note_a3_plan import plan_a3

# les types dont la note est en A3 (clés du registre) : les huit, depuis le lot NA3 (12/12/2026)
TYPES = ("doubles_cornieres", "plat_ame", "platine_about", "eclisses", "plat_ame_poteau", "doubles_cornieres_poteau",
         "platine_about_poteau", "platine_beton")


# ce que l'écran Streamlit d'un type dit de sa note (l'aide du bouton « 📄 PDF », l'onglet « Note ») : la phrase du
# gabarit, avec le plan de principe (une source pour toutes les notes acier : ``acier/note_a3/document.aide_pdf``)
AIDE_PDF = DOC.aide_pdf(plan=True)


def en_a3(types) -> bool:
    """Le document de ces assemblages (``types`` : leurs clés) est-il en A3 ? Oui s'il n'y en a que de convertis."""
    types = list(types)
    return bool(types) and all(t in TYPES for t in types)


def generateur(dossier: str, cle: str, a3: bool) -> str:
    """Le MODULE qui fait la note de la configuration ``cle`` (son paquet : ``dossier``) dans un document en A3
    (``a3``, la règle ``en_a3``) ou non : son ``note_a3`` quand le document est en A3, son ``note`` sinon. Les deux
    assembleurs du document l'importent par cette seule règle (``rapport_projet._note_de``,
    ``api_web/note_assemblages.module_note``)."""
    return dossier + (".note_a3" if a3 and cle in TYPES else ".note")


def note_seule(dossier: str, cle: str):
    """Le générateur de la note d'un assemblage SEUL — le bouton « Note PDF » de l'écran Streamlit de la configuration
    ``cle`` (son paquet : ``dossier``) : un document de cet assemblage, donc la règle ``en_a3([cle])``, celle du site
    pour la même note (``api_web/note_assemblages.module_note``)."""
    return importlib.import_module(generateur(dossier, cle, en_a3([cle])))


def ligne_recap(T, R) -> dict:
    """Ce qu'un assemblage écrit dans le récapitulatif d'un document en A3 — le rapport de projet de Streamlit ET le
    document du site (``api_web/note_assemblages.info_recap``) l'appellent : son TAUX, celui de l'écran du site, à une
    décimale (``note_a3_verdict.taux_max`` : une pince non conforme le porte à son rapport), et ce qui le gouverne
    (``note_a3_verdict.dimensionnant`` : la pince, la géométrie, ou le titre du chapitre de la vérification) — les
    mêmes que le bandeau et la dernière ligne du récapitulatif de sa note (relecture NA3 du 13/12/2026 : le site
    écrivait 107,1 %, Streamlit et le bandeau 39,7 %)."""
    return {"taux": VD.taux_max(R), "gov": VD.dimensionnant(T, R)}


@dataclass
class Type:
    """Ce que la note A3 lit d'un type : son titre, sa note A4 (``note(R, doc_meta, variante)`` : le bandeau, ses
    alertes, la phrase de fin du joint par éclisses), son plan de principe (``plan(R, doc_meta)``), son développement (``developpement(R, c)``,
    ``limites(R)``), sa synthèse (``court``, ``ed_rd``, ``ELEMENTS``), ses schémas (``elevation``, ``plan``,
    ``options_rapport``), sa notation (``ref``, la légende et les notations du pied), ses hypothèses
    (``note_a3_mots.hypotheses`` : celles de l'A4, sans répéter le calcul), son peintre
    (``peindre`` : ``rapport.peindre``) et les libellés courts de ses pinces ; facultatifs : les deux VUES de la colonne
    du dessin (``vues`` : ``(titre, fonction des schémas)`` ; par défaut l'élévation et la vue en plan,
    ``note_a3_textes.VUES``), ses chapitres de DONNÉES (``donnees(R, sans)`` → ``[Bloc]``, après les pinces : les
    combinaisons du joint par éclisses), le titre d'un groupe (``titre_groupe(R, g)`` : le béton d'ancrage du pied
    de poteau, « information, hors verdict », comme le tableau de sa note A4) et son VERDICT quand il n'est pas celui
    d'une attache (``verdict(R)`` → (phrase, réserves de plus) : le pied de poteau ; ``note_a3_verdict``)."""
    cle: str
    titre: str
    note: type
    plan: type
    developpement: object
    synthese: object
    schemas: object
    ref: Callable
    hypotheses: Callable
    legende: str
    notations: str
    peindre: Callable
    pinces: dict = field(default_factory=dict)
    vues: tuple = None
    donnees: Callable = None
    titre_groupe: Callable = None
    verdict: Callable = None


@dataclass
class Rendu:
    """Ce qu'une note A3 a imprimé : la mise en page (``note`` : blocs, lignes, pages de calcul), le plan de principe
    (``plan`` : échelle, disposition), les débordements (``avertissements`` : vide si tout tient)."""
    note: NoteA3
    plan: object
    avertissements: list


def generer(T, R, infos=None, chemin=None):
    """La note A3 d'un assemblage du type ``T`` : ``(octets, Rendu)``. ``infos`` : celles de la note A4
    (``nom_projet``, ``partie``, ``date``, ``indice``, ``visserie``, ``sans_taux``)."""
    infos = infos or {}
    doc_meta = DOC.doc_meta(infos)
    doc_meta["visserie"] = infos.get("visserie", "")
    UR.avis_visserie(R, doc_meta["visserie"])      # (le cartouche et la note disent la même chose : §3.6.1(10))
    pp = plan_a3(T.plan)(R, doc_meta)
    octets, n, warn = DOC.ecrire(TX.page(T, R, doc_meta), lambda d, _n: pp.construire(d), titre=doc_meta["titre"])
    if chemin:
        with open(chemin, "wb") as fh:
            fh.write(octets)
    return octets, Rendu(n, pp, warn)
