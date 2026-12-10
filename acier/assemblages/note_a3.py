# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — le DOCUMENT (une responsabilité : quelles notes, sur quel papier).

Décisions du propriétaire (10/12/2026) : des notes d'assemblage aussi claires que celles du bureau, en A3 paysage,
avec la charte du site ; TOUT le document en A3 paysage (page de garde, récapitulatif, pages de calcul, plan de
principe). Les types convertis à cette étape : les doubles cornières et le plat d'âme, poutre–poutre et poutre–poteau
(``TYPES``) ; les platines d'about, les éclisses et le pied de poteau viendront plus tard.

Un document ne MÉLANGE pas les formats (``en_a3``) : tant qu'il contient un type pas encore converti, toute sa note
reste l'ancienne A4, inchangée ; s'il ne contient que des types convertis, tout est en A3. La règle est lue par les
deux assembleurs du document — le rapport de projet de Streamlit (``acier/rapport_projet.py``) et la note du site
(``api_web/note_assemblages.py``) —, qui appellent le MÊME générateur : le ``note_a3.py`` voisin du ``note.py`` du
type (``generer_note(R, infos, chemin)``, la signature de la note A4).

La note A3 d'un assemblage (``generer``) : la ou les pages de calcul (``note_a3_textes`` compose, ``note_a3_page``
dessine), puis le PLAN DE PRINCIPE du type — mêmes vues, mêmes échelles normalisées (la plus grande qui fait tenir
les trois vues), même cartouche, qui dit « A3 paysage » :

- sur sa propre page A3 quand le calcul tient sur la page 1, ou quand sa suite remplit plus d'une colonne ;
- à côté de la suite, sur la même page, quand ce qui reste après la page 1 tient dans UNE colonne (le
  récapitulatif seul, le plus souvent) : le plan prend les deux tiers de droite, son cartouche le bas de la page —
  une page de moins, sans rien retirer (``note_a3_plan`` : les dessins de la note et le plan sur l'A3).

Un assemblage SEUL (le bouton « Note PDF » de l'écran Streamlit de son type) est un document d'un assemblage : la
même règle (``note_seule``) — le site et Streamlit impriment la même note."""
import importlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from ndc_pdf.kit import Doc
from ndc_pdf import data as ndc_data
from acier.assemblages.note_kit import SANS_TAUX
from acier.assemblages.note_a3_page import A3L, NoteA3
from acier.assemblages import note_a3_textes as TX
from acier.assemblages.note_a3_plan import BAS_PARTAGE, plan_a3, plan_dans

# les types dont la note est en A3 (clés du registre) — les autres gardent la note A4
TYPES = ("doubles_cornieres", "plat_ame", "plat_ame_poteau", "doubles_cornieres_poteau")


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


def taux_recap(eta_affiche) -> str:
    """Le taux d'un assemblage dans le récapitulatif d'un document en A3, quand l'écran l'a déjà borné (le site :
    ``assemblages.eta_R``) : à une décimale, par la règle de l'écran (``developpement.pct_vu``, sans le borner deux
    fois)."""
    return TX.D.pct_vu(eta_affiche, False)


def ligne_recap(T, R) -> dict:
    """Ce qu'un assemblage écrit dans le récapitulatif d'un document en A3 (le rapport de projet de Streamlit ; le
    site : ``api_web/note_assemblages.info_recap``, la même règle sur le taux de son écran) : son taux maximal comme
    sa note l'écrit, à une décimale (``note_a3_textes.taux_max``), et la vérification dimensionnante sous le titre de
    son bloc (``synthese.court``)."""
    return {"taux": TX.taux_max(R), "gov": T.synthese.court(R.gov) if R.gov else ""}


@dataclass
class Type:
    """Ce que la note A3 lit d'un type : son titre, sa note A4 (``note(R, doc_meta, variante)`` : le bandeau et la
    conclusion), son plan de principe (``plan(R, doc_meta)``), son développement (``developpement(R, c)``,
    ``limites(R)``), sa synthèse (``court``, ``ed_rd``, ``ELEMENTS``), ses schémas, sa notation (``ref``, la légende et
    les notations du pied), ses hypothèses et les libellés courts de ses pinces."""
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
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul"
    doc_meta["visserie"] = infos.get("visserie", "")
    doc_meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A3L)
    n = NoteA3(TX.page(T, R, doc_meta), bas_partage=BAS_PARTAGE)
    warn = list(n.construire(d))
    pp = plan_a3(T.plan)(R, doc_meta)
    if n.zone_libre:
        warn += plan_dans(pp, d, *n.zone_libre)
    else:
        d.new_page(A3L)
        warn += pp.construire(d)
    d.save()
    octets = tampon.getvalue()
    if chemin:
        with open(chemin, "wb") as fh:
            fh.write(octets)
    return octets, Rendu(n, pp, warn)
