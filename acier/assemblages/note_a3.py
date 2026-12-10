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
  une page de moins, sans rien retirer."""
import io
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from ndc_pdf.kit import Doc
from ndc_pdf import data as ndc_data
from acier.assemblages.note_kit import SANS_TAUX
from acier.assemblages.note_a3_page import A3L, NoteA3
from acier.assemblages import note_a3_textes as TX
from acier.assemblages.poutre_poutre.doubles_cornieres.note import CART_H, M as M_PLAN, _fmt_echelle

# les types dont la note est en A3 (clés du registre) — les autres gardent la note A4
TYPES = ("doubles_cornieres", "plat_ame", "plat_ame_poteau", "doubles_cornieres_poteau")
PAPIER = "A3 paysage"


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


def _plan_a3(plan):
    """Le plan de principe du type, sur une A3 : son cartouche dit le papier."""
    return type(plan.__name__ + "A3", (plan,), {"papier": PAPIER})


# le bas de la colonne de calcul qui partage sa page avec le plan : au-dessus du cartouche du plan (sa zone des vues)
BAS_PARTAGE = M_PLAN + CART_H + 8


def plan_dans(pp, d, x, haut, w):
    """Le plan de principe ``pp`` dans la zone de la page ouverte qui commence en ``x``, de largeur ``w``, sous
    ``haut`` : son titre, son échelle, ses vues (``poser_vues``, comme sur sa propre page) ; son cartouche au bas de
    la page."""
    S = pp.S
    y = haut - 14
    d.t(x, y, "PLAN DE PRINCIPE", S.f_h, 12.5, S.ink)
    y -= 6
    d.line(x, y, x + w, y, S.ink, 1.0)
    zone_h = y - 8 - BAS_PARTAGE
    choix = pp.choisir(w, zone_h)
    if choix is None:                           # ne devrait pas arriver (1:50)
        pp.warnings.append("plan de principe : aucune échelle normalisée ne tient")
        return pp.warnings
    dnm = choix[0]
    pp.echelle, pp.disposition = dnm, choix[2]
    d.t(x + w, y + 8, "Échelle " + _fmt_echelle(dnm), S.f_h, 10.5, S.acc, "right")
    pp.poser_vues(d, x, BAS_PARTAGE, zone_h, choix)
    pp._cartouche(d, dnm)
    return pp.warnings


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
    pp = _plan_a3(T.plan)(R, doc_meta)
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
