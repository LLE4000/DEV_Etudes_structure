# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le DOCUMENT (une responsabilité : le papier, la tête de la note, l'écriture).

Décision du propriétaire du 10/12/2026 : TOUT le document en A3 paysage — la garde et le récapitulatif du document
(``PAPIER`` : le client les dessine sur ce papier, ``ndc_pdf.styles.Style.garde_lignes`` pour la garde), les pages de
calcul, la planche (le plan de principe d'un assemblage). Un taux du récapitulatif du document s'écrit comme dans les
notes, à une décimale (``taux_recap``).

``ecrire`` fait la note A3 d'une ``Page`` composée par le client : les pages de calcul (``mise_en_page.NoteA3``), puis
ce que le client y ajoute (``apres(d, note)`` : sa planche, sur la place que la dernière page de calcul laisse libre —
``note.zone_libre`` — ou sur sa propre page)."""
import io
from datetime import datetime

from ndc_pdf import data as ndc_data
from ndc_pdf.kit import Doc
from acier.note_a3.feuille import A3L
from acier.note_a3.mise_en_page import NoteA3
from acier.note_a3.sans_taux import SANS_TAUX
from acier.note_a3.taux import pct_vu

PAPIER = A3L
TITRE = "Note de calcul"


def doc_meta(infos=None):
    """La tête d'une note (``doc_meta`` : bureau, projet, partie, date, indice — ``ndc_pdf.data.construire_doc``),
    son titre, et l'option « sans les taux » (``infos["sans_taux"]``)."""
    infos = infos or {}
    meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    meta["titre"] = TITRE
    meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))
    return meta


def ecrire(page, apres=None, bas_partage=None, titre=TITRE):
    """``(octets, note, avertissements)`` : la note A3 de ``page`` ; ``apres(d, note)`` (le client) pose ce qui suit
    le calcul et rend ses avertissements ; ``bas_partage`` : le bas de la colonne de calcul qui partagerait sa page
    avec la planche du client (None : jamais de partage)."""
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=titre)
    d.new_page(A3L)
    n = NoteA3(page, bas_partage=bas_partage)
    warn = list(n.construire(d))
    if apres is not None:
        warn += list(apres(d, n))
    d.save()
    return tampon.getvalue(), n, warn


def taux_recap(eta_affiche):
    """Le taux d'un élément dans le récapitulatif d'un document en A3, quand l'écran l'a déjà borné (le site :
    ``assemblages.eta_R``) : à une décimale, par la règle de l'écran (``taux.pct_vu``, sans le borner deux fois)."""
    return pct_vu(eta_affiche, False)
