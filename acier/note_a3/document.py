# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le DOCUMENT (une responsabilité : le papier, la tête de la note, l'écriture).

Décision du propriétaire du 10/12/2026 : TOUT le document en A3 paysage — la garde et le récapitulatif du document
(``PAPIER`` : le client les dessine sur ce papier, ``ndc_pdf.styles.Style.garde_lignes`` pour la garde), les pages de
calcul, la planche (le plan de principe d'un assemblage). Un taux du récapitulatif du document s'écrit comme dans les
notes, à une décimale (``taux_recap``).

``ecrire`` fait la note A3 d'une ``Page`` composée par le client : les pages de calcul (``mise_en_page.NoteA3``), puis
sa planche (``apres(d, note)`` : le plan de production d'un assemblage), TOUJOURS sur sa propre page, après le calcul —
aucun calcul n'est rangé sur la page de la planche (décision du propriétaire du 12/12/2026 : « il y a évidemment une
deuxième page avec le plan de production. Il ne faut pas tout contracter en un. »)."""
import copy
import io
from datetime import datetime

from ndc_pdf import data as ndc_data
from ndc_pdf.kit import Doc
from acier.note_a3.feuille import A3L, ecriture
from acier.note_a3.mise_en_page import ranger
from acier.note_a3.sans_taux import SANS_TAUX
from acier.note_a3.taux import pct_vu

PAPIER = A3L
TITRE = "Note de calcul"
# ce que l'aide du bouton « PDF » d'un écran dit de sa note A3 : UNE phrase pour toutes les notes acier (NA4 5/7 ; les
# écrans Streamlit des assemblages et des soudures la lisent, ``aide_pdf``) — le plan de principe quand la note en a un
AIDE = "Note de calcul A3 paysage : pages de calcul (valeurs remplacées sous chaque formule)"


def aide_pdf(plan: bool) -> str:
    """La phrase de l'aide du bouton « PDF » : la note A3, suivie de son plan de principe quand elle en a un (``plan``)."""
    return AIDE + (" + plan de principe." if plan else ".")


def garde(S, d, meta, lignes, avant=None):
    """La garde d'un document A3 du module acier : celle des notes (``ndc_pdf.styles.Style.garde_lignes`` : bandeau,
    cartouche, sommaire, ses pages de suite), SANS la légende des couleurs — le sommaire d'un document A3 n'a pas de
    pastille à légender (relecture NA3, constat 10). La légende est lue sur le style : une COPIE du style ``S`` la porte
    vide, ``S`` et le fichier commun ne changent pas (le rendu et l'empreinte des notes béton et bois non plus). Rend
    le nombre de pages de garde."""
    sans_legende = copy.copy(S)
    sans_legende.LEGENDE_GARDE = ""
    return sans_legende.garde_lignes(ecriture(d), meta, lignes, legende="", avant=avant)


def doc_meta(infos=None):
    """La tête d'une note (``doc_meta`` : bureau, projet, partie, date, indice — ``ndc_pdf.data.construire_doc``),
    son titre, et l'option « sans les taux » (``infos["sans_taux"]``)."""
    infos = infos or {}
    meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    meta["titre"] = TITRE
    meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))
    return meta


def ecrire(page, apres=None, titre=TITRE):
    """``(octets, note, avertissements)`` : la note A3 de ``page`` (rangée par ``mise_en_page.ranger``) ;
    ``apres(d, note)`` (le client) dessine sa planche sur la page neuve que le kit lui ouvre après la dernière page de
    calcul, et rend ses avertissements."""
    tampons = {}

    def ouvrir():
        t = io.BytesIO()
        d_ = Doc(t, A3L, title=titre)
        d_.new_page(A3L)
        tampons[id(d_)] = t
        return d_

    d, n = ranger(page, ouvrir)
    tampon = tampons[id(d)]
    warn = list(n.warnings)
    if apres is not None:
        d.new_page(A3L)
        warn += list(apres(d, n))
    d.save()
    return tampon.getvalue(), n, warn


def taux_recap(eta_affiche):
    """Le taux d'un élément dans le récapitulatif d'un document en A3, quand l'écran l'a déjà borné (le site :
    ``assemblages.eta_R``) : à une décimale, par la règle de l'écran (``taux.pct_vu``, sans le borner deux fois)."""
    return pct_vu(eta_affiche, False)
