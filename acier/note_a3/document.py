# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le DOCUMENT (une responsabilité : le papier, la tête de la note, l'écriture).

Décision du propriétaire du 10/12/2026 : TOUT le document en A3 paysage — la garde et le récapitulatif du document
(``PAPIER`` : le client les dessine sur ce papier, ``ndc_pdf.styles.Style.garde_lignes`` pour la garde), les pages de
calcul, la planche (le plan de principe d'un assemblage). Un taux du récapitulatif du document s'écrit comme dans les
notes, à une décimale (``taux_recap``).

``ecrire`` fait la note A3 d'une ``Page`` composée par le client : les pages de calcul (``mise_en_page.NoteA3``), puis
sa planche (``apres(d, note)`` : le plan de production d'un assemblage), TOUJOURS sur sa propre page, après le calcul —
aucun calcul n'est rangé sur la page de la planche (décision du propriétaire du 12/12/2026 : « il y a évidemment une
deuxième page avec le plan de production. Il ne faut pas tout contracter en un. »). ``reunir`` fait le document de
plusieurs notes (les cornières d'appui, les barres) : la garde, le récapitulatif, puis chaque note ; ``des_cas``, celui d'une
note faite de CAS (les soudures, les garde-corps, les charges sur plancher)."""
import copy
from dataclasses import dataclass
from datetime import datetime

from ndc_pdf import data as ndc_data
from ndc_pdf.fonts import string_width
from ndc_pdf.kit import Doc
from ndc_pdf.styles import Encre
from acier.note_a3 import recapitulatif as RC
from acier.note_a3.feuille import A3L, ecriture
from acier.note_a3.mise_en_page import NoteA3, ranger
from acier.note_a3.sans_taux import SANS_TAUX, sans_taux
from acier.note_a3.taux import pct_vu

PAPIER = A3L
TITRE = "Note de calcul"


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
    d, n = ranger(page, lambda: brouillon(titre))
    warn = list(n.warnings)
    if apres is not None:
        d.new_page(A3L)
        warn += list(apres(d, n))
    return d.octets(), n, warn


def brouillon(titre=""):
    """Un document en mémoire, sa première page ouverte : celui sur lequel ``ranger`` choisit la disposition d'une note."""
    d = Doc(None, A3L, title=titre)
    d.new_page(A3L)
    return d


def reunir(meta, titre, sommaire, notes, titre_recap, colonnes, recap, planche=None):
    """Le document de plusieurs notes, dessiné en UN seul PDF (le navigateur n'a pas de quoi réunir des PDF côté moteur) : la
    garde (``sommaire`` : ses lignes), le récapitulatif (``recap`` : ses éléments ; à plusieurs notes seulement,
    ``recapitulatif.pages``), puis chaque note de ``notes`` ([(page, la note rangée sur son brouillon)]) redessinée telle
    quelle à sa place — la même note, octet de dessin pour octet de dessin ; ``planche(d, i)`` : la planche de la note
    ``i``, sur sa propre page. Rend (octets, [(note, sa première page, ses débordements)])."""
    S = Encre()
    garde_meta = dict(meta, bureau=meta["bureau"] + " · " + TITRE, titre=titre)
    n_recap = RC.pages(len(recap))
    d = brouillon(f"{TITRE} — {titre}")
    debut = garde(S, d, garde_meta, sommaire, avant=[dict(titre=titre_recap, pages=n_recap)] if n_recap else None) + 1
    if n_recap:
        d.new_page(A3L)
        if RC.dessiner(S, d, garde_meta, titre_recap, colonnes, recap, sans_taux(meta), premiere_neuve=False,
                       format_page=A3L) != n_recap:
            raise ValueError("le sommaire et le récapitulatif ne comptent pas les mêmes pages")
        debut += n_recap
    posees = []
    for i, (page, n) in enumerate(notes):
        d.new_page(A3L)
        note = NoteA3(page, air=n.air, recap_entier=n.recap_entier, a_part=n.a_part)
        warn = list(note.construire(d))
        if planche:
            d.new_page(A3L)
            warn += planche(d, i)
        posees.append((note, debut, warn))
        debut += note.pages + (1 if planche else 0)
    return d.octets(), posees


@dataclass
class Rendu:
    """Ce que la note d'un cas a imprimé : son nom, son calcul, la ``Page`` composée, sa mise en page (``note`` : blocs, lignes, pages,
    dessins posés) et sa première page dans le document."""
    nom: str
    calc: object
    page: object
    note: NoteA3
    debut: int


PLACE_SOMMAIRE = A3L[0] - 2 * 52 - 26            # pt : du titre d'une ligne du sommaire à la marge droite (``ndc_pdf.styles.garde_lignes``)


def au_sommaire(titre):
    """Le titre d'un cas sur sa ligne du sommaire ; la fin d'une phrase plus longue que la ligne passe dessous, coupée entre deux mots de la
    phrase (24/12/2026 : une platine d'about soudée par tronçons sortait de la page)."""
    mots = titre.split(" · ")
    n = len(mots)
    while n > 1 and string_width(" · ".join(mots[:n]), Encre.f_h, 11) > PLACE_SOMMAIRE:
        n -= 1
    return {"titre": " · ".join(mots[:n]), "sous": " · ".join(mots[n:])}


def des_cas(meta, titre, calculs, formes, titre_du_cas, titre_recap, colonnes, ligne_recap):
    """Le document d'une note faite de CAS : la garde (son sommaire : la phrase et la page de chaque cas), le récapitulatif quand elle en a
    plusieurs, puis la note de chacun. ``calculs`` : un calcul par cas (``calc.cas`` : ce qu'il a de saisi) ; ``formes(calc)`` : ses
    fabriques de ``Page``, de la plus développée à la plus courte — la première qui tient dans la mise en page est gardée
    (24/12/2026 : un groupe de beaucoup de lignes de gorge dépassait sa colonne, et la note ne sortait pas). Rend (octets,
    [``Rendu``], débordements)."""
    notes = []
    for calc in calculs:
        for composer in formes(calc):
            page = composer()
            _d, n = ranger(page, brouillon)
            if not n.warnings:
                break
        notes.append((page, n))
    sommaire = [dict(au_sommaire(titre_du_cas(calc)), pages=n.pages) for calc, (_p, n) in zip(calculs, notes)]
    octets, posees = reunir(meta, titre, sommaire, notes, titre_recap, colonnes, [ligne_recap(calc) for calc in calculs])
    noms = [str(calc.cas.get("nom") or "") for calc in calculs]
    rendus = [Rendu(nom, calc, page, note, debut) for nom, calc, (page, _n), (note, debut, _w) in zip(noms, calculs, notes, posees)]
    warn = [f"{nom or 'cas'} : {w}" for nom, (_p, n) in zip(noms, notes) for w in n.warnings]
    warn += [f"{nom or 'cas'} : {w}" for nom, (_p, n), (_note, _debut, ws) in zip(noms, notes, posees) for w in ws if w not in n.warnings]
    return octets, rendus, warn


def refus(quoi, nom, warn):
    """Une note qui déborde de sa mise en page ne sort pas : jamais une note tronquée."""
    return ValueError(f"La note de {quoi} « {nom} » ne tient pas dans sa mise en page (" + " ; ".join(warn)
                      + ") : elle ne sort pas tronquée. À signaler au bureau ; l'écran garde tout le calcul.")


def taux_recap(eta_affiche):
    """Le taux d'un élément dans le récapitulatif d'un document en A3, quand l'écran l'a déjà borné (le site :
    ``assemblages.eta_R``) : à une décimale, par la règle de l'écran (``taux.pct_vu``, sans le borner deux fois)."""
    return pct_vu(eta_affiche, False)
