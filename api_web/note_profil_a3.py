# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE du choix de profilé — le DOCUMENT (une responsabilité : la garde, le récapitulatif des
barres et la note de chaque barre sur le papier A3, en un PDF).

Décisions du propriétaire (10/12/2026 et 12/12/2026, pour toutes les notes du module acier) : TOUT le document en A3
paysage ; la garde du gabarit (``acier/note_a3/document.garde`` : sans la légende des couleurs, son sommaire donne le
titre et la page de chaque note) ; le RÉCAPITULATIF du document (``recapitulatif`` : chaque barre, son profilé retenu,
son taux à une décimale par la règle de l'écran du site, la vérification dimensionnante et son état — aucun taux sans
les taux), seulement quand le document a plusieurs barres (décision du 13/12/2026 : ``recapitulatif.pages``, la règle
du kit) ; puis une note par barre, à la suite, au gabarit A3 — ses pages de calcul (le kit les range :
``mise_en_page.ranger``, une page quand c'est possible, la colonne grise en page 1 seulement). Le choix de profilé n'a
pas de planche à l'échelle : pas de page de plan.

Le document est dessiné en UN seul PDF : la disposition de chaque note est d'abord choisie sur un brouillon
(``ranger``), puis redessinée telle quelle à sa place dans le document (``NoteA3(page, air=…, recap_entier=…)``).

``generer_note(etat, infos, chemin=None) -> bytes`` : ``etat`` = l'état de la note du site ({"version", "elements",
"impression", …}, relu par ``profil.normaliser``) ; ``infos`` = {nom_projet, partie, indice, date[, sans_taux]} (la
correspondance avec la note du site : ``api_web/note_profil.py``). Une barre que le moteur refuse arrête la note avec
son message ; une note qui déborde de sa mise en page est refusée (jamais une note tronquée). ``derniers_rendus`` :
ce qui a été imprimé (pour les tests)."""
import copy
import io
from dataclasses import dataclass
from typing import Dict, List, Optional

from acier.note_a3 import document as DOC
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as SX
from acier.profiles.designation import ecrite
from acier.note_a3.feuille import A3L
from acier.note_a3.mise_en_page import NoteA3, ranger
from ndc_pdf.kit import Doc
from ndc_pdf.styles import Encre

from . import note_profil_page as PG
from . import profil as P

TITRE_GARDE = "Barres en acier"
TITRE_NOTE = "Note de calcul — " + TITRE_GARDE
TITRE_RECAP = "Récapitulatif des barres"
SUFFIXE_BUREAU = " · Note de calcul"            # la garde d'un document A3 (celle des assemblages, des cornières)
PAR_PAGE = RC.PAR_PAGE                          # barres par page du récapitulatif (le kit)


@dataclass
class Rendu:
    """Ce que la note d'une barre a imprimé : son nom, la barre, le résultat du moteur, la ``Page`` composée, la mise en
    page de son calcul (``note`` : blocs, lignes, pages, dessins posés) et sa première page dans le document."""
    nom: str
    el: dict
    res: dict
    page: object
    note: NoteA3
    debut: int


def _brouillon():
    d = Doc(io.BytesIO(), A3L, title="")
    d.new_page(A3L)
    return d


def _refus(nom: str, warn: List[str]) -> ValueError:
    return ValueError(f"La note de la barre « {nom} » ne tient pas dans sa mise en page (" + " ; ".join(warn)
                      + ") : elle ne sort pas tronquée. À signaler au bureau ; l'écran garde tout le calcul.")


def nom_barre(el: Dict, i: int) -> str:
    return str(el.get("nom") or "").strip() or f"Barre {i + 1}"


def ligne_recap(el: Dict, r: Dict, impression: str, sans: bool) -> Dict:
    """Une barre au récapitulatif du document : son profilé retenu, son acier et son modèle, son taux (la règle de
    l'écran du site, une décimale), la dimensionnante et son état (les mots et la couleur de l'écran)."""
    rv = P.vue(r, impression)
    niv = PG.niveau(rv, sans)
    modele = PG._modele(el) if el["mode"] == "chargee" else "efforts imposés"
    return dict(profil=f"{ecrite(rv['profil'])} {el['nuance']}", modele=modele, taux=None if sans else PG.taux_barre(rv),
                dim=PG.nom_dimensionnant(rv), etat=PG.mot_etat(rv, sans), couleur=PG.COULEURS.get(niv, "att"))


# les colonnes du récapitulatif des barres (le kit : ``acier/note_a3/recapitulatif``, une source avec les assemblages)
COLONNES = (RC.Colonne("BARRE", 30), RC.Colonne("PROFILÉ RETENU", 190), RC.Colonne("MODÈLE", 400, gras=False))


def recapitulatif(S, d, meta: Dict, lignes: List[Dict]) -> int:
    """Le RÉCAPITULATIF du document : une ligne par barre (N°, barre, profilé retenu, modèle, taux, état), la
    dimensionnante dessous — le dessin du kit (``recapitulatif.dessiner``, NA4 7/7), sur la page courante puis sur des
    pages neuves. Rend le nombre de pages dessinées."""
    elements = [RC.Element([lg["nom"], lg["profil"], lg["modele"]], lg["taux"], lg["etat"], lg["couleur"], "", lg["dim"])
                for lg in lignes]
    return RC.dessiner(S, d, meta, TITRE_RECAP, COLONNES, elements, SX.sans_taux(meta), premiere_neuve=False, format_page=A3L)


def generer_note(etat: Dict, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """Le document (bytes PDF) : la garde, le récapitulatif des barres (à plusieurs barres), puis la note de chaque
    barre."""
    global derniers_rendus, derniers_avertissements
    etat = P.normaliser(copy.deepcopy(etat))
    impression = etat.get(P.IMPRESSION, P.IMPRESSIONS[0])
    meta = DOC.doc_meta(infos)
    sans = SX.sans_taux(meta)
    resultats = []
    for i, el in enumerate(etat["elements"]):
        try:
            resultats.append((el, P.calculer(el)))
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"La note n'est pas préparée : barre « {nom_barre(el, i)} », {err}") from err
    if not resultats:
        raise ValueError("La note n'a aucune barre : rien à imprimer.")
    # la disposition de chaque note, choisie sur un brouillon (``ranger``)
    choix = []
    for i, (el, r) in enumerate(resultats):
        p = PG.page(el, r, impression, meta)
        _d, n = ranger(p, _brouillon)
        if n.warnings:
            raise _refus(nom_barre(el, i), n.warnings)
        choix.append((el, r, p, n))
    S = Encre()
    garde_meta = dict(meta, bureau=meta["bureau"] + SUFFIXE_BUREAU, titre=TITRE_GARDE)
    recap = [dict(ligne_recap(el, r, impression, sans), nom=nom_barre(el, i)) for i, (el, r, _p, _n) in enumerate(choix)]
    n_recap = RC.pages(len(recap), PAR_PAGE)        # (13/12/2026) aucune page pour une barre seule : son bandeau suffit
    lignes = [dict(titre=f"{nom_barre(el, i)} — {ecrite(P.vue(r, impression)['profil'])}", pages=n.pages)
              for i, (el, r, _p, n) in enumerate(choix)]
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=TITRE_NOTE)
    d.new_page(A3L)
    page = DOC.garde(S, d, garde_meta, lignes, avant=[dict(titre=TITRE_RECAP, pages=n_recap)] if n_recap else None) + 1
    if n_recap:
        d.new_page(A3L)
        if recapitulatif(S, d, garde_meta, recap) != n_recap:
            raise ValueError("le sommaire et le récapitulatif ne comptent pas les mêmes pages")
    page += n_recap
    rendus, warn = [], []
    for i, (el, r, p, n) in enumerate(choix):
        d.new_page(A3L)
        note = NoteA3(p, air=n.air, recap_entier=n.recap_entier)
        warn += note.construire(d)
        rendus.append(Rendu(nom_barre(el, i), el, r, p, note, page))
        page += note.pages
    if warn:
        raise _refus(rendus[0].nom, warn)
    d.save()
    octets = tampon.getvalue()
    derniers_rendus, derniers_avertissements = rendus, warn
    if chemin:
        with open(chemin, "wb") as fh:
            fh.write(octets)
    return octets


derniers_rendus: List[Rendu] = []
derniers_avertissements: List[str] = []
