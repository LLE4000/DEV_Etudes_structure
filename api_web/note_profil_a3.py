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

``generer_note(etat, infos) -> bytes`` : ``etat`` = l'état de la note du site ({"version", "elements",
"impression", …}, relu par ``profil.normaliser``) ; ``infos`` = {nom_projet, partie, indice, date[, sans_taux]} (la
correspondance avec la note du site : ``api_web/note_profil.py``). Une barre que le moteur refuse arrête la note avec
son message ; une note qui déborde de sa mise en page est refusée (jamais une note tronquée). ``derniers_rendus`` :
ce qui a été imprimé (pour les tests)."""
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional

from acier.note_a3 import document as DOC
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as SX
from acier.profiles.designation import ecrite
from acier.note_a3.mise_en_page import NoteA3, ranger

from . import note_profil_page as PG
from . import profil as P

TITRE_GARDE = "Barres en acier"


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


def nom_barre(el: Dict, i: int) -> str:
    return str(el.get("nom") or "").strip() or f"Barre {i + 1}"


def ligne_recap(nom: str, el: Dict, r: Dict, impression: str, sans: bool) -> RC.Element:
    """Une barre au récapitulatif du document : son profilé retenu, son acier et son modèle, son taux (la règle de
    l'écran du site, une décimale), la dimensionnante et son état (les mots et la couleur de l'écran)."""
    rv = P.vue(r, impression)
    modele = PG._modele(el) if el["mode"] == "chargee" else "efforts imposés"
    return RC.Element([nom, f"{ecrite(rv['profil'])} {el['nuance']}", modele], None if sans else PG.taux_barre(rv), PG.mot_etat(rv, sans),
                      PG.COULEURS.get(PG.niveau(rv, sans), "att"), "", PG.nom_dimensionnant(rv))


# les colonnes du récapitulatif des barres (le kit : ``acier/note_a3/recapitulatif``, une source avec les assemblages)
COLONNES = (RC.Colonne("BARRE", 30), RC.Colonne("PROFILÉ RETENU", 190), RC.Colonne("MODÈLE", 400, gras=False))


def generer_note(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    """Le document (bytes PDF) : la garde, le récapitulatif des barres (à plusieurs barres), puis la note de chaque
    barre."""
    global derniers_rendus, derniers_avertissements
    etat = P.normaliser(copy.deepcopy(etat))
    impression = etat.get(P.IMPRESSION, P.IMPRESSIONS[0])
    meta = DOC.doc_meta(infos)
    resultats = []
    for i, el in enumerate(etat["elements"]):
        try:
            resultats.append((nom_barre(el, i), el, P.calculer(el)))
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"La note n'est pas préparée : barre « {nom_barre(el, i)} », {err}") from err
    if not resultats:
        raise ValueError("La note n'a aucune barre : rien à imprimer.")
    notes = []
    for nom, el, r in resultats:
        p = PG.page(el, r, impression, meta)
        _d, n = ranger(p, DOC.brouillon)
        if n.warnings:
            raise DOC.refus("la barre", nom, n.warnings)
        notes.append((p, n))
    sommaire = [dict(titre=f"{nom} — {ecrite(P.vue(r, impression)['profil'])}", pages=n.pages) for (nom, _el, r), (_p, n) in zip(resultats, notes)]
    octets, posees = DOC.reunir(meta, TITRE_GARDE, sommaire, notes, "Récapitulatif des barres", COLONNES,
                                [ligne_recap(nom, el, r, impression, SX.sans_taux(meta)) for nom, el, r in resultats])
    warn = [w for _note, _debut, ws in posees for w in ws]
    if warn:
        raise DOC.refus("la barre", resultats[0][0], warn)
    derniers_rendus = [Rendu(nom, el, r, p, note, debut) for (nom, el, r), (p, _n), (note, debut, _w) in zip(resultats, notes, posees)]
    derniers_avertissements = warn
    return octets


derniers_rendus: List[Rendu] = []
derniers_avertissements: List[str] = []
