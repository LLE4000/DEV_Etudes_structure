# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des cornières d'appui — le DOCUMENT (une responsabilité : la garde et la note de chaque
cornière sur le papier A3, en un PDF ; le générateur que le site appelle).

Décisions du propriétaire (10/12/2026 et 12/12/2026, pour toutes les notes du module acier) : TOUT le document en A3
paysage ; la garde du gabarit (``acier/note_a3/document.garde`` : sans la légende des couleurs, son sommaire donne le
titre et la page de chaque note) ; le RÉCAPITULATIF du document quand il a plusieurs cornières (décision du
13/12/2026 : la règle et le dessin du kit, ``recapitulatif`` ; une ligne par cornière : son profil, sa configuration,
son taux, son verdict et sa dimensionnante) ; puis, PAR CORNIÈRE, une note au gabarit A3 — ses pages de calcul (le kit les range :
``mise_en_page.ranger``, une page quand c'est possible, la colonne grise en page 1 seulement), puis le PLAN DE PRINCIPE
sur sa propre page (``note_a3_plan.Plan``), sans aucun calcul dessus. Plusieurs cornières : une note par cornière, à la
suite, comme les assemblages.

Le document est dessiné en UN seul PDF (le navigateur n'a pas de quoi réunir des PDF côté moteur) : la disposition de
chaque note est d'abord choisie sur un brouillon (``ranger`` : la mise en page ordinaire, resserrée, ou le
récapitulatif entier), puis redessinée telle quelle à sa place dans le document — la même note, octet de dessin pour
octet de dessin.

``generer_note(etat_ou_cornieres, infos) -> bytes`` : l'état de la note du site ({"version": 2, "cornieres": [...]}) ou
une liste de cornières ; ``infos`` = {nom_projet, partie, indice, date[, sans_taux]} (la correspondance avec la note du
site : ``api_web/note_corniere.py``). Une cornière hors domaine arrête la note avec le message du moteur ; une note qui
déborde de sa mise en page est refusée (jamais une note tronquée). ``derniers_rendus`` : ce qui a été imprimé (pour les
tests)."""
from dataclasses import dataclass
from typing import Dict, List, Optional

from acier.note_a3 import document as DOC
from acier.note_a3 import sans_taux as SX
from acier.note_a3.mise_en_page import NoteA3, ranger
from . import moteur as MO
from . import note_a3_plan as PL
from . import note_a3_textes as TX

TITRE_GARDE = "Cornières d'appui"


@dataclass
class Rendu:
    """Ce que la note d'une cornière a imprimé : son nom, le résultat du moteur, la mise en page de son calcul (``note`` :
    blocs, lignes, pages, dessins posés), son plan (``plan`` : l'échelle) et sa première page dans le document."""
    nom: str
    res: dict
    note: NoteA3
    plan: PL.Plan
    debut: int


def cornieres_de(etat_ou_cornieres) -> List[Dict]:
    """Les cornières d'une note : l'état du site ({"cornieres": [...]}) ou une liste ; ValueError s'il n'y en a aucune."""
    liste = etat_ou_cornieres.get("cornieres") if isinstance(etat_ou_cornieres, dict) else etat_ou_cornieres
    if not isinstance(liste, list) or not liste:
        raise ValueError("La note n'a aucune cornière : rien à imprimer.")
    return list(liste)


def generer_note(etat_ou_cornieres, infos: Optional[Dict] = None) -> bytes:
    """Le document (bytes PDF) : la garde, le récapitulatif (à plusieurs cornières), puis la note de chaque cornière (ses
    pages de calcul, son plan de principe)."""
    global derniers_rendus, derniers_avertissements
    meta = DOC.doc_meta(infos)
    resultats = []
    for i, c in enumerate(cornieres_de(etat_ou_cornieres)):
        try:
            resultats.append(MO.verifier(c))
        except ValueError as err:
            nom = (c.get("nom") if isinstance(c, dict) else None) or f"n° {i + 1}"
            raise ValueError(f"La note n'est pas préparée : cornière « {nom} », {err}") from err
    noms = [str(res["corniere"].get("nom") or "Cornière") for res in resultats]
    notes = []
    for nom, res in zip(noms, resultats):
        p = TX.page(res, meta)
        _d, n = ranger(p, DOC.brouillon)
        if n.warnings:
            raise DOC.refus("la cornière", nom, n.warnings)
        notes.append((p, n))
    plans = [PL.Plan(res, meta, p.titre) for res, (p, _n) in zip(resultats, notes)]
    sommaire = [dict(titre=f"{nom} — {res['section']['designation']}", pages=n.pages + 1)
                for nom, res, (_p, n) in zip(noms, resultats, notes)]
    octets, posees = DOC.reunir(meta, TITRE_GARDE, sommaire, notes, "Récapitulatif des cornières", TX.COLONNES_RECAP,
                                [TX.ligne_recap(res, SX.sans_taux(meta)) for res in resultats], lambda d, i: plans[i].construire(d))
    warn = [w for _note, _debut, ws in posees for w in ws]
    if warn:
        raise DOC.refus("la cornière", noms[0], warn)
    derniers_rendus = [Rendu(nom, res, note, plan, debut) for nom, res, plan, (note, debut, _w) in zip(noms, resultats, plans, posees)]
    derniers_avertissements = warn
    return octets


derniers_rendus: List[Rendu] = []
derniers_avertissements: List[str] = []
