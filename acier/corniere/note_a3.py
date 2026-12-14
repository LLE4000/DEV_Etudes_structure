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

``generer_note(etat_ou_cornieres, infos, chemin=None) -> bytes`` : la signature de la note A4 qu'il remplace
(``acier/corniere/note.py``, gardée à cette étape : code mort, à retirer quand l'A3 aura été validée en ligne) ; l'état
de la note du site ({"version": 2, "cornieres": [...]}) ou une liste de cornières ; ``infos`` = {nom_projet, partie,
indice, date[, sans_taux]} (la correspondance avec la note du site : ``api_web/note_corniere.py``). Une cornière hors
domaine arrête la note avec le message du moteur ; une note qui déborde de sa mise en page est refusée (jamais une
note tronquée). ``derniers_rendus`` : ce qui a été imprimé (pour les tests)."""
import io
from dataclasses import dataclass
from typing import Dict, List, Optional

from ndc_pdf.kit import Doc
from ndc_pdf.styles import Encre
from acier.note_a3 import document as DOC
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as SX
from acier.note_a3.feuille import A3L
from acier.note_a3.mise_en_page import NoteA3, ranger
from . import moteur as MO
from . import note_a3_plan as PL
from . import note_a3_textes as TX

TITRE_GARDE = "Cornières d'appui"
TITRE_NOTE = "Note de calcul — " + TITRE_GARDE
TITRE_RECAP = "Récapitulatif des cornières"
SUFFIXE_BUREAU = " · Note de calcul"            # la garde d'un document A3 (celle des assemblages)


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


def _brouillon():
    d = Doc(io.BytesIO(), A3L, title="")
    d.new_page(A3L)
    return d


def _refus(nom: str, warn: List[str]) -> ValueError:
    return ValueError(f"La note de la cornière « {nom} » ne tient pas dans sa mise en page (" + " ; ".join(warn)
                      + ") : elle ne sort pas tronquée. À signaler au bureau ; l'écran garde tout le calcul.")


def generer_note(etat_ou_cornieres, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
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
    # la disposition de chaque note, choisie sur un brouillon (``ranger``)
    choix = []
    for res in resultats:
        p = TX.page(res, meta)
        _d, n = ranger(p, _brouillon)
        if n.warnings:
            raise _refus(str(res["corniere"].get("nom") or "Cornière"), n.warnings)
        choix.append((res, p, n))
    S = Encre()
    garde_meta = dict(meta, bureau=meta["bureau"] + SUFFIXE_BUREAU, titre=TITRE_GARDE)
    lignes = [dict(titre=f"{res['corniere'].get('nom') or 'Cornière'} — {res['section']['designation']}", pages=n.pages + 1)
              for res, _p, n in choix]
    # (13/12/2026) le récapitulatif du document, à plusieurs cornières seulement (la règle du kit : ``recapitulatif.pages``)
    recap = [TX.ligne_recap(res, SX.sans_taux(meta)) for res, _p, _n in choix]
    n_recap = RC.pages(len(recap))
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=TITRE_NOTE)
    d.new_page(A3L)
    page = DOC.garde(S, d, garde_meta, lignes, avant=[dict(titre=TITRE_RECAP, pages=n_recap)] if n_recap else None) + 1
    if n_recap:
        d.new_page(A3L)
        if RC.dessiner(S, d, garde_meta, TITRE_RECAP, TX.COLONNES_RECAP, recap, SX.sans_taux(meta), premiere_neuve=False,
                       format_page=A3L) != n_recap:
            raise ValueError("le sommaire et le récapitulatif ne comptent pas les mêmes pages")
        page += n_recap
    rendus, warn = [], []
    for res, p, n in choix:
        nom = str(res["corniere"].get("nom") or "Cornière")
        d.new_page(A3L)
        note = NoteA3(p, air=n.air, recap_entier=n.recap_entier)
        warn += note.construire(d)
        d.new_page(A3L)
        plan = PL.Plan(res, meta, p.titre)
        warn += plan.construire(d)
        rendus.append(Rendu(nom, res, note, plan, page))
        page += note.pages + 1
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
