# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE du choix de profilé — le DOCUMENT (une responsabilité : la garde, le récapitulatif des
barres et la note de chaque barre sur le papier A3, en un PDF).

Décisions du propriétaire (10/12/2026 et 12/12/2026, pour toutes les notes du module acier) : TOUT le document en A3
paysage ; la garde du gabarit (``acier/note_a3/document.garde`` : sans la légende des couleurs, son sommaire donne le
titre et la page de chaque note) ; le RÉCAPITULATIF du document (``recapitulatif`` : chaque barre, son profilé retenu,
son taux à une décimale par la règle de l'écran du site, la vérification dimensionnante et son état — aucun taux sans
les taux) ; puis une note par barre, à la suite, au gabarit A3 — ses pages de calcul (le kit les range :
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
from acier.note_a3 import sans_taux as SX
from acier.note_a3.feuille import A3L
from acier.note_a3.mise_en_page import NoteA3, ranger
from ndc_pdf.kit import Doc, chip, mix
from ndc_pdf.styles import Encre

from . import note_profil_page as PG
from . import profil as P

TITRE_GARDE = "Barres en acier"
TITRE_NOTE = "Note de calcul — " + TITRE_GARDE
TITRE_RECAP = "Récapitulatif des barres"
SUFFIXE_BUREAU = " · Note de calcul"            # la garde d'un document A3 (celle des assemblages, des cornières)
PAR_PAGE = 22                                   # barres par page du récapitulatif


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
    niv = PG.niveau(rv)
    modele = PG._modele(el) if el["mode"] == "chargee" else "efforts imposés"
    return dict(profil=f"{rv['profil']} {el['nuance']}", modele=modele, taux=None if sans else PG.taux_barre(rv),
                dim=PG.nom_dimensionnant(rv), etat=PG.mot_etat(rv), couleur=PG.COULEURS.get(niv, "att"))


def recapitulatif(S, d, meta: Dict, lignes: List[Dict]) -> int:
    """Le RÉCAPITULATIF du document : une ligne par barre (N°, barre, profilé retenu, modèle, taux, état), la
    dimensionnante dessous ; ``PAR_PAGE`` barres par page. Rend le nombre de pages dessinées."""
    W, H = d.W, d.H
    m = 52
    sans = SX.sans_taux(meta)
    x_nom, x_prof, x_mod = m + 30, m + 190, m + 400
    l_etat, l_taux = 90, 70
    x_taux = W - m - l_etat - 12
    n = 0
    for debut in range(0, max(1, len(lignes)), PAR_PAGE):
        if n:
            d.new_page(A3L)
        n += 1
        d.box(0, H - 96, W, 96, fill=S.panel)
        d.t(m, H - 44, meta.get("bureau", ""), S.f_v, 8.6, S.acc, track=1.6)
        d.t(m, H - 72, TITRE_RECAP + (" (suite)" if debut else ""), S.f_h, 18, S.ink)
        d.line(m, H - 96, W - m, H - 96, S.acc, 1.2)
        y = H - 122
        for lab, x, align in (("N°", m, "left"), ("BARRE", x_nom, "left"), ("PROFILÉ RETENU", x_prof, "left"),
                              ("MODÈLE", x_mod, "left"), ("TAUX", x_taux, "right"), ("ÉTAT", W - m, "right")):
            if sans and lab == "TAUX":
                continue
            d.t(x, y, lab, S.f_v, 6.6, S.mut, align, track=1.1)
        y -= 6
        d.line(m, y, W - m, y, S.acc, 0.8)
        for i, lg in enumerate(lignes[debut:debut + PAR_PAGE], start=debut):
            y -= 21
            col = {"ok": S.ok, "att": S.att, "ko": S.ko}[lg["couleur"]]
            d.t(m, y, f"{i + 1:02d}", S.f_h, 8.0, mix(S.acc, "#FFFFFF", 0.55))
            d.t(x_nom, y, d.fit(lg["nom"], S.f_h, 8.4, x_prof - x_nom - 8), S.f_h, 8.4, S.ink)
            d.t(x_prof, y, d.fit(lg["profil"], S.f_h, 8.4, x_mod - x_prof - 8), S.f_h, 8.4, S.ink)
            d.t(x_mod, y, d.fit(lg["modele"], S.f_b, 8.0, x_taux - l_taux - x_mod), S.f_b, 8.0, S.ink)
            if not sans and lg["taux"]:
                d.t(x_taux, y, lg["taux"], S.f_v, 8.0, col, "right")
            chip(d, W - m, y - 2, lg["etat"].upper(), S.f_v, 6.4, "#FFFFFF", col, align="right")
            if lg["dim"]:
                d.t(x_nom, y - 11, d.fit("dimensionnant : " + lg["dim"], S.f_b, 7.4, W - m - l_etat - x_nom), S.f_b, 7.4, S.mut)
            d.line(m, y - 17, W - m, y - 17, mix(S.rule, S.ink, 0.06), 0.5)
            y -= 11
    return n


def generer_note(etat: Dict, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """Le document (bytes PDF) : la garde, le récapitulatif des barres, puis la note de chaque barre."""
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
    n_recap = -(-len(recap) // PAR_PAGE)
    lignes = [dict(titre=f"{nom_barre(el, i)} — {P.vue(r, impression)['profil']}", pages=n.pages)
              for i, (el, r, _p, n) in enumerate(choix)]
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=TITRE_NOTE)
    d.new_page(A3L)
    page = DOC.garde(S, d, garde_meta, lignes, avant=[dict(titre=TITRE_RECAP, pages=n_recap)]) + 1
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
