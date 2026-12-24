# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des soudures — le DOCUMENT (une responsabilité : la garde et la note de chaque cas sur le
papier A3, en un PDF ; le générateur que le site, l'écran Streamlit et le bouton « Note PDF » appellent).

Décisions du propriétaire (10/12/2026 et 12/12/2026, pour toutes les notes du module acier ; lot NA4 4/7) : TOUT le
document en A3 paysage ; la garde du gabarit (``acier/note_a3/document.garde`` : sans la légende des couleurs, son
sommaire donne la phrase et la page de chaque cas) ; le RÉCAPITULATIF du document quand il a plusieurs cas (décision
du 13/12/2026 : la règle et le dessin du kit, ``recapitulatif``) ; puis, PAR CAS, une note au gabarit A3 (``note_a3_textes.page``) —
ses pages de calcul, rangées par le kit (``mise_en_page.ranger`` : une page quand c'est possible, la colonne grise en
page 1 seulement). Plusieurs cas : une note par cas, à la suite, comme les assemblages. Les soudures n'ont pas de
planche à l'échelle : pas de page de plan. (Avant : une feuille A4 paysage et ses annexes par cas, la note « à la main »
du 07/12/2026.)

Le document est dessiné en UN seul PDF : la disposition de chaque note est d'abord choisie sur un brouillon (``ranger``),
puis redessinée telle quelle à sa place dans le document (``NoteA3(page, air=…, recap_entier=…)``).

``generer_note(etat, cas=None, infos=None, chemin=None) -> bytes`` : la signature d'avant — la note d'UN cas (le cas
actif par défaut), sa garde comprise (l'écran Streamlit) ; ``generer_document(etat, infos=None, chemin=None)`` : la
note de TOUS les cas de l'état (le site : ``api_web/note_cas.pdf``). ``infos`` = {nom_projet, partie, indice, date[,
sans_taux]}. ``derniers_avertissements`` : les débordements (vide si tout tient ; le site refuse alors la note, jamais
tronquée) ; ``derniers_rendus`` : ce qui a été imprimé (pour les tests)."""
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

from . import etat as ET
from . import note_calcul as NC
from . import note_a3_textes as TX
from . import scene as SCN

TITRE_GARDE = TX.TITRE
TITRE_NOTE = "Note de calcul — " + TITRE_GARDE
TITRE_RECAP = "Récapitulatif des soudures"
SUFFIXE_BUREAU = " · Note de calcul"            # la garde d'un document A3 (celle des assemblages, des cornières)
STATUTS = NC.STATUTS
# ce que l'écran Streamlit dit de la note (l'aide du bouton « 📄 Note ») : la phrase du gabarit — pas de plan
AIDE_PDF = DOC.aide_pdf(plan=False)


class Calcul:
    """Ce que la note imprime d'un cas, calculé une fois : le résultat du moteur, la scène commune à l'écran."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.res = ET.verifier(cas)
        SP, _ = NC.site()
        self.sc = SCN.scene(cas, self.res, {"charge_absente": SP.charge_absente(cas)})


@dataclass
class Rendu:
    """Ce que la note d'un cas a imprimé : son nom, le calcul, la ``Page`` composée, la mise en page de son calcul
    (``note`` : blocs, lignes, pages, dessins posés) et sa première page dans le document."""
    nom: str
    calc: Calcul
    page: object
    note: NoteA3
    debut: int


PLACE_SOMMAIRE = A3L[0] - 2 * 52 - 26            # pt : du titre d'une ligne du sommaire à la marge droite (``ndc_pdf.styles.garde_lignes``)


def _au_sommaire(d, S, titre: str) -> Dict[str, str]:
    """Le titre d'un cas sur sa ligne du sommaire ; la fin d'une phrase plus longue que la ligne passe dessous, coupée entre deux mots de la
    phrase (24/12/2026 : une platine d'about soudée par tronçons sortait de la page)."""
    mots = titre.split(" · ")
    n = len(mots)
    while n > 1 and d.w(" · ".join(mots[:n]), S.f_h, 11) > PLACE_SOMMAIRE:
        n -= 1
    return {"titre": " · ".join(mots[:n]), "sous": " · ".join(mots[n:])}


def _brouillon():
    d = Doc(io.BytesIO(), A3L, title="")
    d.new_page(A3L)
    return d


def _document(etat: Dict, liste: List[Dict], infos: Optional[Dict], chemin: Optional[str]) -> bytes:
    global derniers_rendus, derniers_avertissements
    meta = DOC.doc_meta(infos)
    choix, warn = [], []
    for cas in liste:
        calc = Calcul(etat, cas)
        # (24/12/2026) la première forme qui tient (``TX.formes``) : un groupe de beaucoup de lignes de gorge — une pénétration partielle
        # en a trois par cordon, et chaque tronçon les siennes — dépassait sa colonne, et la note ne sortait pas
        for forme in TX.formes(calc.res):
            p = TX.page(cas, calc.res, calc.sc, meta, forme)
            _d, n = ranger(p, _brouillon)
            if not n.warnings:
                break
        warn += [f"{cas.get('nom') or 'cas'} : {w}" for w in n.warnings]
        choix.append((calc, p, n))
    S = Encre()
    garde_meta = dict(meta, bureau=meta["bureau"] + SUFFIXE_BUREAU, titre=TITRE_GARDE)
    # (13/12/2026) le récapitulatif du document, à plusieurs cas seulement (la règle du kit : ``recapitulatif.pages``)
    recap = [TX.ligne_recap(calc.cas, calc.res, SX.sans_taux(meta)) for calc, _p, _n in choix]
    n_recap = RC.pages(len(recap))
    tampon = io.BytesIO()
    d = Doc(tampon, A3L, title=TITRE_NOTE)
    d.new_page(A3L)
    lignes = [dict(_au_sommaire(d, S, NC.titre(calc.cas, calc.res)), pages=n.pages) for calc, _p, n in choix]
    page = DOC.garde(S, d, garde_meta, lignes, avant=[dict(titre=TITRE_RECAP, pages=n_recap)] if n_recap else None) + 1
    if n_recap:
        d.new_page(A3L)
        if RC.dessiner(S, d, garde_meta, TITRE_RECAP, TX.COLONNES_RECAP, recap, SX.sans_taux(meta), premiere_neuve=False,
                       format_page=A3L) != n_recap:
            raise ValueError("le sommaire et le récapitulatif ne comptent pas les mêmes pages")
        page += n_recap
    rendus = []
    for calc, p, n in choix:
        d.new_page(A3L)
        note = NoteA3(p, air=n.air, recap_entier=n.recap_entier)
        warn += [f"{calc.cas.get('nom') or 'cas'} : {w}" for w in note.construire(d) if w not in n.warnings]
        rendus.append(Rendu(str(calc.cas.get("nom") or ""), calc, p, note, page))
        page += note.pages
    d.save()
    octets = tampon.getvalue()
    derniers_rendus, derniers_avertissements = rendus, warn
    if chemin:
        with open(chemin, "wb") as fh:
            fh.write(octets)
    return octets


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """La note (bytes PDF) d'UN cas — le cas actif par défaut : la garde, puis ses pages de calcul."""
    return _document(etat, [cas or ET.cas_actif(etat)], infos, chemin)


def generer_document(etat: Dict, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """La note (bytes PDF) de TOUS les cas de l'état, dans leur ordre : la garde, puis la note de chaque cas."""
    return _document(etat, list(etat.get("cas") or []), infos, chemin)


derniers_rendus: List[Rendu] = []
derniers_avertissements: List[str] = []
