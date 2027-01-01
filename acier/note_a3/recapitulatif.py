# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le RÉCAPITULATIF d'un document (une responsabilité : la page qui réunit les éléments
d'un document, une ligne par élément).

NA4 7/7 (relecture du lot) : UNE source pour les documents qui en ont un — les assemblages (``acier/rapport_projet``) et
le choix de profilé (``api_web/note_profil_a3``). Avant, deux copies, et déjà deux écritures : « η MAX » ou « TAUX »,
« dimensionnante : » ou « dimensionnant : », 20 ou 22 éléments par page. Les mots sont ceux des décisions du
propriétaire (« taux », « Taux maximal … — dimensionnant : … »).

Chaque élément tient sur DEUX lignes : la première porte son numéro, ses colonnes (celles de son module), son taux (la
règle de l'écran ; aucun sans les taux) et la pastille de son état (le mot et la couleur de l'écran du module) ; la
seconde, en retrait et plus discrète, son détail et la vérification dimensionnante. ``PAR_PAGE`` éléments par page ; la
légende d'un module (ses couleurs) en pied, s'il en a une.

Décision du propriétaire du 13/12/2026 (« Page de récapitulatif : pour un seul élément, elle répète l'en-tête. Je la
garde seulement quand la note a plusieurs éléments ? » — « oui ») : un document n'a de récapitulatif que s'il a
PLUSIEURS éléments (``MIN_ELEMENTS``) ; un seul élément : son bandeau suffit. La règle est ici (``pages``) : les
quatre modules la lisent — les assemblages et les barres perdent la page d'un élément seul, les cornières et les
soudures gagnent la leur à plusieurs éléments."""
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from ndc_pdf.kit import chip, mix
from acier.note_a3.feuille import ecriture

MARGE = 52
PAR_PAGE = 20                      # éléments par page (deux lignes chacun, un pas de 32 pt sous l'en-tête)
MIN_ELEMENTS = 2                   # (13/12/2026) un récapitulatif à partir de deux éléments ; un seul : son bandeau suffit
N_, TAUX, ETAT = "N°", "TAUX", "ÉTAT"
DIMENSIONNANT = "dimensionnant : "
L_ETAT = 90                        # la réserve de la pastille d'état (pt)
L_TAUX = 60                        # la largeur de la colonne du taux (pt), son texte à droite


@dataclass
class Colonne:
    """Une colonne de la première ligne : son titre (en capitales), son abscisse depuis la marge (pt ; ``_abscisses`` la pousse
    quand le texte d'avant est plus long) et son corps
    (« titre » : en gras, 8,4 pt ; sinon le texte courant, 8 pt)."""
    titre: str
    x: float
    gras: bool = True


@dataclass
class Element:
    """Un élément du document : le texte de chaque colonne, son taux écrit (None : aucun), le mot de son état, sa
    couleur (« ok », « att », « ko » : celles de l'écran ; une autre clé : le gris), son détail et sa dimensionnante."""
    cols: Sequence[str]
    taux: Optional[str]
    etat: str
    couleur: str
    detail: str = ""
    dim: str = ""


def pages(n: int, par_page: int = PAR_PAGE) -> int:
    """Le nombre de pages du récapitulatif d'un document de ``n`` éléments : aucune sous ``MIN_ELEMENTS`` (un seul
    élément : son bandeau suffit, décision du 13/12/2026)."""
    return 0 if n < MIN_ELEMENTS else -(-n // par_page)


def _corps(S, c: Colonne):
    return (S.f_h, 8.4) if c.gras else (S.f_b, 8.0)


def _abscisses(d, S, colonnes, elements, fin):
    """Les abscisses des colonnes : un texte plus large que la sienne pousse les suivantes (01/01/2027 : « C1 levage … » pour « C1 levage en
    rive », sur une page à moitié vide) ; la dernière garde la place du sien, jusqu'à ``fin``."""
    larges = [max(d.w(str(t or "—"), *_corps(S, c)) for t in textes) + 8.01 for c, textes in zip(colonnes, zip(*(e.cols for e in elements)))]
    xs = [MARGE + c.x for c in colonnes]
    for k in range(1, len(xs)):
        xs[k] = max(xs[k], xs[k - 1] + larges[k - 1])
    xs[-1] = max(MARGE + colonnes[-1].x, min(xs[-1], fin - larges[-1]))
    return xs


def dessiner(S, d, meta, titre: str, colonnes: Sequence[Colonne], elements: Sequence[Element], sans: bool,
             legende: Optional[str] = None, premiere_neuve: bool = True, par_page: int = PAR_PAGE,
             format_page: Optional[tuple] = None) -> int:
    """Dessine le récapitulatif (``S`` : le style, ``d`` : la toile du document) ; ``premiere_neuve`` : sa première page
    est une page neuve (sinon la page courante) ; ``sans`` : la note sans les taux (ni colonne ni nombre). Rend le
    nombre de pages dessinées : aucune pour un document de moins de ``MIN_ELEMENTS`` éléments (``pages``)."""
    if not pages(len(elements), par_page):
        return 0
    d = ecriture(d)                    # (13/12/2026) les unités de l'A3 : « kNm »
    W, H = d.W, d.H
    m = MARGE
    x_taux = W - m - L_ETAT - 12
    xs = _abscisses(d, S, colonnes, elements, x_taux - L_TAUX) + [x_taux - L_TAUX]
    couleurs: Callable[[str], str] = lambda c: {"ok": S.ok, "att": S.att, "av": S.att, "ko": S.ko}.get(c, S.mut)
    n = 0
    for debut in range(0, len(elements), par_page):
        if n or premiere_neuve:
            d.new_page(format_page or (W, H))
        n += 1
        d.box(0, H - 96, W, 96, fill=S.panel)
        d.t(m, H - 44, meta.get("bureau", ""), S.f_v, 8.6, S.acc, track=1.6)
        d.t(m, H - 72, titre + (" (suite)" if debut else ""), S.f_h, 18, S.ink)
        d.line(m, H - 96, W - m, H - 96, S.acc, 1.2)
        y = H - 122
        # (en-têtes déjà en capitales : « η » passé en majuscule deviendrait « Η »)
        entetes = [(N_, m, "left")] + [(c.titre, x, "left") for c, x in zip(colonnes, xs)]
        entetes += ([] if sans else [(TAUX, x_taux, "right")]) + [(ETAT, W - m, "right")]
        for lab, x, align in entetes:
            d.t(x, y, lab, S.f_v, 6.6, S.mut, align, track=1.1)
        y -= 6
        d.line(m, y, W - m, y, S.acc, 0.8)
        for i, el in enumerate(elements[debut:debut + par_page], start=debut):
            y -= 21
            col = couleurs(el.couleur)
            d.t(m, y, f"{i + 1:02d}", S.f_h, 8.0, mix(S.acc, "#FFFFFF", 0.55))
            for k, (c, texte) in enumerate(zip(colonnes, el.cols)):
                police, corps = _corps(S, c)
                d.t(xs[k], y, d.fit(str(texte or "—"), police, corps, xs[k + 1] - xs[k] - 8), police, corps, S.ink)
            if not sans and el.taux:
                d.t(x_taux, y, el.taux, S.f_v, 8.0, col, "right")
            chip(d, W - m, y - 2, el.etat.upper(), S.f_v, 6.4, "#FFFFFF", col, align="right")
            detail = " · ".join(t for t in (el.detail, (DIMENSIONNANT + el.dim) if el.dim else "") if t)
            if detail:
                d.t(xs[0], y - 11, d.fit(detail, S.f_b, 7.4, W - m - L_ETAT - xs[0]), S.f_b, 7.4, S.mut)
            d.line(m, y - 17, W - m, y - 17, mix(S.rule, S.ink, 0.06), 0.5)
            y -= 11
        if legende:
            d.t(m, 46, legende, S.f_b, 7.4, S.mut)
    return n
