# -*- coding: utf-8 -*-
"""LA PLANCHE À FIGURES : la planche des notes du site (``styles.Encre``), plus deux éléments dans le flux de ses colonnes.

- ``("fig", svg, légende ou None[, hauteur maxi])`` : un dessin de l'écran, à la largeur de la colonne, centré, sous son
  titre ;
- ``("tab", colonnes, lignes[, note])`` : un tableau qui se POURSUIT dans la colonne, puis sur la page suivante, son en-tête
  redit, quand la place manque (celui de ``Style`` y passe d'un bloc) ;
- ``("saut",)`` : la suite commence dans la colonne suivante, s'il y en a une.

``sec["larges"]`` : des blocs posés EN TÊTE, sur toute la largeur des colonnes (un dessin long, un tableau large) ; les colonnes
commencent dessous.

(30/12/2026 : née dans la note du Générateur SAF, ``api_web/note_saf.py`` ; les notes du taux d'armature et de la maturité du
béton la prennent aussi.)"""
import io
import math
import re
import xml.etree.ElementTree as ET_
from typing import Callable, List, Optional, Sequence, Tuple

from . import riche as RI
from .fonts import string_width
from .kit import Doc, Frame, table
from .styles import Encre
from .svg import peindre_svg


def _cadre(svg: str) -> Tuple[float, float]:
    vb = [float(t) for t in ET_.fromstring(svg).get("viewBox").split()]
    return vb[2], vb[3]


def taille(svg: str, largeur: float, hmax: Optional[float]) -> Tuple[float, float]:
    """(largeur, hauteur) d'une figure posée dans une colonne de ``largeur`` : ses proportions, ``hmax`` au plus."""
    w, h = _cadre(svg)
    k = largeur / w
    if hmax and h * k > hmax:
        k = hmax / h
    return w * k, h * k


_TAILLES = re.compile(r'<text [^>]*font-size="([\d.]+)"')    # (un indice se lit avec son symbole : il ne compte pas)


def texte_mini(svg: str, largeur: float, hmax: Optional[float]) -> float:
    """Le plus petit texte de la figure une fois posée (pt)."""
    w, _h = taille(svg, largeur, hmax)
    tailles = [float(t) for t in _TAILLES.findall(svg)]
    return min(tailles) * w / _cadre(svg)[0] if tailles else 99.0


def lisible(fabrique: Callable[[float], str], largeur: float, hmax: Optional[float], mini: float) -> Tuple[str, float]:
    """Le dessin ``fabrique(facteur du texte)`` dont le plus petit texte fait ``mini`` pt au moins une fois posé — son texte est
    grossi, il garde sa géométrie —, et ce plus petit texte."""
    f = 1.0
    svg = fabrique(f)
    for _ in range(6):
        t = texte_mini(svg, largeur, hmax)
        if t >= mini - 1e-6:
            break
        f *= mini / t * 1.02
        svg = fabrique(f)
    return svg, texte_mini(svg, largeur, hmax)


def colonnes(largeur: float, *cols) -> List[tuple]:
    """Les colonnes d'un tableau : (en-tête, sa part de la ``largeur``, « left » ou « right »)."""
    total = sum(p for _t, p, _al in cols)
    return [(t, largeur * p / total, al) for t, p, al in cols]


def unites(t: str) -> str:
    """Les unités écrites dans des valeurs (« 0,18 m² × 6 », « 7 850 kg/m³ ») : droites, comme celle du résultat."""
    return t.replace(" m^{2} ", r" \u{m²} ").replace("kg/m^{3}", r"\u{kg/m³}")


def _tex(s: str) -> str:
    return unites(RI.tex(s.replace(" × ", "·").replace("·", r" \cdot ")))


def substitution(parts: Sequence[str], res: str, libelle: Optional[str] = None, suite: str = "") -> tuple:
    """Une formule telle que l'écran l'écrit — ses membres « l », « l_d + r·l_r », « 5,94 + 2·0,54 » ; son résultat « 7,02 m » ;
    ``suite`` : ce à quoi il se compare, « ≤ 33·ε = 33,00 » — en substitution de la planche."""
    nombre, _, unite = res.partition("\u00a0")
    nombre = _tex(nombre) if "_" in nombre else nombre                 # (« k_plaque × 0,3306 »)
    return ("e", libelle, [_tex(p) for p in parts], nombre + (r" \u{" + unite + "}" if unite else "")) + ((" " + _tex(suite),) if suite else ())


class PlancheAFigures(Encre):
    planche_suite = suite_pleine = True
    S_ENT = 5.6                    # pt : l'en-tête des tableaux (celui de ``kit.table``)
    TITRE_ESPACE = 0.6             # pt entre les lettres du titre d'une figure
    TITRE_MINI = 9.0               # pt : le titre d'une page n'est pas réduit plus bas
    MARGE_DESSIN = 0.0
    TITRE_AERE = 19.0              # pt au-dessus d'un titre, pour une note sans bandeau entre ses blocs (``title_gap``)
    aerations = tuple((float(g), 0.0, True) for g in range(19, 10, -1))      # de TITRE_AERE à 11 pt : une page pour trois lignes se rattrape
    serrage = 90.0
    FILET_AERE = 0.3               # pt : le filet d'un tableau sous les indices de sa ligne (``filet_tab`` ; à 1,5, il les coupait)

    def note(self, sections, doc) -> bytes:
        """La note entière ; ValueError si une planche ne tient pas : jamais une note tronquée."""
        self._airs = {}            # (``_respirer`` : une même planche fait toutes les notes d'un module, chacune prend son air)
        d = self.build(None, sections=sections, doc=doc)
        if d.warnings:
            raise ValueError("La note ne tient pas sur sa planche (" + " ; ".join(d.warnings) + ") : elle ne sort pas tronquée.")
        return d.octets()

    def hauteur_colonne(self) -> float:
        return self.page[1] - 2 * self.margin - 40.0

    def _titre_page(self, d, sec, x, y, place, suite):
        """Le titre d'une page, réduit pour laisser leur place à la pastille et aux matériaux (un nom tapé peut être long)."""
        titre = f"{sec['poutre']} — {sec['section']}" + (" (suite)" if suite else "")
        super()._titre_page(d, dict(sec, taille_titre=d.corps(titre, self.f_h, self.s_page, place, self.TITRE_MINI)), x, y, place, suite)

    def _page_planche(self, d, doc, sec, ms, suite=False):
        larges = () if suite else sec.get("larges", ())
        if not larges:
            return super()._page_planche(d, doc, sec, ms, suite)
        une, reste = dict(sec, n_cols=1), sec
        C, cadre = super()._page_planche(d, doc, une, ms)

        def suivante():
            nonlocal C, reste
            d.new_page(self.page)
            C, cadre[:] = super(PlancheAFigures, self)._page_planche(d, doc, une, ms, True)
            reste = self._de_suite(sec)
            return cadre[0]
        for v in larges:
            if not cadre[0].fits(self._besoin(cadre[0], v)):
                suivante()
            self._titre(d, cadre[0], v)
            self._items(d, cadre[0], v, ms, cadre, suivante)
        haut = cadre[0]
        self._debord(d, sec, [haut])
        n, y = reste.get("n_cols", self.n_cols), haut.y - 6.0
        w = (haut.w - self.col_gap * (n - 1)) / n
        cols = [Frame(haut.x + i * (w + self.col_gap), y, w, haut.bottom) for i in range(n)]
        for fr in cols[1:] if sec.get("verifs") and cols[0].fits(58) else ():
            d.line(fr.x - self.col_gap / 2, y - 8, fr.x - self.col_gap / 2, haut.bottom + 2, self.rule, 0.45)
        return C, cols

    # ---- la place
    def _place(self, d, fr, v, besoin, cols, suivante):
        """La place pour ``besoin`` pt : la colonne suivante, ou la page suivante (avec le rappel « (suite) »)."""
        if not fr.fits(besoin):
            if cols.index(fr) + 1 < len(cols):
                fr = cols[cols.index(fr) + 1]
                self._suite(d, fr, v)
            elif suivante is not None and not fr.fits(besoin - self.debord_admis):
                fr = suivante()
                self._suite(d, fr, v)
        return fr

    def _hauteur_texte(self, fr, v, items) -> float:
        """La hauteur de quelques éléments de texte (paragraphes, lignes) écrits dans la colonne, à blanc."""
        brouillon = Doc(io.BytesIO(), self.page)
        brouillon.new_page(self.page)
        f0 = Frame(fr.x, 1.0e6, fr.w, -1.0e9)
        super(PlancheAFigures, self)._items(brouillon, f0, dict(v, items=list(items)), self.ms(), [f0], None)
        return f0.top - f0.min_y

    def hauteur_premier(self, fr, v) -> float:
        """La hauteur du premier élément d'une vérification (pour garder son titre avec lui) : un tableau (son en-tête et
        trois lignes au moins), une figure ; des paragraphes d'abord (une introduction, une légende), puis un tableau ou une
        figure : les paragraphes ET ce premier tableau ou cette première figure (revue du 15/11/2026 : « BX1 — M(s) et
        V(s) » restait en bas de page, son diagramme sur la suivante)."""
        if not v or not v["items"]:
            return 0.0
        tete, figs = [], 0.0
        for it in v["items"]:
            if it[0] == "tab":
                return (self._hauteur_texte(fr, v, tete) if tete else 0.0) + figs + self._hauteur_tab(fr, it[1], it[2][:3])
            if it[0] == "fig" and it[2] is None and any(x[0] in ("fig", "tab") for x in v["items"][v["items"].index(it) + 1:]):
                figs += self._hauteur_fig(fr, it)            # (une figure sans légende — la légende des diagrammes — : on va au-delà)
                continue
            if it[0] == "fig":
                return (self._hauteur_texte(fr, v, tete) if tete else 0.0) + figs + self._hauteur_fig(fr, it)
            tete.append(it)
        return 24.0

    def _besoin(self, fr, v) -> float:
        """Un titre ne reste jamais seul en bas d'une colonne : il lui faut son premier élément — tous, s'ils tiennent dans la part
        de colonne que ``v["entier"]`` demande (0,5 : une demi-colonne ; 1 : une colonne)."""
        titre, part, h = self.title_gap + self.s_tit, v.get("entier", 0) * self.hauteur_colonne(), math.inf
        if part:
            h = self._hauteur_texte(fr, v, [it for it in v["items"] if it[0] not in ("saut", "fig")])
            h += sum(self._hauteur_fig(fr, it) for it in v["items"] if it[0] == "fig")
        if titre + h > part:
            h = self.hauteur_premier(fr, v)
        return min(max(58.0, titre + h), self.hauteur_colonne())

    def _hauteur_tab(self, fr, cols_, lignes, note=None) -> float:
        brouillon = Doc(io.BytesIO(), self.page)
        brouillon.new_page(self.page)
        f0 = Frame(fr.x, 1.0e6, fr.w, -1.0e9)
        table(brouillon, f0, cols_, lignes, self, self.s_tab, self.lead_tab, s_ent=self.S_ENT, ms=self._ms_col, note=note)
        return 8.0 + f0.top - f0.min_y

    def _hauteur_fig(self, fr, it) -> float:
        _w, h = taille(it[1], fr.w, it[3] if len(it) > 3 else None)
        return h + (self.s_lab * 1.6 if it[2] else 0.0) + 6.0

    # ---- les éléments
    def _items(self, d, fr, v, ms, cols, suivante=None):
        paquet: List[tuple] = []

        def vider(fr_):
            if paquet:
                fr_ = super(PlancheAFigures, self)._items(d, fr_, dict(v, items=list(paquet)), ms, cols, suivante)
                paquet.clear()
            return fr_
        for it in v["items"]:
            if it[0] == "fig":
                fr = vider(fr)
                fr = self._figure(d, fr, v, it, cols, suivante)
            elif it[0] == "tab":
                fr = vider(fr)
                fr = self._tableau(d, fr, v, it, cols, suivante)
            elif it[0] == "saut":
                fr = vider(fr)
                if cols.index(fr) + 1 < len(cols):
                    fr = cols[cols.index(fr) + 1]
            else:
                paquet.append(it)
        return vider(fr)

    def _titre_figure(self, d, x, y, leg):
        """Le titre d'une figure, ses lettres espacées ; un symbole à indice (« $m_{Rd}$ ») s'y compose comme dans le texte
        (lot DH, étape 5, S3 point 5 : « mRd » s'y écrivait à plat au-dessus de « m_Rd » composé)."""
        ms = self._ms_col(self.acc)
        for compose, t in RI.segments(leg):
            if compose:
                RI.texte(d, x, y, f"${t}$", self.f_v, self.s_lab, self.acc, ms)
                x += RI.largeur(f"${t}$", self.f_v, self.s_lab, ms) + self.TITRE_ESPACE
            else:
                d.t(x, y, t, self.f_v, self.s_lab, self.acc, track=self.TITRE_ESPACE)
                x += string_width(t, self.f_v, self.s_lab) + self.TITRE_ESPACE * len(t)

    def _figure(self, d, fr, v, it, cols, suivante):
        """Une figure (« fig », svg, légende ou None[, hauteur maxi]) à la largeur de la colonne, centrée."""
        svg, leg = it[1], it[2]
        fr = self._place(d, fr, v, self._hauteur_fig(fr, it), cols, suivante)
        w, h = taille(svg, fr.w, it[3] if len(it) > 3 else None)
        fr.down(4.0)
        if leg:
            fr.down(self.s_lab * 1.1)
            self._titre_figure(d, fr.x, fr.y, leg)
            fr.down(self.s_lab * 0.5)
        fr.down(h)
        peindre_svg(d.c, svg, fr.x + (fr.w - w) / 2, fr.y, w, h, marge=self.MARGE_DESSIN, riche=True)
        fr.down(2.0)
        return fr

    def _a_la_colonne(self, fr, cols_):
        """Les colonnes d'un tableau composé pour une colonne de calcul, à la largeur de celle où il se pose : plus large sur une page de
        suite sans panneau (``suite_pleine``)."""
        une = self.largeur_colonne()
        k = fr.w / une if fr.w > une + 0.5 and abs(sum(w for _t, w, _al in cols_) - une) < 0.5 else 1.0
        return [(t, w * k, al) for t, w, al in cols_]

    def _tableau(self, d, fr, v, it, cols, suivante):
        """Un tableau ; trop long pour la place qui reste, il se poursuit dans la colonne suivante, son en-tête redit."""
        lignes = list(it[2])
        note = it[3] if len(it) > 3 else None
        while True:
            cols_ = self._a_la_colonne(fr, it[1])
            h_tout = self._hauteur_tab(fr, cols_, lignes, note)
            if fr.fits(h_tout) or self._hauteur_tab(fr, cols_, lignes[:1]) > self.hauteur_colonne():
                fr.down(8.0)
                table(d, fr, cols_, lignes, self, self.s_tab, self.lead_tab, s_ent=self.S_ENT, ms=self._ms_col, note=note)
                return fr
            # combien de lignes tiennent ici (trois au moins, sinon la colonne suivante)
            n = 0
            for k in range(1, len(lignes)):
                if fr.fits(self._hauteur_tab(fr, cols_, lignes[:k])):
                    n = k
                else:
                    break
            if n >= 3:
                fr.down(8.0)
                table(d, fr, cols_, lignes[:n], self, self.s_tab, self.lead_tab, s_ent=self.S_ENT, ms=self._ms_col)
                lignes = lignes[n:]
            fr = self._place(d, fr, v, 1.0e9, cols, suivante) if not fr.fits(1.0e9) else fr
