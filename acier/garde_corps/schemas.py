# -*- coding: utf-8 -*-
"""Les SCHÉMAS du garde-corps, en DESSIN TECHNIQUE, sur le kit de dessin des assemblages
(feuille de cotation, primitives, hachures, lignes de rupture, rendu SVG —
``acier.assemblages….schemas``) et les briques des schémas de soudure (flèches d'effort,
étiquettes à halo, ⊙, repère de coupe, étendue réelle du corps). Le même peintre vectoriel
sert la note (``rapport.peindre``).

Six vues (``vues(res)`` : [(clé, titre, Dessin)]), scènes en mm À L'ÉCHELLE, y vers le bas :

- ÉLÉVATION (développée pour un L ou un U) : la dalle hachurée, les montants à leurs entraxes
  réels, la main courante, la lisse basse, le remplissage du type (barreaux à leur entraxe,
  centrés dans chaque travée ; lisses ; panneaux), les platines et leurs chevilles, les murs
  d'extrémité, les charges nommées (q_h ⊙, q_v ↓, Q_r ⊙), le montant gouvernant ◉ avec son
  taux, la chaîne des entraxes, H, h_bas, e_b, le repère de la coupe A-A ;
- COUPE A-A : le garde-corps vu de bout dans une travée — la dalle, la platine et ses deux
  rangées de chevilles, le montant vu de côté, la main courante et la lisse basse coupées
  (sections du catalogue hachurées), les charges q_h, q_v, Q_r, les cotes H, h_bas, b_p, e_x ;
  au mur : le mur, la platine, la console, la main courante, e ;
- PLAN : la ligne en plan (droit, L, U), la main courante, les montants orientés, les charges
  perpendiculaires à chaque tronçon, les longueurs, le repère A-A ;
- PLATINE (en plan) : la platine, la section du montant à l'échelle, la bande du cordon, les
  trous des chevilles avec leurs axes, e_x, e_y, b_p, l_p, les distances aux bords ;
- PIED (coupe sur la fixation, à grande échelle) : montant coupé, cordons a·√2, platine,
  chevilles dans le support, bras de levier m et z, efforts M, V, N du cas gouvernant ;
- SECTION de l'élément principal, axes y-y et z-z, direction de la charge.

Pour la main courante murale, les mêmes vues avec la console à la place du montant. Pour la
PLATINE LATÉRALE (nez de dalle) : l'élévation montre le montant qui descend le long de la dalle
jusqu'à sa platine, la coupe A-A la platine contre le nez de dalle et ses chevilles horizontales,
la vue de face de la platine (montant, cordons longitudinaux, trous, e_x, e_y, z, m) et la COUPE
HORIZONTALE sur la fixation (dalle, platine, section du montant, cordons coupés, chevilles).
Un garde-corps SANS MONTANT (main courante portante entre deux murs) a son élévation, sa coupe et
son plan sans montant ni fixation. Un garde-corps RAMPANT (escalier) : l'élévation est inclinée
de la pente, montants verticaux, entraxes mesurés suivant la pente.
Rien n'est recalculé : tout vient de ``etat.verifier``. Pureté : aucun Streamlit.
"""
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from acier import ecriture as EC
from acier.assemblages.poutre_poutre.doubles_cornieres.schemas import (   # kit partagé
    Dessin, Feuille, Options, PALETTE, _circle, _group, _hachures, _path, _poly, _rect, _rect_pts, _rect_rompu, _text, vers_svg)
from acier.formats import F
from acier.profiles.designation import ecrite         # (lot DH, étape 4, P9 — K4.7) les désignations écrites
from acier.soudures import affichage as AF
from acier.soudures.schemas import (_arc_moment, _bb, _bloc_efforts, _etendre, _fleche, _fs, _label, _nom, _normal,   # briques partagées
                                    _trait_coupe, _tw)
from acier import etiquettes as ETQ                   # (lot DH, étape 5, E2) les étiquettes rangées ensemble
from rdm import placement as PL
from rdm.placement import LARGEUR_PRUDENTE, largeur_prudente      # la mesure des dessins que l'écran et la note partagent

from . import bibliotheque as BI
from . import charges as CH

S2 = math.sqrt(2.0)
MIN_VIS = 0.22          # largeur visuelle minimale d'une pièce mince (fraction de la police) : un plat de 8 mm reste lisible
EP_DALLE = 180.0        # épaisseur dessinée de la dalle (mm) ; elle continue en dessous (ligne de rupture)
D_COUPE = 200.0         # distance (mm) du montant gouvernant au plan de la coupe A-A


def options_schemas(lvl: int = 2) -> Options:
    return Options(lvl=lvl, interactive=False, cartouche=False, realiste=True)


# ====================================================================== la vue de la NOTE (lot DH, étape 5, E2)
# (réponse du propriétaire du 19/12/2026 : « textes lisibles à l'impression, placés sans chevauchement ») LES MÊMES SCÈNES
# que l'écran, imprimées : la note donne à chaque vue son ``Papier`` — la taille FINALE de ses textes, connue avant de les
# poser — et la vue s'y range : ses textes à cette taille, ses symboles (flèches, ⊙, repères) à ``PART_SYMBOLE`` de celle-ci,
# ses rangées de cotes serrées à la hauteur réelle d'une ligne, sa boîte tenue contre ce qu'elle montre, puis toutes ses
# étiquettes rangées ensemble (``acier/etiquettes.py``). Les lignes de texte que la page écrit déjà (les valeurs des charges et
# la règle des cas : le tableau CHARGES) ne se répètent pas dans les vues ; le titre d'une vue et les efforts d'une coupe se
# replient au-dessus et au-dessous d'elle, à sa largeur. Un écran étroit compose ses vues de la même façon, mais il n'a pas ce
# tableau : ``Papier(…, page=False)`` les écrit sous la vue. Sans ``Papier`` : la vue de l'écran large, avec ses rangées à elle.
PART_SYMBOLE = 0.72


@dataclass(frozen=True)
class Papier:
    """La feuille où une vue s'imprime : ``t``, la taille de ses textes (unités du dessin) ; ``pt``, les points imprimés
    d'une unité ; ``largeur(texte, taille, gras)``, la mesure de la police de la note ; ``fini`` : l'essai retenu (les
    étiquettes ne se rangent qu'une fois l'échelle trouvée) ; ``titre`` : où va le titre de la vue, « dessus » (replié à sa
    largeur) ou « gauche » (une vue que sa hauteur limite, dans une zone large) ; ``page`` : la page autour de la vue écrit
    déjà les valeurs des charges, la règle des cas et l'angle des tronçons (la note) — fausse, la vue les écrit elle-même."""
    t: float
    pt: float
    largeur: Callable[[str, float, bool], float]
    fini: bool = True
    titre: str = "dessus"
    page: bool = True


def _symboles(papier: Optional[Papier], fs: float) -> float:
    """La taille des symboles d'une vue : celle de l'écran, ou une part de la taille des textes de la note."""
    return fs if papier is None else min(fs, PART_SYMBOLE * papier.t)


# ====================================================================== briques
def _hach(cls, pts, pas=None):
    return _path(cls, _hachures(pts, pas) if pas else _hachures(pts))


def _repere_coupe(s, p, q, fs, papier: Optional[Papier] = None):
    """Le repère de la coupe A-A, de ``p`` à ``q``. Dans la note, sa lettre À CÔTÉ du trait fort de chaque bout, pas au-delà :
    une ligne de hauteur rendue au dessin à chaque bout."""
    if papier is None:
        return _trait_coupe(s, p, q, fs, "A")
    (x0, y0), (x1, y1) = p, q
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    s.append(_path(["ax"], [[p, q]]))
    for (x, y), sg in ((p, -1), (q, +1)):
        a, b = (x + sg * ux * 0.1 * fs, y + sg * uy * 0.1 * fs), (x + sg * ux * 1.2 * fs, y + sg * uy * 1.2 * fs)
        s.append(_path(["fl2"], [[a, b]]))
        xm, ym = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        s.append(_text(["tx"], xm + 0.35 * fs, ym + 0.33 * papier.t, "A", papier.t, "start") if abs(uy) > abs(ux) else
                 _text(["tx"], xm, ym - 0.35 * fs, "A", papier.t))


def _hachures_anneaux(rings, pas: float):
    """Hachures à 45° de la MATIÈRE entre plusieurs contours (règle pair-impair sur tous les
    anneaux) : la paroi d'un tube, et non son trou."""
    polys = [[(float(p[0]), float(p[1])) for p in r] for r in rings]
    cs = [x - y for poly in polys for x, y in poly]
    c0, c1 = min(cs), max(cs)
    d = pas * math.sqrt(2)
    lignes = []
    c = c0 + d / 2
    while c < c1:
        inter = []
        for poly in polys:
            n = len(poly)
            for i in range(n):
                (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
                f1 = x1 - y1 - c
                f2 = x2 - y2 - c
                if (f1 < 0) != (f2 < 0):
                    t = f1 / (f1 - f2)
                    inter.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        inter.sort(key=lambda p: p[0] + p[1])
        for j in range(0, len(inter) - 1, 2):
            a, b = inter[j], inter[j + 1]
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1e-6:
                lignes.append([a, b])
        c += d
    return lignes


def _pas(x0: float, x1: float, pas: float) -> List[float]:
    out = []
    x = x0
    n = 0
    while x <= x1 + 1e-9 and n < 2000:
        out.append(x)
        x += pas
        n += 1
    return out


# (lot DH, étape 4, P9 — K4.4/K5.3b et reliquat 30, décision du bureau du 19/12/2026) LES NOMBRES DES DESSINS. Une COTE est une
# saisie (H, h_bas, e_b, b_p, e_x, t_p, a…), ou ce qui s'en déduit exactement (une longueur de tronçon, une pince) : elle
# s'écrit telle que tapée (« e_b 110,125 », « a 4,125 » ; avant, le kit l'arrondissait au dixième : « 110,1 », « 4,1 » à côté
# de « a 4,125 » de la vue des soudures) ; une valeur CALCULÉE (un bras m, z ; une division qui ne tombe pas sur le
# millième) garde l'écriture des moteurs (``f0``). Le kit partagé reçoit le texte déjà écrit (``Feuille.valeur``, T3 c) :
# ``_Feuille`` le lui passe pour chaque cote qui n'est pas calculée. Une CHARGE saisie s'écrit telle que tapée, deux
# décimales au moins (« q_h = 0,50 kN/m », « 0,905 ») ; un EFFORT calculé par l'écrivain de la vue des soudures
# (``affichage.effort`` : « V = 0,675 kN », comme sa vue sur la même page).
def _cote(v: float) -> str:
    """Une cote : telle que tapée sur le millième de mm (une saisie, une somme ou une moitié de saisies), sinon au dixième
    (l'écriture de ``f0``) — par UN écrivain, ``AF.saisie`` : les milliers s'écrivent pareil dans les deux cas."""
    v = round(float(v), 6)                     # (le bruit d'une somme de positions : 900,125 reste 900,125)
    return AF.saisie(v) if AF.est_saisie(v) else AF.saisie(v, 1)


def _charge(x: float) -> str:
    """Une charge SAISIE (q_h, q_v, Q, Q_r, q_r, P) telle que tapée, deux décimales au moins : « 0,50 », « 0,905 »."""
    return EC.saisie(float(x), 2)


# (lot DH, étape 4, P9 — K1.5, décision du bureau du 19/12/2026) LES TEXTES DES VUES EN PLAN ET EN SECTION se posent sur une
# place LIBRE, par la règle commune (``rdm/placement.py``, importée telle quelle), à leur taille IMPRIMÉE.
# - ``T_MIN_KIT`` : la plus petite taille qu'imprime le peintre des notes du kit (``rapport._peindre_prim`` :
#   max(3,0 ; corps × échelle)) — COPIE NOMMÉE, tests/test_garde_corps_schemas.py les lie ;
# - ``largeur_prudente`` (``rdm/placement.py``) : la largeur qu'un texte prend AU PLUS, que la règle attend de l'appelant.
T_MIN_KIT = 3.0


def _placeur(t: float, papier: Optional[Papier] = None) -> "PL.Placeur":
    """La règle de place libre d'une vue dont les textes ont la taille ``t`` (unités du dessin). À l'écran, ``pt`` en déduit
    l'écart « l'un sur l'autre » (0,5 pt imprimé) en le supposant imprimé à ``T_MIN_KIT`` — le plus petit, donc l'écart le
    plus grand ; dans la note, la mesure et l'échelle sont celles de la page."""
    return PL.Placeur(largeur_prudente, T_MIN_KIT / t) if papier is None else PL.Placeur(papier.largeur, papier.pt)


def _boites(p: Dict, t: float, largeur=largeur_prudente, ox: float = 0.0, oy: float = 0.0) -> List[Tuple["PL.Boite", float, str]]:
    """Les places que prend une primitive : un trait, une pièce, un fond (taille 0) ; un texte, sa boîte à sa taille
    IMPRIMÉE (``t`` au moins) ; un groupe transformé (une étiquette à halo), son fond et son texte."""
    k = p["t"]
    if k == "text":
        if not str(p.get("txt") or "").strip():
            return []
        x = ox + (p["x"] if p.get("x") is not None else 0.0)
        y = oy + (p["y"] if p.get("y") is not None else 0.0)
        taille = max(float(p["size"]), t)
        ancre = p.get("anchor") if p.get("anchor") in PL.ANCRES and p.get("x") is not None else "middle"
        return [(PL.boite(x, y, p["txt"], taille, ancre, largeur, True), taille, p["txt"])]
    if k == "g":
        if "x" in p and p.get("x") is not None:
            ox, oy = ox + p["x"], oy + p["y"]
        return [b for e in p["enfants"] for b in _boites(e, t, largeur, ox, oy)]
    if k == "rect":
        return [(PL.Boite(ox + p["x"], oy + p["y"], ox + p["x"] + p["w"], oy + p["y"] + p["h"]), 0.0, "")]
    if k == "circle":
        return [(PL.Boite(ox + p["cx"] - p["r"], oy + p["cy"] - p["r"], ox + p["cx"] + p["r"], oy + p["cy"] + p["r"]), 0.0, "")]
    lignes = [p["pts"]] if k == "poly" else p.get("lignes", [])
    out = []
    for l in lignes:
        if l:
            xs, ys = [q[0] for q in l], [q[1] for q in l]
            out.append((PL.Boite(ox + min(xs), oy + min(ys), ox + max(xs), oy + max(ys)), 0.0, ""))
    return out


def _occuper(P: "PL.Placeur", prims: List[Dict], t: float) -> None:
    """Tout ce que la vue a déjà peint compte pour les textes qui se posent ensuite."""
    for p in prims:
        for b, taille, texte in _boites(p, t, P.largeur):
            P.occuper(b, taille, texte)


def _etendre_boites(bb: Dict, boites, marge: float) -> Dict:
    """La boîte de vue élargie aux textes posés (leur boîte à la taille imprimée, plus ``marge``)."""
    bb = dict(bb)
    for b in boites:
        bb["x1"], bb["y1"] = min(bb["x1"], b.x0 - marge), min(bb["y1"], b.y0 - marge)
        bb["x2"], bb["y2"] = max(bb["x2"], b.x1 + marge), max(bb["y2"], b.y1 + marge)
    return bb


class _Feuille(Feuille):
    """La feuille de cotation du kit, chaque cote non CALCULÉE (``calc``) et chaque étiquette écrites par ``_cote``.

    ``papier`` (la note ; lot DH, étape 5, E2) : ses rangées s'espacent à la hauteur réelle d'une ligne de texte, ses largeurs
    se mesurent dans la police de la note, et ``finir`` serre la vue contre ce qu'elle montre et range ses étiquettes ; le
    titre et les efforts d'une vue (``titrer``, ``efforts``) se posent alors au-dessus et au-dessous d'elle, repliés."""

    def __init__(self, bb, fs, opt, papier: Optional[Papier] = None):
        super().__init__(bb, fs, opt)
        self.papier = papier
        self.page = papier is not None and papier.page
        self.titre: List[str] = []
        self.valeurs: List[str] = []
        self.regles: List[str] = []
        if papier is not None:
            T = papier.t
            self.gap = 1.5 * T
            self.o = {"T": bb["y1"] - 0.6 * T, "B": bb["y2"] + 1.35 * T, "L": bb["x1"] - 0.6 * T, "R": bb["x2"] + 1.35 * T}

    def tw(self, t):
        return super().tw(t) if self.papier is None else self.papier.largeur(str(t), self.papier.t, True)

    def label(self, x, y, rot, txt, d):
        # (la note : la valeur un peu plus loin de sa ligne, que l'indice d'un symbole — « b_p » — ne la touche pas)
        e = 0.0 if self.papier is None else 0.12 * self.papier.t
        return super().label(x - (e if rot else 0.0), y - (0.0 if rot else e), rot, txt, d)

    def dim(self, d):
        if not d.get("calc") and d.get("ecrit") is None:
            d = dict(d, ecrit=_cote(d["val"]))
        return super().dim(d)

    def tag(self, x, y, d):
        if not d["val"]:                                     # une soudure sans cote (la pleine pénétration vaut la pièce) : pas d'étiquette
            return None
        if d.get("ecrit") is None:
            d = dict(d, ecrit=_cote(d["val"]))
        return super().tag(x, y, d)

    def nommer(self, side, c, txt, cls=None):
        """Un texte dans une rangée libre du côté ``side`` (``_nom``, à la taille de la note)."""
        if self.papier is None:
            return _nom(self, side, c, txt, cls)
        T, w = self.papier.t, self.tw(txt)
        y = self.pos(side, self.slot(side, c - w / 2, c + w / 2)) + (0.1 if side == "B" else -0.1) * T
        if cls == "fzl":
            self.g.append(_group(["fzl"], [_rect(["hit"], -w / 2, -T, w, T), _text([], None, None, txt, T)], x=c, y=y, rot=0))
        else:
            self.g.append(_text([cls or "tx"], c, y, txt, T))

    def titrer(self, side, c, *textes):
        """Le titre de la vue : dans une rangée à l'écran, au-dessus d'elle et replié à sa largeur dans la note."""
        if self.papier is None:
            _nom(self, side, c, " · ".join(textes))
        else:
            self.titre += textes

    def efforts(self, textes, c, par_ligne: int = 0, side: str = "B"):
        """Les efforts d'une vue : sur des rangées à l'écran (une seule, ou des lignes de ``par_ligne`` textes), sous la vue et
        repliés à sa largeur dans la note."""
        if self.papier is None:
            _bloc_efforts(self, list(textes), c, side, par_ligne or max(1, len(textes)))
        else:
            self.valeurs += textes

    def regle(self, texte: str, c):
        """La règle des cas de charge : une rangée grise à l'écran ; sous la vue et ses efforts, repliée aux espaces, sur un
        papier dont la page ne la dit pas."""
        if self.papier is None:
            _nom(self, "B", c, texte, cls="tx2")
        else:
            self.regles.append(texte)

    def finir(self, s: List[Dict], aria: str) -> Dessin:
        """La vue finie : celle du kit à l'écran ; dans la note, les tailles finales d'abord, la boîte serrée contre les
        formes et les textes, les étiquettes rangées ensemble, le titre au-dessus, les efforts au-dessous."""
        P = self.papier
        if P is None:
            return self.finish(s, [], aria)
        T = P.t
        d = ETQ.serrer(Dessin(viewbox=(0, 0, 1, 1), corps=s, cotes=self.g, cartouche=[], aria=aria, fs=T), P.largeur, T)
        if P.fini:
            d = ETQ.ranger(d, P.largeur, P.pt, efforts=True)
        if self.valeurs:
            d = ETQ.legender(d, self.valeurs, P.largeur, T, "fzl")
        for texte in self.regles:
            d = ETQ.legender(d, ETQ.replier(texte, P.largeur, T, d.viewbox[2]), P.largeur, T)
        if P.titre == "gauche":
            return ETQ.intituler(d, self.titre, P.largeur, T)
        return ETQ.legender(d, self.titre, P.largeur, T, "tx", dessus=True)


def _kn(v_N: float) -> str:
    return AF.effort(abs(v_N) / 1e3, 2) + " kN"


def _dim_sec(sec: Optional[Dict]) -> Tuple[float, float]:
    """(h, b) d'une section : h dans le sens de la charge horizontale, b dans le plan du
    garde-corps (un rond : d, d) ; (0, 0) sans section."""
    sec = sec or {}
    return float(sec.get("h") or sec.get("d") or 0.0), float(sec.get("b") or sec.get("d") or 0.0)


def _intervalles(S, vals: List[float]) -> List[Tuple[float, float, str]]:
    """Les intervalles d'une chaîne et leur valeur écrite. Dans la note, des intervalles ÉGAUX qui se suivent et trop courts
    pour leur valeur n'en portent qu'une, « 22 × 900 », au milieu d'eux tous : l'usage du dessin technique, plutôt que
    vingt-deux nombres qui se touchent."""
    pas = [(v0, v1, _cote(v1 - v0)) for v0, v1 in zip(vals[:-1], vals[1:])]
    if S.papier is None:
        return pas
    out: List[Tuple[float, float, str]] = []
    i = 0
    while i < len(pas):
        j = i
        while j + 1 < len(pas) and pas[j + 1][2] == pas[i][2]:
            j += 1
        serre = pas[i][1] - pas[i][0] < S.tw(pas[i][2]) + 0.3 * S.papier.t
        if j > i and serre:
            out.append((pas[i][0], pas[j][1], f"{j - i + 1} × {pas[i][2]}"))
        else:
            out += pas[i:j + 1]
        i = j + 1
    return out


def _chaine(S, side: str, vals: List[float], o: float, lvl: int = 1):
    """Une CHAÎNE de cotes sur une seule rangée du côté ``side`` (T, B, L ou R) : lignes
    d'attache à chaque position, une ligne de cote continue, un repère à chaque position et la
    valeur de chaque intervalle centrée dedans (déportée hors de la rangée s'il est trop court)."""
    vals = sorted(float(v) for v in vals)
    if len(vals) < 2 or lvl > S.opt.lvl:
        return
    fs = S.fs
    t = 0.34 * fs
    H = side in ("T", "B")
    r = S.slot(side, vals[0], vals[-1])
    p = S.pos(side, r)
    e = p + (-0.45 if side in ("T", "L") else 0.45) * fs
    if H:
        S.ex["x1"] = min(S.ex["x1"], vals[0]); S.ex["x2"] = max(S.ex["x2"], vals[-1])
        ext = _path(["ext"], [[(v, o), (v, e)] for v in vals], hint="V")
        dln = _path(["dln"], [[(vals[0], p), (vals[-1], p)]] + [[(v - t, p + t), (v + t, p - t)] for v in vals], hint="H")
    else:
        S.ex["y1"] = min(S.ex["y1"], vals[0]); S.ex["y2"] = max(S.ex["y2"], vals[-1])
        ext = _path(["ext"], [[(o, v), (e, v)] for v in vals], hint="H")
        dln = _path(["dln"], [[(p, vals[0]), (p, vals[-1])]] + [[(p - t, v + t), (p + t, v - t)] for v in vals], hint="V")
    labs = []
    for v0, v1, txt in _intervalles(S, vals):
        court = v1 - v0 < S.tw(txt) + (0.9 * fs if S.papier is None else 0.3 * S.papier.t)
        c = (v0 + v1) / 2
        d = dict(id=f"ch{len(labs)}", sym="", lvl=lvl)
        if H:
            y = (p - 1.5 * fs if side == "T" else p + 1.3 * fs) if court else p - 0.42 * fs
            labs.append(S.label(c, y, False, txt, d))
        else:
            x = (p - 1.5 * fs if side == "L" else p + 1.3 * fs) if court else p - 0.42 * fs
            labs.append(S.label(x, c, True, txt, d))
    S.g.append(_group(["dm"], [ext, dln] + labs))


def _decale(pts: List[Tuple[float, float]], z: float) -> List[Tuple[float, float]]:
    """Le contour décalé de ``z`` vers l'EXTÉRIEUR (deux points par arête : le coin est coupé,
    pas arrondi — invisible sur un contour à congés)."""
    n = len(pts)
    aire = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) / 2
    sg = 1.0 if aire > 0 else -1.0
    out = []
    for i in range(n):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % n]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1e-9:
            continue
        nx, ny = (y2 - y1) / L * sg, -(x2 - x1) / L * sg
        out += [(x1 + nx * z, y1 + ny * z), (x2 + nx * z, y2 + ny * z)]
    return out


def _coupe_section(s, sec: Dict, cx: float, cy: float, pas: float, h_vertical: bool = True, cls: str = "pp"):
    """La section d'une pièce COUPÉE, à l'échelle, centrée en (cx, cy) : contour du catalogue,
    trou d'un creux (blanc), hachures de la matière seule. ``h_vertical`` : h vertical sur le
    dessin (main courante, lisse) ; sinon h horizontal."""
    polys = []
    for r in BI.contours(sec):
        pts = []
        for p in r:
            x, y = float(p[0]), float(p[1])            # x selon b, y selon h, y vers le haut
            pts.append((cx + x, cy - y) if h_vertical else (cx + y, cy + x))
        polys.append(pts)
    s.append(_poly([cls], polys[0]))
    for inn in polys[1:]:
        s.append(_poly(["bo"], inn))
    s.append(_path(["ht"], _hachures_anneaux(polys, pas)))
    return polys


def _dalle(s, x1: float, x2: float, y: float, fs: float, ep: float = EP_DALLE, bords=("L", "R", "B")):
    """La dalle (ou le support) coupée : béton hachuré, rompu sur les bords ``bords`` (elle continue)."""
    pts = _rect_rompu(x1, y, x2 - x1, ep, set(bords), 0.5 * fs)
    s.append(_poly(["be"], pts)); s.append(_hach(["ht"], pts, 0.6 * fs))
    return pts


def _cheville(s, x: float, y_sol: float, d: float, prof: float, y_ecrou: float):
    """Une cheville vue de côté, verticale : la tige cachée dans le support (traits
    interrompus), l'écrou posé sur la platine."""
    s.append(_path(["hd"], [[(x - d / 2, y_sol), (x - d / 2, y_sol + prof)], [(x + d / 2, y_sol), (x + d / 2, y_sol + prof)],
                            [(x - d / 2, y_sol + prof), (x + d / 2, y_sol + prof)]]))
    s.append(_rect(["bo"], x - 0.8 * d, y_ecrou - 0.8 * d, 1.6 * d, 0.8 * d))


def _cheville_h(s, x_face: float, y: float, d: float, prof: float, tp: float):
    """Une cheville horizontale dans un mur (face en ``x_face``, mur à x < x_face) : tige cachée, écrou dehors."""
    s.append(_path(["hd"], [[(x_face, y - d / 2), (x_face - prof, y - d / 2)], [(x_face, y + d / 2), (x_face - prof, y + d / 2)],
                            [(x_face - prof, y - d / 2), (x_face - prof, y + d / 2)]]))
    s.append(_rect(["bo"], x_face + tp, y - 0.8 * d, 0.8 * d, 1.6 * d))


def _cordons(s, x0: float, y0: float, z: float, sens_x: int, sens_y: int, hach: float):
    """Un cordon d'angle coupé : triangle a·√2 au coin (x0, y0), ouvert vers ``sens_x``
    (le long de la platine) et ``sens_y`` (le long de la pièce)."""
    tri = [(x0, y0), (x0 + sens_x * z, y0), (x0, y0 + sens_y * z)]
    s.append(_poly(["wb"], tri)); s.append(_hach(["ht", "htw"], tri, hach))


LISERE = 2.0            # le métal d'une pénétration, au pied de la paroi (mm) : sa hauteur ne se saisit pas, elle ne se cote pas


def _soudure(s, soud: Dict, ep: float, x0: float, y0: float, sens_x: int, sens_y: int, hach: float, au_mur: bool = False):
    """La soudure CHOISIE (``params["jonction"]``) au pied d'une paroi coupée, sa face en (x0, y0). Un cordon d'angle : son triangle, hors
    de la pièce (``_cordons``). Une pénétration : le métal est DANS la pièce, de sa face à p, ou sur toute l'épaisseur ``ep`` (pleine) — un
    liseré, et le triangle de son seul renfort a_r. ``au_mur`` : la platine court le long de y. (Relecture du 24/12/2026 : ces dessins
    montraient deux cordons d'angle, et « s 36 » pour la pleine pénétration d'un plat de 60, quelle que soit la soudure.)"""
    jon = soud.get("jonction", "angle")
    if jon == "angle":
        return _cordons(s, x0, y0, float(soud.get("a") or 4.0) * S2, sens_x, sens_y, hach)
    p = ep if jon == "pleine" else min(ep, float(soud.get("p") or 3.0))
    dx, dy = (LISERE * sens_x, -p * sens_y) if au_mur else (-p * sens_x, LISERE * sens_y)
    s.append(_poly(["wb"], [(x0, y0), (x0 + dx, y0), (x0 + dx, y0 + dy), (x0, y0 + dy)]))
    if jon == "partielle" and float(soud.get("renfort") or 0.0) > 0:
        _cordons(s, x0, y0, float(soud["renfort"]) * S2, sens_x, sens_y, hach)


def _gorge_dessinee(soud: Dict) -> Tuple[float, float]:
    """(a, s) de la soudure CHOISIE, pour ses étiquettes : la gorge d'un cordon d'angle, ou p + a_r d'une pénétration partielle ; 0 pour
    ce qu'elle n'est pas (la pleine pénétration n'a ni l'une ni l'autre)."""
    jon = soud.get("jonction", "angle")
    return (float(soud.get("a") or 4.0) if jon == "angle" else 0.0,
            float(soud.get("p") or 3.0) + float(soud.get("renfort") or 0.0) if jon == "partielle" else 0.0)


def _gouvernant_nom(res: Dict) -> Optional[str]:
    return ((res.get("montant") or res.get("console")) or {}).get("nom")


def _montant_gouvernant(res: Dict) -> Optional[Dict]:
    """Le montant (ou la console) gouvernant ; None sans montant (main courante entre deux murs)."""
    ms = res["geometrie"].get("montants") or []
    if not ms:
        return None
    nom = (_gouvernant_nom(res) or "").replace("C", "M")
    return next((m for m in ms if m["nom"] == nom), ms[0])


def _x_coupe(res: Dict) -> float:
    """L'abscisse développée du plan de la coupe A-A : dans la travée à côté du montant gouvernant
    (sans montant : au tiers de la portée)."""
    m = _montant_gouvernant(res)
    if m is None:
        return 0.33 * float(res["geometrie"].get("L_total") or 1000.0)
    if m["s_d"] > 0:
        return m["x"] + min(D_COUPE, 0.3 * m["s_d"])
    return m["x"] - min(D_COUPE, 0.3 * m["s_g"])


def _incliner(prims: List[Dict], alpha_deg: float) -> List[Dict]:
    """Le garde-corps RAMPANT : la scène droite (x le long de la main courante) est inclinée de la
    pente — (x, y) → (x·cos α, y − x·sin α) : les montants restent verticaux, la main courante, la
    lisse basse et la dalle suivent la pente, les longueurs le long de la main courante sont gardées.
    Les rectangles deviennent des polygones."""
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))

    def T(pt):
        x, y = float(pt[0]), float(pt[1])
        return (x * ca, y - x * sa)
    out = []
    for p in prims:
        t = p["t"]
        if t == "rect":
            q = dict(p); q["t"] = "poly"; q["pts"] = [T(pt) for pt in _rect_pts(p["x"], p["y"], p["w"], p["h"])]
            for k in ("x", "y", "w", "h"):
                q.pop(k, None)
            out.append(q)
        elif t == "poly":
            out.append({**p, "pts": [T(pt) for pt in p["pts"]]})
        elif t == "path":
            out.append({**p, "lignes": [[T(pt) for pt in l] for l in p["lignes"]]})
        elif t == "circle":
            x, y = T((p["cx"], p["cy"]))
            out.append({**p, "cx": x, "cy": y})
        elif t == "text" and p.get("x") is not None:
            x, y = T((p["x"], p["y"]))
            out.append({**p, "x": x, "y": y})
        elif t == "g" and "x" in p:
            x, y = T((p["x"], p["y"]))
            out.append({**p, "x": x, "y": y})
        else:
            out.append(p)
    return out


def _chaine_prims(s, xs: List[float], y: float, fs: float):
    """Une chaîne de cotes posée dans le CORPS (pour être inclinée avec lui) : ligne de cote à ``y``,
    repères, valeurs des intervalles (mesurées le long de la ligne)."""
    xs = sorted(float(v) for v in xs)
    if len(xs) < 2:
        return
    t = 0.34 * fs
    s.append(_path(["ext"], [[(x, y - 1.0 * fs), (x, y + 0.45 * fs)] for x in xs], hint="V"))
    s.append(_path(["dln"], [[(xs[0], y), (xs[-1], y)]] + [[(x - t, y + t), (x + t, y - t)] for x in xs], hint="H"))
    for x0, x1 in zip(xs[:-1], xs[1:]):
        s.append(_text(["tx2"], (x0 + x1) / 2, y - 0.42 * fs, _cote(x1 - x0), fs))


def _efforts_fixation(res: Dict) -> Tuple[str, float, float, float]:
    """(libellé du cas, V, N (> 0 compression), M) à la fixation, en N et N·mm, pour le cas
    gouvernant : ceux de la platine si elle est vérifiée, sinon ceux du montant (ou de la
    console) sous le cas gouvernant de la soudure."""
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    if pl.get("taux_max") is not None:
        return CH.CAS_LIBELLES.get(pl.get("cas_charge"), ""), float(pl.get("V") or 0.0), float(pl.get("N") or 0.0), float(pl.get("M") or 0.0)
    sd = fx.get("soudure") or {}
    if sd.get("M_cas") is not None:
        # (audit du 28/11/2026, GC-01) les efforts que le MOTEUR a donnés à la soudure, sur l'élément qui la gouverne
        return CH.CAS_LIBELLES.get(sd.get("cas_charge"), ""), float(sd["V_cas"]), float(sd["N_cas"]), float(sd["M_cas"])
    if fx.get("type") == "laterale" and fx.get("soudure") and res.get("montant"):
        v = res["montant"]["verif"]
        g = float((res.get("limites") or {}).get("gamma") or 1.0)
        cas = CH.cas_base(fx["soudure"].get("cas_charge") or "1")
        y_P = v["H"] + float(((res.get("fixation") or {}).get("platine") or {}).get("bp") or 150.0) / 2
        P1, Nv = v.get("P_h", 0.0), v.get("N_v", 0.0)
        if cas == "2":
            return CH.CAS_LIBELLES.get(cas, ""), Nv * g, 0.0, 0.0
        return CH.CAS_LIBELLES.get(cas, ""), (Nv if cas != "1" else 0.0) * g, -P1 * g, P1 * y_P * g
    g = float((res.get("limites") or {}).get("gamma") or 1.0)
    cas = CH.cas_base(((fx.get("soudure") or {}).get("cas_charge")) or "1")
    if res["geometrie"].get("systeme") == "mur" and res.get("console"):
        v = res["console"]["verif"]
        Rv, Rh, Rh2, e = v["Rv"], v["Rh"], v["Rh2"], v["e"]
        if cas == "1":
            V, N, M = Rh2, -Rh, Rh2 * e
        elif cas == "2":
            V, N, M = Rv, 0.0, Rv * e
        else:
            V, N, M = math.hypot(Rv, Rh2), -Rh, math.hypot(Rv * e, Rh2 * e)
    else:
        v = (res.get("montant") or {}).get("verif") or {}
        P1, P2, Nv, H = v.get("P_h", 0.0), v.get("P_h2", 0.0), v.get("N_v", 0.0), v.get("H", 0.0)
        if cas == "2":
            V, N, M = 0.0, Nv, 0.0
        elif cas == "1":
            V, N, M = math.hypot(P1, P2), 0.0, math.hypot(P1, P2) * H
        else:
            V, N, M = math.hypot(P1, P2), Nv, math.hypot(P1, P2) * H
    return CH.CAS_LIBELLES.get(cas, ""), V * g, N * g, M * g


def _texte_efforts(cas: str, V: float, N: float, M: float) -> str:
    return ((cas + " : ") if cas else "") + "V = " + _kn(V) + " · N = " + _kn(N) + (" (compression)" if N > 0 else " (traction)" if N < 0 else "") \
        + " · M = " + AF.effort(M / 1e6, 2) + " kN·m"


# ====================================================================== élévation
def _mur_bout(s, x, y1, y2, fs, cote):
    """Un mur d'extrémité : bande hachurée de 2,5·fs de large, du côté ``cote`` (−1 à gauche)."""
    w = 2.5 * fs
    pts = [(x, y1), (x + cote * w, y1), (x + cote * w, y2), (x, y2)]
    s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.7 * fs))


def _xs_barreaux(travees: List[Dict], eb: float, w_post: float, fs: float) -> List[float]:
    """Les barreaux de chaque travée : n = ⌊(L − montant) / e_b⌋, centrés dans la travée."""
    xs = []
    for t in travees:
        n = int((t["L"] - w_post - 0.2 * fs) // eb) if eb > 0 else 0
        if n >= 1:
            xs += [t["x0"] + (t["L"] - (n - 1) * eb) / 2 + k * eb for k in range(n)]
    return xs


def _portant(xs: List[float], gauche: float, droite: float, barres: List[float]) -> int:
    """Le rang de la charge qui porte le nom de sa rangée : la première dont le nom (de ``gauche`` à ``droite`` d'elle) ne croise
    aucun des traits verticaux ``barres`` ; à défaut, la première (lot DH, étape 5 : le repère A-A barrait « q_v »)."""
    return next((i for i, x in enumerate(xs) if not any(abs(b - x) > 1e-6 and x - gauche < b < x + droite for b in barres)), 0)


def _paire_a_coter(xs: List[float], pris: List[Tuple[float, float]], noms: List[Tuple[float, float]], w: float) -> Tuple[float, float]:
    """Les deux barreaux voisins que cote « e_b » : les premiers dont les deux lignes d'attache montent hors des plages ``pris``
    (les noms des charges, leurs flèches, le repère de la coupe) — celles des deux premiers barraient « q_h » (lot DH, étape 5) —,
    et, s'il y en a, dont la valeur (de largeur ``w``, à gauche de la cote) laisse les ``noms`` des montants sur leur rangée."""
    paires = [(a, b) for a, b in zip(xs, xs[1:]) if not any(u < x < v for x in (a, b) for u, v in pris)] or [(xs[0], xs[1])]
    return next(((a, b) for a, b in paires if not any(u < b and v > a - w for u, v in noms)), paires[0])


def elevation(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    geo = res["geometrie"]
    H = float(geo["H"])
    systeme = geo.get("systeme", "montants")
    Lt = geo["L_total"]
    montants, travees = geo["montants"], geo["travees"]
    sec_p = res.get("section_montant") or {}
    sec_l = (res.get("lisse") or {}).get("section") or {}
    rp = res.get("remplissage") or {}
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ_fix = fx.get("type", "platine")
    cons = res.get("console") or {}
    sec_c = cons.get("section") or {}
    fs = _symboles(papier, opt.fs_force or _fs(Lt))
    hp, b_post = _dim_sec(sec_p)
    h_mc, b_mc = _dim_sec(sec_l)
    h_mc = max(h_mc, 0.25 * fs)
    h_c, b_c = _dim_sec(sec_c)
    w_post = max(b_post if systeme == "montants" else b_c, MIN_VIS * fs)
    lat = typ_fix == "laterale" and systeme == "montants"           # platine latérale : H se mesure du dessus de dalle, le montant descend le long du nez
    d_h = float(geo.get("d_h") or 0.0) if lat else 0.0
    tp = float(pl.get("tp") or 10.0) if typ_fix in ("platine", "soudee") else 0.0
    lp, bp = float(pl.get("lp") or 150.0), float(pl.get("bp") or 150.0)
    ex, ey = float(pl.get("ex") or 100.0), float(pl.get("ey") or 100.0)
    n_r, d_a = int(pl.get("n_tendus") or 2), float(pl.get("d") or 12.0)
    pente = float(geo.get("pente") or 0.0)
    y_sol = 0.0                                    # le dessus de la dalle
    y_pl = -tp if systeme == "montants" else 0.0   # le dessus de la platine : H se mesure de là
    y_mc = y_pl - H                                # l'axe de la main courante
    ep = max(EP_DALLE, 1.4 * fs)
    if lat:
        ep = max(ep, d_h + bp + 1.0 * fs)
    m_d = 2.2 * fs
    bb0 = dict(x1=0.0, x2=Lt, y1=y_mc - h_mc / 2, y2=y_sol + ep)
    s: List[Dict] = []
    if systeme == "mur":                           # la face du mur, en fond
        s.append(_rect(["bg"], -m_d, y_mc - 3.5 * fs, Lt + 2 * m_d, y_sol - (y_mc - 3.5 * fs)))
    _dalle(s, -m_d, Lt + m_d, y_sol, fs, ep)
    # la lisse basse (axe à h_bas au-dessus de la platine) et le remplissage du type
    typ = rp.get("type")
    y_lb = h_lb = None
    h_bas = float(rp["h_bas"]) if rp.get("h_bas") is not None else 100.0      # la valeur du moteur, 0 compris (GC-E16)
    if typ in ("barreaux", "panneau") and rp.get("section_basse"):
        h_lb = max(_dim_sec(rp["section_basse"])[0], 0.2 * fs)
        y_lb = y_pl - h_bas
        s.append(_rect(["ps"], 0.0, y_lb - h_lb / 2, Lt, h_lb))
    y_haut = y_mc + h_mc / 2                                   # le dessous de la main courante
    y_bas = (y_lb - h_lb / 2) if y_lb is not None else y_pl - 0.4 * fs
    xs_b: List[float] = []
    eb = el = 0.0
    if typ == "barreaux" and rp.get("verif"):
        eb = float(rp["entraxe"])
        wb = max(_dim_sec(rp.get("section"))[1], MIN_VIS * fs)
        xs_b = _xs_barreaux(travees, eb, w_post, fs)
        pas = max(1, int(math.ceil(len(xs_b) / 160.0)))
        for x in xs_b[::pas]:
            s.append(_rect(["ps"], x - wb / 2, y_haut, wb, y_bas - y_haut))
    elif typ == "lisses" and rp.get("verif"):
        el, nl = float(rp["entraxe"]), int(rp.get("n") or 1)
        hl = max(_dim_sec(rp.get("section"))[0], 0.2 * fs)
        for k in range(1, nl + 1):
            y = y_mc + k * el
            if y < y_pl - 0.6 * fs:
                s.append(_rect(["ps"], 0.0, y - hl / 2, Lt, hl))
    elif typ == "panneau":
        y0, y1 = y_haut + 0.15 * fs, y_bas - 0.15 * fs
        for t in travees:
            x0, x1 = t["x0"] + w_post / 2 + 0.2 * fs, t["x0"] + t["L"] - w_post / 2 - 0.2 * fs
            if x1 - x0 < fs or y1 - y0 < fs:
                continue
            pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            s.append(_poly(["bg"], pts)); s.append(_path(["fl2"], [pts + [pts[0]]]))
            d = min(0.9 * fs, (x1 - x0) / 4, (y1 - y0) / 4)              # le symbole du verre : deux traits obliques
            s.append(_path(["hd"], [[(x0 + 0.3 * d, y0 + 1.6 * d), (x0 + 1.6 * d, y0 + 0.3 * d)], [(x0 + 0.8 * d, y0 + 2.1 * d), (x0 + 2.1 * d, y0 + 0.8 * d)]]))
    # les montants et leurs platines (ou, au mur, les platines et les consoles vues de bout)
    gouv = _gouvernant_nom(res)
    ancr_apres = []
    for m in montants:
        x = m["x"]
        if systeme == "montants" and lat:                              # la platine sur le nez de dalle, le montant qui descend jusqu'à son bas, les chevilles
            s.append(_rect(["ps"], x - lp / 2, y_sol + d_h, lp, bp))
            s.append(_rect(["pp"], x - w_post / 2, y_haut, w_post, y_sol + d_h + bp - y_haut))
            for i in (-1, 1):
                for k in range(n_r):
                    ancr_apres.append(_circle(["bo"], x + (k - (n_r - 1) / 2) * ey, y_sol + d_h + bp / 2 + i * ex / 2, d_a / 2))
        elif systeme == "montants":
            s.append(_rect(["pp"], x - w_post / 2, y_haut, w_post, y_pl - y_haut))
            if typ_fix == "platine":
                s.append(_rect(["pp"], x - lp / 2, y_pl, lp, tp))
                for k in range(n_r):
                    _cheville(s, x + (k - (n_r - 1) / 2) * ey, y_sol, d_a, min(8 * d_a, 0.8 * ep), y_pl)
            elif typ_fix == "soudee":
                s.append(_rect(["ps"], x - lp / 2, y_pl, lp, tp))
            else:                                                  # scellé : le montant entre dans la dalle, scellement au mortier
                prof = 0.6 * ep
                s.append(_rect(["gr"], x - w_post / 2 - 0.3 * fs, y_sol, w_post + 0.6 * fs, prof))
                s.append(_rect(["pp"], x - w_post / 2, y_sol, w_post, prof))
        else:
            y_c = y_haut + h_c / 2                                  # l'axe de la console, sous la main courante
            if typ_fix in ("platine", "soudee"):
                s.append(_rect(["pp" if typ_fix == "platine" else "ps"], x - lp / 2, y_c - bp / 2, lp, bp))
            s.append(_rect(["pp"], x - w_post / 2, y_haut, w_post, h_c))
            if typ_fix == "platine":
                for i in (-1, 1):
                    for k in range(n_r):
                        xa, ya = x + (k - (n_r - 1) / 2) * ey, y_c + i * ex / 2
                        cache = abs(ya - y_mc) < h_mc / 2 + d_a / 2
                        ancr_apres.append(_circle(["hd" if cache else "bo"], xa, ya, d_a / 2))
        if m["coin"]:
            s.append(_path(["ax"], [[(x, y_mc - h_mc / 2 - 2.6 * fs), (x, y_sol + 0.6 * fs)]]))
    # la main courante sur toute la longueur, puis ce qui se voit devant ou à travers elle
    s.append(_rect(["ps"], 0.0, y_mc - h_mc / 2, Lt, h_mc))
    s.extend(ancr_apres)
    for m in montants:
        nom = m["nom"] if systeme == "montants" else m["nom"].replace("M", "C")
        if nom == gouv:
            yg = y_pl - 0.7 * fs if systeme == "montants" else y_mc
            s.append(_circle(["gv"], m["x"], yg, 0.5 * fs)); s.append(_circle(["gvd"], m["x"], yg, 0.2 * fs))
    for r in geo.get("reprises_mur", []):
        _mur_bout(s, 0.0 if r["ou"] == "début" else Lt, y_mc - h_mc / 2 - 1.5 * fs, y_sol, fs, -1 if r["ou"] == "début" else +1)
    # les charges nommées : q_h ⊙ (vers soi) et q_v ↓ sur la main courante, Q_r ⊙ sur le remplissage
    ch = res["charges"]
    items = []
    n_q = max(3, min(8, int(round(Lt / 700.0))))
    xs_p = [m["x"] for m in montants]
    xs_q = [Lt * (i + 0.5) / n_q for i in range(n_q)]
    xs_q = [x + (0.9 * fs if any(abs(x - xp) < 0.8 * fs for xp in xs_p) else 0.0) for x in xs_q]
    xc = _x_coupe(res)                                         # le repère de la coupe A-A, dans la travée à côté du montant gouvernant
    if any(abs(xc - xq) < 1.2 * fs for xq in xs_q):
        xc += 1.2 * fs
    # (une charge porte son nom pour toutes : la première dont le nom ne croise ni ce repère, ni l'axe d'un angle)
    T = fs if papier is None else papier.t
    bout = 0.7 * fs + _tw("q_h", T) + 0.5 * T                  # du bord d'une charge au bout de son nom
    barres = [xc] + [m["x"] for m in montants if m["coin"]]
    iq = _portant(xs_q, 0.8 * fs + (0.0 if ch["mode"] == "P" else bout), 0.8 * fs + (bout if ch["qv"] > 0 else 0.0), barres)
    ip = _portant(xs_p, 0.8 * fs + bout, 0.8 * fs, barres)     # « P » : une charge par montant
    if ch["mode"] == "P":
        for i, m in enumerate(montants):
            _normal(s, (m["x"], y_mc), True, "P" if i == ip else "", fs)
        items.append(f"P = {_charge(ch['P'])} kN par montant ⊙ (vers soi)")
    else:
        for i, x in enumerate(xs_q):
            _normal(s, (x, y_mc), True, "q_h" if i == iq else "", fs)
        items.append(f"q_h = {_charge(ch['qh'])} kN/m ⊙ (vers soi)")
    if ch["qv"] > 0:
        for i, x in enumerate(xs_q):
            _fleche(s, (x, y_mc - h_mc / 2 - (3.2 if papier is None else 2.4) * fs), (x, y_mc - h_mc / 2 - 0.2 * fs), "q_v" if i == iq else "", fs, cote=+1)
        items.append(f"q_v = {_charge(ch['qv'])} kN/m ↓")
    if ch.get("Q", 0) > 0:
        items.append(f"Q = {_charge(ch['Q'])} kN sur la main courante")
    if typ in ("barreaux", "lisses", "panneau") and y_bas - y_haut > 2 * fs:
        mg = _montant_gouvernant(res) or {"x": -1.0}
        t = next((t for t in travees if abs(t["x0"] - mg["x"]) < 1e-6), None) or next((t for t in travees if abs(t["x0"] + t["L"] - mg["x"]) < 1e-6), travees[0])
        xq, yq = t["x0"] + t["L"] / 2, (y_haut + y_bas) / 2
        _normal(s, (xq, yq), True, "Q_r", fs, etiq=(xq + 0.55 * fs + _tw("Q_r", fs) / 2 + 0.7 * fs, yq + 0.34 * fs))
        items.append(f"Q_r = {_charge(ch['Qr'])} kN ⊙")
        items.append(f"q_r = {_charge(ch['qr'])} kN/m²")
    _repere_coupe(s, (xc, y_mc - h_mc / 2 - 1.4 * fs), (xc, y_sol + ep + 0.4 * fs), fs, papier)
    # le garde-corps rampant : la chaîne des entraxes dans le corps (le long de la pente), puis toute la scène inclinée
    ca = math.cos(math.radians(pente)) if pente else 1.0
    if pente:
        _chaine_prims(s, [0.0] + [t["x0"] + t["L"] for t in travees], y_sol + ep + 1.6 * fs, fs)
        s = _incliner(s, pente)
        bb0 = dict(x1=0.0, x2=Lt * ca, y1=y_mc - h_mc / 2 - Lt * math.sin(math.radians(pente)), y2=y_sol + ep + 2.6 * fs)

    def X(x):
        return x * ca
    # la feuille : chaîne des entraxes sur une rangée, L, H, h_bas, e_b ou e_l, noms, gouvernant, charges
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    if not pente:
        _chaine(S, "B", [0.0] + [t["x0"] + t["L"] for t in travees], y_sol + ep)
        if len(travees) > 1:
            S.dim(dict(id="L", side="B", a=0.0, b=Lt, o1=y_sol + ep, o2=y_sol + ep, sym="L", val=Lt, lvl=1))
    S.dim(dict(id="H", side="L", a=y_mc, b=y_pl, o1=0.0, o2=0.0, sym="H", val=H, lvl=1))
    if lat and d_h > 0:
        S.dim(dict(id="dh", side="L", a=y_sol, b=y_sol + d_h, o1=0.0, o2=0.0, sym="d_h", val=d_h, lvl=2))
    if y_lb is not None:
        S.dim(dict(id="hb", side="L", a=y_lb, b=y_pl, o1=0.0, o2=0.0, sym="h_bas", val=h_bas, lvl=2))
    if typ == "barreaux" and len(xs_b) >= 2:
        en_p = ch["mode"] == "P"
        pris = [(x - 0.8 * fs - (bout if i == iq and not en_p else 0.0), x + 0.8 * fs + (bout if i == iq and ch["qv"] > 0 else 0.0))
                for i, x in enumerate(xs_q)] + ([(xs_p[ip] - 0.8 * fs - bout, xs_p[ip] + 0.8 * fs)] if en_p and xs_p else [])
        larges = [0.54 * _tw(f"◉ {m['nom']} · 100 %" if m["nom"] == gouv else m["nom"], T) + 0.3 * T for m in montants]
        x0, x1 = _paire_a_coter(xs_b, pris + [(xc - 0.7 * T, xc + 0.7 * T)], [(m["x"] - l, m["x"] + l) for m, l in zip(montants, larges)],
                                _tw(f"e_b {_cote(eb)}", T) + 1.4 * fs)
        S.dim(dict(id="eb", side="T", a=X(x0), b=X(x1), o1=y_haut, o2=y_haut, sym="e_b", val=eb, lvl=2, out="lo"))
    elif typ == "lisses" and el > 0:
        S.dim(dict(id="el", side="R", a=y_mc, b=y_mc + el, o1=X(Lt), o2=X(Lt), sym="e_l", val=el, lvl=2))
    t_g = ((res.get("montant") or res.get("console")) or {}).get("verif", {}).get("taux_max")
    for m in montants:
        nom = m["nom"] if systeme == "montants" else m["nom"].replace("M", "C")
        if nom == gouv and t_g is not None:
            S.nommer("T", X(m["x"]), f"◉ {nom} · {t_g * 100:.0f} %", cls="fzl")
        else:
            S.name("T", X(m["x"]), nom)
    for i, ent in enumerate(geo["entraxes"]):
        if i and ent and not S.page:                           # (la note : le trait mixte de l'angle, nommé par sa légende)
            S.nommer("T", X(sum(sum(e) for e in geo["entraxes"][:i])), "angle")
    if not S.page:
        S.efforts(items, X(Lt) / 2, 4)
        S.regle(CH.phrase_cumul(ch, rp.get("type") in ("barreaux", "lisses", "panneau"), res["methode"].get("comb"))
                + (f" · rampant, pente {AF.saisie(pente)}°, entraxes suivant la pente" if pente and papier is None else ""), X(Lt) / 2)
    _etendre(S, s, fs)
    n_tr = sum(1 for e in geo["entraxes"] if e)
    titre = ["Élévation développée" if n_tr > 1 else "Élévation"]
    if pente:
        titre += ["rampant"] if papier is None else [f"rampant, pente {AF.saisie(pente)}°, entraxes suivant la pente"]
    S.titrer("T", X(Lt) / 2, *titre, *([] if montants else ["sans montant"]))
    return S.finir(s, "Élévation du garde-corps : dalle, montants, main courante, lisse basse, remplissage, platines, charges, entraxes")


# ====================================================================== coupe A-A
def coupe(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """Le garde-corps vu de bout, dans la travée à côté du montant gouvernant : la dalle, la
    platine et ses chevilles, le montant vu de côté, la main courante et la lisse basse coupées."""
    geo = res["geometrie"]
    if geo.get("systeme") == "mur" and res.get("console"):           # (GC-E06) au mur sans console (de mur à mur) : la coupe sans montant
        return _coupe_mur(res, opt, papier)
    H = float(geo["H"])
    sans_montant = not geo.get("montants")
    sec_p, sec_l = res["section_montant"], res["lisse"]["section"]
    rp = res.get("remplissage") or {}
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ_fix = fx.get("type", "platine") if not sans_montant else "aucune"
    lat = typ_fix == "laterale"
    ch = res["charges"]
    hp, _b = _dim_sec(sec_p) if not sans_montant else (0.0, 0.0)
    h_mc, b_mc = _dim_sec(sec_l)
    tp = float(pl.get("tp") or 10.0) if typ_fix in ("platine", "soudee", "laterale") else 0.0
    bp, ex, d_a = float(pl.get("bp") or 150.0), float(pl.get("ex") or 100.0), float(pl.get("d") or 12.0)
    d_h = float(geo.get("d_h") or 0.0) if lat else 0.0
    ep = EP_DALLE if not lat else max(EP_DALLE, d_h + bp + 40.0)
    fs = _symboles(papier, opt.fs_force or _fs(max(0.62 * (H + ep + 60.0), bp + 300.0)))
    y_sol, y_pl = 0.0, (-tp if typ_fix in ("platine", "soudee") else 0.0)
    y_mc = y_pl - H
    y_haut = y_mc + h_mc / 2
    s: List[Dict] = []
    x_d = max(bp, hp, b_mc + 20.0) / 2 + 2.4 * fs
    bb0 = dict(x1=-x_d, x2=x_d, y1=y_mc - h_mc / 2, y2=y_sol + ep)
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a = float(soud.get("a") or 4.0)
    jon = soud.get("jonction", "angle")
    if lat:
        # la dalle à gauche, son nez en x_face ; la platine contre le nez, le montant devant elle, les chevilles horizontales
        x_face = -hp / 2 - tp
        sup = _rect_rompu(-x_d - 0.8 * fs, y_sol, x_face + x_d + 0.8 * fs, ep, {"L", "B"}, 0.5 * fs)
        s.append(_poly(["be"], sup)); s.append(_hach(["ht"], sup, 0.6 * fs))
        s.append(_rect(["pp"], x_face, y_sol + d_h, tp, bp))
        for sg in (-1, 1):
            _cheville_h(s, x_face, y_sol + d_h + bp / 2 + sg * ex / 2, d_a, min(8 * d_a, 0.8 * x_d), tp)
        s.append(_rect(["pp"], -hp / 2, y_haut, hp, y_sol + d_h + bp - y_haut))                   # le montant descend le long du nez de dalle
        if jon == "angle":
            s.append(_rect(["wb"], x_face + tp - a * S2, y_sol + d_h, a * S2, bp))                  # les cordons longitudinaux, vus de côté
    else:
        _dalle(s, -x_d - 0.8 * fs, x_d + 0.8 * fs, y_sol, fs, ep)
    if typ_fix == "platine":
        s.append(_rect(["pp"], -bp / 2, y_pl, bp, tp))
        for sg in (-1, 1):
            _cheville(s, sg * ex / 2, y_sol, d_a, min(8 * d_a, 0.8 * ep), y_pl)
    elif typ_fix == "soudee":
        s.append(_rect(["ps"], -bp / 2, y_pl, bp, tp))
    elif typ_fix == "scellee":
        prof = 0.6 * ep
        s.append(_rect(["gr"], -hp / 2 - 0.3 * fs, y_sol, hp + 0.6 * fs, prof))
        s.append(_rect(["pp"], -hp / 2, y_sol, hp, prof))
    if not sans_montant and not lat:
        s.append(_rect(["pp"], -hp / 2, y_haut, hp, y_pl - y_haut))              # le montant vu de côté (profondeur h_p)
    if typ_fix in ("platine", "soudee") and jon == "angle":
        z = a * S2
        for sg in (-1, 1):
            s.append(_poly(["wb"], [(sg * hp / 2, y_pl), (sg * hp / 2 + sg * z, y_pl), (sg * hp / 2, y_pl - z)]))
    # la main courante, la lisse basse et les lisses intermédiaires coupées
    pas_h = max(2.5, 0.12 * fs)
    _coupe_section(s, sec_l, 0.0, y_mc, pas_h)
    typ = rp.get("type")
    y_lb = None
    h_bas = float(rp["h_bas"]) if rp.get("h_bas") is not None else 100.0      # la valeur du moteur, 0 compris (GC-E16)
    if typ in ("barreaux", "panneau") and rp.get("section_basse"):
        y_lb = y_pl - h_bas
        _coupe_section(s, rp["section_basse"], 0.0, y_lb, pas_h)
    elif typ == "lisses" and rp.get("verif"):
        el, nl = float(rp["entraxe"]), int(rp.get("n") or 1)
        for k in range(1, nl + 1):
            y = y_mc + k * el
            if y < y_pl - 0.6 * fs:
                _coupe_section(s, rp["section"], 0.0, y, pas_h)
    # les charges : q_h → (de l'intérieur vers le vide) à l'axe de la main courante, q_v ↓ dessus, Q_r → sur le remplissage
    items = []
    x_l = -b_mc / 2 - 0.3 * fs
    if ch["mode"] == "P":
        _fleche(s, (x_l - 4.3 * fs, y_mc), (x_l, y_mc), "P", fs, cote=+1)
        items.append(f"P = {_charge(ch['P'])} kN par montant")
    else:
        _fleche(s, (x_l - 4.3 * fs, y_mc), (x_l, y_mc), "q_h", fs, cote=+1)
        items.append(f"q_h = {_charge(ch['qh'])} kN/m")
    if ch["qv"] > 0:
        _fleche(s, (0.0, y_mc - h_mc / 2 - 4.3 * fs), (0.0, y_mc - h_mc / 2 - 0.3 * fs), "q_v", fs, cote=+1)
        items.append(f"q_v = {_charge(ch['qv'])} kN/m")
    if typ in ("barreaux", "lisses", "panneau"):
        y_r = (y_haut + (y_lb if y_lb is not None else y_pl)) / 2
        _fleche(s, (-hp / 2 - 4.6 * fs, y_r), (-hp / 2 - 0.3 * fs, y_r), "Q_r", fs, cote=+1)
        items.append(f"Q_r = {_charge(ch['Qr'])} kN")
        items.append(f"q_r = {_charge(ch['qr'])} kN/m²")
    # les noms des pièces, du côté du vide (dans la note, posés APRÈS les cotes, qui restent ainsi contre les pièces)
    noms = [_text(["tx"], b_mc / 2 + 0.5 * fs, y_mc + 0.34 * fs, ecrite(sec_l["nom"]) + " · main courante", fs, "start")]
    if not sans_montant:
        noms.append(_text(["tx"], hp / 2 + 0.5 * fs, y_pl - 0.28 * H + 0.34 * fs, ecrite(sec_p["nom"]) + " · montant", fs, "start"))
    if y_lb is not None:
        noms.append(_text(["tx"], _dim_sec(rp["section_basse"])[1] / 2 + 0.5 * fs, y_lb + 0.34 * fs, ecrite(rp["section_basse"]["nom"]) + " · lisse basse", fs, "start"))
    if papier is None:
        s += noms
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    S.dim(dict(id="H", side="L", a=y_mc, b=y_pl, o1=x_l - 4.6 * fs, o2=-bp / 2, sym="H", val=H, lvl=1))
    if y_lb is not None:
        S.dim(dict(id="hb", side="L", a=y_lb, b=y_pl, o1=-_dim_sec(rp["section_basse"])[1] / 2, o2=-bp / 2, sym="h_bas", val=h_bas, lvl=2))
    if typ_fix in ("platine", "soudee"):
        S.dim(dict(id="bp", side="B", a=-bp / 2, b=bp / 2, o1=y_sol + ep, o2=y_sol + ep, sym="b_p", val=bp, lvl=1))
    if typ_fix == "platine":
        S.dim(dict(id="ex", side="B", a=-ex / 2, b=ex / 2, o1=y_sol + ep, o2=y_sol + ep, sym="e_x", val=ex, lvl=2))
    if lat:
        S.dim(dict(id="dh", side="R", a=y_sol, b=y_sol + d_h, o1=hp / 2, o2=hp / 2, sym="d_h", val=d_h, lvl=1))
        S.dim(dict(id="bp", side="R", a=y_sol + d_h, b=y_sol + d_h + bp, o1=hp / 2, o2=hp / 2, sym="b_p", val=bp, lvl=1))
        S.dim(dict(id="ex", side="R", a=y_sol + d_h + bp / 2 - ex / 2, b=y_sol + d_h + bp / 2 + ex / 2, o1=hp / 2, o2=hp / 2, sym="e_x", val=ex, lvl=2))
        S.dim(dict(id="tp", side="B", a=-hp / 2 - tp, b=-hp / 2, o1=y_sol + d_h + bp, o2=y_sol + d_h + bp, sym="t_p", val=tp, lvl=2, out="hi"))
    if not sans_montant:
        S.tag(hp / 2 + 0.4 * fs, y_pl - 0.5 * H, dict(id="hp", sym="h_p", val=hp, lvl=2))
    if papier is not None:
        s += noms
    if not S.page:                                             # (dans la note, le titre est celui du bloc de la page)
        S.efforts(items, 0.0, 2)
        _etendre(S, s, fs)
        S.titrer("T", 0.0, "Coupe A-A", *(["platine latérale"] if lat else []), *(["sans montant"] if sans_montant else []))
    return S.finir(s, "Coupe A-A : dalle, platine et chevilles, montant vu de côté, main courante et lisse basse coupées, charges")


def _coupe_mur(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """Au mur : le mur coupé, la platine et ses chevilles, la console vue de côté, la main
    courante coupée à e du mur, les charges q_v et q_h (qui tire la console hors du mur)."""
    cons = res["console"]
    sec_c, sec_l = cons["section"], res["lisse"]["section"]
    e = float(cons["e"])
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ_fix = fx.get("type", "platine")
    ch = res["charges"]
    h_c, _b = _dim_sec(sec_c)
    h_mc, b_mc = _dim_sec(sec_l)
    tp = float(pl.get("tp") or 10.0) if typ_fix in ("platine", "soudee") else 0.0
    bp, ex, d_a = float(pl.get("bp") or 150.0), float(pl.get("ex") or 100.0), float(pl.get("d") or 12.0)
    fs = _symboles(papier, opt.fs_force or _fs(e + 340.0))
    t_mur = max(3.0 * fs, 120.0)
    y_mc = 0.0
    y_haut = h_mc / 2
    y_c = y_haut + h_c / 2                                  # l'axe de la console, sous la main courante qu'elle porte
    s: List[Dict] = []
    y1, y2 = y_mc - h_mc / 2 - 5.0 * fs, y_c + bp / 2 + 3.0 * fs
    bb0 = dict(x1=-t_mur, x2=e + b_mc / 2, y1=y1, y2=y2)
    mur = _rect_rompu(-t_mur, y1, t_mur, y2 - y1, {"T", "B"}, 0.5 * fs)
    s.append(_poly(["be"], mur)); s.append(_hach(["ht"], mur, 0.6 * fs))
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a = float(soud.get("a") or 4.0)
    jon = soud.get("jonction", "angle")
    if typ_fix == "platine":
        s.append(_rect(["pp"], 0.0, y_c - bp / 2, tp, bp))
        for sg in (-1, 1):
            _cheville_h(s, 0.0, y_c + sg * ex / 2, d_a, min(8 * d_a, 0.8 * t_mur), tp)
    elif typ_fix == "soudee":
        s.append(_rect(["ps"], 0.0, y_c - bp / 2, tp, bp))
    x0 = tp
    s.append(_rect(["pp"], x0, y_c - h_c / 2, e + b_mc / 2 - x0, h_c))        # la console vue de côté
    if typ_fix != "scellee" and jon == "angle":
        z = a * S2
        for sg in (-1, 1):
            s.append(_poly(["wb"], [(x0, y_c + sg * h_c / 2), (x0 + z, y_c + sg * h_c / 2), (x0, y_c + sg * h_c / 2 + sg * z)]))
    _coupe_section(s, sec_l, e, y_mc, max(2.5, 0.12 * fs))
    items = []
    _fleche(s, (e, y_mc - h_mc / 2 - 4.3 * fs), (e, y_mc - h_mc / 2 - 0.3 * fs), "q_v", fs, cote=+1)
    items.append(f"q_v = {_charge(ch['qv'])} kN/m")
    if ch["mode"] == "P":
        _fleche(s, (e + b_mc / 2 + 0.3 * fs, y_mc), (e + b_mc / 2 + 4.3 * fs, y_mc), "P", fs, cote=+1)
        items.append(f"P = {_charge(ch['P'])} kN par console (tire la console hors du mur)")
    else:
        _fleche(s, (e + b_mc / 2 + 0.3 * fs, y_mc), (e + b_mc / 2 + 4.3 * fs, y_mc), "q_h", fs, cote=+1)
        items.append(f"q_h = {_charge(ch['qh'])} kN/m (tire la console hors du mur)")
    x_n = x0 + 0.4 * fs + (a * S2 if papier is not None and typ_fix != "scellee" else 0.0)       # (la note : à côté du cordon)
    s.append(_text(["tx"], x_n, y_c + h_c / 2 + 1.15 * fs, ecrite(sec_c["nom"]) + " · console", fs, "start"))
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    S.nommer("T", e, ecrite(sec_l["nom"]) + " · main courante")
    S.dim(dict(id="e", side="B", a=0.0, b=e, o1=y_c + bp / 2 if typ_fix != "scellee" else y_c + h_c / 2, o2=y_c + h_c / 2, sym="e", val=e, lvl=1))
    if typ_fix in ("platine", "soudee"):
        S.dim(dict(id="bp", side="L", a=y_c - bp / 2, b=y_c + bp / 2, o1=0.0, o2=0.0, sym="b_p", val=bp, lvl=1))
        S.dim(dict(id="tp", side="T", a=0.0, b=tp, o1=y_c - bp / 2, o2=y_c - bp / 2, sym="t_p", val=tp, lvl=2, out="hi"))
    if typ_fix == "platine":
        S.dim(dict(id="ex", side="L", a=y_c - ex / 2, b=y_c + ex / 2, o1=0.0, o2=0.0, sym="e_x", val=ex, lvl=2))
    S.tag(x0 + 0.4 * fs, y_c - h_c / 2 - 0.5 * fs, dict(id="hc", sym="h", val=h_c, lvl=2))
    if S.page:
        S.efforts([("P" if ch["mode"] == "P" else "q_h") + " tire la console hors du mur"], e / 2)
    else:
        S.efforts(items, e / 2, 1)
        _etendre(S, s, fs)
        S.titrer("T", e / 2, "Coupe A-A")
    return S.finir(s, "Coupe A-A au mur : mur, platine et chevilles, console vue de côté, main courante coupée, charges")


# ====================================================================== plan
def _points_plan(geo: Dict) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Les tronçons en plan [(P0, P1)] : droit le long de x ; en L, le second tronçon part vers
    le haut du dessin (y < 0) ; en U, le troisième revient parallèle au premier. Le sol est à
    l'intérieur de la ligne brisée, le vide à l'extérieur."""
    Ls = [sum(e) for e in geo["entraxes"]]
    dirs = [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)]
    out = []
    p = (0.0, 0.0)
    for L, d in zip(Ls, dirs):
        q = (p[0] + d[0] * L, p[1] + d[1] * L)
        out.append((p, q))
        p = q
    return out


def _repere(p0, p1):
    """(u, n) d'un tronçon : u le long, n vers l'extérieur (à droite du parcours)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    return (ux, uy), (-uy, ux)


def _sur_ligne(segs, x: float):
    """Le point de la ligne en plan à l'abscisse développée x, et le repère de son tronçon."""
    reste = x
    for (p0, p1) in segs:
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if reste <= L + 1e-6:
            t = reste / L if L else 0.0
            return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t), _repere(p0, p1)
        reste -= L
    p0, p1 = segs[-1]
    return p1, _repere(p0, p1)


def _candidats_fleche(a: Tuple[float, float], b: Tuple[float, float], txt: str, fs: float, T: float, largeur=largeur_prudente) -> List[Tuple[float, float, str]]:
    """Les places de l'étiquette d'une flèche d'effort de ``a`` vers ``b``, dans l'ordre : celle de ``_fleche`` (à côté du
    fût, ou au-dessus d'un fût horizontal), l'autre côté, puis de plus en plus loin le long du fût et au-delà de sa queue."""
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(_tw(txt, fs), largeur(txt, T, True))
    out = []
    if abs(ux) > 0.7:                       # un fût horizontal : au-dessus, au-dessous, puis plus loin
        out.append((xm, ym - 0.75 * fs, "middle"))
        for k in range(0, 6):
            out += [(xm, ym - 0.75 * fs - k * 0.6 * T, "middle"), (xm, ym + 0.95 * fs + 0.34 * fs + k * 0.6 * T, "middle")]
    else:                                   # un fût vertical : à droite, à gauche, puis le long du fût, puis au-delà
        d = _tw(txt, fs) / 2 + 0.7 * fs
        out.append((xm + d, ym + 0.34 * fs, "middle"))
        dd = w / 2 + 0.7 * fs
        for k in range(0, 6):
            for sg in (1, -1):
                out += [(xm + sg * dd, ym + 0.34 * fs - uy * k * 0.6 * T, "middle")]
        for k in range(1, 6):
            out.append((x0 - ux * k * 0.9 * T, y0 - uy * k * 0.9 * T + 0.3 * T, "middle"))
    return out


def _candidats_nom(pt: Tuple[float, float], u: Tuple[float, float], n: Tuple[float, float], demi: float, T: float,
                   cotes=(1, -1)) -> List[Tuple[float, float, str]]:
    """Les places du nom d'un montant (d'une console), dans l'ordre : contre lui, du côté extérieur (le vide : les noms d'un
    tronçon s'y alignent comme une rangée), puis intérieur (le sol, où sont les charges) — au mur, l'inverse (``cotes`` :
    le mur est à l'extérieur) —, décalées le long du tronçon, puis de plus en plus loin. ``demi`` : la demi-épaisseur du
    montant en travers de la ligne ; ``T`` : la taille imprimée du nom (unités du dessin)."""
    ordre = [(sg, k) for k in (0.35, 0.9, 1.6, 2.5, 3.6, 5.0) for sg in cotes]        # +1 : extérieur (+n), −1 : intérieur
    out = []
    for (sg, k), dec in ((o, dec) for o in ordre for dec in (0.0, 0.8, -0.8, 1.6, -1.6)):
        d = demi + k * T
        cx, cy = pt[0] + sg * n[0] * d + u[0] * dec * T, pt[1] + sg * n[1] * d + u[1] * dec * T
        if abs(n[1]) > 0.5:                 # tronçon horizontal : le nom dessus ou dessous, centré sur le montant
            out.append((cx, cy + 0.85 * T if sg * n[1] > 0 else cy - 0.25 * T, "middle"))
        else:                               # tronçon vertical : le nom à droite ou à gauche, à hauteur du montant
            out.append((cx, cy + 0.3 * T, "start" if sg * n[0] > 0 else "end"))
    return out


# (lot DH, étape 4, P9 — K1.5) les noms de la vue en plan SANS place libre parmi leurs candidats : rangés à la ligne du bas
# (jamais sur une place prise) et comptés ici — tests/test_garde_corps_schemas.py exige qu'il n'y en ait aucun
REFUS_PLAN: List[str] = []


def plan(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La vue en plan : la ligne, ses montants et leurs noms contre eux, les charges perpendiculaires, le repère de la coupe."""
    geo = res["geometrie"]
    systeme = geo.get("systeme", "montants")
    segs = _points_plan(geo)
    xs = [p[0] for sg in segs for p in sg]
    ys = [p[1] for sg in segs for p in sg]
    w = max(max(xs) - min(xs), 1.0)
    h = max(max(ys) - min(ys), 1.0)
    marge = max(0.12 * max(w, h), 120.0) if papier is None else 0.0        # (la note : les cotes au plus près de la ligne)
    bb0 = dict(x1=min(xs) - marge, x2=max(xs) + marge, y1=min(ys) - marge, y2=max(ys) + marge)
    fs = _symboles(papier, opt.fs_force or _fs(bb0["x2"] - bb0["x1"]) * 1.1)
    s: List[Dict] = []
    sec_p = res.get("section_montant") or {}
    sec_l = (res.get("lisse") or {}).get("section") or {}
    hp, b_post = _dim_sec(sec_p)
    h_mc, b_mc = _dim_sec(sec_l)
    rond = sec_p.get("forme") in ("creux_rond", "plein_rond")
    wp, dp = max(b_post, 0.5 * fs), max(hp, 0.5 * fs)
    bm = max(b_mc, 0.22 * fs)
    e_c = float((res.get("console") or {}).get("e") or 100.0)
    sec_c = (res.get("console") or {}).get("section") or {}
    if systeme == "mur":                 # le mur hachuré du côté extérieur, à e de l'axe de la main courante
        for (p0, p1) in segs:
            _u, (nx, ny) = _repere(p0, p1)
            pts = [(p0[0] + nx * e_c, p0[1] + ny * e_c), (p1[0] + nx * e_c, p1[1] + ny * e_c),
                   (p1[0] + nx * (e_c + 2.5 * fs), p1[1] + ny * (e_c + 2.5 * fs)), (p0[0] + nx * (e_c + 2.5 * fs), p0[1] + ny * (e_c + 2.5 * fs))]
            s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.7 * fs))
    # les montants (orientés selon leur tronçon) ou les consoles (du mur à l'axe de la main courante, qui les recouvre)
    pos = []
    for m in geo["montants"]:
        pt, ((ux, uy), (nx, ny)) = _sur_ligne(segs, m["x"])
        if m["troncon"] < len(segs):
            (ux, uy), (nx, ny) = _repere(*segs[m["troncon"]])
        pos.append((m, pt))
        if systeme == "mur":
            bc = max(_dim_sec(sec_c)[1], 0.3 * fs)
            s.append(_poly(["pp"], [(pt[0] + ux * bc / 2, pt[1] + uy * bc / 2), (pt[0] + ux * bc / 2 + nx * e_c, pt[1] + uy * bc / 2 + ny * e_c),
                                    (pt[0] - ux * bc / 2 + nx * e_c, pt[1] - uy * bc / 2 + ny * e_c), (pt[0] - ux * bc / 2, pt[1] - uy * bc / 2)]))
    # la main courante : une bande de largeur b le long de chaque tronçon
    for (p0, p1) in segs:
        (ux, uy), (nx, ny) = _repere(p0, p1)
        s.append(_poly(["ps"], [(p0[0] + nx * bm / 2, p0[1] + ny * bm / 2), (p1[0] + nx * bm / 2, p1[1] + ny * bm / 2),
                                (p1[0] - nx * bm / 2, p1[1] - ny * bm / 2), (p0[0] - nx * bm / 2, p0[1] - ny * bm / 2)]))
    for m, pt in pos:
        (ux, uy), (nx, ny) = _repere(*segs[min(m["troncon"], len(segs) - 1)])
        if systeme == "mur":
            continue
        if rond:
            s.append(_circle(["pp"], pt[0], pt[1], dp / 2))
        else:
            s.append(_poly(["pp"], [(pt[0] + ux * wp / 2 + nx * dp / 2, pt[1] + uy * wp / 2 + ny * dp / 2),
                                    (pt[0] - ux * wp / 2 + nx * dp / 2, pt[1] - uy * wp / 2 + ny * dp / 2),
                                    (pt[0] - ux * wp / 2 - nx * dp / 2, pt[1] - uy * wp / 2 - ny * dp / 2),
                                    (pt[0] + ux * wp / 2 - nx * dp / 2, pt[1] + uy * wp / 2 - ny * dp / 2)]))
    gouv = _gouvernant_nom(res)
    for m, pt in pos:
        nom = m["nom"] if systeme == "montants" else m["nom"].replace("M", "C")
        if nom == gouv:
            s.append(_circle(["gv"], pt[0], pt[1], 0.55 * fs)); s.append(_circle(["gvd"], pt[0], pt[1], 0.2 * fs))
    # les murs d'extrémité
    for r in geo.get("reprises_mur", []):
        pt = segs[0][0] if r["ou"] == "début" else segs[-1][1]
        p0, p1 = segs[0] if r["ou"] == "début" else segs[-1]
        (ux, uy), (nx, ny) = _repere(p0, p1)
        sg = -1 if r["ou"] == "début" else 1
        pts = [(pt[0] + nx * 1.6 * fs, pt[1] + ny * 1.6 * fs), (pt[0] - nx * 1.6 * fs, pt[1] - ny * 1.6 * fs),
               (pt[0] - nx * 1.6 * fs + sg * ux * 2.0 * fs, pt[1] - ny * 1.6 * fs + sg * uy * 2.0 * fs),
               (pt[0] + nx * 1.6 * fs + sg * ux * 2.0 * fs, pt[1] + ny * 1.6 * fs + sg * uy * 2.0 * fs)]
        s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.6 * fs))
    # les charges : perpendiculaires à chaque tronçon, du sol vers le vide (au mur : elles tirent la main courante hors du mur)
    ch = res["charges"]
    nom_q = "P" if ch["mode"] == "P" else "q_h"
    premier = None
    for (p0, p1) in segs:
        (ux, uy), (nx, ny) = _repere(p0, p1)
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        for k in _pas(0.18 * L, 0.84 * L, max(L / 4.0, 2.5 * fs)):
            c = (p0[0] + ux * k, p0[1] + uy * k)
            if systeme == "mur":
                a, b = (c[0] - nx * 0.9 * fs, c[1] - ny * 0.9 * fs), (c[0] - nx * 3.6 * fs, c[1] - ny * 3.6 * fs)
            else:
                a, b = (c[0] - nx * 3.4 * fs, c[1] - ny * 3.4 * fs), (c[0] - nx * 0.9 * fs, c[1] - ny * 0.9 * fs)
            _fleche(s, a, b, "", fs)
            premier = premier or (a, b)
    # le repère de la coupe A-A, au même endroit que sur l'élévation
    pt, ((ux, uy), (nx, ny)) = _sur_ligne(segs, _x_coupe(res))
    d_c = 2.0 * fs + (e_c if systeme == "mur" else 0.0)
    _repere_coupe(s, (pt[0] - nx * 2.0 * fs, pt[1] - ny * 2.0 * fs), (pt[0] + nx * d_c, pt[1] + ny * d_c), fs, papier)
    # (lot DH, étape 4, P9 — K1.5, décision du bureau du 19/12/2026) LES TEXTES DE LA VUE sur une place LIBRE (la règle
    # commune, ``rdm/placement.py``), à leur taille finale ``T`` : l'étiquette de la première charge, puis le nom de chaque
    # montant CONTRE lui. Avant, les noms se rangeaient en lignes au-dessus et au-dessous du dessin (``Feuille.name``) :
    # ceux du 2e tronçon (le côté droit) y étaient posés HORS de la vue — le kit ne range que les côtés haut et bas et y
    # prenait (c, p) pour (x, y) —, invisibles à l'écran et posés sur la légende de la note ; ceux du 3e tronçon touchaient
    # la cote L₃, ceux du 1er le bloc des charges ; « q_h » touchait le « A » de la coupe.
    T = fs if papier is None else papier.t
    P = _placeur(T, papier)
    _occuper(P, s, T)
    # les lignes d'attache des cotes L₁, L₂, L₃ (que la feuille pose ENSUITE, par-dessus : un nom posé dessous y était caché),
    # du bout de chaque tronçon vers l'extérieur, où la cote se range
    for (p0, p1) in segs:
        _u, (nx, ny) = _repere(p0, p1)
        for q in (p0, p1):
            P.occuper(PL.Boite(min(q[0], q[0] + nx * 60 * T), min(q[1], q[1] + ny * 60 * T), max(q[0], q[0] + nx * 60 * T),
                               max(q[1], q[1] + ny * 60 * T)))
    poses = []
    if premier is not None:
        pl = P.placer(nom_q, T, _candidats_fleche(premier[0], premier[1], nom_q, fs, T, P.largeur), gras=True)
        if pl:
            _label(s, pl.x, pl.y, nom_q, fs)
            poses.append(pl.boite)
    sans_place = []
    for m, pt in pos:
        nom = m["nom"] if systeme == "montants" else m["nom"].replace("M", "C")
        u, n = _repere(*segs[min(m["troncon"], len(segs) - 1)])
        pl = P.placer(nom, T, _candidats_nom(pt, u, n, max(dp, bm) / 2 if systeme != "mur" else bm / 2, T,
                                                  (-1, 1) if systeme == "mur" else (1, -1)), gras=True)
        if pl:
            s.append(_text(["tx"], pl.x, pl.y, nom, fs, pl.ancre))
            poses.append(pl.boite)
        else:
            sans_place.append(nom)
            REFUS_PLAN.append(nom)
    S = _Feuille(_etendre_boites(_bb(bb0, s, fs), poses, 0.3 * T), fs, opt, papier)
    for i, ((p0, p1), ent) in enumerate(zip(segs, geo["entraxes"])):
        L = sum(ent)
        if i == 0:
            S.dim(dict(id="L1", side="B", a=p0[0], b=p1[0], o1=p0[1], o2=p1[1], sym="L₁", val=L, lvl=1))
        elif i == 1:
            S.dim(dict(id="L2", side="R", a=min(p0[1], p1[1]), b=max(p0[1], p1[1]), o1=p0[0], o2=p1[0], sym="L₂", val=L, lvl=1))
        else:
            S.dim(dict(id="L3", side="T", a=min(p0[0], p1[0]), b=max(p0[0], p1[0]), o1=p0[1], o2=p1[1], sym="L₃", val=L, lvl=1))
    cote_0 = "B" if len(segs) == 3 else "T"
    if sans_place:                          # (aucun dans les formes du module : le contrôle le tient)
        S.nommer(cote_0, (bb0["x1"] + bb0["x2"]) / 2, " · ".join(sans_place))
    forme = "en L" if len(segs) == 2 else "en U" if len(segs) == 3 else "droit"
    cx = (bb0["x1"] + bb0["x2"]) / 2
    if not S.page:
        S.efforts([nom_q + " perpendiculaire à chaque tronçon", forme], cx, side=cote_0)
    _etendre(S, s, fs)
    S.titrer(cote_0, cx, "Vue en plan")
    return S.finir(s, "Vue en plan du garde-corps : la ligne, la main courante, les montants, les charges, le repère de coupe")


# ====================================================================== platine en plan
def platine(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La platine vue en plan (au mur : vue sur la face du mur) : la section du montant à
    l'échelle, la bande du cordon, les trous des chevilles et leurs axes, e_x, e_y, b_p, l_p,
    les distances aux bords, la direction de la charge qui fléchit la platine."""
    fx = res["fixation"]
    pl = fx.get("platine") or {}
    if pl.get("mode") == "laterale":
        return _platine_laterale(res, opt, papier)
    mur = res["geometrie"].get("systeme") == "mur"
    sec = (res["console"] if mur else res["montant"])["section"]
    bp, lp, tp = float(pl.get("bp") or 150.0), float(pl.get("lp") or 150.0), float(pl.get("tp") or 10.0)
    ex, ey, n = float(pl.get("ex") or 100.0), float(pl.get("ey") or 100.0), int(pl.get("n_tendus") or 2)
    d0 = float(pl.get("d0") or 14.0)
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a = float(soud.get("a") or 4.0)
    jon = soud.get("jonction", "angle")

    def P(u, v):
        """u : le sens de e_x (la charge qui fléchit la platine) ; v : le sens de e_y (le long du garde-corps)."""
        return (v, u) if mur else (u, v)
    W, Hh = (lp, bp) if mur else (bp, lp)
    fs = _symboles(papier, opt.fs_force or _fs(max(W, Hh) + 70.0))
    bb0 = dict(x1=-W / 2, x2=W / 2, y1=-Hh / 2, y2=Hh / 2)
    s: List[Dict] = [_rect(["pp"], -W / 2, -Hh / 2, W, Hh)]
    polys = [[P(float(p[1]), float(p[0])) for p in r] for r in BI.contours(sec)]     # u = h (y du contour), v = b (x du contour)
    z = a * S2 if jon == "angle" else float(soud.get("renfort") or 0.0) * S2 if jon == "partielle" else 0.0      # (le métal d'une pénétration est sous la section)
    s.append(_poly(["wb"], _decale(polys[0], z)))
    s.append(_poly(["ps"], polys[0]))
    for inn in polys[1:]:
        s.append(_poly(["bo"], inn))
    s.append(_path(["ht"], _hachures_anneaux(polys, max(1.5, 0.22 * fs))))
    vs = [(k - (n - 1) / 2) * ey for k in range(n)]
    for i in (-1, 1):
        for v in vs:
            x, y = P(i * ex / 2, v)
            s.append(_circle(["bo"], x, y, d0 / 2))
            r = d0 / 2 + 0.45 * fs
            s.append(_path(["ax"], [[(x - r, y), (x + r, y)], [(x, y - r), (x, y + r)]]))
    # la charge qui fléchit la platine, dans le sens de e_x, hors de la platine
    if mur:
        _fleche(s, (W / 2 + 1.4 * fs, -1.8 * fs), (W / 2 + 1.4 * fs, 1.8 * fs), "q_v", fs, cote=+1)
    else:
        _fleche(s, (-1.8 * fs, -Hh / 2 - 1.3 * fs), (1.8 * fs, -Hh / 2 - 1.3 * fs), "q_h", fs, cote=+1)
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    if mur:
        _chaine(S, "R", [-bp / 2, -ex / 2, ex / 2, bp / 2], W / 2, lvl=2)
        S.dim(dict(id="ex", side="R", a=-ex / 2, b=ex / 2, o1=W / 2, o2=W / 2, sym="e_x", val=ex, lvl=1))
        S.dim(dict(id="bp", side="R", a=-bp / 2, b=bp / 2, o1=W / 2, o2=W / 2, sym="b_p", val=bp, lvl=1))
        if n > 1:
            _chaine(S, "B", [-lp / 2] + vs + [lp / 2], Hh / 2, lvl=2)
            S.dim(dict(id="ey", side="B", a=vs[0], b=vs[1], o1=Hh / 2, o2=Hh / 2, sym="e_y", val=ey, lvl=1))
        S.dim(dict(id="lp", side="B", a=-lp / 2, b=lp / 2, o1=Hh / 2, o2=Hh / 2, sym="l_p", val=lp, lvl=1))
    else:
        _chaine(S, "B", [-bp / 2, -ex / 2, ex / 2, bp / 2], Hh / 2, lvl=2)
        S.dim(dict(id="ex", side="B", a=-ex / 2, b=ex / 2, o1=Hh / 2, o2=Hh / 2, sym="e_x", val=ex, lvl=1))
        S.dim(dict(id="bp", side="B", a=-bp / 2, b=bp / 2, o1=Hh / 2, o2=Hh / 2, sym="b_p", val=bp, lvl=1))
        if n > 1:
            _chaine(S, "R", [-lp / 2] + vs + [lp / 2], W / 2, lvl=2)
            S.dim(dict(id="ey", side="R", a=vs[0], b=vs[1], o1=W / 2, o2=W / 2, sym="e_y", val=ey, lvl=1))
        S.dim(dict(id="lp", side="R", a=-lp / 2, b=lp / 2, o1=W / 2, o2=W / 2, sym="l_p", val=lp, lvl=1))
    _etendre(S, s, fs)
    S.titrer("T", 0.0, f"Platine {AF.saisie(bp)} × {AF.saisie(lp)} × {AF.saisie(tp)}", f"{2 * n} {pl.get('nom_ancrage') or 'chevilles'}", *(["au mur"] if mur else []))
    return S.finir(s, "Platine en plan : section du montant, bande du cordon, trous des chevilles, e_x, e_y, b_p, l_p")


def _platine_laterale(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La platine latérale vue de FACE (depuis le vide) : la platine l_p × b_p, le montant qui la
    traverse de haut en bas (largeur b), les deux bandes des cordons longitudinaux, les trous des
    chevilles (rangée haute tendue, rangée basse en appui), e_x, e_y, b_p, l_p, le bras z = e_x
    du couple et le bras m de la platine en console, la charge P ⊙ (vers soi) en tête."""
    fx = res["fixation"]
    pl = fx["platine"]
    sec = res["montant"]["section"]
    bp, lp, tp = float(pl["bp"]), float(pl["lp"]), float(pl["tp"])
    ex, ey, n = float(pl["ex"]), float(pl["ey"]), int(pl["n_tendus"])
    b = float(pl.get("b_post") or _dim_sec(sec)[1])
    d0 = float(pl.get("d0") or 14.0)
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a, s_p = _gorge_dessinee(soud)                   # (relecture du 24/12/2026) la soudure CHOISIE ; elle était lue comme un cordon d'angle
    fs = _symboles(papier, opt.fs_force or _fs(max(lp, bp) + 90.0))
    z = a * S2
    bb0 = dict(x1=-lp / 2, x2=lp / 2, y1=-bp / 2 - 1.6 * fs, y2=bp / 2)
    s: List[Dict] = [_rect(["pp"], -lp / 2, -bp / 2, lp, bp)]
    wb = max(b, MIN_VIS * fs)
    s.append(_rect(["wb"], -wb / 2 - z, -bp / 2, wb + 2 * z, bp))                      # les deux bandes des cordons, le long du montant
    pts = _rect_rompu(-wb / 2, -bp / 2 - 1.6 * fs, wb, bp + 1.6 * fs, {"T"}, 0.45 * fs)
    s.append(_poly(["ps"], pts))
    vs = [(k - (n - 1) / 2) * ey for k in range(n)]
    for i in (-1, 1):
        for v in vs:
            x, y = v, i * ex / 2
            s.append(_circle(["bo"], x, y, d0 / 2))
            r = d0 / 2 + 0.45 * fs
            s.append(_path(["ax"], [[(x - r, y), (x + r, y)], [(x, y - r), (x, y + r)]]))
    _normal(s, (0.0, -bp / 2 - 1.1 * fs), True, "P", fs, etiq=(wb / 2 + 1.6 * fs, -bp / 2 - 0.8 * fs))
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    _chaine(S, "T", [-lp / 2] + vs + [lp / 2], -bp / 2, lvl=2)
    if n > 1:
        S.dim(dict(id="ey", side="T", a=vs[-2], b=vs[-1], o1=-bp / 2, o2=-bp / 2, sym="e_y", val=ey, lvl=1))
    S.dim(dict(id="lp", side="T", a=-lp / 2, b=lp / 2, o1=-bp / 2, o2=-bp / 2, sym="l_p", val=lp, lvl=1))
    _chaine(S, "R", [-bp / 2, -ex / 2, ex / 2, bp / 2], lp / 2, lvl=2)
    S.dim(dict(id="ex", side="R", a=-ex / 2, b=ex / 2, o1=lp / 2, o2=lp / 2, sym="e_x", val=ex, lvl=1))
    S.dim(dict(id="bp", side="R", a=-bp / 2, b=bp / 2, o1=lp / 2, o2=lp / 2, sym="b_p", val=bp, lvl=1))
    if pl.get("z", 0) > 0:
        S.dim(dict(id="z", side="L", a=-ex / 2, b=ex / 2, o1=vs[0] if vs else 0.0, o2=vs[0] if vs else 0.0, sym="z", val=pl["z"], lvl=2, calc=True))
    S.tag(wb / 2 + 0.4 * fs, bp / 2 - 0.4 * fs, dict(id="a", sym="s", val=s_p, lvl=1))
    if pl.get("m", 0) > 0 and vs:
        S.dim(dict(id="m", side="B", a=wb / 2 + 0.8 * z, b=vs[n // 2], o1=-ex / 2, o2=-ex / 2, sym="m", val=pl["m"], lvl=2, calc=True))
    S.tag(wb / 2 + z + 0.4 * fs, bp / 2 - 0.4 * fs, dict(id="a", sym="a", val=a, lvl=1))
    _etendre(S, s, fs)
    S.titrer("T", 0.0, f"Platine latérale {AF.saisie(lp)} × {AF.saisie(bp)} × {AF.saisie(tp)}", f"{2 * n} {pl.get('nom_ancrage') or 'chevilles'}", "vue de face")
    return S.finir(s, "Platine latérale vue de face : montant, cordons longitudinaux, trous des chevilles, e_x, e_y, b_p, l_p, z, m")


# ====================================================================== coupe sur la fixation (pied)
def pied(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """Le pied du montant en coupe, à grande échelle : montant coupé, cordons, platine,
    chevilles dans le support, bras de levier m et z, efforts du cas gouvernant."""
    if res["geometrie"].get("systeme") == "mur":
        return _pied_console(res, opt, papier)
    if ((res.get("fixation") or {}).get("platine") or {}).get("mode") == "laterale":
        return _pied_lateral(res, opt, papier)
    sec = res["montant"]["section"]
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ = fx.get("type", "platine")
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a = float(soud.get("a") or 4.0)
    jon = soud.get("jonction", "angle")
    hp, _b = _dim_sec(sec)
    t = float(sec.get("t") or 0.0)
    plein = sec.get("forme") in ("plein_rect", "plein_rond")
    bp = float(pl.get("bp") or 150.0) if typ == "platine" else max(hp + 80.0, 140.0)
    tp = float(pl.get("tp") or 10.0) if typ == "platine" else 10.0
    ex, d = float(pl.get("ex") or 100.0), float(pl.get("d") or 12.0)
    Lv = max(2.2 * hp, 130.0)
    fs = _symboles(papier, opt.fs_force or _fs(max(bp, hp) + 190.0))
    ep = max(2.6 * fs, 90.0)
    z = a * S2 if jon == "angle" else _gorge_dessinee(soud)[1]
    s: List[Dict] = []
    bb0 = dict(x1=-bp / 2, x2=bp / 2, y1=-Lv, y2=tp + ep)
    beton = typ == "platine" and pl.get("As") is None          # chevilles : béton ; boulons ou plat existant : acier
    sup = _rect_rompu(-bp / 2 - 2.2 * fs, tp, bp + 4.4 * fs, ep, {"B", "L", "R"}, 0.5 * fs)
    s.append(_poly(["be" if beton else "pp"], sup)); s.append(_hach(["ht"], sup, 0.55 * fs))
    P = [(-bp / 2, 0.0), (bp / 2, 0.0), (bp / 2, tp), (-bp / 2, tp)]
    s.append(_poly(["pp" if typ == "platine" else "ps"], P)); s.append(_hach(["ht"], P, 0.3 * fs))
    if typ == "platine":
        prof = min(8 * d, 0.85 * ep)
        for sg in (-1, 1):
            x = sg * ex / 2
            s.append(_rect(["tg"], x - d / 2, -0.8 * d, d, tp + 0.8 * d + prof))
            s.append(_rect(["bo"], x - 0.8 * d, -0.8 * d, 1.6 * d, 0.8 * d))
    if plein:
        pts = _rect_rompu(-hp / 2, -Lv, hp, Lv, {"T"}, 0.45 * fs)
        s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.3 * fs))
    else:
        for sg in (-1, 1):
            x0 = sg * hp / 2 - (t if sg > 0 else 0.0)
            pts = _rect_rompu(x0, -Lv, t, Lv, {"T"}, 0.45 * fs)
            s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.25 * fs))
    s.append(_path(["ax"], [[(0.0, -Lv - 0.6 * fs), (0.0, tp + 0.5 * fs)]]))
    for sg in (-1, 1):
        _soudure(s, soud, hp / 2 if plein else t, sg * hp / 2, 0.0, sg, -1, 0.2 * fs)
    cas, V, N, M = _efforts_fixation(res)
    _fleche(s, (-hp / 2 - 4.4 * fs, -Lv + 0.9 * fs), (-hp / 2 - 0.3 * fs, -Lv + 0.9 * fs), "V", fs, cote=+1)
    if N > 0:
        _fleche(s, (0.0, -Lv - 3.4 * fs), (0.0, -Lv - 0.4 * fs), "N", fs, cote=+1)
    elif N < 0:
        _fleche(s, (0.0, -Lv - 0.4 * fs), (0.0, -Lv - 3.4 * fs), "N", fs, cote=+1)
    if M > 0:
        _arc_moment(s, (hp / 2 + 2.4 * fs, -Lv + 1.2 * fs), 1.4 * fs, -1, "M", fs)
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    S.dim(dict(id="hp", side="T", a=-hp / 2, b=hp / 2, o1=-Lv, o2=-Lv, sym="h_p", val=hp, lvl=1))
    if typ == "platine":
        S.dim(dict(id="bp", side="B", a=-bp / 2, b=bp / 2, o1=tp + ep, o2=tp + ep, sym="b_p", val=bp, lvl=1))
        S.dim(dict(id="ex", side="B", a=-ex / 2, b=ex / 2, o1=tp + ep, o2=tp + ep, sym="e_x", val=ex, lvl=2))
        S.dim(dict(id="tp", side="R", a=0.0, b=tp, o1=bp / 2, o2=bp / 2, sym="t_p", val=tp, lvl=1, out="hi"))
        if pl.get("m", 0) > 0:
            S.dim(dict(id="m", side="T", a=-ex / 2, b=-hp / 2 - float(pl.get("deduc") or 0.0), o1=-0.8 * d, o2=-z, sym="m", val=pl["m"], lvl=2, calc=True))
        if pl.get("z", 0) > 0:
            S.dim(dict(id="z", side="T", a=-ex / 2, b=hp / 2, o1=-0.8 * d, o2=-Lv, sym="z", val=pl["z"], lvl=2, calc=True))
    S.tag(hp / 2 + z + 0.5 * fs, -z - 0.2 * fs, dict(id="a", sym="a" if jon == "angle" else "s", val=a if jon == "angle" else z, lvl=1))
    S.efforts(_texte_efforts(cas, V, N, M).split(" · "), 0.0)
    _etendre(S, s, fs)
    S.titrer("T", 0.0, "Coupe sur la fixation", ecrite(sec["nom"]) + (" sur platine" if typ == "platine" else " soudé sur plat"))
    return S.finir(s, "Coupe sur la fixation : montant coupé, cordons, platine, chevilles, bras de levier, efforts")


def _pied_console(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La console au mur en coupe, à grande échelle : mur, platine verticale, chevilles
    horizontales, console coupée, cordons, bras de levier, efforts du cas gouvernant."""
    sec = res["console"]["section"]
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ = fx.get("type", "platine")
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a = float(soud.get("a") or 4.0)
    jon = soud.get("jonction", "angle")
    h_c, _b = _dim_sec(sec)
    t = float(sec.get("t") or 0.0)
    plein = sec.get("forme") in ("plein_rect", "plein_rond")
    bp = float(pl.get("bp") or 150.0) if typ == "platine" else max(h_c + 80.0, 140.0)
    tp = float(pl.get("tp") or 10.0) if typ == "platine" else 10.0
    ex, d = float(pl.get("ex") or 100.0), float(pl.get("d") or 12.0)
    Lv = max(2.2 * h_c, 140.0)
    fs = _symboles(papier, opt.fs_force or _fs(max(bp, 2 * Lv) + 280.0))
    ep = max(2.6 * fs, 90.0)
    z = a * S2 if jon == "angle" else _gorge_dessinee(soud)[1]
    s: List[Dict] = []
    bb0 = dict(x1=-ep, x2=tp + Lv, y1=-bp / 2, y2=bp / 2)
    sup = _rect_rompu(-ep, -bp / 2 - 2.2 * fs, ep, bp + 4.4 * fs, {"T", "B", "L"}, 0.5 * fs)
    s.append(_poly(["be" if typ == "platine" and pl.get("As") is None else "pp"], sup)); s.append(_hach(["ht"], sup, 0.55 * fs))
    P = [(0.0, -bp / 2), (tp, -bp / 2), (tp, bp / 2), (0.0, bp / 2)]
    s.append(_poly(["pp" if typ == "platine" else "ps"], P)); s.append(_hach(["ht"], P, 0.3 * fs))
    if typ == "platine":
        prof = min(8 * d, 0.85 * ep)
        for sg in (-1, 1):
            y = sg * ex / 2
            s.append(_rect(["tg"], -prof, y - d / 2, prof + tp + 0.8 * d, d))
            s.append(_rect(["bo"], tp, y - 0.8 * d, 0.8 * d, 1.6 * d))
    if plein:
        pts = _rect_rompu(tp, -h_c / 2, Lv, h_c, {"R"}, 0.45 * fs)
        s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.3 * fs))
    else:
        for sg in (-1, 1):
            y0 = sg * h_c / 2 - (t if sg > 0 else 0.0)
            pts = _rect_rompu(tp, y0, Lv, t, {"R"}, 0.45 * fs)
            s.append(_poly(["pp"], pts)); s.append(_hach(["ht"], pts, 0.25 * fs))
    s.append(_path(["ax"], [[(-0.5 * fs, 0.0), (tp + Lv + 0.6 * fs, 0.0)]]))
    for sg in (-1, 1):
        _soudure(s, soud, h_c / 2 if plein else t, tp, sg * h_c / 2, +1, sg, 0.2 * fs, True)
    cas, V, N, M = _efforts_fixation(res)
    xe = tp + Lv - 0.9 * fs
    _fleche(s, (xe, -h_c / 2 - 4.4 * fs), (xe, -h_c / 2 - 0.3 * fs), "V", fs, cote=+1)
    if N < 0:
        _fleche(s, (tp + Lv + 0.4 * fs, 0.0), (tp + Lv + 3.4 * fs, 0.0), "N", fs, cote=+1)
    elif N > 0:
        _fleche(s, (tp + Lv + 3.4 * fs, 0.0), (tp + Lv + 0.4 * fs, 0.0), "N", fs, cote=+1)
    if M > 0:
        _arc_moment(s, (tp + Lv - 1.2 * fs, h_c / 2 + 2.4 * fs), 1.4 * fs, +1, "M", fs)
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    S.dim(dict(id="bp", side="L", a=-bp / 2, b=bp / 2, o1=0.0, o2=0.0, sym="b_p", val=bp, lvl=1))
    if typ == "platine":
        S.dim(dict(id="ex", side="L", a=-ex / 2, b=ex / 2, o1=0.0, o2=0.0, sym="e_x", val=ex, lvl=2))
        if pl.get("m", 0) > 0:
            S.dim(dict(id="m", side="L", a=-ex / 2, b=-h_c / 2 - float(pl.get("deduc") or 0.0), o1=-0.8 * d, o2=-z, sym="m", val=pl["m"], lvl=2, calc=True))
        if pl.get("z", 0) > 0:
            S.dim(dict(id="z", side="L", a=-ex / 2, b=h_c / 2, o1=-0.8 * d, o2=tp + Lv - 0.6 * fs, sym="z", val=pl["z"], lvl=2, calc=True))
    S.dim(dict(id="tp", side="T", a=0.0, b=tp, o1=-bp / 2, o2=-bp / 2, sym="t_p", val=tp, lvl=1, out="hi"))
    S.tag(tp + 0.4 * fs, h_c / 2 + z + 1.3 * fs, dict(id="hc", sym="h", val=h_c, lvl=2))
    S.tag(tp + z + 0.5 * fs, -h_c / 2 - z - 0.2 * fs, dict(id="a", sym="a" if jon == "angle" else "s", val=a if jon == "angle" else z, lvl=1))
    S.efforts(_texte_efforts(cas, V, N, M).split(" · "), (tp + Lv) / 2)
    _etendre(S, s, fs)
    S.titrer("T", (tp + Lv) / 2, "Coupe sur la fixation", "console " + ecrite(sec["nom"]) + " au mur")
    return S.finir(s, "Coupe sur la fixation au mur : mur, platine, chevilles, console coupée, cordons, bras de levier, efforts")


def _pied_lateral(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La fixation latérale en COUPE HORIZONTALE, à grande échelle, au niveau de la rangée tendue : la
    dalle (à gauche, son nez en x = 0), la platine contre le nez, la section du montant (h vers le
    vide, b le long de la platine), les deux cordons longitudinaux coupés, les chevilles horizontales
    des colonnes, l_p, e_y, t_p, h, b, le bras m, les efforts du cas gouvernant (V en ⊗)."""
    sec = res["montant"]["section"]
    fx = res.get("fixation") or {}
    pl = fx.get("platine") or {}
    soud = ((fx.get("soudure") or {}).get("cas") or {}).get("params") or {}
    a, s_p = _gorge_dessinee(soud)                   # (relecture du 24/12/2026) la soudure CHOISIE ; elle était lue comme un cordon d'angle
    hp, b = _dim_sec(sec)
    lp, tp = float(pl.get("lp") or 150.0), float(pl.get("tp") or 10.0)
    ey, n, d = float(pl.get("ey") or 100.0), int(pl.get("n_tendus") or 2), float(pl.get("d") or 12.0)
    fs = _symboles(papier, opt.fs_force or _fs(lp + hp + 240.0))
    ep = max(3.0 * fs, 110.0)
    z = a * S2
    s: List[Dict] = []
    bb0 = dict(x1=-ep, x2=tp + hp + 1.5 * fs, y1=-lp / 2, y2=lp / 2)
    sup = _rect_rompu(-ep, -lp / 2 - 2.2 * fs, ep, lp + 4.4 * fs, {"T", "B", "L"}, 0.5 * fs)
    beton = pl.get("As") is None
    s.append(_poly(["be" if beton else "pp"], sup)); s.append(_hach(["ht"], sup, 0.55 * fs))
    P = [(0.0, -lp / 2), (tp, -lp / 2), (tp, lp / 2), (0.0, lp / 2)]
    s.append(_poly(["pp"], P)); s.append(_hach(["ht"], P, 0.3 * fs))
    xs = [(k - (n - 1) / 2) * ey for k in range(n)]
    prof = min(8 * d, 0.85 * ep)
    for y in xs:
        s.append(_rect(["tg"], -prof, y - d / 2, prof + tp + 0.8 * d, d))
        s.append(_rect(["bo"], tp, y - 0.8 * d, 0.8 * d, 1.6 * d))
    _coupe_section(s, sec, tp + hp / 2, 0.0, max(1.5, 0.22 * fs), h_vertical=False)
    for sg in (-1, 1):
        _soudure(s, soud, float(sec["t"]) if BI.est_creux(sec) else b / 2, tp, sg * b / 2, +1, sg, 0.2 * fs, True)
    s.append(_path(["ax"], [[(-0.5 * fs, 0.0), (tp + hp + 1.0 * fs, 0.0)]]))
    cas, V, N, M = _efforts_fixation(res)
    xe = tp + hp + 0.5 * fs
    if N < 0:
        _fleche(s, (xe + 0.2 * fs, 0.0), (xe + 3.4 * fs, 0.0), "P", fs, cote=+1)
    if V > 0:                                                          # le cisaillement vertical traverse la coupe horizontale : ⊗ (vers le fond)
        _normal(s, (tp + hp / 2, -b / 2 - 2.2 * fs), False, "V", fs, etiq=(tp + hp / 2 + 1.5 * fs, -b / 2 - 2.0 * fs))
    if M > 0:
        _arc_moment(s, (xe + 1.0 * fs, b / 2 + 2.6 * fs), 1.4 * fs, +1, "M", fs)
    S = _Feuille(_bb(bb0, s, fs), fs, opt, papier)
    S.dim(dict(id="lp", side="L", a=-lp / 2, b=lp / 2, o1=0.0, o2=0.0, sym="l_p", val=lp, lvl=1))
    if n > 1:
        S.dim(dict(id="ey", side="L", a=xs[-2], b=xs[-1], o1=0.0, o2=0.0, sym="e_y", val=ey, lvl=2))
    S.tag(tp + 0.5 * fs, -b / 2 - 0.2 * fs, dict(id="a", sym="s", val=s_p, lvl=1))
    if pl.get("m", 0) > 0:
        S.dim(dict(id="m", side="R", a=b / 2 + 0.8 * z, b=xs[n // 2], o1=tp + 0.8 * d, o2=tp, sym="m", val=pl["m"], lvl=2, calc=True))
    S.dim(dict(id="tp", side="T", a=0.0, b=tp, o1=-lp / 2, o2=-lp / 2, sym="t_p", val=tp, lvl=1, out="hi"))
    S.dim(dict(id="hp", side="T", a=tp, b=tp + hp, o1=-b / 2, o2=-b / 2, sym="h", val=hp, lvl=2))
    S.tag(tp + hp + 0.4 * fs, -b / 2 - 0.2 * fs, dict(id="b", sym="b", val=b, lvl=2))
    S.tag(tp + z + 0.5 * fs, -b / 2 - z - 0.2 * fs, dict(id="a", sym="a", val=a, lvl=1))
    S.efforts(_texte_efforts(cas, V, N, M).replace("(traction)", "(arrachement P)").split(" · "), (tp + hp) / 2)
    _etendre(S, s, fs)
    S.titrer("T", (tp + hp) / 2, "Coupe horizontale sur la fixation", ecrite(sec["nom"]) + " sur platine latérale")
    return S.finir(s, "Coupe horizontale sur la fixation latérale : dalle, platine, section du montant, cordons coupés, chevilles, bras m, efforts")


# ====================================================================== section
def _poser(P: "PL.Placeur", candidats, boite_de, taille: float, texte: str):
    """Le premier candidat dont la boîte (``boite_de(candidat)``) est LIBRE, pris ; None sans place libre."""
    for c in candidats:
        b = boite_de(c)
        if P.libre(b, taille):
            P.occuper(b, taille, texte)
            return c, b
    return None


def _union(a: "PL.Boite", b: "PL.Boite") -> "PL.Boite":
    return PL.Boite(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))


def section(res: Dict, opt: Options, papier: Optional[Papier] = None) -> Dessin:
    """La section de l'élément principal, à l'échelle : contour du catalogue, hachures de la
    matière, axes y-y et z-z, la direction de la charge horizontale (selon h), les cotes."""
    sec = res.get("section_montant") or {}
    if not sec:
        return Dessin((0, 0, 100, 60), [], [], [], "section", 6.0)
    rings = BI.contours(sec)
    pts_all = [(float(p[0]), float(p[1])) for ring in rings for p in ring]
    xs, ys = [p[0] for p in pts_all], [p[1] for p in pts_all]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    bb0 = dict(x1=min(xs) - 0.4 * w - 10, x2=max(xs) + 0.4 * w + 10, y1=-max(ys) - 0.4 * h - 10, y2=-min(ys) + 0.4 * h + 10)
    fs = _symboles(papier, opt.fs_force or _fs(bb0["x2"] - bb0["x1"]))
    s: List[Dict] = []
    polys = [[(float(p[0]), -float(p[1])) for p in r] for r in rings]
    s.append(_poly(["pp"], polys[0]))
    for inn in polys[1:]:
        s.append(_poly(["bo"], inn))
    s.append(_path(["ht"], _hachures_anneaux(polys, 0.45 * fs)))
    xa0, xa1 = min(xs) - 0.3 * w, max(xs) + 0.3 * w
    ya0, ya1 = -max(ys) - 0.3 * h, -min(ys) + 0.3 * h
    axes = _path(["ax"], [[(xa0, 0), (xa1, 0)], [(0, ya0), (0, ya1)]])
    s.append(axes)
    mur = res["geometrie"].get("systeme") == "mur"
    _fleche(s, (0.0, ya1 + 2.6 * fs), (0.0, ya1 + 0.3 * fs), "q_v" if mur else ("q_h" if res["geometrie"].get("sans_montant") else "P₁"), fs, cote=+1)
    # (lot DH, étape 4, P9 — K1.5, décision du bureau du 19/12/2026) le nom des axes et l'étiquette de l'épaisseur sur une
    # place LIBRE (``rdm/placement.py``), à leur taille finale ``T`` : « z » au bout de son axe, l'étiquette « t » contre
    # la paroi, puis « y » au bout du sien — au-dessous, sinon au-dessus. Avant, « y » se posait toujours sous le bout de son
    # axe, collé à « t 3 » et caché par son fond (555 fautes dans les notes).
    T = fs if papier is None else papier.t
    P = _placeur(T, papier)
    _occuper(P, [p for p in s if p is not axes], T)       # (le nom d'un axe se pose au bout de son trait)
    poses = []
    for txt, cands in (("z", [(0.0, ya0 - 0.35 * fs, "middle"), (0.6 * fs, ya0 + 0.6 * T, "start"), (-0.6 * fs, ya0 + 0.6 * T, "end")]),):
        pl = P.placer(txt, T, cands, gras=True) or PL.Place(txt, T, *cands[0], PL.boite(*cands[0][:2], txt, T, cands[0][2], P.largeur, True))
        s.append(_text(["tx2"], pl.x, pl.y, txt, fs, pl.ancre))
        poses.append(pl.boite)
    d = sec["dims"]
    tag = None
    if "t" in d:
        txt_t = "t " + _cote(d["t"])
        tw_t = len(txt_t) * fs * 0.56 if papier is None else P.largeur(txt_t, T, True)      # (celle de l'étiquette : ``S.tw``)

        def boite_tag(c):
            x0, yb = c
            xc = x0 + tw_t / 2 + 0.3 * fs
            return _union(PL.Boite(x0, yb - 1.05 * fs, x0 + tw_t + 0.6 * fs, yb + 0.37 * fs),
                          PL.boite(xc, yb, txt_t, T, "middle", P.largeur, True))
        y_bas, y_haut = -min(ys), -max(ys)
        hauteurs = [y_bas * 0.5] + [y_bas * 0.5 + k * 0.5 * T for k in range(1, 12) if y_bas * 0.5 + k * 0.5 * T <= y_bas + 0.6 * T]
        hauteurs += [y_haut * 0.5 - k * 0.5 * T for k in range(0, 12) if y_haut * 0.5 - k * 0.5 * T >= y_haut - 0.6 * T]
        cands_t = [(max(xs) + 0.3 * fs + k * 0.8 * T, yb) for k in range(0, 4) for yb in hauteurs]
        tag = _poser(P, cands_t, boite_tag, T, txt_t)
        if tag is None:                                    # (jamais dans le catalogue : la première place, plus loin)
            tag = ((max(xs) + 0.3 * fs + 4 * T, y_bas * 0.5), boite_tag((max(xs) + 0.3 * fs + 4 * T, y_bas * 0.5)))
        poses.append(tag[1])
    cands_y = ([(xa1 + 0.55 * fs, 0.34 * fs, "middle"), (xa1 + 0.55 * fs, -0.45 * T, "middle")]
               + [(xa1 + 0.55 * fs + k * 0.6 * T, yb, "middle") for k in range(1, 6) for yb in (0.34 * fs + 0.1 * T, -0.45 * T)])
    pl = P.placer("y", T, cands_y, gras=True) or PL.Place("y", T, *cands_y[-1], PL.boite(*cands_y[-1][:2], "y", T, "middle", P.largeur, True))
    s.append(_text(["tx2"], pl.x, pl.y, "y", fs, pl.ancre))
    poses.append(pl.boite)
    S = _Feuille(_etendre_boites(_bb(bb0, s, fs), poses, 0.3 * T), fs, opt, papier)
    if sec["forme"] in ("creux_rond", "plein_rond"):
        S.dim(dict(id="d", side="T", a=min(xs), b=max(xs), o1=-max(ys), o2=-max(ys), sym="Ø", val=d["d"], lvl=1))
    else:
        S.dim(dict(id="b", side="T", a=min(xs), b=max(xs), o1=-max(ys), o2=-max(ys), sym="b", val=d["b"], lvl=1))
        S.dim(dict(id="h", side="L", a=-max(ys), b=-min(ys), o1=min(xs), o2=min(xs), sym="h", val=d["h"], lvl=1))
    if tag is not None:
        S.tag(tag[0][0], tag[0][1], dict(id="t", sym="t", val=d["t"], lvl=1))
    _etendre(S, s, fs)
    S.titrer("B", 0.0, ecrite(sec["nom"]), F(sec["masse"], 2) + " kg/m")
    return S.finir(s, "Section de l'élément principal : contour, axes y-y et z-z, direction de la charge")


# ====================================================================== l'entrée
VUES = (("elevation", "Élévation", elevation), ("coupe", "Coupe A-A", coupe), ("plan", "Vue en plan", plan),
        ("platine", "Platine en plan", platine), ("pied", "Coupe sur la fixation", pied), ("section", "Section", section))


def vues(res: Dict, opt: Optional[Options] = None) -> List[Tuple[str, str, Dessin]]:
    """Les vues d'un résultat : [(clé, titre, Dessin)] — aucune sur un refus (géométrie, section
    de la main courante ou de l'élément principal) ; sans platine en plan si le montant n'est
    pas sur platine boulonnée, sans coupe sur la fixation s'il est scellé."""
    geo = res.get("geometrie") or {}
    sans_montant = not geo.get("montants") and bool(geo.get("travees")) and res.get("lisse") is not None
    if not res.get("lisse") or not res.get("section_montant") or not (res.get("montant") or res.get("console") or sans_montant):
        return []
    opt = opt or options_schemas()
    typ_fix = (res.get("fixation") or {}).get("type")
    n_tr = sum(1 for e in geo.get("entraxes", []) if e)
    out = []
    for cle, titre, fn in VUES:
        if cle in ("platine", "pied") and sans_montant:
            continue
        if cle == "platine" and typ_fix not in ("platine", "laterale"):
            continue
        if cle == "pied" and typ_fix == "scellee":
            continue
        if cle == "elevation" and n_tr > 1:
            titre = "Élévation développée"
        if typ_fix == "laterale" and geo.get("systeme") == "montants":
            titre = {"platine": "Platine latérale (vue de face)", "pied": "Coupe horizontale sur la fixation"}.get(cle, titre)
        out.append((cle, titre, fn(res, opt)))
    return out


def svg(dessin: Dessin, identifiant: str = "gc") -> str:
    return vers_svg(dessin, PALETTE, "100%", identifiant)
