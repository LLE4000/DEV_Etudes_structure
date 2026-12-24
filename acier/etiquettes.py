# -*- coding: utf-8 -*-
"""LE RANGEMENT DES ÉTIQUETTES d'un dessin du kit (lot DH, étape 5, E2 ; corrections K1.2 et K1.4 du plan) : UNE passe, pour
toutes les vues que le kit de dessin des assemblages fait (``Dessin`` : la cornière, les assemblages, le garde-corps, les
soudures), à l'écran comme dans les notes.

LE DÉFAUT. Chaque schéma posait ses étiquettes une à une, à leur place d'écran, sans les connaître toutes ; la note
grandissait ensuite les plus petites (« Ø16 · n = 3 », « AN », les numéros : jamais sous 6 pt) APRÈS les avoir posées ; et une
pièce peinte après une étiquette la recouvrait (« 8×Ø22 » sous la platine hachurée). D'où « R = 35 kN » posé sur « aile
horizontale rabattue », « r = 6 » qui cachait la moitié de « dy = 2 », « T = 25 kN » sur « m = 56 ».

LA PASSE (``ranger``), sur le dessin FINI, quand son échelle d'impression est connue :
1. les tailles FINALES d'abord : aucun texte sous ``taille_min`` (unités du dessin) ;
2. les FORMES, puis les étiquettes : rien ne se peint plus par-dessus un texte ;
3. les étiquettes rangées ENSEMBLE par la règle commune (``rdm/placement.py``) : les cotes de la feuille, déjà en files,
   gardent leur place ; les autres gardent la leur si elle est libre, sinon elles vont à la place libre la moins chère — près
   de la leur, dans la vue, sans couvrir une flèche d'effort ni un repère, le long de sa ligne pour une cote —, reliées à
   leur point d'origine par un trait fin quand elles s'en écartent. Un schéma peut dire les places qu'il préfère :
   ``places`` = [(x, y)], sur le groupe de l'étiquette ;
4. sans place : la LÉGENDE, sous la vue (``legender``) — une ligne de texte, à la taille du dessin, dans la boîte de la vue :
   elle compte dans la hauteur de la figure. Jamais une place prise, jamais une étiquette perdue.

``largeur(texte, taille, gras)`` : la mesure de l'appelant (la note : Carlito ; l'écran : son estimation prudente) ; ``pt`` :
les points imprimés d'une unité du dessin (0,5 pt sépare deux textes l'un sur l'autre). ``chevauchements`` compte ce qui se
touche encore, par la même règle : les suites exigent zéro.

Bibliothèque standard ; aucun moteur : une primitive entre, une primitive sort, aucune valeur n'est lue ni recalculée."""
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from acier.assemblages.poutre_poutre.doubles_cornieres.schemas import _group, _path, _text, style_prim
from rdm import placement as PL

Largeur = Callable[[str, float, bool], float]

RAYON = 9.0               # (corps) jusqu'où une étiquette sans place cherche la sienne
PAS_X, PAS_Y = 0.5, 0.4   # (corps) le pas de la recherche
ECART_LIEN = 0.55         # (corps) au-delà de cet écart entre l'ancienne et la nouvelle place, un trait les relie
MARGE_VUE = 0.12          # (corps) le blanc gardé entre une étiquette déplacée et le bord de la vue
LIGNE_LEGENDE = 1.22      # (corps) d'une ligne de légende à la suivante
# ce qu'il en coûte (en corps de déplacement) de couvrir une forme : les efforts et les repères d'abord, puis ce qui cote,
# puis les contours ; une hachure, un fond, un trait d'axe se couvrent sans perte
POIDS = {"fz": 4.0, "fzh": 5.0, "fzd": 2.5, "fc": 4.0, "fch": 5.0, "fcp": 5.0, "gv": 5.0, "gvd": 5.0, "pt": 5.0, "mkg": 2.0,
         "dln": 2.5, "sc": 1.5, "an": 1.5, "lv": 1.5, "bs": 2.0, "bsp": 3.0, "bo": 1.6, "bw": 0.8, "wst": 3.0, "wsy": 2.0,
         "ext": 0.5, "ax": 0.4, "tg": 0.6, "pp": 0.5, "ps": 0.6, "co": 0.8, "wb": 3.0, "env": 1.5, "ctr": 0.8, "mz": 0.0}
FORT = 2.5                # une étiquette qui couvre autant s'en écarte (``efforts``) : une flèche, un repère, un cordon, trois traits
COUT_LIEN = 1.2           # un trait de renvoi se paie : une place qui touche l'ancienne vaut mieux
COUT_CROISE = 3.0         # un trait de renvoi qui traverse une autre étiquette


# ====================================================================== les étiquettes d'une scène
@dataclass
class Etiquette:
    """Une étiquette d'une scène : sa primitive (un texte, ou un groupe transformé qui en porte), les groupes qui
    l'enveloppaient (du dehors au dedans : leurs classes, leur ``sel``), son point, ses boîtes RELATIVES à ce point."""
    prim: Dict
    parents: Tuple[Dict, ...]
    x: float
    y: float
    textes: List[Tuple["PL.Boite", float, str]]
    fond: Optional["PL.Boite"]
    rang: int
    ordre: int
    cote: Optional[str] = None                 # « H » ou « V » : l'étiquette d'une cote, le long de sa ligne

    def boites(self, x: float, y: float):
        return [(_decaler(b, x, y), t, s) for b, t, s in self.textes]

    def halo(self, x: float, y: float):
        return None if self.fond is None else _decaler(self.fond, x, y)

    @property
    def texte(self) -> str:
        return " ".join(s for _b, _t, s in self.textes)

    @property
    def corps(self) -> float:
        return max(t for _b, t, _s in self.textes)


@dataclass
class Bilan:
    """Ce que la passe a fait : les étiquettes déplacées [(texte, déplacement en corps)], les refusées [texte] ; ``places`` :
    où sont allées les déplacées, par primitive ({id: (x, y)}) ; ``liens`` : les traits qui les relient à leur point."""
    deplacees: List[Tuple[str, float]] = field(default_factory=list)
    refus: List[str] = field(default_factory=list)
    places: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    liens: List[Dict] = field(default_factory=list)


def _decaler(b: "PL.Boite", x: float, y: float) -> "PL.Boite":
    return PL.Boite(b.x0 + x, b.y0 + y, b.x1 + x, b.y1 + y)


def _tourner(b: "PL.Boite") -> "PL.Boite":
    """La boîte d'un texte tourné de −90° (il se lit de bas en haut) autour de son point."""
    return PL.Boite(b.y0, -b.x1, b.y1, -b.x0)


def _union(boites: Sequence["PL.Boite"]) -> "PL.Boite":
    return PL.Boite(min(b.x0 for b in boites), min(b.y0 for b in boites), max(b.x1 for b in boites), max(b.y1 for b in boites))


def _gras(prim: Dict, ctx: Sequence[str]) -> bool:
    return bool(style_prim(prim, ctx).get("bold"))


def _boite_texte(t: Dict, ctx: Sequence[str], largeur: Largeur) -> Optional["PL.Boite"]:
    """La boîte d'un texte autour de SON point (0, 0) — celui du groupe quand il n'en a pas."""
    if not str(t.get("txt") or "").strip():
        return None
    ancre = t.get("anchor") if t.get("x") is not None and t.get("anchor") in PL.ANCRES else "middle"
    if t.get("x") is not None and t.get("anchor") is None:
        ancre = "start"
    return PL.boite(t.get("x") or 0.0, t.get("y") or 0.0, t["txt"], float(t["size"]), ancre, largeur, _gras(t, ctx))


def _porte_texte(p: Dict) -> bool:
    return any(e.get("t") == "text" or (e.get("t") == "g" and _porte_texte(e)) for e in p.get("enfants") or ())


def _lire(prims: Sequence[Dict], largeur: Largeur, parents: Tuple[Dict, ...], ctx: Tuple[str, ...], base: int,
          formes: List, etiquettes: List[Etiquette]):
    """Sépare une liste de primitives : ses formes (dans leur ordre, sous leurs groupes) et ses étiquettes."""
    for p in prims:
        if p.get("t") == "text":
            b = _boite_texte(dict(p, x=0.0, y=0.0), ctx, largeur) if p.get("x") is not None else None
            if b is None:
                continue
            etiquettes.append(Etiquette(p, parents, float(p["x"]), float(p["y"]), [(b, float(p["size"]), p["txt"])], None,
                                        int(p.get("rang", base + (0 if "tx" in p["cls"] or "tx2" in p["cls"] else 1))),
                                        len(etiquettes)))
        elif p.get("t") == "g" and "x" in p and _porte_texte(p):
            sous = ctx + tuple(p["cls"])
            textes, fond = [], None
            for e in p["enfants"]:
                if e.get("t") == "text":
                    b = _boite_texte(e, sous, largeur)
                    if b is not None:
                        textes.append((b, float(e["size"]), e["txt"]))
                elif e.get("t") == "rect":
                    fond = PL.Boite(e["x"], e["y"], e["x"] + e["w"], e["y"] + e["h"])
                elif e.get("t") == "circle":
                    fond = PL.Boite(e["cx"] - e["r"], e["cy"] - e["r"], e["cx"] + e["r"], e["cy"] + e["r"])
            if not textes:
                continue
            if p.get("rot"):
                textes = [(_tourner(b), t, s) for b, t, s in textes]
                fond = _tourner(fond) if fond is not None else None
            rang = p.get("rang")
            if rang is None:
                rang = base + (0 if "scg" in p["cls"] else 1)
            etiquettes.append(Etiquette(p, parents, float(p["x"]), float(p["y"]), textes, fond, int(rang), len(etiquettes)))
        elif p.get("t") == "g":
            # un groupe sans transformation : ses formes restent ensemble sous lui, ses étiquettes en sortent
            dedans: List[Dict] = []
            n = len(etiquettes)
            _lire(p["enfants"], largeur, parents + (p,), ctx + tuple(p["cls"]), base, dedans, etiquettes)
            if dedans:
                formes.append(dict(p, enfants=dedans))
            if "dm" in p["cls"]:
                lignes = [e for e in p["enfants"] if e.get("t") == "path"]
                for e in etiquettes[n:]:
                    if lignes:                              # une cote : son étiquette glisse le long de sa ligne
                        e.cote = "V" if e.prim.get("rot") else "H"
                        if e.prim.get("rang") is None:
                            e.rang = base + (0 if base == 0 else 3)
                    elif e.prim.get("rang") is None:        # une étiquette seule (« a 4 ») : la plus libre
                        e.rang = base + 2
        else:
            formes.append(p)


def _tailles(p: Dict, taille_min: float) -> Dict:
    """``p`` dont aucun texte n'est plus petit que ``taille_min``."""
    if p.get("t") == "text" and p.get("size") and p["size"] < taille_min:
        return dict(p, size=taille_min)
    if p.get("t") == "g" and p.get("enfants"):
        return dict(p, enfants=[_tailles(e, taille_min) for e in p["enfants"]])
    return p


def _ajuster_fonds(p: Dict, largeur: Largeur, ctx: Tuple[str, ...] = ()) -> Dict:
    """Le halo de chaque étiquette à la mesure de SON texte (la police de la note, à sa taille finale) : le kit le fait à
    0,56 corps par signe — trop large, il cachait le dessin —, et le numéro d'une pastille grandi la débordait."""
    if p.get("t") != "g":
        return p
    sous = ctx + tuple(p["cls"])
    enfants = [_ajuster_fonds(e, largeur, sous) for e in p.get("enfants") or ()]
    if "x" in p:
        textes = [e for e in enfants if e.get("t") == "text" and str(e.get("txt") or "").strip()]
        if len(textes) == 1 and textes[0].get("x") is None:
            t = textes[0]
            w, T = largeur(t["txt"], t["size"], _gras(t, sous)), t["size"]
            for i, e in enumerate(enfants):
                if e.get("t") == "rect" and "hit" in e["cls"]:
                    enfants[i] = dict(e, x=-w / 2 - 0.22 * T, y=-0.88 * T, w=w + 0.44 * T, h=1.16 * T)
                elif e.get("t") == "circle":
                    r = max(e["r"], 0.5 * math.hypot(w, 0.62 * T) + 0.12 * T)
                    enfants[i] = dict(e, r=r, cy=-0.31 * T if e["cy"] < 0 else e["cy"])
    return dict(p, enfants=enfants)


def grandir(prims: Sequence[Dict], largeur: Largeur, taille_min: float = 0.0) -> List[Dict]:
    """Les primitives à leur taille FINALE : aucun texte sous ``taille_min``, chaque halo à la mesure de son texte."""
    return [_ajuster_fonds(_tailles(p, taille_min) if taille_min > 0 else p, largeur) for p in prims]


def serrer(dessin, largeur: Largeur, taille_min: float = 0.0, marge: float = 0.18):
    """Le dessin aux tailles FINALES (``grandir``), sa boîte serrée contre ses formes et ses textes : la vue s'imprime plus
    grand que dans la boîte que l'écran lui donne, qui compte ses textes à une largeur estimée."""
    corps, cotes = grandir(dessin.corps, largeur, taille_min), grandir(dessin.cotes, largeur, taille_min)
    b = etendue(corps + cotes, largeur)
    m = marge * max(taille_min, dessin.fs)
    return replace(dessin, viewbox=(b.x0 - m, b.y0 - m, b.x1 - b.x0 + 2 * m, b.y1 - b.y0 + 2 * m), corps=corps, cotes=cotes)


# ====================================================================== les formes, comme obstacles
def _obstacles(prims: Sequence[Dict], ox: float = 0.0, oy: float = 0.0):
    """Ce que les formes occupent : [(poids, boîte, segments)] — une forme pleine et petite (une pointe, un cercle) par sa
    boîte, un trait par ses segments ; une grande pièce, par son contour seul (une étiquette se pose dedans)."""
    out = []
    for p in prims:
        t = p.get("t")
        if t == "g":
            dx, dy = (p["x"], p["y"]) if "x" in p else (0.0, 0.0)
            out += _obstacles(p["enfants"], ox + dx, oy + dy)
            continue
        poids = max((POIDS.get(c, 0.0) for c in p.get("cls") or ()), default=0.0)
        if poids <= 0:
            continue
        if t == "circle":
            out.append((poids, PL.Boite(ox + p["cx"] - p["r"], oy + p["cy"] - p["r"], ox + p["cx"] + p["r"], oy + p["cy"] + p["r"]), None))
            continue
        if t == "rect":
            x0, y0, x1, y1 = p["x"], p["y"], p["x"] + p["w"], p["y"] + p["h"]
            lignes = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
        elif t == "poly":
            lignes = [list(p["pts"]) + [p["pts"][0]]]
        elif t == "path":
            lignes = p["lignes"]
        else:
            continue
        for ln in lignes:
            if len(ln) < 2:
                continue
            xs, ys = [ox + q[0] for q in ln], [oy + q[1] for q in ln]
            b = PL.Boite(min(xs), min(ys), max(xs), max(ys))
            if "fzh" in p["cls"] or "fch" in p["cls"]:
                out.append((poids, b, None))
            else:
                out.append((poids, b, list(zip(xs, ys))))
    return out


def _coupe(b: "PL.Boite", p, q) -> bool:
    """Le segment pq traverse-t-il la boîte ? (Liang–Barsky)"""
    (x0, y0), (x1, y1) = p, q
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for d, a in ((-dx, x0 - b.x0), (dx, b.x1 - x0), (-dy, y0 - b.y0), (dy, b.y1 - y0)):
        if d == 0:
            if a < 0:
                return False
        else:
            r = a / d
            if d < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return False
    return True


def _recouvre(a: "PL.Boite", b: "PL.Boite", jeu: float = 0.0) -> bool:
    return min(a.x1, b.x1) - max(a.x0, b.x0) > jeu and min(a.y1, b.y1) - max(a.y0, b.y0) > jeu


def _couvert(b: "PL.Boite", obstacles) -> float:
    c = 0.0
    for poids, o, segs in obstacles:
        if not (o.x0 < b.x1 and o.x1 > b.x0 and o.y0 < b.y1 and o.y1 > b.y0) and not (
                segs is not None and o.x0 <= b.x1 and o.x1 >= b.x0 and o.y0 <= b.y1 and o.y1 >= b.y0):
            continue
        if segs is None or any(_coupe(b, p, q) for p, q in zip(segs, segs[1:])):
            c += poids
    return c


# ====================================================================== la passe
class _Vue:
    """Les étiquettes d'une vue posées une à une : ce qui est posé (textes et halos), ce que gêne une place."""

    def __init__(self, largeur: Largeur, pt: float):
        self.largeur, self.pt = largeur, pt
        self.poses: List[Tuple[Etiquette, List, Optional["PL.Boite"]]] = []

    def gene(self, e: Etiquette, x: float, y: float) -> Optional[Etiquette]:
        """La première étiquette posée que ``e`` toucherait en (x, y) : leurs textes trop proches (la règle), ou le halo de
        l'une sur le texte de l'autre."""
        bs, h = e.boites(x, y), e.halo(x, y)
        tout = _union([b for b, _t, _s in bs] + ([h] if h is not None else []))
        m = 0.6 * e.corps
        for f, cs, g in self.poses:
            for c, tc, _s in cs:
                if not (c.x0 < tout.x1 + m and c.x1 > tout.x0 - m and c.y0 < tout.y1 + m and c.y1 > tout.y0 - m):
                    continue
                if h is not None and _recouvre(h, c, 0.02 * tc):
                    return f
                if any(PL.gene(b, t, c, tc, self.pt) for b, t, _s2 in bs):
                    return f
            if g is not None and any(_recouvre(g, b, 0.02 * t) for b, t, _s in bs):
                return f
        return None

    def poser(self, e: Etiquette, x: float, y: float):
        e.x, e.y = x, y
        self.poses.append((e, e.boites(x, y), e.halo(x, y)))


def _candidats(e: Etiquette):
    """Les places d'une étiquette gênée, [(coût du déplacement, x, y)], par coût croissant : celles que le schéma préfère
    (``places``), puis une grille autour de la sienne ; l'étiquette d'une cote glisse d'abord le long de sa ligne."""
    T = e.corps
    out = [(0.25 * (k + 1), float(x), float(y)) for k, (x, y) in enumerate(e.prim.get("places") or ())]
    nx, ny = int(RAYON / PAS_X), int(RAYON / PAS_Y)
    for i in range(-nx, nx + 1):
        for j in range(-ny, ny + 1):
            if i == 0 and j == 0:
                continue
            dx, dy = i * PAS_X, j * PAS_Y
            d = math.hypot(dx, dy)
            if d > RAYON:
                continue
            if e.cote == "H":
                d = math.hypot(0.45 * dx, dy) if j == 0 else d + 0.3
            elif e.cote == "V":
                d = math.hypot(dx, 0.45 * dy) if i == 0 else d + 0.3
            out.append((d, e.x + dx * T, e.y + dy * T))
    out.sort(key=lambda c: c[0])
    return out


def _ecart(a: "PL.Boite", b: "PL.Boite") -> float:
    dx = max(0.0, max(a.x0, b.x0) - min(a.x1, b.x1))
    dy = max(0.0, max(a.y0, b.y0) - min(a.y1, b.y1))
    return math.hypot(dx, dy)


def _lien(de: "PL.Boite", vers: "PL.Boite"):
    """Le trait qui relie l'ancienne place (son centre) au bord de la nouvelle."""
    cx, cy = (de.x0 + de.x1) / 2, (de.y0 + de.y1) / 2
    px, py = min(max(cx, vers.x0), vers.x1), min(max(cy, vers.y0), vers.y1)
    return [(cx, cy), (px, py)]


def _chercher(vue: _Vue, e: Etiquette, bord: "PL.Boite", obstacles, depart: Optional[float] = None):
    """(x, y, trait) : la place la moins chère de ``e``, ou None ; ``depart`` : ce que coûte la sienne, quand elle y est libre
    mais couvre un effort — elle n'en bouge que pour mieux."""
    T = e.corps
    origine = _union([b for b, _t, _s in e.boites(e.x, e.y)])
    autres = [c for _f, cs, _h in vue.poses for c, _t, _s in cs]
    meilleur = None if depart is None else (depart, e.x, e.y, None)
    sans_lien = e.prim.get("t") == "text"
    for cout, x, y in _candidats(e):
        if meilleur is not None and cout >= meilleur[0]:
            break
        b = _union([c for c, _t, _s in e.boites(x, y)])
        h = e.halo(x, y)
        large = _union([b, h]) if h is not None else b
        if large.x0 < bord.x0 or large.y0 < bord.y0 or large.x1 > bord.x1 or large.y1 > bord.y1:
            continue
        if vue.gene(e, x, y) is not None:
            continue
        total = cout + _couvert(b, obstacles)
        trait = None
        if not sans_lien and _ecart(origine, b) > ECART_LIEN * T:
            trait = _lien(origine, b)
            total += COUT_LIEN + COUT_CROISE * sum(1 for c in autres if _coupe(c, *trait))
        if meilleur is None or total < meilleur[0]:
            meilleur = (total, x, y, trait)
    return None if meilleur is None else meilleur[1:]


def _envelopper(e: Etiquette) -> Dict:
    """L'étiquette à sa place, sous les groupes qui la portaient (leurs classes font son style, leur ``sel`` la rend
    cliquable à l'écran)."""
    p = dict(e.prim, x=e.x, y=e.y)
    for g in reversed(e.parents):
        p = dict({k: v for k, v in g.items() if k != "enfants"}, enfants=[p])
    return p


def disposer(dessin, largeur: Largeur, pt: float, taille_min: float = 0.0, ajuster: bool = False, efforts: bool = False):
    """(le dessin rangé, son ``Bilan``) : voir l'en-tête du module. ``ajuster`` : le halo de chaque étiquette refait à la
    mesure de son texte (la note, dont la largeur est celle de la police) ; à l'écran, le halo du kit est gardé. ``efforts`` :
    une étiquette libre qui couvrirait une flèche d'effort, un repère ou un cordon s'en écarte aussi, quand une place vaut mieux."""
    corps, cotes = list(dessin.corps), list(dessin.cotes)
    if ajuster:
        corps, cotes = grandir(corps, largeur, taille_min), grandir(cotes, largeur, taille_min)
    elif taille_min > 0:
        corps, cotes = [_tailles(p, taille_min) for p in corps], [_tailles(p, taille_min) for p in cotes]
    formes: List[Dict] = []
    formes_cotes: List[Dict] = []
    etiquettes: List[Etiquette] = []
    _lire(cotes, largeur, (), (), 0, formes_cotes, etiquettes)
    _lire(corps, largeur, (), (), 4, formes, etiquettes)
    obstacles = _obstacles(formes) + _obstacles(formes_cotes)
    vx, vy, vw, vh = dessin.viewbox
    vue, bilan, attente = _Vue(largeur, pt), Bilan(), []
    traits = bilan.liens
    for e in sorted(etiquettes, key=lambda e: (e.rang, e.ordre)):
        couvre = _couvert(_union([b for b, _t, _s in e.boites(e.x, e.y)]), obstacles) if efforts and "scg" not in e.prim["cls"] else 0.0
        if vue.gene(e, e.x, e.y) is not None:
            attente.append((e, None))
        elif couvre >= FORT:
            attente.append((e, couvre))
        else:
            vue.poser(e, e.x, e.y)
    for e, depart in attente:
        m = MARGE_VUE * e.corps
        bord = PL.Boite(vx + m, vy + m, vx + vw - m, vy + vh - m)
        x0, y0 = e.x, e.y
        trouve = _chercher(vue, e, bord, obstacles, depart if depart is not None and vue.gene(e, x0, y0) is None else None)
        if trouve is None:
            bilan.refus.append(e.texte)
            continue
        x, y, trait = trouve
        vue.poser(e, x, y)
        if (x, y) == (x0, y0):
            continue
        bilan.deplacees.append((e.texte, round(math.hypot(x - x0, y - y0) / e.corps, 2)))
        bilan.places[id(e.prim)] = (x, y)
        if trait is not None:
            traits.append(_path(["ext"], [trait]))
    posees = {id(e) for e, _b, _h in vue.poses}
    # les étiquettes dans l'ordre où le schéma les peignait (celles du corps d'abord, puis celles des cotes) : après tout
    fin = sorted((e for e in etiquettes if id(e) in posees), key=lambda e: (e.rang < 4, e.ordre))
    neuf = replace(dessin, corps=formes, cotes=formes_cotes + traits + [_envelopper(e) for e in fin])
    if bilan.refus:
        neuf = legender(neuf, bilan.refus, largeur, max(taille_min, max((e.corps for e in etiquettes), default=dessin.fs)))
    return neuf, bilan


def ranger(dessin, largeur: Largeur, pt: float, taille_min: float = 0.0, ajuster: bool = False, efforts: bool = False):
    """Le dessin dont les étiquettes sont rangées ensemble (``disposer``, sans son bilan)."""
    return disposer(dessin, largeur, pt, taille_min, ajuster, efforts)[0]


def degager(dessin, largeur: Largeur, pt: float):
    """La même passe pour l'ÉCRAN, où un dessin se touche et se survole : le dessin tel quel quand aucune étiquette n'en
    touche une autre ; sinon ``disposer``, mais chaque étiquette reste à son rang, dans son groupe (la cote et sa ligne se
    survolent ensemble) — seule sa place change. Un refus : la légende, comme dans la note."""
    if not chevauchements(dessin, largeur, pt):
        return dessin
    neuf, bilan = disposer(dessin, largeur, pt)
    if bilan.refus:
        return neuf
    places: Dict[int, Tuple[float, float]] = bilan.places

    def remettre(prims):
        out = []
        for p in prims:
            if id(p) in places:
                p = dict(p, x=places[id(p)][0], y=places[id(p)][1])
            elif p.get("t") == "g":
                p = dict(p, enfants=remettre(p["enfants"]))
            out.append(p)
        return out
    return replace(dessin, corps=remettre(dessin.corps), cotes=remettre(dessin.cotes) + bilan.liens)


# ====================================================================== la légende sous la vue
def replier(texte: str, largeur: Largeur, taille: float, vw: float) -> List[str]:
    """Une phrase coupée aux espaces en lignes qui tiennent sous une vue large de ``vw`` : ``legender`` les pose l'une sous
    l'autre (il ne coupe, lui, qu'entre deux de ses textes)."""
    lignes: List[str] = []
    for mot in texte.split(" "):
        if lignes and largeur(lignes[-1] + " " + mot, taille, True) <= vw - 0.4 * taille:
            lignes[-1] += " " + mot
        else:
            lignes.append(mot)
    return lignes


def legender(dessin, textes: Sequence[str], largeur: Largeur, taille: float, cls: str = "tx2", dessus: bool = False):
    """Le dessin et, SOUS lui (ou ``dessus``), des lignes de texte : ``textes`` à la suite (« dy = 2 · r = 6 »), repliés à la
    largeur de la vue, à la taille ``taille`` du dessin. Sa boîte grandit d'autant : la légende compte dans la hauteur de la
    figure, à l'écran comme dans une note, et se peint avec elle. ``cls`` : la classe des textes (« tx2 » gris, « tx » encre),
    ou celle du groupe qui les porte (« fzl » : les efforts, en rouge)."""
    textes = [str(t) for t in textes if str(t).strip()]
    if not textes:
        return dessin
    vx, vy, vw, vh = dessin.viewbox
    dispo = vw - 0.4 * taille
    lignes, cur = [], ""
    for t in textes:
        cand = cur + " · " + t if cur else t
        if cur and largeur(cand, taille, True) > dispo:
            lignes.append(cur)
            cur = t
        else:
            cur = cand
    lignes.append(cur)
    h = (0.35 + LIGNE_LEGENDE * len(lignes)) * taille
    y0 = vy - h + 0.1 * taille if dessus else vy + vh + 0.2 * taille
    texte = cls.startswith("tx")
    prims = [_text([cls] if texte else [], vx + vw / 2, y0 + (0.88 + LIGNE_LEGENDE * i) * taille, t, taille, "middle")
             for i, t in enumerate(lignes)]
    w = max(vw, max(largeur(t, taille, True) for t in lignes) + 0.3 * taille)       # (un seul texte plus large que la vue)
    return replace(dessin, viewbox=(vx - (w - vw) / 2, vy - (h if dessus else 0.0), w, vh + h),
                   cotes=list(dessin.cotes) + [_group(["lgd"] if texte else ["lgd", cls], prims)])


def intituler(dessin, textes: Sequence[str], largeur: Largeur, taille: float, cls: str = "tx"):
    """Le dessin et, À SA GAUCHE, en haut, son titre (une ligne par texte) : la place d'une vue haute dans une zone large, où
    un titre au-dessus d'elle lui prendrait de la hauteur."""
    textes = [str(t) for t in textes if str(t).strip()]
    if not textes:
        return dessin
    vx, vy, vw, vh = dessin.viewbox
    w = max(largeur(t, taille, True) for t in textes) + 0.8 * taille
    prims = [_text([cls], vx - w + 0.1 * taille, vy + (0.98 + LIGNE_LEGENDE * i) * taille, t, taille, "start") for i, t in enumerate(textes)]
    return replace(dessin, viewbox=(vx - w, vy, vw + w, max(vh, (0.35 + LIGNE_LEGENDE * len(textes)) * taille)),
                   cotes=list(dessin.cotes) + [_group(["lgd"], prims)])


# ====================================================================== la mesure
def chevauchements(dessin, largeur: Largeur, pt: float) -> List[Tuple[str, str]]:
    """Les paires d'étiquettes du dessin qui se touchent encore, par la règle : ce que les suites exigent vide."""
    etiquettes: List[Etiquette] = []
    _lire(dessin.cotes, largeur, (), (), 0, [], etiquettes)
    _lire(dessin.corps, largeur, (), (), 4, [], etiquettes)
    vue, out = _Vue(largeur, pt), []
    for e in etiquettes:
        g = vue.gene(e, e.x, e.y)
        if g is not None:
            out.append((g.texte, e.texte))
        vue.poser(e, e.x, e.y)
    return out


def etendue(prims: Sequence[Dict], largeur: Largeur) -> Optional["PL.Boite"]:
    """L'étendue EXACTE d'une liste de primitives : leurs formes, et leurs textes à leur vraie largeur (la boîte d'une vue
    serrée contre ce qu'elle montre : le dessin s'imprime plus grand)."""
    formes: List[Dict] = []
    etiquettes: List[Etiquette] = []
    _lire(prims, largeur, (), (), 0, formes, etiquettes)
    boites = _boites_formes(formes)
    for e in etiquettes:
        boites += [b for b, _t, _s in e.boites(e.x, e.y)]
        if e.fond is not None:
            boites.append(e.halo(e.x, e.y))
    return _union(boites) if boites else None


def _boites_formes(prims: Sequence[Dict], ox: float = 0.0, oy: float = 0.0) -> List["PL.Boite"]:
    out = []
    for p in prims:
        t = p.get("t")
        if t == "g":
            dx, dy = (p["x"], p["y"]) if "x" in p else (0.0, 0.0)
            out += _boites_formes(p["enfants"], ox + dx, oy + dy)
        elif t == "rect":
            out.append(PL.Boite(ox + p["x"], oy + p["y"], ox + p["x"] + p["w"], oy + p["y"] + p["h"]))
        elif t == "circle":
            out.append(PL.Boite(ox + p["cx"] - p["r"], oy + p["cy"] - p["r"], ox + p["cx"] + p["r"], oy + p["cy"] + p["r"]))
        elif t in ("poly", "path"):
            for ln in ([p["pts"]] if t == "poly" else p["lignes"]):
                if ln:
                    xs, ys = [q[0] for q in ln], [q[1] for q in ln]
                    out.append(PL.Boite(ox + min(xs), oy + min(ys), ox + max(xs), oy + max(ys)))
    return out


def hors_de_la_vue(dessin, largeur: Largeur) -> List[str]:
    """Les étiquettes dont le texte sort de la boîte de la vue (coupées à l'écran, posées sur le reste dans une note)."""
    etiquettes: List[Etiquette] = []
    _lire(dessin.cotes, largeur, (), (), 0, [], etiquettes)
    _lire(dessin.corps, largeur, (), (), 4, [], etiquettes)
    vx, vy, vw, vh = dessin.viewbox
    out = []
    for e in etiquettes:
        b = _union([c for c, _t, _s in e.boites(e.x, e.y)])
        if b.x0 < vx - 1e-6 or b.y0 < vy - 1e-6 or b.x1 > vx + vw + 1e-6 or b.y1 > vy + vh + 1e-6:
            out.append(e.texte)
    return out
