# -*- coding: utf-8 -*-
"""LA SCÈNE d'une section quelconque : ce que l'écran (SVG, api_web/biblio_sections_dessin.py) et la note (PDF,
api_web/biblio_sections_note.py) dessinent, calculé UNE fois (R2) — la matière (boucles exactes), les pièces et les
outils, les numéros des opérations à leur repère, G, les axes, les fibres et leurs points, les traits des cotes, et
les ÉTIQUETTES placées SANS CHEVAUCHEMENT, hors de la matière, avec l'échelle et l'étendue de la vue entière.

La scène ne compose AUCUN texte (R3) : elle reçoit, pour chaque étiquette, son texte déjà composé par api_web (dont
elle ne lit que la longueur) ou sa taille [largeur, hauteur] dans l'unité du cadre ; elle rend où la poser.

    s = scene(modele, resultat, cotes, textes={"2:largeur": "⌒ 150 · R ext 550", …}, cadre=(390, 627), px=16)

  modele, resultat : rdm/section_libre.calculer_modele ; cotes : rdm/section_cotes.cotes ;
  cadre : la place du dessin (px à l'écran, pt dans la note) ; px : la taille du texte dans la même unité (13 px à la
  souris, 16 au doigt, 7 pt dans la note) ; marge : la marge de la vue entière (8 %) ; papier_mm : mm de papier par
  unité du cadre (0,3528 pour le pt) — l'échelle est alors arrondie à un rapport normalisé « 1:N » (``rapport``).

LE RÉSULTAT (mm dans le repère de la section, y vers la droite, z vers le haut ; arêtes au format de
rdm/geometrie_plane.vers_dict) :
  cadre, px, echelle (mm par unité du cadre), rapport (N, ou None), boite (la vue entière [y0, y1, z0, z1], au
  rapport du cadre), etendue (la matière, les outils et les étiquettes) ;
  matiere [{aretes, sens}] ; pieces [{objet, copie, contours}] ; outils [{objet, copie, role, contours | droite
  {de, a}, effet}] ; numeros [{objet, copie, point, effet}] ; origine ; G ; couplee (|Iyz| > 10⁻⁶·(Iy + Iz)) ;
  axes [{nom: y|z|1|2, de, a}] ; fibres {haut, bas, droite, gauche (et 1+, 1-, 2+, 2- si couplée): {direction,
  point, points, v, trait, axe_G, cote_v, origine {point, ecart, trait} | None, enlevee_par}} ;
  cotes [{cle, sorte, objet, repos, traits [arêtes], rappels [segments], mesure [arêtes], points}] ;
  etiquettes [{cle, sorte, groupe, objet, centre, boite, taille, ancre, filet, place}] — groupe « repos » (au repos),
  « selection:<id> » (l'objet choisi), « explication:W:<côté> » (un résultat touché). Aucune étiquette d'un groupe ne
  chevauche une étiquette du même groupe ni une étiquette au repos ; aucune ne couvre la matière ni ne sort de la vue
  (``place`` faux sinon, dernier recours quand le cadre est trop petit : une section très chargée, en vue entière au
  téléphone, peut laisser une étiquette d'explication sans place ; le dessin, lui, n'est jamais rapetissé pour rien).

LES CLÉS DES ÉTIQUETTES (celles des textes reçus) : la clé de la cote (« 2:largeur », « 1:d »…, une désignation est la
cote « designation » de sa pièce) ; « n:<objet>:<copie> » le numéro d'un outil (②, ②', ②'') ; « G », « O » ; « axe:y »,
« axe:z », « axe:1 », « axe:2 » ; et pour l'explication d'une fibre <côté> : « v:<côté> » (v = 544,894), « origine:<côté> »
(avant : 550 · enlevée par ②), « ecart:<côté> » (5,106). L'écran reprend ``centre`` comme ancre de la pastille d'une
cote (``ancre`` de la réponse « editeur »).

LE PLACEUR : la vue entière cadre la matière (marge 8 %) en gardant une BANDE pour les étiquettes ; chaque étiquette
part de son ANCRE (le milieu de sa cote, le bord de sa pièce, le repère de sa zone…) et cherche, sur des anneaux de
plus en plus larges, la première place libre (sens préféré d'abord) — libre : dans la vue, hors des étiquettes déjà
posées de son groupe et du repos, hors de la matière (une grille des cases que la matière touche, tracée sur la
frontière exacte). Si une étiquette ne trouve pas de place, la bande s'élargit et tout est reposé.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometrie_plane as GP

# tailles, en multiples de la taille du texte ``px``
HAUTEUR = 1.5             # la hauteur d'une pastille
CARACTERE = 0.6           # la largeur moyenne d'un caractère (chiffres et lettres d'une police sans empattement)
BOURRAGE = 0.45           # le bourrage de chaque côté d'une pastille
ECART = 1.3               # l'écart entre une cote et ce qu'elle mesure
DEPASSE = 0.4             # le dépassement d'un trait de rappel
# le placeur
PAS_ANNEAU = 0.4          # le pas des anneaux de recherche (× la hauteur d'une pastille)
ANNEAUX = 40              # le nombre d'anneaux
DIRECTIONS = 16           # les directions essayées sur un anneau
BANDE = 1.0               # la bande réservée aux étiquettes autour de la matière, au départ (× la hauteur)
ELARGIR = 1.2             # son élargissement quand une étiquette ne trouve pas de place
ESSAIS = 7                # le nombre d'élargissements
CASE = 0.33               # le côté d'une case de la grille de la matière (× la hauteur)
SEUIL_COUPLAGE = 1e-6     # la flexion est couplée quand |Iyz| > SEUIL_COUPLAGE × (Iy + Iz) (spec § 10.1)
RAPPORTS = (1.0, 2.0, 2.5, 5.0)     # les rapports normalisés 1:N, à une puissance de 10 près
# la longueur par défaut (en caractères) d'une étiquette dont le texte n'est pas donné
DEFAUTS = {"cote": 8, "numero": 2, "G": 1, "O": 1, "axe": 1, "v": 10, "origine": 24, "ecart": 6}
COTES_FIBRES = ("haut", "bas", "droite", "gauche")


# ================================================================================================ petits outils
def _p(x) -> List[float]:
    return [float(x[0]) + 0.0, float(x[1]) + 0.0]


def _seg(a, b) -> Dict:
    return {"type": "segment", "de": _p(a), "a": _p(b)}


def _arc(c, r: float, a0: float, a1: float) -> Dict:
    """Un arc de cercle (degrés, de a0 à a1, sens trigonométrique si a1 > a0), au format de vers_dict."""
    t0, t1 = math.radians(a0), math.radians(a1)
    de = (c[0] + r * math.cos(t0), c[1] + r * math.sin(t0))
    a = (c[0] + r * math.cos(t1), c[1] + r * math.sin(t1))
    return {"type": "arc", "de": _p(de), "a": _p(a), "centre": _p(c), "rayon": float(r), "debut": float(a0), "balayage": float(a1 - a0),
            "bulge": math.tan(math.radians(a1 - a0) / 4.0)}


def _unitaire(v) -> Tuple[float, float]:
    n = math.hypot(v[0], v[1])
    return (v[0] / n, v[1] / n) if n > 0.0 else (0.0, 0.0)


def _plus(p, v, k: float = 1.0) -> Tuple[float, float]:
    return (p[0] + k * v[0], p[1] + k * v[1])


def _arete(d: Dict):
    if d["type"] == "segment":
        return GP.Segment(d["de"], d["a"])
    return GP.Arc(d["centre"], d["rayon"], math.radians(d["debut"]), math.radians(d["balayage"]), d["de"], d["a"])


def _support(boite, u) -> float:
    """Le plus grand u·p sur les coins de la boîte."""
    return max(u[0] * y + u[1] * z for y in (boite[0], boite[1]) for z in (boite[2], boite[3]))


def _chevauchent(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _droite_dans(q, d, vue) -> Optional[Tuple]:
    """Le segment de la droite (q, d) dans la vue (Liang-Barsky), ou None."""
    lo, hi = -math.inf, math.inf
    for k, (mn, mx) in enumerate(((vue[0], vue[1]), (vue[2], vue[3]))):
        if abs(d[k]) < 1e-300:
            if not mn <= q[k] <= mx:
                return None
            continue
        t1, t2 = (mn - q[k]) / d[k], (mx - q[k]) / d[k]
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    if not lo < hi:
        return None
    return (q[0] + lo * d[0], q[1] + lo * d[1]), (q[0] + hi * d[0], q[1] + hi * d[1])


def _proche_sur(aretes: Sequence, p) -> Optional[Tuple[float, float]]:
    """Le point des arêtes le plus proche de p."""
    meilleur, q = math.inf, None
    for e in aretes:
        if e.est_arc:
            t = math.atan2(p[1] - e.c[1], p[0] - e.c[0])
            cands = [e.a, e.b]
            if e.contient_angle(t, 0.0) is not None:
                cands.append((e.c[0] + e.r * math.cos(t), e.c[1] + e.r * math.sin(t)))
        else:
            cands = [e.point(min(max(e.parametre(p), 0.0), 1.0))]
        for c in cands:
            d = math.hypot(p[0] - c[0], p[1] - c[1])
            if d < meilleur:
                meilleur, q = d, c
    return q


# ================================================================================================ la grille de la matière
class _Grille:
    """Les cases de la vue que la matière touche (une case touchée est interdite aux étiquettes) : les intervalles de
    matière sur trois droites horizontales par rangée (traversées EXACTES des segments et des arcs, règle pair-impair),
    plus les cases que la frontière traverse (échantillonnée au demi-pas : une paroi plus mince qu'une case est vue)."""

    def __init__(self, vue, pas: float):
        self.y0, self.z0, self.pas = vue[0], vue[2], pas
        self.nx = max(1, int(math.ceil((vue[1] - vue[0]) / pas)))
        self.nz = max(1, int(math.ceil((vue[3] - vue[2]) / pas)))
        self.cases = bytearray(self.nx * self.nz)

    def _i(self, y: float) -> int:
        return min(max(int(math.floor((y - self.y0) / self.pas)), 0), self.nx - 1)

    def _j(self, z: float) -> int:
        return min(max(int(math.floor((z - self.z0) / self.pas)), 0), self.nz - 1)

    def marquer(self, y: float, z: float) -> None:
        self.cases[self._j(z) * self.nx + self._i(y)] = 1

    def marquer_disque(self, c, r: float) -> None:
        for j in range(self._j(c[1] - r), self._j(c[1] + r) + 1):
            for i in range(self._i(c[0] - r), self._i(c[0] + r) + 1):
                self.cases[j * self.nx + i] = 1

    def remplir(self, aretes: Sequence, boite) -> None:
        if not aretes:
            return
        decale = 1.234567e-7 * self.pas
        for j in range(self._j(boite[2]), self._j(boite[3]) + 1):
            zb = self.z0 + j * self.pas
            for f in (0.1, 0.5, 0.9):
                z = zb + f * self.pas + decale
                ys = sorted(e.point(u)[0] for e in aretes for u in e.coupes_horizontales(z))
                for ya, yb in zip(ys[0::2], ys[1::2]):
                    i0, i1 = self._i(ya), self._i(yb)
                    self.cases[j * self.nx + i0:j * self.nx + i1 + 1] = b"\x01" * (i1 - i0 + 1)
        for e in aretes:
            n = max(2, int(math.ceil(e.longueur() / (0.5 * self.pas))) + 1)
            for k in range(n):
                p = e.point(k / (n - 1))
                self.marquer(p[0], p[1])

    def libre(self, b) -> bool:
        i0, i1, j0, j1 = self._i(b[0]), self._i(b[1]), self._j(b[2]), self._j(b[3])
        for j in range(j0, j1 + 1):
            if any(self.cases[j * self.nx + i0:j * self.nx + i1 + 1]):
                return False
        return True


# ================================================================================================ les traits des cotes
def _traits(c: Dict, geo: Dict) -> Tuple[List[Dict], List[Dict], List[Dict], Tuple[float, float], Optional[Tuple[float, float]]]:
    """(traits, rappels, mesure, ancre de l'étiquette, sens préféré) d'une cote, à l'échelle de la vue. ``geo`` :
    g (l'écart, mm), o (le dépassement, mm), h (la hauteur d'une pastille, mm), boites (objet → boîte de sa pièce),
    centre (le centre de la matière)."""
    g, o, h = geo["g"], geo["o"], geo["h"]
    s, pts = c["sorte"], c["points"]
    boite = geo["boites"].get(c["objet"])
    if s in ("arc", "corde"):
        C, rho, (a0, a1) = c["centre"], c["rayon"], c["angles"]
        rc = max(c.get("R") or rho, rho) + g
        d0, d1 = (math.cos(math.radians(a0)), math.sin(math.radians(a0))), (math.cos(math.radians(a1)), math.sin(math.radians(a1)))
        q0, q1 = _plus(C, d0, rc), _plus(C, d1, rc)
        trait = _arc(C, rc, a0, a1) if s == "arc" else _seg(q0, q1)
        rappels = [_seg(pts[0], _plus(C, d0, rc + o)), _seg(pts[1], _plus(C, d1, rc + o))]
        mesure = [_arc(C, rho, a0 - 8.0, a1 + 8.0)]
        dm = (math.cos(math.radians(0.5 * (a0 + a1))), math.sin(math.radians(0.5 * (a0 + a1))))
        return [trait], rappels, mesure, _plus(C, dm, rc + g + 0.5 * h), dm
    if s == "angle" and c.get("rayon") is not None and c["angles"] is not None and c["centre"] is not None and c.get("chemin", [None])[-1:] != ["pos"]:
        C, (a0, a1) = c["centre"], c["angles"]
        if (c.get("sens") or 1.0) < 0.0:
            a0, a1 = a1, a0
        while a1 < a0:
            a1 += 360.0
        ri = 0.32 * c["rayon"]
        dm = (math.cos(math.radians(0.5 * (a0 + a1))), math.sin(math.radians(0.5 * (a0 + a1))))
        d0 = (math.cos(math.radians(a0)), math.sin(math.radians(a0)))
        return [_arc(C, ri, a0, a1)], [_seg(C, _plus(C, d0, 1.15 * ri))], [], _plus(C, dm, ri + 0.9 * h), dm
    if s == "angle" and c["centre"] is not None and c["angles"] is not None:      # l'angle d'une coupe, ou d'un motif
        C, (a0, a1) = c["centre"], c["angles"]
        r = 2.5 * h if c.get("rayon") is None else 0.3 * c["rayon"]
        a1 = ((a1 - a0 + 180.0) % 360.0) - 180.0 + a0
        lo, hi = min(a0, a1), max(a0, a1)
        dm = (math.cos(math.radians(0.5 * (lo + hi))), math.sin(math.radians(0.5 * (lo + hi))))
        dl = (math.cos(math.radians(a0)), math.sin(math.radians(a0)))
        return [_arc(C, r, lo, hi)], [_seg(C, _plus(C, dl, 1.2 * r))], [], _plus(C, dm, r + 0.9 * h), dm
    if s == "repetition" and c["centre"] is not None:
        C, R, (a0, a1) = c["centre"], c["rayon"], c["angles"]
        rm = 0.55 * R
        lo, hi = min(a0, a1), max(a0, a1)
        dm = (math.cos(math.radians(0.5 * (lo + hi))), math.sin(math.radians(0.5 * (lo + hi))))
        return [_arc(C, rm, lo, hi)], [], [], _plus(C, dm, rm), dm
    if s == "rayon_arete":                                  # « R 50 » d'une arête de contour cintrée : au-delà de sa poignée
        m = c.get("milieu_corde") or pts[0]
        u = _unitaire((pts[0][0] - m[0], pts[0][1] - m[1]))
        return [], [], [], _plus(pts[0], u, 1.9 * h), u
    if len(pts) < 2 or s in ("designation", "dimension", "pas"):
        return [], [], [], tuple(pts[0]) if pts else geo["centre"], None
    p0, p1 = pts[0], pts[1]
    u = _unitaire((p1[0] - p0[0], p1[1] - p0[1]))
    if s in ("entraxe", "repetition"):
        w = (-u[1], u[0]) if u != (0.0, 0.0) else (0.0, -1.0)
        if w[1] > 0.0 or (w[1] == 0.0 and w[0] < 0.0):
            w = (-w[0], -w[1])
        off = max([_support(boite, w) - (w[0] * p0[0] + w[1] * p0[1])] if boite else [0.0]) + g
        q0, q1 = _plus(p0, w, off), _plus(p1, w, off)
        rappels = [_seg(p0, _plus(q0, w, o)), _seg(p1, _plus(q1, w, o))]
        return [_seg(q0, q1)], rappels, [], _plus(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2), w, 0.6 * h), w
    if s == "hauteur":
        dir_ = c.get("direction") or (1.0, 0.0)
        off = (_support(boite, dir_) - (dir_[0] * p1[0] + dir_[1] * p1[1]) if boite else 0.0) + g
        q0, q1 = _plus(p0, dir_, off), _plus(p1, dir_, off)
        return ([_seg(q0, q1)], [_seg(p0, _plus(q0, dir_, o)), _seg(p1, _plus(q1, dir_, o))], [],
                _plus(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2), dir_, 0.6 * h), tuple(dir_))
    if s == "decalage":
        n = c.get("normale") or (0.0, 1.0)
        bas = (-n[0], -n[1])
        q0, q1 = _plus(p0, bas, 2.0 * g), _plus(p1, bas, 2.0 * g)
        return ([_seg(q0, q1)], [_seg(p0, _plus(q0, bas, o)), _seg(p1, _plus(q1, bas, o))], [],
                _plus(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2), bas, 0.6 * h), bas)
    if s == "rayon":                                       # du centre du motif au centre de l'objet
        w = (-u[1], u[0])
        return [_seg(p0, p1)], [], [], _plus(((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), w, 0.6 * h), w
    if s in ("position", "coupe"):
        # la ligne de cote, parallèle aux deux points, écartée de la pièce (de la pièce entière pour une coupe) : en
        # dessous pour une cote horizontale, à droite pour une verticale ; du côté de son bord pour « jusqu'au bord »
        b = c.get("boite") or boite
        bord = (c.get("ref") or {}).get("bord") if c["cle"].endswith(":jusqu_au_bord") else None
        w = {"haut": (0.0, 1.0), "gauche": (-1.0, 0.0), "droite": (1.0, 0.0)}.get(bord) or ((0.0, -1.0) if abs(u[0]) >= abs(u[1]) else (1.0, 0.0))
        off = (_support(b, w) - (w[0] * p0[0] + w[1] * p0[1]) if b is not None else 0.0) + g
        q0, q1 = _plus(p0, w, off), _plus(p1, w, off)
        return ([_seg(q0, q1)], [_seg(p0, _plus(q0, w, o)), _seg(p1, _plus(q1, w, o))], [],
                _plus(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2), w, 0.6 * h), w)
    return [], [], [], tuple(p0), None


# ================================================================================================ la scène
def _taille(textes: Dict, cle: str, sorte: str, px: float) -> Tuple[float, float]:
    t = (textes or {}).get(cle)
    if isinstance(t, (list, tuple)) and len(t) == 2:
        return float(t[0]), float(t[1])
    n = len(t) if isinstance(t, str) else DEFAUTS.get(sorte, DEFAUTS["cote"])
    return n * CARACTERE * px + 2.0 * BOURRAGE * px, HAUTEUR * px


def _rapport(n: float) -> float:
    """Le plus petit rapport normalisé 1:N au moins égal à n."""
    if not n > 0.0:
        return 1.0
    e = math.floor(math.log10(n))
    for k in (e, e + 1):
        for r in RAPPORTS:
            if r * 10.0 ** k >= n * (1.0 - 1e-12):
                return r * 10.0 ** k
    return 10.0 ** (e + 1)


def scene(modele, resultat: Dict, cotes: Sequence[Dict], textes: Optional[Dict] = None, cadre: Sequence[float] = (390.0, 627.0),
          px: float = 13.0, marge: float = 0.08, papier_mm: Optional[float] = None, note: bool = False) -> Dict:
    """La scène commune à l'écran et à la note (voir l'en-tête). ``note`` : la scène du CROQUIS de la note, qui montre
    tout à la fois — les PIÈCES y ont aussi leur numéro (①, ①′, ② : les lignes de son tableau de Huygens-Steiner ;
    l'écran ne numérote que les outils, spec § 2.7) et les explications des quatre fibres (v, fibre d'origine) sont
    posées ENSEMBLE, sans se chevaucher entre elles (à l'écran, une seule est montrée à la fois) ; ni l'écart ni les
    axes principaux n'y sont expliqués (la note les écrit)."""
    r = resultat
    W, H = float(cadre[0]), float(cadre[1])
    ok = bool(r.get("ok"))
    insts = r.get("instances") or []
    aretes_mat = [_arete(x) for b in (r.get("frontiere") or {}).get("boucles", []) for x in b["aretes"]] if ok else []
    boites_inst = {}
    for i in modele.instances:
        if i["contours"]:
            boites_inst[(i["objet"], i["copie"])] = GP.boite([e for c in i["contours"] for e in c])
    # la vue entière cadre la MATIÈRE et les outils fermés (un trou qui déborde se voit) ; pas la chute d'une coupe
    tout = ([tuple(r["boite"])] if ok else [b for (o, k), b in boites_inst.items()
                                              if any(i["objet"] == o and i["role"] == "plein" for i in modele.instances)])
    tout += [boites_inst[(i["objet"], i["copie"])] for i in modele.instances if i["role"] == "trou" and (i["objet"], i["copie"]) in boites_inst]
    if tout:
        mat = (min(b[0] for b in tout), max(b[1] for b in tout), min(b[2] for b in tout), max(b[3] for b in tout))
    else:
        mat = (-100.0, 100.0, -100.0, 100.0)
    if mat[1] - mat[0] <= 0.0 and mat[3] - mat[2] <= 0.0:
        mat = (mat[0] - 100.0, mat[1] + 100.0, mat[2] - 100.0, mat[3] + 100.0)
    centre = (0.5 * (mat[0] + mat[1]), 0.5 * (mat[2] + mat[3]))
    boites_piece = {o: boites_inst[(o, 0)] for (o, k) in boites_inst if k == 0}
    couplee = ok and abs(r["Iyz"]) > SEUIL_COUPLAGE * (r["Iy"] + r["Iz"])
    hp = HAUTEUR * px
    bande = BANDE * hp
    meilleur = None
    for _ in range(ESSAIS):
        lx, lz = max(W - 2.0 * bande, 0.25 * W), max(H - 2.0 * bande, 0.25 * H)
        dy, dz = max(mat[1] - mat[0], 1e-9), max(mat[3] - mat[2], 1e-9)
        s = max(dy * (1.0 + 2.0 * marge) / lx, dz * (1.0 + 2.0 * marge) / lz)
        rapport = None
        if papier_mm:
            rapport = _rapport(s / papier_mm)
            s = rapport * papier_mm
        vue = (centre[0] - 0.5 * W * s, centre[0] + 0.5 * W * s, centre[1] - 0.5 * H * s, centre[1] + 0.5 * H * s)
        sc = _poser(modele, r, cotes, textes, vue, s, px, mat, centre, boites_piece, aretes_mat, couplee, insts, note)
        # les étiquettes sans place (celles du repos d'abord) élargissent la bande ; un élargissement qui n'en pose pas une
        # de plus est le dernier (on garde alors le dessin le plus grand)
        echecs = (sum(1 for e in sc["etiquettes"] if not e["place"] and e["groupe"] == "repos"),
                  sum(1 for e in sc["etiquettes"] if not e["place"]))
        if meilleur is not None and echecs >= meilleur[0]:
            break
        meilleur = (echecs, sc, s, rapport, vue)
        if echecs == (0, 0):
            break
        bande += ELARGIR * hp
    _, sc, s, rapport, vue = meilleur
    ext = [mat] + [e["boite"] for e in sc["etiquettes"]]
    sc.update({"cadre": [W, H], "px": px, "echelle": s, "rapport": rapport, "boite": list(vue),
               "etendue": [min(b[0] for b in ext), max(b[1] for b in ext), min(b[2] for b in ext), max(b[3] for b in ext)]})
    return sc


def _poser(modele, r: Dict, cotes: Sequence[Dict], textes, vue, s: float, px: float, mat, centre, boites_piece, aretes_mat,
           couplee: bool, insts, note: bool = False) -> Dict:
    """La scène à l'échelle s : géométrie, traits, étiquettes placées."""
    ok = bool(r.get("ok"))
    h = HAUTEUR * px * s
    geo = {"g": ECART * px * s, "o": DEPASSE * px * s, "h": h, "boites": boites_piece, "centre": centre}
    grille = _Grille(vue, CASE * h)
    grille.remplir(aretes_mat, mat)
    G = (r["yG"], r["zG"]) if ok else None
    if G is not None:
        grille.marquer_disque(G, 0.3 * h)
    sc: Dict = {"matiere": [{"aretes": b["aretes"], "sens": b["sens"]} for b in (r.get("frontiere") or {}).get("boucles", [])] if ok else [],
                "origine": [0.0, 0.0], "G": _p(G) if G else None, "couplee": couplee}
    effets = {}
    for op in r.get("operations") or []:
        for li in op["copies"]:
            effets[(li["objet"], li["copie"])] = (li["effet"], li["repere"] or li.get("zone_objet"))
    sc["pieces"] = [{"objet": i["objet"], "copie": i["copie"], "contours": i["contours"]} for i in insts if i["role"] == "plein"]
    sc["outils"], sc["numeros"] = [], []
    for i in insts:
        if i["role"] == "plein":
            effet, repere = effets.get((i["objet"], i["copie"]), (None, None))
            if note and repere is not None and effet != "sans_effet":
                sc["numeros"].append({"objet": i["objet"], "copie": i["copie"], "point": _p(repere), "effet": effet})
            continue
        effet, repere = effets.get((i["objet"], i["copie"]), (None, None))
        x = {"objet": i["objet"], "copie": i["copie"], "role": i["role"], "effet": effet}
        if i["demi_plan"]:
            seg = _droite_dans(i["demi_plan"]["point"], i["demi_plan"]["direction"], vue)
            x["droite"] = {"de": _p(seg[0]), "a": _p(seg[1])} if seg else None
        else:
            x["contours"] = i["contours"]
        sc["outils"].append(x)
        if repere is not None:
            sc["numeros"].append({"objet": i["objet"], "copie": i["copie"], "point": _p(repere), "effet": effet})
    sc["axes"] = []
    for nom, d in (("y", (1.0, 0.0)), ("z", (0.0, 1.0))):
        seg = _droite_dans((0.0, 0.0), d, vue)
        if seg:
            sc["axes"].append({"nom": nom, "de": _p(seg[0]), "a": _p(seg[1])})
    if couplee:
        L = 0.6 * max(mat[1] - mat[0], mat[3] - mat[2])
        for nom, a in (("1", r["alpha"]), ("2", r["alpha"] + 0.5 * math.pi)):
            d = (math.cos(a), math.sin(a))
            seg = _droite_dans(G, d, (max(vue[0], G[0] - L), min(vue[1], G[0] + L), max(vue[2], G[1] - L), min(vue[3], G[1] + L)))
            if seg:
                sc["axes"].append({"nom": nom, "de": _p(seg[0]), "a": _p(seg[1])})
    # les cotes et leurs étiquettes
    demandes: List[Dict] = []
    sc["cotes"] = []
    for c in cotes:
        if c.get("cache"):
            continue
        traits, rappels, mesure, ancre, sens = _traits(c, geo)
        sc["cotes"].append({"cle": c["cle"], "sorte": c["sorte"], "objet": c["objet"], "repos": bool(c["repos"]), "traits": traits,
                            "rappels": rappels, "mesure": mesure, "points": [_p(p) for p in c["points"]]})
        groupe = "repos" if c["repos"] else f"selection:{c['objet']}"
        if c["sorte"] == "designation":
            b = boites_piece.get(c["objet"])
            if b is not None and ok:                       # la part VISIBLE de la pièce (pas sa chute)
                bi = (max(b[0], mat[0]), min(b[1], mat[1]), max(b[2], mat[2]), min(b[3], mat[3]))
                b = bi if bi[0] <= bi[1] and bi[2] <= bi[3] else b
            cp = ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2) if b else ancre
            u = _unitaire((cp[0] - centre[0], cp[1] - centre[1]))
            if u == (0.0, 0.0):
                u = (math.cos(math.radians(35.0)), math.sin(math.radians(35.0)))
            t = min((0.5 * (b[1] - b[0]) / abs(u[0])) if b and u[0] else math.inf, (0.5 * (b[3] - b[2]) / abs(u[1])) if b and u[1] else math.inf)
            t = 0.0 if t == math.inf else t
            ancre, sens = _plus(cp, u, t + geo["g"] + 0.5 * h), u
        demandes.append({"cle": c["cle"], "sorte": "cote", "groupe": groupe, "objet": c["objet"], "ancre": ancre, "sens": sens,
                         "priorite": 3 if c["sorte"] == "designation" else 2, "filet": c["sorte"] == "designation"})
    demi = {(i["objet"], i["copie"]): i["demi_plan"] for i in insts if i["demi_plan"]}
    for n in sc["numeros"]:
        p = n["point"]
        dp = demi.get((n["objet"], n["copie"]))
        if dp is not None:                                 # une coupe : son numéro près de son trait, du côté de la chute
            q, d = dp["point"], dp["direction"]
            t = (centre[0] - q[0]) * d[0] + (centre[1] - q[1]) * d[1]
            p = _plus(_plus(q, d, t), (-d[1], d[0]), 1.2 * h)
        u = _unitaire((p[0] - centre[0], p[1] - centre[1]))
        demandes.append({"cle": f"n:{n['objet']}:{n['copie']}", "sorte": "numero", "groupe": "repos", "objet": n["objet"], "ancre": tuple(p),
                         "sens": u if u != (0.0, 0.0) else None, "priorite": 1, "filet": False})
    if G is not None:
        demandes.append({"cle": "G", "sorte": "G", "groupe": "repos", "objet": None, "ancre": _plus(G, (0.7071, 0.7071), 0.8 * h),
                         "sens": (0.7071, 0.7071), "priorite": 0, "filet": False})
    if vue[0] <= 0.0 <= vue[1] and vue[2] <= 0.0 <= vue[3]:
        demandes.append({"cle": "O", "sorte": "O", "groupe": "repos", "objet": None, "ancre": (-0.7 * h, -0.7 * h),
                         "sens": (-0.7071, -0.7071), "priorite": 4, "filet": False})
    for a in sc["axes"]:
        bout = a["a"]
        if a["nom"] in ("y", "z"):
            dedans = (-1.0, 0.0) if a["nom"] == "y" else (0.0, -1.0)
            ancre = _plus(_plus(bout, dedans, 0.9 * h), (0.0, 0.6 * h) if a["nom"] == "y" else (0.6 * h, 0.0))
        else:
            dedans = _unitaire((a["de"][0] - bout[0], a["de"][1] - bout[1]))
            ancre = _plus(bout, dedans, 0.9 * h)
        demandes.append({"cle": f"axe:{a['nom']}", "sorte": "axe", "groupe": "repos", "objet": None, "ancre": ancre, "sens": dedans,
                         "priorite": 5, "filet": False})
    sc["fibres"] = _fibres(r, mat, geo, demandes, couplee, note) if ok else {}
    sc["etiquettes"] = _placer(demandes, textes, px, s, vue, grille, modele, note)
    _rapprocher_v(sc, geo["g"])
    return sc


def _rapprocher_v(sc: Dict, g: float) -> None:
    """La cote v suit son étiquette (relecture du 07/12/2026 : au téléphone, « v haut = 544,894 » se posait à 69 px de sa
    ligne, faute de place à côté de la matière). Quand l'étiquette n'a pu se poser contre sa ligne, la ligne vient contre
    elle, du côté où elle était : v est l'écart de deux droites parallèles (la fibre et l'axe de G), il se cote n'importe
    où le long d'elles. Rien d'autre ne bouge."""
    for e in sc["etiquettes"]:
        f = sc["fibres"].get(e["cle"].split(":", 1)[1]) if e["sorte"] == "v" and e["place"] else None
        if not f:
            continue
        u = f["direction"]
        p = (u[1], -u[0])                                  # le long de la fibre
        de, a = f["cote_v"]["de"], f["cote_v"]["a"]
        sl = de[0] * p[0] + de[1] * p[1]
        b = e["boite"]
        ps = [y * p[0] + z * p[1] for y in b[:2] for z in b[2:]]
        if min(ps) - g <= sl <= max(ps) + g:
            continue
        q = max(ps) + 0.5 * g if sl > max(ps) else min(ps) - 0.5 * g
        f["cote_v"] = _seg(_plus(de, p, q - sl), _plus(a, p, q - sl))


def _fibres(r: Dict, mat, geo: Dict, demandes: List[Dict], couplee: bool, note: bool = False) -> Dict:
    """La géométrie des fibres (trait, axe de G parallèle, cote v, fibre d'origine) et les étiquettes de leur
    explication (« v », « avant · enlevée par », l'écart)."""
    g, o, h = geo["g"], geo["o"], geo["h"]
    G = (r["yG"], r["zG"])
    out = {}
    marge = 2.0 * g
    cles = COTES_FIBRES + (("1+", "1-", "2+", "2-") if couplee and not note else ())
    for k in cles:
        f = r["fibres"].get(k)
        if not f or f.get("W") is None:
            continue
        u = f["direction"]
        p = (u[1], -u[0])                                  # le long de la fibre
        smin = -_support(mat, (-p[0], -p[1]))
        smax = _support(mat, p)
        fu = u[0] * f["point"][0] + u[1] * f["point"][1]
        gu = u[0] * G[0] + u[1] * G[1]

        def pt(sp: float, su: float) -> Tuple[float, float]:
            return (sp * p[0] + su * u[0], sp * p[1] + su * u[1])

        sl = smax + g
        x = {"direction": list(u), "point": list(f["point"]), "points": [list(q) for q in f["points"]], "v": f["v"],
             "trait": _seg(pt(smin - marge, fu), pt(smax + marge, fu)), "axe_G": _seg(pt(smin - marge, gu), pt(smax + marge, gu)),
             "cote_v": _seg(pt(sl, gu), pt(sl, fu)), "origine": None, "enlevee_par": list(f.get("enlevee_par") or [])}
        groupe = f"explication:W:{k}"
        demandes.append({"cle": f"v:{k}", "sorte": "v", "groupe": groupe, "objet": None, "ancre": pt(sl + 0.5 * g, 0.5 * (fu + gu)),
                         "sens": p, "priorite": 6, "filet": False})
        og = f.get("origine") or {}
        if og.get("ecart", 0.0) > 0.0:
            f0 = u[0] * og["point"][0] + u[1] * og["point"][1]
            x["origine"] = {"point": list(og["point"]), "ecart": og["ecart"], "trait": _seg(pt(smin - marge, f0), pt(smax + marge, f0))}
            demandes.append({"cle": f"origine:{k}", "sorte": "origine", "groupe": groupe, "objet": None,
                             "ancre": pt(smin - marge, f0 + 0.8 * h), "sens": tuple(u), "priorite": 6, "filet": False})
            fp = u[0] * f["point"][0] + u[1] * f["point"][1]
            sp = p[0] * f["point"][0] + p[1] * f["point"][1]
            if not note:
                demandes.append({"cle": f"ecart:{k}", "sorte": "ecart", "groupe": groupe, "objet": None,
                                 "ancre": pt(sp + g, 0.5 * (fp + f0)), "sens": p, "priorite": 6, "filet": False})
        out[k] = x
    return out


# ================================================================================================ le placeur
def _candidats(ancre, sens, pas: float):
    yield ancre
    base = math.atan2(sens[1], sens[0]) if sens else 0.0
    ordre = [0]
    for j in range(1, DIRECTIONS // 2 + 1):
        ordre.extend((j, -j) if j < DIRECTIONS // 2 else (j,))
    angles = [(math.cos(base + j * 2.0 * math.pi / DIRECTIONS), math.sin(base + j * 2.0 * math.pi / DIRECTIONS)) for j in ordre]
    for k in range(1, ANNEAUX + 1):
        rk = k * pas
        for c, sn in angles:
            yield (ancre[0] + rk * c, ancre[1] + rk * sn)


def _placer(demandes: List[Dict], textes, px: float, s: float, vue, grille: _Grille, modele, ensemble: bool = False) -> List[Dict]:
    """Pose chaque étiquette (voir l'en-tête du module) ; les groupes « repos » d'abord, puis les autres. ``ensemble`` :
    les explications de toutes les fibres s'évitent entre elles (le croquis de la note les montre toutes)."""
    ordre = sorted(range(len(demandes)), key=lambda i: (demandes[i]["groupe"] != "repos", demandes[i]["groupe"], demandes[i]["priorite"], i))
    poses: Dict[str, List] = {}
    out: List[Optional[Dict]] = [None] * len(demandes)
    contours = {}
    for i in modele.instances:
        if i["copie"] == 0 and i["contours"]:
            contours[i["objet"]] = [e for c in i["contours"] for e in c]
    for k in ordre:
        d = demandes[k]
        w, hh = _taille(textes, d["cle"], d["sorte"], px)
        w, hh = w * s, hh * s
        cle_g = "explication" if ensemble and d["groupe"].startswith("explication:") else d["groupe"]
        voisins = poses.setdefault("repos", []) + (poses.setdefault(cle_g, []) if cle_g != "repos" else [])
        choisi, place = None, False
        # l'ancre ramenée dans la vue (une étiquette au bout d'un trait qui touche le bord part de la place la plus
        # proche où elle tient entière)
        ancre = (min(max(d["ancre"][0], vue[0] + 0.5 * w), vue[1] - 0.5 * w), min(max(d["ancre"][1], vue[2] + 0.5 * hh), vue[3] - 0.5 * hh))
        for (cy, cz) in _candidats(ancre, d["sens"], PAS_ANNEAU * hh):
            b = (cy - 0.5 * w, cy + 0.5 * w, cz - 0.5 * hh, cz + 0.5 * hh)
            if b[0] < vue[0] or b[1] > vue[1] or b[2] < vue[2] or b[3] > vue[3]:
                continue
            if any(_chevauchent(b, x) for x in voisins) or not grille.libre(b):
                continue
            choisi, place = b, True
            break
        if choisi is None:
            cy, cz = d["ancre"]
            choisi = (cy - 0.5 * w, cy + 0.5 * w, cz - 0.5 * hh, cz + 0.5 * hh)
        poses[cle_g].append(choisi)
        c = ((choisi[0] + choisi[1]) / 2, (choisi[2] + choisi[3]) / 2)
        filet = None
        if d["filet"] and d["objet"] in contours:
            q = _proche_sur(contours[d["objet"]], c)
            if q is not None:
                filet = [_p(_bord(choisi, c, q)), _p(q)]
        out[k] = {"cle": d["cle"], "sorte": d["sorte"], "groupe": d["groupe"], "objet": d["objet"], "centre": _p(c),
                  "boite": [float(x) for x in choisi], "taille": [w / s, hh / s], "ancre": _p(d["ancre"]), "filet": filet, "place": place}
    return out


def _bord(b, c, q) -> Tuple[float, float]:
    """Le point où le segment c → q (c au centre de la boîte b) sort de la boîte."""
    dy, dz = q[0] - c[0], q[1] - c[1]
    t = 1.0
    if dy:
        t = min(t, ((b[1] if dy > 0 else b[0]) - c[0]) / dy)
    if dz:
        t = min(t, ((b[3] if dz > 0 else b[2]) - c[1]) / dz)
    return (c[0] + t * dy, c[1] + t * dz)
