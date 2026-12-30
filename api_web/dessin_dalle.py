# -*- coding: utf-8 -*-
"""Les dessins d'une section de DALLE en béton armé, à l'échelle (mm), à partir de ce que le moteur ``beton/dalle`` a
calculé : l'épaisseur h, la largeur de la bande b, et pour chaque face (inf. / sup.) et chaque direction (X / Y) les
couches d'armatures — treillis, barres Ø/e, « n barres » — avec l'axe de chaque couche tel que le moteur le retient
(automatique ou saisi). Rien n'est recalculé ici.

Deux vues par section :
- la COUPE : deux coupes de la bande à la même échelle, perpendiculaires à la direction principale puis à la
  secondaire ; les barres coupées sont des points (Ø réel), les barres parallèles au plan de coupe des traits (épaisseur
  = Ø) ; cotes h, largeur vue, axes des couches de base et hauteur utile d de la face TENDUE de la direction en points
  (la supérieure quand son moment l'emporte, comme la coupe de la poutre) ; la légende donne l'axe de chaque couche ;
- le PLAN des nappes : la nappe inférieure et la nappe supérieure vues de dessus, barres X horizontales et barres Y
  verticales à leur espacement réel, cotes de la vue et des espacements, repère des directions (la principale en gras).

Conventions de dessin (pas des données de calcul) : la bande est une tranche d'une dalle continue, bordée de lignes de
rupture ; au-delà de 1,20 m, seule sa partie centrale est dessinée (la cote le dit). Les barres d'une couche de base sont
centrées sur la bande, celles d'un renfort intercalées d'une demi-maille (la convention de la note PDF du bureau) ; les
« n barres » sont réparties également dans la bande. Couleurs : la base en acier foncé, chaque renfort dans sa couleur.

Les NIVEAUX (docs/site/DALLES_FUSION.md, § 4) : chaque couche — base ou renfort, direction coupée ou parallèle — est
dessinée à l'axe que le moteur a UTILISÉ, ``couches[j]["e"]`` du résultat (imposé, automatique du moteur, ou automatique
du site écrit dans la copie envoyée au moteur : api_web/dalle_positions.py). Le dessin ne recalcule aucun niveau : deux
directions au même niveau sur la coupe, c'est le calcul qui les y a posées (un axe saisi) ; à des niveaux distincts —
la direction secondaire, base et renforts, posée sur la principale, toujours depuis le 09/11/2026 —, c'est qu'il les y a
comptées. La cote de d est h − y_G du calcul, pour la face tendue de la direction coupée. Une couche que le site a posée
sur la nappe principale (``empilee``, posé par ``dalle_positions.annoter`` : base ou renfort secondaire) le dit dans la
légende, avec ce qui la porte (``sur`` : la base principale, ou un renfort principal plus haut qu'elle — S5).

LA LÉGENDE (DAL5, 13/11/2026 — le propriétaire : « éviter de répéter inutilement la même désignation de treillis dans les
deux coupes ; une identification commune doit suffire ; les renforts spécifiques à chaque direction conservent leurs
propres annotations ») : UNE légende sous les deux coupes, une colonne par nappe, où chaque armature est nommée une
fois — un treillis unique (``treillis_nappe`` : la règle de l'écran des armatures, api_web/dalle_nappes.mode) en une
entrée « Treillis a/b/ea/eb · porteurs Y », l'axe de ses fils dans chaque direction en seconde ligne ; chaque autre
couche avec son repère (« Y » pour une base de barres, « R1 Y » pour un renfort : les repères de la rubrique Armatures),
son armature, son axe et sa pose. La pastille d'une entrée est un point de la couleur de la couche (ses barres coupées)
et un trait de sa teinte (ses barres parallèles au plan) : elle se lit dans les deux coupes. Chaque coupe porte un
titre simple, la direction dont les barres sont coupées : « Direction Y · principale », « Direction X ».

Le style est celui des dessins du site (api_web/dessin_poutre.py) : traits noirs, béton gris clair, cotes fines,
sollicitations en rouge. Les textes venus de l'état (noms) sont échappés ici.

Les PIÈCES (l'établi compact, js/compact.js) : avec le rang ``i`` de la section, chaque couche est un groupe
``<g class="pc couche" data-sel="s<i>.<face>-<j>">`` (ses points dans une coupe, ses traits dans l'autre et dans le
plan), le béton ``s<i>.beton`` et les sollicitations ``s<i>.efforts`` — les mêmes clés que les lignes des données
(``data-cible``, api_web/plaque_compact.py) : un clic sur l'une montre l'autre.

(étape 5, E2b) L'ÉCRAN reçoit chaque dessin en deux compositions (``coupe_ecran``, ``plan_ecran``, ``toutes_ecran`` ;
``dessin_formats``) : la même bande, les textes agrandis de ``k`` jusqu'à 9 px au moins ; sur la feuille large, les deux
coupes l'une sous l'autre ou de front, selon ce qui les montre le plus grandes (une dalle épaisse : de front) ; au
téléphone, tout l'un sous l'autre.
"""
import re
from html import escape
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import commun as C
from . import dalle_nappes as NAP
from . import dessin_formats as DF
from .traits import dixieme as _f

ENCRE, BETON, COTE, EFFORT = "#15181F", "#E6EAEF", "#7F8C9A", "#9C3341"
PAPIER_PLAN = "#F1F3F6"
COULEURS = ("#1F2A3D", "#1F5FA8", "#A9670F", "#23704A")     # la base, puis les renforts 1, 2, 3 (barres coupées, plan)
TEINTES = ("#A3AEC0", "#93B9E6", "#E2BE84", "#8FC7A6")      # les mêmes, en clair : barres parallèles au plan de coupe
POLICE = "system-ui,Arial,sans-serif"
LARGEUR_VUE_MAX = 1200.0                                     # mm : au-delà, la bande est dessinée en partie


def _mm(x: float) -> str:
    """Une cote en mm, à la française : « 1 000 », « 35 », « 32,5 »."""
    return C.saisie(round(x, 1), 0, 1)


def _txt(x, y, t, taille, ancre="middle", couleur=ENCRE, gras=True, extra="") -> str:
    poids = ' font-weight="600"' if gras else ""
    return (f'<text x="{_f(x)}" y="{_f(y)}" text-anchor="{ancre}" font-size="{_f(taille)}" fill="{couleur}" '
            f'font-family="{POLICE}"{poids}{extra}>{t}</text>')


def _ligne(x1, y1, x2, y2, couleur=COTE, ep=1.0, extra="") -> str:
    return (f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{couleur}" '
            f'stroke-width="{_f(ep)}"{extra}/>')


def _cote_h(x1, x2, y, texte, u) -> str:
    """Une cote horizontale : ligne, deux traits obliques, le nombre au-dessus."""
    t = 0.28 * u
    return (_ligne(x1, y, x2, y, COTE, 0.05 * u) + _ligne(x1 - t, y + t, x1 + t, y - t, ENCRE, 0.06 * u)
            + _ligne(x2 - t, y + t, x2 + t, y - t, ENCRE, 0.06 * u) + _txt((x1 + x2) / 2, y - 0.35 * u, texte, 0.8 * u))


def _cote_v(x, y1, y2, texte, u, droite=False, taille=0.8) -> str:
    """Une cote verticale : le nombre tourné le long de la ligne — ou écrit à l'horizontale, à côté, quand elle est trop
    courte pour le porter (l'axe d'un lit à 35 mm du parement, l'épaisseur d'une prédalle)."""
    t = 0.28 * u
    ym = (y1 + y2) / 2
    out = (_ligne(x, y1, x, y2, COTE, 0.05 * u) + _ligne(x - t, y1 + t, x + t, y1 - t, ENCRE, 0.06 * u)
           + _ligne(x - t, y2 + t, x + t, y2 - t, ENCRE, 0.06 * u))
    if _couchee(y2 - y1, texte, taille, u):
        return out + _txt(x + (0.4 if droite else -0.4) * u, ym + 0.35 * taille * u, texte, taille * u, ancre="start" if droite else "end")
    xt = x + (0.95 * u if droite else -0.4 * u)
    return out + _txt(xt, ym, texte, taille * u, extra=f' transform="rotate(-90 {_f(xt)} {_f(ym)})"')


def _couchee(longueur: float, texte: str, taille: float, u: float) -> float:
    """La largeur d'une cote verticale écrite À CÔTÉ de sa ligne, quand celle-ci est trop courte pour la porter (0 : le long)."""
    w = C.largeur_ecran(texte, taille * u, True)
    return w if longueur < 0.92 * w else 0.0


def cotes_de_cote(bord: float, colonnes: Sequence[Sequence[Tuple[float, float, str, float]]], u: float, droite: bool) -> Tuple[str, float, List[float]]:
    """Les cotes verticales d'un côté d'une coupe, en COLONNES depuis son ``bord`` : chaque colonne [(y1, y2, texte, taille)], la
    suivante au-delà de ce que la précédente écrit — une cote trop courte s'écrit à côté de sa ligne et prend de la place :
    « d = 65 » sortait du dessin d'une dalle de 10 cm. (svg, la place prise au-delà du bord, l'abscisse de chaque colonne)."""
    g, x, place, xs, s = [], 0.0, 0.0, [], 1.0 if droite else -1.0
    for colonne in colonnes:
        x += 1.3 * u if not xs else max(2.0 * u, place - x + 0.5 * u)
        xs.append(bord + s * x)
        g += [_cote_v(xs[-1], y1, y2, t, u, droite=droite, taille=taille) for y1, y2, t, taille in colonne]
        larges = [_couchee(y2 - y1, t, taille, u) for y1, y2, t, taille in colonne]
        place = x + max([(0.4 * u + w) if w else ((1.15 if droite else 0.45 + taille) * u) for w, (_a, _b, _t, taille) in zip(larges, colonne)], default=0.0)
    return "".join(g), place, xs


def _attache(x1, y1, x2, y2, u) -> str:
    return _ligne(x1, y1, x2, y2, COTE, 0.04 * u, f' stroke-dasharray="{_f(0.2 * u)} {_f(0.15 * u)}"')


def _rupture_v(x, y1, y2, u) -> str:
    """Une ligne de rupture verticale (la bande continue au-delà) : un trait fin brisé en son milieu."""
    m, z = (y1 + y2) / 2, min(0.7 * u, 0.3 * (y2 - y1))
    pts = [(x, y1 - 0.4 * u), (x, m - z), (x + 0.45 * z, m - 0.35 * z), (x - 0.45 * z, m + 0.35 * z), (x, m + z), (x, y2 + 0.4 * u)]
    return (f'<polyline points="{" ".join(f"{_f(a)},{_f(b)}" for a, b in pts)}" fill="none" stroke="{ENCRE}" '
            f'stroke-width="{_f(0.05 * u)}"/>')


def _fleche(x1, y1, x2, y2, u, couleur=ENCRE, ep=None) -> str:
    """Une flèche du repère des directions."""
    import math
    ep = ep or 0.07 * u
    a = math.atan2(y2 - y1, x2 - x1)
    L, w = 0.45 * u, 0.2 * u
    bx, by = x2 - L * math.cos(a), y2 - L * math.sin(a)
    p1 = (bx + w * math.sin(a), by - w * math.cos(a))
    p2 = (bx - w * math.sin(a), by + w * math.cos(a))
    return (_ligne(x1, y1, bx, by, couleur, ep)
            + f'<polygon points="{_f(x2)},{_f(y2)} {_f(p1[0])},{_f(p1[1])} {_f(p2[0])},{_f(p2[1])}" fill="{couleur}"/>')


# ------------------------------------------------------------------ la position des barres (convention de dessin)
def positions(c: Dict, b_mm: float, j: int) -> List[float]:
    """Les abscisses (mm, depuis le bord de la bande) des barres d'une couche : « n barres » réparties également dans la
    bande (une demi-maille aux bords) ; treillis et barres à leur espacement, autant de barres que la bande en porte
    (b / e arrondi), centrées sur la bande (base) ou intercalées d'une demi-maille (renfort)."""
    if c["type"] == "n_barres":
        pas = b_mm / c["n"]
        return [pas * (k + 0.5) for k in range(c["n"])]
    pas = float(c["esp"])
    n = max(1, round(b_mm / pas))
    debut = (b_mm - (n - 1) * pas) / 2
    xs = [debut + k * pas for k in range(n)]
    if j > 0:
        xs = [x + pas / 2 for x in xs if x + pas / 2 < b_mm]
    return xs


def fenetre(b_mm: float) -> Tuple[float, float]:
    """La partie dessinée de la bande : (début, largeur), centrée, d'au plus LARGEUR_VUE_MAX."""
    W = min(b_mm, LARGEUR_VUE_MAX)
    return (b_mm - W) / 2, W


def _couleur(j: int) -> str:
    return COULEURS[j % len(COULEURS)]


def piece(i: Optional[int], cle: str, contenu: str, classe: str = "couche") -> str:
    """Une pièce cliquable du dessin (l'établi compact) : ``contenu`` dans un groupe ``data-sel="s<i>.<cle>"`` ; sans
    rang de section, le contenu seul."""
    if i is None or not contenu:
        return contenu
    return f'<g class="pc {classe}" data-sel="s{i}.{escape(cle)}">{contenu}</g>'


def _teinte(j: int) -> str:
    return TEINTES[j % len(TEINTES)]


def _texte_vue(b_mm: float, W: float) -> str:
    return f"b = {_mm(b_mm)}" if W >= b_mm else f"{_mm(W)} vus sur b = {_mm(b_mm)}"


# ------------------------------------------------------------------ la légende commune (DAL5)
def treillis_nappe(s: Dict, cote: str) -> Optional[Dict]:
    """Le treillis UNIQUE de la nappe ``cote`` (« inf » | « sup ») de la section CALCULÉE ``s`` — ses deux bases, l'une
    la transposée de l'autre —, ``{"designation": vue depuis les porteurs, "porteurs": « x » | « y »}``, sinon None. La
    règle est celle de la rubrique Armatures (api_web/dalle_nappes.mode : une source), lue sur les couches du résultat
    (« valeur » y porte la désignation)."""
    vue = {"faces": {f"{cote}_{dk}": {"couches": [{"type": c["type"], "treillis": c.get("valeur")}
                                                  for c in s["faces"][f"{cote}_{dk}"]["couches"]]} for dk in ("x", "y")}}
    m = NAP.mode(vue, cote, s["principale"])
    if m["mode"] not in ("treillis", "treillis_renforts"):
        return None
    return {"designation": m["treillis"], "porteurs": m["porteurs"]}


def pose_dalle(c: Dict, principale: str, fil: bool = False) -> str:
    """Ce que la légende d'une dalle dit de la pose d'une couche : sur quoi le site l'a posée (``sur_court`` de
    dalle_positions.annoter : « la base Y », « renfort Y »), « axe saisi » pour un axe imposé dans l'état, sinon rien (la
    règle du moteur). ``fil`` : un fil d'un treillis unique — ses deux directions sont soudées, l'une sur l'autre :
    « sur la base Y » n'apprend rien, seul un axe saisi se dit."""
    if c.get("empilee") and not fil:
        return f"sur {c.get('sur_court') or 'la base ' + principale.upper()}"
    if not c.get("auto", True):
        return "axe saisi"
    return ""


def entrees_nappe(s: Dict, cote: str, principale: str, pose: Callable[..., str]) -> List[Tuple[int, str, str]]:
    """Les entrées de la légende d'une NAPPE, chaque armature nommée UNE fois pour les deux coupes : ``(rang de couleur,
    texte, seconde ligne)``. Un treillis unique : « Treillis a/b/ea/eb · porteurs Y », et en seconde ligne l'axe de ses
    fils, direction principale d'abord (« axes : Y à 35 · X à 45 », la pose des fils si elle se dit) ; puis chaque autre
    couche, la direction principale d'abord, avec son repère — « Y » (une base de barres), « R1 Y » (un renfort) —, son
    armature, son axe et sa pose (``pose(c, fil=False)``)."""
    autre = "x" if principale == "y" else "y"
    t = treillis_nappe(s, cote)
    out = []
    if t is not None:
        fils = [(dk, s["faces"][f"{cote}_{dk}"]["couches"][0]) for dk in (principale, autre)]
        ps = [pose(c, fil=True) for _, c in fils]
        if ps[0] == ps[1]:
            axes = " · ".join(f"{dk.upper()} à {_mm(c['e_reel'] * 10.0)}" for dk, c in fils) + (f" · {ps[0]}" if ps[0] else "")
        else:
            axes = " · ".join(f"{dk.upper()} à {_mm(c['e_reel'] * 10.0)}" + (f" {p}" if p else "") for (dk, c), p in zip(fils, ps))
        out.append((0, f"Treillis {t['designation']} · porteurs {t['porteurs'].upper()}", f"axes : {axes}"))
    for dk in (principale, autre):
        for j, c in enumerate(s["faces"][f"{cote}_{dk}"]["couches"]):
            if j == 0 and t is not None:
                continue
            p = pose(c)
            out.append((j, f"{dk.upper() if j == 0 else f'R{j} {dk.upper()}'} · {c['libelle']} · axe à {_mm(c['e_reel'] * 10.0)}"
                        + (f" · {p}" if p else ""), ""))
    return out


def rappel_jeu(dalle: Dict) -> str:
    """La ligne discrète sous la légende des coupes : les barres à leur position réelle, le jeu de pose et l'arrondi
    dans le calcul seulement (``C.rappel_jeu``, la même pour la poutre)."""
    return C.rappel_jeu(dalle.get("jeu_premier_lit"), dalle.get("arrondi"), "Barres dessinées")


def rappel_replie(dalle: Dict, y: float, largeur: float, u: float) -> Tuple[str, float]:
    """Le rappel du jeu de pose (``rappel_jeu``) posé à x = 0 sous la légende, REPLIÉ à ``largeur`` (de x = 0 au bord
    droit de la vue) par l'estimation de l'écran (``C.replier``) : (son SVG, la hauteur qu'il prend). (Lot DH, étape 4,
    K1.6 — décision du bureau du 19/12/2026 : sur une seule ligne, il sortait de la vue d'une bande étroite — 118 unités
    au-delà du bord pour une bande de 20 cm ; tests/test_saisies_beton.py le mesure, dalle et prédalle.)"""
    note = rappel_jeu(dalle)
    if not note:
        return "", 0.0
    fs = 0.72 * u
    lignes = C.replier(note, largeur, fs)
    svg = "".join(_txt(0.0, y + k * 1.25 * fs, escape(ligne), fs, ancre="start", couleur=COTE, gras=False)
                  for k, ligne in enumerate(lignes))
    return svg, 1.0 * u + (len(lignes) - 1) * 1.25 * fs


def legende_nappes(s: Dict, principale: str, W: float, u: float, y0: float, pose: Callable[..., str],
                   taille: float = 0.78, large: float = 0.0) -> Tuple[str, float]:
    """La légende COMMUNE des coupes d'une section, posée à l'ordonnée ``y0`` : (svg, hauteur occupée). La nappe
    inférieure à gauche, la supérieure à droite — l'une sous l'autre quand la bande est étroite, comme l'ancienne
    légende ; chaque entrée (``entrees_nappe``) précédée de sa pastille : un point de la couleur de la couche, un trait
    de sa teinte. ``large`` : la largeur de la légende (0 : W + 4,6 u) ; une entrée plus longue que sa colonne se replie."""
    g = []
    large = large or W + 4.6 * u
    deux_colonnes = large >= 32 * u                 # sinon (bande étroite) la supérieure sous l'inférieure
    place = (large / 2 if deux_colonnes else large) - 2.0 * u
    y, bas = y0, y0
    for k, cote in enumerate(("inf", "sup")):
        xl = k * large / 2 if deux_colonnes else 0.0
        if k == 1:
            y = y0 if deux_colonnes else bas + 1.5 * u
        g.append(_txt(xl, y, NAP.TITRES[cote], taille * u, ancre="start", couleur=COTE))   # « Armature inférieure »
        for j, texte, second in entrees_nappe(s, cote, principale, pose):
            y += 1.22 * u
            g.append(f'<circle cx="{_f(xl + 0.3 * u)}" cy="{_f(y - 0.3 * u)}" r="{_f(0.26 * u)}" fill="{_couleur(j)}"/>'
                     + _ligne(xl + 0.65 * u, y - 0.3 * u, xl + 1.3 * u, y - 0.3 * u, _teinte(j), 0.24 * u))
            for n, ligne in enumerate(C.replier(texte, place, 0.92 * taille * u)):      # (0,92 : la table de l'écran est prudente)
                y += 1.02 * u if n else 0.0
                g.append(_txt(xl + 1.6 * u, y, escape(ligne), taille * u, ancre="start", gras=False))
            for ligne in C.replier(second, place, 0.92 * taille * u) if second else []:
                y += 1.02 * u
                g.append(_txt(xl + 1.6 * u, y, escape(ligne), taille * u, ancre="start", couleur=COTE, gras=False))
        bas = max(bas, y)
    return "".join(g), bas + 0.6 * u - y0


def entrees_plan(s: Dict, cote: str, principale: str, pose: Optional[Callable[..., str]] = None) -> List[Tuple[int, str, bool]]:
    """Les entrées de la légende du PLAN d'une nappe, chaque armature nommée une fois (comme les coupes) : ``(rang de
    couleur, texte, gras)`` — un treillis unique « Treillis a/b/ea/eb · porteurs Y verticaux », puis chaque autre couche
    avec son repère et son sens (« R1 Y · 3 Ø12 · verticales ») ; ``pose`` (la prédalle) ajoute où elle est posée. La
    base de la direction principale (ou le treillis) en gras."""
    autre = "x" if principale == "y" else "y"
    t = treillis_nappe(s, cote)
    out = []
    if t is not None:
        sens = "horizontaux" if t["porteurs"] == "x" else "verticaux"
        out.append((0, f"Treillis {t['designation']} · porteurs {t['porteurs'].upper()} {sens}", True))
    for dk in (principale, autre):
        for j, c in enumerate(s["faces"][f"{cote}_{dk}"]["couches"]):
            if j == 0 and t is not None:
                continue
            p = pose(c) if pose else ""
            out.append((j, f"{dk.upper() if j == 0 else f'R{j} {dk.upper()}'} · {c['libelle']} · "
                           f"{'horizontales' if dk == 'x' else 'verticales'}" + (f" · {p}" if p else ""),
                        dk == principale and j == 0))
    return out


# ------------------------------------------------------------------ la coupe
def niveaux(s: Dict, dk: str, h_mm: float) -> Tuple[List[Tuple[str, str, int, Dict, float]], float]:
    """Les couches d'une coupe, celles de la direction coupée ``dk`` d'abord, avec l'axe de chacune depuis le dessus du béton
    ((face, direction, rang, couche, y)) ; et le bas du dessin (la dalle, ou la barre qui en sort)."""
    couches = []
    for cote in ("inf", "sup"):
        for d_ in (dk, "x" if dk == "y" else "y"):
            for j, c in enumerate(s["faces"][f"{cote}_{d_}"]["couches"]):
                y = (h_mm - c["e_reel"] * 10.0) if cote == "inf" else c["e_reel"] * 10.0
                couches.append((cote, d_, j, c, y))
    y_bas = max([h_mm] + [y + c["d"] / 2 for *_, c, y in couches])
    return couches, y_bas


def barres(couches: Sequence[Tuple[str, str, int, Dict, float]], dk: str, i: Optional[int], b_mm: float, yc: float, u: float) -> str:
    """Les barres d'une coupe, sous le dessus du béton ``yc`` : celles de l'autre direction en traits (épaisseur = Ø), puis
    celles de la direction coupée ``dk`` en points."""
    x0, W = fenetre(b_mm)
    g = []
    for cote, d_, j, c, y in couches:
        if d_ != dk:
            g.append(piece(i, f"{cote}_{d_}-{j}", _ligne(0, yc + y, W, yc + y, _teinte(j), max(c["d"], 0.04 * u))))
    for cote, d_, j, c, y in couches:
        if d_ == dk:
            r = c["d"] / 2
            points = ""
            for x in positions(c, b_mm, j):
                xv = x - x0
                if r <= xv <= W - r:
                    points += (f'<circle cx="{_f(xv)}" cy="{_f(yc + y)}" r="{_f(r)}" fill="{_couleur(j)}" stroke="#FFFFFF" '
                               f'stroke-width="{_f(max(0.3 * r, 0.03 * u))}" paint-order="stroke"/>')
            g.append(piece(i, f"{cote}_{d_}-{j}", points))
    return "".join(g)


def cotes_droite(s: Dict, dk: str, h_mm: float, W: float, yc: float, u: float) -> Tuple[str, float]:
    """À droite d'une coupe : l'axe des bases de la direction coupée ``dk``, puis sa hauteur utile ; (svg, place)."""
    g = []
    lits = []
    for cote in ("inf", "sup"):
        c = s["faces"][f"{cote}_{dk}"]["couches"][0]
        y = (h_mm - c["e_reel"] * 10.0) if cote == "inf" else c["e_reel"] * 10.0
        y_face = h_mm if cote == "inf" else 0.0
        g.append(_attache(W + 0.2 * u, yc + y, W + 1.7 * u, yc + y, u))
        lits.append((yc + min(y, y_face), yc + max(y, y_face), _mm(c["e_reel"] * 10.0), 0.8))
    # la hauteur utile de la face TENDUE de la direction coupée (sup. si son moment l'emporte, comme la poutre) : du
    # parement comprimé au centre de gravité des couches tendues
    tendue = "sup" if s[f"M{dk}_sup"] > s[f"M{dk}_inf"] else "inf"
    yG = s["faces"][f"{tendue}_{dk}"]["yG"] * 10.0
    if tendue == "inf":
        y1, y2 = yc, yc + h_mm - yG          # du dessus du béton au centre de gravité des couches inférieures
    else:
        y1, y2 = yc + yG, yc + h_mm          # du centre de gravité des couches supérieures au dessous du béton
    cotes_d, droite, xs = cotes_de_cote(W, [lits, [(y1, y2, f"d = {_mm(h_mm - yG)}", 0.8)]], u, True)
    g.append(_attache(W + 0.2 * u, y1, xs[1] + 0.4 * u, y1, u) + _attache(W + 0.2 * u, y2, xs[1] + 0.4 * u, y2, u) + cotes_d)
    return "".join(g), droite


def _coupe(s: Dict, dk: str, principale: str, b_mm: float, h_mm: float, u: float, y0: float,
           i: Optional[int] = None) -> Tuple[str, float, float, float]:
    """Une coupe de la bande perpendiculaire à la direction ``dk`` (ses barres en points, celles de l'autre direction en
    traits), posée à l'ordonnée ``y0`` : (svg, hauteur occupée, place des cotes à gauche, à droite) — un groupe
    ``data-coupe="<dk>"``. Sa légende est COMMUNE aux deux coupes, sous elles (``legende_nappes``, DAL5)."""
    _x0, W = fenetre(b_mm)
    g = []
    # le titre de la coupe : la direction dont les barres sont coupées (DAL5 : simple, la direction dite)
    titre = f"Direction {dk.upper()}" + (" · principale" if dk == principale else "")
    g.append(_txt(0, y0 + 0.9 * u, escape(titre), 0.95 * u, ancre="start"))
    yc = y0 + 2.1 * u                                            # le dessus du béton
    # les niveaux : axe de chaque couche, depuis le dessus du béton
    couches, y_bas = niveaux(s, dk, h_mm)
    # le béton : un rectangle gris, dessus et dessous en trait fort, bordé de lignes de rupture (une tranche de dalle)
    g.append(piece(i, "beton", f'<rect x="0" y="{_f(yc)}" width="{_f(W)}" height="{_f(h_mm)}" fill="{BETON}"/>'
                   + _ligne(0, yc, W, yc, ENCRE, 0.09 * u) + _ligne(0, yc + h_mm, W, yc + h_mm, ENCRE, 0.09 * u), "beton"))
    g.append(_rupture_v(0, yc, yc + h_mm, u) + _rupture_v(W, yc, yc + h_mm, u))
    g.append(barres(couches, dk, i, b_mm, yc, u))
    # les cotes : h à gauche, la largeur vue dessous, à droite l'axe des bases et la hauteur utile de la direction coupée
    cotes_g, gauche, _xs = cotes_de_cote(0.0, [[(yc, yc + h_mm, f"h = {_mm(h_mm)}", 0.8)]], u, False)
    g.append(_attache(-0.3 * u, yc, -1.6 * u, yc, u) + _attache(-0.3 * u, yc + h_mm, -1.6 * u, yc + h_mm, u) + cotes_g)
    y_cote = yc + y_bas + 1.4 * u
    g.append(_cote_h(0, W, y_cote, _texte_vue(b_mm, W), u))
    cotes_d, droite = cotes_droite(s, dk, h_mm, W, yc, u)
    g.append(cotes_d)
    return f'<g data-coupe="{dk}">{"".join(g)}</g>', y_cote + 0.6 * u - y0, gauche, droite


def marges(coupes: Sequence[Tuple[str, float, float, float]], u: float, au_moins_g: float, au_moins_d: float) -> Tuple[float, float]:
    """Les marges (gauche, droite) d'une vue faite de ces coupes, l'une sous l'autre : la place de leurs cotes, 0,3 u au-delà."""
    return max([au_moins_g] + [c[2] + 0.3 * u for c in coupes]), max([au_moins_d] + [c[3] + 0.3 * u for c in coupes])


def _efforts(s: Dict) -> str:
    parts = []
    for dk in ("x", "y"):
        for cote in ("inf", "sup"):
            m = s[f"M{dk}_{cote}"]
            if m:
                parts.append(f"M<tspan font-size='70%' dy='.3em'>{dk},{cote}</tspan><tspan dy='-.21em'> = {C.saisie(m)}</tspan>")
    txt = " · ".join(parts)
    txt = (txt + " kN·m") if parts else "aucun moment"
    if s["V"]:
        txt += f" · V = {C.saisie(s['V'])} kN"
    return txt


def svg_coupe(ident: str, s: Dict, dalle: Dict, i: Optional[int] = None, k: float = 1.0, colonnes: int = 1) -> str:
    """Les deux coupes d'une section (la direction principale d'abord), à la même échelle, puis leur légende COMMUNE
    (``legende_nappes``) ; ``i`` : le rang de la section, pour ses pièces cliquables ; ``k`` : l'agrandissement des textes ;
    ``colonnes`` : 2 pour les deux coupes de front."""
    b_mm, h_mm = dalle["b"] * 10.0, dalle["h"] * 10.0
    _, W = fenetre(b_mm)
    u = k * max(W, 420.0) / 34.0
    p = s["principale"]
    g, y = [], 0.0
    if i is None:
        g.append(_txt(max(W, 27.8 * u) / 2, 0.2 * u, _efforts(s), 0.9 * u, couleur=EFFORT))
    # (l'établi compact, rang i : les efforts sont écrits UNE fois, dans la bande de l'en-tête de la vue, sans rouge)
    y = 0.9 * u if i is None else 0.0
    coupes = [_coupe(s, dk, p, b_mm, h_mm, u, y, i) for dk in (p, "x" if p == "y" else "y")]
    # (de front : la seconde coupe à droite des cotes de la première, et des siennes)
    pas = W + max(8.8 * u, coupes[0][3] + coupes[1][2] + 1.2 * u)
    mg, md = marges(coupes, u, 3.2 * u, 5.2 * u)
    if colonnes == 2:
        g.append(coupes[0][0] + f'<g transform="translate({_f(pas)} 0)">{coupes[1][0]}</g>')
        y += max(c[1] for c in coupes) + 0.8 * u
    else:
        haut = 0.0
        for morceau, hh, _g, _d in coupes:
            g.append(f'<g transform="translate(0 {_f(haut)})">{morceau}</g>' if haut else morceau)
            haut += hh + 0.8 * u
        y += haut
    # (une bande étroite garde la place des titres et de la légende)
    largeur = mg + pas + W + md if colonnes == 2 else max(mg + W + md, 28.0 * u)
    return legender(ident, f"Coupes de la dalle, section {s['nom']}", "".join(g), s, dalle, pose_dalle, y + 0.4 * u, mg, largeur, u, i)


def legender(ident: str, titre: str, coupes: str, s: Dict, dalle: Dict, pose: Callable[..., str], y0: float, mg: float, largeur: float,
             u: float, i: Optional[int]) -> str:
    """La vue finie : sous ses coupes, à l'ordonnée ``y0``, la légende COMMUNE des nappes, puis le rappel du jeu et de
    l'arrondi (dans le calcul seulement, dit discrètement — replié au bord droit de la vue, K1.6)."""
    legende, hl = legende_nappes(s, s["principale"], fenetre(dalle["b"] * 10.0)[1], u, y0,
                                 lambda c, fil=False: pose(c, s["principale"], fil), large=largeur - mg - 0.6 * u)
    note, hn = rappel_replie(dalle, y0 + hl + 0.5 * u, largeur - mg, u)
    y = y0 + (hl + hn) + 0.6 * u                    # (le bas du cadre : 0,6 u sous la dernière ligne, ses jambages compris)
    haut = -1.2 * u if i is None else -0.3 * u
    vb = f"{_f(-mg)} {_f(haut)} {_f(largeur)} {_f(y + 0.6 * u - haut - 1.2 * u)}"
    return (f'<svg id="{escape(ident)}" xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="100%" role="img" '
            f'aria-label="{escape(titre)}">{coupes}{legende}{note}</svg>')


def ecran(ident: str, titre: str, dessiner: Callable[[str, float, int], str], colonnes: Sequence[int]) -> str:
    """(étape 5, E2b) Une vue de l'écran, ses trois compositions : ``dessiner(ident, k, colonnes)``. Au PC et à la tablette,
    celle des dispositions ``colonnes`` qui montre le dessin le plus grand ; au téléphone, une seule colonne. La dalle et la
    prédalle."""
    def composer(nom: str, places, dispositions) -> str:
        return DF.assez_grand(lambda k: max((dessiner(f"{ident}_{nom}", k, n) for n in dispositions), key=lambda svg: DF.taille(svg, places)),
                              places, k_max=4.0)
    return DF.deux(ident, titre, composer("l", DF.PC, colonnes), composer("e", DF.ETROITES, (1,)), moyen=composer("m", DF.DEBOUT, colonnes))


def coupe_ecran(ident: str, s: Dict, dalle: Dict, i: Optional[int] = None) -> str:
    return ecran(ident, f"Coupes de la dalle, section {s['nom']}", lambda n, k, c: svg_coupe(n, s, dalle, i, k, c), (1, 2))


# ------------------------------------------------------------------ le plan des nappes
def entre_barres(s: Dict, cote: str, dk: str, b_mm: float, u: float) -> Optional[Tuple[float, float]]:
    """Les deux barres de la base ``dk`` de la nappe ``cote`` que le plan COTE : les plus proches du milieu de la vue (leurs
    abscisses dans la vue) ; None quand la vue en montre moins de deux."""
    x0, W = fenetre(b_mm)
    c = s["faces"][f"{cote}_{dk}"]["couches"][0]
    ps = [p - x0 for p in positions(c, b_mm, 0) if c["d"] / 2 + 0.1 * u < p - x0 < W - c["d"] / 2 - 0.1 * u]
    if len(ps) < 2:
        return None
    k = min(range(len(ps) - 1), key=lambda n: abs((ps[n] + ps[n + 1]) / 2 - W / 2))
    return ps[k], ps[k + 1]


def debord_plan(s: Dict, cote: str, b_mm: float, u: float) -> float:
    """La place que le plan de la nappe ``cote`` prend À DROITE de sa vue : la cote de l'espacement de ses barres X, dont le
    nombre s'écrit à côté de sa ligne quand elle est trop courte pour le porter (« 100 » entre deux barres à 100 mm, sur
    une bande de 2 m).
    (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : cette marge était fixe, 2,6 u ; avec la police de secours,
    plus large, « 100 » sortait de 3,8 px du plan. Elle vient désormais de la largeur PRUDENTE du nombre, 0,25 u d'air.)"""
    e = entre_barres(s, cote, "x", b_mm, u)
    if not e:
        return 0.0
    w = _couchee(e[1] - e[0], _mm(e[1] - e[0]), 0.8, u)
    return max(2.6 * u, 1.45 * u + w)


def _plan(s: Dict, cote: str, principale: str, b_mm: float, u: float, dx: float, i: Optional[int] = None, large: float = 0.0,
          dy: float = 0.0, fond: str = PAPIER_PLAN, pose: Optional[Callable[..., str]] = None) -> Tuple[str, float]:
    """La nappe ``cote`` vue de dessus, dans un carré de la largeur vue : barres X horizontales, Y verticales ; ``large`` :
    la largeur de sa légende (une entrée plus longue se replie). ``fond`` et ``pose`` sont pour la prédalle, qui dessine
    le même plan (api_web/dessin_predalle.py) : le fond du carré, et ce que la légende dit de la pose d'une couche
    (``entrees_plan``)."""
    x0, W = fenetre(b_mm)
    g = [f'<g transform="translate({_f(dx)} {_f(dy)})">']
    g.append(_txt(W / 2, -2.6 * u, NAP.TITRES[cote], 1.0 * u))   # « Armature inférieure » (plus « Nappe », 13/11/2026)
    # la limite de la vue (la nappe continue au-delà) : un trait mixte fin
    g.append(f'<rect x="0" y="0" width="{_f(W)}" height="{_f(W)}" fill="{fond}" stroke="{COTE}" stroke-width="{_f(0.05 * u)}" '
             f'stroke-dasharray="{_f(0.6 * u)} {_f(0.18 * u)} {_f(0.1 * u)} {_f(0.18 * u)}"/>')
    # l'ordre de pose : vue de dessus, la couche la plus haute recouvre les autres
    traits = []
    for dk in ("x", "y"):
        for j, c in enumerate(s["faces"][f"{cote}_{dk}"]["couches"]):
            haut = c["e_reel"] if cote == "inf" else -c["e_reel"]
            traits.append((haut, dk, j, c))
    traits.sort(key=lambda t: t[0])
    for _, dk, j, c in traits:
        ep = max(c["d"], 0.04 * u)
        marge = c["d"] / 2 + 0.1 * u          # une barre sur la limite de la vue ne se dessine pas
        barres = ""
        for p in positions(c, b_mm, j):
            v = p - x0
            if not marge < v < W - marge:
                continue
            if dk == "x":     # une barre X court suivant X : un trait horizontal, à l'ordonnée de sa position en Y
                barres += _ligne(0.1 * u, W - v, W - 0.1 * u, W - v, _couleur(j), ep)
            else:
                barres += _ligne(v, 0.1 * u, v, W - 0.1 * u, _couleur(j), ep)
        g.append(piece(i, f"{cote}_{dk}-{j}", barres))
    # les cotes : la vue en haut, l'espacement de la base X à droite, celui de la base Y dessous
    g.append(_cote_h(0, W, -1.0 * u, _texte_vue(b_mm, W), u))
    for dk in ("x", "y"):
        e = entre_barres(s, cote, dk, b_mm, u)
        if not e:
            continue
        a, b = e
        if dk == "x":
            g.append(_attache(W + 0.15 * u, W - a, W + 1.1 * u, W - a, u) + _attache(W + 0.15 * u, W - b, W + 1.1 * u, W - b, u)
                     + _cote_v(W + 0.8 * u, W - b, W - a, _mm(b - a), u, droite=True))
        else:
            g.append(_attache(a, W + 0.15 * u, a, W + 1.6 * u, u) + _attache(b, W + 0.15 * u, b, W + 1.6 * u, u)
                     + _cote_h(a, b, W + 1.3 * u, _mm(b - a), u))
    # la légende : chaque armature une fois (un treillis unique en une entrée), la direction principale d'abord
    y_leg = W + 3.0 * u
    n = 0
    for j, texte, gras in entrees_plan(s, cote, principale, pose):
        yy = y_leg + n * 1.35 * u
        g.append(_ligne(0, yy - 0.3 * u, 0.8 * u, yy - 0.3 * u, _couleur(j), 0.22 * u))
        for ligne in C.replier(texte, (large or W + 3.0 * u) - 1.1 * u, 0.74 * u, gras):
            g.append(_txt(1.1 * u, y_leg + n * 1.35 * u, escape(ligne), 0.8 * u, ancre="start", gras=gras))
            n += 1
    g.append("</g>")
    return "".join(g), y_leg + n * 1.35 * u


def _repere(x, y, u, principale: str) -> str:
    """Le repère des directions : X vers la droite, Y vers le haut ; la principale en trait fort, nommée dessous."""
    L = 2.2 * u
    out = _fleche(x, y, x + L, y, u, ep=(0.12 if principale == "x" else 0.06) * u)
    out += _fleche(x, y, x, y - L, u, ep=(0.12 if principale == "y" else 0.06) * u)
    out += _txt(x + L + 0.25 * u, y + 0.3 * u, "X", 0.9 * u, ancre="start", gras=principale == "x")
    out += _txt(x, y - L - 0.3 * u, "Y", 0.9 * u, gras=principale == "y")
    out += _txt(x + L + 1.5 * u, y + 0.3 * u, f"direction principale : {principale.upper()}", 0.78 * u, ancre="start",
                couleur=COTE, gras=False)
    return out


def svg_plan(ident: str, s: Dict, dalle: Dict, i: Optional[int] = None, k: float = 1.0, colonnes: int = 2,
             plan: Callable[..., Tuple[str, float]] = _plan, repere: Optional[Callable[..., str]] = None, ecart: float = 4.2) -> str:
    """Les nappes inférieure et supérieure d'une section, côte à côte (l'une sous l'autre : ``colonnes`` = 1), à la même échelle,
    avec le repère des directions ; ``i`` : le rang de la section, pour ses pièces cliquables ; ``k`` : l'agrandissement des
    textes. ``plan``, ``repere``, ``ecart`` : la nappe d'une prédalle, son repère (une phrase : sous les deux nappes, sur toute
    la largeur) et l'écart de ses nappes."""
    b_mm = dalle["b"] * 10.0
    _, W = fenetre(b_mm)
    u = k * max(W, 420.0) / 16.0
    p = s["principale"]
    gap = ecart * u
    large = max(W + 3.0 * u, 19.0 * u)              # (la place d'une nappe et de sa légende, seule sur sa colonne)
    if colonnes == 2:
        g1, h1 = plan(s, "inf", p, b_mm, u, 0.0, i, W + gap - 0.6 * u)
        g2, h2 = plan(s, "sup", p, b_mm, u, W + gap, i, W + 2.0 * u)
        largeur, bas = 2 * W + gap + 0.8 * u + debord_plan(s, "sup", b_mm, u), max(h1, h2)      # (la nappe supérieure est à droite)
        y_rep = (bas if repere else h1) + 2.8 * u   # le repère d'une dalle : sous la légende de la nappe inférieure
    else:
        g1, h1 = plan(s, "inf", p, b_mm, u, 0.0, i, large)
        g2, h2 = plan(s, "sup", p, b_mm, u, 0.0, i, large, h1 + 4.4 * u)
        largeur, bas = max(large, W + max(debord_plan(s, c, b_mm, u) for c in ("inf", "sup"))) + 0.8 * u, h1 + 4.4 * u + h2
        y_rep = bas + 2.8 * u
    rep = repere(0.3 * u, y_rep, u, p, largeur - 1.4 * u) if repere else _repere(0.3 * u, y_rep, u, p)
    haut = max(y_rep + 0.8 * u, bas)
    vb = f"{_f(-0.8 * u)} {_f(-3.8 * u)} {_f(largeur)} {_f(haut + 4.0 * u)}"
    return (f'<svg id="{escape(ident)}" xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="100%" role="img" '
            f'aria-label="Plan des armatures, section {escape(s["nom"])}">{g1}{g2}{rep}</svg>')


def plan_ecran(ident: str, s: Dict, dalle: Dict, i: Optional[int] = None) -> str:
    return ecran(ident, f"Plan des armatures, section {s['nom']}", lambda n, k, c: svg_plan(n, s, dalle, i, k, c), (2,))


# ------------------------------------------------------------------ toutes les sections (l'établi compact, vue « Toutes »)
def en_tete_section(s: Dict, i: int, y: float, large: float, u: float, efforts: str) -> Tuple[str, float]:
    """(vue « Toutes ») Le nom d'une section et ses sollicitations : sur une ligne, l'un à gauche, les autres à droite — sur
    deux quand un nom long les ferait se toucher. (svg, hauteur occupée)."""
    nom = s["titre"]

    def l_efforts(t: str) -> float:
        return C.largeur_ecran(re.sub(r"<[^>]+>", "", t), 0.8 * u)
    lignes = C.replier(nom, large, 0.98 * u, True)
    seul = len(lignes) == 1 and C.largeur_ecran(nom, 0.98 * u, True) + l_efforts(efforts) + u <= large
    g = "".join(_txt(0, y + 0.3 * u + 1.3 * u * n, escape(li), 1.05 * u, ancre="start") for n, li in enumerate(lignes))
    if seul:
        return g + piece(i, "efforts", _txt(large, y + 0.3 * u, efforts, 0.85 * u, ancre="end", couleur=COTE, gras=False), "efforts"), 1.0 * u
    plis: List[str] = []                                          # (repliés aux « · », un effort entier par morceau)
    for m in efforts.split(" · "):
        if plis and l_efforts(f"{plis[-1]} · {m}") <= large:
            plis[-1] += f" · {m}"
        else:
            plis.append(m)
    ye = y + 0.3 * u + 1.3 * u * len(lignes)
    g += piece(i, "efforts", "".join(_txt(0, ye + 1.15 * u * n, li, 0.85 * u, ancre="start", couleur=COTE, gras=False) for n, li in enumerate(plis)), "efforts")
    return g, ye - y + 1.15 * u * (len(plis) - 1) + 0.7 * u


def poser_blocs(blocs: List[Tuple[str, float]], largeur: float, colonnes: int, u: float) -> Tuple[str, float, float]:
    """Des blocs (svg, hauteur) d'une même ``largeur`` rangés sur ``colonnes`` colonnes : (svg, largeur, hauteur)."""
    g, y = [], 0.0
    for r in range(0, len(blocs), colonnes):
        rang = blocs[r:r + colonnes]
        g += [f'<g transform="translate({_f(n * largeur)} {_f(y)})">{svg}</g>' for n, (svg, _h) in enumerate(rang)]
        y += max(h for _s, h in rang) + 1.0 * u
    return "".join(g), largeur * min(colonnes, len(blocs)), y - 1.0 * u


def svg_toutes(ident: str, sections: List[Dict], dalle: Dict, k: float = 1.0, colonnes: int = 1, coupe: Callable[..., Tuple] = _coupe,
               pose: Callable[..., str] = pose_dalle, titre: str = "Toutes les sections de la dalle", places=(3.2, 36.0, 1.8), cle=None) -> str:
    """Toutes les sections l'une sous l'autre (ou sur ``colonnes`` colonnes ; −1 : une colonne, large), à la même échelle :
    pour chacune, son nom et ses sollicitations, puis sa coupe perpendiculaire à sa direction principale (les barres
    principales en points), avec ses pièces cliquables, et la légende de ses nappes ; ``k`` : l'agrandissement des textes.
    ``coupe``, ``pose``, ``cle`` : ceux d'une prédalle (la clé des deux bétons, une fois, à la fin : la même pour toutes) ;
    ``places`` : la marge gauche, la largeur d'une colonne large (la légende d'une section sur deux colonnes), le retrait du
    titre."""
    b_mm, h_mm = dalle["b"] * 10.0, dalle["h"] * 10.0
    _, W = fenetre(b_mm)
    u = k * max(W, 420.0) / 34.0
    mg, md = marges([coupe(s, s["principale"], s["principale"], b_mm, h_mm, u, 0.0, i) for i, s in enumerate(sections)], u, places[0] * u, 5.2 * u)
    largeur = max(mg + W + md, (places[1] if colonnes < 0 else 28.0) * u)
    blocs = []
    for i, s in enumerate(sections):
        p = s["principale"]
        tete, y = en_tete_section(s, i, 0.0, largeur - mg - places[2] * u, u, _efforts(s))
        morceau, hh, _g, _d = coupe(s, p, p, b_mm, h_mm, u, y, i)
        y += hh + 0.8 * u
        legende, hl = legende_nappes(s, p, W, u, y, lambda c, fil=False, p=p: pose(c, p, fil), large=largeur - mg - 0.6 * u)
        blocs.append((tete + morceau + legende, y + hl))
    corps, l, h = poser_blocs(blocs, largeur, abs(colonnes), u)
    pied, hp = cle(l - mg - 0.6 * u, u, h + 0.4 * u) if cle else ("", -0.2 * u)
    vb = f"{_f(-mg)} {_f(-1.4 * u)} {_f(l)} {_f(h + 0.4 * u + hp + 1.4 * u)}"
    return (f'<svg id="{escape(ident)}" xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="100%" role="img" '
            f'aria-label="{titre}">{corps}{pied}</svg>')


def dispositions_toutes(n: int) -> List[int]:
    """Les dispositions essayées pour la vue « Toutes » : une colonne large, puis une, deux ou trois colonnes."""
    return [-1] + list(range(1, min(3, n) + 1))


def toutes_ecran(ident: str, sections: List[Dict], dalle: Dict) -> str:
    return ecran(ident, "Toutes les sections de la dalle", lambda n, k, c: svg_toutes(n, sections, dalle, k, c), dispositions_toutes(len(sections)))
