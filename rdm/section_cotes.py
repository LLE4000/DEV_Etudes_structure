# -*- coding: utf-8 -*-
"""LES COTES ET LES ACCROCHES d'une section quelconque : ce que l'éditeur écrit sur le dessin et ce qui attire le
pointeur, NOMMÉS par le moteur sur la géométrie EXACTE (R3 : le moteur calcule et nomme ; l'écran choisit, compose et
formate). Aucun texte n'est composé ici : « ⌒ 150 · R ext 550 », « 250 au-dessus des centres », « 95 du bas » sont écrits
par api_web/biblio_sections_phrases.py d'après les champs ci-dessous. Unités : mm et degrés (angles depuis +y, sens
trigonométrique, dans le repère de la section).

UNE COTE (``cotes``), dans l'ordre des objets de l'historique — pour chaque objet : sa désignation, ses dimensions,
puis ses cotes de position (la première cote non cachée qui n'est pas une désignation est celle qu'on règle d'abord) :
  cle       « <id>:<nom> », stable d'un calcul à l'autre : 2:largeur, 2:angle, 2:n, 2:pas, 1:entraxe, 2:hauteur,
            2:decalage, 3:du_bas, 3:du_haut, 3:du_gauche, 3:du_droit, 3:jusqu_au_bord, 1:d, 1:t, 1:b, 1:h, 1:profil,
            2:y, 2:z, 2:rayon ;
  objet, copie ; sorte : designation | dimension | arc | corde | angle | repetition | pas | entraxe | hauteur |
            decalage | coupe | position | rayon ;
  valeur    le nombre réglé (mm, degrés, ou un compte) — le NOM du profilé pour « profil » ; unite : « mm », « ° », « »
            (un compte) ou None ;
  points    les points mesurés (mm) : les deux points de mesure d'une entaille, les deux centres d'un entraxe, le pied
            et le centre d'une hauteur, le bord et la coupe… ;
  centre, rayon, angles   pour une cote d'arc ou d'angle : le centre (mm), le rayon de MESURE (mm), les angles de
            début et de fin (degrés) ;
  ref       ce dont la valeur se mesure : {"type": "rayon"|"axe"|"ligne_des_centres"|"milieu"|"axe_symetrie"|"bord"|
            "direction"|"centre", …} ;
  chemin    le champ du document que la saisie règle : ["objets", rang, "forme", "largeur"]… (``regler`` l'applique) ;
  repos     écrite au repos (§ 8.3 : désignations, liens, répétitions, largeur et angle des entailles, cote de
            référence d'une coupe), sinon seulement quand l'objet est choisi ; cache : sans pastille, atteinte par
            « Suivant » ; suivante : la clé de la cote suivante de l'objet ; editable : faux pour une désignation qui
            ne se tape pas ;
  choix     [{groupe, options [valeurs], actif}] : les puces de la saisie (mesure arc|corde, rayon ext|moy|int, flancs
            radiaux|paralleles) ;
  min, max  bornes STRICTES (valeur > min et < max) ; entier : vrai pour un compte ;
  deplace   [{objet, copie, vecteur}] : de combien chaque pièce se déplace par unité de la cote (mm/mm), pour l'aperçu
            de la saisie (une translation) ; vide quand la cote ne déplace pas la pièce ;
  plus, selon la sorte : corde et arc (les deux mesures au rayon de mesure, mm), R (rayon extérieur du tube hôte),
            n et pas (répétition), cible et boite (la pièce entière d'une coupe).

LE CONTOUR LIBRE (spec § 6.6) : pour chaque sommet j (0, 1, …), « <id>:y<j> » et « <id>:z<j> » (sorte « sommet », dans le
repère de la SECTION), et pour chaque arête j (du sommet j au suivant) « <id>:R<j> » (sorte « rayon_arete » : le rayon de
l'arc, None pour un segment ; « poignee » : le milieu de l'arc, où l'on tire pour cintrer ; « corde »). Elles sont
chaînées par « suivante » (y0 → z0 → R0 → y1 …) : la table « Sommets » de l'éditeur. ``cintrer`` règle une arête par un
point tiré ; ``regler`` règle un sommet ou un rayon (R = 0 : l'arête redevient droite).

LES ACCROCHES (``accroches``) : {"points": [{type, point, objet, copie, …}], "droites": [{type, point, direction, …}],
"pieces": [{objet, copie, boite}]}. Points, par priorité : centre (pièce, outil, arc), extremite (un vrai coin d'un
contour d'origine), milieu (d'un segment, d'un arc entre deux coins), quadrant (angle 0|90|180|270, cercle ext|int),
intersection (un sommet de la frontière finale qui n'est sommet d'aucun contour d'origine ; ou une arête qui croise un
axe : « axe » y|z). Deux points confondus (10 × la tolérance) n'en font qu'un, le plus prioritaire. Droites : les axes
y et z de la section (« axe »), la médiatrice de deux centres de pièces rondes (tube, rond, CHS : « a », « b », a à
gauche de b), et leur ligne des centres (« alignement »). « pieces » : les boîtes des pièces, pour « posé sur ».

``regler(document, cle, valeur)`` et ``choisir(document, cle, groupe, valeur)`` rendent le nouveau document : la cote
touchée, tapée, appliquée par le moteur (une cote de coupe tapée devient sa référence : « ref »).
"""
import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier.ecriture import exacte, repete  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import geometrie_plane as GP
from . import section_document as SD
from . import section_formes as SF
from . import section_liens as SLI
from . import section_profils as PR

COUPES = ("du_bas", "du_haut", "du_gauche", "du_droit", "jusqu_au_bord")
DIMENSIONS = ("d", "t", "b", "h", "largeur", "r_ext", "r_int", "ouverture")
PRIORITE = {"centre": 0, "extremite": 1, "milieu": 2, "quadrant": 3, "intersection": 4}
# deux accroches plus proches que CONFONDUS × la tolérance du modèle n'en font qu'une
CONFONDUS = 10.0
# une coupe dont la direction fait moins de DROITE_RELATIF (rad) avec l'horizontale (ou la verticale) est horizontale
# (verticale) : ses cotes sont « du bas / du haut » (« du gauche / du droit »)
DROITE_RELATIF = 1e-9
# au-delà de PAIRES_MAX paires de pièces rondes, seules les plus proches donnent une médiatrice
PAIRES_MAX = 28


# ================================================================================================ outils
def _p(x) -> List[float]:
    return [float(x[0]) + 0.0, float(x[1]) + 0.0]


def _unitaire(v: Sequence[float]) -> Tuple[float, float]:
    n = math.hypot(v[0], v[1])
    return (v[0] / n, v[1] / n) if n > 0.0 else (0.0, 0.0)


def _rang(doc: Dict) -> Dict[int, int]:
    return {o["id"]: k for k, o in enumerate(doc["objets"])}


def _instances(modele) -> Dict[Tuple[int, int], Dict]:
    return {(i["objet"], i["copie"]): i for i in modele.instances}


def _centre_inst(inst: Dict) -> Tuple[float, float]:
    return inst["placement"].point((0.0, 0.0))


def _aretes(inst: Dict) -> List:
    return [e for c in inst["contours"] for e in c]


def _boite_pieces(modele, ids: Optional[Sequence[int]], rang: int) -> Optional[Tuple[float, float, float, float]]:
    """La boîte des pièces ENTIÈRES visées (copies comprises) : ``ids``, ou toutes les pièces posées avant ``rang``."""
    aretes = [e for i in modele.instances if i["role"] == "plein" and i["contours"]
              and (i["objet"] in ids if ids is not None else i["rang"] < rang) for e in _aretes(i)]
    return GP.boite(aretes) if aretes else None


def _deplace(o: Dict, v: Sequence[float]) -> List[Dict]:
    """De combien chaque copie de l'objet (non hébergé) se déplace quand son original se déplace de v : la partie
    linéaire du mouvement de chaque copie (une translation : v ; un miroir : v réfléchi ; une rotation : v tourné)."""
    return [{"objet": o["id"], "copie": k, "vecteur": _p(m.vecteur((v[0], v[1])))}
            for k, m in enumerate(SD.mouvements(o.get("repeter")))]


def _cote(cle: str, o: Dict, sorte: str, valeur, unite, chemin: Sequence, **plus) -> Dict:
    c = {"cle": cle, "objet": o["id"], "copie": 0, "sorte": sorte, "valeur": valeur, "unite": unite, "points": [],
         "centre": None, "rayon": None, "angles": None, "ref": None, "chemin": list(chemin), "repos": False,
         "cache": False, "suivante": None, "editable": True, "choix": None, "min": None, "max": None, "entier": False,
         "deplace": []}
    c.update(plus)
    return c


# ================================================================================================ les cotes
def cotes(modele) -> List[Dict]:
    """Les cotes nommées du document du modèle (rdm/section_libre.Modele : document lu, liens résolus), dans l'ordre
    de l'historique. Voir l'en-tête pour les champs."""
    doc = modele.document
    insts = _instances(modele)
    par_id = {o["id"]: o for o in doc["objets"]}
    liens = {li["objet"]: li for li in SLI.liens(doc)}
    out: List[Dict] = []
    for k, o in enumerate(doc["objets"]):
        if (o["id"], 0) not in insts and o["role"] != "coupe":
            if o["forme"].get("type") == "contour":        # (un contour qui se recoupe se corrige par sa table)
                out.extend(_cotes_contour(o, k, SD.placement_local(o)))
            continue                                       # un objet écarté (forme impossible) n'a pas de cote
        if o["role"] == "plein":
            out.extend(_cotes_piece(modele, o, k, insts, liens))
        elif o["role"] == "trou":
            out.extend(_cotes_trou(modele, o, k, insts, par_id))
        else:
            out.extend(_cotes_coupe(modele, o, k, insts))
    return out


def _cotes_forme(o: Dict, k: int, inst: Dict, repos: bool) -> List[Dict]:
    """La désignation d'une pièce (ou la cote principale d'un trou) et ses dimensions."""
    f, t, ch = o["forme"], o["forme"].get("type"), ["objets", k, "forme"]
    c0 = _centre_inst(inst)
    i = o["id"]
    pl = inst["placement"]
    sorte = "designation" if o["role"] == "plein" else "dimension"
    if t == "tube":
        R, ep = float(f["d"]) / 2.0, float(f["t"])
        return [_cote(f"{i}:d", o, sorte, float(f["d"]), "mm", ch + ["d"], points=[_p(c0)], repos=repos, suivante=f"{i}:t", min=0.0),
                _cote(f"{i}:t", o, "dimension", ep, "mm", ch + ["t"], points=[_p(pl.point((R, 0.0))), _p(pl.point((R - ep, 0.0)))],
                      cache=True, min=0.0, max=R)]
    if t == "rond":
        R = float(f["d"]) / 2.0
        return [_cote(f"{i}:d", o, sorte, float(f["d"]), "mm", ch + ["d"], points=[_p(pl.point((-R, 0.0))), _p(pl.point((R, 0.0)))],
                      repos=repos, cache=o["role"] != "plein", min=0.0)]
    if t in ("plat", "rect"):
        b, h = float(f["b"]), float(f["h"])
        bas = [_p(pl.point((-b / 2, -h / 2))), _p(pl.point((b / 2, -h / 2)))]
        droit = [_p(pl.point((b / 2, -h / 2))), _p(pl.point((b / 2, h / 2)))]
        return [_cote(f"{i}:b", o, sorte, b, "mm", ch + ["b"], points=bas, repos=repos, suivante=f"{i}:h", min=0.0,
                      cache=o["role"] != "plein"),
                _cote(f"{i}:h", o, "dimension", h, "mm", ch + ["h"], points=droit, cache=True, min=0.0)]
    if t == "tube_rect":
        b, h, ep = float(f["b"]), float(f["h"]), float(f["t"])
        return [_cote(f"{i}:b", o, sorte, b, "mm", ch + ["b"], points=[_p(c0)], repos=repos, suivante=f"{i}:h", min=2.0 * ep),
                _cote(f"{i}:h", o, "dimension", h, "mm", ch + ["h"], points=[_p(c0)], cache=True, suivante=f"{i}:t", min=2.0 * ep),
                _cote(f"{i}:t", o, "dimension", ep, "mm", ch + ["t"], points=[_p(c0)], cache=True, min=0.0, max=min(b, h) / 2.0)]
    if t == "profil":
        return [_cote(f"{i}:profil", o, sorte, str(f.get("nom")), None, ch + ["nom"], points=[_p(c0)], repos=repos)]
    if t == "secteur":
        return [_cote(f"{i}:r_ext", o, sorte, float(f["r_ext"]), "mm", ch + ["r_ext"], points=[_p(c0)], repos=repos, min=0.0)]
    if t == "contour":
        return [_cote(f"{i}:sommets", o, sorte, len(f.get("sommets") or []), "", ch + ["sommets"], points=[_p(c0)],
                      repos=repos and o["role"] == "plein", editable=False, entier=True, cache=o["role"] != "plein")] + _cotes_contour(o, k, pl)
    return []


# une arête cintrée au-delà de ce bulge (tan θ/4) ferait presque un cercle entier : la poignée s'arrête là
BULGE_MAX = 4.0


def _sommets_bulges(f: Dict) -> Tuple[List[Tuple[float, float]], List[float]]:
    S = [SD._point(x) or (0.0, 0.0) for x in f.get("sommets") or ()]
    B = [float(b or 0.0) for b in (f.get("bulges") or [])][:len(S)]
    return S, B + [0.0] * (len(S) - len(B))


def _arete_contour(a: Sequence[float], b: Sequence[float]) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    """(milieu de la corde, normale à DROITE du parcours a → b, corde) : un bulge positif cintre l'arête à droite
    (polyligne DXF : arc dans le sens trigonométrique de a à b)."""
    dy, dz = b[0] - a[0], b[1] - a[1]
    c = math.hypot(dy, dz)
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0), ((dz / c, -dy / c) if c > 0.0 else (0.0, 0.0)), c


def _cotes_contour(o: Dict, k: int, pl: GP.Placement) -> List[Dict]:
    """La table d'un contour (voir l'en-tête) : y et z de chaque sommet dans le repère de la section, le rayon de chaque
    arête (pastille « R 50 » sur un arc, en sélection ; sans pastille pour un segment) et la poignée au milieu de l'arc."""
    i, ch = o["id"], ["objets", k, "forme"]
    S, B = _sommets_bulges(o["forme"])
    n = len(S)
    out: List[Dict] = []
    for j in range(n):
        a, b = S[j], S[(j + 1) % n]
        g = pl.point(a)
        m, nr, c = _arete_contour(a, b)
        fl = c / 2.0 * B[j]                                  # la flèche : la corde / 2 × tan(θ/4)
        mil = pl.point((m[0] + fl * nr[0], m[1] + fl * nr[1]))
        R = c / (2.0 * math.sin(2.0 * math.atan(abs(B[j])))) if B[j] and c > 0.0 else None     # θ = 4·atan|b|, R = c / 2 sin(θ/2)
        out.append(_cote(f"{i}:y{j}", o, "sommet", float(g[0]) + 0.0, "mm", ch + ["sommets", j, 0], points=[_p(g)], cache=True,
                         suivante=f"{i}:z{j}", sommet=j, axe="y"))
        out.append(_cote(f"{i}:z{j}", o, "sommet", float(g[1]) + 0.0, "mm", ch + ["sommets", j, 1], points=[_p(g)], cache=True,
                         suivante=f"{i}:R{j}", sommet=j, axe="z"))
        out.append(_cote(f"{i}:R{j}", o, "rayon_arete", R, "mm", ch + ["bulges", j], points=[_p(mil), _p(pl.point(a)), _p(pl.point(b))],
                         cache=R is None, suivante=f"{i}:y{j + 1}" if j + 1 < n else None, arete=j, corde=c, poignee=_p(mil),
                         milieu_corde=_p(pl.point(m))))
    return out


def _cotes_position(o: Dict, k: int, c0: Sequence[float], tol: float, suivante_fin: Optional[str] = None) -> List[Dict]:
    """y et z du point de référence d'un objet non hébergé (depuis les axes z et y), en sélection ; celle qui vaut 0
    n'a pas de pastille (« y = −150 » quand la pièce est posée sur l'axe y)."""
    i = o["id"]
    return [_cote(f"{i}:y", o, "position", float(c0[0]), "mm", ["objets", k, "pos", 0], points=[[0.0, float(c0[1])], _p(c0)],
                  ref={"type": "axe", "axe": "z"}, cache=abs(c0[0]) <= tol, suivante=f"{i}:z", deplace=_deplace(o, (1.0, 0.0))),
            _cote(f"{i}:z", o, "position", float(c0[1]), "mm", ["objets", k, "pos", 1], points=[[float(c0[0]), 0.0], _p(c0)],
                  ref={"type": "axe", "axe": "y"}, cache=abs(c0[1]) <= tol, suivante=suivante_fin, deplace=_deplace(o, (0.0, 1.0)))]


def _cotes_repetition(modele, o: Dict, k: int, insts: Dict, base: GP.Placement, repos: bool) -> List[Dict]:
    """Les cotes d'une répétition liée : « ×3 · 120° » (n, et pas), l'entraxe d'un miroir, le rayon et l'angle d'un
    motif polaire non hébergé."""
    rep, i = o.get("repeter"), o["id"]
    if not rep:
        return []
    ch = ["objets", k, "repeter"]
    c0 = _centre_inst(insts[(i, 0)])
    out: List[Dict] = []
    if rep["type"] == "miroir":
        c1 = _centre_inst(insts[(i, 1)]) if (i, 1) in insts else c0
        axe = rep.get("axe") or {}
        q = base.point(SD._point(axe.get("point", (0.0, 0.0))))
        a = base.angle_polaire(math.radians(float(axe.get("angle", 0.0))))
        out.append(_cote(f"{i}:entraxe", o, "entraxe", math.hypot(c1[0] - c0[0], c1[1] - c0[1]), "mm", ["objets", k, "pos"],
                         points=[_p(c0), _p(c1)], ref={"type": "axe_symetrie", "point": _p(q), "angle": math.degrees(a)},
                         repos=repos, min=0.0, deplace=_derive_entraxe(o, c0, q, a)))
        return out
    n = int(rep["n"])
    if rep["type"] == "polaire":
        pas = float(rep["pas"])
        C = base.point(SD._point(rep.get("centre", (0.0, 0.0))))
        sens = -1.0 if base.miroir else 1.0
        R = math.hypot(c0[0] - C[0], c0[1] - C[1])
        a0 = math.degrees(math.atan2(c0[1] - C[1], c0[0] - C[0])) if R > 0.0 else 0.0
        hote = (o["forme"].get("type") == "entaille")
        if hote:                                           # l'axe de l'entaille, et le rayon extérieur de son tube
            info = insts[(i, 0)]["info"]
            a0 = math.degrees(insts[(i, 0)]["placement"].angle_polaire(info["angle"]))
            R = info["R"]
        out.append(_cote(f"{i}:n", o, "repetition", n, "", ch + ["n"], centre=_p(C), rayon=R, angles=[a0, a0 + sens * pas],
                         ref={"type": "centre", "centre": _p(C)}, repos=repos, suivante=f"{i}:pas", min=1, max=SD.N_COPIES_MAX + 1,
                         entier=True, n=n, pas=pas))
        out.append(_cote(f"{i}:pas", o, "pas", pas, "°", ch + ["pas"], centre=_p(C), rayon=R, angles=[a0, a0 + sens * pas],
                         ref={"type": "centre", "centre": _p(C)}, cache=True, min=-360.0, max=360.0, n=n, pas=pas))
        if not hote and R > 0.0:
            radial = ((c0[0] - C[0]) / R, (c0[1] - C[1]) / R)
            out.append(_cote(f"{i}:rayon", o, "rayon", R, "mm", ["objets", k, "pos"], points=[_p(C), _p(c0)],
                             ref={"type": "centre", "centre": _p(C)}, suivante=f"{i}:angle", min=0.0, deplace=_deplace(o, radial)))
            out.append(_cote(f"{i}:angle", o, "angle", a0, "°", ["objets", k, "pos"], centre=_p(C), rayon=R, angles=[0.0, a0],
                             points=[_p(C), _p(c0)], ref={"type": "direction", "angle": 0.0}))
        return out
    pas_v = base.vecteur(SD._point(rep["pas"]))
    L = math.hypot(pas_v[0], pas_v[1])
    c1 = _centre_inst(insts[(i, 1)]) if (i, 1) in insts else c0
    out.append(_cote(f"{i}:n", o, "repetition", n, "", ch + ["n"], points=[_p(c0), _p(c1)], ref={"type": "pas", "pas": _p(pas_v)},
                     repos=repos, suivante=f"{i}:pas", min=1, max=SD.N_COPIES_MAX + 1, entier=True, n=n, pas=L))
    out.append(_cote(f"{i}:pas", o, "pas", L, "mm", ch + ["pas"], points=[_p(c0), _p(c1)], ref={"type": "pas", "pas": _p(pas_v)},
                     cache=True, min=0.0, n=n, pas=L))
    return out


def _normale_axe(c0: Sequence[float], q: Sequence[float], a: float) -> Tuple[float, float]:
    """La normale unitaire à l'axe de symétrie (point q, angle a en radians), tournée vers l'original c0 ; un original
    posé SUR l'axe part à gauche (−y pour un axe vertical : la paire naît à cheval sur l'axe)."""
    d = (math.cos(a), math.sin(a))
    nu = (-d[1], d[0])
    cote = nu[0] * (c0[0] - q[0]) + nu[1] * (c0[1] - q[1])
    if cote < 0.0 or (cote == 0.0 and nu[0] > 0.0):
        nu = (-nu[0], -nu[1])
    return nu


def _derive_entraxe(o: Dict, c0: Sequence[float], q: Sequence[float], a: float) -> List[Dict]:
    """Par mm d'entraxe : l'original s'écarte de l'axe de ½ mm (perpendiculairement), sa copie de même de l'autre côté."""
    nu = _normale_axe(c0, q, a)
    return _deplace(o, (0.5 * nu[0], 0.5 * nu[1]))


def _cotes_piece(modele, o: Dict, k: int, insts: Dict, liens: Dict) -> List[Dict]:
    i = o["id"]
    inst = insts[(i, 0)]
    out = _cotes_forme(o, k, inst, repos=True)
    c0 = _centre_inst(inst)
    tol = CONFONDUS * modele.arrangement.tol
    li = liens.get(i)
    if li is not None and "pied" in li:
        u, n = li["direction"], li["normale"]
        ref = {"type": "ligne_des_centres", "a": li["a"], "b": li["b"]}
        out.append(_cote(f"{i}:hauteur", o, "hauteur", li["hauteur"], "mm", ["objets", k, "lien", "hauteur"],
                         points=[li["pied"], li["centre"]], ref=ref, repos=True, suivante=f"{i}:decalage", deplace=_deplace(o, n),
                         milieu=li["milieu"], direction=li["direction"], normale=n))
        out.append(_cote(f"{i}:decalage", o, "decalage", li["decalage"], "mm", ["objets", k, "lien", "decalage"],
                         points=[li["milieu"], li["pied"]], ref=dict(ref, type="milieu"), repos=abs(li["decalage"]) > tol,
                         deplace=_deplace(o, u), milieu=li["milieu"], direction=u, normale=n))
        return out
    rep = o.get("repeter") or {}
    out.extend(_cotes_repetition(modele, o, k, insts, GP.Placement(), repos=True))
    if rep.get("type") == "polaire":
        return out
    pos = _cotes_position(o, k, c0, tol)
    if rep.get("type") == "miroir":
        pos = [c for c in pos if c["cle"].endswith(":z")]  # le y d'une paire symétrique est son entraxe
    return out + pos


def _cotes_trou(modele, o: Dict, k: int, insts: Dict, par_id: Dict) -> List[Dict]:
    i = o["id"]
    inst = insts[(i, 0)]
    if o["forme"].get("type") == "entaille":
        return _cotes_entaille(modele, o, k, inst) + _cotes_repetition(modele, o, k, insts, SD._base(o, par_id), repos=True)
    c0 = _centre_inst(inst)
    tol = CONFONDUS * modele.arrangement.tol
    forme = _cotes_forme(o, k, inst, repos=False)
    rep = o.get("repeter") or {}
    out = _cotes_repetition(modele, o, k, insts, GP.Placement(), repos=True)
    if rep.get("type") != "polaire":
        fin = forme[0]["cle"] if forme else None
        pos = _cotes_position(o, k, c0, tol, suivante_fin=fin)
        if rep.get("type") == "miroir":
            pos = [c for c in pos if c["cle"].endswith(":z")]
        out = pos + out
    return out + forme


def _cotes_entaille(modele, o: Dict, k: int, inst: Dict) -> List[Dict]:
    """La largeur (en arc ou en corde, au rayon de mesure) et l'angle d'une entaille, sur son tube."""
    i, f, info, pl = o["id"], o["forme"], inst["info"], inst["placement"]
    ch = ["objets", k, "forme"]
    rho, R, r = info["rho"], info["R"], info["r"]
    phi = 0.5 * info["theta"] if info["flancs"] == "radiaux" else math.asin(min(info["w"] / (2.0 * rho), 1.0))
    a = info["angle"]
    p0, p1 = pl.point((rho * math.cos(a - phi), rho * math.sin(a - phi))), pl.point((rho * math.cos(a + phi), rho * math.sin(a + phi)))
    C = pl.point((0.0, 0.0))
    ag = [math.degrees(math.atan2(p[1] - C[1], p[0] - C[0])) for p in (p0, p1)]
    if pl.miroir:
        ag.reverse()
        p0, p1 = p1, p0
    if ag[1] < ag[0]:
        ag[1] += 360.0
    mesure, flancs = info["mesure"], info["flancs"]
    if flancs == "radiaux":
        maxi = 2.0 * math.pi * rho if mesure == "arc" else 2.0 * rho
    else:
        maxi = (2.0 * rho * math.asin(min(r / rho, 1.0)) if mesure == "arc" else 2.0 * r) if r < rho else (math.pi * rho if mesure == "arc" else 2.0 * r)
    choix = [{"groupe": "mesure", "options": list(SF.MESURES), "actif": mesure},
             {"groupe": "rayon", "options": list(SF.RAYONS), "actif": info["rayon"] if info["rayon"] in SF.RAYONS else None},
             {"groupe": "flancs", "options": list(SF.FLANCS), "actif": flancs}]
    angle = float(f.get("angle", 90.0))
    a0g, a1g = math.degrees(pl.angle_polaire(0.0)), math.degrees(pl.angle_polaire(a))
    return [_cote(f"{i}:largeur", o, mesure, float(f["largeur"]), "mm", ch + ["largeur"], points=[_p(p0), _p(p1)], centre=_p(C),
                  rayon=rho, angles=ag, ref={"type": "rayon", "rayon": info["rayon"], "mesure": mesure, "flancs": flancs},
                  repos=True, suivante=f"{i}:angle", choix=choix, min=0.0, max=maxi, corde=info["corde"], arc=info["arc"], R=R, r=r),
            _cote(f"{i}:angle", o, "angle", angle, "°", ch + ["angle"], points=[_p(C), _p(pl.point((R * math.cos(a), R * math.sin(a))))],
                  centre=_p(C), rayon=R, angles=[a0g, a1g], ref={"type": "direction", "angle": a0g}, repos=True,
                  suivante=f"{i}:n" if o.get("repeter") else None, sens=-1.0 if pl.miroir else 1.0)]


# ------------------------------------------------------------------------------------------------ coupes
def _droite_coupe(inst: Dict) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """(point, direction unitaire de la droite telle que l'angle de la forme la donne) d'une coupe placée."""
    q, d = inst["demi_plan"]
    a = math.radians(float(inst["forme"].get("angle", 0.0)))
    pl = inst["placement"]
    dg = pl.vecteur((math.cos(a), math.sin(a)))
    return q, dg


def analyse_coupe(q: Sequence[float], d: Sequence[float], boite: Sequence[float], enleve_gauche_de: Sequence[float]) -> Dict:
    """La lecture d'atelier d'une coupe (droite (q, d)) sur la pièce entière (``boite``) : horizontale (z de la coupe),
    verticale (y de la coupe) ou oblique (le bord croisé, le croisement, le coin le plus proche, la direction « en
    s'éloignant du coin » ; None si la droite ne croise pas la boîte) ; et la cote de référence par défaut — celle qui
    mesure la partie GARDÉE. ``enleve_gauche_de`` : la direction dont la gauche est enlevée."""
    y0, y1, z0, z1 = boite
    e = enleve_gauche_de
    if abs(d[1]) <= DROITE_RELATIF:
        return {"genre": "horizontale", "z": q[1], "defaut": "du_bas" if e[0] > 0.0 else "du_haut"}
    if abs(d[0]) <= DROITE_RELATIF:
        return {"genre": "verticale", "y": q[0], "defaut": "du_droit" if e[1] > 0.0 else "du_gauche"}
    out = {"genre": "oblique", "defaut": "jusqu_au_bord", "bord": None}
    for bord, zb in (("bas", z0), ("haut", z1)):
        t = (zb - q[1]) / d[1]
        y = q[0] + t * d[0]
        if y0 <= y <= y1:
            coin = (y1, zb) if (y1 - y) <= (y - y0) else (y0, zb)
            out.update({"bord": bord, "croisement": (y, zb), "coin": coin, "le_long": (-1.0 if coin[0] == y1 else 1.0, 0.0)})
            return out
    for bord, yb in (("droite", y1), ("gauche", y0)):
        t = (yb - q[0]) / d[0]
        z = q[1] + t * d[1]
        if z0 <= z <= z1:
            coin = (yb, z0) if (z - z0) <= (z1 - z) else (yb, z1)
            out.update({"bord": bord, "croisement": (yb, z), "coin": coin, "le_long": (0.0, 1.0 if coin[1] == z0 else -1.0)})
            return out
    return out


def _cotes_coupe(modele, o: Dict, k: int, insts: Dict) -> List[Dict]:
    i, f = o["id"], o["forme"]
    inst = insts.get((i, 0))
    if inst is None or inst["demi_plan"] is None:
        return []
    boite = _boite_pieces(modele, o.get("cibles"), inst["rang"])
    if boite is None:
        return []
    q, d = _droite_coupe(inst)
    an = analyse_coupe(q, d, boite, inst["demi_plan"][1])
    ref = f.get("ref") if f.get("ref") in COUPES else an["defaut"]
    y0, y1, z0, z1 = boite
    ch = ["objets", k, "forme", "point"]
    cible = list(o["cibles"]) if o.get("cibles") is not None else None
    commun = {"cible": cible, "boite": list(boite)}
    out: List[Dict] = []
    angle = float(f.get("angle", 0.0))
    if an["genre"] == "horizontale":
        zc = an["z"]
        for nom, v, pts, vec in (("du_bas", zc - z0, [[y1, z0], [y1, zc]], (0.0, 1.0)), ("du_haut", z1 - zc, [[y1, zc], [y1, z1]], (0.0, -1.0))):
            out.append(_cote(f"{i}:{nom}", o, "coupe", v, "mm", ch, points=pts, ref={"type": "bord", "bord": nom[3:]},
                             repos=(nom == ref), min=0.0, max=z1 - z0, deplace=_deplace(o, vec), **commun))
    elif an["genre"] == "verticale":
        yc = an["y"]
        for nom, v, pts, vec in (("du_gauche", yc - y0, [[y0, z0], [yc, z0]], (1.0, 0.0)), ("du_droit", y1 - yc, [[yc, z0], [y1, z0]], (-1.0, 0.0))):
            out.append(_cote(f"{i}:{nom}", o, "coupe", v, "mm", ch, points=pts, ref={"type": "bord", "bord": nom[3:]},
                             repos=(nom == ref), min=0.0, max=y1 - y0, deplace=_deplace(o, vec), **commun))
    elif an["bord"] is not None:
        c, w = an["croisement"], an["coin"]
        long = math.hypot(c[0] - w[0], c[1] - w[1])
        maxi = (y1 - y0) if an["bord"] in ("bas", "haut") else (z1 - z0)
        out.append(_cote(f"{i}:jusqu_au_bord", o, "coupe", long, "mm", ch, points=[_p(c), _p(w)],
                         ref={"type": "bord", "bord": an["bord"], "coin": _p(w)}, repos=True, suivante=f"{i}:angle", min=0.0,
                         max=maxi, deplace=_deplace(o, an["le_long"]), croisement=_p(c), **commun))
    centre_angle = an.get("croisement") or (q[0], q[1])
    out.append(_cote(f"{i}:angle", o, "angle", angle, "°", ["objets", k, "forme", "angle"], centre=_p(centre_angle),
                     angles=[0.0, math.degrees(math.atan2(d[1], d[0]))], ref={"type": "direction", "angle": 0.0},
                     repos=an["genre"] == "oblique", **commun))
    return out


# ================================================================================================ les accroches
def _coin(prec, e, tol: float) -> bool:
    """Le sommet entre ``prec`` et ``e`` est-il un vrai coin ? Non quand deux arcs du même cercle s'y prolongent (un
    cercle fait de deux demi-arcs), ou deux segments alignés."""
    if prec.est_arc and e.est_arc:
        return not (math.hypot(prec.c[0] - e.c[0], prec.c[1] - e.c[1]) <= tol and abs(prec.r - e.r) <= tol and prec.dt * e.dt > 0.0)
    if not prec.est_arc and not e.est_arc:
        u, v = _unitaire((prec.b[0] - prec.a[0], prec.b[1] - prec.a[1])), _unitaire((e.b[0] - e.a[0], e.b[1] - e.a[1]))
        return abs(u[0] * v[1] - u[1] * v[0]) > 1e-12 or u[0] * v[0] + u[1] * v[1] < 0.0
    return True


def _arete(d: Dict):
    if d["type"] == "segment":
        return GP.Segment(d["de"], d["a"])
    return GP.Arc(d["centre"], d["rayon"], math.radians(d["debut"]), math.radians(d["balayage"]), d["de"], d["a"])


def _croise_axes(e, o: int, k: int) -> List[Tuple]:
    """Les points où l'arête croise les axes y (z = 0) et z (y = 0), hors de ses extrémités."""
    out = []
    for ax, idx in (("y", 1), ("z", 0)):
        if not e.est_arc:
            a, b = e.a[idx], e.b[idx]
            if (a < 0.0 < b) or (b < 0.0 < a):
                s = a / (a - b)
                out.append(("intersection", (e.a[0] + s * (e.b[0] - e.a[0]), e.a[1] + s * (e.b[1] - e.a[1])), o, k, {"axe": ax}))
            continue
        c = e.c[idx]
        if abs(c) >= e.r:
            continue
        h = math.sqrt(e.r * e.r - c * c)
        autre = e.c[1 - idx]
        for x in (autre - h, autre + h):
            p = (x, 0.0) if idx == 1 else (0.0, x)
            t = math.atan2(p[1] - e.c[1], p[0] - e.c[0])
            u = e.contient_angle(t, 0.0)
            if u is not None and 0.0 < u < 1.0:
                out.append(("intersection", p, o, k, {"axe": ax}))
    return out


def accroches(modele, resultat: Optional[Dict] = None) -> Dict:
    """Les accroches du document du modèle (voir l'en-tête), sur ses contours exacts ; ``resultat`` (celui de
    rdm/section_libre.calculer) donne la frontière finale, dont les sommets nouveaux sont des intersections."""
    tol = modele.arrangement.tol
    bruts: List[Tuple] = []
    sommets: List[Tuple[float, float]] = []
    for inst in modele.instances:
        if not inst["contours"]:
            continue
        o, k = inst["objet"], inst["copie"]
        bruts.append(("centre", _centre_inst(inst), o, k, {}))
        for contour in inst["contours"]:
            n = len(contour)
            for j, e in enumerate(contour):
                avant, apres = contour[j - 1], contour[(j + 1) % n]
                coin_debut, coin_fin = _coin(avant, e, tol), _coin(e, apres, tol)
                if coin_debut:
                    bruts.append(("extremite", e.a, o, k, {}))
                    sommets.append(e.a)
                if e.est_arc:
                    bruts.append(("centre", e.c, o, k, {}))
                    for q in (0, 90, 180, 270):
                        t = math.radians(q)
                        if e.contient_angle(t, 0.0) is not None:
                            bruts.append(("quadrant", (e.c[0] + e.r * math.cos(t), e.c[1] + e.r * math.sin(t)), o, k,
                                          {"angle": q, "cercle": "ext" if e.dt > 0.0 else "int"}))
                    if coin_debut and coin_fin:
                        bruts.append(("milieu", e.milieu(), o, k, {}))
                else:
                    bruts.append(("milieu", e.milieu(), o, k, {}))
                bruts.extend(_croise_axes(e, o, k))
    if resultat and resultat.get("frontiere"):
        connus = _Grille(CONFONDUS * tol)
        for s in sommets:
            connus.ajouter(s)
        for b in resultat["frontiere"]["boucles"]:
            aretes = [_arete(x) for x in b["aretes"]]
            for j, e in enumerate(aretes):
                if _coin(aretes[j - 1], e, tol) and not connus.proche(e.a):
                    bruts.append(("intersection", e.a, None, None, {}))
    points = _dedoublonner(bruts, CONFONDUS * tol)
    return {"points": points, "droites": _droites(modele, tol),
            "pieces": [{"objet": i["objet"], "copie": i["copie"], "boite": list(GP.boite(_aretes(i)))}
                       for i in modele.instances if i["role"] == "plein" and i["contours"]]}


class _Grille:
    """Des points rangés par cases de côté ``h`` : « y a-t-il déjà un point à moins de h ? » en temps constant."""

    def __init__(self, h: float):
        self.h = h if h > 0.0 else 1e-12
        self.cases: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

    def proche(self, p: Sequence[float]) -> bool:
        i, j = math.floor(p[0] / self.h), math.floor(p[1] / self.h)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for q in self.cases.get((i + di, j + dj), ()):
                    if math.hypot(p[0] - q[0], p[1] - q[1]) <= self.h:
                        return True
        return False

    def ajouter(self, p: Sequence[float]) -> None:
        self.cases.setdefault((math.floor(p[0] / self.h), math.floor(p[1] / self.h)), []).append((p[0], p[1]))


def _dedoublonner(bruts: Sequence[Tuple], h: float) -> List[Dict]:
    g = _Grille(h)
    out = []
    for typ, p, o, k, plus in sorted(bruts, key=lambda x: PRIORITE[x[0]]):
        if g.proche(p):
            continue
        g.ajouter(p)
        d = {"type": typ, "point": _p(p), "objet": o, "copie": k}
        d.update(plus)
        out.append(d)
    return out


def _ronde(inst: Dict) -> bool:
    t = inst["forme"].get("type")
    if t in ("tube", "rond"):
        return True
    fiche = inst["info"].get("fiche") if t == "profil" else None
    return bool(fiche) and PR.FORME_FAMILLE.get(fiche.get("famille")) == "creux_rond"


def _droites(modele, tol: float) -> List[Dict]:
    out = [{"type": "axe", "axe": "y", "point": [0.0, 0.0], "direction": [1.0, 0.0]},
           {"type": "axe", "axe": "z", "point": [0.0, 0.0], "direction": [0.0, 1.0]}]
    ronds = sorted(((i["objet"], i["copie"]), _centre_inst(i)) for i in modele.instances if i["role"] == "plein" and _ronde(i))
    paires = []
    for x in range(len(ronds)):
        for y in range(x + 1, len(ronds)):
            (ka, ca), (kb, cb) = ronds[x], ronds[y]
            if (cb[0], cb[1]) < (ca[0], ca[1]):
                (ka, ca), (kb, cb) = (kb, cb), (ka, ca)
            m = SLI.mediatrice(ca, cb)
            if m is not None and m["entraxe"] > CONFONDUS * tol:
                paires.append((m["entraxe"], ka, kb, ca, m))
    paires.sort(key=lambda x: x[0])
    for _, ka, kb, ca, m in paires[:PAIRES_MAX]:
        ref = {"a": list(ka), "b": list(kb)}
        out.append(dict({"type": "mediatrice", "point": _p(m["milieu"]), "direction": _p(m["normale"])}, **ref))
        out.append(dict({"type": "alignement", "point": _p(ca), "direction": _p(m["direction"])}, **ref))
    return out


# ================================================================================================ régler une cote
def _cle(cle: str) -> Tuple[int, str]:
    try:
        i, nom = str(cle).split(":", 1)
        return int(i), nom
    except ValueError:
        raise SD.ErreurDocument(f"clé de cote illisible : {repete(cle)} (« <id>:<nom> »)") from None


def _nombre(v) -> float:
    try:
        x = float(str(v).replace(",", ".").replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", ""))
    except ValueError:
        raise SD.ErreurDocument(f"nombre attendu (reçu {repete(v)})") from None
    if not math.isfinite(x) or abs(x) > SF.COTE_MAX:
        raise SD.ErreurDocument(f"nombre fini attendu, au plus {exacte(SF.COTE_MAX)} (reçu {repete(v)})")
    return x


def regler(document: Dict, cle: str, valeur) -> Dict:
    """Le nouveau document où la cote ``cle`` vaut ``valeur`` (mm, degrés, un compte, ou le nom d'un profilé) : la
    géométrie est calculée ici (une coupe tapée « 95 du bas » devient sa droite, et sa cote de référence)."""
    ident, nom = _cle(cle)
    doc = copy.deepcopy(document)
    o = SD._objet(doc, ident)
    f = o["forme"]
    if nom == "profil":
        try:
            fiche = PR.fiche(str(valeur).strip())
        except PR.ErreurProfil as e:
            raise SD.ErreurDocument(str(e)) from None
        f["nom"], f["famille"] = fiche["nom"], fiche["famille"]
        return SD.appliquer_liens(doc)
    v = _nombre(valeur)
    if f.get("type") == "contour" and len(nom) > 1 and nom[0] in "yzR" and nom[1:].isdigit():
        _regler_contour(o, nom[0], int(nom[1:]), v)
        return SD.appliquer_liens(doc)
    if nom in DIMENSIONS:
        f[nom] = v
    elif nom in ("hauteur", "decalage"):
        if not isinstance(o.get("lien"), dict):
            raise SD.ErreurDocument(f"l'objet {ident} n'a pas de lien")
        o["lien"][nom] = v
    elif nom in ("n", "pas", "entraxe", "rayon") or (nom == "angle" and f.get("type") not in ("entaille", "demi_plan")):
        return _regler_repetition(document, doc, o, nom, v)
    elif nom == "angle" and f.get("type") == "entaille":
        f["angle"] = v
    elif nom in ("y", "z"):
        if o.get("lien"):
            raise SD.ErreurDocument(f"l'objet {ident} est lié : régler sa hauteur ou son décalage")
        o["pos"][0 if nom == "y" else 1] = v
    elif nom in COUPES or (nom == "angle" and f.get("type") == "demi_plan"):
        _regler_coupe(document, o, nom, v)
    else:
        raise SD.ErreurDocument(f"cote inconnue : {repete(cle)}")
    return SD.appliquer_liens(doc)


def _regler_contour(o: Dict, quoi: str, j: int, v: float) -> None:
    """Un sommet (y ou z, repère de la section) ou le rayon d'une arête d'un contour : R ≥ corde/2 donne l'arc le plus court
    de ce rayon, du côté où l'arête est déjà cintrée (vers l'extérieur pour un segment) ; R = 0 la redresse."""
    f = o["forme"]
    S, B = _sommets_bulges(f)
    if not 0 <= j < len(S):
        raise SD.ErreurDocument(f"le contour n'a pas de sommet {j + 1}")
    pl = SD.placement_local(o)
    if quoi in "yz":
        g = list(pl.point(S[j]))
        g[0 if quoi == "y" else 1] = v
        q = pl.inverse().point(g)
        S[j] = (SD._net(q[0]), SD._net(q[1]))
    else:
        _, _, c = _arete_contour(S[j], S[(j + 1) % len(S)])
        if v == 0.0:
            B[j] = 0.0
        elif v < c / 2.0 * (1.0 - 1e-12):
            # (lot DH, étape 5) la borne dite est ADMISE quand on la tape : arrondie au millième vers le HAUT (à six chiffres,
            #  « R ≥ 35.3553 mm » était refusé à son tour, la demi-corde valant 35,35533906)
            mini = math.ceil(c / 2.0 * 1000.0 - 1e-6) / 1000.0
            raise SD.ErreurDocument(f"R ≥ {exacte(mini)} mm (la demi-corde), ou 0 : un segment")
        else:
            signe = (B[j] > 0.0) - (B[j] < 0.0)
            if not signe:                                  # un segment : l'arc vers l'extérieur du contour
                aire2 = sum(S[i][0] * S[(i + 1) % len(S)][1] - S[(i + 1) % len(S)][0] * S[i][1] for i in range(len(S)))
                signe = 1 if aire2 > 0.0 else -1           # (parcours trigonométrique : l'extérieur est à droite)
            B[j] = SD._net(signe * math.tan(math.asin(min(1.0, c / (2.0 * v))) / 2.0))     # θ/4 = asin(c/2R)/2
    f["sommets"] = [list(x) for x in S]
    f["bulges"] = B


def cintrer(document: Dict, ident: int, arete: int, point: Sequence[float], tolerance: float = 0.0) -> Dict:
    """Le nouveau document où l'arête ``arete`` du contour ``ident`` passe, en son milieu, par ``point`` (mm, repère de la
    section) : la flèche est la distance signée du point à la corde, mesurée sur sa normale ; bulge = 2 · flèche / corde
    (borné à BULGE_MAX). À moins de ``tolerance`` (mm) de la corde, l'arête redevient droite."""
    doc = copy.deepcopy(document)
    o = SD._objet(doc, ident)
    if o is None or o["forme"].get("type") != "contour":
        raise SD.ErreurDocument(f"l'objet {ident} n'est pas un contour")
    f = o["forme"]
    S, B = _sommets_bulges(f)
    if len(S) < 3:
        raise SD.ErreurDocument("un contour a trois sommets au moins")
    j = int(arete) % len(S)
    m, nr, c = _arete_contour(S[j], S[(j + 1) % len(S)])
    if c <= 0.0:
        raise SD.ErreurDocument("arête de longueur nulle")
    q = SD.placement_local(o).inverse().point((float(point[0]), float(point[1])))
    fl = (q[0] - m[0]) * nr[0] + (q[1] - m[1]) * nr[1]
    if abs(fl) <= max(0.0, float(tolerance)):
        fl = 0.0
    B[j] = SD._net(max(-BULGE_MAX, min(BULGE_MAX, 2.0 * fl / c)))
    f["sommets"] = [list(x) for x in S]
    f["bulges"] = B
    return SD.appliquer_liens(doc)


def _lu_et_modele(document: Dict):
    from . import section_libre as SL                    # (import ici : section_libre s'appuie sur les mêmes modules)
    m = SL.Modele(document)
    return m, _instances(m)


def _regler_repetition(document: Dict, doc: Dict, o: Dict, nom: str, v: float) -> Dict:
    rep = o.get("repeter")
    ident = o["id"]
    if not rep:
        raise SD.ErreurDocument(f"l'objet {ident} n'est pas répété")
    if nom == "n":
        n = int(round(v))
        if not 1 <= n <= SD.N_COPIES_MAX:
            raise SD.ErreurDocument(f"n de 1 à {SD.N_COPIES_MAX}")
        if rep["type"] == "polaire" and abs(abs(int(rep["n"]) * float(rep["pas"])) - 360.0) <= 1e-9:
            rep["pas"] = math.copysign(360.0 / n, float(rep["pas"]))     # un tour complet reste un tour complet
        rep["n"] = n
        return SD.appliquer_liens(doc)
    if nom == "pas":
        if rep["type"] == "polaire":
            rep["pas"] = v
        elif rep["type"] == "lineaire":
            p = SD._point(rep["pas"])
            L = math.hypot(p[0], p[1])
            if L == 0.0:
                raise SD.ErreurDocument("pas nul : sa direction n'existe pas")
            rep["pas"] = [SD._net(p[0] * v / L), SD._net(p[1] * v / L)]
        return SD.appliquer_liens(doc)
    m, insts = _lu_et_modele(document)
    c0 = _centre_inst(insts[(ident, 0)])
    if nom == "entraxe" and rep["type"] == "miroir":
        if not v > 0.0:
            raise SD.ErreurDocument("un entraxe est positif")
        axe = rep.get("axe") or {}
        q = SD._point(axe.get("point", (0.0, 0.0)))
        a = math.radians(float(axe.get("angle", 0.0)))
        d = (math.cos(a), math.sin(a))
        pied_t = (c0[0] - q[0]) * d[0] + (c0[1] - q[1]) * d[1]
        pied = (q[0] + pied_t * d[0], q[1] + pied_t * d[1])
        nu = _normale_axe(c0, q, a)
        # l'original seul se déplace (son point de référence est ``pos``) ; l'axe reste, la copie suit en miroir
        o["pos"] = [SD._net(pied[0] + 0.5 * v * nu[0]), SD._net(pied[1] + 0.5 * v * nu[1])]
        return SD.appliquer_liens(doc)
    if rep["type"] == "polaire" and nom in ("rayon", "angle"):
        C = SD._point(rep.get("centre", (0.0, 0.0)))
        R = math.hypot(c0[0] - C[0], c0[1] - C[1])
        if nom == "rayon":
            if not v > 0.0:
                raise SD.ErreurDocument("un rayon est positif")
            u = ((c0[0] - C[0]) / R, (c0[1] - C[1]) / R) if R > 0.0 else (1.0, 0.0)
            o["pos"] = [SD._net(C[0] + v * u[0]), SD._net(C[1] + v * u[1])]
            return SD.appliquer_liens(doc)
        a0 = math.degrees(math.atan2(c0[1] - C[1], c0[0] - C[0]))
        return SD.tourner_autour(document, ident, C, v - a0)
    raise SD.ErreurDocument(f"cote {ident}:{nom} : sans objet pour une répétition « {rep['type']} »")


def _regler_coupe(document: Dict, o: Dict, nom: str, v: float) -> None:
    """La droite d'une coupe réglée par sa cote d'atelier (et la cote tapée devient sa référence), ou tournée autour de
    son point de référence (le croisement de son bord, ou son point) pour son angle."""
    m, insts = _lu_et_modele(document)
    inst = insts.get((o["id"], 0))
    if inst is None or inst["demi_plan"] is None:
        raise SD.ErreurDocument(f"la coupe {o['id']} n'est pas lisible")
    boite = _boite_pieces(m, o.get("cibles"), inst["rang"])
    if boite is None:
        raise SD.ErreurDocument(f"la coupe {o['id']} ne vise aucune pièce")
    q, d = _droite_coupe(inst)
    an = analyse_coupe(q, d, boite, inst["demi_plan"][1])
    y0, y1, z0, z1 = boite
    pl = inst["placement"]
    f = o["forme"]
    if nom == "angle":                                   # la droite tourne autour de son point de référence
        P = an.get("croisement") or q
        f["angle"] = v
        f["point"] = [SD._net(x) for x in pl.inverse().point(P)]
        return
    if nom == "du_bas" and an["genre"] == "horizontale":
        P = (q[0], z0 + v)
    elif nom == "du_haut" and an["genre"] == "horizontale":
        P = (q[0], z1 - v)
    elif nom == "du_gauche" and an["genre"] == "verticale":
        P = (y0 + v, q[1])
    elif nom == "du_droit" and an["genre"] == "verticale":
        P = (y1 - v, q[1])
    elif nom == "jusqu_au_bord" and an["genre"] == "oblique" and an["bord"] is not None:
        w, s = an["coin"], an["le_long"]
        P = (w[0] + v * s[0], w[1] + v * s[1])
    else:
        raise SD.ErreurDocument(f"cote {o['id']}:{nom} : sans objet pour cette coupe ({an['genre']})")
    f["point"] = [SD._net(x) for x in pl.inverse().point(P)]
    f["ref"] = nom


def choisir(document: Dict, cle: str, groupe: str, valeur) -> Dict:
    """Le nouveau document où la puce ``groupe`` de la cote ``cle`` vaut ``valeur`` : la largeur d'une entaille se
    mesure en arc ou en corde (« mesure »), au rayon ext, moy, int ou donné en mm (« rayon »), flancs radiaux ou
    parallèles (« flancs ») ; la valeur tapée reste, son sens change (150 en corde ouvre un peu plus que 150 en arc)."""
    ident, nom = _cle(cle)
    doc = copy.deepcopy(document)
    o = SD._objet(doc, ident)
    f = o["forme"]
    permis = {"mesure": SF.MESURES, "rayon": SF.RAYONS, "flancs": SF.FLANCS}
    if f.get("type") != "entaille" or nom != "largeur" or groupe not in permis:
        raise SD.ErreurDocument(f"choix inconnu : {repete(cle)} · {repete(groupe)}")
    if valeur not in permis[groupe]:
        if groupe != "rayon":
            raise SD.ErreurDocument(f"{groupe} : {', '.join(permis[groupe])} (reçu {repete(valeur)})")
        valeur = _nombre(valeur)
        if not valeur > 0.0:
            raise SD.ErreurDocument("un rayon de mesure est positif")
    f[groupe] = valeur
    return SD.appliquer_liens(doc)
