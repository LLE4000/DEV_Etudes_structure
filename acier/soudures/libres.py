# -*- coding: utf-8 -*-
"""Les CORDONS LIBRES (C8) : des éléments saisis — segments et arcs — deviennent les cordons du calcul.

Un ÉLÉMENT (une ligne du tableau) : ``type`` « segment » (x1, y1, x2, y2) ou « arc » (xc, yc, r, ang1 → ang2 dans le sens
trigonométrique, ou ``balayage`` signé, ou ``longueur`` développée) ; ``a`` la gorge ; ``cote`` (+1 : la pièce rapportée à
GAUCHE du sens de parcours) ; ``retours`` ; ``troncons`` {n, l}. La version 2 de la note (04/12/2026) y ajoute :
- ``actif`` (faux : la ligne garde ses données mais n'est pas soudée — un bord candidat d'un préréglage) ;
- ``passe`` : une étiquette ; les éléments contigus qui la portent sont soudés d'un trait (§4.5.1) ;
- ``soudure`` : le type de soudure (``SOUDURES`` ; « angle » par défaut) — ce que « Personnaliser » reprend d'un
  gabarit à pénétration (C2, C3, C5, C6, C7) sans rien perdre ;
- ``t`` : l'épaisseur de la pièce soudée debout ou bout à bout (« Personnaliser » l'écrit) : la section d'une pleine
  pénétration, la borne d'une partielle (``penetrations``) ; ``p`` : la profondeur p₁ + p₂ d'une pleine pénétration qui vient
  de pénétrations partielles d'un gabarit — elle ne l'est plus sur une pièce plus épaisse —, ou celle d'un cordon d'angle qui
  renforce une pénétration (gorge a = p + a_r : ``profondeur``) ; ``t_propre`` : cette épaisseur est
  celle du cordon, elle ne suit pas t_B (l'âme d'un C5 ; une épaisseur saisie sur sa ligne) ;
- ``dessous`` : le cordon est sous la pièce rapportée, contre le bout de la pièce support (C1, « bout de A ») : sa bande se
  dessine du côté de la pièce rapportée (24/12/2026, SOUD-14) ;
- l'IDENTITÉ physique (``doublons.py``) : ``piece`` (la pièce rapportée — ses deux bouts, quand elle est soudée par tronçons :
  ``_aux_bouts``), ``face`` (sa face), ``paire`` (deux faces d'un même plat, déclarées) ; ``id`` : le bord d'un préréglage
  (``prereglages.py``).
Les réglages d'une passe entière (``params["passes"][étiquette]``) : ``troncons`` {n, l}, répartis sur toute la passe
(un tube carré soudé par tronçons, comme C6). L'assemblage par RECOUVREMENT (``params["recouvrement"]`` : oui, non, ou absent —
la question se pose alors pour un cordon plus long que 150·a) ne garde que la réponse : βLw (§4.11) se relit à chaque calcul,
cordon par cordon (``cordons_longs``, ``reduire`` ; une note d'avant le 24/12/2026 portait {L_j, a} : « oui »). Le gabarit d'origine
(``gabarit`` : ses pièces pour le dessin) vient de « Personnaliser ». Les limites de la fig. 4.1 lisent t_A et t_B au moment du
calcul (``controles.epaisseur_jointe`` ; une clé ``t_min`` d'une note d'avant est ignorée).

Avant le 04/12/2026, ce code était dans ``configurations.py`` (qui le reprend tel quel). Unités : mm, degrés saisis.
"""
import math
from typing import Dict, List, Optional, Tuple

from . import trace as TR
from .affichage import ecart, saisie
from .cordon import (L_MIN_ABS, beta_Lw, cordon_angle, cordon_bout_a_bout, cordon_bout_a_bout_T, lignes_bande,
                     lignes_pleine_penetration)
from .groupe import Efforts

CONTINU = {"n": 0, "l": 60.0}
ELEMENT_SEGMENT = {"type": "segment", "x1": 0.0, "y1": 0.0, "x2": 100.0, "y2": 0.0, "a": 5.0, "cote": 1, "retours": False,
                   "troncons": dict(CONTINU)}
ELEMENT_ARC = {"type": "arc", "xc": 0.0, "yc": 0.0, "r": 50.0, "ang1": 0.0, "ang2": 360.0, "a": 5.0, "cote": 1,
               "troncons": dict(CONTINU)}

# Le TYPE DE SOUDURE d'un élément (« angle » par défaut). Les quatre autres reprennent EXACTEMENT les soudures des
# gabarits (``configurations.jonction_T``, ``c6``, ``c7``) : « Personnaliser » ne perd rien.
SOUDURES = {
    "angle": "cordon d'angle, gorge a",
    "partielle": "pénétration partielle d'une face, sans renfort : gorge p = a dans l'épaisseur de la pièce (§4.7.2)",
    "pleine": "pleine pénétration d'une pièce debout d'épaisseur t (§4.7.1) : un segment est son plan moyen, un arc la face "
              "extérieure du tube",
    "bout": "bout à bout dans le plan, pénétration partielle : gorge a (§4.7.2)",
    "bout_pleine": "bout à bout dans le plan, pleine pénétration d'épaisseur t (§4.7.1)",
}
# les clés d'un élément que la relecture de l'écran GARDE (version 2 de la note ; ``api_web.soudures._normaliser_c8`` :
# avant, la relecture reconstruisait l'élément depuis les colonnes du tableau Streamlit et jetait le reste). (04/12/2026)
# « portion » et « arete » : un bord soudé sur une PARTIE seulement (``prereglages.porter``) — la relecture les jetait, et
# l'élément devenait un bord entier de la longueur soudée : le dessin montrait un trapèze, la phrase « dessous » au lieu
# de « 40 mm sur le bord bas », et la dimension suivante soudait l'arête ENTIÈRE (vu au navigateur, tablette paysage :
# la toile qui change de taille relance le calcul).
# (24/12/2026) « frontal » : le bout d'un plat dans le recouvrement C1 dont il vient, en travers de N (``longueurs_recouvrement``).
CLES_V2 = ("actif", "passe", "piece", "face", "paire", "longueur", "balayage", "soudure", "t", "id", "retours", "portion", "arete",
           "frontal", "p", "t_propre", "dessous")
TEXTES_V2 = ("passe", "piece", "face", "paire", "id")          # des étiquettes (du texte)


def _kn(v):
    return float(v) * 1e3


def _knm(v):
    return float(v) * 1e6


def _tr(p: Dict, cle: str = "troncons") -> Dict:
    """Le paramètre de tronçons normalisé : {"n": entier ≥ 0, "l": mm}."""
    t = p.get(cle) or {}
    return {"n": int(t.get("n", 0) or 0), "l": float(t.get("l", CONTINU["l"]) or CONTINU["l"])}


# ------------------------------------------------------------------ éléments
def elements_c8(p: Dict) -> List[Dict]:
    """Les éléments saisis, normalisés (l'ancienne clé ``cordons`` — segments seuls — reste lue)."""
    src = p.get("elements")
    if src is None:
        src = p.get("cordons", [])
    out = []
    for i, c in enumerate(src, 1):
        typ = c.get("type", "segment")
        base = dict(ELEMENT_ARC if typ == "arc" else ELEMENT_SEGMENT)
        base.update(c)
        base["type"] = typ
        base.setdefault("nom", "")
        base["nom"] = base.get("nom") or (f"arc {i}" if typ == "arc" else f"cordon {i}")
        out.append(base)
    return out


def est_actif(el: Dict) -> bool:
    """Un élément soudé : ``actif`` absent ou vrai (faux : la ligne garde ses données, rien n'est soudé)."""
    return el.get("actif", True) is not False


def soudure_de(el: Dict) -> str:
    """Le type de soudure d'un élément (« angle » par défaut) ; un type inconnu est refusé en nommant l'élément."""
    sd = el.get("soudure") or "angle"
    if sd not in SOUDURES:
        raise ValueError(f"{el.get('nom', 'cordon')} : type de soudure inconnu « {sd} » ({', '.join(SOUDURES)})")
    return sd


def _epaisseur(el: Dict) -> float:
    """L'épaisseur t (mm) d'une pleine pénétration, exigée et positive."""
    try:
        t = float(el.get("t") or 0.0)
    except (TypeError, ValueError):
        t = 0.0
    if not t > 0.0:
        raise ValueError(f"{el['nom']} : pleine pénétration sans épaisseur de pièce (t > 0 exigé)")
    p = _lire_t(el.get("p"))
    if p is not None and p < t - 1e-9:
        raise ValueError(f"{el['nom']} : les pénétrations du gabarit, {saisie(p)} mm en tout, ne traversent pas la pièce de t = {saisie(t)} mm : "
                         "ce n'est pas une pleine pénétration (EN 1993-1-8 §4.7.1) — reprendre le gabarit")
    return t


def balayage_element(el: Dict) -> float:
    """Le balayage SIGNÉ (degrés) d'un arc saisi : sa ``longueur`` développée (mm, signée : < 0 dans le sens horaire), ou
    son ``balayage`` signé, ou ses angles ang1 → ang2 dans le sens trigonométrique (``trace.balayage_degres`` : à cheval
    sur 0°/360° admis, 350 → 10 vaut 20°) ; un tour au plus."""
    r = float(el["r"])
    lg, bal = el.get("longueur"), el.get("balayage")
    if isinstance(lg, (int, float)) and not isinstance(lg, bool) and lg != 0:
        return max(-360.0, min(360.0, math.degrees(float(lg) / r)))
    if isinstance(bal, (int, float)) and not isinstance(bal, bool) and bal != 0:
        return max(-360.0, min(360.0, float(bal)))
    return TR.balayage_degres(float(el["ang1"]), float(el["ang2"]))


def morceau_element(el: Dict) -> Dict:
    """Le morceau EXACT d'un élément des cordons libres : un segment, ou un arc (centre, rayon, départ, balayage signé)."""
    if el["type"] == "arc":
        r = float(el["r"])
        if not r > 0:                                        # (SDR-14) un rayon nul ou négatif est refusé, en nommant l'arc
            raise ValueError(f"{el['nom']} : rayon r = {saisie(r)} mm — un arc a un rayon positif")
        try:
            dt = balayage_element(el)
        except ValueError as e:
            raise ValueError(f"{el['nom']} : {e}") from None
        return TR.morceau_arc((float(el["xc"]), float(el["yc"])), r, math.radians(float(el["ang1"])), math.radians(dt))
    return TR.segment((float(el["x1"]), float(el["y1"])), (float(el["x2"]), float(el["y2"])))


def proche(p, q) -> bool:
    return math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1])) <= TR.TOL_JONCTION


TOL_HAUT = 1e-6                # mm : deux points du chemin à cette hauteur près sont tous deux « en haut »


def point_haut(ms: List[Dict]) -> Tuple[float, float]:
    """Le point le plus haut d'un chemin, au milieu en x de son sommet (l'origine des tronçons d'un chemin fermé : le
    premier y est centré) : parmi les bouts des morceaux et les sommets d'arc (θ = 90° dans l'arc : (c_x ; c_y + r)), les
    plus hauts — un côté horizontal en haut : son milieu ; un sommet d'arc : lui-même. L'abscisse est arrondie au
    nanomètre (le bruit de cos 90° = 6·10⁻¹⁷ : un contour centré garde x = 0, au bit près).
    Avant (relecture du 04/12/2026), x valait TOUJOURS 0 : un contour fermé posé loin de l'origine centrait son premier
    tronçon au point du contour le plus proche de (0 ; y_max), pas en haut — le résultat dépendait de la position du
    dessin (un carré de 200 mm soudé d'une passe par 4 tronçons de 60 mm, V_x 20 kN, M_z 3 kN·m : 22,02 % centré sur
    l'origine, 17,66 % le même carré translaté de (+137 ; 0) — côté non sûr)."""
    pts: List[Tuple[float, float]] = []
    for m in ms:
        pts += [(float(TR.debut(m)[0]), float(TR.debut(m)[1])), (float(TR.fin(m)[0]), float(TR.fin(m)[1]))]
        if m["type"] == "arc":
            lo, hi = sorted((m["t0"], m["t0"] + m["dt"]))
            if 0.5 * math.pi + 2.0 * math.pi * math.ceil((lo - 0.5 * math.pi) / (2.0 * math.pi)) <= hi:
                pts.append((float(m["c"][0]), m["c"][1] + m["r"]))
    y_max = max(y for _, y in pts)
    xs = [x for x, y in pts if y >= y_max - TOL_HAUT]
    return (round(0.5 * (min(xs) + max(xs)), 9) + 0.0, y_max)


# ------------------------------------------------------------------ passes
def tangente(m: Dict, u: float) -> Tuple[float, float]:
    """La direction unitaire de parcours du morceau m à l'abscisse u (mm)."""
    if m["type"] == "arc":
        sg = 1.0 if m["dt"] >= 0 else -1.0
        t = m["t0"] + sg * u / m["r"]
        return (-sg * math.sin(t), sg * math.cos(t))
    dx, dy = float(m["p2"][0]) - float(m["p1"][0]), float(m["p2"][1]) - float(m["p1"][1])
    n = math.hypot(dx, dy) or 1.0
    return (dx / n, dy / n)


def element_porteur(run: List[Tuple[Dict, Dict, int]], P, T=None) -> int:
    """L'indice (dans la liste saisie, ``_index``) de l'élément de la passe ``run`` qui porte le point P de son chemin, parcouru
    dans la direction T : celui dont le morceau passe le plus près de P (au micron) ; à égalité (deux éléments l'un sur
    l'autre, une passe qui revient sur ses pas), celui qui va dans le sens T ; puis le premier (une jonction)."""
    def cle(i: int):
        m = run[i][1]
        u = TR.abscisse_pres([m], False, P)
        Q = TR.point_morceau(m, u)
        d = round(math.hypot(float(Q[0]) - float(P[0]), float(Q[1]) - float(P[1])), 6)
        if T is None:
            return (d, 0.0)
        t = tangente(m, u)
        return (d, -(t[0] * float(T[0]) + t[1] * float(T[1])))
    k = min(range(len(run)), key=cle)
    return int(run[k][0].get("_index", -1))


def _accrocher(run: List[Tuple[Dict, Dict, int]], x: Dict, m: Dict, cote: int) -> bool:
    """Accroche l'élément x (morceau m, côté) à la passe ``run`` s'il en touche un bout ; vrai s'il y est accroché. Au bout
    FINAL d'abord (la règle d'avant, dans l'ordre de la liste : les mêmes passes, au bit près, quand la liste suit le
    soudage), un élément saisi à l'envers retourné (sa pièce gardée du même côté) ; puis, pour une passe d'un seul
    élément, la règle d'avant aussi (le premier retourné) ; enfin au bout INITIAL (``run`` complété par devant)."""
    bout = TR.fin(run[-1][1])
    if proche(TR.debut(m), bout):
        run.append((x, m, cote))
    elif proche(TR.fin(m), bout):
        run.append((x, TR.inverser(m), -cote))
    elif len(run) == 1 and proche(TR.debut(m), TR.debut(run[0][1])):
        e0, m0, c0 = run[0]
        run[:] = [(e0, TR.inverser(m0), -c0), (x, m, cote)]
    elif len(run) == 1 and proche(TR.fin(m), TR.debut(run[0][1])):
        e0, m0, c0 = run[0]
        run[:] = [(e0, TR.inverser(m0), -c0), (x, TR.inverser(m), -cote)]
    elif proche(TR.fin(m), TR.debut(run[0][1])):
        run.insert(0, (x, m, cote))
    elif proche(TR.debut(m), TR.debut(run[0][1])):
        run.insert(0, (x, TR.inverser(m), -cote))
    else:
        return False
    return True


def passes(elements: List[Dict]) -> List[List[Tuple[Dict, Dict, int]]]:
    """Les PASSES des cordons libres, chacune une liste de (élément, morceau, côté) dans le sens du soudage. Un élément
    sans ``passe`` est sa propre passe (le défaut : chaque élément raccourci de a à ses deux bouts). Les éléments d'une
    même ``passe`` (une étiquette) se suivent bout à bout, QUEL QUE SOIT leur ordre dans la liste : chacun s'accroche à un
    bout de la passe (``_accrocher`` ; un élément saisi à l'envers est retourné, sa pièce gardée du même côté) ; un
    élément qui ne touche encore aucun bout attend qu'un autre l'y relie. Ce qui reste séparé (un élément manquant ou
    désactivé, des morceaux non contigus) ouvre une passe neuve — ``c8`` le dit.
    Avant (relecture du 04/12/2026), seul l'ordre de la liste comptait : le C du bureau étiqueté d'un trait, saisi haut,
    bas, verticale, devenait deux passes en silence (« haut » seul, « bas + verticale ») — L_eff 460 mm et 21,69 % au lieu
    de 480 mm et 20,51 %."""
    out: List[List[Tuple[Dict, Dict, int]]] = []
    vues = set()
    for el in elements:
        lab = str(el.get("passe") or "")
        if not lab:
            out.append([(el, morceau_element(el), int(el.get("cote", 1)))])
            continue
        if lab in vues:
            continue
        vues.add(lab)
        restants = [(x, morceau_element(x), int(x.get("cote", 1))) for x in elements if str(x.get("passe") or "") == lab]
        while restants:
            run = [restants.pop(0)]
            attente: List[Tuple[Dict, Dict, int]] = []
            for x, m, cote in restants:
                if not _accrocher(run, x, m, cote):
                    attente.append((x, m, cote))
                    continue
                # une pièce accrochée peut relier celles qui attendaient
                encore = True
                while encore:
                    encore = False
                    for k, (xa, ma, ca) in enumerate(attente):
                        if _accrocher(run, xa, ma, ca):
                            del attente[k]
                            encore = True
                            break
            out.append(run)
            restants = attente
    return out


def _passe_continue(lab: str, run: List[Tuple[Dict, Dict, int]], notes: List[str]) -> List:
    """Les cordons d'une passe de plusieurs éléments soudés d'un trait (§4.5.1) : raccourcie de a à ses deux bouts
    LIBRES seulement (rien aux jonctions ; une passe fermée, nulle part) ; exclue si l − 2a < max(30 mm ; 6a) (a : la
    plus grande gorge de la passe). Chaque élément garde son nom, sa gorge et son côté (une ligne du tableau)."""
    if any(_tr(el)["n"] >= 1 for el, _, _ in run):
        raise ValueError(f"passe « {lab} » : des tronçons sur une passe de plusieurs éléments — une soudure discontinue est "
                         "faite de passes séparées (retirer l'étiquette de passe, ou souder en continu)")
    ms = [m for _, m, _ in run]
    longs = [TR.longueur(m) for m in ms]
    L = sum(longs)
    ferme = proche(TR.fin(ms[-1]), TR.debut(ms[0]))
    el0, el1 = run[0][0], run[-1][0]
    a0 = 0.0 if (ferme or el0.get("retours")) else float(el0["a"])
    a1 = 0.0 if (ferme or el1.get("retours")) else float(el1["a"])
    s0, s1 = a0, L - a1
    a_ref = max(float(el["a"]) for el, _, _ in run)
    exclu = (s1 - s0) < max(L_MIN_ABS, 6.0 * a_ref) - 1e-9
    noms = " + ".join(el["nom"] for el, _, _ in run)
    notes.append(f"passe « {lab} » : {noms} soudés d'un trait (§4.5.1) — "
                 + (f"passe fermée, longueur entière l = {saisie(L)} mm" if ferme else
                    f"raccourcie de a à ses deux bouts libres seulement : l = {saisie(L)} mm, "
                    f"l_eff = {ecart(s1 - s0, max(L_MIN_ABS, 6.0 * a_ref))} mm"))
    cs: List = []
    acc = 0.0
    for (el, m, cote), d in zip(run, longs):
        u0, u1 = max(s0 - acc, 0.0), min(s1 - acc, d)
        acc += d
        if u1 - u0 <= 1e-9:
            continue                                            # tout l'élément tombe dans le raccourcissement d'un bout
        c = TR._cordon(TR.sous_morceau(m, u0, u1), cordon_angle, el["nom"], float(el["a"]), cote, continu=True,
                       chaine=el["nom"], ferme=ferme, l_chaine=d, exclu=exclu, passe=lab, l_passe=L)
        c.element = int(el.get("_index", -1))
        c.dessous = bool(el.get("dessous"))
        cs.append(c)
    return cs


def _passe_uniforme(lab: str, run: List[Tuple[Dict, Dict, int]], reglage: Dict, notes: List[str], disc: List[Dict]) -> List:
    """Une passe soudée d'un trait PAR TRONÇONS (``params["passes"][lab]["troncons"]``, répartis sur toute la passe, le
    premier centré en haut d'une passe fermée — la règle de C6) ou à PÉNÉTRATION partielle : un seul chemin, comme le
    pourtour d'un tube (``trace.chaine_ou_troncons``) ; sa gorge, son côté et son type de soudure sont uniques."""
    if any(_tr(el)["n"] >= 1 for el, _, _ in run):
        raise ValueError(f"passe « {lab} » : des tronçons sur un élément d'une passe — les tronçons d'une passe entière se donnent "
                         "pour la passe (« passes »)")
    a_s = {float(el["a"]) for el, _, _ in run}
    cotes = {c for _, _, c in run}
    sds = {soudure_de(el) for el, _, _ in run}
    if len(a_s) > 1 or len(cotes) > 1 or len(sds) > 1:
        raise ValueError(f"passe « {lab} » : soudée par tronçons ou à pénétration, une passe a une seule gorge, un seul côté et un "
                         "seul type de soudure")
    sd = sds.pop()
    if sd not in ("angle", "partielle"):
        raise ValueError(f"passe « {lab} » : {SOUDURES[sd]} — sur une passe de plusieurs éléments, non pris en charge (un "
                         "élément à la fois)")
    a, cote = a_s.pop(), cotes.pop()
    tr = _tr(reglage)
    ms = [m for _, m, _ in run]
    ferme = proche(TR.fin(ms[-1]), TR.debut(ms[0]))
    L = sum(TR.longueur(m) for m in ms)
    s0 = TR.abscisse_pres(ms, True, point_haut(ms)) if ferme else 0.0
    face = TR.chaine_ou_troncons(lab, ms, a, cote, ferme, tr, s_origine=s0,
                                 **({"constructeur": cordon_bout_a_bout_T} if sd == "partielle" else {}))
    for c in face:
        # chaque cordon de calcul à l'élément saisi qui le porte (les lignes de la bande, ci-dessous, le gardent). Avant
        # (relecture du 04/12/2026), tous allaient au PREMIER élément de la passe : ``elements[]`` donnait tous les
        # tronçons d'un carré au premier côté, et rien aux trois autres
        c.element = element_porteur(run, c.milieu(), c.e_a)
    cs = lignes_bande(face, a) if sd == "partielle" else face
    noms = " + ".join(el["nom"] for el, _, _ in run)
    notes.append(f"passe « {lab} » : {noms} soudés d'un trait (§4.5.1)"
                 + (f" par {tr['n']} tronçon{'s' if tr['n'] > 1 else ''} de {saisie(tr['l'])} mm" if tr["n"] >= 1 else "")
                 + (" — passe fermée" if ferme else ""))
    if tr["n"] >= 1:
        disc.append({"nom": lab, "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, ferme, tr["n"], tr["l"]),
                     "ferme": ferme, "L": L})
    return cs


# ------------------------------------------------------------------ les pénétrations (§4.7)
PENETREES = ("partielle", "bout")                # les pénétrations partielles ; « pleine » et « bout_pleine » valent la pièce
ENTIERES = ("pleine", "bout_pleine")


def _lire_t(x) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 else None


def profondeur(el: Dict) -> Optional[float]:
    """La profondeur p (mm) dont un élément pénètre sa pièce : la gorge d'une pénétration partielle ; le ``p`` que garde un cordon
    d'angle à pénétration profonde (§4.5.2(3) : p + a_r, le renfort d'un gabarit), au plus sa gorge ; None : il ne la pénètre pas."""
    if soudure_de(el) in PENETREES:
        return float(el["a"])
    p = _lire_t(el.get("p")) if soudure_de(el) == "angle" else None
    return None if p is None else min(p, float(el["a"]))


def epaisseur_soudee(el: Dict, p: Dict) -> Optional[float]:
    """L'épaisseur t (mm) de la pièce qu'un élément pénètre : la sienne (``t``), sinon celle des pièces du cas — t_B d'une
    pièce debout, la plus mince des deux d'un bout à bout ; None : inconnue. Un C7 « personnalisé » est un bout à bout, même
    soudé d'une seule face, quand sa bande se pose dans la section du plat (``configurations.c7``)."""
    t = _lire_t(el.get("t"))
    if t is not None:
        return t
    bout = soudure_de(el) in ("bout", "bout_pleine") or (p.get("gabarit") or {}).get("config") == "C7"
    ts = [x for x in (_lire_t(p.get(k)) for k in (("tA", "tB") if bout else ("tB",))) if x is not None]
    return min(ts) if ts else None


def dehors(el: Dict) -> Tuple[float, float]:
    """La normale unitaire d'un segment, dans le plan, qui SORT de la pièce soudée (celle de ``cordon.cordon_angle``)."""
    dx, dy = float(el["x2"]) - float(el["x1"]), float(el["y2"]) - float(el["y1"])
    n = math.hypot(dx, dy) or 1.0
    s = float(el.get("cote", 1))
    return (s * dy / n, -s * dx / n)


def en_regard(e1: Dict, e2: Dict) -> Optional[Tuple[float, bool]]:
    """(d, mêmes bouts) : deux faces d'UNE pièce debout, l'une en face de l'autre à la distance d — parallèles, la pièce
    entre elles, et qui se couvrent en longueur ; None sinon."""
    n1, n2 = dehors(e1), dehors(e2)
    if n1[0] * n2[0] + n1[1] * n2[1] > -1.0 + 1e-9:            # (un segment de longueur nulle aussi : refusé plus loin, en le nommant)
        return None
    x1, y1 = float(e1["x1"]), float(e1["y1"])
    L = math.hypot(float(e1["x2"]) - x1, float(e1["y2"]) - y1)
    u = ((float(e1["x2"]) - x1) / L, (float(e1["y2"]) - y1) / L)
    ds = [-((float(e2[a]) - x1) * n1[0] + (float(e2[b]) - y1) * n1[1]) for a, b in (("x1", "y1"), ("x2", "y2"))]
    s0, s1 = sorted((float(e2[a]) - x1) * u[0] + (float(e2[b]) - y1) * u[1] for a, b in (("x1", "y1"), ("x2", "y2")))
    if min(ds) <= 1e-6 or min(L, s1) - max(0.0, s0) <= 1e-6:
        return None
    return min(ds), abs(s0) <= TR.TOL_JONCTION and abs(s1 - L) <= TR.TOL_JONCTION


def _nom_commun(noms: List[str]) -> str:
    """« cordon 1 + 2 », « âme droite + gauche » : les mots communs du début dits une fois."""
    mots = [n.split(" ") for n in noms]
    k = 0
    while len(noms) > 1 and all(len(m) > k + 1 for m in mots) and len({m[k] for m in mots}) == 1:
        k += 1
    return " ".join(mots[0][:k] + [" + ".join(" ".join(m[k:]) for m in mots)])


def _entiere(els: List[Dict], t: float) -> Dict:
    """L'élément à PLEINE pénétration de la pièce que ces faces (une, ou deux en regard) traversent : son plan moyen."""
    e = els[0]
    out = dict(e, nom=_nom_commun([x["nom"] for x in els]), a=float(t), t=float(t), p=float(t))
    for x in els:                                                # (le résumé des éléments, la note et le dessin le relisent)
        x["entiere"] = {"nom": out["nom"], "t": float(t), "porteur": e["_index"]}
    if soudure_de(e) == "bout" or e["type"] == "arc":            # (la ligne du joint ; la face extérieure du tube)
        return dict(out, soudure="bout_pleine" if soudure_de(e) == "bout" else "pleine")
    n = dehors(e)
    return dict(out, soudure="pleine", **{k + i: float(e[k + i]) - n[j] * t / 2.0 for j, k in enumerate("xy") for i in "12"})


def penetrations(actifs: List[Dict], p: Dict, notes: List[str]) -> List[Dict]:
    """Les éléments à pénétration PARTIELLE sous la règle des gabarits (``configurations.jonction_T``, ``c7`` ; audit du
    23/12/2026, SOUD-02). Une pénétration ne dépasse pas l'épaisseur t de sa pièce : refus (``borne_penetration``,
    EN 1993-1-8 §4.7.2). Une face où p = t, deux faces en regard où p₁ + p₂ ≥ t TRAVERSENT la pièce : c'est une pleine
    pénétration, la pièce gouverne (§4.7.1) — un seul élément, au plan moyen, sous le nom des deux ; refusé par tronçons
    (§4.3.4), et quand deux faces ne se couvrent pas l'une l'autre. Avant, la règle n'était que dans les gabarits : C7 t 12,
    p 5 des deux faces, N 600, personnalisé puis a 8 : 16 mm de métal dans un plat de 12, 72,3 % « Conforme » au lieu
    de 106,4 %. La profondeur est celle de ``profondeur`` : un cordon à renfort la garde sous sa gorge p + a_r."""
    from .configurations import borne_penetration, refuser_troncons, texte_traverse      # (configurations importe ce fichier : à l'appel)
    faces = [el for el in actifs if profondeur(el) is not None]
    if not faces:
        return actifs
    ps = {el["_index"]: float(profondeur(el) or 0.0) for el in faces}
    epaisseurs = {el["_index"]: epaisseur_soudee(el, p) for el in faces}
    for el in faces:
        if epaisseurs[el["_index"]] is not None:
            borne_penetration(el["nom"], ps[el["_index"]], epaisseurs[el["_index"]])
    entieres: List[Tuple[List[Dict], float]] = []             # deux faces en regard d'abord, puis une face seule
    for i, e1 in enumerate(faces):
        for e2 in faces[i + 1:]:
            if soudure_de(e1) == soudure_de(e2) == "bout":
                bouts = {(round(float(e[a]), 6), round(float(e[b]), 6)) for e in (e1, e2) for a, b in (("x1", "y1"), ("x2", "y2"))}
                d, memes = (epaisseurs[e1["_index"]], True) if len(bouts) == 2 else (None, False)
            elif "bout" not in (soudure_de(e1), soudure_de(e2)) and e1["type"] == e2["type"] == "segment":
                d, memes = en_regard(e1, e2) or (None, False)
            else:
                continue
            somme = ps[e1["_index"]] + ps[e2["_index"]]
            if d is None or somme < d - 1e-9:
                continue
            if not memes:
                raise ValueError(f"{e1['nom']} et {e2['nom']} : {texte_traverse(somme, d, True)}, la pénétration "
                                 "traverse la pièce sur une partie de sa longueur (EN 1993-1-8 §4.7.1) : réduire p")
            entieres.append(([e1, e2], d))
    entieres += [([el], t) for el in faces for t in (epaisseurs[el["_index"]],) if t is not None and ps[el["_index"]] >= t - 1e-9]
    out = list(actifs)
    for els, t in entieres:
        if not all(any(x is y for y in out) for x in els):
            continue                                            # (une face déjà prise dans une pleine pénétration)
        nom, somme = " et ".join(x["nom"] for x in els), sum(ps[x["_index"]] for x in els)
        refuser_troncons(nom, somme, t, len(els) == 2, *(_tr(x) for x in els))
        notes.append(f"{nom} : {texte_traverse(somme, t, len(els) == 2)} → pleine pénétration, la pièce gouverne (EN 1993-1-8 §4.7.1)")
        k = next(i for i, x in enumerate(out) if x is els[0])
        out[k] = _entiere(els, t)
        out = [x for x in out if not any(x is y for y in els[1:])]
    return out


# ------------------------------------------------------------------ un élément seul
def face_partielle(nom: str, q1, q2, cote: int, p: float, renfort: float, retours: bool, tr: Dict) -> List:
    """Une face soudée à pénétration partielle, le long de la ligne q1 → q2 de la FACE de la pièce rapportée (la pièce
    du côté ``cote`` de ``cordon_angle``) : avec un cordon de renfort a_r, cordon d'angle à pénétration profonde de gorge
    p + a_r posé à la face (§4.5.2(3) — la place de sa gorge est un choix du bureau, docs/acier/SOUDURES.md § 10) ; sans
    renfort, la bande de pénétration [face − p ; face] DANS la pièce, en trois lignes de Simpson (``lignes_bande``)."""
    if float(renfort) > 0:                                  # pénétration profonde : gorge p + a_r à 45°
        return TR.cordons_droits_ou_troncons(nom, tuple(q1[:2]), tuple(q2[:2]), float(p) + float(renfort), cote, retours, tr)
    face = TR.cordons_droits_ou_troncons(nom, tuple(q1[:2]), tuple(q2[:2]), float(p), cote, True, tr, constructeur=cordon_bout_a_bout_T)
    return lignes_bande(face, float(p))


def _pleine_arc(nom: str, m: Dict, cote: int, t: float) -> List:
    """La pleine pénétration d'une paroi de tube posée sur un ARC (sa face extérieure) : trois arcs concentriques
    rentrés de 0, t/2 et t dans la pièce, gorges t/6, 2t/3, t/6 (Simpson, ``configurations.lignes_pleine_tube``)."""
    sg = 1.0 if m["dt"] >= 0 else -1.0
    s = float(cote) * sg                                      # ŝ : r − ŝ·d rentre DANS la pièce (``arc.CordonArc.decaler``)
    ferme = TR.est_tour(math.degrees(m["dt"]))
    L_moy = (m["r"] - s * t / 2.0) * abs(m["dt"])
    out: List = []
    for lib, d, part in (("bord 1", 0.0, 1.0 / 6.0), ("milieu", t / 2, 2.0 / 3.0), ("bord 2", t, 1.0 / 6.0)):
        r = m["r"] - s * d
        if r <= 1e-9:
            raise ValueError(f"{nom} : pleine pénétration d'épaisseur t = {saisie(t)} mm plus grande que le rayon r = {saisie(m['r'])} mm")
        out.append(TR._cordon(TR.morceau_arc(m["c"], r, m["t0"], m["dt"]), cordon_bout_a_bout_T, f"{nom} ({lib})", t * part, cote,
                              pleine=True, retours=True, chaine=nom, l_chaine=L_moy, ferme=ferme, t_piece=t))
    return out


def cordons_element(el: Dict, m: Dict, cote: int) -> List:
    """Les cordons d'un élément SEUL dans sa passe, selon son type de soudure (``SOUDURES``) : un cordon d'angle (avec ses
    tronçons, ses retours), une pénétration partielle sans renfort (la bande), une pleine pénétration (trois lignes de
    Simpson), un bout à bout dans le plan (toute sa longueur : soudure bout à bout, §4.5.1(1))."""
    sd = soudure_de(el)
    tr = _tr(el)
    nom, a = el["nom"], float(el["a"])
    if tr["n"] >= 1 and sd not in ("angle", "partielle"):
        raise ValueError(f"{nom} : {tr['n']} tronçon{'s' if tr['n'] > 1 else ''} de {saisie(tr['l'])} mm — une soudure bout à bout ne se pose pas par "
                         "tronçons (EN 1993-1-8 §4.3.4) : souder en continu")
    if m["type"] == "arc":
        ferme = TR.est_tour(math.degrees(m["dt"]))
        s0 = TR.abscisse_pres([m], True, (m["c"][0], m["c"][1] + m["r"])) if ferme else 0.0
        if sd == "angle":
            if el.get("retours") and tr["n"] < 1 and not ferme:
                # retours d'angle exécutés (§4.5.1) : l'arc entier compte, comme un cordon droit à retours. Avant (relecture
                # du 04/12/2026), un arc ouvert était raccourci de a à ses bouts même avec ses retours (côté sûr, mais la
                # donnée saisie était ignorée en silence : 38 mm d'arc, a 4, retours → l_eff 30 au lieu de 38)
                return [TR._cordon(m, cordon_angle, nom, a, cote, retours=True)]
            return TR.chaine_ou_troncons(nom, [m], a, cote, ferme, tr, s_origine=s0)
        if sd == "partielle":
            return lignes_bande(TR.chaine_ou_troncons(nom, [m], a, cote, ferme, tr, s_origine=s0, constructeur=cordon_bout_a_bout_T), a)
        if sd == "pleine":
            return _pleine_arc(nom, m, cote, _epaisseur(el))
        raise ValueError(f"{nom} : un arc ne se soude pas en « {SOUDURES[sd]} » (un segment seulement)")
    p1, p2 = (float(el["x1"]), float(el["y1"])), (float(el["x2"]), float(el["y2"]))
    if sd == "angle":
        return TR.cordons_droits_ou_troncons(nom, p1, p2, a, cote, bool(el.get("retours", False)), tr)
    if sd == "partielle":
        return face_partielle(nom, p1, p2, cote, a, 0.0, bool(el.get("retours", False)), tr)
    if sd == "pleine":
        return lignes_pleine_penetration(nom, p1, p2, _epaisseur(el), cote=cote)
    if sd == "bout":
        return [cordon_bout_a_bout(nom, p1, p2, a, cote=cote, retours=True)]
    t = _epaisseur(el)
    return [cordon_bout_a_bout(nom, p1, p2, t, cote=cote, retours=True, pleine=True, t_piece=t)]


# ------------------------------------------------------------------ les cordons longs (§4.11)
Run = List[Tuple[Dict, Dict, int]]


TOL_DROITE = 0.02              # le sinus de l'angle sous lequel deux segments bout à bout sont une seule ligne (1,1° : des
                               # coordonnées saisies au dixième de mm)


def _prolonge(m: Dict, n: Dict) -> bool:
    """Deux segments bout à bout sur la MÊME droite, l'un après l'autre (pas l'un sur l'autre)."""
    for p, q in ((TR.debut(m), TR.fin(m)), (TR.fin(m), TR.debut(m))):
        for r, s in ((TR.debut(n), TR.fin(n)), (TR.fin(n), TR.debut(n))):
            if proche(p, r):
                u = (float(q[0]) - float(p[0]), float(q[1]) - float(p[1]))
                v = (float(s[0]) - float(r[0]), float(s[1]) - float(r[1]))
                if u[0] * v[0] + u[1] * v[1] < 0.0 and abs(u[0] * v[1] - u[1] * v[0]) <= TOL_DROITE * math.hypot(*u) * math.hypot(*v):
                    return True
    return False


def _en_travers(m: Dict, eff: Optional[Efforts]) -> bool:
    """Le cordon frontal ``m`` d'un recouvrement est-il en travers de l'effort ? Sans effort du plan le long de lui, ni torsion :
    chargé dans sa longueur, il en est un cordon latéral (§4.11(3) : L_j se mesure dans le sens de l'effort)."""
    if eff is None or m["type"] == "arc":
        return True
    p, q = TR.debut(m), TR.fin(m)
    F, L = math.hypot(eff.Vx, eff.Vy), TR.longueur(m) or 1.0
    return abs(eff.Mz) <= 1e-9 and abs(eff.Vx * (float(q[0]) - float(p[0])) + eff.Vy * (float(q[1]) - float(p[1]))) <= 1e-9 * L * max(F, 1.0)


def longueurs_recouvrement(runs: List[Run], eff: Optional[Efforts] = None) -> List[Tuple[List[Dict], float]]:
    """[(éléments, L)] : les LONGUEURS que regarde le §4.11 (EN 1993-1-8) dans des cordons libres — celle de chaque élément
    soudé en cordon d'angle ou à pénétration partielle, avec les éléments qui le PROLONGENT en ligne droite (une arête saisie
    en deux morceaux reste une arête). Jamais la passe : un C 500/300/500 soudé d'un trait recouvre 500 mm, pas 1 300
    (audit du 23/12/2026, SOUD-16). N'en sont pas : un contour fermé qui porte un arc (un tube, un profilé) ; un cordon
    frontal d'un recouvrement C1 (``frontal``, « Personnaliser ») tant que les efforts ``eff`` sont en travers de lui (``_en_travers``)."""
    out: List[Tuple[List[Dict], float]] = []
    droits: List[Tuple[Dict, Dict]] = []
    for run in runs:
        ms = [m for _, m, _ in run]
        tour = len(ms) == 1 and ms[0]["type"] == "arc" and TR.est_tour(math.degrees(ms[0]["dt"]))
        if tour or (len(ms) > 1 and proche(TR.fin(ms[-1]), TR.debut(ms[0])) and any(m["type"] == "arc" for m in ms)):
            continue
        for el, m, _ in run:
            if soudure_de(el) not in ("angle", "partielle") or (el.get("frontal") and _en_travers(m, eff)):
                continue
            if m["type"] == "arc":
                out.append(([el], TR.longueur(m)))
            else:
                droits.append((el, m))
    while droits:
        groupe = [droits.pop(0)]
        k = 0
        while k < len(droits):
            if any(_prolonge(m, droits[k][1]) for _, m in groupe):
                groupe.append(droits.pop(k))
                k = 0
            else:
                k += 1
        out.append(([el for el, _ in groupe], sum(TR.longueur(m) for _, m in groupe)))
    return out


def cordons_longs(longueurs: List[Tuple[List[Dict], float]]) -> List[Dict]:
    """Les longueurs de plus de 150·a (a : la gorge du cordon — la plus petite de ses éléments) : dans un assemblage par
    recouvrement, la résistance de ce cordon est réduite par βLw,1 = 1,2 − 0,2·L_j/(150·a) (EN 1993-1-8 §4.11) — que des
    cordons libres ne savent pas appliquer seuls (la nature du joint n'est pas dans le dessin). [{nom, L (mm), a, beta}]."""
    out = []
    for els, L in longueurs:
        a = min(float(el["a"]) for el in els)
        if L > 150.0 * a + 1e-9:
            out.append({"nom": " + ".join(el["nom"] for el in els), "L": L, "a": a, "beta": beta_Lw(L, a)})
    return out


def soude(p: Dict) -> Tuple[float, List[float]]:
    """(la longueur soudée de ``longueurs_recouvrement``, les longueurs de plus de 150·a) des cordons libres ``p`` : ce que
    l'écran compare avant et après un geste. (0, []) pour des cordons que le moteur refuse."""
    try:
        ls = longueurs_recouvrement(passes([el for el in elements_c8(p) if est_actif(el)]))
        return sum(L for _, L in ls), sorted(round(d["L"], 6) for d in cordons_longs(ls))
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        return 0.0, []


def reduire(cs: List, elements: List[Dict], longueurs: List[Tuple[List[Dict], float]]) -> Dict:
    """Le recouvrement déclaré : chaque cordon porte SA réduction βLw,1 = 1,2 − 0,2·L_j/(150·a) (§4.11(3)) — L_j la longueur
    du recouvrement (la plus grande des ``longueurs``, relues à ce calcul), a la gorge de ce cordon. Rend {L_j, a (la plus
    petite gorge), gorges [(a, βLw)]} pour le résultat, {} sans aucune longueur. Avant (SOUD-05, SOUD-16), un seul βLw pour
    le groupe, celui du plus long cordon AU MOMENT de la réponse : deux parallèles de 1 000 mm, a 5, portées à 3 000 mm,
    V_x 1 200 kN : 20,7 % au lieu de 48,3 %. Un cordon qui ne compte pas (§4.5.1(2)) n'a pas de réduction : avant la relecture du
    24/12/2026, un bout de 25 mm, a 3, faisait refuser un recouvrement de 2 700 mm (« L_j ≥ 900·a »)."""
    if not longueurs:
        return {}
    L_j = max(L for _, L in longueurs)
    gorges = {}
    for c in cs:
        el = elements[c.element]
        c.beta_Lw = 1.0
        if soudure_de(el) in ("angle", "partielle") and c.utile and not c.pleine:
            a = float(el["a"])
            c.beta_Lw = gorges[a] = beta_Lw(L_j, a)
    return {"L_j": L_j, "a": min(gorges), "gorges": sorted(gorges.items(), reverse=True)} if gorges else {}


# ------------------------------------------------------------------ la pose (un tube, un profilé posé dans l'espace)
def efforts_chantier(p: Dict, e: Dict):
    """(04/12/2026, l'écran « phrase » : le montant posé) les efforts saisis dans les axes GLOBAUX du chantier — F_X, F_Y,
    F_Z (kN), M_X, M_Y, M_Z (kN·m), FIXES — projetés sur la base (u, v, n) du joint de la POSE (``pose``, ``inclinaison``,
    ``base`` : la règle de C6, ``configurations.base_joint``, une seule source) ; le point R (x_R, y_R, z_R) est dans le
    repère du joint (z_R le long de l'axe : la hauteur réelle de la charge). Rend (Efforts, le repère du joint)."""
    from .configurations import LIBELLES_POSES, base_joint      # (configurations importe ce fichier : à l'appel)
    base = base_joint(p)
    u, v, n = (tuple(base[k]) for k in ("u", "v", "n"))
    F = (_kn(e.get("FX", 0)), _kn(e.get("FY", 0)), _kn(e.get("FZ", 0)))
    M = (_knm(e.get("MX", 0)), _knm(e.get("MY", 0)), _knm(e.get("MZ", 0)))

    def scal(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    ref = (float(p.get("xR", 0) or 0.0), float(p.get("yR", 0) or 0.0), float(p.get("zR", 0) or 0.0))
    au_centre = (p.get("efforts_en", "R") or "R") == "G"
    eff = Efforts(Vx=scal(F, u), Vy=scal(F, v), N=scal(F, n), Mx=scal(M, u), My=scal(M, v), Mz=scal(M, n),
                  reference=ref, au_centre=au_centre)
    return eff, dict(base, repere="chantier", libelle_pose=LIBELLES_POSES.get(base["pose"], base["pose"]), point=list(ref),
                     efforts_en="G" if au_centre else "R", F_global=[F[0], F[1], F[2]], M_global=[M[0], M[1], M[2]])


def efforts_joint(p: Dict, e: Dict) -> Tuple[Efforts, Optional[Dict]]:
    """(le torseur saisi, au point R ou en G ; le repère du joint d'un montant posé, sinon None) — la charge des cordons
    libres, qui ne dépend pas de leurs tracés."""
    if (p.get("repere") or "") == "chantier":
        return efforts_chantier(p, e)
    return Efforts(N=_kn(e.get("N", 0)), Vx=_kn(e.get("Vx", 0)), Vy=_kn(e.get("Vy", 0)), Mx=_knm(e.get("Mx", 0)),
                   My=_knm(e.get("My", 0)), Mz=_knm(e.get("Mz", 0)),
                   reference=(float(p.get("xR", 0)), float(p.get("yR", 0)), float(p.get("zR", 0))),
                   au_centre=(p.get("efforts_en", "R") or "R") == "G"), None


# ------------------------------------------------------------------ la configuration C8
def _aux_bouts(el: Dict, actifs: List[Dict]) -> bool:
    """La PIÈCE de l'élément ``el`` (son étiquette ``piece``) est-elle soudée à chacun de ses bouts par un AUTRE de ses cordons,
    continu ou en deux tronçons au moins (EN 1993-1-8 §4.3.2.2(4)) ? C'est la semelle d'un C5 soudée des deux faces : en dedans,
    un tronçon par demi-semelle. Avant (24/12/2026), « Personnaliser » la rendait « Non conforme » : « à vérifier » au gabarit."""
    return bool(el.get("piece")) and any(x is not el and x.get("piece") == el["piece"] and _tr(x)["n"] != 1 for x in actifs)


def c8(p: Dict, e: Dict) -> Dict:
    from .prereglages import controler                         # (prereglages importe ce fichier : à l'appel)
    controler(p.get("prereglage"))
    cs: List = []
    disc = []
    notes: List[str] = []
    elements = elements_c8(p)
    for i, el in enumerate(elements):
        el["_index"] = i                                     # l'élément d'origine de chaque cordon (``Cordon.element``)
    # décocher garde les données (``actif``) ; ce qui traverse la pièce vaut la pièce (``penetrations``)
    actifs = penetrations([el for el in elements if est_actif(el)], p, notes)
    reglages = p.get("passes") or {}
    runs = passes(actifs)
    # une passe étiquetée faite de morceaux qui ne se touchent pas (un élément décoché, un trou) : chaque morceau est une
    # passe à lui seul — dit, jamais en silence
    for lab in dict.fromkeys(str(r[0][0].get("passe") or "") for r in runs):
        n = sum(1 for r in runs if str(r[0][0].get("passe") or "") == lab)
        if lab and n > 1:
            notes.append(f"passe « {lab} » : {n} morceaux non contigus, soudés chacun d'un trait (§4.5.1)")
    for run in runs:
        lab = str(run[0][0].get("passe") or "")
        if len(run) > 1 or (lab and lab in reglages):
            reg = reglages.get(lab) or {}
            if len(run) > 1 and _tr(reg)["n"] < 1 and all(soudure_de(el) == "angle" for el, _, _ in run):
                cs += _passe_continue(lab, run, notes)
            else:
                cs += _passe_uniforme(lab, run, reg, notes, disc)
            continue
        el, m, cote = run[0]
        tr = _tr(el)
        nouveaux = cordons_element(el, m, cote)
        for c in nouveaux:
            c.element = el["_index"]
            c.dessous = bool(el.get("dessous"))
        cs += nouveaux
        if tr["n"] >= 1:
            ferme = m["type"] == "arc" and TR.est_tour(math.degrees(m["dt"]))
            L = TR.longueur(m)
            disc.append({"nom": el["nom"], "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, ferme, tr["n"], tr["l"]),
                         "ferme": ferme, "L": L, "bouts": _aux_bouts(el, actifs)})
    eff, repere = efforts_joint(p, e)
    longueurs = longueurs_recouvrement(runs, eff)
    joint = reduire(cs, elements, longueurs) if p.get("recouvrement") else {}
    for el in elements:
        del el["_index"]
    pieces = {"vue": "plan", "elements": elements}
    if repere is not None:
        pieces["repere"] = repere
    if p.get("gabarit"):
        pieces["gabarit"] = p["gabarit"]
    pieces["longs"] = cordons_longs(longueurs)
    pieces.update(joint)
    blw = min((b for _, b in joint.get("gorges", [])), default=1.0)        # (le plus petit : chaque cordon porte le sien)
    return {"cordons": cs, "efforts": eff, "beta_Lw": blw, "pieces": pieces, "discontinu": disc, "notes": notes}
