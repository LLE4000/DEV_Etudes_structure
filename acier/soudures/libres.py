# -*- coding: utf-8 -*-
"""Les CORDONS LIBRES (C8) : des éléments saisis — segments et arcs — deviennent les cordons du calcul.

Un ÉLÉMENT (une ligne du tableau) : ``type`` « segment » (x1, y1, x2, y2) ou « arc » (xc, yc, r, ang1 → ang2 dans le sens
trigonométrique, ou ``balayage`` signé, ou ``longueur`` développée) ; ``a`` la gorge ; ``cote`` (+1 : la pièce rapportée à
GAUCHE du sens de parcours) ; ``retours`` ; ``troncons`` {n, l}. La version 2 de la note (04/12/2026) y ajoute :
- ``actif`` (faux : la ligne garde ses données mais n'est pas soudée — un bord candidat d'un préréglage) ;
- ``passe`` : une étiquette ; les éléments contigus qui la portent sont soudés d'un trait (§4.5.1) ;
- ``soudure`` : le type de soudure (``SOUDURES`` ; « angle » par défaut) — ce que « Personnaliser » reprend d'un
  gabarit à pénétration (C2, C3, C5, C6, C7) sans rien perdre ;
- ``t`` : l'épaisseur de la pièce d'une pleine pénétration ;
- l'IDENTITÉ physique (``doublons.py``) : ``piece`` (la pièce rapportée), ``face`` (sa face), ``paire`` (deux faces d'un
  même plat, déclarées) ; ``id`` : le bord d'un préréglage (``prereglages.py``).
Les réglages d'une passe entière (``params["passes"][étiquette]``) : ``troncons`` {n, l}, répartis sur toute la passe
(un tube carré soudé par tronçons, comme C6). Le joint long par recouvrement (``params["recouvrement"]`` = {L_j, a} :
βLw, §4.11), l'épaisseur la plus mince des pièces (``t_min`` : les limites de la fig. 4.1) et le gabarit d'origine
(``gabarit`` : ses pièces pour le dessin) viennent de « Personnaliser ».

Avant le 04/12/2026, ce code était dans ``configurations.py`` (qui le reprend tel quel). Unités : mm, degrés saisis.
"""
import math
from typing import Dict, List, Optional, Tuple

from . import trace as TR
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
CLES_V2 = ("actif", "passe", "piece", "face", "paire", "longueur", "balayage", "soudure", "t", "id", "retours", "portion", "arete")
TEXTES_V2 = ("passe", "piece", "face", "paire", "id")          # des étiquettes (du texte)


def _kn(v):
    return float(v) * 1e3


def _knm(v):
    return float(v) * 1e6


def _tr(p: Dict, cle: str = "troncons") -> Dict:
    """Le paramètre de tronçons normalisé : {"n": entier ≥ 0, "l": mm}."""
    t = p.get(cle) or {}
    return {"n": int(t.get("n", 0) or 0), "l": float(t.get("l", CONTINU["l"]) or CONTINU["l"])}


def _txt(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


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
            raise ValueError(f"{el['nom']} : rayon r = {r:g} mm — un arc a un rayon positif")
        try:
            dt = balayage_element(el)
        except ValueError as e:
            raise ValueError(f"{el['nom']} : {e}") from None
        return TR.morceau_arc((float(el["xc"]), float(el["yc"])), r, math.radians(float(el["ang1"])), math.radians(dt))
    return TR.segment((float(el["x1"]), float(el["y1"])), (float(el["x2"]), float(el["y2"])))


def proche(p, q) -> bool:
    return math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1])) <= TR.TOL_JONCTION


def point_haut(ms: List[Dict]) -> Tuple[float, float]:
    """Le point le plus haut d'un chemin, au milieu en x (l'origine des tronçons d'un chemin fermé : le premier y est
    centré) : le plus haut des bouts des morceaux et des sommets d'arc (θ = 90° dans l'arc : c_y + r)."""
    ys: List[float] = []
    for m in ms:
        ys += [float(TR.debut(m)[1]), float(TR.fin(m)[1])]
        if m["type"] == "arc":
            lo, hi = sorted((m["t0"], m["t0"] + m["dt"]))
            if 0.5 * math.pi + 2.0 * math.pi * math.ceil((lo - 0.5 * math.pi) / (2.0 * math.pi)) <= hi:
                ys.append(m["c"][1] + m["r"])
    return (0.0, max(ys))


# ------------------------------------------------------------------ passes
def passes(elements: List[Dict]) -> List[List[Tuple[Dict, Dict, int]]]:
    """Les PASSES des cordons libres, chacune une liste de (élément, morceau, côté) dans le sens du soudage. Un élément
    sans ``passe`` est sa propre passe (le défaut : chaque élément raccourci de a à ses deux bouts). Les éléments d'une
    même ``passe`` (une étiquette), dans l'ordre de la liste, se suivent bout à bout : un élément saisi à l'envers est
    retourné (sa pièce gardée du même côté) ; une interruption (un élément manquant ou désactivé) ouvre une passe neuve."""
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
        run: List[Tuple[Dict, Dict, int]] = []
        for x in (y for y in elements if str(y.get("passe") or "") == lab):
            m, cote = morceau_element(x), int(x.get("cote", 1))
            if not run:
                run.append((x, m, cote))
                continue
            bout = TR.fin(run[-1][1])
            if proche(TR.debut(m), bout):
                run.append((x, m, cote))
            elif proche(TR.fin(m), bout):
                run.append((x, TR.inverser(m), -cote))
            elif len(run) == 1 and proche(TR.debut(m), TR.debut(run[0][1])):
                e0, m0, c0 = run[0]
                run = [(e0, TR.inverser(m0), -c0), (x, m, cote)]
            elif len(run) == 1 and proche(TR.fin(m), TR.debut(run[0][1])):
                e0, m0, c0 = run[0]
                run = [(e0, TR.inverser(m0), -c0), (x, TR.inverser(m), -cote)]
            else:
                out.append(run)
                run = [(x, m, cote)]
        out.append(run)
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
                 + (f"passe fermée, longueur entière l = {_txt(L)} mm" if ferme else
                    f"raccourcie de a à ses deux bouts libres seulement : l = {_txt(L)} mm, l_eff = {_txt(s1 - s0)} mm"))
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
    if sd == "partielle":
        cs = lignes_bande(TR.chaine_ou_troncons(lab, ms, a, cote, ferme, tr, s_origine=s0, constructeur=cordon_bout_a_bout_T), a)
    else:
        cs = TR.chaine_ou_troncons(lab, ms, a, cote, ferme, tr, s_origine=s0)
    for c in cs:
        c.element = int(run[0][0].get("_index", -1))
    noms = " + ".join(el["nom"] for el, _, _ in run)
    notes.append(f"passe « {lab} » : {noms} soudés d'un trait (§4.5.1)"
                 + (f" par {tr['n']} tronçon{'s' if tr['n'] > 1 else ''} de {tr['l']:g} mm" if tr["n"] >= 1 else "")
                 + (" — passe fermée" if ferme else ""))
    if tr["n"] >= 1:
        disc.append({"nom": lab, "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, ferme, tr["n"], tr["l"]),
                     "ferme": ferme, "L": L})
    return cs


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
            raise ValueError(f"{nom} : pleine pénétration d'épaisseur t = {t:g} mm plus grande que le rayon r = {m['r']:g} mm")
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
        raise ValueError(f"{nom} : {SOUDURES[sd]} — pas de tronçons (une soudure discontinue est un cordon d'angle ou une "
                         "pénétration partielle)")
    if m["type"] == "arc":
        ferme = TR.est_tour(math.degrees(m["dt"]))
        s0 = TR.abscisse_pres([m], True, (m["c"][0], m["c"][1] + m["r"])) if ferme else 0.0
        if sd == "angle":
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


# ------------------------------------------------------------------ la configuration C8
def c8(p: Dict, e: Dict) -> Dict:
    cs: List = []
    disc = []
    notes: List[str] = []
    elements = elements_c8(p)
    for i, el in enumerate(elements):
        el["_index"] = i                                     # l'élément d'origine de chaque cordon (``Cordon.element``)
    actifs = [el for el in elements if est_actif(el)]       # décocher garde les données (``actif``)
    reglages = p.get("passes") or {}
    for run in passes(actifs):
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
        cs += nouveaux
        if tr["n"] >= 1:
            ferme = m["type"] == "arc" and TR.est_tour(math.degrees(m["dt"]))
            L = TR.longueur(m)
            disc.append({"nom": el["nom"], "n": tr["n"], "l": tr["l"], "espacement": TR.espacement_troncons(L, ferme, tr["n"], tr["l"]),
                         "ferme": ferme, "L": L})
    for el in elements:
        del el["_index"]
    t_min = p.get("t_min")
    pieces = {"vue": "plan", "elements": elements, "t_min": float(t_min) if isinstance(t_min, (int, float)) and t_min > 0 else None}
    if (p.get("repere") or "") == "chantier":
        eff, pieces["repere"] = efforts_chantier(p, e)
    else:
        eff = Efforts(N=_kn(e.get("N", 0)), Vx=_kn(e.get("Vx", 0)), Vy=_kn(e.get("Vy", 0)), Mx=_knm(e.get("Mx", 0)),
                      My=_knm(e.get("My", 0)), Mz=_knm(e.get("Mz", 0)),
                      reference=(float(p.get("xR", 0)), float(p.get("yR", 0)), float(p.get("zR", 0))),
                      au_centre=(p.get("efforts_en", "R") or "R") == "G")
    if p.get("gabarit"):
        pieces["gabarit"] = p["gabarit"]
    blw = 1.0
    rec = p.get("recouvrement")
    if rec:
        # (« Personnaliser » d'un recouvrement C1) le joint long : βLw,1 = 1,2 − 0,2·L_j/(150·a) (§4.11)
        L_j, a_j = float(rec["L_j"]), float(rec["a"])
        blw = beta_Lw(L_j, a_j)
        pieces.update({"L": L_j, "a": a_j})
    return {"cordons": cs, "efforts": eff, "beta_Lw": blw, "pieces": pieces, "discontinu": disc, "notes": notes}
