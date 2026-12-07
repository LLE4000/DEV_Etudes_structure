# -*- coding: utf-8 -*-
"""Les DOUBLONS des cordons libres (constat 1 du cahier, 04/12/2026).

Avant, deux copies du même cordon s'additionnaient sans contrôle : segment (0 ; −100) → (0 ; +100), a 5, V_y = −250 kN :
un cordon 126,61 % « non conforme », deux copies 63,31 % « conforme » (A_w, I et J doublés). Le moteur appliquait bien le
modèle élastique à la géométrie qu'on lui donnait : il manquait un CONTRÔLE GÉOMÉTRIQUE, que voici.

La détection travaille sur la géométrie VRAIE des éléments saisis (segments et arcs exacts, pas des cordes) et sur les
portions DÉPOSÉES (les tronçons d'un élément, ceux d'une passe entière), des éléments actifs seulement :
- deux segments se recouvrent s'ils sont sur la même droite (à ``TOL_POSITION`` près) et partagent une longueur
  > ``TOL_LONGUEUR``, quel que soit l'ordre de leurs points ;
- deux arcs se recouvrent s'ils sont sur le même cercle et que leurs intervalles d'angle se chevauchent — à travers
  0°/360°, dans les deux sens de parcours (un arc horaire est ramené à son intervalle trigonométrique) ;
- une JONCTION par une extrémité (une longueur commune nulle) n'est pas un doublon.

Le VERDICT d'un recouvrement dépend de l'IDENTITÉ PHYSIQUE des deux cordons :
- deux PIÈCES distinctes déclarées (``piece`` : deux étiquettes différentes) → admis ;
- deux FACES distinctes déclarées (``face``) → admis (les deux faces d'un bout à bout, la face 1 et la face 2) ;
- même côté de la même pièce → DOUBLON : verdict INTERROMPU (``controles`` : famille « donnees », état « depasse », statut
  « à corriger »), la portion commune (début, fin, longueur) et deux propositions CALCULÉES — « garder un seul » et
  « fusionner » (refusée, avec sa raison, si les gorges diffèrent) ;
- côtés OPPOSÉS au même endroit : un double cordon (les deux faces d'un plat mince) SEULEMENT si la ``paire`` est déclarée
  (la même étiquette sur les deux) ; sinon la QUESTION « deux faces d'un même plat ? », et le verdict reste interrompu.
Une copie (coller, dupliquer, importer) reprend les étiquettes de son modèle : elle est donc toujours vue comme un doublon.

Comme tout passe par ``etat.verifier``, la détection couvre la saisie, le collage, la duplication et l'import. Elle vient
APRÈS les refus de la géométrie (un rayon nul, un cordon de longueur nulle : ``configurations.construire``).
Bibliothèque standard seule. Unités : mm, degrés dans les textes.
"""
import copy
import math
from typing import Callable, Dict, List, Optional, Tuple

from . import libres as LB
from . import trace as TR

TOL_POSITION = 1e-3            # mm : deux tracés plus proches sont le MÊME tracé (une saisie au micron)
TOL_LONGUEUR = 1e-3            # mm : une longueur commune plus courte est un point — une jonction par un bout
DEUX_PI = 2.0 * math.pi
DOUBLON, QUESTION, ADMIS = "doublon", "question", "admis"


def _mm(x: float) -> str:
    """Une longueur d'un texte : deux décimales au plus, le point décimal (l'écran l'écrit à la française)."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _xy(p) -> Tuple[float, float]:
    return (float(p[0]), float(p[1]))


# ------------------------------------------------------------------ les portions déposées
def portions_deposees(elements: List[Dict], reglages: Optional[Dict] = None) -> List[Dict]:
    """Les portions DÉPOSÉES des éléments actifs : [{"element": i, "morceau": m, "cote": côté de m}] — un élément entier,
    ses tronçons, ou les tronçons d'une passe entière (``params["passes"]``, attribués à son premier élément). Les éléments
    sont ceux de ``libres.elements_c8`` (indices dans la liste saisie)."""
    reglages = reglages or {}
    els = [dict(el, _index=i) for i, el in enumerate(elements)]
    out: List[Dict] = []
    for run in LB.passes([el for el in els if LB.est_actif(el)]):
        lab = str(run[0][0].get("passe") or "")
        tr_passe = LB._tr(reglages.get(lab) or {}) if lab else {"n": 0}
        if tr_passe["n"] >= 1:                              # des tronçons répartis sur toute la passe
            ms = [m for _, m, _ in run]
            ferme = LB.proche(TR.fin(ms[-1]), TR.debut(ms[0]))
            L = sum(TR.longueur(m) for m in ms)
            s0 = TR.abscisse_pres(ms, True, LB.point_haut(ms)) if ferme else 0.0
            for d in TR.abscisses_troncons(L, ferme, tr_passe["n"], tr_passe["l"], s0):
                for m in TR.sous_chemin(ms, ferme, d, d + tr_passe["l"]):
                    # la portion à l'élément qui la porte (avant le 04/12/2026 : au premier de la passe — deux éléments d'une
                    # même passe qui se recouvrent n'étaient alors jamais comparés)
                    u = 0.5 * TR.longueur(m)
                    k = LB.element_porteur(run, TR.point_morceau(m, u), LB.tangente(m, u))
                    out.append({"element": k, "morceau": m, "cote": next(c for el, _, c in run if el["_index"] == k)})
            continue
        for el, m, cote in run:
            tr = LB._tr(el)
            if tr["n"] < 1:
                out.append({"element": el["_index"], "morceau": m, "cote": cote})
                continue
            ferme = m["type"] == "arc" and TR.est_tour(math.degrees(m["dt"]))
            L = TR.longueur(m)
            s0 = TR.abscisse_pres([m], True, (m["c"][0], m["c"][1] + m["r"])) if ferme else 0.0
            for d in TR.abscisses_troncons(L, ferme, tr["n"], tr["l"], s0):
                for sm in TR.sous_chemin([m], ferme, d, d + tr["l"]):
                    out.append({"element": el["_index"], "morceau": sm, "cote": cote})
    return out


# ------------------------------------------------------------------ recouvrements géométriques
def _droite(m: Dict) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
    """(origine, direction unitaire, longueur) d'un segment ; None s'il est de longueur nulle."""
    p, q = _xy(m["p1"]), _xy(m["p2"])
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    if L <= TOL_LONGUEUR:
        return None
    return p, ((q[0] - p[0]) / L, (q[1] - p[1]) / L), L


def recouvrement_segments(m1: Dict, m2: Dict) -> Optional[Dict]:
    """La portion commune de deux segments sur la même droite : {"debut", "fin", "longueur", "t": (lo, hi) le long de m1,
    "t2": l'intervalle de m2 le long de m1} ; None s'ils ne sont pas sur la même droite ou ne se touchent qu'en un point."""
    a, b = _droite(m1), _droite(m2)
    if a is None or b is None:
        return None
    p, d, L1 = a
    r, s = _xy(m2["p1"]), _xy(m2["p2"])
    if any(abs(d[0] * (x[1] - p[1]) - d[1] * (x[0] - p[0])) > TOL_POSITION for x in (r, s)):
        return None
    t1 = (r[0] - p[0]) * d[0] + (r[1] - p[1]) * d[1]
    t2 = (s[0] - p[0]) * d[0] + (s[1] - p[1]) * d[1]
    lo, hi = max(0.0, min(t1, t2)), min(L1, max(t1, t2))
    if hi - lo <= TOL_LONGUEUR:
        return None
    return {"type": "segment", "debut": [p[0] + lo * d[0], p[1] + lo * d[1]], "fin": [p[0] + hi * d[0], p[1] + hi * d[1]],
            "longueur": hi - lo, "t": (lo, hi), "t2": (min(t1, t2), max(t1, t2))}


def _intervalles(m: Dict) -> List[Tuple[float, float]]:
    """L'arc comme intervalle(s) d'angle TRIGONOMÉTRIQUE(S) dans [0 ; 2π[ (un arc horaire est parcouru à l'envers ; un
    intervalle qui franchit 0° est coupé en deux)."""
    L = abs(m["dt"])
    if L >= DEUX_PI - 1e-12:
        return [(0.0, DEUX_PI)]
    lo = (m["t0"] if m["dt"] >= 0 else m["t0"] + m["dt"]) % DEUX_PI
    hi = lo + L
    return [(lo, hi)] if hi <= DEUX_PI else [(lo, DEUX_PI), (0.0, hi - DEUX_PI)]


def meme_cercle(m1: Dict, m2: Dict) -> bool:
    return (math.hypot(m1["c"][0] - m2["c"][0], m1["c"][1] - m2["c"][1]) <= TOL_POSITION
            and abs(m1["r"] - m2["r"]) <= TOL_POSITION)


def recouvrement_arcs(m1: Dict, m2: Dict) -> List[Dict]:
    """Les portions communes de deux arcs du même cercle (une ou deux : deux grands arcs peuvent se chevaucher aux deux
    bouts), chacune {"debut", "fin", "longueur", "arc": {xc, yc, r, ang1, balayage (degrés, trigonométrique)}}."""
    if not meme_cercle(m1, m2):
        return []
    r = m1["r"]
    brut = []
    for a0, a1 in _intervalles(m1):
        for b0, b1 in _intervalles(m2):
            lo, hi = max(a0, b0), min(a1, b1)
            if (hi - lo) * r > TOL_LONGUEUR:
                brut.append([lo, hi])
    brut.sort()
    # une portion qui finit à 2π et une qui commence à 0 sont UNE portion (à travers 0°/360°)
    if len(brut) >= 2 and abs(brut[-1][1] - DEUX_PI) <= 1e-12 and brut[0][0] <= 1e-12 and (brut[-1][1] - brut[-1][0]) + (brut[0][1] - brut[0][0]) < DEUX_PI - 1e-12:
        dernier = brut.pop()
        brut[0] = [dernier[0], brut[0][1] + DEUX_PI]
    cx, cy = m1["c"]
    out = []
    for lo, hi in brut:
        out.append({"type": "arc", "debut": [cx + r * math.cos(lo), cy + r * math.sin(lo)], "fin": [cx + r * math.cos(hi), cy + r * math.sin(hi)],
                    "longueur": (hi - lo) * r,
                    "arc": {"xc": cx, "yc": cy, "r": r, "ang1": math.degrees(lo) % 360.0, "balayage": math.degrees(hi - lo)}})
    return out


def _cote_physique(m: Dict, cote: int):
    """Le côté de la pièce rapportée, comparable entre deux morceaux : pour un segment, la normale u_A hors de la pièce
    (−côté × la normale à gauche du parcours, ``cordon.cordon_angle``) ; pour un arc, ŝ = côté × signe du balayage
    (``arc.CordonArc.s_chapeau`` : +1 quand la pièce est à l'intérieur du cercle)."""
    if m["type"] == "arc":
        return float(cote) * (1.0 if m["dt"] >= 0 else -1.0)
    p, q = _xy(m["p1"]), _xy(m["p2"])
    L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1.0
    ex, ey = (q[0] - p[0]) / L, (q[1] - p[1]) / L
    return (cote * ey, -cote * ex)                          # −côté·(−e_y ; e_x)


def _meme_cote(m1: Dict, c1: int, m2: Dict, c2: int) -> bool:
    u, v = _cote_physique(m1, c1), _cote_physique(m2, c2)
    if m1["type"] == "arc":
        return u == v
    return u[0] * v[0] + u[1] * v[1] > 0.0


# ------------------------------------------------------------------ le verdict
def _etiquette(el: Dict, cle: str) -> str:
    return str(el.get(cle) or "").strip()


def verdict(ei: Dict, ej: Dict, meme_cote: bool) -> Tuple[str, str]:
    """(nature, raison) d'un recouvrement de deux éléments : « admis », « doublon » ou « question » (en-tête du fichier)."""
    pi_, pj = _etiquette(ei, "piece"), _etiquette(ej, "piece")
    if pi_ and pj and pi_ != pj:
        return ADMIS, f"deux pièces distinctes déclarées (« {pi_} », « {pj} »)"
    fi, fj = _etiquette(ei, "face"), _etiquette(ej, "face")
    if fi and fj and fi != fj:
        return ADMIS, f"deux faces distinctes déclarées (« {fi} », « {fj} »)"
    if meme_cote:
        return DOUBLON, "même face de la même pièce"
    ai, aj = _etiquette(ei, "paire"), _etiquette(ej, "paire")
    if ai and ai == aj:
        return ADMIS, f"deux faces d'un même plat, déclarées (paire « {ai} »)"
    return QUESTION, "côtés opposés au même endroit : deux faces d'un même plat ?"


def detecter(elements: List[Dict], reglages: Optional[Dict] = None) -> List[Dict]:
    """Les recouvrements des éléments actifs, deux à deux (indices dans la liste saisie, i < j) : [{"elements": [i, j],
    "noms", "nature", "raison", "type", "portions": [...], "longueur", "debut", "fin"}] — les recouvrements ADMIS compris
    (« admis »), pour que l'écran puisse les montrer sans interrompre le verdict."""
    els = LB.elements_c8({"elements": elements})            # les noms et les défauts complétés (idempotent)
    ps = portions_deposees(els, reglages)
    paires: Dict[Tuple[int, int], Dict] = {}
    for k1 in range(len(ps)):
        for k2 in range(k1 + 1, len(ps)):
            a, b = ps[k1], ps[k2]
            if a["element"] == b["element"]:
                continue
            m1, m2 = a["morceau"], b["morceau"]
            if m1["type"] != m2["type"]:
                continue                                    # un segment et un arc ne partagent jamais une longueur
            if m1["type"] == "segment":
                r = recouvrement_segments(m1, m2)
                communs = [r] if r else []
            else:
                communs = recouvrement_arcs(m1, m2)
            if not communs:
                continue
            i, j = sorted((a["element"], b["element"]))
            if (i, j) not in paires:
                ei, ej = els[i], els[j]
                nature, raison = verdict(ei, ej, _meme_cote(m1, a["cote"], m2, b["cote"]))
                paires[(i, j)] = {"elements": [i, j], "noms": [ei["nom"], ej["nom"]], "nature": nature, "raison": raison,
                                  "type": m1["type"], "portions": []}
            paires[(i, j)]["portions"] += communs
    out = []
    for (i, j), d in sorted(paires.items()):
        d["longueur"] = sum(p["longueur"] for p in d["portions"])
        d["debut"], d["fin"] = d["portions"][0]["debut"], d["portions"][-1]["fin"]
        out.append(d)
    return out


def texte(d: Dict) -> str:
    """Le texte du contrôle (famille « donnees ») d'un recouvrement qui interrompt le verdict."""
    ni, nj = d["noms"]
    if d["nature"] == DOUBLON:
        return (f"Deux cordons sur la même face : {_mm(d['longueur'])} mm en commun ({ni} et {nj}) — compter une seule fois : "
                "garder un seul cordon, ou les fusionner")
    return (f"{ni} et {nj} au même endroit, côtés opposés ({_mm(d['longueur'])} mm en commun) : deux faces d'un même plat ? "
            "Le déclarer (paire), ou corriger")


# ------------------------------------------------------------------ les propositions
def _sans(elements: List[Dict], j: int) -> List[Dict]:
    return [copy.deepcopy(el) for k, el in enumerate(elements) if k != j]


def raison_fusion(ei: Dict, ej: Dict) -> Optional[str]:
    """Pourquoi deux éléments recouvrants ne se fusionnent pas (None : ils se fusionnent)."""
    if abs(float(ei["a"]) - float(ej["a"])) > 1e-9:
        return f"gorges différentes : a = {_mm(float(ei['a']))} et {_mm(float(ej['a']))} mm — garder la bonne, ou corriger"
    if LB._tr(ei)["n"] >= 1 or LB._tr(ej)["n"] >= 1:
        return "soudure par tronçons : fusionner à la main"
    if (LB.soudure_de(ei), ei.get("t")) != (LB.soudure_de(ej), ej.get("t")):
        return "types de soudure différents"
    if _etiquette(ei, "passe") or _etiquette(ej, "passe"):
        return "cordon d'une passe : fusionner à la main"
    if bool(ei.get("retours")) != bool(ej.get("retours")):
        return "retours d'angle différents"
    return None


def element_fusionne(ei: Dict, ej: Dict) -> Dict:
    """L'élément qui couvre les deux (la RÉUNION des deux tracés), dans le sens et du côté de ``ei`` : un segment de la
    réunion des deux intervalles sur la droite ; un arc de la réunion des deux intervalles d'angle (le cercle entier si
    elle en fait le tour)."""
    out = copy.deepcopy(ei)
    mi, mj = LB.morceau_element(ei), LB.morceau_element(ej)
    if mi["type"] == "segment":
        p, d, L1 = _droite(mi)
        r, s = _xy(mj["p1"]), _xy(mj["p2"])
        ts = [0.0, L1, (r[0] - p[0]) * d[0] + (r[1] - p[1]) * d[1], (s[0] - p[0]) * d[0] + (s[1] - p[1]) * d[1]]
        lo, hi = min(ts), max(ts)
        out.update({"x1": p[0] + lo * d[0], "y1": p[1] + lo * d[1], "x2": p[0] + hi * d[0], "y2": p[1] + hi * d[1]})
        return out
    (a0, la), (b0, lb) = [(((m["t0"] if m["dt"] >= 0 else m["t0"] + m["dt"]) % DEUX_PI), abs(m["dt"])) for m in (mi, mj)]
    if (b0 - a0) % DEUX_PI <= la + 1e-12:                   # l'arc j commence dans l'arc i
        debut, longueur = a0, max(la, (b0 - a0) % DEUX_PI + lb)
    else:
        debut, longueur = b0, max(lb, (a0 - b0) % DEUX_PI + la)
    longueur = min(longueur, DEUX_PI)
    deg = math.degrees(longueur)
    if mi["dt"] >= 0:
        ang1, bal = math.degrees(debut), deg
    else:                                                   # le sens de ``ei`` : horaire, depuis la fin de la réunion
        ang1, bal = math.degrees(debut + longueur), -deg
    out.pop("longueur", None)
    out.update({"ang1": ang1, "ang2": ang1 + abs(bal), "balayage": bal})
    return out


def propositions(cas: Dict, d: Dict, verifier: Callable[[Dict], Dict]) -> None:
    """Les propositions CALCULÉES d'un recouvrement ``d`` du cas ``cas`` (sans le modifier), écrites dans ``d`` :
    - « garder_un » : le cas sans le second élément ({"retire": j, "statut", "taux"}) ;
    - « fusion » : {"possible", "raison", "element", "statut", "taux"} — la réunion des deux (doublon seulement) ;
    - « deux_faces » (une question) : les deux éléments déclarés en paire ({"statut", "taux"}).
    ``verifier`` : ``etat.verifier`` sans propositions (un recouvrement restant donne « a_corriger », sans taux)."""
    els = cas["params"]["elements"]
    norm = LB.elements_c8(cas["params"])                    # les noms et les défauts complétés
    i, j = d["elements"]

    def jouer(nouveaux: List[Dict]) -> Dict:
        c = copy.deepcopy(cas)
        c["params"]["elements"] = nouveaux
        r = verifier(c)
        return {"statut": r["statut"], "taux": r["taux_max"]}
    d["garder_un"] = dict(jouer(_sans(els, j)), retire=j, garde=i)
    if d["nature"] == DOUBLON:
        raison = raison_fusion(norm[i], norm[j])
        if raison is None:
            el = element_fusionne(norm[i], norm[j])
            nouveaux = [copy.deepcopy(e) for e in els]
            nouveaux[i] = el
            del nouveaux[j]
            d["fusion"] = dict(jouer(nouveaux), possible=True, raison=None, element=el)
        else:
            d["fusion"] = {"possible": False, "raison": raison, "element": None, "statut": None, "taux": None}
    else:
        lab = f"{d['noms'][0]} / {d['noms'][1]}"
        nouveaux = [copy.deepcopy(e) for e in els]
        nouveaux[i]["paire"] = nouveaux[j]["paire"] = lab
        d["deux_faces"] = dict(jouer(nouveaux), paire=lab)
