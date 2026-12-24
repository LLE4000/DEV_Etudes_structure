# -*- coding: utf-8 -*-
"""La MÉCANIQUE exposée d'un cas (cahier § 4, 04/12/2026) : ce que le nouvel écran et la note dessinent et justifient, tiré
du calcul que ``etat.verifier`` a fait — sans second calcul de résistance.

- le TRANSPORT, une seule fois : R, G, F, M_R, R − G, (R − G) × F et M_G = M_R + (R − G) × F (``torseur``) ; la LIGNE DE
  CHARGE (le bras perpendiculaire de G à la ligne d'action d'une force dans le plan, son pied) ; le HORS-PLAN
  (s = F_z/A + b·X + c·Y : l'axe neutre, le côté tendu) ;
- le FLUX q (N/mm) en un point : q direct = a·F/A, q moment = a·[(b·X + c·Y)·e_z + (M_z,G/J)·e_z × (X ; Y)], et leur somme ;
- des STATIONS par cordon pour les flèches (les bouts efficaces et le milieu d'un segment ; cinq angles d'un arc) ;
- les points CRITIQUES : TOUS les points ex æquo du plus grand taux (avant, le premier maximum strict, qui dépendait de
  l'ordre de saisie), chacun avec la décomposition de son flux ;
- les BILANS : ∫q ds = F et ∫(P − G) × q ds = M_G sur les seules longueurs efficaces, en formes FERMÉES (un segment : q
  affine, la règle du milieu et Simpson sont exactes ; un arc : les intégrales de cos, sin, cos², sin², sin·cos), résidus
  normalisés séparément (force / échelle des forces, moment / échelle des moments ; un couple pur a une échelle de forces
  M/ρ, ρ le rayon de giration du groupe) ; les RÉSULTANTES intégrées F_x, F_y, F_z de chaque cordon et leur moment en G.

Le flux des flèches et des bilans est le flux PHYSIQUE (le modèle élastique) ; le flux VÉRIFIÉ en est le quotient par
βLw (un recouvrement long, §4.11 : ``points[].f_vec``) — les deux sont égaux pour βLw = 1, c'est-à-dire presque toujours.
Bibliothèque standard seule. Unités : N, mm, N·mm, N/mm, N/mm².
"""
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import libres as LB

Vec = Tuple[float, float, float]
TOL_EX_AEQUO = 1e-9            # deux taux à 10⁻⁹ près (relatif) sont ex æquo
TOL_POINT = 1e-6               # mm : deux points plus proches sont le même point (la couture d'une chaîne)
TOL_BILAN = 1e-9               # un résidu normalisé sous ce seuil : le bilan est fait


def _f(v) -> List[float]:
    return [float(x) for x in v]


def _croix(u: Sequence[float], v: Sequence[float]) -> Vec:
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _norme(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


class Champ:
    """Le champ de flux élastique du groupe pour UN cas d'efforts : q(P) = a·[F/A + (b·X + c·Y)·e_z + m·e_z × (X ; Y)],
    X = x − x_G, Y = y − y_G, m = M_z,G/J (``groupe.Groupe.forces``, sans βLw)."""

    def __init__(self, g, e):
        pr = g.proprietes()
        self.G = (float(pr["xG"]), float(pr["yG"]))
        self.A, self.J = float(pr["A_w"]), float(pr["J"])
        self.F = (float(e.Vx), float(e.Vy), float(e.N))
        self.MG = moment_G(self.G, e)
        self.b, self.c = (float(x) for x in g.flexion(e))
        self.m = self.MG[2] / self.J if self.J > 1e-9 else 0.0
        self.beta = float(g.beta_Lw)

    def direct(self, a: float) -> Vec:
        return (a * self.F[0] / self.A, a * self.F[1] / self.A, a * self.F[2] / self.A)

    def moment(self, a: float, x: float, y: float) -> Vec:
        X, Y = x - self.G[0], y - self.G[1]
        return (-a * self.m * Y, a * self.m * X, a * (self.b * X + self.c * Y))

    def q(self, a: float, x: float, y: float) -> Dict:
        d, m = self.direct(a), self.moment(a, x, y)
        t = (d[0] + m[0], d[1] + m[1], d[2] + m[2])
        return {"q_direct": list(d), "q_moment": list(m), "q": list(t), "q_n": _norme(t)}


def moment_G(G: Tuple[float, float], e) -> Vec:
    """M_G = M_R + (R − G) × F (N·mm) — les opérations de ``groupe.Groupe.moment_G``, en bibliothèque standard : les mêmes
    nombres, au bit près."""
    d = (float(e.reference[0]) - G[0], float(e.reference[1]) - G[1], float(e.reference[2]) - 0.0)
    F = (float(e.Vx), float(e.Vy), float(e.N))
    t = _croix(d, F)
    return (float(e.Mx) + t[0], float(e.My) + t[1], float(e.Mz) + t[2])


def points_segment(c) -> List[Tuple[float, float]]:
    """Les bouts EFFICACES et le milieu d'un segment (s = 0, ½, 1), en bibliothèque standard : P(s) = M + (s − ½)·l_eff·e_a
    (``cordon.Cordon.point``)."""
    (x1, y1), (x2, y2) = (float(c.p1[0]), float(c.p1[1])), (float(c.p2[0]), float(c.p2[1]))
    L = math.hypot(x2 - x1, y2 - y1)
    ex, ey = (x2 - x1) / L, (y2 - y1) / L
    mx, my, le = (x1 + x2) / 2.0, (y1 + y2) / 2.0, float(c.l_eff)
    return [(mx + (s - 0.5) * le * ex, my + (s - 0.5) * le * ey) for s in (0.0, 0.5, 1.0)]


# ------------------------------------------------------------------ intégrales exactes par cordon
def _i1(u: Vec, lo: float, hi: float) -> float:
    """∫ (u₀ + u_c·cos θ + u_s·sin θ) dθ sur [lo ; hi]."""
    return u[0] * (hi - lo) + u[1] * (math.sin(hi) - math.sin(lo)) - u[2] * (math.cos(hi) - math.cos(lo))


def _i2(u: Vec, v: Vec, lo: float, hi: float) -> float:
    """∫ u(θ)·v(θ) dθ sur [lo ; hi], u et v de degré 1 en cos θ, sin θ (cos² = θ/2 + sin 2θ/4, sin² = θ/2 − sin 2θ/4,
    sin·cos : sin²θ/2)."""
    D = hi - lo
    s1, c1 = math.sin(hi) - math.sin(lo), math.cos(hi) - math.cos(lo)
    s2 = math.sin(2.0 * hi) - math.sin(2.0 * lo)
    sc = (math.sin(hi) ** 2 - math.sin(lo) ** 2) / 2.0
    return (u[0] * v[0] * D + (u[0] * v[1] + u[1] * v[0]) * s1 - (u[0] * v[2] + u[2] * v[0]) * c1
            + u[1] * v[1] * (D / 2.0 + s2 / 4.0) + u[2] * v[2] * (D / 2.0 - s2 / 4.0) + (u[1] * v[2] + u[2] * v[1]) * sc)


def integrales(ch: Champ, c, pts: Optional[List[Tuple[float, float]]] = None) -> Tuple[Vec, Vec]:
    """(∫q ds ; ∫(P − G) × q ds) sur la longueur EFFICACE du cordon ``c`` (N ; N·mm), en formes fermées ; ``pts`` : les
    trois points d'un segment (``points_segment``), s'ils sont déjà calculés."""
    a = float(c.a)
    gx, gy = ch.G
    if getattr(c, "est_arc", False):
        t1, t2 = c.angles()
        lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
        r = float(c.r)
        dx, dy = float(c.centre[0]) - gx, float(c.centre[1]) - gy
        k, F, A, m, b, cc = a, ch.F, ch.A, ch.m, ch.b, ch.c
        fx = (k * (F[0] / A - m * dy), 0.0, -k * m * r)
        fy = (k * (F[1] / A + m * dx), k * m * r, 0.0)
        fz = (k * (F[2] / A + b * dx + cc * dy), k * b * r, k * cc * r)
        X, Y = (dx, r, 0.0), (dy, 0.0, r)
        Fi = (r * _i1(fx, lo, hi), r * _i1(fy, lo, hi), r * _i1(fz, lo, hi))
        Mi = (r * _i2(Y, fz, lo, hi), -r * _i2(X, fz, lo, hi), r * (_i2(X, fy, lo, hi) - _i2(Y, fx, lo, hi)))
        return Fi, Mi
    L = float(c.l_eff)
    pts = pts or points_segment(c)
    qs = [ch.q(a, x, y)["q"] for x, y in pts]
    Fi = (L * qs[1][0], L * qs[1][1], L * qs[1][2])          # q affine : la règle du milieu est exacte
    gs = [_croix((x - gx, y - gy, 0.0), q) for (x, y), q in zip(pts, qs)]
    Mi = tuple(L / 6.0 * (gs[0][i] + 4.0 * gs[1][i] + gs[2][i]) for i in range(3))   # quadratique : Simpson est exact
    return Fi, Mi


# ------------------------------------------------------------------ stations
def stations(ch: Champ, c, chaine: str, pts_segment: Optional[List[Tuple[float, float]]] = None) -> List[Dict]:
    """Les stations des flèches d'un cordon : un segment, ses deux bouts efficaces et son milieu ; un arc, cinq angles
    régulièrement répartis sur l'arc efficace (un cercle fermé : cinq angles sans répéter la couture)."""
    a = float(c.a)
    if getattr(c, "est_arc", False):
        ss = (0.0, 0.2, 0.4, 0.6, 0.8) if c.ferme_geom else (0.0, 0.25, 0.5, 0.75, 1.0)
        pts = [(s, c.xy(c.theta(s))) for s in ss]
    else:
        pts = list(zip((0.0, 0.5, 1.0), pts_segment or points_segment(c)))
    return [dict({"cordon": c.nom, "chaine": chaine, "element": int(getattr(c, "element", -1)), "s": s, "point": [x, y]},
                 **ch.q(a, x, y)) for s, (x, y) in pts]


def echelle(qmax: float) -> Optional[float]:
    """L'échelle commune des flèches (N/mm) : le plus petit 1, 2 ou 5 × 10ⁿ au moins égal au plus grand flux."""
    if not qmax > 0.0 or not math.isfinite(qmax):
        return None
    n = math.floor(math.log10(qmax))
    for k in (1.0, 2.0, 5.0, 10.0):
        v = k * 10.0 ** n
        if v >= qmax * (1.0 - 1e-12):
            return v
    return 10.0 ** (n + 1)


# ------------------------------------------------------------------ transport, ligne de charge, hors-plan
def transport(g, e) -> Dict:
    """Le torseur transporté UNE fois au centre des gorges (repère du joint ; N, N·mm) : R, G, F, M_R, R − G,
    (R − G) × F (``transport``) et M_G = M_R + (R − G) × F (celui du calcul, ``Groupe.moment_G``)."""
    pr = g.proprietes()
    G = [float(pr["xG"]), float(pr["yG"]), 0.0]
    R = [float(v) for v in e.reference]
    F = [float(e.Vx), float(e.Vy), float(e.N)]
    d = [R[0] - G[0], R[1] - G[1], R[2] - G[2]]
    return {"R": R, "G": G, "F": F, "M_R": [float(e.Mx), float(e.My), float(e.Mz)], "R_moins_G": d, "transport": list(_croix(d, F)),
            "M_G": list(moment_G((G[0], G[1]), e))}


def ligne_charge(t: Dict) -> Optional[Dict]:
    """La ligne d'action de la force DANS LE PLAN (F_x, F_y) passant par R : sa direction, le pied de la perpendiculaire
    issue de G et le BRAS signé (mm, > 0 : la force tourne dans le sens trigonométrique autour de G) — bras × |F| est la
    part du transport dans M_z,G. None sans force dans le plan."""
    Fx, Fy = t["F"][0], t["F"][1]
    n = math.hypot(Fx, Fy)
    if n <= 0.0:
        return None
    d = (Fx / n, Fy / n)
    R, G = t["R"], t["G"]
    k = (G[0] - R[0]) * d[0] + (G[1] - R[1]) * d[1]
    return {"point": [R[0], R[1]], "direction": [d[0], d[1]], "pied": [R[0] + k * d[0], R[1] + k * d[1]],
            "bras": t["transport"][2] / n, "force": n}


def hors_plan(ch: Champ, etendue: float) -> Optional[Dict]:
    """Le champ hors plan s = F_z/A + b·X + c·Y (N/mm², par mm de gorge) : l'axe neutre (s = 0, deux points sur
    l'étendue du groupe) et la direction où s croît (le côté TENDU, s > 0). None sans effort hors plan."""
    s0 = ch.F[2] / ch.A
    b, c = ch.b, ch.c
    if abs(s0) <= 0.0 and b == 0.0 and c == 0.0:
        return None
    n = math.hypot(b, c)
    out = {"s0": s0, "b": b, "c": c, "axe_neutre": None, "vers_traction": None}
    if n * max(etendue, 1.0) > 1e-9 * abs(s0):
        # (24/12/2026) un effort normal centré laisse, par l'arrondi, une flexion de 10⁻¹⁷ : elle n'a pas d'axe neutre (la note d'un tube
        # refusé en traçait un à 10¹⁷ mm, et le nommait dans sa légende)
        X0, Y0 = -s0 * b / n ** 2, -s0 * c / n ** 2                # le point de l'axe neutre le plus proche de G
        tx, ty = -c / n, b / n
        gx, gy = ch.G
        L = max(etendue, 1.0)
        out["axe_neutre"] = [[gx + X0 - L * tx, gy + Y0 - L * ty], [gx + X0 + L * tx, gy + Y0 + L * ty]]
        out["vers_traction"] = [b / n, c / n]
    return out


def noms_axes(pieces: Optional[Dict]) -> List[str]:
    """Les noms des axes du joint : x, y, z pour une pièce plane ; pour une pose (C6), chaque axe du joint qui coïncide avec
    un axe GLOBAL en prend le nom (X, Y, Z), les autres s'appellent u, v, n."""
    rep = (pieces or {}).get("repere")
    if not rep:
        return ["x", "y", "z"]
    out = []
    for cle, nom in (("u", "u"), ("v", "v"), ("n", "n")):
        v = rep.get(cle) or [0.0, 0.0, 0.0]
        glob = next((G for G, k in (("X", 0), ("Y", 1), ("Z", 2)) if abs(v[k] - 1.0) <= 1e-12), None)
        out.append(glob or nom)
    return out


# ------------------------------------------------------------------ l'ensemble
def exposer(g, e, out: Dict, cordons_out: List[Dict], en_G: bool = False) -> None:
    """Écrit dans ``out`` (le résultat de ``etat.verifier``) la mécanique exposée ; ``cordons_out`` : les lignes de
    ``out["cordons"]``, dans l'ordre de ``g.utiles`` (chacune reçoit ``F_integre``, ``M_G_integre``, ``q_max``) ;
    ``en_G`` : le torseur a été saisi déjà réduit en G (R = G, aucun transport)."""
    ch = Champ(g, e)
    t = transport(g, e)
    t["en_G"] = bool(en_G)
    out["torseur"] = t
    out["ligne_charge"] = ligne_charge(t)
    sts: List[Dict] = []
    Ft, Mt = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    etendue = 0.0
    bouts: List[Tuple[float, float]] = []                 # les bouts efficaces des cordons ouverts (un point libre ou une jonction)
    for c, row in zip(g.utiles, cordons_out):
        pts = None if getattr(c, "est_arc", False) else points_segment(c)
        Fi, Mi = integrales(ch, c, pts)
        st = stations(ch, c, row.get("chaine") or c.nom, pts)
        if pts:
            bouts += [pts[0], pts[2]]
        elif not c.ferme_geom:
            bouts += [c.xy(t_) for t_ in c.angles()]
        sts += st
        row["F_integre"], row["M_G_integre"] = list(Fi), list(Mi)
        row["q_max"] = max(s["q_n"] for s in st)
        for k in range(3):
            Ft[k] += Fi[k]
            Mt[k] += Mi[k]
        for s in st:
            etendue = max(etendue, math.hypot(s["point"][0] - ch.G[0], s["point"][1] - ch.G[1]))
    out["stations"] = soudures_entieres(sts, cordons_out)
    out["hors_plan"] = hors_plan(ch, etendue)
    # les bilans : résidus normalisés séparément (un couple pur : échelle des forces M/ρ)
    rho = math.sqrt(ch.J / ch.A) if ch.A > 0 and ch.J > 0 else max(etendue, 1.0)
    nF, nM = _norme(ch.F), _norme(ch.MG)
    eF, eM = nF + nM / rho, nM + nF * rho
    rF = _norme([Ft[k] - ch.F[k] for k in range(3)])
    rM = _norme([Mt[k] - ch.MG[k] for k in range(3)])
    resF = rF / eF if eF > 0 else rF
    resM = rM / eM if eM > 0 else rM
    out["bilans"] = {"F": list(ch.F), "M_G": list(ch.MG), "F_integre": Ft, "M_G_integre": Mt, "force": resF, "moment": resM,
                     "echelle_force": eF, "echelle_moment": eM, "ok": resF <= TOL_BILAN and resM <= TOL_BILAN, "beta_Lw": ch.beta}
    # les points critiques : TOUS les ex æquo du plus grand taux (méthode choisie), un par lieu
    pts_ = out.get("points") or []
    tmax = max((p["taux"] for p in pts_), default=None)
    crit: List[Dict] = []
    if tmax is not None and math.isfinite(tmax):
        a_de = {c.nom: c for c in g.utiles}
        for i, p in enumerate(pts_):
            if not p["taux"] >= tmax - TOL_EX_AEQUO * max(abs(tmax), 1e-300):
                continue
            x, y = float(p["point"][0]), float(p["point"][1])
            if any(abs(x - q["point"][0]) <= TOL_POINT and abs(y - q["point"][1]) <= TOL_POINT for q in crit):
                continue
            c = a_de.get(p["cordon"])
            libre = (p["s"] in (0.0, 1.0) and c is not None and not getattr(c, "ferme_geom", False)
                     and sum(1 for b in bouts if math.hypot(b[0] - x, b[1] - y) <= TOL_POINT) <= 1)
            chaine = next((r.get("chaine") for r in cordons_out if r["nom"] == p["cordon"]), p["cordon"])
            crit.append(dict({"id": i, "cordon": p["cordon"], "chaine": chaine, "s": p["s"], "position": p["position"],
                              "nom": f"{chaine}, {p['position']}" + (", bout libre" if libre else ""), "bout_libre": libre,
                              "point": [x, y], "sigma_perp": p["sigma_perp"], "tau_perp": p["tau_perp"], "tau_par": p["tau_par"],
                              "taux": {"choisie": p["taux"], "directionnelle": p["taux_directionnelle"],
                                       "simplifiee": p["taux_simplifiee"], "bureau": p["taux_bureau"],
                                       "bureau_equiv": p["taux_bureau_equiv"]}, "beta_Lw": p["beta_Lw"], "f": p["f"],
                              "joint_long": p.get("joint_long")},
                             **ch.q(float(p["a"]), x, y)))
    out["critiques"] = crit
    # (07/12/2026, la note PDF : l'annexe « tous les points ») chaque point vérifié porte aussi la décomposition de son flux
    # physique — q direct, q moment, q, |q| —, la même que celle d'un point critique (``Champ.q``) : la note la lit, elle ne
    # la refait pas (R3)
    for p in pts_:
        p.update(ch.q(float(p["a"]), float(p["point"][0]), float(p["point"][1])))
    qmax = max([s["q_n"] for s in out["stations"]] + [c["q_n"] for c in crit] + [0.0])
    out["echelle_q"] = echelle(qmax)


# le nom d'une ligne de calcul d'une soudure à pénétration : « p (face) », « p (milieu) », « p (racine) » (une partielle sans
# renfort, ``cordon.lignes_bande``) ; « p (bord 1) », « p (milieu) », « p (bord 2) » (une pleine, ``lignes_pleine_penetration``)
_LIGNE = re.compile(r" \((face|milieu|racine|bord 1|bord 2)\)$")


def soudure_de_ligne(row: Dict) -> Optional[str]:
    """Le nom de la SOUDURE dont la ligne de calcul ``row`` est une des trois lignes (« p (face) » → « p ») ; None pour un
    cordon d'angle, qui est sa propre soudure."""
    if not (row.get("bande") or row.get("pleine")):
        return None
    m = _LIGNE.search(str(row.get("nom", "")))
    return str(row["nom"])[:m.start()] if m else None


def soudures_entieres(sts: List[Dict], cordons_out: List[Dict]) -> List[Dict]:
    """Les stations d'une soudure à PÉNÉTRATION (partielle sans renfort, pleine) : le flux de la soudure ENTIÈRE, la somme de
    ses trois lignes de calcul à la même station, posée au point de sa ligne de face (de son plan moyen pour une pleine) ; et
    le ``q_max`` de chacune de ses lignes devient celui de la soudure (celui de sa chaîne et de son élément le suivent).

    Point ouvert de la relecture du 04/12/2026 : le flux affiché était celui de la ligne la plus chargée — une partielle
    p 6 sur 200 mm sous V_y −50 kN montrait 132,96 N/mm pour 199,44 (× 1,5 : les poids de Simpson 1/6, 2/3, 1/6), et ses
    flèches trois traits de un tiers à deux tiers du flux. Les taux n'en dépendaient pas (chaque ligne est vérifiée avec sa
    gorge), seules les flèches et la « sollicitation » de la fiche. Un cordon d'angle est inchangé."""
    groupes: Dict[Tuple, List[Dict]] = {}
    for row in cordons_out:
        s = soudure_de_ligne(row)
        if s is not None:
            groupes.setdefault((row.get("chaine"), row.get("element", -1), s), []).append(row)
    if not groupes:
        return sts
    par_ligne: Dict[str, List[Dict]] = {}
    for st in sts:
        par_ligne.setdefault(st["cordon"], []).append(st)
    remplace: Dict[str, List[Dict]] = {}
    retirees = set()
    for rows in groupes.values():
        lignes = [par_ligne.get(r["nom"], []) for r in rows]
        n = min(len(x) for x in lignes)
        rep = (next((r for r in rows if r.get("ligne_bande") == "face"), None)
               or next((r for r in rows if str(r["nom"]).endswith("(milieu)")), None) or rows[0])
        base = par_ligne.get(rep["nom"], [])
        tot = []
        for k in range(n):
            q = [sum(x[k]["q"][i] for x in lignes) for i in range(3)]
            qd = [sum(x[k]["q_direct"][i] for x in lignes) for i in range(3)]
            qm = [sum(x[k]["q_moment"][i] for x in lignes) for i in range(3)]
            tot.append(dict(base[k], q=q, q_direct=qd, q_moment=qm, q_n=_norme(q)))
        qmax = max((s["q_n"] for s in tot), default=0.0)
        for r in rows:
            r["q_max"] = qmax
            retirees.add(r["nom"])
        remplace[rep["nom"]] = tot
    out: List[Dict] = []
    for nom, liste in par_ligne.items():
        if nom in remplace:
            out += remplace[nom]
        elif nom not in retirees:
            out += liste
    return out


def resultantes_chaines(chaines: List[Dict], cordons_out: List[Dict]) -> None:
    """Les résultantes intégrées de chaque CHAÎNE (le cordon tel que l'utilisateur le nomme) : la somme de celles de ses
    morceaux de calcul ; et son plus grand flux."""
    for ch in chaines:
        rows = [r for r in cordons_out if r.get("chaine") == ch["nom"] and "F_integre" in r]
        ch["F_integre"] = [sum(r["F_integre"][k] for r in rows) for k in range(3)]
        ch["M_G_integre"] = [sum(r["M_G_integre"][k] for r in rows) for k in range(3)]
        ch["q_max"] = max((r["q_max"] for r in rows), default=0.0)


def l_eff_soudure(rows: List[Dict]) -> float:
    """La longueur efficace d'une soudure faite de lignes de calcul (mm), chaque soudure comptée UNE fois — la règle des
    chaînes (``etat._chaines``) : une pénétration partielle sans renfort est la bande de trois lignes de Simpson (face,
    milieu, racine), comptée par sa ligne de face ; une pleine pénétration (trois lignes), par la longueur de sa chaîne.
    Avant (relecture du 04/12/2026), ``elements[].l_eff`` additionnait les trois lignes : 600 mm pour une soudure de 200."""
    tot, vues = 0.0, set()
    for r in rows:
        if r.get("pleine"):
            if r.get("chaine") in vues:
                continue
            vues.add(r.get("chaine"))
            tot += float(r.get("l_chaine") or r["l_eff"])
        elif not r.get("bande") or r.get("ligne_bande") == "face":
            tot += float(r["l_eff"])
    return tot


def resume_elements(elements: List[Dict], cordons_out: List[Dict]) -> List[Dict]:
    """(cordons libres) Une ligne par ÉLÉMENT saisi, actif ou non : sa géométrie déposée et, s'il est soudé, ce que ses
    cordons de calcul donnent (longueur efficace, taux, flux maximal, résultantes intégrées)."""
    out = []
    for i, el in enumerate(elements):
        # (24/12/2026) deux faces que leurs pénétrations traversent sont UNE pleine pénétration (``libres.penetrations``) : la
        # première la porte, sous leur nom à toutes deux ; la seconde en reprend la longueur efficace et le taux
        ent = el.get("entiere")
        porte = ent is None or ent["porteur"] == i
        rows = [r for r in cordons_out if r.get("element") == (i if ent is None else ent["porteur"])]
        actif = el.get("actif", True) is not False
        d = {"index": i, "nom": el.get("nom", ""), "type": el.get("type", "segment"), "actif": actif, "passe": el.get("passe") or "",
             "a": el.get("a"), "soudure": el.get("soudure") or "angle", "piece": el.get("piece") or "", "face": el.get("face") or "",
             "paire": el.get("paire") or "", "id": el.get("id") or "", "cordons": [r["nom"] for r in rows] if porte else []}
        if ent is not None:
            d.update({"soudure": "pleine", "a": ent["t"], "ensemble": ent["nom"]})
        if el.get("type") == "arc":
            try:
                bal = LB.balayage_element(el)
                r = float(el["r"])
                d.update({"balayage": bal, "l_depose": r * math.radians(abs(bal)),
                          "corde": 2.0 * r * math.sin(min(math.radians(abs(bal)), 2.0 * math.pi) / 2.0)})
            except (ValueError, KeyError, TypeError):
                pass
        else:
            try:
                d["l_depose"] = math.hypot(float(el["x2"]) - float(el["x1"]), float(el["y2"]) - float(el["y1"]))
            except (KeyError, TypeError, ValueError):
                pass
        if rows:
            d.update({"l_eff": l_eff_soudure(rows), "taux": max(r["taux"] for r in rows),
                      "q_max": max(r.get("q_max", 0.0) for r in rows)})
            if porte:
                d.update({"F_integre": [sum(r["F_integre"][k] for r in rows) for k in range(3)],
                          "M_G_integre": [sum(r["M_G_integre"][k] for r in rows) for k in range(3)]})
        out.append(d)
    return out
