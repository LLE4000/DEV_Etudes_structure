# -*- coding: utf-8 -*-
"""Le groupe de cordons : propriétés des gorges traitées comme des lignes
d'aire a·dl, et répartition ÉLASTIQUE des six composantes d'effort.

Efforts au point de référence R (N, N·mm), dans le repère du plan de joint :
  F = (V_x, V_y, N)   avec N normal au plan (traction > 0 : arrachement)
  M = (M_x, M_y, M_z) avec M_x, M_y de flexion (axes du plan), M_z de torsion.
Transport en G (centre des gorges) : M_G = M + (R − G) × F.
Force par unité de longueur en un point P d'un cordon de gorge a :
  f = a·[ F/A_w  +  σ_flexion(P)·e_z  +  (M_z/J)·e_z × GP ]
avec σ_flexion = b·X + c·Y (X = x − x_G, Y = y − y_G), où (b, c) résout
  I_y·b + I_xy·c = −M_y,G      I_xy·b + I_x·c = M_x,G
(M_x > 0 tend la fibre Y > 0 ; M_y > 0 comprime la fibre X > 0). Matrice
inversible : σ = [(M_x·I_y + M_y·I_xy)·Y − (M_y·I_x + M_x·I_xy)·X]/(I_x·I_y − I_xy²).
Matrice SINGULIÈRE (une ligne seule, des cordons colinéaires, quelle que soit
leur direction) : la composante du moment PERPENDICULAIRE à la ligne se résout
(σ = M⊥·t/I₀, t l'abscisse le long de la ligne depuis G, I₀ = ∫t²dA), la
composante PORTÉE PAR la ligne (moment autour de l'axe des cordons) n'a aucune
inertie : elle est REFUSÉE avec sa direction. Même logique dans le plan : une
torsion M_z sur un groupe d'inertie polaire nulle est refusée. Avant (constat
du 03/12/2026, hors cahier), la branche singulière appliquait M_x·Y/I_x −
M_y·X/I_y, juste pour une ligne parallèle à x ou à y seulement : un segment
OBLIQUE (0,0)→(100,100) sous un moment selon son axe rendait 0,0 % « ok » au
lieu d'un refus (non conservatif), et le double de la contrainte sous un
moment perpendiculaire (77,20 % au lieu de 38,60 %).
Les gorges différentes sont pondérées par a : chaque cordon prend une force
proportionnelle à sa gorge, à contrainte égale. Un cordon est un SEGMENT ou un
ARC de cercle (``arc.CordonArc``, intégré exactement : L, A, G, I_x, I_y, I_xy
en formes fermées). Sur un segment, f varie linéairement et le repère de gorge
est fixe : σ⊥, τ⊥, τ∥ sont affines, σ_c et |f| convexes le long du segment —
leur maximum est à un bout ; on évalue les deux extrémités efficaces et le
milieu. Sur un arc, le repère TOURNE : les bouts, le milieu et les maximums
intérieurs de chaque forme de critère (``arc.ProfilArc.extremums``).
Unités : mm, N, N·mm, N/mm, mm², mm⁴.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .affichage import nombre
from .cordon import Cordon


@dataclass
class Efforts:
    """Six composantes au point de référence (N et N·mm)."""
    N: float = 0.0
    Vx: float = 0.0
    Vy: float = 0.0
    Mx: float = 0.0
    My: float = 0.0
    Mz: float = 0.0
    reference: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # le torseur est DÉJÀ réduit au centre des gorges (une saisie « en G », distincte d'une charge en un point) :
    # etat.verifier pose R = G une fois G connu, sans transport
    au_centre: bool = False

    def F(self) -> np.ndarray:
        return np.array([self.Vx, self.Vy, self.N], dtype=float)

    def M(self) -> np.ndarray:
        return np.array([self.Mx, self.My, self.Mz], dtype=float)


class Groupe:
    def __init__(self, cordons: Sequence[Cordon], beta_Lw: float = 1.0):
        self.cordons = [c for c in cordons]
        self.beta_Lw = beta_Lw
        self._utiles = None
        self._pr = None
        for c in self.cordons:
            c.verifier_geometrie()

    def beta(self, c) -> float:
        """βLw du cordon ``c`` (§4.11) : le sien (cordons libres : sa gorge), sinon celui du groupe (C1 : une seule gorge)."""
        return self.beta_Lw if c.beta_Lw is None else c.beta_Lw

    # ------------------------------------------------------------ propriétés
    @property
    def utiles(self) -> List[Cordon]:
        if self._utiles is None:                      # les cordons d'un groupe sont fixés à sa construction
            self._utiles = [c for c in self.cordons if c.utile]
        return list(self._utiles)

    def proprietes(self) -> Dict[str, float]:
        """A_w, centre G, I_x, I_y, I_xy, J (polaire) des gorges utiles (calculées une fois : ``forces`` les relit)."""
        if self._pr is None:
            self._pr = self._proprietes()
        return dict(self._pr)

    def _proprietes(self) -> Dict[str, float]:
        cs = self.utiles
        if not cs:
            raise ValueError("aucun cordon utile (gorge ≥ 3 mm et longueur efficace ≥ max(30 mm ; 6a))")
        A = sum(c.a * c.l_eff for c in cs)
        S = [_moment_premier(c) for c in cs]
        G = np.array([sum(s[0] for s in S) / A, sum(s[1] for s in S) / A, 0.0])
        Ix = Iy = Ixy = 0.0
        for c in cs:
            if c.est_arc:                                # l'arc : ses intégrales exactes (arc.CordonArc.inerties)
                ix, iy, ixy = c.inerties(float(G[0]), float(G[1]))
                Ix += ix
                Iy += iy
                Ixy += ixy
                continue
            p1, p2 = c.point(0.0) - G, c.point(1.0) - G
            L, a = c.l_eff, c.a
            # intégrales d'un segment droit : ∫ y² dl = L·(y1² + y1·y2 + y2²)/3, ∫ x·y dl = L·(2x1y1 + x1y2 + x2y1 + 2x2y2)/6
            Ix += a * L * (p1[1] ** 2 + p1[1] * p2[1] + p2[1] ** 2) / 3.0
            Iy += a * L * (p1[0] ** 2 + p1[0] * p2[0] + p2[0] ** 2) / 3.0
            Ixy += a * L * (2 * p1[0] * p1[1] + p1[0] * p2[1] + p2[0] * p1[1] + 2 * p2[0] * p2[1]) / 6.0
        return {"A_w": A, "xG": float(G[0]), "yG": float(G[1]), "Ix": Ix, "Iy": Iy, "Ixy": Ixy, "J": Ix + Iy,
                "l_total": sum(c.l_eff for c in cs), "n_cordons": len(cs)}

    # ------------------------------------------------------------ répartition
    def moment_G(self, e: Efforts) -> np.ndarray:
        """Le torseur transporté UNE fois au centre des gorges : M_G = M_R + (R − G) × F (N·mm)."""
        pr = self.proprietes()
        G = np.array([pr["xG"], pr["yG"], 0.0])
        return e.M() + np.cross(np.asarray(e.reference, float) - G, e.F())

    def flexion(self, e: Efforts) -> Tuple[float, float]:
        """(b, c) de σ_flexion = b·X + c·Y (N/mm⁴) : la solution de I_y·b + I_xy·c = −M_y,G, I_xy·b + I_x·c = M_x,G.
        Matrice singulière (groupe en ligne, ``ligne``) : la seule composante compatible (le moment perpendiculaire à
        la ligne) ; la composante portée par la ligne lève ValueError avec sa direction (``_refus_axe``)."""
        pr = self.proprietes()
        MG = self.moment_G(e)
        Ix, Iy, Ixy = pr["Ix"], pr["Iy"], pr["Ixy"]
        mx, my = float(MG[0]), float(MG[1])
        lig = ligne(Ix, Iy, Ixy)
        if lig is None:
            det = Ix * Iy - Ixy * Ixy
            return (-(my * Ix + mx * Ixy) / det, (mx * Iy + my * Ixy) / det)
        d, I0 = lig
        if I0 <= 0.0:                                    # groupe réduit à un point : aucun moment de flexion n'est compatible
            m = math.hypot(mx, my)
            if m > self._tolerance_moment(e):
                raise ValueError(_refus_axe((mx / m, my / m), m, I0))
            return (0.0, 0.0)
        m_axe = mx * d[0] + my * d[1]                    # la composante du moment PORTÉE par la ligne : sans inertie
        if abs(m_axe) > self._tolerance_moment(e):
            raise ValueError(_refus_axe(d, m_axe, I0))
        # le second membre (−M_y, M_x) projeté sur d : (b, c) = d·(d·(−M_y, M_x))/I₀ — la pseudo-inverse de I₀·d·dᵀ
        k = (-my * d[0] + mx * d[1]) / I0
        return (k * d[0], k * d[1])

    def _tolerance_moment(self, e: Efforts) -> float:
        """Le moment en deçà duquel une composante sans inertie est un ZÉRO numérique (N·mm) : 10⁻⁹ de l'échelle des
        moments du cas (|M_R| + |F|·(|R − G| + rayon de giration du groupe)) — un arrondi du transport, jamais un effort."""
        pr = self.proprietes()
        G = np.array([pr["xG"], pr["yG"], 0.0])
        rayon = math.sqrt(max(pr["J"], 0.0) / pr["A_w"]) if pr["A_w"] > 0 else 0.0
        bras = float(np.linalg.norm(np.asarray(e.reference, float) - G)) + rayon
        return 1e-9 * max(1.0, float(np.linalg.norm(e.M())) + float(np.linalg.norm(e.F())) * bras)

    def forces(self, e: Efforts, s_list: Sequence[float] = (0.0, 0.5, 1.0)) -> List[Dict]:
        """Force par unité de longueur (N/mm) aux points s de chaque cordon utile,
        et ses composantes sur la gorge. Lève ValueError si un moment sollicite
        le groupe autour d'un axe sans inertie (``flexion``, torsion sur J = 0)."""
        pr = self.proprietes()
        G = np.array([pr["xG"], pr["yG"], 0.0])
        F = e.F()
        MG = self.moment_G(e)
        J, A = pr["J"], pr["A_w"]
        b, c_ = self.flexion(e)
        if J <= 1e-9 and abs(MG[2]) > self._tolerance_moment(e):
            raise ValueError(f"torsion M_z = {nombre(MG[2] / 1e6, 2)} kN·m au centre des gorges, direction (0 ; 0 ; 1) : un groupe réduit "
                             "à un point n'a pas d'inertie polaire et ne peut pas l'équilibrer")
        out = []
        for c in self.utiles:
            if c.est_arc:                                # l'arc : bouts, milieu et maximums intérieurs (arc.ProfilArc)
                m = float(MG[2]) / J if J > 1e-9 else 0.0
                prof = c.profil((float(G[0]), float(G[1])), (float(F[0]), float(F[1]), float(F[2])), float(A), float(b), float(c_), m,
                                float(self.beta(c)))
                out += _points_arc(c, prof, s_list)
                continue
            for s in s_list:
                P = c.point(s)
                r = P - G
                sig = b * r[0] + c_ * r[1]
                # e_z × r = (−r_y, r_x, 0), écrit sans np.cross (le même nombre, sans le coût de l'appel)
                tors = (MG[2] / J) * np.array([-r[1], r[0], 0.0]) if J > 1e-9 else np.zeros(3)
                f = c.a * (F / A + np.array([0.0, 0.0, sig]) + tors) / self.beta(c)
                comp = c.composantes(f)
                out.append({"cordon": c, "s": s, "point": P, "f_vec": f, **comp})
        return out


def _moment_premier(c) -> Tuple[float, float]:
    """(∫x·dA ; ∫y·dA) d'un cordon : a·l_eff·(son milieu) pour un segment (le calcul d'avant, mêmes opérations, mêmes
    nombres), l'intégrale exacte de l'arc efficace pour un arc (``arc.CordonArc.moments``)."""
    if c.est_arc:
        return c.moments()
    k, m = c.a * c.l_eff, c.milieu()
    return (k * float(m[0]), k * float(m[1]))


def _points_arc(c, prof, s_list: Sequence[float]) -> List[Dict]:
    """Les points vérifiés d'un arc : ses bouts efficaces (un seul sur un cercle fermé), les abscisses ``s_list`` et les
    maximums de chaque forme de critère, rangés le long de l'arc ; un angle déjà retenu (à 10⁻⁹ rad) n'est pas répété.
    Point et force en tuples (bibliothèque standard : ``etat.verifier`` les relit composante par composante)."""
    t1, t2 = c.angles()
    ts = [t1 + s * (t2 - t1) for s in s_list if not (c.ferme_geom and s >= 1.0)]
    ts += prof.extremums(list(ts))
    out, vus = [], []
    for t in sorted(ts, key=lambda t: (t - t1) / (t2 - t1)):
        if any(abs(t - v) <= 1e-9 for v in vus):
            continue
        vus.append(t)
        x, y = c.xy(t)
        comp = prof.composantes(t)
        out.append({"cordon": c, "s": (t - t1) / (t2 - t1), "theta": t, "point": (x, y, 0.0), "f_vec": prof.f(t), **comp})
    return out


# ------------------------------------------------------------ groupe en ligne
SINGULIER = 1e-9         # λ_min/λ_max sous ce rapport : les gorges sont sur UNE ligne (matrice d'inertie singulière)


def ligne(Ix: float, Iy: float, Ixy: float) -> Optional[Tuple[Tuple[float, float], float]]:
    """None si le groupe a de l'inertie dans toutes les directions du plan ; sinon (d, I₀) : la direction unitaire d
    de la ligne des gorges (d_x > 0, ou d = (0 ; 1)) et I₀ = ∫t²·dA, t l'abscisse le long de d depuis G. Les valeurs
    propres de [[I_y, I_xy], [I_xy, I_x]] (le tenseur ∫(X ; Y)·(X ; Y)ᵀ·dA) : la plus grande, I₀, a pour vecteur
    propre la direction de la ligne ; la plus petite est nulle quand toutes les gorges sont alignées."""
    moy, dem = (Ix + Iy) / 2.0, math.hypot((Iy - Ix) / 2.0, Ixy)
    lam1, lam2 = moy + dem, moy - dem
    if lam1 <= 0.0:
        return ((1.0, 0.0), 0.0)
    if lam2 > SINGULIER * lam1:
        return None
    # vecteur propre de λ₁ : (I_xy ; λ₁ − I_y) ou (λ₁ − I_x ; I_xy), le mieux conditionné des deux
    v1, v2 = (Ixy, lam1 - Iy), (lam1 - Ix, Ixy)
    dx, dy = v1 if math.hypot(*v1) >= math.hypot(*v2) else v2
    n = math.hypot(dx, dy)
    if n <= 0.0:                                         # I_xy = 0 et I_x = I_y : impossible pour une ligne (λ₂ = 0)
        return ((1.0, 0.0), lam1)
    dx, dy = dx / n, dy / n
    if dx < 0.0 or (dx == 0.0 and dy < 0.0):
        dx, dy = -dx, -dy
    if abs(dy) <= 1e-12:
        dx, dy = 1.0, 0.0
    elif abs(dx) <= 1e-12:
        dx, dy = 0.0, 1.0
    return ((dx, dy), lam1)


def _refus_axe(d: Tuple[float, float], m_axe: float, I0: float) -> str:
    """Le refus d'un moment autour de l'axe d'un groupe en ligne, avec sa direction, écrit à la française par le moteur
    (``affichage.nombre`` : « direction (1,00 ; 0,00), M_x = −1,50 kN·m »). Une ligne parallèle à x ou à y garde le nom de
    sa composante (M_x, M_y) — les messages d'avant l'écrivaient ainsi, et etat.verifier y ajoute l'excentricité d'une
    jonction soudée d'une seule face (§4.12)."""
    if d == (1.0, 0.0):
        quoi, comp = " sur x", f"M_x = {nombre(m_axe / 1e6, 2)} kN·m"
    elif d == (0.0, 1.0):
        quoi, comp = " sur y", f"M_y = {nombre(m_axe / 1e6, 2)} kN·m"
    else:
        quoi, comp = "", f"M = {nombre(m_axe / 1e6, 2)} kN·m selon cet axe"
    vide = " (groupe réduit à un point)" if I0 <= 0.0 else ""
    return (f"cordons alignés{quoi}{vide} : moment autour de l'axe des cordons, direction ({nombre(d[0], 2)} ; {nombre(d[1], 2)}), {comp} au "
            "centre des gorges — un groupe en ligne n'a pas d'inertie autour de son axe et ne peut pas l'équilibrer (moment saisi "
            "ou venu d'un effort excentré)")
