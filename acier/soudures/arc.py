# -*- coding: utf-8 -*-
"""L'ARC de cordon : une soudure posée sur un arc de cercle, intégrée EXACTEMENT (constat 3 du cahier, 03/12/2026).

Avant, un arc (C8) était coupé en cordes de 15° au plus et un tube rond (C6) en 24 cordes : longueur, aire, centre,
inerties, repère de gorge et points vérifiés étaient ceux du POLYGONE. CHS 88,9 × 8, a 4, T 10,25 kN·m : J 217,60 cm⁴
au lieu de 220,73, η 100,74 % « non conforme » au lieu de 99,31 % ; un tronçon de 40 mm : y_G 43,25 mm au lieu de 43,50
(côté non sûr) ; un arc de 38 mm développés refusé (sa corde, 37,93 mm). L'arc est maintenant une primitive du moteur.

- Géométrie : centre (c_x, c_y), rayon r > 0, angle de départ θ₀ et balayage SIGNÉ Δ (rad ; Δ > 0 dans le sens
  trigonométrique ; |Δ| = 2π : le cercle fermé). P(θ) = C + r·(cos θ, sin θ). Le côté de la pièce suit la règle du
  cordon droit (``cordon.cordon_angle``) : +1 à GAUCHE du sens de parcours.
- Intégrales en formes fermées, sur l'arc efficace [θ₁ ; θ₂] (D = θ₂ − θ₁, d_x = c_x − x_G, d_y = c_y − y_G) :
    ∫ds = r·D ;  ∫x ds = r·[c_x·D + r·(sin θ₂ − sin θ₁)] ;  ∫y ds = r·[c_y·D − r·(cos θ₂ − cos θ₁)] ;
    ∫X² ds = r·[d_x²·D + 2·d_x·r·(sin θ₂ − sin θ₁) + r²·(D/2 + (sin 2θ₂ − sin 2θ₁)/4)] ;
    ∫Y² ds = r·[d_y²·D − 2·d_y·r·(cos θ₂ − cos θ₁) + r²·(D/2 − (sin 2θ₂ − sin 2θ₁)/4)] ;
    ∫XY ds = r·[d_x·d_y·D − d_x·r·(cos θ₂ − cos θ₁) + d_y·r·(sin θ₂ − sin θ₁) + r²·(sin² θ₂ − sin² θ₁)/2].
  Le cercle fermé : A = 2π·r·a, J = 2π·a·r³ (l'anneau MINCE à la racine, §4.5.3.1(3) : la gorge est concentrée à la
  racine, comme pour un cordon droit).
- Repère de gorge TOURNANT : en θ, e_a = sgn(Δ)·(−sin θ, cos θ, 0) et la normale dans le plan n(θ) = ŝ·(cos θ, sin θ, 0),
  ŝ = côté × sgn(Δ) (n sort de la pièce rapportée) ; n_t et t_⊥ se lisent dans (n(θ), z) avec les poids du cordon
  droit de même GENRE (``GENRES`` : les ailes u_A, u_B de ``cordon.cordon_angle`` et ``cordon.cordon_bout_a_bout_T``).
- La force par unité de longueur du groupe est affine en P : f(θ) = f₀ + f_c·cos θ + f_s·sin θ. σ⊥, τ⊥ et τ∥ sont des
  polynômes trigonométriques de degré 1, σ_c² et |f|² de degré 2 (``ProfilArc``). Leurs MAXIMUMS sur l'arc
  (``extremums``), pour CHAQUE forme de critère : les bouts, le milieu ; σ⊥ et −σ⊥ (s₀ + R·cos(θ − φ)) en θ = φ et
  φ + π, lus directement ; σ_c² et |f|² par une grille d'un degré au plus et l'affinage par section d'or autour des
  meilleurs maximums de la grille (``ITERATIONS_OR``) : la précision est celle de la machine (tests/test_soudures_arcs.py
  la démontre ≤ 10⁻⁴ contre un échantillonnage de 200 001 points ; mesuré : 10⁻¹¹). Chaque critère du moteur est une
  fonction croissante d'une de ces formes (le taux directionnel max(σ_c/lim, σ⊥⁺/lim⊥), |σ⊥| avec l'option ; la
  simplifiée et le bureau |f|/(f·a) ; la pleine pénétration σ_c/lim) : le plus grand taux de l'arc est atteint en l'un
  de ces points. Un SEGMENT n'en a pas besoin : son repère est fixe et f affine, ses critères sont convexes le long du
  segment — leur maximum est à un bout (``groupe.forces``).
- Le DESSIN échantillonne l'arc à son propre pas (``schemas.PAS_DESSIN_DEG``) : il ne touche aucun résultat.

Unités : mm, rad, N, N/mm, N/mm². Bibliothèque standard seule.
"""
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

A_MIN = 3.0                    # gorge minimale (EN 1993-1-8 §4.5.2(2)) — la même que ``cordon.A_MIN``
L_MIN_ABS = 30.0               # longueur efficace minimale : max(30 mm ; 6a) (§4.5.1(2)) — la même que ``cordon.L_MIN_ABS``
DEUX_PI = 2.0 * math.pi
R2 = math.sqrt(0.5)
PAS_GRILLE = math.radians(1.0)  # la grille de recherche des maximums : un degré au plus
ITERATIONS_OR = 64             # section d'or : l'intervalle de deux pas de grille réduit de 0,618⁶⁴ ≈ 4·10⁻¹⁴
CANDIDATS = 3                  # les meilleurs maximums de la grille affinés, par forme de critère

# genre : ((α_t, β_t), (α_p, β_p), (α_A, β_A)) — n_t = α_t·n + β_t·z, t_⊥ = α_p·n + β_p·z, u_A = α_A·n + β_A·z
GENRES = {
    "angle": ((-R2, R2), (R2, R2), (1.0, 0.0)),          # u_A = n, u_B = z (``cordon.cordon_angle``)
    "bout_T": ((0.0, 1.0), (1.0, 0.0), (R2, -R2)),       # u_A = (n − z)/√2, u_B = (n + z)/√2 (``cordon.cordon_bout_a_bout_T``)
}


def normaliser_balayage(dt: float) -> float:
    """Un balayage signé borné à un tour (|Δ| ≤ 2π) ; nul : refusé."""
    if not math.isfinite(dt) or abs(dt) <= 1e-12:
        raise ValueError("arc : balayage nul")
    return max(-DEUX_PI, min(DEUX_PI, dt))


@dataclass
class CordonArc:
    """Un cordon posé sur un arc de cercle (centre, rayon, angle de départ, balayage signé), mêmes drapeaux que le cordon
    droit (``cordon.Cordon``). Ses intégrales et ses points vérifiés sont exacts (en-tête du fichier)."""
    nom: str
    centre: Tuple[float, float]
    r: float
    t0: float                              # angle de départ du cordon DÉPOSÉ (rad)
    dt: float                              # balayage signé (rad), |dt| ≤ 2π
    a: float
    cote: int = +1
    genre: str = "angle"
    retours: bool = False
    bout_a_bout: bool = False
    pleine: bool = False
    continu: bool = False
    chaine: str = ""
    ferme: bool = False
    l_chaine: float = 0.0
    exclu: bool = False
    t_piece: float = 0.0
    bande: float = 0.0
    ligne_bande: str = ""
    passe: str = ""                        # la passe (cordons libres) dont ce cordon est un morceau ; "" : sa propre passe
    l_passe: float = 0.0                   # la longueur déposée de cette passe
    note: str = ""
    element: int = -1                      # l'élément saisi (cordons libres) dont il vient ; −1 : un gabarit
    beta_Lw: Optional[float] = None        # SA réduction dans un recouvrement long (§4.11, ``libres.reduire``) ; None : celle du groupe
    dessous: bool = False                  # (``cordon.Cordon``)
    _cache: Dict = field(default_factory=dict, repr=False)

    est_arc = True

    # ------------------------------------------------------------ géométrie
    @property
    def sgn(self) -> float:
        return 1.0 if self.dt >= 0 else -1.0

    @property
    def s_chapeau(self) -> float:
        """ŝ = côté × sgn(Δ) : n(θ) = ŝ·e_r(θ) sort de la pièce rapportée."""
        return float(self.cote) * self.sgn

    @property
    def longueur(self) -> float:
        return self.r * abs(self.dt)

    @property
    def gorge(self) -> float:
        return self.bande or self.a

    @property
    def l_eff(self) -> float:
        """l − 2a sans retours (§4.5.1), bornée à 0 ; l'arc entier pour un morceau de chaîne (``continu``)."""
        return self.longueur if (self.retours or self.continu) else max(0.0, self.longueur - 2.0 * self.gorge)

    @property
    def utile(self) -> bool:
        if self.exclu:
            return False
        if self.pleine:
            return self.l_eff > 1e-9
        if self.gorge < A_MIN - 1e-9:
            return False
        return self.continu or self.l_eff >= max(L_MIN_ABS, 6.0 * self.gorge) - 1e-9

    def angles(self) -> Tuple[float, float]:
        """(θ début, θ fin) de l'arc EFFICACE : l'arc déposé, raccourci de a à chaque bout s'il n'est ni un morceau de
        chaîne ni à retours (la chaîne raccourcit elle-même, ``trace.chaine``)."""
        if self.retours or self.continu:
            return self.t0, self.t0 + self.dt
        d = min(self.gorge / self.r, abs(self.dt) / 2.0) * self.sgn
        return self.t0 + d, self.t0 + self.dt - d

    def theta(self, s: float) -> float:
        """L'angle du point d'abscisse réduite s ∈ [0 ; 1] de l'arc efficace."""
        t1, t2 = self.angles()
        return t1 + s * (t2 - t1)

    def xy(self, t: float) -> Tuple[float, float]:
        return (self.centre[0] + self.r * math.cos(t), self.centre[1] + self.r * math.sin(t))

    def point(self, s: float) -> Tuple[float, float, float]:
        x, y = self.xy(self.theta(s))
        return (x, y, 0.0)

    @property
    def P1(self) -> Tuple[float, float, float]:
        return self.point(0.0)

    @property
    def P2(self) -> Tuple[float, float, float]:
        return self.point(1.0)

    def milieu(self) -> Tuple[float, float, float]:
        return self.point(0.5)

    @property
    def ferme_geom(self) -> bool:
        """L'arc fait le tour entier (un cercle fermé) : ses deux bouts se confondent."""
        return abs(self.dt) >= DEUX_PI - 1e-12 and (self.retours or self.continu)

    def e_a_en(self, t: float) -> Tuple[float, float, float]:
        return (-self.sgn * math.sin(t), self.sgn * math.cos(t), 0.0)

    def n_en(self, t: float) -> Tuple[float, float, float]:
        """La normale dans le plan de joint, hors de la pièce rapportée."""
        return (self.s_chapeau * math.cos(t), self.s_chapeau * math.sin(t), 0.0)

    def _aile(self, t: float, poids: Tuple[float, float]) -> Tuple[float, float, float]:
        n = self.n_en(t)
        return (poids[0] * n[0], poids[0] * n[1], poids[1])

    def u_A_en(self, t: float) -> Tuple[float, float, float]:
        return self._aile(t, GENRES[self.genre][2])

    def n_t_en(self, t: float) -> Tuple[float, float, float]:
        return self._aile(t, GENRES[self.genre][0])

    def t_perp_en(self, t: float) -> Tuple[float, float, float]:
        return self._aile(t, GENRES[self.genre][1])

    @property
    def u_A(self) -> Tuple[float, float, float]:
        """L'aile u_A au milieu de l'arc (le dessin la relit en chaque point, ``u_A_en``)."""
        return self.u_A_en(self.theta(0.5))

    @property
    def u_B(self) -> Tuple[float, float, float]:
        """L'aile u_B au milieu de l'arc : z (cordon d'angle) ; (n + z)/√2 (bout à bout en T)."""
        if self.genre == "angle":
            return (0.0, 0.0, 1.0)
        n = self.n_en(self.theta(0.5))
        return (R2 * n[0], R2 * n[1], R2)

    @property
    def e_a(self) -> Tuple[float, float, float]:
        return self.e_a_en(self.theta(0.5))

    def verifier_geometrie(self) -> None:
        # (un refus écrit ses nombres à la française, ``affichage.saisie`` — chargé au refus seulement : ce module reste en
        #  bibliothèque standard)
        if not (self.r > 0.0 and math.isfinite(self.r)):
            from .affichage import saisie
            raise ValueError(f"{self.nom} : rayon r = {saisie(self.r)} mm — un arc a un rayon positif")
        if abs(self.dt) <= 1e-12 or abs(self.dt) > DEUX_PI + 1e-9:
            from .affichage import saisie
            raise ValueError(f"{self.nom} : balayage {saisie(math.degrees(self.dt))}° (non nul, un tour au plus)")
        if self.genre not in GENRES:
            raise ValueError(f"{self.nom} : genre de cordon inconnu « {self.genre} »")

    # ------------------------------------------------------------ intégrales exactes (arc efficace, a·ds)
    def _bornes(self) -> Tuple[float, float, float]:
        t1, t2 = self.angles()
        lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
        return lo, hi, hi - lo

    def aire(self) -> float:
        return self.a * self.l_eff

    def moments(self) -> Tuple[float, float]:
        """(∫x dA ; ∫y dA) de l'arc efficace."""
        lo, hi, D = self._bornes()
        cx, cy = self.centre
        k = self.a * self.r
        return (k * (cx * D + self.r * (math.sin(hi) - math.sin(lo))),
                k * (cy * D - self.r * (math.cos(hi) - math.cos(lo))))

    def inerties(self, xG: float, yG: float) -> Tuple[float, float, float]:
        """(I_x ; I_y ; I_xy) = (∫Y² dA ; ∫X² dA ; ∫XY dA) aux axes passant par (x_G ; y_G)."""
        lo, hi, D = self._bornes()
        r = self.r
        dx, dy = self.centre[0] - xG, self.centre[1] - yG
        s1 = math.sin(hi) - math.sin(lo)
        c1 = math.cos(hi) - math.cos(lo)
        s2 = math.sin(2.0 * hi) - math.sin(2.0 * lo)
        q = math.sin(hi) ** 2 - math.sin(lo) ** 2
        k = self.a * r
        ix = k * (dy * dy * D - 2.0 * dy * r * c1 + r * r * (D / 2.0 - s2 / 4.0))
        iy = k * (dx * dx * D + 2.0 * dx * r * s1 + r * r * (D / 2.0 + s2 / 4.0))
        ixy = k * (dx * dy * D - dx * r * c1 + dy * r * s1 + r * r * q / 2.0)
        return ix, iy, ixy

    # ------------------------------------------------------------ transformations
    def decaler(self, d: float) -> Optional["CordonArc"]:
        """L'arc reporté de d DANS la pièce rapportée (le pourtour rentré d'un tube : même centre, mêmes angles, rayon
        r − ŝ·d) ; None quand il dégénère en un point (rayon ≤ 0)."""
        r = self.r - self.s_chapeau * float(d)
        if r <= 1e-9:
            return None
        return replace(self, r=r, _cache={})

    def inverse(self) -> "CordonArc":
        """Le même arc parcouru en sens inverse, la pièce gardée du même côté (côté opposé du nouveau sens)."""
        return replace(self, t0=self.t0 + self.dt, dt=-self.dt, cote=-self.cote, _cache={})

    # ------------------------------------------------------------ efforts sur l'arc
    def profil(self, G: Tuple[float, float], F: Tuple[float, float, float], A: float, b: float, c: float, m: float,
               beta: float = 1.0) -> "ProfilArc":
        """La force par unité de longueur sur l'arc, f = (a/β_Lw)·[F/A + (b·X + c·Y)·e_z + m·e_z × (X ; Y)] (m = M_z,G/J ;
        ``groupe.forces``), et ses composantes sur la gorge en chaque θ."""
        return ProfilArc(self, G, F, A, b, c, m, beta)


class ProfilArc:
    """f(θ) et σ⊥, τ⊥, τ∥ sur un arc (un objet par arc et par cas d'efforts) ; ``extremums`` : les angles où chaque forme
    de critère atteint son maximum.

    Chaque composante est un polynôme trigonométrique de degré 1, u(θ) = u₀ + u_c·cos θ + u_s·sin θ, dont les trois
    coefficients se calculent une fois : avec k = a/β_Lw, (d_x ; d_y) = C − G, P = k·(F_x/A − m·d_y), Q = k·(F_y/A + m·d_x),
    W = k·m·r, on a f·e_r = P·cos θ + Q·sin θ, f·e_θ = W + Q·cos θ − P·sin θ et f_z = Z₀ + Z_c·cos θ + Z_s·sin θ
    (Z₀ = k·(F_z/A + b·d_x + c·d_y), Z_c = k·b·r, Z_s = k·c·r). σ_c² et |f|² sont alors de degré 2 (``_carres``)."""

    def __init__(self, arc: CordonArc, G, F, A, b, c, m, beta):
        self.arc = arc
        self.k = arc.a / beta
        self.dx, self.dy = arc.centre[0] - G[0], arc.centre[1] - G[1]
        self.fxA, self.fyA, self.fzA = F[0] / A, F[1] / A, F[2] / A
        self.b, self.c, self.m = b, c, m
        (self.at, self.bt), (self.ap, self.bp), _ = GENRES[arc.genre]
        self.sh, self.sg = arc.s_chapeau, arc.sgn
        # les coefficients (u₀, u_c, u_s) de chaque composante, pour CHERCHER les maximums (les valeurs publiées sont celles
        # de ``composantes``, calculées directement au point retenu)
        k, r, a = self.k, arc.r, arc.a
        P = k * (self.fxA - m * self.dy)
        Q = k * (self.fyA + m * self.dx)
        W = k * m * r
        Z = (k * (self.fzA + b * self.dx + c * self.dy), k * b * r, k * c * r)
        self.c_sp = (self.bt * Z[0] / a, (self.at * self.sh * P + self.bt * Z[1]) / a, (self.at * self.sh * Q + self.bt * Z[2]) / a)
        c_tp = (self.bp * Z[0] / a, (self.ap * self.sh * P + self.bp * Z[1]) / a, (self.ap * self.sh * Q + self.bp * Z[2]) / a)
        c_tl = (W / a, Q / a, -P / a)
        self.c_sc2 = _carres(((self.c_sp, 1.0), (c_tp, 3.0), (c_tl, 3.0)))          # σ_c² = σ⊥² + 3·(τ⊥² + τ∥²)
        self.c_f2 = _carres((((0.0, P, Q), 1.0), ((W, Q, -P), 1.0), (Z, 1.0)))       # |f|² = (f·e_r)² + (f·e_θ)² + f_z²

    def f(self, t: float) -> Tuple[float, float, float]:
        X = self.dx + self.arc.r * math.cos(t)
        Y = self.dy + self.arc.r * math.sin(t)
        return (self.k * (self.fxA - self.m * Y), self.k * (self.fyA + self.m * X), self.k * (self.fzA + self.b * X + self.c * Y))

    def composantes(self, t: float) -> Dict[str, float]:
        """σ⊥, τ⊥, τ∥ (N/mm²) et |f| (N/mm) en θ, dans le repère de gorge TOURNANT."""
        fx, fy, fz = self.f(t)
        ct, st = math.cos(t), math.sin(t)
        fr = fx * ct + fy * st                 # f·e_r
        fth = -fx * st + fy * ct               # f·e_θ
        a = self.arc.a
        nf = math.sqrt(fx * fx + fy * fy + fz * fz)
        zero = 1e-12 * nf / a                  # un ZÉRO numérique (cos 90° = 6·10⁻¹⁷) : écrit 0, jamais « −0 »
        comp = {"sigma_perp": (self.at * self.sh * fr + self.bt * fz) / a, "tau_perp": (self.ap * self.sh * fr + self.bp * fz) / a,
                "tau_par": self.sg * fth / a}
        return {**{k: (0.0 if abs(v) <= zero else v) for k, v in comp.items()}, "f": nf}

    def formes(self, t: float) -> Tuple[float, float, float, float]:
        """Les quatre formes de critère en θ : σ_c², σ⊥, −σ⊥, |f|² (par leurs coefficients)."""
        sp = _trig1(self.c_sp, t)
        return (_trig2(self.c_sc2, t), sp, -sp, _trig2(self.c_f2, t))

    def extremums(self, fixes: List[float] = ()) -> List[float]:
        """Les angles INTÉRIEURS où l'une des formes dépasse son maximum aux angles ``fixes`` (les bouts, le milieu) :
        σ⊥ et −σ⊥ (degré 1, s₀ + R·cos(θ − φ)) ont leur maximum en θ = φ et θ = φ + π, lus directement ; σ_c² et |f|²
        (degré 2) par une grille d'un degré au plus et l'affinage par section d'or autour des meilleurs maximums de la
        grille. Un maximum déjà atteint en un point fixe (un bout, le milieu d'un arc chargé symétriquement) n'est pas
        répété — le maximum d'une forme plate ne se LOCALISE qu'à √ε près (10⁻⁸ rad), sa VALEUR à ε près : un second point
        à 10⁻⁸ rad du milieu y écrirait un τ∥ de bruit au lieu du zéro de la symétrie."""
        t1, t2 = self.arc.angles()
        lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
        cand: List[Tuple[Callable[[float], float], float, float]] = []      # (forme, angle, échelle de la forme)
        s0, sc, ss = self.c_sp
        R = math.hypot(sc, ss)
        if R > 0.0:
            phi = math.atan2(ss, sc)
            for g, t in ((lambda t: _trig1(self.c_sp, t), phi), (lambda t: -_trig1(self.c_sp, t), phi + math.pi)):
                tt = _dans(t, lo, hi)
                if tt is not None:
                    cand.append((g, tt, abs(s0) + R))
        n = max(8, int(math.ceil((hi - lo) / PAS_GRILLE)))
        ts = [lo + (hi - lo) * i / n for i in range(n)] + [hi]
        for coef in (self.c_sc2, self.c_f2):
            g = (lambda q: (lambda t: _trig2(q, t)))(coef)
            v = [g(t) for t in ts]
            cand.append((g, _maximum(g, ts, v, lo, hi), max(abs(x) for x in v)))
        out = []
        for g, t, echelle in cand:
            if fixes:
                vt, vf = g(t), max(g(x) for x in fixes)
                if vt <= vf + 1e-12 * max(abs(vt), abs(vf), echelle):
                    continue
            out.append(t)
        return out


def _trig1(u: Tuple[float, float, float], t: float) -> float:
    """u₀ + u_c·cos θ + u_s·sin θ."""
    return u[0] + u[1] * math.cos(t) + u[2] * math.sin(t)


def _carres(termes) -> Tuple[float, float, float, float, float]:
    """Σ w·u(θ)² pour des u de degré 1 : les coefficients (A₀, A₁, B₁, A₂, B₂) de A₀ + A₁·cos θ + B₁·sin θ + A₂·cos 2θ +
    B₂·sin 2θ (cos² = (1 + cos 2θ)/2, sin² = (1 − cos 2θ)/2, cos·sin = sin 2θ/2)."""
    A0 = A1 = B1 = A2 = B2 = 0.0
    for (u0, uc, us), w in termes:
        A0 += w * (u0 * u0 + (uc * uc + us * us) / 2.0)
        A1 += w * 2.0 * u0 * uc
        B1 += w * 2.0 * u0 * us
        A2 += w * (uc * uc - us * us) / 2.0
        B2 += w * uc * us
    return (A0, A1, B1, A2, B2)


def _trig2(q: Tuple[float, float, float, float, float], t: float) -> float:
    c, s = math.cos(t), math.sin(t)
    return q[0] + q[1] * c + q[2] * s + q[3] * (c * c - s * s) + q[4] * 2.0 * c * s


def _dans(t: float, lo: float, hi: float) -> Optional[float]:
    """L'angle t ramené (à 2π près) dans [lo ; hi], ou None s'il n'y tombe pas."""
    k = math.ceil((lo - t) / DEUX_PI)
    tt = t + k * DEUX_PI
    return tt if tt <= hi else None


def _maximum(g: Callable[[float], float], ts: List[float], vs: List[float], lo: float, hi: float) -> float:
    """L'angle du maximum de g sur [lo ; hi] : les maximums locaux de la grille (bouts compris), les ``CANDIDATS``
    meilleurs affinés par section d'or entre leurs deux voisins."""
    n = len(ts) - 1
    locaux = [i for i in range(n + 1) if (i == 0 or vs[i] >= vs[i - 1]) and (i == n or vs[i] >= vs[i + 1])]
    locaux.sort(key=lambda i: -vs[i])
    best_t, best_v = ts[locaux[0]], vs[locaux[0]]
    for i in locaux[:CANDIDATS]:
        t, v = _section_or(g, ts[max(i - 1, 0)], ts[min(i + 1, n)])
        if v > best_v:
            best_t, best_v = t, v
    return best_t


def _section_or(g: Callable[[float], float], a: float, b: float) -> Tuple[float, float]:
    """Le maximum de g sur [a ; b] par section d'or (``ITERATIONS_OR`` pas) : (θ, g(θ))."""
    k = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - k * (b - a), a + k * (b - a)
    gc, gd = g(c), g(d)
    for _ in range(ITERATIONS_OR):
        if gc >= gd:
            b, d, gd = d, c, gc
            c = b - k * (b - a)
            gc = g(c)
        else:
            a, c, gc = c, d, gd
            d = a + k * (b - a)
            gd = g(d)
    return (c, gc) if gc >= gd else (d, gd)


def angle_degres(t: float) -> float:
    """Un angle ramené dans [0 ; 360[ degrés (−0 → 0)."""
    d = math.degrees(t) % 360.0
    return 0.0 if abs(d) < 1e-9 or abs(d - 360.0) < 1e-9 else d
