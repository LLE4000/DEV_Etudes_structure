# -*- coding: utf-8 -*-
"""PLAQUES RECTANGULAIRES MINCES sous charge uniforme (docs/site/BIBLIOTHEQUE_AUTRES.md § 4) — bibliothèque standard.

Plaque a (selon x) × b (selon y), épaisseur t constante, matériau élastique isotrope, théorie de Kirchhoff-Love (petites
flèches) : D·∇⁴w = q, D = E·t³/(12·(1 − ν²)). Chaque bord est simplement appuyé (« A »), encastré (« E ») ou libre
(« L ») : x = 0 (gauche), x = a (droite), y = 0 (bas), y = b (haut).

MÉTHODES (Timoshenko & Woinowsky-Krieger, *Theory of Plates and Shells*, 2ᵉ éd.) :

  « levy »           deux bords OPPOSÉS simplement appuyés (§§ 30, 41-48) : w = Σ_m [p_m + Y_m(y)]·sin(mπx/a) ; p_m est la
                     solution de la bande, Y_m la solution homogène (quatre constantes par harmonique, fixées par les
                     conditions des deux autres bords : appuyé, encastré ou libre — système 4 × 4 exact) ;
  « superposition »  toute combinaison de bords appuyés et encastrés sans paire opposée appuyée (§§ 42-45, dont la plaque
                     encastrée sur ses quatre bords) : plaque appuyée sous q + moments répartis le long des bords
                     encastrés, développés en séries de sinus ; les rotations y sont annulées (système linéaire) ;
  « navier »         quatre bords appuyés (§ 28) : la double série de sinus, calculée EN PLUS de Lévy et comparée.

NON PRIS EN CHARGE : un bord libre dont les deux bords voisins ne sont pas tous deux simplement appuyés (console, coin
libre, trois bords encastrés et un libre…) — pas de solution de Lévy, et la superposition ci-dessus ne sait pas écrire
un bord libre. Le moteur le REFUSE (``NonPrisEnCharge``) ; il n'approche rien.

LE MOMENT DE TORSION (24/12/2026, docs/site/BIBLIOTHEQUE_AUTRES.md § 12). M_x et M_y sont les moments de deux directions
choisies ; le plus grand moment d'une plaque est un moment PRINCIPAL, M = (M_x + M_y)/2 ± √(((M_x − M_y)/2)² + M_xy²)
(T. & W.-K. § 10). M_max et σ_max = 6·M_max/t² sont ceux-là. Avant, ils ne lisaient que |M_x| et |M_y| : trois appuis et un
long bord libre (a ≥ 2,5·b) étaient publiés jusqu'à 3,7 fois trop faibles — la charge y descend par deux forces de coin.
À un coin dont aucun bord n'est encastré, M_xy fait une force d'appui concentrée R = 2·|M_xy| (T. & W.-K. § 22), vers le bas
quand le coin tend à se soulever. Pour un métal, ``von_mises`` ; pour une dalle en béton, ``armatures`` (|M| + |M_xy|).

Unités : a, b en m ; t en mm ; q en kN/m² ; E en MPa ; w en m ; moments en kN·m/m ; contraintes en MPa ; force de coin en kN.
Les fonctions de base de Y_m sont des exponentielles DÉCROISSANTES depuis chaque bord (e^{−αy}, αy·e^{−αy}, e^{−α(b−y)},
α(b−y)·e^{−α(b−y)}) : aucune ne déborde, quel que soit l'harmonique.
"""
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from acier.ecriture import exacte  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

BORDS = ("A", "E", "L")
NOMS_BORD = {"A": "appui simple", "E": "encastrement", "L": "bord libre"}
COTES = ("x0", "xa", "y0", "yb")
K_LEVY = 30             # harmoniques impairs de la série de Lévy (m = 1, 3, …, 59)
N_SUPER = 36            # harmoniques par bord encastré dans la superposition (m = 1 … 36)
N_NAVIER = 79           # dernier harmonique (impair) de la double série de Navier


class ErreurDonnees(ValueError):
    """Une donnée hors du domaine : le message dit laquelle."""


class NonPrisEnCharge(ValueError):
    """La combinaison de bords n'a pas de solution classique dans le périmètre : le message dit pourquoi."""


# ================================================================================================ une harmonique
def _base(al: float, L: float, y: float):
    """Les quatre fonctions de base en y et leurs dérivées première, seconde et troisième."""
    u, v = al * y, al * (L - y)
    eu, ev = math.exp(-u), math.exp(-v)
    a2, a3 = al * al, al ** 3
    return ((eu, u * eu, ev, v * ev),
            (-al * eu, al * (1 - u) * eu, al * ev, -al * (1 - v) * ev),
            (a2 * eu, a2 * (u - 2) * eu, a2 * ev, a2 * (v - 2) * ev),
            (-a3 * eu, a3 * (3 - u) * eu, a3 * ev, -a3 * (3 - v) * ev))


def _resoudre(A: List[List[float]], b: List[float]) -> List[float]:
    """Élimination de Gauss à pivot partiel (les lignes sont d'abord ramenées à leur plus grand terme)."""
    n = len(b)
    M = []
    for i in range(n):
        s = max(abs(x) for x in A[i]) or 1.0
        M.append([x / s for x in A[i]] + [b[i] / s])
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[p][k]) < 1e-300:
            raise ArithmeticError("système singulier")
        M[k], M[p] = M[p], M[k]
        piv = M[k][k]
        for i in range(k + 1, n):
            f = M[i][k] / piv
            if f:
                Mi, Mk = M[i], M[k]
                for j in range(k, n + 1):
                    Mi[j] -= f * Mk[j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def _lignes_bord(typ: str, al: float, L: float, y: float, p: float, nu: float):
    """Les deux conditions d'un bord (en y) pour l'harmonique α : [(coefficients des quatre constantes, second membre)].
    ``p`` : la solution particulière (constante en y) ajoutée à Y."""
    f, d1, d2, d3 = _base(al, L, y)
    a2 = al * al
    if typ == "A":                              # w = 0 ; M = 0 → Y″ = 0
        return [(f, -p), (d2, 0.0)]
    if typ == "E":                              # w = 0 ; rotation nulle
        return [(f, -p), (d1, 0.0)]
    # libre : M = 0 → Y″ − ν·α²·(Y + p) = 0 ; effort tranchant de Kirchhoff nul → Y‴ − (2 − ν)·α²·Y′ = 0
    return [([d2[k] - nu * a2 * f[k] for k in range(4)], nu * a2 * p), ([d3[k] - (2 - nu) * a2 * d1[k] for k in range(4)], 0.0)]


class Famille:
    """Une série Σ_m sin(α_m·s)·[p_m + Y_m(r)] : s court le long des bords appuyés (longueur Ls), r en travers (Lr).
    ``termes`` : [(α, p, (c1, c2, c3, c4))]. ``dans_x`` : s = x et r = y ; sinon s = y et r = x."""

    def __init__(self, Ls: float, Lr: float, dans_x: bool):
        self.Ls, self.Lr, self.dans_x = Ls, Lr, dans_x
        self.termes: List[Tuple[float, float, Sequence[float]]] = []
        self.bande = False            # la solution particulière est sommée sous forme fermée (bande sous q)

    def derivees(self, x: float, y: float) -> Dict[str, float]:
        """w et ses dérivées utiles en (x, y), en unités q/D = 1 : w, ws, wr, wss, wrr, wsr (s le long, r en travers),
        et les dérivées troisièmes wrrr, wssr (effort tranchant d'un bord libre). (24/12/2026) Les quatre fonctions de
        ``_base`` et leurs dérivées, mises en facteur : Y = A·e^{−u} + B·e^{−v}, A = c1 + c2·u, B = c3 + c4·v — quatre à cinq
        fois plus vite que terme à terme, ce que coûtent les recherches du moment de torsion et du moment principal ; la même
        somme à 10⁻¹¹ près (tests/test_rdm_plaques.py § 7)."""
        s, r = (x, y) if self.dans_x else (y, x)
        Lr, bande = self.Lr, self.bande
        exp, sin, cos = math.exp, math.sin, math.cos
        w = ws = wr = wss = wrr = wsr = wrrr = wssr = 0.0
        for al, p, (c1, c2, c3, c4) in self.termes:
            u, v = al * r, al * (Lr - r)
            eu, ev = exp(-u), exp(-v)
            A, B = c1 + c2 * u, c3 + c4 * v
            a2 = al * al
            Y = A * eu + B * ev
            Y1 = al * ((c2 - A) * eu + (B - c4) * ev)
            si, co = sin(al * s), cos(al * s)
            if not bande:
                Y += p
            w += Y * si
            ws += al * Y * co
            wr += Y1 * si
            wss -= a2 * Y * si
            wrr += a2 * ((A - 2.0 * c2) * eu + (B - 2.0 * c4) * ev) * si
            wsr += al * Y1 * co
            wrrr += a2 * al * ((3.0 * c2 - A) * eu + (B - 3.0 * c4) * ev) * si
            wssr -= a2 * Y1 * si
        if bande:                              # Σ p_m·sin = (s⁴ − 2·Ls·s³ + Ls³·s)/24 : la bande sur deux appuis, exacte
            Ls = self.Ls
            w += (s ** 4 - 2 * Ls * s ** 3 + Ls ** 3 * s) / 24.0
            ws += (4 * s ** 3 - 6 * Ls * s * s + Ls ** 3) / 24.0
            wss += -(s * (Ls - s)) / 2.0
        return {"w": w, "ws": ws, "wr": wr, "wss": wss, "wrr": wrr, "wsr": wsr, "wrrr": wrrr, "wssr": wssr}


def _levy(Ls: float, Lr: float, c0: str, c1: str, nu: float, dans_x: bool, K: int = K_LEVY) -> Famille:
    """La solution de Lévy sous charge uniforme (q/D = 1) : bords s = 0 et s = Ls appuyés ; r = 0 de type c0, r = Lr de
    type c1. Harmoniques impairs m = 1 … 2K − 1 (une charge uniforme n'excite que ceux-là)."""
    F = Famille(Ls, Lr, dans_x)
    F.bande = True
    for i in range(K):
        mm = 2 * i + 1
        al = mm * math.pi / Ls
        p = 4.0 * Ls ** 4 / (math.pi ** 5 * mm ** 5)
        lig = _lignes_bord(c0, al, Lr, 0.0, p, nu) + _lignes_bord(c1, al, Lr, Lr, p, nu)
        c = _resoudre([list(li[0]) for li in lig], [li[1] for li in lig])
        F.termes.append((al, p, c))
    return F


def _unitaires(al: float, Lr: float) -> Tuple[List[float], List[float]]:
    """Les deux solutions homogènes à w nul sur les deux bords : moment unité en r = 0 (−Y″(0) = 1) puis en r = Lr."""
    f0, _, d20, _ = _base(al, Lr, 0.0)
    f1, _, d21, _ = _base(al, Lr, Lr)
    A = [list(f0), list(d20), list(f1), list(d21)]
    return _resoudre([r[:] for r in A], [0.0, -1.0, 0.0, 0.0]), _resoudre([r[:] for r in A], [0.0, 0.0, 0.0, -1.0])


# ================================================================================================ les solutions
class Solution:
    """Une plaque résolue : ``champ(x, y)`` rend w (m), M_x, M_y, M_xy (kN·m/m) ; ``brut(x, y)`` les dérivées en q/D = 1."""

    def __init__(self, a: float, b: float, bords: Dict[str, str], nu: float, methode: str, familles: List[Famille]):
        self.a, self.b, self.bords, self.nu, self.methode, self.familles = a, b, bords, nu, methode, familles
        self.q = self.D = 1.0
        self.moments_bord: Dict[str, List[float]] = {}          # superposition : les coefficients e_m des bords encastrés

    def brut(self, x: float, y: float) -> Dict[str, float]:
        """w, w_x, w_y, w_xx, w_yy, w_xy, et les dérivées troisièmes w_yyy, w_xxy, w_xxx, w_xyy — unités q/D = 1."""
        o = dict.fromkeys(("w", "wx", "wy", "wxx", "wyy", "wxy", "wyyy", "wxxy", "wxxx", "wxyy"), 0.0)
        for F in self.familles:
            d = F.derivees(x, y)
            o["w"] += d["w"]
            o["wxy"] += d["wsr"]
            if F.dans_x:
                o["wx"] += d["ws"]; o["wy"] += d["wr"]; o["wxx"] += d["wss"]; o["wyy"] += d["wrr"]
                o["wyyy"] += d["wrrr"]; o["wxxy"] += d["wssr"]
            else:
                o["wy"] += d["ws"]; o["wx"] += d["wr"]; o["wyy"] += d["wss"]; o["wxx"] += d["wrr"]
                o["wxxx"] += d["wrrr"]; o["wxyy"] += d["wssr"]
        return o

    def champ(self, x: float, y: float) -> Dict[str, float]:
        d = self.brut(x, y)
        k = self.q / self.D
        nu = self.nu
        return {"w": k * d["w"], "Mx": -self.q * (d["wxx"] + nu * d["wyy"]), "My": -self.q * (d["wyy"] + nu * d["wxx"]),
                "Mxy": -self.q * (1 - nu) * d["wxy"]}


def classer(bords: Dict[str, str]) -> str:
    """La méthode qui convient à ces bords, ou NonPrisEnCharge avec la raison."""
    for c in COTES:
        if bords.get(c) not in BORDS:
            raise ErreurDonnees(f"bord {c} : condition attendue parmi {BORDS}")
    if all(bords[c] == "A" for c in COTES):
        return "levy"
    if bords["x0"] == bords["xa"] == "A" or bords["y0"] == bords["yb"] == "A":
        return "levy"
    if "L" not in bords.values():
        return "superposition"
    libres = [c for c in COTES if bords[c] == "L"]
    noms = {"x0": "gauche", "xa": "droit", "y0": "bas", "yb": "haut"}
    raise NonPrisEnCharge(
        "le bord " + " et le bord ".join(noms[c] for c in libres) + (" est libre" if len(libres) == 1 else " sont libres")
        + " sans que ses deux bords voisins soient simplement appuyés : il n'existe pas de solution de Lévy pour cette plaque, "
        "et la superposition de Timoshenko (moments de bord) ne sait pas écrire un bord libre")


def _resoudre_plaque(a: float, b: float, bords: Dict[str, str], nu: float, K: int = K_LEVY, N: int = N_SUPER,
                     forcer: Optional[str] = None) -> Solution:
    """La plaque résolue en unités q = D = 1. ``forcer="superposition"`` impose la superposition à une plaque de Lévy
    sans bord libre : les deux méthodes se recouvrent là, et les tests les comparent."""
    methode = classer(bords)
    if forcer == "superposition" and "L" not in bords.values():
        methode = "superposition"
    if methode == "levy":
        if bords["x0"] == bords["xa"] == "A":
            return Solution(a, b, bords, nu, "levy", [_levy(a, b, bords["y0"], bords["yb"], nu, True, K)])
        return Solution(a, b, bords, nu, "levy", [_levy(b, a, bords["x0"], bords["xa"], nu, False, K)])
    # ---- superposition : plaque appuyée + moments le long des bords encastrés, rotations nulles
    L1 = _levy(a, b, "A", "A", nu, True, K)                # la plaque appuyée, série en x
    L2 = _levy(b, a, "A", "A", nu, False, K)               # la même, série en y : ses rotations le long de x = 0 et x = a
    al = [m * math.pi / a for m in range(1, N + 1)]
    be = [n * math.pi / b for n in range(1, N + 1)]
    Uy = [_unitaires(x, b) for x in al]                    # familles en x (fonctions de y) : moments en y = 0, y = b
    Ux = [_unitaires(x, a) for x in be]                    # familles en y (fonctions de x) : moments en x = 0, x = a

    def pente(c: Sequence[float], alpha: float, Lr: float, r: float) -> float:
        return sum(c[k] * _base(alpha, Lr, r)[1][k] for k in range(4))

    def pente_charge(F: Famille, harmonique: int, r: float) -> float:
        if harmonique % 2 == 0:
            return 0.0
        i = (harmonique - 1) // 2
        if i >= len(F.termes):
            return 0.0
        alpha, _, c = F.termes[i]
        return pente(c, alpha, F.Lr, r)

    enc = [c for c in ("y0", "yb", "x0", "xa") if bords[c] == "E"]
    idx = {(c, k): i * N + k for i, c in enumerate(enc) for k in range(N)}
    nt = len(enc) * N
    A = [[0.0] * nt for _ in range(nt)]
    B = [0.0] * nt
    for c in enc:
        for k in range(N):
            li = idx[(c, k)]
            h = k + 1
            if c in ("y0", "yb"):
                r = 0.0 if c == "y0" else b
                B[li] = -pente_charge(L1, h, r)
                for cc, j in (("y0", 0), ("yb", 1)):
                    if (cc, k) in idx:
                        A[li][idx[(cc, k)]] += pente(Uy[k][j], al[k], b, r)
                for n in range(N):
                    sg = 1.0 if c == "y0" else (-1.0) ** (n + 1)
                    g = sg * be[n] * (2.0 / a) * al[k] / (al[k] ** 2 + be[n] ** 2) ** 2
                    if ("x0", n) in idx:
                        A[li][idx[("x0", n)]] += g
                    if ("xa", n) in idx:
                        A[li][idx[("xa", n)]] -= g * (-1.0) ** h
            else:
                r = 0.0 if c == "x0" else a
                B[li] = -pente_charge(L2, h, r)
                for cc, j in (("x0", 0), ("xa", 1)):
                    if (cc, k) in idx:
                        A[li][idx[(cc, k)]] += pente(Ux[k][j], be[k], a, r)
                for mth in range(N):
                    sg = 1.0 if c == "x0" else (-1.0) ** (mth + 1)
                    g = sg * al[mth] * (2.0 / b) * be[k] / (al[mth] ** 2 + be[k] ** 2) ** 2
                    if ("y0", mth) in idx:
                        A[li][idx[("y0", mth)]] += g
                    if ("yb", mth) in idx:
                        A[li][idx[("yb", mth)]] -= g * (-1.0) ** h
    sol = _resoudre(A, B)
    Fx, Fy = Famille(a, b, True), Famille(b, a, False)
    for k in range(N):
        e0 = sol[idx[("y0", k)]] if ("y0", k) in idx else 0.0
        e1 = sol[idx[("yb", k)]] if ("yb", k) in idx else 0.0
        if e0 or e1:
            Fx.termes.append((al[k], 0.0, [e0 * Uy[k][0][j] + e1 * Uy[k][1][j] for j in range(4)]))
        f0 = sol[idx[("x0", k)]] if ("x0", k) in idx else 0.0
        f1 = sol[idx[("xa", k)]] if ("xa", k) in idx else 0.0
        if f0 or f1:
            Fy.termes.append((be[k], 0.0, [f0 * Ux[k][0][j] + f1 * Ux[k][1][j] for j in range(4)]))
    S = Solution(a, b, bords, nu, "superposition", [L1, Fx, Fy])
    S.moments_bord = {c: [sol[idx[(c, k)]] for k in range(N)] for c in enc}
    return S


def navier_centre(a: float, b: float, nu: float, N: int = N_NAVIER) -> Dict[str, float]:
    """La plaque appuyée par la double série de Navier, au centre, en unités q/D = 1 (w) et q = 1 (moments) :
    w = Σ Σ 16/(π⁶·m·n·(m²/a² + n²/b²)²)·sin·sin."""
    w = mx = my = 0.0
    for m in range(1, N + 1, 2):
        for n in range(1, N + 1, 2):
            k = (m * m / (a * a) + n * n / (b * b))
            c = 16.0 / (math.pi ** 6 * m * n * k * k) * (-1) ** ((m - 1) // 2 + (n - 1) // 2)
            w += c
            mx += c * math.pi ** 2 * (m * m / (a * a) + nu * n * n / (b * b))
            my += c * math.pi ** 2 * (n * n / (b * b) + nu * m * m / (a * a))
    return {"w": w, "Mx": mx, "My": my}


# ================================================================================================ recherche d'extremums
# (lot DH, 16/12/2026) Une recherche SÛRE : les points de la grille ET les bords comptent, les plus hauts maximums LOCAUX
# de la grille sont affinés (pas seulement le meilleur point : un champ à deux bosses), et l'affinage ne rend jamais moins
# que le meilleur point déjà lu. Avant, la section dorée rendait le milieu de son dernier intervalle — jamais un bord : un maximum situé
# sur un bord libre était manqué (AAAL 1 × 1 m : w publié en y = 0,999999, −6,4·10⁻⁷ sous le point (0,5 ; 1) de la grille
# même). La forme est celle de acier/soudures/arc.py:_maximum. Borne d'erreur MESURÉE contre la lecture dense du même
# champ (201 × 201 points, bords compris, puis affinée : outils/oracle_plaques.py → tests/donnees/plaques_maxima_denses.json,
# contrôlée par tests/test_rdm_plaques.py) : BORNE_RECHERCHE.
CANDIDATS = 3                   # les maximums locaux de la grille affinés, du plus haut au plus bas (arc.py : 3)
N_BORD = 128                    # pas le long d'un bord : le plus haut harmonique de Lévy (m = 59) ondule tous les 2a/59 ≈ 3,4 %
#                                 du bord, 128 pas en mettent plus de quatre par onde (mesuré : 32 pas manquent un sommet
#                                 d'encastrement, EAEA 4 × 1 : −9·10⁻⁵ ; 48 et 64 suffisent)
ITERATIONS_OR = 24              # section d'or : la fenêtre réduite de 0,618²⁴ ≈ 10⁻⁵ (l'écart sur la valeur : son carré)
# (17/12/2026) L'affinage d'un maximum de la plaque CONVERGE en 2D : des cycles de Powell (en x, en y, en x, puis le long
# de la direction conjuguée — le déplacement entre les deux recherches en x), la fenêtre resserrée d'un facteur RETRAIT
# dès qu'un cycle n'en a pas atteint le quart, jusqu'à ce qu'un cycle ne gagne plus rien. Avant, trois tours en x puis
# en y : sur une bosse en CRÊTE OBLIQUE (le moment Mx d'une plaque ELAA 1 × 6 m), le pas coordonnée par coordonnée
# zigzague sans remonter la crête — Mx publié 1,14·10⁻⁶ sous le maximum du même champ (relecture du 17/12/2026,
# 1 140 fois la borne écrite). La direction conjuguée remonte une crête quadratique en un cycle. Mesuré le 17/12/2026 sur
# 41 plaques contre une lecture dense affinée en motif jusqu'à 10⁻¹² (la référence du relecteur) : pire écart 4,5·10⁻¹³
# (1,14·10⁻⁶ avant) ; le calcul des 41, de 12,1 à 14,8 s (+ 22 %).
CYCLES = 12                     # cycles de l'affinage au plus (mesuré : 1 à 6 ; le dernier ne gagne rien)
RETRAIT = 1.0 / 32.0            # la fenêtre d'un cycle qui bouge peu : 32 fois plus étroite
GAIN_NUL = 1e-13                # un cycle qui gagne moins (relatif) ne gagne rien : l'affinage s'arrête (la borne : 10⁻⁹)
BORNE_RECHERCHE = 1e-9          # écart relatif à la lecture dense que la recherche ne dépasse pas (mesuré : test_rdm_plaques)
BORNE_ARMATURES = 1e-6          # celle de |M| + |M_xy| (``armatures``) : sur un bord encastré, où M_xy est nul, la série tronquée en
#                                 laisse jusqu'à 10⁻³·M, qui ondule deux fois plus vite que le bord n'est lu (EAEA 1 × 4 : 4,8·10⁻⁷)


def _or(f: Callable[[float], float], u: float, v: float, it: int = 40) -> float:
    """L'abscisse du maximum de f sur [u ; v] : la section dorée (f unimodale près de son maximum), puis le MEILLEUR des
    points lus, les deux BOUTS compris — un maximum au bord de l'intervalle (un bord de la plaque) en est un bout, que la
    section dorée seule ne rend jamais. À égalité, le premier lu (u, puis v, puis l'intérieur)."""
    g = (math.sqrt(5.0) - 1.0) / 2.0
    lus = [(f(u), u), (f(v), v)]
    c, d = v - g * (v - u), u + g * (v - u)
    fc, fd = f(c), f(d)
    for _ in range(it):
        if fc > fd:
            v, d, fd = d, c, fc
            c = v - g * (v - u)
            fc = f(c)
        else:
            u, c, fc = c, d, fd
            d = u + g * (v - u)
            fd = f(d)
    m = (u + v) / 2.0
    lus += [(fc, c), (fd, d), (f(m), m)]
    return max(lus, key=lambda p: p[0])[1]


def _candidats(locaux: list) -> list:
    """Les maximums locaux de la grille à affiner, [(valeur, …)] : les ``CANDIDATS`` plus hauts, dans l'ordre (la forme de
    acier/soudures/arc.py:_maximum). Un sommet étroit tombé entre deux points de la grille y paraît plus bas qu'il n'est :
    c'est pourquoi on n'affine pas le seul meilleur point."""
    return sorted(locaux, key=lambda p: -p[0])[:CANDIDATS]


def _segment(f: Callable[[float, float], float], a: float, b: float, v: float, x: float, y: float,
             dx: float, dy: float) -> Tuple[float, float, float]:
    """(valeur, x, y) du meilleur point de f sur le segment {(x + t·dx ; y + t·dy), −1 ≤ t ≤ 1} coupé à la plaque : la
    section d'or (``_or`` : bouts compris) ; jamais moins que le point de départ (x ; y), de valeur ``v``."""
    lo, hi = -1.0, 1.0
    for p, d, L in ((x, dx, a), (y, dy, b)):
        if d > 0.0:
            lo, hi = max(lo, -p / d), min(hi, (L - p) / d)
        elif d < 0.0:
            lo, hi = max(lo, (L - p) / d), min(hi, -p / d)

    def point(t: float) -> Tuple[float, float]:
        return min(a, max(0.0, x + t * dx)), min(b, max(0.0, y + t * dy))
    xn, yn = point(_or(lambda t: f(*point(t)), min(lo, 0.0), max(hi, 0.0), ITERATIONS_OR))
    vn = f(xn, yn)
    return (vn, xn, yn) if vn > v else (v, x, y)


def _affiner(f: Callable[[float, float], float], a: float, b: float, v: float, x: float, y: float,
             hx: float, hy: float) -> Tuple[float, float, float]:
    """(valeur, x, y) : le maximum local de f près de (x ; y), de valeur ``v``. Des cycles de Powell dans la fenêtre
    (±rx ; ±ry), d'abord les deux mailles de la grille : une recherche en x, une en y, une en x, puis le long de la
    direction CONJUGUÉE de x — le déplacement entre les deux recherches en x (sous-espaces parallèles : sur une fonction
    quadratique, ce dernier pas tombe sur le maximum, quelle que soit l'obliquité de la crête). Un cycle qui n'a pas
    bougé du quart de sa fenêtre la resserre (``RETRAIT``) ; on s'arrête quand un cycle ne gagne plus rien (``GAIN_NUL``,
    ``CYCLES`` au plus). Chaque recherche rend le meilleur point lu, jamais moins que son départ : la valeur ne baisse
    jamais."""
    rx, ry = hx, hy
    for _ in range(CYCLES):
        v0, x0, y0 = v, x, y
        v, x, y = _segment(f, a, b, v, x, y, rx, 0.0)
        v, x1, y1 = v, x, y
        v, x, y = _segment(f, a, b, v, x, y, 0.0, ry)
        v, x, y = _segment(f, a, b, v, x, y, rx, 0.0)
        dx, dy = x - x1, y - y1
        if dx or dy:
            k = 1.0 / max(abs(dx) / rx, abs(dy) / ry)           # le segment couvre la fenêtre dans sa plus longue direction
            v, x, y = _segment(f, a, b, v, x, y, dx * k, dy * k)
        if v - v0 <= GAIN_NUL * abs(v):                         # le cycle ne gagne plus rien : le maximum est atteint
            break
        if abs(x - x0) < rx / 4.0 and abs(y - y0) < ry / 4.0:
            rx, ry = rx * RETRAIT, ry * RETRAIT
    return v, x, y


def _maximum(f: Callable[[float, float], float], a: float, b: float, grille: List[List[float]]) -> Tuple[float, float, float]:
    """(valeur, x, y) du maximum de f sur la plaque, depuis la GRILLE déjà calculée (``grille[j][i]`` = f(a·i/n, b·j/n),
    bords compris) : ses maximums LOCAUX (un point qu'aucun de ses huit voisins ne dépasse, bords compris), les plus hauts
    (``_candidats``), affinés chacun en 2D (``_affiner`` : des cycles de Powell, la fenêtre resserrée jusqu'à ce qu'un
    cycle ne gagne plus rien) ; le meilleur point lu, la grille comprise, est rendu."""
    n = len(grille) - 1
    hx, hy = a / n, b / n
    points = [(grille[j][i], i, j) for j in range(n + 1) for i in range(n + 1)]
    v0, i0, j0 = max(points)
    meilleur = (v0, a * i0 / n, b * j0 / n)
    locaux = [(v, i, j) for v, i, j in points
              if all(v >= grille[jj][ii] for jj in range(max(0, j - 1), min(n, j + 1) + 1) for ii in range(max(0, i - 1), min(n, i + 1) + 1))]
    for v, i, j in _candidats(locaux):
        v, x, y = _affiner(f, a, b, v, a * i / n, b * j / n, hx, hy)
        if v > meilleur[0]:
            meilleur = (v, x, y)
    return meilleur


def _maximum_ligne(g: Callable[[float], float], L: float) -> Tuple[float, float]:
    """(s, g(s)) du maximum de g le long d'un bord [0 ; L] : la grille de ``N_BORD`` + 1 points, bouts compris ; ses
    maximums LOCAUX (bouts compris), les plus hauts (``_candidats``), affinés chacun par la section dorée entre ses deux
    voisins (``_or`` : bouts compris) ; le meilleur point lu, la grille comprise, est rendu."""
    n = N_BORD
    ss = [L * i / n for i in range(n + 1)]
    vs = [g(s) for s in ss]
    v0, s0 = max(zip(vs, ss), key=lambda p: p[0])
    meilleur = (v0, s0)
    locaux = [(vs[i], i) for i in range(n + 1) if (i == 0 or vs[i] >= vs[i - 1]) and (i == n or vs[i] >= vs[i + 1])]
    for _v, i in _candidats(locaux):
        s = _or(g, ss[max(i - 1, 0)], ss[min(i + 1, n)], ITERATIONS_OR)
        v = g(s)
        if v > meilleur[0]:
            meilleur = (v, s)
    return meilleur[1], meilleur[0]


# ================================================================================================ la porte
def rigidite(E: float, t: float, nu: float) -> float:
    """D = E·t³/(12·(1 − ν²)) en kN·m (E en MPa, t en mm)."""
    return E * t ** 3 / (12.0 * (1.0 - nu * nu)) * 1e-6


# ---- le moment de torsion et ce qui en vient (24/12/2026, en-tête) : moment principal, von Mises, armatures, forces de coin
def principal(c: Dict[str, float]) -> float:
    """Le moment PRINCIPAL le plus fort en valeur absolue, signé, du champ ``c`` lu en un point : (M_x + M_y)/2 ±
    √(((M_x − M_y)/2)² + M_xy²), la racine du signe de M_x + M_y. Jamais moins, en valeur absolue, que M_x ni que M_y."""
    m, rac = (c["Mx"] + c["My"]) / 2.0, math.hypot((c["Mx"] - c["My"]) / 2.0, c["Mxy"])
    return m + rac if m >= 0.0 else m - rac


def equivalent(c: Dict[str, float]) -> float:
    """Le moment équivalent de VON MISES, √(M_x² + M_y² − M_x·M_y + 3·M_xy²) : σ_vM = 6·M/t² sur chacune des deux faces."""
    return math.sqrt(max(0.0, c["Mx"] ** 2 + c["My"] ** 2 - c["Mx"] * c["My"] + 3.0 * c["Mxy"] ** 2))


def _le_long(a: float, b: float, cote: str) -> Tuple[float, Callable[[float], Tuple[float, float]]]:
    """(longueur du bord ``cote``, le point (x, y) à l'abscisse s le long de lui)."""
    if cote in ("y0", "yb"):
        return a, lambda s: (s, 0.0 if cote == "y0" else b)
    return b, lambda s: (0.0 if cote == "x0" else a, s)


def _jumeau(S: Solution, f: Callable[[Dict[str, float]], float], v: float, x: float, y: float) -> Tuple[float, float]:
    """Le point (x, y) où f(champ) vaut son maximum ``v`` ; sur une plaque symétrique, de points jumeaux à égalité (10⁻⁹) : le
    plus à gauche, puis le plus bas — l'arrondi des machines n'en décide pas."""
    for px, py in ((S.a - x, y), (x, S.b - y), (S.a - x, S.b - y)):
        if (px, py) < (x, y) and f(S.champ(px, py)) >= v * (1.0 - 1e-9):
            x, y = px, py
    return x, y


def _plus_fort(S: Solution, f: Callable[[Dict[str, float]], float], G: List[List[Dict]], points: Sequence[Tuple[float, float]]) -> Dict:
    """Le plus grand f(champ) ≥ 0 de la plaque : {"valeur", "x", "y"} et le champ en ce point. La recherche de ``_maximum``
    sur la grille ``G`` déjà calculée ; le long d'un bord encastré, celle de ``_maximum_ligne`` (les harmoniques du bord y
    ondulent entre deux points de la grille) ; puis les ``points`` que le calcul a déjà nommés."""
    v, x, y = _maximum(lambda x_, y_: f(S.champ(x_, y_)), S.a, S.b, [[f(c) for c in li] for li in G])
    for cote in COTES:
        if S.bords[cote] == "E":
            L, pt = _le_long(S.a, S.b, cote)
            points = [*points, pt(_maximum_ligne(lambda s, p=pt: f(S.champ(*p(s))), L)[0])]
    for px, py in points:
        vp = f(S.champ(px, py))
        if vp > v:
            v, x, y = vp, px, py
    x, y = _jumeau(S, f, v, x, y)
    return dict(S.champ(x, y), valeur=v, x=x, y=y)


def _points_nommes(res: Dict) -> List[Tuple[float, float]]:
    return [(e["x"], e["y"]) for e in [res["Mx_max"], res["My_max"]] + res["encastrements"] + res["libres"]]


def coins(S: Solution) -> List[Dict]:
    """Les forces d'appui CONCENTRÉES aux coins : R = ±2·M_xy, positive vers le haut (elle porte la plaque), négative vers
    le bas (le coin tend à se soulever, l'appui le tient) — le terme de coin de l'intégration par parties de l'équation
    d'équilibre. Un coin qui touche un bord encastré n'en a pas : M_xy y est nul."""
    out = []
    for cx, x, sx in (("x0", 0.0, 1.0), ("xa", S.a, -1.0)):
        for cy, y, sy in (("y0", 0.0, 1.0), ("yb", S.b, -1.0)):
            if "E" not in (S.bords[cx], S.bords[cy]):
                M = S.champ(x, y)["Mxy"]
                out.append({"cotes": (cx, cy), "x": x, "y": y, "Mxy": M, "R": 2.0 * sx * sy * M})
    return out


def von_mises(res: Dict) -> Dict:
    """La contrainte de VON MISES la plus forte d'une plaque calculée (un métal) : σ_vM = 6·M/t², M = √(M_x² + M_y² − M_x·M_y
    + 3·M_xy²) (EN 1993-1-1 § 6.2.1(5), contraintes planes) : {"sigma" (MPa), "x", "y", "Mx", "My", "Mxy"}."""
    d = _plus_fort(res["solution"], equivalent, res["champs"], _points_nommes(res))
    return dict(d, sigma=6.0 * d["valeur"] * 1000.0 / (res["t"] * res["t"]))


def armatures(res: Dict) -> Dict[str, Dict]:
    """Les moments qui dimensionnent les ARMATURES d'une dalle en béton, sens par sens : |M_x| + |M_xy| et |M_y| + |M_xy| au
    point le plus chargé (Wood-Armer ; du côté sûr quand les deux moments sont de signes contraires) : {"x": {…}, "y": {…}}."""
    pts = _points_nommes(res)
    return {s: _plus_fort(res["solution"], lambda c, k="M" + s: abs(c[k]) + abs(c["Mxy"]), res["champs"], pts) for s in ("x", "y")}


def calculer(a: float, b: float, bords: Dict[str, str], q: float, E: float, nu: float, t: float, grille: int = 20,
             K: int = K_LEVY, N: int = N_SUPER) -> Dict:
    """La plaque calculée : flèche maximale, moments au centre, aux bords encastrés et libres, moment de torsion, plus grand
    moment principal (M_max) et sa contrainte, forces de coin, la grille des flèches (lignes de niveau) et celle des champs,
    les coefficients α et β (w = α·q·L⁴/D, M = β·q·L², L = min(a ; b)) et les contrôles (convergence, Navier pour la plaque
    appuyée)."""
    for nom, v, lo, hi in (("a", a, 0.01, 1000.0), ("b", b, 0.01, 1000.0), ("t", t, 0.01, 5000.0), ("E", E, 1.0, 1e7)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ErreurDonnees(f"{nom} hors du domaine ({exacte(lo)} à {exacte(hi)})")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q):
        raise ErreurDonnees("q : nombre attendu")
    if isinstance(nu, bool) or not isinstance(nu, (int, float)) or not 0.0 <= nu < 0.5:
        raise ErreurDonnees("ν hors du domaine (0 à 0,5 exclu)")
    if max(a, b) > 10.0 * min(a, b) * (1.0 + 1e-9):               # (3 / 0,3 vaut 10,000000000000002 en binaire : 1 à 10 est admis)
        raise ErreurDonnees("rapport des côtés hors du domaine (0,1 à 10) : au-delà, la plaque porte dans un seul sens — une poutre")
    S = _resoudre_plaque(a, b, bords, nu, K, N)
    S.q, S.D = q, rigidite(E, t, nu)
    Lm = min(a, b)
    sg = 1.0 if q >= 0 else -1.0
    out: Dict = {"a": a, "b": b, "bords": dict(bords), "q": q, "E": E, "nu": nu, "t": t, "D": S.D, "L": Lm, "methode": S.methode, "solution": S}
    kq = abs(q) or 1.0
    # ---- flèche maximale (du côté de la charge), moments au centre
    G = [[S.champ(a * i / grille, b * j / grille) for i in range(grille + 1)] for j in range(grille + 1)]      # une fois, pour tout
    wm, xw, yw = _maximum(lambda x, y: sg * S.champ(x, y)["w"], a, b, [[sg * g["w"] for g in li] for li in G])
    xw, yw = _jumeau(S, lambda ch: sg * ch["w"], wm, xw, yw)
    out["w_max"] = {"valeur": sg * wm, "x": xw, "y": yw, "alpha": wm * S.D / (kq * Lm ** 4) if q else 0.0}
    c = S.champ(a / 2, b / 2)
    out["centre"] = {"w": c["w"], "Mx": c["Mx"], "My": c["My"], "beta_x": sg * c["Mx"] / (kq * Lm ** 2), "beta_y": sg * c["My"] / (kq * Lm ** 2)}
    # ---- moments maximaux en travée (positifs du côté de la charge)
    for k in ("Mx", "My"):
        v, x, y = _maximum(lambda x, y: sg * S.champ(x, y)[k], a, b, [[sg * g[k] for g in li] for li in G])
        x, y = _jumeau(S, lambda ch: sg * ch[k], v, x, y)
        out[k + "_max"] = {"valeur": sg * v, "x": x, "y": y, "beta": v / (kq * Lm ** 2)}
    # ---- bords : moment d'encastrement le plus fort le long de chaque bord encastré ; flèche et moment d'un bord libre
    out["encastrements"], out["libres"] = [], []
    for cote in COTES:
        le_long_x = cote in ("y0", "yb")
        Lb, pt = _le_long(a, b, cote)
        comp = "My" if le_long_x else "Mx"                # le moment NORMAL au bord
        tang = "Mx" if le_long_x else "My"                # le moment le long du bord
        if bords[cote] == "E":
            s, _ = _maximum_ligne(lambda u: -sg * S.champ(*pt(u))[comp], Lb)
            v = S.champ(*pt(s))[comp]
            out["encastrements"].append({"cote": cote, "composante": comp, "valeur": v, "s": s, "x": pt(s)[0], "y": pt(s)[1],
                                         "beta": sg * v / (kq * Lm ** 2), "milieu": S.champ(*pt(Lb / 2))[comp]})
        elif bords[cote] == "L":
            s, _ = _maximum_ligne(lambda u: sg * S.champ(*pt(u))["w"], Lb)
            ch = S.champ(*pt(s))
            out["libres"].append({"cote": cote, "composante": tang, "w": ch["w"], "M": ch[tang], "s": s, "x": pt(s)[0], "y": pt(s)[1],
                                  "alpha": sg * ch["w"] * S.D / (kq * Lm ** 4) if q else 0.0, "beta": sg * ch[tang] / (kq * Lm ** 2)})
    # ---- le plus fort moment de torsion, le plus grand moment PRINCIPAL (M_max, signé) et sa contrainte σ = 6·|M|/t²
    out["champs"], pts = G, _points_nommes(out)
    tors = _plus_fort(S, lambda ch: abs(ch["Mxy"]), G, pts)
    out["Mxy_max"] = dict(tors, beta=tors["valeur"] / (kq * Lm ** 2))
    pr = _plus_fort(S, lambda ch: abs(principal(ch)), G, pts)
    out["M_max"] = dict(pr, valeur=principal(pr), beta=sg * principal(pr) / (kq * Lm ** 2))
    out["M_abs_max"] = pr["valeur"]
    out["sigma_max"] = 6.0 * out["M_abs_max"] * 1000.0 / (t * t)
    out["coins"] = coins(S)
    # ---- la grille des flèches (lignes de niveau)
    out["grille"] = [[g["w"] for g in li] for li in G]
    # ---- contrôles : convergence (la moitié des termes) de la flèche, des moments au centre, de M_max et de M_xy ; Navier pour
    # la plaque appuyée
    S2 = _resoudre_plaque(a, b, bords, nu, max(4, K // 2), max(4, N // 2))
    S2.q, S2.D = S.q, S.D
    c2 = S2.champ(xw, yw)
    cm2 = S2.champ(a / 2, b / 2)
    ech_M = out["M_abs_max"] or 1.0
    out["controles"] = {"convergence_w": abs(c2["w"] - sg * wm) / (abs(wm) or 1.0),
                        "convergence_M": max(abs(cm2["Mx"] - c["Mx"]), abs(cm2["My"] - c["My"]),
                                             abs(abs(principal(S2.champ(pr["x"], pr["y"]))) - pr["valeur"]),
                                             abs(abs(S2.champ(tors["x"], tors["y"])["Mxy"]) - tors["valeur"])) / ech_M}
    if all(bords[k] == "A" for k in COTES):
        nv = navier_centre(a, b, nu)
        out["controles"]["navier"] = {"w": nv["w"] * q / S.D, "Mx": nv["Mx"] * q, "My": nv["My"] * q,
                                      "ecart_w": abs(nv["w"] * q / S.D - c["w"]) / (abs(c["w"]) or 1.0),
                                      "ecart_M": max(abs(nv["Mx"] * q - c["Mx"]), abs(nv["My"] * q - c["My"])) / ech_M}
    out["avertissements"] = []
    if t > Lm * 1000.0 / 10.0:
        out["avertissements"].append("epaisse")
    if abs(out["w_max"]["valeur"]) * 1000.0 > t / 2.0:
        out["avertissements"].append("grande_fleche")
    return out
