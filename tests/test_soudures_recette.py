# -*- coding: utf-8 -*-
"""La RECETTE CHIFFRÉE du cahier Soudures (§ 6), ligne par ligne, contre un ORACLE INDÉPENDANT écrit ici (RS4, part 4,
04/12/2026).

L'ORACLE ne lit ni n'importe le moteur (``acier/soudures``) : c'est le modèle élastique linéique du cahier (§ 4), écrit en
bibliothèque standard —
- dA = a·ds ; A = ∫dA ; G = ∫P·dA/A ; I_x = ∫Y²·dA, I_y = ∫X²·dA, I_xy = ∫X·Y·dA, J = I_x + I_y (un segment : les
  intégrales fermées des fonctions affines ; un arc : les intégrales fermées en φ, sans corde) ; chaque passe ouverte
  raccourcie de a à ses bouts libres (§4.5.1), un cercle fermé entier ;
- M_G = M_R + (R − G) × F ; q = a·[F/A + (b·X + c·Y)·e_z + (M_z,G/J)·e_z × (X ; Y)] avec I_y·b + I_xy·c = −M_y,G et
  I_xy·b + I_x·c = M_x,G (matrice singulière : la composante du moment portée par la ligne est refusée) ;
- la gorge (EN 1993-1-8 fig. 4.5) : u_A = −côté·(e_z × e_a), u_B = e_z ; σ⊥ = q·(u_B − u_A)/(a√2) (> 0 : traction),
  τ⊥ = q·(u_A + u_B)/(a√2), τ∥ = q·e_a/a ;
- les critères : §4.5.3.2 (le plafond σ⊥ ≤ 0,9·f_u/γM2 SIGNÉ : il ne borne que la traction), §4.5.3.3 (f_vw,d·a), la
  règle du bureau (k·g/10·a) ;
- le maximum : les bouts d'un segment (q affine, repère fixe : les critères sont convexes ; 49 points de contrôle en plus),
  un échantillonnage dense (2 001 points) puis une section d'or sur un arc (repère de gorge tournant) ;
- les bilans ∫q ds et ∫(P − G) × q ds par quadrature de Gauss-Legendre (indépendante des formes fermées) ;
- l'écriture publiée d'un taux (cahier § 2) : une décimale, deux si l'arrondi cachait le franchissement de 100 %.

Le MOTEUR est appelé par ``etat.verifier`` (le chemin de l'écran et de la note). La GÉOMÉTRIE est une donnée écrite une
seule fois (les éléments des cordons libres) : le moteur la reçoit telle quelle, l'oracle la traduit (``oracle_de``).

TOLÉRANCES (cahier § 6) : segments 10⁻⁶ relatif ; arcs et recherche des maxima 10⁻⁴ ; bornes absolues pour les grandeurs
théoriquement nulles ; bilans : écarts normalisés par l'échelle des forces et celle des moments. Chaque valeur publiée par
le cahier (colonne « cahier », arrondie à 4 à 6 chiffres : 22,144 % pour 22,14428 %) est rapprochée de l'ORACLE à son
dernier chiffre ; c'est l'oracle, à pleine précision, qui juge le moteur.

Les lignes du § 6 : 1 le C du bureau ; 2 la méthode simplifiée près de 100 %, la règle du bureau, le changement de critère
ELU / ELS ; 3 le C synthétique (signes compris, écran et PDF) ; 4 la rotation de 30° + translation, la flexion biaxiale
à gorges inégales et le bilan des six composantes ; 5 le doublon (même face, sens inverse, recouvrement partiel, arc à
travers 0°, faces opposées), la gorge comprimée puis tendue, le CHS en torsion ; 6 l'arc de 40 mm, 37 et 38 mm, 359° → 0°,
deux arcs opposés, un angle quelconque ; 7 le montant de 1 000 mm, le torseur saisi en G, la caméra, la pose inclinée ;
8 les horizontales seules, la verticale seule, la verticale sous M_y refusée ; 9 le cercle, la charge nulle, le vide, le
miroir et les normales physiques ; puis la sauvegarde, la réouverture, l'ancienne note et l'export (cahier § 6, dernier
paragraphe).

Le tableau « cas / grandeur / cahier / attendu / obtenu / écart / statut » est imprimé à la fin.

Lancement : python3 tests/test_soudures_recette.py
"""
import copy
import json
import math
import os
import random
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from api_web import soudures as S  # noqa: E402

sys.path.insert(0, os.path.join(RACINE, "tests"))
import test_soudures_francais as TSF  # noqa: E402

# (lot DH, étape 3, P7) chaque résultat que la recette calcule est GARDÉ : ses messages et ses contrôles doivent être à la
# française dès le moteur (``TSF.anglais``, à la fin) — la recette est l'un des trois jeux de cas de ce contrôle
_RESULTATS = []
_verifier_moteur = ET.verifier


def _verifier_garde(*a, **k):
    r_ = _verifier_moteur(*a, **k)
    _RESULTATS.append(r_)
    return r_


ET.verifier = _verifier_garde

OK, KO = [], []
TABLE = []                    # [cas, grandeur, cahier, attendu, obtenu, écart, statut]
TOL_SEG, TOL_ARC = 1e-6, 1e-4


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


# ====================================================================== l'oracle (bibliothèque standard, sans le moteur)
S2, S3 = math.sqrt(2.0), math.sqrt(3.0)
FU, BW, GM2 = 360.0, 0.8, 1.25            # S235 : f_u (cahier § 2), β_w (EN 1993-1-8 tableau 4.1), γM2 (ANB)
K_B, G_B = 100.0, 9.81                    # la règle du bureau : k = 100 kg/(mm·cm), g = 9,81 N/kg (cahier § 6, ligne 2)
LIM_C = FU / (BW * GM2)                   # 360 N/mm² : le critère combiné (§4.5.3.2(6))
LIM_PERP = 0.9 * FU / GM2                 # 259,2 N/mm² : le plafond de σ⊥, en traction
FVW = FU / (S3 * BW * GM2)                # f_vw,d = 207,846 N/mm² (§4.5.3.3)
ADM_B = K_B * G_B / 10.0                  # 98,1 N/mm² : k·g/10
R_CHS = 88.9 / 2.0                        # le rayon de racine du CHS 88,9 (cahier § 2 : 44,45 mm)

# Gauss-Legendre à 5 points : exact jusqu'au degré 9 (un segment : q affine, (P − G) × q quadratique)
GL5 = ((-0.9061798459386640, 0.2369268850561891), (-0.5384693101056831, 0.4786286704993665), (0.0, 0.5688888888888889),
       (0.5384693101056831, 0.4786286704993665), (0.9061798459386640, 0.2369268850561891))


class Seg:
    """Un segment de gorge a, de p1 à p2 ; ``bouts`` : chaque bout raccourci de a (une passe ouverte, à ses bouts libres)."""
    est_arc = False

    def __init__(self, p1, p2, a, cote=1, bouts=(True, True), nom=""):
        self.nom, self.a, self.cote = nom, float(a), int(cote)
        x1, y1, x2, y2 = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
        L = math.hypot(x2 - x1, y2 - y1)
        self.L_depose = L
        self.ex, self.ey = (x2 - x1) / L, (y2 - y1) / L
        d1, d2 = (self.a if bouts[0] else 0.0), (self.a if bouts[1] else 0.0)
        self.L_eff = max(0.0, L - d1 - d2)
        self.q1 = (x1 + d1 * self.ex, y1 + d1 * self.ey)
        self.q2 = (x2 - d2 * self.ex, y2 - d2 * self.ey)

    def point(self, t):
        return (self.q1[0] + t * (self.q2[0] - self.q1[0]), self.q1[1] + t * (self.q2[1] - self.q1[1]))

    def tangente(self, t):
        return (self.ex, self.ey)

    def integrales(self, xG=0.0, yG=0.0):
        """∫ds, ∫X ds, ∫Y ds, ∫X² ds, ∫Y² ds, ∫XY ds sur la longueur efficace (sans le poids a)."""
        L = self.L_eff
        x1, y1, x2, y2 = self.q1[0] - xG, self.q1[1] - yG, self.q2[0] - xG, self.q2[1] - yG
        return {"L": L, "X": L * (x1 + x2) / 2, "Y": L * (y1 + y2) / 2, "XX": L * (x1 * x1 + x1 * x2 + x2 * x2) / 3,
                "YY": L * (y1 * y1 + y1 * y2 + y2 * y2) / 3, "XY": L * (2 * x1 * y1 + x1 * y2 + x2 * y1 + 2 * x2 * y2) / 6}


class Arc:
    """Un arc de centre c, de rayon r, de ang1 à ang2 (degrés, sens trigonométrique ; ang2 < ang1 : à travers 0°) ;
    360° : un cercle fermé, sans bout ; chaque bout raccourci de a/r en angle."""
    est_arc = True

    def __init__(self, c, r, ang1, ang2, a, cote=1, bouts=(True, True), nom=""):
        self.nom, self.a, self.cote = nom, float(a), int(cote)
        self.cx, self.cy, self.r = float(c[0]), float(c[1]), float(r)
        tot = float(ang2) - float(ang1)
        if tot <= 0.0:
            tot += 360.0
        self.ferme = tot >= 360.0 - 1e-12
        if self.ferme:
            tot, bouts = 360.0, (False, False)
        f1 = math.radians(float(ang1))
        f2 = f1 + math.radians(tot)
        self.L_depose = self.r * math.radians(tot)
        d1, d2 = (self.a / self.r if bouts[0] else 0.0), (self.a / self.r if bouts[1] else 0.0)
        self.phi1, self.phi2 = f1 + d1, f2 - d2
        self.L_eff = max(0.0, self.r * (self.phi2 - self.phi1))

    def phi(self, t):
        return self.phi1 + t * (self.phi2 - self.phi1)

    def point(self, t):
        f = self.phi(t)
        return (self.cx + self.r * math.cos(f), self.cy + self.r * math.sin(f))

    def tangente(self, t):
        f = self.phi(t)
        return (-math.sin(f), math.cos(f))

    def integrales(self, xG=0.0, yG=0.0):
        r, cx, cy, f1, f2 = self.r, self.cx - xG, self.cy - yG, self.phi1, self.phi2
        D = f2 - f1
        s1, s2, c1, c2 = math.sin(f1), math.sin(f2), math.cos(f1), math.cos(f2)
        S2d = (math.sin(2 * f2) - math.sin(2 * f1)) / 4.0
        return {"L": r * D, "X": r * (cx * D + r * (s2 - s1)), "Y": r * (cy * D - r * (c2 - c1)),
                "XX": r * (cx * cx * D + 2 * cx * r * (s2 - s1) + r * r * (D / 2 + S2d)),
                "YY": r * (cy * cy * D - 2 * cy * r * (c2 - c1) + r * r * (D / 2 - S2d)),
                "XY": r * (cx * cy * D - cx * r * (c2 - c1) + cy * r * (s2 - s1) + r * r * (s2 * s2 - s1 * s1) / 2)}


def proprietes(els):
    els = [e for e in els if e.L_eff > 0]
    A = sum(e.a * e.integrales()["L"] for e in els)
    xG = sum(e.a * e.integrales()["X"] for e in els) / A
    yG = sum(e.a * e.integrales()["Y"] for e in els) / A
    Ix = sum(e.a * e.integrales(xG, yG)["YY"] for e in els)
    Iy = sum(e.a * e.integrales(xG, yG)["XX"] for e in els)
    Ixy = sum(e.a * e.integrales(xG, yG)["XY"] for e in els)
    return {"A": A, "xG": xG, "yG": yG, "Ix": Ix, "Iy": Iy, "Ixy": Ixy, "J": Ix + Iy, "L_eff": sum(e.L_eff for e in els)}


def croix(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def transport(F, M_R, R, G):
    """M_G = M_R + (R − G) × F (N·mm), G dans le plan de joint (z = 0)."""
    t = croix((R[0] - G[0], R[1] - G[1], R[2]), F)
    return (M_R[0] + t[0], M_R[1] + t[1], M_R[2] + t[2])


def gorge(q, a, e_a, cote):
    """σ⊥, τ⊥, τ∥ (N/mm²) d'un flux q (N/mm) sur un cordon d'angle (fig. 4.5), la pièce rapportée côté +z et à gauche du
    parcours pour côté = +1."""
    nL = (-e_a[1], e_a[0], 0.0)
    uA = (-cote * nL[0], -cote * nL[1], 0.0)
    nt = (-uA[0] / S2, -uA[1] / S2, 1.0 / S2)
    tp = (uA[0] / S2, uA[1] / S2, 1.0 / S2)
    return ((q[0] * nt[0] + q[1] * nt[1] + q[2] * nt[2]) / a, (q[0] * tp[0] + q[1] * tp[1] + q[2] * tp[2]) / a,
            (q[0] * e_a[0] + q[1] * e_a[1]) / a)


class Repartition:
    """Le champ élastique d'un groupe sous un torseur : F (N), M_R (N·mm) au point R, ou M_G déjà réduit en G."""

    def __init__(self, els, F, M_R=(0.0, 0.0, 0.0), R=(0.0, 0.0, 0.0), M_G=None):
        self.els = [e for e in els if e.L_eff > 0]
        self.pr = pr = proprietes(self.els)
        self.F = tuple(float(v) for v in F)
        self.MG = tuple(float(v) for v in M_G) if M_G is not None else transport(self.F, M_R, R, (pr["xG"], pr["yG"]))
        Mx, My, Mz = self.MG
        Ix, Iy, Ixy = pr["Ix"], pr["Iy"], pr["Ixy"]
        det = Ix * Iy - Ixy * Ixy
        self.refus = None
        if det > 1e-12 * (Ix + Iy) ** 2:
            self.b = (-My * Ix - Ixy * Mx) / det
            self.c = (Iy * Mx + Ixy * My) / det
        else:
            # rang 1 : [[I_y, I_xy], [I_xy, I_x]] = λ·u·uᵀ, u la direction de la ligne des gorges ; le second membre
            # (−M_y ; M_x) n'a de solution que selon u — l'autre part est le moment AUTOUR de la ligne (M·u), refusé
            lam = Ix + Iy
            u = (Iy, Ixy) if Iy >= Ix else (Ixy, Ix)
            n = math.hypot(u[0], u[1])
            u = (u[0] / n, u[1] / n)
            comp = -My * u[0] + Mx * u[1]
            m_axe = Mx * u[0] + My * u[1]
            if abs(m_axe) > 1e-9 * max(1.0, math.hypot(Mx, My)):
                self.refus = {"direction": u if (u[0] > 0 or (u[0] == 0 and u[1] > 0)) else (-u[0], -u[1]), "M_axe": m_axe}
            self.b, self.c = comp * u[0] / lam, comp * u[1] / lam
        self.m = Mz / pr["J"] if pr["J"] > 0 else 0.0
        if Mz != 0.0 and pr["J"] <= 0.0:
            self.refus = {"direction": (0.0, 0.0, 1.0), "M_axe": Mz}

    def q_direct(self, a):
        return (a * self.F[0] / self.pr["A"], a * self.F[1] / self.pr["A"], a * self.F[2] / self.pr["A"])

    def q(self, P, a):
        X, Y = P[0] - self.pr["xG"], P[1] - self.pr["yG"]
        d = self.q_direct(a)
        return (d[0] - a * self.m * Y, d[1] + a * self.m * X, d[2] + a * (self.b * X + self.c * Y))

    def etat(self, el, t):
        P = el.point(t)
        q = self.q(P, el.a)
        sp, tp, tl = gorge(q, el.a, el.tangente(t), el.cote)
        return {"el": el.nom, "t": t, "P": P, "q": q, "qn": math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2), "sp": sp, "tp": tp,
                "tl": tl, "a": el.a}

    def bilan(self, panneaux_arc=64):
        """(∫q ds ; ∫(P − G) × q ds) du groupe et de chaque cordon, par Gauss-Legendre (pas les formes fermées)."""
        Ft, Mt, par = [0.0] * 3, [0.0] * 3, []
        gx, gy = self.pr["xG"], self.pr["yG"]
        for el in self.els:
            Fi, Mi = [0.0] * 3, [0.0] * 3
            n = panneaux_arc if el.est_arc else 1
            for k in range(n):
                t0, t1 = k / n, (k + 1) / n
                for xi, w in GL5:
                    t = (t0 + t1) / 2 + (t1 - t0) / 2 * xi
                    ds = el.L_eff * (t1 - t0) / 2 * w
                    P = el.point(t)
                    q = self.q(P, el.a)
                    X, Y = P[0] - gx, P[1] - gy
                    for i in range(3):
                        Fi[i] += q[i] * ds
                    Mi[0] += Y * q[2] * ds
                    Mi[1] += -X * q[2] * ds
                    Mi[2] += (X * q[1] - Y * q[0]) * ds
            par.append((Fi, Mi))
            for i in range(3):
                Ft[i] += Fi[i]
                Mt[i] += Mi[i]
        return Ft, Mt, par


def eta_dir(e, plafond_abs=False):
    """§4.5.3.2(6) : max(σ_c/(f_u/(β_w·γM2)) ; σ⊥⁺/(0,9·f_u/γM2)) — σ⊥⁺ = max(σ⊥ ; 0) (EC3), |σ⊥| (convention interne)."""
    sc = math.sqrt(e["sp"] ** 2 + 3.0 * (e["tp"] ** 2 + e["tl"] ** 2))
    return max(sc / LIM_C, (abs(e["sp"]) if plafond_abs else max(e["sp"], 0.0)) / LIM_PERP)


def eta_simp(e):
    return e["qn"] / (FVW * e["a"])


def eta_bur(e):
    return e["qn"] / (ADM_B * e["a"])


def maximum(rep, critere, n_arc=2000):
    """(le plus grand taux, l'état de son point) : les bouts et 49 points d'un segment ; un arc, 2 001 points puis une
    section d'or autour des six meilleurs (le repère de gorge tourne)."""
    best = None
    for el in rep.els:
        ts = [i / n_arc for i in range(n_arc + 1)] if el.est_arc else [i / 50 for i in range(51)]
        vals = sorted(((critere(rep.etat(el, t)), t) for t in ts), reverse=True)
        cands = [vals[0]]
        if el.est_arc:
            g = (math.sqrt(5.0) - 1.0) / 2.0
            for _, t in vals[:6]:
                lo, hi = max(0.0, t - 1.0 / n_arc), min(1.0, t + 1.0 / n_arc)
                x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
                f1, f2 = critere(rep.etat(el, x1)), critere(rep.etat(el, x2))
                for _ in range(80):
                    if f1 > f2:
                        hi, x2, f2 = x2, x1, f1
                        x1 = hi - g * (hi - lo)
                        f1 = critere(rep.etat(el, x1))
                    else:
                        lo, x1, f1 = x1, x2, f2
                        x2 = lo + g * (hi - lo)
                        f2 = critere(rep.etat(el, x2))
                cands.append((critere(rep.etat(el, (lo + hi) / 2)), (lo + hi) / 2))
        v, t = max(cands)
        if best is None or v > best[0]:
            best = (v, el, t)
    return best[0], rep.etat(best[1], best[2])


def _arrondi(x, nd):
    """x arrondi à nd décimales, demi vers l'extérieur."""
    d = Decimal(repr(abs(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return float(d) if x >= 0 else -float(d)


def texte_publie(eta):
    """L'écriture publiée d'un taux (cahier § 2) : une décimale ; deux si l'arrondi à une décimale cachait le franchissement
    de 100 % ; le côté de 100 % sinon."""
    x = 100.0 * eta
    for nd in (1, 2):
        s = _arrondi(x, nd)
        if (s > 100.0) == (x > 100.0) and not (s == 100.0 and x != 100.0):
            return f"{s:.{nd}f}".replace(".", ",") + " %"
    return ("> " if x > 100.0 else "< ") + "100,00 %"


# ====================================================================== la géométrie (une donnée) et le moteur
Z8 = {"N": 0.0, "Vx": 0.0, "Vy": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
Z6 = {"N": 0.0, "Vz": 0.0, "Vy": 0.0, "My": 0.0, "Mz": 0.0, "T": 0.0}


def seg(nom, p1, p2, a, cote, **v2):
    return dict({"type": "segment", "nom": nom, "x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]), "y2": float(p2[1]),
                 "a": float(a), "cote": int(cote)}, **v2)


def arc(nom, c, r, ang1, ang2, a, cote=1, **v2):
    return dict({"type": "arc", "nom": nom, "xc": float(c[0]), "yc": float(c[1]), "r": float(r), "ang1": float(ang1),
                 "ang2": None if ang2 is None else float(ang2), "a": float(a), "cote": int(cote)}, **v2)


def oracle_de(el, bouts=(True, True)):
    """La traduction ORACLE d'un élément (sa passe à lui seul, sauf ``bouts``) ; un arc saisi par balayage signé négatif
    (sens horaire) est le même arc parcouru dans le sens trigonométrique, côté inversé."""
    if el["type"] == "segment":
        return Seg((el["x1"], el["y1"]), (el["x2"], el["y2"]), el["a"], el["cote"], bouts, el["nom"])
    if el.get("balayage"):
        b = float(el["balayage"])
        if b < 0:
            return Arc((el["xc"], el["yc"]), el["r"], el["ang1"] + b, el["ang1"], el["a"], -el["cote"], bouts, el["nom"])
        return Arc((el["xc"], el["yc"]), el["r"], el["ang1"], el["ang1"] + b, el["a"], el["cote"], bouts, el["nom"])
    return Arc((el["xc"], el["yc"]), el["r"], el["ang1"], el["ang2"], el["a"], el["cote"], bouts, el["nom"])


def oracles(els):
    return [oracle_de(e) for e in els if e.get("actif", True) is not False]


def cas8(els, efforts=None, ec="simplifiee", mode=None, plafond=None, **params):
    c = ET.nouveau_cas("C8")
    c["params"]["elements"] = copy.deepcopy(els)
    c["params"].update(dict({"xR": 0.0, "yR": 0.0, "zR": 0.0}, **params))
    c["efforts"] = dict(Z8, **(efforts or {}))
    c["methode"]["ec"] = ec
    if mode:
        c["methode"]["mode"] = mode
    if plafond is not None:
        c["methode"]["plafond_compression"] = plafond
    return c


def cas6(params, efforts=None, ec="simplifiee"):
    c = ET.nouveau_cas("C6")
    c["params"].update(params)
    c["efforts"] = dict(Z6, **(efforts or {}))
    c["methode"]["ec"] = ec
    return c


def critique(r, x, y, tol=1e-6):
    """Le point critique du moteur (ex æquo compris) au point (x ; y), ou {}."""
    return next((c for c in r.get("critiques") or [] if abs(c["point"][0] - x) <= tol and abs(c["point"][1] - y) <= tol), {})


def point(r, x, y, tol=1e-6):
    """Le point vérifié du moteur au point (x ; y), ou {}."""
    return next((p for p in r.get("points") or [] if abs(p["point"][0] - x) <= tol and abs(p["point"][1] - y) <= tol), {})


# ====================================================================== le tableau
def _n(x):
    if x is None:
        return "—"
    if isinstance(x, (bool, str)):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:.10g}"
    if isinstance(x, (list, tuple)):
        return "(" + " ; ".join(_n(v) for v in x) + ")"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k} {_n(v)}" for k, v in list(x.items())[:3]) + ("…}" if len(x) > 3 else "}")
    return str(x)


def comparer(cas, grandeur, attendu, obtenu, tol=TOL_SEG, abs_=None, cahier=None):
    """Une ligne chiffrée : ``attendu`` l'oracle, ``obtenu`` le moteur ; écart relatif (≤ ``tol``) ou absolu (≤ ``abs_``,
    une grandeur théoriquement nulle). ``cahier`` = (valeur publiée, décimales) : l'oracle doit l'arrondir au même chiffre."""
    try:
        ob = float(obtenu)
    except (TypeError, ValueError):
        ob = None
    if ob is None or not math.isfinite(ob):
        ec, ok = math.inf, False
    elif abs_ is not None:
        ec = abs(ob - attendu)
        ok = ec <= abs_
    else:
        ec = abs(ob - attendu) / abs(attendu)
        ok = ec <= tol
    ok_c, txt_c = True, "—"
    if cahier is not None:
        v, nd = cahier
        ok_c = abs(attendu - v) <= 0.5 * 10.0 ** (-nd) * (1.0 + 1e-9) + 1e-12 * abs(v)
        txt_c = f"{v:.{nd}f}" + ("" if ok_c else " (≠ oracle)")
    borne = f"≤ {abs_:.0e} abs." if abs_ is not None else f"≤ {tol:.0e}"
    statut = "OK" if ok and ok_c else "ÉCART"
    TABLE.append([cas, grandeur, txt_c, _n(attendu), _n(ob), ("∞" if ec == math.inf else f"{ec:.1e}") + f" ({borne})", statut])
    chk(f"{cas} · {grandeur}", ok and ok_c, f"attendu {attendu!r}, obtenu {obtenu!r}, écart {ec:.2e}, cahier {txt_c}")


def constater(cas, grandeur, attendu, obtenu, ok=None):
    """Une ligne qualitative : un statut, un texte publié, un refus, une égalité au bit près."""
    ok = (attendu == obtenu) if ok is None else bool(ok)
    TABLE.append([cas, grandeur, "—", _n(attendu), _n(obtenu), "—", "OK" if ok else "ÉCART"])
    chk(f"{cas} · {grandeur}", ok, f"attendu {attendu!r}, obtenu {obtenu!r}")


def texte_pdf(cas):
    """Le texte de la note d'un cas (NA4 4/7, le test SUIT la note A3 : la garde, puis les pages du cas — avant, la feuille
    A4 était la page 1), les blancs réduits à une espace."""
    e = ET.nouvel_etat()
    e["cas"], e["actif"] = [copy.deepcopy(cas)], 0
    with pymupdf.open(stream=NT.generer_note(e, e["cas"][0]), filetype="pdf") as d:
        return " ".join(" ".join(p.get_text() for p in d).split())


def html_ecran(cas):
    e = S.nouvel_etat()
    e["cas"], e["actif"] = [copy.deepcopy(cas)], 0
    r = S.resultat(S.normaliser(e))
    return r["resultat"] + r["volets"]


def publie(texte, taux_txt):
    """Le taux publié (« 32,3 % ») dans un texte d'écran ou de PDF, l'espace avant % normale, fine ou insécable ; un nombre
    entier, pas la fin d'un autre (« 199,3 % » ne publie pas « 99,3 % »)."""
    return re.search(r"(?<![\d,])" + re.escape(taux_txt.replace(" %", "")) + r"\s?%", texte) is not None


# ====================================================================== 1. le C du bureau
print("=== 1. Le C du bureau, un plat : R = (0 ; 0 ; 0), V_y = −32,5 kN, a = 10, S235, chaque passe raccourcie de a ===")
L1 = "1 C du bureau"
C_BUREAU = [seg("haut", (260, 100), (410, 100), 10, -1), seg("verticale", (410, -100), (410, 100), 10, 1),
            seg("bas", (260, -100), (410, -100), 10, 1)]
o1 = Repartition(oracles(C_BUREAU), F=(0.0, -32.5e3, 0.0))
r1 = ET.verifier(cas8(C_BUREAU, {"Vy": -32.5}))
p1 = r1["proprietes"]
comparer(L1, "L_eff = 130 + 180 + 130 (mm)", o1.pr["L_eff"], p1["l_total"], cahier=(440, 0))
comparer(L1, "L_eff de la verticale (mm)", o1.els[1].L_eff, r1["elements"][1]["l_eff"], cahier=(180, 0))
comparer(L1, "A (mm²)", o1.pr["A"], p1["A_w"], cahier=(4400, 0))
comparer(L1, "x_G (mm)", o1.pr["xG"], p1["xG"], cahier=(365.6818, 4))
comparer(L1, "y_G (mm)", 0.0, p1["yG"], abs_=1e-9)
comparer(L1, "J (mm⁴)", o1.pr["J"], p1["J"], cahier=(40504621, 0))
comparer(L1, "M_z,G = M_R + (R − G) × F (kN·m)", o1.MG[2] / 1e6, r1["torseur"]["M_G"][2] / 1e6, cahier=(11.88466, 5))
for nom, el, y, sgn in (("haute", o1.els[0], 100.0, -1.0), ("basse", o1.els[2], -100.0, 1.0)):
    eo, ce = o1.etat(el, 0.0), critique(r1, 270.0, y)
    comparer(L1, f"pointe libre {nom} (270 ; {y:+.0f}) : q_x (N/mm)", eo["q"][0], (ce.get("q") or [None])[0], cahier=(sgn * 293.415, 3))
    comparer(L1, f"pointe libre {nom} : q_y (N/mm)", eo["q"][1], (ce.get("q") or [None, None])[1], cahier=(-354.608, 3))
    comparer(L1, f"pointe libre {nom} : ‖q‖ (N/mm)", eo["qn"], ce.get("q_n"), cahier=(460.260, 3))
    comparer(L1, f"pointe libre {nom} : q direct y = a·F_y/A (N/mm)", o1.q_direct(10.0)[1], (ce.get("q_direct") or [0, None])[1])
    comparer(L1, f"pointe libre {nom} : q moment x (N/mm)", eo["q"][0] - o1.q_direct(10.0)[0], (ce.get("q_moment") or [None])[0])
    comparer(L1, f"pointe libre {nom} : σ⊥ (N/mm², signé)", eo["sp"], ce.get("sigma_perp"))
    comparer(L1, f"pointe libre {nom} : τ∥ (N/mm², signé)", eo["tl"], ce.get("tau_par"))
constater(L1, "points critiques ex æquo : les deux pointes libres", [(270.0, -100.0), (270.0, 100.0)],
          sorted((c["point"][0], c["point"][1]) for c in r1["critiques"]))
eta1_s, eta1_d = maximum(o1, eta_simp)[0], maximum(o1, eta_dir)[0]
comparer(L1, "η simplifiée (%)", 100 * eta1_s, 100 * r1["taux_max"], cahier=(22.144, 3))
comparer(L1, "η directionnelle (%)", 100 * eta1_d, 100 * r1["comparaison"]["directionnelle"], cahier=(19.833, 3))
# le même C par le gabarit C4 (« Gousset en torsion produit déjà un C », cahier § 1) : son repère commence à x = 260
c4 = ET.nouveau_cas("C4")
c4["params"].update({"bx": 150.0, "by": 200.0, "cotes": ["droite", "haut", "bas"], "a": 10.0, "xV": -260.0, "yV": 100.0})
c4["efforts"] = {"V": 32.5, "H": 0.0, "N": 0.0}
c4["methode"]["ec"] = "simplifiee"
r1g = ET.verifier(c4)
comparer(L1, "C4 (gousset) : x_G + 260 (mm)", o1.pr["xG"], r1g["proprietes"]["xG"] + 260.0)
comparer(L1, "C4 (gousset) : J (mm⁴)", o1.pr["J"], r1g["proprietes"]["J"])
comparer(L1, "C4 (gousset) : η simplifiée (%)", 100 * eta1_s, 100 * r1g["taux_max"])
comparer(L1, "C4 (gousset) : η directionnelle (%)", 100 * eta1_d, 100 * r1g["comparaison"]["directionnelle"])
# le détail « une passe continue autour des angles » (choix explicite ; le défaut, trois passes, est celui de la note du
# bureau) : seuls les deux bouts libres sont raccourcis
C_PASSE = [dict(e, passe="C") for e in C_BUREAU]
o1p = Repartition([Seg((260, 100), (410, 100), 10, -1, (True, False)), Seg((410, -100), (410, 100), 10, 1, (False, False)),
                   Seg((260, -100), (410, -100), 10, 1, (True, False))], F=(0.0, -32.5e3, 0.0))
r1p = ET.verifier(cas8(C_PASSE, {"Vy": -32.5}))
comparer(L1, "une passe continue : L_eff = 140 + 200 + 140 (mm)", o1p.pr["L_eff"], r1p["proprietes"]["l_total"], cahier=(480, 0))
comparer(L1, "une passe continue : η simplifiée (%)", 100 * maximum(o1p, eta_simp)[0], 100 * r1p["taux_max"])
# le même torseur saisi déjà réduit en G (une saisie distincte d'une charge en un point, cahier § 4) : mêmes taux
r1G = ET.verifier(cas8(C_BUREAU, {"Vy": -32.5, "Mz": o1.MG[2] / 1e6}, efforts_en="G"))
comparer(L1, "le torseur saisi en G (V_y −32,5 kN, M_z,G +11,88466 kN·m) : η simplifiée (%)", 100 * eta1_s, 100 * r1G["taux_max"])
comparer(L1, "le torseur saisi en G : aucun transport, ‖(R − G) × F‖ (N·mm)", 0.0,
         math.sqrt(sum(x * x for x in r1G["torseur"]["transport"])), abs_=1e-6)

# ====================================================================== 2. simplifiée près de 100 %, bureau, ELU / ELS
print("\n=== 2. Même C, méthode simplifiée sous V_y seul ; la règle du bureau ; le changement de critère ===")
L2 = "2 C simplifiée"
for V, cah, st in ((-146.5, 99.820, ET.CONFORME), (-147.0, 100.160, ET.NON_CONFORME)):
    eo = maximum(Repartition(oracles(C_BUREAU), F=(0.0, V * 1e3, 0.0)), eta_simp)[0]
    r = ET.verifier(cas8(C_BUREAU, {"Vy": V}))
    comparer(L2, f"V_y = {V:g} kN : η simplifiée (%)", 100 * eo, 100 * r["taux_max"], cahier=(cah, 3))
    constater(L2, f"V_y = {V:g} kN : statut (valeur brute)", st, r["statut"])
    constater(L2, f"V_y = {V:g} kN : taux publié (écran, ◉, PDF)", texte_publie(eo), r["taux_texte"])
cb = cas8(C_BUREAU, {"Vy": -32.5}, mode="els")
rb = ET.verifier(cb)
eta_b = maximum(o1, eta_bur)[0]
comparer(L2, "règle du bureau (ELS), service −32,5 kN, k 100, g 9,81 : η (%)", 100 * eta_b, 100 * rb["taux_max"], cahier=(46.92, 2))
constater(L2, "règle du bureau : statut", ET.CONFORME, rb["statut"])
c = cas8(C_BUREAU, {"Vy": -32.5})
t_elu = ET.verifier(c)["taux_max"]
c["methode"]["mode"] = "els"
t_els = ET.verifier(c)["taux_max"]
c["methode"]["mode"] = "eurocode"
t_elu2 = ET.verifier(c)["taux_max"]
comparer(L2, "changement de critère ELU → ELS : η du bureau (%)", 100 * eta_b, 100 * t_els)
comparer(L2, "… puis ELS → ELU : η simplifiée retrouvée (%)", 100 * eta1_s, 100 * t_elu2)
constater(L2, "… au bit près du premier calcul", True, t_elu == t_elu2)
V100 = 32.5 / eta1_s                     # la charge (kN) qui donne exactement 100 % (oracle : le flux est linéaire)
for k, st, lib in ((0.9996, ET.CONFORME, "CONFORME"), (1.0004, ET.NON_CONFORME, "NON CONFORME")):
    ck = cas8(C_BUREAU, {"Vy": -V100 * k})
    r = ET.verifier(ck)
    txt = texte_publie(k)
    comparer(L2, f"près du seuil, V_y = {-V100 * k:.4f} kN : η (%)", 100 * k, 100 * r["taux_max"])
    constater(L2, f"près du seuil, η {100 * k:.2f} % : taux publié à deux décimales", txt, r["taux_texte"],
              ok=r["taux_texte"] == txt == ("99,96 %" if k < 1 else "100,04 %"))
    constater(L2, f"près du seuil, η {100 * k:.2f} % : statut (valeur brute)", st, r["statut"])
    pdf = texte_pdf(ck)
    # (le PDF écrit « NON CONFORME » : « CONFORME » seul doit être un mot entier)
    constater(L2, f"près du seuil, η {100 * k:.2f} % : le PDF publie le même taux et le même verdict", (txt, lib),
              (txt if publie(pdf, txt) else "absent", lib if re.search(r"(?<![A-Z] )\b" + lib + r"\b", pdf.split("η max")[0]) else "absent"))
    constater(L2, f"près du seuil, η {100 * k:.2f} % : l'écran publie le même taux", txt, txt if publie(html_ecran(ck), txt) else "absent")

# ====================================================================== 3. le C synthétique
print("\n=== 3. C synthétique b = 100, h = 200, a = 5, R = 0, V_y = −50 kN, M_z,R = +5 kN·m (directionnelle) ===")
L3 = "3 C synthétique"
C_SYN = [seg("verticale", (50, -100), (50, 100), 5, 1), seg("haut", (-50, 100), (50, 100), 5, -1),
         seg("bas", (-50, -100), (50, -100), 5, 1)]
o3 = Repartition(oracles(C_SYN), F=(0.0, -50e3, 0.0), M_R=(0.0, 0.0, 5e6))
c3 = cas8(C_SYN, {"Vy": -50, "Mz": 5}, ec="directionnelle")
r3 = ET.verifier(c3)
p3 = r3["proprietes"]
comparer(L3, "A (mm²)", o3.pr["A"], p3["A_w"], cahier=(1850, 0))
comparer(L3, "x_G (mm)", o3.pr["xG"], p3["xG"], cahier=(25.6757, 4))
comparer(L3, "M_z,G (kN·m)", o3.MG[2] / 1e6, r3["torseur"]["M_G"][2] / 1e6, cahier=(6.28378, 5))
comparer(L3, "J (mm⁴)", o3.pr["J"], p3["J"], cahier=(13620822, 0))
comparer(L3, "I_x (mm⁴)", o3.pr["Ix"], p3["Ix"])
comparer(L3, "I_y (mm⁴)", o3.pr["Iy"], p3["Iy"])
for nom, el, y, sgn in (("basse gauche", o3.els[2], -100.0, 1.0), ("haute gauche", o3.els[1], 100.0, -1.0)):
    eo, ce = o3.etat(el, 0.0), critique(r3, -45.0, y)
    comparer(L3, f"pointe {nom} (−45 ; {y:+.0f}) : q_x (N/mm, signé)", eo["q"][0], (ce.get("q") or [None])[0], cahier=(sgn * 230.67, 2))
    comparer(L3, f"pointe {nom} : q_y (N/mm, signé)", eo["q"][1], (ce.get("q") or [None, None])[1], cahier=(-298.16, 2))
    comparer(L3, f"pointe {nom} : q_z (N/mm)", 0.0, (ce.get("q") or [None, None, None])[2], abs_=1e-9)
    comparer(L3, f"pointe {nom} : ‖q‖ (N/mm)", eo["qn"], ce.get("q_n"), cahier=(376.97, 2))
eta3 = maximum(o3, eta_dir)[0]
comparer(L3, "η directionnelle (%)", 100 * eta3, 100 * r3["taux_max"], cahier=(32.27, 2))
constater(L3, "points critiques ex æquo : les deux pointes gauches", [(-45.0, -100.0), (-45.0, 100.0)],
          sorted((c["point"][0], c["point"][1]) for c in r3["critiques"]))
pdf3, ecr3 = texte_pdf(c3), html_ecran(c3)
constater(L3, "PDF : le taux publié", texte_publie(eta3), texte_publie(eta3) if publie(pdf3, texte_publie(eta3)) else "absent")
# (07/12/2026, RS5 — suit la note « à la main » : les efforts s'écrivent une fois, dans la phrase qui la titre — « Vy −50 », le vrai
#  signe moins ; avant, « V_y = −50,0 kN » dans une ligne d'efforts)
constater(L3, "PDF : V_y signé (−50 kN, dans la phrase du titre)", "signé", "signé" if re.search(r"Vy −50\b", pdf3) else "sans signe")
constater(L3, "écran : le taux publié", texte_publie(eta3), texte_publie(eta3) if publie(ecr3, texte_publie(eta3)) else "absent")
# (26/12/2026, réunion de l'étape 5 — la suite SUIT : un effort SAISI s'écrit comme son champ, « V_y = −50 kN » (E3) ; avant, « −50,0 »)
constater(L3, "écran : V_y signé", "signé", "signé" if re.search(r"V<sub>y</sub></span> <span class=\"eg\"><span class=\"eq\">=</span> <span class=\"r\">−50 kN<", ecr3) else "sans signe")

# ====================================================================== 4. rotation + translation ; flexion biaxiale
print("\n=== 4. Rotation rigide de 30° (C, charges, R) et translation (+1 000 ; −500) ; flexion biaxiale à gorges inégales ===")
L4 = "4 C tourné"
ANG = math.radians(30.0)


def rot(p):
    return (p[0] * math.cos(ANG) - p[1] * math.sin(ANG), p[0] * math.sin(ANG) + p[1] * math.cos(ANG))


def T(p):
    q = rot(p)
    return (q[0] + 1000.0, q[1] - 500.0)


C_ROT = []
for e in C_SYN:
    (x1, y1), (x2, y2) = T((e["x1"], e["y1"])), T((e["x2"], e["y2"]))
    C_ROT.append(dict(e, x1=x1, y1=y1, x2=x2, y2=y2))
F4 = rot((0.0, -50e3))
r4 = ET.verifier(cas8(C_ROT, {"Vx": F4[0] / 1e3, "Vy": F4[1] / 1e3, "Mz": 5}, ec="directionnelle", xR=1000.0, yR=-500.0))
o4 = Repartition(oracles(C_ROT), F=(F4[0], F4[1], 0.0), M_R=(0.0, 0.0, 5e6), R=(1000.0, -500.0, 0.0))
G4 = T((o3.pr["xG"], o3.pr["yG"]))
comparer(L4, "J (mm⁴) = celui du C d'origine", o3.pr["J"], r4["proprietes"]["J"])
comparer(L4, "x_G = T(G) (mm)", G4[0], r4["proprietes"]["xG"])
comparer(L4, "y_G = T(G) (mm)", G4[1], r4["proprietes"]["yG"])
comparer(L4, "I_xy (mm⁴, non nul)", o4.pr["Ixy"], r4["proprietes"]["Ixy"])
qb = o3.etat(o3.els[2], 0.0)["q"]
qr = rot(qb)
Pb = T((-45.0, -100.0))
ce = critique(r4, Pb[0], Pb[1])
comparer(L4, "q_x à la pointe basse gauche = q tourné de 30° (N/mm)", qr[0], (ce.get("q") or [None])[0])
comparer(L4, "q_y à la pointe basse gauche = q tourné de 30° (N/mm)", qr[1], (ce.get("q") or [None, None])[1])
comparer(L4, "‖q‖ identique (N/mm)", math.hypot(qb[0], qb[1]), ce.get("q_n"))
comparer(L4, "η directionnelle identique (%)", 100 * eta3, 100 * r4["taux_max"])
comparer(L4, "η simplifiée identique (%)", 100 * maximum(o3, eta_simp)[0], 100 * r4["comparaison"]["simplifiee"])
comparer(L4, "η du bureau identique (%)", 100 * maximum(o3, eta_bur)[0], 100 * r4["comparaison"]["bureau"])

L4b = "4b biaxial"
C_4B = [dict(C_ROT[0], a=8.0), dict(C_ROT[1], a=5.0), dict(C_ROT[2], a=6.0)]
F4b, M4b, R4b = (12e3, -45e3, 20e3), (3e6, -2e6, 5e6), (1000.0, -500.0, 40.0)
o4b = Repartition(oracles(C_4B), F=F4b, M_R=M4b, R=R4b)
r4b = ET.verifier(cas8(C_4B, {"Vx": 12, "Vy": -45, "N": 20, "Mx": 3, "My": -2, "Mz": 5}, ec="directionnelle", xR=1000.0, yR=-500.0,
                       zR=40.0))
p4b = r4b["proprietes"]
for k, k2 in (("A", "A_w"), ("xG", "xG"), ("yG", "yG"), ("Ix", "Ix"), ("Iy", "Iy"), ("Ixy", "Ixy"), ("J", "J")):
    comparer(L4b, f"{k} (gorges 8 / 5 / 6, sans symétrie)", o4b.pr[k], p4b[k2])
for i, nom in enumerate(("M_x,G", "M_y,G", "M_z,G")):
    comparer(L4b, f"{nom} = M_R + (R − G) × F, R à z = 40 (N·mm)", o4b.MG[i], r4b["torseur"]["M_G"][i])
comparer(L4b, "b de s = F_z/A + b·X + c·Y (N/mm³)", o4b.b, (r4b["hors_plan"] or {}).get("b"))
comparer(L4b, "c de s = F_z/A + b·X + c·Y (N/mm³)", o4b.c, (r4b["hors_plan"] or {}).get("c"))
Fi, Mi, par = o4b.bilan()
nF, nM = math.sqrt(sum(v * v for v in F4b)), math.sqrt(sum(v * v for v in o4b.MG))
bl = r4b["bilans"]
for i, nom in enumerate(("x", "y", "z")):
    comparer(L4b, f"bilan ∫q_{nom} ds = F_{nom} (N ; écart / ‖F‖)", F4b[i] / nF, bl["F_integre"][i] / nF, abs_=1e-9)
for i, nom in enumerate(("x", "y", "z")):
    comparer(L4b, f"bilan ∫(P − G) × q ds = M_{nom},G (N·mm ; écart / ‖M_G‖)", o4b.MG[i] / nM, bl["M_G_integre"][i] / nM, abs_=1e-9)
comparer(L4b, "oracle : son propre bilan de force (Gauss), résidu normalisé", 0.0,
         math.sqrt(sum((Fi[i] - F4b[i]) ** 2 for i in range(3))) / nF, abs_=1e-12)
comparer(L4b, "moteur : résidu normalisé de force", 0.0, bl["force"], abs_=1e-9)
comparer(L4b, "moteur : résidu normalisé de moment", 0.0, bl["moment"], abs_=1e-9)
for (Fo, Mo), row in zip(par, r4b["cordons"]):
    comparer(L4b, f"cordon « {row['nom']} » : F intégré, écart / ‖F‖", 0.0,
             math.sqrt(sum((row["F_integre"][i] - Fo[i]) ** 2 for i in range(3))) / nF, abs_=1e-9)
    comparer(L4b, f"cordon « {row['nom']} » : moment intégré en G, écart / ‖M_G‖", 0.0,
             math.sqrt(sum((row["M_G_integre"][i] - Mo[i]) ** 2 for i in range(3))) / nM, abs_=1e-9)
comparer(L4b, "η directionnelle (%)", 100 * maximum(o4b, eta_dir)[0], 100 * r4b["taux_max"])
comparer(L4b, "η simplifiée (%)", 100 * maximum(o4b, eta_simp)[0], 100 * r4b["comparaison"]["simplifiee"])
comparer(L4b, "η du bureau (%)", 100 * maximum(o4b, eta_bur)[0], 100 * r4b["comparaison"]["bureau"])

# ====================================================================== 5. doublon, compression / traction, CHS en torsion
print("\n=== 5a. Doublon : segment (0 ; −100) → (0 ; +100), a = 5, côté +1, V_y = −250 kN, directionnelle ===")
L5 = "5a doublon"
D1 = seg("c1", (0, -100), (0, 100), 5, 1)
o5 = Repartition(oracles([D1]), F=(0.0, -250e3, 0.0))
eta5 = maximum(o5, eta_dir)[0]
r5 = ET.verifier(cas8([D1], {"Vy": -250}, ec="directionnelle"))
comparer(L5, "un cordon : L_eff (mm)", o5.pr["L_eff"], r5["proprietes"]["l_total"], cahier=(190, 0))
comparer(L5, "un cordon : η (%)", 100 * eta5, 100 * r5["taux_max"], cahier=(127, 0))
constater(L5, "un cordon : statut", ET.NON_CONFORME, r5["statut"])
UNION = seg("union", (0, -100), (0, 200), 5, 1)
eta_union = maximum(Repartition(oracles([UNION]), F=(0.0, -250e3, 0.0)), eta_dir)[0]
DOUBLES = (("deux copies identiques", [D1, dict(D1, nom="c2")], 200.0, eta5),
           ("copie parcourue à l'envers, même face (côté −1)", [D1, seg("c2", (0, 100), (0, -100), 5, -1)], 200.0, eta5),
           ("recouvrement partiel (0 ; 0) → (0 ; 200)", [D1, seg("c2", (0, 0), (0, 200), 5, 1)], 100.0, eta_union))
for quoi, els, Lc, eta_fus in DOUBLES:
    cd = cas8(els, {"Vy": -250}, ec="directionnelle")
    r = ET.verifier(cd)
    d = (r["doublons"] or [{}])[0]
    constater(L5, f"{quoi} : verdict interrompu, aucun taux", (ET.A_CORRIGER, None), (r["statut"], r["taux_max"]))
    if quoi.startswith("deux copies"):
        pdf = texte_pdf(cd)
        constater(L5, "deux copies : le PDF dit « À CORRIGER » et ne présente aucun taux comme verdict", ("À CORRIGER", None),
                  ("À CORRIGER" if "À CORRIGER" in pdf else "absent", "η max" if "η max" in pdf else None))
    constater(L5, f"{quoi} : nature", "doublon", d.get("nature"))
    comparer(L5, f"{quoi} : portion commune (mm)", Lc, d.get("longueur"))
    comparer(L5, f"{quoi} : proposition « garder un seul » η (%)", 100 * eta5, 100 * ((d.get("garder_un") or {}).get("taux") or math.nan))
    comparer(L5, f"{quoi} : proposition « fusionner » η (%)", 100 * eta_fus, 100 * ((d.get("fusion") or {}).get("taux") or math.nan))
# un arc et sa copie saisie à l'envers à travers 0° (horaire, côté −1 : la même face) — le cahier : « traite aussi les arcs
# et l'angle 0°/360° »
A1 = arc("arc 1", (0, 0), 50, 340, 60, 5, 1)
A2 = arc("arc 2", (0, 0), 50, 60, None, 5, -1, balayage=-80.0)
o5a = Repartition(oracles([A1]), F=(10e3, 0.0, 0.0))
eta5a = maximum(o5a, eta_dir)[0]
r = ET.verifier(cas8([A1, A2], {"Vx": 10}, ec="directionnelle"))
d = (r["doublons"] or [{}])[0]
constater(L5, "arc 340° → 60° et sa copie horaire 60° → 340° : verdict interrompu", (ET.A_CORRIGER, "doublon"), (r["statut"], d.get("nature")))
comparer(L5, "arcs : portion commune r·80° (mm)", 50 * math.radians(80.0), d.get("longueur"))
comparer(L5, "arcs : « garder un seul » η (%)", 100 * eta5a, 100 * ((d.get("garder_un") or {}).get("taux") or math.nan), tol=TOL_ARC)
r = ET.verifier(cas8([D1, seg("c2", (0, 100), (0, -100), 5, 1)], {"Vy": -250}, ec="directionnelle"))
constater(L5, "côtés opposés sans identité : la question « deux faces ? », verdict interrompu", (ET.A_CORRIGER, "question"),
          (r["statut"], (r["doublons"] or [{}])[0].get("nature")))
PAIRE = [dict(D1, paire="P"), seg("c2", (0, 100), (0, -100), 5, 1, paire="P")]
eta_paire = maximum(Repartition(oracles(PAIRE), F=(0.0, -250e3, 0.0)), eta_dir)[0]
r = ET.verifier(cas8(PAIRE, {"Vy": -250}, ec="directionnelle"))
comparer(L5, "deux faces d'un plat déclarées (paire) : admis, η (%)", 100 * eta_paire, 100 * (r["taux_max"] or math.nan))
JONC = [seg("bas", (0, -100), (0, 0), 5, 1), seg("haut", (0, 0), (0, 100), 5, 1)]
eta_jonc = maximum(Repartition(oracles(JONC), F=(0.0, -250e3, 0.0)), eta_dir)[0]
r = ET.verifier(cas8(JONC, {"Vy": -250}, ec="directionnelle"))
constater(L5, "jonction par un bout : pas un doublon", [], r["doublons"])
comparer(L5, "jonction par un bout : η (%)", 100 * eta_jonc, 100 * (r["taux_max"] or math.nan))
CROIX = [seg("horizontal", (-100, 0), (100, 0), 5, 1), seg("vertical", (0, -100), (0, 100), 5, -1)]
eta_croix = maximum(Repartition(oracles(CROIX), F=(30e3, -250e3, 0.0), M_R=(0.0, 0.0, 4e6)), eta_dir)[0]
r = ET.verifier(cas8(CROIX, {"Vx": 30, "Vy": -250, "Mz": 4}, ec="directionnelle"))
constater(L5, "intersection ponctuelle (deux cordons en croix) : pas un doublon", [], r["doublons"])
comparer(L5, "intersection ponctuelle : η (%)", 100 * eta_croix, 100 * (r["taux_max"] or math.nan))

print("\n=== 5b. Gorge comprimée puis tendue : x = ±50, vers +y, côté +1, a = 5 ; N = −376,2 kN et V_x = +376,2 kN ===")
L5b = "5b plafond σ⊥"
L2L = [seg("g", (-50, -100), (-50, 100), 5, 1), seg("d", (50, -100), (50, 100), 5, 1)]
for quoi, sgn, cah_eta, st, crit in (("compression", 1.0, (77.8, 1), ET.CONFORME, "σ_c ≤ fu/(βw·γM2)"),
                                     ("traction (efforts inversés)", -1.0, (108.0, 1), ET.NON_CONFORME, "σ⊥ ≤ 0,9·fu/γM2")):
    o = Repartition(oracles(L2L), F=(sgn * 376.2e3, 0.0, -sgn * 376.2e3))
    eo = o.etat(o.els[0], 0.5)
    c = cas8(L2L, {"N": -sgn * 376.2, "Vx": sgn * 376.2}, ec="directionnelle")
    r = ET.verifier(c)
    g = r["gouvernant"] or {}
    comparer(L5b, f"{quoi} : σ⊥ (N/mm², signé)", eo["sp"], g.get("sigma_perp"), cahier=(-sgn * 280, 0))
    comparer(L5b, f"{quoi} : τ⊥ (N/mm²)", 0.0, g.get("tau_perp"), abs_=1e-9)
    comparer(L5b, f"{quoi} : τ∥ (N/mm²)", 0.0, g.get("tau_par"), abs_=1e-9)
    eta_o = maximum(o, eta_dir)[0]
    comparer(L5b, f"{quoi} : η (%)", 100 * eta_o, 100 * r["taux_max"], cahier=cah_eta)
    constater(L5b, f"{quoi} : statut et critère gouvernant", (st, crit), (r["statut"], g.get("critere")))
    pdf = texte_pdf(c)
    constater(L5b, f"{quoi} : le PDF publie le taux et σ⊥ signé", (texte_publie(eta_o), "signé"),
              (texte_publie(eta_o) if publie(pdf, texte_publie(eta_o)) else "absent",
               # (NA4 4/7, suit la note A3 : « σ⊥ = (q·n)/a | = −1400/5 | = −280 N/mm² », le signe dit ; avant, la note « à la
               #  main » : « σ⊥ = (q·n)/a = −1 400,07/5 = −280,01 MPa »)
               # (NA4 7/7, suit la note : la projection écrite depuis q et le repère du cordon, « σ⊥ = (qx·nx + qy·ny + qz·nz)/a »)
               "signé" if re.search(r"σ⊥ = \(\S+·n\S+ \+ \S+·n\S+ \+ \S+·n\S+\)/a = [^=]*= " + ("−" if sgn > 0 else "")
                                    + r"280(?:,\d+)? N/mm²", pdf) else "sans signe"))
    if sgn > 0:
        rp = ET.verifier(cas8(L2L, {"N": -376.2, "Vx": 376.2}, ec="directionnelle", plafond=True))
        comparer(L5b, "compression, option « plafond aussi en compression » (convention interne) : η (%)",
                 100 * maximum(o, lambda e: eta_dir(e, plafond_abs=True))[0], 100 * rp["taux_max"])
        L2R = [seg("g", (-50, 100), (-50, -100), 5, -1), seg("d", (50, 100), (50, -100), 5, -1)]
        rr = ET.verifier(cas8(L2R, {"N": -376.2, "Vx": 376.2}, ec="directionnelle"))
        comparer(L5b, "compression, sens de parcours inverse (même face) : σ⊥ (N/mm²)", eo["sp"], (rr["gouvernant"] or {}).get("sigma_perp"))
        comparer(L5b, "compression, sens de parcours inverse : η (%)", 100 * eta_o, 100 * rr["taux_max"])

print("\n=== 5c. CHS 88,9 × 8 sur platine 15, a = 4 fermé, S235, simplifiée, T = +10,25 kN·m ===")
L5c = "5c CHS torsion"
c5c = cas6({"profil": "CHS 88.9x8", "a": 4.0, "tp": 15.0}, {"T": 10.25})
r5c = ET.verifier(c5c)
J_f = 2.0 * math.pi * 4.0 * R_CHS ** 3                  # J = 2πar³ (la ligne de racine)
q_f = 10.25e6 / (2.0 * math.pi * R_CHS ** 2)            # q = T·a·r/J = T/(2πr²)
comparer(L5c, "J = 2πar³ (cm⁴)", J_f / 1e4, r5c["proprietes"]["J"] / 1e4, cahier=(220.726845, 6))
comparer(L5c, "q = T/(2πr²) (N/mm)", q_f, max(p["f"] for p in r5c["points"]), tol=TOL_ARC, cahier=(825.6585, 4))
comparer(L5c, "F_w,Rd = f_vw,d·a (N/mm)", FVW * 4.0, r5c["resistances"]["f_vw_d"] * 4.0, cahier=(831.3844, 4))
comparer(L5c, "η simplifiée (%)", 100 * q_f / (FVW * 4.0), 100 * r5c["taux_max"], tol=TOL_ARC, cahier=(99.3113, 4))
o5c = Repartition([Arc((0, 0), R_CHS, 0.0, 360.0, 4.0, 1)], F=(0.0, 0.0, 0.0), M_R=(0.0, 0.0, 10.25e6))
comparer(L5c, "oracle général (arc fermé, maximum cherché) : η simplifiée (%)", 100 * maximum(o5c, eta_simp)[0], 100 * r5c["taux_max"], tol=TOL_ARC)
comparer(L5c, "η directionnelle (%)", 100 * maximum(o5c, eta_dir)[0], 100 * r5c["comparaison"]["directionnelle"], tol=TOL_ARC)
constater(L5c, "statut (valeur brute) et taux publié", (ET.CONFORME, "99,3 %"), (r5c["statut"], r5c["taux_texte"]))
pdf = texte_pdf(c5c)
constater(L5c, "le PDF publie le même taux", "99,3 %", "99,3 %" if publie(pdf, "99,3 %") else "absent")

# ====================================================================== 6. l'arc de 40 mm
print("\n=== 6. CHS 88,9, a = 4, arc de 40 mm centré sur +y (rayon de racine 44,45), 38 et 37 mm, 359° → 0°, deux arcs ===")
L6 = "6 arc 40 mm"
d40 = math.degrees(20.0 / R_CHS)
phi = 16.0 / R_CHS                                    # le demi-angle de l'arc EFFICACE : (40 − 2a)/2 = 16 mm
yG_f = R_CHS * math.sin(phi) / phi                    # le centre d'un arc : r·sin φ/φ
A40 = arc("arc 40", (0, 0), R_CHS, 90.0 - d40, 90.0 + d40, 4, 1)
o6 = proprietes(oracles([A40]))
r6c = ET.verifier(cas6({"profil": "CHS 88.9x8", "a": 4.0, "troncons": {"n": 1, "l": 40.0}}, {"Vz": 1.0}))
r6l = ET.verifier(cas8([A40], {"Vy": 1.0}))
for quoi, r in (("C6 tronçon en haut", r6c), ("C8 arc", r6l)):
    comparer(L6, f"{quoi} : L déposée (mm)", 40.0, (r["chaines"] or [{}])[0].get("l") if quoi.startswith("C6") else r["elements"][0]["l_depose"],
             cahier=(40, 0))
    comparer(L6, f"{quoi} : L_eff (mm)", 32.0, r["proprietes"]["l_total"], cahier=(32, 0))
    comparer(L6, f"{quoi} : A (mm²)", o6["A"], r["proprietes"]["A_w"], cahier=(128, 0))
    comparer(L6, f"{quoi} : y_G = r·sin φ/φ (mm)", yG_f, r["proprietes"]["yG"], tol=TOL_ARC, cahier=(43.4963, 4))
    comparer(L6, f"{quoi} : x_G (mm)", 0.0, r["proprietes"]["xG"], abs_=1e-9)
comparer(L6, "oracle : y_G par l'intégrale fermée de l'arc = r·sin φ/φ", yG_f, o6["yG"], tol=1e-12)
comparer(L6, "C6, V_z = +1 kN seul, simplifiée : η = (F/L_eff)/(f_vw,d·a) (%)", 100 * (1e3 / 32.0) / (FVW * 4.0), 100 * r6c["taux_max"],
         tol=TOL_ARC)
constater(L6, "C6 : statut (un secteur unique sur un tube : justification propre, §4.12) et taux publié", (ET.A_VERIFIER, "3,8 %"),
          (r6c["statut"], r6c["taux_texte"]))
o6v = Repartition(oracles([A40]), F=(1e3, 0.0, 0.0))
r6v = ET.verifier(cas6({"profil": "CHS 88.9x8", "a": 4.0, "troncons": {"n": 1, "l": 40.0}}, {"Vy": 1.0}))
comparer(L6, "C6, V_y = +1 kN (horizontal) : η simplifiée, maximum sur l'arc (%)", 100 * maximum(o6v, eta_simp)[0],
         100 * r6v["comparaison"]["simplifiee"], tol=TOL_ARC)
comparer(L6, "C6, V_y = +1 kN : η directionnelle, repère de gorge tournant (%)", 100 * maximum(o6v, eta_dir)[0],
         100 * r6v["comparaison"]["directionnelle"], tol=TOL_ARC)
for L_, admis in ((38.0, True), (37.0, False)):
    dL = math.degrees(L_ / 2.0 / R_CHS)
    rc = ET.verifier(cas6({"profil": "CHS 88.9x8", "a": 4.0, "troncons": {"n": 1, "l": L_}}, {"Vz": 1.0}))
    rl = ET.verifier(cas8([arc("arc", (0, 0), R_CHS, 90.0 - dL, 90.0 + dL, 4, 1)], {"Vy": 1.0}))
    for quoi, r in (("C6", rc), ("C8", rl)):
        if admis:
            comparer(L6, f"{L_:g} mm déposés, {quoi} : L_eff = max(30 ; 6a), admis (mm)", L_ - 8.0,
                     r["proprietes"]["l_total"] if r["statut"] != ET.IMPOSSIBLE else None, cahier=(30, 0))
            lg = next((k for k in r["controles"] if k["cle"] == "longueur"), {})
            constater(L6, f"{L_:g} mm déposés, {quoi} : la règle de longueur satisfaite, les autres contrôles faits",
                      "ok", lg.get("etat"), ok=lg.get("etat") == "ok" and any(k["famille"] == "resistance" for k in r["controles"]))
        else:
            constater(L6, f"{L_:g} mm déposés, {quoi} : L_eff = 29 < 30 mm, rejet nommé", ET.IMPOSSIBLE, r["statut"],
                      ok=r["statut"] == ET.IMPOSSIBLE and any("l − 2a = 29 mm < 30 mm" in m for m in r["messages"]))
# le même arc parcouru dans le sens HORAIRE (balayage signé −51,6°, côté −1 : la pièce du même côté physique) sous des
# efforts qui séparent σ⊥ et τ⊥ (hors plan) : la gorge doit voir la même pièce, donc les mêmes contraintes
EFF6 = {"N": 1.0, "Vy": 2.0, "Mx": 0.03, "My": -0.02, "Mz": 0.1}
o6h = Repartition(oracles([A40]), F=(0.0, 2e3, 1e3), M_R=(0.03e6, -0.02e6, 0.1e6))
eta6h = maximum(o6h, eta_dir)[0]
for quoi, el in (("trigonométrique, côté +1", A40), ("horaire, balayage −51,6°, côté −1", arc("arc", (0, 0), R_CHS, 90.0 + d40, None, 4, -1,
                                                                                                  balayage=-2.0 * d40))):
    r = ET.verifier(cas8([el], EFF6, ec="directionnelle"))
    comparer(L6, f"arc de 40 mm parcouru {quoi}, six efforts : η directionnelle (%)", 100 * eta6h, 100 * r["taux_max"], tol=TOL_ARC)
r0 = ET.verifier(cas8([arc("arc", (0, 0), R_CHS, 360.0 - d40, d40, 4, 1)], {"Vy": 1.0}))
comparer(L6, "à cheval sur 0° (334,2° → 25,8°) : x_G (mm)", yG_f, r0["proprietes"]["xG"] if r0["statut"] != ET.IMPOSSIBLE else None, tol=TOL_ARC,
         cahier=(43.4963, 4))
comparer(L6, "à cheval sur 0° : y_G (mm)", 0.0, r0["proprietes"]["yG"] if r0["statut"] != ET.IMPOSSIBLE else None, abs_=1e-9)
r2a = ET.verifier(cas8([A40, arc("arc opposé", (0, 0), R_CHS, 270.0 - d40, 270.0 + d40, 4, 1)], {"Vy": 1.0}))
comparer(L6, "deux arcs opposés identiques : x_G (mm)", 0.0, r2a["proprietes"]["xG"], abs_=1e-9)
comparer(L6, "deux arcs opposés identiques : y_G (mm)", 0.0, r2a["proprietes"]["yG"], abs_=1e-9)
comparer(L6, "deux arcs opposés identiques : A (mm²)", 256.0, r2a["proprietes"]["A_w"])
r137 = ET.verifier(cas8([arc("arc", (0, 0), R_CHS, 137.0 - d40, 137.0 + d40, 4, 1)], {"Vy": 1.0}))
comparer(L6, "angle quelconque (137°) : x_G = r·sin φ/φ·cos 137° (mm)", yG_f * math.cos(math.radians(137.0)), r137["proprietes"]["xG"], tol=TOL_ARC)
comparer(L6, "angle quelconque (137°) : y_G (mm)", yG_f * math.sin(math.radians(137.0)), r137["proprietes"]["yG"], tol=TOL_ARC)

# ====================================================================== 7. le montant de 1 000 mm
print("\n=== 7. Montant vertical de 1 000 mm, F_X = +1 kN au sommet sur l'axe, CHS 88,9 × 8 entièrement soudé, a = 4 ===")
L7 = "7 montant"
P7 = {"profil": "CHS 88.9x8", "a": 4.0}
CERCLE = Arc((0, 0), R_CHS, 0.0, 360.0, 4.0, 1)
r7 = ET.verifier(cas6(dict(P7, repere="chantier", zR=1000.0), {"FX": 1.0}))
o7 = Repartition([CERCLE], F=(1e3, 0.0, 0.0), R=(0.0, 0.0, 1000.0))
t7 = r7["torseur"]
comparer(L7, "F_x du joint (kN)", 1.0, t7["F"][0] / 1e3, cahier=(1, 0))
comparer(L7, "M_y,G = (R − G) × F (kN·m)", o7.MG[1] / 1e6, t7["M_G"][1] / 1e6, cahier=(1, 0))
comparer(L7, "M_x,G (kN·m)", 0.0, t7["M_G"][0] / 1e6, abs_=1e-12)
comparer(L7, "M_z,G (kN·m)", 0.0, t7["M_G"][2] / 1e6, abs_=1e-12)
A_c, Iy_c = 2.0 * math.pi * R_CHS * 4.0, math.pi * 4.0 * R_CHS ** 3
f_m = math.hypot(4.0 * 1e3 / A_c, 4.0 * 1e6 * R_CHS / Iy_c)          # au point le plus tendu : a·F/A et a·M·r/I_y
eta7_s = f_m / (FVW * 4.0)
comparer(L7, "η simplifiée = ‖q‖max/(f_vw,d·a), forme fermée (%)", 100 * eta7_s, 100 * r7["taux_max"], tol=TOL_ARC)
eta7_d = maximum(o7, eta_dir)[0]
comparer(L7, "η directionnelle, maximum sur le cercle (%)", 100 * eta7_d, 100 * r7["comparaison"]["directionnelle"], tol=TOL_ARC)
r7g = ET.verifier(cas6(dict(P7, repere="chantier", efforts_en="G"), {"FX": 1.0, "MY": 1.0}))
comparer(L7, "le même torseur saisi en G (F_X 1 kN, M_Y 1 kN·m) : η simplifiée (%)", 100 * eta7_s, 100 * r7g["taux_max"], tol=TOL_ARC)
comparer(L7, "le même torseur saisi en G : η directionnelle (%)", 100 * eta7_d, 100 * r7g["comparaison"]["directionnelle"], tol=TOL_ARC)
constater(L7, "… les mêmes taux que la charge au sommet, à 10⁻¹²", True,
          abs(r7g["taux_max"] - r7["taux_max"]) <= 1e-12 * r7["taux_max"]
          and abs(r7g["comparaison"]["directionnelle"] - r7["comparaison"]["directionnelle"]) <= 1e-12 * r7["comparaison"]["directionnelle"])
r7c = ET.verifier(cas6(dict(P7, repere="chantier", zR=1000.0, camera={"azimut": 40.0, "site": 25.0}), {"FX": 1.0}))
comparer(L7, "tourner seulement la caméra : η simplifiée (%)", 100 * eta7_s, 100 * r7c["taux_max"], tol=TOL_ARC)
constater(L7, "… aucun résultat ne change (au bit près)", (r7["taux_max"], r7["comparaison"]), (r7c["taux_max"], r7c["comparaison"]))
c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
r7e = ET.verifier(cas6(dict(P7, repere="chantier", zR=1000.0, inclinaison={"axe": "Y", "angle": 30.0}), {"FX": c30, "FZ": -s30}))
comparer(L7, "assemblage ET charges tournés ensemble (30° autour de Y) : η simplifiée inchangée (%)", 100 * eta7_s, 100 * r7e["taux_max"],
         tol=TOL_ARC)
comparer(L7, "assemblage et charges tournés ensemble : η directionnelle inchangée (%)", 100 * eta7_d,
         100 * r7e["comparaison"]["directionnelle"], tol=TOL_ARC)
r30 = ET.verifier(cas6(dict(P7, repere="chantier", zR=1000.0, inclinaison={"axe": "Y", "angle": 30.0}), {"FX": 1.0}))
o30 = Repartition([CERCLE], F=(1e3 * c30, 0.0, 1e3 * s30), R=(0.0, 0.0, 1000.0))
for i, nom in enumerate(("x", "y", "z")):
    comparer(L7, f"pose inclinée de 30° sous F_X fixe : F_{nom} du joint (N)", o30.F[i], r30["torseur"]["F"][i],
             **({"abs_": 1e-9} if o30.F[i] == 0.0 else {}))
comparer(L7, "pose inclinée : M_y,G (kN·m)", o30.MG[1] / 1e6, r30["torseur"]["M_G"][1] / 1e6, cahier=(0.8660, 4))
comparer(L7, "pose inclinée : η simplifiée (%)", 100 * maximum(o30, eta_simp)[0], 100 * r30["taux_max"], tol=TOL_ARC)
comparer(L7, "pose inclinée : η directionnelle (%)", 100 * maximum(o30, eta_dir)[0], 100 * r30["comparaison"]["directionnelle"], tol=TOL_ARC)

# ====================================================================== 8. horizontales seules, verticale seule
print("\n=== 8. Les deux horizontales seules, puis la verticale seule, V_y = −32,5 kN en R ; la verticale sous M_y ===")
L8 = "8 C partiel"
H = copy.deepcopy(C_BUREAU)
H[1]["actif"] = False
V = copy.deepcopy(C_BUREAU)
V[0]["actif"] = V[2]["actif"] = False
oh, ov = Repartition(oracles(H), F=(0.0, -32.5e3, 0.0)), Repartition(oracles(V), F=(0.0, -32.5e3, 0.0))
rh, rv = ET.verifier(cas8(H, {"Vy": -32.5})), ET.verifier(cas8(V, {"Vy": -32.5}))
comparer(L8, "horizontales seules (la verticale décochée) : G_x (mm)", oh.pr["xG"], rh["proprietes"]["xG"], cahier=(335, 0))
comparer(L8, "horizontales seules : M_z,G (kN·m)", oh.MG[2] / 1e6, rh["torseur"]["M_G"][2] / 1e6, cahier=(10.8875, 4))
comparer(L8, "horizontales seules : J (mm⁴)", oh.pr["J"], rh["proprietes"]["J"])
comparer(L8, "horizontales seules : η simplifiée (%)", 100 * maximum(oh, eta_simp)[0], 100 * rh["taux_max"])
comparer(L8, "horizontales seules : η directionnelle (%)", 100 * maximum(oh, eta_dir)[0], 100 * rh["comparaison"]["directionnelle"])
comparer(L8, "verticale seule : G_x (mm)", ov.pr["xG"], rv["proprietes"]["xG"], cahier=(410, 0))
comparer(L8, "verticale seule : M_z,G (kN·m)", ov.MG[2] / 1e6, rv["torseur"]["M_G"][2] / 1e6, cahier=(13.325, 3))
comparer(L8, "verticale seule : J = a·L_eff³/12 (mm⁴)", 10.0 * 180.0 ** 3 / 12.0, rv["proprietes"]["J"])
eo, pe = ov.etat(ov.els[0], 1.0), point(rv, 410.0, 90.0)
comparer(L8, "verticale seule, bout haut (410 ; 90) : q_x, cisaillement transversal (N/mm)", eo["q"][0], (pe.get("f_vec") or [None])[0])
comparer(L8, "verticale seule, bout haut : q_y (N/mm)", eo["q"][1], (pe.get("f_vec") or [None, None])[1])
comparer(L8, "verticale seule : η simplifiée (%)", 100 * maximum(ov, eta_simp)[0], 100 * rv["taux_max"])
comparer(L8, "verticale seule : η directionnelle (%)", 100 * maximum(ov, eta_dir)[0], 100 * rv["comparaison"]["directionnelle"])
constater(L8, "verticale seule : la torsion dans le plan est reprise (statut calculé)", ET.NON_CONFORME, rv["statut"])
ovm = Repartition(oracles(V), F=(0.0, 0.0, 0.0), M_R=(0.0, 1e6, 0.0))
rvm = ET.verifier(cas8(V, {"My": 1.0}))
constater(L8, "verticale sous M_y seul (autour de son axe) : refus, direction (0 ; 1)", (ET.IMPOSSIBLE, (0.0, 1.0)),
          (rvm["statut"], tuple(round(x, 12) for x in ovm.refus["direction"]) if ovm.refus else None),
          ok=rvm["statut"] == ET.IMPOSSIBLE and ovm.refus is not None and any("direction (0,00 ; 1,00)" in m for m in rvm["messages"]))
ovx = Repartition(oracles(V), F=(0.0, 0.0, 0.0), M_R=(1e6, 0.0, 0.0))
rvx = ET.verifier(cas8(V, {"Mx": 1.0}))
comparer(L8, "la même ligne sous M_x (perpendiculaire à son axe) : q_z au bout haut (N/mm)", ovx.etat(ovx.els[0], 1.0)["q"][2],
         (point(rvx, 410.0, 90.0).get("f_vec") or [None, None, None])[2])

# ====================================================================== 9. cercle, charge nulle, vide, miroir
print("\n=== 9. Groupe fermé, charge nulle, vide sans liaison, miroir physique et normales ===")
L9 = "9 cercle, vide, miroir"
for r_, a_ in ((R_CHS, 4.0), (50.0, 5.0)):
    rc = ET.verifier(cas8([arc("cercle", (0, 0), r_, 0.0, 360.0, a_, 1)], {"Mz": 1.0}))
    comparer(L9, f"cercle r = {r_:g}, a = {a_:g} : A = 2πra (mm²)", 2 * math.pi * r_ * a_, rc["proprietes"]["A_w"])
    comparer(L9, f"cercle r = {r_:g}, a = {a_:g} : J = 2πar³ (mm⁴)", 2 * math.pi * a_ * r_ ** 3, rc["proprietes"]["J"])
    comparer(L9, f"cercle r = {r_:g} : I_xy (mm⁴)", 0.0, rc["proprietes"]["Ixy"], abs_=1e-6)
r6 = ET.verifier(cas6({"profil": "CHS 88.9x8", "a": 4.0}, {"T": 1.0}))
comparer(L9, "C6 CHS 88,9 : A = 2πra (mm²)", 2 * math.pi * R_CHS * 4.0, r6["proprietes"]["A_w"])
comparer(L9, "C6 CHS 88,9 : J = 2πar³ (mm⁴)", 2 * math.pi * 4.0 * R_CHS ** 3, r6["proprietes"]["J"])
# un groupe fermé de segments : un rectangle 100 × 200 soudé d'UNE passe fermée — aucun bout, aucune réduction (§4.5.1)
RECT = [seg(n, p, q, 5, 1, passe="R") for n, p, q in (("bas", (-50, -100), (50, -100)), ("droite", (50, -100), (50, 100)),
                                                       ("haut", (50, 100), (-50, 100)), ("gauche", (-50, 100), (-50, -100)))]
o_r = Repartition([oracle_de(e, (False, False)) for e in RECT], F=(0.0, -50e3, 10e3), M_R=(2e6, 0.0, 5e6))
r_r = ET.verifier(cas8(RECT, {"Vy": -50, "N": 10, "Mx": 2, "Mz": 5}, ec="directionnelle"))
comparer(L9, "rectangle d'une passe fermée : L_eff = périmètre (mm)", 600.0, r_r["proprietes"]["l_total"])
comparer(L9, "rectangle fermé : J = 2a(b·(h/2)² + h³/12) + 2a(h·(b/2)² + b³/12) (mm⁴)",
         2 * 5.0 * (100.0 * 100.0 ** 2 + 200.0 ** 3 / 12.0) + 2 * 5.0 * (200.0 * 50.0 ** 2 + 100.0 ** 3 / 12.0), r_r["proprietes"]["J"])
comparer(L9, "rectangle fermé : η directionnelle (%)", 100 * maximum(o_r, eta_dir)[0], 100 * r_r["taux_max"])
rz = ET.verifier(cas8([arc("cercle", (0, 0), R_CHS, 0.0, 360.0, 4.0, 1)], {}))
comparer(L9, "charge nulle : η maximal", 0.0, rz["taux_max"], abs_=0.0)
comparer(L9, "charge nulle : flux maximal des stations (N/mm)", 0.0, max(s["q_n"] for s in rz["stations"]), abs_=0.0)
constater(L9, "charge nulle : statut (rien n'est vérifié : la donnée manque)", ET.A_VERIFIER, rz["statut"])
els_h = rh["elements"]
constater(L9, "vide (la verticale décochée) : aucun cordon, aucun effort intégré", ([], None),
          (els_h[1]["cordons"], els_h[1].get("F_integre")))
Fh = [sum(e["F_integre"][i] for e in els_h if "F_integre" in e) for i in range(3)]
for i, nom in enumerate(("x", "y")):
    comparer(L9, f"vide : la somme des cordons soudés = F_{nom}, rien sur le vide (écart / ‖F‖)", 0.0, (Fh[i] - (0.0, -32.5e3)[i]) / 32.5e3,
             abs_=1e-12)
_, _, par_h = oh.bilan()
for (Fo, _), e in zip(par_h, [e for e in els_h if e["actif"]]):
    comparer(L9, f"vide : F intégré de « {e['nom']} » = l'oracle (écart / ‖F‖)", 0.0,
             math.sqrt(sum((e["F_integre"][i] - Fo[i]) ** 2 for i in range(3))) / 32.5e3, abs_=1e-12)
r4t = ET.verifier(cas6({"profil": "CHS 88.9x8", "a": 4.0, "troncons": {"n": 4, "l": 40.0}}, {"Vy": 2.0, "T": 0.3}))
Ft = [sum(ch["F_integre"][i] for ch in r4t["chaines"]) for i in range(3)]
comparer(L9, "quatre tronçons de 40 mm : Σ F intégrés = F, rien entre les tronçons (écart / ‖F‖)", 0.0,
         math.sqrt((Ft[0] - 2e3) ** 2 + Ft[1] ** 2 + Ft[2] ** 2) / 2e3, abs_=1e-12)
# le miroir x → −x du C synthétique, qui est aussi la LECTURE DEPUIS L'AUTRE FACE (le dessin vu de derrière, z gardé vers
# la pièce rapportée) : les points se reflètent, le côté s'inverse (la pièce reste du même côté PHYSIQUE), F est un vecteur
# polaire (−F_x ; F_y ; F_z), M un pseudo-vecteur (M_x ; −M_y ; −M_z), R → (−x_R ; y_R ; z_R)
F0, M0, R0 = (7e3, -50e3, 4e3), (1.5e6, 0.8e6, 5e6), (12.0, 30.0, 25.0)


def miroir(els, cote=True):
    return [dict(e, x1=-e["x1"], x2=-e["x2"], cote=-e["cote"] if cote else e["cote"]) for e in els]


def eff(F, M):
    return {"Vx": F[0] / 1e3, "Vy": F[1] / 1e3, "N": F[2] / 1e3, "Mx": M[0] / 1e6, "My": M[1] / 1e6, "Mz": M[2] / 1e6}


Fm, Mm, Rm = (-F0[0], F0[1], F0[2]), (M0[0], -M0[1], -M0[2]), (-R0[0], R0[1], R0[2])
o_ref = Repartition(oracles(C_SYN), F=F0, M_R=M0, R=R0)
r_ref = ET.verifier(cas8(C_SYN, eff(F0, M0), ec="directionnelle", xR=R0[0], yR=R0[1], zR=R0[2]))
r_mir = ET.verifier(cas8(miroir(C_SYN), eff(Fm, Mm), ec="directionnelle", xR=Rm[0], yR=Rm[1], zR=Rm[2]))
eta_ref = maximum(o_ref, eta_dir)[0]
comparer(L9, "le C d'origine, six composantes : η directionnelle (%)", 100 * eta_ref, 100 * r_ref["taux_max"])
comparer(L9, "miroir / lecture depuis l'autre face (M pseudo-vecteur, côtés inversés) : η directionnelle identique (%)", 100 * eta_ref,
         100 * r_mir["taux_max"])
comparer(L9, "miroir : η simplifiée identique (%)", 100 * maximum(o_ref, eta_simp)[0], 100 * r_mir["comparaison"]["simplifiee"])
# le miroir d'un groupe qui a un ARC : l'arc reflété (centre −x_c ; angles 180° − θ) se parcourt à l'envers ; ressaisi dans le
# sens trigonométrique, sa pièce retrouve son côté (le côté de l'arc ne change pas, celui des segments s'inverse)
GA = [seg("a", (0, 0), (120, 30), 4, 1), arc("b", (60, 80), 50, 200, 20, 6, -1), seg("c", (-30, 90), (-10, 160), 3, 1)]
GAm = [dict(GA[0], x1=0.0, x2=-120.0, cote=-1), dict(GA[1], xc=-60.0, ang1=160.0, ang2=340.0), dict(GA[2], x1=30.0, x2=10.0, cote=-1)]
FA, MA, RA = (7e3, -9e3, 12e3), (3e6, -2e6, 4e6), (15.0, -20.0, 60.0)
FAm, MAm, RAm = (-FA[0], FA[1], FA[2]), (MA[0], -MA[1], -MA[2]), (-RA[0], RA[1], RA[2])
oA = Repartition(oracles(GA), F=FA, M_R=MA, R=RA)
etaA = maximum(oA, eta_dir)[0]
rA = ET.verifier(cas8(GA, eff(FA, MA), ec="directionnelle", xR=RA[0], yR=RA[1], zR=RA[2]))
rAm = ET.verifier(cas8(GAm, eff(FAm, MAm), ec="directionnelle", xR=RAm[0], yR=RAm[1], zR=RAm[2]))
comparer(L9, "groupe avec un arc (200° → 20°), six composantes : η directionnelle (%)", 100 * etaA, 100 * rA["taux_max"], tol=TOL_ARC)
comparer(L9, "son miroir (arc ressaisi 160° → 340°) : η directionnelle identique (%)", 100 * etaA, 100 * rAm["taux_max"], tol=TOL_ARC)
comparer(L9, "son miroir : η simplifiée identique (%)", 100 * maximum(oA, eta_simp)[0], 100 * rAm["comparaison"]["simplifiee"], tol=TOL_ARC)
Mp = (-M0[0], M0[1], M0[2])                     # le moment transformé, À TORT, comme un vecteur polaire
o_p = Repartition(oracles(miroir(C_SYN)), F=Fm, M_R=Mp, R=Rm)
r_p = ET.verifier(cas8(miroir(C_SYN), eff(Fm, Mp), ec="directionnelle", xR=Rm[0], yR=Rm[1], zR=Rm[2]))
comparer(L9, "témoin : M transformé comme un vecteur polaire (faux) — l'oracle et le moteur l'écartent du miroir (%)",
         100 * maximum(o_p, eta_dir)[0], 100 * r_p["taux_max"])
constater(L9, "… et ce faux miroir ne rend PAS le taux d'origine", True, abs(r_p["taux_max"] - eta_ref) > 1e-3)
o_n = Repartition(oracles(miroir(C_SYN, cote=False)), F=Fm, M_R=Mm, R=Rm)
r_n = ET.verifier(cas8(miroir(C_SYN, cote=False), eff(Fm, Mm), ec="directionnelle", xR=Rm[0], yR=Rm[1], zR=Rm[2]))
comparer(L9, "témoin : normales physiques NON retournées (la pièce change de côté) — l'oracle et le moteur (%)",
         100 * maximum(o_n, eta_dir)[0], 100 * r_n["taux_max"])
constater(L9, "… et cette autre pièce ne rend PAS le taux d'origine", True, abs(r_n["taux_max"] - eta_ref) > 1e-3)

# ====================================================================== des groupes tirés au hasard
print("\n=== Des groupes tirés au hasard (graine fixe) : segments, arcs (trigonométriques, horaires, fermés), passes ouvertes et fermées ===")
L11 = "11 au hasard"
alea = random.Random(20261204)
pires = dict.fromkeys(("geo", "M_G", "dir", "simp", "bur", "bilans", "passes"), 0.0)
n_alea = n_passes = 0
for _ in range(60):
    els = []
    for k in range(alea.randint(1, 4)):
        a, cote = alea.choice((3.0, 4.0, 5.0, 6.5, 8.0, 10.0)), alea.choice((1, -1))
        if alea.random() < 0.55:
            x1, y1, L_, t = alea.uniform(-300, 300), alea.uniform(-300, 300), alea.uniform(80, 400), alea.uniform(0, 2 * math.pi)
            els.append(seg(f"s{k}", (x1, y1), (x1 + L_ * math.cos(t), y1 + L_ * math.sin(t)), a, cote))
            continue
        r_, c_, a1, m = alea.uniform(30, 200), (alea.uniform(-200, 200), alea.uniform(-200, 200)), alea.uniform(0, 360), alea.random()
        bal = math.copysign(max(alea.uniform(40, 300), math.degrees((8 * a + 40) / r_) + 1.0), 1.0 if m < 0.6 else -1.0)
        if m < 0.15:
            els.append(arc(f"a{k}", c_, r_, 0.0, 360.0, a, cote))
        elif m < 0.6:
            els.append(arc(f"a{k}", c_, r_, a1, (a1 + bal) % 360.0, a, cote))
        else:
            els.append(arc(f"a{k}", c_, r_, a1, None, a, cote, balayage=bal))
    F_, M_ = tuple(alea.uniform(-50e3, 50e3) for _ in range(3)), tuple(alea.uniform(-10e6, 10e6) for _ in range(3))
    R_ = (alea.uniform(-300, 300), alea.uniform(-300, 300), alea.uniform(-100, 300))
    r = ET.verifier(cas8(els, eff(F_, M_), ec="directionnelle", xR=R_[0], yR=R_[1], zR=R_[2]))
    if r["statut"] in (ET.IMPOSSIBLE, ET.A_CORRIGER):
        continue                        # un recouvrement tiré par hasard (doublon), un moment sans inertie : hors de cette comparaison
    o = Repartition(oracles(els), F=F_, M_R=M_, R=R_)
    n_alea += 1
    pr, rho = r["proprietes"], math.sqrt(o.pr["J"] / o.pr["A"])
    pires["geo"] = max(pires["geo"], abs(pr["A_w"] - o.pr["A"]) / o.pr["A"], abs(pr["xG"] - o.pr["xG"]) / rho, abs(pr["yG"] - o.pr["yG"]) / rho,
                       *(abs(pr[k] - o.pr[k]) / o.pr["J"] for k in ("Ix", "Iy", "Ixy")))
    nM = math.sqrt(sum(v * v for v in o.MG))
    pires["M_G"] = max(pires["M_G"], max(abs(r["torseur"]["M_G"][i] - o.MG[i]) for i in range(3)) / nM)
    for k, cr, cle in (("dir", eta_dir, "directionnelle"), ("simp", eta_simp, "simplifiee"), ("bur", eta_bur, "bureau")):
        eo = maximum(o, cr)[0]
        pires[k] = max(pires[k], abs(r["comparaison"][cle] - eo) / eo)
    pires["bilans"] = max(pires["bilans"], r["bilans"]["force"], r["bilans"]["moment"])
for _ in range(30):
    # une PASSE : un polygone ouvert ou fermé, des éléments saisis à l'envers (la pièce gardée du même côté) ; l'oracle ne
    # raccourcit que les deux bouts libres d'une passe ouverte, rien d'une passe fermée (§4.5.1)
    n_, ferme = alea.randint(2, 5), alea.random() < 0.4
    ferme = ferme and n_ >= 3
    pts, x, y, t = [], alea.uniform(-100, 100), alea.uniform(-100, 100), alea.uniform(0, 2 * math.pi)
    for k in range(n_ + (0 if ferme else 1)):
        pts.append((x, y))
        t += alea.uniform(0.3, 2.0) * alea.choice((1, -1)) if k else 0.0
        L_ = alea.uniform(60, 250)
        x, y = x + L_ * math.cos(t), y + L_ * math.sin(t)
    cotes = [(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts) if ferme else len(pts) - 1)]
    a, cote = alea.choice((3.0, 5.0, 8.0)), alea.choice((1, -1))
    els = [seg(f"e{k}", q, p, a, -cote, passe="P") if alea.random() < 0.3 else seg(f"e{k}", p, q, a, cote, passe="P")
           for k, (p, q) in enumerate(cotes)]
    F_, M_ = tuple(alea.uniform(-50e3, 50e3) for _ in range(3)), tuple(alea.uniform(-10e6, 10e6) for _ in range(3))
    r = ET.verifier(cas8(els, eff(F_, M_), ec="directionnelle"))
    if r["statut"] in (ET.IMPOSSIBLE, ET.A_CORRIGER):
        continue                        # un polygone qui se recoupe sur lui-même
    o = Repartition([Seg(p, q, a, cote, (not ferme and k == 0, not ferme and k == len(cotes) - 1)) for k, (p, q) in enumerate(cotes)],
                    F=F_, M_R=M_)
    n_passes += 1
    pires["passes"] = max(pires["passes"], abs(r["proprietes"]["l_total"] - o.pr["L_eff"]) / o.pr["L_eff"],
                          abs(r["proprietes"]["J"] - o.pr["J"]) / o.pr["J"],
                          abs(r["comparaison"]["directionnelle"] - maximum(o, eta_dir)[0]) / maximum(o, eta_dir)[0])
constater(L11, "groupes comparés (sur 60 tirés) et passes comparées (sur 30)", "≥ 45 et ≥ 20", (n_alea, n_passes),
          ok=n_alea >= 45 and n_passes >= 20)
comparer(L11, "A, G, I_x, I_y, I_xy : pire écart (relatif à A, au rayon de giration, à J)", 0.0, pires["geo"], abs_=TOL_SEG)
comparer(L11, "M_G : pire écart (relatif à ‖M_G‖)", 0.0, pires["M_G"], abs_=TOL_SEG)
comparer(L11, "η directionnelle : pire écart relatif (maximum sur les arcs)", 0.0, pires["dir"], abs_=TOL_ARC)
comparer(L11, "η simplifiée : pire écart relatif", 0.0, pires["simp"], abs_=TOL_ARC)
comparer(L11, "η du bureau : pire écart relatif", 0.0, pires["bur"], abs_=TOL_ARC)
comparer(L11, "bilans du moteur : pire résidu normalisé", 0.0, pires["bilans"], abs_=1e-9)
comparer(L11, "passes : L_eff, J, η directionnelle, pire écart relatif", 0.0, pires["passes"], abs_=TOL_SEG)

# ====================================================================== sauvegarde, réouverture, ancienne note
print("\n=== Sauvegarde, réouverture, ancienne note (cahier § 6, dernier paragraphe) ===")
L10 = "10 note"
e = ET.nouvel_etat()
e["cas"] = [cas8(C_PASSE[:1] + [dict(C_PASSE[1], actif=False)] + C_PASSE[2:] + [A40], {"Vy": -32.5, "Mz": 2.0}, xR=50.0, zR=20.0),
            cas6(dict(P7, repere="chantier", zR=1000.0, inclinaison={"axe": "Y", "angle": 30.0}), {"FX": 1.0}), c3]
e2 = ET.depuis_json(ET.vers_json(e))
for i, (ca, cb_) in enumerate(zip(e["cas"], e2["cas"])):
    ra, rb_ = ET.verifier(ca), ET.verifier(cb_)
    constater(L10, f"cas {i + 1} ({ca['config']}) sauvé puis rouvert : statut, taux et groupe au bit près",
              (ra["statut"], ra["taux_max"], ra["proprietes"]), (rb_["statut"], rb_["taux_max"], rb_["proprietes"]))
els2 = e2["cas"][0]["params"]["elements"]
constater(L10, "les clés v2 gardées (passe, actif)", ("C", False), (els2[0].get("passe"), els2[1].get("actif")))
stab = json.load(open(os.path.join(RACINE, "tests", "donnees", "soudures_v1", "tube.stab"), encoding="utf-8"))
avant = json.load(open(os.path.join(RACINE, "tests", "donnees", "soudures_v1", "resultats_v1.json"), encoding="utf-8"))
ev = ET.depuis_json(json.dumps(stab["note"]["etat"]))
rv1 = ET.verifier(ev["cas"][0])
constater(L10, "ancienne note (v1, CHS en torsion) : relue, version d'origine gardée", 1, (ev["cas"][0].get("origine") or {}).get("version"))
comparer(L10, "ancienne note recalculée selon la v2 : η (%) — la v1 donnait 100,74 %", 100 * q_f / (FVW * 4.0), 100 * rv1["taux_max"],
         tol=TOL_ARC)
constater(L10, "… le résultat de la v1 (100,74 % non conforme) est bien celui qui change", True,
          abs(avant["fichiers"]["tube.stab"][0]["taux_max"] - 1.0073967210252257) < 1e-12 and rv1["statut"] == ET.CONFORME)

# ====================================================================== les textes du moteur, à la française
_au_point = TSF.anglais(_RESULTATS)
chk(f"chaque message et contrôle du moteur, sur les {len(_RESULTATS)} résultats de la recette, est à la française dès le moteur "
    "(texte_fr n'y change rien : tests/test_soudures_francais.py)", len(_RESULTATS) > 50 and not _au_point, _au_point[:3])

# ====================================================================== le tableau
print("\n=== Tableau de recette (cahier § 6) : cas / grandeur / cahier / attendu (oracle) / obtenu (moteur) / écart / statut ===")
print("| cas | grandeur | cahier | attendu (oracle) | obtenu (moteur) | écart (tolérance) | statut |")
print("|---|---|---|---|---|---|---|")
for row in TABLE:
    print("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
n_ec = sum(1 for row in TABLE if row[-1] != "OK")
print(f"\n{len(TABLE)} lignes, {len(TABLE) - n_ec} OK, {n_ec} écart(s)")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:600])
sys.exit(1 if KO else 0)
