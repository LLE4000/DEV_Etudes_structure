# -*- coding: utf-8 -*-
"""ORACLE de la flèche de service du choix de profilé, ZONE PAR ZONE — lancé à la main ; numpy, scipy, long double ;
JAMAIS importé par une suite. Ses sorties sont figées dans tests/ref_fleche_zones.json, que tests/test_barre_moteur.py
lit avec ``json`` seulement (§ 11) : les zones, la zone qui gouverne et sa flèche, recalculées SANS le code du moteur.

    /usr/bin/python3.12 outils/oracle_fleche_zones.py            (une dizaine de secondes ; réécrit tests/ref_fleche_zones.json)

La règle (décisions du propriétaire des 14/12 et 15/12/2026, docs/acier/BARRES_ACIER.md) : chaque zone de la barre est
rapportée à SA longueur — une travée à sa portée, une console et un débord à 2 × leur longueur — et la flèche retenue
est celle du plus petit L/f, toutes zones et toutes combinaisons de service confondues ; ex aequo (à 10⁻⁷ près) : la zone
la plus à gauche.

Indépendant du moteur : ni ``acier/barre/historique.py`` ni ``rdm/`` ne sont lus ou appelés pour calculer. Il lit
seulement les ENTRÉES — chaque barre est construite par le chemin de saisie du site (``api_web/profil.py`` :
``nouvel_etat``, ``modifier``, ``choisir_section``), puis versée telle quelle — et le catalogue, valeurs seulement : A
(le poids propre) et I_y (``acier/donnees/profiles.json``). Deux calculs séparés, comparés l'un à l'autre :

1. DÉPLACEMENTS (méthode de rigidité) : poutre d'Euler-Bernoulli, éléments d'Hermite, au moins N_MIN éléments par zone,
   nœuds à chaque appui, bord de charge et point de charge ; dans chaque élément, le champ EXACT (interpolation d'Hermite
   + solution particulière de l'élément bi-encastré sous sa charge répartie q·x²·(h − x)²/(24·EI)). Le système est
   résolu en précision ÉTENDUE (long double, Cholesky en bande) : en double précision, un maillage aussi fin perd
   jusqu'à 3·10⁻⁴ en relatif (conditionnement en N⁴) ; en long double, l'écart aux formules fermées est ≤ 10⁻⁵ — au plus
   9,4·10⁻⁸ quand les zones de la barre ont des longueurs du même ordre, mais 8,8·10⁻⁶ pour un débord de 5 cm à côté d'une
   travée de 6 m (des éléments de 0,05 mm à côté d'éléments de 6 mm : le conditionnement ; relecture NA8, 15/12/2026 — cet
   en-tête disait « ≤ 10⁻⁷ »). tests/test_barre_moteur.py § 11 lit cette borne ICI et la confronte aux sorties figées.
2. FORMULES FERMÉES : Clapeyron (trois moments) pour les moments sur appuis, puis superposition sur chaque travée
   (charge répartie, ponctuelles, moments d'extrémité) ; un débord = la rotation sur l'appui × s + la flèche propre de
   la console ; une console = les formules de la console encastrée. Leur plus grand écart aux déplacements, sur chaque
   zone de chaque combinaison, est écrit pour chaque cas (``ecart_fermees_max``).

Conventions : x depuis le bout GAUCHE de la barre (« la barre va de 0 à g + Σ portées + d ») ; f > 0 vers le bas (le
sens d'une charge v > 0) ; une console est encastrée en x = 0 (bout libre en x = L) — ce que le moteur confirme.
Combinaisons de service : méthode ELS, G + ΣQ à 100 % pour chaque arrangement des cas variables, chacun présent ou
absent. Poids propre : 78,6 kN/m³ × A, permanent, sur toute la barre (débords compris). Effort normal : ignoré (premier
ordre).

LA GARDE (tests/test_barre_moteur.py § 11) : le fichier figé porte l'empreinte (sha256) de CE fichier et celle de ses
propres résultats sous forme canonique (``canon``) ; le test recalcule les deux — un chiffre retouché à la main, ou cet
oracle modifié sans ses sorties regénérées, fait rougir.
"""
import datetime
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.optimize import minimize_scalar

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(RACINE, "tests", "ref_fleche_zones.json")

E = 210000.0            # N/mm²
GAMMA = 78.6e-6         # N/mm³ (78,6 kN/m³)
N_MIN = 1000            # éléments par zone, au moins
ECH = 8                 # sous-intervalles d'échantillonnage par élément
TOL_X = 1e-6            # mm : deux abscisses confondues
TOL_EX = 1e-7           # deux rapports (ou deux |f|) à 10⁻⁷ près sont ex aequo

# ------------------------------------------------------------------------------------------- les cas (des saisies du site)
# (nom : (titre, saisies)) — les chemins de ``api_web.profil.modifier`` sur ``P.nouvel_etat()`` (« profil » : par
# ``P.choisir_section``) ; R2 : la construction de tests/test_note_profil.py (``barre_r2``)


def _nu(k: str, x: str) -> list:
    """Les deux charges de la barre neuve, de la travée seule : leur début (« a ») ou leur fin (« b ») ramené à l'appui ``x`` —
    depuis le 24/12/2026, une charge qui couvre la barre couvre aussi le débord qu'on lui ajoute (profil._suivre) ; un débord NU
    se saisit donc, les barres de cet oracle restent celles de NA8."""
    return [(f"cas/{i}/charges/0/{k}", x) for i in (0, 1)]


CAS = {
    "defaut": ("La barre neuve : IPE 300 S235, deux appuis, 6,00 m, G 5 + Q 5 kN/m, poids propre", []),
    "K1": ("Console de 3,00 m, N = 50 kN", [("nom", "K1"), ("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1"),
                                            ("cas/0/N", "50")]),
    "K2": ("Console de 3,00 m, sans N", [("nom", "K2"), ("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1")]),
    "K2P": ("Console de 3,00 m, Q = 20 kN au bout", [("nom", "K2"), ("modele", "console"), ("travees/0", "3"),
                                                      ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "20"),
                                                      ("cas/1/charges/0/a", "3")]),
    "D1": ("6,00 m + débord droit de 2,00 m", [("nom", "D1"), ("debords/1", "2")] + _nu("b", "6")),
    "D2": ("4,00 m + débord droit de 3,00 m", [("nom", "D2"), ("travees/0", "4"), ("debords/1", "3")] + _nu("b", "4")),
    "D35": ("6,00 m + débord droit de 3,50 m", [("nom", "D35"), ("debords/1", "3.5")] + _nu("b", "6")),
    "DG": ("Débord gauche de 1,50 m + 6,00 m", [("nom", "DG"), ("debords/0", "1.5")] + _nu("a", "1.5")),
    "DG2": ("Débord gauche de 2,00 m + 6,00 m", [("nom", "DG"), ("debords/0", "2")] + _nu("a", "2")),
    "DGD": ("Débords de 1,50 m (gauche) et 2,00 m (droit)",
            [("nom", "DGD"), ("debords/0", "1.5"), ("debords/1", "2")] + _nu("a", "1.5") + _nu("b", "7.5")),
    "DD": ("Débords de 2,00 m des deux côtés", [("nom", "DD"), ("debords/0", "2"), ("debords/1", "2")] + _nu("a", "2") + _nu("b", "8")),
    "DD2": ("Débords de 1,50 m (gauche) et 2,50 m (droit)",
            [("nom", "DD2"), ("debords/0", "1.5"), ("debords/1", "2.5")] + _nu("a", "1.5") + _nu("b", "7.5")),
    "D1q": ("6,00 m + débord droit de 2,00 m chargé jusqu'au bout", [("nom", "D1q"), ("debords/1", "2"), ("cas/0/charges/0/b", "8"),
                                                                      ("cas/1/charges/0/b", "8")]),
    "C3": ("Continue, 3 × 6,00 m", [("nom", "C1"), ("modele", "continue"), ("travees/+", 1)]),
    "C3S": ("Continue, 3 × 6,00 m, SHS 400x400x12.5 (froid)", [("nom", "X60"), ("profil", "SHS 400x400x12.5 (froid)"),
                                                                ("modele", "continue"), ("travees/+", 1)]),
    "C5": ("Continue, 5 × 6,00 m, SHS 400x400x12.5 (froid)", [("nom", "Poutre principale du plancher haut R+1 a"),
                                                               ("profil", "SHS 400x400x12.5 (froid)"), ("modele", "continue"),
                                                               ("travees/+", 1), ("travees/+", 1), ("travees/+", 1)]),
    "CI": ("Continue, 6,00 + 3,00 m", [("nom", "CI"), ("modele", "continue"), ("travees/0", "6"), ("travees/1", "3")]),
    "CIP": ("Continue, 6,00 + 3,00 m, Q = 120 kN à 7,50 m", [("nom", "CIP"), ("modele", "continue"), ("travees/0", "6"),
                                                              ("travees/1", "3"), ("cas/1/charges/+", "P"),
                                                              ("cas/1/charges/1/a", "7.5"), ("cas/1/charges/1/v", "120")]),
    "CID": ("Continue, débord gauche de 0,50 m + 6,00 + 3,00 m", [("nom", "CID"), ("modele", "continue"), ("travees/0", "6"),
                                                                   ("travees/1", "3"), ("debords/0", "0.5")] + _nu("a", "0.5")),
    "C2D": ("Continue, 6,00 + 6,00 m + débord droit de 2,00 m", [("nom", "C2D"), ("modele", "continue"), ("debords/1", "2")] + _nu("b", "12")),
    "CA1": ("Continue HEA 200, 5,00 + 5,00 m, G = 20 kN sur l'appui central",
            [("nom", "CA1"), ("profil", "HEA 200"), ("modele", "continue"), ("travees/0", "5"), ("travees/1", "5"),
             ("appuis/ss", "80"), ("appuis/c", "20"), ("cas/0/charges/+", "P"), ("cas/0/charges/1/a", "5"),
             ("cas/0/charges/1/v", "20"), ("cas/0/charges/1/ss", "100")]),
    "AL": ("Continue, 6,00 + 6,00 m, Q sur la travée 1, Q2 sur la travée 2",
           [("nom", "AL"), ("modele", "continue"), ("cas/1/charges/0/b", "6"), ("cas/+", 1), ("cas/2/nom", "Q2"),
            ("cas/2/charges/0/a", "6"), ("cas/2/charges/0/b", "12")]),
    "U1": ("Charges vers le haut (−5 kN/m), sans poids propre", [("nom", "U1"), ("poids_propre", False),
                                                                 ("cas/0/charges/0/v", "-5"), ("cas/1/charges/0/v", "-5")]),
    "V2": ("Deux actions variables (Q, neige S)", [("nom", "V2"), ("cas/+", 1), ("cas/2/nom", "S"), ("cas/2/nature", "neige"),
                                                    ("cas/2/charges/0/v", "4")]),
    "E1": ("Eurocode 3 seul, Q + 10 kN à mi-portée", [("methodes", "ec3"), ("nom", "E1"), ("cas/1/charges/+", "P")]),
    "PR1": ("Poutre de reprise HEB 300, 4,00 m, ponctuelles", [("nom", "PR1"), ("profil", "HEB 300"), ("travees/0", "4"),
                                                               ("appuis/ss", "200"), ("appuis/c", "0"), ("cas/0/charges/0/type", "P"),
                                                               ("cas/0/charges/0/v", "300"), ("cas/1/charges/0/type", "P"),
                                                               ("cas/1/charges/0/v", "180"), ("cas/0/charges/0/ss", "0"),
                                                               ("cas/1/charges/0/ss", "0"), ("maintiens/0/x", "2")]),
    "AE1": ("IPE 750x134 S355, 8,00 m, G 60 kN/m", [("nom", "AE1"), ("profil", "IPE 750x134"), ("nuance", "S355"),
                                                     ("travees/0", "8"), ("cas/0/charges/0/v", "60")]),
    "R2": ("R2 du critère : G 2,42 kN/m + 10 kN, Q 15 kN à mi-portée, sans poids propre", "barre_r2"),
}
for _a in ("0.05", "0.1", "0.25", "0.5", "1", "3"):              # la série des débords courts, sur la barre neuve
    CAS[f"DC{_a.replace('.', '_')}"] = (f"6,00 m + débord droit de {_a.replace('.', ',')} m, non chargé",
                                        [("nom", f"DC{_a}"), ("debords/1", _a)] + _nu("b", "6"))
CAS["DC0_1q"] = ("6,00 m + débord droit de 0,10 m chargé jusqu'au bout", [("nom", "DCq"), ("debords/1", "0.1"),
                                                                          ("cas/0/charges/0/b", "6.1"), ("cas/1/charges/0/b", "6.1")])


def barres():
    """{nom : (titre, saisies ou construction, la barre telle que le moteur la reçoit)} — par le chemin de saisie du site."""
    sys.path.insert(0, RACINE)
    from api_web import profil as P  # noqa: E402 — les ENTRÉES seulement

    def r2():
        b = P.barre_neuve("R2")
        b.update(poids_propre=False, maintiens=[], appuis={"mode": "poses", "ss": 100.0, "c": 0.0, "detail": None})
        q_ = {"type": "q", "v": 2.42, "a": 0.0, "b": 6.0, "niveau": None}
        p_ = [{"type": "P", "v": v, "a": 3.0, "ss": 100.0, "niveau": None} for v in (10.0, 15.0)]
        b["cas"] = [dict(b["cas"][0], nom="G", charges=[q_, p_[0]]), dict(b["cas"][1], nom="Q", charges=[p_[1]])]
        return P.etat_de([b])

    out = {}
    for nom, (titre, saisies) in CAS.items():
        if saisies == "barre_r2":
            etat = r2()
        else:
            etat = P.nouvel_etat()
            for chemin, valeur in saisies:
                if chemin == "profil":
                    P.choisir_section(etat, "profil", valeur)
                else:
                    err = P.modifier(etat, chemin.split("/"), valeur)
                    assert err is None, (nom, chemin, valeur, err)
        assert len(etat["elements"]) == 1, nom
        out[nom] = (titre, saisies, json.loads(json.dumps(etat["elements"][0])))
    return out


# --------------------------------------------------------------------------------------------------- le modèle
class Barre:
    def __init__(self, el, cat):
        self.nom = el.get("nom")
        p = cat[el["profil"]]
        self.profil = el["profil"]
        self.A = p["A"] * 1e2                       # mm²
        self.I = p["Iy"] * 1e4                      # mm⁴
        self.EI = E * self.I
        if el.get("position", "horizontale") != "horizontale":
            raise NotImplementedError("position non horizontale : hors de l'oracle")
        self.q_pp = GAMMA * self.A if el.get("poids_propre") else 0.0    # N/mm
        self.modele = el["modele"]
        L = [1000.0 * t for t in el["travees"]]
        g, d = (1000.0 * v for v in (el.get("debords") or [0.0, 0.0]))
        self.travees, self.g, self.d = L, g, d
        if self.modele == "console":
            assert len(L) == 1 and g == 0 and d == 0, "console : une longueur, sans débord"
            self.appuis = []
            self.encastrement = 0.0
            self.Ltot = L[0]
            self.zones = [dict(id="K", nom="console", debut=0.0, fin=L[0], longueur=L[0], L_ref=2 * L[0],
                               origine="2 × console")]
        elif self.modele in ("appuis", "continue"):
            xs = [g]
            for t in L:
                xs.append(xs[-1] + t)
            self.appuis = xs
            self.encastrement = None
            self.Ltot = xs[-1] + d
            z = []
            if g > 0:
                z.append(dict(id="DG", nom="débord gauche", debut=0.0, fin=g, longueur=g, L_ref=2 * g, origine="2 × débord"))
            for i, t in enumerate(L):
                z.append(dict(id=f"T{i + 1}", nom=f"travée {i + 1}", debut=xs[i], fin=xs[i + 1], longueur=t, L_ref=t,
                              origine="portée"))
            if d > 0:
                z.append(dict(id="DD", nom="débord droit", debut=xs[-1], fin=self.Ltot, longueur=d, L_ref=2 * d,
                              origine="2 × débord"))
            self.zones = z
        else:
            raise NotImplementedError(f"modèle {self.modele!r} hors de l'oracle")
        # les cas : [(nom, nature, [charges en N, mm])]
        self.cas = []
        for c in el["cas"]:
            ch = []
            for k in c["charges"]:
                if k["type"] == "q":
                    ch.append(("q", float(k["v"]), 1000.0 * k["a"], 1000.0 * k["b"]))
                elif k["type"] == "P":
                    ch.append(("P", 1000.0 * float(k["v"]), 1000.0 * k["a"]))
                else:
                    raise NotImplementedError(f"charge {k['type']!r} hors de l'oracle")
            self.cas.append((c["nom"], c["nature"], ch))
        if self.q_pp:
            self.cas.insert(0, ("pp", "permanent", [("q", self.q_pp, 0.0, self.Ltot)]))

    def combinaisons(self):
        """Méthode ELS : G + ΣQ à 100 %, chaque arrangement des cas variables (présent ou absent)."""
        perm = [i for i, c in enumerate(self.cas) if c[1] == "permanent"]
        var = [i for i, c in enumerate(self.cas) if c[1] != "permanent"]
        noms_perm = [self.cas[i][0] for i in perm if self.cas[i][0] != "pp"] or ["pp"]
        out = []
        for r in range(len(var) + 1):
            for sous in itertools.combinations(var, r):
                nom = " + ".join(noms_perm + [self.cas[i][0] for i in sous])
                out.append((nom, perm + list(sous)))
        return out


# --------------------------------------------------------------------------------------------------- 1. déplacements
class MEF:
    """Rigidité d'Euler-Bernoulli (éléments d'Hermite), maillage fin ; le système est résolu en précision ÉTENDUE
    (long double, 64 bits de mantisse) par un Cholesky en bande : à 1 000 éléments par zone et plus, le double seul perd
    jusqu'à 3·10⁻⁴ en relatif (conditionnement en N⁴)."""

    def __init__(self, b: Barre):
        self.b = b
        LD = np.longdouble
        bp = {0.0, b.Ltot}
        bp.update(b.appuis)
        for z in b.zones:
            bp.update((z["debut"], z["fin"]))
        for _, _, ch in b.cas:
            for k in ch:
                bp.update(k[2:])
        bp = sorted(bp)
        pts = [bp[0]]
        for x in bp[1:]:
            if x - pts[-1] > TOL_X:
                pts.append(x)
        bp = pts
        nodes = [LD(bp[0])]
        for x0, x1 in zip(bp[:-1], bp[1:]):
            zl = next(z["longueur"] for z in b.zones if z["debut"] - TOL_X <= x0 and x1 <= z["fin"] + TOL_X)
            n = max(1, math.ceil((x1 - x0) / (zl / N_MIN) - 1e-9))
            nodes.extend([LD(x0) + (LD(x1) - LD(x0)) * LD(i) / LD(n) for i in range(1, n + 1)])
        self.xl = np.array(nodes, dtype=LD)
        self.x = self.xl.astype(float)
        self.hl = np.diff(self.xl)
        self.h = self.hl.astype(float)
        self.ne = len(self.h)
        nd = 2 * len(self.x)
        self.EIl = LD(E) * LD(b.I)
        fixes = set()
        for xa in b.appuis:
            fixes.add(2 * self.noeud(xa))
        if b.encastrement is not None:
            n0 = self.noeud(b.encastrement)
            fixes.update((2 * n0, 2 * n0 + 1))
        libres = np.array(sorted(set(range(nd)) - fixes))
        red = -np.ones(nd, dtype=int)
        red[libres] = np.arange(len(libres))
        self.libres, self.red, self.nd, self.nf = libres, red, nd, len(libres)
        # matrice réduite, en bande (stockage inférieur : B[i, k] = K[i, i − k]), en long double
        h = self.hl
        c = self.EIl / h ** 3
        km = np.empty((self.ne, 4, 4), dtype=LD)
        km[:, 0, 0] = 12 * c;      km[:, 0, 1] = 6 * h * c;      km[:, 0, 2] = -12 * c;     km[:, 0, 3] = 6 * h * c  # noqa: E702
        km[:, 1, 1] = 4 * h * h * c; km[:, 1, 2] = -6 * h * c;   km[:, 1, 3] = 2 * h * h * c  # noqa: E702
        km[:, 2, 2] = 12 * c;      km[:, 2, 3] = -6 * h * c  # noqa: E702
        km[:, 3, 3] = 4 * h * h * c
        for i in range(4):
            for j in range(i):
                km[:, i, j] = km[:, j, i]
        dof = 2 * np.arange(self.ne)[:, None] + np.arange(4)[None, :]
        r = red[dof]
        p = 3
        B = np.zeros((self.nf, p + 1), dtype=LD)
        for i in range(4):
            for j in range(4):
                ri, rj = r[:, i], r[:, j]
                m = (ri >= 0) & (rj >= 0) & (ri >= rj)
                np.add.at(B, (ri[m], ri[m] - rj[m]), km[m, i, j])
        self.p = p
        self.L = self._cholesky(B, p)
        F = np.stack([self._second_membre(ch) for _, _, ch in b.cas], axis=1)
        self.qe = np.stack([self._q_elements(ch) for _, _, ch in b.cas], axis=1)
        Ur = self._resoudre(F[libres])
        self.U = np.zeros((nd, len(b.cas)), dtype=LD)
        self.U[libres] = Ur

    @staticmethod
    def _cholesky(B, p):
        n = B.shape[0]
        L = B.copy()
        for j in range(n):
            s = L[j, 0]
            for k in range(1, min(p, j) + 1):
                s -= L[j, k] * L[j, k]
            if not s > 0:
                raise ArithmeticError("matrice non définie positive (barre instable ?)")
            dj = np.sqrt(s)
            L[j, 0] = dj
            for i in range(j + 1, min(n, j + p + 1)):
                s = L[i, i - j]
                for m in range(max(0, i - p), j):
                    s -= L[i, i - m] * L[j, j - m]
                L[i, i - j] = s / dj
        return L

    def _resoudre(self, F):
        L, p, n = self.L, self.p, self.nf
        y = F.copy()
        for i in range(n):
            for m in range(max(0, i - p), i):
                y[i] -= L[i, i - m] * y[m]
            y[i] /= L[i, 0]
        x = y
        for i in range(n - 1, -1, -1):
            for m in range(i + 1, min(n - 1, i + p) + 1):
                x[i] -= L[m, m - i] * x[m]
            x[i] /= L[i, 0]
        return x

    def noeud(self, xa):
        i = int(np.argmin(np.abs(self.x - xa)))
        assert abs(self.x[i] - xa) <= TOL_X, (xa, self.x[i])
        return i

    def _q_elements(self, charges):
        xm = 0.5 * (self.x[:-1] + self.x[1:])
        qe = np.zeros(self.ne, dtype=np.longdouble)
        for k in charges:
            if k[0] == "q":
                _, v, a, bb = k
                qe[(xm > a) & (xm < bb)] += np.longdouble(v)
        return qe

    def _second_membre(self, charges):
        F = np.zeros(self.nd, dtype=np.longdouble)
        for k in charges:
            if k[0] == "P":
                F[2 * self.noeud(k[2])] += np.longdouble(k[1])
        qe, h = self._q_elements(charges), self.hl
        e = np.arange(self.ne)
        np.add.at(F, 2 * e, qe * h / 2)
        np.add.at(F, 2 * e + 1, qe * h * h / 12)
        np.add.at(F, 2 * e + 2, qe * h / 2)
        np.add.at(F, 2 * e + 3, -qe * h * h / 12)
        return F

    def champ(self, idx, xs):
        """La flèche exacte (mm) aux abscisses xs (mm) pour la combinaison des cas idx."""
        U = self.U[:, idx].sum(axis=1)
        qe = self.qe[:, idx].sum(axis=1)
        xs = np.atleast_1d(np.asarray(xs, dtype=float))
        e = np.clip(np.searchsorted(self.x, xs, side="right") - 1, 0, self.ne - 1)
        h = self.hl[e]
        s = (xs.astype(np.longdouble) - self.xl[e]) / h
        w1, t1, w2, t2 = U[2 * e], U[2 * e + 1], U[2 * e + 2], U[2 * e + 3]
        N1 = 1 - 3 * s ** 2 + 2 * s ** 3
        N2 = h * (s - 2 * s ** 2 + s ** 3)
        N3 = 3 * s ** 2 - 2 * s ** 3
        N4 = h * (-s ** 2 + s ** 3)
        w = N1 * w1 + N2 * t1 + N3 * w2 + N4 * t2 + qe[e] * h ** 4 * s ** 2 * (1 - s) ** 2 / (24 * self.EIl)
        return w.astype(float)

    def echantillons(self, z):
        """Les points de lecture d'une zone : ses nœuds et ECH − 1 points dans chaque élément."""
        m = (self.x >= z["debut"] - TOL_X) & (self.x <= z["fin"] + TOL_X)
        xn = self.x[m]
        s = np.linspace(0, 1, ECH + 1)[:-1]
        xs = (xn[:-1, None] + np.diff(xn)[:, None] * s[None, :]).ravel()
        return np.append(xs, xn[-1])


# --------------------------------------------------------------------------------------------------- 2. formules fermées
class Fermees:
    """Clapeyron + superposition. Chaque charge répartie doit couvrir des zones ENTIÈRES (c'est le cas de la liste)."""

    def __init__(self, b: Barre):
        self.b = b

    def _par_zone(self, charges):
        """{id de zone: (q uniforme sur toute la zone, [(P, a local depuis le début de zone)])}"""
        out = {z["id"]: [0.0, []] for z in self.b.zones}
        for k in charges:
            if k[0] == "q":
                _, v, a, bb = k
                for z in self.b.zones:
                    lo, hi = max(a, z["debut"]), min(bb, z["fin"])
                    if hi - lo <= TOL_X:
                        continue
                    if abs(lo - z["debut"]) > TOL_X or abs(hi - z["fin"]) > TOL_X:
                        raise NotImplementedError("charge répartie partielle sur une zone : hors des formules fermées")
                    out[z["id"]][0] += v
            else:
                _, P, a = k
                if any(abs(a - xa) <= TOL_X for xa in self.b.appuis):
                    continue                                   # sur un appui : aucune flèche
                z = next(z for z in self.b.zones if z["debut"] - TOL_X <= a <= z["fin"] + TOL_X)
                out[z["id"]][1].append((P, a - z["debut"]))
        return out

    def fonction(self, idx):
        """w(x) (mm) de la combinaison des cas idx, x en mm depuis le bout gauche, par les formules fermées."""
        b, EI = self.b, self.b.EI
        ch = [k for i in idx for k in b.cas[i][2]]
        pz = self._par_zone(ch)
        if b.modele == "console":
            q, Ps = pz["K"]
            L = b.travees[0]

            def w(x):
                x = np.asarray(x, dtype=float)
                r = q * x ** 2 * (6 * L * L - 4 * L * x + x * x) / (24 * EI)
                for P, a in Ps:
                    r = r + np.where(x <= a, P * x ** 2 * (3 * a - x) / (6 * EI), P * a ** 2 * (3 * x - a) / (6 * EI))
                return r
            return w, {}
        n = len(b.travees)

        def m_debord(idz):
            """le moment sur l'appui de rive dû au débord (positif : fibre inférieure tendue)"""
            if idz not in pz:
                return 0.0
            q, Ps = pz[idz]
            c = b.g if idz == "DG" else b.d
            mom = q * c * c / 2 + sum(P * (c - a if idz == "DG" else a) for P, a in Ps)
            return -mom
        M = np.zeros(n + 1)
        M[0], M[n] = m_debord("DG"), m_debord("DD")

        def theta0(i):
            """rotations d'extrémité (gauche, droite) de la travée i, simplement appuyée, sous ses charges : w'(0), w'(L)"""
            q, Ps = pz[f"T{i + 1}"]
            L = b.travees[i]
            tl, tr = q * L ** 3 / (24 * EI), -q * L ** 3 / (24 * EI)
            for P, a in Ps:
                bb = L - a
                tl += P * a * bb * (L + bb) / (6 * EI * L)
                tr += -P * a * bb * (L + a) / (6 * EI * L)
            return tl, tr
        th = [theta0(i) for i in range(n)]
        if n > 1:
            A = np.zeros((n - 1, n - 1))
            r = np.zeros(n - 1)
            for k in range(1, n):          # appui intérieur k, entre la travée k (à gauche, index k−1) et k+1 (index k)
                Li, Lj = b.travees[k - 1], b.travees[k]
                row = k - 1
                A[row, row] = 2 * (Li + Lj)
                r[row] = 6 * EI * (th[k - 1][1] - th[k][0])
                if k - 1 >= 1:
                    A[row, row - 1] = Li
                else:
                    r[row] -= Li * M[0]
                if k + 1 <= n - 1:
                    A[row, row + 1] = Lj
                else:
                    r[row] -= Lj * M[n]
            M[1:n] = np.linalg.solve(A, r)

        def w_travee(i, xl):
            q, Ps = pz[f"T{i + 1}"]
            L = b.travees[i]
            MA, MB = M[i], M[i + 1]
            r = q * xl * (L ** 3 - 2 * L * xl ** 2 + xl ** 3) / (24 * EI)
            for P, a in Ps:
                bb = L - a
                r = r + np.where(xl <= a, P * bb * xl * (L * L - bb * bb - xl * xl) / (6 * EI * L),
                                 P * a * (L - xl) * (L * L - a * a - (L - xl) ** 2) / (6 * EI * L))
            r = r + (MA * xl * (L - xl) * (2 * L - xl) + MB * xl * (L * L - xl * xl)) / (6 * EI * L)
            return r

        # rotations sur les appuis de rive (avec les moments)
        tl1 = th[0][0] + b.travees[0] / (6 * EI) * (2 * M[0] + M[1])
        trn = th[n - 1][1] - b.travees[n - 1] / (6 * EI) * (M[n - 1] + 2 * M[n])

        def w_console(q, Ps, c, s):
            r = q * s ** 2 * (6 * c * c - 4 * c * s + s * s) / (24 * EI)
            for P, a in Ps:
                r = r + np.where(s <= a, P * s ** 2 * (3 * a - s) / (6 * EI), P * a ** 2 * (3 * s - a) / (6 * EI))
            return r

        def w(x):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            out = np.zeros_like(x)
            for z in b.zones:
                m = (x >= z["debut"] - TOL_X) & (x <= z["fin"] + TOL_X)
                if not m.any():
                    continue
                if z["id"] == "DG":
                    q, Ps = pz["DG"]
                    s = b.g - x[m]
                    Ps_s = [(P, b.g - a) for P, a in Ps]           # distance à l'appui
                    out[m] = -tl1 * s + w_console(q, Ps_s, b.g, s)
                elif z["id"] == "DD":
                    q, Ps = pz["DD"]
                    s = x[m] - b.appuis[-1]
                    out[m] = trn * s + w_console(q, Ps, b.d, s)
                else:
                    i = int(z["id"][1:]) - 1
                    out[m] = w_travee(i, x[m] - z["debut"])
            return out
        return w, {"M_appuis_kNm": (M / 1e6).tolist(), "rotation_rive_gauche": tl1, "rotation_rive_droite": trn}


# --------------------------------------------------------------------------------------------------- lecture par zone
def maximum(fn, xs, lo, hi):
    """La plus grande |w| d'une fonction sur [lo, hi] : échantillons, puis affinage (Brent borné) autour du meilleur."""
    v = fn(xs)
    k = int(np.argmax(np.abs(v)))
    best_x, best_v = float(xs[k]), float(v[k])
    pas = float(np.max(np.diff(xs))) if len(xs) > 1 else 0.0
    a, c = max(lo, best_x - 2 * pas), min(hi, best_x + 2 * pas)
    if c - a > 1e-9:
        r = minimize_scalar(lambda t: -abs(float(fn(np.array([t]))[0])), bounds=(a, c), method="bounded",
                            options={"xatol": 1e-6})
        vr = float(fn(np.array([r.x]))[0])
        if abs(vr) > abs(best_v):
            best_x, best_v = float(r.x), vr
    return best_x, best_v


def sig4(v):
    return float(f"{v:.4g}")


def entier(r):
    return int(math.floor(r + 0.5))


def calculer(el, cat):
    """L'oracle d'une barre : ses zones, la zone qui GOUVERNE (le plus petit L_ref/|f|, toutes zones et toutes
    combinaisons ; ex aequo à TOL_EX près : la plus à gauche, les autres listées), l'enveloppe de chaque zone, la règle
    d'avant (la plus grande |f| de la barre, rapportée à max(plus grande travée × (2 si console), 2 × chaque débord)) et
    le plus grand écart des formules fermées aux déplacements."""
    b = Barre(el, cat)
    mef = MEF(b)
    fer = Fermees(b)
    zones = [dict(id=z["id"], nom=z["nom"], debut_m=z["debut"] / 1000, fin_m=z["fin"] / 1000, longueur_m=z["longueur"] / 1000,
                  L_ref_m=z["L_ref"] / 1000, origine=z["origine"],
                  elements=int(np.sum((mef.x[:-1] >= z["debut"] - TOL_X) & (mef.x[1:] <= z["fin"] + TOL_X))))
             for z in b.zones]
    lu = {}                         # (combinaison, zone) : (x, w des déplacements, w des formules fermées au même maximum)
    candidats, glob, ecart = [], None, 0.0
    for cnom, idx in b.combinaisons():
        wf, _info = fer.fonction(idx)
        for z in b.zones:
            xm, vm = maximum(lambda t: mef.champ(idx, t), mef.echantillons(z), z["debut"], z["fin"])
            _xf, vf = maximum(wf, np.linspace(z["debut"], z["fin"], 20001), z["debut"], z["fin"])
            f = abs(vm)
            if f > 0:
                ecart = max(ecart, abs(abs(vf) - f) / f)
                candidats.append((z["L_ref"] / f, cnom, z, xm, vm))
            lu[(cnom, z["id"])] = (xm, vm, vf)
            if glob is None or f > abs(glob[2]) * (1 + TOL_EX):
                glob = (cnom, xm, vm, z)
    candidats.sort(key=lambda t: t[0])
    gouv = None
    if candidats:
        r0 = candidats[0][0]
        ex = sorted([c for c in candidats if abs(c[0] - r0) <= TOL_EX * r0], key=lambda c: (c[3], c[1]))
        rap, cnom, z, xm, vm = ex[0]                    # ex aequo : la plus à gauche
        gouv = dict(zone=z["id"], combinaison=cnom, f_mm_exact=round(abs(vm), 9), f_mm_fermees=round(abs(lu[(cnom, z["id"])][2]), 9),
                    x_m=round(xm / 1000, 4), signe="+" if vm > 0 else "-", L_ref_m=z["L_ref"] / 1000, longueur_m=z["longueur"] / 1000,
                    facteur=2 if z["origine"] != "portée" else 1, rapport=round(rap, 2),
                    ex_aequo=[dict(zone=c[2]["id"], combinaison=c[1], x_m=round(c[3] / 1000, 4)) for c in ex[1:]])
    par_zone = {}
    for z in b.zones:                                   # par zone : l'enveloppe sur les combinaisons
        cnom, (xm, vm, _vf) = max(((c, lu[(c, z["id"])]) for c, _ in b.combinaisons()), key=lambda t: abs(t[1][1]))
        f = abs(vm)
        par_zone[z["id"]] = dict(combinaison=cnom, f_mm_exact=round(f, 9), x_m=round(xm / 1000, 4),
                                 signe="+" if vm > 0 else "-" if vm < 0 else "0",
                                 rapport=None if f == 0 else round(z["L_ref"] / f, 2))
    portee = max([max(b.travees) * (2 if b.modele == "console" else 1)] + [2 * v for v in (b.g, b.d) if v > 0])
    cnom, xg, vg, zg = glob
    avant = dict(portee_m=portee / 1000, f_mm_exact=round(abs(vg), 9), x_m=round(xg / 1000, 4), combinaison=cnom, zone=zg["id"],
                 rapport=None if vg == 0 else round(portee / abs(vg), 2))
    return dict(zones=zones, gouverne=gouv, par_zone=par_zone, regle_d_avant=avant, ecart_fermees_max=float(f"{ecart:.3g}"))


def canon(d) -> bytes:
    """La forme CANONIQUE d'un résultat (clés triées, séparateurs fixes) : celle que l'empreinte des résultats hache, et
    que tests/test_barre_moteur.py § 11 refait."""
    return json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def main():
    t0 = time.time()
    cat = {p["nom"]: p for p in json.load(open(os.path.join(RACINE, "acier/donnees/profiles.json"), encoding="utf-8"))["profils"]}
    meta = dict(
        E_N_mm2=E, poids_volumique_kN_m3=78.6, elements_par_zone_min=N_MIN, lectures_par_element=ECH, ex_aequo_relatif=TOL_EX,
        conventions="x en m depuis le bout gauche de la barre ; f > 0 vers le bas ; console encastrée en x = 0 ; "
                    "f_mm_exact : |f| en mm à 9 décimales (déplacements, long double) ; f_mm_fermees : les formules fermées au "
                    "même maximum ; rapport = L_ref / |f|",
        combinaisons="méthode ELS : G + ΣQ à 100 %, chaque arrangement des cas variables (présent ou absent), le poids propre dans G",
        L_ref="travée : sa portée ; débord et console : 2 × leur longueur (décision du 14/12/2026) ; la zone qui gouverne : le "
              "plus petit L_ref/|f| (décision du 15/12/2026) ; ex aequo : la plus à gauche, les autres dans ex_aequo",
        zones="id : T1, T2… (travées), DG et DD (débords gauche et droit), K (console)")
    cas = {}
    for nom, (titre, saisies, el) in barres().items():
        t = time.time()
        res = calculer(el, cat)
        cas[nom] = dict(titre=titre, saisies=saisies if isinstance(saisies, list) else None,
                        construction=None if isinstance(saisies, list) else "tests/test_note_profil.py, barre_r2",
                        barre=el, **res)
        g = res["gouverne"]
        print(f"{nom:8s} {time.time() - t:6.1f} s  gouverne {g['zone']:3s} {g['combinaison']:10s} |f| {g['f_mm_exact']:9.4f} mm  "
              f"x {g['x_m']:7.3f} m  L_ref {g['L_ref_m']:5.2f}  L/{g['rapport']:9.2f}  fermées {res['ecart_fermees_max']:.1e}  "
              f"| avant L/{res['regle_d_avant']['rapport']}", flush=True)
    corps = dict(meta=meta, cas=cas)
    commit = subprocess.run(["git", "-C", RACINE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = dict(titre="Oracle de la flèche de service du choix de profilé, zone par zone (outils/oracle_fleche_zones.py)",
               genere=dict(date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), commit=commit, python=platform.python_version(),
                           numpy=np.__version__, scipy=scipy.__version__, duree_s=round(time.time() - t0, 1)),
               empreinte_oracle_py=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               empreinte_resultats=hashlib.sha256(canon(corps)).hexdigest(), **corps)
    with open(SORTIE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")
    print(f"{len(cas)} cas écrits dans {os.path.relpath(SORTIE, RACINE)} ({round(time.time() - t0, 1)} s)")


if __name__ == "__main__":
    main()
