# -*- coding: utf-8 -*-
"""ORACLE RATIONNEL des extrêmes d'une barre du choix de profilé (lot DH, plan G2 et K7.1, 16/12/2026) — lancé à la main ;
Python seul (fractions, decimal) : ni numpy, ni scipy, ni le moteur, ni rdm pour CALCULER. Ses sorties sont figées dans
tests/donnees/barre_extremes_exacts.json, que tests/test_barre_extremes.py lit avec ``json`` seulement.

    /usr/bin/python3.12 outils/oracle_extremes_exacts.py      (quelques minutes ; réécrit tests/donnees/barre_extremes_exacts.json)

POURQUOI UN FICHIER À CÔTÉ de outils/oracle_fleche_zones.py : celui-là (long double, formules fermées) est FIGÉ avec ses
sorties (tests/ref_fleche_zones.json) et tests/test_barre_moteur.py § 11 (C6) vérifie l'empreinte sha256 du FICHIER ; le
modifier ferait tomber C6 et obligerait à regénérer l'oracle figé de NA8, que le lot DH ne touche pas (« l'oracle figé n'est
PAS resserré : une grille fine le passerait »). L'oracle rationnel est donc ICI ; il lit les 35 barres de l'oracle figé
dans tests/ref_fleche_zones.json (leurs ENTRÉES : « barre »), sans importer son script.

LA MÉTHODE (exacte) : poutre d'Euler-Bernoulli, méthode des déplacements en nombres RATIONNELS (fractions.Fraction) ; un
nœud à chaque appui, bout de barre, début et fin de charge répartie, charge ponctuelle et couple ; dans chaque élément le
champ EXACT (fonctions d'Hermite + solution particulière de l'élément bi-encastré sous sa charge linéaire). La flèche w
est donc un polynôme de degré ≤ 5 par élément, le moment M = −EI·w'' de degré ≤ 3, l'effort tranchant V = M' de degré ≤ 2.
Un EXTRÊME est cherché exactement : aux bouts de chaque élément (des deux côtés d'une discontinuité) et aux racines réelles
de la dérivée dans l'élément — isolées par récurrence sur les dérivées (entre deux racines de p', p est monotone), puis
resserrées par dichotomie en nombres rationnels jusqu'à 2⁻¹¹⁰ de la longueur de l'élément. Les valeurs sont écrites en
chaînes décimales à 12 chiffres significatifs.

Conventions (rdm/poutres.py) : x depuis le bout gauche ; charge vers le bas > 0 ; flèche > 0 vers le bas ; couple > 0
horaire ; « tri » croissante : 0 en a → v en b ; M > 0 quand la fibre basse est tendue (M = −EI·w''). Unités : m, kN,
kN·m ; EI en kN·m² ; E = 210 000 N/mm² (EN 1993-1-1 3.2.6) ; poids propre 78,6 kN/m³ × A (docs/acier/BARRES_ACIER.md).

CE QUI EST FIGÉ, barre par barre :
- « service » : la flèche de service retenue — le plus petit L_ref/|f| sur toutes les zones (une travée à sa portée, une
  console et un débord à 2 × leur longueur) et toutes les combinaisons G + ΣQ (chaque cas variable présent ou absent) ;
  f (mm, signée), x (m), le rapport L_ref/|f|, la zone ; et les lectures ex aequo à 10⁻⁶ près (une barre symétrique) ;
- « elu » (un seul cas variable au plus) : pour chaque jeu de facteurs (1,35 ou 1,00 par SOURCE permanente ; 0 ou 1,5
  pour le cas variable — l'expression (6.10) avec une seule action variable, NBN EN 1990 ANB:2021 tableau A1.2(B)), le
  plus grand |M| et le plus grand |V| de la barre (et leur x), le plus grand et le plus petit M et V SIGNÉS (le haut et
  le bas des enveloppes, que le dessin cote), le plus grand |M| — et le haut et le bas SIGNÉS de M : le domaine de la
  formule (E.1), un moment d'un seul signe — entre chaque paire de bornes (bouts de la barre, appuis
  et maintiens de tout genre : les tronçons de M_cr et de 6.61/6.62, les sous-tronçons de la formule (E.1)), et le plus
  grand |w| de chaque travée (le δ de C_mi,0, tableau A.2) — les extrêmes signés et les bornes de tout tronçon : la garde
  étendue de K7.1 (lot DH, 16/12/2026). Une SOURCE : des cas permanents de même répartition (charges proportionnelles,
  aux mêmes abscisses — le poids propre et un G uniforme sur toute la barre) reçoivent le même γ, comme dans le moteur
  (acier/barre/combinaisons.py : la règle écrite ici, pas importée). Les barres : les cas construits (dont deux à
  MAINTIENS sur une continue et sur une barre à débord, avec compression : (E.1) et C_mi,0) et, pour chacune des 150
  barres dures, la même barre réduite à son cas permanent et à son PREMIER cas variable (« dure_elu/… » : constat de
  relecture du 16/12/2026 — l'ELU ne se comparait que sur 4 barres).

- « bibliotheque/… » : trois poutres de la Bibliothèque Autres (E·I saisi, facteur 1), la référence EXACTE de
  tests/test_notation_fleche.py (le plus petit L_i/|f_i| travée par travée, une console à 2 × sa longueur).

LA GARDE (tests/test_barre_extremes.py) : le fichier figé porte l'empreinte sha256 de CE fichier et celle de ses résultats
sous forme canonique ; la suite recalcule les deux — un chiffre retouché à la main, ou cet oracle modifié sans ses
sorties regénérées, fait rougir.
"""
import copy
import datetime
import hashlib
import itertools
import json
import os
import platform
import random
import sys
from decimal import Decimal, localcontext
from fractions import Fraction as F

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json")
FIGE = os.path.join(RACINE, "tests", "ref_fleche_zones.json")
CATALOGUE = os.path.join(RACINE, "acier", "donnees", "profiles.json")

E_MPA = F(210000)
GAMMA = F("78.6")                    # kN/m³
FACTEUR_BOUT_LIBRE = 2               # (la convention de la décision du 14/12/2026 : console et débord à 2 × leur longueur)
EX_AEQUO = F(1, 10 ** 6)             # deux rapports à 10⁻⁶ près : ex aequo (la suite accepte l'une ou l'autre)
BITS = 110                           # la dichotomie s'arrête à 2⁻ᴮᴵᵀˢ de la longueur de l'élément
GRAINE = 20261216                    # les 150 barres « dures » (le générateur de la vérification D, 16/12/2026)
N_DURES = 150


def fr(x):
    """Une saisie (flottant) → sa valeur DÉCIMALE exacte (0.1 → 1/10)."""
    return x if isinstance(x, F) else F(repr(float(x)))


def d12(x) -> str:
    """Un rationnel en chaîne décimale à 12 chiffres significatifs."""
    with localcontext() as c:
        c.prec = 60
        v = Decimal(x.numerator) / Decimal(x.denominator)
        return format(v, ".12g") if v != 0 else "0"


# ------------------------------------------------------------------ polynômes en s (coefficients Fraction, degré croissant)
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def pscale(a, k):
    return [c * k for c in a]


def pmul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def pint(a, lo, hi):
    return sum(c * (hi ** (i + 1) - lo ** (i + 1)) / (i + 1) for i, c in enumerate(a))


def pder(a):
    return [c * i for i, c in enumerate(a)][1:] or [F(0)]


def pval(a, s):
    r = F(0)
    for c in reversed(a):
        r = r * s + c
    return r


def _degre(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def racines(p, lo, hi):
    """Les racines réelles de p dans ]lo, hi[, EXACTES à 2⁻ᴮᴵᵀˢ·(hi − lo) près : la récurrence sur les dérivées découpe
    [lo, hi] en morceaux où p est monotone ; une racine est dans un morceau où p change de signe, et la dichotomie
    (rationnelle) la resserre. Un polynôme nul : aucune racine (il est constant)."""
    p = _degre(p)
    if len(p) <= 1:
        return []
    if len(p) == 2:
        r = -p[0] / p[1]
        return [r] if lo < r < hi else []
    bornes = [lo] + racines(pder(p), lo, hi) + [hi]
    out = []
    tol = (hi - lo) / F(2) ** BITS
    for u, v in zip(bornes, bornes[1:]):
        pu, pv = pval(p, u), pval(p, v)
        if pu == 0:
            if lo < u < hi and (not out or out[-1] != u):
                out.append(u)
            continue
        if pu * pv > 0 or pv == 0:
            continue
        a, b = u, v
        while b - a > tol:
            m = (a + b) / 2
            pm = pval(p, m)
            if pm == 0:
                a = b = m
                break
            if (pm > 0) == (pu > 0):
                a = m
            else:
                b = m
        out.append((a + b) / 2)
    return out


def gauss(A):
    n = len(A)
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        for r in range(c + 1, n):
            if A[r][c]:
                f = A[r][c] / piv
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    x = [F(0)] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum(A[r][j] * x[j] for j in range(r + 1, n))) / A[r][r]
    return x


# ------------------------------------------------------------------ la section
def proprietes(barre, cat):
    """(A en mm², I_y en mm⁴) : le catalogue (cm², cm⁴), ou un PRS par ses trois plats (cordons non comptés)."""
    if barre.get("prs"):
        p = barre["prs"]
        b1, t1, hw, tw, b2, t2 = (fr(p[k]) for k in ("b1", "t1", "hw", "tw", "b2", "t2"))
        parts = [(b2 * t2, t2 / 2, b2 * t2 ** 3 / 12), (hw * tw, t2 + hw / 2, tw * hw ** 3 / 12),
                 (b1 * t1, t2 + hw + t1 / 2, b1 * t1 ** 3 / 12)]
        A = sum(a for a, _, _ in parts)
        zg = sum(a * z for a, z, _ in parts) / A
        return A, sum(i0 + a * (z - zg) ** 2 for a, z, i0 in parts)
    p = cat[barre["profil"]]
    return fr(p["A"]) * 100, fr(p["Iy"]) * 10000


# ------------------------------------------------------------------ les sources permanentes (la règle du moteur, écrite ici)
def repartition(c):
    """La RÉPARTITION d'un cas — la règle d'acier/barre/combinaisons._repartition, écrite ici (pas importée) : {(genre, a, b,
    sens, niveau, introduction, s_s, contact): Σ valeur} avec N et N par tronçon, sans les valeurs nulles ; None sans la clé
    « charges »."""
    if "charges" not in c:
        return None
    r = {}

    def ajouter(k, v):
        r[k] = r.get(k, 0.0) + float(v)

    for ch in c.get("charges") or []:
        bout = ch.get("b")
        ajouter((ch.get("type"), round(float(ch.get("a", 0.0)), 9), None if bout is None else round(float(bout), 9), ch.get("sens"),
                 ch.get("niveau"), ch.get("introduction"), ch.get("ss"), ch.get("contact")), ch.get("v", 0.0))
    ajouter(("N",), c.get("N") or 0.0)
    for t in c.get("N_troncons") or []:
        ajouter(("N_troncon", round(float(t["x2"]), 9)), t["N"])
    return {k: v for k, v in r.items() if v != 0.0}


def proportionnelles(r1, r2) -> bool:
    """Deux répartitions connues, aux mêmes clés, dans un même rapport k > 0 (à 10⁻⁹ près : la règle du moteur)."""
    if r1 is None or r2 is None or not r1 or set(r1) != set(r2):
        return False
    k0 = next(iter(r1))
    k = r2[k0] / r1[k0]
    return k > 0 and all(abs(r2[x] - k * r1[x]) <= 1e-9 * max(1.0, abs(r2[x])) for x in r1)


# ------------------------------------------------------------------ la barre
class Barre:
    """La barre résolue exactement, cas par cas (facteurs 1) ; les champs d'une combinaison s'en déduisent."""

    def __init__(self, barre, cat, EI=None):
        self.b = barre
        self.modele = barre["modele"]
        if self.modele not in ("console", "appuis", "continue", "enc_app", "bi_enc"):
            raise NotImplementedError(self.modele)
        self.travees = [fr(t) for t in barre["travees"]]
        g, d = (fr(v) for v in (barre.get("debords") or [0.0, 0.0])[:2])
        if self.modele not in ("appuis", "continue"):
            assert g == 0 and d == 0
        self.g, self.d = g, d
        if EI is None:
            A, I = proprietes(barre, cat)
            self.EI = E_MPA * I / F(10) ** 9                   # kN·m²
        else:                                                  # (la Bibliothèque : E·I saisi, sans poids propre)
            A, self.EI = F(0), fr(EI)
        par = barre.get("parametres") or {}
        assert "E" not in par or par["E"] in (None, 210000.0), par.get("E")
        if self.modele == "console":
            self.Lt = self.travees[0]
            self.appuis = []
        else:
            xs = [g]
            for t in self.travees:
                xs.append(xs[-1] + t)
            self.appuis = xs
            self.Lt = xs[-1] + d
        cas = []
        if barre.get("poids_propre", True):
            pos = barre.get("position") or "horizontale"
            if pos == "horizontale":
                fM = F(1)
            elif pos == "verticale":
                fM = F(0)
            else:
                raise NotImplementedError("barre inclinée : hors de l'oracle")
            q = GAMMA * A / F(10) ** 6 * fM
            cas.append(("Poids propre", "permanent", [("q", q, F(0), self.Lt)] if q else []))
            # (sa répartition, pour les SOURCES : celle du moteur — au centre de gravité, N = q·L·sin α, ici 0 ou q·L)
            pp = GAMMA * A / F(10) ** 6
            reps = [repartition({"N": float(pp * self.Lt * (1 - fM)), "charges": [{"type": "q", "v": float(q), "a": 0.0,
                                                                                  "b": float(self.Lt), "niveau": "gravite"}] if q else []})]
        else:
            reps = []
        reps += [repartition(c) for c in barre["cas"]]
        self.reps = reps
        for c in barre["cas"]:
            ch = []
            for k in c.get("charges") or []:
                t = k["type"]
                if t == "q":
                    ch.append(("q", fr(k["v"]), fr(k.get("a", 0.0)), fr(k["b"]) if k.get("b") is not None else self.Lt))
                elif t == "tri":
                    ch.append(("tri", fr(k["v"]), fr(k.get("a", 0.0)), fr(k["b"]) if k.get("b") is not None else self.Lt,
                               k.get("sens") or "croissante"))
                elif t in ("P", "C"):
                    ch.append((t, fr(k["v"]), fr(k.get("a", 0.0))))
                else:
                    raise NotImplementedError(t)
            cas.append((c["nom"], c["nature"], ch))
        self.cas = cas
        pts = {F(0), self.Lt, *self.appuis}
        for _, _, ch in cas:
            for k in ch:
                pts.add(k[2])
                if k[0] in ("q", "tri"):
                    pts.add(k[3])
        self.x = sorted(pts)
        self.n = len(self.x)
        self._resoudre()

    def combinaisons_service(self):
        """[(nom, {indice du cas: facteur})] : G + ΣQ à 100 %, chaque cas variable présent ou absent (méthode ELS)."""
        perm = [i for i, c in enumerate(self.cas) if c[1] == "permanent"]
        var = [i for i, c in enumerate(self.cas) if c[1] != "permanent"]
        out = []
        for k in range(len(var) + 1):
            for s in itertools.combinations(var, k):
                idx = perm + list(s)
                if idx:
                    out.append((" + ".join(self.cas[i][0] for i in idx), {i: F(1) for i in idx}))
        return out

    def sources(self):
        """Les SOURCES permanentes : [[indices]] — la règle du moteur (acier/barre/combinaisons.sources), écrite ici : chaque
        cas permanent est une source, sauf deux cas de même RÉPARTITION (``repartition`` : mêmes charges aux mêmes abscisses,
        au même niveau — le poids propre est au centre de gravité —, même N, valeurs proportionnelles d'un rapport positif),
        qui en font une ; un cas sans charge rejoint la première. (Avant le 16/12/2026, le niveau et N n'y étaient pas : le
        poids propre et un G uniforme partageaient leur γ, quand le moteur les combine chacun avec le sien — la garde
        étendue de K7.1, qui suit chaque combinaison du moteur, ne trouvait pas ses combinaisons « Poids propre + 1,35·G ».)"""
        perm = [i for i, c in enumerate(self.cas) if c[1] == "permanent"]
        out, vides = [], []
        for i in perm:
            r = self.reps[i]
            if r == {}:
                vides.append(i)
                continue
            for src in out:
                if proportionnelles(self.reps[src[0]], r):
                    src.append(i)
                    break
            else:
                out.append([i])
        if vides:
            out = [sorted(out[0] + vides)] + out[1:] if out else [vides]
        return out

    def combinaisons_elu(self):
        """[(nom, {indice: facteur})] : (6.10) avec UNE action variable au plus — 1,35 ou 1,00 par SOURCE permanente, 0 ou
        1,5 pour le cas variable ; refusé au-delà (ψ₀ entrerait en jeu : hors de cet oracle)."""
        srcs = self.sources()
        var = [i for i, c in enumerate(self.cas) if c[1] != "permanent"]
        if len(var) > 1:
            raise NotImplementedError("plus d'une action variable : ψ₀ hors de l'oracle")
        out = []
        for fg in itertools.product((F(135, 100), F(1)), repeat=len(srcs)):
            for fq in ((F(0), F(3, 2)) if var else (F(0),)):
                f = {i: g for src, g in zip(srcs, fg) for i in src}
                if var:
                    f[var[0]] = fq
                nom = " + ".join(f"{d12(v)}·{self.cas[i][0]}" for i, v in f.items() if v)
                out.append((nom, f))
        return out

    def zones(self):
        if self.modele == "console":
            L = self.travees[0]
            return [dict(origine="console", travee=None, x1=F(0), x2=L, longueur=L, L_ref=FACTEUR_BOUT_LIBRE * L)]
        zs = []
        if self.g > 0:
            zs.append(dict(origine="debord_gauche", travee=None, x1=F(0), x2=self.g, longueur=self.g, L_ref=FACTEUR_BOUT_LIBRE * self.g))
        for i, t in enumerate(self.travees):
            zs.append(dict(origine="travee", travee=i + 1, x1=self.appuis[i], x2=self.appuis[i + 1], longueur=t, L_ref=t))
        if self.d > 0:
            zs.append(dict(origine="debord_droit", travee=None, x1=self.appuis[-1], x2=self.Lt, longueur=self.d,
                           L_ref=FACTEUR_BOUT_LIBRE * self.d))
        return zs

    # -------------------------------------------------------------- la résolution exacte
    def _noeud(self, x):
        return self.x.index(x)

    def _charge_element(self, ch, xa, xb):
        q0, q1 = F(0), F(0)
        for k in ch:
            if k[0] not in ("q", "tri"):
                continue
            a, b = k[2], k[3]
            if not (a <= xa and xb <= b):
                continue
            v = k[1]
            if k[0] == "q":
                q0 += v
            elif k[4] == "croissante":
                q0 += v * (xa - a) / (b - a)
                q1 += v / (b - a)
            else:
                q0 += v * (b - xa) / (b - a)
                q1 -= v / (b - a)
        return q0, q1

    @staticmethod
    def _formes(h):
        return [[F(1), F(0), -3 / h ** 2, 2 / h ** 3], [F(0), F(1), -2 / h, 1 / h ** 2],
                [F(0), F(0), 3 / h ** 2, -2 / h ** 3], [F(0), F(0), -1 / h, 1 / h ** 2]]

    def _particuliere(self, q0, q1, h):
        EI = self.EI
        if not (q0 or q1):
            return [F(0)]
        A = (q0 * h ** 4 / 24 + q1 * h ** 5 / 120) / EI
        Ap = (q0 * h ** 3 / 6 + q1 * h ** 4 / 24) / EI
        c2 = (Ap - 3 * A / h) / h
        c3 = -(A + c2 * h ** 2) / h ** 3
        return [F(0), F(0), c2, c3, q0 / (24 * EI), q1 / (120 * EI)]

    def _resoudre(self):
        n, EI = self.n, self.EI
        nd = 2 * n
        K = [[F(0)] * nd for _ in range(nd)]
        self.h = [self.x[i + 1] - self.x[i] for i in range(n - 1)]
        for e, h in enumerate(self.h):
            c = EI / h ** 3
            ke = [[12 * c, 6 * h * c, -12 * c, 6 * h * c], [6 * h * c, 4 * h * h * c, -6 * h * c, 2 * h * h * c],
                  [-12 * c, -6 * h * c, 12 * c, -6 * h * c], [6 * h * c, 2 * h * h * c, -6 * h * c, 4 * h * h * c]]
            for i in range(4):
                for j in range(4):
                    K[2 * e + i][2 * e + j] += ke[i][j]
        fixes = set()
        if self.modele == "console":
            fixes |= {0, 1}
        else:
            for xa in self.appuis:
                fixes.add(2 * self._noeud(xa))
            if self.modele in ("enc_app", "bi_enc"):
                fixes.add(2 * self._noeud(self.appuis[0]) + 1)
            if self.modele == "bi_enc":
                fixes.add(2 * self._noeud(self.appuis[-1]) + 1)
        libres = [i for i in range(nd) if i not in fixes]
        self.U, self.qe = [], []
        for _, _, ch in self.cas:
            Fv = [F(0)] * nd
            qe = []
            for e, h in enumerate(self.h):
                q0, q1 = self._charge_element(ch, self.x[e], self.x[e + 1])
                qe.append((q0, q1))
                if q0 or q1:
                    Ns = self._formes(h)
                    for i in range(4):
                        Fv[2 * e + i] += pint(pmul(Ns[i], [q0, q1]), F(0), h)
            for k in ch:
                if k[0] == "P":
                    Fv[2 * self._noeud(k[2])] += k[1]
                elif k[0] == "C":
                    Fv[2 * self._noeud(k[2]) + 1] += k[1]
            A = [[K[i][j] for j in libres] + [Fv[i]] for i in libres]
            sol = gauss(A)
            U = [F(0)] * nd
            for i, v in zip(libres, sol):
                U[i] = v
            self.U.append(U)
            self.qe.append(qe)

    def champ(self, facteurs):
        """[(xa, xb, w(s))] de la combinaison {indice du cas: facteur}."""
        out = []
        for e, h in enumerate(self.h):
            w = [F(0)]
            Ns = self._formes(h)
            for c, fc in facteurs.items():
                if not fc:
                    continue
                U, (q0, q1) = self.U[c], self.qe[c][e]
                we = [F(0)]
                for i in range(4):
                    we = padd(we, pscale(Ns[i], U[2 * e + i]))
                we = padd(we, self._particuliere(q0, q1, h))
                w = padd(w, pscale(we, fc))
            out.append((self.x[e], self.x[e + 1], w))
        return out

    # -------------------------------------------------------------- les extrêmes EXACTS
    def _candidats(self, morceaux, a, b, quoi):
        """[(x, valeur)] de « w », « M » ou « V » aux points de [a, b] où un extrême peut tomber : bouts des éléments (les deux
        côtés d'une discontinuité), bornes de l'intervalle (du seul côté de l'intervalle) et racines de la dérivée dans chaque
        élément."""
        out = []
        for xa, xb, w in morceaux:
            lo, hi = max(a, xa), min(b, xb)
            if hi < lo or (hi == lo and a != b):               # (un élément qui touche seulement une borne : l'autre côté)
                continue
            if quoi == "w":
                p = w
            elif quoi == "M":
                p = pscale(pder(pder(w)), -self.EI)
            else:
                p = pscale(pder(pder(pder(w))), -self.EI)
            s_lo, s_hi = lo - xa, hi - xa
            out += [(xa + s, pval(p, s)) for s in [s_lo, s_hi] + (racines(pder(p), s_lo, s_hi) if s_hi > s_lo else [])]
        return out

    def max_abs(self, morceaux, a, b, quoi):
        """(|valeur| max, x, valeur signée) de « w », « M » ou « V » sur [a, b] (``_candidats``) ; à égalité, le plus à
        gauche."""
        best = None
        for x, v in self._candidats(morceaux, a, b, quoi):
            if best is None or abs(v) > abs(best[2]) or (abs(v) == abs(best[2]) and x < best[1]):
                best = (abs(v), x, v)
        return best

    def extreme(self, morceaux, a, b, quoi, signe):
        """(valeur, x) du plus grand (``signe`` = +1) ou du plus petit (−1) de « M » ou « V » sur [a, b], SIGNÉ : ce que le
        dessin cote (le haut et le bas de chaque enveloppe) ; à égalité, le plus à gauche."""
        best = None
        for x, v in self._candidats(morceaux, a, b, quoi):
            if best is None or signe * v > signe * best[0] or (v == best[0] and x < best[1]):
                best = (v, x)
        return best


def analyser(barre, cat, elu=False, bornes=None, EI=None, service=True):
    """L'analyse exacte d'une barre : la flèche de service retenue (et ses ex aequo ; ``service`` faux : pas lue) ;
    ``elu`` : les extrêmes de chaque combinaison (6.10) ; ``bornes`` : les abscisses (m) des sous-tronçons de (E.1) ;
    ``EI`` : E·I imposé (kN·m²)."""
    B = Barre(barre, cat, EI)
    lect = []
    for rang, (nom, fac) in enumerate(B.combinaisons_service() if service else [], start=1):
        ch = B.champ(fac)
        for z in B.zones():
            m = B.max_abs(ch, z["x1"], z["x2"], "w")
            if m and m[0] != 0:
                lect.append(dict(rapport=z["L_ref"] / m[0], x=m[1], f=m[2], rang=rang, combinaison=nom, zone=z))
    out = {"service": None}
    if lect:
        rmin = min(l["rapport"] for l in lect)
        ex = sorted((l for l in lect if l["rapport"] <= rmin * (1 + EX_AEQUO)), key=lambda l: (l["x"], l["rang"]))
        out["service"] = [{"f_mm": d12(l["f"] * 1000), "x_m": d12(l["x"]), "rapport": d12(l["rapport"]),
                           "L_ref_m": d12(l["zone"]["L_ref"]), "origine": l["zone"]["origine"], "travee": l["zone"]["travee"],
                           "combinaison": l["combinaison"]} for l in ex]
    if elu:
        res = []
        # (K7.1, garde étendue) les bornes de TOUT tronçon que le moteur peut former — bouts de la barre, appuis, maintiens
        # (de tout genre) et les bornes de (E.1) données — : le plus grand |M| entre chaque paire (le M_max d'un tronçon de
        # M_cr, de 6.61/6.62 ; le M_Ed d'un sous-tronçon de (E.1))
        bs = sorted({F(0), B.Lt} | set(B.appuis) | {fr(x) for x in bornes or ()} | {fr(m["x"]) for m in barre.get("maintiens") or ()})
        for nom, fac in B.combinaisons_elu():
            ch = B.champ(fac)
            Mm, Vm = B.max_abs(ch, F(0), B.Lt, "M"), B.max_abs(ch, F(0), B.Lt, "V")
            r = {"combinaison": nom, "facteurs": {B.cas[i][0]: d12(v) for i, v in fac.items()},
                 "M_max_kNm": d12(Mm[0]), "x_M_m": d12(Mm[1]), "V_max_kN": d12(Vm[0]), "x_V_m": d12(Vm[1]),
                 "delta_travees": []}
            # (K7.1, garde étendue) les extrêmes SIGNÉS — le haut et le bas de chaque enveloppe, ce que le dessin cote
            for q, u in (("M", "kNm"), ("V", "kN")):
                for cote, signe in (("haut", 1), ("bas", -1)):
                    v, x = B.extreme(ch, F(0), B.Lt, q, signe)
                    r[f"{q}_{cote}_{u}"], r[f"x_{q}_{cote}_m"] = d12(v), d12(x)
            for i in range(len(B.appuis) - 1):
                d = B.max_abs(ch, B.appuis[i], B.appuis[i + 1], "w")
                r["delta_travees"].append({"x1_m": d12(B.appuis[i]), "x2_m": d12(B.appuis[i + 1]), "delta_mm": d12(d[0] * 1000),
                                           "x_m": d12(d[1])})
            # (K7.1, garde étendue) et entre chaque paire, le haut et le bas SIGNÉS de M : le DOMAINE de la formule (E.1)
            # (un moment d'un seul signe sur le tronçon, et lequel : la semelle comprimée)
            r["M_intervalles"] = [{"a_m": d12(a), "b_m": d12(b), "M_max_kNm": d12(B.max_abs(ch, a, b, "M")[0]),
                                   "M_haut_kNm": d12(B.extreme(ch, a, b, "M", 1)[0]), "M_bas_kNm": d12(B.extreme(ch, a, b, "M", -1)[0])}
                                  for a, b in itertools.combinations(bs, 2)]
            res.append(r)
        out["elu"] = res
    return out


# ------------------------------------------------------------------ les barres (entrées par le chemin de saisie du site)
def _etat(saisies, profil=None):
    sys.path.insert(0, RACINE)
    from api_web import profil as P  # noqa: E402 — les ENTRÉES seulement (le chemin de saisie de l'écran)
    e = P.nouvel_etat()
    if profil:
        P.choisir_section(e, "profil", profil)
    for c, v in saisies:
        m = P.modifier(e, c.split("/"), v)
        assert not (m and str(m).startswith(("Saisie refusée", "Champ inconnu"))), (c, v, m)
    assert len(e["elements"]) == 1
    return json.loads(json.dumps(e["elements"][0]))


CONSTRUITS = {
    "BIENC8": ("bi-encastrée 8 m, IPE 300, G = 0,5 kN/m + N = 150 kN (compression : 6.61/6.62 et C_mi,0), Q = P de 50 kN à "
               "4,21 m, sans poids propre", None, [("modele", "bi_enc"), ("travees/0", "8"), ("poids_propre", False), ("cas/0/charges/0/v", "0.5"),
                           ("cas/0/charges/0/b", "8"), ("cas/0/N", "150"), ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "50"),
                           ("cas/1/charges/0/a", "4.21")], None),
    "CONT282": ("continue 2 + 8 + 2 m, IPE 300, G = 0,5 kN/m, Q = P de 50 kN à 6,21 m, sans poids propre",
                None, [("modele", "continue"), ("travees/+", 1), ("travees/0", "2"), ("travees/1", "8"), ("travees/2", "2"),
                       ("poids_propre", False), ("cas/0/charges/0/v", "0.5"), ("cas/0/charges/0/b", "12"),
                       ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "50"), ("cas/1/charges/0/a", "6.21")], None),
    "ANNEXE_E": ("annexe E : IPE 300, 6 m, poids propre, G = 5 kN/m, Q = P de 80 kN à 3,43 m, maintiens HAUTS à 0,5 et 1,0 m",
                 "IPE 300", [("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "80"), ("cas/1/charges/0/a", "3.43"),
                             ("maintiens/0/x", "0.5"), ("maintiens/0/genre", "haut"), ("maintiens/+", 1), ("maintiens/1/x", "1.0"),
                             ("maintiens/1/genre", "haut")], [0.5, 1.0]),
    # (constat de relecture du 16/12/2026) (E.1) et C_mi,0 sur une CONTINUE et sur une barre à DÉBORD, avec compression
    "CONT_MAINT": ("continue 5 + 4 m, IPE 300, G = 4 kN/m, Q = P de 40 kN à 2,3 m, N = 120 kN, maintiens HAUTS à 1,0 et 2,5 m",
                   "IPE 300", [("modele", "continue"), ("travees/0", "5"), ("travees/1", "4"),
                               ("cas/0/charges/0/v", "4"), ("cas/0/charges/0/b", "9"), ("cas/0/N", "120"),
                               ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "40"), ("cas/1/charges/0/a", "2.3"),
                               ("maintiens/0/x", "1.0"), ("maintiens/0/genre", "haut"), ("maintiens/+", 1),
                               ("maintiens/1/x", "2.5"), ("maintiens/1/genre", "haut")], [1.0, 2.5]),
    "DEBORD_MAINT": ("6 m et débord droit de 1,5 m, IPE 300, G = 3 kN/m, Q = P de 25 kN au bout, N = 80 kN, maintiens HAUTS à "
                     "2,0 et 4,0 m", "IPE 300", [("debords/1", "1.5"), ("cas/0/charges/0/v", "3"), ("cas/0/charges/0/b", "7.5"),
                                                 ("cas/0/N", "80"), ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "25"),
                                                 ("cas/1/charges/0/a", "7.5"), ("maintiens/0/x", "2.0"),
                                                 ("maintiens/0/genre", "haut"), ("maintiens/+", 1), ("maintiens/1/x", "4.0"),
                                                 ("maintiens/1/genre", "haut")], [2.0, 4.0]),
    "CONSOLE_V": ("console 4 m, IPE 200, G = 10 kN/m + triangle de 0 à −18 kN/m (croissant), Q nulle, sans poids propre",
                  "IPE 200", [("modele", "console"), ("travees/0", "4"), ("poids_propre", False), ("cas/0/charges/0/v", "10"),
                              ("cas/0/charges/0/b", "4"), ("cas/0/charges/+", "tri"), ("cas/0/charges/1/v", "-18"),
                              ("cas/0/charges/1/a", "0"), ("cas/0/charges/1/b", "4"), ("cas/0/charges/1/sens", "croissante"),
                              ("cas/1/charges/0/v", "0")], None),
}

# Les poutres de la BIBLIOTHÈQUE AUTRES (api_web/biblio_poutres.py : E·I saisi, une seule série de charges, facteur 1) que
# tests/test_notation_fleche.py rend par le routeur : ses paramètres (ceux de l'adresse) et la barre équivalente.
BIBLIOTHEQUE = {
    "console2": ("console de 2 m, P = 10 kN au bout, E·I = 2 100 kN·m²",
                 {"modele": "console", "L1": 2, "n": 1, "t1": "P", "v1": 10, "a1": 2, "rig": "libre", "E": 210000, "I": 1000, "g": "f"}),
    "continue64": ("continue 6 + 4 m, q = 2 kN/m sur la travée 1 et 40 kN/m sur la travée 2, E·I = 21 000 kN·m²",
                   {"modele": "continue", "nt": 2, "L1": 6, "L2": 4, "n": 2, "t1": "q", "v1": 2, "a1": 0, "b1": 6, "t2": "q", "v2": 40,
                    "a2": 6, "rig": "libre", "E": 210000, "I": 10000, "g": "f"}),
    "continue82": ("continue 8 + 2 m, q = 30 kN/m sur la travée 2 seule, E·I = 2 100 kN·m²",
                   {"modele": "continue", "nt": 2, "L1": 8, "L2": 2, "n": 1, "t1": "q", "v1": 30, "a1": 8, "rig": "libre", "E": 210000,
                    "I": 1000, "g": "f"}),
}


def barre_bibliotheque(prm):
    """La barre de l'oracle pour une poutre de la Bibliothèque (ses paramètres d'adresse) ; E·I = E × I × 10⁻⁵ (kN·m²)."""
    nt = int(prm.get("nt", 1)) if prm["modele"] == "continue" else 1
    Ls = [prm[f"L{i + 1}"] for i in range(nt)]
    ch = []
    for i in range(1, int(prm.get("n", 0)) + 1):
        c = {"type": prm[f"t{i}"], "v": prm[f"v{i}"], "a": prm.get(f"a{i}", 0.0)}
        if c["type"] in ("q", "tri"):
            c["b"] = prm.get(f"b{i}", sum(Ls))
            if c["type"] == "tri":
                c["sens"] = prm.get(f"s{i}", "croissante")
        ch.append(c)
    barre = {"modele": prm["modele"], "travees": Ls, "debords": [0.0, 0.0], "poids_propre": False,
             "cas": [{"nom": "Charges", "nature": "permanent", "charges": ch}]}
    return barre, F(repr(float(prm["E"]))) * F(repr(float(prm["I"]))) / F(10) ** 5


PROFILS_DURS = ["IPE 200", "IPE 300", "HEA 200", "HEB 300", "IPE 500"]
NATURES_DURES = ["exploitation_A", "neige", "vent", "exploitation_B"]


def tirer(rnd, neuve):
    """Une barre « dure » (le générateur de la vérification D) : couples, charges ponctuelles à 1–5 cm d'un appui,
    débords de 2 à 10 cm, consoles, continues de 2 à 6 travées inégales, signes mêlés."""
    def r3(x):
        return round(x, 3)
    b = copy.deepcopy(neuve)
    modele = rnd.choice(["appuis", "continue", "continue", "console", "enc_app", "bi_enc", "appuis"])
    n = rnd.randint(2, 6) if modele == "continue" else 1
    travees = [r3(rnd.choice([rnd.uniform(0.8, 2.5), rnd.uniform(2.5, 12)])) for _ in range(n)]
    g = d = 0.0
    if modele in ("appuis", "continue"):
        g = r3(rnd.choice([rnd.uniform(0.02, 0.10), rnd.uniform(0.1, 3)])) if rnd.random() < 0.5 else 0.0
        d = r3(rnd.choice([rnd.uniform(0.02, 0.10), rnd.uniform(0.1, 3)])) if rnd.random() < 0.5 else 0.0
    Lt = round(g + sum(travees) + d, 9)
    appuis = [g]
    for t in travees:
        appuis.append(round(appuis[-1] + t, 9))
    if modele == "console":
        appuis = [0.0]
    b.update(modele=modele, travees=travees, debords=[g, d], maintiens=[], profil=rnd.choice(PROFILS_DURS),
             poids_propre=rnd.random() < 0.5)
    cas = []
    for i in range(rnd.randint(2, 4)):
        ch = []
        for _ in range(rnd.randint(1, 4)):
            t = rnd.choice(["q", "tri", "P", "P", "C"])
            signe = -1 if rnd.random() < 0.35 else 1
            if t in ("q", "tri"):
                v = signe * round(rnd.uniform(0.5, 25), 2)
                a_ = r3(rnd.uniform(0, Lt * 0.8))
                b_ = r3(rnd.uniform(a_ + 0.05, Lt)) if rnd.random() < 0.6 else Lt
                if b_ <= a_:
                    continue
                c = {"type": t, "v": v, "a": a_, "b": min(b_, Lt), "niveau": None}
                if t == "tri":
                    c["sens"] = rnd.choice(["croissante", "decroissante"])
            else:
                v = signe * round(rnd.uniform(1, 80), 1)
                if rnd.random() < 0.4:
                    x = min(max(rnd.choice(appuis) + rnd.choice([-1, 1]) * rnd.uniform(0.01, 0.05), 0.0), Lt)
                else:
                    x = rnd.uniform(0, Lt)
                c = {"type": t, "v": v, "a": r3(x), "niveau": None}
                if t == "P":
                    c["ss"] = None
            ch.append(c)
        cas.append({"nom": "G" if i == 0 else f"Q{i}", "nature": "permanent" if i == 0 else NATURES_DURES[i - 1], "N": 0.0,
                    "charges": ch, "courte_duree": False, "psi0": None, "N_troncons": None})
    b["cas"] = cas
    return b


def barres_dures(cat):
    """Les N_DURES barres dures, tirées avec la GRAINE écrite. Le moteur ne sert qu'à ÉCARTER une barre qu'il refuse
    (une saisie qu'il ne calcule pas, une barre sans flèche) — aucun nombre figé n'en vient."""
    sys.path.insert(0, RACINE)
    from acier.barre import moteur as MO  # noqa: E402 — le filtre seulement
    from api_web import profil as P  # noqa: E402
    rnd = random.Random(GRAINE)
    neuve = P.barre_neuve("H")
    out, essais = [], 0
    while len(out) < N_DURES and essais < 20 * N_DURES:
        essais += 1
        b = tirer(rnd, neuve)
        try:
            r = MO.verifier(copy.deepcopy(b))
        except Exception:  # noqa: BLE001
            continue
        st = r.get("statique") or {}
        if not (st.get("fleche") or {}).get("rapport"):
            continue
        out.append(json.loads(json.dumps(r["barre"])))
    return out


def canon(d) -> str:
    return json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main():
    t0 = datetime.datetime.now()
    with open(CATALOGUE, encoding="utf-8") as f:
        cat = {p["nom"]: p for p in json.load(f)["profils"]}
    with open(FIGE, encoding="utf-8") as f:
        fige = json.load(f)
    cas = {}
    for nom, c in fige["cas"].items():                           # les 35 barres de l'oracle figé (leurs entrées)
        cas[f"fige/{nom}"] = {"titre": c["titre"], "barre": c["barre"], **analyser(c["barre"], cat)}
    for nom, (titre, profil, saisies, bornes) in CONSTRUITS.items():
        b = _etat(saisies, profil)
        cas[f"construit/{nom}"] = {"titre": titre, "barre": b, "bornes_E1_m": bornes, **analyser(b, cat, elu=True, bornes=bornes)}
    for nom, (titre, prm) in BIBLIOTHEQUE.items():
        b, EI = barre_bibliotheque(prm)
        cas[f"bibliotheque/{nom}"] = {"titre": titre, "params": prm, "barre": b, "EI_kNm2": d12(EI), **analyser(b, cat, EI=EI)}
    dures = barres_dures(cat)
    for i, b in enumerate(dures):
        cas[f"dure/{i:03d}"] = {"titre": f"barre dure n° {i} (graine {GRAINE})", "barre": b, **analyser(b, cat)}
        print(f"\r{i + 1}/{N_DURES} barres dures", end="", flush=True)
    print()
    # l'ELU des barres dures : chacune réduite à son cas permanent et à son PREMIER cas variable (un seul cas variable :
    # ψ₀ n'entre pas en jeu) — le moteur la vérifie telle quelle (tests/test_barre_extremes.py)
    for i, b in enumerate(dures):
        r = copy.deepcopy(b)
        r["cas"] = r["cas"][:2]
        cas[f"dure_elu/{i:03d}"] = {"titre": f"barre dure n° {i}, G et Q1 seuls (ELU)", "barre": r,
                                    **analyser(r, cat, elu=True, service=False)}
        print(f"\r{i + 1}/{N_DURES} barres dures (ELU)", end="", flush=True)
    print()
    with open(__file__, "rb") as f:
        empreinte = hashlib.sha256(f.read()).hexdigest()
    meta = {"E_N_mm2": "210000", "poids_volumique_kN_m3": "78.6", "facteur_bout_libre": FACTEUR_BOUT_LIBRE,
            "ex_aequo_relatif": "1e-6", "chiffres_significatifs": 12, "graine_dures": GRAINE, "n_dures": N_DURES,
            "dichotomie": f"2^-{BITS} de la longueur de l'élément"}
    sortie = {"titre": "Extrêmes EXACTS des barres du choix de profilé (outils/oracle_extremes_exacts.py, nombres rationnels)",
              "genere": {"date": t0.isoformat(timespec="seconds"), "python": platform.python_version(),
                         "duree_s": round((datetime.datetime.now() - t0).total_seconds(), 1)},
              "empreinte_oracle_py": empreinte, "meta": meta, "cas": cas}
    sortie["empreinte_resultats"] = hashlib.sha256(canon({"meta": meta, "cas": cas}).encode("utf-8")).hexdigest()
    os.makedirs(os.path.dirname(SORTIE), exist_ok=True)
    with open(SORTIE, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cas)} barres → {SORTIE} ({sortie['genere']['duree_s']} s)")


if __name__ == "__main__":
    main()
