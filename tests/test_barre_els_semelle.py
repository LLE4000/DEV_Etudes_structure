# -*- coding: utf-8 -*-
"""Barres en acier, méthode ELS (NBN B 51-001) — LE MAINTIEN D'UNE SEULE SEMELLE, SECTION PAR SECTION (lot DH, K7.3 ;
décision du bureau du 16/12/2026 : « Chaque zone de même signe est vérifiée avec son propre moment et la longueur entre
les maintiens de SA semelle comprimée. Le taux ne saute plus et suit la mécanique. »). docs/acier/BARRES_ACIER.md § 9.

LA RÈGLE (acier/barre/moteur.py : semelle_els, points_tenus, _Lc_historique, _sections_els) : dans un tronçon (entre deux
sections tenues), chaque section est vérifiée avec SON moment et le L_d de SA semelle comprimée — celle que le signe de M
comprime de ce côté de la section ; les points tenus d'une semelle sont les bouts du tronçon et les maintiens de CETTE
semelle (une inflexion n'en est pas un) ; L_d = l'intervalle entre les deux points tenus consécutifs qui ENCADRENT la
section, jamais coupé à une racine de M ; à un point tenu, ses deux côtés ; les abscisses des maintiens d'une seule semelle
sont des sections vérifiées ; une section où M est nul reste vérifiée ; le bout libre garde sa longueur imposée.

CE QUE LA SUITE PROUVE, sur des barres CONSTRUITES dont la statique s'écrit à la main :
  1. LE CAS DU SAUT — IPE 300, travée 6 m + débord droit 0,30 m, sans poids propre, G = 5 kN/m sur la travée, Q = P au bout,
     un maintien HAUT à 3 m. La racine de M sous G + Q est en x0 = 6 − 0,02·P : jusqu'à 12,50 kN les 23 points de l'ancienne
     lecture ne voyaient pas la zone négative (H-DEV 42,40 %, L_d = 3 m), dès 12,55 kN elle faisait tomber le maintien du
     tronçon entier (61,33 %, L_d = 6 m). P de 12,0 à 13,0 kN par 0,05 : H-DEV reste à 42,40 % (G, x = 3 m, L_d = 3 m) et
     H-EQ ne saute pas. La CONTINUITÉ seule ne voit pas la règle « toute zone négative retire le maintien » (continue sur cet
     intervalle : 61,57 → 61,14 %) : ce sont les VALEURS attendues qui la font rougir.
  1 bis. LE CAS CONSTRUIT — IPE 300 encastrée en 0, appuyée en 8 m, sans poids propre, G = 5 kN/m, Q = P à 4 m, maintiens
     bas tous les 0,25 m jusqu'à 1,75 m puis à 2,002 m, hauts à 1…7 m : une longueur UNIQUE par zone (le plus long intervalle
     qui la rencontre) y saute de 47,62 % à 119,85 % entre P = 0,20 et 0,25 kN ; section par section, 47 à 48 %, sans saut ;
     à Q nul, le dernier maintien bas à 1,99 puis 2,01 m : 47,24 % les deux fois.
  2. Les valeurs ATTENDUES sont recalculées ICI par une lecture INDÉPENDANTE de la règle : le moment et l'effort tranchant
     écrits en forme fermée (sans le formulaire de poutres), leurs racines aussi, les intervalles relus ici ; chaque section
     vérifiée par historique.verifier, appelé comme le moteur l'appelle. Pour H-DEV (linéaire en |M| à L_d donné), une
     lecture DENSE (pas de 1 mm, les deux côtés de chaque point tenu, les racines) prouve que les sections de la règle
     portent le maximum : sans les abscisses des maintiens, la barre neuve tenue en haut à 2,5 et 3,5 m sortirait à
     62,98 % au lieu de 78,79 % (NON CONSERVATIF).
  3. Un tronçon d'UN SEUL SIGNE aux maintiens inégaux : chaque section prend SON intervalle (le plus long ne sert plus à
     toutes) — la barre neuve tenue en haut à 2,5 et 3,5 m : H-DEV 81,04 → 78,79 % (une baisse voulue, décision du bureau).
  3 bis. À un point tenu, ses DEUX côtés : la barre neuve tenue en haut à 1,00 et 3,25 m gouverne en x = 3,25 m avec
     l'intervalle de DROITE (3,25–6,00 m, L_d = 2,75 m : 84,05 %, poids propre compris) ; son miroir (2,75 et 5,00 m), en
     x = 2,75 m avec celui de GAUCHE. Un seul côté vérifié rendrait 77,59 % (x = 3 m, L_d = 2,25 m) : NON CONSERVATIF
     (relecture du 17/12/2026 ; sans poids propre, 80,64 → 74,44 %).
  4. Une inflexion n'est pas tenue : la même encastrée–appuyée SANS maintien bas — la semelle basse, comprimée près de
     l'encastrement, n'est tenue qu'aux bouts : L_d = 8 m (149,67 %), ni coupé à la racine de M (2 m), ni tenu par un
     maintien de l'autre semelle.
  5. Une section où M est nul reste vérifiée : IPE 300 sur 1 m, G = Q = 5 kN/m — H-EQ gouverne à l'APPUI, où M = 0.
  6. Le résultat NOMME l'intervalle de chaque vérification (les deux points tenus, la semelle, L_d) ; l'hypothèse
     « Déversement … : L_d = … m » et λ_e,d écrivent le L_d de l'occurrence qui gouverne (3,00 m au cas du saut, 300 cm).
  7. H-EQ ne se calcule pas là où V est nul POUR LE MOTEUR (le sens de F4, son seuil RELATIF : décision du chef de lot du
     17/12/2026) : une racine de V rendue par le chercheur d'extrêmes, arrondie à 10⁻⁹ m, y laisse |q|·δx — plus que le
     seuil absolu de F4 (10⁻⁹ kN). L'IPE 80 de 6 m des suites, une ponctuelle de quelques grammes de plus en 1 m : la MÊME
     ligne H-EQ (x = 1 m) pour 0,001 ; 0,0021 ; 0,0037 ; 0,0042 kN — avant, 5 799,6 % (à la racine) et 3 222,5 % tour à tour.
     (Sans la ponctuelle, la section x = 1 m n'existe pas : H-EQ y vaut 61,74 % à l'appui ; entre deux sections, son
     maximum est sa limite à la racine de V, H-SIGMA, publiée exactement — docs/acier/BARRES_ACIER.md.)

MUTATIONS (jouées dans une copie, 17/12/2026 ; chacune rougit ici, le nombre de contrôles rouges entre parenthèses) : la
lecture en 23 points remise (25, et tests/test_grilles.py) ; « un seul signe sur tout le tronçon » remis, au signe exact (27 :
la continuité du cas du saut reste verte, ses valeurs rougissent) ; une longueur unique par zone de même signe, le plus long
intervalle qui la rencontre (18 : 47,35 → 120,07 %) ; l'intervalle coupé à la racine de M, l'inflexion tenue (2) ; un
maintien de l'AUTRE semelle compté (2) ; les abscisses des maintiens retirées des sections (5 : 62,98 %) ; une section où M
est nul plus vérifiée (1 : H-EQ à l'appui). Et (17/12/2026) à un point tenu, le seul côté GAUCHE vérifié (1 : le 3 bis,
côté droit, 77,59 %) et le seul côté DROIT (3 : le 3 bis, miroir, et deux contrôles d'avant). Et (17/12/2026) le seuil
absolu de F4 remis, |V| < 10⁻⁹ kN (1 : le 7, la ligne H-EQ saute de nouveau à la racine de V).

    /usr/bin/python3.12 tests/test_barre_els_semelle.py
"""
import copy
import math
import os
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import ec3_deversement as DV  # noqa: E402
from acier.barre import entree as EN  # noqa: E402
from acier.barre import historique as HI  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import statique as ST  # noqa: E402

OK, KO = [], []
TOL = 1e-9           # deux taux égaux (fraction) : le moteur et la lecture indépendante
PAS_DENSE = 1e-3     # m : la lecture dense de H-DEV
SAUT_MAX = 0.002     # le plus grand écart admis entre deux pas voisins d'un balayage (fraction : 0,2 point de %)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:3000].replace("\n", "\n        | ")))


# ====================================================================== les barres construites (statique écrite à la main)
def _barre(modele, travees, debords, poids_propre, cas, maintiens):
    b = {"nom": "K73", "mode": "chargee", "profil": "IPE 300", "nuance": "S235", "modele": modele, "travees": list(travees),
         "debords": list(debords), "poids_propre": poids_propre, "niveau": "haut", "cas": cas,
         "maintiens": [{"x": x, "genre": g, "neglige": False} for x, g in maintiens]}
    return b


def _q(v, a, b_):
    return {"type": "q", "v": v, "a": a, "b": b_, "niveau": None}


def _P(v, a):
    return {"type": "P", "v": v, "a": a, "ss": None, "niveau": None}


class Saut:
    """IPE 300, travée 6 m + débord droit 0,30 m, sans poids propre ; G = 5 kN/m sur 0–6 m ; Q = P au bout (6,30 m) ; un
    maintien HAUT à 3 m. Sur la travée, R_A = 15 − 0,05·f_Q·P, M = R_A·x − 2,5·x², V = R_A − 5·x ; sur le débord,
    M = −f_Q·P·(6,3 − x), V = f_Q·P."""
    COMBIS = (("G", 1.0, 0.0), ("G + Q", 1.0, 1.0))

    def __init__(self, P):
        self.P = P
        self.L = 6.3
        self.barre = _barre("appuis", [6.0], [0.0, 0.3], False,
                            [{"nom": "G", "nature": "permanent", "charges": [_q(5.0, 0.0, 6.0)]},
                             {"nom": "Q", "nature": "exploitation_A", "charges": [_P(P, 6.3)]}], [(3.0, "haut")])
        self.maintiens = [(3.0, "haut")]
        self.troncons = [(0.0, 6.0), (6.0, 6.3)]          # le second : le débord, bout LIBRE

    def _RA(self, fG, fQ):
        return 15.0 * fG - 0.05 * fQ * self.P

    def MV(self, x, cote, fG, fQ):
        """(M, V) du côté ``cote`` (« g », « d ») de la section x ; hors de la barre : (0, 0)."""
        if (cote == "g" and x <= 0.0) or (cote == "d" and x >= self.L):
            return 0.0, 0.0
        if x < 6.0 or (x == 6.0 and cote == "g"):
            RA = self._RA(fG, fQ)
            return RA * x - 2.5 * fG * x * x, RA - 5.0 * fG * x
        return -fQ * self.P * (6.3 - x), fQ * self.P

    def points(self, fG, fQ):
        """Les ruptures, les racines de V et de M (formes fermées)."""
        RA = self._RA(fG, fQ)
        pts = {0.0, 6.0, 6.3}
        for r in (RA / (5.0 * fG), RA / (2.5 * fG)):      # V = 0 ; M = 0 (l'autre racine : x = 0)
            if 0.0 < r < 6.0:
                pts.add(r)
        return pts


class Construit:
    """IPE 300 encastrée en 0, appuyée en 8 m, sans poids propre ; G = 5 kN/m sur 0–8 m ; Q = P à 4 m ; maintiens ``bas`` et
    ``haut``. R_B = 3·f_G·q·L/8 + f_Q·P·a²·(3L − a)/(2·L³) ; M(x) = R_B·(L − x) − f_G·q·(L − x)²/2 − f_Q·P·(a − x)⁺ ;
    V = dM/dx = −R_B + f_G·q·(L − x) + f_Q·P·[x < a]."""
    COMBIS = (("G", 1.0, 0.0), ("G + Q", 1.0, 1.0))
    q, a = 5.0, 4.0

    def __init__(self, P, bas, haut):
        self.P, self.L = P, 8.0
        self.maintiens = [(x, "bas") for x in bas] + [(x, "haut") for x in haut]
        self.barre = _barre("enc_app", [8.0], [0.0, 0.0], False,
                            [{"nom": "G", "nature": "permanent", "charges": [_q(5.0, 0.0, 8.0)]},
                             {"nom": "Q", "nature": "exploitation_A", "charges": [_P(P, 4.0)] if P else []}], self.maintiens)
        self.troncons = [(0.0, 8.0)]

    def _RB(self, fG, fQ):
        L, a = self.L, self.a
        return 3.0 * fG * self.q * L / 8.0 + fQ * self.P * a * a * (3.0 * L - a) / (2.0 * L ** 3)

    def MV(self, x, cote, fG, fQ):
        if (cote == "g" and x <= 0.0) or (cote == "d" and x >= self.L):
            return 0.0, 0.0
        L, a, q = self.L, self.a, self.q
        RB = self._RB(fG, fQ)
        gauche_de_a = x < a or (x == a and cote == "g")
        M = RB * (L - x) - fG * q * (L - x) ** 2 / 2.0 - (fQ * self.P * (a - x) if gauche_de_a else 0.0)
        V = -RB + fG * q * (L - x) + (fQ * self.P if gauche_de_a else 0.0)
        return M, V

    def points(self, fG, fQ):
        L, a, q, P = self.L, self.a, self.q, fQ * self.P
        RB = self._RB(fG, fQ)
        pts = {0.0, L} | ({a} if P else set())
        for x in (L - RB / (fG * q), L - (RB - P) / (fG * q)):          # V = 0, à droite puis à gauche de a
            if 0.0 < x < L:
                pts.add(x)
        # M = 0 : u = L − x ; à droite de a, R_B·u − q·u²/2 = 0 ; à gauche, (q/2)·u² − (R_B − P)·u − a·P·… (forme fermée)
        u = 2.0 * RB / (fG * q)
        if 0.0 < u <= L - a:
            pts.add(L - u)
        A_, B_, C_ = fG * q / 2.0, -(RB - P), -(L - a) * P
        d = B_ * B_ - 4.0 * A_ * C_
        if d >= 0.0:
            for u in ((-B_ + math.sqrt(d)) / (2.0 * A_), (-B_ - math.sqrt(d)) / (2.0 * A_)):
                if L - a < u < L:
                    pts.add(L - u)
        return pts


class Appuis:
    """IPE 300 sur deux appuis, portée ``L``, poids propre COMPRIS (78,6 kN/m³ × A) ; G = Q = 5 kN/m sur toute la portée ;
    maintiens hauts ``haut``. M = q·x·(L − x)/2, V = q·(L/2 − x)."""

    def __init__(self, L, haut):
        self.L = L
        self.maintiens = [(x, "haut") for x in haut]
        self.barre = _barre("appuis", [L], [0.0, 0.0], True,
                            [{"nom": "G", "nature": "permanent", "charges": [_q(5.0, 0.0, L)]},
                             {"nom": "Q", "nature": "exploitation_A", "charges": [_q(5.0, 0.0, L)]}], self.maintiens)
        self.troncons = [(0.0, L)]
        s = MO.section_de(EN.normaliser(copy.deepcopy(self.barre)))
        g = ST.POIDS_VOLUMIQUE * s["A"] * 1e-6
        self.COMBIS = (("G", 1.0 + g / 5.0, 0.0), ("G + Q", 1.0 + g / 5.0, 1.0))    # (q = 5·f_G + 5·f_Q)

    def MV(self, x, cote, fG, fQ):
        if (cote == "g" and x <= 0.0) or (cote == "d" and x >= self.L):
            return 0.0, 0.0
        q = 5.0 * (fG + fQ)
        return q * x * (self.L - x) / 2.0, q * (self.L / 2.0 - x)

    def points(self, fG, fQ):
        return {0.0, self.L / 2.0, self.L}


# ====================================================================== la lecture INDÉPENDANTE de la règle
def _contexte(cas):
    """Ce qu'historique.verifier reçoit, préparé comme moteur.historique le prépare (rien de la règle du L_d)."""
    b = EN.normaliser(copy.deepcopy(cas.barre))
    s = MO.section_de(b)
    trs = ST.troncons(b, s)
    niveaux = MO._niveaux_charges(b)
    return {"b": b, "s": s, "fy": MO._fy_historique(b["nuance"], s), "axes": MO._axes_historique(b, MO._longueurs(b, trs)),
            "niveau": "haut" if "haut" in niveaux else niveaux[0], "libres": MO._libres(b, trs), "trs": trs}


def _verifier(ctx, M, V, L_d, semelle, libre):
    b, h = ctx["b"], ctx["b"]["historique"]
    dv = dict(MO._deversement_historique(b, L_d * 1e3, libre, ctx["niveau"]), semelle=semelle)
    V = 0.0 if abs(V) < 1e-9 else V
    r = HI.verifier({"section": ctx["s"], **ctx["fy"], "s": h["s"], "P": 0.0, "My": M * 1e6, "Vz": V * 1e3, "axes": ctx["axes"],
                     "C": {"y": MO._C_historique(h["C"], DV.GENERAL, 1.0)}, "tolerance": h["tolerance"], "deversement": dv})
    return {v["id"]: v["taux"] for v in r["verifications"] if v["taux"] is not None}


def _tenus(cas, x1, x2, semelle):
    """Les points tenus de ``semelle`` sur le tronçon [x1, x2] : ses bouts et les maintiens de CETTE semelle, dedans."""
    return sorted({x1, x2} | {x for x, g in cas.maintiens if g == semelle and x1 + 1e-9 < x < x2 - 1e-9})


def _intervalles(cas, x1, x2, x, cote, semelle):
    """Les intervalles de la semelle qui encadrent x, du côté ``cote`` (« g », « d », « gd » : les deux)."""
    t = _tenus(cas, x1, x2, semelle)
    out = []
    for c in ("g", "d") if cote == "gd" else (cote,):
        for u, v in zip(t, t[1:]):
            if (c == "g" and u < x - 1e-9 and x <= v + 1e-9) or (c == "d" and u - 1e-9 <= x and x < v - 1e-9):
                out.append((u, v))
                break
        else:
            out.append((t[0], t[1]) if c == "g" else (t[-2], t[-1]))      # hors du tronçon (un bout de la barre)
    return sorted(set(out))


def lecture(cas, combis=None):
    """{"H-DEV" | "H-EQ": (taux, combinaison, x, (x1, x2, semelle, L_d))} : la règle relue ICI, aux sections qu'elle nomme
    (ruptures, racines de V et de M, bouts des tronçons, maintiens d'une seule semelle), chaque section vérifiée par
    historique.verifier avec SON moment et l'intervalle de SA semelle comprimée."""
    ctx = _contexte(cas)
    imposes = {i: L for i, L in ctx["libres"].items()}
    out = {}
    for nom, fG, fQ in combis or cas.COMBIS:
        ech = max(abs(cas.MV(x, c, fG, fQ)[0]) for x in cas.points(fG, fQ) for c in ("g", "d"))
        xs = set(cas.points(fG, fQ)) | {x for t in cas.troncons for x in t} | {x for x, _ in cas.maintiens}
        for x in sorted(xs):
            # les tronçons de la section (à une frontière : la gauche avec celui de gauche, la droite avec celui de droite)
            g_ = next((i for i, (u, v) in enumerate(cas.troncons) if u < x - 1e-9 and x <= v + 1e-9), None)
            d_ = next((i for i, (u, v) in enumerate(cas.troncons) if u - 1e-9 <= x and x < v - 1e-9), None)
            Mg, Vg = cas.MV(x, "g", fG, fQ)
            Md, Vd = cas.MV(x, "d", fG, fQ)
            if g_ is not None and d_ is not None and g_ != d_:
                cotes = [(g_, "g", Mg, Vg), (d_, "d", Md, Vd)]
            else:
                i = g_ if g_ is not None else d_
                cotes = [(i, "gd", Md, Vd)] if (abs(Mg - Md) < 1e-9 and abs(Vg - Vd) < 1e-9) else [(i, "g", Mg, Vg), (i, "d", Md, Vd)]
            for i, cote, M, V in cotes:
                if abs(M) < 1e-9 and abs(V) < 1e-9:
                    continue
                semelle = "bas" if M < -1e-9 * ech else "haut"
                x1, x2 = cas.troncons[i]
                ivs = [(x1, x2, imposes[i])] if i in imposes else [(u, v, v - u) for u, v in _intervalles(cas, x1, x2, x, cote, semelle)]
                for u, v, L_d in ivs:
                    for k, t in _verifier(ctx, M, V, L_d, semelle, i in imposes).items():
                        if k in ("H-DEV", "H-EQ") and t > out.get(k, (-1.0,))[0]:
                            out[k] = (t, nom, x, (u, v, semelle, L_d))
    return out


def dense_hdev(cas):
    """Le plus grand H-DEV lu DENSÉMENT : tous les 1 mm de chaque tronçon, ses points nommés, les deux côtés de chaque point
    tenu (l'intervalle de gauche et celui de droite) ; H-DEV = |M| × k(L_d, semelle), k étant le taux sous 1 kN·m
    (historique.verifier : linéaire en |M| à L_d donné)."""
    ctx = _contexte(cas)
    k_ = {}

    def k(L_d, semelle, libre):
        cle = (round(L_d, 12), semelle, libre)
        if cle not in k_:
            k_[cle] = _verifier(ctx, 1.0 if semelle == "haut" else -1.0, 0.0, L_d, semelle, libre).get("H-DEV", 0.0)
        return k_[cle]

    best = (0.0, None)
    for nom, fG, fQ in cas.COMBIS:
        ech = max(abs(cas.MV(x, c, fG, fQ)[0]) for x in cas.points(fG, fQ) for c in ("g", "d"))
        for i, (x1, x2) in enumerate(cas.troncons):
            n = int(round((x2 - x1) / PAS_DENSE))
            xs = {x1 + (x2 - x1) * j / n for j in range(n + 1)} | {x for x in cas.points(fG, fQ) if x1 <= x <= x2} \
                | {x for x, _ in cas.maintiens if x1 <= x <= x2}
            for x in sorted(xs):
                for cote in ("g", "d"):
                    if (cote == "g" and x <= x1) or (cote == "d" and x >= x2):
                        continue
                    M = cas.MV(x, cote, fG, fQ)[0]
                    semelle = "bas" if M < -1e-9 * ech else "haut"
                    if i in ctx["libres"]:
                        L_d = [ctx["libres"][i]]
                    else:
                        L_d = [v - u for u, v in _intervalles(cas, x1, x2, x, cote, semelle)]
                    for L in L_d:
                        t = abs(M) * k(L, semelle, i in ctx["libres"])
                        if t > best[0]:
                            best = (t, (nom, x, L))
    return best


class _Absente(dict):
    """Une vérification que le moteur ne rend pas : son taux est None (le contrôle qui la lit rougit, sans lever)."""

    def __init__(self):
        super().__init__(taux=None, combinaison=None, x=None, troncon=None, intervalle=None)


def publie(cas):
    """{"H-DEV" | "H-EQ": la vérification rendue par le moteur (absente : un taux None)} et la méthode ELS entière."""
    r = MO.verifier(copy.deepcopy(cas.barre))
    h = r["methodes"]["historique"]
    out = {v["id"]: v for v in h["verifications"]}
    for k in ("H-DEV", "H-EQ"):
        out.setdefault(k, _Absente())
    return out, h


# (7) une barre des suites (tests/test_barre_moteur.py) : IPE 80 S355 sur deux appuis de 6 m, G = Q = 5 kN/m, poids propre
IPE80 = {"Lc": None, "angle": None, "appuis": {"c": None, "detail": None, "mode": "poses", "ss": None},
         "cas": [{"N": 0.0, "charges": [{"a": 0.0, "b": 6.0, "type": "q", "v": 5.0}], "nature": "permanent", "nom": "G"},
                 {"N": 0.0, "charges": [{"a": 0.0, "b": 6.0, "type": "q", "v": 5.0}], "nature": "exploitation_A", "nom": "Q"}],
         "combinaisons": {"expression": "6.10", "geotechnique": False, "regle_courte_duree": True}, "debords": [0.0, 0.0],
         "historique": {"C": "unite", "Cd": 1.0, "classe_d": None, "deversement": True, "facteur_doc": False, "s": 1.5,
                        "tolerance": False, "variante": "classeurs"},
         "maintiens": [], "methodes": ["historique", "ec3"], "mode": "chargee", "modele": "appuis", "niveau": "haut", "nom": "B",
         "norme_produit": None, "nuance": "S355", "ouvrage": "batiment", "poids_propre": True, "points": [],
         "position": "horizontale", "profil": "IPE 80", "prs": None, "travees": [6.0]}


def _combinaisons_service(b):
    from acier.barre import combinaisons as CO  # noqa: E402
    bb = EN.normaliser(copy.deepcopy(b))
    s = MO.section_de(bb)
    cas = ST.cas_complets(bb, s)
    sols = ST.resoudre(bb, cas, MO.PA.jeu(bb["parametres"])["E"] * s["Iy"] / 1e9)
    Nc = [ST.N_du_cas(c) for c in cas]
    return [ST.Combinaison(co["nom"], sols, co["facteurs"], Nc) for co in CO.service(cas, bb["combinaisons"])]


def _racines_V(b):
    """{combinaison de service : les racines de V que le chercheur d'extrêmes rend (arrondies à 10⁻⁹ m)}."""
    from rdm import poutres as PO  # noqa: E402
    return {C.nom: C.recherche().points(PO.RACINE_V) for C in _combinaisons_service(b)}


def _combinaison_IPE80(b, nom):
    """(la combinaison ``nom``, sa racine de V)."""
    from rdm import poutres as PO  # noqa: E402
    C = next(C for C in _combinaisons_service(b) if C.nom == nom)
    return C, C.recherche().points(PO.RACINE_V)[0]


# ====================================================================== les contrôles
def egaux(a, b_):
    return a is not None and b_ is not None and abs(a - b_) <= TOL


def balayage(nom, fabrique, pas, attendus):
    """Un balayage d'une charge (ou d'une géométrie) : à chaque pas, le moteur = la lecture indépendante (H-DEV et H-EQ, à
    10⁻⁹) ; le plus grand écart entre deux pas voisins (la continuité) ; les valeurs attendues ``attendus`` (pas → (H-DEV %,
    combinaison, x, L_d))."""
    lignes, ecarts = [], []
    for p in pas:
        cas = fabrique(p)
        pub, _ = publie(cas)
        ind = lecture(cas)
        lignes.append((p, pub["H-DEV"]["taux"], pub["H-EQ"]["taux"], ind["H-DEV"][0], ind["H-EQ"][0], pub["H-DEV"], ind))
        ecarts += [(p, k, pub[k]["taux"], ind[k][0]) for k in ("H-DEV", "H-EQ") if not egaux(pub[k]["taux"], ind[k][0])]
    chk(f"{nom} : à chaque pas, H-DEV et H-EQ du moteur = ceux de la lecture indépendante de la règle (à 10⁻⁹)", not ecarts, ecarts)
    for k, j in (("H-DEV", 1), ("H-EQ", 2)):
        vus = [li for li in lignes if li[j] is not None]
        sauts = [(a[0], b_[0], round((b_[j] - a[j]) * 100, 3)) for a, b_ in zip(vus, vus[1:]) if abs(b_[j] - a[j]) > SAUT_MAX]
        chk(f"{nom} : {k} ne saute pas — entre deux pas voisins, au plus {fr(SAUT_MAX * 100, 1)} point de % "
            f"({fr(lignes[0][j] * 100) if lignes[0][j] is not None else '—'} → {fr(lignes[-1][j] * 100) if lignes[-1][j] is not None else '—'} %)",
            len(vus) == len(lignes) and not sauts, sauts or [li[0] for li in lignes if li[j] is None])
    for p, (t_att, comb, x_att, L_att) in attendus.items():
        li = next(li for li in lignes if li[0] == p)
        v = li[5]
        iv = v.get("intervalle") or {}
        chk(f"{nom}, {fr(p)} : H-DEV {fr(t_att)} % ({comb}, x = {fr(x_att)} m, L_d = {fr(L_att)} m) — le moteur et la lecture indépendante",
            v["taux"] is not None and round(v["taux"] * 100, 2) == t_att and round(li[3] * 100, 2) == t_att and v["combinaison"] == comb
            and abs(v["x"] - x_att) < 1e-6 and abs(iv.get("L_d", -1.0) - L_att) < 1e-9 and abs(li[6]["H-DEV"][3][3] - L_att) < 1e-9,
            (v["taux"], v["combinaison"], v["x"], iv, li[6]["H-DEV"]))
    return lignes


def fr(x, n=2):
    """Un nombre écrit avec la virgule (``n`` décimales au plus, sans zéro inutile)."""
    t = f"{x:.{n}f}".rstrip("0").rstrip(".")
    return t.replace(".", ",")


def main() -> int:
    t0 = time.time()
    # ---- 1. le cas du saut
    print("== 1. le cas du saut : IPE 300, 6 m + débord 0,30 m, G = 5 kN/m, Q = P au bout, maintien haut à 3 m")
    pas = [round(12.0 + 0.05 * k, 2) for k in range(21)]
    li = balayage("cas du saut, P de 12,0 à 13,0 kN", Saut, pas,
                  {p: (42.40, "G", 3.0, 3.0) for p in (12.0, 12.5, 12.55, 12.6, 13.0)})
    print("     P (kN) · H-DEV · H-EQ (%) : " + " ; ".join(f"{fr(p)} · {fr(a * 100) if a is not None else '—'} · {fr(b_ * 100) if b_ is not None else '—'}"
                                                         for p, a, b_, *_ in li))
    heq = {p: round(b_ * 100, 2) if b_ is not None else None for p, a, b_, *_ in li}
    chk("cas du saut : H-EQ, sans saut, de 39,01 % (12,0 kN) à 38,72 % (13,0 kN) — en x = 3 m sous G + Q, la section du maintien, "
        "où V = −0,05·P n'est pas nul",
        heq[12.0] == 39.01 and heq[13.0] == 38.72 and all(abs(x[6]["H-EQ"][2] - 3.0) < 1e-9 and x[6]["H-EQ"][1] == "G + Q" for x in li)
        and all(x[2] is not None for x in li), heq)
    # la règle « toute zone négative retire le maintien » est CONTINUE sur cet intervalle : seules les valeurs la refusent
    for p in (12.0, 13.0):
        cas = Saut(p)
        ctx = _contexte(cas)
        x_max = cas._RA(1.0, 1.0) / 5.0
        M_max = cas.MV(x_max, "d", 1.0, 1.0)[0]
        c_ = M_max * _verifier(ctx, 1.0, 0.0, 6.0, "haut", False)["H-DEV"]          # (G + Q : la zone négative est vue, L_d = 6 m)
        chk(f"cas du saut, {fr(p)} kN : la règle « toute zone négative retire le maintien » donnerait {fr(c_ * 100)} % (L_d = 6 m sous G + Q) — "
            "le moteur ne la suit pas", round(c_ * 100, 2) == {12.0: 61.57, 13.0: 61.14}[p] and li[pas.index(p)][1] is not None
            and li[pas.index(p)][1] < 0.43, round(c_ * 100, 3))
    # ---- 1 bis. le cas construit
    print("== 1 bis. le cas construit : encastrée–appuyée 8 m, maintiens bas tous les 0,25 m puis à 2,002 m, hauts à 1…7 m")
    bas0 = [0.25 * k for k in range(1, 8)]
    haut0 = [float(k) for k in range(1, 8)]
    pas_c = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    li = balayage("cas construit, Q = P à 4 m de 0,05 à 0,30 kN", lambda p: Construit(p, bas0 + [2.002], haut0), pas_c,
                  {0.20: (47.60, "G + Q", 0.0, 0.25), 0.25: (47.69, "G + Q", 0.0, 0.25)})
    print("     P (kN) · H-DEV · H-EQ (%) : " + " ; ".join(f"{fr(p)} · {fr(a * 100) if a is not None else '—'} · {fr(b_ * 100) if b_ is not None else '—'}"
                                                         for p, a, b_, *_ in li))
    chk("cas construit : H-DEV de 47 à 48 % sur tout le balayage (une longueur unique par zone saute de 47,62 à 119,85 % entre 0,20 et 0,25 kN)",
        all(x[1] is not None and 0.47 <= x[1] <= 0.48 for x in li), [x[1] for x in li])
    li = balayage("cas construit, Q nul, le dernier maintien bas à 1,99 puis 2,01 m (la racine de M est en 2,000 m)",
                  lambda xr: Construit(0.0, bas0 + [xr], haut0), [1.99, 2.01], {1.99: (47.24, "G", 0.0, 0.25), 2.01: (47.24, "G", 0.0, 0.25)})
    # ---- 2. la lecture dense : les sections de la règle portent le plus grand H-DEV
    print("== 2. la lecture dense de H-DEV (pas de 1 mm, les deux côtés des points tenus, les racines)")
    for nom, cas in (("cas du saut, 12,0 kN", Saut(12.0)), ("cas du saut, 12,55 kN", Saut(12.55)), ("cas du saut, 13,0 kN", Saut(13.0)),
                     ("cas construit, 0,20 kN", Construit(0.20, bas0 + [2.002], haut0)), ("cas construit, 0,25 kN", Construit(0.25, bas0 + [2.002], haut0)),
                     ("cas construit, Q nul, 2,01 m", Construit(0.0, bas0 + [2.01], haut0)), ("barre neuve tenue en haut à 2,5 et 3,5 m", Appuis(6.0, [2.5, 3.5])),
                     ("barre neuve tenue en haut à 1 et 2 m", Appuis(6.0, [1.0, 2.0])), ("encastrée–appuyée sans maintien bas", Construit(0.0, [], haut0))):
        d, ou = dense_hdev(cas)
        pub, _ = publie(cas)
        chk(f"{nom} : le plus grand H-DEV de la lecture dense ({fr(d * 100)} %) = celui du moteur — les sections de la règle portent le maximum",
            egaux(d, pub["H-DEV"]["taux"]), (d, ou, pub["H-DEV"]["taux"], pub["H-DEV"]["x"], pub["H-DEV"].get("intervalle")))
    # ---- 3. un tronçon d'un seul signe aux maintiens inégaux : chaque section prend SON intervalle
    print("== 3. un tronçon d'un seul signe aux maintiens inégaux")
    cas = Appuis(6.0, [2.5, 3.5])
    pub, h = publie(cas)
    ind = lecture(cas)
    iv = pub["H-DEV"].get("intervalle") or {}
    chk("barre neuve (IPE 300, 6 m, G = Q = 5 kN/m, poids propre) tenue en haut à 2,5 et 3,5 m : H-DEV 78,79 % en x = 2,5 m, L_d = 2,5 m "
        "(81,04 % quand le plus long intervalle servait à toutes les sections ; 62,98 % sans les abscisses des maintiens) — le moteur et la "
        "lecture indépendante",
        pub["H-DEV"]["taux"] is not None and round(pub["H-DEV"]["taux"] * 100, 2) == 78.79 and egaux(pub["H-DEV"]["taux"], ind["H-DEV"][0])
        and abs(pub["H-DEV"]["x"] - 2.5) < 1e-9
        and (iv.get("x1"), iv.get("x2"), iv.get("semelle"), iv.get("L_d")) == (0.0, 2.5, "haut", 2.5)
        and egaux(pub["H-EQ"]["taux"], ind["H-EQ"][0]), (pub["H-DEV"]["taux"], pub["H-DEV"]["x"], iv, ind))
    # ---- 3 bis. à un point tenu, ses DEUX côtés (relecture du 17/12/2026 : sans ce contrôle, garder le seul côté gauche
    # restait vert — NON CONSERVATIF de 6,5 points sur une barre simple)
    print("== 3 bis. à un point tenu, ses deux côtés : le gauche avec l'intervalle de gauche, le droit avec celui de droite")
    for haut, x_att, iv_att, cote_txt in (([1.0, 3.25], 3.25, (3.25, 6.0, "haut", 2.75), "le côté DROIT (3,25–6,00 m)"),
                                          ([2.75, 5.0], 2.75, (0.0, 2.75, "haut", 2.75), "le côté GAUCHE (0–2,75 m), le miroir")):
        cas = Appuis(6.0, haut)
        pub, _ = publie(cas)
        ind = lecture(cas)
        d, ou = dense_hdev(cas)
        iv = pub["H-DEV"].get("intervalle") or {}
        chk(f"barre neuve (IPE 300, 6 m, G = Q = 5 kN/m, poids propre) tenue en haut à {fr(haut[0])} et {fr(haut[1])} m : H-DEV 84,05 % "
            f"en x = {fr(x_att)} m, {cote_txt}, L_d = 2,75 m (77,59 % en x = 3 m, L_d = 2,25 m, si un seul côté du point tenu était "
            "vérifié) — le moteur, la lecture indépendante et la lecture dense",
            pub["H-DEV"]["taux"] is not None and round(pub["H-DEV"]["taux"] * 100, 2) == 84.05 and egaux(pub["H-DEV"]["taux"], ind["H-DEV"][0])
            and egaux(pub["H-DEV"]["taux"], d) and abs(pub["H-DEV"]["x"] - x_att) < 1e-9
            and (iv.get("x1"), iv.get("x2"), iv.get("semelle"), iv.get("L_d")) == iv_att,
            (pub["H-DEV"]["taux"], pub["H-DEV"]["x"], iv, ind["H-DEV"], (d, ou)))
    # ---- 4. une inflexion n'est pas tenue ; un maintien de l'autre semelle ne compte pas
    print("== 4. l'inflexion n'est pas un point tenu ; la semelle basse n'est pas tenue par un maintien haut")
    cas = Construit(0.0, [], haut0)
    pub, _ = publie(cas)
    ind = lecture(cas)
    iv = pub["H-DEV"].get("intervalle") or {}
    chk("encastrée–appuyée 8 m, G = 5 kN/m, maintiens HAUTS seuls à 1…7 m : la semelle basse, comprimée à l'encastrement (M = −40 kN·m), "
        "n'est tenue qu'aux bouts — H-DEV 149,67 % en x = 0, L_d = 8 m (ni coupé à la racine de M, en 2 m, ni tenu par un maintien haut)",
        pub["H-DEV"]["taux"] is not None and round(pub["H-DEV"]["taux"] * 100, 2) == 149.67 and egaux(pub["H-DEV"]["taux"], ind["H-DEV"][0])
        and pub["H-DEV"]["x"] == 0.0
        and (iv.get("x1"), iv.get("x2"), iv.get("semelle"), iv.get("L_d")) == (0.0, 8.0, "bas", 8.0), (pub["H-DEV"]["taux"], iv, ind["H-DEV"]))
    # ---- 5. une section où M est nul reste vérifiée
    print("== 5. une section où M est nul reste vérifiée")
    cas = Appuis(1.0, [])
    pub, h = publie(cas)
    ind = lecture(cas)
    chk("IPE 300 sur 1 m, G = Q = 5 kN/m : H-EQ gouverne à l'APPUI (x = 0, M = 0, V maximal), au taux de la lecture indépendante",
        h["gouvernant"] == "H-EQ" and pub["H-EQ"]["x"] == 0.0 and egaux(pub["H-EQ"]["taux"], ind["H-EQ"][0]) and ind["H-EQ"][2] == 0.0,
        (h["gouvernant"], pub["H-EQ"]["taux"], pub["H-EQ"]["x"], ind["H-EQ"]))
    # ---- 6. le résultat nomme l'intervalle ; la note et l'écran écrivent le L_d employé
    print("== 6. l'intervalle nommé, le L_d écrit")
    pub, h = publie(Saut(12.6))
    v = pub["H-DEV"]
    hyp = [x for x in h["hypotheses"] if x.startswith("Déversement (classeurs")]
    lam = next((b_ for b_ in h["calcul"] if b_["cle"] == "H-DEV/lambda_ed_d"), None)
    chk("cas du saut à 12,6 kN : H-DEV 42,40 % (G, x = 3,00 m) nomme son intervalle — 0 à 3 m, semelle haute, L_d = 3 m — ; l'hypothèse "
        "écrit « L_d = 3,00 m » et λ_e,d lit L_d = 300 cm (avant : 61,31 %, L_d = 6,00 m)",
        v["taux"] is not None and round(v["taux"] * 100, 2) == 42.40 and v["intervalle"] == {"x1": 0.0, "x2": 3.0, "semelle": "haut", "L_d": 3.0}
        and v["troncon"] == [0.0, 6.0] and len(hyp) == 1 and "L_d = 3,00 m" in hyp[0] and lam is not None
        and any(t["symbole"] == "L_d" and abs(t["valeur"] - 300.0) < 1e-9 for t in lam["termes"]),
        (v["taux"], v.get("intervalle"), hyp, lam))
    pub, h = publie(Appuis(6.0, [2.5, 3.5]))
    hyp = [x for x in h["hypotheses"] if "L_d =" in x]
    chk("barre neuve tenue en haut à 2,5 et 3,5 m : la ligne du déversement écrit L_d = 2,50 m, l'intervalle de l'occurrence (et non le tronçon de 6 m)",
        any("L_d = 2,50 m" in x for x in hyp) and not any("L_d = 6,00 m" in x for x in hyp), hyp)
    # ---- 7. H-EQ ne se calcule pas là où V est nul pour le moteur (le sens de F4, son seuil RELATIF : décision du chef de lot
    # du 17/12/2026 sur le constat de relecture « H-EQ à une racine de V »)
    print("== 7. H-EQ à une racine de V : nulle pour le moteur, à son arrondi près — la ligne ne dépend plus du reste d'arrondi")
    lignes_heq = {}
    for P in (0.0, 0.001, 0.0021, 0.0037, 0.0042):
        b = copy.deepcopy(IPE80)
        if P:
            b["cas"][0]["charges"].append({"type": "P", "v": P, "a": 1.0, "niveau": None, "ss": None})
        r = MO.verifier(b)
        v = next(v for v in r["methodes"]["historique"]["verifications"] if v["id"] == "H-EQ")
        racines = _racines_V(b)
        lignes_heq[P] = (v["taux"], v["x"], v.get("combinaison"), any(abs(v["x"] - x) < 1e-9 for x in racines.get(v.get("combinaison"), ())))
    p0, ps = lignes_heq[0.0], [lignes_heq[P] for P in (0.001, 0.0021, 0.0037, 0.0042)]
    chk("IPE 80 S355, appuis 6 m, G = Q = 5 kN/m, poids propre : H-EQ 61,74 % à l'appui (x = 0) — la racine de V, en x = 3 m, n'est "
        "pas cisaillée (V y est nul exactement)", round(p0[0] * 100, 2) == 61.74 and p0[1] == 0.0 and not p0[3], p0)
    chk("la même barre avec une ponctuelle de plus dans G, en 1 m, de 0,001 ; 0,0021 ; 0,0037 ; 0,0042 kN : la MÊME ligne H-EQ — en "
        "x = 1 m, sous G + Q, jamais à une racine de V — dont le taux ne bouge que de l'effet réel de quelques grammes (moins de 10⁻⁴ "
        "en relatif d'un pas au suivant, en montant) ; avant : 5 799,6 % (à la racine de V, arrondie à 10⁻⁹ m, où restait "
        "|q|·δx > 10⁻⁹ kN) et 3 222,5 % tour à tour",
        all(p[1] == 1.0 and p[2] == "G + Q" and not p[3] for p in ps)
        and all(0.0 <= (b_[0] - a_[0]) / a_[0] <= 1e-4 for a_, b_ in zip(ps, ps[1:])),
        [(round(p[0] * 100, 4), p[1], p[2], "racine de V" if p[3] else "") for p in ps])
    b = copy.deepcopy(IPE80)
    b["cas"][0]["charges"].append({"type": "P", "v": 0.001, "a": 1.0, "niveau": None, "ss": None})
    C, xr = _combinaison_IPE80(b, "G + Q")
    e = C.lire(xr)
    regle = all(hasattr(o, n) for o, n in ((MO, "_V_cisaille"), (MO, "_echelle_V"), (ST, "DX_RACINE"), (C, "densite")))
    seuil_V = ST.NEGLIGEABLE * MO._echelle_V(C) if regle else None
    chk("la règle : à la racine de V de G + Q (x = 2,999983433 m), le reste d'arrondi (|V| > 10⁻⁹ kN, le seuil absolu de F4) est "
        "sous |q(x)|·δx + NEGLIGEABLE·max|V| — V y est nul pour le moteur ; en x = 1 m (la ponctuelle), V est un cisaillement",
        regle and abs(e["V_d"]) > 1e-9 and abs(e["V_d"]) <= C.densite(xr) * ST.DX_RACINE and MO._V_cisaille(C, xr, e["V_d"], seuil_V) == 0.0
        and MO._V_cisaille(C, 1.0, C.lire(1.0)["V_g"], seuil_V) == C.lire(1.0)["V_g"] != 0.0,
        (xr, e["V_d"], regle and C.densite(xr) * ST.DX_RACINE, seuil_V))
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
