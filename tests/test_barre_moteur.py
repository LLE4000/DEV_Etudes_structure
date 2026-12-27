# -*- coding: utf-8 -*-
"""Barres en acier — LA BARRE CHARGÉE (acier/barre/combinaisons.py, statique.py, entree.py, moteur.py) : les cas de
charge, les combinaisons, les efforts le long de la barre, les sections à vérifier, les tronçons de déversement, et les
deux méthodes rendues côte à côte. La spécification : docs/acier/BARRES_ACIER.md § 5.8 et § 9.

Les références :
  1. COMBINAISONS — (6.10) écrite à la main pour G, G + Q, G + Q + neige, deux cas d'une même nature ; la méthode
     historique à 100 %.
  2. STATIQUE — la somme pondérée des cas = le formulaire résolu d'un coup sur les charges pondérées ; le poids propre ;
     l'extremum du moment ; les tronçons (deux appuis, console, poutre continue, maintiens).
  3. R2 DE BOUT EN BOUT (brief § 11.3) — IPE 300, 6 m : q_Ed 3,267 kN/m, P_Ed 36 kN → M_Ed 68,70 kN·m, V_Ed 27,80 kN,
     puis le déversement, égal à l'appel direct de l'Eurocode 3 sur le même tronçon.
  4. L'ENVELOPPE — la disposition défavorable des charges d'une poutre continue ; les efforts d'une section pris
     ENSEMBLE ; la méthode historique dans chaque section ; la console ; les maintiens d'une semelle.
  5. EFFORTS IMPOSÉS — le classeur HEB 200 du bureau : les deux méthodes = leurs appels directs.
  6. SORTIE — formules recalculées par leur gabarit, JSON strict, la barre reçue n'est pas modifiée, refus motivés.
  7. MUTATIONS — chaque altération plausible du texte fait rougir un contrôle.
  8. PURETÉ.
 11. LA FLÈCHE DE SERVICE, ZONE PAR ZONE (NA8, décisions des 14/12 et 15/12/2026) — chaque zone à sa longueur (console et
     débord : 2 × leur longueur), le plus petit L/f : contre l'oracle figé (tests/ref_fleche_zones.json, lu avec json
     seulement ; son script, outils/oracle_fleche_zones.py, n'est jamais importé), sa garde (deux empreintes), la règle
     de choix sur des lectures fabriquées, la travée de C_mi,0 ; et leurs mutations.
 12. UNE BARRE NE DÉPEND QUE D'ELLE-MÊME (27/12/2026, trouvé par le témoin d'identité) — son résultat est le même, à
     l'octet, qu'une autre barre ait été vérifiée avant ou non dans le même processus ; et sa mutation.

    /usr/bin/python3.12 tests/test_barre_moteur.py
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import combinaisons as CO  # noqa: E402
from acier.barre import ec3 as EC  # noqa: E402
from acier.barre import entree as EN  # noqa: E402
from acier.barre import formules as FO  # noqa: E402
from acier.barre import historique as HI  # noqa: E402
from acier.barre import historique_deversement as HD_  # noqa: E402
from acier.barre import mcr as MC_  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import parametres as PA  # noqa: E402
from acier.barre import resultat as RE  # noqa: E402
from acier.barre import section as SE  # noqa: E402
from acier.barre import statique as ST  # noqa: E402
from acier.profiles import catalogue as CAT  # noqa: E402
from rdm import poutres as PO  # noqa: E402

OK, KO = [], []
FICHIERS = ("combinaisons", "statique", "entree", "enveloppe", "moteur")
CHEMINS = {k: os.path.join(RACINE, "acier", "barre", k + ".py") for k in FICHIERS}
POUTRES = os.path.join(RACINE, "rdm", "poutres.py")
FLAMBEMENT = os.path.join(RACINE, "acier", "barre", "ec3_flambement.py")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""))


def proche(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def verif(r, id_):
    return next((v for v in r["verifications"] if v["id"] == id_), None)


def q(v, a, b):
    return {"type": "q", "v": v, "a": a, "b": b}


def P_(v, a):
    return {"type": "P", "v": v, "a": a}


def barre(**k):
    b = EN.nouvelle_barre("B")
    b.update(k)
    b["parametres"] = {**SOLVEUR_ELASTIQUE, **(k.get("parametres") or {})}   # (mise à jour 1 : voir SOLVEUR_ELASTIQUE)
    return b


# (reprise du lot B, le harnais suit : s_s = 0 et c = 0 saisis — sans eux, aucun lieu de l'âme ne décide et la comparaison n'a
#  pas sa ligne : brief § 8.3, point 5 ; la charge de mi-portée, sans maintien, reste « décision impossible »)
R2 = dict(poids_propre=False, appuis={"mode": "poses", "ss": 0.0, "c": 0.0},
          cas=[{"nom": "G", "nature": "permanent", "charges": [q(2.42, 0.0, 6.0), dict(P_(10.0, 3.0), ss=0.0)]},
               {"nom": "Q", "nature": "exploitation_A", "charges": [dict(P_(15.0, 3.0), ss=0.0)]}])
CONTINUE = dict(profil="HEA 200", modele="continue", travees=[5.0, 5.0], poids_propre=False,
                cas=[{"nom": "G", "nature": "permanent", "charges": [q(6.0, 0.0, 10.0)]},
                     {"nom": "Q1", "nature": "exploitation_B", "charges": [q(8.0, 0.0, 5.0)]},
                     {"nom": "Q2", "nature": "exploitation_B", "charges": [q(8.0, 5.0, 10.0)]}])


# ------------------------------------------------------------------ les contrôles de référence (rejoués par les mutations)
# (mise à jour 1 : le harnais suit) ces contrôles valident le SOLVEUR de M_cr et la section élastique (valeurs du brief v12,
# des classeurs et de la note du bureau) : moteur.verifier garde ces deux réglages ; la formule de l'annexe E ANB (décision
# n° 12) et la classe 2 efficace (n° 11), les défauts d'aujourd'hui, sont figées par tests/test_barre_maj1.py
SOLVEUR_ELASTIQUE = {"mcr_retenu": "solveur", "ame_classe_3": "elastique"}


class _Reglages:
    """Le moteur, dont ``verifier`` reçoit les réglages du solveur et de l'élastique (sauf s'ils sont donnés)."""

    def __init__(self, mod):
        self._mod = mod

    def __getattr__(self, k):
        return getattr(self._mod, k)

    def verifier(self, b):
        return self._mod.verifier({**b, "parametres": {**SOLVEUR_ELASTIQUE, **(b.get("parametres") or {})}})


def controles(M=None):
    M = M or {"combinaisons": CO, "statique": ST, "entree": EN, "moteur": MO}
    co, st, en, mo = M["combinaisons"], M["statique"], M["entree"], _Reglages(M["moteur"])
    C = []

    def c(nom, cond, info=""):
        C.append((nom, bool(cond), info))

    Pm = PA.jeu()
    # ---- 1. les combinaisons
    G, Q, S = {"nom": "G", "nature": "permanent"}, {"nom": "Q", "nature": "exploitation_A"}, {"nom": "S", "nature": "neige"}
    c("un seul cas permanent : une seule combinaison, 1,35·G", [(x["nom"], x["facteurs"]) for x in co.elu([G], Pm)] == [("1,35·G", [1.35])])
    c("G + Q : 1,35·G ; 1,35·G + 1,5·Q ; G + 1,5·Q (G favorable)",
      [(x["nom"], x["facteurs"]) for x in co.elu([G, Q], Pm)] == [("1,35·G", [1.35, 0.0]), ("1,35·G + 1,5·Q", [1.35, 1.5]), ("G + 1,5·Q", [1.0, 1.5])])
    noms = {x["nom"]: x["facteurs"] for x in co.elu([G, Q, S], Pm)}
    c("G + Q (catégorie A) + neige : neuf combinaisons — chaque arrangement, chaque dominante ; l'accompagnement reçoit 1,5·ψ₀ "
      "(neige 1,5·0,5 = 0,75 ; exploitation 1,5·0,7 = 1,05)",
      len(noms) == 9 and all(proche(a, b) for a, b in zip(noms["1,35·G + 1,5·Q + 0,75·S"], [1.35, 1.5, 0.75]))
      and all(proche(a, b) for a, b in zip(noms["1,35·G + 1,05·Q + 1,5·S"], [1.35, 1.05, 1.5])) and "G + 1,5·S" in noms and "1,35·G + 1,5·Q" in noms, sorted(noms))
    Q1, Q2 = {"nom": "Q1", "nature": "exploitation_B"}, {"nom": "Q2", "nature": "exploitation_B"}
    noms = {x["nom"]: x["facteurs"] for x in co.elu([G, Q1, Q2], Pm)}
    c("deux cas de la MÊME nature (une charge d'exploitation sur chaque travée) : une seule action disposée librement — 1,5 sur les deux, "
      "et chaque travée chargée seule ; sept combinaisons",
      len(noms) == 7 and noms["1,35·G + 1,5·Q1 + 1,5·Q2"] == [1.35, 1.5, 1.5] and noms["1,35·G + 1,5·Q1"] == [1.35, 1.5, 0.0]
      and noms["G + 1,5·Q2"] == [1.0, 0.0, 1.5], sorted(noms))
    H = {"nom": "T", "nature": "exploitation_H"}
    noms = [x["nom"] for x in co.elu([G, H, S], Pm)]
    c("toiture (catégorie H, ψ₀ = 0) en accompagnement : elle disparaît de la combinaison, sans doublon",
      "1,35·G + 1,5·S" in noms and len(noms) == len(set(noms)) and not any("0·T" in n for n in noms), noms)
    c("méthode historique : G + ΣQ à 100 %, pour chaque arrangement — G ; G + Q ; G + S ; G + Q + S",
      [(x["nom"], x["facteurs"]) for x in co.service([G, Q, S])] == [("G", [1.0, 0.0, 0.0]), ("G + Q", [1.0, 1.0, 0.0]), ("G + S", [1.0, 0.0, 1.0]),
                                                                    ("G + Q + S", [1.0, 1.0, 1.0])])
    # lot C, C2 : la limite compte les NATURES d'actions variables, plus les cas (cinq cas d'une nature passent)
    W, T = {"nom": "W", "nature": "vent"}, {"nom": "T", "nature": "temperature"}
    c("domaine : aucun cas, nature inconnue, plus de quatre natures d'actions variables — refusés",
      all(_refuse(f) for f in (lambda: co.elu([], Pm), lambda: co.elu([{"nom": "X", "nature": "seisme"}], Pm),
                               lambda: co.elu([G, Q, dict(Q, nom="Q2", nature="exploitation_B"), S, W, T], Pm))))

    # ---- 2. la statique
    b = en.normaliser(barre(travees=[6.0], cas=[{"nom": "G", "nature": "permanent", "N": 30.0, "charges": [q(4.0, 0.0, 6.0), P_(10.0, 2.0)]},
                                               {"nom": "Q", "nature": "exploitation_A", "N": 20.0, "charges": [q(3.0, 1.0, 5.0)]}]))
    s = SE.du_catalogue(b["profil"])
    cas = st.cas_complets(b, s)
    g = st.poids_propre(s)
    c("poids propre : 78,6 kN/m³ × A (brief H13 ; décision du 16/11/2026, « 78,6 partout ») — IPE 300 : 53,81 cm² → 0,423 kN/m (la masse du "
      "catalogue × 9,81 donnait 0,414), un cas permanent en tête ; le moteur le NOMME dans son résultat (l'écran le lit, il ne le recalcule pas)",
      proche(g, 78.6 * CAT.par_nom()["IPE 300"]["A"] * 1e-4) and round(g, 3) == 0.423 and cas[0]["nom"] == st.POIDS_PROPRE
      and proche(mo.verifier(barre())["poids_propre"], g)
      and cas[0]["nature"] == "permanent" and cas[0]["charges"] == [dict(q(g, 0.0, 6.0), niveau=st.GRAVITE)] and cas[0]["N"] == 0.0 and len(cas) == 3
      and len(st.cas_complets(dict(b, poids_propre=False), s)) == 2, g)
    sols = st.resoudre(b, cas, 1.0e4)
    f = [1.35, 1.35, 1.5]
    comb = st.Combinaison("x", sols, f, [cc.get("N", 0.0) for cc in cas])
    direct = PO.resoudre("appuis", [6.0], [q(1.35 * g, 0.0, 6.0), q(1.35 * 4.0, 0.0, 6.0), P_(13.5, 2.0), q(4.5, 1.0, 5.0)], 1.0e4)
    ecarts = []
    for x in (0.0, 1.0, 2.0, 2.5, 3.7, 5.0, 6.0):
        e, d = comb.lire(x), direct.evaluer(x)
        if not all(proche(e[k], d[k], 1e-9) for k in ("M_g", "M_d", "V_g", "V_d", "f")):
            ecarts.append((x, e, d))
    c("une combinaison = la somme pondérée des cas : M, V (des deux côtés d'une section) et la flèche égalent le formulaire résolu d'un coup "
      "sur les charges pondérées ; N = Σ γ·N (1,35·30 + 1,5·20 = 70,5 kN)", not ecarts and proche(comb.N, 70.5), ecarts[:1])
    xs = st.sections(b, comb, st.ruptures(sols))
    Mmax = max(comb.M(6.0 * i / 6000.0) for i in range(6001))
    c("les sections à vérifier : les appuis, chaque rupture de chargement (1, 2 et 5 m) et l'extremum du moment de la travée, au millionième",
      {0.0, 1.0, 2.0, 5.0, 6.0} <= set(xs) and max(comb.M(x) for x in xs) >= Mmax and proche(max(comb.M(x) for x in xs), Mmax, 1e-6)
      and len(xs) == 6, (xs, Mmax))
    # l'extremum EXACT : l'effort tranchant est un polynôme de degré 2 au plus entre deux ruptures
    bt = en.normaliser(barre(travees=[6.0], poids_propre=False,
                             cas=[{"nom": "G", "nature": "permanent", "charges": [{"type": "tri", "v": 9.0, "a": 0.0, "b": 6.0, "sens": "croissante"}]}]))
    solt = st.resoudre(bt, st.cas_complets(bt, s), 1.0e4)
    combt = st.Combinaison("x", solt, [1.0], [0.0])
    xt = st.sections(bt, combt, st.ruptures(solt))
    bd = en.normaliser(barre(travees=[6.0], poids_propre=False,
                             cas=[{"nom": "G", "nature": "permanent", "charges": [{"type": "tri", "v": 9.0, "a": 0.0, "b": 6.0, "sens": "decroissante"}]}]))
    sold = st.resoudre(bd, st.cas_complets(bd, s), 1.0e4)
    xd = st.sections(bd, st.Combinaison("x", sold, [1.0], [0.0]), st.ruptures(sold))
    c("charge triangulaire sur deux appuis : le moment est maximal en L/√3 = 3,464102 m (en L − L/√3 = 2,535898 m quand le triangle "
      "décroît) et vaut q·L²/(9·√3) = 20,785 kN·m — trouvé par la racine de l'effort tranchant (le chercheur d'extrêmes de "
      "rdm/poutres.py, lot DH, K7.1), à 10⁻⁹ m (l'arrondi de la grille)",
      xt == [0.0, round(6.0 / math.sqrt(3.0), 9), 6.0] and xd == [0.0, round(6.0 - 6.0 / math.sqrt(3.0), 9), 6.0]
      and proche(combt.M(xt[1]), 9.0 * 36.0 / (9.0 * math.sqrt(3.0)), 1e-9), (xt, xd, combt.M(xt[1])))
    b2 = en.normaliser(barre(modele="continue", travees=[5.0, 5.0], poids_propre=False,
                             cas=[{"nom": "G", "nature": "permanent", "charges": [q(8.0, 0.0, 10.0)]}]))
    sol2 = st.resoudre(b2, st.cas_complets(b2, s), 1.0e4)
    comb2 = st.Combinaison("x", sol2, [1.0], [0.0])
    c("poutre continue de 2 × 5 m sous charge uniforme : l'extremum de CHAQUE travée est une section à vérifier (à 3/8 de la portée : "
      "1,875 et 8,125 m) — et (lot C, brief § 10) les RACINES du moment (à 3/4 de chaque portée depuis la rive : 3,75 et 6,25 m)",
      st.sections(b2, comb2, st.ruptures(sol2)) == [0.0, 1.875, 3.75, 5.0, 6.25, 8.125, 10.0], st.sections(b2, comb2, st.ruptures(sol2)))
    # (lot DH, K7.1) le SOMMET de V et la seconde racine de V : console de 4 m, G = 10 kN/m + triangle de 0 à −18 kN/m, un seul
    # morceau entre ruptures — p = 10 − 4,5·x s'annule en 20/9 m, V(x) = 4 − 10·x + 2,25·x² (kN, × 1,35) s'annule en 4/9 m
    # et au bout : V z,Ed = 1,35 × 64/9 = 9,6 kN au sommet (la grille lisait 5,4 à l'encastrement), M y,Ed = 1,35 × 12 288/729
    # = 22,7556 kN·m en 4/9 m (la racine de V, entre deux points de même signe sans le sommet)
    rv = mo.verifier(barre(modele="console", travees=[4.0], profil="IPE 200", poids_propre=False,
                           cas=[{"nom": "G", "nature": "permanent", "charges": [q(10.0, 0.0, 4.0), {"type": "tri", "v": -18.0, "a": 0.0,
                                                                                                    "b": 4.0, "sens": "croissante"}]}]))
    vv, vm = verif(rv["methodes"]["ec3"], "E-Vz"), verif(rv["methodes"]["ec3"], "E-My")
    c("(lot DH, K7.1) le sommet de V, là où la densité de charge s'annule, est une section vérifiée : console de 4 m, G = 10 kN/m + "
      "triangle de 0 à −18 kN/m — V z,Ed = 9,6 kN en x = 20/9 m (5,4 kN sans lui) et M y,Ed = 22,7556 kN·m en x = 4/9 m, la "
      "racine de V que le sommet sépare du bout",
      vv is not None and vm is not None and proche(vv["valeur"], 1.35 * 64.0 / 9.0) and abs(vv["x"] - round(20.0 / 9.0, 9)) <= 1e-9
      and proche(vm["valeur"], 1.35 * 12288.0 / 729.0) and abs(vm["x"] - round(4.0 / 9.0, 9)) <= 1e-9,
      (vv and (vv["valeur"], vv["x"]), vm and (vm["valeur"], vm["x"])))
    # un appui à une somme de portées INEXACTE en binaire (3,37 + 2,18 = 5,550000000000001), lu à 5,55 : les trois moments, à la main
    L1, L2, L3, qi = 3.37, 2.18, 3.45, 30.0
    a11, a22, s1, s2 = 2 * (L1 + L2), 2 * (L2 + L3), -qi * (L1 ** 3 + L2 ** 3) / 4, -qi * (L2 ** 3 + L3 ** 3) / 4
    MC = (a11 * s2 - L2 * s1) / (a11 * a22 - L2 * L2)
    VCd = qi * L3 / 2 - MC / L3                                   # à droite de l'appui C
    M3 = MC + VCd ** 2 / (2 * qi)                                 # le moment maximal de la travée CD
    ri = [mo.verifier(barre(modele="continue", travees=t_, poids_propre=False,
                            cas=[{"nom": "G", "nature": "permanent", "charges": [q(qi, 0.0, sum(t_))]}])) for t_ in ([L1, L2, L3], [L3, L2, L1])]
    vi = [{i: verif(r_["methodes"][m], i) for m, ids in (("ec3", ("E-My", "E-Vz")), ("historique", ("H-DEV", "H-EQ"))) for i in ids} for r_ in ri]
    bi = en.normaliser(barre(modele="continue", travees=[L1, L2, L3], poids_propre=False,
                             cas=[{"nom": "G", "nature": "permanent", "charges": [q(qi, 0.0, L1 + L2 + L3)]}]))
    combi = st.Combinaison("x", st.resoudre(bi, st.cas_complets(bi, s), 1.0e4), [1.0], [0.0])
    c("appui à 3,37 + 2,18 = 5,550000000000001 m, lu à 5,55 (IPE 300, 30 kN/m) : ses deux côtés sont dans deux travées — V_Ed = 1,35 × 60,15 kN "
      "à droite de C et M_Ed = 1,35 × 31,32 kN·m dans la travée CD (trois moments, à la main) ; la poutre retournée donne les mêmes taux "
      "(E-My, E-Vz, H-DEV, H-EQ) ; le moment lu seul y est celui de la lecture complète, au bit près",
      L1 + L2 != 5.55 and proche(vi[0]["E-Vz"]["valeur"], 1.35 * abs(VCd), 1e-9)
      and proche(vi[0]["E-My"]["valeur"], 1.35 * M3, 1e-9) and all(proche(vi[0][i]["taux"], vi[1][i]["taux"], 1e-9) for i in vi[0])
      and combi.M(5.55) == combi.lire(5.55)["M_d"], [(i, vi[0][i]["taux"], vi[1][i]["taux"]) for i in vi[0]])
    # le moment lu seul (M) est celui de la lecture complète (lire) : à droite, à gauche au bout — couple et appuis compris
    bm2 = en.normaliser(barre(modele="continue", travees=[4.0, 6.0], poids_propre=False,
                              cas=[{"nom": "G", "nature": "permanent", "charges": [q(7.0, 0.0, 10.0), {"type": "C", "v": 12.0, "a": 2.5}, P_(9.0, 7.0)]}]))
    solm = st.resoudre(bm2, st.cas_complets(bm2, s), 1.0e4)
    combm = st.Combinaison("x", solm, [1.35], [0.0])
    ecarts_M = [x for x in [0.0, 1.0, 2.5, 3.999, 4.0, 4.001, 7.0, 9.3, 10.0, 10.5, -1.0]
                if combm.M(x) != (combm.lire(x)["M_g"] if x >= 10.0 else combm.lire(x)["M_d"])]
    saut = combm.lire(2.5)
    c("le moment lu seul (pour le moment critique) est celui de la lecture complète, au bit près : à DROITE d'un couple (le saut de "
      "12 × 1,35 kN·m est là), sur un appui intermédiaire, au bout de la barre (à gauche) et hors de la barre",
      not ecarts_M and proche(saut["M_d"] - saut["M_g"], 1.35 * 12.0, 1e-9) and combm.M(2.5) == saut["M_d"] and combm.M(10.0) == combm.lire(10.0)["M_g"],
      (ecarts_M, saut["M_g"], saut["M_d"]))
    # les lectures sont gardées : une section déjà lue n'est pas recalculée
    lus = [0]
    for sol_ in sols:
        def compter(x, f_=sol_.sol.evaluer):
            lus[0] += 1
            return f_(x)
        sol_.sol.evaluer = compter
    autre = st.Combinaison("y", sols, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    deja = [autre.lire(x)["M_d"] for x in (1.0, 2.0, 2.5)]
    n_deja = lus[0]
    neuf = autre.lire(4.32171)
    c("les lectures sont gardées : une autre combinaison relit les sections déjà lues sans rien recalculer ; une section neuve est "
      "calculée une fois par cas ; une lecture répétée rend le même objet", n_deja == 0 and lus[0] == len(sols)
      and autre.lire(4.32171) is neuf and lus[0] == len(sols)
      and all(proche(v_, sum(sol_.sol.evaluer(x)["M_d"] for sol_ in sols), 1e-12) for v_, x in zip(deja, (1.0, 2.0, 2.5))), (n_deja, lus[0]))
    tr = st.troncons(b, s)
    c("deux appuis : un tronçon, d'une fourche à l'autre", [(t["x1"], t["x2"], t["appuis"], t["maintiens"]) for t in tr] == [(0.0, 6.0, ("fourche", "fourche"), [])])
    bm = en.normaliser(barre(maintiens=[{"x": 4.0, "genre": "bas"}, {"x": 2.0, "genre": "complet"}, {"x": 3.0, "genre": "haut"}]))
    tr = st.troncons(bm, s)
    cote = (300.0 - 10.7) / 2.0
    c("maintiens : un maintien COMPLET coupe la barre (0–2 m, 2–6 m) ; un maintien d'une seule semelle reste dans son tronçon, à la cote du plan "
      "moyen de la semelle (+144,65 mm en haut, −144,65 mm en bas), en abscisse locale",
      [(t["x1"], t["x2"]) for t in tr] == [(0.0, 2.0), (2.0, 6.0)] and tr[0]["maintiens"] == []
      and all(proche(a, b) for (a, _), (b, _) in zip(tr[1]["maintiens"], [(1000.0, 0), (2000.0, 0)]))
      and [round(z, 2) for _, z in tr[1]["maintiens"]] == [round(cote, 2), -round(cote, 2)], tr)
    bc = en.normaliser(barre(modele="console", travees=[2.0], cas=[{"nom": "G", "nature": "permanent", "charges": [P_(8.0, 2.0)]}]))
    c("console : un tronçon, ENCASTRÉ à la racine et LIBRE au bout ; un maintien complet au bout en fait une fourche",
      [t["appuis"] for t in st.troncons(bc, s)] == [("encastre", "libre")]
      and [t["appuis"] for t in st.troncons(dict(bc, maintiens=[{"x": 2.0, "genre": "complet"}]), s)] == [("encastre", "fourche")])
    bk = en.normaliser(barre(**CONTINUE))
    c("poutre continue : un tronçon par travée (l'appui intermédiaire tient la poutre)",
      [(t["x1"], t["x2"]) for t in st.troncons(bk, SE.du_catalogue("HEA 200"))] == [(0.0, 5.0), (5.0, 10.0)])
    casx = [{"nom": "G", "nature": "permanent", "charges": [q(4.0, 0.0, 6.0), P_(10.0, 1.0), P_(7.0, 3.5), {"type": "tri", "v": 6.0, "a": 2.0, "b": 6.0, "sens": "croissante"}]}]
    rep, pon = st.charges_du_troncon(casx, [1.5], {"x1": 2.0, "x2": 6.0}, 150.0)
    c("les charges d'un tronçon (2 à 6 m) : pondérées, en N et mm, en abscisse locale, à leur cote ; la charge hors du tronçon est écartée ; "
      "une charge triangulaire garde ses deux intensités d'extrémité",
      pon == [(1500.0, 10500.0, 150.0)] and len(rep) == 2 and all(proche(a, b) for a, b in zip(rep[0], (0.0, 4000.0, 6.0, 6.0, 150.0)))
      and all(proche(a, b) for a, b in zip(rep[1], (0.0, 4000.0, 0.0, 9.0, 150.0))), (rep, pon))

    # ---- 3. R2 de bout en bout
    r = mo.verifier(barre(**R2))
    stq = r["statique"]
    i3 = stq["enveloppes"]["ec3"]["x"].index(3.0)
    e3 = r["methodes"]["ec3"]
    c("R2 (IPE 300 S235, 6 m, G = 2,42 kN/m + 10 kN à mi-portée, Q = 15 kN à mi-portée) : q_Ed = 1,35·2,42 = 3,267 kN/m, P_Ed = 36 kN → "
      "M_Ed = 68,70 kN·m à mi-portée, V_Ed = 27,80 kN à l'appui ; combinaison gouvernante 1,35·G + 1,5·Q",
      proche(stq["enveloppes"]["ec3"]["M_max"][i3], 3.267 * 36 / 8 + 36.0 * 6 / 4) and proche(stq["enveloppes"]["ec3"]["V_max"][0], 3.267 * 3 + 18.0)
      and round(verif(e3, "E-My")["valeur"], 2) == 68.70 and round(verif(e3, "E-Vz")["valeur"], 2) == 27.80 and verif(e3, "E-My")["x"] == 3.0
      and verif(e3, "E-Vz")["x"] in (0.0, 6.0) and e3["combinaison"] == "1,35·G + 1,5·Q", (verif(e3, "E-My"), e3["combinaison"]))
    s3 = SE.du_catalogue("IPE 300")

    def M23(x):
        return 3.267 * x * (6000.0 - x) / 2.0 + 36000.0 * (x if x <= 3000.0 else 6000.0 - x) / 2.0

    direct = EC.verifier({"section": s3, "nuance": "S235", "MyEd": M23(3000.0), "axes": {"y": {"L": 6000.0}, "z": {"L": 6000.0}},
                          "deversement": {"troncon": {"L": 6000.0, "moment": M23, "reparties": [(0.0, 6000.0, 3.267, 150.0)],
                                                      "ponctuelles": [(3000.0, 36000.0, 150.0)]}}})
    Dm, Dd = e3["grandeurs"]["deversement"], direct["grandeurs"]["deversement"]
    c("R2 : le déversement de la barre chargée (tronçon de 6 m, charges sur la semelle haute, diagramme réel) = l'appel direct de l'Eurocode 3 "
      "sur le même tronçon, à 10⁻⁸ ; M_cr = 86,4 kN·m — à moins de 1 % de la référence R3 (86,98, propriétés des catalogues) ; taux 109,9 % avec le "
      "couple (0,2 ; 1,0) de l'ANB:2018, 6.3.2.3(1) (R3 du brief : 1,093 ; l'ancien couple (0,4 ; 0,75) donnait 89,5 %)",
      proche(Dm["M_cr"], Dd["M_cr"], 1e-8) and proche(verif(e3, "E-Mb")["taux"], verif(direct, "E-Mb")["taux"], 1e-8)
      and abs(Dm["M_cr"] / 86.98e6 - 1) < 0.01 and round(verif(e3, "E-Mb")["taux"], 3) == 1.099 and verif(e3, "E-Mb")["troncon"] == [0.0, 6.0]
      and Dm["kc"] == 1.0, (Dm["M_cr"], verif(e3, "E-Mb")["taux"]))
    rc_, rb_ = (mo.verifier(barre(niveau=n_, **R2))["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"] for n_ in ("centre", "bas"))
    c("le niveau d'application des charges : semelle haute < centre de cisaillement < semelle basse", Dm["M_cr"] < rc_ < rb_, (Dm["M_cr"], rc_, rb_))
    h3 = r["methodes"]["historique"]
    Ms, Vs = 2.42 * 36 / 8 + 25.0 * 6 / 4, 2.42 * 3 + 12.5
    hd = HI.verifier({"section": s3, "fy": 235.0, "P": 0.0, "My": Ms * 1e6, "Vz": 12.5e3, "axes": {"y": {"L": 6000.0}, "z": {"L": 6000.0}},
                      "deversement": {"Lc": 6000.0}})
    c("R2, méthode ELS : charges de SERVICE (G + Q : M = 48,39 kN·m), dans la section de mi-portée avec l'effort tranchant qui s'y "
      "trouve (12,5 kN, et non les 19,76 kN de l'appui) = l'appel direct ; le déversement des classeurs sur 6 m (lot B, brief v12 § 6.4 : la ligne "
      "« déversement », M/W ≤ σ_adm,d) rend la barre non conforme",
      h3["combinaison"] == "G + Q" and proche(Ms, 48.39) and proche(verif(h3, "H-DEV")["valeur"], verif(hd, "H-DEV")["valeur"], 1e-8)
      and proche(verif(h3, "H-DEV")["limite"], verif(hd, "H-DEV")["limite"], 1e-8) and verif(h3, "H-SIGMA") is None
      and proche(verif(h3, "H-EQ")["valeur"], verif(hd, "H-EQ")["valeur"], 1e-8) and verif(h3, "H-DEV")["x"] == 3.0 and h3["statut"] == RE.NOK
      and proche(Vs, 19.76), (verif(h3, "H-EQ"), Ms, Vs))
    # (lot C, C0f : la comparaison vit dans acier/barre/comparaison.py — ses sept sujets du brief § 9 ; « Le plus défavorable » et la
    # ligne de l'âme, qui redisaient les verdicts et le bloc de l'âme, sont partis — le harnais suit)
    cmp_ = {x["sujet"]: x for x in r["comparaison"]}
    dv_ = cmp_.get("Déversement") or {}
    c("R2 : les deux méthodes côte à côte, sujet par sujet (lot C : comparaison.py) — le déversement porte H-DEV (ELS) et E-Mb (Eurocode 3), "
      "leurs taux, leurs statuts et leur écart en points ; l'âme (EN 1993-1-5) vaut pour les deux : « commun » ; plus de ligne « Le plus "
      "défavorable » ; le statut de la barre est le plus sévère",
      "Le plus défavorable" not in cmp_ and dv_.get("historique", {}).get("gouvernant") == "H-DEV" and dv_["ec3"]["gouvernant"] == "E-Mb"
      and proche(dv_["historique"]["taux"], verif(h3, "H-DEV")["taux"]) and proche(dv_["ec3"]["taux"], verif(e3, "E-Mb")["taux"])
      and proche(dv_["ecart"], 100.0 * (dv_["ec3"]["taux"] - dv_["historique"]["taux"])) and dv_["commun"] is None
      and cmp_["Âme sous charges"]["commun"] is not None and cmp_["Âme sous charges"]["historique"] is None
      and r["statut"] == RE.NOK and e3["statut"] == RE.NOK, r["comparaison"])
    fl = stq["fleche"]
    EI = 210000.0 * s3["Iy"] / 1e9
    c("la flèche de service (information) : 5·q·L⁴/(384·E·I) + P·L³/(48·E·I) = 8,7 mm à mi-portée, L/687",
      proche(fl["valeur"], (5 * 2.42 * 6 ** 4 / (384 * EI) + 25.0 * 6 ** 3 / (48 * EI)) * 1e3, 1e-9) and fl["x"] == 3.0 and round(fl["rapport"]) == 687, fl)
    r1 = mo.verifier(barre(poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 6.0)]}]))
    r2 = mo.verifier(barre(poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [P_(20.0, 3.0)]}]))
    c("k_c du tableau 6.6 reconnu sur une poutre sur deux appuis : charges uniformes sur toute la portée 0,94 ; une seule charge à mi-portée 0,86 ; "
      "le mélange des deux (R2) : hors tableau, k_c = 1",
      r1["methodes"]["ec3"]["grandeurs"]["deversement"]["kc"] == 0.94 and r2["methodes"]["ec3"]["grandeurs"]["deversement"]["kc"] == 0.86)

    # ---- 4. l'enveloppe
    # ses abscisses : R2 (une charge ponctuelle à mi-portée) — V saute de P_Ed à 3 m, pas M
    eR2 = mo.verifier(barre(**R2))["statique"]["enveloppes"]["ec3"]
    i_g = eR2["x"].index(3.0)
    VA = 3.267 * 3 + 18.0
    c("les enveloppes portent LEURS abscisses : doublée là où V saute (la charge ponctuelle à 3 m : la lecture de gauche +8,0 kN, puis celle de "
      "droite −28,0 — un saut de P_Ed = 36 kN, vertical au tracé), une seule ailleurs ; aux deux bouts de la barre, la seule lecture du côté de la "
      "barre (V = +27,8 kN en A et −27,8 en B : jamais le zéro du dehors, ni dans les maximums ni dans les minimums)",
      eR2["x"].count(3.0) == 2 and eR2["x"][i_g + 1] == 3.0 and proche(eR2["V_max"][i_g], VA - 3.267 * 3) and proche(eR2["V_min"][i_g + 1], -VA + 3.267 * 3)
      and proche(eR2["V_max"][i_g] - eR2["V_min"][i_g + 1], 36.0) and proche(eR2["M_max"][i_g], eR2["M_max"][i_g + 1])
      and eR2["x"].count(0.0) == 1 and eR2["x"].count(6.0) == 1 and eR2["x"].count(1.5) == 1 and eR2["x"] == sorted(eR2["x"])
      and proche(eR2["V_max"][0], VA) and eR2["V_min"][0] > 1.0 and proche(eR2["V_min"][-1], -VA) and eR2["V_max"][-1] < -1.0
      and len({len(eR2[k]) for k in ("x", "M_max", "M_min", "V_max", "V_min")}) == 1,
      (eR2["x"][i_g - 1:i_g + 3], eR2["V_max"][i_g:i_g + 2], eR2["V_min"][i_g:i_g + 2], eR2["V_min"][0], eR2["V_max"][-1]))
    r = mo.verifier(barre(**CONTINUE))
    env = r["statique"]["enveloppes"]["ec3"]
    xg = env["x"]
    q1 = 1.35 * 6 + 1.5 * 8
    MB_tout = -q1 * 25 / 8
    RA = q1 * 5 / 2 - (q1 + 1.35 * 6) * 25 / 16 / 5
    Mtravee = RA ** 2 / (2 * q1)
    e = r["methodes"]["ec3"]
    c("poutre continue 2 × 5 m, une charge d'exploitation par travée : le moment sur appui vient des DEUX travées chargées (−q·L²/8 = −62,8 kN·m), "
      "le moment en travée d'UNE seule travée chargée (42,7 kN·m, contre 35,3 toutes chargées) — l'enveloppe trouve la disposition défavorable",
      proche(env["M_min"][xg.index(5.0)], MB_tout) and abs(max(m for x, m in zip(xg, env["M_max"]) if x <= 5.0) / Mtravee - 1) < 2e-3
      and round(Mtravee, 1) == 42.7 and round(MB_tout, 1) == -62.8 and verif(e, "E-My")["x"] == 5.0
      and proche(verif(e, "E-My")["valeur"], -MB_tout) and verif(e, "E-My")["combinaison"] == "1,35·G + 1,5·Q1 + 1,5·Q2",
      (env["M_min"][xg.index(5.0)], MB_tout, Mtravee))
    c("le bilan de chaque combinaison est rendu (sept combinaisons), avec sa vérification gouvernante et son taux",
      len(e["combinaisons"]) == 7 and all(x["gouvernant"] and x["taux"] is not None for x in e["combinaisons"])
      and proche(max(x["taux"] for x in e["combinaisons"]), e["taux_max"]))
    # les efforts d'une section sont pris ENSEMBLE : une forte charge près d'un appui
    br = barre(profil="IPE 300", travees=[2.0], poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [P_(400.0, 0.5)]}])
    r = mo.verifier(br)
    e = r["methodes"]["ec3"]
    Vg, Mx = 1.35 * 400 * 1.5 / 2.0, 1.35 * 400 * 1.5 / 2.0 * 0.5
    rs = __import__("acier.barre.ec3_section", fromlist=["x"]).verifier({"section": s3, "nuance": "S235", "MyEd": Mx * 1e6, "VzEd": Vg * 1e3})
    c("charge de 400 kN à 0,5 m d'un appui (portée 2 m) : sous la charge, V = 405 kN à gauche (> 0,5·V_pl) AVEC M = 202,5 kN·m → « flexion et "
      "effort tranchant » vérifiée là, égale à l'appel direct de la section ; elle est refusée, et la barre avec",
      verif(e, "E-MV") is not None and verif(e, "E-MV")["x"] == 0.5 and proche(verif(e, "E-MV")["limite"], verif(rs, "E-MV")["limite"], 1e-9)
      and proche(Vg, 405.0) and proche(Mx, 202.5) and verif(e, "E-MV")["statut"] == RE.NOK and e["statut"] == RE.NOK, verif(e, "E-MV"))
    # la console
    r = mo.verifier(barre(profil="IPE 240", modele="console", travees=[2.0], poids_propre=False,
                          cas=[{"nom": "G", "nature": "permanent", "N": 50.0, "charges": [P_(8.0, 2.0)]}]))
    e = r["methodes"]["ec3"]
    # (intégration du lot B, point 4 : u = 2,1 de la console, « encastrée – libre » du tableau d'aide, brief § 13.3 — le
    # harnais suit : 2 → 2,1 ; 4000 → 4200 mm)
    c("console de 2 m sous une charge en bout et un effort normal : le moment est à l'encastrement (1,35·8·2 = 21,6 kN·m, x = 0) ; elle flambe "
      "sur 2,1 fois sa longueur autour des DEUX axes (bout libre : il se déplace latéralement comme dans le plan ; brief § 13.3), dans les deux "
      "méthodes, sans avis (aucun maintien) ; son tronçon de déversement est encastré puis libre",
      proche(verif(e, "E-My")["valeur"], 21.6) and verif(e, "E-My")["x"] == 0.0 and e["grandeurs"]["flambement"]["y"]["Lcr"] == 4200.0
      and e["grandeurs"]["flambement"]["z"]["Lcr"] == 4200.0 and r["methodes"]["historique"]["grandeurs"]["z"]["Lf"] == 4200.0
      and not any(a["code"] == "console_Lz" for m_ in r["methodes"].values() for a in m_["alertes"])
      and e["grandeurs"]["deversement"]["troncon"]["appuis"] == ["encastre", "libre"] and verif(e, "E-Mb") is not None,
      (e["grandeurs"]["flambement"]["y"], e["grandeurs"]["flambement"]["z"]))
    # (lot B, défaut non conservatif : L_cr,z d'une console valait L) — un maintien complet au bout, des maintiens intermédiaires seuls
    def console_(m_, f_, N_=50.0, methodes_=("historique", "ec3")):
        return mo.verifier(barre(profil="IPE 240", modele="console", travees=[2.0], poids_propre=False, maintiens=m_, methodes=list(methodes_),
                                 flambement={"y": {"L": None, "u": 1.0}, "z": {"L": f_, "u": 1.0}},
                                 cas=[{"nom": "G", "nature": "permanent", "N": N_, "charges": [P_(8.0, 2.0)]}]))
    m1 = [{"x": 1.0, "genre": "complet"}]
    cs = {"bout": console_([{"x": 2.0, "genre": "complet"}], None), "milieu": console_(m1, None), "donnee": console_(m1, 1.5)}
    Lz = {k_: (x["methodes"]["ec3"]["grandeurs"]["flambement"]["z"]["Lcr"], x["methodes"]["historique"]["grandeurs"]["z"]["Lf"]) for k_, x in cs.items()}
    cs.update({"sans N": console_(m1, None, 0.0), "traction": console_(m1, None, -50.0), "EC3 seul": console_(m1, None, methodes_=("ec3",))})
    avis = {k_: {n_: [a for a in m_["alertes"] if a["code"] == "console_Lz"] for n_, m_ in x["methodes"].items()} for k_, x in cs.items()}
    A_ = {"code": "console_Lz", "niveau": "attention", "message": mo.CONSOLE_LZ}
    c("console, L_cr,z : un maintien complet AU BOUT en fait une section tenue (2 m, la plus grande distance entre sections tenues) ; un "
      "maintien complet à 1 m SEUL ne raccourcit rien (4,2 m = 2,1·L, hypothèse prudente), dit UNE fois en une ligne À VÉRIFIER (niveau "
      "« attention », sous la première méthode rendue), et seulement si la barre est comprimée (sans N ou en traction, L_cr,z ne change aucun "
      "résultat) ; une longueur donnée est prise telle quelle, sans avis",
      Lz == {"bout": (2000.0, 2000.0), "milieu": (4200.0, 4200.0), "donnee": (1500.0, 1500.0)}
      and avis == {"bout": {"historique": [], "ec3": []}, "milieu": {"historique": [A_], "ec3": []}, "donnee": {"historique": [], "ec3": []},
                   "sans N": {"historique": [], "ec3": []}, "traction": {"historique": [], "ec3": []},
                   "EC3 seul": {"historique": [A_], "ec3": []}}           # (lot C, C0d : les deux méthodes toujours — le harnais suit)
      and mo.CONSOLE_LZ == "Console à bout libre : L_cr,z = 2,1·L, maintiens intermédiaires non comptés — À VÉRIFIER.", (Lz, avis))
    # (intégration du lot B, point 4) la méthode ELS d'une console à bout libre : le bout libre n'est plus une section tenue
    # (L_d valait la longueur de la console, le bout compté comme un maintien) — L_d = 2,1·L, la règle du flambement, maintiens
    # intermédiaires non comptés ; la formule des classeurs suppose deux sections tenues : « hors domaine », À VÉRIFIER. Un
    # maintien complet AU BOUT en fait une section tenue : L_d = 2 m, dans le domaine
    def els_(r_):
        h_ = r_["methodes"]["historique"]
        v_ = {v["id"]: v for v in h_["verifications"]}
        return (h_["grandeurs"]["deversement"]["Lc"], round(v_["H-DEV"]["taux"], 3), v_["H-DEV"]["statut"], h_["statut"],
                any("console (L_d = 2,1·L" in m_ for m_ in v_["H-DEV"]["messages"]))       # (lot C, C5 : le texte en 120 caractères)
    ce = {k_: els_(cs[k_]) for k_ in ("bout", "milieu")}
    ce["sans maintien"] = els_(mo.verifier(barre(profil="IPE 300", modele="console", travees=[3.0], poids_propre=False,
                                                 cas=[{"nom": "G", "nature": "permanent", "charges": [P_(20.0, 3.0)]}])))
    c("console, méthode ELS : le bout libre n'est plus un maintien — L_d = 2,1·L (IPE 240 de 2 m tenu à 1 m : 4 200 mm, H-DEV 67 %, au lieu "
      "de 1 000 mm et 38 % ; IPE 300 de 3 m, 20 kN au bout : 6 300 mm, H-DEV 185 % au lieu de 113 %), « hors domaine » quand il passe, et dit ; "
      "un maintien complet au bout : L_d = 2 000 mm, H-DEV 45 %, « ok »",
      ce == {"bout": (2000.0, 0.449, RE.OK, RE.OK, False), "milieu": (4200.0, 0.67, RE.HORS_DOMAINE, RE.HORS_DOMAINE, True),
             "sans maintien": (6300.0, 1.85, RE.NOK, RE.NOK, False)}, ce)
    # la longueur de flambement de l'axe faible, les maintiens d'une semelle
    r = mo.verifier(barre(maintiens=[{"x": 2.0, "genre": "complet"}], cas=[{"nom": "G", "nature": "permanent", "N": 100.0, "charges": [q(5.0, 0.0, 6.0)]}]))
    c("un maintien complet à 2 m : l'axe faible flambe sur le plus long tronçon (4 m), l'axe fort sur la portée (6 m)",
      r["methodes"]["ec3"]["grandeurs"]["flambement"]["z"]["Lcr"] == 4000.0 and r["methodes"]["ec3"]["grandeurs"]["flambement"]["y"]["Lcr"] == 6000.0)
    Lc = {g_: mo.verifier(barre(maintiens=[{"x": 3.0, "genre": g_}]))["methodes"]["historique"]["grandeurs"]["deversement"].get("Lc") for g_ in ("haut", "bas")}
    Mcr = {g_: mo.verifier(barre(maintiens=[{"x": 3.0, "genre": g_}]))["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"] for g_ in ("haut", "bas")}
    nu = mo.verifier(barre())["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"]
    c("un maintien d'une seule semelle à mi-portée, moment positif partout : la semelle HAUTE (comprimée) ramène la longueur de déversement "
      "historique à 3 m et relève beaucoup M_cr ; la semelle BASSE (tendue) laisse 6 m et aide peu",
      Lc == {"haut": 3000.0, "bas": 6000.0} and Mcr["haut"] > 1.8 * nu and nu < Mcr["bas"] < 1.3 * nu, (Lc, Mcr, nu))
    r = mo.verifier(barre(profil="IPE 750x134", nuance="S355", travees=[8.0], methodes=["ec3"], maintiens=[{"x": 2.0}, {"x": 4.0}, {"x": 6.0}],
                          cas=[{"nom": "G", "nature": "permanent", "charges": [q(20.0, 0.0, 8.0)]}]))
    c("le voilement par cisaillement d'une âme élancée (IPE 750x134 S355 ; η = 1,00 d'un laminé) n'est plus « non couvert » : depuis le lot 4 il est VÉRIFIÉ, dans le "
      "bloc de l'âme (A-Vb) — la méthode Eurocode 3 ne le porte pas, et la barre est conforme",
      verif(r["methodes"]["ec3"], "E-Vb") is None and verif(r["methodes"]["ec3"], "A-Vb") is None and r["methodes"]["ec3"]["statut"] == RE.OK
      and verif(r["ame"], "A-Vb")["statut"] == RE.OK and r["ame"]["statut"] == RE.OK and r["statut"] == RE.OK,
      (r["methodes"]["ec3"]["statut"], r["ame"]["statut"], r["statut"]))
    r = mo.verifier(barre(profil="CHS 508x6.3", nuance="S355", methodes=["ec3"]))
    c("une vérification non couverte (un tube rond de classe 4 : EN 1993-1-6) traverse l'enveloppe : rien ne dépasse, mais la méthode et la barre "
      "sont rendues « non couvert », jamais « ok »",
      verif(r["methodes"]["ec3"], "E-SECTION")["statut"] == RE.NON_COUVERT and r["methodes"]["ec3"]["statut"] == RE.NON_COUVERT
      and r["methodes"]["ec3"]["taux_max"] < 1.0 and r["statut"] == RE.NON_COUVERT, (r["methodes"]["ec3"]["statut"], r["statut"]))
    # (lot C, C0c et C0d — le harnais suit : les DEUX méthodes sont calculées, la méthode ELS de cette barre ne passe pas ; s_s et c
    # saisis, pour que l'âme ne soit pas « bloquée » par une donnée à saisir et que le « non couvert » d'A-VbM se lise seul)
    r = mo.verifier(barre(profil="IPE 750x134", nuance="S355", travees=[4.0], methodes=["ec3"], maintiens=[{"x": 1.0}, {"x": 2.0}, {"x": 3.0}],
                          appuis={"mode": "poses", "ss": 100.0, "c": 50.0},
                          cas=[{"nom": "G", "nature": "permanent", "N": 50.0, "charges": [dict(P_(900.0, 1.0), ss=100.0), dict(P_(900.0, 3.0), ss=100.0)]}]))
    c("… de même dans le bloc de l'âme : l'interaction flexion – cisaillement d'une âme élancée sous un effort normal (A-VbM) n'est pas "
      "couverte — l'Eurocode 3 passe, l'âme est « non couvert », la barre prend le plus sévère des deux méthodes et de l'âme",
      r["methodes"]["ec3"]["statut"] == RE.OK and verif(r["ame"], "A-VbM")["statut"] == RE.NON_COUVERT and verif(r["ame"], "A-Vb")["statut"] == RE.OK
      and r["ame"]["statut"] == RE.NON_COUVERT and r["statut"] == RE.pire_statut([r["methodes"]["historique"]["statut"], RE.OK, RE.NON_COUVERT]),
      (r["methodes"]["ec3"]["statut"], r["ame"]["statut"], r["statut"]))
    r = mo.verifier(barre(profil="HD 400x818.0", nuance="S355"))
    c("une méthode qui REFUSE la barre (HD 400x818 : semelle de 97 mm, au-delà des 80 mm du module) est rendue « non couvert » avec son motif — "
      "l'Eurocode 3 ; la méthode ELS, elle, se calcule avec la f_y nominale et rend « hors domaine » (lot B, brief v12 § 19.1 point 5) ; la barre "
      "reste « non couvert »",
      r["methodes"]["ec3"]["statut"] == RE.NON_COUVERT and "80 mm" in r["methodes"]["ec3"]["alertes"][0]["message"]
      and r["methodes"]["historique"]["statut"] == RE.HORS_DOMAINE and r["methodes"]["historique"]["taux_max"] is not None
      and r["statut"] == RE.NON_COUVERT, (r["methodes"]["ec3"]["statut"], r["methodes"]["historique"]["statut"]))
    # ---- (lot A) la console sous N + M : « non couvert » (brief § 7.8, DÉCISION BUREAU n° 9 ; test 30 du § 11.5)
    cons = barre(profil="IPE 300", modele="console", travees=[2.0], maintiens=[],
                 cas=[{"nom": "G", "nature": "permanent", "N": 100.0, "charges": [P_(10.0, 2.0)]}])
    r = mo.verifier(cons)
    e = r["methodes"]["ec3"]
    r0 = mo.verifier(dict(cons, cas=[{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [P_(10.0, 2.0)]}]))
    c("console IPE 300 de 2 m sous N + M (100 kN, 10 kN en bout) : la flexion composée avec instabilité est « non couvert » — aucun C_m ne vaut "
      "pour une console ; N seul (E-Nb-y, E-Nb-z) et M seul (E-Mb) restent vérifiés, la méthode et la barre sont « non couvert » et le disent ; "
      "sans effort normal, rien n'est non couvert",
      verif(e, "E-661")["statut"] == RE.NON_COUVERT and verif(e, "E-661")["taux"] is None and verif(e, "E-662") is None
      and verif(e, "E-Nb-y")["statut"] == RE.OK and verif(e, "E-Mb")["statut"] == RE.OK and e["statut"] == RE.NON_COUVERT
      and r["statut"] == RE.NON_COUVERT and any(x["code"] == "console_NM" for x in e["alertes"]) and "annexe_A" not in e["grandeurs"]
      and r0["methodes"]["ec3"]["statut"] == RE.OK and verif(r0["methodes"]["ec3"], "E-661") is None, (e["statut"], r["statut"]))
    # ---- (lot B) la méthode ELS : f_y NOMINALE quelle que soit l'épaisseur (brief v12 § 13.2 point 5, test 37) ; le domaine sur la NUANCE
    hp = dict(barre(), profil="HEB 300", mode="efforts", methodes=["historique", "ec3"], Lc=5.0,
              flambement={"y": {"L": 5.0, "u": 1.0}, "z": {"L": 5.0, "u": 1.0}},
              efforts={"service": {"N": 1000.0, "My": 50.0, "Mz": 0.0, "Vz": 0.0, "Vy": 0.0}, "elu": {"N": 1400.0, "My": 70.0, "Mz": 0.0, "Vz": 0.0, "Vy": 0.0}})
    r = mo.verifier(hp)
    h = r["methodes"]["historique"]
    c("HEB 300 S235 (t_f = 19 mm) : la méthode ELS prend f_y = 235, la NOMINALE (l'Eurocode 3 garde 225, tableau 3.3 ANB) — lot B, brief v12 "
      "§ 6.1 et test 37 ; la nuance reste dans le domaine de la doc ; la source est imprimée « f_y nominale, comme les classeurs du bureau »",
      h["grandeurs"]["fy"] == 235.0 and r["methodes"]["ec3"]["grandeurs"]["fy"] == 225.0 and h["statut"] == RE.OK
      and not any(x["code"] == "nuance" for x in h["alertes"]) and "f_y nominale, comme les classeurs du bureau" in h["hypotheses"][1],
      (h["grandeurs"]["fy"], h["statut"]))
    # (reprise du lot B, le harnais suit : s_s et c saisis — sans eux, l'âme « non couvert » passerait devant « hors domaine »)
    r = mo.verifier(dict(barre(), nuance="S460", maintiens=[{"x": 3.0, "genre": "complet"}], appuis={"mode": "poses", "ss": 100.0, "c": 0.0}))
    h = r["methodes"]["historique"]
    c("S460 (hors AE235 à AE355) : la méthode historique est « hors domaine » — le calcul est rendu (taux), aucune vérification n'est « ok », "
      "chaque combinaison le dit, et la barre n'est jamais « ok » (le plus défavorable : nok, non couvert, hors domaine, ok)",
      h["statut"] == RE.HORS_DOMAINE and h["taux_max"] is not None and all(v["statut"] != RE.OK for v in h["verifications"])
      and all(cb["statut"] == RE.HORS_DOMAINE for cb in h["combinaisons"]) and r["statut"] == RE.HORS_DOMAINE
      and r["methodes"]["ec3"]["statut"] == RE.OK, (h["statut"], r["statut"]))
    r = mo.verifier(barre(cas=[{"nom": "G", "nature": "permanent", "N": 150.0, "charges": [q(1.0, 0.0, 6.0)]},
                               {"nom": "Q", "nature": "exploitation_A", "N": 120.0, "charges": []}]))
    x661 = verif(r["methodes"]["ec3"], "E-661")
    c("un REFUS sans taux passe devant tout taux : N_Ed dépasse la charge critique dans la combinaison complète (382 kN > N_cr,z = 348 kN) alors "
      "qu'un taux existe sous G seul — l'enveloppe garde le refus, et sa combinaison",
      x661["statut"] == RE.NOK and x661["taux"] is None and x661["combinaison"].endswith("1,5·Q") and r["methodes"]["ec3"]["statut"] == RE.NOK, x661)
    kc = [mo.verifier(barre(poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 6.0)]}], **k))["methodes"]["ec3"]
          ["grandeurs"]["deversement"]["kc"] for k in ({"maintiens": [{"x": 3.0}]}, {"maintiens": [{"x": 3.0, "genre": "bas"}]})]
    kcc = mo.verifier(barre(**CONTINUE))["methodes"]["ec3"]["grandeurs"]["deversement"]["kc"]
    c("k_c n'est lu dans le tableau 6.6 que si le tronçon EST la portée d'une poutre sur deux appuis, sans maintien intérieur : sinon k_c = 1",
      kc == [1.0, 1.0] and kcc == 1.0, (kc, kcc))
    r = mo.verifier({"profil": "IPE 300", "nuance": "S235", "cas": [{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 6.0)]}]})
    rh = mo.verifier(barre(poids_propre=True, niveau="haut", cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 6.0)]}]))
    hh = r["methodes"]["historique"]["grandeurs"]
    c("une barre donnée sans précision : poids propre compté, charges sur la semelle haute, s = 1,5, déversement de la méthode ELS actif — la méthode "
      "des classeurs, C_d = 1 (lot B, brief v12 § 6.4) —, les deux méthodes",
      r["statique"]["cas"][0]["nom"] == st.POIDS_PROPRE and r["barre"]["niveau"] == "haut" and hh["deversement"]["cas"] == "classeurs"
      and r["barre"]["historique"]["Cd"] == 1.0 and r["barre"]["historique"]["variante"] == "classeurs"
      and proche(r["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"], rh["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"])
      and proche(hh["sigma_adm"], 235.0 / 1.5) and hh["deversement"]["phi"] < 1.0 and list(r["methodes"]) == ["historique", "ec3"], hh["sigma_adm"])

    # ---- 5. efforts imposés
    be = barre(profil="HEB 200", mode="efforts", efforts={"service": {"N": 432.72, "My": 10.0, "Vz": 5.0}, "elu": {"N": 600.0, "My": 20.0, "Mz": 4.0}},
               flambement={"y": {"L": 7.2}, "z": {"L": 7.2, "u": 0.9}}, diagramme={"y": {"forme": "reparti"}})
    r = mo.verifier(be)
    sh = SE.du_catalogue("HEB 200")
    axes = {"y": {"L": 7200.0, "u": 1.0}, "z": {"L": 7200.0, "u": 0.9}}
    hd = HI.verifier({"section": sh, "fy": 235.0, "s": 1.5, "P": 432.72e3, "My": 10e6, "Vz": 5e3, "axes": axes})
    ed = EC.verifier({"section": sh, "nuance": "S235", "NEd": 600e3, "MyEd": 20e6, "MzEd": 4e6, "axes": axes,
                      "flexion": {"y": {"diagramme": "reparti"}}, "deversement": {"niveau": "haut"}, "parametres": SOLVEUR_ELASTIQUE,
                      # (second audit, 24/12/2026, le harnais suit : L_c vide, la torsion prend L_z sans u_z)
                      "torsion": {"L": 7200.0, "u": 1.0}})
    c("efforts imposés (le mode des classeurs) : les efforts de SERVICE vont à la méthode historique, ceux de CALCUL à l'Eurocode 3 ; chacune "
      "= son appel direct ; pas de statique",
      r["statique"] is None and [(x["id"], x["taux"]) for x in r["methodes"]["historique"]["verifications"]] == [(x["id"], x["taux"]) for x in hd["verifications"]]
      and [(x["id"], x["taux"]) for x in r["methodes"]["ec3"]["verifications"]] == [(x["id"], x["taux"]) for x in ed["verifications"]])
    r = mo.verifier(barre(profil="HEB 200", mode="efforts", efforts={"service": {"N": 432.72}}, flambement={"y": {"L": 7.2}, "z": {"L": 7.2}}))
    c("le classeur HEB 200 du bureau (432,72 kN, 7,20 m) : méthode historique 112 % (non conforme), Eurocode 3 sans effort de calcul : rien à vérifier",
      round(r["methodes"]["historique"]["taux_max"], 2) == 1.12 and r["methodes"]["historique"]["gouvernant"] == "H-N-z"
      and r["methodes"]["ec3"]["verifications"] == [] and r["statut"] == RE.NOK)
    r1, r2 = (mo.verifier(barre(profil="HEB 200", mode="efforts", efforts={"service": {"N": 100.0, "My": 30.0}}, flambement={"y": {"L": 5.0}, "z": {"L": 5.0}},
                                diagramme={"y": {"forme": "reparti"}}, historique={"C": c_}, methodes=["historique"])) for c_ in ("unite", "norme"))
    c("coefficient C de la méthode historique : 1 par défaut (les classeurs) ; « norme » : 0,85 sous une charge appliquée sur la barre",
      r1["methodes"]["historique"]["grandeurs"]["C_y"] == 1.0 and r2["methodes"]["historique"]["grandeurs"]["C_y"] == 0.85)
    # ---- (lot C, C0d) les DEUX méthodes sont toujours calculées (brief § 0, § 9) : « methodes » d'une ancienne barre ne décide plus du
    # calcul ; le statut de la barre est le plus sévère des deux et de l'âme ; la flèche de service est toujours rendue
    rc1 = mo.verifier(barre(methodes=["ec3"], **R2))
    c("(lot C) efforts imposés et barre chargée, « methodes » = une seule : les deux méthodes sont calculées quand même (et comparées) ; le "
      "statut est le plus sévère des deux et de l'âme ; la flèche de service est rendue (elle manquait en « Eurocode 3 seul »)",
      list(r1["methodes"]) == ["historique", "ec3"] and r1["comparaison"] != [] and list(rc1["methodes"]) == ["historique", "ec3"]
      and rc1["statut"] == RE.pire_statut([x["statut"] for x in rc1["methodes"].values()] + [rc1["ame"]["statut"]])
      and (rc1["statique"].get("fleche") or {}).get("valeur"), (list(r1["methodes"]), list(rc1["methodes"]), rc1["statut"]))
    refus = [k for k, d in (("mode inconnu", {"mode": "x"}), ("nuance inconnue", {"nuance": "S999"}), ("profilé inconnu", {"profil": "IPE 999"}),
                            ("méthode inconnue", {"methodes": ["aci"]}), ("aucune méthode", {"methodes": []}), ("s hors de [1 ; 3]", {"historique": {"s": 0.5}}),
                            ("portée nulle", {"travees": [0.0]}), ("continue à une travée", {"modele": "continue"}), ("cas sans nature", {"cas": [{"nom": "G"}]}),
                            ("deux cas de même nom", {"cas": [dict(G, charges=[]), dict(G, charges=[])]}),
                            ("charge hors de la poutre", {"cas": [dict(G, charges=[P_(5.0, 9.0)])]}), ("maintien hors de la barre", {"maintiens": [{"x": 9.0}]}),
                            ("genre de maintien inconnu", {"maintiens": [{"x": 1.0, "genre": "x"}]}), ("niveau inconnu", {"niveau": "milieu"}),
                            ("efforts imposés sans longueur", {"mode": "efforts"}), ("effort texte", {"mode": "efforts", "efforts": {"elu": {"N": "12"}},
                                                                                                   "flambement": {"y": {"L": 3.0}, "z": {"L": 3.0}}}))
             if not _refuse(lambda d=d: mo.verifier(barre(**d)))]
    c("domaine : mode, nuance, profilé, méthode, coefficient s, portée, modèle, cas, charges, maintiens, niveau, longueurs, efforts — refusés avec un message",
      not refus, refus)
    # ---- (lot C, C0e) LE CONTRAT DES ENTRÉES du lot C : chaque clé a son défaut (relu par entree.normaliser) et son refus, en une
    # ligne ; aucune ne change encore un calcul (les blocs qui les emploient le diront)
    en = M["entree"]
    b0 = en.normaliser({"nom": "B"})                     # (les défauts de CE module : une barre vide, complétée par lui)
    c0 = b0["cas"][0]
    defauts = {"prs": b0["prs"], "norme_produit": b0["norme_produit"], "ouvrage": b0["ouvrage"], "combinaisons": b0["combinaisons"],
               "position": b0["position"], "angle": b0["angle"], "points": b0["points"], "debords": b0["debords"],
               "poids_propre_efforts": en.normaliser(barre(mode="efforts", flambement={"y": {"L": 3.0}, "z": {"L": 3.0}}))["poids_propre_efforts"],
               "cas": {k: c0[k] for k in ("courte_duree", "psi0", "N_troncons")}, "charge": c0["charges"][0].get("niveau", "absent"),
               "P": en.normaliser(barre(cas=[dict(G, charges=[P_(5.0, 3.0)])]))["cas"][0]["charges"][0].get("introduction"),
               "maintien": en.normaliser(barre(maintiens=[{"x": 3.0}]))["maintiens"][0].get("neglige"), "detail": b0["appuis"].get("detail", "absent"),
               "courbe": b0["flambement"]["z"].get("courbe", "absent"), "tolerance": b0["historique"]["tolerance"], "MAINTIENS_MAX": en.MAINTIENS_MAX}
    # (second audit, 24/12/2026, le harnais suit : « Q d'un bloc », éteinte — une charge d'exploitation se place travée par travée)
    attendus = {"prs": None, "norme_produit": None, "ouvrage": "batiment",
                "combinaisons": {"expression": "6.10", "geotechnique": False, "regle_courte_duree": True, "exploitation_bloc": False},
                "position": "horizontale", "angle": None, "points": [], "debords": [0.0, 0.0], "poids_propre_efforts": {"N": False, "M": False},
                "cas": {"courte_duree": False, "psi0": None, "N_troncons": None}, "charge": None, "P": "auto", "maintien": False, "detail": None,
                "courbe": None, "tolerance": False, "MAINTIENS_MAX": 24}
    c("(lot C, C0e) le contrat des entrées : chaque clé du lot C a son défaut, relu par entree.normaliser — prs None, norme produit None "
      "(EN 10025-2), ouvrage « batiment », combinaisons (6.10) sans géotechnique, règle de courte durée, exploitation travée par travée, position horizontale, aucun point, "
      "débords nuls, poids propre des efforts imposés éteint, cas (courte durée non, ψ₀ et N par tronçon vides), niveau d'une charge et "
      "introduction d'une ponctuelle (« auto »), maintien non négligé, appuis un par un vides, courbe de la norme ; la tolérance de 5 % retirée ; "
      "24 maintiens au plus", defauts == attendus, {k: v for k, v in defauts.items() if attendus.get(k) != v})
    Gp = dict(G, charges=[P_(5.0, 3.0)])
    mauvais = [("norme produit", {"norme_produit": "Q"}), ("ouvrage", {"ouvrage": "pont"}), ("expression", {"combinaisons": {"expression": "6.11"}}),
               ("géotechnique texte", {"combinaisons": {"geotechnique": "non"}}), ("clé de combinaisons inconnue", {"combinaisons": {"xi": 0.85}}),
               ("règle de courte durée texte", {"combinaisons": {"regle_courte_duree": 1}}), ("position", {"position": "oblique"}),
               ("angle hors de 0 à 90°", {"angle": 120.0}), ("point hors de la barre", {"points": [7.0]}), ("trop de points", {"points": [1.0] * 13}),
               ("débords : une seule valeur", {"debords": [0.5]}), ("débord négatif", {"debords": [-0.5, 0.0]}),
               ("débord d'une console", {"modele": "console", "travees": [3.0], "maintiens": [], "debords": [0.0, 1.0], "cas": [dict(G, charges=[])]}),
               ("courte durée texte", {"cas": [dict(G, courte_duree="oui")]}), ("ψ₀ hors de 0 à 1", {"cas": [dict(G, psi0=1.5)]}),
               ("N par tronçon décroissant", {"cas": [dict(G, N_troncons=[{"x2": 4.0, "N": 10.0}, {"x2": 2.0, "N": 5.0}])]}),
               ("N par tronçon qui n'atteint pas le bout", {"cas": [dict(G, N_troncons=[{"x2": 4.0, "N": 10.0}])]}),
               ("niveau d'une charge", {"cas": [dict(G, charges=[dict(q(5.0, 0.0, 6.0), niveau="milieu")])]}),
               ("introduction d'une ponctuelle", {"cas": [dict(Gp, charges=[dict(P_(5.0, 3.0), introduction="d")])]}),
               ("maintien négligé texte", {"maintiens": [{"x": 3.0, "neglige": "non"}]}),
               ("appuis un par un : trop d'appuis", {"appuis": {"mode": "poses", "ss": None, "c": None, "detail": [None, None, None]}}),
               ("torsion d'un appui", {"appuis": {"mode": "poses", "ss": None, "c": None, "detail": [{"torsion": "libre"}]}}),
               ("s_s d'un appui négative", {"appuis": {"mode": "poses", "ss": None, "c": None, "detail": [{"ss": -5.0}]}}),
               ("courbe imposée inconnue", {"flambement": {"z": {"L": None, "u": 1.0, "courbe": "e"}}}),
               ("poids propre des efforts texte", {"mode": "efforts", "flambement": {"y": {"L": 3.0}, "z": {"L": 3.0}}, "poids_propre_efforts": {"N": "oui"}}),
               ("trop de maintiens", {"maintiens": [{"x": 0.2 * (i + 1)} for i in range(25)]})]
    messages, passent = {}, []
    for k, d in mauvais:
        try:
            en.normaliser(barre(**d))
            passent.append(k)
        except RE.Refus as e:
            messages[k] = str(e)
    longs = [m for m in messages.values() if "\n" in m or len(m) > 120]
    c("(lot C, C0e) … et son refus : chaque valeur hors de son domaine est REFUSÉE, avec un message d'une ligne (120 caractères au plus)",
      not passent and not longs, (passent, longs))
    # (intégration du lot C, le harnais suit : les charges sont lues avec les débords, et rdm/poutres refuse aussi le débord d'une console —
    #  le refus d'entree, en ses mots, est exigé pour que sa mutation rougisse encore)
    c("(lot C, C0e) le débord d'une console : refusé par entree, en une ligne qui dit où un débord est admis",
      messages.get("débord d'une console") == "débords : seulement pour une barre sur deux appuis ou continue", messages.get("débord d'une console"))
    # (intégration du lot C, le harnais suit : la barre à débord gauche de 0,5 m va jusqu'à 6,5 m — son dernier tronçon de N aussi)
    bon = en.normaliser(barre(combinaisons={"expression": "6.10ab"}, position="inclinee", angle=30, points=[2.0, 1.0], debords=[0.5, 0.0],
                              norme_produit="M", ouvrage="autre", maintiens=[{"x": 3.0, "neglige": True}],
                              cas=[dict(G, courte_duree=True, psi0=0.3, N_troncons=[{"x2": 2.0, "N": 10.0}, {"x2": 6.5, "N": 0.0}],
                                        charges=[dict(q(5.0, 0.0, 6.0), niveau="bas"), dict(P_(5.0, 3.0), introduction="c")])],
                              appuis={"mode": "poses", "ss": 100.0, "c": None, "detail": [{"ss": 120.0, "torsion": "encastre"}, {"c": 10.0}]}))
    c("(lot C, C0e) … et une valeur admise est GARDÉE telle quelle par entree.normaliser (les points vérifiés triés, la torsion d'un appui "
      "« fourche » à défaut)",
      bon["combinaisons"]["expression"] == "6.10ab" and bon["position"] == "inclinee" and bon["angle"] == 30.0 and bon["points"] == [1.0, 2.0]
      and bon["debords"] == [0.5, 0.0] and bon["norme_produit"] == "M" and bon["ouvrage"] == "autre" and bon["maintiens"][0]["neglige"] is True
      and bon["cas"][0]["courte_duree"] is True and bon["cas"][0]["psi0"] == 0.3 and bon["cas"][0]["N_troncons"][-1] == {"x2": 6.5, "N": 0.0}
      and bon["cas"][0]["charges"][0]["niveau"] == "bas" and bon["cas"][0]["charges"][1]["introduction"] == "c"
      and bon["appuis"]["detail"] == [{"ss": 120.0, "torsion": "encastre"}, {"c": 10.0, "torsion": "fourche"}], bon["appuis"])
    tol = en.normaliser(barre(historique={"tolerance": True}))["historique"]
    c("(lot C, C0e) la tolérance de 5 % est RETIRÉE (brief § 13.2, point 5) : toujours False pour le calcul ; une ancienne barre où elle était "
      "cochée le garde dans « tolerance_retiree » (la note le dira, C5)", tol["tolerance"] is False and tol["tolerance_retiree"] is True
      and en.normaliser(barre())["historique"]["tolerance_retiree"] is False, tol)
    # ---- (intégration du lot B, point 28 e) une abscisse tapée au BOUT d'une barre dont la longueur est une somme de portées inexacte en
    # binaire (2,8 + 3,4 = 6,199999999999999) : la fin d'une charge et un maintien à « 6,2 » étaient refusés « hors de la barre » — ils sont
    # ramenés au bout, à la tolérance d'un appui (rdm/poutres.TOL_APPUI) ; au-delà, toujours refusés
    def bout_(x_, xm_):
        return mo.verifier(barre(modele="continue", travees=[2.8, 3.4], maintiens=[{"x": xm_, "genre": "complet"}],
                                 cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, x_), P_(3.0, x_)]}]))
    try:
        rb_ = bout_(6.2, 6.2)
        lu_ = (rb_["barre"]["maintiens"][0]["x"], rb_["barre"]["cas"][0]["charges"][0]["b"], rb_["barre"]["cas"][0]["charges"][1]["a"], rb_["statut"])
    except RE.Refus as e_:
        lu_ = ("refus", str(e_))
    Lt_ = 2.8 + 3.4
    c("2,8 + 3,4 m (6,199999999999999 en binaire) : une charge répartie jusqu'à « 6,2 », une ponctuelle et un maintien complet à « 6,2 » sont "
      "acceptés et ramenés au bout de la barre ; 6,2 + 10⁻⁶ reste refusé (hors de la barre)",
      lu_ == (Lt_, Lt_, Lt_, RE.OK) and _refuse(lambda: bout_(6.2 + 1e-6, 6.0)) and _refuse(lambda: bout_(6.0, 6.2 + 1e-6)), lu_)
    # (lot C, C0f) le garde-fou des identifiants de la comparaison est dans tests/test_barre_comparaison.py (comparaison.py)
    return C


def _refuse(f):
    try:
        f()
    except RE.Refus as e:
        return bool(str(e))
    return False


def charger(mutation=None):
    """Les quatre modules, chargés depuis leur TEXTE (une mutation appliquée à l'un d'eux) et liés entre eux."""
    mods = {}
    for k in FICHIERS:
        src = open(CHEMINS[k], encoding="utf-8").read()
        if mutation and mutation[0] == k:
            if src.count(mutation[1]) != 1:
                return None
            src = src.replace(mutation[1], mutation[2])
        spec = importlib.util.spec_from_file_location(f"acier.barre.{k}_mute", CHEMINS[k])
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "acier.barre"
        exec(compile(src, CHEMINS[k], "exec"), mod.__dict__)
        mods[k] = mod
    mods["entree"].CO, mods["entree"].ST = mods["combinaisons"], mods["statique"]
    if mutation and mutation[0] == "poutres":                     # le formulaire de poutres (rdm/poutres.py), lu par la statique et l'entrée
        src = open(POUTRES, encoding="utf-8").read()
        if src.count(mutation[1]) != 1:
            return None
        po = importlib.util.module_from_spec(importlib.util.spec_from_file_location("rdm.poutres_mute", POUTRES))
        exec(compile(src.replace(mutation[1], mutation[2]), POUTRES, "exec"), po.__dict__)
        mods["statique"].PO = mods["entree"].PO = po
        # (lot DH) le moteur aussi : le chercheur d'extrêmes et le facteur du bout libre (K6.0, importé par le moteur) vivent dans
        # rdm/poutres.py — sans ce lien, une mutation qui y est posée n'atteint pas le moteur (« AUCUN contrôle ne rougit »)
        mods["moteur"].PO, mods["moteur"].FACTEUR_BOUT_LIBRE = po, po.FACTEUR_BOUT_LIBRE
    m = mods["moteur"]
    m.CO, m.ST, m.EN, m.Enveloppe = mods["combinaisons"], mods["statique"], mods["entree"], mods["enveloppe"].Enveloppe
    if mutation and mutation[0] == "ec3_flambement":              # un PRODUCTEUR d'identifiant (intégration du lot B, point 18)
        src = open(FLAMBEMENT, encoding="utf-8").read()
        if src.count(mutation[1]) != 1:
            return None
        fl = importlib.util.module_from_spec(importlib.util.spec_from_file_location("acier.barre.ec3_flambement_mute", FLAMBEMENT))
        fl.__package__ = "acier.barre"
        exec(compile(src.replace(mutation[1], mutation[2]), FLAMBEMENT, "exec"), fl.__dict__)
        chemin_ec3 = os.path.join(RACINE, "acier", "barre", "ec3.py")
        e = importlib.util.module_from_spec(importlib.util.spec_from_file_location("acier.barre.ec3_mute", chemin_ec3))
        e.__package__ = "acier.barre"
        exec(compile(open(chemin_ec3, encoding="utf-8").read(), chemin_ec3, "exec"), e.__dict__)
        e.FL, m.EC = fl, e
    return mods


MUTATIONS = [
    # (lot C, C0d) le moteur ne calcule que la méthode « cochée » (le défaut d'avant : la note décidait du calcul)
    # (second audit, 24/12/2026 : réancrées, le harnais suit — l'hypothèse « d'un bloc », les morceaux d'une charge)
    ("moteur", "lot C — le moteur ne calcule que la méthode imprimée (barre chargée)", "            methodes[nom] = calcul()\n            if d_un_bloc:",
     "            if nom not in b[\"methodes\"]:\n                continue\n            methodes[nom] = calcul()\n            if d_un_bloc:"),
    ("moteur", "lot C — le moteur ne calcule que la méthode imprimée (efforts imposés)", "            methodes[nom] = calcul()\n            if avec_pp:",
     "            if nom not in b[\"methodes\"]:\n                continue\n            methodes[nom] = calcul()\n            if avec_pp:"),
    # lot C, C2 : « γ_Q sans ψ₀ », « ψ₁ au lieu de ψ₀ », « deux cas de même nature : un seul en tête » et « G favorable
    # (1,00) oublié » sont rejouées par tests/test_barre_combinaisons.py, sur le texte neuf de combinaisons.py
    ("combinaisons", "lot C — plus aucune limite des natures d'actions variables", "    if n > VARIABLES_MAX:", "    if False:"),
    ("combinaisons", "un seul arrangement : tous les cas variables présents", "    for k in range(len(groupes) + 1):", "    for k in (len(groupes),):"),
    ("combinaisons", "méthode historique pondérée (1,35)", "            f[i] = 1.0\n", "            f[i] = 1.35\n"),
    ("statique", "lot A — poids volumique de la masse × 9,81 (77,0 kN/m³)", "POIDS_VOLUMIQUE = 78.6 ", "POIDS_VOLUMIQUE = 77.0 "),
    ("statique", "lot A — poids propre en kg/m pris pour des kN/m (sans 10⁻⁶)", '    return POIDS_VOLUMIQUE * s["A"] * 1e-6', '    return POIDS_VOLUMIQUE * s["A"] * 1e-5'),
    ("statique", "poids propre oublié", '    if barre.get("poids_propre", True):', "    if False:"),
    ("statique", "effort normal non pondéré", "        self.N_cas = [(f, n) for f, n in zip(facteurs, N_cas) if f]", "        self.N_cas = [(1.0, n) for f, n in zip(facteurs, N_cas) if f]"),
    ("statique", "efforts des cas additionnés sans leurs facteurs", "                o[k] += f * e[k]\n", "                o[k] += e[k]\n"),
    ("statique", "mémoire d'un cas : la lecture d'une autre section rendue", "        e = self.lus.get(x)\n", "        e = self.lus.get(0.0)\n"),
    ("statique", "mémoire d'une combinaison : la lecture d'une autre section rendue", "        o = self.lus.get(x)\n", "        o = self.lus.get(0.0)\n"),
    ("statique", "mémoire d'un cas retirée (chaque combinaison recalcule)", "            e = self.lus[x] = self.sol.evaluer(x)\n", "            e = self.sol.evaluer(x)\n"),
    ("statique", "moment lu seul : à gauche d'un saut", "            m = self.moments[x] = t.M(xl, droite)\n",
     "            m = self.moments[x] = t.M(xl, False)\n"),
    ("poutres", "intégration, point 28 e — une abscisse au bout refusée (2,8 + 3,4 ≠ 6,2)", "    return L if L < x <= L + tol else x\n",
     "    return x\n"),
    ("entree", "intégration, point 28 e — un maintien au bout refusé (2,8 + 3,4 ≠ 6,2)",
     '        x = PO.ramener(_nombre((m or {}).get("x"), "abscisse d\'un maintien"), Lt)', '        x = _nombre((m or {}).get("x"), "abscisse d\'un maintien")'),
    ("poutres", "lot B — un appui comparé sans tolérance (5,55 ≠ 5,550000000000001 : un côté de l'appui perdu)",
     "if x < fin - tol or (abs(x - fin) <= tol and", "if x < fin or (x == fin and"),
    ("statique", "lot B — le moment lu seul cherche sa travée lui-même, sans la tolérance d'appui (une seconde vérité)",
     "            t, xl = sol._travee(xc, droite)",
     "            t = next((t for t in sol.travees if xc < t.x0 + t.L or (xc == t.x0 + t.L and (not droite or t is sol.travees[-1]))),"
     " sol.travees[-1])\n            xl = min(t.L, max(0.0, xc - t.x0))"),
    ("statique", "moment lu seul : la mémoire rend une autre section", "        m = self.moments.get(x)\n", "        m = self.moments.get(0.0)\n"),
    ("statique", "moment d'une combinaison non pondéré", "        return sum(f * s.moment(x) for f, s in self.paires)", "        return sum(s.moment(x) for f, s in self.paires)"),
    # (lot DH, K7.1 : les racines de V et du moment viennent du chercheur d'extrêmes de rdm/poutres.py — les deux mutations y sont
    # réancrées : sans les zéros de la densité de charge, V n'est plus monotone entre deux points et deux racines s'y perdent)
    ("poutres", "racines de l'effort tranchant : la seconde oubliée (les sommets de V non cherchés)",
     "                self._racines(lambda t, s, d: t.p(s, d), SOMMET_V, affine=True)", "                pass"),
    ("statique", "extremum du moment non cherché", "    out |= set(R.points(PO.SOMMET_V, PO.RACINE_V))\n", "    out |= set(R.points(PO.SOMMET_V))\n"),
    ("statique", "bout libre d'une console pris en fourche", "    if console and round(L, 9) not in tenus:\n        tenus[round(L, 9)] = MC.LIBRE\n",
     "    if console and round(L, 9) not in tenus:\n        tenus[round(L, 9)] = MC.FOURCHE\n"),
    ("statique", "racine d'une console en fourche", "tenus = {0.0: MC.ENCASTRE} if console else", "tenus = {0.0: MC.FOURCHE} if console else"),
    ("statique", "maintien d'une semelle compté comme complet", '        if genre == "complet":\n            tenus.setdefault', "        if True:\n            tenus.setdefault"),
    ("statique", "semelles haute et basse échangées", 'cote if genre == "haut" else -cote', '-cote if genre == "haut" else cote'),
    ("statique", "charges ponctuelles du tronçon non pondérées", "pon.append(((ch[\"a\"] - a) * 1e3, f * ch[\"v\"] * 1e3, cote(ch)))", "pon.append(((ch[\"a\"] - a) * 1e3, ch[\"v\"] * 1e3, cote(ch)))"),
    ("statique", "charges hors du tronçon gardées", '                if a - 1e-9 <= ch["a"] <= b + 1e-9:\n', "                if True:\n"),
    ("statique", "charge triangulaire prise uniforme", "                    q1, q2 = q(u), q(v)\n", "                    q1 = q2 = ch[\"v\"]\n"),
    ("statique", "appui intermédiaire d'une poutre continue non tenu", "{x: torsion_appui(barre, i) for i, x in enumerate(appuis_x(barre))}",
     "{x: torsion_appui(barre, i) for i, x in enumerate(appuis_x(barre)) if i in (0, len(barre[\"travees\"]))}"),
    # (lot C, C1 : les sections de l'Eurocode 3 lisent (M, V, N) des deux côtés — cotes_n ; le harnais suit)
    ("statique", "un seul côté de la section vérifié", "    return [d] if all(abs(a - b) < eps for a, b in zip(g, d)) else [g, d]", "    return [d]"),
    ("moteur", "k_c du tableau appliqué à tout tronçon", '    if b["modele"] not in DV.MODELES_KC or tr["maintiens"] or tr["x2"] - tr["x1"] < L - EPS or any(b.get("debords") or ()):\n        return None',
     "    if False:\n        return None"),
    ("statique", "niveau d'application des charges ignoré", "    return cote_gravite(s) if niv == GRAVITE else SE.cote(s, niv)", "    return 0.0"),
    # (intégration du lot B, point 4, le harnais suit : 2·L → U_CONSOLE·L = 2,1·L)
    ("moteur", "console : flambement sur une fois sa longueur", 'L, origine = round(U_CONSOLE * L, 9), "console"        # une console', 'L, origine = round(1.0 * L, 9), "console"        # une console'),
    # (contre-vérification du lot C, le harnais suit : _libres écrit aussi 2,1 × la console — l'ancre nomme celle de L_cr,z)
    ("moteur", "lot B — console à bout libre : axe faible sur une fois sa longueur", 'L, origine = round(U_CONSOLE * sum(b["travees"]), 9), "console"',
     'L, origine = round(1.0 * sum(b["travees"]), 9), "console"'),
    ("moteur", "intégration, point 4 — console : 2 au lieu de 2,1 (la valeur théorique, pas la recommandée)", "U_CONSOLE = 2.1\n", "U_CONSOLE = 2.0\n"),
    ("moteur", "intégration, point 4 — ELS : le bout libre d'une console compté comme un maintien", "    if impose is not None:\n",
     "    if False:\n"),
    # (lot DH, K7.3 : l'indice du tronçon est lu une fois par côté de section — la mutation y est réancrée, le harnais suit)
    ("moteur", "intégration, point 4 — ELS : la console à bout libre dite dans le domaine", "i in libres, niveau_els", "False, niveau_els"),
    ("moteur", "lot B — console : l'axe faible jamais doublé (le défaut d'avant)", "                if _bout_libre(b, trs):\n                    L, origine",
     "                if False:\n                    L, origine"),
    ("moteur", "lot B — console : les maintiens intermédiaires raccourcissent L_cr,z", 'bool(trs) and trs[-1]["appuis"][1] == MC.LIBRE',
     'len(trs) == 1 and trs[-1]["appuis"][1] == MC.LIBRE'),
    ("moteur", "lot B — console : un maintien complet au bout ignoré (2·L partout)", 'return b["modele"] == "console" and bool(trs) and trs[-1]["appuis"][1] == MC.LIBRE',
     'return b["modele"] == "console" and bool(trs) and True'),
    ("moteur", "lot B — console : l'avis À VÉRIFIER de L_cr,z tu", 'methodes[nom]["alertes"] += avis\n                avis = []',
     'pass\n                avis = []'),
    ("moteur", "lot B — console : l'avis donné sans compression", "            if comprimee[nom]:\n", "            if True:\n"),
    ("moteur", "lot B — console : un effort de traction pris pour une compression", 'comprimee["ec3"] = any(C.N > EPS for C in combs)',
     'comprimee["ec3"] = any(abs(C.N) > EPS for C in combs)'),
    ("moteur", "lot B — console : l'avis redit sous chaque méthode", "                avis = []   ", "                pass   "),
    ("moteur", "lot B — console : l'avis au niveau « info » (plus d'avertissement à l'écran)",
     '"niveau": "attention", "message": CONSOLE_LZ', '"niveau": "info", "message": CONSOLE_LZ'),
    ("moteur", "lot B — console : l'avis donné sans maintien intermédiaire", "_bout_libre(b, trs) and len(trs) > 1:", "_bout_libre(b, trs):"),
    ("moteur", "lot B — console : l'avis donné pour une longueur saisie", 'if b["flambement"]["z"]["L"] is None and _bout_libre', "if _bout_libre"),
    ("moteur", "axe faible : flambement sur toute la barre malgré les maintiens", 'max(t["x2"] - t["x1"] for t in trs if MC.LIBRE not in t["appuis"])', 'sum(b["travees"])'),
    ("enveloppe", "l'enveloppe garde l'occurrence la plus FAVORABLE", '            if courant is None or gravite > courant["rang"]:', '            if courant is None or gravite < courant["rang"]:'),
    ("enveloppe", "un refus sans taux passe derrière les taux", "        return (2, 0.0)\n", "        return (0, 0.0)\n"),
    # (lot DH, K7.3 : la règle section par section — le maintien d'une semelle tient CETTE semelle, moteur.points_tenus ; la
    # mutation y est réancrée, le harnais suit)
    ("moteur", "méthode historique : un maintien d'une semelle tendue compté", "if (z > 0.0 if haute else z < 0.0)}", "if True}"),
    # (second audit, 24/12/2026 : les combinaisons reçoivent les dispositions des charges d'exploitation ; réancrées, le harnais suit)
    ("moteur", "méthode historique sur les combinaisons pondérées", '        for co in CO.service(cas, b["combinaisons"], dispositions):', "        for co in CO.elu(cas, P):"),
    ("moteur", "Eurocode 3 sur les combinaisons de service", '        for co in CO.elu(cas, P, b["combinaisons"], dispositions):\n            C = ST.Combinaison', "        for co in CO.service(cas):\n            C = ST.Combinaison"),
    ("moteur", "une méthode qui refuse fait tomber toute la barre", "        except RE.Refus as e:                    # (un ψ₀ à fournir",
     "        except ZeroDivisionError as e:  # (un ψ₀ à fournir"),
    ("moteur", "une méthode « non couverte » rend la barre « ok »", "    statut = RE.pire_statut(statuts)\n", "    statut = RE.NOK if RE.NOK in statuts else RE.OK\n"),
    ("moteur", "lot A — la console vérifiée sous N + M comme une barre entre deux appuis", '"console": b["modele"] == "console",', '"console": False,'),
    ("moteur", "lot B — méthode ELS : la f_y de l'Eurocode 3 selon l'épaisseur (le défaut A9 du lot A revient)", '    return {"fy": MA.nominale(nuance), "nuance": nuance,',
     '    return {"fy": ES.limite_elastique(nuance, s), "nuance": nuance,'),
    ("enveloppe", "lot A — une combinaison hors domaine rendue « ok »", '                b["hors_domaine"] = b["hors_domaine"] or v["statut"] == RE.HORS_DOMAINE', "                pass"),
    ("moteur", "efforts imposés : les efforts de calcul donnés à la méthode historique", 'e, h = service, b["historique"]', 'e, h = elu, b["historique"]'),
    ("moteur", "coefficient C « norme » : toujours 1", "    if forme in (DV.REPARTI, DV.PONCTUEL, DV.GENERAL):\n        return {\"mode\": \"charges\"}", "    if False:\n        return {\"mode\": \"charges\"}"),
    ("moteur", "déversement : le plus grand moment du tronçon remplacé par zéro", '"NEd": C.N * 1e3, "MyEd": Mmax * 1e6, "axes": axes,', '"NEd": C.N * 1e3, "MyEd": 0.0, "axes": axes,'),
    # (contre-vérification du lot C, le harnais suit : la section est vérifiée à SON N — l'ancre lit « N » au lieu de « C.N »)
    ("moteur", "méthode historique : l'effort tranchant de la section oublié", '"P": N * 1e3, "My": M * 1e6, "Vz": V * 1e3, "axes": axes_h,', '"P": N * 1e3, "My": M * 1e6, "Vz": 0.0, "axes": axes_h,'),
    ("moteur", "enveloppe : le zéro du dehors compté aux deux bouts de la barre", 'cotes = ("d",) if x <= EPS else (("g",) if x >= Lt - EPS else ("g", "d"))',
     'cotes = ("g", "d")'),
    ("moteur", "enveloppe : un saut de diagramme écrasé en un seul point", '                cotes = ("d",)                                       # diagrammes continus ici : un seul point',
     '                pass\n            cotes = cotes[-1:]'),
    ("moteur", "enveloppe : chaque abscisse doublée, saut ou non", "abs(e[k + \"_g\"] - e[k + \"_d\"]) <= SAUT * max(1.0, abs(e[k + \"_g\"]), abs(e[k + \"_d\"]))", "False"),
    ("moteur", "la flèche rendue en mètres", '        fleche["valeur"] *= 1e3  ', '        fleche["valeur"] *= 1.0  '),
    ("entree", "le poids propre éteint par défaut", '"poids_propre": True, "niveau": "haut", "maintiens": [],', '"poids_propre": False, "niveau": "haut", "maintiens": [],'),
    ("entree", "les charges au centre de cisaillement par défaut", '"poids_propre": True, "niveau": "haut", "maintiens": [],', '"poids_propre": True, "niveau": "centre", "maintiens": [],'),
    ("entree", "coefficient de sécurité 1,0 par défaut", '"historique": {"s": 1.5, "C": "unite", "deversement": True, "tolerance": False, "Cd": 1.0,', '"historique": {"s": 1.0, "C": "unite", "deversement": True, "tolerance": False, "Cd": 1.0,'),
    ("entree", "déversement historique éteint par défaut", '"historique": {"s": 1.5, "C": "unite", "deversement": True, "tolerance": False, "Cd": 1.0,', '"historique": {"s": 1.5, "C": "unite", "deversement": False, "tolerance": False, "Cd": 1.0,'),
    ("entree", "lot B — la variante du fascicule par défaut à la barre", '"variante": "classeurs", "facteur_doc"', '"variante": "fascicule", "facteur_doc"'),
    # (lot C, C0e) le contrat des entrées : un défaut changé, un refus oublié
    ("entree", "lot C — 12 maintiens au plus (le PRS-C en demande 18)", "CAS_MAX, MAINTIENS_MAX = 6, 24", "CAS_MAX, MAINTIENS_MAX = 6, 12"),
    ("entree", "lot C — la tolérance de 5 % gardée", '"tolerance": False,\n                       "Cd": float(h["Cd"])', '"tolerance": bool(h["tolerance"]),\n                       "Cd": float(h["Cd"])'),
    ("entree", "lot C — l'expression des combinaisons non contrôlée", '"expression": _parmi(co["expression"], EXPRESSIONS, "expression des combinaisons")',
     '"expression": co["expression"]'),
    ("entree", "lot C — N par tronçon : la dernière fin pas au bout de la barre", " or abs(xs[-1] - Lt) > 1e-9:", ":"),
    ("entree", "lot C — un débord accepté sur une console", '    if any(b["debords"]) and b["modele"] not in ("appuis", "continue"):', "    if False:"),
    ("entree", "lot C — « (6.10a)/(6.10b) » par défaut", 'EXPRESSIONS = ("6.10", "6.10ab")', 'EXPRESSIONS = ("6.10ab", "6.10")'),
    ("entree", "lot C — la torsion d'un appui encastrée par défaut", 'TORSIONS = ("fourche", "encastre")', 'TORSIONS = ("encastre", "fourche")'),
]


# ------------------------------------------------------------------ 9. lot C : le statut « bloqué », les DÉCISIONS BUREAU de la table
def _m(nom):
    """Un module du paquet, tel qu'il est chargé (une mutation l'a peut-être remplacé)."""
    return sys.modules[f"acier.barre.{nom}"]


PRS_BI = {"b1": 300, "t1": 30, "hw": 540, "tw": 15, "b2": 300, "t2": 30, "a": 6, "bords": "oxycoupes"}


def _prs_efforts(prs, **k):
    # (un moment parabolique : k_c < 1, le f du § 6.3.2.3 distingue les deux méthodes — sous un moment constant, une section soudée a les mêmes
    # courbes et le même couple ANB dans l'une et l'autre)
    b = barre(prs=prs, nuance="S355", mode="efforts", flambement={"y": {"L": 6.0}, "z": {"L": 6.0}}, Lc=6.0,
              diagramme={"y": {"forme": "reparti", "psi": 1.0}, "z": {"forme": "constant", "psi": 1.0}},
              efforts={"service": {"My": 300.0, "Vz": 80.0}, "elu": {"My": 400.0, "Vz": 110.0}}, **k)
    b.pop("profil")
    return b


def _v(x, id_):
    return next((v for v in x["verifications"] if v["id"] == id_), None)


def controles_lot_c():
    """[(nom, vrai ?, info)] — les statuts bloqués et les décisions du bureau, rejoués sous chaque mutation du paquet."""
    mo, re_, hi, pa = _m("moteur"), _m("resultat"), _m("historique"), _m("parametres")
    out = []
    # ---- (C0c) le statut « bloqué »
    rp = mo.verifier(_prs_efforts(dict(PRS_BI, bords=None)))
    h = rp["methodes"]["historique"]
    info_ = [v for v in h["verifications"] if v["taux"] is not None and f"taux_{v['id']}" in v["formules"]]
    out.append(("(lot C, C0c) PRS aux bords des semelles non saisis : la méthode ELS est « bloque » (un statut à lui, pas « non couvert ») ; "
                "aucun taux jugé (taux_max None) ; le calcul est montré POUR INFORMATION (ses taux et leurs formules, en larges plats) ; la raison "
                "en une ligne, en tête de chaque vérification ; la barre est « bloque » ou pire",
                h["statut"] == re_.BLOQUE and h["taux_max"] is None and info_ and all(v["statut"] == re_.BLOQUE for v in h["verifications"])
                and all(v["messages"][0] == hi.MESSAGE_BORDS for v in h["verifications"]) and h["grandeurs"]["deversement"]["classe"] == "d"
                and rp["statut"] in (re_.BLOQUE, re_.NOK), (h["statut"], h["taux_max"], rp["statut"], [v["messages"][:1] for v in h["verifications"]])))
    rr = hi.verifier({"section": dict(SE.du_catalogue("HEB 300"), fabrication="recuit"), "fy": 235.0, "P": 200e3, "My": 50e6,
                      "axes": {"y": {"L": 4000.0}, "z": {"L": 4000.0}}})
    out.append(("(lot C, C0c) une classe de déversement « à fournir » (I recuit) : la flexion est « bloque », la méthode aussi — le flambement "
                "se calcule et passe",
                _v(rr, "H-SIGMA")["statut"] == re_.BLOQUE and rr["statut"] == re_.BLOQUE and _v(rr, "H-N-z")["statut"] == re_.OK,
                (rr["statut"], [(v["id"], v["statut"]) for v in rr["verifications"]])))
    rn = mo.verifier(barre(maintiens=[{"x": 3.0, "genre": "complet"}]))
    imp = [L for L in rn["ame"]["lieux"] if L["decision"] == "impossible"]
    out.append(("(lot C, C0c) la barre neuve (s_s et c des appuis non saisis ; à la borne 0, le critère 6.2.1(5) ne passe pas) : chaque appui a "
                "une décision impossible, « bloque », avec son taux à la borne ; l'âme est « bloque », la barre aussi (pire_statut : nok > bloqué "
                "> non couvert > hors domaine > ok) ; le bilan de ses combinaisons est « bloque », sans taux jugé",
                len(imp) == 2 and all(L["statut"] == re_.BLOQUE and L["taux"] is not None and L["taux"] > 1.0 for L in imp)
                and rn["ame"]["statut"] == re_.BLOQUE and rn["ame"]["taux_max"] is None and rn["statut"] == re_.BLOQUE
                and all(c_["statut"] == re_.BLOQUE and c_["taux"] is None for c_ in rn["ame"]["combinaisons"]),
                (rn["ame"]["statut"], rn["statut"], [(L["statut"], L["taux"]) for L in rn["ame"]["lieux"]], rn["ame"]["combinaisons"][:2])))
    rb = mo.verifier(barre(maintiens=[{"x": 3.0, "genre": "complet"}], cas=[{"nom": "G", "nature": "permanent", "charges": [q(2.0, 0.0, 6.0)]},
                                                                              {"nom": "Q", "nature": "exploitation_A", "charges": [q(5.0, 0.0, 6.0)]}]))
    out.append(("(lot C, C0c) … la même barre moins chargée : à la borne 0, l'âme PASSE — « sans raidisseur (borne prudente) », conforme, jamais "
                "bloquée", rb["ame"]["statut"] == re_.OK and all(L["decision"] == "aucun" and L["borne"] and L["statut"] == re_.OK for L in rb["ame"]["lieux"]),
                [(L["decision"], L["borne"], L["statut"]) for L in rb["ame"]["lieux"]]))
    out.append(("(lot C, C0c) pire_statut et synthese : nok > bloqué > non couvert > hors domaine > ok ; un statut inconnu LÈVE (une méthode "
                "qu'il juge ne sortirait jamais « ok »)",
                re_.pire_statut([re_.NON_COUVERT, re_.BLOQUE, re_.HORS_DOMAINE]) == re_.BLOQUE and re_.pire_statut([re_.BLOQUE, re_.NOK]) == re_.NOK
                and re_.synthese([{"statut": re_.OK, "taux": 0.5, "id": "a"}, {"statut": re_.BLOQUE, "taux": 2.0, "id": "b"}])
                == {"statut": re_.BLOQUE, "taux_max": 0.5, "gouvernant": "a"} and _leve(lambda: re_.synthese([{"statut": "bloqué", "taux": 0.1, "id": "x"}]))
                and _leve(lambda: re_.pire_statut(["?"])), ""))
    # ---- (C0g) les DÉCISIONS BUREAU, lues dans la table (parametres) : changer le défaut change le verdict, l'autre variante est rendue
    dec = pa.decisions()
    out.append(("(lot C, C0g) UN statut de décision (« decision ») ; la table porte les DÉCISIONS BUREAU n° 1, 2, 3, 4, 9 et 10 du brief § 13.2 — "
                "chacune son défaut, sa variante (aucune pour le n° 9 tant que le bureau n'a pas fixé de méthode), ses valeurs ; le n° 7 (le seuil "
                "de 95 %) n'y est pas : c'est celui du site",
                [d["point"] for d in dec] == [1, 2, 3, 4, 9, 10, 11, 12] and {p_["statut"] for p_ in pa.PARAMETRES.values()} <= {pa.A_POINTER, pa.A_CONFIRMER, pa.POINTE, pa.DECISION}
                and [(d["cle"], d["valeur"], d["variante"]) for d in dec] == [("eta1_ame", "elastique", "plastique"), ("contact_inconnu", "non", "oui"),
                                                                              ("avy_lamine", "2btf", "A_moins_hwtw"), ("methode_deversement_lamines", "6.3.2.3", "6.3.2.2"),
                                                                              ("console_NM", "non_couvert", None), ("prs_soudee_equivalente", False, True),
                                                                              # (mise à jour 1 : les n° 11 et 12 — le harnais suit)
                                                                              ("ame_classe_3", "classe_2_efficace", "elastique"), ("mcr_retenu", "annexe_E", "solveur")]
                and _leve(lambda: pa.jeu({"console_NM": "calcule"}), re_.Refus) and _leve(lambda: pa.jeu({"eta1_ame": "plastic"}), re_.Refus)
                and _leve(lambda: pa.jeu({"prs_soudee_equivalente": 1}), re_.Refus), [(d["cle"], d["valeur"]) for d in dec]))

    def fm(par):
        r_ = mo.verifier(barre(parametres=par, **R2))
        return _v(r_["ame"], "A-L01-FM")
    d1, v1 = fm({}), fm({"eta1_ame": "plastique"})
    out.append(("(lot C, C0g) n° 1, η₁ de (7.2) : élastique par défaut (R2, la charge à mi-portée : 42,9 %, la variante plastique dite, 39,5 %) ; "
                "la table à « plastique » → le verdict suit (39,5 %), la variante élastique est dite",
                round(d1["taux"], 3) == 0.429 and d1["messages"][0].startswith("η₁ plastique (classe 1, variante) : ") and "39,5 %" in d1["messages"][0]
                and round(v1["taux"], 3) == 0.395 and v1["messages"][0].startswith("η₁ élastique (classe 1, variante) : ") and "42,9 %" in v1["messages"][0],
                (d1["taux"], d1["messages"][:1], v1["taux"], v1["messages"][:1])))
    base2 = dict(maintiens=[{"x": 3.0, "genre": "complet"}], appuis={"mode": "poses", "ss": 100.0, "c": 0.0})
    a2, b2 = (_v(mo.verifier(barre(parametres=par, **base2))["ame"], "A-L00-F") for par in ({}, {"contact_inconnu": "oui"}))
    out.append(("(lot C, C0g) n° 2, contact d'extrémité inconnu (type (c)) : « non » par défaut — verdict sur s_s = 0 dans (6.10), F_Rd = 199,8 kN, "
                "« avec contact, 248,9 kN » pour information ; la table à « oui » → F_Rd = 248,9 kN décide, « sans contact, 199,8 kN » est dit",
                proche(a2["limite"], 199.8, 1e-3) and any("avec contact, F_Rd = 248,9 kN, pour information" in m for m in a2["messages"])
                and proche(b2["limite"], 248.9, 1e-3) and any("sans contact, F_Rd = 199,8 kN, pour information" in m for m in b2["messages"])
                and a2["taux"] > b2["taux"], (a2["limite"], b2["limite"])))
    e4, f4 = (mo.verifier(barre(parametres=par, **R2))["methodes"]["ec3"] for par in ({}, {"methode_deversement_lamines": "6.3.2.2"}))
    out.append(("(lot C, C0g) n° 4, déversement d'un laminé : § 6.3.2.3 par défaut (R2 : 109,9 %), le § 6.3.2.2 pour information ; la table à "
                "« 6.3.2.2 » → le § 6.3.2.2 décide (99,8 %), le § 6.3.2.3 pour information",
                "6.3.2.3" in _v(e4, "E-Mb")["reference"] and e4["grandeurs"]["deversement"]["information"]["methode"] == "§ 6.3.2.2"
                and "6.3.2.2" in _v(f4, "E-Mb")["reference"] and f4["grandeurs"]["deversement"]["information"]["methode"] == "§ 6.3.2.3"
                and round(_v(e4, "E-Mb")["taux"], 3) == 1.099 and round(_v(f4, "E-Mb")["taux"], 3) == 0.998,
                (_v(e4, "E-Mb")["taux"], _v(f4, "E-Mb")["taux"])))
    e10, f10 = (mo.verifier(_prs_efforts(PRS_BI, parametres=par))["methodes"]["ec3"] for par in ({}, {"prs_soudee_equivalente": True}))
    out.append(("(lot C, C0g) n° 10, PRS bisymétrique : § 6.3.2.2 par défaut, le § 6.3.2.3 pour information (dit sur la ligne) ; la table à « soudée "
                "équivalente » → le § 6.3.2.3 décide, le § 6.3.2.2 pour information ; le verdict change",
                "6.3.2.2" in _v(e10, "E-Mb")["reference"] and any(m_.startswith("§ 6.3.2.3 pour information") for m_ in _v(e10, "E-Mb")["messages"])
                and "6.3.2.3" in _v(f10, "E-Mb")["reference"] and any(m_.startswith("§ 6.3.2.2 pour information") for m_ in _v(f10, "E-Mb")["messages"])
                and _v(e10, "E-Mb")["taux"] > _v(f10, "E-Mb")["taux"] + 1e-3, (_v(e10, "E-Mb")["taux"], _v(f10, "E-Mb")["taux"])))
    e3, f3 = (mo.verifier(barre(profil="HEB 200", mode="efforts", flambement={"y": {"L": 3.0}, "z": {"L": 3.0}}, Lc=3.0, parametres=par,
                                efforts={"service": {"Vy": 100.0}, "elu": {"Vy": 150.0}}))["methodes"]["ec3"] for par in ({}, {"avy_lamine": "A_moins_hwtw"}))
    out.append(("(lot C, C0g) n° 3, A_v,y d'un I laminé : 2·b·t_f par défaut (HEB 200 : 6 000 mm²) ; la table à la variante → A − h_w·t_w (la variante "
                "pour information : C1b) ; n° 9 : la table n'admet que « non couvert »",
                e3["grandeurs"]["A_v"]["y"] == 6000.0 and f3["grandeurs"]["A_v"]["y"] > 6000.0 and _v(f3, "E-Vy")["taux"] < _v(e3, "E-Vy")["taux"],
                (e3["grandeurs"]["A_v"]["y"], f3["grandeurs"]["A_v"]["y"])))
    return out


# ------------------------------------------------------------------ 10. lot C, C1 : la barre chargée de bout en bout
PRS_A = {"b1": 300, "t1": 30, "hw": 540, "tw": 15, "b2": 300, "t2": 30, "a": 6, "bords": "oxycoupes"}
PRS_B = {"b1": 300, "t1": 30, "hw": 540, "tw": 15, "b2": 200, "t2": 30, "a": 6, "bords": "oxycoupes"}
PRS_C = {"b1": 300, "t1": 30, "hw": 1420, "tw": 25, "b2": 500, "t2": 50, "bords": "oxycoupes"}
# R2 du brief § 11.3 : s_s = 100 mm sous la charge (R4 : type (a), m₁ 21,13) et aux appuis (type (c), c = 0)
R2_C1 = dict(poids_propre=False, appuis={"mode": "poses", "ss": 100.0, "c": 0.0},
             cas=[{"nom": "G", "nature": "permanent", "charges": [q(2.42, 0.0, 6.0), dict(P_(10.0, 3.0), ss=100.0)]},
                  {"nom": "Q", "nature": "exploitation_A", "charges": [dict(P_(15.0, 3.0), ss=100.0)]}])
# les propriétés du brief § 11.3 (le catalogue du dépôt : I_t 19,77 cm⁴ — l'écart est NOMMÉ plus bas)
BRIEF_IPE300 = {"It": 20.12e4, "Iw": 125.9e9, "Iz": 603.8e4}


def _prs_barre(prs, **k):
    b = barre(prs=prs, **k)
    b.pop("profil")
    return b


def _prsc(n, **k):
    """PRS-C (brief § 11.9) depuis ses charges : 28 m, l'acier au centre de gravité (le poids propre du module), béton + travail
    23,20 kN/m et la zone de travail 2,25 kN/m de 12,5 à 15,5 m sur la semelle haute ; n maintiens de la semelle haute à L/(n + 1).
    (Nature « exploitation_A », comme le lot B : « execution » arrive par C2 — le lien est porté par la note du PRS-C, C5.)"""
    return _prs_barre(PRS_C, nuance="S235", travees=[28.0], poids_propre=True, niveau="haut",
                      maintiens=[{"x": 28.0 * i / (n + 1), "genre": "haut"} for i in range(1, n + 1)],
                      cas=[{"nom": "Q", "nature": "exploitation_A", "charges": [q(20.80 + 2.40, 0.0, 28.0), q(2.25, 12.5, 15.5)]}], **k)


def _lcr_debord(L, a):
    """La longueur de flambement EXACTE (m) d'une travée L articulée à ses deux bouts et d'un débord libre a, E·I et N constants : la
    première racine de sin k(L+a) − sin kL·sin ka/(kL) = 0 (écrite à la main : w = A·sin kx + C·x dans la travée, w = E·sin ks + F·(cos ks − 1)
    dans le débord, pente et moment continus à l'appui, M = 0 et T = 0 au bout libre), puis π/k."""
    f = lambda k: math.sin(k * (L + a)) - math.sin(k * L) * math.sin(k * a) / (k * L)  # noqa: E731
    k0, f0 = 1e-6, f(1e-6)
    for i in range(1, 20001):
        k = 5.0 * i / 20000
        if (f(k) > 0) != (f0 > 0):
            u, v = k0, k
            for _ in range(200):
                m = 0.5 * (u + v)
                if (f(m) > 0) == (f(u) > 0):
                    u = m
                else:
                    v = m
            return math.pi / (0.5 * (u + v))
        k0, f0 = k, f(k)
    return None


def controles_c1(M=None):
    """[(nom, vrai ?, info)] — la barre chargée de bout en bout (lot C, C1), rejoués sous chaque mutation de MUTATIONS_C1."""
    M = M or {}
    mo, st = M.get("moteur") or _m("moteur"), M.get("statique") or _m("statique")
    ec, hi_, am_, pa_, DV_ = _m("ec3"), _m("historique"), _m("ec3_ame"), _m("parametres"), _m("ec3_deversement")
    out = []

    def c(nom, cond, info=""):
        out.append((nom, bool(cond), info))

    def vf(r, i):
        return next((v for v in r["verifications"] if v["id"] == i), None)

    # ---- 8. R2 de bout en bout (CRITÈRE du lot C, brief § 12 et § 11.3)
    orig = mo.section_de

    def brief(b_):
        s_ = orig(b_)
        return dict(s_, **BRIEF_IPE300) if s_["nom"] == "IPE 300" else s_
    res = {}
    try:
        mo.section_de = brief
        for niv in ("centre", "haut"):
            for neg in (False, True):
                ex = {"maintiens": [{"x": 3.0, "genre": "complet", "neglige": True}]} if neg else {}
                res[("brief", niv, neg)] = mo.verifier(barre(niveau=niv, **dict(R2_C1, **ex)))
        res[("brief", "haut", "autre")] = mo.verifier(barre(niveau="haut", ouvrage="autre", **dict(R2_C1, maintiens=[{"x": 3.0, "neglige": True}])))
    finally:
        mo.section_de = orig
    for niv in ("centre", "haut"):
        res[("cat", niv, False)] = mo.verifier(barre(niveau=niv, **R2_C1))

    def dv(k):
        e_ = res[k]["methodes"]["ec3"]
        return e_, e_["grandeurs"]["deversement"], vf(e_, "E-Mb")
    e0 = res[("brief", "haut", False)]["methodes"]["ec3"]
    c("(C1, CRITÈRE) R2 depuis ses charges — IPE 300 S235, 6 m, sans poids propre, G = 2,42 kN/m + 10 kN à 3 m, Q = 15 kN à 3 m, (6.10) : "
      "M_Ed = 68,70 kN·m, V_Ed = 27,80 kN (à 0,01)",
      abs(vf(e0, "E-My")["valeur"] - 68.70) <= 0.01 and abs(vf(e0, "E-Vz")["valeur"] - 27.80) <= 0.01, (vf(e0, "E-My")["valeur"], vf(e0, "E-Vz")["valeur"]))
    att = {"centre": (118.18, 0.5246, 77.48, 0.887, 0.797), "haut": (86.98, 0.4254, 62.83, 1.093, 0.993)}
    lu = {n: (D["M_cr"] / 1e6, D["chi_LT"], D["M_b_Rd"] / 1e6, v["taux"], D["information"]["taux"])
          for n in att for _, D, v in [dv(("brief", n, False))]}
    c("(C1, CRITÈRE) R2, propriétés du brief (I_t 20,12 cm⁴, I_w 125,9·10³ cm⁶, I_z 603,8 cm⁴) — centre de cisaillement : M_cr 118,18 kN·m, "
      "χ_LT 0,5246, M_b,Rd 77,48 kN·m, taux 0,887 ; semelle haute : 86,98 ; 0,4254 ; 62,83 ; 1,093 ; § 6.3.2.2 pour information 0,797 et 0,993 "
      "(à 0,01)",
      all(abs(lu[n][0] - a_[0]) <= 0.01 and abs(lu[n][1] - a_[1]) <= 1e-4 and abs(lu[n][2] - a_[2]) <= 0.011 and abs(lu[n][3] - a_[3]) <= 0.001
          and abs(lu[n][4] - a_[4]) <= 0.001 for n, a_ in att.items()), lu)
    cat = {n: (dv(("cat", n, False))[1]["M_cr"] / 1e6, dv(("cat", n, False))[2]["taux"]) for n in att}
    c("(C1) R2, propriétés du CATALOGUE du dépôt (I_t 19,77 cm⁴ au lieu de 20,12) : 117,52 / 0,890 et 86,35 / 1,0996 — M_cr −0,56 % et −0,72 %, "
      "côté sûr (brief règle 7 : < 1 %) ; l'écart vient de I_t (et de I_w, I_z arrondis), il est NOMMÉ ici",
      abs(cat["centre"][0] - 117.52) <= 0.01 and abs(cat["centre"][1] - 0.890) <= 0.001 and abs(cat["haut"][0] - 86.35) <= 0.015
      and abs(cat["haut"][1] - 1.0996) <= 0.001 and all(-0.0075 <= cat[n][0] / lu[n][0] - 1.0 < 0.0 for n in att),
      {n: (cat[n], round(100 * (cat[n][0] / lu[n][0] - 1), 2)) for n in att})
    rpp = mo.verifier(barre(**dict(R2_C1, poids_propre=True, cas=[dict(R2_C1["cas"][0], charges=[q(2.00, 0.0, 6.0)] + R2_C1["cas"][0]["charges"][1:]),
                                                                  R2_C1["cas"][1]])))
    m_pp = vf(rpp["methodes"]["ec3"], "E-My")["valeur"]
    c("(C1) R2 avec le poids propre du MODULE (78,6 kN/m³ × A = 0,4230 kN/m) + 2,00 kN/m : M_Ed = 68,72 kN·m (+0,03 % sur 68,70, règle 7)",
      abs(rpp["poids_propre"] - 0.4230) <= 1e-4 and abs(m_pp - 68.72) <= 0.01 and 0.0 < m_pp / 68.70 - 1.0 < 0.0005, (rpp["poids_propre"], m_pp))
    a2 = res[("cat", "haut", False)]["ame"]
    sous = next(L for L in a2["lieux"] if L["genre"] == "charge")
    app = [L for L in a2["lieux"] if L["genre"] == "appui"]
    c("(C1) R2, l'âme (R4 du brief) : sous la charge, type (a), η₂ = 0,0928 ; η₂ + 0,8·η₁ = 0,513 ≤ 1,4 ; seuils de résistance locale 380,08 kN "
      "(η₁ élastique) et 387,76 kN (plastique) ; aux appuis, type (c), contact « non » : F_Rd = 199,82 kN ; la décision sous la charge suit la "
      "règle du lot B (semelle haute sans maintien : décision impossible — question ouverte, rapport du lot B § 6.1)",
      sous["type"] == "a" and abs(sous["sans"]["eta2"] - 0.0928) <= 1e-4 and abs(1.4 * sous["sans"]["interaction"] - 0.513) <= 0.001
      and abs(sous["sans"]["seuil"]["elastique"] - 380.08) <= 0.01 and abs(sous["sans"]["seuil"]["plastique"] - 387.76) <= 0.01
      and sous["decision"] == "impossible" and len(app) == 2 and all(L["type"] == "c" and abs(L["sans"]["F_Rd"] - 199.82) <= 0.01 for L in app),
      (sous["type"], sous["sans"], [(L["type"], L["sans"]["F_Rd"]) for L in app]))
    h2 = res[("cat", "haut", False)]["methodes"]["historique"]
    c("(C1) R2, méthode ELS : 143,8 % (le rapport de l'intégration du lot B : « 184 → 144 »), non conforme",
      round(h2["taux_max"], 3) == 1.438 and h2["statut"] == RE.NOK, (h2["taux_max"], h2["gouvernant"]))
    # ---- 2. test 9 du § 11.5 de bout en bout : un maintien complet NÉGLIGÉ dans M_cr
    t9 = {n: dv(("brief", n, True))[2]["taux"] for n in att}
    e_aut = res[("brief", "haut", "autre")]["methodes"]["ec3"]
    c("(C1) test 9 du § 11.5 : R2 + un maintien complet à 3 m NÉGLIGÉ dans M_cr → la variante (0,4 ; 0,75) de l'ANB, 0,741 (centre) et 0,891 "
      "(semelle haute) ; sans maintien : 0,887 et 1,093 (le défaut) ; ouvrage « autre » : variante refusée, « hors bâtiment », le défaut s'applique",
      abs(t9["centre"] - 0.741) <= 0.001 and abs(t9["haut"] - 0.891) <= 0.001 and dv(("brief", "haut", True))[1]["variante"] is True
      and abs(vf(e_aut, "E-Mb")["taux"] - 1.093) <= 0.001 and any("refusée : hors bâtiment" in a_["message"] for a_ in e_aut["alertes"]), (t9, vf(e_aut, "E-Mb")["taux"]))
    r9 = res[("brief", "haut", True)]
    c("(C1) … le maintien négligé reste compté pour le FLAMBEMENT et pour L_d de la méthode ELS : L_cr,z = 3 m, L_d = 3 m ; M_cr porte sur 6 m",
      r9["longueurs"]["z"]["L"] == 3.0 and r9["methodes"]["historique"]["grandeurs"]["deversement"]["Lc"] == 3000.0
      and dv(("brief", "haut", True))[1]["troncon"]["L"] == 6000.0, (r9["longueurs"], r9["methodes"]["historique"]["grandeurs"]["deversement"].get("Lc")))
    # (contre-vérification du lot C) une CONSOLE dont le maintien est négligé : son tronçon ne va pas d'un appui à l'autre (le bout libre
    # n'est pas un appui) — la variante est refusée, le couple par défaut s'applique, pour le même M_cr
    rco = {k_: mo.verifier(barre(profil="IPE 300", modele="console", travees=[3.0], poids_propre=False, maintiens=m_,
                                 cas=[{"nom": "G", "nature": "permanent", "charges": [P_(20.0, 3.0)]}]))["methodes"]["ec3"]
           for k_, m_ in (("neglige", [{"x": 1.5, "genre": "complet", "neglige": True}]), ("sans", []))}
    Dco = rco["neglige"]["grandeurs"]["deversement"]
    c("(C1) console IPE 300 de 3 m, P = 20 kN au bout, maintien complet NÉGLIGÉ à 1,5 m : la variante (0,4 ; 0,75) refusée (« maintiens comptés "
      "dans M_cr » : le bout libre n'est pas un appui) — le couple par défaut, taux 0,872 (et non 0,751), le même que sans maintien, M_cr 163,7 kN·m",
      Dco["variante"] is False and abs(vf(rco["neglige"], "E-Mb")["taux"] - 0.872) <= 0.001 and abs(Dco["M_cr"] / 1e6 - 163.73) <= 0.01
      and proche(vf(rco["neglige"], "E-Mb")["taux"], vf(rco["sans"], "E-Mb")["taux"])
      and any(a_["message"] == f"Variante (0,4 ; 0,75) refusée : {DV_.MAINTIENS_COMPTES}." for a_ in rco["neglige"]["alertes"]),
      (Dco.get("variante"), vf(rco["neglige"], "E-Mb")["taux"], Dco["M_cr"] / 1e6, [a_["message"] for a_ in rco["neglige"]["alertes"]]))
    # ---- 1. une hauteur PAR CHARGE ; le poids propre au centre de gravité
    s3 = SE.du_catalogue("IPE 300")
    bm = barre(niveau="haut", poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [dict(q(4.0, 0.0, 6.0), niveau="centre"), P_(20.0, 3.0)]}])
    em = mo.verifier(bm)["methodes"]["ec3"]
    P0 = PA.jeu()

    def Mmix(x):
        return 1.35 * (4.0 * x * (6000.0 - x) / 2.0 + 20000.0 * (x if x <= 3000.0 else 6000.0 - x) / 2.0)
    direct = MC_.moment_critique(6000.0, P0["E"] * s3["Iz"], P0["E"] * s3["Iw"], P0["G"] * s3["It"], Mmix, reparties=[(0.0, 6000.0, 1.35 * 4.0, 0.0)],
                                 ponctuelles=[(3000.0, 1.35 * 20000.0, 150.0)])
    c("(C1) une hauteur PAR CHARGE : charge répartie au centre de cisaillement + ponctuelle sur la semelle haute → M_cr du tronçon = l'appel "
      "direct du solveur avec les deux z_g (0 et +150 mm), à 10⁻⁶ ; l'hypothèse dit les deux hauteurs",
      proche(em["grandeurs"]["deversement"]["M_cr"], direct["M_cr"], 1e-6)
      and "Charges appliquées à plusieurs hauteurs : semelle haute, centre de cisaillement." in em["hypotheses"]
      and "Appuis en fourche (déplacement latéral et torsion empêchés)." in em["hypotheses"],
      (em["grandeurs"]["deversement"]["M_cr"], direct["M_cr"]))
    rn = mo.verifier(barre())
    c("(C1) le poids propre au centre de GRAVITÉ (z_g = 0 pour un I bisymétrique ; −z_s d'un PRS) : « Poids propre au centre de gravité. » dit une "
      "fois, sous l'Eurocode 3 ; la barre neuve garde ses charges sur la semelle haute",
      rn["methodes"]["ec3"]["hypotheses"].count(mo.MOT_POIDS_PROPRE) == 1 and st.cote_gravite(s3) == 0.0
      and st.cote_gravite(mo.section_de(_prs_barre(PRS_B, nuance="S355"))) == -mo.section_de(_prs_barre(PRS_B, nuance="S355"))["z_s"]
      and any(h_.startswith("Charges appliquées sur la semelle haute") for h_ in rn["methodes"]["ec3"]["hypotheses"]), rn["methodes"]["ec3"]["hypotheses"][-3:])
    rcd = mo.verifier(barre(niveau="centre", historique={"Cd": 1.1}, poids_propre=False,
                            cas=[{"nom": "G", "nature": "permanent", "charges": [q(4.0, 0.0, 6.0), dict(P_(10.0, 3.0), niveau="haut")]}]))
    cds = [a_ for a_ in rcd["methodes"]["historique"]["alertes"] if a_["message"] == HD_.MESSAGE_CD]
    c("(C1) le message de C_d > 1 (brief § 6.4) dès qu'UNE charge est sur la semelle haute (barre « au centre », une ponctuelle sur la semelle "
      "haute) — dit une fois", len(cds) == 1, [a_["message"][:60] for a_ in rcd["methodes"]["historique"]["alertes"]])
    rlv = mo.verifier(barre(niveau="centre", maintiens=[{"x": 2.0}], appuis={"mode": "ame", "ss": None, "c": None}, poids_propre=False,
                            cas=[{"nom": "G", "nature": "permanent", "charges": [dict(P_(20.0, 2.0), ss=100.0, niveau="haut"), dict(P_(20.0, 4.0), ss=100.0)]}]))
    hy_ = rlv["ame"]["hypotheses"]
    c("(C1) l'âme lit chaque ponctuelle à SON niveau (barre « au centre ») : celle posée sur la semelle haute (2 m) est un lieu, l'autre entre par "
      "l'âme ; les deux hypothèses dites, une par niveau",
      [L["nom"] for L in rlv["ame"]["lieux"]] == ["Charge à 2,00 m"] and "Charges ponctuelles posées sur la semelle haute." in hy_
      and any(h_.startswith("Charges ponctuelles appliquées au centre de cisaillement") for h_ in hy_), ([L["nom"] for L in rlv["ame"]["lieux"]], hy_))
    # ---- 3. position de la barre et poids propre
    pv = mo.poids_propre_imposes("verticale", 1.8443, 10.0)
    ph = mo.poids_propre_imposes("horizontale", 2.0, 6.0)
    pi_ = mo.poids_propre_imposes("inclinee", 2.0, 6.0, 30.0)
    c("(C1) poids propre × position (fonction pure) : horizontale → q·L²/8 et q·L/2, rien dans N ; verticale → q·L dans N, rien en flexion ; "
      "inclinée de 30° → q·cos α en flexion, q·L·sin α dans N ; inclinée sans angle : refusée",
      ph == {"N": 0.0, "M": 9.0, "V": 6.0} and proche(pv["N"], 18.443) and pv["M"] == 0.0 and proche(pi_["N"], 6.0) and proche(pi_["M"], 9.0 * math.cos(math.pi / 6))
      and _refuse(lambda: mo.poids_propre_imposes("inclinee", 2.0, 6.0)), (ph, pv, pi_))
    # test 6 du § 11.5 (REALEX) : le Ø610×12,5 n'est pas au catalogue, f_y = 450 n'est pas une nuance — section.saisie et la méthode ELS directe,
    # le poids propre par la fonction pure, la courbe par axe imposée (« formé à froid de plus de 6 mm » : la courbe saisie, hors domaine)
    sec = lambda fab, W: SE.saisie("tube_rond", fab, nom="Tube Ø610 × 12,5", t=12.5, A=23464.0, Iy=104754e4, Iz=104754e4, iy=211.3, iz=211.3,  # noqa: E731
                                   Wel_y=W * 1e3, Wel_z=W * 1e3)
    qx = st.POIDS_VOLUMIQUE * 23464 / 1e6

    def realex(position, courbe, dans_P=False):
        pp = mo.poids_propre_imposes(position, qx, 10.0)
        W = 3434.6 if pp["M"] else 3506
        r_ = hi_.verifier({"section": sec("creux_froid", W), "fy": 450.0, "P": 5e6 + (pp["N"] * 1e3 if dans_P else 0.0), "My": pp["M"] * 1e6,
                           "axes": {a_: {"L": 10000.0, "courbe": courbe} for a_ in ("y", "z")}})
        return r_["taux_max"], r_["statut"]
    tx = {(p_, c_, d_): realex(p_, c_, d_) for p_, c_, d_ in (("horizontale", "c", False), ("horizontale", "a", False), ("verticale", "c", False),
                                                            ("verticale", "a", False), ("verticale", "c", True), ("verticale", "a", True))}
    c("(C1) test 6 du § 11.5 (REALEX, section saisie) : horizontale, courbe c → 1,018 ; courbe a → 0,865 ; verticale sans « dans P » → 0,984 et "
      "0,831 ; avec « dans P » (+18,44 kN, +0,37 % sur P) : 0,987 et 0,834 (calculées, nommées ici) ; formé à froid de plus de 6 mm avec la "
      "courbe saisie, et f_y 450 : hors domaine (ou non conforme)",
      [round(tx[k][0], 3) for k in tx] == [1.018, 0.865, 0.984, 0.831, 0.987, 0.834] and all(t_[1] in (RE.HORS_DOMAINE, RE.NOK) for t_ in tx.values())
      and proche(qx * 10.0, 18.443, 1e-4), {k: (round(t_[0], 4), t_[1]) for k, t_ in tx.items()})
    be = barre(profil="HEB 200", mode="efforts", poids_propre_efforts={"N": True, "M": False},
               flambement={"y": {"L": 4.0}, "z": {"L": 4.0}}, efforts={"service": {"N": 300.0}, "elu": {"N": 420.0}})
    re_ = mo.verifier(be)
    g200 = st.poids_propre(SE.du_catalogue("HEB 200")) * 4.0
    c("(C1) efforts imposés, interrupteur « dans P » d'un poteau : P += q·L au service, × 1,35 à l'ELU (À VÉRIFIER : compté deux fois si les "
      "efforts saisis le contiennent — la note le dit, une ligne)",
      proche(re_["methodes"]["historique"]["grandeurs"]["P"], (300.0 + g200) * 1e3) and proche(vf(re_["methodes"]["ec3"], "E-N")["valeur"], 420.0 + 1.35 * g200)
      and all(m_["hypotheses"].count(mo.MOT_POIDS_PROPRE_IMPOSES) == 1 for m_ in re_["methodes"].values()),
      (re_["methodes"]["historique"]["grandeurs"]["P"], vf(re_["methodes"]["ec3"], "E-N")["valeur"]))
    # (contre-vérification du lot C) l'interrupteur « en flexion » d'une poutre, par le moteur : M += q·L²/8 et V += q·L/2 au service,
    # × 1,35 à l'ELU ; P inchangé
    bf = barre(profil="HEB 200", mode="efforts", poids_propre_efforts={"N": False, "M": True}, flambement={"y": {"L": 4.0}, "z": {"L": 4.0}},
               efforts={"service": {"N": 300.0, "My": 20.0, "Vz": 30.0}, "elu": {"N": 420.0, "My": 28.0, "Vz": 42.0}})
    rf_ = mo.verifier(bf)
    gf = rf_["methodes"]["historique"]["grandeurs"]
    gq = st.poids_propre(SE.du_catalogue("HEB 200"))
    c("(C1) efforts imposés, interrupteur « en flexion » d'une poutre (HEB 200, L = 4 m) : M_y += q·L²/8 et V_z += q·L/2 au service, × 1,35 à "
      "l'ELU ; P inchangé ; la ligne du poids propre ajouté dite une fois par méthode",
      proche(gf["My"], (20.0 + gq * 16.0 / 8.0) * 1e6) and proche(gf["Vz"], (30.0 + gq * 4.0 / 2.0) * 1e3) and proche(gf["P"], 300e3)
      and proche(vf(rf_["methodes"]["ec3"], "E-My")["valeur"], 28.0 + 1.35 * gq * 2.0) and proche(vf(rf_["methodes"]["ec3"], "E-Vz")["valeur"], 42.0 + 1.35 * gq * 2.0)
      and proche(vf(rf_["methodes"]["ec3"], "E-N")["valeur"], 420.0)
      and all(m_["hypotheses"].count(mo.MOT_POIDS_PROPRE_IMPOSES) == 1 for m_ in rf_["methodes"].values()),
      (gf["My"], gf["Vz"], vf(rf_["methodes"]["ec3"], "E-My")["valeur"], vf(rf_["methodes"]["ec3"], "E-Vz")["valeur"]))
    rv = mo.verifier(barre(position="verticale", cas=[{"nom": "Q", "nature": "exploitation_A", "charges": [q(5.0, 0.0, 6.0)]}]))
    g6 = st.poids_propre(s3) * 6.0
    c("(C1) barre chargée VERTICALE : le poids propre q·L entre dans N (compression, sur toute la barre — prudent, À VÉRIFIER), rien en flexion",
      proche(rv["statique"]["cas"][0]["N"], g6) and rv["statique"]["cas"][0]["nom"] == st.POIDS_PROPRE
      and proche(vf(rv["methodes"]["ec3"], "E-My")["valeur"], 1.5 * 5.0 * 36 / 8), (rv["statique"]["cas"][0], vf(rv["methodes"]["ec3"], "E-My")["valeur"]))
    # ---- 4. la courbe par axe passée à l'ELS (efforts imposés)
    rk = mo.verifier(barre(profil="HEB 200", mode="efforts", flambement={"y": {"L": 5.0, "courbe": "a"}, "z": {"L": 5.0, "courbe": "a"}},
                           efforts={"service": {"N": 300.0}, "elu": {"N": 420.0}}))
    gk = rk["methodes"]["historique"]["grandeurs"]
    c("(C1) la courbe imposée par axe (flambement.{y,z}.courbe) est celle de la méthode ELS (forcée, dite) ; l'Eurocode 3 garde son tableau 6.2",
      gk["z"]["courbe"] == "a" and gk["z"]["courbe_forcee"] and gk["y"]["courbe"] == "a",
      (gk["z"]["courbe"], gk["z"].get("courbe_norme")))
    # ---- 5. sections critiques : les points demandés et les racines du moment
    rs = mo.verifier(barre(points=[1.25], modele="continue", travees=[5.0, 5.0], poids_propre=False,
                           cas=[{"nom": "G", "nature": "permanent", "charges": [q(8.0, 0.0, 10.0)]}]))
    bs_ = EN.normaliser(barre(points=[1.25], modele="continue", travees=[5.0, 5.0], poids_propre=False,
                              cas=[{"nom": "G", "nature": "permanent", "charges": [q(8.0, 0.0, 10.0)]}]))
    sl_ = st.resoudre(bs_, st.cas_complets(bs_, s3))
    xs_ = st.sections(bs_, st.Combinaison("x", sl_, [1.35], [0.0]), st.ruptures(sl_))
    c("(C1) sections critiques (brief § 10) : un point demandé (1,25 m) et les racines du moment (3,75 et 6,25 m) sont des sections vérifiées, "
      "rendues pour le dessin", rs["statique"]["sections"] == [{"x": 1.25, "genre": "point"}, {"x": 3.75, "genre": "racine"}, {"x": 6.25, "genre": "racine"}]
      and {1.25, 3.75, 6.25} <= set(xs_), (rs["statique"]["sections"], xs_))
    # ---- 6. C_mi,0 de la travée extraite (continue)
    rc = mo.verifier(barre(profil="HEA 200", modele="continue", travees=[5.0, 5.0], poids_propre=False,
                           cas=[{"nom": "G", "nature": "permanent", "N": 200.0, "charges": [q(10.0, 0.0, 10.0)]}]))
    f6 = next(x for x in rc["methodes"]["ec3"]["calcul"] if x["cle"] == "E-661/Cm0_y")
    tm = {t_["symbole"]: t_["valeur"] for t_ in f6["termes"]}
    sol_ = PO.resoudre("continue", [5.0, 5.0], [q(13.5, 0.0, 10.0)], 210000.0 * SE.du_catalogue("HEA 200")["Iy"] / 1e9)
    delta = max(abs(sol_.evaluer(5.0 * i / 400)["f"]) for i in range(401)) * 1e3
    cm_ = 1.0 + (math.pi ** 2 * 210000.0 * tm["I_y"] * 1e4 * delta / ((5000.0) ** 2 * tm["M_y,Ed"] * 1e6) - 1.0) * tm["N_Ed"] / tm["N_cr,y"]
    c("(C1) C_my,0 d'une continue de deux travées sous N + q (brief § 7.8, travée extraite) : la formule générale du tableau D.1 ANB avec la "
      "flèche δ et la portée L de la TRAVÉE (5 m, et non 10) = l'appel direct",
      f6["gabarit"] == "e_Cm0_general" and tm["L"] == 5.0 and abs(tm["δ"] / delta - 1.0) < 2e-3 and abs(f6["resultat"] - cm_) < 1e-3, (tm, delta, cm_))
    # ---- 7. appuis un par un
    ren = mo.verifier(barre(appuis={"mode": "poses", "ss": 100.0, "c": 0.0, "detail": [{"torsion": "encastre"}, None]}, poids_propre=False))
    Dn = ren["methodes"]["ec3"]["grandeurs"]["deversement"]
    dir_ = ec.verifier({"section": s3, "nuance": "S235", "MyEd": 1.35 * 5.0 * 36 / 8 * 1e6 + 1.5 * 5.0 * 36 / 8 * 1e6,
                        "axes": {"y": {"L": 6000.0}, "z": {"L": 6000.0}},
                        "deversement": {"troncon": {"L": 6000.0, "moment": lambda x: (1.35 + 1.5) * 5.0 * x * (6000.0 - x) / 2.0,
                                                    "reparties": [(0.0, 6000.0, (1.35 + 1.5) * 5.0, 150.0)], "appuis": ("encastre", "fourche")}}})
    c("(C1) un appui « encastre » en torsion (appuis.detail) → le tronçon (encastré, fourche) et M_cr = l'appel direct du solveur avec ENCASTRE ; "
      "l'hypothèse le dit", Dn["troncon"]["appuis"] == ["encastre", "fourche"] and proche(Dn["M_cr"], dir_["grandeurs"]["deversement"]["M_cr"], 1e-6)
      and any("appui A encastré en torsion" in h_ for h_ in ren["methodes"]["ec3"]["hypotheses"]), (Dn["troncon"], Dn["M_cr"]))
    rss = mo.verifier(barre(maintiens=[{"x": 3.0}], appuis={"mode": "poses", "ss": None, "c": 0.0, "detail": [{"ss": 50.0}, {"ss": 150.0}]}))
    lx = {L["nom"]: L for L in rss["ame"]["lieux"]}
    a300 = am_.ame_de(s3)
    c("(C1) deux s_s différents (appuis.detail) → deux F_Rd, chacune celle de son appui (type (c), contact non établi)",
      lx["Appui A"]["ss"] == 50.0 and lx["Appui B"]["ss"] == 150.0
      and proche(lx["Appui A"]["sans"]["F_Rd"], am_.resistance(a300, 235.0, P0, 50.0, "c", 0.0)["FRd"] / 1e3, 1e-9)
      and proche(lx["Appui B"]["sans"]["F_Rd"], am_.resistance(a300, 235.0, P0, 150.0, "c", 0.0)["FRd"] / 1e3, 1e-9)
      and lx["Appui A"]["sans"]["F_Rd"] != lx["Appui B"]["sans"]["F_Rd"], {k: (L["ss"], L["sans"]["F_Rd"]) for k, L in lx.items()})
    # ---- 10. N par tronçon : un poteau chargé à mi-hauteur
    rp = mo.verifier(barre(profil="HEB 200", maintiens=[{"x": 3.0}], poids_propre=False,
                           cas=[{"nom": "G", "nature": "permanent", "N_troncons": [{"x2": 3.0, "N": 300.0}, {"x2": 6.0, "N": 100.0}],
                                 "charges": [q(1.0, 0.0, 6.0)]}]))
    ep = rp["methodes"]["ec3"]
    c("(C1) N par tronçon (un poteau chargé à mi-hauteur : 300 kN en bas, 100 kN en haut) : chaque section à SON N (la section de l'appui A "
      "à 1,35 × 300 kN, celle du haut à 1,35 × 100 kN) ; le flambement au plus grand N (1,35 × 300 kN, prudent, À VÉRIFIER)",
      proche(vf(ep, "E-N")["valeur"], 405.0) and proche(vf(ep, "E-Nb-z")["valeur"], 405.0) and proche(vf(ep, "E-Nb-y")["valeur"], 405.0)
      and rp["methodes"]["historique"]["grandeurs"]["P"] == 300e3, (vf(ep, "E-N"), vf(ep, "E-Nb-z")["valeur"]))
    Cp = st.Combinaison("x", st.resoudre(EN.normaliser(barre(poids_propre=False)), [{"nom": "G", "charges": []}]), [1.35],
                        [[(3.0, 300.0), (6.0, 100.0)]])
    c("(C1) … la combinaison lit N(x) : 405 kN sous 3 m, 135 kN au-dessus, et les deux côtés à 3 m", proche(Cp.N_en(1.0), 405.0) and proche(Cp.N_en(5.0), 135.0)
      and proche(Cp.N_en(3.0, False), 405.0) and proche(Cp.N_en(3.0, True), 135.0) and proche(Cp.N, 405.0) and len(st.cotes_n(Cp, 3.0)) == 2,
      (Cp.N_en(1.0), Cp.N_en(5.0), Cp.N))
    # (contre-vérification du lot C) la méthode ELS vérifie chaque section à SON N : un tirant dont la traction varie
    def tirant(**k_):
        r_ = mo.verifier(barre(profil="HEB 200", poids_propre=False, maintiens=[{"x": 3.0}],
                               cas=[dict({"nom": "G", "nature": "permanent", "charges": [q(20.0, 0.0, 6.0)]}, **k_)]))
        return vf(r_["methodes"]["historique"], "H-SIGMA")["taux"], vf(r_["methodes"]["ec3"], "E-NM")["taux"]
    tv = {k_: tirant(**v_) for k_, v_ in (("300-100", {"N_troncons": [{"x2": 3.0, "N": -300.0}, {"x2": 6.0, "N": -100.0}]}),
                                          ("100-300", {"N_troncons": [{"x2": 3.0, "N": -100.0}, {"x2": 6.0, "N": -300.0}]}),
                                          ("300", {"N": -300.0}), ("100", {"N": -100.0}))}
    c("(C1) N par tronçon, méthode ELS : un TIRANT (HEB 200, 6 m, q = 20 kN/m, maintien à 3 m ; −300 kN jusqu'à 3 m, −100 kN au-delà, et "
      "l'inverse) — la section à 3 m, où M est maximal, est vérifiée à −300 kN : H-SIGMA 1,517 dans les deux sens, comme sous −300 kN constant "
      "(et non 1,353, celui de −100 kN : le plus grand N algébrique) ; l'Eurocode 3 lisait déjà N(x) (E-NM 0,913)",
      abs(tv["300-100"][0] - 1.517) <= 0.001 and proche(tv["300-100"][0], tv["300"][0]) and proche(tv["100-300"][0], tv["300"][0])
      and abs(tv["100"][0] - 1.353) <= 0.001 and abs(tv["300-100"][1] - 0.913) <= 0.001 and proche(tv["300-100"][1], tv["100-300"][1]), tv)
    # ---- 11. mode d'introduction d'une ponctuelle
    rb_ = mo.verifier(barre(appuis={"mode": "ame", "ss": None, "c": None}, maintiens=[{"x": 3.0}], poids_propre=False,
                            cas=[{"nom": "G", "nature": "permanent", "charges": [dict(P_(50.0, 3.0), ss=100.0, introduction="b")]}]))
    Lb = rb_["ame"]["lieux"][0]
    rB = am_.resistance(a300, 235.0, P0, 100.0, "b")
    c("(C1) mode d'introduction DÉCLARÉ (b) d'une ponctuelle : appliqué tel quel — k_F = 3,5 + 2·(h_w/a)² = 3,5 (a → ∞), F_Rd du type (b)",
      Lb["type"] == "b" and abs(rB["kF"] - 3.5) < 1e-12 and proche(Lb["sans"]["F_Rd"], rB["FRd"] / 1e3, 1e-9), (Lb["type"], Lb["sans"]["F_Rd"], rB.get("kF")))
    # ---- 13. débords (porte-à-faux aux rives) et 14. origine des longueurs
    bd = barre(debords=[1.5, 0.0], poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 6.0), P_(10.0, 0.0)]}])
    rd = mo.verifier(bd)
    sold = PO.resoudre("appuis", [6.0], [q(5.0, 0.0, 6.0), P_(10.0, 0.0)], debords=(1.5, 0.0))
    c("(C1) débords : la barre de 7,5 m (débord 1,5 m + portée 6 m) — réactions et moment de la barre = rdm/poutres (débords passés), le "
      "moment d'appui vérifié ; le débord est un tronçon à bout libre",
      rd["statique"]["L"] == 7.5 and [(a_["x"], a_["R"]) for a_ in rd["statique"]["cas"][0]["reactions"]] == [(a_["x"], a_["R"]) for a_ in sold.appuis]
      and proche(vf(rd["methodes"]["ec3"], "E-My")["valeur"], 1.35 * max(abs(sold.extremes["M_max"][0]), abs(sold.extremes["M_min"][0])), 1e-6)
      and rd["statique"]["troncons"][0]["appuis"] == ["libre", "fourche"], (rd["statique"]["cas"][0]["reactions"], rd["statique"]["troncons"]))
    Ls = {k: mo.verifier(b_)["longueurs"] for k, b_ in (
        ("console", barre(modele="console", travees=[3.0], cas=[{"nom": "G", "nature": "permanent", "N": 50.0, "charges": [P_(5.0, 3.0)]}])),
        ("debord", barre(travees=[4.0], debords=[0.0, 2.5], cas=[{"nom": "G", "nature": "permanent", "N": 50.0, "charges": [q(5.0, 0.0, 4.0)]}])),
        ("troncon", barre(maintiens=[{"x": 2.0}])), ("saisie", barre(flambement={"y": {"L": 4.5}, "z": {"L": 2.0}})))}
    # (contre-vérification du lot C, le harnais a trouvé : il figeait 2,1 × 2,5 = 5,25 m, NON CONSERVATIF — l'appui n'est pas un
    #  encastrement ; la longueur exacte, celle de l'équation caractéristique, est 7,894 m : N_cr surestimé 2,26 fois)
    c("(C1) longueurs de flambement et leur ORIGINE : console de 3 m → 2,1 × 3 = 6,3 m sur les deux axes (« console ») ; débord de 2,5 m d'une "
      "portée de 4 m → 7,895 m sur les deux axes, la barre entière (« debord », Euler : exacte 7,894 m, arrondie au mm supérieur) ; un maintien "
      "complet → « troncon » ; saisie → « saisie » ; une portée seule → « portee »",
      [(Ls["console"][a_]["L"], Ls["console"][a_]["origine"]) for a_ in "yz"] == [(6.3, "console")] * 2
      and [(Ls["debord"][a_]["L"], Ls["debord"][a_]["origine"]) for a_ in "yz"] == [(7.895, "debord")] * 2
      and (Ls["troncon"]["y"]["origine"], Ls["troncon"]["z"]["origine"], Ls["troncon"]["z"]["L"]) == ("portee", "troncon", 4.0)
      and (Ls["saisie"]["y"]["origine"], Ls["saisie"]["z"]["origine"]) == ("saisie", "saisie"), Ls)
    bdb = EN.normaliser(barre(travees=[4.0], debords=[0.0, 2.5], cas=[{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 4.0)]}]))
    trd = st.troncons(bdb, s3)
    lib = mo._libres(bdb, trd)
    c("(C1) méthode ELS, le tronçon du débord (4 à 6,5 m, bout libre) : L_d = 7,895 m, la longueur de flambement d'axe z de la barre entière "
      "(et non 2,1 × 2,5 = 5,25 m : contre-vérification du lot C), hors domaine, À VÉRIFIER ; la travée garde ses deux appuis",
      [(t_["x1"], t_["x2"], t_["appuis"]) for t_ in trd] == [(0.0, 4.0, ("fourche", "fourche")), (4.0, 6.5, ("fourche", "libre"))] and lib == {1: 7.895}
      and mo._Lc_historique(trd[1], 5.0, "gd", -1.0, lib[1]) == [{"x1": 4.0, "x2": 6.5, "semelle": "bas", "L_d": 7.895}], (trd, lib))
    # ---- (contre-vérification du lot C) un débord : la barre ENTIÈRE flambe, l'appui n'est pas un encastrement
    lcr = {k_: _lcr_debord(*k_) for k_ in ((4.0, 2.5), (6.0, 1.5))}
    eu = {(4.0, 2.5): st.longueur_euler(6.5, (0.0, 4.0)), (6.0, 1.5): st.longueur_euler(7.5, (1.5, 7.5))}
    c("(C1) le flambement d'Euler de la barre entière (statique.longueur_euler) = l'équation caractéristique d'une travée articulée et de son "
      "débord libre, sin k(L+a) = sin kL·sin ka/(kL) : 4 m + 2,5 m → 7,894 m ; 6 m + 1,5 m → 7,910 m (≥ l'exacte, à 1 mm) ; une travée seule → L ; "
      "deux travées égales de 5 m → 5 m",
      all(0.0 <= eu[k_] - lcr[k_] <= 0.001 for k_ in lcr) and abs(lcr[(4.0, 2.5)] - 7.894) < 5e-4 and abs(lcr[(6.0, 1.5)] - 7.910) < 5e-4
      and st.longueur_euler(6.0, (0.0, 6.0)) == 6.0 and st.longueur_euler(10.0, (0.0, 5.0, 10.0)) == 5.0, (eu, lcr))
    # (lot DH, étape 2 : le harnais SUIT la décision du 17/12/2026 — H-EQ ne se lit plus à une racine de V, où elle recopiait H-SIGMA.
    #  Sous la seule charge répartie, la H-EQ retenue devenait celle du débord, hors domaine par elle-même : le verdict n'avait plus
    #  besoin du chemin du tronçon libre, et la mutation « le hors domaine perdu » ne rougissait plus. Une ponctuelle de 5 kN en 1 m
    #  garde H-EQ sur la travée, à une section cisaillée ; AUCUNE ligne retenue n'est hors domaine : le verdict ne vient que du débord)
    rdb = mo.verifier(barre(travees=[4.0], debords=[0.0, 2.5], cas=[{"nom": "G", "nature": "permanent", "N": 50.0,
                                                                      "charges": [q(5.0, 0.0, 4.0), P_(5.0, 1.0)]}]))
    hdb = rdb["methodes"]["historique"]
    dits = [a_ for m_ in rdb["methodes"].values() for a_ in m_["alertes"] if a_["message"] == mo.MOT_DEBORD]
    c("(C1) débord de 2,5 m sous N = 50 kN : l'alerte du débord dite UNE fois (méthode ELS) ; le tronçon du débord hors domaine garde le verdict "
      "ELS « hors domaine » quand la travée gouverne le déversement (H-DEV retenu sur 0–4 m) et qu'aucune ligne retenue n'est hors domaine "
      "(H-EQ retenue sur la travée, en x = 1 m)",
      len(dits) == 1 and dits[0] in hdb["alertes"] and hdb["statut"] == RE.HORS_DOMAINE and vf(hdb, "H-DEV")["troncon"] == [0.0, 4.0]
      and vf(hdb, "H-DEV")["statut"] == RE.OK and vf(hdb, "H-EQ")["troncon"] == [0.0, 4.0] and vf(hdb, "H-EQ")["x"] == 1.0
      and all(v_["statut"] == RE.OK for v_ in hdb["verifications"]),
      (len(dits), hdb["statut"], vf(hdb, "H-DEV")["troncon"], vf(hdb, "H-DEV")["statut"], vf(hdb, "H-EQ")["troncon"], vf(hdb, "H-EQ")["x"],
       [(v_["id"], v_["statut"]) for v_ in hdb["verifications"]]))
    rpb = mo.verifier(barre(debords=[1.5, 0.0], cas=[{"nom": "G", "nature": "permanent", "charges": [P_(5.0, 0.0)]}]))
    c("(C1) débord gauche de 1,5 m, P en bout : L_cr = 7,910 m (la barre entière, et non la portée 6 m), verdict ELS jamais « ok » (le tronçon "
      "du débord, 0–1,5 m, est hors domaine)",
      rpb["longueurs"]["y"]["L"] == 7.91 and rpb["longueurs"]["z"]["origine"] == "debord" and rpb["methodes"]["historique"]["statut"] != RE.OK,
      (rpb["longueurs"], rpb["methodes"]["historique"]["statut"]))
    # ---- (intégration du lot C, revue C8 : NON CONSERVATIF) une barre à débord gauche se charge jusqu'au bout de sa travée
    try:
        rq = mo.verifier(barre(debords=[0.5, 0.0], poids_propre=False, maintiens=[{"x": 6.5}], points=[6.25],
                               cas=[{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [q(10.0, 0.0, 6.5)],
                                     "N_troncons": [{"x2": 3.0, "N": 10.0}, {"x2": 6.5, "N": 20.0}]}]))
    except Exception as e:  # noqa: BLE001 — un refus (ou le refus d'un module muté) fait rougir le contrôle
        rq = {"refus": str(e)}
    sq = PO.resoudre("appuis", [6.0], [q(10.0, 0.0, 6.5)], debords=(0.5, 0.0))
    c("(intégration C) débord gauche 0,5 m + portée 6 m : q = 10 kN/m de 0 à 6,5 m (le bout de la travée), un maintien et une fin de N "
      "à 6,5 m, un point à 6,25 m — acceptés (la barre va jusqu'à g + Σ portées + d, et non Σ portées : la fin de la travée restait sans "
      "charge) ; réactions et M_max = rdm/poutres",
      "refus" not in rq and rq["statique"]["L"] == 6.5
      and [(a_["x"], a_["R"]) for a_ in rq["statique"]["cas"][0]["reactions"]] == [(a_["x"], a_["R"]) for a_ in sq.appuis]
      and proche(max(abs(sq.extremes["M_max"][0]), abs(sq.extremes["M_min"][0])) * 1.35, vf(rq["methodes"]["ec3"], "E-My")["valeur"], 1e-6),
      rq.get("refus") or rq["statique"]["cas"][0]["reactions"])
    # ---- 9. PRS chargés depuis leurs charges
    def prs10(p, niv, **k):
        return mo.verifier(_prs_barre(p, nuance="S355", travees=[10.0], poids_propre=False, niveau=niv,
                                      cas=[dict({"nom": "G", "nature": "permanent", "charges": [q(20.0, 0.0, 10.0)]}, **k)]))
    pb_h, pb_b, pa_h = prs10(PRS_B, "haut"), prs10(PRS_B, "bas"), prs10(PRS_A, "haut")
    sB = mo.section_de(pb_h["barre"])
    Dh, Db, Da = (x["methodes"]["ec3"]["grandeurs"]["deversement"] for x in (pb_h, pb_b, pa_h))
    c("(C1) PRS-B 10 m depuis ses charges : q sur la semelle haute, z_g = +145,286 mm, M_cr 1 086,25 kN·m, M_b,Rd 617,55 ; sous la semelle basse, "
      "z_g = −454,714 mm, M_cr 1 803,30 ; PRS-A sur la semelle haute : 1 191,42 et 797,39 (brief § 11.8, à 0,01)",
      abs(SE.cote(sB, "haut") - 145.286) < 1e-3 and abs(SE.cote(sB, "bas") + 454.714) < 1e-3 and abs(Dh["M_cr"] / 1e6 - 1086.25) <= 0.01
      and abs(Dh["M_b_Rd"] / 1e6 - 617.55) <= 0.01 and abs(Db["M_cr"] / 1e6 - 1803.30) <= 0.01 and abs(Da["M_cr"] / 1e6 - 1191.42) <= 0.01
      and abs(Da["M_b_Rd"] / 1e6 - 797.39) <= 0.01, (Dh["M_cr"] / 1e6, Dh["M_b_Rd"] / 1e6, Db["M_cr"] / 1e6, Da["M_cr"] / 1e6, Da["M_b_Rd"] / 1e6))
    pm = mo.verifier(_prs_barre(PRS_B, nuance="S355", travees=[10.0], poids_propre=True, niveau="haut",
                                cas=[{"nom": "G", "nature": "permanent", "charges": [q(20.0, 0.0, 10.0)]}]))
    mb_h, mb_m = (vf(x["methodes"]["ec3"], "E-Mb")["messages"] for x in (pb_h, pm))
    fh, fm = (x["methodes"]["ec3"]["grandeurs"]["deversement"]["mcr"]["formule"]["troncons"][0] for x in (pb_h, pm))
    c("(C1, mise à jour 1 : le harnais suit) PRS : le contrôle (E.1) de l'annexe E ANB est devenu la formule de la DÉCISION n° 12 — une "
      "charge sur la semelle haute : z_g = +145,286 mm ; la même avec le poids propre au centre de gravité (deux hauteurs) : z_g PONDÉRÉ par la "
      "part de chaque charge dans M, entre les deux ; chacune dite sur sa ligne « Formule, … » ; l'ancienne ligne « Contrôle (E.1) » n'est plus "
      "écrite",
      abs(fh["z_g"] - 145.286) < 1e-3 and 0.0 < fm["z_g"] < fh["z_g"] - 1.0
      and all(any(m_.startswith("Formule, tronçon 0,00 à 10,00 m, charge répartie : ") for m_ in x) for x in (mb_h, mb_m))
      and not any(m_.startswith("Contrôle (E.1)") for m_ in mb_h + mb_m), (fh.get("z_g"), fm.get("z_g"), mb_h[:2], mb_m[:2]))
    pt = prs10(PRS_B, "haut", N=-6000.0)
    c("(C1) PRS-B TENDU (N/A dépasse la compression de flexion de la semelle haute) : aucune semelle comprimée — la semelle comprimée suit le "
      "signe de M (prudent), et c'est dit (À VÉRIFIER : le plan attendait la semelle basse, que σ_x ne comprime pas non plus)",
      mo.semelle_comprimee(sB, -1.35 * 6000.0, 1.35 * 20.0 * 100 / 8) == ("haut", False) and mo.MOT_SEMELLE_TRACTION in pt["methodes"]["ec3"]["hypotheses"]
      and mo.semelle_comprimee(sB, 0.0, -100.0) == ("bas", True) and mo.semelle_comprimee(sB, 3000.0, 50.0) == ("haut", True),
      pt["methodes"]["ec3"]["hypotheses"][-3:])
    pc = mo.verifier(_prs_barre(PRS_B, nuance="S355", modele="continue", travees=[8.0, 8.0], poids_propre=False, niveau="haut",
                                cas=[{"nom": "G", "nature": "permanent", "charges": [q(20.0, 0.0, 16.0)]}]))
    hdv = pc["methodes"]["historique"]["grandeurs"]["deversement"]
    c("(C1) continue de PRS monosymétrique : sur l'appui intermédiaire la semelle BASSE est comprimée — b₂ = 200, t₂ = 30 à l'ELS ; ψ_f et z_j de "
      "la semelle basse à l'Eurocode 3",
      hdv["semelle"] == "bas" and hdv["b"] == 200.0 and hdv["tf"] == 30.0
      and any(h_.startswith("PRS monosymétrique, semelle basse comprimée : ψ_f = ") for h_ in pc["methodes"]["ec3"]["hypotheses"]),
      (hdv.get("semelle"), [h_ for h_ in pc["methodes"]["ec3"]["hypotheses"] if "comprimée" in h_][:2]))
    prc = {n: mo.verifier(_prsc(n)) for n in (7, 8, 9, 18)}
    env_h = prc[8]["statique"]["enveloppes"]["historique"]
    M_els = max(env_h["M_max"])
    dv8, dv18 = vf(prc[8]["methodes"]["historique"], "H-DEV"), vf(prc[18]["methodes"]["historique"], "H-DEV")
    c("(C1) PRS-C depuis ses charges, méthode ELS : M = 2 853,66 kN·m (le bureau, 78,5 kN/m³ : 2 852,98, +0,02 %, règle 7), σ = 117,11 N/mm² ; "
      "8 maintiens σ_adm,d 89,68 (ne passe pas) ; 18 maintiens 118,3 (passe, hors domaine : semelles différentes)",
      abs(M_els - 2853.66) <= 0.01 and abs(dv8["valeur"] - 117.11) <= 0.01 and abs(dv8["limite"] - 89.68) <= 0.01 and dv8["statut"] == RE.NOK
      and abs(dv18["limite"] - 118.3) <= 0.05 and dv18["statut"] == RE.HORS_DOMAINE, (M_els, dv8["valeur"], dv8["limite"], dv18["limite"], dv18["statut"]))
    tc = {n: vf(prc[n]["methodes"]["ec3"], "E-Mb") for n in (7, 8, 9)}
    c("(C1) PRS-C depuis ses charges, Eurocode 3 : M_Ed 4 200,2 kN·m (le bureau : 4 199,4 ; +0,02 %, règle 7 — 78,6 contre 78,5 kN/m³) ; "
      "7 maintiens 1,007 ; 8 → M_cr ≈ 28 279 kN·m (+0,06 %) et 0,967 ; 9 → 0,937",
      all(abs(tc[n]["valeur"] / 4199.4 - 1.0) < 0.0003 for n in tc) and abs(tc[7]["taux"] - 1.007) <= 0.001 and abs(tc[8]["taux"] - 0.967) <= 0.001
      and abs(tc[9]["taux"] - 0.937) <= 0.001 and abs(prc[8]["methodes"]["ec3"]["grandeurs"]["deversement"]["M_cr"] / 1e6 / 28279.0 - 1.0) < 0.001,
      {n: (round(v["valeur"], 2), round(v["taux"], 4)) for n, v in tc.items()})
    return out


def _leve(f, quoi=Exception):
    try:
        f()
    except quoi:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


DOSSIER = os.path.join(RACINE, "acier", "barre")


def _dependants(cible):
    """Les modules du paquet qui emploient ``cible`` (directement ou non), chacun après ce qu'il importe."""
    import re as re_mod
    dep = {}
    for f in sorted(os.listdir(DOSSIER)):
        if f.endswith(".py") and f != "__init__.py":
            src = open(os.path.join(DOSSIER, f), encoding="utf-8").read()
            dep[f[:-3]] = set(re_mod.findall(r"^\s*from \. import (\w+)", src, re_mod.M)) | set(re_mod.findall(r"^\s*from \.(\w+) import", src, re_mod.M))
    touches, change = {cible}, True
    while change:
        change = False
        for k, v in dep.items():
            if k not in touches and v & touches:
                touches.add(k)
                change = True
    touches.discard(cible)
    ordre, faits = [], {cible}
    while touches - set(ordre):
        for k in sorted(touches - set(ordre)):
            if dep[k] & touches <= set(ordre) | faits:
                ordre.append(k)
    return ordre


def _installer(nom, mod):
    import acier.barre as paquet
    sys.modules[f"acier.barre.{nom}"] = mod
    setattr(paquet, nom, mod)
    for k in _dependants(nom):
        if f"acier.barre.{k}" in sys.modules:
            importlib.reload(sys.modules[f"acier.barre.{k}"])


def muter_paquet(fichier, ancien, nouveau, ctl=None):
    """Les contrôles du lot C qui rougissent quand ``ancien`` devient ``nouveau`` dans ``fichier`` (un module du paquet, installé, ceux
    qui l'emploient rechargés, puis remis quoi qu'il arrive) ; None si le texte n'y est pas une seule fois."""
    import types
    chemin = os.path.join(DOSSIER, fichier + ".py")
    src = open(chemin, encoding="utf-8").read()
    if src.count(ancien) != 1:
        return None
    orig = sys.modules[f"acier.barre.{fichier}"]
    mod = types.ModuleType(f"acier.barre.{fichier}")
    mod.__file__, mod.__package__ = chemin, "acier.barre"
    try:
        exec(compile(src.replace(ancien, nouveau), chemin, "exec"), mod.__dict__)
        _installer(fichier, mod)
        return [n for n, ok, _ in (ctl or controles_lot_c)() if not ok]
    except Exception as e:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir aussi
        return [f"exception {type(e).__name__}: {e}"]
    finally:
        _installer(fichier, orig)


MUTATIONS_LOT_C = [
    ("resultat", "lot C — BLOQUE absent de synthese", '    elif any(v["statut"] == BLOQUE for v in verifs):\n        statut = BLOQUE', '    elif False:\n        statut = BLOQUE'),
    ("resultat", "lot C — BLOQUE absent de pire_statut", "GRAVITE = (NOK, BLOQUE, NON_COUVERT, HORS_DOMAINE)\nSTATUTS = GRAVITE + (OK,)",
     "GRAVITE = (NOK, NON_COUVERT, HORS_DOMAINE)\nSTATUTS = GRAVITE + (OK, BLOQUE)"),
    ("resultat", "lot C — un statut inconnu ignoré par la synthèse (une méthode bloquée sortirait « ok »)",
     '    inconnus = sorted({v["statut"] for v in verifs} - set(STATUTS))\n    if inconnus:\n        raise', '    inconnus = []\n    if inconnus:\n        raise'),
    ("moteur", "lot C — le Refus de B2 rétabli (bords d'un PRS non saisis : la méthode ELS refusée avant tout calcul)",
     '        e, h = service, b["historique"]',
     '        if PR.est_prs(s) and s.get("fabrication") is None:\n            raise RE.Refus(PR.MSG_BORDS)\n        e, h = service, b["historique"]'),
    ("historique", "lot C — un verdict bloqué rendu « non couvert »", '            v["statut"] = BLOQUE\n', '            v["statut"] = NON_COUVERT\n'),
    ("historique", "lot C — une classe à fournir rendue « non couvert »", "statut=NON_COUVERT if forme_nc else BLOQUE,", "statut=NON_COUVERT,"),
    ("historique", "lot C — le calcul pour information effacé (taux None)", '            v["statut"] = BLOQUE\n', '            v["statut"], v["taux"] = BLOQUE, None\n'),
    ("ame", "lot C — une décision impossible rendue « non couvert »", "        nc = (RE.BLOQUE if etude[\"bloque\"] else RE.NON_COUVERT) if manque else None",
     "        nc = RE.NON_COUVERT if manque else None"),
    ("ame", "lot C — le lieu d'une décision impossible « non couvert »", "else (RE.BLOQUE if etude[\"bloque\"] else RE.NON_COUVERT) if manque else RE.OK",
     "else RE.NON_COUVERT if manque else RE.OK"),
    ("enveloppe", "lot C — le bilan d'une combinaison range un taux bloqué (« nok » par lui)", 'if v["statut"] in RE.JUGES and rang(v) > b["rang"]:',
     'if rang(v) > b["rang"]:'),
    ("enveloppe", "lot C — le bilan d'une combinaison ignore « bloqué »", 'else RE.BLOQUE if b["bloque"] else RE.NON_COUVERT if b["non_couvert"]',
     'else RE.NON_COUVERT if b["non_couvert"]'),
    # les DÉCISIONS BUREAU : le défaut changé dans la table change le verdict ; le moteur qui ne la lit plus aussi
    ("parametres", "lot C — n° 1 : η₁ plastique par défaut dans la table", '"eta1_ame": {"valeur": "elastique"', '"eta1_ame": {"valeur": "plastique"'),
    ("ame", "lot C — n° 1 : le moteur ne lit plus η₁ dans la table", '                plast = P["eta1_ame"] == "plastique"', "                plast = False"),
    ("parametres", "lot C — n° 2 : contact inconnu pris pour « oui » par défaut", '"contact_inconnu": {"valeur": "non"', '"contact_inconnu": {"valeur": "oui"'),
    ("ec3_ame", "lot C — n° 2 : le moteur ne lit plus le contact dans la table", '(etat == "inconnu" and P["contact_inconnu"] == "oui")', "False"),
    ("parametres", "lot C — n° 4 : § 6.3.2.2 par défaut pour les laminés", '"methode_deversement_lamines": {"valeur": "6.3.2.3"', '"methode_deversement_lamines": {"valeur": "6.3.2.2"'),
    ("ec3_deversement", "lot C — n° 4 : le moteur ne lit plus la méthode des laminés", 'if famille == "lamine" and P["methode_deversement_lamines"] == "6.3.2.2":',
     'if famille == "lamine" and False:'),
    ("parametres", "lot C — n° 10 : tout PRS bisymétrique « soudé équivalent » par défaut", '"prs_soudee_equivalente": {"valeur": False', '"prs_soudee_equivalente": {"valeur": True'),
    ("parametres", "lot C — n° 3 : A − h_w·t_w par défaut", '"avy_lamine": {"valeur": "2btf"', '"avy_lamine": {"valeur": "A_moins_hwtw"'),
    ("parametres", "lot C — une variante hors de la table acceptée", "        if admises is not None and (v not in admises", "        if False and (v not in admises"),
    ("parametres", "lot C — le n° 9 perd son entrée (console)", '"variante": None, "valeurs": ("non_couvert",), "point": 9,', '"variante": None, "valeurs": None, "point": 9,'),
]


# (lot C, C1) chaque règle de la barre chargée, et la mutation qui la retire : celles des fichiers du module chargés depuis leur texte
# (charger), celles d'un autre fichier du paquet installées (muter_paquet) ; controles_c1 rejoué sous chacune
MUTATIONS_C1 = [
    ("statique", "C1 — z_g sans signe (la semelle basse prise pour la haute)", "    return cote_gravite(s) if niv == GRAVITE else SE.cote(s, niv)",
     "    return cote_gravite(s) if niv == GRAVITE else abs(SE.cote(s, niv))"),
    ("statique", "C1 — z_g compté depuis le centre de gravité (et non le centre de cisaillement)", "    return cote_gravite(s) if niv == GRAVITE else SE.cote(s, niv)",
     "    return cote_gravite(s) if niv == GRAVITE else SE.cote(s, niv) + (s.get(\"z_s\") or 0.0)"),
    ("statique", "C1 — le poids propre au niveau de la barre (et non au centre de gravité)", "    return cote_gravite(s) if niv == GRAVITE else SE.cote(s, niv)",
     "    return SE.cote(s, barre[\"niveau\"]) if niv == GRAVITE else SE.cote(s, niv)"),
    ("moteur", "C1 — un seul z_g (la cote de la barre pour toutes les charges)", 'rep, pon = ST.charges_du_troncon(cas, co["facteurs"], tr, zg_de)',
     'rep, pon = ST.charges_du_troncon(cas, co["facteurs"], tr, zg)'),
    ("moteur", "C1 — le message de C_d sur le seul niveau de la barre", 'niveau_els = "haut" if "haut" in niveaux else niveaux[0]', 'niveau_els = b["niveau"]'),
    ("statique", "C1 — les maintiens négligés comptés dans M_cr", '        if pour_mcr and m.get("neglige"):', "        if False:"),
    ("moteur", "C1 — la variante (0,4 ; 0,75) jamais demandée", 'variante = bool(b.get("maintiens")) and len(negliges) == len(b["maintiens"])', "variante = False"),
    ("moteur", "C1 — le type d'ouvrage non transmis à l'Eurocode 3", '"deversement": dev, "ouvrage": b["ouvrage"]}', '"deversement": dev}'),
    ("moteur", "C1 — un tronçon toujours « entre appuis » (la variante admise sur une console, NON CONSERVATIF)",
     '"entre_appuis": round(tr["x1"], 9) in bouts and round(tr["x2"], 9) in bouts,', '"entre_appuis": True,'),
    ("moteur", "C1 — le bout libre d'une console compté comme un appui", "    bouts = set(ST.appuis_x(b))\n", "    bouts = set(ST.appuis_x(b)) | {round(Lt, 9)}\n"),
    ("moteur", "C1 — poids propre imposé : rien dans N pour un poteau", 'return {"N": fN * q * L, "M": fM * q * L * L / 8.0', 'return {"N": 0.0, "M": fM * q * L * L / 8.0'),
    ("moteur", "C1 — interrupteur « dans P » sans effet", '            e["N"] = math.copysign(abs(e["N"]) + f * dans_P["N"], e["N"] or 1.0)', "            pass"),
    ("moteur", "C1 — poids propre imposé : sans γ_G,sup à l'ELU", "    for e, f in ((sv, 1.0), (el, gamma)):", "    for e, f in ((sv, 1.0), (el, 1.0)):"),
    # (contre-vérification du lot C) l'interrupteur « en flexion » : aucun contrôle ne le figeait
    ("moteur", "C1 — interrupteur « en flexion » sans effet", '        if sw.get("M"):', "        if False:"),
    ("moteur", "C1 — interrupteur « en flexion » : V oublié", '            e["Vz"] = math.copysign(abs(e["Vz"]) + f * flexion["V"], e["Vz"] or 1.0)', "            pass"),
    ("statique", "C1 — barre verticale : le poids propre en flexion", '    if position == "verticale":\n        return 1.0, 0.0', '    if position == "verticale":\n        return 0.0, 1.0'),
    ("moteur", "C1 — la courbe imposée non passée à la méthode ELS", 'return {a: dict(axes[a], courbe=b["flambement"][a].get("courbe")) for a in ("y", "z")}',
     'return {a: dict(axes[a]) for a in ("y", "z")}'),
    ("statique", "C1 — les points demandés non vérifiés", '    out = set(pts) | {round(x, 9) for x in barre.get("points") or []}', "    out = set(pts)"),
    ("statique", "C1 — les racines du moment non vérifiées", "    rac = R.points(PO.RACINE_M)\n", "    rac = []\n"),
    ("moteur", "C1 — C_mi,0 : la longueur de toute la barre (et non la travée)", '"L": (tv[1] - tv[0]) * 1e3}', '"L": Lt * 1e3}'),
    ("moteur", "C1 — C_mi,0 : moment constant hors « appuis » (la règle d'avant)", "                if tv is not None and Mmax > EPS:",
     '                if b["modele"] == "appuis" and tv is not None and Mmax > EPS:'),
    ("statique", "C1 — la torsion des appuis ignorée (fourche partout)", '    return MC.ENCASTRE if (d or {}).get("torsion") == "encastre" else MC.FOURCHE',
     "    return MC.FOURCHE"),
    ("statique", "C1 — N par tronçon ignoré (N constant du cas)", '    if nt:\n        return [(t["x2"], t["N"]) for t in nt]', "    if False:\n        return []"),
    ("statique", "C1 — N d'une section : le plus grand de la barre", "        return self._avec_poids(sum(f * _N_en(n, x, droite) for f, n in self.N_cas))",
     "        return self.N"),
    ("moteur", "C1 — méthode ELS : la section vérifiée au seul plus grand N de la barre (une traction plus forte oubliée, NON CONSERVATIF)",
     "    for n in (C.N, C.N_en(x, False), C.N_en(x, True)):", "    for n in (C.N,):"),
    ("statique", "C1 — les débords non passés au formulaire", 'c.get("charges") or [], EI, debords=debords)', 'c.get("charges") or [], EI)'),
    ("entree", "intégration C — charges, maintiens et points bornés à Σ portées (une barre à débord gauche ne se charge pas jusqu'au bout, "
     "NON CONSERVATIF)", "    Lt = ST.longueur(b)\n", '    Lt = sum(b["travees"])\n'),
    ("entree", "intégration C — les débords non passés à la lecture des charges", 'c.get("charges") or [], tuple(b["debords"]))', 'c.get("charges") or [])'),
    ("statique", "C1 — le bout d'un débord pris tenu (fourche)", "    if g > 1e-9 and 0.0 not in tenus:            # le bout d'un débord est libre (un maintien complet l'y tient)\n        tenus[0.0] = MC.LIBRE",
     "    if g > 1e-9 and 0.0 not in tenus:            # le bout d'un débord est libre (un maintien complet l'y tient)\n        tenus[0.0] = MC.FOURCHE"),
    ("moteur", "C1 — débord : la longueur de la barre entière oubliée", '            if Ld is not None and Ld > L + EPS:', "            if False:"),
    # (contre-vérification du lot C) le débord : la barre entière flambe, son hors domaine reste dit
    ("moteur", "C1 — débord : 2,1 × le débord seul (l'appui pris pour un encastrement, NON CONSERVATIF)",
     " + [ST.longueur_euler(round(ST.longueur(b), 9), _tenus(b, trs, a))])", ")"),
    ("moteur", "C1 — débord : L_d de la méthode ELS = 2,1 × le débord", '    Ld = _L_debord(b, trs, "z")\n', "    Ld = round(U_CONSOLE * max(g, d), 9)\n"),
    ("moteur", "C1 — débord : le hors domaine perdu quand la travée gouverne", '        if hors_libre and res["statut"] == RE.OK:', "        if False:"),
    ("moteur", "C1 — débord : l'alerte jamais dite", '    if _debords_libres(b, trs, "y") or _debords_libres(b, trs, "z"):', "    if False:"),
    ("statique", "C1 — Euler : le bout libre pris tenu", "    bloques = {2 * i for i, x in enumerate(noeuds) if any(abs(x - t) <= 1e-9 for t in tt)}",
     "    bloques = {2 * i for i, x in enumerate(noeuds) if any(abs(x - t) <= 1e-9 for t in pts)}"),
    ("statique", "C1 — Euler : l'itération arrêtée au premier pas", "EULER_ITERATIONS = 400 ", "EULER_ITERATIONS = 1 "),
    ("moteur", "C1 — l'origine des longueurs toujours « portee »", '"origine": axes[a]["origine"]}', '"origine": "portee"}'),
    ("moteur", "C1 — la semelle comprimée par le signe de M seul", '    if max(sh, sb) > 0.0:\n        return ("haut" if sh >= sb else "bas"), True\n    return ("haut" if M >= 0.0 else "bas"), False',
     '    return ("haut" if M >= 0.0 else "bas"), True'),
    ("moteur", "C1 — PRS monosymétrique : M_y,Ed jamais retourné (la semelle basse jamais comprimée)", '                if PR.monosymetrique(s) and semelle == "bas":', "                if False:"),
    # (autres fichiers du paquet)
    ("parametres", "C1 — γ_Q = 1,35", '"gamma_Q": {"valeur": 1.50,', '"gamma_Q": {"valeur": 1.35,'),
    ("ame", "C1 — s_s, c et contact appui par appui ignorés", "        if d is not None and cle in d:\n            return d[cle]", "        if False:\n            return d[cle]"),
    ("ame", "C1 — l'âme lit toutes les ponctuelles au niveau de la barre", '            niv = ch.get("niveau") or b["niveau"]\n            if ch["type"] == "P"',
     '            niv = b["niveau"]\n            if ch["type"] == "P"'),
    ("ame", "C1 — le mode d'introduction déclaré ignoré", '        if L.get("genre") == "charge" and (L.get("introduction") or "auto") in INTRODUCTIONS_DECLAREES:', "        if False:"),
    # (mise à jour 1 : le harnais suit) l'ancien contrôle (E.1) ne parle plus quand la formule de la décision n° 12 est dans son domaine ;
    # le z_g de plusieurs hauteurs est désormais PONDÉRÉ par cette formule — c'est lui qu'on mute
    ("ec3_deversement", "MU1 — formule de l'annexe E sous des charges à plusieurs hauteurs : le z_g de la charge, sans pondération",
     "zg = sum(w * z for w, z in zip(parts, cotes)) / total if abs(total) > 0 else cotes[0]", "zg = cotes[0]"),
]


# ------------------------------------------------------------------ 11. la flèche de service, zone par zone (NA8)
# Décisions du propriétaire : le 14/12/2026, « chaque zone est rapportée à sa longueur : la travée à sa portée, la console
# et le débord à 2 × leur longueur » ; le 15/12/2026, « le plus petit L/… » — la zone la plus proche de sa limite. Avant,
# la plus grande |f| de la barre était rapportée à max(plus grande travée, 2 × chaque débord), sans regarder où elle était :
# 6 m + débord droit de 2 m affichait L/574 au lieu de L/383 (NON CONSERVATIF).
# Les attendus : l'ORACLE (outils/oracle_fleche_zones.py — les déplacements en long double et les formules fermées, sans le
# code du moteur), lancé à la main, FIGÉ dans tests/ref_fleche_zones.json et lu ici avec json seulement (ni numpy ni
# scipy). Exacts : la zone (origine, numéro de travée), la combinaison, le signe, L_ref, la longueur, le facteur et
# « portee » ; à 0,1 % : |f| et L/f (le moteur lit le maximum sur sa grille, L_zone/40 : 0,054 % au plus, mesuré) ; x à
# un demi-pas (L_zone/80) ; JAMAIS l'entier du rapport (la grille le décale de ± 1 à ± 2 au-delà de L/1 000).
REF_FLECHE = os.path.join(RACINE, "tests", "ref_fleche_zones.json")
ORACLE_FLECHE = os.path.join(RACINE, "outils", "oracle_fleche_zones.py")
CLES_FLECHE = {"valeur", "x", "combinaison", "rapport", "origine", "travee", "longueur", "facteur", "L_ref", "portee"}
ORIGINES_ORACLE = {"DG": "debord_gauche", "DD": "debord_droit", "K": "console"}        # T1, T2… : « travee »
# (C2) « portee » — la barre n'a qu'UNE longueur de référence, la base du L ne s'écrit pas : nommé, EXACT
PORTEE_FLECHE = {"defaut": True, "C3": True, "C5": True, "CA1": True,
                 "D1q": False, "CI": False, "CIP": False, "K1": False, "D1": False, "DG": False, "DGD": False}
EX_AEQUO_FLECHE = ("C3", "C3S", "C5", "CA1", "DD", "AL")      # des zones ex aequo : la plus à gauche, comme l'oracle
with open(REF_FLECHE, encoding="utf-8") as _f:
    REF_FL = json.load(_f)


def d_un_bloc(b):
    """La barre de l'oracle, ses charges d'exploitation d'UN BLOC : sa règle — chaque cas présent ou absent, en entier (second
    audit, 24/12/2026 : sans cette option, le moteur les place travée par travée ; tests/test_audit2_barres.py)."""
    return dict(b, combinaisons=dict(b.get("combinaisons") or {}, exploitation_bloc=True))


def canon_fleche(d):
    """La forme canonique des résultats figés — celle d'``outils/oracle_fleche_zones.canon``, refaite ici (une suite
    n'importe jamais l'oracle)."""
    return json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def garde_fleche(ref, oracle=None):
    """(C6) Les deux empreintes du fichier figé, recalculées : (celle de l'oracle — ``oracle`` : ses octets, le fichier à
    défaut —, celle de ses résultats sous forme canonique) ; vraies si elles concordent."""
    if oracle is None:
        with open(ORACLE_FLECHE, "rb") as f_:
            oracle = f_.read()
    return (ref["empreinte_oracle_py"] == hashlib.sha256(oracle).hexdigest(),
            ref["empreinte_resultats"] == hashlib.sha256(canon_fleche({"meta": ref["meta"], "cas": ref["cas"]})).hexdigest())


_EXPOSANTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def borne_oracle(texte):
    """(relecture NA8) La précision que l'en-tête de l'oracle ANNONCE — « l'écart aux formules fermées est ≤ 10⁻ⁿ » —, lue
    dans son texte (une suite n'importe jamais l'oracle) ; None si la phrase manque."""
    m_ = re.search(r"l'écart aux formules fermées est ≤ 10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", texte)
    return 10.0 ** -int(m_.group(1).translate(_EXPOSANTS)) if m_ else None


def portee_oracle(o):
    """« portee » lue sur les zones de l'ORACLE : toutes des travées, toutes de la même portée."""
    return all(z["id"].startswith("T") for z in o["zones"]) and len({z["longueur_m"] for z in o["zones"]}) == 1


def ecarts_fleche(nom, o, fl):
    """Les écarts de la flèche que le moteur nomme (``fl``) à l'oracle (``o``) : [(quoi, lu, attendu)]."""
    g = o["gouverne"]
    zid = g["zone"]
    exact = {"cles": CLES_FLECHE, "origine": ORIGINES_ORACLE.get(zid, "travee"), "travee": int(zid[1:]) if zid.startswith("T") else None,
             "combinaison": g["combinaison"], "signe": g["signe"], "facteur": g["facteur"], "portee": portee_oracle(o)}
    lu = {"cles": set(fl), "origine": fl["origine"], "travee": fl["travee"], "combinaison": fl["combinaison"],
          "signe": "+" if fl["valeur"] > 0 else "-", "facteur": fl["facteur"], "portee": fl["portee"]}
    out = [(k, lu[k], v) for k, v in exact.items() if lu[k] != v or (k == "portee" and lu[k] is not v)]
    if nom in PORTEE_FLECHE and fl["portee"] is not PORTEE_FLECHE[nom]:
        out.append(("portee nommée", fl["portee"], PORTEE_FLECHE[nom]))
    for k, v in (("L_ref", g["L_ref_m"]), ("longueur", g["longueur_m"])):
        if fl[k] is None or abs(fl[k] - v) > 1e-12:
            out.append((k, fl[k], v))
    if abs(abs(fl["valeur"]) - g["f_mm_exact"]) > 1e-3 * g["f_mm_exact"]:
        out.append(("|f| à 0,1 %", abs(fl["valeur"]), g["f_mm_exact"]))
    if fl["rapport"] is None or abs(fl["rapport"] - g["rapport"]) > 1e-3 * g["rapport"]:
        out.append(("L/f à 0,1 %", fl["rapport"], g["rapport"]))
    if fl["x"] is None or abs(fl["x"] - g["x_m"]) > g["longueur_m"] / (2 * MO.POINTS_DIAGRAMME) + 1e-9:
        out.append(("x à un demi-pas", fl["x"], g["x_m"]))
    return out


def _travee_avant(b, tr):
    """La travée d'un tronçon selon la définition d'AVANT NA8 (deux appuis consécutifs de ``statique.appuis_x`` autour de
    son milieu ; None pour une console ou un débord) : la référence de C_mi,0, qu'aucune ligne n'a changée."""
    if b["modele"] == "console":
        return None
    ax = ST.appuis_x(b)
    milieu = 0.5 * (tr["x1"] + tr["x2"])
    return next(((u, v) for u, v in zip(ax, ax[1:]) if u - 1e-9 <= milieu <= v + 1e-9), None)


def controles_fleche(M=None, arret=False):
    """Les contrôles de la flèche de service (NA8) sur le moteur ``M["moteur"]`` (une mutation l'a peut-être remplacé) ;
    ``arret`` : rendre dès le premier rouge (les mutations : un rouge suffit)."""
    mo = (M or {}).get("moteur", MO)
    C = []

    def c(nom, cond, info=""):
        C.append((nom, bool(cond), info))

    def rouge():
        return arret and any(not ok for _, ok, _i in C)

    # (C5) la règle de choix, sur des lectures fabriquées (L/f, x, rang de la combinaison, f, son nom, sa zone)
    zg = {"origine": "debord_gauche", "travee": None, "longueur": 2.0, "facteur": 2, "L_ref": 4.0, "portee": False}
    zd, zt = dict(zg, origine="debord_droit"), {"origine": "travee", "travee": 1, "longueur": 6.0, "facteur": 1, "L_ref": 6.0, "portee": False}

    def lecture(r, x, rang, nom, z):
        return (r, x, rang, -z["L_ref"] / r, nom, z)

    def choix(*lus):
        fl = mo._fleche_retenue(list(lus))
        return fl["x"], fl["origine"], fl["combinaison"]

    gauche = lecture(400.0, 0.0, 1, "G + Q", zg)
    # (relecture NA8) deux zones de L_ref DIFFÉRENTES : la travée (L_ref 6 m, |f| = 10 mm, L/600) à gauche, un débord droit de
    # 1,50 m (L_ref 3 m, |f| = 7,9 mm, L/380) — le plus petit L/f gouverne, pas la plus grande |f| ni la plus à gauche
    zd3 = dict(zg, origine="debord_droit", longueur=1.5, L_ref=3.0)
    vus = (choix(lecture(400.0, 10.0, 1, "G + Q", zd), gauche), choix(lecture(400.0 * (1 - 1e-15), 10.0, 1, "G + Q", zd), gauche),
           choix(lecture(400.0 * (1 - 1e-6), 10.0, 1, "G + Q", zd), gauche),
           choix(lecture(600.0, 3.0, 2, "G + Q + S", zt), lecture(600.0, 3.0, 1, "G + Q", zt)),
           choix(lecture(600.0, 3.0, 1, "G + Q", zt), lecture(379.75, 7.5, 1, "G + Q", zd3)))
    c("(C5) la règle de choix, sur des lectures fabriquées : deux L/f égaux → la plus à gauche (la droite lue d'abord) ; la droite plus "
      "petite de 10⁻¹⁵ en relatif (le bruit d'arrondi) → toujours la gauche ; plus petite de 10⁻⁶ (un vrai écart) → la droite ; deux "
      "combinaisons égales au même x → la première ; (relecture NA8) une travée de 6 m à 10 mm (L/600) et un débord de 1,50 m à 7,9 mm "
      "(L/380) → le débord : le plus petit L/f, pas la plus grande |f|",
      vus == ((0.0, "debord_gauche", "G + Q"), (0.0, "debord_gauche", "G + Q"), (10.0, "debord_droit", "G + Q"), (3.0, "travee", "G + Q"),
              (7.5, "debord_droit", "G + Q")), vus)
    vide = mo._fleche_retenue([])
    ax = mo.verifier(barre(poids_propre=False, cas=[{"nom": "G", "nature": "permanent", "N": 50.0, "charges": []},
                                                     {"nom": "Q", "nature": "exploitation_A", "charges": []}]))["statique"]["fleche"]
    c("sans aucune flèche (N seul, sans poids propre : AX) : la valeur 0,0, les neuf autres clés à None — le dictionnaire est complet ; "
      "l'écran et la note n'écrivent rien",
      set(ax) == CLES_FLECHE and ax["valeur"] == 0.0 and all(ax[k] is None for k in CLES_FLECHE - {"valeur"})
      and set(vide) == CLES_FLECHE - {"rapport"} and vide["valeur"] == 0.0, (ax, vide))
    if rouge():
        return C
    # _travee_de lit _zones (une seule définition des zones) : la travée de C_mi,0 est celle d'avant, tronçon par tronçon
    ecarts_tv, n_tv = [], 0
    for nom in ("D1", "DG", "DGD", "DD", "D1q", "C2D", "CID", "K1", "K2P", "C5", "CI", "CIP", "CA1", "PR1", "defaut"):
        b = mo.EN.normaliser(REF_FL["cas"][nom]["barre"])
        s = mo.section_de(b)
        for tr in mo.ST.troncons(b, s) + mo.ST.troncons(b, s, pour_mcr=True):
            n_tv += 1
            if mo._travee_de(b, tr) != _travee_avant(b, tr):
                ecarts_tv.append((nom, tr["x1"], tr["x2"], mo._travee_de(b, tr), _travee_avant(b, tr)))
    c(f"_travee_de lit _zones (une seule définition des zones) : sur {n_tv} tronçons de 15 barres (débords, console, continues), la travée "
      "de C_mi,0 est celle d'avant NA8 (deux appuis autour du milieu ; None pour un débord ou une console)", not ecarts_tv and n_tv >= 40,
      ecarts_tv[:4])
    if rouge():
        return C
    # contre l'oracle, barre par barre
    fautes, pire, lus = [], [0.0, 0.0], {}

    def pct3(e):
        return f"{100 * e:.3f}".replace(".", ",")
    for nom, o in REF_FL["cas"].items():
        fl = mo.verifier(d_un_bloc(o["barre"]))["statique"]["fleche"]
        lus[nom] = fl
        e_ = ecarts_fleche(nom, o, fl)
        if e_:
            fautes.append((nom, e_[:3]))
            if arret:
                break
        g = o["gouverne"]
        pire = [max(pire[0], abs(abs(fl["valeur"]) - g["f_mm_exact"]) / g["f_mm_exact"]), max(pire[1], abs(fl["rapport"] - g["rapport"]) / g["rapport"])]
    c(f"contre l'oracle ({len(REF_FL['cas'])} barres : défaut, consoles, débords d'un côté ou des deux, débords courts, continues égales ou "
      f"inégales, à débord, charges ponctuelles) : la zone, la combinaison, le signe, L_ref, la longueur, le facteur, les dix clés et "
      f"« portee » exacts ; |f| et L/f à 0,1 % (au plus {pct3(pire[0])} % et {pct3(pire[1])} %) ; x à un demi-pas de sa zone",
      not fautes and len(lus) == len(REF_FL["cas"]) == 35, fautes[:3])
    if rouge():
        return C
    d1, dg = lus["D1"], lus["DG"]
    c("le défaut d'avant corrigé : 6 m + débord droit de 2 m — L/574 (la plus grande |f|, rapportée à 6 m) devient L/383, le bout du "
      "débord rapporté à 2 × 2,00 m ; débord gauche de 1,50 m — L/602 (la travée) devient L/379, le bout du débord (le plus petit L/f)",
      d1["origine"] == "debord_droit" and d1["L_ref"] == 4.0 and round(d1["rapport"]) == 383 and round(REF_FL["cas"]["D1"]["regle_d_avant"]["rapport"]) == 574
      and dg["origine"] == "debord_gauche" and dg["L_ref"] == 3.0 and round(dg["rapport"]) == 379
      and round(REF_FL["cas"]["DG"]["regle_d_avant"]["rapport"]) == 602, (d1, dg))
    c("(C2) « portee » EXACT : vrai pour la barre neuve, C3, C5, CA1 (une seule longueur de référence : pas de base) ; faux pour D1q, CI, "
      "CIP, K1, D1, DG, DGD", all(lus[k]["portee"] is v for k, v in PORTEE_FLECHE.items()),
      {k: lus[k]["portee"] for k in PORTEE_FLECHE})
    c("les ex aequo (C3, C3S, C5, CA1, DD, AL : deux zones au même L/f) : la plus à gauche, comme l'oracle — le x d'une barre symétrique "
      "ne dépend plus du bruit d'arrondi (CA1 rendait 7,88 m, puis 2,13 m sur la grille ; il rend la racine exacte de la rotation, "
      "x = 5·(1 + √33)/16 = 2,107675827 m : deux travées égales sous charges uniformes, lot DH, K7.1)",
      all(REF_FL["cas"][k]["gouverne"]["ex_aequo"] and lus[k]["x"] < min(e_["x_m"] for e_ in REF_FL["cas"][k]["gouverne"]["ex_aequo"])
          for k in EX_AEQUO_FLECHE) and abs(lus["CA1"]["x"] - 5.0 * (1.0 + math.sqrt(33.0)) / 16.0) <= 1e-9,
      {k: lus[k]["x"] for k in EX_AEQUO_FLECHE})
    return C


MUTATIONS_FLECHE = [
    ("moteur", "NA8 — la règle d'avant rétablie (la plus grande |f|, rapportée à max(travée, 2 × débord) : D1 rend L/574, NON CONSERVATIF)",
     "        fleche = _fleche_retenue(lus)                            # le plus petit L/f, chaque zone à sa longueur\n",
     "        fleche = _fleche_retenue([max(lus, key=lambda c: abs(c[3]))] if lus else [])\n"
     "        fleche[\"L_ref\"] = max([max(b[\"travees\"]) * (2.0 if b[\"modele\"] == \"console\" else 1.0)]\n"
     "                              + [2.0 * x for x in (b.get(\"debords\") or (0.0, 0.0))[:2] if x > EPS]) if lus else None\n"),
    # (lot DH, K6.0 : le facteur vit dans rdm/poutres.py, importé par le moteur — la mutation y est posée ; charger le relie)
    ("poutres", "NA8 — le facteur 2 oublié (une console, un débord rapportés à une fois leur longueur)", "FACTEUR_BOUT_LIBRE = 2 ", "FACTEUR_BOUT_LIBRE = 1 "),
    ("moteur", "NA8 — la plus grande |f| au lieu du plus petit L/f (chaque zone à sa longueur)",
     "    r_min = min(c[0] for c in lus)\n    _, x, _, f, nom, z = min((c for c in lus if c[0] <= r_min * (1.0 + EGALITE_FLECHE)), key=lambda c: (c[1], c[2]))",
     "    _, x, _, f, nom, z = max(lus, key=lambda c: abs(c[3]))"),
    ("moteur", "NA8 — (relecture) la plus grande |f|, la règle d'égalité gardée (la plus à gauche, puis la première combinaison)",
     "    r_min = min(c[0] for c in lus)\n    _, x, _, f, nom, z = min((c for c in lus if c[0] <= r_min * (1.0 + EGALITE_FLECHE)), key=lambda c: (c[1], c[2]))",
     "    f_max = max(abs(c[3]) for c in lus)\n"
     "    _, x, _, f, nom, z = min((c for c in lus if abs(c[3]) >= f_max * (1.0 - EGALITE_FLECHE)), key=lambda c: (c[1], c[2]))"),
    ("moteur", "NA8 — ex aequo : la plus à droite", "key=lambda c: (c[1], c[2]))", "key=lambda c: (-c[1], c[2]))"),
    ("moteur", "NA8 — ex aequo : la dernière combinaison", "key=lambda c: (c[1], c[2]))", "key=lambda c: (c[1], -c[2]))"),
    ("moteur", "NA8 — ex aequo sans règle (le premier plus petit L/f lu : le bruit décide)",
     "min((c for c in lus if c[0] <= r_min * (1.0 + EGALITE_FLECHE)), key=lambda c: (c[1], c[2]))", "min(lus, key=lambda c: c[0])"),
    ("moteur", "NA8 — l'égalité stricte (EGALITE_FLECHE = 0 : le bruit d'arrondi décide)", "EGALITE_FLECHE = 1e-9 ", "EGALITE_FLECHE = 0.0 "),
    ("moteur", "NA8 — l'égalité trop large (EGALITE_FLECHE = 10⁻² : un vrai écart pris pour une égalité)", "EGALITE_FLECHE = 1e-9 ", "EGALITE_FLECHE = 1e-2 "),
    ("moteur", "NA8 — des travées inégales nommées « portee » (la base perdue)",
     'portee = len(set(b["travees"])) == 1 and g <= EPS and d <= EPS', "portee = g <= EPS and d <= EPS"),
    ("moteur", "NA8 — la portée sans regarder les débords (D1q : la base perdue d'une travée à débord)",
     'portee = len(set(b["travees"])) == 1 and g <= EPS and d <= EPS', 'portee = len(set(b["travees"])) == 1'),
    # (lot DH, K7.1 : une lecture par zone, sa plus grande |f| exacte — la flèche nulle est celle d'une zone entière)
    ("moteur", "NA8 — une flèche nulle comptée (une zone sans flèche : division par zéro)",
     "                if f:                                            # (nulle sur toute la zone : rien à rapporter)",
     "                if f is not None:"),
    ("moteur", "NA8 — C_mi,0 : un débord pris pour une travée (_travee_de)",
     'return (z["x1"], z["x2"]) if z is not None and z["origine"] == "travee" else None', 'return (z["x1"], z["x2"]) if z is not None else None'),
    ("moteur", "NA8 — le débord gauche oublié des zones (ses points rapportés à la travée)",
     '"facteur": FACTEUR_BOUT_LIBRE}] if g > EPS else []', '"facteur": FACTEUR_BOUT_LIBRE}] if False else []'),
]


def main():
    print("== 1 à 5. les combinaisons, la statique, R2, l'enveloppe, les efforts imposés")
    for nom, ok, info in controles():
        chk(nom, ok, info)

    print("== 6. la sortie")
    faux, n = [], 0
    cas = [barre(**R2), barre(**CONTINUE), barre(profil="HEB 200", travees=[4.0], cas=[{"nom": "G", "nature": "permanent", "N": 300.0, "charges": [q(5.0, 0.0, 4.0)]},
                                                                                       {"nom": "Q", "nature": "exploitation_A", "N": 200.0, "charges": [q(4.0, 0.0, 4.0)]},
                                                                                       {"nom": "S", "nature": "neige", "charges": [P_(10.0, 1.0)]}]),
           barre(profil="IPE 240", modele="console", travees=[2.0], cas=[{"nom": "G", "nature": "permanent", "charges": [P_(8.0, 2.0), {"type": "tri", "v": 4.0, "a": 0.0, "b": 2.0}]}]),
           barre(profil="HEB 200", mode="efforts", efforts={"service": {"N": 300.0, "My": 20.0, "Mz": 5.0, "Vz": 30.0}, "elu": {"N": 420.0, "My": 28.0, "Mz": 7.0, "Vz": 42.0}},
                 flambement={"y": {"L": 5.0}, "z": {"L": 5.0}}),
           barre(profil="RHS 200x100x6.3", nuance="S355", maintiens=[{"x": 2.5, "genre": "complet"}])]
    for b in cas:
        r = MO.verifier(b)
        json.dumps(r, allow_nan=False)
        for m, x in r["methodes"].items():
            cles = [f["cle"] for f in x["calcul"]]
            if len(cles) != len(set(cles)):
                faux.append((b["profil"], m, "clé répétée"))
            for f in x["calcul"]:
                n += 1
                if f["gabarit"] not in FO.GABARITS or not proche(FO.evaluer(f), f["resultat"]):
                    faux.append((b["profil"], m, f["cle"]))
            for v in x["verifications"]:
                if any(k not in set(cles) for k in v["formules"]):
                    faux.append((b["profil"], m, v["id"], "formules absentes"))
                if r["statique"] is not None and (v["combinaison"] is None or (v["x"] is None and v["troncon"] is None)):
                    faux.append((b["profil"], m, v["id"], "sans combinaison ni lieu"))
    chk(f"six barres (deux appuis, continue, poteau-poutre à trois cas, console, efforts imposés, tube) : JSON strict ; {n} formules recalculées par "
        "leur gabarit, clés uniques ; chaque vérification d'une barre chargée dit sa combinaison et son lieu", n > 250 and not faux, faux[:4])
    Ls = [MO.verifier(barre(**k))["longueurs"] for k in (dict(), dict(maintiens=[{"x": 2.0, "genre": "complet"}]),
                                                           dict(modele="console", travees=[2.0], cas=[{"nom": "G", "nature": "permanent", "charges": [P_(5.0, 2.0)]}]),
                                                           dict(flambement={"y": {"L": 4.5, "u": 0.7}, "z": {"L": 1.5}}))]
    chk("les longueurs de flambement PRISES sont rendues (m) : la portée et la plus grande distance entre sections tenues quand la barre "
        "ne les donne pas (6 et 6 m ; 6 et 4 m avec un maintien complet à 2 m ; 2,1 × 2 m pour une console, autour des DEUX axes : son bout "
        "est libre — lot B ; 2,1 : intégration du lot B, brief § 13.3), celles de la barre sinon",
        [(x["y"]["L"], x["z"]["L"], x["y"]["auto"], x["z"]["auto"]) for x in Ls]
        == [(6.0, 6.0, True, True), (6.0, 4.0, True, True), (4.2, 4.2, True, True), (4.5, 1.5, False, False)] and Ls[3]["y"]["u"] == 0.7,
        [(x["y"], x["z"]) for x in Ls])
    b0 = barre(**CONTINUE)
    b1 = copy.deepcopy(b0)
    MO.verifier(b1)
    chk("verifier ne modifie pas la barre reçue", b1 == b0)
    r = MO.verifier(barre(**R2))
    chk("la sortie : la barre relue, le profilé, sa masse, la statique (abscisses, enveloppes, réactions par cas, flèche, tronçons), les méthodes, "
        "l'âme, le statut, la comparaison, et le poids propre qu'elle compte (kN/m)",
        set(r) == {"barre", "profil", "masse", "poids_propre", "statique", "longueurs", "methodes", "ame", "statut", "comparaison"}
        and set(r["statique"]) == {"L", "x", "troncons", "cas", "enveloppes", "fleche", "sections"} and set(r["statique"]["enveloppes"]["ec3"]) == {"x", "M_max", "M_min", "V_max", "V_min"}
        and [a["R"] for a in r["statique"]["cas"][0]["reactions"]] == [2.42 * 3 + 5.0] * 2, sorted(r["statique"]))
    plantes, n = [], 0
    for i, p in enumerate(CAT.profils()):
        if p["famille"] not in SE.FAMILLES or SE.FAMILLES[p["famille"]][0] not in ("I",) + SE.TUBES or i % 12:
            continue
        try:
            json.dumps(MO.verifier(barre(profil=p["nom"], nuance="S355")), allow_nan=False)
            n += 1
        except Exception as e:  # noqa: BLE001
            plantes.append((p["nom"], type(e).__name__, str(e)[:80]))
    chk(f"un profilé sur douze du catalogue ({n}), la barre par défaut (6 m, G + Q, poids propre) : aucun plantage, JSON strict", n > 80 and not plantes, plantes[:3])

    print("== 7. mutations")
    for fichier, nom, ancien, nouveau in MUTATIONS:
        mods = charger((fichier, ancien, nouveau))
        if mods is None:
            chk(f"mutation « {nom} » : le texte à muter est dans le moteur, une seule fois", False, "texte absent ou répété")
            continue
        try:
            rouges = [n_ for n_, ok, _ in controles(mods) if not ok]
        except Exception as e:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir aussi
            rouges = [f"exception {type(e).__name__}: {e}"]
        chk(f"mutation « {nom} » : {len(rouges)} contrôle(s) rougissent", bool(rouges), "AUCUN contrôle ne rougit")

    print("== 9. lot C : le statut « bloqué », les décisions du bureau de la table (et leurs mutations)")
    for nom, ok, info in controles_lot_c():
        chk(nom, ok, info)
    for fichier, nom, ancien, nouveau in MUTATIONS_LOT_C:
        rouges = muter_paquet(fichier, ancien, nouveau)
        if rouges is None:
            chk(f"mutation « {nom} » : le texte à muter est dans {fichier}.py, une seule fois", False, "texte absent ou répété")
        else:
            chk(f"mutation « {nom} » ({fichier}.py) : {len(rouges)} contrôle(s) rougissent", bool(rouges), "AUCUN contrôle ne rougit")
    chk("après les mutations du lot C, le paquet est rendu : ses contrôles repassent tous", all(ok for _, ok, _ in controles_lot_c()))

    print("== 10. lot C, C1 : la barre chargée de bout en bout (et ses mutations)")
    for nom, ok, info in controles_c1():
        chk(nom, ok, info)
    for fichier, nom, ancien, nouveau in MUTATIONS_C1:
        if fichier in FICHIERS:
            mods = charger((fichier, ancien, nouveau))
            if mods is None:
                rouges = None
            else:
                try:
                    rouges = [n_ for n_, ok, _ in controles_c1(mods) if not ok]
                except Exception as e:  # noqa: BLE001
                    rouges = [f"exception {type(e).__name__}: {e}"]
        else:
            rouges = muter_paquet(fichier, ancien, nouveau, controles_c1)
        if rouges is None:
            chk(f"mutation « {nom} » : le texte à muter est dans {fichier}.py, une seule fois", False, "texte absent ou répété")
        else:
            chk(f"mutation « {nom} » ({fichier}.py) : {len(rouges)} contrôle(s) rougissent", bool(rouges), "AUCUN contrôle ne rougit")
    chk("après les mutations de C1, le paquet est rendu : ses contrôles repassent tous", all(ok for _, ok, _ in controles_c1()))

    print("== 11. la flèche de service, zone par zone, contre l'oracle (et ses mutations)")
    g_py, g_res = garde_fleche(REF_FL)
    chk("(C6) l'oracle figé (tests/ref_fleche_zones.json) est celui d'outils/oracle_fleche_zones.py — l'empreinte sha256 du fichier — et "
        "ses résultats n'ont pas été retouchés — l'empreinte de leur forme canonique, recalculée ; 35 barres",
        g_py and g_res and len(REF_FL["cas"]) == 35, (g_py, g_res, len(REF_FL["cas"])))
    retouche = copy.deepcopy(REF_FL)
    retouche["cas"]["D1"]["gouverne"].update(rapport=574.16, L_ref_m=6.0)
    with open(ORACLE_FLECHE, "rb") as f_:
        oracle_retouche = f_.read() + b"\n# une ligne de plus\n"
    chk("mutation « un chiffre de l'oracle retouché à la main (D1 : L/574, L_ref = 6,00 m, la règle d'avant) » : la garde des résultats "
        "rougit ; « l'oracle modifié sans ses sorties regénérées » : la garde de l'oracle rougit",
        garde_fleche(retouche) == (True, False) and garde_fleche(REF_FL, oracle_retouche) == (False, True),
        (garde_fleche(retouche), garde_fleche(REF_FL, oracle_retouche)))
    # (relecture NA8) la PRÉCISION que l'en-tête de l'oracle annonce, confrontée à ses sorties figées (``ecart_fermees_max`` : le
    # plus grand écart de ses déplacements à ses formules fermées, par cas) — l'en-tête disait 10⁻⁷ ; un débord de 5 cm donne 8,8·10⁻⁶
    with open(ORACLE_FLECHE, encoding="utf-8") as f_:
        texte_oracle = f_.read()
    b_or = borne_oracle(texte_oracle)
    pire_or = max((c_["ecart_fermees_max"], n_) for n_, c_ in REF_FL["cas"].items())
    chk(f"(relecture NA8) la précision que l'en-tête de l'oracle annonce (l'écart de ses déplacements aux formules fermées ≤ {b_or}) tient "
        f"sur ses {len(REF_FL['cas'])} sorties figées : au plus {pire_or[0]} ({pire_or[1]}, un débord de 5 cm)",
        b_or is not None and pire_or[0] <= b_or, (b_or, pire_or))
    b_av = borne_oracle(texte_oracle.replace("fermées est ≤ 10⁻⁵", "fermées est ≤ 10⁻⁷"))
    au_dela = sorted(n_ for n_, c_ in REF_FL["cas"].items() if b_av is not None and c_["ecart_fermees_max"] > b_av)
    chk(f"mutation « l'en-tête d'avant (≤ 10⁻⁷) » : le contrôle de la précision rougit — {len(au_dela)} sorties figées la dépassent ({', '.join(au_dela)})",
        b_av == 1e-7 and pire_or[0] > b_av and len(au_dela) >= 3, (b_av, au_dela))
    for nom, ok, info in controles_fleche():
        chk(nom, ok, info)
    for fichier, nom, ancien, nouveau in MUTATIONS_FLECHE:
        mods = charger((fichier, ancien, nouveau))
        if mods is None:
            chk(f"mutation « {nom} » : le texte à muter est dans {fichier}.py, une seule fois", False, "texte absent ou répété")
            continue
        try:
            rouges = [n_ for n_, ok, _ in controles_fleche(mods, arret=True) if not ok]
        except Exception as e:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir aussi
            rouges = [f"exception {type(e).__name__}: {e}"]
        chk(f"mutation « {nom} » : {len(rouges)} contrôle(s) rougissent ({str(rouges[:1])[:90]})", bool(rouges), "AUCUN contrôle ne rougit")
    chk("après les mutations de la flèche, le moteur est rendu : ses contrôles repassent tous", all(ok for _, ok, _ in controles_fleche()))

    print("== 8. pureté")
    code = ("import sys\n"
            "class Refus:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('streamlit', 'pandas', 'matplotlib', 'scipy', 'reportlab', 'PIL', 'fitz'):\n"
            "            raise ImportError('refusé : ' + name)\n"
            "sys.meta_path.insert(0, Refus())\n"
            f"sys.path.insert(0, {RACINE!r})\n"
            "from acier.barre import moteur as M, entree as E\n"
            "r = M.verifier(E.nouvelle_barre())\n"
            "d1 = M.verifier(dict(E.nouvelle_barre(), debords=[0.0, 2.0]))['statique']['fleche']\n"
            "print(r['statut'], d1['origine'], round(d1['rapport']), "
            "sorted(m for m in sys.modules if m.split('.')[0] in ('streamlit', 'pandas', 'matplotlib', 'scipy', 'reportlab')))\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=RACINE)
    chk("le moteur se charge et calcule sans streamlit, pandas, matplotlib, scipy, reportlab (refusés ; numpy ne sert qu'au catalogue) — "
        "la barre neuve, et (NA8) la barre à débord de 2 m : le chemin des zones (le débord droit, L/383) tourne sous le refus",
        p.returncode == 0 and p.stdout.strip().endswith("debord_droit 383 []"), (p.stdout.strip(), p.stderr[-300:]))

    print("== 12. une barre ne dépend que d'elle-même (la mémoire des M_cr ne passe pas d'une barre à l'autre)")
    # Poutre continue de 2 × 5 m : G et Q de 5 kN/m, neige de 3 kN/m — 1,5·5 + 0,75·3 = 1,05·5 + 1,5·3, DEUX COMBINAISONS À
    # ÉGALITÉ — et 10 kN posés SUR l'appui du milieu, dans la neige (A) ou dans l'exploitation (B). Les chargements de A et
    # de B ont la même signature à dix décimales (acier/barre/mcr.py) : gardé d'une barre à l'autre, le M_cr de A servait à
    # B, à 10⁻¹² près — et B nommait une autre combinaison déterminante selon que A avait été vérifiée avant ou non.
    def egalite(cas_de_la_ponctuelle):
        cas = [{"nom": "G", "nature": "permanent", "charges": [q(5.0, 0.0, 10.0)]},
               {"nom": "Q", "nature": "exploitation_A", "charges": [q(5.0, 0.0, 10.0)]},
               {"nom": "S", "nature": "neige", "charges": [q(3.0, 0.0, 10.0)]}]
        cas[cas_de_la_ponctuelle]["charges"].append(P_(10.0, 5.0))
        return dict(EN.nouvelle_barre("B"), modele="continue", travees=[5.0, 5.0], niveau="haut", maintiens=[{"x": 2.5, "genre": "haut"}], cas=cas)

    def deux_fois():
        """(B vérifiée seule, B vérifiée après A) : le résultat entier, écrit, et la combinaison du déversement. La mémoire est
        vidée ICI avant chaque suite (pas par le moteur) : c'est ce que le moteur fait d'UNE barre à l'autre qui est jugé."""
        def lu(r):
            return json.dumps(r, sort_keys=True, ensure_ascii=False, default=str), verif(r["methodes"]["ec3"], "E-Mb")["combinaison"]
        MC_._GARDES.clear()
        seule = lu(MO.verifier(egalite(1)))
        MC_._GARDES.clear()
        MO.verifier(egalite(2))
        return seule, lu(MO.verifier(egalite(1)))

    seule, apres = deux_fois()
    chk("une barre vérifiée APRÈS une autre rend le même résultat, à l'octet, que vérifiée seule (deux combinaisons à égalité de "
        f"taux : la même est nommée, « {seule[1]} »)", seule == apres, (seule[1], apres[1]))
    oublier = MC_.oublier
    MC_.oublier = lambda: None
    try:
        seule, apres = deux_fois()
    finally:
        MC_.oublier = oublier
        MC_.oublier()
    chk(f"mutation « la mémoire des M_cr gardée d'une barre à l'autre » : le contrôle rougit (« {seule[1]} » devient « {apres[1]} »)",
        seule != apres and seule[1] != apres[1], (seule[1], apres[1]))

    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
