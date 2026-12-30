# -*- coding: utf-8 -*-
"""Moteur du joint de continuité par ÉCLISSES BOULONNÉES (couvre-joints de semelle + éclisses d'âme).

Chaque garantie rougit si on la retire (section 18 : les mutations) :
  1. NOTE DU BUREAU (HEA 280 S235, 28 M20 8.8, V = 88 kN, M = 22,88 kN·m) : ses onze taux au point près ; le point
     OUVERT (éclisses d'âme : 49,2 % calculé, 47 % dans la note) est nommé, pas compensé.
  2. EXEMPLES PUBLIÉS rejoués en direct : SCI P398 annexe D (joint de poutre), SCI P358 §6.9 exemple 3 (fourrure,
     flambement entre boulons), SSB05 annexe A (catégorie C) — chaque écart au-delà de 1 % porte son explication.
  3. CALCUL À LA MAIN du cas du bureau, formule par formule (0,1 %).
  4. STATIQUE : le corps libre des éclisses est en équilibre ; les efforts des semelles et de l'âme redonnent N et M.
  5. SIGNES : moment négatif, traction, compression, tranchant inversé.
  6. M(x) : la semelle et l'âme au droit de leurs derniers boulons prennent M + V·x ; l'option redonne la note.
  7. DISPOSITIONS : extérieur, intérieur, les deux (deux plans, l'effort par moitié).
  8. FILES, RANGÉES, COLONNES : 2 ou 4 files, 1 à 8 rangées, 1 à 5 colonnes ; assemblage long.
  9. CATÉGORIES A, B, C.            10. CAS NON OK.            11. ALERTES et Tableau 3.3.
 12. SUBSTITUTIONS : chaque ligne imprimée, réévaluée avec ses nombres imprimés, redonne le résultat du moteur.
 13. FLAMBEMENT du couvre-joint.    14. FOURRURE.              15. CONTRAINTES DE SERVICE (usage du bureau).
 16. CLASSEMENT : M_j,Rd est bien le moment qui porte la semelle à 100 %.
 17. ROBUSTESSE : tirages aléatoires et saisies dégénérées — jamais d'exception, jamais « vérifié » à tort.
 19. SIGNES IMPRIMÉS : un moment négatif, une compression ne s'écrivent jamais « −−30,51 » ni « + −70 ».
 20. PIÈCES SANS RÉSISTANCE (section nette ou pince négative) : refusées, jamais un petit taux « vérifié ».
 21. PRÉDIMENSIONNEMENT (predim.py) : une solution par diamètre qui convient, chacune vérifiée par le calcul complet ;
     ce qu'elle change et ce qu'elle garde ; le classement ; quand c'est la POUTRE qui bloque ; quand rien ne loge.
 23. LE BRAS DES COUVRE-JOINTS (second audit, ECLI-01) : dans le jeu entre les abouts seuls les plats passent ; leur effort
     se calcule avec leur vrai bras quand il est plus court que h − tf. À la main, HEM 200 S355, demi-plats intérieurs
     2 × 77 × 40 S355, 4 rangées de 2 M20 8.8, M = 144 kN·m : z = 220 − 2 × 25 − 40 = 130 mm ; F = 144 000/130 =
     1 107,7 kN ; 8 boulons × 94,08 = 752,6 kN, soit 147,2 % (98,1 % « Conforme » avec h − tf = 195 mm). Et M = 172
     kN·m, 2 × 77 × 25, 6 rangées : z = 145 mm, F = 1 186,2 kN pour 0,9 × 2 × 55 × 25 × 470/1,25 = 930,6 kN : 127,5 %.
     Même cause pour N : des plats à des distances différentes de l'axe (dehors en haut et dedans en bas, ou deux plats dehors
     d'épaisseurs différentes) se partagent N par la règle du levier, pas par moitié.
 24. UNE SEULE RANGÉE, UN SEUL PLAN (ECLI-02) : recouvrement simple, Fb,Rd ≤ 1,5·fu·d·t/γM2 (EN 1993-1-8 §3.6.1(10), (3.2)). À
     la main, HEA 200 S235, plat 200 × 8, 2 M20 8.8 par côté, M = 31 kN·m : F = 31 000/180 = 172,2 kN, 86,1 kN par boulon ;
     plat : 1,5 × 360 × 20 × 8/1,25 = 69,1 kN, soit 124,6 % (75,9 % sans le plafond) ; semelle : 86,4 kN, 99,7 %.
 25. DEUX COMBINAISONS DE MÊME NOM (ECLI-03) : rangées par leur RANG, jamais par leur nom — chaque ligne a le taux de sa
     combinaison calculée seule, et l'ordre des lignes ne change ni celle qui gouverne, ni ses efforts, ni ses boulons.
 26. Mj,Rd EN CATÉGORIE C (ECLI-04) : le joint ne doit pas glisser à l'ELU (EN 1993-1-8 §3.4.1(1)c, §3.9.1) et Nnet,Rd limite les
     sections : les deux entrent dans le moment résistant, comme ils entrent dans les vérifications.
 27. TOUS LES CONTOURS DE RUPTURE DE BLOC (ECLI-05, EN 1993-1-8 §3.10.2(2)) : ceux du moteur sont les pires de tous les contours
     possibles, énumérés. À la main, HEA 300 S235, plat 300 × 8, 4 files (95 ; 55) × 2 rangées M16 8.8, M = 128 kN·m : F =
     128 000/276 = 463,8 kN ; deux bandes entre les files, Ant = 2 × (55 − 18) × 8 = 592 mm², Anv = 4 × (35 + 50 − 27) × 8 =
     1 856 mm² : 360 × 592/1,25 + 235 × 1 856/√3 = 422,3 kN, soit 109,8 % (97,9 % avant, « Conforme »). Éclisses d'âme 160 × 8
     sous N, 2 rangées à 100 mm, M20, e1 = 30, Lv = 40 + 60 − 33 = 67 mm : les deux rives, Ant = 2 × 2 × (30 − 11) × 8 = 608 mm²,
     Anv = 2 × 2 × 67 × 8 = 2 144 mm² : 466,0 kN (650,3 kN par le bloc entre les rangées).
 28. UN EFFORT QUI NE SE LIT PAS N'EST PAS UN EFFORT NUL (ECLI-09) : « 88 kN », une case vide, NaN d'une note relue — la
     combinaison n'est pas calculée, le joint n'est pas vérifié, l'effort est nommé ; un vrai 0 reste un 0.
 29. « PROPOSER » TROUVE CE QUE L'ÉCRAN VÉRIFIE : la file s'écarte pour laisser 1,2·d0 au bord intérieur des demi-plats. À la
     main, IPE 360, demi-plats de (170 − 8)/2 − 18 = 63 → 60 mm, M20 : w ≥ 170 − 2 × 60 + 2 × 26,4 = 102,8 → 105 mm.
 30. UN NOM PAR EFFORT : F, l'effort des couvre-joints d'une semelle à l'axe du joint ; Ff, celui de la semelle ; Fp = |F|/2 quand il y a
     des plats dehors et dedans ; Fi pour un demi-plat. Chaque nom écrit est défini sur place, dans les fenêtres comme dans la note.

Lancement : python3 tests/test_eclisses_moteur.py
"""
import collections
import itertools
import math
import os
import random
import re
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import mutations as MU  # noqa: E402
from acier.bibliotheques import DB, PERSO  # noqa: E402
from acier.assemblages.poutre_poutre.eclisses import (developpement as DV, entrees as E, formules as FO,  # noqa: E402
                                                      modele as MO, moteur as M, notation as NT, note as NO, note_a3 as N3,
                                                      pieces as PI, predim as PR, synthese as Y, texte as T, verifs as VE)
from bancs_assemblages import eclisses as B  # noqa: E402
from acier.assemblages import note_kit as NK  # noqa: E402

# (26/12/2026, réunion de l'étape 5 — la suite SUIT : une ligne du moteur sépare ses milliers, « F = … = 1 107,69 kN », « 1 800 × 0,5227 »,
#  « 1 856 mm² » (part E3b) ; les contrôles 23, 27 et 30 de la relecture du 24/12, écrits sans elle, attendent maintenant l'espace fine)
FINE = "\u202f"

PAQUET = "acier.assemblages.poutre_poutre.eclisses"
MODULES = (B, E, FO, MO, M, PI, PR, Y, T, VE)
# ce qu'une solution du prédimensionnement a le droit de changer : les boulons, les groupes, les plats — rien d'autre
CHANGEABLES = frozenset(["boulon_u", "tp_w", "hp_w", "nr_w", "nc_w", "p1_w", "p2_w", "e2b_w", "e2_w"]
                        + [k + "_" + X for X in "si" for k in ("nf", "nr", "e1", "e1b", "p1", "w", "p2", "tpe", "bpe", "tpi", "bpi")])
DEUX_SIGNES = re.compile(r"[−+×/·]\s*−|−\s*−")
INF = 1e9


def calc(**k):
    u = dict(B.BUREAU, opt_mx="Oui")
    u.update(k)
    return M.compute(u)


def cas(N=0.0, V=88.0, Md=22.88, nom="ELU"):
    return [{"nom": nom, "N": N, "V": V, "M": Md}]


def taux(R):
    return {c.key: c.eta for c in R.checks if c.active}


def pres(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def subs_ko(R):
    return [(k, FO.rendre(s)) for k, s in FO.toutes(R) if not FO.verifier(s)[0]]


# les cotes de l'audit (HEM 200 S355, demi-plats intérieurs seuls), sous M seul
HEM = dict(E.defaults(), profil_P="HEM 200", nuance_P="S355", nuance_s="S355", nuance_i="S355", nuance_w="S355", dis_s=E.INT, tpi_s=40, bpi_s=77,
           w_s=110, nr_s=4, e1_s=45, e1b_s=45, p1_s=60, hp_w=130, tp_w=12, nr_w=2, nc_w=2, p1_w=70, p2_w=60, e2b_w=45, e2_w=45)


def distances(R):
    """Les couvre-joints un par un, relus sur la géométrie (sans le modèle du moteur) : pour chaque semelle, {jeu : (part de
    l'effort de la semelle, distance du centre du plat à l'axe de la poutre)}."""
    out, tfo = {}, R.u.t_fo
    for X, g in R.grp.items():
        d = {}
        if g.dis in (E.EXT, E.DEUX):
            d["e"] = R.h_P / 2 + tfo + g.te / 2
        if g.dis in (E.INT, E.DEUX):
            d["i"] = R.h_P / 2 - R.tf_P - tfo - g.ti / 2
        out[X] = {k: (1 / len(d), y) for k, y in d.items()}
    return out


def moment_des_plats(R, c):
    """Le moment, autour de l'axe de la poutre, des efforts que le moteur donne aux couvre-joints sous la combinaison ``c``
    (kN·m) : chaque plat à sa vraie distance."""
    d = distances(R)
    return (sum(c.F_i * p * y for p, y in d["i"].values()) - sum(c.F_s * p * y for p, y in d["s"].values())) / 1000


def pire_contour(x, d0, t, Lv, fu, fy, u, tenus=(), k_rive=1.0, symetrique=True):
    """Le plus petit Veff,Rd rapporté à la part de ses boulons (kN), de TOUS les contours de rupture d'une pièce que ses files (ou
    ses rangées) coupent aux abscisses ``x``, bords compris : chaque segment se rompt en traction ou non, chaque file entre un
    segment rompu et un segment intact est cisaillée sur ``Lv``, un groupe rompu emporte les files qu'il touche. ``tenus`` : les
    segments retenus par une autre pièce ; ``k_rive`` : 0,5 pour un coin (bloc excentré) ; ``symetrique`` : la pièce l'est."""
    m = len(x) - 2
    net = [x[i + 1] - x[i] - (0.5 if i in (0, m) else 1.0) * d0 for i in range(m + 1)]
    pire = INF
    for rompu in itertools.product((0, 1), repeat=m + 1):
        if not any(rompu) or all(rompu) or (symetrique and rompu != rompu[::-1]) or any(rompu[i] for i in tenus):
            continue
        V = emportees = 0.0
        for casse, groupe in itertools.groupby(range(m + 1), key=lambda i: rompu[i]):
            groupe = list(groupe)
            if casse:
                bord = (0 in groupe) + (m in groupe)
                V += (k_rive if bord else 1.0) * fu * t * sum(net[i] for i in groupe) / u.gamma_M2n + (2 - bord) * fy * t * Lv / (math.sqrt(3) * u.gamma_M0)
                emportees += len(groupe) + 1 - bord
        pire = min(pire, V / 1000 * m / emportees)
    return pire


def joint_du_profil(p, dis_s, dis_i, ti, te, combis, **k):
    """Un joint sur le profilé ``p``, ses demi-plats intérieurs aussi larges que la demi-semelle le permet (la géométrie n'est
    pas forcément admise : seul le partage des efforts est lu)."""
    bi = math.floor((p["b"] - p["tw"]) / 2 - p["r"])
    u = dict(E.defaults(), profil_P=p["n"], sym="Oui" if dis_s == dis_i else "Non", combis=combis)
    for X, dis in (("s", dis_s), ("i", dis_i)):
        u.update({"dis_" + X: dis, "tpe_" + X: te, "bpe_" + X: p["b"], "tpi_" + X: ti, "bpi_" + X: max(bi, 1)})
    return M.compute(dict(u, **k))


def tirage(rng):
    """Un joint à géométrie VALIDE par construction, sur un profilé du catalogue."""
    p = rng.choice([q for q in DB["profils"] if q["b"] >= 150 and q["h"] >= 220])
    bo = rng.choice([b for b in DB["boulons"] if b["d"] <= 24])
    d0 = bo["d0"]
    e, pp = math.ceil(1.5 * d0), math.ceil(3 * d0)
    w = max(math.ceil(p["tw"] + 2 * p["r"] + bo["dw"]) + 2, math.ceil(2.4 * d0))
    nf = "2"
    hd = p["h"] - 2 * (p["tf"] + p["r"])
    nr_w = max(1, min(8, int((hd - 2 * e) // pp) + 1))
    if nr_w == 1:
        nr_w = 2 if hd >= 2 * e + math.ceil(2.2 * d0) else 1
    p1w = pp if hd >= 2 * e + (nr_w - 1) * pp else math.ceil(2.2 * d0)
    u = dict(E.defaults(), profil_P=p["n"], nuance_P=rng.choice(["S235", "S355"]), g_j=rng.choice([0, 5, 10, 20]),
             dis_s=rng.choice(E.DISPOSITIONS), tpe_s=rng.choice([10, 12, 15, 20]), bpe_s=p["b"], tpi_s=rng.choice([8, 10, 12]),
             bpi_s=math.floor((p["b"] - p["tw"]) / 2 - p["r"]), nf_s=nf, nr_s=rng.randint(1, 8), e1_s=e, e1b_s=e, p1_s=pp, w_s=w,
             tp_w=rng.choice([6, 8, 10, 12]), hp_w=2 * e + (nr_w - 1) * p1w, nr_w=nr_w, nc_w=rng.randint(1 if nr_w > 1 else 2, 3),
             p1_w=p1w, p2_w=pp, e2b_w=e, e2_w=e, boulon_u=bo["n"], classe_boulon=rng.choice(["8.8", "10.9"]),
             cat=rng.choice(["A", "B", "C"]), els=rng.choice(["Oui", "Non"]), opt_mx=rng.choice(["Oui", "Non"]),
             combis=[{"nom": f"c{i}", "N": rng.uniform(-150, 150), "V": rng.uniform(-120, 120), "M": rng.uniform(-80, 80)}
                     for i in range(rng.randint(1, 3))])
    return u


def joint_admis(rng, admis=lambda u: True, **fixe):
    """Un joint tiré au sort dont la géométrie est ADMISE (Tableau 3.3 et alertes), son calcul compris : (saisies, R). Les
    trois dispositions, semelles pareilles ou réglées à part, 2 ou 4 files, 1 à 8 rangées, avec ou sans fourrure ;
    ``fixe`` : les saisies imposées ; ``admis(u)`` : un tirage à garder."""
    cinq = lambda x: 5 * math.ceil(x / 5)                                     # noqa: E731
    while True:
        p = rng.choice([q for q in DB["profils"] if q["b"] >= 120 and q["h"] >= 140])
        bo = rng.choice([b for b in DB["boulons"] if b["d"] <= 24])
        d0, nu, asym = bo["d0"], rng.choice(["S235", "S275", "S355"]), rng.random() < 0.35
        u = dict(E.defaults(), profil_P=p["n"], nuance_P=nu, nuance_w=nu, g_j=rng.choice([0, 5, 10, 20]), sym="Non" if asym else "Oui",
                 boulon_u=bo["n"], classe_boulon=rng.choice(["8.8", "10.9"]), filet=rng.choice(["Oui", "Non"]), mu_s=rng.choice([0.2, 0.3, 0.5]),
                 t_fo=rng.choice([0, 0, 0, 6, 12]), opt_mx="Non", combis=cas(0, 0, 10))
        for X in "si":
            w = cinq(p["tw"] + 2 * p["r"] + bo["dw"]) + 5 * rng.randint(0, 3)
            p2, nf = cinq(2.4 * d0) + 5 * rng.randint(0, 4), rng.choice(["2", "4"])
            u.update({"dis_" + X: rng.choice(E.DISPOSITIONS), "tpe_" + X: rng.choice([8, 10, 12, 15, 20, 30]), "bpe_" + X: p["b"],
                      "tpi_" + X: rng.choice([8, 10, 12, 15, 20, 30, 40]), "bpi_" + X: math.floor((p["b"] - p["tw"]) / 2 - p["r"]),
                      "nuance_" + X: rng.choice([nu, "S235", "S355"]), "nf_" + X: nf, "nr_" + X: rng.choice([1, 1, 2, 2, 3, 4, 6, 8]),
                      "e1_" + X: cinq(rng.uniform(1.2, 2.6) * d0), "e1b_" + X: cinq(rng.uniform(1.2, 2.6) * d0),
                      "p1_" + X: cinq(rng.uniform(2.2, 3.8) * d0), "w_" + X: w, "p2_" + X: p2})
        ew, p1w = cinq(rng.uniform(1.2, 2.2) * d0), cinq(rng.uniform(2.2, 4.2) * d0)
        nrw = min(rng.randint(2, 8), int((p["h"] - 2 * (p["tf"] + p["r"]) - 2 * ew) // p1w) + 1)
        if nrw < 2:
            continue
        u.update(tp_w=rng.choice([6, 8, 10, 12, 15]), nr_w=nrw, nc_w=rng.randint(1, 3), p1_w=p1w, hp_w=(nrw - 1) * p1w + 2 * ew,
                 p2_w=cinq(2.4 * d0), e2b_w=cinq(rng.uniform(1.2, 2.4) * d0), e2_w=cinq(rng.uniform(1.2, 2.4) * d0))
        u.update(fixe)
        if admis(u):
            R = M.compute(u)
            if R.geo_ok and R.dist_ok:
                return u, R


def places(p, dis, b, files, pas=5):
    """Les écarts w (multiples de ``pas`` mm) où ``files`` files du boulon ``b`` logent sur la semelle du profilé ``p``, relus sur le
    Tableau 3.3 sans predim.py : la rondelle hors du congé, 1,2·d0 aux rives de la semelle et aux bords des plats."""
    d0, be, bi = b["d0"], p["b"] // pas * pas, ((p["b"] - p["tw"]) / 2 - p["r"]) // pas * pas
    lo = max(p["tw"] + 2 * p["r"] + b["dw"], p["b"] - 2 * bi + 2.4 * d0 if dis != E.EXT else 0)
    hi = (be if dis != E.INT else p["b"]) - 2.4 * d0 - (2 * PR.ceil5(2.7 * d0) if files == 4 else 0)
    return [w for w in range(0, 400, pas) if lo - 1e-9 <= w <= hi + 1e-9]


def joint_a_trouver(rng, p, dis_s, dis_i=None):
    """Un joint du profilé ``p`` tel que la recherche en essaie (files, rangées, tôles de la série, cotes de détail de l'écran ; ``dis_i`` :
    semelles réglées à part), amené à 98 % par ses efforts et vérifié par le moteur : (boulon, saisies, calcul) ; None si rien ne loge."""
    c5, dis, ac = PR.ceil5, {"s": dis_s, "i": dis_i or dis_s}, rng.choice(("S235", "S355"))
    for pas in (5, 1):                             # au millimètre : seulement quand aucun boulon ne loge au pas de 5 mm
        genres = [(b, f) for b in DB["boulons"] for f in (2, 4) if all(places(p, x, b, f, pas) for x in dis.values())]
        if genres:
            break
    be, bi, hp = p["b"] // pas * pas, ((p["b"] - p["tw"]) / 2 - p["r"]) // pas * pas, (p["h"] - 2 * (p["tf"] + p["r"])) // 10 * 10
    while genres:
        b, f = rng.choice(genres)
        d0, e, pp = b["d0"], c5(1.8 * b["d0"]), c5(2.7 * b["d0"])
        nr, tp = rng.randint(1, 8), rng.choice([t for t in PR.EPAISSEURS if t >= max(8, p["tw"])])
        p1 = min((hp - 2.4 * d0) // (nr - 1) // 5 * 5, min(14 * p["tw"], 200) // 5 * 5) if nr > 1 else 0
        u = dict(E.defaults(), profil_P=p["n"], nuance_P=ac, nuance_s=ac, nuance_i=ac, nuance_w=ac, sym="Non" if dis_i else "Oui", boulon_u=b["n"], hp_w=hp, tp_w=tp,
                 nr_w=nr, nc_w=rng.randint(1, 5), p1_w=p1, p2_w=pp, e2b_w=e, e2_w=e)
        for X, x in dis.items():
            larg = (be if x != E.INT else 0) + (2 * bi if x != E.EXT else 0)
            t = rng.choice([t for t in PR.EPAISSEURS if t >= max(8, min(40, p["b"] * p["tf"] / larg))][:4])
            u.update({"dis_" + X: x, "nf_" + X: str(f), "nr_" + X: rng.randint(3, 8), "w_" + X: rng.choice(places(p, x, b, f, pas)), "p2_" + X: pp,
                      "e1_" + X: e, "e1b_" + X: e, "p1_" + X: pp, "tpe_" + X: t, "bpe_" + X: be, "tpi_" + X: t, "bpi_" + X: bi})
        n_, v_ = rng.choice((0, 0, 1, -1)) * rng.uniform(0, 3), rng.uniform(0.02, 0.6)
        R = M.compute(dict(u, combis=cas(n_, v_, 1)))
        if R.geo_ok and R.dist_ok and R.eta_max < 1e6:
            k = 0.98 / R.eta_max
            u["combis"] = cas(n_ * k, v_ * k, k)
            R = M.compute(u)
            if R.verified:
                return b["n"], u, R
    return None


def ecarts_mjrd(rng, n, **fixe):
    """``n`` joints admis tirés au sort : ceux dont Mj,Rd n'est pas le moment sous lequel la plus chargée des lignes de semelle
    vaut 100 % ; les dispositions vues ; les limites de Mj,Rd rencontrées."""
    faux_, vus_, limites_ = [], collections.Counter(), collections.Counter()
    for _ in range(n):
        u, R = joint_admis(rng, **fixe)
        vus_[(R.sym, R.grp.s.dis)] += 1
        if R.classe.pire.M != R.classe.Mj:         # (le sens nommé est celui qui donne Mj,Rd : sa limite s'écrit à côté)
            faux_.append((u["profil_P"], "Mj,Rd d'un sens, limite de l'autre", R.classe.pire.M, R.classe.Mj))
        for sens, sg in (("pos", 1), ("neg", -1)):
            limites_[R.classe[sens].limite.split(" – ")[0]] += 1
            Rm = M.compute(dict(u, combis=cas(0, 0, sg * R.classe[sens].M)))
            t_ = max(x.eta for x in Rm.checks if x.active and x.grp in (VE.G_BS, VE.G_CJ, VE.G_SE))
            if not pres(t_, 1.0, 1e-9):
                faux_.append((u["profil_P"], R.sym, u["dis_s"], u["dis_i"], sens, R.classe[sens].limite, t_))
    return faux_, vus_, limites_


def controles():
    out = MU.releve()

    def c(nom, cond, info=""):
        out.append((nom, bool(cond), info))

    # ============================================================== 1. la note du bureau
    X = B.run_bench()
    for r in X["note"]["rows"]:
        if r["exp"]:
            c(f"1 · note du bureau, POINT OUVERT « {r['lab']} » : 49,2 % calculé pour {r['ref']} % dans la note, écart nommé",
              abs(r["val"] - 49.2) <= 0.15 and r["st"] == "Point ouvert" and "45 mm" in r["exp"], r)
        else:
            c(f"1 · note du bureau · {r['lab']} : {r['ref']} % au point près", abs(r["val"] - r["ref"]) <= 1.0, round(r["val"], 2))
    Rn = M.compute(B.BUREAU)
    c("1 · note du bureau : assemblage vérifié, 28 boulons, la pression diamétrale de l'âme gouverne",
      Rn.verified and Rn.n_boulons == 28 and Rn.gov.key == "pd_a", (Rn.statut, Rn.n_boulons, Rn.gov.key))
    Rd_ = calc()
    c("1 · par défaut le moment de la semelle est pris à sa dernière rangée : sections tendues 15,7 % (11,2 % à l'axe, comme la note)",
      abs(100 * Rd_.ck["stn_f"].eta - 15.72) < 0.05 and abs(100 * Rn.ck["stn_f"].eta - 11.20) < 0.05,
      (Rd_.ck["stn_f"].eta, Rn.ck["stn_f"].eta))

    # ============================================================== 2. les exemples publiés
    c("2 · exemples publiés et calcul à la main : statut VALIDÉ", X["statut"] == "VALIDÉ" and X["ok"], X["statut"])
    lignes = [(b["id"], r) for b in X["bench"] for r in b["rows"]]
    c("2 · trois exemples publiés, quarante lignes au moins", len(X["bench"]) == 3 and len(lignes) >= 40, len(lignes))
    c("2 · aucun écart de plus de 1 % sans explication", all(abs(r["ec"]) <= 0.01 or r["exp"] for _i, r in lignes),
      [(i, r["lab"], r["ec"]) for i, r in lignes if abs(r["ec"]) > 0.01 and not r["exp"]])
    expliques = {(i, r["lab"].split(" (")[0].split(",")[0]) for i, r in lignes if abs(r["ec"]) > 0.01}
    c("2 · les six écarts expliqués, nommés : quatre fautes IMPRIMÉES des sources, l'arrondi de βp et sa conséquence",
      expliques == {("BM1", "Moment d'excentricité V·e"), ("BM1", "Couvre-joint – rupture de bloc"),
                    ("BM2", "Cisaillement d'un boulon avec fourrure"), ("BM2", "Groupe de boulons d'une semelle n·Fv"),
                    ("BM3", "Pression diamétrale dans le couvre-joint"), ("BM3", "Semelle – rupture de bloc")}, expliques)
    c("2 · chaque source porte son titre, son organisme, son année et son adresse",
      all(all(b["src"].get(k) for k in ("titre", "org", "annee", "norme", "url")) for b in X["bench"]))
    c("2 · le joint de poutre du SCI P398 : le boulon d'âme le plus chargé à 121,7 kN (121 imprimé)",
      abs(next(r["val"] for i, r in lignes if i == "BM1" and "le plus chargé" in r["lab"]) - 121.74) < 0.05)

    # ============================================================== 3. le calcul à la main
    for v in X["valid"]:
        for r in v["rows"]:
            c(f"3 · à la main · {r['lab'][:60]}", abs(r["ec"]) <= 1e-3, (r["hand"], r["val"]))

    # ============================================================== 4. la statique
    rng = random.Random(11)
    pire = 0.0
    egal = True
    for _ in range(60):
        nr, nc = rng.randint(1, 8), rng.randint(1, 5)
        if nr * nc == 1:
            continue
        p1, p2, e = rng.uniform(50, 120), rng.uniform(50, 120), rng.uniform(40, 200)
        Nw, Vd, Mw = rng.uniform(-200, 200), rng.uniform(-300, 300), rng.uniform(-60, 60)
        tab = MO.efforts_boulons_ame(nr, nc, p1, p2, e, Nw, Vd, Mw)
        fx, fz, mo = MO.equilibre(tab, e)
        pire = max(pire, abs(fx), abs(fz), abs(mo) / 1000)
        G = MO.groupe_ame(nr, nc, p1, p2, e, Nw, Vd, Mw)
        egal = egal and max(b["f"] for b in tab) <= G["F"] + 1e-9
        G0 = MO.groupe_ame(nr, nc, p1, p2, e, 0.0, Vd, Mw)
        t0 = MO.efforts_boulons_ame(nr, nc, p1, p2, e, 0.0, Vd, Mw)
        egal = egal and pres(max(b["f"] for b in t0), G0["F"], 1e-9)
    c("4 · le corps libre des éclisses est en équilibre (ΣFx, ΣFz, ΣM nuls) sur 60 tirages", pire < 1e-8, pire)
    c("4 · le boulon le plus chargé du tableau signé est celui que le moteur vérifie (égal sans effort normal, jamais au-dessus)", egal)
    s = MO.section(270, 280, 8, 13, 24)
    c("4 · la section du HEA 280 : A = 97,26 cm², I = 13 670 cm⁴, W_pl = 1 112 cm³ (catalogue, à 0,1 %)",
      abs(s["A"] / 9726 - 1) < 1e-3 and abs(s["I"] / 136.7e6 - 1) < 1e-3 and abs(s["Wpl"] / 1112e3 - 1) < 1e-3, s)
    ok = True
    for _ in range(40):
        Nd, Md = rng.uniform(-500, 500), rng.uniform(-200, 200)
        Fs, Fi = (MO.effort_semelle(X_, Nd, Md, 270, 13, s["kN_w"]) for X_ in ("s", "i"))
        ok = ok and pres(Fs + Fi + Nd * s["kN_w"], Nd, 1e-9) and pres((Fi - Fs) / 2 * (270 - 13) / 1000, Md, 1e-9)
    c("4 · les deux semelles et l'âme redonnent N ; les deux semelles redonnent M (elles reprennent tout le moment)", ok)

    # ============================================================== 5. les signes
    a, b_ = calc(combis=cas(0, 88, 22.88)), calc(combis=cas(0, -88, -22.88))
    c("5 · moment et tranchant inversés : les mêmes taux (joint symétrique)", all(pres(taux(a)[k], taux(b_)[k], 1e-9) for k in taux(a)))
    c("5 · … et la semelle tendue change de côté", "inférieure" in a.ck["stn_f"].vals and "supérieure" in b_.ck["stn_f"].vals,
      (a.ck["stn_f"].vals, b_.ck["stn_f"].vals))
    v = calc(combis=cas(0, -88, 22.88))
    c("5 · tranchant seul inversé : les mêmes taux", all(pres(taux(a)[k], taux(v)[k], 1e-9) for k in taux(a)))
    t, k_ = calc(combis=cas(200, 88, 22.88)), calc(combis=cas(-200, 88, 22.88))
    # (une vérification INACTIVE n'a pas de taux : elle compte pour zéro — le contrôle rougit, il ne plante pas ; une
    # mutation du partage de N « passait » ici par une TypeError, sans que son vrai contrôle, « 4 · », soit lu)
    def taux_de(R_, k):
        x = R_.ck.get(k)
        return x.eta if (x is not None and x.active and x.eta is not None) else 0.0
    c("5 · la traction charge la section nette de la semelle, la compression la soulage",
      taux_de(t, "stn_f") > taux_de(a, "stn_f") > taux_de(k_, "stn_f") > 0)
    c("5 · la compression charge le couvre-joint comprimé", taux_de(k_, "cce_f") > taux_de(a, "cce_f") > taux_de(t, "cce_f") > 0)
    c("5 · la traction de l'âme active sa rupture de bloc ; la compression non", t.ck["abl"].active and not k_.ck["abl"].active)
    c("5 · traction pure : les deux semelles tendues, aucune compression vérifiée",
      not calc(combis=cas(500, 0, 0)).ck["cce_f"].active and calc(combis=cas(500, 0, 0)).ck["cte_f"].active)

    # ============================================================== 6. le moment de chaque section
    oui, non = calc(opt_mx="Oui"), calc(opt_mx="Non")
    changes = {k for k in taux(oui) if not pres(taux(oui)[k], taux(non)[k], 1e-12)}
    c("6 · l'option M + V·x ne change que la semelle et l'âme au droit de leurs derniers boulons", changes == {"stn_f", "avm"}, changes)
    g = oui.grp.s
    c("6 · effort de la semelle à sa dernière rangée : (M + |V|·x)/(h − tf), x = g/2 + e1,b + (n − 1)·p1 = 105 mm",
      g.x_fin == 105 and pres(oui.ck["stn_f"].Ed, (22.88 + 88 * 0.105) * 1000 / 257, 1e-9), (g.x_fin, oui.ck["stn_f"].Ed))
    sans_v = (calc(opt_mx="Oui", combis=cas(0, 0, 22.88)), calc(opt_mx="Non", combis=cas(0, 0, 22.88)))
    c("6 · sans effort tranchant, l'option ne change rien", all(pres(taux(sans_v[0])[k], taux(sans_v[1])[k], 1e-12) for k in taux(sans_v[0])))
    c("6 · les boulons transmettent l'effort de la semelle À L'AXE, option ou non", pres(oui.ck["bv_f"].Ed, 22.88e3 / 257 / 4, 1e-9))

    # ============================================================== 7. les dispositions des couvre-joints
    ext, inte, deux = (calc(dis_s=d, tpi_s=12, bpi_s=110) for d in E.DISPOSITIONS)
    c("7 · un plan de cisaillement en extérieur ou en intérieur, deux avec les deux", (ext.grp.s.plans, inte.grp.s.plans, deux.grp.s.plans) == (1, 1, 2))
    c("7 · deux plans : la résistance des boulons double", pres(deux.ck["bv_f"].Rd, 2 * ext.ck["bv_f"].Rd) and pres(deux.ck["bv_f"].Ed, ext.ck["bv_f"].Ed))
    # (24/12/2026, SUIT — ECLI-01 : « deux plans » était comparé à « intérieur seul », qui a désormais son propre bras)
    c("7 · deux plans : chaque jeu de plats reprend la moitié de l'effort (traction et pression diamétrale)",
      pres(deux.ck["cte_f"].Ed, ext.ck["cte_f"].Ed / 2) and pres(deux.ck["pde_f"].Ed, ext.ck["pde_f"].Ed / 2)
      and pres(deux.ck["cti_f"].Ed, ext.ck["cte_f"].Ed / 2) and pres(deux.ck["pdi_f"].Ed, ext.ck["pde_f"].Ed / 2))
    c("7 · la semelle porte tout l'effort du boulon, quelle que soit la disposition", pres(deux.ck["pdf_f"].Ed, ext.ck["pdf_f"].Ed))
    c("7 · intérieur seul : pas de vérification du couvre-joint extérieur, et l'inverse",
      not inte.ck["cte_f"].active and inte.ck["cti_f"].active and ext.ck["cte_f"].active and not ext.ck["cti_f"].active)
    c("7 · demi-plats intérieurs : section nette 2 × (b_i − d0) × t", pres(inte.grp.s.res_i["An"], 2 * (110 - 22) * 12))
    c("7 · un demi-plat intérieur trop large entre dans le congé : alerte bloquante",
      any(x.id == "bi_s" and x.block for x in calc(dis_s=E.INT, bpi_s=120).alerts) and inte.geo_ok)
    asym = calc(sym="Non", dis_i=E.DEUX, tpi_i=12, bpi_i=110, nr_i=3, combis=cas(0, 88, 22.88) + cas(0, -88, -22.88, "inverse"))
    c("7 · semelles réglées à part : deux jeux de vérifications, chacun avec sa géométrie",
      "bv_s" in asym.ck and "bv_i" in asym.ck and "bv_f" not in asym.ck and asym.grp.i.nb == 6 and asym.grp.s.nb == 4
      and pres(asym.ck["bv_s"].Ed / asym.ck["bv_i"].Ed, 6 / 4))

    # ============================================================== 8. files, rangées, colonnes
    F0 = 22.88e3 / 257
    c("8 · boulons de semelle : effort F/(files × rangées), de 1 à 8 rangées et pour 2 ou 4 files",
      all(pres(calc(nr_s=n, nf_s=f, w_s=110, p2_s=55, bpe_s=280).ck["bv_f"].Ed, F0 / (n * int(f)))
          for n in range(1, 9) for f in E.FILES))
    lg = calc(nr_s=8)
    c("8 · assemblage long (Lj = 420 mm > 15·d) : βLf = 1 − (Lj − 15d)/(200d) = 0,97", pres(lg.grp.s.bLf, 1 - 120 / 4000) and calc(nr_s=6).grp.s.bLf == 1)
    c("8 · quatre files : la section nette retire quatre trous", pres(calc(nf_s="4", w_s=110, p2_s=55).grp.s.Afn, (280 - 4 * 22) * 13))
    ok, decro = True, True
    for nc in range(1, 6):
        prec = None
        for nr in range(1, 9):
            if nr * nc == 1:
                continue
            R = calc(nr_w=nr, nc_w=nc, p1_w=24, hp_w=190, boulon_u="M12", e2b_w=30, e2_w=30, p2_w=40)
            ok = ok and math.isfinite(R.ck["bv_w"].Ed) and R.ame.n == nr * nc
            decro = decro and (prec is None or R.ck["bv_w"].Ed < prec + 1e-9)
            prec = R.ck["bv_w"].Ed
    c("8 · groupe d'âme de 1 à 8 rangées × 1 à 5 colonnes : calculé, et chaque rangée de plus soulage le boulon le plus chargé", ok and decro)
    c("8 · une seule colonne : l'excentricité est celle de la colonne, e = g/2 + e2,b", calc(nc_w=1).ame.e == 45 and calc(nc_w=2).ame.e == 75)
    c("8 · longueurs déduites : couvre-joint et éclisse de 290 mm", (oui.grp.s.Lp, oui.ame.Lp) == (290, 290))

    # ============================================================== 9. les catégories
    A_, B_, C_ = (calc(cat=k, classe_boulon="10.9", mu_s=0.5) for k in "ABC")
    c("9 · catégorie A : pas de vérification au glissement", not A_.ck["gl_f"].active and not A_.ck["gl_w"].active)
    c("9 · catégorie B : glissement sous les efforts de service (ELU / 1,4), γM3,ser",
      pres(B_.ck["gl_f"].Ed, B_.ck["bv_f"].Ed / 1.4) and pres(B_.ck["gl_f"].Rd, 1 * 1 * 0.5 * 0.7 * 1000 * 245 / 1000 / 1.1))
    c("9 · catégorie C : glissement sous les efforts ELU, γM3 ; deux surfaces sur l'âme",
      pres(C_.ck["gl_f"].Ed, C_.ck["bv_f"].Ed) and pres(C_.ck["gl_f"].Rd, 0.5 * 171.5 / 1.25) and pres(C_.ck["gl_w"].Rd, 2 * 0.5 * 171.5 / 1.25))
    c("9 · catégorie C : la section nette plafonnée par A_net·f_y/γM0 (EN 1993-1-1 §6.2.3(4))",
      pres(C_.ck["cte_f"].Rd, min(C_.grp.s.res_e["Npl"], C_.grp.s.res_e["Nu"], C_.grp.s.res_e["Nnet"])) and C_.ck["cte_f"].Rd <= A_.ck["cte_f"].Rd)
    c("9 · catégorie B avec des boulons 4.6 : refusée", any(x.id == "cat_cl" and x.block for x in calc(cat="B", classe_boulon="4.6").alerts))
    c("9 · tige lisse dans le plan de cisaillement : αv = 0,6 et l'aire de la tige", pres(calc(filet="Non").Fv_Rd, 0.6 * 800 * 314.2 / 1.25 / 1000))

    # ============================================================== 10. un cas NON OK
    ko = calc(combis=cas(0, 600, 150))
    c("10 · efforts six fois plus grands : NON VÉRIFIÉ, la vérification en cause est nommée",
      not ko.verified and ko.eta_max > 1 and ko.gov is not None and "NON VÉRIFIÉ" in ko.statut and not ko.gov.ok, (ko.statut, ko.eta_max))
    geo = calc(e1_s=20)
    c("10 · une pince sous 1,2·d0 : NON VÉRIFIÉ même si toutes les résistances passent",
      not geo.verified and not geo.dist_ok and any(x.id == "dist_e1_s" and x.block for x in geo.alerts), geo.statut)
    c("10 · le texte de la note dit le statut, le taux et la vérification qui gouverne",
      "NON VÉRIFIÉ" in T.construire_texte(ko) and ko.gov.label in T.construire_texte(ko))

    # ============================================================== 11. alertes et Tableau 3.3
    def alerte(ident, bloque, **k):
        return any(x.id == ident and x.block == bloque for x in calc(**k).alerts)
    c("11 · files trop près de l'âme : la rondelle porte sur le congé", alerte("conge_s", True, w_s=80) and not alerte("conge_s", True))
    c("11 · éclisses plus hautes que l'âme droite", alerte("hp_w", True, hp_w=200) and not alerte("hp_w", True))
    c("11 · rangées qui ne tiennent pas dans l'éclisse", alerte("e1_w", True, p1_w=80))
    c("11 · un seul boulon d'âme", alerte("un_boulon", True, nr_w=1, nc_w=1))
    c("11 · aucune combinaison", alerte("combis", True, combis=[]))
    c("11 · coefficient partiel nul : aucun verdict", alerte("gamma", True, gamma_M2=0) and not calc(gamma_M2=0).verified)
    c("11 · couvre-joint plus large que la semelle : un avis", alerte("be_s", False, bpe_s=300))
    c("11 · couvre-joints plus faibles que la semelle : un avis", alerte("rec_s", False, tpe_s=10) and not alerte("rec_s", False))
    c("11 · boulons non précontraints : l'avis de glissement, absent en catégorie C", alerte("glisse", False) and not alerte("glisse", False, cat="C", classe_boulon="10.9"))
    c("11 · joint très faible (2 M12 4.6 par semelle) : sous 25 % de la poutre, un avis",
      alerte("res_min", False, boulon_u="M12", classe_boulon="4.6", nr_s=1, e1_s=30, e1b_s=30))
    # la note « sans les taux » retire tout pourcentage d'une phrase (note_kit.masquer_taux) : un avis écrit « = 20 % de
    # Mpl,Rd » y sortait coupé en deux. Aucun avis ni titre du moteur ne porte donc de « % » ; celui-ci compare deux moments
    faible = calc(boulon_u="M12", classe_boulon="4.6", nr_s=1, e1_s=30, e1b_s=30)
    a_min = next((x for x in faible.alerts if x.id == "res_min"), None)
    m_min = a_min and re.match(r"Mj,Rd = ([\d,]+) kNm < 0,25·Mpl,Rd = ([\d,]+) kNm \(SCI P398 §4\.3 étape 6\)\.$", a_min.why)
    textes_avis = [x.msg + " " + (x.why or "") for k in ({}, dict(boulon_u="M12", classe_boulon="4.6", nr_s=1, e1_s=30, e1b_s=30), dict(bpe_s=300),
                                                         dict(tpe_s=10), dict(w_s=80), dict(p1_w=80), dict(cat="C"))
                   for x in calc(**k).alerts if not x.id.startswith("dist_")] + list(NT.TITRES_ALERTES.values())
    c("11 · l'avis de résistance minimale compare deux moments (« Mj,Rd = … kNm < 0,25·Mpl,Rd = … kNm ») ; aucun avis ni titre "
      "d'alerte ne porte de « % » : la note sans les taux les garde entiers",
      m_min is not None and abs(float(m_min.group(1).replace(",", ".")) - faible.classe.Mj) < 0.051
      and abs(float(m_min.group(2).replace(",", ".")) - 0.25 * faible.classe.Mpl) < 0.051 and faible.classe.Mj < 0.25 * faible.classe.Mpl
      and len(textes_avis) > 20 and not [t for t in textes_avis if "%" in t or NK.masquer_taux(t) != t],
      (a_min and a_min.why, [t for t in textes_avis if "%" in t or NK.masquer_taux(t) != t][:2]))
    ids = {x.id for x in oui.dist}
    c("11 · Tableau 3.3 : treize distances contrôlées sur le cas du bureau, toutes conformes",
      len(oui.dist) == 13 and oui.dist_ok and {"e1_s", "e1b_s", "p1_s", "pj_s", "e2f_s", "e2e_s", "w_s", "e1_w", "p1_w", "e2_w", "e2b_w", "p2_w", "pj_w"} == ids, ids)
    c("11 · entraxe au-delà de min(14t ; 200 mm) : non conforme", not calc(p1_w=120, hp_w=300, profil_P="HEA 400").dist_ok)

    # ============================================================== 12. les substitutions imprimées
    jeux = [M.compute(B.BUREAU), oui, deux, inte, asym, B_, C_, t, k_, lg, calc(els="Oui"), calc(t_fo=10), calc(nf_s="4", w_s=110, p2_s=55),
            calc(tpe_s=8, e1b_s=60), calc(els="Oui", cat="B", classe_boulon="10.9", combis=cas(150, -60, -30))]
    jeux += [M.compute(b["inp"], b["mat"]) for b in B.BENCH]
    n_sub = sum(len(FO.toutes(R)) for R in jeux)
    c("12 · chaque ligne imprimée, réévaluée avec ses nombres imprimés, redonne le résultat du moteur (plus de 1 500 lignes)",
      n_sub > 1500 and not any(subs_ko(R) for R in jeux), (n_sub, [subs_ko(R)[:2] for R in jeux if subs_ko(R)]))
    c("12 · chaque vérification active imprime au moins une ligne et son taux",
      all(len(FO.lignes(R, ck)) >= 2 and FO.lignes(R, ck)[-1][-1].nom == "η" for R in jeux for ck in R.checks if ck.active))
    c("12 · plusieurs combinaisons : chaque vérification nomme celle qui la gouverne", "inverse" in " ".join(ck.vals for ck in asym.checks))

    # ============================================================== 13. flambement du couvre-joint comprimé
    mince = calc(tpe_s=8, e1b_s=60)
    fl = mince.grp.s.res_e["fl"]
    c("13 · couvre-joint mince (p/t = 130/8 > 9ε) : flambement entre boulons, χ < 1, γM1",
      fl["requis"] and fl["chi"] < 1 and pres(mince.ck["cce_f"].Rd, fl["chi"] * 280 * 8 * 235 / 1.0 / 1000), fl)      # (24/12/2026, CROI-04 : γM1 1,10 → 1,00)
    c("13 · l'entraxe déterminant est celui du joint, 2·e1,b + g", mince.grp.s.p_max == 130 and oui.grp.s.p_max == 90)
    c("13 · couvre-joint de 15 mm (p/t = 6 ≤ 9ε) : pas de flambement, A·f_y/γM0", not oui.grp.s.res_e["fl"]["requis"] and pres(oui.ck["cce_f"].Rd, 987.0))

    # ============================================================== 14. fourrure
    c("14 · fourrure de 10 mm (> d/3) : βp = 9d/(8d + 3tp) = 0,947 ; 6 mm : sans effet",
      pres(calc(t_fo=10).grp.s.bp, 180 / 190) and calc(t_fo=6).grp.s.bp == 1 and pres(calc(t_fo=10).ck["bv_f"].Rd, 94.08 * 180 / 190))

    # ============================================================== 15. contraintes de service
    els = calc(els="Oui")
    c("15 · option de service : Von Mises des éclisses divisé par 1,4, limite f_y/1,5 (f_y nominale)",
      pres(els.ck["els_ec"].Ed, els.ck["evm"].Ed / 1.4) and pres(els.ck["els_ec"].Rd, 235 / 1.5) and els.ck["els_am"].active)
    c("15 · … semelle et couvre-joints en service", els.ck["els_se_f"].active and els.ck["els_cj_f"].active
      and pres(els.ck["els_se_f"].Ed, els.ck["stn_f"].Ed * 1000 / 1.4 / els.grp.s.Afn))
    c("15 · sans l'option : aucune vérification de service", not any(ck.active for ck in oui.checks if ck.grp == VE.G_ELS))
    c("15 · les vérifications de service ne sont pas « essentielles » (note courte)", not any(ck.ess for ck in els.checks if ck.grp == VE.G_ELS))

    # ============================================================== 16. le classement du joint
    cl = oui.classe
    c("16 · moment résistant du joint : 4 boulons en simple cisaillement × (h − tf) = 96,7 kN·m, 37 % de M_pl,Rd — résistance partielle",
      pres(cl.Mj, 4 * 94.08 * 0.257) and abs(cl.rapport - 0.370) < 1e-3 and not cl.pleine and cl.pos.limite == "cisaillement des boulons", dict(cl))
    for R in (oui, deux, inte, calc(nr_s=6, boulon_u="M27", classe_boulon="10.9", e1_s=60, e1b_s=60, p1_s=90, tpe_s=10)):
        sens = "pos"
        Rm = M.compute(dict(R.u, combis=cas(0, 0, R.classe[sens].M), opt_mx="Non"))
        semelle = max(ck.eta for ck in Rm.checks if ck.active and ck.grp in (VE.G_BS, VE.G_CJ, VE.G_SE))
        c(f"16 · sous M = M_j,Rd seul, la pièce de semelle la plus chargée est à 100 % ({R.classe[sens].limite})", pres(semelle, 1.0, 1e-9), semelle)

    # ============================================================== 17. robustesse
    rng = random.Random(7)
    n_ok = n_ver = 0
    faux = []
    for _ in range(300):
        u = tirage(rng)
        R = M.compute(u)
        n_ok += 1
        n_ver += bool(R.verified)
        if R.verified and not (R.geo_ok and R.dist_ok and all(ck.ok for ck in R.checks if ck.active)):
            faux.append(u)
        if not all(ck.eta == ck.eta and ck.eta >= 0 for ck in R.checks if ck.active):
            faux.append(u)
        if R.geo_ok and R.dist_ok and subs_ko(R):
            faux.append(("subs", subs_ko(R)[:1], u))
    c("17 · 300 joints tirés au sort sur le catalogue : calculés, cohérents, substitutions exactes ; des vérifiés et des refusés",
      n_ok == 300 and not faux and n_ver >= 50 and n_ok - n_ver >= 50, (n_ok, n_ver, faux[:1]))
    degeneres = [dict(tpe_s=0), dict(bpe_s=0), dict(p1_s=0), dict(w_s=0), dict(hp_w=0), dict(tp_w=0), dict(gamma_M0=0), dict(gamma_M2=-1),
                 dict(profil_P=PERSO), dict(nr_w=1, nc_w=1), dict(e1_s=0, e1b_s=0), dict(combis=[]), dict(boulon_u="M36"), dict(w_s=1000)]
    c("17 · saisies dégénérées (épaisseur nulle, coefficient nul, profilé vide…) : jamais d'exception, jamais « vérifié »",
      all(not calc(**k).verified for k in degeneres))
    reg = VE.Registre()
    reg.proposer("x", float("nan"), 1.0, "c", lambda: [])
    reg.proposer("y", 1.0, float("nan"), "c", lambda: [])
    reg.proposer("z", 5.0, 0.0, "c", lambda: [])
    c("17 · une grandeur indéterminée ou une résistance nulle n'est jamais « vérifiée » (taux infini)",
      all(reg.pire[k]["eta"] >= INF for k in "xyz"), {k: reg.pire[k]["eta"] for k in "xyz"})
    c("17 · nombres de rangées et de colonnes bornés (8 et 5)", calc(nr_s=99).grp.s.nr == 8 and calc(nc_w=99, nr_w=0).ame.nc == 5 and calc(nr_w=0).ame.nr == 1)
    lourd = calc(combis=[{"nom": f"c{i}", "N": i, "V": 10 * i, "M": 5 * i} for i in range(12)])
    c("17 · douze combinaisons : la plus chargée gouverne chaque vérification", lourd.cas_gouv == 11 and len(lourd.cas) == 12 and lourd.gov is not None)
    try:
        calc(combis=[{}] * 13)
        trop = False
    except ValueError:
        trop = True
    c("17 · treize combinaisons : refusées", trop)

    # ============================================================== 19. l'écriture des signes
    mauvais = []
    for kw in (dict(combis=cas(0, 88, -22.88)), dict(combis=cas(-150, 60, -45)), dict(combis=cas(120, -60, 45)),
               dict(combis=cas(-70, -52, -30.51), sym="Non", dis_i=E.DEUX), dict(combis=cas(-70, 52, 30), els="Oui", cat="B", classe_boulon="10.9")):
        R = calc(**kw)
        mauvais += [FO.rendre(s_) for _k, s_ in FO.toutes(R) if DEUX_SIGNES.search(FO.rendre(s_))]
    c("19 · moment négatif, compression, tranchant inversé : aucune substitution n'écrit deux signes à la suite", not mauvais, mauvais[:2])
    R = calc(combis=cas(-70, 52, -30.51))
    lig = {k: FO.rendre(s_) for k, s_ in FO.toutes(R) if s_.nom in ("F", "Ff")}
    c("19 · semelle supérieure tendue sous M = −30,51 kN·m, N = −70 kN : « F = −MEd/(h − tf) − |NEd|·(1 − Aw/A)/2 = 30,51 × 10³/(270 − 13) − 70 × … »",
      lig["cte_f"].startswith("F = −MEd/(h − tf) − |NEd|·(1 − Aw/A)/2 = 30,51 × 10³/(270 − 13) − 70 × 0,3997 = 90,74 kN"), lig["cte_f"])
    c("19 · … semelle inférieure comprimée : « F = MEd/(h − tf) − |NEd|·… = −30,51 × 10³/(270 − 13) − 70 × … = −146,69 kN »",
      lig["cce_f"] == "F = MEd/(h − tf) − |NEd|·(1 − Aw/A)/2 = −30,51 × 10³/(270 − 13) − 70 × 0,3997 = −146,69 kN", lig["cce_f"])
    c("19 · … la semelle au droit de sa dernière rangée : « Ff = (−MEd + |VEd|·x)/(h − tf) − |NEd|·… = (30,51 + 52 × 105/10³) × 10³/… »",
      lig["stn_f"].startswith("Ff = (−MEd + |VEd|·x)/(h − tf) − |NEd|·(1 − Aw/A)/2 = (30,51 + 52 × 105/10³) × 10³/(270 − 13) − 70 × "), lig["stn_f"])

    # ============================================================== 20. les pièces sans résistance
    R = calc(nr_w=5)                               # cinq rangées à 65 mm dans des éclisses de 190 mm : e1 = −35 mm
    c("20 · rangées hors des éclisses (e1 = −35 mm) : la pression diamétrale et les contraintes des éclisses sont REFUSÉES "
      "(résistance nulle, taux infini) — un αb négatif mis au carré rendait 0,5 % « vérifié »",
      all(R.ck[k].eta >= INF and not R.ck[k].ok and R.ck[k].Rd == 0 for k in ("pd_e", "evm")) and not R.verified,
      {k: (R.ck[k].eta, R.ck[k].Rd) for k in ("pd_e", "evm")})
    R = calc(hp_w=60, nr_w=3, p1_w=65, els="Oui")
    c("20 · éclisses plus basses que leurs trous (section nette négative) : cisaillement net, contraintes et service refusés",
      all(R.ck[k].eta >= INF and not R.ck[k].ok for k in ("ecn", "evm", "els_ec")), {k: R.ck[k].eta for k in ("ecn", "evm", "els_ec")})
    reg = VE.Registre()
    reg.proposer("a", 0.2, 1.0, "c", lambda: [], valide=False)
    reg.proposer("b", 0.0, 50.0, "c", lambda: [], valide=False)
    c("20 · une pièce déclarée sans résistance est refusée, même sous un effort nul", all(reg.pire[k]["eta"] >= INF and reg.pire[k]["Rd"] == 0 for k in "ab"))
    b_, t_ = PI.pire_bloc([dict(nom="sain", part=1.0, Veff=500.0), dict(nom="sans résistance", part=1.0, Veff=-20.0)], 100.0)
    c("20 · rupture de bloc : un mode sans résistance (aire négative) est le pire, jamais écarté par son taux négatif",
      b_["nom"] == "sans résistance" and t_ >= INF, (b_["nom"], t_))

    # ============================================================== 21. le prédimensionnement
    d0 = E.defaults()
    X = PR.chercher(d0)
    base = M.compute(d0).u
    s0 = X.solutions[0] if X.solutions else None
    resume = [(s_.boulon, s_.boulons, round(s_.eta, 3)) for s_ in X.solutions]
    c("21 · efforts de la note du bureau : une solution par diamètre qui convient, la conseillée en M20 — 20 boulons, semelles 2 × 2, âme 2 × 1",
      s0 is not None and len(X.solutions) >= 5 and len({s_.boulon for s_ in X.solutions}) == len(X.solutions)
      and (s0.boulon, s0.boulons, s0.u["nf_s"], s0.u["nr_s"], s0.u["nr_w"], s0.u["nc_w"]) == ("M20", 20, "2", 2, 2, 1) and s0.cible, resume)
    c("21 · chaque solution est VÉRIFIÉE par le calcul complet : recalculée seule, elle redonne son taux, sa géométrie est valide",
      all(s_.R.verified and s_.R.geo_ok and s_.R.dist_ok and pres(M.compute(s_.u).eta_max, s_.eta) and M.compute(s_.u).verified for s_ in X.solutions))
    c("21 · une solution ne change que ses boulons, ses groupes et ses plats — ni le profilé, ni un acier, ni le jeu, ni un effort, "
      "ni la catégorie, ni la disposition des couvre-joints",
      all({k for k in base if s_.u[k] != base[k]} <= CHANGEABLES for s_ in X.solutions), [sorted({k for k in base if s_.u[k] != base[k]} - CHANGEABLES) for s_ in X.solutions][:1])
    c("21 · jamais une seule rangée sur une semelle ; le compte des boulons est celui du moteur",
      all(s_.u["nr_s"] >= 2 and PR.boulons(s_.u) == s_.R.n_boulons == s_.boulons for s_ in X.solutions))
    c("21 · les règles de détail de l'écran : M20 → e1 = e1,b = 40 mm, p1 = 60 mm (1,8·d0 et 2,7·d0 au multiple de 5 supérieur) ; "
      "couvre-joint 280 × 15, éclisses 190 × 8 (au moins la semelle, au moins l'âme)",
      s0 is not None and (s0.u["e1_s"], s0.u["e1b_s"], s0.u["p1_s"], s0.u["bpe_s"], s0.u["tpe_s"], s0.u["hp_w"], s0.u["tp_w"]) == (40, 40, 60, 280, 15, 190, 8), s0 and dict(s0.u))
    c("21 · la recherche est déterministe", resume == [(s_.boulon, s_.boulons, round(s_.eta, 3)) for s_ in PR.chercher(d0).solutions])
    X2 = PR.chercher(dict(d0, combis=cas(0, 150, 120)))
    t2 = X2.solutions[0] if X2.solutions else None
    c("21 · M = 120, V = 150 : l'âme percée de la poutre plafonne à 93 % — des solutions vérifiées AU-DESSUS du taux cible, la conseillée "
      "en M20 (36 boulons), pas les cent boulons M12 qui seuls tiennent le taux cible",
      t2 is not None and t2.boulon == "M20" and not t2.cible and t2.R.verified and t2.R.gov.key == "avm"
      and any(s_.boulon == "M12" and s_.cible and s_.boulons >= 90 for s_ in X2.solutions) and t2.u["nr_w"] == 2 and t2.u["nc_w"] >= 2,
      [(s_.boulon, s_.boulons, round(s_.eta, 3), s_.cible) for s_ in X2.solutions])
    X3 = PR.chercher(dict(d0, combis=cas(300, 200, 200)))
    c("21 · N = 300, V = 200, M = 200 : aucune solution ; ce qui bloque est la POUTRE (sa semelle ou son âme percée), pas un boulon",
      not X3.solutions and X3.blocage is not None and X3.blocage.gov.grp in (VE.G_SE, VE.G_AM) and not X3.blocage.R.verified,
      X3.blocage and (X3.blocage.gov.grp, X3.blocage.gov.key))
    X4 = PR.chercher(dict(d0, profil_P="IPE 80", combis=cas(0, 5, 1)))
    c("21 · IPE 80 : aucun boulon ne loge dans la semelle — ni solution, ni blocage, aucun diamètre essayé",
      not X4.solutions and X4.blocage is None and X4.graines == 0, (len(X4.solutions), X4.graines))
    X5 = PR.chercher(dict(d0, combis=[]))
    c("21 · sans combinaison : aucune solution, et le calcul refusé est rendu (son alerte « combis »)",
      not X5.solutions and X5.blocage is None and X5.geometrie is not None and any(a.id == "combis" for a in X5.geometrie.alerts))
    X6 = PR.chercher(dict(d0, sym="Non", dis_i=E.DEUX, combis=cas(0, 60, 40)))
    t6 = X6.solutions[0] if X6.solutions else None
    c("21 · semelles différentes (inférieure : extérieur + intérieur) : le M20 passe — ses plats de 8 mm sont portés à 10 mm pour "
      "l'entraxe w ≤ 14·t, la file n'étant pas ramenée hors des demi-plats",
      t6 is not None and t6.boulon == "M20" and (t6.u["w_i"], t6.u["tpe_i"], t6.u["tpi_i"]) == (140, 10, 10) and t6.u["dis_i"] == E.DEUX
      and {"M20", "M22", "M24"} <= {s_.boulon for s_ in X6.solutions}, t6 and (t6.boulon, t6.u["w_i"], t6.u["tpe_i"], t6.u["tpi_i"]))
    X7 = PR.chercher(dict(d0, dis_s=E.INT, combis=cas(0, 60, 40)))
    t7 = X7.solutions[0] if X7.solutions else None
    c("21 · demi-plats intérieurs seuls : deux plats de 110 × 20 (section ≥ celle de la semelle, 280 × 13), deux plans de cisaillement… un seul : η vérifié",
      t7 is not None and (t7.u["bpi_s"], t7.u["tpi_s"]) == (110, 20) and 2 * 110 * 20 >= 280 * 13 and t7.R.verified, t7 and (t7.u["bpi_s"], t7.u["tpi_s"]))
    X8 = PR.chercher(d0, budget=3)
    c("21 · budget de calculs épuisé : la recherche s'arrête et le dit (« complet » faux)", not X8.complet and X8.essais <= 4, (X8.complet, X8.essais))

    # ============================================================== 22. un Mj,Rd nul ou négatif (lot DH, étape 4, reliquat 14)
    # des couvre-joints de 60 mm sous des boulons à 120 d'entraxe : la pression diamétrale du plat n'existe pas
    Rn = M.compute(dict(E.defaults(), bpe_s=60, bpe_i=60))
    cl = Rn.classe
    from acier.assemblages.poutre_poutre.eclisses import note as NO_, texte as TX_
    ph, tx = NO_.phrase_resistance(Rn), "\n".join(TX_.construire_texte(Rn))
    c("22 · Mj,Rd négatif : le moteur NOMME le cas (« Mj,Rd non défini : … ») et ne classe pas le joint ; la note et le texte "
      "écrivent ce nom, jamais « Mj,Rd = −… kNm » ni « résistance partielle »",
      cl.Mj < 0 and not cl.defini and cl.nom == "non classé" and cl.non_defini.startswith("Mj,Rd non défini : ")
      and cl.non_defini in ph and "partielle" not in ph and "Mj,Rd = -" not in ph + tx
      and "Mj,Rd = −" not in ph + tx, (cl.Mj, cl.nom, ph))
    return out


# ====================================================================== les constats du second audit (23/12/2026)
# chacun avec l'état qui l'a montré, puis la relation générale balayée sur le catalogue ou sur des joints tirés au sort ;
# ``c(nom, vrai, détail)`` pose un contrôle (``controles_audit``)
def _bras_des_plats(c):
    """23. Le bras des couvre-joints (ECLI-01)."""
    a144 = M.compute(dict(HEM, combis=cas(0, 0, 144)))
    a172 = M.compute(dict(HEM, tpi_s=25, nr_s=6, combis=cas(0, 0, 172)))
    c("23 · HEM 200, demi-plats intérieurs seuls 2 × 77 × 40, M = 144 : F = 144 000/130 = 1 107,7 kN, les boulons à 147,2 % — "
      "NON VÉRIFIÉ (98,1 % « Conforme » au bras h − tf)",
      not a144.verified and pres(a144.ck["bv_f"].Ed * 8, 144e3 / 130) and pres(a144.ck["bv_f"].eta, 144e3 / 130 / (8 * 94.08))
      and a144.gov.key == "bv_f" and pres(a144.ck["cti_f"].Ed, 144e3 / 130), (a144.gov.key, a144.eta_max))
    c("23 · … 2 × 77 × 25, 6 rangées, M = 172 : F = 172 000/145 = 1 186,2 kN pour 930,6 kN, 127,5 % — NON VÉRIFIÉ (94,8 % avant)",
      not a172.verified and pres(a172.gov.eta, 172e3 / 145 / (0.9 * 2 * 55 * 25 * 470 / 1.25 / 1000)) and a172.gov.key == "cti_f",
      (a172.gov.key, a172.eta_max))
    c("23 · … la semelle de la poutre, au droit de sa dernière rangée, garde h − tf (la poutre y est entière) ; le bloc que les "
      "boulons lui arrachent prend leur effort",
      pres(a144.ck["stn_f"].Ed, 144e3 / 195) and pres(a144.ck["sbl_f"].Ed, 144e3 / 130), (a144.ck["stn_f"].Ed, a144.ck["sbl_f"].Ed))
    L = {k: [FO.rendre(s_) for ligne in FO.lignes(a144, a144.ck[k]) for s_ in ligne] for k in ("bv_f", "cti_f")}
    c("23 · le bras se lit et se refait : « z = h − 2·tf − tp,i = 220 − 2 × 25 − 40 = 130 mm », « F = MEd/z = 144 × 10³/130 = 1107,69 kN »",
      all(x in L["cti_f"] for x in ("z = h − 2·tf − tp,i = 220 − 2 × 25 − 40 = 130 mm", f"F = MEd/z = 144 × 10³/130 = 1{FINE}107,69 kN"))
      and "z = h − 2·tf − tp,i = 220 − 2 × 25 − 40 = 130 mm" in L["bv_f"], L["cti_f"][:2])
    # la relation générale : à l'axe du joint, les efforts des couvre-joints, chacun à sa VRAIE distance de l'axe, équilibrent N
    # et au moins M — chaque profilé du catalogue avec quatre des neuf couples de dispositions, cinq efforts ; une fois sur deux
    # les plats du bas ont d'autres épaisseurs que ceux du haut (deux plats dehors compris)
    couples, plats = list(itertools.product(E.DISPOSITIONS, repeat=2)), [(10, 15), (20, 8), (35, 8), (15, 15)]
    efforts_ = [(0, 50), (0, -50), (300, 50), (-300, 50), (300, 0)]
    manque, n_rel, gab, vus_ = [], 0, set(), set()
    for i_, p in enumerate(DB["profils"]):
        for j_, (ti, te) in enumerate(plats):
            ds_, di_ = couples[(i_ + 2 * j_) % 9]
            bas = dict(sym="Non", tpi_i=plats[j_ - 1][0], tpe_i=plats[j_ - 1][1]) if j_ % 2 else {}
            R = joint_du_profil(p, ds_, di_, ti, te, [dict(nom=f"c{k}", N=float(n), V=0.0, M=float(m)) for k, (n, m) in enumerate(efforts_)],
                                t_fo=8 if (i_ + j_) % 3 == 0 else 0, **bas)
            n_rel += 1
            vus_.add((ds_, di_, bool(bas)))
            gab |= {k for k in ("court", "inegal") if R.bras[k]}
            d_ = {X: sum(q * y for q, y in v.values()) for X, v in distances(R).items()}
            guide, vrai = R.h_P - R.tf_P, d_["s"] + d_["i"]
            if vrai <= 0:                                  # des demi-plats qui se rejoignent : aucun moment ne passe
                manque += [(p["n"], ds_, di_, "bras nul vérifié")] if R.verified else []
                continue
            for cc in R.cas:
                somme = pres(cc.F_s + cc.F_i + cc.N_w, cc.N)
                juste = abs(moment_des_plats(R, cc) - cc.M * vrai / min(guide, vrai)) <= 1e-9 * 300
                if not (somme and juste) or (cc.N == 0 and abs(cc.F_i) < abs(cc.M) * 1000 / guide * (1 - 1e-9)):
                    manque.append((p["n"], ds_, di_, ti, te, cc.N, cc.M, moment_des_plats(R, cc)))
    c(f"23 · équilibre à l'axe du joint : les efforts des couvre-joints, à leurs vraies distances, équilibrent N et au moins M — {n_rel} joints (tout "
      "le catalogue, neuf couples de dispositions, épaisseurs pareilles ou non, fourrure, cinq efforts) ; et sous M seul jamais moins que M/(h − tf)",
      n_rel == 4 * len(DB["profils"]) and len(vus_) == 18 and gab == {"court", "inegal"} and not manque, (n_rel, len(vus_), gab, manque[:2]))
    # N seul, un plat dehors en haut (20 mm), des demi-plats dedans en bas (40 mm). À la main : A = 2 × 206 × 25 + 170 × 15 + (4 − π) × 18²
    # = 13 128 mm² ; N·(1 − Aw/A) = 1 800 × (1 − 2 550/13 128) = 1 450,4 kN ; zsup = 110 + 10 = 120, zinf = 110 − 25 − 20 = 65 mm ;
    # les plats du bas : 1 450,4 × 120/185 = 940,8 kN pour 752,6 : 125,0 % (par moitié : 725,2 kN, 96,4 % « vérifié »)
    N1 = 1800 * (1 - 2550 / (2 * 206 * 25 + 170 * 15 + (4 - math.pi) * 18 ** 2))
    mixte = dict(HEM, sym="Non", dis_s=E.EXT, tpe_s=20, bpe_s=206, dis_i=E.INT, **{k + "_i": HEM[k + "_s"] for k in ("tpi", "bpi", "w", "nr", "e1", "e1b", "p1")})
    R = M.compute(dict(mixte, combis=cas(1800, 0, 0)))
    c("23 · HEM 200, plat dehors en haut, demi-plats dedans en bas, N = 1 800 : 940,8 kN en bas et 509,6 en haut — 125,0 %, NON VÉRIFIÉ (725,2 "
      "par moitié : 96,4 % « vérifié », 39,9 kN·m non équilibrés)",
      not R.verified and pres(R.cas[0].F_i, N1 * 120 / 185) and pres(R.cas[0].F_s, N1 * 65 / 185) and pres(R.ck["bv_i"].eta, N1 * 120 / 185 / 752.64), (R.cas[0].F_s, R.cas[0].F_i, R.eta_max))
    L = [FO.rendre(s_) for ligne in FO.lignes(R, R.ck["bv_i"]) for s_ in ligne]
    c("23 · … et la part se refait à la main : zsup, zinf, z, puis « F = MEd/z + NEd·(1 − Aw/A)·zsup/(zsup + zinf) = … + 1800 × 0,5227 = 940,78 kN »",
      L[:3] == ["zsup = h/2 + tp/2 = 220/2 + 20/2 = 120 mm", "zinf = h/2 − tf − tp,i/2 = 220/2 − 25 − 40/2 = 65 mm", "z = zsup + zinf = 120 + 65 = 185 mm"]
      and L[3] == f"F = MEd/z + NEd·(1 − Aw/A)·zsup/(zsup + zinf) = 0 × 10³/185 + 1{FINE}800 × 0,5227 = 940,78 kN", L[:4])
    L = [FO.rendre(s_) for ligne in FO.lignes(R, R.ck["bv_s"]) for s_ in ligne]
    c("23 · … en haut aussi, à la distance de l'autre semelle : « F = −MEd/z + NEd·(1 − Aw/A)·zinf/(zsup + zinf) = … + 1800 × 0,2831 = 509,59 kN »",
      L[3] == f"F = −MEd/z + NEd·(1 − Aw/A)·zinf/(zsup + zinf) = 0 × 10³/185 + 1{FINE}800 × 0,2831 = 509,59 kN" and pres(1800 * 0.2831, N1 * 65 / 185, 1e-4), L[:4])
    # deux plats dehors, 160 × 10 en haut et 160 × 40 en bas (relecture, R-01). À la main, HEA 160 : A = 2 × 160 × 9 + 134 × 6 + (4 − π) × 15²
    # = 3 877 mm² ; 600 × (1 − 804/3 877) = 475,6 kN ; zsup = 76 + 5 = 81, zinf = 76 + 20 = 96 mm ; en haut 475,6 × 96/177 = 257,9 kN
    N2 = 600 * (1 - 804 / (2 * 160 * 9 + 134 * 6 + (4 - math.pi) * 15 ** 2))
    HEA160 = dict(E.defaults(), profil_P="HEA 160", boulon_u="M16", sym="Non", hp_w=100, tp_w=8, nr_w=2, nc_w=2, p1_w=50, p2_w=50, e2b_w=40, e2_w=40, combis=cas(600, 0, 0),
                  **{k + "_" + X: v for X in "si" for k, v in dict(tpe=10, bpe=160, w=90, nr=2, e1=35, e1b=35, p1=50).items()})
    R, R0 = M.compute(dict(HEA160, tpe_i=40)), M.compute(HEA160)
    c("23 · HEA 160, plats dehors de 10 en haut et 40 en bas, N = 600 : le plat mince porte 257,9 kN pour 241,2 — 107,0 %, NON VÉRIFIÉ (237,8 par "
      "moitié : 98,6 % « Conforme ») ; épaisseurs égales : exactement la moitié",
      not R.verified and R.gov.key == "bv_s" and pres(R.cas[0].F_s, N2 * 96 / 177) and pres(R.cas[0].F_i, N2 * 81 / 177) and pres(R.eta_max, N2 * 96 / 177 / 241.152)
      and R0.verified and R0.cas[0].F_s == R0.cas[0].F_i == M.compute(dict(HEA160, sym="Oui")).cas[0].F_s and pres(R0.cas[0].F_s, N2 / 2),
      (R.eta_max, R.cas[0].F_s, R0.cas[0].F_s, R0.eta_max))
    p_ = next(q for q in DB["profils"] if q["n"] == "HEM 200")
    zs = {(d_, ti, te): joint_du_profil(p_, d_, d_, ti, te, cas(0, 0, 50)).bras.z
          for d_, ti, te in ((E.EXT, 40, 25), (E.INT, 25, 25), (E.DEUX, 40, 15), (E.DEUX, 15, 40), (E.DEUX, 15, 15))}
    c("23 · HEM 200 (h − tf = 195 mm) : dehors 195 ; dedans 220 − 50 − 25 = 145 ; dehors 15 et dedans 40 : 195 − (40 − 15)/2 = 182,5 ; "
      "le plat du dehors au moins aussi épais : 195", list(zs.values()) == [195, 145, 182.5, 195, 195], zs)
    # Mj,Rd : le moment sous lequel la plus chargée des lignes de semelle atteint 100 %, à ces bras-là
    faux_, vus_, _l = ecarts_mjrd(random.Random(231), 60, cat="A")
    c("23 · Mj,Rd, dans les deux sens, est le moment qui porte la plus chargée des lignes de semelle à 100 % — 60 joints, les trois "
      "dispositions, semelles pareilles ou réglées à part", len(vus_) == 6 and not faux_, (vus_, faux_[:2]))
    # le prédimensionnement en « Intérieur » : HEB 300 S355 sous M = 380 (une solution sur cinq à 103 % réels avant), HEM 200
    # sous M = 170 (la seule, un M16 dit à 94 %, en valait 127) — l'effort refait à la main : M/(h − 2·tf − tp,i). Qu'il y ait
    # des solutions sur le HEM 200 : contrôle 29
    ouverts = {"HEB 300": (380, 300 - 2 * 19), "HEM 200": (170, 220 - 2 * 25)}
    sol = {}
    for nom_, (Md, h2) in ouverts.items():
        for s_ in PR.chercher(dict(E.defaults(), profil_P=nom_, nuance_P="S355", nuance_s="S355", nuance_w="S355", dis_s=E.INT, combis=cas(0, 20, Md))).solutions:
            g, r = s_.R.grp.s, s_.R.grp.s.res_i
            sol[(nom_, s_.boulon)] = Md * 1000 / (h2 - g.ti) / min(g.nb * g.Fv_b, r["Npl"], r["Nu"], r["Nc"])
    c("23 · le prédimensionnement ne propose plus de joint « Intérieur » que ce bras refuse : HEB 300 et HEM 200, chaque solution refaite à la main",
      {k[0] for k in sol} == set(ouverts) and len(sol) >= 7 and all(v <= 1 for v in sol.values()), sol)


def _une_rangee(c):
    """24. Une seule rangée, un seul plan (ECLI-02)."""
    HEA = dict(E.defaults(), profil_P="HEA 200", tpe_s=8, bpe_s=200, nr_s=1, e1_s=65, e1b_s=50, w_s=110, hp_w=130, tp_w=8, nr_w=2, nc_w=2,
               p1_w=70, p2_w=60, e2b_w=45, e2_w=45)
    R = M.compute(dict(HEA, combis=cas(0, 0, 31)))
    Fb_ = 31e3 / 180 / 2
    c("24 · HEA 200, plat 200 × 8, une rangée de 2 M20, M = 31 : 86,1 kN par boulon pour 1,5 × 360 × 20 × 8/1,25 = 69,1 kN dans le plat — "
      "124,6 %, NON VÉRIFIÉ (75,9 % sans le plafond, « Conforme » 91,5 %) ; la semelle à 99,7 %",
      not R.verified and R.gov.key == "pde_f" and pres(R.ck["pde_f"].eta, Fb_ / 69.12) and pres(R.ck["pdf_f"].eta, Fb_ / 86.4), (R.gov.key, R.eta_max))
    L = [FO.rendre(s_) for ligne in FO.lignes(R, R.ck["pde_f"]) for s_ in ligne]
    c("24 · … le plafond est écrit dans la ligne (« Fb,Rd = min(k1·αb, 1,5)·fu·d·tp/γM2 = … = 69,12 kN »), sa clause dans la référence, les "
      "deux rondelles dans la formule — une fois",
      any(x.startswith("Fb,Rd = min(k1·αb, 1,5)·fu·d·tp/γM2 = min(2,5 × 0,985, 1,5) × 360 × 20 × 8/1,25/10³ = 69,12 kN") for x in L)
      and all("§3.6.1(10)" in R.ck[k].ref and "rondelles sous la tête et sous l'écrou" in R.ck[k].formula for k in ("pdf_f", "pde_f"))
      and not any("rondelle" in x.formula or "3.6.1(10)" in x.ref for x in calc().checks), L)
    R = M.compute(dict(HEA, profil_P="IPE 300", bpe_s=150, classe_boulon="10.9", w_s=90, hp_w=240, nr_w=3, p1_w=80, combis=cas(0, 0, 52)))
    c("24 · IPE 300, plat 150 × 8, 2 M20 10.9, M = 52 : 89,9 kN par boulon pour 69,1 : 130,0 % (« Conforme » 93,5 % avant)",
      pres(R.ck["pde_f"].eta, 52e3 / 289.3 / 2 / 69.12) and not R.verified, R.ck["pde_f"].eta)
    rng, faux_, vus_ = random.Random(24), [], collections.Counter()
    for k_ in range(160):
        u, R = joint_admis(rng, **(dict(nr_s=1, nr_i=1) if k_ % 2 else {}))
        for g in ([R.grp.s] if R.sym else [R.grp.s, R.grp.i]):
            une = g.nr == 1 and g.plans == 1
            for t, fu, r in [(R.tf_P, R.fu_P, g.pf)] + [(g["t" + p_], g["fu_" + p_], g["res_" + p_]["pd"]) for p_ in "ei" if g["a_" + p_]]:
                unite = fu * R.d_b * t / u["gamma_M2"] / 1000
                vus_["plafonné" if une and r["k1"] * r["ab"] > 1.5 else "une rangée" if une else "au-delà de 1,5" if r["k1"] * r["ab"] > 1.5 else "ordinaire"] += 1
                if not pres(r["Fb"], (min(1.5, r["k1"] * r["ab"]) if une else r["k1"] * r["ab"]) * unite):
                    faux_.append((u["profil_P"], g.nr, g.plans, r["k1"] * r["ab"], r["Fb"] / unite))
    c("24 · la relation : une rangée et un plan, Fb,Rd ≤ 1,5·fu·d·t/γM2 dans la semelle comme dans le plat ; deux rangées ou deux plans, la valeur du "
      "Tableau 3.4, au-delà de 1,5 comprise — 160 joints tirés", not faux_ and min(vus_[k] for k in ("plafonné", "une rangée", "au-delà de 1,5", "ordinaire")) >= 10, (vus_, faux_[:3]))


def _noms_egaux(c):
    """25. Deux combinaisons de même nom (ECLI-03)."""
    trois = [(0.0, 88.0, 22.88), (0.0, 15.0, 5.0), (0.0, 185.0, 20.0)]
    seules = {x: calc(combis=cas(*x)).eta_max for x in trois}
    faux_, noms_ = [], set()
    for ordre in itertools.permutations(trois):
        R = calc(combis=[cas(*x, nom="ELU 3")[0] for x in ordre])
        g_, t_ = R.cas[R.cas_gouv], R.cas[R.cas_de["bv_w"]].tab
        noms_ |= {x.nom for x in R.cas}
        if [round(x.eta, 12) for x in R.cas] != [round(seules[x], 12) for x in ordre] or (g_.V, g_.M) != (185.0, 20.0) \
                or not pres(max(b["f"] for b in t_), R.ck["bv_w"].Ed) or R.ck["avn"].ed_saisi is not True or g_.nom not in R.gov.vals:
            faux_.append((ordre, [round(100 * x.eta, 1) for x in R.cas], g_.V))
    c("25 · trois combinaisons « ELU 3 » (V 88, 15 et 185) dans les six ordres : chaque ligne a SON taux (50,3 · 8,9 · 97,4 %), V 185 gouverne "
      "toujours, et le tableau des boulons d'âme est le sien (68,04 kN)", not faux_ and pres(seules[trois[2]], 0.9738, 1e-4), (faux_[:2], seules))
    c("25 · leurs noms s'écrivent avec leur rang (« ELU 3 (n° 1) »…) ; un nom seul reste tel quel ; deux noms longs coupés au 40e caractère "
      "se distinguent aussi", noms_ == {f"ELU 3 (n° {i_})" for i_ in (1, 2, 3)} and calc(combis=cas(nom="A") + cas(nom="B")).cas[1].nom == "B"
      and len({x.nom for x in calc(combis=cas(nom="ELU 6.10b vent dominant sud-ouest, neige " + "a" * 9) + cas(nom="ELU 6.10b vent dominant sud-ouest, neige " + "b" * 9)).cas}) == 2,
      noms_)
    rng, faux_ = random.Random(25), []
    for _ in range(40):
        ec = [(rng.choice([0, 1]) * rng.uniform(-200, 200), rng.uniform(-90, 90), rng.uniform(-60, 60)) for _i in range(3)]
        u, R = joint_admis(rng, cat=rng.choice("ABC"), combis=[cas(*x, nom="ELU")[0] for x in ec])
        for x, l_ in zip(ec, R.cas):
            if not pres(l_.eta, M.compute(dict(u, combis=cas(*x))).eta_max, 1e-12):
                faux_.append((u["profil_P"], x, l_.eta))
    c("25 · la relation : sur 40 joints tirés, le taux d'une combinaison ne dépend pas des autres, même toutes de même nom", not faux_, faux_[:2])


def _mjrd_categorie_c(c):
    """26. Mj,Rd en catégorie C (ECLI-04)."""
    R = M.compute(dict(E.defaults(), cat="C"))
    Mg_ = 4 * 0.3 * 0.7 * 800 * 245 / 1.25 / 1000 * 0.257
    c("26 · note neuve en catégorie C : Mj,Rd = 4 × 0,3 × 0,7 × 800 × 245/1,25 × 0,257 = 33,8 kN·m, « glissement à l'ELU » — 13 % de Mpl,Rd "
      "(96,7 kN·m, 37 %, avant) ; l'avis « sous le quart de la poutre » sort, et la note écrit ce moment",
      pres(R.classe.Mj, Mg_) and abs(Mg_ - 33.85) < 0.01 and R.classe.pos.limite == R.classe.neg.limite == "glissement à l'ELU"
      and abs(R.classe.rapport - 0.1295) < 1e-3 and any(x.id == "res_min" for x in R.alerts) and "Mj,Rd = 33,8 kNm" in T.construire_texte(R),
      (R.classe.Mj, R.classe.pos.limite, R.classe.rapport))
    faux_, vus_, l_ = ecarts_mjrd(random.Random(261), 45, cat="C")
    f2_, _v, l2_ = ecarts_mjrd(random.Random(262), 25, cat="C", classe_boulon="10.9", mu_s=0.5, k_s=1, nr_s=8, nr_i=8)
    c("26 · la relation tient en catégorie C comme en A : sous M = Mj,Rd, la plus chargée des lignes de semelle — glissement et section nette à fy "
      "compris — vaut 100 % (70 joints ; le glissement limite, ou les pièces quand il y a assez de boulons)",
      not faux_ and not f2_ and l_["glissement à l'ELU"] >= 30 and l2_["traction"] + l2_["section nette de la semelle"] >= 10, (l_, l2_, (faux_ + f2_)[:2]))
    rng, faux_ = random.Random(263), []
    for _ in range(12):
        u, R = joint_admis(rng, cat="B")
        if M.compute(dict(u, cat="A")).classe.Mj != R.classe.Mj:
            faux_.append(u["profil_P"])
    c("26 · catégorie B : le glissement est une limite de service, Mj,Rd reste celui de la catégorie A", not faux_, faux_)


def _contours_de_bloc(c):
    """27. Tous les contours de rupture de bloc (ECLI-05)."""
    R = M.compute(dict(E.defaults(), profil_P="HEA 300", tpe_s=8, bpe_s=300, boulon_u="M16", nf_s="4", nr_s=2, e1_s=35, e1b_s=35, p1_s=50, w_s=95, p2_s=55,
                       hp_w=200, nr_w=3, nc_w=2, p1_w=70, p2_w=50, e2b_w=40, e2_w=40, combis=cas(0, 0, 128)))
    bloc = R.ck["cbe_f"]
    c("27 · HEA 300, plat 300 × 8, quatre files, M = 128 : les deux bandes entre les files cèdent à 422,3 kN pour 463,8 — 109,8 %, NON VÉRIFIÉ "
      "(« Conforme » 98,1 % avant), et la vérification nomme ce contour",
      not R.verified and R.gov is bloc and pres(bloc.Rd, (360 * 592 / 1.25 + 235 * 1856 / math.sqrt(3)) / 1000) and pres(bloc.Ed, 128e3 / 276)
      and bloc.vals.endswith("deux bandes entre les files"), (R.gov.key, R.eta_max, bloc.vals))
    L = [FO.rendre(s_) for ligne in FO.lignes(R, bloc) for s_ in ligne]
    c("27 · … les deux aires se refont : « 2 × (55 − 18) × 8 = 592 mm² », « 4 × (35 + (2 − 1) × 50 − (2 − 0,5) × 18) × 8 = 1856 mm² »",
      any("2 × (55 − 18) × 8 = 592 mm²" in x for x in L) and any(f"4 × (35 + (2 − 1) × 50 − (2 − 0,5) × 18) × 8 = 1{FINE}856 mm²" in x for x in L), L)
    R = M.compute(dict(E.defaults(), profil_P="HEA 300", hp_w=160, tp_w=8, nr_w=2, nc_w=2, p1_w=100, p2_w=60, e2b_w=50, e2_w=40, combis=cas(400, 60, 20)))
    L = [FO.rendre(s_) for ligne in FO.lignes(R, R.ck["ecb"]) for s_ in ligne]
    Vb_, Nw_ = (360 * 608 / 1.25 + 235 * 2144 / math.sqrt(3)) / 1000, 400 * R.kN_w
    c("27 · éclisses d'âme 160 × 8 sous N = 400 : les deux rives, 466,0 kN (650,3 par le bloc entre les rangées) — l'interaction, ses aires et le nom "
      "du contour sont écrits", pres(R.ck["ecb"].eta, 60 / R.ame.Vb + Nw_ / Vb_) and R.ck["ecb"].vals == "deux rives sous Nw" and not subs_ko(R)
      and any(x == "Ant,N = 2·2·(e1 − d0/2)·tp = 2 × 2 × (30 − 22/2) × 8 = 608 mm²" for x in L) and any(f"= 2{FINE}144 mm²" in x for x in L), (R.ck["ecb"].vals, L))
    rng, faux_, vus_ = random.Random(27), [], collections.Counter()
    for _ in range(150):
        u, R = joint_admis(rng, combis=cas(200, 60, 10))
        w, d0, blocs = R.ame, R.d_0, []
        for g in ([R.grp.s] if R.sym else [R.grp.s, R.grp.i]):
            files = [-y for y in reversed(g.ys)] + list(g.ys)
            blocs.append(("semelle", g.blocs_f, pire_contour([-R.b_P / 2] + files + [R.b_P / 2], d0, R.tf_P, g.Lv_f, R.fu_P, R.fy_P, R.u, tenus=(g.m,))))
            if g.a_e:
                blocs.append(("plat", g.res_e["blocs"], pire_contour([-g.be / 2] + files + [g.be / 2], d0, g.te, g.Lv_p, g.fu_e, g.fy_e, R.u)))
            if g.a_i:
                blocs.append(("demi-plat", g.res_i["blocs"], pire_contour([g.ya] + list(g.ys) + [g.yb], d0, g.ti, g.Lv_p, g.fu_i, g.fy_i, R.u, k_rive=0.5, symetrique=False)))
        rangees, lh = [-w.hp / 2] + list(w.ys) + [w.hp / 2], (w.nc - 1) * w.p2 - (w.nc - 0.5) * d0
        blocs += [("éclisses", [w.bloc_N], pire_contour(rangees, d0, 2 * w.tp, w.e2 + lh, w.fu, w.fy, R.u)),
                  ("âme", [w.bloc_Na], pire_contour(rangees, d0, R.tw_P, w.e2b + lh, R.fu_P, R.fy_P, R.u, tenus=(0, w.nr)))]
        for nom_, b_, v in blocs:
            Rd, mode = min((x["Veff"] / x["part"], x["nom"]) for x in b_)
            vus_[(nom_, "deux bandes" if "deux bandes" in mode else "deux rives de n" if mode.startswith("deux rives de") else "deux rives" if "rives" in mode else "autre")] += 1
            if not pres(Rd, v):
                faux_.append((u["profil_P"], nom_, mode, Rd, v))
        if subs_ko(R):
            faux_.append((u["profil_P"], subs_ko(R)[:1]))
    c("27 · la relation : le pire bloc du moteur est le pire de TOUS les contours énumérés — semelle, plat, demi-plats, éclisses d'âme et âme sous N, 150 "
      "joints tirés — et chaque ligne imprimée redonne son résultat",
      not faux_ and min(vus_[k] for k in (("plat", "deux bandes"), ("semelle", "deux bandes"), ("éclisses", "deux bandes"), ("éclisses", "deux rives"),
                                          ("éclisses", "deux rives de n"), ("âme", "deux bandes"))) >= 3, (vus_, faux_[:3]))


def _effort_illisible(c):
    """28. Un effort qui ne se lit pas n'est pas un effort nul (ECLI-09)."""
    lus = {x: E.combinaison(dict(V=x))["V"] for x in (88, "88", "88,5", " -35 ", 0, "0")}
    seule_, faux_ = calc(combis=cas(nom="B")).eta_max, []
    for k, x in itertools.product(("N", "V", "M"), ("88 kN", "abc", "", None, float("nan"), "inf", "1_5")):
        R = calc(combis=[dict(cas(nom="A")[0], **{k: x})] + cas(nom="B"))
        a_ = [NT.ligne_alerte(al, R) for al in R.alerts if al.block]
        if R.verified or R.cas[0][k] is not None or R.cas[0].eta <= 1 or R.cas[0].tab or not pres(R.cas[1].eta, seule_) \
                or a_ != [("Impossible — un effort manque ou ne se lit pas", f"A, {k}Ed")]:
            faux_.append((k, x, R.verified, R.cas[0], a_))
    c("28 · N, V ou M « 88 kN », vide, NaN : la combinaison n'est pas calculée, le joint n'est pas vérifié, l'effort est nommé (lu 0 avant : V "
      "illisible, 23,7 % « Conforme » au lieu de 50,3) ; l'autre combinaison garde son taux", not faux_, faux_[:2])
    R = calc(combis=cas(0, 0, 0))
    c("28 · un nombre se lit comme avant, un vrai 0 reste un 0 : un joint sans effort est vérifié, à 0 %",
      list(lus.values()) == [88, 88, 88.5, -35, 0, 0] and R.verified and R.eta_max == 0 and not any(a.id == "effort" for a in R.alerts), (lus, R.eta_max))


def _recherche_complete(c):
    """29. Le prédimensionnement trouve ce que l'écran vérifie (relecture de la part, R-02)."""
    X = PR.chercher(dict(E.defaults(), profil_P="IPE 360", dis_s=E.DEUX, combis=cas(0, 12, 72)))
    sol = {s_.boulon: (s_.u["w_s"], s_.u["bpi_s"], round(s_.eta, 3), s_.R.verified) for s_ in X.solutions}
    c("29 · IPE 360, « Extérieur + intérieur », V = 12, M = 72 : M12, M16, M20 et M22 vérifiés — demi-plats de 60, la file du M20 à 170 − 2 × 60 + "
      "2 × 1,2 × 22 = 102,8 → 105 mm (« aucun boulon ne loge » avant, la file à 85)",
      set(sol) == {"M12", "M16", "M20", "M22"} and sol["M20"][:2] == (105, 60) and all(x[3] and x[2] <= 0.9 for x in sol.values()), sol)
    X = PR.chercher(dict(HEM, combis=cas(0, 20, 170)))
    c("29 · HEM 200 S355, demi-plats intérieurs, M = 170 : M20, M22 et M24 vérifiés (« aucune solution » avant, seuls M12 et M16 essayés)",
      {s_.boulon for s_ in X.solutions} == {"M20", "M22", "M24"} and all(s_.R.verified for s_ in X.solutions), [(s_.boulon, s_.eta) for s_ in X.solutions])
    petits = {(p_, d_): [(s_.boulon, s_.u["w_s"], s_.u["bpe_s" if d_ == E.EXT else "bpi_s"]) for s_ in
                         PR.chercher(dict(E.defaults(), profil_P=p_, dis_s=d_, combis=cas(0, 5, 5))).solutions]
              for p_, d_ in (("IPE 160", E.EXT), ("IPE 180", E.INT), ("IPE 180", E.DEUX))}
    c("29 · IPE 160 et IPE 180 : la seule place d'un M12 est au millimètre — w = 50 sur un plat de 82 (rive 16 ≥ 15,6), w = 59 et des demi-plats de 33",
      petits == {("IPE 160", E.EXT): [("M12", 50, 82)], ("IPE 180", E.INT): [("M12", 59, 33)], ("IPE 180", E.DEUX): [("M12", 59, 33)]}, petits)
    # la place d'un boulon : tout le catalogue, relu sur le Tableau 3.3 ; le moteur juge une disposition posée sur cinq
    rng, faux_, vus_ = random.Random(29), [], collections.Counter()
    for p in DB["profils"]:
        P = PR._profil(M.compute(dict(E.defaults(), profil_P=p["n"])))
        for dis, b, files in itertools.product(E.DISPOSITIONS, DB["boulons"], (2, 4)):
            u = dict(E.defaults(), profil_P=p["n"], dis_s=dis)
            s_, ws = PR._semelle(u, P, b, "s", files), places(p, dis, b, files)
            vus_[(dis, files, bool(ws))] += 1
            if (s_ is not None) != bool(ws) or (ws and s_["w_s"] not in ws):
                faux_.append((p["n"], dis, b["n"], files, ws, s_))
            elif ws and rng.random() < 0.2:
                R = M.compute(dict(u, boulon_u=b["n"], **s_))
                if [x.id for x in R.dist if x.id.endswith("_s") and not x.ok and x.val < x.min] or [a.id for a in R.alerts if a.block and a.id in ("conge_s", "bi_s")]:
                    faux_.append((p["n"], dis, b["n"], files, "refusée par le moteur", s_))
    c(f"29 · la place d'un boulon : {sum(vus_.values())} cas (tout le catalogue, trois dispositions, M12 à M36, deux et quatre files) — la recherche pose le boulon dès que "
      "le Tableau 3.3 lui laisse une place, et là seulement", len(vus_) == 12 and min(vus_.values()) >= 100 and not faux_, (vus_, faux_[:3]))
    # la relation générale : un joint que l'écran vérifie à 98 %, d'un genre que la recherche essaie — elle rend ce boulon, ou mieux
    rng, faux_, vus_ = random.Random(291), [], collections.Counter()
    for i_, p in enumerate(DB["profils"]):
        dis = (E.DISPOSITIONS[i_ % 3], E.DISPOSITIONS[i_ // 3 % 3] if i_ % 5 == 0 else None)
        J = joint_a_trouver(rng, p, *dis)
        X = PR.chercher(J[1] if J else dict(E.defaults(), profil_P=p["n"], dis_s=dis[0], sym="Non" if dis[1] else "Oui", dis_i=dis[1] or E.EXT, combis=cas(0, 1, 1)))
        if J is None:
            genre = "rien ne loge" if not X.solutions and X.graines == 0 else "FAUX"
        else:
            b_, u, R = J
            lui = types.SimpleNamespace(a_verifier="", cible=False, eta=R.eta_max, taux_cible=0.9, plage=b_ in PR.PLAGE, deux_files="4" in (u["nf_s"], u["nf_i"]),
                                        reserves=PR._reserves(R, CHANGEABLES), boulons=PR.boulons(u), i=[b["n"] for b in DB["boulons"]].index(b_))
            genre = "trouvé" if b_ in {s_.boulon for s_ in X.solutions} else "battu" if X.solutions and PR.rang(X.solutions[0]) <= PR.rang(lui) else "FAUX"
        vus_[genre] += 1
        if genre == "FAUX":
            faux_.append((p["n"], dis, J and (J[0], J[1]["nf_s"], J[1]["nr_s"], J[1]["w_s"]), [s_.boulon for s_ in X.solutions]))
    c("29 · la relation : sur chaque profilé du catalogue, un joint que l'écran vérifie à 98 % (dispositions, boulon, files, rangées, plats et efforts tirés au "
      "sort) est trouvé — son boulon est dans la liste — ou battu", sum(vus_.values()) == len(DB["profils"]) and vus_["trouvé"] >= 80 and not faux_, (vus_, faux_[:3]))


def _un_nom_par_effort(c):
    """30. Un nom par effort, chaque nom défini (relecture de la part, R-04)."""
    a144 = M.compute(dict(HEM, combis=cas(0, 0, 144)))
    L = {k: [FO.rendre(s_) for ligne in FO.lignes(a144, a144.ck[k]) for s_ in ligne] for k in ("cti_f", "stn_f", "cbi_f")}
    c("30 · HEM 200, M = 144 : F = 1 107,7 kN est l'effort des couvre-joints (bras 130), Ff = 738,5 kN celui de la semelle (bras 195), Fi celui d'un demi-plat — les "
      "mêmes noms dans les lignes, la note A3, ses combinaisons et ses notations (« effort de la semelle F » avant)",
      f"F = MEd/z = 144 × 10³/130 = 1{FINE}107,69 kN" in L["cti_f"] and "Ff = MEd/(h − tf) = 144 × 10³/(220 − 25) = 738,46 kN" in L["stn_f"]
      and f"Fi = |F|/2 = 1{FINE}107,69/2 = 553,85 kN" in L["cbi_f"]
      and "effort F des couvre-joints partagé entre les n boulons" in DV.developpement(a144, a144.ck["bv_f"]).ou and N3.REF_COMBINAISONS.endswith("F : effort des couvre-joints d'une semelle")
      and "F : effort des couvre-joints d'une semelle ; Ff : effort de la semelle" in NT.NOTATIONS, (L, NT.NOTATIONS))
    mixte = dict(HEM, sym="Non", dis_s=E.EXT, tpe_s=20, bpe_s=206, dis_i=E.INT, **{k + "_i": HEM[k + "_s"] for k in ("tpi", "bpi", "w", "nr", "e1", "e1b", "p1")})
    H = [" ; ".join(x if isinstance(x, str) else x[0] for x in NO.segments_hypotheses(R)) for R in (calc(), a144, M.compute(dict(mixte, combis=cas(1200, 20, 30))))]
    c("30 · les hypothèses de la note : « les semelles reprennent tout le moment » vient du guide (P398 §4.1), le bras z et le partage de N de l'équilibre à l'axe "
      "(§2.5) ; z, zsup et zinf y sont définis (« z' » ne l'était pas, z était attribué au P398)",
      all(x.startswith("modèle prudent : les semelles reprennent tout le moment (P398 §4.1)") and "z'" not in x and x.count("P398") == 1 for x in H)
      and "F = ±M/(h − tf) + N·(1 − Aw/A)/2" in H[0] and "§2.5" not in H[0] and "F = ±M/z + N·(1 − Aw/A)/2, z leur bras à l'axe du joint (§2.5)" in H[1]
      and "F équilibre M et N à l'axe du joint (§2.5), zsup et zinf leurs distances à l'axe de la poutre" in H[2], H)
    rng, faux_, vus_ = random.Random(30), [], collections.Counter()
    for _ in range(120):
        u, R = joint_admis(rng, cat=rng.choice("ABC"), els="Oui", combis=cas(rng.choice((0, 300, -200)), 60, rng.choice((40, -40))))
        for k in [x.key for x in R.checks if x.active]:
            valeurs, dits = collections.defaultdict(set), set()
            for s_ in (s_ for ligne in FO.lignes(R, R.ck[k]) for s_ in ligne):
                dits.add(s_.nom)
                for nom_, v in [(s_.nom, s_.res)] + [x[:2] for x in s_.vals.values()]:
                    if re.fullmatch(r"\|?F(f|p|i|Ed)?\|?|z(sup|inf)?", nom_):
                        valeurs[nom_.strip("|")].add(round(abs(v), 6))
            for nom_, vs in valeurs.items():
                vus_[nom_] += 1
                if len(vs) > 1 or nom_ not in dits:
                    faux_.append((u["profil_P"], u["dis_s"], u["cat"], k, nom_, sorted(vs), "défini" if nom_ in dits else "jamais défini"))
        # (29/12/2026, étape 5 : la mise en page A4 est retirée — la suite SUIT) les lignes d'hypothèses sont celles que la
        # note A3 imprime (``N3.TYPE.hypotheses`` : les mêmes segments, rendus sobres, au même gabarit de 110 caractères)
        ls = N3.TYPE.hypotheses(R)
        if len(ls) > 4 or max(len(x) for x in ls) > 110:
            faux_.append((u["profil_P"], ls))
    c("30 · la relation : dans une même fenêtre de calcul, un nom d'effort ou de distance (F, Ff, Fp, Fi, FEd, z, zsup, zinf) a UNE valeur, et une ligne qui la donne — "
      "120 joints tirés, service compris", not faux_ and min(vus_[k] for k in ("F", "Ff", "Fp", "Fi", "FEd", "z", "zsup", "zinf")) >= 8, (vus_, faux_[:3]))


def _frottement(c):
    """31. μ au-dessus du Tableau 3.7 (ECLI-14) : l'avis des six attaches, au joint par éclisses aussi."""
    R_, faux_ = {}, []
    for cat in "ABC":
        for mu in (0.3, 0.5, 0.51, 0.6, 1.0):
            R = R_[cat, mu] = calc(cat=cat, mu_s=mu)
            if [a.block for a in R.alerts if a.id == "mu_haut"] != ([False] if cat != "A" and mu > 0.5 else []):
                faux_.append((cat, mu, [a.id for a in R.alerts]))
    lignes_ = [NT.ligne_alerte(a, R_["C", 0.6]) for a in R_["C", 0.6].alerts if a.id == "mu_haut"]
    c("31 · μ au-dessus de 0,5 en catégorie B ou C : « essais à fournir », avec sa valeur ; jusqu'à 0,5, ou en catégorie A, rien ; le calcul ne change pas",
      not faux_ and lignes_ == [("μ au-dessus du Tableau 3.7 (0,5) : essais à fournir", "μ = 0,6")]
      and pres(R_["C", 0.6].ck["gl_f"].Rd, 1.2 * R_["C", 0.5].ck["gl_f"].Rd, 1e-12), (faux_, lignes_))


AUDIT = {"23 ·": _bras_des_plats, "24 ·": _une_rangee, "25 ·": _noms_egaux, "26 ·": _mjrd_categorie_c, "27 ·": _contours_de_bloc, "28 ·": _effort_illisible,
         "29 ·": _recherche_complete, "30 ·": _un_nom_par_effort, "31 ·": _frottement}


def controles_audit(parties=tuple(AUDIT)):
    """Les contrôles des constats du second audit ; ``parties`` : ceux de quelques constats (une mutation rejoue les siens)."""
    out = []
    for p in parties:
        AUDIT[p](lambda nom, cond, info="": out.append((nom, bool(cond), info)))
    return out


def muter(nom, ancien, nouveau, attendu, jeu=controles):
    """Les contrôles (``jeu``) qui rougissent quand le texte ``ancien`` du fichier ``nom`` du moteur devient ``nouveau`` ; None si
    le texte n'y est pas une seule fois. Le module muté remplace l'original chez ceux qui le tiennent, puis l'original
    est remis, quoi qu'il arrive."""
    orig = sys.modules[PAQUET + "." + nom]
    src = open(orig.__file__, encoding="utf-8").read()
    if src.count(ancien) != 1:
        return None
    m = types.ModuleType(orig.__name__)
    m.__file__, m.__package__ = orig.__file__, orig.__package__
    exec(compile(src.replace(ancien, nouveau), orig.__file__, "exec"), m.__dict__)
    poses = []
    for x in MODULES + (sys.modules[__name__],):
        if x is orig:
            continue
        for k, v in list(vars(x).items()):
            if v is orig:
                poses.append((x, k, v, m))
            elif isinstance(v, types.FunctionType) and v.__module__ == orig.__name__ and getattr(m, v.__name__, None) is not None \
                    and vars(orig).get(v.__name__) is v:
                poses.append((x, k, v, getattr(m, v.__name__)))
    try:
        for x, k, _v, neuf in poses:
            setattr(x, k, neuf)
        rouges = MU.rouges(jeu, attendu=attendu)
    except Exception as e:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir
        rouges = [f"exception {type(e).__name__}: {e}"]
    finally:
        for x, k, v, _neuf in poses:
            setattr(x, k, v)
    return rouges


MUTATIONS = [
    ("modele", "    Mg = abs(M_w) + abs(V) * e / 1000\n", "    Mg = abs(V) * e / 1000\n", "la part de moment de l'âme oubliée", "1 ·"),
    ("modele", "abs(V) * x / 1000) * 1000, h - tf)", "0 * x / 1000) * 1000, h - tf)", "le moment pris à l'axe partout", "6 ·"),
    ("modele", "+ N * (1 - kN_w) / 2\n", "+ N * (1 - kN_w)\n", "tout l'effort normal dans chaque semelle", "4 ·"),
    ("modele", "fx, fz = dv(Nd, n) + k * y, dv(Vd, n) - k * x", "fx, fz = dv(Nd, n) + k * y, dv(Vd, n) + k * x", "le sens de rotation du groupe inversé", "4 ·"),
    ("moteur", "    g.part = 1.0 / g.plans", "    g.part = 1.0", "tout l'effort dans chaque jeu de plats", "7 ·"),
    ("moteur", "R.verified = bool(R.all_ok and R.geo_ok and R.dist_ok)", "R.verified = bool(R.all_ok)", "la géométrie hors du verdict", "10 ·"),
    ("verifs", "    g.Fv_b = g.plans * K.Fv * g.bLf * g.bp ", "    g.Fv_b = K.Fv * g.bLf * g.bp ", "un seul plan de cisaillement compté", "7 ·"),
    ("verifs", "    g.Lv_p = g.e1 + g.Lj - (g.nr - 0.5) * d0\n", "    g.Lv_p = g.e1 + g.Lj - (g.nr - 1) * d0\n", "un demi-trou de moins dans le plan de cisaillement", "3 ·"),
    ("verifs", "        ipd = hyp(dv(G[\"Fz\"] / div, r[\"Fbv\"]), dv(G[\"Fx\"] / div, r[\"Fbh\"]))\n",
     "        ipd = max(dv(G[\"Fz\"] / div, r[\"Fbv\"]), dv(G[\"Fx\"] / div, r[\"Fbh\"]))\n", "la pression diamétrale sans interaction", "1 ·"),
    ("verifs", "LIMITE_ELS = 1.5 ", "LIMITE_ELS = 1.0 ", "la limite de service à f_y", "15 ·"),
    ("verifs", "            eta = INF\n        if key not in self.pire", "            eta = 0.0\n        if key not in self.pire", "une grandeur indéterminée comptée vérifiée", "17 ·"),
    ("verifs", "    w.Ant_Ve = mn(0.5 * w.Ant_V, w.Ant_V2) ", "    w.Ant_Ve = 0.5 * w.Ant_V ", "le bloc de la dernière colonne oublié", "2 ·"),
    ("pieces", "K_ELANCEMENT_PLAT = 9.0 ", "K_ELANCEMENT_PLAT = 99.0 ", "le flambement entre boulons jamais vérifié", "13 ·"),
    ("pieces", "ALPHA_PLAT = 0.49 ", "ALPHA_PLAT = 0.21 ", "la courbe a au lieu de la courbe c", "2 ·"),
    ("pieces", "        Ant = 2 * (B / 2 - ys[k - 1] - (m - k + 0.5) * d0) * t\n", "        Ant = 2 * (B / 2 - ys[k - 1]) * t\n", "les trous oubliés dans la partie tendue du bloc", "2 ·"),
    ("verifs", "        gab += (\" + \" if N > 0 else \" - \") + \"N*kf\"\n", "        gab += \" + N*kf\"\n", "une compression écrite « + |NEd| »", "19 ·"),
    ("verifs", "    vals = dict(M=(\"−MEd\" if haut else \"MEd\", -M if haut else M))\n",
     "    vals = dict(M=(\"−MEd\" if haut else \"MEd\", M))\n", "le signe du moment de la semelle supérieure perdu à l'impression", "19 ·"),
    ("verifs", "                   valide=r[\"Fbv\"] > 0 and r[\"Fbh\"] > 0)\n", "                   valide=True)\n", "une pression diamétrale négative mise au carré", "20 ·"),
    ("verifs", "    V.proposer(\"evm\", vm, dv(w.fy, K.gM0), cas, l_evm, valide=net_e)\n", "    V.proposer(\"evm\", vm, dv(w.fy, K.gM0), cas, l_evm)\n",
     "une section nette négative acceptée", "20 ·"),
    ("verifs", "        if not valide:\n            Rd = 0.0\n", "        if not valide:\n            pass\n", "« sans résistance » sans effet", "20 ·"),
    ("pieces", "        return dv(x[\"part\"] * F, x[\"Veff\"]) if x[\"Veff\"] > 0 else INF\n", "        return dv(x[\"part\"] * F, x[\"Veff\"])\n",
     "un bloc sans résistance écarté par son taux négatif", "20 ·"),
    ("moteur", "\" kNm < \" + F(PART_MINI, 2) + \"·Mpl,Rd = \" + F(PART_MINI * out.Mpl, 1)", "\" kNm = \" + F(100 * out.rapport, 0) + \" % de Mpl,Rd = \" + F(out.Mpl, 1)",
     "l'avis de résistance minimale écrit en pourcentage (la note sans les taux le coupe)", "11 ·"),
    ("predim", "RANGEES_MINI = 2 ", "RANGEES_MINI = 1 ", "une seule rangée de semelle proposée", "21 ·"),
    ("predim", "        if not au_taux(garde):  ", "        if False:  ", "la recherche « les colonnes d'abord » retirée", "21 ·"),
    ("predim", "    groupe = (0 if x.cible else 1) if x.plage else (2 if x.cible else 3)\n", "    groupe = 0 if x.cible else 1\n",
     "cent boulons M12 conseillés devant trente-six M20", "21 ·"),
    ("predim", "                distances = all(a.id.startswith(\"dist_\") for a in R.alerts if a.block)\n", "                distances = False\n",
     "la disposition de départ jamais reprise", "21 ·"),
    ("predim", "        if x.id.startswith(\"w_\") and \"tpi_\" + k not in v:\n", "        if x.id.startswith(\"w_\"):\n",
     "la file ramenée hors des demi-plats intérieurs", "21 ·"),
    ("predim", "                    etat.refus = AttrDict(u=dict(v), R=R, gov=c)\n", "                    etat.refus = None\n", "le blocage jamais rendu", "21 ·"),
]


# chaque correction du second audit retirée (jouées sur les contrôles de leur constat : ``AUDIT``)
MUTATIONS_AUDIT = [
    ("modele", "    return h - tf if z >= h - tf - 1e-9 else max(0.0, z)\n", "    return h - tf\n", "le bras h − tf pour des demi-plats intérieurs seuls", "23 ·"),
    ("verifs", "    lim = [(F * (K.bras.z / 1000), nom) for F, nom in lim]\n", "    lim = [(F * ((K.h - K.tf) / 1000), nom) for F, nom in lim]\n",
     "Mj,Rd au bras h − tf quand les vérifications ont pris z", "23 ·"),
    ("modele", "    return dv(zi if X == \"s\" else zs, zs + zi)\n", "    return 0.5\n", "N partagé par moitié entre des plats à des distances différentes", "23 ·"),
    ("modele", "    return dv(zi if X == \"s\" else zs, zs + zi)\n", "    return dv(zs if X == \"s\" else zi, zs + zi)\n", "la règle du levier à l'envers", "23 ·"),
    ("moteur", "    z = MO.bras_plats(h, tf, zs, zi)\n",
     "    zs, zi = ((h - tf) / 2,) * 2 if R.grp.s.dis == R.grp.i.dis == EXT else (zs, zi)\n    z = MO.bras_plats(h, tf, zs, zi)\n",
     "N par moitié entre deux plats dehors d'épaisseurs différentes", "23 ·"),
    ("verifs", "        part = (\"·zinf\" if haut else \"·zsup\") ", "        part = \"·zsup\" ", "la part de N de la semelle supérieure écrite avec zsup", "23 ·"),
    ("pieces", "    k = mn(k1 * ab, K_UNE_RANGEE) if une_rangee(nr, plans) else k1 * ab\n", "    k = k1 * ab\n", "le plafond d'une seule rangée oublié", "24 ·"),
    ("pieces", "    return nr == 1 and plans == 1\n", "    return nr == 1\n", "le plafond appliqué aussi à deux plans de cisaillement", "24 ·"),
    ("moteur", "    for i, c in enumerate(u.combis):\n", "    for i, c in (([x[\"nom\"] for x in u.combis].index(y[\"nom\"]), y) for y in u.combis):\n",
     "les combinaisons rangées par leur nom", "25 ·"),
    ("entrees", "    return [nom if lus.count(nom) == 1 else f\"{nom} (n° {i + 1})\" for i, nom in enumerate(lus)]\n", "    return lus\n",
     "deux combinaisons écrites sous le même nom", "25 ·"),
    ("verifs", "        lim.append((g.nb * g.Fs_b, \"glissement à l'ELU\"))\n", "        pass\n", "Mj,Rd sans le glissement de la catégorie C", "26 ·"),
    ("verifs", "            lim.append((r[\"Nt\"] / g.part, f\"traction – {nom}\"))\n", "            lim.append((mn(r[\"Npl\"], r[\"Nu\"]) / g.part, f\"traction – {nom}\"))\n",
     "Mj,Rd sans la section nette à fy des couvre-joints", "26 ·"),
    ("verifs", "        lim.append((g.Nt_f * ((K.h - K.tf) / 1000), \"section nette de la semelle\"))\n",
     "        lim.append((mn(g.Npl_f, g.Nu_f) * ((K.h - K.tf) / 1000), \"section nette de la semelle\"))\n", "Mj,Rd sans la section nette à fy de la semelle", "26 ·"),
    ("pieces", "    if m == 2:\n        out.append(_bloc(\"deux bandes entre les files\"", "    if False:\n        out.append(_bloc(\"deux bandes entre les files\"",
     "les deux bandes entre les files oubliées", "27 ·"),
    ("pieces", "    if n > 3:\n        out.append(mode(\"deux bandes de 2 rangées\"", "    if False:\n        out.append(mode(\"deux bandes de 2 rangées\"",
     "les bandes de deux rangées oubliées dans l'âme", "27 ·"),
    ("pieces", "    if e1 is not None and n > 1:\n", "    if False:\n", "les rives des éclisses d'âme jamais rompues", "27 ·"),
    ("pieces", "    if e1 is not None and n > 3:\n", "    if False:\n", "… ni avec la moitié des rangées", "27 ·"),
    ("verifs", "(f\"{b['plans']}*\" if b[\"plans\"] > 1 else \"\")", "(\"2*\" if b[\"plans\"] > 1 else \"\")", "quatre plans de cisaillement écrits deux", "27 ·"),
    ("entrees", "    except ValueError:\n        return None\n", "    except ValueError:\n        return 0.0\n", "un effort illisible lu 0", "28 ·"),
    ("entrees", "    return v if math.isfinite(v) else None\n", "    return v if math.isfinite(v) else 0.0\n", "un effort NaN lu 0", "28 ·"),
    ("moteur", "        dict(id=\"effort\", c=bool(manquants), b=1,", "        dict(id=\"effort\", c=bool(manquants), b=0,", "un joint vérifié sans une de ses combinaisons", "28 ·"),
    ("moteur", "V.par_cas.get(i, (INF, \"\"))", "V.par_cas.get(i, (0.0, \"\"))", "une combinaison non calculée à 0 %", "28 ·"),
    ("predim", "        w_min = max(w_min, P.b - 2 * bi + 2 * K_E_MINI * d0)\n", "        pass\n", "la file jamais écartée du bord intérieur des demi-plats", "29 ·"),
    ("predim", "PAS = (5.0, 1.0) ", "PAS = (5.0,) ", "un petit profilé jamais essayé au millimètre", "29 ·"),
    ("verifs", "[[S(\"Fi\", \"Fp/2\", Fbl,", "[[S(\"F\", \"Fp/2\", Fbl,", "l'effort d'un demi-plat écrit F, comme celui des couvre-joints", "30 ·"),
    ("verifs", "effort=\"Fi\" if p == \"i\" else \"F\" if part == 1 else \"Fp\")", "effort=\"F\")", "la part des boulons d'un bloc prise de F au lieu de Fp ou Fi", "30 ·"),
    ("verifs", "F=(nom_Fp, Fp, 2), k=(\"kELS\"", "F=(\"Fp\", Fp, 2), k=(\"kELS\"", "Fp écrit en service sans être défini", "30 ·"),
    ("developpement", "\"bv\": \"effort F des couvre-joints partagé", "\"bv\": \"effort de la semelle F partagé", "F nommé « effort de la semelle » dans la note", "30 ·"),
    ("note", ", z leur bras à l'axe du joint (§2.5)\"", ", z = \" + F(b.z, 1) + \" mm (P398 §4.1)\"", "le bras z attribué au SCI P398", "30 ·"),
    ("moteur", "        *FR.alertes(u),\n", "", "un μ au-dessus du Tableau 3.7 sans un mot", "31 ·"),
]


if __name__ == "__main__":
    OK, KO = [], []
    for nom, ok, info in controles() + controles_audit():
        (OK if ok else KO).append((nom, info))
        print(("  OK    " if ok else "  ECHEC ") + nom + (f"   [{info}]" if info and not ok else ""))
    print("\n=== 18 · Mutations : chaque règle abîmée fait rougir son contrôle")
    for fichier, ancien, nouveau, quoi, attendu in MUTATIONS + MUTATIONS_AUDIT:
        rouges = muter(fichier, ancien, nouveau, attendu, (lambda: controles_audit([attendu])) if attendu in AUDIT else controles)
        # (un CONTRÔLE doit rougir : une exception du harnais n'est pas une preuve)
        ok = bool(rouges) and any(r.startswith(attendu) for r in rouges)
        nom = f"18 · mutation « {quoi} » ({fichier}.py) : un contrôle « {attendu} » rougit"
        (OK if ok else KO).append((nom, "texte introuvable" if rouges is None else rouges[:3]))
        print(("  OK    " if ok else "  ECHEC ") + nom + ("" if ok else f"   [{'texte introuvable' if rouges is None else rouges[:3]}]"))
    apres = [n for n, ok, _ in controles() + controles_audit() if not ok]
    ok = not apres or apres == [n for n, _i in KO if not n.startswith("18")]
    (OK if ok else KO).append(("18 · après les mutations, le moteur est revenu", apres[:3]))
    print(("  OK    " if ok else "  ECHEC ") + "18 · après les mutations, le moteur est revenu")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    sys.exit(1 if KO else 0)
