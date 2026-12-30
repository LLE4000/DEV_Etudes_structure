# -*- coding: utf-8 -*-
"""CE QUI VA PLUS VITE DIT LA MÊME CHOSE (30/12/2026).

Six écritures du site prennent un raccourci. Chacune est comparée ici, sur des cas tirés au hasard (graine fixe), à la même
règle écrite EN CLAIR, au bit près et sans tolérance (la quatrième : la même réponse) :

1. LA PLACE D'UN TEXTE (``rdm/placement.Placeur``) : les places prises, rangées par hauteur ; en clair, ``gene`` lue pour chacune.
2. LE MOMENT CRITIQUE (``acier/barre/mcr``) : des matrices en bande de huit et une décomposition déroulée ; en clair, les
   matrices entières, l'intégration point par point, l'élimination en boucles.
3. LA PLATINE SUR BÉTON (``platine_beton/equilibre``, ``manuel/console``) : l'axe neutre ne découpe que les rectangles qu'il
   traverse, les bandes d'une face sont gardées ; en clair, tout se découpe et se refait.
4. « PROPOSER » DU SAF (``saf/fondation_grue/verification.proposer_un``) : partir de l'épaisseur voisine ; en clair, la
   recherche entière. La réponse est la même, avec moins de dalles calculées.
5. LA CARTE DES CONTRAINTES D'UNE CORNIÈRE (``acier/corniere/moteur._maillage``) : les efforts d'une coupe lus une fois pour ses
   treize fibres ; en clair, relus à chaque fibre.
6. UN DESSIN ET SES TROIS FEUILLES : un nombre écrit d'après sa représentation (``acier/js.js_str``) ; la scène de départ peinte
   une fois, son identifiant changé d'une feuille à l'autre (``api_web/dessin_kit``) ; en clair, repeinte à chaque feuille.

Puis une ERREUR VOLONTAIRE par raccourci (``mute``) : la comparaison la voit.

    /usr/bin/python3.12 tests/test_raccourcis.py            (quelques secondes)
"""
import math
import os
import random
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier.assemblages.pied_poteau.platine_beton import equilibre as EQ  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import geometrie as GE  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import console as CO  # noqa: E402
from acier import js as JS  # noqa: E402
from acier.barre import mcr as MC  # noqa: E402
from acier.corniere import moteur as CM  # noqa: E402
from acier.corniere import schemas as CS  # noqa: E402
from acier.corniere import statique as ST  # noqa: E402
from api_web import dessin_corniere as DC  # noqa: E402
from api_web import dessin_kit as DK  # noqa: E402
from rdm import placement as PL  # noqa: E402
from saf.fondation_grue import proposition as PP  # noqa: E402
from saf.fondation_grue import verification as V  # noqa: E402

OK, KO = [], []


def chk(nom, vrai, info=""):
    (OK if vrai else KO).append((nom, info))
    print(("OK   " if vrai else "KO   ") + nom + ("" if vrai else f"  | {str(info)[:400]}"))


def mute(module, ancien, nouveau):
    """``module`` où ``ancien`` (écrit une fois) devient ``nouveau``, chargé à part."""
    source = open(module.__file__, encoding="utf-8").read()
    assert source.count(ancien) == 1, (module.__name__, ancien, source.count(ancien))
    m = types.ModuleType(module.__name__ + "_mute")
    m.__package__, m.__file__ = module.__package__, module.__file__
    sys.modules[m.__name__] = m
    exec(compile(source.replace(ancien, nouveau), module.__file__, "exec"), m.__dict__)
    return m


# ================================================================== 1. la place d'un texte
def places(M):
    """[(rang du dessin, …)] : les textes dont la première gêne n'est pas celle que ``gene`` désigne ; et le compte des textes."""
    alea, faux, n = random.Random(1), [], 0
    for k in range(260):
        pl = M.Placeur(lambda t, taille, gras=False: 0.5 * taille * len(t), pt=alea.choice((0.12, 0.3, 0.7, 1.0, 2.4)))
        L, H = alea.choice(((300, 90), (900, 420), (640, 2600)))
        for _ in range(alea.choice((6, 40, 110))):
            taille = alea.choice((0.0, 7.5, 11.5, 14.0, 23.5))
            x, y = alea.uniform(-40, L), alea.uniform(-40, H)
            haut = alea.choice((0.0, 1.1 * taille, 60.0, alea.uniform(0, 2000)))
            b = M.Boite(x, y, x + alea.choice((0.0, 30.0, 90.0, 400.0)), y + haut)
            clair = next((p for p in pl.pris if M.gene(b, taille, p[0], p[1], pl.pt)), None)
            n += 1
            if pl.premiere_gene(b, taille) != clair:
                faux.append((k, b, taille, clair))
            if clair is None or alea.random() < 0.3:
                pl.occuper(b, taille, f"t{n}")
    return faux, n


print("== 1. La place d'un texte : les rangées, et la règle lue une par une")
faux, n = places(PL)
chk(f"{n} textes sur 260 dessins tirés au hasard : la même première gêne", not faux, faux[:2])
chk("erreur volontaire : les rangées voisines oubliées, la comparaison le voit",
    bool(places(mute(PL, "marge = max(dessus, cote, 0.0) + 1.0", "marge = 0.0"))[0]))


# ================================================================== 2. le moment critique
def matrices_entieres(M, xs, gauss, EIz, EIw, GIt, ponctuelles, appuis, maintiens, zj):
    """K et K_g entières, liaisons posées, inconnues fixes ôtées ; ``maintiens`` et ``ponctuelles`` : par leur nœud."""
    nn = len(xs)
    nd = 4 * nn
    K, G = [[0.0] * nd for _ in range(nd)], [[0.0] * nd for _ in range(nd)]
    for e in range(nn - 1):
        Le = xs[e + 1] - xs[e]
        iv, ip = (4 * e, 4 * e + 1, 4 * e + 4, 4 * e + 5), (4 * e + 2, 4 * e + 3, 4 * e + 6, 4 * e + 7)
        for g, (xi, w) in enumerate(M._G4):
            N, dN, ddN = M._hermite(xi, Le)
            wt = w * Le
            My, qz = gauss[4 * e + g]
            for a in range(4):
                for b in range(4):
                    K[iv[a]][iv[b]] += wt * EIz * ddN[a] * ddN[b]
                    K[ip[a]][ip[b]] += wt * (EIw * ddN[a] * ddN[b] + GIt * dN[a] * dN[b])
                    G[iv[a]][ip[b]] += -wt * My * ddN[a] * N[b]
                    G[ip[b]][iv[a]] += -wt * My * ddN[a] * N[b]
                    G[ip[a]][ip[b]] -= wt * qz * N[a] * N[b]
                    G[ip[a]][ip[b]] += 2.0 * wt * My * zj * dN[a] * dN[b]
    for i, Pz in ponctuelles:
        G[4 * i + 2][4 * i + 2] -= Pz
    fixes = set()
    for bout, i in ((appuis[0], 0), (appuis[1], nn - 1)):
        fixes |= {"fourche": {4 * i, 4 * i + 2}, "encastre": {4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3}, "libre": set()}[bout]
    if set(appuis) == {"fourche", "libre"}:
        i = 0 if appuis[0] == "fourche" else nn - 1
        if all(k == i for k, _ in maintiens):
            fixes.add(4 * i + 1)
    for i, z in maintiens:
        if 4 * i in fixes:
            continue
        for A in (K, G):
            for j in range(nd):
                A[4 * i + 2][j] += z * A[4 * i][j]
            for j in range(nd):
                A[j][4 * i + 2] += z * A[j][4 * i]
        fixes.add(4 * i)
    libres = [i for i in range(nd) if i not in fixes]
    return [[[A[i][j] for j in libres] for i in libres] for A in (K, G)]


def elimination(A):
    """La décomposition LDLᵀ d'une matrice entière, en boucles : (pivots négatifs, mantisse, exposant du déterminant)."""
    bas, d = [], []
    for i in range(len(A)):
        u = []
        for j in range(i + 1):
            s = A[i][j]
            for k in range(j - 1, -1, -1):
                s -= u[k] * (bas[j][k] if j < i else u[k] / d[k])
            u.append(s)
        bas.append([x / p for x, p in zip(u, d)])
        d.append(u[i] if u[i] != 0.0 else -1e-300)
    mantisse, exposant = 1.0, 0
    for s in d:
        m, e = math.frexp(s)
        mantisse, exposant = mantisse * m, exposant + e
        if abs(mantisse) < 1e-150:
            m, e = math.frexp(mantisse)
            mantisse, exposant = m, exposant + e
    return sum(s < 0 for s in d), mantisse, exposant


def moments_critiques(M):
    """Ce qui diffère de l'écriture en clair, sur des tronçons tirés au hasard ; et le compte des décompositions."""
    alea, faux, n = random.Random(2), [], 0
    for k in range(90):
        L = alea.uniform(800.0, 14000.0)
        xs = tuple(M._noeuds(L, [alea.uniform(0, L) for _ in range(alea.choice((0, 0, 1, 2)))], alea.choice((2, 4, 6))))
        nn = len(xs)
        EIz, EIw, GIt = 210000 * 10 ** alea.uniform(5, 9), 210000 * alea.choice((0.0, 10 ** alea.uniform(8, 13))), 81000 * 10 ** alea.uniform(4, 8)
        gauss = [(alea.uniform(-1e8, 1e8), alea.choice((0.0, alea.uniform(-2000, 2000)))) for _ in range(4 * (nn - 1))]
        ponctuelles = [(alea.randrange(nn), alea.uniform(-1e6, 1e6)) for _ in range(alea.choice((0, 0, 1, 2)))]
        appuis = alea.choice((("fourche", "fourche"), ("encastre", "libre"), ("libre", "fourche"), ("encastre", "fourche"), ("fourche", "libre")))
        maintiens = tuple((alea.randrange(nn), alea.uniform(-300, 300)) for _ in range(alea.choice((0, 0, 1, 1, 2, 3))))
        zj = alea.choice((0.0, 0.0, alea.uniform(-80, 80)))
        Ke, Ge = matrices_entieres(M, xs, gauss, EIz, EIw, GIt, ponctuelles, appuis, maintiens, zj)
        K, G = M._elastique(xs, EIz, EIw, GIt, appuis, maintiens), M._geometrique(xs, gauss, ponctuelles, appuis, maintiens, zj)
        for nom, bande, entiere in (("K", K, Ke), ("K_g", G, Ge)):
            if [list(r) for r in bande] != [[e[i - j] if i >= j else 0.0 for j in range(8)] for i, e in enumerate(entiere)]:
                faux.append((k, nom, appuis, maintiens))
        for t in (0.0, alea.uniform(0, 1), 10 ** alea.uniform(-3, 3)):
            n += 1
            clair = elimination([[a + t * b for a, b in zip(ra, rb)] for ra, rb in zip(Ke, Ge)])
            if M._decomposition(K, G, t) != clair:
                faux.append((k, "décomposition", t, M._decomposition(K, G, t), clair))
    return faux, n


print("== 2. Le moment critique : la bande déroulée, et les matrices entières")
faux, n = moments_critiques(MC)
chk(f"90 tronçons tirés au hasard (appuis, maintiens, charges, Wagner) : les mêmes matrices, {n} décompositions égales au bit près", not faux, faux[:2])
for quoi, ancien, nouveau in (
        ("un terme de la décomposition oublié", " - u6 * r5[0] - u7 * r5[1]", " - u6 * r5[0]"),
        ("les pivots décalés d'un rang", "u5 / p5, u6 / p6, u7 / p7", "u5 / p5, u6 / p7, u7 / p6"),
        ("la colonne d'un maintien oubliée", "            ligne[v + 2] += z * ligne[v]\n", "            pass\n")):
    chk(f"erreur volontaire : {quoi}, la comparaison le voit", bool(moments_critiques(mute(MC, ancien, nouveau))[0]))


# ================================================================== 3. la platine sur béton
def axe_en_clair(rects, tiges, FtRd, N, fjd, theta):
    """La profondeur de l'axe neutre qui équilibre N : chaque rectangle découpé, chaque tige relue, à chaque pas."""
    nx, ny = math.cos(theta), math.sin(theta)
    bords = [nx * x + ny * y for (x0, y0, x1, y1) in rects for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    bords += [nx * x + ny * y for (x, y) in tiges]
    lo, hi = min(bords) - 1.0, max(bords) + 1.0

    def effort(d):
        C = 0.0
        for (x0, y0, x1, y1) in rects:
            part = GE.clip([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], nx, ny, d)
            if len(part) >= 3:
                C += fjd * GE.moments(part)[0]
        return C - sum(F if d - (nx * x + ny * y) > 0.0 else 0.0 for F, (x, y) in zip(FtRd, tiges))
    if N > effort(lo) + 1e-6 or N < effort(hi) - 1e-6:
        return None
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if effort(mid) > N else (lo, mid)
    return 0.5 * (lo + hi)


def platine(alea):
    """Une platine tirée au hasard : (ses appuis comprimés, ses tiges, leur résistance, f_jd)."""
    b, h, t, c = alea.uniform(150, 400), alea.uniform(150, 600), alea.uniform(8, 30), alea.uniform(10, 60)
    rects = [(-b / 2 - c, h / 2 - t - c, b / 2 + c, h / 2 + c), (-b / 2 - c, -h / 2 - c, b / 2 + c, -h / 2 + t + c),
             (-t / 2 - c, -h / 2 + t + c, t / 2 + c, h / 2 - t - c)][:alea.choice((1, 3, 3))]
    ex, ey = b / 2 + c + alea.uniform(20, 80), h / 2 + c + alea.uniform(20, 80)
    tiges = [(x, y) for x in (-ex, ex) for y in alea.choice(((-ey, ey), (-ey, 0.0, ey)))]
    return rects, tiges, [alea.choice((0.0, 9e4, 141e3, 3e5))] * len(tiges), alea.uniform(6, 40)


def axes_neutres(E):
    """Les orientations dont la profondeur (ou le refus) n'est pas celle de l'écriture en clair ; et leur compte."""
    alea, faux, n = random.Random(3), [], 0
    for k in range(40):
        rects, tiges, FtRd, fjd = platine(alea)
        aire = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)
        N = alea.uniform(-1.1 * sum(FtRd), 1.1 * aire * fjd)
        for theta in [alea.uniform(0, 2 * math.pi) for _ in range(5)] + [0.0, math.pi / 2, math.pi]:
            n += 1
            p, d = E.point_frontiere(rects, tiges, FtRd, N, fjd, theta), axe_en_clair(rects, tiges, FtRd, N, fjd, theta)
            if (p and p["d"]) != d or (p and p != E.point_frontiere(rects, tiges, FtRd, N, fjd, theta)):
                faux.append((k, theta, p and p["d"], d))
    return faux, n


def bandes(C):
    """Les faces et les cercles dont la bande la plus sollicitée n'est pas celle de l'écriture en clair ; et leur compte."""
    alea, faux, n = random.Random(4), [], 0
    for k in range(60):
        B, H = alea.uniform(200, 700), alea.uniform(200, 700)
        plaque, R = (-B / 2, -H / 2, B / 2, H / 2), alea.uniform(30, 90)
        autres = [(-B / 4, H / 8, B / 4, H / 8 + 12), ("c", 0.0, -H / 8, R)][:alea.choice((0, 1, 2))]
        polys = [[(-B / 2, -H / 2), (B / 2, -H / 2), (B / 2, alea.uniform(-H / 4, H / 2)), (-B / 2, alea.uniform(-H / 4, H / 2))]]
        polys = [p[::alea.choice((1, -1))] for p in polys]
        face = {"p0": (-B / 5, 5.0), "p1": (B / 5, 5.0), "n": (0.0, -1.0), "L": 2 * B / 5}
        for a, bx, by in ((2.0, 0.0, 0.0), (1.0, 0.004, -0.007)):                  # la même platine, deux pressions : les bandes gardées
            def press(x, y, a=a, bx=bx, by=by):
                return a + bx * x + by * y
            directs = [p if GE.aire(p) >= 0 else p[::-1] for p in polys]
            pire = None
            for i in range(C.N_BANDES):
                f = (i + 0.5) / C.N_BANDES
                ox, oy = face["p0"][0] + f * (face["p1"][0] - face["p0"][0]), face["p0"][1] + f * (face["p1"][1] - face["p0"][1])
                L = CO.arret(ox, oy, 0.0, -1.0, plaque, autres)
                m = CO.moment_bande(ox, oy, 0.0, -1.0, L, directs, press) if L > 1e-9 else None
                if m is not None and (pire is None or m > pire["m"]):
                    pire = dict(m=m, s=f * face["L"], ox=ox, oy=oy, nx=0.0, ny=-1.0, L=L, p0=press(ox, oy))
            n += 1
            if C.bandes_face(face, plaque, autres, polys, press) != pire:
                faux.append((k, "face", pire))
            for sens in (1, -1):
                pire = None
                for i in range(C.N_RAYONS):
                    th = 2 * math.pi * i / C.N_RAYONS
                    nx, ny = sens * math.cos(th), sens * math.sin(th)
                    ox, oy = 3.0 + R * math.cos(th), 4.0 + R * math.sin(th)
                    L = CO.arret(ox, oy, nx, ny, plaque, autres[:1])
                    L = min(L, R) if sens < 0 else L
                    m = CO.moment_bande(ox, oy, nx, ny, L, directs, press, R=(R if sens > 0 else 0.0)) if L > 1e-9 else None
                    if m is not None and (pire is None or m > pire["m"]):
                        pire = dict(m=m, s=math.degrees(th), ox=ox, oy=oy, nx=nx, ny=ny, L=L, p0=press(ox, oy))
                n += 1
                if C.bandes_cercle(3.0, 4.0, R, sens, plaque, autres[:1], polys, press) != pire:
                    faux.append((k, "cercle", sens, pire))
    return faux, n


print("== 3. La platine sur béton : l'axe neutre et les bandes")
faux, n = axes_neutres(EQ)
chk(f"40 platines tirées au hasard, {n} orientations : la même profondeur d'axe neutre, ou le même refus ; relue, la même", not faux, faux[:2])
faux, n = bandes(CO)
chk(f"{n} faces et cercles, chacun sous deux pressions : la même bande la plus sollicitée", not faux, faux[:2])
chk("erreur volontaire : un rectangle traversé compté entier, la comparaison le voit",
    bool(axes_neutres(mute(EQ, "            if bas - d >= 0:", "            if haut - d >= 0:"))[0]))
chk("erreur volontaire : les bandes gardées sans regarder les autres appuis, la comparaison le voit",
    bool(bandes(mute(CO, "out.append((f, ox, oy, arret(ox, oy, nx, ny, plaque, autres)))", "out.append((f, ox, oy, arret(ox, oy, nx, ny, plaque, ())))"))[0]))


# ================================================================== 4. « Proposer » du SAF
def propositions(M):
    """« Proposer » sur des lois σ(d) inventées — elles baissent, à un bruit de maille près —, d'un départ quelconque : ce qui
    diffère de la recherche entière ; les dalles calculées sans départ, et avec un départ voisin de la réponse."""
    alea, faux, entier, voisin = random.Random(5), [], 0, 0
    vraie, compte = M._sigma_max, [0]

    def sigma(loi, *_):
        compte[0] += 1
        return loi
    M._sigma_max = sigma
    try:
        for k in range(400):
            s0, a, bruit = alea.uniform(60, 400), alea.choice((0.0, 0.05, 0.4, 0.9)), [1 + alea.uniform(-2e-3, 2e-3) for _ in range(121)]
            limite, interdit = alea.uniform(40, 250), alea.choice((0, 0, 7))

            def modele(d):
                i = int(round(d / 0.05))
                return None if i < interdit else s0 * bruit[i] / (1 + a * d) ** 2
            compte[0] = 0
            attendu = M.proposer_un(modele, [12.0], limite)
            n = compte[0]
            for depart in (attendu[0] or 0.0, (attendu[0] or 0.0) + 0.1, alea.uniform(-1, 8)):
                compte[0] = 0
                vu = M.proposer_un(modele, [12.0], limite, depart=depart)
                if vu != attendu:
                    faux.append((k, depart, attendu, vu))
                if attendu[0] and a >= 0.4 and abs(depart - attendu[0]) < 0.11:
                    entier, voisin = entier + n, voisin + compte[0]
    finally:
        M._sigma_max = vraie
    return faux, entier, voisin


print("== 4. « Proposer » du SAF : partir de l'épaisseur voisine")
faux, entier, voisin = propositions(V)
chk("400 lois tirées au hasard, trois départs chacune : la même dalle et la même contrainte que la recherche entière", not faux, faux[:2])
chk(f"d'un départ voisin de la réponse, moins de la moitié des dalles calculées ({voisin} au lieu de {entier})", 0 < voisin < 0.5 * entier, (voisin, entier))
chk("le départ : aucune épaisseur faite, rien ; une, la sienne ; deux, leur droite prolongée ; une épaisseur sans solution ne compte pas",
    PP.depart({}, 0.5) is None and PP.depart({0.4: {"d": 1.2}}, 0.5) == 1.2 and abs(PP.depart({0.3: {"d": 1.0}, 0.4: {"d": 1.2}}, 0.5) - 1.4) < 1e-12
    and PP.depart({0.3: {"d": None}, 0.4: {"d": 1.2}}, 0.5) == 1.2)
chk("erreur volontaire : la réponse prise sans regarder si la contrainte baisse, la comparaison le voit",
    bool(propositions(mute(V, "if smax(hi - 1) > smax(hi) * (1 + PENTE):", "if True:"))[0]))


# ================================================================== 5. la carte des contraintes d'une cornière
CORNIERES = [dict(c, configuration=k, mode=m) for k in "AB" for m in ("historique", "equilibre")
             for c in ({}, {"R": 40.0}, {"dx": 0.0, "dy": 0.0}, {"X": 70.0, "R": 12.5})]


def champs(M):
    """Le résultat entier de chaque cornière, par le moteur ``M`` et par le même moteur dont la carte est refaite en clair."""
    def en_clair(ctx, aile):
        vu = vite(ctx, aile)
        lignes = []
        for s, t in zip(vu["s"], vu["t"]):
            ligne = []
            for z in vu["zeta"]:
                vm = 0.0
                for st in ctx["stats"]:
                    m, n, v = ST.efforts(st, aile, s)
                    W, A = ST.module_aire(ctx["largeur"](aile, st), t)
                    sx, tau = m * 1e3 * z / W + n * 1e3 / A, abs(v) * 1e3 / A
                    vm = max(vm, math.sqrt(sx * sx + 3.0 * tau * tau))
                ligne.append(vm)
            lignes.append(ligne)
        return dict(vu, sigma_eq=lignes, taux=[[x / ctx["sigma_adm"] for x in l] for l in lignes])
    rapides = [M.verifier(c) for c in CORNIERES]
    vite, M._maillage = M._maillage, en_clair
    try:
        clairs = [M.verifier(c) for c in CORNIERES]
    finally:
        M._maillage = vite
    n = sum(len(x) for r_ in rapides for a in ("horizontale", "verticale") for x in r_["maillage"][a]["sigma_eq"])
    return [c for c, a, b in zip(CORNIERES, rapides, clairs) if a["maillage"] != b["maillage"]], n


print("== 5. La carte des contraintes d'une cornière : une coupe se lit une fois")
faux, n = champs(CM)
chk(f"{len(CORNIERES)} cornières, {n} fibres : la même contrainte", not faux and n > 30000, (n, faux[:2]))
chk("erreur volontaire : le cisaillement compté une fois au lieu de trois, la comparaison le voit",
    bool(champs(mute(CM, "coupe.append((M * 1e3, W, N * 1e3 / A, 3.0 * tau * tau))", "coupe.append((M * 1e3, W, N * 1e3 / A, tau * tau))"))[0]))


# ================================================================== 6. un dessin et ses trois feuilles
def nombres(M):
    """Les nombres que ``js_str`` n'écrit pas comme JavaScript : un entier sans décimales, sinon l'écriture la plus courte."""
    def en_clair(x):
        if math.isnan(x) or math.isinf(x):
            return "NaN" if math.isnan(x) else "Infinity" if x > 0 else "-Infinity"
        if x == int(x) and abs(x) < 1e21:
            return str(int(x))
        m, _, e = repr(x).partition("e")
        return m + (f"e{int(e):+d}" if e else "")
    alea = random.Random(6)
    xs = [0.0, -0.0, 1e15, 1e16, 123456789012345680.0, 1e21, 1e22, -1e21, 5e-324, 1e-7, 1.5e-5, 1e-4, math.nan, math.inf, -math.inf, 0.1 + 0.2]
    xs += [alea.choice((-1, 1)) * alea.random() * 10 ** alea.uniform(-9, 24) for _ in range(20000)] + [round(alea.uniform(-3000, 3000), 4) for _ in range(20000)]
    xs += [float(alea.randint(-10 ** 6, 10 ** 6)) for _ in range(5000)]
    return [(x, M.js_str(x), en_clair(x)) for x in xs if M.js_str(x) != en_clair(x)], len(xs)


def feuilles(M):
    """Les vues de trois cornières, composées par ``M`` : [(vue, le SVG de ses trois feuilles)]."""
    vraie, DC.DK = DC.DK, M
    try:
        return [(i, v["cle"], v["svg"]) for i, c in enumerate(CORNIERES[::6]) for v in DC.vues(CM.verifier(c), f"co{i}")]
    finally:
        DC.DK = vraie


print("== 6. Un dessin et ses trois feuilles")
faux, n = nombres(JS)
chk(f"{n} nombres, entiers, courts, longs, minuscules, immenses ou absents : la même écriture qu'en JavaScript", not faux, faux[:3])
chk("erreur volontaire : un exposant laissé à la façon de Python, la comparaison le voit",
    bool(nombres(mute(JS, 'if "e" not in s and "n" not in s:', 'if "n" not in s:'))[0]))
CLAIR = "noms_dessus(peindre(d, autre))"
RAPIDE = "svg.replace(ident, autre) if d is dessin else " + CLAIR
rendus = feuilles(DK)
chk(f"{len(rendus)} vues de cornière, {sum(len(x) for *_, x in rendus) // 1000} ko : les mêmes feuilles, au caractère près, que repeintes une à une",
    rendus == feuilles(mute(DK, RAPIDE, CLAIR)) and len(rendus) == 4 * len(CORNIERES[::6]),
    [(i, c) for i, c, _ in rendus][:4])
chk("erreur volontaire : l'identifiant de départ laissé sur chaque feuille, la comparaison le voit",
    rendus != feuilles(mute(DK, RAPIDE, "svg if d is dessin else " + CLAIR)))
chk("les couleurs d'un taux : la palette lue une fois, la même teinte (" + CS.couleur_taux(0.62) + " à 62 %)",
    all(CS._lerp(a, b, k / 40) == "#" + "".join("%02X" % int(round(int(a[i:i + 2], 16) + (int(b[i:i + 2], 16) - int(a[i:i + 2], 16)) * (k / 40))) for i in (1, 3, 5))
        for (_, a), (_, b) in zip(CS.PALETTE_TAUX, CS.PALETTE_TAUX[1:]) for k in range(41)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
