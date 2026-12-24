# -*- coding: utf-8 -*-
"""Fondations de grues — une pièce trop longue pour l'entredistance de ses pieux se REFUSE, avec sa phrase (audit croisé
du 24/12/2026 ; docs/beton/FONDATIONS_GRUE.md § 12).

Avant : la semelle de 2 500 cm (borne de saisie : 3 000 cm) passait la saisie, puis le calcul tombait sur la racine d'un
moment négatif (cellules C172 et C93) : l'écran disait « ValueError : math domain error ».

Recalcul à la main (aucune clause : la statique d'une poutre sur deux appuis, chaque pieu écarté de e/2, CAS B du classeur) :
    R = P/2 + pp·L/2   et   M = R·(s + e)/2 − pp·(L/2)²/2 − P·c/8 = P·[(s + e)/4 − c/8] + pp·[L·(s + e)/4 − L²/8]
  semelle du classeur BASE : s = 1,20 m, e = 0,20 m, c = 0,50 m, pp = 25 × 0,90 × 0,75 = 16,875 kN/m, P = 989,6 kN ;
    L = 25 m : R = 494,8 + 210,9 = 705,7 kN ; M = 705,7 × 0,70 − 16,875 × 12,5²/2 − 989,6 × 0,50/8 = −886 kN·m ;
    M = 0 à L = 1,40 + √(1,40² + 8 × 989,6/16,875 × (0,35 − 0,0625)) = 13,10 m : 1 309 cm se calcule, 1 310 cm se refuse ;
  poutre primaire du classeur à 8 pieux : s = 1,60 m, e = 0,20 m, c = 0, pp = 25 × 0,90 × 0,70 = 15,75 kN/m, P = 871,4 kN ;
    L = 25 m : M = 632,6 × 0,90 − 15,75 × 12,5²/2 = −661 kN·m ; M = 0 à L = 16,03 m : 1 602 cm se calcule, pas 1 603 cm.
Le premier terme est positif (c ≤ s − 2e est exigé) : M ≤ 0 demande L > 2·(s + e), la garde de ``entree.normaliser``.

La relation générale : TOUT ce que la saisie accepte se calcule, et ce qu'elle refuse, elle le refuse en français. Elle
est jouée au bord de chaque champ (la plus petite et la plus grande valeur acceptées), puis sur un tirage à graine fixe.

    /usr/bin/python3.12 tests/test_fondation_grue_pieces_longues.py
"""
import copy
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import fondation_grue as FG  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from beton.fondation_grue import entree as E  # noqa: E402
from beton.fondation_grue import moteur as MO  # noqa: E402

OK, KO = [], []
SUITE = ("longueur trop grande pour l'entredistance des pieux (le poids des porte-à-faux rend le moment en travée négatif ou "
         "nul, ce que le classeur ne calcule pas)")
SEMELLE, PRIMAIRE = f"semelle : {SUITE}", f"poutre primaire : {SUITE}"
# un message de Python n'est pas un refus : ceux-ci ne doivent jamais arriver à l'écran
TECHNIQUE = re.compile(r"math|domain|division|float|could not|invalid|expected|object|argument|index|overflow|\bnan\b|\binf\b")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""), flush=True)


def fondation(nom, **modifs):
    f = E.exemple(nom)
    for chemin, v in modifs.items():
        E.poser(f, chemin.replace("__", "/"), v)
    return f


def refus(f):
    """Le refus de la saisie, None si elle est acceptée."""
    try:
        MO.normaliser(f)
    except ValueError as e:
        return str(e)
    return None


def calcul(f):
    """None si le calcul aboutit, sinon ce qui le fait tomber."""
    try:
        MO.verifier(f)
    except Exception as e:  # noqa: BLE001 — toute exception est le défaut cherché
        return f"{type(e).__name__} : {e}"
    return None


# ====================================================================== l'état du constat
print("=== la semelle et la poutre primaire de 2 500 cm : refusées à la saisie, avec leur phrase ===")
for nom, piece, L, phrase in (("BASE", "semelle", 2500.0, SEMELLE), ("GWW", "semelle", 2500.0, SEMELLE),
                              ("BASE", "semelle", 3000.0, SEMELLE), ("VAR8", "primaire", 2500.0, PRIMAIRE),
                              ("VAR8", "primaire", 3000.0, PRIMAIRE)):
    dit = refus(fondation(nom, **{f"{piece}__L": L}))
    chk(f"{nom} · {piece} de {L:.0f} cm : avant « ValueError : math domain error » au calcul ; après un refus à la saisie",
        dit == phrase, dit)

e = FG.nouvel_etat()
FG.modifier(e, ["exemple"], "BASE")
rep = json.loads(RT.traiter(json.dumps({"module": "fondation_grue", "action": "modifier", "etat": e, "chemin": ["semelle", "L"],
                                        "valeur": "2500"})))
chk("par la page : « 2500 » tapé dans la longueur de la semelle — la note reste, la longueur garde 250 cm, le message dit pourquoi",
    rep.get("ok") is True and rep.get("message") == f"Saisie refusée : {SEMELLE}"
    and rep["etat"]["fondations"][0]["semelle"]["L"] == 250.0, (rep.get("erreur"), rep.get("message")))
e["fondations"][0]["semelle"]["L"] = 2500.0
e["fondations"][0]["nom"] = "F2"
rep = json.loads(RT.traiter(json.dumps({"module": "fondation_grue", "action": "calculer", "etat": e})))
chk("par un fichier : la fondation est nommée avec la même phrase, jamais « math domain error »",
    rep.get("ok") is False and rep["erreur"].endswith(f"fondation « F2 » : {SEMELLE}"), rep.get("erreur"))

# ====================================================================== les bornes, contre le recalcul
print("\n=== la limite est la longueur qui annule le moment en travée, recalculée à part ===")


def longueur_limite(P, pp, s, e, c):
    """L (cm) où P·[(s + e)/4 − c/8] + pp·[L·(s + e)/4 − L²/8] = 0 ; s, e et c en cm."""
    T = (s + e) / 100
    return 100 * (T + math.sqrt(T * T + 8 * P / pp * (T / 4 - c / 800)))


for nom, piece, entraxes, attendues in (("BASE", "semelle", (120, 150, 200, 300), (1309, 1485, 1748, 2207)),
                                        ("VAR8", "primaire", (150, 160, 200, 300), (1552, 1602, 1795, 2228))):
    lues = []
    for s in entraxes:
        f = fondation(nom, pieux__entraxe=float(s), **{f"{piece}__L": s + 40.0})
        v = MO.verifier(f)["valeurs"]
        P, pp = v["semelle.charge" if piece == "semelle" else "primaire.charge"], v[f"pp.{piece}"]
        L = longueur_limite(P, pp, s, f[f"e_{piece}"], f.get("c_appui", 0.0))
        dernier = float(math.floor(L))
        f[piece]["L"] = dernier
        M = MO.verifier(f)["valeurs"][f"{piece}.dim.M_max"]
        T = (s + f[f"e_{piece}"]) / 100
        a_la_main = P * (T / 4 - f.get("c_appui", 0.0) / 800) + pp * (dernier / 100 * T / 4 - (dernier / 100) ** 2 / 8)
        f[piece]["L"] = dernier + 1
        lues.append((int(dernier), M > 0 and math.isclose(M, a_la_main, abs_tol=1e-9 * P), refus(f) is not None))
    chk(f"{nom} · {piece} : la dernière longueur calculée, au cm, pour les entredistances {entraxes} ; un cm de plus se refuse",
        lues == [(L, True, True) for L in attendues], lues)

# la garde L > 2·(s + e) de la saisie ne laisse rien passer : une charge presque nulle approche la limite de 2·(s + e)
f = fondation("VAR8", charges__P=1.0, chassis=100.0, secondaire__b=10.0, secondaire__h=20.0, primaire__L=400.0)
chk("VAR8, 1 kN par pied, poutre primaire de 400 cm (2·(s + e) = 360) : refusée aussi, à la saisie", refus(f) == PRIMAIRE, refus(f))
E.poser(f, "primaire/L", 360.0)
chk("… et 360 cm se calcule", refus(f) is None and calcul(f) is None, (refus(f), calcul(f)))

# ====================================================================== la relation générale
print("\n=== au bord de chaque champ : ce que la saisie accepte se calcule, ce qu'elle refuse est dit en français ===")
MINI, MAXI = 0.001, 1e6                                           # ce qu'un champ peut écrire, et bien au-delà des bornes


def bord(f, chemin, vers):
    """(la valeur acceptée la plus proche de ``vers``, le refus juste au-delà) : dichotomie depuis la valeur du classeur."""
    v = E.lire(f, chemin)
    if chemin.endswith("/d"):                                     # un Ø : la liste, ses deux bouts
        return (min if vers < v else max)(E.DIAMETRES), ""
    entier = isinstance(v, int)
    g = copy.deepcopy(f)

    def dit(x):
        E.poser(g, chemin, int(x) if entier else x)
        return refus(g)
    vers = int(vers) if entier else vers
    au_dela = dit(vers)
    if au_dela is None:
        return vers, ""
    bon, mauvais = v, vers
    while abs(bon - mauvais) > (1 if entier else 1e-3 * max(1.0, abs(bon))):
        m = (bon + mauvais) // 2 if entier else (bon + mauvais) / 2
        r = dit(m)
        if r is None:
            bon = m
        else:
            mauvais, au_dela = m, r
    return bon, au_dela


for nom in ("VAR4", "VAR8", "BASE"):
    f0 = E.exemple(nom)
    champs = [c for c in E.SAISIES[f0["type"]] if c not in E.CHAMPS_TEXTE + ("beton", "acier")
              and not re.fullmatch(r"charges/cas/[1-5]/.", c)]     # (un cas de la grue suffit : les six se lisent pareil)
    tombes, muets = [], []
    for chemin in champs:
        for vers in (MINI, MAXI):
            v, au_dela = bord(f0, chemin, vers)
            f = copy.deepcopy(f0)
            E.poser(f, chemin, v)
            quoi = calcul(f)
            if quoi:
                tombes.append((chemin, v, quoi))
            if TECHNIQUE.search(au_dela):
                muets.append((chemin, au_dela))
    chk(f"{nom} · {len(champs)} champs, la plus petite et la plus grande valeur acceptées : le calcul aboutit",
        champs and not tombes, tombes[:4])
    chk(f"{nom} · au-delà, le refus est une phrase du module", not muets, muets[:4])

print("\n=== un tirage à graine fixe : tout ce que la saisie accepte se calcule ===")
rnd = random.Random(20261224)
for nom, nb in (("VAR4", 150), ("VAR8", 300), ("BASE", 60)):
    champs = [c for c in E.SAISIES[E.exemple(nom)["type"]] if c not in E.CHAMPS_TEXTE + ("beton", "acier")]
    acceptees, longues, tombes = 0, 0, []
    for _ in range(nb):
        f = E.exemple(nom)
        for c in rnd.sample(champs, rnd.randint(1, 6)):
            v = E.lire(f, c)
            E.poser(f, c, rnd.choice((v, 0, 1, 2, 12, 16, 25, 40, 60)) if isinstance(v, int) else round(v * 10 ** rnd.uniform(-1, 1), 1))
        if nom != "VAR4":                                          # la longueur, tirée large une fois sur deux
            piece = "primaire" if nom == "VAR8" else "semelle"
            if rnd.random() < 0.5:
                f[piece]["L"] = round(rnd.uniform(1, 30) * f["pieux"]["entraxe"], 1)
        dit = refus(f)
        if dit is not None:
            longues += dit in (SEMELLE, PRIMAIRE)
            if TECHNIQUE.search(dit):
                tombes.append(dit)
            continue
        acceptees += 1
        quoi = calcul(f)
        if quoi:
            tombes.append(quoi)
    chk(f"{nom} · {nb} fondations tirées, {acceptees} acceptées et toutes calculées, {longues} refusées pour leur longueur",
        acceptees >= nb // 6 and (nom == "VAR4" or longues >= 5) and not tombes, (acceptees, longues, tombes[:4]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
