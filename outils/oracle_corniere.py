# -*- coding: utf-8 -*-
"""L'ORACLE de la recherche du maximum de la cornière d'appui (lot DH, classe 7, 16/12/2026) — hors suite, lancé à la
main :

    /usr/bin/python3.12 outils/oracle_corniere.py          (environ 1 min ; écrit tests/donnees/corniere_maxima_denses.json)

Ce qu'on éprouve, c'est la RECHERCHE (acier/corniere/statique.maximum, appelée par moteur._maximum, qui publie les
vérifications max_h et max_v), pas la statique ni les contraintes (testées par tests/test_corniere_moteur.py § 1 à 6).
La référence est une LECTURE DENSE du MÊME champ — σ_éq, enveloppe des combinaisons, le long de chaque aile, écrit
comme moteur._maximum l'écrit — indépendante de la recherche : le congé au pas de 0,5 µm, la partie droite au pas de
5 µm, les coudes et leurs deux côtés ; puis la section d'or (100 pas, bouts compris) autour de chaque maximum local de
cette lecture à 10⁻⁶ près du meilleur (huit au plus). Les cas : ce que le moteur admet — les deux configurations, les
deux modes, l'ELU, une largeur d'appui, une cornière à ailes inégales, des jeux, des pivots ; et des ailes à DEUX
bosses (le sommet du congé et un coude : l'ancrage), dont une que la recherche d'avant (le seul meilleur point affiné)
manquait : u_V réglé pour que le coude lise entre le meilleur point du congé et son sommet (−1,8·10⁻⁶).
Les suites ne lisent que le JSON figé ; elles exigent que chaque maximum publié soit celui de la lecture dense à la
borne écrite près (acier/corniere/statique.BORNE_RECHERCHE), et que le JSON soit celui de CE fichier (son empreinte).
"""
import hashlib
import json
import math
import os
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier.corniere import entree as E  # noqa: E402
from acier.corniere import moteur as MO  # noqa: E402
from acier.corniere import statique as S  # noqa: E402

SORTIE = os.path.join(RACINE, "tests", "donnees", "corniere_maxima_denses.json")
PAS_CONGE, PAS_DROIT = 0.0005, 0.005           # mm

# (nom, changements à la cornière neuve) — la cornière neuve : L 120×120×15, A, historique, ELS, R = 35 kN
CAS = (
    ("cornière neuve (le cas de contrôle du classeur)", {}),
    ("cornière neuve, équilibre", {"mode": "equilibre"}),
    ("configuration B (palier jusqu'à l'ancrage)", {"configuration": "B"}),
    ("largeur d'appui a = 100 mm", {"a": 100.0}),
    ("ailes inégales L 150×100×12, aile horizontale B, ELU", {"profil": "L 150x100x12", "aile_horizontale": "B",
                                                               "etat_limite": "ELU", "X": 60.0, "Y": 90.0}),
    ("historique, neuf combinaisons (dx = 20, dy = 10)", {"dx": 20.0, "dy": 10.0, "X": 80.0, "Y": 80.0}),
    ("équilibre, pivot dans la partie droite (L 250×250×17)", {"profil": "L 250x250x17", "mode": "equilibre", "X": 189.1,
                                                                "Y": 136.6, "dx": 0.0, "dy": 5.0, "R": 63.2, "yc": 42.58}),
    ("équilibre, pivot dans le congé, u_V = 0", {"mode": "equilibre", "yc": 20.0, "uV": 0.0}),
    ("deux bosses : congé et ancrage (L 200×200×28)", {"profil": "L 200x200x28", "mode": "equilibre", "X": 62.1, "Y": 65.0,
                                                       "dx": 0.0, "dy": 0.0, "R": 14.3, "yc": 0.0, "uV": 2.28}),
    ("deux bosses : congé et ancrage (L 300×300×32, dy = 5)", {"profil": "L 300x300x32", "mode": "equilibre", "X": 66.0,
                                                               "Y": 66.0, "dx": 0.0, "dy": 5.0, "R": 63.3, "yc": 0.0,
                                                               "uV": 5.16}),
    ("deux bosses, la recherche d'avant trompée : le coude lit entre le meilleur point du congé et son sommet",
     {"profil": "L 200x200x28", "mode": "equilibre", "X": 62.1, "Y": 65.0, "dx": 0.0, "dy": 0.0, "R": 14.3, "yc": 0.0,
      "uV": 2.475372}),
    ("configuration B, poutre support, jeux dx = 20, dy = 10", {"configuration": "B", "support": "poutre", "dx": 20.0,
                                                                "dy": 10.0, "X": 70.0, "Y": 70.0}),
)


def champ(ctx, aile):
    """σ_éq le long de l'aile, enveloppe des combinaisons — le champ de moteur._maximum, écrit ici à part."""
    e, r = ctx["e"], ctx["r"]

    def f(s):
        t = S.t_conge(s, e, r)
        return max(S.contraintes(*S.efforts(st, aile, s), ctx["largeur"](aile, st), t)[2] for st in ctx["stats"])
    return f


def _or(f, u, v, it=100):
    """(f(t), t) : le meilleur point lu par une section d'or sur [u ; v], les deux bouts compris (écrite ici, sans rien
    reprendre de la recherche éprouvée)."""
    k = (math.sqrt(5.0) - 1.0) / 2.0
    lus = [(f(u), u), (f(v), v)]
    c, d = v - k * (v - u), u + k * (v - u)
    fc, fd = f(c), f(d)
    lus += [(fc, c), (fd, d)]
    for _ in range(it):
        if fc >= fd:
            v, d, fd = d, c, fc
            c = v - k * (v - u)
            fc = f(c)
            lus.append((fc, c))
        else:
            u, c, fc = c, d, fd
            d = u + k * (v - u)
            fd = f(d)
            lus.append((fd, d))
    return max(lus)


def dense(f, e, r, fin, coudes):
    """(valeur, s, nombre de maximums locaux à 5 % du meilleur) : la lecture dense, puis l'affinage."""
    n1 = max(1, int(math.ceil(r / PAS_CONGE)))
    n2 = max(1, int(math.ceil((fin - e - r) / PAS_DROIT)))
    xs = [e + r * i / n1 for i in range(n1)] + [e + r + (fin - e - r) * i / n2 for i in range(n2 + 1)]
    xs += [x + d for x in coudes for d in (0.0, 1e-9, -1e-9) if e <= x + d <= fin]
    xs = sorted(set(xs))
    vs = [f(x) for x in xs]
    vmax = max(vs)
    n = len(xs) - 1
    locaux = [i for i in range(n + 1) if (i == 0 or vs[i] > vs[i - 1]) and (i == n or vs[i] >= vs[i + 1])]
    bosses = sum(1 for i in locaux if vs[i] >= 0.95 * vmax)
    best = max((vs[i], xs[i]) for i in range(n + 1))
    for i in sorted((i for i in locaux if vs[i] >= vmax * (1 - 1e-6)), key=lambda i: -vs[i])[:8]:
        best = max(best, _or(f, xs[max(i - 1, 0)], xs[min(i + 1, n)]))
    return best[0], best[1], bosses


def un_cas(nom, changements):
    t0 = time.time()
    c = E.nouvelle_corniere()
    c.update(changements)
    c = E.normaliser(c)
    ctx = MO._contexte(c)
    out = {"nom": nom, "corniere": c, "ailes": {}}
    for aile in (MO.HORIZONTALE, MO.VERTICALE):
        fin = ctx["larg"] if aile == MO.HORIZONTALE else ctx["haut"]
        v, s, bosses = dense(champ(ctx, aile), ctx["e"], ctx["r"], fin, MO._coudes(ctx, aile))
        out["ailes"][aile] = {"sigma_eq": v, "s": s, "bosses": bosses}
    out["duree_s"] = round(time.time() - t0, 1)
    return out


def main():
    t0 = time.time()
    cas = []
    for nom, ch in CAS:
        cas.append(un_cas(nom, ch))
        a = cas[-1]["ailes"]
        print(f"{nom} : horizontale {a['horizontale']['sigma_eq']:.12g} en {a['horizontale']['s']:.6f} "
              f"({a['horizontale']['bosses']} bosse(s)) ; verticale {a['verticale']['sigma_eq']:.12g} en "
              f"{a['verticale']['s']:.6f} ({a['verticale']['bosses']} bosse(s)) [{cas[-1]['duree_s']} s]", flush=True)
    with open(os.path.abspath(__file__), "rb") as fh:
        empreinte = hashlib.sha256(fh.read()).hexdigest()
    out = {"genere_par": "outils/oracle_corniere.py", "empreinte_oracle_py": empreinte, "date": time.strftime("%Y-%m-%d"),
           "pas_conge_mm": PAS_CONGE, "pas_droit_mm": PAS_DROIT,
           "lire": ("Le maximum de σ_éq (N/mm², enveloppe des combinaisons) le long de chaque aile de la cornière, par une "
                    "LECTURE DENSE du champ de moteur._maximum (le congé au pas de 0,5 µm, la partie droite au pas de 5 µm, "
                    "les coudes), puis la section d'or autour de chaque maximum local ; « bosses » : le nombre de maximums "
                    "locaux à 5 % du meilleur. « corniere » : la saisie normalisée. Référence de la RECHERCHE, pas de la "
                    "statique."),
           "cas": cas, "duree_s": round(time.time() - t0, 1)}
    with open(SORTIE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print("écrit :", os.path.relpath(SORTIE, RACINE), f"({out['duree_s']} s)")


if __name__ == "__main__":
    main()
