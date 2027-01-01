# -*- coding: utf-8 -*-
"""Second audit (24/12/2026) — Générateur SAF : les constats CORRIGÉS, une section par identifiant.

Chaque section porte le recalcul qui fait foi (à la main, ou la plaque épaisse de la contre-vérification), l'état du constat (l'ancien
et le nouveau résultat dans l'intitulé), ses bornes, et la RELATION GÉNÉRALE balayée sur plusieurs états — celle qui aurait trouvé
l'erreur. Les règles sont écrites dans docs/saf/GENERATEUR_SAF.md § 14.

    /usr/bin/python3.12 tests/test_audit2_saf.py [ID …]            (sans identifiant : toutes les sections)
    /usr/bin/python3.12 tests/test_audit2_saf.py --mutations [ID …] (chaque correction retirée sur un arbre miroir : sa section rougit)
"""
import copy
import html as H
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
ARGS = sys.argv[1:]
MOTEUR = ARGS[ARGS.index("--racine") + 1] if "--racine" in ARGS else RACINE
FILTRE = [a for i, a in enumerate(ARGS) if not a.startswith("-") and (i == 0 or ARGS[i - 1] != "--racine")]
os.chdir(MOTEUR)
sys.path.insert(0, MOTEUR)

import numpy as np  # noqa: E402

from api_web import commun as C  # noqa: E402
from api_web import dessin_efforts_saf as DE  # noqa: E402
from api_web import dessin_saf as DS  # noqa: E402
from api_web import note_saf as NS  # noqa: E402
from api_web import saf as M  # noqa: E402
from api_web import saf_armatures as SA  # noqa: E402
from api_web import saf_saisie as SS  # noqa: E402
from api_web import sol as SOL  # noqa: E402
from saf.fondation_grue import armatures as AR  # noqa: E402
from saf.fondation_grue import chassis as CH  # noqa: E402
from saf.fondation_grue import efforts as EF  # noqa: E402
from saf.fondation_grue import geometrie as G  # noqa: E402
from saf.fondation_grue import projet as PR  # noqa: E402
from saf.fondation_grue import verification as V  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info != "" and not cond else ""), flush=True)


def section(ident):
    joue = not FILTRE or ident in FILTRE
    if joue:
        print(f"== {ident}", flush=True)
    return joue


# ------------------------------------------------------------------ les outils
def txt(h):
    """Un fragment de l'écran en texte (sans balises, espaces simples)."""
    return " ".join(H.unescape(re.sub(r"<[^>]+>", " ", h or "")).replace(C.NBSP, " ").split())


def etat(R, mods=(), jeux=()):
    """Une note NEUVE saisie comme à l'écran : le jeu 1, puis les ``mods`` (chemin, valeur tapée) et les autres ``jeux`` (None : case
    vide)."""
    e = M.nouvel_etat()
    refus = [M.modifier(e, ["reactions", "0", "P", str(i)], str(v)) for i, v in enumerate(R)]
    for j, r in enumerate(jeux, 1):
        refus.append(M.modifier(e, ["reactions", "+"], 1))
        refus += [M.modifier(e, ["reactions", str(j), "P", str(i)], str(v)) for i, v in enumerate(r) if v is not None]
    refus += [M.modifier(e, c, v) for c, v in mods]
    assert not [x for x in refus if x], [str(x) for x in refus if x]
    return e


def lu(e):
    """(le résumé, la fondation, son calcul, ses efforts, son principe) d'un état."""
    el = M._f(e)
    calc = M.calculer(el)
    r = M.resultat(e)
    ef, fer = M.efforts(el, calc), M.armatures(el, calc)
    V.vider_cache()
    return dict(r["resume"], html=r["resultat"], volets=r["volets"], donnees=r["donnees"]), el, calc, ef, fer


def carree(L, h=0.5, bande=0.5, a=6.0, **grue):
    """Le moteur seul : dalle L × L, châssis a × a, appuis 0,50 × 0,50."""
    el = PR.nouveau()
    el["dalle"].update(Lx=L, Ly=L, h=h)
    el["grue"].update(a=a, b=a, dmin=0.01, **grue)
    el["bandes"]["largeur"] = bande
    return el


def moteur(el, R, k=2.0, c2=True, contour=None):
    """(le modèle, son calcul, ses efforts) pour un jeu de réactions et un k."""
    el["reactions"] = [{"nom": "", "P": [float(x) for x in R]}]
    m = PR.modele(PR.lire(el))
    r = V.calculer(m, k, 0.1 * k if c2 else 0.0, 0.1 * k if c2 else 0.0)
    ef = EF.enveloppe(m, [r], el["dalle"]["h"] - 0.06)
    V.vider_cache()
    return m, r, ef


def v_metre(b):
    return b["V_d"] / b["b_V_d"]


# ------------------------------------------------------------------ GRUE-11 : le nu d'une platine à 45°
def grue_11():
    """V à d se compte du nu de l'appui (EN 1992-1-1 § 6.2.1(8)) ; un appui oblique : le carré de même aire.

    À la main, platine 0,50 × 0,50 m : le nu est à 0,25 m du centre, droite ou à 45° (0,50 = √(0,50 × 0,50)) ; la pointe, à
    0,50·√2/2 = 0,354 m, n'en est pas un. BX1 passe par P1 (x = 1,00) : V se lit à x = 1,00 + 0,25 + 0,44 = 1,69 m.
    Platine 0,58 × 0,40 à 45° (132 HC) : √0,232 = 0,482 m, nu à 0,241 m ; la pointe était à (0,58 + 0,40)/2·√2/2 = 0,346 m."""
    R, mods = (665, 836, 836, 665), [(["limite"], "3")]
    s0, _, _, e0, _ = lu(etat(R, mods))
    s45, el, calc, e45, f45 = lu(etat(R, mods + [(["grue", "rect", "angle"], "45")]))
    v0, v45 = max(b["V_d"] for b in e0["bandes"]), max(b["V_d"] for b in e45["bandes"])
    chk(f"platine 0,50 × 0,50 : à 45°, V à d = {v45:.1f} kN (était 97,2) comme à 0° ({v0:.1f}), « Non conforme » 104 % (était « Conforme » 92 %)",
        abs(v45 / v0 - 1) < 0.02 and s0["statut"] == s45["statut"] == "Non conforme" and s0["taux"] == s45["taux"] == 104, (v0, v45, s0["taux"], s45["taux"]))
    xs = [round(x + s * 0.44, 2) for s1, s2 in e45["bandes"][0]["charge"] for x, s in ((s1, -1), (s2, 1))]
    aide = txt(SA.aide_scia(el, calc["modele"], e45, f45))
    chk("… lu à 0,31 ; 1,69 ; 6,31 ; 7,69 m, et l'aide « Dans SCIA » donne les mêmes abscisses",
        xs == [0.31, 1.69, 6.31, 7.69] and "à x = 0,31 ; 1,69 ; 6,31 ; 7,69 m" in aide, (xs, aide[:600]))
    # la relation générale : sur chaque châssis de la bibliothèque à platine connue, V à d est celui du carré de même aire, à 0°
    ecarts, tournes = {}, 0
    for c in CH.liste():
        el = PR.nouveau()
        el["grue"].update(chassis=c["id"], appuis="reels", dmin=0.01)
        ch = CH.lire(el["grue"])
        if ch["platine"] is None:
            continue
        L = round(max(ch["a"], ch["b"]) + 2.0, 1)
        el["dalle"].update(Lx=L, Ly=L)
        _, _, a = moteur(el, (400, 500, 500, 400))
        cote = math.sqrt(ch["aire"])
        el["grue"].update(appuis="rectangle", rect={"a": cote, "b": cote, "angle": 0})
        _, _, b = moteur(el, (400, 500, 500, 400))
        ecarts[c["id"]] = max(abs(x["V_d"] / y["V_d"] - 1) for x, y in zip(a["bandes"], b["bandes"]))
        tournes += ch["angle"] == 45
    chk(f"les {len(ecarts)} châssis à platine connue ({tournes} à 45°) : V à d des quatre bandes = celui du carré de même aire droit, à 2 % près "
        f"(au pire {100 * max(ecarts.values()):.1f} % ; il manquait 6 à 14,5 %)", len(ecarts) >= 19 and tournes >= 16 and max(ecarts.values()) < 0.02, ecarts)
    # la règle se lit, à l'écran et dans la note — et seulement quand elle sert
    s, el, calc, ef, _ = lu(etat((717, 902, 902, 717), [(["limite"], "4"), (["dalle", "Lx"], "6,6"), (["dalle", "Ly"], "6,6"),
                                                       (["grue", "chassis"], "liebherr-132hc-chassis-4600")]))
    regle = "d = h − 6 cm = 0,44 m du nu des zones chargées (surface d'appui : son carré de même aire, 0,482 m de côté)"
    chk("132 HC, platine 0,58 × 0,40 à 45° : « Non conforme » 107 % (était « Conforme » 93 %), la règle dite dans la fenêtre de calcul et dans la note",
        s["statut"] == "Non conforme" and s["taux"] == 107 and regle in txt(s["volets"]) and regle in txt(SA.lecture_v(ef)), (s["taux"], SA.lecture_v(ef)))
    chk("… platine droite, plot préfabriqué ou coulé : pas un mot de plus (« … du nu des zones chargées »)",
        SA.lecture_v(e0).replace(C.NBSP, " ").endswith("du nu des zones chargées") and all(
            moteur(dict(carree(8.0), grue=dict(carree(8.0)["grue"], rect={"a": 0.5, "b": 0.5, "angle": 45}, plots={"type": t, "a": 2.0, "b": 2.0, "h": 0.35})),
                   (400, 500, 500, 400))[2]["nu_carre"] is None for t in ("prefabrique", "coule")))


# ------------------------------------------------------------------ GRUE-16 : l'effort concentré au bord libre
# V à d de la bande la plus chargée (kN), calculé DIRECTEMENT dans une plaque épaisse (Reissner-Mindlin) par la contre-vérification :
# (côté de la dalle, h, bande, e_y, réactions) → V ; k = 2, châssis 6 × 6, appuis 0,50
EPAISSE = {(6.6, .5, .5): 209.8, (6.6, .5, 1.): 309.0, (6.8, .5, .5): 151.6, (6.8, .5, 1.): 303.6, (7., .5, .5): 126.5, (7., .5, 1.): 298.7,
           (7.2, .5, .5): 114.6, (7.2, .5, 1.): 240.1, (7.5, .5, .5): 107.2, (7.5, .5, 1.): 206.2, (8., .5, .5): 98.5, (8., .5, 1.): 183.0,
           (7.5, 1., .5): 71.7, (7.5, 1., 1.): 147.0}


def _statique(m, r, h, x):
    """V total de la dalle coupée en x (kN), par les seules CHARGES (C2 = 0) : le sol à gauche de la coupe (σ aux nœuds × leur
    surface), moins le poids propre et les pieds de gauche — aucun moment, aucune dérivée."""
    d = r["dalle"]
    (x0, y0, x1, y1), R = G.boite(m["contour"]), m["cas"][0]["R"]
    xn = d.x0 + (np.arange(len(d.area)) % d.nnx) * d.a
    pieds = [G.centre(p)[0] for p in m["plaques"]]
    return np.array([float((r["champs"][0][0] * d.area)[xn < c].sum()) - m["gamma"] * h * (c - x0) * (y1 - y0) - sum(R[i] for i in range(4) if pieds[i] < c)
                     for c in x])


def _coupe_entiere(el, R):
    """(le plus grand écart entre la somme des V des bandes d'une coupe entière et la statique, le plus grand V de la statique, là où
    V se lit) : la dalle partagée en bandes d'environ 0,50 m côte à côte, d'un bord à l'autre."""
    m, r, _ = moteur(el, R, c2=False)
    d, h = r["dalle"], el["dalle"]["h"]
    x0, y0, x1, y1 = G.boite(m["contour"])
    nb = int(round((y1 - y0) / 0.5))
    larg = (y1 - y0) / nb
    m2 = dict(m, bandes=[{"nom": f"T{i}", "debut": (x0, y0 + (i + .5) * larg), "fin": (x1, y0 + (i + .5) * larg), "largeur": larg, "pieds": ()} for i in range(nb)])
    geo = EF.sur_la_maille(m2, d, EF.geometrie_bandes(m2, h - 0.06)) if hasattr(EF, "sur_la_maille") else EF.geometrie_bandes(m2, h - 0.06)
    Mn, Vn = EF.champs_noeuds(d, r["deplacements"][0])
    somme = 0.0
    for g in geo:
        muu, _, mun = EF.rot_moments(Mn, g["u"])
        somme = somme + EF.tranchant(d, Vn, Mn, g, mun, EF.integrer_bande(d, muu, g["p0"], g["u"], -larg / 2, larg / 2, g["s"]))
    x = x0 + (np.arange(d.nx) + 0.5) * d.a                   # (entre deux lignes de nœuds : les surfaces des nœuds de gauche, au complet)
    z = [(min(p[0] for p in q) - h + 0.06, max(p[0] for p in q) + h - 0.06) for q in m["plaques"]]
    x = x[np.all([(x <= a) | (x >= b) for a, b in z], axis=0) & (x > x0 + d.a) & (x < x1 - d.a)]
    st = _statique(m, r, h, x)
    return float(np.abs(np.interp(x - x0, geo[0]["s"], somme) - st).max()), float(np.abs(st).max())


def grue_16():
    """Près d'un bord libre, la plaque mince (Kirchhoff) laisse passer AU BORD un effort concentré égal au moment de torsion m_sn ;
    ∫ (vx·ux + vy·uy) ne le voit pas. Dans la dalle il passe sur une couche en exp(−√10·x/h) (Reissner). Équilibre d'une tranche
    de bande : V = dM/ds + f₁·m_sn(+b/2) − f₂·m_sn(−b/2), f = (1 − e^(−√10·x/h)) / (1 − e^(−√10)), 1 au-delà de h.

    À la main, dalle de 6,60 m, bande de 0,50 m dont le côté est à 0,05 m du bord, h = 0,50 m : f = (1 − e^(−0,316)) / 0,958 = 0,283 :
    72 % de m_sn passent dans la bande. Contre-vérification : plaque épaisse, V calculé directement (``EPAISSE``)."""
    for nom, mods, R, avant, epaisse in (
            ("e_y = 0,6 (appuis à 0,15 m du bord)", [(["grue", "ey"], "0,6"), (["limite"], "4")], (490, 616, 616, 490), "90,9 kN, « Conforme » 86 %", 114.8),
            ("e_y = 0,7 (appuis à 0,05 m)", [(["grue", "ey"], "0,7"), (["limite"], "4"), (["grue", "dmin"], "0,05")], (440, 553, 553, 440), "84,1 kN, « Conforme » 80 %", 137.2),
            ("6,7 × 6,7 × 0,90 (appuis à 0,10 m)", [(["dalle", "Lx"], "6,7"), (["dalle", "Ly"], "6,7"), (["dalle", "h"], "0,9"), (["grue", "dmin"], "0,1"), (["limite"], "5")]
             + [(["armatures", f, s, c], v) for f in ("inf", "sup") for s in "xy" for c, v in (("d", "20"), ("e", "150"))],
             (0, 0, 1700, 1700), "167,0 kN, « Conforme » 88 %", 325.4)):
        s, _, _, ef, _ = lu(etat(R, mods))
        v = max(b["V_d"] for b in ef["bandes"])
        chk(f"{nom} : V à d = {v:.1f} kN (était {avant} ; plaque épaisse {epaisse:.1f}, à 5 % près), « Non conforme » {s['taux']} %",
            abs(v / epaisse - 1) < 0.05 and s["statut"] == "Non conforme", (v, epaisse, s["statut"], s["taux"]))
    pire = {}
    for (L, h, b), ve in EPAISSE.items():
        _, _, ef = moteur(carree(L, h, b), (600, 754, 754, 600))
        pire[L, h, b] = max(x["V_d"] for x in ef["bandes"]) / ve - 1
    chk(f"14 dalles de 6,60 à 8,00 m, h 0,50 et 1,00, bandes 0,50 et 1,00 : V à d de la plaque épaisse à 5 % près ({100 * min(pire.values()):+.1f} à "
        f"{100 * max(pire.values()):+.1f} % ; il manquait jusqu'à 43 %)", max(abs(x) for x in pire.values()) < 0.05, pire)
    # la relation générale 1 : la somme des V d'une coupe entière équilibre la statique
    ecarts = {}
    for nom, el, R in (("8 m", carree(8.0), (600, 754, 754, 600)), ("e_y 0,6", carree(8.0, ey=0.6), (490, 616, 616, 490)), ("e_y 0,7", carree(8.0, ey=0.7), (440, 553, 553, 440)),
                       ("6,7 × 0,9", carree(6.7, 0.9), (0, 0, 1700, 1700)), ("6,6", carree(6.6), (600, 754, 754, 600))):
        e, ref = _coupe_entiere(el, R)
        ecarts[nom] = e / ref
    chk(f"la somme des V d'une coupe entière (bandes côte à côte, d'un bord à l'autre) équilibre les charges à 1 % près, partout où V se lit : "
        f"au pire {100 * max(ecarts.values()):.2f} % (il manquait 7 à 84 %)", max(ecarts.values()) < 0.01, ecarts)
    # la relation générale 2 : approcher un pied du bord ne fait jamais baisser V à d
    baisses = {}
    for h in (0.4, 0.5, 1.0):
        for b in (0.5, 1.0):
            v = [max(v_metre(x) for x in moteur(carree(8.0, h, b, ey=round(ey, 2)), (400, 500, 500, 400))[2]["bandes"]) for ey in np.arange(0.0, 0.751, 0.125)]
            baisses[h, b] = min(y / x - 1 for x, y in zip(v, v[1:]))
    chk(f"un pied qui s'approche du bord, de 0,75 m à rien, h de 0,40 à 1,00 m : V à d ne baisse jamais (au pire {100 * min(baisses.values()):+.1f} %) et passe "
        "sans saut d'une écriture à l'autre", min(baisses.values()) > -0.005, baisses)
    f = EF.torsion_passee(np.array([0.0, 0.05, 0.25, 0.4999, 0.5, 2.0]), 0.5)
    chk("f = 0 au bord ; 0,283 à 0,05 m ; 0,829 à 0,25 m ; 1 à h et au-delà (V de l'annexe A, inchangé), sans saut",
        [round(float(x), 3) for x in f] == [0.0, 0.283, 0.829, 1.0, 1.0, 1.0] and f[3] > 0.9999, list(f))


# ------------------------------------------------------------------ GRUE-12 : le béton sous la bande
def encoche(fond, bas=None, x1=2.0, x2=6.0):
    """Une dalle de 8 × 8 m entaillée en haut de x1 à x2 jusqu'à y = ``fond`` (et en bas jusqu'à ``bas``)."""
    s = [[0.0, 8.0], [x1, 8.0], [x1, fond], [x2, fond], [x2, 8.0], [8.0, 8.0], [8.0, 0.0]]
    if bas is not None:
        s += [[x2, 0.0], [x2, bas], [x1, bas], [x1, 0.0]]
    return s + [[0.0, 0.0]]


def grue_12():
    """La largeur qui résiste est celle du béton (EN 1992-1-1 § 6.2.2).

    À la main, dalle de 6,60 m, pieds à 0,30 m du bord, bandes de 1,00 m : 0,30 + 0,50 = 0,80 m de béton. V à d = 305 kN (plaque
    épaisse 309) ÷ 0,80 = 382 kN/m ; τ = 382·10³ ÷ (0,75 × 500 × 1000) = 1,02 N/mm² pour τ_adm = 0,016 × 37 ÷ 1,05 = 0,564 : 181 %.
    Encoche dont le fond passe à 0,05 m de l'axe de BX1 : 0,25 + 0,05 = 0,30 m de béton sous 0,50 ; M⁻ = −62,5 kN·m ÷ 0,30 = 208
    kN·m/m (contre-vérification : 209 ; le module divisait 50,8 par 0,50 : 102)."""
    taux = {}
    for b in ("1", "0.5"):
        for L in ("8", "7", "6,8", "6,6"):
            s, el, calc, ef, fer = lu(etat((600, 754, 754, 600), [(["dalle", "Lx"], L), (["dalle", "Ly"], L), (["bandes", "largeur"], b), (["limite"], "4"), (["grue", "dmin"], "0,05")]))
            taux[b, L] = (s["taux"], s["statut"], max(v_metre(x) for x in ef["bandes"]))
    ordre = [[taux[b, L][2] for L in ("8", "7", "6,8", "6,6")] for b in ("1", "0.5")]
    chk("dalle de 8,0 ; 7,0 ; 6,8 ; 6,6 m : V par mètre de béton ne baisse jamais, bandes de 1,00 m (" + " ; ".join(f"{x:.0f}" for x in ordre[0]) + " kN/m ; était 184, 218, "
        "205, 182) et de 0,50 m (" + " ; ".join(f"{x:.0f}" for x in ordre[1]) + ")", all(y > x for o in ordre for x, y in zip(o, o[1:])), ordre)
    chk("… « Non conforme » à 7,0 ; 6,8 et 6,6 m avec les deux largeurs (bandes de 1,00 m : 140, 159, 181 % ; était 103, « Conforme, attention » 97 et « Conforme » 89 %)",
        [taux["1", L][0] for L in ("7", "6,8", "6,6")] == [140, 159, 181] and all(taux[b, L][1] == "Non conforme" for b in ("1", "0.5") for L in ("7", "6,8", "6,6")), taux)
    # la même largeur partout : les efforts, la section du moteur Dalles, les barres ; rien hors du contour
    e = etat((600, 754, 754, 600), [(["dalle", "Lx"], "6,6"), (["dalle", "Ly"], "6,6"), (["bandes", "largeur"], "1"), (["limite"], "4"), (["grue", "dmin"], "0,05")])
    s, el, calc, ef, fer = lu(e)
    rb = [r for r in fer["renforts"] if r["type"] == "bande"]
    dedans = all(-1e-6 <= x <= 6.6 + 1e-6 and -1e-6 <= y <= 6.6 + 1e-6 for r in rb for x, y in r["coins"])
    chk("dalle de 6,6 m : 0,80 m de béton partout — V à d ÷ 0,80, la section du moteur Dalles (b = 80 cm), les barres — et les renforts R1 à R4 dans la dalle",
        rb and dedans and {round(r["largeur"], 6) for r in rb} == {0.8} and {x["b"] for x in fer["sections"]} == {80}
        and all(abs(t["v"] - t["V"] / 0.8) < 1e-9 for t in fer["tranchant"].values()), ([(r["rep"], r["largeur"], r["coins"]) for r in rb], [x["b"] for x in fer["sections"]]))
    chk("… « V à d = 306,3 kN sur 0,80 m » sur la carte (plaque épaisse 309), « béton sous la bande » dans la fenêtre ; une bande entière dans la dalle : rien de plus",
        "V à d = 306,3 kN sur 0,80 m" in txt(s["html"]) and "béton sous la bande : BX1, BX2, BY1 et BY2 0,80 m" in txt(s["volets"])
        and SA.beton_txt(moteur(carree(8.0), (600, 754, 754, 600))[2]) == "", txt(s["volets"])[:300])
    # une encoche au ras des pieds : M par mètre de béton, une section par largeur
    e = etat((560, 704, 704, 560), [(["limite"], "4")])
    M._f(e)["dalle"].update(forme="contour", sommets=encoche(7.05))
    s, el, calc, ef, fer = lu(M.normaliser(e))
    bx1 = ef["bandes"][0]
    secs = [(x["b"], x["lues"], round(x["faces"]["sup"]["M"], 1)) for x in fer["sections"] if x["bande"] == "BX1"]
    chk(f"encoche au ras des pieds : M⁻ de BX1 = {bx1['m_moins']:.0f} kN·m par mètre de béton (était −102 ; contre-vérification 209), sur 0,30 m ; la section de M⁻ "
        "fait 30 cm, celle de M⁺ et de V à d 50 cm", abs(-bx1["m_moins"] / 209 - 1) < 0.05 and [x[0] for x in secs] == [50, 30] and "sup" in secs[1][1]
        and abs(secs[1][2] + bx1["M_moins"]) < 0.2, (bx1["m_moins"], secs))
    hors = [r["rep"] for r in fer["renforts"] if r["type"] == "bande" and not all(G.dans_polygone(x + (bx - x) * 1e-6, y + (by - y) * 1e-6, calc["modele"]["contour"])
                                                                                 for x, y in r["coins"] for bx, by in [G.centre(r["coins"])])]
    chk("… et aucun coin de renfort de bande hors de la dalle", not hors, hors)


# ------------------------------------------------------------------ GRUE-07 : les bords obliques
def tournee(ang, Lx=8.0, Ly=7.4, a=5.0, ex=0.3, ey=-0.2, h=0.5, b=None, bande=0.5):
    """Une dalle rectangulaire et son châssis, tournés ensemble de ``ang`` degrés (saisie en contour ; 0 : le rectangle)."""
    el = PR.nouveau()
    el["dalle"].update(Lx=Lx, Ly=Ly, h=h)
    el["grue"].update(a=a, b=b or a, ex=ex, ey=ey, beta=float(ang), dmin=0.01)
    el["bandes"]["largeur"] = bande
    if ang:
        som = G.tourner(0, 0, [(0, 0), (Lx, 0), (Lx, Ly), (0, Ly)], ang)
        xs, ys = zip(*som)
        c = G.tourner(0, 0, [(Lx / 2 + ex, Ly / 2 + ey)], ang)[0]
        el["dalle"].update(forme="contour", sommets=[[round(x, 3), round(y, 3)] for x, y in som])
        el["grue"].update(ex=c[0] - (min(xs) + max(xs)) / 2, ey=c[1] - (min(ys) + max(ys)) / 2)
    return el


def grue_07():
    """Tourner la dalle avec son châssis ne change rien à ses efforts. Contre-vérification (élément BFS, 12 positions × 3 k) : V à d
    des quatre bandes de 85,5 à 88,5 kN, et au plus 60,9 kN à moins de 0,60 m d'un bord — les 160 kN lus à 0,15 m du bord étaient
    faux (dérivées troisièmes sur un bord maillé en escalier) ; admis : 0,564 × 0,75 × 0,50 × 0,50 × 10³ = 105,7 kN."""
    res = {}
    for ang in (0, 10, 30, 45):
        e = etat((350, 440, 440, 350), [(["limite"], "2")], [(150, 150, 700, 400)])
        t = tournee(ang)
        M._f(e)["dalle"].update(t["dalle"])
        M._f(e)["grue"].update(t["grue"])
        s, _, _, ef, _ = lu(M.normaliser(e))
        res[ang] = (s["statut"], s["taux"], {b["nom"]: b["V_d"] for b in ef["bandes"]}, max(b["M_plus"] for b in ef["bandes"]))
    ecart = max(abs(res[a][2][n] / res[0][2][n] - 1) for a in (10, 30, 45) for n in res[0][2])
    chk(f"la même fondation tournée de 10, 30 et 45° : V à d de chaque bande à 5 % près de la dalle droite (au pire {100 * ecart:.1f} % ; était 160,1 kN au lieu de 80,3), "
        f"« Conforme » à {', '.join(str(res[a][1]) for a in (0, 10, 30, 45))} % (était « Non conforme » 151 % à 45°)",
        ecart < 0.05 and all(res[a][0] == "Conforme" and abs(res[a][1] - 77) <= 2 for a in res) and all(abs(res[a][3] / res[0][3] - 1) < 0.05 for a in res), res)
    pire = {}
    for ang, Lx, Ly, a, h, R in ((17, 7.7, 7.9, 5.0, 0.4, (500, 300, 600, 200)), (20, 5.5, 7.0, 3.8, 0.6, (300, 600, 200, 500)), (45, 7.1, 6.9, 5.0, 0.4, (400, 150, 700, 300)),
                                 (58, 9.9, 8.5, 6.0, 0.5, (300, 500, 650, 250)), (80, 6.4, 6.6, 4.5, 0.8, (600, 200, 450, 350))):
        d0 = moteur(tournee(0, Lx, Ly, a, h=h), R, k=10.0)[2]["bandes"]
        dt = moteur(tournee(ang, Lx, Ly, a, h=h), R, k=10.0)[2]["bandes"]
        pire[ang] = max(v_metre(b) for b in dt) / max(v_metre(b) for b in d0) - 1
    chk(f"cinq autres dalles tournées de 17 à 80° (des appuis à 0,30 m d'un bord oblique) : V à d à 8 % près de la dalle droite ({100 * min(pire.values()):+.1f} à {100 * max(pire.values()):+.1f} % ; "
        "l'audit : 27 dalles sur 60 à plus de 5 %, jusqu'à + 133 %)", max(abs(x) for x in pire.values()) < 0.08, pire)
    # un pied à 0,05 ou 0,15 m d'un bord oblique : l'effort du bord ET le bord en escalier ; V s'y tire des moments
    pire = {}
    for k in (dict(ang=45, Lx=7.26, Ly=7.4, a=5.06, b=6.35, ex=-0.35, ey=0.225, h=0.6, bande=1.0, R=(900, 100, 500, 100)),
              dict(ang=45, Lx=7.93, Ly=5.73, a=5.43, b=4.68, ex=-0.2, ey=-0.225, h=0.5, bande=0.5, R=(900, 300, 900, 100)),
              dict(ang=30, Lx=7.73, Ly=7.83, a=6.58, b=6.23, ex=0.175, ey=-0.25, h=0.6, bande=0.5, R=(300, 900, 300, 300))):
        ang, R = k.pop("ang"), k.pop("R")
        d0, dt = (moteur(tournee(x, **k), R, k=5.0)[2]["bandes"] for x in (0, ang))
        pire[k["Lx"]] = max(v_metre(b) for b in dt) / max(v_metre(b) for b in d0) - 1
    chk(f"trois dalles dont un pied est à 0,05 ou 0,15 m d'un bord oblique : à 10 % près de la dalle droite ({100 * min(pire.values()):+.1f} à "
        f"{100 * max(pire.values()):+.1f} % ; sans les moments, + 20 à + 30 %)", max(abs(x) for x in pire.values()) < 0.10, pire)


# ------------------------------------------------------------------ GRUE-18 : le moment au bord d'un plot coulé
def plots_coules(L, a, h, cote, haut, R, maille):
    """Le moteur seul, k = 2 : (le modèle, les efforts, le principe) d'une dalle L × L à plots coulés en place."""
    el = carree(L, h, a=a, plots={"type": "coule", "a": cote, "b": cote, "h": haut})
    el["options"]["maille"] = maille
    m, _, ef = moteur(el, R)
    return m, ef, AR.calculer(PR.lire(el), m, ef)


def grue_18():
    """Au coin d'une partie plus épaisse, le moment d'une plaque est un pic qui monte sans fin quand la maille s'affine : il se lit en
    moyenne sur une largeur (0,50 m, celle des bandes), côté dalle, le long du bord du plot.

    Contre-vérification (sa plaque, lignes du maillage SUR les bords des plots, moyenne sur 0,50 m au nu) : 173, 126 et 128 kN·m/m.
    À la main, 173 kN·m/m, h = 0,40 m, d = 40 − 7 = 33 cm : A_s = 173·10⁶ ÷ (333,3 × 0,9 × 330) = 1 748 mm²/m, soit 994 de plus que le
    treillis Ø12 e 15 (754) ; le module en ajoutait 558 (129,9 kN·m/m)."""
    lus, taux = {}, {}
    for nom, args, ref in (("1,50 × 0,50, h 0,40", (8.0, 5.0, 0.40, 1.5, 0.5, (100, 200, 1400, 200)), 173.0), ("1,30 × 0,50, h 0,35", (8.0, 5.0, 0.35, 1.3, 0.5, (100, 200, 1000, 200)), 126.0),
                           ("2,00 × 0,35, h 0,50", (8.0, 6.0, 0.50, 2.0, 0.35, (150, 300, 1200, 300)), 128.0)):
        for maille in (0.2, 0.1):
            _, ef, fer = plots_coules(*args, maille)
            lus[nom, maille] = max(r["m_dim"] for r in fer["renforts"] if r["type"] == "local" and r["face"] == "inf") / ref - 1
            taux[nom, maille] = (fer["hauteur"]["taux"], fer["etat"])
    chk("trois dalles à plots coulés, mailles 0,20 et 0,10 m : m au nu du plot à 12 % près de la contre-vérification "
        f"({100 * min(lus.values()):+.0f} à {100 * max(lus.values()):+.0f} % ; était − 25 à + 126 %)", all(abs(x) < 0.12 for x in lus.values()), lus)
    chk("… et le même verdict aux deux mailles : la hauteur tient partout (90 et 92 %, 87 et 93, 71 et 71 % ; était 76 et 127, 115 et 133, 79 et 87 %)",
        all(t < 1 and e == "ok" for t, e in taux.values()) and all(abs(taux[n, 0.2][0] - taux[n, 0.1][0]) < 0.08 for n, _ in taux), taux)
    s, el, calc, ef, fer = lu(etat((100, 200, 1400, 200), [(["limite"], "4,9"), (["dalle", "h"], "0,4"), (["grue", "a"], "5"), (["grue", "b"], "5"), (["grue", "plots", "type"], "coule"),
                                                           (["grue", "plots", "a"], "1,5"), (["grue", "plots", "b"], "1,5"), (["grue", "plots", "h"], "0,5")]))
    plus = max(r["renfort_pm"] for r in fer["renforts"] if r["type"] == "local" and r["face"] == "inf")
    chk(f"à l'écran, plots de 1,50 m : {plus:.0f} mm²/m de plus que le treillis au bord du plot (994 à la main ; était 558), « Conforme » {s['taux']} %",
        plus / 994 > 0.95 and plus / 994 < 1.15 and s["statut"] == "Conforme", (plus, s))
    regle = "au bord des plots, côté dalle, en moyenne sur 0,50 m"
    chk("… la règle dite dans la fenêtre de calcul et dans l'aide « Dans SCIA » ; pas un mot sans plot coulé ni angle rentrant",
        regle in txt(s["volets"]) and regle in txt(SA.aide_scia(el, calc["modele"], ef, fer)) and SA.moments_moyens(moteur(carree(8.0), (400, 500, 500, 400))[2]) == "", SA.moments_moyens(ef))
    # la même classe : l'angle rentrant d'une dalle en L
    angle = {}
    for maille in (0.2, 0.1):
        el = carree(8.0, a=4.6)
        el["dalle"].update(forme="contour", sommets=[[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [1.2, 8.0], [1.2, 6.8], [0.0, 6.8]])
        el["options"]["maille"] = maille
        m, _, ef = moteur(el, (1200, 300, 300, 300))
        g = ef["grille"]
        angle[maille] = float(ef["noeuds"]["inf_x"][int(round(6.8 / g["b"])), int(round(1.2 / g["a"]))])
    chk(f"angle rentrant d'une dalle en L : m_x = {angle[0.2]:.0f} et {angle[0.1]:.0f} kN·m/m aux mailles 0,20 et 0,10 m (contre-vérification 198 ; était 258 et 311 au point)",
        all(abs(x / 198 - 1) < 0.05 for x in angle.values()), angle)
    # la relation générale : le plot sur la grille, la lecture ne dépend plus de la maille
    fins = [[max(plots_coules(8.0, a, 0.5, 2.0, 0.35, R, x)[1]["extremes"][c] for c in ("inf_x", "inf_y")) for x in mailles]
            for a, R, mailles in ((6.0, (150, 300, 1200, 300), (0.25, 0.2, 0.125, 0.1)), (5.2, (500, 900, 300, 600), (0.2, 0.1)))]
    chk("plots dont les bords sont sur la grille : m au point des mailles 0,25 à 0,10 m à 3 % près (" + " / ".join(" ; ".join(f"{x:.0f}" for x in f) for f in fins) + ")",
        all(max(f) / min(f) < 1.03 for f in fins), fins)


# ------------------------------------------------------------------ GRUE-05 (et CROI-05) : une faute de pose
def note_textes(e):
    """Tous les textes des planches de la note PDF (sans la dessiner)."""
    def lire(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from lire(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from lire(v)
    return " ".join(" ".join(lire(NS.sections(e))).replace(C.NBSP, " ").split())


def grue_05():
    """Une fondation dont un contrôle de pose est « Non conforme » n'est jamais « Conforme » — ni au résumé, ni sur la garde de la note.
    Son taux reste celui du calcul (56 %) : rien n'est inventé. À la main : une platine de 0,80 m sur un plot de 0,60 m déborde de
    0,10 m de chaque côté ; des plots de 6,50 m sous des pieds à 6,00 m se recouvrent de 0,50 m."""
    pref = (["grue", "plots", "type"], "prefabrique")
    r1 = (350, 440, 440, 350)
    etats = {
        "platine 0,80 sur plot 0,60 (56 %)": (etat(r1, [(["limite"], "1,5"), (["grue", "rect", "a"], "0,8"), (["grue", "rect", "b"], "0,8"), pref, (["grue", "plots", "a"], "0,6"),
                                                        (["grue", "plots", "b"], "0,6")]), "Non conforme", "une surface d'appui sort de son plot"),
        "appui 0,50 sur plot coulé 0,40 (50 %)": (etat((120,) * 4, [(["grue", "plots", "type"], "coule"), (["grue", "plots", "a"], "0,4"), (["grue", "plots", "b"], "0,4")]), "Non conforme",
                                                  "une surface d'appui sort de son plot"),
        "plots de 2,50 m, châssis de 2,40 m": (etat(r1, [(["limite"], "1,5"), (["grue", "a"], "2,4"), (["grue", "b"], "2,4"), (["dalle", "h"], "1"), pref]), "Non conforme", "deux plots se chevauchent"),
        "appui à 0,35 m du bord, mini 0,50 m": (etat(r1, [(["limite"], "1,5"), (["dalle", "Lx"], "7,2"), (["dalle", "Ly"], "7,2")]), "À vérifier", "une plaque est à 0,35 m du bord, sous la distance mini de 0,50 m"),
    }
    for nom, (e, mot, phrase) in etats.items():
        s, el, calc, _, _ = lu(e)
        bloque, avertit = M.controles_export(el, calc)
        taux_calcul = max(M.SR.synthese(el, calc)["taux"], M.armatures(el, calc)["taux"])
        V.vider_cache()
        chk(f"{nom} : résumé et garde de la note « {mot} » (étaient « Conforme »), avec la phrase de l'export",
            s["statut"] == NS._pastille(e)[0] == mot and phrase in s["gouvernant"] and phrase in bloque + avertit, (s, bloque, avertit))
        if mot == "Non conforme" and "%" in nom:
            chk(f"… le taux écrit reste celui du calcul ({s['taux']} %), rien d'inventé ; la page Sol de la note dit la faute elle-même",
                s["taux"] == C.pct(taux_calcul) and (phrase[0].upper() + phrase[1:] + ".") in note_textes(e), (s["taux"], taux_calcul))
    s, el, calc, _, _ = lu(etats["appui à 0,35 m du bord, mini 0,50 m"][0])
    chk("la carte CONTRÔLES dit « À vérifier » avec un appui trop près du bord (son titre disait « Conforme »)", "Contrôles À vérifier" in txt(s["html"]), txt(s["html"])[:900])
    # la relation générale : chaque faute de pose, une à une, retire « Conforme » ; un k non coché, qui ne dit rien de la dalle, non
    e = etat(r1, [(["limite"], "1,5"), pref, (["grue", "plots", "a"], "1,5"), (["grue", "plots", "b"], "1,5")])
    ok = lu(e)[0]["statut"]
    faux = {}
    controles = PR.modele(M._f(e))["controles"]
    for cle, v in (("plots_couvrent", [True, True, False, True]), ("plots_separes", False), ("plots_dedans", [False, True, True, True])):
        calc = M.calculer(M._f(e))
        el = M._f(e)
        m = dict(calc["modele"], controles=dict(controles, **{cle: v, "plots_ok": False}))
        faux[cle] = M.synthese_note(el, dict(calc, modele=m), M.SR.synthese(el, calc))["niveau"]
    V.vider_cache()
    chk("témoin « Conforme » ; chaque contrôle de plot faux, un à un, donne « Non conforme »", ok == "Conforme" and set(faux.values()) == {"r"}, (ok, faux))
    e = etat(r1, [(["limite"], "1,5")] + [(["sol", "k", str(i), "scia"], False) for i in range(len(M._f(M.nouvel_etat())["sol"]["k"]))])
    s, el, calc, _, _ = lu(e)
    chk("aucun k coché « SCIA » : l'export est refusé, le résumé reste celui du calcul", M.controles_export(el, calc)[0] == ["aucun k coché « SCIA »"] and s["statut"] == "Conforme", s)
    # deux fondations : la faute de pose passe devant un taux plus fort (resume_note relisait le seul taux)
    e = etat(r1, [(["limite"], "1")])
    e["fondations"].append(dict(M._f(etats["platine 0,80 sur plot 0,60 (56 %)"][0]), nom="F2"))
    s = M.resultat(M.normaliser(e))["resume"]
    V.vider_cache()
    chk("deux fondations, F1 conforme et plus chargée, F2 mal posée : « Non conforme », F2 nommée", s["statut"] == "Non conforme" and s["gouvernant"].startswith("F2"), s)
    # la même classe : le treillis sous A_s,min faisait écrire 101 %, un taux inventé. À la main, h = 50 cm, C30/37 : 0,26 × 2,8965 ÷ 500 × 1000 × 500
    # = 753 mm²/m pour 452 posés (Ø12 e 25) : 166 %
    s, _, _, _, fer = lu(etat(r1, [(["limite"], "1,5"), (["armatures", "inf", "x", "e"], "250")]))
    chk(f"treillis Ø12 e 25 sous le minimum : « Non conforme » {s['taux']} %, le taux du minimum (753 ÷ 452 à la main ; était 101 %, inventé)",
        s["statut"] == "Non conforme" and s["taux"] == C.pct(0.26 * 2.8965 / 500 * 500000 / (math.pi * 144 / 4 / 0.25)) == 166 and "Treillis sous le minimum" in s["gouvernant"], (s["taux"], s["gouvernant"]))


# ------------------------------------------------------------------ GRUE-01 : un jeu de réactions à moitié saisi
def grue_01():
    """Une donnée incomplète n'est jamais « Conforme ». Jeu 2 : 150 / 150 / 1900 / (vide) — le module l'écartait sans un mot : « Conforme » 55 %.
    Une fois P4 = 150 saisi : V à d de BX2 = 214,7 kN par la plaque épaisse de la contre-vérification, pour 105,7 admis (τ_adm × 0,75 × h × b
    = 0,564 × 0,75 × 500 × 500 = 105,7 kN), soit 203 % ; le module, 205 %."""
    def deux(*jeux):
        return etat((350, 440, 440, 350), [(["limite"], "1,5")], list(jeux))
    phrase = "jeu 2 : P4 à saisir"
    e = deux((150, 150, 1900, None))
    s, el, calc, _, _ = lu(e)
    V.vider_cache()
    chk("jeu 2 à moitié saisi : « Données incomplètes » et « jeu 2 : P4 à saisir » au résumé (était « Conforme » 55 %) ; la garde de la note aussi",
        s["statut"] == NS._pastille(e)[0] == "Données incomplètes" and s["taux"] is None and s["gouvernant"].endswith(phrase), s)
    chk("… la phrase dans la rubrique Réactions, la carte SOL et la page Données de la note ; l'étape « Données » décochée",
        "Jeu 2 : P4 à saisir" in txt(s["donnees"]) and f"Réactions Données incomplètes {phrase}" in txt(s["html"]) and "Sol Données incomplètes" in txt(s["html"])
        and "Jeu 2 : P4 à saisir — hors du calcul." in note_textes(e) and M.SR.etapes(el, calc, M.SR.synthese(el, calc), None, None, False, False)[0] == ("Données", False),
        txt(s["html"])[:700])
    refus = None
    try:
        M._proposer(el, "0,5")
    except ValueError as x:
        refus = str(x)
    chk("… l'export et « Proposer » refusés avec elle (le fichier SAF partait sans ce jeu)", M.controles_export(el, calc)[0] == [phrase] and refus == phrase, (M.controles_export(el, calc)[0], refus))
    s, *_ = lu(deux((150, 150, 1900, 150)))
    chk("P4 = 150 kN saisi : « Non conforme » 205 %", s["statut"] == "Non conforme" and s["taux"] == 205, s)
    a, b = lu(deux())[0], lu(deux((None,) * 4))[0]
    chk("un second jeu entièrement vide : rien ne change (« Conforme » 55 %)", (a["statut"], a["taux"], a["gouvernant"]) == (b["statut"], b["taux"], b["gouvernant"]) == ("Conforme", 55, "F1 · armatures 55 %"), (a, b))
    # la relation générale : 0 ou 4 cases remplies, rien à dire ; 1, 2 ou 3, le jeu et ses cases sont nommés
    vus = {n: M.SS.jeux_a_finir(M._f(deux(tuple(100 if i < n else None for i in range(4))))) for n in range(5)}
    chk("de zéro à quatre cases remplies : seules une, deux ou trois se disent, avec leurs pieds",
        vus == {0: "", 1: "jeu 2 : P2, P3 et P4 à saisir", 2: "jeu 2 : P3 et P4 à saisir", 3: "jeu 2 : P4 à saisir", 4: ""}, vus)
    e = etat((350, 440, 440), [(["limite"], "1,5")])
    s, el, calc, _, _ = lu(e)
    chk("un seul jeu, à moitié saisi : la case, pas « aucun jeu complet »", s["gouvernant"].endswith("jeu 1 : P4 à saisir") and M.controles_export(el, calc)[0] == ["jeu 1 : P4 à saisir"], s)


# ------------------------------------------------------------------ GRUE-06 et GRUE-03 : le k repris d'une note de sol
def note_de_sol(*mods):
    e = SOL.nouvel_etat()
    for c, v in mods:
        x = SOL.modifier(e, c, v)
        assert not x, x
    return e


def reprise(R, sol, *mods):
    """Une note SAF neuve qui « Reprend » la note de sol ``sol``."""
    e = etat(R, mods)
    x = M.modifier(e, ["sol", "reprise"], {"nom": "note de sol", "etat": sol})
    assert not x, x
    return e


def sans_les_cles(page):
    """La page telle qu'une note SAF enregistrée avant le 24/12/2026 la garde : ni "B", ni "L", ni "position"… en nombres."""
    return {k: v for k, v in page.items() if k not in ("B", "L", "D", "q", "position")}


def grue_06():
    """k = q/w dépend de la taille de la fondation. Contre-vérification (tassement par intégration directe) : semelle 2 × 2 m, k = 17,60 ;
    8 × 8 m, 5,89 MN/m³ ; à l'angle de la semelle de 2 × 2 m, 59,90. Le k d'une semelle de 2 × 2 m sous une dalle de 8 × 8 m est trois fois
    trop raide : 98 % au lieu de 104 %. Écart admis entre la semelle et la dalle : 10 % de chaque côté."""
    couche, q = (["sondages", "0", "couches", "2", "h"], "40"), (["q"], "60")
    carre = lambda c: ((["B"], c), (["L"], c))  # noqa: E731
    R, lim = (683, 858, 858, 683), (["limite"], "3")
    phrase = "k calculé pour une semelle de 2,00 × 2,00 m ; la dalle fait 8,00 × 8,00 m"
    e = reprise(R, note_de_sol(couche, q), lim)
    s, el, calc, _, _ = lu(e)
    chk("note de sol neuve (semelle 2 × 2 m) sous une dalle de 8 × 8 m : « À vérifier » (était « Conforme, attention » 98 %, sans un mot), avec la phrase",
        s["statut"] == NS._pastille(e)[0] == "À vérifier" and phrase in txt(s["gouvernant"]), s)
    chk("… écrite sous « Repris de », dans la carte SOL et dans la note", all(phrase in t for t in (txt(s["donnees"]), txt(s["html"]), note_textes(e))), txt(s["html"])[:500])
    e8 = reprise(R, note_de_sol(couche, q, *carre("8")), lim)
    s8, el8, *_ = lu(e8)
    chk("la même note refaite pour 8 × 8 m : aucune réserve, « Non conforme » 104 %", M.SS.reserves_sol(el8) == [] and (s8["statut"], s8["taux"]) == ("Non conforme", 104), s8)
    refus = [M.modifier(e8, ["dalle", c], "10") for c in ("Lx", "Ly")]
    chk("… la dalle portée ensuite à 10 × 10 m : la réserve apparaît, au calcul et non à la reprise",
        refus == [None, None] and txt(M.SS.reserves_sol(M._f(e8))[0]) == "k calculé pour une semelle de 8,00 × 8,00 m ; la dalle fait 10,00 × 10,00 m", M.SS.reserves_sol(M._f(e8)))
    ang = reprise(R, note_de_sol(couche, q, *carre("8"), (["position"], "angle")), lim)
    chk("k lu à l'angle de la semelle (× 3) : « k lu à l'angle de la semelle, pas au centre », « À vérifier »",
        M.SS.reserves_sol(M._f(ang)) == ["k lu à l'angle de la semelle, pas au centre"] and lu(ang)[0]["statut"] == "À vérifier", M.SS.reserves_sol(M._f(ang)))
    # la relation générale : la réserve paraît au-delà de 10 % sur l'un ou l'autre côté, dans les deux sens, quel que soit l'ordre des côtés —
    # la même que la page porte ses nombres ou seulement son texte
    page = dict(M._f(e8)["sol"]["reprise"]["page"], reserves=[], niveau="i")
    el = PR.lire(dict(PR.nouveau(), dalle=dict(PR.nouveau()["dalle"], Lx=8.0, Ly=6.0)))
    fautes = []
    for a, b, veut in ((8, 6, 0), (6, 8, 0), (8.8, 6.6, 0), (7.2, 5.4, 0), (8.81, 6, 1), (8, 5.39, 1), (5.39, 8, 1), (2, 2, 1), (20, 20, 1)):
        neuve = dict(page, B=float(min(a, b)), L=float(max(a, b)), position="centre")
        texte = dict(sans_les_cles(page), phrase=f"semelle {C.nb(a)} × {C.nb(b)} m à D = 1 m · q = 60 kPa")
        n = [len(M.SS._semelle_reprise(el, p)) for p in (neuve, texte)]
        if n != [veut, veut]:
            fautes.append((a, b, n))
    chk("dalle 8 × 6 m : aucune réserve de 7,2 × 5,4 à 8,8 × 6,6 m, une au-delà ; la même avec les nombres de la page ou avec son seul texte", not fautes, fautes)
    t30 = G.tourner(0, 0, [(0, 0), (8, 0), (8, 6), (0, 6)], 30.0)
    chk("une dalle tournée de 30° garde ses deux côtés (6 × 8 m), pas ceux de sa boîte droite", [round(x, 6) for x in G.petit_grand(t30)] == [6.0, 8.0], G.petit_grand(t30))
    libre = [M.SS._semelle_reprise(el, dict(sans_les_cles(page), phrase=p, mode=m, blocs=[])) for m, p in
             (("rapide", "q = 60 kPa · w = 10 mm"), ("cpt", "illisible"), ("plat", "plat 200 × 200 mm · α = 0,5"))]
    chk("une méthode sans semelle (k = q / w, plat) : aucune réserve de taille ; un profil dont la semelle ne se lit pas : « taille de la semelle non connue »",
        libre == [[], ["taille de la semelle non connue"], []], libre)
    chk("les positions sont celles du module de sol", [(k, lab) for k, lab, _ in M.SS.POSITIONS_SOL] == [(k, v) for k, v in SOL.SM.ST.POSITIONS.items() if k != "centre"])


def grue_03():
    """Une note de sol « À compléter » n'est jamais reprise en silence. Assise en cote à −1,00 m, terrain de CPT02 à −2 m : l'assise est 1 m
    AU-DESSUS du terrain de ce sondage — la semelle n'y est pas dans le sol."""
    sol = note_de_sol((["sondages", "+"], 1), (["cotes", "mode"], "cote"), (["cotes", "terrains", "2"], "-2"))
    e = reprise((350, 440, 440, 350), sol, (["limite"], "1,5"))
    s, el, calc, _, _ = lu(e)
    page = el["sol"]["reprise"]["page"]
    r = M.SS.reserves_sol(el)
    chk("terrain sous l'assise, note de sol « À compléter » : la fondation est « À vérifier » (était « Conforme » 51 %), la réserve écrite partout",
        page["statut"] == "À compléter" and s["statut"] == NS._pastille(e)[0] == "À vérifier" and r and all(txt(r[0]) in t for t in (txt(s["donnees"]), txt(s["html"]), note_textes(e))), (s, r))
    fautes = []
    for niveau, reserves, veut in (("c", [], ["note de sol à compléter"]), ("x", [], ["note de sol à compléter"]), ("i", [], []), ("c", ["Profil trop court pour CPT01 : k est surestimé."], ["Profil trop court pour CPT01 : k est surestimé."])):
        p = dict(sans_les_cles(page), niveau=niveau, reserves=reserves, phrase="semelle 8 × 8 m à D = 1 m · q = 60 kPa", blocs=[])
        lus = M.SS.reserves_sol(dict(el, sol=dict(el["sol"], reprise=dict(el["sol"]["reprise"], page=p))))
        if lus != veut:
            fautes.append((niveau, reserves, lus))
    chk("toute page « À compléter » ou « Calcul impossible » sans réserve écrite : « note de sol à compléter » ; celle qui dit la sienne la garde", not fautes, fautes)


# ------------------------------------------------------------------ GRUE-08 : C2 sous la partie décollée
def semelle_rigide(N, Mx, My, L, n=400):
    """σ max (kPa) sous une semelle carrée rigide, sol en compression seule : σ = max(0 ; a + b·x + c·y) qui équilibre N, M_x et M_y (Newton,
    n × n points). La statique seule : ni k, ni C2, ni la flexion de la dalle."""
    s = (np.arange(n) + 0.5) / n * L - L / 2
    X, Y = np.meshgrid(s, s)
    P, dA = np.stack([np.ones(X.size), X.ravel(), Y.ravel()]), (L / n) ** 2
    but, p = np.array([N, Mx, My]), np.array([N / L ** 2, 0.0, 0.0])
    for _ in range(60):
        q = p @ P
        on = q > 0
        p = p + np.linalg.solve((P[:, on] @ P[:, on].T) * dA, but - (P[:, on] @ q[on]) * dA)
    coins = np.array([[1.0, sx * L / 2, sy * L / 2] for sx in (-1, 1) for sy in (-1, 1)])
    return float((coins @ p).max())


def soulevee(h, R, limite, *mods, L="5", a="3,8"):
    """L'état du constat : dalle L × L, châssis a × a, appuis 0,80 × 0,80, Ø20 e 15."""
    fer = [(["armatures", f, s, c], v) for f in ("inf", "sup") for s in "xy" for c, v in (("d", "20"), ("e", "150"))]
    return etat(R, [(["grue", "a"], a), (["grue", "b"], a), (["grue", "rect", "a"], "0,8"), (["grue", "rect", "b"], "0,8"), (["grue", "dmin"], "0,1"), (["dalle", "Lx"], L), (["dalle", "Ly"], L),
                    (["dalle", "h"], h), (["limite"], limite), *fer, *mods])


def grue_08():
    """La couche C2 (Pasternak) agit aussi sous la partie décollée, et σ = k·w ne compte pas ce qu'elle porte : sous une dalle qui se
    soulève, σ passe sous la statique.

    À la main, 5 × 5 × 1,00 m, 0 / 0 / 700 / 700 kN, pieds à 3,8 m : N = 25 × 1,00 × 25 + 1 400 = 2 025 kN ; e = 1 400 × 1,90 ÷ 2 025 = 1,314 m
    (> L/6 = 0,833) ; contact 3 × (2,50 − 1,314) = 3,559 m ; σ = 2 × 2 025 ÷ (3,559 × 5) = 227,6 kPa = 2,32 kg/cm², au-dessus de la limite de 2,30.
    Le module (C2 = k/10) : 2,20. Même dalle de 0,80 m, 0 / 0 / 800 / 0, excentrée dans les deux sens : 2,81 kg/cm² pour 2,60 admis ; le
    module : 2,49. Choix du bureau encore ouvert (§ 12, choix 3) : σ ne change pas, « σ sans C2 » s'écrit à côté."""
    main = 2 * 2025.0 / (3 * (2.5 - 1400 * 1.9 / 2025) * 5) / V.KG_CM2
    rigide = (semelle_rigide(2025.0, 0.0, 1400 * 1.9, 5.0) / V.KG_CM2, semelle_rigide(1300.0, 800 * 1.9, 800 * 1.9, 5.0) / V.KG_CM2)
    etats = (("1", (0, 0, 700, 700), "2,3", 95, rigide[0]), ("0,8", (0, 0, 800, 0), "2,6", 96, rigide[1]))
    for h, R, lim, taux, stat in etats:
        e = soulevee(h, R, lim)
        s, el, calc, ef, fer = lu(e)
        z = M.SR.synthese(el, calc)["sans_c2"]
        ligne = f"{C.fr(z['sigma'] / V.KG_CM2, 2)} kg/cm² > {C.fr(float(lim.replace(',', '.')), 2)} kg/cm²"
        chk(f"5 × 5 × {h} m, {R} : σ sans C2 = {z['sigma'] / V.KG_CM2:.2f} kg/cm² (statique : {stat:.2f}) ; σ reste à {taux} % ; « À vérifier » au résumé et à la garde (était « Conforme, attention »)",
            abs(z["sigma"] / V.KG_CM2 / stat - 1) < 0.01 and s["taux"] == taux and s["statut"] == NS._pastille(e)[0] == "À vérifier" and ligne in txt(s["gouvernant"]), (z, s["statut"], s["gouvernant"]))
        chk("… la ligne dans la carte SOL et la page Sol de la note, sa règle dans la fenêtre de calcul et dans la note",
            f"σ sans C2 À vérifier σ max = {ligne}" in txt(s["html"]) and "Sol À vérifier" in txt(s["html"]) and f"À vérifier — σ sans C2 = {ligne}" in note_textes(e)
            and "le même calcul avec C2 = 0" in txt(s["volets"]) and "le même calcul avec C2 = 0" in note_textes(e), (txt(s["html"])[:700], txt(s["volets"])[:600]))
        chk("… et la fenêtre donne σ et la surface décollée sans C2 de chaque k coché « SCIA » (3 sur 5)", txt(s["volets"]).count("surface décollée sans C2") == len(PR.k_scia(el)) == 3)
    chk(f"à la main : {main:.2f} kg/cm² pour la première, au centième de l'intégration", abs(main - rigide[0]) < 0.005 and round(main, 2) == 2.32, (main, rigide))
    # les bornes : la limite tenue avec et sans C2 ; dépassée par σ lui-même ; C2 = 0 saisi ; une dalle qui porte partout
    vus = {}
    for nom, lim, mods in (("2,50", "2,5", ()), ("2,00", "2", ()), ("C2 = 0", "2,3", ((["options", "c2x"], "0"), (["options", "c2y"], "0")))):
        s, el, calc, _, _ = lu(soulevee("1", (0, 0, 700, 700), lim, *mods))
        vus[nom] = (s["statut"], s["taux"], "σ sans C2 OK" in txt(s["html"]), "σ sans C2 À vérifier" in txt(s["html"]))
    chk("limite 2,50 (tenue sans C2) : « Conforme » 88 %, la ligne dit « OK » ; 2,00 : « Non conforme » 110 % ; C2 = 0 saisi : pas de ligne, « Non conforme » 101 %",
        vus == {"2,50": ("Conforme", 88, True, False), "2,00": ("Non conforme", 110, False, True), "C2 = 0": ("Non conforme", 101, False, False)}, vus)
    appels, calculer = [], V.calculer
    V.calculer = lambda *a, **k: (appels.append(a[1]), calculer(*a, **k))[1]
    e = etat((350, 440, 440, 350), [(["limite"], "1,5"), (["dalle", "h"], "0,51")])
    s, el, calc, _, _ = lu(e)
    V.calculer = calculer
    chk("dalle type, qui porte partout : pas de ligne, pas un calcul de plus", "sans C2" not in txt(s["html"]) + txt(s["volets"]) and "sans C2" not in note_textes(e)
        and all(r["decolle"] == 0 and r["sans_c2"] is None for r in calc["par_k"]) and len(appels) == len(calc["par_k"]), (len(appels), len(calc["par_k"])))
    # plusieurs k, dont certains ne se soulèvent pas (dalle type, jeu 3 : 4 % à k = 2, rien à k = 10, où σ est le plus fort) : l'enveloppe
    s, el, calc, _, _ = lu(etat((135, 100, 800, 135), [(["limite"], "2")]))
    x = M.SR.synthese(el, calc)
    leves = {r["k"]: r["decolle"] > 0 for r in calc["par_k"] if r["k"] in (2.0, 10.0)}
    appels = []
    V.calculer = lambda *a, **k: (appels.append(a[1]), calculer(*a, **k))[1]
    e = etat((135, 100, 800, 135), [(["limite"], "2"), (["dalle", "h"], "0,51")])
    M.calculer(M._f(e))
    une = list(appels)
    M.calculer(M._f(e))
    M.modifier(e, ["sol", "k", "3", "scia"], True)
    M.calculer(M._f(e))
    V.calculer = calculer
    V.vider_cache()
    chk("… calculé une fois pour chacun des trois k cochés, rien de plus au calcul suivant ; un quatrième k coché ne calcule que lui",
        sorted(une) == [2.0, 2.0, 5.0, 5.0, 10.0, 10.0, 20.0, 30.0] and appels[len(une):] == [20.0], appels)
    # (01/01/2027, trouvé par le témoin d'identité du SAF) un k coché puis DÉCOCHÉ perd sa ligne : la fenêtre ne dépend pas de ce qui a
    # été calculé avant — le calcul gardé, lui, porte encore son « sans C2 »
    e, fenetres = soulevee("1", (0, 0, 700, 700), "2,3"), []
    for coche in (None, True, False):
        if coche is not None:
            M.modifier(e, ["sol", "k", "3", "scia"], coche)
        fenetres.append(txt(lu(e)[0]["volets"]))
    chk("un k coché puis décoché ne laisse pas sa ligne « sans C2 » dans la fenêtre : 3, 4, puis 3 lignes, et la même fenêtre qu'au départ",
        [f.count("surface décollée sans C2") for f in fenetres] == [3, 4, 3] and fenetres[0] == fenetres[2],
        [f.count("surface décollée sans C2") for f in fenetres])
    chk(f"dalle type qui ne se soulève qu'aux k faibles : σ sans C2 ({x['sans_c2']['sigma'] / V.KG_CM2:.3f}) se lit sur les mêmes k que σ ({x['sigma'] / V.KG_CM2:.3f}), jamais dessous",
        leves == {2.0: True, 10.0: False} and x["sans_c2"]["k"] == x["k"] == 10.0 and x["sans_c2"]["sigma"] >= x["sigma"], (leves, x["sans_c2"], x["sigma"]))
    # la relation générale : dès qu'un nœud se soulève, la plus grande des deux contraintes n'est jamais sous la statique
    lus, justes = {}, True
    for L, a, h, R, k in ((5.0, 3.8, 0.5, (0, 0, 1500, 0), 10.0), (5.0, 3.8, 0.8, (0, 200, 900, 200), 5.0), (7.0, 5.5, 0.8, (0, 0, 1200, 1200), 10.0), (7.0, 5.5, 0.8, (0, 0, 1600, 0), 30.0),
                          (8.0, 6.0, 0.6, (0, 0, 1000, 1000), 5.0), (8.0, 6.0, 0.6, (0, 0, 1400, 0), 10.0), (8.0, 6.0, 0.5, (300, 300, 300, 300), 10.0)):
        el = carree(L, h, a=a)
        el["grue"]["rect"] = {**el["grue"]["rect"], "a": 0.8, "b": 0.8}
        el["reactions"] = [{"nom": "", "P": [float(x) for x in R]}]
        m = PR.modele(PR.lire(el))
        r = V.par_k(m, [k])[0]
        V.sans_c2(m, [r], (0.1, 0.1))
        N = 25 * h * L * L + sum(R)
        stat = semelle_rigide(N, abs(R[2] + R[3] - R[0] - R[1]) * a / 2, abs(R[1] + R[2] - R[0] - R[3]) * a / 2, L)
        z = r["sans_c2"]
        justes = justes and (z is not None) == (r["decolle"] > 0) and (z is None or V.calculer(m, k)["ecart_equilibre"] < 1e-3)
        lus[L, h, R] = max(r["sigma_max"], (z or r)["sigma_max"]) / stat
        V.vider_cache()
    chk("sept dalles, trois tailles, trois k : « σ sans C2 » existe si et seulement si la dalle se soulève, ce calcul est en équilibre, et la plus grande des "
        f"deux contraintes vaut {min(lus.values()):.2f} à {max(lus.values()):.2f} fois la statique — jamais moins de 0,99", justes and min(lus.values()) > 0.99, lus)


# ------------------------------------------------------------------ GRUE-13 : une encoche coupe l'axe de deux pieds
U13 = ((5.4, 8, 2), (5.4, 6, 3), (2.6, 6, 4), (2.6, 8, 5))
H13 = ((2.6, 0, 0), (2.6, 2, 1), (5.4, 2, 2), (5.4, 0, 3), (5.4, 8, 6), (5.4, 6, 7), (2.6, 6, 8), (2.6, 8, 9))
QUATRE = ("BX1", "BX2", "BY1", "BY2")


def sommet_par_sommet(ajouts, R=(350, 440, 440, 350), limite="1,5"):
    """La dalle « Contour », ses sommets ajoutés un à un comme à l'écran : [l'état après chaque ajout]."""
    e, out = etat(R, [(["limite"], limite), (["dalle", "forme"], "contour")]), []
    for x, y, apres in ajouts:
        refus = M.modifier(e, ["dalle", "sommet", "+"], {"x": x, "y": y, "apres": apres})
        assert not refus, refus
        out.append(copy.deepcopy(e))
    return out


def portees(ef):
    """[(bande, pied)] : ce que chaque bande porte, sous le nom de son axe."""
    return sorted((G.nom_axe(b["nom"]), k) for b in ef["bandes"] for k in b["pieds"])


def grue_13():
    """Chaque pied est porté par sa bande BX et par sa bande BY, sur un morceau de BÉTON d'un seul tenant : une encoche qui coupe l'axe
    fait deux morceaux, un par pied — jamais une bande de moins.

    À la main, dalle en U (encoche de 2,60 à 5,40 m, fond à y = 6), pieds à 1 et 7 m : l'axe de BX1 (y = 7) est dans le béton de 0 à 2,60 et de
    5,40 à 8 m. V s'y lit à d = 0,44 m du nu, donc à x ≤ 0,31 et ≥ 1,69 m sous P1, ≤ 6,31 et ≥ 7,69 m sous P2."""
    tous = {(nom, k) for nom, pieds, _ in G.NOMS_BANDES for k in pieds}
    vus = {}
    for nom, ajouts in (("U", U13), ("H", H13)):
        for e in sommet_par_sommet(ajouts):                  # (chaque état passe par l'écran : aucun ne plante)
            s, el, calc, ef, fer = lu(e)
            if calc["refus"]:                                # (un contour à moitié tracé peut couper un appui : le refus est écrit)
                assert calc["refus"] == "Une surface d'appui sort de la dalle.", calc["refus"]
            else:
                assert set(portees(ef)) == tous and len(portees(ef)) == 8, (nom, portees(ef))
        vus[nom] = (e, s, el, calc, ef, fer)
    e, s, el, calc, ef, fer = vus["U"]
    morceaux = {b["nom"]: tuple(round(float(x), 6) + 0.0 for x in (*b["debut"], *b["fin"])) for b in ef["bandes"]}
    chk("dalle en U : BX1 en deux morceaux de béton, BX1-P1 de x = 0 à 2,60 et BX1-P2 de 5,40 à 8 (la bande disparaissait sans un mot) ; les trois autres entières",
        morceaux == {"BX1-P1": (0, 7, 2.6, 7), "BX1-P2": (5.4, 7, 8, 7), "BX2": (0, 1, 8, 1), "BY1": (1, 0, 1, 8), "BY2": (7, 0, 7, 8)}, morceaux)
    lus = {}
    for nom, x0 in (("BX1-P1", 0.0), ("BX1-P2", 5.4)):
        b = next(b for b in ef["bandes"] if b["nom"] == nom)
        x = x0 + b["s"][b["ok_v"]]
        lus[nom] = (round(float(x[x < x0 + 1.3].max()), 2), round(float(x[x > x0 + 1.3].min()), 2))
    chk("… V s'y lit à d de part et d'autre de chaque pied : x ≤ 0,31 et ≥ 1,69 sous P1, ≤ 6,31 et ≥ 7,69 sous P2 (au quart de maille)",
        all(a <= x + 1e-9 and x - a <= 0.05 + 1e-9 and z >= y - 1e-9 and z - y <= 0.05 + 1e-9 for (a, z), (x, y) in zip(lus.values(), ((0.31, 1.69), (6.31, 7.69)))), lus)
    note = note_textes(e)
    chk("… les deux morceaux à l'écran (fenêtre de calcul), dans l'aide « Dans SCIA » et dans la note, avec leur raison",
        all(m in t for m in ("BX1-P1", "BX1-P2") for t in (txt(s["volets"]), txt(SA.aide_scia(el, calc["modele"], ef, fer)), note))
        and all("BX1 coupée par le contour : BX1-P1 et BX1-P2, un morceau par pied" in t for t in (txt(s["volets"]), note)) and "Créer 5 bandes" in txt(SA.aide_scia(el, calc["modele"], ef, fer))
        and "Lire V à d : sur BX1-P1, à x = 0,31 ; 1,69 m · sur BX1-P2, à x = 6,31 ; 7,69 m." in txt(SA.aide_scia(el, calc["modele"], ef, fer)),
        txt(s["volets"])[:900])
    chk(f"dalle en U : « {s['statut']} » {s['taux']} %, l'effort tranchant de chaque morceau vérifié ({100 * fer['tranchant']['BX1-P1']['taux']:.0f} %)",
        s["statut"] == "Conforme" and all(t["taux"] is not None for t in fer["tranchant"].values()), (s["statut"], fer["tranchant"]))
    e, s, el, calc, ef, fer = vus["H"]
    chk(f"dalle en H (deux encoches) : un résultat (était « IndexError : list index out of range »), « {s['statut']} » {s['taux']} %, six bandes, dites « BX1 · BX2 » dans la carte",
        [b["nom"] for b in ef["bandes"]] == ["BX1-P1", "BX1-P2", "BX2-P4", "BX2-P3", "BY1", "BY2"] and s["statut"] == "Conforme" and "Effort tranchant BX1 · BX2" in txt(s["html"]), txt(s["html"])[:900])
    egaux = dict(ef, bandes=[dict(b, m_plus=70.0, m_moins=-10.0) for b in ef["bandes"]])
    chk("… et « BX1 = BX2 » quand les quatre morceaux sont pareils", SA.groupe_bandes(fer, egaux, "x")["nom"] == "BX1 = BX2", SA.groupe_bandes(fer, egaux, "x")["nom"])
    octets, _ = NS.pdf(e, {})
    chk("… et sa note PDF sort", octets[:4] == b"%PDF")
    e2 = sommet_par_sommet([(8, 2.6, 1), (6, 2.6, 2), (6, 5.4, 3), (8, 5.4, 4)])[-1]
    s, el, calc, ef2, fer = lu(e2)
    chk("la même encoche sur le bord droit : BY2 en deux morceaux", [b["nom"] for b in ef2["bandes"]] == ["BX1", "BX2", "BY1", "BY2-P3", "BY2-P2"], [b["nom"] for b in ef2["bandes"]])
    # un morceau trop court pour y lire V à d (pied à 0,50 m du bord, encoche à 1,10 m : d = 0,44 m du nu n'y tient d'aucun côté)
    e3 = etat((250, 300, 300, 250), [(["limite"], "1,5"), (["grue", "a"], "7"), (["grue", "dmin"], "0,2"), (["dalle", "forme"], "contour")])
    for x, y, apres in ((6.9, 8, 2), (6.9, 6, 3), (1.1, 6, 4), (1.1, 8, 5)):
        assert not M.modifier(e3, ["dalle", "sommet", "+"], {"x": x, "y": y, "apres": apres})
    s, el, calc, ef3, fer = lu(e3)
    phrase = "V à d ne se lit pas sur BX1-P1, BX1-P2 (à moins de d d'un bord ou d'une autre zone chargée) : effort tranchant non vérifié"
    chk("deux morceaux trop courts pour y lire V à d : nommés, « À vérifier », dans la carte et dans la note",
        s["statut"] == "À vérifier" and phrase in txt(s["html"]) and phrase in note_textes(e3) and [n for n, t in fer["tranchant"].items() if t["V"] is None] == ["BX1-P1", "BX1-P2"],
        (s["statut"], s["gouvernant"], {n: t["taux"] for n, t in fer["tranchant"].items()}, fer["alertes"]))
    # une entaille dont la pointe touche l'axe, un fond d'encoche exactement sur l'axe : la bande reste entière
    cen = G.pieds(4, 4, 6, 6)
    pointe = [(0, 0), (8, 0), (8, 8), (5, 8), (4, 7), (3, 8), (0, 8)]
    fond = [(0, 0), (8, 0), (8, 8), (6, 8), (6, 7), (2, 7), (2, 8), (0, 8)]
    ent = {nom: [(b["nom"], round(b["debut"][0], 6) + 0.0, round(b["fin"][0], 6)) for b in G.bandes_integration(c, cen, 0.0, 0.5) if b["nom"].startswith("BX1")] for nom, c in (("pointe", pointe), ("fond", fond))}
    chk("une entaille dont la pointe touche l'axe, un fond d'encoche sur l'axe : BX1 d'un seul tenant, 0 à 8 m (était coupée à la pointe : un seul pied)",
        ent == {"pointe": [("BX1", 0.0, 8.0)], "fond": [("BX1", 0.0, 8.0)]}, ent)
    # la garde : une bande que rien ne porte se dit, et la fondation n'est jamais « Conforme »
    entiere, mots = G.bandes_integration, {}
    for retire in (("BX1",), ("BX1", "BX2"), QUATRE):
        G.bandes_integration = lambda *a, **k: [b for b in entiere(*a, **k) if b["nom"] not in retire]
        try:
            M._CALCULS.clear(), M._EFFORTS.clear(), M._ARMATURES.clear()
            e = etat((350, 440, 440, 350), [(["limite"], "1,5"), (["dalle", "Lx"], "8,2")])
            s, el, calc, ef, fer = lu(e)
            phrase = "la bande BX1 sous P1 ; la bande BX1 sous P2"
            mots[retire] = (s["statut"], NS._pastille(e)[0], all(phrase in t for t in (txt(s["html"]), note_textes(e))), "la bande BX1 sous P1, la bande BX1 sous P2" in txt(s["html"]))
        finally:
            G.bandes_integration = entiere
            M._CALCULS.clear(), M._EFFORTS.clear(), M._ARMATURES.clear()
    chk("une, deux, quatre bandes retirées de force : aucun plantage, « À vérifier », la bande nommée dans la carte ARMATURES, dans « Non vérifiés » et dans la note",
        all(v == ("À vérifier", "À vérifier", True, True) for v in mots.values()), mots)
    # la relation générale : des encoches tirées au hasard — chaque pied porté par ses deux bandes, chaque morceau tout entier dans la dalle
    alea, fautes = random.Random(13), []
    for _ in range(300):
        c = [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)]
        x1, x2 = sorted(round(alea.uniform(1.6, 6.4), 2) for _ in range(2))
        z1, z2 = sorted(round(alea.uniform(1.6, 6.4), 2) for _ in range(2))
        p, q = round(alea.uniform(0.2, 3.0), 2), round(alea.uniform(0.2, 3.0), 2)
        if x2 - x1 < 0.1 or z2 - z1 < 0.1:
            continue
        c = [(0.0, 0.0), (8.0, 0.0), (8.0, z1), (8.0 - q, z1), (8.0 - q, z2), (8.0, z2), (8.0, 8.0), (x2, 8.0), (x2, 8.0 - p), (x1, 8.0 - p), (x1, 8.0), (0.0, 8.0)]
        if 8.0 - q < x2 and z2 > 8.0 - p:                    # (les deux encoches se rejoignent : le coin serait détaché)
            continue
        beta = alea.choice((0.0, 0.0, 10.0, 20.0))
        pieds = G.pieds(4, 4, 6, 6, beta) if beta else cen
        if not all(G.dans_dalle(c, G.rectangle(x, y, 0.3, 0.3, beta)) for x, y in pieds):
            continue
        bs = G.bandes_integration(c, pieds, beta, 0.5)
        dedans = all(G.dans_polygone(b["debut"][0] + (b["fin"][0] - b["debut"][0]) * t, b["debut"][1] + (b["fin"][1] - b["debut"][1]) * t, c) for b in bs for t in (0.001, 0.27, 0.5, 0.73, 0.999))
        if G.pieds_sans_bande(bs) or not dedans or sorted((G.nom_axe(b["nom"]), k) for b in bs for k in b["pieds"]) != sorted(tous):
            fautes.append((c, beta, [b["nom"] for b in bs]))
    chk("300 dalles à deux encoches tirées au hasard, droites ou tournées : chaque pied porté par sa bande BX et par sa bande BY, une fois, chaque morceau dans le béton", not fautes, (len(fautes), fautes[:2]))


    # le nom d'une bande, au bout de son axe : jamais sous l'appui ou le plot qui passe ce bord (les gardes des notes l'ont vu : BX2 et BY1,
    # morceaux d'un seul pied, s'ajoutaient à BX1 et BY2)
    triangle = carree(8.0)
    triangle["dalle"].update(forme="contour", sommets=[[8.0, 0.0], [8.0, 8.0], [0.0, 8.0]])
    larges = carree(8.0, plots={"type": "coule", "a": 2.6, "b": 2.6, "h": 0.3})
    lus = {}
    for nom, el in (("dalle en triangle", triangle), ("plots qui débordent", larges), ("dalle type", carree(8.0))):
        lus[nom] = noms_caches(DS.plan(el, PR.modele(PR.lire(el)), interactif=False))
    chk("dalle en triangle (deux pieds sur son bord oblique), plots qui débordent, dalle type : les quatre noms BX1 à BY2, chacun hors des appuis et des plots",
        all(noms == ["BX1", "BX2", "BY1", "BY2"] and not caches for noms, caches in lus.values()), lus)


def noms_caches(svg):
    """(les noms de bandes du plan, ceux dont le texte passe sous un appui ou un plot), lus dans le dessin."""
    polys = [[tuple(map(float, p.split(","))) for p in pts.split()] for pts in re.findall(r'<polygon class="sf-(?:appui|plot)" points="([^"]+)"', svg)]
    assert len(polys) >= 4, len(polys)
    noms, caches = [], []
    for attrs, nom in re.findall(r'<text ([^>]*fill="#[^>]*)>([^<]+)</text>', re.search(r'<g class="sf-bandes">.*?</g>', svg, re.S).group(0)):
        lu_ = dict(re.findall(r'([a-z-]+)="([^"]*)"', attrs))
        x, y, taille = (float(lu_[k]) for k in ("x", "y", "font-size"))
        a = math.radians(float((re.search(r"rotate\((\S+)", lu_.get("transform", "")) or [0, "0"])[1]))
        sens = -1.0 if lu_["text-anchor"] == "end" else 1.0
        # (le milieu des lettres, tous les dixièmes de lettre, sur les 1,5 cadratin de « BX1 »)
        points = [(x + 0.38 * taille * math.sin(a) + sens * s * taille * math.cos(a), y - 0.38 * taille * math.cos(a) + sens * s * taille * math.sin(a))
                  for s in np.linspace(0.0, 1.5, 31)]
        noms.append(nom)
        if any(G.dans_polygone(*p, q) for p in points for q in polys):
            caches.append(nom)
    return sorted(noms), caches


# ------------------------------------------------------------------ GRUE-14 : la stabilité sous charges majorées
def grue_14():
    """Ce que le module ne vérifie pas se dit. Dalle de 6,70 × 6,70 × 0,90 m, 0 / 0 / 1700 / 1700 kN, pieds à 6 m — à la main : N = 25 × 0,90 × 6,70² +
    3 400 = 4 410 kN ; e = 3 400 × 3 ÷ 4 410 = 2,31 m, au-delà de L/3 = 2,23 m. Quatre réactions positives ont toujours leur résultante entre les
    pieds : la dalle ne se renverse pas sous elles, et (L/2)/e n'est pas une sécurité ; c'est un pied qui s'arrache, sous les charges majorées,
    qui n'est ni saisi ni vérifié."""
    phrase = "la stabilité sous charges majorées (un pied qui s'arrache)"
    etats = {"dalle type": etat((350, 440, 440, 350)), "6,70 × 0,90 m, 0 / 0 / 1700 / 1700": soulevee("0,9", (0, 0, 1700, 1700), "5", (["grue", "rect", "a"], "0,5"), (["grue", "rect", "b"], "0,5"), L="6,7", a="6"),
             "plots coulés": etat((350, 440, 440, 350), [(["grue", "plots", "type"], "coule"), (["grue", "plots", "a"], "1,5"), (["grue", "plots", "b"], "1,5")]),
             "poids propre seul": M.nouvel_etat(), "appui hors de la dalle": etat((350, 440, 440, 350), [(["grue", "ex"], "1")]),
             "armatures hors du moteur": etat((350, 440, 440, 350), [(["dalle", "beton"], "C45/55")])}
    dits = {nom: (phrase in txt(lu(e)[0]["html"]), phrase in note_textes(e)) for nom, e in etats.items()}
    chk("« Non vérifiés » nomme la stabilité sous charges majorées : à l'écran de toutes les fondations, et dans la note de toutes celles qui ont des réactions et un "
        "calcul — même quand le béton est hors du moteur des dalles (la note n'y écrivait pas la ligne)",
        all(a for a, _ in dits.values()) and all(dits[n][1] for n in dits if n not in ("poids propre seul", "appui hors de la dalle")), dits)
    # la raison écrite dans la doc : la résultante de quatre réactions positives reste entre les pieds
    alea, pire = random.Random(14), 0.0
    for _ in range(20000):
        a, L = alea.uniform(1.0, 9.5), 10.0
        R = [alea.choice((0.0, alea.uniform(0, 2000))) * alea.uniform(0.9, 1.5) for _ in range(4)]
        N = 25 * alea.uniform(0.3, 2.0) * L * L * alea.uniform(0.0, 0.9) + sum(R)
        if N > 0:
            pire = max(pire, abs(R[2] + R[3] - R[0] - R[1]) * a / 2 / N / (L / 2), abs(R[1] + R[2] - R[0] - R[3]) * a / 2 / N / (L / 2))
    chk(f"20 000 tirages, coefficients de 0,9 à 1,5 : e ÷ (L/2) = {pire:.3f} au plus, jamais au-delà du pied", pire <= 0.95 + 1e-9, pire)


# ------------------------------------------------------------------ CROI-13 : l'enrobage dans la note
def croi_13():
    """L'enrobage saisi change la hauteur utile et les armatures : la note l'écrit à côté de d.

    À la main, h = 50 cm, enrobage 9 cm, Ø12 : d_x = 50 − 9 − 1 (jeu) − 0,6 = 39,4, arrondi au demi-cm inférieur 39,0 cm ; d_y = 50 − 9 − 1 − 1,2 − 0,6 = 38,2 → 38,0 ;
    m_Rd = 754 mm²/m × 333,3 × 0,9 × 390 = 88,2 kN·m/m. À 5 cm : 43,0 et 42,0 cm, 97,3 kN·m/m."""
    for c, dx, dy, mrd in ((5, 43.0, 42.0, 97.3), (9, 39.0, 38.0, 88.2)):
        e = etat((350,) * 4, [(["limite"], "2"), (["armatures", "enrobage"], str(c))])
        s, el, calc, ef, fer = lu(e)
        phrase = f"Lits : x contre l'enrobage ({c} cm), y posé dessus · jeu de pose 1 cm, arrondi 0,5 cm"
        note = note_textes(e)
        chk(f"enrobage {c} cm : la phrase de l'écran dans la note (le mot n'y était pas), devant d = {C.fr(dx, 1)} et {C.fr(dy, 1)} cm et m_Rd = {C.fr(mrd, 1)} kN·m/m",
            # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la note écrit « A_s » avec son indice (E3) ; ses planches portent
            #  le balisage « $A_s$ », que le PDF rend « As », l'indice à sa place)
            phrase in txt(s["volets"]) and phrase + "." in note and note.index(phrase) < note.index(f"d = {C.fr(dx, 1)} cm · $A_s$") < note.index(f"d = {C.fr(dy, 1)} cm · $A_s$")
            and round(fer["res"]["mRd"]["inf_x"], 1) == mrd, (note[note.find("Contrôles du moteur"):][:400], fer["res"]["mRd"]))
    # la relation générale : toute saisie qui entre dans le calcul se lit dans la note, telle que saisie
    saisies = [(["dalle", "Lx"], "8,37", "8,37 ×"), (["dalle", "Ly"], "8,43", "× 8,43"), (["dalle", "h"], "0,57", "× 0,57 m"), (["dalle", "beton"], "C35/45", "C35/45"), (["limite"], "1,37", "1,37 kg/cm²"),
               (["sol", "k", "0", "k"], "3,7", "3,7 ;"), (["grue", "a"], "5,91", "5,91 ×"), (["grue", "b"], "6,07", "× 6,07"), (["grue", "ex"], "0,11", "0,11 ;"), (["grue", "ey"], "-0,13", "; −0,13"),
               (["grue", "beta"], "3", "3 °"), (["grue", "dmin"], "0,17", "0,17 m"), (["grue", "rect", "a"], "0,62", "0,62 ×"), (["grue", "rect", "b"], "0,58", "× 0,58"),
               (["grue", "plots", "type"], "prefabrique", "Préfabriqués"), (["grue", "plots", "a"], "1,53", "1,53 ×"), (["grue", "plots", "b"], "1,47", "× 1,47"), (["grue", "plots", "h"], "0,43", "× 0,43"),
               (["options", "maille"], "0,19", "maille 0,19 m"), (["options", "c2x"], "0,13", "× 0,13"), (["options", "c2y"], "0,23", "k × 0,23"), (["armatures", "enrobage"], "4,7", "(4,7 cm)"),
               (["armatures", "ancrage"], "43", "43 Ø"), (["bandes", "largeur"], "1.0", "chaque bande (1,00 m"), (["reactions", "0", "P", "2"], "457", "457")]
    avant, apres = note_textes(etat((350, 440, 440, 350))), note_textes(etat((350, 440, 440, 350), [(c, v) for c, v, _ in saisies]))
    absentes = [("/".join(c), v, t) for c, v, t in saisies if t.lower() not in apres.lower()]
    deja = [t for _, _, t in saisies if t in avant]
    V.vider_cache()
    chk(f"{len(saisies)} saisies qui entrent dans le calcul, toutes changées : chacune se lit dans la note, et aucune n'y était avant", not absentes and not deja, (absentes, deja))


# ------------------------------------------------------------------ relecture du 24/12/2026 : le bord traversé de biais
# V à d par mètre de béton (kN/m) de chaque bande (BX1, BX2, BY1, BY2), dans une plaque ÉPAISSE écrite par le relecteur (Reissner-Mindlin, éléments
# de degré 4, l'effort tranchant est une inconnue du calcul) : dalle de 8 × 8 m, appuis 0,50 × 0,50, C2 = k/10, toutes les positions —
# (β, entraxe, h, e_x, e_y, largeur des bandes, réactions, k)
BIAIS = {
    (15, 5, 0.5, 0, 0.582, 0.5, (300, 500, 700, 500), 5): (225, 153, 152, 170),
    (20, 5, 0.5, 0, 0.4253, 0.5, (300, 500, 700, 500), 5): (245, 155, 160, 165),
    (20, 5, 0.5, 0, 0.3253, 0.5, (300, 500, 700, 500), 5): (200, 156, 162, 163),
    (30, 5, 0.5, 0, 0.1934, 0.5, (300, 500, 700, 500), 5): (282, 163, 182, 197),
    (30, 5, 0.5, 0, 0.1934, 1, (300, 500, 700, 500), 5): (213, 149, 156, 158),
    (30, 5, 0.5, 0, 0.0934, 0.5, (300, 500, 700, 500), 5): (229, 166, 187, 194),
    (30, 5, 0.5, 0, -0.0566, 0.5, (300, 500, 700, 500), 5): (170, 213, 190, 189),
    (45, 5, 0.5, 0, -0.0391, 0.5, (300, 500, 700, 500), 5): (226, 168, 168, 226),
    (45, 5, 0.5, 0, -0.0391, 1, (300, 500, 700, 500), 5): (187, 154, 154, 187),
    (30, 4.6, 1, 0, 0, 0.5, (300, 500, 700, 500), 5): (105, 105, 105, 105),
    (45, 4, 1, 0, 0, 0.5, (300, 500, 700, 500), 5): (80, 80, 80, 80),
}


def _coupe_de_biais(beta, R=(0, 0, 900, 500)):
    """(l'écart entre la somme des V des bandes d'une coupe ENTIÈRE inclinée de β sur les bords d'une dalle rectangle et les charges d'un côté, ces charges
    sous V), là où V se lit et à plus de h d'un coin de la dalle (une plaque mince y concentre une force) : la dalle couverte de bandes parallèles côte à
    côte, d'un bout à l'autre ; d'un côté de la coupe, le sol, le poids propre et les pieds."""
    el = carree(8.0, a=5.0, beta=float(beta), ey=0.19)
    m, r, _ = moteur(el, R, k=5.0, c2=False)
    d, h, t = r["dalle"], 0.5, math.radians(beta)
    u, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    c, dem, larg = np.array([4.0, 4.0]), 6.0, 0.5
    bandes = [{"nom": f"T{i}", "debut": tuple(c + (i + .5) * larg * n - dem * u), "fin": tuple(c + (i + .5) * larg * n + dem * u), "largeur": larg, "pieds": ()} for i in range(-12, 12)]
    geo = EF.sur_la_maille(dict(m, bandes=bandes), d, EF.geometrie_bandes(dict(m, bandes=bandes), h - 0.06))
    Mn, Vn = EF.champs_noeuds(d, r["deplacements"][0])
    somme = 0.0
    for g in geo:
        muu, _, mun = EF.rot_moments(Mn, u)
        somme = somme + EF.tranchant(d, Vn, Mn, g, mun, EF.integrer_bande(d, muu, g["p0"], u, -larg / 2, larg / 2, g["s"]))
    s = geo[0]["s"]
    q = (np.arange(6) + .5) / 6                           # le sol et le poids propre, sur 36 carreaux par élément (w aux nœuds, interpolé)
    X, Y = (np.add.outer(np.arange(k), q).ravel() * p for k, p in ((d.nx, d.a), (d.ny, d.b)))
    X, Y = (z.ravel() for z in np.meshgrid(X, Y))
    # (la réaction du sol k·w − le poids propre)
    net = d.k * np.maximum(EF._interp(d, r["deplacements"][0][0::3], X, Y), 0.0) - m["gamma"] * h
    pos, cen = (np.column_stack([X, Y]) - (c - dem * u)) @ u, [np.asarray(G.centre(p)) for p in m["plaques"]]
    pas = d.a / 6 * (abs(u[0]) + abs(u[1]))                # (un carreau que la coupe traverse compte pour sa part)
    st = np.array([float((net * np.clip((x - pos) / pas + 0.5, 0.0, 1.0)).sum()) * d.a * d.b / 36 - sum(R[i] for i in range(4) if (cen[i] - (c - dem * u)) @ u < x) for x in s])
    z = [(min(v) - h + 0.06, max(v) + h - 0.06) for v in ([float((np.asarray(p) - (c - dem * u)) @ u) for p in q_] for q_ in m["plaques"])]
    z += [(x - h, x + h) for x in (float((np.asarray(q_) - (c - dem * u)) @ u) for q_ in m["contour"])]
    lit = np.all([(s <= a) | (s >= b) for a, b in z], axis=0)
    return np.abs(somme - st)[lit], np.abs(st)[lit]


def biais():
    """Un châssis tourné dans une dalle droite : le bord n'est pas parallèle à la bande. La plaque mince y laisse courir, LE LONG DU BORD, un effort
    égal au moment de torsion pris dans le repère de ce bord, m_τν — pas m_sn, celui de la bande. Une coupe de la bande traverse la couche où il
    passe, quel que soit l'angle : V = ∫v − (1 − f₁)·m_τν(+b/2) + (1 − f₂)·m_τν(−b/2), f comptée perpendiculairement au bord.

    À la main, un bord incliné de δ sur la bande : au bord, m_νν = 0, donc ∫v = dM/ds + m_τν (l'équilibre d'une tranche dont la largeur varie) ;
    dans la dalle rien ne court au bord : V = dM/ds. Avec m_sn il restait m_τν − m_sn = 2·sin δ·(…) : 24 à 28 % de la coupe à 30 et 45°."""
    pire = {}
    for (beta, a, h, ex, ey, bande, R, k), vals in BIAIS.items():
        _, _, ef = moteur(carree(8.0, h, bande, a=a, beta=float(beta), ex=ex, ey=ey), R, k=k)
        for b, ve in zip(ef["bandes"], vals):
            pire[beta, a, h, ey, bande, b["nom"]] = v_metre(b) / ve - 1
    chk(f"{len(BIAIS)} châssis tournés de 15 à 45° dans une dalle de 8 × 8 m, un appui à 0,05 m du bord et plus, h 0,50 et 1,00 : V à d de la plaque épaisse à 7 % près sur "
        f"{len(pire)} bandes ({100 * min(pire.values()):+.1f} à {100 * max(pire.values()):+.1f} % ; il en manquait jusqu'à 39 %)", max(abs(x) for x in pire.values()) < 0.07,
        {k_: round(v, 3) for k_, v in pire.items() if abs(v) >= 0.07})
    s, _, _, ef, _ = lu(etat((300, 500, 700, 500), [(["grue", "a"], "5"), (["grue", "b"], "5"), (["grue", "beta"], "30"), (["grue", "dmin"], "0,05"), (["grue", "ey"], "0,19"), (["limite"], "4")]))
    v = max(v_metre(b) for b in ef["bandes"])
    chk(f"dalle 8 × 8 × 0,50, châssis 5 × 5 à 30°, e_y = 0,19 : V à d = {v:.0f} kN/m (était 171 ; plaque épaisse 282), « Non conforme » {s['taux']} % (était « Conforme » 81 %)",
        s["statut"] == "Non conforme" and abs(v / 282 - 1) < 0.08, (v, s["statut"], s["taux"]))
    # la relation générale : une coupe entière, de biais, équilibre les charges
    ec = {b: _coupe_de_biais(b) for b in (0, 15, 30, 45, 60)}
    faux = {b: float(e.max() / st.max()) for b, (e, st) in ec.items()}
    chk("une coupe ENTIÈRE inclinée de 0, 15, 30, 45 et 60° sur les bords, partagée en bandes : la somme des V équilibre les charges d'un côté — au pire "
        + " ; ".join(f"{100 * x:.1f} %" for x in faux.values()) + " (24 à 28 % à 30 et 45° avec m_sn)", max(faux.values()) < 0.04, faux)
    vals = [max(v_metre(b) for b in moteur(carree(8.0, a=5.0, beta=float(x), ey=0.1), (300, 500, 700, 500), k=5.0)[2]["bandes"]) for x in (0.0, 0.01, 1.0, 2.0)]
    chk(f"β = 0 ; 0,01 ; 1 ; 2° : V à d passe sans saut du bord parallèle au bord traversé de biais ({' ; '.join(f'{x:.1f}' for x in vals)} kN/m)",
        all(abs(y / x - 1) < 0.05 for x, y in zip(vals, vals[1:])) and abs(vals[1] / vals[0] - 1) < 1e-3, vals)


# ------------------------------------------------------------------ relecture du 24/12/2026 : l'encoche au ras des appuis
# la même plaque épaisse, V à d par mètre de béton de BX1 : une dalle L × l entaillée en haut de x₁ à x₂ jusqu'à y — (L, l, x₁, x₂, y, h, entraxe,
# e_y, largeur des bandes, réactions, k)
ENTAILLES = {
    (8, 7.5, 3.4, 4.6, 6.65, 0.5, 5.5, 0.1, 0.5, (600, 200, 600, 200), 2): 348,
    (8, 8, 2.3, 4.6, 6.35, 0.6, 5, -0.2, 0.5, (200, 200, 600, 600), 10): 285,
    (8.6, 8.4, 3.3, 5.7, 6.7, 0.4, 5, -0.2, 1, (600, 600, 200, 600), 2): 160,
    (7.5, 8, 2.35, 5.45, 7.25, 0.6, 6, 0.1, 1, (400, 400, 400, 200), 2): 145,
    (7.5, 8.4, 2.75, 5.15, 6.75, 0.4, 5, 0, 0.5, (600, 200, 400, 400), 5): 241,
    (7.5, 8, 2.35, 4.75, 7.2, 0.6, 6, 0, 0.5, (600, 600, 600, 600), 10): 149,
    (8, 8.4, 2.3, 5.7, 7.35, 0.4, 6, 0, 0.5, (400, 600, 400, 200), 2): 193,
    (7.5, 8, 3.15, 4.35, 6.42, 0.4, 5, -0.2, 1, (600, 200, 600, 200), 5): 141,
    (8, 8, 3, 4.6, 6.8, 0.6, 5.5, 0, 0.5, (400, 600, 400, 400), 10): 156,
    (8.6, 8, 3.7, 5.7, 6.9, 0.5, 5.5, 0.1, 0.5, (400, 200, 600, 600), 5): 288,
    (8.6, 8, 3.7, 5.3, 6.65, 0.5, 5.5, -0.2, 1, (200, 400, 200, 400), 10): 85,
    (8.6, 8.4, 2.9, 6, 6.85, 0.4, 5, 0.1, 0.5, (600, 200, 200, 200), 5): 317,
    (7.5, 8.4, 3.15, 5.45, 7.1, 0.5, 5.5, 0.1, 1, (600, 600, 600, 600), 2): 213,
}
FONDS = {7.02: 479, 7.05: 445, 7.08: 408, 7.12: 369, 7.2: 315, 7.3: 217}                 # l'état de GRUE-12 (8 × 8 m, encoche de 2 à 6 m, axe de BX1 à y = 7,00), le fond déplacé


def _entaillee(L, l, x1, x2, y, h, a, ey, bande, maille=0.2):
    el = carree(L, h, bande, a=a, ey=ey)
    el["dalle"].update(Ly=l, forme="contour", sommets=[[0.0, 0.0], [L, 0.0], [L, l], [x2, l], [x2, y], [x1, y], [x1, l], [0.0, l]])
    el["options"]["maille"] = maille
    return el


def encoches():
    """Une encoche à quelques centimètres de l'axe des appuis. Quatre causes, dont une dangereuse : quand le fond maillé tombe sur l'axe de la bande,
    m_sn se lisait NUL (la lecture ne passait jamais l'axe) et V à d perdait la moitié ; au coin rentrant, une plaque mince fait un creux et une
    pointe qui montent quand la maille s'affine, alors que V (en kN) y passe sans saut ; l'effort qui court au bord était multiplié par la largeur de
    béton ÷ la largeur maillée, dont il ne dépend pas.

    À la main, le fond à 0,05 m de l'axe, bande de 0,50 m : 0,30 m de béton ; la plaque épaisse donne 445 kN/m au coin, donc 133,5 kN ; les bords
    du calcul sont à 0,05 m près (maille de 0,20 m) : le même effort à quelques pour cent, jamais la moitié."""
    v = {f: v_metre(moteur(_entaillee(8.0, 8.0, 2.0, 6.0, f, 0.5, 6.0, 0.0, 0.5), (560, 704, 704, 560))[2]["bandes"][0]) for f in FONDS}
    e = {f: v[f] / FONDS[f] - 1 for f in FONDS}
    chk(f"l'état de GRUE-12, le fond de l'encoche de 7,02 à 7,30 m : V à d de BX1 = {' ; '.join(f'{x:.0f}' for x in v.values())} kN/m (plaque épaisse "
        f"{' ; '.join(str(x) for x in FONDS.values())}), à 12 % près (il en manquait 55, 50 et 45 % à 7,02 ; 7,05 et 7,08 m)", max(abs(x) for x in e.values()) < 0.12, e)
    e, fin = {}, {}
    for (L, l, x1, x2, y, h, a, ey, bande, R, k), ve in ENTAILLES.items():
        e[L, l, x1, x2, y] = v_metre(moteur(_entaillee(L, l, x1, x2, y, h, a, ey, bande), R, k=k)[2]["bandes"][0]) / ve - 1
        if (x1, y) in ((2.35, 7.2), (3.0, 6.8)):         # (les deux pires faux pics, et la maille moitié)
            fin[x1, y] = v_metre(moteur(_entaillee(L, l, x1, x2, y, h, a, ey, bande, 0.1), R, k=k)[2]["bandes"][0]) / ve - 1
    chk(f"{len(ENTAILLES)} dalles entaillées, le fond de 0,05 à 0,40 m de l'axe : V à d de la plaque épaisse entre {100 * min(e.values()):+.0f} et {100 * max(e.values()):+.0f} % "
        "(était − 50 à + 116 %)", -0.15 < min(e.values()) and max(e.values()) < 0.20, {k_: round(x, 2) for k_, x in e.items() if not -0.15 < x < 0.20})
    chk(f"… et le pic ne monte plus quand la maille s'affine : à la maille de 0,10 m, {' et '.join(f'{100 * x:+.0f} %' for x in fin.values())} (était + 176 et + 125 %)",
        len(fin) == 2 and max(abs(x) for x in fin.values()) < 0.12, fin)
    ev = etat((600, 600, 600, 600), [(["limite"], "4"), (["dalle", "Lx"], "7,5"), (["dalle", "Ly"], "8"), (["dalle", "h"], "0,6"), (["grue", "a"], "6"), (["grue", "b"], "6")])
    M._f(ev)["dalle"].update(forme="contour", sommets=_entaillee(7.5, 8.0, 2.35, 4.75, 7.2, 0.6, 6.0, 0.0, 0.5)["dalle"]["sommets"])
    s, _, _, ef, fer = lu(M.normaliser(ev))
    x, al = fer["tranchant"]["BX1"]["taux"], [t for t, _ in fer["alertes"]]
    chk(f"dalle 7,5 × 8 × 0,60 en U, fond à 0,20 m de l'axe : effort tranchant de BX1 à {100 * x:.0f} % (était 137 %, « épaissir la dalle » : un faux pic au coin ; plaque "
        "épaisse 64 %)", abs(x / 0.64 - 1) < 0.15 and not any("τ > τ_adm" in t for t in al), (x, al))


def moments_du_tableau():
    """Devant une encoche, le plus grand M d'une bande et le plus grand M par mètre de béton ne sont pas au même endroit : le tableau de la note écrivait
    l'un à côté de l'autre, et leur rapport n'était la largeur de rien : − 59,7 kN·m (sur 0,50 m : 119 par mètre) à côté de − 152 kN·m/m (− 45,5 sur 0,30 m)."""
    el = _entaillee(8.0, 7.5, 3.4, 4.6, 6.65, 0.5, 5.5, 0.1, 0.5)
    _, _, ef = moteur(el, (600, 200, 600, 200))
    b = ef["bandes"][0]
    larg = [b[c][b[i]] / b[m] for c, i, m in (("Mmax", "i_m_plus", "m_plus"), ("Mmin", "i_m_moins", "m_moins"))]
    chk(f"BX1 au ras d'une encoche : M ÷ m du tableau = {larg[0]:.2f} et {larg[1]:.2f} m, la largeur de béton là où ils sont lus (0,50 et 0,30 m)",
        abs(larg[0] - 0.5) < 1e-9 and abs(larg[1] - 0.3) < 1e-9 and all(abs(b["beton"][b[i]] - x) < 1e-9 for i, x in (("i_m_plus", 0.5), ("i_m_moins", 0.3))), larg)
    dit = f"{C.fr(b['Mmin'][b['i_m_moins']], 1)}"
    chk("… et le dessin de M(s) écrit le même couple que le tableau", dit.replace("-", "−") in re.sub(r"<[^>]+>", " ", DE.moments(b, None, None)).replace("-", "−"), dit)


def v_scia_ancien():
    """V à d SCIA tapé dans une note d'AVANT la correction du nu (GRUE-11) : lu depuis la pointe de la platine à 45°, trop loin. Il remplaçait celui du
    module, corrigé : la note rouverte disait « Conforme » 92 % sans un mot."""
    e = etat((665, 836, 836, 665), [(["limite"], "3"), (["grue", "rect", "angle"], "45")])
    for c, v in (("bx_m", "60,2"), ("bx_v", "97,2"), ("mx", "-227,8")):
        assert not M.modifier(e, ["scia", c], v)
    neuf = lu(e)[0]
    lui = M._f(e)["scia"].pop("nu")                      # la note d'avant ne dit pas d'où V a été lu
    e = M.normaliser(e)
    s, el, calc, ef, fer = lu(e)
    al = M.scia(el, calc)["alertes"]
    chk(f"V SCIA 97,2 kN d'une note d'avant : pas utilisé, « Non conforme » {s['taux']} % (était « Conforme » 92 %) ; l'écran dit de le relire", s["statut"] == "Non conforme" and s["taux"] == 104
        and all(not t["scia"] for t in fer["tranchant"].values()) and any("à relire" in a or "le relire" in a for a in al) and "le relire à la place" in txt(s["donnees"] + s["html"] + s["volets"]), (s["taux"], al))
    M.modifier(e, ["scia", "bx_v"], "110,2")
    s, el, calc, _, fer = lu(e)
    chk("… retapé à la bonne place, il sert de nouveau, sans alerte ; les autres valeurs SCIA n'ont pas bougé", all(t["scia"] for t in fer["tranchant"].values()) and M.scia(el, calc)["alertes"] == []
        and el["scia"]["bx_m"] == 60.2 and lui == {"bx_v": 0.5} and M.normaliser(copy.deepcopy(e)) == e, (el["scia"], M.scia(el, calc)["alertes"]))
    e = etat((665, 836, 836, 665), [(["limite"], "3")])
    M.modifier(e, ["scia", "bx_v"], "108")
    M._f(e)["scia"].pop("nu", None)
    chk("… et une platine parallèle aux bandes, dont la place n'a pas changé, garde le V SCIA de sa note d'avant", all(t["scia"] for t in lu(M.normaliser(e))[4]["tranchant"].values()) and neuf["statut"] == "Conforme",
        neuf["statut"])


# une page de sol telle que la version du 23/12/2026 l'a donnée au Générateur SAF : CPT02 n'a rien sous l'assise ; et la même, deux sondages calculés
def page_ancienne(sans=True):
    ligne2 = ["CPT02", "k non calculable", "—"] if sans else ["CPT02", "w = 24,2 mm", "6,49 MN/m³"]
    return {"k": [6.49, 6.49], "niveau": "i", "statut": "Consultation", "mode": "cpt", "messages": [], "phrase": "Semelle 8,00 × 8,00 m · q = 250 kPa", "reserves": [],
            "blocs": [{"titre": "À encoder dans SCIA", "sous": "Centre · enveloppe", "lignes": [["CPT01", "w = 24,2 mm", "6,49 MN/m³"], ligne2]},
                      {"titre": "Zonage de la dalle", "sous": "", "lignes": [["Centre", "0 à 6 489 kN/m³" if sans else "6 489 kN/m³", "0,00–6,49 MN/m³" if sans else "6,49 MN/m³"]]}]}


def sol_ancien():
    """Une note SAF qui a DÉJÀ repris, avant le 24/12/2026, un ensemble où un sondage n'a pas de k : sa page n'a pas de réserve, mais sa ligne le dit."""
    dit = {}
    for sans in (True, False):
        e = etat((350, 440, 440, 350), [(["limite"], "3"), (["sol", "k", "0", "k"], "6,49")])
        el = M._f(e)
        el["sol"]["reprise"] = {"nom": "sol", "page": page_ancienne(sans)}
        s = lu(M.normaliser(e))[0]
        dit[sans] = (s["statut"], SS.reserves_sol(M._f(M.normaliser(e))))
    chk("la vieille page reprise : « À vérifier », « k non calculable pour CPT02 » (était « Conforme ») ; deux sondages calculés : « Conforme », rien à dire",
        dit == {True: ("À vérifier", ["k non calculable pour CPT02"]), False: ("Conforme", [])}, dit)


SECTIONS = {"GRUE-11": grue_11, "GRUE-16": grue_16, "GRUE-12": grue_12, "GRUE-07": grue_07, "GRUE-18": grue_18, "GRUE-05": grue_05, "GRUE-01": grue_01, "GRUE-06": grue_06, "GRUE-03": grue_03, "GRUE-08": grue_08, "GRUE-13": grue_13, "GRUE-14": grue_14, "CROI-13": croi_13,
            "BIAIS": biais, "ENCOCHES": encoches, "TABLEAU": moments_du_tableau, "V-SCIA": v_scia_ancien, "SOL-ANCIEN": sol_ancien}


# ------------------------------------------------------------------ mutations : la correction retirée, sa section rougit
MUTATIONS = [
    ("GRUE-11", "saf/fondation_grue/efforts.py", '    return [G.nu_charge(p, modele.get("beta", 0.0)) for p in modele["plaques"]]', '    return modele["plaques"]',
     "V lu depuis la pointe d'une platine à 45°"),
    ("GRUE-16", "saf/fondation_grue/efforts.py", 'Vi * g["echelle"] - (1.0 - g["f1"]) * bord[0] + (1.0 - g["f2"]) * bord[1]', 'Vi * g["echelle"]',
     "l'effort concentré au bord libre oublié"),
    ("GRUE-16", "saf/fondation_grue/efforts.py", "    return np.minimum(1.0, (1.0 - np.exp(-RACINE_10 * np.maximum(x, 0.0) / h)) / (1.0 - math.exp(-RACINE_10)))",
     "    return np.where(x > 0, 1.0, 0.0)", "la couche de bord d'une plaque épaisse oubliée"),
    ("GRUE-12", "saf/fondation_grue/armatures.py", '        largeur = bd["b_V_d"] if bd["b_V_d"] is not None else float(bd["beton"][bd["porte"]].min())', '        largeur = bd["largeur"]',
     "V divisé par la largeur entière d'une bande qui déborde"),
    ("GRUE-12", "saf/fondation_grue/efforts.py", '    return np.where(rb["porte"], rb[cle] / np.maximum(rb["beton"], 1e-9), 0.0)', '    return rb[cle] / rb["largeur"]',
     "M divisé par la largeur entière d'une bande qui déborde"),
    ("GRUE-12", "saf/fondation_grue/armatures.py", '                r = bande_dans_dalle(r, par_nom[r["bande"]], contour)\n', '                r = dict(r, largeur=ef["largeur"])\n',
     "les renforts posés hors du béton"),
    ("GRUE-07", "saf/fondation_grue/efforts.py", "            part = np.clip((PRES_OBLIQUE[1] - loin / a) / (PRES_OBLIQUE[1] - PRES_OBLIQUE[0]), 0.0, 1.0)", "            part = np.zeros(len(s))",
     "V tiré des dérivées troisièmes sur un bord oblique"),
    ("GRUE-07", "saf/fondation_grue/efforts.py", "                    bouts[i] = max(0.0, min(BOUT * a, nu))", "                    bouts[i] = 0.0", "V lu au bout d'une bande, sur un bord oblique"),
    ("GRUE-18", "saf/fondation_grue/efforts.py", '    if lecture["zone"] is None:\n        return mx, my\n', "    return mx, my\n", "le moment au coin d'un plot lu au nœud, sans moyenne"),
    ("GRUE-18", "saf/fondation_grue/efforts.py", "    minces = d.De <= d.D * (1 + 1e-9) if coules else np.ones(len(d.De), bool)", "    minces = np.ones(len(d.De), bool)",
     "la moyenne au nœud mélange la dalle et le plot"),
    ("GRUE-18", "saf/fondation_grue/efforts.py", "        cy[jc, np.abs(X - X[ic]) <= MOYENNE + 1e-9] = True\n        cx[np.abs(Y - Y[jc]) <= MOYENNE + 1e-9, ic] = True\n", "        pass\n",
     "la fenêtre de 0,50 m passe le coin"),
    ("GRUE-05", "api_web/saf.py", '        out = dict(out, niveau="r", phrase=graves[0])', "        pass", "une faute de pose grave oubliée au résumé"),
    ("GRUE-05", "api_web/saf.py", '        out = dict(out, niveau="v", phrase=alertes[0])', "        pass", "un appui trop près du bord oublié au résumé"),
    ("GRUE-05", "api_web/saf.py", '    niv = C.pire_niveau(s["niveau"] for s in synth)', '    niv = C.niveau(max(s["taux"] or 0.0 for s in synth))',
     "le résumé de la note relu sur le seul taux"),
    ("GRUE-05", "api_web/saf.py", 'taux=max(fer["taux_defaut"], s["taux"])', 'taux=max(1.01, s["taux"])', "un taux de 101 % inventé pour des armatures qui ne passent pas"),
    ("GRUE-01", "api_web/saf.py", '    if s["niveau"] != "x" and SS.jeux_a_finir(el):', "    if False:", "un jeu à moitié saisi oublié au résumé"),
    ("GRUE-01", "api_web/saf.py", "    if SS.jeux_a_finir(el):\n        bloque.append(SS.jeux_a_finir(el))\n    elif not", "    if not", "l'export part sans le jeu à moitié saisi"),
    ("GRUE-01", "saf/fondation_grue/projet.py", "        if 0 < len(manque) < 4:", "        if 0 < len(manque):", "un jeu entièrement vide compté comme incomplet"),
    ("GRUE-06", "api_web/saf_saisie.py", "        if abs(a - c) > ECART_SEMELLE * c + 1e-9 or abs(b - d) > ECART_SEMELLE * d + 1e-9:", "        if False:", "la semelle de la note de sol jamais comparée à la dalle"),
    ("GRUE-06", "api_web/saf_saisie.py", "        a, b = sorted(float(x) for x in semelle)", "        a, b = (float(x) for x in semelle)", "le petit côté de la semelle comparé au grand de la dalle"),
    ("GRUE-06", "api_web/saf_saisie.py", '    return out + ([f"k lu {ou} de la semelle, pas au centre"] if ou else [])', "    return out", "un k lu à l'angle repris sans un mot"),
    ("GRUE-03", "api_web/saf_saisie.py", '    if not out and page.get("niveau") in ("c", "x"):', "    if False:", "une note de sol « À compléter » reprise sans réserve"),
    ("GRUE-08", "saf/fondation_grue/verification.py", '    if any(rapport_c2) and any(r["decolle"] for r in resultats):', "    if False:", "σ sans C2 jamais calculé"),
    ("GRUE-08", "saf/fondation_grue/verification.py", '                z = calculer(modele, r["k"])', '                z = calculer(modele, r["k"], 0.1 * r["k"], 0.1 * r["k"])', "« σ sans C2 » calculé avec C2"),
    ("GRUE-08", "api_web/saf_resultat.py", '        z = retenus[V.premier_max([r["sans_c2"]["sigma_max"] for r in retenus])]',
     '        z = max((r for r in retenus if r["decolle"]), key=lambda r: r["sans_c2"]["sigma_max"])', "σ sans C2 lu sur les seuls k qui se soulèvent"),
    ("GRUE-08", "api_web/saf.py", '    if s["sans_c2"] and s["sans_c2"]["depasse"] and out["niveau"] in ("p", "f"):', "    if False:", "σ sans C2 au-dessus de la limite, oublié au résumé"),
    ("GRUE-08", "api_web/saf_resultat.py", '    if sans and sans["depasse"] and cls in ("ok", "warn"):', "    if False:", "σ sans C2 au-dessus de la limite, la carte SOL « Conforme »"),
    ("GRUE-08", "api_web/saf_resultat.py", 's["sans_c2"] and r["k"] in lus and r["sans_c2"]', 's["sans_c2"] and r["sans_c2"]', "un k décoché garde sa ligne « sans C2 »"),
    ("GRUE-13", "saf/fondation_grue/geometrie.py", "            if pieds:\n", "            if len(pieds) == 2:\n", "une bande coupée par l'encoche sort du calcul sans un mot"),
    ("GRUE-13", "saf/fondation_grue/geometrie.py", "        if axe and out and t1 - out[-1][1] < 1e-8:", "        if False:", "une bande coupée par la pointe d'une entaille qui touche son axe"),
    ("GRUE-13", "saf/fondation_grue/armatures.py", '    absentes = [f"la bande {nom} sous P{k + 1}" for nom, k in G.pieds_sans_bande(ef["bandes"])]', "    absentes = []", "une bande absente, passée sous silence"),
    ("GRUE-13", "api_web/saf_armatures.py", "        g = groupe_bandes(fer, ef, sens)\n        if g is None:\n            continue\n", "        g = groupe_bandes(fer, ef, sens)\n", "une direction sans bande : l'écran plante"),
    ("GRUE-14", "api_web/saf_resultat.py", '                "la stabilité sous charges majorées (un pied qui s\'arrache)", "la torsion",\n', '                "la torsion",\n', "la stabilité sous charges majorées oubliée"),
    ("CROI-13", "api_web/note_saf.py", '    items, verdicts = [("pr", f"{SA.lits(el, res)}.")], []', "    items, verdicts = [], []", "la note sans l'enrobage saisi"),
    ("BIAIS", "saf/fondation_grue/efforts.py", '    biais = np.abs(pente) > 1e-9\n', '    biais = np.zeros(len(pente), bool)\n', "le moment de torsion pris dans le repère de la bande"),
    ("BIAIS", "saf/fondation_grue/efforts.py", 'np.where(dans, (t - A) / np.hypot(1.0, PA), 0.0), np.where(dans, (B - t) / np.hypot(1.0, PB), 0.0)', 'np.where(dans, t - A, 0.0) * 9.0, np.where(dans, B - t, 0.0) * 9.0',
     "la distance au bord comptée neuf fois trop loin"),
    ("ENCOCHES", "saf/fondation_grue/efforts.py", "np.maximum(signe * bord + b / 2, 0.0)[:, None])", "np.maximum(signe * bord, 0.0)[:, None])", "la torsion lue nulle quand le fond maillé tombe sur l'axe"),
    ("ENCOCHES", "saf/fondation_grue/efforts.py", "    out = Vi.copy()\n    for i, (sc, w, sens) in enumerate(coins):", "    out = Vi.copy()\n    for i, (sc, w, sens) in enumerate([]):", "le faux pic au coin rentrant"),
    ("ENCOCHES", "saf/fondation_grue/efforts.py", "        vc = pres + (pres - loin if abs(pres) > abs(loin) and pres * loin > 0 else 0.0) if sens else np.interp(sc, [a0, a1], [v0, v1])",
     "        vc = np.interp(sc, [a0, a1], [v0, v1])", "V au coin lu sur la droite, pas sur la section réduite"),
    ("ENCOCHES", "saf/fondation_grue/efforts.py", 'Vi * g["echelle"] - (1.0 - g["f1"]) * bord[0] + (1.0 - g["f2"]) * bord[1]', '(Vi - (1.0 - g["f1"]) * bord[0] + (1.0 - g["f2"]) * bord[1]) * g["echelle"]',
     "l'effort qui court au bord multiplié par la largeur"),
    ("GRUE-13", "api_web/dessin_saf.py", "        hors = max([0.0] + [", "        hors = 0.0 * max([0.0] + [", "le nom d'une bande peint sous l'appui posé au bord"),
    ("TABLEAU", "saf/fondation_grue/efforts.py", 'rb["i_m_moins"], rb["m_moins"] = (im,', 'rb["i_m_moins"], rb["m_moins"] = (int(np.argmin(rb["Mmin"])),', "M et m du tableau lus à deux endroits"),
    ("V-SCIA", "saf/fondation_grue/scia.py", '    return [c for c in lus if nu and (el["scia"].get("nu") or {}).get(c) != nu]', "    return []", "un V à d SCIA lu depuis la pointe, gardé sans un mot"),
    ("SOL-ANCIEN", "api_web/saf_saisie.py", '    if not out and "B" not in page:\n        sans = ', '    if False:\n        sans = ', "une vieille page de sol sans k pour un sondage, « Conforme »"),
]


def muter(ident, fichier, ancien, nouveau, dossier):
    """La section ``ident`` rejouée sur l'arbre miroir ``dossier`` où ``ancien`` est remplacé : (texte trouvé, code de sortie)."""
    cible = os.path.join(dossier, fichier)
    src = open(cible, encoding="utf-8").read()
    if src.count(ancien) != 1:
        return False, None
    open(cible, "w", encoding="utf-8").write(src.replace(ancien, nouveau))
    p = subprocess.run([sys.executable, os.path.abspath(__file__), ident, "--racine", dossier], capture_output=True, text=True, cwd=RACINE,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    open(cible, "w", encoding="utf-8").write(src)
    return True, p.returncode


def mutations():
    """Chaque correction retirée, l'une après l'autre, dans une copie du dépôt."""
    with tempfile.TemporaryDirectory() as tmp:
        for x in sorted(os.listdir(RACINE)):
            if x in ("saf", "api_web"):
                shutil.copytree(os.path.join(RACINE, x), os.path.join(tmp, x), ignore=shutil.ignore_patterns("__pycache__"))
            elif not x.startswith("."):
                os.symlink(os.path.join(RACINE, x), os.path.join(tmp, x))
        for ident, fichier, ancien, nouveau, nom in MUTATIONS:
            if section(ident) if FILTRE else True:
                trouve, code = muter(ident, fichier, ancien, nouveau, tmp)
                chk(f"{ident} · mutation « {nom} » ({fichier}) : sa section rougit", trouve and code == 1, "texte absent ou répété" if not trouve else f"code {code}")


def main():
    if "--mutations" in ARGS:
        mutations()
    else:
        for ident, f in SECTIONS.items():
            if section(ident):
                f()
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom[:200], "|", str(info)[:400])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
