# -*- coding: utf-8 -*-
"""LA SECTION QUELCONQUE ÉPROUVÉE AU HASARD (refonte, partie 3/4) : des documents v2 tirés au hasard (graine fixe), chacun
calculé par le moteur (rdm.section_libre.calculer) et par l'ORACLE PAR TRANCHES de tests/oracle_section.py, qui ne
partage aucune ligne avec lui.

    /usr/bin/python3.12 tests/test_rdm_section_hasard.py [nombre de documents] [graine]

Les tirages cherchent les cas difficiles : positions sur une grille de 5 mm (bords confondus, contacts en T, tangences
d'un rond et d'un bord), formes à arcs (rond, tube, tube rectangulaire à coins ronds, secteur, contour à « bulges »,
profilés à congés, entailles radiales ou à flancs parallèles cotées en arc ou en corde), rotations et miroirs,
répétitions liées (polaire, linéaire, miroir), outils ciblés ou non, coupes. Pour chaque document :
  - le moteur refuse EXACTEMENT les objets que le contrat déclare impossibles (contour qui se recoupe — relu par l'oracle —,
    épaisseur, entaille trop large) ; le reste est calculé sans eux ;
  - une section vide l'est pour les deux ;
  - sinon A, G, Iy, Iz, Iyz, Ip, I1, I2, les huit fibres (leur cote v, chacune dans sa direction, et l'inertie qu'elle
    borde) et Wpl,y, Wpl,z sont ceux de l'oracle à 10⁻⁹ près (relatif ; G et fibres rapportés à la taille du modèle, comme
    la tolérance du moteur). W = I/v s'en déduit : son écart relatif, Δv/v, est imprimé mais n'est pas jugé ici — un
    sommet issu du croisement RASANT d'un arc de très grand rayon (« bulge » 10⁻⁴) n'est connu qu'à la tolérance près, et
    Δv/v grandit quand la fibre est près de G (la recette juge W à 10⁻⁹ sur les cas analytiques).
Un échec imprime le document (JSON) : il se rejoue seul.
"""
import json
import math
import os
import random
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.normpath(os.path.join(ICI, ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)

import oracle_section as OR  # noqa: E402  (l'oracle : aucun import du moteur)
from rdm import section_libre as SL  # noqa: E402

N_DOCUMENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
GRAINE = int(sys.argv[2]) if len(sys.argv) > 2 else 20261204
SEUIL = 1e-9

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:1500]}"))


# ================================================================================================ les tirages
def grille(rng, pas=5.0, lim=100.0):
    """Une coordonnée : sur la grille (bords confondus, contacts) ou quelconque."""
    return rng.choice([round(rng.uniform(-lim, lim) / pas) * pas, rng.uniform(-lim, lim)])


def placer(rng, o):
    if rng.random() < 0.8:
        o["pos"] = [grille(rng), grille(rng)]
    x = rng.random()
    o["rot"] = 0 if x < 0.4 else rng.choice([90, 180, 270, 45, -30, 120]) if x < 0.7 else round(rng.uniform(-180, 180), 3)
    if rng.random() < 0.25:
        o["miroir"] = True
    return o


def forme_pleine(rng):
    k = rng.choice(["plat", "plat", "rond", "tube", "tube", "tube_rect", "secteur", "contour", "contour", "profil"])
    if k == "plat":
        return {"type": "plat", "b": rng.choice([20, 40, 100, 200, rng.uniform(5, 150)]), "h": rng.choice([10, 20, 40, rng.uniform(5, 150)])}
    if k == "rond":
        return {"type": "rond", "d": rng.choice([20, 40, 60, rng.uniform(5, 120)])}
    if k == "tube":
        d = rng.choice([40, 50, 100, 200, rng.uniform(20, 250)])
        return {"type": "tube", "d": d, "t": rng.choice([3, 5, 10, round(rng.uniform(0.5, d / 2 - 0.5), 2)])}
    if k == "tube_rect":
        b, h, t = rng.choice([100, 150, rng.uniform(40, 200)]), rng.choice([60, 100, rng.uniform(40, 200)]), rng.choice([4, 6, 10])
        return {"type": "tube_rect", "b": b, "h": h, "t": t, "r_ext": rng.choice([0, t, 2 * t, rng.uniform(0, min(b, h) / 2 - t)])}
    if k == "secteur":
        re = rng.choice([30, 50, 80, rng.uniform(10, 120)])
        return {"type": "secteur", "centre": [grille(rng, 5, 20), grille(rng, 5, 20)], "r_int": rng.choice([0, 0, re / 2, rng.uniform(0, re * 0.9)]),
                "r_ext": re, "angle": rng.choice([0, 90, 180, 270, rng.uniform(-180, 180)]), "ouverture": rng.choice([60, 90, 180, 270, 360, rng.uniform(10, 350)])}
    if k == "contour":
        n = rng.randint(3, 7)
        angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
        r0 = rng.uniform(20, 100)
        pts = [[round(r0 * rng.uniform(0.5, 1.0) * math.cos(a), 3), round(r0 * rng.uniform(0.5, 1.0) * math.sin(a), 3)] for a in angles]
        bulges = [rng.choice([0, 0, rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.4), rng.choice([1e-4, -3e-3])]) for _ in range(n)]
        if rng.random() < 0.3:                                    # le même contour parcouru dans le sens horaire
            pts, bulges = pts[::-1], [-b for b in bulges[::-1]]
        return {"type": "contour", "sommets": pts, "bulges": bulges}
    return {"type": "profil", "nom": rng.choice(["HEA 200", "IPE 300", "HEB 300", "CHS 508x10"])}


def forme_outil(rng):
    k = rng.choice(["rect", "rond", "rond", "secteur", "contour", "tube"])
    if k == "rect":
        return {"type": "rect", "b": rng.choice([10, 22, 40, rng.uniform(2, 120)]), "h": rng.choice([10, 20, 40, rng.uniform(2, 120)])}
    if k == "rond":
        return {"type": "rond", "d": rng.choice([10, 20, 22, 30, rng.uniform(2, 80)])}
    if k == "tube":
        d = rng.choice([40, 60, rng.uniform(20, 120)])
        return {"type": "tube", "d": d, "t": round(rng.uniform(1, d / 2 - 1), 2)}
    if k == "contour":
        return forme_pleine(rng) if rng.random() < 0.5 else {"type": "contour", "sommets": [[0, 0], [40, 0], [0, 30]], "bulges": [0, rng.uniform(-0.5, 0.5), 0]}
    return {"type": "secteur", "centre": [0, 0], "r_int": rng.choice([0, 10]), "r_ext": rng.uniform(15, 60), "angle": rng.uniform(-180, 180),
            "ouverture": rng.uniform(20, 340)}


def repetition(rng):
    x = rng.random()
    if x < 0.6:
        return None
    if x < 0.75:
        return {"type": "polaire", "n": rng.randint(2, 4), "centre": [grille(rng, 5, 50), grille(rng, 5, 50)], "pas": rng.choice([90, 120, 180, rng.uniform(10, 170)])}
    if x < 0.9:
        return {"type": "lineaire", "n": rng.randint(2, 3), "pas": [grille(rng, 10, 80), grille(rng, 10, 80)]}
    return {"type": "miroir", "axe": {"point": [grille(rng, 5, 40), grille(rng, 5, 40)], "angle": rng.choice([0, 90, 45, rng.uniform(0, 180)])}}


def document(rng):
    objets, pleins, tubes = [], [], []
    for i in range(1, rng.randint(1, 5) + 1):
        x = rng.random()
        if not pleins or x < 0.45:
            f = forme_pleine(rng)
            o = placer(rng, {"id": i, "role": "plein", "forme": f})
            pleins.append(i)
            if f["type"] == "tube" or f.get("nom") == "CHS 508x10":
                tubes.append((i, f))
        elif x < 0.85:
            if tubes and rng.random() < 0.35:
                h, fh = rng.choice(tubes)
                R = (fh.get("d") or 508) / 2
                o = {"id": i, "role": "trou", "forme": {"type": "entaille", "hote": h, "angle": rng.choice([90, 0, rng.uniform(-180, 180)]),
                                                         "largeur": rng.uniform(2, R * 0.8), "mesure": rng.choice(["arc", "corde"]),
                                                         "rayon": rng.choice(["ext", "moy", "int", R * rng.uniform(0.7, 1.2)]),
                                                         "flancs": rng.choice(["radiaux", "paralleles"])}}
            else:
                o = placer(rng, {"id": i, "role": "trou", "forme": forme_outil(rng)})
        else:
            o = {"id": i, "role": "coupe", "forme": {"type": "demi_plan", "point": [grille(rng, 5, 60), grille(rng, 5, 60)],
                                                     "angle": rng.choice([0, 90, 45, rng.uniform(-180, 180)]), "enleve": rng.choice(["gauche", "droite"])}}
        if o["role"] != "plein" and rng.random() < 0.3:
            o["cibles"] = rng.sample(pleins, rng.randint(0, len(pleins)))
        rep = repetition(rng)
        if rep:
            o["repeter"] = rep
        objets.append(o)
    return {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": objets}


# ================================================================================================ ce que le contrat refuse
def refus_attendus(d):
    """Les objets que le CONTRAT déclare impossibles (l'oracle les relit à sa façon) : contour qui se recoupe, épaisseur
    impossible, entaille plus large que le tube ou sa fente que le diamètre intérieur, hôte lui-même impossible."""
    par_id = {o["id"]: o for o in d["objets"]}
    out = set()
    for o in d["objets"]:
        f = o["forme"]
        try:
            if f["type"] == "contour":
                if not OR.contour_simple(f)[0]:
                    out.add(o["id"])
            elif f["type"] == "entaille":
                R, r = OR._hote(par_id[f["hote"]]["forme"])
                OR._entaille(f, R, r)
            elif f["type"] == "tube_rect" and 2 * f["t"] >= min(f["b"], f["h"]):
                out.add(o["id"])
            elif f["type"] != "demi_plan":
                OR.forme_locale(f)
        except OR.FormeImpossible:
            out.add(o["id"])
    return out


# ================================================================================================ la campagne
print(f"=== {N_DOCUMENTS} documents tirés au hasard (graine {GRAINE}), moteur contre oracle par tranches")
rng = random.Random(GRAINE)
stats = {"calculés": 0, "vides": 0, "avec refus": 0}
pire, pire_w = (0.0, None, None), 0.0
t0 = time.perf_counter()
for k in range(N_DOCUMENTS):
    d = document(rng)
    try:
        r = SL.calculer(d)
    except Exception as ex:                                       # noqa: BLE001
        chk(f"document {k} : le moteur calcule sans exception", False, f"{type(ex).__name__}: {ex} — {json.dumps(d)}")
        continue
    refus = {s["objet"] for s in r["signalements"] if s["code"] == "forme_invalide"}
    attendus = refus_attendus(d)
    if refus != attendus:
        chk(f"document {k} : le moteur refuse les objets que le contrat déclare impossibles", False,
            f"moteur {sorted(refus)}, oracle {sorted(attendus)} : {[s['message'] for s in r['signalements'] if s['code'] == 'forme_invalide']} — {json.dumps(d)}")
        continue
    if refus:
        stats["avec refus"] += 1
    dr = dict(d, objets=[o for o in d["objets"] if o["id"] not in refus])
    o = OR.Oracle(dr)
    if not r["ok"]:
        if not (o["vide"] and any(s["code"] == "section_vide" for s in r["signalements"])):
            chk(f"document {k} : section vide pour les deux", False, f"oracle A = {o['A']} ; {r['signalements']} — {json.dumps(d)}")
        stats["vides"] += 1
        continue
    if o["vide"]:
        chk(f"document {k} : section vide pour les deux", False, f"moteur A = {r['A']} — {json.dumps(d)}")
        continue
    tout = OR.comparer(r, o)
    pire_w = max(pire_w, max(v for c, v in tout.items() if c.startswith("W ")))
    e = {c: v for c, v in tout.items() if not c.startswith("W ")}
    m = max(e, key=e.get)
    if e[m] > pire[0]:
        pire = (e[m], k, m)
    if e[m] > SEUIL:
        chk(f"document {k} : moteur = oracle à {SEUIL:g}", False, f"{m} = {e[m]:.2e} ; {({c: f'{v:.1e}' for c, v in e.items() if v > SEUIL})} — {json.dumps(d)}")
        continue
    stats["calculés"] += 1
duree = time.perf_counter() - t0
chk(f"{N_DOCUMENTS} documents : {stats['calculés']} calculés et conformes à l'oracle, {stats['vides']} vides pour les deux, {stats['avec refus']} avec des "
    f"objets refusés comme le contrat le veut ; pire écart {pire[0]:.1e} (document {pire[1]}, {pire[2]}) ; W = I/v à {pire_w:.1e} près ; {duree:.0f} s",
    not KO and stats["calculés"] >= N_DOCUMENTS * 0.8)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
