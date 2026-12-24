# -*- coding: utf-8 -*-
"""La FLEXION DÉVIÉE d'une cornière libre latéralement (rdm/flexion_deviee.py, docs/site/BIBLIOTHEQUE_AUTRES.md § 13).

    /usr/bin/python3.12 tests/test_rdm_flexion_deviee.py

Ce que la suite prouve, par une intégration PAR FIBRES écrite ici (la section découpée en bandes horizontales de ses cotes,
l'équilibre N = 0, M_y = M, M_z = 0 résolu sur ces bandes : ni Green, ni inertie principale, ni la formule du moteur) :
  1. le calcul à la main de L 100×100×10, deux appuis, L = 3 m, q = 3 kN/m, charge dans le plan z : M = 3 × 3²/8 = 3,375 kN·m ;
     I_y = I_z = 176,67 cm⁴, I_yz = −103,67 cm⁴ → I = 176,67 − 103,67²/176,67 = 115,84 cm⁴ → f = 5 × 3 × 3000⁴/(384 × 210000 ×
     115,84·10⁴) = 13,0 mm, et de côté 13,0 × 103,67/176,67 = 7,63 mm ; au point y = −2,12 cm, z = 7,10 cm (l'arrondi du bout de
     l'aile verticale), W = (176,67² − 103,67²)/(176,67 × 7,10 − 103,67 × 2,12) = 19,80 cm³ → σ = 3375/19,80 = 170,5 MPa.
     L'écran disait 8,53 mm et 137,1 MPa : I_y et W_el,y, vrais seulement pour une cornière tenue de côté sur toute sa longueur ;
  2. les 233 cornières du catalogue, les deux axes : inertie, flèche de côté et contrainte à 0,5 % des fibres ;
  3. une cornière libre n'est jamais plus raide ni plus résistante que tenue ; la somme M_u/W_u + M_v/W_v n'est pas la
     contrainte ; un profilé dont I_yz est nul n'est pas dévié ;
  4. des mutations, qui rougissent.
"""
import math
import os
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from acier.profiles import catalogue as KA  # noqa: E402
from rdm import flexion_deviee as FD  # noqa: E402

OK, KO = [], []
E = 210000.0


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


# ================================================================================================ les fibres, écrites ici
def largeur(d, z):
    """La largeur (de y = 0 à y) de la cornière h × b × t à la hauteur z (mm, depuis le talon) : l'aile b en bas, l'aile h à
    gauche, le congé r1 au creux, l'arrondi r2 au bout de chaque aile."""
    h, b, t, r1, r2 = (float(d.get(k, 0.0)) for k in ("h", "b", "t", "r1", "r2"))
    if z <= t:
        s = z - (t - r2)
        return b - r2 + math.sqrt(max(0.0, r2 * r2 - s * s)) if s > 0.0 else b
    if z < t + r1:
        return t + r1 - math.sqrt(max(0.0, r1 * r1 - (z - t - r1) ** 2))
    s = z - (h - r2)
    return max(0.0, t - r2 + math.sqrt(max(0.0, r2 * r2 - s * s))) if s > 0.0 else t


def fibres(d, axe, n=1600):
    """(inertie dans le plan de la charge (cm⁴), courbure de côté / courbure, module W (cm³)) : la section en ``n`` bandes, le
    plan de déformation e0 + k·z + c·y qui donne N = 0, M = 1 autour de ``axe``, 0 autour de l'autre, puis la plus forte
    contrainte aux bords des bandes. (Flexion autour de z : la même chose, y et z échangés.)"""
    h, t, r1, r2 = float(d["h"]), float(d["t"]), float(d.get("r1", 0.0)), float(d.get("r2", 0.0))
    coupes = sorted({0.0, max(0.0, t - r2), t, t + r1, h - r2, h})
    zs = [u + (v - u) * k / (n // 5) for u, v in zip(coupes, coupes[1:]) for k in range(n // 5)] + [h]
    A = Sy = Sz = Syy = Szz = Syz = 0.0
    for u, v in zip(zs, zs[1:]):                                            # une bande : dz à mi-hauteur, sa largeur exacte en y
        dz, z = v - u, (u + v) / 2.0
        y = largeur(d, z)
        A, Sy, Sz = A + y * dz, Sy + y * y / 2.0 * dz, Sz + y * z * dz
        Syy, Szz, Syz = Syy + y ** 3 / 3.0 * dz, Szz + y * (z * z + dz * dz / 12.0) * dz, Syz + y * y / 2.0 * z * dz
    if axe == "z":
        Sy, Sz, Syy, Szz = Sz, Sy, Szz, Syy
    # l'équilibre : [A Sz Sy ; Sz Szz Syz ; Sy Syz Syy]·(e0, k, c) = (0, 1, 0) — moments pris au talon, M sans effort normal
    L = [[A, Sz, Sy, 0.0], [Sz, Szz, Syz, 1.0], [Sy, Syz, Syy, 0.0]]
    for i in range(3):
        p = max(range(i, 3), key=lambda q: abs(L[q][i]))
        L[i], L[p] = L[p], L[i]
        for q in range(3):
            if q != i:
                f = L[q][i] / L[i][i]
                L[q] = [x - f * w for x, w in zip(L[q], L[i])]
    e0, k, c = (L[i][3] / L[i][i] for i in range(3))
    pts = [(yy, z) for z in zs for yy in (0.0, largeur(d, z))]
    s = max(abs(e0 + k * (z if axe == "y" else yy) + c * (yy if axe == "y" else z)) for yy, z in pts)
    return 1.0 / k / 1e4, abs(c / k), 1.0 / s / 1e3


def fleche(I, q, L, n=2000):
    """La flèche (mm) d'une poutre sur deux appuis sous q (kN/m), L en m, I en cm⁴ : la courbure M/(E·I) intégrée deux fois."""
    dx = L * 1000.0 / n
    k = [q * (i * dx) * (L * 1000.0 - i * dx) / 2.0 / (E * I * 1e4) for i in range(n + 1)]
    th, w = [0.0], [0.0]
    for i in range(n):
        th.append(th[-1] + (k[i] + k[i + 1]) / 2.0 * dx)
    for i in range(n):
        w.append(w[-1] + (th[i] + th[i + 1]) / 2.0 * dx)
    return max(abs(w[-1] * i / n - w[i]) for i in range(n + 1))


# ================================================================================================ 1 · à la main
print("=== 1 · L 100×100×10, deux appuis, L = 3 m, q = 3 kN/m")
PR = KA.par_nom()
p = PR["L 100x100x10"]
d = FD.libre(p, "y")
I_f, c_f, W_f = fibres(p["dims"], "y")
f = fleche(d["I"], 3.0, 3.0)
chk("à la main : I = 115,84 cm⁴, W = 19,80 cm³ au point y = −2,12 cm, z = 7,10 cm ; f = 13,0 mm, de côté 7,63 mm, σ = 170,5 MPa",
    abs(d["I"] - 115.84) < 0.01 and abs(d["W"] - 19.80) < 0.01 and abs(d["y"] + 2.12) < 0.01 and abs(d["z"] - 7.10) < 0.01
    and abs(f - 13.0) < 0.05 and abs(f * d["lateral"] - 7.63) < 0.02 and abs(3375.0 / d["W"] - 170.5) < 0.1, (d, f))
chk(f"les fibres disent la même chose : I = {I_f:.2f} cm⁴, courbure de côté × {c_f:.4f}, W = {W_f:.2f} cm³ → f = {fleche(I_f, 3.0, 3.0):.2f} mm, "
    f"σ = {3375.0 / W_f:.1f} MPa".replace(".", ","),
    abs(I_f / d["I"] - 1) < 1e-3 and abs(c_f / d["lateral"] - 1) < 1e-3 and abs(W_f / d["W"] - 1) < 1e-3, (I_f, c_f, W_f, d))

# ================================================================================================ 2 · toutes les cornières
print("\n=== 2 · Les 233 cornières, les deux axes, contre les fibres")
CORNIERES = [q for q in KA.profils() if FD.est_deviee(q)]
chk("sont déviées les 233 cornières du catalogue (familles L et LI) et elles seules : I_yz n'est nul que pour les autres",
    len(CORNIERES) == 233 and {q["famille"] for q in CORNIERES} == {"L", "LI"} == {q["famille"] for q in KA.profils() if q["famille"] in ("L", "LI")}
    and sum(1 for q in KA.profils() if q["famille"] in ("L", "LI")) == 233, (len(CORNIERES), {q["famille"] for q in CORNIERES}))


def fautes(libre):
    """Les cornières dont l'inertie, la flèche de côté ou le module s'écartent de plus de 0,5 % des fibres."""
    faux = []
    for q in CORNIERES:
        for axe in ("y", "z"):
            v, (I_, c_, W_) = libre(q, axe), FIB[q["nom"], axe]
            e = {"I": v["I"] / I_ - 1.0, "lateral": v["lateral"] / c_ - 1.0, "W": v["W"] / W_ - 1.0}
            faux += [(q["nom"], axe, k, round(100 * x, 2)) for k, x in e.items() if abs(x) > 5e-3]
    return faux


FIB = {(q["nom"], axe): fibres(q["dims"], axe, 400) for q in CORNIERES for axe in ("y", "z")}
faux = fautes(FD.libre)
chk("466 calculs : inertie dans le plan de la charge, flèche de côté et module à 0,5 % des fibres", not faux, faux[:4])

# ================================================================================================ 3 · relations
print("\n=== 3 · Relations")
rI = [FD.libre(q, a)["I"] / q["I" + a] for q in CORNIERES for a in "yz"]
rW = [FD.libre(q, a)["W"] / q["Wel_" + a] for q in CORNIERES for a in "yz"]
chk(f"libre, une cornière est toujours plus souple (flèche × {1 / max(rI):.2f} à {1 / min(rI):.2f}) et plus chargée (contrainte × {1 / max(rW):.2f} à "
    f"{1 / min(rW):.2f}) que tenue latéralement".replace(".", ","), max(rI) < 0.75 and max(rW) < 0.90 and min(rI) > 0.6 and min(rW) > 0.7, (min(rI), max(rI), min(rW), max(rW)))
egales = [q for q in CORNIERES if q["dims"]["h"] == q["dims"]["b"]]
chk(f"{len(egales)} cornières à ailes égales : les deux axes donnent le même calcul",
    all(abs(FD.libre(q, "y")[k] / FD.libre(q, "z")[k] - 1.0) < 1e-4 for q in egales for k in ("I", "W", "lateral")))
ipe = FD.libre(dict(PR["IPE 300"]), "y")
chk("un IPE 300 (I_yz = 0) passé par le même calcul redonne I_y, W_el,y et aucune flèche de côté ; il n'est pas dit dévié",
    abs(ipe["I"] / PR["IPE 300"]["Iy"] - 1) < 1e-9 and abs(ipe["W"] / PR["IPE 300"]["Wel_y"] - 1) < 1e-4 and ipe["lateral"] < 1e-12 and not FD.est_deviee(PR["IPE 300"]), ipe)


def par_somme(q, axe):
    """M_u/W_u + M_v/W_v : la somme des contraintes des deux flexions principales, chacune à SA fibre extrême."""
    al = math.radians(q["alpha_deg"])
    mu, mv = (math.cos(al), math.sin(al)) if axe == "y" else (math.sin(al), math.cos(al))
    return dict(FD.libre(q, axe), W=1.0 / (abs(mu) / q["Wel_u"] + abs(mv) / q["Wel_v"]))


ec = sorted(FD.libre(q, a)["W"] / par_somme(q, a)["W"] for q in CORNIERES for a in "yz")
chk(f"la somme M_u/W_u + M_v/W_v dépasse la contrainte de {100 * (ec[0] - 1):.0f} à {100 * (ec[-1] - 1):.0f} % : les deux fibres extrêmes ne sont pas au "
    "même point", ec[0] > 1.005 and 1.6 < ec[-1] < 1.7, (ec[0], ec[-1]))

# ================================================================================================ 4 · mutations
print("\n=== 4 · Mutations")
for nom, mute in (("I_y et W_el,y (le calcul d'avant le 24/12/2026)", lambda q, a: {"I": q["I" + a], "W": q["Wel_" + a], "lateral": abs(q["Iyz"]) / q["I" + a]}),
                  ("la somme M_u/W_u + M_v/W_v", par_somme),
                  ("I_yz de signe contraire", lambda q, a: FD.libre(dict(q, Iyz=-q["Iyz"]), a))):
    faux = fautes(mute)
    chk(f"mutation « {nom} » : vue ({len(faux)} écarts, {faux[:1]})", len(faux) > 200, faux[:2])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
