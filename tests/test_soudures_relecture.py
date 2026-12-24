# -*- coding: utf-8 -*-
"""La RELECTURE ADVERSE du moteur des soudures (RS4, part 5/5, 04/12/2026) : un SECOND oracle, écrit ici, indépendant du
moteur ET de celui de la recette (tests/test_soudures_recette.py, qui intègre en formes fermées).

L'ORACLE ne lit ni n'importe ``acier/soudures`` : lignes de gorge a·ds ; A, G, I_x, I_y, I_xy par QUADRATURE de
Gauss-Legendre (20 points par panneau, un panneau par 3° d'arc) ; M_G = M_R + (R − G) × F ; q = a·[F/A + (b·X + c·Y)·e_z
+ (M_z,G/J)·e_z × (X ; Y)] avec I_y·b + I_xy·c = −M_y,G et I_xy·b + I_x·c = M_x,G (groupe en ligne : le moment porté par
la ligne refusé) ; la gorge d'un cordon d'angle (fig. 4.5) : u_A = côté·(T_y ; −T_x ; 0) hors de la pièce, u_B = e_z,
σ⊥ = q·(u_B − u_A)/(a√2), τ⊥ = q·(u_A + u_B)/(a√2), τ∥ = q·T/a ; §4.5.3.2 (plafond SIGNÉ), §4.5.3.3, règle du bureau ;
le maximum le long de chaque ligne par un échantillonnage dense puis une recherche TERNAIRE (le moteur : formes
trigonométriques et section d'or). La géométrie des gabarits (C3, C5, C6) est écrite ici, d'après leur description.

1. arc OUVERT à cheval sur 0° sous V_x + M_z (cinq saisies équivalentes : 320 → 50, horaire, longueur, −40 → 50, 410) ;
2. groupe ASYMÉTRIQUE à gorges inégales (8, 5, 6, 4 ; trois segments et un arc) en flexion biaxiale, six efforts, R hors
   du plan ; l'ordre de saisie, le sens de parcours et le torseur saisi en G n'agissent pas ;
3. DOUBLONS : segment parcouru à l'envers (même face), même tracé côtés opposés (question), arcs horaires à travers 0°
   (portion r·60°, fusion r·105° = l'oracle), cercle + arc posé dessus, tronçons superposés, recouvrement dans une passe ;
4. COMPRESSION signée : directionnelle 77,78 % (traction 108,03 %), simplifiée 134,72 % dans les deux sens, l'option
   |σ⊥| ; le plafond qui gouverne du côté TENDU d'une flexion (25,84 %), le côté comprimé avec l'option (31,59 %) ;
5. C6 INCLINÉ sous charges du chantier (CHS 168,3 × 8 incliné de 25° autour de X ; poses paroi, sous-face, trois bases
   quelconques ; assemblage et charges tournés ensemble ; repère du profilé ; torseur en G ; trois tronçons) ;
6. RHS 200 × 100 × 8 à COINS ARRONDIS (r_o = 1,5·t, EN 10210) en torsion : |q|max = a·T·(|C| + r_o)/J, puis six efforts ;
   un SHS formé à froid (r_o = 2,5·t, EN 10219) ;
7. DEUX PLATS symétriques : un plat sous la moitié = l'oracle ; refus du partage (non déclaré, N, z_R, M_y) ; par plat ;
8. le SEUIL de 100 % : 99,96 / 100,04 / 100,004 / 99,996 / 94,96 % — le résultat, l'écran et le PDF ;
9. les gabarits C3 (console) et C5 (IPE 240 sur platine) ;
10. 40 tirages au hasard (segments, arcs, cercles, côtés, sens, gorges, six efforts) et leurs invariances (rotation +
    translation, miroir avec les moments en pseudo-vecteurs, ordre et sens de saisie) ;
11. les DÉFAUTS trouvés par cette relecture, chacun avec son ancien et son nouveau résultat :
    D1 le premier tronçon d'une passe FERMÉE centré au point du contour le plus proche de (0 ; y_max), pas en haut : le
       résultat dépendait de la POSITION du dessin (carré translaté : 17,66 % au lieu de 22,02 %, côté non sûr) ;
    D2 une passe étiquetée ne se suivait que dans l'ORDRE de la liste : le C du bureau d'un trait saisi haut, bas,
       verticale devenait deux passes en silence (L_eff 460 mm, 21,69 % au lieu de 480 mm, 20,51 %) ;
    D3 ``elements[].l_eff`` d'une pénétration partielle ou pleine additionnait les trois lignes de Simpson (600 mm pour
       une soudure de 200) ;
    D4 les retours d'angle d'un ARC ignorés (38 mm, a 4 : l_eff 30 au lieu de 38 — côté sûr, mais la donnée était perdue) ;
    D5 la formule η de la note PDF écrite à une décimale : CHS à 99,96 % « conforme » et à 100,04 % « non conforme »,
       « η = |f|/F_w,Rd = … = 100,0 % » dans les deux cas (la carte, le ◉ et l'écran disaient 99,96 et 100,04) ;
    D6 les tronçons d'une passe donnés au PREMIER élément : ``elements[]`` (ce que l'écran lit au clic sur un bord) mettait
       les quatre tronçons d'un carré sur son premier côté, rien sur les trois autres ;
    D7 la même cause dans les doublons : deux éléments d'une passe soudée par tronçons n'étaient jamais comparés — une passe
       qui revient sur ses pas de l'autre côté (160 mm superposés) passait « à vérifier » sans la question « deux faces ? ».
    D8 un cordon libre plus long que 150·a : le moteur se taisait sur le §4.11 (la réduction βLw d'un assemblage par
       recouvrement, que le dessin ne dit pas) — deux cordons de 1 200 mm, a 5, V_x 300 kN : 12,13 % « conforme », 13,78 %
       en recouvrement (βLw,1 = 0,88 ; 0,4 pour 3 m, le taux × 2,5). Maintenant « à vérifier », la question posée ; le
       recouvrement déclaré applique βLw, déclaré absent (False) la question tombe ; un contour fermé n'en est pas un.

Tolérances : propriétés et moments 10⁻⁹ (relatif à J, au rayon de giration, à ‖M_G‖) ; taux 10⁻⁷ (les maximums d'arc) ;
bilans normalisés 10⁻⁹. Le tableau « cas / grandeur / attendu / obtenu / écart / statut » est imprimé à la fin.

Lancement : python3 tests/test_soudures_relecture.py
"""
import copy
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.profiles import catalogue as CAT  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from api_web import soudures as S  # noqa: E402

OK, KO, TABLE = [], [], []
S2, S3 = math.sqrt(2.0), math.sqrt(3.0)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def ecrire(cas, grandeur, attendu, obtenu, tol=None, absolu=None):
    """Une ligne du tableau : un nombre (écart relatif ≤ tol, ou absolu ≤ absolu) ou une égalité."""
    if isinstance(attendu, (int, float)) and isinstance(obtenu, (int, float)) and not isinstance(attendu, bool):
        e = abs(obtenu - attendu) if absolu is not None else abs(obtenu - attendu) / max(abs(attendu), 1e-300)
        ok = e <= (absolu if absolu is not None else tol)
        TABLE.append((cas, grandeur, f"{attendu:.10g}", f"{obtenu:.10g}", f"{e:.1e}", "OK" if ok else "ÉCART"))
    else:
        ok = attendu == obtenu
        TABLE.append((cas, grandeur, str(attendu)[:60], str(obtenu)[:60], "—", "OK" if ok else "ÉCART"))
    chk(f"{cas} · {grandeur}", ok, f"attendu {attendu!r}, obtenu {obtenu!r}")
    return ok


# ====================================================================== l'oracle (bibliothèque standard, sans le moteur)
def _gauss(n):
    xs, ws = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dx = p1 / (n * (x * p1 - p0) / (x * x - 1.0))
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        xs.append(x)
        ws.append(2.0 / ((1.0 - x * x) * dp * dp))
    return list(zip(xs, ws))


GAUSS = _gauss(20)


class Refus(Exception):
    pass


class Ligne:
    """Une ligne EFFICACE de gorge a : un segment p1 → p2, ou un arc (centre c, rayon r, angles t1 → t2 signés) ; côté +1 :
    la pièce rapportée à GAUCHE du parcours."""

    def __init__(self, nom, a, cote, p1=None, p2=None, c=None, r=None, t1=None, t2=None):
        self.nom, self.a, self.cote = nom, float(a), int(cote)
        self.p1, self.p2, self.c, self.r, self.t1, self.t2 = p1, p2, c, r, t1, t2
        self.arc = c is not None

    def longueur(self):
        return abs(self.t2 - self.t1) * self.r if self.arc else math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])

    def P(self, u):
        if self.arc:
            t = self.t1 + u * (self.t2 - self.t1)
            return (self.c[0] + self.r * math.cos(t), self.c[1] + self.r * math.sin(t))
        return (self.p1[0] + u * (self.p2[0] - self.p1[0]), self.p1[1] + u * (self.p2[1] - self.p1[1]))

    def T(self, u):
        if self.arc:
            t, s = self.t1 + u * (self.t2 - self.t1), (1.0 if self.t2 >= self.t1 else -1.0)
            return (-s * math.sin(t), s * math.cos(t))
        L = self.longueur()
        return ((self.p2[0] - self.p1[0]) / L, (self.p2[1] - self.p1[1]) / L)

    def integrer(self, f):
        n = max(4, int(math.ceil(abs(self.t2 - self.t1) / math.radians(3.0)))) if self.arc else 1
        L, tot = self.longueur(), None
        for k in range(n):
            for x, w in GAUSS:
                v = f((k + 0.5 + 0.5 * x) / n)
                tot = [w * 0.5 * L / n * vi for vi in v] if tot is None else [t + w * 0.5 * L / n * vi for t, vi in zip(tot, v)]
        return tot


def seg(nom, p1, p2, a, cote, bouts=(True, True)):
    """Un segment DÉPOSÉ p1 → p2 : sa ligne efficace, raccourcie de a aux bouts demandés (§4.5.1)."""
    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    ex, ey = (p2[0] - p1[0]) / L, (p2[1] - p1[1]) / L
    d0, d1 = (a if bouts[0] else 0.0), (a if bouts[1] else 0.0)
    return Ligne(nom, a, cote, p1=(p1[0] + d0 * ex, p1[1] + d0 * ey), p2=(p2[0] - d1 * ex, p2[1] - d1 * ey))


def arc(nom, c, r, deb, bal, a, cote, bouts=(True, True)):
    """Un arc DÉPOSÉ de deb sur bal degrés (signé) : sa ligne efficace, raccourcie de a (en longueur) aux bouts demandés."""
    t0, dt = math.radians(deb), math.radians(bal)
    s = 1.0 if dt >= 0 else -1.0
    d0, d1 = (a / r if bouts[0] else 0.0), (a / r if bouts[1] else 0.0)
    return Ligne(nom, a, cote, c=c, r=r, t1=t0 + s * d0, t2=t0 + dt - s * d1)


def croix(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


FU, BW, GM2, K_B, G_B = 360.0, 0.8, 1.25, 100.0, 9.81


def oracle(lignes, F, M_R, R=(0.0, 0.0, 0.0), en_G=False, plafond_abs=False):
    """Le résultat de l'oracle : A, G, I, M_G, le maximum de chaque lecture, les bilans ∫q ds et ∫(P − G) × q ds."""
    A = sum(l.a * l.longueur() for l in lignes)
    Sx = sum(l.a * l.integrer(lambda u, l=l: l.P(u))[0] for l in lignes)
    Sy = sum(l.a * l.integrer(lambda u, l=l: l.P(u))[1] for l in lignes)
    gx, gy = Sx / A, Sy / A
    Ix = Iy = Ixy = 0.0
    for l in lignes:
        def f(u, l=l):
            X, Y = l.P(u)[0] - gx, l.P(u)[1] - gy
            return (Y * Y, X * X, X * Y)
        i = l.integrer(f)
        Ix, Iy, Ixy = Ix + l.a * i[0], Iy + l.a * i[1], Ixy + l.a * i[2]
    J = Ix + Iy
    Rm = (gx, gy, 0.0) if en_G else R
    d = (Rm[0] - gx, Rm[1] - gy, Rm[2])
    t = croix(d, F)
    MG = (M_R[0] + t[0], M_R[1] + t[1], M_R[2] + t[2])
    det = Ix * Iy - Ixy * Ixy
    if det > 1e-9 * (Ix + Iy) ** 2:
        b, c = (-MG[1] * Ix - MG[0] * Ixy) / det, (Iy * MG[0] + Ixy * MG[1]) / det
    else:
        lam = 0.5 * (Ix + Iy) + math.hypot(0.5 * (Iy - Ix), Ixy)
        dx, dy = (Ixy, lam - Iy) if abs(Ixy) > 1e-12 * lam else ((1.0, 0.0) if Iy >= Ix else (0.0, 1.0))
        n = math.hypot(dx, dy)
        dx, dy = dx / n, dy / n
        echelle = 1e-9 * max(1.0, math.sqrt(sum(x * x for x in M_R)) + math.sqrt(sum(x * x for x in F)) * (math.sqrt(sum(x * x for x in d)) + math.sqrt(J / A)))
        if abs(MG[0] * dx + MG[1] * dy) > echelle:
            raise Refus("moment autour de l'axe des cordons")
        k = (-MG[1] * dx + MG[0] * dy) / lam
        b, c = k * dx, k * dy
    m = MG[2] / J if J > 1e-9 else 0.0
    lim_c, lim_p, fvw, adm = FU / (BW * GM2), 0.9 * FU / GM2, FU / (S3 * BW * GM2), K_B * G_B / 10.0

    def q(l, u):
        X, Y = l.P(u)[0] - gx, l.P(u)[1] - gy
        return (l.a * (F[0] / A - m * Y), l.a * (F[1] / A + m * X), l.a * (F[2] / A + b * X + c * Y))

    def lectures(l, u):
        qq = q(l, u)
        tx, ty = l.T(u)
        uA = (l.cote * ty, -l.cote * tx, 0.0)
        sig = (qq[2] - qq[0] * uA[0] - qq[1] * uA[1]) / (S2 * l.a)
        tpe = (qq[2] + qq[0] * uA[0] + qq[1] * uA[1]) / (S2 * l.a)
        tpa = (qq[0] * tx + qq[1] * ty) / l.a
        nq = math.sqrt(qq[0] ** 2 + qq[1] ** 2 + qq[2] ** 2)
        cap = abs(sig) if plafond_abs else max(sig, 0.0)
        return {"directionnelle": max(math.sqrt(sig * sig + 3.0 * (tpe * tpe + tpa * tpa)) / lim_c, cap / lim_p),
                "simplifiee": nq / (fvw * l.a), "bureau": nq / (adm * l.a), "sigma_perp": sig}

    def maximum(g, l):
        n = 6000 if l.arc else 400
        us = [i / n for i in range(n + 1)]
        vs = [g(u) for u in us]
        loc = sorted((i for i in range(n + 1) if (i == 0 or vs[i] >= vs[i - 1]) and (i == n or vs[i] >= vs[i + 1])), key=lambda i: -vs[i])
        best = vs[loc[0]]
        for i in loc[:4]:
            lo, hi = us[max(0, i - 1)], us[min(n, i + 1)]
            for _ in range(200):
                m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
                lo, hi = (m1, hi) if g(m1) < g(m2) else (lo, m2)
            best = max(best, g(0.5 * (lo + hi)))
        return best
    out = {"A": A, "xG": gx, "yG": gy, "Ix": Ix, "Iy": Iy, "Ixy": Ixy, "J": J, "M_G": MG}
    for cle in ("directionnelle", "simplifiee", "bureau"):
        out[cle] = max(maximum(lambda u, l=l: lectures(l, u)[cle], l) for l in lignes)
    Ft, Mt = [0.0] * 3, [0.0] * 3
    for l in lignes:
        v = l.integrer(lambda u, l=l: list(q(l, u)) + list(croix((l.P(u)[0] - gx, l.P(u)[1] - gy, 0.0), q(l, u))))
        Ft, Mt = [Ft[i] + v[i] for i in range(3)], [Mt[i] + v[3 + i] for i in range(3)]
    out["F_integre"], out["M_integre"] = Ft, Mt
    return out


# ====================================================================== le moteur
Z8 = {"N": 0.0, "Vx": 0.0, "Vy": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
Z6 = {"N": 0.0, "Vz": 0.0, "Vy": 0.0, "My": 0.0, "Mz": 0.0, "T": 0.0}


def S_(nom, p1, p2, a, cote, **v2):
    return dict({"type": "segment", "nom": nom, "x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]), "y2": float(p2[1]),
                 "a": float(a), "cote": int(cote)}, **v2)


def A_(nom, c, r, ang1, a, cote, **v2):
    return dict({"type": "arc", "nom": nom, "xc": float(c[0]), "yc": float(c[1]), "r": float(r), "ang1": float(ang1), "a": float(a),
                 "cote": int(cote)}, **v2)


def cas8(els, eff, ec="directionnelle", plafond=None, mode=None, **params):
    c = ET.nouveau_cas("C8")
    c["params"]["elements"] = copy.deepcopy(els)
    c["params"].update(dict({"xR": 0.0, "yR": 0.0, "zR": 0.0}, **params))
    c["efforts"] = dict(Z8, **eff)
    c["methode"]["ec"] = ec
    if plafond is not None:
        c["methode"]["plafond_compression"] = plafond
    if mode:
        c["methode"]["mode"] = mode
    return c


def cas_cfg(cfg, params, eff, ec="directionnelle"):
    c = ET.nouveau_cas(cfg)
    c["params"].update(params)
    c["efforts"] = dict({k: 0.0 for k in c["efforts"]}, **eff)
    c["methode"]["ec"] = ec
    return c


def kN(e):
    return ((1e3 * e.get("Vx", 0.0), 1e3 * e.get("Vy", 0.0), 1e3 * e.get("N", 0.0)),
            (1e6 * e.get("Mx", 0.0), 1e6 * e.get("My", 0.0), 1e6 * e.get("Mz", 0.0)))


def balayage(el):
    """Le balayage (degrés, signé) d'un arc saisi : longueur développée, balayage, ou ang1 → ang2 trigonométrique."""
    if el.get("longueur"):
        return math.degrees(el["longueur"] / el["r"])
    if el.get("balayage"):
        return el["balayage"]
    d = el["ang2"] - el["ang1"]
    if d >= 360.0 - 1e-9:
        return 360.0
    d %= 360.0
    return 360.0 if d <= 1e-9 or d >= 360.0 - 1e-9 else d


def lignes_de(els):
    """Les lignes de l'oracle d'éléments C8 sans passe : chacun raccourci de a à ses bouts (sauf retours, cercle fermé)."""
    out = []
    for el in els:
        if el.get("actif", True) is False:
            continue
        red = (False, False) if el.get("retours") else (True, True)
        if el["type"] == "segment":
            out.append(seg(el["nom"], (el["x1"], el["y1"]), (el["x2"], el["y2"]), el["a"], el["cote"], red))
        else:
            b = max(-360.0, min(360.0, balayage(el)))
            out.append(arc(el["nom"], (el["xc"], el["yc"]), el["r"], el["ang1"], b, el["a"], el["cote"], (False, False) if abs(b) >= 360.0 - 1e-9 else red))
    return out


def comparer(nom, res, o, tol=1e-7):
    if res["statut"] in ("impossible", "a_corriger"):
        return ecrire(nom, "statut (calcul attendu)", "calculé", res["statut"] + " : " + " | ".join(res["messages"][-1:]))
    pr = res["proprietes"]
    rho = math.sqrt(o["J"] / o["A"])
    ok = ecrire(nom, "A (mm²)", o["A"], pr["A_w"], tol=1e-9)
    ok &= ecrire(nom, "G (écart / rayon de giration)", 0.0, math.hypot(pr["xG"] - o["xG"], pr["yG"] - o["yG"]) / rho, absolu=1e-9)
    ok &= ecrire(nom, "I_x, I_y, I_xy (écart / J)", 0.0, max(abs(pr[k] - o[k]) for k in ("Ix", "Iy", "Ixy")) / o["J"], absolu=1e-9)
    eM = max(1.0, math.sqrt(sum(x * x for x in o["M_G"])))
    ok &= ecrire(nom, "M_G (écart / ‖M_G‖)", 0.0, max(abs(a - b) for a, b in zip(res["torseur"]["M_G"], o["M_G"])) / eM, absolu=1e-9)
    for k in ("directionnelle", "simplifiee", "bureau"):
        ok &= ecrire(nom, f"η {k}", o[k], res["comparaison"][k], tol=tol)
    b = res["bilans"]
    ok &= ecrire(nom, "bilans ∫q = F, ∫(P − G) × q = M_G (oracle, normalisés)", 0.0,
                 max(max(abs(b["F_integre"][i] - o["F_integre"][i]) for i in range(3)) / max(1.0, b["echelle_force"]),
                     max(abs(b["M_G_integre"][i] - o["M_integre"][i]) for i in range(3)) / max(1.0, b["echelle_moment"])), absolu=1e-9)
    return ok


def jouer(nom, els, eff, ec="directionnelle", R=(0.0, 0.0, 0.0), **params):
    res = ET.verifier(cas8(els, eff, ec, xR=R[0], yR=R[1], zR=R[2], **params))
    F, M = kN(eff)
    o = oracle(lignes_de(els), F, M, R)
    comparer(nom, res, o)
    return res, o


def resume(r):
    pr = r.get("proprietes") or {}
    return (r["statut"], r["taux_max"], [r["comparaison"].get(k) for k in ("directionnelle", "simplifiee", "bureau")],
            [pr.get(k) for k in ("A_w", "J")])


def memes(nom, r1, r2, tol=1e-9):
    a, b = resume(r1), resume(r2)
    vals = [(a[1], b[1])] + list(zip(a[2], b[2])) + list(zip(a[3], b[3]))
    pire = max((abs(x - y) / max(abs(x), 1e-9) for x, y in vals if x is not None and y is not None), default=0.0)
    ok = a[0] == b[0] and all((x is None) == (y is None) for x, y in vals) and pire <= tol
    return ecrire(nom, "mêmes statut, taux, lectures, A, J", True, ok) or print("      ", a, b)


def inverse(el):
    """Le même élément parcouru à l'envers, la pièce gardée du même côté (côté inversé)."""
    e = dict(el)
    if el["type"] == "segment":
        e.update({"x1": el["x2"], "y1": el["y2"], "x2": el["x1"], "y2": el["y1"], "cote": -el["cote"]})
        return e
    b = balayage(el)
    for k in ("ang2", "longueur"):
        e.pop(k, None)
    e.update({"ang1": el["ang1"] + b, "balayage": -b, "cote": -el["cote"]})
    return e


# ====================================================================== 1. arc ouvert à cheval sur 0°
print("=== 1. Arc ouvert à cheval sur 0°, V_x 25 kN + M_z 2,5 kN·m à R = (150 ; 40) ===")
R1, E1 = (150.0, 40.0, 0.0), {"Vx": 25.0, "Mz": 2.5}
ARC1 = A_("arc", (20.0, -10.0), 80.0, 320.0, 6.0, +1, ang2=50.0)
for ec in ("directionnelle", "simplifiee"):
    r1, o1 = jouer(f"1 arc 320° → 50° ({ec})", [ARC1], E1, ec, R1)
    for quoi, el in (("horaire 50°, −90°, côté −1", A_("arc", (20.0, -10.0), 80.0, 50.0, 6.0, -1, balayage=-90.0)),
                     ("longueur développée 80·π/2", A_("arc", (20.0, -10.0), 80.0, 320.0, 6.0, +1, longueur=40.0 * math.pi)),
                     ("−40° → 50°", A_("arc", (20.0, -10.0), 80.0, -40.0, 6.0, +1, ang2=50.0)),
                     ("320° → 410°", A_("arc", (20.0, -10.0), 80.0, 320.0, 6.0, +1, ang2=410.0))):
        memes(f"1 arc ({ec}) : {quoi}", r1, ET.verifier(cas8([el], E1, ec, xR=R1[0], yR=R1[1])))
jouer("1b arc + segment, N, M_x, M_y, R à z = 30", [ARC1, S_("droit", (-100.0, 60.0), (-100.0, -60.0), 6.0, +1)],
      dict(E1, N=-15.0, Mx=1.2, My=-0.7), "directionnelle", (150.0, 40.0, 30.0))

# ====================================================================== 2. groupe asymétrique biaxial
print("\n=== 2. Groupe asymétrique, gorges 8 / 5 / 6 / 4, six efforts, R = (90 ; 70 ; 55) ===")
G2 = [S_("s1", (0.0, 0.0), (180.0, 30.0), 8.0, +1), S_("s2", (200.0, 60.0), (120.0, 190.0), 5.0, -1),
      S_("s3", (-20.0, 150.0), (-30.0, 20.0), 6.0, +1), A_("a4", (60.0, 100.0), 40.0, 200.0, 4.0, -1, ang2=290.0)]
E2, R2 = {"N": 30.0, "Vx": -12.0, "Vy": 20.0, "Mx": 4.0, "My": -3.0, "Mz": 2.2}, (90.0, 70.0, 55.0)
r2, _ = jouer("2 asymétrique biaxial (directionnelle)", G2, E2, "directionnelle", R2)
jouer("2 asymétrique biaxial (simplifiée)", G2, E2, "simplifiee", R2)
for quoi, els in (("ordre inversé", G2[::-1]), ("ordre 3-1-4-2", [G2[2], G2[0], G2[3], G2[1]]),
                  ("tous parcourus à l'envers", [inverse(e) for e in G2])):
    memes(f"2 asymétrique : {quoi}", r2, ET.verifier(cas8(els, E2, xR=R2[0], yR=R2[1], zR=R2[2])))
MG2 = r2["torseur"]["M_G"]
memes("2 asymétrique : le torseur saisi en G", r2, ET.verifier(cas8(G2, dict(E2, Mx=MG2[0] / 1e6, My=MG2[1] / 1e6, Mz=MG2[2] / 1e6),
                                                                  efforts_en="G")))

# ====================================================================== 3. doublons
print("\n=== 3. Doublons : sens inverse, arcs horaires à travers 0°, faces opposées ===")
BASE = S_("c1", (0.0, -100.0), (0.0, 100.0), 5.0, +1)
r_un = ET.verifier(cas8([BASE], {"Vy": -250.0}))
r = ET.verifier(cas8([BASE, dict(inverse(BASE), nom="c2")], {"Vy": -250.0}))
d = (r.get("doublons") or [{}])[0]
ecrire("3a segment parcouru à l'envers (même face)", "statut, nature, portion (mm), aucun taux",
       ("a_corriger", "doublon", 200.0, None), (r["statut"], d.get("nature"), round(d.get("longueur", 0.0), 9), r["taux_max"]))
ecrire("3a", "« garder un seul » et « fusionner » = un cordon (126,61 %)", (r_un["taux_max"],) * 2,
       ((d.get("garder_un") or {}).get("taux"), (d.get("fusion") or {}).get("taux")))
r = ET.verifier(cas8([BASE, dict(inverse(BASE), cote=1, nom="c2")], {"Vy": -250.0}))
ecrire("3b même tracé, côtés physiques opposés", "nature", "question", ((r.get("doublons") or [{}])[0]).get("nature"))
E3 = {"Vx": 30.0, "Mz": 1.0}
r = ET.verifier(cas8([A_("a1", (0.0, 0.0), 60.0, 330.0, 5.0, +1, ang2=60.0), A_("a2", (0.0, 0.0), 60.0, 30.0, 5.0, -1, balayage=-75.0)], E3))
d = (r.get("doublons") or [{}])[0]
ecrire("3c arc 330° → 60° et copie horaire 30° → −45°", "nature, portion commune r·60° (mm)", ("doublon", round(60.0 * math.radians(60.0), 9)),
       (d.get("nature"), round(d.get("longueur", 0.0), 9)))
fu = d.get("fusion") or {}
if fu.get("possible"):
    el = fu["element"]
    ecrire("3c", "fusion : r·105° déposés (mm)", 60.0 * math.radians(105.0), 60.0 * math.radians(abs(balayage(el))), tol=1e-9)
    ecrire("3c", "fusion : η directionnelle = l'oracle de l'arc 315° → 60°", oracle(lignes_de([el]), *kN(E3))["directionnelle"], fu["taux"], tol=1e-7)
else:
    ecrire("3c", "fusion possible", True, False)
r = ET.verifier(cas8([A_("c", (0.0, 0.0), 60.0, 0.0, 5.0, +1, ang2=360.0), A_("a", (0.0, 0.0), 60.0, 20.0, 5.0, -1, balayage=-40.0)], E3))
d = (r.get("doublons") or [{}])[0]
ecrire("3d cercle + arc horaire posé à travers 0°", "nature, portion r·40° (mm)", ("doublon", round(60.0 * math.radians(40.0), 9)),
       (d.get("nature"), round(d.get("longueur", 0.0), 9)))
t2 = dict(BASE, troncons={"n": 2, "l": 60.0})
d = (ET.verifier(cas8([t2, dict(t2, nom="c2")], {"Vy": -250.0})).get("doublons") or [{}])[0]
ecrire("3e tronçons superposés de deux copies", "nature, portion 2 × 60 (mm)", ("doublon", 120.0), (d.get("nature"), round(d.get("longueur", 0.0), 6)))
r = ET.verifier(cas8([dict(BASE, passe="P"), S_("c2", (0.0, 100.0), (0.0, -20.0), 5.0, -1, passe="P")], {"Vy": -250.0}))
ecrire("3f recouvrement dans une passe", "statut, nature", ("a_corriger", "doublon"), (r["statut"], ((r.get("doublons") or [{}])[0]).get("nature")))
ecrire("3g arcs opposés, arcs joints par un bout", "aucun doublon", ([], []),
       (ET.verifier(cas8([A_("a1", (0, 0), 60.0, 0.0, 5.0, 1, ang2=60.0), A_("a2", (0, 0), 60.0, 180.0, 5.0, 1, ang2=240.0)], E3))["doublons"],
        ET.verifier(cas8([A_("a1", (0, 0), 60.0, 0.0, 5.0, 1, ang2=60.0), A_("a2", (0, 0), 60.0, 60.0, 5.0, 1, ang2=120.0)], E3))["doublons"]))

# ====================================================================== 4. compression signée
print("\n=== 4. Compression signée : directionnelle, simplifiée, bureau, option |σ⊥| ===")
L4 = [S_("g", (-50.0, -100.0), (-50.0, 100.0), 5.0, +1), S_("d", (50.0, -100.0), (50.0, 100.0), 5.0, +1)]
for sens, E4, att in (("compression", {"N": -376.2, "Vx": 376.2}, 0.7778174593), ("traction", {"N": 376.2, "Vx": -376.2}, 1.0803020268)):
    r4, o4 = jouer(f"4 {sens} (directionnelle)", L4, E4)
    ecrire(f"4 {sens}", "η directionnelle (cahier : 77,8 % ; 108,0 %)", att, r4["taux_max"], tol=1e-9)
    ecrire(f"4 {sens}", "σ⊥ signé au point gouvernant (N/mm²)", (-1.0 if sens == "compression" else 1.0) * 198.0 * S2 * 376.2 / 376.2,
           r4["gouvernant"]["sigma_perp"], tol=1e-9)
    jouer(f"4 {sens} (simplifiée)", L4, E4, "simplifiee")
    memes(f"4 {sens} : parcours inversé (même face)", r4, ET.verifier(cas8([inverse(e) for e in L4], E4)))
    ro = ET.verifier(cas8(L4, E4, plafond=True))
    ecrire(f"4 {sens} (option |σ⊥|, convention interne)", "η directionnelle", oracle(lignes_de(L4), *kN(E4), plafond_abs=True)["directionnelle"],
           ro["taux_max"], tol=1e-9)
L4b = [S_("g", (-50.0, -100.0), (-50.0, 100.0), 5.0, -1), S_("d", (50.0, -100.0), (50.0, 100.0), 5.0, +1)]
E4b = {"Vx": -100.0, "My": -5.0, "N": -20.0}
r4b, _ = jouer("4b flexion : le plafond gouverne du côté tendu", L4b, E4b)
ecrire("4b", "critère et cordon gouvernants", ("σ⊥ ≤ 0,9·fu/γM2", "d"), (r4b["gouvernant"]["critere"], r4b["gouvernant"]["cordon"]))
ro = ET.verifier(cas8(L4b, E4b, plafond=True))
ecrire("4b (option |σ⊥|)", "η directionnelle : le côté comprimé gouverne", oracle(lignes_de(L4b), *kN(E4b), plafond_abs=True)["directionnelle"],
       ro["taux_max"], tol=1e-9)
ecrire("4b (option |σ⊥|)", "cordon gouvernant", "g", ro["gouvernant"]["cordon"])
jouer("4c cercle comprimé + flexion + V_x", [A_("pourtour", (0.0, 0.0), 50.0, 0.0, 5.0, +1, ang2=360.0)], {"N": -200.0, "Mx": 3.0, "Vx": 20.0})


# ====================================================================== 5. C6 incliné sous charges globales
print("\n=== 5. C6 : CHS 168,3 × 8 incliné, charges du chantier ===")


def tourner(axe, ang, x):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    if axe == "X":
        return (x[0], c * x[1] - s * x[2], s * x[1] + c * x[2])
    if axe == "Y":
        return (c * x[0] + s * x[2], x[1], -s * x[0] + c * x[2])
    return (c * x[0] - s * x[1], s * x[0] + c * x[1], x[2])


POSES = {"debout": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "paroi": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "sous_face": ((1, 0, 0), (0, -1, 0), (0, 0, -1))}


def efforts_joint(p, e):
    """L'oracle de la pose : (F, M) du joint (N, N·mm)."""
    if p.get("repere", "profil") == "profil":
        return ((1e3 * e.get("Vy", 0), 1e3 * e.get("Vz", 0), 1e3 * e.get("N", 0)), (1e6 * e.get("My", 0), 1e6 * e.get("Mz", 0), 1e6 * e.get("T", 0)))
    base = (tuple(p["base"][k] for k in ("u", "v", "n")) if p.get("pose") == "perso" else POSES[p.get("pose", "debout")])
    if p.get("inclinaison"):
        base = tuple(tourner(p["inclinaison"]["axe"], p["inclinaison"]["angle"], x) for x in base)
    F = tuple(1e3 * e.get(k, 0.0) for k in ("FX", "FY", "FZ"))
    M = tuple(1e6 * e.get(k, 0.0) for k in ("MX", "MY", "MZ"))
    return tuple(sum(a * b for a, b in zip(F, x)) for x in base), tuple(sum(a * b for a, b in zip(M, x)) for x in base)


def jouer6(nom, p, e, lignes, ec="directionnelle"):
    res = ET.verifier(cas_cfg("C6", p, e, ec))
    F, M = efforts_joint(p, e)
    comparer(nom, res, oracle(lignes, F, M, (p.get("xR", 0.0), p.get("yR", 0.0), p.get("zR", 0.0)), en_G=p.get("efforts_en") == "G"))
    return res


CHS168 = [arc("pourtour", (0.0, 0.0), 168.3 / 2, 0.0, 360.0, 5.0, +1, (False, False))]
E5 = {"FX": 4.0, "FY": -6.0, "FZ": 15.0, "MX": 2.0, "MY": -1.5, "MZ": 0.7}
P5 = {"profil": "CHS 168.3x8", "a": 5.0, "repere": "chantier", "pose": "debout", "inclinaison": {"axe": "X", "angle": 25.0},
      "xR": 15.0, "yR": -25.0, "zR": 350.0}
r5 = jouer6("5 incliné de 25° autour de X (directionnelle)", P5, E5, CHS168)
jouer6("5 incliné de 25° autour de X (simplifiée)", P5, E5, CHS168, "simplifiee")
base_z = {k: list(tourner("Z", 30.0, tourner("X", 25.0, x))) for k, x in zip(("u", "v", "n"), POSES["debout"])}
E5z = dict(zip(("FX", "FY", "FZ"), tourner("Z", 30.0, (4.0, -6.0, 15.0))), **dict(zip(("MX", "MY", "MZ"), tourner("Z", 30.0, (2.0, -1.5, 0.7)))))
memes("5 assemblage et charges tournés ensemble (30° autour de Z)", r5,
      ET.verifier(cas_cfg("C6", dict({k: v for k, v in P5.items() if k != "inclinaison"}, pose="perso", base=base_z), E5z)))
for pose in ("paroi", "sous_face"):
    jouer6(f"5b pose « {pose} »", dict({k: v for k, v in P5.items() if k != "inclinaison"}, pose=pose), E5, CHS168)
rnd5 = random.Random(5)
for k in range(3):
    q = [rnd5.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(x * x for x in q))
    w, x, y, z = (t / n for t in q)
    Rm = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
          (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    base = {cle: [Rm[0][j], Rm[1][j], Rm[2][j]] for j, cle in enumerate(("u", "v", "n"))}
    E = {kk: rnd5.uniform(-20, 20) if kk.startswith("F") else rnd5.uniform(-5, 5) for kk in ("FX", "FY", "FZ", "MX", "MY", "MZ")}
    P = {"profil": "CHS 168.3x8", "a": 5.0, "repere": "chantier", "pose": "perso", "base": base,
         "xR": rnd5.uniform(-50, 50), "yR": rnd5.uniform(-50, 50), "zR": rnd5.uniform(0, 800)}
    jouer6(f"5c base quelconque n° {k + 1}", P, E, CHS168)
Ep = {"N": 20.0, "Vz": -8.0, "Vy": 5.0, "My": 1.0, "Mz": -2.0, "T": 1.5}
rp = jouer6("5d repère du profilé, pose paroi", {"profil": "CHS 168.3x8", "a": 5.0, "repere": "profil", "pose": "paroi", "zR": 200.0}, Ep, CHS168)
memes("5d repère du profilé : pose debout = pose paroi", rp, ET.verifier(cas_cfg("C6", {"profil": "CHS 168.3x8", "a": 5.0, "repere": "profil",
                                                                                     "pose": "debout", "zR": 200.0}, Ep)))
jouer6("5e torseur saisi en G", dict(P5, efforts_en="G"), E5, CHS168)
T5 = [arc(f"t{k}", (0.0, 0.0), 168.3 / 2, 90.0 + 120.0 * k - math.degrees(30.0 / (168.3 / 2)), math.degrees(60.0 / (168.3 / 2)), 5.0, +1)
      for k in range(3)]
jouer6("5f trois tronçons de 60 mm, le premier centré en haut", {"profil": "CHS 168.3x8", "a": 5.0, "troncons": {"n": 3, "l": 60.0}},
       {"N": 30.0, "Vz": 10.0, "Vy": -6.0, "My": 1.5, "Mz": -1.0, "T": 0.8}, T5)


# ====================================================================== 6. RHS à coins arrondis en torsion
print("\n=== 6. RHS 200 × 100 × 8 à coins arrondis (r_o = 1,5·t) en torsion ===")


def rhs(b, h, ro, a):
    hx, hy, cx, cy, nr = b / 2, h / 2, b / 2 - ro, h / 2 - ro, (False, False)
    return [seg("bas", (-cx, -hy), (cx, -hy), a, 1, nr), arc("coin bd", (cx, -cy), ro, 270.0, 90.0, a, 1, nr), seg("droite", (hx, -cy), (hx, cy), a, 1, nr),
            arc("coin hd", (cx, cy), ro, 0.0, 90.0, a, 1, nr), seg("haut", (cx, hy), (-cx, hy), a, 1, nr), arc("coin hg", (-cx, cy), ro, 90.0, 90.0, a, 1, nr),
            seg("gauche", (-hx, cy), (-hx, -cy), a, 1, nr), arc("coin bg", (-cx, -cy), ro, 180.0, 90.0, a, 1, nr)]


L6 = rhs(100.0, 200.0, 12.0, 5.0)
r6 = jouer6("6 RHS 200 × 100 × 8, T 12 kN·m (simplifiée)", {"profil": "RHS 200x100x8", "a": 5.0}, {"T": 12.0}, L6, "simplifiee")
jouer6("6 RHS 200 × 100 × 8, T 12 kN·m (directionnelle)", {"profil": "RHS 200x100x8", "a": 5.0}, {"T": 12.0}, L6)
J6 = oracle(L6, (0.0, 0.0, 0.0), (0.0, 0.0, 12e6))["J"]
ecrire("6 RHS en torsion", "|q|max = a·T·(|C| + r_o)/J (N/mm), au coin sur la diagonale", 5.0 * 12e6 * (math.hypot(38.0, 88.0) + 12.0) / J6,
       r6["gouvernant"]["f"], tol=1e-9)
ecrire("6 RHS en torsion", "A_w = a·(2(b − 2r) + 2(h − 2r) + 2πr) (mm²)", 5.0 * (152.0 + 352.0 + 24.0 * math.pi), r6["proprietes"]["A_w"], tol=1e-12)
E6 = {"N": 40.0, "Vz": 30.0, "Vy": -15.0, "My": 6.0, "Mz": -3.0, "T": 5.0}
jouer6("6b RHS, six efforts, R à z = 120", {"profil": "RHS 200x100x8", "a": 5.0, "zR": 120.0, "xR": 10.0}, E6, L6)
froid = CAT.par_nom()["SHS 120x120x8 (froid)"]
jouer6("6c SHS 120 × 120 × 8 formé à froid (r_o = 2,5·t), six efforts", {"profil": "SHS 120x120x8 (froid)", "a": 5.0, "zR": 120.0}, E6,
       rhs(froid["b"], froid["h"], 2.5 * froid["t"], 5.0))

# ====================================================================== 7. deux plats symétriques
print("\n=== 7. Deux plats symétriques ===")
CB = [S_("haut", (260.0, 100.0), (410.0, 100.0), 10.0, -1), S_("verticale", (410.0, -100.0), (410.0, 100.0), 10.0, 1),
      S_("bas", (260.0, -100.0), (410.0, -100.0), 10.0, 1)]
r7 = ET.verifier(cas8(CB, {"Vy": -65.0, "Vx": 12.0, "Mz": 3.0}, "simplifiee", deux_plats={"mode": "symetrie", "symetrie_etablie": True}))
comparer("7 symétrie établie : un plat sous ½ (simplifiée)", r7, oracle(lignes_de(CB), *kN({"Vy": -32.5, "Vx": 6.0, "Mz": 1.5})))
dp = r7.get("deux_plats") or {}
ecrire("7", "charge totale et charge par plat (kN, kN·m)", ({"Vx": 12.0, "Vy": -65.0, "Mz": 3.0}, {"Vx": 6.0, "Vy": -32.5, "Mz": 1.5}),
       ({k: v for k, v in dp["total"]["efforts"].items() if v}, {k: v for k, v in dp["par_plat"][0]["efforts"].items() if v}))
for quoi, eff, extra in (("symétrie non déclarée", {"Vy": -65.0}, {"deux_plats": {"mode": "symetrie"}}),
                         ("N ≠ 0", {"Vy": -65.0, "N": 5.0}, {"deux_plats": {"mode": "symetrie", "symetrie_etablie": True}}),
                         ("V_y posé à z_R = 50 mm", {"Vy": -65.0}, {"deux_plats": {"mode": "symetrie", "symetrie_etablie": True}, "zR": 50.0}),
                         ("M_y saisi", {"Vy": -65.0, "My": 1.0}, {"deux_plats": {"mode": "symetrie", "symetrie_etablie": True}})):
    r = ET.verifier(cas8(CB, eff, "simplifiee", **extra))
    ecrire(f"7b {quoi}", "partage ½ refusé : à corriger, aucun taux", ("a_corriger", None), (r["statut"], r["taux_max"]))
r = ET.verifier(cas8(CB, {}, "simplifiee", deux_plats={"mode": "par_plat", "plats": [{"nom": "avant", "efforts": {"Vy": -40.0}},
                                                                                   {"nom": "arrière", "efforts": {"Vy": -25.0, "Vx": 3.0}}]}))
ecrire("7c efforts de chaque plat", "η du plat le plus chargé = l'oracle", oracle(lignes_de(CB), *kN({"Vy": -40.0}))["simplifiee"], r["taux_max"], tol=1e-9)
ecrire("7c", "plat gouvernant, total = somme", ("avant", {"Vx": 3.0, "Vy": -65.0}),
       (r["deux_plats"]["gouverne"], {k: v for k, v in r["deux_plats"]["total"]["efforts"].items() if v}))

# ====================================================================== 8. le seuil de 100 %
print("\n=== 8. Le seuil de 100 % : deux décimales partout (résultat, écran, PDF) ===")
ETA_T = oracle([arc("p", (0.0, 0.0), 44.45, 0.0, 360.0, 4.0, 1, (False, False))], (0.0, 0.0, 0.0), (0.0, 0.0, 1e6))["simplifiee"]   # par kN·m
for cible, textes, statut in ((0.9996, ("99,96 %",), "conforme"), (1.0004, ("100,04 %",), "non_conforme"),
                              (1.00004, ("> 100,00 %",), "non_conforme"), (0.99996, ("< 100,00 %",), "conforme"),
                              (0.9496, ("94,96 %",), "conforme"), (0.9994, ("99,9 %",), "conforme")):
    c = cas_cfg("C6", {"profil": "CHS 88.9x8", "a": 4.0}, {"T": cible / ETA_T}, "simplifiee")
    r = ET.verifier(c)
    ecrire(f"8 CHS en torsion, η {cible * 100:g} %", "η, texte publié, statut (valeur brute)", (True, textes[0], statut),
           (abs(r["taux_max"] - cible) <= 1e-9, r["taux_texte"], r["statut"]))
    if cible in (0.9996, 1.0004):
        e = ET.nouvel_etat()
        e["cas"], e["actif"] = [copy.deepcopy(c)], 0
        pdf = " ".join(p.get_text() for p in pymupdf.open(stream=NT.generer_note(e, e["cas"][0]), filetype="pdf")).replace("\n", " ")
        es = S.nouvel_etat()
        es["cas"], es["actif"] = [copy.deepcopy(c)], 0
        ecran = " ".join(v for v in S.resultat(S.normaliser(es)).values() if isinstance(v, str))
        ecrits = sorted(set(re.findall(r"(?<![\d,])(99,\d{1,2}|100,\d{1,2})\s?%", pdf + " " + ecran)))
        ecrire(f"8 CHS à {textes[0]}", "les taux près de 100 % écrits par l'écran et le PDF (formule η comprise)", [textes[0].replace(" %", "")], ecrits)

# ====================================================================== 9. gabarits C3 et C5
print("\n=== 9. Gabarits : C3 console, C5 IPE 240 sur platine ===")
t3, h3, a3, e3 = 12.0, 250.0, 6.0, 180.0
L3 = [seg("droit", (t3 / 2, h3 / 2), (t3 / 2, -h3 / 2), a3, -1), seg("gauche", (-t3 / 2, h3 / 2), (-t3 / 2, -h3 / 2), a3, 1)]
for ec in ("directionnelle", "simplifiee"):
    comparer(f"9 C3 console, V 90 kN à e = 180, N 25 kN ({ec})", ET.verifier(cas_cfg("C3", {"h": h3, "t": t3, "e": e3, "a": a3, "poteau": "plat"},
                                                                                     {"V": 90.0, "N": 25.0}, ec)),
             oracle(L3, (0.0, -90e3, 25e3), (0.0, 0.0, 0.0), (0.0, 0.0, e3)))
ipe = CAT.par_nom()["IPE 240"]
H, B, tw, tf, rr = ipe["h"], ipe["b"], ipe["tw"], ipe["tf"], ipe.get("r", ipe.get("r1", 0.0))
x0, dw, nr = tw / 2 + rr, H / 2 - tf - rr, (False, False)
L5 = [seg("sup ext", (-B / 2, H / 2), (B / 2, H / 2), 6.0, -1, nr), seg("inf ext", (-B / 2, -H / 2), (B / 2, -H / 2), 6.0, 1, nr),
      seg("sup int d", (x0, H / 2 - tf), (B / 2, H / 2 - tf), 6.0, 1, nr), seg("sup int g", (-B / 2, H / 2 - tf), (-x0, H / 2 - tf), 6.0, 1, nr),
      seg("inf int d", (x0, -H / 2 + tf), (B / 2, -H / 2 + tf), 6.0, -1, nr), seg("inf int g", (-B / 2, -H / 2 + tf), (-x0, -H / 2 + tf), 6.0, -1, nr),
      seg("âme d", (tw / 2, -dw), (tw / 2, dw), 4.0, 1, nr), seg("âme g", (-tw / 2, -dw), (-tw / 2, dw), 4.0, -1, nr)]
E9 = {"N": 120.0, "Vz": 80.0, "Vy": -15.0, "My": 35.0, "Mz": -4.0, "T": 1.2}
comparer("9 C5 IPE 240 sur platine, six efforts", ET.verifier(cas_cfg("C5", {"profil": "IPE 240", "a_f": 6.0, "a_w": 4.0, "retours": True}, E9)),
         oracle(L5, (-15e3, 80e3, 120e3), (35e6, -4e6, 1.2e6)))

# ====================================================================== 10. au hasard, et les invariances
print("\n=== 10. Tirages au hasard (graine 2026) et invariances ===")
rnd = random.Random(2026)


def tirer():
    els = []
    for i in range(rnd.randint(1, 5)):
        a, cote = rnd.choice((3.0, 4.0, 5.0, 6.0, 8.0)), rnd.choice((1, -1))
        if rnd.random() < 0.55:
            while True:
                p1, p2 = (rnd.uniform(-200, 200), rnd.uniform(-200, 200)), (rnd.uniform(-200, 200), rnd.uniform(-200, 200))
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 90:
                    break
            els.append(S_(f"s{i}", p1, p2, a, cote))
            continue
        r, c, ang1 = rnd.uniform(35, 150), (rnd.uniform(-150, 150), rnd.uniform(-150, 150)), rnd.uniform(0, 360)
        if rnd.random() < 0.1:
            els.append(A_(f"a{i}", c, r, ang1, a, cote, ang2=ang1 + 360.0))
            continue
        while True:
            bal = rnd.choice((1, -1)) * rnd.uniform(30, 340)
            if r * math.radians(abs(bal)) >= 90:
                break
        mode = rnd.random()
        els.append(A_(f"a{i}", c, r, ang1, a, cote, ang2=(ang1 + bal) % 360.0) if bal > 0 and mode < 0.4 else
                   A_(f"a{i}", c, r, ang1, a, cote, balayage=bal) if mode < 0.7 else A_(f"a{i}", c, r, ang1, a, cote, longueur=r * math.radians(bal)))
    eff = {k: (0.0 if rnd.random() < 0.25 else rnd.uniform(-50, 50) if k in ("N", "Vx", "Vy") else rnd.uniform(-8, 8))
           for k in ("N", "Vx", "Vy", "Mx", "My", "Mz")}
    return els, eff, (rnd.uniform(-200, 200), rnd.uniform(-200, 200), rnd.uniform(-100, 300))


def tourner_el(el, phi, dx, dy):
    c, s = math.cos(phi), math.sin(phi)
    e = dict(el)
    if el["type"] == "segment":
        e.update({"x1": c * el["x1"] - s * el["y1"] + dx, "y1": s * el["x1"] + c * el["y1"] + dy,
                  "x2": c * el["x2"] - s * el["y2"] + dx, "y2": s * el["x2"] + c * el["y2"] + dy})
        return e
    e.update({"xc": c * el["xc"] - s * el["yc"] + dx, "yc": s * el["xc"] + c * el["yc"] + dy, "ang1": el["ang1"] + math.degrees(phi)})
    if "ang2" in el:
        e["ang2"] = el["ang2"] + math.degrees(phi)
    return e


def miroir_el(el):
    """x → −x : la pièce change de main (côté inversé) ; un arc : θ → 180° − θ, balayage de signe contraire."""
    e = dict(el)
    if el["type"] == "segment":
        e.update({"x1": -el["x1"], "x2": -el["x2"], "cote": -el["cote"]})
        return e
    b = balayage(el)
    for k in ("ang2", "longueur", "balayage"):
        e.pop(k, None)
    e.update({"xc": -el["xc"], "ang1": 180.0 - el["ang1"], "balayage": -b, "cote": -el["cote"]})
    return e


n_cmp = n_refus = 0
for k in range(40):
    els, eff, R = tirer()
    res = ET.verifier(cas8(els, eff, xR=R[0], yR=R[1], zR=R[2]))
    try:
        o = oracle(lignes_de(els), *kN(eff), R)
    except Refus:
        n_refus += 1
        ecrire(f"10 tirage {k}", "refus de l'oracle (moment sans inertie) → refus du moteur", "impossible", res["statut"])
        continue
    n_cmp += 1
    if not comparer(f"10 tirage {k}", res, o) or res["statut"] in ("impossible", "a_corriger"):
        continue
    phi, dx, dy = rnd.uniform(0, 2 * math.pi), rnd.uniform(-2000, 2000), rnd.uniform(-2000, 2000)
    F, M = kN(eff)
    c_, s_ = math.cos(phi), math.sin(phi)
    Ft, Mt = (c_ * F[0] - s_ * F[1], s_ * F[0] + c_ * F[1], F[2]), (c_ * M[0] - s_ * M[1], s_ * M[0] + c_ * M[1], M[2])
    rt = ET.verifier(cas8([tourner_el(e, phi, dx, dy) for e in els], {"Vx": Ft[0] / 1e3, "Vy": Ft[1] / 1e3, "N": Ft[2] / 1e3, "Mx": Mt[0] / 1e6,
                                                                     "My": Mt[1] / 1e6, "Mz": Mt[2] / 1e6},
                          xR=c_ * R[0] - s_ * R[1] + dx, yR=s_ * R[0] + c_ * R[1] + dy, zR=R[2]))
    memes(f"10 tirage {k} : rotation + translation", res, rt, 1e-8)
    rm = ET.verifier(cas8([miroir_el(e) for e in els], dict(eff, Vx=-eff["Vx"], My=-eff["My"], Mz=-eff["Mz"]), xR=-R[0], yR=R[1], zR=R[2]))
    memes(f"10 tirage {k} : miroir (F polaire, M pseudo-vecteur)", res, rm, 1e-8)
    perm = [inverse(e) if rnd.random() < 0.5 else e for e in rnd.sample(els, len(els))]
    memes(f"10 tirage {k} : ordre et sens de saisie", res, ET.verifier(cas8(perm, eff, xR=R[0], yR=R[1], zR=R[2])))
chk(f"10 · tirages comparés : {n_cmp} (+ {n_refus} refus partagés) sur 40", n_cmp >= 30, (n_cmp, n_refus))

# ====================================================================== 11. les défauts trouvés par cette relecture
print("\n=== 11. Les défauts trouvés (D1 … D8) : ancien et nouveau résultat ===")
# D1 — passe fermée par tronçons : le premier centré EN HAUT (au milieu du côté haut), où que soit le dessin
def carre(dx, dy):
    pts = [(-100.0 + dx, -100.0 + dy), (100.0 + dx, -100.0 + dy), (100.0 + dx, 100.0 + dy), (-100.0 + dx, 100.0 + dy)]
    return [S_(f"c{i}", pts[i], pts[(i + 1) % 4], 5.0, 1, passe="P") for i in range(4)]


# l'oracle : quatre tronçons de 60 mm centrés au milieu de chaque côté (le premier en haut), chacun raccourci de a = 5
D1 = [seg("t1", (30.0, 100.0), (-30.0, 100.0), 5.0, 1), seg("t2", (-100.0, 30.0), (-100.0, -30.0), 5.0, 1),
      seg("t3", (-30.0, -100.0), (30.0, -100.0), 5.0, 1), seg("t4", (100.0, -30.0), (100.0, 30.0), 5.0, 1)]
o_d1 = oracle(D1, *kN({"Vx": 20.0, "Mz": 3.0}), (50.0, 20.0, 0.0))
for dx, dy in ((0.0, 0.0), (137.0, 0.0), (1000.0, -500.0)):
    r = ET.verifier(cas8(carre(dx, dy), {"Vx": 20.0, "Mz": 3.0}, xR=50.0 + dx, yR=20.0 + dy, passes={"P": {"troncons": {"n": 4, "l": 60.0}}}))
    ecrire(f"D1 carré d'une passe fermée, 4 tronçons de 60, translaté de ({dx:g} ; {dy:g})",
           "η directionnelle = l'oracle (avant : 22,02 % à l'origine, 17,66 % translaté)", o_d1["directionnelle"], r["taux_max"], tol=1e-9)
    ecrire(f"D1 translaté de ({dx:g} ; {dy:g})", "J (mm⁴) = l'oracle", o_d1["J"], r["proprietes"]["J"], tol=1e-9)
# D2 — une passe se suit QUEL QUE SOIT l'ordre de la liste (et le sens de chaque élément)
CB1 = [dict(e, passe="P") for e in CB]
o_d2 = oracle([seg("haut", (260.0, 100.0), (410.0, 100.0), 10.0, -1, (True, False)), seg("verticale", (410.0, -100.0), (410.0, 100.0), 10.0, 1, (False, False)),
               seg("bas", (260.0, -100.0), (410.0, -100.0), 10.0, 1, (True, False))], *kN({"Vy": -32.5}))
for ordre in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 0, 1)):
    for envers in (False, True):
        els = [inverse(CB1[i]) if (envers and i != 1) else CB1[i] for i in ordre]
        r = ET.verifier(cas8(els, {"Vy": -32.5}, "simplifiee"))
        ecrire(f"D2 le C du bureau d'un trait, ordre {'-'.join(CB1[i]['nom'] for i in ordre)}{', horizontales à l’envers' if envers else ''}",
               "L_eff, η simplifiée (avant, hors de l'ordre haut-verticale-bas : 460 mm, 21,69 %)", (480.0, True),
               (round(r["proprietes"]["l_total"], 9), abs(r["taux_max"] - o_d2["simplifiee"]) <= 1e-9 * o_d2["simplifiee"]))
r = ET.verifier(cas8([dict(CB1[1], actif=False), CB1[0], CB1[2]], {"Vy": -32.5}, "simplifiee"))
ecrire("D2 la verticale décochée", "la passe coupée en deux morceaux est DITE", True,
       any("2 morceaux non contigus" in m for m in r["messages"]))
# D3 — la longueur efficace d'un élément soudé à pénétration se compte une fois
r = ET.verifier(cas8([S_("p", (0.0, -100.0), (0.0, 100.0), 6.0, 1, soudure="partielle"), S_("q", (80.0, -100.0), (80.0, 100.0), 5.0, -1)], {"Vy": -50.0}))
ecrire("D3 pénétration partielle de 200 mm", "elements[].l_eff (mm) (avant : 600)", 200.0, r["elements"][0]["l_eff"], tol=1e-12)
r = ET.verifier(cas8([S_("p", (0.0, -100.0), (0.0, 100.0), 6.0, 1, soudure="pleine", t=10.0), S_("q", (80.0, -100.0), (80.0, 100.0), 5.0, -1)],
                     {"Vy": -50.0}, tA=10.0, tB=10.0))
ecrire("D3 pleine pénétration de 200 mm", "elements[].l_eff (mm) (avant : 600)", 200.0, r["elements"][0]["l_eff"], tol=1e-12)
# D4 — les retours d'angle d'un arc comptent (l'arc entier), comme pour un cordon droit
for ret, l_att in ((False, 30.0), (True, 38.0)):
    el = A_("arc", (0.0, 0.0), 44.45, 90.0 - math.degrees(19.0 / 44.45), 4.0, 1, longueur=38.0, retours=ret)
    r = ET.verifier(cas8([el], {"Vy": 1.0}, "simplifiee"))
    ecrire(f"D4 arc de 38 mm, a 4, retours {'oui' if ret else 'non'}", "l_eff (mm), η simplifiée = l'oracle (avant, avec retours : 30 mm)",
           (l_att, True), (round(r["proprietes"]["l_total"], 9), abs(r["taux_max"] - oracle(lignes_de([el]), *kN({"Vy": 1.0}))["simplifiee"]) <= 1e-7 * r["taux_max"]))
# D5 — la formule η de la note : le § 8 (« les taux près de 100 % écrits … formule η comprise ») ; avant : « 100,0 % »
# D6 — les tronçons d'une passe vont à l'élément saisi qui les porte (le résumé ``elements`` que l'écran lit au clic)
r = ET.verifier(cas8(carre(0.0, 0.0), {"Vx": 20.0, "Mz": 3.0}, xR=50.0, yR=20.0, passes={"P": {"troncons": {"n": 4, "l": 60.0}}}))
ecrire("D6 carré d'une passe, 4 tronçons de 60", "elements[].l_eff : un tronçon de 50 mm efficaces par côté (avant : 200, puis rien)",
       [50.0] * 4, [round(e.get("l_eff") or 0.0, 9) for e in r["elements"]])
ecrire("D6", "le plus grand taux des éléments = le taux du cas, au côté bas (tronçon centré en (0 ; −100))", (r["taux_max"], "c0"),
       max((e.get("taux") or 0.0, e["nom"]) for e in r["elements"]))
# D7 — une passe qui revient sur ses pas, de l'autre côté, par tronçons : ses tronçons se superposent — la question « deux faces ? »
r = ET.verifier(cas8([S_("aller", (0.0, 0.0), (200.0, 0.0), 5.0, 1, passe="Q"), S_("retour", (200.0, 0.0), (0.0, 0.0), 5.0, 1, passe="Q")],
                     {"Vy": 10.0}, passes={"Q": {"troncons": {"n": 4, "l": 80.0}}}))
d = (r.get("doublons") or [{}])[0]
ecrire("D7 passe aller-retour, côtés opposés, 4 tronçons de 80", "statut, nature, portion commune (mm) (avant : rien vu, 10,48 % « à vérifier »)",
       ("a_corriger", "question", 160.0), (r["statut"], d.get("nature"), round(d.get("longueur", 0.0), 9)))
# D8 — un cordon libre plus long que 150·a : recouvrement ou non ? (§4.11 ; le moteur ne peut pas le savoir seul)
LONGS = [S_("lat haut", (0.0, 50.0), (1200.0, 50.0), 5.0, -1), S_("lat bas", (0.0, -50.0), (1200.0, -50.0), 5.0, 1)]
o_l = oracle(lignes_de(LONGS), *kN({"Vx": 300.0}))
beta = 1.2 - 0.2 * 1200.0 / (150.0 * 5.0)
for quoi, extra, att in (("rien de déclaré", {}, ("a_verifier", o_l["directionnelle"], True)),
                         ("recouvrement déclaré (L_j 1 200, a 5)", {"recouvrement": {"L_j": 1200.0, "a": 5.0}}, ("conforme", o_l["directionnelle"] / beta, False)),
                         ("déclaré sans recouvrement", {"recouvrement": False}, ("conforme", o_l["directionnelle"], False)),
                         # (24/12/2026, SOUD-20) « Personnaliser » écrit la réponse du gabarit ; sans elle, la question se pose
                         ("gabarit personnalisé", {"gabarit": "C2", "recouvrement": False}, ("conforme", o_l["directionnelle"], False)),
                         ("gabarit personnalisé, sans réponse", {"gabarit": "C2"}, ("a_verifier", o_l["directionnelle"], True))):
    r = ET.verifier(cas8(LONGS, {"Vx": 300.0}, **extra))
    q = [c for c in r["controles"] if c["ref"] == "EN 1993-1-8 §4.11" and c["etat"] == "manquant"]
    ecrire(f"D8 deux cordons de 1 200 mm, a 5, V_x 300 kN : {quoi}", "statut, η = l'oracle (÷ βLw,1 = 0,88 si recouvrement), question §4.11 "
           "(avant : « conforme » 12,13 % sans question)", (att[0], True, att[2]), (r["statut"], abs(r["taux_max"] - att[1]) <= 1e-9 * att[1], bool(q)))
r = ET.verifier(cas8(carre(0.0, 0.0), {"Vx": 20.0}))
ecrire("D8 un contour fermé de 800 mm, a 5", "pas un recouvrement : aucune question", [], [c for c in r["controles"] if c["ref"] == "EN 1993-1-8 §4.11"])

# ====================================================================== tableau
print("\n=== Tableau « cas / grandeur / attendu (oracle) / obtenu (moteur) / écart / statut » ===")
print("| cas | grandeur | attendu | obtenu | écart | statut |")
print("|---|---|---|---|---|---|")
for ligne in TABLE:
    print("| " + " | ".join(ligne) + " |")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", i)
sys.exit(1 if KO else 0)
