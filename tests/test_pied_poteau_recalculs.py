# -*- coding: utf-8 -*-
"""Le pied de poteau recalculé HORS du moteur : l'équilibre, les raideurs, les aires et les longueurs que la statique ou la
clause imposent, sur les états qui ont montré une erreur (contrôle indépendant du 23/12/2026) puis sur des états au hasard.
Chaque chapitre porte son recalcul à la main ; aucun ne reprend une formule du moteur.

  coupe        la platine coupée au nu du poteau : le morceau au-delà n'est tenu que par sa section
               EN 1993-1-8 § 6.2.4 ; équilibre (analyse limite, m_pl = tp²·fy/(4·γM0))

Lancement : python3 tests/test_pied_poteau_recalculs.py [chapitre …] (depuis la racine ; sans argument : tous).
"""
import math
import os
import random
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages.pied_poteau.platine_beton import composants as CP  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import entrees as EN  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import equilibre as EQ  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import moteur as MC  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import synthese as YCO  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import elements as EL  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import moteur as MM  # noqa: E402
from acier.bibliotheques import DB, find  # noqa: E402

OK, KO = [], []
S2 = math.sqrt(2)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def pres(a, b, tol):
    return abs(a - b) <= tol * max(1e-12, abs(b))


# ---------------------------------------------------------------- les saisies
NU = dict(Vx_Ed=0, Vy_Ed=0, T_Ed=0)
LARGE = dict(bc_u=2500, lc_u=2500, hc_u=1200, hef=600, d_h=80)


def complet(**v):
    """Un pied en vérification complète : les défauts, puis ``v``."""
    return MC.compute(dict(EN.defaults(), mode=EN.MODE_COMPLET, **v))


def element(prof=None, **k):
    e = EN.element_defaut(k.pop("type", EN.TYPE_I))
    if prof:
        e["prof"] = prof
    e.update(k)
    return e


def carre(wx, wy):
    return [dict(x=x, y=y) for x, y in ((-wx / 2, -wy / 2), (wx / 2, -wy / 2), (-wx / 2, wy / 2), (wx / 2, wy / 2))]


def manuel(**v):
    """Une platine en calcul manuel : les défauts, puis ``v``."""
    return MM.compute(dict(EN.defaults(), mode=EN.MODE_MANUEL, **v))


class rapide:
    """Pour les états au hasard : le niveau 2 (information) sauté, l'épaisseur requise réduite à « satisfait ou non à tp » —
    les vérifications, elles, sont celles du moteur."""

    def __enter__(self):
        self.avant = (EQ.capacite_direction, EQ.domaine, MC._epaisseurs_requises, MM._epaisseurs_requises)
        EQ.capacite_direction, EQ.domaine = (lambda *a, **k: None), (lambda *a, **k: [])
        MC._epaisseurs_requises = MM._epaisseurs_requises = \
            lambda f, tp, cr, g=None: {k: (tp if not x else 2 * tp) for k, x in zip(cr, f(tp))}

    def __exit__(self, *a):
        EQ.capacite_direction, EQ.domaine, MC._epaisseurs_requises, MM._epaisseurs_requises = self.avant


# =====================================================================================================================
def coupe(tiges, env, bp, lp, tp, fy, cordon, Ft, coef=4.0, levier=False):
    """La platine coupée au pied du cordon de chacune des quatre faces de l'enveloppe ``env`` = (x0, y0, x1, y1) de l'acier
    soudé : le plus grand taux d'équilibre du morceau, et sa face. Au-delà de la coupe, les tiges tirent ΣT·d ; la section
    porte ``tp²·fy/coef`` par mm sur toute la largeur de la platine (coef = 4 : plastique ; 6 : élastique). Avec effet de
    levier (platine mince, EN 1993-1-8 Tableau 6.2), le béton appuie au mieux au bord, à la distance n de la tige : la
    charnière de la tige porte autant que celle du nu (ΣT·d ≤ 2·m·L) et la tige porte T + Q, Q = (ΣT·d − m·L)/n."""
    x0, y0, x1, y1 = env
    pire = (0.0, "")
    for nom, nx, ny, d0, L, bord in (("+x", 1, 0, x1, lp, bp / 2), ("−x", -1, 0, -x0, lp, bp / 2), ("+y", 0, 1, y1, bp, lp / 2),
                                     ("−y", 0, -1, -y0, bp, lp / 2)):
        au = [(T, max(1.0, nx * x + ny * y - d0 - cordon), nx * x + ny * y, c) for x, y, T, c in tiges
              if T > 1e-6 and nx * x + ny * y > d0 + 1e-9]
        if not au:
            continue
        M, mL = sum(T * d for T, d, _p, _c in au), tp ** 2 * fy / coef * L
        t = M / mL
        # l'effet de levier n'est admis que devant une paroi (Tableau 6.6) : pas quand une tige de coin tire
        if t > 1 and levier and not any(c == "coin" for _T, _d, _p, c in au):
            n = bord - max(p for _T, _d, p, _c in au)
            t = max(t / 2, sum(T for T, _d, _p, _c in au) / (len(au) * Ft), (sum(T for T, _d, _p, _c in au) + (M - mL) / n) / (len(au) * Ft))
        if t > pire[0]:
            pire = (t, nom)
    return pire


def coupe_complet(R):
    u, d = R.u, R.dims
    return coupe([(t["x"], t["y"], t["T"] * 1e3, t["classe"]) for t in R.tiges], (-d["b"] / 2, -d["h"] / 2, d["b"] / 2, d["h"] / 2),
                 u.bp_u, u.lp_u, u.tp_u, R.fy_p, 0.8 * u.a_w * S2, R.Ft_anc, levier=any(r["levier"] for r in R.rangees))


def coupe_manuel(R):
    u = R.u
    rs = [EL.enveloppe(e) for e in R.elems] + [EL.rect_raid(r) for r in R.raid]
    env = (min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs))
    return coupe([(t["x"], t["y"], t["T"] * 1e3, "") for t in R.tiges], env, u.bp_u, u.lp_u, u.tp_u, R.fy_p, 0.8 * u.a_w * S2, R.Ft_anc,
                 coef=6.0 if R.elastique else 4.0, levier=R.levier and not R.elastique)


def tirages_complet(n, graine):
    """Des pieds en vérification complète, profilé en I ou creux, débords de 60 à 200 mm, flexion d'un ou de deux axes."""
    rnd = random.Random(graine)
    while n:
        v = dict(NU, tp_u=rnd.choice([12, 15, 20, 25, 30]), ancr=rnd.choice(["M20", "M24", "M30"]), bc_u=2500, lc_u=2500, hc_u=1200,
                 hef=600, d_h=80)
        if rnd.random() < 0.6:
            h, b, t = rnd.choice([(200, 200, 8), (200, 100, 8), (150, 150, 8), (250, 150, 8), (300, 200, 10), (300, 300, 10)])
            v.update(forme=EN.FORME_RHS, h_u=h, b_u=b, t_u=t)
        else:
            v["prof_c"] = rnd.choice(["HEA 200", "HEA 300", "HEB 300", "HEB 400", "IPE 300", "IPE 400"])
            h, b = (find(DB["profils"], v["prof_c"])[k] for k in ("h", "b"))
        e = [max(rnd.choice([40, 50, 60]), math.ceil(1.3 * find(DB["boulons"], v["ancr"])["d0"])) for _ in range(2)]
        bp, lp = b + 2 * rnd.choice([60, 80, 100, 125, 150, 200]), h + 2 * rnd.choice([80, 90, 100, 125, 150])
        v.update(bp_u=bp, lp_u=lp, w_x=bp - 2 * e[0], w_y=lp - 2 * e[1], n_ay=rnd.choice([2, 2, 2, 3]),
                 N_Ed=rnd.choice([0, 0, 50, 100, 200, -50, -100]), Mx_Ed=rnd.choice([0, 0, 10, 20, 40]),
                 My_Ed=rnd.choice([0, 20, 40, 60, 80]))
        n -= 1
        yield v


def tirages_manuel(n, graine):
    """Des platines en calcul manuel : profilé en I, tube carré ou rond, plein, quelques raidisseurs et deux éléments."""
    rnd = random.Random(graine)
    while n:
        t = rnd.choice([EN.TYPE_I, EN.TYPE_I, EN.TYPE_RHS, EN.TYPE_RHS, EN.TYPE_CHS, EN.TYPE_ROND, EN.TYPE_RECT])
        h, b = rnd.choice([(150, 150), (200, 100), (250, 150), (200, 200)])
        e = element(type=t, prof=rnd.choice(["HEA 200", "HEB 200", "IPE 300"]) if t == EN.TYPE_I else None, rot=rnd.choice([0, 90]),
                    **({} if t == EN.TYPE_I else dict(h=h, b=b, t=8, d=rnd.choice([114.3, 168.3, 219.1]))))
        x0, y0, x1, y1 = EL.enveloppe(EL.normaliser(e))
        bp, lp = (x1 - x0) + 2 * rnd.choice([100, 150, 200]), (y1 - y0) + 2 * rnd.choice([80, 100, 150])
        ex, ey = rnd.choice([40, 50]), rnd.choice([40, 50])
        v = dict(NU, crit=rnd.choice([EN.CRIT_EC3, EN.CRIT_ELAS]), elems=[e], bp_u=bp, lp_u=lp, tp_u=rnd.choice([12, 15, 20, 25]),
                 ancr=rnd.choice(["M20", "M24"]), tiges=carre(bp - 2 * ex, lp - 2 * ey), bc_u=2500, lc_u=2500, hc_u=1200, hef=600, d_h=80,
                 N_Ed=rnd.choice([0, 50, 100, -50]), Mx_Ed=rnd.choice([0, 0, 5, 15]), My_Ed=rnd.choice([5, 10, 15, 20, 30]))
        if rnd.random() < 0.2:
            v["raid"] = [dict(EN.raidisseur_defaut(), x=x1, y=0.5 * (y0 + y1), dir="+x", L=60, t=10)]
        n -= 1
        yield v


def ch_coupe():
    """À la main (tube 250 × 150 × 8, platine 550 × 410 × 15 S355, 4 M20 à (±235 ; ±145), N = 50 kN, My = 60 kNm) : au-delà de
    la paroi x = −75, la platine n'est tenue que par sa section, m_pl·L = 15²·355/4 × 410 = 8,19 kNm ; les deux tiges tirent
    chacune T à 235 − 75 − 0,8·8·√2 = 150,9 mm. Quel que soit le modèle (tiges à leur résistance, levier au bord, béton où il
    veut), My ne dépasse pas 34 kNm : le taux d'un calcul juste vaut au moins 1,76. HEB 300, platine 700 × 480 × 20, tiges à
    (±310 ; ±180), N = −50, My = 80 : au moins 1,23."""
    print("\n=== coupe : la platine coupée au nu du poteau, le morceau au-delà en équilibre ===")
    R = complet(forme=EN.FORME_RHS, h_u=250, b_u=150, t_u=8, bp_u=550, lp_u=410, tp_u=15, ancr="M20", w_x=470, w_y=290, N_Ed=50, Mx_Ed=0,
                My_Ed=60, **LARGE, **NU)
    T, c = R.tiges[0]["T"], R.ck["pts"]
    M, Mpl = 2 * T * (235 - 75 - 0.8 * 8 * S2) / 1e3, 15 ** 2 * 355 / 4 * 410 / 1e6
    chk("tube 250 × 150 × 8, tiges à 160 mm de la paroi : la section au nu refuse (M = 2·T·m sur 410 mm, Mpl = 8,19 kNm), le "
        "taux dépasse 1,76, la tige du coin n'est plus comptée contre une paroi qui n'est pas devant elle",
        c.active and c.ok is False and pres(c.Ed, M, 1e-9) and pres(c.Rd, Mpl, 1e-9) and pres(Mpl, 8.187, 1e-3) and c.eta > 1.76
        and R.gov is c and not R.verified and R.tiges[0]["T"] == R.tiges[2]["T"], f"{c.Ed} / {c.Rd} ; {R.statut}")
    t = math.sqrt(4 * M * 1e6 / (410 * 345))                                 # fy = 345 au-delà de 16 mm
    chk("… et l'épaisseur requise le dit : tS = √(4·M/(b·fy)), la plus grande des cinq",
        pres(R.plaque["t_S"], t, 2e-3) and R.plaque["t_req"] == R.plaque["t_S"] and R.ck["tpq"].ok is False, f"{R.plaque['t_S']} / {t}")
    H = complet(prof_c="HEB 300", bp_u=700, lp_u=480, tp_u=20, ancr="M20", w_x=620, w_y=360, N_Ed=-50, Mx_Ed=0, My_Ed=80, **LARGE, **NU)
    chk("profilé en I (HEB 300, platine 700 × 480 × 20, tiges à 160 mm de l'about) : refusé, taux d'au moins 1,23",
        H.gov.key == "pts" and H.eta_max > 1.23 and not H.verified, f"{H.eta_max} {H.gov.key}")
    # une tige de coin tire sur les DEUX faces ; une tige devant une face n'en a pas d'autre
    d = dict(h=290.0, b=300.0, tw=8.5, tf=14.0)
    s = MC.sections_au_nu([dict(x=200, y=200, T=50.0, classe="coin"), dict(x=100, y=200, T=30.0, classe="ext"),
                           dict(x=-200, y=200, T=0.0, classe="coin")], d, 500, 480, 9.0)
    r = {x["nom"]: CP.section_au_nu(x["T"], x["m"], x["L"], x["L_pl"], 25.0, 345.0, 1.0) for x in s}
    chk("une tige de coin tire sur les deux faces de l'angle, chacune avec son bras ; une face compte toutes les tiges tendues "
        "au-delà d'elle ; b = min(platine ; L + 2·m)",
        [x["nom"] for x in s] == ["x = +b/2", "y = +h/2"] and pres(r["x = +b/2"]["M"], 50e3 * 41, 1e-12)
        and pres(r["y = +h/2"]["M"], 80e3 * 46, 1e-12) and r["x = +b/2"]["b"] == 290 + 82 and r["y = +h/2"]["b"] == 300 + 92
        and pres(r["y = +h/2"]["Mpl"], 0.25 * 392 * 625 * 345, 1e-12), str(s))
    tube = dict(LARGE, forme=EN.FORME_RHS, h_u=200, b_u=200, t_u=8, tp_u=20, N_Ed=50, **NU)
    A = complet(bp_u=500, lp_u=410, w_x=400, w_y=290, Mx_Ed=5, My_Ed=30, **tube)
    B = complet(bp_u=410, lp_u=500, w_x=290, w_y=400, Mx_Ed=30, My_Ed=5, **tube)
    chk("le même pied (tube carré) tourné d'un quart de tour, x et y échangés, a la même section au nu, le même taux",
        pres(A.ck["pts"].eta, B.ck["pts"].eta, 1e-9) and A.ck["pts"].eta > 0.1, f"{A.ck['pts'].eta} / {B.ck['pts'].eta}")
    E = complet(w_x=200)
    chk("aucune tige de coin : pas de section au nu, quatre critères d'épaisseur ; avec tiges de coin, cinq, et « tp ≥ épaisseur "
        "requise » équivaut aux vérifications de la platine",
        not E.ck["pts"].active and E.plaque["t_S"] == MC.TP_MIN and [k for k, _n in YCO.criteres(E)] == ["c", "N", "M", "T"]
        and [k for k, _n in YCO.criteres(R)] == ["c", "N", "M", "T", "S"]
        and all(x.ck["tpq"].ok == all(x.ck[k].ok for k in ("pc", "ncp", "fc1", "pt", "pts") if x.ck[k].active)
                for x in (R, H, A, B, E, complet(), complet(tp_u=12), complet(tp_u=10, N_Ed=0, Mx_Ed=40, My_Ed=20))))
    # le calcul manuel : la platine ne se compte qu'une fois
    P = manuel(crit=EN.CRIT_EC3, elems=[element(type=EN.TYPE_RHS, h=250, b=150, t=8)], bp_u=550, lp_u=410, tp_u=15, ancr="M20",
               tiges=carre(470, 290), N_Ed=50, Mx_Ed=0, My_Ed=25, **LARGE, **NU)
    s = P.pire_section
    M = 2 * P.tiges[0]["T"] * (235 - 75 - P.cord) / 1e3
    chk("calcul manuel, même tube, My = 25 kNm : les abouts des deux parois prenaient chacun 310 mm d'une platine de 410 "
        "(« vérifiée » à 92,7 % pour une coupe à 1,29) ; la platine se compte une fois",
        pres(s["M"], M, 1e-9) and s["b"] == 410 and sorted(s["idx"]) == [0, 2] and pres(s["eta"], M / Mpl, 1e-9) and s["eta"] > 1.2
        and not P.verified, f"{s} {P.statut}")
    # la relation générale : tout pied « vérifié » a sa platine en équilibre
    with rapide():
        for nom, calcul, coupe_, tir, mini in (("vérification complète", complet, coupe_complet, tirages_complet(170, 41), 60),
                                               ("calcul manuel", manuel, coupe_manuel, tirages_manuel(130, 43), 25)):
            n, fautes = 0, []
            for v in tir:
                R = calcul(**v)
                if R.verified and any(t["T"] > 1e-6 for t in R.tiges):
                    n += 1
                    q, face = coupe_(R)
                    if q > 1 + 1e-6:
                        fautes.append((round(q, 3), face, v))
            chk(f"{nom} : tout pied « vérifié » avec traction a, au nu de ses quatre faces, un morceau de platine en équilibre",
                n >= mini and not fautes, f"{n} vérifiés ; {len(fautes)} en faute : {fautes[:2]}")


CHAPITRES = {"coupe": ch_coupe}

if __name__ == "__main__":
    for c in sys.argv[1:] or CHAPITRES:
        CHAPITRES[c]()
    print(f"\nRÉSULTAT : {len(OK)} vérifications réussies, {len(KO)} échec(s)")
    for nom, info in KO:
        print("  ÉCHEC :", nom, "|", info)
    sys.exit(1 if KO else 0)
