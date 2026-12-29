# -*- coding: utf-8 -*-
"""Le pied de poteau recalculé HORS du moteur : l'équilibre, les raideurs, les aires et les longueurs que la statique ou la
clause imposent, sur les états qui ont montré une erreur (contrôle indépendant du 23/12/2026) puis sur des états au hasard.
Chaque chapitre porte son recalcul à la main ; aucun ne reprend une formule du moteur.

  coupe        la platine coupée au nu du poteau : le morceau au-delà n'est tenu que par sa section, une fois pour toutes les
               rangées
               EN 1993-1-8 § 6.2.4 ; équilibre (analyse limite, m_pl = tp²·fy/(4·γM0))
  raideur      une tige est une barre : E·As/Lb (0,8 avec effet de levier), la moitié de E·k16
               EN 1993-1-8 § 6.3.4, Tableau 6.11 (k16 : une rangée de DEUX tiges) ; § 5.2.2.5
  cone         l'aire projetée du groupe tendu est la réunion des carrés, pas le rectangle qui les entoure ; des tiges à
               l'entraxe critique ou au-delà ne font pas un groupe
               EN 1992-4 § 7.2.1.4 (cône), § 7.2.1.6 (tige scellée)
  levier       béton d'ancrage dans le verdict : la platine tient sans s'appuyer au-delà des tiges, T est l'effort des ancrages
               EN 1993-1-8 § 6.2.4, Tableau 6.2 ; EN 1992-4 section 6
  massif       hef se mesure dans le béton : une tige plus longue que le massif n'est haut est refusée
               EN 1992-4 § 7.2.1.4 ; EN 1993-1-8 § 6.2.6.12 ; EN 1992-1-1 § 4.4.1.3(4) (enrobage)
  axe          changer de mode ou rouvrir une note ne perd pas le moment N·e d'un effort posé hors de l'axe
               équilibre
  ame          calcul manuel, appui sur toute la platine : l'âme d'un I porte la pression la plus proche d'elle
               EN 1993-1-8 § 6.2.5, § 6.2.8.2
  console      la platine comprimée au nu du poteau : la longueur pressée ne se compte qu'une fois
               EN 1993-1-8 § 6.2.5 ; équilibre
  scellee      tige scellée : l'entraxe critique vient de l'adhérence en béton NON fissuré C20/25 ; le pry-out prend la plus
               petite des deux ruines, cône ou arrachement combiné
               EN 1992-4 § 7.2.1.6, § 7.2.2.4
  souleve      un pied soulevé avec un petit moment a son équilibre : toutes les tiges tirent
               équilibre ; EN 1992-4 section 6
  deux_cotes   niveau 1 : les tiges des deux côtés tendues, quand une rangée ne retient plus l'arrachement
               EN 1993-1-8 § 6.2.8.3, Tableau 6.7
  groupe       trois tiges et plus par rangée : la tige du milieu n'a que la moitié de chaque entraxe
               EN 1993-1-8 § 6.2.4, Tableaux 6.4 et 6.6 ; théorème cinématique
  interaction  avec une torsion, chaque interaction traction / cisaillement se prend sur toutes les tiges
               EN 1993-1-8 Tableau 3.4 ; EN 1992-4 § 7.2.3.1, § 7.2.2.3
  domaine      une tige cisaillée d'un acier de plus de 640 MPa : à vérifier, dit ; une dimension nulle : refusée
               EN 1993-1-8 § 3.3, § 6.2.2(7)
  ecriture     les textes de calcul se lisent dans la fenêtre du site : une ligne par valeur, aucun mot pris pour un symbole

Lancement : python3 tests/test_pied_poteau_recalculs.py [chapitre …] (depuis la racine ; sans argument : tous).
"""
import math
import os
import random
import re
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
        e["profil"] = prof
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
            v["profil_c"] = rnd.choice(["HEA 200", "HEA 300", "HEB 300", "HEB 400", "IPE 300", "IPE 400"])
            h, b = (find(DB["profils"], v["profil_c"])[k] for k in ("h", "b"))
        e = [max(rnd.choice([40, 50, 60]), math.ceil(1.3 * find(DB["boulons"], v["ancr"])["d0"])) for _ in range(2)]
        bp, lp = b + 2 * rnd.choice([60, 80, 100, 125, 150, 200]), h + 2 * rnd.choice([80, 90, 100, 125, 150])
        v.update(bp_u=bp, lp_u=lp, w_x=bp - 2 * e[0], w_y=lp - 2 * e[1], n_ay=rnd.choice([2, 2, 2, 3]),
                 N_Ed=rnd.choice([0, 0, 50, 100, 200, -50, -100]), Mx_Ed=rnd.choice([0, 0, 10, 20, 40]),
                 My_Ed=rnd.choice([0, 20, 40, 60, 80]))
        n -= 1
        yield v


def tirages_rangees(n, graine):
    """Des platines longues et étroites au périmètre EC3 + EC2-4 : quatre à huit rangées, dont plusieurs au-delà du poteau, aucune tige de
    coin ; un tube est parfois tourné d'un quart de tour."""
    rnd = random.Random(graine)
    while n:
        v = dict(NU, perim=EN.PERIM_TOUT, tp_u=rnd.choice([15, 20, 25, 30, 35, 40]), ancr=rnd.choice(["M16", "M20", "M24"]), a_w=6, **LARGE)
        tube = rnd.random() < 0.5
        if tube:
            h = b = rnd.choice([100, 120, 150, 200])
            v.update(forme=EN.FORME_RHS, h_u=h, b_u=b, t_u=8)
        else:
            v["profil_c"] = rnd.choice(["HEA 140", "HEA 160", "HEA 200", "HEB 160", "IPE 200", "IPE 240"])
            h, b = (find(DB["profils"], v["profil_c"])[k] for k in ("h", "b"))
        k, w, entre = rnd.choice([4, 4, 5, 6, 6, 8]), rnd.choice([350, 400, 450, 500, 600, 700]), 10 * round(rnd.choice([0.5, 0.7]) * b / 10)
        large, M = 10 * round((b + rnd.choice([40, 60, 100, 150])) / 10), rnd.choice([10, 20, 30, 40, 60, 80, 100])
        v["N_Ed"] = rnd.choice([0, 0, 50, 100, -50])
        if tube and rnd.random() < 0.4:
            v.update(n_ax=k, n_ay=2, w_x=w, w_y=entre, bp_u=w + 100, lp_u=large, Mx_Ed=0, My_Ed=M)
        else:
            v.update(n_ay=k, n_ax=2, w_y=w, w_x=entre, lp_u=w + 100, bp_u=large, Mx_Ed=M, My_Ed=0)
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
    H = complet(profil_c="HEB 300", bp_u=700, lp_u=480, tp_u=20, ancr="M20", w_x=620, w_y=360, N_Ed=-50, Mx_Ed=0, My_Ed=80, **LARGE, **NU)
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
    # plusieurs rangées au-delà de la même aile : la platine n'a qu'une section pour toutes. À la main (HEA 200, platine 300 × 600 × 30,
    # 12 M20 sur six rangées, wx 140, wy 500, N = 100, Mx = 100) : deux rangées tirent à 250 − 95 − 9,05 = 145,95 et 45,95 mm de l'aile,
    # M = 27,5 kNm ; la platine entière porte 300·30²·345/4 = 23,29 kNm
    six = dict(LARGE, profil_c="HEA 200", bp_u=300, lp_u=600, tp_u=30, ancr="M20", n_ay=6, w_x=140, w_y=500, N_Ed=100, Mx_Ed=100, My_Ed=0, **NU)
    G = complet(perim=EN.PERIM_TOUT, **six)
    t, c = {x["y"]: x["T"] for x in G.tiges}, G.ck["pts"]
    M = 2 * sum(t[y] * (-y - 95 - 0.8 * 8 * S2) for y in (-250, -150)) / 1e3
    chk("deux rangées au-delà de l'aile : chacune tient seule dans son tronçon en T, la section au nu, commune, refuse (27,5 kNm pour "
        "23,29 : 118 %, « Conforme » avant)",
        c.active and pres(c.Ed, M, 1e-9) and pres(M, 27.5, 2e-3) and pres(c.Rd, 300 * 900 * 345 / 4 / 1e6, 1e-12) and G.ck["pt"].ok
        and not G.verified and G.ck["tpq"].ok is False and "plusieurs rangées" in c.label, f"{c.Ed} / {c.Rd} ; {G.statut}")
    L = complet(perim=EN.PERIM_EC3, **six)
    t = {x["y"]: x["T"] for x in L.tiges}
    Q = (2 * sum(t[y] * (-y - 95 - 0.8 * 8 * S2) for y in (-250, -150)) / 1e3 - 300 * 900 * 345 / 4 / 1e6) / 0.05
    chk("même pied au périmètre EC3, effet de levier compté : la platine s'appuie à son bord, à 50 mm des tiges — Q ramène le moment au nu à "
        "Mpl et les tiges du bord portent T + Q/2 sous leur résistance ; la section seule n'est pas demandée, le pied reste vérifié",
        L.verified and not L.ck["pts"].active and next(r["levier"] for r in L.rangees if r["cle"] == "y-:-250")
        and Q > 0 and t[-250] + Q / 2 < L.Ft_anc / 1e3, f"{L.statut} {Q} {t[-250]} {L.Ft_anc}")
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
                                               ("plusieurs rangées au-delà du poteau", complet, coupe_complet, tirages_rangees(320, 47), 30),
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


# =====================================================================================================================
def flexion_uniaxiale(P, bp, lp, tp, fy, fjd, Ecm, ys, kb, N, M, ame=False):
    """Flexion autour d'un seul axe d'un pied à profilé en I (``P`` : h, b, tw, tf), sans grille ni Newton : la platine rigide
    a une ligne neutre y = y0 ; pour y0 donné les efforts sont proportionnels à une seule rotation, M/N ne dépend que de y0 —
    dichotomie. L'appui : les ailes et l'âme élargies de c, coupées par la platine ; sa raideur Ecm/(1,275·√A), A la bande de
    l'aile (vérification complète) ou la plus grande bande, âme comprise (``ame``, calcul manuel). Rend (p max, [T par rangée
    de ``ys``])."""
    h, b, tw, tf = P["h"], P["b"], P["tw"], P["tf"]
    c = tp * math.sqrt(fy / (3 * fjd))
    W, wa, hi = min(bp, b + 2 * c), min(bp, tw + 2 * c), h / 2 - tf
    bas, haut = max(-lp / 2, -h / 2 - c), min(lp / 2, h / 2 + c)
    tr = [(bas, haut, W)] if hi - c <= 0 else [(bas, c - hi, W), (c - hi, hi - c, wa), (hi - c, haut, W)]
    A = W * (haut - max(-lp / 2, hi - c))
    if ame:
        A = max(A, wa * (min(lp / 2, hi + c) - max(-lp / 2, -hi - c)))
    kc = Ecm / (1.275 * math.sqrt(A))

    def efforts(y0):
        F = S = 0.0
        for a, z, w in tr:
            a = max(a, y0)
            if z > a:
                F += w * ((z * z - a * a) / 2 - y0 * (z - a))
                S += w * ((z ** 3 - a ** 3) / 3 - y0 * (z * z - a * a) / 2)
        T = [kb * max(0.0, y0 - y) for y in ys]
        return kc * F - sum(T), kc * S - sum(t * y for t, y in zip(T, ys)), T
    prec = None
    for k in range(8001):
        y0 = haut * (-20 + k / 200)
        n, m, T = efforts(y0)
        e = m * N - M * n
        if prec and prec[1] * e <= 0 and m > 0:
            lo, hi_, elo = prec[0], y0, prec[1]
            for _ in range(80):
                mi = 0.5 * (lo + hi_)
                n, m, T = efforts(mi)
                if (m * N - M * n) * elo > 0:
                    lo = mi
                else:
                    hi_ = mi
            f = M / m
            if f > 0 and abs(n * f - N) < 1e-6 * max(abs(N), 1e3):
                return kc * (haut - mi) * f, [t * f for t in T]
        prec = (y0, e)
    return None


def raideur_barre(As, Lb, levier):
    return 210000.0 * As / Lb * (0.8 if levier else 1.0)


def ch_raideur():
    """À la main : une barre M24 (As = 353 mm²) de Lb = 286,4 mm a la raideur 210 000 × 353/286,4 = 258 834 N/mm. HEB 260, platine
    360 × 460 × 50 S355, 4 M24 à (±120 ; ±170), massif 560 × 660 × 600 C30/37, N = 200 kN, Mx = 135 kNm : par dichotomie sur la
    ligne neutre, p max = 19,65 MPa pour fjd = 16,26 (120,9 %), T = 137,9 kN ; avec le double, 15,82 MPa et 146,9 kN. HEA 200,
    platine 260 × 350 × 30, 4 M30 : k13 = 21,69, k15 = 50,3, k16 = 2,0·561/318 = 3,53 mm, z = 225 mm → Sj,ini = 30,4 MNm/rad pour un
    seuil 30·E·I/Lc de 44,2 : semi-rigide (51,2 et « rigide » avec k16 doublé)."""
    print("\n=== raideur : une tige est une barre ===")
    for tp, coef, quoi in ((40, 1.0, "sans"), (12, 0.8, "avec")):
        R = complet(tp_u=tp, N_Ed=-100, Mx_Ed=0, My_Ed=0, **dict(LARGE, **NU))
        Lb = 8 * 24 + 30 + tp + 0.6 * 24
        chk(f"soulèvement centré, platine de {tp} mm, {quoi} effet de levier : chaque tige porte N/4 = 25 kN et s'allonge de "
            f"T·Lb/({coef:g}·E·As)", all(pres(t["T"], 25, 1e-9) for t in R.tiges)
            and any(r["levier"] for r in R.rangees) == (quoi == "avec")
            and pres(-R.axe[0], 25e3 * Lb / (coef * 210000 * 353), 1e-9), f"{-R.axe[0]}")
    k2, k3 = (complet(tp_u=40, n_ax=n, **LARGE).rig["k16"] for n in (2, 3))
    chk("k16 d'une rangée de deux tiges = 2,0·As/Lb (Tableau 6.11, As d'une seule tige) ; de trois : 3·As/Lb",
        pres(k2, 2 * 353 / 276.4, 1e-9) and pres(k3, 3 * 353 / 276.4, 1e-9), f"{k2} {k3}")
    P = find(DB["profils"], "HEB 260")
    H = manuel(elems=[element("HEB 260")], bp_u=360, lp_u=460, tp_u=50, tiges=carre(240, 340), bc_u=560, lc_u=660, hc_u=600, N_Ed=200, Mx_Ed=135,
               My_Ed=0, **NU)
    p, T = flexion_uniaxiale(P, 360, 460, 50, 335, H.fjd, H.E_cm, [t["y"] for t in H.tiges], 258834, 200e3, 135e6, ame=True)
    chk("HEB 260, calcul manuel : p max = 19,65 MPa et T = 137,9 kN, ceux de la dichotomie — l'appui est à 120,9 % de fjd : « À "
        "VÉRIFIER », plus « Conforme » (97,3 % avec la raideur doublée)",
        pres(H.pmax, p, 1e-4) and pres(p, 19.653, 1e-3) and pres(H.T_max, max(T) / 1e3, 1e-4) and pres(H.T_max, 137.92, 1e-3)
        and H.verified and H.a_verifier == "appui fjd à 120,9 %, hors calcul manuel", f"{H.pmax} / {p} ; {H.T_max} ; {H.statut}")
    G = complet(profil_c="HEA 200", bp_u=260, lp_u=350, tp_u=30, ancr="M30", w_x=120, w_y=270, hef=400, bc_u=1500, lc_u=1500, hc_u=1000,
                L_c=5000, N_Ed=200, Mx_Ed=30, My_Ed=0, **NU)
    # bande de l'aile (h 190, tf 10) : 200 + 2·c bornée par la platine de 260, de h/2 − tf − c au bord de la platine
    k13 = 22000 * 3.8 ** 0.3 * math.sqrt(min(260, 200 + 2 * G.c) * (min(175, 95 + G.c) - (85 - G.c))) / (1.275 * 210000)
    k16 = 2.0 * 561 / (8 * 30 + 30 + 30 + 18)
    Sj = 210000 * G.rig["z"] ** 2 / (1 / k13 + 1 / G.rig["k15"] + 1 / k16) / 1e9
    chk("HEA 200 : k16 = 3,53 mm, Sj,ini = 30,4 MNm/rad sous le seuil 44,2 : pied SEMI-RIGIDE (dit RIGIDE avec 51,2)",
        pres(G.rig["k16"], k16, 1e-9) and pres(k16, 3.528, 1e-3) and pres(G.Sj / 1e3, Sj, 1e-4) and pres(Sj, 30.4, 2e-3)
        and pres(G.Sj_seuil / 1e3, 44.2, 2e-3) and not G.rig["rigide"]
        and any(a.id == "rig" and "SEMI-RIGIDE" in a.msg for a in G.alerts), f"{G.Sj / 1e3} / {Sj} ; {G.Sj_seuil / 1e3}")
    # la relation générale : la répartition d'un seul axe est celle de la dichotomie, dans les deux modes
    rnd, n, fautes = random.Random(11), 0, []
    with rapide():
        while n < 40:
            prof = rnd.choice(["HEA 200", "HEA 300", "HEB 200", "HEB 260", "HEB 300", "IPE 300", "IPE 400"])
            P = find(DB["profils"], prof)
            d = rnd.choice(["M20", "M24", "M30"])
            bp, lp = 10 * round((P["b"] + rnd.choice([80, 120])) / 10), 10 * round((P["h"] + rnd.choice([180, 220, 260])) / 10)
            v = dict(NU, bp_u=bp, lp_u=lp, tp_u=rnd.choice([20, 25, 30, 40]), ancr=d, bc_u=bp + 400, lc_u=lp + 400, hc_u=800, hef=500,
                     N_Ed=rnd.choice([0, 50, 150, 300, -50]), Mx_Ed=rnd.choice([30, 60, 100, 150]), My_Ed=0)
            wx, wy = bp - 100, lp - 100
            R = complet(profil_c=prof, w_x=wx, w_y=wy, **v) if n % 2 else manuel(elems=[element(prof)], tiges=carre(wx, wy), **v)
            if not R.geo_ok:
                continue
            n += 1
            As = find(DB["boulons"], d)["As"]
            d_ = find(DB["boulons"], d)["d"]
            lev = any(r["levier"] for r in R.rangees) if n % 2 == 0 else R.levier
            r = flexion_uniaxiale(P, bp, lp, v["tp_u"], R.fy_p, R.fjd, R.E_cm, [t["y"] for t in R.tiges],
                                  raideur_barre(As, 8.6 * d_ + 30 + v["tp_u"], lev), v["N_Ed"] * 1e3, v["Mx_Ed"] * 1e6,
                                  ame="rangees" not in R)
            if r is None or not pres(R.pmax, r[0], 2e-4) or abs(R.T_max - max(r[1]) / 1e3) > 2e-4 * max(1, R.T_max):
                fautes.append((prof, v, R.pmax, R.T_max, r and (r[0], max(r[1]) / 1e3)))
    chk("flexion d'un seul axe, 40 pieds au hasard, deux modes : p max et T max de la dichotomie, une tige valant E·As/Lb (0,8 "
        "avec effet de levier)", not fautes, f"{len(fautes)} : {fautes[:2]}")


# =====================================================================================================================
def aire_comptee(xs, ys, cote, bc, lc, pas=10.0):
    """L'aire couverte par les carrés de ``cote`` centrés sur les tiges, comptée maille par maille dans le massif bc × lc
    (exacte quand tous les bords tombent sur une ligne de la grille)."""
    n = 0
    for i in range(int(bc / pas)):
        x = -bc / 2 + (i + 0.5) * pas
        for j in range(int(lc / pas)):
            y = -lc / 2 + (j + 0.5) * pas
            n += any(abs(x - a) < cote / 2 and abs(y - b) < cote / 2 for a, b in zip(xs, ys))
    return n * pas * pas


def taux_cone(R):
    """Le taux du cône sans le moteur : toutes les tiges tendues, puis groupe par groupe — deux tiges tendues sont du même groupe quand
    leurs carrés de 3·hef se recouvrent, de proche en proche ; l'aire est comptée maille par maille. Le plus grand ΣT/NRd,c, et le
    nombre de tiges de ce groupe (0 : toutes)."""
    u, s = R.u, 3 * R.u.hef
    k = [(t["x"], t["y"], t["T"]) for t in R.tiges if t["T"] > 1e-9]
    g = list(range(len(k)))
    for _ in k:
        for i, a in enumerate(k):
            for j, b in enumerate(k):
                if max(abs(a[0] - b[0]), abs(a[1] - b[1])) < s:
                    g[i] = g[j] = min(g[i], g[j])
    taux = []
    for q in [None] + sorted(set(g)):
        x, y, T = zip(*[p for p, z in zip(k, g) if q is None or z == q])
        ex, ey = (abs(sum(a * f for a, f in zip(v, T)) / sum(T) - sum(v) / len(v)) for v in (x, y))
        bord = min(min(u.bc_u / 2 - abs(a) for a in x), min(u.lc_u / 2 - abs(b) for b in y))
        N = (7.7 * math.sqrt(30) * u.hef ** 1.5 * aire_comptee(x, y, s, u.bc_u, u.lc_u) / s ** 2 * min(1, 0.7 + 0.3 * bord / (s / 2))
             * min(1, 0.5 + u.hef / 200) / (1 + 2 * ex / s) / (1 + 2 * ey / s) / 1.5 / 1e3)
        taux.append((sum(T) / N, len(T) if q is not None and len(T) < len(k) else 0))
    return max(taux, key=lambda q: q[0] - 1e-9 * q[1])


def ch_cone():
    """À la main (quatre tiges à (±200 ; ±200), loin des bords, trois tendues) : hef = 200, carrés de 600 centrés sur les
    tiges ; les quatre couvriraient 1000² = 2,778·600² ; il manque à trois le coin de la quatrième, 400 × 400 = 0,444·600² :
    Ac,N/A⁰c,N = 2,333. hef = 125, carrés de 375 : ils ne se touchent plus (entraxe 400), Ac,N/A⁰c,N = 3. L'aire
    ENTOURANTE donnait 2,778 et 4."""
    print("\n=== cone : l'aire projetée est la réunion des carrés des tiges tendues ===")
    x3, y3 = [-200, 200, -200], [-200, -200, 200]
    r = {h: CP.cone_beton(h, 30, True, x3, y3, 2500, 2500, 0, 0, 1.5) for h in (200, 125)}
    chk("trois tiges tendues sur quatre : Ac,N/A⁰c,N = 2,333 pour hef = 200 (2,778 avant) et 3,000 pour hef = 125, cônes "
        "séparés (4,000 avant)",
        pres(r[200]["Ac"] / r[200]["Ac0"], 7 / 3, 1e-12) and pres(r[125]["Ac"] / r[125]["Ac0"], 3, 1e-12),
        str([v["Ac"] / v["Ac0"] for v in r.values()]))
    a = CP.adherence_eta(24, 300, 9.0, x3, y3, 2500, 2500, 0, 0, 1.5)
    s = a["scr"]
    chk("tige scellée, même aire : trois carrés de scr,Np, moins les deux bandes que deux carrés voisins partagent",
        s > 400 and pres(a["Ap"], 3 * s * s - 2 * s * (s - 400), 1e-9), f"{a['Ap']} ; scr,Np {s}")
    R = complet(perim=EN.PERIM_TOUT, tp_u=30, a_w=10, hef=200, bc_u=2500, lc_u=2500, hc_u=1000, N_Ed=-20, Mx_Ed=30, My_Ed=40, **NU)
    T = [t["T"] for t in R.tiges]
    ex = 200 * (T[1] - T[0] - T[2]) / sum(T) + 200 / 3
    ey = 200 * (T[2] - T[0] - T[1]) / sum(T) + 200 / 3
    N0 = 7.7 * math.sqrt(30) * 200 ** 1.5
    NRd = N0 * 7 / 3 / (1 + 2 * abs(ex) / 600) / (1 + 2 * abs(ey) / 600) / 1.5 / 1e3
    chk("pied par défaut, flexion des deux axes, trois tiges tendues : NRd,c recomposée à la main, cône au-delà de 100 % — "
        "NON VÉRIFIÉ (« Conforme » à 93,3 % avec l'aire entourante)",
        sum(1 for t in T if t > 1e-9) == 3 and pres(R.ck["cone"].Rd, NRd, 1e-9) and pres(R.ck["cone"].Ed, sum(T), 1e-12)
        and R.ck["cone"].eta > 1 and not R.verified, f"{T} {R.ck['cone'].Rd} / {NRd} ; {R.ck['cone'].eta}")
    rnd, faux, sup = random.Random(5), [], []
    for _ in range(12):
        hef, w = rnd.choice([100, 140, 200, 300]), rnd.choice([200, 300, 400])
        g = [(x, y) for x in (-w / 2, w / 2) for y in (-w, 0, w)]
        k = rnd.sample(g, rnd.randint(1, 6))
        bc, lc = w + rnd.choice([200, 600, 1500]), 2 * w + rnd.choice([200, 600, 1500])
        c = CP.cone_beton(hef, 30, True, [p[0] for p in k], [p[1] for p in k], bc, lc, 0, 0, 1.5)
        if not pres(c["Ac"], aire_comptee([p[0] for p in k], [p[1] for p in k], 3 * hef, bc, lc), 1e-9):
            faux.append((hef, w, k, c["Ac"]))
        seules = sum(CP.cone_beton(hef, 30, True, [p[0]], [p[1]], bc, lc, 0, 0, 1.5)["Ac"] for p in k)
        sup += [k] if c["Ac"] > seules + 1e-6 else []
    chk("douze groupes au hasard, massif étroit ou large : l'aire du moteur est celle qu'on compte maille par maille, jamais plus "
        "que la somme des cônes séparés", not faux and not sup, f"{faux[:2]} {sup[:1]}")
    # à l'entraxe critique ou au-delà, plus de groupe : la somme ne dit rien de la tige la plus tendue
    P = complet(perim=EN.PERIM_TOUT, tp_u=40, a_w=10, hef=125, bc_u=2500, lc_u=2500, hc_u=1000, N_Ed=50, Mx_Ed=30, My_Ed=20, **NU)
    c, N1 = P.ck["cone"], 7.7 * math.sqrt(30) * 125 ** 1.5 / 1.5 / 1e3
    chk("hef = 125, tiges à 400 mm pour scr,N = 375 : la tige la plus tendue, 41,9 kN, est jugée dans son propre cône, 39,3 kN — NON "
        "VÉRIFIÉ (« Conforme » à 94,7 % en jugeant la somme des trois)",
        pres(c.Ed, max(t["T"] for t in P.tiges), 1e-12) and pres(c.Rd, N1, 1e-9) and pres(c.eta, 1.0655, 1e-3) and not P.verified
        and "Cônes séparés, tige (x −200, y −200) = 41,9 kN" in c.vals, f"{c.Ed} / {c.Rd} ; {P.statut}")
    rnd, fautes, vus = random.Random(23), [], {0: 0, 1: 0, 2: 0, 3: 0}
    with rapide():
        for _ in range(60):
            v = dict(NU, perim=EN.PERIM_TOUT, tp_u=30, a_w=10, d_h=60, hc_u=1000, hef=rnd.choice([100, 120, 140, 160, 200]),
                     bc_u=rnd.choice([700, 2000]), lc_u=rnd.choice([700, 2000]), w_x=rnd.choice([300, 400]), w_y=400, N_Ed=rnd.choice([-60, -20, 0, 50]),
                     Mx_Ed=rnd.choice([0, 10, 20, 30]), My_Ed=rnd.choice([0, 5, 10, 20]))
            R = complet(**v)
            if R.eq_ok and R.ck["cone"].active:
                q, n = taux_cone(R)
                vus[n] += 1
                fautes += [] if pres(R.ck["cone"].eta, q, 1e-9) else [(v, R.ck["cone"].eta, q)]
    chk("soixante pieds au hasard, cônes séparés, par paires ou d'un seul tenant : le taux du moteur est celui du groupe le plus sollicité, "
        "recompté à part", not fautes and vus[0] >= 5 and vus[1] >= 5 and vus[2] >= 1, f"{vus} ; {len(fautes)} : {fautes[:1]}")


# =====================================================================================================================
def ch_levier():
    """À la main (HEA 300, platine 500 × 500 × 14 S355, 4 M24 8.8 à (±200 ; ±200), cordon de 8, N = 50, Mx = 79 kNm) : deux tiges
    tirent à m = 55 − 0,8·8·√2 = 45,95 mm de l'aile ; Σleff,1 = 2 × 0,25·300 = 150 mm, Mpl,1 = 150·14²·355/4 = 2,609 kNm. Sans
    s'appuyer au-delà des tiges, la platine tient 2·Mpl,1/m = 113,6 kN pour deux tiges, 56,8 chacune ; elles tirent 104 kN :
    l'équilibre demande une force de levier, que le cône et l'arrachement, jugés sous T, ne voyaient pas (« Conforme » 99,9 %
    pour 1,42 au moins). Tableau 6.2, mode 1 avec levier : 4·Mpl,1/m = 227,1 kN, 113,6 par tige."""
    print("\n=== levier : béton d'ancrage dans le verdict, la platine tient sans s'appuyer au-delà des tiges ===")
    commun = dict(NU, tp_u=14, My_Ed=0, bc_u=2500, lc_u=2500, hc_u=1000, d_h=50, w_x=400)
    etats = [dict(commun, w_y=400, hef=300, N_Ed=50, Mx_Ed=79, ancr="M24"), dict(commun, w_y=410, hef=250, N_Ed=-80, Mx_Ed=47, ancr="M20"),
             dict(commun, w_y=400, hef=300, N_Ed=0, Mx_Ed=69, ancr="M24")]
    C, S = [complet(perim=EN.PERIM_TOUT, **v) for v in etats], [complet(perim=EN.PERIM_EC3, **v) for v in etats]
    chk("platine de 14, périmètre EC3 + EC2-4 : les trois états dont l'équilibre demande le levier (« Conforme » de 95 à 99,9 %) "
        "sont refusés par le tronçon en T", all(not R.verified and R.ck["pt"].eta > 1.5 for R in C),
        str([(R.statut, R.ck["pt"].eta) for R in C]))
    m, Mpl = 55 - 0.8 * 8 * S2, 150 * 14 ** 2 * 355 / 4
    chk("la tige porte Mpl,1/m = 56,8 kN sans levier au périmètre EC3 + EC2-4 ; 2·Mpl,1/m = 113,6 kN avec (Tableau 6.2, mode 1) au "
        "périmètre EC3, inchangé ; la raideur suit : E·As/Lb, puis 0,8 fois",
        pres(C[0].ck["pt"].Rd, Mpl / m / 1e3, 1e-9) and pres(S[0].ck["pt"].Rd, 2 * Mpl / m / 1e3, 1e-9)
        and pres(C[0].k_b, 210000 * 353 / C[0].Lb, 1e-12) and pres(S[0].k_b, 0.8 * 210000 * 353 / S[0].Lb, 1e-12)
        and pres(Mpl / m / 1e3, 56.78, 1e-3), f"{C[0].ck['pt'].Rd} {S[0].ck['pt'].Rd}")
    T = C[0].tiges[0]["T"] * 1e3
    chk("l'épaisseur requise suit la même règle : tT = √(2·ΣT·m/(Σleff,1·fy)), 19,2 mm",
        pres(C[0].plaque["t_T"], math.sqrt(2 * 2 * T * m / (150 * 345)), 2e-3) and C[0].ck["tpq"].ok is False, str(C[0].plaque["t_T"]))
    n, fautes = 0, []
    with rapide():
        for v in tirages_complet(260, 57):
            R = complet(perim=EN.PERIM_TOUT, **v)
            if not R.verified or not any(t["T"] > 1e-6 for t in R.tiges):
                continue
            n += 1
            q = max(coupe([(t["x"], t["y"], t["T"] * 1e3, t["classe"]) for t in R.tiges], (-R.dims["b"] / 2, -R.dims["h"] / 2,
                          R.dims["b"] / 2, R.dims["h"] / 2), R.u.bp_u, R.u.lp_u, R.u.tp_u, R.fy_p, 0.8 * R.u.a_w * S2, R.Ft_anc)[0],
                    max(sum(R.tiges[k]["T"] for k in r["idx"]) * 1e3 * r["m"] / (2 * r["Mpl1"]) for r in R.rangees))
            fautes += [(round(q, 3), v)] if q > 1 + 1e-6 else []
    chk("tout pied « vérifié » au périmètre EC3 + EC2-4 : ΣT·m ≤ 2·Mpl,1 dans chaque rangée, et la platine coupée au nu du poteau "
        "tient sans appui au-delà des tiges", n >= 80 and not fautes, f"{n} vérifiés ; {len(fautes)} en faute : {fautes[:2]}")


# =====================================================================================================================
def ch_massif():
    """À la main (4 M24 à (±200 ; ±200), massif 2 000 × 2 000 × 200 C30/37 fissuré, N = 0, Mx = 40) : dans 200 mm de béton, avec 50
    dessous, hef vaut au plus 150 : N⁰Rk,c = 7,7·√30·150^1,5 = 77,5 kN, Ac,N/A⁰c,N = (400 + 450)·450/450² = 1,889, NRd,c =
    77,5·1,889/1,5 = 97,6 kN pour une traction de plus de 100 kN : le pied ne tient pas. hef = 300 y donnait 211,0 kN et
    « Conforme »."""
    print("\n=== massif : hef se mesure dans le béton ===")
    dalle = dict(NU, tp_u=30, a_w=10, d_h=60, bc_u=2000, lc_u=2000, N_Ed=0, Mx_Ed=40, My_Ed=0)
    crosse = dict(NU, typ_a=EN.TYPE_CROSSE, classe_boulon="4.6", tp_u=25, N_Ed=100, Mx_Ed=40, My_Ed=0)
    ids = lambda R: [a.id for a in R.alerts if a.id.startswith("hef")]  # noqa: E731
    refus = {(p, t): complet(**dict(dalle, perim=p, typ_a=t, classe_boulon="4.6", hef=300, hc_u=200))
             for p in (EN.PERIM_TOUT, EN.PERIM_EC3) for t in (EN.TYPE_TETE, EN.TYPE_CROSSE, EN.TYPE_ETA)}
    chk("hef = 300 dans un massif de 200 : refus nommé, dans les deux périmètres, pour les trois types de tige",
        all("hef_hc" in R.bloquant and not R.verified and "NON VÉRIFIÉ" in R.statut for R in refus.values()),
        str({k: (R.statut, ids(R)) for k, R in refus.items()}))
    A, B = complet(perim=EN.PERIM_TOUT, hef=300, hc_u=200, **dalle), complet(hef=500, hc_u=200, **crosse)
    chk("les deux états du constat (« Conforme » à 49,4 et 65,0 %) sont refusés", not A.verified and not B.verified
        and "hef_hc" in A.bloquant and "hef_hc" in B.bloquant, f"{A.statut} ; {B.statut}")
    C, D = complet(perim=EN.PERIM_TOUT, hef=150, hc_u=200, **dalle), complet(hef=150, hc_u=200, **crosse)
    NRd = 7.7 * math.sqrt(30) * 150 ** 1.5 * (850 * 450 / 450 ** 2) / 1.5 / 1e3
    chk("avec les 150 mm qui tiennent dans la dalle : cône NRd,c = 97,6 kN, dépassé (premier état) ; adhérence de la crosse "
        "dépassée (second)", pres(C.ck["cone"].Rd, NRd, 1e-9) and pres(NRd, 97.57, 1e-3) and C.ck["cone"].ok is False
        and not C.verified and ids(C) == [] and D.ck["pull"].ok is False, f"{C.ck['cone'].Rd} {C.ck['cone'].eta} {D.ck['pull'].eta}")
    from beton.bibliotheque.enrobage import CONTRE_SOL
    k1 = {c: v for c, _t, v in CONTRE_SOL}["prepare"]
    E = {hc: complet(hef=300, hc_u=hc, **dalle) for hc in (300, 300.5, 339, 340, 600)}
    chk("bornes : hc = hef refusé ; moins de 40 mm dessous, un avis (« Conforme, attention »), sans toucher au verdict ; 40 mm : "
        "rien. 40 mm est k1 de la bibliothèque des enrobages",
        [ids(E[h]) for h in (300, 300.5, 339, 340, 600)] == [["hef_hc"], ["hef_enr"], ["hef_enr"], [], []] and k1 == MC.ENROBAGE_FOND == 40
        and E[339].verified and E[339].reserve and E[340].verified and not E[300].verified, str({h: ids(R) for h, R in E.items()}))
    M = manuel(hef=300, hc_u=200)
    chk("calcul manuel : le béton d'ancrage n'y est pas jugé, aucun mot", ids(M) == [])


# =====================================================================================================================
def torseur(R):
    """(N, Mx, My) en kN et kNm que le contact et les tiges de la SOLUTION équilibrent, et les cisaillements par tige."""
    return ([R.C - sum(t["T"] for t in R.tiges), (R.C * R.yC - sum(t["T"] * t["y"] for t in R.tiges)) / 1e3,
             (R.C * R.xC - sum(t["T"] * t["x"] for t in R.tiges)) / 1e3], sorted((t["x"], t["y"], t["V_en"]) for t in R.tiges))


def ch_axe():
    """À la main : N = 400 kN posé à yN = 150 mm avec Mx = 20 kNm vaut, à l'axe, Mx = 20 + 400·0,150 = 80 kNm ; Vy = 50 kN posé à
    xN = 100 mm avec N = 200, My = 10 : My = 10 + 200·0,1 = 30 kNm et T = 50·0,1 = 5 kNm."""
    print("\n=== axe : changer de mode ou rouvrir une note ne perd pas N·e ===")
    import json
    from api_web import assemblages as A
    from api_web.commun import Info

    def ecran(**v):
        e = A.nouvel_etat()
        assert A.modifier(e, ["type"], "platine_beton") is None
        e["assemblages"][0]["values"].update(dict(hef=400.0, d_h=60.0, bc_u=1500.0, lc_u=1500.0, hc_u=1000.0, **v))
        return e

    def bascule(e):
        return A.modifier(e, ["v", "mode"], EN.MODE_COMPLET)

    def calcul(e):
        return A.moteur(A.CONFIGS["platine_beton"], A._actif(e)["values"])
    e = ecran(N_Ed=400.0, Mx_Ed=20.0, My_Ed=0.0, Vx_Ed=0.0, Vy_Ed=0.0, yN=150.0)
    avant, vu = calcul(e), bascule(e)
    u, apres = A._actif(e)["values"], calcul(e)
    chk("N = 400 kN à yN = 150, Mx = 20 : Manuel → Complet garde les 80 kNm à l'axe (20 avant) ; xN et yN à zéro ; l'écran le dit "
        "sans l'alarme d'un refus",
        pres(torseur(avant)[0][1], 80, 1e-6) and pres(torseur(apres)[0][1], 80, 1e-6) and u["Mx_Ed"] == 80 and not u["xN"] and not u["yN"]
        and isinstance(vu, Info) and "Mx = 80 kNm" in vu and "axe" not in [a.id for a in apres.alerts], f"{torseur(apres)} ; {vu!r}")
    droit = ecran(N_Ed=400.0, Mx_Ed=20.0)
    chk("efforts posés à l'axe : bascule muette, efforts inchangés", bascule(droit) is None
        and [A._actif(droit)["values"][k] for k in ("Mx_Ed", "My_Ed", "T_Ed")] == [20, 30, 0])
    # une note enregistrée en vérification complète avec son point d'application (avant le 24/12/2026)
    v = dict(A._actif(ecran(N_Ed=200.0, Mx_Ed=0.0, My_Ed=10.0, Vy_Ed=50.0, xN=100.0))["values"], mode=EN.MODE_COMPLET)
    n1 = A.normaliser({"assemblages": [{"type": "platine_beton", "values": v}], "actif": 0})
    n2 = A.normaliser(json.loads(json.dumps(n1)))
    u1, u2 = A._actif(n1)["values"], A._actif(n2)["values"]
    R1, R2 = calcul(n1), calcul(n2)
    chk("note relue : My = 10 + 200·0,1 = 30 kNm, T = 50·0,1 = 5 kNm, le point à zéro, dit une fois (l'avis « axe ») ; relue encore : "
        "rien ne bouge, plus d'avis",
        (u1["My_Ed"], u1["T_Ed"], u1["xN"], u1["yN"]) == (30, 5, 0, 0) and [a.why for a in R1.alerts if a.id == "axe"]
        == ["posés au point (100 ; 0) mm dans le calcul manuel"] and {k: x for k, x in u2.items() if k != "axe_N"}
        == {k: x for k, x in u1.items() if k != "axe_N"} and not [a for a in R2.alerts if a.id == "axe"], f"{u1['My_Ed']} {u1['T_Ed']}")
    vide = EN.charger_json(dict(v, Mx_Ed=None))
    chk("un effort laissé vide dans la note n'est pas pris pour 0 : l'écran le demande d'abord, le point est gardé",
        vide["xN"] == 100 and vide["Mx_Ed"] is None and [k for k, _m in A.saisies_refusees(A.CONFIGS["platine_beton"], A.valeurs_normales(
            A.CONFIGS["platine_beton"], dict(v, Mx_Ed=None)))] == ["Mx_Ed"])
    rnd, fautes = random.Random(3), []
    with rapide():
        for _ in range(50):
            s = dict(N_Ed=rnd.choice([100.0, 250.0, 400.0]), Mx_Ed=rnd.choice([0.0, 20.0, -30.0]), My_Ed=rnd.choice([0.0, 15.0]),
                     Vx_Ed=rnd.choice([0.0, 30.0]), Vy_Ed=rnd.choice([0.0, -40.0]), T_Ed=rnd.choice([0.0, 4.0]),
                     xN=rnd.choice([0.0, 35.0, -80.0]), yN=rnd.choice([0.0, 60.0, -120.0]))
            e = ecran(**s)
            note = {"assemblages": [{"type": "platine_beton", "values": dict(A._actif(e)["values"], mode=EN.MODE_COMPLET)}], "actif": 0}
            a = torseur(calcul(e))
            bascule(e)
            for b in (torseur(calcul(e)), torseur(calcul(A.normaliser(note))), torseur(MC.compute(note["assemblages"][0]["values"]))):
                if any(abs(p - q) > 1e-4 * max(100, abs(p)) for p, q in zip(a[0], b[0])) or \
                        any(abs(p[2] - q[2]) > 1e-9 * max(1, p[2]) for p, q in zip(a[1], b[1])):
                    fautes.append((s, a, b))
    chk("50 états, point d'application au hasard : le torseur que la platine équilibre et le cisaillement de chaque tige sont les mêmes "
        "avant et après la bascule, après relecture, et par le moteur seul", not fautes, f"{len(fautes)} : {fautes[:1]}")


# =====================================================================================================================
def aire_I(P, bp, lp, c):
    """Aeff d'un profilé en I (EN 1993-1-8 § 6.2.5) : les ailes et l'âme élargies de c, coupées par la platine."""
    hi = P["h"] / 2 - P["tf"]
    aile = min(bp, P["b"] + 2 * c) * (min(lp / 2, P["h"] / 2 + c) - max(0.0, hi - c))
    return 2 * (aile + min(bp, P["tw"] + 2 * c) * max(0.0, hi - c))


def ch_ame():
    """À la main (IPE 400, platine 300 × 580 × 25 S355, N = 1 200 kN, « Toute la platine ») : p = 1 200 000/(300·580) = 6,90 MPa ; de
    l'âme au bord, L = (300 − 8,6)/2 = 145,7 mm, mEd = p·L²/2 = 73,2 kNm/m pour mRd = 25²·345/6 = 35,9 : 2,04 (« Conforme » 88,3 %
    sur le seul débord des ailes). IPE 600, 420 × 700 × 30, C20/25, massif 420 × 700, N = 2 100 : c = 117 mm, Aeff = 2 370 cm², NRd =
    7,56·237 000 = 1 790 kN : 1,17 (« Conforme » 84,3 %)."""
    print("\n=== ame : appui sur toute la platine, l'âme porte sa part de pression ===")
    plein = dict(NU, appui=EN.APPUI_PLEIN, Mx_Ed=0, My_Ed=0, hef=400, d_h=60)
    a = dict(plein, bp_u=300, lp_u=580, tp_u=25, ancr="M20", bc_u=1500, lc_u=1500, hc_u=1000, N_Ed=1200)
    A = manuel(elems=[element("IPE 400")], tiges=carre(220, 500), **a)
    B = manuel(elems=[element("IPE 400", rot=90)], tiges=carre(500, 220), **dict(a, bp_u=580, lp_u=300))
    m = 1.2e6 / (300 * 580) * 145.7 ** 2 / 2
    chk("IPE 400 : la bande de l'âme, console de 145,7 mm, gouverne : mEd = 73,2 kNm/m pour 35,9 — 203,7 %, refusée ; tourné d'un quart "
        "de tour, le même taux", all(R.console["nom"].startswith("élément 1 âme") and pres(R.console["L"], 145.7, 1e-9)
                                     and pres(R.ck["pc"].Ed, m / 1e3, 1e-4) and pres(R.ck["pc"].eta, m / (625 * 345 / 6), 1e-4)
                                     and not R.verified for R in (A, B)) and pres(m / 1e3, 73.2, 1e-3), f"{A.console} {B.console}")
    chk("… et l'épaisseur requise le dit : tc = √(6·mEd/fy) = 35,7 mm", pres(A.plaque["t_c"], math.sqrt(6 * m / 345), 2e-3), str(A.plaque))
    P6 = find(DB["profils"], "IPE 600")
    b = dict(plein, bp_u=420, lp_u=700, tp_u=30, beton="C20/25", bc_u=420, lc_u=700, hc_u=600)
    C = manuel(elems=[element("IPE 600")], tiges=carre(320, 620), N_Ed=2100, **b)
    fjd = 2 / 3 * 0.85 * 20 / 1.5
    NRd = fjd * aire_I(P6, 420, 700, 30 * math.sqrt(345 / (3 * fjd))) / 1e3
    chk("IPE 600 sur massif de la taille de la platine : N = 2 100 kN pour fjd·Aeff = 1 790 kN (bande c), contrôle gardé avec « Toute la "
        "platine » : 117,3 % ; jamais « Conforme »", C.ck["ncp"].active and pres(C.ck["ncp"].Rd, NRd, 1e-6) and pres(NRd, 1790, 1e-3)
        and C.ck["ncp"].ok is False and not C.verified, f"{C.ck['ncp'].Rd} / {NRd} ; {C.statut}")
    # deux profilés sur une platine : chaque âme a ses deux faces
    D = manuel(elems=[element("IPE 300", x=-200), element("IPE 300", x=200)], tiges=carre(700, 400), bp_u=800, lp_u=500, tp_u=30, N_Ed=500, **{
        k: v for k, v in plein.items()})
    chk("deux profilés en I : quatre faces d'âme", sorted(s["nom"] for s in D.sources if "âme" in s["nom"]) ==
        [f"élément {i} âme {s}x" for i in (1, 2) for s in ("+", "−")], str([s["nom"] for s in D.sources if "âme" in s["nom"]]))
    rnd, fautes, bande, n = random.Random(17), [], [], 0
    with rapide():
        for _ in range(80):
            prof = rnd.choice(["IPE 300", "IPE 400", "IPE 600", "HEA 300", "HEB 260"])
            P = find(DB["profils"], prof)
            bp, lp = 10 * math.ceil(P["b"] / 10) + rnd.choice([100, 160, 200]), 10 * math.ceil(P["h"] / 10) + rnd.choice([100, 160, 200])
            v = dict(plein, bp_u=bp, lp_u=lp, tp_u=rnd.choice([15, 20, 30, 40, 50]), beton=rnd.choice(["C20/25", "C30/37"]), bc_u=bp, lc_u=lp,
                     hc_u=600, elems=[element(prof)], tiges=carre(bp - 90, lp - 90), ancr="M20", crit=rnd.choice([EN.CRIT_EC3, EN.CRIT_ELAS]),
                     N_Ed=rnd.choice([0.4, 0.6, 0.8, 0.95, 1.1]) * 7 * bp * lp / 1e3)
            R = manuel(**v)
            NRd = R.fjd * aire_I(P, bp, lp, v["tp_u"] * math.sqrt(R.fy_p / (3 * R.fjd))) / 1e3
            if R.verified and not R.a_verifier:
                n += 1
                fautes += [(prof, v, NRd)] if v["N_Ed"] > NRd * (1 + 1e-9) else []
            # avec la bande c rien ne change : une bande longue de c sous p demande p·c²/2 = (p/fjd)·tp²·fy/6, elle tient tant que p ≤ fjd
            w = dict(v, appui=EN.APPUI_EC3, Mx_Ed=rnd.choice([0, 0, 30]), My_Ed=rnd.choice([0, 0, 20]))
            R = manuel(**w)
            if R.eq_ok and (any("âme" in s["nom"] for s in R.sources) or R.ck["pc"].eta > R.pmax / R.fjd * (1 + 1e-6)):
                bande.append((prof, w, R.console, R.pmax / R.fjd))
    chk("N seul au hasard, « Toute la platine » : l'écran n'accepte jamais plus que fjd·Aeff de la bande c", n >= 8 and not fautes,
        f"{n} conformes ; {fautes[:1]}")
    chk("bande c (EN 1993-1-8), inchangée : aucune bande ne demande plus que p max/fjd, tenue par définition de c tant que p ≤ fjd", not bande,
        f"{len(bande)} : {bande[:1]}")


# =====================================================================================================================
def console_comptee(R, pas=0.5):
    """Le plus grand moment par mm au nu des quatre faces du poteau, compté tranche par tranche le long de la face : la pression de la platine
    rigide (linéaire) sur les trois parois du profilé élargies de c et coupées par la platine, son bras jusqu'à la face ; la longueur est
    celle des tranches qui appuient."""
    u, d, c = R.u, R.dims, R.c
    b, h, tw, tf = d["b"] / 2, d["h"] / 2, d["tw"] / 2, d["tf"]
    bandes = [(-b, h - tf, b, h), (-b, -h, b, -h + tf), (-tw, -h + tf, tw, h - tf)]
    bandes = [(max(x0 - c, -u.bp_u / 2), max(y0 - c, -u.lp_u / 2), min(x1 + c, u.bp_u / 2), min(y1 + c, u.lp_u / 2)) for x0, y0, x1, y1 in bandes]
    a, bx, by = R.axe
    pire = 0.0
    for nx, ny, dist, fond, demi in ((1, 0, b, u.bp_u / 2, u.lp_u / 2), (-1, 0, b, u.bp_u / 2, u.lp_u / 2), (0, 1, h, u.lp_u / 2, u.bp_u / 2),
                                     (0, -1, h, u.lp_u / 2, u.bp_u / 2)):
        M = L = 0.0
        for i in range(int(2 * demi / pas)):
            s = -demi + (i + 0.5) * pas
            p0, k = (a + bx * nx * dist + by * s, bx * nx) if nx else (a + bx * s + by * ny * dist, by * ny)          # p = kc·(p0 + k·e)
            bouts, fin, appuie = [], 0.0, False
            for x0, y0, x1, y1 in bandes:
                if (y0 < s < y1) if nx else (x0 < s < x1):
                    bouts.append(sorted((nx * v if nx else ny * v) - dist for v in ((x0, x1) if nx else (y0, y1))))
            for e0, e1 in sorted(bouts):
                e0, fin, e1 = max(e0, fin), max(fin, e1), e1
                if p0 + k * e0 < 0 < p0 + k * e1:
                    e0 = -p0 / k
                elif p0 + k * e1 < 0 < p0 + k * e0:
                    e1 = -p0 / k
                if e1 > e0 and p0 + k * (e0 + e1) / 2 > 0:
                    M, appuie = M + R.k_c * (p0 * (e1 ** 2 - e0 ** 2) / 2 + k * (e1 ** 3 - e0 ** 3) / 3) * pas, True
            L += pas if appuie else 0.0
        pire = max(pire, M / L if L else 0.0)
    return pire


def ch_console():
    """À la main (IPE 200, platine de 40 S355, massif large, fjd = 34 MPa) : c = 40·√(345/102) = 73,6 mm, plus que les (100 − 5,6)/2 =
    47,2 mm qui séparent l'âme de l'about : la bande de l'âme dépasse aussi l'about, derrière celles des ailes. Au nu x = b/2 la platine
    appuie sur toute sa hauteur, une fois ; la somme des étendues la comptait presque deux fois, et le moment par mm était trop petit."""
    print("\n=== console : la longueur pressée au nu du poteau ne se compte qu'une fois ===")
    commun = dict(NU, bp_u=300, lp_u=400, w_x=200, w_y=300, ancr="M20", bc_u=2000, lc_u=2000, hc_u=1000, hef=400, d_h=60)
    for v in (dict(profil_c="IPE 200", tp_u=40, N_Ed=300, Mx_Ed=0, My_Ed=20), dict(profil_c="IPE 200", tp_u=30, N_Ed=600, Mx_Ed=5, My_Ed=25),
              dict(profil_c="HEA 300", tp_u=25, bp_u=500, lp_u=500, w_x=400, w_y=400, N_Ed=400, Mx_Ed=20, My_Ed=60)):
        R = complet(**dict(commun, **v))
        m = console_comptee(R)
        chk(f"{v['profil_c']}, platine de {v['tp_u']}, N = {v['N_Ed']}, My = {v['My_Ed']} : mEd = {R.ck['pc'].Ed:.2f} kNm/m, celui qu'on compte tranche "
            "par tranche" + (" (la bande de l'âme dépasse l'about)" if R.c > (R.dims["b"] - R.dims["tw"]) / 2 else ""),
            pres(R.ck["pc"].Ed * 1e3, m, 4e-3), f"{R.ck['pc'].Ed} / {m / 1e3} ; c = {R.c}")


# =====================================================================================================================
def ch_scellee():
    """À la main (4 M24 8.8 scellées à (±200 ; ±200), hef = 160, τRk = 5 MPa en béton fissuré, 10 en non fissuré C20/25, N = −150) :
    scr,Np = 7,3·24·√10 = 554 mm, borné à 3·160 = 480 ; Ap,N/A⁰p,N = (400 + 480)²/480² = 3,361 ; N⁰Rk,p = π·24·160·5 = 60,3 kN,
    NRk,p = 202,7 kN (ψg,Np = 1), taux 150·1,5/202,7 = 1,110 — « Conforme » 93,3 % avec scr,Np tiré de la valeur fissurée (392 mm,
    Ap,N/A⁰p,N = 4). Exemple publié d'un logiciel d'ancrage : d = 16, τRk,ucr = 14 → scr,Np = 437 mm."""
    print("\n=== scellee : l'entraxe critique d'une tige scellée ===")
    f = CP.adherence_eta
    seul = f(16, 500, 7, [0], [0], 3000, 3000, 0, 0, 1.5, 14)
    chk("d = 16, τRk,ucr = 14 : scr,Np = 437 mm (exemple publié), pas 309 avec τRk = 7 en béton fissuré ; borné à 3·hef",
        pres(seul["scr"], 437.0, 1e-3) and f(16, 100, 7, [0], [0], 3000, 3000, 0, 0, 1.5, 14)["scr"] == 300, str(seul["scr"]))
    v = dict(NU, typ_a=EN.TYPE_ETA, perim=EN.PERIM_TOUT, tp_u=30, a_w=10, t_g=10, bc_u=2500, lc_u=2500, hc_u=1000, My_Ed=0, hef=160, eta_tau=5,
             ancr="M24", N_Ed=-150, Mx_Ed=0)
    A, B = complet(eta_tau_ucr=10, **v), complet(**v)
    NRk = math.pi * 24 * 160 * 5 * 880 ** 2 / 480 ** 2 / 1e3
    chk("l'état du constat : NRk,p = 202,7 kN, taux 1,110, refusé ; sans τRk,ucr, scr,Np = 3·hef, le même ici",
        all(pres(R.ck["pull"].Rd, NRk / 1.5, 1e-9) and pres(R.ck["pull"].eta, 1.1098, 1e-4) and not R.verified for R in (A, B))
        and (A.pull["scr_par"], B.pull["scr_par"]) == ("ucr", "3hef"), f"{A.ck['pull'].Rd} {B.ck['pull'].Rd} / {NRk / 1.5}")
    # à la main, béton NON fissuré (« Non »), τRk = 10 : c'est τRk,ucr, scr,Np = 7,3·24·√10 = 554 mm ; hef = 300 : N⁰Rk,p = 226,2 kN,
    # NRk,p = 226,2·(954/554)² = 670,7 kN, 400 kN de traction : 400·1,5/670,7 = 0,895 (1,271 et refusé avec 3·hef)
    s, w = 7.3 * 24 * math.sqrt(10), dict(v, fiss=EN.NON, eta_k1=11, hef=300, N_Ed=-400, eta_tau=10)
    N, D = complet(**w), complet(eta_tau_ucr=10, **w)
    chk("béton non fissuré : la τRk saisie est τRk,ucr, scr,Np = 554 mm, taux 0,895 — le même en la donnant deux fois",
        pres(N.ck["pull"].Rd, math.pi * 24 * 300 * 10 * ((400 + s) / s) ** 2 / 1.5 / 1e3, 1e-9) and pres(N.ck["pull"].eta, 0.895, 1e-3)
        and N.ck["pull"].eta == D.ck["pull"].eta and N.pull["scr_par"] == "nonf", f"{N.ck['pull'].eta} {N.pull['scr']}")
    I = [complet(eta_tau_ucr=t, **v) for t in (1, 4.9, 5, 10)]
    chk("τRk,ucr plus petite que la τRk du béton fissuré : refusée et nommée ; égale ou plus grande, non",
        [any(a.id == "eta_ucr" and a.block for a in R.alerts) for R in I] == [True, True, False, False] and not any(R.verified for R in I[:2])
        and not any(a.id == "eta_ucr" for a in N.alerts), str([R.statut for R in I]))
    lu = EN.charger_json({k: x for k, x in dict(EN.defaults(), mode=EN.MODE_COMPLET, **v).items() if k != "eta_tau_ucr"})
    chk("une note d'avant n'a pas τRk,ucr : elle se rouvre « non donnée », donc 3·hef ; le champ n'existe que pour une tige scellée en "
        "vérification complète", lu["eta_tau_ucr"] == 0 and EN.champ_visible(lu, "eta_tau_ucr")
        and not EN.champ_visible(dict(lu, typ_a=EN.TYPE_TETE), "eta_tau_ucr") and not EN.champ_visible(dict(lu, mode=EN.MODE_MANUEL), "eta_tau_ucr"))
    rnd, fautes, bas, n = random.Random(9), [], 0, 0
    with rapide():
        for w in tirages_complet(90, 71):
            tau = rnd.choice([3, 5, 7, 9])
            w = dict(w, typ_a=EN.TYPE_ETA, eta_tau=tau, hef=rnd.choice([150, 200, 300, 400]), perim=EN.PERIM_TOUT)
            w.update(rnd.choice([{}, dict(bc_u=w["bp_u"] + 200, lc_u=w["lp_u"] + 200)]))
            sans = complet(**w)
            if not sans.eq_ok or not sans.ck["pull"].active:
                continue
            n += 1
            bas += sans.pull["scr_par"] == "tau"
            for r in (1.0, 1.3, 1.6, 2.0, 3.0):
                b = complet(eta_tau_ucr=r * tau, **w)
                if sans.ck["pull"].eta < b.ck["pull"].eta * (1 - 1e-9):
                    fautes.append((r, w, sans.ck["pull"].eta, b.ck["pull"].eta))
    chk("sans τRk,ucr, le taux n'est jamais plus petit qu'avec une valeur saisie, de 1 à 3 fois τRk — les groupes aux tractions très "
        "inégales prennent la borne basse de scr,Np", n >= 60 and not fautes, f"{n}, dont {bas} à la borne basse ; {len(fautes)} : {fautes[:1]}")
    # pry-out, à la main (4 M20 à ±200, hef = 200, τRk = 5, 10 en non fissuré, loin des bords) : NRk,c = 7,7·√30·200^1,5·(1000/600)²
    # = 331,4 kN ; scr,Np = 7,3·20·√10 = 461,7, NRk,p = π·20·200·5·(861,7/461,7)² = 218,9 kN ; VRk,cp = 2·218,9 = 437,8 kN
    w = dict(v, hef=200, ancr="M20", N_Ed=0, Mx_Ed=1, Vy_Ed=200, bc_u=2000, lc_u=2000, hc_u=800)
    P, Q, T = complet(eta_tau_ucr=10, **w), complet(eta_tau_ucr=900, **dict(w, eta_tau=60)), complet(**dict(w, typ_a=EN.TYPE_TETE))
    s = 7.3 * 20 * math.sqrt(10)
    c, p = 7.7 * math.sqrt(30) * 200 ** 1.5 * (1000 / 600) ** 2 / 1e3, math.pi * 20 * 200 * 5 * ((400 + s) / s) ** 2 / 1e3
    chk("pry-out d'une tige scellée : VRk,cp = 2·min(331,4 ; 218,9) = 437,8 kN, taux 0,685 (662,7 kN et 0,453 avant, le cône seul) ; avec une "
        "adhérence très forte, et pour une tige à tête, le cône",
        pres(c, 331.4, 1e-3) and pres(p, 218.9, 1e-3) and pres(P.ck["pry"].Rd, 2 * p / 1.5, 1e-9) and pres(P.ck["pry"].eta, 0.685, 1e-3)
        and pres(Q.ck["pry"].Rd, 2 * c / 1.5, 1e-9) and pres(T.ck["pry"].Rd, 2 * c / 1.5, 1e-9)
        and "min(NRk,c ; NRk,p)" in P.ck["pry"].formula and "min(" not in T.ck["pry"].formula, f"{P.ck['pry'].Rd} {P.ck['pry'].eta} {c} {p}")


# =====================================================================================================================
def tirages_souleves(n, graine):
    """Des pieds arrachés avec un moment qui laisse les deux rangées tendues : N < 0, |Mx| < |N|·wy/2, l'axe y parfois en plus."""
    rnd = random.Random(graine)
    while n:
        prof = rnd.choice(["HEA 160", "HEA 200", "HEA 300", "HEB 300", "HEB 400", "IPE 300", "IPE 400"])
        P = find(DB["profils"], prof)
        bp, lp = 10 * math.ceil(P["b"] / 10) + rnd.choice([80, 160, 200]), 10 * math.ceil(P["h"] / 10) + rnd.choice([160, 200, 260])
        N = -rnd.choice([50, 100, 200, 300])
        wx, wy = bp - 100, lp - 100
        yield prof, dict(NU, bp_u=bp, lp_u=lp, tp_u=rnd.choice([15, 20, 25, 30]), ancr=rnd.choice(["M20", "M24", "M30"]), N_Ed=N,
                         Mx_Ed=rnd.uniform(-0.97, 0.97) * -N * wy / 2e3, My_Ed=rnd.choice([0, 0, rnd.uniform(-0.4, 0.4) * -N * wx / 2e3]),
                         **LARGE), wx, wy
        n -= 1


def ch_souleve():
    """À la main (HEB 400, platine 380 × 660 × 20, 4 M20 à (±140 ; ±265), N = −200 kN, Mx = −40 kNm) : la platine est décollée, les
    quatre tiges tirent : T = 200/4 ± 40/(2·0,53) = 50 ± 37,7 = 87,74 et 12,26 kN, 200 en tout. Le solveur s'arrêtait à 86,5 et 0 (173
    kN pour 200) : « équilibre introuvable », pied refusé, alors que Mx = −39 passait."""
    print("\n=== souleve : l'équilibre d'un pied soulevé avec un petit moment ===")
    v = dict(NU, bp_u=380, lp_u=660, tp_u=20, ancr="M20", hef=500, d_h=60, bc_u=2000, lc_u=2000, hc_u=1500, N_Ed=-200, My_Ed=0)
    fautes = []
    for Mx in (-40, 40):
        for R in (complet(profil_c="HEB 400", w_x=280, w_y=530, Mx_Ed=Mx, **v), manuel(elems=[element("HEB 400")], tiges=carre(280, 530), Mx_Ed=Mx, **v)):
            T = {t["y"] > 0: t["T"] for t in R.tiges}
            if not (R.eq_ok and "eq" not in R.bloquant and pres(T[Mx < 0], 50 + 40 / 1.06, 1e-9) and pres(T[Mx > 0], 50 - 40 / 1.06, 1e-9)):
                fautes.append((Mx, T, R.statut))
    A, B = (complet(profil_c="HEB 400", w_x=280, w_y=530, Mx_Ed=m, **v) for m in (-39, -40))
    chk("HEB 400, N = −200, Mx = ±40, dans les deux modes : T = 87,74 et 12,26 kN ; même statut qu'à −39", not fautes
        and A.statut == B.statut and B.verified, f"{fautes} {A.statut} / {B.statut}")
    n = tous = 0
    fautes = []
    with rapide():
        for prof, w, wx, wy in tirages_souleves(200, 8):
            for R in (complet(profil_c=prof, w_x=wx, w_y=wy, **w), manuel(elems=[element(prof)], tiges=carre(wx, wy), **w)):
                n += 1
                (N, Mx, My), _v = torseur(R)
                if not R.eq_ok or any(abs(a - b) > 1e-6 * max(1, abs(b)) for a, b in ((N, w["N_Ed"]), (Mx, w["Mx_Ed"]), (My, w["My_Ed"]))):
                    fautes.append((prof, w, R.eq_ok, N, Mx, My))
                    continue
                # platine décollée partout : la répartition linéaire d'une grille de quatre tiges
                if not R.contact:
                    tous += 1
                    for t in R.tiges:
                        T = -w["N_Ed"] / 4 - (w["Mx_Ed"] / t["y"] + w["My_Ed"] / t["x"]) * 1e3 / 4
                        fautes += [(prof, w, t["T"], T)] if abs(t["T"] - T) > 1e-6 * abs(w["N_Ed"]) else []
    chk("200 pieds arrachés au hasard, dans les deux modes : un équilibre à chaque fois, contact et tiges rendent N, Mx et My à 1e-6 ; "
        "décollés, T = |N|/4 ± M/(2·w)", not fautes and tous >= 40, f"{n}, dont {tous} décollés ; {len(fautes)} : {fautes[:1]}")
    vide = EQ.elastique([(-100, -100, 100, 100)], [], 90.0, 2.6e5, 1e5, 2e7, 0.0)
    ligne = EQ.elastique([(-100, -100, 100, 100)], [(0.0, 0.0)], 90.0, 2.6e5, -1e5, 5e7, 0.0)
    chk("sans tige et résultante hors de l'appui (e = 200 mm pour 100) : aucun équilibre, dit et vite ; une tige à l'axe et un "
        "moment : l'appui fait le couple", not vide["ok"] and vide["iter"] < 60 and ligne["ok"] and pres(ligne["T"][0] - ligne["C"], 1e5, 1e-6),
        f"{vide['iter']} ; {ligne['ok']} {ligne['T']} {ligne['C']}")


# =====================================================================================================================
def ch_deux_cotes():
    """À la main (défaut : quatre tiges à (±200 ; ±200), FT,Rd = 176,0 kN par tige, N = −400 kN, Mx = 5 kNm) : la rangée la plus
    chargée porte 400/2 + 5/0,4 = 212,5 kN pour 352,0 : 0,604. Au plus grand moment, elle est à 352,0 et l'autre à 400 − 352 = 48 :
    M,Rd = (352 − 48)·0,2 = 60,8 kNm (0 avant : « > 999 % », « aucune épaisseur ne suffit »). Tableau 6.7, deux côtés tendus."""
    print("\n=== deux_cotes : niveau 1, les tiges des deux côtés tendues ===")
    d = dict(NU, My_Ed=0)
    A = complet(N_Ed=-400, Mx_Ed=5, **d)
    F = A.FtRd[0] / 1e3
    M = (2 * F - (400 - 2 * F)) * 0.2
    P = A.plaque
    tS = math.sqrt(4 * 212.5e3 * (55 - 0.8 * 8 * S2) / ((300 + 2 * (55 - 0.8 * 8 * S2)) * 345))
    chk("N = −400, Mx = 5 : Mx,Rd = (352 − 48)·0,2 = 60,8 kNm, tiges à 0,604, 13,5 mm pour le niveau 1 et le tronçon en T, 17,0 mm pour "
        "la section au nu des tiges de coin ; pied vérifié",
        pres(A.MRd1["x+"], M, 1e-9) and pres(M, 60.8, 2e-3) and pres(A.ck["pt"].eta, 212.5 / (2 * F), 1e-9) and pres(A.ck["pt"].eta, 0.604, 1e-3)
        and pres(max(P["t_M"], P["t_T"], P["t_c"], P["t_N"]), 13.5, 5e-3) and pres(P["t_req"], tS, 1e-3) and pres(tS, 17.0, 2e-3) and A.verified
        and A.branche1["x+"] == EQ.DEUX_COTES, f"{A.MRd1} {A.eta_max} {P} {tS}")
    s = lambda N, Mx: complet(N_Ed=N, Mx_Ed=Mx, **d)  # noqa: E731
    t = {(N, Mx): s(N, Mx) for N, Mx in ((-351, 5), (-353, 5), (-400, 0), (-400, 0.01), (-350, 0), (-350, 0.01))}
    chk("pas de saut : du taux entre N = −351 et −353, ni entre Mx = 0 et 0,01 ; de l'épaisseur requise non plus (12,3 → 24,9 mm avant)",
        abs(t[-351, 5].eta_max - t[-353, 5].eta_max) < 0.005 and all(abs(t[N, 0].eta_max - t[N, 0.01].eta_max) < 1e-3
                                                                    and abs(t[N, 0].plaque["t_req"] - t[N, 0.01].plaque["t_req"]) < 0.05
                                                                    for N in (-400, -350)), str({k: (R.eta_max, R.plaque["t_req"]) for k, R in t.items()}))
    rnd, haut, bas, sauts = random.Random(23), [], [], []
    for _ in range(300):
        n = rnd.choice([2, 3, 4])
        w = rnd.choice([200, 300, 420, 600])
        ys = [-w / 2 + k * w / (n - 1) for k in range(n)]
        tiges = [(x, y) for x in (-150, 150) for y in ys]
        par_rang = {y: rnd.choice([80e3, 120e3, 176e3]) for y in ys} if rnd.random() < 0.4 else dict.fromkeys(ys, rnd.choice([80e3, 120e3, 176e3]))
        Ft = [par_rang[y] for _x, y in tiges]
        rects = [(-150, w / 2 - 80, 150, w / 2 - 20), (-150, 20 - w / 2, 150, 80 - w / 2)]
        zC, FC = w / 2 - 50, 20 * 300 * 60
        S, q = sum(Ft), rnd.random() * 1.05
        M1, br = EQ.capacite_niveau1((0, 1), zC, FC, tiges, Ft, -q * S)
        p2 = EQ.capacite_direction(rects, tiges, Ft, -q * S, 20.0, 0.0)
        M2 = max(0.0, p2["Mx"]) if p2 else 0.0
        if M1 > M2 * (1 + 1e-6) + 1.0:
            haut.append((q, n, w, M1 / 1e6, M2 / 1e6))
        if len(set(Ft)) == 1 and (M1 <= 0) != (q >= 1 - 1e-12):
            bas.append((q, n, w, M1 / 1e6, br))
        dM = EQ.capacite_niveau1((0, 1), zC, FC, tiges, Ft, -q * S - 10.0)[0] - M1
        if abs(dM) > 10.0 * (zC + w / 2) + 1.0 and 0 < q < 1 - 1e-6:
            sauts.append((q, n, w, dM))
    chk("300 grilles de deux à quatre rangées, arrachement de 0 à 105 % de la somme des tiges : le niveau 1 ne dépasse jamais le domaine "
        "exact ; il ne tombe à 0 que quand toutes les tiges ne suffisent plus ; il ne saute pas (10 N de plus : moins de 10 N·bras)",
        not haut and not bas and not sauts, f"{haut[:2]} {bas[:2]} {sauts[:2]}")


# =====================================================================================================================
def ch_groupe():
    """À la main (HEB 600, platine 600 × 820 × 20 S355, trois M30 devant l'aile à −80, 0 et 80, N = 500 kN, Mx = 361 kNm) : m = 45,95,
    ex = 55, a = m + 0,3125·ex = 63,1 mm. Les trois tiges plient ensemble la platine le long de l'aile : deux demi-motifs de rive et les
    entraxes, Σleff = 2·63,1 + (80 + 80)/2 = 206,3 mm, FT,Rd = 2·206,3·20²·345/(4·45,95) = 309,8 kN pour 352 : refusé (« Conforme » 99,6 %
    avec 3·(63,1 + 20) = 249 mm). Tout mécanisme borne la résistance par le haut."""
    print("\n=== groupe : la tige du milieu d'une rangée ===")

    def rangee(n, m, e, s, bord=1e9, droite=None):
        return CP.tstub_rangee([dict(e_lat=bord + min(k, n - 1 - k) * s, s_min=s if n > 1 else CP.INF, s_deux=2 * s if 0 < k < n - 1 else CP.INF)
                                for k in range(n)], m, e, 20, 345, 1.0, 1e9, 353, 1e12, None, droite)
    r = {n: rangee(n, 40, 50, 90) for n in (1, 2, 3, 4)}
    chk("m = 40, ex = 50, entraxe 90 : non circulaire 201 mm pour trois tiges (234 avant), 246 pour quatre (313) ; circulaire π·m + Σs ; une "
        "et deux tiges inchangées",
        pres(r[3]["leff_nc"], 2 * 55.625 + 90, 1e-12) and pres(r[4]["leff_nc"], 2 * 55.625 + 135, 1e-12)
        and pres(r[3]["leff_cp"], math.pi * 40 + 180, 1e-12) and pres(r[2]["leff_nc"], 2 * (55.625 + 22.5), 1e-12)
        and pres(r[2]["leff_cp"], math.pi * 40 + 90, 1e-12) and pres(r[1]["leff_nc"], 111.25, 1e-12), str({n: (x["leff_nc"], x["leff_cp"])
                                                                                                       for n, x in r.items()}))
    R = complet(profil_c="HEB 600", n_ax=3, n_ay=2, w_x=160, w_y=710, bp_u=600, lp_u=820, tp_u=20, ancr="M30", N_Ed=500, Mx_Ed=361, My_Ed=0, hef=700,
                d_h=80, bc_u=3000, lc_u=3000, hc_u=1500, **NU)
    rg = next(x for x in R.rangees if x["cle"].startswith("y-"))
    m = 55 - 0.8 * 8 * S2
    leff = 2 * (m + 0.3125 * 55) + 80
    F = 2 * 0.25 * leff * 400 * 345 / m / 1e3
    T = sum(R.tiges[k]["T"] for k in rg["idx"])
    chk("l'état du constat : Σleff,1 = 206 mm, FT,Rd = 309,8 kN pour trois tiges, dépassée : refusé", pres(rg["leff1"], leff, 1e-9)
        and pres(rg["FT_Rd"] / 1e3, F, 1e-9) and pres(F, 309.75, 1e-3) and T > 1.1 * F and R.ck["pt"].ok is False and not R.verified,
        f"{rg['leff1']} / {leff} ; {rg['FT_Rd'] / 1e3} / {F} ; T {T}")
    rnd, fautes = random.Random(29), []
    for _ in range(3000):
        n, m, e, s, b = rnd.choice([1, 2, 3, 4, 5]), rnd.uniform(15, 150), rnd.uniform(30, 120), rnd.uniform(50, 260), rnd.choice([1e9, rnd.uniform(30, 150)])
        a, x = m + 0.3125 * e, rangee(n, m, e, s, b, 0.5 * (2 * b + (n - 1) * s))
        nc = min(n * 2 * a, 2 * a + (n - 1) * s / 2, 2 * b / 2 + (n - 1) * s / 2, (2 * min(a, b / 2) + 2 * a) if n == 2 else 1e9)
        cp = min(n * math.pi * m, math.pi * m + (n - 1) * s)
        if x["leff_nc"] > nc * (1 + 1e-9) or x["leff_cp"] > cp * (1 + 1e-9) or (b == 1e9 and n > 1 and not (pres(x["leff_nc"], nc, 1e-9)
                                                                                                          and pres(x["leff_cp"], cp, 1e-9))):
            fautes.append((n, m, e, s, b, x["leff_nc"], nc, x["leff_cp"], cp))
    chk("3 000 rangées d'une à cinq tiges : jamais au-dessus d'un mécanisme (tiges séparées, groupe, charnière droite) ; loin des bords, "
        "exactement le plus petit", not fautes, f"{len(fautes)} : {fautes[:1]}")
    # le calcul manuel, même classe au critère plastique
    fautes, vus = [], 0
    with rapide():
        for _ in range(40):
            n, s, dx = rnd.choice([3, 4, 5]), rnd.choice([75, 90, 120]), rnd.choice([80, 90, 110])
            v = dict(NU, elems=[element("HEB 600")], bp_u=max(320, (n - 1) * s + 110), lp_u=600 + 2 * dx, tp_u=30, ancr="M24", N_Ed=0, Mx_Ed=100, My_Ed=0,
                     tiges=[dict(x=(k - (n - 1) / 2) * s, y=y * (300 + dx - 45)) for k in range(n) for y in (-1, 1)], **LARGE)
            P, E = manuel(crit=EN.CRIT_EC3, **v), manuel(crit=EN.CRIT_ELAS, **v)
            devant = [t for t in P.tiges if t["y"] < 0 and not t["coin"]]
            if len(devant) < 3 or len(devant) != n:
                continue
            vus += 1
            a = devant[0]["m"] + 0.3125 * 45
            groupe = 2 * a + (n - 1) * s / 2
            som = sum(t["leff1"] for t in devant)
            seul = [min(2 * a, a + s / 4, math.pi * devant[0]["m"], math.pi * devant[0]["m"] / 2 + s / 2, a + t["e_lat"] / 2, t["cap"],
                        math.pi * devant[0]["m"] / 2 + t["e_lat"]) for t in E.tiges if t["y"] < 0]
            if som > groupe * (1 + 1e-9) or any(abs(x - t["leff1"]) > 1e-6 for x, t in zip(seul, [t for t in E.tiges if t["y"] < 0])):
                fautes.append((n, s, dx, som, groupe))
    chk("calcul manuel, critère plastique : la somme des boulons d'une rangée ne dépasse pas le mécanisme de groupe ; critère élastique "
        "inchangé", vus >= 15 and not fautes, f"{vus} ; {fautes[:2]}")

    # une couronne autour d'un rond : le tube arraché plie la platine en cône, du nu au bord — ΣT·m = 2π·r_bord·m_pl (sans levier)
    def couronne(n, crit, d=168.3, r=135.0, e=50.0, tp=30):
        tiges = [dict(x=r * math.cos(2 * math.pi * k / n), y=r * math.sin(2 * math.pi * k / n)) for k in range(n)]
        return manuel(crit=crit, elems=[element(type=EN.TYPE_CHS, d=d, t=10)], tiges=tiges, bp_u=2 * (r + e), lp_u=2 * (r + e), tp_u=tp, ancr="M20",
                      N_Ed=-200, Mx_Ed=0, My_Ed=0, **LARGE, **NU)
    fautes = []
    for n in (4, 8, 12):
        K, E = couronne(n, EN.CRIT_EC3), couronne(n, EN.CRIT_ELAS)
        t = K.tiges[0]
        cone = math.pi * (135 + 50) / n                                      # par boulon, demi-longueur : 2·leff·m_pl/m
        seul = min(2 * (t["m"] + 0.3125 * 50), t["m"] + 0.3125 * 50 + t["s_min"] / 4, t["cap"], math.pi * t["m"] / 2 + t["s_min"] / 2)
        if not pres(t["leff1"], min(seul, cone), 1e-9) or not pres(E.tiges[0]["leff1"], seul, 1e-9) or (n >= 8) != (cone < seul):
            fautes.append((n, t["leff1"], cone, seul))
    chk("couronne de 4, 8 et 12 boulons autour d'un tube, critère plastique : chacun au plus son secteur du cône qui va du nu au bord ; "
        "quatre boulons, et le critère élastique : inchangés", not fautes, str(fautes))


# =====================================================================================================================
def interactions(R):
    """[(EC3, EN 1992-4)] par tige, à la main : Fv/F2,vb,Rd + Ft/(1,4·Ft,Rd) et (N/NRd,s)² + (V/VRd,s)², VRd,s avec la traction de
    CETTE tige dans MRk,s = 1,2·Wel·fuk·(1 − N/NRd,s) quand il y a un bras de levier (l = d/2 + tg, αM = 2)."""
    u, b, c = R.u, find(DB["boulons"], R.u.ancr), find(DB["classes"], R.u.classe_boulon)
    d, As, fub, fyb = b["d"], b["As"], c["fub"], c["fyb"]
    F2, Ft = (0.44 - 0.0003 * fyb) * fub * As / 1.25, 0.9 * fub * As / 1.25
    NRd, gV = As * fub / max(1.4, 1.2 * fub / fyb), max(1.25, fub / fyb) if fub <= 800 and fyb <= 0.8 * fub else 1.5
    V0, W = (0.6 if fub <= 500 else 0.5) * As * fub / gV, math.pi * math.sqrt(4 * As / math.pi) ** 3 / 32
    out = []
    for t in R.tiges:
        T, V, Ve = t["T"] * 1e3, t["V_en"] * 1e3, t["V_ec3"] * 1e3
        VRd = min(V0, 2 * 1.2 * W * fub * max(0, 1 - T / NRd) / (d / 2 + u.t_g) / gV) if u.t_g > d / 2 or u.f_g < 30 else V0
        out.append((Ve / F2 + T / (1.4 * Ft), (T / NRd) ** 2 + (V / VRd) ** 2 if VRd > 0 else 1e9))
    return out


def ch_interaction():
    """À la main (4 M30 4.6 à (±200 ; ±200), tp = 30, mortier de 10, N = 80, Mx = 57, My = 15 kNm, Vx = 100, Vy = 160 kN, T = 15 kNm) :
    F2,vb,Rd = 0,368·400·561/1,25 = 66,1 kN, Ft,Rd = 161,6 kN. La tige (−200 ; −200) est la plus tendue ; la tige (200 ; −200) est la plus
    cisaillée, 56,2 kN frottement déduit, et tire 51,0 kN : 56,2/66,1 + 51,0/(1,4·161,6) = 1,076. L'écran retenait l'autre, sous 1."""
    print("\n=== interaction : traction et cisaillement, sur toutes les tiges ===")
    v = dict(tp_u=30, hef=400, d_h=60, bc_u=1800, lc_u=1800, hc_u=1000)
    A = complet(ancr="M30", classe_boulon="4.6", t_g=10, N_Ed=80, Mx_Ed=57, My_Ed=15, Vx_Ed=100, Vy_Ed=160, T_Ed=15, **v)
    i = interactions(A)
    t = A.tige_ec3
    chk("torsion : la tige (200 ; −200), pas la plus tendue, gouverne l'interaction EC3 : 56,2/66,1 + 51,0/226,2 = 1,076, refusée (0,963 "
        "sur la plus tendue) ; la note la nomme", (t["x"], t["y"]) == (200, -200) and pres(t["V_ec3"], 56.2, 2e-3) and t["T"] < A.T_max - 5
        and pres(A.ck["tvn"].eta, max(max(x) for x in i), 1e-9) and A.ck["tvn"].eta > 1 and A.ck["tvn"].ok is False
        and pres(A.ck["tvn"].eta, t["V_ec3"] / 66.06 + t["T"] / (1.4 * 161.6), 2e-3)
        and A.ck["tvn"].vals.startswith("Tige EC3 (x 200, y −200) = 51,0 kN en traction, 56,2 kN en cisaillement ; Tige EN 1992-4 ("),
        f"{A.ck['tvn'].eta} {i} {A.ck['tvn'].vals}")
    from api_web import assemblages as AS
    from api_web import registre
    registre.module("assemblages")
    cfg = AS.CONFIGS["platine_beton"]
    _f, lignes = cfg.formules(A, A.ck["tvn"])
    dits = [x["parts"][0] for x in lignes]
    chk("… la fenêtre de calcul de l'écran écrit la tige de chaque interaction sur UNE ligne, coordonnées entières",
        len(lignes) == 3 and "x 200, y −200)" in dits[0] and "x 200, y −200)" in dits[1] and "en cisaillement" in lignes[0]["res"], str(lignes)[:400])
    # platine soulevée, 4 M20 4.6 à (±200 ; ±300) : T = 100/4 ± 10/(4·0,2) = 37,5 et 12,5 kN ; la torsion donne 30/(4·(0,2² + 0,3²))
    # = 57,7 kN par mètre de bras, 17,3 en x et 11,5 en y ; V = √(17,3² + (40/4 ± 11,5)²) = 27,6 et 17,4 kN ; F2,vb,Rd = 28,9 kN et
    # 1,4·Ft,Rd = 98,8 kN. La somme T/Ft,anc + V/F2,vb,Rd désigne la tige à 37,5 kN, où l'interaction EC3 n'est que de 0,982
    C = complet(ancr="M20", classe_boulon="4.6", tp_u=30, t_g=10, lp_u=700, w_y=600, hef=400, d_h=60, bc_u=2000, lc_u=2000, hc_u=1000, N_Ed=-100,
                Mx_Ed=0, My_Ed=10, Vx_Ed=0, Vy_Ed=40, T_Ed=30)
    F2, Ft14 = 0.368 * 400 * 245 / 1250, 1.4 * 0.9 * 400 * 245 / 1250
    fort, tire = (math.hypot(30 / 0.52 * 0.3, 10 + s * 30 / 0.52 * 0.2) / F2 + (25 - s * 12.5) / Ft14 for s in (1, -1))
    t = C.tige_ec3
    chk("… et à la main, platine soulevée : la tige la plus cisaillée (V = 27,6, T = 12,5 kN) est à 1,084, refusée ; la plus tendue, seule "
        "essayée avant, à 0,982", pres(fort, 1.0842, 1e-4) and pres(tire, 0.9819, 1e-4) and pres(C.ck["tvn"].eta, fort, 1e-4)
        and pres(t["T"], 12.5, 1e-4) and pres(t["V_ec3"], 27.6, 2e-3) and not C.ck["tvn"].ok, f"{C.ck['tvn'].eta} {fort} {tire} {C.ck['tvn'].vals}")
    B = complet(ancr="M20", t_g=12, hef=400, d_h=60, tp_u=30, bc_u=1500, lc_u=1500, hc_u=1000, N_Ed=0, Mx_Ed=30, My_Ed=10, T_Ed=15, Vx_Ed=40, Vy_Ed=10)
    j = interactions(B)
    k = [n for n, x in enumerate(B.tiges) if x is B.tige_en][0]
    chk("bras de levier : l'interaction EN 1992-4 prend la traction de chaque tige dans son MRk,s", B.levier_v and pres(B.ck["tvn"].eta, max(
        max(x) for x in j), 1e-9) and pres(B.tige_en["i_en"], j[k][1], 1e-9) and j[k][1] == max(x[1] for x in j), f"{B.ck['tvn'].eta} {j}")
    rnd, fautes, n, autre = random.Random(31), [], 0, 0
    with rapide():
        for _ in range(150):
            s = dict(v, ancr=rnd.choice(["M20", "M24", "M30"]), classe_boulon=rnd.choice(["4.6", "5.6", "8.8"]), t_g=rnd.choice([8, 10, 30]),
                     n_ay=rnd.choice([2, 2, 3]), N_Ed=rnd.choice([0, 80, 200]), Mx_Ed=rnd.uniform(20, 70), My_Ed=rnd.choice([0, 15, 30]),
                     Vx_Ed=rnd.choice([0, 60, 100]), Vy_Ed=rnd.choice([0, 30, 160]), T_Ed=rnd.choice([0, 0, 5, 15, 25]))
            R = complet(**s)
            if not R.ck["tvn"].active:
                continue
            n += 1
            i = interactions(R)
            autre += R.tige_ec3["T"] < R.T_max - 1e-6
            if not pres(R.ck["tvn"].eta, max(max(x) for x in i), 1e-9) or (not s["T_Ed"] and R.tige_ec3["T"] < R.T_max - 1e-9):
                fautes.append((s, R.ck["tvn"].eta, i))
    chk("au hasard, avec et sans torsion : le plus grand des deux taux sur toutes les tiges, recalculé tige par tige ; sans torsion, la "
        "tige la plus tendue, comme avant", n >= 80 and autre >= 8 and not fautes, f"{n}, dont {autre} où une autre tige gouverne ; {fautes[:1]}")


# =====================================================================================================================
def ch_domaine():
    """À la main : 10.9, fyb = 900 : αb = 0,44 − 0,27 = 0,170, hors de 235 ≤ fyb ≤ 640 ; F2,vb,Rd = 0,170·1 000·353/1,25 = 48,0 kN,
    sous les 56,0 de la 8.8 (0,248·800·353/1,25) : prudent, mais hors clause."""
    print("\n=== domaine : ce que la clause ne couvre pas est dit ===")
    v = dict(hef=400, d_h=60, bc_u=2000, lc_u=2000, hc_u=1000, N_Ed=0, Mx_Ed=20, My_Ed=0, Vx_Ed=0, T_Ed=0)
    dit = lambda R: "fyb au-delà des 640 MPa" in R.a_verifier and any(a.id == "cis_fyb" and not a.block for a in R.alerts)  # noqa: E731
    muet = lambda R: "640" not in R.a_verifier and all(a.id != "cis_fyb" for a in R.alerts)  # noqa: E731
    for nom, calcul in (("vérification complète", complet), ("calcul manuel", manuel)):
        A, T, Z, H = calcul(classe_boulon="10.9", Vy_Ed=80, **v), calcul(classe_boulon="10.9", Vy_Ed=0, **dict(v, T_Ed=5)), calcul(classe_boulon="10.9", Vy_Ed=0, **v), \
            calcul(classe_boulon="8.8", Vy_Ed=80, **v)
        chk(f"{nom}, tige 10.9 : cisaillée (V = 80 kN, ou torsion), « À VÉRIFIER » avec sa raison ; sans cisaillement, et en 8.8, rien",
            pres(A.F2vb / 1e3, 48.0, 1e-3) and pres(H.F2vb / 1e3, 56.0, 1e-3) and A.verified and dit(A) and "À VÉRIFIER" in A.statut and dit(T)
            and muet(Z) and muet(H) and Z.verified and H.verified, f"{A.statut} | {T.statut} | {Z.statut} | {H.statut}")

    from api_web import assemblages as A
    from api_web import note_assemblages as NA
    noms = {"bp_u": "bp", "lp_u": "lp", "tp_u": "tp", "hef": "hef", "hc_u": "hc"}
    fautes = []
    for mode, calcul in ((EN.MODE_COMPLET, complet), (EN.MODE_MANUEL, manuel)):
        for k, nom in noms.items():
            for x in (0, -5, None):
                try:
                    fautes.append((mode, k, x, "calculé", calcul(**{k: x}).statut))
                except Exception as err:  # noqa: BLE001 — une division par zéro est la faute cherchée
                    if (type(err).__name__, str(err)) != ("DimensionNulle", "dimensions à saisir : " + nom):
                        fautes.append((mode, k, x, repr(err)))
    chk("moteur, dans les deux modes : platine, hef ou hauteur du massif vides, nuls ou négatifs, un refus qui les nomme (division par "
        "zéro avant ; massif sans hauteur : 74 % « Conforme » pour 79)", not fautes, fautes[:3])
    fautes = []
    for mode in (EN.MODE_COMPLET, EN.MODE_MANUEL):
        for k, nom in noms.items():
            e = A.nouvel_etat()
            A.modifier(e, ["type"], "platine_beton")
            el = A._actif(e)
            cfg = A._cfg(el)
            el["values"] = A.valeurs_normales(cfg, dict(EN.defaults(), mode=mode))
            avant = el["values"][k]
            dits = [A.modifier(e, ["v", k], s) for s in ("0", "-5", "")]
            if not all(m and m.startswith(nom) and "attendue" in m for m in dits) or el["values"][k] != avant:
                fautes.append((mode, k, "saisie", dits))
            if A.modifier(e, ["v", k], avant + 1) is not None or el["values"][k] != avant + 1:
                fautes.append((mode, k, "une valeur juste est refusée"))
            for x in (0, None):                                       # la note relue
                el["values"] = A.valeurs_normales(cfg, dict(EN.defaults(), mode=mode, **{k: x}))
                b = A._bilan(cfg, el)
                motif = NA._motif(cfg, b)
                if b["statut"] != "À compléter" or b["taux"] is not None or b["vides"] != [k] or A._nom_champ(cfg, k) not in motif:
                    fautes.append((mode, k, x, b["statut"], b["erreur"], motif))
    chk("site, dans les deux modes : 0, −5 ou rien se refusent à la saisie, l'ancienne valeur reste ; dans une note relue, « À compléter » "
        "avec le nom de la dimension, sans taux, et la note de calcul ne part pas", not fautes, fautes[:3])


# =====================================================================================================================
# les symboles des textes de calcul écrits en minuscules seules (« fub »)
SYMBOLES = frozenset("beff dh dt fbd fcd fck fctd fjd fu fub fuk fy fyb fyk hef kc leff lf pmax tb tc tf tg tp tw wmax".split())


def ch_ecriture():
    """La fenêtre de calcul du site coupe le texte des valeurs à chaque « ; », et met en indice une lettre suivie d'une à quatre autres
    (« fub ») : « tige (200 ; −200) » y tombait en deux lignes, « ce qu'elles » s'y lisait c_e qu'e_lles (vu sur l'écran, 24/12/2026)."""
    print("\n=== ecriture : les textes de calcul, dans la fenêtre du site ===")
    from api_web import assemblages as A
    from api_web import registre
    registre.module("assemblages")
    eta = dict(typ_a=EN.TYPE_ETA, eta_tau=5)
    etats = [complet(), complet(perim=EN.PERIM_TOUT, tp_u=14), complet(N_Ed=-400, Mx_Ed=5, My_Ed=3), complet(T_Ed=15, Vx_Ed=40, Vy_Ed=100),
             complet(typ_a=EN.TYPE_CROSSE, classe_boulon="4.6"), complet(**eta), complet(eta_tau_ucr=10, **eta), complet(n_ax=3, N_Ed=0, Mx_Ed=90),
             manuel(), manuel(appui=EN.APPUI_PLEIN, crit=EN.CRIT_EC3, T_Ed=5),
             manuel(elems=[element(type=EN.TYPE_CHS, d=168.3, t=8)], crit=EN.CRIT_EC3),
             # les trois classes d'une rangée : « (ext) », « (lat) », « (int) » s'écrivaient e indice xt, l indice at, i indice nt
             complet(w_x=160, N_Ed=0, Mx_Ed=60), complet(profil_c="HEA 200", w_x=420, w_y=60, bp_u=560, N_Ed=0, My_Ed=60),
             complet(profil_c="HEB 600", w_x=160, w_y=300, lp_u=700, N_Ed=0, Mx_Ed=200)]
    chk("les états essayés ont les trois classes de rangée", {r["classe"] for R in etats for r in R.get("rangees") or []} >= {"ext", "lat", "int"})
    n, mots, coupes = 0, set(), []
    for R in etats:
        cfg = A.pour(A.CONFIGS["platine_beton"], R)
        for c in R.checks:
            if c.active:
                formule, lignes = cfg.formules(R, c)
                for t in [A.indices(formule)] + [x["parts"][0] for x in lignes]:
                    n += 1
                    mots |= {a + b for a, b in re.findall(r"(?<!\w)([a-z])_([a-z]{1,4})(?![\w,])", t)} - SYMBOLES
                coupes += [(c.key, x["parts"][0], x["res"]) for x in lignes if (x["parts"][0] + x["res"]).count("(")
                           != (x["parts"][0] + x["res"]).count(")")]
    chk("aucun mot français écrit comme un symbole, aucune parenthèse coupée d'une ligne à l'autre", n > 300 and not mots and not coupes,
        f"{n} textes ; {sorted(mots)} ; {coupes[:6]}")


CHAPITRES = {"coupe": ch_coupe, "raideur": ch_raideur, "cone": ch_cone, "levier": ch_levier, "massif": ch_massif, "axe": ch_axe,
             "ame": ch_ame, "console": ch_console, "scellee": ch_scellee, "souleve": ch_souleve, "deux_cotes": ch_deux_cotes, "groupe": ch_groupe,
             "interaction": ch_interaction, "domaine": ch_domaine, "ecriture": ch_ecriture}

if __name__ == "__main__":
    for c in sys.argv[1:] or CHAPITRES:
        CHAPITRES[c]()
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("  ÉCHEC :", nom, "|", info)
    sys.exit(1 if KO else 0)
