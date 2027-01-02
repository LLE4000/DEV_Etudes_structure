# -*- coding: utf-8 -*-
"""Le développement des TIGES du pied de poteau pour la note A3 (contrat : ``acier/note_a3/developpement.py``) — l'acier
des tiges (EN 1993-1-8 Tableau 3.4 et §6.2.2, EN 1992-4 §7.2.1.3 et §7.2.2.3) et le béton d'ancrage (EN 1992-4 §7.2.1
et §7.2.2 : cône, arrachement ou adhérence, bord, pry-out, interaction), pour les deux modes du pied : la
vérification complète (``moteur.py``) et le calcul manuel (``manuel/moteur.py``, l'acier des boulons en information).

Les grandeurs sont celles du moteur (``R.Ft_EC3``, ``R.N_Rd_s``, ``R.F2vb``, ``R.VRd_s``, ``R.cone``, ``R.pull``,
``R.bord``, ``R.pryout``…), chacune avec sa ligne de calcul, imprimée avant celle qui la reprend (02/01/2027). COPIES NOMMÉES
(ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) :

- la part de chaque tige dans l'effort tranchant et la torsion (``moteur.compute`` : V/n et T·r/Σr² autour du centre du
  groupe) — tenue par Vt,Ed ;
- le bras de levier du cisaillement d'une tige (``composants.tige_cisaillement_EN1992_4``) : ds, Wel, MRk,s, l — tenus
  par VRd,s,M ;
- les côtés Lx, Ly d'une aire projetée (``composants.cone_beton`` : la réunion des carrés) — tenus par l'aire et cmin ;
- l'excentrement eN,x, eN,y de la traction du groupe tendu (``composants.excentrement``) — tenu par ψec et NRk,c ;
- les distances c1, c2 et la rangée du bord retenu (``moteur.compute`` : les quatre bords candidats) — tenues par Ac,V et
  ψs,V ; α et β de V⁰Rk,c — tenus par V⁰Rk,c ;
- le cône du groupe ENTIER, sans excentrement, du pry-out (``composants.cone_beton`` sur toutes les tiges, comme
  ``moteur.compute``) — tenu par VRd,cp ;
- la tige qui gouverne l'interaction traction / cisaillement (``moteur.compute``) — tenue par Σ."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as ST
from acier.note_a3.developpement import Sub, Texte
from acier.assemblages import ed_saisi as ES
from . import composants as CP
from . import developpement_appui as AP
from . import geometrie as GE
from .entrees import TYPE_CROSSE

# au-delà, un taux du moteur n'est pas un calcul (1e9 : une résistance nulle sollicitée) — une source, celle du gabarit
# (``developpement.HORS_ECHELLE`` : la fin du chapitre l'écrit « hors échelle », Traitement de l'étape 4)
GRAND = D.HORS_ECHELLE


def kn(x):
    """N → kN."""
    return x / 1e3


def _tete(R):
    """« crosse », « eta » (tige scellée) ou « tete »."""
    if R.u.typ_a == TYPE_CROSSE:
        return "crosse"
    return "eta" if R.get("eta") else "tete"


def acier(R, complet=True):
    """La résistance d'une tige en traction : min(Ft,Rd ; NRd,s ; adhérence)."""
    u = R.u
    As, fub = ("As", R.As), ("fub", R.f_ub)
    lignes = [Sub("Ft,Rd", "0.9*fub*As/g/1000", dict(fub=fub, As=As, g=("γM2", u.gamma_M2)), kn(R.Ft_EC3), "kN")]
    if R.f_yb > 0:
        lignes.append(Sub("γMs,N", "max(1.4, 1.2*fu/fy)", dict(fu=("fuk", R.f_ub), fy=("fyk", R.f_yb)), R.gamma_Ms_N, ""))
    if complet and R.get("eta") and u.eta_nrks > 0:
        lignes.append(Sub("NRd,s", "N/g", dict(N=("NRk,s", u.eta_nrks), g=("γMs,N", R.gamma_Ms_N)), kn(R.N_Rd_s), "kN"))
    else:
        lignes.append(Sub("NRd,s", "As*fu/g/1000", dict(As=As, fu=("fuk", R.f_ub), g=("γMs,N", R.gamma_Ms_N)), kn(R.N_Rd_s),
                          "kN"))
    modes = dict(a=("Ft,Rd", kn(R.Ft_EC3)), b=("NRd,s", kn(R.N_Rd_s)))
    if complet and R.get("Ft_bond") is not None:
        if _tete(R) == "crosse":
            lignes.append(Sub("Ft,bond,Rd", "pi*d*h*f/1000", dict(d=("d", R.d_a), h=("hef", u.hef), f=("fbd", R.fbd)),
                              kn(R.Ft_bond), "kN"))
        else:
            lignes.append(Sub("NRd,p", "pi*d*h*t/g/1000", dict(d=("d", R.d_a), h=("hef", u.hef), t=("τRk", u.eta_tau),
                                                                g=("γMc", u.gamma_Mc)), kn(R.Ft_bond), "kN"))
        modes["c"] = ("Ft,bond,Rd" if _tete(R) == "crosse" else "NRd,p", kn(R.Ft_bond))
    return lignes + [Sub("Ft,anc", "min(" + ", ".join(modes) + ")", modes, kn(R.Ft_anc), "kN")]


def ta(R, c, complet=True):
    """Traction d'une tige, acier : la tige la plus tendue (répartition élastique)."""
    qui = "Tige la plus tendue" if complet else "Boulon le plus tendu"
    return D.Developpement(c.key, qui + ", répartition élastique (" + D.renvoi(AP.CLE) + ")", acier(R, complet), D.fin(c, qui, "Tmax", "Ft,anc"))


def _v_ed(R):
    """(sa ligne sous deux composantes, (symbole, valeur)) de l'effort tranchant VEd."""
    u = R.u
    V = math.hypot(u.Vx_Ed, u.Vy_Ed)
    if u.Vx_Ed and u.Vy_Ed:
        return [Sub("VEd", "sqrt(Vx**2 + Vy**2)", dict(Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed)), V, "kN")], ("VEd", V)
    nom, x = ("Vy,Ed", u.Vy_Ed) if u.Vy_Ed else ("Vx,Ed", u.Vx_Ed)
    return [], ("|" + nom + "|" if x < 0 else nom, V)


def _torsion(R):
    """La torsion autour du centre du groupe (le calcul manuel y compte l'effort tranchant excentré) et ce centre : ((symbole, kNm), xG, yG)."""
    return ((("TG" if R.T_G != R.u.T_Ed else "TEd"), R.T_G), R.gx, R.gy) if "T_G" in R else (("TEd", R.u.T_Ed), 0.0, 0.0)


def _groupe_tordu(R):
    """Le centre du groupe, la torsion autour de lui et Σr² (``moteur.compute``)."""
    u, (T, gx, gy), lignes = R.u, _torsion(R), []
    v = dict(T=("TEd", u.T_Ed), Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed), xN=("xN", R.get("xN") or 0.0), yN=("yN", R.get("yN") or 0.0),
             gx=("xG", gx), gy=("yG", gy), **{a + str(i): (a, t[a]) for i, t in enumerate(R.tiges) for a in "xy"})
    for a, g in (("x", gx), ("y", gy)):
        if abs(g) > 1e-9:
            lignes.append(AP.ecrit(a + "G", "(" + " + ".join(a + str(i) for i in range(R.n_t)) + ")/" + str(R.n_t), v, g, "mm", "Σ" + a + "/n"))
    if T[0] == "TG":
        g = ("T" if u.T_Ed else "") + "".join(
            sg + "(" + a + "N" + (" - g" + a if abs(c) > 1e-9 else "") + ")*V" + b + "/1000"
            for sg, a, b, c, V, n in ((" + ", "x", "y", gx, u.Vy_Ed, v["xN"][1]), (" - ", "y", "x", gy, u.Vx_Ed, v["yN"][1])) if V and abs(n - c) > 1e-9)
        lignes.append(AP.ecrit("TG", g[3:] if g.startswith(" + ") else g.strip().replace("- ", "-", 1) if g.startswith(" - ") else g, v, T[1], "kNm"))
    termes, w = [], {}
    for a, g in (("x", gx), ("y", gy)):            # les distances égales comptées ensemble
        n = {}
        for t in R.tiges:
            d = round(abs(t[a] - g), 6)
            n[d] = n.get(d, 0) + 1
        for j, (d, k) in enumerate(sorted(n.items(), reverse=True)):
            if d:
                w[f"{a}{j}"] = (a, d)
                termes.append((f"{k}*" if k > 1 else "") + f"{a}{j}**2")
    cote = [a if abs(g) <= 1e-9 else "(" + a + " − " + a + "G)" for a, g in (("x", gx), ("y", gy))]
    return lignes + [AP.ecrit("Σr²", " + ".join(termes), w, _sr2(R), "mm²", "Σ(" + cote[0] + "² + " + cote[1] + "²)")]


def _sr2(R):
    _T, gx, gy = _torsion(R)
    return sum((t["x"] - gx) ** 2 + (t["y"] - gy) ** 2 for t in R.tiges)


def tranchant(R, t, nom, en=False, part=True):
    """L'effort tranchant de la tige ``t`` : sa part de V, frottement déduit (EC3) ou non (``en`` : EN 1992-4), et celle de la torsion,
    T·r/Σr² autour du centre du groupe. ``part`` : la part de V à écrire (sinon celle du chapitre « Cisaillement »)."""
    u, (T, gx, gy), (_l, VEd), q, n = R.u, _torsion(R), _v_ed(R), ",EN" if en else "", R.n_t
    frotte = not en and R.Ff_Rd > 0
    v1, q1 = (max(0.0, VEd[1] - kn(R.Ff_Rd)) if frotte else VEd[1]) / n, q if R.Ff_Rd > 0 else ""      # (sans frottement : la même part)
    g1 = ("max(0, V - Ff)" if frotte else "V") + (f"/{n}" if n > 1 else "")
    v = dict(V=VEd, Ff=("Ff,Rd", kn(R.Ff_Rd)), V1=("V1" + q1, v1), Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed), T=T, S=("Σr²", _sr2(R)),
             x=("x", t["x"]), y=("y", t["y"]), gx=("xG", gx), gy=("yG", gy))
    if abs(T[1]) <= 1e-12:
        return [AP.ecrit(nom, g1, v, v1, "kN")]
    lignes, carres = [AP.ecrit("V1" + q1, g1, v, v1, "kN")] if part and VEd[1] else [], []
    for a, b, signe, V, c in (("x", "y", -1, u.Vx_Ed, gy), ("y", "x", 1, u.Vy_Ed, gx)):
        g = ("V1*V" + a + "/V" if u.Vx_Ed and u.Vy_Ed else "V1" if V > 0 else "-V1") if V and v1 else ""
        r = t[b] - c
        if abs(r) > 1e-9:
            g += ((" + " if g else "") if signe > 0 else (" - " if g else "-")) + "T*1000*" + (b if abs(c) <= 1e-9 else "(" + b + " - g" + b + ")") + "/S"
        if g:
            val = (v1 * V / VEd[1] if VEd[1] else 0.0) + signe * T[1] * 1e3 * r / _sr2(R)
            lignes.append(AP.ecrit("V" + a + ",i" + q, g, v, val, "kN"))
            v["c" + a] = ("V" + a + ",i" + q, val)
            carres.append("c" + a + "**2")
    return lignes + [AP.ecrit(nom, "sqrt(" + " + ".join(carres) + ")", v, t["V_en" if en else "V_ec3"], "kN")]


def v_boulon(R, t, nom):
    """L'effort tranchant du boulon ``t`` du calcul manuel, repris du chapitre « Cisaillement » quand c'est le plus cisaillé : (ses lignes, les
    termes Vx, Vy et F de sa direction)."""
    u, tors, V = R.u, abs(_torsion(R)[0][1]) > 1e-12, _v_ed(R)[1]
    plus = not tors or t is max(R.tiges, key=lambda t: t["V_ec3"])
    lignes = [Texte(nom + " = Vt,Ed = " + D.fmt(t["V_ec3"]) + " kN (" + D.renvoi("tv") + ")")] if plus else tranchant(R, t, nom, part=False)
    if not tors:
        return lignes, dict(Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed), F=V)
    return lignes, dict(Vx=("Vx,i", kn(t["vx"])), Vy=("Vy,i", kn(t["vy"])), F=(nom, t["V_ec3"]))


def _cisaillees(R, lignes, complet):
    """Les lignes de Vt,Ed — la tige la plus cisaillée — pour l'EC3, puis pour l'EN 1992-4 quand le frottement n'y compte pas. Rend (ce que
    la ligne « où » en dit, (symbole, valeur) de l'effort de l'EN 1992-4)."""
    v_ed, _V = _v_ed(R)
    lignes += v_ed
    if R.Ff_Rd > 0:
        lignes.append(Sub("Ff,Rd", "Cf*N", dict(Cf=("Cf,d", R.u.C_f), N=("NEd", max(0.0, R.u.N_Ed))), kn(R.Ff_Rd), "kN"))
    tors = abs(_torsion(R)[0][1]) > 1e-12
    if tors:
        lignes += _groupe_tordu(R)
    a, b = (max(R.tiges, key=lambda t: t[k]) for k in ("V_ec3", "V_en"))
    lignes += tranchant(R, a, "Vt,Ed")
    deux = complet and R.Ff_Rd > 0
    if deux:
        lignes += tranchant(R, b, "Vt,Ed,EN", en=True)
    dit = " ; V partagé, et la torsion autour du centre du groupe : " + ("tige " if complet else "boulon ") + AP.noms(R, [a]) + (
        ", EN 1992-4 : tige " + AP.noms(R, [b]) if deux and a is not b else "") if tors else ""
    return dit, ("Vt,Ed,EN", R.V_t_en) if deux else ("Vt,Ed", R.V_t_ec3)


def _f2vb(R, lignes):
    u = R.u
    lignes.append(Sub("αb", "0.44 - 0.0003*fy", dict(fy=("fyb", R.f_yb)), R.alpha_b, ""))
    lignes.append(Sub("F2,vb,Rd", "ab*fu*As/g/1000", dict(ab=("αb", R.alpha_b), fu=("fub", R.f_ub), As=("As", R.As),
                                                          g=("γM2", u.gamma_M2)), kn(R.F2vb), "kN"))


def _vrds(R, lignes):
    """VRd,s (EN 1992-4 §7.2.2.3), et son bras de levier quand le mortier le demande."""
    u = R.u
    fuk, fyk = ("fuk", R.f_ub), ("fyk", R.f_yb)
    k6 = 0.6 if R.f_ub <= 500 else 0.5
    lignes.append(Texte("k6 = " + D.fmt(k6) + (" (fuk ≤ 500 N/mm²)" if R.f_ub <= 500 else " (fuk > 500 N/mm²)")))
    if R.f_yb > 0 and R.f_ub <= 800.0 and R.f_yb / R.f_ub <= 0.8 + 1e-12:
        lignes.append(Sub("γMs,V", "max(1.25, fu/fy)", dict(fu=fuk, fy=fyk), R.gamma_Ms_V, ""))
    else:
        lignes.append(Texte("γMs,V = 1,5 (fuk > 800 N/mm² ou fyk/fuk > 0,8)"))
    g = ("γMs,V", R.gamma_Ms_V)
    nom = "VRd,s,0" if R.levier_v else "VRd,s"
    if R.get("eta") and u.eta_vrks > 0:
        lignes[:] = [x for x in lignes if not getattr(x, "texte", "").startswith("k6")] + [
            Sub(nom, "V/g", dict(V=("VRk,s", u.eta_vrks), g=g), kn(R.VRd_s0), "kN")]
    else:
        lignes.append(Sub(nom, "k6*As*fu/g/1000", dict(k6=("k6", k6), As=("As", R.As), fu=fuk, g=g), kn(R.VRd_s0), "kN"))
    if not R.levier_v:
        return
    ds = math.sqrt(4 * R.As / math.pi)
    wel = math.pi * ds ** 3 / 32.0
    nrd = R.N_Rd_s
    mrk = 1.2 * wel * R.f_ub * max(0.0, 1.0 - (R.T_max * 1e3 / nrd if nrd > 0 else 0.0))
    l_ = 0.5 * R.d_a + u.t_g
    lignes += [Texte("Mortier tg > d/2 ou fg < 30 N/mm² : cisaillement avec bras de levier l = d/2 + tg, αM = 2"),
               Sub("ds", "sqrt(4*As/pi)", dict(As=("As", R.As)), ds, "mm"),
               Sub("Wel", "pi*ds**3/32", dict(ds=("ds", ds)), wel, "mm³"),
               AP.ecrit("MRk,s", "1.2*W*fu" + ("*max(0, 1 - N/NRd)" if R.T_max > 0 else "") + "/1e6",
                        dict(W=("Wel", wel), fu=fuk, N=("Tmax", R.T_max), NRd=("NRd,s", kn(nrd))), mrk / 1e6, "kNm"),
               Sub("l", "d/2 + tg", dict(d=("d", R.d_a), tg=("tg", u.t_g)), l_, "mm"),
               Sub("VRd,s,M", "2*M*1e6/l/g/1000", dict(M=("MRk,s", mrk / 1e6), l=("l", l_), g=g), kn(R.VRd_sM), "kN"),
               Sub("VRd,s", "min(V0, VM)", dict(V0=("VRd,s,0", kn(R.VRd_s0)), VM=("VRd,s,M", kn(R.VRd_sM))),
                   kn(R.VRd_s), "kN")]


def tv(R, c, complet=True):
    """Cisaillement d'une tige, acier. Vérification complète : max(Vt,Ed/F2,vb,Rd ; Vt,Ed,EN/VRd,s) ; calcul manuel :
    Vt,Ed/F2,vb,Rd (EC3, frottement déduit), en information."""
    lignes = []
    dit, en = _cisaillees(R, lignes, complet)
    _f2vb(R, lignes)
    if not complet:
        ou = "Boulon le plus cisaillé, frottement déduit (information)" + dit
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus cisaillé", "Vt,Ed", "F2,vb,Rd"))
    _vrds(R, lignes)
    a = (R.V_t_ec3 / kn(R.F2vb)) if R.F2vb > 0 else None
    b = (R.V_t_en / kn(R.VRd_s)) if R.VRd_s > 0 else None
    if a is not None and b is not None:
        lignes.append(Sub("Σ", "max(V1/F2, V2/VR)", dict(V1=("Vt,Ed", R.V_t_ec3), F2=("F2,vb,Rd", kn(R.F2vb)),
                                                         V2=en, VR=("VRd,s", kn(R.VRd_s))),
                          c.Ed, "", 3))
    else:
        lignes.append(Texte("Une résistance nulle est sollicitée : le moteur pose Σ hors échelle"))
    ou = "Tige la plus cisaillée" + (" : EC3 frottement déduit, EN 1992-4 sans frottement" if R.Ff_Rd > 0 else ", sans frottement") + dit
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus cisaillée", "Σ", "limite"))


def _vrds_tige(R, t, lignes):
    """VRd,s d'UNE tige (``moteur.compute`` : ``t["VRd_s"]``), sa propre traction dans MRk,s quand il y a un bras de levier ;
    rend (symbole, valeur). La tige la plus tendue : la valeur du chapitre « Cisaillement »."""
    if not R.levier_v or abs(t["T"] - R.T_max) < 1e-9 or R.VRd_s == t["VRd_s"]:
        return "VRd,s", kn(t["VRd_s"])
    wel = math.pi * math.sqrt(4 * R.As / math.pi) ** 3 / 32.0
    mrk = 1.2 * wel * R.f_ub * max(0.0, 1.0 - t["T"] * 1e3 / R.N_Rd_s)
    l_ = 0.5 * R.d_a + R.u.t_g
    lignes += [Sub("MRk,s,i", "1.2*W*fu*max(0, 1 - N/NRd)/1e6", dict(W=("Wel", wel), fu=("fuk", R.f_ub), N=("Ft,Ed,i", t["T"]),
                                                                     NRd=("NRd,s", kn(R.N_Rd_s))), mrk / 1e6, "kNm"),
               Sub("VRd,s,i", "min(V0, 2*M*1e6/l/g/1000)", dict(V0=("VRd,s,0", kn(R.VRd_s0)), M=("MRk,s,i", mrk / 1e6), l=("l", l_),
                                                               g=("γMs,V", R.gamma_Ms_V)), kn(t["VRd_s"]), "kN")]
    return "VRd,s,i", kn(t["VRd_s"])


def tvn(R, c, complet=True):
    """Interaction traction / cisaillement d'une tige, acier : Fv,Ed/Fv,Rd + Ft,Ed/(1,4·Ft,Rd) ≤ 1 et, en vérification
    complète, (NEd/NRd,s)² + (VEd/VRd,s)² ≤ 1 — chacune sur la tige où elle est la plus grande, nommée."""
    t = R.tige_ec3 if complet else max(R.tiges, key=lambda t: t["V_ec3"] / kn(R.F2vb) + t["T"] / (1.4 * kn(R.Ft_EC3)))
    i_ec3 = t["V_ec3"] / kn(R.F2vb) + t["T"] / (1.4 * kn(R.Ft_EC3))

    def dite(t_, T, V, val):
        return ("tige " if complet else "boulon ") + AP.noms(R, [t_]) + " : " + T + " = " + D.fmt(t_["T"]) + " kN, " + V + " = " + D.fmt(val) + " kN"
    lignes = [] if abs(t["V_ec3"] - R.V_t_ec3) < 1e-9 else tranchant(R, t, "Vt,Ed", part=False)
    lignes.append(Sub("ΣEC3", "V/F2 + T/(1.4*Ft)", dict(V=("Vt,Ed", t["V_ec3"]), F2=("F2,vb,Rd", kn(R.F2vb)),
                                                        T=("Ft,Ed", t["T"]), Ft=("Ft,Rd", kn(R.Ft_EC3))), i_ec3, "", 3))
    if not complet:
        ou = "Boulon le plus sollicité en traction et cisaillement, " + dite(t, "Ft,Ed", "Vt,Ed", t["V_ec3"])
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus sollicité", "ΣEC3", "limite"))
    b = R.tige_en
    T = "Ft,Ed" if abs(b["T"] - t["T"]) < 1e-9 else "Ft,Ed,i"
    V = "Vt,Ed,EN" if R.Ff_Rd > 0 else "Vt,Ed" if abs(b["V_en"] - t["V_ec3"]) < 1e-9 else "Vt,Ed,i"
    ou = ("Chaque interaction sur la tige où elle est la plus grande. EN 1993-1-8, " + dite(t, "Ft,Ed", "Vt,Ed", t["V_ec3"]) + ". EN 1992-4, "
          + dite(b, T, V, b["V_en"]))
    if b["VRd_s"] > 0:
        if V != "Vt,Ed" and abs(b["V_en"] - R.V_t_en) > 1e-9:
            lignes += tranchant(R, b, V, en=True, part=False)
        sym, vrd = _vrds_tige(R, b, lignes)
        lignes.append(Sub("ΣEN", "(T/NRd)**2 + (V/VRd)**2", dict(T=(T, b["T"]), NRd=("NRd,s", kn(R.N_Rd_s)), V=(V, b["V_en"]), VRd=(sym, vrd)),
                          b["i_en"], "", 3))
        lignes.append(Sub("Σ", "max(a, b)", dict(a=("ΣEC3", i_ec3), b=("ΣEN", b["i_en"])), c.Ed, "", 3))
    else:
        lignes.append(Texte("VRd,s = 0 : la tige est à sa résistance en traction, (VEd/VRd,s)² hors échelle"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus sollicitée", "Σ" if b["VRd_s"] > 0 else "ΣEC3", "limite"))


# ============================================================================== béton d'ancrage (EN 1992-4)
def _groupe(R, d):
    """Les tiges du groupe d'ancrages que ``d`` (``R.cone``, ``R.pull``) vérifie : toutes les tiges tendues ou celles du groupe le
    plus sollicité (``idx``, ``moteur.compute``)."""
    return [R.tiges[i] for i in d["idx"]] if d.get("idx") else [t for t in R.tiges if t["T"] > 1e-9]


def _dit_groupe(R, d, scr):
    """Ce que la note dit du groupe vérifié : (la phrase, l'élément, le symbole de son effort)."""
    if not d.get("idx"):
        return "Groupe des tiges tendues", "Groupe tendu", "ΣT"
    qui = ", ".join("(" + ES.saisie(t["x"], 0) + " ; " + ES.saisie(t["y"], 0) + ")" for t in _groupe(R, d))
    if len(d["idx"]) == 1:
        return ("Cônes séparés (entraxes d'au moins " + scr + ") : chaque tige porte seule son effort, la plus sollicitée est " + qui,
                "Tige la plus sollicitée", "T")
    return "Cônes séparés (entraxes d'au moins " + scr + ") : le groupe le plus sollicité, tiges " + qui, "Groupe le plus sollicité", "ΣT"


def _excentrement(R, d):
    """eN,x, eN,y : la résultante de traction du groupe vérifié par rapport à son centre (``composants.excentrement``)."""
    ts = _groupe(R, d)
    return CP.excentrement([t["T"] for t in ts], [t["x"] for t in ts], [t["y"] for t in ts])


def _axe(a, P, lo, hi):
    """Le long d'un axe du massif (côté ``P``), des tiges de ``lo`` à ``hi`` : (gabarits de leurs distances aux deux bords, gabarit de la
    longueur projetée, termes)."""
    if abs(hi - lo) < 1e-9:
        if abs(hi) < 1e-9:
            return [P + "/2"], "2*min(cc, " + P + "/2)", {}
        return [P + "/2 - " + a], f"min(cc, {P}/2 - {a}) + min(cc, {P}/2 + {a})", {a: ("|" + a + "|", abs(hi))}
    v = {a + "M": (a + "max", hi), a + "m": (a + "min", lo)}
    if abs(hi + lo) < 1e-9:
        return [P + "/2 - " + a + "M"], f"2*({a}M + min(cc, {P}/2 - {a}M))", v
    return [f"{P}/2 + {a}m", f"{P}/2 - {a}M"], f"min(cc, {P}/2 + {a}m) + {a}M - {a}m + min(cc, {P}/2 - {a}M)", v


def _projection(R, ts, ccr, cmin, aire, nom, q="", nom_c="cmin"):
    """La plus petite distance au bord et l'aire projetée du groupe ``ts`` (``composants.cone_beton``, ``adherence_eta``) : la réunion des
    carrés ±ccr centrés sur les tiges, coupée aux bords du massif — un rectangle Lx × Ly quand ils se recouvrent."""
    u, xs, ys = R.u, [t["x"] for t in ts], [t["y"] for t in ts]
    (bx, Lx, vx), (by, Ly, vy) = _axe("x", "bc", min(xs), max(xs)), _axe("y", "lc", min(ys), max(ys))
    v = dict(vx, **vy, bc=("bc", u.bc_u), lc=("lc", u.lc_u), cc=ccr)
    nus = {k: x for k, (_k, x) in v.items()}
    lx, ly = D.evaluer(Lx, nus), D.evaluer(Ly, nus)
    lignes = [AP.ecrit(nom_c, "min(" + ", ".join(bx + by) + ")", v, cmin)]
    if abs(lx * ly - aire) <= 1e-7 * aire:
        v.update(Lx=("Lx" + q, lx), Ly=("Ly" + q, ly))
        return lignes + [AP.ecrit("Lx" + q, Lx, v, lx), AP.ecrit("Ly" + q, Ly, v, ly), AP.ecrit(nom, "Lx*Ly", v, aire, "mm²")]
    carres = [GE.intersection((x - ccr[1], y - ccr[1], x + ccr[1], y + ccr[1]), (-u.bc_u / 2, -u.lc_u / 2, u.bc_u / 2, u.lc_u / 2)) for x, y in zip(xs, ys)]
    return lignes + [AP.rectangles(nom, GE.union_rectangles([c for c in carres if c]), aire, "réunion des carrés ±" + ccr[0] + " centrés sur les tiges")]


def _psi(R, d, A0_sym, s_sym, c_sym, q):
    """L'aire de référence, ψs et ψre (``composants``) ; ``q`` : « ,N » (le cône) ou « ,Np » (l'adhérence)."""
    return [Sub(A0_sym, "s**2", dict(s=(s_sym, d["scr"])), d["Ac0"] if "Ac0" in d else d["Ap0"], "mm²"),
            Sub("ψs" + q, "min(1, 0.7 + 0.3*c/cc)", dict(c=("cmin", d["cmin"]), cc=(c_sym, d["ccr"])), d["psi_s"], ""),
            _psi_re(R, d["psi_re"])]


def _psi_re(R, val):
    return Sub("ψre,N", "min(1, 0.5 + h/200)", dict(h=("hef", R.u.hef)), val, "")


def _psi_ec(R, d, s_sym, q):
    """L'excentrement de la résultante de traction par rapport au centre du groupe, et ψec."""
    ts, lignes, termes, v = _groupe(R, d), [], "", dict(s=(s_sym, d["scr"]), S=("ΣT", sum(t["T"] for t in _groupe(R, d))))
    for a, e in zip("xy", _excentrement(R, d)):
        if abs(e) <= 1e-9:
            continue
        files = {}
        for t in ts:
            k, T = files.get(t[a], (0, 0.0))
            files[t[a]] = (k + 1, T + t["T"])
        w = {}
        for j, (x, (_k, T)) in enumerate(sorted(files.items())):
            w[f"x{j}"], w[f"T{j}"] = (a, x), ("T", T)
        g = "(" + " + ".join(f"T{j}*x{j}" for j in range(len(files))) + ")/S"
        centre = sum(t[a] for t in ts)
        if abs(centre) > 1e-9:
            g += " - (" + " + ".join((f"{k}*" if k > 1 else "") + f"x{j}" for j, (_x, (k, _T)) in enumerate(sorted(files.items()))) + ")/" + str(len(ts))
        lignes.append(AP.ecrit("eN," + a, g, dict(v, **w), e, "mm", "Σ(T·" + a + ")/ΣT" + (" − Σ" + a + "/n" if abs(centre) > 1e-9 else "")))
        v["e" + a] = ("eN," + a, e)
        termes += "/(1 + 2*abs(e" + a + ")/s)"
    return lignes + ([AP.ecrit("ψec" + q, "1" + termes, v, d["psi_ec"], "")] if termes else
                     [Texte("Traction centrée sur le groupe : eN = 0, ψec" + q + " = 1")])


def _somme_T(R, d):
    """ΣT d'un groupe séparé de plusieurs tiges : ses tractions du tableau ; celle de toutes les tiges tendues y est déjà."""
    if len(d.get("idx") or ()) < 2:
        return []
    v = {f"T{j}": ("T", t["T"]) for j, t in enumerate(_groupe(R, d))}
    return [AP.ecrit("ΣT", " + ".join(v), v, sum(t["T"] for t in _groupe(R, d)), "kN", "Σ T des tiges du groupe")]


def _cone_de_base(R, k):
    """Le cône d'une tige seule : sa résistance, son entraxe et sa distance au bord critiques."""
    h = ("hef", R.u.hef)
    return [Sub("N⁰Rk,c", "k1*sqrt(fck)*h**1.5/1000", dict(k1=("k1", k["k1"]), fck=("fck", R.fck), h=h), kn(k["N0"]), "kN"),
            Sub("scr,N", "3*h", dict(h=h), k["scr"], "mm"), Sub("ccr,N", "1.5*h", dict(h=h), k["ccr"], "mm")]


def _dit_k1(R, k):
    """k1, comme la ligne « où » l'écrit : sa valeur et d'où elle vient."""
    return "k1 = " + D.fmt(k["k1"]) + " (" + ("ETA" if R.get("eta") and R.u.eta_k1 > 0 else "béton fissuré" if R.fiss else "béton non fissuré") + ")"


def cone(R, c):
    """Cône de béton du groupe tendu (EN 1992-4 §7.2.1.4)."""
    u, k = R.u, R.cone
    if not k.get("actif"):
        return D.Developpement(c.key, "Aucune tige tendue", [Texte("sans tige tendue, pas de cône")],
                               D.fin(c, "Groupe tendu", "ΣT", "NRd,c"))
    qui, element, T = _dit_groupe(R, k, "scr,N")
    lignes = _somme_T(R, k) + _cone_de_base(R, k) + _projection(R, _groupe(R, k), ("ccr,N", k["ccr"]), k["cmin"], k["Ac"], "Ac,N") \
        + _psi(R, k, "A⁰c,N", "scr,N", "ccr,N", ",N") + _psi_ec(R, k, "scr,N", ",N")
    lignes.append(Sub("NRk,c", "N0*A/A0*ps*pre*pec", dict(N0=("N⁰Rk,c", kn(k["N0"])), A=("Ac,N", k["Ac"]),
                                                         A0=("A⁰c,N", k["Ac0"]), ps=("ψs,N", k["psi_s"]),
                                                         pre=("ψre,N", k["psi_re"]), pec=("ψec,N", k["psi_ec"])),
                      kn(k["NRk"]), "kN"))
    lignes.append(Sub("NRd,c", "N/g", dict(N=("NRk,c", kn(k["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
    ou = qui + " (T : " + D.renvoi(AP.CLE) + ") ; " + _dit_k1(R, k) + ", ψM,N = 1 (conservatif)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, element, T, "NRd,c"))


def _scr_np(R, p):
    """L'entraxe critique d'une tige scellée (``composants.adherence_eta`` : ``scr_par``) : l'adhérence en béton non fissuré
    C20/25, ou — non donnée — la borne de scr,Np la plus défavorable."""
    u = R.u
    if p["scr_par"] == "3hef":
        return [Texte("τRk,ucr (béton non fissuré C20/25) non donnée : scr,Np à sa borne la plus grande"),
                Sub("scr,Np", "3*h", dict(h=("hef", u.hef)), p["scr"], "mm")]
    t = ("τRk,ucr", u.eta_tau_ucr) if p["scr_par"] == "ucr" else ("τRk", u.eta_tau)
    dit = {"ucr": [], "nonf": [Texte("Béton non fissuré : la valeur τRk saisie est τRk,ucr")],
           "tau": [Texte("τRk,ucr (béton non fissuré C20/25) non donnée, tractions inégales : scr,Np à sa borne la plus petite, plus "
                         "défavorable")]}[p["scr_par"]]
    return dit + [Sub("scr,Np", "min(7.3*d*sqrt(t), 3*h)", dict(d=("d", R.d_a), t=t, h=("hef", u.hef)), p["scr"], "mm")]


def _adherence_de_base(R, p):
    """L'adhérence d'une tige scellée seule : sa résistance, son entraxe et sa distance au bord critiques."""
    return [Sub("N⁰Rk,p", "pi*d*h*t/1000", dict(d=("d", R.d_a), h=("hef", R.u.hef), t=("τRk", R.u.eta_tau)), kn(p["N0"]), "kN"), *_scr_np(R, p),
            Sub("ccr,Np", "s/2", dict(s=("scr,Np", p["scr"])), p["ccr"], "mm")]


def pull(R, c):
    """Arrachement (tête), adhérence (crosse) ou rupture combinée (tige scellée de l'ETA)."""
    u = R.u
    sorte = _tete(R)
    if sorte == "crosse":
        lignes = [Sub("Ft,bond,Rd", "pi*d*h*f/1000", dict(d=("d", R.d_a), h=("hef", u.hef), f=("fbd", R.fbd)), c.Rd, "kN")]
        return D.Developpement(c.key, "Tige à crosse la plus tendue (" + D.renvoi(AP.CLE) + ") ; la crosse n'est pas comptée", lignes,
                               D.fin(c, "Tige la plus tendue", "Tmax", "Ft,bond,Rd"))
    if sorte == "eta":
        p = R.pull
        if not p.get("actif"):
            return D.Developpement(c.key, "Aucune tige tendue", [Texte("sans tige tendue, pas d'arrachement")],
                                   D.fin(c, "Groupe tendu", "ΣT", "NRd,p"))
        qui, element, T = _dit_groupe(R, p, "scr,Np")
        lignes = _somme_T(R, p) + _adherence_de_base(R, p) + _projection(R, _groupe(R, p), ("ccr,Np", p["ccr"]), p["cmin"], p["Ap"], "Ap,N", ",p") \
            + _psi(R, p, "A⁰p,N", "scr,Np", "ccr,Np", ",Np") + _psi_ec(R, p, "scr,Np", ",Np")
        lignes.append(Sub("NRk,p", "N0*A/A0*ps*pre*pec", dict(N0=("N⁰Rk,p", kn(p["N0"])), A=("Ap,N", p["Ap"]),
                                                             A0=("A⁰p,N", p["Ap0"]), ps=("ψs,Np", p["psi_s"]),
                                                             pre=("ψre,N", p["psi_re"]), pec=("ψec,Np", p["psi_ec"])),
                          kn(p["NRk"]), "kN"))
        lignes.append(Sub("NRd,p", "N/g", dict(N=("NRk,p", kn(p["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
        ou = qui + " (T : " + D.renvoi(AP.CLE) + ") ; τRk de l'ETA, ψg,Np = 1 (conservatif)"
        return D.Developpement(c.key, ou, lignes, D.fin(c, element, T, "NRd,p"))
    p = R.pull
    lignes = [Sub("Ah", "pi/4*(dh**2 - d**2)", dict(dh=("dh", u.d_h), d=("d", R.d_a)), p["Ah"], "mm²"),
              Sub("NRk,p", "k2*A*fck/1000", dict(k2=("k2", p["k2"]), A=("Ah", p["Ah"]), fck=("fck", R.fck)), kn(p["NRk"]),
                  "kN"),
              Sub("NRd,p", "N/g", dict(N=("NRk,p", kn(p["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN")]
    ou = ("Tête de la tige la plus tendue (" + D.renvoi(AP.CLE) + ") ; k2 = " + D.fmt(p["k2"])
          + (" (béton fissuré)" if R.fiss else " (béton non fissuré)"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus tendue", "Tmax", "NRd,p"))


def _bord(R):
    """Le bord retenu par le moteur (``moteur.compute`` ; la grille est centrée) : (c1, c2, entraxe de la rangée, nombre de ses tiges)."""
    u, b = R.u, R.bord
    for (P, w, n), (Q, t, _m) in (((("bc", u.bc_u), ("wx", u.w_x), u.n_ax), (("lc", u.lc_u), ("wy", u.w_y), u.n_ay)),
                                  ((("lc", u.lc_u), ("wy", u.w_y), u.n_ay), (("bc", u.bc_u), ("wx", u.w_x), u.n_ax))):
        c1, c2, nb = (P[1] - (w[1] if n > 1 else 0.0)) / 2, (Q[1] - (t[1] if _m > 1 else 0.0)) / 2, int(_m)
        aire = (2 * min(1.5 * c1, c2) + (nb - 1) * min(3 * c1, t[1] / max(nb - 1, 1))) * min(1.5 * c1, u.hc_u)
        if abs(c1 - b["c1"]) < 1e-9 and abs(aire - b["Ac"]) <= 1e-7 * aire:
            return (P, w if n > 1 else None, c1), (Q, t if nb > 1 else None, c2), nb
    return None


def edge(R, c):
    """Rupture du bord du massif en cisaillement (EN 1992-4 §7.2.2.5), au bord retenu par le moteur."""
    u, b = R.u, R.bord
    lignes, V = _v_ed(R)
    if b.get("VRk", 0) <= 0 or "c1" not in b:
        lignes.append(Texte("c1 ≤ 0 : la tige est au bord du massif, VRd,c = 0"))
        return D.Developpement(c.key, "Bord du massif le plus proche", lignes, D.fin(c, "Bord du massif", V[0], "VRd,c"))
    c1, lf, d = b["c1"], b["lf"], R.d_a
    k9 = 1.7 if R.fiss else 2.4
    al, be = 0.1 * (lf / c1) ** 0.5, 0.1 * (d / c1) ** 0.2
    (P, w, _c1), (Q, t, c2), nb = _bord(R)
    v = dict(P=P, w=w, Q=Q, t=t, c1=("c1", c1), c2=("c2", c2), hc=("hc", u.hc_u))
    lignes += [AP.ecrit("c1", "(P - w)/2" if w else "P/2", v, c1), AP.ecrit("c2", "(Q - t)/2" if t else "Q/2", v, c2)]
    if d <= 24:
        lignes.append(Sub("lf", "min(h, 12*d)", dict(h=("hef", u.hef), d=("d", d)), lf, "mm"))
    else:
        lignes.append(Sub("lf", "min(h, max(8*d, 300))", dict(h=("hef", u.hef), d=("d", d)), lf, "mm"))
    lignes += [Sub("α", "0.1*sqrt(lf/c1)", dict(lf=("lf", lf), c1=("c1", c1)), al, ""),
               Sub("β", "0.1*(d/c1)**0.2", dict(d=("d", d), c1=("c1", c1)), be, ""),
               Sub("V⁰Rk,c", "k9*d**a*lf**b*sqrt(fck)*c1**1.5/1000",
                   dict(k9=("k9", k9), d=("d", d), a=("α", al), lf=("lf", lf), b=("β", be), fck=("fck", R.fck),
                        c1=("c1", c1)), kn(b["V0"]), "kN"),
               Sub("A⁰c,V", "4.5*c1**2", dict(c1=("c1", c1)), b["Ac0"], "mm²"),
               AP.ecrit("Ac,V", "(2*min(1.5*c1, c2)" + ({1: "", 2: " + min(3*c1, t)"}.get(nb) if nb < 3 else f" + {nb - 1}*min(3*c1, t/{nb - 1})")
                        + ")*min(1.5*c1, hc)", v, b["Ac"], "mm²"),
               AP.ecrit("ψs,V", "min(1, 0.7 + 0.3*c2/(1.5*c1))", v, b["psi_s"], ""),
               Sub("ψh,V", "max(1, sqrt(1.5*c1/h))", dict(c1=("c1", c1), h=("hc", u.hc_u)), b["psi_h"], ""),
               Sub("VRk,c", "V0*A/A0*ps*ph", dict(V0=("V⁰Rk,c", kn(b["V0"])), A=("Ac,V", b["Ac"]), A0=("A⁰c,V", b["Ac0"]),
                                                  ps=("ψs,V", b["psi_s"]), ph=("ψh,V", b["psi_h"])), kn(b["VRk"]), "kN"),
               Sub("VRd,c", "V/g", dict(V=("VRk,c", kn(b["VRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN")]
    ou = ("Bord le plus défavorable, sa rangée de " + str(nb) + " tige" + ("s" if nb > 1 else "") + " (trous normaux) ; k9 = " + D.fmt(k9)
          + (" (béton fissuré)" if R.fiss else " (béton non fissuré)") + " ; ψec,V = ψα,V = ψre,V = 1")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Bord du massif", V[0], "VRd,c"))


def pry(R, c):
    """Pry-out du groupe entier (EN 1992-4 §7.2.2.4) : VRk,cp = k8·NRk,c, sans excentrement ; tige scellée : k8 fois la plus petite
    des deux ruines, le cône ou l'arrachement combiné. Ce que leurs chapitres ont calculé d'une tige seule s'y reprend."""
    u, p, k1 = R.u, R.pryout, R.u.eta_k1 if R.get("eta") and R.u.eta_k1 > 0 else None
    cone_g = CP.cone_beton(u.hef, R.fck, R.fiss, [t["x"] for t in R.tiges], [t["y"] for t in R.tiges], u.bc_u, u.lc_u, 0.0, 0.0, u.gamma_Mc, k1=k1)
    (v_ed, V), lignes, N = _v_ed(R), [], []
    ruines = [("cone", cone_g, _cone_de_base, "c", "N")] + ([("pull", R.pull_groupe, _adherence_de_base, "p", "Np")] if R.get("eta") else [])
    for cle, d, base, i, q in ruines:
        N0, scr, ccr, psi, A, aire = "N⁰Rk," + i, "scr," + q, "ccr," + q, "ψs," + q + ",g", "A" + i + ",N,g", d["A" + i]
        if R.ck[cle].active and R[cle].get("actif"):
            lignes.append(Texte(N0 + " = " + D.fmt(kn(d["N0"])) + " kN, " + scr + " = " + D.fmt(d["scr"]) + " mm, " + ccr + " = " + D.fmt(d["ccr"])
                                + " mm, ψre,N = " + D.fmt(d["psi_re"]) + " (" + D.renvoi(cle) + ")"))
        else:
            lignes += base(R, d) + [_psi_re(R, d["psi_re"])][len(N):]
        N.append(("NRk," + i + ",g", kn(d["NRk"])))
        v = dict(c=("cmin,g", d["cmin"]), cc=(ccr, d["ccr"]), N0=(N0, kn(d["N0"])), A=(A, aire), s=(scr, d["scr"]), ps=(psi, d["psi_s"]),
                 pre=("ψre,N", d["psi_re"]))
        lignes += _projection(R, R.tiges, (ccr, d["ccr"]), d["cmin"], aire, A, ",g" if i == "c" else ",pg", "cmin,g")[len(N) - 1:] + [
            AP.ecrit(psi, "min(1, 0.7 + 0.3*c/cc)", v, d["psi_s"], ""), AP.ecrit(N[-1][0], "N0*A/s**2*ps*pre", v, N[-1][1], "kN")]
    if len(N) > 1:
        lignes.append(Sub("NRk,g", "min(a, b)", dict(a=N[0], b=N[1]), min(N[0][1], N[1][1]), "kN"))
        N = [("NRk,g", lignes[-1].res)]
    lignes.append(Sub("VRd,cp", "k8*N/g", dict(k8=("k8", p["k8"]), N=N[0], g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
    ou = ("Toutes les tiges, sans excentrement ; " + _dit_k1(R, cone_g) + " ; k8 = " + D.fmt(p["k8"])
          + (" (hef < 60 mm)" if u.hef < 60 else " (hef ≥ 60 mm)"))
    return D.Developpement(c.key, ou, ([] if R.ck["edge"].active else v_ed) + lignes, D.fin(c, "Groupe", V[0], "VRd,cp"))


_CHAPITRES_CV = dict(cone=cone, pull=pull, edge=edge, pry=pry)


def _quotient(R, k, nom):
    """(lot DH, étape 4, K2.5) Le taux du chapitre ``k`` (cône, arrachement, bord, pry-out) écrit en QUOTIENT, tel que
    sa propre dernière ligne l'écrit (« ΣT/NRd,c », ses valeurs et leurs décimales : ``D.fin``, l'Ed saisi tel que
    saisi) ; None : un chapitre sans objet (son taux vaut 0) ou sans division à écrire (une résistance nulle)."""
    x = R.ck[k]
    if not x.active:
        return None
    eta = _CHAPITRES_CV[k](R, x).fin.eta
    return Sub(nom, eta.template, dict(eta.vals), x.eta, "", 3) if eta.template else None


def _rapport_repris(R, nom, a, b):
    """(K2.5) « βN = max(ηcône ; ηarr.) » : un max de RAPPORTS — sans les taux, max des QUOTIENTS (``sans``), jamais max
    de leurs valeurs ; ``a``, ``b`` : (symbole, clé du chapitre)."""
    def eta(k):
        x = R.ck[k]
        return (x.eta or 0.0) if x.active else 0.0
    s = Sub(nom, "max(a, b)", dict(a=(a[0], eta(a[1])), b=(b[0], eta(b[1]))), max(eta(a[1]), eta(b[1])), "", 3)
    q = {i: r for i, r in (("a", _quotient(R, a[1], a[0])), ("b", _quotient(R, b[1], b[0]))) if r is not None}
    return D.SubRapport(s.nom, s.template, s.vals, s.res, s.unit, s.nd, sans=ST.en_quotient(s, q) if q else None)


def cv(R, c):
    """Interaction traction / cisaillement du béton (EN 1992-4 §7.2.3.2) : βN^1,5 + βV^1,5 ≤ 1. βN et βV sont des
    RAPPORTS (K2.5) : la note sans les taux les écrit max des quotients de leurs chapitres, sans valeur ; la somme,
    ses termes en quotient (``acier/assemblages/note_a3_textes.interaction_sans``)."""
    def eta(k):
        x = R.ck[k]
        return (x.eta or 0.0) if x.active else 0.0
    bN, bV = max(eta("cone"), eta("pull")), max(eta("edge"), eta("pry"))
    lignes = []
    if max(bN, bV) < GRAND:
        lignes += [_rapport_repris(R, "βN", ("ηcône", "cone"), ("ηarr.", "pull")),
                   _rapport_repris(R, "βV", ("ηbord", "edge"), ("ηpry-out", "pry")),
                   Sub("Σ", "bN**1.5 + bV**1.5", dict(bN=("βN", bN), bV=("βV", bV)), c.Ed, "", 3)]
    else:
        lignes.append(Texte("βN = " + D.fmt(min(bN, 1e3)) + " ; βV = " + D.fmt(min(bV, 1e3)) + " : une résistance nulle "
                            "est sollicitée, Σ hors échelle",
                            sans="Une résistance nulle est sollicitée : Σ hors échelle"))
    # (lot DH, étape 4, P8 — K2.2) la ligne « où » est commune aux deux notes : sans le mot « taux », que la note sans
    # les taux n'écrit nulle part ; βN et βV sont les rapports Ed/Rd de leurs chapitres
    dits = [" ou ".join(nom + " (" + D.renvoi(k) + ")" for nom, k in paire if R.ck[k].active)
            for paire in ((("le cône", "cone"), ("l'arrachement", "pull")), (("le bord", "edge"), ("le pry-out", "pry")))]
    ou = "βN : " + dits[0] + " ; βV : " + dits[1] + " (rapports Ed/Rd de leurs chapitres)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Béton d'ancrage", "Σ", "limite"))
