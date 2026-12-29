# -*- coding: utf-8 -*-
"""Le développement des TIGES du pied de poteau pour la note A3 (contrat : ``acier/note_a3/developpement.py``) — l'acier
des tiges (EN 1993-1-8 Tableau 3.4 et §6.2.2, EN 1992-4 §7.2.1.3 et §7.2.2.3) et le béton d'ancrage (EN 1992-4 §7.2.1
et §7.2.2 : cône, arrachement ou adhérence, bord, pry-out, interaction), pour les deux modes du pied : la
vérification complète (``moteur.py``) et le calcul manuel (``manuel/moteur.py``, l'acier des boulons en information).

Les grandeurs sont celles du moteur (``R.Ft_EC3``, ``R.N_Rd_s``, ``R.F2vb``, ``R.VRd_s``, ``R.cone``, ``R.pull``,
``R.bord``, ``R.pryout``…). COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne
qui les emploie) :

- le bras de levier du cisaillement d'une tige (``composants.tige_cisaillement_EN1992_4``) : ds, Wel, MRk,s, l — tenus
  par VRd,s,M ;
- l'excentrement eN,x, eN,y de la traction du groupe tendu (``moteur.compute``) — tenu par ψec,N et NRk,c ;
- les distances latérales c2 du bord retenu (``moteur.compute`` : les quatre bords candidats) — tenues par ψs,V ;
  α et β de V⁰Rk,c — tenus par V⁰Rk,c ;
- le cône du groupe ENTIER, sans excentrement, du pry-out (``composants.cone_beton`` sur toutes les tiges, comme
  ``moteur.compute``) — tenu par VRd,cp ;
- la tige qui gouverne l'interaction traction / cisaillement (``moteur.compute``) — tenue par Σ ;
- fctd de l'adhérence d'une crosse (``composants.adherence_crosse``) — tenue par la limite fbd."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as ST
from acier.note_a3.developpement import Sub, Texte
from acier.assemblages import ed_saisi as ES
from . import composants as CP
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


def ta(R, c, complet=True):
    """Traction d'une tige, acier : min(Ft,Rd ; NRd,s ; adhérence) — la tige la plus tendue (répartition élastique)."""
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
    lignes.append(Sub("Ft,anc", "min(" + ", ".join(modes) + ")", modes, c.Rd, "kN"))
    ou = "Tige la plus tendue (répartition élastique : platine rigide, tiges tendues seules)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus tendue", "Tmax", "Ft,anc"))


def _v_tige(R, lignes):
    """V = √(Vx² + Vy²), Ff,Rd, et l'effort tranchant d'une tige — V/n, frottement déduit (EC3) ou non (EN 1992-4) ;
    sous une torsion, la part de chaque tige vient du moteur (T·r/Σr² autour du centre du groupe)."""
    u = R.u
    V = math.hypot(u.Vx_Ed, u.Vy_Ed)
    if u.Vx_Ed and u.Vy_Ed:
        lignes.append(Sub("VEd", "sqrt(Vx**2 + Vy**2)", dict(Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed)), V, "kN"))
        vs = ("VEd", V)
    else:
        vs = ("Vy,Ed" if u.Vy_Ed else "Vx,Ed", abs(u.Vy_Ed or u.Vx_Ed))
    ff = kn(R.Ff_Rd)
    if R.Ff_Rd > 0:
        lignes.append(Sub("Ff,Rd", "Cf*N", dict(Cf=("Cf,d", u.C_f), N=("NEd", max(0.0, u.N_Ed))), ff, "kN"))
    n = ("n", R.n_t)
    tors = R.T_G if "T_G" in R else u.T_Ed          # calcul manuel : autour du centre du groupe (N excentré compris)
    if abs(tors) > 1e-12:
        lignes.append(Texte("Torsion " + D.fmt(tors) + " kNm autour du centre du groupe : part T·r/Σr² de chaque tige "
                            "(moteur) ; Vt,Ed = " + D.fmt(R.V_t_ec3) + " kN (EC3)"
                            + ("" if "T_G" in R else ", " + D.fmt(R.V_t_en) + " kN (EN 1992-4)")))
        return vs
    if R.Ff_Rd > 0:
        lignes.append(Sub("Vt,Ed", "max(0, V - Ff)/n", dict(V=vs, Ff=("Ff,Rd", ff), n=n), R.V_t_ec3, "kN"))
    else:
        lignes.append(Sub("Vt,Ed", "V/n", dict(V=vs, n=n), R.V_t_ec3, "kN"))
    return vs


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
    if R.f_yb > 0 and R.f_ub <= 800.0 and R.f_yb / R.f_ub <= 0.8 + 1e-12:
        lignes.append(Sub("γMs,V", "max(1.25, fu/fy)", dict(fu=fuk, fy=fyk), R.gamma_Ms_V, ""))
    else:
        lignes.append(Texte("γMs,V = 1,5 (fuk > 800 N/mm² ou fyk/fuk > 0,8)"))
    g = ("γMs,V", R.gamma_Ms_V)
    if R.get("eta") and u.eta_vrks > 0:
        lignes.append(Sub("VRd,s,0", "V/g", dict(V=("VRk,s", u.eta_vrks), g=g), kn(R.VRd_s0), "kN"))
    else:
        lignes.append(Sub("VRd,s,0", "k6*As*fu/g/1000", dict(k6=("k6", k6), As=("As", R.As), fu=fuk, g=g), kn(R.VRd_s0),
                          "kN"))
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
               Sub("MRk,s", "1.2*W*fu*max(0, 1 - N/NRd)/1e6", dict(W=("Wel", wel), fu=fuk, N=("Tmax", R.T_max),
                                                                   NRd=("NRd,s", kn(nrd))), mrk / 1e6, "kNm"),
               Sub("l", "d/2 + tg", dict(d=("d", R.d_a), tg=("tg", u.t_g)), l_, "mm"),
               Sub("VRd,s,M", "2*M*1e6/l/g/1000", dict(M=("MRk,s", mrk / 1e6), l=("l", l_), g=g), kn(R.VRd_sM), "kN"),
               Sub("VRd,s", "min(V0, VM)", dict(V0=("VRd,s,0", kn(R.VRd_s0)), VM=("VRd,s,M", kn(R.VRd_sM))),
                   kn(R.VRd_s), "kN")]


def tv(R, c, complet=True):
    """Cisaillement d'une tige, acier. Vérification complète : max(Vt,Ed/F2,vb,Rd ; Vt,Ed,EN/VRd,s) ; calcul manuel :
    Vt,Ed/F2,vb,Rd (EC3, frottement déduit), en information."""
    lignes = []
    vs = _v_tige(R, lignes)
    _f2vb(R, lignes)
    if not complet:
        ou = "Boulon le plus cisaillé : V partagé, frottement déduit (information)"
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus cisaillé", "Vt,Ed", "F2,vb,Rd"))
    if abs(R.u.T_Ed) <= 1e-12:
        lignes.append(Sub("Vt,Ed,EN", "V/n", dict(V=vs, n=("n", R.n_t)), R.V_t_en, "kN"))
    _vrds(R, lignes)
    a = (R.V_t_ec3 / kn(R.F2vb)) if R.F2vb > 0 else None
    b = (R.V_t_en / kn(R.VRd_s)) if R.VRd_s > 0 else None
    if a is not None and b is not None:
        lignes.append(Sub("Σ", "max(V1/F2, V2/VR)", dict(V1=("Vt,Ed", R.V_t_ec3), F2=("F2,vb,Rd", kn(R.F2vb)),
                                                         V2=("Vt,Ed,EN", R.V_t_en), VR=("VRd,s", kn(R.VRd_s))),
                          c.Ed, "", 3))
    else:
        lignes.append(Texte("Une résistance nulle est sollicitée : le moteur pose Σ hors échelle"))
    ou = "Tige la plus cisaillée : EC3 frottement déduit, EN 1992-4 sans frottement"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus cisaillée", "Σ", "limite"))


def _vrds_tige(R, t, lignes):
    """VRd,s d'UNE tige (``moteur.compute`` : ``t["VRd_s"]``), sa propre traction dans MRk,s quand il y a un bras de levier ;
    rend (symbole, valeur). La tige la plus tendue : la valeur du chapitre « Cisaillement »."""
    if not R.levier_v or abs(t["T"] - R.T_max) < 1e-9:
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
    lignes = [Sub("ΣEC3", "V/F2 + T/(1.4*Ft)", dict(V=("Vt,Ed", t["V_ec3"]), F2=("F2,vb,Rd", kn(R.F2vb)),
                                                    T=("Ft,Ed", t["T"]), Ft=("Ft,Rd", kn(R.Ft_EC3))), i_ec3, "", 3)]

    def dite(t_, v):
        return ("tige (" + ES.saisie(t_["x"], 0) + " ; " + ES.saisie(t_["y"], 0) + ") : Ft,Ed = " + D.fmt(t_["T"]) + " kN, Vt,Ed = "
                + D.fmt(t_[v]) + " kN")
    if not complet:
        ou = "Tige la plus sollicitée en traction et cisaillement : Ft,Ed = " + D.fmt(t["T"]) + " kN, Vt,Ed = " + D.fmt(t["V_ec3"]) + " kN"
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus sollicitée", "ΣEC3", "limite"))
    b = R.tige_en
    ou = "Chaque interaction sur la tige où elle est la plus grande. EN 1993-1-8, " + dite(t, "V_ec3") + ". EN 1992-4, " + dite(b, "V_en")
    if b["VRd_s"] > 0:
        meme = abs(b["T"] - t["T"]) < 1e-9
        sym, vrd = _vrds_tige(R, b, lignes)
        lignes.append(Sub("ΣEN", "(T/NRd)**2 + (V/VRd)**2", dict(T=("Ft,Ed" if meme and sym == "VRd,s" else "Ft,Ed,i", b["T"]),
                                                                 NRd=("NRd,s", kn(R.N_Rd_s)), V=("Vt,Ed,EN", b["V_en"]),
                                                                 VRd=(sym, vrd)), b["i_en"], "", 3))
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
    """Ce que la note dit du groupe vérifié : (la phrase, l'élément, le symbole de son effort, « les carrés … centrés sur … »)."""
    if not d.get("idx"):
        return "Groupe des tiges tendues", "Groupe tendu", "ΣT", "réunion des carrés " + scr + " centrés sur les tiges tendues, coupés"
    qui = ", ".join("(" + ES.saisie(t["x"], 0) + " ; " + ES.saisie(t["y"], 0) + ")" for t in _groupe(R, d))
    if len(d["idx"]) == 1:
        return ("Cônes séparés (entraxes d'au moins " + scr + ") : chaque tige porte seule son effort, la plus sollicitée est " + qui,
                "Tige la plus sollicitée", "T", "carré " + scr + " centré sur la tige, coupé")
    return ("Cônes séparés (entraxes d'au moins " + scr + ") : le groupe le plus sollicité, tiges " + qui, "Groupe le plus sollicité", "ΣT",
            "réunion des carrés " + scr + " centrés sur ces tiges, coupés")


def _excentrement(R, d):
    """eN,x, eN,y : la résultante de traction du groupe vérifié par rapport à son centre (``composants.excentrement``)."""
    ts = _groupe(R, d)
    return CP.excentrement([t["T"] for t in ts], [t["x"] for t in ts], [t["y"] for t in ts])


def _psi(R, d, A_sym, A0_sym, s_sym, c_sym, ccr):
    """ψs et ψre d'une aire projetée (``composants``), avec scr, ccr et l'aire de référence."""
    u = R.u
    return [Sub(A0_sym, "s**2", dict(s=(s_sym, d["scr"])), d["Ac0"] if "Ac0" in d else d["Ap0"], "mm²"),
            Sub("ψs,N", "min(1, 0.7 + 0.3*c/cc)", dict(c=("cmin", d["cmin"]), cc=(c_sym, ccr)), d["psi_s"], ""),
            Sub("ψre,N", "min(1, 0.5 + h/200)", dict(h=("hef", u.hef)), d["psi_re"], "")]


def _psi_ec(R, d, s_sym):
    ex, ey = _excentrement(R, d)
    return Sub("ψec,N", "1/(1 + 2*abs(ex)/s)/(1 + 2*abs(ey)/s)", dict(ex=("eN,x", ex), ey=("eN,y", ey), s=(s_sym, d["scr"])),
               d["psi_ec"], "")


def cone(R, c):
    """Cône de béton du groupe tendu (EN 1992-4 §7.2.1.4)."""
    u, k = R.u, R.cone
    if not k.get("actif"):
        return D.Developpement(c.key, "Aucune tige tendue", [Texte("sans tige tendue, pas de cône")],
                               D.fin(c, "Groupe tendu", "ΣT", "NRd,c"))
    qui, element, T, carres = _dit_groupe(R, k, "scr,N")
    lignes = [Sub("N⁰Rk,c", "k1*sqrt(fck)*h**1.5/1000", dict(k1=("k1", k["k1"]), fck=("fck", R.fck), h=("hef", u.hef)),
                  kn(k["N0"]), "kN"),
              Sub("scr,N", "3*h", dict(h=("hef", u.hef)), k["scr"], "mm"),
              Sub("ccr,N", "1.5*h", dict(h=("hef", u.hef)), k["ccr"], "mm"),
              Texte("Ac,N = " + D.fmt(k["Ac"]) + " mm² (" + carres + " aux bords du massif)")]
    lignes += _psi(R, k, "Ac,N", "A⁰c,N", "scr,N", "ccr,N", k["ccr"])
    lignes.append(_psi_ec(R, k, "scr,N"))
    lignes.append(Sub("NRk,c", "N0*A/A0*ps*pre*pec", dict(N0=("N⁰Rk,c", kn(k["N0"])), A=("Ac,N", k["Ac"]),
                                                         A0=("A⁰c,N", k["Ac0"]), ps=("ψs,N", k["psi_s"]),
                                                         pre=("ψre,N", k["psi_re"]), pec=("ψec,N", k["psi_ec"])),
                      kn(k["NRk"]), "kN"))
    lignes.append(Sub("NRd,c", "N/g", dict(N=("NRk,c", kn(k["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
    ou = (qui + (" ; k1 " if k.get("idx") else ", k1 ") + ("de l'ETA" if (R.get("eta") and u.eta_k1 > 0) else
                                                          ("fissuré" if R.fiss else "non fissuré")) + ", ψM,N = 1 (conservatif)")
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


def pull(R, c):
    """Arrachement (tête), adhérence (crosse) ou rupture combinée (tige scellée de l'ETA)."""
    u = R.u
    sorte = _tete(R)
    if sorte == "crosse":
        lignes = [Sub("Ft,bond,Rd", "pi*d*h*f/1000", dict(d=("d", R.d_a), h=("hef", u.hef), f=("fbd", R.fbd)), c.Rd, "kN")]
        return D.Developpement(c.key, "Tige à crosse la plus tendue ; la crosse n'est pas comptée", lignes,
                               D.fin(c, "Tige la plus tendue", "Tmax", "Ft,bond,Rd"))
    if sorte == "eta":
        p = R.pull
        if not p.get("actif"):
            return D.Developpement(c.key, "Aucune tige tendue", [Texte("sans tige tendue, pas d'arrachement")],
                                   D.fin(c, "Groupe tendu", "ΣT", "NRd,p"))
        qui, element, T, carres = _dit_groupe(R, p, "scr,Np")
        lignes = [Sub("N⁰Rk,p", "pi*d*h*t/1000", dict(d=("d", R.d_a), h=("hef", u.hef), t=("τRk", u.eta_tau)), kn(p["N0"]),
                      "kN")] + _scr_np(R, p) + [
                  Sub("ccr,Np", "s/2", dict(s=("scr,Np", p["scr"])), p["ccr"], "mm"),
                  Texte("Ap,N = " + D.fmt(p["Ap"]) + " mm² (" + carres + " aux bords du massif)")]
        lignes += _psi(R, p, "Ap,N", "A⁰p,N", "scr,Np", "ccr,Np", p["ccr"])
        lignes.append(_psi_ec(R, p, "scr,Np"))
        lignes.append(Sub("NRk,p", "N0*A/A0*ps*pre*pec", dict(N0=("N⁰Rk,p", kn(p["N0"])), A=("Ap,N", p["Ap"]),
                                                             A0=("A⁰p,N", p["Ap0"]), ps=("ψs,N", p["psi_s"]),
                                                             pre=("ψre,N", p["psi_re"]), pec=("ψec,N", p["psi_ec"])),
                          kn(p["NRk"]), "kN"))
        lignes.append(Sub("NRd,p", "N/g", dict(N=("NRk,p", kn(p["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
        ou = (qui + " ; " if p.get("idx") else "Groupe des tiges scellées tendues : ") + "τRk de l'ETA, ψg,Np = 1 (conservatif)"
        return D.Developpement(c.key, ou, lignes, D.fin(c, element, T, "NRd,p"))
    p = R.pull
    lignes = [Sub("Ah", "pi/4*(dh**2 - d**2)", dict(dh=("dh", u.d_h), d=("d", R.d_a)), p["Ah"], "mm²"),
              Sub("NRk,p", "k2*A*fck/1000", dict(k2=("k2", p["k2"]), A=("Ah", p["Ah"]), fck=("fck", R.fck)), kn(p["NRk"]),
                  "kN"),
              Sub("NRd,p", "N/g", dict(N=("NRk,p", kn(p["NRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN")]
    ou = "Tête de la tige la plus tendue, k2 " + ("fissuré" if R.fiss else "non fissuré")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus tendue", "Tmax", "NRd,p"))


def _bords(R):
    """Les quatre bords candidats (``moteur.compute``) : (c1, c2a, c2b)."""
    u = R.u
    xs, ys = sorted({t["x"] for t in R.tiges}), sorted({t["y"] for t in R.tiges})
    return [(u.bc_u / 2 - xs[-1], u.lc_u / 2 + ys[0], u.lc_u / 2 - ys[-1]),
            (u.bc_u / 2 + xs[0], u.lc_u / 2 + ys[0], u.lc_u / 2 - ys[-1]),
            (u.lc_u / 2 - ys[-1], u.bc_u / 2 + xs[0], u.bc_u / 2 - xs[-1]),
            (u.lc_u / 2 + ys[0], u.bc_u / 2 + xs[0], u.bc_u / 2 - xs[-1])]


def edge(R, c):
    """Rupture du bord du massif en cisaillement (EN 1992-4 §7.2.2.5), au bord retenu par le moteur."""
    u, b = R.u, R.bord
    lignes = []
    V = math.hypot(u.Vx_Ed, u.Vy_Ed)
    if u.Vx_Ed and u.Vy_Ed:
        lignes.append(Sub("VEd", "sqrt(Vx**2 + Vy**2)", dict(Vx=("Vx,Ed", u.Vx_Ed), Vy=("Vy,Ed", u.Vy_Ed)), V, "kN"))
    if b.get("VRk", 0) <= 0 or "c1" not in b:
        lignes.append(Texte("c1 ≤ 0 : la tige est au bord du massif, VRd,c = 0"))
        return D.Developpement(c.key, "Bord du massif le plus proche", lignes, D.fin(c, "Bord du massif", "VEd", "VRd,c"))
    c1, lf, d = b["c1"], b["lf"], R.d_a
    k9 = 1.7 if R.fiss else 2.4
    al, be = 0.1 * (lf / c1) ** 0.5, 0.1 * (d / c1) ** 0.2
    c2 = next((min(a_, b_) for c1_, a_, b_ in _bords(R) if abs(c1_ - c1) < 1e-9
               and abs(min(1.0, 0.7 + 0.3 * min(a_, b_) / (1.5 * c1)) - b["psi_s"]) < 1e-12), None)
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
               Texte("Ac,V = " + D.fmt(b["Ac"]) + " mm² (min(1,5·c1 ; c2) de part et d'autre de la rangée, entraxes ≤ "
                     "3·c1, sur une hauteur min(1,5·c1 ; hc))")]
    if c2 is not None:
        lignes.append(Sub("ψs,V", "min(1, 0.7 + 0.3*c2/(1.5*c1))", dict(c2=("c2", c2), c1=("c1", c1)), b["psi_s"], ""))
    else:
        lignes.append(Texte("ψs,V = " + D.fmt(b["psi_s"]) + " (c2 du bord retenu par le moteur)"))
    lignes += [Sub("ψh,V", "max(1, sqrt(1.5*c1/h))", dict(c1=("c1", c1), h=("hc", u.hc_u)), b["psi_h"], ""),
               Sub("VRk,c", "V0*A/A0*ps*ph", dict(V0=("V⁰Rk,c", kn(b["V0"])), A=("Ac,V", b["Ac"]), A0=("A⁰c,V", b["Ac0"]),
                                                  ps=("ψs,V", b["psi_s"]), ph=("ψh,V", b["psi_h"])), kn(b["VRk"]), "kN"),
               Sub("VRd,c", "V/g", dict(V=("VRk,c", kn(b["VRk"])), g=("γMc", u.gamma_Mc)), c.Rd, "kN")]
    ou = ("Bord le plus défavorable, rangée la plus proche (trous normaux), k9 " + ("fissuré" if R.fiss else "non fissuré")
          + " ; ψec,V = ψα,V = ψre,V = 1")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Bord du massif", "VEd", "VRd,c"))


def pry(R, c):
    """Pry-out du groupe entier (EN 1992-4 §7.2.2.4) : VRk,cp = k8·NRk,c, sans excentrement ; tige scellée : k8 fois la plus petite
    des deux ruines, le cône ou l'arrachement combiné."""
    u, p = R.u, R.pryout
    k1 = u.eta_k1 if (R.get("eta") and u.eta_k1 > 0) else None
    g = CP.cone_beton(u.hef, R.fck, R.fiss, [t["x"] for t in R.tiges], [t["y"] for t in R.tiges], u.bc_u, u.lc_u, 0.0,
                      0.0, u.gamma_Mc, k1=k1)
    lignes = [Sub("N⁰Rk,c", "k1*sqrt(fck)*h**1.5/1000", dict(k1=("k1", g["k1"]), fck=("fck", R.fck), h=("hef", u.hef)),
                  kn(g["N0"]), "kN"),
              Texte("Ac,N,g = " + D.fmt(g["Ac"]) + " mm² (réunion des carrés scr,N centrés sur toutes les tiges, coupés aux "
                    "bords du massif)"),
              Sub("ψs,N,g", "min(1, 0.7 + 0.3*c/cc)", dict(c=("cmin,g", g["cmin"]), cc=("ccr,N", g["ccr"])), g["psi_s"], ""),
              Sub("NRk,c,g", "N0*A/s**2*ps*pre", dict(N0=("N⁰Rk,c", kn(g["N0"])), A=("Ac,N,g", g["Ac"]), s=("scr,N", g["scr"]),
                                                      ps=("ψs,N,g", g["psi_s"]), pre=("ψre,N", g["psi_re"])),
                  kn(g["NRk"]), "kN")]
    N = ("NRk,c,g", kn(g["NRk"]))
    if R.get("eta"):
        a = R.pull_groupe
        N = ("NRk,g", kn(min(g["NRk"], a["NRk"])))
        lignes += [Sub("N⁰Rk,p", "pi*d*h*t/1000", dict(d=("d", R.d_a), h=("hef", u.hef), t=("τRk", u.eta_tau)), kn(a["N0"]), "kN")] \
            + _scr_np(R, a) + [
                Texte("Ap,N,g = " + D.fmt(a["Ap"]) + " mm² (réunion des carrés scr,Np centrés sur toutes les tiges, coupés aux bords du "
                      "massif)"),
                Sub("ccr,Np", "s/2", dict(s=("scr,Np", a["scr"])), a["ccr"], "mm"),
                Sub("ψs,Np,g", "min(1, 0.7 + 0.3*c/cc)", dict(c=("cmin,g", a["cmin"]), cc=("ccr,Np", a["ccr"])), a["psi_s"], ""),
                Sub("NRk,p,g", "N0*A/s**2*ps*pre", dict(N0=("N⁰Rk,p", kn(a["N0"])), A=("Ap,N,g", a["Ap"]), s=("scr,Np", a["scr"]),
                                                        ps=("ψs,Np,g", a["psi_s"]), pre=("ψre,N", a["psi_re"])), kn(a["NRk"]), "kN"),
                Sub("NRk,g", "min(a, b)", dict(a=("NRk,c,g", kn(g["NRk"])), b=("NRk,p,g", kn(a["NRk"]))), N[1], "kN")]
    lignes.append(Sub("VRd,cp", "k8*N/g", dict(k8=("k8", p["k8"]), N=N, g=("γMc", u.gamma_Mc)), c.Rd, "kN"))
    ou = "Toutes les tiges, sans excentrement ; k8 = " + D.fmt(p["k8"]) + (" (hef < 60 mm)" if u.hef < 60 else " (hef ≥ 60 mm)")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Groupe", "VEd", "VRd,cp"))


_CHAPITRES_CV = {"cone": lambda R, x: cone(R, x), "pull": lambda R, x: pull(R, x), "edge": lambda R, x: edge(R, x),
                 "pry": lambda R, x: pry(R, x)}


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
    ou = "βN : le cône ou l'arrachement ; βV : le bord ou le pry-out (rapports Ed/Rd de leurs chapitres)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Béton d'ancrage", "Σ", "limite"))
