# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du CALCUL MANUEL de la platine (``manuel/moteur.py``) pour la note A3
(contrat : ``acier/note_a3/developpement.py``). Les briques communes avec la vérification complète — le tronçon en T
d'un boulon, les épaisseurs requises, l'appui, les limites — sont celles de ``platine_beton/developpement.py`` ; l'acier
des boulons (en information) : ``developpement_tiges.py``.

Les grandeurs sont celles du moteur (``R.pire_tige``, ``R.pire_section``, ``R.console``, ``R.pire_appui``,
``R.plaque``…). Par leur valeur, avec ce qui les a produites : l'effort de chaque boulon (la répartition élastique), le
bras m jusqu'à l'appui le plus proche, le moment de la bande comprimée en console (la pression de la répartition, chaque
paroi reprenant celle qui lui est la plus proche), l'effort tranchant d'un boulon et ses pinces dans sa direction, les
épaisseurs requises (balayage de tp).

COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) : la
largeur de plaque L de la face d'une section (bp ou lp selon son orientation) — tenue par b ; le moment ΣT·m de la
section (les boulons qui tirent devant la face) — tenu par M et σ ; la contrainte σ et τ d'une section (``_sigma_vm``)
— tenues par σVM."""
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Limite, Sub, SubFixe, valeur
from acier.assemblages import developpement_briques as B
from .. import developpement as PC
from .. import developpement_tiges as TG
from .. import composants as CP

kn = TG.kn


def _rangee(t):
    """Le tronçon en T d'un boulon (``moteur.etat`` : ``tstub_rangee`` sur une rangée d'un boulon), au format d'une
    rangée de la vérification complète (``PC.longueurs``, ``PC.troncon``)."""
    return dict(t["ts"], liste=[dict(e_lat=t["e_lat"], s_min=t["s_min"], s_deux=t["s_deux"])], cap=t["cap"],
                dit_s="Σs : les arcs jusqu'aux deux boulons voisins, au bord de la platine (cône autour du rond)" if t["cercle"]
                else "Σs : les entraxes de part et d'autre, boulon du milieu")


def _ptl(R, c):
    u, t = R.u, R.pire_tige
    rg = _rangee(t)
    q = ""
    if R.elastique:
        lignes = PC.longueurs(rg, q)
        b, tp, T = 2.0 * t["leff1"], u.tp_u, t["T"]
        lignes += [Sub("σ", "6*T*1000*m/(b*tp**2)", dict(T=("T", T), m=("m", t["m"]), b=("2·Σleff,1", b), tp=("tp", tp)),
                       t["sig"], "N/mm²"),
                   Sub("τ", "T*1000/(b*tp)", dict(T=("T", T), b=("2·Σleff,1", b), tp=("tp", tp)), t["tau"], "N/mm²"),
                   Sub("σVM", "sqrt(s**2 + 3*t**2)", dict(s=("σ", t["sig"]), t=("τ", t["tau"])), t["svm"], "N/mm²")]
        ou = "Boulon " + str(t["i"] + 1) + " : bande 2·Σleff,1 (charnière du tronçon en T) fléchie sur le bras m"
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus sollicité", "σVM", "(fy/γM0)"))
    lignes, sym = PC.troncon(rg, u.tp_u, R.fy_p, u.gamma_M0, R.Ft_anc, R.As, R.d_a, u.t_g, q)
    ou = "Boulon " + str(t["i"] + 1) + " contre son appui le plus proche"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus sollicité", "T", sym))


def _pts(R, c):
    u, s = R.u, R.pire_section
    tp = u.tp_u
    lignes = []
    idx = list(s["idx"])
    T = [R.tiges[i]["T"] for i in idx]
    vals, termes = {}, []
    for k, (Ti, mi) in enumerate(zip(T, s["m"])):
        vals["T" + str(k)] = ("T" + str(idx[k] + 1), Ti)
        vals["m" + str(k)] = ("m" + str(idx[k] + 1), mi)
        termes.append("T" + str(k) + "*m" + str(k))
    lignes.append(Sub("M", "(" + " + ".join(termes) + ")/1000", vals, s["M"], "kNm"))
    if s.get("n") is not None:
        lignes.append(PC.largeur_section(s, u))
    else:
        lignes.append(Sub("b", "min(bp, lp, L + 2*m)", dict(bp=("bp", u.bp_u), lp=("lp", u.lp_u), L=("2·R", s["L"]),
                                                            m=("m", s["m_max"])), s["b"], "mm"))
    if R.elastique:
        sig = 6.0 * s["M"] * 1e6 / (s["b"] * tp ** 2)
        tau = s["V"] * 1e3 / (s["b"] * tp)
        lignes += [Sub("σ", "6*M*1e6/(b*tp**2)", dict(M=("M", s["M"]), b=("b", s["b"]), tp=("tp", tp)), sig, "N/mm²"),
                   Sub("τ", "V*1000/(b*tp)", dict(V=("ΣT", s["V"]), b=("b", s["b"]), tp=("tp", tp)), tau, "N/mm²"),
                   Sub("σVM", "sqrt(s**2 + 3*t**2)", dict(s=("σ", sig), t=("τ", tau)), s["svm"], "N/mm²")]
        fin = D.fin(c, "Section au nu", "σVM", "(fy/γM0)")
    else:
        lignes.append(PC.mpl_section(s, tp, R.fy_p, u.gamma_M0))
        fin = D.fin(c, "Section au nu", "M", "Mpl")
    ou = ("« " + s["nom"] + " » : boulon" + ("s " if len(idx) > 1 else " ") + ", ".join(str(i + 1) for i in idx)
          + " devant elle (diffusion à 45°)")
    return D.Developpement(c.key, ou, lignes, fin)


def _pc(R, c):
    k = R.console
    ou = ("mEd = ∫p·t dt sur la console au nu de « " + k["nom"] + " » : p au nu " + D.fmt(k["p0"]) + " N/mm², L = "
          + D.fmt(k["L"]) + " mm ; chaque paroi reprend la pression la plus proche")
    return D.Developpement(c.key, ou, [PC._mrd_console(R, c)], D.fin(c, "Platine comprimée", "mEd", "mRd"))


def _pb(R, c):
    u, a = R.u, R.pire_appui
    d0 = ("d0", R.d0)
    ab_t, ab_v = ["e1/(3*d0)"], dict(e1=("e1", a["e1"]), d0=d0, fub=("fub", R.f_ub), fu=("fu", R.fu_p))
    if a["p1"] != CP.INF:
        ab_t.append("p1/(3*d0) - 0.25")
        ab_v["p1"] = ("p1", a["p1"])
    k1_t, k1_v = ["2.8*e2/d0 - 1.7"], dict(e2=("e2", a["e2"]), d0=d0)
    if a["p2"] != CP.INF:
        k1_t.append("1.4*p2/d0 - 1.7")
        k1_v["p2"] = ("p2", a["p2"])
    lignes = [Sub("αb", "max(0, min(" + ", ".join(ab_t + ["fub/fu", "1"]) + "))", ab_v, a["ab"], ""),
              Sub("k1", "max(0, min(" + ", ".join(k1_t + ["2.5"]) + "))", k1_v, a["k1"], ""),
              Sub("Fb,Rd", "k1*ab*fu*d*tp/g/1000", dict(k1=("k1", a["k1"]), ab=("αb", a["ab"]), fu=("fu", R.fu_p),
                                                         d=("d", R.d_a), tp=("tp", u.tp_u), g=("γM2", u.gamma_M2)), c.Rd, "kN")]
    ou = ("Boulon " + str(a["i"] + 1) + ", le plus cisaillé : pinces et entraxes pris dans la direction de son effort "
          "(V partagé, torsion autour du centre du groupe, frottement déduit)")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus cisaillé", "Fv,Ed", "Fb,Rd"))


def _tpq(R, c):
    crit = [("t_T", "tT", "boulons (" + ("Von Mises de la bande" if R.elastique else "tronçon en T") + ")"),
            ("t_S", "tS", "sections au nu des parois"), ("t_c", "tc", "console comprimée"),
            ("t_b", "tb", "pression diamétrale")]
    return D.Developpement(c.key, PC.OU_EPAISSEUR, PC.epaisseurs(R.plaque, crit), D.fin(c, "Platine", "treq", "tp"))


def _ta(R, c):
    return TG.ta(R, c, complet=False)


def _tv(R, c):
    return TG.tv(R, c, complet=False)


def _tvn(R, c):
    return TG.tvn(R, c, complet=False)


def _ncp(R, c):
    """N ≤ fjd·Aeff, l'aire de la bande c (``R.A_bandes``) : celle de la vérification complète, sauf avec « Toute la platine »."""
    lignes = [PC._c(R), valeur("Aeff", R.A_bandes, "mm²"),
              Sub("NRd", "f*A/1000", dict(f=("fjd", R.fjd), A=("Aeff", R.A_bandes)), c.Rd, "kN")]
    return D.Developpement(c.key, "Compression centrée ; Aeff : parois élargies de c, découpées par la platine", lignes,
                           D.fin(c, "Béton d'appui", "NEd", "NRd"))


DEVELOPPEMENTS = dict(tpq=_tpq, ptl=_ptl, pts=_pts, pc=_pc, pb=_pb, ta=_ta, tv=_tv, tvn=_tvn, bet=PC._bet, ncp=_ncp)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return DEVELOPPEMENTS[c.key](R, c)


def limites(R):
    """« Limites » : la platine (fy/γM0 ; fu/γM2, pression diamétrale), les boulons (en information), le béton
    d'appui et le mortier."""
    u = R.u
    g0, g2 = B.coef("γM0", u.gamma_M0), B.coef("γM2", u.gamma_M2)          # (coefficients SAISIS : ``B.coef``, reliquat 48)
    piece = B.designation("Platine", "", u.nuance_pl, R.fy_p, R.fu_p) + ", tp = " + D.fmt(u.tp_u) + " mm"
    out = [Limite(piece, "flexion", SubFixe("fy/γM0", "fy/g", dict(fy=("fy", R.fy_p), g=g0), R.fy_p / u.gamma_M0, "N/mm²", 1)),
           Limite(piece, "pression diamétrale", SubFixe("fu/γM2", "fu/g", dict(fu=("fu", R.fu_p), g=g2), R.fu_p / u.gamma_M2,
                                                         "N/mm²", 1))]
    out += PC.limites_tiges(R, "Boulons " + str(u.ancr) + " " + str(u.classe_boulon) + " (information)", complet=False)
    return out + PC.limites_beton(R)

