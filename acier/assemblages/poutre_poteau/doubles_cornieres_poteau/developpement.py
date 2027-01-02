# -*- coding: utf-8 -*-
"""Le développement de chaque vérification des DOUBLES CORNIÈRES SUR POTEAU pour la note A3 (contrat :
``acier/note_a3/developpement.py``).

La brique de la famille (``poutre_poutre/doubles_cornieres/developpement.py``) écrit les vérifications communes, sur
une VUE de ``R`` qui porte le drapeau des corrections C1–C7 (ce moteur les applique toujours : bloc de l'aile A,
traction des cordons P, effort du tronçon en T). Ici, les siennes et celles que le poteau ou le chaînage changent :
pression diamétrale sur l'aile ou l'âme du poteau (t = tf,P ou tw,P, pince au bout d'aile, gauge p3), traction des
boulons P et poinçonnement (γ de la situation : γM2, ou γMu en chaînage), glissement du groupe P (Ft,Ed de l'ELU),
tronçon en T des ailes A et de l'aile du poteau, âme du poteau en traction, sections nettes et blocs en traction
(γM2,net ou γMu), boulons et cordons en chaînage. Les grandeurs sont celles du moteur ; les deux intermédiaires
qu'il ne garde pas (Mpl,2 de l'aile du poteau, fvw,u des cordons) sont nommés ici avec sa formule."""
import math
from dataclasses import replace

from acier.js import AttrDict, mn
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Sub, fmt
from acier.assemblages import developpement_briques as B
from acier.assemblages import trous as TR
from acier.assemblages.developpement_briques import gamma_net
from acier.assemblages.poutre_poutre.doubles_cornieres import developpement as FAMILLE
from acier.assemblages import ed_saisi as ES

S3 = math.sqrt(3)


def vue(R):
    """``R`` vu par la brique de la famille : le moteur sur poteau applique toujours les corrections C1–C7, et l'effort
    normal qu'il combine à VEd est ``R.N_elu`` (nul en chaînage : la force de chaînage est vérifiée seule, par les
    lignes propres de ce module)."""
    v = AttrDict(R)
    v.corrections = "C1-C7 (poteau)"
    v.u = AttrDict(R.u)
    v.u.N_Ed = R.N_elu
    return v


def _gB(R):
    """Le γ des boulons et des cordons : γM2 à l'ELU, γMu en chaînage."""
    return ("γMu", R.u.gamma_Mu) if R.tying else ("γM2", R.u.gamma_M2)


def _gT(R):
    """Le γ des sections nettes en traction : γM2 (net) à l'ELU, γMu en chaînage."""
    return ("γMu", R.u.gamma_Mu) if R.tying else gamma_net(R.u)


def _pdP(R, c):
    piece = ("Aile du poteau (pince au bout d'aile e, pas de bord vertical)" if R.aile
             else "Âme du poteau (aucun bord libre)")
    return FAMILLE.portance(R, c, "P", "P", piece, "tf,P" if R.aile else "tw,P", R.t_appui, R.fu_P, None,
                            R.e_P_fl if R.aile else None, "e1", "e", p3=R.p_3)


def _bt_P(R, c):
    g = _gB(R)
    ft = Sub("Ft,Rd", "0.9*fub*As/g/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b), g=g), R.Ft_Rd_g, "kN")
    bp = Sub("Bp,Rd", "0.6*pi*dm*tc*fu/g/1000", dict(dm=("dm", R.d_m), tc=("tc", R.t_C), fu=("fu,c", R.fu_C), g=g),
             R.Bp_Rd, "kN")
    if R.tying:
        fted = Sub("Ft,Ed", "N/(2*n)", dict(N=("NEd", R.N_ty), n=("n", R.n_P)), R.Ft_P, "kN")
    else:
        fted = FAMILLE.subs_ecran(vue(R), c)[2]
    frd = Sub("FRd", "min(FtRd, BpRd)", dict(FtRd=("Ft,Rd", R.Ft_Rd_g), BpRd=("Bp,Rd", R.Bp_Rd)), c.Rd, "kN")
    ou = ("Boulon le plus tendu" + (" — chaînage, la force NEd seule (γMu)" if R.tying else " sous NEd, MEd et HEd·z")
          + " · poinçonnement de l'aile A sous la tête ou l'écrou"
          + (" (celui du poteau : " + D.renvoi("ppP") + ")" if R.ck.get("ppP") is not None and R.ck["ppP"].active else ""))
    return D.Developpement(c.key, ou, [fted, ft, bp, frd], D.fin(c, "Boulon le plus tendu", "Ft,Ed", "FRd"))


def _gl_P(R, c):
    u = R.u
    catB = u.cat == "B"
    g3 = ("γM3,ser", u.gamma_M3s) if catB else ("γM3", u.gamma_M3)
    ks = u.k_ser if catB else 1
    lignes = [*FAMILLE.sans_traction(R.Ft_elu),
              Sub("Fp,C", "0.7*fub*As/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b)), R.Fp_C, "kN"),
              Sub("Fs,Rd", "ks*mu*(FpC - 0.8*FtEd*kser)/gM3",
                  dict(ks=("ks", u.k_s), mu=("μ", u.mu_s), FpC=("Fp,C", R.Fp_C), FtEd=("Ft,Ed", R.Ft_elu), kser=("kser", ks),
                       gM3=g3), c.Rd, "kN"),
              B.effort_glissement(R.F_P, c, "bv_P", ks if catB else None)]
    ou = ("Catégorie " + str(u.cat) + (" : glissement à l'ELS (effort ELU × kser)" if catB else " : glissement à l'ELU")
          + " · groupe P, 1 surface de frottement, traction Ft,Ed de l'ELU")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Glissement", "Fs,Ed", "Fs,Rd"))


def _tsA(R, c):
    u = R.u
    f = ("fu", R.fu_C) if R.tying else ("fy", R.fy_C)
    g = _gB(R) if R.tying else ("γM0", u.gamma_M0)
    if R.bolt_P:
        dev = FAMILLE.developpement(vue(R), c)
        autres = {"Mpl": Sub("Mpl", "0.25*leff*tc**2*f/g/1e6", dict(leff=("Σleff", R.leff_T), tc=("tc", R.t_C), f=f, g=g),
                             R.Mpl_T, "kNm"),
                  "ΣFt,Rd": Sub("ΣFt,Rd", "2*n1*FtRd", dict(n1=("n1", R.n1_P), FtRd=("Ft,Rd", R.Ft_Rd_g)), R.SFt_T, "kN")}
        if R.aile:                        # emin : la plus petite pince des DEUX pièces (e : le bout de l'aile du poteau)
            autres["n"] = Sub("n", "min(e2, e, 1.25*m)", dict(e2=("e2", R.e2a_P), e=("e", R.e_P_fl), m=("m", R.m_T)), R.n_T,
                              "mm")
        dev.lignes = [autres.get(x.nom, x) if isinstance(x, Sub) else x for x in dev.lignes]
        if R.tying:
            dev.ou += " — chaînage : fu/γMu"
        return dev
    lignes = [Sub("m", "bA - tc - 0.8*rc", dict(bA=("bA", R.b_A), tc=("tc", R.t_C), rc=("rc", R.r_C)), R.m_wA, "mm"),
              Sub("Mpl", "0.25*hc*tc**2*f/g/1e6", dict(hc=("hc", R.L_C), tc=("tc", R.t_C), f=f, g=g), R.Mpl_wA, "kNm"),
              Sub("NRd", "2*Mpl*1000/m", dict(Mpl=("Mpl", R.Mpl_wA), m=("m", R.m_wA)), c.Rd, "kN")]
    if R.tying:
        lignes.insert(0, Sub("NT", "N", dict(N=("NEd", R.N_ty)), c.Ed, "kN"))
    else:
        lignes.insert(0, Sub("NT", "2*qn*Lw/1000", dict(qn=("qn", R.qn_P), Lw=("ΣL", R.Lw_P)), c.Ed, "kN"))
    ou = ("Ailes A soudées : l'aile fléchit du talon au cordon de bout d'aile (rotule plastique au talon)"
          + (" — chaînage : fu/γMu" if R.tying else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rotule au talon", "NT", "NRd"))


def _tn(R, c):
    aileB = c.key == "tnB"
    t_sym, t, fu = (("tc", R.t_C, R.fu_C) if aileB else ("tw", R.tw_S, R.fu_S))
    anet = t * (R.L_C - R.n1_S * R.d_0)
    lignes = [Sub("Anet", "t*(hc - n1*d0)", dict(t=(t_sym, t), hc=("hc", R.L_C), n1=("n1", R.n1_S), d0=("d0", R.d_0)),
                  anet, "mm²", 0),
              Sub("Nu,Rd", ("2*" if aileB else "") + "0.9*Anet*fu/g/1000", dict(Anet=("Anet", anet), fu=("fu", fu), g=_gT(R)),
                  c.Rd, "kN")]
    piece = ("Ailes B des cornières (× 2)" if aileB else "Âme de la poutre portée, hauteur hc")
    ou = piece + " : section nette en traction" + (" de chaînage (γMu)" if R.tying else "")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "NEd", "Nu,Rd"))


def _tb(R, c):
    u = R.u
    aileB = c.key == "tbB"
    d0 = R.d_0
    if aileB:
        t_sym, t, fu, fy, k = "tc", R.t_C, R.fu_C, R.fy_C, 2
        e2_sym, e2, e1_sym, e1 = "e2", R.e2a_S, "e1,min", mn(R.e1_S, R.e1bot_S)
        N1, N2, cas2 = R.Vt1_B, R.Vt2_B, True
    else:
        t_sym, t, fu, fy, k = "tw", R.tw_S, R.fu_S, R.fy_S, 1
        e2_sym, e2, e1_sym, e1 = "e2,b", R.e2b_S, "e1,b", R.e1b_S
        N1, N2, cas2 = R.Vt1_S, R.Vt2_S, R.cas_g > 0
    n1, n2, p1, p2 = R.n1_S, R.n2_S, R.p1_S, u.p2_S
    ah_v = e2 + (n2 - 1) * p2 - (n2 - 0.5) * d0                     # l'aire horizontale par unité d'épaisseur du moteur
    if n2 > 1:
        ah = Sub("Ah", "e2 + (n2 - 1)*p2 - (n2 - 0.5)*d0", dict(e2=(e2_sym, e2), n2=("n2", n2), p2=("p2", p2), d0=("d0", d0)),
                 ah_v, "mm")
    else:
        ah = Sub("Ah", "e2 - 0.5*d0", dict(e2=(e2_sym, e2), d0=("d0", d0)), ah_v, "mm")
    m = "2*" if k == 2 else ""
    v = dict(fu=("fu", fu), t=(t_sym, t), n1=("n1", n1), p1=("p1", p1), d0=("d0", d0), g=_gT(R), fy=("fy", fy), Ah=("Ah", ah_v),
             gM0=("γM0", u.gamma_M0))
    lignes = [ah, Sub("Veff,1,Rd (cas 1)", "(fu*" + m + "t*(n1 - 1)*(p1 - d0)/g + fy*" + ("4" if k == 2 else "2")
                      + "*t*Ah/(sqrt(3)*gM0))/1000", v, N1, "kN")]
    if cas2:
        lignes += [Sub("Veff,1,Rd (cas 2)", "(fu*" + m + "t*(e1 + (n1 - 1)*p1 - (n1 - 0.5)*d0)/g + fy*" + ("2*" if k == 2 else "")
                       + "t*Ah/(sqrt(3)*gM0))/1000", dict(v, e1=(e1_sym, e1)), N2, "kN"),
                   Sub("Veff,1,Rd", "min(V1, V2)", dict(V1=("cas 1", N1), V2=("cas 2", N2)), c.Rd, "kN")]
    else:                                 # poutre non grugée : le cas 1 seul, sans ligne « sans objet »
        lignes[-1] = replace(lignes[-1], nom="Veff,1,Rd")
    piece = "Ailes B des cornières (× 2)" if aileB else "Âme de la poutre portée"
    ou = (piece + " : bloc arraché par la traction" + (" de chaînage (γMu)" if R.tying else "")
          + (" — cas 1 entre les rangées, cas 2 vers le bord libre" if cas2 else " entre les rangées"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rupture de bloc en traction", "NEd", "Veff,1,Rd"))


def _bvT_S(R, c):
    u = R.u
    gm = dict(gM2=("γM2", u.gamma_M2), gMu=("γMu", u.gamma_Mu))
    kj, vj = TR.terme(R, "v")
    lignes = [Sub("2·Fv,Rd,u", "2*av*fub*A/gMu/1000" + kj, dict(av=("αv", R.a_v), fub=("fub", R.f_ub), A=("A", R.A_cis),
                                                                 gMu=("γMu", u.gamma_Mu), **vj), 2 * R.Fv_Rd_u, "kN"),
              B.reprise("Fb,hor,Rd (âme)", R.Fbh_S, "kN", "pdS"),
              Sub("Fb,hor,u (âme)", "Fbh*gM2/gMu", dict(gm, Fbh=("Fb,hor,Rd", R.Fbh_S)), R.FbT_S, "kN"),
              B.reprise("Fb,hor,Rd (aile B)", R.Fbh_B, "kN", "pdB"),
              Sub("2·Fb,hor,u (ailes B)", "2*Fbh*gM2/gMu", dict(gm, Fbh=("Fb,hor,Rd", R.Fbh_B)), R.FbT_B, "kN"),
              Sub("FRd,u", "min(Fv, FbS, FbB)", dict(Fv=("2·Fv,Rd,u", 2 * R.Fv_Rd_u), FbS=("Fb,hor,u (âme)", R.FbT_S),
                                                     FbB=("2·Fb,hor,u (ailes B)", R.FbT_B)), c.Rd, "kN"),
              Sub("NEd/n", "N/n", dict(N=("NEd", R.N_ty), n=("n", R.n_S)), c.Ed, "kN")]
    ou = ("Chaînage : la force NEd = " + ES.selon(R.N_ty, R.u.N_Ed, 1) + " kN, seule, dans le plan de l'âme portée — elle cisaille les "
          + str(R.n_S) + " boulons S (2 plans) et les appuie à l'horizontale (γMu = " + ES.saisie(u.gamma_Mu, 2) + ")")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Par boulon", "NEd/n", "FRd,u"))


def _tfP(R, c):
    u = R.u
    f = ("fu,P", R.fu_P) if R.tying else ("fy,P", R.fy_P)
    g = _gB(R) if R.tying else ("γM0", u.gamma_M0)
    m, e, n = R.m_P, R.e_P_fl, R.n_Pf
    mpl2 = 0.25 * R.leff2_P * R.tf_P * R.tf_P * (f[1] / g[1]) / 1e6        # Mpl,2 de ``mecanique.troncon_T`` (kNm)
    vl = dict(n1=("n1", R.n1_P), m=("m", m), e=("e", e), p1=("p1", R.p1_P))
    if R.n1_P < 2:
        l1 = Sub("Σleff,1", "min(n1*2*pi*m, n1*(4*m + 1.25*e))", vl, R.leff1_P, "mm")
        l2 = Sub("Σleff,2", "n1*(4*m + 1.25*e)", vl, R.leff2_P, "mm")
    else:
        l1 = Sub("Σleff,1", "min(n1*2*pi*m, n1*(4*m + 1.25*e), n1*2*p1, n1*p1)", vl, R.leff1_P, "mm")
        l2 = Sub("Σleff,2", "min(n1*(4*m + 1.25*e), n1*p1)", vl, R.leff2_P, "mm")
    tm = dict(tf=("tf,P", R.tf_P), f=f, g=g)
    if 2 * m * n - R.ew_T * (m + n) > 0:
        ft1 = Sub("FT,1", "(8*n - 2*ew)*Mpl*1000/(2*m*n - ew*(m + n))",
                  dict(n=("n", n), ew=("ew", R.ew_T), Mpl=("Mpl,1", R.Mpl_P), m=("m", m)), R.FTP_1, "kN")
    else:
        ft1 = Sub("FT,1", "4*Mpl*1000/m", dict(Mpl=("Mpl,1", R.Mpl_P), m=("m", m)), R.FTP_1, "kN")
    lignes = [Sub("m", "(p3 - tw)/2 - 0.8*r", dict(p3=("p3", R.p_3), tw=("tw,P", R.tw_P), r=("rP", R.r_P)), m, "mm"),
              Sub("n", "min(e, e2, 1.25*m)", dict(e=("e", e), e2=("e2 (aile A)", R.e2a_P), m=("m", m)), n, "mm"),
              Sub("ew", "dw/4", dict(dw=("dw", R.d_w)), R.ew_T, "mm"), l1, l2,
              Sub("Mpl,1", "0.25*leff*tf**2*f/g/1e6", dict(tm, leff=("Σleff,1", R.leff1_P)), R.Mpl_P, "kNm"),
              Sub("Mpl,2", "0.25*leff*tf**2*f/g/1e6", dict(tm, leff=("Σleff,2", R.leff2_P)), mpl2, "kNm"),
              ft1,
              Sub("FT,2", "(2*Mpl*1000 + n*SFt)/(m + n)", dict(Mpl=("Mpl,2", mpl2), n=("n", n), SFt=("ΣFt,Rd", R.SFt_T),
                                                              m=("m", m)), R.FTP_2, "kN"),
              Sub("FT,3", "SFt", dict(SFt=("ΣFt,Rd", R.SFt_T)), R.FTP_3, "kN"),
              Sub("FT,Rd", "min(FT1, FT2, FT3)", dict(FT1=("FT,1", R.FTP_1), FT2=("FT,2", R.FTP_2), FT3=("FT,3", R.FTP_3)),
                  c.Rd, "kN"),
              FAMILLE.effort_T(R, c)]
    ou = ("Aile du poteau non raidie (tf,P = " + fmt(R.tf_P) + " mm) fléchie par les boulons P tendus : tronçon en T "
          "équivalent, toutes les rangées intérieures (Tableau 6.4)" + (" — chaînage : fu/γMu" if R.tying else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Aile du poteau", "NT", "FT,Rd"))


def _twtP(R, c):
    u = R.u
    f = ("fu,P", R.fu_P) if R.tying else ("fy,P", R.fy_P)
    g = _gB(R) if R.tying else ("γM0", u.gamma_M0)
    lignes = [B.reprise("beff,t,wc = Σleff,1", R.leff1_P, "mm", "tfP"),
              Sub("Ft,wc,Rd", "w*beff*tw*f/g/1000", dict(w=("ω", 1), beff=("beff,t,wc", R.leff1_P), tw=("tw,P", R.tw_P), f=f,
                                                         g=g), c.Rd, "kN"),
              FAMILLE.effort_T(R, c)]
    ou = "Âme du poteau en traction transversale sous les boulons P ; ω = 1 (interprétation de la méthode)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme du poteau", "NT", "Ft,wc,Rd"))


def _ppP(R, c):
    lignes = [Sub("Bp,Rd", "0.6*pi*dm*t*fu/g/1000", dict(dm=("dm", R.d_m), t=("tf,P" if R.aile else "tw,P", R.t_appui),
                                                         fu=("fu,P", R.fu_P), g=_gB(R)), c.Rd, "kN")]
    ou = ("Poinçonnement de " + ("l'aile" if R.aile else "l'âme") + " du poteau sous la tête ou l'écrou du boulon P le "
          "plus tendu")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus tendu", "Ft,Ed", "Bp,Rd"))


def _wt(R, c):
    u = R.u
    X = c.key[-1]
    fvwu = R["fuw_" + X] / (S3 * R["bww_" + X] * u.gamma_Mu)                  # ``resistances.fvw_d`` avec γMu
    lignes = [FAMILLE.groupe_cordons(R, X)[0],
              Sub("qt", "N*1000/(2*Lw)", dict(N=("NEd", R.N_ty), Lw=("ΣL", R["Lw_" + X])), c.Ed, "N/mm"),
              Sub("fvw,u", "fu/(sqrt(3)*bw*gMu)", dict(fu=("fu", R["fuw_" + X]), bw=("βw", R["bww_" + X]), gMu=("γMu", u.gamma_Mu)),
                  fvwu, "N/mm²", 1),
              Sub("Fw,Rd,u", "fvwu*a", dict(fvwu=("fvw,u", fvwu), a=("a", u["a_" + X])), c.Rd, "N/mm")]
    ou = "Chaînage : la force NEd = " + ES.selon(R.N_ty, R.u.N_Ed, 1) + " kN, seule, sur les cordons " + X + " (γMu)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", "qt", "Fw,Rd,u"))


PROPRES = dict(pdP=_pdP, bt_P=_bt_P, gl_P=_gl_P, tsA=_tsA, tnB=_tn, tnS=_tn, tbB=_tb, tbS=_tb, bvT_S=_bvT_S, tfP=_tfP,
               twtP=_twtP, ppP=_ppP, wtS=_wt, wtP=_wt)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    f = PROPRES.get(c.key)
    return f(R, c) if f else FAMILLE.developpement(vue(R), c)


geometrie = FAMILLE.geometrie


def informations(R):
    """Le moment apporté au poteau ; sur son aile, l'entraxe des files qui laisse l'écrou hors du congé (``mecanique.geometrie_poteau``)."""
    entraxe = [Sub("p3,min", "tw + 2*r + dw", dict(tw=("tw,P", R.tw_P), r=("rP", R.r_P), dw=("dw", R.d_w)), R.p3_congeP, "mm")]
    return B.moment_au_poteau(R, ("z", R.zeff), entraxe if R.aile and R.bolt_P else ())


def limites(R):
    """« Limites » : celles de la famille, le poteau à la place de la poutre principale."""
    return FAMILLE.limites(R, sup="Poteau")
