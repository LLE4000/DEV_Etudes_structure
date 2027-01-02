# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du PLAT D'ÂME SUR POTEAU pour la note A3 (contrat :
``acier/note_a3/developpement.py``) : la brique de la famille (``poutre_poutre/plat_ame/developpement.py``) pour
les vérifications communes, et ici les siennes — le chaînage (boulons, bloc en traction, cordons) et la flexion hors
plan de l'âme du poteau. Les grandeurs sont celles du moteur (``moteur.py`` : ``R.FbT_L``, ``R.Nt1_p``,
``R.FRd_ame``…) ; les intermédiaires du Check 14 que ``R`` ne garde pas (s, β1, η1, Mpl) sont nommés ici avec la
formule de ``sci.ame_poteau_plat``."""
from dataclasses import replace

from acier.note_a3 import developpement as D
from acier.assemblages import developpement_briques as B
from acier.note_a3.developpement import Sub, Texte, fmt
from acier.assemblages.poutre_poutre.plat_ame import developpement as FAMILLE
from acier.js import mn
from acier.assemblages import ed_saisi as ES


def _gT(R):
    return FAMILLE._gamma_t(R)


def _bvT(R, c):
    u = R.u
    g = (R.u.gamma_M2, R.u.gamma_Mu)
    lignes = [B.fv_rd(R, g=u.gamma_Mu, g_sym="γMu", nom="Fv,Rd,u", res=R.Fv_Rd_u),
              B.reprise("Fb,hor,Rd (plat)", R.Fbh_L, "kN", "pdL"),
              Sub("Fb,hor,u (plat)", "Fbh*gM2/gMu", dict(Fbh=("Fb,hor,Rd", R.Fbh_L), gM2=("γM2", g[0]), gMu=("γMu", g[1])),
                  R.FbT_L, "kN"),
              B.reprise("Fb,hor,Rd (âme)", R.Fbh_S, "kN", "pdS"),
              Sub("Fb,hor,u (âme)", "Fbh*gM2/gMu", dict(Fbh=("Fb,hor,Rd", R.Fbh_S), gM2=("γM2", g[0]), gMu=("γMu", g[1])),
                  R.FbT_S, "kN"),
              Sub("FRd,u", "min(Fv, FbL, FbS)", dict(Fv=("Fv,Rd,u", R.Fv_Rd_u), FbL=("Fb,hor,u (plat)", R.FbT_L),
                                                     FbS=("Fb,hor,u (âme)", R.FbT_S)), c.Rd, "kN"),
              Sub("NEd/n", "N/n", dict(N=("NEd", R.N_ty), n=("n", R.n_b)), c.Ed, "kN")]
    ou = ("Chaînage : la force NEd = " + ES.selon(R.N_ty, R.u.N_Ed, 1) + " kN, seule, dans le plan du plat — elle cisaille les "
          + str(R.n_b) + " boulons et les appuie à l'horizontale (γMu = " + ES.saisie(u.gamma_Mu, 2) + ")")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Par boulon", "NEd/n", "FRd,u"))


def _bloc_traction(R, c, piece, t_sym, t, fu, fy, Ah_sym, Ah, e2_sym, e2, e1_sym, e1, N1, N2, cas2):
    """Rupture de bloc EN TRACTION (§3.10.2(2)) : cas 1 entre rangées, cas 2 vers le bord libre (aires du MSB P5)."""
    u = R.u
    v = dict(fu=("fu", fu), t=(t_sym, t), n1=("n1", R.n_1), p1=("p1", R.p_1), d0=("d0", R.d_0), g=_gT(R), fy=("fy", fy),
             Ah=(Ah_sym, Ah), gM0=("γM0", u.gamma_M0))
    if R.n_2 > 1:
        ah = Sub(Ah_sym, "e2 + (n2 - 1)*p2 - (n2 - 0.5)*d0", dict(e2=(e2_sym, e2), n2=("n2", R.n_2), p2=("p2", u.p2_u),
                                                                  d0=("d0", R.d_0)), Ah, "mm")
    else:
        ah = Sub(Ah_sym, "e2 - 0.5*d0", dict(e2=(e2_sym, e2), d0=("d0", R.d_0)), Ah, "mm")
    lignes = [ah, Sub("Neff,1,Rd (cas 1)", "(fu*t*(n1 - 1)*(p1 - d0)/g + fy*2*t*Ah/(sqrt(3)*gM0))/1000", v, N1, "kN")]
    if cas2:
        lignes += [Sub("Neff,1,Rd (cas 2)", "(fu*t*(e1 + (n1 - 1)*p1 - (n1 - 0.5)*d0)/g + fy*t*Ah/(sqrt(3)*gM0))/1000",
                       dict(v, e1=(e1_sym, e1)), N2, "kN"),
                   Sub("Neff,1,Rd", "min(N1, N2)", dict(N1=("cas 1", N1), N2=("cas 2", N2)), c.Rd, "kN")]
    else:                                 # poutre non grugée : le cas 1 seul, sans ligne « sans objet »
        lignes[-1] = replace(lignes[-1], nom="Neff,1,Rd")
    ou = piece + " : bloc arraché par la traction" + (" de chaînage" if R.tying else "") + \
        (" — cas 1 entre les rangées, cas 2 vers le bord libre" if cas2 else " entre les rangées")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rupture de bloc en traction", "NEd", "Neff,1,Rd"))


def _pbt(R, c):
    return _bloc_traction(R, c, "Plat d'âme", "tp", R.t_p, R.fu_L, R.fy_L, "Ah", R.Ah_p, "e2", R.e2_p, "e1,min",
                          mn(R.e_1, R.e1bot), R.Nt1_p, R.Nt2_p, True)


def _tbS(R, c):
    return _bloc_traction(R, c, "Âme de la poutre portée", "tw", R.tw_S, R.fu_S, R.fy_S, "Ah", R.Ah_S, "e2,b", R.e2b,
                          "e1,b", R.e1b_S, R.Nt1_S, R.Nt2_S, R.u.d_nt > 0)


def _ahP(R, c):
    u = R.u
    dc = R.libre_droit
    lignes = [Sub("dc", "hP - 2*tf - 2*r", dict(hP=("hP", R.h_P), tf=("tf,P", R.tf_P), r=("rP", R.r_P)), dc, "mm")]
    if R.FRd_ame <= 0:
        lignes.append(Texte("β1 = (tp + 2·s)/dc ≥ 1 : le plat couvre la partie droite de l'âme, résistance nulle"))
    else:
        s = R.a_w / 0.7
        b1 = (R.t_p + 2 * s) / dc
        e1 = R.h_p / dc
        mpl = R.fu_P * R.tw_P * R.tw_P / 4.0
        lignes += [Sub("s", "a/0.7", dict(a=("a", R.a_w)), s, "mm"),
                   Sub("β1", "(tp + 2*s)/dc", dict(tp=("tp", R.t_p), s=("s", s), dc=("dc", dc)), b1, ""),
                   Sub("η1", "hp/dc", dict(hp=("hp", R.h_p), dc=("dc", dc)), e1, ""),
                   Sub("Mpl", "fu*tw**2/4", dict(fu=("fu,P", R.fu_P), tw=("twP", R.tw_P)), mpl, "N·mm/mm"),
                   Sub("FRd,u", "8*Mpl/(gMu*(1 - b1))*(eta1 + 1.5*sqrt(1 - b1))/1000",
                       dict(Mpl=("Mpl", mpl), gMu=("γMu", u.gamma_Mu), b1=("β1", b1), eta1=("η1", e1)), c.Rd, "kN")]
    ou = ("Chaînage : l'âme du poteau (twP = " + fmt(R.tw_P) + " mm, partie droite dc) fléchit hors de son plan sous le "
          "plat — SCI P358 Check 14")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme du poteau", "NEd", "FRd,u"))


def _wT(R, c):
    u = R.u
    l_ = ("ℓ", R.Lw1)
    lignes = [Sub("ℓ", "hp - 2*a", dict(hp=("hp", R.h_p), a=("a", R.a_w)), R.Lw1, "mm"),
              Sub("qx", "N*1000/(2*l)", dict(N=("NEd", R.N_ty), l=l_), c.Ed, "N/mm"),
              Sub("fvw,u", "fu/(sqrt(3)*bw*gMu)", dict(fu=("fu", R.fuw), bw=("βw", R.bww), gMu=("γMu", u.gamma_Mu)), R.fvw_u,
                  "N/mm²", 1),
              Sub("Fw,Rd,u", "fvwu*a", dict(fvwu=("fvw,u", R.fvw_u), a=("a", R.a_w)), c.Rd, "N/mm")]
    ou = "Chaînage : la force NEd = " + ES.selon(R.N_ty, R.u.N_Ed, 1) + " kN, seule, sur les deux cordons verticaux (γMu)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", "qx", "Fw,Rd,u"))


PROPRES = dict(bvT=_bvT, pbt=_pbt, tbS=_tbS, ahP=_ahP, wT=_wT)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return FAMILLE.developpement(R, c, PROPRES)


geometrie = FAMILLE.geometrie


def informations(R):
    """L'articulation de la famille, puis le moment apporté au poteau."""
    return FAMILLE.informations(R) + B.moment_au_poteau(R, ("zp", R.z_p))


def limites(R):
    """« Limites » : celles de la famille (plat, poutre portée, poteau, boulons, cordons)."""
    return FAMILLE.limites(R)

