# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du PLAT D'ÂME pour la note A3 (contrat : ``acier/assemblages/
developpement.py``) — la brique de la famille : les vérifications communes au plat d'âme poutre–poutre et au plat
d'âme sur poteau, écrites ici une fois (les deux moteurs nomment les mêmes grandeurs : ``R.F_b``, ``R.Fv_Rd``,
``R.Avn_p``…) ; ``poutre_poteau/plat_ame_poteau/developpement.py`` ajoute les siennes (chaînage, âme du poteau).

Chaque ligne écrit la formule du moteur (``moteur.py``, ``mecanique``, ``sci``) terme pour terme ; son résultat est
la grandeur que le moteur a calculée. Les trois intermédiaires que ``R`` ne garde pas (Av,net de l'âme, Φ du
déversement, ρ de la 2e file) sont nommés ici avec la formule du moteur, et la ligne qui les emploie redonne le
résultat du moteur (le test le prouve)."""
from acier.formats import F
from acier.note_a3 import developpement as D
from acier.assemblages import developpement_briques as B
from acier.assemblages import materiau as MT
from acier.assemblages import une_rangee as UR
from acier.assemblages import sci as SCI
from acier.note_a3.developpement import Sub, Texte, fmt
from acier.assemblages.developpement_briques import gamma_net
from acier.js import mn, mx
from acier.assemblages import ed_saisi as ES


def _N(R):
    """L'effort normal ELU que le moteur combine à VEd : NEd (poutre–poutre) ; sur poteau, nul en chaînage."""
    return R.N_elu if "N_elu" in R else R.u.N_Ed


def _gamma_t(R):
    """Le γ des sections nettes en traction : γM2 (net) à l'ELU, γMu en chaînage (``R.g_T`` du plat sur poteau)."""
    if R.get("tying"):
        return ("γMu", R.g_T)
    return (gamma_net(R.u)[0], R.get("g_T", R.u.gamma_M2n))


def _soutien(R):
    """La pièce qui porte : l'âme de la poutre principale, ou l'aile / l'âme du poteau."""
    if "ame" in R:
        return "l'âme du poteau" if R.ame else "l'aile du poteau"
    return "l'âme de la poutre porteuse"


# --- boulons ----------------------------------------------------------------------------------------------------------
def _bv(R, c):
    u = R.u
    V, NEd = u.V_Ed, _N(R)
    lignes = [B.moment_groupe(V, R.z_p, abs(u.M_Ed), R.M_S),
              B.inertie_groupe(R.n_b, R.n_1, R.n_2, R.p_1, u.p2_u, R.Ip),
              *B.efforts_boulon(V, NEd, R.n_b, R.n_1, R.n_2, R.p_1, u.p2_u, R.M_S, R.Ip, R.xm, R.ym, R.Fz_b, R.Fx_b, R.F_b),
              B.fv_rd(R), *B.beta_lf(R.n_1, R.p_1, R.Lj, R.bLf, R.d_b),
              Sub("FRd", "FvRd*bLf", dict(FvRd=("Fv,Rd", R.Fv_Rd), bLf=("βLf", R.bLf)), c.Rd, "kN")]
    b = B.boulon_le_plus_sollicite(R.get("tab"))
    ou = ("Boulons n1 × n2 = " + str(R.n_1) + " × " + str(R.n_2) + ", 1 plan de cisaillement, centre à z = "
          + fmt(R.z_p) + " mm de la face d'appui"
          + (" · le plus sollicité : " + b if b else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus sollicité", "FEd", "FRd"))


def _gl(R, c):
    u = R.u
    catB = u.cat == "B"
    g3 = ("γM3,ser", u.gamma_M3s) if catB else ("γM3", u.gamma_M3)
    lignes = [Sub("Fp,C", "0.7*fub*As/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b)), R.Fp_C, "kN"),
              Sub("Fs,Rd", "ks*mu*FpC/gM3", dict(ks=("ks", u.k_s), mu=("μ", u.mu_s), FpC=("Fp,C", R.Fp_C), gM3=g3), c.Rd, "kN")]
    lignes.append(B.effort_glissement(R.F_b, c, "bv", u.k_ser if catB else None))
    ou = ("Catégorie " + str(u.cat) + (" : glissement à l'ELS (effort ELU × kser)" if catB else " : glissement à l'ELU")
          + " · 1 surface de frottement, n = 1")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus sollicité", "Fs,Ed", "Fs,Rd"))


# --- pression diamétrale ----------------------------------------------------------------------------------------------
def _pd(R, c, K, piece, t_sym, t, fu, e1, e2, e1_sym, e2_sym):
    u = R.u
    tab = B.portance(R, K, t_sym, t, fu, e1, R.p_1, R.n_1, e2, u.p2_u, R.n_2, e1_sym=e1_sym, e2_sym=e2_sym)
    lignes = [Sub("FEd", "sqrt(Fz**2 + Fx**2)", dict(Fz=("Fz", R.Fz_b), Fx=("Fx", R.Fx_b)), R.F_b, "kN"), tab,
              B.portance_equivalente(c, "FEd", R.Fz_b, R.Fx_b, R["Fbv_" + K], R["Fbh_" + K], R["ipd_" + K])]
    ou = piece + ", " + t_sym + " = " + fmt(t) + " mm · " + B.effort_repris(R.get("tab"), R.Fz_b, R.Fx_b, "bv") + UR.ou(R, K)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Pression diamétrale", "FEd", "Fb,Rd"))


def _pdL(R, c):
    return _pd(R, c, "L", "Plat d'âme", "tp", R.t_p, R.fu_L, mn(R.e_1, R.e1bot), R.e2_p, "e1,min", "e2")


def _pdS(R, c):
    e1_sym, e1 = B.pince_ame(R)
    return _pd(R, c, "S", "Âme de la poutre portée", "tw", R.tw_S, R.fu_S, e1, R.e2b, e1_sym, "e2,b")


# --- plat d'âme -------------------------------------------------------------------------------------------------------
def _pcg(R, c):
    u = R.u
    lignes = [Sub("VRd,g", "hp*tp*fy/(1.27*sqrt(3)*gM0)/1000",
                  dict(hp=("hp", R.h_p), tp=("tp", R.t_p), fy=("fy", R.fy_L), gM0=("γM0", u.gamma_M0)), c.Rd, "kN")]
    ou = "Plat d'âme" + ", section brute hp × tp · 1,27 : interaction avec la flexion (ECCS n°126)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section brute", "VEd", "VRd,g"))


def _pcn(R, c):
    u = R.u
    lignes = [Sub("Av,net", "tp*(hp - n1*d0)", dict(tp=("tp", R.t_p), hp=("hp", R.h_p), n1=("n1", R.n_1), d0=("d0", R.d_0)),
                  R.Avn_p, "mm²", 0),
              Sub("VRd,n", "Avn*fu/(sqrt(3)*gM2n)/1000", dict(Avn=("Av,net", R.Avn_p), fu=("fu", R.fu_L), gM2n=gamma_net(u)),
                  c.Rd, "kN")]
    ou = "Plat d'âme" + ", section nette au droit des n1 = " + str(R.n_1) + " trous Ø" + fmt(R.d_0)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "VEd", "VRd,n"))


def _aire_ant(nom, t_sym, t, e2_sym, e2, n2, p2, d0, res):
    if n2 > 1:
        return Sub(nom, "t*(e2 + (n2 - 1)*p2 - (n2 - 0.5)*d0)",
                   dict(t=(t_sym, t), e2=(e2_sym, e2), n2=("n2", n2), p2=("p2", p2), d0=("d0", d0)), res, "mm²", 0)
    return Sub(nom, "t*(e2 - 0.5*d0)", dict(t=(t_sym, t), e2=(e2_sym, e2), d0=("d0", d0)), res, "mm²", 0)


def _pcb(R, c):
    u = R.u
    ant = _aire_ant("Ant", "tp", R.t_p, "e2", R.e2_p, R.n_2, u.p2_u, R.d_0, R.Ant_p)
    anv = Sub("Anv", "tp*(hp - e1 - (n1 - 0.5)*d0)",
              dict(tp=("tp", R.t_p), hp=("hp", R.h_p), e1=("e1", R.e_1), n1=("n1", R.n_1), d0=("d0", R.d_0)), R.Anv_p, "mm²", 0)
    lignes = [ant, anv, B.bloc("Veff,2,Rd", R.Ant_p, R.Anv_p, R.fu_L, R.fy_L, u, c.Rd)]
    ou = "Plat d'âme" + " : bloc arraché sous les boulons, traction sur e2 et cisaillement vertical"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rupture de bloc", "VEd", "Veff,2,Rd"))


def _pfl(R, c):
    u = R.u
    z273 = Sub("2,73·z", "2.73*z", dict(z=("z", R.z_p)), 2.73 * R.z_p, "mm")
    crit = Texte("hp = " + ES.saisie(R.h_p) + " mm" + (" ≥ 2,73·z, mais MEd ≠ 0" if R.court else " < 2,73·z : flexion à vérifier"))
    lignes = [z273, crit,
              Sub("Wel", "tp*hp**2/6", dict(tp=("tp", R.t_p), hp=("hp", R.h_p)), R.Wel_p, "mm³", 0),
              Sub("MRd", "Wel*fy/gM0/1e6", dict(Wel=("Wel", R.Wel_p), fy=("fy", R.fy_L), gM0=("γM0", u.gamma_M0)), c.Rd, "kNm"),
              B.moment_groupe(u.V_Ed, R.z_p, abs(u.M_Ed), c.Ed, nom="MEd")]
    ou = "Plat d'âme" + ", flexion dans son plan à la face d'appui (z = " + fmt(R.z_p) + " mm)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Flexion du plat", "MEd", "MRd"))


def _zp(R):
    """zp, de la face d'appui à la première file (le bras du plat long, SCI P358)."""
    return Sub("zp", "gh + e2b", dict(gh=("gh", R.u.g_h), e2b=("e2,b", R.e2b)), R.g_B, "mm")


def _plt(R, c):
    u = R.u
    lb = R.lamb_LT
    phi = 0.5 * (1 + SCI.ALPHA_LT_PLAT * (lb - 0.2) + lb * lb)          # Φ de l'expression (6.56), αLT = 0,76
    mel = R.Wel_p * R.fy_L / u.gamma_M0 / 1e6
    lignes = [_zp(R),
              Sub("λLT", "2.8*sqrt(zp*hp/(1.5*tp**2))", dict(zp=("zp", R.g_B), hp=("hp", R.h_p), tp=("tp", R.t_p)),
                  R.lam_LT, ""),
              Sub("λ̄LT", "lam/(pi*sqrt(E/fy))", dict(lam=("λLT", R.lam_LT), E=("E", SCI.E_ACIER), fy=("fy", R.fy_L)), lb, ""),
              Sub("Φ", "0.5*(1 + a*(lb - 0.2) + lb**2)", dict(a=("αLT", SCI.ALPHA_LT_PLAT), lb=("λ̄LT", lb)), phi, ""),
              Sub("χLT", "min(1, 1/(phi + sqrt(phi**2 - lb**2)))", dict(phi=("Φ", phi), lb=("λ̄LT", lb)), R.chi_LT, ""),
              Sub("Wel", "tp*hp**2/6", dict(tp=("tp", R.t_p), hp=("hp", R.h_p)), R.Wel_p, "mm³", 0),
              Sub("Mb,LT", "Wel*chi*fy/(k*gM1)/1e6", dict(Wel=("Wel", R.Wel_p), chi=("χLT", R.chi_LT), fy=("fy", R.fy_L),
                                                          k=("k", R.k_tri), gM1=("γM1", u.gamma_M1)), R.Mb_LT, "kNm"),
              Sub("Mc,Rd", "Wel*fy/gM0/1e6", dict(Wel=("Wel", R.Wel_p), fy=("fy", R.fy_L), gM0=("γM0", u.gamma_M0)), mel, "kNm"),
              Sub("Mb,Rd", "min(MbLT, Mc)", dict(MbLT=("Mb,LT", R.Mb_LT), Mc=("Mc,Rd", mel)), c.Rd, "kNm"),
              B.moment_groupe(u.V_Ed, R.z_p, abs(u.M_Ed), c.Ed, nom="MEd")]
    ou = ("Plat long : zp > tp/0,15 = " + F(R.t_p / SCI.SEUIL_PLAT_LONG, 1) + " mm · αLT = " + fmt(SCI.ALPHA_LT_PLAT)
          + " (courbe d) · k = " + F(R.k_tri, 1) + (" (diagramme triangulaire du moment)" if R.k_tri != 1 else " (MEd ≠ 0)"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Déversement du plat", "MEd", "Mb,Rd"))


def _ptn(R, c):
    lignes = [Sub("Anet", "tp*(hp - n1*d0)", dict(tp=("tp", R.t_p), hp=("hp", R.h_p), n1=("n1", R.n_1), d0=("d0", R.d_0)),
                  R.Avn_p, "mm²", 0),
              Sub("Nu,Rd", "0.9*Anet*fu/g/1000", dict(Anet=("Anet", R.Avn_p), fu=("fu", R.fu_L), g=_gamma_t(R)), c.Rd, "kN")]
    ou = "Plat d'âme" + ", section nette en traction" + (" (chaînage)" if R.get("tying") else "")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "NEd", "Nu,Rd"))


# --- poutre portée ----------------------------------------------------------------------------------------------------
def _vgS(R, c):
    u = R.u
    lignes = B.aire_cisaillement_poutre(R, SCI.K_AV) + [
        Sub("VRd,g", "Av*fy/(sqrt(3)*gM0)/1000", dict(Av=("Av", R.Av_S), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0)), c.Rd, "kN")]
    ou = "Âme de la poutre portée, section brute" + ("" if R.cas_g == 0 else (" (grugée : section en Té)" if R.cas_g == 1
                                                                           else " (grugée en haut et en bas)"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section brute", "VEd", "VRd,g"))


def _vnS(R, c):
    u = R.u
    avn = R.Av_S - R.n_1 * R.d_0 * R.tw_S
    lignes = [Sub("Av,net", "Av - n1*d0*tw", dict(Av=("Av", R.Av_S), n1=("n1", R.n_1), d0=("d0", R.d_0), tw=("tw", R.tw_S)),
                  avn, "mm²", 0),
              Sub("VRd,n", "Avn*fu/(sqrt(3)*gM2n)/1000", dict(Avn=("Av,net", avn), fu=("fu", R.fu_S), gM2n=gamma_net(u)), c.Rd, "kN")]
    ou = "Âme de la poutre portée, section nette au droit des n1 = " + str(R.n_1) + " trous Ø" + fmt(R.d_0)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "VEd", "VRd,n"))


def _vbS(R, c):
    u = R.u
    ant = _aire_ant("Ant", "tw", R.tw_S, "e2,b", R.e2b, R.n_2, u.p2_u, R.d_0, R.Ant_S)
    v = dict(tw=("tw", R.tw_S), e1b=("e1,b", R.e1b_S), n1=("n1", R.n_1), p1=("p1", R.p_1), d0=("d0", R.d_0))
    if u.d_nt > 0:
        anv = Sub("Anv", "tw*(e1b + (n1 - 1)*p1 - (n1 - 0.5)*d0)", v, R.Anv_S, "mm²", 0)
    else:
        anv = Sub("Anv", "tw*(e1b + (n1 - 1)*p1 - (n1 - 1)*d0)", v, R.Anv_S, "mm²", 0)
    lignes = [ant, anv, B.bloc("Veff,2,Rd", R.Ant_S, R.Anv_S, R.fu_S, R.fy_S, u, c.Rd)]
    ou = ("Âme de la poutre portée : bloc arraché vers l'about, " + ("(n1 − 0,5)·d0 : départ d'un bord grugé" if u.d_nt > 0
                                                                    else "(n1 − 1)·d0 : poutre non grugée"))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rupture de bloc", "VEd", "Veff,2,Rd"))


def _moment_grugeage(R, c, bras_tpl, vals):
    u = R.u
    Mabs = abs(u.M_Ed)
    v = dict(vals, V=("VEd", u.V_Ed))
    if Mabs > 0:
        return Sub("MEd", "V*" + bras_tpl + "/1000 + M", dict(v, M=("|MEd|", Mabs)), c.Ed, "kNm")
    return Sub("MEd", "V*" + bras_tpl + "/1000", v, c.Ed, "kNm")


def _mN(R, c):
    u = R.u
    V = u.V_Ed
    lignes = B.module_te(R)
    gc = dict(gh=("gh", u.g_h), cn=("c", u.l_n))
    if R.court_N:
        vpl = mn(R.VRd_gS, R.VRd_nS)
        lignes += [Sub("xN", "cn - (e2b + p2)", dict(cn=("c", u.l_n), e2b=("e2,b", R.e2b), p2=("p2", u.p2_u)), R.xN, "mm"),
                   Texte("xN < 2d = " + fmt(SCI.N_2D * R.d_b) + " mm : grugeage court (SCI P358 Check 5)"),
                   _moment_grugeage(R, c, "max(gh + cn, gh + e2b + p2)", dict(gc, e2b=("e2,b", R.e2b), p2=("p2", u.p2_u))),
                   Sub("Vpl,N,Rd", "min(VRdg, VRdn)", dict(VRdg=("VRd,g", R.VRd_gS), VRdn=("VRd,n", R.VRd_nS)), vpl, "kN"),
                   *B.reduction(V, "Vpl,N,Rd", vpl, R.rho_Nn, saisie=R.u.V_Ed),
                   Sub("Mc,N,Rd", "Wel*fy/gM0/1e6*rho", dict(Wel=("Wel,N", R.W_N), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0),
                                                            rho=("ρ", R.rho_Nn)), c.Rd, "kNm")]
        rd = "Mc,N,Rd"
    else:
        lignes += [_moment_grugeage(R, c, "(gh + cn)", gc),
                   B.reprise_vrdg(R.VRd_gS),
                   *B.reduction(V, "Vpl,N,Rd", R.VRd_gS, R.rho_N, saisie=R.u.V_Ed),
                   Sub("Mv,N,Rd", "Wel*fy/gM0/1e6*rho", dict(Wel=("Wel,N", R.W_N), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0),
                                                            rho=("ρ", R.rho_N)), c.Rd, "kNm")]
        rd = "Mv,N,Rd"
    ou = ("Poutre portée grugée (c × dc = " + fmt(u.l_n) + " × " + fmt(mx(u.d_nt, u.d_nb)) + " mm) : section à l'extrémité "
          "du grugeage, flexion et cisaillement")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section du grugeage", "MEd", rd))


def _m2(R, c):
    u = R.u
    V = u.V_Ed
    vm = mn(R.VRd_gS, R.VRd_bS)
    rho = 1 if V <= 0.5 * vm else mx(0, 1 - (2 * V / vm - 1) ** 2)       # la réduction de ``moteur.Mc_2``
    lignes = B.module_te(R) + [
        _moment_grugeage(R, c, "(gh + e2b + p2)", dict(gh=("gh", u.g_h), e2b=("e2,b", R.e2b), p2=("p2", u.p2_u))),
        Sub("Vpl,Rd", "min(VRdg, VRdb)", dict(VRdg=("VRd,g", R.VRd_gS), VRdb=("Veff,2,Rd", R.VRd_bS)), vm, "kN"),
        *B.reduction(V, "Vpl,Rd", vm, rho, saisie=R.u.V_Ed),
        Sub("Mc,2,Rd", "Wel*fy/gM0/1e6*rho", dict(Wel=("Wel,N", R.W_N), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0), rho=("ρ", rho)),
            c.Rd, "kNm")]
    ou = "Poutre portée grugée : section à la 2e file de boulons (gh + e2,b + p2 de la face d'appui)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section à la 2e file", "MEd", "Mc,2,Rd"))


def _stN(R, c):
    ou = "Grugeage de longueur c = " + fmt(R.u.l_n) + " mm : stabilité locale de l'âme"
    return D.Developpement(c.key, ou, B.stabilite_longueur(R, c, MT.nominale(R, "S")),
                           D.fin(c, "Longueur du grugeage", "c", "c,max"))


def _stD(R, c):
    ou = "Grugeage " + ("d'une semelle" if R.cas_g == 1 else "des deux semelles") + " : profondeur"
    return D.Developpement(c.key, ou, B.stabilite_profondeur(R, c), D.fin(c, "Profondeur du grugeage", "dc", "dc,max"))


def _tnS(R, c):
    anet = R.tw_S * (R.h_p - R.n_1 * R.d_0)
    lignes = [Sub("Anet", "tw*(hp - n1*d0)", dict(tw=("tw", R.tw_S), hp=("hp", R.h_p), n1=("n1", R.n_1), d0=("d0", R.d_0)),
                  anet, "mm²", 0),
              Sub("Nu,Rd", "0.9*Anet*fu/g/1000", dict(Anet=("Anet", anet), fu=("fu", R.fu_S), g=_gamma_t(R)), c.Rd, "kN")]
    ou = "Âme de la poutre portée, section nette en traction sur la hauteur du plat (hypothèse de la méthode)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "NEd", "Nu,Rd"))


def _abS(R, c):
    u = R.u
    a = R.abcd
    hbc = (R.n_1 - 1) * R.p_1
    v = dict(tw=("tw", R.tw_S), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0))
    if R.n_2 == 1:
        bras = Sub("bras", "zp", dict(zp=("zp", R.g_B)), a.bras, "mm")
        vab = Sub("Vpl,AB,Rd", "tw*e2b*fy/(sqrt(3)*gM0)/1000", dict(v, e2b=("e2,b", R.e2b)), a.V_AB, "kN")
    else:
        bras = Sub("bras", "zp + p2", dict(zp=("zp", R.g_B), p2=("p2", u.p2_u)), a.bras, "mm")
        vab = Sub("Vpl,AB,Rd", "tw*(e2b + p2)*fy/(sqrt(3)*gM0)/1000", dict(v, e2b=("e2,b", R.e2b), p2=("p2", u.p2_u)), a.V_AB, "kN")
    hb = Sub("hb", "h - dnt - dnb" if R.cas_g else "h", dict(h=("h", R.h_S), **(dict(
        dnt=("dc,sup", u.d_nt), dnb=("dc,inf", u.d_nb)) if R.cas_g else {})), R.h_T, "mm")
    lignes = [_zp(R), bras, _moment_grugeage(R, c, "bras", dict(bras=("bras", a.bras))), hb,
              Sub("hBC", "(n1 - 1)*p1", dict(n1=("n1", R.n_1), p1=("p1", R.p_1)), hbc, "mm"), vab,
              Sub("Vpl,BC,Rd", "tw*hBC*fy/(sqrt(3)*gM0)/1000", dict(v, hBC=("hBC", hbc)), a.Vpl_BC, "kN"),
              Sub("VBC,Ed", "V*hBC/hb", dict(V=("VEd", u.V_Ed), hBC=("hBC", hbc), hb=("hb", R.h_T)), a.VBC, "kN")]
    if a.fort:
        rho = mx(0.0, 1 - (2 * a.VBC / a.Vpl_BC - 1) ** 2)
        lignes += [Sub("ρ", "max(0, 1 - (2*VBC/VplBC - 1)**2)", dict(VBC=("VBC,Ed", a.VBC), VplBC=("Vpl,BC,Rd", a.Vpl_BC)),
                       rho, "", 4),
                   Sub("Mc,BC,Rd", "fy*tw*hBC**2/(6*gM0)/1e6*rho", dict(v, hBC=("hBC", hbc), rho=("ρ", rho)), a.Mc_BC, "kNm")]
    else:
        lignes += [Texte("VBC,Ed ≤ 0,5·Vpl,BC,Rd : pas de réduction"),
                   Sub("Mc,BC,Rd", "fy*tw*hBC**2/(6*gM0)/1e6", dict(v, hBC=("hBC", hbc)), a.Mc_BC, "kNm")]
    lignes.append(Sub("MRd", "McBC + VAB*hBC/1000", dict(McBC=("Mc,BC,Rd", a.Mc_BC), VAB=("Vpl,AB,Rd", a.V_AB),
                                                          hBC=("hBC", hbc)), c.Rd, "kNm"))
    ou = "Âme de la poutre portée au droit d'un plat long : section ABCD (AB et CD cisaillées, BC fléchie)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section ABCD", "MEd", "MRd"))


# --- support (poutre principale ou poteau) ----------------------------------------------------------------------------
def _vlP(R, c):
    u = R.u
    lignes = [Sub("Av", "tw*hp", dict(tw=("twP", R.tw_P), hp=("hp", R.h_p)), R.Av_P, "mm²", 0),
              Sub("VRd", "Av*fy/(sqrt(3)*gM0)/1000", dict(Av=("Av", R.Av_P), fy=("fy,P", R.fy_P), gM0=("γM0", u.gamma_M0)), c.Rd, "kN"),
              Sub("VEd/2", "V/2", dict(V=("VEd", u.V_Ed)), c.Ed, "kN")]
    ou = "Cisaillement local de " + _soutien(R) + " sur la hauteur du plat, un seul côté chargé"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme porteuse", "VEd/2", "VRd"))


def _poi(R, c):
    u = R.u
    NEd = _N(R)
    lignes = [Sub("MRd", "tw*fu*hp**2/(6*gM2n)/1e6", dict(tw=("twP", R.tw_P), fu=("fu,P", R.fu_P), hp=("hp", R.h_p),
                                                         gM2n=gamma_net(u)), c.Rd, "kNm"),
              B.moment_groupe(u.V_Ed, R.z_p, abs(u.M_Ed), R.M_S)]
    if NEd != 0:
        lignes.append(Sub("MEd", "MS + N*hp/6/1000", dict(MS=("MS", R.M_S), N=("|NEd|", abs(NEd)), hp=("hp", R.h_p)), c.Ed, "kNm"))
    else:
        lignes.append(Sub("MEd", "MS", dict(MS=("MS", R.M_S)), c.Ed, "kNm"))
    lignes += [Sub("tp,max", "tw*fu/(fy*gM2n)", dict(tw=("twP", R.tw_P), fu=("fu,P", R.fu_P), fy=("fy,p", R.fy_L),
                                                     gM2n=gamma_net(u)), R.tp_poi, "mm", 1),
               Texte("Forme prudente, pour information : tp = " + fmt(R.t_p) + " mm"
                     + (" ≤ tp,max" if R.t_p <= R.tp_poi else " > tp,max (la forme rigoureuse décide)"))]
    ou = "Poinçonnement de " + _soutien(R) + " (twP = " + fmt(R.tw_P) + " mm) au pied du plat : le plat plastifie avant"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Poinçonnement", "MEd", "MRd"))


# --- soudure ----------------------------------------------------------------------------------------------------------
def _w(R, c):
    u = R.u
    NEd = _N(R)
    l_ = ("ℓ", R.Lw1)
    if NEd != 0:
        qx = Sub("qx", "3*MS*1e6/l**2 + N*1000/(2*l)", dict(MS=("MS", R.M_S), l=l_, N=("|NEd|", abs(NEd))), R.qx_w, "N/mm")
    else:
        qx = Sub("qx", "3*MS*1e6/l**2", dict(MS=("MS", R.M_S), l=l_), R.qx_w, "N/mm")
    lignes = [Sub("ℓ", "hp - 2*a", dict(hp=("hp", R.h_p), a=("a", R.a_w)), R.Lw1, "mm"),
              B.moment_groupe(u.V_Ed, R.z_p, abs(u.M_Ed), R.M_S),
              Sub("qz", "V*1000/(2*l)", dict(V=("VEd", u.V_Ed), l=l_), R.qz_w, "N/mm"), qx,
              Sub("Fw,Ed", "sqrt(qz**2 + qx**2)", dict(qz=("qz", R.qz_w), qx=("qx", R.qx_w)), c.Ed, "N/mm"),
              Sub("fvw,d", "fu/(sqrt(3)*bw*gM2)", dict(fu=("fu", R.fuw), bw=("βw", R.bww), gM2=("γM2", u.gamma_M2)), R.fvw, "N/mm²", 1),
              Sub("Fw,Rd", "fvw*a", dict(fvw=("fvw,d", R.fvw), a=("a", R.a_w)), c.Rd, "N/mm")]
    ou = "Deux cordons verticaux de gorge a = " + fmt(R.a_w) + " mm entre le plat et " + _soutien(R)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", "Fw,Ed", "Fw,Rd"))


def _wa(R, c):
    lignes = [Texte("Gorge d'au moins 3 mm (EN 1993-1-8 §4.5.2(2))")]
    return D.Developpement(c.key, "Cordons entre le plat et " + _soutien(R), lignes, D.fin(c, "Gorge", "a,min", "a"))


DEVELOPPEMENTS = dict(bv=_bv, gl=_gl, pdL=_pdL, pcg=_pcg, pcn=_pcn, pcb=_pcb, pfl=_pfl, plt=_plt, ptn=_ptn, pdS=_pdS,
                      vgS=_vgS, vnS=_vnS, vbS=_vbS, mN=_mN, m2=_m2, stN=_stN, stD=_stD, tnS=_tnS, abS=_abS, vlP=_vlP,
                      poi=_poi, w=_w, wa=_wa)


def developpement(R, c, propres=None):
    """Le développement de la vérification ``c`` (active) ; ``propres`` : les développements propres d'un type de la
    famille (plat sur poteau), qui passent avant."""
    f = (propres or {}).get(c.key) or DEVELOPPEMENTS[c.key]
    return f(R, c)


def geometrie(R):
    """Les distances que le tableau des pinces et les vérifications lisent (``moteur`` : « géométrie »), calculées avant eux."""
    u = R.u
    t2, v2 = B.pas("-", 2, R.n_2, u.p2_u)
    return [B.nombre_boulons("n", R.n_1, R.n_2, R.n_b),
            B.e1_mini("e1,min", ("hp", R.h_p), R.e_1, R.n_1, R.p_1, mn(R.e_1, R.e1bot)),
            Sub("e2", "bp - gh - e2b" + t2, dict(v2, bp=("bp", R.b_p), gh=("gh", u.g_h), e2b=("e2,b", R.e2b)), R.e2_p, "mm"),
            *B.geometrie_ame(R, R.e_1, R.e2b, R.n_1, R.n_2, R.p_1, u.p2_u, R.z_p)]


def informations(R):
    """« Articulation – détail éprouvé » : la gorge que la conclusion compare à a (``moteur`` : a_plein)."""
    return [("articulation", "Articulation – détail éprouvé", "SCI P358 §5.3", "", [B.gorge_pleine(R, ("tp", R.t_p), R.fy_L)])]


def limites(R):
    """« Limites » : chaque pièce (fy/γM0, fy/(√3·γM0), fu/γM2), les boulons (αv·fub/γM2), les cordons (fvw,d)."""
    u = R.u
    sup = "Poteau" if "ame" in R else "Poutre porteuse"
    return (B.limites_acier(B.designation("Plat d'âme", "", u.nuance_pl, R.fy_L, R.fu_L) + ", tp = " + fmt(R.t_p) + " mm",
                            R.fy_L, R.fu_L, u)
            + B.limites_acier(B.designation("Poutre portée", u.profil_S, u.nuance_S, R.fy_S, R.fu_S), R.fy_S, R.fu_S, u)
            + B.limites_acier(B.designation(sup, u.profil_P, u.nuance_P, R.fy_P, R.fu_P), R.fy_P, R.fu_P, u)
            + B.limite_boulons(R, "Boulons " + str(R.boulon) + " " + str(u.classe_boulon))
            + [B.limite_cordons("Cordons plat / support (βw = " + F(R.bww, 2) + ")", R.fuw, R.bww, u.gamma_M2, R.fvw)])
