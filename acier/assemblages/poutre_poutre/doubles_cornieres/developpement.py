# -*- coding: utf-8 -*-
"""Le développement de chaque vérification des DOUBLES CORNIÈRES pour la note A3 (contrat : ``acier/assemblages/
developpement.py``) — la brique de la famille, commune aux doubles cornières poutre–poutre et sur poteau
(``poutre_poteau/doubles_cornieres_poteau/developpement.py`` ajoute les siennes et remplace celles que le chaînage
change).

Les substitutions sont CELLES DE L'ÉCRAN : ``formules.lignes`` (« Fv,Rd = αv·fub·A/γM2 = 0,6 × 800 × 245/1,25/10³ =
94,08 kN »), prouvées par tests/test_assemblages_formules.py — une seule écriture de chaque formule. Ce module les
range en lignes, les complète là où l'écran donnait une valeur sans formule (Wel,N, Mc,2,Rd : la section en Té ;
la pression diamétrale : le tableau des deux directions, αb et k1 compris), et écrit la ligne « où / quoi » et la
dernière ligne. Le coefficient des sections nettes y prend son nom (« γM2,net ») quand il diffère de γM2."""
import re
from dataclasses import replace

from acier.formats import F
from acier.js import mn
from acier.note_a3 import developpement as D
from acier.assemblages import developpement_briques as B
from acier.assemblages import une_rangee as UR
from acier.assemblages import materiau as MT
from acier.note_a3.developpement import Sub, SubLit, Texte, fmt
from acier.assemblages.developpement_briques import gamma_net
from . import formules as FO
from acier.assemblages import ed_saisi as ES
from acier.profiles.designation import ecrite


def _net(s, u):
    """Le γ des sections nettes nommé « γM2,net » quand il diffère de γM2 (l'écran écrit « γM2 » partout)."""
    if "gM2n" in s.vals and abs(u.gamma_M2n - u.gamma_M2) > 1e-12:
        return replace(s, vals=dict(s.vals, gM2n=gamma_net(u)))
    return s


def subs_ecran(R, c):
    """Les substitutions de l'écran pour ``c``, à plat, sans la ligne du taux (elle devient la dernière ligne)."""
    out = [_net(s, R.u) for ligne in FO.lignes(R, c) for s in ligne]
    if out and out[-1].nom == "η":
        out.pop()
    return out


def support(R):
    """La pièce qui porte les ailes A : l'âme de la poutre principale, ou l'aile / l'âme du poteau."""
    if "aile" in R:
        return "l'aile du poteau" if R.aile else "l'âme du poteau"
    return "l'âme de la poutre porteuse"


def _cornieres(R):
    """Les cornières, dans une ligne « où / quoi » : leur profil, leur nuance et hc sont dans le bandeau, les limites
    et les formules (une information à un seul endroit, 12/12/2026)."""
    return "deux cornières"


def _dev(c, ou, lignes, quoi, ed, rd):
    return D.Developpement(c.key, ou, lignes, D.fin(c, quoi, ed, rd))


def _z(R):
    """z, de la face d'appui au centre du groupe S : au chapitre des distances quand il est boulonné (``geometrie``) ; soudé, le centre
    de ses cordons, calculé ici."""
    if R.bolt_S:
        return []
    return [Sub("z", "bB - lh**2/(hc + 2*lh)", dict(bB=("bB", R.b_B), lh=("ℓh", R.u.lh_S), hc=("hc", R.L_C)), R.zeff, "mm")]


def effort_T(R, c):
    """NT = 2·n1·n2·Ft,Ed : la traction des boulons P des deux cornières, chacun au plus tendu."""
    files = R.n2_P > 1
    return Sub("NT", "2*n1*" + ("n2*" if files else "") + "Ft",
               dict(n1=("n1", R.n1_P), Ft=("Ft,Ed", R.Ft_P), **(dict(n2=("n2", R.n2_P)) if files else {})), c.Ed, "kN")


def moment_P(R):
    """MP, le moment du groupe P : VEd/2 au bras eP (boulons : du talon au centre des files) ou ew (cordon de bout
    d'aile) — nul quand le moteur ne compte pas cette excentricité (``moteur.M_P`` : l'option « excentricité gA » sur
    Non, la pratique ECCS n°126 / MSB P5 ; ou un cordon calculé par les formules du corrigé), joint à la condition qui
    le donne (NA4)."""
    u = R.u
    if R.M_P == 0:
        if R.bolt_P:
            return [Texte("Excentricité gA non reprise par le groupe P (ECCS n°126, MSB P5) : MP = 0")]
        return [Texte("Excentricité du cordon non comptée (formules du corrigé) : MP = 0")]
    if R.bolt_P:
        if R.n2_P > 1:
            e = Sub("eP", "gA + (n2 - 1)*p2/2", dict(gA=("gA", R.g_A), n2=("n2", R.n2_P), p2=("p2", u.p2_P)), R.e_P, "mm")
        else:
            e = Sub("eP", "gA", dict(gA=("gA", R.g_A)), R.e_P, "mm")
    else:
        e = Sub("ew", "bA - xg", dict(bA=("bA", R.b_A), xg=("xg", R.xg_P)), R.ew_P, "mm")
    return [e, Sub("MP", "V/2*e/1000", dict(V=("VEd", u.V_Ed), e=(e.nom, e.res)), R.M_P, "kNm")]


def groupe_cordons(R, X):
    """ΣL, xg et Ip du groupe de cordons en C d'une cornière (longueurs nominales, ``moteur`` : Lw, xg, Iw)."""
    lh, L = R.u["lh_" + X], R.L_C
    Lw, xg = R["Lw_" + X], R["xg_" + X]
    return [Sub("ΣL", "hc + 2*lh", dict(hc=("hc", L), lh=("ℓh", lh)), Lw, "mm"),
            Sub("xg", "lh**2/Lw", dict(lh=("ℓh", lh), Lw=("ΣL", Lw)), xg, "mm"),
            Sub("Ip", "hc**3/12 + 2*lh*(hc/2)**2 + hc*xg**2 + 2*(lh**3/12 + lh*(lh/2 - xg)**2)",
                dict(hc=("hc", L), lh=("ℓh", lh), xg=("xg", xg)), R["Iw_" + X], "mm³")]


# --- boulons ----------------------------------------------------------------------------------------------------------
def _bv(R, c):
    u = R.u
    X = c.key[-1]
    fv, frd, fz, fx, f = subs_ecran(R, c)
    n, n1, n2, p1, p2 = R["n_" + X], R["n1_" + X], R["n2_" + X], R["p1_" + X], u["p2_" + X]
    Ip, xm, ym = R["Ip_" + X], R["xm_" + X], R["ym_" + X]
    lignes = [B.moment_groupe(u.V_Ed, R.zeff, abs(u.M_Ed), R.M_S)] if X == "S" else moment_P(R)
    lignes.append(B.inertie_groupe(n, n1, n2, p1, p2, Ip))
    if Ip > 0:
        lignes += [Sub("xmax", "(n2 - 1)*p2/2", dict(n2=("n2", n2), p2=("p2", p2)), xm, "mm"),
                   Sub("ymax", "(n1 - 1)*p1/2", dict(n1=("n1", n1), p1=("p1", p1)), ym, "mm")]
    lignes += [fz, fx, f, fv, *B.beta_lf(n1, p1, R["Lj_" + X], R["bLf_" + X], R.d_b), frd]
    b = B.boulon_le_plus_sollicite(R.get("tab" + X))
    if X == "S":
        ou = ("Boulons n1 × n2 = " + str(n1) + " × " + str(n2) + " dans l'âme de la poutre portée, 2 plans de "
              "cisaillement, centre à z = " + fmt(R.zeff) + " mm de la face d'appui")
    else:
        ou = ("Boulons n1 × n2 = " + str(n1) + " × " + str(n2) + " par cornière sur " + support(R)
              + ", 1 plan · k = " + ES.saisie(u.k_rot, 2) + " : traction parasite due à la rotation")
    return _dev(c, ou + (" · le plus sollicité : " + b if b else ""), lignes, "Boulon le plus sollicité", "FEd", "FRd")


def _bt_P(R, c):
    ft, bp, fted = subs_ecran(R, c)
    frd = Sub("FRd", "min(FtRd, BpRd)", dict(FtRd=(ft.nom, ft.res), BpRd=(bp.nom, bp.res)), c.Rd, "kN")
    ou = "Boulon le plus tendu sous NEd, MEd et HEd·z · poinçonnement sous la tête ou l'écrou"
    return _dev(c, ou, [*_z(R), fted, ft, bp, frd], "Boulon le plus tendu", "Ft,Ed", "FRd")


def _bi_P(R, c):
    eta = FO.lignes(R, c)[-1][-1]
    s = Sub("Σ", eta.template, eta.vals, c.Ed, "", 3)
    fv = SubLit("Fv,Ed", "FEd", dict(FEd=("FEd", R.F_P)), R.F_P, "kN", lit="FEd (" + D.renvoi("bv_P") + ")")
    ou = "Boulon le plus sollicité, cisaillement et traction"
    return _dev(c, ou, [fv, s], "Interaction cisaillement + traction", "Σ", "limite")


def sans_traction(ft):
    """Ft,Ed du glissement du groupe P quand rien ne tend ses boulons (``bt_P``, qui l'écrit, n'est alors pas posée)."""
    return [] if ft else [Texte("Aucune traction dans les boulons P : Ft,Ed = 0")]


def _gl(R, c):
    u = R.u
    ou = ("Catégorie " + str(u.cat) + (" : glissement à l'ELS (effort ELU × kser)" if u.cat == "B" else " : glissement à l'ELU")
          + (" · groupe S, 2 surfaces de frottement" if c.key == "gl_S" else " · groupe P, 1 surface de frottement"))
    X = c.key[-1]
    lignes = [B.effort_glissement(R["F_" + X], c, "bv_" + X, u.k_ser if u.cat == "B" else None) if s.nom == "Fs,Ed" else s
              for s in subs_ecran(R, c)]
    return _dev(c, ou, (sans_traction(R.Ft_P) if X == "P" else []) + lignes, "Glissement", "Fs,Ed", "Fs,Rd")


# --- pression diamétrale ----------------------------------------------------------------------------------------------
def portance(R, c, K, X, piece, t_sym, t, fu, e1, e2, e1_sym, e2_sym, p3=None, div=1):
    """Le tableau des deux directions (brique ``portance``), la résistance équivalente de l'interaction et l'effort du
    boulon (F/2 par cornière pour les ailes B)."""
    u = R.u
    Fz, Fx, Fb = R["Fz_" + X], R["Fx_" + X], R["F_" + X]
    tab = B.portance(R, K, t_sym, t, fu, e1, R["p1_" + X], R["n1_" + X], e2, u["p2_" + X], R["n2_" + X], p3=p3,
                     e1_sym=e1_sym, e2_sym=e2_sym)
    lignes = [Sub("F", "sqrt(Fz**2 + Fx**2)", dict(Fz=("Fz", Fz), Fx=("Fx", Fx)), Fb, "kN")]
    if div == 2:
        lignes.append(Sub("FEd", "F/2", dict(F=("F", Fb)), c.Ed, "kN"))
    else:
        lignes.append(Sub("FEd", "F", dict(F=("F", Fb)), c.Ed, "kN"))
    lignes += [tab, B.portance_equivalente(c, "FEd", Fz, Fx, R["Fbv_" + K], R["Fbh_" + K], R["ipd_" + K], div)]
    ou = piece + ", " + t_sym + " = " + fmt(t) + " mm · " + B.effort_repris(R.get("tab" + X), Fz, Fx, "bv_" + X) + UR.ou(R, K)
    return _dev(c, ou, lignes, "Pression diamétrale", "FEd", "Fb,Rd")


def _pdB(R, c):
    return portance(R, c, "B", "S", "Ailes B des " + _cornieres(R), "tc", R.t_C, R.fu_C, mn(R.e1_S, R.e1bot_S), R.e2a_S,
                    "e1,min", "e2", div=2)


def _pdA(R, c):
    return portance(R, c, "A", "P", "Ailes A des " + _cornieres(R), "tc", R.t_C, R.fu_C, mn(R.e1_P, R.e1bot_P), R.e2a_P,
                    "e1,min", "e2")


def _pdS(R, c):
    e1_sym, e1 = B.pince_ame(R)
    return portance(R, c, "S", "S", "Âme de la poutre portée", "tw", R.tw_S, R.fu_S, e1, R.e2b_S, e1_sym, "e2,b")


def _pdP(R, c):
    return portance(R, c, "P", "P", "Aucun bord libre", "twP", R.tw_P, R.fu_P, None, None,
                    "e1", "e2", p3=R.p_3)


# --- cornières ----------------------------------------------------------------------------------------------------------
def _aile(c):
    return "Ailes B" if c.key[-1] == "B" else "Ailes A"


def _cg(R, c):
    ou = _aile(c) + " des " + _cornieres(R) + ", section brute · 1,27 : interaction avec la flexion (ECCS n°126)"
    return _dev(c, ou, subs_ecran(R, c), "Section brute", "VEd", "VRd,g")


def _cn(R, c):
    X = "S" if c.key == "cnB" else "P"
    ou = _aile(c) + " des " + _cornieres(R) + ", section nette au droit des n1 = " + str(R["n1_" + X]) + " trous"
    return _dev(c, ou, subs_ecran(R, c), "Section nette", "VEd", "VRd,n")


def _cb(R, c):
    ou = _aile(c) + " des " + _cornieres(R) + " : bloc arraché (× 2 cornières), traction sur e2 et cisaillement vertical"
    return _dev(c, ou, subs_ecran(R, c), "Rupture de bloc", "VEd", "Veff,2,Rd")


def _fl(R, c):
    s = subs_ecran(R, c)
    if c.key == "flB":
        ou, s = "Ailes B des " + _cornieres(R) + ", flexion dans leur plan à la face d'appui, au bras z", _z(R) + s
    else:
        ou = ("Ailes A des " + _cornieres(R) + ", flexion dans leur plan entre le talon et la file de boulons (ou le "
              "cordon) — bras : hypothèse de la méthode")
    return _dev(c, ou, s, "Flexion", "MEd", "MRd")


def _tsA(R, c):
    s = subs_ecran(R, c)
    if R.bolt_P:
        noms = [x.nom for x in s]
        geo = [Sub("m", "(p3 - tw - 2*tc - 1.6*rc)/2", dict(p3=("p3", R.p_3), tw=("tw", R.tw_S), tc=("tc", R.t_C),
                                                             rc=("rc", R.r_C)), R.m_T, "mm"),
               Sub("n", "min(e2, 1.25*m)", dict(e2=("e2", R.e2a_P), m=("m", R.m_T)), R.n_T, "mm"),
               Sub("ew", "dw/4", dict(dw=("dw", R.d_w)), R.ew_T, "mm"),
               Sub("e1,T", "min(e1, 0.5*(p3 - tw - 2*rc) + d0/2)",
                   dict(e1=("e1,min", mn(R.e1_P, R.e1bot_P)), p3=("p3", R.p_3), tw=("tw", R.tw_S), rc=("rc", R.r_C),
                        d0=("d0", R.d_0)), R.e1A_T, "mm"),
               Sub("p1,T", "min(p1, p3 - tw - 2*rc + d0)", dict(p1=("p1", R.p1_P), p3=("p3", R.p_3), tw=("tw", R.tw_S),
                                                                rc=("rc", R.r_C), d0=("d0", R.d_0)), R.p1A_T, "mm"),
               Sub("Σleff", "2*e1A + (n1 - 1)*p1A", dict(e1A=("e1,T", R.e1A_T), n1=("n1", R.n1_P), p1A=("p1,T", R.p1A_T)),
                   R.leff_T, "mm"),
               Sub("ΣFt,Rd", "2*n1*FtRd", dict(n1=("n1", R.n1_P), FtRd=("Ft,Rd", R.Ft_Rd)), R.SFt_T, "kN")]
        ft = [Sub("FT,Rd", "min(FT1, FT2, FT3)", dict(FT1=("FT,1", R.FT_1), FT2=("FT,2", R.FT_2), FT3=("FT,3", R.FT_3)),
                  c.Rd, "kN")]
        ed = "NT" if "NT" in noms else "NEd"
        s = [effort_T(R, c) if x.nom == "NT" else x for x in s]
        ou = ("Ailes A des " + _cornieres(R) + " fléchies par les boulons P tendus : tronçon en T équivalent "
              "(Tableau 6.2, méthode 2)")
        return _dev(c, ou, geo + s + ft, "Tronçon en T", ed, "FT,Rd")
    ou = "Ailes A soudées : l'aile fléchit du talon au cordon de bout d'aile (rotule plastique au talon)"
    return _dev(c, ou, s, "Rotule au talon", "NT", "NRd")


def _tn(R, c):
    X_t, t = (("tc", R.t_C) if c.key == "tnB" else ("tw", R.tw_S))
    anet = t * (R.L_C - R.n1_S * R.d_0)
    a = Sub("Anet", "t*(hc - n1*d0)", dict(t=(X_t, t), hc=("hc", R.L_C), n1=("n1", R.n1_S), d0=("d0", R.d_0)), anet, "mm²", 0)
    piece = ("Ailes B des " + _cornieres(R) + " (× 2)") if c.key == "tnB" else "Âme de la poutre portée, hauteur hc"
    return _dev(c, piece + " : section nette en traction", [a] + subs_ecran(R, c), "Section nette", "NEd", "Nu,Rd")


def _tb(R, c):
    s = subs_ecran(R, c)
    nom, ah = s[0].vals["Ah"]                                     # l'aire horizontale par unité d'épaisseur : « Ant/tc », « Ant/tw »
    e2 = ("e2", R.e2a_S) if c.key == "tbB" else ("e2,b", R.e2b_S)
    t2, v2 = B.pas("+", 2, R.n2_S, R.u.p2_S)
    s.insert(0, Sub(nom, "e2" + t2 + (" - (n2 - 0.5)*d0" if t2 else " - 0.5*d0"), dict(v2, e2=e2, d0=("d0", R.d_0)), ah, "mm"))
    if len(s) == 3:
        rd = Sub("Veff,1,Rd", "min(V1, V2)", dict(V1=("cas 1", s[1].res), V2=("cas 2", s[2].res)), c.Rd, "kN")
    else:
        rd = Sub("Veff,1,Rd", "V1", dict(V1=("cas 1", s[1].res)), c.Rd, "kN")
    piece = ("Ailes B des " + _cornieres(R)) if c.key == "tbB" else "Âme de la poutre portée"
    ou = piece + " : bloc arraché par la traction — cas 1 entre les rangées, cas 2 vers le bord libre"
    return _dev(c, ou, s + [rd], "Rupture de bloc en traction", "NEd", "Veff,1,Rd")


# --- poutre portée ----------------------------------------------------------------------------------------------------
def _vgS(R, c):
    s = subs_ecran(R, c)
    ou = "Âme de la poutre portée, section brute" + ("" if R.cas_g == 0 else (" (grugée : section en Té)" if R.cas_g == 1
                                                                           else " (grugée en haut et en bas)"))
    return _dev(c, ou, B.aire_cisaillement_poutre(R, 1) + [s[-1]], "Section brute", "VEd", "VRd,g")


def _vnS(R, c):
    ou = "Âme de la poutre portée, section nette au droit des n1 = " + str(R.n1_S) + " trous"
    return _dev(c, ou, subs_ecran(R, c), "Section nette", "VEd", "VRd,n")


def _vbS(R, c):
    ou = "Âme de la poutre portée : bloc arraché vers l'about"
    return _dev(c, ou, subs_ecran(R, c), "Rupture de bloc", "VEd", "Veff,2,Rd")


def _mc2(R, c, nom="Mc,2,Rd"):
    """Mc,2,Rd : la section à la 2e file, Vpl = min(VRd,g ; Veff,2,Rd) (``moteur.Mc_2``)."""
    u = R.u
    V = u.V_Ed
    vm = mn(R.VRd_gS, R.VRd_bS)
    rho = 1 if V <= 0.5 * vm else max(0, 1 - (2 * V / vm - 1) ** 2)
    return [Sub("Vpl,Rd", "min(VRdg, VRdb)", dict(VRdg=("VRd,g", R.VRd_gS), VRdb=("Veff,2,Rd", R.VRd_bS)), vm, "kN"),
            *B.reduction(V, "Vpl,Rd", vm, rho, saisie=R.u.V_Ed),
            Sub(nom, "Wel*fy/gM0/1e6*rho", dict(Wel=("Wel,N", R.W_N), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0), rho=("ρ", rho)),
                c.Rd, "kNm")]


def _mN(R, c):
    u = R.u
    s = subs_ecran(R, c)
    ou = ("Poutre portée grugée (c × dc = " + fmt(u.l_n) + " × " + fmt(max(u.d_nt, u.d_nb)) + " mm) : section à "
          "l'extrémité du grugeage, flexion et cisaillement")
    if R.get("court_N"):
        xn, med = s[0], s[1]
        lignes = B.module_te(R) + [xn, Texte("xN < 2d = " + fmt(2 * R.d_b) + " mm : grugeage court (MSB P5 §4.2.4.2)"),
                                   med] + _mc2(R, c)
        return _dev(c, ou, lignes, "Section du grugeage", "MEd", "Mc,2,Rd")
    med, mrd = s[0], s[-1]
    lignes = B.module_te(R) + [med, B.reprise_vrdg(R.VRd_gS),
                               *B.reduction(u.V_Ed, "Vpl,N,Rd", R.VRd_gS, R.rho_N, saisie=u.V_Ed), mrd]
    return _dev(c, ou, lignes, "Section du grugeage", "MEd", "Mv,N,Rd")


def _m2(R, c):
    med = subs_ecran(R, c)[0]
    ou = "Poutre portée grugée : section à la 2e file de boulons (gh + e2,b + p2 de la face d'appui)"
    return _dev(c, ou, B.module_te(R) + [med] + _mc2(R, c), "Section à la 2e file", "MEd", "Mc,2,Rd")


def _stN(R, c):
    ou = "Grugeage de longueur c = " + fmt(R.u.l_n) + " mm : stabilité locale de l'âme"
    return _dev(c, ou, B.stabilite_longueur(R, c, MT.nominale(R, "S")), "Longueur du grugeage", "c", "c,max")


def _stD(R, c):
    ou = "Grugeage " + ("d'une semelle" if R.cas_g == 1 else "des deux semelles") + " : profondeur"
    return _dev(c, ou, B.stabilite_profondeur(R, c), "Profondeur du grugeage", "dc", "dc,max")


# --- support ------------------------------------------------------------------------------------------------------------
def _bornes_ame(R):
    """et et eb, les longueurs de l'âme porteuse au-dessus et au-dessous des boulons P (bornées à 5·d ; poutre : par
    ses faces zt, zb ; poteau, qui continue : 5·d et p3/2)."""
    v5 = dict(d=("d", R.d_b))
    if "zt_P" in R:
        return [Sub("et", "min(zt, 5*d)", dict(v5, zt=("zt", R.zt_P)), R.et_P, "mm"),
                Sub("eb", "min(zb, p3/2, 5*d)", dict(v5, zb=("zb", R.zb_P), p3=("p3", R.p_3)), R.eb_P, "mm")]
    return [Sub("et", "5*d", v5, R.et_P, "mm"), Sub("eb", "min(p3/2, 5*d)", dict(v5, p3=("p3", R.p_3)), R.eb_P, "mm")]


def _vP(R, c):
    s = ((_bornes_ame(R) if R.bolt_P else []) + subs_ecran(R, c)
         + [Sub("VEd/2", "V/2", dict(V=("VEd", R.u.V_Ed)), c.Ed, "kN")])
    ou = support(R)[2:] + ", un seul côté chargé"
    return _dev(c, ou, s, "Âme porteuse", "VEd/2", s[-2].nom)


# --- soudures -----------------------------------------------------------------------------------------------------------
def _ecrire(s, terme, gabarit, **vals):
    """La substitution ``s``, le terme ``terme`` écrit par son calcul : « |NEd|/2 » = 50/2, non 25."""
    return replace(s, template=re.sub(r"\b" + terme + r"\b", gabarit, s.template),
                   vals=dict({k: v for k, v in s.vals.items() if k != terme}, **vals))


def _w(R, c):
    X = c.key[-1]
    u = R.u
    fv, fw, qz, qx, qn, qw = subs_ecran(R, c)
    fv = replace(fv, unit="N/mm²")                         # (l'écran écrit « MPa » ; la note, comme ses limites)
    if X == "S":
        mom = [Sub("zw", "bB - xg", dict(bB=("bB", R.b_B), xg=("xg", R.xg_S)), R.zw_S, "mm"),
               B.moment_groupe(u.V_Ed, R.zeff, abs(u.M_Ed), R.M_S, z_sym="zw"),
               Sub("M", "MS/2", dict(MS=("MS", R.M_S)), R.M_S / 2, "kNm")]
        qx = _ecrire(qx, "w1", "N/2", N=("|NEd|", abs(u.N_Ed)))
        hors_plan = [Texte("Aucun effort hors du plan des cordons S : qn = 0")]
    else:
        mom = moment_P(R) + [Sub("M", "MP", dict(MP=("MP", R.M_P)), R.M_P, "kNm")]
        H = abs(u.H_Ed)
        qx, hors_plan = _ecrire(qx, "w1", "H/2", H=("|HEd|", H)), [_ecrire(qn, "w2", "N/2", N=("NEd", max(u.N_Ed, 0)))]
        if "qnM" in qn.vals:                                       # (C3 : MEd et le couple HEd·z tendent aussi les cordons P)
            hors_plan = [Sub("qn(MEd)", "M/2*1e6*(hc/2)/(hc**3/12 + 2*lh*(hc/2)**2)",
                             dict(M=("|MEd|", abs(u.M_Ed)), hc=("hc", R.L_C), lh=("ℓh", u.lh_P)), R.qnM_P, "N/mm"), *_z(R),
                         Sub("qn(HEd·z)", "H*z*1000/((tw + 2*ew)*Lw)",
                             dict(H=("|HEd|", H), z=("z", R.zeff), tw=("tw", R.tw_S), ew=("ew", R.ew_P), Lw=("ΣL", R.Lw_P)),
                             R.qnH_P, "N/mm")] + hors_plan
    lignes = groupe_cordons(R, X) + mom + [qz, qx, *hors_plan, qw, fv, fw]
    ou = ("Cordons " + ("ailes B / âme de la poutre portée" if X == "S" else "ailes A / " + support(R)[2:])
          + " : gorge a = " + fmt(R.u["a_" + X]) + " mm, groupe de cordons en répartition élastique (point critique)")
    return _dev(c, ou, lignes, "Cordons", "Fw,Ed", "Fw,Rd")


def _wa(R, c):
    return _dev(c, "Cordons " + ("S" if c.key[-1] == "S" else "P") + " : gorge minimale",
                [Texte("Gorge d'au moins 3 mm (EN 1993-1-8 §4.5.2(2))")], "Gorge", "a,min", "a")


def _wl(R, c):
    s = subs_ecran(R, c)
    return _dev(c, "Cordons " + c.key[-1] + " : longueur minimale (EN 1993-1-8 §4.5.1(2))", s[:1], "Longueur des cordons",
                "L,min", "hc")


DEVELOPPEMENTS = dict(bv_S=_bv, bv_P=_bv, bt_P=_bt_P, bi_P=_bi_P, gl_S=_gl, gl_P=_gl, pdB=_pdB, pdA=_pdA, cgB=_cg, cnB=_cn,
                      cbB=_cb, flB=_fl, cgA=_cg, cnA=_cn, cbA=_cb, flA=_fl, tsA=_tsA, tnB=_tn, tbB=_tb, pdS=_pdS, vgS=_vgS,
                      vnS=_vnS, vbS=_vbS, mN=_mN, m2=_m2, stN=_stN, stD=_stD, tnS=_tn, tbS=_tb, pdP=_pdP, vlP=_vP, vnP=_vP,
                      wS=_w, wP=_w, waS=_wa, waP=_wa, wlS=_wl, wlP=_wl)


def developpement(R, c, propres=None):
    """Le développement de la vérification ``c`` (active) ; ``propres`` : ceux d'un type de la famille (poteau), qui
    passent avant."""
    f = (propres or {}).get(c.key) or DEVELOPPEMENTS[c.key]
    return f(R, c)


def geometrie(R):
    """Les distances que le tableau des pinces et les vérifications lisent (``moteur`` : « géométrie »), calculées avant eux : celles du
    groupe S (l'aile B, l'âme de la poutre portée), puis celles du groupe P (l'aile A, l'âme porteuse ou l'aile du poteau)."""
    u, out = R.u, []
    gh, p3 = ("gh", u.g_h), ("p3", R.p_3)
    if R.bolt_S:
        t2, v2 = B.pas("-", 2, R.n2_S, u.p2_S)
        out += [B.nombre_boulons("n (groupe S)", R.n1_S, R.n2_S, R.n_S),
                B.e1_mini("e1,min (aile B)", ("hc", R.L_C), R.e1_S, R.n1_S, R.p1_S, mn(R.e1_S, R.e1bot_S)),
                Sub("e2 (aile B)", "bB - gh - e2b" + t2, dict(v2, bB=("bB", R.b_B), gh=gh, e2b=("e2,b", R.e2b_S)), R.e2a_S, "mm"),
                *B.geometrie_ame(R, R.e1_S, R.e2b_S, R.n1_S, R.n2_S, R.p1_S, u.p2_S, R.z_S)]
    if R.bolt_P:
        (t1, v1), (t2, v2) = B.pas("-", 1, R.n1_P, R.p1_P), B.pas("-", 2, R.n2_P, u.p2_P)
        out += [B.nombre_boulons("n (groupe P)", R.n1_P, R.n2_P, R.n_P),
                Sub("p3", "tw + 2*gA", dict(tw=("tw", R.tw_S), gA=("gA", R.g_A)), R.p_3, "mm"),
                B.e1_mini("e1,min (aile A)", ("hc", R.L_C), R.e1_P, R.n1_P, R.p1_P, mn(R.e1_P, R.e1bot_P)),
                Sub("e2 (aile A)", "bA - gA" + t2, dict(v2, bA=("bA", R.b_A), gA=("gA", R.g_A)), R.e2a_P, "mm")]
        if "zt_P" in R:
            out += [Sub("zt", ("dz + " if u.d_top else "") + "zc + e1", dict(zc=("zc", u.z_C), e1=("e1", R.e1_P), **(
                        dict(dz=("Δz", u.d_top)) if u.d_top else {})), R.zt_P, "mm"),
                    Sub("zb", "hP - zt" + t1, dict(v1, hP=("hP", R.h_P), zt=("zt", R.zt_P)), R.zb_P, "mm")]
        if R.get("aile"):
            files = R.n2_P > 1
            out.append(Sub("e (aile du poteau)", "(bP - p3)/2" + (" - p2" if files else ""), dict(
                bP=("bP", R.b_P), p3=p3, **(dict(p2=("p2", u.p2_P)) if files else {})), R.e_P_fl, "mm"))
    return out


def limites(R, sup="Poutre porteuse"):
    """« Limites » : chaque pièce (fy/γM0, fy/(√3·γM0), fu/γM2), les boulons (αv·fub/γM2, et 0,9·fub/γM2 si le groupe
    P est boulonné), les cordons (fvw,d) s'il y en a."""
    u = R.u
    out = (B.limites_acier(B.designation("Cornières", ecrite(R.corn_txt), u.nuance_C, R.fy_C, R.fu_C), R.fy_C, R.fu_C, u)
           + B.limites_acier(B.designation("Poutre portée", u.profil_S, u.nuance_S, R.fy_S, R.fu_S), R.fy_S, R.fu_S, u)
           + B.limites_acier(B.designation(sup, u.profil_P, u.nuance_P, R.fy_P, R.fu_P), R.fy_P, R.fu_P, u))
    if R.bolt_S or R.bolt_P:
        out += B.limite_boulons(R, "Boulons " + str(R.boulon) + " " + str(u.classe_boulon), traction=R.bolt_P)
    for X, lab in (("S", "Cordons S"), ("P", "Cordons P")):
        if not R["bolt_" + X]:
            out.append(B.limite_cordons(lab + " (βw = " + F(R["bww_" + X], 2) + ")", R["fuw_" + X], R["bww_" + X], u.gamma_M2,
                                        R["fvw_" + X]))
    return out
