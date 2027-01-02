# -*- coding: utf-8 -*-
"""Le développement de chaque vérification de la PLATINE D'ABOUT pour la note A3 (contrat :
``acier/note_a3/developpement.py``) — la brique de la famille : les vérifications communes à la platine d'about
poutre–poutre et sur poteau, écrites ici une fois (les deux moteurs nomment les mêmes grandeurs : ``R.FRd_g``,
``R.Fbb_L``, ``R.VRd_bp``, ``R.FT_Rd``…). ``poutre_poteau/platine_about_poteau/developpement.py`` ajoute les siennes
(aile et âme du poteau) et donne son élément porteur (``Porteur`` : la pression diamétrale sur le poteau, l'épaisseur
que le poinçonnement lit, les longueurs cisaillées de son âme).

Chaque ligne écrit la formule du moteur (``moteur.py``, ``mecanique``, ``sci``) terme pour terme ; son résultat est
la grandeur que le moteur a calculée. Une grandeur déjà écrite dans un chapitre précédent (Fv,Rd, Fb,P,Rd, Fv,Ed,
Ft,Ed, Ft,Rd, ℓw, AT, hT…) y est reprise comme un terme, sans être réécrite (une information à un seul endroit).

COPIES NOMMÉES — ce que ``R`` ne garde pas, recalculé ici avec la formule du moteur, terme pour terme, et TENU par la
ligne qui l'emploie (le test des substitutions évalue cette ligne et y retrouve le résultat du moteur) :

- les seuils : 0,8·Fv,Rd (SCI P358 Check 8, ``sci.groupe_boulons``) et 1,36·p3 (k du bloc, platine courte) — la
  branche écrite est celle que le moteur a prise (``R.branche_g``, ``R.k_bloc``), et la ligne qui la suit (FRd,
  VRd,b) redonne son résultat ;
- tronçon en T de la platine (``moteur.tronçon_en_T`` ; sur poteau ``mecanique.leff_platine_bords_libres``) : les
  mécanismes de Σleff (cercles et non-cercles, rangées en groupe et isolées) — tenus par Σleff,1 et Σleff,2 ;
  Mpl,1 et Mpl,2 — tenus par FT,1 et FT,2 ; ΣFt,Rd et, en chaînage poutre–poutre, Ft,Rd,u — tenus par FT,2 et FT,3 ;
- plafonds du chaînage (``sci.leff_chainage``) : e1A, e1A' et p1A — tenus par Σleff,ch (``R.leff_sci``) ;
- cordons en chaînage (poutre–poutre) : fvw,u — tenu par Fw,Rd,u."""
import math
from dataclasses import dataclass
from typing import Callable

from acier.formats import F
from acier.note_a3 import developpement as D
from acier.assemblages import developpement_briques as B
from acier.assemblages import materiau as MT
from acier.assemblages import sci as SCI
from acier.note_a3.developpement import Sub, Texte, fmt, valeur
from acier.assemblages.developpement_briques import gamma_net

PI = math.pi
R2 = math.sqrt(2)


@dataclass
class Porteur:
    """L'élément porteur d'une variante, chaque champ une fonction de ``R`` : ``nom`` (dans les lignes « où /
    quoi » : « l'âme porteuse »), ``piece`` (en tête de la ligne « où / quoi » de ses chapitres : « âme de la poutre
    principale ») et ``bord`` (ce qui borde ses boulons : « sans bord libre »), la pression diamétrale d'un boulon sur
    lui (``bearing`` : ses lignes, la dernière est « Fb,P,Rd » ; ``fb`` : sa valeur), le symbole et l'épaisseur que le
    poinçonnement lit (``t``), les longueurs cisaillées de son âme (``longueurs`` : jusqu'à et, eb), sa pince quand il a
    un bord libre à côté des boulons (``pince`` : (symbole, valeur) — le bout d'aile d'un poteau —, ou None)."""
    nom: Callable
    piece: Callable
    bord: Callable
    bearing: Callable
    fb: Callable
    t: Callable
    longueurs: Callable
    pince: Callable = lambda R: None


# --- utilitaires ------------------------------------------------------------------------------------------------------
def actif(R, cle):
    """La vérification ``cle`` est-elle posée (active) par le moteur ?"""
    c = R.ck.get(cle)
    return bool(c is not None and c.active)


def _majuscule(t):
    return t[:1].upper() + t[1:]


def fb_sub(R, nom, k1, ab, fu, t, res):
    """Fb,Rd = k1·αb·fu·d·t/γM2 (× kt, trous surdimensionnés) — ``k1``, ``ab``, ``fu``, ``t`` : (symbole, valeur)."""
    kt, v = ("*kt", dict(kt=("kt", R.k_trou))) if R.k_trou != 1 else ("", {})
    return Sub(nom, "k1*ab*fu*d*t/gM2/1000" + kt,
               dict(k1=k1, ab=ab, fu=fu, d=("d", R.d_b), t=t, gM2=("γM2", R.u.gamma_M2), **v), res, "kN")


def alpha_b(R, nom, pince, fu, res):
    """αb = min(e/(3·d0) ; p1/(3·d0) − 1/4 ; fub/fu ; 1) — ``pince`` : (symbole, valeur) d'un bord libre, ou None ;
    l'entraxe p1 n'entre que s'il y a plusieurs rangées."""
    termes, v = [], dict(d0=("d0", R.d_0), fub=("fub", R.f_ub), fu=fu)
    if pince is not None:
        termes.append("e/(3*d0)")
        v["e"] = pince
    if R.n_1 > 1:
        termes.append("p1/(3*d0) - 0.25")
        v["p1"] = ("p1", R.p_1)
    return Sub(nom, "min(" + ", ".join(termes + ["fub/fu", "1"]) + ")", v, res, "")


def _fv_ed(R):
    return Sub("Fv,Ed", "V/n", dict(V=("VEd", R.u.V_Ed), n=("n", R.n_b)), R.Fv_Ed, "kN")


def _ft_ed(R, N, res):
    return Sub("Ft,Ed", "N/n", dict(N=("NEd", N), n=("n", R.n_b)), res, "kN")


# --- boulons ------------------------------------------------------------------------------------------------------------
def bearing_platine(R):
    """La pression diamétrale d'un boulon sur la PLATINE : k1 des deux files (bord latéral e2, entraxe p3), αb et
    Fb,Rd des boulons d'extrémité (pince e1,min) et, s'il y en a, des boulons intérieurs (entraxe p1)."""
    d0, fu = ("d0", R.d_0), ("fu", R.fu_L)
    lignes = [Sub("k1", "min(2.8*e2/d0 - 1.7, 1.4*p3/d0 - 1.7, 2.5)", dict(e2=("e2", R.e_2), p3=("p3", R.p_3), d0=d0),
                  R.k1_L, ""),
              Sub("αb,b", "min(e1/(3*d0), fub/fu, 1)", dict(e1=("e1,min", R.e1_min), d0=d0, fub=("fub", R.f_ub), fu=fu),
                  R.abb_L, ""),
              fb_sub(R, "Fb,b,Rd", ("k1", R.k1_L), ("αb,b", R.abb_L), fu, ("tp", R.t_p), R.Fbb_L)]
    if R.n_b > 2:
        lignes += [Sub("αb,i", "min(p1/(3*d0) - 0.25, fub/fu, 1)", dict(p1=("p1", R.p_1), d0=d0, fub=("fub", R.f_ub), fu=fu),
                       R.abi_L, ""),
                   fb_sub(R, "Fb,i,Rd", ("k1", R.k1_L), ("αb,i", R.abi_L), fu, ("tp", R.t_p), R.Fbi_L)]
    return lignes


def _bg(R, c, P):
    fv = ("Fv,Rd", R.Fv_Rd)
    lignes = [B.fv_rd(R)]
    if R.bLf < 1:
        lignes += B.beta_lf(R.n_1, R.p_1, R.Lj, R.bLf, R.d_b)
    lignes += bearing_platine(R) + P.bearing(R)
    termes = dict(b=("Fb,b,Rd", R.Fbb_L))
    if R.n_b > 2:
        termes["i"] = ("Fb,i,Rd", R.Fbi_L)
    termes["P"] = ("Fb,P,Rd", P.fb(R))
    lignes.append(Sub("Fb,Rd", "min(" + ", ".join(termes) + ")", termes, R.Fb_min, "kN"))
    if R.bLf < 1:
        s_nom, s_t, s_v = "0,8·βLf·Fv,Rd", "0.8*bLf*FvRd", dict(bLf=("βLf", R.bLf), FvRd=fv)
    else:
        s_nom, s_t, s_v = "0,8·Fv,Rd", "0.8*FvRd", dict(FvRd=fv)
    lignes.append(Sub(s_nom, s_t, s_v, SCI.K_ROT * (R.Fv_Rd * R.bLf), "kN"))
    n = ("n", R.n_b)
    if R.branche_g.startswith("n·"):                   # la branche que le moteur a prise (``sci.groupe_boulons``)
        lignes += [Texte("Fb,Rd ≤ " + s_nom + " : la pression diamétrale décide"),
                   Sub("FRd", "n*Fb", dict(n=n, Fb=("Fb,Rd", R.Fb_min)), c.Rd, "kN")]
    else:
        lignes += [Texte("Fb,Rd > " + s_nom + " : le cisaillement des boulons décide"),
                   Sub("FRd", "0.8*n*bLf*FvRd" if R.bLf < 1 else "0.8*n*FvRd", dict(s_v, n=n), c.Rd, "kN")]
    ou = (str(R.n_b) + " boulons (" + str(R.n_1) + " × 2 files), 1 plan de cisaillement, groupe centré ; pression "
          "diamétrale sur la platine et " + P.nom(R) + ("" if R.k_trou == 1 else " ; trous surdimensionnés : kt = "
                                                      + fmt(R.k_trou)))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Groupe de boulons", "VEd", "FRd"))


def _gl(R, c):
    u = R.u
    catB = u.cat == "B"
    g3 = ("γM3,ser", u.gamma_M3s) if catB else ("γM3", u.gamma_M3)
    v = dict(ks=("ks", u.k_s), mu=("μ", u.mu_s), FpC=("Fp,C", R.Fp_C), gM3=g3)
    lignes = [Sub("Fp,C", "0.7*fub*As/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b)), R.Fp_C, "kN")]
    if R.Ft_Ed > 0:
        vt = dict(v, FtEd=("Ft,Ed", R.Ft_Ed))
        if catB:                                  # à l'ELS, la traction aussi (§3.9.2 : Ft,Ed,ser)
            vt["kser"] = ("kser", u.k_ser)
        lignes += [_ft_ed(R, R.N_elu, R.Ft_Ed),
                   Sub("Fs,Rd", "ks*mu*max(0, FpC - 0.8*FtEd" + ("*kser" if catB else "") + ")/gM3", vt, c.Rd, "kN")]
    else:
        lignes.append(Sub("Fs,Rd", "ks*mu*FpC/gM3", v, c.Rd, "kN"))
    lignes.append(_fv_ed(R))
    if catB:
        lignes.append(Sub("Fs,Ed", "FvEd*kser", dict(FvEd=("Fv,Ed", R.Fv_Ed), kser=("kser", u.k_ser)), c.Ed, "kN"))
    ou = ("Catégorie " + str(u.cat) + (" : glissement à l'ELS (effort ELU × kser)" if catB else " : glissement à l'ELU")
          + ", 1 surface de frottement")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Par boulon", "Fs,Ed" if catB else "Fv,Ed", "Fs,Rd"))


def _bvt(R, c):
    u = R.u
    lignes = [] if actif(R, "gl") else [_fv_ed(R), _ft_ed(R, R.N_elu, R.Ft_Ed)]
    lignes.append(Sub("Ft,Rd", "0.9*fub*As/gM2/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b), gM2=("γM2", u.gamma_M2)),
                      R.Ft_Rd, "kN"))
    if R.Fv_Rd > 0 and R.Ft_Rd > 0:
        vs = dict(FvEd=("Fv,Ed", R.Fv_Ed), FvRd=("Fv,Rd", R.Fv_Rd), FtEd=("Ft,Ed", R.Ft_Ed), FtRd=("Ft,Rd", R.Ft_Rd))
        if R.bLf < 1:                             # βLf (assemblage long) est écrit par le groupe de boulons
            vs["bLf"] = ("βLf", R.bLf)
        lignes.append(Sub("Σ", ("FvEd/(bLf*FvRd)" if R.bLf < 1 else "FvEd/FvRd") + " + FtEd/(1.4*FtRd)", vs, c.Ed, "", 3))
    else:
        lignes.append(Texte("Fv,Rd ou Ft,Rd nul : l'interaction n'est pas calculable"))
    ou = "Boulon le plus sollicité : VEd/n et NEd/n (l'effet de levier est dans le tronçon en T de la platine)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Interaction cisaillement + traction", "Σ", "limite"))


# --- platine ------------------------------------------------------------------------------------------------------------
def _pcg(R, c):
    u = R.u
    lignes = [Sub("VRd,g", "2*hp*tp*fy/(1.27*sqrt(3)*gM0)/1000",
                  dict(hp=("hp", R.h_p), tp=("tp", R.t_p), fy=("fy", R.fy_L), gM0=("γM0", u.gamma_M0)), c.Rd, "kN")]
    ou = "Deux plans hp × tp, un de chaque côté de l'âme portée ; 1,27 : flexion de la platine dans son plan"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section brute", "VEd", "VRd,g"))


def _pcn(R, c):
    u = R.u
    lignes = [Sub("Av,net", "tp*(hp - n1*d0)", dict(tp=("tp", R.t_p), hp=("hp", R.h_p), n1=("n1", R.n_1), d0=("d0", R.d_0)),
                  R.Avn_p, "mm²", 0),
              Sub("VRd,n", "2*Avn*fu/(sqrt(3)*gM2n)/1000", dict(Avn=("Av,net", R.Avn_p), fu=("fu", R.fu_L), gM2n=gamma_net(u)),
                  c.Rd, "kN")]
    ou = "Deux plans nets, n1 = " + str(R.n_1) + " trous Ø" + fmt(R.d_0) + " par plan"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "VEd", "VRd,n"))


def _pcb(R, c):
    u = R.u
    v = dict(tp=("tp", R.t_p), d0=("d0", R.d_0))
    lignes = [Sub("Ant", "tp*(e2 - 0.5*d0)", dict(v, e2=("e2", R.e_2)), R.Ant_p, "mm²", 0)]
    if R.n_1 > 1:
        lignes += [Sub("Anv", "tp*(e1 + (n1 - 1)*p1 - (n1 - 0.5)*d0)",
                       dict(v, e1=("e1,min", R.e1_min), n1=("n1", R.n_1), p1=("p1", R.p_1)), R.Anv_p, "mm²", 0),
                   Sub("1,36·p3", "1.36*p3", dict(p3=("p3", R.p_3)), 1.36 * R.p_3, "mm"),
                   Texte("hp ≥ 1,36·p3 : flexion de la platine négligeable, k = 1 (§3.10.2(2))" if R.hp_136 else
                         "hp < 1,36·p3 : platine fléchie, k = 0,5 (§3.10.2(3))")]
    else:
        lignes += [Sub("Anv", "tp*(e1 - 0.5*d0)", dict(v, e1=("e1,min", R.e1_min)), R.Anv_p, "mm²", 0),
                   Texte("Une rangée : k = 1 (§3.10.2(2))")]
    lignes.append(Sub("VRd,b", "2*(k*fu*Ant/gM2n + fy*Anv/(sqrt(3)*gM0))/1000",
                      dict(k=("k", R.k_bloc), fu=("fu", R.fu_L), Ant=("Ant", R.Ant_p), gM2n=gamma_net(u), fy=("fy", R.fy_L),
                           Anv=("Anv", R.Anv_p), gM0=("γM0", u.gamma_M0)), c.Rd, "kN"))
    ou = "Deux blocs : traction sur e2, cisaillement de la rangée extrême au bord (pince e1,min)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Rupture de bloc", "VEd", "VRd,b"))


def _pip(R, c):
    u = R.u
    if R.p_3 > R.tw_S:
        lignes = [Sub("VRd,ip", "2*tp*hp**2*fy/(3*(p3 - tw)*gM0)/1000",
                      dict(tp=("tp", R.t_p), hp=("hp", R.h_p), fy=("fy", R.fy_L), p3=("p3", R.p_3), tw=("tw", R.tw_S),
                           gM0=("γM0", u.gamma_M0)), c.Rd, "kN")]
    else:
        lignes = [Texte("p3 ≤ tw : pas de bras, la flexion dans le plan est sans effet")]
    ou = "hp < 1,36·p3 : chaque moitié de la platine porte VEd/2 au bras (p3 − tw)/2"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Platine courte", "VEd", "VRd,ip"))


# --- tronçon en T de la platine (traction) --------------------------------------------------------------------------------
def leff_platine(R, m, e):
    """Σleff de la platine à bords libres en haut (pince e1) et en bas (e1') — ``moteur.tronçon_en_T`` (poutre–poutre)
    et ``mecanique.leff_platine_bords_libres`` (sur poteau), les mêmes formules. Rend ``(lignes, Σleff,1, Σleff,2)`` :
    les mécanismes (copies nommées), puis les gabarits ``(template, vals)`` de Σleff,1 et Σleff,2."""
    n1, p = R.n_1, R.p_1
    e1h, e1b = R.e_1, R.e1bot
    v = dict(m=("m", m), e=("e2", e), e1=("e1", e1h), e1b=("e1'", e1b), p1=("p1", p), n1=("n1", n1))
    if n1 == 1:
        cp = min(PI * m, 2 * e1h) + min(PI * m, 2 * e1b)
        nc = min(2 * m + 0.625 * e, e1h) + min(2 * m + 0.625 * e, e1b)
        lignes = [Sub("Σleff,cp", "min(pi*m, 2*e1) + min(pi*m, 2*e1b)", v, cp, "mm"),
                  Sub("Σleff,nc", "min(2*m + 0.625*e, e1) + min(2*m + 0.625*e, e1b)", v, nc, "mm")]
        return lignes, ["cp", "nc"], dict(cp=("Σleff,cp", cp), nc=("Σleff,nc", nc)), ["nc"]

    def bout(e1):
        return dict(cp_s=min(2 * PI * m, PI * m + 2 * e1), nc_s=min(4 * m + 1.25 * e, 2 * m + 0.625 * e + e1),
                    cp_g=min(PI * m + p, 2 * e1 + p), nc_g=min(2 * m + 0.625 * e + 0.5 * p, e1 + 0.5 * p))
    bh, bb = bout(e1h), bout(e1b)
    i = n1 - 2
    cp_g = bh["cp_g"] + bb["cp_g"] + i * 2 * p
    nc_g = bh["nc_g"] + bb["nc_g"] + i * p
    cp_i = bh["cp_s"] + bb["cp_s"] + i * 2 * PI * m
    nc_i = bh["nc_s"] + bb["nc_s"] + i * (4 * m + 1.25 * e)
    k = "(n1 - 2)*" if i > 1 else ""

    def somme(haut, bas, milieu):
        return " + ".join([haut, bas] + ([k + milieu] if i > 0 else []))
    lignes = [
        Sub("Σleff,cp,g", somme("min(pi*m + p1, 2*e1 + p1)", "min(pi*m + p1, 2*e1b + p1)", "2*p1"), v, cp_g, "mm"),
        Sub("Σleff,nc,g", somme("min(2*m + 0.625*e + 0.5*p1, e1 + 0.5*p1)", "min(2*m + 0.625*e + 0.5*p1, e1b + 0.5*p1)",
                                "p1"), v, nc_g, "mm"),
        Sub("Σleff,cp,i", somme("min(2*pi*m, pi*m + 2*e1)", "min(2*pi*m, pi*m + 2*e1b)", "2*pi*m"), v, cp_i, "mm"),
        Sub("Σleff,nc,i", somme("min(4*m + 1.25*e, 2*m + 0.625*e + e1)", "min(4*m + 1.25*e, 2*m + 0.625*e + e1b)",
                                "(4*m + 1.25*e)"), v, nc_i, "mm")]
    vals = dict(cpg=("Σleff,cp,g", cp_g), ncg=("Σleff,nc,g", nc_g), cpi=("Σleff,cp,i", cp_i), nci=("Σleff,nc,i", nc_i))
    return lignes, ["cpg", "ncg", "cpi", "nci"], vals, ["ncg", "nci"]


def plafond_chainage(R):
    """Le plafond du chaînage (``sci.leff_chainage``, SCI P358 Check 11) : e1A, e1A' et p1A (copies nommées), puis
    Σleff,ch du moteur (``R.leff_sci``)."""
    libre = R.p_3 - R.tw_S - 2 * R.a_w * R2
    pe, pp = 0.5 * libre + R.d_0 / 2, libre + R.d_0
    v = dict(p3=("p3", R.p_3), tw=("tw", R.tw_S), a=("a", R.a_w), d0=("d0", R.d_0))
    e1a, e1ab, p1a = min(R.e_1, pe), min(R.e1bot, pe), min(R.p_1, pp)
    lignes = [Sub("e1A", "min(e1, 0.5*(p3 - tw - 2*a*sqrt(2)) + d0/2)", dict(v, e1=("e1", R.e_1)), e1a, "mm"),
              Sub("e1A'", "min(e1b, 0.5*(p3 - tw - 2*a*sqrt(2)) + d0/2)", dict(v, e1b=("e1'", R.e1bot)), e1ab, "mm")]
    va = dict(e1A=("e1A", e1a), e1Ab=("e1A'", e1ab))
    if R.n_1 > 1:
        lignes += [Sub("p1A", "min(p1, p3 - tw - 2*a*sqrt(2) + d0)", dict(v, p1=("p1", R.p_1)), p1a, "mm"),
                   Sub("Σleff,ch", "e1A + e1Ab + (n1 - 1)*p1A", dict(va, n1=("n1", R.n_1), p1A=("p1A", p1a)), R.leff_sci, "mm")]
    else:
        lignes.append(Sub("Σleff,ch", "e1A + e1Ab", va, R.leff_sci, "mm"))
    return lignes


def _min(cles):
    return cles[0] if len(cles) == 1 else "min(" + ", ".join(cles) + ")"


BORNE = 1e-6        # la borne des bras m et n dans le moteur (``max(…, 1e-6)``) : un bras nul


def bras(nom, gabarit, v, res):
    """Un bras du tronçon en T (m, n) : sa formule ; s'il est borné par le moteur (10⁻⁶ mm : les boulons sont sur le
    cordon ou le congé), « max(formule ; 0) »."""
    return Sub(nom, ("max(" + gabarit + ", 0)") if res <= BORNE else gabarit, v, res, "mm")


def bras_nul(m):
    """La ligne d'un tronçon en T sans bras de levier (``m`` borné par le moteur) : ses modes 1 et 2 n'ont plus de
    formule à remplacer (une division par un bras de 10⁻⁶ mm) — ils sont écrits par leur valeur."""
    return Texte("m ≤ 0 : les boulons sont sur le cordon ou le congé, sans bras de levier ; le moteur borne m et n à "
                 "10⁻⁶ mm — Σleff, Mpl, FT,1 et FT,2 par leur valeur")


def modes_T(R, c, t, f, g, l1, l2, mpl1, m, n, ew, FT, sft):
    """Les modes du tronçon en T (EN 1993-1-8 Tableau 6.2, méthode 2 — ``mecanique.troncon_T``) : Mpl,1 et Mpl,2
    (kNm ; ``mpl1`` : celui du moteur en N·mm, ou None), FT,1 (méthode 1 si son dénominateur s'annule), FT,2,
    FT,3 = ΣFt,Rd, FT,Rd. ``t`` : (symbole, épaisseur) de l'aile fléchie ; ``f``, ``g`` : la résistance et son γ
    (symbole, valeur) ; ``FT`` : (FT,1, FT,2, FT,3) du moteur ; ``sft`` : (symbole, valeur) de ΣFt,Rd. Sans bras de
    levier (``m`` borné), Mpl, FT,1 et FT,2 sont écrits par leur valeur (``bras_nul``)."""
    mp1 = (0.25 * l1 * t[1] * t[1] * (f[1] / g[1]) if mpl1 is None else mpl1) / 1e6
    mp2 = 0.25 * l2 * t[1] * t[1] * (f[1] / g[1]) / 1e6
    tm = dict(t=t, f=f, g=g)
    FT1, FT2, FT3 = FT
    if m <= BORNE:
        lignes = [valeur("Mpl,1", mp1, "kNm"), valeur("Mpl,2", mp2, "kNm"), valeur("FT,1", FT1, "kN"),
                  valeur("FT,2", FT2, "kN")]
    else:
        lignes = [Sub("Mpl,1", "0.25*leff*t**2*f/g/1e6", dict(tm, leff=("Σleff,1", l1)), mp1, "kNm"),
                  Sub("Mpl,2", "0.25*leff*t**2*f/g/1e6", dict(tm, leff=("Σleff,2", l2)), mp2, "kNm")]
        if 2 * m * n - ew * (m + n) > 0:
            lignes.append(Sub("FT,1", "(8*n - 2*ew)*Mpl*1000/(2*m*n - ew*(m + n))",
                              dict(n=("n", n), ew=("ew", ew), Mpl=("Mpl,1", mp1), m=("m", m)), FT1, "kN"))
        else:
            lignes += [Texte("2·m·n − ew·(m + n) ≤ 0 : méthode 1"),
                       Sub("FT,1", "4*Mpl*1000/m", dict(Mpl=("Mpl,1", mp1), m=("m", m)), FT1, "kN")]
        lignes.append(Sub("FT,2", "(2*Mpl*1000 + n*SFt)/(m + n)", dict(Mpl=("Mpl,2", mp2), n=("n", n), SFt=sft, m=("m", m)),
                          FT2, "kN"))
    lignes += [Sub("FT,3", "SFt", dict(SFt=sft), FT3, "kN"),
               Sub("FT,Rd", "min(FT1, FT2, FT3)", dict(FT1=("FT,1", FT1), FT2=("FT,2", FT2), FT3=("FT,3", FT3)), c.Rd, "kN")]
    return lignes


def ft_boulons(R):
    """Ft,Rd d'un boulon et ΣFt,Rd du groupe — à l'ELU, Ft,Rd est écrit par l'interaction (``bvt``) : il n'est repris
    ici que comme un terme ; en chaînage, Ft,Rd,u = 0,9·fub·As/γMu (``R.Ft_Rd_u`` sur poteau ; poutre–poutre : la
    copie nommée de ``RS.Ft_Rd(fub, As, γMu)``). Rend ``(lignes, (symbole, ΣFt,Rd))``."""
    u = R.u
    if R.tying:
        ft = R.get("Ft_Rd_u", 0.9 * R.f_ub * R.As_b / u.gamma_Mu / 1000)
        lignes = [Sub("Ft,Rd,u", "0.9*fub*As/gMu/1000", dict(fub=("fub", R.f_ub), As=("As", R.As_b), gMu=("γMu", u.gamma_Mu)),
                      ft, "kN")]
        sym = "Ft,Rd,u"
    else:
        ft, lignes, sym = R.Ft_Rd, [], "Ft,Rd"
    sft = R.get("SFt", R.n_b * ft)
    lignes.append(Sub("ΣFt,Rd", "2*n1*Ft", dict(n1=("n1", R.n_1), Ft=(sym, ft)), sft, "kN"))
    return lignes, ("ΣFt,Rd", sft)


def _ptT(R, c, P):
    u = R.u
    ty = R.tying
    f = ("fu", R.fu_L) if ty else ("fy", R.fy_L)
    g = ("γMu", u.gamma_Mu) if ty else ("γM0", u.gamma_M0)
    m, n, e = R.m_T, R.nT, R.e_2
    vn, eP = dict(e2=("e2", e), m=("m", m)), P.pince(R)      # emin : la plus petite pince des DEUX pièces (Figure 6.8)
    if eP:
        vn["e"] = eP
    lignes = [bras("m", "(p3 - tw)/2 - 0.8*a*sqrt(2)", dict(p3=("p3", R.p_3), tw=("tw", R.tw_S), a=("a", R.a_w)), m),
              bras("n", "min(e2, e, 1.25*m)" if eP else "min(e2, 1.25*m)", vn, n),
              Sub("ew", "dw/4", dict(dw=("dw", R.d_w)), R.ew_T, "mm")]
    if m <= BORNE:
        lignes += [bras_nul(m), valeur("Σleff,1", R.leff_T, "mm"), valeur("Σleff,2", R.leff2_T, "mm")]
    else:
        mec, c1, vals, c2 = leff_platine(R, m, e)
        lignes += mec
        if ty:
            lignes += plafond_chainage(R)
            c1, c2 = c1 + ["ch"], c2 + ["ch"]
            vals = dict(vals, ch=("Σleff,ch", R.leff_sci))
        lignes += [Sub("Σleff,1", _min(c1), {k: vals[k] for k in c1}, R.leff_T, "mm"),
                   Sub("Σleff,2", _min(c2), {k: vals[k] for k in c2}, R.leff2_T, "mm")]
    l_ft, sft = ft_boulons(R)
    lignes += l_ft + modes_T(R, c, ("tp", R.t_p), f, g, R.leff_T, R.leff2_T, R.get("Mpl1_T"), m, n, R.ew_T,
                             (R.FT1, R.FT2, R.FT3), sft)
    ou = ("Deux demi-platines fléchies par les boulons tendus, bords libres en haut et en bas"
          + (" ; chaînage : fu/γMu, Σleff plafonnée (SCI P358 Check 11)" if ty else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tronçon en T", "NEd", "FT,Rd"))


# --- poinçonnement --------------------------------------------------------------------------------------------------------
def _pp(R, c, P, g):
    tsym, t = P.t(R)
    # à l'ELU, Ft,Ed = NEd/n est écrit par l'interaction (bvt, toujours posée sous une traction ELU)
    lignes = [_ft_ed(R, R.N_ty, c.Ed)] if R.tying else []
    lignes.append(Sub("Bp,Rd", "0.6*pi*dm*min(tp*fu, t*fuP)/g/1000",
                      dict(dm=("dm", R.d_m), tp=("tp", R.t_p), fu=("fu", R.fu_L), t=(tsym, t), fuP=("fu,P", R.fu_P), g=g),
                      c.Rd, "kN"))
    ou = "Tête ou écrou du boulon le plus tendu, sur la pièce la plus faible : platine ou " + P.nom(R)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Boulon le plus tendu", "Ft,Ed", "Bp,Rd"))


# --- poutre portée --------------------------------------------------------------------------------------------------------
def _vwS(R, c):
    u = R.u
    lignes = [Sub("Av", "0.9*hp*tw", dict(hp=("hp", R.h_p), tw=("tw", R.tw_S)), R.Av_w, "mm²", 0),
              Sub("VRd", "Av*fy/(sqrt(3)*gM0)/1000", dict(Av=("Av", R.Av_w), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0)), c.Rd,
                  "kN")]
    ou = "Âme au droit de la platine, hauteur hp ; 0,9 : section rectangulaire"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme", "VEd", "VRd"))


def _vgS(R, c):
    u = R.u
    lignes = B.aire_cisaillement_poutre(R, SCI.K_AV) + [
        Sub("VRd,g", "Av*fy/(sqrt(3)*gM0)/1000", dict(Av=("Av", R.Av_S), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0)), c.Rd, "kN")]
    ou = "Section réduite " + ("en Té (une semelle grugée)" if R.cas_g == 1 else "rectangulaire (deux semelles grugées)")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section grugée", "VEd", "VRd,g"))


def _mN(R, c):
    u = R.u
    V = u.V_Ed
    deja = {"hT", "AT"} if actif(R, "vgS") else set()       # écrits par le cisaillement de la section grugée
    lignes = [x for x in B.module_te(R) if not (isinstance(x, Sub) and x.nom in deja)]
    lignes += [B.reprise_vrdg(R.VRd_gS), *B.reduction(V, "Vpl,N,Rd", R.VRd_gS, R.rho_N, saisie=R.u.V_Ed),
               Sub("Mv,N,Rd", "Wel*fy/gM0/1e6*rho", dict(Wel=("Wel,N", R.W_N), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0),
                                                         rho=("ρ", R.rho_N)), c.Rd, "kNm"),
               Sub("MEd", "V*(tp + cn)/1000", dict(V=("VEd", V), tp=("tp", R.t_p), cn=("c", u.l_n)), c.Ed, "kNm")]
    ou = "Extrémité du grugeage, bras tp + c depuis la face d'appui"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section grugée", "MEd", "Mv,N,Rd"))


def _stN(R, c):
    ou = "Grugeage de longueur c = " + fmt(R.u.l_n) + " mm : stabilité locale de l'âme"
    return D.Developpement(c.key, ou, B.stabilite_longueur(R, c, MT.nominale(R, "S")),
                           D.fin(c, "Longueur du grugeage", "c", "c,max"))


def _stD(R, c):
    ou = "Grugeage " + ("d'une semelle" if R.cas_g == 1 else "des deux semelles") + " : profondeur"
    return D.Developpement(c.key, ou, B.stabilite_profondeur(R, c), D.fin(c, "Profondeur du grugeage", "dc", "dc,max"))


def _tnS(R, c):
    u = R.u
    a = Sub("A", "tw*hp", dict(tw=("tw", R.tw_S), hp=("hp", R.h_p)), R.At_w, "mm²", 0)
    if R.tying:
        r = Sub("Nu,Rd", "A*fu/gMu/1000", dict(A=("A", R.At_w), fu=("fu", R.fu_S), gMu=("γMu", u.gamma_Mu)), c.Rd, "kN")
    else:
        r = Sub("Npl,Rd", "A*fy/gM0/1000", dict(A=("A", R.At_w), fy=("fy", R.fy_S), gM0=("γM0", u.gamma_M0)), c.Rd, "kN")
    ou = "Âme au droit de la platine, hauteur participante hp" + (" ; chaînage : fu/γMu" if R.tying else "")
    return D.Developpement(c.key, ou, [a, r], D.fin(c, "Âme", "NEd", r.nom))


# --- élément porteur --------------------------------------------------------------------------------------------------------
def _pdP(R, c, P):
    lignes = [Sub("VRd", "n*Fb", dict(n=("n", R.n_b), Fb=("Fb,P,Rd", P.fb(R))), c.Rd, "kN")]
    ou = _majuscule(P.piece(R)) + ", " + P.bord(R) + " ; Fb,P,Rd : groupe de boulons"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Pression diamétrale", "VEd", "VRd"))


def _vlP(R, c, P):
    u = R.u
    lignes = P.longueurs(R)
    tw, et, eb = ("tw,P", R.tw_P), ("et", R.et_P), ("eb", R.eb_P)
    if R.n_1 > 1:
        lignes.append(Sub("Av", "tw*(et + (n1 - 1)*p1 + eb)", dict(tw=tw, et=et, n1=("n1", R.n_1), p1=("p1", R.p_1), eb=eb),
                          R.Av_P, "mm²", 0))
    else:
        lignes.append(Sub("Av", "tw*(et + eb)", dict(tw=tw, et=et, eb=eb), R.Av_P, "mm²", 0))
    lignes += [Sub("VRd", "Av*fy/(sqrt(3)*gM0)/1000", dict(Av=("Av", R.Av_P), fy=("fy,P", R.fy_P), gM0=("γM0", u.gamma_M0)),
                   c.Rd, "kN"),
               Sub("VEd/2", "V/2", dict(V=("VEd", u.V_Ed)), c.Ed, "kN")]
    ou = _majuscule(P.piece(R)) + " chargée d'un seul côté : VEd/2 par plan"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section brute", "VEd/2", "VRd"))


def _vnP(R, c, P):
    u = R.u
    lignes = [Sub("Av,net", "Av - n1*d0*tw", dict(Av=("Av", R.Av_P), n1=("n1", R.n_1), d0=("d0", R.d_0), tw=("tw,P", R.tw_P)),
                  R.Avn_P, "mm²", 0),
              Sub("VRd,n", "Avn*fu/(sqrt(3)*gM2n)/1000", dict(Avn=("Av,net", R.Avn_P), fu=("fu,P", R.fu_P), gM2n=gamma_net(u)),
                  c.Rd, "kN")]
    ou = "Même plan, net des n1 = " + str(R.n_1) + " trous Ø" + fmt(R.d_0)
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Section nette", "VEd/2", "VRd,n"))


# --- soudure -----------------------------------------------------------------------------------------------------------------
def _w(R, c):
    u = R.u
    lw = ("ℓw", R.Lw)
    lignes = [Sub("ℓw", "2*(hp - 2*a)", dict(hp=("hp", R.h_p), a=("a", R.a_w)), R.Lw, "mm"),
              Sub("qz", "V*1000/lw", dict(V=("VEd", u.V_Ed), lw=lw), R.qz_w, "N/mm")]
    ed = "qz"
    if R.N_elu > 0:
        lignes += [Sub("qx", "N*1000/lw", dict(N=("NEd", R.N_elu), lw=lw), R.qx_w, "N/mm"),
                   Sub("Fw,Ed", "sqrt(qz**2 + qx**2)", dict(qz=("qz", R.qz_w), qx=("qx", R.qx_w)), c.Ed, "N/mm")]
        ed = "Fw,Ed"
    lignes.append(Sub("Fw,Rd", "fvw*a", dict(fvw=("fvw,d", R.fvw), a=("a", R.a_w)), c.Rd, "N/mm"))
    ou = "Deux cordons de gorge a, longueur efficace hp − 2a chacun"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", ed, "Fw,Rd"))


def _wT(R, c):
    u = R.u
    fvwu = R.get("fvw_u", R.fuw / (math.sqrt(3) * R.bww * u.gamma_Mu))
    lignes = [Sub("qx", "N*1000/lw", dict(N=("NEd", R.N_ty), lw=("ℓw", R.Lw)), c.Ed, "N/mm"),
              Sub("fvw,u", "fu/(sqrt(3)*bw*gMu)", dict(fu=("fu", R.fuw), bw=("βw", R.bww), gMu=("γMu", u.gamma_Mu)), fvwu,
                  "N/mm²", 1),
              Sub("Fw,Rd,u", "fvwu*a", dict(fvwu=("fvw,u", fvwu), a=("a", R.a_w)), c.Rd, "N/mm")]
    ou = "Chaînage : NEd seul sur les deux cordons, γMu"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", "qx", "Fw,Rd,u"))


def _wa(R, c):
    lignes = [Texte("Gorge d'au moins 3 mm (EN 1993-1-8 §4.5.2(2))")]
    return D.Developpement(c.key, "Cordons de la platine sur l'âme portée", lignes, D.fin(c, "Gorge", "a,min", "a"))


# --- l'élément porteur de la variante poutre–poutre : l'âme de la poutre principale ----------------------------------------
def _bearing_poutre(R):
    """La pression diamétrale d'un boulon sur l'âme de la poutre principale : aucun bord libre, tous les boulons
    « intérieurs » (k1 du seul entraxe p3 ; αb de l'entraxe p1, ou de fub/fu seul pour une rangée)."""
    return [Sub("k1,P", "min(1.4*p3/d0 - 1.7, 2.5)", dict(p3=("p3", R.p_3), d0=("d0", R.d_0)), R.k1_P, ""),
            alpha_b(R, "αb,P", None, ("fu,P", R.fu_P), R.abi_P),
            fb_sub(R, "Fb,P,Rd", ("k1,P", R.k1_P), ("αb,P", R.abi_P), ("fu,P", R.fu_P), ("tw,P", R.tw_P), R.Fbi_P)]


def _longueurs_poutre(R):
    """Les longueurs cisaillées de l'âme porteuse (SCI P358 Check 10, ``sci.longueurs_ame_porteuse``) : et = min(e1,t ;
    5d) au-dessus de la première rangée (e1,t : jusqu'au dessus de la poutre porteuse), eb = min(e1,b ; p3/2 ; 5d) sous
    la dernière."""
    u = R.u
    v = dict(zp=("zp", u.z_C), e1=("e1", R.e_1))
    e1t = (Sub("e1,t", "dz + zp + e1", dict(v, dz=("Δz", u.d_top)), R.e1t_P, "mm") if u.d_top
           else Sub("e1,t", "zp + e1", v, R.e1t_P, "mm"))
    vb = dict(hP=("hP", R.h_P), e1t=("e1,t", R.e1t_P))
    e1b = (Sub("e1,b", "hP - e1t - (n1 - 1)*p1", dict(vb, n1=("n1", R.n_1), p1=("p1", R.p_1)), R.e1b_P, "mm") if R.n_1 > 1
           else Sub("e1,b", "hP - e1t", vb, R.e1b_P, "mm"))
    d = ("d", R.d_b)
    return [e1t, Sub("et", "min(e1t, 5*d)" if R.e1t_P >= 0 else "min(max(e1t, 0), 5*d)", dict(e1t=("e1,t", R.e1t_P), d=d),
                     R.et_P, "mm"),
            e1b, Sub("eb", "min(e1b, p3/2, 5*d)" if R.e1b_P >= 0 else "min(max(e1b, 0), p3/2, 5*d)",
                     dict(e1b=("e1,b", R.e1b_P), p3=("p3", R.p_3), d=d), R.eb_P, "mm")]


POUTRE = Porteur(nom=lambda R: "l'âme porteuse", piece=lambda R: "âme de la poutre porteuse",
                 bord=lambda R: "sans bord libre", bearing=_bearing_poutre, fb=lambda R: R.Fbi_P, t=lambda R: ("tw,P", R.tw_P), longueurs=_longueurs_poutre)


def developpements(P, g_pp):
    """Les développements de la famille pour l'élément porteur ``P`` ; ``g_pp(R)`` : le γ du poinçonnement hors
    chaînage, (symbole, valeur) — en chaînage, γMu."""
    def pp(R, c):
        return _pp(R, c, P, ("γMu", R.u.gamma_Mu) if R.tying else g_pp(R))
    return dict(bg=lambda R, c: _bg(R, c, P), gl=_gl, bvt=_bvt, pcg=_pcg, pcn=_pcn, pcb=_pcb, pip=_pip,
                ptT=lambda R, c: _ptT(R, c, P), pp=pp,
                vwS=_vwS, vgS=_vgS, mN=_mN, stN=_stN, stD=_stD, tnS=_tnS, pdP=lambda R, c: _pdP(R, c, P),
                vlP=lambda R, c: _vlP(R, c, P), vnP=lambda R, c: _vnP(R, c, P), w=_w, wT=_wT, wa=_wa)


DEVELOPPEMENTS = developpements(POUTRE, lambda R: ("γM2", R.u.gamma_M2))


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return DEVELOPPEMENTS[c.key](R, c)


def geometrie(R, P=POUTRE):
    """Les distances que le tableau des pinces et les vérifications lisent (``moteur`` : « géométrie »), calculées avant eux."""
    t1, v1 = B.pas("-", 1, R.n_1, R.p_1)
    e1, p3 = ("e1", R.e_1), ("p3", R.p_3)
    out = [Sub("n", "2*n1", dict(n1=("n1", R.n_1)), R.n_b, ""),
           Sub("e1'", "hp - e1" + t1, dict(v1, hp=("hp", R.h_p), e1=e1), R.e1bot, "mm"),
           Sub("e1,min", "min(e1, e1b)", dict(e1=e1, e1b=("e1'", R.e1bot)), R.e1_min, "mm"),
           Sub("e2", "(bp - p3)/2", dict(bp=("bp", R.b_p), p3=p3), R.e_2, "mm")]
    if P.pince(R):
        out.append(Sub("e", "(bP - p3)/2", dict(bP=("bP", R.b_P), p3=p3), R.e_P, "mm"))
    return out


def informations(R):
    """« Articulation – détail éprouvé » : les bornes que la conclusion compare à tp et à a (``moteur`` : tp_max, a_plein, a_detail)."""
    pleine = B.gorge_pleine(R, ("tw", R.tw_S), R.fy_wS)
    return [("articulation", "Articulation – détail éprouvé", "EC3 §6.4.2(2), SCI P358", "", [
        Sub("tp,max", "0.36*d*sqrt(fub/fy)", dict(d=("d", R.d_b), fub=("fub", R.f_ub), fy=("fy", R.fy_L)), R.tp_max, "mm"), pleine,
        Sub("a (détail éprouvé)", str(SCI.K_CORDON_PLATINE) + "*a", dict(a=(pleine.nom, pleine.res)), R.a_detail, "mm")])]


def limites(R, portee="Poutre portée", porteur="Poutre porteuse"):
    """« Limites » : la platine, la poutre portée, l'élément porteur (fy/γM0, fy/(√3·γM0), fu/γM2), les boulons
    (αv·fub/γM2 et, sous une traction ELU, 0,9·fub/γM2), les cordons (fvw,d)."""
    u = R.u
    return (B.limites_acier(B.designation("Platine", "", u.nuance_pl, R.fy_L, R.fu_L) + ", tp = " + fmt(R.t_p) + " mm",
                            R.fy_L, R.fu_L, u)
            + B.limites_acier(B.designation(portee, u.profil_S, u.nuance_S, R.fy_S, R.fu_S), R.fy_S, R.fu_S, u)
            + B.limites_acier(B.designation(porteur, u.profil_P, u.nuance_P, R.fy_P, R.fu_P), R.fy_P, R.fu_P, u)
            + B.limite_boulons(R, "Boulons " + str(R.boulon) + " " + str(u.classe_boulon), traction=R.N_elu > 0)
            + [B.limite_cordons("Cordons platine / âme portée (βw = " + F(R.bww, 2) + ")", R.fuw, R.bww, u.gamma_M2, R.fvw)])
