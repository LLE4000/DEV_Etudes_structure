# -*- coding: utf-8 -*-
"""Le développement de chaque vérification de la PLATINE D'ABOUT SUR POTEAU pour la note A3 (contrat :
``acier/note_a3/developpement.py``) : la brique de la famille (``poutre_poutre/platine_about/developpement.py``) pour
les vérifications communes, avec le POTEAU pour élément porteur (``POTEAU`` : la pression diamétrale sur l'aile ou
l'âme, sans pince verticale — le poteau continue —, l'épaisseur que le poinçonnement lit, les longueurs cisaillées de
l'âme en cas d'appui sur l'âme), et ici les siennes : l'aile du poteau en flexion (tronçon en T, toutes les rangées
intérieures), l'âme du poteau en traction transversale, l'âme du poteau fléchie hors de son plan sous le chaînage.

Les grandeurs sont celles du moteur (``moteur.py`` : ``R.Fb_P``, ``R.FT_Rd_P``, ``R.Ft_wc``, ``R.FRd_ame``…).
COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) : Mpl,2 de
l'aile du poteau (``mecanique.troncon_T``) — tenu par FT,2 ; η1, β1, γ1 et Mpl de l'âme du poteau sous le chaînage
(``sci.ame_poteau_platine`` ; sa largeur droite d2 s'écrit ℓ, comme sur le dessin) — tenus par FRd,u."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Sub, Texte, valeur
from acier.assemblages import developpement_briques as B
from acier.assemblages.poutre_poutre.platine_about import developpement as FAMILLE


def _t(R):
    """L'épaisseur du poteau sous les boulons : l'aile (cas a) ou l'âme (cas b)."""
    return ("tf,P", R.t_appui) if R.aile else ("tw,P", R.t_appui)


def _nom(R):
    return "l'aile du poteau" if R.aile else "l'âme du poteau"


def _piece(R):
    return "aile du poteau" if R.aile else "âme du poteau"


def _bearing_poteau(R):
    """La pression diamétrale d'un boulon sur le poteau (``mecanique.bearing``) : aucune pince d'extrémité verticale,
    αb de l'entraxe p1 pour toutes les rangées ; k1 du gauge p3 et, sur l'aile, de la pince au bout d'aile e (sa
    valeur est au chapitre des pinces, Tableau 3.3, et sur le dessin)."""
    k1 = ["1.4*p3/d0 - 1.7", "2.5"]
    v = dict(p3=("p3", R.p_3), d0=("d0", R.d_0))
    if R.aile:
        k1 = ["2.8*e/d0 - 1.7"] + k1
        v["e"] = ("e", R.e_P)
    fu = ("fu,P", R.fu_P)
    return [Sub("k1,P", "min(" + ", ".join(k1) + ")", v, R.k1_P, ""),
                     FAMILLE.alpha_b(R, "αb,P", None, fu, R.ab_P),
                     FAMILLE.fb_sub(R, "Fb,P,Rd", ("k1,P", R.k1_P), ("αb,P", R.ab_P), fu, _t(R), R.Fb_P)]


def _longueurs_poteau(R):
    """Les longueurs cisaillées de l'âme du poteau (SCI P358 Check 10, ``sci.longueurs_ame_porteuse`` avec ``poteau``) :
    et = 5d (le poteau continue au-dessus de l'attache), eb = min(p3/2 ; 5d)."""
    d = ("d", R.d_b)
    return [Sub("et", "5*d", dict(d=d), R.et_P, "mm"),
            Sub("eb", "min(p3/2, 5*d)", dict(p3=("p3", R.p_3), d=d), R.eb_P, "mm")]


POTEAU = FAMILLE.Porteur(nom=_nom, piece=_piece, bord=lambda R: "sans pince verticale (le poteau continue)",
                         bearing=_bearing_poteau, fb=lambda R: R.Fb_P, t=_t,
                         longueurs=_longueurs_poteau, pince=lambda R: ("e", R.e_P) if R.aile else None)


def _f_g(R):
    u = R.u
    if R.tying:
        return ("fu,P", R.fu_P), ("γMu", u.gamma_Mu)
    return ("fy,P", R.fy_P), ("γM0", u.gamma_M0)


def _tfP(R, c):
    m, n, e = R.m_fP, R.n_fP, R.e_fP
    f, g = _f_g(R)
    # e (la pince au bout d'aile) est au chapitre des pinces ; ew et ΣFt,Rd sont écrits par le tronçon de la platine
    lignes = [FAMILLE.bras("m", "(p3 - tw)/2 - 0.8*r", dict(p3=("p3", R.p_3), tw=("tw,P", R.tw_P), r=("rP", R.r_P)), m),
              FAMILLE.bras("n", "min(e, e2, 1.25*m)", dict(e=("e", e), e2=("e2", R.e_2), m=("m", m)), n)]
    if m <= FAMILLE.BORNE:
        lignes += [FAMILLE.bras_nul(m), valeur("Σleff,1", R.leff_fP, "mm"), valeur("Σleff,2", R.leff2_fP, "mm")]
    else:
        vl = dict(n1=("n1", R.n_1), m=("m", m), e=("e", e), p1=("p1", R.p_1))
        if R.n_1 < 2:
            lignes += [Sub("Σleff,1", "min(n1*2*pi*m, n1*(4*m + 1.25*e))", vl, R.leff_fP, "mm"),
                       Sub("Σleff,2", "n1*(4*m + 1.25*e)", vl, R.leff2_fP, "mm")]
        else:
            lignes += [Sub("Σleff,1", "min(n1*2*pi*m, n1*(4*m + 1.25*e), n1*2*p1, n1*p1)", vl, R.leff_fP, "mm"),
                       Sub("Σleff,2", "min(n1*(4*m + 1.25*e), n1*p1)", vl, R.leff2_fP, "mm")]
    lignes += FAMILLE.modes_T(R, c, ("tf,P", R.tf_P), f, g, R.leff_fP, R.leff2_fP, R.Mpl1_fP, m, n, R.ew_fP,
                              (R.FT1_P, R.FT2_P, R.FT3_P), ("ΣFt,Rd", R.SFt))
    ou = ("Aile non raidie fléchie par les boulons tendus ; toutes les rangées intérieures (Tableau 6.4)"
          + (" ; chaînage : fu/γMu" if R.tying else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Aile du poteau", "NEd", "FT,Rd"))


def _twtP(R, c):
    f, g = _f_g(R)
    lignes = [B.reprise("beff,t,wc = Σleff,1", R.beff_P, "mm", "tfP"),
              Sub("Ft,wc,Rd", "w*beff*tw*f/g/1000", dict(w=("ω", R.omega_P), beff=("beff,t,wc", R.beff_P),
                                                         tw=("tw,P", R.tw_P), f=f, g=g), c.Rd, "kN")]
    ou = "Âme du poteau sous les boulons tendus ; ω = 1, sans moment d'étage (interprétation de la méthode)"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme du poteau", "NEd", "Ft,wc,Rd"))


def _ahP(R, c):
    u = R.u
    d2 = R.libre_droit
    lignes = [Sub("ℓ", "hP - 2*tf - 2*r", dict(hP=("hP", R.h_P), tf=("tf,P", R.tf_P), r=("rP", R.r_P)), d2, "mm")]
    if d2 <= 0 or R.p_3 >= d2 or R.d_0 >= d2:
        lignes.append(Texte("p3 ≥ ℓ : la platine couvre la partie droite de l'âme, résistance nulle"))
    else:
        eta1 = ((R.n_1 - 1) * R.p_1 - R.n_1 * R.d_0 / 2.0) / d2
        b1, g1 = R.p_3 / d2, R.d_0 / d2
        mpl = R.fu_P * R.tw_P * R.tw_P / (4 * u.gamma_Mu)
        brut = eta1 + 1.5 * math.sqrt(1 - b1) * math.sqrt(1 - g1)          # le signe de FRd,u (``sci``)
        dd = dict(d2=("ℓ", d2))
        lignes += [Sub("η1", "((n1 - 1)*p1 - n1*d0/2)/d2", dict(dd, n1=("n1", R.n_1), p1=("p1", R.p_1), d0=("d0", R.d_0)),
                       eta1, ""),
                   Sub("β1", "p3/d2", dict(dd, p3=("p3", R.p_3)), b1, ""),
                   Sub("γ1", "d0/d2", dict(dd, d0=("d0", R.d_0)), g1, ""),
                   Sub("Mpl", "fu*tw**2/(4*gMu)", dict(fu=("fu,P", R.fu_P), tw=("tw,P", R.tw_P), gMu=("γMu", u.gamma_Mu)), mpl,
                       "N·mm/mm")]
        if brut > 0:
            lignes.append(Sub("FRd,u", "8*Mpl/(1 - b1)*(eta1 + 1.5*sqrt(1 - b1)*sqrt(1 - g1))/1000",
                              dict(Mpl=("Mpl", mpl), b1=("β1", b1), eta1=("η1", eta1), g1=("γ1", g1)), c.Rd, "kN"))
        else:       # le moteur borne à 0 (``max(0, …)``) : la parenthèse est négative, il n'y a rien à remplacer
            lignes.append(Texte("η1 + 1,5·√(1 − β1)·√(1 − γ1) ≤ 0 : FRd,u = 8·Mpl/(1 − β1)·(η1 + 1,5·√(1 − β1)·√(1 − γ1)) "
                                "est bornée à 0"))
    ou = "Chaînage : âme du poteau fléchie hors de son plan sous la platine"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Âme du poteau", "NEd", "FRd,u"))


# le poinçonnement hors chaînage : γM2 (EN 1993-1-8 Tableau 3.4, celui des boulons)
DEVELOPPEMENTS = dict(FAMILLE.developpements(POTEAU, lambda R: ("γM2", R.u.gamma_M2)), tfP=_tfP, twtP=_twtP, ahP=_ahP)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return DEVELOPPEMENTS[c.key](R, c)


def geometrie(R):
    """Les distances de la famille, et la pince e au bout de l'aile du poteau."""
    return FAMILLE.geometrie(R, POTEAU)


def informations(R):
    """L'articulation de la famille, puis le moment apporté au poteau."""
    return FAMILLE.informations(R) + B.moment_au_poteau(R, ("tp", R.t_p))


def limites(R):
    """« Limites » : celles de la famille (platine, poutre portée, poteau, boulons, cordons)."""
    return FAMILLE.limites(R, portee="Poutre portée", porteur="Poteau")

