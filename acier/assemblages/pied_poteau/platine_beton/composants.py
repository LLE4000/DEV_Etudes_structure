# -*- coding: utf-8 -*-
"""Composants du pied de poteau — un composant, une fonction, ses références.

- béton comprimé et bande ``c`` : EN 1993-1-8 §6.2.5 (équations (6.4) à (6.6)),
  EN 1992-1-1 §6.7 (équation (6.63)) ;
- tronçon en T de la platine tendue : EN 1993-1-8 §6.2.4, Tableau 6.2 (modes
  1-2-3, Lb*), longueurs efficaces dérivées des motifs des Tableaux 6.4 et
  6.6 PAR TIGE (convention « demi-longueur » des tableaux : la somme sur une
  rangée de deux tiges redonne exactement les valeurs de rangée du Tableau
  6.6) ; au-delà de l'about d'aile, longueur plafonnée (modèle d'ingénieur) ;
- tiges, acier : EN 1993-1-8 Tableau 3.4 et §6.2.2 (αb), EN 1992-4 §7.2.1.3
  et §7.2.2.3 ; tiges, béton : EN 1992-4 §7.2.1 (cône, arrachement) et §7.2.2
  (bord, pry-out), interaction §7.2.3 ; adhérence d'une crosse : EN 1993-1-8
  §6.2.6.12 sur EN 1992-1-1 §8.4.2 ;
- cordons : EN 1993-1-8 §4.5.3.2 (méthode directionnelle), groupe traité
  « en ligne » ;
- rigidité : EN 1993-1-8 §6.3.4 (k13, k15, k16), classification §5.2.2.5.

Unités : N, mm, MPa (N/mm²), N·mm. Les valeurs k2, k8, k9 des formules
EN 1992-4 sont celles des tiges coulées en place (tête ou plaque d'ancrage) ;
k1 (cône) est la valeur indicative des fixations post-installées, plus basse,
gardée par prudence (voir ``cone_beton``) ; une tige post-installée prend les
valeurs de son ETA.
"""
import math

from . import geometrie as GE

INF = float("inf")
E_ACIER = 210000.0


# --------------------------------------------------------- béton comprimé
def E_cm(fck):
    """Module sécant du béton, EN 1992-1-1 Tableau 3.1 : 22·((fck + 8)/10)^0,3 GPa."""
    return 22000.0 * ((fck + 8.0) / 10.0) ** 0.3


MORTIER_EPAIS = 50.0      # mm — au-delà, le mortier doit valoir le béton (EN 1993-1-8 §6.2.5(7))


def diffusion_independante(bp, lp, bc, lc, hc):
    """ANCIENNE aire de diffusion (avant le lot de clôture, R05) : chaque
    direction diffusée pour elle-même — (b2, l2). Elle n'est PAS semblable à
    l'aire chargée : sur un massif allongé elle surestime √(Ac1/Ac0). Gardée
    pour le test « ancien / nouveau » (tests/test_assemblages_cloture.py) et
    comme borne de chaque direction dans ``beton_comprime``."""
    cx, cy = (bc - bp) / 2.0, (lc - lp) / 2.0
    b2 = min(3 * bp, bp + 2 * max(0.0, cx), bp + max(0.0, hc))
    l2 = min(3 * lp, lp + 2 * max(0.0, cy), lp + max(0.0, hc))
    return b2, l2


def mortier_conforme(t_g, f_g, bp, lp, fck):
    """Les conditions de βj = 2/3 (EN 1993-1-8 §6.2.5(7)) : épaisseur du
    mortier ≤ 0,2 fois la plus petite largeur de la platine ET résistance ≥
    0,2·fck ; ET, pour un mortier de PLUS DE 50 mm, résistance au moins égale
    à celle du béton du massif."""
    return bool(t_g <= 0.2 * min(bp, lp) and f_g >= 0.2 * fck and (t_g <= MORTIER_EPAIS or f_g >= fck))


def beton_comprime(fck, a_cc, gamma_c, bp, lp, bc, lc, hc, t_g, f_g, beta_j=2.0 / 3.0):
    """Résistance de calcul à l'écrasement du joint fjd = βj·FRdu/(beff·leff),
    avec FRdu = Ac0·fcd·√(Ac1/Ac0) ≤ 3·fcd·Ac0 (EN 1992-1-1 §6.7). Ac0 est
    pris égal à la PLATINE (simplification conservative : √(Ac1/Ac0) ne
    dépasse pas celui d'un tronçon en T plus petit).

    Ac1 est l'aire de diffusion SEMBLABLE à l'aire chargée et de même centre
    (EN 1992-1-1 §6.7(3)) : un seul rapport d'homothétie k pour les deux
    directions, k = min(3 ; b2/bp ; l2/lp), où b2 et l2 sont les bornes de
    chaque direction (bords du massif, 3 fois le côté, hauteur du massif :
    b2 ≤ b1 + h). Alors Ac1 = k²·Ac0 et √(Ac1/Ac0) = k. Avant le lot de
    clôture (R05) les deux directions étaient diffusées séparément — voir
    ``diffusion_independante``."""
    fcd = a_cc * fck / gamma_c
    Ac0 = bp * lp
    b2_lim, l2_lim = diffusion_independante(bp, lp, bc, lc, hc)
    k = min(3.0, b2_lim / bp, l2_lim / lp) if (bp > 0 and lp > 0) else 1.0
    k = max(1.0, k)
    b2, l2 = k * bp, k * lp
    Ac1 = b2 * l2
    ratio = k
    fjd = beta_j * fcd * ratio
    return dict(fcd=fcd, Ac0=Ac0, Ac1=Ac1, b2=b2, l2=l2, b2_lim=b2_lim, l2_lim=l2_lim, k=k, ratio=ratio, fjd=fjd,
                beta_j=beta_j, mortier_ok=mortier_conforme(t_g, f_g, bp, lp, fck))


def c_bande(tp, fy_p, fjd, gamma_M0):
    """Largeur de bande c = tp·√(fy/(3·fjd·γM0)) — EN 1993-1-8 éq. (6.5)."""
    return tp * math.sqrt(fy_p / (3.0 * fjd * gamma_M0)) if fjd > 0 else 0.0


# ------------------------------------------------- tronçon en T (traction)
def tstub_rangee(tiges_rangee, m, e_x, tp, fy_p, gamma_M0, Lb, As, Ft_anc, cap=None, l_droite=None, levier_admis=True):
    """Résistance d'une rangée de tiges tendues contre une ligne d'appui.

    ``tiges_rangee`` : liste de dicts ``e_lat`` (pince latérale, le long de
    la ligne d'appui), ``s_min`` (entraxe minimal avec une voisine de la
    rangée, ∞ si seule) et ``s_deux`` (tige du MILIEU : la somme des entraxes
    de part et d'autre ; absent ou ∞ sinon) ; ``m`` : distance à l'appui,
    cordon déduit ; ``e_x``
    : pince perpendiculaire (au-delà de la tige) ; ``Lb`` : longueur
    d'allongement de la tige (Tableau 6.2 : 8d + mortier + platine + rondelle
    + ½ écrou) ; ``As`` : section résistante d'une tige ; ``Ft_anc`` :
    résistance en traction d'une tige (acier) ; ``cap`` : plafond de la
    longueur efficace PAR TIGE (convention demi-longueur), None sinon ;
    ``l_droite`` : longueur efficace de la charnière DROITE qui traverse
    toute la platine le long de l'appui — le motif « 0,5·bp » du Tableau 6.6
    (rangée extérieure à l'aile), borne de la somme non circulaire de la
    RANGÉE ; None : motif sans objet (tiges entre les ailes). Avant le lot
    de clôture ce motif manquait : la rangée d'une platine large, tiges loin
    de l'aile, était surestimée.

    Longueurs efficaces par tige (demi-longueur) :
      circulaire     : min(π·m ; π·m/2 + s/2 ; π·m/2 + e_lat)
      non circulaire : min(2·m + 0,625·e_x ; e_lat/2 + m + 0,3125·e_x ;
                           s/4 + m + 0,3125·e_x)
    — la somme sur deux tiges redonne le Tableau 6.6 (rangée extérieure à
    l'aile : 2πmx ; πmx + w ; πmx + 2e ; 4mx + 1,25ex ; e + 2mx + 0,625ex ;
    0,5w + 2mx + 0,625ex), et ``l_droite`` y ajoute 0,5·bp.
    Une tige du milieu n'a que la moitié de chaque entraxe (Tableau 6.4,
    rangée intérieure : 2p et p) : circulaire ≤ s_deux/2, non circulaire ≤
    s_deux/4 — la somme redonne le mécanisme de groupe, π·m + Σs et 2·m +
    0,625·e_x + Σs/2. Jusqu'au 24/12/2026 elle était comptée comme une tige
    de rive : jusqu'à 1,39 fois trop pour quatre tiges.
    Modes du Tableau 6.2 (méthode 1) ; sans effet de levier si Lb > Lb*, et
    toujours sans lui quand ``levier_admis`` est faux : la platine qui
    s'appuie au-delà de la tige lui ajoute la force de levier Q, et le béton
    d'ancrage n'est jugé que sous T (24/12/2026)."""
    m = max(m, 1.0)
    n_b = len(tiges_rangee)
    cp = nc = 0.0
    for t in tiges_rangee:
        e_lat, s, d = max(t["e_lat"], 0.0), t.get("s_min", INF), t.get("s_deux", INF)
        cpi = min(math.pi * m, 0.5 * math.pi * m + 0.5 * s, 0.5 * math.pi * m + e_lat, 0.5 * d)
        nci = min(2 * m + 0.625 * e_x, 0.5 * e_lat + m + 0.3125 * e_x, 0.25 * s + m + 0.3125 * e_x, 0.25 * d)
        if cap is not None:
            cpi, nci = min(cpi, cap), min(nci, cap)
        cp += cpi
        nc += nci
    nc_tiges = nc
    if l_droite is not None:
        nc = min(nc, l_droite)
    leff1, leff2 = min(cp, nc), nc
    Mpl1 = 0.25 * leff1 * tp ** 2 * fy_p / gamma_M0
    Mpl2 = 0.25 * leff2 * tp ** 2 * fy_p / gamma_M0
    Lb_star = 8.8 * m ** 3 * As / (leff1 * tp ** 3) if leff1 > 0 else INF
    n = min(e_x, 1.25 * m)
    levier = levier_admis and Lb <= Lb_star
    FT3 = n_b * Ft_anc
    if levier:
        FT1 = 4 * Mpl1 / m
        FT2 = (2 * Mpl2 + n * FT3) / (m + n)
    else:
        FT1 = 2 * Mpl1 / m
        FT2 = INF
    FT = min(FT1, FT2, FT3)
    mode = "1" if FT == FT1 else ("2" if FT == FT2 else "3")
    if not levier and mode == "1":
        mode = "1-2 (sans effet de levier)"
    return dict(n=n_b, m=m, e_x=e_x, n_lev=n, leff_cp=cp, leff_nc=nc, leff_nc_tiges=nc_tiges, l_droite=l_droite,
                droite=bool(l_droite is not None and l_droite < nc_tiges - 1e-9), leff1=leff1, leff2=leff2,
                Mpl1=Mpl1, Mpl2=Mpl2, Lb=Lb, Lb_star=Lb_star, levier=levier, levier_exclu=not levier_admis and Lb <= Lb_star,
                FT1=FT1, FT2=FT2, FT3=FT3, FT_Rd=FT, mode=mode, FT_tige=FT / n_b if n_b else 0.0)


# --------------------------------------------- section de la platine au nu
def section_au_nu(T, m, L, L_pl, tp, fy_p, gamma_M0):
    """La platine COUPÉE au nu d'une face : au-delà, elle n'est tenue que par
    sa section — M = ΣT·m ≤ Mpl = 0,25·b·tp²·fy/γM0 (calcul classique, sans
    effet de levier), b = min(platine ; L + 2·m) : la face de longueur ``L``
    et la diffusion à 45° sur le plus grand bras.

    ``T`` (N), ``m`` (mm, cordon déduit) : les tiges tendues au-delà de la
    face, une par une ; ``L_pl`` : la longueur de platine le long de la face.
    Retourne ``M``, ``V`` = ΣT, ``b``, ``m_max``, ``L``, ``Mpl`` et ``t`` =
    √(4·M·γM0/(b·fy)), l'épaisseur que demande ce moment."""
    m_max = max(m)
    b = min(L_pl, L + 2 * m_max)
    M = sum(Ti * mi for Ti, mi in zip(T, m))                              # N·mm
    return dict(M=M, V=sum(T), b=b, m_max=m_max, L=L, Mpl=0.25 * b * tp ** 2 * fy_p / gamma_M0,
                t=math.sqrt(4 * M * gamma_M0 / (b * fy_p)) if b * fy_p > 0 else INF)


# --------------------------------------------------------- tiges : acier
def tige_traction_EC3(f_ub, As, gamma_M2):
    """Ft,Rd = 0,9·fub·As/γM2 — EN 1993-1-8 Tableau 3.4."""
    return 0.9 * f_ub * As / gamma_M2


def tige_traction_EN1992_4(As, f_uk, f_yk):
    """NRk,s = As·fuk ; γMs,N = 1,2·fuk/fyk ≥ 1,4 — EN 1992-4 §7.2.1.3 et Tableau 4.1."""
    g = max(1.4, 1.2 * f_uk / f_yk) if f_yk > 0 else 1.5
    return As * f_uk / g, g


FYB_CISAILLEE = 640.0     # MPa — la limite d'une tige d'ancrage cisaillée (EN 1993-1-8 §3.3), et du domaine de αb


def raison_cisaillee(mot, classe, f_yb, V):
    """La raison « à vérifier » d'une tige (``mot`` : tige, boulon) cisaillée de ``V`` d'un acier hors de l'EN 1993-1-8 ; « »
    sinon. αb prolongée au-delà de 640 MPa reste prudente (10.9 : 48 kN pour 56 en 8.8) : hors clause, pas refusée."""
    if V <= 1e-9 or f_yb <= FYB_CISAILLEE + 1e-9:
        return ""
    return f"{mot} {classe} : fyb au-delà des 640 MPa admis au cisaillement, EN 1993-1-8 §3.3"


def tige_cisaillement_EC3(f_yb, f_ub, As, gamma_M2):
    """F2,vb,Rd = αb·fub·As/γM2, αb = 0,44 − 0,0003·fyb — EN 1993-1-8 §6.2.2(7), pour 235 ≤ fyb ≤ 640 MPa."""
    ab = 0.44 - 0.0003 * f_yb
    return ab * f_ub * As / gamma_M2, ab


def tige_cisaillement_EN1992_4(As, f_uk, f_yk, d, t_g, f_g, N_Ed_tige, N_Rd_s):
    """VRk,s = k6·As·fuk (k6 = 0,6 si fuk ≤ 500, 0,5 au-delà), γMs,V = fuk/fyk ≥ 1,25 si fuk ≤ 800 MPa et
    fyk/fuk ≤ 0,8, 1,5 sinon (EN 1992-4 Tableau 4.1 ; la seconde branche, ajoutée au lot de clôture, est citée de
    mémoire — à confirmer sur le texte ; elle ne peut que rendre le calcul plus prudent) —
    EN 1992-4 §7.2.2.3. Si le mortier dépasse d/2 ou fait moins de 30 N/mm², le
    cisaillement agit avec un BRAS DE LEVIER l = d/2 + tg : VRk,s,M = αM·MRk,s/l,
    MRk,s = 1,2·Wel·fuk·(1 − NEd/NRd,s), αM = 2 (platine encastrant la tige)."""
    k6 = 0.6 if f_uk <= 500 else 0.5
    if f_yk > 0 and f_uk <= 800.0 and f_yk / f_uk <= 0.8 + 1e-12:
        g = max(1.25, f_uk / f_yk)
    else:                       # tiges 10.9, aciers à fyk/fuk > 0,8 (avant le lot : 1,25 — VRd,s + 20 % en 10.9)
        g = 1.5
    VRd = k6 * As * f_uk / g
    levier = (t_g > 0.5 * d) or (f_g < 30.0)
    VRd_M = INF
    if levier:
        d_s = math.sqrt(4 * As / math.pi)
        Wel = math.pi * d_s ** 3 / 32.0
        MRk = 1.2 * Wel * f_uk * max(0.0, 1.0 - (N_Ed_tige / N_Rd_s if N_Rd_s > 0 else 0.0))
        l = 0.5 * d + t_g
        VRd_M = 2.0 * MRk / l / g
    return min(VRd, VRd_M), VRd, VRd_M, levier, g


# --------------------------------------------------------- tiges : béton
def _aire_projetee(x_t, y_t, bc, lc, ccr):
    """Aire projetée d'un groupe (tiges aux coordonnées données, massif
    centré bc × lc) pour une distance au bord critique ``ccr`` : l'aire de la
    RÉUNION des carrés de côté 2·ccr = scr centrés sur les tiges et coupés
    aux bords du massif (EN 1992-4 §7.2.1.4) — ``(Ac, cmin)``. Jusqu'au
    24/12/2026 c'était le rectangle qui ENTOURE les tiges : juste pour une
    grille, trop grand pour trois tiges tendues sur quatre."""
    massif = (-bc / 2, -lc / 2, bc / 2, lc / 2)
    carres = [GE.intersection((x - ccr, y - ccr, x + ccr, y + ccr), massif) for x, y in zip(x_t, y_t)]
    return GE.aire_rects(GE.union_rectangles(carres)), min(bc / 2 + min(x_t), bc / 2 - max(x_t), lc / 2 + min(y_t),
                                                           lc / 2 - max(y_t))


def groupes_ancrages(x_t, y_t, scr):
    """Les groupes d'ancrages (EN 1992-4 §7.2.1) : des tiges dont les carrés de côté ``scr`` se touchent, de proche en
    proche. À l'entraxe critique ou au-delà, chaque tige a son propre cône : la somme des résistances ne dit plus rien
    d'une tige plus tendue que les autres (24/12/2026 : ``hef`` = 125, tiges à 400 mm, une tige à 106,5 % de son cône
    passait à 94,7 %). Rend des listes d'indices croissants."""
    reste, out = list(range(len(x_t))), []
    while reste:
        g, file = [], [reste.pop(0)]
        while file:
            i = file.pop()
            g.append(i)
            voisines = [j for j in reste if abs(x_t[j] - x_t[i]) < scr - 1e-9 and abs(y_t[j] - y_t[i]) < scr - 1e-9]
            reste = [j for j in reste if j not in voisines]
            file += voisines
        out.append(sorted(g))
    return out


def excentrement(T, x_t, y_t):
    """eN,x, eN,y : la résultante de traction d'un groupe d'ancrages par rapport à son centre (EN 1992-4 §7.2.1.4)."""
    if not T:
        return 0.0, 0.0
    Tt, n = sum(T), len(T)
    return (sum(t * x for t, x in zip(T, x_t)) / Tt - sum(x_t) / n, sum(t * y for t, y in zip(T, y_t)) / Tt - sum(y_t) / n)


def cone_beton(hef, fck, fiss, x_t, y_t, bc, lc, e_x, e_y, gamma_Mc, k1=None):
    """Cône de béton du groupe TENDU — EN 1992-4 §7.2.1.4 :
    NRk,c = N⁰Rk,c·(Ac,N/A⁰c,N)·ψs,N·ψre,N·ψec,N·ψM,N, N⁰Rk,c = k1·√fck·hef^1,5.
    k1 = 7,7 (béton fissuré) / 11,0 (non fissuré) : ce sont les valeurs
    indicatives des fixations POST-INSTALLÉES, gardées ici par prudence pour
    toutes les tiges — une tige à tête coulée en place admet des valeurs
    indicatives plus hautes (8,9 / 12,7), à reprendre du texte de la norme
    avant de les retenir (docs/assemblages/ECARTS_ET_CORRECTIONS.md §8) ;
    ``k1`` imposé = valeur de l'ETA d'une tige post-installée. scr,N = 3·hef,
    ccr,N = 1,5·hef. ``x_t``, ``y_t`` : coordonnées des tiges tendues (massif
    centré bc × lc) ; ``e_x``, ``e_y`` : excentrement de la résultante de
    traction par rapport au centre du groupe tendu. ψM,N = 1 (conservatif)."""
    if not x_t:
        return dict(NRk=0.0, NRd=0.0, actif=False)
    k1 = k1 if k1 else (7.7 if fiss else 11.0)
    N0 = k1 * math.sqrt(fck) * hef ** 1.5
    scr, ccr = 3.0 * hef, 1.5 * hef
    Ac0 = scr ** 2
    Ac, cmin = _aire_projetee(x_t, y_t, bc, lc, ccr)
    psi_s = min(1.0, 0.7 + 0.3 * cmin / ccr)
    psi_re = min(1.0, 0.5 + hef / 200.0)
    psi_ec = 1.0 / (1.0 + 2.0 * abs(e_x) / scr) / (1.0 + 2.0 * abs(e_y) / scr)
    psi_M = 1.0
    NRk = N0 * Ac / Ac0 * psi_s * psi_re * psi_ec * psi_M
    return dict(NRk=NRk, NRd=NRk / gamma_Mc, actif=True, N0=N0, Ac=Ac, Ac0=Ac0, psi_s=psi_s, psi_re=psi_re,
                psi_ec=psi_ec, psi_M=psi_M, cmin=cmin, scr=scr, ccr=ccr, k1=k1)


def arrachement_tete(d, d_h, fck, fiss, gamma_Mc):
    """NRk,p = k2·Ah·fck (k2 = 7,5 fissuré, 10,5 non fissuré), Ah = π(dh² − d²)/4 —
    EN 1992-4 §7.2.1.5 (tiges à tête)."""
    k2 = 7.5 if fiss else 10.5
    Ah = math.pi / 4.0 * max(0.0, d_h ** 2 - d ** 2)
    NRk = k2 * Ah * fck
    return dict(NRk=NRk, NRd=NRk / gamma_Mc, Ah=Ah, k2=k2)


def entraxes_np(d, hef, tau, tau_ucr=0.0, fiss=True):
    """Les entraxes critiques scr,Np à essayer d'une tige scellée, ``[(d'où il vient, mm)]`` (EN 1992-4 §7.2.1.6) :
    7,3·d·√τRk,ucr ≤ 3·hef ; τRk,ucr non donnée, en béton NON fissuré, la ``tau`` saisie est elle (« nonf ») ; en béton
    fissuré, ses deux bornes (``adherence_eta``)."""
    maxi = 3.0 * hef
    scr = lambda t: min(7.3 * d * math.sqrt(max(t, 0.0)), maxi)  # noqa: E731
    if tau_ucr > 0 or not fiss:
        return [("ucr", scr(tau_ucr)) if tau_ucr > 0 else ("nonf", scr(tau))]
    return [("3hef", maxi), ("tau", scr(tau))]


def adherence_eta(d, hef, tau, x_t, y_t, bc, lc, e_x, e_y, gamma_Mc, tau_ucr=0.0, fiss=True):
    """Tige post-installée SCELLÉE : rupture combinée par arrachement et
    cône de béton — EN 1992-4 §7.2.1.6. N⁰Rk,p = π·d·hef·τRk (τRk : valeur
    caractéristique de l'ETA pour l'état du béton), scr,Np = 7,3·d·√τRk,ucr ≤
    3·hef avec ``tau_ucr`` = l'adhérence en béton NON fissuré C20/25, même si le
    béton est fissuré ; ccr,Np = scr,Np/2, NRk,p =
    N⁰Rk,p·(Ap,N/A⁰p,N)·ψg,Np·ψs,Np·ψre,Np·ψec,Np. ψg,Np (effet de groupe, ≥ 1)
    est pris à 1, du côté de la sécurité.

    ``tau_ucr`` nulle, « non donnée », en béton non fissuré : ``tau`` est cette
    adhérence. En béton fissuré : scr,Np = 3·hef, sa borne la plus grande,
    qui réduit l'effet de groupe et l'effet des bords ; quand les tractions sont
    très inégales, ψec,Np remonte avec scr,Np et c'est la borne la plus petite,
    7,3·d·√τRk, qui est défavorable : on garde le plus petit des deux NRk,p (le
    minimum sur toute la plage). ``scr_par`` dit laquelle : « ucr », « nonf »,
    « 3hef » ou « tau ». Jusqu'au 24/12/2026 τRk (fissuré) servait à scr,Np : un entraxe
    critique jusqu'à 1,4 fois trop court, un groupe trop résistant.
    Retourne aussi la résistance d'UNE tige seule (ni bord ni groupe)."""
    N0 = math.pi * d * hef * tau
    seule = N0 / gamma_Mc
    bornes = entraxes_np(d, hef, tau, tau_ucr, fiss)
    if not x_t:
        return dict(NRk=0.0, NRd=0.0, actif=False, N0=N0, scr=bornes[0][1], ccr=bornes[0][1] / 2.0, seule=seule,
                    scr_par=bornes[0][0])
    pire = None
    for par, scr in bornes:
        if scr <= 0:
            continue
        ccr = scr / 2.0
        Ap, cmin = _aire_projetee(x_t, y_t, bc, lc, ccr)
        Ap0 = scr ** 2
        psi_s = min(1.0, 0.7 + 0.3 * cmin / ccr)
        psi_re = min(1.0, 0.5 + hef / 200.0)
        psi_ec = 1.0 / (1.0 + 2.0 * abs(e_x) / scr) / (1.0 + 2.0 * abs(e_y) / scr)
        NRk = N0 * Ap / Ap0 * psi_s * psi_re * psi_ec
        if pire is None or NRk < pire["NRk"] * (1.0 - 1e-9):
            pire = dict(NRk=NRk, NRd=NRk / gamma_Mc, actif=True, N0=N0, Ap=Ap, Ap0=Ap0, psi_s=psi_s, psi_re=psi_re,
                        psi_ec=psi_ec, psi_g=1.0, cmin=cmin, scr=scr, ccr=ccr, seule=seule, scr_par=par)
    return pire


def adherence_crosse(d, l_a, fck, gamma_c, eta1=0.7):
    """Tige à crosse : Ft,bond,Rd = π·d·la·fbd — EN 1993-1-8 §6.2.6.12 sur
    EN 1992-1-1 §8.4.2 : fbd = 2,25·η1·η2·fctd, fctd = fctk,0,05/γc,
    fctk,0,05 = 0,7·fctm, fctm = 0,30·fck^(2/3). η1 = 0,7 (conditions
    d'adhérence médiocres, tige verticale coulée en place), η2 = 1 (d ≤ 32).
    La crosse n'est pas comptée (sécurité)."""
    fctm = 0.30 * fck ** (2.0 / 3.0)
    fctd = 0.7 * fctm / gamma_c
    eta2 = 1.0 if d <= 32 else (132.0 - d) / 100.0
    fbd = 2.25 * eta1 * eta2 * fctd
    return dict(F=math.pi * d * l_a * fbd, fbd=fbd, fctd=fctd)


def bord_beton(d, hef, fck, fiss, c1, c2a, c2b, s_perp, h_c, gamma_Mc):
    """Rupture du bord du massif en cisaillement — EN 1992-4 §7.2.2.5, pour la
    RANGÉE de tiges la plus proche du bord chargé (trous normaux : seules ces
    tiges transmettent le cisaillement au béton) :
    V⁰Rk,c = k9·d^α·lf^β·√fck·c1^1,5, k9 = 1,7 fissuré / 2,4 non fissuré,
    α = 0,1·(lf/c1)^0,5, β = 0,1·(d/c1)^0,2, lf = min(hef ; 12d) (d ≤ 24),
    A⁰c,V = 4,5·c1², Ac,V = (min(1,5c1 ; c2a) + Σmin(s ; 3c1) + min(1,5c1 ; c2b))·min(1,5c1 ; h),
    ψs,V = 0,7 + 0,3·c2/(1,5c1) ≤ 1, ψh,V = (1,5c1/h)^0,5 ≥ 1, ψec = ψα = ψre = 1."""
    if c1 <= 0:
        return dict(VRk=0.0, VRd=0.0)
    k9 = 1.7 if fiss else 2.4
    lf = min(hef, 12.0 * d) if d <= 24 else min(hef, max(8.0 * d, 300.0))
    alpha = 0.1 * (lf / c1) ** 0.5
    beta = 0.1 * (d / c1) ** 0.2
    V0 = k9 * d ** alpha * lf ** beta * math.sqrt(fck) * c1 ** 1.5
    Ac0 = 4.5 * c1 ** 2
    larg = min(1.5 * c1, c2a) + sum(min(3.0 * c1, s) for s in s_perp) + min(1.5 * c1, c2b)
    Ac = larg * min(1.5 * c1, h_c)
    psi_s = min(1.0, 0.7 + 0.3 * min(c2a, c2b) / (1.5 * c1))
    psi_h = max(1.0, math.sqrt(1.5 * c1 / h_c)) if h_c > 0 else 1.0
    VRk = V0 * Ac / Ac0 * psi_s * psi_h
    return dict(VRk=VRk, VRd=VRk / gamma_Mc, V0=V0, Ac=Ac, Ac0=Ac0, psi_s=psi_s, psi_h=psi_h, lf=lf, c1=c1)


def pryout(NRk_groupe, hef, gamma_Mc):
    """VRk,cp = k8·NRk, k8 = 1,0 si hef < 60 mm, 2,0 sinon — EN 1992-4 §7.2.2.4.
    ``NRk_groupe`` : le groupe entier, sans excentrement — le cône NRk,c ; pour
    une tige scellée min(NRk,c ; NRk,p)."""
    k8 = 1.0 if hef < 60 else 2.0
    return dict(VRk=k8 * NRk_groupe, VRd=k8 * NRk_groupe / gamma_Mc, k8=k8)


# ---------------------------------------------------------------- cordons
def segments_cordons(forme, dims):
    """Les cordons poteau / platine, tous en cordon d'angle : profilé en I —
    faces extérieures et intérieures des ailes, deux faces de l'âme ; profil
    creux — périmètre extérieur. Segments ``(x1, y1, x2, y2)``."""
    h, b = dims["h"], dims["b"]
    if forme == "I":
        tw, tf = dims["tw"], dims["tf"]
        hi = h / 2 - tf
        return [(-b / 2, h / 2, b / 2, h / 2), (-b / 2, -h / 2, b / 2, -h / 2),
                (-b / 2, hi, -tw / 2, hi), (tw / 2, hi, b / 2, hi),
                (-b / 2, -hi, -tw / 2, -hi), (tw / 2, -hi, b / 2, -hi),
                (-tw / 2, -hi, -tw / 2, hi), (tw / 2, -hi, tw / 2, hi)]
    return [(-b / 2, h / 2, b / 2, h / 2), (-b / 2, -h / 2, b / 2, -h / 2),
            (b / 2, -h / 2, b / 2, h / 2), (-b / 2, -h / 2, -b / 2, h / 2)]


def cordons(forme, dims, a, fu, bw, gamma_M2, N, Mx, My, Vx, Vy, T, contact=False):
    """Groupe de cordons traité « en ligne » (gorge a) : aire, inerties des
    lignes, contraintes au point le plus sollicité de l'aile (coin) et de
    l'âme, méthode directionnelle EN 1993-1-8 §4.5.3.2 :
    σeq = √(σ⊥² + 3(τ⊥² + τ∥²)) ≤ fu/(βw·γM2), σ⊥ ≤ 0,9·fu/γM2, avec, pour
    une force normale au cordon dans le plan de la platine, σ⊥ = τ⊥ = σn/√2.

    ``contact`` False (défaut) : N en valeur absolue — les cordons
    transmettent aussi la compression. ``contact`` True (« appui direct » :
    about du poteau scié d'équerre et en contact avec la platine) : la
    compression passe par le contact, les cordons ne reprennent que la
    TRACTION — σn = max(0 ; |Mx|·y/Ix + |My|·x/Iy − N/A), N > 0 en
    compression. Le cisaillement et la torsion restent aux cordons dans les
    deux cas."""
    segs = segments_cordons(forme, dims)
    A = Ix = Iy = 0.0
    A_h = A_v = 0.0
    for (x1, y1, x2, y2) in segs:
        L = math.hypot(x2 - x1, y2 - y1)
        xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        vertical = abs(x2 - x1) < 1e-9
        A += a * L
        Ix += a * (L * yc ** 2 + (L ** 3 / 12.0 if vertical else 0.0))
        Iy += a * (L * xc ** 2 + (0.0 if vertical else L ** 3 / 12.0))
        if vertical:
            A_v += a * L
        else:
            A_h += a * L
    Ip = Ix + Iy
    h, b = dims["h"], dims["b"]
    xm, ym = b / 2, h / 2
    if forme == "I":
        tw, tf = dims["tw"], dims["tf"]
        pts = [("aile (coin)", xm, ym, False), ("âme (extrémité)", tw / 2, h / 2 - tf, True)]
    else:
        pts = [("paroi (coin)", xm, ym, False), ("paroi latérale (coin)", xm, ym, True)]
    pire = None
    for nom, x, y, vertical in pts:
        if contact:
            sig_n = max(0.0, abs(Mx) * abs(y) / Ix + abs(My) * abs(x) / Iy - N / A)
        else:
            sig_n = abs(N) / A + abs(Mx) * abs(y) / Ix + abs(My) * abs(x) / Iy
        if vertical:
            sig_n += abs(T) * abs(y) / Ip
            tau_p = abs(Vy) / A_v + abs(T) * abs(x) / Ip
        else:
            sig_n += abs(T) * abs(x) / Ip
            tau_p = abs(Vx) / A_h + abs(T) * abs(y) / Ip
        s_perp = sig_n / math.sqrt(2.0)
        s_eq = math.sqrt(2.0 * sig_n ** 2 + 3.0 * tau_p ** 2)
        cand = dict(point=nom, sig_n=sig_n, tau_par=tau_p, s_perp=s_perp, s_eq=s_eq)
        if pire is None or s_eq > pire["s_eq"]:
            pire = cand
    pire.update(A=A, Ix=Ix, Iy=Iy, Ip=Ip, L=A / a if a else 0.0, f_eq=fu / (bw * gamma_M2), f_perp=0.9 * fu / gamma_M2,
                contact=bool(contact))
    return pire


# --------------------------------------------------------------- rigidité
def raideur_tige(As, Lb, levier):
    """La raideur d'UNE tige en traction (N/mm). k16 du Tableau 6.11 d'EN
    1993-1-8 — 2,0·As/Lb, 1,6 avec effet de levier — vaut pour une RANGÉE DE
    DEUX tiges, As étant la section d'une seule (comme k10 pour deux
    boulons) : une tige en porte la moitié, E·As/Lb (la loi d'une barre), ou
    0,8·E·As/Lb avec effet de levier. Jusqu'au 24/12/2026 chaque tige
    recevait la raideur de deux."""
    return E_ACIER * (0.8 if levier else 1.0) * As / max(Lb, 1.0)


def rigidite(Ec, A_tstub, leff, m, tp, n_b, As, Lb, levier, z, Ic, Lc, contrev):
    """Rigidité initiale Sj,ini = E·z²/(1/k13 + 1/k15 + 1/k16) — EN 1993-1-8
    §6.3.4, Tableau 6.11 : k13 = Ec·√(beff·leff)/(1,275·E), k15 = 0,85·leff·tp³/m³
    (0,425 sans effet de levier), k16 = 1,6·As/Lb (2,0 sans effet de levier)
    pour une rangée de deux tiges, As la section d'UNE tige — ici n_b tiges,
    chacune ``raideur_tige``. Seuil « rigide » §5.2.2.5 :
    30·E·Ic/Lc (ossature non contreventée), 48·E·Ic/Lc (contreventée, cas
    enveloppe)."""
    E = E_ACIER
    k13 = Ec * math.sqrt(max(A_tstub, 0.0)) / (1.275 * E)
    k15 = (0.85 if levier else 0.425) * leff * tp ** 3 / max(m, 1.0) ** 3
    k16 = n_b * raideur_tige(As, Lb, levier) / E
    inv = sum(1.0 / k for k in (k13, k15, k16) if k > 0)
    Sj = E * z ** 2 / inv if inv > 0 else 0.0
    seuil = (48.0 if contrev else 30.0) * E * Ic / Lc if Lc > 0 else INF
    return dict(k13=k13, k15=k15, k16=k16, Sj=Sj, seuil=seuil, rigide=Sj >= seuil, z=z)


def inertie_wpl(forme, dims):
    """(Iy, Wpl,y) du profilé autour de l'axe fort (congés négligés)."""
    h, b = dims["h"], dims["b"]
    if forme == "I":
        tw, tf = dims["tw"], dims["tf"]
        I = (b * h ** 3 - (b - tw) * (h - 2 * tf) ** 3) / 12.0
        Wpl = b * tf * (h - tf) + tw * (h - 2 * tf) ** 2 / 4.0
    else:
        t = dims["t"]
        I = (b * h ** 3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12.0
        Wpl = b * t * (h - t) + 2 * t * (h - 2 * t) ** 2 / 4.0
    return I, Wpl
