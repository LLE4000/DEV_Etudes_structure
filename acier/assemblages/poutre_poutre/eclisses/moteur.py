# -*- coding: utf-8 -*-
"""Moteur de calcul — JOINT DE CONTINUITÉ poutre–poutre par éclisses boulonnées : couvre-joints sur les semelles,
deux éclisses sur l'âme. Deux poutres du MÊME profilé, dans le même axe ; le joint transmet N, V et M.

Domaine d'emploi : un joint de CHANTIER dans une poutre droite (les abouts ne se touchent pas : tout l'effort passe
par les plats). Le faîtage d'un portique à deux versants n'est PAS cet assemblage (platine d'about, jarret).

Modèle (``modele.py``) : celui de la note du bureau, variante PRUDENTE du SCI P398 — les semelles reprennent tout le
moment, l'âme reprend en plus sa part élastique. Vérifications : ``verifs.py``, combinaison par combinaison ; pour
chaque vérification la combinaison la plus chargée est gardée, et nommée.

``compute(u0)`` rend ``R`` : ``u`` (saisies), la géométrie retenue (``grp`` : les deux groupes de semelle, ``ame``),
``checks`` / ``ck`` / ``subs`` (vérifications et leurs substitutions), ``alerts``, ``dist`` (Tableau 3.3), ``cas`` (les
combinaisons : efforts des couvre-joints, groupe d'âme, taux), ``classe`` (résistance du joint, §5.2.3), ``gov``,
``eta_max``, ``verified``, ``statut``.

Unités : mm, mm², MPa, kN, kN·m.
"""
import math

from acier.bibliotheques import DB, PERSO, find
from acier.assemblages import frottement as FR
from acier.assemblages import materiau as MT
from acier.assemblages import sci as SCI
from acier.js import INF, AttrDict, N, dv, mn, js_round, js_str
from acier import ecriture as EC
from acier.formats import F, f0
from acier.resultats import Alerte, Pince
from acier.assemblages import ed_saisi as ES
from acier import resistances as RS
from . import modele as MO
from . import verifs as VE
from .entrees import defaults, NUM, EXT, INT, DEUX, SEMELLES, ENTIERS, combinaisons, efforts_manquants, noms_ecrits

T33 = "EN 1993-1-8 Tableau 3.3"
GAMMAS = ("gamma_M0", "gamma_M1", "gamma_M2", "gamma_M2n", "gamma_M3", "gamma_M3s")
PART_MINI = 0.25             # résistance minimale conseillée d'un joint : 25 % de celle de la poutre (SCI P398 étape 6)


def _entier(x, maxi):
    return int(min(max(1, js_round(N(x))), maxi))


def _groupe_semelle(u, R, X, sym, perso, materiau):
    """La géométrie retenue du groupe de la semelle ``X`` ; avec ``sym``, celle du haut vaut pour les deux."""
    K = "s" if sym else X
    g = AttrDict(X=X, K=K, dis=u["dis_" + K], te=u["tpe_" + K], be=u["bpe_" + K], ti=u["tpi_" + K], bi=u["bpi_" + K],
                 nf=4 if str(u["nf_" + K]) == "4" else 2, nr=_entier(u["nr_" + K], ENTIERS["nr_s"]),
                 e1=u["e1_" + K], e1b=u["e1b_" + K], p1=u["p1_" + K], w=u["w_" + K], p2=u["p2_" + K])
    g.cle = "f" if sym else X
    g.qui = "" if sym else dict(SEMELLES)[X]
    g.a_e, g.a_i = g.dis in (EXT, DEUX), g.dis in (INT, DEUX)
    g.plans = int(g.a_e) + int(g.a_i)
    g.part = 1.0 / g.plans                          # la part de l'effort des couvre-joints par jeu de plats (P357 : moitié)
    g.m = g.nf // 2
    g.ys = [g.w / 2] + ([g.w / 2 + g.p2] if g.m == 2 else [])
    g.nb = g.nf * g.nr                              # boulons d'un côté du joint
    g.xs = [u.g_j / 2 + g.e1b + k * g.p1 for k in range(g.nr)]
    g.x_fin, g.Lj = g.xs[-1], (g.nr - 1) * g.p1
    g.Lp = u.g_j + 2 * (g.e1b + g.Lj + g.e1)
    g.p_j = 2 * g.e1b + u.g_j                       # entraxe des deux rangées qui encadrent le joint
    g.e2f = R.b_P / 2 - g.ys[-1]
    g.e2e = g.be / 2 - g.ys[-1]
    g.ya, g.yb = R.b_P / 2 - g.bi, R.b_P / 2
    g.e2i_ext, g.e2i_int = g.yb - g.ys[-1], g.ys[0] - g.ya
    for c, t in (("e", g.te), ("i", g.ti)):
        if g["a_" + c]:
            m = MT.poser(R, c + X, u["nuance_" + K], t, perso, materiau, "nuance_" + K,
                         ("couvre-joint extérieur" if c == "e" else "demi-plats intérieurs")
                         + ("" if sym else " – semelle " + dict(SEMELLES)[X]))
            g["fy_" + c], g["fu_" + c], g["fyn_" + c] = m["fy"], m["fu"], m["nominale"]
    return g


def _groupe_ame(u, R, perso, materiau):
    w = AttrDict(tp=u.tp_w, hp=u.hp_w, nr=_entier(u.nr_w, ENTIERS["nr_w"]), nc=_entier(u.nc_w, ENTIERS["nc_w"]),
                 p1=u.p1_w, e2b=u.e2b_w, e2=u.e2_w)
    w.p2 = u.p2_w if w.nc > 1 else 0.0
    w.n = w.nr * w.nc
    w.e1 = (w.hp - (w.nr - 1) * w.p1) / 2
    w.ys = MO.positions(w.nr, w.p1)
    w.xs = [u.g_j / 2 + w.e2b + j * w.p2 for j in range(w.nc)]
    w.x1, w.x_fin = w.xs[0], w.xs[-1]
    w.e = u.g_j / 2 + w.e2b + (w.nc - 1) * w.p2 / 2
    w.Lp = u.g_j + 2 * (w.e2b + (w.nc - 1) * w.p2 + w.e2)
    m = MT.poser(R, "w", u.nuance_w, w.tp, perso, materiau, "nuance_w", "éclisses d'âme")
    w.fy, w.fu, w.fyn = m["fy"], m["fu"], m["nominale"]
    return w


# =========================================================================
#  compute
# =========================================================================
# (lot DH, étape 4, P8 — R10 ; décision du bureau du 19/12/2026) les vérifications dont l'Ed EST un effort SAISI : le
# moteur les NOMME (``acier/assemblages/ed_saisi.py``), l'écran et la note écrivent cet Ed tel que saisi
# (le joint par éclisses : l'effort tranchant |V| de la combinaison qui gouverne la vérification — âme, éclisses d'âme)
def _v_du_cas(R, c):
    return R.cas[R.cas_de[c.key]].V if c.key in R.cas_de else None


ED_SAISIS = {k: _v_du_cas for k in ("ecg", "ecn", "avn")}


def compute(u0=None, materiau=None):
    """Calcul complet pour les saisies ``u0`` (clés absentes → défauts). ``materiau`` : la fonction (nom, t) → acier
    qui remplace la table du site (le matériau d'un exemple publié) ; None : f_y et f_u selon l'épaisseur de chaque
    pièce (tableau 3.3 ANB)."""
    u = AttrDict(defaults())
    for k, v in (u0 or {}).items():
        u[k] = v
    for n in NUM:
        u[n] = N(u[n])
    u.combis = combinaisons(u.combis if u.combis is not None else [])
    sym = u.sym != "Non"
    R = AttrDict(u=u, checks=[], ck={}, subs={}, cas_de={}, sym=sym)
    # ---- la poutre
    if u.profil_P == PERSO:
        p = dict(h=N(u.hP_u), b=N(u.bP_u), tw=N(u.twP_u), tf=N(u.tfP_u), r=N(u.rP_u))
    else:
        p = find(DB["profils"], u.profil_P)
    for d_ in ("h", "b", "tw", "tf", "r"):
        R[d_ + "_P"] = p[d_]
    h, b, tw, tf, r = R.h_P, R.b_P, R.tw_P, R.tf_P, R.r_P
    sec = MO.section(h, b, tw, tf, r)
    R.A_P, R.I_P, R.Wpl_P, R.hw_P, R.Aw_P, R.Iw_P = sec["A"], sec["I"], sec["Wpl"], sec["hw"], sec["Aw"], sec["Iw"]
    R.kN_w, R.kM_w = sec["kN_w"], sec["kM_w"]
    perso = dict(fy=N(u.fy_u), fu=N(u.fu_u), bw=N(u.bw_u))
    mP = MT.poser(R, "P", u.nuance_P, MT.t_profil(tf, tw), perso, materiau, "nuance_P", "poutres")
    # ---- les boulons
    cl = find(DB["classes"], u.classe_boulon)
    bo = find(DB["boulons"], u.boulon_u)
    R.boulon, R.f_ub = u.boulon_u, cl["fub"]
    R.a_v = cl["av"] if u.filet == "Oui" else 0.6
    R.d_b, R.d_0, R.d_w, R.d_m = bo["d"], bo["d0"], bo["dw"], bo["dm"]
    R.As_b, R.A_cis = bo["As"], (bo["As"] if u.filet == "Oui" else bo["A"])
    d, d0 = R.d_b, R.d_0
    R.Fv_Rd = RS.Fv_Rd(R.a_v, R.f_ub, R.A_cis, u.gamma_M2)             # un plan de cisaillement
    R.Fp_C = RS.Fp_C(R.f_ub, R.As_b)
    # ---- la géométrie retenue
    R.grp = AttrDict((X, _groupe_semelle(u, R, X, sym, perso, materiau)) for X, _nom in SEMELLES)
    R.ame = w = _groupe_ame(u, R, perso, materiau)
    R.n_boulons = 2 * (R.grp.s.nb + R.grp.i.nb + w.n)
    # ---- le contexte commun des vérifications
    K = AttrDict(h=h, b=b, tw=tw, tf=tf, r=r, g=u.g_j, hw=sec["hw"], A=sec["A"], kN_w=sec["kN_w"], kM_w=sec["kM_w"],
                 d=d, d0=d0, fub=R.f_ub, a_v=R.a_v, A_cis=R.A_cis, As=R.As_b, Fv=R.Fv_Rd, Fp_C=R.Fp_C,
                 fy_P=R.fy_P, fu_P=R.fu_P, fyn_P=mP["nominale"], gM0=u.gamma_M0, gM1=u.gamma_M1, gM2=u.gamma_M2, gM2n=u.gamma_M2n,
                 g3=u.gamma_M3s if u.cat == "B" else u.gamma_M3, mx=u.opt_mx != "Non", els=u.els == "Oui",
                 k_els=u.k_els if u.k_els > 0 else 1.0)
    zs, zi = (MO.distance_plats(h, tf, g.te if g.a_e else None, g.ti if g.a_i else None, u.t_fo) for g in R.grp.values())
    z = MO.bras_plats(h, tf, zs, zi)
    # le bras des couvre-joints : ``court`` — plus court que h − tf ; ``inegal`` — haut et bas à des distances différentes
    R.bras = K.bras = AttrDict(z=z, s=zs, i=zi, court=z < h - tf, inegal=abs(zs - zi) > 1e-9)
    K.grp, K.tfo = R.grp, u.t_fo
    for g in R.grp.values():
        VE.resistances_semelle(R, K, g)
    VE.resistances_ame(R, K, w)
    _geometrie(R, K)
    # ---- les vérifications, combinaison par combinaison
    V = VE.Registre()
    ensembles = [R.grp.s] if sym else [R.grp.s, R.grp.i]
    for g in ensembles:
        VE.definir_semelle(V, g)
    VE.definir_ame(V)
    R.cas, noms = [], noms_ecrits(u.combis)                         # (rangées par leur RANG : un nom peut servir deux fois)
    for i, c in enumerate(u.combis):
        Nd, Vd, Md = c["N"], c["V"], c["M"]
        if None in (Nd, Vd, Md):                                    # (un effort manque : alerte « effort », bloquante)
            R.cas.append(AttrDict(dict.fromkeys(("N_w", "M_w", "Mg", "Fz", "Fx", "Fb", "F_s", "F_i")), nom=noms[i], N=Nd, V=Vd, M=Md, tab=[]))
            continue
        for g in ensembles:
            for X in (("s", "i") if sym else (g.X,)):
                VE.semelle(V, R, K, g, X, i, Nd, Vd, Md)
        G, N_w, M_w = VE.ame(V, R, K, w, i, Nd, Vd, Md)
        R.cas.append(AttrDict(nom=noms[i], N=Nd, V=Vd, M=Md, N_w=N_w, M_w=M_w, Mg=G["Mg"], Fz=G["Fz"], Fx=G["Fx"], Fb=G["F"],
                              F_s=MO.effort_plats("s", Nd, Md, sec["kN_w"], z, zs, zi),
                              F_i=MO.effort_plats("i", Nd, Md, sec["kN_w"], z, zs, zi),
                              tab=MO.efforts_boulons_ame(w.nr, w.nc, w.p1, w.p2, w.e, N_w, Vd, M_w)))
    V.conclure(R, noms)
    for i, c in enumerate(R.cas):
        c.eta, c.cle = V.par_cas.get(i, (INF, ""))                  # (non calculée : jamais « vérifiée »)
    # ---- résistance du joint en flexion simple et classement (EN 1993-1-8 §5.2.3)
    _classement(R, K)
    # ---- synthèse
    ES.nommer(R, ED_SAISIS)
    act = [c for c in R.checks if c.active]
    R.gov = max(act, key=lambda c: c.eta) if act else None
    R.eta_max = R.gov.eta if R.gov else 0
    R.cas_gouv = R.cas_de.get(R.gov.key, 0) if R.gov is not None else 0
    R.all_ok = all(c.ok for c in act)
    R.verified = bool(R.all_ok and R.geo_ok and R.dist_ok)
    R.reserve = False
    SCI.poser_statut(R, [])
    return R


# =========================================================================
#  géométrie : Tableau 3.3 et alertes
# =========================================================================
def _geometrie(R, K):
    """Pose ``R.dist`` (pinces et entraxes du Tableau 3.3), ``R.alerts``, ``R.dist_ok``, ``R.geo_ok``."""
    u, d0, d, w = R.u, K.d0, K.d, R.ame
    R.dist = []

    def drow(id_, lab, val, kmin, t, kind, act, fields, dims):
        if not act:
            return
        mn_ = kmin * d0
        if kind == "e":
            mx_ = 4 * t + 40 if u.expo == "Oui" else None
            rule = "e ≥ " + F(kmin, 1) + "·d0 ; e ≤ 4t + 40 mm si exposé"
        else:
            mx_ = mn(14 * t, 200)
            rule = "p ≥ " + F(kmin, 1) + "·d0 ; p ≤ min(14t ; 200 mm)"
        R.dist.append(Pince(id=id_, lab=lab, val=val, min=mn_, max=mx_, kmin=kmin, fields=list(fields), dims=list(dims),
                            rule=rule, ok=bool(val >= mn_ - 0.001 and (mx_ is None or val <= mx_))))

    AL = []
    m12 = 1.2 * d0
    prP = ["profil_P", "hP_u", "bP_u", "twP_u", "tfP_u", "rP_u"] if u.profil_P == PERSO else ["profil_P"]
    for g in ([R.grp.s] if R.sym else [R.grp.s, R.grp.i]):
        k, nom = g.K, ("Semelles" if R.sym else "Semelle " + g.qui)
        cle = lambda c: c + "_" + k                                  # noqa: E731
        tps = [t for c, t in (("e", g.te), ("i", g.ti)) if g["a_" + c]]
        t_min = min([K.tf] + tps)
        drow("e1_" + k, nom + " – e1 (bout du couvre-joint)", g.e1, 1.2, min(tps), "e", True, [cle("e1")], [cle("e1")])
        drow("e1b_" + k, nom + " – e1,b (about de la poutre)", g.e1b, 1.2, K.tf, "e", True, [cle("e1b")], [cle("e1b")])
        drow("p1_" + k, nom + " – p1 (entraxe des rangées)", g.p1, 2.2, t_min, "p", g.nr > 1, [cle("p1")], [cle("p1")])
        drow("pj_" + k, nom + " – entraxe au droit du joint 2·e1,b + g", g.p_j, 2.2, min(tps), "p", True, [cle("e1b"), "g_j"],
             [cle("e1b"), "g_j"])
        drow("e2f_" + k, nom + " – e2 (bord de la semelle)", g.e2f, 1.2, K.tf, "e", True,
             [cle("w")] + ([cle("p2")] if g.m == 2 else []) + prP, [cle("e2f")])
        drow("e2e_" + k, nom + " – e2 (bord du couvre-joint extérieur)", g.e2e, 1.2, g.te, "e", g.a_e,
             [cle("bpe"), cle("w")] + ([cle("p2")] if g.m == 2 else []), [cle("e2e")])
        drow("e2i_" + k, nom + " – e2 (bords d'un demi-plat intérieur, valeur mini)", mn(g.e2i_ext, g.e2i_int), 1.2, g.ti, "e",
             g.a_i, [cle("bpi"), cle("w")] + ([cle("p2")] if g.m == 2 else []), [cle("e2i")])
        drow("w_" + k, nom + " – w (files voisines de l'âme)", g.w, 2.4, t_min, "p", True, [cle("w")], [cle("w")])
        drow("p2_" + k, nom + " – p2 (files d'une demi-semelle)", g.p2, 2.4, t_min, "p", g.m == 2, [cle("p2")], [cle("p2")])
        libre = g.ys[0] - K.tw / 2 - K.r                             # de la file au pied du congé
        A_cj = (g.be * g.te if g.a_e else 0.0) + (2 * g.bi * g.ti if g.a_i else 0.0)
        AL += [
            dict(id="conge_" + k, c=libre < R.d_w / 2, b=1,
                 m="Configuration impossible : l'écrou ou la rondelle des files voisines de l'âme porte sur le congé de raccordement.",
                 f=[cle("w"), "boulon_u"] + prP, d=[cle("w")], e=["bolts_" + g.X],
                 w="De la file au pied du congé : w/2 − tw/2 − r = " + F(libre, 1) + " mm, pour une rondelle de rayon "
                   + F(R.d_w / 2, 1) + " mm. Il faut w ≥ tw + 2·r + dw = " + f0(math.ceil(K.tw + 2 * K.r + R.d_w)) + " mm."),
            dict(id="bi_" + k, c=g.a_i and g.ya < K.tw / 2 + K.r - 1e-9, b=1,
                 m="Configuration impossible : un demi-plat intérieur empiète sur le congé ou sur l'âme.",
                 f=[cle("bpi")] + prP, d=[cle("bpi")], e=["cji_" + g.X],
                 w="Largeur disponible sous la demi-semelle : (b − tw)/2 − r = " + F((K.b - K.tw) / 2 - K.r, 1)
                   + " mm ; largeur saisie : " + f0(g.bi) + " mm."),
            dict(id="be_" + k, c=g.a_e and g.be > K.b + 1e-9, b=0,
                 m="Couvre-joint extérieur plus large que la semelle : il déborde de chaque côté.",
                 f=[cle("bpe")], d=[cle("bpe")], e=["cje_" + g.X],
                 w="bp = " + f0(g.be) + " mm > b = " + f0(K.b) + " mm."),
            dict(id="rec_" + k, c=A_cj < g.Af - 1e-9, b=0,
                 m="Section des couvre-joints inférieure à celle de la semelle : la raideur du joint est plus faible que "
                   "celle de la poutre (le guide conseille des plats au moins semblables à la semelle).",
                 f=[cle("tpe"), cle("bpe"), cle("tpi"), cle("bpi")], d=[], e=["cje_" + g.X, "cji_" + g.X],
                 w="Couvre-joints : " + EC.milliers(F(A_cj, 0)) + " mm² ; semelle b·tf = " + EC.milliers(F(g.Af, 0))
                   + " mm² (SCI P398 §4.1)."),
        ]
    # ---- l'âme
    t_w = mn(K.tw, w.tp)
    hd = K.h - 2 * (K.tf + K.r)
    drow("e1_w", "Éclisses – e1 (bords haut et bas)", w.e1, 1.2, w.tp, "e", True, ["hp_w", "nr_w", "p1_w"], ["e1_w"])
    drow("p1_w", "Âme – p1 (entraxe vertical)", w.p1, 2.2, t_w, "p", w.nr > 1, ["p1_w"], ["p1_w"])
    drow("e2_w", "Éclisses – e2 (bout de l'éclisse)", w.e2, 1.2, w.tp, "e", True, ["e2_w"], ["e2_w"])
    drow("e2b_w", "Âme – e2,b (about de la poutre)", w.e2b, 1.2, K.tw, "e", True, ["e2b_w"], ["e2b_w"])
    drow("p2_w", "Âme – p2 (entraxe horizontal)", w.p2, 2.4, t_w, "p", w.nc > 1, ["p2_w"], ["p2_w"])
    drow("pj_w", "Âme – entraxe au droit du joint 2·e2,b + g", 2 * w.e2b + u.g_j, 2.2, w.tp, "p", True, ["e2b_w", "g_j"],
         ["e2b_w", "g_j"])
    heurte = [g for g in R.grp.values() if g.a_i and (K.h - w.hp) / 2 < K.tf + g.ti and g.ya < K.tw / 2 + w.tp]
    manquants = efforts_manquants(u.combis)
    AL += [
        dict(id="hp_w", c=w.hp > hd + 1e-9, b=1,
             m="Configuration impossible : les éclisses d'âme montent dans les congés de raccordement.",
             f=["hp_w"] + prP, d=["hp_w"], e=["ecl"],
             w="Hauteur droite de l'âme : h − 2·(tf + r) = " + F(hd, 1) + " mm ; hauteur saisie : " + f0(w.hp) + " mm."),
        dict(id="e1_w", c=w.e1 < m12, b=1,
             m="Configuration impossible : les rangées ne tiennent pas dans la hauteur des éclisses (pince e1 < 1,2·d0).",
             f=["hp_w", "nr_w", "p1_w"], d=["hp_w", "p1_w", "e1_w"], e=["ecl", "bolts_w"], cv=["e1_w"],
             w="e1 = (hp − (n − 1)·p1)/2 = (" + f0(w.hp) + " − " + js_str(w.nr - 1) + " × " + f0(w.p1) + ")/2 = " + F(w.e1, 1)
               + " mm, pour 1,2·d0 = " + F(m12, 1) + " mm. hp minimal avec ces rangées : "
               + f0(math.ceil((w.nr - 1) * w.p1 + 2 * m12)) + " mm."),
        dict(id="ecl_cj", c=bool(heurte), b=1,
             m="Configuration impossible : une éclisse d'âme heurte un demi-plat intérieur de semelle.",
             f=["hp_w", "tp_w"], d=["hp_w"], e=["ecl"], w="Réduire la hauteur des éclisses ou la largeur des demi-plats."),
        dict(id="un_boulon", c=w.n == 1, b=1,
             m="Configuration impossible : un seul boulon d'âme ne reprend pas le moment du groupe.",
             f=["nr_w", "nc_w"], d=[], e=["bolts_w"], w="rangées × colonnes = 1 : ajouter une rangée ou une colonne."),
        dict(id="combis", c=not u.combis, b=1, m="Aucune combinaison d'efforts : saisir au moins une ligne.",
             f=["combis"], d=[], e=[], w=""),
        dict(id="effort", c=bool(manquants), b=1, m="Un effort manque ou ne se lit pas : sa combinaison n'est pas calculée.",
             f=["combis"], d=[], e=[], w=" ; ".join(nom + ", " + k + "Ed" for _i, nom, k in manquants) + "."),
        dict(id="gamma", c=any(not u[k] > 0 for k in GAMMAS), b=1,
             m="Coefficient partiel nul ou négatif : aucune résistance ne peut être calculée.",
             f=list(GAMMAS), d=[], e=[], w="Les coefficients γM sont strictement positifs."),
        dict(id="cat_cl", c=u.cat != "A" and R.f_ub < 800, b=1,
             m="Catégorie B ou C : boulons précontraints de classe 8.8 ou 10.9 requis (EN 1993-1-8 §3.4.1).",
             f=["cat", "classe_boulon"], d=[], e=[], w=""),
        *FR.alertes(u),
        dict(id="glisse", c=u.cat == "A", b=0,
             m="Boulons non précontraints en trous normaux : le joint peut glisser du jeu des trous avant de porter "
               "(rotation de glissement). Pour un joint rigide, catégorie B ou C.",
             f=["cat"], d=[], e=[], w="Jeu d'un trou normal : d0 − d = " + f0(d0 - d) + " mm (EN 1993-1-8 §3.4.1)."),
    ]
    R.alerts = [Alerte(id=a["id"], msg=a["m"], block=bool(a["b"]), fields=list(a["f"]), dims=list(a["d"]), elems=list(a["e"]),
                       why=a["w"], covers=list(a.get("cv") or [])) for a in AL if a["c"]]
    R.dist_ok = all(x.ok for x in R.dist)
    cov = {x: a.id for a in R.alerts for x in a.covers}
    for x in R.dist:
        x.alert = cov.get(x.id) or "dist_" + x.id
        if x.ok or cov.get(x.id):
            continue
        if x.val < x.min - 0.001:
            why = ("Valeur actuelle " + ES.nombre(x.val, 1) + " mm, inférieure au minimum " + F(x.kmin, 1) + "·d0 = " + F(x.min, 1)
                   + " mm (d0 = " + f0(d0) + " mm).")
        else:
            why = "Valeur actuelle " + ES.nombre(x.val, 1) + " mm, supérieure au maximum " + F(x.max, 1) + " mm."
        R.alerts.append(Alerte(id="dist_" + x.id, msg="Pince ou entraxe non conforme à " + T33 + " : " + x.lab + ".",
                               block=True, fields=list(x.fields), dims=list(x.dims), elems=[], covers=[], why=why))
    R.geo_ok = not any(a.block for a in R.alerts)


# =========================================================================
#  résistance du joint et classement
# =========================================================================
def _classement(R, K):
    """Le moment résistant du joint en flexion simple, dans les deux sens, comparé au moment plastique de la poutre : joint
    « à pleine résistance » ou « à résistance partielle » (EN 1993-1-8 §5.2.3). C'est le moment sous lequel la plus
    chargée des vérifications de semelle atteint 100 % (``verifs.moment_semelle``). Modèle prudent : la part de l'âme est
    négligée."""
    out = AttrDict(Mpl=dv(R.Wpl_P * K.fy_P, K.gM0) / 1e6)
    for sens, tendue, comprimee in (("pos", "i", "s"), ("neg", "s", "i")):
        Mt, lt = VE.moment_semelle(R, K, R.grp[tendue], True)
        Mc, lc = VE.moment_semelle(R, K, R.grp[comprimee], False)
        M_, lim, ou = (Mt, lt, tendue) if Mt <= Mc else (Mc, lc, comprimee)
        out[sens] = AttrDict(M=M_, limite=lim, semelle=dict(SEMELLES)[ou])
    out.Mj = mn(out.pos.M, out.neg.M)
    out.pire = out.pos if out.pos.M <= out.neg.M else out.neg       # le sens qui donne Mj,Rd : sa limite et sa semelle
    out.rapport = dv(out.Mj, out.Mpl)
    # (lot DH, étape 4, reliquat 14 — décision D14 a) une résistance nulle ou NÉGATIVE (une section nette ou un bloc qui
    # n'existe pas : des trous trop grands pour la pièce) n'est pas un moment résistant : le moteur NOMME le cas
    # (``non_defini``) et ne classe pas le joint — « Mj,Rd = −34,8 kNm < Mpl,Rd … à résistance partielle » écrivait une
    # résistance négative comme un résultat, et un classement faux
    out.defini = bool(out.Mj > 0)
    out.non_defini = "" if out.defini else ("Mj,Rd non défini : " + out.pire.limite + " (semelle " + out.pire.semelle
                                            + ") nulle ou négative")
    out.pleine = bool(out.defini and out.rapport >= 1 - 1e-9)
    out.nom = ("à pleine résistance" if out.pleine else "à résistance partielle") if out.defini else "non classé"
    R.classe = out
    if out.rapport < PART_MINI:
        R.alerts.append(Alerte(
            id="res_min", block=False, fields=[], dims=[], elems=[], covers=[],
            # SANS signe « % » : la note « sans les taux » retire tout pourcentage d'une phrase (note_kit.masquer_taux)
            # et couperait celle-ci en deux — le seuil se dit « au quart », la mesure se compare à 0,25·Mpl,Rd
            msg="Résistance du joint inférieure au quart de celle de la poutre : sous la résistance minimale conseillée "
                "(continuité de raideur).",
            why=(("Mj,Rd = " + F(out.Mj, 1) + " kNm < " + F(PART_MINI, 2) + "·Mpl,Rd = " + F(PART_MINI * out.Mpl, 1)
                  + " kNm") if out.defini else out.non_defini) + " (SCI P398 §4.3 étape 6)."))
