# -*- coding: utf-8 -*-
"""Ce que les moteurs des assemblages écrivent TOUS de la même façon dans leur résultat ``R`` (étape 5 de la migration,
29/12/2026) : la ligne d'une pince ou d'un entraxe (``drow``), la ligne d'une vérification (``ck``) et le détail de
la pression diamétrale d'une rangée (``bvals``). Chaque moteur définissait ces aides dans son ``compute``, au mot près
(sept fois ``drow``, six fois ``ck``, quatre fois ``bvals``) ; il les prend ici sous le même nom, par une fabrique, et
ses appels ne changent pas.

S'y ajoute, par FAMILLE d'attache (plat d'âme, doubles cornières, platine d'about), la recopie d'une proposition du
prédimensionnement dans les saisies (``apply_solution`` de chaque moteur) : la même sur une poutre porteuse et sur un
poteau.

Rien de propre à un appui n'entre ici : ce module ne connaît ni la poutre porteuse ni le poteau. Les aides du pied de
poteau (un autre ``ck``, qui rend sa vérification) restent chez lui."""
from acier.assemblages import trous as TR
from acier.assemblages import une_rangee as UR
from acier.bibliotheques import DB, PERSO
from acier.formats import F
from acier.js import INF, mn
from acier.resultats import Pince, Verification


def pinces(R, u, d0):
    """L'aide ``drow`` d'un moteur : elle ajoute à ``R.dist`` la ligne d'une pince (``kind`` « e ») ou d'un entraxe
    (« p ») si elle est active — EN 1993-1-8 tableau 3.3 : le minimum ``kmin·d0`` ; le maximum 4t + 40 mm d'une pince
    exposée (``u.expo``), min(14t ; 200 mm) d'un entraxe."""
    def drow(id_, lab, val, kmin, tmax, kind, act, fields, dims):
        if not act:
            return
        mn_ = kmin * d0
        if kind == "e":
            mx_ = 4 * tmax + 40 if u.expo == "Oui" else None
            rule = "e ≥ " + F(kmin, 1) + "·d0 ; e ≤ 4t + 40 mm si exposé"
        else:
            mx_ = mn(14 * tmax, 200)
            rule = "p ≥ " + F(kmin, 1) + "·d0 ; p ≤ min(14t ; 200 mm)"
        R.dist.append(Pince(id=id_, lab=lab, val=val, min=mn_, max=mx_, kmin=kmin,
                            fields=list(fields), dims=list(dims), rule=rule,
                            ok=bool(val >= mn_ - 0.001 and (mx_ is None or val <= mx_))))
    return drow


def verifications(R):
    """L'aide ``ck`` d'un moteur : elle ajoute une ``Verification`` à ``R.checks`` et l'inscrit dans ``R.ck`` sous sa
    clé ; active, elle reçoit son taux Ed/Rd (infini si Rd est nul sous un effort) et son verdict."""
    def ck(key, grp, label, Ed, Rd, unit, ref, nat, act, formula, vals="", ess=False):
        c = Verification(key=key, grp=grp, label=label, Ed=Ed, Rd=Rd, unit=unit, ref=ref,
                         nat=nat, active=bool(act), formula=formula, vals=vals or "", ess=bool(ess))
        if c.active:
            c.eta = (Ed / Rd) if Rd > 0 else (INF if Ed > 0 else 0)
            c.ok = bool(c.eta <= 1 + 1e-9)
        R.checks.append(c)
        R.ck[key] = c
    return ck


def pressions(R):
    """L'aide ``bvals`` d'un moteur : le détail écrit de la pression diamétrale d'une pièce (``key``), dans les deux
    directions, avec la mention d'une rangée unique et celle des trous."""
    def bvals(key):
        return ("αb,ver = " + F(R["abv_" + key], 3) + " ; k1,ver = " + F(R["k1v_" + key], 2)
                + " → Fb,ver,Rd = " + F(R["Fbv_" + key], 1) + " kN ; αb,hor = " + F(R["abh_" + key], 3)
                + " ; k1,hor = " + F(R["k1h_" + key], 2) + " → Fb,hor,Rd = " + F(R["Fbh_" + key], 1) + " kN"
                + UR.valeur(R, key) + TR.mention(R, "b"))
    return bvals


def recopier_plat(u0, r):
    """La proposition ``r`` du prédimensionnement d'un plat d'âme, recopiée dans les saisies (source unique),
    en mode VÉRIFICATION : rend le nouveau dictionnaire des saisies ; ``u0`` n'est pas modifié. Les clés de saisie sont
    celles de la famille, les mêmes sur une poutre porteuse et sur un poteau."""
    u = dict(u0)
    p = r.prop
    u["mode_calc"] = "VÉRIFICATION"; u["boulon_u"] = r.b["n"]; u["n1_u"] = r.n; u["n2_u"] = 1
    u["p1_u"] = r.p1; u["e1_u"] = r.e1; u["e2b_u"] = r.e2; u["hp_u"] = r.hp
    u["tp_u"] = p.tp; u["bp_u"] = p.bp; u["a_w"] = p.a
    TR.reporter(u, r)
    return u


def recopier_cornieres(u0, r):
    """La proposition ``r`` du prédimensionnement de doubles cornières, recopiée dans les saisies (source unique),
    en mode VÉRIFICATION : rend le nouveau dictionnaire des saisies ; ``u0`` n'est pas modifié. Les clés de saisie sont
    celles de la famille, les mêmes sur une poutre porteuse et sur un poteau."""
    u = dict(u0)
    p = r.prop
    c = None
    for x in DB["cornieres"]:
        if c is None and x["a1"] == p.leg and x["a2"] == p.leg and x["t"] == p.tC and x["r"] == p.rC:
            c = x
    u["mode_calc"] = "VÉRIFICATION"; u["boulon_u"] = r.b["n"]; u["n1S_u"] = r.n; u["n2S_u"] = 1
    u["p1S_u"] = r.p1; u["e1S_u"] = r.e1; u["e2b_u"] = r.e2; u["n1P_u"] = r.n; u["n2P_u"] = 1
    u["p1P_u"] = r.p1; u["e1P_u"] = r.e1; u["gA_u"] = p.gA; u["LC_u"] = r.Lc
    if c:
        u["corn_u"] = c["n"]
    else:
        u["corn_u"] = PERSO; u["k1_u"] = p.leg; u["k2_u"] = p.leg; u["kt_u"] = p.tC; u["kr_u"] = p.rC
    TR.reporter(u, r)
    return u


def recopier_platine(u0, r):
    """La proposition ``r`` du prédimensionnement d'une platine d'about, recopiée dans les saisies (source unique),
    en mode VÉRIFICATION : rend le nouveau dictionnaire des saisies ; ``u0`` n'est pas modifié. Les clés de saisie sont
    celles de la famille, les mêmes sur une poutre porteuse et sur un poteau."""
    u = dict(u0)
    p = r.prop
    u["mode_calc"] = "VÉRIFICATION"; u["boulon_u"] = r.b["n"]; u["n1_u"] = r.n
    u["p1_u"] = r.p1; u["e1_u"] = r.e1; u["p3_u"] = r.p3; u["hp_u"] = r.hp
    u["tp_u"] = p.tp; u["bp_u"] = p.bp; u["a_w"] = p.a
    TR.reporter(u, r)
    return u
