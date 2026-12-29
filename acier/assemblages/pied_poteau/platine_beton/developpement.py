# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du PIED DE POTEAU, vérification complète (``moteur.py``), pour la note A3
(contrat : ``acier/note_a3/developpement.py``) ; les tiges et le béton d'ancrage : ``developpement_tiges.py`` ; le
calcul manuel de la platine : ``manuel/developpement.py``.

Les grandeurs sont celles du moteur (``R.MRd1``, ``R.FC_Rd``, ``R.zC``, ``R.rangees``, ``R.plaque``, ``R.cordons``…).
Ce qui vient d'un ALGORITHME et non d'une formule s'écrit par sa valeur, avec ce qui l'a produit : la répartition
élastique (effort de chaque tige, pression maximale, moment du débord ∫p·s dA, effort de la bande comprimée du poteau),
l'aire efficace et les bandes comprimées (union de rectangles découpés par la platine), le domaine exact du niveau 2,
les épaisseurs requises (balayage de tp, c et fy recalculés à chaque épaisseur), la distance m d'une tige à son
appui, le point le plus sollicité des cordons.

COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) :

- le niveau 1 (``equilibre.capacite_niveau1``) : la part de chaque tige tendue (répartie linéairement depuis zC, la
  plus éloignée à sa résistance), ΣFt, leur bras zt et λ — tenus par Mx,Rd et My,Rd ;
- le tronçon en T de la rangée qui gouverne (``composants.tstub_rangee``) : les sommes Σleff circulaire et non
  circulaire tige par tige — tenues par Σleff,1, Mpl,1 et FT,Rd ;
- les cordons (``composants.cordons``) : les coordonnées du point retenu, les aires des cordons horizontaux et
  verticaux — tenues par σn et τ∥ ; Σℓ, leur longueur (``longueur_cordons``) — tenue par Aw = a·Σℓ ;
- Wpl du poteau (``composants.inertie_wpl``) — tenu par Fc,fc,Rd."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Limite, Sub, SubFixe, Texte, valeur
from acier.assemblages import developpement_briques as B
from . import developpement_tiges as TG
from . import equilibre as EQ
from .composants import segments_cordons
from .moteur import TP_MIN, TP_MAX
from acier.assemblages import ed_saisi as ES

kn = TG.kn
SENS = {"x+": (0, 1), "x-": (0, -1), "y+": (1, 0), "y-": (-1, 0)}


def _dir(R):
    """Les deux directions du niveau 1 (``moteur.compute`` : kx, ky) et leurs moments."""
    u = R.u
    return (("x+" if u.Mx_Ed >= 0 else "x-", "x", u.Mx_Ed), ("y+" if u.My_Ed >= 0 else "y-", "y", u.My_Ed))


def _deux_cotes(R, proj, a, w, M_T, M):
    """Les lignes de M,Rd quand les tiges des deux côtés tirent (``equilibre.deux_cotes``) : la traction de chaque rangée, de la
    plus opposée au moment à la plus proche, et leur moment autour de l'axe ; ``w`` : l'entraxe des rangées extrêmes."""
    T, rangs = EQ.deux_cotes(proj, R.FtRd, -R.u.N_Ed * 1e3), {}
    for i, p in enumerate(proj):
        rangs.setdefault(round(p, 6), []).append(i)
    lignes = [Texte("Arrachement au-delà de ce que retient le côté opposé au moment : les tiges des deux côtés tirent, les plus "
                    "opposées à leur résistance, les autres pour le reste")]
    vals, termes, avant = {}, [], {}
    for j, p in enumerate(sorted(rangs), 1):
        ids, q = rangs[p], str(j)
        Tj, Fj = sum(T[i] for i in ids), [R.FtRd[i] for i in ids]
        if Tj <= 1e-6:
            break
        s = "T" + q + "," + a
        if Tj >= sum(Fj) - 1e-6 and len({round(f, 6) for f in Fj}) == 1:
            lignes.append(Sub(s, "n*F", dict(n=("n", len(ids)), F=("Ft,Rd", kn(Fj[0]))), kn(Tj), "kN"))
        elif Tj >= sum(Fj) - 1e-6:
            lignes.append(Texte(s + " = " + D.fmt(kn(Tj)) + " kN (somme des Ft,Rd des tiges de la rangée, inégales)"))
        else:
            lignes.append(Sub(s, " - ".join(["abs(N)"] + list(avant)), dict(N=("NEd", R.u.N_Ed), **avant), kn(Tj), "kN"))
        avant["T" + q] = vals["T" + q] = (s, kn(Tj))
        if abs(p) > 1e-9:
            vals["z" + q] = ("z" + q + "," + a, abs(p))
            termes.append((" + " if p < 0 else " - ") + "T" + q + "*z" + q)
        else:
            del vals["T" + q]
    if len(rangs) == 2:
        lignes.append(Sub("z1," + a, "w/2", dict(w=w), vals["z1"][1], "mm"))
        if "z2" in vals:
            vals["z2"] = ("z1," + a, vals["z1"][1])
    else:
        lignes.append(Texte("z : la distance de chaque rangée à l'axe"))
    M_L = -sum(t * p for t, p in zip(T, proj)) / 1e6
    f = "(" + "".join(termes).strip(" +") + ")/1000"
    if M_L <= M_T / 1e6 + 1e-9:
        return lignes + [Sub("M" + a + ",Rd", f, vals, M, "kNm")]
    return lignes + [Sub("M1," + a, f, vals, M_L, "kNm"),
                     Texte("sans dépasser le moment quand le côté opposé retient seul l'arrachement (tiges réparties linéairement "
                           "depuis zC) : M" + a + ",Rd = " + D.fmt(M) + " kNm")]


def _niveau1(R, k, a):
    """Les lignes de Ma,Rd (a = « x » ou « y ») au modèle de la Table 6.7, direction ``k`` (``capacite_niveau1``)."""
    u = R.u
    if k not in R.zC:                              # géométrie refusée : le moteur pose des capacités nulles
        return [Texte("Géométrie non valide : M" + a + ",Rd = 0")]
    nx, ny = SENS[k]
    zC, FC = R.zC[k], R.FC_Rd[k]
    proj = [nx * t["x"] + ny * t["y"] for t in R.tiges]
    tendues = [i for i, p in enumerate(proj) if p < 0]
    Ft = R.FtRd
    tcap = [0.0] * len(proj)
    if tendues:
        far = min(proj[i] for i in tendues)
        for i in tendues:
            tcap[i] = min(Ft[i], Ft[i] * (zC - proj[i]) / (zC - far)) if zC - far > 0 else Ft[i]
    S_T = sum(tcap)
    M_T = sum(tcap[i] * (-proj[i]) for i in range(len(proj)))
    N = u.N_Ed
    sym = a + ",Rd"
    lignes = [valeur("FC,Rd," + a, kn(FC), "kN"), valeur("zC," + a, zC, "mm")]
    br = R.branche1[k]
    M = R.MRd1[k]
    une_rangee = bool(tendues) and len({round(proj[i], 6) for i in tendues}) == 1
    egales = bool(tendues) and len({round(tcap[i], 6) for i in tendues}) == 1
    st, mt = ("ΣFt," + a, kn(S_T)), ("ΣFt·zt," + a, M_T / 1e6)
    if tendues and br in ("tiges à leur résistance", "béton comprimé (une paroi)"):
        if egales:
            lignes.append(Sub(st[0], "n*F", dict(n=("n", len(tendues)), F=("Ft,Rd", kn(tcap[tendues[0]]))), st[1], "kN"))
        else:
            lignes.append(Texte("Tiges réparties linéairement depuis zC, la plus éloignée à sa résistance"))
            lignes.append(valeur(st[0], st[1], "kN"))
        if une_rangee:
            zt = -proj[tendues[0]]
            w = ("wy", u.w_y) if a == "x" else ("wx", u.w_x)        # la rangée tendue : celle du bord de la grille
            lignes.append(Sub("zt," + a, "w/2", dict(w=w), zt, "mm"))
            lignes.append(Sub(mt[0], "S*z/1000", dict(S=st, z=("zt," + a, zt)), mt[1], "kNm"))
        else:
            if egales:                     # (sinon la phrase de la répartition linéaire est déjà écrite)
                lignes.append(Texte("Tiges tendues sur plusieurs rangées, chacune à sa résistance : ΣFt·zt = Σ Ft,Rd·zt"))
            lignes.append(valeur(mt[0], mt[1], "kNm"))
    fc, zc = ("FC,Rd," + a, kn(FC)), ("zC," + a, zC)
    if br == "tiges à leur résistance":
        lignes.append(Sub("M" + sym, "(N + S)*z/1000 + MT", dict(N=("NEd", N), S=st, z=zc, MT=mt), M, "kNm"))
    elif br == "béton comprimé (une paroi)":
        lam = (FC / 1e3 - N) / st[1]
        lignes.append(Sub("λ" + a, "(F - N)/S", dict(F=fc, N=("NEd", N), S=st), lam, ""))
        lignes.append(Sub("M" + sym, "F*z/1000 + l*MT", dict(F=fc, z=zc, l=("λ" + a, lam), MT=mt), M, "kNm"))
    elif br == "béton comprimé (deux parois)":
        lignes.append(Sub("M" + sym, "(2*F - N)*z/1000", dict(F=fc, N=("NEd", N), z=zc), M, "kNm"))
    elif br == EQ.DEUX_COTES and M > 0:
        lignes += _deux_cotes(R, proj, a, ("wy", u.w_y) if a == "x" else ("wx", u.w_x), M_T, M)
    else:
        lignes.append(Texte(br + " : M" + sym + " = 0"))
    return lignes


def _fc1(R, c):
    u = R.u
    lignes = []
    termes, vals = [], {}
    if math.hypot(u.Mx_Ed, u.My_Ed) > 1e-9:
        for k, a, Med in _dir(R):
            if abs(Med) <= 1e-9:
                continue
            lignes += _niveau1(R, k, a)
            termes.append("abs(M" + a + ")/R" + a)
            vals["M" + a] = ("M" + a + ",Ed", Med)
            vals["R" + a] = ("M" + a + ",Rd", R.MRd1[k])
        if all(v[1] > 0 for kk, v in vals.items() if kk.startswith("R")):
            lignes.append(Sub("Σ", " + ".join(termes), vals, c.Ed, "", 3))
        else:
            lignes.append(Texte("Une capacité nulle est sollicitée : Σ hors échelle"))
        ou = ("Résultante comprimée au centre de la bande de la paroi comprimée (FC,Rd = fjd·Ac), tiges opposées ; "
              "niveau 1 : interaction linéaire des capacités uniaxiales")
    elif u.N_Ed >= 0:
        lignes.append(Sub("NRd", "f*A/1000", dict(f=("fjd", R.fjd), A=("Aeff", R.A_eff)), kn(R.N_Rd), "kN"))
        lignes.append(Sub("Σ", "N/NRd", dict(N=("NEd", u.N_Ed), NRd=("NRd", kn(R.N_Rd))), c.Ed, "", 3))
        ou = "Compression seule sur l'aire efficace"
    else:
        S = sum(R.FtRd)
        if len({round(f, 6) for f in R.FtRd}) == 1:
            lignes.append(Sub("ΣFt,Rd", "n*F", dict(n=("n", R.n_t), F=("Ft,Rd", kn(R.FtRd[0]))), kn(S), "kN"))
        else:
            lignes.append(Texte("ΣFt,Rd = " + D.fmt(kn(S)) + " kN (somme des Ft,Rd des tiges, inégales)"))
        lignes.append(Sub("Σ", "abs(N)/S", dict(N=("NEd", u.N_Ed), S=("ΣFt,Rd", kn(S))), c.Ed, "", 3))
        ou = "Traction seule, reprise par toutes les tiges"
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Pied", "Σ", "limite"))


def _fc2(R, c):
    u = R.u
    lignes = [Sub("MEd", "sqrt(Mx**2 + My**2)", dict(Mx=("Mx,Ed", u.Mx_Ed), My=("My,Ed", u.My_Ed)), c.Ed, "kNm"),
              Texte("MRd(φ) : frontière du domaine exact à N donné (bloc fjd sous la zone comprimée, tiges tendues à "
                    "leur résistance), direction φ = " + D.fmt(math.degrees(math.atan2(u.My_Ed, u.Mx_Ed))) + "°")]
    return D.Developpement(c.key, "Niveau 2, en information : borne inférieure du théorème statique", lignes,
                           D.fin(c, "Pied (information)", "MEd", "MRd(φ)"))


def _c(R):
    return Sub("c", "tp*sqrt(fy/(3*fjd*g))", dict(tp=("tp", R.u.tp_u), fy=("fy", R.fy_p), fjd=("fjd", R.fjd),
                                                  g=("γM0", R.u.gamma_M0)), R.c, "mm")


def _ncp(R, c):
    lignes = [_c(R), valeur("Aeff", R.A_eff, "mm²"),
              Sub("NRd", "f*A/1000", dict(f=("fjd", R.fjd), A=("Aeff", R.A_eff)), c.Rd, "kN")]
    return D.Developpement(c.key, "Compression centrée ; Aeff : parois élargies de c, découpées par la platine", lignes,
                           D.fin(c, "Béton d'appui", "NEd", "NRd"))


def _bet(R, c):
    lignes = [Sub("Ecm", "22000*((fck + 8)/10)**0.3", dict(fck=("fck", R.fck)), R.E_cm, "N/mm²"),
              Sub("kc", "E/(1.275*sqrt(A))", dict(E=("Ecm", R.E_cm), A=("At", R.A_tstub)), R.k_c, "N/mm³")]
    ou = ("En information : platine rigide sur un lit kc sans traction ; C = " + D.fmt(R.C) + " kN en ("
          + D.fmt(R.xC) + " ; " + D.fmt(R.yC) + ") mm")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Béton d'appui (information)", "pmax", "fjd"))


def _mrd_console(R, c):
    u = R.u
    return Sub("mRd", "tp**2*fy/(6*g)/1000", dict(tp=("tp", u.tp_u), fy=("fy", R.fy_p), g=("γM0", u.gamma_M0)), c.Rd, "kNm/m")


def _pc(R, c):
    ou = ("mEd = ∫p·s dA/l sur le débord au-delà de la paroi comprimée (" + R.plaque["ligne"] + "), répartition "
          "élastique ; contrôle élastique")
    return D.Developpement(c.key, ou, [_mrd_console(R, c)], D.fin(c, "Platine comprimée", "mEd", "mRd"))


def _pire_tige(R):
    """La tige qui gouverne la platine tendue (``moteur.compute`` : T/FT,Rd le plus grand)."""
    pire = None
    for t in R.tiges:
        if t["T"] > 1e-9 and (pire is None or t["T"] / max(t["FT_Rd"], 1e-9) > pire[0]):
            pire = (t["T"] / max(t["FT_Rd"], 1e-9), t)
    return pire[1] if pire else None


def longueurs(rg, quoi=""):
    """Les longueurs efficaces d'une rangée ``rg`` (``composants.tstub_rangee`` : tige par tige, circulaires et non
    circulaires, plafonnées ; la charnière droite 0,5·b de la rangée) jusqu'à Σleff,1 ; ``quoi`` : le suffixe des
    symboles."""
    m, ex, n_b = rg["m"], rg["e_x"], rg["n"]
    cap = rg["cap"]
    q = quoi
    lignes = [Texte("m" + q + " = " + D.fmt(m) + " mm (de la tige à l'appui, cordon déduit) ; ex" + q + " = " + D.fmt(ex)
                    + " mm (pince au-delà de la tige)")]
    groupes = {}                                   # les tiges de même pince et de mêmes entraxes font un seul terme
    for t in rg["liste"]:
        x = (max(t["e_lat"], 0.0), t["s_min"], t.get("s_deux", math.inf))
        groupes.setdefault(tuple(round(min(y, 1e12), 6) for y in x), []).append(x)
    egales = len(groupes) == 1
    v = dict(m=("m" + q, m), ex=("ex" + q, ex))
    cp_t, nc_t = [], []
    for i, ts in enumerate(groupes.values()):
        e, s, d = ts[0]
        k = str(i + 1) if not egales else ""
        v["e" + k] = ("elat" + q, e) if egales else ("elat," + k + q, e)
        cp = ["pi*m", "pi*m/2 + e" + k]
        nc = ["2*m + 0.625*ex", "e" + k + "/2 + m + 0.3125*ex"]
        if s != math.inf and s < 1e12:
            v["s" + k] = ("s" + q, s) if egales else ("s" + k + q, s)
            cp.insert(1, "pi*m/2 + s" + k + "/2")
            nc.append("s" + k + "/4 + m + 0.3125*ex")
        if d != math.inf and abs(d - 2 * s) < 1e-6:                     # tige du milieu : la moitié de chaque entraxe
            cp.append("s" + k)
            nc.append("s" + k + "/2")
        elif d != math.inf:
            lignes.append(Texte(rg.get("dit_s") or "Σs : les entraxes de part et d'autre, tige du milieu"))
            v["d" + k] = ("Σs" + ("" if egales else "," + k) + q, d)
            cp.append("d" + k + "/2")
            nc.append("d" + k + "/4")
        if cap is not None:
            v["cap"] = ("plafond" + q, cap)
            cp.append("cap")
            nc.append("cap")
        nb_ = str(len(ts)) + "*" if len(ts) > 1 and not egales else ""
        cp_t.append(nb_ + "min(" + ", ".join(cp) + ")")
        nc_t.append(nb_ + "min(" + ", ".join(nc) + ")")
    nb = ("n" + q, n_b)
    if egales and n_b > 1:
        v["n"] = nb
        gcp, gnc = "n*" + cp_t[0], "n*" + nc_t[0]
    else:
        gcp, gnc = " + ".join(cp_t), " + ".join(nc_t)
    lignes.append(Sub("Σleff,cp" + q, gcp, v, rg["leff_cp"], "mm"))
    if rg["l_droite"] is not None and rg["l_droite"] < rg["leff_nc_tiges"] - 1e-9:
        lignes.append(Sub("Σleff,nc,tiges" + q, gnc, v, rg["leff_nc_tiges"], "mm"))
        lignes.append(Sub("Σleff,nc" + q, "min(S, ld)", dict(S=("Σleff,nc,tiges" + q, rg["leff_nc_tiges"]),
                                                             ld=("0,5·b" + q, rg["l_droite"])), rg["leff_nc"], "mm"))
    else:
        lignes.append(Sub("Σleff,nc" + q, gnc, v, rg["leff_nc"], "mm"))
    lignes.append(Sub("Σleff,1" + q, "min(a, b)", dict(a=("Σleff,cp" + q, rg["leff_cp"]), b=("Σleff,nc" + q, rg["leff_nc"])),
                      rg["leff1"], "mm"))
    return lignes


def troncon(rg, tp, fy, gM0, Ft_anc, As, d, tg, quoi=""):
    """Les lignes du tronçon en T d'une rangée ``rg`` (``composants.tstub_rangee`` : ses longueurs par tige, ses
    modes ; ``quoi`` : le suffixe des symboles). Rend (lignes, symbole de FT,Rd par tige)."""
    m, ex, n_b = rg["m"], rg["e_x"], rg["n"]
    q = quoi
    nb = ("n" + q, n_b)
    lignes = longueurs(rg, quoi)
    tpv, fyv, g = ("tp", tp), ("fy", fy), ("γM0", gM0)
    lignes.append(Sub("Mpl,1" + q, "0.25*l*tp**2*fy/g/1e6", dict(l=("Σleff,1" + q, rg["leff1"]), tp=tpv, fy=fyv, g=g),
                      rg["Mpl1"] / 1e6, "kNm"))
    lignes.append(Sub("Lb", "8*d + tg + tp + 0.6*d", dict(d=("d", d), tg=("tg", tg), tp=tpv), rg["Lb"], "mm"))
    if rg["leff1"] > 0:
        lignes.append(Sub("Lb*" + q, "8.8*m**3*As/(l*tp**3)", dict(m=("m" + q, m), As=("As", As), l=("Σleff,1" + q, rg["leff1"]),
                                                                    tp=tpv), rg["Lb_star"], "mm"))
    ft3 = Sub("FT,3" + q, "n*F", dict(n=nb, F=("Ft,anc", Ft_anc / 1e3)), rg["FT3"] / 1e3, "kN")
    if rg["levier"]:
        lignes.append(Texte("Lb ≤ Lb* : effet de levier"))
        lignes.append(Sub("FT,1" + q, "4*M*1000/m", dict(M=("Mpl,1" + q, rg["Mpl1"] / 1e6), m=("m" + q, m)), rg["FT1"] / 1e3,
                          "kN"))
        lignes.append(Sub("Mpl,2" + q, "0.25*l*tp**2*fy/g/1e6", dict(l=("Σleff,nc" + q, rg["leff2"]), tp=tpv, fy=fyv, g=g),
                          rg["Mpl2"] / 1e6, "kNm"))
        lignes.append(Sub("nT" + q, "min(ex, 1.25*m)", dict(ex=("ex" + q, ex), m=("m" + q, m)), rg["n_lev"], "mm"))
        lignes.append(ft3)
        lignes.append(Sub("FT,2" + q, "(2*M*1000 + n*F)/(m + n)", dict(M=("Mpl,2" + q, rg["Mpl2"] / 1e6), n=("nT" + q, rg["n_lev"]),
                                                                       F=("FT,3" + q, rg["FT3"] / 1e3), m=("m" + q, m)),
                          rg["FT2"] / 1e3, "kN"))
        modes = dict(a=("FT,1" + q, rg["FT1"] / 1e3), b=("FT,2" + q, rg["FT2"] / 1e3), c=("FT,3" + q, rg["FT3"] / 1e3))
    else:
        lignes.append(Texte("Lb ≤ Lb*, mais effet de levier non compté : sa force s'ajouterait à la traction des ancrages"
                            if rg["levier_exclu"] else "Lb > Lb* : pas d'effet de levier, mode 1-2"))
        lignes.append(Sub("FT,1-2" + q, "2*M*1000/m", dict(M=("Mpl,1" + q, rg["Mpl1"] / 1e6), m=("m" + q, m)), rg["FT1"] / 1e3,
                          "kN"))
        lignes.append(ft3)
        modes = dict(a=("FT,1-2" + q, rg["FT1"] / 1e3), c=("FT,3" + q, rg["FT3"] / 1e3))
    lignes.append(Sub("FT,Rd" + q, "min(" + ", ".join(modes) + ")", modes, rg["FT_Rd"] / 1e3, "kN"))
    sym = "FT,Rd,tige" + q
    if n_b > 1:
        lignes.append(Sub(sym, "F/n", dict(F=("FT,Rd" + q, rg["FT_Rd"] / 1e3), n=nb), rg["FT_tige"] / 1e3, "kN"))
    else:
        sym = "FT,Rd" + q
    return lignes, sym


def _pt(R, c):
    u = R.u
    t = _pire_tige(R)
    rg = next(r for r in R.rangees if r["cle"] == t["rangee"])
    lignes, sym = troncon(rg, u.tp_u, R.fy_p, u.gamma_M0, R.Ft_anc, R.As, R.d_a, u.t_g)
    ou = ("Rangée de la tige la plus sollicitée (" + str(rg["n"]) + " tige" + ("s" if rg["n"] > 1 else "") + ", "
          + {"coin": "au-delà de l'about d'aile : longueur plafonnée, modèle d'ingénieur", "lat": "latérale : longueur "
             "plafonnée, modèle d'ingénieur", "int": "entre les ailes"}.get(rg["classe"], "extérieure à l'aile")
          + ") ; T de la répartition élastique")
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Tige la plus sollicitée", "T", sym))


def largeur_section(s, u):
    """La largeur d'une section au nu (``composants.section_au_nu``, les deux modes) : la face et la diffusion à 45°."""
    k, L_pl = ("bp", u.bp_u) if abs(s["n"][1]) > 0.5 else ("lp", u.lp_u)
    return Sub("b", "min(Lp, L + 2*m)", dict(Lp=(k, L_pl), L=("L", s["L"]), m=("m,max", s["m_max"])), s["b"], "mm")


def mpl_section(s, tp, fy, gM0):
    """Le moment plastique d'une section au nu (les deux modes)."""
    return Sub("Mpl", "0.25*b*tp**2*fy/g/1e6", dict(b=("b", s["b"]), tp=("tp", tp), fy=("fy", fy), g=("γM0", gM0)), s["Mpl"],
               "kNm")


def _pts(R, c):
    u, s = R.u, R.pire_section
    groupes = {}                                   # les tiges de même effort et de même bras font un seul terme
    for k, m in zip(s["idx"], s["m"]):
        groupes.setdefault((round(R.tiges[k]["T"], 9), round(m, 9)), []).append(k)
    vals, termes, ou = {}, [], []
    for i, ks in enumerate(groupes.values()):
        q, j = (str(i + 1) if len(groupes) > 1 else ""), str(i)
        vals["T" + j], vals["m" + j] = ("T" + q, R.tiges[ks[0]]["T"]), ("m" + q, s["m"][s["idx"].index(ks[0])])
        if len(ks) > 1:
            vals["n" + j] = ("n" + q, len(ks))
        termes.append(("n" + j + "*" if len(ks) > 1 else "") + "T" + j + "*m" + j)
        ou.append(("T" + q + " " if q else "") + ", ".join("(" + D.fmt(R.tiges[k]["x"]) + " ; " + D.fmt(R.tiges[k]["y"]) + ")" for k in ks))
    lignes = [Sub("M", termes[0] + "/1000" if len(termes) == 1 else "(" + " + ".join(termes) + ")/1000", vals, s["M"], "kNm"),
              largeur_section(s, u), mpl_section(s, u.tp_u, R.fy_p, u.gamma_M0)]
    return D.Developpement(c.key, "Face " + s["nom"] + ", les tiges tendues au-delà : " + " ; ".join(ou) + " ; m : bras jusqu'à la "
                           "face, cordon déduit ; L : le côté du poteau, diffusion à 45°", lignes,
                           D.fin(c, "Section au nu du poteau", "M", "Mpl"))


# (calcul manuel ; la vérification complète garde les efforts de la répartition à tp, ``_tpq``)
OU_EPAISSEUR = ("Balayage de tp de " + D.fmt(TP_MIN) + " à " + D.fmt(TP_MAX) + " mm, la répartition, c et fy "
                "recalculés à chaque épaisseur ; ∞ : aucune épaisseur ne suffit")


def epaisseurs(P, criteres):
    """Les épaisseurs requises de chaque critère (``criteres`` : [(clé de ``P``, symbole, ce qu'il demande)]), sur une
    ligne, et leur maximum (la méthode : ``OU_EPAISSEUR``) ; ∞ : aucune épaisseur jusqu'à TP_MAX ne suffit, il n'y a
    pas de nombre à remplacer."""
    lignes = [Texte(" ; ".join(s + " = " + (D.fmt(P[k]) + " mm" if math.isfinite(P[k]) else "∞") + " (" + q + ")"
                               for k, s, q in criteres))]
    if math.isfinite(P["t_req"]):
        vals = {chr(97 + i): (s, P[k]) for i, (k, s, _q) in enumerate(criteres)}
        lignes.append(Sub("treq", "max(" + ", ".join(vals) + ")", vals, P["t_req"], "mm"))
    else:
        lignes.append(Texte("treq = ∞"))
    return lignes


def _tpq(R, c):
    crit = [("t_c", "tc", "console comprimée"), ("t_N", "tN", "appui N ≤ fjd·Aeff(c)"), ("t_M", "tM", "niveau 1"),
            ("t_T", "tT", "tronçon en T")]
    if R.ck["pts"].active:
        crit.append(("t_S", "tS", "section au nu du poteau"))
    ou = ("Balayage de tp de " + D.fmt(TP_MIN) + " à " + D.fmt(TP_MAX) + " mm, c et fy recalculés à chaque épaisseur, les efforts ceux de la "
          "répartition à tp ; ∞ : aucune épaisseur ne suffit")
    return D.Developpement(c.key, ou, epaisseurs(R.plaque, crit), D.fin(c, "Platine", "treq", "tp"))


def _cfc(R, c):
    u, dm = R.u, R.dims
    fy, g = ("fy", R.fy_c), ("γM0", u.gamma_M0)
    if R.forme == "I":
        lignes = [Sub("Wpl", "b*tf*(h - tf) + tw*(h - 2*tf)**2/4", dict(b=("b", dm["b"]), tf=("tf", dm["tf"]), h=("h", dm["h"]),
                                                                         tw=("tw", dm["tw"])), R.Wpl, "mm³"),
                  Sub("Fc,fc,Rd", "W*fy/(g*(h - tf))/1000", dict(W=("Wpl", R.Wpl), fy=fy, g=g, h=("h", dm["h"]),
                                                                  tf=("tf", dm["tf"])), c.Rd, "kN")]
    else:
        lignes = [Sub("Wpl", "b*t*(h - t) + 2*t*(h - 2*t)**2/4", dict(b=("b", dm["b"]), t=("t", dm["t"]), h=("h", dm["h"])),
                      R.Wpl, "mm³"),
                  Sub("Fc,fc,Rd", "W*fy/(g*(h - t))/1000", dict(W=("Wpl", R.Wpl), fy=fy, g=g, h=("h", dm["h"]),
                                                                 t=("t", dm["t"])), c.Rd, "kN")]
    lignes.insert(0, Texte("Fc,Ed = ∫p dA sur la bande de la paroi la plus chargée (répartition élastique)"))
    return D.Developpement(c.key, "Aile ou paroi comprimée du poteau, par analogie avec §6.2.6.7", lignes,
                           D.fin(c, "Poteau", "Fc,Ed", "Fc,fc,Rd"))


def longueur_cordons(R):
    """Σℓ, la longueur des cordons (``composants.cordons`` : la somme des segments de ``segments_cordons``) — une
    COPIE NOMMÉE, tenue par la ligne Aw = a·Σℓ."""
    return sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1, x2, y2) in segments_cordons(R.forme, R.dims))


def _cordons(R):
    """Le point retenu des cordons (``composants.cordons``) : (x, y, vertical), et les aires des cordons horizontaux
    et verticaux."""
    dm, w = R.dims, R.cordons
    A_h = A_v = 0.0
    for (x1, y1, x2, y2) in segments_cordons(R.forme, dm):
        L = math.hypot(x2 - x1, y2 - y1)
        if abs(x2 - x1) < 1e-9:
            A_v += R.u.a_w * L
        else:
            A_h += R.u.a_w * L
    h, b = dm["h"], dm["b"]
    if R.forme == "I":
        pts = {"aile (coin)": (b / 2, h / 2, False), "âme (extrémité)": (dm["tw"] / 2, h / 2 - dm["tf"], True)}
    else:
        pts = {"paroi (coin)": (b / 2, h / 2, False), "paroi latérale (coin)": (b / 2, h / 2, True)}
    return pts[w["point"]], A_h, A_v


def _sig_n(R):
    """σn au point retenu."""
    u, w = R.u, R.cordons
    (x, y, vertical), A_h, A_v = _cordons(R)
    vals = dict(A=("Aw", w["A"]), Ix=("Iw,x", w["Ix"]), Iy=("Iw,y", w["Iy"]), x=("x", x), y=("y", y),
                Mx=("Mx,Ed", abs(u.Mx_Ed)), My=("My,Ed", abs(u.My_Ed)), N=("NEd", u.N_Ed))
    gm = "Mx*1e6*y/Ix + My*1e6*x/Iy"
    if R.appui_direct:
        g = "max(0, " + gm + " - N*1000/A)"
    else:
        g = "abs(N)*1000/A + " + gm
    tors = abs(u.T_Ed) > 1e-12
    if tors:
        vals.update(T=("TEd", abs(u.T_Ed)), Ip=("Iw,p", w["Ip"]), r=("y" if vertical else "x", y if vertical else x))
        g += " + T*1e6*r/Ip"
    return Sub("σn", g, vals, w["sig_n"], "N/mm²"), (x, y, vertical), A_h, A_v


def _sans_cordons(R, c, quoi, ed, rd):
    """Les cordons ne sont pas calculés (géométrie refusée) : le moteur pose des contraintes nulles."""
    return D.Developpement(c.key, "Cordons poteau / platine", [Texte("Géométrie non valide : cordons non calculés")],
                           D.fin(c, quoi, ed, rd))


def _w(R, c):
    u, w = R.u, R.cordons
    if w["point"] == "—":
        return _sans_cordons(R, c, "Cordons", "σeq", "(fu/(βw·γM2))")
    sn, (x, y, vertical), A_h, A_v = _sig_n(R)
    lignes = [Sub("Aw", "a*L", dict(a=("a", u.a_w), L=("Σℓ", longueur_cordons(R))), w["A"], "mm²"),
              Texte("Iw,x = " + D.fmt(w["Ix"]) + " mm⁴ ; Iw,y = " + D.fmt(w["Iy"]) + " mm⁴ (Σ a·ℓ·d² des cordons, et a·ℓ³/12 "
                    "de ceux parallèles à l'axe)"), sn]
    if vertical:
        vt = dict(V=("Vy,Ed", abs(u.Vy_Ed)), A=("Aw,v", A_v))
        g = "V*1000/A"
    else:
        vt = dict(V=("Vx,Ed", abs(u.Vx_Ed)), A=("Aw,h", A_h))
        g = "V*1000/A"
    if abs(u.T_Ed) > 1e-12:
        vt.update(T=("TEd", abs(u.T_Ed)), Ip=("Iw,p", w["Ip"]), r=("x" if vertical else "y", x if vertical else y))
        g += " + T*1e6*r/Ip"
        lignes.insert(2, Sub("Iw,p", "Ix + Iy", dict(Ix=("Iw,x", w["Ix"]), Iy=("Iw,y", w["Iy"])), w["Ip"], "mm⁴"))
    lignes.append(Sub("τ∥", g, vt, w["tau_par"], "N/mm²"))
    lignes.append(Sub("σeq", "sqrt(2*s**2 + 3*t**2)", dict(s=("σn", w["sig_n"]), t=("τ∥", w["tau_par"])), w["s_eq"], "N/mm²"))
    ou = ("Cordons d'angle a = " + D.fmt(u.a_w) + " mm en ligne, point le plus sollicité : " + w["point"] + " (x = "
          + D.fmt(x) + ", y = " + D.fmt(y) + " mm) ; σ⊥ = τ⊥ = σn/√2"
          + (" ; appui direct : la compression passe par le contact" if R.appui_direct else ""))
    return D.Developpement(c.key, ou, lignes, D.fin(c, "Cordons", "σeq", "(fu/(βw·γM2))"))


def _wp(R, c):
    w = R.cordons
    if w["point"] == "—":
        return _sans_cordons(R, c, "Cordons", "σ⊥", "(0,9·fu/γM2)")
    sn, _p, _a, _b = _sig_n(R)
    lignes = [sn, Sub("σ⊥", "s/sqrt(2)", dict(s=("σn", w["sig_n"])), w["s_perp"], "N/mm²")]
    return D.Developpement(c.key, "Cordons, même point : la contrainte normale seule", lignes,
                           D.fin(c, "Cordons", "σ⊥", "(0,9·fu/γM2)"))


def _wa(R, c):
    return D.Developpement(c.key, "Cordons poteau / platine", [Texte("a = " + D.fmt(R.u.a_w) + " mm ≥ 3 mm")],
                           D.fin(c, "Gorge", "a,min", "a"))


DEVELOPPEMENTS = dict(fc1=_fc1, fc2=_fc2, ncp=_ncp, bet=_bet, pc=_pc, pt=_pt, pts=_pts, tpq=_tpq, ta=TG.ta, tv=TG.tv, tvn=TG.tvn,
                      cone=TG.cone, pull=TG.pull, edge=TG.edge, pry=TG.pry, cv=TG.cv, cfc=_cfc, w=_w, wp=_wp, wa=_wa)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return DEVELOPPEMENTS[c.key](R, c)


# ============================================================================== limites
# (lot DH, étape 4, reliquat 48) un coefficient SAISI : ``B.coef`` (deux décimales au moins, celles de la saisie jusqu'à
# trois — « αcc = 0,975 », « γc = 1,625 » ; deux décimales fixes écrivaient « 0,97 »)
_g = B.coef


def limites_beton(R, mortier=True):
    """Le béton d'appui : fcd (EN 1992-1-1 §3.1.6), fjd = βj·fcd·√(Ac1/Ac0) (EN 1993-1-8 §6.2.5, √(Ac1/Ac0) = k,
    l'homothétie de la diffusion, ``composants.beton_comprime``) ; le mortier : les conditions de βj = 2/3."""
    u = R.u
    piece = "Béton " + str(u.beton) + ("" if R.get("fiss") is None else (" fissuré" if R.fiss else " non fissuré"))
    out = [Limite(piece, "compression", SubFixe("fcd", "a*fck/g", dict(a=_g("αcc", u.a_cc), fck=("fck", R.fck),
                                                                      g=_g("γc", u.gamma_c)), R.fcd, "N/mm²", 2)),
           Limite(piece, "écrasement du joint, k = √(Ac1/Ac0)",
                  SubFixe("fjd", "bj*fcd*k", dict(bj=("βj", R.beta_j), fcd=("fcd", R.fcd), k=("k", R.ratio_c)), R.fjd,
                          "N/mm²", 2))]
    if mortier:
        p = "Mortier tg = " + ES.saisie(u.t_g) + " mm, fg = " + ES.saisie(u.f_g) + " N/mm²"
        if u.t_g > 50:
            out.append(Limite(p, "βj = 2/3 : fg ≥ fck (tg > 50 mm)", SubFixe("fg,min", "fck", dict(fck=("fck", R.fck)), R.fck,
                                                                              "N/mm²", 1)))
        else:
            out.append(Limite(p, "βj = 2/3 : fg ≥ 0,2·fck", SubFixe("fg,min", "0.2*fck", dict(fck=("fck", R.fck)),
                                                                     0.2 * R.fck, "N/mm²", 1)))
        out.append(Limite(p, "βj = 2/3 : tg ≤ 0,2·min(bp ; lp)", SubFixe("tg,max", "0.2*min(bp, lp)",
                                                                       dict(bp=("bp", u.bp_u), lp=("lp", u.lp_u)),
                                                                       0.2 * min(u.bp_u, u.lp_u), "mm", 1)))
    return out


def limites_tiges(R, piece, complet=True):
    """Les tiges : 0,9·fub/γM2 (traction, EC3), αb·fub/γM2 (cisaillement, §6.2.2), fuk/γMs,N (EN 1992-4) ;
    l'adhérence d'une crosse (fbd) ou d'une tige scellée (τRk/γMc)."""
    u = R.u
    g2 = _g("γM2", u.gamma_M2)
    out = [Limite(piece, "traction (EC3)", SubFixe("0,9·fub/γM2", "0.9*fub/g", dict(fub=("fub", R.f_ub), g=g2),
                                                    0.9 * R.f_ub / u.gamma_M2, "N/mm²", 1)),
           Limite(piece, "cisaillement (EC3)", SubFixe("αb·fub/γM2", "ab*fub/g", dict(ab=("αb", R.alpha_b), fub=("fub", R.f_ub),
                                                                                      g=g2), R.alpha_b * R.f_ub / u.gamma_M2,
                                                        "N/mm²", 1))]
    if R.f_yb > 0:
        out.append(Limite(piece, "traction (EN 1992-4)", SubFixe("fuk/γMs,N", "fu/g", dict(fu=("fuk", R.f_ub),
                                                                                           g=_g("γMs,N", R.gamma_Ms_N)),
                                                                 R.f_ub / R.gamma_Ms_N, "N/mm²", 1)))
    if complet and R.get("fbd") is not None:
        fctd = 0.7 * 0.30 * R.fck ** (2.0 / 3.0) / u.gamma_c
        eta2 = 1.0 if R.d_a <= 32 else (132.0 - R.d_a) / 100.0
        out.append(Limite(piece, "adhérence de la crosse (η1 = 0,7)", SubFixe("fbd", "2.25*e1*e2*f",
                                                                             dict(e1=("η1", 0.7), e2=("η2", eta2),
                                                                                  f=("fctd", fctd)), R.fbd, "N/mm²", 2)))
    elif complet and R.get("eta"):
        out.append(Limite(piece, "adhérence (ETA)", SubFixe("τRk/γMc", "t/g", dict(t=("τRk", u.eta_tau), g=_g("γMc", u.gamma_Mc)),
                                                            u.eta_tau / u.gamma_Mc, "N/mm²", 2)))
    return out


def limites(R):
    """« Limites » : la platine et le poteau (fy/γM0), les tiges, les cordons (fu/(βw·γM2), 0,9·fu/γM2), le béton
    d'appui et le mortier."""
    u = R.u
    g0 = _g("γM0", u.gamma_M0)
    out = [Limite(B.designation("Platine", "", u.nuance_pl, R.fy_p, R.fu_p) + ", tp = " + D.fmt(u.tp_u) + " mm", "flexion",
                  SubFixe("fy/γM0", "fy/g", dict(fy=("fy", R.fy_p), g=g0), R.fy_p / u.gamma_M0, "N/mm²", 1)),
           Limite(B.designation("Poteau", R.nom_c, u.nuance_c, R.fy_c, R.fu_c), "compression",
                  SubFixe("fy/γM0", "fy/g", dict(fy=("fy", R.fy_c), g=g0), R.fy_c / u.gamma_M0, "N/mm²", 1))]
    out += limites_tiges(R, "Tiges " + str(u.ancr) + " " + str(u.classe_boulon))
    if u.a_w > 0 and R.cordons["point"] != "—":
        p = "Cordons a = " + D.fmt(u.a_w) + " mm (βw = " + D.fmt(R.bw_w) + ")"
        out += [Limite(p, "méthode directionnelle", SubFixe("fu/(βw·γM2)", "fu/(bw*g)", dict(fu=("fu", R.fu_w),
                                                                                             bw=_g("βw", R.bw_w),
                                                                                             g=_g("γM2", u.gamma_M2)),
                                                            R.cordons["f_eq"], "N/mm²", 1)),
                Limite(p, "contrainte normale", SubFixe("0,9·fu/γM2", "0.9*fu/g", dict(fu=("fu", R.fu_w), g=_g("γM2", u.gamma_M2)),
                                                        R.cordons["f_perp"], "N/mm²", 1))]
    return out + limites_beton(R)
