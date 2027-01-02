# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du PIED DE POTEAU, vérification complète (``moteur.py``), pour la note A3
(contrat : ``acier/note_a3/developpement.py``) ; les tiges et le béton d'ancrage : ``developpement_tiges.py`` ; le
calcul manuel de la platine : ``manuel/developpement.py``.

Les grandeurs sont celles du moteur (``R.MRd1``, ``R.FC_Rd``, ``R.zC``, ``R.rangees``, ``R.plaque``, ``R.cordons``…), chacune
avec sa ligne de calcul, imprimée avant celle qui la reprend (02/01/2027) ; les bandes, les raideurs, la traction des tiges et
les pressions : ``developpement_appui.py``. Ce qui vient d'un ALGORITHME et non d'une formule s'écrit par sa valeur, avec ce
qui l'a produit : le domaine exact du niveau 2, les épaisseurs requises (balayage de tp, c et fy recalculés à chaque
épaisseur), une bande qui n'est qu'en partie en contact sous deux moments.

COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) :

- le niveau 1 (``equilibre.capacite_niveau1``) : la part de chaque rangée tendue, ΣFt, leurs distances à l'axe et λ — tenus
  par Mx,Rd et My,Rd ;
- les distances d'une rangée au poteau et au bord de la platine (``geometrie.classer_tige``, ``moteur.compute``) et le bras
  d'une section au nu — tenus par m, ex, elat, s et Σleff ;
- les cordons (``composants.cordons``) : les coordonnées du point retenu, l'aire des cordons parallèles à l'effort — tenues
  par σn et τ∥ ; leurs aires et leurs inerties en formules fermées — tenues par Aw, Iw,x et Iw,y ;
- Wpl du poteau (``composants.inertie_wpl``) — tenu par Fc,fc,Rd ;
- la rigidité du pied (``composants.rigidite``) : zC,x et Ic — tenus par z, Sj,ini et le seuil."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Limite, Sub, SubFixe, Texte
from acier.assemblages import developpement_briques as B
from . import composants as CP
from . import developpement_appui as AP
from . import developpement_tiges as TG
from . import equilibre as EQ
from .entrees import OUI
from .moteur import TP_MIN, TP_MAX
from acier.assemblages import ed_saisi as ES

kn = TG.kn
SENS = {"x+": (0, 1), "x-": (0, -1), "y+": (1, 0), "y-": (-1, 0)}
# les branches d'``equilibre.capacite_niveau1`` où le côté opposé au moment retient, dans cet ordre
RETIENT = ("tiges à leur résistance", "béton comprimé (une paroi)")


def _dir(R):
    """Les deux directions du niveau 1 (``moteur.compute`` : kx, ky) et leurs moments."""
    u = R.u
    return (("x+" if u.Mx_Ed >= 0 else "x-", "x", u.Mx_Ed), ("y+" if u.My_Ed >= 0 else "y-", "y", u.My_Ed))


def _somme(ids, res):
    """La somme des résistances ``res`` ({tige : (symbole, kN)}) des tiges ``ids``, les égales comptées ensemble : (gabarit, termes)."""
    n = {}
    for i in ids:
        n[res[i]] = n.get(res[i], 0) + 1
    return " + ".join((f"{k}*" if k > 1 else "") + f"F{j}" for j, k in enumerate(n.values())), {f"F{j}": x for j, x in enumerate(n)}


def _bras(R, proj, a):
    """Les distances des rangées de tiges à l'axe du moment : (leur ligne, {distance arrondie : (symbole, valeur)})."""
    z = {round(abs(p), 6): abs(p) for p in sorted(proj, key=abs, reverse=True) if abs(p) > 1e-9}
    if len(z) == 1:                                # les rangées du bord de la grille
        (k, d), w = *z.items(), ("wy", R.u.w_y) if a == "x" else ("wx", R.u.w_x)
        return [AP.ecrit("zt," + a, "w/2", dict(w=w), d)], {k: ("zt," + a, d)}
    dits = {k: (f"z{j},{a}", d) for j, (k, d) in enumerate(z.items(), 1)}
    return [Texte("Distances à l'axe : " + ", ".join(nom + " = " + D.fmt(d) + " mm" for nom, d in dits.values()))], dits


def _opposees(R, proj, zC, a, res):
    """Les tiges du côté opposé à la paroi comprimée, réparties linéairement depuis zC, la plus éloignée à sa résistance
    (``equilibre.capacite_niveau1``) : (lignes, (symbole, ΣFt), (symbole, ΣFt·zt))."""
    groupes = {}                                   # les tiges de même distance et de même résistance font un seul terme
    for i, p in enumerate(proj):
        if p < 0:
            groupes.setdefault((round(-p, 6), res[i]), []).append(i)
    lignes, z = _bras(R, [p for p in proj if p < 0], a)
    groupes = dict(sorted(groupes.items(), key=lambda x: -x[0][0]))
    v, loin, S, M = dict(zC=("zC," + a, zC)), max(z), 0.0, 0.0
    v["z0"] = z[loin]
    plusieurs = len(groupes) > 1
    if plusieurs:
        lignes.append(Texte("Tiges réparties linéairement depuis zC, la plus éloignée à sa résistance"))
    for j, ((d, F), ids) in enumerate(groupes.items(), 1):
        g, w = _somme(ids, res)
        part = 1.0 if d == loin else (zC + z[d][1]) / (zC + z[loin][1])
        T = len(ids) * F[1] * part
        nom = f"T{j},{a}" if plusieurs else "ΣFt," + a
        if plusieurs or len(ids) > 1:
            lignes.append(AP.ecrit(nom, g + ("*(zC + z)/(zC + z0)" if d != loin else ""), dict(v, z=z[d], **w), T, "kN"))
        v[f"T{j}"], v[f"d{j}"], S, M = ((nom, T) if plusieurs or len(ids) > 1 else F), z[d], S + T, M + T * z[d][1] / 1e3
    if plusieurs:
        lignes.append(AP.ecrit("ΣFt," + a, " + ".join(f"T{j}" for j in range(1, len(groupes) + 1)), v, S, "kN"))
    lignes.append(AP.ecrit("ΣFt·zt," + a, " + ".join(f"T{j}*d{j}/1000" for j in range(1, len(groupes) + 1)), v, M, "kNm"))
    return lignes, ("ΣFt," + a, S) if plusieurs else v["T1"], ("ΣFt·zt," + a, M)


def _deux_cotes(R, proj, zC, a, M, res):
    """Les lignes de M,Rd quand les tiges des deux côtés tirent (``equilibre.deux_cotes``) : la traction de chaque rangée, de la
    plus opposée au moment à la plus proche, et leur moment autour de l'axe."""
    T, rangs = EQ.deux_cotes(proj, R.FtRd, -R.u.N_Ed * 1e3), {}
    for i, p in enumerate(proj):
        rangs.setdefault(round(p, 6), []).append(i)
    dits, z = _bras(R, proj, a)
    lignes = [Texte("Arrachement au-delà de ce que retient le côté opposé au moment : les tiges des deux côtés tirent, les plus "
                    "opposées à leur résistance, les autres pour le reste"), *dits]
    v, termes, avant = dict(N=("NEd", R.u.N_Ed)), "", ""
    for j, p in enumerate(sorted(rangs), 1):
        g, w = _somme(rangs[p], res)
        Tj = kn(sum(T[i] for i in rangs[p]))
        if Tj <= 1e-9:
            break
        pleine = Tj >= sum(res[i][1] for i in rangs[p]) - 1e-9
        v[f"T{j}"] = (f"T{j},{a}", Tj)
        lignes.append(AP.ecrit(f"T{j},{a}", g if pleine else "abs(N)" + avant, dict(v, **w), Tj, "kN"))
        avant += f" - T{j}"
        if abs(p) > 1e-9:
            v[f"z{j}"] = z[round(abs(p), 6)]
            termes += (" + " if p < 0 else " - ") + f"T{j}*z{j}/1000"
    g, M_L = termes.strip(" +"), -sum(t * p for t, p in zip(T, proj)) / 1e6
    if abs(M_L - M) <= 1e-9 * max(1.0, M):
        return lignes + [AP.ecrit("M" + a + ",Rd", g, v, M, "kNm")]
    return lignes + [AP.ecrit("M1," + a, g, v, M_L, "kNm"),
                     Texte("sans dépasser le moment quand le côté opposé retient seul l'arrachement (tiges réparties linéairement "
                           "depuis zC) : M" + a + ",Rd = " + D.fmt(M) + " kNm")]


def _niveau1(R, k, a, res):
    """Les lignes de Ma,Rd (a = « x » ou « y ») au modèle de la Table 6.7, direction ``k`` (``equilibre.capacite_niveau1``) ;
    ``res`` : la résistance de chaque tige qui tire (``_troncons``)."""
    nom = "M" + a + ",Rd"
    if k not in R.zC:                              # géométrie refusée : le moteur pose des capacités nulles
        return [Texte("Géométrie non valide : " + nom + " = 0")]
    (nx, ny), zC, FC, N, M, br = SENS[k], R.zC[k], kn(R.FC_Rd[k]), R.u.N_Ed, R.MRd1[k], R.branche1[k]
    proj = [nx * t["x"] + ny * t["y"] for t in R.tiges]
    if br == EQ.DEUX_COTES and M > 0:
        return _deux_cotes(R, proj, zC, a, M, res)
    v = dict(N=("NEd", N), z=("zC," + a, zC), F=("FC,Rd," + a, FC))
    lignes = [Texte("FC,Rd," + a + " = " + D.fmt(FC) + " kN et zC," + a + " = " + D.fmt(zC) + " mm (" + D.renvoi(AP.CLE) + ")")]
    if br == "béton comprimé (deux parois)":
        g = "(2*F - N)*z/1000"
    elif br not in RETIENT:
        return lignes + [Texte(br[0].upper() + br[1:] + " : " + nom + " = 0")]
    elif not any(p < 0 for p in proj):
        g = "N*z/1000"
    else:
        suite, v["S"], v["MT"] = _opposees(R, proj, zC, a, res)
        lignes += suite
        g = "(N + S)*z/1000 + MT"
        if br == RETIENT[1]:
            v["l"] = ("λ" + a, (FC - N) / v["S"][1])
            lignes.append(AP.ecrit("λ" + a, "(F - N)/S", v, v["l"][1], ""))
            g = "F*z/1000 + l*MT"
    return lignes + [AP.ecrit(nom, g, v, M, "kNm")]


def _fc1(R, c):
    u, fin = R.u, D.fin(c, "Pied", "Σ", "limite")
    dirs = [(k, a, M) for k, a, M in _dir(R) if abs(M) > 1e-9]
    if not dirs and u.N_Ed >= 0:
        v = dict(f=("fjd", R.fjd), A=("Aeff", R.A_eff), N=("NEd", u.N_Ed), R=("NRd", kn(R.N_Rd)))
        return D.Developpement(c.key, "Compression seule sur l'aire efficace (" + D.renvoi(AP.CLE) + ")",
                               [AP.ecrit("NRd", "f*A/1000", v, kn(R.N_Rd), "kN"), Sub("Σ", "N/R", dict(N=v["N"], R=v["R"]), c.Ed, "", 3)], fin)
    if not dirs:
        lignes, res = _troncons(R, range(R.n_t))
        g, v = _somme(range(R.n_t), res)
        S = ("ΣFt,Rd", kn(sum(R.FtRd)))
        return D.Developpement(c.key, "Traction seule, reprise par toutes les tiges",
                               lignes + [AP.ecrit(S[0], g, v, S[1], "kN"), Sub("Σ", "abs(N)/S", dict(N=("NEd", u.N_Ed), S=S), c.Ed, "", 3)], fin)
    tirent = {i for k, _a, _M in dirs for i, t in enumerate(R.tiges) if R.branche1.get(k) == EQ.DEUX_COTES
              or R.branche1.get(k) in RETIENT and SENS[k][0] * t["x"] + SENS[k][1] * t["y"] < 0}
    lignes, res = _troncons(R, sorted(tirent))
    vals = {}
    for k, a, M in dirs:
        lignes += _niveau1(R, k, a, res)
        vals["M" + a], vals["R" + a] = ("M" + a + ",Ed", M), ("M" + a + ",Rd", R.MRd1[k])
    if all(R.MRd1[k] > 0 for k, _a, _M in dirs):
        lignes.append(Sub("Σ", " + ".join("abs(M" + a + ")/R" + a for _k, a, _M in dirs), vals, c.Ed, "", 3))
    else:
        lignes.append(Texte("Une capacité nulle est sollicitée : Σ hors échelle"))
    return D.Developpement(c.key, "Résultante comprimée au centre de la bande de la paroi comprimée, tiges opposées ; niveau 1 : "
                           "interaction linéaire des capacités uniaxiales", lignes, fin)


def _fc2(R, c):
    u = R.u
    lignes = [Sub("MEd", "sqrt(Mx**2 + My**2)", dict(Mx=("Mx,Ed", u.Mx_Ed), My=("My,Ed", u.My_Ed)), c.Ed, "kNm"),
              Texte("MRd(φ) : frontière du domaine exact à N donné (bloc fjd sous la zone comprimée, tiges tendues à "
                    "leur résistance), direction φ = " + D.fmt(math.degrees(math.atan2(u.My_Ed, u.Mx_Ed))) + "°")]
    return D.Developpement(c.key, "Niveau 2, en information : borne inférieure du théorème statique", lignes,
                           D.fin(c, "Pied (information)", "MEd", "MRd(φ)"))


def _ncp(R, c):
    return D.Developpement(c.key, "Compression centrée sur l'aire efficace (" + D.renvoi(AP.CLE) + ") : parois élargies de c, découpées "
                           "par la platine", [Sub("NRd", "f*A/1000", dict(f=("fjd", R.fjd), A=("Aeff", R.A_bandes if AP.manuel(R) else R.A_eff)),
                                                  c.Rd, "kN")], D.fin(c, "Béton d'appui", "NEd", "NRd"))


def _bet(R, c):
    dit, ligne = AP.pmax(R, c.Ed)
    return D.Developpement(c.key, "En information : platine rigide sur un lit kc sans traction (" + D.renvoi(AP.CLE) + ")" + dit, [ligne],
                           D.fin(c, "Béton d'appui (information)", "pmax", "fjd"))


def _mrd_console(R, c):
    u = R.u
    return Sub("mRd", "tp**2*fy/(6*g)/1000", dict(tp=("tp", u.tp_u), fy=("fy", R.fy_p), g=("γM0", u.gamma_M0)), c.Rd, "kNm/m")


def _pc(R, c):
    u, dm, nom = R.u, R.dims, R.plaque["ligne"]
    lignes, ou = [_mrd_console(R, c)], "Bande de la platine en console au nu de la paroi comprimée"
    if nom != "—":                                 # « y = +h/2 » : la face la plus sollicitée
        vertical, sens = nom[0] == "y", 1 if "+" in nom else -1
        P, d = (("lp", u.lp_u), ("h", dm["h"])) if vertical else (("bp", u.bp_u), ("b", dm["b"]))
        n, e = (0, sens) if vertical else (sens, 0), min((P[1] - d[1]) / 2, R.c)
        bande = [AP.ecrit("e", "min((P - d)/2, c)", dict(P=P, d=d, c=("c", R.c)), e),
                 *AP.console(R, e, n[0] * d[1] / 2, n[1] * d[1] / 2, *n, c.Ed, dits={nom[0]: ("d/2", dict(d=d))})]
        lignes = (bande if bande[-1].template else AP.debord(R, *n, d[1] / 2, c.Ed)) + lignes
        ou += ", " + nom + " : mEd = ∫p·s dA/l, pression de la répartition élastique (" + D.renvoi(AP.CLE) + ")"
    return D.Developpement(c.key, ou + " ; contrôle élastique", lignes, D.fin(c, "Platine comprimée", "mEd", "mRd"))


def _pire_tige(R):
    """La tige qui gouverne la platine tendue (``moteur.compute`` : T/FT,Rd le plus grand)."""
    pire = None
    for t in R.tiges:
        if t["T"] > 1e-9 and (pire is None or t["T"] / max(t["FT_Rd"], 1e-9) > pire[0]):
            pire = (t["T"] / max(t["FT_Rd"], 1e-9), t)
    return pire[1] if pire else None


def _geo(R, rg, q=""):
    """Les distances d'une rangée de la grille (``geometrie.classer_tige``, ``moteur.compute``), ce que ``longueurs`` en lit : (lignes,
    termes, [(nombre de tiges égales, gabarits de elat, de s et de Σs)], plafond, charnière droite)."""
    u, dm, axe = R.u, R.dims, rg["cle"][0]
    le_long, P, L, w, n = ("x", "lp", "bp", ("wx", u.w_x), u.n_ax) if axe == "y" else ("y", "bp", "lp", ("wy", u.w_y), u.n_ay)
    dans = rg["classe"] == "int" and R.forme == "I"
    paroi = "tw" if dans else "h" if axe == "y" else "b"
    v = {k: (k, x) for k, x in dict(bp=u.bp_u, lp=u.lp_u, a=u.a_w, b=dm["b"], h=dm["h"], tw=dm.get("tw"), tf=dm.get("tf")).items()}
    v.update(p=("|" + axe + "|", abs(R.tiges[rg["idx"][0]][axe])), w=w)
    lignes, groupes, par = [], [], {}

    def pose(nom, i, gabarit, res):
        lignes.append(AP.ecrit(nom + q, gabarit, v, res))
        v[i] = (nom + q, res)
    pose("m", "m", "p - " + paroi + "/2" + AP.CORDON, rg["m"])
    pose("ex", "ex", P + "/2 - p", rg["e_x"])
    for i, t in zip(rg["idx"], rg["liste"]):
        par.setdefault((round(t["e_lat"], 6), t["s_deux"] != CP.INF), []).append((i, t))
    s = min(t["s_min"] for t in rg["liste"])
    if s != CP.INF and n == 2:
        v["s"] = w                                 # deux tiges : leur entraxe est celui de la grille
    elif s != CP.INF:
        pose("s", "s", "w/" + str(int(n) - 1), s)
    for j, ids in enumerate(par.values(), 1):
        (i, t), k = ids[0], str(j) if len(par) > 1 else ""
        v["c" + k] = ("|" + le_long + k + "|", abs(R.tiges[i][le_long]))
        pose("elat" + ("," + k if k else ""), "e" + k, L + "/2 - c" + k, max(t["e_lat"], 0.0))
        groupes.append((len(ids), "e" + k, "s" if t["s_min"] != CP.INF else "", "s" if t["s_deux"] != CP.INF else ""))
    plafond = {"coin": ("b" if axe == "y" else "h") + "/4", "lat": "(tf + 4*m)/2"}.get(rg["classe"], "")
    return lignes, v, groupes, plafond, "" if dans else L + "/2"


def longueurs(geo, rg, q=""):
    """Les longueurs efficaces d'une rangée (``composants.tstub_rangee`` : tige par tige, circulaires et non circulaires, plafonnées ; la
    charnière droite de la rangée) jusqu'à Σleff,1, après les distances ``geo`` qu'elles emploient : (lignes, termes) ; ``q`` : le
    suffixe des symboles."""
    lignes, v, groupes, plafond, droite = geo
    cp, nc = [], []
    for n, e, s, d in groupes:
        a = ["pi*m"] + ["pi*m/2 + " + s + "/2"] * bool(s) + ["pi*m/2 + " + e]
        b = ["2*m + 0.625*ex", e + "/2 + m + 0.3125*ex"] + [s + "/4 + m + 0.3125*ex"] * bool(s)
        if d:                                      # tige du milieu : la moitié de chaque entraxe
            a, b = a + [d if d == s else d + "/2"], b + [d + ("/2" if d == s else "/4")]
        for somme, x in ((cp, a), (nc, b)):
            somme.append((f"{n}*" if n > 1 else "") + "min(" + ", ".join(x + [plafond] * bool(plafond)) + ")")
    v = dict(v, cp=("Σleff,cp" + q, rg["leff_cp"]), nc=("Σleff,nc" + q, rg["leff_nc"]), l1=("Σleff,1" + q, rg["leff1"]))
    nc = " + ".join(nc)
    return lignes + [AP.ecrit("Σleff,cp" + q, " + ".join(cp), v, rg["leff_cp"]),
                     AP.ecrit("Σleff,nc" + q, "min(" + nc + ", " + droite + ")" if droite else nc, v, rg["leff_nc"]),
                     AP.ecrit("Σleff,1" + q, "min(cp, nc)", v, rg["leff1"])], v


def troncon(R, geo, rg, q=""):
    """Les lignes du tronçon en T d'une rangée (``composants.tstub_rangee``) : ses longueurs, ses modes, la résistance d'UNE tige.
    Rend (lignes, symbole de cette résistance)."""
    u, n = R.u, rg["n"]
    lignes, v = longueurs(geo, rg, q)
    v.update(tp=("tp", u.tp_u), fy=("fy", R.fy_p), g=("γM0", u.gamma_M0), As=("As", R.As), F3=("Ft,anc", kn(R.Ft_anc)))

    def pose(nom, i, gabarit, res, unit="kN"):
        lignes.append(AP.ecrit(nom + q, gabarit, v, res, unit))
        v[i] = (nom + q, res)
    pose("Mpl,1", "M1", "0.25*l1*tp**2*fy/g/1e6", rg["Mpl1"] / 1e6, "kNm")
    if rg["leff1"] > 0:
        pose("Lb*", "Lb", "8.8*m**3*As/(l1*tp**3)", rg["Lb_star"], "mm")
    lignes.append(Texte("Lb = " + D.fmt(rg["Lb"]) + " mm (" + D.renvoi(AP.CLE) + ") " + (
        "≤ Lb*" + q + " : effet de levier" if rg["levier"] else "≤ Lb*" + q + ", mais effet de levier non compté : sa force s'ajouterait à la "
        "traction des ancrages" if rg["levier_exclu"] else "> Lb*" + q + " : pas d'effet de levier, mode 1-2")))
    if n > 1:
        pose("FT,3", "F3", str(n) + "*F3", rg["FT3"] / 1e3)
    if rg["levier"]:
        pose("FT,1", "F1", "4*M1*1000/m", rg["FT1"] / 1e3)
        pose("Mpl,2", "M2", "0.25*nc*tp**2*fy/g/1e6", rg["Mpl2"] / 1e6, "kNm")
        pose("nT", "nT", "min(ex, 1.25*m)", rg["n_lev"], "mm")
        pose("FT,2", "F2", "(2*M2*1000 + nT*F3)/(m + nT)", rg["FT2"] / 1e3)
    else:
        pose("FT,1-2", "F1", "2*M1*1000/m", rg["FT1"] / 1e3)
    pose("FT,Rd", "F", "min(F1, F2, F3)" if rg["levier"] else "min(F1, F3)", rg["FT_Rd"] / 1e3)
    if n > 1:
        pose("FT,Rd,tige", "F", "F/" + str(n), rg["FT_tige"] / 1e3)
    return lignes, v["F"][0]


def ancrage(R):
    """Ft,anc, la résistance d'une tige à l'acier (et à l'adhérence) : reprise de son chapitre, ou calculée."""
    return [B.reprise("Ft,anc", kn(R.Ft_anc), "kN", "ta")] if R.ck["ta"].active else TG.acier(R, not AP.manuel(R))


def _dite(R, rg):
    """La rangée, comme la ligne « où » la nomme."""
    t, axe = R.tiges[rg["idx"][0]], rg["cle"][0]
    return (axe + " = " + ES.saisie(t[axe], 0) + " mm (" + str(rg["n"]) + " tige" + ("s, " if rg["n"] > 1 else ", ")
            + {"coin": "au-delà de l'about d'aile : longueur plafonnée, modèle d'ingénieur", "lat": "latérale : longueur plafonnée, "
               "modèle d'ingénieur", "int": "entre les ailes"}.get(rg["classe"], "extérieure à l'aile") + ")")


def _troncons(R, idx):
    """La résistance de chacune des tiges ``idx`` au tronçon en T de sa rangée : reprise de « Platine tendue » pour la sienne, écrite
    une fois pour les autres, deux rangées égales n'en faisant qu'une. Rend (lignes, {tige : (symbole, kN)})."""
    def cle(rg):
        return (rg["classe"], rg["cle"][0], rg["n"], *(round(rg[k], 6) for k in ("m", "e_x", "leff_cp", "leff_nc", "FT_tige")))
    pire = _pire_tige(R) if R.ck["pt"].active else None
    suffixes, ecrits = {cle(r): "" for r in R.rangees if pire and r["cle"] == pire["rangee"]}, set()
    lignes, res, par, acier = [], {}, {i: r for r in R.rangees for i in r["idx"]}, ancrage(R)
    for i in idx:
        rg, k = par[i], cle(par[i])
        neuve = k not in suffixes
        if neuve:
            suffixes[k] = "," + str(len(suffixes) + 1) if suffixes else ""
        res[i] = (("FT,Rd,tige" if rg["n"] > 1 else "FT,Rd") + suffixes[k], kn(rg["FT_tige"]))
        if k in ecrits:
            continue
        ecrits.add(k)
        if not neuve:
            lignes.append(B.reprise(*res[i], "kN", "pt"))
            continue
        lignes += [*acier, Texte("Tronçon en T, rangée " + _dite(R, rg)), *troncon(R, _geo(R, rg, suffixes[k]), rg, suffixes[k])[0]]
        acier = []                                 # Ft,anc : une fois
    return lignes, res


def _pt(R, c):
    t = _pire_tige(R)
    rg = next(r for r in R.rangees if r["cle"] == t["rangee"])
    lignes, sym = troncon(R, _geo(R, rg), rg)
    return D.Developpement(c.key, "Tige la plus sollicitée " + AP.noms(R, [t]) + ", sa traction T (" + D.renvoi(AP.CLE) + ") ; sa rangée : "
                           + _dite(R, rg), ancrage(R) + lignes, D.fin(c, "Tige la plus sollicitée", "T", sym))


def section(R, s, bras, plat=None):
    """Une section au nu (``composants.section_au_nu``, les deux modes) sous les tractions ``bras`` ([(nombre, (symbole, T), (symbole,
    m))]) : le moment, la largeur — la face et la diffusion à 45°, bornée par ``plat`` — et, au critère plastique, Mpl."""
    nom, v, par = "b" if AP.manuel(R) else "bs", dict(bp=("bp", R.u.bp_u), lp=("lp", R.u.lp_u), L=("L", s["L"])), {}
    for j, (n, T, m) in enumerate(bras):           # les tiges de même bras ensemble
        v[f"T{j}"] = T
        par.setdefault(m, []).append((f"{n}*" if n > 1 else "") + f"T{j}")
    termes, larges = [], [f"m{j}" for j in range(len(par))]
    for mj, (m, T) in zip(larges, par.items()):
        v[mj] = m
        termes.append(("(" + " + ".join(T) + ")" if len(T) > 1 else T[0]) + "*" + mj + "/1000")
    larges = larges[0] if len(larges) == 1 else "max(" + ", ".join(larges) + ")"
    plat = plat or ("bp" if abs(s["n"][1]) > 0.5 else "lp")
    v.update(b=(nom, s["b"]), tp=("tp", R.u.tp_u), fy=("fy", R.fy_p), g=("γM0", R.u.gamma_M0))
    return [AP.ecrit("M", " + ".join(termes), v, s["M"], "kNm"), AP.ecrit(nom, "min(" + plat + ", L + 2*" + larges + ")", v, s["b"])] + (
        [] if R.get("elastique") else [AP.ecrit("Mpl", "0.25*b*tp**2*fy/g/1e6", v, s["Mpl"], "kNm")])


def _pts(R, c):
    u, s, dm = R.u, R.pire_section, R.dims
    (axe, d, cote), groupes = (("y", "h", "b") if abs(s["n"][1]) > 0.5 else ("x", "b", "h")), {}
    for k, m in zip(s["idx"], s["m"]):             # les tiges de même effort et de même bras font un seul terme
        groupes.setdefault((round(R.tiges[k]["T"], 9), round(m, 9)), []).append((R.tiges[k], m))
    bras, lignes, dits, noms_m, seul = [], [], [], {}, len({m for _T, m in groupes}) == 1
    for j, ts in enumerate(groupes.values(), 1):
        (t, m), q = ts[0], str(j) if len(groupes) > 1 else ""
        if round(m, 9) not in noms_m:
            k = "" if seul else q
            noms_m[round(m, 9)] = ("m" + k, m)
            lignes.append(AP.ecrit("m" + k, "p - d/2" + AP.CORDON, dict(p=("|" + axe + k + "|", abs(t[axe])), d=(d, dm[d]), a=("a", u.a_w)), m))
        bras.append((len(ts), ("T" + q, t["T"]), noms_m[round(m, 9)]))
        dits.append("T" + q + " = " + D.fmt(t["T"]) + " kN en " + AP.noms(R, [x for x, _m in ts]))
    ou = ("Face " + s["nom"] + ", les tiges tendues au-delà (" + D.renvoi(AP.CLE) + ") : " + " ; ".join(dits) + " ; L = " + cote + " = "
          + D.fmt(s["L"]) + " mm, diffusion à 45°")
    return D.Developpement(c.key, ou, lignes + section(R, s, bras), D.fin(c, "Section au nu du poteau", "M", "Mpl"))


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
    dit, efforts = AP.aile(R)
    return D.Developpement(c.key, "Aile ou paroi comprimée du poteau, par analogie avec §6.2.6.7" + dit, efforts + lignes,
                           D.fin(c, "Poteau", "Fc,Ed", "Fc,fc,Rd"))


def _cordons(R):
    """Le groupe de cordons (``composants.cordons``) : (ses aires et ses inerties, leurs termes et le point retenu, ce qu'en dit la ligne
    « où », cordon vertical ou non)."""
    u, dm, w = R.u, R.dims, R.cordons
    profil, vertical = R.forme == "I", w["point"] in ("âme (extrémité)", "paroi latérale (coin)")
    horiz, vert = ("4*b - 2*tw", "h - 2*tf") if profil else ("2*b", "h")
    g = ("b*h**2/2 + 2*(b - tw)*(h/2 - tf)**2 + (h - 2*tf)**3/6", "(2*b**3 - tw**3)/6 + (h - 2*tf)*tw**2/2") if profil else \
        ("b*h**2/2 + h**3/6", "b**3/6 + h*b**2/2")
    fx, fy = ("tw/2", "h/2 - tf") if vertical and profil else ("b/2", "h/2")
    v = {k: (k, x) for k, x in dict(a=u.a_w, b=dm["b"], h=dm["h"], tw=dm.get("tw"), tf=dm.get("tf")).items()}
    nus = {k: x for k, (_k, x) in v.items()}
    x, y, aire = D.evaluer(fx, nus), D.evaluer(fy, nus), "2*(" + vert + ")" if vertical else horiz
    v.update(A=("Aw", w["A"]), Ix=("Iw,x", w["Ix"]), Iy=("Iw,y", w["Iy"]), Ip=("Iw,p", w["Ip"]), x=("x", x), y=("y", y),
             Av=("Aw,v" if vertical else "Aw,h", u.a_w * D.evaluer(aire, nus)))
    lignes = [AP.ecrit("Aw", "a*(" + horiz + " + 2*(" + vert + "))", v, w["A"], "mm²"), AP.ecrit("Iw,x", "a*(" + g[0] + ")", v, w["Ix"], "mm⁴"),
              AP.ecrit("Iw,y", "a*(" + g[1] + ")", v, w["Iy"], "mm⁴"), AP.ecrit(v["Av"][0], "a*" + ("" if vertical else "(") + aire
                                                                            + ("" if vertical else ")"), v, v["Av"][1], "mm²")]
    if abs(u.T_Ed) > 1e-12:
        lignes.append(AP.ecrit("Iw,p", "Ix + Iy", v, w["Ip"], "mm⁴"))
    lit = [f.replace("*", "·").replace("-", "−") for f in (fx, fy)]
    return lignes, v, w["point"] + " (x = " + lit[0] + " = " + D.fmt(x) + " mm, y = " + lit[1] + " = " + D.fmt(y) + " mm)", vertical


def _sans_cordons(R, c, quoi, ed, rd):
    """Les cordons ne sont pas calculés (géométrie refusée) : le moteur pose des contraintes nulles."""
    return D.Developpement(c.key, "Cordons poteau / platine", [Texte("Géométrie non valide : cordons non calculés")],
                           D.fin(c, quoi, ed, rd))


def _w(R, c):
    u, w, rd = R.u, R.cordons, "(fu/(βw·γM2))"
    if w["point"] == "—":
        return _sans_cordons(R, c, "Cordons", "σeq", rd)
    lignes, v, point, vertical = _cordons(R)
    v.update(N=("NEd", u.N_Ed), Mx=("Mx,Ed", u.Mx_Ed), My=("My,Ed", u.My_Ed), T=("TEd", u.T_Ed), s=("σn", w["sig_n"]), t=("τ∥", w["tau_par"]),
             V=("Vy,Ed", u.Vy_Ed) if vertical else ("Vx,Ed", u.Vx_Ed))
    tors = abs(u.T_Ed) > 1e-12
    flexion = "abs(Mx)*1e6*y/Ix + abs(My)*1e6*x/Iy"
    lignes += [AP.ecrit("σn", "max(0, " + flexion + " - N*1000/A)" if R.appui_direct else "abs(N)*1000/A + " + flexion
                        + (" + abs(T)*1e6*" + ("y" if vertical else "x") + "/Ip" if tors else ""), v, w["sig_n"], "N/mm²"),
               AP.ecrit("τ∥", "abs(V)*1000/Av" + (" + abs(T)*1e6*" + ("x" if vertical else "y") + "/Ip" if tors else ""), v, w["tau_par"], "N/mm²"),
               AP.ecrit("σeq", "sqrt(2*s**2 + 3*t**2)", v, w["s_eq"], "N/mm²")]
    return D.Developpement(c.key, "Cordons d'angle a = " + D.fmt(u.a_w) + " mm en ligne, point le plus sollicité : " + point + " ; σ⊥ = τ⊥ = σn/√2"
                           + (" ; appui direct : la compression passe par le contact" if R.appui_direct else ""), lignes, D.fin(c, "Cordons", "σeq", rd))


def _wp(R, c):
    w = R.cordons
    if w["point"] == "—":
        return _sans_cordons(R, c, "Cordons", "σ⊥", "(0,9·fu/γM2)")
    return D.Developpement(c.key, "Cordons, même point : la contrainte normale seule",
                           [B.reprise("σn", w["sig_n"], "N/mm²", "w"), Sub("σ⊥", "s/sqrt(2)", dict(s=("σn", w["sig_n"])), w["s_perp"], "N/mm²")],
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
    diffusion = Sub("k", "max(1, min(3, bc/bp, lc/lp, 1 + hc/max(bp, lp)))", dict(bc=("bc", u.bc_u), bp=("bp", u.bp_u), lc=("lc", u.lc_u),
                                                                                 lp=("lp", u.lp_u), hc=("hc", u.hc_u)), R.ratio_c)
    out = [Limite(piece, "compression", SubFixe("fcd", "a*fck/g", dict(a=_g("αcc", u.a_cc), fck=("fck", R.fck),
                                                                      g=_g("γc", u.gamma_c)), R.fcd, "N/mm²", 2)),
           Limite(piece, "diffusion, k = √(Ac1/Ac0)", diffusion),
           Limite(piece, "écrasement du joint",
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
           Limite(piece, "cisaillement (EC3)", SubFixe("αb·fub/γM2", "(0.44 - 0.0003*fy)*fub/g",
                                                              dict(fy=("fyb", R.f_yb), fub=("fub", R.f_ub), g=g2),
                                                              R.alpha_b * R.f_ub / u.gamma_M2, "N/mm²", 1))]
    if R.f_yb > 0:
        out.append(Limite(piece, "traction (EN 1992-4)", SubFixe("fuk/γMs,N", "fu/max(1.4, 1.2*fu/fy)",
                                                                 dict(fu=("fuk", R.f_ub), fy=("fyk", R.f_yb)),
                                                                 R.f_ub / R.gamma_Ms_N, "N/mm²", 1)))
    if complet and R.get("fbd") is not None:
        eta2 = 1.0 if R.d_a <= 32 else (132.0 - R.d_a) / 100.0
        out.append(Limite(piece, "adhérence de la crosse", SubFixe("fbd", "2.25*e1*e2*0.21*f**(2/3)/g",
                                                                  dict(e1=("η1", 0.7), e2=("η2", eta2), f=("fck", R.fck),
                                                                       g=_g("γc", u.gamma_c)), R.fbd, "N/mm²", 2)))
    elif complet and R.get("eta"):
        out.append(Limite(piece, "adhérence (ETA)", SubFixe("τRk/γMc", "t/g", dict(t=("τRk", u.eta_tau), g=_g("γMc", u.gamma_Mc)),
                                                            u.eta_tau / u.gamma_Mc, "N/mm²", 2)))
    return out


def informations(R):
    """« Rigidité du pied » : Sj,ini et le seuil que la conclusion compare (``composants.rigidite`` ; ``moteur`` : la rangée du côté −y)."""
    u, rig = R.u, R.get("rig")
    if not rig:
        return []
    rg = next((r for r in R.rangees if r["cle"].startswith("y-")), R.rangees[0])
    pire, lev, profil = _pire_tige(R) if R.ck["pt"].active else None, rg["levier"], R.forme == "I"
    if pire and pire["rangee"] == rg["cle"]:
        lignes = [Texte("m = " + D.fmt(rg["m"]) + " mm et Σleff,1 = " + D.fmt(rg["leff1"]) + " mm (" + D.renvoi("pt") + ")")]
    else:
        lignes = longueurs(_geo(R, rg), rg)[0]
    bande = AP.bandes(R)
    zC = next((s for s in bande[0] if s.nom == "zC,x"), None)
    v = dict(bande[1], At=("At", R.A_tstub), Ecm=("Ecm", R.E_cm), E=("E", CP.E_ACIER), l=("Σleff,1", rg["leff1"]), tp=("tp", u.tp_u), m=("m", rg["m"]),
             As=("As", R.As), Lb=("Lb", R.Lb), zC=("zC,x", R.zC["x+"]), y=("|y|", rig["z"] - R.zC["x+"]), z=("z", rig["z"]), k13=("k13", rig["k13"]),
             k15=("k15", rig["k15"]), k16=("k16", rig["k16"]), I=("Ic", R.I_c / 1e4), Lc=("Lc", u.L_c))
    return [("rigidite", "Rigidité du pied", "EC3 §5.2.2.5, §6.3.4", _dite(R, rg), lignes + [
        B.reprise("zC,x", R.zC["x+"], "mm", AP.CLE) if zC else AP.ecrit("zC,x", "min(lp/2, h/2 + c) - hC/2", v, R.zC["x+"]),
        AP.ecrit("z", "zC + y", v, rig["z"]), AP.ecrit("k13", "Ecm*sqrt(At)/(1.275*E)", v, rig["k13"]),
        AP.ecrit("k15", ("0.85" if lev else "0.425") + "*l*tp**3/m**3", v, rig["k15"]),
        AP.ecrit("k16", ("0.8*" if lev else "") + str(rg["n"]) + "*As/Lb", v, rig["k16"]),
        AP.ecrit("Sj,ini", "E*z**2/(1/k13 + 1/k15 + 1/k16)/1e9", v, rig["Sj"] / 1e9, "MNm/rad"),
        AP.ecrit("Ic", "(b*h**3 - (b - tw)*(h - 2*t)**3)/12/1e4" if profil else "(b*h**3 - (b - 2*t)*(h - 2*t)**3)/12/1e4", v, R.I_c / 1e4, "cm⁴"),
        AP.ecrit("Seuil rigide", ("48" if u.contrev == OUI else "30") + "*E*I/Lc/1e5", v, rig["seuil"] / 1e9, "MNm/rad")])]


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
