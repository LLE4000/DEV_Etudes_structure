# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du CALCUL MANUEL de la platine (``manuel/moteur.py``) pour la note A3
(contrat : ``acier/note_a3/developpement.py``). Les briques communes avec la vérification complète — le tronçon en T
d'un boulon, les épaisseurs requises, l'appui, les limites — sont celles de ``platine_beton/developpement.py`` ; l'acier
des boulons (en information) : ``developpement_tiges.py``.

Les grandeurs sont celles du moteur (``R.pire_tige``, ``R.pire_section``, ``R.console``, ``R.pire_appui``,
``R.plaque``…), chacune avec sa ligne de calcul, imprimée avant celle qui la reprend (02/01/2027) ; l'appui et la traction des
boulons : ``developpement_appui.py``. Par leur valeur, avec ce qui les a produites : la longueur d'une console (le partage de la
pression entre les parois), les arcs entre boulons d'une couronne, les épaisseurs requises (balayage de tp).

COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) : les distances d'un
boulon à son appui, au bord de la platine et à ses voisins, et la direction qui les porte — tenues par m, ex, elat, s, e1, e2,
p1 et p2 ; la largeur de plaque de la face d'une section (bp ou lp selon son orientation) — tenue par b ; le moment ΣT·m d'une
section ou d'une bande — tenu par σ ; la contrainte σ et τ d'une section (``_sigma_vm``) — tenues par σVM."""
import math

from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Limite, SubFixe
from acier.assemblages import developpement_briques as B
from .. import developpement as PC
from .. import developpement_appui as AP
from .. import developpement_tiges as TG
from .. import composants as CP
from .. import geometrie as GE
from . import console as CS


def _termes(R, *ts):
    """Les termes communs des distances : la platine, le cordon, et les coordonnées des boulons ``ts``, à leur numéro."""
    v = dict(bp=("bp", R.u.bp_u), lp=("lp", R.u.lp_u), a=("a", R.u.a_w), d0=("d0", R.d0))
    for k, t in enumerate(ts):
        v.update({a + str(k): (a + str(t["i"] + 1), t[a]) for a in "xy"})
    return v


def _geo(R, t):
    """Les distances d'un boulon à son appui le plus proche, au bord de la platine et à son voisin (``moteur.compute``), ce que
    ``PC.longueurs`` en lit, et ce que la ligne « où » dit de l'appui."""
    a, lignes = t["appui"], []
    (nx, ny), L = (a["nx"], a["ny"]), a["L"]
    proche = min((o for o in R.tiges if o is not t), key=lambda o: math.hypot(t["x"] - o["x"], t["y"] - o["y"]), default=t)
    v = _termes(R, t, proche)
    v.update(x=v["x0"], y=v["y0"], L=("L", L), ux=("ux", nx), uy=("uy", ny))

    def pose(nom, i, gabarit, res, unit="mm"):
        lignes.append(AP.ecrit(nom, gabarit, v, res, unit))
        v[i] = (nom, res)
    dit = a["face"]
    if t["coin"] or t["cercle"]:                   # jusqu'à l'angle d'un rectangle, ou jusqu'au cercle d'un rond
        cx, cy = (a["px"] - L / 2 * nx, a["py"] - L / 2 * ny) if t["cercle"] else (a["px"], a["py"])
        q = "c" if t["cercle"] else "a"
        v.update(cx=("x" + q, cx), cy=("y" + q, cy))
        pose("d", "d", "sqrt((x - cx)**2 + (y - cy)**2)" + (" - L/2" if t["cercle"] else ""), a["d"])
        pose("m", "m", "d" + AP.CORDON, t["m"])
        dit += " (" + ("centre" if t["cercle"] else "angle") + " en " + AP.point(cx, cy) + (", L = D = " + D.fmt(L) + " mm" if t["cercle"] else "") + ")"
        if min(abs(nx), abs(ny)) > 1e-12:
            rayon = "d + L/2" if t["cercle"] else "d"
            for k, n in (("x", nx), ("y", ny)):
                pose("u" + k, "u" + k, "(" + k + " - c" + k + ")/" + ("(" + rayon + ")" if t["cercle"] else rayon), n, "")
    else:
        k = "x" if abs(nx) > 0.5 else "y"
        v["f"] = (k + "f", a["p" + k])
        pose("m", "m", "abs(" + k + " - f)" + AP.CORDON, t["m"])
        dit += " (" + k + "f = " + D.fmt(a["p" + k]) + " mm, L = " + D.fmt(L) + " mm)"
    pose("ex", "ex", AP.sortie(R.u, v, nx, ny)[1], t["e_perp"])
    pose("elat", "el", min(AP.sortie(R.u, v, -ny, nx, "uy", "ux"), AP.sortie(R.u, v, ny, -nx, "uy", "ux"))[1], max(t["e_lat"], 0.0))
    if proche is not t:
        droit = next((k for k, o in (("x", "y"), ("y", "x")) if abs(t[o] - proche[o]) < 1e-9), None)
        pose("s", "s", "abs(" + droit + "0 - " + droit + "1)" if droit else "sqrt((x0 - x1)**2 + (y0 - y1)**2)", t["s_min"])
    if t["s_deux"] != CP.INF and t["cercle"]:
        lignes.append(D.Texte("Σs = " + D.fmt(t["s_deux"]) + " mm : les arcs jusqu'aux deux boulons voisins, au bord de la platine (cône autour du rond)"))
        v["d2"] = ("Σs", t["s_deux"])
    elif t["s_deux"] != CP.INF:                    # le voisin de part et d'autre, le long de la face
        k = "y" if abs(nx) > 0.5 else "x"
        rangee = sorted((o for o in R.tiges if not o["coin"] and o["appui"]["face"] == a["face"]
                         and abs(nx * (o["x"] - t["x"]) + ny * (o["y"] - t["y"])) < R.d0), key=lambda o: o[k])
        i = next(i for i, o in enumerate(rangee) if o is t)
        v.update(g0=(k + str(rangee[i - 1]["i"] + 1), rangee[i - 1][k]), g1=(k + str(rangee[i + 1]["i"] + 1), rangee[i + 1][k]))
        pose("Σs", "d2", "abs(g0 - g1)", t["s_deux"])
    groupes = [(1, "el", "s" if proche is not t else "", "d2" if t["s_deux"] != CP.INF else "")]
    return (lignes, v, groupes, "m" if t["coin"] else "L/2 + m", ""), dit


def _von_mises(v, b, sig, tau, svm):
    """σ, τ et σVM d'une bande de largeur ``b`` (un gabarit) sous l'effort T et le moment M de ``v``."""
    v = dict(v, s=("σ", sig), t=("τ", tau))
    return [AP.ecrit("σ", "6*M*1e6/(" + b + "*tp**2)", v, sig, "N/mm²"), AP.ecrit("τ", "T*1000/(" + b + "*tp)", v, tau, "N/mm²"),
            AP.ecrit("σVM", "sqrt(s**2 + 3*t**2)", v, svm, "N/mm²")]


def _ptl(R, c):
    u, t = R.u, R.pire_tige
    (geo, dit), rg = _geo(R, t), t["ts"]
    ou = "Boulon " + str(t["i"] + 1) + ", sa traction T (" + D.renvoi(AP.CLE) + "), contre son appui le plus proche : " + dit
    if R.elastique:
        lignes, v = PC.longueurs(geo, rg)
        v.update(T=("T", t["T"]), tp=("tp", u.tp_u), M=("M", t["T"] * t["m"] / 1e3))
        lignes += [AP.ecrit("M", "T*m/1000", v, v["M"][1], "kNm"), *_von_mises(v, "2*l1", t["sig"], t["tau"], t["svm"])]
        return D.Developpement(c.key, ou + " ; bande de 2·Σleff,1 (charnière du tronçon en T)", lignes,
                               D.fin(c, "Boulon le plus sollicité", "σVM", "(fy/γM0)"))
    lignes, sym = PC.troncon(R, geo, rg)
    return D.Developpement(c.key, ou, PC.ancrage(R) + lignes, D.fin(c, "Boulon le plus sollicité", "T", sym))


def _pts(R, c):
    u, s = R.u, R.pire_section
    ts, bras, lignes, noms = [R.tiges[i] for i in s["idx"]], [], [], {}
    if s.get("n") is not None:                     # une face : bras perpendiculaire
        k = "x" if abs(s["n"][0]) > 0.5 else "y"
        f = s["p0"][0 if k == "x" else 1]
        dit = " (" + k + "f = " + D.fmt(f) + " mm), L = " + D.fmt(s["L"]) + " mm"
    else:                                          # la tangente d'un rond, devant un seul boulon
        (geo, _v, _g, _p, _d), dit = _geo(R, ts[0])
        lignes, dit = geo[:2], " : " + dit
    for t, m in zip(ts, s["m"]):
        i, cle = str(t["i"] + 1), round(m, 6)
        if cle not in noms:
            noms[cle] = ("m" + (i if len({round(x, 6) for x in s["m"]}) > 1 else ""), m)
            if not lignes or s.get("n") is not None:
                lignes.append(AP.ecrit(noms[cle][0], "abs(p - f)" + AP.CORDON, dict(_termes(R), p=(k + i, t[k]), f=(k + "f", f)), m))
        bras.append((1, ("T" + i, t["T"]), noms[cle]))
    lignes += PC.section(R, s, bras, None if s.get("n") is not None else "bp, lp")
    ou = ("« " + s["nom"] + " »" + dit + " ; boulon" + ("s " if len(ts) > 1 else " ") + AP.noms(R, ts) + " devant elle, "
          + ("leurs tractions" if len(ts) > 1 else "sa traction")
          + " T (" + D.renvoi(AP.CLE) + "), diffusion à 45°")
    if not R.elastique:
        return D.Developpement(c.key, ou, lignes, D.fin(c, "Section au nu", "M", "Mpl"))
    sig, tau = 6.0 * s["M"] * 1e6 / (s["b"] * u.tp_u ** 2), s["V"] * 1e3 / (s["b"] * u.tp_u)
    v = {f"T{j}": T for j, (_n, T, _m) in enumerate(bras)}
    if len(bras) > 1:
        lignes.append(AP.ecrit("ΣT", " + ".join(v), v, s["V"], "kN"))
    v = dict(M=("M", s["M"]), b=("b", s["b"]), tp=("tp", u.tp_u), T=("ΣT", s["V"]) if len(bras) > 1 else bras[0][1])
    return D.Developpement(c.key, ou, lignes + _von_mises(v, "b", sig, tau, s["svm"]), D.fin(c, "Section au nu", "σVM", "(fy/γM0)"))


def _pc(R, c):
    k = R.console
    e = k["L"] if R.plein else 0.0                 # la longueur portée par l'aire d'appui, depuis la face
    for a, b in sorted(x for r in R.A_bandes_rects for x in [CS._segment_rayon(k["ox"], k["oy"], k["nx"], k["ny"], GE.rect(*r))] if x):
        e = max(e, min(b, k["L"])) if a <= e + 1e-6 else e
    rond = next((r["R"] for r in R.sources if r["nom"] == k["nom"] and r["kind"] == "cercle"), 0.0)
    ou = ("Console au nu de « " + k["nom"] + " » " + AP.point(k["ox"], k["oy"]) + ", L = " + D.fmt(k["L"]) + " mm jusqu'au bord de la "
          "platine ou au partage avec la paroi voisine"
          + (", rayon R = " + D.fmt(rond) + " mm, direction n = " + AP.point(k["nx"], k["ny"]) if rond else "") + " : mEd = ∫p·s ds, pression de la "
          "répartition élastique (" + D.renvoi(AP.CLE) + ")")
    lignes = [] if R.plein else [AP.ecrit("e", "min(L, c)", dict(L=("L", k["L"]), c=("c", R.c)), e)] if abs(e - min(k["L"], R.c)) < 1e-6 else \
        [D.Texte("e = " + D.fmt(e) + " mm, largeur de l'aire d'appui le long de cette bande")]
    return D.Developpement(c.key, ou, lignes + AP.console(R, e, k["ox"], k["oy"], k["nx"], k["ny"], c.Ed, rond, nom="L" if R.plein else "e")
                           + [PC._mrd_console(R, c)], D.fin(c, "Platine comprimée", "mEd", "mRd"))


def _pb(R, c):
    u, a = R.u, R.pire_appui
    t, d0 = R.tiges[a["i"]], R.d0
    F = math.hypot(t["vx"], t["vy"])
    ux, uy = t["vx"] / F, t["vy"] / F
    lignes, memes = TG.v_boulon(R, t, "Fv,Ed")

    def devant(o):                                 # (le long de l'effort, en travers)
        dx, dy = o["x"] - t["x"], o["y"] - t["y"]
        return dx * ux + dy * uy, -dx * uy + dy * ux
    autres = [(o, *devant(o)) for o in R.tiges if o is not t]
    p1 = min((x for x in autres if x[1] > 1e-9 and abs(x[2]) < d0), key=lambda x: x[1], default=None)
    p2 = min((x for x in autres if abs(x[1]) < d0 and abs(x[2]) > 1e-9), key=lambda x: abs(x[2]), default=None)
    v = dict(_termes(R, t, *(x[0] for x in (p1, p2) if x)), fub=("fub", R.f_ub), fu=("fu", R.fu_p), ux=("ux", ux), uy=("uy", uy), d=("d", R.d_a),
             tp=("tp", u.tp_u), g=("γM2", u.gamma_M2), **memes)
    v.update(x=v["x0"], y=v["y0"])

    def pose(nom, i, gabarit, res, unit="mm"):
        lignes.append(AP.ecrit(nom, gabarit, v, res, unit))
        v[i] = (nom, res)
    if min(abs(ux), abs(uy)) > 1e-12:              # un effort oblique : sa direction
        pose("ux", "ux", "Vx/F", ux, "")
        pose("uy", "uy", "Vy/F", uy, "")
    droit = "x" if abs(uy) < 1e-12 else "y" if abs(ux) < 1e-12 else ""
    pose("e1", "e1", AP.sortie(u, v, ux, uy)[1], a["e1"])
    if p1:
        pose("p1", "p1", f"abs({droit}1 - {droit}0)" if droit else "(x1 - x0)*ux + (y1 - y0)*uy", a["p1"])
    pose("e2", "e2", min(AP.sortie(u, v, -uy, ux, "uy", "ux"), AP.sortie(u, v, uy, -ux, "uy", "ux"))[1], a["e2"])
    if p2:
        k, o = "2" if p1 else "1", "y" if droit == "x" else "x"
        travers = f"(y{k} - y0)*ux - (x{k} - x0)*uy" if p2[2] > 0 else f"(x{k} - x0)*uy - (y{k} - y0)*ux"
        pose("p2", "p2", f"abs({o}{k} - {o}0)" if droit else travers, a["p2"])
    pose("αb", "ab", "max(0, min(e1/(3*d0), " + ("p1/(3*d0) - 0.25, " if p1 else "") + "fub/fu, 1))", a["ab"], "")
    pose("k1", "k1", "max(0, min(2.8*e2/d0 - 1.7, " + ("1.4*p2/d0 - 1.7, " if p2 else "") + "2.5))", a["k1"], "")
    pose("Fb,Rd", "Fb", "k1*ab*fu*d*tp/g/1000", c.Rd, "kN")
    return D.Developpement(c.key, "Boulon " + str(a["i"] + 1) + " : pinces et entraxes pris dans la direction de son effort", lignes,
                           D.fin(c, "Boulon le plus cisaillé", "Fv,Ed", "Fb,Rd"))


def _tpq(R, c):
    crit = [("t_T", "tT", "boulons (" + ("Von Mises de la bande" if R.elastique else "tronçon en T") + ")"),
            ("t_S", "tS", "sections au nu des parois"), ("t_c", "tc", "console comprimée"),
            ("t_b", "tb", "pression diamétrale")]
    return D.Developpement(c.key, PC.OU_EPAISSEUR, PC.epaisseurs(R.plaque, crit), D.fin(c, "Platine", "treq", "tp"))


def _ta(R, c):
    return TG.ta(R, c, complet=False)


def _tv(R, c):
    return TG.tv(R, c, complet=False)


def _tvn(R, c):
    return TG.tvn(R, c, complet=False)


DEVELOPPEMENTS = dict(tpq=_tpq, ptl=_ptl, pts=_pts, pc=_pc, pb=_pb, ta=_ta, tv=_tv, tvn=_tvn, bet=PC._bet, ncp=PC._ncp)


def developpement(R, c):
    """Le développement de la vérification ``c`` (active)."""
    return DEVELOPPEMENTS[c.key](R, c)


def limites(R):
    """« Limites » : la platine (fy/γM0 ; fu/γM2, pression diamétrale), les boulons (en information), le béton
    d'appui et le mortier."""
    u = R.u
    g0, g2 = B.coef("γM0", u.gamma_M0), B.coef("γM2", u.gamma_M2)          # (coefficients SAISIS : ``B.coef``, reliquat 48)
    piece = B.designation("Platine", "", u.nuance_pl, R.fy_p, R.fu_p) + ", tp = " + D.fmt(u.tp_u) + " mm"
    out = [Limite(piece, "flexion", SubFixe("fy/γM0", "fy/g", dict(fy=("fy", R.fy_p), g=g0), R.fy_p / u.gamma_M0, "N/mm²", 1)),
           Limite(piece, "pression diamétrale", SubFixe("fu/γM2", "fu/g", dict(fu=("fu", R.fu_p), g=g2), R.fu_p / u.gamma_M2,
                                                         "N/mm²", 1))]
    out += PC.limites_tiges(R, "Boulons " + str(u.ancr) + " " + str(u.classe_boulon) + " (information)", complet=False)
    return out + PC.limites_beton(R)

