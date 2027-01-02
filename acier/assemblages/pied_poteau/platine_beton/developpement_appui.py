# -*- coding: utf-8 -*-
"""L'APPUI de la platine et la TRACTION de ses tiges, pour la note A3 du pied de poteau, les deux modes (contrat :
``acier/note_a3/developpement.py``) : le chapitre de données que les vérifications reprennent (``chapitre``, le ``donnees``
de ``note_a3.py``), et les gestes que les quatre fichiers du développement partagent. 02/01/2027 : chaque grandeur a sa ligne
de calcul, imprimée avant celle qui la reprend.

La traction vient d'un ALGORITHME (``equilibre.elastique``) : la platine rigide prend le plan w = w0 + θx·x + θy·y qui
équilibre NEd, Mx,Ed et My,Ed. Le chapitre écrit ce plan par sa valeur ; la traction de chaque tige (−kb·w), les pressions
(kc·w) et la résultante C = NEd + ΣT s'en déduisent, calculées.

COPIES NOMMÉES (ce que ``R`` ne garde pas, avec la formule du moteur) : les côtés des bandes (``geometrie.bande``,
``geometrie.tronçon_comprime``) — tenus par At, FC,Rd, zC et Aeff ; les pressions au nu et au bout d'une bande en console —
tenues par mEd. Une formule s'imprime si, sur ses valeurs exactes, elle redonne le résultat du moteur (``ecrit``)."""
import re

from acier.assemblages import ed_saisi as ES
from acier.note_a3 import composer as CO
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Sub, SubLit, Texte, fmt
from acier.note_a3.page import Bloc, Tableau
from . import composants as CP
from . import equilibre as EQ
from . import geometrie as GE

CLE, REF = "appui", "EC3 §6.2.5 et Tab. 6.11"
CORDON = " - 0.8*a*sqrt(2)"                        # ce qu'un bras déduit du cordon d'angle (EN 1993-1-8 Figure 6.2)


# ------------------------------------------------------------------------------ les gestes des quatre fichiers du développement
def manuel(R):
    """Le calcul manuel de la platine (sinon la vérification complète)."""
    return R.get("mode") == "manuel"


def noms(R, ts):
    """Des tiges, nommées comme le tableau de leur traction : leurs coordonnées ou, au calcul manuel, le numéro du boulon."""
    n = [str(t["i"] + 1) if manuel(R) else "(" + ES.saisie(t["x"], 0) + " ; " + ES.saisie(t["y"], 0) + ")" for t in ts]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " et " + n[-1]


def ecrit(nom, gabarit, termes, res, unit="mm", lit=""):
    """Une ligne de calcul, des ``termes`` que le ``gabarit`` nomme. Une géométrie que la formule ne dit pas (elle ne redonne pas
    le résultat du moteur) s'écrit par sa valeur : jamais une ligne fausse."""
    v = {k: termes[k] for k in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", gabarit)) if k in termes}
    s = SubLit(nom, gabarit, v, res, unit, None, lit) if lit else Sub(nom, gabarit, v, res, unit)
    return D.signee(s) if D.juste(s) else D.valeur(nom, res, unit)


def rectangles(nom, rects, res, dit):
    """Une aire, somme de rectangles disjoints (x0, y0, x1, y1), les égaux comptés ensemble ; par sa valeur au-delà de six
    (``dit`` : d'où elle vient)."""
    n = {}
    for x0, y0, x1, y1 in rects:
        cle = (round(x1 - x0, 6), round(y1 - y0, 6))
        n[cle] = n.get(cle, 0) + 1
    if len(n) > 6:
        return Texte(nom + " = " + fmt(res) + " mm² (" + dit + ")")
    v = {k + str(i): (k + str(i), x) for i, bh in enumerate(n) for k, x in zip("bh", bh)}
    return ecrit(nom, " + ".join((f"{k}*" if k > 1 else "") + f"b{i}*h{i}" for i, k in enumerate(n.values())), v, res, "mm²", "Σ b·h")


def sortie(u, v, dx, dy, kx="ux", ky="uy"):
    """La distance du point (x ; y) de ``v`` au bord de la platine dans la direction (dx ; dy) : (sa valeur, le gabarit du bord
    atteint le premier) ; ``kx``, ``ky`` : les termes qui portent la direction, écrits quand elle est oblique."""
    bords = [((P / 2 - (c if d > 0 else -c)) / abs(d), p + "/2" + (" - " if d > 0 else " + ") + a, k, abs(d))
             for d, c, P, p, a, k in ((dx, v["x"][1], u.bp_u, "bp", "x", kx), (dy, v["y"][1], u.lp_u, "lp", "y", ky)) if abs(d) > 1e-12]
    val, g, k, d = min(bords)
    return val, g if abs(d - 1) < 1e-12 else "(" + g + ")/abs(" + k + ")"


# ------------------------------------------------------------------------------ les bandes et l'aire efficace
def bandes(R):
    """Vérification complète : la bande de la paroi comprimée de chaque direction (l'aile d'un I, ses deux demi-ailes autour de
    l'autre axe ; la paroi d'un tube), sa résultante et son bras, et l'aire efficace. Rend (lignes, leurs termes)."""
    u, dm, profil, c, out = R.u, R.dims, R.forme == "I", R.c, []
    te = dm["tf"] if profil else dm["t"]
    v = {k: (k, x) for k, x in dict(b=dm["b"], h=dm["h"], tw=dm.get("tw"), c=c, bp=u.bp_u, lp=u.lp_u, fjd=R.fjd).items()}
    v["t"] = ("tf" if profil else "t", te)

    def pose(nom, gabarit, res, unit="mm"):
        out.append(ecrit(nom, gabarit, v, res, unit))
        v[nom.replace(",", "")] = (nom, res)

    def epaisseur(nom, p, d):
        """La bande dans l'épaisseur d'une paroi, à d/2 de l'axe, coupée par le bord de la platine."""
        P, bas = v[p][1], v[d][1] / 2 - te - c
        pose(nom, f"min({p}/2, {d}/2 + c) - ({d}/2 - t - c)" if bas > -P / 2 else p, min(P / 2, v[d][1] / 2 + c) - max(-P / 2, bas))
    pose("bC", "min(bp, b + 2*c)", min(u.bp_u, dm["b"] + 2 * c))
    epaisseur("hC", "lp", "h")
    pose("At", "bC*hC", R.A_tstub, "mm²")
    if abs(u.Mx_Ed) > 1e-9:
        k = "x+" if u.Mx_Ed >= 0 else "x-"
        pose("FC,Rd,x", "fjd*At/1000", R.FC_Rd[k] / 1e3, "kN")
        pose("zC,x", "min(lp/2, h/2 + c) - hC/2", R.zC[k])
    if abs(u.My_Ed) > 1e-9:
        k = "y+" if u.My_Ed >= 0 else "y-"
        if profil:
            pose("bC,y", "min(bp/2, b/2 + c)", min(u.bp_u / 2, dm["b"] / 2 + c))
            pose("FC,Rd,y", "2*fjd*bCy*hC/1000", R.FC_Rd[k] / 1e3, "kN")
            pose("zC,y", "bCy/2", R.zC[k])
        else:
            pose("lC,y", "min(lp, h - 2*t + 2*c)", min(u.lp_u, dm["h"] - 2 * te + 2 * c))
            epaisseur("hC,y", "bp", "b")
            pose("FC,Rd,y", "fjd*lCy*hCy/1000", R.FC_Rd[k] / 1e3, "kN")
            pose("zC,y", "min(bp/2, b/2 + c) - hCy/2", R.zC[k])
    vide = [dm[d] - 2 * te - 2 * c > 0 for d in "hb"]                # entre les bandes : l'âme d'un I, le vide d'un tube
    if profil:
        pose("Aeff", "2*bC*hC + (h - 2*t - 2*c)*(tw + 2*c)" if vide[0] else "2*bC*min(lp/2, h/2 + c)", R.A_eff, "mm²")
    else:
        pose("Aeff", "bC*min(lp, h + 2*c)" + (" - (b - 2*t - 2*c)*(h - 2*t - 2*c)" if all(vide) else ""), R.A_eff, "mm²")
    return out, v


def _bandes_manuel(R):
    """Calcul manuel : la plus grande bande (toute la platine quand elle porte) et l'aire efficace, réunion des bandes."""
    u, c, rond = R.u, R.c, "un rond découpé en lamelles"
    v = dict(bp=("bp", u.bp_u), lp=("lp", u.lp_u), c=("c", c))
    b, p = max(((b, p) for p in R.parois for b in [GE.bande(p, c, R.plaque_rect)] if b), default=(None, None),
               key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1]))
    if R.plein:
        at = ecrit("At", "bp*lp", v, R.A_tstub, "mm²")
    elif not b or abs((b[2] - b[0]) * (b[3] - b[1]) - R.A_tstub) > 1e-6 * R.A_tstub:
        at = Texte("At = " + fmt(R.A_tstub) + " mm² (la plus grande bande, " + rond + ")")
    else:
        L, t = sorted((p[3] - p[1], p[4] - p[2]), reverse=True)
        v.update(L=("L", L), t=("t", t), x=("b", b[2] - b[0]), y=("h", b[3] - b[1]))
        entiere = abs((L + 2 * c) * (t + 2 * c) - R.A_tstub) < 1e-6 * R.A_tstub
        at = ecrit("At", "(L + 2*c)*(t + 2*c)", v, R.A_tstub, "mm²") if entiere else \
            ecrit("At", "x*y", v, R.A_tstub, "mm²", "b·h de la plus grande bande")
    return [at, rectangles("Aeff", R.A_bandes_rects, R.A_bandes, "réunion des bandes" + (", " + rond if not b else ""))]


# ------------------------------------------------------------------------------ la platine rigide
def plan(R):
    """Le plan de la platine (``R.axe``) : w0 (mm) et ses pentes θ (mm/m), celles qui ne sont pas nulles."""
    w0, tx, ty = R.axe
    return w0, {a: 1e3 * t for a, t in (("x", tx), ("y", ty)) if abs(t) > 1e-12}


def enfoncement(R, x=0.0, y=0.0, dits={}):
    """w0 + θx·x + θy·y en un point : (gabarit, termes, valeur en mm) ; une coordonnée s'écrit par sa valeur, ou par la formule de sa
    valeur absolue (``dits`` : « y » → (« h/2 », ses termes))."""
    w0, th = plan(R)
    g, v, w = "w0", dict(w0=("w0", w0)), w0
    for a, c in (("x", x), ("y", y)):
        if a in th and c:
            f, termes = dits.get(a, (a, {a: (a, c)}))
            g += (" - " if a in dits and c < 0 else " + ") + "t" + a + "*" + f + "/1000"
            v.update(termes, **{"t" + a: ("θ" + a, th[a])})
            w += th[a] * c / 1e3
    return g, v, w


def pression(R, nom, x=0.0, y=0.0, dits={}):
    """p = kc·w en un point : (sa ligne, sa valeur)."""
    g, v, w = enfoncement(R, x, y, dits)
    return ecrit(nom, "kc*(" + g + ")" if g != "w0" else "kc*w0", dict(v, kc=("kc", R.k_c)), R.k_c * w, "N/mm²"), R.k_c * w


def point(x, y):
    """Un point de la platine, « (x ; y) » en mm."""
    return "(" + " ; ".join(fmt(round(a, 6) + 0.0) for a in (x, y)) + ")"


def console(R, e, x, y, nx, ny, m, rond=0.0, dits={}, nom="e"):
    """Les lignes de mEd = ∫p·s ds d'une bande de longueur ``e`` (``nom`` : son symbole) au nu (x ; y), vers (nx ; ny), la pression
    linéaire ; une bande radiale s'élargit (``rond`` : le rayon du nu)."""
    ligne, p0 = pression(R, "p0", x, y, dits)
    th = plan(R)[1]
    pris = [(a, n) for a, n in (("x", nx), ("y", ny)) if a in th and abs(n) > 1e-12]
    pe = p0 + R.k_c * e * sum(th[a] * n for a, n in pris) / 1e3
    v = dict(e=(nom, e), p0=("p0", p0), pe=("pe", pe), kc=("kc", R.k_c), R=("R", rond),
             **{"t" + a: ("θ" + a, th[a]) for a, _n in pris}, **{"n" + a: ("n" + a, n) for a, n in pris})
    lignes = [ligne]
    if pris:
        droit = len(pris) == 1 and abs(abs(pris[0][1]) - 1) < 1e-12
        pente = " + ".join(f"t{a}*n{a}" for a, _n in pris)
        lignes.append(ecrit("pe", "p0" + (" + " if pris[0][1] > 0 else " - ") + "kc*t" + pris[0][0] + "*e/1000" if droit else
                            "p0 + kc*" + ("(" + pente + ")" if len(pris) > 1 else pente) + "*e/1000", v, pe, "N/mm²"))
    if p0 * pe < 0:                                # une partie de la bande n'appuie pas : la pression s'annule à s0 de la face
        v["s"] = ("s0", e * p0 / (p0 - pe))
        g = ("p0*s**2/6/1000", " + p0*s**3/(12*R)/1000") if p0 > 0 else \
            ("pe*(e - s)*(s + 2*e)/6/1000", " + pe*(e - s)*(s**2 + 2*s*e + 3*e**2)/(12*R)/1000")
        return lignes + [ecrit("s0", "e*p0/(p0 - pe)", v, v["s"][1]), ecrit("mEd", g[0] + (g[1] if rond else ""), v, m, "kNm/m")]
    return lignes + [ecrit("mEd", ("e**2*(p0 + 2*pe)/6/1000" if pris else "p0*e**2/2/1000")
                           + (" + e**3*(p0 + 3*pe)/(12*R)/1000" if rond else ""), v, m, "kNm/m")]


def resultante(R, nom, polys, suite=""):
    """La résultante de la pression sur les polygones de contact ``polys`` : kc·A·w au centre de leur aire, w étant linéaire. Rend (la
    phrase de l'aire et sa ligne, sa valeur)."""
    A, sx, sy = (sum(x) for x in list(zip(*map(GE.moments, polys)))[:3])
    g, v, w = enfoncement(R, sx / A, sy / A)
    F = R.k_c * A * w / 1e3
    return [Texte("En contact sur A = " + fmt(A) + " mm², de centre " + point(sx / A, sy / A) + " mm" + suite),
            ecrit(nom, "kc*A*" + ("(" + g + ")" if g != "w0" else g) + "/1000", dict(v, kc=("kc", R.k_c), A=("A", A)), F, "kN")], F


def debord(R, nx, ny, d, m):
    """mEd d'un débord qui n'appuie qu'en partie (``moteur.compute``) : sa résultante, le bras de celle-ci à la face (à ``d`` de
    l'axe) et la longueur d'appui le long de la face."""
    (w0, tx, ty), i = R.axe, 0 if ny else 1
    polys = [p for p in (GE.clip(q, nx, ny, d) for q in R.contact) if len(p) > 2]
    l = GE.longueur_reunie([(min(p[i] for p in q), max(p[i] for p in q)) for q in polys])
    M = sum(w0 * (nx * sx + ny * sy) + tx * (nx * ixx + ny * ixy) + ty * (nx * ixy + ny * iyy)
            for _A, sx, sy, ixx, ixy, iyy in map(GE.moments, polys))
    z = R.k_c * M / 1e3 / resultante(R, "F", polys)[1] - d
    lignes, F = resultante(R, "F", polys, " ; sa résultante F est à z = " + fmt(z) + " mm de la face, l = " + fmt(l) + " mm en contact le long d'elle")
    return lignes + [ecrit("mEd", "F*z/l", dict(F=("F", F), z=("z", z), l=("l", l)), m, "kNm/m")]


def pmax(R, p):
    """La pression la plus forte ``p`` : au point de la zone de contact où la platine s'enfonce le plus — sans contact, au point de
    l'aire efficace où elle se soulève le moins. Rend (ce qu'en dit la ligne « où », sa ligne)."""
    w0, tx, ty = R.axe
    x, y = max((q for poly in R.contact or [GE.rect(*r) for r in R.get("A_bandes_rects") or R.get("A_eff_rects") or [(0, 0, 0, 0)]] for q in poly),
               key=lambda q: w0 + tx * q[0] + ty * q[1])
    if R.contact:
        return ", au point " + point(x, y) + " de la zone de contact ; C = " + fmt(R.C) + " kN en " + point(R.xC, R.yC) + " mm", pression(R, "pmax", x, y)[0]
    g, v, _w = enfoncement(R, x, y)
    return (" ; l'appui est soulevé partout, le moins au point " + point(x, y) + " mm",
            ecrit("pmax", "max(0, kc*(" + g + "))", dict(v, kc=("kc", R.k_c)), p, "N/mm²"))


def aile(R):
    """L'effort de la bande comprimée la plus chargée du poteau (``moteur.compute``) : (ce qu'en dit la ligne « où », ses lignes)."""
    u, v, F, face, a, n, polys = R.u, bandes(R)[1], 0.0, "", "x", 1, []
    plaque = (-u.bp_u / 2, -u.lp_u / 2, u.bp_u / 2, u.lp_u / 2)
    for axe, sens, cle in (("y", 1, "x"), ("y", -1, "x"), ("x", 1, "y"), ("x", -1, "y")):
        bande = GE.tronçon_comprime(R.parois, R.c, plaque, (0, sens) if axe == "y" else (sens, 0), R.forme)[0]
        f, _sx, _sy, ps = EQ._pression(bande, *R.axe)
        if f * R.k_c / 1e3 > F:
            F, face, a, n, polys = f * R.k_c / 1e3, ("+" if sens > 0 else "−") + axe, cle, sens, ps
    if not polys:
        return "", [Texte("Aucune paroi comprimée : Fc,Ed = 0")]
    axe, z = "y" if a == "x" else "x", v.get("zC" + a, ("zC," + a, 0.0))
    g, w, _w = enfoncement(R, **{axe: n * z[1]}, dits={axe: ("z", dict(z=z))})
    aire = "At" if a == "x" else "2*bCy*hC" if R.forme == "I" else "lCy*hCy"
    entiere = ecrit("Fc,Ed", "kc*" + aire + ("*(" + g + ")" if g != "w0" else "*w0") + "/1000", dict(v, kc=("kc", R.k_c), **w), F, "kN")
    return (" ; Fc,Ed = ∫p dA sur la bande de la paroi " + face + ", la plus chargée (" + D.renvoi(CLE) + ")",
            [entiere] if entiere.template else resultante(R, "Fc,Ed", polys)[0])


# ------------------------------------------------------------------------------ le chapitre
def appui(R):
    """c, les bandes, l'aire efficace, puis les raideurs du béton et d'une tige."""
    u = R.u
    v = dict(tp=("tp", u.tp_u), fy=("fy", R.fy_p), f=("fjd", R.fjd), g=("γM0", u.gamma_M0), fck=("fck", R.fck), E=("Ecm", R.E_cm),
             A=("At", R.A_tstub), d=("d", R.d_a), tg=("tg", u.t_g), Es=("E", CP.E_ACIER), As=("As", R.As), Lb=("Lb", R.Lb))
    c = ecrit("c", "tp*sqrt(fy/(3*f*g))", v, R.c)
    if R.A_tstub <= 0:                                               # (géométrie refusée)
        return [c]
    reduite = any(x["levier"] for x in (R.tiges if manuel(R) else R.rangees))
    return [c] + (_bandes_manuel(R) if manuel(R) else bandes(R)[0]) + [
        ecrit("Ecm", "22000*((fck + 8)/10)**0.3", v, R.E_cm, "N/mm²"), ecrit("kc", "E/(1.275*sqrt(A))", v, R.k_c, "N/mm³"),
        ecrit("Lb", "8*d + tg + tp + 0.6*d", v, R.Lb), ecrit("kb", ("0.8*" if reduite else "") + "Es*As/Lb", v, R.k_b, "N/mm")]


def traction(R):
    """La platine rigide, la tige la plus tendue, la traction de toutes et l'équilibre vertical."""
    if not R.eq_ok:
        return []
    u, man = R.u, manuel(R)
    v = dict(N=("NEd", u.N_Ed), S=("ΣT", R.T_tot), Mx=("Mx,Ed", u.Mx_Ed), My=("My,Ed", u.My_Ed), x=("xN", R.get("xN")), y=("yN", R.get("yN")))
    out = [ecrit("M" + a, "M" + a + " + N*" + b + "/1000", v, R["M" + a + "_o"], "kNm")
           for a, b in (("x", "y"), ("y", "x")) if man and abs(u.N_Ed * R[b + "N"]) > 1e-9]
    (w0, th), tendues, tire = plan(R), [t for t in R.tiges if t["T"] > 1e-9], ""
    if tendues:
        tire = ", un boulon soulevé (w < 0) tire −kb·w" if man else ", une tige soulevée (w < 0) tire −kb·w"
    out.append(Texte("Platine rigide : enfoncement w = w0" + "".join(f" + θ{a}·{a}" for a in th) + " ; l'appui pousse kc·w" + tire
                     + ". Équilibre sous NEd, " + ("Mx et My : w0 = " if len(out) else "Mx,Ed et My,Ed : w0 = ") + fmt(w0) + " mm"
                     + "".join(f", θ{a} = {fmt(t)} mm/m" for a, t in th.items())
                     + ("" if tendues else " ; aucun boulon tendu" if man else " ; aucune tige tendue")))
    if not tendues:
        return out + [ecrit("C", "N", v, R.C, "kN")]
    pire = max(tendues, key=lambda t: t["T"])
    g, w, _w = enfoncement(R, pire["x"], pire["y"])
    out.append(ecrit("Tmax", "-kb*(" + g + ")/1000", dict(w, kb=("kb", R.k_b)), R.T_max, "kN"))
    if man:
        tab = Tableau(["Boulon", "x (mm)", "y (mm)", "T (kN)"],
                      [[noms(R, [t]), ES.saisie(t["x"]), ES.saisie(t["y"]), fmt(t["T"])] for t in tendues] + [["ΣT", "", "", fmt(R.T_tot)]],
                      droite=(1, 2, 3))
    else:                                                            # le plan de la platine : files en x, rangées en y
        xs, ys = (sorted({t[a] for t in R.tiges}) for a in "xy")
        T = {(t["x"], t["y"]): t["T"] for t in R.tiges}
        tab = Tableau(["T (kN)"] + ["x = " + ES.saisie(x) for x in xs] + ["ΣT"],
                      [["y = " + ES.saisie(y)] + [fmt(T[x, y]) for x in xs] + [fmt(sum(T[x, y] for x in xs))] for y in reversed(ys)]
                      + [["ΣT"] + [fmt(sum(T[x, y] for y in ys)) for x in xs] + [fmt(R.T_tot)]], droite=tuple(range(1, len(xs) + 2)))
    return out + [tab, ecrit("C", "N + S", v, R.C, "kN")]


def lignes(R):
    """Ce que le chapitre écrit : ses calculs, ses phrases et le tableau des tractions."""
    return appui(R) + traction(R)


def chapitre(R, _sans):
    """Le chapitre de l'appui et de la traction des tiges (``Type.donnees``)."""
    ecrites = []
    for x in lignes(R):
        ecrites += [x] if isinstance(x, Tableau) else CO.lignes(D.Developpement(CLE, "", [x], None), False)
    return [Bloc(cle=CLE, titre="Appui et traction des " + ("boulons" if manuel(R) else "tiges"), ref=REF, eta=None, ok=None, lignes=ecrites)]
