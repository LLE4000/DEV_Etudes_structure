# -*- coding: utf-8 -*-
"""Le développement de chaque vérification du JOINT PAR ÉCLISSES pour la note A3 (contrat :
``acier/note_a3/developpement.py``).

Le moteur écrit lui-même ses lignes : ``verifs.py`` compose, pour la combinaison qui gouverne chaque vérification, ses
substitutions « grandeur = formule = valeurs = résultat » (``R.subs``, en données simples ; ``formules.py`` les rend
pour l'écran et la note A4). Ce fichier les porte au contrat du gabarit A3, sans rien recalculer :

- un terme s'imprime à quatre chiffres significatifs, comme le résultat de sa propre ligne (la note A4 fixe certaines
  décimales : « αb = 0,6667 » repris « 0,667 » ne passerait pas la cohérence du gabarit) ; un γM2 qui porte la valeur
  des sections nettes s'écrit γM2,net quand les deux diffèrent, comme au chapitre des limites ;
- le taux d'une interaction (nd = −1 dans ``verifs.py``) n'est pas imprimé deux fois : la pression diamétrale d'un
  boulon d'âme (√[(Fz/Fb,ver,Rd)² + (Fx/Fb,hor,Rd)²], MSB P5) devient la résistance équivalente
  Fb,Rd = Fv,Ed/√[…] (``developpement_briques.portance_equivalente`` ; le moteur prend Rd = Fv,Ed/η) ; une vérification
  sans unité (le bloc des éclisses sous V et Nw, la flexion + N des éclisses, Rd = 1) écrit son interaction dans sa
  dernière ligne, « η = |VEd|/Veff,Rd = … % » (le récapitulatif garde Σ et la limite 1) ;
- la limite fy/γM0 d'une contrainte de Von Mises n'est pas réécrite : le chapitre 1 la donne ;
- la résistance d'une pièce tendue, le plus petit des modes que le moteur écrit (Npl,Rd, Nu,Rd et, en catégorie C,
  Nnet,Rd), a sa ligne « Nt,Rd = min(…) » ;
- la ligne « où / quoi » nomme la combinaison qui gouverne et la pièce, quand le moteur les nomme (``c.vals``) ;
- une information à un seul endroit : une ligne identique à une ligne du chapitre de RÉFÉRENCE (le cisaillement des
  boulons de la même semelle — l'effort F des couvre-joints, Fv,Ed = |F|/n — ou celui du groupe d'âme — Mw, e, Mg, J, Fz,
  Fx, Fv,Ed —, toujours actif et imprimé avant) n'est pas réécrite : la même combinaison, la même pièce, les mêmes
  nombres ; une ligne de texte en donne les valeurs reprises et le NUMÉRO du chapitre qui les calcule (« (§ 4) »,
  ``developpement.renvoi`` : par son titre, « chapitre « Cisaillement » » en désignait plusieurs) (``_reprises``) ;
- (le propriétaire, 02/01/2027 : « il n'y a pas le détail de toutes les lignes de calcul ») chaque terme que le moteur prend tout calculé a
  SA ligne avant celle qui l'emploie (``_detail``), sinon au chapitre des pinces (``geometrie`` : nombres de boulons, distances) ou
  de la part de l'âme (``partage`` : hw, Iw/I, Aw/A).

COPIES NOMMÉES (les formules du moteur que ``R.subs`` n'écrit pas, tenues par la ligne qui emploie leur résultat, lui, du moteur) :
``geometrie`` (``moteur._groupe_semelle``, ``_groupe_ame``), ``partage`` (``modele.section``), ``_detail`` (βp, βLf, ρ, aires nettes),
``informations`` (Wpl, et Mj,Rd depuis la résistance qui le limite : ``moteur._classement``, ``verifs.moment_semelle``)."""
from acier.js import AttrDict
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Sub, SubLit, Texte
from acier.assemblages import developpement_briques as B
from . import pieces, synthese

# la ligne « où / quoi » de chaque vérification (clé sans le suffixe de la semelle)
OU = {
    "bv": "effort F des couvre-joints partagé entre les n boulons d'un côté du joint",
    "gl": "par boulon, ns plans de frottement",
    "pdf": "trou de la semelle de la poutre",
    "pde": "trou du couvre-joint extérieur",
    "pdi": "trou d'un demi-plat intérieur",
    "cte": "couvre-joint extérieur, sections brute et nette",
    "cti": "demi-plats intérieurs, sections brute et nette",
    "cce": "couvre-joint extérieur ; flambement entre boulons si p/t > 9ε",
    "cci": "demi-plats intérieurs ; flambement entre boulons si p/t > 9ε",
    "cbe": "bloc arraché du couvre-joint extérieur",
    "cbi": "bloc arraché d'un demi-plat intérieur",
    "stn": "semelle de la poutre au droit de sa dernière rangée",
    "sbl": "bloc arraché de la semelle de la poutre",
    "els_cj": "couvre-joints sous les efforts de service (ELU/kELS)",
    "els_se": "semelle sous les efforts de service (ELU/kELS)",
    "bv_w": "boulon d'âme le plus chargé : V, Mw = M·Iw/I et V·e sur le groupe",
    "gl_w": "boulon d'âme le plus chargé, ns plans de frottement",
    "pd_a": "trou de l'âme, boulon le plus chargé",
    "pd_e": "trou d'une éclisse, boulon le plus chargé (deux éclisses)",
    "ecg": "les deux éclisses, section brute",
    "ecn": "les deux éclisses, section nette d'une colonne",
    "ecb": "bout des éclisses arraché sous V (et Nw)",
    "evm": "les deux éclisses, section nette à la première colonne",
    "efn": "les deux éclisses, section brute au centre du groupe",
    "avn": "âme de la poutre au droit des trous",
    "avm": "âme de la poutre au droit de la dernière colonne",
    "abl": "bloc arraché de l'âme, jusqu'à l'about",
    "els_ec": "éclisses sous les efforts de service (ELU/kELS)",
    "els_am": "âme sous les efforts de service (ELU/kELS)",
}

# la dernière ligne : (quoi, symbole du sollicitant, symbole du résistant) — ceux que les lignes du moteur écrivent
FIN = {
    "bv": ("Boulon de semelle", "Fv,Ed", "Fv,Rd"),
    "pdf": ("Boulon de semelle", "Fv,Ed", "Fb,Rd"),
    "pde": ("Couvre-joint extérieur", "Fb,Ed", "Fb,Rd"),
    "pdi": ("Demi-plat intérieur", "Fb,Ed", "Fb,Rd"),
    "cte": ("Couvre-joint extérieur", None, "Nt,Rd"),
    "cti": ("Demi-plats intérieurs", None, "Nt,Rd"),
    "cce": ("Couvre-joint extérieur", None, None),
    "cci": ("Demi-plats intérieurs", None, None),
    "cbe": ("Couvre-joint extérieur", None, "Veff,Rd"),
    "cbi": ("Demi-plat intérieur", None, "Veff,Rd"),
    "stn": ("Semelle", "Ff", "Nt,Rd"),
    "sbl": ("Semelle", None, "Veff,Rd"),
    "els_cj": ("Couvre-joints", "σser", "σlim"),
    "els_se": ("Semelle", "σser", "σlim"),
    "bv_w": ("Boulon d'âme", "Fv,Ed", "Fv,Rd"),
    "pd_a": ("Âme", "Fv,Ed", "Fb,Rd"),
    "pd_e": ("Éclisses", "Fv,Ed", "Fb,Rd"),
    "ecg": ("Éclisses", "|VEd|", "VRd,g"),
    "ecn": ("Éclisses", "|VEd|", "VRd,n"),
    "ecb": ("Éclisses", "Σ", "limite"),
    "evm": ("Éclisses", "σVM", "(fy/γM0)"),
    "efn": ("Éclisses", "Σ", "limite"),
    "avn": ("Âme", "|VEd|", "VRd"),
    "avm": ("Âme", "σVM", "(fy/γM0)"),
    "abl": ("Âme", None, "Veff,1,Rd"),
    "els_ec": ("Éclisses", "σVM,ser", "σlim"),
    "els_am": ("Âme", "σVM,ser", "σlim"),
}


def _base(cle):
    """La clé d'une vérification sans le suffixe de sa semelle (« bv_f » → « bv » ; « bv_w » reste « bv_w »)."""
    if cle.endswith(("_f", "_s", "_i")):
        return cle[:-2]
    return cle


def _groupe(R, c):
    """Le groupe de boulons de la semelle de ``c`` (« _f » : les deux semelles ont le même)."""
    return R.grp["i" if c.key.endswith("_i") else "s"]


def _sub(R, c, d):
    """Une substitution du moteur (``R.subs`` : données simples) au contrat du gabarit : ses termes à quatre chiffres
    significatifs (les décimales fixes de la note A4 tombent), γM2 des sections nettes nommé γM2,net quand il diffère.
    (02/01/2027) Son « n », qui compte quatre choses, s'écrit selon ce qu'il compte — « n » les boulons d'un côté du joint, « n1 » les
    rangées, « n2 » les files ou les colonnes, « ns » les plans de frottement ; la part d'une semelle dans N et celle des boulons d'un
    bloc s'écrivent en entier."""
    u, b, nom, t, vals = R.u, R.bras, d["nom"], d["template"], {}
    net = abs(u.gamma_M2n - u.gamma_M2) > 1e-12
    for k, v in d["vals"].items():
        # (étape 5, S3 point 5) « n_trous » du moteur, que l'écran compose, s'écrit en ligne, « ntrous », comme « γM2,net »
        sym, x = v[0].replace("_", ""), v[1]
        if net and sym == "γM2" and x == u.gamma_M2n:
            sym = "γM2,net"
        elif sym == "nc":
            sym = "n2"
        elif sym == "n" and k in ("n", "k"):
            sym = "ns" if nom == "Fs,Rd" else "n" if "/n" in t else "n2" if nom in ("Nu,Rd", "Nnet,Rd") else "n1"
        vals[k] = (sym, x)
    if "n" in vals and vals.get("b", "")[0:1] == ("bp,i",):             # un demi-plat intérieur : la moitié des files
        t, vals["n"] = t.replace("n*d0", "n/2*d0"), ("n2", 2 * vals["n"][1])
    if "kf" in vals:
        part, zs, zi = vals.pop("kf")[0], ("zsup", b.s), ("zinf", b.i)
        vals["kw"] = ("Aw/A", R.kN_w)
        if part.endswith("/2"):
            t = t.replace("kf", "(1 - kw)/2")
        else:
            t = t.replace("kf", "(1 - kw)*za/(zs + zi)")
            vals.update(za=zi if "·zinf" in part else zs, zs=zs, zi=zi)
    if nom == "FEd":
        g, x = _groupe(R, c), vals.pop("k")[1]
        ame, demi = vals["F"][0] == "Nw", vals["F"][0] == "Fi"
        n = R.ame.nr if ame else g.nf
        t = "a/(n/2)*F" if demi else "a/n*F"
        vals.update(a=("rangées du bloc" if ame else "files du bloc", round(x * (n / 2 if demi else n))), n=("n1" if ame else "n2", n))
    if d.get("lit"):                    # une somme terme à terme : la forme littérale du moteur (« Σx² + Σy² »)
        return D.SubLit(nom, t, vals, d["res"], d["unit"], lit=d["lit"].replace("n·d0³", "n1·d0³"))
    return Sub(nom, t, vals, d["res"], d["unit"])


def _par_nom(lignes, nom):
    return next((s for s in lignes if isinstance(s, Sub) and s.nom == nom), None)


def _interaction(R, c, d, lignes):
    """La ligne du taux d'une interaction (``nd`` = −1 dans ``verifs.py``), sans le pourcentage : « Σ = … » d'une
    vérification sans unité ; la résistance équivalente d'une pression diamétrale d'âme."""
    s = _sub(R, c, d)
    if c.unit == "-":
        return Sub("Σ", s.template, s.vals, s.res, "")
    fz, fx = _par_nom(lignes, "Fz"), _par_nom(lignes, "Fx")
    fbv, fbh = _par_nom(lignes, "Fb,ver,Rd"), _par_nom(lignes, "Fb,hor,Rd")
    div = 2 if "/2" in d["template"] else 1
    if s.res <= 0 and fbv is not None and fbv.res > 0:     # aucun effort : le moteur prend div·Fb,ver,Rd
        return Sub("Fb,Rd", ("2*" if div == 2 else "") + "Fbv", dict(Fbv=("Fb,ver,Rd", fbv.res)), c.Rd, "kN")
    return B.portance_equivalente(c, "Fv,Ed", fz.res, fx.res, fbv.res, fbh.res, s.res, div)


def _min_traction(lignes, c):
    """Nt,Rd = min(Npl,Rd ; Nu,Rd[ ; Nnet,Rd]) — le plus petit des modes que le moteur écrit (``c.Rd``)."""
    modes = [s for s in (_par_nom(lignes, n) for n in ("Npl,Rd", "Nu,Rd", "Nnet,Rd")) if s is not None]
    noms = ["a", "b", "c"][:len(modes)]
    return Sub("Nt,Rd", "min(" + ", ".join(noms) + ")", {k: (s.nom, s.res) for k, s in zip(noms, modes)}, c.Rd, "kN")


def _ed_bloc(lignes, base, R):
    """Le sollicitant d'un bloc : la part de ses boulons (« FEd »), sinon l'effort de la pièce qu'il arrache."""
    if _par_nom(lignes, "FEd") is not None:
        return "FEd"
    if base == "abl":
        return "Nw"                     # la part de l'âme dans l'effort normal
    if base == "cbi":
        return "Fi"                     # la moitié de la part d'un jeu de plats
    if base == "cbe":
        return "Fp" if _par_nom(lignes, "Fp") is not None else "F"
    return "F"


def _lignes(R, c):
    """Les lignes que le moteur a écrites pour ``c``, au contrat du gabarit (``_sub``, ``_interaction``)."""
    lignes = []
    for rangee in R.subs.get(c.key, []):
        for d in rangee:
            if d["nd"] == -1:
                lignes.append(_interaction(R, c, d, lignes))
            else:
                lignes.append(_sub(R, c, d))
    return lignes


def _portance_ame(R, K):
    """αb, k1 et Fb,Rd du boulon d'âme, verticalement et horizontalement (``mecanique.bearing``) : le tableau des deux directions des
    autres attaches (``developpement_briques.portance``), dans l'âme de la poutre (``K`` = « a ») ou dans une éclisse (« e »)."""
    w, ame = R.ame, K == "a"
    lu = AttrDict(R, k_trou=1, **{f"{k}_{K}": v for k, v in w["p" + K].items()})
    return B.portance(lu, K, "tw" if ame else "tp", R.tw_P if ame else w.tp, R.fu_P if ame else w.fu, None if ame else w.e1, w.p1, w.nr,
                      w.e2b if ame else w.e2, w.p2, w.nc, e2_sym="e2,b" if ame else "e2")


def _aire(R, c, sym, aire):
    """L'aire d'une contrainte de service : la semelle de la poutre, ou le jeu de plats qui a cette aire ; nette (« Anet ») en traction."""
    g, net = _groupe(R, c), sym == "Anet"
    plats = ([("b", R.b_P, "tf", R.tf_P, 1)] if _base(c.key) == "els_se" else
             [x for a, x in ((g.a_e, ("bp", g.be, "tp", g.te, 1)), (g.a_i, ("bp,i", g.bi, "tp", g.ti, 2))) if a])
    b, L, t, e, k = next((x for x in plats if abs(x[4] * (x[1] - net * g.nf / x[4] * R.d_0) * x[3] - aire) < 1e-6), plats[0])
    gab = ("2*" if k == 2 else "") + (("(b - n/2*d0)*t" if k == 2 else "(b - n*d0)*t") if net else "b*t")
    return Sub(sym, gab, dict(b=(b, L), t=(t, e), **(dict(n=("n2", g.nf), d0=("d0", R.d_0)) if net else {})), aire, "mm²")


def _detail(R, c, lignes):
    """Chaque ligne du moteur, précédée de celles des termes qu'il y prend tout calculés."""
    u, g, w, out = R.u, _groupe(R, c), R.ame, []
    for s in lignes:
        nom, lus = getattr(s, "nom", ""), {v[0]: v[1] for v in s.vals.values()} if isinstance(s, Sub) else {}
        if nom == "Fv,Rd" and c.key == "bv_w":
            i = 1 if (w.nr - 1) * w.p1 >= (w.nc - 1) * w.p2 else 2       # la longueur du groupe : ses rangées ou ses colonnes
            out += B.beta_lf(*((w.nr, w.p1) if i == 1 else (w.nc, w.p2)), w.Lj, w.bLf, R.d_b, i)
        elif nom == "Fv,Rd":
            out += B.beta_lf(g.nr, g.p1, g.Lj, g.bLf, R.d_b)
            if "βp" in lus:
                out.append(Sub("βp", "9*d/(8*d + 3*t)", dict(d=("d", R.d_b), t=("tfo", u.t_fo)), g.bp, ""))
        elif nom == "σser":
            out.append(_aire(R, c, *s.vals["A"][:2]))
        elif nom == "Φ":
            out.append(Texte("α = " + D.fmt(lus["α"]) + " (courbe c)"))
        elif "ρ" in lus:
            out.append(SubLit("ρ", "(2*V/Vg - 1)**2", dict(V=("|VEd|", abs(R.cas[R.cas_de[c.key]].V)), Vg=("VRd,g", w.Vg)), lus["ρ"], "",
                              lit="(2·|VEd|/VRd,g (" + D.renvoi("ecg") + ") − 1)²"))
        elif nom == "Fb,ver,Rd":
            out.append(_portance_ame(R, c.key[-1]))
        if nom not in ("Fb,ver,Rd", "Fb,hor,Rd"):
            out.append(s)
    return out


def _distances_semelle(R, g):
    """(nom, de quoi, gabarit, valeurs, résultat, unité) de chaque nombre et distance du groupe de la semelle ``g``."""
    files = dict(w=("w", g.w), **(dict(p2=("p2", g.p2)) if g.m == 2 else {}))
    n1, n2, p1, e1b, jeu = ("n1", g.nr), ("n2", g.nf), ("p1", g.p1), ("e1,b", g.e1b), ("g", R.u.g_j)
    b, pas, y = dict(b=("b", R.b_P)), " - p2" if g.m == 2 else "", ["w/2", "w/2 + p2"][:g.m]
    out = [("n", "semelle", "n1*n2", dict(n1=n1, n2=n2), g.nb, ""),
           ("x", "semelle", "g/2 + e1b + (n1 - 1)*p1", dict(g=jeu, e1b=e1b, n1=n1, p1=p1), g.x_fin, "mm")]
    out += [("y", "semelle" + (f", file {j + 1}" if g.m == 2 else ""), f, files if j else dict(w=files["w"]), g.ys[j], "mm")
            for j, f in enumerate(y)]
    out.append(("e2", "semelle", "b/2 - w/2" + pas, dict(b, **files), g.e2f, "mm"))
    if g.a_e:
        out.append(("e2", "couvre-joint", "bp/2 - w/2" + pas, dict(files, bp=("bp", g.be)), g.e2e, "mm"))
    if g.a_i:
        bi = dict(b, bi=("bp,i", g.bi))
        out.append(("e2", "demi-plat", "min(b/2 - w/2" + pas + ", bi - b/2 + w/2)", dict(bi, **files), min(g.e2i_ext, g.e2i_int), "mm"))
        if g.m == 2:
            out.append(("e2", "demi-plat, file 1 au bord", "b/2 - w/2", dict(b, w=files["w"]), g.yb - g.ys[0], "mm"))
        out += [("e2'", "demi-plat, " + (f"file {j + 1} " if g.m == 2 else "") + "vers l'âme", f + " - b/2 + bi",
                 dict(bi, **(files if j else dict(w=files["w"]))), g.ys[j] - g.ya, "mm") for j, f in enumerate(y)]
    bout = dict(e1b=e1b, g=jeu)
    out.append(("p", "couvre-joint", *(("max(p1, 2*e1b + g)", dict(bout, p1=p1)) if g.nr > 1 else ("2*e1b + g", bout)), g.p_max, "mm"))
    return out


def geometrie(R):
    """Les nombres de boulons et les distances que le moteur calcule, semelle par semelle (une fois quand les deux sont les mêmes) puis dans
    l'âme ; la note garde ceux qu'elle lit (``note_a3_textes.geometrie``)."""
    w, sup, inf = R.ame, *(_distances_semelle(R, g) for g in (R.grp.s, R.grp.i))
    out = [Sub(f"{x[0]} ({x[1]}{'' if x in autre else qui})", *x[2:]) for qui, liste, autre in ((" sup.", sup, inf), (" inf.", inf, sup))
           for x in liste if liste is sup or x not in sup]
    n1, n2, p1, p2, bout = ("n1", w.nr), ("n2", w.nc), ("p1", w.p1), ("p2", w.p2), dict(g=("g", R.u.g_j), e2b=("e2,b", w.e2b))
    return out + [Sub("n (âme)", "n1*n2", dict(n1=n1, n2=n2), w.n, ""),
                  Sub("e1 (éclisse)", "(hp - (n1 - 1)*p1)/2", dict(hp=("hp", w.hp), n1=n1, p1=p1), w.e1, "mm"),
                  Sub("x1", "g/2 + e2b", bout, w.x1, "mm"),
                  Sub("x (âme)", "g/2 + e2b + (n2 - 1)*p2", dict(bout, n2=n2, p2=p2), w.x_fin, "mm"),
                  Sub("xmax", "(n2 - 1)*p2/2", dict(n2=n2, p2=p2), (w.nc - 1) * w.p2 / 2, "mm"),
                  Sub("ymax", "(n1 - 1)*p1/2", dict(n1=n1, p1=p1), (w.nr - 1) * w.p1 / 2, "mm")]


def partage(R):
    """La part de l'âme dans les efforts (SCI P398 §4.3 ; ``modele.section``) : Iw/I de M et, quand une combinaison porte un effort
    normal, Aw/A de N."""
    v = dict(h=("h", R.h_P), b=("b", R.b_P), tw=("tw", R.tw_P), tf=("tf", R.tf_P), r=("r", R.r_P), hw=("hw", R.hw_P))

    def grandeur(nom, gabarit, res, unite, *noms):
        return Sub(nom, gabarit, {k: v[k] for k in noms}, res, unite)
    out = [grandeur("hw", "h - 2*tf", R.hw_P, "mm", "h", "tf"),
           grandeur("Iw", "tw*hw**3/12", R.Iw_P, "mm⁴", "tw", "hw"),
           grandeur("I", "(b*h**3 - (b - tw)*hw**3)/12 + 0.03*r**4 + 0.2146*r**2*(hw - 0.4468*r)**2", R.I_P, "mm⁴", "b", "h", "tw", "hw", "r"),
           Sub("Iw/I", "a/b", dict(a=("Iw", R.Iw_P), b=("I", R.I_P)), R.kM_w, "")]
    if any(c.N for c in R.cas):
        out += [grandeur("Aw", "hw*tw", R.Aw_P, "mm²", "hw", "tw"),
                grandeur("A", "2*b*tf + hw*tw + (4 - pi)*r**2", R.A_P, "mm²", "b", "tf", "hw", "tw", "r"),
                Sub("Aw/A", "a/b", dict(a=("Aw", R.Aw_P), b=("A", R.A_P)), R.kN_w, "")]
    return out


def _signature(s):
    return s.nom, s.template, tuple(sorted(s.vals.items())), s.res, s.unit


def reference(c):
    """La clé du chapitre de référence de ``c`` : le cisaillement des boulons de sa semelle (« bv_f », « bv_s »,
    « bv_i ») ou du groupe d'âme (« bv_w ») ; None pour les vérifications qui ne reprennent rien."""
    if c.grp in (synthese.G_BS, synthese.G_CJ, synthese.G_SE, synthese.G_ELS) and c.key[-2:] in ("_f", "_s", "_i"):
        return "bv" + c.key[-2:]
    if c.grp in (synthese.G_BA, synthese.G_EC):
        return "bv_w"
    return None


def _reprises(R, c, lignes):
    """Les lignes de ``c`` IDENTIQUES à celles du chapitre de référence (``reference``) ne sont pas réécrites ; une
    ligne de texte donne celles que la suite du calcul reprend, et le titre du chapitre qui les calcule."""
    ref = reference(c)
    if ref is None or ref == c.key or ref not in R.ck or not R.ck[ref].active:
        return lignes
    vues = {_signature(s) for s in _lignes(R, R.ck[ref]) if isinstance(s, Sub)}
    gardees = [s for s in lignes if not (isinstance(s, Sub) and _signature(s) in vues)]
    if len(gardees) == len(lignes):
        return lignes
    reprises = [s for s in lignes if isinstance(s, Sub) and _signature(s) in vues]
    lus = {v[0] for s in gardees if isinstance(s, Sub) for v in s.vals.values()} | {FIN.get(_base(c.key), ("", "", ""))[1]}
    citees = [s for s in reprises if s.nom in lus] or reprises[-1:]
    txt = " ; ".join(s.nom + " = " + D.resultat_a3(s) for s in citees)
    return [Texte(txt + " (" + D.renvoi(ref) + ")")] + gardees


def developpement(R, c):
    """Le développement de la vérification ``c`` (active) : les lignes que le moteur a écrites pour la combinaison qui
    la gouverne, au contrat du gabarit, sans celles que son chapitre de référence a déjà écrites."""
    base = _base(c.key)
    lignes = _detail(R, c, _reprises(R, c, _lignes(R, c)))
    quoi, ed, rd = FIN.get(base, (c.grp, "Ed", "Rd"))
    if base in ("cte", "cti", "stn"):
        lignes.append(_min_traction(lignes, c))
    if base in ("cte", "cti", "cce", "cci"):          # la part d'un jeu de plats ; sinon |F| (F < 0 en compression)
        ed = "Fp" if _par_nom(lignes, "Fp") is not None else ("F" if base in ("cte", "cti") else "|F|")
    if base in ("cce", "cci"):
        rd = "Nb,Rd" if _par_nom(lignes, "Nb,Rd") is not None else "Nc,Rd"
    if base in ("cbe", "cbi", "sbl", "abl"):
        ed = _ed_bloc(lignes, base, R)
    if base in ("gl", "gl_w"):
        ed = "Fv,Ed,ser" if str(R.u.cat) == "B" else "Fv,Ed"
        quoi, rd = ("Boulon de semelle" if base == "gl" else "Boulon d'âme"), "Fs,Rd"
    if base in ("evm", "avm"):                        # la limite fy/γM0 : au chapitre 1, pas réécrite ici
        lignes = [s for s in lignes if not (isinstance(s, Sub) and s.nom == "fy/γM0")]
    ou = OU.get(base, c.label)
    if base in ("pde", "pdi"):                        # (le plafond d'une seule rangée : la clause demande deux rondelles)
        g = _groupe(R, c)
        if pieces.une_rangee(g.nr, g.plans):
            ou += " ; " + pieces.MOT_UNE_RANGEE
    if c.vals:
        ou = c.vals + " : " + ou
    sig = _par_nom(lignes, "Σ") if c.unit == "-" else None
    if sig is not None and c.Rd == 1:
        # une interaction sans unité (Rd = 1) : la dernière ligne EST son taux, « η = |VEd|/Veff,Rd = 88/361,6 =
        # 24,3 % » — plus de « Σ = 0,2434 » suivi de « η = Σ/limite = 0,2434/1 » (relecture NA3 du 13/12/2026)
        f = D.fin(c, quoi, ed, rd)
        eta = D.Taux("η", sig.template, sig.vals, c.eta, "", -1, bool(c.ok))
        return D.Developpement(c.key, ou, [s for s in lignes if s is not sig], D.Fin(f.quoi, f.ed, f.rd, eta))
    return D.Developpement(c.key, ou, lignes, D.fin(c, quoi, ed, rd))


# ce qui limite Mj,Rd (``verifs.moment_semelle`` le nomme) : la vérification qui écrit cette résistance, son symbole
LIMITES_MJ = {"cisaillement des boulons": ("bv", "Fv,Rd"), "pression diamétrale dans la semelle": ("pdf", "Fb,Rd"),
              "glissement à l'ELU": ("gl", "Fs,Rd"), "pression diamétrale – couvre-joint extérieur": ("pde", "Fb,Rd"),
              "pression diamétrale – demi-plats intérieurs": ("pdi", "Fb,Rd"), "traction – couvre-joint extérieur": ("cte", "Nt,Rd"),
              "traction – demi-plats intérieurs": ("cti", "Nt,Rd"), "compression – couvre-joint extérieur": ("cce", "Nc,Rd"),
              "compression – demi-plats intérieurs": ("cci", "Nc,Rd"), "rupture de bloc – couvre-joint extérieur": ("cbe", "Veff,Rd"),
              "rupture de bloc – demi-plats intérieurs": ("cbi", "Veff,Rd"), "rupture de bloc de la semelle": ("sbl", "Veff,Rd"),
              "section nette de la semelle": ("stn", "Nt,Rd")}


def _traction(R, g, base):
    """Nt,Rd de la semelle ou d'un jeu de couvre-joints, quand aucune combinaison ne le tend : les lignes de ``verifs.semelle``."""
    u, p = R.u, base[-1]
    if base == "stn":
        b, t, n, fy, fu, k, (Npl, Nu, Nnet) = ("b", R.b_P), ("tf", R.tf_P), g.nf, R.fy_P, R.fu_P, "", (g.Npl_f, g.Nu_f, g.Nnet_f)
    else:
        r = g["res_" + p]
        b, n, k = (("bp", g.be), g.nf, "") if p == "e" else (("bp,i", g.bi), g.m, "2*")
        t, fy, fu, (Npl, Nu, Nnet) = ("tp", g["t" + p]), g["fy_" + p], g["fu_" + p], (r["Npl"], r["Nu"], r["Nnet"])
    v = dict(b=b, t=t, n=("n2", n), d0=("d0", R.d_0), fy=("fy", fy), fu=("fu", fu), gM0=("γM0", u.gamma_M0), gM2=B.gamma_net(u))

    def ligne(nom, gabarit, res):
        return Sub(nom, gabarit, D.lus(gabarit, v), res, "kN")
    return [ligne("Npl,Rd", k + "b*t*fy/gM0/1000", Npl), ligne("Nu,Rd", "0.9*" + k + "(b - n*d0)*t*fu/gM2/1000", Nu)] + (
        [ligne("Nnet,Rd", k + "(b - n*d0)*t*fy/gM0/1000", Nnet)] if str(u.cat) == "C" else [])


def informations(R):
    """« Résistance du joint en flexion » : Mpl,Rd et Mj,Rd, que la conclusion compare (``moteur._classement``, ``verifs.moment_semelle``) ;
    la résistance qui limite le joint, reprise de sa vérification, écrite ici quand aucune combinaison ne l'emploie."""
    cl = R.get("classe")
    if not (cl and cl.defini):
        return []
    u, X = R.u, {"supérieure": "s", "inférieure": "i"}[cl.pire.semelle]
    g, (base, nom), q = R.grp[X], LIMITES_MJ[cl.pire.limite], "_f" if R.sym else "_" + X
    plats = g.get("res_" + base[-1]) if base in ("pde", "pdi", "cte", "cti", "cce", "cci", "cbe", "cbi") else None
    bloc = min((b for b in (g.blocs_f if base == "sbl" else plats["blocs"])), key=lambda b: b["Veff"] / b["part"]) if "b" in base[:2] and (
        base != "bv") else None
    v = bloc["Veff"] if bloc else {"bv": g.Fv_b, "pdf": g.pf["Fb"], "gl": g.Fs_b, "stn": g.Nt_f}.get(base) or (
        plats["pd"]["Fb"] if base[:2] == "pd" else plats["Nt"] if base[:2] == "ct" else plats["Nc"])

    def active(cle):
        return cle in R.ck and R.ck[cle].active
    if active(base + q) and abs(R.ck[base + q].Rd - v) < 1e-9 * abs(v):
        lignes = [B.reprise(nom, v, "kN", base + q)]
    elif base in ("cte", "cti", "stn"):
        lignes = _traction(R, g, base)
        lignes.append(_min_traction(lignes, AttrDict(Rd=v)))
    else:
        lignes = [Texte(nom + " = " + D.fmt(v) + " kN (" + cl.pire.limite + ")")]
    # l'effort de la semelle : n boulons, les deux jeux de plats (dehors et dedans), les deux demi-plats, la part des boulons du bloc
    k = (1 if plats is None or g.part == 1 else 2) * (2 if base == "cbi" else 1)
    gabarit, t = (f"{k}*" if k > 1 else "") + ("n*" if base in ("bv", "pdf", "gl", "pde", "pdi") else "") + "F", dict(F=(nom, v), n=("n", g.nb))
    if bloc and bloc["part"] != 1:
        gabarit, t["part"] = gabarit + "/part", ("part des boulons du bloc", bloc["part"])
    if base != "stn" and R.bras.court:
        gabarit, t["z"] = gabarit + "*z/1000", ("z", R.bras.z)
        lignes.append(B.reprise("z", R.bras.z, "mm", "bv" + q) if active("bv" + q) else Texte("z = " + D.fmt(R.bras.z) + " mm"))
    else:
        gabarit, t["h"], t["tf"] = gabarit + "*(h - tf)/1000", ("h", R.h_P), ("tf", R.tf_P)
    section = {f: (f, x) for f, x in (("h", R.h_P), ("b", R.b_P), ("tw", R.tw_P), ("tf", R.tf_P), ("r", R.r_P), ("hw", R.hw_P))}
    return [("flexion", "Résistance du joint en flexion", "EC3 §5.2.3", "Limitée par : " + cl.pire.limite + ", semelle " + cl.pire.semelle, [
        SubLit("Wpl", "(tw*h**2/4 + (b - tw)*(h - tf)*tf + (4 - pi)/2*r**2*hw + (3*pi - 10)/3*r**3)/1e3", section, R.Wpl_P / 1e3, "cm³", None,
               "tw·h²/4 + (b − tw)·(h − tf)·tf + (4 − π)/2·r²·hw + (3·π − 10)/3·r³"),
        Sub("Mpl,Rd", "W*fy/gM0/1e3", dict(W=("Wpl", R.Wpl_P / 1e3), fy=("fy", R.fy_P), gM0=("γM0", u.gamma_M0)), cl.Mpl, "kNm"), *lignes,
        Sub("Mj,Rd", gabarit, D.lus(gabarit, t), cl.Mj, "kNm")])]


def limites(R):
    """« Limites » : les poutres, les couvre-joints de chaque semelle, les éclisses d'âme (fy/γM0, fy/(√3·γM0),
    fu/γM2,net), les boulons (αv·fub/γM2, par plan)."""
    u = R.u
    out = B.limites_acier(B.designation("Poutres", u.profil_P, u.nuance_P, R.fy_P, R.fu_P), R.fy_P, R.fu_P, u)
    for g in ([R.grp.s] if R.sym else [R.grp.s, R.grp.i]):
        de = "" if R.sym else " – semelle " + g.qui
        for p, nom in (("e", "Couvre-joint extérieur"), ("i", "Demi-plats intérieurs")):
            if not g["a_" + p]:
                continue
            fy, fu = g["fy_" + p], g["fu_" + p]
            piece = B.designation(nom + de, "", u["nuance_" + g.K], fy, fu) + ", tp = " + D.fmt(g["t" + p]) + " mm"
            out += B.limites_acier(piece, fy, fu, u)
    w = R.ame
    out += B.limites_acier(B.designation("Éclisses d'âme", "", u.nuance_w, w.fy, w.fu) + ", tp = " + D.fmt(w.tp) + " mm",
                           w.fy, w.fu, u)
    out += B.limite_boulons(R, "Boulons " + str(R.boulon) + " " + str(u.classe_boulon))
    return out
