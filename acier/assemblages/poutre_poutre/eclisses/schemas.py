# -*- coding: utf-8 -*-
"""Dessins du joint par éclisses — élévation, vue en plan d'un couvre-joint, coupe transversale, efforts dans les
boulons. Le KIT de dessin (primitives, feuille de cotation, styles, rendu SVG) est celui de la famille, réutilisé tel
quel ; seules les SCÈNES sont propres à cet assemblage.

Repère de l'élévation : x le long de la poutre, l'axe du joint en x = 0 ; y vers le bas, le dessus de la poutre en
y = 0. Les cotes portent le symbole de leur saisie (``key`` : la clé de l'entrée, pour l'éditer sur le dessin) ; le
groupe de la semelle inférieure n'est coté à part que s'il diffère de celui du haut.

La vue « efforts » dessine ce que le moteur a calculé (``R.cas``) : sur chaque boulon d'âme l'effort qu'il applique
aux ÉCLISSES — le corps libre du dessin —, flèche à l'échelle, le plus chargé cerclé et chiffré ; dans les
couvre-joints de chaque semelle leur effort et sa part par boulon. Rien n'y est recalculé.
"""
import math

from acier import ecriture as EC
from acier.formats import F
from acier.assemblages import ed_saisi as ES
from ..doubles_cornieres.schemas import (            # kit partagé
    Options, Feuille, _rect, _poly, _path, _circle, _text, _group, _hachures, _rect_rompu, _section_I, _boulon_travers)

# Plan de principe : grandeurs calculées admises (une seule fois chacune)
FABRICATION_CALC = frozenset({"Lp_s", "Lp_i", "Lp_w", "e1_w", "e2e_s", "e2e_i"})
SEMELLES = (("s", "supérieure"), ("i", "inférieure"))


def options_ecran(R, lvl=1, hl=None):
    """Options de l'écran : cotes modifiables cliquables, poignées des groupes, sans cartouche."""
    return Options(lvl=lvl, interactive=True, hl=hl, editables=True, poignees=True, cartouche=False, notation={}, locked=None)


def options_rapport():
    return Options(lvl=1, interactive=False, hl=None, locked=None, cartouche=False, notation={})


def options_fabrication(exclure=frozenset(), fs_force=0.0):
    return Options(lvl=1, interactive=False, cartouche=False, fabrication=True, exclure=frozenset(exclure),
                   fs_force=fs_force, notation={}, fabrication_calc=FABRICATION_CALC)


# ------------------------------------------------------------------ outils
def _chaud(opt):
    hot = (opt.hl or {}).get("elems") or set()
    return lambda k: ["hot"] if k in hot else []


def _poseur(opt, s):
    """``piece(groupe, primitives)`` : un groupe cliquable (il ouvre le champ ou le sélecteur de la pièce) à l'écran."""
    def piece(grp, prims, **attrs):
        if opt.poignees and prims:
            s.append(_group(["pc", "ed"], prims, grp=grp, **attrs))
        else:
            s.extend(prims)
    return piece


def _etiquette(s, x, y, txt, fs):
    w = len(str(txt)) * fs * 0.56
    hit = _rect(["hit"], -w / 2 - 0.3 * fs, -1.05 * fs, w + 0.6 * fs, 1.42 * fs)
    hit["rx"] = 0.2 * fs
    s.append(_group(["fzl"], [hit, _text([], None, None, txt, fs)], x=x, y=y, rot=0))


def _fleche(s, p, q, fs):
    """Flèche d'effort de ``p`` vers ``q`` (la pointe en ``q``)."""
    (x0, y0), (x1, y1) = p, q
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-6:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    hl, hw = min(1.0 * fs, 0.45 * L), min(0.38 * fs, 0.17 * L)
    s.append(_path(["fz"], [[(x0, y0), (x1 - ux * hl * 0.6, y1 - uy * hl * 0.6)]]))
    s.append(_poly(["fzh"], [(x1, y1), (x1 - ux * hl + nx * hw, y1 - uy * hl + ny * hw),
                             (x1 - ux * hl - nx * hw, y1 - uy * hl - ny * hw)]))


def _files(g):
    """Les ordonnées des files d'une semelle en plan (l'axe de l'âme en 0) : deux, ou quatre."""
    return sorted([-y for y in g.ys] + list(g.ys))


def _faces(R, g):
    """(face du dehors, face du dedans) du paquet serré par un boulon de la semelle ``g`` — ordonnées de l'élévation."""
    h, tf, haut = R.h_P, R.tf_P, g.X == "s"
    dehors = (-g.te if g.a_e else 0.0) if haut else (h + (g.te if g.a_e else 0.0))
    dedans = (tf + (g.ti if g.a_i else 0.0)) if haut else (h - tf - (g.ti if g.a_i else 0.0))
    return dehors, dedans


def _texte_groupe(R, quoi):
    """« 2 × 2 » : files × rangées d'un groupe de semelle ; rangées × colonnes du groupe d'âme."""
    if quoi == "w":
        return str(R.ame.nr) + " × " + str(R.ame.nc)
    return str(R.grp[quoi].nf) + " × " + str(R.grp[quoi].nr)


def _feuille_elevation(R, opt, poignees=False):
    """(demi-longueur dessinée des poutres, taille du texte, feuille) ; ``poignees`` : la place des « + / − » des
    groupes de boulons, à gauche des poutres (semelles) et à droite (âme), entre le dessin et ses cotes."""
    X = max(R.grp.s.Lp, R.grp.i.Lp, R.ame.Lp) / 2 + max(0.28 * R.h_P, 70)
    bb = dict(x1=-X, x2=X, y1=_faces(R, R.grp.s)[0] - 1.4 * R.d_b, y2=_faces(R, R.grp.i)[0] + 1.4 * R.d_b)
    fs = opt.fs_force or max((bb["x2"] - bb["x1"] + 260) / 44, 9)
    if poignees and opt.poignees:
        S0 = Feuille(bb, fs, opt)
        bb["x1"] -= 0.8 * fs + max(S0.largeur_poignees(_texte_groupe(R, X_)) for X_ in ("s", "i"))
        bb["x2"] += 0.8 * fs + S0.largeur_poignees(_texte_groupe(R, "w"))
    return X, fs, Feuille(bb, fs, opt)


def _corps_elevation(R, opt, S, s, fs, X, cotes=True):
    """Les deux poutres bout à bout, les couvre-joints, l'éclisse de devant, les boulons ; les cotes si ``cotes``."""
    h, tf, r, g, w = R.h_P, R.tf_P, R.r_P, R.u.g_j, R.ame
    hc, piece = _chaud(opt), _poseur(opt, s)
    for sg, bord in ((-1, "L"), (1, "R")):
        x0, x1 = (sg * X, sg * g / 2) if sg < 0 else (sg * g / 2, sg * X)
        pr = [_poly(["ps"] + hc("beam"), _rect_rompu(x0, 0, x1 - x0, h, {bord}, 0.55 * fs)),
              _path(["fl2"], [[(x0, tf), (x1, tf)], [(x0, h - tf), (x1, h - tf)]])]
        if r > 0:
            pr.append(_path(["flr"], [[(x0, tf + r), (x1, tf + r)], [(x0, h - tf - r), (x1, h - tf - r)]]))
        piece("beamP", pr)
    yw = (h - w.hp) / 2
    piece("ecl", [_rect(["co"] + hc("ecl"), -w.Lp / 2, yw, w.Lp, w.hp)])
    for X_, _nom in SEMELLES:
        gs, haut = R.grp[X_], X_ == "s"
        dehors, dedans = _faces(R, gs)
        if gs.a_e:
            piece("cje_" + gs.K, [_rect(["co"] + hc("cje_" + X_), -gs.Lp / 2, -gs.te if haut else h, gs.Lp, gs.te)])
        if gs.a_i:
            piece("cji_" + gs.K, [_rect(["co"] + hc("cji_" + X_), -gs.Lp / 2, tf if haut else h - tf - gs.ti, gs.Lp, gs.ti)])
        bo = []
        for sg in (-1, 1):
            for x in gs.xs:
                bo += _boulon_travers(["bo"] + hc("bolts_" + X_), "y", dedans, dehors, sg * x, R.d_b, R.d_w)
        sens = 1 if haut else -1
        bo.append(_path(["ax"], [[(sg * x, dehors - sens * 1.2 * R.d_b), (sg * x, dedans + sens * 1.5 * R.d_b)]
                                 for sg in (-1, 1) for x in gs.xs]))
        piece("bolts", bo)
    bw = []
    rangs = [h / 2 + y for y in w.ys]
    for sg in (-1, 1):
        for x in w.xs:
            for y in rangs:
                bw.append(_circle(["bw"], sg * x, y, R.d_w / 2))
                bw.append(_circle(["bo"] + hc("bolts_w"), sg * x, y, R.d_0 / 2))
    dep = R.d_w / 2 + 5
    bw.append(_path(["ax"], [[(sg * w.xs[0] - sg * dep, y), (sg * w.xs[-1] + sg * dep, y)] for sg in (-1, 1) for y in rangs]
                    + [[(sg * x, rangs[0] - dep), (sg * x, rangs[-1] + dep)] for sg in (-1, 1) for x in w.xs]))
    piece("bolts", bw)
    s.append(_path(["ax"], [[(0, S.bb["y1"] - 1.2 * fs), (0, S.bb["y2"] + 1.2 * fs)]]))
    if not cotes:
        return rangs
    # ---- cotes : la semelle supérieure au-dessus (côté droit) ; au-dessous, la semelle inférieure si elle diffère,
    # ---- sinon l'âme ; l'âme à droite (verticales) et, si la semelle inférieure est cotée, à gauche du bas
    gs = R.grp.s
    o = _faces(R, gs)[0]
    S.dim(dict(id="g_j", side="T", a=-g / 2, b=g / 2, o1=o, o2=o, sym="g", val=g, key="g_j", lvl=1, out="lo"))
    for X_, side in (("s", "T"),) + ((("i", "B"),) if not R.sym else ()):
        gs = R.grp[X_]
        o, k = _faces(R, gs)[0], gs.K
        S.dim(dict(id="e1b_" + k, side=side, a=g / 2, b=gs.xs[0], o1=o, o2=o, sym="e1,b", val=gs.e1b, key="e1b_" + k, lvl=1))
        for j in range(1, len(gs.xs)):
            S.dim(dict(id="p1_" + k, side=side, a=gs.xs[j - 1], b=gs.xs[j], o1=o, o2=o, sym="p1", val=gs.p1, key="p1_" + k, lvl=1))
        S.dim(dict(id="e1_" + k, side=side, a=gs.xs[-1], b=gs.Lp / 2, o1=o, o2=o, sym="e1", val=gs.e1, key="e1_" + k, lvl=1))
        S.dim(dict(id="Lp_" + k, side=side, a=-gs.Lp / 2, b=gs.Lp / 2, o1=o, o2=o, sym="L", val=gs.Lp, lvl=1, calc=1))
    for X_, _nom in (SEMELLES if not R.sym else SEMELLES[:1]):
        gs, txt = R.grp[X_], _texte_groupe(R, X_)
        # (trois étages de 1,55·fs : la pile reste dans la hauteur de la poutre, celle du bas sous celle du haut)
        S.poignees(-X - 0.5 * fs - S.largeur_poignees(txt) / 2, 1.7 * fs if X_ == "s" else max(h - 1.7 * fs, 5.4 * fs), "G" + gs.K,
                   "nr_" + gs.K, txt, bool(hc("bolts_" + X_)))
    # l'âme : horizontales sous la poutre (côté gauche si la semelle inférieure occupe la droite), verticales à droite
    sg = -1
    S.dim(dict(id="e2b_w", side="B", a=sg * w.xs[0], b=sg * g / 2, o1=rangs[-1], o2=h, sym="e2,b", val=w.e2b, key="e2b_w", lvl=1))
    for j in range(1, len(w.xs)):
        S.dim(dict(id="p2_w", side="B", a=sg * w.xs[j], b=sg * w.xs[j - 1], o1=rangs[-1], o2=rangs[-1], sym="p2", val=w.p2,
                   key="p2_w", lvl=1))
    S.dim(dict(id="e2_w", side="B", a=sg * w.Lp / 2, b=sg * w.xs[-1], o1=yw + w.hp, o2=rangs[-1], sym="e2", val=w.e2, key="e2_w",
               lvl=1, out="lo"))
    if R.sym:
        S.dim(dict(id="Lp_w", side="B", a=-w.Lp / 2, b=w.Lp / 2, o1=yw + w.hp, o2=yw + w.hp, sym="L", val=w.Lp, lvl=1, calc=1))
    xr = w.Lp / 2
    S.dim(dict(id="e1_w", side="R", a=yw, b=rangs[0], o1=xr, o2=w.xs[-1], sym="e1", val=w.e1, lvl=2, calc=1, out="lo"))
    for i in range(1, len(rangs)):
        S.dim(dict(id="p1_w", side="R", a=rangs[i - 1], b=rangs[i], o1=w.xs[-1], o2=w.xs[-1], sym="p1", val=w.p1, key="p1_w", lvl=1))
    S.dim(dict(id="hp_w", side="R", a=yw, b=yw + w.hp, o1=xr, o2=xr, sym="hp", val=w.hp, key="hp_w", lvl=1))
    S.dim(dict(id="h", side="L", a=0, b=h, o1=-X, o2=-X, sym="h", val=h, lvl=2, calc=1))
    S.poignees(X + 0.5 * fs + S.largeur_poignees(_texte_groupe(R, "w")) / 2, h / 2, "Gw", "nr_w", _texte_groupe(R, "w"),
               bool(hc("bolts_w")))
    return rangs


# ------------------------------------------------------------------ élévation
def elevation(R, opt):
    """Élévation : les deux poutres bout à bout, les couvre-joints de semelle, l'éclisse d'âme de devant, les boulons."""
    X, fs, S = _feuille_elevation(R, opt, poignees=True)
    s = []
    _corps_elevation(R, opt, S, s, fs, X)
    return S.finish(s, None, "Élévation cotée du joint de continuité par éclisses boulonnées")


# ------------------------------------------------------------------ efforts
def efforts(R, opt, cas=None):
    """Les EFFORTS de la combinaison ``cas`` (indice dans ``R.cas`` ; None : celle qui gouverne) : l'élévation sans
    cote, l'effort de chaque boulon d'âme sur les éclisses, l'effort de chaque couvre-joint."""
    X, fs, S = _feuille_elevation(R, opt)
    s = []
    _corps_elevation(R, opt, S, s, fs, X, cotes=False)
    if not R.cas:
        return S.finish(s, None, "Efforts dans les boulons : aucune combinaison")
    c = R.cas[cas if cas is not None and 0 <= cas < len(R.cas) else R.cas_gouv]
    w, h = R.ame, R.h_P
    fmax = max(b["f"] for b in c.tab) if c.tab else 0.0
    xc = w.xs[0] + (w.xs[-1] - w.xs[0]) / 2
    if fmax > 1e-9:
        ech = 0.85 * min(w.p1 if w.nr > 1 else w.hp, w.p2 if w.nc > 1 else w.hp) / fmax        # mm de dessin par kN
        pire = max(c.tab, key=lambda b: b["f"])
        for b in c.tab:
            x, y = b["cote"] * xc + b["x"], h / 2 + b["y"]
            _fleche(s, (x, y), (x + b["fx"] * ech, y + b["fz"] * ech), fs)
            if b is pire:
                s.append(_circle(["gv"], x, y, R.d_0 / 2 + 2))
                s.append(_circle(["gvd"], x, y, 2.2))
                txt = EC.milliers(F(b["f"], 1)) + " kN"
                s.append(_path(["ax"], [[(x + R.d_0 / 2 + 3, y), (X + 0.9 * fs, y)]]))
                _etiquette(s, X + 1.4 * fs + S.tw(txt) / 2, y + 0.35 * fs, txt, fs)
                S.ex["x2"] = max(S.ex["x2"], X + 1.8 * fs + S.tw(txt))
    # les semelles : l'effort passe par le couvre-joint (traction : il est tiré vers ses bouts ; compression : poussé)
    for X_, _nom in SEMELLES:
        gs, Fs = R.grp[X_], (c.F_s if X_ == "s" else c.F_i)
        if Fs is None or abs(Fs) < 1e-9:                      # (None : un effort de la combinaison manque)
            continue
        dehors, dedans = _faces(R, gs)
        y = (dehors + (0 if X_ == "s" else h)) / 2 if gs.a_e else (dedans + (R.tf_P if X_ == "s" else h - R.tf_P)) / 2
        L = gs.Lp / 2
        for sg in (-1, 1):
            a, b_ = (sg * (L + 0.6 * fs), sg * (L + 3.4 * fs)) if Fs >= 0 else (sg * (L + 3.4 * fs), sg * (L + 0.6 * fs))
            _fleche(s, (a, y), (b_, y), fs)
        # son étiquette AU-DESSUS (semelle supérieure) ou AU-DESSOUS du dessin, centrée : à côté des flèches, elle
        # doublait la largeur du dessin, qui devenait illisible au téléphone et dans la colonne de la note
        # (réunion de l'étape 5) les milliers à l'espace fine, comme les cotes et les tableaux : « compression 1 556,4 kN »
        txt = (("traction " if Fs >= 0 else "compression ") + EC.milliers(F(abs(Fs), 1)) + " kN · " + EC.milliers(F(abs(Fs) / gs.nb, 1))
               + " kN par boulon")
        cote, demi = ("T" if X_ == "s" else "B"), S.tw(txt) * 0.54
        p = S.pos(cote, S.slot(cote, -demi, demi))
        _etiquette(s, 0, p + (0.3 if cote == "B" else -0.1) * fs, txt, fs)
        S.ex["x1"] = min(S.ex["x1"], -L - 3.8 * fs, -demi)
        S.ex["x2"] = max(S.ex["x2"], L + 3.8 * fs, demi)
    S.name("T", 0, c.nom + " · M = " + ES.saisie(c.M, 2) + " kN·m · V = " + ES.saisie(c.V, 1) + " kN · N = "
           + ES.saisie(c.N, 1) + " kN")
    return S.finish(s, None, "Efforts dans les boulons et les couvre-joints, combinaison " + c.nom)


# ------------------------------------------------------------------ vue en plan
def plan(R, opt, X_="s"):
    """Vue en plan du couvre-joint de la semelle ``X_`` : la semelle des deux poutres vue de dehors, le plat extérieur,
    les demi-plats intérieurs en trait caché, les boulons."""
    b, g, tw = R.b_P, R.u.g_j, R.tw_P
    gs = R.grp[X_]
    k, L = gs.K, gs.Lp
    hc, s = _chaud(opt), []
    piece = _poseur(opt, s)
    Xp = L / 2 + max(0.22 * b, 60)
    demi = max(b, gs.be if gs.a_e else 0.0) / 2
    bb = dict(x1=-Xp, x2=Xp, y1=-demi, y2=demi)
    fs = opt.fs_force or max((bb["x2"] - bb["x1"] + 260) / 44, 9)
    S = Feuille(bb, fs, opt)
    for sg, bord in ((-1, "L"), (1, "R")):
        x0, x1 = (sg * Xp, sg * g / 2) if sg < 0 else (sg * g / 2, sg * Xp)
        piece("beamP", [_poly(["sfs"] + hc("beam"), _rect_rompu(x0, -b / 2, x1 - x0, b, {bord}, 0.55 * fs)),
                        _path(["hd"], [[(x0, -tw / 2), (x1, -tw / 2)], [(x0, tw / 2), (x1, tw / 2)]])])
    if gs.a_e:
        piece("cje_" + k, [_rect(["co"] + hc("cje_" + X_), -L / 2, -gs.be / 2, L, gs.be)])
    if gs.a_i:
        piece("cji_" + k, [_path(["hd"] + hc("cji_" + X_), [[(-L / 2, sg * gs.ya), (L / 2, sg * gs.ya)] for sg in (-1, 1)]
                                 + ([[(sg * L / 2, t * gs.ya), (sg * L / 2, t * gs.yb)] for sg in (-1, 1) for t in (-1, 1)]
                                    if not gs.a_e else []))])
    ys, bo = _files(gs), []
    for sg in (-1, 1):
        for x in gs.xs:
            for y in ys:
                bo.append(_circle(["bw"], sg * x, y, R.d_w / 2))
                bo.append(_circle(["bo"] + hc("bolts_" + X_), sg * x, y, R.d_0 / 2))
    dep = R.d_w / 2 + 5
    bo.append(_path(["ax"], [[(-gs.xs[-1] - dep, y), (gs.xs[-1] + dep, y)] for y in ys]
                    + [[(sg * x, ys[0] - dep), (sg * x, ys[-1] + dep)] for sg in (-1, 1) for x in gs.xs]))
    piece("bolts", bo)
    s.append(_path(["ax"], [[(0, -demi - 1.2 * fs), (0, demi + 1.2 * fs)]]))
    bord = -(gs.be / 2 if gs.a_e else b / 2)
    S.dim(dict(id="e1b_" + k, side="T", a=g / 2, b=gs.xs[0], o1=bord, o2=ys[0], sym="e1,b", val=gs.e1b, key="e1b_" + k, lvl=1))
    for j in range(1, len(gs.xs)):
        S.dim(dict(id="p1_" + k, side="T", a=gs.xs[j - 1], b=gs.xs[j], o1=ys[0], o2=ys[0], sym="p1", val=gs.p1, key="p1_" + k, lvl=1))
    S.dim(dict(id="e1_" + k, side="T", a=gs.xs[-1], b=L / 2, o1=ys[0], o2=bord, sym="e1", val=gs.e1, key="e1_" + k, lvl=1))
    S.dim(dict(id="Lp_" + k, side="B", a=-L / 2, b=L / 2, o1=-bord, o2=-bord, sym="L", val=L, lvl=1, calc=1))
    xr = L / 2
    if gs.a_e:
        S.dim(dict(id="e2e_" + k, side="R", a=-gs.be / 2, b=ys[0], o1=xr, o2=gs.xs[-1], sym="e2", val=gs.e2e, lvl=1, calc=1))
    else:
        S.dim(dict(id="e2f_" + k, side="R", a=-b / 2, b=ys[0], o1=Xp, o2=gs.xs[-1], sym="e2", val=gs.e2f, lvl=1, calc=1))
    for j in range(1, len(ys)):
        milieu = j == len(ys) // 2
        S.dim(dict(id=("w_" if milieu else "p2_") + k, side="R", a=ys[j - 1], b=ys[j], o1=gs.xs[-1], o2=gs.xs[-1],
                   sym="w" if milieu else "p2", val=ys[j] - ys[j - 1], key=("w_" if milieu else "p2_") + k, lvl=1))
    if gs.a_e:
        S.dim(dict(id="bpe_" + k, side="L", a=-gs.be / 2, b=gs.be / 2, o1=-L / 2, o2=-L / 2, sym="bp", val=gs.be, key="bpe_" + k, lvl=1))
    if gs.a_i:
        S.dim(dict(id="bpi_" + k, side="L", a=gs.ya, b=gs.yb, o1=-L / 2, o2=-L / 2, sym="bp,i", val=gs.bi, key="bpi_" + k,
                   lvl=1 if not gs.a_e else 2))
    S.dim(dict(id="b", side="L", a=-b / 2, b=b / 2, o1=-Xp, o2=-Xp, sym="b", val=b, lvl=2, calc=1))
    return S.finish(s, None, "Vue en plan du couvre-joint de la semelle " + dict(SEMELLES)[X_])


# ------------------------------------------------------------------ coupe
def coupe(R, opt):
    """Coupe transversale dans une rangée de boulons : la section en I, les couvre-joints (extérieur, demi-plats
    intérieurs), les deux éclisses d'âme, les boulons de profil."""
    b, h, tw, tf, r, w = R.b_P, R.h_P, R.tw_P, R.tf_P, R.r_P, R.ame
    hc, s = _chaud(opt), []
    piece = _poseur(opt, s)
    demi = max([b] + [gs.be for gs in R.grp.values() if gs.a_e]) / 2
    bb = dict(x1=-demi, x2=demi, y1=_faces(R, R.grp.s)[0] - 1.4 * R.d_b, y2=_faces(R, R.grp.i)[0] + 1.4 * R.d_b)
    fs = opt.fs_force or max((bb["x2"] - bb["x1"] + 260) / 34, 9)
    S = Feuille(bb, fs, opt)
    sec = _section_I(b, h, tw, tf, r)
    piece("beamP", [_poly(["pp"] + hc("beam"), sec), _path(["ht"], _hachures(sec))])

    def plat(x, y, larg, t, chaud):
        pts = [(x, y), (x + larg, y), (x + larg, y + t), (x, y + t)]
        return [_poly(["co"] + chaud, pts), _path(["ht", "htc"], _hachures(pts))]

    for X_, _nom in SEMELLES:
        gs, haut = R.grp[X_], X_ == "s"
        dehors, dedans = _faces(R, gs)
        if gs.a_e:
            piece("cje_" + gs.K, plat(-gs.be / 2, -gs.te if haut else h, gs.be, gs.te, hc("cje_" + X_)))
        if gs.a_i:
            yi = tf if haut else h - tf - gs.ti
            piece("cji_" + gs.K, plat(gs.ya, yi, gs.bi, gs.ti, hc("cji_" + X_)) + plat(-gs.yb, yi, gs.bi, gs.ti, hc("cji_" + X_)))
        bo, sens = [], (1 if haut else -1)
        for y in _files(gs):
            bo += _boulon_travers(["bo"] + hc("bolts_" + X_), "y", dedans, dehors, y, R.d_b, R.d_w)
        bo.append(_path(["ax"], [[(y, dehors - sens * 1.2 * R.d_b), (y, dedans + sens * 1.5 * R.d_b)] for y in _files(gs)]))
        piece("bolts", bo)
    yw = (h - w.hp) / 2
    piece("ecl", plat(tw / 2, yw, w.tp, w.hp, hc("ecl")) + plat(-tw / 2 - w.tp, yw, w.tp, w.hp, hc("ecl")))
    bo = []
    for y in w.ys:
        bo += _boulon_travers(["bo"] + hc("bolts_w"), "x", -tw / 2 - w.tp, tw / 2 + w.tp, h / 2 + y, R.d_b, R.d_w)
    bo.append(_path(["ax"], [[(-tw / 2 - w.tp - 1.5 * R.d_b, h / 2 + y), (tw / 2 + w.tp + 1.5 * R.d_b, h / 2 + y)] for y in w.ys]))
    piece("bolts", bo)
    gs = R.grp.s
    k, ys, o = gs.K, _files(gs), _faces(R, gs)[0]
    S.dim(dict(id="w_" + k, side="T", a=ys[len(ys) // 2 - 1], b=ys[len(ys) // 2], o1=o, o2=o, sym="w", val=gs.w, key="w_" + k, lvl=1))
    if gs.a_e:
        S.dim(dict(id="bpe_" + k, side="T", a=-gs.be / 2, b=gs.be / 2, o1=o, o2=o, sym="bp", val=gs.be, key="bpe_" + k, lvl=1))
        S.dim(dict(id="tpe_" + k, side="R", a=-gs.te, b=0, o1=gs.be / 2, o2=b / 2, sym="tp", val=gs.te, key="tpe_" + k, lvl=1, out="lo"))
    if gs.a_i:
        S.dim(dict(id="tpi_" + k, side="L", a=tf, b=tf + gs.ti, o1=-gs.yb, o2=-gs.yb, sym="tp,i", val=gs.ti, key="tpi_" + k, lvl=1))
        S.dim(dict(id="bpi_" + k, side="T", a=gs.ya, b=gs.yb, o1=tf, o2=o, sym="bp,i", val=gs.bi, key="bpi_" + k, lvl=2))
    S.dim(dict(id="hp_w", side="R", a=yw, b=yw + w.hp, o1=tw / 2 + w.tp, o2=tw / 2 + w.tp, sym="hp", val=w.hp, key="hp_w", lvl=1))
    S.dim(dict(id="tp_w", side="B", a=-tw / 2 - w.tp, b=-tw / 2, o1=yw + w.hp, o2=yw + w.hp, sym="tp", val=w.tp, key="tp_w", lvl=1,
               out="lo"))
    if not R.sym:
        gi = R.grp.i
        if gi.a_e:
            S.dim(dict(id="tpe_i", side="R", a=h, b=h + gi.te, o1=b / 2, o2=gi.be / 2, sym="tp", val=gi.te, key="tpe_i", lvl=1))
        if gi.a_i:
            S.dim(dict(id="tpi_i", side="L", a=h - tf - gi.ti, b=h - tf, o1=-gi.yb, o2=-gi.yb, sym="tp,i", val=gi.ti, key="tpi_i", lvl=1))
    return S.finish(s, None, "Coupe transversale du joint dans une rangée de boulons")
