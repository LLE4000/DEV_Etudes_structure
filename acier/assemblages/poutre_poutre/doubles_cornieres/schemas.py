# -*- coding: utf-8 -*-
"""Schémas cotés des doubles cornières sur une poutre porteuse : élévation, vue en plan, vue de droite.

Transcrit du 2ᵉ ``<script>`` du HTML de référence (objet ``DCDraw`` : ``elev``, ``plan``) : les vues à l'échelle (mm),
avec les 31 cotes identifiées, les trois niveaux de cotation, la mise en rouge des cotes et éléments cités par une
alerte, la distinction cotes modifiables / grandeurs calculées et le verrouillage en prédimensionnement.

Les vues sont écrites avec le kit des schémas (``acier/assemblages/schemas_kit.py`` : ``Feuille``, primitives,
``Dessin``, rendus). Il vivait dans ce fichier jusqu'au 29/12/2026 (migration vers le seul site, étape 6).

Aucune valeur n'est recalculée ici : tout vient de ``R`` (moteur).
"""
import math

from acier.js import N, mn, mx, js_str
from acier.formats import F, f0
from acier.bibliotheques import PERSO
from .entrees import PILOTEES_PAR_PREDIM
from acier.assemblages import ed_saisi as ES
from acier.assemblages.schemas_kit import (Feuille, INF_MM, Options, visserie_dessin, _arc, _boulon_travers, _circle, _group,
    _hachures, _path, _pieces, _poly, _rect, _rect_rompu, _renvoi, _rupture, _section_I, _section_portee, _semelle_dessus,
    _semelle_travers, _text)


def options_ecran(R, lvl=1, hl=None):
    """Options de l'écran : niveau choisi, toutes les cotes modifiables
    visibles et cliquables, poignées des groupes, alerte en cours, cotes
    pilotées verrouillées en prédimensionnement. Sans cartouche texte : la
    carte et les panneaux de pièce portent déjà ces données, et la colonne
    du dessin (figée) reste courte."""
    return Options(lvl=lvl, interactive=True, hl=hl, editables=True, poignees=True,
                   cartouche=False, locked=set(PILOTEES_PAR_PREDIM) if R.pred else None)


def options_rapport():
    """Options du rapport : cotations principales, sans interaction, sans
    cartouche (la note porte déjà les données et les hypothèses)."""
    return Options(lvl=1, interactive=False, hl=None, locked=None, cartouche=False)


# Répartition des cotes entre les vues du plan de principe : le groupe P se
# cote sur la vue de droite (sa vraie face), les doublons sortent des autres
EXCLURE_ELEVATION = frozenset({"e1P", "p1P", "bB", "Lc", "ztP"})


EXCLURE_PLAN = frozenset({"e2b", "p2S", "gh", "gA", "p2P", "p3"})


def options_fabrication(exclure=frozenset(), fs_force=0.0):
    """Options d'une vue du plan de principe."""
    return Options(lvl=1, interactive=False, cartouche=False, fabrication=True,
                   exclure=frozenset(exclure), fs_force=fs_force)


def _corniere_plan(xf, xt, tC, y1, y2, y3, g, rC):
    """Section d'une cornière en plan : aile B le long de l'âme secondaire
    (de ``xf`` à ``xt``, entre ``y1`` et ``y2``), aile A le long de l'âme
    principale (épaisseur ``tC``, jusqu'à ``y3``) ; congé de racine ``rC``
    et arrondis de bout ``rC/2`` (convention EN 10056-1 : r2 = r1/2)."""
    xa = xf + tC
    r = mx(0, mn(rC, (xt - xa) / 2, abs(y3 - y2) / 2))
    r2 = r / 2
    pts = [(xf, y1), (xt, y1)]
    if r > 0:
        pts += _arc(xt - r2, y2 - g * r2, r2, 0, g * math.pi / 2)             # bout de l'aile B
        pts += _arc(xa + r, y2 + g * r, r, -g * math.pi / 2, -g * math.pi)     # congé de racine
        pts += _arc(xa - r2, y3 - g * r2, r2, 0, g * math.pi / 2)             # bout de l'aile A
    else:
        pts += [(xt, y2), (xa, y2), (xa, y3)]
    pts.append((xf, y3))
    return pts


# ------------------------------------------------------------------ élévation
def elevation(R, opt):
    """Élévation cotée (transcription de ``DCDraw.elev``)."""
    u = R.u; xf = R.tw_P / 2; gh = N(u.g_h); x0 = xf + gh; yt = N(u.d_top); yb = yt + R.h_S
    zc = N(u.z_C); yc = yt + zc; dnt = N(u.d_nt); dnb = N(u.d_nb); ln = N(u.l_n)
    p2S = N(u.p2_S); lhS = N(u.lh_S)
    notch = dnt > 0 or dnb > 0
    xE = mx(x0 + (ln if notch else 0), xf + R.b_B) + 75
    bb = dict(x1=-R.b_P / 2, x2=xE, y1=mn(0, yt), y2=mx(R.h_P, yb))
    fs = opt.fs_force or mx((bb["x2"] - bb["x1"] + 260) / 34, 9)
    xt = xf + R.b_B
    txtS = js_str(R.n1_S) + " × " + js_str(R.n2_S); txtP = js_str(R.n1_P) + " × " + js_str(R.n2_P)
    if opt.poignees:
        # la boîte s'élargit pour que les poignées n'empiètent pas sur les cotes
        S0 = Feuille(bb, fs, opt)
        if R.bolt_S:
            bb["x2"] = mx(bb["x2"], xt + 0.5 * fs + S0.largeur_poignees(txtS) + 0.3 * fs)
        if R.bolt_P:
            bb["x1"] = mn(bb["x1"], -xf - 16 - 0.5 * fs - S0.largeur_poignees(txtP) - 0.3 * fs)
    S = Feuille(bb, fs, opt); s = []
    hot = (opt.hl or {}).get("elems") or set()

    def hc(k):
        return ["hot"] if k in hot else []

    def piece(grp, prims, **attrs):
        """Une pièce sélectionnable : groupe cliquable en mode édition
        (``data-group``), primitives à plat sinon (parité, note)."""
        if opt.poignees and prims:
            s.append(_group(["pc", "ed"], prims, grp=grp, **attrs))
        else:
            s.extend(prims)

    if opt.realiste:
        # section en I coupée : une seule pièce, congés réels, hachures
        sec = _section_I(R.b_P, R.h_P, R.tw_P, R.tf_P, R.r_P)
        piece("beamP", [_poly(["pp"], sec), _path(["ht"], _hachures(sec))])
        if "flPt" in hot:
            s.append(_path(["hl"], [[(-R.b_P / 2, R.tf_P), (-R.b_P / 2, 0), (R.b_P / 2, 0), (R.b_P / 2, R.tf_P)]]))
        if "flPb" in hot:
            s.append(_path(["hl"], [[(-R.b_P / 2, R.h_P - R.tf_P), (-R.b_P / 2, R.h_P), (R.b_P / 2, R.h_P), (R.b_P / 2, R.h_P - R.tf_P)]]))
    else:
        piece("beamP", [_rect(["pp"] + hc("flPt"), -R.b_P / 2, 0, R.b_P, R.tf_P),
                        _rect(["pp"] + hc("flPb"), -R.b_P / 2, R.h_P - R.tf_P, R.b_P, R.tf_P),
                        _rect(["pp"], -xf, R.tf_P, R.tw_P, R.h_P - 2 * R.tf_P)])
    rn = mn(N(u.r_n), ln, dnt if dnt > 0 else INF_MM, dnb if dnb > 0 else INF_MM) if opt.realiste else 0
    if dnt > 0:
        p = [[x0, yt + dnt]]
        if rn > 0:
            p += _arc(x0 + ln - rn, yt + dnt - rn, rn, math.pi / 2, 0)     # rayon du grugeage
        else:
            p.append([x0 + ln, yt + dnt])
        p += [[x0 + ln, yt]]
    else:
        p = [[x0, yt]]
    # bord droit : la poutre continue — ligne de rupture en rendu réaliste,
    # bord franc sinon (géométrie du HTML, parité)
    p += _rupture((xE, yt), (xE, yb), 0.55 * fs) if opt.realiste else [[xE, yt], [xE, yb]]
    if dnb > 0:
        p += [[x0 + ln, yb]]
        if rn > 0:
            p += _arc(x0 + ln - rn, yb - dnb + rn, rn, 0, -math.pi / 2)
        else:
            p.append([x0 + ln, yb - dnb])
        p.append([x0, yb - dnb])
    else:
        p.append([x0, yb])
    pS = [_poly(["ps"] + hc("beamS"), p),
          _path(["fl2"], [[(x0 + ln if dnt > 0 else x0, yt + R.tf_S), (xE, yt + R.tf_S)],
                          [(x0 + ln if dnb > 0 else x0, yb - R.tf_S), (xE, yb - R.tf_S)]])]
    if opt.realiste and R.r_S > 0:
        # lignes tangentes des congés âme–semelle vus de côté (tf + r)
        pS.append(_path(["flr"], [[(x0 + ln if dnt > 0 else x0, yt + R.tf_S + R.r_S), (xE, yt + R.tf_S + R.r_S)],
                                  [(x0 + ln if dnb > 0 else x0, yb - R.tf_S - R.r_S), (xE, yb - R.tf_S - R.r_S)]]))
    # la poutre portée se déplace à la souris : horizontal = jeu gh,
    # vertical = décalage Δz des dessus de semelles
    piece("beamS", pS, drag="g_h", dsym="gh", drag2="d_top", dsym2="Δz")
    if "notchT" in hot:
        if dnt > 0:
            s.append(_path(["hl"], [[(x0, yt + dnt), (x0 + ln, yt + dnt), (x0 + ln, yt)]]))
        else:
            s.append(_path(["hl"], [[(x0, yt + R.tf_S + R.r_S), (x0, yt), (mx(R.b_P / 2, x0 + 40), yt)]]))
    if "notchB" in hot:
        if dnb > 0:
            s.append(_path(["hl"], [[(x0, yb - dnb), (x0 + ln, yb - dnb), (x0 + ln, yb)]]))
        else:
            s.append(_path(["hl"], [[(x0, yb - R.tf_S - R.r_S), (x0, yb), (mx(R.b_P / 2, x0 + 40), yb)]]))
    if opt.fabrication and rn > 0 and dnt > 0:
        # rayon du grugeage, renvoyé dans le vide du grugeage supérieur
        cxg, cyg = x0 + ln - rn, yt + dnt - rn
        _renvoi(S, s, cxg + rn * 0.707, cyg + rn * 0.707, cxg - 2.4 * fs, yt + dnt - rn - 0.9 * fs,
                "r " + f0(rn))
    elif opt.fabrication and rn > 0 and dnb > 0:
        cxg, cyg = x0 + ln - rn, yb - dnb + rn
        _renvoi(S, s, cxg + rn * 0.707, cyg - rn * 0.707, cxg - 2.4 * fs, yb - dnb + rn + 0.9 * fs,
                "r " + f0(rn))
    piece("cleat", [_rect(["co"] + hc("cleat"), xf, yc, R.b_B, R.L_C),
                    _rect(["co2"], xf, yc, R.t_C, R.L_C)])
    xc1 = xf + R.g_B; xcl = xc1 + (R.n2_S - 1) * p2S; yb1 = yc + R.e1_S
    ybl = yb1 + (R.n1_S - 1) * R.p1_S; r0 = R.d_0 / 2
    if R.bolt_S:
        bS = []
        for i in range(R.n1_S):
            for j in range(R.n2_S):
                cx = xc1 + j * p2S; cy = yb1 + i * R.p1_S
                if opt.realiste:
                    bS.append(_circle(["bw"], cx, cy, R.d_w / 2))          # rondelle (dw)
                bS.append(_circle(["bo"] + hc("boltsS"), cx, cy, r0))
                if not opt.realiste:
                    bS.append(_path(["cm"], [[(cx - r0 - 4, cy), (cx + r0 + 4, cy)], [(cx, cy - r0 - 4), (cx, cy + r0 + 4)]]))
        if opt.realiste:
            # traits d'axe normalisés (mixte fin) : un par rangée, un par file,
            # dépassant les trous extrêmes — à la place des croix
            dep = R.d_w / 2 + 5
            ax = [[(xc1 - dep, yb1 + i * R.p1_S), (xcl + dep, yb1 + i * R.p1_S)] for i in range(R.n1_S)]
            ax += [[(xc1 + j * p2S, yb1 - dep), (xc1 + j * p2S, ybl + dep)] for j in range(R.n2_S)]
            bS.append(_path(["ax"], ax))
        piece("bolts", bS)
        if opt.fabrication:
            # renvoi de perçage du groupe S (âme portée et deux cornières)
            _renvoi(S, s, xcl + R.d_w / 2 * 0.72, yb1 - R.d_w / 2 * 0.72,
                    xcl + r0 + 1.9 * fs, yb1 - 1.7 * fs,
                    js_str(R.n1_S * R.n2_S) + "×Ø" + f0(R.d_0))
    elif opt.realiste:
        # cordons d'angle vus de face : bande de largeur a·√2 le long du bout
        # de l'aile B, retours en haut et en bas ; symbole de soudure
        # EN 22553 (flèche → ligne de référence, triangle du cordon d'angle,
        # désignation « a … » à gauche du triangle, éditable)
        z = N(u.a_S) * math.sqrt(2)
        wS = [_rect(["wb"], xt, yc, z, R.L_C)]
        if lhS > 0:
            wS += [_rect(["wb"], xt - lhS, yc - z, lhS + z, z),
                   _rect(["wb"], xt - lhS, yc + R.L_C, lhS + z, z)]
        # accroche au tiers bas du cordon, coude vers le bas : la ligne de
        # référence ne croise ni l'étiquette VEd ni les cotes du haut
        ax_, ay = xt + z, yc + 0.78 * R.L_C
        ex, ey = ax_ + 1.7 * fs, ay + 1.5 * fs
        wt = S.tw("a " + ES.saisie(N(u.a_S)))
        tx = ex + wt + 0.9 * fs                                   # triangle après la désignation
        wS.append(_path(["wsy"], [[(ax_, ay), (ex, ey), (tx + 1.6 * fs, ey)],
                                  [(ax_ + 0.55 * fs, ay + 0.1 * fs), (ax_, ay), (ax_ + 0.1 * fs, ay + 0.55 * fs)]]))
        wS.append(_poly(["wst"], [[tx, ey], [tx + 1.0 * fs, ey], [tx, ey - 0.95 * fs]]))
        piece("weldS", wS)
        S.tag(ex - 0.1 * fs, ey - 0.55 * fs, dict(id="aS", sym="a", val=N(u.a_S), key="a_S", lvl=1))
    else:
        piece("weldS", [_path(["we"], [[(xt - lhS, yc), (xt, yc), (xt, yc + R.L_C), (xt - lhS, yc + R.L_C)]])])
    yp1 = yc + R.e1_P; ypl = yp1 + (R.n1_P - 1) * R.p1_P
    if R.bolt_P:
        if opt.realiste:
            # boulons P (perpendiculaires au plan) : traits d'axe mixtes fins,
            # rouges épais seulement quand une alerte les désigne
            piece("bolts", [_path(["ax"] + hc("boltsP"),
                                  [[(-xf - 16, yp1 + i * R.p1_P), (xf + R.t_C + 16, yp1 + i * R.p1_P)]
                                   for i in range(R.n1_P)])])
        else:
            piece("bolts", [_path(["bp"] + hc("boltsP"), [[(-xf - 16, yp1 + i * R.p1_P), (xf + R.t_C + 16, yp1 + i * R.p1_P)]])
                            for i in range(R.n1_P)])
    if opt.poignees:
        # étiquette des efforts, sur l'âme de la poutre portée (panneau VEd,
        # NEd, HEd, MEd au clic)
        autres = any(N(u[k]) != 0 for k in ("N_Ed", "H_Ed", "M_Ed"))
        txtF = "VEd " + ES.saisie(N(u.V_Ed)) + (" +" if autres else "")
        wF = S.tw(txtF) + 0.5 * fs
        xF = (mx(x0 + (ln if notch else 0), xt) + xE) / 2
        hitF = _rect(["hit"], -wF / 2, -1.05 * fs, wF, 1.42 * fs); hitF["rx"] = 0.2 * fs
        s.append(_group(["ef", "ed"], [hitF, _text([], None, None, txtF, fs)],
                        x=xF, y=mx(yt + dnt, yc) + 1.7 * fs, rot=0,
                        grp="efforts", id="efforts"))
    # --- cotes : chaînes au plus près, cotes d'ensemble ensuite
    if R.bolt_S:
        S.dim(dict(id="e2b", side="T", a=x0, b=xc1, o1=yt + dnt, o2=yb1, sym="e2,b", val=R.e2b_S, key="e2b_u", lvl=1))
        if R.n2_S > 1:
            S.dim(dict(id="p2S", side="T", a=xc1, b=xcl, o1=yb1, o2=yb1, sym="p2", val=p2S, key="p2_S", lvl=1))
        S.dim(dict(id="e2B", side="T", a=xcl, b=xt, o1=yb1, o2=yc, sym="e2", val=R.e2a_S, lvl=2, calc=1))
    elif lhS > 0:
        S.dim(dict(id="lhS", side="T", a=xt - lhS, b=xt, o1=yc, o2=yc, sym="lh", val=lhS, key="lh_S", lvl=1))
    S.dim(dict(id="gh", side="T", a=xf, b=x0, o1=yc, o2=yt + dnt, sym="gh", val=gh, key="g_h", lvl=2, out="lo"))
    S.dim(dict(id="z", side="T", a=xf, b=xf + R.zeff, o1=yc, o2=yb1 if R.bolt_S else yc, sym="z", val=R.zeff, lvl=1, calc=1))
    if dnt > 0:
        S.dim(dict(id="ln", side="T", a=x0, b=x0 + ln, o1=yt + dnt, o2=yt, sym="ln", val=ln, key="l_n", lvl=1))
    elif dnb > 0:
        S.dim(dict(id="ln", side="B", a=x0, b=x0 + ln, o1=yb - dnb, o2=yb, sym="ln", val=ln, key="l_n", lvl=1))
    S.dim(dict(id="bB", side="B", a=xf, b=xt, o1=yc + R.L_C, o2=yc + R.L_C, sym="bB", val=R.b_B, lvl=2, calc=1))
    if R.bolt_S:
        S.dim(dict(id="e1S", side="R", a=yc, b=yb1, o1=xt, o2=xcl, sym="e1", val=R.e1_S, key="e1S_u", lvl=1, out="lo"))
        for i in range(1, R.n1_S):
            S.dim(dict(id="p1S", side="R", a=yb1 + (i - 1) * R.p1_S, b=yb1 + i * R.p1_S, o1=xcl, o2=xcl, sym="p1", val=R.p1_S, key="p1S_u", lvl=1))
        S.dim(dict(id="e1botS", side="R", a=ybl, b=yc + R.L_C, o1=xcl, o2=xt, sym="e1'", val=R.e1bot_S, lvl=2, calc=1))
    S.dim(dict(id="Lc", side="R", a=yc, b=yc + R.L_C, o1=xt, o2=xt, sym="Lc", val=R.L_C, key="LC_u", lvl=1))
    S.dim(dict(id="zc", side="R", a=yt, b=yc, o1=xE, o2=xt, sym="zc", val=zc, key="z_C", lvl=1, out="lo"))
    if dnt > 0:
        S.dim(dict(id="dnt", side="R", a=yt, b=yt + dnt, o1=x0 + ln, o2=x0 + ln, sym="dnt", val=dnt, key="d_nt", lvl=1, out="lo"))
    if dnb > 0:
        S.dim(dict(id="dnb", side="R", a=yb - dnb, b=yb, o1=x0 + ln, o2=x0 + ln, sym="dnb", val=dnb, key="d_nb", lvl=1))
    if R.bolt_S:
        S.dim(dict(id="e1b", side="R", a=yt + dnt, b=yb1, o1=x0 + (ln if dnt > 0 else 0), o2=xcl, sym="e1,b", val=R.e1b_S, lvl=2, calc=1, out="lo"))
        if dnb > 0:
            S.dim(dict(id="he", side="R", a=ybl, b=yb - dnb, o1=xcl, o2=x0 + ln, sym="he", val=R.h_e, lvl=2, calc=1))
    if R.bolt_P:
        lp = 2 if (R.bolt_S and R.n1_P == R.n1_S and R.p1_P == R.p1_S and R.e1_P == R.e1_S) else 1
        S.dim(dict(id="e1P", side="L", a=yc, b=yp1, o1=xf, o2=-xf, sym="e1", val=R.e1_P, key="e1P_u", lvl=lp, out="lo"))
        for i in range(1, R.n1_P):
            S.dim(dict(id="p1P", side="L", a=yp1 + (i - 1) * R.p1_P, b=yp1 + i * R.p1_P, o1=-xf, o2=-xf, sym="p1", val=R.p1_P, key="p1P_u", lvl=lp))
        S.dim(dict(id="e1botP", side="L", a=ypl, b=yc + R.L_C, o1=-xf, o2=xf, sym="e1'", val=R.e1bot_P, lvl=2, calc=1))
        S.dim(dict(id="ztP", side="L", a=0, b=yp1, o1=-R.b_P / 2, o2=-xf, sym="zt", val=R.zt_P, lvl=2, calc=1))
    S.dim(dict(id="dtop", side="L", a=0, b=yt, o1=-R.b_P / 2, o2=x0, sym="déc.", val=yt, key="d_top", lvl=2, out="lo"))
    # paramètres nuls : pas de cote possible, donc une étiquette éditable
    if dnt == 0:
        S.tag(xt + 0.4 * fs, yt + R.tf_S + 1.5 * fs, dict(id="dnt", sym="dnt", val=0, key="d_nt", lvl=2))
    if dnb == 0:
        S.tag(xt + 0.4 * fs, yb - R.tf_S - 0.7 * fs, dict(id="dnb", sym="dnb", val=0, key="d_nb", lvl=2))
    if yt == 0:
        S.tag(-R.b_P / 2, -0.55 * fs, dict(id="dtop", sym="déc.", val=0, key="d_top", lvl=2))
    if not R.bolt_S:
        if not opt.realiste:
            # géométrie du HTML : l'étiquette « a » près du cordon (en rendu
            # réaliste, la désignation vit sur le symbole de soudure)
            S.tag(xt + 0.4 * fs, yc + R.L_C / 2, dict(id="aS", sym="a", val=N(u.a_S), key="a_S", lvl=1))
        if lhS == 0 and opt.editables:
            # retours nuls : pas de cote possible, une étiquette (mode édition seulement)
            S.tag(xt + 0.4 * fs, yc + R.L_C / 2 + 1.6 * fs, dict(id="lhS", sym="lh", val=0, key="lh_S", lvl=1))
    # poignées des groupes de boulons (écran) : dans l'âme de la poutre
    # secondaire à droite des cornières (S), entre les semelles de la
    # principale à gauche de l'âme (P)
    if R.bolt_S:
        S.poignees(xt + 0.5 * fs + S.largeur_poignees(txtS) / 2, (yb1 + ybl) / 2, "S", "n1S_u", txtS, "boltsS" in hot)
    if R.bolt_P:
        S.poignees(-xf - 16 - 0.5 * fs - S.largeur_poignees(txtP) / 2, (yp1 + ypl) / 2, "P", "n1P_u", txtP, "boltsP" in hot)
    nomS = "Poutre secondaire" if u.profil_S == PERSO else u.profil_S
    S.name("T", xE - S.tw(nomS) / 2, nomS)
    S.name("B", 0, "Poutre principale" if u.profil_P == PERSO else u.profil_P)
    L = []
    if opt.lvl >= 1 and opt.cartouche:
        L.append("Cornières : 2 × " + S.designation(R.corn_txt) + " – " + u.nuance_C + " – " + S.sym("Lc") + " " + f0(R.L_C) + " mm")
        if R.bolt_S or R.bolt_P:
            L.append("Boulons " + R.boulon + " – classe " + u.classe_boulon + " – trous d0 " + f0(R.d_0) + " mm"
                     + (" – groupe S : " + js_str(R.n1_S) + " × " + js_str(R.n2_S) if R.bolt_S else "")
                     + (" – groupe P : 2 × (" + js_str(R.n1_P) + " × " + js_str(R.n2_P) + ")" if R.bolt_P else ""))
        if not R.bolt_S:
            L.append("Soudure ailes B : a " + ES.saisie(N(u.a_S)) + " mm, cordon vertical " + S.sym("Lc") + " + retours " + f0(lhS) + " mm")
        if not R.bolt_P:
            L.append("Soudure ailes A : a " + ES.saisie(N(u.a_P)) + " mm, cordon vertical " + S.sym("Lc") + " + retours " + ES.saisie(N(u.lh_P)) + " mm")
        L.append("Excentricité de calcul z = " + f0(R.zeff) + " mm – MS = " + F(R.M_S, 2) + " kNm"
                 + ((" – eP = " + f0(R.e_P if R.bolt_P else R.ew_P) + " mm, MP = " + F(R.M_P, 2) + " kNm") if R.M_P > 0 else ""))
        if notch:
            L.append("Grugeage : " + ("sup. " + f0(dnt) if dnt > 0 else "") + (" / " if dnt > 0 and dnb > 0 else "")
                     + ("inf. " + f0(dnb) if dnb > 0 else "") + " × " + f0(ln) + " mm – bras de levier gh + " + S.sym("ln") + " = " + f0(gh + ln) + " mm")
    return S.finish(s, L, "Élévation cotée de l'assemblage")


# ----------------------------------------------------------------------- plan
def plan(R, opt):
    """Vue en plan cotée (transcription de ``DCDraw.plan``). En rendu réaliste (25/11/2026, le propriétaire : « on
    voit la semelle, on voit l'âme ») : les SEMELLES supérieures vues de dessus — celle de la porteuse sur toute sa
    largeur, celle de la portée à partir du grugeage —, les âmes et les cornières coupées au niveau des boulons, les
    boulons de profil (tête, écrou, rondelles)."""
    u = R.u; xf = R.tw_P / 2; gh = N(u.g_h); x0 = xf + gh; ws = R.tw_S / 2; xt = xf + R.b_B
    xE = xt + 60; Hh = ws + R.b_A + 22; p2S = N(u.p2_S); p2P = N(u.p2_P)
    xs = x0 + (N(u.l_n) if N(u.d_nt) > 0 else 0)          # début de la semelle supérieure de la portée
    kb, mb, trb, _sp = visserie_dessin(R.d_b)
    x1 = -xf - 30
    if opt.realiste:
        Hh = mx(Hh, R.b_S / 2 + 10)                       # la portée dans toute sa largeur
    if opt.realiste and not opt.fabrication:
        # la porteuse dans toute sa largeur, et un bout de semelle de la portée après le grugeage ; le PLAN DE
        # PRINCIPE de la note garde son champ (il tient ainsi à son échelle normalisée) : la semelle y est rompue
        xE = mx(xE, xs + 45, R.b_P / 2 + 30)
        x1 = -R.b_P / 2 - 8
    bb = dict(x1=x1, x2=xE, y1=-Hh, y2=Hh)
    fs = opt.fs_force or mx((bb["x2"] - bb["x1"] + 210) / 32, 8)
    S = Feuille(bb, fs, opt); s = []
    hot = (opt.hl or {}).get("elems") or set()

    def hc(k):
        return ["hot"] if k in hot else []

    piece = _pieces(s, opt)

    if opt.realiste:
        # SEMELLES vues de dessus (teinte légère, contour continu) : la portée d'abord — elle commence après le
        # grugeage —, puis la porteuse, qui la recouvre : on lit les largeurs et le dégagement du grugeage
        if xs < xE - 4:
            s.append(_poly(["sfs"] + hc("beamS"), _semelle_dessus(xs, xE, R.b_S, 0.55 * fs)))
        s.append(_poly(["sfp"], _semelle_travers(R.b_P, Hh, 0.55 * fs, x_min=x1, x_max=xE)))
    if opt.realiste:
        # âmes coupées : bords francs remplacés par des lignes de rupture
        # (la porteuse continue en haut et en bas, la portée à droite)
        ptsP = _rect_rompu(-xf, -Hh, R.tw_P, 2 * Hh, ("T", "B"), 0.55 * fs)
        ptsS = _rect_rompu(x0, -ws, xE - x0, R.tw_S, ("R",), 0.55 * fs)
        piece("beamP", [_poly(["pp"], ptsP), _path(["ht"], _hachures(ptsP))])
        piece("beamS", [_poly(["ps"] + hc("beamS"), ptsS), _path(["ht"], _hachures(ptsS))],
              drag="g_h", dsym="gh")
    else:
        piece("beamP", [_rect(["pp"], -xf, -Hh, R.tw_P, 2 * Hh)])
        piece("beamS", [_rect(["ps"] + hc("beamS"), x0, -ws, xE - x0, R.tw_S)], drag="g_h", dsym="gh")
    for g in (-1, 1):
        y1 = g * ws; y2 = g * (ws + R.t_C); y3 = g * (ws + R.b_A)
        if opt.realiste:
            pts = _corniere_plan(xf, xt, R.t_C, y1, y2, y3, g, R.r_C)
            piece("cleat", [_poly(["co"] + hc("cleat"), pts), _path(["ht", "htc"], _hachures(pts))])
        else:
            piece("cleat", [_poly(["co"] + hc("cleat"), [[xf, y1], [xt, y1], [xt, y2], [xf + R.t_C, y2], [xf + R.t_C, y3], [xf, y3]])])
        if R.bolt_P:
            cls_p = ["ax"] if opt.realiste else ["bp"]
            if opt.realiste:
                # boulons P de profil : tête contre l'aile A de la cornière, écrou derrière l'âme de la porteuse
                for i in range(R.n2_P):
                    piece("bolts", _boulon_travers(["bo"] + hc("boltsP"), "x", -xf, xf + R.t_C, g * (ws + R.g_A + i * p2P), R.d_b, R.d_w))
                piece("bolts", [_path(cls_p + hc("boltsP"), [[(-xf - trb - mb - 6, g * (ws + R.g_A + i * p2P)),
                                                              (xf + R.t_C + trb + kb + 6, g * (ws + R.g_A + i * p2P))]])
                                for i in range(R.n2_P)])
            else:
                piece("bolts", [_path(cls_p + hc("boltsP"), [[(-xf - 14, g * (ws + R.g_A + i * p2P)), (xf + R.t_C + 14, g * (ws + R.g_A + i * p2P))]])
                                for i in range(R.n2_P)])
        elif opt.realiste:
            # cordon d'angle en section : triangle de côtés a·√2, dans l'angle
            # entre le bout de l'aile A et la face de l'âme principale ;
            # symbole EN 22553 sur la cornière du haut
            z = N(u.a_P) * math.sqrt(2)
            wP = [_poly(["wb"], [[xf, y3], [xf + z, y3], [xf, y3 + g * z]])]
            if g == -1:
                ax_, ay = xf + z * 0.55, y3 - z * 0.55
                ex, ey = ax_ + 1.6 * fs, ay - 1.4 * fs
                wt = S.tw("a " + ES.saisie(N(u.a_P)))
                tx = ex + wt + 0.9 * fs
                wP.append(_path(["wsy"], [[(ax_, ay), (ex, ey), (tx + 1.6 * fs, ey)],
                                          [(ax_ + 0.55 * fs, ay - 0.1 * fs), (ax_, ay), (ax_ + 0.1 * fs, ay - 0.55 * fs)]]))
                wP.append(_poly(["wst"], [[tx, ey], [tx + 1.0 * fs, ey], [tx, ey - 0.95 * fs]]))
                S.tag(ex - 0.1 * fs, ey - 0.55 * fs, dict(id="aP", sym="a", val=N(u.a_P), key="a_P", lvl=1))
            piece("weldP", wP)
        else:
            piece("weldP", [_circle(["wd"], xf + R.t_C, y3, mx(N(u.a_P), 4))])
        if not R.bolt_S:
            if opt.realiste:
                z = N(u.a_S) * math.sqrt(2)
                piece("weldS", [_poly(["wb"], [[xt, y1], [xt + z, y1], [xt, y1 + g * z]])])
            else:
                piece("weldS", [_circle(["wd"], xt, y2, mx(N(u.a_S), 4))])
    xc1 = xf + R.g_B; xcl = xc1 + (R.n2_S - 1) * p2S; yo = -ws - R.t_C
    if R.bolt_S:
        cls_s = ["ax"] if opt.realiste else ["bp"]
        for i in range(R.n2_S):
            if opt.realiste:
                # boulons S de profil, à travers les deux ailes B et l'âme de la portée
                s.extend(_boulon_travers(["bo"] + hc("boltsS"), "y", -yo, yo, xc1 + i * p2S, R.d_b, R.d_w))
                s.append(_path(cls_s + hc("boltsS"), [[(xc1 + i * p2S, yo - trb - kb - 6), (xc1 + i * p2S, -yo + trb + mb + 6)]]))
            else:
                s.append(_path(cls_s + hc("boltsS"), [[(xc1 + i * p2S, yo - 14), (xc1 + i * p2S, -yo + 14)]]))
    if R.bolt_S:
        yh = yo - (trb + kb + 6 if opt.realiste else 14)                  # au-delà des têtes dessinées
        S.dim(dict(id="e2b", side="T", a=x0, b=xc1, o1=-ws, o2=yh, sym="e2,b", val=R.e2b_S, key="e2b_u", lvl=2))
        if R.n2_S > 1:
            S.dim(dict(id="p2S", side="T", a=xc1, b=xcl, o1=yh, o2=yh, sym="p2", val=p2S, key="p2_S", lvl=2))
    S.dim(dict(id="gh", side="T", a=xf, b=x0, o1=-ws - R.b_A, o2=-ws, sym="gh", val=gh, key="g_h", lvl=1, out="lo"))
    S.dim(dict(id="bB", side="T", a=xf, b=xt, o1=-ws - R.b_A, o2=yo, sym="bB", val=R.b_B, lvl=1, calc=1))
    if R.bolt_P:
        ya = -(ws + R.g_A); yl = ya - (R.n2_P - 1) * p2P
        xo = xf + R.t_C + (trb + kb + 6 if opt.realiste else 14)          # au-delà des têtes dessinées
        xg = -xf - (trb + mb + 6 if opt.realiste else 14)                 # au-delà des écrous dessinés
        S.dim(dict(id="gA", side="R", a=ya, b=-ws, o1=xo, o2=xt, sym="gA", val=R.g_A, key="gA_u", lvl=1, out="lo"))
        if R.n2_P > 1:
            S.dim(dict(id="p2P", side="R", a=yl, b=ya, o1=xo, o2=xo, sym="p2", val=p2P, key="p2_P", lvl=1, out="lo"))
        S.dim(dict(id="e2A", side="R", a=-(ws + R.b_A), b=yl, o1=xf + R.t_C, o2=xo, sym="e2", val=R.e2a_P, lvl=2, calc=1, out="lo"))
        S.dim(dict(id="p3", side="L", a=ya, b=-ya, o1=xg, o2=xg, sym="p3", val=R.p_3, lvl=1, calc=1))
    else:
        if not opt.realiste:
            # géométrie du HTML : étiquette « a » près du disque de cordon
            # (en réaliste, la désignation vit sur le symbole de soudure)
            S.tag(xf + R.t_C + 0.6 * fs, -(ws + R.b_A) - 0.2 * fs, dict(id="aP", sym="a", val=N(u.a_P), key="a_P", lvl=1))
        if opt.editables:
            # retours des cordons A : pas de cote dans cette vue, une étiquette (mode édition)
            S.tag(xf + R.t_C + 0.6 * fs, (ws + R.b_A) + 1.2 * fs, dict(id="lhP", sym="lh", val=N(u.lh_P), key="lh_P", lvl=1))
    S.dim(dict(id="bA", side="R", a=ws, b=ws + R.b_A, o1=xt, o2=xf + R.t_C, sym="bA", val=R.b_A, lvl=1, calc=1))
    S.dim(dict(id="tc", side="R", a=ws, b=ws + R.t_C, o1=xt, o2=xt, sym="tc", val=R.t_C, lvl=2, calc=1))
    S.dim(dict(id="twS", side="R", a=-ws, b=ws, o1=xE, o2=xE, sym="tw", val=R.tw_S, lvl=2, calc=1))
    return S.finish(s, None, "Vue en plan cotée de l'assemblage")


def vue_droite(R, opt):
    """Vue de droite (regard le long de la poutre portée) : la face de l'âme
    porteuse avec ses semelles, les deux ailes A des cornières en vraie
    grandeur (perçage du groupe P coté ici : gA, p2, p3, e1, p1), et la
    COUPE de la portée par-devant — profil complet, semelles comprises, le
    plan de coupe étant au-delà du grugeage. Vue du plan de principe."""
    u = R.u; ws = R.tw_S / 2; yt = N(u.d_top); zc = N(u.z_C); yc = yt + zc
    p2P = N(u.p2_P)
    xg = ws + R.g_A                                   # première file (talon → file)
    xgl = xg + (R.n2_P - 1) * p2P                     # dernière file
    r0 = R.d_0 / 2
    Wp = mx(ws + R.b_A, xgl + r0 + 18, R.b_S / 2 + 6) + 40
    bb = dict(x1=-Wp, x2=Wp, y1=mn(0, yt), y2=mx(R.h_P, yt + R.h_S))
    fs = opt.fs_force or mx((bb["x2"] - bb["x1"] + 240) / 34, 9)
    S = Feuille(bb, fs, opt); s = []
    # âme porteuse vue de face — tronçon coupé des deux côtés : les bords
    # gauche et droit sont des lignes de rupture ; semelles par la tranche
    s.append(_poly(["pp"], _rect_rompu(-Wp, 0, 2 * Wp, R.h_P, ("L", "R"), 0.55 * fs)))
    s.append(_path(["fl2"], [[(-Wp, R.tf_P), (Wp, R.tf_P)], [(-Wp, R.h_P - R.tf_P), (Wp, R.h_P - R.tf_P)]]))
    if R.r_P > 0:
        s.append(_path(["flr"], [[(-Wp, R.tf_P + R.r_P), (Wp, R.tf_P + R.r_P)],
                                 [(-Wp, R.h_P - R.tf_P - R.r_P), (Wp, R.h_P - R.tf_P - R.r_P)]]))
    # ailes A des deux cornières, en vraie grandeur ; tranche des ailes B
    for g in (-1, 1):
        xa = mn(g * ws, g * (ws + R.b_A)); s.append(_rect(["co"], xa, yc, R.b_A, R.L_C))
        xb = mn(g * ws, g * (ws + R.t_C)); s.append(_rect(["co2"], xb, yc, R.t_C, R.L_C))
    yp1 = yc + R.e1_P; ypl = yp1 + (R.n1_P - 1) * R.p1_P
    if R.bolt_P:
        dep = R.d_0 / 2 + 5
        for g in (-1, 1):
            for j in range(R.n2_P):
                xh = g * (xg + j * p2P)
                for i in range(R.n1_P):
                    s.append(_circle(["bo"], xh, yp1 + i * R.p1_P, r0))
        ax = [[(-xgl - dep, yp1 + i * R.p1_P), (xgl + dep, yp1 + i * R.p1_P)] for i in range(R.n1_P)]
        for g in (-1, 1):
            for j in range(R.n2_P):
                xh = g * (xg + j * p2P)
                ax.append([(xh, yp1 - dep), (xh, ypl + dep)])
        s.append(_path(["ax"], ax))
        if opt.fabrication:
            # renvoi de perçage du groupe P : les deux cornières et l'âme
            _renvoi(S, s, xgl + r0 * 0.72, ypl + r0 * 0.72, xgl + r0 + 1.6 * fs, ypl + 1.9 * fs,
                    js_str(2 * R.n1_P * R.n2_P) + "×Ø" + f0(R.d_0))
    else:
        # cordons A : bande verticale a·√2 au bout de chaque aile A
        z = N(u.a_P) * math.sqrt(2)
        for g in (-1, 1):
            s.append(_rect(["wb"], mn(g * (ws + R.b_A), g * (ws + R.b_A) + g * z), yc, z, R.L_C))
    # coupe de la poutre portée, par-devant : profil complet (le plan de
    # coupe est au-delà du grugeage), hachuré comme toute pièce coupée
    sec = _section_portee(R, yt)
    s.append(_poly(["ps"], sec))
    s.append(_path(["ht"], _hachures(sec)))
    # cotes : le groupe P se lit ici (sa vraie face)
    if R.bolt_P:
        S.dim(dict(id="gA", side="T", a=ws, b=xg, o1=yc, o2=yp1, sym="gA", val=R.g_A, key="gA_u", lvl=1, out="lo"))
        if R.n2_P > 1:
            S.dim(dict(id="p2P", side="T", a=xg, b=xgl, o1=yp1, o2=yp1, sym="p2", val=p2P, key="p2_P", lvl=1))
        S.dim(dict(id="p3", side="T", a=-xg, b=xg, o1=yp1, o2=yp1, sym="p3", val=R.p_3, lvl=1, calc=1))
        S.dim(dict(id="e1P", side="L", a=yc, b=yp1, o1=-xgl, o2=-xgl, sym="e1", val=R.e1_P, key="e1P_u", lvl=1, out="lo"))
        for i in range(1, R.n1_P):
            S.dim(dict(id="p1P", side="L", a=yp1 + (i - 1) * R.p1_P, b=yp1 + i * R.p1_P, o1=-xgl, o2=-xgl,
                       sym="p1", val=R.p1_P, key="p1P_u", lvl=1))
        # position du perçage depuis la référence de la PORTEUSE (son dessus) :
        # la cote de fabrication de l'âme porteuse, zt = Δz + zc + e1
        S.dim(dict(id="ztP", side="L", a=0, b=yp1, o1=-Wp, o2=-xgl, sym="zt", val=R.zt_P, lvl=1, calc=1))
    S.dim(dict(id="Lc", side="R", a=yc, b=yc + R.L_C, o1=ws + R.b_A, o2=ws + R.b_A, sym="Lc", val=R.L_C,
               key="LC_u", lvl=1))
    S.dim(dict(id="bS", side="B", a=-R.b_S / 2, b=R.b_S / 2, o1=yt + R.h_S, o2=yt + R.h_S, sym="bS",
               val=R.b_S, lvl=1, calc=1))
    S.name("T", 0, "Poutre principale" if u.profil_P == PERSO else u.profil_P)
    return S.finish(s, None, "Vue de droite : ailes A et perçage du groupe P")
