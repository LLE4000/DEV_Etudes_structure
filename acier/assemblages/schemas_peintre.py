# -*- coding: utf-8 -*-
"""Le PEINTRE des scènes du kit de dessin des assemblages dans un PDF (ReportLab) : la scène que l'écran montre en SVG,
peinte en vectoriel — traits, hachures, textes et indices, cotes, cartouche —, à la boîte donnée (``peindre``) ou à une
échelle imposée (``peindre_echelle``). Les notes des assemblages, de la cornière d'appui et du garde-corps le lisent
ici ; ``api_web/note_cas.PEINTRE_SCENES`` nomme ce fichier.

(29/12/2026, migration vers le seul site, étape 6.) Ce fichier s'appelait ``poutre_poutre/doubles_cornieres/rapport.py`` :
il portait aussi le rapport A4 détaillé des doubles cornières, parti avec l'écran Streamlit (étape 3). Il a pris le nom
de ce qu'il fait, à côté du kit qu'il peint (``schemas_kit.py``) ; ses lignes n'ont pas changé.
"""
from reportlab.lib.colors import HexColor, Color

from ndc_pdf import fonts as FT
from ndc_pdf.fonts import draw_text, string_width
from ndc_pdf import releve_textes as RT
from ndc_pdf import charte as CHARTE
from acier.assemblages import schemas_kit as KIT
from acier.note_a3.developpement import unites


# ===================================================================
#  Peintre ReportLab de la scène (la même que le SVG)
# ===================================================================
def _couleur(hexa, alpha=1.0):
    c = HexColor(hexa)
    return Color(c.red, c.green, c.blue, alpha=alpha) if alpha < 1 else c


def _police(st):
    if st["bold"]:
        return CHARTE.GRAS
    if st["italic"]:
        return CHARTE.ITALIQUE
    return CHARTE.TEXTE


def _appliquer_style(c, st, s):
    """Remplissage et trait d'après le style résolu ; retourne (fill, stroke)."""
    fill = st["fill"] != "none"
    stroke = st["stroke"] != "none"
    if fill:
        c.setFillColor(_couleur(st["fill"], st["fo"]))
    if stroke:
        c.setStrokeColor(_couleur(st["stroke"]))
        c.setLineWidth(max(0.25, st["sw"] * 0.45))
        if st["dash"]:
            # motif complet (le trait d'axe est un mixte à quatre temps)
            c.setDash([d * 0.6 for d in st["dash"]])
        else:
            c.setDash()
    return fill, stroke


# (lot DH, étape 5, E2) la taille d'un texte de dessin sur le papier : jamais sous ``T_MIN`` pt (le filet du peintre : une vue
# donne elle-même sa taille finale AVANT de poser ses étiquettes, ``acier/etiquettes.py``), et son indice, comme dans les
# formules de la note (``ndc_pdf/mathx.py``), jamais sous ``T_MIN_INDICE`` pt sans dépasser le texte qu'il suit
T_MIN, T_MIN_INDICE = 3.0, 5.2


def taille_indice(taille):
    """La taille imprimée (pt) de l'indice d'un texte imprimé à ``taille`` pt."""
    return max(KIT.INDICE_TAILLE * taille, min(taille, T_MIN_INDICE))


def _morceaux(txt):
    """Un texte de dessin tel que le papier l'écrit : ses symboles et ses indices séparés, les unités de l'A3 (« kNm »)."""
    return KIT.morceaux_indice(unites(txt))


def largeur_imprimee(txt, police, taille):
    """La largeur imprimée (pt) d'un texte de dessin à ``taille`` pt, ses indices composés."""
    return sum(string_width(t, police, taille_indice(taille) if ind else taille) for t, ind in _morceaux(txt))


def largeur_note(pt):
    """La mesure de la NOTE pour la règle de place libre (``rdm/placement.py``, ``acier/etiquettes.py``) : la largeur d'un
    texte de dessin dans la police où ce peintre l'écrit (Carlito, ses indices composés), en unités du dessin — ``pt`` : les
    points imprimés d'une unité."""
    FT.register_all()

    def largeur(txt, taille, gras=False):
        return largeur_imprimee(txt, CHARTE.GRAS if gras else CHARTE.TEXTE, taille * pt) / pt
    return largeur


def _peindre_texte(c, x, y, txt, police, taille, couleur, align):
    """Un texte de dessin, chaque symbole avec son indice (« q_h » : q, h plus petit et plus bas)."""
    parts = _morceaux(txt)
    if len(parts) == 1:
        draw_text(c, x, y, parts[0][0], police, taille, couleur, align)
        return
    if align != "left":
        w = largeur_imprimee(txt, police, taille)
        x -= w / 2 if align == "center" else w
    for t, ind in parts:
        x += draw_text(c, x, y - (KIT.INDICE_CHUTE * taille if ind else 0.0), t, police, taille_indice(taille) if ind else taille,
                       couleur, "left")


def _peindre_prim(c, p, ctx, s, X, Y, palette):
    t = p["t"]
    if t == "g":
        sous = tuple(ctx) + tuple(p["cls"])
        if "x" in p:
            c.saveState()
            c.translate(X(p["x"]), Y(p["y"]))
            if p.get("rot"):
                c.rotate(90)          # rotate(-90) en repère y vers le bas
            for e in p["enfants"]:
                _peindre_prim(c, e, sous, s, lambda px: px * s, lambda py: -py * s, palette)
            c.restoreState()
        else:
            for e in p["enfants"]:
                _peindre_prim(c, e, sous, s, X, Y, palette)
        return
    st = KIT.style_prim(p, ctx, palette)       # les classes, puis la couleur que la primitive porte elle-même
    if t == "text":
        x = X(p["x"]) if p.get("x") is not None else X(0)
        y = Y(p["y"]) if p.get("y") is not None else Y(0)
        # l'ancre SVG du texte : « middle » centré, « end » calé à droite (le nom du support, « uV » des cornières), sinon à gauche
        anchor = p.get("anchor")
        align = "center" if anchor == "middle" or p.get("x") is None else ("right" if anchor == "end" else "left")
        _peindre_texte(c, x, y, p["txt"], _police(st), max(T_MIN, p["size"] * s), _couleur(st["tfill"]), align)
        return
    fill, stroke = _appliquer_style(c, st, s)
    if not fill and not stroke:
        return
    if t == "rect":
        x1, y1 = X(p["x"]), Y(p["y"] + p["h"])
        w, h = p["w"] * s, p["h"] * s
        if p.get("rx"):
            c.roundRect(x1, y1, w, h, p["rx"] * s, stroke=int(stroke), fill=int(fill))
        else:
            c.rect(x1, y1, w, h, stroke=int(stroke), fill=int(fill))
    elif t == "poly":
        pth = c.beginPath()
        for i, (x, y) in enumerate(p["pts"]):
            (pth.moveTo if i == 0 else pth.lineTo)(X(x), Y(y))
        pth.close()
        c.drawPath(pth, stroke=int(stroke), fill=int(fill))
    elif t == "path":
        pth = c.beginPath()
        for l in p["lignes"]:
            for i, (x, y) in enumerate(l):
                (pth.moveTo if i == 0 else pth.lineTo)(X(x), Y(y))
        c.drawPath(pth, stroke=int(stroke), fill=0)
    elif t == "circle":
        c.circle(X(p["cx"]), Y(p["cy"]), p["r"] * s, stroke=int(stroke), fill=int(fill))
    c.setDash()


def peindre_echelle(d, dessin, x, y, w, h, s, palette=None):
    """``_peindre_echelle``, dans sa zone « dessin » (le relevé des gardes des notes ; éteint, rien)."""
    with RT.zone("dessin", d.c, x, y, w, h):
        return _peindre_echelle(d, dessin, x, y, w, h, s, palette)


def _peindre_echelle(d, dessin, x, y, w, h, s, palette=None):
    """Peint une vue à l'échelle EXACTE ``s`` (pt par mm), centrée dans le
    rectangle ``(x, y, w, h)`` — pour le plan de principe, où les trois vues
    partagent une échelle normalisée."""
    palette = palette or KIT.PALETTE
    c = d.c
    vx, vy, vw, vh = dessin.viewbox
    ox = x + (w - vw * s) / 2 - vx * s
    oy = y + h - (h - vh * s) / 2 + vy * s

    def X(px):
        return ox + px * s

    def Y(py):
        return oy - py * s

    c.saveState()
    for p in dessin.corps:
        _peindre_prim(c, p, (), s, X, Y, palette)
    for p in dessin.cotes:
        _peindre_prim(c, p, (), s, X, Y, palette)
    c.restoreState()


def peindre(d, dessin, x, y, w, h, palette=None, marge=3):
    """``_peindre``, dans sa zone « dessin » (le relevé des gardes des notes ; éteint, rien)."""
    with RT.zone("dessin", d.c, x, y, w, h):
        return _peindre(d, dessin, x, y, w, h, palette, marge)


def _peindre(d, dessin, x, y, w, h, palette=None, marge=3):
    """Peint une vue dans le rectangle ``(x, y, w, h)`` du canevas (origine
    en bas à gauche), à l'échelle et centrée."""
    palette = palette or KIT.PALETTE
    c = d.c
    vx, vy, vw, vh = dessin.viewbox
    s = min((w - 2 * marge) / vw, (h - 2 * marge) / vh)
    ox = x + (w - vw * s) / 2 - vx * s
    oy = y + h - (h - vh * s) / 2 + vy * s

    def X(px):
        return ox + px * s

    def Y(py):
        return oy - py * s

    c.saveState()
    for p in dessin.corps:
        _peindre_prim(c, p, (), s, X, Y, palette)
    for p in dessin.cotes:
        _peindre_prim(c, p, (), s, X, Y, palette)
    for p in dessin.cartouche:
        _peindre_prim(c, p, ("cart",), s, X, Y, palette)
    c.restoreState()
    return s

