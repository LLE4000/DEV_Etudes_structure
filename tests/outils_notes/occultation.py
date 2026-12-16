# -*- coding: utf-8 -*-
"""L'OCCULTATION (lot DH, G1 ; constats de relecture du 16/12/2026) : la part de l'encre d'un texte que ce qui est peint
APRÈS lui cache — le fond opaque d'une autre étiquette, une pastille, une platine hachurée, un cartouche. Ni l'encre
contre l'encre ni les traits sombres sous une lettre ne le voient : un fond CLAIR peint sur un texte l'efface sans
laisser d'encre.

MESURÉE POUR CHAQUE TEXTE de la page (pas seulement ceux des dessins), en deux temps :
1. la GÉOMÉTRIE (l'ordre de peinture de la page, ``get_bboxlog`` : le rang d'un morceau de texte y est son ``seqno``) :
   un texte sur lequel rien n'est peint après lui (aucun fond, trait, image ni dégradé dont la boîte recouvre son encre)
   n'est pas caché — « rien après » ;
2. sinon, les PIXELS : la page est rendue dans la même grille, F telle quelle, T ses textes seuls (graphismes et images
   retirés par une rédaction PyMuPDF, texte gardé) ; l'ENCRE du texte : ses pixels francs dans T, CACHÉE : ceux dont F
   s'écarte de T. Le seuil suit la COULEUR du texte (sa luminance) : un texte foncé (jusqu'à 110 sur 255) garde les seuils
   d'origine (encre sous 110, écart de 45 niveaux) ; un texte gris ou coloré clair, ses pixels de cœur (couverts à 85 %),
   un écart à sa mesure ; un texte BLANC ou très clair se lit dans T2, ses textes seuls peints sur un fond noir, par ses
   pixels de cœur aussi. Un texte trop petit pour la grille de 144 dpi est relu à 288 dpi ;
3. un texte que les pixels ne mesurent pas (aucune encre franche même à 288 dpi) : la part de sa boîte que recouvrent
   les FONDS peints après lui — « géométrie » ; sans fond, il est NON MESURABLE, et dit comme tel (la garde le compte et
   le nomme, elle ne le tait pas).

Rien que pymupdf : les pixels sont comparés octet par octet (niveaux de gris)."""
import pymupdf

DPI, DPI_FIN = 144, 288
ENCRE = 110                   # un pixel d'encre franche d'un texte foncé (niveau de gris, 0 noir, 255 blanc)
ECART = 45                    # un pixel caché d'un texte foncé : F s'écarte de T d'au moins ce nombre de niveaux
MIN_PIXELS = 6                # en dessous, le texte n'a pas d'encre mesurable à cette résolution
FONCE, CLAIR = 110, 200       # luminances : un texte foncé (seuils d'origine) ; au-delà de CLAIR, lu sur fond noir
OCCULTANTS = {"fill-path", "stroke-path", "fill-image", "fill-imgmask", "fill-shade"}
FONDS = {"fill-path", "fill-image", "fill-imgmask", "fill-shade"}
CELLULE = 48.0                # (pt) la maille de l'index des boîtes peintes


class _Cache:
    pdf = None
    F = T = T2 = None
    listes = {}
    noir = {}


def _docs(pdf):
    c = _Cache
    if c.pdf is not pdf:
        for d in (c.F, c.T, c.T2):
            if d is not None:
                d.close()
        c.pdf, c.listes, c.noir = pdf, {}, {}
        c.F = pymupdf.open(stream=pdf, filetype="pdf")
        c.T = pymupdf.open(stream=pdf, filetype="pdf")
        c.T2 = pymupdf.open(stream=pdf, filetype="pdf")
    return c


def _textes_seuls(q, fond_noir=False):
    q.add_redact_annot(q.rect)
    q.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                       graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=pymupdf.PDF_REDACT_TEXT_NONE)
    if fond_noir:
        q.draw_rect(q.rect, color=None, fill=(0, 0, 0), overlay=False)


def _listes(pdf, k):
    c = _docs(pdf)
    if k not in c.listes:
        q = c.T[k]
        _textes_seuls(q)
        c.listes[k] = (c.F[k].get_displaylist(), q.get_displaylist())
    return c.listes[k]


def _liste_noire(pdf, k):
    c = _docs(pdf)
    if k not in c.noir:
        q = c.T2[k]
        _textes_seuls(q, fond_noir=True)
        c.noir[k] = q.get_displaylist()
    return c.noir[k]


def luminance(couleur):
    """La luminance (0 noir, 255 blanc) d'une couleur de texte lue par PyMuPDF (gris, RVB ou CMJN, de 0 à 1)."""
    c = tuple(couleur or ())
    if len(c) == 1:
        return 255.0 * c[0]
    if len(c) == 3:
        return 255.0 * (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
    if len(c) == 4:
        return 255.0 * (1 - c[3]) * (1 - (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]))
    return 0.0


CŒUR = 0.85                  # un texte gris, coloré clair ou blanc : seuls ses pixels couverts à 85 % au moins comptent


def _seuils(lum):
    """(fond noir ?, le pixel est-il d'encre ?, l'écart qui le dit caché) selon la luminance du texte. Pour un texte
    foncé, les seuils d'origine ; pour un texte gris ou clair, ses pixels de CŒUR seulement (couverts à 85 % au moins) :
    un pixel de bord mêle la couleur du texte à son fond, qui n'est celui de T que sur une page blanche (un chiffre
    blanc sur sa pastille orange se lisait « caché » par ses seuls bords — regard du 16/12/2026)."""
    if lum <= FONCE:
        return False, (lambda t: t < ENCRE), ECART
    if lum <= CLAIR:
        seuil = 255.0 - CŒUR * (255.0 - lum)
        return False, (lambda t: t <= seuil), max(12.0, ECART * (255.0 - lum) / (255.0 - FONCE))
    seuil = CŒUR * lum
    return True, (lambda t: t >= seuil), max(12.0, ECART * lum / 255.0)


def _pixels(dlF, dlT, boite, dpi, encre, ecart):
    """(pixels d'encre, pixels cachés) de la boîte, à la résolution ``dpi`` ; None : la grille ne s'accorde pas."""
    r = pymupdf.Rect(*boite)
    m = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    pf = dlF.get_pixmap(matrix=m, colorspace=pymupdf.csGRAY, clip=r, alpha=False)
    pt = dlT.get_pixmap(matrix=m, colorspace=pymupdf.csGRAY, clip=r, alpha=False)
    if (pf.w, pf.h) != (pt.w, pt.h):
        return None
    n = cache = 0
    for a, b_ in zip(pt.samples, pf.samples):
        if encre(a):
            n += 1
            if b_ - a > ecart or a - b_ > ecart:
                cache += 1
    return n, cache


def _index(peints):
    idx = {}
    for j, (_seq, _t, (x0, y0, x1, y1)) in enumerate(peints):
        for gx in range(int(x0 // CELLULE), int(x1 // CELLULE) + 1):
            for gy in range(int(y0 // CELLULE), int(y1 // CELLULE) + 1):
                idx.setdefault((gx, gy), []).append(j)
    return idx


def _recouvre(a, b, marge=0.05):
    return min(a[2], b[2]) - max(a[0], b[0]) > marge and min(a[3], b[3]) - max(a[1], b[1]) > marge


def _part_des_fonds(boite, fonds, n=12):
    """La part de la boîte que recouvrent des fonds (des boîtes), lue sur n × n points."""
    x0, y0, x1, y1 = boite
    dedans = 0
    for i in range(n):
        for j in range(n):
            x, y = x0 + (i + 0.5) * (x1 - x0) / n, y0 + (j + 0.5) * (y1 - y0) / n
            if any(f[0] <= x <= f[2] and f[1] <= y <= f[3] for f in fonds):
                dedans += 1
    return dedans / (n * n)


def mesurer(pdf, page, k, etiquettes):
    """Pour chaque étiquette (``lecture_pdf.etiquettes`` : « seqnos », « boite », « couleur ») de la page ``page``
    (rang ``k``, 0…) : (part cachée de 0 à 1 ou None, comment elle est mesurée — « rien après », « pixels », « pixels
    fins », « géométrie », « non mesurable », « sans encre »)."""
    peints = [(seq, t, r) for seq, (t, r) in enumerate(page.get_bboxlog()) if t in OCCULTANTS]
    idx = _index(peints)
    out = []
    for e in etiquettes:
        b = e.get("boite")
        if b is None or (b[2] - b[0]) < 0.2 or (b[3] - b[1]) < 0.2:
            out.append((None, "sans encre"))
            continue
        s0 = min(e.get("seqnos") or [e.get("seqno", 0)])
        vus, apres = set(), []
        for gx in range(int(b[0] // CELLULE), int(b[2] // CELLULE) + 1):
            for gy in range(int(b[1] // CELLULE), int(b[3] // CELLULE) + 1):
                for j in idx.get((gx, gy), ()):
                    if j not in vus:
                        vus.add(j)
                        seq, t, r = peints[j]
                        if seq > s0 and _recouvre(r, b):
                            apres.append((t, r))
        if not apres:
            out.append((0.0, "rien après"))
            continue
        noir, encre, ecart = _seuils(luminance(e.get("couleur")))
        dlF, dlT = _listes(pdf, k)
        if noir:
            dlT = _liste_noire(pdf, k)
        part = None
        for dpi, mode in ((DPI, "pixels"), (DPI_FIN, "pixels fins")):
            px = _pixels(dlF, dlT, b, dpi, encre, ecart)
            if px is not None and px[0] >= MIN_PIXELS:
                part = (round(px[1] / px[0], 3), mode)
                break
        if part is None:
            fonds = [r for t, r in apres if t in FONDS]
            part = (round(_part_des_fonds(b, fonds), 3), "géométrie") if fonds else (None, "non mesurable")
        out.append(part)
    return out


def parts_cachees(pdf, k, boites):
    """(L'ancienne lecture, gardée pour les outils : la part cachée de chaque boîte, textes foncés, 144 dpi.)"""
    dlF, dlT = _listes(pdf, k)
    out = []
    for b in boites:
        px = _pixels(dlF, dlT, b, DPI, lambda t: t < ENCRE, ECART) if b and (b[2] - b[0]) >= 0.2 and (b[3] - b[1]) >= 0.2 else None
        out.append(round(px[1] / px[0], 3) if px is not None and px[0] >= MIN_PIXELS else None)
    return out
