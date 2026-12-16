# -*- coding: utf-8 -*-
"""L'OCCULTATION (lot DH, G1) : la part de l'encre d'un texte que ce qui est peint APRÈS lui cache — le fond opaque
d'une autre étiquette, une pastille, une platine hachurée, un cartouche. Ni l'encre contre l'encre ni les traits
sombres sous une lettre ne le voient : un fond CLAIR peint sur un texte l'efface sans laisser d'encre.

La page est rendue deux fois, dans la même grille de pixels (une liste d'affichage par rendu, puis chaque texte dans
sa propre boîte) : F, telle quelle ; T, ses textes seuls (graphismes et images retirés par une rédaction PyMuPDF,
texte gardé). L'ENCRE d'un texte : ses pixels francs dans T (gris < ``ENCRE``) ; CACHÉE : ceux dont F s'écarte de T de
plus de ``ECART`` niveaux. Rien que pymupdf : les pixels sont comparés octet par octet (niveaux de gris)."""
import pymupdf

DPI = 144
K = DPI / 72.0
ENCRE = 110                   # un pixel d'encre franche (niveau de gris, 0 noir, 255 blanc)
ECART = 45                    # un pixel caché : F s'écarte de T d'au moins ce nombre de niveaux
MIN_PIXELS = 6                # en dessous, le texte n'a pas d'encre mesurable à cette résolution


class _Cache:
    pdf = None
    F = T = None
    listes = {}


def _listes(pdf, k):
    c = _Cache
    if c.pdf is not pdf:
        for d in (c.F, c.T):
            if d is not None:
                d.close()
        c.pdf, c.listes = pdf, {}
        c.F = pymupdf.open(stream=pdf, filetype="pdf")
        c.T = pymupdf.open(stream=pdf, filetype="pdf")
    if k not in c.listes:
        q = c.T[k]
        q.add_redact_annot(q.rect)
        q.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                           graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=pymupdf.PDF_REDACT_TEXT_NONE)
        c.listes[k] = (c.F[k].get_displaylist(), q.get_displaylist())
    return c.listes[k]


def parts_cachees(pdf, k, boites):
    """La part cachée (0 à 1) de chaque boîte d'encre ``(x0, y0, x1, y1)`` de la page ``k`` (0…) ; None : pas assez
    d'encre pour mesurer."""
    dlF, dlT = _listes(pdf, k)
    m = pymupdf.Matrix(K, K)
    out = []
    for b in boites:
        r = pymupdf.Rect(*b)
        if r.is_empty or r.width < 0.2 or r.height < 0.2:
            out.append(None)
            continue
        pf = dlF.get_pixmap(matrix=m, colorspace=pymupdf.csGRAY, clip=r, alpha=False)
        pt = dlT.get_pixmap(matrix=m, colorspace=pymupdf.csGRAY, clip=r, alpha=False)
        if (pf.w, pf.h) != (pt.w, pt.h):
            out.append(None)
            continue
        f, t = pf.samples, pt.samples
        encre = cache = 0
        for a, b_ in zip(t, f):
            if a < ENCRE:
                encre += 1
                if b_ - a > ECART or a - b_ > ECART:
                    cache += 1
        out.append(round(cache / encre, 3) if encre >= MIN_PIXELS else None)
    return out
