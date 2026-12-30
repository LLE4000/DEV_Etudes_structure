# -*- coding: utf-8 -*-
"""Le gabarit des notes acier — l'EN-TÊTE d'une page de SUITE d'une note A3 (le bureau, la date et l'indice, le titre de la
note « — suite », le projet et la partie, un filet) : la page 1 porte le bandeau du client. Le cartouche et la première ligne
de toute page : ``ndc_pdf/gabarit.py``."""
from acier.note_a3.feuille import M
from ndc_pdf import gabarit as GAB


def bandeau_suite(d, S, doc, titre, suite=" — suite", dessiner=True):
    """L'en-tête d'une page de suite ; rend le haut de son corps (``dessiner`` faux : le mesure seulement)."""
    W, y = d.W, d.H - M - 4
    if dessiner:
        GAB.en_tete(d, S, doc, M)
    y -= 15
    ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
    if dessiner:
        d.t(M, y, titre + suite, S.f_h, 12.5, S.ink)
        if ident:
            d.t(W - M, y, ident, S.f_b, 8, S.ink, "right")
    y -= 8
    if dessiner:
        d.line(M, y, W - M, y, S.ink, 1.0)
    return y - 6
