# -*- coding: utf-8 -*-
"""Le gabarit A3 — l'EN-TÊTE des pages d'une note : le BANDEAU de sa page 1 (le titre, le verdict et son taux, ce qui
dimensionne), et celui d'une page de SUITE (le titre « — suite », le projet et la partie, un filet). Le cartouche et la
première ligne de toute page : ``ndc_pdf/gabarit.py``."""
from acier.note_a3.feuille import M
from ndc_pdf import charte as CHARTE
from ndc_pdf import gabarit as GAB
from ndc_pdf.kit import chip, mix
from ndc_pdf.styles import Encre

BOLD = CHARTE.GRAS


def bandeau(doc, titre, mot, couleur, taux="", dimensionnant="", droite="", lignes=()):
    """Le bandeau de la page 1 (le contrat de ``page.Page.bandeau`` : ``(d) → y``) : le ``titre`` (deux lignes au plus), le projet et
    la partie à droite ; le ``mot`` du verdict sur sa ``couleur`` (« ok », « att », « ko » ; une autre : le gris), « η max »
    (``taux`` ; vide : la note sans les taux, ou sans calcul), ce qui dimensionne, la méthode à ``droite`` ; puis les ``lignes`` de
    données, une par ligne."""
    S = Encre()

    def dessiner(d):
        W = d.W
        y = GAB.en_tete(d, S, doc, M) - 15
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        d.t(W - M, y, d.fit(ident, S.f_b, 8, 300), S.f_b, 8, S.ink, "right")
        larg = W - 2 * M - min(d.w(ident, S.f_b, 8), 300) - 24
        taille = 12.5
        morceaux = d.wrap(titre, S.f_h, taille, larg)
        while len(morceaux) > 2 and taille > 9.5:
            taille -= 0.5
            morceaux = d.wrap(titre, S.f_h, taille, larg)
        for i, ln in enumerate(morceaux[:2]):
            d.t(M, y, d.fit(ln, S.f_h, taille, larg) if i == 1 and len(morceaux) > 2 else ln, S.f_h, taille, S.ink)
            y -= taille * 1.22
        y += taille * 1.22 - 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        col = {"ok": S.ok, "att": S.att, "ko": S.ko}.get(couleur, S.mut)
        x = M + chip(d, M, y - 3.2, mot, S.f_v, 6.6, "#FFFFFF", col) + 8
        if taux:
            d.t(x, y, "η max " + taux, BOLD, 8.6, col)
            x += d.w("η max " + taux, BOLD, 8.6) + 5
        xr = W - M - d.w(droite, BOLD, 7.6)
        if dimensionnant:
            d.t(x, y, d.fit("— dimensionnant : " + dimensionnant, S.f_b, 8, xr - x - 8), S.f_b, 8, S.ink)
        d.t(xr, y, droite, BOLD, 7.6, S.acc)
        y -= 12
        for ligne in lignes:
            d.t(M, y, d.fit(ligne, S.f_b, 7.2, W - 2 * M), S.f_b, 7.2, S.ink)
            y -= 9.4
        y += 3
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4
    return dessiner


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
