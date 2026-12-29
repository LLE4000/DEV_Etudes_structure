# -*- coding: utf-8 -*-
"""Le gabarit des notes acier — le CARTOUCHE et l'EN-TÊTE d'une page de suite (une responsabilité : l'identité de la
feuille).

- ``peindre_cartouche`` : le cartouche des planches (le plan de principe d'un assemblage, le dessin d'une cornière) —
  un cadre, des cases ``(titre, ligne 1, ligne 2, part de la largeur)`` : le titre en petites capitales, la première
  ligne en gras, la seconde dessous ; la case « ÉCHELLE » en titre. Le client compose ses cases (ce qu'elles disent
  est à lui), le kit les peint.
- ``bandeau_suite`` : l'en-tête d'une page de SUITE d'une note A3 (le bureau, la date et l'indice, le titre de la
  note « — suite », le projet et la partie, un filet) — la page 1 porte le bandeau du client."""
from acier.note_a3.feuille import M
from ndc_pdf import releve_textes as RT
from ndc_pdf import charte as CHARTE


# les champs LIBRES d'un cartouche (décision D6 du 17/12/2026 ; constat de relecture du 18/12/2026) : (rang de la case,
# ligne) — par défaut la seconde ligne de la première case, « projet · partie », que chaque client y écrit
LIBRES = ((0, 2),)


@RT.en_zone("cartouche", lambda d, S, cases, x0, y0, w, h, libres=LIBRES: (d.c, x0, y0, w, h))   # (le relevé des gardes)
def peindre_cartouche(d, S, cases, x0, y0, w, h, libres=LIBRES):
    """Le cadre du cartouche (``x0``, ``y0``, ``w``, ``h`` : en points, origine en bas à gauche) et ses ``cases``
    ``(titre, ligne 1, ligne 2, part de la largeur)`` ; ``S`` : le style (``ndc_pdf.styles.Encre``). Un CHAMP LIBRE
    d'identification (``libres`` : (rang de la case, ligne 1 ou 2) — projet, partie, nom du cas, tapés par l'utilisateur)
    trop long pour sa case est abrégé par « … » (``Doc.fit``), écrit en entier sur la page 1 : l'exception nommée,
    DÉCLARÉE ici (le relevé la porte). Un texte que le client compose doit tenir : tronqué, il reste une faute."""
    d.box(x0, y0, w, h, stroke=S.ink, lw=0.9)
    x = x0
    for i, (lab, l1, l2, part) in enumerate(cases):
        cw = w * part
        if i:
            d.line(x, y0 + 2, x, y0 + h - 2, S.rule, 0.6)
        with RT.zone("cartouche", d.c, x, y0, cw, h):          # (chaque CASE est déclarée : son texte n'en sort pas)
            d.t(x + 6, y0 + h - 10, lab, S.f_v, 5.4, S.mut, track=1.2)
            gras = S.f_h if lab == "ÉCHELLE" else CHARTE.GRAS
            d.t(x + 6, y0 + h - 21, d.fit(str(l1), gras, 7.2 if lab == "ÉCHELLE" else 6.6, cw - 12, libre=(i, 1) in libres),
                gras, 7.2 if lab == "ÉCHELLE" else 6.6, S.ink)
            if l2:
                d.t(x + 6, y0 + h - 32, d.fit(str(l2), S.f_b, 6.2, cw - 12, libre=(i, 2) in libres), S.f_b, 6.2, S.ink)
        x += cw


def bandeau_suite(d, S, doc, titre, suite=" — suite", dessiner=True):
    """L'en-tête d'une page de suite ; rend le haut de son corps (``dessiner`` faux : le mesure seulement)."""
    W, H = d.W, d.H
    y = H - M - 4
    if dessiner:
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b,
            8, S.mut, "right")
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
