# -*- coding: utf-8 -*-
"""Le gabarit des notes A3 et A4 paysage : ce que leurs pages ont en commun, écrit une fois (30/12/2026).

- ``en_tete`` : la première ligne d'une page (le bureau ; « Note de calcul », la date, l'indice).
- ``bandeau`` : le haut de la page de calcul d'une note A4 (l'en-tête, le titre, l'identification, la pastille du statut).
- ``trois_colonnes`` : la page de méthode d'une note A4 (l'en-tête, le titre, trois colonnes séparées d'un filet).
- ``peindre_cartouche`` : le cartouche — un cadre, des cases ``(titre, ligne 1, ligne 2, part de la largeur)`` : le titre en
  petites capitales, la première ligne en gras, la seconde dessous. Le client compose ses cases (ce qu'elles disent est à
  lui), le kit les peint."""
from . import charte as CHARTE
from . import releve_textes as RT
from .kit import Frame, chip


def en_tete(d, S, doc, marge) -> float:
    """La première ligne d'une page : le bureau à gauche, « Note de calcul · date · indice » à droite ; rend son ordonnée."""
    y = d.H - marge - 4
    d.t(marge, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
    d.t(d.W - marge, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut, "right")
    return y


def bandeau(d, S, doc, marge, titre, cas, statut, largeur_ident=None):
    """Le haut de la page de calcul : l'en-tête ; ``titre`` et l'identification (le projet, la partie, le cas ; tronquée à
    ``largeur_ident``) ; un filet ; la pastille du ``statut`` (libellé, « ok », « att », « ko » ou « mut »). Rend (l'abscisse
    où la ligne continue après la pastille, son ordonnée, la couleur du statut)."""
    y = en_tete(d, S, doc, marge) - 15
    d.t(marge, y, titre, S.f_h, 12.5, S.ink)
    ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), "cas " + cas) if x)
    d.t(d.W - marge, y, d.fit(ident, S.f_b, 8, largeur_ident) if largeur_ident else ident, S.f_b, 8, S.ink, "right")
    y -= 8
    d.line(marge, y, d.W - marge, y, S.ink, 1.0)
    y -= 15
    col = getattr(S, statut[1])
    return marge + chip(d, marge, y - 3.2, statut[0], S.f_v, 6.6, "#FFFFFF", col) + 8, y, col


def trois_colonnes(d, S, doc, marge, gouttiere, bas, note, titre, references=None):
    """La page de méthode : le bureau, le nom de la ``note``, le ``titre`` de la page (``references(y)`` écrit à sa droite), un
    filet, puis trois colonnes jusqu'à ``bas`` (au-dessus du cartouche), séparées d'un filet ; rend les trois cadres."""
    y = d.H - marge - 4
    d.t(marge, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
    d.t(d.W - marge, y, note, S.f_b, 7.6, S.mut, "right")
    y -= 16
    d.t(marge, y, titre, S.f_h, 13.5, S.ink)
    if references:
        references(y)
    y -= 7
    d.line(marge, y, d.W - marge, y, S.ink, 1.0)
    top, wc = y - 6, (d.W - 2 * marge - 2 * gouttiere) / 3.0
    cadres = [Frame(marge + i * (wc + gouttiere), top, wc, bas) for i in range(3)]
    for c in cadres[1:]:
        d.line(c.x - gouttiere / 2, top, c.x - gouttiere / 2, bas, S.rule, 0.45)
    return cadres


# les champs LIBRES d'un cartouche (décision D6 du 17/12/2026 ; constat de relecture du 18/12/2026) : (rang de la case,
# ligne) — par défaut la seconde ligne de la première case, « projet · partie », que chaque client y écrit
LIBRES = ((0, 2),)
NOM_ET_IDENT = ((0, 1), (0, 2))         # une première case qui porte aussi le nom du cas, tapé par l'utilisateur


@RT.en_zone("cartouche", lambda d, S, cases, x0, y0, w, h, libres=LIBRES, ecrire=None: (d.c, x0, y0, w, h))   # (le relevé des gardes)
def peindre_cartouche(d, S, cases, x0, y0, w, h, libres=LIBRES, ecrire=None):
    """Le cadre du cartouche (``x0``, ``y0``, ``w``, ``h`` : en points, origine en bas à gauche) et ses ``cases``
    ``(titre, ligne 1, ligne 2, part de la largeur)`` ; ``S`` : le style (``ndc_pdf.styles.Encre``). Un CHAMP LIBRE
    d'identification (``libres`` : (rang de la case, ligne 1 ou 2) — projet, partie, nom du cas, tapés par l'utilisateur)
    trop long pour sa case est abrégé par « … » (``Doc.fit``), écrit en entier sur la page 1 : l'exception nommée,
    DÉCLARÉE ici (le relevé la porte). Un texte que le client compose doit tenir : tronqué, il reste une faute.
    ``ecrire`` : l'écriture du client, ses symboles à indice composés (``Note.rt``) ; à défaut un texte simple, et la case
    « ÉCHELLE » en titre."""
    d.box(x0, y0, w, h, stroke=S.ink, lw=0.9)
    x = x0
    for i, (lab, l1, l2, part) in enumerate(cases):
        cw = w * part
        if i:
            d.line(x, y0 + 2, x, y0 + h - 2, S.rule, 0.6)
        with RT.zone("cartouche", d.c, x, y0, cw, h):          # (chaque CASE est déclarée : son texte n'en sort pas)
            d.t(x + 6, y0 + h - 10, lab, S.f_v, 5.4, S.mut, track=1.2)
            grand = lab == "ÉCHELLE" and not ecrire
            for n, texte, y, police, taille in ((1, l1, y0 + h - 21, S.f_h if grand else CHARTE.GRAS, 7.2 if grand else 6.6),
                                                (2, l2, y0 + h - 32, S.f_b, 6.2)):
                if n == 2 and not l2:
                    continue
                if ecrire:
                    ecrire(d, x + 6, y, str(texte), taille, S.ink, font=police, width=cw - 12, libre=(i, n) in libres)
                else:
                    d.t(x + 6, y, d.fit(str(texte), police, taille, cw - 12, libre=(i, n) in libres), police, taille, S.ink)
        x += cw
