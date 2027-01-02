# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la petite IMAGE d'une vérification (une responsabilité : ce qui peut céder, dessiné).

Décision du propriétaire du 02/01/2027 (« améliore un peu les 3 moins bonnes notes », sur l'avis du même jour : « aucun dessin
de ce qui casse ») : chaque ligne du tableau « Vérifications » porte l'image de ce qu'elle vérifie — le trou écrasé, le bloc
arraché, l'âme coupée —, et la vérification qui décide la même image en grand, avec sa phrase.

Une image est une suite de traits dans une boîte de 24 × 16, décrite par ``IMAGES`` : ``P`` un polygone plein (sa couleur,
ses points), ``L`` un trait (couleur, points), ``R`` un trait de RUPTURE (rouge, tirets), ``F`` une FORCE (flèche rouge), ``O``
un cercle (couleur, centre, rayon). Aucun texte : l'image ne dit rien de plus que le titre qu'elle accompagne.

``nature(titre)`` : l'image d'une vérification, choisie sur les MOTS de son titre (``MOTS``, le premier qui s'y trouve)."""
import re

from ndc_pdf.kit import hx
from ndc_pdf.styles import Encre

W, H = 24.0, 16.0
ACIER, CLAIR, CORDON, BETON, VIDE = "#D3DAE1", "#F6DEDB", "#C99A3B", "#E4E1DA", "#FFFFFF"
ENCRE, ROUGE, BOULON = Encre.ink, Encre.ko, Encre.acc

_PLAQUE = ("P", ACIER, 2, 1, 22, 1, 22, 15, 2, 15)
_TROUS = (("O", VIDE, 12, 12, 1.5), ("O", VIDE, 12, 8, 1.5), ("O", VIDE, 12, 4, 1.5))
_COUPE = (("F", 7, 5, 7, 11), ("F", 17, 11, 17, 5))
_TIRE = (("F", 7, 8, 1, 8), ("F", 17, 8, 23, 8))
_PLATS = (("P", ACIER, 1, 8.2, 17, 8.2, 17, 11.4, 1, 11.4), ("P", ACIER, 7, 4.6, 23, 4.6, 23, 7.8, 7, 7.8))
_BOULON = (("P", BOULON, 10.8, 2.6, 13.2, 2.6, 13.2, 13.4, 10.8, 13.4), ("P", BOULON, 9.2, 13, 14.8, 13, 14.8, 15, 9.2, 15),
           ("P", BOULON, 9.2, 1, 14.8, 1, 14.8, 3, 9.2, 3))
_I = (("P", ACIER, 7, 13, 17, 13, 17, 15, 7, 15), ("P", ACIER, 7, 1, 17, 1, 17, 3, 7, 3), ("P", ACIER, 11.2, 3, 12.8, 3, 12.8, 13, 11.2, 13))
_MASSIF = ("P", BETON, 2, 0.6, 22, 0.6, 22, 8, 2, 8)

# nature : (les traits, la phrase de l'image en grand)
IMAGES = {
    "trou": ((_PLAQUE, ("O", VIDE, 12.6, 8, 3.6), ("O", BOULON, 11.4, 8, 2.7), ("L", ROUGE, 9.9, 11.2, 8.9, 9.6, 8.6, 8, 8.9, 6.4, 9.9, 4.8),
              ("F", 7.8, 8, 3, 8)), "Le boulon écrase le bord du trou."),
    "bloc": ((_PLAQUE, ("P", CLAIR, 12, 15, 22, 15, 22, 4, 12, 4)) + _TROUS + (("R", 12, 15, 12, 4, 22, 4), ("F", 17.5, 12, 17.5, 6.5)),
             "Un bloc s'arrache le long des trous."),
    "nette": ((_PLAQUE,) + _TROUS + (("R", 12, 15, 12, 1),) + _COUPE, "La pièce se coupe au droit des trous."),
    "tiree": ((_PLAQUE,) + _TROUS + (("R", 12, 15, 12, 1),) + _TIRE, "La pièce tirée se rompt au droit des trous."),
    "section": ((_PLAQUE, ("R", 12, 15, 12, 1)) + _COUPE, "La pièce se cisaille sur toute sa hauteur."),
    "boulon": (_PLATS + _BOULON + (("R", 9, 8, 15, 8), ("F", 7, 9.8, 2, 9.8), ("F", 17, 6.2, 22, 6.2)), "Le boulon se cisaille entre les pièces."),
    "glissement": (_PLATS + _BOULON + (("F", 7, 9.8, 2, 9.8), ("F", 17, 6.2, 22, 6.2)), "Les pièces glissent l'une sur l'autre."),
    "traction": (_PLATS[:1] + (("P", ACIER, 7, 4.6, 17, 4.6, 17, 7.8, 7, 7.8),) + _BOULON + (("F", 20, 9, 20, 15), ("F", 20, 7, 20, 1)), "Le boulon est tiré."),
    "te": ((("P", ACIER, 1, 2, 8, 2, 11, 5, 13, 5, 16, 2, 23, 2, 23, 4, 16.6, 4, 13.2, 7.4, 13.2, 12, 10.8, 12, 10.8, 7.4, 7.4, 4, 1, 4),
            ("P", BOULON, 3.4, 0.6, 5, 0.6, 5, 6, 3.4, 6), ("P", BOULON, 19, 0.6, 20.6, 0.6, 20.6, 6, 19, 6), ("F", 12, 10.5, 12, 15.6)),
           "La pièce tirée plie entre les boulons."),
    "poincon": ((("P", ACIER, 1, 5, 23, 5, 23, 9, 1, 9), ("P", CLAIR, 8.4, 5, 15.6, 5, 14, 9, 10, 9), ("R", 8.4, 5, 10, 9), ("R", 15.6, 5, 14, 9),
                 ("F", 12, 7, 12, 15)), "La pièce se perce sous l'effort."),
    "grugeage": ((("P", ACIER, 2, 2, 22, 2, 22, 14, 9, 14, 9, 10, 2, 10), ("L", ENCRE, 9, 12.4, 22, 12.4), ("L", ENCRE, 2, 3.6, 22, 3.6),
                  ("R", 9, 10, 9, 2), ("F", 5, 5, 5, 9.6)), "La section réduite plie au bord de l'entaille."),
    "flexion": ((("P", ACIER, 2, 10.4, 7, 8.6, 12, 8, 17, 8.6, 22, 10.4, 22, 7.6, 17, 5.8, 12, 5.2, 7, 5.8, 2, 7.6), ("F", 12, 14.8, 12, 8.6),
                 ("P", VIDE, 2, 7.4, 0.6, 4.4, 3.4, 4.4), ("P", VIDE, 22, 7.4, 20.6, 4.4, 23.4, 4.4)), "La pièce plie."),
    "deversement": ((("L", ENCRE, 5, 14.6, 13, 14.6), ("L", ENCRE, 9, 14.6, 9, 2.6), ("P", ACIER, 5, 1, 13, 1, 13, 2.6, 5, 2.6),
                     ("P", ACIER, 8.3, 2.6, 9.7, 2.6, 13.6, 12, 12.2, 12.6), ("P", ACIER, 9, 13.5, 16.3, 10.5, 16.9, 12, 9.6, 15),
                     ("F", 17.4, 11.4, 23, 9.2)), "La semelle comprimée part de côté."),
    "flambement": ((("L", ENCRE, 4, 6, 20, 6), ("P", ACIER, 4, 6.6, 8, 9.4, 12, 10.4, 16, 9.4, 20, 6.6, 20, 5.2, 16, 7.8, 12, 8.8, 8, 7.8, 4, 5.2),
                    ("F", 0.4, 6, 3.6, 6), ("F", 23.6, 6, 20.4, 6)), "La pièce comprimée part de côté."),
    "ame": ((("P", ACIER, 2, 11.4, 22, 11.4, 22, 13.2, 2, 13.2), ("P", ACIER, 2, 1, 22, 1, 22, 2.8, 2, 2.8), ("P", CLAIR, 8.4, 11.4, 15.6, 11.4, 17.4, 2.8, 6.6, 2.8),
             ("R", 8.4, 11.4, 6.6, 2.8), ("R", 15.6, 11.4, 17.4, 2.8), ("F", 12, 16.4, 12, 12.8)), "L'âme s'écrase sous la force."),
    "contrainte": ((("P", ACIER, 2, 13, 12, 13, 12, 15, 2, 15), ("P", ACIER, 2, 1, 12, 1, 12, 3, 2, 3), ("P", ACIER, 6.2, 3, 7.8, 3, 7.8, 13, 6.2, 13),
                    ("P", CLAIR, 18, 15, 22.6, 15, 18, 8), ("P", "#DDE3F7", 18, 8, 18, 1, 13.6, 1)), "La contrainte la plus forte de la section."),
    "normal": ((("P", ACIER, 5, 5.4, 19, 5.4, 19, 10.6, 5, 10.6), ("F", 5, 8, 0.6, 8), ("F", 19, 8, 23.4, 8)), "La pièce est tirée ou comprimée."),
    "torsion": (_I + (("L", ROUGE, 18, 13.6, 19.9, 11.4, 20.6, 8.6), ("F", 20.6, 8.6, 19.2, 3), ("L", ROUGE, 6, 2.4, 4.1, 4.6, 3.4, 7.4), ("F", 3.4, 7.4, 4.8, 13)),
                "La section tourne sur elle-même."),
    "soudure": ((("P", ACIER, 1, 1, 23, 1, 23, 4, 1, 4), ("P", ACIER, 6, 4, 9.6, 4, 9.6, 15, 6, 15), ("P", CORDON, 9.6, 4, 17, 4, 9.6, 11.4), ("R", 9.6, 4, 13.3, 7.7)),
                "Le cordon se rompt dans sa gorge."),
    "beton": ((_MASSIF, ("P", ACIER, 5, 8, 19, 8, 19, 10, 5, 10), ("P", ACIER, 10.6, 10, 13.4, 10, 13.4, 15.4, 10.6, 15.4), ("F", 7, 2, 7, 7.4), ("F", 12, 2, 12, 7.4), ("F", 17, 2, 17, 7.4)),
              "Le béton s'écrase sous la platine."),
    "ancrage": ((_MASSIF, ("P", CLAIR, 4, 8, 20, 8, 13.4, 2.4, 10.6, 2.4), ("P", BOULON, 11.3, 2.4, 12.7, 2.4, 12.7, 11, 11.3, 11), ("R", 4, 8, 10.6, 2.4), ("R", 20, 8, 13.4, 2.4),
                 ("F", 12, 11, 12, 15.8)), "La tige arrache un cône de béton."),
    "interaction": ((("L", ENCRE, 4, 15, 4, 2, 21, 2), ("P", "#DCEADF", 4, 2, 4, 13, 9, 12, 14, 9, 18, 2), ("O", ROUGE, 9.4, 6.4, 1.3)), "Les deux efforts agissent ensemble."),
    "pinces": ((("P", ACIER, 4, 1, 22, 1, 22, 15, 4, 15), ("O", VIDE, 14, 6.6, 2.4), ("L", BOULON, 4, 6.6, 11.6, 6.6), ("L", BOULON, 14, 15, 14, 9)), "Les boulons sont assez loin des bords."),
}

MOTS = tuple((re.compile(m, re.I), n) for m, n in (
    (r"pinces", "pinces"), (r"interaction|niveau \d|flexion (?:composée|\+ N)|6\.6[12]", "interaction"),
    (r"cordon|gorge|longueurs? efficace|soudure|comparaison|σ⊥|point critique", "soudure"), (r"bloc", "bloc"), (r"pression diam", "trou"),
    (r"poinçon", "poincon"), (r"cône|arrachement|pry|bord en cisaillement", "ancrage"), (r"fjd|béton", "beton"),
    (r"^comprimée|hors plan|épaisseur requise", "flexion"), (r"glissement", "glissement"), (r"tronçon en T|aile en flexion|au nu", "te"),
    (r"grugeage", "grugeage"), (r"traction nette|traction – section nette", "tiree"), (r"déversement|stabilité", "deversement"),
    (r"torsion", "torsion"), (r"flambement", "flambement"), (r"appui|charge à|force|jonction|écrasement|voilement|raidisseur", "ame"),
    (r"traction – groupe|tying|^traction$", "traction"), (r"contrainte|pièce soudée", "contrainte"), (r"net", "nette"),
    (r"cisaillement (?:– groupe|du groupe)|^cisaillement$|groupe", "boulon"), (r"cisaillement|tranchant|section", "section"),
    (r"flexion|moment", "flexion"), (r"traction|compr|normal", "normal")))


def nature(titre, groupe=""):
    """L'image (une clé de ``IMAGES``) de la vérification ``titre`` ; "" quand aucun de ses mots n'en nomme une. D'un ``groupe`` de
    soudures, c'est toujours le cordon qui peut se rompre (« Tying ») ; en service, une contrainte (« Semelle – sup. »)."""
    if groupe.startswith("Soudure"):
        return "soudure"
    return next((n for m, n in MOTS if m.search(titre)), "contrainte" if groupe == "Service" else "")


def peindre(d, nom, x, y, w, h):
    """L'image ``nom`` dans le cadre (x, y, w, h), à ses proportions, calée à gauche et centrée en hauteur."""
    k = min(w / W, h / H)
    y += (h - k * H) / 2
    c, ep = d.c, 0.38 + 0.13 * k

    def chemin(pts, ferme):
        p = c.beginPath()
        p.moveTo(x + k * pts[0], y + k * pts[1])
        for i in range(2, len(pts), 2):
            p.lineTo(x + k * pts[i], y + k * pts[i + 1])
        if ferme:
            p.close()
        return p
    c.saveState()
    c.setLineJoin(1)
    c.setLineCap(1)
    for genre, *a in IMAGES[nom][0]:
        if genre == "P":
            c.setFillColor(hx(a[0]))
            c.setStrokeColor(hx(ENCRE))
            c.setLineWidth(0.7 * ep)
            c.drawPath(chemin(a[1:], True), stroke=1, fill=1)
        elif genre == "O":
            c.setFillColor(hx(a[0]))
            c.setStrokeColor(hx(ENCRE))
            c.setLineWidth(0.7 * ep)
            c.circle(x + k * a[1], y + k * a[2], k * a[3], stroke=1, fill=1)
        elif genre in ("L", "R"):
            c.setStrokeColor(hx(ROUGE if genre == "R" else a[0]))
            c.setLineWidth((1.5 if genre == "R" else 0.9) * ep)
            if genre == "R":
                c.setDash(2.2 * ep, 2.4 * ep)
            c.drawPath(chemin(a if genre == "R" else a[1:], False), stroke=1, fill=0)
            c.setDash()
        else:
            x1, y1, x2, y2 = (x + k * a[0], y + k * a[1], x + k * a[2], y + k * a[3])
            lg = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            ux, uy = (x2 - x1) / lg, (y2 - y1) / lg
            t = min(0.55 * lg, 2.0 * k + 0.6)
            c.setStrokeColor(hx(ROUGE))
            c.setFillColor(hx(ROUGE))
            c.setLineWidth(1.3 * ep)
            c.line(x1, y1, x2 - ux * t * 0.8, y2 - uy * t * 0.8)
            p = c.beginPath()
            p.moveTo(x2, y2)
            p.lineTo(x2 - ux * t - uy * t * 0.5, y2 - uy * t + ux * t * 0.5)
            p.lineTo(x2 - ux * t + uy * t * 0.5, y2 - uy * t - ux * t * 0.5)
            p.close()
            c.drawPath(p, stroke=0, fill=1)
    c.restoreState()
