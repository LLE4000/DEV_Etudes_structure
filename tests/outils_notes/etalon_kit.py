# -*- coding: utf-8 -*-
"""Le jeu d'essai FIGÉ du kit des notes PDF : la note de référence (``ndc_pdf/reference/NOTE_DE_CALCUL.pdf``) en est le
rendu attendu, comparé au texte et au pixel par ``tests/test_export_pdf_ndc.py``.

(30/12/2026) Il vivait dans ``ndc_pdf/data.py``, livré avec le site, et le kit le prenait par défaut quand on ne lui donnait
ni sections ni entête : une note sans données aurait imprimé cet exemple. Il est aux tests, et le kit exige ses données."""

DOC = dict(
    bureau="Bureau d'Études Valens",
    date="24/08/2026",
    indice=0,
    projet="",            # vide dans l'export d'origine
    partie="",
    titre="Note de calcul",
)

POUTRE = "Poutre 1"
SECTION = "Section A"
BETON = "C30/37"
ACIER = "B500"
ETAT = "Non vérifié"

COUPE = dict(
    b=200, h=400, enrobage=30, cadre_dia=10, d=340,
    lit_inf=dict(n=2, dia=16), lit_sup=dict(n=2, dia=16),
    b_label="b = 20 cm", h_label="h = 40 cm", c_label="c = 3,0 cm",
    d_label="d = 34 cm",
    lab_sup="Lit 1 : 2 Ø16", lab_sup2="402 mm²",
    lab_inf="Lit 1 : 2 Ø16", lab_inf2="402 mm²",
    lab_cadre="Étrier : Ø10", lab_cadre2="30 cm",
)

# (libellé, symbole, valeur, unité)
DIMENSIONS = [
    ("Largeur", "b", "20", "cm"),
    ("Hauteur", "h", "40", "cm"),
    ("Enrobage béton", None, "3,0", "cm"),
]
MATERIAUX = [
    ("Béton", None, "C30/37", ""),
    (None, "f_{ck}", "30", "N/mm²"),
    ("Acier", None, "B500", ""),
    ("Coefficient acier ELS", None, "1,50", ""),
    ("Contrainte de calcul acier", "f_{yd}", "333", "N/mm²"),
]
SOLLICITATIONS = [
    (None, "M_{inf}", "200,0", "kNm"),
    (None, "M_{sup}", "140,0", "kNm"),
    (None, "V", "230,0", "kN"),
]

BLOCS = [("DIMENSIONS", DIMENSIONS),
         ("MATÉRIAUX", MATERIAUX),
         ("SOLLICITATIONS", SOLLICITATIONS)]

# items : ("f", libellé, formule) | ("v", libellé, symbole, valeur, unité)
#         ("t", texte) | ("s", sous-titre) | ("k", verdict)
VERIFS = [
    dict(
        num=1, titre="Vérification de la hauteur",
        items=[
            ("f", "Hauteur utile minimale",
             r"h_{u,min} = \sqrt{\frac{200 \cdot 10^{6}}"
             r"{12,96 \cdot 200 \cdot 0,1709}} = \res{67,2 \u{cm}}"),
            ("f", "Hauteur minimale de la poutre",
             r"h_{u,min} + CDG_{arm} = 67,2 + 6,0 = \res{73,2 \u{cm}}"),
            ("v", "Hauteur minimale de la poutre", "h_{min}", "73,2", "cm"),
            ("v", "Hauteur de la poutre", "h", "40", "cm"),
            ("k", 0),
        ],
        verdicts=[dict(
            etat="ko",
            texte="Hauteur de la poutre : 40 cm < hauteur minimale de la poutre : 73,2 cm",
            gauche="40 cm", op="<", droite="73,2 cm", ratio=73.2 / 40.0,
            court="Hauteur")],
    ),
    dict(
        num=2, titre="Armatures inférieures",
        items=[
            ("v", "Moment inférieur", "M_{inf}", "200,0", "kNm"),
            ("f", "Hauteur utile", r"d_{u} = 40 - 6,0 = \res{34,0 \u{cm}}"),
            ("f", "Acier requis",
             r"A_{s,req} = \frac{200 \cdot 10^{6}}{333,3 \cdot 0,9 \cdot 340}"
             r" = \res{1961 \u{mm}^{2}}"),
            ("f", "Section d'acier min",
             r"A_{s,min} = \max{\frac{0,26 \cdot 2,9}{500} \cdot 200 \cdot 400 = 120 ; "
             r"0,0013 \cdot 200 \cdot 400 = 104 ; "
             r"0,25 \cdot A_{s,req,sup} = 0,25 \cdot 1373 = 343} = \res{343 \u{mm}^{2}}"),
            ("f", "Section d'acier max",
             r"A_{s,max} = 0,04 \cdot 200 \cdot 400 = \res{3200 \u{mm}^{2}}"),
            ("v", "Acier requis", "A_{s,req}", "1961", "mm²"),
            ("v", "Acier minimal", "A_{s,min}", "343", "mm²"),
            ("t", "On prend 2 Ø16 (402 mm²)"),
            ("k", 0),
        ],
        verdicts=[dict(
            etat="ko",
            texte="Section d'armature inférieure : 402 mm² < section d'armature requise : 1961 mm²",
            gauche="402 mm²", op="<", droite="1961 mm²", ratio=1961 / 402.0,
            court="Armatures inf.")],
    ),
    dict(
        num=3, titre="Armatures supérieures",
        items=[
            ("v", "Moment supérieur", "M_{sup}", "140,0", "kNm"),
            ("f", "Hauteur utile", r"d_{u} = 40 - 6,0 = \res{34,0 \u{cm}}"),
            ("f", "Acier requis",
             r"A_{s,req} = \frac{140 \cdot 10^{6}}{333,3 \cdot 0,9 \cdot 340}"
             r" = \res{1373 \u{mm}^{2}}"),
            ("f", "Section d'acier min",
             r"A_{s,min} = \max{\frac{0,26 \cdot 2,9}{500} \cdot 200 \cdot 400 = 120 ; "
             r"0,0013 \cdot 200 \cdot 400 = 104 ; "
             r"0,25 \cdot A_{s,req,inf} = 0,25 \cdot 1961 = 490} = \res{490 \u{mm}^{2}}"),
            ("f", "Section d'acier max",
             r"A_{s,max} = 0,04 \cdot 200 \cdot 400 = \res{3200 \u{mm}^{2}}"),
            ("v", "Acier requis", "A_{s,req}", "1373", "mm²"),
            ("v", "Acier minimal", "A_{s,min}", "490", "mm²"),
            ("t", "On prend 2 Ø16 (402 mm²)"),
            ("k", 0),
        ],
        verdicts=[dict(
            etat="ko",
            texte="Section d'armature supérieure : 402 mm² < section d'armature requise : 1373 mm²",
            gauche="402 mm²", op="<", droite="1373 mm²", ratio=1373 / 402.0,
            court="Armatures sup.")],
    ),
    dict(
        num=4, titre="Effort tranchant — étriers",
        items=[
            ("f", "Contrainte tangentielle",
             r"\tau = \frac{230 \cdot 10^{3}}{0,75 \cdot 200 \cdot 400}"
             r" = \res{3,83 \u{N/mm}^{2}}"),
            ("v", "Contrainte admissible", r"\tau_{adm}", "2,26", "N/mm²"),
            ("k", 0),
            ("s", "Étriers"),
            ("t", "On prend Étrier Ø10"),
            ("v", "Section", "A_{sw}", "157,1", "mm²"),
            ("f", "Pas théorique",
             r"s_{th} = \frac{157,1 \cdot 333,3 \cdot 340}{230 \cdot 10^{3}}"
             r" = \res{7,7 \u{cm}}"),
            ("f", "Pas maximal",
             r"s_{max} = \min{0,75 \cdot d ; 30} = \res{25,5 \u{cm}}"),
            ("f", "Pas admissible",
             r"s_{adm} = \min{7,7 ; 25,5} = \res{7,7 \u{cm}}"),
            ("v", "Pas retenu", "s", "30,0", "cm"),
            ("k", 1),
        ],
        verdicts=[
            dict(etat="ko",
                 texte="Contrainte tangentielle : 3,83 N/mm² > contrainte tangentielle "
                       "admissible : 2,26 N/mm²",
                 gauche="3,83 N/mm²", op=">", droite="2,26 N/mm²",
                 ratio=3.83 / 2.26, court="Cisaillement"),
            dict(etat="ko",
                 texte="Pas des armatures d'effort tranchant : 30,0 cm > pas maximal : 7,7 cm",
                 gauche="30,0 cm", op=">", droite="7,7 cm",
                 ratio=30.0 / 7.7, court="Pas des étriers"),
        ],
    ),
]


# Une planche paysage par section. Le rapport complet = page de garde
# portrait + une planche par entrée de SECTIONS.
SECTION_A = dict(
    poutre=POUTRE, section=SECTION, beton=BETON, acier=ACIER, etat=ETAT,
    coupe=COUPE, blocs=BLOCS, verifs=VERIFS,
)

SECTIONS = [SECTION_A]
