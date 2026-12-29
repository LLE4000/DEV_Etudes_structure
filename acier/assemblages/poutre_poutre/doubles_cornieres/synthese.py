# -*- coding: utf-8 -*-
"""Synthèse des vérifications, regroupées par élément physique — la même
structure pour l'écran (onglet Vérifications) et la note d'une page.

Rien n'est recalculé : les lignes lisent ``Ed``, ``Rd``, ``eta``, ``ok`` de
chaque ``Verification`` ; le taux d'un élément est le plus grand des taux
que le moteur a nommés dans son groupe.

- ``TABLES``               : les cinq tableaux (clé, titre, lignes) ;
- ``MATRICE_CORNIERES``    : lignes de la matrice aile A · aile B · max ;
- ``taux_par_element(R)``  : ``[(élément, η, ok), …]`` ;
- ``lignes(R, cle)``       : les lignes actives d'un tableau ;
- ``matrice_cornieres(R)`` : les lignes actives de la matrice.
"""
from .notation import ref_courte, ec
from acier.assemblages.synthese_commune import lectures, matrice

# Libellés courts des vérifications, par tableau
TABLES = [
    ("boulons", "Boulons", [("bv_S", "Cisaillement – groupe S"), ("bv_P", "Cisaillement – groupe P"),
                            ("bt_P", "Traction – groupe P"), ("bi_P", "Interaction V + T – groupe P"),
                            ("gl_S", "Glissement – groupe S"), ("gl_P", "Glissement – groupe P")]),
    ("portee", "Poutre secondaire (portée)",
     [("pdS", "Pression diamétrale – âme"), ("vgS", "Cisaillement brut – âme"), ("vnS", "Cisaillement net – âme"),
      ("vbS", "Rupture de bloc – âme"), ("mN", "Grugeage – flexion + V"), ("m2", "Grugeage – 2e file"),
      ("stN", "Grugeage – stabilité (c)"), ("stD", "Grugeage – stabilité (dc)"),
      ("tnS", "Traction nette – âme"), ("tbS", "Bloc en traction – âme")]),
    ("porteuse", "Poutre principale (porteuse)",
     [("pdP", "Pression diamétrale – âme"), ("vlP", "Cisaillement local brut"), ("vnP", "Cisaillement local net")]),
    ("cordons", "Cordons d'angle",
     [("wS", "Ailes B – effort au point critique"), ("waS", "Ailes B – gorge minimale"), ("wlS", "Ailes B – longueur minimale"),
      ("wP", "Ailes A – effort au point critique"), ("waP", "Ailes A – gorge minimale"), ("wlP", "Ailes A – longueur minimale")]),
]
# Matrice des cornières : (libellé, clé aile A, clé aile B)
MATRICE_CORNIERES = [("Pression diamétrale", "pdA", "pdB"), ("Cisaillement brut", "cgA", "cgB"),
                     ("Cisaillement net", "cnA", "cnB"), ("Rupture de bloc", "cbA", "cbB"),
                     ("Flexion dans le plan", "flA", "flB"), ("Traction nette", None, "tnB"),
                     ("Bloc en traction", None, "tbB"), ("Tronçon en T (NEd)", "tsA", None)]
ELEMENTS = [("Boulons", "Boulons"), ("Cornières", "Cornières"), ("Poutre secondaire", "Portée"),
            ("Poutre principale", "Porteuse"), ("Soudures", "Cordons")]

COURT, _, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte)
for _l, _a, _b in MATRICE_CORNIERES:
    if _a:
        COURT[_a] = "Aile A – " + _l[0].lower() + _l[1:]
    if _b:
        COURT[_b] = "Aile B – " + _l[0].lower() + _l[1:]
matrice_cornieres = matrice(MATRICE_CORNIERES, ref_courte)


def court(c):
    if c.key == "tsA" and "soudées" in c.label:        # ailes A soudées : la même ligne, mais pas un tronçon en T
        return "Aile A – flexion sous traction"
    return COURT.get(c.key, ec(c.label))


def lignes_ref(c):
    """La référence courte d'une vérification."""
    return ref_courte(c.ref)
