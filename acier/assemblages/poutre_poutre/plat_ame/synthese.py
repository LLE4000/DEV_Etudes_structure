# -*- coding: utf-8 -*-
"""Synthèse des vérifications du plat d'âme, regroupées par élément physique
— même structure que le module doubles cornières (écran + note). Rien n'est
recalculé."""
from .notation import ref_courte
from acier.assemblages.synthese_commune import lectures

TABLES = [
    ("boulons", "Boulons", [("bv", "Cisaillement du groupe"), ("gl", "Glissement")]),
    ("plat", "Plat d'âme",
     [("pdL", "Pression diamétrale"), ("pcg", "Cisaillement brut"), ("pcn", "Cisaillement net"),
      ("pcb", "Rupture de bloc"), ("pfl", "Flexion dans le plan"), ("plt", "Déversement (plat long)"),
      ("ptn", "Traction nette")]),
    ("portee", "Poutre secondaire (portée)",
     [("pdS", "Pression diamétrale – âme"), ("vgS", "Cisaillement brut – âme"), ("vnS", "Cisaillement net – âme"),
      ("vbS", "Rupture de bloc – âme"), ("abS", "Section ABCD – âme (plat long)"),
      ("mN", "Grugeage – flexion + V"), ("m2", "Grugeage – 2e file"),
      ("stN", "Grugeage – stabilité (c)"), ("stD", "Grugeage – stabilité (dc)"), ("tnS", "Traction nette – âme")]),
    ("porteuse", "Poutre principale (porteuse)",
     [("vlP", "Cisaillement local de l'âme"), ("poi", "Poinçonnement par le plat")]),
    ("soudure", "Soudure (double cordon)",
     [("w", "Effort au point critique"), ("wa", "Gorge minimale")]),
]
ELEMENTS = [("Boulons", "Boulons"), ("Plat d'âme", "Plat"), ("Poutre secondaire", "Portée"),
            ("Poutre principale", "Porteuse"), ("Soudure", "Soudure")]


COURT, court, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte)
