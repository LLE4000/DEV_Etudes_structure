# -*- coding: utf-8 -*-
"""Synthèse des vérifications de la platine d'about, regroupées par élément
physique — même structure que les deux autres assemblages (écran + note).
Rien n'est recalculé."""
from .notation import ref_courte
from .moteur import DETAIL_SEUL
from acier.assemblages.synthese_commune import lectures

TABLES = [
    ("boulons", "Boulons",
     [("bg", "Groupe : cisaillement et pression diam."), ("gl", "Glissement"),
      ("bvt", "Cisaillement + traction")]),
    ("platine", "Platine d'about",
     [("pcg", "Cisaillement brut"), ("pcn", "Cisaillement net"), ("pcb", "Rupture de bloc"),
      ("pip", "Flexion dans le plan (platine courte)"),
      ("ptT", "Flexion en traction (tronçon en T)"), ("pp", "Poinçonnement")]),
    ("portee", "Poutre secondaire (portée)",
     [("vwS", "Âme – cisaillement sur hp"), ("vgS", "Grugeage – cisaillement"),
      ("mN", "Grugeage – flexion + V"), ("stN", "Grugeage – stabilité (c)"),
      ("stD", "Grugeage – stabilité (dc)"), ("tnS", "Âme – traction")]),
    ("porteuse", "Poutre principale (porteuse)",
     [("pdP", "Pression diamétrale – âme"), ("vlP", "Cisaillement local brut"),
      ("vnP", "Cisaillement local net")]),
    ("soudure", "Soudure (double cordon)",
     [("w", "Effort au point critique"), ("wT", "Tying"), ("wa", "Gorge minimale")]),
]
ELEMENTS = [("Boulons", "Boulons"), ("Platine", "Platine"), ("Poutre secondaire", "Portée"),
            ("Poutre principale", "Porteuse"), ("Soudure", "Soudure")]


COURT, court, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte, DETAIL_SEUL)
