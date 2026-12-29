# -*- coding: utf-8 -*-
"""Synthèse des vérifications de la platine d'about sur poteau, regroupées
par élément physique — même structure que les modules existants (écran +
note). Rien n'est recalculé.

L'ordre des tables est celui de la liste ordonnée de l'étude
(`POUTRE_POTEAU.md` §8.3) : Boulons · Platine d'about · Poutre portée ·
Poteau porteur · Soudure. Le groupe « Poteau porteur » n'est JAMAIS vide ici
(la platine est boulonnée : la pression diamétrale du poteau est toujours
active), mais son contenu change avec le cas d'appui — tronçon en T de
l'aile et âme en traction transversale en cas (a), cisaillement local de
l'âme en cas (b)."""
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
    ("portee", "Poutre portée",
     [("vwS", "Âme – cisaillement sur hp"), ("vgS", "Grugeage – cisaillement"),
      ("mN", "Grugeage – flexion + V"), ("stN", "Grugeage – stabilité (c)"),
      ("stD", "Grugeage – stabilité (dc)"), ("tnS", "Âme – traction")]),
    ("poteau", "Poteau porteur",
     [("pdP", "Pression diamétrale"), ("vlP", "Cisaillement local de l'âme – brut"),
      ("vnP", "Cisaillement local de l'âme – net"), ("tfP", "Aile en flexion (tronçon en T)"),
      ("twtP", "Âme en traction transversale"), ("ahP", "Âme hors plan (chaînage)")]),
    ("soudure", "Soudure (double cordon)",
     [("w", "Effort au point critique"), ("wT", "Tying – cordons"), ("wa", "Gorge minimale")]),
]
ELEMENTS = [("Boulons", "Boulons"), ("Platine d'about", "Platine"), ("Poutre portée", "Portée"),
            ("Poteau porteur", "Poteau"), ("Soudure", "Soudure")]


COURT, court, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte, DETAIL_SEUL)
