# -*- coding: utf-8 -*-
"""Synthèse des vérifications du plat d'âme sur poteau, regroupées par
élément physique — même structure que les modules poutre–poutre (écran +
note). Rien n'est recalculé.

L'ordre des tables est celui de la liste ordonnée de l'étude
(`POUTRE_POTEAU.md` §8.1) : Boulons · Plat d'âme · Poutre portée · Poteau
porteur · Soudure. En cas (a) le groupe « Poteau porteur » ne porte AUCUNE
vérification active (§4.4) : ``taux_par_element`` ne le rend pas et
``lignes`` est vide — l'écran l'écrit dans « Périmètre de la vérification »."""
from .notation import ref_courte
from acier.assemblages.synthese_commune import lectures

TABLES = [
    ("boulons", "Boulons",
     [("bv", "Cisaillement du groupe"), ("gl", "Glissement"),
      ("bvT", "Tying – boulons")]),
    ("plat", "Plat d'âme",
     [("pdL", "Pression diamétrale"), ("pcg", "Cisaillement brut"), ("pcn", "Cisaillement net"),
      ("pcb", "Rupture de bloc"), ("pfl", "Flexion dans le plan"), ("plt", "Déversement (plat long)"),
      ("ptn", "Traction nette"), ("pbt", "Bloc en traction")]),
    ("portee", "Poutre portée",
     [("pdS", "Pression diamétrale – âme"), ("vgS", "Cisaillement brut – âme"), ("vnS", "Cisaillement net – âme"),
      ("vbS", "Rupture de bloc – âme"), ("abS", "Section ABCD – âme (plat long)"),
      ("mN", "Grugeage – flexion + V"), ("m2", "Grugeage – 2e file"),
      ("stN", "Grugeage – stabilité (c)"), ("stD", "Grugeage – stabilité (dc)"),
      ("tnS", "Traction nette – âme"), ("tbS", "Bloc en traction – âme")]),
    ("poteau", "Poteau porteur",
     [("vlP", "Cisaillement local de l'âme"), ("poi", "Poinçonnement par le plat"),
      ("ahP", "Âme hors plan (chaînage)")]),
    ("soudure", "Soudure (double cordon)",
     [("w", "Effort au point critique"), ("wT", "Tying – cordons"), ("wa", "Gorge minimale")]),
]
ELEMENTS = [("Boulons", "Boulons"), ("Plat d'âme", "Plat"), ("Poutre portée", "Portée"),
            ("Poteau porteur", "Poteau"), ("Soudure", "Soudure")]


COURT, court, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte)
