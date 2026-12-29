# -*- coding: utf-8 -*-
"""Assemblage poutre–poutre par ÉCLISSES BOULONNÉES : le joint de continuité de deux poutres du même profilé.

Des couvre-joints boulonnés sur les semelles (extérieurs, intérieurs ou les deux) et deux éclisses boulonnées sur
l'âme transmettent N, V et M — EN 1993-1-8 et EN 1993-1-1, modèle de la note du bureau (variante prudente du guide
SCI P398 §4 : les semelles reprennent tout le moment).

- ``entrees``  : les données d'entrée, leurs défauts, leurs champs, le tableau des combinaisons ;
- ``modele``   : la section, la répartition des efforts, le groupe de boulons d'âme (fonctions pures) ;
- ``pieces``   : pression diamétrale, sections nettes, flambement entre boulons, modes de rupture de bloc ;
- ``verifs``   : les vérifications, combinaison par combinaison, chacune avec ses substitutions ;
- ``moteur``   : le calcul complet (géométrie retenue, Tableau 3.3, alertes, classement du joint) ;
- ``formules`` : les lignes « formule = valeurs = résultat » imprimées par l'écran et la note ;
- ``synthese``, ``notation``, ``texte`` : la mise en mots commune à l'écran et à la note ;
- ``schemas``  : élévation, vue en plan, coupe, efforts dans les boulons (kit de dessin de la famille) ;
- ``note``     : la note de calcul PDF ;
- ``exemples``: le cas de la note du bureau et les exemples publiés que l'écran charge (leur validation :
  ``tests/bancs_assemblages/eclisses.py``).
"""
