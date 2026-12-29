# -*- coding: utf-8 -*-
"""LA CHARTE GRAPHIQUE DES NOTES PDF — les polices et les tailles des notes s'écrivent ICI (migration vers le seul site,
étape 4, livraison 4-D, 29/12/2026).

C'est le pendant, pour le papier, de ``site/web/css/charte.css`` pour l'écran ; le document des deux est
``docs/site/CHARTE_GRAPHIQUE.md``. Hors de ce module et de la table des fichiers de police (``fonts.FONTS``), aucun
fichier des notes n'écrit un nom de police : ``tests/test_charte_pdf.py`` le refuse.

Un nom de police est une clé de ``fonts.FONTS`` (le fichier servi) ou une police de base du format PDF. Les tailles sont
en points. Toutes les valeurs sont celles que les notes écrivaient chacune de son côté avant le 29/12/2026 : ce module
ne change aucun document.
"""

# --- LES FAMILLES, par rôle
TEXTE = "Carlito"              # le corps : les libellés, les valeurs, le texte des formules
GRAS = "Carlito-Bold"          # ce qui ressort : un résultat, un verdict, un en-tête de tableau
ITALIQUE = "Carlito-Italic"    # les variables des formules
TITRE = "Poppins-Medium"       # les titres et les grandes valeurs
SYMBOLES = "Sym"               # les symboles des formules, et le caractère qu'une police n'a pas
# Les notes des poutres et des dalles en béton armé (``modules/export_pdf*.py``) s'écrivent dans les polices de BASE du
# format PDF : elles ne s'embarquent ni ne s'enregistrent. Les changer pour une police de ``fonts.FONTS`` demande de
# l'enregistrer d'abord (``fonts.register_all``), et de revoir la mise en page de ces deux notes.
BASE = "Helvetica"
BASE_GRAS = "Helvetica-Bold"
# Le kit employé SANS style : ses valeurs par défaut. Toutes les notes du site lui passent le leur.
KIT, KIT_GRAS, KIT_ITALIQUE = "Heros", "Heros-Bold", "Heros-Italic"

# --- LES TAILLES DE LA PLANCHE A4 (``styles.Style``, la note sur une page des modules en béton et des assemblages)
A4_FORMULE = 8.0               # une formule
A4_FORMULE_MIN = 6.0           # une formule trop large rétrécit jusque-là, pas plus
A4_LIGNE = 7.8                 # une ligne « libellé, symbole, valeur »
A4_LIBELLE = 6.3               # un libellé de case, une légende
A4_VERDICT = 7.3               # le verdict d'une vérification
A4_TITRE = 9.8                 # le titre d'un bloc
A4_TABLEAU = 6.6               # un tableau

# --- LES TAILLES DES NOTES A3 (``acier/note_a3/mise_en_page``, la note déroulée des modules en acier)
A3_CORPS = 7.6                 # les lignes de calcul
A3_TITRE = 10.0                # le titre d'un chapitre (et son verdict)
A3_REFERENCE = 6.5             # la référence, les notes
A3_GROUPE = 8.2                # le titre d'un groupe (élément physique)
A3_TABLEAU = 7.3               # les petits tableaux
A3_SECTION = 7.0               # les titres de section de la colonne grise (ÉLÉVATION…)
A3_HYPOTHESES = 6.9            # les hypothèses

# --- LES TAILLES DES TABLEAUX DES NOTES D'ASSEMBLAGES sur une planche A4 (doubles cornières, plat d'âme) : le corps,
#     l'en-tête, la référence, la formule, les données
ASM_TABLEAU, ASM_ENTETE, ASM_REFERENCE, ASM_FORMULE, ASM_DONNEES = 6.5, 5.6, 5.6, 6.0, 7.0
