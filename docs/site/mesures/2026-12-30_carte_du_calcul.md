# Mesure du 30/12/2026 — la carte du calcul : ce que les suites exécutent, et ce qu'elles n'exécutent pas

Relevé fait dans la nuit du 29 au 30/12/2026 sur `6c2d69fe`, la version en ligne depuis le 29/12/2026 à 22 h 39 UTC. Il
ouvre l'étape 7 de la migration (`MIGRATION_ETAPE_7.md`) : il dit OÙ relire. Aucun code ne change avec cette mesure.

## A. La question

Le propriétaire demande de « revérifier encore une fois toutes les lignes de code ». Le site compte 153 077 lignes de code
(`TAILLE_DU_CODE.md`) : tout relire n'est pas à la portée d'une semaine. La mesure répond à une question plus étroite, qui
borne la relecture : QUEL calcul aucune suite ne fait-elle tourner ? Une ligne qu'aucun contrôle n'exécute peut être
fausse sans qu'aucun rouge le dise ; c'est là qu'on relit d'abord.

## B. La méthode

- Les 295 suites de la batterie (toutes, hors les dix gardes des notes) sont jouées une fois dans la copie de contrôle,
  quatre à la fois, avec l'environnement de la porte ; l'outil de couverture (coverage 7.18.1, Python 3.12.3, relevé par
  `sys.monitoring`) est posé dans un environnement à part, pour ne pas toucher celui de la porte. Chaque suite est mesurée
  sous son nom, sous-processus compris. Durée : 5 172 s. Les 295 suites finissent avec le code 0 ; 285 exécutent au moins
  un fichier du site.
- Le périmètre est celui de `outils/taille_du_code.py` : 566 fichiers Python du site. Une UNITÉ est une fonction de module
  ou une méthode ; ses fonctions imbriquées comptent avec elle. Il y en a 9 361, dont 9 296 hors de `site/` (la
  construction du site, que les suites lancent dans un autre processus, n'est pas relevée). Les lignes sont les lignes de
  code de l'outil de mesure (ni blanches, ni commentaires, ni docstrings).
- Une unité est EXÉCUTÉE par une suite quand cette suite exécute au moins une instruction de son corps ; la ligne `def` ne
  compte pas, elle s'exécute au chargement du fichier.
- Les suites sont rangées en familles PAR LEUR NOM : gel (26 : témoins d'identité, parité gelée, photos figées, régression
  — elles comparent le site à lui-même), origine (2 : parité avec les outils d'origine du bureau), audit (23 : suites
  d'audit et de validation), écran (67 : adaptateurs et pages), note (24 : notes PDF), moteur (143 : toutes les autres).
  Ce rangement est une approximation, dite comme telle : il sert à ordonner une relecture, pas à prouver.
- Une unité que rien n'exécute est dite MORTE quand, de plus, aucun code vivant ne la nomme (la fermeture des noms du
  relevé de l'étape 5, nourrie ici des unités que les suites exécutent) ; sinon elle est NOMMÉE : une branche vivante que
  personne n'essaie.
- Une BRANCHE jamais prise est une suite d'instructions jamais exécutées qui se touchent, dans une unité que des suites
  exécutent par ailleurs. Ses instructions sont rangées par leur forme : refus (`raise`), sortie constante, message,
  contrôle, et CALCUL pour tout le reste.

## C. Le résultat : les unités

Calcul et dessin (les fichiers du site hors `api_web/`, `ndc_pdf/` et `site/`) : 5 305 unités, 68 824 lignes. Chaque case
donne unités / lignes.

| Module | Unités | Lignes | Jamais exécutées | Gel seul | Sans suite de moteur | Avec une suite de moteur |
|---|---|---|---|---|---|---|
| Soudures | 670 | 7 632 | 20 / 142 | — | 20 / 223 | 630 / 7 267 |
| Assemblages métalliques | 1 099 | 17 385 | 20 / 97 | 1 / 3 | 11 / 162 | 1 067 / 17 123 |
| Code commun (écran, note PDF, construction) | 774 | 8 229 | 19 / 53 | — | 8 / 40 | 747 / 8 136 |
| Cornières | 203 | 2 728 | 3 / 8 | — | 12 / 63 | 188 / 2 657 |
| Prix des grues | 200 | 2 860 | 3 / 12 | — | 3 / 30 | 194 / 2 818 |
| Charges sur plancher | 311 | 3 639 | 8 / 37 | — | — | 303 / 3 602 |
| Garde-corps | 340 | 4 616 | 4 / 21 | — | 2 / 9 | 334 / 4 586 |
| Générateur SAF | 195 | 2 320 | 2 / 5 | — | 1 / 10 | 192 / 2 305 |
| Choix de profilé | 413 | 6 346 | 1 / 3 | — | — | 412 / 6 343 |
| Flambement | 32 | 332 | 1 / 2 | — | — | 31 / 330 |
| Taux d'armature | 73 | 903 | 1 / 2 | — | — | 72 / 901 |
| Poutres bois | 72 | 1 008 | 1 / 2 | — | — | 71 / 1 006 |
| Catalogue des profilés | 93 | 783 | — | — | — | 93 / 783 |
| Tableau des armatures | 37 | 365 | — | — | — | 37 / 365 |
| Bibliothèques (béton, acier, autres) | 112 | 1 088 | — | — | — | 112 / 1 088 |
| Dalles et prédalles | 84 | 877 | — | — | — | 84 / 877 |
| Données béton | 32 | 175 | — | — | — | 32 / 175 |
| Enrobage | 16 | 216 | — | — | — | 16 / 216 |
| Fondations de grues | 234 | 3 283 | — | — | — | 234 / 3 283 |
| Maturité du béton | 109 | 1 231 | — | — | — | 109 / 1 231 |
| Poutres béton armé | 54 | 844 | — | — | — | 54 / 844 |
| Rigidité du sol | 152 | 1 964 | — | — | — | 152 / 1 964 |
| **Total** | 5 305 | 68 824 | 83 / 384 | 1 / 3 | 57 / 537 | 5 164 / 67 900 |

**5 164 unités sur 5 305 (67 900 lignes, 98.7 % des lignes) sont exécutées par au moins une suite de moteur, d'audit ou
d'origine.** Restent 83 unités jamais exécutées (384 lignes), 1 que seul le gel exécute (3 lignes) et 57 que n'exécutent
que des suites d'écran, de note ou de gel (537 lignes).

L'affichage, pour mémoire :

| Module | Unités | Lignes | Jamais exécutées | Gel seul | Sans suite de moteur | Avec une suite de moteur |
|---|---|---|---|---|---|---|
| Affichage (`api_web/`, `ndc_pdf/`) | 3 991 | 50 761 | 29 / 200 | 1 / 25 | 233 / 2 901 | 3 728 / 47 635 |

La classe « sans suite de moteur » dit où REGARDER, pas où un contrôle manque. Vérifié sur son calcul le plus lourd : la
résistance au glissement des boulons précontraints (`acier/boulonnerie.py` : `Fs_Rd`, `gamma_M3`, `precontrainte`,
`glissement`, 29 lignes ; EN 1993-1-8, § 3.9) y est rangée parce que sa suite s'appelle
`test_api_web_bibliotheque_boulons.py`. Cette suite la contrôle à la main — M20 8.8, un plan de frottement, μ = 0,30 :
F_p,C = 137,20 kN ; 37,42 kN, et 33,05 kN sous 20 kN de traction, en catégorie B ; 32,93 et 29,09 kN en catégorie C — et
la relecture du 30/12/2026 retrouve ces valeurs depuis les formules (3.6) à (3.8) de la norme.

## D. Les unités qu'aucune suite n'exécute

Hors de `site/`, calcul et affichage réunis : 112 unités, 584 lignes. Entre parenthèses, les lignes de code de chaque
unité.

### D.1 Mortes : 62 unités, 278 lignes — ni exécutées, ni nommées par du code vivant

- `acier/soudures/dessin.py` : `Canevas.ligne_px` (3), `Canevas.axe` (2), `Canevas.moment` (21), `Canevas.vecteur_moment`
  (18), `Canevas.cordon_taux` (12), `Canevas.cordon_exclu` (2), `Canevas.marque_G` (6), `Canevas.point_R` (4),
  `Canevas.repere_xy` (6), `Canevas.cartouche` (2).
- `acier/resultats.py` : `Verification.to_dict` (2), `Alerte.to_dict` (2), `Pince.to_dict` (2), `EffortBoulon.to_dict`
  (2).
- `api_web/soudures.py` : `_longueur` (2), `_ligne_methode` (6), `_efforts_saisis` (3), `_entete` (7).
- `ndc_pdf/kit.py` : `Frame.reset` (3), `gauge` (8), `coupe` (3).
- `rdm/geometrie_plane.py` : `Segment.__repr__` (2), `Arc.__repr__` (2), `Arc.direction` (4).
- `acier/assemblages/pied_poteau/platine_beton/manuel/synthese.py` : `lignes` (11), `taux_von_mises` (3).
- `acier/garde_corps/bibliotheque.py` : `libelle` (5), `encombrement` (2).
- `acier/soudures/arc.py` : `CordonArc.inverse` (2), `ProfilArc.formes` (3).
- `api_web/fondation_grue.py` : `choisir_section` (2), `selecteur` (2).
- `acier/assemblages/pied_poteau/platine_beton/moteur.py` : `_sens` (2).
- `acier/assemblages/pied_poteau/platine_beton/synthese.py` : `lignes` (13).
- `acier/assemblages/poutre_poutre/doubles_cornieres/formules.py` : `_v` (2).
- `acier/assemblages/poutre_poutre/eclisses/formules.py` : `textes` (9).
- `acier/assemblages/poutre_poutre/eclisses/synthese.py` : `combinaisons` (2).
- `acier/assemblages/poutre_poutre/eclisses/texte.py` : `nom_fichier` (9).
- `acier/boulonnerie.py` : `matrice` (2).
- `acier/corniere/entree.py` : `_u` (3).
- `acier/corniere/formules.py` : `coupe` (3).
- `acier/flambement/entree.py` : `copie` (2).
- `acier/garde_corps/charges.py` : `phrase` (12).
- `acier/garde_corps/etat.py` : `element_principal` (2).
- `acier/js.py` : `AttrDict.__delattr__` (2).
- `acier/note_a3/dessins.py` : `Dessinateur.peindre` (2).
- `acier/soudures/cordon.py` : `Cordon.inverse` (2).
- `acier/soudures/croquis.py` : `hauteur` (6).
- `acier/soudures/mecanique.py` : `_f` (2).
- `api_web/dalle_nappes.py` : `recues` (4).
- `api_web/dessin_poutre.py` : `svg` (16).
- `api_web/plaque_compact.py` : `ordre_faces` (3).
- `api_web/profil_saisie.py` : `_longueur` (2).
- `api_web/sol.py` : `choisir_section` (2).
- `beton/taux/entree.py` : `copie` (2).
- `ndc_pdf/mathx.py` : `Bar.__init__` (2).
- `plancher/charges/ecriture.py` : `_grouper` (6).
- `plancher/charges/modele.py` : `Plancher.type` (3).
- `rdm/section_cotes.py` : `_rang` (2).
- `rdm/section_exemples.py` : `exemples` (2).
- `saf/fondation_grue/plaque.py` : `Dalle.grille` (3).
- `saf/fondation_grue/proposition.py` : `tableau` (2).

### D.2 Nommées : 50 unités, 306 lignes — du code vivant les nomme, aucune suite ne les exécute

- `acier/assemblages/poutre_poutre/plat_ame/note.py` : `_deux_lignes` (19), `Note.taux` (2), `Note.texte_libre` (2),
  `Note.taux_assemblage` (3).
- `ndc_pdf/section.py` : `_lerp_col` (3), `_metal` (4), `_barre_acier` (11), `_hatch` (11).
- `plancher/charges/modele.py` : `Plancher.B` (3), `Plancher.elements` (2), `Plancher.EI_element` (2), `Plancher.g_perm`
  (2).
- `acier/assemblages/poutre_poutre/doubles_cornieres/note.py` : `Note.taux` (2), `Note.texte_libre` (2),
  `Note.taux_assemblage` (3).
- `acier/note_a3/dessins.py` : `Dessinateur.boite` (2), `Dessinateur.fs` (2), `Dessinateur.plus_petit_texte` (2).
- `acier/soudures/dessin.py` : `Canevas.anneau` (8), `Canevas.cache` (2), `Canevas.cote` (27).
- `ndc_pdf/build.py` : `build_all` (8), `_index` (39), `catalogue` (21).
- `acier/note_a3/tableau_calcul.py` : `_couper` (2), `_Colonne.replier` (15).
- `api_web/dessin_saf.py` : `_image` (6), `_carte_elements` (11).
- `grues/prix/xlsx.py` : `Feuille.style` (3), `Feuille.valeur` (2).
- `acier/assemblages/pied_poteau/platine_beton/manuel/synthese.py` : `titre_table` (2).
- `acier/assemblages/pied_poteau/platine_beton/synthese.py` : `titre_table` (5).
- `acier/assemblages/poutre_poteau/doubles_cornieres_poteau/moteur.py` : `bolt_table` (2).
- `acier/assemblages/poutre_poteau/plat_ame_poteau/moteur.py` : `bolt_table` (2).
- `acier/assemblages/poutre_poutre/eclisses/predim.py` : `apply_solution` (2).
- `acier/barre/developpement.py` : `blocs_moteur` (3).
- `acier/corniere/schemas.py` : `_Coupures.retire` (2).
- `acier/note_a3/mise_en_page.py` : `_Decale.line` (2).
- `acier/soudures/arc.py` : `CordonArc.u_B` (6).
- `acier/soudures/croquis.py` : `echelle` (8).
- `api_web/saf_bandes.py` : `niveau` (2).
- `api_web/soudures.py` : `elements` (2).
- `bois/poutre/note.py` : `_comb` (2).
- `grues/prix/import_loueur.py` : `annuler_demande` (7).
- `ndc_pdf/mathx.py` : `height` (3).
- `ndc_pdf/riche.py` : `_scinder` (2).
- `ndc_pdf/svg.py` : `_bezier` (12).
- `plancher/charges/dessin.py` : `Vue.m` (4).
- `plancher/charges/symboles.py` : `_chenilles` (15).
- `rdm/section_formes.py` : `_calcule` (2).

## E. Les branches de calcul jamais prises

Dans les unités de calcul et de dessin que des suites exécutent : 1 081 branches jamais prises, 1 474 instructions — 613
de calcul, 362 refus, 267 sorties constantes, 104 de contrôle, 66 messages, 62 en-têtes de bloc. Une branche « qui calcule
» porte au moins une instruction de calcul ; ses lignes sont celles du texte à relire.

| Module | Branches jamais prises | Instructions | Branches qui calculent | Instructions de calcul | Lignes à relire |
|---|---|---|---|---|---|
| Assemblages métalliques | 165 | 225 | 109 | 144 | 189 |
| Soudures | 154 | 240 | 76 | 131 | 166 |
| Code commun (écran, note PDF, construction) | 203 | 274 | 61 | 86 | 136 |
| Prix des grues | 104 | 180 | 42 | 82 | 100 |
| Garde-corps | 53 | 87 | 22 | 43 | 60 |
| Choix de profilé | 86 | 100 | 20 | 29 | 36 |
| Rigidité du sol | 50 | 66 | 16 | 21 | 33 |
| Charges sur plancher | 43 | 49 | 14 | 16 | 26 |
| Cornières | 26 | 33 | 13 | 14 | 20 |
| Fondations de grues | 25 | 30 | 8 | 12 | 13 |
| Maturité du béton | 39 | 46 | 9 | 10 | 16 |
| Générateur SAF | 44 | 46 | 8 | 9 | 10 |
| Poutres bois | 9 | 10 | 5 | 5 | 6 |
| Bibliothèques (béton, acier, autres) | 20 | 26 | 3 | 3 | 5 |
| Poutres béton armé | 10 | 10 | 3 | 3 | 3 |
| Taux d'armature | 15 | 15 | 2 | 2 | 2 |
| Catalogue des profilés | 9 | 11 | 1 | 1 | 1 |
| Dalles et prédalles | 12 | 12 | 1 | 1 | 1 |
| Données béton | 9 | 9 | 1 | 1 | 1 |
| Flambement | 4 | 4 | 0 | 0 | 0 |
| Enrobage | 1 | 1 | 0 | 0 | 0 |
| **Total** | 1 081 | 1 474 | 414 | 613 | 824 |

Par fichier (branches qui calculent / lignes à relire) :

- **Assemblages métalliques** : `acier/assemblages/poutre_poteau/doubles_cornieres_poteau/schemas.py` (16 / 24),
  `acier/assemblages/poutre_poutre/plat_ame/note.py` (4 / 18), `acier/assemblages/poutre_poutre/doubles_cornieres/note.py`
  (4 / 11), `acier/assemblages/pied_poteau/platine_beton/developpement_tiges.py` (5 / 9),
  `acier/assemblages/pied_poteau/platine_beton/manuel/moteur.py` (4 / 8),
  `acier/assemblages/poutre_poteau/plat_ame_poteau/schemas.py` (6 / 7),
  `acier/assemblages/poutre_poutre/plat_ame/schemas.py` (4 / 7), `acier/assemblages/propositions.py` (4 / 7),
  `acier/assemblages/ed_saisi.py` (3 / 6), `acier/assemblages/pied_poteau/platine_beton/developpement.py` (3 / 6),
  `acier/assemblages/pied_poteau/platine_beton/manuel/conversion.py` (4 / 6),
  `acier/assemblages/poutre_poutre/doubles_cornieres/formules.py` (2 / 6),
  `acier/assemblages/poutre_poutre/eclisses/predim.py` (5 / 6), `acier/assemblages/poutre_poutre/platine_about/schemas.py`
  (3 / 6), `acier/assemblages/schemas_kit.py` (6 / 6), `acier/assemblages/corrections.py` (3 / 5),
  `acier/assemblages/pied_poteau/platine_beton/entrees.py` (3 / 5), `acier/assemblages/materiau.py` (2 / 4),
  `acier/assemblages/pied_poteau/platine_beton/notation.py` (2 / 4),
  `acier/assemblages/poutre_poteau/doubles_cornieres_poteau/developpement.py` (3 / 4),
  `acier/assemblages/poutre_poteau/platine_about_poteau/schemas.py` (3 / 4),
  `acier/assemblages/poutre_poutre/doubles_cornieres/schemas.py` (2 / 4),
  `acier/assemblages/poutre_poutre/eclisses/texte.py` (2 / 4),
  `acier/assemblages/poutre_poutre/platine_about/developpement.py` (3 / 4), `acier/assemblages/entrees_communes.py` (1 /
  2), `acier/assemblages/note_a3.py` (1 / 2), `acier/assemblages/pied_poteau/platine_beton/exemples.py` (1 / 2),
  `acier/assemblages/pied_poteau/platine_beton/manuel/developpement.py` (1 / 2),
  `acier/assemblages/poutre_poutre/doubles_cornieres/developpement.py` (1 / 2),
  `acier/assemblages/pied_poteau/platine_beton/manuel/console.py` (1 / 1),
  `acier/assemblages/pied_poteau/platine_beton/manuel/elements.py` (1 / 1),
  `acier/assemblages/pied_poteau/platine_beton/moteur.py` (1 / 1),
  `acier/assemblages/poutre_poteau/plat_ame_poteau/developpement.py` (1 / 1),
  `acier/assemblages/poutre_poutre/eclisses/developpement.py` (1 / 1),
  `acier/assemblages/poutre_poutre/eclisses/schemas.py` (1 / 1), `acier/assemblages/schemas_peintre.py` (1 / 1),
  `acier/assemblages/synthese_commune.py` (1 / 1).
- **Soudures** : `acier/soudures/dessin.py` (6 / 39), `acier/soudures/croquis.py` (8 / 13), `acier/soudures/migration.py`
  (6 / 12), `acier/soudures/configurations.py` (4 / 9), `acier/soudures/personnaliser.py` (6 / 9),
  `acier/soudures/etat.py` (4 / 8), `acier/soudures/note_calcul.py` (1 / 8), `acier/soudures/prereglages.py` (2 / 7),
  `acier/soudures/trace.py` (6 / 7), `acier/soudures/arc.py` (3 / 6), `acier/soudures/libres.py` (3 / 6),
  `acier/soudures/developpement.py` (3 / 5), `acier/soudures/mecanique.py` (3 / 5), `acier/soudures/schemas.py` (4 / 5),
  `acier/soudures/affichage.py` (4 / 4), `acier/soudures/cordon.py` (1 / 4), `acier/soudures/scene.py` (2 / 4),
  `acier/soudures/topologie.py` (2 / 4), `acier/soudures/note_a3_vues.py` (2 / 3), `acier/soudures/deux_plats.py` (2 / 2),
  `acier/soudures/formules.py` (1 / 2), `acier/soudures/note_a3_textes.py` (1 / 2), `acier/soudures/doublons.py` (1 / 1),
  `acier/soudures/groupe.py` (1 / 1).
- **Code commun (écran, note PDF, construction)** : `rdm/section_cotes.py` (8 / 36), `rdm/section_document.py` (13 / 21),
  `acier/note_a3/developpement.py` (3 / 19), `rdm/section_formes_fermees.py` (6 / 15), `acier/ecriture.py` (3 / 5),
  `acier/note_a3/tableau_calcul.py` (3 / 5), `acier/projet.py` (2 / 4), `rdm/section_formes.py` (2 / 4),
  `rdm/section_scene.py` (4 / 4), `rdm/section_torsion.py` (3 / 4), `acier/js.py` (3 / 3), `rdm/section_libre.py` (1 / 3),
  `acier/tiges.py` (1 / 2), `rdm/formules.py` (1 / 2), `rdm/poutres.py` (1 / 2), `acier/etiquettes.py` (1 / 1),
  `acier/note_a3/dessins.py` (1 / 1), `rdm/formulaire_poutres.py` (1 / 1), `rdm/geometrie_plane.py` (1 / 1),
  `rdm/section_migration.py` (1 / 1), `rdm/section_suggestions.py` (1 / 1), `rdm/sections.py` (1 / 1).
- **Prix des grues** : `grues/prix/fichier_loueur.py` (2 / 32), `grues/prix/calcul.py` (6 / 13), `grues/prix/xlsx.py` (8 /
  13), `grues/prix/import_loueur.py` (6 / 11), `grues/prix/fondations.py` (5 / 9), `grues/prix/lecture_loueur.py` (5 / 8),
  `grues/prix/edition.py` (3 / 5), `grues/prix/periode.py` (2 / 3), `grues/prix/valeurs.py` (3 / 3), `grues/prix/base.py`
  (1 / 2), `grues/prix/ecussons.py` (1 / 1).
- **Garde-corps** : `acier/garde_corps/schemas.py` (9 / 42), `acier/garde_corps/fixation.py` (3 / 6),
  `acier/garde_corps/note.py` (5 / 6), `acier/garde_corps/etat.py` (1 / 2), `acier/garde_corps/membres.py` (2 / 2),
  `acier/garde_corps/charges.py` (1 / 1), `acier/garde_corps/geometrie.py` (1 / 1).
- **Choix de profilé** : `acier/barre/ec3_deversement.py` (4 / 6), `acier/barre/historique.py` (2 / 5),
  `acier/barre/prs.py` (3 / 5), `acier/barre/combinaisons.py` (2 / 4), `acier/barre/ec3_classe.py` (2 / 4),
  `acier/barre/mcr.py` (2 / 4), `acier/barre/raidisseurs.py` (1 / 3), `acier/barre/ame.py` (1 / 2),
  `acier/barre/ec3_flambement.py` (1 / 1), `acier/barre/ec3_interaction.py` (1 / 1), `acier/barre/enveloppe.py` (1 / 1).
- **Rigidité du sol** : `sol/imports.py` (8 / 20), `sol/frottement.py` (1 / 4), `sol/rigidite.py` (3 / 4),
  `sol/lecture.py` (2 / 3), `sol/qc_seul.py` (1 / 1), `sol/theorie.py` (1 / 1).
- **Charges sur plancher** : `plancher/charges/dessin.py` (8 / 18), `plancher/charges/etat.py` (3 / 5),
  `plancher/charges/diffusion.py` (1 / 1), `plancher/charges/note.py` (1 / 1), `plancher/charges/symboles.py` (1 / 1).
- **Cornières** : `acier/corniere/note_a3_plan.py` (3 / 7), `acier/corniere/schemas.py` (6 / 6),
  `acier/corniere/entree.py` (1 / 2), `acier/corniere/note_a3.py` (1 / 2), `acier/corniere/note_a3_carte.py` (1 / 2),
  `acier/corniere/moteur.py` (1 / 1).
- **Fondations de grues** : `beton/fondation_grue/export.py` (1 / 5), `beton/fondation_grue/formules.py` (2 / 3),
  `beton/fondation_grue/ecriture.py` (2 / 2), `beton/fondation_grue/schemas.py` (2 / 2), `beton/fondation_grue/entree.py`
  (1 / 1).
- **Maturité du béton** : `beton/maturite/meteo.py` (5 / 10), `beton/maturite/moteur.py` (2 / 4),
  `beton/maturite/entree.py` (1 / 1), `beton/maturite/releve.py` (1 / 1).
- **Générateur SAF** : `saf/fondation_grue/projet.py` (1 / 3), `saf/fondation_grue/sections.py` (3 / 3),
  `saf/fondation_grue/geometrie.py` (2 / 2), `saf/classeur.py` (1 / 1), `saf/fondation_grue/armatures.py` (1 / 1).
- **Poutres bois** : `bois/poutre/note.py` (5 / 6).
- **Bibliothèques (béton, acier, autres)** : `beton/bibliotheque/enrobage.py` (2 / 3), `beton/bibliotheque/ancrages.py` (1
  / 2).
- **Poutres béton armé** : `beton/poutre/geometrie.py` (2 / 2), `beton/poutre/moteur.py` (1 / 1).
- **Taux d'armature** : `beton/taux/geometrie.py` (1 / 1), `beton/taux/saisie.py` (1 / 1).
- **Catalogue des profilés** : `acier/profiles/familles.py` (1 / 1).
- **Dalles et prédalles** : `beton/dalle/moteur.py` (1 / 1).
- **Données béton** : `beton/donnees/ancrages.py` (1 / 1).

## F. Ce que la mesure ne dit pas

- EXÉCUTÉ n'est pas VÉRIFIÉ : une suite peut faire tourner une ligne sans contrôler ce qu'elle rend. La preuve de la
  justesse reste ailleurs — les deux tours d'audit (21 suites `test_audit*`), les références des outils d'origine, les
  exemples publiés. La mesure dit seulement où AUCUN contrôle ne peut rougir.
- Le navigateur n'est pas mesuré : le parcours au navigateur fait tourner le même Python dans la page, sans relevé. Une
  unité « morte » ici peut être appelée par un geste d'écran que seules les pages connaissent ; chaque retrait se prouve
  donc aussi par les pages et par le parcours (`MIGRATION_ETAPE_7.md`, § 4).
- Les dix gardes des notes ne sont pas jouées : elles refont les notes PDF du corpus, sans contrôler un chiffre de calcul.
- Les outils de cette mesure (`couverture.sh`, `carte.py`, `branches.py`) sont des outils de session, comme ceux du relevé
  de l'étape 5 ; ce document porte leurs règles et leurs résultats. Les verser dans `outils/`, avec une suite qui empêche
  la liste de grossir, est au plan des chantiers.

## G. Ce qu'on en fait

La relecture de l'étape 7 se borne à ce que la mesure désigne : les 62 unités mortes (à retirer), les 50 unités nommées et
les 414 branches qui calculent (824 lignes à relire), module par module, par ordre de conséquence ; chacune reçoit un
contrôle à la main, ou part si rien ne peut l'atteindre. Le plan : `MIGRATION_ETAPE_7.md`.
