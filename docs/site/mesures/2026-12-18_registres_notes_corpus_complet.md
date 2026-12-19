# Registres des gardes des notes au corpus complet, fin de l'étape 3 — mesure du 18/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 3, Traitement : les
quatre registres des gardes des notes rétrécis par leur outil sur le corpus complet, après les parts P5, P6, Q2 (K2.5),
P7, PL et les constats des trois relectures.

## Conditions

- **Code** : branche `rs/defauts-classes`, c0b26a9 (les constats de relecture traités) ; registres écrits par e5a62c9
  (seuls des registres changent : la clé du corpus ne les lit pas).
- **Corpus des notes complet**, cache par défaut, ni `NOTES_ENTREES` ni `NOTES_FILTRE` : clés `ad308bf43ef63f2c`
  (rendus) et `b27f0e28cc6bf675` (lectures) ; 1 670 entrées, 2 875 rendus dont 27 refus (les 27 attendus), soit 2 848
  documents jugés ; sonde 950 s, rendu 787 s, lecture 762 s, le 18/12/2026 au soir (généré par la batterie ciblée).
- **L'outil** : `tests/outils_notes/ecrire_registres.py --documents --accepter-perdus`, puis `--retirer` (les quatre
  gardes). Aucune option nouvelle, aucun registre retouché à la main.

## A. Avant l'outil : aucune faute nouvelle, aucun renommage

| garde | fautes trouvées | au registre | nouvelles | renommées | à retirer |
|---|---:|---:|---:|---:|---:|
| coupures_notes | 0 | 5 129 | 0 | 0 | 5 129 |
| textes_dessins | 1 220 | 1 422 | 0 | 0 | 202 |
| sans_taux_valeurs | 4 742 | 5 963 | 0 | 0 | 1 221 |
| point_decimal_notes | 5 794 | 5 866 | 0 | 0 | 72 |

Un renommage, c'est une faute nouvelle et une faute disparue du même document et du même motif : aucune. L'identité de P0
(le contexte dans le texte entier) a tenu à travers toutes les coupures déplacées de l'étape.

Ce qui sort, par correction :
- `coupures_notes` : tout (K3.1, K3.3 : la règle des coupures de P5 et ses suites) — le registre est VIDE ;
- `textes_dessins` : soudures K1.3 140 (le croquis de la note, chaque texte à une place libre), profil K1.1 32, les
  essais de mise en page du kit 25 (ci-dessous, B), bois 5 ;
- `sans_taux_valeurs` : profil 1 130 (K2.5, la note sans les taux d'une interaction ; dont la fausse faute qu'une fin de
  ligne fabriquait), plancher K2.6 54 (la phrase de la méthode sans repère), profil K2.4 22 (« de le » classeur), soudures
  K2.1 9 (la note v1 ne cite plus que les conventions de calcul), soudures 6 (les composantes « 0,7071 » d'un vecteur
  unitaire, excusées par le juge) ;
- `point_decimal_notes` : plancher K4.2 54, soudures K4.1 18.

## B. Les documents

- **3 perdus, justifiés (décision du bureau du 18/12/2026)** : `test_assemblages_note:kit:a00327616564`,
  `…:4502eba352af`, `…:6ba9474e64a7` — les ESSAIS de mise en page du rapport A4 détaillé des doubles cornières
  (`rapport._essai` : une planche rendue dans un fichier temporaire pour lire ses débordements, puis effacée ; une page
  chacun). Ce rapport n'a aucun chemin dans le site (l'interface Streamlit seule : ni l'écran, ni le routeur, ni une
  note faite par le navigateur) ; ses essais ne sont pas des notes : le corpus ne les relève plus
  (`tests/outils_notes/sources.ESSAIS`). Le rendu final de ce rapport n'a jamais été dans le corpus (ses entrées portent
  une fonction locale, qui ne se copie pas). L'essai « 2 colonnes » était le renommage hors plan de la garde des dessins
  (une lettre coupée par une découpe) : il n'est pas inscrit, il sort.
- **12 nés**, des cas nouveaux de l'étape : `test_note_profil` (le poteau en flexion déviée, refusé avant le dernier cran
  du repli de secours, avec et sans les taux : 4 documents) ; `test_soudures_note` (la note sans charge et la note v1,
  avec et sans les taux : 8 documents). Aucune faute dans aucun des quatre registres.
- 27 refus, les mêmes. `corpus_notes.json` : 2 839 → 2 848 documents.

## C. Les registres après l'outil (ce qui reste pour l'étape 4)

| textes_dessins | entrées |
|---|---:|
| garde-corps K1.5 | 860 |
| cornière K1.2 | 148 |
| garde-corps, hors plan | 90 |
| cas K1.5 | 88 |
| assemblages K1.4 | 14 |
| plancher, dalle, cas, SAF, hors plan | 8 + 7 + 3 + 2 |
| total | 1 220 |

| sans_taux_valeurs | entrées |
|---|---:|
| cornière K2.6 | 1 382 |
| assemblages, « en attente de Q2 » (le juge dit K2.5) | 1 186 |
| plancher K2.6 | 640 |
| assemblages K2.6 | 504 |
| garde-corps K2.6 | 504 |
| fondations de grue K2.6 | 283 |
| SAF K2.6 | 105 |
| cas K2.6 | 84 |
| assemblages K2.2 | 31 |
| cornière, « en attente de Q2 » (le juge dit K2.5) | 23 |
| total | 4 742 |

| point_decimal_notes | entrées |
|---|---:|
| garde-corps K4.7 | 3 870 |
| cas K4.7 | 594 |
| fondations de grue K4.3 | 545 |
| profil K4.7 | 400 |
| SAF K4.6 | 320 |
| sections, hors plan | 64 |
| profil, hors plan | 1 |
| total | 5 794 |

`--retirer` ne fait que retirer : chaque registre d'après est un sous-ensemble exact de celui d'avant (vérifié entrée par
entrée) ; les 1 209 entrées restantes « en attente de Q2 » gardent leur étiquette (le champ « correction » n'entre pas
dans l'identité ; le juge les nomme K2.5 : assemblages et cornière, P8).

## D. Les gardes au corpus complet, après l'outil

Les dix gardes de classe, au corpus complet (lu dans le cache : 2 848 documents, 27 refus) et, pour les deux gardes du
point et des saisies du moteur, en passe COMPLÈTE — jouées par la batterie ciblée de l'étape (base 54534a8, 196 suites,
toutes vertes, 17 867 contrôles, 3 625 s à deux processus), le 18/12/2026 de 22:01 à 23:02 :

| garde | contrôles | durée |
|---|---:|---:|
| test_coupures_notes | 46 OK | 24 s |
| test_textes_dessins | 13 OK | 47 s |
| test_sans_taux_valeurs | 57 OK | 51 s |
| test_point_decimal_notes | 80 OK | 10 s |
| test_point_decimal (complète) | 69 OK | 332 s |
| test_saisies_relues (complète) | 11 OK | 531 s |
| test_formats_lus | 43 OK | 12 s |
| test_grilles | 77 OK | 41 s |
| test_barre_extremes | 20 OK | 54 s |
| test_notation_fleche | 6 OK | 13 s |

Les quatre gardes des notes, rejouées seules après la batterie : les mêmes comptes (aucun document perdu, aucun refus
nouveau, chaque entrée se reproduit, aucun registre au-dessus du plus bas versé). Les registres du moteur n'ont pas bougé
depuis la fusion de l'étape (425a1c4).

## Ce que cette mesure ne dit pas

- Les registres du MOTEUR (`point_decimal`, `saisies_relues`, `formats_lus`…) ne sont pas mesurés ici : la fusion de
  l'étape 3 les a rétrécis (425a1c4) ; ils n'ont pas bougé depuis.
- Le corpus rejoue les suites du dépôt : un état que personne ne fait (une saisie hors du millimètre, un effort saisi
  à quatre décimales) n'y est pas.
