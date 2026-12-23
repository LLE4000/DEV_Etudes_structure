# Lot DH, étape 5, E1b — ce qui sortait de sa boîte ou de la fenêtre (mesure du 23/12/2026)

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). La règle : `docs/site/CHARTE_ERGONOMIE.md`,
§ 4. Le contrôle : `docs/TESTS.md`, « Rien ne sort de sa boîte ».

## Conditions

- **Le bloc « boites » du harnais** (`site/web/verifier_boites.js`), le même pour les trois sites comparés : AVANT (fin de l'étape 4,
  db5bd3f), EN LIGNE (6858264), APRÈS (cette part). Il ne lit rien de ce que le site dit avoir fait.
- **Écrans** : @ECRANS@
- **Largeurs** : 1 440, 1 280, 1 180, 1 024, 820, 390 px ; 320 px mesuré, non bloquant.

## Avant → après, par écran et par largeur

Une faute est comptée une fois par écran et par largeur (le même texte, au même endroit, dans dix états, compte pour un).

@TABLE@

## Ce que l'ancienne mesure comptait

La mesure du Traitement de l'étape 4 (reliquat 66 (e) : 530 tableaux de calcul, 113 avec au moins une colonne hors de la fenêtre,
85 fois le TAUX) ne comptait que les fenêtres de calcul. @COLONNES@

## Ce qui a été corrigé, à la source commune d'abord

1. **Les tableaux de calcul** (`.vtab`, `site/maquettes/charte.css`) : aucune colonne n'a plus de largeur figée ; la colonne de texte se
   replie, un nombre garde son unité (`commun.case_valeur` dit lequel est un nombre) ; dans une fenêtre étroite (conteneur « calcul »)
   une valeur trop large se replie devant son « = ». Au téléphone, une colonne d'information passe sous sa ligne (`commun.colonne_texte`).
2. **Ce qui défile encore le montre** (`js/commun.js`, `veillerBoites` ; `css/site.css`, « data-bords ») : première et dernière colonnes en
   place, bord ombré ; une bande estompée du côté de la suite, son choix allumé entier. Les tableaux des cordons et des points (soudures)
   défilent dans leur cadre : ils poussaient tout le panneau de côté.
3. **Les étiquettes** : plus aucun « … » sur un mot du site (résumé d'une rubrique, comparaison d'un résultat, nom d'un menu, en-tête) ;
   le Python n'écourte plus rien (`commun.choix`, `commun.texte_long`). « Sans projet » se lisait « Sans … » sous 1 400 px, sur chaque
   module.
4. **Les champs** : leur place suit leur valeur (`commun._place`, `--n`) ; la colonne des champs s'élargit (`.row`, `--ch`), les segments
   passent sur leur propre ligne quand ils n'y tiennent pas ; un choix long s'écrit entier par-dessus son menu.
5. **Les capitales** : une unité, un symbole garde sa casse dans tout titre en capitales (`js/commun.js`, `horsDesMots`) ; les titres de vue
   ne sont plus mis en capitales par le Python (« K SELON LA LARGEUR DE FONDATION », pour k).
6. **Les marges, les pastilles** : Prix des grues, « Tableau par k » (SAF), le volet « Pourquoi ? » au téléphone, le menu « Affichage » de
   l'acier (8 px hors de l'écran), les sélecteurs (« sans platine » sur les entraxes), les menus à la hauteur de leur texte.

## Rien n'a disparu, rien n'a bougé ailleurs

@PREUVES@

## Le temps

@TEMPS@

## Chaque compte rougit quand on remet le défaut (copie détachée)

@MUTATIONS@
