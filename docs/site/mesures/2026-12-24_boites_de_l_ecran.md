# Lot DH, étape 5, E1b — ce qui sortait de sa boîte ou de la fenêtre (mesures des 23 et 24/12/2026)

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). La règle : `docs/site/CHARTE_ERGONOMIE.md`,
§ 4. Le contrôle : `docs/TESTS.md`, « Rien ne sort de sa boîte ».

## Conditions

- **Avant** : la fin de l'étape 4 (db5bd3f), relevée le 23/12 sur 28 écrans, aux six largeurs. Chaque module : sa note NEUVE seule,
  chaque rubrique, chaque vue, chaque fenêtre de calcul. C'était la première version de l'outil : elle ne savait pas ouvrir les
  soudures (0 y veut dire « pas lu »), et ne comptait encore ni un texte qui fait défiler tout son panneau, ni un nom d'un seul mot.
- **Après** : le bloc « boites » du harnais (`site/web/verifier_boites.js`), plus sévère — les mêmes écrans, et en plus des cas de
  `tests/reference_refonte` et un nom d'un seul mot dans chaque champ de nom.
- Le moteur Python tournait hors du navigateur (le même code, trois fois plus vite) ; la page, ses feuilles et ses scripts sont ceux du
  site. Largeurs : 1 440, 1 280, 1 180, 1 024, 820 et 390 px.
- Une faute est comptée une fois par écran et par largeur : le même texte, au même endroit, dans dix états, compte pour un.

## Avant : 1 549 fautes

| Écran | 1 440 | 1 280 | 1 180 | 1 024 | 820 | 390 |
|---|---:|---:|---:|---:|---:|---:|
| poutre | 4 | 3 | 0 | 2 | 0 | 7 |
| dalle | 3 | 3 | 2 | 6 | 2 | 11 |
| plancher | 22 | 24 | 19 | 21 | 19 | 38 |
| fondations de grue | 21 | 11 | 29 | 62 | 27 | 50 |
| taux d'armature | 7 | 7 | 5 | 7 | 9 | 8 |
| enrobage | 3 | 4 | 3 | 3 | 3 | 10 |
| maturité du béton | 4 | 4 | 4 | 10 | 4 | 9 |
| armatures | 4 | 9 | 5 | 17 | 3 | 18 |
| données du béton | 1 | 1 | 1 | 1 | 1 | 3 |
| choix de profilé | 4 | 4 | 11 | 28 | 7 | 21 |
| catalogue | 12 | 15 | 14 | 14 | 11 | 10 |
| cornières | 29 | 29 | 34 | 38 | 36 | 15 |
| flambement | 5 | 5 | 5 | 8 | 5 | 9 |
| assemblages | 6 | 6 | 6 | 10 | 6 | 52 |
| soudures | pas lu | pas lu | pas lu | pas lu | pas lu | pas lu |
| garde-corps | 8 | 9 | 8 | 20 | 8 | 19 |
| bois | 3 | 3 | 3 | 18 | 3 | 16 |
| rigidité du sol | 6 | 8 | 4 | 5 | 6 | 5 |
| générateur SAF | 10 | 10 | 11 | 13 | 12 | 14 |
| prix des grues | 7 | 7 | 7 | 7 | 7 | 7 |
| bibliothèque Béton armé | 14 | 14 | 14 | 8 | 8 | 21 |
| bibliothèque Acier | 14 | 15 | 14 | 14 | 14 | 59 |
| bibliothèque Autres | 5 | 6 | 7 | 7 | 5 | 7 |
| accueil | 0 | 14 | 1 | 1 | 2 | 2 |
| projets | 0 | 1 | 1 | 1 | 1 | 0 |
| un projet | 0 | 1 | 1 | 1 | 1 | 1 |
| équipe | 0 | 0 | 0 | 0 | 1 | 0 |
| paramètres | 0 | 0 | 0 | 0 | 0 | 0 |
| **ensemble** | **192** | **213** | **209** | **322** | **201** | **412** |

| Sorte | 1 440 | 1 280 | 1 180 | 1 024 | 820 | 390 | ensemble |
|---|---:|---:|---:|---:|---:|---:|---:|
| colonne de tableau hors de la fenêtre | 6 | 10 | 22 | 72 | 20 | 15 | 145 |
| étiquette du site tronquée | 57 | 60 | 51 | 45 | 46 | 23 | 282 |
| valeur d'un champ plus large que sa place | 15 | 23 | 15 | 15 | 17 | 13 | 98 |
| texte hors de sa boîte | 1 | 7 | 3 | 7 | 2 | 25 | 45 |
| texte écrit sur un autre | 0 | 6 | 0 | 0 | 0 | 32 | 38 |
| texte au bord de l'écran ou de sa carte | 66 | 56 | 56 | 73 | 56 | 241 | 548 |
| unité ou symbole en capitales | 41 | 41 | 41 | 41 | 41 | 38 | 243 |
| défilement de côté que rien ne montre | 6 | 10 | 21 | 69 | 19 | 25 | 150 |

La mesure de l'étape 4 (chaque fenêtre de calcul, cinq largeurs, 530 tableaux) en trouvait 113 avec au moins une colonne hors de la
fenêtre, dans 13 modules, la colonne TAUX 85 fois : 70 à 1 024 px, 20 à 1 180, 18 à 820, 5 à 1 280. La première ligne ci-dessus dit la
même chose, colonne par colonne, sur tous les tableaux de l'écran.

**Le bloc livré, joué sur ce même site d'avant** (cornières seules, 1 024 et 390 px) : 66 et 43 fautes, les sept comptes au rouge —
colonnes 10 et 0, étiquettes 27 et 7, champs 6 et 6, boîtes 1 et 3, bords 0 et 9, capitales 12 et 18, muets 10 et 0. Après : 0 et 0.

## Après : 0 sur chaque écran, ou corrigé depuis son dernier relevé

Chaque écran a été relu pendant la correction, jusqu'à 0. Le dernier relevé de chacun, et sur quel état du code :

| Écrans | Relevé | Largeurs | Fautes |
|---|---|---|---|
| poutre ; prix des grues ; bibliothèque Béton armé ; accueil, projets, équipe, paramètres | 24/12, f194d61 | 1 280 et 390 | 0 |
| choix de profilé ; cornières ; fondations de grue | 24/12, bfab0d1, b54ae49 et b1768f5 | 1 024 et 390 | 0 |
| maturité du béton ; armatures ; bibliothèques Acier et Autres | 24/12, ce44774 ; les trois premiers relus à 390 sur bfab0d1 | les six | 0 |
| rigidité du sol | 23/12, c7df665 ; relu à 390 le 24/12 sur bfab0d1 | les six | 0 |
| dalle | 24/12, ce44774 | les six | 1, à 1 280 : un nom d'un seul mot coupé net dans son champ. Corrigé (bf88d4b) comme à la poutre, relue à 0 |
| soudures ; SAF ; flambement ; plancher ; taux d'armature ; enrobage ; données du béton | 23/12, b303baa | les six | 0 |
| garde-corps ; bois ; catalogue | 23/12, c7df665 | les six | 0 |
| assemblages | 23/12, df8ad8b | les six | 1, à 390 : un bouton de la visserie. Corrigé (c7df665) |

(Les deux premières lignes ont été lues aux six largeurs plus tôt : ce qui y restait — 2 à la poutre, 4 à la base des prix, à 1 280 px — est corrigé.
Aux armatures, à 1 024 px, 12 écrans sur 14 ont été lus.) Reste à relire, sur le code réuni de l'étape 5, où la police livrée change les
largeurs : tout le bloc, une fois.

À 320 px (mesuré, non bloquant ; treize modules et les bibliothèques) : 0 à 7 fautes chacun ; 22 sur les pages communes.

## Ce qui a été corrigé, à la source commune d'abord

1. **Les tableaux de calcul** (`.vtab`, `site/maquettes/charte.css`) : aucune colonne n'a plus de largeur figée ; la colonne de texte se
   replie, un nombre garde son unité (`commun.case_valeur` dit lequel est un nombre). Quand les textes sont au plus étroit et que le
   tableau déborde encore, ses valeurs se replient devant leur « = » (`js/commun.js`, `serrer`). Au téléphone, une colonne
   d'information passe sous sa ligne (`commun.colonne_texte`) ; elle y était cachée.
2. **Ce qui défile encore le montre** (`js/commun.js`, `veillerBoites` ; `css/site.css`, « data-bords ») : première et dernière colonnes en
   place, bord ombré ; une bande estompée du côté de la suite, son choix allumé entier. Les tableaux des cordons et des points (soudures)
   défilent dans leur cadre : ils poussaient tout le panneau de côté.
3. **Les étiquettes** : plus aucun « … » sur un mot du site (résumé d'une rubrique, comparaison d'un résultat, nom d'un menu, en-tête) ;
   le Python n'écourte plus rien (`commun.choix`, `commun.texte_long`). « Sans projet » se lisait « Sans … » sous 1 400 px, sur chaque
   module. Un nom d'un seul mot se coupe au bout de sa ligne au lieu de sortir de sa boîte (`commun.nom_tape`).
4. **Les champs** : leur place suit leur valeur (`commun._place`, `--n`) ; la colonne des champs s'élargit (`.row`, `--ch`), les segments
   passent sur leur propre ligne quand ils n'y tiennent pas ; un choix long s'écrit entier par-dessus son menu.
5. **Les capitales** : une unité, un symbole garde sa casse dans tout titre en capitales (`js/commun.js`, `horsDesMots`) ; les titres de vue
   ne sont plus mis en capitales par le Python (« K SELON LA LARGEUR DE FONDATION », pour k).
6. **Les marges, les pastilles** : Prix des grues, « Tableau par k » (SAF), le volet « Pourquoi ? » au téléphone, le menu « Affichage » de
   l'acier (8 px hors de l'écran), les sélecteurs (« sans platine » sur les entraxes), les menus à la hauteur de leur texte.

Trouvés en chemin, corrigés aussi : les titres de la fenêtre « efforts » des cornières étaient décalés d'une colonne ; la bulle d'aide
écrivait « f_ck » au lieu de composer son indice ; au téléphone, « VÉRIFICATION » était plus large que sa colonne (maturité du béton) ; dans
les bibliothèques, l'indice d'un symbole se détachait de sa lettre dans le libellé d'un réglage.

## Rien n'a disparu, aucun calcul n'a changé

- **Le contenu et les gestes** : les photos de référence (`tests/test_reference_refonte.py` : 348 cas, 20 modules — les messages, le
  résultat, chaque fenêtre de calcul, chaque champ, chaque action, les nombres de chaque vue, l'état de la note). 17 modules, 307 cas :
  identiques à l'avant, sans un regel. Deux refaites, un seul écart chacune : l'enrobage (9 cas : « XD3/XS3 » a une place de coupure),
  les cornières (18 cas : les titres de la fenêtre « efforts », remis au-dessus de leur colonne). Le générateur SAF : 3 cas
  joués sur 14, identiques ; les autres se jouent à la réunion de l'étape.
- **Les calculs, les notes PDF** : aucun fichier qui calcule ni aucun fichier qui écrit une note n'a changé ; de `api_web/commun.py`, les
  notes n'emploient que des fonctions restées telles quelles.
- **Le thème sombre** (onze écrans, 1 024 et 390 px) et **l'écran imprimé** (« Imprimer », trois écrans, l'avant à côté de l'après, A4) :
  regardés ; mêmes pages, et une comparaison du résultat s'y lit entière. (L'écran imprimé d'un module tient en huit pages au lieu
  d'une, dont trois blanches : c'était déjà le cas avant, `css/site.css`, « impression » ; à reprendre.)

## Le temps

Pas mesuré : la machine était partagée entre une dizaine de travaux. L'observateur (`veillerBoites`) ne relit que ce qui vient d'être
écrit dans la page, et un tableau n'est mesuré qu'à l'ouverture de sa fenêtre ou quand la largeur de son cadre change.

## Chaque compte rougit quand on remet le défaut (copie détachée)

| Le défaut remis | Où | Le compte qui rougit |
|---|---|---|
| le tableau de calcul ne se replie plus (la règle d'avant) | cornières, 1 024 | colonnes, 3 |
| la grille des fondations garde 210 px au nom | prix des grues, 390 | colonnes, 1 |
| la table des fiches garde ses quatre colonnes | plancher, 390 | colonnes, 1 |
| la dernière colonne d'un tableau qui défile n'est plus gardée à l'écran | bibliothèque Béton armé, 390 | colonnes, 2 |
| une colonne gardée à l'écran laisse voir au travers (fond transparent) | bibliothèque Béton armé, 390 | colonnes, 4 |
| une comparaison du résultat finit par « … » | cornières, 390 | étiquettes, 13 |
| les points d'un nom avalent « vous » | équipe, 390 | étiquettes, 1 |
| la vue choisie reste hors de sa bande | garde-corps, 390 | étiquettes, 5 |
| la carte d'une note de l'accueil a une hauteur figée | accueil, 1 440 | étiquettes, 4 |
| « Sans projet » cède sa place au nom de la note | cornières, 1 280 | étiquettes, 1 |
| un nom d'un seul mot ne se coupe plus | poutre, 390 | étiquettes, 1 |
| un menu au long libellé redevient un menu ordinaire | fondations de grue, 390 | champs, 1 |
| un champ ne tient plus la place de sa valeur (« 2,5 ») | poutre, 1 280 | champs, 1 |
| le menu « Affichage » poussé hors de l'écran | bibliothèque Acier, 390 | boîtes, 2 |
| une pastille qui ne se replie pas fait défiler le volet | soudures, 1 024 | boîtes, 1 |
| des segments plus étroits que leur mot | prix des grues, 1 280 | boîtes, 14 |
| le résultat sans marge | prix des grues, 390 | bords, 3 |
| l'observateur (`veillerBoites`) retiré | catalogue, 390 | capitales, 7 |
| un cadre qui défile ne le montre plus | garde-corps, 1 024 | muets, 1 |

Ce que les mutations ont trouvé : le bloc ne lisait, d'un tableau qui défile, que le TITRE de sa dernière colonne ; posé en haut du
tableau, le titre restait quand les cases partaient. Il lit maintenant les deux.
