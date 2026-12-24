# Où finissent les lignes de l'écran, avant et après — mesure des 23 et 24/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 5, E1 : une valeur
ne se sépare plus de son « = », un nombre de son unité, une désignation de son numéro, à l'écran, aux trois formats.
La règle et la mécanique : `docs/site/MODULES_SITE.md`, § 4 octies.

## 1. Ce qui a été lu, et comment

Le bloc « lignes » du harnais (`site/web/verifier_lignes.js`) ouvre chaque écran comme un utilisateur — la note neuve et des cas de
référence, chaque onglet, chaque rubrique, chaque fenêtre de calcul, chaque repli, chaque aide —, à cinq tailles, et lit chaque ligne
telle qu'elle est peinte (`Range.getClientRects`), jamais ce que l'observateur dit avoir fait. La règle est celle des notes
(`ndc_pdf/coupures.py`, par sa copie nommée `js/coupures.js`).

- **AVANT** : le commit `db5bd3f` (fin de l'étape 4 et tête de l'étape 5), relevé le 23/12/2026 sur sa construction complète :
  375 états, 4 172 écrans, 308 221 lignes lues ; la poutre bois et les assemblages, relevés à part, en plus.
- **APRÈS** : cette branche, du 23/12 au soir au 24/12 au matin (la dernière colonne dit quand). Le moteur y tourne en Python natif au
  lieu de Pyodide : la page garde son code, les réponses sont les mêmes ; vérifié sur le flambement, les mêmes fautes des deux façons.
- **La passe complète** de l'« après », sur le code réuni des six parts de l'étape, revient au contrôle final du lot
  (`outils/parcours_parallele.py <adresse> <captures> lignes`).

## 2. Avant → après, écran par écran

Le nombre de lignes qui finissent mal. 320 px est mesuré, il ne bloque pas.

| écran | PC 1 440 | tablette 820 | tablette 1 024 | téléphone 390 | 320 px | après |
|---|---:|---:|---:|---:|---:|---|
| Béton jeune âge | 62 | 87 | 227 | 130 | 240 | 0 (b) ; au téléphone, 0 (d) ² |
| Tableau d'armatures | 8 | 3 | 15 | 11 | 29 | 0 au téléphone (d) |
| Poutre bois ¹ | 238 | 850 | 1 590 | 999 | 1 594 | 0 (b), 0 à 1 024 (d) |
| Catalogue des profilés | 10 | 24 | 32 | 17 | 40 | 0 au téléphone (d) |
| Cornière | 57 | 182 | 286 | 201 | 330 | 0 (b), 0 (c) |
| Dalle | 8 | 162 | 271 | 167 | 224 | 0 (a), 0 (c) |
| Données béton | 4 | 6 | 12 | 5 | 6 | 0 (a) |
| Enrobage | 7 | 12 | 14 | 14 | 30 | 0 (a) |
| Flambement | 13 | 50 | 88 | 56 | 103 | 0 (a), 0 (c) |
| Fondations de grues | 205 | 420 | 451 | 463 | 536 | 0 (b), 0 au téléphone (d) |
| Garde-corps | 34 | 136 | 234 | 135 | 255 | 0 (a), 0 (c) |
| Charges de plancher | 33 | 115 | 234 | 141 | 143 | 0 (a) |
| Poutre béton | 8 | 93 | 153 | 77 | 194 | 0 (a), 0 à 1 024 (d) |
| Prix des grues | 0 | 0 | 2 | 3 | 7 | 0 au téléphone (d) |
| Choix de profilé | 210 | 485 | 883 | 666 | 889 | 0 (b), 0 à 1 024 (d) |
| Générateur SAF | 6 | 37 | 57 | 40 | 91 | 0 (b), 0 (c), 0 au téléphone (d) |
| Rigidité du sol | 31 | 65 | 46 | 47 | 69 | 0 (b), 0 (c) |
| Soudures | 22 | 7 | 30 | 18 | 31 | 0 (b), 0 (c) |
| Taux d'armature | 5 | 9 | 38 | 29 | 76 | 0 (a), 0 à 1 024 (d) |
| Assemblages ¹ | 355 | 869 | 1 270 | — | — | 0 à 1 024 (d) ² |
| **total** | **1 316** | **3 612** | **5 933** | **3 219** | **4 887** | |

« 0 » : aux quatre formats qui bloquent (PC, deux tablettes, téléphone), sauf mention.
(a) le 23/12, de 22 h 04 à 22 h 38, cette branche ; (b) le 23/12, de 23 h 09 à 23 h 46, cette branche ; (c) le 24/12, de 3 h 46 à 3 h 55, cette
branche réunie à celle des boîtes (la largeur des colonnes) ; (d) le 24/12 après 4 h 44, avec l'observateur définitif — ce qui est lu à
1 024 px, et l'âge du béton, sur la même réunion.
¹ lus avec plus de cas de référence (0,93 au lieu de 0,7 de ce qu'ils montrent) ; au téléphone, la passe des assemblages a été arrêtée.
² sur cette branche seule, des tableaux gardent des colonnes plus étroites que leur contenu : à 1 024 px un mot reste coupé (« comprimé » ⏎
« e », la fenêtre « Platine » d'un pied de poteau) ; au téléphone, dix dates de l'âge du béton dépassent la leur ; à 320 px, 407 valeurs (poutre
bois 222, profilé 115, fondations 51, âge 19). Les colonnes de la branche des boîtes leur rendent leur place : 0 sur la réunion, à 320 px
aussi pour la poutre bois, la cornière, la poutre, la SAF, le garde-corps et le flambement (taux d'armature : 2).

Lus après seulement : l'accueil, les projets, l'équipe, les paramètres et la bibliothèque acier, 0 (c) ; les bibliothèques béton et
« autres » au téléphone, quelques choix par rubrique, et la bibliothèque béton ouverte depuis une note de poutre à 390 et 820 px, 0 (d).

**Le défaut trouvé en route.** À la réunion avec les boîtes, 16 lignes finissaient encore mal, presque toutes à 1 024 px (profilé 7, poutre
bois 5, poutre béton 2, taux 2) : dans un tableau dont la première colonne se replie, une case corrigée élargit sa colonne et en rétrécit
une autre, déjà lue. L'observateur relit désormais ces boîtes dans la même image ; l'épreuve porte un tableau à 63 largeurs (52 fautes
sans cette relecture, 0 avec).

**Ce que la règle ne voit pas encore**, à l'écran comme dans les notes : une désignation ouverte par une parenthèse (« (EN » ⏎
« 10025-2:2004 », « (§ » ⏎ « 6.2.5) »), vue à l'œil sur la fenêtre du flambement à la tablette ; et un « = » devant une formule écrite en
symboles (« σ<sub>adm</sub> = » ⏎ « f<sub>y</sub>/1,5 »), que la règle permet : elle tient un « = » à une valeur.

## 3. Ce que c'était

Sur 7 909 lignes (PC, deux tablettes, téléphone ; sans la poutre bois et les assemblages) :

| ce qui finissait mal | lignes |
|---|---:|
| « = » ou une relation, puis sa valeur (« M<sub>Ed</sub> = » ⏎ « 40,85 kN·m ») | 6 885 |
| un nombre, puis son unité ou ce qu'il compte (« 120 » ⏎ « mm² », « 5 » ⏎ « montants ») | 377 |
| « = », « · », un signe ou une ponctuation en tête de ligne | 348 |
| une désignation, puis son numéro (« § » ⏎ « 4.3.3.5.3 », « tableau » ⏎ « 1 ») | 139 |
| un mot ou un nombre coupé en deux (« 5, » ⏎ « 5 cm », « RÉSULT » ⏎ « AT ») | 133 |
| après une parenthèse ou un guillemet ouvrant | 27 |

## 4. Le texte n'a pas changé

- **Les réponses du moteur** : 350 états de référence rendus par les deux versions, 10 732 textes comparés sans leurs blancs. 291 réponses
  sont identiques ; 59 diffèrent, toutes par les trois avertissements devenus des listes (« À regarder » d'une fondation de grue, « Non
  couvert » du bois et du béton jeune) : les mêmes mots, sans leurs « ; », ce qui se répétait dit une fois.
- **L'écran** : l'épreuve de l'observateur compare, boîte par boîte (341), le texte et les éléments à ceux que le site a écrits ; un
  texte qui tient sur une ligne garde ses caractères à l'octet près.
- **La copie** : au téléphone, une fenêtre de calcul sélectionnée puis copiée (flambement, poutre bois, fondation de grue : 2 005, 2 819 et
  1 646 signes) donne dans le presse-papiers le texte du site sans l'observateur, à l'octet près.

## 5. Le temps

Ce que l'observateur coûte au téléphone, processeur ralenti 4 fois : le temps de processeur du fil principal pris par ses appels, mises en
page comprises (la trace du navigateur ; la machine était chargée, les maximums en portent la marque). La limite : 25 ms pour un
rafraîchissement ordinaire.

| geste | flambement : médiane (maximum) | poutre bois : médiane (maximum) |
|---|---:|---:|
| une valeur changée | 5,7 ms (15,1) | 22,3 ms (44,1) |
| le résultat ouvert | 1,1 ms (6,3) | 0,3 ms (1,5) |
| une fenêtre de calcul rouverte | 0,0 ms (7,8) | 0,0 ms (0,1) |

Une fenêtre déjà lue à la même largeur ne se relit pas. La bibliothèque des profilés (2 072 éléments, processeur non ralenti) : 17 ms, puis
9 ms depuis qu'un cadre où rien ne peut mal se couper n'est pas ouvert et que les rangées d'un tableau sont passées tout droit.

## 6. Le contrôle rougit

L'épreuve « lignes:observateur » (341 boîtes, un tableau à 63 largeurs, onze contrôles) est verte sur l'observateur, et rouge sur chaque
version cassée exprès, servie à la page à sa place :

| ce qu'on casse | ce que l'épreuve voit |
|---|---|
| l'observateur retiré | 622 lignes finissent mal ; 6 contrôles rouges |
| le repli de secours retiré (un groupe plus large que sa boîte) | 47 lignes ; 3 rouges |
| les colonnes rétrécies jamais relues | 52 lignes ; 2 rouges |
| un axe ou une unité sans chiffre ignorés (« y-y », « kN/m ») | 2 lignes ; 2 rouges |
| l'arrivée des polices ignorée | 53 lignes restent mal finies ; 1 rouge |
| une fenêtre rouverte à une autre largeur attend | 1 rouge |
| le texte d'origine jamais rendu | 4 rouges |
| la copie garde les caractères écrits | 1 rouge |
| une sélection en cours est réécrite | 1 rouge |
| ses propres écritures le relancent | 3 passes au repos au lieu de 0 (épreuve réduite à une phrase, quatre largeurs) |

La copie de la règle désaccordée du Python : 15 mutations dans `tests/test_coupures_js.py`. Le bloc « lignes » lui-même, joué sur le site
d'avant, est rouge sur chacun des vingt modules (§ 2).
