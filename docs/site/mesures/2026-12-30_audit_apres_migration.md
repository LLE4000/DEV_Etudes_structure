# Après la migration : où en est le code, module par module — mesure du 30/12/2026

Demande du propriétaire (29/12/2026) : « par module, nombre de lignes de code qu'on a, et si les codes sont optimales ».
Et celle du 26/12/2026 : après la migration, « on relancera un audit encore pour voir qu'est-ce qu'on peut optimiser ».
Cette mesure répond à la première et prépare la seconde : elle dit où il reste des copies, des restes inutiles et de gros
fichiers. L'ordre proposé pour les traiter est dans `SUITE_DU_CHANTIER.md` (« Après la migration »).

## Conditions

- Dépôt `LLE4000/DEV_Etudes_structure`, commit `9d1654c0`, en ligne le 30/12/2026 à 05:41 UTC (version du site
  `817ca235ae75fe71`). Mesuré le 30/12/2026 entre 05 h 40 et 06 h 07 UTC, sur la machine de la session.
- **Les lignes** : `outils/taille_du_code.py` — une ligne de code n'est ni vide, ni un commentaire, ni une docstring ; les
  tests sont comptés À PART.
- **Les copies** : le relevé de l'étape 5 (`MIGRATION_ETAPE_5.md`, § 2), rejoué tel quel. Deux lectures : EXACTE (six
  lignes de code consécutives écrites aussi ailleurs, aux espaces et aux commentaires près) et À UN NOM PRÈS (huit lignes
  de même forme une fois les noms, les nombres et les textes remplacés par un jeton : ce qu'une fonction commune à
  paramètres remplacerait). Une suite de lignes ne compte que si elle pèse : une pile de parenthèses fermantes n'est pas
  une copie. Un bloc présent N fois compte N − 1 fois sa longueur : c'est un PLAFOND, la fonction commune et ses appels
  reprennent des lignes. Le script du relevé (250 lignes) est resté hors du dépôt : sa définition est celle-ci.
- **Les restes** : `ruff`, règles F401 (import inutile), F841 (variable inutile) et F541 (texte formaté sans valeur).

## A. La taille, les tests à part

| | Lignes de code | Fichiers |
|---|---|---|
| Le site | 152 757 | 650 |
| Les outils (mesures, validations, études, maquettes, lanceur) | 16 996 | 101 |
| **Hors tests** | **169 753** | 751 |
| Les tests, à part | 151 424 | 381 |

Au départ de la migration (27/12/2026) : 201 640 lignes hors tests et 157 268 de tests. Hors tests, la migration retire
31 887 lignes (15,8 %).

De quoi sont faites les 152 757 lignes du site :

| Couche | Lignes | Part |
|---|---|---|
| Les moteurs de calcul, les dessins et les notes des modules | 78 863 | 51,6 % |
| L'écran, côté Python (`api_web/`) | 51 329 | 33,6 % |
| — dont les écrans et leur code commun | 32 557 | |
| — dont les bibliothèques | 7 644 | |
| — dont les dessins | 7 527 | |
| — dont les notes | 3 601 | |
| Le kit commun des notes PDF (`ndc_pdf/`) | 4 274 | 2,8 % |
| `site/` : JavaScript, CSS, construction | 18 291 | 12,0 % |

Par langage : Python 135 519, JavaScript 10 728, CSS 6 510.

## B. Module par module

« À gagner » est le plus grand des deux plafonds (copies exactes, copies à un nom près). Le verdict en découle, par une
règle : **à reprendre** à partir de 1 000 lignes à gagner, « à regarder » à partir de 100, « propre » en dessous.

| Module | Lignes | Copies exactes | Part | À un nom près | Part | À gagner (plafond) | Restes | Plus gros fichier | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Assemblages métalliques | 23 971 | 4 332 | 18,1 % | 4 648 | 19,4 % | 2 808 | 17 | 1 232 (`api_web/assemblages.py`) | **à reprendre** |
| Fondations de grues | 5 844 | 33 | 0,6 % | 288 | 4,9 % | 166 | 3 | 1 001 (`api_web/fondation_grue.py`) | à regarder |
| Code commun (écran, note PDF, construction) | 28 211 | 169 | 0,6 % | 272 | 1,0 % | 142 | 12 | 1 549 (`site/web/js/sections_editeur.js`) | à regarder |
| Rigidité du sol | 5 246 | 26 | 0,5 % | 175 | 3,3 % | 116 | 3 | 1 943 (`api_web/sol.py`) | à regarder |
| Dalles et prédalles | 4 105 | 167 | 4,1 % | 195 | 4,8 % | 98 | 1 | 1 117 (`api_web/dalle.py`) | propre |
| Choix de profilé | 11 588 | 135 | 1,2 % | 151 | 1,3 % | 85 | 4 | 1 107 (`api_web/profil.py`) | propre |
| Soudures | 13 968 | 151 | 1,1 % | 154 | 1,1 % | 84 | 11 | 2 146 (`api_web/soudures.py`) | propre |
| Poutres bois | 2 412 | 74 | 3,1 % | 122 | 5,1 % | 73 | 2 | 617 (`api_web/bois.py`) | propre |
| Cornières | 4 134 | 95 | 2,3 % | 92 | 2,2 % | 53 | 3 | 942 (`api_web/corniere.py`) | propre |
| Garde-corps | 6 443 | 96 | 1,5 % | 94 | 1,5 % | 53 | 5 | 1 362 (`acier/garde_corps/schemas.py`) | propre |
| Bibliothèques (béton, acier, autres) | 12 112 | 90 | 0,7 % | 104 | 0,9 % | 52 | 19 | 837 (`site/web/css/bibliotheque-autres.css`) | propre |
| Flambement | 1 505 | 34 | 2,3 % | 89 | 5,9 % | 50 | 0 | 624 (`api_web/flambement.py`) | propre |
| Charges sur plancher | 6 807 | 57 | 0,8 % | 77 | 1,1 % | 42 | 18 | 2 346 (`api_web/plancher.py`) | propre |
| Poutres béton armé | 2 723 | 49 | 1,8 % | 79 | 2,9 % | 41 | 3 | 1 216 (`api_web/poutre.py`) | propre |
| Catalogue des profilés | 2 276 | 7 | 0,3 % | 75 | 3,3 % | 39 | 0 | 921 (`api_web/catalogue.py`) | propre |
| Enrobage | 1 092 | 56 | 5,1 % | 62 | 5,7 % | 32 | 0 | 447 (`api_web/enrobage.py`) | propre |
| Taux d'armature | 2 267 | 41 | 1,8 % | 45 | 2,0 % | 31 | 3 | 721 (`api_web/taux.py`) | propre |
| Maturité du béton | 3 156 | 7 | 0,2 % | 35 | 1,1 % | 26 | 2 | 1 140 (`api_web/age.py`) | propre |
| Tableau des armatures | 907 | 7 | 0,8 % | 36 | 4,0 % | 18 | 2 | 417 (`api_web/armatures.py`) | propre |
| Prix des grues | 5 708 | 0 | 0,0 % | 22 | 0,4 % | 15 | 7 | 658 (`grues/prix/fichier_loueur.py`) | propre |
| Générateur SAF | 7 109 | 20 | 0,3 % | 20 | 0,3 % | 13 | 11 | 999 (`api_web/note_saf.py`) | propre |
| Données béton | 1 173 | 0 | 0,0 % | 0 | 0,0 % | 0 | 1 | 810 (`api_web/donnees_beton.py`) | propre |
| **Le site** | **152 757** | 5 646 | 3,7 % | 6 835 | 4,5 % | 4 036 | 127 | | |

18 groupes de code sur 22 sont « propres », 3 sont « à regarder », un seul est « à reprendre ». Des trois « à
regarder », la rigidité du sol n'a rien à rendre : ses 168 lignes de même forme sont les rangées de la table des sols de
`sol/base.py`, des données. Les fondations de grues (`classeur.py`, `formules.py`) et le code commun sont à lire avant
de conclure.

## C. Les copies : un seul module en porte

- **Exactes** : 5 646 lignes du site sont dans au moins une copie (3,7 %), en 531 blocs ; au plafond,
  3 263 lignes à gagner.
- **À un nom près** : 6 835 lignes (4,5 %), en 530 blocs ; au plafond, 4 036 lignes.
- **Les assemblages métalliques** en portent 4 332 exactes (18,1 % du module, plafond 2 560) et 4 648 à un nom
  près (plafond 2 808). **Tout le reste du site** : plafond 703 lignes en copies exactes, 1 228 à un nom
  près.

Avant l'étape 5 (29/12/2026, `MIGRATION_ETAPE_5.md` § 2), le même relevé donnait 8 557 lignes en copies exactes (5,3 % du
site, plafond 5 267) et 9 768 à un nom près (6,1 %, plafond 6 047).

Dans les assemblages, les copies vont de famille à famille (lignes de blocs entre deux dossiers, parmi les 300 paires de
fichiers les plus copiées) :

| Dossier | Dossier | Copies exactes | À un nom près |
|---|---|---|---|
| `poutre_poteau/plat_ame_poteau` | `poutre_poutre/plat_ame` | 577 | 612 |
| `poutre_poteau/platine_about_poteau` | `poutre_poutre/platine_about` | 449 | 533 |
| `poutre_poteau/doubles_cornieres_poteau` | `poutre_poutre/doubles_cornieres` | 414 | 403 |
| `poutre_poteau/doubles_cornieres_poteau` | `poutre_poteau/plat_ame_poteau` | 351 | 394 |
| `poutre_poutre/doubles_cornieres` | `poutre_poutre/plat_ame` | 294 | 293 |
| `poutre_poteau/plat_ame_poteau` | `poutre_poteau/platine_about_poteau` | 289 | 388 |
| `poutre_poutre/plat_ame` | `poutre_poutre/platine_about` | 259 | 338 |
| `poutre_poteau/doubles_cornieres_poteau` | `poutre_poteau/platine_about_poteau` | 228 | 277 |
| `poutre_poutre/doubles_cornieres` | `poutre_poutre/platine_about` | 165 | 166 |

Les trois couples jumeaux — la même famille sur ses deux appuis, poutre et poteau — partagent 1 440 lignes de blocs
exactes (1 548 à un nom près). Les autres couples disent que les trois familles se ressemblent aussi ENTRE elles :
réunir les deux appuis d'une famille ne prend qu'une partie du plafond.

Hors des assemblages, les dix paires de fichiers les plus copiées (lignes de blocs exactes) :

| Fichier | Fichier | Lignes |
|---|---|---|
| `api_web/dessin_dalle.py` | `api_web/dessin_predalle.py` | 62 |
| `api_web/dessin_biblio_enrobage.py` | `api_web/dessin_enrobage.py` | 56 |
| `acier/garde_corps/note.py` | `plancher/charges/note.py` | 44 |
| `acier/soudures/cordon.py` | lui-même | 43 |
| `api_web/bois.py` | `api_web/taux.py` | 41 |
| `api_web/dalle.py` | `api_web/poutre.py` | 32 |
| `api_web/dessin_flambement.py` | `api_web/dessin_profil.py` | 30 |
| `api_web/note_corniere.py` | `api_web/note_profil.py` | 24 |
| `acier/corniere/note_a3.py` | `acier/soudures/note.py` | 24 |
| `api_web/assemblages_poteau.py` | `api_web/assemblages_poutre.py` | 24 |

## D. Les restes

- **127 restes dans le code du site** : 65 imports inutiles, 44 variables inutiles, 18 textes formatés sans valeur
  (colonne « Restes » du tableau B). Dans les tests et les outils : 126 de plus.
- **48 unités que rien n'exécute** sont restées après le retrait de l'étape 7, chacune avec sa raison
  (`2026-12-30_relecture_du_calcul.md`, § A).
- Relevés pendant la migration, et toujours là : `ndc_pdf/build.py` et ses données de démonstration, qu'aucune page ne
  charge ; `numpy` importé sans usage par le canevas de dessin que onze fichiers d'écran chargent (`MIGRATION_ETAPE_7.md`,
  journal).

## E. Les outils : près de la moitié est une étude

| Dossier | Lignes | Part des outils |
|---|---|---|
| `docs/acier/corniere_excel` | 7 783 | 45,8 % |
| `tools` | 2 571 | 15,1 % |
| `outils` | 2 480 | 14,6 % |
| `site/web/outils` | 1 226 | 7,2 % |
| `site/maquettes` | 922 | 5,4 % |
| `grues/chassis/src` | 688 | 4,0 % |
| `docs/plancher/maquette` | 604 | 3,6 % |
| `lancer_tests.py` | 494 | 2,9 % |
| les autres dossiers | 228 | 1,3 % |

`docs/acier/corniere_excel/` est l'étude qui a fondé le module des cornières : 65 scripts (la reproduction du
classeur de départ, ses extensions, une synthèse, deux relectures). Ni le site ni un test ne les importe ou ne les lance :
le dossier n'est nommé que dans des commentaires, comme la source de la méthode (trois fichiers du moteur, une suite).
Sur tous les outils, 23 fichiers (1 990 lignes) ne sont nommés par aucun code, aucun test ni aucun script.

## F. Les gros fichiers

638 fichiers de code dans le site ; la moitié fait moins de 140 lignes. 13 dépassent 1 000 lignes, 62 dépassent 600.

| Fichier | Module | Lignes |
|---|---|---|
| `api_web/plancher.py` | Charges sur plancher | 2 346 |
| `api_web/soudures.py` | Soudures | 2 146 |
| `api_web/sol.py` | Rigidité du sol | 1 943 |
| `site/web/js/sections_editeur.js` | Code commun (écran, note PDF, construction) | 1 549 |
| `acier/garde_corps/schemas.py` | Garde-corps | 1 362 |
| `api_web/assemblages.py` | Assemblages métalliques | 1 232 |
| `api_web/poutre.py` | Poutres béton armé | 1 216 |
| `api_web/age.py` | Maturité du béton | 1 140 |
| `acier/garde_corps/note.py` | Garde-corps | 1 129 |
| `api_web/dalle.py` | Dalles et prédalles | 1 117 |
| `site/web/js/etabli.js` | Code commun (écran, note PDF, construction) | 1 109 |
| `api_web/profil.py` | Choix de profilé | 1 107 |
| `api_web/fondation_grue.py` | Fondations de grues | 1 001 |

Un gros fichier n'est pas un défaut ; un fichier qui porte plusieurs responsabilités en est un. Les trois premiers sont
trois écrans entiers, chacun dans UN fichier : l'état de la note, la saisie, le calcul d'affichage, les cadres « Données »
et « Résultat », la note PDF, les sélecteurs, les exemples. Ils se découpent par responsabilité, sans gain de lignes.
`api_web/soudures.py` garde trois sections nommées d'après l'écran d'avant (« les copies NOMMÉES de l'écran Streamlit »,
« les lectures de l'écran Streamlit », « les fragments de l'écran d'avant ») : à relire.

## G. Ce que cette mesure ne dit pas

- Le relevé voit des lignes qui se RÉPÈTENT. Deux codes qui font la même chose écrits autrement lui échappent, comme une
  copie de moins de six lignes.
- Un plafond n'est pas un gain : la fonction commune, ses paramètres et ses appels reprennent des lignes.
- Moins de lignes n'est pas un meilleur code. Réunir deux notes de deux modules qui partagent 44 lignes lie ces modules :
  le gain se pèse contre ce lien.
- Les copies ne sont pas relevées dans les tests, qui sont comptés à part.
- Le nombre d'outils « que rien ne nomme » est un relevé par le nom du fichier : un script lancé à la main y figure.

## H. Trouvé en passant

- **Un classeur d'origine dans le dépôt public** : `docs/acier/corniere_excel/source/` portait le classeur Excel de départ
  de l'étude des cornières, contre la règle du dépôt. Il a quitté la tête du dépôt le 30/12/2026 (`2e658cdb`) ;
  l'historique le garde, et le purger ou non est une décision du propriétaire. Le dépôt ne suit aucun autre classeur
  d'origine : son seul autre fichier Excel est une donnée de test produite par script.
