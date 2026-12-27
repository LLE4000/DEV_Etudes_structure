# Le témoin d'identité du site : sa pose, son rejeu, ce qu'il a trouvé — mesure du 27/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Étape 2 de la migration vers le seul
site (`docs/site/SUITE_DU_CHANTIER.md`, « La migration vers le seul site ») : poser, sur la version en ligne, la preuve que
les étapes suivantes ne changeront rien à ce que le site rend. L'outil et ses règles : `docs/TESTS.md`, « Le témoin
d'identité ».

## Conditions

- **Code de référence** : la version en ligne du 27/12/2026, commit `0cdfccef` (étape 1 de la migration). Le témoin est posé
  sur ce code ; la correction du moteur des barres décrite au § D redonne chaque réponse posée à l'identique.
- **Machine** : quatre cœurs, Python 3.12.3, pymupdf et reportlab aux versions gardées dans chaque témoin (`versions`).
  La date des notes est figée (`tests/outils_notes/date_figee.py`).
- **Graine** des marches : « identité 1 » (`tests/identite/parcours.GRAINE`).

## A. Ce qui est posé

Une réponse = une requête du routeur et sa réponse entière. « Pose » et « rejeu » : secondes de calcul d'un processus (la pose
à trois processus de front, le rejeu de même ; le rejeu des bibliothèques et du profilé, seuls ou à deux).

| témoin | parcours | réponses | dont cas | balayage | marches | notes PDF | fichier (ko) | pose (s) | rejeu (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| age | 88 | 2 552 | 39 | 1 391 | 1 122 | 0 | 106 | 77 | 38 |
| armatures | 68 | 2 533 | 22 | 1 509 | 1 002 | 0 | 89 | 32 | 23 |
| assemblages | 168 | 3 335 | 170 | 2 110 | 1 055 | 601 | 120 | 1244 | 875 |
| bibliotheques | 345 | 8 139 | 0 | 1 540 | 6 599 | 127 | 672 | 309 | 164 |
| bois | 117 | 3 113 | 129 | 1 932 | 1 052 | 450 | 114 | 216 | 153 |
| catalogue | 68 | 2 542 | 33 | 1 509 | 1 000 | 0 | 104 | 114 | 78 |
| corniere | 62 | 1 671 | 52 | 1 073 | 546 | 301 | 56 | 1056 | 777 |
| dalle | 94 | 3 056 | 96 | 1 907 | 1 053 | 435 | 129 | 305 | 176 |
| donnees_beton | 133 | 2 534 | 23 | 207 | 2 304 | 0 | 107 | 21 | 6 |
| enrobage | 127 | 2 527 | 24 | 321 | 2 182 | 0 | 101 | 25 | 6 |
| flambement | 70 | 2 534 | 24 | 1 510 | 1 000 | 0 | 97 | 257 | 212 |
| fondation_grue | 77 | 2 332 | 60 | 1 432 | 840 | 254 | 101 | 631 | 499 |
| gabarits | 59 | 1 303 | 0 | 106 | 1 197 | 0 | 51 | 5 | 2 |
| garde_corps | 64 | 2 332 | 30 | 1 459 | 843 | 287 | 97 | 652 | 528 |
| plancher | 70 | 2 960 | 20 | 1 889 | 1 051 | 429 | 134 | 404 | 291 |
| poutre | 80 | 3 115 | 77 | 1 986 | 1 052 | 431 | 115 | 123 | 87 |
| prix_grues | 66 | 2 982 | 43 | 1 889 | 1 050 | 431 | 158 | 99 | 52 |
| profil | 96 | 3 062 | 94 | 1 918 | 1 050 | 445 | 121 | 631 | 560 |
| saf | 53 | 1 754 | 144 | 1 062 | 548 | 295 | 65 | 692 | 643 |
| sol | 118 | 2 667 | 133 | 1 534 | 1 000 | 0 | 111 | 96 | 63 |
| soudures | 88 | 2 994 | 37 | 1 529 | 1 428 | 455 | 113 | 124 | 95 |
| taux | 72 | 2 531 | 20 | 1 511 | 1 000 | 0 | 100 | 108 | 47 |
| **total** | **2 183** | **62 568** | 1 270 | 31 324 | 29 974 | **4 941** | 2 861 | 7 222 | 5 377 |

Les 20 modules du registre, les bibliothèques (13 rubriques, et l'éditeur de section ouvert sur chacun de ses huit exemples)
et les gabarits (la page « Paramètres » des modules qui en ont un). Le rejeu complet coûte 90 minutes de calcul, soit une
demi-heure à trois processus ; le lanceur ne rejoue que les témoins des modules dont le code a changé.

Relevé avant d'écrire les parcours, sur les écrans de départ des 20 modules : 6 928 champs libres et 47 310 choix (options
de menus, segments, cases). Aucun champ ni aucun choix d'un écran de départ n'est laissé sans un pas qui le touche (contrôle
de chaque suite).

## B. Le site est-il déterministe ? (sans quoi une empreinte ne prouve rien)

| contrôle | étendue | écarts |
|---|---|---:|
| les cas de référence rejoués dans deux processus (graines de hachage différentes, ordre des modules et des cas inversé) | 352 cas, 1 270 réponses | 0 |
| les notes PDF de douze modules rendues dans deux processus : pixels (100 points par pouce), tracé, texte | 240 notes | 0 |
| le témoin entier rejoué dans d'autres processus (graine 2027, trois de front) | 62 583 réponses | **1** (§ D) |
| après la correction du § D : le témoin du profilé (graine 31), celui des bibliothèques reposé (graine 5) | 3 062 et 8 139 réponses | 0 |

(Les 62 583 réponses du troisième contrôle sont celles de la première pose ; le témoin des bibliothèques a été reposé ensuite —
l'éditeur de section y reçoit ses gestes comme la page les envoie, sa ligne de commande et ses aperçus — d'où 62 568 au § A.)

## C. Le témoin rougit-il ?

Six mutations, posées à sa seule porte, sont vues et classées (`tests/test_identite.py`) : un nombre écrit par le moteur
(« ce qui se lit change »), une classe CSS de plus et une clé de plus dans l'état (« ne change pas »), un mot de plus dans
une note PDF (« le texte change »), un trait de plus (« seul le rendu change »), une réponse qui n'est pas la même la seconde
fois (« instable »). Un essai à la main du mode `--contre` : un mot changé dans l'écran de l'enrobage (« Classe structurale »
→ « Classe de structure ») — 2 496 réponses sur 2 527 changent, classées « ce qui se lit change », et l'écart est montré au
caractère près, l'arbre de référence redonnant l'empreinte posée. Le même mot changé dans un libellé que seul un refus hors
de portée de l'écran écrit (la valeur d'un MENU hors de sa liste) : aucun écart — le témoin voit ce que l'écran peut demander.

## D. Ce que le témoin a trouvé en se posant : une réponse qui dépendait de l'historique

Le rejeu du § B a rendu 62 582 réponses identiques sur 62 583. La dernière — Choix de profilé, « poutre continue de
2 × 5 m, neige en plus », une charge ponctuelle ajoutée au cas d'exploitation — nommait une autre combinaison déterminante
pour le déversement : « 1,35·G + 1,05·Q + 1,5·S » au lieu de « 1,35·G + 1,5·Q + 0,75·S », au même taux (0,5990489632388002
dans les deux cas : G et Q de 5 kN/m, neige de 3 kN/m, et 1,5·5 + 0,75·3 = 1,05·5 + 1,5·3 — deux combinaisons À ÉGALITÉ).

- **Seule, la requête est stable** : six graines de hachage, la même empreinte. Précédée des 1 003 requêtes qui la précèdent
  dans le témoin, elle change.
- **La cause** : `acier/barre/mcr.py` garde le M_cr d'un chargement sous sa signature ramenée à max|M_y| = 1 et ARRONDIE à
  dix décimales, d'un calcul à l'autre. Une barre vérifiée 33 requêtes plus tôt (la même, la charge ponctuelle posée dans la
  neige) avait huit chargements de même signature : ses M_cr, à 10⁻¹² près de ceux de la barre demandée (de 10⁻¹⁵ à
  5·10⁻¹² relevés), lui étaient rendus. Assez pour départager autrement deux combinaisons à égalité.
- **La preuve** : la mémoire vidée avant chaque requête, les 1 056 premières réponses du témoin du profilé retrouvent toutes
  leur empreinte, dans le même temps (168 s contre 171 s).
- **La correction** : la mémoire ne vit que le temps d'UNE barre (`mcr.oublier`, appelé par `moteur.verifier` en entrant).
  Le résultat d'une barre ne dépend plus que d'elle. Au niveau du moteur, deux barres écrites à la main reproduisent le
  défaut ; le contrôle et sa mutation sont dans `tests/test_barre_moteur.py` (§ 12).
- **Ce que la correction change** : rien d'autre. Le témoin du profilé, posé AVANT elle, se rejoue APRÈS elle à l'identique
  (3 062 réponses, 445 notes) ; sa durée ne bouge pas (560 s à deux processus contre 572 s à trois).
- **Ce que voyait l'utilisateur** : sur une barre dont deux combinaisons sont à égalité, le nom de la combinaison écrite à côté
  du déversement pouvait changer selon ce qu'il avait calculé avant dans la même séance. Aucun nombre, aucun verdict n'en
  dépendait au-delà de 10⁻¹².

Relevé à cette occasion : c'est la seule mémoire du code du site dont la clé est arrondie et qui passe d'un calcul à
l'autre (les autres ont une clé exacte, ou ne vivent que le temps d'un appel).

**Reste, noté au plan** : entre deux combinaisons à égalité de taux, celle qui est nommée tient au dernier chiffre d'un
calcul. Elle est maintenant la même pour une même barre ; une règle écrite (à égalité, la première dans l'ordre des
combinaisons) serait plus sûre qu'un dernier chiffre.

## E. Le contrôle final de l'étape (commit `4fac9163`)

| contrôle | résultat |
|---|---|
| la batterie par le lanceur, toutes les suites hors les dix gardes du corpus | **303 suites vertes sur 303**, 22 858 contrôles, 0 échec ; 239 jouées en 8 840 s à deux processus (le paquet du moteur a changé), 64 inchangées |
| dont les 23 suites du témoin, chacune dans son processus | 101 contrôles : chacune des 62 568 réponses rejouée a l'empreinte posée |
| les dix gardes du corpus des notes (corpus refait : le moteur des barres a changé) | 642 contrôles, 0 échec |
| le parcours du navigateur du Choix de profilé, aux trois formats (`outils/parcours_parallele.py --module profil`) | 6 morceaux verts sur 6, 723 contrôles |

Le navigateur n'est rejoué que sur le Choix de profilé : les témoins des autres modules qui passent par le moteur des barres
(Générateur SAF, garde-corps, flambement, catalogue), posés AVANT la correction, se rejouent APRÈS elle à l'identique — ce que
leurs pages reçoivent n'a pas changé d'un caractère.

