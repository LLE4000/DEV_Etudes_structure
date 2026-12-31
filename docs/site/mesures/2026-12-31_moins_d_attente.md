# Moins d'attente : les mêmes résultats, plus vite

*MESURE datée du 31/12/2026 — elle ne se réécrit pas.* Elle dit ce que la branche `rs/nuit-vitesse` change, comment
l'identité des résultats est prouvée, et combien de temps y gagne chaque écran. Aucune règle de calcul ne change.

## Conditions

- Avant : `0a45281f`. Après : `c1d8c2f3`.
- Machine de la session : quatre cœurs, Python 3.12.3, hors du navigateur. Trois tours, les deux versions de front et rien
  d'autre — une version après l'autre pour le choix d'un profilé ; les chiffres sont les médianes, en temps de
  processeur. Dans le navigateur, le même calcul prend plus longtemps ; le rapport entre les deux versions est ce qui
  compte.
- L'outil de mesure est jetable, hors du dépôt : il pose au site les demandes que fait la page, et compare les réponses.

## Ce que ça donne

**Les longues attentes**

| | avant (s) | après (s) | |
|---|---:|---:|---:|
| « Proposer » du générateur SAF (10 épaisseurs, 89 dalles calculées, puis 43) | 21,0 | 10,5 | ÷ 2,0 |
| Choisir un tube rectangulaire (199 profilés vérifiés) | 14,7 | 7,2 | ÷ 2,0 |
| Choisir un tube rond | 1,6 | 1,6 | inchangé |
| Choisir un IPE | 1,6 | 0,8 | ÷ 2,0 |

**Un calcul de la page** (ce qui se refait à chaque saisie)

| | avant (ms) | après (ms) | |
|---|---:|---:|---:|
| Flambement : la note neuve | 72 | 22 | ÷ 3,3 |
| Cornières : la note neuve | 229 | 121 | ÷ 1,9 |
| Garde-corps : la note neuve | 63 | 62 | ÷ 1,0 |
| Générateur SAF : la note neuve | 23 | 24 | ÷ 1,0 |
| Fondations de grues : la note neuve | 69 | 69 | ÷ 1,0 |
| Assemblages : platine_about : neuf | 16 | 15 | ÷ 1,0 |
| Assemblages : platine_about_poteau : neuf | 15 | 14 | ÷ 1,0 |
| Assemblages : platine_beton : neuf | 433 | 83 | ÷ 5,2 |
| Assemblages : platine_about : exemple publié BM1 | 51 | 32 | ÷ 1,6 |
| Assemblages : platine_about_poteau : exemple publié BM4 | 16 | 16 | ÷ 1,0 |
| Assemblages : platine_beton : exemple publié VAL-A | 528 | 41 | ÷ 13,0 |
| Assemblages : platine_beton : exemple publié VAL-M1 | 28 | 24 | ÷ 1,2 |
| Assemblages : platine_beton : exemple publié VAL-M3 | 350 | 65 | ÷ 5,3 |
| Assemblages : pied de poteau : vérification complète (grille régulière) | 529 | 40 | ÷ 13,1 |
| Assemblages : platine_about : chargé près de 100 % (V_Ed = 290 kN) | 16 | 15 | ÷ 1,0 |
| Assemblages : platine_about_poteau : chargé près de 100 % (V_Ed = 450 kN) | 15 | 15 | ÷ 1,0 |
| Assemblages : platine_beton : chargé près de 100 % (N_Ed = 1 770 kN, calcu | 360 | 73 | ÷ 4,9 |
| Assemblages : platine_beton : chargé près de 100 % (N_Ed = 1 610 kN, vérif | 624 | 33 | ÷ 18,8 |
| Assemblages : platine d'about : V_Ed = 400 kN, aucune solution (changer le | 16 | 16 | ÷ 1,0 |
| Assemblages : pied : tige retirée (calcul manuel) | 432 | 84 | ÷ 5,2 |
| Assemblages : pied : traction N = −100 kN (vérification complète) | 482 | 39 | ÷ 12,2 |
| Assemblages : assemblage ajouté (platine d'about) | 18 | 19 | ÷ 1,0 |

## Ce qui change, et sa preuve

| fichier | ce qui se faisait | ce qui se fait | la preuve |
|---|---|---|---|
| `rdm/placement.py` | la place d'un texte se cherchait parmi tous les textes déjà posés | les places prises sont rangées par hauteur ; seules les voisines sont lues | 260 dessins tirés au hasard, la même première gêne |
| `acier/barre/mcr.py` (le moment critique) | des matrices entières, une décomposition en boucles | la bande de huit, écrite en clair ; la rigidité, qui ne dépend pas du chargement, partagée par les combinaisons d'une barre | 270 décompositions au bit près ; 600 segments, le même moment |
| `platine_beton/` (le pied de poteau) | à chaque axe neutre essayé, tous les rectangles de la platine se découpaient ; les bandes d'une face se refaisaient à chaque combinaison | seuls les rectangles traversés se découpent ; les bandes d'une même platine sont gardées | 40 platines et 360 faces et cercles, au bit près |
| `saf/fondation_grue/` (« Proposer ») | chaque épaisseur repartait de zéro | elle part de la dalle trouvée pour l'épaisseur voisine | 400 lois d'effort, la même dalle ; les mêmes lignes à l'écran |
| `api_web/dessin_kit.py` | le dessin d'une vue était peint quatre ou cinq fois, au même contenu | une fois, son identifiant changé d'une feuille à l'autre | 12 vues de cornière au caractère près ; 464 réponses de trois modules, aucune différente |
| `acier/js.py` | chaque nombre passait par l'écriture générale | un nombre ordinaire s'écrit d'après sa représentation | 45 016 nombres, la même écriture |
| `acier/corniere/` | la carte des contraintes relisait les efforts d'une coupe à chacune de ses treize fibres, et calculait chaque nœud jusqu'à quatre fois | une fois | 40 352 fibres au bit près |

`tests/test_raccourcis.py` garde chacune de ces preuves : la même règle écrite en clair, comparée au raccourci, et une erreur
volontaire par raccourci, que la comparaison voit.

## Le contrôle

*Écrit le 31/12/2026, avant la mise en ligne. Ces raccourcis partent avec les deux notes PDF nouvelles (taux d'armature,
maturité du béton) et les retouches d'écran : un seul contrôle pour les trois.*

**Le premier passage, sur `929c2cdd`.** Les suites : 293 vertes sur 300, 21 605 contrôles verts et 138 rouges. Les sept
suites rouges lisaient un texte que les retouches changent, ou un fichier que la note du générateur SAF partage maintenant
avec les deux nouvelles : la suite SUIT, sept fois (`d862ebe8`). Les notes PDF : six contrôles rouges, trois causes.

| ce que les notes disaient | classe |
|---|---|
| dans le tableau « Objectifs » de la maturité, le trait sous une ligne coupait le bas des indices de f_ck(t) et de f_cm(t) (huit fois) | **a TROUVÉ** : le trait descend de 1,2 pt dans les deux notes nouvelles (`af9a822d`) |
| 641 nombres à cinq chiffres dans les deux notes : les termes des formules et le volume de béton, écrits comme à l'écran | la suite SUIT : elle les excuse dans une formule, et reste rouge ailleurs (quatre cas neufs) |
| 46 notes et deux refus voulus absents de la liste attendue (une note sans coulage, une note sans poutre) | la suite SUIT |

**Le navigateur**, sur le site construit (version `88b0e9d26cd7a177`, `af9a822d`) : les 95 morceaux du parcours verts, 8 674
contrôles, aucun rouge. Ce sont les 8 644 d'avant — deux à l'énoncé près, la liste des modules qui ont une note et le module
qui sert d'exemple à un essai — et trente nouveaux, pour les deux notes.

**Le passage final** :

- Sur `af9a822d`, 300 suites vertes sur 300 (21 743 contrôles), et quatre contrôles rouges aux notes PDF, le même quatre
  fois : deux notes attendues, dites perdues. Ni l'un ni l'autre : la suite de la maturité mettait l'heure du passage dans
  l'état de ces deux essais, et leur nom en vient ; les notes, elles, étaient là, aux mêmes octets. L'heure est figée
  (`7da2b07c`, `docs/TESTS.md`).
- Sur `661da10a` : **300 suites vertes sur 300, 21 743 contrôles** ; les dix gardes des notes PDF vertes, 647 contrôles, sur
  3 374 notes : 3 328 identiques à l'octet à celles du site en ligne, et 46 nouvelles.
- **Les noms des contrôles** : 21 695 avant, 21 817 après. Dix sont perdus, tous réécrits : l'énoncé suit un texte retouché,
  la liste des modules qui ont une note ou le fichier que les trois notes à figures partagent.

## Ce qui reste

- **G1** (`AMELIORATIONS_PAR_MODULE.md`) : pendant qu'on déplace une dalle du générateur SAF, tout se recalcule ; ne
  recalculer que la rigidité affichée se VERRAIT : au propriétaire.
- **Le choix d'un tube rectangulaire** reste long dans le navigateur. Une fenêtre qui s'ouvre tout de suite et se remplit au
  fur et à mesure se verrait aussi : à lui proposer.
