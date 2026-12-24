# Les dessins de l'écran, avant et après — mesure du 24/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 5, part E2b. La règle, la méthode et les
décisions : `docs/site/DESSINS_ECRAN.md`.

## Conditions

- **Avant** : le site en ligne le 24/12/2026 (025c4c9, la fin de l'étape 4). **Après** : la branche de la part ; les modules marqués * dessinent
  un schéma partagé avec leur note, ils sont mesurés sur l'essai de réunion avec la part E2 (les dessins des notes), sans laquelle leur
  composition pour l'écran ne s'allume pas.
- **Les états** : ceux de `tests/etats_dessins_ecran.py` (cas de référence dont le dessin diffère, cas construits), chaque dessin distinct une fois.
- **Le juge des boîtes** (`tests/boites_dessin.py`) : l'encre de chaque texte avec les vraies lettres d'Inter, à la place la plus serrée de chaque
  format — PC 1 440 × 900 et tablette couchée, tablette debout 820 × 1 180, téléphone 390 × 844. Le même juge, les mêmes états, des deux côtés.

## A. Avant → après, par module et par format

« 7 · 301 sur 1 938 » : 7 textes qui en touchent un autre, sortent du dessin, sont couverts ou traversés d'un trait peint après eux ; 301
textes de moins de 9 px, sur 1 938.

<!-- TABLE -->

## B. L'avant, au PIXEL, dans la vraie page (PC)

Le juge du harnais (`site/web/outils/juge_dessins.js`), les mêmes états, le 23/12/2026 : ce que le juge des boîtes ne voit pas — un bouton
de la page posé sur un texte, une lettre perdue sur sa couleur — y est.

| module | dessins | touchent | cachés | sortent | < 9 px |
|---|---:|---:|---:|---:|---:|
| Choix de profilé | 101 | 3 | 0 | 4 | 227 |
| Flambement | 39 | 2 | 0 | 0 | 8 |
| Poutre BA | 14 | 0 | 0 | 0 | 39 |
| Dalle, prédalle | 26 | 0 | 0 | 0 | 59 |
| Rigidité du sol | 101 | 6 | 8 | 102 | 0 |
| Âge du béton | 28 | 6 | 0 | 0 | 0 |
| Taux d'armature | 16 | 0 | 0 | 0 | 36 |
| Soudures | 42 | 0 | 4 | 0 | 0 |
| Garde-corps | 60 | 5 | 5 | 0 | 0 |
| Plancher | 22 | 31 | 9 | 0 | 124 |
| Assemblages | 166 | 0 | 2 | 0 | 0 |
| Poutre bois, armatures, enrobage, catalogue, fondation de grue, données béton, cornière | 218 | 0 | 0 | 0 | 0 |

(Les 102 textes du sol « sortent » d'un tableau que la page fait défiler : ce ne sont pas des dessins.) Au téléphone et à la tablette, les notes
neuves seules : aucun texte n'en touchait un autre, presque tous s'écrivaient entre 4,3 et 9 px.

## C. Ce que le juge des boîtes a encore trouvé le dernier jour

Corrigé avec lui, sur des cas de référence que les états construits ne serraient pas :

| dessin | la faute | la correction |
|---|---|---|
| sol, coupe d'une semelle posée au terrain | « q = 150 kPa · q_net » sur la ligne du titre, au PC et à la tablette | la marge du haut suit la semelle et sa pression |
| flambement, courbes | « z-z » sur « Euler 1/λ² », au téléphone | « Euler » est une place prise |
| profilé, section | « Poutrelles IPE · EN 10365… » coupé à gauche (30 px) au PC, sur un profilé haut et mince | le nom de la famille a sa place des deux côtés |
| poutre bois, schéma | « R_d = 432,56 kN » sort de la feuille du téléphone | la réaction s'écarte de l'appui |
| grue, diagrammes | « classeur : M min » contre le titre et contre l'extremum, au téléphone | la première place libre, des deux côtés du tireté |
| sol, diffusion | « 1 500 » sort de la feuille du téléphone | la dernière graduation en dedans |
| SAF, carte des armatures | les repères des six renforts d'un pied l'un sur l'autre, aux trois formats | chacun à une place libre ; « R21 » seul quand la feuille est trop petite |
| soudures, tube et profilé sur platine | la pointe du symbole de soudure sur le « ◉ » du taux | la flèche du symbole est une place prise |
| poutre bois, déformée | une limite DÉPASSÉE : « L/300 = 13,3 mm » traversé par les deux déformées, aux trois formats | au-delà d'elles, un filet jusqu'à lui ; au téléphone « L/300 » seul, contre son tireté |
| poutre bois, schéma | le trait d'un appui à travers « R_d = 4,21 kN » | le trait commence sous la réaction |
| sol, essai de pénétration | les numéros des zones de Robertson sous la courbe I_c | au-dessus du panneau |
| sol, coupe | une cote sur « B = 0,2 m », sur « nappe » ; un nom de couche tronqué (« Sable moyennement co… ») | les étiquettes après les cotes ; trois lignes |
| sol, abaque | deux noms de sols tronqués | la colonne à leur largeur |
| âge du béton, températures | le trait d'un objectif sur le nom des autres | les noms après tous les traits |
| taux d'armature, coupe à deux talons | les rappels des repères sur le nombre d'une cote | le nombre après eux, détouré |
| poutre BA étroite | le trait de « C2 » sur « c = 30 » | le texte après lui, détouré |
| catalogue, cornière | l'axe « v » sur « b = 100 », l'axe « u » hors du dessin | ils s'arrêtent où s'arrêtent y-y et z-z |
| soudures | la ligne d'attache d'une cote sur « N = 40 kN », sur le taux ; l'axe neutre sur « Mz,G » et sur le bras | les étiquettes après tous les traits |
| cornière, assemblages, garde-corps | une ligne d'attache sur le nombre d'une cote voisine, un trait sur « C = H = 39,67 kN » (274 au total, aux trois formats) | à l'écran, les noms après tous les traits (`noms_dessus`) |

## D. Le temps d'un calcul

Un « calculer » du moteur, dessins compris, en ms de processeur (moteur natif, trois états de chaque module ; le navigateur en prend trois à cinq fois plus) :

| module | avant | après |
|---|---|---|
| Poutre BA | 4 à 6 | 5 à 8 |
| Dalle | 6 à 9 | 12 à 28 |
| Poutre bois | 12 | 16 |
| Flambement | 10 à 16 | 20 à 26 |
| Choix de profilé | 19 à 26 | 28 à 46 |
| Âge du béton | 6 à 11 | 10 à 18 |
| Rigidité du sol | 7 à 31 | 12 à 38 |
| Taux d'armature | 8 à 9 | 9 à 35 |
| Fondation de grue | 55 à 59 | 70 à 74 |
| Générateur SAF | 15 à 19 | 30 à 45 |
| les autres | — | inchangés |

## E. Les notes

Un dessin partagé avec une note garde sa composition de note. Prouvé en comparant le code d'avant et celui d'après sur les mêmes entrées :

- **Fondation de grue** : les 74 entrées du corpus (60 de la suite de la note, 14 des cas de référence) — 216 dessins, 4 248 textes, 16 586
  primitives : mêmes textes, mêmes positions, mêmes tailles, mêmes couleurs, dans le même ordre. La comparaison rougit quand un texte bouge de 0,1.
- **Échantillon rendu en entier** (les octets du PDF) : choix de profilé, cornière, soudures, dalle, Générateur SAF, fondation de grue — identiques.
- **Garde-corps** : la vue de la SOUDURE du montant change, elle seule (410 autres dessins de 73 entrées identiques). Un tube ou un
  profilé sur platine : le taux couvrait le centre des gorges et le cordon, « G » s'écrivait dans le cordon ; ils ont une place libre. Les
  efforts prennent le nom des axes du profilé (« V_z = 0,51 kN · M_y = −0,57 kN·m », au lieu de « V_y », « M_x », ceux du plan de joint),
  comme W_el,y dans la même note.
