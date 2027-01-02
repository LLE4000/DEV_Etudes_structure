# Vitesse du site : l'audit, module par module

*MESURE datée du 02/01/2027 — elle ne se réécrit pas.* Demande du propriétaire (01/01/2027) : « faire un audit sur la
performance du site, le temps de calcul pour chaque module, faire un tableau », dire si le site s'est amélioré, si tout ce
qui a été choisi est le plus efficace, et ce qu'on peut améliorer. Les calculs et les notes n'en font pas partie. Rien de
ce que le § 4 essaie n'est en ligne : ce sont des copies jetables, hors du dépôt.

## En bref

- **Passer d'un module à l'autre** est le grand progrès : 1,6 s le 07/11/2026 (chaque passage rechargeait la page), 0,2 s
  la première fois et 0,07 s ensuite aujourd'hui.
- **Ouvrir un module par son adresse** n'a pas progressé : 1,6 s, comme en novembre.
- **Une saisie** s'affiche en 0,05 s (médiane). Cinq modules dépassent 0,15 s, et les saisies sont un peu plus lourdes que
  le 25/12/2026, parce que les dessins se sont enrichis.
- **Ce qui n'est pas le plus efficace** : Python est livré en texte et se retraduit à chaque ouverture ; tout le moteur est
  livré d'un bloc ; deux modules recalculent des valeurs fixes ; chaque saisie peint des dessins qu'on ne voit pas ; un
  long calcul n'occupe qu'un cœur. Les trois premiers points se corrigent sans toucher à une règle de calcul : une copie
  d'essai ouvre un module en 0,5 s au lieu de 1,7 s.

## Conditions

- Trois versions du site de front, sur la même machine et dans les mêmes tours : `a5230d93` (07/11/2026), `e367eec5`
  (25/12/2026) et `c254869f` (en ligne depuis le 02/01/2027, 0 h 46). Trois tours ; les chiffres sont des médianes, en
  millisecondes sauf mention.
- Chromium de la session, fenêtre de 1 440 × 900, quatre cœurs à 2,1 GHz, serveur local (sans réseau, sauf au § 4). Les
  étapes viennent de la sonde du site (`?sonde=1`).
- D'un relevé à l'autre, la machine varie de quelques pour cent : deux colonnes ne se comparent que dans un même tableau.
- Les téléphones et les tablettes n'ont pas été mesurés ; ils sont plus lents, et les rapports comptent plus que les
  secondes.

## 1. Aujourd'hui

| Module | par son adresse | depuis un autre écran, la 1re fois | en y revenant | une saisie |
|---|---:|---:|---:|---:|
| Poutre | 1 611 | 198 | 44 | 36 |
| Dalle | 1 566 | 163 | 64 | 51 |
| Prédalle | 1 503 | 60 | 66 | 50 |
| Plancher | 2 288 | 841 | 81 | 67 |
| Fondations de grues | 1 775 | 343 | 194 | 176 |
| Taux d'armature | 1 542 | 129 | 62 | 51 |
| Enrobage | 1 428 | 94 | 57 | 51 |
| Maturité | 1 488 | 154 | 63 | 49 |
| Armatures | 1 457 | 83 | 63 | 35 |
| Données béton | 1 529 | 94 | 42 | 48 |
| Profilé | 1 877 | 425 | 95 | 149 |
| Catalogue | 1 714 | 234 | 188 | 162 |
| Cornières | 2 476 | 545 | 328 | 312 |
| Flambement | 1 556 | 132 | 90 | 82 |
| Assemblages | 1 962 | 467 | 91 | 80 |
| Soudures | 2 262 | 274 | 56 | 46 |
| Garde-corps | 4 408 | 2 288 | 184 | 156 |
| Bois | 1 504 | 122 | 84 | 64 |
| Rigidité du sol | 1 863 | 492 | 74 | 54 |
| Générateur SAF | 3 016 | 857 | 107 | 758 |
| Prix des grues | 1 424 | 45 | 41 | 33 |
| **médiane** | **1 611** | **198** | **74** | **54** |

*« Par son adresse »* : un favori, un nouvel onglet, une page rechargée ; le navigateur a déjà le site en mémoire. *« Une
saisie »* : un champ changé, jusqu'au nouvel affichage.

**Depuis l'accueil**, le chemin ordinaire, Python démarre déjà en fond. Du clic au premier calcul affiché :

| Module | clic après 0,3 s | après 1 s | après 3 s |
|---|---:|---:|---:|
| Poutre | 1 257 | 483 | 237 |
| Assemblages | 1 554 | 778 | 567 |
| Garde-corps | 4 006 | 3 376 | 3 156 |

**Une note PDF** (la note neuve de chaque module, dans le Python du navigateur) se fabrique en
0,03 à 0,9 s (soudures, fondations de grues). La première de la session charge en plus 2,2 Mo et
prépare la mise en page, environ une demi-seconde. Le prix des grues n'a pas été mesuré : il demande une base de prix.

**Les longues attentes.** Tous les gestes des parcours témoins ont été chronométrés hors du navigateur : 57 784 gestes
d'écran, dont 91 % sous 0,1 s, 99,3 % sous 0,4 s, et 67 au-dessus d'une seconde. Les plus longs, rejoués dans le Python du
navigateur :

| Geste | dans le navigateur (s) |
|---|---:|
| Générateur SAF : la maille au plus fin (0,1 m) | 31,1 |
| Générateur SAF : « Proposer », dix épaisseurs (la première répond en 3,9 s, une barre avance) | 27,5 |
| Profilé : choisir un IPE pour une poutre continue (23 profilés vérifiés ; immédiat ensuite) | 7,4 |
| Générateur SAF : une dalle portée à 60 m | 5,9 |
| Assemblages : choisir le profilé du poteau | 3,8 |
| Garde-corps : une saisie qui change les efforts | 1,6 |
| Plancher : proposer une filière | 1,5 |
| Cornières : choisir une cornière | 1,5 |
| Assemblages : une cote qui remplit le dessin d'étiquettes | 1,3 |

## 2. Avant et maintenant

| Module | 07/11 | 25/12 | 01/01 | saisie 07/11 | 25/12 | 01/01 |
|---|---:|---:|---:|---:|---:|---:|
| Poutre | 1 395 | 1 562 | 1 611 | 47 | 33 | 36 |
| Dalle | 1 380 | 1 516 | 1 566 | 75 | 35 | 51 |
| Prédalle | 1 481 | 1 482 | 1 503 | 108 | 34 | 50 |
| Plancher | 2 166 | 2 249 | 2 288 | 53 | 51 | 67 |
| Fondations de grues | — | 1 609 | 1 775 | — | 114 | 176 |
| Taux d'armature | 1 382 | 1 462 | 1 542 | 48 | 36 | 51 |
| Enrobage | 1 293 | 1 384 | 1 428 | 34 | 38 | 51 |
| Maturité | 1 834 | 1 412 | 1 488 | 54 | 33 | 49 |
| Armatures | 1 322 | 1 362 | 1 457 | 54 | 35 | 35 |
| Données béton | 1 377 | 1 462 | 1 529 | 39 | 46 | 48 |
| Profilé | 2 015 | 2 762 | 1 877 | — | 195 | 149 |
| Catalogue | 2 146 | 2 145 | 1 714 | 123 | 108 | 162 |
| Cornières | 2 158 | 2 374 | 2 476 | 92 | 222 | 312 |
| Flambement | 2 006 | 1 937 | 1 556 | 51 | 50 | 82 |
| Assemblages | 1 736 | 1 868 | 1 962 | 96 | 66 | 80 |
| Soudures | 2 057 | 2 260 | 2 262 | 70 | 36 | 46 |
| Garde-corps | 4 271 | 4 379 | 4 408 | 210 | 147 | 156 |
| Bois | 1 303 | 1 395 | 1 504 | 59 | 50 | 64 |
| Rigidité du sol | 1 387 | 1 833 | 1 863 | 58 | 49 | 54 |
| Générateur SAF | — | 2 963 | 3 016 | — | 758 | 758 |
| Prix des grues | — | 1 398 | 1 424 | — | 33 | 33 |
| **médiane** | **1 609** | **1 609** | **1 611** | **58** | **49** | **54** |

Les trois premières colonnes : l'ouverture par son adresse. « — » : le module n'existait pas encore, ou la saisie choisie
n'y avait pas d'équivalent.

- **Passer d'un module à l'autre** : le 07/11/2026, c'était une ouverture entière (première colonne). Depuis le 10/11/2026
  (une application, un moteur), 0,2 s puis 0,07 s.
- **L'ouverture** n'a pas bougé en médiane. Le moteur est passé de 1,5 à 3,7 Mo et les scripts de 67 à 801 ko : le gain de
  numpy chargé à la demande (flambement, catalogue, profilé) a payé cet alourdissement, pas davantage. La page, elle,
  apparaît deux fois plus tôt (0,10 puis 0,04 s).
- **Les saisies** ont gagné jusqu'au 25/12/2026, puis perdu un peu : les dessins ont maintenant une composition pour le PC,
  une pour la tablette et une pour le téléphone. La réponse d'une saisie pèse 1,6 à 1,9 fois plus pour les cornières (526
  puis 964 ko), le profilé, les fondations de grues, la maturité, les dalles, le sol et le flambement.

## 3. Où va le temps

**À l'ouverture par son adresse** (médiane) : Python démarre en 1,0 s, le moteur se déballe en 0,12 s, se charge en 0,10 s,
puis le module en 0,16 s et le premier calcul en 0,04 s ; numpy ajoute 0,7 s aux cinq modules qui s'en servent dès
l'ouverture. Trois causes se voient :

- Python **retraduit** ses propres fichiers à chaque ouverture : sa bibliothèque et le moteur arrivent en texte ;
- le **garde-corps** recalcule à chaque ouverture les 64 barres pleines de son stock, des valeurs fixes : 2,0 s ;
- la **rigidité du sol** prépare à chaque ouverture ses exemples de test, qui ne servent qu'au contrôle : 0,3 s. Le
  plancher les prépare déjà à la demande.

**À chaque saisie** : les dessins prennent 78 % du calcul des cornières, 83 % du générateur SAF, 65 % du flambement, 59 %
d'une dalle, 52 % du profilé. Toutes les vues sont peintes, la plupart en trois compositions, quand une seule est à
l'écran. Pour le garde-corps, 70 % d'une saisie qui change les efforts vont à 244 vérifications de soudure, pour les
profilés proposés.

## 4. Les copies d'essai

« Déjà traduit » : Python et le moteur livrés en fichiers traduits d'avance, le stock du garde-corps lu dans un fichier.
« La copie complète » : en plus, le moteur découpé (un socle et le morceau du module ouvert, le reste en fond), les exemples
du sol préparés à la demande, les scripts de la page demandés d'un coup.

| Module | aujourd'hui | déjà traduit | la copie complète | 1re fois, aujourd'hui | la copie |
|---|---:|---:|---:|---:|---:|
| Poutre | 1 694 | 679 | 641 | 213 | 95 |
| Dalle | 1 598 | 685 | 544 | 181 | 213 |
| Prédalle | 1 613 | 706 | 524 | 72 | 62 |
| Plancher | 2 371 | 1 068 | 871 | 907 | 434 |
| Fondations de grues | 1 787 | 865 | 710 | 365 | 236 |
| Taux d'armature | 1 530 | 691 | 540 | 133 | 76 |
| Enrobage | 1 418 | 643 | 430 | 83 | 63 |
| Maturité | 1 531 | 675 | 457 | 164 | 83 |
| Armatures | 1 429 | 658 | 486 | 81 | 66 |
| Données béton | 1 516 | 663 | 495 | 83 | 90 |
| Profilé | 1 780 | 806 | 666 | 430 | 193 |
| Catalogue | 1 691 | 897 | 707 | 235 | 183 |
| Cornières | 2 502 | 1 278 | 1 158 | 552 | 376 |
| Flambement | 1 526 | 709 | 527 | 140 | 99 |
| Assemblages | 1 879 | 729 | 644 | 479 | 142 |
| Soudures | 2 310 | 895 | 811 | 274 | 106 |
| Garde-corps | 4 572 | 1 096 | 974 | 2 385 | 230 |
| Bois | 1 510 | 650 | 499 | 127 | 95 |
| Rigidité du sol | 1 874 | 918 | 492 | 496 | 96 |
| Générateur SAF | 3 060 | 1 564 | 1 449 | 890 | 721 |
| Prix des grues | 1 480 | 597 | 448 | 44 | 42 |
| **médiane** | **1 691** | **709** | **544** | **213** | **99** |

Les trois premières colonnes : l'ouverture par son adresse ; les deux dernières : le premier passage dans le site. Les
saisies ne changent pas (62 puis 66 ms). Deux passages (dalle, données béton) ne gagnent rien : le reste du moteur se
déballe à ce moment-là ; une vraie livraison le déballerait module par module.

**Derrière un réseau bridé** (deux tours ; HTTP/2, fichiers comprimés comme chez l'hébergeur) :

| Réseau | Module | visite | aujourd'hui | traduit, d'un bloc | traduit, découpé | la copie complète |
|---|---|---|---:|---:|---:|---:|
| bureau (20 ms, 100 Mbit/s) | Poutre | la toute première | 2 970 | 2 117 | 1 552 | 1 420 |
| bureau (20 ms, 100 Mbit/s) | Poutre | après une mise à jour | 1 789 | 1 252 | 734 | 658 |
| bureau (20 ms, 100 Mbit/s) | Poutre | les suivantes | 1 823 | 869 | 704 | 645 |
| bureau (20 ms, 100 Mbit/s) | Assemblages | la toute première | 3 286 | 2 281 | 1 605 | 1 606 |
| bureau (20 ms, 100 Mbit/s) | Assemblages | après une mise à jour | 2 114 | 1 388 | 882 | 813 |
| bureau (20 ms, 100 Mbit/s) | Assemblages | les suivantes | 2 059 | 1 019 | 806 | 792 |
| bureau (20 ms, 100 Mbit/s) | Garde-corps | la toute première | 6 118 | 2 631 | 2 264 | 2 233 |
| bureau (20 ms, 100 Mbit/s) | Garde-corps | après une mise à jour | 4 574 | 1 548 | 1 167 | 1 163 |
| bureau (20 ms, 100 Mbit/s) | Garde-corps | les suivantes | 4 620 | 1 289 | 1 181 | 1 100 |
| 4G (70 ms, 10 Mbit/s) | Poutre | la toute première | 10 333 | 13 804 | 7 653 | 7 410 |
| 4G (70 ms, 10 Mbit/s) | Poutre | après une mise à jour | 4 423 | 7 899 | 1 323 | 1 117 |
| 4G (70 ms, 10 Mbit/s) | Poutre | les suivantes | 2 431 | 1 252 | 1 205 | 984 |
| 4G (70 ms, 10 Mbit/s) | Assemblages | la toute première | 10 765 | 13 978 | 8 651 | 8 183 |
| 4G (70 ms, 10 Mbit/s) | Assemblages | après une mise à jour | 4 762 | 7 908 | 2 167 | 1 946 |
| 4G (70 ms, 10 Mbit/s) | Assemblages | les suivantes | 2 497 | 1 411 | 1 203 | 934 |
| 4G (70 ms, 10 Mbit/s) | Garde-corps | la toute première | 15 610 | 16 610 | 11 413 | 10 996 |
| 4G (70 ms, 10 Mbit/s) | Garde-corps | après une mise à jour | 7 151 | 8 137 | 2 173 | 1 949 |
| 4G (70 ms, 10 Mbit/s) | Garde-corps | les suivantes | 5 169 | 1 728 | 1 529 | 1 239 |

- Livrés d'un bloc, les fichiers traduits sont plus lourds (8,1 au lieu de 3,7 Mo) : en 4G, la première visite et celle
  qui suit une mise à jour y perdraient. **Le découpage est donc nécessaire**, pas facultatif.
- Un module a besoin de 0,2 à 1,2 Mo de moteur traduit, socle compris ; le site lui en livre 3,7 aujourd'hui.

**Essayé, et pas retenu pour l'instant.** Une « photo » de Python démarré, gardée par le navigateur : l'ouverture tombe de
0,71 à 0,37 s (médiane), mais elle repose sur une fonction privée de Pyodide et pèse 36 à 44 Mo sur l'appareil. Un
« gardien » qui sert le site sans réseau : rien à gagner au bureau, 0,1 à 0,5 s en 4G.

**Ne peindre que ce qui se voit**, essayé hors du navigateur sur les cornières : une saisie passe de 121 à 81 ms avec la
seule composition de l'écran, et à 27 ms avec la seule vue ouverte.

## 5. Ce qui est déjà le bon choix

- **Python dans le navigateur** : pas de serveur à payer, aucune donnée ne quitte l'appareil, les calculs ouverts marchent
  sans réseau. Un serveur ajouterait à chaque saisie un aller-retour de 20 à 70 ms, autant que la saisie entière
  d'aujourd'hui. Réécrire les calculs dans un autre langage demanderait de tout revérifier, pour un gain invisible sous
  0,1 s.
- **Un seul moteur pour toute la session**, démarré en fond depuis l'accueil.
- **numpy à la demande** : une fois traduit, le retirer de quatre modules ne vaudrait plus le travail.
- **L'hébergement** : fichiers comprimés, gardés un an quand ils ne changent pas, rien qui vienne d'un tiers.

## 6. Ce que l'audit propose, dans l'ordre

| | Proposition | Gain | Risque |
|---|---|---|---|
| 1 | Livrer Python déjà traduit, et seulement le module ouvert | ouverture 1,7 puis 0,5 s ; en 4G après une mise à jour, 4,4 puis 1,1 s | faible : aucune règle de calcul ne change |
| 2 | Écrire une fois les 64 barres du garde-corps ; préparer les exemples du sol à la demande | garde-corps : 2,0 s de moins (4,6 puis 1,0 s avec la proposition 1) ; sol : 0,3 s de moins | très faible : mêmes valeurs, un test le prouve |
| 3 | Ne peindre que la vue et le format affichés | cornières : une saisie quatre fois plus courte hors navigateur ; fondations, profilé, assemblages à mesurer | moyen : chaque onglet est à revérifier |
| 4 | Garde-corps : ne vérifier la soudure que des profilés utiles | à mesurer ; 70 % de la saisie est là | faible : mêmes profilés proposés |
| 5 | Longs calculs : une liste qui se remplit au fur et à mesure, plusieurs cœurs | à mesurer ; les dix épaisseurs de « Proposer » sont indépendantes | moyen |
| 6 | Plus tard : la « photo » de Python | 0,3 s de plus | une fonction privée de Pyodide |

Les copies d'essai n'ont pas passé les tests du dépôt : elles mesurent un gain, elles ne se livrent pas. La proposition 1
touche à tout ce que le site charge ; elle demande le contrôle complet. À prévoir alors :

- un fichier traduit ne vaut que pour la version de Python livrée au navigateur : un test doit le tenir, et la traduction
  doit rendre les mêmes octets d'une construction à l'autre, puisque la version du site est leur empreinte ;
- le registre des modules lit trois lignes dans le texte des fichiers `api_web` : elles restent livrées, ou s'écrivent à la
  construction ;
- une trace d'erreur perd le texte des lignes, pas leurs numéros ;
- un import rare, absent du morceau d'un module, attend le reste du moteur et rejoue la requête, comme pour numpy.

La technique est connue : les auteurs de Pyodide l'ont mesurée (<https://discuss.python.org/t/8414>,
<https://discuss.python.org/t/25352>), et Cloudflare garde en photo le Python de ses propres serveurs
(<https://blog.cloudflare.com/python-workers-advancements>).
