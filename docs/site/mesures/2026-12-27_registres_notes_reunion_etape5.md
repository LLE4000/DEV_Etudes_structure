# Registres des gardes des notes au corpus complet, réunion de l'étape 5 — mesure du 27/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, réunion de l'étape 5
(l'affichage) avec la version en ligne : le corpus des notes relu en entier au code final, les registres rétrécis par
leur outil, la batterie complète, et la note du garde-corps mesurée sur trois versions.

## Conditions

- **Code** : branche `rs/dh5-reunion`. Première lecture au code de 3bd4591e (clés `a895dd5ebc8f8486` pour les rendus,
  `2d3b79739b1b565c` pour les lectures) : 2 007 entrées, 3 388 rendus dont 31 refus ; sonde 704 s, rendu 332 s, lecture
  343 s, quatre processus. Une suite source y finit ROUGE sous la sonde (`test_garde_corps_note`, sa borne de temps) :
  la cause est corrigée par bd41f05e (ci-dessous, G) et le corpus RENDU À NOUVEAU.
- **Corpus des notes complet au code final** (bd41f05e ; clés `af2f79e497756462` et `d991117ebd7cb3e5`), cache par
  défaut, ni `NOTES_ENTREES` ni `NOTES_FILTRE` : 2 009 entrées, 3 390 rendus dont 31 refus, soit **3 359 documents
  jugés** ; 42 sources (9 suites A3, 13 autres, les cas de référence de 20 modules), toutes finies avec le code 0, aucun
  fichier hors de la clé chargé. Sonde 1 541 s, rendu 1 336 s, lecture 840 s, deux processus à la fois (la batterie
  tournait à côté, deux processus elle aussi, sur une machine à quatre).
- **L'outil** : `tests/outils_notes/ecrire_registres.py` — `--suivre textes_dessins`, `--retirer` (les quatre gardes),
  `--documents --accepter-perdus` ; pour les registres du moteur, `outils/registres_gardes.py --retirer`. Aucune option
  nouvelle, aucun registre retouché à la main.

## A. Avant l'outil : aucune faute, nulle part

| garde | fautes trouvées | au registre | nouvelles | à retirer |
|---|---:|---:|---:|---:|
| coupures_notes | 0 | 0 | 0 | 0 |
| textes_dessins | 0 | 165 | 0 | 165 |
| sans_taux_valeurs | 0 | 0 | 0 | 0 |
| point_decimal_notes | 0 | 0 | 0 | 0 |

Les juges ne trouvent plus une seule faute sur les 3 359 documents. Les rouges des quatre gardes, avant l'outil, étaient
ceux des LISTES : 465 documents nés et 400 renommés (C), quatre refus nouveaux (C), 165 entrées qui ne se reproduisent
plus (B).

## B. Ce qui sort

| registre | correction | entrées | où |
|---|---|---:|---|
| textes_dessins | K1.2 | 148 | cornière : étiquettes du dessin des sections (encre commune 94, étiquette cachée 40, côte à côte 8, l'une sur l'autre 6) |
| textes_dessins | hors plan | 8 | plancher : étiquettes de la vue en plan sous une charge |
| textes_dessins | hors plan | 7 | dalle : les deux lignes d'une étiquette d'armatures |
| textes_dessins | K1.4 | 2 | assemblages |
| formats_lus (moteur) | — | 101 | retirées au code de 3bd4591e ; 96 restent |
| saisies_relues (moteur) | — | 2 | retirées au code de 3bd4591e ; 0 reste |

`textes_dessins` comptait 272 entrées à la fin de l'étape 4 : l'étape 5 en avait déjà retiré 107 (garde-corps 93,
assemblages 12, SAF 2) avant cette mesure, qui retire les 165 dernières.

## C. Les documents

- 2 894 documents attendus avant la réunion, 3 359 rendus.
- **400 renommés**, tous des assemblages. Un document est nommé par l'empreinte de ses entrées, et le résultat du moteur
  en fait partie : l'étape 5 en a changé l'écriture (signe moins, milliers, Ed saisi). Mêmes comptes par suite avant et
  après — `test_note_a3` 276, `test_note_a3_relecture` 22, `test_note_identification` 20, `test_assemblages_note` 4 ;
  `test_note_assemblages` 78, devenus 86. Aucune entrée de registre ne portait sur eux (`--suivre` : 0 entrée suivie).
- **465 nés.** 374 viennent d'une source nouvelle, les cas de référence des écrans : assemblages 200, choix de profilé 38,
  cornière 30, bois 27, soudures 20, dalle et prédalle 16, fondations de grue 14, garde-corps 11, plancher 9, poutre 9.
  91 viennent de cas ajoutés aux suites : dalle 39, poutre 13, assemblages 8, plancher 8 + 3, choix de profilé 6,
  soudures 4, garde-corps 4, cornière 4, identification 1, bibliothèque de sections 1.
- **31 refus**, dont 4 nouveaux, tous des assemblages et tous dits en clair par le moteur : « La note PDF n'est pas
  préparée : A1 (Doubles cornières) : à corriger (VEd tranchant : une valeur est attendue) » et « … à compléter
  (dimensions à saisir : h hauteur) », chacun avec et sans les taux. Les 27 autres sont ceux de la fin de l'étape 4.

## D. Les registres après l'outil

| registre | entrées |
|---|---:|
| coupures_notes, textes_dessins, sans_taux_valeurs, point_decimal_notes | 0 |
| point_decimal, notation_fleche, grilles, barre_extremes, saisies_relues (moteur) | 0 |
| formats_lus (moteur) | 96 |

Une garde au registre vide rougit à la première faute, quel que soit son nom. `formats_lus` est le seul registre qui
reste : 96 lieux du code où un nombre s'écrit par un format de Python hors des écrivains communs.

## E. Ce que la réunion a ajouté aux juges

- **Le signe moins** : tolérance nulle (`tests/outils_gardes/regle_signe.py`, `tests/test_point_decimal.py`). La
  fin de l'étape 4 l'avait mesuré sans le faire entrer (45 lieux à l'écran). Le dernier contrôle de la réunion en a
  encore trouvé 62 lieux — assemblages 53, plancher 4, soudures 2, sol 1, enrobage 1, cornière 1 : presque tous une saisie
  négative ou démesurée répétée dans un message — corrigés à leur source ; la règle est entrée.
- **Les trois listes d'attente des juges des notes sont vides** (`docs/TESTS.md`) : ce qu'un juge sait lire, il le juge
  partout.
- **Un texte tapé se lit tel quel** : `tests/test_noms_tapes.py` (les écrans ; la note PDF du profilé garde un écart
  connu, `docs/site/SUITE_DU_CHANTIER.md`, § 3).

## F. Les gardes au corpus complet, au code final

| garde | contrôles | durée | verdict |
|---|---:|---:|---|
| coupures_notes | 48 | 42 s | verte |
| textes_dessins | 18 | 95 s | verte |
| sans_taux_valeurs | 112 | 140 s | verte |
| point_decimal_notes | 161 | 63 s | verte |
| point_decimal (complète) | 96 | 960 s | verte |
| saisies_relues (complète) | 51 | 895 s | verte |
| formats_lus | 45 | 21 s | verte |
| notation_fleche | 13 | 22 s | verte |
| grilles | 78 | 97 s | verte |
| barre_extremes | 20 | 114 s | verte |

Les durées sont celles du passage qui a généré le corpus (lecture du cache pour les quatre premières, génération non
comptée) ; les quatre gardes des notes ont été rejouées après l'outil, vertes.

**La batterie complète**, au code de bd41f05e, deux suites à la fois : **280 suites sur 280 vertes, 22 755 contrôles,
0 échec** (180 jouées en 5 832 s, 100 inchangées depuis leur dernier vert). Un passage précédent, lancé pendant que des
mesures chargeaient la machine (six à sept processus pour quatre cœurs), avait rougi deux suites longues par dépassement
de délai — `test_moteur_partage` (30 min dépassées) et `test_api_web_saf` (un témoin lancé en sous-processus n'a pas
démarré) : rejouées au calme, 270 et 124 contrôles, 0 échec. Ni défaut ni harnais à suivre : la machine.

## G. La note du garde-corps : la recherche d'une taille bornée (bd41f05e)

Trente notes (dix géométries × fixation latérale à lisses, platine et soudée à barreaudage), temps de calcul
(`process_time`, Python 3.12 natif), les trois versions jouées EN MÊME TEMPS sur la même machine :

| version | somme des 30 | médiane | la plus lente |
|---|---:|---:|---:|
| en ligne (82b7795f) | 117,3 s | 3,09 s | 13,06 s (U de 36 m, soudée) |
| avant la correction (3bd4591e) | 414,9 s | 5,10 s | 76,58 s (U de 36 m, latérale à lisses) |
| après (bd41f05e) | 88,9 s | 2,37 s | 8,20 s (U de 36 m, latérale à lisses) |

| géométrie · fixation · type | en ligne | avant | après |
|---|---:|---:|---:|
| U 12 000 × 3 · latérale · lisses | 8,19 s | 76,58 s | 8,20 s |
| U 12 000 × 3 · platine · barreaudage | 10,58 s | 40,42 s | 4,78 s |
| L 8 000 × 2, montant tous les 500 · latérale · lisses | 5,92 s | 56,86 s | 5,26 s |
| U 3 000 × 3, montant tous les 400 · latérale · lisses | 4,67 s | 35,29 s | 3,50 s |
| U 3 000 × 3 · latérale · lisses | 0,71 s | 2,25 s | 1,65 s |
| U 3 000 × 3 · platine · barreaudage | 0,93 s | 1,08 s | 1,55 s |
| L 4 000 × 2 · latérale · lisses | 0,71 s | 2,11 s | 1,18 s |
| droite 6 000 · platine · barreaudage | 0,85 s | 0,78 s | 0,66 s |

- **La grille des 240 notes** (`tests/test_note_garde_corps_grille.py`) : 2 empreintes changent sur 240, les deux états
  « barreaudage · U · séparées · latérale » ; les mots de chaque page y sont les mêmes avant et après (mise en page
  seule) ; 175 états tiennent en deux pages, comme avant.
- **Les tailles**, sur 99 géométries extrêmes (trois formes, trois fixations, trois types, jusqu'à 36 m et un montant
  tous les 400 mm) : aucune vue peinte sous 6 pt après la correction, aucun débordement ; avant, 5,38 pt (U de 36 m,
  platine, panneau) et 4,97 pt (L 8 000 × 2, soudée, barreaudage).
- **La borne** `PLUS_GRAND = 3` : sur les 2 217 compositions de vue de la grille, les 2 209 qui se lisent finissent toutes
  sous 1,5 fois la taille de départ (médiane 0,74 ; 99 % sous 1,15) ; les 8 qui ne se lisent pas, toutes au-delà de 4.

## Ce que cette mesure ne dit pas

- Les temps sont ceux de Python natif. Dans le navigateur le moteur tourne sous Pyodide, plus lent : ce temps-là n'est
  pas mesuré ici.
- **Les petits garde-corps coûtent plus qu'en ligne** (0,7 s → 1,2 à 1,7 s pour un U ou un L de 8 à 9 m) : c'est le prix de
  la recherche de la taille des textes de l'étape 5, qui compose chaque vue une quinzaine de fois. Deux pistes relevées,
  non traitées : le placement des étiquettes (`rdm/placement.placer`) croît comme le carré de leur nombre, et la recherche
  zigzague près du but (des sommets à 5,98–6,00 pt, juste sous son seuil).
- Le relevé des 99 géométries a été fait machine chargée : ses temps ne sont pas repris ici, seulement ses tailles.
- Le corpus rejoue les suites du dépôt et les cas de référence des écrans : un état que personne ne fait n'y est pas.
- La cause exacte du renommage des 400 documents des assemblages n'a pas été isolée champ par champ : seuls les comptes
  par suite sont comparés.
