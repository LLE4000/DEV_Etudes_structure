# Registres des gardes des notes au corpus complet, fin de l'étape 4 — mesure du 23/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 4, Traitement : les
quatre registres des gardes des notes rétrécis par leur outil sur le corpus complet, après les parts P8, P9, P10, P11,
la fusion de l'étape (dac80da : les registres du MOTEUR rétrécis une fois) et les constats des trois relectures.

## Conditions

- **Code** : branche `rs/defauts-classes`. Registres écrits par 9d54508, sur le corpus rendu au code de 74c6e0e (clés
  `67a84600348c93ce` pour les rendus, `2bbaa850ad519cae` pour les lectures). Corpus RENDU À NOUVEAU au code final de
  l'étape (clés `a5c390321e8ff8aa` et `6bacd2d2eabf06b6`) : le tableau du sol au téléphone, trouvé ensuite, a changé un fichier de code
  (`api_web/sol.py`, qui ne fait aucune note) ; mêmes comptes, gardes vertes, rien à retirer.
- **Corpus des notes complet**, cache par défaut, ni `NOTES_ENTREES` ni `NOTES_FILTRE` : 1 677 entrées, 2 887 rendus dont
  27 refus (les 27 attendus), soit 2 860 documents jugés ; 24 suites et cas sources, tous finis avec le code 0, aucun
  fichier hors de la clé chargé. Sonde 463 s, rendu 303 s, lecture 295 s, trois processus à la fois.
- **L'outil** : `tests/outils_notes/ecrire_registres.py` — `--suivre textes_dessins`, `--retirer` (les quatre gardes),
  `--documents --accepter-perdus`. Aucune option nouvelle, aucun registre retouché à la main.

## A. Avant l'outil : aucune faute nouvelle, aucune faute renommée

| garde | fautes trouvées | au registre | nouvelles | document renommé | à retirer |
|---|---:|---:|---:|---:|---:|
| coupures_notes | 0 | 0 | 0 | 0 | 0 |
| textes_dessins | 272 | 1 220 | 0 | 5 | 948 |
| sans_taux_valeurs | 0 | 4 742 | 0 | 0 | 4 742 |
| point_decimal_notes | 0 | 5 794 | 0 | 0 | 5 794 |

Aucune faute n'a changé de texte autrement que par ses chiffres (R7 mesurée nulle au corpus complet). Cinq entrées du
plancher suivent un DOCUMENT renommé (ci-dessous, C), la même faute au même endroit.

## B. Ce qui sort, par correction

| registre | correction | entrées | où |
|---|---|---:|---|
| textes_dessins | K1.5 | 948 | garde-corps 860, sa note des cas 88 (« M# », « y », cotes et noms de la vue en plan) |
| sans_taux_valeurs | K2.6 | 3 502 | cornière 1 382, plancher 640, assemblages 504, garde-corps 504 + 84, fondations de grue 283, SAF 105 (repères internes) |
| sans_taux_valeurs | K2.5 (étiquetées « en attente de Q2 ») | 1 209 | assemblages 1 186, cornière 23 (rapports Ed/Rd écrits en décimal) |
| sans_taux_valeurs | K2.2 | 31 | assemblages (le mot « taux ») |
| point_decimal_notes | K4.7 | 4 864 | garde-corps 3 870 + 594, choix de profilé 400 (désignations au point) |
| point_decimal_notes | K4.3 | 545 | fondations de grue |
| point_decimal_notes | K4.6 | 320 | SAF (sommets des châssis) |
| point_decimal_notes | hors plan | 65 | Section quelconque 64 (arêtes « 1.1 », reliquat 2), choix de profilé 1 (« § 6.1(1) », C19) |

Par part : P8 3 126, P9 6 000 (948 + 588 + 4 464), P10 1 893 (1 028 + 865), P11 465 ; total 11 484 entrées.

## C. Les documents

- 2 848 documents attendus à la fin de l'étape 3, 2 860 rendus.
- **714 renommés**, aucun perdu. Un document est nommé par l'empreinte de ses entrées : l'étape a ajouté un champ aux
  vérifications des assemblages (`ed_saisi`, l'Ed que le moteur nomme saisi : 694 documents) et retiré ses repères du texte
  du gabarit de l'hourdis (20 documents du plancher). Appariés un à un par la ligne d'appel de leur suite (la même suite, le
  même appel, le même rang), numéros de ligne traduits par le diff de la suite.
- **12 nés** de cas nouveaux : la note du bois aux saisies hors du rond (1), la fondation FGE-05 (1), le choix de profilé —
  les réserves R9 (8) et l'Ed saisi tel que saisi, R10 (2).
- 27 refus, les mêmes.

## D. Les registres après l'outil (ce qui reste pour l'étape 5)

| textes_dessins | entrées | ce que c'est |
|---|---:|---|
| cornière K1.2 | 148 | étiquettes du dessin des sections l'une sur l'autre (cinquante cas, avec et sans les taux) |
| garde-corps, hors plan | 90 + 3 | un seul lieu : l'indice z de f_z sous la barre du radical de la ligne suivante, bloc SOUDURE |
| assemblages K1.4 | 14 | « T = 25 kN » sur « m = 56 », « AN », « 8×Ø22 » (trois cas, avec et sans les taux) |
| plancher, hors plan | 8 | étiquettes de la vue en plan sous une charge |
| dalle, hors plan | 7 | les deux lignes d'une étiquette d'armatures qui se touchent |
| SAF, hors plan | 2 | « BX1 », « BY2 » d'un contour à trois sommets |
| total | 272 | |

`coupures_notes`, `sans_taux_valeurs`, `point_decimal_notes` : 0 entrée. Une garde au registre vide rougit à la première
faute, quel que soit son nom.

## E. Les motifs nouveaux des juges, mesurés au corpus complet avant d'entrer

| motif | première mesure (2f73902e8783ebc2) | au code final | sort |
|---|---|---|---|
| une relation que ses nombres contredisent (notes et écran) | 36 lieux : « 35 mm < 2d » lu « 35 < 2 » (la règle, corrigée : un nombre collé à une lettre est un coefficient) | 0 lieu | entre |
| une valeur d'un langage (« None », « nan »…) | 0 | 0 lieu | entre |
| « module » au sens de l'outil, toute casse | 0 | 0 lieu | entre (notes) |
| une cellule de classeur dans la prose | 988 lieux : les nuances « (S355) » et la publication du SCI « (P358, S355) » (exclusions nommées) | 0 lieu | entre (notes) |
| signe moins au trait d'union | 2 lieux, l'étalon figé du kit (« d_u = 40 - 6,0 ») ; à l'écran, 45 lieux (assemblages, sol) | les 2 mêmes lieux ; 55 de plus à la définition littérale, tous des identifiants (« ECH-12 », « liebherr-132hc-… ») | n'entre pas : étape 5 |
| « texte hors de sa case » | pas mesurable : le relevé ne déclare qu'une zone par cartouche, pas ses cases | — | étape 5 |

Mutations (copie détachée, corpus partiel) : le texte fautif remis à sa source, la garde rougit — « module » 64 fautes,
cellule 64, relation à l'envers 192, « None » 48, cotes au point (K4.3) 183 ; « attention » sans les taux 4 ; la règle des
relations et celle des cellules rendues fautives : leurs cas rougissent.

## F. Les gardes au corpus complet, au code final

Jouées dans la batterie ciblée de toute l'étape (base cd0250f, les quatre gardes des notes comprises), le site reconstruit
avant, deux suites à la fois : **87 suites jouées, 87 vertes, 8 072 contrôles, 0 échec, 2 811 s** ; 163 autres n'avaient rien
de changé dans ce qu'elles lisent depuis leur dernier vert, obtenu pendant l'étape ou avant elle.

| garde | contrôles | durée | verdict |
|---|---:|---:|---|
| coupures_notes | 46 | 27 s | verte |
| textes_dessins | 13 | 45 s | verte |
| sans_taux_valeurs | 103 | 58 s | verte |
| point_decimal_notes | 85 | 14 s | verte |
| point_decimal (complète) | 75 | 366 s | verte |
| saisies_relues (complète) | 37 | 578 s | verte |
| formats_lus | 43 | 12 s | verte |
| notation_fleche | 11 | 18 s | verte |
| grilles | 78 | 52 s | verte |
| barre_extremes | 20 | 75 s | verte |

Les cliquets et les gardes nés avec l'étape, verts : désignations au point par module (21 contrôles ; tous les modules à 0,
sauf les menus des assemblages, 4 428, à l'étape 5), découpes de texte `DECOUPES` (11), relations écrites et colonnes des
tableaux (29 contrôles ; 84 tableaux, 17 modules, aucune case décalée), repères internes de sept écrans (7) ; la liste
`PAS_ENCORE_PAR_LA_FORME` du juge des notes sans les taux est vide.

## Ce que cette mesure ne dit pas

- Les registres du MOTEUR ne bougent pas : la fusion de l'étape (dac80da) les a rétrécis une fois — `point_decimal` 0,
  `notation_fleche` 0, `grilles` 0, `barre_extremes` 0, `saisies_relues` 5, `formats_lus` 191 (467 lieux du code). Les
  corrections qui les auraient fait rétrécir encore (refus de la Section quelconque, A_s,req des armatures) sont à l'étape 5.
- Le corpus rejoue les suites du dépôt : un état que personne ne fait n'y est pas. Les corpus partiels des parts jugeaient
  les entrées figées de l'étape 3 : ni les 12 documents nés, ni les 714 renommés n'y paraissaient (quatre des nés portaient une
  faute, « CONFORME, ATTENTION » dans une note sans les taux : corrigée à sa source, 74c6e0e).
