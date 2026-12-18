# Identité des fautes et des documents des gardes des notes — mesure du 18/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 3, part P0 : décision
D8 b du chef de lot (17/12/2026) — l'identité des fautes des gardes du point décimal et des notes sans les taux — et
reliquat 7 de l'étape 2 — le nom des documents du corpus des notes.

## Conditions

- **Code** : branche `rs/defauts-classes`, de 54534a8 (fin de l'étape 2) à 4be1902 (registres recréés). Aucun fichier de
  produit n'a changé : seulement `tests/outils_notes/`, la règle unique du point (`tests/outils_gardes/regle_point.py`,
  que la garde du moteur lit aussi), les suites des gardes, les registres des notes.
- **Corpus des notes complet, frais, de ce code** : clés `29a3807d9f117f26` (rendus) et `a910c3f93499a19f` (lectures) ;
  1 667 entrées, 2 866 documents dont 27 refus, `partiel : false` ; sonde 485 s, rendu 398 s, lecture 406 s (deux
  processus), soit 1 294 s, le 18/12/2026 de 00:59 à 01:20.
- **L'ancien juge** : `juge_point.py`, `juge_sans_taux.py` et `regle_point.py` de 54534a8, tirés de git dans des fichiers
  hors du dépôt et chargés comme modules temporaires (l'ancien juge du point lit l'ancienne règle).

## A. Le nom d'un document ne dépend plus du passage

**Cause** (corpus du 16/12 contre celui du 17/12) : 61 entrées changeaient de nom à chaque corpus complet — 58 parce que
leur suite fait écrire la note dans un fichier temporaire tiré au hasard (le chemin entrait dans l'empreinte des
entrées), 3 (`test_assemblages_note`, la note du kit) qui portaient en plus la date du jour, déjà lue « JOUR » par
`sources.neutre`.

**Correction** (`sources.sans_chemin`, appelé par `sonde.relever`) : les paramètres de SORTIE d'un générateur
(`sources.PARAMS_CHEMIN` : `chemin`, `path`, `output_path`, la liste que le rendu lit aussi) valent None dans
l'empreinte, comme au rendu. Deux appels qui ne diffèrent que par leur fichier de sortie sont le même document (la sonde
garde le premier). L'origine (la ligne de la suite, « #k ») compte les appels distincts comme avant, fichier compris :
celle d'un document renommé ne bouge pas, et `--suivre` le retrouve.

**Preuve — deux captures successives** des huit suites en cause (`test_note_a3`, `test_note_garde_corps`,
`test_note_identification`, `test_assemblages_note`, `test_note_plancher`, `test_note_soudures`, `test_soudures_note`,
`test_export_pdf_ndc`), à 00:53 et à 00:56 : 494 entrées chaque fois, les 494 mêmes noms et les mêmes origines, 0 perdue,
0 neuve ; chaque suite a fini avec le code 0.

**Effet sur le corpus de 54534a8** (2 879 documents) : 110 documents perdus, chacun vérifié :

| | documents | |
|---|---:|---|
| renommés | 70 | même origine, même genre, même variante ; même PDF (67), ou PDF qui ne diffère que par la date du jour que la suite écrit elle-même (3, la note du kit) |
| fondus | 40 | un appel qui ne différait d'un autre que par son fichier de sortie : un jumeau au PDF identique reste |
| autres | 0 | |

70 documents neufs (exactement les successeurs), 27 refus inchangés : 2 879 → 2 839 documents.

## B. L'identité d'une faute

Une faute par NOMBRE fautif (point) ou par VALEUR fautive (notes sans les taux), identifiée par (document, motif,
contexte) : le **contexte** de la faute dans le **texte entier** auquel elle appartient (`tests/outils_notes/texte_entier.py`
: les lignes d'un repli recollées — `Doc.wrap`, `riche.envelopper`, `riche.formule_calee`, l'en-tête replié d'un tableau
A3… —, ou le texte posé d'un seul tenant), en mots, chiffres masqués — les mots de la règle unique du point
(`regle_point.mots_autour` et `identite`, que la garde du point du moteur lit aussi : une règle, une source). La ligne
lue reste ce qui est JUGÉ ; elle n'est plus l'identité. Exemple (plancher) :

- avant : « = #.# et γQ = #.# (P-#, tranché par le bureau le #/#/#). Quand elle est une valeur ADMISSIBLE » — la ligne
  lue, une entrée pour ses deux nombres, qui changeait dès qu'un repli déplaçait un mot ;
- après : « M_Rd, avec γG = ⟦#.#⟧ et γQ = » et « #.# et γQ = ⟦#.#⟧ (P-#, tranché par » — une entrée par nombre, la même
  quelle que soit la largeur du repli.

D'où vient le texte entier de chaque faute (corpus complet) :

| | repli posé en texte | ligne riche | texte posé | repère coupé | ligne lue |
|---|---:|---:|---:|---:|---:|
| point | 225 | 4 800 | 841 | — | 0 |
| notes sans les taux | 3 189 | 879 | 1 799 | 96 | 0 |

## C. Preuve d'équivalence (même corpus complet frais)

| | ancien juge | nouveau juge | égal |
|---|---|---|---|
| point : (document, nombre fautif tel qu'écrit) | 5 866 nombres (3 906 lignes fautives) | 5 866 | oui, multiensemble identique |
| notes sans les taux : (document, valeur telle qu'écrite) | 5 963 valeurs (5 454 fautes : une par ligne et par motif) | 5 963 | oui, et (document, motif, valeur) aussi |

Pour les notes sans les taux, l'ancien juge ne rendait qu'une faute par ligne et par motif : ses valeurs sont celles de
l'ancien critère (ses expressions et ses fonctions, appliquées à chaque valeur) ; ramené à une faute par ligne et par
motif, ce critère redonne l'ancien juge exactement, document par document.

**Ce qui change d'étiquette** (rien d'autre) :
- point — 66 corrections, K4.4 → K4.7 (garde-corps) : les deux nombres d'une désignation coupée par la fin de ligne
  (« … le plus léger qui tient : CHS ⏎ 48.3x2.5 (η 91 %) ») ; l'ancien juge donnait K4.7 à une LIGNE qui portait
  « CHS 48.3x », et la ligne lue n'avait plus « CHS ». Un nombre pris dans une désignation est K4.7, la règle unique le
  dit. Aucun motif ne change.
- notes sans les taux — les 96 repères coupés par la fin de ligne portent le motif de leur repère, sans « (coupé par la
  fin de ligne) » : coupé ou non, c'est la même faute au même endroit de son texte entier.

## D. Registres recréés et suivis

Retirés par 66ad6c3, recréés par l'outil (`ecrire_registres.py --premiere-fois`) sur le corpus complet par 4be1902 —
« le registre ne grandit pas » compte depuis ce commit.

| point_decimal_notes | avant (lignes) | après (nombres) |
|---|---:|---:|
| K4.7 | 3 318 | 4 864 |
| K4.3 | 387 | 545 |
| K4.6 | 64 | 320 |
| hors plan | 65 | 65 |
| K4.2 | 27 | 54 |
| K4.1 | 12 | 18 |
| K4.4 | 33 | 0 |
| total | 3 906 | 5 866 (1 003 identités distinctes, 425 documents) |

| sans_taux_valeurs | avant (lignes) | après (valeurs) |
|---|---:|---:|
| K2.6 | 3 146 | 3 556 |
| en attente de Q2 | 2 247 | 2 345 |
| K2.2 | 31 | 31 |
| K2.4 | 22 | 22 |
| K2.1 | 8 | 9 |
| total | 5 454 | 5 963 (1 257 documents) |

Les deux autres registres et la liste des documents ne sont que suivis : `coupures_notes` 404 entrées suivies vers leur
document renommé, 172 retirées (celles des documents fondus ; chacune se lit dans son jumeau), 5 301 → 5 129 ;
`textes_dessins` 81 suivies, 18 retirées, 1 440 → 1 422 ; `corpus_notes.json` 2 879 → 2 839. Vérifié : le registre suivi
est celui de 54534a8 aux seuls noms des renommés près, moins les entrées des fondus.

## E. Mutations

Copie détachée de 4be1902, corpus partiel tiré des entrées de ce corpus complet (filtre
`^test_note_garde_corps:|^test_note_plancher:|^test_note_profil:profil:` : 141 entrées, 215 documents), un cache par
mutation. Sans mutation, les quatre gardes sont vertes sur ce corpus partiel.

| mutation | point décimal | notes sans les taux | coupures |
|---|---|---|---|
| (i) `Doc.wrap` et `riche.envelopper` replient à 80 % de la largeur (195 documents rendus, 20 refusés) | 0 faute nouvelle (529 nombres) ; 1 « à retirer » | 0 faute nouvelle (1 077 valeurs) ; 10 « à retirer » | ROUGE (fautes nouvelles et disparues) |
| (ii) un nombre au point ajouté au texte déjà fautif de la méthode du plancher | ROUGE : 21 nombres nouveaux, aucune autre faute renommée | | |
| (iii) l'ancienne identité (la ligne lue) remise, registre d'essai écrit à 100 %, puis (i) | à 100 % : registre vert, les deux contrôles de l'identité ROUGES ; à 80 % : ROUGE, fautes nouvelles et disparues | | |
| la ligne lue reprise pour identité, sans corpus | ROUGE (le document d'essai à deux largeurs) | | |

Sur les 195 documents rendus aux deux largeurs : l'identité par le texte entier ne renomme AUCUNE faute ; la ligne lue
prise pour identité en renommerait 106 (point) et 504 (notes sans les taux).

**Les « à retirer » de (i) ne sont pas des renommages** : ce sont des fautes que le repli à 80 % ne fait plus JUGER,
parce que ce que les juges jugent lit encore la LIGNE (inchangé ici, par décision : « ce qui est jugé ne change pas ») —
le renvoi « 6.1(1) » que sa norme rejoint sur la même ligne (la règle l'excuse), 6 taux écrits en décimal que le « × »
qui les multiplie rejoint (`facteur` lit la ligne), 4 repères d'un texte du garde-corps qui sort de son cadre à 80 % et
n'est plus visible.

## Ce que cette mesure ne dit pas

- Une **limite connue** du juge des notes sans les taux (mesurée ici, non corrigée : ce qui est jugé ne change pas) : un
  repère coupé par la fin de ligne est lu sur CHAQUE repli du relevé, posé ou non. La note SAF replie douze fois le même
  paragraphe pour le mesurer : 8 repères y comptent 12 fois chacun (96 entrées). Un repli qui ne les couperait plus en
  ferait « disparaître » 11 sur 12.
- 33 documents du corpus écrivent la date du jour que leur suite leur passe (« Note de calcul · 18/12/2026 ») : leur NOM
  ne change plus, leur PDF ne diffère que par cette date ; les gardes masquent les chiffres et le cartouche.
- La mesure ne dit rien des autres gardes que celles des notes, ni de l'écran.
