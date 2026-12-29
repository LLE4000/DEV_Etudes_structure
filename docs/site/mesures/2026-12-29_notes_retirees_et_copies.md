# Étape 5, première livraison : les mises en page retirées et les copies réunies — mesure du 29/12/2026

Mesure datée (elle ne se réécrit pas). L'étape 5 de la migration vers le seul site retire ce qui est écrit plusieurs
fois et ce que le site n'atteint plus (`../MIGRATION_ETAPE_5.md`). Cette première livraison réunit les lectures
communes des assemblages, retire deux anciennes mises en page de notes PDF que le site n'imprimait plus, et les
définitions que plus rien ne lisait. Rien de ce que le site calcule, affiche et imprime ne change : le témoin
d'identité, les photos figées, le corpus des notes et le parcours du navigateur en sont les juges (§ H).

## Conditions

- **Code de départ** : la livraison 4-B, en ligne le 29/12/2026 (commit `e85da148` ; son code est celui de
  `eb5a2c1c`, d'où la branche de l'étape 5 est partie).
- **Code mesuré** : la branche `rs/mig5-doublons` — `e65eef38` (les lectures communes des assemblages), `3f5ffff0`
  (le reste), `f42e57c3` (le site construit, réuni avec 4-B), `253a6970` (le registre des formats lus suit).
- **Règles** : une définition part si AUCUN code que le site, ses outils ou une suite atteignent ne la nomme ; une
  copie se réunit si elle a l'arbre de syntaxe de celle qu'elle va lire. Les DONNÉES restent chez chacun (la table des
  vérifications d'un assemblage, ses libellés, ses défauts) ; la LOGIQUE s'écrit une fois.
- **Machine** : quatre cœurs, Python 3.12.3 ; les suites dans l'environnement sans Streamlit. Relevés du 29/12/2026,
  entre 09 h 45 et 18 h 05 UTC.
- **Les outils de relevé et de preuve sont jetables, hors du dépôt** : cette mesure dit leur méthode.

## A. Ce qui part, pièce par pièce

Lignes de code au sens de `outils/taille_du_code.py` (ni vides, ni commentaires, ni docstrings), tests à part.

| pièce | fichiers | lignes |
|---|---:|---:|
| 1. les lectures communes des assemblages (commit `e65eef38`) | 25 touchés, 3 nés | −564 |
| 2. la page A4 des notes d'assemblages, l'aiguillage « A3 ou A4 » (et les définitions mortes des mêmes fichiers) | 28 | −1 575 |
| 3. l'ancienne mise en page des notes des poutres et des dalles, la seconde table des treillis | 4 | −1 136 |
| 4. le plan des nappes de la prédalle, qui lit celui de la dalle | 2 | −119 |
| 5. trois autres copies réunies | 3 | −45 |
| 6. les définitions que plus rien ne lit, hors des fichiers ci-dessus | 51 | −251 |
| **le site** | | **−3 690** |

**1. Les lectures communes des assemblages.** Huit configurations écrites l'une après l'autre sur le même modèle
recopiaient la lecture de leurs entrées, de leur synthèse et de leurs alertes. Trois modules les portent maintenant,
dans `acier/assemblages/` : `entrees_communes.py` (les constantes, les listes, les prédicats de visibilité, `champ`,
`dimensions_perso`, et `lectures(GROUPES, defaults)`), `synthese_commune.py` (`refs_fusionnees`, `lectures(TABLES,
ELEMENTS, ref_courte)`, `matrice`) et `notation_commune.py` (`premiere_phrase`, `alertes(TITRES_ALERTES)`). Gardent
leur propre écriture, parce qu'elle diffère vraiment : le pied de poteau (sa boucle des champs, son `charger_json`, sa
synthèse) et les doubles cornières (leur « court », leur « ec » à règles, leur ligne d'alerte).

**2. La page A4 des notes d'assemblages.** Le site n'imprime que la note A3 depuis le lot NA3 (en ligne le
14/12/2026) ; `docs/assemblages/ASSEMBLAGES_MOTEUR.md` § 5 nommait ce code mort, « à retirer quand l'A3 aura été validée
en ligne ». Les neuf `<type>/note.py` (les huit types et le calcul manuel de la platine) ne gardent que ce que la note
A3 lit : la classe `Note` (le bandeau et ses crochets), `segments_hypotheses`, `lignes_entete`, la phrase de la
résistance du joint par éclisses, le `PlanPrincipe…`. Partent `generer_note`, les pages, les tableaux,
`lignes_hypotheses` et sept attributs de classe que seule la page A4 lisait (`SCH`, `COL2`, `COL3`, `NORME`, `LEGENDE`,
`NOTATIONS`, `FORM`). L'aiguillage part de `acier/assemblages/note_a3.py` (`TYPES`, `en_a3`), d'`api_web/note_assemblages.py`
(`a3_de`, les deux sous-titres du sommaire A4) et d'`acier/rapport_projet.py` (la garde, le sommaire et le papier A4).
La charte des notes PDF perd les quatre tailles que seule cette page lisait (15 tailles au lieu de 19).

**3. Les notes du béton.** `modules/export_pdf.py` et `modules/export_pdf_dalle.py` perdent leur ancienne mise en page
(les formules vectorielles, la coupe, les blocs, `NoteDoc`, la palette) : plus rien ne l'appelait depuis que ces notes
sont dessinées par la planche du kit (`ndc_pdf`). `modules/treillis.py`, la seconde table des treillis, est supprimé :
la note lit `beton/treillis.py`, comme le moteur ; le jour du retrait, les huit définitions communes aux deux fichiers
avaient le même arbre de syntaxe. La charte perd les deux rôles `BASE` et `BASE_GRAS` (8 rôles au lieu de 10).

**4. Le plan des nappes.** `api_web/dessin_predalle.py` recopiait le plan des nappes d'`api_web/dessin_dalle.py` à deux
détails près : le fond du carré et ce que la légende dit de la pose d'une couche. `_plan` reçoit ces deux détails en
paramètres (`fond`, `pose`) ; la prédalle l'appelle.

**5. Trois autres copies.** `beton/poutre/entree.py` lit dans l'entrée des dalles les cinq fonctions de relecture d'une
valeur saisie (`_cles`, `_lettres`, `_nombre`, `_texte`, `_val`) ; `api_web/dessin_efforts_saf.py` lit `_troncons` dans
`saf/fondation_grue/armatures.py` ; `rdm/section_cotes.py` lit `_arete` et `_p` dans `rdm/section_scene.py`.

**6. Les définitions que plus rien ne lit** — ni le site, ni une suite, ni un outil : des constantes, des fonctions et
des imports dans 51 fichiers, dont treize définitions d'`api_web/soudures.py`, et `propres_ec3` et `MOT_MCR_*` de la
note du choix de profilé (le contrôle BSF-02 de `tests/test_audit_barres.py` lit désormais ce que le moteur dit avoir
retenu). Le relevé qui les a trouvées : § C.

## B. La preuve que ce qui RESTE n'a pas changé

**Unité par unité.** Un outil lit l'arbre de syntaxe de chaque fichier de code modifié, avant et après, et classe
chaque unité — fonction, méthode, constante, en-tête de classe. Pour les 88 fichiers de `3f5ffff0` (87 modifiés, un
supprimé), face à `e65eef38` :

| | unités |
|---|---:|
| identiques : même arbre de syntaxe ET même texte | 2 897 |
| même arbre, texte différent (un commentaire) | 1 |
| même arbre une fois les docstrings ôtées (un texte d'explication corrigé) | 19 |
| **le code change** | **23** |
| nées | 0 |
| parties | 438 |

Par pièce : 191 unités parties dans les fichiers des assemblages, 121 dans les notes du béton, 25 dans les deux
dessins, 8 dans les trois copies réunies, 93 ailleurs.

Les 23 unités dont le code change, relues une à une :

| quoi | unités |
|---|---:|
| l'aiguillage A3/A4 : `generateur` ; `module_note`, `info_recap`, `elements`, `document` ; `papier`, `garde`, `lignes_sommaire`, `ligne_recap_sommaire` | 9 |
| l'en-tête de huit classes `Note`, qui perd les attributs de la page A4 | 8 |
| trois lignes de tailles réduites à la seule encore lue (`S_DATA` deux fois, `ASM_DONNEES`) | 3 |
| `_plan`, dans les deux dessins (la réunion) | 2 |
| la règle « dalle » de `outils/taille_du_code.py`, qui ne nomme plus `modules/treillis.py` | 1 |

Dans l'aiguillage, la branche gardée est celle que tout document prenait : les huit types avaient leur note A3, la
règle `en_a3` rendait toujours vrai. `info_recap` ne calcule plus la cause de géométrie qu'elle n'écrivait que dans
la branche A4.

**Les copies réunies.** Chaque définition retirée au profit d'une autre avait son arbre de syntaxe (docstring et noms
locaux à part), et chaque nom global qu'elle lit désigne la même chose des deux côtés ; deux écritures équivalentes des
lectures communes sont déclarées et argumentées dans le commit `e65eef38`. Pour le plan des nappes, trois égalités
d'arbres : le plan réuni, avec ses valeurs par défaut, est l'ancien plan de la dalle ; l'ancien plan de la prédalle,
son fond et sa pose mis en paramètres, est le plan réuni ; l'appel de la prédalle passe les neuf arguments dans
l'ordre, ce fond et cette pose.

**Aucun nom retiré n'est encore lu.** Relevé par l'arbre de syntaxe sur les 114 fichiers Python modifiés de `3f5ffff0` :
621 noms de premier niveau partis de 88 fichiers, 0 lecture restante dans le dépôt (code, tests, outils) ; les 22
chargements par nom construit (`importlib`) relus à la main ; les sept attributs de classe cherchés dans tout le dépôt.
Pour `e65eef38` : 650 noms relevés dans les 25 modules touchés, aucune donnée changée (`GROUPES`, `CHAMPS`, `UNITE`,
`TABLES`, `COURT`… identiques, code des prédicats compris), 70 noms perdus — tous sans lecteur —, 24 nés.

**Contrôle statique** (`ruff`, règles F) sur les fichiers modifiés : aucune remarque nouvelle ; sept anciennes partent
avec le code retiré.

## C. Le relevé de ce que le site n'atteint pas

Un outil lit l'arbre de syntaxe de tous les fichiers que le site expédie et calcule, en point fixe, les définitions de
premier niveau ATTEINTES depuis trois niveaux de racines : le site (le code de niveau module de chaque fichier expédié,
les définitions décorées, les mots du JavaScript et du HTML) ; puis les outils ; puis les tests. Il pèche par prudence :
un attribut lu sur un objet non résolu, ou un mot d'une chaîne de caractères, atteint TOUTES les définitions de ce nom.
C'est un relevé de pistes : ce qu'il dit non atteint se relit avant de partir.

| | avant (`e65eef38`) | après (`f42e57c3`) |
|---|---:|---:|
| définitions de premier niveau des fichiers du site | 14 647 | 14 413 |
| non atteintes par le site | 295 | 203 |
| leurs lignes de code | 1 532 | 1 272 |
| … lues par rien | 354 | 115 |
| … lues par des tests seulement | 1 168 | 1 147 |
| … lues par un outil | 10 | 10 |

Ce qui reste « lu par rien » après cette livraison, 115 lignes, est relu et classé :

- 86 lignes sont dans les bancs d'essai des assemblages (`benchmark.py` : les tables `SRC` et `NOCOVER`, des noms d'une
  ligne). Ce sont des instruments de test rangés dans le site ; les mêmes fichiers portent 392 des 1 147 lignes lues
  par des tests seulement. Sortir ces neuf fichiers du site (2 119 lignes en tout) est un rangement : l'étape 6.
- 13 lignes sont des constantes de connaissance — une source, une borne, une édition (`FILETAGE_ISO`, `SOURCE_A_S`,
  `FYK_MIN`…) : gardées, elles disent d'où vient un nombre.
- 6 lignes sont trois déclarations `__all__`.
- 10 lignes sont trois fonctions de la synthèse du pied de poteau (deux `titre_table`, `taux_von_mises`) que la page
  A4 était seule à lire. Ce relevé d'après les a trouvées ; elles ne sont pas retirées ici : livraison suivante.

Les 755 autres lignes lues par des tests seulement sont des fonctions du moteur que le site n'appelle pas mais que les
suites vérifient (`sol/`, `rdm/`, les moteurs de la dalle et de la prédalle) : chacune se décide sur pièce — une
fonction de calcul vérifiée et sans appelant est un contrôle à garder ou un code à retirer, pas un automatisme.

## D. Les suites : ce qui lisait la page A4

Classé : **les suites SUIVENT**. Elles décrivaient la page A4 ; chaque contrôle qui la lisait lit désormais la note A3
quand elle porte la même garantie — vérifié en la sondant d'abord —, ou est retiré avec sa raison datée dans la suite.
Une aide nouvelle, `tests/note_a3_lue.py`, rend la note A3 d'un assemblage et la lit page par page.

La comptabilité des noms de contrôles face à la livraison 4-B, sur les 295 suites que la porte joue hors des dix gardes
des notes : 20 986 noms avant, 20 983 après — 133 perdus, 130 nés, dans 21 suites ; 273 suites gardent exactement leurs
noms. (La suite des troncatures, rouge à ce commit, n'est pas dans ce compte : § H.)

| suite | contrôles avant | après | perdus | nés |
|---|---:|---:|---:|---:|
| `test_api_web_eclisses` | 113 | 109 | 16 | 12 |
| `test_assemblages_cloture` | 62 | 62 | 2 | 2 |
| `test_assemblages_kit` | 24 | 24 | 6 | 6 |
| `test_assemblages_note` | 45 | 41 | 21 | 17 |
| `test_audit_barres` | 39 | 39 | 1 | 1 |
| `test_charte_pdf` | 13 | 13 | 1 | 1 |
| `test_dalle_moteur` | 161 | 162 | 3 | 4 |
| `test_doubles_cornieres_poteau_ecran` | 29 | 29 | 10 | 10 |
| `test_gamma_m1_une_valeur` | 16 | 20 | 7 | 11 |
| `test_note_a3` | 111 | 109 | 4 | 2 |
| `test_note_assemblages` | 46 | 46 | 1 | 1 |
| `test_note_dalle` | 72 | 72 | 1 | 1 |
| `test_pied_poteau_ecran` | 22 | 23 | 11 | 12 |
| `test_plat_ame_ecran` | 13 | 13 | 7 | 7 |
| `test_plat_ame_moteur` | 101 | 101 | 1 | 1 |
| `test_plat_ame_poteau_ecran` | 27 | 27 | 10 | 10 |
| `test_plat_ame_poteau_moteur` | 142 | 142 | 1 | 1 |
| `test_platine_about_ecran` | 21 | 22 | 10 | 11 |
| `test_platine_about_poteau_ecran` | 26 | 26 | 10 | 10 |
| `test_platine_manuelle_ecran` | 11 | 11 | 8 | 8 |
| `test_taille_du_code` | 21 | 21 | 2 | 2 |
| **21 suites** | **1115** | **1112** | **133** | **130** |

- **Seize suites lisaient la page A4 des assemblages** (les sept suites « écran », `test_assemblages_note`, `_kit` et
  `_cloture`, `test_api_web_eclisses`, les deux moteurs du plat d'âme, `test_note_assemblages`, `test_note_a3`,
  `test_gamma_m1_une_valeur`) : 125 noms perdus, 121 nés. Le contrôle lit la note A3, et son nom le dit (« note A3 »,
  « chapitre » au lieu de « formule », « réserves de la conclusion ») ; ce que la note A3 n'a pas — la page des efforts
  dans les boulons et son tableau limité à seize lignes, la règle « A3 ou A4 » et sa mutation — part avec sa raison
  datée dans la suite. `test_gamma_m1_une_valeur` gagne quatre contrôles : là où la note A3 n'écrit pas « (ANB) »
  (§ G), il en faut deux, un sur les hypothèses et un sur les limites de la page.
- `test_dalle_moteur` (3 perdus, 4 nés) : les trois contrôles comparaient `beton/treillis.py` à `modules/treillis.py`,
  la seconde table, retirée. La table unique est vérifiée à la main : la section de chaque treillis, l'aire d'un fil,
  les désignations lues, la base et son ordre.
- `test_audit_barres`, `test_charte_pdf`, `test_note_dalle`, `test_taille_du_code` (5 perdus, 5 nés) : le même contrôle,
  dont le nom ne cite plus ce qui est parti (`modules/treillis.py`, les tableaux de la page A4) ou dit que la note lit
  ce que le moteur a retenu (BSF-02).

## E. Le corpus des notes

Le corpus des notes est prouvé UNE fois pour les deux livraisons de l'étape 5, sur leur tête (`6dcba7cc`), face au corpus
de la version en ligne (livraison 4-B). Les documents sont appariés par leur NOM ; l'outil de comparaison est jetable,
hors du dépôt : il lit l'index des deux corpus et compare les PDF octet à octet.

| | version en ligne (4-B) | étape 5 |
|---|---:|---:|
| documents | 3 324 | 3 328 |
| refus | 31 | 31 |

- **3 351 portent le même nom des deux côtés : 3 320 PDF identiques à l'octet, aucun différent ; 31 refus au même texte.**
  Par genre, tels que le corpus les nomme : `assemblages` 1 458, `corniere` 432, `profil` 430, `soudures` 386,
  `garde_corps` 291, `fondation_grue` 72, `dalle` 66, `bois` 47, `cas` 43, `plancher` 38, `poutre` 27, `saf` 11,
  `prix_grues` 9, `sections` 9, `kit` 1.
- 4 documents ne sont plus demandés et 8 le sont de neuf, tous par trois suites repointées :
  - `test_note_a3_relecture` (2 partis, 2 nés) : les deux mêmes PDF, à l'octet, sous un autre nom — le nom d'un document
    porte l'empreinte de sa demande, et elle a changé ;
  - `test_note_assemblages` (4 nés) : la suite demande la note A3 là où elle lisait la page A4 (§ D) ;
  - `test_export_pdf_ndc` (2 partis, 2 nés) : la seconde livraison — les mêmes cas, saisis comme à l'écran du site
    (`2026-12-29_notes_sur_le_calcul_du_moteur.md`, § E et § F).
- La garde qui compte les documents (`tests/test_coupures_notes.py`) a rougi sur ces 4 documents attendus et partis (3 324
  attendus, 3 328 rendus ; 47 contrôles verts, 1 rouge) : classé « la suite SUIT » par cette preuve. Le registre des
  documents attendus est réécrit par son outil sur la tête qui va en ligne (`2026-12-29_rangement.md`, § D).

## F. Les lignes, et les versions

| (`outils/taille_du_code.py`) | 4-B | après | écart |
|---|---:|---:|---:|
| le site | 160 175 | 156 485 | −3 690 |
| les outils (hors site) | 16 470 | 16 470 | 0 |
| **hors tests** | **176 645** | **172 955** | **−3 690** |
| les tests, à part | 149 187 | 149 232 | +45 |

Par module, pour ceux qui perdent plus de dix lignes :

| module | 4-B | après | écart |
|---|---:|---:|---:|
| Assemblages métalliques | 28 262 | 26 123 | −2 139 |
| Poutres béton armé | 3 970 | 3 172 | −798 |
| Dalles et prédalles | 4 964 | 4 459 | −505 |
| Soudures | 14 217 | 14 115 | −102 |
| Choix de profilé | 11 643 | 11 590 | −53 |
| Générateur SAF | 7 136 | 7 116 | −20 |
| Code commun (écran, note PDF, construction) | 28 768 | 28 754 | −14 |
| douze autres modules, de 1 à 9 lignes chacun | | | −59 |
| la maturité du béton, le tableau des armatures, les données béton | | | 0 |

Les assemblages passent de 147 à 150 fichiers (les trois modules communs), les dalles de 19 à 18 (la seconde table des
treillis).

Depuis le départ de la migration (mesure du 27/12/2026 : 201 640 lignes hors tests, 157 268 de tests), le code hors
tests a perdu 28 685 lignes (14,2 %).

**Ce que le navigateur télécharge.** Le paquet des notes PDF (`site/web/moteur/note.zip`) passe de 160 à 142 fichiers
et de 2 497 702 à 2 276 627 octets (−8,9 %) : avec l'ancienne mise en page des notes du béton partent `modules/treillis.py`
et dix-sept fichiers de la bibliothèque PDF (`reportlab/platypus`, huit fichiers de `reportlab/lib`) qu'elle seule
faisait charger. Plus aucun code du dépôt, hors des outils de test, ne les lit ; et aucun fichier resté dans le paquet
construit ne les lit non plus, import différé compris (cherché dans le paquet lui-même). Le paquet du moteur
(`moteur.zip`) gagne les trois modules communs des assemblages (487 → 490 fichiers) et perd 16 503 octets
(3 878 416 → 3 861 913).

**Les versions.** 18 versions de modules sur 20 changent (toutes sauf la maturité du béton et le tableau des
armatures) : les définitions retirées étaient réparties dans tout le code, et la version d'un module est l'empreinte
des fichiers qu'il charge. Une marque « Vérifié » posée sur une de ces versions tombe ; elles se reposent à la fin de
la migration. Aucun calcul ne change (§ H).

## G. Ce que la relecture a trouvé, et qui n'est PAS touché ici

En repointant les contrôles de la page A4 vers la note A3, la relecture a relevé ce que l'ancienne page écrivait et que
la note A3 — celle que le site imprime depuis le 14/12/2026 — n'écrit pas, ou écrit autrement. Rien de cela ne change
avec cette livraison ; ce sont des constats pour la relecture norme par norme (étape 7) et pour le bureau :

- la note A3 n'écrit plus l'ORIGINE « ANB » de γM0 (platines d'about, doubles cornières sur poteau, pied de poteau en
  calcul manuel) : elle écrit sa valeur, dans les limites ;
- les notes A3 du pied de poteau écrivent « répartition élastique » dans leurs lignes de développement — la formule
  avait été retirée des notes A4 le 21/09/2026 ;
- la note A3 du pied de poteau n'a pas le dessin du domaine (Mx, My) ; sa note complète ne nomme plus la rangée
  tendue ; sous le critère élastique, sa note manuelle ne donne plus FT,Rd « (plastique, information) » ; la
  troisième ligne de ses hypothèses se réduit à « γc 1,50 · γMc 1,50. » ;
- du code vivant porte des branches que la note A3 ne prend jamais : les boucles d'alertes des `bandeau`, que la note
  A3 vide avant de les appeler ; les valeurs par défaut des crochets qu'elle remplace (`DECIMALES_ELEMENTS`, `taux`,
  `texte_libre`, `papier`) ; la mention « (ANB) » de γM0 et la parenthèse « (Iw/I = …) », toujours ôtées par la suite du
  traitement ; le repli `PIECES_A_LA_LIGNE`, sans doute inatteignable à la largeur de l'A3 ;
- des noms de code disent encore « A4 » pour ce qui est le bandeau commun (`a4`, `texte_a4`, `SOUS_RESERVE_A4`), et une
  cinquantaine de commentaires de quelque trente fichiers racontent l'ancienne page : le rangement est l'étape 6.

## H. La porte

- **La porte de cette livraison** (les suites, sur `f42e57c3`) : 294 suites vertes sur 295, 21 566 contrôles. Un rouge,
  classé « la suite SUIT » : `tests/test_troncatures.py` nommait 9 appels de la page A4 retirée ; sa liste rétrécit
  (`6dcba7cc`). Le lanceur est tombé pendant la passe sur un octet illisible ; il est corrigé, et sa suite le fige
  (`e7354cea`, § 14 de `tests/test_lancer_tests.py`).
- **Comptabilité des noms de contrôles**, face à la version en ligne : 20 986 noms avant, 20 983 après ; 133 perdus, tous
  classés au § D ; 273 suites gardent leurs noms.
- **Les notes PDF** : § E.
- **Les dix gardes des notes, le registre du corpus et le navigateur** se jouent une fois, sur la tête qui va en ligne —
  l'étape 5, son complément, l'étape 6 et la partie visible de la charte de l'écran : `2026-12-29_rangement.md`, § D.
