# Migration, étape 5 : ce qui est écrit plusieurs fois ne l'est plus qu'une — le plan

Plan écrit le 29/12/2026, pendant le contrôle de la dernière livraison de l'étape 4 (`MIGRATION_ETAPE_4.md`). Il dit ce
que l'étape 5 retire, dans quel ordre, et comment on PROUVE que rien d'autre ne change. C'est un plan : il se corrige en
cours de route, et chaque livraison laisse sa mesure datée dans `mesures/`.

## 1. Ce que le propriétaire a demandé (25 et 26/12/2026)

- « Quand il y a des doublons […] que tout soit bien organisé, […] qu'il n'y ait pas de doublons. »
- « Quand on fait les notes de calcul pour une dalle pré-dalle, parfois on a peut-être 2 fois des lignes de code qui
  sont quasi identiques. Il faudrait vraiment optimiser. »
- « Il faudrait optimiser un max pour avoir 2 fois, 3 fois, 4 fois moins [de] lignes de code, mais que tout reste
  identique. Je ne sais pas si c'est possible. »
- « Moi, mon but, c'était aussi d'avoir le moins de lignes possible dans mes codes GitHub. […] Quand je te demanderai
  le nombre de lignes de code qu'on a, on mettra les lignes de code de test à part. »

## 2. Le constat, mesuré

Relevés du 29/12/2026 sur le commit `eb5a2c1c` (la livraison 4-B), code du site seul : 637 fichiers, 160 175
lignes, les tests à part. Les outils et leurs sorties sont décrits dans la mesure datée de la première livraison.

**Les copies.** Un bloc compte comme copie quand au moins 6 lignes de code se suivent à l'identique à deux endroits
(espaces et commentaires mis à part).

| | lignes dans au moins une copie | part du site | plafond retirable |
|---|---|---|---|
| copies exactes | 8 557 | 5,3 % | 5 267 |
| copies à un nom près | 9 768 | 6,1 % | 6 047 |

Le plafond suppose qu'on garde UN exemplaire de chaque bloc et qu'on retire tous les autres, sans une ligne d'import
ni de paramètre : c'est une borne haute, pas une promesse.

| module | lignes en copie | part du module | plafond |
|---|---|---|---|
| Assemblages | 6 589 | 23,3 % | 4 236 |
| Dalles et prédalles | 614 | 12,4 % | 307 |
| Poutres BA | 226 | 5,7 % | 113 |
| Code commun | 175 | 0,6 % | 94 |
| Soudures | 151 | 1,1 % | 84 |
| Choix de profilé | 135 | 1,2 % | 75 |
| les seize autres modules | 667 | | 361 |

(La somme des plafonds par module, 5 270, dépasse le total de 3 lignes : une copie entre deux modules se garde une
fois, pas une fois par module.)

**Les fonctions entières.** 74 groupes de fonctions de même nom et de même corps (au moins 4 lignes de code) : 236
copies, 1 216 lignes retirables, dont 905 dans les assemblages. Ce sont les fusions les plus sûres : la preuve se
fait sur l'arbre de syntaxe, sans jugement.

**Ce que cela dit.** Le code du site n'est pas fait de copies : environ 94 % de ses lignes n'existent qu'une fois. L'étape 5
retirera quelques milliers de lignes, pas la moitié du code. Les trois quarts du gain sont dans UN module, les
assemblages : huit configurations écrites l'une après l'autre sur le même modèle.

**Ce que le site n'atteint pas.** Un relevé par l'arbre de syntaxe (prudent : il garde en cas de doute) compte, dans
les fichiers que le site expédie, 295 définitions de premier niveau que le site n'atteint pas : 1 532 lignes, dont 354
lues par rien, 1 168 par des tests seulement (dont 392 dans les bancs de validation des assemblages, à ranger à
l'étape 6) et 10 par un outil. S'y ajoutent deux mises en page entières de notes PDF que le site n'imprime plus. Ce
relevé les tient pour atteintes (la méthode d'une classe atteinte, un nom importé au niveau d'un module) : elles ont
été trouvées en relisant ce que la note A3 et la planche du kit appellent vraiment.

**Ce que le site ne démarre jamais.** Le relevé à l'exécution — rejouer par le routeur tout ce que le site sait faire
et noter les fonctions qui n'ont jamais démarré — n'est pas fait le 29/12/2026 : son outil est écrit, il attend que la
machine soit libre. Il dira des candidats pour la suite (§ 5).

## 3. Deux leviers, dans cet ordre

**D'abord retirer ce que le site n'atteint plus.** Fusionner deux copies d'un code mort, c'est travailler pour rien.
Les relevés (§ 2) ne donnent que des CANDIDATS : une définition non atteinte est relue (un chargement par nom, une
branche que les parcours n'ont pas prise ne sont pas du code mort), puis retirée avec les contrôles qui ne tenaient
qu'elle — ou ces contrôles sont repointés vers ce que le site fait vraiment.

**Ensuite réunir ce qui est écrit plusieurs fois.** La règle : les DONNÉES restent chez chacun (la table des
vérifications d'un assemblage, ses libellés, ses défauts), la LOGIQUE s'écrit une fois. Une fonction recopiée à
l'identique se remplace par un import ; une fonction recopiée à un détail près reçoit ce détail en paramètre.

Ce qui n'est PAS réuni : deux textes voisins qui disent deux choses (un libellé, une phrase de note, une table de
défauts) ; deux calculs qui se ressemblent mais ne suivent pas la même clause. Une ressemblance n'est pas un doublon.

## 4. La preuve

- **Le témoin d'identité** (`tests/identite/`, 22 témoins, 62 568 réponses, 4 941 notes PDF au mot et au pixel) est
  rejoué SANS être refait : une fusion ne change aucune réponse. C'est toute la différence avec l'étape 4, où un
  renommage obligeait à traduire le témoin.
- **Les photos figées** (`tests/test_reference_refonte.py`) et **le gel de parité** (`tests/parite_gelee/`) tiennent
  tels quels.
- **La batterie complète, les dix gardes des notes, la comptabilité des noms de contrôles** : un contrôle perdu est
  classé (il tenait un code retiré, ou il a été déplacé avec sa fonction).
- **Le parcours du navigateur**, une fois par mise en ligne.
- **Les lignes** : `outils/taille_du_code.py` avant et après, les tests à part ; et le relevé des copies du § 2, refait
  après chaque livraison — c'est lui qui dit ce qu'il reste.
- **Les versions des modules** changent (un fichier chargé change) : les marques « Vérifié » tombent, elles se
  reposent à la fin de la migration. Aucun calcul ne change.

## 5. Les livraisons

Chaque livraison suit la même porte que celles de l'étape 4 (§ 4). Ce qui est prêt en même temps passe la porte
ensemble : c'est elle qui coûte (trois à quatre heures de machine), pas l'écriture.

### La première livraison (29/12/2026)

Le plan prévoyait six livraisons par sujet. Les relevés ont fait autrement : ce qui était sûr dans chaque sujet est
parti ensemble, sous une seule porte. La mesure : `mesures/2026-12-29_notes_retirees_et_copies.md`.

| pièce | lignes hors tests |
|---|---:|
| les lectures communes des assemblages : entrées, synthèse, notation (trois modules dans `acier/assemblages/`) | −564 |
| la page A4 des notes d'assemblages et l'aiguillage « A3 ou A4 » : le site n'imprime que la note A3 | −1 575 |
| l'ancienne mise en page des notes des poutres et des dalles, la seconde table des treillis | −1 136 |
| le plan des nappes de la prédalle, qui lit celui de la dalle | −119 |
| trois autres copies réunies (la relecture d'une valeur saisie, deux aides de dessin) | −45 |
| les définitions que plus rien ne lit, dans 51 fichiers | −251 |
| **le site : 160 175 → 156 485** | **−3 690** |

### La seconde livraison (29/12/2026)

Le doublon que le propriétaire avait nommé : la note d'une poutre, d'une dalle ou d'une prédalle REFAISAIT le calcul de
chaque section au lieu de lire celui du moteur — et, pour les dalles, comparait ensuite les deux à chaque note. Il n'y
a plus qu'un calcul : la planche que la mise en page reçoit est remplie depuis le résultat du moteur par une table de
noms, sans formule (`api_web/note_poutre.planche`, `api_web/note_dalle.planche`). Partent `modules/export_pdf.py`,
`modules/export_pdf_dalle.py` — le dossier `modules/` n'existe plus — et `api_web/poutre_streamlit.py`, la traduction
vers les clés de l'ancien écran. La mesure : `mesures/2026-12-29_notes_sur_le_calcul_du_moteur.md`.

| pièce | lignes hors tests |
|---|---:|
| le second calcul des poutres et l'entrée de l'ancien écran (`modules/export_pdf.py`) | −394 |
| le second calcul des dalles (`modules/export_pdf_dalle.py`) | −275 |
| la traduction des poutres vers les clés de l'ancien écran (`api_web/poutre_streamlit.py`) | −45 |
| la note des dalles : la traduction et la comparaison partent, la table de noms naît (`api_web/note_dalle.py`) | −72 |
| la note des poutres : la table de noms naît (`api_web/note_poutre.py`) | +6 |
| **le site : 156 485 → 155 705** | **−780** |

La preuve propre à cette livraison, en plus de la porte : 5 200 notes tirées au hasard donnent le même modèle de note
avant et après, 300 d'entre elles le même PDF à l'octet (la mesure, § C).

### Le relevé des copies, refait après les deux livraisons

| | avant (§ 2) | après |
|---|---:|---:|
| lignes dans au moins une copie exacte | 8 557 (5,3 % du site) | 6 331 (4,1 %) |
| … retirables au plafond | 5 267 | 3 749 |
| lignes dans une copie à un nom près | 9 768 (6,1 %) | 7 612 (4,9 %) |
| fonctions entières jumelles : lignes retirables | 1 216 | 692 |
| les dalles et les prédalles : lignes en copie | 614 (12,4 % du module) | 167 (4,1 %) |
| les poutres en béton armé | 226 (5,7 %) | 49 (1,8 %) |
| les assemblages | 6 589 (23,3 %) | 5 005 (19,2 %) |

Les deux modules que le propriétaire avait nommés n'ont presque plus de copies. Quatre lignes en copie sur cinq sont
dans les assemblages ; hors d'eux, aucun module n'en a plus de 200. Le détail par module est dans la mesure de la
seconde livraison, § G.

### Le complément (29/12/2026) — écrit, pas en ligne

Pendant la porte des deux livraisons, les petites aides que les moteurs des assemblages recopiaient l'un de l'autre
ont été réunies, sur la branche `rs/mig5-petites-jumelles` (`2fab2217`). Son périmètre est fermé — rien d'autre n'y
entre — et il passe la porte avec la première livraison de l'étape 6, sans porte de plus.

| pièce | où elle vit maintenant |
|---|---|
| `drow`, `ck`, `bvals` : trois aides que chaque calcul redéfinissait (17 fois, sept moteurs) | `acier/assemblages/moteur_commun.py` |
| `piece` : l'aide que chaque vue d'un dessin redéfinissait (15 fois, neuf fichiers) | le kit des dessins (`_pieces`) |
| `apply_solution` : la recopie d'une proposition, la même sur poutre et sur poteau (trois familles) | `moteur_commun.py` |
| `corniere_inegale` : la même dans les deux écrans des doubles cornières | `entrees_communes.py` |
| `groupe_boulons`, `pb_bs5950` : deux anciennes règles écrites dans un moteur ET dans `mecanique.py` | `mecanique.py` seul |

Les fichiers touchés perdent 216 lignes de code (compte fait sur le commit ; la mesure de l'outil se fait à la
construction du site). La preuve déjà faite : pour chaque fonction réunie, l'arbre syntaxique est égal à celui du texte
gardé ; les sept moteurs rendent les mêmes pinces et les mêmes vérifications ; les 59 parcours d'écran du témoin
d'identité des assemblages (170 réponses) sont identiques ; neuf suites des moteurs sont vertes. Restent, avant toute
mise en ligne : le témoin entier (109 parcours avec notes PDF), la construction, la porte.

### Ce qui reste, et où cela se décide

Les candidats du relevé (§ 2), un par un, avec leur sort :

- **les moteurs jumeaux des assemblages** (poutre–poutre et poutre–poteau, trois familles) : le plus gros reste.
  Mesuré instruction par instruction sur leurs douze grandes fonctions (calcul, prédimensionnement, élévation, plan) :
  1 057 lignes identiques des deux côtés, 81 identiques aux libellés près, 764 propres au côté poutre et 909 propres au
  côté poteau. Un seul moteur pour les deux appuis retirerait environ 1 000 lignes (0,6 % du site), au prix de la
  réécriture de six moteurs de calcul et de six dessins. **Décidé : cela se fait à l'étape 7, famille par famille, AVEC
  la relecture norme par norme** — la relecture lit de toute façon les deux moteurs côte à côte et dit, écart par
  écart, s'il tient à l'appui ou au hasard ; réunir avant de relire, ce serait réunir deux fois. La preuve reste le
  témoin d'identité des assemblages (168 parcours, 3 335 réponses, 601 notes PDF) ;
- **les exemples publiés des assemblages** (neuf `benchmark.py`, dont `run_bench` écrit quatre fois) : l'étape 6, qui
  sépare les exemples que l'écran propose (ils restent) des fonctions de validation (elles rejoignent les tests) ;
- **ce que le site n'atteint pas** : 1 235 lignes après les deux livraisons, dont 115 que rien ne lit et 1 110 que
  seules des suites lisent (522 dans les assemblages, 170 dans la rigidité du sol). À relire à l'audit d'après la
  migration : une fonction que seule une suite lit est parfois une règle gardée exprès (les deux anciennes règles
  ci-dessus) ;
- **les options d'écran et de fabrication** (`options_fabrication` six fois, `options_ecran` cinq fois, 36 lignes) et
  `generer_note` (sept fois, 30 lignes) : elles lisent les constantes et la mémoire de LEUR module ; les réunir
  demande de passer ces constantes en paramètre, pour 66 lignes. Laissées, avec leur raison ;
- **les paires de quatre à six lignes entre modules sans lien** (`_indice`, `_hachures`, `_nd`, `signe`, `_brouillon`…) :
  un import et un couplage de plus coûtent davantage que les lignes qu'ils retirent. Laissées ;
- **dix lignes de la synthèse du pied de poteau**, **le « rendu d'origine » de la planche** (`ndc_pdf/data.py`), la
  constante `POLICE` que chaque fichier de dessin redéfinit : à l'audit d'après la migration.

## 6. Ce qui n'est PAS dans l'étape 5

- Renommer et ranger les dossiers : l'étape 6. (Les deux exemples que ce plan donnait le 29/12/2026, `modules/` et
  `api_web/poutre_streamlit.py`, sont partis avec la seconde livraison.) Y vont aussi les bancs d'essai des
  assemblages (neuf `benchmark.py`, 2 119 lignes), des instruments de test que le site expédie : ils rejoignent les
  tests. Ce n'est pas du code en moins, c'est du code compté à sa place.
- Relire le calcul, norme par norme : l'étape 7. Ici, aucun calcul ne change — un écart du témoin arrête la livraison.
- La partie visible de la charte de l'écran (étape 4) : elle attendait l'accord du propriétaire. *Accord donné le
  29/12/2026 : elle part avec l'étape 6.*

## 7. Journal

- 29/12/2026 — le plan est écrit, pendant le contrôle de la dernière livraison de l'étape 4. Les relevés des copies
  et de ce que le site n'atteint pas sont faits sur `eb5a2c1c`.
- 29/12/2026 — première livraison écrite et gravée sur la branche `rs/mig5-doublons` : `e65eef38` (les lectures
  communes des assemblages), `3f5ffff0` (le reste), `f42e57c3` (le site construit, réuni avec la livraison 4-B). Le
  site passe de 160 175 à 156 485 lignes (−3 690), tests à part. 18 versions de modules sur 20 changent.
- 29/12/2026 — seconde livraison écrite et gravée sur la branche `rs/mig5-notes-moteur`, qui part de la première :
  `24d64557` (les notes des poutres, des dalles et des prédalles lisent le calcul du moteur), `50f1f7f5` (le site
  construit). Le site passe de 156 485 à 155 705 lignes (−780). Sept versions de modules changent encore, toutes parmi
  les 18 de la première livraison.
- 29/12/2026 — la porte de l'étape 5. Première livraison (`f42e57c3`) : 294 suites sur 295 (21 566 contrôles) ; le rouge
  est classé « la suite SUIT » (`test_troncatures`, 9 appels de la page A4 retirée), et le lanceur, tombé pendant la
  passe, est corrigé (`e7354cea`). Les deux livraisons (`6dcba7cc`) : 295 suites sur 295 (21 576 contrôles) ; 146 noms de
  contrôles perdus face à la version en ligne, tous classés dans les deux mesures. Le corpus des notes : 3 320 PDF de même
  nom identiques à l'octet, aucun différent.
- 29/12/2026 — le propriétaire demande de mettre en ligne ce qui est prêt. Le complément, l'étape 6 et la partie visible
  de la charte de l'écran rejoignent l'étape 5 sous UNE porte ; les dix gardes des notes et le navigateur se jouent une
  fois, sur cette tête, et tout va en ligne ensemble : `mesures/2026-12-29_rangement.md`. Les suites : 293 vertes sur 295
  au premier passage, deux qui suivent le rangement (corrigées `980a1c19`, `c428ff1f`). Le navigateur : 94 morceaux verts
  sur 95 ; il TROUVE un débord de 1 px du tableau des armatures sur un écran de 1440 px, dû à la partie visible de la
  charte et corrigé (`691554ea`). Les notes PDF : 3 328, aucune ne change (registre réécrit, `70e47214`) ; les dix gardes
  sont vertes (642 contrôles). Les suites TROUVENT ensuite que le site construit n'avait pas suivi la feuille corrigée :
  il est reconstruit (`350c5528`).
