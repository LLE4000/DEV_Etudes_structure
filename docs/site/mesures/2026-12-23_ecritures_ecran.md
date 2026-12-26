# Lot DH, étape 5, E3 — les écritures de l'écran, avant et après (mesure du 23/12/2026)

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Part E3 de l'étape 5 : ce que l'œil lit à
l'écran des vingt modules et des bibliothèques (décisions du bureau du 23/12/2026). Chaque correction est faite à sa source.

## Conditions

- **Avant** : db5bd3f (la tête de l'étape 5). **Après** : la branche `rs/dh5-e3`, au commit qui verse ce fichier.
- **Lecture** : chaque pas des 348 cas de référence et chaque rubrique des bibliothèques, rejoués par le routeur — 1 255 réponses,
  226 Mo de HTML et de SVG. Les mêmes règles lisent les deux états (`tests/outils_gardes/regle_grandeur.py`), exceptions nommées ôtées.
- Python 3.12, sans navigateur : ce que le routeur rend. Ce que l'œil voit aux trois formats est jugé par le harnais.

## Les cinq règles de `tests/test_ecritures_ecran.py`

| règle | avant | après |
|---|---:|---:|
| une grandeur écrite de deux façons sur son écran | 145 grandeurs, 923 lieux | 0 |
| un symbole sans son indice, ou avec son tiret bas ; « kNm » | 233 symboles, 15 447 lieux | 0 |
| un résultat aux décimales d'une saisie | 39 valeurs, 257 lieux | 0 |
| un nombre de quatre chiffres au moins sans l'espace de ses milliers | 1 719 écritures, 16 320 lieux | 0 |
| les arguments d'un min() ou d'un max() séparés par une virgule | 80 écritures, 3 042 lieux | 0 |

« Après » : hors quinze écritures qu'une autre part de l'étape corrige (les dessins, la note du garde-corps), nommées dans la garde
(`EN_ATTENTE`) ; la réunion des parts vide cette liste.

Où elles étaient (avant) :
- grandeurs doubles : assemblages 51 (« V_Ed 125 » dans le champ, « 125,0 » dans la bande ; « h_c » et « hc » ; « kNm » et « kN·m »),
  catalogue 35 (« h = 80 » sur le dessin, « 80,0 » dans la fiche), bois 24 (« L 4 m », « L 4,00 m »), taux 7, flambement 5, profil 5,
  soudures 5, poutre 4, plancher 2, garde-corps 2, sol 2, cornière 1 (R et H, 53 lieux de plus, attendent les dessins de la note), dalle 1 ;
- symboles : assemblages 127 (« VEd », « fub/γM2 », « Mj,Rd » : la règle d'avant ne s'appliquait pas aux phrases, et prenait des mots
  français pour des symboles, « assemblage l_ong »), bibliothèque Béton 45 (« calculée · α_cc · f_ck / γ_c »), cornière 12, catalogue 10,
  soudures 10, bibliothèque Acier 7, plancher 5, sol 3, et un ou deux dans huit autres écrans ;
- milliers : assemblages 3 618 lieux (« 22300 mm² », « 11144,5 MPa »), fondations de grue 3 435 (« 0,1708 × 1200 × 12,96 »), choix de
  profilé 3 095, cornière 2 489 (« 1,995 × 10⁶ / 11250 »), dalle 2 266 (« 0,04 × 1000 × 200 = 8 000 mm² »), garde-corps 1 014, taux 185,
  et de 2 à 64 dans neuf autres écrans ;
- résultats : taux 25 (« L = n·l = 33 × 1,72 = 56,760 m »), âge 11 (« t = 12,192 j »), assemblages 2 (« M_pl,1 = 10,7972 kNm »),
  armatures 1 (« 18,964 kg/m ») ;
- virgules : fondations de grue 1 860 lieux (« max(1 017 − 24,5 × 0,45 − 1 004, 515,29 − … » se lisait « 1 004,515 »), garde-corps 664,
  assemblages 466, soudures 52 ; les seize autres écrans et les notes A3 écrivaient déjà « max(a ; b) ».

## Aucun calcul ne change

Chaque réponse d'avant (code db5bd3f) relue à côté de celle d'après : même état, même taux, même niveau, partout. Et chaque NOMBRE écrit avant
se retrouve après, le même, ou le même à l'arrondi de la plus courte des deux écritures. Ce qui a disparu s'explique un par un : une date et un
chemin de fichier retirés d'une phrase, « min » et « max » d'une température constante, la légende de la vue « Section » du catalogue.

| écran | nombres lus | écrits autrement, à la même valeur |
|---|---:|---:|
| âge, armatures, bois, données béton, enrobage, taux d'armature | 225 886 | 4 527 |
| assemblages | 171 001 | 5 444 |
| fondations de grue | 161 569 | 0 |
| choix de profilé | 113 023 | 868 |
| catalogue des profilés | 99 449 | 118 |
| générateur SAF | 97 156 | 0 |
| dalles et prédalles | 69 584 | 828 |
| cornière | 54 749 | 2 397 |
| rigidité du sol | 46 814 | 516 |
| poutre béton | 35 116 | 387 |
| charges sur plancher | 26 511 | 362 |
| garde-corps | 25 211 | 1 019 |
| prix des grues | 14 636 | 0 |
| soudures | 7 477 | 186 |
| bibliothèques | 7 419 | 10 |
| flambement | 7 287 | 120 |
| **ensemble** | **1 162 888** | **16 782** |

(Un nombre dont seuls les milliers se séparent compte comme inchangé.)

## Les repères internes à l'écran (`tests/test_reperes_ecrans.py`)

La garde lisait sept modules, à leur état final ; elle lit les vingt modules et les bibliothèques, à chaque pas, avec les motifs des notes.
Lus avant : cornière 3 486 lieux (les cellules du classeur au milieu des formules), bois 1 010 (« Non couvert par ce module »), dalle 244,
âge 207, enrobage 120, choix de profilé 111, catalogue 99, données béton 96, plancher 46, soudures 26, armatures 22, bibliothèques 20,
taux 3. Après : 0, avec trois motifs de plus : « le moteur », le nom d'un fichier du dépôt, un texte de Python dans un refus (un PDF choisi pour un
fichier JSON répondait « Expecting value: line 1 column 1 »).

## Le signe « − » et les refus

- « -200 mm », « -37,1 mm » au trait d'union : assemblages 63 lieux, catalogue 2, sol 1, une bibliothèque → 0.
- « 0,500000 m ≥ 0,50 m » (SAF, un châssis tourné de 90° : le bruit d'un calcul) → « 0,500 m ≥ 0,50 m ».
- Les désignations brutes des menus des assemblages (« L90x90x10 ») : 4 428 → 0 (le cliquet descend).
- Les refus, provoqués champ par champ (24/12/2026) : 12 345 678,9 et son opposée, un exposant, un texte, tapés dans chaque champ de nombre de douze
  écrans (âge, armatures, bois, catalogue, choix de profilé, dalle, enrobage, flambement, poutre, sol, soudures, taux) — 141 champs, 530 saisies,
  311 messages lus. Vus, et corrigés : bois « (reçu : 1,23457e+07) », et « (reçu : 30) » pour 30,0000001 refusé ; enrobage « reçu 7000000000 mm » ;
  âge « 12345678,9 dépasse le maximum 60 ». Après : 0. (Un texte cité entre « » l'est tel que tapé.)

## Les bibliothèques hors de leur page d'arrivée (24/12/2026)

La garde ne lisait que la page d'arrivée de chaque rubrique (13 écrans). Vingt et un états de plus — des saisies au-delà de mille, à virgule, négatives,
chaque élément au feu — en ont montré d'autres, sur les mêmes règles :

| bibliothèque | avant | après |
|---|---|---:|
| Béton (barres, enrobages et feu, hourdis) | « N_Ed,fi / N_Rd », « M_0Ed,fi », « e_max », « A_s < 0,04·A_c » sans indices ; « b = 1250 mm » à côté de « 1 250 mm » ; « M_Ed = 1250 kN·m » | 0 |
| Acier (profilés, boulons, barres filetées) | « 1000 ≤ I_y ≤ 20000,5 cm⁴ » ; « F_v,Ed / F_v,Rd = 1250 / 60,29 » ; « 0,7 × 800 × 157 / 1000 » | 0 |
| Autres (poutres, plaques) | « E 35000 MPa » dans le champ, « 35 000 MPa » dans la feuille ; « L 6 m » et « 6,00 m » ; « I = 83 560,0 cm⁴ » pour 83 560 saisi ; « L = L2 » | 0 |

Et un champ des bibliothèques n'avait que deux décimales : 6,005 gardé se montrait « 6,01 ». Les champs ont maintenant l'écrivain de ceux des modules
(`commun.valeur_champ`) ; dans chaque champ de nombre de la page (36), « −20,5 » et « 1234567,5 » : 72 saisies, 0 faute.

## Les registres du moteur

Aucune entrée neuve. « À retirer », par l'outil, à la réunion des parts :
- `saisies_relues` : 5 entrées sur 5 (7 occurrences) — l'acier requis de l'armature s'écrit tel que tapé ; les quatre autres (la SAF, la note du
  garde-corps) sont nommées une à une dans la garde ;
- `formats_lus` : 93 entrées sur 191 (467 lieux avant), disparues ou diminuées ;
- le cliquet des désignations brutes : 4 428 → 0.

## Les mutations

Jouées en mémoire (la fonction corrigée rendue à sa forme d'avant dans le seul processus du contrôle ; aucun fichier n'est touché), un écran
chacune. Sans la mutation : aucune faute ; avec : la garde rougit. Elles sont dans les suites, donc rejouées à chaque passage :
- `tests/test_ecritures_ecran.py`, huit : le champ d'une bibliothèque sans ses milliers, ses avertissements du feu sans leurs indices ; la bande des assemblages à une décimale fixe (« V_Ed 125,0 ») ; « 0,04 × 1000 × 200 » de la dalle ;
  « q_h 0,5 kN/m » du garde-corps ; « Mmax » de la cornière ; « 18,964 kg/m » de l'armature ; « max(σ⊥, 0) » des soudures ;
- `tests/test_reperes_ecrans.py`, six : « le module « Poutres bois » », « Convention de l'écran », « Pages de l'outil », « (décision du bureau) »,
  « beton_classes.json », « acier/donnees/bibliotheques.json » ;
- `tests/test_etats_anciens.py`, deux : la table des anciens textes ôtée ; la retenue d'une longueur hors du millimètre ôtée ;
- `tests/test_point_decimal.py`, deux : un refus qui répète « -20,5 » au trait d'union ; un refus à la façon de Python (« 1,23457e+06 », « 'abc' ») ;
  `tests/test_api_web_ecritures.py`, une : l'écriture à six chiffres rendue au bois ; `tests/test_notation_fleche.py`, une : la feuille de la flèche
  sans le calcul de son rapport.
Et deux défauts que la garde des écritures a vus en vrai, rouge avant leur correction : « RB max » dans une fenêtre de la grue, « Ic » à côté de
I_c sous un tableau du sol.
