# Une bibliothèque par sujet (migration, étape 4, livraison 4-A1) — mesure du 28/12/2026

Mesure datée (elle ne se réécrit pas). Première des cinq livraisons de l'étape 4 (`MIGRATION_ETAPE_4.md`, § 3) : un
fichier de données a UN lecteur, et une liste que plusieurs modules proposent est écrite UNE fois. Rien de ce que le
site calcule, affiche et imprime ne change : le témoin d'identité, la parité gelée et le corpus des notes en sont les
juges (§ E). Elle va en ligne avec la livraison suivante (4-A2), sur un seul parcours du navigateur, qui est dans la
mesure de celle-ci (`2026-12-28_anciens_fichiers.md`).

## Conditions

- **Code de départ** : la version en ligne, `c381c494` (étape 3).
- **Commits** : `7ed73f59` (les sources uniques, la garde, le site reconstruit), `1888376d` (le plan corrigé, la règle 7
  des modules, `docs/TESTS.md`), `de74faf0` (une suite qui suit : § D, 2).
- **Machine** : quatre cœurs, Python 3.12.3 ; les suites dans l'environnement sans Streamlit de l'étape 3.

## A. Ce qui est réuni

| sujet | ce qui était écrit plusieurs fois | la source unique |
|---|---|---|
| béton | `beton_classes.json` ouvert par CINQ fichiers (la poutre, la dalle, leurs deux notes PDF, les charges sur plancher) ; la liste C20/25 … C50/60 écrite trois fois (ancrages, pied de poteau, générateur SAF) ; huit lignes du tableau 3.1 recopiées (maturité) | `beton/donnees/classes.py` : le lecteur (`lues`, `table`) et les noms du tableau 3.1 (`NOMS_3_1`, `plage`) |
| armatures | les nuances B400/B500 écrites quatre fois ; les neuf diamètres des barres deux fois (poutre, dalle) ; les onze de la série EN 10080 deux fois (taux, fondations de grue) ; 7 850 kg/m³ deux fois ; γ_c deux fois | `beton/donnees/armatures.py` (`NUANCES`, `DIAMETRES_COURANTS`, `DIAMETRES_EN_10080`, `MASSE_VOLUMIQUE`) ; γ_c : `beton/donnees/ec2.py` |
| acier | la lecture des nuances de la bibliothèque écrite trois fois (soudures, garde-corps, plancher — ce dernier rouvrait le fichier à chaque appel) | `acier/bibliotheques.nuances()` ; les valeurs restent celles de LA table, `acier/materiaux.py`, inchangée |
| boulons, profilés, bois | rien à réunir : chacun avait déjà son lecteur (`MIGRATION_ETAPE_4.md`, § 3) | — |

On ne change PAS ce que chaque écran propose : là où deux modules offrent des listes différentes (neuf diamètres ici,
onze là), les deux listes existent, nommées ; une liste propre à un module reste chez lui, avec sa raison.

## B. Ce que le code y gagne

Vingt-trois fichiers du code changent : deux naissent (`beton/donnees/classes.py`, `beton/donnees/armatures.py`), vingt
et un DÉSIGNENT la source au lieu d'écrire leur copie — 155 lignes ajoutées, 111 retirées, commentaires compris. En
lignes de code, le site ne bouge presque pas (§ G) : le gain n'est pas un volume. Il est qu'ajouter une classe de
béton, un diamètre ou une nuance se fait désormais en UN endroit, et qu'un test refuse le retour des copies.

**La garde** : `tests/test_bibliotheques_sources.py`, 41 contrôles (`docs/TESTS.md`) — un fichier de données n'est
nommé que par son lecteur déclaré (les exceptions sont inscrites, avec leur raison, et ne peuvent que rétrécir) ; chaque
liste commune est figée (contenu, ordre, type) et les modules la désignent (le même objet, pas une copie) ; les
constantes physiques encore écrites dans plusieurs moteurs valent partout la même chose ; et la garde sait rougir, sur
des fichiers fabriqués.

## C. Ce qui reste écrit plusieurs fois, et pourquoi

Le module de l'acier (210 000 N/mm², huit moteurs) et sa masse volumique : des constantes physiques que personne ne
changera ; les réunir toucherait huit fichiers, dont un que la migration ne modifie pas
(`acier/garde_corps/membres.py`). Elles sont TENUES : la garde refuse qu'une copie diverge. Les tableaux de la NIT 260
(ancrages) et la gamme d'un producteur gardent les diamètres de LEUR source ; R'wk par classe (fondations de grue) est
la table du classeur du bureau.

## D. Ce que cette livraison a TROUVÉ

1. **Deux lignes du plan étaient fausses**, et le relevé refait dans le code les a corrigées avant d'écrire : il n'y a
   pas de classes de bois dans les fondations de grue (« C24 », « C25 » y sont des cases du classeur du bureau), et les
   boulons du garde-corps venaient déjà de la bibliothèque des assemblages.
2. **La batterie a trouvé une suite à faire suivre.** `tests/test_poutre_taux.py` s'arrêtait sur « mutation périmée :
   « RHO_ACIER = 7850.0 » (0 fois) ». Cette suite modifie le moteur par son TEXTE pour vérifier qu'elle voit une
   formule abîmée ; la ligne qu'elle visait a été réécrite (le moteur DÉSIGNE désormais la masse volumique commune).
   Classement : la suite SUIT — ce n'est pas un défaut du moteur, dont la valeur est la même (la garde et le témoin
   d'identité la tiennent). La mutation vise la ligne d'aujourd'hui ; elle est toujours rejetée (17 sur 17), et la
   mutation témoin — un commentaire — toujours admise. Corrigée par un commit à part (`de74faf0`), qui ne touche aucun
   fichier du site. À retenir : une suite qui abîme le code par son texte ne passe pas à vide quand le texte change,
   elle le DIT ; avant un passage complet, chercher dans `tests/` le texte de chaque ligne de moteur réécrite épargne
   un tour.
3. **Un rouge de délai, qui n'est pas de cette livraison.** `tests/test_moteur_partage.py` : un contrôle sur 270 —
   « un préchauffage de soudures, retardé de 4 000 ms, ne retient pas une vraie requête de poutre arrivée 20 ms après »
   — a mesuré 2 016 ms pendant que la même machine construisait et rejouait un autre arbre (la livraison suivante ;
   charge moyenne de 15 sur quatre cœurs, la suite a mis 1 482 s). Rejouée SEULE, la machine au
   repos, sur `de74faf0` : 270 contrôles verts sur 270, en 537 s. Classement : ni l'un ni l'autre — la suite n'a rien
   trouvé et n'a rien à suivre, c'est un délai mesuré sous la charge d'un autre travail. À retenir : pendant un passage
   complet, la machine ne fait rien d'autre.

## E. Les contrôles de fin

Sur `7ed73f59` — le code et le site de cette livraison —, puis `de74faf0` pour la suite corrigée.

- **Avant toute suite** : la construction du site (28 pages ; son relevé importe chaque module et s'arrête sur un
  import cassé) ; `moteur.zip` passe de 487 à 489 fichiers — les deux sources neuves y entrent seules, par le relevé —,
  l'archive des notes ne change pas.
- **La batterie**, dans l'environnement sans Streamlit : 292 suites, dont 232 rejouées (elles lisent un fichier
  changé) et 60 inchangées ; 290 vertes, 21 492 contrôles verts, et les deux rouges du § D. Puis, sur `de74faf0`, le passage
  incrémental rejoue les 39 suites qui lisent un fichier changé depuis (la suite corrigée, les documents) :
  **292 suites vertes sur 292, 21 546 contrôles, aucun échec**.
- **Le témoin d'identité** (étape 2 : 22 témoins, 62 568 réponses dont 4 941 notes PDF) : ses 23 suites ont TOUTES été
  rejouées, vertes — chaque réponse enregistrée est rendue à l'identique, le texte et les pixels des notes compris.
- **La parité gelée** : les quinze lignes « parité gelée (…) : N empreintes du site sont celles du jour du retrait »
  vertes ; la garde `tests/test_parite_gelee.py` verte.
- **Les photos de référence** (`tests/test_reference_refonte.py`) : 395 contrôles verts, aucune photo refaite.
- **Les dix gardes du corpus des notes** : dix vertes, 642 contrôles — coupures des notes 48, barres aux extrêmes 20,
  sans taux ni valeurs 112, textes des dessins 18, grilles 78, notation de la flèche 13, formats lus 45, point décimal
  des notes 161, point décimal 96, saisies relues 51. Le même total qu'à l'étape 3.
- **Les fichiers servis** : entre la version en ligne et celle-ci, `site/web` ne change que par l'archive du moteur,
  son manifeste, la table des versions (`js/versions.js`) et le timbre de version des 28 pages. Aucun fichier
  JavaScript, aucune feuille de style, pas l'archive des notes.
- **La comptabilité des noms de contrôles** (`lancer_tests.py --comparer`, face aux témoins de l'étape 3) :
  21 574 noms avant, 21 615 après, sur 302 suites, aucune sans comparaison. Deux noms perdus, tous deux REMPLACÉS —
  « classes_beton() rend beton_classes.json, lu depuis le paquet » devient « … lu par le lecteur unique », pour la
  poutre et pour la dalle ; 43 nés (ces deux-là et les 41 de la garde) ; 299 suites gardent leurs noms à l'identique.
- **Le navigateur** : joué une fois, sur l'arbre qui porte aussi la livraison 4-A2 — `2026-12-28_anciens_fichiers.md`.

## F. Les versions des modules : 12 changent, 8 restent

| | modules |
|---|---|
| version changée (12) | maturité du béton, assemblages, cornières, dalles et prédalles, données béton, fondations de grues, garde-corps, charges sur plancher, poutres béton armé, générateur SAF, soudures, taux d'armature |
| version identique (8) | tableau des armatures, poutres bois, catalogue des profilés, enrobage, flambement, prix des grues, choix de profilé, rigidité du sol |

Ce que les modules calculent n'a pas changé (§ E) ; leurs marques « Vérifié » tombent avec la version, et se reposent à
la fin de la migration.

## G. Les lignes de code : les tests à part

Mesuré avec `outils/taille_du_code.py` (une ligne de code porte une instruction : ni vide, ni commentaire, ni
docstring).

| | en ligne (étape 3) | cette livraison | écart |
|---|---:|---:|---:|
| le site (ce que la page charge) | 160 741 | 160 739 | −2 |
| outils, maquettes, scripts des docs | 17 029 | 17 029 | — |
| **le code, hors tests** | **177 770** | **177 768** | **−2** |
| les tests, à part | 148 427 | 148 729 | +302 |

Le site compte 650 fichiers au lieu de 648 (les deux sources). Les 302 lignes de tests sont la garde.
