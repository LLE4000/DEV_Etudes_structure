# Le site n'ouvre plus les fichiers de l'ancienne application (étape 4, livraison 4-A2) — mesure du 28/12/2026

Mesure datée (elle ne se réécrit pas). Deuxième livraison de l'étape 4 (`MIGRATION_ETAPE_4.md`, § 4), sur une décision
du propriétaire du 28/12/2026 : le site n'a plus à ouvrir les fichiers enregistrés par l'ancienne application. Les
notes enregistrées par le SITE (son fichier `.stab`, le navigateur) s'ouvrent comme avant, et leurs migrations d'une
version à l'autre ne sont pas touchées. C'est la première livraison de la migration qui change, à dessein, ce que
l'écran montre : la preuve n'est donc plus « rien ne change », mais « ne change QUE ce qui a été retiré » (§ C).

## Conditions

- **Code de départ** : la livraison 4-A1, `1888376d` (`2026-12-28_bibliotheques.md`) ; la version en ligne est
  `c381c494`. Les deux livraisons vont en ligne ensemble.
- **Commits** : `e7a3180b` (le code, les suites, le site reconstruit), `c299bc65` (les témoins regelés, les photos, les
  documents), `d164f67b` et `cafa6eee` (la réunion avec la suite corrigée et la mesure de 4-A1) ; puis celui qui verse
  cette mesure. Les contrôles de fin (§ E) sont faits sur `cafa6eee`.
- **Machine** : celle de l'étape 3 (quatre cœurs, Python 3.12.3) ; les suites dans le même environnement.

## A. Ce qui part

| module | ce que l'utilisateur ne voit plus | le code retiré |
|---|---|---|
| rigidité du sol | la rubrique « Reprendre un ancien fichier (raideur_sol.json) » ; la fiche mémo prend son numéro | `api_web/sol.py` (la rubrique, `_reprendre_streamlit`), `sol/rigidite.depuis_payload`, un style |
| charges sur plancher | le groupe « Fichier d'une note précédente » et son bouton « Ouvrir un fichier JSON des charges sur plancher » | `api_web/plancher.py` (le groupe, la branche `note/ouvrir`, l'enveloppe `{"module", "etat"}` que `normaliser` défaisait), `plancher/charges/etat` (`payload`, `charger`, `texte_json`) |
| soudures | le bouton « Importer un ancien fichier (.json) » | `api_web/soudures._importer`, le bouton de `api_web/soudures_phrase.py` |
| poutres béton armé | « Ouvrir » ne reconnaît plus un `poutre_ba.json` : « ce fichier n'est pas une note .stab du site » | `api_web/poutre_streamlit.py` (`est_streamlit`, `depuis_streamlit` et leurs aides : 143 lignes sur 210), `site/web/js/notes.js` (`depuisStreamlit`) |
| dalles et prédalles | rien : l'écran ne proposait plus ces fichiers depuis le 13/11/2026 | `beton/dalle/fichier.py`, `beton/predalle/fichier.py` (498 lignes, deux fichiers) |

Quinze fichiers du code changent, hors site construit : 839 lignes retirées, 44 ajoutées, commentaires compris. Ce qui
RESTE, et pourquoi : `api_web/poutre_streamlit.valeurs` (la note PDF de la poutre donne ces clés au générateur de la
note) ; `acier/soudures/etat.depuis_json` (c'est par lui qu'une note du site est relue) ; les migrations de version de
chaque module (`tests/test_etats_anciens.py`).

Aucun de ces modules n'ÉCRIVAIT le fichier qu'il ne relit plus : le site n'offre que la note PDF en téléchargement, et
son fichier `.stab`. Un utilisateur du site ne peut donc pas avoir fabriqué, avec le site, un fichier qu'il ne
pourrait plus rouvrir.

## B. Ce que cette livraison a TROUVÉ

1. **Quatre changements visibles, pas un.** Le plan n'annonçait que la rubrique du sol, et laissait « à relire » le
   plancher et les soudures. La relecture a montré que leurs deux boutons lisaient bien le fichier « Enregistrer » de
   l'ancien écran (le bouton « Ouvrir » de l'écran d'origine, disent leurs propres docstrings) : ils partent avec la
   même décision. Le plan est corrigé (`MIGRATION_ETAPE_4.md`, § 2 et § 4).
2. **Une note de poutre importée et jamais rouverte se serait rouverte VIDE, sans un mot.** Le site gardait un
   `poutre_ba.json` importé TEL QUEL dans la note (`{"streamlit": …}`) et ne le traduisait qu'au premier calcul. Le
   traducteur retiré, une telle note tombait dans la règle générale « pas de poutre : une note neuve » — et l'écran
   aurait ensuite enregistré la note neuve par-dessus. Elle est REFUSÉE, à chaque action, avec son message
   (`api_web/poutre.ANCIEN_FICHIER`) : « Cette note vient d'un ancien fichier « poutre_ba.json », que le site n'ouvre
   plus : ses poutres sont à ressaisir dans une note neuve. » Tenu par `tests/test_note_poutre.py` (§ 7 : calculer,
   modifier, télécharger refusent ; un état vide reste une note neuve).
3. **Une docstring a changé les VINGT versions.** `api_web/commun.py` charge `beton/position.py` pour tous les modules,
   et une docstring compte dans la version d'un module (les commentaires `#` et les lignes vides n'y comptent pas). Une
   phrase corrigée dans cette docstring a donné, à la première construction, vingt versions changées au lieu de treize.
   Vue en comparant les versions à celles de 4-A1, avant tout commit : la phrase est revenue à son texte, et sept
   modules ont retrouvé leur version, à l'empreinte près. Sa correction attend l'étape 7, où les vingt bougent de toute
   façon.
4. **Le regel des soudures touchait 28 empreintes pour UN bouton retiré** : avant de l'accepter, les 28 ont été
   comparées clé par clé entre les deux arbres — une part (la note que le bouton rendait), et 27 variantes de la liste
   des champs perdent chacune le seul champ « import », rien d'autre.
5. **Le registre des formats suit** (`tests/donnees/registres/formats_lus.json`) : quatre entrées relevées dans les
   lecteurs partis sont retirées par son outil.

## C. La preuve : ne change QUE ce qui a été retiré

Le témoin d'identité (étape 2) dit qu'une réponse a changé ; il ne dit pas, à lui seul, que RIEN D'AUTRE n'a changé
dans cette réponse. Avant de regeler, les deux arbres — `1888376d` et `e7a3180b` — ont donc été rejoués côte à côte sur
les parcours du témoin, et chaque écart rangé au caractère près (un outil de travail : la réponse entière, mise en
forme canonique, comparée chemin par chemin ; dans un texte, le morceau d'avant et le morceau d'après) :

| témoin | réponses | identiques | différentes | écarts DISTINCTS |
|---|---:|---:|---:|---|
| rigidité du sol | 2 667 | 34 | 2 633 | 10 : la rubrique ôtée (1 009 caractères), à cinq rangs possibles, et le numéro de la fiche mémo qui la suit (n + 1 → n) |
| charges sur plancher | 2 960 (dont 429 notes PDF) | 481 | 2 479 | 1 : le groupe ôté (668 caractères) |
| soudures | 2 994 (dont 455 notes PDF) | 467 | 2 527 | 1 : le bouton ôté (467 caractères) |

8 621 réponses, aucune sans vis-à-vis, aucun autre écart : chaque réponse nouvelle est l'ancienne, l'élément retiré
ôté. Aucune note PDF ne change, ni son texte ni son rendu. Aucun parcours du témoin ne passait PAR un champ retiré
(l'explorateur ne fait aucun geste sur un champ de fichier) : les parcours restent les mêmes.

Les trois témoins sont ensuite regelés (`tests/test_identite.py --regeler`), chacun avec sa raison écrite ; le regel
mesure la même chose — 2 633, 2 479 et 2 527 réponses changées, 118, 70 et 88 parcours « lus autrement », 0 note.
Les témoins de la poutre et de la dalle n'ont PAS été regelés : leurs suites rejouent à l'identique (§ E) — ce que
ces deux modules perdent n'était atteint par aucun parcours de l'écran.

## D. Les suites : ce qui change, classé

Chacune SUIT (elle décrivait un lecteur ou un champ parti) ; aucune n'a trouvé de défaut.

| suite | ce qui change |
|---|---|
| `test_api_web_sol`, `test_sol_moteur` | les contrôles de la reprise deviennent celui de son refus (« Champ inconnu : streamlit », la note intacte) ; les défauts du moteur, tenus jusque-là égaux au fichier de l'écran neuf relu, sont gelés tels quels (deux empreintes neuves) |
| `test_note_poutre` | l'aller-retour `valeurs` → `depuis_streamlit` part ; le § 7 tient le REFUS d'une note qui porte encore un ancien fichier (§ B, 2) |
| `test_dalle_moteur`, `test_predalle_moteur`, `test_note_dalle` | les cas construits par les lecteurs partent (six et sept empreintes) ; un contrôle tient que les deux fichiers n'existent plus |
| `test_api_web_plancher`, `test_charges_plancher_moteur`, `test_etats_anciens`, `test_audit_plancher`, `test_recalcul_plancher_ecran` | l'ouverture du fichier JSON devient son refus (« Champ inconnu : note/ouvrir ») ; une enveloppe `{"module", "etat"}` est désormais « illisible » |
| `test_api_web_soudures`, `test_soudures_gestes` | l'import devient son refus (« Champ inconnu : import ») |
| `test_reperes_ecrans` | trois champs de fichier restent (sol, prix des grues, maturité) : 21 messages sur 21 dans les mots du site ; les trois champs retirés sont tenus refusés |
| `test_parite_gelee` | quinze gels, cinq relevés ; le relevé `sol_fichiers` est retiré et reste INSCRIT dans la garde (`RELEVES_RETIRES` : son sceau du premier jour, le jour, la raison) |
| le harnais du navigateur (`site/web/verifier_site.js`, « pilote ») | l'ancien fichier de poutre est REFUSÉ : le site dit pourquoi, aucune note ne s'écrit, la note ouverte reste |

**La parité gelée** : 3 733 → 3 721 empreintes — `dalle_moteur` 98 → 92, `predalle_moteur` 95 → 88,
`api_web_soudures` 305 → 304, `sol_moteur` 139 → 141 —, chaque révision avec sa raison, les empreintes d'avant gardées
dans le fichier.

**Les photos de référence** (`tests/reference_refonte`) : 54 photos refaites — 34 du sol, 10 du plancher, 10 des
soudures ; chacune perd UNE action (« chemin:streamlit », « chemin:note/ouvrir », « chemin:import ») et rien d'autre ;
aucun écart de calcul (le regel n'a demandé aucune acceptation).

## E. Les contrôles de fin

Sur `cafa6eee` — le code et le site des deux livraisons, réunis.

- **Avant toute suite** : la construction du site (28 pages ; son relevé importe chaque module et s'arrête sur un
  import cassé) ; `moteur.zip` passe de 489 à 487 fichiers — les deux lecteurs des dalles en sortent seuls, par le
  relevé —, l'archive des notes ne change pas.
- **La batterie** : 292 suites, dont 190 rejouées (elles lisent un fichier changé) et 102 inchangées :
  **292 suites vertes sur 292, 21 510 contrôles, aucun échec**. La suite des délais du moteur partagé
  (`tests/test_moteur_partage.py`, rouge sous la charge d'un autre travail au passage de 4-A1) y est verte, 270 sur
  270 : cette fois la machine ne faisait rien d'autre.
- **Le témoin d'identité** : ses 23 suites ont TOUTES été rejouées, vertes — les trois témoins regelés (§ C) et les
  dix-neuf que rien ne touche : chaque réponse enregistrée est rendue à l'identique, le texte et les pixels des notes
  compris.
- **La parité gelée** : les quinze gels verts ; la garde `tests/test_parite_gelee.py` verte (39 contrôles).
- **Les photos de référence** (`tests/test_reference_refonte.py`) : 395 contrôles verts, les 54 photos refaites
  comprises (§ D).
- **Les dix gardes du corpus des notes** : dix vertes, 642 contrôles — coupures des notes 48, barres aux extrêmes 20,
  sans taux ni valeurs 112, textes des dessins 18, grilles 78, notation de la flèche 13, formats lus 45, point décimal
  des notes 161, point décimal 96, saisies relues 51. Le même total qu'à l'étape 3 et qu'en 4-A1.
- **Les fichiers servis** : entre 4-A1 et cette livraison, `site/web` ne change que par l'archive du moteur et son
  manifeste, la table des versions (`js/versions.js`), trois aperçus (sol, plancher, soudures), `js/notes.js` (le
  traducteur ôté), un commentaire de `js/nouvelle.js`, un style de `css/modules/sol.css`, le harnais et le timbre de
  version des 28 pages. L'archive des notes ne change pas.
- **La comptabilité des noms de contrôles** (`lancer_tests.py --comparer`, face aux témoins d'après 4-A1) :
  21 615 noms avant, 21 579 après, sur 302 suites, aucune sans comparaison. 62 noms perdus, dans douze suites : chacun
  décrit un lecteur, un champ ou un fichier parti (§ D), aucun n'est un contrôle de calcul. 26 nés : les refus, les
  défauts gelés du sol, le relevé retiré. 288 suites gardent leurs noms à l'identique.
- **Le navigateur** : le passage complet (`outils/parcours_parallele.py`, 95 morceaux, les trois formats), sur le site
  construit de `cafa6eee`, la machine ne faisant rien d'autre : **95 morceaux verts sur 95, 8 644 contrôles, aucun
  échec**, en 4 628 s. Face au passage de l'étape 3 (8 644 contrôles, dont un rouge classé — une course du harnais,
  corrigée depuis) : les mêmes 95 morceaux et les mêmes noms de contrôles, à UN près — « pilote : un enregistrement
  Streamlit (poutre_ba.json) s'ouvre en note du site, la poutre traduite » devient « pilote : un enregistrement de
  l'ancienne application (poutre_ba.json) est refusé — le site dit pourquoi, aucune note ne s'écrit, la note ouverte
  reste ». Ce passage vaut pour les deux livraisons : 4-A1 n'a pas eu le sien (`2026-12-28_bibliotheques.md`, § E).
- **L'œil** : les quatre écrans changés, regardés au format téléphone sur ce site — le sol (quatre rubriques, la fiche
  mémo numérotée 4), le plancher (sept rubriques, plus de groupe de fichier), les soudures (plus de bouton d'import),
  et le refus de l'ancien fichier de poutre : « Import impossible : ce fichier n'est pas une note .stab du site ».

## F. Les versions des modules, face à la version en ligne : 13 changent, 7 restent

| | modules |
|---|---|
| version changée (13) | les douze de 4-A1 — maturité du béton, assemblages, cornières, dalles et prédalles, données béton, fondations de grues, garde-corps, charges sur plancher, poutres béton armé, générateur SAF, soudures, taux d'armature — et la rigidité du sol |
| version identique (7) | tableau des armatures, poutres bois, catalogue des profilés, enrobage, flambement, prix des grues, choix de profilé |

`moteur.zip` passe de 489 à 487 fichiers (les deux lecteurs des dalles) ; l'archive des notes ne change pas. Les
marques « Vérifié » des treize modules tombent ; elles se reposent à la fin de la migration.

## G. Les lignes de code : les tests à part

Mesuré avec `outils/taille_du_code.py` (une ligne de code porte une instruction : ni vide, ni commentaire, ni
docstring).

| | en ligne (étape 3) | 4-A1 | 4-A2 | écart de 4-A2 |
|---|---:|---:|---:|---:|
| le site (ce que la page charge) | 160 741 | 160 739 | 160 083 | −656 |
| outils, maquettes, scripts des docs | 17 029 | 17 029 | 17 029 | — |
| **le code, hors tests** | **177 770** | **177 768** | **177 112** | **−656** |
| les tests, à part | 148 427 | 148 729 | 148 558 | −171 |

Depuis le départ de la migration, hors tests : 201 640 → 177 112 lignes ; les tests, à part : 157 268 → 148 558.
