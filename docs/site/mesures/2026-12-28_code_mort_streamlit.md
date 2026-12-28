# Le second temps du retrait de Streamlit : les définitions que plus rien n'appelle — mesure du 28/12/2026

Mesure datée (elle ne se réécrit pas). Suite de `2026-12-27_retrait_streamlit.md` : le premier temps a retiré les
FICHIERS de l'application Streamlit ; celui-ci retire, dans les fichiers que le site garde, les définitions que seule
l'application appelait. Rien de ce que le site calcule, affiche et imprime ne change : le témoin d'identité, la parité
gelée, le corpus des notes et le parcours du navigateur en sont les juges (§ F).

## Conditions

- **Code de départ** : le premier temps, en ligne le 28/12/2026 (commit `d1b4fad6`).
- **Règle** : une définition part si AUCUN code que le site, ses outils ou une suite atteignent ne la nomme. Ce qui sert
  encore une suite, le corpus des notes ou un banc de validation RESTE, et l'étape de la migration où cela se décide
  est dite (§ C).
- **Machine** : celle de la mesure du premier temps (quatre cœurs, Python 3.12.3) ; les suites dans le même
  environnement sans Streamlit.

## A. Le relevé : comment on sait qu'une définition n'est plus atteinte

Un outil de relevé (jetable, hors du dépôt) lit l'arbre de syntaxe de chaque fichier Python hors des tests et suit les
appels depuis les RACINES : le code de niveau module de chaque fichier, et toutes les définitions de
`api_web/routeur.py` et d'`api_web/registre.py` — les deux seules portes par lesquelles le navigateur entre dans le
moteur. Un import est suivi jusqu'à son fichier ; un accès dont l'objet n'est pas résolu (`mod.gerer_elements`,
`getattr(mod, "fiches")`) et toute chaîne égale à un nom comptent pour TOUS les fichiers : le relevé pèche par
prudence. Il ne dit donc pas tout ce qui est mort — une fonction au nom commun (« lire », « ajouter ») reste tenue pour
atteinte —, et ce qu'il dit mort se relit quand même (§ C, les trois listes `CLES`).

| | définitions | lignes |
|---|---:|---:|
| atteintes au commit `a5c3cf62` (écrans compris), plus atteintes après le premier temps | 171 | 2 163 |
| dont les bancs de validation des assemblages (gardés : § C) | 63 | 721 |
| à relire une à une | 108 | 1 442 |
| déjà non atteintes AVANT le retrait (hors sujet ici : pour l'audit qui suit la migration) | 394 | 1 808 |

## B. Ce qui part : 123 définitions

123 définitions de premier niveau quittent les fichiers gardés (1 486 lignes de définition) :

- **95 des 108 à relire** (1 332 lignes) ;
- **9 sœurs déjà non atteintes avant le retrait** (36 lignes) : les deux tables de cotes du pied de poteau, six tuples
  `GROUPES_VERIF`, une variable du rapport détaillé — de la même famille que ce qui part, elles partent avec ;
- **19 que le relevé tenait pour atteintes par prudence** (118 lignes), lues une à une : dix opérations de la page
  projet (« ajouter », « supprimer », « dupliquer »… : un accès non résolu du même nom, ailleurs, suffisait à les
  garder), et neuf aides et constantes qui ne servaient que le texte « Méthode » ou le rapport détaillé.

Par sujet — les lignes sont celles que les fichiers perdent, commentaires et docstrings compris (le compte en « lignes
de code » est au § G) :

| quoi | où | lignes |
|---|---|---:|
| le texte de l'onglet « Méthode » des trois attaches sur poteau, et ses morceaux communs | `poutre_poteau/*/methode.py` (les LIMITES restent : le site les lit), `trous.py`, `une_rangee.py` | 672 |
| le rapport A4 détaillé des doubles cornières et son export texte | `doubles_cornieres/rapport.py` (le PEINTRE des scènes reste), `doubles_cornieres/texte.py` (retiré) | 437 |
| le modèle de la page projet : créer, dupliquer, déplacer, verrouiller, supprimer, importer, enregistrer | `acier/projet.py` (restent : le repère, la description, le repère libre — ce que le site lit) | 168 |
| les tables du panneau des cotes de l'écran | `schemas.py` des huit configurations (`CLE_PAR_COTE`, `cotes_modifiables`) | 159 |
| l'état de l'écran des charges de plancher | `plancher/charges/etat.py` (`appliquer_changements` et ses trois aides) | 127 |
| des fonctions isolées | `acier/corniere/formules.renommer`, `acier/garde_corps/bibliotheque.dimensions_texte`, `acier/profiles/familles.LIBELLE_DIM`, `acier/soudures/dessin.carte_taux`, `acier/rapport_projet.en_a3`, `acier/registre.disponibles`, `acier/assemblages/materiau.texte_guide_pleine_resistance` | 68 |
| les libellés du prédimensionnement de l'écran, les groupes de vérifications de ses onglets | `moteur.py` et `synthese.py` des configurations (`solution_label`, `nom_cornière_proposee`, `GROUPES_VERIF`, `ORDRE`), `eclisses/verifs.py` | 67 |
| la liste des clés et l'alias de la visserie que seuls les écrans lisaient | `entrees.py` des configurations (`CLES`, `VISSERIE_DEFAUT` des attaches à une rangée, `GUIDE_PLEINE_RESISTANCE`) | 44 |
| les aides du bouton « PDF » des écrans, la note d'un assemblage seul | `acier/assemblages/note_a3.py`, `acier/note_a3/document.py`, `acier/soudures/note.py` | 26 |
| l'écriture des préférences du catalogue (le site lit le fichier livré) | `acier/profiles/catalogue.py` | 11 |
| **le code, hors tests** | 48 fichiers | **1 779** |
| dans les outils des tests : le faux `requests` de l'écran de l'âge du béton, les « essais de mise en page » du corpus des notes | `tests/faux_open_meteo.py`, `tests/outils_notes/sources.py`, `sonde.py` | 38 |
| dans les suites : les contrôles dont le sujet est parti (§ E) | 7 suites | 28 |

Deux changements qui ne retirent rien de ce que le site fait :

- `api_web/note_cas.py` — la liste `PEINTRE_SCENES`, par laquelle une note déclare au navigateur les fichiers de son
  peintre, ne nomme plus `texte.py` : le peintre ne l'importait que pour le rapport détaillé. Les suites des notes des
  soudures, des garde-corps et des cornières rejouent la note « comme dans le navigateur » : un fichier chargé sans
  être déclaré y échoue (§ F).
- les commentaires que ce retrait rendait faux sont réécrits dans le même commit : cinq bandeaux de section qui
  nommaient `solution_label`, le commentaire du registre qui nommait `disponibles`, trois commentaires « hors CLES »,
  les en-têtes de `rapport.py`, d'`acier/projet.py` et des trois `methode.py`. Les autres commentaires qui racontent
  l'écran Streamlit se relisent à l'étape 7 (`docs/site/MIGRATION_STREAMLIT.md`, § 8.4).

## C. Ce qui reste, et pourquoi

Le relevé refait sur l'arbre final compte 461 définitions non atteintes (2 603 lignes) : 76 que le retrait a rendues
inatteignables (831 lignes) et 385 qui l'étaient déjà (1 772 lignes). Les 76 sont toutes nommées ici, avec l'étape où
leur sort se décide :

- **Les bancs de validation des assemblages** (63 définitions, 721 lignes : les `benchmark.py` des huit
  configurations) : les écrans les affichaient, les suites les REJOUENT (`run_bench`) — ce sont des contrôles du
  calcul, pas de l'écran. Leur rangement hors des dossiers du site est à l'étape 6.
- **Les textes d'exemple des bancs** (`acier/assemblages/materiau.py` : `SOURCE_EXEMPLES`, `texte_exemple`,
  `avec_exemple`, 38 lignes) : seuls les bancs les appellent ; ils les suivent.
- **L'ancienne entrée des notes des poutres et des dalles** (`modules/export_pdf.py`, `modules/export_pdf_dalle.py` :
  `generer_rapport_pdf` et une aide, 50 lignes) : le site assemble ces notes lui-même, mais le corpus des notes et
  deux suites (`test_export_pdf_ndc`, `test_dalle_bidir`) entrent encore par elle — étape 5, quand les deux
  assembleurs se réunissent.
- **La liste des treillis de l'ancien écran** (`modules/treillis.py` : `TREILLIS_STANDARDS`, `liste_choix`, 15
  lignes) : la copie que `beton/treillis.py` double, et qu'une suite lie à lui fonction par fonction
  (`tests/test_dalle_moteur.py`) — étape 5.
- **Cinq définitions du code du site**, sans rapport avec Streamlit : le relevé ne les tenait pour atteintes que par
  un nom que les écrans portaient aussi. Trois ne sont PAS mortes — les listes `CLES` des bibliothèques
  (`api_web/biblio_acier.py`, `biblio_autres.py`, `biblio_beton.py`), que lisent la construction du site (dans un
  script qu'elle écrit, et que le relevé ne lit pas), le témoin d'identité et des suites. Les deux autres vont à
  l'audit : `api_web/note_fondation_grue.dernieres_variantes`, qu'une suite seule lit, et
  `api_web/biblio_sections_phrases._val`, que rien ne lit.

Restent aussi, hors de ce relevé :

- **les lecteurs d'anciens fichiers Streamlit** (étape 4) : ceux que le site ouvre encore (`api_web/poutre_streamlit.py`,
  « Reprendre un ancien fichier » de la rigidité du sol), et ceux des dalles et des prédalles
  (`beton/dalle/fichier.py`, `beton/predalle/fichier.py`), que le site n'appelle plus mais par lesquels trois suites
  construisent leurs cas — leur nom commun (`lire`) suffit à ce que le relevé les tienne pour atteints. Le
  propriétaire a confirmé le 28/12/2026 que le site n'ouvrira plus les fichiers de l'ancienne application
  (`MIGRATION_STREAMLIT.md`, § 8.1, Q4) ;
- **les 385 définitions (1 772 lignes) déjà non atteintes AVANT le retrait**, qui ne doivent rien à Streamlit — parmi
  elles l'export texte des éclisses (`eclisses/texte.py`), qu'aucun écran n'appelait. L'audit qui suit la migration
  les relit, avec les imports inutilisés que l'analyse statique signale dans ces mêmes fichiers ;
- **les commentaires et les documents qui décrivent encore l'écran** : étape 7 (`MIGRATION_STREAMLIT.md`, § 8.4).

## D. Ce que ce second temps a TROUVÉ

1. **Une erreur de tri, attrapée avant toute suite.** Le premier jet retirait les trois `methode.py` des attaches sur
   poteau en entier (« personne ne les importe »). C'était faux : `api_web/assemblages_poteau.py` les importe dans un
   `from … import (` écrit sur plusieurs lignes, que la recherche ligne à ligne ne voyait pas, et y lit les LIMITES de
   validité — le « Périmètre de la vérification » de l'écran. Le relevé du § A les disait bien atteintes ; la
   construction du site a refusé de se faire (ImportError). Corrigé : les fichiers restent, seul leur texte d'onglet
   part. La méthode en garde trois contrôles avant toute suite — `tests/test_imports_resolus.py`, l'import de tous les
   modules du dépôt (565, aucun échec nouveau), la construction du site — et une règle : une définition que le relevé
   dit atteinte ne s'écarte que sur la RAISON qu'il en donne, lue source par source.
2. **Le registre des formats suit** (`tests/donnees/registres/formats_lus.json`) : quatre écritures relevées dans
   `acier/garde_corps/bibliotheque.py` (`dimensions_texte`) sont parties avec le code ; le registre rétrécit par son
   outil, de 13 à 9 pour ce fichier.
3. **Des commentaires devenus faux, trouvés en cherchant chaque nom retiré dans ce qui reste** : neuf lignes nommaient
   encore une définition qui venait de partir (§ B). Réécrites avant les contrôles, qui portent sur l'arbre final.
4. **Le corpus des notes SUIT : 22 documents changent de NOM, aucun de contenu.** Au premier passage, quatre des dix
   gardes rougissaient sur un seul et même contrôle — « aucun document attendu n'est PERDU (3 324 attendus, 3 324
   rendus) » : 21 notes de `test_note_garde_corps` et une de `test_note_identification` manquaient à l'appel, et 22
   documents neufs se présentaient. Le NOM d'un document du corpus est l'empreinte des entrées de son générateur
   (`tests/outils_notes/sonde.py`) ; pour une note faite par `api_web/note_cas.pdf`, la première entrée est le
   `Generateur` du module, qui porte la liste des fichiers que la note déclare au navigateur — où `PEINTRE_SCENES` ne
   nomme plus `texte.py` (§ B). La preuve que ce sont les mêmes notes : l'empreinte de chacun des 22 documents neufs,
   refaite avec l'ANCIENNE liste (`texte.py` remis à sa place), donne un des 22 noms perdus — les 22, un pour un. Le
   registre (`tests/donnees/registres/corpus_notes.json`) est réécrit par son outil : 22 noms retirés, 22 versés,
   3 324 documents, les 31 refus inchangés. Les notes des cornières d'appui, qui déclarent la même liste, gardent
   leur nom : le corpus les relève au générateur de la note A3, qui ne reçoit pas cette liste. Pour l'audit qui suit
   la migration : la liste des fichiers déclarés est une donnée de l'EMBALLAGE de la note, pas de la note — elle n'a
   pas à faire le nom d'un document.

5. **Le harnais du navigateur lisait une note trop tôt : une COURSE, prouvée, corrigée à part.** Au passage complet
   (quatre navigateurs à la fois), un contrôle du morceau « démarrage » a rougi au PC — « fermeture par un Retour avec
   le champ encore focalisé et modifié : la requête part avec la valeur saisie, et la note la garde ». La requête était
   bien partie avec 25 ; la note lue valait encore 22. Rejoué seul, le morceau est vert (181 contrôles). Ce n'est ni un
   défaut du site, ni un contrôle qui suit le retrait : le JavaScript servi est celui de la version en ligne, à l'octet
   (seule la table des versions change), et le moteur de la poutre aussi (sa version ne bouge pas). La cause : le
   harnais attendait que « toutes les réponses REÇUES soient livrées », puis 0,6 s, avant de lire la note — une réponse
   pas encore reçue n'y comptait pas. Preuve, sur une copie du harnais où la réponse du moteur arrive 1,5 s plus tard :
   rouge, avec la même lecture (22), et la note relue 5 s après porte 25 ; avec l'attente de la réponse à CETTE
   requête, vert. L'attente est versée dans `site/web/verifier_demarrage.js` par un commit à part (le harnais seul ;
   le site reconstruit est identique) ; le verdict du contrôle ne change pas. Pour l'audit : les autres contrôles du
   démarrage qui lisent les réponses retenues juste après un geste sont à relire de la même façon.
6. **Les photos du navigateur ne prouvent pas l'identité : elles ne se reproduisent pas au pixel.** Comparées à celles
   du premier temps (même JavaScript, mêmes feuilles de style) : 1 375 photos communes, 545 identiques à l'octet, 768
   qui ne diffèrent que dans le bandeau du haut (l'heure « Enregistré · hh:mm » et le fil d'Ariane qu'elle pousse), 62
   ailleurs. Dans ces 62, regardées par sondage : l'heure encore (plus bas au téléphone), une teinte saisie pendant son
   fondu, un dessin saisi pendant son recadrage (les deux variantes existent dans les passages du 25 au 28/12 ; celle
   du jour est, au pixel, celle du 27/12) et le lissage des lettres d'un dessin. Aucune n'a montré un écran changé,
   mais les 62 n'ont pas toutes été regardées : ce relevé ne prouve rien, et l'identité de ce second temps tient au
   témoin d'identité et aux fichiers servis (§ F). Pour l'étape 4 (la charte de l'écran) : avant de dire « identique »
   sur la foi d'une image, il faudra des photos FIGÉES (horloge, transitions) ou, mieux, un témoin des styles calculés.

## E. Les suites : ce qui change, classé

Sept suites changent, et le NOM d'un contrôle d'une huitième ; chacune SUIT (elle décrivait une définition partie),
aucune n'a trouvé de défaut.

| suite | ce qui change |
|---|---|
| `test_api_web_assemblages` | le contrôle « lot B : les libellés du prédimensionnement » et ses six mutations partent avec `solution_label` et `nom_cornière_proposee` (les propositions du SITE gardent le leur, juste en dessous) ; le contrôle de la visserie par défaut ne porte plus que sur les deux platines d'about, où `entrees` tient SA valeur — les attaches à une rangée n'en avaient qu'un alias |
| `test_assemblages_schemas` | « `cotes_modifiables()` liste les cotes cliquables… » part ; les 19 clés que le DESSIN rend modifiables — celles que le site édite — sont désormais attendues dans la suite elle-même |
| `test_profiles_catalogue` | l'ÉCRITURE des préférences part (« rétablir : retour aux défauts ») ; la LECTURE reste tenue, sur un fichier que la suite écrit elle-même (« relues du fichier », « sans fichier : les défauts ») |
| `test_api_web_eclisses` | une clause en moins (`registre.disponibles`) dans un contrôle qui reste |
| `test_api_web_assemblages_pied`, `_poteau` | la liste des clés d'une saisie se lit dans `entrees.defaults()` au lieu de la liste `CLES` : mêmes clés, dans le même ordre (vérifié sur les huit configurations, au commit de départ) |
| `test_troncatures` | le rapport détaillé sort de la table des découpes attendues (« 12 plus sollicités sur n ») |
| `test_designation` (fichier inchangé) | son contrôle de l'espion NOMME les modules qui importent l'écrivain des désignations (`ecrite`), qu'il trouve seul : 37 au lieu de 39 — `doubles_cornieres/texte.py` est retiré, et `doubles_cornieres/rapport.py`, sans son rapport détaillé, n'écrit plus aucun nom de profilé |

## F. Les contrôles de fin

Tous sur l'arbre final du code et du site (commit de travail `03505539`), avant la mise en ligne. Le commit versé y
ajoute les documents et le registre du corpus réécrit (§ D, 4), sans changer un octet du code ni du site ; le harnais
corrigé (§ D, 5) suit dans un commit à part.

- **Avant toute suite** (§ D, 1) : l'analyse statique des fichiers touchés (aucun constat nouveau),
  `tests/test_imports_resolus.py`, l'import de chaque module du dépôt (565 ; sept échecs, les mêmes qu'avant le retrait :
  des maquettes hors du chemin d'import), la construction du site (28 pages ; son relevé du moteur importe chaque module
  et s'arrête sur un import cassé).
- **La batterie**, dans l'environnement sans Streamlit du premier temps : 291 suites vertes sur 291, 21 505 contrôles,
  aucun échec, aucun rouge en chemin. Le lanceur a rejoué les 232 suites qui lisent un fichier changé ; les 59 autres ne
  lisent rien de ce qui a bougé.
- **Le témoin d'identité** (étape 2 : 62 568 réponses dont 4 941 notes PDF) : ses 23 suites ont TOUTES été rejouées,
  vertes — chaque réponse enregistrée sur la version en ligne avant le retrait est rendue à l'identique, le texte et
  les pixels des notes compris.
- **La parité gelée** : les quinze lignes « parité gelée (…) : N empreintes du site sont celles du jour du retrait »
  vertes ; la garde `tests/test_parite_gelee.py` verte.
- **Les notes « comme dans le navigateur »** : les suites des notes des soudures, des garde-corps et des cornières
  rejouent la note avec les seuls fichiers que `api_web/note_cas.py` déclare ; vertes — le peintre des scènes se charge
  sans `texte.py`.
- **Les dix gardes du corpus des notes**, par le lanceur, dans le même environnement, sur le corpus régénéré (3 324
  documents jugés, 31 refus attendus) : au premier passage, six vertes et quatre rouges sur le seul contrôle des
  documents perdus — 22 documents renommés (§ D, 4). Le registre réécrit, les dix sont rejouées sur l'arbre versé : dix
  vertes, 642 contrôles, aucun échec.
- **Le navigateur**, aux trois formats (PC, tablette, téléphone), sur le site reconstruit : 95 morceaux, quatre à la
  fois — 94 verts, 8 643 contrôles verts et UN rouge, classé (§ D, 5 : une course du harnais) ; rejoué seul, son morceau
  est vert (181 contrôles). Les 7 700 contrôles du passage de référence — celui du premier temps — sont tous
  retrouvés. Le harnais corrigé, le morceau « démarrage » est rejoué : 181 contrôles verts, au PC et au téléphone ; le
  contrôle corrigé reste vert quand la réponse du moteur arrive 1,5 s plus tard, et il sait toujours rougir (le site
  servi sans le `blur` de sa fermeture : rouge, aucune requête ne part).
- **Les fichiers servis** : entre la version en ligne et celle-ci, `site/web` ne change que par les deux archives du
  moteur et des notes (les neuf modules du § G ; celle des notes compte 159 fichiers au lieu de 160 : `texte.py`), leur
  manifeste — où les empreintes des aperçus des vingt modules ne bougent pas —, la table des versions
  (`js/versions.js`) et le timbre de version des 28 pages. Aucun autre fichier JavaScript, aucune feuille de style.
- **La comptabilité des noms de contrôles** (`lancer_tests.py --comparer`, face aux témoins du premier temps) :
  21 583 noms avant, 21 574 après, sur les 301 suites (la batterie et les dix gardes) : 13 perdus, 4 nés, aucun
  déplacé, dans quatre suites — chacun attendu et classé au § E. Les 297 autres suites gardent tous leurs noms.
- **Un dernier passage sur l'arbre versé**, le harnais corrigé compris : la batterie (291 suites, 21 505 contrôles) et
  les dix gardes, vertes.

## G. Les versions des modules : 9 changent, 11 restent

La version d'un module est l'empreinte de ce que son calcul charge ; une marque « Vérifié » tombe quand elle change
(`2026-12-27_retrait_streamlit.md`, § H).

| | modules |
|---|---|
| version changée (9) | assemblages, catalogue des profilés, cornières, flambement, fondations de grues, garde-corps, charges sur plancher, choix de profilé, soudures |
| version identique (11) | maturité du béton, tableau des armatures, poutres bois, dalles et prédalles, données béton, enrobage, poutres béton armé, prix des grues, générateur SAF, rigidité du sol, taux d'armature |

Deux modules qui avaient gardé leur version au premier temps la perdent ici (flambement, choix de profilé). Depuis le
dernier commit qui portait Streamlit (`a5c3cf62`), seize versions sur vingt ont changé ; la maturité du béton, le
tableau des armatures, les poutres bois et les prix des grues gardent la leur. Ce que les modules calculent n'a pas
changé (§ F) ; les marques se reposent à la fin de la migration, dont les étapes 4 à 7 toucheront encore ces fichiers.

## H. Les lignes de code : les tests à part

Mesuré avec `outils/taille_du_code.py` (une ligne de code porte une instruction : ni vide, ni commentaire, ni
docstring), face à la mesure du premier temps (`docs/site/TAILLE_DU_CODE.md`, qui porte le tableau par module).

| | départ de la migration | premier temps | second temps | écart du second temps |
|---|---:|---:|---:|---:|
| le site (ce que la page charge) | 162 263 | 162 160 | 160 741 | −1 419 |
| le code que seul Streamlit chargeait | 20 597 | 0 | 0 | — |
| le code que seuls des tests chargeaient | 589 | 0 | 0 | — |
| outils, maquettes, scripts des docs | 18 191 | 17 029 | 17 029 | — |
| **le code, hors tests** | **201 640** | **179 189** | **177 770** | **−1 419 (−0,8 %)** |
| les tests, à part | 157 268 | 148 482 | 148 427 | −55 |

Le second temps réduit le SITE lui-même, ce que le premier ne faisait presque pas : 1 148 lignes aux assemblages (un
fichier en moins ; le rapport détaillé et les trois textes « Méthode » en font 880), 121 au code commun (dont 115 au
modèle de la page projet), 113 aux charges sur plancher, 16 aux soudures, 8 au catalogue, 7 aux garde-corps, 6 aux
cornières. Les 1 779 lignes du § B comptent aussi les commentaires et les docstrings ; il en reste 1 419 lignes de
code. Depuis le départ de la migration, hors tests : 201 640 → 177 770 lignes, soit 23 870 de moins (−11,8 %) ; les
tests, à part : 157 268 → 148 427 (−8 841, −5,6 %).
