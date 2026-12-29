# Étape 5, seconde livraison : les notes des poutres et des dalles lisent le calcul du moteur — mesure du 29/12/2026

Ce que le propriétaire avait donné en exemple le 25/12/2026 : « quand on fait les notes de calcul pour une dalle
pré-dalle, parfois on a peut-être 2 fois des lignes de code qui sont quasi identiques ». C'était vrai, et plus que des
lignes : le CALCUL de la section était fait deux fois, une fois pour l'écran, une fois pour la note.

## Conditions

- Dépôt `LLE4000/DEV_Etudes_structure`, branche de travail `rs/mig5-notes-moteur`. Avant : `253a6970` (la première
  livraison de l'étape 5 et son registre). Après : `24d64557` (le code et les suites), `50f1f7f5` (le site
  construit), `6dcba7cc` (la tête contrôlée : le lanceur corrigé, une suite de la première livraison qui suit).
- Machine de la session : 4 cœurs, Python 3.12.3, reportlab en mode invariant (`rl_config.invariant = 1`) pour comparer
  des PDF à l'octet. Mesuré le 29/12/2026 entre 14 h 10 et 18 h 05 UTC.
- La sonde est restée hors du dépôt : elle compare DEUX versions du code, et l'ancienne n'existe plus après ce commit.
  Sa méthode est écrite au § C pour être refaite depuis l'historique (deux copies de travail, une par commit).

## A. Ce qui était écrit deux fois

| | l'écran | la note PDF, avant |
|---|---|---|
| poutre | `beton/poutre/moteur.verifier` | les données traduites vers les clés de l'ancien écran (`api_web/poutre_streamlit.valeurs`), puis recalculées par `modules/export_pdf._compute_section` |
| dalle, prédalle | `beton/dalle`, `beton/predalle` par `api_web/dalle._calculer` | les données traduites (`api_web/note_dalle.valeurs`), recalculées par `modules/export_pdf_dalle._compute_section`, puis COMPARÉES au moteur à chaque note (`note_dalle.ecarts`, tolérance 1e-9) |

Le contrôle `ecarts` disait la situation : il fallait vérifier, à chaque note, que le second calcul disait bien la même
chose que le premier. Sur les 2 600 notes de dalle tirées ici, il n'a jamais levé.

## B. Ce qui part, ce qui reste

| fichier | lignes de code avant | après | |
|---|---:|---:|---|
| `modules/export_pdf.py` | 394 | 0 | le second calcul de la poutre, et l'entrée de l'ancien écran |
| `modules/export_pdf_dalle.py` | 275 | 0 | le second calcul de la dalle |
| `api_web/poutre_streamlit.py` | 45 | 0 | la traduction des poutres vers les clés de l'ancien écran |
| `api_web/note_dalle.py` | 403 | 331 | partent `valeurs`, `_axe`, `ecarts`, `_proche`, `TOLERANCE` ; naît `planche` |
| `api_web/note_poutre.py` | 180 | 186 | naît `planche` et sa table de noms |
| **total** | **1 297** | **517** | **−780** |

(Lignes de code comptées par `outils/taille_du_code.py`, `_lignes_python` : ni lignes vides, ni commentaires.) Le dossier
`modules/` n'existe plus.

La planche que la mise en page reçoit (`ndc_pdf`, dont le code n'est pas touché) est maintenant remplie depuis le
résultat du moteur par une TABLE DE NOMS, sans aucune formule : `api_web/note_poutre.planche` (`MEMES_NOMS`,
`NOMS_PLANCHE`) et `api_web/note_dalle.planche` (`MEMES_NOMS`, `NOMS_PLANCHE`, `PAR_NAPPE`). La table a une source, le
code ; elle n'est pas recopiée ici.

Une section que le calcul ne rendrait pas arrête la note (`zip(..., strict=True)`) : jamais une note à laquelle il
manque une planche. C'est ce que tenait, autrement, le contrôle de l'ancien générateur.

## C. La preuve : les notes sont les mêmes

**Le tirage.** Des notes VALIDES, faites comme à l'écran : chaque note part de la note neuve du module et reçoit des
gestes tirés au hasard, joués par `api_web.<module>.modifier` et `gerer_elements` ; un geste refusé est écarté, et le
tirage dit combien de gestes de chaque sorte ont été acceptés (un geste jamais accepté serait un geste mal écrit).
Graine fixe : le tirage se rejoue.

| tirage | graine | notes de poutre | sections | notes de dalle | sections |
|---|---|---:|---:|---:|---:|
| premier | 20261229 | 600 | 1 005 | 600 | 1 046 |
| second, trois notes sur quatre chargées | 7 | 2 000 | 3 351 | 2 000 | 3 389 |

Le premier tirage chargeait trop peu (98 sections de poutre avec un effort tranchant) : le second a été écrit pour
cela. Ce qu'il couvre — une preuve sur des cas qui ne passent par aucune branche ne prouve rien :

| second tirage, poutres | | second tirage, dalles et prédalles | |
|---|---:|---|---:|
| notes de 2 poutres ou plus | 706 | notes de 2 dalles ou plus | 678 |
| sections avec V > 0 | 1 725 | sections avec V > 0 | 1 697 |
| avec M inférieur, avec M supérieur | 1 788, 1 781 | avec un moment au moins | 2 719 |
| sans aucun effort | 665 | sans aucun effort | 570 |
| 2 lits ou plus sur une face | 784 | 2 couches ou plus sur une face | 648 |
| position de lit imposée | 680 | axe saisi | 611 |
| centre de gravité imposé | 638 | centre de gravité imposé | 420 |
| 2 lignes d'étriers ou plus | 401 | sections de prédalle | 408 |
| une épingle | 448 | prédalle à joints remplis, couture saisie | 25, 73 |
| étrier partiel (de … à) | 302 | direction principale X | 346 |
| latérales imposées | 727 | une couche en barres, en n barres | 296, 746 |
| répartition non uniforme | 561 | enrobage nul | 98 |
| enrobage nul, B400, taux écrit dans la note | 73, 254, 46 | | |

**Ce qui est comparé**, pour chaque note, entre le code d'avant et celui d'après :

1. le MODÈLE de la note — les sections que la mise en page reçoit, complétées par le site : tout ce que la page
   dessine en sort — par son empreinte ;
2. la PLANCHE, grandeur par grandeur, à l'octet et au type près (un flottant par son écriture hexadécimale, un entier
   distinct d'un flottant, l'ordre des clés gardé) ;
3. sur une tranche, le PDF lui-même, à l'octet.

| | notes | modèle identique | grandeurs de planche différentes | notes refusées |
|---|---:|---:|---:|---:|
| poutres | 2 600 | 2 600 | 0 | 0 |
| dalles et prédalles | 2 600 | 2 600 | 0 | 0 |
| PDF à l'octet (150 poutres, 150 dalles du second tirage) | 300 | 300 | — | 0 |

Rejoué sur le code FINAL du commit `24d64557`, après les dernières retouches.

**Ce que l'ancienne planche donnait et que la nouvelle ne donne plus** : 16 clés chez la poutre (`As_*`, `dist_l1_*`,
`ei`, `es`, `etat_global`, `fck_cube`, `geo_*/detail`, `geo_*/lits/#/i`, `mu_ref`, `shear/besoin`, `shear/etat_pas`,
`shear/groups`, `shear/suf`, `shear/suf_pas`, `techno`, `stirrups/#/type`), 8 chez la dalle (`dirs/*/geo_*/As`,
`…/couches/#/i`, `…/couches/#/label`, `…/nc`, `dirs/*/geom_*_ok`, `etat_*`, `fck_cube`, `mu_ref`). La mise en page ne
les lit dans aucune des 5 200 notes : le modèle est identique sans elles et aucune note n'a levé d'erreur. La nouvelle
planche ne donne aucune clé que l'ancienne n'avait pas.

Un seul changement de valeur, voulu et sans effet : le type d'une couche de dalle arrive par son code du moteur
(« treillis ») et non plus par son libellé d'écran. La mise en page ne le lit qu'à un endroit, pour dire si les deux
directions sont identiques (`ndc_pdf/data.py`, `_sig`) : code ou libellé, la correspondance est une bijection.

## D. Ce que la preuve a trouvé, reproduit TEL QUEL et laissé à la relecture de l'étape 7

L'identité était la règle de cette livraison : rien de ceci n'est corrigé ici.

1. **Une ligne d'effort tranchant SEULE, sans effort tranchant, est dessinée sans ses barres.** Une épingle seule posée
   sur une barre donnée se dessine alors à la barre du milieu (123 sections du second tirage passent par ce cas).
2. **« Directions identiques » lit une désignation cachée.** Sous une couche en barres, l'état garde la désignation de
   treillis d'avant ; la note la compare quand même (83 sections).
3. **La note écrit les lignes d'effort tranchant une à une** (« Étrier Ø10 + Étrier Ø10 + Épingle Ø10 ») quand l'écran
   les regroupe.
4. **Au-delà de la bande IV, la limite écrite s'appelle encore τ_adm,IV.**
5. **Le « rendu d'origine » de la mise en page n'est plus atteint par le site** : sans les clés du site, elle nommait
   les lits « Lit 1 : 3 Ø16 » et les dessinait à leur axe de calcul. Seules la démonstration figée du kit et ses tests
   passent encore par ces branches : à retirer sur relevé (étape 5, suite, ou étape 6).
6. **Les noms de la planche ne sont pas ceux du moteur** (`di` pour `d_inf`, `hmin` pour `hu_min`…) : d'où la table.
   La mise en page pourrait lire les noms du moteur ; c'est un renommage dans `ndc_pdf`, donc l'étape 6.
7. **La suite `tests/test_export_pdf_ndc.py` garde le nom du fichier retiré** : à renommer à l'étape 6.

## E. Les suites : chaque changement est classé « la suite SUIT »

Elles décrivaient le double calcul ; aucune n'a trouvé de défaut.

| suite | contrôles avant | après | partis | nés |
|---|---:|---:|---:|---:|
| `tests/test_note_poutre.py` | 50 | 54 | 5 | 9 |
| `tests/test_note_dalle.py` | 72 | 73 | 8 | 9 |
| `tests/test_export_pdf_ndc.py` | 39 | 38 | 1 | 0 |
| `tests/test_dalle_bidir.py` | 13 | 13 | 0 | 0 |
| `tests/test_taille_du_code.py` | 21 | 21 | 2 | 2 |
| `tests/test_api_web_fiches.py` | 44 | 44 | 0 | 0 |

Les colonnes « partis » et « nés » sont celles de la comptabilité de la porte (§ H), qui compare les noms des contrôles
chiffres neutralisés.

- La « parité à 1e-9 près » entre deux calculs devient « un seul calcul » : la liste des paires, écrite à la main dans
  la suite, tient la table des noms à l'ÉGALITÉ EXACTE (489 grandeurs lues sur 17 sections de poutre, 1 526 sur
  31 sections de dalle).
- Ce contrôle est prouvé par MUTATION dans les deux suites : un nom déréglé dans la table, une grandeur décalée — il
  rougit, et repasse la table remise.
- Les mutations qui déréglaient la traduction ou l'ancien générateur font les mêmes fautes là où elles peuvent encore
  se faire : la planche, la table, le calcul (une section perdue : la note est refusée), l'empilement des nappes.
- `tests/test_export_pdf_ndc.py` et `tests/test_dalle_bidir.py` passaient par l'ancienne entrée, sur les clés de
  l'ancien écran : les MÊMES cas sont saisis comme à l'écran du site. Trois attentes suivent la note du site, qui
  dessine les lits à leur position réelle : les libellés (« L1 : 3Ø20 »), les positions (48 et 76 mm ; 60 et 90 mm
  étaient les axes de calcul), la latérale (301 mm, celle du moteur). Les six valeurs de référence de la planche
  (67,2 · 73,2 · 1 961 · 1 373 · 3,83 · 2,26) sont inchangées.
- Le registre des formats lus perd 3 entrées, retirées par l'outil prévu (`outils/registres_gardes.py --retirer`) :
  `api_web/note_dalle.py · !r`, `api_web/note_dalle.py · →,`, `modules/export_pdf.py · →,`. Le code qui les portait
  est parti.

## F. Le corpus des notes

La preuve du corpus est commune aux deux livraisons de l'étape 5 : `2026-12-29_notes_retirees_et_copies.md`, § E (3 320
PDF de même nom identiques à l'octet, aucun différent). Ce qui revient à celle-ci :

- les notes des poutres et des dalles que les suites demandent par l'entrée du site gardent leur nom et leurs octets : 27
  notes par `api_web.note_poutre:pdf`, 66 par `api_web.note_dalle:pdf`. C'est la preuve du § C refaite par un autre
  chemin, sur tout le corpus ;
- `tests/test_export_pdf_ndc.py` demandait deux notes par l'ancienne entrée (`generer_rapport_pdf` de `modules.export_pdf`
  et de `modules.export_pdf_dalle`) ; il demande les deux mêmes cas par l'entrée du site : 2 documents partis, 2 nés. Ces
  deux PDF ne sont pas ceux d'avant, octet pour octet : la note du site dessine les lits à leur position réelle (§ E).

## G. Les lignes, et les versions

| (`outils/taille_du_code.py`) | première livraison | après | écart |
|---|---:|---:|---:|
| le site | 156 485 | 155 705 | −780 |
| les outils (hors site) | 16 470 | 16 475 | +5 |
| **hors tests** | **172 955** | **172 180** | **−775** |
| les tests, à part | 149 232 | 149 236 | +4 |

Deux modules portent tout l'écart du site : les poutres en béton armé (3 172 → 2 739, −433) et les dalles et prédalles
(4 459 → 4 112, −347). Le site compte 648 fichiers de code au lieu de 651. Les cinq lignes d'outils sont la correction
du lanceur des tests (§ H) ; côté tests, la livraison retire 30 lignes, le contrôle ajouté au lanceur et la liste des
troncatures en ajoutent 34.

Depuis le départ de la migration (mesure du 27/12/2026 : 201 640 lignes hors tests, 157 268 de tests), le code hors
tests a perdu 29 460 lignes (14,6 %).

**Ce que le navigateur télécharge.** Le paquet des notes PDF (`site/web/moteur/note.zip`) passe de 142 à 140 fichiers
et de 2 276 627 à 2 263 466 octets ; celui du moteur (`moteur.zip`) de 490 à 489 fichiers et de 3 861 913 à
3 859 718 octets.

**Les versions.** Sept versions de modules changent face à la première livraison : la poutre, la dalle, les charges
sur plancher, les fondations de grues, le taux d'armature, les données béton et le générateur SAF. La version d'un
module est l'empreinte des fichiers que son calcul charge, explications comprises : les sept chargent
`beton/treillis.py`, dont l'en-tête ne nomme plus la table retirée, et les deux premiers leur note. Toutes étaient déjà
parmi les 18 que la première livraison changeait : face à la version en ligne le compte reste 18 sur 20, et aucune
marque « Vérifié » de plus ne tombe.

**Ce que le site n'atteint pas** (le relevé de la mesure de la première livraison, § C, refait) : 14 362 définitions
de premier niveau, 200 non atteintes par le site, 1 235 lignes — 115 lues par rien, 1 110 par des tests seulement, 10
par un outil. Trente-huit lignes que seules des suites lisaient partent avec les deux fichiers retirés (leurs deux
`generer_rapport_pdf`) ; une ligne les rejoint, `beton/dalle/entree.LIBELLES_TYPES` — les libellés d'écran des types
de couche, que la traduction retirée était seule à lire dans le site. Elle reste : le gel de parité la tient.

**Les copies** (le relevé du plan de l'étape 5, § 2, refait sur l'arbre d'après les deux livraisons). Un bloc compte
comme copie quand au moins 6 lignes de code se suivent à l'identique à deux endroits ; le plafond suppose qu'on garde
un exemplaire de chaque bloc et qu'on retire tous les autres : une borne haute, pas une promesse.

| | 4-B | après les deux livraisons |
|---|---:|---:|
| lignes dans au moins une copie exacte | 8 557 (5,3 %) | 6 331 (4,1 %) |
| … retirables au plafond | 5 267 | 3 749 |
| lignes dans une copie à un nom près | 9 768 (6,1 %) | 7 612 (4,9 %) |
| … retirables au plafond | 6 047 | 4 590 |
| fonctions entières de même nom et de même corps : groupes, copies, lignes retirables | 74, 236, 1 216 | 46, 140, 692 |

| module | lignes en copie, 4-B | part du module | après | part du module | plafond après |
|---|---:|---:|---:|---:|---:|
| Assemblages | 6 589 | 23,3 % | 5 005 | 19,2 % | 3 040 |
| Dalles et prédalles | 614 | 12,4 % | 167 | 4,1 % | 84 |
| Poutres BA | 226 | 5,7 % | 49 | 1,8 % | 24 |
| Code commun | 175 | 0,6 % | 175 | 0,6 % | 94 |
| Soudures | 151 | 1,1 % | 151 | 1,1 % | 84 |
| Choix de profilé | 135 | 1,2 % | 135 | 1,2 % | 75 |
| les seize autres modules | 667 | | 649 | | 351 |

Quatre lignes en copie sur cinq sont désormais dans les assemblages : les moteurs jumeaux poutre–poutre et
poutre–poteau (342, 232 et 224 lignes de blocs appariés pour les trois paires de `moteur.py`), leurs `schemas.py`
(175, 161 et 148 lignes pour les mêmes paires), leurs `entrees.py` et leurs bancs d'essai. Des 692 lignes de fonctions
jumelles, 495 y sont aussi, et 217 sont des fermetures imbriquées. Hors des assemblages, aucun module n'a plus de
200 lignes dans une copie ; les deux modules que le propriétaire avait nommés, les dalles et les poutres, passent de
840 lignes en copie à 216.

## H. La porte

- **La porte de l'étape 5** (les suites, sur `6dcba7cc`, les deux livraisons) : 295 suites vertes sur 295, 21 576
  contrôles, aucun échec ; 208 suites jouées en 4 931 s sur quatre processus, 87 inchangées depuis leur dernier vert.
- **Comptabilité des noms de contrôles, propre à cette livraison** (face aux témoins de la première) : 20 983 noms avant,
  21 003 après ; 16 perdus, 36 nés, dans six suites ; 289 suites gardent leurs noms. Quatre des six sont au § E ; les deux
  autres ne tiennent pas à cette livraison : `tests/test_lancer_tests.py` (100 → 105 : son § 14, la correction du lanceur)
  et `tests/test_troncatures.py` (rouge à la porte de la première livraison, corrigée : ses 11 contrôles sont ceux de la
  version en ligne).
- **Les deux livraisons face à la version en ligne** : 20 997 noms avant, 21 003 après ; 146 perdus, soit 133 (la première
  livraison) + 16 (celle-ci) − 3 noms nés à la première et repartis à celle-ci.
- **Les notes PDF** : § F.
- **Les dix gardes des notes, le registre du corpus et le navigateur** : une fois, sur la tête qui va en ligne
  (`2026-12-29_rangement.md`, § D).
