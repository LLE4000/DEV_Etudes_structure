# Migration, étape 6 : chaque chose à sa place, sous son nom — le plan

Plan écrit le 29/12/2026, pendant le contrôle des deux livraisons de l'étape 5 (`MIGRATION_ETAPE_5.md`). Il dit ce que
l'étape 6 déplace et renomme, ce qu'elle laisse, et comment on PROUVE que rien d'autre ne change. C'est un plan : il se
corrige en cours de route, et chaque livraison laisse sa mesure datée dans `mesures/`.

## 1. Ce que le propriétaire a demandé (25 et 26/12/2026)

- « Pour l'instant il faudrait réorganiser le dépôt GitHub avec des belles lignes de code et que tout soit correct. »
- « Le but, ce sera vraiment de réduire le nombre de lignes de code pour qu'on ait le truc le plus fluide, le mieux
  organisé. »
- « Que tout soit bien organisé, avec des beaux noms de clés, qu'il n'y ait pas de doublons. »

## 2. Le constat, relevé le 29/12/2026 sur `6dcba7cc`

Les fichiers suivis, par dossier : `tests/` 466, `docs/` 356, `site/` 295 (dont `site/web/` 204 et `site/maquettes/`
88), `acier/` 270 (dont les assemblages 140), `api_web/` 117, `beton/` 69, `ndc_pdf/` 40, `rdm/` 30, `plancher/` 22,
`grues/` 19, `saf/` 17, `outils/` 12, `sol/` 9, `bois/` 7, `tools/` 6 ; cinq fichiers à la racine. Le dossier
`modules/` de l'ancienne application n'existe plus (étape 5).

Ce qui n'est pas à sa place, ou pas sous son nom :

| | le fait | qui le lit |
|---|---|---|
| 1 | deux dossiers d'outils : `outils/` (12 fichiers) et `tools/` (6) | des commentaires, neuf suites, l'outil de mesure |
| 2 | deux données à la racine : `beton_classes.json`, « Tableau armature.png » | le bureau lui-même : voir § 6 |
| 3 | la construction du site prend les noms, l'ordre et les icônes des modules dans `site/maquettes/` | `site/web/construire.py` |
| 4 | … où vivent aussi les maquettes d'avant le site : un générateur et six pages (4 417 lignes de HTML) | une suite |
| 5 | le peintre des notes A3 de TOUTES les familles vit dans `doubles_cornieres/rapport.py` | 11 fichiers |
| 6 | le kit des dessins de TOUS les assemblages vit dans `doubles_cornieres/schemas.py` | neuf `schemas.py` |
| 7 | neuf `benchmark.py` partent au navigateur ; l'écran n'y lit que les exemples publiés | quatre écrans, les suites |
| 8 | des noms racontent un état disparu : `a4`, `texte_a4`, `SOUS_RESERVE_A4` ; `tests/test_export_pdf_ndc.py` | — |
| 9 | 63 branches sur le dépôt distant, dont 57 branches de travail `rs/*` | personne |

Sur la ligne 7 : l'écran lit la liste des exemples (`BENCH` : un identifiant, un titre, des saisies) et, pour trois
écrans, `BUREAU`, `VALID` et `CAS`. Les valeurs attendues, les sources, les calculs à la main et `run_bench` (écrit
quatre fois à l'identique) ne sont lus que par les suites : le site les expédie sans s'en servir.

## 3. Les règles

- **Un déplacement ne change aucune ligne de calcul.** Un commit déplace (`git mv`, puis les imports) ; il ne corrige
  rien d'autre. Ce qui est à corriger au passage est noté, pas fait.
- **On renomme ce qui TROMPE, pas ce qui est seulement perfectible.** Un nom qui dit autre chose que ce que le fichier
  fait (`rapport.py` pour un peintre, `maquettes/` pour une source de la construction, `a4` pour la note A3) change.
  Un nom correct reste, même s'il a une histoire : chaque renommage se paie en références dans les suites et les
  documents. Restent donc `api_web/`, `ndc_pdf/`, et les suites à plat dans `tests/`.
- **Une donnée datée ne se réécrit pas.** Une transcription, un rapport de validation, une mesure gardent le chemin
  qu'ils nommaient le jour où ils ont été écrits. Un document VIVANT (`TESTS.md`, les guides) suit le déplacement.
- **Les branches** : la liste nom → commit est gravée dans le dépôt AVANT toute suppression ; ne partent que les
  branches dont le commit est déjà contenu dans `main` ; les autres sont montrées au propriétaire.

## 4. La preuve

- **Le témoin d'identité** (22 témoins, 62 568 réponses, 4 941 notes PDF) est rejoué sans être refait : un rangement
  ne change aucune réponse.
- **La batterie complète, les dix gardes des notes, la comptabilité des noms de contrôles**, et **le parcours du
  navigateur**, une fois par mise en ligne.
- **Les lignes** (`outils/taille_du_code.py`, les tests à part) : le site perd ce qui rejoint les tests. Ce n'est pas
  du code en moins, c'est du code compté à sa place.
- **Les versions des modules** changent : le nom d'un fichier chargé entre dans l'empreinte d'un module. Les marques
  « Vérifié » tombent ; elles se reposent à la fin de la migration.

## 5. Les livraisons

Rien de ce que l'étape 6 change ne se voit à l'écran ni dans une note. Chaque livraison passe la porte complète, et ce
qui est prêt en même temps la passe ensemble.

| | livraison | contenu |
|---|---|---|
| 6-A | le code que le site expédie | le peintre des notes et le kit des dessins des assemblages à leur place (lignes 5 et 6) ; les exemples publiés séparés de leur validation (ligne 7) ; les noms qui disent « A4 » (ligne 8). Avec elle : le complément de l'étape 5 |
| 6-B | autour du site | ce que la construction lit quitte `site/maquettes/` (ligne 3). Le reste de ce qui était prévu ici est instruit et RESTE : voir § 6 |
| 6-C | le dépôt distant | la liste des branches gravée, puis les branches déjà contenues dans `main` supprimées (ligne 9) |

## 6. Ce qui n'est PAS dans l'étape 6

Quatre déplacements étaient au constat (§ 2) ; instruits le 29/12/2026, ils ne se font pas. La règle du § 3 décide :
on renomme ce qui trompe, pas ce qui est seulement perfectible.

- Les deux dossiers d'outils (ligne 1). `tools/` porte les six scripts qui ÉCRIVENT des mesures (transcriptions,
  validations croisées) : douze mesures datées et une donnée du site les nomment par leur chemin, et ces scripts
  impriment ce chemin dans ce qu'ils produisent. Les déplacer, c'est fausser des écrits qui ne se réécrivent pas.
- Les maquettes d'avant le site (ligne 4). Elles ne sont pas mortes : `pages/projets.html` et `pages/equipe.html`
  sont le dessin de pages que le site cite encore (`PROJETS_EQUIPE.md` § 4), pour un chantier en attente. Leur suite
  les garde. Constat du 29/12/2026, non corrigé : les six pages du dépôt ne sont plus celles que le générateur
  produit aujourd'hui (elles n'ont pas été régénérées depuis des changements antérieurs).
- `tests/test_export_pdf_ndc.py` (ligne 8). Relu : la suite contrôle bien l'export PDF de la mise en page `ndc_pdf`.
  Son nom dit ce qu'elle fait ; treize documents la nomment.
- Les deux données de la racine (`beton_classes.json`, « Tableau armature.png ») : ce sont les fichiers du BUREAU,
  déposés là par lui. Le bureau ouvre lui-même le premier pour changer ses classes, et les documents de l'écran le
  nomment ; la seconde est l'image que la suite épingle par son empreinte (« si le bureau remplace l'image, ce test
  rougit »). Leur place à la racine ne trompe personne : elles restent (instruit le 29/12/2026).
- Réunir les moteurs jumeaux des assemblages : l'étape 7, avec la relecture (`MIGRATION_ETAPE_5.md` § 5).
- Relire le calcul, norme par norme, et les commentaires qui racontent encore l'ancien écran : l'étape 7.
- Ranger les suites par module dans des sous-dossiers : 305 suites sont nommées par leur chemin dans le lanceur, ses
  témoins et des centaines de lignes de documents. Le préfixe de leur nom les range déjà.

## 7. Journal

- 29/12/2026 — le plan est écrit, pendant le contrôle des deux livraisons de l'étape 5. L'inventaire est fait sur
  `6dcba7cc`.
- 29/12/2026 — 6-A est ÉCRITE sur la branche `rs/mig6-rangement`, PAS en ligne : elle attend la construction du
  site, le témoin d'identité entier et la porte complète. Trois commits, chacun avec sa preuve :
  - `dbe195fe` — le kit des dessins devient `acier/assemblages/schemas_kit.py`, le peintre des notes
    `acier/assemblages/schemas_peintre.py` ; `doubles_cornieres/schemas.py` ne garde que ses vues. Les 1 445 lignes
    de l'ancien fichier se retrouvent toutes (967 + 478), dans le même ordre ; le peintre ne change que son import.
  - `09b6d68f` — `a4`, `dim_a4`, `texte_a4`, `SOUS_RESERVE_A4` deviennent `note_type`, `dim_type`, `texte_type`,
    `SOUS_RESERVE_TYPE` (trois fichiers) : des noms seulement, aucun texte, aucune valeur.
  - `1f59a00b` — chaque famille garde un `exemples.py` (ce que l'écran charge) ; la validation devient
    `tests/bancs_assemblages/<famille>.py`, qui lit titres et saisies dans `exemples.py`. Le site perd 2 009 lignes
    de code, les tests en gagnent 2 233 (comptées sur le commit) : rien n'est supprimé. Les neuf bancs rejouent à
    l'identique (58 cas) et l'écran propose les mêmes 53 exemples. La preuve a TROUVÉ un exemple ajouté après coup à
    une liste (`BENCH.append`), que l'outil de découpe ne voyait pas : corrigé avant d'écrire.
  Contrôles communs aux trois : les sept moteurs rendent les mêmes résultats sur leurs défauts, les 59 parcours
  d'écran du témoin d'identité des assemblages sont identiques, l'analyseur ne rend aucune remarque neuve. Deux
  rouges ATTENDUS jusqu'à la construction (`test_taille_du_code`, `test_note_a3` : un contrôle chacun lit les paquets
  construits, qui nomment encore les fichiers partis).
- 29/12/2026 — 6-B est ÉCRITE sur la même branche, PAS en ligne. Les familles, les noms et les pictogrammes des
  modules, le logo et les icônes vivent dans `site/web/modules_site.py` (101 lignes) et `site/icones/` (72 icônes et
  leur licence) ; la construction du site ET le générateur des maquettes les lisent là. Le générateur passe de 750 à
  680 lignes et n'est plus compté dans le site (la construction ne le charge plus) : il rejoint les outils. Preuve
  faite : les objets lus sont les mêmes (72 icônes, 21 pictogrammes, 21 modules dans 3 familles) ; l'ancien et le
  nouveau générateur produisent les six mêmes pages, à l'octet. Reste dû : la construction du site, dont les pages
  doivent sortir identiques à l'octet.
- 29/12/2026 — 6-B, la preuve par la construction : deux constructions, sur `a027c474` et sur `4ea573e4`. Les 28 pages ne
  diffèrent que par le jeton de construction ; `versions.js`, `note.zip`, les scripts, les feuilles de style et les
  polices sont identiques à l'octet ; `moteur.zip` garde ses 491 fichiers, deux changent par leurs commentaires.
- 29/12/2026 — le propriétaire demande de mettre en ligne ce qui est prêt et de supprimer les branches périmées. La partie
  visible de la charte de l'écran (étape 4) rejoint la branche (`5b1b514e`). 6-C : le relevé des branches est écrit
  (`mesures/2026-12-29_branches.md`) ; leur suppression est REFUSÉE à la session par ses deux accès (erreur 403 à la
  poussée ; puis, avec l'accord du propriétaire, erreur 403 à l'interface de GitHub) : elle revient au propriétaire,
  depuis son compte.
- 29/12/2026 — UNE porte pour l'étape 5, son complément, 6-A, 6-B et la partie visible de la charte, sur `1dff41a1` (le
  site construit : `6e29986c`). Les suites : 293 vertes sur 295 au premier passage, deux qui suivent le rangement
  (corrigées `980a1c19`, `c428ff1f`). Le navigateur : 94 morceaux verts sur 95 ; il TROUVE un débord de 1 px du tableau
  des armatures sur un écran de 1440 px, dû à la partie visible de la charte et corrigé (`691554ea`). Les notes PDF : 3
  328, aucune ne change (registre réécrit, `70e47214`) ; les dix gardes sont vertes (642 contrôles). Les suites TROUVENT
  ensuite que le site construit n'avait pas suivi la feuille corrigée : il est reconstruit (`350c5528`). La mesure :
  `mesures/2026-12-29_rangement.md`.
