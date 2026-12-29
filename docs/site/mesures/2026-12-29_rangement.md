# Étape 6 : le rangement, avec le complément de l'étape 5 et la partie visible de la charte — la porte commune

*MESURE datée du 29/12/2026 — elle ne se réécrit pas.* Elle dit ce que la branche `rs/mig6-rangement` change, comment
chaque changement est prouvé, et ce que rend la porte passée UNE fois pour tout ce qui va en ligne ensemble : les deux
livraisons de l'étape 5, leur complément, l'étape 6 et la partie visible de la charte de l'écran.

## Conditions

- Dépôt `LLE4000/DEV_Etudes_structure`, branche `rs/mig6-rangement`. Avant : `c408c81a`, la tête de l'étape 5 (le code de
  `6dcba7cc`). Après : `1dff41a1`, que la porte fait suivre de cinq commits (§ D) : trois corrections (`980a1c19`,
  `c428ff1f`, `691554ea`), le registre du corpus des notes (`70e47214`) et le site reconstruit (`350c5528`). Ce site ne
  diffère de celui que le navigateur a parcouru en entier (`6e29986c`) que par le jeton de version de ses 28 pages et de
  son manifeste.
- La demande du propriétaire, le 29/12/2026 : « S'il y a des choses à mettre en ligne, tu les mets en ligne. » Elle vaut
  accord pour la partie visible de la charte de l'écran, qui l'attendait, et décide du regroupement : une porte, une mise
  en ligne.
- Machine de la session : quatre cœurs, Python 3.12.3 ; les suites dans l'environnement sans Streamlit. Relevés du
  29/12/2026, entre 16 h 30 et 22 h 15 UTC.
- Les outils de découpe et de preuve sont jetables, hors du dépôt ; ce document et le journal du plan
  (`MIGRATION_ETAPE_6.md`, § 7) disent leur méthode.

## A. Ce qui change, commit par commit, et sa preuve

| commit | ce qu'il fait | sa preuve |
|---|---|---|
| `2fab2217` | le complément de l'étape 5 : les aides recopiées d'un moteur d'assemblage à l'autre deviennent des fabriques communes (`acier/assemblages/moteur_commun.py`, le kit des schémas) | arbres de syntaxe égaux ; les sept moteurs rendent les mêmes résultats sur leurs défauts ; 59 parcours d'écran du témoin d'identité identiques (`MIGRATION_ETAPE_5.md`, § 5) |
| `dbe195fe` | 6-A : le kit des schémas et le peintre des notes ont leur fichier (`schemas_kit.py`, `schemas_peintre.py`) | les 1 445 lignes de l'ancien fichier se retrouvent toutes, dans le même ordre |
| `09b6d68f` | 6-A : quatre noms ne disent plus « A4 » | des noms seulement : aucun texte, aucune valeur |
| `1f59a00b` | 6-A : la validation des exemples publiés des assemblages quitte le site pour `tests/bancs_assemblages/` ; chaque famille garde un `exemples.py` | les neuf bancs rejouent à l'identique (58 cas) ; l'écran propose les mêmes 53 exemples |
| `4ea573e4` | 6-B : la construction du site ne lit plus le dossier des maquettes (`site/web/modules_site.py`, `site/icones/`) | mêmes objets lus (72 icônes, 21 pictogrammes, 21 modules dans 3 familles) ; deux constructions, ci-dessous |
| `5b1b514e` | la partie visible de la charte de l'écran : 37 réglages de taille rangés, ramenés à 35 par le navigateur (`691554ea`, § D ; `2026-12-29_charte_ecran_visible.md`, § J) | la garde de la charte (26 contrôles) ; le navigateur, § D |

**6-B, la preuve par la construction** : le site est construit deux fois, sur `a027c474` (avant) et sur `4ea573e4`
(après). Les 28 pages ne diffèrent que par le jeton de construction, une ligne chacune ; `versions.js`, `note.zip`, les 44
scripts, les 28 feuilles de style et les 13 polices sont identiques à l'octet ; `moteur.zip` garde ses 491 fichiers, dont
deux changent par leurs commentaires (`api_web/icones.py`, `api_web/registre.py`).

## B. Les lignes

Mesurées par l'outil du dépôt (`outils/taille_du_code.py`), sur le site construit ; le tableau par module est dans
`TAILLE_DU_CODE.md`.

| | étape 5 (`c408c81a`) | étape 6 (`1dff41a1`) | écart |
|---|---:|---:|---:|
| le site | 155 705 | 153 077 | −2 628 |
| les outils | 16 475 | 16 996 | +521 |
| **hors tests** | **172 180** | **170 073** | **−2 107** |
| les tests, à part | 149 236 | 151 246 | +2 010 |
| tout le dépôt | 321 416 | 321 319 | −97 |

**L'étape 6 range, elle ne réduit pas.** Ce qui quitte le site n'est pas supprimé : la validation des exemples publiés
rejoint les tests, le générateur des maquettes — que la construction ne charge plus — rejoint les outils. Ce qui part
vraiment tient au complément de l'étape 5 et à 24 lignes de réglages de la charte ; le rangement, lui, ajoute les neuf
fichiers d'exemples et le catalogue des modules.

Les trois commits de correction qui suivent `1dff41a1` n'ajoutent aucune ligne de code : quatre lignes de commentaire
(deux dans une feuille de style, deux dans des suites). L'outil, rejoué sur `691554ea`, rend les mêmes totaux.

## C. Les versions et les paquets

- Six modules changent de version face à la tête de l'étape 5 : `assemblages`, `corniere`, `fondation_grue`,
  `garde_corps`, `plancher`, `soudures`. Le nom d'un fichier entre dans l'empreinte d'un module, et des fichiers qu'ils
  chargent ont pris leur nom ; leur calcul ne change pas (les témoins d'identité, § D).
- Face à la version en ligne, 18 modules sur 20 changent, comme à l'étape 5 : tous sauf `age` et `armatures`. Leur marque
  « Vérifié » tombe ; elles se reposent à la fin de la migration.
- `moteur.zip` : 489 fichiers et 3 859 718 octets à l'étape 5, 491 et 3 807 224 ici. `note.zip` : 140 fichiers des deux
  côtés, 2 263 466 puis 2 263 302 octets.
- La version du site, après sa reconstruction (`350c5528`) : `915c52c8cc382fff`.

## D. La porte commune

Les mêmes trois passes qu'à chaque mise en ligne — les suites, les notes PDF, le navigateur —, une fois. Les suites et le
navigateur jouent sur `1dff41a1` et son site construit ; ce qu'ils trouvent est corrigé dans trois commits, et ce que
chaque correction touche est rejoué. Les notes PDF sont refaites sur la tête corrigée ; le site est reconstruit.

- **Les suites** (sur `1dff41a1`, quatre processus) : 293 suites vertes sur 295 ; 21 370 contrôles verts, 2 rouges ; 242
  suites jouées en 5 022 s, 53 inchangées depuis leur dernier vert. Les deux rouges sont classés « la suite SUIT », aucun
  ne trouve de défaut du site : `tests/test_api_web_eclisses.py` (une mutation citait une ligne que 6-A a réécrite ;
  corrigée `980a1c19` ; 109 contrôles verts) et `tests/test_api_web_soudures.py` (elle remplaçait une fonction du kit des
  schémas dans son ancien fichier ; corrigée `c428ff1f` ; 205 contrôles verts).
- **Le navigateur** (le site construit de `6e29986c` ; 95 morceaux, quatre à la fois, 4 101 s) : 94 morceaux verts ; 8 642
  contrôles verts, 2 rouges, dans `boites · armatures`, rouges encore au rejeu du morceau seul. Classé : le harnais a
  TROUVÉ. Sur un écran de 1440 px, le tableau des armatures dépasse son cadre de 1 px ; deux des tailles rangées par la
  partie visible de la charte reviennent à 9,5 px (`691554ea` ; `2026-12-29_charte_ecran_visible.md`, § J). Les trois
  morceaux de la page, rejoués : 14, 22 et 56 contrôles verts. Face au parcours de la version en ligne, les 8 644
  contrôles portent les mêmes noms, chiffres neutralisés. Un autre écart, classé « ni l'un ni l'autre » : un contrôle des
  soudures, vert, lit 14 vues au lieu de 15 à la tablette couchée ; ce compte varie déjà d'un format à l'autre dans le
  parcours de référence.
- **Les notes PDF** (refaites sur `c428ff1f` — le corpus dépend de chaque fichier de code, suites comprises ; 1 082 s) : 3
  328 documents et 31 refus. Face au corpus de la version en ligne (livraison 4-B), documents appariés par leur nom : 3
  329 de même nom — 3 298 PDF identiques à l'octet, aucun différent, 31 refus au même texte ; 26 noms partis, 30 nés. De
  ceux-là, 24 sont le même PDF, à l'octet, sous un autre nom (le nom d'un document porte l'empreinte de sa demande) : 2 à
  l'étape 5, et 22 notes « cas » à l'étape 6 (21 de `test_note_garde_corps`, 1 de `test_note_identification`). Restent les
  2 partis et les 6 nés de l'étape 5 (`2026-12-29_notes_retirees_et_copies.md`, § E). Face au corpus de la tête de l'étape
  5 : 3 328 documents des deux côtés, 3 306 PDF de même nom identiques à l'octet, aucun différent, et les 22 autres
  retrouvés à l'octet sous leur nouveau nom. **L'étape 6 ne change aucune note.**
- **Le registre des documents attendus** est réécrit par son outil (`tests/outils_notes/ecrire_registres.py --documents
  --accepter-perdus`), dans un commit à part (`70e47214`) : 3 328 documents, 31 refus. La garde qui compte les documents
  avait rougi sur les documents partis (3 324 attendus, 3 328 rendus ; 47 contrôles verts, 1 rouge) : classé « la suite
  SUIT », par la preuve ci-dessus.
- **Les dix gardes des notes** (sur `70e47214`) : vertes, 642 contrôles — 48 pour la garde des coupures, 594 pour les neuf
  autres.
- **Les suites, rejouées sur `70e47214`** (ce que les corrections touchent : 50 suites jouées en 664 s, 245 inchangées) :
  291 vertes sur 295 et quatre rouges, 33 contrôles (`test_site_web` 29, `test_apercus` 2, `test_api_web_bibliotheque` 1,
  `test_api_web_bibliotheque_acier` 1). Classé : la suite a TROUVÉ. La version du site est l'empreinte de ses fichiers
  publiés, feuilles de style comprises ; la correction du tableau des armatures avait changé une feuille sans
  reconstruire, et les 28 pages portaient la version d'avant. Le site est reconstruit (`350c5528`) : chaque page change
  d'une ligne, son jeton de version (`1ab3d48994a9bfc9` devient `915c52c8cc382fff`), et le manifeste de même ;
  `moteur.zip`, `note.zip` et `versions.js` sont identiques à l'octet. Les quatre suites, rejouées : 329, 92, 148 et 169
  contrôles verts.
- **Le navigateur, sur le site reconstruit** : huit morceaux (`garde`, `sonde`, `pilote`, `piege`, `telecharger` et les
  trois de la page des armatures), 291 contrôles verts, aucun rouge.
- **Comptabilité des noms de contrôles** (sur `70e47214`, chiffres neutralisés). Propre à l'étape 6, face à la tête de
  l'étape 5 : 6 noms perdus et autant de nés, dans trois suites dont un nom cite un mot ou un fichier renommé —
  `test_api_web_assemblages_poteau` (3 : « benchmark » devient « exemples »), `test_designation` (1 : la liste des
  modules), `test_grilles` (2 : le fichier du kit des schémas). Face à la version en ligne : 153 perdus, soit les 146 de
  l'étape 5, ces 6, et un nom de la garde des coupures réécrit à l'étape 5 (`3f5ffff0`). Les quatre suites rouges de cette
  passe sont hors de ce compte : la passe finale le refait.
- **La passe finale** se joue sur le commit qui porte ces documents, avant la mise en ligne : les suites que le site
  reconstruit et les documents touchent, puis les dix gardes. Son résultat est dit au journal de la livraison suivante.

## E. Ce qui reste

- **6-C, les branches du dépôt distant.** Le relevé est écrit (`2026-12-29_branches.md` : 59 branches sur 65 sont
  périmées). Leur suppression est REFUSÉE à la session, par ses deux accès : la poussée d'une suppression (erreur 403),
  puis, avec l'accord du propriétaire (« Oui tu peux supprimer », 29/12/2026), l'interface de GitHub (erreur 403 :
  l'écriture n'y est pas permise à la session). Avant l'essai, les 59 branches sont revérifiées une à une : aucune n'a
  bougé depuis le relevé. Rien n'est supprimé ; la suppression revient au propriétaire, depuis son compte.
- **Constaté, pas touché** : les six pages de maquettes versées au dépôt ne sont plus celles que leur générateur produit
  (elles l'étaient déjà avant 6-B) ; les aides des exemples dans `acier/assemblages/materiau.py`, que seuls les bancs
  lisent encore. Ils vont à l'audit d'après la migration.
- **Les moteurs jumeaux des assemblages** (un moteur pour deux appuis, environ 1 000 lignes) : à l'étape 7, famille par
  famille, avec la relecture norme par norme (`MIGRATION_ETAPE_5.md`, § 5).
