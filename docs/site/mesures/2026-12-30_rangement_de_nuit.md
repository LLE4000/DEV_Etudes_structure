# Le rangement de nuit : les restes, les petites copies, trois gros écrans, l'ouverture des pages

*MESURE datée du 30/12/2026 — elle ne se réécrit pas.* Elle dit ce que la branche `rs/nuit-rangement` change, comment
chaque changement est prouvé, et ce que rend le contrôle passé UNE fois pour les cinq parties. Le plan est celui de
l'audit d'après migration (`SUITE_DU_CHANTIER.md`, « Après la migration », A2 à A6).

## Conditions

- Dépôt `LLE4000/DEV_Etudes_structure`, branche `rs/nuit-rangement`. Avant : la version en ligne, `0045f1b0` (site
  `817ca235ae75fe71`). Après : `0204521f` (site `ef1398f509c7adc1`).
- La demande du propriétaire, le 30/12/2026 : « est-ce que tu peux regrouper des lots faciles à faire […] parce que les
  vérifications, elles prennent du temps ». D'où un seul contrôle pour les cinq parties. A1 (les moteurs jumeaux des
  assemblages) n'en est pas : c'est un travail sur le calcul, qui se fait à part.
- Machine de la session : quatre cœurs, Python 3.12.3. Relevés du 30/12/2026, à partir de 19 h UTC, et de la nuit qui suit.
- Les outils de découpe et de preuve sont jetables, hors du dépôt ; ce document dit leur méthode.

## A. Ce qui change, commit par commit, et sa preuve

| commit | ce qu'il fait | sa preuve |
|---|---|---|
| `aba6e107` | A2 : 127 imports, variables et textes formatés inutiles retirés du site, 82 des tests et des outils ; le kit des notes PDF ne garde que ce que le site emploie ; l'outil de démonstration `ndc_pdf/build.py` part | les 22 témoins d'identité, verts sur ce commit ; la note de référence comparée (38 contrôles) |
| `783ac78d`, `27da42eb` | A3 : ce qui était écrit plusieurs fois l'est une fois — les gestes sur la liste des éléments (`api_web/elements.py`), le nom et l'identification d'une note (`note_commune.py`), les formules d'armatures de la dalle, de la prédalle et de la poutre (`formules_ba.py`), les traits des dessins (`traits.py`), le gabarit des notes A3 et A4 paysage (`ndc_pdf/gabarit.py`) | 11 856 dessins d'enrobage et 10 332 de dalle et de prédalle comparés à la version en ligne : aucun ne change ; les témoins et les notes, § D |
| `714cc8d1` | A4 : le plancher, les soudures et le sol en fichiers par sujet ; A6 : deux contrôles du navigateur rendus stables ; des branches que rien n'alimentait retirées, d'autres éprouvées (`tests/test_branches_rares.py`, 20 contrôles) | un déplacement mécanique ; chaque nom employé dans un fichier y est défini ou importé (contrôle de tous les noms du dépôt) |
| `38d7ac44` | A5 : les contours des profilés se construisent sans `numpy` (`acier/profiles/contours.py`) ; le second lecteur du catalogue et ses tables recopiées partent (`rdm/section_profils.py`) | les 1 419 profilés du catalogue : 355 214 points de contour, aucun écart, au dernier bit ; 62 profilés recalculés, aucun écart |
| `d188bd0f` | deux contrôles suivent le découpage | leurs suites, vertes |
| `5db7b011` | le site reconstruit | § C et § D |
| `00e5a6fb` | le contrôle raccourci : dans 17 suites, une erreur volontaire s'arrête au premier contrôle qui la voit (`tests/mutations.py`) | les mêmes comptes, suite par suite ; `docs/TESTS.md` |
| `f9c0f3f8`, `ed6b5b50`, `150286c8` | neuf suites suivent ce rangement | § D |
| `221860b5` | le défaut que le contrôle a trouvé dans l'enrobage, corrigé ; le site reconstruit | § D |
| `0204521f` | ce que le navigateur a trouvé : le catalogue s'ouvre sans `numpy`, lui aussi ; le site reconstruit | § D |

**Une trouvaille, corrigée avant tout contrôle.** Une constante retirée des croquis (A2) servait encore à la légende du
flux, dans la note d'une soudure. Le contrôle des noms l'a vue ; elle est remise là où elle sert (`38d7ac44`).

**Laissé tel quel, exprès** : les deux fichiers des fondations de grues qui suivent le classeur du bureau ligne à ligne
(`beton/fondation_grue/classeur.py`, `formules.py`), les messages qui diffèrent par une décision du bureau, et les copies
nommées qu'un test lie. Les deux écrivains de classeurs Excel (PG1, `AMELIORATIONS_PAR_MODULE.md`) attendent un troisième
classeur.

## B. Les lignes

Mesurées par l'outil du dépôt (`outils/taille_du_code.py`), sur le site construit ; le tableau par module est dans
`TAILLE_DU_CODE.md`.

| | en ligne (`0045f1b0`) | après (`0204521f`) | écart |
|---|---:|---:|---:|
| le site | 152 757 | 151 186 | −1 571 |
| les outils | 16 996 | 16 993 | −3 |
| **hors tests** | **169 753** | **168 179** | **−1 574** |
| les tests, à part | 151 424 | 151 571 | +147 |

Le découpage des trois écrans ne retire rien : il ajoute à chaque nouveau fichier son en-tête et ses imports. Le plus long
des trois passe de 2 974 lignes à 1 331, commentaires compris.

## C. Les versions et les paquets

- Les 20 modules changent de version : les dessins, les gestes et les notes que ce travail réunit servent à tous. Leur
  calcul ne change pas (§ D). Leur marque « Vérifié » tombe ; elle se repose après la mise en ligne.
- `moteur.zip` : 491 fichiers et 3 800 754 octets, puis 507 et 3 805 188 (seize fichiers naissent, aucun ne part).
  `note.zip` : 140 fichiers des deux côtés, 2 262 747 puis 2 256 113 octets.
- Les 28 pages ne diffèrent que d'une ligne chacune, leur jeton de version.
- **L'ouverture** : dix clés chargeaient `numpy` d'emblée, il en reste cinq (`corniere`, `garde_corps`, `plancher`,
  `saf`, `soudures`), qui s'en servent pour calculer. Le flambement, le choix de profilé, le catalogue et les
  bibliothèques Acier et « Autres » s'en passent ; la note PDF du profilé aussi. Le catalogue le charge à la demande, au
  premier profilé personnalisé.

Mesurée sur le poste de la session, cinq fois chaque version, à tour de rôle (la médiane, en millisecondes, entre
l'ouverture de la page et le premier résultat) :

| page | première visite, avant | après | visites suivantes, avant | après |
|---|---:|---:|---:|---:|
| Flambement | 2 666 | 2 018 | 2 124 | 1 559 |
| Choix de profilé | 3 080 | 2 511 | 2 392 | 1 934 |
| Catalogue des profilés (mesuré à part, après sa correction) | 2 730 | 2 164 | 2 207 | 1 622 |
| Poutres béton armé (témoin : `numpy` n'y était déjà pas) | 1 979 | 2 118 | 1 562 | 1 532 |

De 0,46 à 0,65 s de moins, et 2,8 Mo de moins à télécharger la première fois. Le témoin donne le
bruit de la mesure : 0,14 s.

## D. Le contrôle

**Une passe arrêtée exprès.** Le premier contrôle, lancé sur `5db7b011`, a été arrêté après 17 minutes, sans rouge :
plusieurs suites rejouaient tous leurs contrôles à chaque erreur volontaire. Elles s'arrêtent maintenant au premier
contrôle qui la voit (`00e5a6fb`, `docs/TESTS.md`), et le contrôle est reparti de là.

**Les suites, sur `00e5a6fb`** : 286 vertes sur 297, 21 484 contrôles, 289 suites jouées et 8 inchangées, 6 361 s. Les
onze rouges, un par un :

| suites rouges | ce que c'était | classe |
|---|---|---|
| `test_identite_bibliotheques`, `test_identite_catalogue`, `test_identite_gabarits`, `test_api_web_bibliotheque_profils` | un trait qui commençait à « −0 » s'écrit « 0 » dans le dessin (217, 1 951 et 1 réponses) ; au signe de zéro près, 10 681 réponses comparées, aucune différente | la suite SUIT |
| `test_api_web_fondation_grue`, `test_designation`, `test_sol_moteur`, `test_sol_cotes`, `test_jauges_couleurs` | elles lisaient un texte ou un module qui a déménagé | la suite SUIT |
| `test_platine_manuelle` | un chronomètre de 1,5 s dépassé (1,95 s), la machine étant chargée | ni l'un ni l'autre |
| `test_api_web_enrobage` | **un refus perdu** : le rang illisible d'un élément (« abc ») n'était plus refusé, le premier élément s'ouvrait | **a TROUVÉ** |

Le défaut de l'enrobage venait de ce travail (A3) et n'a jamais été en ligne ; l'écran n'envoie que des rangs entiers. Il
est corrigé (`221860b5`), et les 113 messages de refus déplacés ou retirés par le rangement ont été recomptés sur tout le
site : aucun ne manque.

**Le navigateur**, sur le site construit (version `ef1398f509c7adc1`) : les 95 morceaux du parcours, 8 643 contrôles verts et
un rouge. Ce sont les 8 644 contrôles d'avant, au nom près pour 89 d'entre eux : le nombre d'étiquettes d'un dessin de
soudure quitte le nom de son contrôle (A6). Le rouge instable du passage précédent — un texte photographié avant d'être
peint — est vert. Le rouge de celui-ci **a TROUVÉ** : le manifeste faisait charger `numpy` à l'ouverture du catalogue, alors
que sa première page s'en passe. Les résultats étaient justes, la page attendait pour rien. Corrigé (`0204521f`) : le
manifeste nomme les modules dont l'OUVERTURE charge `numpy`. Le morceau rouge (« formats », 2 377 contrôles) et
« ouverture » (103) sont verts sur le site reconstruit.

**Le passage final** (31/12/2026) :

- **Les suites**, sur `acd4426b` : 295 vertes sur 297 (84 jouées, 213 inchangées, 3 309 s). Trois contrôles rouges, dans
  `test_moteur_partage` et `test_api_web_saf` : des limites de temps lues à l'horloge, dépassées pendant que des travaux de
  fond chargeaient la machine. Ni l'un ni l'autre. Elles se jugent maintenant au temps de calcul (`4bf50ccc`,
  `docs/TESTS.md`), et l'état livré rend **297 suites vertes sur 297, 21 625 contrôles**.
- **Les notes PDF** : au premier passage, 168 notes de soudures refusées, parce que l'outil des essais appelait encore une
  fonction interne avec un argument que le rangement a retiré (`0a45281f`). Au second, 213 notes sous un autre nom dans la
  liste des notes attendues : ce nom est tiré des arguments de l'appel ; une à une, les mêmes octets. Deux fois, la suite
  SUIT ; le site ne passe pas par là. À la fin : les dix gardes vertes (643 contrôles) et 3 328 notes, dont 3 300
  identiques à l'octet à celles du site en ligne et 28, des assemblages, qui ne diffèrent que par la date du jour.
- **Les noms des contrôles** : 21 672 avant, 21 695 après. 14 sont perdus, tous réécrits : leur énoncé a changé (`numpy` à
  l'ouverture d'une page, une seule source au lieu d'une copie tenue, une limite « de calcul »).

## E. Ce qui reste

- **A1**, les moteurs jumeaux des assemblages (un moteur par famille pour ses deux appuis) : 1 000 à 1 500 lignes. C'est
  un changement dans le calcul : il se fait seul, avec sa relecture.
- **A7 et A8**, les outils et les maquettes : ils attendent l'avis du propriétaire.
