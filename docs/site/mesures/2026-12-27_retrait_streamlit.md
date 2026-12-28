# Le retrait de Streamlit : ce qui part, ce qui est gardé, comment c'est prouvé — mesure du 27 et du 28/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Étape 3 de la migration vers le seul
site (`docs/site/SUITE_DU_CHANTIER.md`, « La migration vers le seul site ») : retirer du dépôt l'application Streamlit —
ses écrans, ses suites, ses outils — sans rien changer à ce que le site calcule, affiche et imprime. La liste opposable de
ce retrait est `docs/site/MIGRATION_STREAMLIT.md` (§ 6, cochée au § 8 du même document) ; l'outil du gel et ses règles :
`docs/TESTS.md`, « La parité gelée ».

## Conditions

- **Code de référence** : la version en ligne du 27/12/2026, commit `a5c3cf62` (étape 2 de la migration). C'est le
  DERNIER commit qui contient les écrans Streamlit : il reste dans l'histoire de `main` et de la branche de production,
  un hachage ne bouge pas. Sur ce commit, la batterie est verte en entier : 303 suites sur 303 (27/12/2026).
- **Ordre** : chaque gel et chaque relevé a été pris sur ce commit, AVANT toute modification d'un fichier que le site
  charge. Le code du site n'a été touché qu'ensuite (§ F), et les gels doivent alors rester identiques.
- **Machine** : quatre cœurs, Python 3.12.3, numpy 2.5.5, reportlab 5.1.0, pymupdf 2.3.

## A. Ce qui part : 101 fichiers

| quoi | fichiers |
|---|---:|
| l'entrée de l'application : `streamlit_app.py` | 1 |
| les écrans de `modules/` (accueil, navigation, liaison, et les 20 pages : poutre, dalle, prédalle, cornière, garde-corps, poutre bois, armatures, âge du béton, choix de profilé, flambement, catalogue, enrobage, rigidité du sol et ses trois fichiers, taux d'armature, assemblages, charges de plancher, soudures) | 23 |
| les écrans des assemblages sous `acier/assemblages/` (interface, saisie, onglets, export du texte, rapport détaillé de chaque configuration ; la carte et les pièces communes de l'écran) | 36 |
| l'ancien moteur du choix de profilé (`acier/choix_profil/`), que seule sa suite chargeait | 4 |
| les morceaux d'interface restés dans `acier/` (le composant du dessin cliquable, 3 ; la méthode et la note de l'écran de la cornière, 2 ; le dessin de l'écran du catalogue, 1 ; la page de projet des assemblages, 1) | 7 |
| l'extracteur des maquettes, qui pilotait l'écran des poutres (`site/maquettes/extraire_donnees.py` ; § E, 4) | 1 |
| les images de l'application (`assets/`) | 10 |
| les scripts de captures de l'écran Streamlit (`tools/captures_*.js`) | 5 |
| les suites qui ne contrôlaient que des écrans Streamlit, ou l'ancien moteur du choix de profilé | 14 |
| **en tout** | **101** |

Restent, parce que le site les charge : `modules/export_pdf.py`, `modules/export_pdf_dalle.py` et `modules/treillis.py`
(les notes PDF des poutres, des dalles et des prédalles), les lecteurs des anciens fichiers que le site ouvre encore
(`api_web/poutre_streamlit.py`, la reprise d'un `raideur_sol.json`) et `Tableau armature.png`. Restent aussi les lecteurs
des anciens fichiers des dalles et des prédalles (`beton/dalle/fichier.py`, `beton/predalle/fichier.py`) : le site ne
les appelle plus, mais trois suites construisent leurs cas par eux. Leur sort se décide aux étapes suivantes de la
migration (`docs/site/MIGRATION_STREAMLIT.md`, § 8.4).

## B. La parité gelée : 15 gels, 3 733 empreintes

Les suites de parité comparaient, cas par cas, ce que le site donne à ce que l'écran Streamlit donnait. L'écran parti,
elles comparent ce que le site donne à l'EMPREINTE de ce qu'il donnait le jour du retrait, quand la comparaison avec
l'écran était verte sur ces mêmes cas. Une empreinte est un SHA-256 (16 caractères) de la valeur écrite sans perte : les
flottants bit à bit, 1 ≠ 1.0 ≠ True, −0.0 ≠ 0.0, l'ordre des clés indifférent (`tests/parite_gelee/__init__.py`). Un gel
ne s'écrit qu'une fois ; le changer demande une raison écrite, gardée dans le fichier avec les empreintes d'avant
(`revisions`), et la garde `tests/test_parite_gelee.py` tient le sceau du premier jour de chaque gel.

| gel | empreintes | suite | ce qui est gelé |
|---|---:|---|---|
| `api_web_assemblages.json` | 537 | `test_api_web_assemblages.py` | les sept configurations d'origine : résultat entier de l'écran du site sur chaque tirage de la parité (405), paramètres, informations, états neufs |
| `api_web_assemblages_pied.json` | 283 | `test_api_web_assemblages_pied.py` | le pied de poteau (calcul manuel et vérification complète) : parité, bascules d'état, boulons, efforts, répartition |
| `api_web_assemblages_poteau.json` | 867 | `test_api_web_assemblages_poteau.py` | les trois attaches poutre–poteau : parité, paramètres, périmètre, répartition, Tableau 3.3, limites |
| `api_web_soudures.json` | 305 | `test_api_web_soudures.py` | les soudures : la relecture du tableau des cordons, chaque configuration et variante, chaque saisie jouée |
| `catalogue_moteur.json` | 254 | `test_catalogue_moteur.py` | le catalogue des profilés : 236 états de l'écran (listes, nombres, textes, fichiers exportés) et 18 cas de bout en bout |
| `charges_plancher_parite.json` | 793 | `test_charges_plancher_parite.py` | les charges sur plancher : chaque opération extraite de l'écran, sur chaque cas |
| `dalle_moteur.json` | 98 | `test_dalle_moteur.py` | la dalle : données, résultat entier du moteur sur chaque cas, lecture des anciens fichiers, sélecteur de nappe |
| `enrobage_moteur.json` | 89 | `test_enrobage_moteur.py` | l'enrobage : tableaux, fonctions sur toute la grille, résultat entier par lots de 100 éléments, effets de bord des saisies |
| `flambement_moteur.json` | 1 | `test_flambement_moteur.py` | la fonction de flambement de l'application sur toute sa grille (plus de 600 cas, en une empreinte) |
| `maturite_moteur.json` | 56 | `test_maturite_moteur.py` | la maturité : la météo (adresses, constantes, 30 scénarios de requêtes et de réponses) |
| `note_a3.json` | 2 | `test_note_a3.py` | le document de projet des assemblages en A3 (deux assemblages ; les huit du catalogue) |
| `note_assemblages.json` | 51 | `test_note_assemblages.py` | la note des assemblages : le texte de chaque page, la géométrie du récapitulatif, les signets, le titre et l'auteur |
| `poutre_moteur.json` | 163 | `test_poutre_moteur.py` | la poutre : données, résultat entier et taux sur chaque cas, sélecteur d'armatures |
| `predalle_moteur.json` | 95 | `test_predalle_moteur.py` | la prédalle : données, résultat entier sur chaque cas, lecture des anciens fichiers, sélecteur de nappe |
| `sol_moteur.json` | 139 | `test_sol_moteur.py` | la rigidité du sol : base des sols, théorie, imports, les modes 3 à 6, chaque note de la parité |
| **15 gels** | **3 733** | | |

Chaque suite appelle `conclure(chk, GEL, minimum)` : elle rougit si une empreinte diffère, si une clé du gel n'a pas été
rejouée, ou si une clé jouée n'est pas au gel. Les mutations des suites (une formule abîmée, une borne déplacée) sont
jugées contre le gel et doivent toujours rougir.

## C. Les relevés : 6 fichiers

Là où l'écran était lui-même la donnée du contrôle — ce qu'il affichait, ce qu'il écrivait, les états par lesquels il
passait —, ce qu'il donnait a été relevé une dernière fois sur le commit de référence et gardé tel quel :

| relevé | ce qu'il garde | lu par |
|---|---|---|
| `catalogue_etats.json` | les 236 états par lesquels l'écran du catalogue passait (36 cas tirés au hasard, geste par geste, et les cas ciblés) et la fiche au bout de chaque cas | `test_catalogue_moteur.py` |
| `enrobage_ecran.json` | ce que l'écran de l'enrobage affichait sur les 25 cas du bout à bout (lignes de résultat, légende du feu, encadrés, menu des classes) | `test_api_web_enrobage.py` |
| `flambement_chi_ecran.json` | χ et λ̄ de la fonction de flambement de l'application sur les 26 cas du calcul à la main | `test_api_web_flambement.py` |
| `plancher_ecran.json` | ce que l'écran des charges de plancher donnait et que le site ne redonne pas tel quel (arrêts, phrases, propositions, formulaires, listes) | `test_charges_plancher_parite.py` |
| `sol_fichiers.json` | les fichiers que l'écran de la rigidité du sol écrivait (écran neuf, modes 3 à 6, chaque note de la parité) | `test_sol_moteur.py` |
| `soudures_saisies.json` | les 1 328 saisies que la parité des soudures jouait dans l'écran, écrites comme le site les reçoit | `test_api_web_soudures.py` |

Chaque relevé dit ce qu'il est (`quoi`), son commit et sa date ; la garde tient son sceau.

## D. La contre-épreuve : les suites adaptées, rejouées sur le commit qui a encore les écrans

Un gel pris sur un code déjà modifié ne prouverait rien. Les suites ADAPTÉES (celles de ce retrait, avec leurs gels et
leurs relevés) ont donc été rejouées dans une copie du commit `a5c3cf62` — le code en ligne, écrans compris — le
28/12/2026 :

| suite adaptée | contrôles | verts | secondes |
|---|---:|---:|---:|
| `test_enrobage_moteur.py` | 106 | 106 | 10 |
| `test_note_a3.py` | 111 | 111 | 148 |
| `test_flambement_moteur.py` | 144 | 144 | 1 |
| `test_maturite_moteur.py` | 209 | 209 | 21 |
| `test_dalle_moteur.py` | 170 | 170 | 8 |
| `test_predalle_moteur.py` | 152 | 152 | 8 |
| `test_poutre_moteur.py` | 127 | 127 | 1 |
| `test_sol_moteur.py` | 115 | 115 | 10 |
| `test_catalogue_moteur.py` | 44 | 44 | 380 |
| `test_note_assemblages.py` | 46 | 46 | 54 |
| `test_api_web_soudures.py` | 206 | 206 | 5 |
| `test_charges_plancher_parite.py` | 45 | 45 | 37 |
| `test_api_web_assemblages_pied.py` | 129 | 129 | 278 |
| `test_api_web_assemblages_poteau.py` | 132 | 132 | 17 |
| `test_api_web_assemblages.py` | 213 | 213 | 120 |
| `test_api_web_enrobage.py` | 133 | 133 | 1 |
| `test_api_web_flambement.py` | 242 | 242 | 18 |
| `test_charges_plancher_moteur.py` | 116 | 116 | 0 |
| **18 suites** | **2 440** | **2 440** | 1 117 |

Les quinze lignes « parité gelée (…) : N empreintes du site sont celles du jour du retrait de Streamlit — aucune en
écart, aucune du gel laissée de côté » y sont vertes : les 3 733 empreintes sont bien celles du code en ligne.

Et, sur ce même commit, quand l'écran était encore exécuté par les suites d'origine :

- **soudures** : sur chacune des 1 328 saisies relevées (27 variantes), l'écran et le site menaient au même état ;
- **enrobage** : la suite d'origine verte (132 contrôles), ses 25 cas du bout à bout relevés sans une exception ;
- **flambement** : les 26 valeurs de χ et de λ̄ relevées sur la fonction de l'application ;
- **plancher** : la suite d'origine verte (44 contrôles) ; comparaison directe des 793 objets gelés à ceux de l'écran :
  aucun écart hors des 6 propositions de filière en écart NOMMÉ ;
- **catalogue** : les 236 états relevés sur l'écran exécuté par le vrai Streamlit (AppTest) ;
- **sol** : les fichiers « Enregistrer » de l'écran relevés pour chaque note de la parité.

## E. Ce que la conversion a TROUVÉ

1. **Une mutation qui ne s'appliquait plus** (`test_charges_plancher_parite.py`) : elle cherchait dans le fichier une
   ligne qui avait changé ; rien n'était abîmé, et le contrôle « la mutation fait rougir » restait vert à vide. Réparée :
   la suite vérifie désormais que la mutation a bien modifié le texte.
2. **Une section qui sautait en silence** (`test_api_web_enrobage.py`, § 8 « bout à bout ») : l'écran était importé sous
   un `try` ; sans lui, 25 contrôles et une mutation disparaissaient, la suite restant verte. Convertie sur le relevé
   `enrobage_ecran.json` : les 25 cas sont rejoués, et un contrôle exige qu'ils le soient tous.
3. **Un import qui ne mène nulle part ne se voyait pas** : c'est la cause du point 2. Nouvelle garde,
   `tests/test_imports_resolus.py` : chaque import d'un fichier du dépôt, même sous un `try`, un `if` ou dans une
   fonction, doit mener à un fichier ; aucun fichier suivi n'importe `streamlit`.
4. **L'extracteur des maquettes ne marchait déjà plus** (`site/maquettes/extraire_donnees.py`) : il pilotait l'écran des
   poutres, et s'arrêtait de toute façon sur le moteur du garde-corps d'aujourd'hui (une fonction qui rend désormais
   plus de valeurs qu'il n'en attendait). Ni lui ni `donnees.json` n'avaient changé depuis le 06/11/2026. Retiré ; `donnees.json` reste
   l'extrait figé dont les maquettes se dessinent.
5. **Un contrôle écrit pendant ce retrait prenait un dossier vide pour un paquet** (`test_audit_flambement_catalogue.py`,
   FC-06) : un dossier réduit à son cache `__pycache__` n'est pas un paquet. Rouge dans une seule copie de travail
   réutilisée, corrigé avant toute mise en ligne.
6. **La sonde du corpus des notes relevait un générateur retiré** (`tests/outils_notes/sources.py`) : le rapport de la
   page projet de Streamlit (`acier.rapport_projet.generer_rapport`). La sonde SUIT : sa ligne part. La garde, le sommaire
   et le récapitulatif restent au corpus par le document du site, qui les dessine avec les mêmes fonctions.
7. **Des contrôles du CONTENU d'une note étaient partis avec des suites d'écran** — trouvé par la comptabilité des
   contrôles (§ G). Trois suites d'écran (poutre, dalle, prédalle) contrôlaient aussi la note imprimée. 29 de ces
   contrôles valent pour la note du site et y sont RELOGÉS, sous le même nom : 8 dans `tests/test_note_poutre.py`, 21
   dans `tests/test_note_dalle.py` (13 pour la dalle, 8 pour la prédalle). Contre-épreuve : 26 mutations de la note (un
   texte, une section, un format de page), 26 font rougir leur contrôle.
8. **Un contrôle trop large**, trouvé par cette contre-épreuve : « tranchant sans étriers : τ contre τ_adm,I » acceptait
   aussi « τ_adm,II », dont le texte cherché est le début. Le contrôle d'origine avait la même faiblesse. Resserré dans
   les deux contrôles du tranchant (dalle et prédalle).
9. **Vingt contrôles ne tenaient pas à l'écran** — trouvé par un crible de la même comptabilité : pour chaque suite
   d'avant, les contrôles dont l'expression ne dépend d'aucun fichier retiré, ou seulement de valeurs LUES dans la session
   de l'écran. Ils étaient partis avec une partie de suite alors que leur sujet est du code que le site garde. Rétablis
   sous leur nom, sur les valeurs par défaut du moteur : le banc de validation des trois attaches sur poteau (10) ; pour
   le pied de poteau, la ligne qui le décrit, le rédacteur au cartouche et les hypothèses de la note (5) ; pour la
   platine d'about, les hypothèses de la note et ses entrées (4) ; la visibilité de « Grande aile côté » (1, relogé
   dans `tests/test_assemblages_bibliotheques.py`).
10. **Six suites rouges à la batterie jouée sans Streamlit installé** (§ I), toutes classées — aucune n'a trouvé de défaut
    du site. Cinq SUIVENT le code du site : `test_note_a3.py` et `test_note_a3_relecture.py` lisaient le champ `dossier`
    du registre, devenu `paquet` (§ F) ; `test_sol_moteur.py` exigeait le mot « Streamlit » dans deux messages de la
    rigidité du sol, qui disent désormais quoi faire sur le site ; `test_troncatures.py` comptait l'appel de la page
    d'erreur du rapport de Streamlit, retirée — sa liste rétrécit, comme elle le demande ; `test_site_web.py` cherchait
    « bientôt » dans le titre du bouton « Note PDF » grisé, qui dit maintenant « Ce module n'a pas encore de note PDF ».
    La sixième, `test_sonde_notes.py`, est le point 6, déjà corrigé quand la batterie a fini. Les six sont vertes.

## F. Le code du site : ce qui ne pouvait plus marcher, ce qui renvoyait vers Streamlit

Rien de ce que le site calcule ne change. Ce qui change à l'écran : trois textes.

| où | avant | après |
|---|---|---|
| le bandeau du moteur qui ne démarre pas (`js/commun.js`) | « Le moteur n'a pas pu démarrer : … . Si cela persiste, utilisez Streamlit. » | « Le moteur n'a pas pu démarrer : … . » (le bouton « Recharger » reste) |
| « Note PDF » d'un module sans note (`js/etabli.js`, `construire.py`) | « La note PDF arrive bientôt sur le site ; elle reste dans Streamlit. » | « Ce module n'a pas encore de note PDF. » |
| la tuile d'un module absent du site (`construire.py`) | « Ce module n'est pas encore sur le site (il reste dans Streamlit) » | « Ce module n'est pas encore sur le site » |

- **Rigidité du sol** : quatre messages de `sol/` parlaient de l'écran Streamlit, de PyMuPDF ou d'un nom de fonction, et
  l'écran du site les redisait dans ses mots (`api_web/sol._dit`). `sol/` écrit désormais lui-même ces mots ; `_dit` ne
  retire plus que la valeur Python d'une lecture ratée. Les quatre phrases AFFICHÉES sont identiques, au caractère près,
  à celles du commit de référence (comparées dans les deux arbres ; trois sont tenues mot pour mot par
  `tests/test_api_web_sol.py`).
- **Registre des assemblages** (`acier/registre.py`) : une entrée ne désigne plus de module d'écran (`module`, `entree`,
  `charger` retirés) ; `dossier`, déduit de ce module, devient le champ `paquet`. Pour les 8 assemblages, paquet, état,
  disponibilité, titre et nom court sont identiques à ceux du commit de référence (comparés dans les deux arbres).
- **Rapport de projet** (`acier/rapport_projet.py`) : l'assembleur de l'écran Streamlit et sa page d'erreur partent
  (103 lignes : `_module`, `_note_de`, `notes`, `_page_erreur`, `generer_rapport`). Restent les pièces que la note du
  site dessine (garde, sommaire, récapitulatif). `api_web/note_assemblages.py` n'est plus une copie nommée : c'est le
  seul assembleur.
- **En-têtes** : les fichiers qui disaient d'un écran Streamlit qu'il « reste la référence », ou qu'une suite « rejoue
  l'écran », disent ce qui est vrai — l'écran est retiré le 27/12/2026, la suite garde la parité gelée. Docstrings et
  commentaires seulement.
- **Dépendances** (`requirements.txt`) : `streamlit` et `pandas` partent ; `numpy`, qui n'arrivait que par eux, est nommé,
  avec ce que les suites et les outils chargeaient déjà sans que le fichier le dise (`pypdf`, `fonttools`, `pillow`,
  `scipy`, `openpyxl`).
- **Publication** (`outils/publication/synchroniser_depuis_dev.yml`, `docs/PUBLICATION.md`) : ce dépôt ne contenant plus
  l'application, synchroniser le dépôt partagé l'en effacerait. L'outil refuse désormais de pousser sans la réponse
  « l'application en ligne est arrêtée : oui ».

## H. Les versions des modules : 14 changent, 6 restent

La version d'un module est l'empreinte de ce que son calcul charge (`site/web/construire.py`, `versions_modules`) ; une
marque « Vérifié » posée sur une version tombe quand cette version change. Le retrait touche des fichiers que les
calculs chargent — en-têtes, registre des assemblages, messages de la rigidité du sol — sans toucher à un calcul :

| | modules |
|---|---|
| version changée (14) | assemblages, catalogue des profilés, cornières, dalles et prédalles, données béton, enrobage, fondations de grues, garde-corps, charges sur plancher, poutres béton armé, générateur SAF, rigidité du sol, soudures, taux d'armature |
| version identique (6) | maturité du béton, tableau des armatures, poutres bois, flambement, prix des grues, choix de profilé |

Les marques « Vérifié » posées sur ces 14 modules tombent à la mise en ligne. Ce qu'ils calculent n'a pas changé — le
témoin d'identité (§ I) et les gels (§ B) le disent —, mais une marque certifie la relecture d'un code précis : elle se
repose. Les étapes 4 à 7 de la migration toucheront encore ces fichiers ; les marques se reposent à la fin.

## K. Ce qui reste

- **Le second temps de cette étape** : les définitions que plus aucun code du site n'atteint dans les fichiers partagés.
  Relevé du 28/12/2026, par analyse des appels depuis l'entrée du navigateur (`api_web.routeur.traiter`) et le code de
  niveau module : 171 définitions, 2 163 lignes, étaient atteintes avant le retrait et ne le sont plus — dont 63
  (721 lignes) dans les bancs de validation des assemblages, que leurs suites rejouent et qui restent ; les 108 autres
  (1 442 lignes) se relisent une à une : ce qui sert encore une suite ou le corpus des notes reste, et son étape est
  dite (`docs/site/MIGRATION_STREAMLIT.md`, § 8.4). Vérifié et mis en ligne à part.
- **Les marques « Vérifié »** de 14 modules, à reposer à la fin de la migration (§ H).
- **L'hypothèse sur l'application des collègues** (question Q0, jamais tranchée) et la règle qui en découle — arrêter
  l'application en ligne AVANT toute synchronisation du dépôt partagé : `docs/site/MIGRATION_STREAMLIT.md`, § 8.1 et § 8.2.
- **Ce que Streamlit faisait et que le site ne fait pas**, et ce qui reste de lui dans le dépôt jusqu'aux étapes 4 à 6 :
  le même document, § 8.3 et § 8.4. Ces deux listes n'ont qu'une source ; cette mesure ne les recopie pas.
