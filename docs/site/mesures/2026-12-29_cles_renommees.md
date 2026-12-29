# Mesure du 29/12/2026 — une grandeur, un nom : les clés d'état renommées

*Migration vers le seul site, étape 4, livraison 4-B (`../MIGRATION_ETAPE_4.md`, § 7).*

## Conditions

- Dépôt `DEV_Etudes_structure`, branche `rs/mig4b-cles`, commits `be25f3b4` à `474f4c65` ; l'état d'avant est le commit
  `6a3e5cc9` (la charte des notes PDF, livraison 4-D : le même calcul et les mêmes écrans que la version en ligne
  `9e4ff8c0`).
- Machine de travail, 4 cœurs ; Python 3.12.3, reportlab 5.1.0, pymupdf 2.3 (les versions que portent les témoins).
- Les relevés et les contrôles sont du 29/12/2026, entre 05 h 30 et 10 h 45 UTC ; ceux de la porte (§ J), du même jour,
  entre 10 h 50 et 13 h 40 UTC.
- Les outils de travail nommés ici (`remplacer.py`, `cles_lignes.py`, `traduire_photos.py`, `comparer_formes.py`,
  `prouver_identite.py`, `traduire_temoins.py`, `sonde_note_avant.js`) ne sont pas au dépôt : ce sont des outils à
  usage unique. Ce qui dure est dans `api_web/routeur.py` (la table), `tests/test_cles_renommees.py` et
  `tests/noms_d_avant.py`.

## A. Ce qui est renommé

27 clés d'état, dans 5 modules sur 20 — la table est `api_web.routeur.RENOMMAGES`, recopiée au § 7 du plan :

| module | clés | exemple |
|---|---:|---|
| Maturité du béton | 1 | `classe` → `beton` |
| Données béton | 2 | `classe` → `beton`, `nuance` → `fyk` |
| Poutres bois | 1 | `classe` → `bois` |
| Garde-corps | 1 | `classe` → `classe_boulon` (un ancrage) |
| Assemblages métalliques | 22 | `nu_P` → `nuance_P`, `prof_S` → `profil_S`, `g_M2` → `gamma_M2`, `classe` → `classe_boulon` |

Seuls des NOMS changent : aucune valeur, aucun calcul, aucun texte montré.

Dans le code (tests et documents à part) : 81 fichiers, 999 lignes écrites pour 962 retirées — 37 de plus, la table et
sa lecture. Les noms de clés d'assemblage y sont écrits 1 124 fois, `classe_boulon` 138 fois. Les remplacements sont
faits par des outils qui COMPTENT : chaque remplacement est attendu un nombre de fois, et l'outil refuse d'écrire si
le compte n'y est pas ; pour `classe`, qui est aussi un mot de la langue, chaque ligne est décidée une à une. Deux
anciens noms restent dans le code touché, et c'est voulu : `g_M2` et `g_M3` y sont des PARAMÈTRES de fonctions
partagées (`acier/boulonnerie.py`), pas des clés d'état.

## B. Sans la table : mesuré

Une note enregistrée avant le 29/12/2026 porte les anciens noms. `tests/test_cles_renommees.py` retire les 27 lignes
de la table une à une et rouvre la note d'avant :

| ce qui arrive sans la ligne | lignes | modules |
|---|---:|---|
| la note est REFUSÉE (le refus dit la clé « inconnue ») | 4 | Maturité, Données béton (2), poutre en bois |
| la valeur d'USINE est prise, sans un mot | 23 | assemblages (22), garde-corps (1) |

Le second cas est le grave : une poutre S235 relue S355, un ancrage de classe 4.6 relu 8.8 — non conservatif, et rien
à l'écran ne le dit. Avec la table : douze notes d'avant (quatre modules, les huit configurations d'assemblage,
99 valeurs hors usine) rendent la réponse ENTIÈRE de la même note d'aujourd'hui.

**Dans le navigateur aussi** (`sonde_note_avant.js`, sur le site construit). Douze notes de la même fabrication (quatre
modules, les huit configurations d'assemblage) sont posées dans la mémoire du navigateur sous trois formes — d'usine,
d'aujourd'hui, d'avant — et ouvertes par leur adresse. L'écran est LU : chaque champ, chaque sélecteur, le texte des
résultats.

| | notes | champs | sélecteurs |
|---|---:|---:|---:|
| la note d'avant montre l'écran de la note d'aujourd'hui, au caractère près | 12 sur 12 | 543 | 34 |
| cet écran n'est pas celui d'usine : les valeurs posées s'y lisent | 12 sur 12 | 92 | 24 |
| erreurs de page | 0 | | |

Une fois ouverte, chacune des douze notes d'avant est réécrite dans la mémoire du navigateur sous les noms
d'aujourd'hui.

## C. Les photos figées

`tests/reference_refonte/` fige, pour chaque cas, ce que l'écran montre et ce que la note garde. Les photos des cinq
modules ont été TRADUITES par la table (`traduire_photos.py` : les clés de l'état, les chemins des champs, des menus et
des verrous, les rôles des sélecteurs de profilé, les requêtes du cas), puis comparées aux photos que la suite gèle
aujourd'hui :

| module | cas | identiques au caractère près |
|---|---:|---:|
| Maturité du béton | 16 | 16 |
| Données béton | 9 | 9 |
| Poutres bois | 35 | 35 |
| Garde-corps | 12 | 12 |
| Assemblages métalliques | 59 | 59 |
| **Total** | **131** | **131** |

Deux cas envoient une note d'AVANT et la gardent telle quelle (Maturité « note du module d'avant relue », bois « note
v1 … rouverte ») : leur photo, inchangée, prouve la table dans le témoin. Les photos sont ensuite regelées par la
procédure de la suite (`--geler --accepter`), la raison écrite dans chacune.

**La première comparaison n'était pas verte.** 58 photos d'assemblage sur 59 différaient, par les fenêtres de calcul :
« γ M0 = 1,00 » était devenu « γ mma_M0 = 1,00 ». L'écran tirait l'indice de γ du NOM de la clé, par position
(`"g_M0"[2:]`) ; la clé renommée `gamma_M0`, la découpe tombait au milieu du mot. Aucune des 58 suites de modules
rejouées jusque-là ne l'avait vu. Corrigé (le préfixe est retiré par son nom), et tenu par un contrôle direct : chaque γ que
l'écran écrit, sur les huit configurations d'usine, porte un indice de la norme. Une recherche des autres découpes par
position et des noms composés par morceaux, en Python et en JavaScript, n'en a pas trouvé d'autre.

## D. Le témoin d'identité

`tests/identite/<module>.json` porte l'empreinte de la réponse ENTIÈRE du routeur à chaque pas de parcours tirés au
sort — l'écran au caractère près, et de chaque note PDF le texte et les pixels. Ces empreintes datent d'avant le
renommage.

**Sous quelles formes un nom s'écrit dans une réponse** (`comparer_formes.py` : 1 240 réponses rejouées dans l'arbre
d'avant et dans celui d'aujourd'hui, comparées jeton par jeton) :

| forme | modules |
|---|---|
| une clé de l'état de la note | les cinq |
| l'attribut `data-chemin` d'un champ | les cinq |
| le rôle d'un sélecteur de profilé : `data-pk`, `id="pk-…"`, `data-plan-pk` | assemblages |

Rien d'autre ne diffère : ni un libellé, ni une valeur, ni l'ordre des champs.

**La preuve** (`prouver_identite.py`) : chaque parcours est rejoué dans l'arbre d'aujourd'hui, ses pas traduits par la
table ; chaque réponse est remise sous les noms d'avant — l'état par la table lue à l'envers, les textes par ces
seules formes — et son empreinte comparée à celle du témoin.

| module | parcours | réponses | empreintes retrouvées | notes PDF | pas traduits | ce qui se lit, par parcours |
|---|---:|---:|---:|---:|---:|---:|
| Maturité du béton | 88 | 2 552 | 2 552 | 0 | 125 | 88 identiques |
| Données béton | 133 | 2 534 | 2 534 | 0 | 153 | 133 identiques |
| Poutres bois | 117 | 3 113 | 3 113 | 450 | 48 | 117 identiques |
| Garde-corps | 64 | 2 332 | 2 332 | 287 | 0 | 64 identiques |
| Assemblages métalliques | 168 | 3 335 | 3 335 | 601 | 343 | 168 identiques |
| **Total** | **570** | **13 866** | **13 866** | **1 338** | **669** | **570 identiques** |

Une empreinte retrouvée veut dire : la réponse d'aujourd'hui est celle d'avant, aux noms près — octet pour octet.
Le témoin du garde-corps ne modifie jamais la classe de l'ancrage : aucun de ses pas n'est à traduire ; le nom, lui,
est dans chacune de ses réponses. La note d'avant à valeur hors usine est tenue par `tests/test_cles_renommees.py`.

**Les témoins refaits.** Seuls les pas sont traduits ; les empreintes sont refaites par la procédure de la suite
(`--regeler`, mêmes parcours), qui mesure de son côté ce qui a changé :

| module | empreintes changées | les autres, déjà égales | parcours lus autrement | notes : texte changé | notes : rendu changé |
|---|---:|---:|---:|---:|---:|
| Maturité du béton | 2 481 | 71 | 0 | 0 | 0 |
| Données béton | 2 411 | 123 | 0 | 0 | 0 |
| Poutres bois | 2 533 | 580 | 0 | 0 | 0 |
| Garde-corps | 1 938 | 394 | 0 | 0 | 0 |
| Assemblages métalliques | 2 600 | 735 | 0 | 0 | 0 |
| **Total** | **11 963** | **1 903** | **0** | **0** | **0** |

Les deux comptes sont indépendants — l'un remet les noms d'avant dans les réponses d'aujourd'hui, l'autre compare
l'empreinte d'aujourd'hui à celle du témoin — et ils tombent sur les mêmes nombres : pour chaque module, les empreintes
que la procédure dit changées sont exactement celles que la preuve ne retrouvait qu'une fois les noms remis. Une
réponse « déjà égale » est une réponse où aucun nom renommé ne s'écrit : les 1 338 notes PDF en sont toutes, avec
565 autres réponses.

## E. Les témoins qui ne se refont pas

- **Le gel de parité** (`tests/parite_gelee`) a figé, le jour du retrait de Streamlit, ce que le site calculait ; sa
  référence n'existe plus. Il n'est pas touché. Trois suites lui présentent les saisies des assemblages sous les noms
  qu'il a figés (`tests/noms_d_avant.py`, la table lue à l'envers) : 867, 537 et 283 empreintes tenues
  (poteau, poutre-poutre, pied de poteau).
- **Le corrigé des doubles cornières** (`acier/reference/`) garde les noms de l'outil d'origine ; les suites le
  traduisent à la lecture, par la même table.

## F. Les suites

- Les 63 suites qui lisent les cinq modules, rejouées une à une : quatre ont rougi, toutes classées « la suite SUIT ».
  L'oracle des dessins, qui rejoue la page d'origine, recevait les noms d'aujourd'hui ; une suite lisait
  `u["classe"]` ; un exemple de « clé inconnue » s'appelait justement `beton` ; le gel de parité avait figé les saisies
  sous les noms d'avant (§ E). Deux autres suites du même gel ont été corrigées avant d'être jouées.
- Le parcours du navigateur, complet (95 morceaux, quatre à la fois, les trois formats d'écran), sur le site construit
  du commit `474f4c65` : 8 644 contrôles bons, aucun mauvais, 95 morceaux verts sur 95, en 4 770 s. Face au passage de
  la version en ligne (`9e4ff8c0`) : les mêmes 95 morceaux et les mêmes 8 644 noms de contrôles. Au caractère près,
  32 noms diffèrent, par un nombre seulement : 30 durées (28 téléchargements de notes PDF, 2 dans la bibliothèque),
  l'adresse du serveur local, et un compte de vues dans un contrôle des soudures (§ I).
- La batterie complète, les dix gardes des notes et la comptabilité des noms de contrôles : § J. La porte a fait
  rougir quatre gardes des notes ; c'est le registre des documents du corpus qui listait les noms d'avant.

## G. Les versions

| | avant (`6a3e5cc9`) | après (`474f4c65`) |
|---|---|---|
| versions des modules (`js/versions.js`) | — | 9 changent sur 20 |
| tampon de version du site | `8fe783f56d6ca8b2` | `884ea6ca1151106c` |

**Neuf modules changent de version, pas cinq.** Les cinq renommés ; et quatre voisins, parce qu'ils CHARGENT un
fichier renommé :

| module | le fichier renommé qu'il charge |
|---|---|
| Cornières | les doubles cornières (`entrees.py`, `schemas.py`), `acier/assemblages/trous.py` |
| Soudures | les doubles cornières (`entrees.py`, `formules.py`, `schemas.py`), `trous.py`, `une_rangee.py` |
| Fondations de grues | les doubles cornières (`formules.py`), `trous.py`, `une_rangee.py` |
| Charges sur plancher | la poutre en bois (`bois/poutre/donnees.py`, `entree.py`, `moteur.py`) |

Leur calcul ne change pas, et leur témoin d'identité n'est PAS refait : il doit rester vert tel quel (§ F). Mais la
version d'un module est l'empreinte des fichiers qu'il charge : une marque « Vérifié » posée sur une de ces neuf
versions tombe. Les onze autres modules gardent leur version — la table des notes d'avant vit dans le routeur, hors
des versions.

Huit de ces neuf versions avaient déjà changé depuis le début de la migration (`2026-12-28_anciens_fichiers.md`,
§ F) : la poutre en bois est la seule qui change ici pour la première fois. Depuis le dernier commit qui portait
Streamlit (`a5c3cf62`), dix-huit versions sur vingt ont changé ; le tableau des armatures et les prix des grues gardent
la leur. Les marques se reposent à la fin de la migration.

## H. Les lignes de code (tests à part)

| | avant (`6a3e5cc9`) | après (`66dba26f`) | écart |
|---|---:|---:|---:|
| hors tests | 176 620 | 176 645 | +25 |
| dont le site | 160 150 | 160 175 | +25 |
| tests, à part | 148 892 | 149 187 | +295 |

Les 25 lignes sont la table et sa lecture, dans le routeur. Les cinq modules renommés ne gagnent ni ne perdent une
ligne : un nom en remplace un autre, sur la même ligne. Les tests gagnent la suite des clés renommées et l'aide qui lit
la table à l'envers.

## I. Ce qui reste

- **Les lettres des pièces d'assemblage** (`nuance_P`, `profil_S`, `nuance_pl`…) : la grandeur est nommée, la pièce
  garde sa lettre, parce que les quelque 90 cotes du même état la portent aussi et que le moteur compose ses noms avec
  elle. Les écrire en toutes lettres est un chantier du module : il s'instruit à l'étape 5, avec les copies de ses moteurs.
- **Ce qui n'est pas renommé**, avec ses raisons, est au § 7 du plan (les rôles des sélecteurs, les clés de résultat,
  les paramètres d'adresse de la bibliothèque, `materiau` du plancher, `acier` des fondations de grues…).
- **La table reste.** Tant qu'une note d'avant peut exister quelque part, la retirer la ferait relire de travers.
- **Un contrôle du navigateur ne lit pas toujours autant de vues.** « soudures · P1 · tel500 : aucune étiquette du
  dessin n'en couvre une autre » dit le nombre de vues qu'il a lues : 11 au passage d'avant, 13 à celui-ci. Sur les six
  passages relevés depuis l'étape 3, il en a lu trois fois 11 et trois fois 13 ; le même contrôle sur la tablette
  large en lit 14 ou 15. Ce n'est pas né ici, et le contrôle est vert dans les deux cas — mais un contrôle qui lit
  parfois moins contrôle parfois moins : à instruire avec le harnais, hors de cette livraison.

## J. La porte, et le registre du corpus des notes

Relevés du 29/12/2026, entre 10 h 50 et 13 h 40 UTC, sur les commits `b62970f7` (la porte) et `45c9d97a` (le registre).

**La porte, sur `b62970f7`.**

- La batterie complète : 295 suites vertes sur 295, 21 570 contrôles, aucun rouge (226 suites rejouées, 69 que rien
  de changé ne touche).
- Les dix gardes des notes : six vertes (303 contrôles) et quatre ROUGES — les coupures de pages, les textes des
  dessins, la note sans les taux, le point décimal des notes —, chacune sur les deux mêmes contrôles : « aucun document
  attendu n'est perdu » et « aucun refus nouveau ».

**Classé : la suite SUIT.** Le nom d'un document du corpus porte l'empreinte de ses ENTRÉES — l'état et le résultat du
moteur passés au générateur de la note (`tests/outils_notes/sources.py`, `nom_document`). Les clés renommées sont dans
ces entrées : le document change de nom. Le registre `tests/donnees/registres/corpus_notes.json` listait les noms
d'avant : 1 093 documents « perdus », autant de « neufs », et 9 refus de même.

**La preuve que seul le nom change.** Le corpus d'avant est régénéré sur la livraison 4-D (`2797e238`), dans un cache à
part, puis apparié à celui de la porte par ORIGINE : la ligne de la suite qui demande le document, son rang, le genre,
la variante des taux.

| ce qui est comparé | nombre |
|---|---:|
| documents du corpus d'avant — ceux du registre, aux mêmes noms | 3 324 |
| refus du corpus d'avant — ceux du registre, aux mêmes noms | 31 |
| origines de chaque côté (l'une d'elles demande deux documents) | 3 354 |
| origines sans pendant de l'autre côté | 0 |
| noms inchangés | 2 253 |
| documents renommés | 1 093 |
| refus renommés | 9 |
| PDF identiques à l'octet | 3 324 |
| PDF différents | 0 |
| refus au même texte | 31 |
| documents devenus refus, ou l'inverse | 0 |

Les 1 093 documents renommés sont exactement les « perdus » des gardes, et leurs remplaçants les « neufs ».

Les entrées, lues clé par clé. Pour les 718 appels dont le document est renommé, chaque écart est un NOM : 5 843 clés
de la table, 1 290 valeurs qui nomment une de ces clés, et 84 fois deux grandeurs calculées du pied de poteau, renommées
par la même règle (`g_Ms_N` et `g_Ms_V` deviennent `gamma_Ms_N` et `gamma_Ms_V`). Ces deux-là sont des attributs du
résultat, pas des clés d'état : une note enregistrée ne les porte pas, la table n'a pas à les connaître. S'y ajoutent
3 noms de fichier temporaire. Des 1 274 appels dont le document garde son nom, 828 sont égaux à l'octet ; 390 ont un
nom DONNÉ par leur suite (il ne porte pas l'empreinte) et des écarts de la même sorte ; 56 ne diffèrent que par un nom
de fichier temporaire. Aucun autre écart, d'aucun côté.

**Le registre** est réécrit par son outil (`tests/outils_notes/ecrire_registres.py --documents --accepter-perdus`), sur
le corpus complet de la porte : 3 324 documents, 31 refus. C'est le registre d'avant, chaque nom passé par
l'appariement, les motifs des refus inchangés. Il part dans un commit à part (`45c9d97a`). Les quatre registres de
fautes des gardes sont vides : il n'y a rien à y suivre.

**Rejoué sur `45c9d97a`.**

- La batterie : 295 suites vertes sur 295, 21 570 contrôles (36 suites rejouées, 259 que rien de changé ne touche).
- Les dix gardes des notes : vertes toutes les dix, 642 contrôles (48 pour les coupures de pages, 594 pour les neuf
  autres) — le nombre de la porte précédente ; les quatre qui avaient rougi retrouvent leurs deux contrôles.
- La comptabilité des noms de contrôles, face à la porte de la charte des notes : 21 618 noms avant, 21 639 après,
  toutes les suites comparées ; 28 perdus, aucun déplacé. Les 28 perdus sont des contrôles dont le NOM cite une clé
  renommée (« choisir IPE … → prof_S ») : chacun renaît sous le nom d'aujourd'hui, dans la même suite (neuf suites).
  S'y ajoutent les 21 contrôles de la suite née avec cette livraison, `tests/test_cles_renommees.py`.

Les outils de cette preuve (`rendre_avant.py`, `apparier.py`, `ecarts_entrees.py`) ne sont pas au dépôt : à usage
unique, comme ceux des conditions.
