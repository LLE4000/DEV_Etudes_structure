# Migration, étape 4 : une bibliothèque par sujet, une charte graphique, un nom de clé par grandeur — le plan

Plan écrit le 28/12/2026, au lendemain de l'étape 3 (Streamlit retiré : `MIGRATION_STREAMLIT.md`, § 8). Il dit ce que
l'étape 4 livre, dans quel ordre, et — avant tout — comment on PROUVE que rien d'autre ne change. C'est un plan : il se
corrige en cours de route, et chaque livraison laisse sa mesure datée dans `mesures/`.

## 1. Ce que le propriétaire a demandé (26/12/2026)

- « Une bibliothèque de matériaux […] que tout soit bien organisé, avec des beaux noms de clés, qu'il n'y ait pas de
  doublons. »
- « Que la police soit définie pour les titres, les sous-titres et tout ça partout, qu'on ait une charte graphique […]
  et la charte graphique, si je veux la modifier, j'arrive à la modifier facilement. »
- « Dans le visuel et dans les calculs, on garde tout exactement la même chose. »
- Les clés peuvent être renommées (« si c'est la meilleure des solutions »), et le site n'a plus à ouvrir les fichiers
  de l'ancienne application (confirmé le 28/12/2026).

## 2. Cinq livraisons, chacune contrôlée puis mise en ligne à part

*Révision du 28/12/2026 : 4-A1 et 4-A2 sont mises en ligne ENSEMBLE (un seul parcours du navigateur, sur l'arbre qui
porte les deux). 4-A1 ne change rien de ce qui se voit : seule, elle n'apportait rien en ligne, et un parcours de
moins épargne une heure et demie de machine ; les marques « Vérifié » tombent une fois au lieu de deux. Chacune garde
ses commits, sa batterie et sa mesure datée.*

| | livraison | ce que l'utilisateur voit | la preuve |
|---|---|---|---|
| 4-A1 | une bibliothèque par sujet (béton, armatures, acier, boulons, profilés, bois) | rien | témoin d'identité, parité gelée, corpus des notes, navigateur |
| 4-A2 | les lecteurs des fichiers de l'ancienne application partent | QUATRE choses (relevé du 28/12/2026, § 4) : une rubrique en moins (rigidité du sol), un groupe en moins (charges sur plancher), un bouton en moins (soudures), et « Ouvrir » refuse un fichier de poutre de l'ancienne application | les mêmes, et la comparaison des deux arbres réponse par réponse, l'élément retiré ôté |
| 4-C | la charte de l'écran : tailles, familles, graisses nommées en un seul endroit | rien au premier temps ; le second temps (l'échelle resserrée) se montre en photos AVANT | l'équivalence des feuilles une fois les jetons remplacés par leur valeur, puis le navigateur |
| 4-D | la charte des notes PDF : familles et tailles nommées en un seul module | rien | témoin d'identité (le texte et les pixels de 4 941 notes), corpus |
| 4-B | un seul nom de clé par grandeur | rien (une note déjà enregistrée par le site se rouvre) | les parcours du témoin traduits par la table des renommages, ce qui se LIT identique |

L'ordre va du moins risqué au plus risqué : 4-A1, 4-A2, 4-C, 4-D, 4-B. Les versions des modules touchés changent à
chaque livraison (leurs marques « Vérifié » tombent ; elles se reposent à la fin de la migration).

Un tour de contrôle complet coûte environ trois heures de machine (mesuré à l'étape 3 : la batterie 85 min, les dix
gardes du corpus 30 min, le navigateur 76 min). Pendant le navigateur, rien d'autre ne tourne (`docs/TESTS.md`).

## 3. 4-A1 · Une bibliothèque par sujet

**La règle, en deux phrases.** Un fichier de données a UN lecteur. Une liste que plusieurs modules proposent est
écrite UNE fois, et chaque module la DÉSIGNE (le même objet, pas une copie).

**On ne change PAS ce que chaque écran propose.** Là où deux modules offrent des listes différentes (neuf diamètres ici,
onze là), les deux listes existent, NOMMÉES. Une liste propre à UN module reste chez lui, avec sa raison. Une liste qui
est un morceau d'un tableau publié se désigne par ses deux bouts (`plage("C20/25", "C50/60")`) : le nom fautif casse au
chargement, pas à l'écran.

**Le relevé** (28/12/2026, sur la version en ligne `c381c494`), et ce qui est fait :

| sujet | ce qui était écrit plusieurs fois | la source unique |
|---|---|---|
| béton | `beton_classes.json` ouvert par CINQ fichiers (la poutre, la dalle, leurs deux notes PDF, les charges sur plancher) ; la liste C20/25 … C50/60 écrite trois fois (ancrages, pied de poteau, générateur SAF) ; huit lignes du tableau 3.1 recopiées (maturité) | `beton/donnees/classes.py` : le lecteur (`lues`, `table`), les noms du tableau 3.1 (`NOMS_3_1`, `RESISTANCES_3_1`, `plage`) |
| armatures | les nuances B400/B500 écrites quatre fois ; les neuf diamètres des barres deux fois (poutre, dalle) ; les onze de la série EN 10080 deux fois (taux, fondations de grue) ; 7 850 kg/m³ deux fois ; γ_c deux fois | `beton/donnees/armatures.py` (`NUANCES`, `DIAMETRES_COURANTS`, `DIAMETRES_EN_10080`, `MASSE_VOLUMIQUE`) ; γ_c : `beton/donnees/ec2.py` |
| acier | la lecture des nuances de la bibliothèque écrite trois fois (soudures, garde-corps, plancher — ce dernier rouvrait le fichier à chaque appel) | `acier/bibliotheques.nuances()` ; les valeurs restent celles de LA table, `acier/materiaux.py`, inchangée |
| boulons | rien : `acier/donnees/bibliotheques.json` (lu par `acier/bibliotheques.py`), `acier/boulonnerie.py` et `acier/tiges.py` se tiennent déjà par leurs tests | — |
| profilés | rien à réunir : `acier/donnees/profiles.json` a son lecteur (`acier/profiles/catalogue.py`) ; UN second lecteur est gardé et inscrit, celui de la bibliothèque RDM (le catalogue charge numpy, que son chemin de calcul n'a pas) | — |
| bois | rien : le plancher lisait déjà ses bois dans `bois/poutre/donnees.py` | — |

*Deux lignes du plan d'origine étaient fausses, et le relevé les a corrigées : il n'y a pas de classes de bois dans les
fondations de grue (« C24 », « C25 » y sont des cases du classeur du bureau), et les boulons du garde-corps viennent
déjà de la bibliothèque des assemblages.*

**Ce qui reste écrit plusieurs fois, et pourquoi.** Le module de l'acier (210 000 N/mm², huit moteurs) et sa masse
volumique : des constantes physiques que personne ne changera ; les réunir toucherait huit fichiers, dont un que la
migration ne modifie pas (`acier/garde_corps/membres.py`). Elles sont TENUES : le test refuse qu'une copie diverge. Les
tableaux de la NIT 260 (ancrages) et la gamme d'un producteur gardent les diamètres de LEUR source ; R'wk par classe
(fondations de grue) est la table du classeur du bureau.

**Le gain.** Peu de lignes (le compte est dans la mesure). Le vrai gain : un seul endroit à changer — ajouter une
classe de béton, un diamètre, une nuance — et un test qui refuse le retour des copies.

**Le piège, vérifié.** Le paquet que le navigateur reçoit est fait des fichiers que le parcours de chaque module
charge (`site/web/construire.py`) : un fichier nouveau y entre seul, s'il est importé au chargement — les deux nouveaux
y sont (487 → 489 fichiers). Les listes de fichiers DÉCLARÉES à la main ne concernent que les notes du gabarit A3
(`api_web/note_cas.py`) : aucune n'a bougé.

**La garde** : `tests/test_bibliotheques_sources.py` (`docs/TESTS.md`).

**La preuve.** Aucune réponse ne change : le témoin d'identité (62 568 réponses, dont 4 941 notes PDF au pixel), la
parité gelée, les dix gardes du corpus, la batterie, le navigateur. La mesure datée :
`mesures/2026-12-28_bibliotheques.md`.

## 4. 4-A2 · Les lecteurs des fichiers de l'ancienne application partent

Décision du propriétaire (28/12/2026) : le site n'ouvre plus les fichiers enregistrés par l'ancienne application.
Les notes enregistrées par le SITE continuent de s'ouvrir.

**FAIT le 28/12/2026.** Le plan annonçait UN changement visible ; la relecture du code en a trouvé quatre, tous de la
même décision :

- **Rigidité du sol** : la rubrique « Reprendre un ancien fichier (raideur_sol.json) » quitte l'écran
  (`api_web/sol.py`), son lecteur aussi (`sol/rigidite.depuis_payload`) ; la fiche mémo prend son numéro.
- **Charges sur plancher** : le groupe « Fichier d'une note précédente » et son bouton « Ouvrir un fichier JSON des
  charges sur plancher » quittent l'écran — c'était le fichier « Enregistrer » de l'ancien écran
  (`plancher/charges/etat` : `payload`, `charger`, `texte_json`, retirés).
- **Soudures** : le bouton « Importer un ancien fichier (.json) » quitte l'écran, avec `api_web/soudures._importer`.
- **Poutre** : `est_streamlit` et `depuis_streamlit` (`api_web/poutre_streamlit.py`) et `depuisStreamlit`
  (`site/web/js/notes.js`) partent : « Ouvrir » répond « ce fichier n'est pas une note .stab du site ».
  `poutre_streamlit.valeurs` RESTE — elle traduit l'état du site pour le générateur de la note PDF.
  **Trouvé en relisant** : le site gardait un fichier importé TEL QUEL dans la note, et ne le traduisait qu'à sa
  première ouverture. Une note importée et jamais ouverte depuis porte donc encore le fichier ; elle se serait rouverte
  VIDE, sans un mot. Elle est REFUSÉE, avec son message (`api_web/poutre.ANCIEN_FICHIER`) : « Cette note vient d'un
  ancien fichier « poutre_ba.json », que le site n'ouvre plus : ses poutres sont à ressaisir dans une note neuve. »
- **Dalles et prédalles** : `beton/dalle/fichier.py`, `beton/predalle/fichier.py` sont retirés — plus rien ne les
  appelait depuis le 13/11/2026, hors trois suites.
- Les migrations des notes du site d'une version à l'autre (`VERSION` de chaque module, `tests/test_etats_anciens.py`)
  ne sont PAS concernées : elles restent, et une note du site se rouvre comme avant.

**La preuve.** Les réponses de trois écrans changent : leurs témoins d'identité sont regelés, chacun avec sa raison.
AVANT de les regeler, l'arbre d'avant et l'arbre d'après ont été rejoués côte à côte sur les mêmes parcours, et
chaque écart rangé au caractère près (un outil de travail fait pour cela : `tests/test_identite.py --contre` montre
les écarts un à un, pas leur compte) — 8 621 réponses, dont 884 notes PDF : chaque réponse nouvelle est l'ancienne,
l'élément retiré ôté, et rien d'autre. Aucun parcours du témoin ne passait PAR un champ retiré (l'explorateur ne fait
aucun geste sur un champ de fichier) : les parcours sont les mêmes, à l'unité près. Le harnais du navigateur a été
relu avant d'être lancé : son contrôle qui ouvrait un `poutre_ba.json` tient désormais le REFUS. Le compte, les écarts
et les contrôles de fin : `mesures/2026-12-28_anciens_fichiers.md`.

**Le piège, payé une fois.** `api_web/commun.py` charge `beton/position.py` pour TOUS les modules, et une docstring
compte dans la version d'un module (seuls les commentaires `#` et les lignes vides n'y comptent pas). Une phrase
corrigée dans cette docstring a changé les VINGT versions à la première construction — vingt marques « Vérifié »
seraient tombées en ligne. Vue avant tout commit : la phrase est revenue à son texte, et sa correction attend
l'étape 7 (la relecture de tout le code), où les vingt versions bougent de toute façon.

## 5. 4-C · La charte de l'écran

**Le constat** (relevé du 28/12/2026, REFAIT le même jour sur les 28 feuilles : le premier ne lisait que les neuf
feuilles communes et oubliait les dix-neuf feuilles des modules, `css/modules/` — 8 237 lignes au lieu de 5 455).
`charte.css` porte déjà les couleurs (une trentaine, clair et sombre), les deux familles de police, les rayons, les
ombres. Ce qu'elle ne tient PAS :

- les TAILLES : 1 179 déclarations `font-size`, dont 1 043 hors de la charte, 38 valeurs, aucune nommée (12 px ×179,
  12,5 px ×177, 11,5 px ×169, 11 px ×131, 13 px ×106, 10,5 px ×97 : ces six-là font les trois quarts) ; 1 104
  sélecteurs différents en portent une, et le NOM d'un sélecteur ne dit pas son rôle (742 sur 1 179 ne se rangent sous
  aucun mot : titre, libellé, aide, tableau, bouton…) — les rôles ne se déduisent pas, ils se décident ;
- les GRAISSES : 607 déclarations (527 hors de la charte) — 650 ×169, 600 ×161, 700 ×139, 500 ×82, 750 ×35… alors que
  le site ne sert que CINQ graisses (`site/web/outils/polices.py` : un fichier pour 400, un pour 450–550, un pour
  600–649, un pour 650–799, un pour 800–900) : 650, 700 et 750 s'écrivent avec le même fichier ;
- les FAMILLES : trois écrites en dur (une police à chasse fixe, celle des symboles de formule, un « Inter » sans le
  jeton) et sept raccourcis `font:` qui en nomment une — les douze « Inter » que le premier relevé comptait sont les
  règles `@font-face`, qui décrivent les fichiers servis et ne sont pas des écritures en dur ;
- **les DESSINS suivent déjà la police du site — constat CORRIGÉ le 29/12/2026.** Les dessins que le moteur produit
  nomment bien leur police eux-mêmes (quinze constantes `POLICE` et quatre écritures en dur, sept écritures
  différentes : la police du système pour dix modules, Inter pour cinq, celle des notes pour un). Mais la charte porte
  la règle `svg text, svg tspan { font-family: var(--font) !important; }`, tenue par `tests/test_polices_site.py` : à
  l'écran, chaque texte d'un dessin s'écrit dans la police du site, quelle que soit celle qu'il nomme. Relevé au
  navigateur le 29/12/2026 : 4 702 textes de dessins sur 56 écrans, tous dans la police de la charte. Le premier
  constat (« les dessins ne suivent pas la police du site ») avait compté les constantes sans lire la règle. Elles
  ne comptent que là où un dessin sort de sa page (une note PDF qui le reprend) ; les réunir ne se voit pas à l'écran
  et touche des fichiers du moteur : avec la livraison 4-B ou l'étape 7 ;
- **la charte existait en deux fichiers** : `site/maquettes/charte.css` était la source, `site/web/css/charte.css`
  sa copie (tenue par un test). Réunies au premier temps : il n'y a plus que le fichier du site ;
- les COULEURS : 583 déclarations en portent une en dur, 176 couleurs différentes (le premier relevé, sur neuf
  feuilles, en comptait 117). 225 valent un jeton du thème clair (`#2B4BCF`, `#0D1525`…) — ce sont surtout les dessins
  sur leur feuille blanche, voulus identiques dans les deux thèmes : les faire passer au jeton du thème les changerait
  au thème sombre. Il leur faut des jetons « de la feuille », qui ne changent pas avec le thème (un seul existe,
  `--paper`) ;
- le JavaScript de l'écran n'écrit aucune taille ni aucune graisse (il relit celles du navigateur) ; les 28 pages
  chargent toutes la charte, avant toute autre feuille ;
- à relever encore : les tailles écrites dans les dessins que le moteur produit.

**Le but.** `charte.css` est le SEUL endroit où s'écrit une taille, une famille, une graisse, une couleur. Changer la
police des titres : une ligne. Un document d'une page (`docs/site/CHARTE_GRAPHIQUE.md`) dit quel jeton gouverne quoi.

**Premier temps — FAIT le 28/12/2026 : rien ne change à l'écran** (`CHARTE_GRAPHIQUE.md` ; la mesure :
`mesures/2026-12-28_charte_ecran.md`).
- **Un seul fichier.** `site/web/css/charte.css` est la charte. La copie de `site/maquettes` est partie : la
  construction ne recopie plus rien, les maquettes et l'outil des polices lisent le fichier du site.
- **Une échelle de TAILLES, pas de rôles.** Le plan visait une douzaine de RÔLES (titre de page, libellé, aide…). Le
  relevé l'a écarté pour ce premier temps : le nom d'un sélecteur ne dit pas son rôle (742 déclarations sur 1 179 ne
  se rangent sous aucun mot), et ranger une règle sous un rôle se DÉCIDE en la regardant — ce qui peut la changer.
  Le premier temps nomme donc douze tailles, telles qu'elles sont (`--t-micro`, 9 px, … `--t-titre-1`, 26 px), la
  taille d'un champ au téléphone (`--t-saisie-tactile`, 16 px), sept graisses (`--g-normal`, 400, … `--g-noir`, 800)
  et deux familles de plus (`--font-mono`, `--font-math`). 1 606 déclarations passent au jeton. *(Ce texte disait
  « les douze tailles les plus employées » : inexact — 13,5 et 15 px, plus employées que trois d'entre elles,
  restaient en dur. Corrigé le 29/12/2026 ; elles sont nommées au second temps.)*
- **Les écarts.** 180 écritures restent en dur : 154 tailles hors de l'échelle, dix tailles relatives ou calculées,
  huit graisses, sept raccourcis `font:`, une famille. Le registre
  `tests/donnees/registres/charte_ecran.json` les porte, règle par règle : c'est la liste de travail du second
  temps, et elle ne peut que rétrécir.
- **La preuve, complète et sans navigateur** : `outils/charte_ecran.py --prouver <commit>`. Les 16 600 déclarations
  des 28 feuilles, une fois chaque jeton remplacé par sa valeur, sont celles d'avant — une à une et dans l'ordre.
  Un jeton n'a qu'une valeur (ni thème, ni largeur d'écran, ni script ne le redéfinit) : le remplacement est exact.
  Elle couvre TOUS les états, y compris ceux qu'aucun parcours n'affiche.
- **La garde** : `tests/test_charte_ecran.py` (`docs/TESTS.md`) refuse une taille, une graisse ou une famille
  écrite en dur hors du registre, un jeton redéfini, une page qui ne charge pas la charte.
- **Puis le navigateur** : la police que le navigateur APPLIQUE à chaque élément des 28 pages, relevée avant et
  après aux quatre formats (PC, tablette couchée et debout, téléphone) — 329 807 relevés, tous identiques ; un
  jeton changé d'un côté se voit (le contrôle témoin). Et le parcours complet du harnais.
- **Les couleurs ne sont pas de ce premier temps.** Seules pourront passer au jeton celles qui rendent la même
  couleur dans les DEUX thèmes (un `#2b4bcf` écrit en dur ne suit pas le thème sombre : le remplacer par
  `var(--accent)` le changerait) ; il leur faut des jetons « de la feuille ». Elles viennent après le second temps.

**Les photos ne sont pas la preuve.** Mesuré le 28/12/2026 (`mesures/2026-12-28_code_mort_streamlit.md`, § D, 6) : deux
passages du navigateur sur le même JavaScript et les mêmes feuilles ne donnent que 545 photos identiques sur 1 375 —
l'heure affichée, des transitions saisies en vol, le lissage des lettres. D'où la preuve par les feuilles ci-dessus.
Pour le second temps, le harnais reçoit un mode « photos figées » (horloge figée, transitions coupées), accepté quand
deux passages sur le même code donnent zéro photo différente.

**Second temps — en deux parties** (décidé le 29/12/2026, après un relevé au navigateur de ce que chaque écart
dessine : `mesures/2026-12-29_charte_ecran_echelle.md`). Le plan le voulait entièrement visible ; le relevé montre
qu'un tiers des 180 écarts se range SANS rien changer à l'écran.

*(a) Ce qui ne se voit pas — FAIT le 29/12/2026.*
- **Une graisse par fichier servi.** 650 et 750 rejoignent 700, 450 et 550 rejoignent 500, 620 rejoint 600 : sept
  jetons deviennent cinq. Le site sert un fichier par PLAGE de graisses ; deux graisses d'une même plage donnent les
  mêmes pixels (prouvé, texte par texte, à cinq tailles, droit et italique). La garde refuse deux jetons par plage.
- **Deux marches de plus**, 13,5 px (`--t-grand-s`) et 15 px (`--t-tres-grand`) : les douze tailles les plus
  employées du site sont toutes nommées. L'échelle a 14 marches.
- Les raccourcis `font:` écrivent leurs graisses et leurs tailles par des jetons ; deux tailles calculées lisent
  leurs bornes dans l'échelle.
- Le registre passe de 180 à 117 écritures. La preuve par les feuilles tient, à une équivalence près (une graisse
  vaut le fichier qui la dessine) ; au navigateur, 112 écrans, la même police sur chaque élément, et AUCUNE boîte ne
  bouge.

*(b) Ce qui se voit — fait le 29/12/2026 sur une branche à part, mesuré, montré ; la mise en ligne attend l'accord
du propriétaire.* Le plan voulait ranger les 63 écritures « à ranger » du registre : une taille entre deux marches
(9,5 ; 14,5 ; 8,5 px) prend la marche voisine, un indice réglé à la main reprend la règle générale de la charte. Un
demi-pixel d'écart. La mesure au navigateur (459 vues, trois formats, chaque boîte comparée) a tranché règle par
règle :

- **37 règles sont rangées** (24 indices, 13 tailles) : rien ne bouge de 6 px, aucun texte ne passe à la ligne, rien
  ne déborde. La règle générale des indices gagne un plancher de lisibilité (72 % de son texte, jamais sous 8 px).
- **4 restent : elles tiennent une mise en page.** Sans elles, une ligne du tableau de contrôle des boulons passe sur
  deux lignes au téléphone, et les puces d'un volet changent de rangée. La feuille le dit à côté de chacune.
- **22 restent faute de mesure** : 2 d'impression, 20 que les gestes du relevé n'ont pas atteintes.
- Le registre passe de 117 à 80 écritures. Les 19 titres et grands chiffres restent tels quels : chacun est réglé
  pour son écran (un choix de dessin, à faire avec le propriétaire). Les tailles tenues par une forme (le pavé, les
  pastilles), calculées, ou écrites en unités d'un dessin, restent : c'est voulu, et le document de la charte le dit.
- **Le soir même, le parcours complet au navigateur en fait revenir deux** (29/12/2026, 21 h) : à 10 px, les unités
  des en-têtes font dépasser le tableau des armatures de 1 px sur un écran de 1440 px. Elles reviennent à 9,5 px,
  avec leur raison au registre : 35 règles rangées, 6 qui tiennent une mise en page, 82 écritures au registre.

Le détail : `mesures/2026-12-29_charte_ecran_visible.md`. Les photos avant et après sont chez le propriétaire.

Les dessins n'en sont pas : ils suivent déjà la police du site (le constat corrigé, plus haut).

**Le mode « photos figées » n'a pas été nécessaire.** Le relevé des BOÎTES — la place et la taille de chaque élément,
au centième de pixel — ne fait aucun bruit : 0 boîte différente sur 324 852 entre l'avant et l'après de la partie
(a). Il dit donc exactement ce qui bouge, et il servira à la partie (b). Les photos restent pour l'œil.

## 6. 4-D · La charte des notes PDF

**Le constat.** Hors de la table des polices (`ndc_pdf/fonts.py`), 140 noms de police sont écrits en dur dans 24
fichiers (« Carlito-Bold » ×77, « Carlito » ×25, « Helvetica » ×26, « Carlito-Italic » ×7) ; la même constante
`BOLD = "Carlito-Bold"` est écrite six fois. Les tailles sont presque toutes déjà NOMMÉES, mais par fichier
(`ndc_pdf/styles.Style` pour la planche A4, `acier/note_a3/mise_en_page.py` pour les notes A3, et les mêmes constantes
recopiées dans deux notes d'assemblages) ; une quarantaine sont écrites en dur à côté d'un nom de police.

**Le but.** Un module (`ndc_pdf/charte.py`) : les familles (texte, gras, italique, formules) en UN endroit ; les tailles
par rôle, pour chaque gabarit de note (planche A4, note A3). Les fichiers qui nomment une police y renvoient. Avec la
charte de l'écran, cela fait DEUX endroits en tout — une feuille pour l'écran, un module pour le PDF — et un document.

**Ce qui ne change pas.** Aucune valeur. Les générateurs validés des notes des poutres et des dalles
(`modules/export_pdf*.py`, fichiers protégés) ne sont touchés que pour NOMMER leur police ; leur calcul et leur mise en
page ne bougent pas.

**La preuve.** Le témoin d'identité tient le texte ET les pixels de 4 941 notes ; le corpus (3 324 documents) et ses
dix gardes ; les suites des notes « comme dans le navigateur » (le module de la charte doit être déclaré aux notes).

**Fait le 29/12/2026** (branche `rs/mig4d-charte-pdf` ; `CHARTE_GRAPHIQUE.md`, § 8). `ndc_pdf/charte.py` porte dix
rôles de police et dix-neuf tailles. 133 noms de police écrits en dur dans 23 fichiers deviennent des lectures de la
charte, et les trois tables de tailles (planche A4, notes A3, tableaux des deux notes d'assemblages) la lisent. Le
remplacement est fait par un outil qui PROUVE son travail : l'arbre de chaque fichier, une fois chaque rôle remis à sa
valeur, est l'arbre d'avant. `tests/test_charte_pdf.py` garde le passage. Ce que le plan ne disait pas :

- **142 noms, pas 140** : le relevé du plan en manquait deux. 133 sont remplacés, 1 part avec un paramètre écrit et
  jamais lu (`SectionStyle.mono`), 8 restent dans `ndc_pdf/build.py`, un outil de démonstration que rien ne lit :
  exempté par son nom, à trancher à l'étape 7 ;
- **323 tailles écrites à l'appel, pas « une quarantaine »** : le premier relevé ne voyait que celles qui suivent un
  NOM de police en dur ; la plupart suivent un rôle du style. Elles ne sont pas nommées une à une — ce sont, pour
  beaucoup, des copies que l'étape 5 réunit — mais COMPTÉES, fichier par fichier, dans un registre qui ne peut que
  rétrécir ;
- **les valeurs par défaut du kit** (`Heros`) servent à deux suites : elles sont gardées et nommées, pas changées ;
- **le module de la charte n'a pas à être déclaré aux notes** : le paquet des notes embarque tout `ndc_pdf/` ;
- **les versions des modules ne changent pas** : les fichiers des notes ne sont pas dans l'empreinte du calcul. Aucune
  marque « Vérifié » ne tombe.

## 7. 4-B · Un seul nom de clé par grandeur

**Le constat** (les 923 clés des vingt états neufs : 521 noms, dont 84 portés par au moins deux modules). Sept
grandeurs portaient plusieurs noms :

| grandeur | les noms d'avant | ce qui est fait |
|---|---|---|
| classe de béton | `beton` (dalle, poutre, plancher, fondation de grue, SAF) ; `classe` (maturité, données béton) | `beton` partout |
| classe de bois | `classe` (poutres bois) | `bois` |
| acier d'armature | `fyk` (dalle, poutre, plancher) ; `nuance` = 500 (données béton) ; `acier` = « BE500 » (fondation de grue) | `fyk` ; la fondation de grue garde `acier` (ci-dessous) |
| classe de boulon | `classe` (assemblages, garde-corps) — le même mot que la classe de béton et la classe de bois | `classe_boulon` |
| nuance d'acier | `nuance` (flambement, choix de profilé, garde-corps) ; `nu_P`, `nu_S`, `nu_C`… (assemblages) ; `nuance_A`, `nuance_B` (soudures) ; `materiau` (plancher) | `nuance`, suivie de la pièce quand il y en a plusieurs |
| profilé | `profil` (cornière, flambement, choix de profilé) ; `prof_P`, `prof_S`, `prof_c` (assemblages) ; `section.nom` (garde-corps) | `profil`, suivi de la pièce |
| coefficients partiels | `gamma_M0`, `gamma_M1`, `gamma_M2`, `gamma_c` (flambement, garde-corps, soudures, plancher) ; `g_M0`, `g_M2`, `g_c`… (assemblages) | `gamma_…` partout |

**La règle** (proposée au propriétaire le 29/12/2026 sur cinq clés réelles ; sa réponse : « Fais le plus efficace »).
- Une grandeur porte UN nom, le même dans tous les modules.
- Si la note de calcul a un symbole, la clé est ce symbole (`fyk`, `gamma_M0`, `L`, `b`, `h`). Sinon, un mot français
  entier (`beton`, `bois`, `nuance`, `profil`). Pas d'abréviation maison.
- Un mot ne veut dire qu'une chose : `classe` tout seul disparaît des états (il voulait dire béton, bois ou boulon).
- Pas d'unité dans le nom : l'unité est celle de la note, écrite une fois à côté de la saisie.

**Ce qui est renommé : 27 clés d'état, dans 5 modules.** Le NOM change, jamais la valeur. Cette table recopie
`api_web.routeur.RENOMMAGES`, qui fait foi ; `tests/test_cles_renommees.py` tient les deux ligne pour ligne (« * » :
chaque élément d'une liste).

| module | la clé d'avant | la clé d'aujourd'hui | la grandeur |
|---|---|---|---|
| age | `coulages/*/classe` | `beton` | classe du béton |
| donnees_beton | `consultations/*/classes/classe` | `beton` | classe du béton |
| donnees_beton | `consultations/*/aciers/nuance` | `fyk` | limite d'élasticité de l'acier d'armature |
| bois | `poutres/*/classe` | `bois` | classe de résistance du bois |
| garde_corps | `cas/*/fixation/ancrage/classe` | `classe_boulon` | classe du boulon |
| assemblages | `assemblages/*/values/classe` | `classe_boulon` | classe du boulon |
| assemblages | `assemblages/*/values/elems/*/prof` | `profil` | profilé d'un élément du pied de poteau |
| assemblages | `assemblages/*/values/nu_P` | `nuance_P` | nuance d'acier de la pièce P |
| assemblages | `assemblages/*/values/nu_S` | `nuance_S` | nuance d'acier de la pièce S |
| assemblages | `assemblages/*/values/nu_C` | `nuance_C` | nuance d'acier de la pièce C |
| assemblages | `assemblages/*/values/nu_c` | `nuance_c` | nuance d'acier de la pièce c |
| assemblages | `assemblages/*/values/nu_i` | `nuance_i` | nuance d'acier de la pièce i |
| assemblages | `assemblages/*/values/nu_pl` | `nuance_pl` | nuance d'acier de la pièce pl |
| assemblages | `assemblages/*/values/nu_s` | `nuance_s` | nuance d'acier de la pièce s |
| assemblages | `assemblages/*/values/nu_w` | `nuance_w` | nuance d'acier de la pièce w |
| assemblages | `assemblages/*/values/prof_P` | `profil_P` | profilé de la pièce P |
| assemblages | `assemblages/*/values/prof_S` | `profil_S` | profilé de la pièce S |
| assemblages | `assemblages/*/values/prof_c` | `profil_c` | profilé de la pièce c |
| assemblages | `assemblages/*/values/g_M0` | `gamma_M0` | coefficient partiel γ<sub>M0</sub> |
| assemblages | `assemblages/*/values/g_M1` | `gamma_M1` | coefficient partiel γ<sub>M1</sub> |
| assemblages | `assemblages/*/values/g_M2` | `gamma_M2` | coefficient partiel γ<sub>M2</sub> |
| assemblages | `assemblages/*/values/g_M2n` | `gamma_M2n` | coefficient partiel γ<sub>M2n</sub> |
| assemblages | `assemblages/*/values/g_M3` | `gamma_M3` | coefficient partiel γ<sub>M3</sub> |
| assemblages | `assemblages/*/values/g_M3s` | `gamma_M3s` | coefficient partiel γ<sub>M3s</sub> |
| assemblages | `assemblages/*/values/g_Mc` | `gamma_Mc` | coefficient partiel γ<sub>Mc</sub> |
| assemblages | `assemblages/*/values/g_Mu` | `gamma_Mu` | coefficient partiel γ<sub>Mu</sub> |
| assemblages | `assemblages/*/values/g_c` | `gamma_c` | coefficient partiel γ<sub>c</sub> |

**La lettre de la pièce reste** (assemblages). Les clés d'un assemblage désignent la pièce par une lettre, et le moteur
compose les noms avec elle (`"nuance_" + pièce`) ; les quelque 90 cotes du même état la portent aussi (`e1S_u`,
`p2_P`). Elle est gardée, et son sens est écrit ici une fois : **P** la pièce porteuse (la poutre principale, ou le
poteau), **S** la pièce portée, **C** la cornière, **pl** le plat ou la platine, **w**, **s**, **i** les éclisses d'âme,
de semelle et intérieures, **c** le poteau d'un pied de poteau. Le propriétaire avait vu en exemple `nuance_poutre` :
écrire la pièce en toutes lettres aurait demandé de renommer aussi les 90 cotes — huit moteurs ligne par ligne.

**Ce qui n'est PAS renommé, et pourquoi.**
- Les cotes des assemblages (`e1S_u`, `p2_P`…) et leurs clés maison (`boulon_u`, `corn_u`, `ancr`, `typ_a`, `id_*`,
  `opt_*`) : elles viennent de l'outil d'origine, le corrigé figé les porte, et « _u » y veut dire « saisi ». À
  reprendre à l'étape 5, quand les huit moteurs seront réunis.
- `acier` = « BE500 » de la fondation de grue : c'est un NOM de nuance, pas la valeur `fyk` ; son schéma est protégé.
- `materiau` de la fiche d'un répartiteur de plancher : une nuance d'acier OU une classe de bois, selon la fiche.
- `nuance_A`, `nuance_B` des soudures : déjà « nuance » suivie de la pièce.
- `durcissement.beton` de la maturité (« lent », « moyen », « rapide ») : une autre grandeur que la classe, sous un
  autre parent. Le même mot à deux endroits de la même note : noté pour l'audit.
- Les RÔLES des sélecteurs (`classe` en maturité, `boulon`, `corniere`) : un petit vocabulaire à part, que l'écran
  envoie mais que l'état ne garde pas.
- Les clés des RÉSULTATS (`materiau["classe"]`, la classe d'une section) et les paramètres des adresses de la
  bibliothèque (`?classe=C30/37`) : les renommer casserait des liens enregistrés.

**Les notes d'avant.** Une note enregistrée avant le 29/12/2026 porte les anciens noms. Elle est relue par UNE table,
`api_web.routeur.RENOMMAGES`, que `renommer` applique avant chaque `normaliser` d'un état reçu (le calcul, le fichier à
télécharger, l'envoi). Sans elle, mesuré : la maturité, les données béton et la poutre en bois REFUSENT la note (« clé
inconnue ») ; un assemblage et un garde-corps reprennent la valeur d'usine SANS UN MOT — une poutre S235 relue S355, un
ancrage 4.6 relu 8.8. Le plan prévoyait de monter la version de chaque état d'un cran : inutile, puisque l'ancien et le
nouveau nom ne peuvent pas se confondre à la même place — la présence de l'ancien nom EST le signal, et le nom
d'aujourd'hui, s'il est déjà là, garde sa valeur. Le routeur est hors des versions des modules : la table, elle, ne
fait bouger aucune version.

**Les versions : neuf modules en changent, pas cinq.** Les cinq renommés, et quatre voisins qui chargent un de leurs
fichiers : les cornières, les soudures et les fondations de grues lisent des fichiers des assemblages (les trous, la
rangée de boulons, les doubles cornières), les charges sur plancher lisent la poutre en bois. Leur calcul ne change
pas : leur témoin d'identité n'est PAS refait, et il doit rester vert tel quel. Mais leur marque « Vérifié » tombe
avec celle des cinq autres. Les onze modules restants gardent leur version. Huit de ces neuf versions avaient déjà
changé depuis le début de la migration : la poutre en bois est la seule qui change ici pour la première fois.

**Le corrigé figé des doubles cornières** (`acier/reference/reference_double_corniere.json`, et la page d'origine que
l'oracle rejoue) garde les noms de l'outil d'origine : c'est un témoin, il ne se réécrit pas. Les suites le traduisent
à la LECTURE, par la même table (`tests/parite_double_corniere.py` : `corrige_lu`, et `saisies` dans l'autre sens pour
la page d'origine). `tests/test_assemblages_parite.py` tient que les saisies traduites sont exactement celles du moteur.

**La preuve.**
- `tests/test_cles_renommees.py` : la table nomme des clés qui existent ; douze notes d'avant (quatre modules, les
  huit configurations d'assemblage, 99 valeurs hors usine) rendent la réponse ENTIÈRE de la note d'aujourd'hui ; neuf
  notes d'avant écrites à la main, qui portent les 27 anciens noms, sont relues avec leurs valeurs ; chaque ligne
  retirée fait rougir, et sept défauts plantés dans le routeur sont vus.
- **Les photos figées** (`tests/reference_refonte/`) nomment les clés. Les photos d'avant des cinq modules, traduites
  par la table, sont celles que la suite gèle aujourd'hui : 131 cas, au caractère près.
- **Le témoin d'identité** aussi. Chaque réponse des cinq modules, rejouée puis remise sous ses noms d'avant, redonne
  l'empreinte du témoin : 13 866 sur 13 866, dont 1 338 notes PDF (le texte et les pixels). Les témoins sont ensuite
  refaits par la procédure (`--regeler`), leurs pas traduits par la table.
- **Le gel de parité** (`tests/parite_gelee`) ne se refait pas. Trois suites lui présentent les saisies des assemblages
  sous les noms qu'il a figés (`tests/noms_d_avant.py` : la table lue à l'envers).
- Le harnais du navigateur et ses sélecteurs (`data-chemin`, `#pk-…`) suivent dans le même commit.
- La mesure : `mesures/2026-12-29_cles_renommees.md`.

**Ce que la preuve a TROUVÉ.** 58 photos d'assemblage sur 59 ne passaient pas : « γ M0 = 1,00 » était devenu
« γ mma_M0 = 1,00 ». L'écran tirait l'indice de γ du NOM de la clé, par position (`"g_M0"[2:]`) ; la clé renommée
`gamma_M0`, la découpe tombait au milieu du mot. Aucune des 58 suites de modules rejouées jusque-là ne le voyait.
Corrigé — le préfixe est retiré par son nom — et tenu par un contrôle direct (`tests/test_cles_renommees.py` : un
libellé ne se tire pas du nom d'une clé). La leçon vaut pour l'étape 6, qui renommera des fichiers : un nom lu par
position casse sans bruit.

## 8. Ce qui n'est PAS dans l'étape 4

- L'écriture des noms de profilés (« L100x100x10 » ici, « L 120x120x15 » là) : l'unifier CHANGE un texte affiché —
  à proposer au propriétaire après la migration, avec les autres améliorations.
- Les doublons de code (assemblages, dalle et prédalle, notes PDF) : étape 5. Le rangement des dossiers et les bancs
  de validation expédiés au navigateur : étape 6. Les commentaires qui décrivent encore l'ancien écran : étape 7.

## 9. Journal

- 28/12/2026 — plan écrit. Rien n'est commencé.
- 28/12/2026 — 4-A1 : le relevé refait dans le code corrige deux lignes du plan (§ 3) ; les sources uniques et leur
  garde sont écrites.
- 28/12/2026 — 4-A1 : la batterie complète trouve une suite à faire suivre (`tests/test_poutre_taux.py` : sa mutation
  de la masse volumique visait, par son texte, la ligne que 4-A1 a réécrite). Corrigée dans un commit à part.
- 28/12/2026 — 4-A2 : faite (§ 4). Quatre changements visibles au lieu d'un, une note de poutre jamais rouverte
  refusée plutôt que vidée, le piège de `beton/position.py`. Décision : 4-A1 et 4-A2 vont en ligne ensemble (§ 2).
- 28/12/2026 — 4-A1 et 4-A2 : contrôlées ensemble, sur l'arbre qui porte les deux (`cafa6eee`) — la batterie (292
  suites vertes sur 292), les dix gardes du corpus, les 23 suites du témoin d'identité, le navigateur (95 morceaux
  verts sur 95, les mêmes noms de contrôles qu'à l'étape 3 à un près : le refus de l'ancien fichier de poutre). Le
  détail : `mesures/2026-12-28_anciens_fichiers.md`, § E. Elles vont en ligne avec ce commit.
- 28/12/2026 — 4-C : le relevé refait sur les 28 feuilles corrige le constat (§ 5). Le premier n'en lisait que neuf
  et prenait les règles `@font-face` pour des polices écrites en dur.
- 28/12/2026 — 4-C, premier temps : fait (§ 5). 1 606 déclarations passent au jeton, la copie de la charte part ; la
  preuve par les feuilles tient (16 600 déclarations), et le navigateur applique la même police à chaque élément
  (112 écrans, 329 807 relevés). L'outil recompte le constat : 38 tailles et 607 graisses, là où le relevé disait 39
  et 619 (un « 16px !important » compté à part ; les douze descripteurs des règles `@font-face` pris pour des
  graisses écrites).
- 28/12/2026 — 4-C : la comptabilité des contrôles TROUVE un contrôle resté vert en voyant moins. Le relevé des
  graisses de `tests/test_polices_site.py` cherchait « font-weight: 650 » dans le texte des feuilles : depuis les
  jetons il n'en voyait plus que 8 sur 10. Il lit les feuilles appliquées ; un contrôle et une mutation tiennent qu'il
  les voit toutes. Le piège est écrit dans `docs/TESTS.md`.
- 29/12/2026 — 4-C : une erreur du constat CORRIGÉE (§ 5). Il disait que les dessins ne suivent pas la police du
  site ; la charte porte pourtant une règle qui l'impose à chaque texte d'un dessin, et le navigateur le confirme
  (4 702 textes sur 56 écrans). Le relevé avait compté des écritures sans lire ce que l'écran APPLIQUE — la leçon de
  la preuve du premier temps, oubliée une fois. Dit à tort au propriétaire le 28/12 ; corrigé auprès de lui le 29/12.
- 29/12/2026 — 4-C, premier temps : contrôlé — la batterie, les dix gardes du corpus, le parcours complet du
  navigateur (95 morceaux verts sur 95, les mêmes noms de contrôles qu'après 4-A2). Le détail :
  `mesures/2026-12-28_charte_ecran.md`, § E. Il va en ligne avec ce commit. Reste le second temps, qui se voit :
  photos au propriétaire d'abord.
- 29/12/2026 — 4-C, second temps, la partie qui ne se voit pas : faite (§ 5). Sept jetons de graisse deviennent cinq,
  un par fichier servi ; 13,5 et 15 px deviennent des marches ; 180 écritures en dur deviennent 117. Le plan voulait
  tout le second temps visible : le relevé au navigateur a montré qu'un tiers ne l'est pas. Une phrase du premier
  temps était inexacte (« les douze tailles les plus employées ») : corrigée ici, dans le document de la charte et,
  par une note datée, dans la mesure du 28/12.
- 29/12/2026 — 4-C, second temps, la partie qui ne se voit pas : contrôlée. Batterie 293 suites sur 293 (21 536
  contrôles), dix gardes des notes (642), comptabilité 21 604 → 21 605 noms (2 perdus, 3 nés : deux contrôles
  renommés, un né — la suite suit), parcours du navigateur 95 morceaux sur 95 (8 644 contrôles, les mêmes noms qu'au
  premier temps). La mesure : `mesures/2026-12-29_charte_ecran_echelle.md`. Elle va en ligne avec ce commit. Reste la
  partie qui se voit : photos au propriétaire d'abord.
- 29/12/2026 — 4-C, second temps, la partie qui se voit : faite sur la branche `rs/mig4c3-charte-visible`, PAS en
  ligne. Le plan voulait ranger 63 réglages à la main d'un coup ; la première mesure a trouvé qu'un indice réglé à 8 px
  TENAIT une ligne de tableau au téléphone, et qu'une taille de 9,5 px tenait des rangées de puces. La règle est
  devenue : ne ranger que ce que la mesure a vu sans effet. 37 rangés, 26 gardés (4 tiennent une mise en page,
  22 non mesurés) ; 117 écritures en dur deviennent 80. Photos avant et après envoyées au propriétaire ; le contrôle
  complet (suites, gardes, navigateur) se rejoue avant la mise en ligne, s'il donne son accord.
- 29/12/2026 — 4-D : faite (§ 6), sur la branche `rs/mig4d-charte-pdf`. Un module pour les polices et les tailles des
  notes PDF ; 133 noms de police deviennent des lectures de la charte ; aucune valeur ne change. Deux chiffres du plan
  étaient faux par défaut : 142 noms de police (pas 140), 323 tailles écrites à l'appel (pas une quarantaine). Les
  versions des modules ne bougent pas. Reste le contrôle complet, puis la mise en ligne : rien ne se voit.
- 29/12/2026 — 4-D : contrôlée, sur le commit `6a3e5cc9`. Batterie 294 suites sur 294 (21 549 contrôles), dont les
  treize témoins d'identité qui portent des notes (4 941 notes, le texte et les pixels) ; dix gardes des notes (642) ;
  comptabilité : aucun nom perdu, 13 nés (la garde de la charte). La mesure : `mesures/2026-12-29_charte_pdf.md`. Le
  parcours du navigateur n'est pas joué pour elle seule : il l'est une fois, sur la construction qui réunit 4-D et
  4-B, et elles vont en ligne ensemble.
- 29/12/2026 — 4-B : faite (§ 7), sur la branche `rs/mig4b-cles`. 27 clés d'état changent de nom dans cinq modules ;
  une table dans le routeur relit les notes d'avant. Trois écarts au plan : la pièce d'un assemblage garde sa LETTRE
  (`nuance_P`, pas `nuance_poutre`) ; la version des états ne monte pas (l'ancien nom est le signal) ; les témoins qui
  ne se refont pas — le corrigé des doubles cornières, le gel de parité — sont lus à travers la table, pas réécrits.
- 29/12/2026 — 4-B : la preuve par les photos figées TROUVE un défaut du renommage (« γ mma_M0 » : un libellé tiré du
  nom d'une clé, par position). Corrigé, et tenu par un contrôle direct (§ 7).
- 29/12/2026 — 4-B : le témoin d'identité prouvé à travers le renommage — 13 866 réponses sur 13 866 redonnent
  l'empreinte d'avant une fois leurs noms remis, dont 1 338 notes PDF —, puis refait par la procédure, qui mesure la
  même chose de son côté (aucun parcours lu autrement, aucune note changée). Neuf modules changent de version : les
  cinq renommés, et quatre voisins qui chargent un de leurs fichiers (cornières, soudures, fondations de grues,
  charges sur plancher) ; leur marque « Vérifié » tombe, leur calcul ne change pas.
- 29/12/2026 — 4-B : contrôlée. Parcours du navigateur 95 morceaux sur 95 (8 644 contrôles, les mêmes noms que la
  version en ligne) ; une note enregistrée avant le renommage se rouvre dans le navigateur avec ses valeurs. Batterie
  295 suites sur 295 (21 570 contrôles). Quatre gardes des notes ont rougi à la porte : le registre des documents du
  corpus listait 1 093 documents sous le nom que leur donnaient les clés d'avant. Classé « la suite suit », avec sa
  preuve — le corpus d'avant régénéré et apparié à celui d'après : 3 324 PDF identiques à l'octet, seuls des noms
  changent. Le registre est réécrit par son outil, dans un commit à part ; les dix gardes sont vertes (642) ;
  comptabilité : 28 noms perdus, qui citaient une clé renommée et renaissent sous le nom d'aujourd'hui, et 21 nés. La
  mesure : `mesures/2026-12-29_cles_renommees.md`, § J. 4-D et 4-B vont en ligne ensemble ; reste la partie de la
  charte de l'écran qui se voit, après l'accord du propriétaire.
- 29/12/2026 — 4-D et 4-B : en ligne ensemble (`e85da148`). La batterie est rejouée sur le dernier commit, qui
  n'ajoute que des documents et le registre du corpus : 295 suites sur 295 (21 570 contrôles), la même comptabilité
  que la passe d'avant. Le site construit est celui que le navigateur a parcouru. Reste, pour l'étape 4, la partie de
  la charte de l'écran qui se voit : elle attend l'accord du propriétaire.
- 29/12/2026 — 4-C, la partie qui se voit : le propriétaire donne son accord (« S'il y a des choses à mettre en ligne,
  tu les mets en ligne »). Elle est réunie à la branche de l'étape 6 (`rs/mig6-rangement`) et va en ligne avec elle,
  sous un seul contrôle. Sa mesure des lignes, prise sur sa branche (commit `94b42a4a`), reste dans
  `mesures/2026-12-29_charte_ecran_visible.md` ; `TAILLE_DU_CODE.md` la compte avec l'étape 6.
- 29/12/2026 — 4-C, la partie qui se voit : le parcours complet au navigateur, joué sur la branche réunie, TROUVE
  un défaut (94 morceaux verts sur 95 ; 8 642 contrôles verts, 2 rouges, dans `boites · armatures`) : sur un écran
  de 1440 px, le tableau des armatures dépasse son cadre de 1 px et les chiffres de sa dernière colonne passent à
  3,5 px du bord de leur carte. La cause : deux des 13 tailles rangées (les unités des en-têtes, 9,5 px → 10 px).
  Elles reviennent à 9,5 px, inscrites au registre avec leur raison (80 → 82 écritures) ; les trois morceaux de la
  page, rejoués, sont verts (14, 22 et 56 contrôles). La mesure avait vu ce texte bouger de 3,6 px sans relever de
  débord : sa révision le dit (`mesures/2026-12-29_charte_ecran_visible.md`, § J).
