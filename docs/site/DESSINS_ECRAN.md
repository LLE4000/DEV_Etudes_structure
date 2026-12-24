# Les dessins de l'écran

Lot DH, étape 5 (part E2b, 23/12/2026). Ce document dit la règle d'un dessin SVG du site, comment un dessin la tient, ce qui a
été décidé module par module, et le contrôle qui la garde. La mesure datée, avant et après :
`docs/site/mesures/2026-12-24_dessins_ecran.md`. Les dessins des NOTES ont leur juge et leur document à eux
(`tests/test_textes_dessins.py`, `docs/acier/NOTES_A3.md`).

## 1. La règle

Sur chaque vue de la toile, dans chaque fenêtre de calcul et chaque bibliothèque, aux trois formats, aucun texte de dessin :

| faute | ce qu'elle veut dire |
|---|---|
| **touche** | deux textes qui partagent de l'encre, ou à moins d'un sixième de leur taille côte à côte, ou à moins de 0,5 px l'un sur l'autre |
| **caché** | plus de 15 % de son encre est peinte par-dessus : le fond d'une étiquette, un trait, un encart, un bouton posé sur le dessin |
| **noyé** | rien ne le cache, mais plus de 30 % de son encre est posée sur sa propre couleur ou presque (contraste sous 2) : « G » gris sur la pointe rouge d'une flèche |
| **hors** | son encre sort du dessin, ou de la fenêtre sans défilement pour l'atteindre |
| **petit** | le corps du texte fait moins de **9 px** à l'écran, au format où il se lit (un indice suit son texte) |

La mesure est au PIXEL (`site/web/outils/juge_dessins.js`) : les boîtes des lettres disent quels textes sont voisins, puis chaque
texte est photographié seul. Le juge ne sait rien de la façon dont un dessin place ses textes : la règle et la mesure sont deux
sources.

## 2. Un dessin, plusieurs compositions

Un dessin remplit sa feuille : ses textes grandissent et rétrécissent avec elle. Composé une seule fois pour la toile d'un PC, il
s'écrivait en 4 à 8 px au téléphone. Il se compose donc une fois par FEUILLE, aux mêmes valeurs, avec les mêmes pièces cliquables et
les mêmes cotes (`api_web/dessin_formats.py`) :

| composition | feuille | place mesurée (px) |
|---|---|---|
| `.dx-l` large | PC 1 440 × 900 ; tablette couchée 1 180 × 820 | 648 × 675 ; 696 × 563 |
| `.dx-m` moyenne | tablette debout 820 × 1 180 | 718 × 420 |
| `.dx-e` étroite | téléphone 390 × 844 | 358 × libre (la page défile) |
| `.dx-e`, entière dans la feuille (`dxp`) | petit portable 1 280 × 800 ; petite tablette couchée 1 024 × 768 | 488 × 549 ; 540 × 494 |

- Les trois tiennent dans UN `<svg class="dx">` ; la feuille choisit (`@container feuille`, 480 px), le plein écran aussi. Rien ne
  change dans la page : un clic, une cote, un survol, le zoom et la molette agissent sur celle qui se voit.
- Hors du téléphone, une feuille SERRÉE (moins de 565 px) ne défile pas : elle montre l'étroite, entière, quand la large n'y tient pas
  9 px et que l'étroite s'y lit mieux (`dessin_formats.deux`, `SERREES`).
- `composer(ident, titre, dessiner)` cherche, pour chaque place, le plus petit agrandissement des textes qui les met à 9 px. Le dessin
  se construit AUTOUR de cette taille (marges, étages de cotes, étiquettes) ; un dessin où tout se lit déjà reste seul.
- Les identifiants (motifs, dégradés, `url(#…)`) sont ceux de chaque composition.
- Un dessin partagé avec une note (cornière, assemblages, garde-corps, plancher, Générateur SAF) garde son dessin de note : seule la
  taille de ses textes change à l'écran (`api_web/dessin_kit.py`, `api_web/dessin_plancher.py`, `api_web/saf.py`).
- La VIGNETTE d'une note (l'accueil) est la composition du PC, seule (`js/toile.js`, `vignetteDe`).
- Le PLEIN ÉCRAN montre le dessin ENTIER : un dessin plus haut que le téléphone y rétrécit, et on y zoome (pincer, la molette) ; ses
  textes n'y sont pas jugés à leur taille, tout le reste l'est.
- Un diagramme dans une FENÊTRE de calcul (Générateur SAF, la couverture des bandes) a deux compositions, choisies par la largeur de la
  fenêtre (`css/modules/saf.css`) ; sa légende est du texte de la page.

## 3. Où se posent les textes

Un texte va à la première place LIBRE de sa liste (`rdm/placement.py`, la règle des notes) : ce qui est déjà posé — une cote, une
courbe, une flèche, un encart de la page — lui est déclaré. Sans place : une ligne de plus, ou la légende. Jamais une position « à
l'œil ».

Ce qui a été décidé, dessin par dessin :

- **Choix de profilé, poutre bois** : les cotes courtes s'écrivent à côté de leur ligne ; les charges montent d'un étage quand elles
  se superposent ; un appui, un maintien, un nom de cas long ont leur place avant les valeurs.
- **Flambement** : « z » du croquis hors de la cornière ; la désignation des courbes avec leur indice (a₀) ; N_Ed tel que tapé.
- **Section béton** : la vue « Toutes » dessine chaque section SANS ses cotes (elles se lisent sur sa vue) ; les efforts dessous, tels
  que tapés.
- **Dalle, prédalle** : la marge d'une cote verticale vient de la longueur de son texte ; les légendes se replient à la largeur de la
  coupe ; les hauteurs de texte des deux coupes sont les mêmes.
- **Rigidité du sol** : les phrases sous les graphiques sont ôtées (elles répétaient la légende) ; au téléphone, la colonne des noms de
  couches descend sous la coupe ; les traits de la nappe et de l'assise prennent leur place avant les valeurs.
- **Âge du béton** : une étiquette sur une ou deux lignes ; la date de l'objectif au dixième supérieur, comme le résultat.
- **Taux d'armature, armatures, enrobage, catalogue** : au téléphone, la feuille rend sa marge au dessin.
- **Soudures** : les ENCARTS de la page (l'élévation, la coupe des deux plats), la légende des efforts, les flèches de charge et de flux
  sont des places prises ; le nom « G » a sa liste de places. Un gabarit (platine, tube, gousset) écrit ses efforts sous le nom et la
  valeur de leur champ : la vue de face d'un profilé disait « V_y = 60 kN » là où la phrase disait « Vz +60 · Vy +35,5 ».
- **Fondation de grue** : les cotes de la platine et des plots s'étagent ; les textes de l'interface ferme se replient.
- **Bibliothèque** : poutre continue, une réaction par étage quand deux appuis sont proches ; enrobages, tablette debout, le croquis
  au-dessus de la feuille de calcul ; sections, les noms « y » et « z » restent dans la vue quand on zoome (`data-sq-glisse`).

## 4. Le contrôle

- **Au navigateur** : `node site/web/verifier_site.js <adresse> <dossier> dessins:<clé>` (un module ou une bibliothèque ; sans clé,
  tout). Chaque état de `tests/etats_dessins_ecran.py` — les cas de référence dont les dessins diffèrent, et des cas CONSTRUITS :
  noms longs, douze montants, huit éléments, cotes très petites, très grandes, négatives — est semé dans la mémoire du navigateur et
  ouvert au PC, à la tablette, au téléphone, avec Inter ; les cas construits aussi avec une police de secours (DejaVu Sans), au PC et au
  téléphone. Sont jugés : les vues qu'aucun autre état n'a montrées trait pour trait, les dessins des cadres et des fenêtres, et, au
  premier et au dernier état, le plein écran et une fenêtre de PC étroite (1 240 × 800). Chaque module joue les TÉMOINS du
  juge, à un format (il tourne d'un module à l'autre) : un texte cloné et décalé de 0,3 em, un fond peint après un texte, une tache de sa couleur dessous, un texte rapetissé, un texte
  poussé dehors — chacun doit rougir. Un module s'ouvre UNE fois : la même page passe du PC à la tablette, au téléphone, puis à la
  police de secours, par les commandes que Playwright donne lui-même au navigateur.
- **Les gestes**, au premier état de chaque module et à chaque format : une pièce cliquable de chaque sorte (une armature, une cote qui se
  tape, un profilé, un champ, le prix d'un poste) se touche où l'œil la voit, son clic répond ; le zoom agrandit et garde la composition.
- **Regarder, essayer** : `DESSINS_PHOTOS=1` garde la photo de chaque dessin jugé ; `DESSINS_ETATS='-dur-|-ref-00$'` ne joue que ces états ;
  `DESSINS_BREF=1`, les vues aux trois formats seulement (ni plein écran, ni fenêtre étroite, ni police de secours).
- **Sans navigateur** : `tests/test_dessins_ecran.py` — la taille de chaque texte de chaque composition, les mêmes pièces d'une
  composition à l'autre, les copies nommées (seuils, encarts, corps), les cas qui ont coûté, et les mutations.

Un cas construit nouveau s'ajoute à `DURS` ; une saisie que le moteur refuse fait rougir la suite.

## 5. Limites connues

- **Petit portable (1 280 × 800), petite tablette couchée (1 024 × 768)** : quelques dessins y restent sous 9 px (tableau du § 2). Le
  plein écran et le zoom les rendent entiers ; une quatrième composition coûterait un tiers de réponse en plus.
- Une vue qui est un TABLEAU (coupe de bibliothèque, « Catalogue » du plancher) n'est pas un dessin : ses textes suivent la page.
