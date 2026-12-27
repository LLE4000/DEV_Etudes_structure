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
| `.dx-m` moyenne | tablette debout 820 × 1 180 | 718 × 420 ; 718 × 368 quand l'en-tête de la feuille prend deux lignes (`DEBOUT_BASSE` : la barre du choix de profilé, à cinq travées) |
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
- Au téléphone, la place est la même — 358 px — sur une page à établi (`css/etabli.css`) et sur une page sans (Données béton, Enrobage,
  Tableau des armatures, Catalogue) : le bloc du téléphone de `css/site.css` y serre la toile et les côtés d'un DESSIN, que la charte
  laisse à 10 et 18 px (332 px : « parement exposé » tombait à 8,5 px). `css/charte.css` est la copie de la maquette, réécrite à chaque
  construction : elle se surcharge dans `site.css`. `tests/test_dessins_ecran.py` lie ces marges à `ETROITES`. Une vue du plancher
  (`.chp-vue`) garde 4 px de chaque côté : `dessin_plancher.MARGE_VUE`, liée à `css/modules/plancher.css` par
  `tests/test_plancher_charges_dessin.py`.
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

- **Partout : les traits d'abord, les noms ensuite.** Un texte se peint APRÈS tous les traits, ceux des autres textes compris : l'axe d'un
  objectif, la ligne d'attache d'une cote, une déformée passent derrière lui, jamais dessus. Là où il n'a pas de fond, un détour blanc
  interrompt le trait (`paint-order`). Les dessins du kit (cornière, assemblages, garde-corps) sont remis dans cet ordre à l'écran, sans
  toucher leur schéma : `api_web/dessin_kit.py`, `noms_dessus` ; un titre sur deux lignes y garde son interligne quand il grandit.
- **Choix de profilé, poutre bois** : les cotes courtes s'écrivent à côté de leur ligne ; les charges montent d'un étage quand elles
  se superposent ; un appui, un maintien, un nom de cas long ont leur place avant les valeurs. La section : la feuille s'élargit pour le
  nom de la famille, plus large qu'un profilé haut et mince. Une grande réaction s'écarte de l'appui plutôt que de sortir de la feuille.
  Une limite de flèche DÉPASSÉE s'écrit au-delà des déformées, un filet jusqu'à elle ; au téléphone, « L/300 » seul contre son tireté : la
  légende dit sa valeur.
- **Flambement** : « z » du croquis hors de la cornière ; la désignation des courbes avec leur indice (a₀) ; N_Ed tel que tapé ; « Euler
  1/λ² » est une place prise pour le nom d'un point, et ce nom reste contre son point, à gauche quand les courbes se serrent à droite.
- **Section béton** : la vue « Toutes » dessine chaque section SANS ses cotes (elles se lisent sur sa vue) ; les efforts dessous, tels
  que tapés.
- **Dalle, prédalle** : la marge d'une cote verticale vient de la longueur de son texte ; les légendes se replient à la largeur de la
  coupe ; les hauteurs de texte des deux coupes sont les mêmes.
- **Rigidité du sol** : les phrases sous les graphiques sont ôtées (elles répétaient la légende) ; au téléphone, la colonne des noms de
  couches descend sous la coupe ; les traits de la nappe et de l'assise prennent leur place avant les valeurs ; une semelle posée au
  terrain monte au-dessus de lui avec sa pression, la marge du haut les suit ; une couche mince garde son module, une couche haute son nom
  entier (trois lignes) ; les numéros des zones de Robertson sont au-dessus de leur panneau, la courbe I_c passait dessus.
- **Âge du béton** : une étiquette sur une ou deux lignes, « f_ck » avec son indice ; la date de l'objectif au dixième supérieur, comme le
  résultat.
- **Taux d'armature, armatures, enrobage, catalogue** : au téléphone, la feuille rend sa marge au dessin. Les axes principaux d'une
  cornière s'arrêtent où s'arrêtent y-y et z-z : « v » passait sur « b = 100 ».
- **Soudures** : les ENCARTS de la page (l'élévation, la coupe des deux plats), la légende des efforts, les flèches de charge et de flux
  sont des places prises ; le nom « G » a sa liste de places. Un gabarit (platine, tube, gousset) écrit ses efforts sous le nom et la
  valeur de leur champ : la vue de face d'un profilé disait « V_y = 60 kN » là où la phrase disait « Vz +60 · Vy +35,5 ». Ni le taux ni
  « G » ne se posent sur la flèche d'un symbole de soudure. La note du garde-corps, qui prend cette vue pour la soudure d'un montant, en profite.
- **Fondation de grue** : les cotes de la platine et des plots s'étagent ; les textes de l'interface ferme se replient ; la valeur du
  classeur se pose d'un côté ou de l'autre de son tireté, à l'écran seulement (la note garde ses dessins au trait près).
- **Générateur SAF, la carte des armatures** : les repères des renforts prennent chacun une place libre, le long de leurs barres puis à
  leur bord, du côté du milieu de la dalle ; trop pour la feuille (24 renforts au téléphone), tous s'écrivent « R21 » au lieu de
  « R21 · 6 Ø12 », comme dans la note : la fenêtre « Principe d'armatures » dit leurs barres.
- **Bibliothèque** : poutre continue, une réaction par étage quand deux appuis sont proches ; enrobages, tablette debout, le croquis
  au-dessus de la feuille de calcul ; sections, les noms « y » et « z » restent dans la vue quand on zoome (`data-sq-glisse`).

## 4. Le contrôle

- **Au navigateur** : `node site/web/verifier_site.js <adresse> <dossier> dessins:<clé>` (un module ou une bibliothèque ; sans clé,
  tout). Chaque état de `tests/etats_dessins_ecran.py` — les cas de référence dont les dessins diffèrent, et des cas CONSTRUITS :
  noms longs, douze montants, huit éléments, cotes très petites, très grandes, négatives — est semé dans la mémoire du navigateur et
  ouvert au PC, à la tablette, au téléphone, avec Inter ; les cas construits aussi avec une police de secours (DejaVu Sans), au PC et au
  téléphone. Sont jugés : les vues qu'aucun autre état n'a montrées trait pour trait, les dessins des cadres et des fenêtres, et, au
  premier et au dernier état, le plein écran et une fenêtre de PC étroite (1 240 × 800). Chaque module joue les TÉMOINS du
  juge, à un format (il tourne d'un module à l'autre) : un texte cloné et décalé de 0,3 em, un fond peint après un texte, une tache de sa
  couleur dessous, un texte rapetissé, un texte poussé dehors — chacun doit rougir. Un module s'ouvre UNE fois : la même page passe du PC
  à la tablette, au téléphone, puis à la police de secours, par les commandes que Playwright donne lui-même au navigateur.
- **Les preuves du juge** (27/12/2026), jouées avec les témoins : trois règles nées de ses erreurs, chacune rouge sans elle. Un texte
  SOUS LE PLI d'une boîte qui défile n'est pas « hors » — on y arrive en faisant défiler (la fenêtre de calcul d'un téléphone) ; le
  même, dans une boîte qui ne défile pas, l'est. Un texte PÂLI par le bord estompé d'une boîte qui défile de côté (`css/site.css`,
  `[data-bords]` : la coupe d'un hourdis au téléphone) n'est pas « noyé » : il est relu au milieu de l'écran, comme un texte caché ; le
  même, là où rien ne défile, l'est. Une cote fine tournée d'un quart de tour n'est pas « cachée » pour une fraction de pixel entre
  ses deux photos : le cœur d'un texte se cherche à un pixel près. Et le reflet d'un décor (`aria-hidden="true"` : le relief d'un
  boulon) n'est pas jugé.
- **Les gestes**, au premier état de chaque module et à chaque format : une pièce cliquable de chaque sorte (une armature, une cote qui se
  tape, un profilé, un champ, le prix d'un poste) se touche où l'œil la voit, son clic répond ; le zoom agrandit et garde la composition.
  La sonde cherche un point de la pièce sur la grille de sa boîte, puis au milieu de chacun de ses traits (une pièce faite de traits
  fins : les barres d'une nappe), et le vise au pixel ENTIER : le doigt se pose au pixel, et le milieu d'un trait de cote d'un
  demi-pixel, « sur la pièce » à une fraction de pixel, ne se touche pas (l'élévation du taux d'armature, 27/12/2026).
- **Regarder, essayer** : `DESSINS_PHOTOS=1` garde la photo de chaque dessin jugé ; `DESSINS_ETATS='-dur-|-ref-00$'` ne joue que ces états ;
  `DESSINS_BREF=1`, les vues aux trois formats seulement (ni plein écran, ni fenêtre étroite, ni police de secours).
- **Sans navigateur** : `tests/test_dessins_ecran.py` — la taille de chaque texte de chaque composition ; LES BOÎTES DES LETTRES
  (`tests/boites_dessin.py`) : l'encre de chaque texte, avec les vraies lettres d'Inter (`tests/donnees/inter_lettres.json`) et la barre d'un
  « λ̄ », à la place la plus serrée de sa composition — aucun n'en touche un autre ni ne s'en approche plus que la règle du § 1, ne sort, n'est
  couvert par une forme ni TRAVERSÉ par un trait, même fin, peints après lui ; les mêmes pièces d'une composition à l'autre, les copies
  nommées (seuils, encarts, corps), les cas qui ont coûté, et les mutations. Ce juge passe sur TOUS les états en quelques minutes : il a
  trouvé, sur des cas de référence, ce que les états construits ne serraient pas (la mesure datée, § C). Il ne voit ni une lettre perdue sur
  sa couleur, ni un texte oblique contre un autre, ni un bouton de la page posé dessus, et il croit la place du § 2 : c'est la vraie page
  qui a montré l'en-tête de deux lignes. Le pixel reste le dernier mot.

Un cas construit nouveau s'ajoute à `DURS` ; une saisie que le moteur refuse fait rougir la suite.

## 5. Limites connues

- **Petit portable (1 280 × 800), petite tablette couchée (1 024 × 768)** : quelques dessins y restent sous 9 px (tableau du § 2). Le
  plein écran et le zoom les rendent entiers ; une quatrième composition coûterait un tiers de réponse en plus.
- Une vue qui est un TABLEAU (coupe de bibliothèque, « Catalogue » du plancher) n'est pas un dessin : ses textes suivent la page.
- **Générateur SAF** (24/12/2026) : un trait fin passe encore sur trois noms de la carte — l'isobare « 0,50 kg/cm² », et « BY2 » et « P3 »
  au téléphone : l'ordre de ses traits est dans `api_web/dessin_saf.py`. La suite les nomme à chaque passage (`TRAVERSES`) sans rougir.
- **Fondations de grue**, légende des diagrammes : au téléphone, la ligne « enveloppe de toutes les positions et de tous les cas de la
  grue » est repliée par l'ÉCRAN (`api_web/fondation_grue._replier_enveloppe`) ; le schéma, partagé avec la note, l'écrit d'une
  ligne. Sa place est dans le schéma (`beton/fondation_grue/schemas.py`), quand ce fichier pourra se toucher.
- **Une étiquette posée sur la pièce** n'est pas une faute pour les juges (aucun texte n'en touche un autre) : « a 4 » couvre un trou de la
  platine du garde-corps ; au téléphone, « N ELS = … » couvre l'ancrage du milieu de la cornière. Leurs places sont dans leurs schémas,
  partagés avec les notes.
