# Mesure du 29/12/2026 — la charte de l'écran, second temps : ce qui se voit

*Migration vers le seul site, étape 4, livraison 4-C (`../MIGRATION_ETAPE_4.md`, § 5 ; `../CHARTE_GRAPHIQUE.md`, § 4). Cette
mesure suit celle de la partie qui ne se voit pas (`2026-12-29_charte_ecran_echelle.md`).*

## Conditions

- Dépôt `DEV_Etudes_structure`, branche `rs/mig4c3-charte-visible`, commit `94b42a4a` ; l'état d'avant est le commit
  `9e4ff8c0` (en ligne depuis le 29/12/2026, 03 h 31 UTC).
- Machine de travail, 4 cœurs ; Chromium de Playwright, sans écran. Les deux sites sont servis côte à côte, le même
  navigateur ouvre l'un puis l'autre.
- Les relevés sont du 29/12/2026, entre 03 h 35 et 05 h 00 UTC.
- Les outils de travail nommés ici (`ecarts3.js`, `gestes3.js`, `appliquer4.py`) ne sont pas au dépôt : ce sont des
  relevés à usage unique. Ce qui dure est dans les feuilles, le registre et `tests/test_charte_ecran.py`.
- **Rien de cette livraison n'est en ligne à la date de cette mesure** : elle change ce que l'œil voit, les photos
  avant et après sont chez le propriétaire, et la mise en ligne attend son accord.

## A. Ce qu'il y avait à ranger

Après la partie qui ne se voit pas, le registre gardait 117 écritures en dur, dont **63 marquées « à ranger »** :

| ce que c'est | règles | ce que le plan voulait en faire |
|---|---:|---|
| un indice (`sub`) réglé à la main : 8,5 px ×17, 8 px ×12, 9,5 px ×5, 7,5 px, 75 % | 36 | le retirer : la règle générale s'applique |
| une taille entre deux marches : 9,5 px ×16, 14,5 px ×8, 8,5 px ×1 | 25 | la marche voisine (10, 15 ou 9 px) |
| une feuille d'impression : 9,5 px | 2 | la marche voisine |

Un demi-pixel d'écart sur le papier. La question était : est-ce que ce demi-pixel DÉPLACE quelque chose ?

## B. La méthode : le navigateur, règle par règle

Deux relevés, chacun fait sur le site d'avant et sur le site d'après, élément par élément (la taille de police
appliquée, la boîte au centième de pixel, si l'élément se voit, s'il déborde) :

- **à l'ouverture** de chaque page (`ecarts3.js`) : 28 pages, quatre formats — PC (1440 × 900), tablette couchée
  (1024 × 768), tablette debout (820 × 1180), téléphone (iPhone 13) —, 112 écrans, 324 852 éléments ;
- **après un geste** (`gestes3.js`) : la plupart des réglages visés vivent dans des vues qu'on n'atteint que d'un clic.
  Le relevé ouvre donc chaque rubrique des trois bibliothèques, leurs sous-vues, leurs volets repliés et leurs fiches,
  et, pour les modules, les onglets du téléphone, les vues et les fiches : **459 vues** sur 28 pages, à trois
  formats (PC, tablette debout, téléphone), 1 305 839 mesures d'éléments. Les mêmes gestes
  sont joués sur les deux sites, et l'arbre des éléments est comparé vue par vue : il est le même partout.

Trois signaux sont cherchés : **un retour à la ligne** (un élément dont la hauteur change de 6 px ou plus), **un
déplacement de 6 px ou plus** (une puce qui change de rangée), **un débord** qui naît (un contenu plus large que sa
boîte, coupé ou non). Chaque règle visée est suivie par son sélecteur : la mesure dit si elle a été VUE (au moins un
élément visible dans au moins une vue) et ce que sa taille devient.

La règle de décision est écrite avant de regarder : **une règle n'est rangée que si la mesure l'a vue et n'a rien
trouvé ; sinon elle reste telle quelle.**

## C. Ce que la première mesure a trouvé

Les 63 règles appliquées d'un coup, la mesure trouve :

- **un retour à la ligne**, au téléphone : dans le tableau de contrôle des boulons, la ligne « γM3,ser · coefficient
  partiel, catégorie B (ELS) · 1,10 » passe sur deux lignes (+14 px, dans 5 vues). L'indice du tableau était réglé à
  8 px ; la règle générale lui donne 8,64 px, et la ligne ne tient plus.
- **des puces qui se déplacent**, dans le volet « Affichage » de la bibliothèque des profilés : à 10 px au lieu de
  9,5, chaque puce s'élargit, les suivantes se décalent (jusqu'à 7,6 px sur PC et tablette) et, au téléphone, l'une
  change de rangée. L'indice de ces puces fait la même chose à lui seul : réglé à 8,5 px, il passerait à 9,36 px au
  téléphone.
- aucun débord, aucun autre retour à la ligne.

Ces réglages à la main ne sont donc pas des oublis : ils TIENNENT une mise en page. Ils restent, et la feuille dit
maintenant pourquoi, à côté de la règle.

## D. Le tri des 63 règles

| sort | règles | lesquelles |
|---|---:|---|
| **rangée** : vue, et rien ne bouge | **37** | 24 indices retirés, 13 tailles passées à la marche voisine |
| gardée : elle tient une mise en page (mesuré) | 4 | l'indice du tableau de contrôle des boulons ; les puces du volet « Affichage » (deux règles) et leur indice |
| gardée : l'impression, non mesurée à l'écran | 2 | `.rdm-st`, `.bib-sources` dans `@media print` |
| gardée : pas vue par la mesure | 20 | la liste ci-dessous |

Les 20 règles que la mesure n'a pas vues (aucun élément visible dans les 459 vues : une vue qui demande
une saisie, un cas rare, ou une règle sans élément aujourd'hui) restent telles quelles :

`.bib-pose .bib-pt sub` ; `.brs-fig figcaption sub` ; `.rdm-st th sub, .rdm-st td sub` ; `.fo-leg sub` ; `.fo-s > h3
sub` ; `.bib-feu td .c-b i, .bib-feu td .c-a i:first-child` ; `.bib-feu td .c-b i sub` ; `.bib-feu td small` ;
`.bib-notes sub` ; `.bu-proj .list .head .btn.primary` ; `.mtop .t b` ; `.et-tag.l` ; `.et-fi-t .dim sub` ;
`.et-fiche-xt thead th sub` ; `.age-obj .age-ores sub` ; `.cat-t .cat-tag` ; `.cat-t .cat-k` ; `.cat-cols .case small`
; `.db-tab thead th small` ; `.db-feu td small`.

Les 13 tailles rangées : 9,5 px → `--t-mini-s` (10 px) pour six règles (les unités sous un en-tête de colonne des
tableaux de la bibliothèque, des armatures et des ancrages ; un bouton de l'outil des sections au téléphone), 8,5 px →
`--t-micro` (9 px) pour une, 14,5 px → `--t-tres-grand` (15 px) pour cinq (au téléphone : les onglets, le bouton de
l'accueil, une ligne de la liste des projets ; le résultat d'une fiche de boulon ; les boutons de forme de l'outil des
sections), et 14,5 px → `--t-grand` (14 px) pour une (`.verdict.gv .gov b`, qui reste plus petit que son voisin).

**La règle générale des indices gagne un plancher** : `sub { font-size: max(.72em, 8px) }`. Un indice vaut 72 % de son
texte, jamais moins de 8 px. C'est ce que la plupart des réglages à 8 px faisaient à la main, tableau par tableau :
avec le plancher, quatre d'entre eux partent sans changer un seul pixel là où ils ont été vus.

## E. L'état final, mesuré

Les 37 règles rangées et le plancher en place, les deux relevés sont refaits.

**À l'ouverture** (112 écrans, 324 852 éléments) : le même arbre partout ; 73 écrans où une taille change,
25 où une boîte visible bouge ; le plus grand déplacement est de **3,6 px** (l'unité sous une colonne du tableau
des armatures) ; aucune page ne change de hauteur ni de largeur ; aucun débord ne naît.

**Après un geste** (459 vues) :

| | |
|---|---:|
| vues où l'arbre des éléments diffère | 0 |
| vues où une taille visible change | 320 |
| vues où une boîte visible bouge | 208 |
| … de 2 px ou plus | 39 |
| … de 6 px ou plus | **0** |
| le plus grand déplacement | 3,6 px |
| éléments dont la hauteur change de 6 px ou plus (un retour à la ligne) | **0** |
| débords nés | **0** |
| vues où la page change de largeur | 0 |
| vues où la page change de hauteur | 5 (la rubrique des boulons au téléphone : 1 à 2 px sur 2 500 à 2 900) |

**Ce que l'œil peut voir** — les tailles appliquées qui changent, dans les 459 vues (éléments visibles, comptés
une fois par vue) :

| avant | après | écart | éléments vus |
|---:|---:|---:|---:|
| 7,2 px | 8 px | +0,8 px | 12 |
| 7,56 px | 8 px | +0,44 px | 90 |
| 7,92 px | 8 px | +0,08 px | 586 |
| 8 px | 8,28 px | +0,28 px | 219 |
| 8 px | 8,64 px | +0,64 px | 6 |
| 8,5 px | 8 px | −0,5 px | 201 |
| 8,5 px | 8,28 px | −0,22 px | 263 |
| 8,5 px | 8,64 px | +0,14 px | 192 |
| 8,5 px | 9 px | +0,5 px | 235 |
| 9,5 px | 9 px | −0,5 px | 375 |
| 9,5 px | 9,36 px | −0,14 px | 135 |
| 9,5 px | 9,72 px | +0,22 px | 120 |
| 9,5 px | 10 px | +0,5 px | 187 |
| 14,5 px | 14 px | −0,5 px | 1 |
| 14,5 px | 15 px | +0,5 px | 437 |

Aucun texte ne change de plus de 0,8 px. Les trois premières lignes sont le plancher (un indice de 7,2 à 7,9 px monte
à 8 px).

## F. Les limites de cette mesure

- **Elle ne voit pas tout le site.** Les gestes ouvrent les rubriques, les sous-vues, les volets, les fiches et les
  onglets ; ils ne saisissent rien. Une vue qui n'apparaît qu'après une saisie n'est pas mesurée : c'est pour cela que
  20 règles restent telles quelles plutôt que d'être rangées sans preuve.
- **Elle mesure des boîtes, pas des pixels.** Un texte un demi-pixel plus grand dans une boîte qui ne bouge pas est
  compté comme une taille changée, pas comme un déplacement. Les photos avant et après montrent le reste.
- **L'impression n'est pas mesurée** : les deux règles de `@media print` restent.
- **Le contrôle complet n'est pas fait à cette date** : les suites, les gardes du corpus et le parcours du navigateur
  (95 morceaux) se rejouent avant la mise en ligne, si le propriétaire donne son accord. À ce commit, la garde de la
  charte (26 contrôles) et celle des polices (20) sont vertes. Une batterie lancée sur la branche a été arrêtée après
  184 suites sur 303, toutes vertes : elle rejouait des suites qui ne lisent ni feuille ni page.

## G. Les versions

- Site : `a58e8c1e5d08f59f` → `a2c7341f245ae9c5`. Les feuilles ne sont pas dans l'empreinte d'un module : les
  20 versions de modules et le moteur embarqué (`moteur.zip`) sont identiques à l'octet.

## H. Le registre

117 écritures en dur → **80**. Par nature :

| ce que c'est | nombre | ce qu'on en fait |
|---|---:|---|
| la règle générale des indices (`max(.72em, 8px)`) | 1 | reste : c'est la règle |
| un indice réglé à la main | 12 | 2 tiennent une mise en page (mesuré) ; 10 pas vus : laissés |
| une taille entre deux marches (9,5 px ×10, 14,5 px ×2) | 12 | 2 tiennent les rangées de puces (mesuré) ; 10 pas vues : laissées |
| une feuille d'impression (9,5 px) | 2 | laissées : non mesurées |
| un titre ou un grand chiffre réglé pour son écran (22, 17, 18, 30 px…) | 19 | voulu : chacun est réglé pour son écran |
| une taille tenue par une forme : le pavé numérique | 13 | voulu |
| une taille tenue par une forme : les initiales d'une pastille | 10 | voulu |
| une taille calculée ou relative | 4 | voulu : ses bornes lisent l'échelle |
| un raccourci `font:` qui garde une valeur | 4 | sa taille ou sa famille reste en dur |
| un texte de dessin, en unités du dessin | 3 | voulu |

## I. Ce qui reste

- **Les 20 règles pas vues** : les atteindre demande de saisir des données dans chaque vue. À reprendre si l'audit
  d'après la migration le juge utile ; les laisser ne coûte rien, elles sont comptées.
- **Les titres et les grands chiffres** (19 règles) : laissés tels quels. Les ranger sur trois marches changerait
  certains titres de 2 à 4 px ; c'est un choix de dessin, à faire avec le propriétaire quand il reverra la mise en page.
- **La graisse 900 d'un `<b>` dans un en-tête gras** et **les graisses 650 que cinq dessins du moteur écrivent** :
  inchangées, notées dans la mesure précédente.

## J. Révision du 29/12/2026, 21 h : ce que le parcours complet au navigateur a trouvé

*Les §§ A à I restent tels qu'ils ont été mesurés le matin. Cette révision dit ce qui a changé depuis, et pourquoi.*

**Le fait.** Avant la mise en ligne, le parcours complet au navigateur est joué sur la branche qui réunit cette partie
visible à l'étape 6 (commit `c428ff1f`, site construit `6e29986c`) : 95 morceaux, 8 644 contrôles. Il rend 8 642
contrôles verts et 2 rouges, tous deux dans le morceau `boites · armatures`, et tous deux rouges encore quand le
morceau est rejoué seul :

- « aucune colonne de tableau hors de son cadre ni de la fenêtre » : sur un écran de 1440 px, note neuve, la dernière
  colonne du tableau (« 40cm ») dépasse de 1 px son cadre de défilement (`.arm-defile`) ; rien à 1280, 1180, 1024,
  820 ni 390 px ;
- « aucun texte à moins de 8 px du bord de l'écran ni collé au bord de sa carte » : sur le même écran, six textes de
  cette colonne sont à 3,5 px du bord droit de leur carte.

Sur le site d'avant (`e85da148`), les deux contrôles sont verts.

**La cause.** Deux des 13 tailles rangées au § D : `.arm-tab thead th small` et `.arm-tab thead th.g .ou`, les unités
écrites sous les en-têtes du tableau des armatures, passées de 9,5 px à `--t-mini-s` (10 px). À 10 px, le tableau
dépasse son cadre de 1 px ; à 9,5 px, il y tient (rejoué, ci-dessous).

**Ce que cette mesure en avait vu.** Le relevé du § E avait vu ce texte bouger — c'est son plus grand déplacement,
3,6 px — et n'avait relevé aucun débord. Le contrôle du parcours en relève un, de 1 px. Pourquoi le relevé ne l'a pas
vu n'a pas été cherché : avant une mise en ligne, c'est le parcours qui fait foi, et c'est lui qui a tranché.

**La correction.** Les deux règles reviennent à 9,5 px. Elles tiennent une mise en page : la feuille le dit à côté
d'elles, et le registre les inscrit avec leur raison (`outils/charte_ecran.py --registre --raison`). Les déclarations
de `modules/armatures.css` sont de nouveau celles du site en ligne.

**La preuve.** Les trois morceaux du parcours qui ouvrent cette page sont rejoués après la correction :
`boites:armatures` 14 contrôles verts (0 débord aux six largeurs), `lignes:armatures` 22, `dessins:armatures` 56.

**Ce que cela change aux comptes de cette mesure.**

| | le matin (§§ D à H) | après la révision |
|---|---:|---:|
| règles rangées | 37 (24 indices, 13 tailles) | **35** (24 indices, 11 tailles) |
| règles gardées parce qu'elles tiennent une mise en page | 4 | **6** |
| règles gardées faute de mesure | 22 | 22 |
| écritures en dur au registre | 80 | **82** |

Le plus grand déplacement du § E (3,6 px) était celui de ce texte : il ne bouge plus. Le suivant n'a pas été relevé à
part ; le tableau du § E dit seulement qu'aucun autre n'atteint 6 px.
