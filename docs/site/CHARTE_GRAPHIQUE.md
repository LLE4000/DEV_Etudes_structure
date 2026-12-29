# La charte graphique de l'écran

*Écrite le 28/12/2026 (migration vers le seul site, étape 4, livraison 4-C, premier temps) ; revue le 29/12/2026
(second temps : ce qui ne se voit pas — une graisse par fichier servi, deux marches de plus —, puis ce qui se voit —
37 réglages à la main rangés après mesure au navigateur). Elle décrit l'ÉCRAN ; la charte des notes PDF est la
livraison 4-D (`MIGRATION_ETAPE_4.md`, § 6).*

La demande du propriétaire (26/12/2026) : « que la police soit définie pour les titres, les sous-titres et tout ça
partout, qu'on ait une charte graphique […] et si je veux la modifier, j'arrive à la modifier facilement ».

## 1. Où elle s'écrit : un fichier, une règle

**`site/web/css/charte.css`, la règle `:root`.** C'est le seul endroit où s'écrivent une famille, une graisse et une
taille de police. Les 27 autres feuilles du site (`site/web/css/*.css`, `site/web/css/modules/*.css`) écrivent le NOM
d'un jeton — `font-size: var(--t-texte)` —, jamais sa valeur.

Avant le 28/12/2026 : 1 179 tailles (38 valeurs différentes) et 607 graisses écrites dans 28 feuilles, presque toutes
en dur, et la charte en DEUX fichiers (`site/maquettes/charte.css`, que la construction recopiait dans le site). Il
n'en reste qu'un, et ses 24 jetons sont employés 1 713 fois (29/12/2026).

## 2. Changer une chose

| ce qu'on veut changer | la ligne de `:root` à modifier |
|---|---|
| la police du texte, partout | `--font` |
| la police des titres et des grands chiffres | `--font-display` |
| la taille du texte courant | `--t-texte` (et `--t-texte-s`, sa variante serrée) |
| la taille du titre de page | `--t-titre-1` |
| le gras : les titres, les noms et les chiffres qui ressortent | `--g-gras` |
| la taille d'un nom en tête de fiche ou de carte | `--t-tres-grand` |

Après un changement : reconstruire le site (`/usr/bin/python3.12 site/web/construire.py`), rejouer
`tests/test_charte_ecran.py`, puis REGARDER — aux trois formats et dans les deux thèmes. Une taille qui grandit peut
couper un libellé ou pousser une colonne : les contrôles de boîtes du navigateur le disent, l'œil aussi.

Une page restée OUVERTE depuis avant une mise en ligne garde la charte d'avant jusqu'à son rechargement (le site la
recharge de lui-même à la première navigation : une autre version). Un jeton NEUF n'y existe donc pas encore : la
feuille qui l'emploie et que cette page chargerait après coup (le pavé numérique) y retombe sur la taille héritée.

**Prendre une AUTRE police qu'Inter** demande un pas de plus, parce que le site SERT sa police lui-même (aucune police
d'un tiers, aucun appel au réseau) : les fichiers de la nouvelle police se fabriquent avec
`site/web/outils/polices.py` (sa table `FICHES` : la famille, le fichier source, les graisses couvertes). L'outil réduit
chaque fichier aux signes que le site écrit et réécrit, dans la charte, le bloc des règles `@font-face`. La licence de
la police doit permettre de la servir ; son texte est publié avec elle (`site/web/polices/`).

## 3. Les jetons

Un jeton ne se définit qu'UNE fois, dans `:root`, par une valeur écrite. Aucun thème, aucune largeur d'écran, aucun
script ne le redéfinit : c'est ce qui permet de prouver qu'un passage au jeton ne change rien (§ 6).

### Les familles

| jeton | valeur | ce qu'il gouverne | emplois |
|---|---|---|---:|
| `--font` | `"Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif` | le texte, partout | 10 |
| `--font-display` | `"Inter Display", "Inter", ui-sans-serif, system-ui, sans-serif` | les titres et les grands chiffres | 10 |
| `--font-mono` | `ui-monospace, SFMono-Regular, Menlo, monospace` | le texte à chasse fixe (un nom de fichier, une commande) | 2 |
| `--font-math` | `"Times New Roman", Georgia, serif` | les symboles des formules | 1 |

### Les graisses

| jeton | valeur | ce qu'il gouverne | emplois |
|---|---|---|---:|
| `--g-normal` | 400 | le texte qui doit rester maigre au milieu d'un texte gras | 6 |
| `--g-moyen` | 500 | les libellés, les valeurs | 90 |
| `--g-demi` | 600 | les boutons, les noms, les en-têtes de colonnes | 164 |
| `--g-gras` | 700 | ce qui doit ressortir : un nom, un taux, un titre, un en-tête de fiche ou de tableau, un chiffre | 344 |
| `--g-noir` | 800 | les marques et les totaux | 7 |

**Une graisse par fichier servi.** Le site sert CINQ fichiers de graisse (`site/web/outils/polices.py`), chacun pour
une PLAGE : 400, 450–550, 600–649, 650–799, 800–900. Une graisse intermédiaire se dessine avec le fichier de sa
plage. Jusqu'au 29/12/2026 la charte portait trois jetons — 650, 700 et 750 — pour un seul rendu, et huit règles
écrivaient 450, 550 ou 620 en dur. Ils sont réunis : cinq jetons, un par fichier, et la garde en refuse deux dans une
même plage. La preuve au pixel, graisse par graisse : `mesures/2026-12-29_charte_ecran_echelle.md`.

Une graisse 900 existe à l'écran sans être écrite : celle d'un `<b>` placé dans un texte déjà gras (le navigateur
monte d'un cran). Le fichier de 800 la dessine.

### Les tailles

| jeton | valeur | ce qu'il gouverne | emplois |
|---|---|---|---:|
| `--t-micro` | 9 px | les indices des symboles, les repères | 28 |
| `--t-mini-s` | 10 px | les petites étiquettes (une source, une unité d'en-tête) | 45 |
| `--t-mini` | 10,5 px | les surtitres en capitales, les en-têtes de groupes | 98 |
| `--t-note-s` | 11 px | les en-têtes de tableaux, les compteurs | 131 |
| `--t-note` | 11,5 px | les aides, les légendes, les libellés secondaires | 169 |
| `--t-texte-s` | 12 px | les pastilles, les petits boutons, les unités | 182 |
| `--t-texte` | 12,5 px | le texte courant, les boutons, les libellés | 177 |
| `--t-corps` | 13 px | le corps de la page, les champs, les sous-titres (`.h3`) | 107 |
| `--t-grand-s` | 13,5 px | une valeur ou un nom mis en avant dans sa ligne | 29 |
| `--t-grand` | 14 px | le corps de la page au téléphone, le texte mis en avant | 36 |
| `--t-tres-grand` | 15 px | le nom en tête d'une fiche ou d'une carte ; au téléphone, les entrées d'un menu, les onglets | 29 |
| `--t-titre-3` | 16 px | les titres de rubrique (`.h2`) | 11 |
| `--t-titre-2` | 20 px | les grands chiffres (la valeur d'une fiche, un total) | 8 |
| `--t-titre-1` | 26 px | le titre de page (`.h1`), les très grands chiffres | 7 |
| `--t-saisie-tactile` | 16 px | un champ de saisie au téléphone — ne pas descendre sous 16 px | 22 |

L'échelle a 14 marches, de la plus petite à la plus grande ; « -s » nomme la variante un demi-pixel plus serrée de la
marche qui suit. Ce sont les douze tailles les plus employées du site, telles qu'elles étaient, et les deux tailles de
titre de la charte (20 et 26 px) : aucune taille n'a changé. `--t-saisie-tactile` est à part : sous 16 px, iOS
agrandit la page à chaque saisie.

*Le premier temps nommait douze marches et disait, à tort, que c'étaient les douze tailles les plus employées :
13,5 px (29 règles) et 15 px (28), plus employées que 9, 20 et 26 px, restaient en dur. Nommées le 29/12/2026.*

## 4. Ce qui reste écrit en dur : 80 écritures en dur

Le registre `tests/donnees/registres/charte_ecran.json` les compte, feuille par feuille, règle par règle. Il ne peut
que RÉTRÉCIR : une écriture en dur de plus fait rougir `tests/test_charte_ecran.py`, et une entrée que les feuilles ne
portent plus aussi (l'outil le réécrit : `outils/charte_ecran.py --registre`).

Elles étaient 180 après le premier temps. Le 29/12/2026, 63 sont parties sans rien changer à l'écran (les huit
graisses, la famille, 52 tailles — 13,5 et 15 px, devenues des marches — et deux raccourcis écrits tout en jetons) ;
puis 37 autres, après mesure au navigateur (ci-dessous). Les 80 qui restent, par nature :

| ce que c'est | nombre | exemple | ce qu'on en fait |
|---|---:|---|---|
| la règle générale des indices | 1 | `sub { font-size: max(.72em, 8px) }` | reste : c'est la règle |
| un indice (`sub`) réglé à la main | 12 | 8,5 px ×7, 8 px ×2, 9,5 px, 7,5 px, 75 % | 2 tiennent une mise en page ; 10 pas vus par la mesure |
| une taille entre deux marches | 12 | 9,5 px ×10, 14,5 px ×2 | 2 tiennent des rangées de puces ; 10 pas vues par la mesure |
| une feuille d'impression | 2 | 9,5 px ×2 | laissées : l'impression n'est pas mesurée |
| un titre ou un grand chiffre réglé pour son écran | 19 | 22 px ×5, 17 px ×4, 18 px ×4, 30 px ×2 | voulu : chacun est réglé pour son écran |
| une taille tenue par une FORME | 23 | le pavé numérique (13), les initiales d'une pastille (10) | voulu : elle suit la touche ou le rond |
| une taille calculée ou relative | 4 | `clamp(var(--t-mini-s), …, var(--t-texte-s))`, `.85em` | voulu : ses bornes lisent l'échelle |
| un raccourci `font:` qui écrit une valeur | 4 | `font: var(--g-gras) 18px/1 var(--font)` | sa taille ou sa famille reste en dur |
| un texte de dessin | 3 | 15 px ×2, 15,5 px ×1 | voulu : en unités du dessin, pas de l'écran |

**Les indices.** Un indice (`sub`) vaut 72 % de son texte, jamais moins de 8 px : c'est LA règle, écrite une fois dans
`charte.css`. Un indice ne se règle ailleurs que s'il tient une mise en page, et la feuille dit alors laquelle, à côté
de la règle.

**Ce qui se voit a été mesuré avant d'être rangé** (`mesures/2026-12-29_charte_ecran_visible.md`). Ranger un réglage
à la main change un texte d'un demi-pixel ; la question est de savoir si ce demi-pixel déplace quelque chose. Le
navigateur a donc ouvert 459 vues (chaque rubrique, chaque sous-vue, chaque onglet, à trois formats) sur le site
d'avant et sur le site d'après, et comparé chaque boîte. Sur 63 réglages candidats :

- **37 sont rangés** (24 indices, 13 tailles) : vus par la mesure, et rien ne bouge de 6 px, aucun texte ne passe à
  la ligne, rien ne déborde ; le plus grand déplacement est de 3,6 px ;
- **4 restent parce qu'ils TIENNENT une mise en page** : sans eux, une ligne du tableau de contrôle des boulons passe
  sur deux lignes au téléphone, et les puces du volet « Affichage » changent de rangée ;
- **22 restent faute de mesure** : 2 règles d'impression, 20 que les gestes n'ont pas atteintes. Elles sont comptées.

Les 19 titres et grands chiffres restent tels quels : chacun est réglé pour son écran, et les ranger sur trois marches
changerait certains titres de 2 à 4 px. C'est un choix de dessin, à faire avec le propriétaire.

Hors des feuilles, une seule écriture de police est voulue : le bandeau de secours du démarrage, écrit dans chaque
page (`construire.STYLE_SECOURS`). Il doit s'afficher même si AUCUNE feuille ne se charge : il ne peut donc pas lire
un jeton.

## 5. Ce que la garde tient (`tests/test_charte_ecran.py`)

1. le lecteur lit une feuille comme le navigateur, et refuse ce qu'il ne sait pas lire ;
2. chaque jeton est défini une fois, dans `:root`, par une valeur écrite ; aucune feuille, aucune page, aucun script
   ne le redéfinit ; chaque taille est en pixels, chaque graisse est servie — une par fichier —, chaque jeton est
   employé ;
3. hors des jetons, les feuilles n'écrivent en dur que ce que le registre porte, et le registre dit vrai (un raccourci
   `font:` écrit tout en jetons n'est pas une écriture en dur) ;
4. chaque page charge la charte avant toute autre feuille ; la charte existe en un fichier ;
5. ce document porte chaque jeton, avec sa valeur ;
6. la preuve sait voir une valeur changée, une règle retirée, un jeton redéfini.

Une suite qui lit une taille ou une graisse dans le TEXTE d'une feuille la lit appliquée
(`tests/feuilles_ecran.appliquee`) : un jeton y est remplacé par sa valeur (`docs/TESTS.md`, le piège).

## 6. Prouver qu'un changement des feuilles ne se voit pas

    /usr/bin/python3.12 outils/charte_ecran.py --prouver <commit d'avant>

L'outil lit les feuilles du commit et celles d'aujourd'hui, remplace chaque `var(--jeton)` de la typographie par la
valeur du jeton, et compare les DÉCLARATIONS une à une, dans l'ordre : le contexte (`@media`…), le sélecteur, la
propriété, la valeur. Une liste vide dit : rien de ce que le navigateur applique n'a changé — dans tous les états de
l'écran, y compris ceux qu'aucun parcours n'affiche. Les photos du navigateur ne peuvent pas le dire (deux passages
sur le même code ne rendent pas les mêmes pixels : `mesures/2026-12-28_code_mort_streamlit.md`, § D, 6).

Le passage du 28/12/2026 : 16600 déclarations dans 28 feuilles, identiques à celles d'avant une fois les jetons
remplacés (`mesures/2026-12-28_charte_ecran.md`).

Celui du 29/12/2026 (les graisses réunies, deux marches de plus) demande une équivalence de plus, prouvée à part : une
graisse vaut le FICHIER qui la dessine. Le navigateur dit lui-même lequel il emploie pour chaque graisse, et les photos
d'un même texte sont égales à l'octet. 16 598 déclarations identiques, dont 213 changent d'écriture sans changer de
rendu ; au navigateur, 112 écrans, 329 807 polices appliquées identiques, et aucune des 324 852 boîtes ne bouge
(`mesures/2026-12-29_charte_ecran_echelle.md`).

## 7. Ce que la charte ne gouverne pas encore

- **la police que les dessins NOMMENT.** À l'écran, la charte gouverne déjà la police des dessins : sa règle
  `svg text, svg tspan { font-family: var(--font) !important; }` l'impose à chaque texte, quelle que soit celle que
  le dessin nomme (`tests/test_polices_site.py`, § 1 ; relevé au navigateur le 29/12/2026 : 4 702 textes de dessins
  sur 56 écrans, tous dans la police de la charte). Changer `--font` change donc aussi les dessins. Restent hors
  d'elle les quinze constantes `POLICE` du moteur (sept écritures) : elles ne comptent que là où un dessin sort de sa
  page (une note PDF qui le reprend). Les réunir ne se voit pas à l'écran et touche des fichiers du moteur : avec la
  livraison 4-B ou l'étape 7. *La première version de ce document disait que la charte ne gouvernait pas la police
  des dessins : elle avait compté les constantes sans lire la règle ; corrigé le 29/12/2026 ;*
- **les tailles et les graisses écrites dans les dessins** (attributs `font-size` et `font-weight` du SVG, une
  trentaine de fichiers du moteur). Cinq d'entre eux écrivent encore la graisse 650, que le fichier de 700 dessine :
  les réunir touche le moteur, donc les versions des modules — avec la livraison 4-B ou l'étape 7 ;
- **les couleurs** : 583 déclarations en portent une en dur ; celles des dessins sur leur feuille blanche demandent
  des jetons « de la feuille », qui ne changent pas avec le thème ;
- **l'interligne et l'interlettrage** (278 et 135 déclarations) ;
- **les notes PDF** : livraison 4-D.
