# La charte graphique : l'écran et les notes PDF

*Écrite le 28/12/2026 (migration vers le seul site, étape 4, livraison 4-C, premier temps) ; revue le 29/12/2026
(second temps : ce qui ne se voit pas — une graisse par fichier servi, deux marches de plus —, puis ce qui se voit —
35 réglages à la main rangés après mesure au navigateur). Les §§ 1 à 7 décrivent l'ÉCRAN ; le § 8, les notes PDF
(livraison 4-D, 29/12/2026).*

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

## 4. Ce qui reste écrit en dur : 76 écritures en dur

Le registre `tests/donnees/registres/charte_ecran.json` les compte, feuille par feuille, règle par règle. Il ne peut
que RÉTRÉCIR : une écriture en dur de plus fait rougir `tests/test_charte_ecran.py`, et une entrée que les feuilles ne
portent plus aussi (l'outil le réécrit : `outils/charte_ecran.py --registre`).

Elles étaient 180 après le premier temps. Le 29/12/2026, 63 sont parties sans rien changer à l'écran (les huit
graisses, la famille, 52 tailles — 13,5 et 15 px, devenues des marches — et deux raccourcis écrits tout en jetons) ;
puis 35 autres, après mesure au navigateur (ci-dessous). Le 31/12/2026, six sont parties avec les commandes retirées
des bibliothèques. Les 76 qui restent, par nature :

| ce que c'est | nombre | exemple | ce qu'on en fait |
|---|---:|---|---|
| la règle générale des indices | 1 | `sub { font-size: max(.72em, 8px) }` | reste : c'est la règle |
| un indice (`sub`) réglé à la main | 9 | 8,5 px ×4, 8 px ×2, 9,5 px, 7,5 px, 75 % | 1 tient une mise en page ; 8 pas vus par la mesure |
| une taille entre deux marches | 12 | 9,5 px ×10, 14,5 px ×2 | 2 tiennent le tableau des armatures ; 10 pas vues |
| une feuille d'impression | 1 | 9,5 px | laissée : l'impression n'est pas mesurée |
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

- **35 sont rangés** (24 indices, 11 tailles) : vus par la mesure, et rien ne bouge de 6 px, aucun texte ne passe à
  la ligne, rien ne déborde ;
- **6 sont restés parce qu'ils TENAIENT une mise en page** : sans eux, une ligne du tableau de contrôle des boulons
  passe sur deux lignes au téléphone, les puces du volet « Affichage » changeaient de rangée (trois réglages, partis
  avec ce volet le 31/12/2026), et le tableau des armatures dépasse son cadre de 1 px sur un écran de 1440 px. Ce
  dernier cas, la mesure ne l'avait pas relevé : le parcours complet au navigateur l'a trouvé le soir même, et les
  deux tailles en cause sont revenues à 9,5 px ;
- **22 sont restés faute de mesure** : 2 règles d'impression, 20 que les gestes n'ont pas atteintes. Trois sont parties
  le 31/12/2026 avec ce qu'elles habillaient ; les 19 autres sont comptées.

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
- **les notes PDF** : elles ont leur charte, le § 8.

## 8. Les notes PDF : `ndc_pdf/charte.py`

*Écrit le 29/12/2026 (migration, étape 4, livraison 4-D).*

Le papier a sa charte, pendant de celle de l'écran : UN module, `ndc_pdf/charte.py`. Il porte les polices des notes,
par rôle, et les tailles de leurs trois gabarits. Hors de lui et de la table des fichiers de police
(`ndc_pdf/fonts.py` : quel fichier dessine quel nom), aucun fichier des notes n'écrit un nom de police ;
`tests/test_charte_pdf.py` le refuse.

Avant le 29/12/2026 : 142 noms de police écrits en dur dans 24 fichiers (la même constante `BOLD = "Carlito-Bold"`
six fois), et la table des tailles des tableaux d'assemblages en deux exemplaires. Il en reste 8 dans la charte, qui
les définit, et 8 dans un outil de démonstration. Aucune valeur n'a changé : les notes sont les mêmes, au mot et au
pixel (`mesures/2026-12-29_charte_pdf.md`).

### Les polices, par rôle

| Rôle | Police | Ce qu'il écrit |
|---|---|---|
| `TEXTE` | `Carlito` | le corps : les libellés, les valeurs, le texte des formules, les textes des dessins |
| `GRAS` | `Carlito-Bold` | ce qui ressort : un résultat, un verdict, un en-tête de tableau |
| `ITALIQUE` | `Carlito-Italic` | les variables des formules |
| `TITRE` | `Poppins-Medium` | les titres et les grandes valeurs |
| `SYMBOLES` | `Sym` | les symboles des formules, et le caractère qu'une police n'a pas |
| `KIT` | `Heros` | les formules composées sans style ; toutes les notes du site leur passent le leur |
| `KIT_ITALIQUE` | `Heros-Italic` | son italique |

### Les tailles, par gabarit

Deux gabarits : la planche A4 (`ndc_pdf/styles.Style`, la note sur une page) et la note A3
(`acier/note_a3/mise_en_page.py`, la note déroulée des modules en acier et des charges sur plancher) ; et une taille à
part, celle des données du bandeau de deux notes d'assemblages (doubles cornières, plat d'âme).

| Taille | Valeur | Ce qu'elle écrit |
|---|---|---|
| `A4_FORMULE` | 8 pt | planche A4 : une formule |
| `A4_FORMULE_MIN` | 6 pt | planche A4 : une formule trop large rétrécit jusque-là, pas plus |
| `A4_LIGNE` | 7,8 pt | planche A4 : une ligne « libellé, symbole, valeur » |
| `A4_LIBELLE` | 6,3 pt | planche A4 : un libellé de case, une légende |
| `A4_VERDICT` | 7,3 pt | planche A4 : le verdict d'une vérification |
| `A4_TITRE` | 9,8 pt | planche A4 : le titre d'un bloc |
| `A4_TITRE_PAGE` | 14 pt | planche A4 : le titre d'une planche, dans son en-tête |
| `A4_TABLEAU` | 6,6 pt | planche A4 : un tableau |
| `A3_CORPS` | 7,6 pt | note A3 : les lignes de calcul |
| `A3_TITRE` | 10 pt | note A3 : le titre d'un chapitre, et son verdict |
| `A3_REFERENCE` | 6,5 pt | note A3 : la référence, les notes |
| `A3_GROUPE` | 8,2 pt | note A3 : le titre d'un groupe (un élément physique) |
| `A3_TABLEAU` | 7,3 pt | note A3 : les petits tableaux |
| `A3_SECTION` | 7 pt | note A3 : les titres de la colonne grise (ÉLÉVATION…) |
| `A3_HYPOTHESES` | 6,9 pt | note A3 : les hypothèses |
| `ASM_DONNEES` | 7 pt | bandeau des notes d'assemblages : les données de l'en-tête |

Jusqu'au 29/12/2026 la charte portait quatre tailles de plus, `ASM_TABLEAU`, `ASM_ENTETE`, `ASM_REFERENCE` et
`ASM_FORMULE` (6,5, 5,6, 5,6 et 6 pt) : celles des tableaux de l'ancienne note A4 des assemblages, que le site
n'imprime plus. Elles sont parties avec cette mise en page (migration, étape 5).

### L'air d'une planche A4

*31/12/2026, après la relecture d'une note de chaque module, côte à côte.*

- **`AERATIONS`** (`ndc_pdf/styles.py`) : huit réglages, du plus aéré au plus serré — l'espace au-dessus d'un titre
  (19 à 13 pt), celui qui suit une ligne « libellé, valeur » (3 à 0 pt), et si un verdict garde la ligne qu'il juge. Une
  section prend le plus aéré qui n'AJOUTE aucune page à la mise en page d'avant, qui est le dernier des huit : une note ne
  s'allonge donc jamais. Les notes des poutres, des dalles, du bois et du SAF s'en servent.
- **Pas une page pour trois lignes** (01/01/2027, `Style.serrage`) : quand la dernière page d'une planche à figures ne
  porte que quelques lignes (90 pt au plus), l'espace au-dessus de ses titres descend, de 19 à 11 pt, juste assez pour
  qu'elles remontent ; sinon, rien ne bouge. La note du prix d'une grue fait de même au-dessus des lignes de
  son détail (`prix_grues_rapport._tenir`, 0,3 à 0,9 pt), pour que « Ce qui est calculé » ne soit pas seul sur sa page ;
  le filet d'une ligne reste sous ses lettres, il ne les traverse pas.
- **Un verdict ne part plus seul en haut d'une colonne** : la ligne qu'il juge l'accompagne. Une explication en gris
  reste avec la valeur qu'elle explique.
- **Un dessin s'imprime une fois** (01/01/2027, `Style.suite_pleine`) : la page de suite d'une planche composée par
  `ndc_pdf/figures.py` ne répète plus le panneau de gauche ; elle prend toute la largeur, en trois colonnes de 249 pt
  au lieu de deux de 225 pt.
- **`ECART_COL`** (7 pt, `ndc_pdf/kit.py`) : dans un tableau, un texte calé à gauche qui suit un nombre calé à droite
  s'en écarte — moins, s'il fallait pour cela couper une ligne de plus (`ecart_col`). Les tableaux du kit A4, des notes A3
  et de la note du plancher le lisent.

### Changer une chose

- **La police du texte de toutes les notes** : `TEXTE`, avec `GRAS` et `ITALIQUE` qui vont ensemble. Le nom doit être
  une clé de `fonts.FONTS`, et son fichier doit voyager avec le site : `NOTE_POLICES` (`site/web/constantes_site.py`)
  liste les six fichiers embarqués, et la construction refuse une note qui lit une police hors du paquet.
- **La police des titres** : `TITRE`.
- **Une taille** : sa ligne, dans le gabarit concerné (`A4_…`, `A3_…`, `ASM_…`).
- **Les notes des poutres et des dalles** s'écrivent comme les autres, dans les polices de la charte : leur planche
  est celle du kit (`ndc_pdf/styles.Encre`). Jusqu'au 29/12/2026 la charte portait deux rôles de plus, `BASE` et
  `BASE_GRAS` (Helvetica), pour leur ancienne mise en page ; elle est retirée, et ces deux rôles avec elle
  (`mesures/2026-12-29_notes_retirees_et_copies.md`).

Une police n'a pas les largeurs d'une autre : changer une famille ou une taille déplace les retours à la ligne et les
sauts de page. C'est un changement qui SE VOIT. Le témoin d'identité (`tests/test_identite_*.py` : le texte et les
pixels de 4 941 notes) rougit, et c'est son rôle ; les gardes du corpus disent si un texte déborde ou en chevauche un
autre. On regarde les notes avant de refaire leurs témoins.

### Ce qui reste : 183 tailles écrites à l'appel

Un nombre passé juste après une police dans un appel de dessin — `d.t(x, y, texte, CHARTE.GRAS, 8.6)`. Il y en a 183
dans 15 fichiers, pour 31 valeurs (8 pt : 33 fois ; 7,6 pt : 15 ; 8,6 pt : 12 ; 6,8 pt : 10). Elles ont diminué à chaque
réunion de deux mises en page :

- 323 dans 24 fichiers jusqu'au 29/12/2026, où deux anciennes mises en page sont parties avec leurs tailles (celle des
  notes des poutres et des dalles, et la page A4 des notes d'assemblages :
  `mesures/2026-12-29_notes_retirees_et_copies.md`) ;
- 275 dans 19 jusqu'au 30/12/2026, où le bandeau d'état et le cartouche des notes A4 sont devenus UN dessin
  (`ndc_pdf/gabarit.py`) ;
- 240 dans 20 jusqu'au 01/01/2027, où les notes du garde-corps et du plancher sont passées dans la mise en page A3 de
  l'acier (`acier/note_a3/`).

Celles qui restent appartiennent à la mise en page d'UNE note : les nommer une à une ferait des dizaines de noms à un
seul lecteur.
Elles sont donc COMPTÉES, fichier par fichier, dans `tests/donnees/registres/charte_pdf.json` : ce registre ne peut
que rétrécir, et `python3 tests/test_charte_pdf.py --liste` les donne ligne par ligne.

### Ce que la garde tient (`tests/test_charte_pdf.py`)

- chaque rôle nomme une police que les notes savent écrire (un fichier de la table, ou une police de base du PDF) ;
  chaque taille est un nombre de points ; le module ne lit rien, pour que toute note puisse le lire ;
- aucun nom de police hors de la charte et de la table (le seul fichier exempté, un outil de démonstration du kit, est
  parti le 30/12/2026) ;
- la planche A4, les notes A3 et le bandeau des deux notes d'assemblages lisent la charte, et chaque taille de la
  charte est lue ;
- les tailles écrites à l'appel sont celles du registre : une de plus rougit ;
- ce document donne chaque rôle et chaque taille, avec sa valeur ;
- la preuve sait voir : un nom remis en dur, une taille de plus.

### Ce que cette charte ne gouverne pas encore

- **les 183 tailles écrites à l'appel** (ci-dessus) : avec les copies des notes qui restent à réunir ;
- **les interlignes et les couleurs** des notes (l'air d'une planche mis à part, ci-dessus) : la mise en page est
  `ndc_pdf/styles.Style`, la palette, une seule,
  est la classe `Encre` au pied du même fichier ;
- **les tailles des textes des DESSINS** repris dans une note : elles viennent du dessin (attribut `font-size` du
  SVG), le même qu'à l'écran. Leur police, elle, est celle de la charte (`TEXTE`, `GRAS`).
