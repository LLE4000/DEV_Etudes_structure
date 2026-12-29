# La charte graphique de l'écran

*Écrite le 28/12/2026 (migration vers le seul site, étape 4, livraison 4-C, premier temps). Elle décrit l'ÉCRAN ; la
charte des notes PDF est la livraison 4-D (`MIGRATION_ETAPE_4.md`, § 6).*

La demande du propriétaire (26/12/2026) : « que la police soit définie pour les titres, les sous-titres et tout ça
partout, qu'on ait une charte graphique […] et si je veux la modifier, j'arrive à la modifier facilement ».

## 1. Où elle s'écrit : un fichier, une règle

**`site/web/css/charte.css`, la règle `:root`.** C'est le seul endroit où s'écrivent une famille, une graisse et une
taille de police. Les 27 autres feuilles du site (`site/web/css/*.css`, `site/web/css/modules/*.css`) écrivent le NOM
d'un jeton — `font-size: var(--t-texte)` —, jamais sa valeur.

Avant le 28/12/2026 : 1 179 tailles (38 valeurs différentes) et 607 graisses écrites dans 28 feuilles, presque toutes
en dur, et la charte en DEUX fichiers (`site/maquettes/charte.css`, que la construction recopiait dans le site). Il
n'en reste qu'un, et 1625 déclarations passent par ses 24 jetons.

## 2. Changer une chose

| ce qu'on veut changer | la ligne de `:root` à modifier |
|---|---|
| la police du texte, partout | `--font` |
| la police des titres et des grands chiffres | `--font-display` |
| la taille du texte courant | `--t-texte` (et `--t-texte-s`, sa variante serrée) |
| la taille du titre de page | `--t-titre-1` |
| la graisse des titres | `--g-titre` |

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
| `--font` | `"Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif` | le texte, partout | 9 |
| `--font-display` | `"Inter Display", "Inter", ui-sans-serif, system-ui, sans-serif` | les titres et les grands chiffres | 10 |
| `--font-mono` | `ui-monospace, SFMono-Regular, Menlo, monospace` | le texte à chasse fixe (un nom de fichier, une commande) | 1 |
| `--font-math` | `"Times New Roman", Georgia, serif` | les symboles des formules | 1 |

### Les graisses

| jeton | valeur | ce qu'il gouverne | emplois |
|---|---|---|---:|
| `--g-normal` | 400 | le texte qui doit rester maigre au milieu d'un texte gras | 6 |
| `--g-moyen` | 500 | les libellés, les valeurs | 82 |
| `--g-demi` | 600 | les boutons, les noms, les en-têtes de colonnes | 161 |
| `--g-fort` | 650 | ce qui doit ressortir dans une ligne : un nom, un taux | 169 |
| `--g-gras` | 700 | les titres de rubriques, les chiffres | 139 |
| `--g-titre` | 750 | les en-têtes de fiches et de tableaux, les titres | 35 |
| `--g-noir` | 800 | les marques et les totaux | 6 |

Le site sert CINQ fichiers de graisse (400, 500, 600, 700, 800 : `site/web/outils/polices.py`). 650, 700 et 750
s'écrivent donc aujourd'hui avec le même fichier : trois jetons pour un seul rendu. Ils restent trois tant que le
second temps n'a pas décidé (les réunir ne se prouve pas par les feuilles : cela se regarde).

### Les tailles

| jeton | valeur | ce qu'il gouverne | emplois |
|---|---|---|---:|
| `--t-micro` | 9 px | les indices des symboles, les repères | 27 |
| `--t-mini-s` | 10 px | les petites étiquettes (une source, une unité d'en-tête) | 37 |
| `--t-mini` | 10,5 px | les surtitres en capitales, les en-têtes de groupes | 97 |
| `--t-note-s` | 11 px | les en-têtes de tableaux, les compteurs | 131 |
| `--t-note` | 11,5 px | les aides, les légendes, les libellés secondaires | 169 |
| `--t-texte-s` | 12 px | les pastilles, les petits boutons, les unités | 179 |
| `--t-texte` | 12,5 px | le texte courant, les boutons, les libellés | 177 |
| `--t-corps` | 13 px | le corps de la page, les champs, les sous-titres (`.h3`) | 106 |
| `--t-grand` | 14 px | le corps de la page au téléphone, le texte mis en avant | 35 |
| `--t-titre-3` | 16 px | les titres de rubrique (`.h2`) | 11 |
| `--t-titre-2` | 20 px | les grands chiffres (la valeur d'une fiche, un total) | 8 |
| `--t-titre-1` | 26 px | le titre de page (`.h1`), les très grands chiffres | 7 |
| `--t-saisie-tactile` | 16 px | un champ de saisie au téléphone — ne pas descendre sous 16 px | 22 |

L'échelle a 12 marches, de la plus petite à la plus grande ; « -s » nomme la variante un demi-pixel plus serrée de la
marche qui suit. Ces marches sont les douze tailles les plus employées du site, telles qu'elles étaient : le premier
temps ne change aucune taille. `--t-saisie-tactile` est à part : sous 16 px, iOS agrandit la page à chaque saisie.

## 4. Ce qui reste écrit en dur : 180 écritures en dur

Le registre `tests/donnees/registres/charte_ecran.json` les compte, feuille par feuille, règle par règle. Il ne peut
que RÉTRÉCIR : une écriture en dur de plus fait rougir `tests/test_charte_ecran.py`, et une entrée que les feuilles ne
portent plus aussi (l'outil le réécrit : `outils/charte_ecran.py --registre`).

| sorte | nombre | exemple |
|---|---:|---|
| une taille hors de l'échelle | 154 | 13,5 px ×29, 15 px ×28, 9,5 px ×25, 8,5 px ×20, 8 px ×13, 14,5 px ×9 |
| une taille relative ou calculée | 10 | `.72em`, `75%`, `min(16px, 4.4cqi)`, `clamp(…)` |
| une graisse hors de la table | 8 | 450, 550, 620 |
| un raccourci `font:` | 7 | `font: 600 22px/1 var(--font)` |
| une famille écrite en dur | 1 | `Inter, system-ui, sans-serif` (une étiquette du plan du générateur SAF) |

Les ranger CHANGE ce que l'œil voit (13,5 px devient 13 ou 14) : c'est le second temps, écran par écran, photos avant
et après, montrées au propriétaire avant toute mise en ligne.

Hors des feuilles, une seule écriture de police est voulue : le bandeau de secours du démarrage, écrit dans chaque
page (`construire.STYLE_SECOURS`). Il doit s'afficher même si AUCUNE feuille ne se charge : il ne peut donc pas lire
un jeton.

## 5. Ce que la garde tient (`tests/test_charte_ecran.py`)

1. le lecteur lit une feuille comme le navigateur, et refuse ce qu'il ne sait pas lire ;
2. chaque jeton est défini une fois, dans `:root`, par une valeur écrite ; aucune feuille, aucune page, aucun script
   ne le redéfinit ; chaque taille est en pixels, chaque graisse est servie, chaque jeton est employé ;
3. hors des jetons, les feuilles n'écrivent en dur que ce que le registre porte, et le registre dit vrai ;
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

## 7. Ce que la charte ne gouverne pas encore

- **la police que les dessins NOMMENT.** À l'écran, la charte gouverne déjà la police des dessins : sa règle
  `svg text, svg tspan { font-family: var(--font) !important; }` l'impose à chaque texte, quelle que soit celle que
  le dessin nomme (`tests/test_polices_site.py`, § 1 ; relevé au navigateur le 29/12/2026 : 4 702 textes de dessins
  sur 56 écrans, tous dans la police de la charte). Changer `--font` change donc aussi les dessins. Restent hors
  d'elle les quinze constantes `POLICE` du moteur (sept écritures) : elles ne comptent que là où un dessin sort de sa
  page (une note PDF qui le reprend). Les réunir ne se voit pas à l'écran et touche des fichiers du moteur : avec la
  livraison 4-B ou l'étape 7. *La première version de ce document disait que la charte ne gouvernait pas la police
  des dessins : elle avait compté les constantes sans lire la règle ; corrigé le 29/12/2026 ;*
- **les tailles écrites dans les dessins** (attributs `font-size` du SVG, une trentaine de fichiers) ;
- **les couleurs** : 583 déclarations en portent une en dur ; celles des dessins sur leur feuille blanche demandent
  des jetons « de la feuille », qui ne changent pas avec le thème ;
- **l'interligne et l'interlettrage** (278 et 135 déclarations) ;
- **les notes PDF** : livraison 4-D.
