# Mesure du 29/12/2026 — la charte de l'écran, second temps : ce qui ne se voit pas

*Migration vers le seul site, étape 4, livraison 4-C (`../MIGRATION_ETAPE_4.md`, § 5 ; `../CHARTE_GRAPHIQUE.md`). Cette
mesure suit celle du premier temps (`2026-12-28_charte_ecran.md`).*

## Conditions

- Dépôt `DEV_Etudes_structure`, branche `rs/mig4c2-charte-echelle`, commit `029c09b7` ; l'état d'avant est le commit
  `27139168` (en ligne depuis le 29/12/2026, 00 h 37 UTC).
- Machine de travail, 4 cœurs ; Chromium de Playwright, sans écran. Quatre formats : PC (1440 × 900), tablette couchée
  (1024 × 768), tablette debout (820 × 1180), téléphone (iPhone 13).
- Les relevés et les contrôles sont du 29/12/2026, entre 00 h 45 et 03 h 30 UTC.
- Les outils de travail nommés ici (`ecarts.js`, `faces.js`, `styles2.js`, `prouver2.py`) ne sont pas au dépôt : ce
  sont des relevés à usage unique. Ce qui dure est dans `outils/charte_ecran.py` et `tests/test_charte_ecran.py`.

## A. Le relevé : ce que chaque écriture en dur DESSINE

Le premier temps a laissé 180 écritures en dur au registre, et le plan voulait les ranger toutes en changeant ce que
l'œil voit. Avant de décider, le navigateur a été interrogé (`ecarts.js`) : sur chaque page du site, à chaque format —
28 pages, 112 écrans, la page prête et son calcul fait —, chaque élément qui porte du texte donne la taille, la
graisse et la famille que le navigateur lui APPLIQUE, celles de son parent, et s'il se voit.

**153 914 textes relevés** : 122 642 textes de page, 22 044 indices (`sub`, `sup`) et
9 228 textes de dessins.

**Les tailles appliquées hors de l'échelle** (textes de page) : 1 513 textes, dont 612 se voient
à l'ouverture de la page.

| taille | textes | dont vus | où |
|---:|---:|---:|---|
| 7,56 px | 16 | 0 | calculée (72 % d'un texte de 10,5 px) |
| 9,5 px | 380 | 60 | le « small » sous un en-tête de colonne, de petites étiquettes |
| 10,4167 px | 6 | 0 | calculée |
| 10,8333 px | 3 | 3 | calculée |
| 11,0154 px | 192 | 192 | un tableau dont la taille se calcule sur sa largeur (tablette) |
| 11,6667 px | 1 | 0 | calculée |
| 13,5 px | 239 | 219 | une valeur ou un nom en gras dans sa ligne, une formule |
| 14,5 px | 78 | 74 | au téléphone : les onglets, quelques boutons |
| 15 px | 558 | 34 | le nom en tête d'une fiche ; au téléphone, les menus (cachés tant qu'ils sont fermés) |
| 16,5 px | 1 | 1 | un titre au téléphone |
| 17 px | 6 | 6 | le titre de l'en-tête au téléphone |
| 18 px | 12 | 5 | des titres |
| 22 px | 5 | 3 | des titres |
| 24 px | 3 | 3 | un titre, un grand chiffre au téléphone |
| 25 px | 4 | 3 | une grande pastille |
| 30 px | 9 | 9 | un grand chiffre |

Deux tailles portent l'essentiel de ce qui se voit : 13,5 px et, au téléphone, 14,5 px. 15 px est surtout la taille
des menus du téléphone, cachés tant qu'on ne les ouvre pas.

**Les graisses appliquées** (textes de page), et le fichier qui dessine chacune :

| graisse | textes | dont vus | fichier |
|---:|---:|---:|---:|
| 400 | 76 307 | 19 989 | 400 |
| 450 | 92 | 0 | **500** |
| 500 | 7 220 | 1 040 | 500 |
| 550 | 397 | 0 | **500** |
| 600 | 8 706 | 2 214 | 600 |
| 650 | 19 204 | 2 969 | **700** |
| 700 | 10 420 | 1 759 | 700 |
| 750 | 236 | 175 | **700** |
| 800 | 4 | 3 | 800 |
| 900 | 56 | 42 | **800** |

Dix graisses à l'écran pour cinq fichiers. La graisse 900 n'est écrite nulle part : c'est celle d'un `<b>` sans
graisse propre placé dans un en-tête déjà gras (le navigateur monte d'un cran) ; le fichier de 800 la dessine.

**Les indices.** Sur 22 044 indices, 21 276 suivent la règle générale de la charte (`sub` : 72 % de son
texte) et 712 ont une taille réglée à la main, entre 65 % et 86 % de leur texte
(56 exposants gardent la taille du navigateur).

**Trois conditions vérifiées avant de toucher aux graisses**, à l'écran (ce relevé, qui lit aussi ce qui est caché :
les menus fermés) et dans les feuilles :

- hors de la police du site, les feuilles ne posent que deux familles — la chasse fixe (4 règles) et celle des
  formules (1). Aucun de leurs textes ne porte une graisse changée : à l'écran, 284 textes de formules et 8 à chasse
  fixe, tous en 400 ; dans les feuilles, ces règles écrivent 400 ou 600, que rien ne change ;
- aucun `<b>` sans graisse propre ne vit dans un texte en 550 (0 trouvé) : il serait passé de 900 à 700 quand son
  parent passe à 500 ;
- aucune feuille, aucun script, aucun fichier du moteur n'écrit « bolder » ou « lighter ».

## B. Ce qui est fait

| quoi | combien | devient |
|---|---:|---|
| `--g-fort` (650) | 169 | `--g-gras` (700) |
| `--g-titre` (750) | 35 | `--g-gras` (700) |
| 450, en dur | 4 | `--g-moyen` (500) |
| 550, en dur | 3 | `--g-moyen` (500) |
| 620, en dur | 1 | `--g-demi` (600) |
| 13,5 px, en dur | 29 | `--t-grand-s`, une marche de plus |
| 15 px, en dur | 23 | `--t-tres-grand`, une marche de plus |
| un raccourci `font:` | 6 | sa graisse et sa taille par des jetons (deux le sont entièrement) |
| une borne de taille calculée | 2 | `clamp(var(--t-mini-s), …, var(--t-texte-s))` |
| la famille d'un texte de dessin | 1 | `--font` (la règle « svg text » de la charte la gouvernait déjà) |

273 remplacements, dans 27 des 28 feuilles. Cinq règles en 15 px gardent leur écriture : deux du pavé numérique et une
pastille (leur taille suit une forme), deux textes de dessins (leur taille s'écrit en unités du dessin).

La charte porte 24 jetons de typographie — 4 familles, 5 graisses, 15 tailles —, employés 1 700 fois. Le registre
passe de 180 à 117 écritures en dur.

## C. Deux graisses d'une même plage : le même fichier, les mêmes pixels

Le site sert des fichiers de police STATIQUES (pas de police variable), un par plage de graisses
(`site/web/outils/polices.py`, table `FICHES`). Le navigateur choisit le fichier par la plage : deux graisses d'une
même plage doivent donner le même dessin.

**Le navigateur le dit lui-même** (`faces2.js`). Pour un texte écrit à une graisse donnée, il rend la police qu'il a
réellement employée pour le dessiner (`CSS.getPlatformFontsForNode`) :

| police | graisse demandée | fichier employé |
|---|---|---|
| Inter, droit | 400 | Inter-Regular |
| | 450, 500, 550 | Inter-Medium |
| | 600, 620 | Inter-SemiBold |
| | 650, 700, 750 | Inter-Bold |
| | 800, 900 | Inter-ExtraBold |
| Inter, italique | 400 | Inter-Italic |
| | 450, 500, 550 | Inter-MediumItalic |
| | 600, 620 | Inter-SemiBoldItalic |
| | 650, 700, 750, 800 | Inter-BoldItalic |
| Inter Display (les titres) | 600 | InterDisplay-SemiBold |
| | 650, 700, 750 | InterDisplay-Bold |
| | 800 | InterDisplay-ExtraBold |

26 cas, tous dessinés par un fichier du site — aucun par une police du système —, et dans chaque groupe le texte a la
même largeur au centième de pixel.

**Les photos le confirment** (`faces.js`) : un même texte (des lettres accentuées, des chiffres, des symboles) écrit à
chaque graisse, photographié à deux pixels par point, les photos comparées à l'octet.

| police | égalités vérifiées | à cinq tailles (9 ; 12,5 ; 13,5 ; 16 ; 26 px) |
|---|---|---|
| Inter, droit | 450 = 500 = 550 ; 600 = 620 ; 650 = 700 = 750 | 15 sur 15 |
| Inter, italique | 450 = 500 = 550 ; 600 = 620 ; 650 = 700 = 750 | 15 sur 15 |
| Inter Display (les titres) | 650 = 700 = 750 | 5 sur 5 |

**Le témoin** : deux graisses de plages différentes DOIVENT différer — 500 et 600, 600 et 700, 400 et 450, 700 et 800.
40 comparaisons, 40 différences : le contrôle sait voir.

**La limite.** L'égalité vaut pour les polices que le site sert. Sur une police du système — le repli, si un fichier
ne se chargeait pas — une graisse intermédiaire peut se dessiner autrement : 750 et 700, ou 550 et 500, y prennent
parfois deux fichiers différents. Dans ce cas la page entière change déjà de police. Et les deux familles que le site
ne sert pas (la chasse fixe, les formules) ne portent aucune graisse changée (§ A).

## D. La preuve par les feuilles

Comme au premier temps (`outils/charte_ecran.py --prouver`) : les déclarations d'aujourd'hui, une fois chaque jeton
remplacé par sa valeur, sont celles d'avant, une à une et dans l'ordre. Avec deux équivalences de plus, chacune
prouvée à part (`prouver2.py`) : une graisse vaut le FICHIER qui la dessine (§ C) ; un nom de famille entre guillemets
vaut le même nom sans guillemets.

- **16 598 déclarations** dans 28 feuilles : identiques ;
- 213 d'entre elles changent d'écriture sans changer de rendu (212 graisses, un nom de famille) ;
- deux jetons partent (`--g-fort`, `--g-titre`), deux naissent (`--t-grand-s`, `--t-tres-grand`), aucun ne change de
  valeur ;
- **une exception, déclarée** : `.sf-plan .sf-etiq` (l'étiquette du plan du générateur SAF) écrivait « Inter,
  system-ui, sans-serif ». C'est un texte de dessin : la règle `svg text { font-family: var(--font) !important }` de
  la charte lui imposait déjà la police du site ;
- la preuve STRICTE de l'outil, elle, voit les graisses changées : 26 feuilles sur 28 diffèrent (les deux autres
  n'écrivaient aucune graisse réunie). C'est ce qu'elle doit dire, et c'est pourquoi l'équivalence est prouvée à part
  plutôt qu'ajoutée à l'outil.

## E. Au navigateur : la police appliquée, et la place de chaque élément

`styles2.js` ouvre chaque page sur le site d'avant et sur celui d'après, aux quatre formats, et relève pour CHAQUE
élément de l'arbre (et ses pseudo-éléments) la famille, la taille, la graisse ramenée à son fichier, le style,
l'interligne et l'interlettrage que le navigateur applique — et, en plus du premier temps, sa BOÎTE : sa place et sa
taille, au centième de pixel.

| | |
|---|---:|
| écrans identiques | **112 sur 112** |
| relevés de police | 329 807, tous identiques |
| graisses écrites changées, même fichier | 650 → 700 : 25 484 ; 550 → 500 : 1 786 ; 750 → 700 : 248 ; 450 → 500 : 92 |
| boîtes comparées | 324 852 |
| **boîtes différentes** | **0** |

**Le témoin** : le même relevé sur une page, un jeton changé du côté « après » (`--t-texte` à 13 px) — les quatre
écrans diffèrent, 479 boîtes sur 9 048 bougent. Le contrôle sait voir.

**Ce que le relevé des boîtes apprend.** Entre deux chargements, la mise en page du site est exactement la même : pas
une boîte ne diffère sur 324 852. Les PHOTOS, elles, ne se reproduisent pas (l'heure affichée, un fondu saisi en vol :
`2026-12-28_charte_ecran.md`, § E). Pour dire ce qu'un changement de feuille déplace, les boîtes sont donc le bon
instrument — sans bruit — et le mode « photos figées » que le plan prévoyait pour le harnais n'a pas été nécessaire.
Elles ne lisent que l'état d'ouverture de chaque page ; la preuve par les feuilles (§ D) couvre les autres.

## F. Les suites

- **La batterie**, sur le commit, dans une copie à part : **293 suites vertes sur 293, 21 536 contrôles** (53 rejouées
  en 660 s sur 4 processus, 240 inchangées).
- **Les dix gardes des notes** : vertes, **642 contrôles** (la garde des coupures : 48, en 1 142 s ; les neuf autres :
  594, en 740 s).
- `tests/test_charte_ecran.py` : 26 contrôles (25 avant) ; `tests/test_polices_site.py` : 20.
- `tests/test_reperes_ecrans.py`, dont les gardes périment le témoin (elles réécrivent `.cache_notes/lectures/`), a
  été rejouée seule avant la comptabilité : 13 contrôles, verte.

**La comptabilité des contrôles** face à l'état d'après le premier temps : **21 604 noms avant, 21 605 après** — 2
perdus, 3 nés, aucun déplacé, 303 suites comparées, aucune sans comparaison.

- `test_charte_ecran` : le contrôle « ce qui est en dur » change de nom — un raccourci `font:` écrit tout en jetons
  n'est plus une écriture en dur (1 perdu, 1 né) ; et un contrôle naît, « une graisse par fichier servi ». **La suite
  suit.**
- `test_polices_site` : « chaque graisse employée (…) » nomme six graisses au lieu de dix (1 perdu, 1 né). Les
  feuilles n'écrivent plus 450, 550, 620 ni 750 ; 650 y reste, écrite par des dessins du moteur. **La suite suit.**

**Le parcours complet au navigateur**, sur le site construit du commit : **95 morceaux verts sur 95, 8 644
contrôles**, en 4 501 s (quatre à la fois). Les NOMS des contrôles sont ceux du passage du premier temps, un à un : 0
perdu, 0 né, chiffres normalisés (seules des durées et la date du jour diffèrent).

## G. Les versions

Aucune version de module ne change (`site/web/js/versions.js` est celui d'avant, `moteur/moteur.zip` aussi) : les
feuilles ne comptent pas dans l'empreinte d'un module. Seul le numéro de version du SITE change (`07c3a07b34a6d0f4` →
`a58e8c1e5d08f59f`) : les 28 pages et `moteur/manifeste.json` le portent. Aucune marque « Vérifié » n'est touchée.

## H. Les lignes de code (tests à part)

| | avant (commit a2d49831) | après (commit 029c09b7) | écart |
|---|---:|---:|---:|
| Le site | 160 104 | 160 104 | — |
| Outils, maquettes et scripts des docs | 16 469 | 16 470 | +1 |
| **Hors tests** | **176 573** | **176 574** | **+1** |
| Les tests, à part | 148 734 | 148 745 | +11 |

Cette partie n'achète pas de lignes : une valeur devient un nom, sur la même ligne. Elle retire deux noms de la charte
et 63 écritures du registre (une donnée de test, pas du code).

## I. Ce qui reste

**Les 117 écritures en dur du registre, par nature :**

| ce que c'est | nombre | ce qu'on en fait |
|---|---:|---|
| la règle générale des indices (`sub` : 72 % de son texte) | 1 | reste : c'est la règle |
| un indice réglé à la main (8,5 px ×17, 8 px ×12, 9,5 px ×5…) | 36 | à ranger : il reprend la règle générale |
| une taille entre deux marches (9,5 px ×16, 14,5 px ×8, 8,5 px ×1) | 25 | à ranger : la marche voisine |
| une feuille d'impression (9,5 px) | 2 | à ranger avec les précédentes |
| un titre ou un grand chiffre réglé pour son écran (22, 17, 18, 30 px…) | 19 | à décider, écran par écran |
| une taille tenue par une forme : le pavé numérique | 13 | voulu |
| une taille tenue par une forme : les initiales d'une pastille | 10 | voulu |
| une taille calculée ou relative | 4 | voulu : ses bornes lisent l'échelle |
| un raccourci `font:` qui garde une valeur | 4 | sa taille ou sa famille reste en dur |
| un texte de dessin, en unités du dessin | 3 | voulu |

- **La partie visible du second temps** : les 63 écritures « à ranger » du tableau (les indices réglés à la main, les
  tailles entre deux marches, l'impression). Un écart d'un demi-pixel à un pixel : photos avant et après, montrées au
  propriétaire avant toute mise en ligne. Le relevé des boîtes dira ce qui bouge.
- **Les titres et les grands chiffres** (19 règles) : chacun est réglé pour son écran (26 px sur PC, 24 au
  téléphone…). Ils se décident un par un ; les ranger sur trois marches changerait certains titres de 2 à 4 pixels.
- **Les graisses que les dessins écrivent** : cinq fichiers du moteur écrivent encore 650 dans un dessin (le fichier
  de 700 la dessine). Les réunir touche le moteur, donc les versions des modules : avec la livraison 4-B ou l'étape 7.
- **La graisse 900 d'un `<b>` dans un en-tête gras** (56 textes à l'ouverture, des en-têtes de tableaux) : elle n'est
  écrite nulle part. Si elle est voulue, elle mérite d'être écrite (`--g-noir`) ; sinon, le `<b>` doit porter la
  graisse de son en-tête. À regarder avec la partie visible.
- **Une page restée ouverte** depuis avant la mise en ligne garde l'ancienne charte jusqu'à son rechargement. La seule
  feuille qu'elle chargerait après coup, celle du pavé numérique, n'emploie aucun des deux jetons nouveaux : rien à
  signaler au propriétaire cette fois.
