# La charte de l'écran en un fichier, les polices en jetons (étape 4, livraison 4-C, premier temps) — mesure du 28/12/2026

Mesure datée (elle ne se réécrit pas). Troisième livraison de l'étape 4 (`MIGRATION_ETAPE_4.md`, § 5), premier temps :
la charte graphique de l'écran existe en UN fichier, et une famille, une graisse ou une taille de police ne s'y écrit
qu'une fois (`CHARTE_GRAPHIQUE.md`). Rien ne change à l'écran. La preuve n'est pas une série de photos : c'est
l'identité de ce que le navigateur APPLIQUE, établie sur les feuilles (§ B), puis relevée dans le navigateur (§ C).

## Conditions

- **Code de départ** : la version en ligne, `9b632ff4` (les livraisons 4-A1 et 4-A2).
- **Commits** : `d923938c` (les feuilles, la construction, l'outil, la garde, les suites, les documents) ; `0e8fdac5`
  (deux chiffres du constat, dans les documents) ; `a2d49831` (la suite des polices suit, § D) ; puis celui qui
  verse cette mesure. Le site construit est le même de `d923938c` à ce dernier : les contrôles de fin (§ E) sont faits
  sur `d923938c`, et la batterie est rejouée sur `a2d49831`, le dernier commit qui touche autre chose qu'un
  document.
- **Dates** : les relevés et les preuves sont du 28/12/2026 ; les contrôles de fin s'achèvent le 29/12 à
  00 h 14 UTC.
- **Machine** : celle de l'étape 3 (quatre cœurs, Python 3.12.3, le Chromium de Playwright).

## A. Ce qui est fait

| | avant | après |
|---|---|---|
| le fichier de la charte | deux : `site/maquettes/charte.css` (901 lignes, la source) et `site/web/css/charte.css` (sa copie, réécrite à chaque construction) | un : `site/web/css/charte.css` (933 lignes) |
| les tailles de police | 1 179 déclarations dans 28 feuilles, 38 valeurs, toutes écrites en dur (neuf `inherit` à part) | 1 006 passent par un des 13 jetons `--t-…` ; 164 restent en dur, au registre |
| les graisses | 607 déclarations, 10 valeurs, toutes en dur (un `inherit` à part) | 598 passent par un des 7 jetons `--g-…` ; 8 restent en dur |
| les familles | deux jetons (`--font`, `--font-display`, 19 emplois) ; trois familles écrites en dur | quatre jetons, 21 emplois ; une famille reste en dur |
| les raccourcis `font:` | sept, qui nomment une taille et une famille | les mêmes sept, au registre |

1 606 déclarations passent au jeton ; 180 restent en dur, comptées règle par règle dans
`tests/donnees/registres/charte_ecran.json` (154 tailles hors de l'échelle, dix tailles relatives ou calculées, huit
graisses, sept raccourcis, une famille). Aucune valeur n'a changé : les jetons valent les douze tailles les plus
employées, telles qu'elles étaient, et les sept graisses écrites.

*Correction du 29/12/2026 : « les douze tailles les plus employées » était inexact. Les jetons valaient les NEUF
tailles les plus employées (12 px … 16 px), plus 9 px et les deux tailles de titre de la charte (20 et 26 px) ;
13,5 px (29 règles) et 15 px (28), plus employées que ces trois-là, restaient en dur. Elles sont nommées depuis
(`2026-12-29_charte_ecran_echelle.md`).*

Le reste du commit : la construction ne recopie plus la charte (`site/web/construire.py`) ; l'outil des polices
(`site/web/outils/polices.py`) et les maquettes (`site/maquettes/construire.py`, `apercu.py`, les six pages) lisent le
fichier du site ; l'outil `outils/charte_ecran.py` (le lecteur des feuilles, les jetons, les écarts, la preuve) ; la
garde `tests/test_charte_ecran.py` et l'aide `tests/feuilles_ecran.py`.

## B. La preuve par les feuilles

    /usr/bin/python3.12 outils/charte_ecran.py --prouver 9b632ff4
    PREUVE face à 9b632ff4 : 28 feuilles, 16600 déclarations — identiques une fois les jetons remplacés par leur
    valeur ; 26 feuille(s) sur 27 hors la charte ont le même texte à l'octet

- L'outil lit les 28 feuilles du commit de départ et celles d'aujourd'hui, remplace chaque `var(--jeton)` de la
  typographie par la valeur du jeton, et compare les DÉCLARATIONS une à une, dans l'ordre : le contexte (`@media`,
  `@container`…), le sélecteur, la propriété, la valeur. Les seules déclarations en plus sont les 22 définitions de
  jetons nouveaux, dans `:root`.
- Pour 26 feuilles sur 27, le texte résolu est celui d'avant À L'OCTET, commentaires compris. La 27ᵉ, `site.css`,
  change deux commentaires (ils parlaient de la copie de la charte).
- **Pourquoi le remplacement est exact** : un jeton n'a qu'UNE valeur. Il est défini une fois, dans `:root`, par une
  valeur écrite ; aucune autre règle, aucun thème, aucune largeur d'écran, aucune page et aucun script ne le
  redéfinit — la garde tient ces conditions (§ D). Aucun jeton n'est employé dans une règle `@font-face` (ses
  descripteurs n'acceptent pas `var()`) ni dans un calcul.
- **Ce que la preuve couvre** : TOUS les états de l'écran — une fenêtre jamais ouverte, un message d'erreur, une
  largeur que le harnais ne joue pas —, puisqu'elle porte sur les règles et non sur ce qu'un parcours affiche.

## C. Dans le navigateur : la police appliquée à chaque élément

Les 28 pages du site, ouvertes sur la version en ligne et sur la nouvelle, à quatre formats (PC 1440 × 900, tablette
couchée 1024 × 768, tablette debout 820 × 1180, téléphone « iPhone 13 »). Pour CHAQUE élément de l'arbre et ses
pseudo-éléments, dans l'ordre de l'arbre : la famille, la taille, la graisse, le style, l'interligne et
l'interlettrage que le navigateur a calculés.

    TOTAL : 112/112 (page, format) identiques — 329807 relevés (un élément ou un pseudo-élément, six propriétés de police)

- Les 112 écrans étaient à l'état « prêt » des deux côtés (le moteur chargé, le premier résultat affiché). De 597
  relevés (les paramètres) à 9 197 (la cornière) par écran ; de 18 à 93 polices distinctes par écran.
- **Le témoin** : le même relevé, un seul jeton changé du côté « après » (`--t-texte` à 13 px) — 733 à 849 relevés
  diffèrent sur une page de 2 297, aux quatre formats. La comparaison voit donc un jeton qui bouge.
- La photo du même écran (poutres béton armé, téléphone), avant et après : le même fichier à l'octet.
- Ce relevé ne voit que l'état d'arrivée de chaque page : les autres états sont couverts par le § B.

**Les dessins** (relevé du 29/12/2026, sur le site construit). Les 28 pages au PC et au téléphone, 56 écrans : 4 702
textes de dessins (`svg text`, `svg tspan`). Le navigateur les écrit TOUS dans la police de la charte, quelle que soit
celle que le dessin nomme :

| la police que le dessin nomme | textes | la police que le navigateur applique |
|---|---:|---|
| `system-ui,Arial,sans-serif` | 2 126 | celle de la charte (`--font`) |
| `system-ui,-apple-system,'Segoe UI',Arial,sans-serif` | 1 138 | celle de la charte |
| `Inter,system-ui,Arial,sans-serif` | 304 | celle de la charte |
| `Inter,system-ui,sans-serif` | 236 | celle de la charte |
| aucune | 898 | celle de la charte |

C'est la règle `svg text, svg tspan { font-family: var(--font) !important; }` de la charte, que
`tests/test_polices_site.py` tient. Le constat du plan disait que les dessins ne suivaient pas la police du site : il
avait compté les constantes du moteur sans lire cette règle. Corrigé le 29/12/2026 (`MIGRATION_ETAPE_4.md`, § 5 et
journal).

## D. Les suites : ce qui change, classé

| suite | ce qui change | pourquoi |
|---|---|---|
| `test_charte_ecran.py` | naît, 25 contrôles | la garde : le lecteur ; les jetons (une définition, dans `:root`, jamais redéfinis, des graisses que le site sert, tous employés) ; les feuilles face au registre ; les pages ; le document ; la preuve sait voir |
| `test_etabli_compact.py` | un contrôle rougissait | **la suite SUIT** : elle tenait une règle au mot près (« font-size: 13px ») ; elle lit la feuille telle que le navigateur l'applique (`tests/feuilles_ecran.appliquee`), donc la même valeur |
| `test_dessins_ecran.py` | un contrôle rougissait | **la suite SUIT** : elle lie la taille du texte d'un dessin (`biblio_poutres_dessin.CORPS`) à celle de la feuille ; même remède |
| `test_site_web.py` | un contrôle change d'objet | il tenait les DEUX copies de la charte égales ; il tient que la charte est un fichier fixe du site, que la construction ne recopie de nulle part |
| `test_ligne_calcul.py`, `test_polices_site.py` | un contrôle en moins chacune | ils tenaient les deux copies ensemble ; la copie est partie, et la garde tient qu'elle ne revient pas |
| `test_polices_site.py`, § 2 | un contrôle voyait MOINS et restait vert ; un contrôle et une mutation naissent | **la comptabilité a TROUVÉ** : le relevé des graisses employées cherchait « font-weight: 650 » dans le texte des feuilles ; depuis les jetons il n'en voyait plus que 8 sur 10. Il lit les feuilles appliquées ; le contrôle neuf et sa mutation rougissent si on revient au texte brut |

**Ce que la trouvaille dit.** Les deux premiers rouges se sont montrés seuls : ces contrôles EXIGEAIENT une écriture.
Le troisième ne pouvait pas rougir : il RELEVAIT des écritures, et relever moins n'est pas une faute. Aucun verdict ne
l'aurait montré ; c'est son NOM, qui dit ce qu'il a lu (« chaque graisse employée (400, 450, …) »), que la comptabilité
a vu changer. Les 25 suites qui ouvrent une feuille du site ont alors été relues une à une : aucune autre ne lit une
taille, une graisse ou une famille dans le texte d'une feuille. Le piège est écrit dans `docs/TESTS.md`.

La garde rougit quand on abîme la charte — quatre essais à la main, chacun défait aussitôt : une taille en dur ajoutée
dans une feuille (§ 3 rouge), un jeton remplacé par sa valeur (§ 3), un jeton redéfini au téléphone (§ 2 et § 6), une
graisse que le site ne sert pas à part (§ 2 et § 5).

## E. Les contrôles de fin, sur `d923938c`

- **La construction** (`/usr/bin/python3.12 site/web/construire.py`) : `js/versions.js` et `moteur/moteur.zip` sont
  ceux d'avant, à l'octet — aucune version de module ne bouge, le Python expédié est le même. Changent : les 28
  feuilles, la version du site (`5341ffaa644af03d` → `07c3a07b34a6d0f4`) dans le manifeste et les 28 pages, un
  commentaire de `js/equipe.js`.
- **La batterie** : sur `d923938c`, 293 suites vertes sur 293 — 21 533 contrôles, aucun échec (64 jouées en 949 s sur quatre
  processus, 229 inchangées depuis 4-A2). Rejouée sur `a2d49831` : 293 suites vertes sur 293, 21 535 contrôles, aucun échec
  (38 jouées en 577 s, 255 inchangées).
- **Les dix gardes du corpus** : sur `d923938c`, `test_coupures_notes.py` 48 contrôles verts (1 233 s) et les neuf autres 594
  (735 s) — 642, aucun échec. Aucune ne lit une feuille de style.
- **La comptabilité des contrôles**, face à l'état d'après 4-A2 : sur `d923938c`, 21 579 noms avant, 21 602 après — 4 perdus,
  27 nés, aucun déplacé. Trois pertes sont attendues : les contrôles qui tenaient les deux copies de la charte
  égales (`test_ligne_calcul.py`, `test_polices_site.py`, `test_site_web.py`). La quatrième est la trouvaille du § D.
  Sur `a2d49831`, après le correctif : 21 579 noms avant, 21 604 après — 3 perdus (les trois attendus), 28 nés, aucun
  déplacé. Le nom aux dix graisses est revenu.
- **Le navigateur** (le harnais, 95 morceaux, quatre à la fois, rien d'autre sur la machine) : 95 morceaux
  verts sur 95 — 8 644 contrôles, aucun échec, 4 512 s (16 416 s joués à la suite). Les NOMS des contrôles sont ceux
  d'après 4-A2, un à un (8 644 des deux côtés, chiffres mis à part). Au caractère près, 28 noms diffèrent : l'adresse
  du serveur local, des durées, et le compte de « vues » d'un dessin des soudures (11 ou 13 au téléphone étroit, 14 ou
  15 à la tablette). Ce compte varie d'un passage à l'autre sur un code inchangé : sur onze passages du 25 au 28/12,
  11 sept fois et 13 quatre fois ; 14 neuf fois et 15 deux fois.
- **L'œil** : les 1 375 captures du parcours, comparées à celles d'après 4-A2 — 546 identiques à l'octet, 760 qui ne
  diffèrent que dans le bandeau du haut (l'heure « Enregistré · hh:mm »), 69 ailleurs. C'est le bruit de fond mesuré à
  l'étape 3 sur un code inchangé (545, 768, 62). Les 69 ont TOUTES été regardées, la zone qui change côte à côte : une
  heure ou une date affichée (les cartes de l'accueil, la météo, le nom du fichier exporté, « dernier
  enregistrement »), une teinte saisie pendant son fondu (un survol, la pastille des soudures, la roue d'attente), un
  dessin des soudures saisi dans un autre cadrage, le lissage d'un dessin. Pour 21 d'entre elles, la variante du jour
  existe au pixel près, sous le bandeau, dans un passage d'avant la charte. Aucune ne montre un texte d'une autre
  taille, d'une autre graisse ou d'une autre police.

## F. Les versions des modules : aucune ne change

Les vingt modules gardent leur version (`js/versions.js` identique) : une feuille de style n'entre pas dans
l'empreinte d'un calcul. Aucune marque « Vérifié » ne tombe avec cette livraison.

## G. Les lignes de code : les tests à part

Mesure enregistrée (`docs/site/taille_du_code.json`, commit `a2d49831`), face à la livraison 4-A2 :

| | après 4-A2 | après 4-C, premier temps | écart |
|---|---:|---:|---:|
| le site | 160 083 | 160 104 | +21 |
| les outils, les maquettes et les scripts des documents | 17 029 | 16 469 | −560 |
| **hors tests** | **177 112** | **176 573** | **−539** |
| les tests, à part | 148 558 | 148 734 | +176 |

- **Aux outils, −560** : la copie de la charte que tenaient les maquettes part (−800), l'outil de la charte naît
  (+240, `outils/charte_ecran.py`).
- **Au site, +21** : les jetons des polices dans la charte (+22), une ligne de moins à la construction, qui ne
  recopie plus rien. Les 27 autres feuilles gardent leur nombre de lignes : une valeur y devient un nom.
- **Aux tests, +176** : la garde (162), son aide (9), les suites qui suivent (5).
- Ce premier temps n'achète pas des lignes : il fait que 1 606 déclarations de police ne s'écrivent plus qu'à un
  endroit. Le détail par module : `docs/site/TAILLE_DU_CODE.md`.

## H. Ce qui reste (le second temps, et après)

- **Les 180 écarts** : les tailles hors de l'échelle (13,5 px ×29, 15 px ×28, 9,5 px ×25, 8,5 px ×20, 8 px ×13,
  14,5 px ×9…), dont une bonne part sont des INDICES de symboles (32 règles `sub`, de 7,5 à 8,5 px) ; les graisses
  450, 550 et 620 ; les sept raccourcis `font:`. Les ranger change ce que l'œil voit : photos avant et après, montrées
  au propriétaire avant toute mise en ligne.
- **Les graisses que le même fichier sert** : 650, 700 et 750 s'écrivent avec Inter Bold (plage 650–799), 450 et 550
  avec Inter Medium, 620 avec Inter SemiBold. Les réunir ne devrait pas changer un pixel — à prouver par les photos,
  pas par les feuilles.
- **La police que les dessins nomment.** À l'écran la charte l'impose déjà (§ C) ; restent quinze constantes dans le
  moteur, sans effet à l'écran. Les réunir touche des fichiers du moteur : avec la livraison 4-B ou l'étape 7.
- **Les photos figées.** 829 captures du parcours sur 1 375 diffèrent de celles d'avant sans que rien n'ait changé
  (§ E) : avant le second temps, où l'œil devra voir de vrais écarts, le harnais reçoit son mode « photos figées »
  (horloge figée, transitions coupées).
- **Un compte qui varie dans le nom d'un contrôle** (les « vues » d'un dessin des soudures, § E) : à relire à
  l'audit — un nom de contrôle ne devrait pas dépendre de l'instant où le dessin est saisi.
- **Une page restée ouverte pendant la mise en ligne.** Elle garde la charte d'avant, sans les jetons neufs, jusqu'à
  son rechargement. Le site la recharge de lui-même à la première navigation (une autre version : `js/app.js`), et
  les feuilles sont redemandées au serveur à chaque ouverture (`_headers` : `no-cache`). Reste un cas : le pavé
  numérique ouvert pour la PREMIÈRE fois dans cette page-là lirait sa feuille neuve avec l'ancienne charte — ses
  graisses et quelques tailles y retomberaient sur celles du texte, jusqu'au rechargement. Rien n'y touche un calcul.
- **Les couleurs** (583 déclarations en dur), l'interligne et l'interlettrage ; puis les notes PDF (4-D).
