# Bibliothèques du site : architecture proposée (08/11/2026)

- **Statut** : **proposition à trancher par l'ingénieur** (CLAUDE.md, liste de contrôle : une proposition part en
  document). Les lots BIB1 à BIB5 ci-dessous se font dans l'ordre, chacun fermé comme un lot M de
  `docs/site/REFONTE_ETABLI.md` (révision du 08/11/2026) : calcul inchangé ou regel gardé, tests, harnais aux trois
  formats, captures regardées, relecture de l'ingénieur sur le site.
- **Demande de l'ingénieur** (08/11/2026, « recadrage de l'organisation du site ») : distinguer les **Calculs** (des
  dimensionnements et des notes) des **Bibliothèques** (des références techniques et des outils rapides) ; une
  Bibliothèque Béton armé en une seule interface (menu compact à gauche, les tableaux sur presque toute la largeur,
  chaque rubrique avec un tableau complet à sélection et une fiche rapide) ; une Bibliothèque Acier (le catalogue des
  profilés) ; dans chaque calcul, un bouton discret « Bibliothèque » qui ouvre un grand panneau sans quitter la note,
  prérempli par la note, sans jamais modifier le calcul sans action explicite ; « Inclure dans la note » (fiche
  justificative compacte ou extrait de tableau), repris dans le PDF ; les extraits transmis de la NIT 260 (tableaux
  20, 21, 24, 25) comparés à ce que le site contient. Moins de modules visibles, « un seul menu » pour ancrages et
  recouvrements, des tableaux qui se voient d'un coup, sans défilement. Priorité : la Bibliothèque Béton armé et son
  intégration dans Poutres BA.

## 1. Ce qui existe (inventaire du 08/11/2026)

Dix-huit modules, tous présentés comme des calculs sur l'accueil (`site/web/modules_site.py`, `FAMILLES`). Quatre
sont en fait des consultations (statut « Consultation », sans verdict) :

| Module (page) | Ce qu'il fait | Sa source de données | Tests |
|---|---|---|---|
| **Données béton** (`donnees-beton`) | cinq rubriques déjà : Classes de béton, Aciers d'armature, Tableau des armatures, Enrobages (durabilité, feu), Ancrages et recouvrements — **cette dernière vide** (« Tableaux du bureau à venir ») ; établi à trois colonnes, note de « consultations » | `beton_classes.json` (5 classes, valeurs du bureau α_b, μ, τ_adm), `beton/donnees/ec2.py` (tableau 3.1 : f_cm, f_ctm, f_ctk, E_cm), `beton/poutre/moteur.materiaux` (f_yd, γ_s 1,5 bureau et 1,15 EC2), `beton/armatures/tableau.py`, `beton/enrobage`, `beton/donnees/ancrages_recouvrements.json` (vide) | 97 contrôles écran, 25 moteur (tableau 3.1 de C12/15 à C90/105) |
| **Tableau des armatures** (`tableau-armatures`) | sections A_s pour Ø × n barres et par mètre, masse, « la plus économique » pour un A_s requis, repères multiples | `beton/armatures/tableau.py` : l'image « Tableau armature.png » du bureau recalculée (Ø 6 à 40, n 1 à 10, espacements 15/30/35/40 cm, ρ = 7 860 kg/m³), parité avec l'image prouvée aux pixels | 84 écran, 81 moteur |
| **Enrobage** (`enrobage`) | c_nom d'un élément (poutre, poteau, dalle, voile) : durabilité (c_min,b, c_min,dur, Δc_dev) et feu (EN 1992-1-2, méthode tabulée) ; éléments multiples | `beton/enrobage/donnees.py`, **copie de l'écran Streamlit `modules/enrobage.py` v2.0**, avec ses écarts à la norme D1 à D11 (`docs/beton/ENROBAGE_MOTEUR.md` §6), reproduits exprès et tenus par un test de parité | 53 écran (300 éléments), 34 moteur (parité Streamlit, 14 mutations) |
| **Catalogue des profilés** (`catalogue-profiles`) | tableau des profilés laminés (familles, recherche, filtres, tri, colonnes), fiche d'un profilé avec ses formules, comparaison (5), profilés personnalisés (PRS, caisson, tube, plat, rond), export en texte à copier | `acier/donnees/profiles.json` (consommé aussi par profil, flambement, cornière, garde-corps, soudures, plancher) ; `acier/profiles/consultation.py`, extrait de l'écran Streamlit | parité AppTest, 20 mutations |

**Ce qui manque pour la bibliothèque demandée** :
- **ancrages et recouvrements** : aucun calcul nulle part (le seul f_bd du dépôt sert aux tiges à crosse des pieds de
  poteau, `acier/assemblages/pied_poteau/platine_beton/composants.py`) ;
- **classes d'exposition belges** (EI, EE1-4, ES1-4, EA1-3 de la NBN B 15-001) : absentes ; la NIT 260 n'est citée
  nulle part ;
- **classe structurale** : seulement choisie à la main (S1 à S6) ; les modifications du tableau 4.3N de l'EC2
  (= tableau 21 de la NIT 260 : durée 100 ans, classe de résistance, dalle, contrôle qualité) ne sont pas calculées ;
- **aciers** : f_yk, f_yd, E_s seulement ; ni k, ni ε_uk, ni les classes de ductilité A/B/C ;
- dans le PDF (`ndc_pdf/`) : aucune brique de tableau (deux copies locales dans les notes garde-corps et soudures),
  aucun bloc « fiche justificative ».

Le champ « c enrobage » des modules poutre, dalle et prédalle est une simple saisie : rien ne le relie au module
Enrobage.

## 2. L'architecture proposée

### 2.1 L'accueil

- Les chantiers, dossiers et notes : inchangés.
- Les familles **Béton**, **Acier**, **Autres** restent ; chacune ne montre plus que ses **calculs**. Les tuiles de
  Données béton, Tableau des armatures, Enrobage et Catalogue quittent la liste.
- La **bibliothèque** de la famille (Béton armé, Acier) est une entrée **distincte** dans le bloc de sa famille : une
  carte large à part, avec l'icône d'un livre et un style propre (contour, teinte), placée en tête de ligne du bloc,
  avec le libellé de ses rubriques (« Bétons · Aciers · Sections · Enrobages · Ancrages » — les titres du menu ; le
  feu et les recouvrements sont dans les sous-titres de la page). Elle se distingue d'une tuile de calcul au premier
  regard, et reste à côté des calculs de sa famille. *(Forme remplacée le 09/11/2026 : voir la révision ci-dessous.)*
- **Révision du 09/11/2026 — la carte ÉTROITE et HAUTE, les modules à sa droite** (demande de l'ingénieur : « je la
  ferais tenir sur 2 en hauteur. Elle serait beaucoup moins large et elle serait plus haute. Et les modules seraient à
  droite. Donc à chaque fois, il y a la bibliothèque, puis les modules qui sont à droite »). Ce qui est fait :
  - **PC et tablette.** Le bloc d'une famille qui a une bibliothèque est `.tiles.fam-b` : la grille des tuiles de la
    charte (mêmes colonnes que partout : quatre au-dessus de 1 360 px, trois en dessous), dont la carte prend la
    **première colonne** — la largeur d'une tuile, à GAUCHE — et la **hauteur du bloc de ses modules** ; les modules
    de la famille sont dans leur propre grille (`.fam-b > .tiles`), posée en **sous-grille à partir de la deuxième
    colonne** : ils restent à DROITE quel que soit leur nombre, aucun ne passe sous la carte. La carte ne se mesure
    pas (`container-type: size`) : c'est le bloc des modules qui fait la hauteur de la rangée, la carte la prend
    (plancher : deux rangées de tuiles). Mesuré le 09/11/2026 : 234 × 120 px à 1 440 × 900 (les cinq modules du Béton
    sur trois colonnes : deux rangées, 3 + 2) ; 268 × 184 à 1 280, 351 × 184 à 1 180, 299 × 184 à 1 024, 231 × 184 à 820
    (sur deux colonnes : trois rangées, 2 + 2 + 1). Relu le même jour à 1 920 × 1 080, 1 366 × 768, 1 361 et 1 360
    (la bascule de quatre à trois colonnes), 1 100, 960, 768, 701 et 700 : la même forme, rien ne déborde.
    *Révision du 10/11/2026 (petits chantiers, demande de l'ingénieur) : de 701 à 1 360 px, la forme du PC — QUATRE
    colonnes pour toutes les familles (`css/site.css`, la charte n'en donnait que trois), la carte sur la première, les
    cinq modules du Béton et de l'Acier sur deux rangées, la carte à leur hauteur (120 px, mesurés à 701, 820, 1 024,
    1 180, 1 280 et 1 360 ; elle faisait 184 px, trois rangées) ; la carte, plus étroite (141 à 261 px), pose l'icône
    AU-DESSUS du titre et ses rubriques à la suite, séparées par « · » (sous 900 px, l'icône et les marges se resserrent,
    l'icône des tuiles passe à 30 px : « d'armature » se coupait à 701). Au-dessus de 1 360 px et au téléphone, rien ne
    change. Contrôle : `verifier_site.js`, filtre « bibliotheque » (deux rangées, 120 px, l'icône au-dessus du titre de
    701 à 1 360, à gauche à 1 440 ; un format 701 px ajouté).*
  - **La carte met la hauteur à profit** : l'icône du livre et « Bibliothèque » / « Béton armé » en tête (le titre sur
    deux lignes, jamais tronqué), puis ses rubriques **en liste**, chacune avec l'icône de son menu (les titres et les
    icônes de `RUBRIQUES`, une source). Sa mise en page suit la hauteur qu'elle reçoit (requête de conteneur) : à deux
    rangées (PC large), la liste se range sur deux colonnes (Bétons, Aciers, Sections | Enrobages, Ancrages, Hourdis —
    la sixième depuis le 11/11/2026, relue à 1 440 et à 701 px : rien de coupé) ; à trois rangées et plus, une seule
    colonne. Toute la carte reste le lien vers la page de la bibliothèque.
  - **Les familles sans bibliothèque** (Autres ; l'Acier jusqu'à BIB5) gardent leur grille, **alignée sur la marge
    gauche** : leurs tuiles tombent sur les MÊMES lignes de colonnes que la carte et les modules du bloc à
    bibliothèque (la carte occupe une colonne de la grille commune). Choisi plutôt que de décaler ces familles d'une
    colonne vers la droite : un seul rythme vertical pour toute la section (l'œil suit des colonnes continues d'une
    famille à l'autre), pas de colonne vide à gauche qui se lirait comme une carte manquante, et pas de rangée de
    plus pour l'Acier (à trois colonnes — tablette, petit PC — ses six modules tiennent sur deux rangées ; décalés
    d'une colonne, ils en prendraient trois).
  - **L'Acier aura sa bibliothèque (BIB5) sans rien recoder** : le gabarit lit `_bibliotheques_de(fam)` ; une
    bibliothèque déclarée dans `construire.BIBLIOTHEQUES` sur la famille Acier prend la même forme (contrôlé par
    `tests/test_site_web.py` avec une bibliothèque d'essai). Une seule bibliothèque par famille : la construction
    refuse la seconde (le gabarit n'a qu'une première colonne). À l'écran, `verifier_site.js` pose dans la page (à
    1 440 × 900) une carte Acier — et une sur « Autres », trois modules — sous cette forme et exige les mêmes contrôles
    que pour le Béton. Une famille de PEU de modules (une seule rangée, plus basse que le plancher de la carte) garde
    des tuiles à la hauteur d'une tuile, en haut du bloc (`align-content: start` ; relecture du 09/11/2026 : sans
    cela, la rangée unique s'étirait à 120 px). *Fait la nuit du 09 au 10/11/2026 (BIB5) : la vraie carte
    « Bibliothèque Acier » (Profilés, Nuances, Boulons) a pris cette forme sans une ligne de gabarit ; les essais
    (`test_site_web`, `verifier_site.js`) portent désormais sur « Autres », la seule famille sans bibliothèque.*
  - **Téléphone** : inchangé à l'œil — la carte en tête de la liste de sa famille, pleine largeur, l'icône à gauche,
    « Bibliothèque Béton armé » sur une ligne, les rubriques à la suite (« Bétons · Aciers · … », les « · » posés par
    la feuille). La même carte, rendue une fois ; seule la feuille diffère (R1).
  - **Les contrôles** : `tests/test_site_web.py` § 4 ter (la forme rendue : un bloc par famille avec exactement ses
    modules listés, la carte à gauche puis la grille des modules pour une famille à bibliothèque, la grille seule pour
    les autres, les cinq rubriques et leurs icônes dans l'ordre du menu, la bibliothèque d'essai sur l'Acier, la
    seconde refusée, la règle de sous-grille dans la feuille) ; `verifier_site.js`, filtre « bibliotheque » (à
    1 440 × 900, 1 280 × 800, 1 180 × 820, 1 024 × 768, 820 × 1 180, iPhone 13, et en thème sombre au PC et au
    téléphone : la carte au plus large comme une tuile, sur toute la hauteur du bloc de ses modules, à gauche de chacun,
    aucun sous elle, les modules sur toutes les colonnes suivantes ; les mêmes pistes de colonnes pour le bloc de chaque
    famille, LUES SUR LA GRILLE (relecture du 09/11/2026 : déduites des tuiles d'une famille sans bibliothèque, elles
    n'étaient plus que trois à 1 440 dès que « Autres », trois modules, restait seule — le contrôle aurait rougi sur la
    forme juste le jour de BIB5) ; le
    titre et les rubriques visibles dans la carte, aucun coupé ; au téléphone la carte pleine largeur en tête ; la carte
    distincte d'une tuile). Quatre mutations les font rougir (sous-grille retirée, ancienne forme rendue, carte qui ne
    prend plus la hauteur, règle du téléphone retirée).
- Le volet « Modules » du rail et le menu du téléphone listent **Bibliothèques** comme un groupe à part.
- Les pages des anciens modules restent **servies** (une note existante s'ouvre encore ; une note neuve se crée
  encore depuis l'adresse de la page), mais ne sont plus listées ; la liste nommée `MASQUES`, à côté de `FAMILLES`
  dans `site/web/modules_site.py`, le dit et les tests la lisent (`donnees_beton`, `armatures`, `enrobage` ; le
  catalogue `catalogue` depuis BIB5). `js/modules.js` les garde avec le drapeau `masque`, pour que l'accueil
  (« Reprendre ») et le harnais les connaissent. Leur retrait définitif se décidera quand la bibliothèque aura remplacé
  chaque fonction (§ 3).

### 2.2 La Bibliothèque Béton armé — une page, six rubriques

*(Cinq à l'origine ; la sixième, « Hourdis », le 11/11/2026 — ligne 6 du tableau. La barre au-dessus de chaque tableau
a été vidée le 31/12/2026 : § 11 dit ce qui y reste.)*

Page `bibliotheque-beton` (module `api_web/biblio_beton.py`), **sans les trois colonnes de l'établi** : un gabarit
propre (`construire.page_bibliotheque`) :

- à gauche, un **menu compact** de six entrées (56 px de haut, icône et titre court) ; au téléphone, une barre de
  segments en haut ;
- à droite, une **barre de paramètres** sur une ligne (les entrées de la fiche rapide), puis **le tableau**, sur
  toute la largeur, dimensionné pour tenir dans l'écran sans défilement à 1 440 × 900 et sur tablette ;
- la **fiche rapide n'est pas un second écran** : ses paramètres **allument la case** du tableau et une bande sous le
  tableau donne la valeur retenue, en gros, avec « Pourquoi ? » (les lignes de justification, les formules, la
  référence) à la demande, et « Inclure dans la note » quand la bibliothèque est ouverte depuis une note (§ 2.4) ;
- un clic sur une case du tableau fait l'inverse : il règle les paramètres et montre la même bande ;
- très peu de texte permanent : les conditions d'application et les sources sont dans « Pourquoi ? » et dans une ligne
  de source sous le tableau (norme, édition, tableau ou paragraphe).

| # | Rubrique | Tableau(x) | Paramètres de la fiche rapide → valeur | Moteur |
|---|---|---|---|---|
| 1 | **Bétons** | classes C12/15 à C90/105 × f_ck, f_ck,cube, f_cm, f_ctm, f_ctk,0,05, f_ctk,0,95, E_cm, ε_c2, ε_cu2, f_cd ; les valeurs du bureau (α_b, μ_B500, μ_B400, τ_adm) pour les cinq classes qui en ont | classe, γ_c (1,5), α_cc → la fiche de la classe | `beton/donnees/ec2.py` (existant, à compléter des ε et de f_cd), `beton_classes.json` |
| 2 | **Aciers d'armature** | B400, B500 (A, B, C) × f_yk, f_yd (γ_s 1,15 EC2 et 1,5 bureau), E_s, ε_yd, k, ε_uk, classe de ductilité ; les treillis soudés (désignation, Ø, mailles, section par mètre) | nuance, γ_s → la fiche ; treillis → sa section | `beton/poutre/moteur.materiaux`, `beton/treillis.py` (existants) ; k, ε_uk (EN 1992-1-1 annexe C, à ajouter) |
| 3 | **Sections et masses** | Ø × n barres (1 à 10) : A_s et masse ; Ø × espacement : A_s par mètre | A_s requis (barres ou nappe) → les dispositions qui suffisent, la plus économique ; ou Ø et n (ou e) → A_s | `beton/armatures` (existant, inchangé) |
| 4 | **Enrobages et feu** | c_min,dur : classe structurale S1-S6 × exposition (EC2, avec le libellé belge de la NIT 260) ; les modifications de classe structurale ; feu : distance à l'axe a et b_min par durée R, pour poutre (tableau 5.5) et dalle (tableau 5.8) — poteau et voile dits « non transcrits » tant que l'ingénieur n'a pas relu les tableaux 5.2a et 5.4 (§ 4, Feu) | élément, exposition, classe de béton, durée d'utilisation (50/100 ans), contrôle qualité, Ø barre, Ø étrier, Δc_dev, feu (R, b_min), coulé contre le sol → **c_nom** et sa chaîne (c_min,b, classe structurale calculée, c_min,dur, c_min, Δc_dev, a, c_feu) | **nouveau** `beton/bibliotheque/enrobage.py` aux valeurs de la norme (§ 4) ; l'ancien `beton/enrobage` garde l'écran Streamlit — **10/11/2026 (Lot Q)** : DEUX ONGLETS, « Calcul » (par défaut : le détail dessiné à l'échelle, la feuille de calcul terme par terme, c_nom allumé) et « Tableaux » (4.4N et le tableau du feu ENTIER de l'élément : 5.2a, 5.3/5.4, 5.5/5.6, 5.8/5.9, case allumée et cliquable, état de vérification dessous) ; les quatre éléments au feu, poteau au tableau 5.2a par défaut ou à la formule (5.7) ; paramètres partagés dans l'adresse (`onglet=`, l'ancien `vue=` ouvre « Tableaux ») — `api_web/biblio_enrobages.py`, `api_web/dessin_biblio_enrobage.py`, moteur du feu `beton/bibliotheque/feu.py` |
| 5 | **Ancrages et recouvrements** (un seul menu) | l_bd et l_0 : Ø (6 à 50) × classe de béton (C20/25 à C50/60), B500, bonnes conditions, σ_sd = f_yd ; un sélecteur bonnes / médiocres conditions ; l_0 pour un recouvrement de plus de 50 % | Ø, classe, conditions d'adhérence, forme de l'ancrage (droit, crochet/coude/boucle avec c_d), barre transversale soudée, taux σ_sd/f_yd (ou A_s,req / A_s,prov), proportion recouverte, pression transversale → **l_bd**, **l_0**, leurs minimums, les facteurs α | **nouveau** `beton/bibliotheque/ancrages.py` (EN 1992-1-1 §8.4.2-8.4.4, §8.7.3, γ_c 1,5, γ_s 1,15 ; validé contre la NIT 260, § 4) |
| 6 | **Hourdis** (11/11/2026) | le catalogue d'un fabricant (Ergon 2018 aujourd'hui) : vue « Profil » — la coupe cotée (tracé relevé dans le guide, cotes imprimées par le fabricant), les caractéristiques et la mise en œuvre, le tableau des variantes M_Rd · V_Rd,c · M_Rd avec couche collaborante, les torons de chacune ; vue « Gamme » — les sept profils (h, g, A, I_x, W, bornes de M_Rd et V_Rd,c) | fabricant, profil, variante ; M_Ed et V_Ed facultatifs (par élément, ELU, poids propre compris) et « avec couche collaborante » → les cases qui suffisent, la **première variante qui suffit** ★ (la moins armée), dans la Gamme le **profil le plus léger qui suffit** ★ | `beton/hourdis/catalogue.py` (`verifier`, `gamme`) sur `beton/donnees/hourdis/ergon_2018.json` (transcrit par `tools/transcrire_hourdis_ergon.py`) — `api_web/biblio_hourdis.py`, `api_web/dessin_biblio_hourdis.py` ; `docs/beton/HOURDIS.md` |

Les tableaux sont **calculés** par les moteurs, jamais recopiés (R3) ; la NIT 260 sert de **contrôle** dans les
tests, et de référence citée dans « Pourquoi ? ». La rubrique 6 fait exception par nature : ses valeurs sont celles du
**fabricant**, transcrites une fois (trois lectures du guide qui s'accordent, une empreinte qui les garde) — aucune
n'est recalculée, et ce que le fabricant ne publie pas (V_Rd,c avec couche collaborante, M_cr) est dit « non publié ». Un paramètre hors du domaine d'un tableau le dit (Ø > 32 mm :
approximation ; recouvrement de Ø 40 et 50 sous conditions ; XA et XF non couvertes ; précontrainte exclue).

**Contrat technique.** Une seule fonction de rendu, `biblio_beton.consulter(rubrique, params) → {menu, barre,
tableau, bande, pourquoi, sources, fiche}`, appelée par le routeur (action `consulter`). La page la demande au
chargement et à chaque changement de paramètre ; le panneau d'une note (§ 2.4) appelle la **même** fonction avec les
paramètres de la note : un seul HTML, deux hôtes. La page ne crée pas de note (une consultation n'en est pas une) ;
ses paramètres vivent dans l'adresse (`?rubrique=enrobages&expo=XC1…`) : une adresse se partage.

**Révision du 01/12/2026 — refonte : le tableau choisit** (demande de l'ingénieur, « Refonte des trois bibliothèques »,
§ 1, § 2 et la recette du § 6). Quand une case choisit déjà ce qu'une commande de la barre choisissait, le clic dans le
tableau devient l'action principale et la commande quitte la barre ; la barre garde ce qui change le calcul, le
périmètre, les unités ou la recherche ; le reste est replié dans un menu près du tableau (« Options », « Hypothèses » :
la forme du menu « Colonnes » de l'acier, il reste ouvert d'une réponse à l'autre et son bouton compte les réglages qui
s'écartent du défaut). La sélection se surligne sur ses deux axes (ligne, colonne, intersection : la base commune de
`js/biblio.js`, `data-axes="lc"`), au clic, au doigt et au clavier. À côté du résultat, ses **données clés** (la bande) ;
au téléphone, le **détail** sous la ligne choisie (« Détail » ouvre la justification) — sans descendre tout le tableau.
Briques nouvelles de `api_web/biblio_beton.py` (les anciennes ne changent pas : l'Acier et les Autres les emploient) :
`_options`, `_cles`, `_bande_plus`, `_detail`, `_th_sel`, `_segments_grises`, `_base` ; feuille propre
`css/bibliotheque-beton.css`, chargée par la page ET par la page d'un module qui ouvre la bibliothèque dans sa note
(`construire.page_module`) ; elle porte aussi l'impression de la page (le tableau et sa sélection, la bande, les sources).

| Onglet | Retiré de la barre (choisi dans le tableau) | Gardé dans la barre | Replié | Nouveau |
|---|---|---|---|---|
| Bétons | menu des classes | EN 1992-1-1 / Méthode du bureau · ELS ; α_cc et γ_c **en EN 1992-1-1 seulement** (ils ne changent rien à la méthode du bureau) | — | une case choisit la classe ET la valeur (`grandeur`, défaut f_cd ; α_b en méthode du bureau) ; chaque valeur nommée avec sa base — tabulée, calculée, historique — dans la bande, « Pourquoi ? » et la fiche de la note |
| Aciers d'armature | menus « Nuance » et « Treillis » ; γ_s quitte la vue Treillis (il n'y change rien) | Nuances / Treillis soudés ; γ_s avec les nuances | — | la valeur d'une nuance (`grandeur`) et la colonne d'un treillis (`grandeur_t`) au clic ; la fiche d'un treillis ne reprend plus la nuance : Ø, pas, A_s dans les deux sens, masse, sa source (la liste du bureau) |
| Sections | menus Ø et Espacement | Barres / Par mètre ; A_s requis ; la saisie du nombre (jusqu'à 200 barres, `beton/armatures/moteur.N_MAX_SAISIE`) ou d'un espacement libre (0 < e ≤ 100 cm) | — | l'en-tête d'une ligne règle le Ø seul (il garde la saisie hors du tableau) ; l'extrait du tableau dans la fiche |
| Enrobages | Tableaux : tout le formulaire de calcul | Tableaux · Durabilité : l'exposition et la classe structurale (calculée ou imposée) ; Tableaux · Feu : le type d'élément et ce qui choisit le tableau (appuis 5.5/5.6, dalle 5.8 / plancher-dalle 5.9, voile porteur 5.4 / non porteur 5.3) ; Calcul : élément, armatures, environnement, feu | Calcul : « Hypothèses » (durée d'utilisation, classe imposée, coulage contre le sol, granulat, Δc_dev, qualité) | la paire de cotes du feu écrite dans l'ordre de l'en-tête, chaque cote légendée : poutre R 30, combinaison 1 → « b_min 80 · a 25 » (elle s'écrivait « 25 » puis « ≥ 80 ») |
| Ancrages | menus Ø et Béton | l_bd / l_0 ; B400 / B500 ; adhérence ; tendue / comprimée ; droit / crochet (grisé en compression : α1 = 1) ; la part recouverte pour l_0 | « Options » : c_d, σ_sd / f_yd, pression p, barre transversale soudée | la case choisie dit 580 retenus et 572 calculés ; la bande la longueur calculée, la retenue et la règle d'arrondi |
| Hourdis | Gamme : le menu « Profil » ; un seul fabricant : plus de menu à choix unique (« Ergon · édition 2018 », le menu revient au second catalogue) | Profil / Gamme ; en vue Profil, les sept profils en pastilles (un geste) ; par élément / par mètre ; M_Ed, V_Ed ; couche collaborante | — | la Gamme choisit le profil sur sa ligne ; « Variantes du SP 200 » ouvre la vue Profil ; en-têtes « Résistance de la variante » / « Avec couche » et « Plage de la gamme » ; la plage se choisit (`carac` = `M_plage`, `V_plage`) et se dit « plage, pas une résistance » |

**Les adresses.** Tous les paramètres d'hier restent lus — ceux des commandes retirées compris (`classe`, `nuance`,
`treillis`, `d`, `espacement`, `phi`, `profil`, `fabricant`) : une ancienne adresse rouvre la même rubrique et la même
sélection. Un seul paramètre change de convention, l'espacement d'une nappe : la clé de colonne (« e15 », « n4 »,
l'ancienne convention) est lue d'abord, puis un nombre de centimètres (la saisie libre) — égal au bit près à celui
d'une colonne, c'est cette colonne (16,7 cm n'est pas 100/6 : audit PBA-05). Le passage d'une vue à l'autre garde les
choix encore pertinents (une valeur propre à l'autre vue reprend en silence le défaut de celle-ci). *Corrigé au
passage* : la rubrique Bétons ne répète plus sa source dans l'extrait de la fiche (le motif PBA-06, § 7.1, relevé « non
corrigé » pour cette rubrique).

**Recette (§ 6), lue à l'écran le 01/12/2026** : C30/37, α_cc = 1, γ_c = 1,5 → f_cd = 20,0 MPa (la case f_cd) ;
treillis 10/10/100/100 → 785 mm²/m par sens (ancienne adresse comprise) ; 3Ø16 → 603 mm², Ø12 à 15 cm → 754 mm²/m
(case et bande) ; poutre sur appuis simples R 30, combinaison 1 → b_min 80 puis a 25 ; Ø 16 · C30/37 · B500 → 572 mm
calculés, 580 retenus ; Gamme → SP 200 → SP 200-4X → M_Rd = 51 kN·m par élément, 42,5 kN·m/m à 1,2 m, sans couche
(66 avec couche, plage 51–134 nommées à part). Preuves : `tests/test_api_web_bibliotheque_refonte.py` (barres de seize
vues, chaque case de dix tableaux, la recette, la base, les données clés et le détail, les anciennes adresses et la
convention de l'espacement, les passages entre vues, l'aller-retour par l'adresse, les fiches relues, une note de
poutre rejouée jusqu'au PDF ; sept mutations) ; `verifier_site.js`, filtre « bibliotheque », bloc « refonte » (PC
1 440 × 900, tablette 1 024 × 768 et portrait 820 × 1 180 au doigt, téléphone 390 × 844, PC en thème sombre).

**La barre, le nom d'un groupe** (même jour). Un groupe nommé de la barre (Lecture ; Élément, Armatures, Environnement,
Feu ; Catalogue, Efforts) tient son nom à son premier champ — la brique `_groupe_lie` (la forme de `_groupe`, qui ne
change pas) : le harnais trouvait « Environnement » et « Efforts » seuls au bout d'une ligne à PC 1 440, « Lecture »,
« Armatures » et « Feu » en portrait 820, leurs champs sur la ligne suivante. Au téléphone, le nom garde sa propre ligne.
Preuves : la suite refonte (les 13 groupes des seize barres ; une mutation) ; le harnais mesure, aux formats larges,
qu'aucun nom de groupe n'est seul au bout d'une ligne.

**Les pictogrammes des rubriques** (même jour, demande de l'ingénieur sur les captures). Les icônes génériques
d'avant (couches, curseurs, grille, bouclier, ancre de marine, immeuble ; filtre et engrenage pour l'Acier) cèdent à des
pictogrammes du métier, dessinés au gabarit des icônes du site (24 × 24, trait `currentColor` que la charte ramène à
1,75, extrémités et jonctions arrondies, rien d'externe) : Bétons, un cube d'éprouvette et ses granulats ; Aciers, une
barre HA et ses verrous ; Sections, la section d'une poutre, son cadre et ses barres ; Enrobages, la barre d'angle et
ses deux enrobages jusqu'aux parements ; Ancrages, une barre à crochet et sa longueur cotée ; Hourdis, la coupe d'une
dalle alvéolée — et, pour la cohérence, ceux de l'Acier : Profilés, une section en I ; Nuances, la courbe
contrainte–déformation ; Boulons, un boulon à tête hexagonale. Ils vivent dans `api_web/icones.py`, où `C.icon` les
trouve : le menu (PC, tablette, la barre du téléphone) et la carte de l'accueil (`construire._carte_bibliotheque`, qui lit
désormais ce registre) montrent les mêmes. Preuves : la section 7 de `test_api_web_bibliotheque_refonte.py` (gabarit,
tous différents, menu = accueil ; deux mutations) ; le harnais mesure chaque icône à chaque format — taille lue, tracé
non vide, trait contrasté — et compare la carte de l'accueil aux menus.

### 2.3 La Bibliothèque Acier

*(Les menus « Filtres » et « Affichage » des profilés, la vue « Classes » et la bande des boulons, la recherche des
barres sont partis le 31/12/2026 : § 11. Ce qui suit garde l'histoire de chaque rubrique.)*

La page du catalogue devient l'entrée « Bibliothèque Acier » (même adresse, même moteur, mêmes notes), avec le
gabarit de § 2.2 : à gauche le menu (**Profilés laminés** aujourd'hui ; places prévues pour nuances d'acier,
boulons, soudures), à droite le tableau sur toute la largeur. Les outils qui dimensionnent (cornière, flambement,
profil, assemblages, soudures) restent des calculs.

**Révision de la nuit du 09 au 10/11/2026 — BIB5 fait, autrement que prévu sur un point.** La Bibliothèque Acier est
une page NOUVELLE (`bibliotheque-acier`, `api_web/biblio_acier.py`), au gabarit de la béton armé (`construire.
page_bibliotheque`, `js/biblio.js`, `css/bibliotheque.css`) — et non la page du catalogue renommée : l'ancienne page
`catalogue-profiles` garde son adresse, son moteur et ses notes (masquée de l'accueil comme Données béton, une ancienne
note s'y rouvre : contrôlé dans le vrai navigateur). Raison : une consultation n'est pas une note (§ 2.2), et le
module du catalogue en est une (recherches multiples, profilés personnalisés) ; garder les deux évite toute migration
de format. Trois rubriques :

- **Profilés** — le catalogue entier, sur la largeur : familles en pastilles (groupe par groupe, avec leur nombre),
  recherche (« ipe200 », « hea 3 »), séries courantes, tri (sélecteur, ou clic sur un en-tête ; un second clic
  renverse), lignes (100, 200, 500, toutes ; le profilé ouvert toujours montré), menu « Colonnes » (39 propriétés en
  pastilles, gardé ouvert d'un clic à l'autre), filtres numériques (une ligne libre de plus à chaque filtre posé, trois
  au plus ; « Effacer les filtres »). Un clic sur une ligne ouvre le profilé : sa ligne s'allume, la bande donne sa
  vignette, son nom, sa masse, sa famille et sa norme, ses dimensions, A, I_y, W_pl,y, I_z ; avec un filtre posé, « le
  plus léger qui satisfait les filtres » (★ dans le tableau et la bande, « Ouvrir … »). « Fiche du profilé » (le volet
  « Pourquoi ? ») : la section à l'échelle (le dessin du catalogue), puis TOUTES ses propriétés groupe par groupe,
  chacune avec la formule du catalogue, valeurs substituées, ou sa définition ; la méthode de I_t ; les sources. Le
  tableau est grand : il DÉFILE dans son cadre (l'en-tête et la colonne des noms restent posés), la bande reste dans
  l'écran. Rien n'est refait : liste, colonnes, cellules, plus léger, raisons d'un tableau vide, formules sont ceux du
  module du site « Catalogue des profilés » (`api_web/catalogue.py`, tiré mot pour mot de l'écran Streamlit), les
  nombres ceux de `acier/donnees/profiles.json`.

  *Révision du 01/12/2026 — les Profilés refondus (demande du propriétaire, « Refonte des bibliothèques », § 3).* La
  rubrique vit dans `api_web/biblio_profils.py` (sortie de `biblio_acier.py`, qui l'importe et garde les briques communes
  aux trois rubriques). Le tableau, sa liste, ses cellules, le plus léger et les raisons d'un tableau vide sont INCHANGÉS
  (ceux du catalogue), la colonne « Famille » en moins : le nom du profilé la dit (retour du propriétaire sur la première
  capture, même jour) ; elle reste proposée dans « Affichage » · « Colonnes », décochée (`colonnes=famille,…`). Ce qui
  change :
  - **la barre compacte** : la recherche, les séries courantes, deux menus — « Filtres » (les trois filtres, l'unité dans
    chaque option et près de chaque borne) et « Affichage » (colonnes, lignes, tri et ordre) —, ce qui est posé (chaque
    filtre borné, le tri) en pastilles visibles menus fermés, avec l'unité, qu'un clic retire, le nombre de profilés ; puis
    les familles en pastilles courtes (libellé et nombre de profilés au survol). Mesuré : 60 px de haut au PC (deux lignes ;
    environ 140 avant), 127 à la tablette, 150 en portrait, 134 au téléphone. **Cochées à l'ouverture : IPE, HEA, HEB et
    UPN** (retour du propriétaire : les plus employées ; 89 profilés au lieu de 900 ; `biblio_profils.FAMILLES_DEFAUT` —
    le module « Catalogue des profilés » garde les siennes) ; une adresse qui porte `familles` garde les siennes ; un
    profilé demandé sans `familles` (« ?profil=HEM 300 ») fait cocher sa famille, et s'ouvre. Une recherche qui ne trouve
    rien dans les familles cochées offre « Chercher dans toutes les familles · n » (« HD 400 » avec les familles par
    défaut) ;
  - **l'aperçu du profilé choisi** (la bande) : le profil EXACT — nom, masse, puis la norme de ses dimensions et sa série
    (retour du propriétaire : ni le libellé de la famille, que le nom dit, ni la ligne « h · b · t_w · t_f · r », que le
    dessin coté et la fiche donnent — deux doublons retirés) ; sa section à l'échelle avec ses axes et TOUTES ses cotes
    (`dessin_catalogue.section(…, complet=True, k=1,7)` : le congé r d'un U, r₁ et r₂ d'un IPN, d'un UPN et d'une
    cornière, r_ext et r_int d'un creux ; G et S d'un U, les axes u-v d'une cornière) ; A, m, puis I, W_el, W_pl et i sur y-y et z-z ; I_u, I_v et α d'une cornière, I_t et W_t
    d'un creux ; « Agrandir la fiche ». À côté du tableau dès 1 100 px de large (PC, tablette en paysage), dessous de 701 à
    1 099 px, au téléphone une bande compacte (vignette, nom, masse, norme, « Fiche ») au-dessus de la barre du bas.
    Hauteur des textes des cotes mesurée à l'écran (HEA 100, la plus petite boîte) : 12 px au PC, 10 à la tablette, 11 en
    portrait, 9 dans la fiche au téléphone — le harnais exige 9. Un filtre posé, la ligne « le plus léger » (l'étoile, la
    phrase, « Ouvrir … ») reste COMPACTE sous les propriétés et le dessin garde sa taille : la règle commune des
    bibliothèques (`.bib-leger { flex: 1 1 100 % }`) la faisait grandir dans la colonne de l'aperçu, le dessin tombait à
    ~85 px et, au téléphone, l'étoile restait seule sur sa ligne — vu à l'œil sur une capture le 01/12/2026, corrigé
    (`css/bibliotheque-acier.css`), tenu par le harnais. À côté du tableau, le dessin ne descend jamais sous 240 px (ses
    cotes restent ≥ 9 px) : quand la place manque — la tablette en paysage, un filtre posé (la barre s'allonge, la ligne
    « le plus léger » s'ajoute) —, l'aperçu défile dans son cadre et « Agrandir la fiche » reste épinglé au bas du cadre
    (mesuré à la tablette, filtre posé : sans ce plancher, dessin de 122 px et cotes de 5 px ; avec, 226 px et 10 px) ;
  - **la fiche agrandie** (le volet, élargi à 1 160 px ; plein écran au téléphone) : sous le nom, la norme et la série
    comme l'aperçu ; le dessin en grand (sans ligne des dimensions : le groupe « Dimensions » les donne), l'aperçu, puis
    toutes les propriétés groupe par groupe avec leur formule ou leur définition, et les propriétés ABSENTES ou sans objet
    dites avec leur raison (W_t d'une section ouverte ; A_v, I_w, y_s, z_s d'une cornière ; y_s, z_s d'une section à deux
    axes de symétrie ; c_w/t_w d'un tube rond) ; la méthode de I_t ; la remarque propre au profilé (le champ `note` du
    catalogue — HL 1100, IPE 750) ; les sources. Échap ou ✕ la ferment sans relire le tableau : la ligne, le tri, les
    filtres, le défilement restent, et le focus revient au bouton (`js/biblio.js` ; Échap referme aussi un menu ouvert) ;
  - **commandes déplacées, aucune retirée** : « Trier par » et « Ordre » → « Affichage » (le tri se règle d'abord d'un
    clic sur l'en-tête, un second renverse) ; « Lignes » et « Colonnes » → « Affichage » ; « Filtre 1 à 3 » → « Filtres »
    (posés : pastilles dans la barre) ; « Fiche du profilé » → « Agrandir la fiche ». Les adresses d'avant (familles,
    recherche, courants, tri, ordre, colonnes, lignes, f1…max3, filtres, profil) se relisent telles quelles ;
  - **le dessin ordinaire** (module « Catalogue des profilés », masqué, et ses notes) est inchangé à l'octet : empreinte
    des 1 414 profilés hors IPE 750 et des cinq formes personnalisées, figée avant la refonte.

  Preuves : `tests/test_api_web_bibliotheque_profils.py` (39 contrôles, dont 4 mutations), `tests/test_api_web_bibliotheque_acier.py`
  (147 ; le test SUIT : « Colonnes » est dans « Affichage », la colonne « Famille » se demande), `verifier_site.js` filtre
  « bibliotheque_acier » (la partie Acier seule : 110 contrôles aux quatre formats — HEA 100 cherché puis cliqué, ses
  cotes lues à l'écran, la norme sous le nom sans doublon, Agrandir puis fermer, la ligne « le plus léger », le clavier,
  le doigt, un U, une cornière, deux tubes, les cinq IPE 750, une ancienne adresse rechargée, « ?profil=HEM 300 », les
  familles cochées à l'ouverture, la colonne « Famille ») et « bibliotheque » (397, Béton et Autres compris).
  Captures regardées.

  *Révision du 01/12/2026 — les cinq IPE 750 (même demande, « Vérification des cinq IPE 750 »).* Cinq sections distinctes
  (× 134, × 147, × 173, × 196, × 220), chacune à sa hauteur (750 à 779 mm), mais avec le rayon de la source des dimensions,
  17 mm, là où le fabricant (ArcelorMittal, *Sections and Merchant bars* 2024-1, p. 48) imprime **20 mm** (et d = 679 mm).
  Corrigé dans la source partagée `acier/donnees/profiles.json`, dans un commit à part de la refonte (la parité d'abord) :
  r = 20, toutes leurs propriétés recalculées par la méthode du dépôt, identifiants gardés, les 1 414 autres profilés
  identiques ; I_y du 750 × 134 150 708 → 151 899 cm⁴ (fabricant 151 890), I_t 119,66 → 124,67 cm⁴ (124,90). L'aperçu et la
  fiche dessinent chacun à ses cotes exactes (h = 779, r = 20 pour le 750 × 220) et la fiche dit la remarque. Le tableau des
  écarts grandeur par grandeur, les écarts qui restent avec leur cause (A imprimé avec r = 17 ; I_w : I_z des semelles chez
  le fabricant, I_z entier ici, + 0,3 à + 0,4 % ; I_t : Saint-Venant contre la formule du fabricant) et l'incidence sur
  les modules (Barres : IPE 750 × 134 S355, 171 → 170 %) : `docs/validation/profiles_ipe750_2026-12-01.md` ;
  `docs/acier/PROFILES.md` § 9 ; `tests/test_profiles_ipe750.py`.
- **Nuances** — LA table du site, `acier/materiaux.py` (NBN EN 1993-1-1 ANB:2018, 3.2.1(1) : option a ; tableaux 3.3
  à 3.12 ANB), produits laminés (tableau 3.3 ANB, EN 10025-2 ; tableau 3.4 ANB, EN 10025-3) : pour chaque nuance de
  `acier/donnees/bibliotheques.json` (qui n'en garde que le nom et β_w), la désignation de sa ligne de l'ANB, f_y par
  palier (≤ 16, 16–40, 40–63, 63–80 mm : jusqu'à `normes.T_MAX_TABLEAU`, la borne des modules Flambement et Barres ;
  au-delà les tableaux continuent — les Assemblages, les Soudures et les Garde-corps les lisent jusqu'au bout —, la
  rubrique s'arrête), f_u sous 3 mm et de 3 à 100 mm, β_w, et ε = √(235 / f_y) du palier retenu
  (`acier/flambement/normes.py`). f_vw,d (`acier/resistances.fvw_d`, γ_M2 de `acier/soudures/criteres.py`, f_u de
  l'épaisseur retenue) est dans la fiche et la justification. Bande : f_y du palier retenu, la ligne de l'ANB, f_u,
  β_w, ε. « S355 N/NL » et « S460 N/NL » (sous-nuances de l'EN 10025-3) sont lus sur les lignes S355N et S460N ;
  « S355 (fu 490) », nom des notes enregistrées gardé tel quel, sur la ligne S355JR (f_u = 470), avec un avertissement.
  *Lot A (16/11/2026) : remplace les deux anciennes tables — f_y et f_u « t ≤ 40 mm » de bibliotheques.json, la
  colonne « 40 < t ≤ 80 mm » du tableau 3.1 de l'EN (option b, que l'ANB n'admet pas).* *(Écran revu le 01/12/2026 —
  plus de menu ni de boutons, une case f_y choisit nuance et tranche : voir la révision ci-dessous ; la table et ses
  sources ne changent pas.)*
- **Boulons** — les boulons et leurs classes tels que les assemblages les lisent (bibliotheques.json : d, d_0, A,
  A_s, d_m, d_w ; f_yb, f_ub, α_v) ; F_t,Rd et F_v,Rd (plan de cisaillement dans le filetage, A_s) par
  `acier/resistances.Ft_Rd` / `Fv_Rd`, les fonctions des moteurs d'assemblage. Bande : F_v,Rd (vue « Boulons »), f_ub
  (vue « Classes »). *(Rubrique refaite le 01/12/2026 : voir la révision ci-dessous.)*

Aucune valeur n'est retapée dans la page (R2, R3) : `tests/test_api_web_bibliotheque_acier.py` relit les fichiers À
PART et compare, et des mutations montrent que la page suit ses sources. La rubrique « Nuances » ne garde AUCUNE copie
de la table : elle rend exactement `MA.fy`, `MA.fu`, `MA.source` et `MA.bornes` de `acier/materiaux.py` (le test le
vérifie, et qu'elle suit une table qui imprimerait autrement). Le plancher lit la même table
(`plancher/charges/operations.fy_materiau`, option a, tableau 3.3 ANB). La copie qui restait hors du site,
`acier/choix_profil/moteur.FY_EPAIS` (f_y de 40 à 80 mm, 3 nuances, tableau 3.1 de l'EN), est retirée le 28/11/2026
(audit, FC-07) : l'avertissement `fy_epaisseur` de ce moteur, qu'aucune page du site ne charge, lit la même table.

**Révision du 01/12/2026 — Nuances et boulons** (refonte des bibliothèques, § 4 de la demande du bureau). La table
des nuances ne change pas ; la rubrique Boulons est refaite dans un module à part.

- **Nuances — les commandes retirées.** Le menu « Nuance » et les boutons d'épaisseur de la barre sont retirés : une
  case f_y choisit À LA FOIS la nuance et la tranche d'épaisseur (clic, doigt, ou clavier : un seul arrêt de
  tabulation par tableau, les flèches, Entrée). Le tableau allume la ligne et la colonne de la tranche (le gabarit
  commun, `axes="lc"`), f_u garde ses deux tranches (t < 3 mm, 3 ≤ t ≤ 100 mm) et celle qui a servi s'allume ; une
  ligne d'aide remplace les commandes. La bande nomme les deux tranches (« f_y : tranche 16 < t ≤ 40 mm · f_u = 470
  MPa, tranche 3 ≤ t ≤ 100 mm »). Les adresses ne changent pas (`nuance`, `epaisseur`).
- **« S355 (fu 490) » — le libellé revu.** Le nom n'a plus de ligne propre dans le tableau (il en avait une, qui
  répétait la ligne S355). L'ancien lien reste lisible : il allume la ligne S355 (S355JR, tableau 3.3 ANB, EN
  10025-2:2004), garde ses paramètres, et l'avertissement dit : nom d'anciennes notes, f_u = 470 MPa pour 3 ≤ t ≤ 100
  mm — la valeur que porte ce nom n'est pas celle de la table du site.
- **Boulons — où est le code.** `api_web/biblio_boulons.py` (l'écran ; la ligne RENDUS de `api_web/biblio_acier.py`
  y renvoie, rien d'autre n'y change), `api_web/dessin_biblio_boulon.py` (les deux vues en SVG), `acier/boulonnerie.py`
  (le moteur de la rubrique : cotes, vérification, glissement ; bibliothèque standard seule). F_t,Rd, F_v,Rd et F_p,C
  sont les fonctions des moteurs d'assemblage (`acier/resistances.py`, NON modifié) ; `Fs_Rd` (§3.9.1–3.9.2, le
  facteur 0,8 nommé `K_GLISSEMENT_TRACTION`) et `interaction_vt` (tableau 3.4, le facteur 1,4 nommé `K_VT`), que ces
  moteurs écrivent en ligne, sont dans `acier/boulonnerie.py`, copies nommées liées à leurs contrôles. *(Ajoutées
  d'abord à `acier/resistances.py`, elles changeaient l'empreinte du calcul d'Assemblages, Soudures et Garde-corps
  — `js/versions.js` — et auraient fait tomber leurs vérifications sans que leur calcul change : relevé à la
  construction, déplacées.)*
- **Boulons — la barre.** « Classiques | Précontraints » (Classiques d'abord), le plan de cisaillement (filetage |
  tige, classiques seuls : il change F_v,Rd), le tableau montré (Résistances | Dimensions | Classes : l'ancien
  groupe « Boulons | Classes » ; `vue=boulons` ouvre la matrice, les dimensions que cette vue montrait sont dans
  « Dimensions »). Le menu « Boulon » et les boutons « Classe » sont retirés : la matrice les remplace. Bande : F_v,Rd
  (classiques, quelle que soit la vue ; deux décimales) ou F_s,Rd (précontraints), et le verdict de l'outil quand il est
  rendu.
- **Boulons — la matrice.** Diamètre (lignes) × classe 4.6, 5.6, 8.8, 10.9 (colonnes) : une case choisit le boulon ET
  la classe d'un clic (doigt, clavier), l'adresse garde les deux (`boulon`, `classe`), la ligne, la colonne et la case
  s'allument. Une case porte F_v,Rd (gras) et F_t,Rd (classiques), F_p,C et F_s,Rd (précontraints : 8.8 et 10.9 seuls).
  « Dimensions » (d, p, d_0, A, A_s, les cotes de la tête, de l'écrou et de la rondelle — d_w y est nommé d_2 —, d_m ;
  « n.r. » pour une cote non renseignée) et « Classes » (f_yb, f_ub, α_v dans le filetage et dans la tige) sont à un
  clic. Les anciennes adresses (`?rubrique=boulons&boulon=…&classe=…&vue=classes`) s'ouvrent telles quelles.
- **Boulons — la fiche.** À droite de la matrice quand le cadre est large (requête de conteneur ≥ 780 px : PC,
  tablette), dessous au téléphone (la page défile ; la grille grandit avec le cadre, sans quoi la barre du bas
  flottait au milieu de la fiche — trouvé par le harnais). La vue de côté cotée (`api_web/dessin_biblio_boulon.py`) :
  pièces serrées coupées et hachurées, le jeu du trou d_0 ; la vis comme une vraie vis — tête hexagonale chanfreinée
  (trois faces, les arcs du chanfrein), tige lisse claire, partie filetée plus sombre avec ses filets et son fond de
  filet (ISO 4014 partiellement filetée, ISO 4017 entièrement), bout chanfreiné —, rondelles, écrou chanfreiné des deux
  côtés, un ombrage léger (dégradés) ; le plan de cisaillement placé dans le filetage ou la tige. Ses cotes, grandes
  et dégagées : L, k et m AU-DESSUS (flèches pleines), d au bout de la vis, d_2, d_0 et p par des renvois sous les
  pièces ; aucun texte sur le dessin, aucun coupé au bord (chaque texte entre dans la viewBox, sa marge comprise) ;
  traits de contour, de cote et de rappel d'épaisseur fixe à l'écran. La vue de la tête : l'hexagone s et le cône du
  chanfrein, la face supérieure et son MARQUAGE — la désignation et la classe de la case choisie (« M16 » « 8.8 » ;
  précontraint : « M20 » « HR 8.8 »), comme sur une vraie tête —, la rondelle d_2, le cercle d_m en trait mixte (d_0
  distinct de d, le diamètre de rondelle distinct de d_m). Les dessins sont sur le fond papier de la charte, blanc aux
  deux thèmes. A, A_s, f_yb, f_ub, F_t,Rd, F_v,Rd ; la référence du produit (« Vis ISO 4014 – M20 × 80 – 8.8 ; écrou ISO
  4032 – M20 ; rondelle ISO 7089 – 20 » ; précontraint : « Ensemble vis-écrou-rondelles EN 14399-3 (système HR) – M20 ×
  80 – 8.8 ») ; la série. « Agrandir la fiche » (le volet) : les deux vues en grand, leur légende (le plan, les
  conventions du dessin : partie filetée en schéma, L trop courte, épaisseur rompue), TOUTES les cotes avec leur source
  ou « non renseignée » et la raison, les résistances et leurs formules, les contrôles, les sources.
- **Vérifier un boulon** (classiques). F_v,Ed et F_t,Ed PAR BOULON (kN, la même combinaison ELU ; une ligne rappelle
  que F_t,Ed inclut l'effet de levier, §6.2.4), le plan choisi, un plan de cisaillement. Trois contrôles séparés du
  tableau 3.4 de l'EN 1993-1-8:2005 — cisaillement, traction, interaction F_v,Ed/F_v,Rd + F_t,Ed/(1,4·F_t,Rd) ≤ 1 —,
  chacun avec sa formule et ses valeurs remplacées, le taux gouvernant, un verdict limité au boulon (la liste des
  autres contrôles d'assemblage — pression diamétrale, pinces, entraxes, poinçonnement, arrachement, répartition — et
  le lien vers Assemblages). Un effort vide ou illisible : « En attente », jamais un zéro implicite ; un zéro écrit est
  un effort. η en précision complète (η ≤ 1 sans tolérance), écrit avec trois décimales, davantage tant qu'un taux
  supérieur à 1 s'écrirait 1,000.
- **Précontraints.** Systèmes HR (EN 14399-3 : classes 8.8 et 10.9) et HV (EN 14399-4 : 10.9 seulement). *Le 24/12/2026 :
  chaque système ne propose que les classes de sa norme, et le moteur refuse les autres. Avant, « HV, 8.8 » passait sans un mot et
  la référence nommait un ensemble EN 14399-4 de classe 8.8, qui n'existe pas. Choisir HV avec la 8.8 retient désormais la 10.9 et le
  dit (F_p,C du M20 : 137,20 → 171,50 kN).* Le texte d'introduction
  imposé (« Un boulon précontraint est serré de façon contrôlée… »). La résistance au glissement (§3.9) : catégorie B
  (ELS, γ_M3,ser = 1,10) ou C (ELU, γ_M3 = 1,25), type de trou (normal : k_s = 1,0 ; surdimensionné ou oblong : k_s du
  tableau 3.6 à saisir — ses autres lignes ne sont pas transcrites, faute de seconde source), μ, nombre de plans de
  frottement, F_v,Ed et F_t,Ed de l'état limite choisi ; F_p,C = 0,7·f_ub·A_s, F_s,Rd = k_s·n·μ·(F_p,C −
  0,8·F_t,Ed)/γ_M3, sans et avec la traction, le taux. « À compléter » tant que μ (ou k_s) manque ; la liste des autres
  contrôles exigés et le lien vers Assemblages.
- **Les cotes, et leur source.** Règle : une valeur absente du site n'est écrite que si DEUX tables publiées
  indépendantes la donnent identique (relevé du 01/12/2026, hors dépôt : bd-warehouse 0.4.0 et BOSL2 ; aucune table
  recopiée dans le dépôt ; la mémoire n'est pas une source). Sinon « non renseignée », avec la raison, et le dessin
  reste un schéma proportionné, dit comme tel.
  - du site (`acier/donnees/bibliotheques.json`, la bibliothèque des moteurs d'assemblage) : d, d_0, A, A_s, d_m, et
    d_w — qui est le d_2 de la rondelle ISO 7089 ;
  - deux tables concordantes : le pas p (pas gros, M12 à M36) ; la hauteur k de la tête ISO 4014 (M12, M16, M20,
    M24, M30) ; le surplat s de la tête (M16, M20, M24, M30, M36) ; la hauteur m (maximale) et le surplat de l'écrou
    ISO 4032 (M12 à M36) ;
  - non renseignées : k et s des M22 et M27 (une seule table) ; s du M12 (18 contre 19 mm) ; k du M36 (22,5 contre
    22,92 mm) ; k de l'ISO 4017 (l'une des tables lui donne une autre hauteur qu'à l'ISO 4014, l'autre non) ; la
    longueur filetée b de l'ISO 4014 (une seule table ; l'ISO 4017 est filetée jusque sous la tête) ; l'épaisseur h
    de la rondelle (la table du module Cornières, `acier/corniere/entree.RONDELLES`, écrit 2,5 mm pour le M12, une
    table publiée 2,7 mm) ; pour les ensembles EN 14399 (HR, HV), tout sauf d, p, d_0, A et A_s (aucune table de ces
    ensembles dans le site).
- **Ce qui lie les copies (R2).** γ_M3 et γ_M3,ser sont les défauts des moteurs d'assemblage, α_v = 0,6 dans la tige
  est leur règle (« filet = Non »), F_s,Rd et l'interaction sont ceux de la platine d'about (contrôles « gl » et
  « bvt ») : `tests/test_api_web_bibliotheque_boulons.py` le vérifie, avec la recette de la demande et des mutations
  (facteur 1,4, somme ou maximum, ≤ ou <, 0,9 de F_t,Rd, 0,8 de la réduction, γ_M3 permutés, 0,7 de F_p,C, n, α_v,
  effort vide pris pour 0, trois décimales figées) ; pour les dessins, sur 8 diamètres × 4 longueurs × 2 vis × 2 plans,
  classique et précontraint, aperçu et « Agrandir » : chaque texte dans sa viewBox, aucun texte sur un autre ni barré
  par un trait de cote, de rappel ou d'axe, la vue de tête lisible (le texte de d_2 sous le cercle), le marquage = la
  case choisie, avec trois mutations (une emprise qui oublie les textes ; la vue de tête d'avant son correctif ; le
  texte de k centré sur la tête, barré par le rappel de L). `site/web/verifier_site.js` (filtre `bibliotheque_acier`,
  ou `bibliotheque`) joue les deux rubriques aux trois formats : clic, clavier, doigt, anciennes adresses, l'outil, la
  bascule Précontraints, le marquage de la tête, des textes de cote d'au moins 12 px à l'écran, et CHAQUE texte des
  dessins mesuré dans son SVG (getBBox contre la viewBox, à 2 px au moins du bord ; huit dessins difficiles au PC et
  au téléphone). *Défaut trouvé en route et corrigé : « m = 14,8 » coupé au bord droit du M16 par défaut, « L = 80 »
  mordant le haut — la viewBox ignorait le texte que la cote rejetait hors de ses traits.*

**Révision du 01/12/2026 — Résistance des barres** (demande du propriétaire, « Résistance des barres » : une quatrième
rubrique). Le contre-calcul, valeur par valeur, et ce qui reste à confirmer : `docs/validation/barres_resistance_2026-12-01.md`.

- **Où.** Menu « Barres » (sous-titre « Tiges, DYWIDAG, fers » — « Tiges, DYWIDAG, fers à béton » était coupé au PC),
  pictogramme d'une tige filetée (`tige-filetee`, `api_web/icones.py`), titre « Résistance des barres », adresse
  `?rubrique=barres&famille=tige|dywidag|fer` (les paramètres des trois familles restent dans l'adresse : on passe de
  l'une à l'autre sans perdre sa ligne). L'écran : `api_web/biblio_barres.py` (la ligne RENDUS de
  `api_web/biblio_acier.py` y renvoie) ; ses dessins : `api_web/dessin_biblio_barre.py` (SVG écrits en Python, la
  boîte d'emprise des boulons : chaque texte dans sa viewBox). Les moteurs, bibliothèque standard seule :
  `acier/tiges.py`, `acier/dywidag.py`, `beton/bibliotheque/fers.py`, `beton/bibliotheque/interface.py` ;
  `acier/resistances.py` n'est PAS modifié (son empreinte est celle d'autres modules).
- **La barre** : « Tige filetée | Tige DYWIDAG | Fer à béton », la recherche (diamètre « M20 », « 16 », « Ø16 », « ha16 » ;
  classe ou nuance « 8.8 », « BE 500 » ; référence « 20 FA », « mukusol », « 26,5 ») — rien trouvé : les familles où
  elle trouve, et « Effacer la recherche » —, et le seul choix qui change le calcul de la famille : le FILETAGE d'une
  tige (roulé | taillé · EN 1090 | taillé · non conforme), la NUANCE d'un fer (BE 500 S | B400). Le reste (montage,
  surface, angle, béton, adhérence, efforts) est dans la fiche, avec ce qu'il change.
- **La fiche** de la ligne choisie : à droite du tableau quand le cadre est large (la grille des boulons, colonne du
  tableau élargie), dessous au téléphone (un doigt sur une ligne y descend). D'abord les CAPACITÉS, en gros, sous leur
  ÉTIQUETTE, jamais mélangées et jamais converties l'une en l'autre : « Résistance de calcul à l'ELU » (tige ; fer :
  N_Rd et la part d'un joint), « Charge de service fabricant » et « Charge de rupture » (DYWIDAG), « ELS / méthode
  Bureau » (fer : N_ser = A_s · f_yk / 1,5, sur des efforts de service), et les mentions « À vérifier selon le
  montage », « À définir selon le montage », « À confirmer ». Puis les dessins, la référence exacte du produit,
  l'outil, et « Détail du calcul » REPLIÉ (formules avec leurs valeurs, hypothèses, référence, sources ; le bloc
  repliable de la Bibliothèque Autres, ouvert il le reste d'une fiche à l'autre — ses règles d'écran sont passées de
  `css/bibliotheque-autres.css` à `css/bibliotheque.css`, commun aux trois pages). « Agrandir la fiche » : les dessins
  en grand et le détail entier. La matrice des tiges reste posée (sticky) pendant que la fiche défile là où elle tient
  dans le cadre (écran d'au moins 900 px de haut et 1 300 px de large) ; ailleurs elle défile avec la fiche — *défaut
  trouvé en route : posée à la tablette (cadre de 414 px pour 540), M30 à M36 n'apparaissaient qu'au bas de la fiche.
  Vus sur les captures et corrigés : la flèche d'un menu court recouvrait « C30/37 » ; avec deux dessins (DYWIDAG,
  fer), la coupe laissait une demi-ligne vide à côté d'elle — elle prend toute la largeur ; au téléphone, le menu des
  rubriques défile en largeur et « Barres », la quatrième, restait à moitié hors de l'écran une fois ouverte —
  `js/biblio.js` ramène désormais la rubrique ouverte entière dans le menu (les trois bibliothèques : « Hourdis », la
  sixième du Béton, était même entièrement hors de l'écran — 242 px de défilement mesurés pour la montrer) ; mesurée, la
  matrice des tiges dépassait sa colonne de 1,2 px à 390 px (365,2 pour 364) — la colonne des noms resserrée de 1 px
  par côté.*
- **Tige filetée.** Matrice M8 à M36 × 4.6, 4.8, 5.6, 5.8, 6.8, 8.8, 10.9 : F_t,Rd en gras, F_v,Rd dessous ; une case
  choisit la tige ET la classe (clic, doigt, clavier). La géométrie ISO est CALCULÉE (H, d₂, d₃, d_s, A_s arrondie à
  trois chiffres significatifs) : elle redonne les A_s de `acier/donnees/bibliotheques.json` (M12 à M36) et de deux
  tables publiées ; le pas, celui des boulons, plus cinq pas gros (M8, M10, M14, M18, M33) que deux tables publiées
  donnent identiques. f_ub, f_yb : la désignation (tableau 3.1) ; α_v dans le filetage (tableau 3.4) : une tige est
  filetée sur toute sa longueur, son plan de cisaillement traverse TOUJOURS le filetage ; γ_M2 = 1,25 (ANB) ; filet
  taillé non conforme à l'EN 1090 : × 0,85 (§3.6.1(3)). L'applicabilité à un assemblage acier–acier est dite (classe,
  filet, plan, trous à jeu normal à vérifier, un ancrage dans le béton relève de l'EN 1992-4 et de l'évaluation
  technique du produit). « Vérifier une tige » est l'outil des boulons (`biblio_boulons._verifier`, ses mots passés en
  paramètre — la sortie des boulons inchangée à l'octet) : F_v,Ed et F_t,Ed PAR TIGE, même combinaison, trois contrôles
  du tableau 3.4, en attente tant qu'un effort manque. Dessins : la vue de côté (la traction aux deux bouts, le
  cisaillement de part et d'autre du plan, P, d), la coupe au plan cisaillé (d, d₂, d_s, d₃, la section A_s), le profil
  du filet (60°, P, crête P/8, fond P/6). Inox (A2-70, A4-70, A4-80) : « À confirmer », aucune capacité.
- **Tige DYWIDAG.** La brochure du fabricant « DYWIDAG Form Ties » (PDF du 27/05/2026, gardée hors du dépôt), p. 3 :
  huit références (DYWIDAG Threadbar type FA, St 900/1100 ; MUKUSOL Threadbar, dont la 15 VA inox), la charge de
  service (« Working Load ») D'ABORD, la charge maximale (« Max Load ») comme charge de rupture ; aucune ELU publiée,
  aucune déduite. Ce qui se recalcule (Threadbar, f_tk = 1 100 N/mm² publiée) : A · f_tk sur le diamètre nominal
  (−2,3 % pour la 15, à 0,2 % près pour la 20 et la 26,5 : l'écart de la 15 est « À confirmer », la section réelle
  n'étant pas publiée) et A · 900 N/mm² (un calcul, jamais une valeur du fabricant). Les accessoires (p. 7 à 10) : la
  26 FA 0105 (283 kN) est limitée à 250 kN par ses écrous et manchons — dit dans la fiche. Le cisaillement : le fabricant
  demande de l'éviter et de le reprendre par des cônes (p. 12 et 15) → « À vérifier selon le montage » ; les cônes
  d'escalade et leur « Shear Load » publiée (30, 40, 50 — l'unité imprimée est « mm » : « À confirmer ») sont rappelés,
  sans être une capacité de la tige. Le pas et le profil du filet ne sont pas publiés : le dessin est un schéma dit
  comme tel (« pas : non publié »).
- **Fer à béton.** BE 500 S (NBN A 24-302 ; Riva Acier, édition 04/2021, p. 2 et 3 ; memento Qualiroutes 4.24, p. 4)
  = B500 de classe de ductilité B ; B400, la nuance des modules béton du site (sa désignation belge : « À confirmer »).
  Ø 6 à 40 (le tableau des armatures du bureau ; Ø 6 et 30 hors de la gamme Riva, marqués). N_Rd = A_s · f_yk / 1,15 ;
  N_ser = A_s · f_yk / 1,5 ; l'HYPOTHÈSE d'ancrage : l_bd par le moteur des ancrages (C30/37 et bonnes conditions par
  défaut, choisis dans la fiche) et « Ouvrir Béton › Ancrages » au même Ø, à la même classe (sans Ø imposé quand le Ø
  n'est pas une ligne de ce tableau). Le cisaillement selon le MONTAGE : sans montage, « À définir selon le montage » ;
  joint de reprise, la part de la barre A_s · f_yd · (μ · sin α + cos α) (EN 1992-1-1 §6.2.5, éq. (6.25) ; μ selon la
  surface ; 45° ≤ α ≤ 90°), avec le rappel des deux autres termes (c · f_ctd, μ · σ_n) et du plafond 0,5 · ν · f_cd, qui
  ne sont pas calculés ici ; goujon : « À confirmer », aucune valeur (aucune méthode citable).
  *Relecture du 02/12/2026 (coordination) : une capacité au cisaillement SEULEMENT pour un cas défini. Par défaut,
  aucun montage : la colonne « Cisaillement · kN · à définir », la fiche « À définir selon le montage » et les deux
  méthodes. Le joint de reprise choisi, AUCUNE surface n'est supposée (`interface.SURFACE_DEFAUT` vide : « choisir la
  surface » en tête du menu — très lisse, lisse, rugueuse, à clés —, aucune valeur avant) ; α = 90° proposé (pour
  μ < 1, la proposition la moins favorable) ; la colonne s'intitule du cas choisi (« joint, surface rugueuse, α 90° »).
  Une adresse qui porte le cas le garde. Au téléphone, le texte d'exemple de la recherche prend sa forme courte
  (« M20 · 20 FA · Ø16 ») : la longue y était coupée (« … BE 50 »).*
- **Ce qui lie les copies (R2).** `tests/test_barres_resistance_moteur.py` (les moteurs : géométrie, tableau 3.1, α_v,
  résistances, la brochure relue page par page, le recalcul, les fers, l'éq. (6.25), mutations) et
  `tests/test_api_web_bibliotheque_barres.py` (l'écran : chaque case de la matrice recalculée dans le test ; la recette
  « Vérifier une tige » — courant 0,853, limite 1,000, dépassement 1,050 ; les étiquettes jamais mélangées ; la recherche ;
  sur 182 dessins, chaque texte dans sa viewBox et aucun sur un autre, les flèches des efforts et les cotes ; mutations).
  `site/web/verifier_site.js` (filtre `bibliotheque_acier`) joue la rubrique aux quatre formats : clic, doigt, clavier,
  la recherche, la recette saisie dans les champs, M36 atteinte à la tablette, les trois fiches lisibles (textes des
  dessins ≥ 12 px À L'ÉCRAN, pointes des efforts visibles, chaque texte dans son SVG), « Agrandir la fiche », le lien
  vers les ancrages, une adresse rechargée.
- **Écarté, et pourquoi.** La charge de rupture d'une tige (A_s · f_ub n'est pas la charge d'épreuve ni la charge de
  rupture minimale de l'EN ISO 898-1, que le site ne transcrit pas) ; une ELU DYWIDAG déduite de la charge de service
  (aucune conversion) ; un effet de goujon chiffré (aucune méthode citable) ; le terme de cohésion et ν (paramètres
  déterminés à l'annexe nationale, à la note de calcul) ; M6 et M39 (la gamme est celle des treize diamètres dont pas
  et A_s ont été recoupés, M8 à M36 — à ajouter avec la même double vérification si le bureau en a l'usage) ; l'inox
  (EN 1993-1-4 et son annexe non vérifiées).

**Révision du 02/12/2026 — refonte de « Résistance des barres »** (demande du propriétaire : identifier la barre, lire sa
capacité en kN, savoir à quel effort la comparer). Elle REMPLACE, là où elles diffèrent, les puces ci-dessus. Le
contre-calcul, la règle du bureau et le facteur 1,5 : `docs/validation/barres_refonte_2026-12-02.md`.

- **Les familles** : « Tige filetée · Tige de coffrage · Fer à béton HA » (sous-titre du menu « Tiges, coffrage, fers ») ;
  la clé `dywidag` de l'adresse reste (une adresse ancienne s'ouvre). Le coffrage distingue ses gammes par la référence
  (DYWIDAG Threadbar FA, MUKUSOL). La barre ne garde que la famille, la recherche et le choix qui change le calcul
  (filetage, nuance) ; les paramètres de l'ancien outil du fer (montage, surface, angle, béton, adhérence) ne se lisent
  plus — une adresse qui les porte s'ouvre sans erreur.
- **La fiche, dans l'ordre** : la désignation et la référence commerciale ; un ou deux RÉSULTATS, leur libellé complet
  près du chiffre (« Traction ELU », « Cisaillement ELU par plan », « Charge admissible fabricant », « Section
  nominale ») ; juste dessous, l'HYPOTHÈSE qui conditionne leur emploi (l'effort auquel les comparer, la section au plan
  cisaillé et « sans bras de levier », « Sous réserve d'un ancrage suffisant » et « Vérifier l'ancrage », l'absence de
  cisaillement d'une tige de coffrage, ses accessoires) ; un CROQUIS compact, les seules cotes sourcées (le pas d'une tige
  de coffrage n'est pas publié : aucune cote de pas), et « Agrandir », la SEULE commande d'agrandissement (la bande et
  « Agrandir la fiche » quittent la rubrique) ; l'outil (« Vérifier mes efforts », tige) ; « Comparer les valeurs »
  (replié) ; « Références et hypothèses » (replié, en bas : formules et valeurs, nuance, section, coefficients, valeurs
  caractéristiques « pas un seuil », documents — organisme, document, édition, page ou clause, et le LIEN du document
  public : brochure et page DYWIDAG, Riva, mémento Qualiroutes ; une norme est un texte payant, aucun lien). Aucun chemin
  de fichier à l'écran ; ni bande ni sources au bas de la page (`.bib-bande:empty` se cache).
- **Les bases** ne se mélangent jamais, et aucun sélecteur ELS / ELU n'est commun aux familles : ELU (effort de calcul) ;
  charge admissible du fabricant (effort de service, conditions du catalogue) ; admissible du BUREAU, dans « Comparer
  les valeurs » seulement, avec son origine et l'effort de service à lui comparer — tige : F_Rd / γ_F, γ_F = 1,5 (la
  règle des boulons et chevilles de la vérification à l'ELS des modules Garde-corps et Cornière ;
  `tiges.GAMMA_F_BUREAU`, copie nommée liée par un test à `garde_corps.membres.methode_defaut()`) ; fer : A_s · f_yk / 1,5
  (le « coefficient acier ELS » des modules Poutre, Dalle, Prédalle ; le 1,5 porte sur f_yk, pas sur N_Rd) ; le
  coffrage n'en a pas (la charge admissible publiée suffit). La valeur caractéristique (sans coefficient) se lit dans le
  volet, jamais comme un seuil.
- **Tige filetée** : inchangée au calcul ; « Vérifier mes efforts » (l'outil des boulons, ses mots) : le verdict nomme la
  tige (« M12 8.8 non conforme ») — un changement de barre après la saisie rend le verdict de la NOUVELLE barre ; un champ
  vide n'est pas 0 (la traction seule se contrôle, le verdict attend). L'inox se dit au-dessus du tableau quand on le
  cherche, et dans le volet.
- **Tige de coffrage** : aucun cisaillement (ni colonne, ni carte, ni flèche : la brochure n'en documente aucun pour la
  tige ; le cône d'escalade et sa « Shear Load » sont des accessoires, hors de la fiche) ; « Max Load » sous son libellé
  d'origine, dans le volet ; l'accessoire qui gouverne : un avertissement sous les résultats.
- **Fer à béton HA** : la barre SEULE — ni longueur d'ancrage ni joint de reprise (`beton/bibliotheque/interface.py` a
  quitté le dépôt, l'historique la garde) ; « Vérifier l'ancrage » ouvre l'outil des ancrages, Ø et f_yk présélectionnés.
- **L'écran** : une recherche sans résultat EFFACE la fiche (« Aucune barre choisie ») ; après une nouvelle sélection, la
  fiche est montrée par son HAUT — le cadre large : le tableau et la fiche défilent chacun SEUL (`data-defile` et
  `data-cle`, `js/biblio.js` : une zone garde son défilement tant que sa clé ne change pas — une saisie dans l'outil ne
  la fait pas remonter —, une clé nouvelle la montre en haut) ; dessous (cadre étroit, téléphone), un clic sur une ligne
  fait défiler jusqu'au haut de la fiche (`data-voir-bloc="start"`), sous l'en-tête collant du téléphone. Deux réglages
  propres à cette rubrique, inertes ailleurs.
- **Ce qui le garde** : `tests/test_api_web_bibliotheque_barres.py` (84 contrôles : l'ordre de la fiche, un croquis et une
  commande, les volets fermés, aucun chemin de fichier, chaque case recalculée, la recette, le champ incomplet, le
  changement de barre, « Comparer » écrit ici, la recherche vide qui efface, les bases, 158 dessins, 11 mutations) ;
  `tests/test_barres_resistance_moteur.py` (59 : dont les valeurs caractéristiques et Bureau recalculées, le lien γ_F ↔
  Garde-corps, et le domaine du facteur 1,5 mesuré) ; le harnais `bibliotheque_acier`, aux quatre formats (la fiche
  montrée par son haut, la saisie qui ne la fait pas remonter, la recherche vide, « Comparer » et le volet ouverts d'un
  geste, le lien de la brochure, « Vérifier l'ancrage » suivi jusqu'à l'outil des ancrages).

**Révision du 03/12/2026 — le domaine de la valeur du Bureau, écrit** (accord du propriétaire ; aucune valeur ne change).
Sous « Comparer les valeurs » :

- **fer** : après l'origine, le DOMAINE — A_s · f_yk / 1,5 ne couvre l'ELU que si l'effort ELU ne dépasse pas 1,30 fois
  l'effort de service (1,5 / γ_s = 1,304, `fers.RAPPORT_LIMITE_BUREAU`) ; au-delà elle admet trop d'effort de service,
  3,5 % avec des actions permanentes seules et 15 % avec des actions variables seules (`fers.exces_bureau`). La fiche
  écrit, pour la barre choisie, l'effort de service que l'ELU admet dans ces deux cas (Ø 16 : 64,75 et 58,28 kN, pour
  67,02 kN au Bureau). Afficher une autre valeur que celle du Bureau reste un choix du bureau ;
- **tige** : après l'interaction, le RAPPORT CALCULÉ — le rapport de l'effort ELU à l'effort de service, calculé sur les
  charges de l'ouvrage, peut remplacer 1,5 : de 1,35 à 1,5, 1,40 pour deux tiers de permanentes
  (`tiges.rapport_elu_service`). Sur une RÉSISTANCE seulement : la nuance sur les efforts est dans la révision du
  03/12/2026 de `docs/validation/barres_refonte_2026-12-02.md`.

Ce qui le garde : `tests/test_barres_resistance_moteur.py` (70 contrôles : le rapport limite, les deux efforts admis par
l'ELU, le cas qui trompe, le rapport calculé égal à celui de la combinaison 6.10, les coefficients d'actions liés entre
tige, fer et bois, trois mutations) et `tests/test_api_web_bibliotheque_barres.py` (90 : les deux notes lues à l'écran,
les deux efforts qui suivent la barre choisie, trois mutations).

*Ce qui reste (BIB5), et ce qui manque pour d'autres rubriques* : le bouton « Bibliothèque » des calculs acier
(« Choix de profilé » d'abord, § 2.4) n'est PAS fait — l'établi de ce module n'est pas compact, il faudrait poser le
bouton et le panneau dans `construire.page_module` hors de `compact()`, et `bibliotheque_prefill` dans
`api_web/profil.py` : un lot à part, avec sa relecture ; les profilés personnalisés, la comparaison et l'export en
texte du catalogue ne sont que dans l'ancienne page (masquée, ouvrable par l'adresse et ses notes) — les porter dans la
bibliothèque, ou décider de les laisser au calcul, est à trancher. Rubriques futures, sans valeur dans le dépôt
aujourd'hui (rien n'a été inventé) : **soudures** (épaisseurs de gorge minimales et maximales, longueurs utiles : le
moteur des soudures ne les tabule pas) ; (f_u au-delà de 40 mm : fait au lot A, la table unique `acier/materiaux.py`) ;
**trous et pinces** (e_1, e_2, p_1, p_2 minimaux : lus par chaque moteur d'assemblage dans ses propres règles, aucune
table commune) ; **ancrages et chevilles** (valeurs ETA du pied de poteau, propres à chaque produit) ; **tôles et plats
du commerce** (`bibliotheques.json` n'a que cinq épaisseurs et huit ailes de cornière : une table du bureau serait à
fournir).

### 2.4 Le bouton « Bibliothèque » de chaque calcul

- Dans le ruban du haut (`construire.compact`, avant « Enregistrer comme note… »), un bouton discret
  `data-action="bibliotheque"` (icône livre, libellé caché sous 1 100 px comme les autres) ; dans le menu ⋯ du
  téléphone, l'entrée « Bibliothèque ». Un module l'a quand il sait préremplir sa bibliothèque
  (`api_web/<cle>.bibliotheque_prefill`, `construire._bibliotheque_du_module`) : la poutre aujourd'hui ; dalle et
  prédalle quand elles l'auront (le panneau et le script sont prêts pour les trois).
- Il ouvre un **grand panneau** (`#et-bibliotheque`, fenêtre modale comme `#et-rangement` mais de
  `min(1240px, 100vw − 32px)` et presque toute la hauteur ; au téléphone, une feuille plein écran) qui contient le
  **même gabarit** que la page de la bibliothèque (`construire._gabarit_bibliotheque`, câblé par le même
  `js/biblio.js` ; `js/biblio_note.js` porte ce qui est propre à la note). Le routeur (action « bibliotheque ») rend la
  rubrique avec les **paramètres connus de la note** — pour la poutre : l'élément « poutre », le béton, le granulat, b et les
  barres de ses sections ; les ancrages, bétons, aciers (nuance et γ_s) et sections reçoivent les leurs — et ouvre les **Enrobages**
  d'abord. Les paramètres changés à l'écran priment ; à chaque ouverture, le panneau repart de la note.
- **Un enrobage pour toute la poutre** (audit du 23/12/2026, § 9) : « Utiliser cette valeur » l'écrit pour toutes les
  sections. Le calcul est donc refait pour chaque couple (Ø de la barre, Ø de l'étrier) d'une section — son premier lit
  inférieur, que le feu commande, et sa plus grosse barre, que l'adhérence commande — et le plus grand c_nom est retenu
  (`beton/bibliotheque/enrobage.enveloppe`). Le panneau montre ce couple et dit où il est (« section B : Ø 12 /
  étrier 8 ») ; il change avec la durée au feu ; un Ø changé à la main prime. Le jour où la dalle ou la prédalle ouvrira
  sa bibliothèque, elle donnera de même un couple par nappe, jamais « le plus gros Ø » : au feu, c'est la barre la plus
  fine qui commande.
- **Chaque élément garde les siens** (relecture du 24/12/2026, § 9) : regarder « Dalle », « Voile » ou « Poteau » dans le
  panneau, y taper un Ø, une largeur, un béton, puis revenir à « Poutre » rend la poutre telle qu'on l'avait laissée.
  L'exposition, la durée au feu et les hypothèses restent communes aux quatre.
- Rien du calcul ne change tant qu'on ne clique pas « Utiliser cette valeur » : le routeur nomme la **cible**
  (`bibliotheque_cibles` : le chemin `modifier`, la valeur, le libellé — c_nom en cm dans « c enrobage », la classe
  dans « Béton », la nuance dans « Acier ») ; le bouton dit ce qu'il écrira (« Utiliser cette valeur · c = 2,6 cm »,
  l'ancienne valeur au survol) et reste **grisé avec la raison** quand le module ne connaît pas la valeur (une classe
  hors des tableaux du bureau) ou qu'aucun champ ne la reçoit (ancrages, sections). Après l'écriture, le panneau se
  relit depuis la note (la case allumée suit) ; Échap et « Fermer » reviennent à la note telle quelle, le focus au bouton.

### 2.5 « Inclure dans la note » et le PDF

- Deux insertions, depuis la bande de valeur du panneau : la **fiche justificative** (valeur retenue, paramètres,
  lignes de justification avec leur règle, sources) et l'**extrait de tableau** (le tableau entier de la rubrique,
  la ligne et la case retenues marquées, avec l'en-tête et la source) — la même fiche figée, la sorte dit ce qu'on
  met en avant.
- Elles s'écrivent dans l'état de la note : `etat.fiches = [ {id, sorte: "fiche" | "extrait", bibliotheque, rubrique,
  titre, symbole, valeur, texte, unite, phrase, params, lignes: [{symbole, nom, valeur, texte, unite, regle}], sources,
  avertissements, extrait: {titre, entetes, lignes, case, source}, date, moteur} ]` — **une copie figée** de tout ce
  qu'il faut pour relire la fiche sans le moteur (traçabilité des notes anciennes ; c'est une copie d'un run gelé au
  sens de R2, comme D-013 : `texte` est la valeur telle que la bande l'affichait, `moteur` nomme la bibliothèque et sa
  version). `api_web/fiches.py` (partagé par poutre, dalle, prédalle) la **relit strictement** (clé inconnue, sorte,
  extrait non rectangulaire, case hors du tableau, textes bornés, 24 fiches au plus : refusé avec un message, l'état
  intact) ; la clé `fiches` est **absente** tant que la note n'en a aucune — une note ancienne reste identique à
  l'octet, le gel (`test_reference_refonte`) n'a pas bougé. Le routeur sert l'action « fiches » (ajouter, retirer,
  monter, descendre) comme « modifier » : l'état, les fragments, un message ; « Annuler » la défait.
- Dans l'établi compact, sous l'arborescence, le bloc **« Justifications (n) »** de la note : une ligne par fiche
  (titre, valeur), menu ⋯ (monter, descendre, retirer) ; un clic ouvre au centre la vue « J1 » (clé `fiche-0` — jamais
  « s0 », que js/compact.js lit comme une section) : titre, valeur en grand, phrase des paramètres, lignes, extrait
  (la case allumée), sources, date. Rien de tout cela tant que la note n'a aucune fiche (très peu de texte permanent).
- Dans la note PDF (`ndc_pdf/styles.Style.justifications`, `build(fiches=…)`) : après les planches, des pages A4
  **paysage**, même charte, « Justifications de la bibliothèque », annoncées au sommaire de la garde ; **deux colonnes**,
  chaque fiche commence dans une colonne neuve et se poursuit dans la suivante (« J2 (suite) ») — le flux des planches,
  jamais une fiche tronquée ; l'extrait est un tableau (la ligne et la case retenues en gras) qui tient entier dans sa
  colonne (douze colonnes du tableau 3.1 comprises). La brique **`ndc_pdf.kit.table`** porte le corps des tableaux :
  les notes garde-corps et soudures l'appellent (leurs copies locales sont retirées), les fiches aussi — une source.
- Le gabarit du PDF n'est pas refait : la page de garde, le cartouche et les planches restent ; sans fiche, le document
  est celui d'avant.

### 2.6 La Bibliothèque Autres — trois outils de résistance des matériaux (11/11/2026)

Demande de l'ingénieur du 11/11/2026. La page `bibliotheque-autres` (`api_web/biblio_autres.py`) a trois rubriques :
**Poutres** (formulaire de RDM), **Plaques** (plaques rectangulaires sous charge uniforme), **Sections**
(caractéristiques d'une section quelconque, composée à l'écran). Ce ne sont pas des tableaux mais des OUTILS : le cadre
porte un dessin, des données, des résultats et une feuille de calcul (formule générale → valeurs → résultat) qui
s'imprime. La conception, les formules, les références, les limites et l'état construit : `docs/site/BIBLIOTHEQUE_AUTRES.md`.

À l'accueil, la famille « Autres » a désormais sa carte, **haute de deux rangées comme celles du Béton et de l'Acier**
bien que ses modules tiennent sur une rangée (« le rectangle Bibliothèque de même dimension qu'au-dessus […] parce que
le menu Autres sera complété »). Il n'y a donc plus de famille sans bibliothèque : les contrôles de l'accueil qui
posaient une carte d'essai sur « Autres » mesurent maintenant la vraie.

*Révision du 01/12/2026.* Chaque outil a deux vues, en onglets en tête de la barre : **Formulaire** (des fiches lisibles
et imprimables sans rien saisir, chacune à une adresse directe `?rubrique=…&fiche=…`) et **Calculer** (l'outil, inchangé).
Poutres et Plaques s'ouvrent sur le Formulaire, Sections sur son constructeur ; une adresse qui porte des données de calcul
(une ancienne adresse) ouvre « Calculer », et la saisie est gardée d'une vue à l'autre. Une fiche donne ses FORMULES
d'abord (à côté du schéma au PC), le domaine de validité, la convention de signes et la légende repliés dessous (imprimés
en entier), puis l'exemple numérique. « Ouvrir ce cas dans le calculateur » règle le cas d'une fiche ; « Formules de ce
cas » ouvre la fiche du cas calculé. Le détail : `docs/site/BIBLIOTHEQUE_AUTRES.md` § 9.

*Révision du 31/12/2026.* Une fiche n'a plus de bande au bas de l'écran : § 11.

## 3. Correspondance ancien → nouveau

| Aujourd'hui | Demain | Données, calculs, notes |
|---|---|---|
| Données béton · Classes de béton | Bibliothèque Béton armé · 1 Bétons | mêmes sources ; les ε et f_cd en plus |
| Données béton · Aciers d'armature | · 2 Aciers d'armature | mêmes sources ; k, ε_uk, ductilité, treillis en plus |
| Données béton · Tableau des armatures, **Tableau des armatures** (module) | · 3 Sections et masses (tableau + fiche rapide « A_s requis → dispositions ») | `beton/armatures` inchangé ; les notes « repères » existantes s'ouvrent sur l'ancienne page |
| Données béton · Enrobages, **Enrobage** (module) | · 4 Enrobages et feu (tableaux + fiche rapide = le calcul complet de c_nom) | nouveau moteur aux valeurs de la norme (§ 4) ; l'ancien module reste servi avec son moteur de parité Streamlit |
| Données béton · Ancrages (vide) | · 5 Ancrages et recouvrements (calculés) | nouveau moteur ; le format « tableaux du bureau » (`ancrages_recouvrements.json`) reste disponible pour un tableau maison |
| **Catalogue des profilés** | Bibliothèque Acier · Profilés (BIB5 : page `bibliotheque-acier` ; + Nuances, Boulons) | module inchangé, masqué, sa page et ses notes servies ; la bibliothèque lit sa liste et ses formules (une source) ; personnalisés, comparaison, export : seulement dans l'ancienne page |
| Maturité du béton, Taux d'armature, Charges sur plancher, Poutres, Dalles, Prédalles | Calculs · Béton | inchangés |
| Choix de profilé, Cornières, Flambement, Assemblages, Soudures | Calculs · Acier | inchangés |
| Garde-corps, Poutres bois, Rigidité du sol | Calculs · Autres | inchangés |
| — | bouton « Bibliothèque » dans chaque calcul, « Inclure dans la note », fiches dans le PDF | nouveau |

## 4. Les extraits de la NIT 260 (CSTC, mars 2017) comparés au site

Les valeurs ci-dessous sont celles des images transmises ; aucune mise en page de la publication n'est reproduite : les
tableaux du site sont les nôtres, calculés, et citent la source.

**Tableau 20 — c_min,dur selon la classe structurale et l'exposition.** Il est identique au tableau 4.4N de
l'EN 1992-1-1 (sans la colonne X0) : S4 → 15 / 25 / 30 / 35 / 40 / 45 mm pour XC1 / XC2-XC3 / XC4 / XD1-XS1 /
XD2-XS2 / XD3-XS3. Le site (`beton/enrobage/donnees.py`, copie de l'écran Streamlit) écrit **+ 5 mm** en X0 et XC1
de S3 à S6 (écart D4, côté sûr ; S4/XC1 = 20 au lieu de 15). Le tableau 20 donne aussi la **correspondance belge** :
XC1 ↔ EI ; XC2, XC3 ↔ EE1, EE2 ; XC4 ↔ EE3 ; XD1, XS1 ↔ ES2 ; XD2, XS2 ↔ ES1, ES3 ; XD3, XS3 ↔ EE4, ES4. Notes :
XA et EA → la plus grande valeur exigée pour les autres classes ; précontrainte + 10 mm (+ 5 mm sur les cases
astérisquées 10*).

**Tableau 21 — classe structurale.** Départ S4 ; durée d'utilisation de 100 ans : + 2 classes ; classe de résistance
≥ C30/37 (XC1), ≥ C35/45 (XC2-XC3), ≥ C40/50 (XC4, XD1, XD2, XS1), ≥ C45/55 (XD3, XS2, XS3) : − 1 ; élément
assimilable à une dalle (faces d'éléments plans attaquées dans une seule direction, jamais les faces latérales) : − 1 ;
maîtrise particulière de la qualité (préfabrication sous les conditions de la NBN EN 13369 §6) : − 1 ; cumulables.
C'est le tableau 4.3N de l'EC2. **Le site ne le calcule pas** (classe choisie à la main, avec une proposition
par exposition, D3, non conservative sous S4). L'exemple de la NIT (dalle C30/37, XC1/EI, treillis Ø12 : S4 → S2,
c_min,dur = 10, c_min = 12, c_nom = 22 mm) devient un cas de test.

**Tableau 24 — l_bd (B500, bonnes conditions d'adhérence)** et **tableau 25 — l_0 (recouvrement de plus de
50 %)**, Ø 6 à 50 × C20/25 à C50/60. Recalculés par l'EN 1992-1-1 (§8.4.2 : f_bd = 2,25 η1 η2 f_ctd, f_ctd = f_ctk,0,05
/ γ_c, γ_c = 1,5 ; §8.4.3 : l_b,rqd = Ø/4 · σ_sd / f_bd avec σ_sd = f_yd = 500/1,15 ; η2 = (132 − Ø)/100 au-delà
de 32 mm ; §8.7.3 : l_0 = α6 · l_b,rqd, α6 = 1,5 pour plus de 50 % recouvert), ils se retrouvent **à l'arrondi
au centimètre près**. Mesuré le 08/11/2026 par `tests/test_bibliotheque_moteur.py` sur les 154 cases : la case du
moteur (arrondie au cm **supérieur**) s'écarte de la NIT (arrondie au plus près) d'au plus **2 cm jusqu'à Ø 32**
(C35/45 Ø 32 : 1 040 pour 1 020 ; C30/37 Ø 32, l_0 : 1 720 pour 1 740) et de **3 cm (l_bd) à 5 cm (l_0) à Ø 50**
(C30/37 : 2 180 pour 2 210, 3 270 pour 3 320) ; la longueur calculée reste à **1,5 %** de la NIT une fois son arrondi
retiré. La NIT a pris f_ctk,0,05 à sa manière (C30/37 : 2,0 MPa imprimé, là où 0,7 · f_ctm donne 2,03) ; le moteur suit
la relation analytique du tableau 3.1, comme `beton/donnees/ec2.py` ; les coefficients ≈ 47 Ø … ≈ 25 Ø de la NIT sont
ceux de ce calcul. La NIT elle-même note que ses valeurs sont des approximations valables
pour Ø ≤ 32 mm, arrondies au centimètre. Conditions médiocres : × 1,43 (η1 = 0,7) ; réductions : taux de
contrainte, 0,7 pour un ancrage courbe tendu avec c_d > 3 Ø, 0,7 pour une barre transversale soudée ; jamais sous
10 Ø ni 100 mm ; recouvrement jamais sous 15 Ø ni 200 mm ; Ø 40 et 50 recouverts seulement si la section fait plus
d'un mètre ou si l'acier est limité à 80 %. Tout cela devient le moteur de la rubrique 5 et ses tests.

**Normes et éditions** (à confirmer par l'ingénieur sur les textes papier — cette session n'a pas accès au web) :
EN 1992-1-1:2004 + AC:2010 avec l'annexe belge NBN EN 1992-1-1 ANB:2010 (γ_c 1,5, γ_s 1,15, Δc_dev 10 mm, classe
structurale S4 pour 50 ans ; α_cc 0,85 est écrit « ANB à confirmer » dans le code) ; EN 1992-1-2:2004 + ANB pour
le feu ; NBN B 15-001:2018 pour les classes d'environnement belges ; NIT 260 (2017), elle-même fondée sur ces
textes. La seconde génération (EN 1992-1-1:2023) change la méthode d'ancrage (tableaux de l_bd) ; elle n'est pas
encore applicable en Belgique sans son annexe nationale : la bibliothèque le dira dans sa ligne de source.

**Feu.** Le moteur actuel reproduit des valeurs de l'écran Streamlit qui s'écartent de l'EN 1992-1-2 (D1 : poteaux
lus dans la colonne μ_fi = 0,2 et non 0,7 ; D2 : voiles R180/R240), **non conservatives** et signalées en rouge à
l'écran. La bibliothèque prend les valeurs de la norme : les **poutres** (tableau 5.5, avec a_sd = a + 10 mm pour les
barres d'angle d'un lit unique) et les **dalles** (tableau 5.8) sont transcrites, identiques à celles de l'écran
Streamlit ; les **poteaux** (tableau 5.2a) et les **voiles** (tableau 5.4) **ne le sont pas** (`FEU_A_TRANSCRIRE`) :
leurs valeurs à l'écran Streamlit sont douteuses et cette session n'a pas le texte — la rubrique le dit et ne donne
aucune valeur, jusqu'à ce que l'ingénieur transcrive les deux tableaux depuis l'EN 1992-1-2 (μ_fi = 0,7).

**Feu — fait le 10/11/2026 (Lot Q, docs/site/LOT_Q_QUATRE_MODULES.md § 4).** Les tableaux 5.2a (poteaux, méthode A),
5.3 et 5.4 (voiles), 5.5 et 5.6 (poutres), 5.8 et 5.9 (dalles) sont transcrits dans `beton/bibliotheque/feu.py`, leur
SEULE source, recoupés sur deux rapports de sources indépendants (aucune case contredite) ; chaque tableau porte son
état de vérification, que l'écran écrit dessous. `FEU_A_TRANSCRIRE` a disparu : la rubrique donne les poteaux
(R 90, μ_fi = 0,7 : 350/53) et les voiles (REI 180, μ_fi = 0,7, une face : 210/50). Le poteau se lit au tableau 5.2a de
l'EN PAR DÉFAUT (le plus sévère) ou, au choix, par la formule (5.7) avec α_cc = 0,85, avec la mention de l'annexe belge
et la case du tableau en comparaison. Rien n'est interpolé ; une dimension sous le minimum, ou une case vide (R 240 à
μ_fi = 0,7), est « non atteinte par la méthode tabulée ». La rubrique a deux onglets, « Calcul » et « Tableaux » (§ 2.2) ;
les anciens écrans « Enrobage » et « Données béton » (masqués) lisent les mêmes tableaux et renvoient à
« Bibliothèque › Enrobages › Calcul ». Preuves : `tests/test_bibliotheque_moteur.py`, `tests/test_api_web_bibliotheque.py`
(chaque case affichée = le moteur, la case allumée, l'adresse relue), harnais filtre « bibliotheque ».

## 5. Les lots

| Lot | Contenu | Fermeture |
|---|---|---|
| **BIB1** moteur — **fait le 08/11/2026** | `beton/bibliotheque/` : `ancrages.py` (§8.4, §8.7), `enrobage.py` (4.4N, 4.3N, feu aux valeurs de la norme pour poutres et dalles, libellés belges), `aciers.py` (k, ε_uk, ductilité), les ε et f_cd des bétons dans `beton/donnees/ec2.py` | `tests/test_bibliotheque_moteur.py` (114 contrôles) : l'exemple p. 49 de la NIT, les tableaux 24 et 25 à 2 cm (Ø ≤ 32) et 5 cm (Ø 50), le tableau 20, le tableau 21 sur ses extrêmes, les déformations du tableau 3.1 ; 15 mutations ; aucun module existant touché |
| **BIB2** page — **fait le 08/11/2026** | `api_web/biblio_beton.py` (hors du registre des modules : action « consulter » du routeur, `consulter(rubrique, params, hote)`), `construire.page_bibliotheque` (page `bibliotheque-beton`), `css/bibliotheque.css`, `js/bibliotheque.js` : les cinq rubriques, tableau à sélection (chaque case porte les paramètres qu'un clic règle), barre de paramètres, bande de valeur, « Pourquoi ? » en volet, l'adresse qui garde l'état ; trois icônes Lucide ajoutées (book-open, anchor, flame) | `tests/test_api_web_bibliotheque.py` (101 contrôles : valeurs = moteurs, chaque case allume sa case, refus doux, échappement, routeur, page, mutations) ; `verifier_site.js` filtre « bibliotheque » (100 contrôles : 1 440 × 900, 1 180 × 820, 820 × 1 180, 390 × 844 — le tableau se voit d'un coup sur PC et tablette, la case allumée visible, les gestes, l'adresse rouverte) ; captures regardées ; **relecture de l'ingénieur attendue** |
| **BIB3** accueil — **fait le 09/11/2026** | `site/maquettes/construire.py` : `MASQUES` (donnees_beton, armatures, enrobage) ; `construire.py` : la carte « Bibliothèque Béton armé » (`.tile.biblio`, icône livre, rubriques en sous-titre) en tête du bloc Béton, le volet « Modules » (rail du PC, onglet du téléphone) commence par le groupe **Bibliothèques**, les masqués quittent les tuiles, le volet et « Nouvelle note » ; `js/modules.js` les garde avec `masque: true` (pages servies, notes existantes ouvrables, note neuve par l'adresse) ; `css/site.css` `.tile.biblio` | `tests/test_site_web.py` § 4 ter (carte en tête du bloc, rubriques, drapeau `masque`, volet, options, pages masquées toujours écrites) ; `verifier_site.js` accueil (registre visible, masqués absents, carte en tête, volet) et le repli par l'adresse pour un module masqué (`nouvelle()`, `neuve()` — le harnais SUIT : la fenêtre « Nouvelle note » ne les propose plus) ; captures accueil PC et téléphone regardées |
| **BIB4** la poutre — **fait le 09/11/2026** | `api_web/fiches.py` (relecture stricte, gestion, bloc, vues), `routeur` (actions « bibliotheque », « fiches »), `poutre.py` (`bibliotheque_prefill`, `bibliotheque_cibles`, `fiches`, `normaliser`), `biblio_beton._fiche` (texte, phrase, moteur), `ndc_pdf/kit.table` + `styles.justifications` (deux colonnes, suite), `note_poutre`, `construire` (bouton, menu ⋯, panneau = gabarit partagé), `js/biblio.js` (câblage partagé page + panneau), `js/biblio_note.js`, `css` ; dalle et prédalle : au prochain lot (le panneau et le script les attendent) | `tests/test_api_web_fiches.py` (44 contrôles : préremplissage, cibles possibles ou non, utiliser = modifier, fiches ajouter/monter/descendre/retirer, clé absente, 12 fiches abîmées refusées, échappement, PDF lu par pdftotext, brique table, 3 mutations) ; `test_site_web` (203 : bouton, panneau, identifiants, rien ailleurs) ; gel inchangé (239) ; notes garde-corps et soudures inchangées ; harnais « pilote » (panneau prérempli, utiliser, inclure, J1, PDF avec la fiche, .stab, retirer), « formats:poutre » (feuille plein écran au téléphone), « bibliotheque » ; captures regardées |
| **BIB5** acier — **fait la nuit du 09 au 10/11/2026** (révision § 2.3), sauf le bouton des calculs acier | `api_web/biblio_acier.py` (Profilés, Nuances, Boulons ; briques et relecture des paramètres de `biblio_beton`), `routeur.BIBLIOTHEQUES["acier"]`, `construire.BIBLIOTHEQUES["acier"]` (la carte de l'accueil, à gauche du bloc Acier, et le volet « Modules » sans rien recoder), `MASQUES` + `catalogue` (maquettes et site), `js/biblio.js` (une ligne, un en-tête, un bouton de la bande règlent ; une pastille règle le paramètre de son bloc ; un menu `data-garde` reste ouvert ; le tableau garde son défilement dans une rubrique), `css/bibliotheque.css` (le grand tableau qui défile dans son cadre ; et la hauteur de la grille, `flex: 1 1 0` + rangée `minmax(0, 1fr)` : sans elles la page des profilés faisait 6 868 px de haut, la bande hors de l'écran — muet pour le béton dont les tableaux tiennent) | `tests/test_api_web_bibliotheque_acier.py` (121 contrôles depuis la relecture — f_u et f_vw,d disent leur domaine à 40 < t ≤ 80 mm, aucun « < » nu dans un fragment — ; à la livraison 118 : le tableau = celui du module du catalogue cellule par cellule, les nombres = `profiles.json` relu à part, le plus léger, la fiche, chaque ligne / en-tête / pastille, refus doux, recherche échappée, nuances et boulons relus à part et recalculés, f_y de `bibliotheques.json` = `normes.NUANCES` (R2 — depuis le lot A du 16/11/2026 : la rubrique rend exactement `MA.fy` / `MA.fu` de la table unique `acier/materiaux.py`, `bibliotheques.json` n'en porte plus), routeur, page ; 6 mutations) ; `test_site_web` (254 : la carte Acier et ses rubriques, le catalogue masqué, la bibliothèque d'essai passée sur « Autres », le paquet seul rend chaque rubrique de chaque bibliothèque) ; `test_api_web_bibliotheque` (101, la bibliothèque « inconnue » est devenue « bois ») ; harnais « bibliotheque » (203 : l'accueil aux huit formats avec les deux cartes, l'Acier aux quatre formats, ses gestes au PC, au doigt au téléphone, une ancienne note du catalogue rouverte ; mutation de la hauteur : 3 rouges) ; captures regardées |

| **HD4** hourdis — **fait le 11/11/2026** (demande de l'ingénieur, guide Ergon 2018) | la rubrique 6 (§ 2.2) : `api_web/biblio_hourdis.py` (deux vues, sélection par le lecteur), `api_web/dessin_biblio_hourdis.py` (coupe cotée), `biblio_beton.RUBRIQUES` + `_groupe` (brique de la barre partagée, reprise par les enrobages), `css/bibliotheque.css` (bloc « Hourdis » : coupe et caractéristiques à gauche, tableau à droite au PC et à la tablette paysage, empilés au-dessous de 1 000 px, la coupe qui défile sous 700 px), icône `building-2` | `tests/test_api_web_bibliotheque_hourdis.py` (100 contrôles : chaque case = le catalogue, la coupe, la sélection ★, la Gamme, les paramètres, la fiche, mutations — dont les conditions du fabricant lues dans le catalogue) ; `test_site_web` (six rubriques, la carte d'accueil — le harnais SUIT) ; harnais « bibliotheque » (263 : la rubrique aux quatre formats, le cadre ne défile pas au PC et à la tablette — rougi d'abord à la tablette, d'où la disposition en deux colonnes) ; captures regardées |

Ordre : BIB1 → BIB2 → BIB3 (court, pour que la bibliothèque se trouve) → BIB4 → BIB5, puis les autres modules de
calcul reçoivent le bouton à mesure qu'ils passent sur l'établi de référence (lots M).

## 6. Ce que l'ingénieur tranche

1. **Les écarts de l'écran Streamlit** (D1 à D4) ne passent pas dans la bibliothèque : elle suit la norme et la
   NIT 260. L'ancien module Enrobage reste servi tel quel, masqué, jusqu'à ce que la bibliothèque soit validée ; il
   sera alors retiré avec son moteur de parité (une seule vérité, R2).
2. **L'entrée bibliothèque dans le bloc de sa famille** (carte distincte) plutôt qu'une section « Bibliothèques »
   séparée en bas de page — les deux se font ; la première garde la bibliothèque à côté de ses calculs.
3. **Les anciennes pages** (Données béton, Tableau des armatures, Enrobage) restent servies pour les notes existantes
   jusqu'au retrait ; aucune note n'est convertie.
4. **α_cc** (0,85 ou 1,0 pour f_cd) et **γ_s du bureau** (1,5, à côté du 1,15 de l'EC2) : la bibliothèque montre les
   deux lectures, nommées ; le calcul des modules ne change pas.

## 7. Audit du 28/11/2026 (lot « petits béton A »)

Un audit indépendant, revu par un vérificateur adverse, a relevé onze constats dans Taux d'armature, Tableau des
armatures, Données béton et les Bibliothèques Béton armé et Autres. Chaque correction est figée par
`tests/test_audit_petits_beton_a.py` (43 contrôles, une section par identifiant, l'ancien et le nouveau résultat dans
l'intitulé) ; chacune a été retirée une à une sur le fichier et rend des contrôles rouges (13 essais, 13 rouges).

### 7.1 Ce qui a été corrigé

| Id | Où | Avant → après (cas chiffré) | Détail |
|---|---|---|---|
| PBA-01 | `rdm/sections.py` | polygone croisé (16,−68)(−14,−21)(45,99)(90,9)(−11,−46) : « A = 63,95 cm² » sans message (la matière dessinée vaut 67,48 cm²) → refusé « le polygone se recoupe (côtés 1 et 4) » ; sommet 2 du polygone par défaut monté à z = 100 : « ValueError : math domain error » → l'élément écarté, dit | `BIBLIOTHEQUE_AUTRES.md` § 8.7 |
| PBA-02 | `api_web/biblio_poutres.py` | console L = 2 m, f = 12,70 mm : « L/315 » (L/f vaut 157) → « 2L/315 » ; l'avertissement « L/100 » d'une console → « 2L/100 » | `BIBLIOTHEQUE_AUTRES.md` § 8.7 |
| PBA-05 | `beton/armatures/moteur.py` | nappe Ø12 à 16,7 cm libre : nommée « 16,7 » comme la colonne 100/6, le sélecteur retenait la colonne (678,58 au lieu de 677,23 mm²/m) → « 16,70 », l'espacement libre gardé | `docs/beton/ARMATURES_MOTEUR.md` § 9 |
| PBA-06 | `api_web/biblio_beton.py` (Ancrages) | extrait l_0 Ø20 C25/30, autres conditions, ρ1 = 50 % : titre sans ρ1, « Contrôle : NIT 260 … bonnes conditions » imprimé dessous, source EN deux fois → titre « …, ρ_1 50 % (α_6 = 1,41), … », la ligne de contrôle seulement pour B500 en bonnes conditions (l_bd, ou l_0 à ρ1 > 50 % : α6 = 1,5, le tableau 25 de la NIT), la source une fois | ci-dessous |
| PBA-07 | `api_web/biblio_beton.Lecture` | Sections n = « 2,5 » : 2Ø12 sans message (arrondi bancaire de Python) → 3, « arrondi à 3 : un nombre entier est attendu » ; « 2,6 » → 3 et le message | ci-dessous |
| PBA-08 | `api_web/commun.lire_nombre`, `Lecture.nombre` et `.choix`, `beton/bibliotheque/ancrages._nombre` | « 1_0 » lu 10 (les tirets bas de `float()`) → illisible, refusé ; Taux d'armature b = « 1_0 » : 10 cm → « Saisie refusée », l'état intact | `docs/beton/TAUX_ARMATURE_MOTEUR.md` § 8 |
| PBA-11 | `api_web/routeur.consulter` | rubrique `["a"]` : « TypeError : unhashable type: 'list' » → la rubrique par défaut, « rubrique … inconnue » ; bibliothèque `["beton"]` → « bibliothèque inconnue » | ci-dessous |

**PBA-06.** La NIT 260 (tableaux 24 et 25) ne contrôle que B500 en bonnes conditions d'adhérence, et son l_0 est celui
de plus de 50 % de barres recouvertes (α6 = 1,5). Sous un autre tableau, la ligne « Contrôle : » laissait croire à un
recoupement qui n'existe pas ; elle quitte alors la liste des sources (écran, « Pourquoi ? », fiche, note). Le titre de
l'extrait dit ρ1 et α6 parce que ses cases en dépendent (C25/30 Ø20 : 1 153,1 × 1,414 = 1 630,8 → 1 640 mm, et non
1 730 avec α6 = 1,5). L'extrait ne porte plus sa propre source : la liste des sources l'imprime une fois. *Même motif,
non corrigé (hors constat)* : la rubrique Bétons passe aussi `EC.SOURCE_BETON` à l'extrait et à la liste des sources.

**PBA-07.** Un champ entier (nombre de barres, de charges, de sommets) arrondit au plus proche, la moitié vers le haut,
et le message le dit — comme le Tableau des armatures qui, lui, refuse un nombre non entier. Effet : n = 2,5 donne
désormais 3 barres (2 avant) ; aucun autre arrondi ne change.

**PBA-11.** La garde est au routeur (un seul lieu, les trois bibliothèques) : une rubrique qui n'est pas un texte est lue
comme un nom inconnu ; une bibliothèque qui n'est pas un texte est refusée avec le message ordinaire.

### 7.2 Audit du 28/11/2026 — choix à trancher par le bureau

Ces constats ne sont PAS codés : ils demandent une valeur nationale ou une méthode du bureau.

**PBA-03 — α_cc par défaut de la rubrique Bétons (1,0) contre 0,85 « de l'annexe belge » ailleurs.** Mesuré : la
rubrique s'ouvre sur α_cc = 1,0 (`ALPHAS_CC`, `EC.ALPHA_CC_RECOMMANDE`), C30/37 → f_cd = 20,0 MPa, et c'est cette fiche
que « Inclure dans la note » copie ; avec 0,85 : 17,0 MPa (rapport 1,176 sur toutes les classes : C20/25 13,33 / 11,33 ;
C40/50 26,67 / 22,67 ; C50/60 33,33 / 28,33 MPa). Dans la même bibliothèque, `beton/bibliotheque/feu.py`
(`ALPHA_CC = 0.85`) l'appelle « α_cc de l'annexe belge », alors que `beton/donnees/ec2.py` écrit « ANB à confirmer » :
deux statuts pour un même paramètre national (R2). Aucun module de calcul ne lit ce f_cd (la poutre prend sa propre
méthode ; le plancher et le pied de poteau ont chacun leur défaut, 1,0 et 0,85 — hors de ce lot). **À décider** : relire
la valeur de la NBN EN 1992-1-1 ANB §3.1.6(1)P ; si elle est 0,85, une constante nommée unique dans `ec2.py`, lue par
`feu.py` et par la rubrique, ouverte sur cette valeur (1,0 nommé « recommandé EN, hors ANB ») — la fiche par défaut
passe alors de 20,0 à 17,0 MPa ; si elle est 1,0, retirer « de l'annexe belge » de `feu.py` et revoir la formule (5.7).

**PBA-04 — f_ctk,0,05 des ancrages : la relation 0,7·f_ctm plutôt que la valeur imprimée du tableau 3.1.** Mesuré sur
les 154 cases des tableaux 24 et 25 de la NIT 260 (transcrits dans `tests/test_bibliotheque_moteur.py`) : 23 cases plus
courtes que la NIT (10 en C20/25, 13 en C30/37), de 10 à 50 mm, 91 plus longues, 40 égales ; pire cas C30/37 Ø50
l_0 = 3 270 mm pour 3 320 (−1,5 %) ; C30/37 Ø32 l_0 = 1 720 pour 1 740 ; C20/25 Ø32 l_bd = 1 500 pour 1 510. Le choix
est écrit (§ 4, en-tête de `ancrages.py`) et dans la tolérance du test. L'option « min(0,7·f_ctm ; valeur imprimée) »
supprime toute case plus courte mais allonge jusqu'à 130 mm et fait sortir 17 cases (C20/25, C35/45) de la tolérance
actuelle (mesure du vérificateur, non rejouée ici). Elle passerait aussi aux barres de couture des prédalles
(`beton/predalle/joint.longueur`). **À décider** : garder la relation (et l'écrire dans « Pourquoi ? » avec l'écart à la
NIT, figé par un test qui compte les cases plus courtes), ou prendre le minimum et revoir la tolérance du test NIT.

**PBA-09 — Taux d'armature ← Poutres BA : renforts arrêtés au ras des sections.** Choix de la conversion, écrit
dans `docs/beton/TAUX_ARMATURE_MOTEUR.md` § 8 avec son effet mesuré.

### 7.3 Incertains et écartés

- Incertains : aucun.
- PBA-10 (espace ordinaire comme séparateur des milliers dans `section_txt`) : écarté — la ligne porte déjà l'espace
  fine insécable U+202F (octets 342 200 257), comme le reste de l'écran.

## 8. Lot DH, étape 4 (P11) — les décisions du bureau du 19/12/2026

- **La désignation affichée** (K4.7) : Acier · Profils (tableau, aperçu, fiche, « le plus léger ») par
  `designation.ecrite`.
- **Les mots de l'écran** (K2.6) : les chemins de fichiers sortent des sources des rubriques (« — acier/materiaux.py »,
  « acier/soudures/criteres.py », « acier/resistances.py », « acier/flambement/normes.py », « acier/bibliotheques.py »,
  « acier/boulonnerie.py ») ; « la borne des modules Flambement et Barres » → « la borne du flambement et du choix de
  profilé » ; « modules Garde-corps et Cornière » → « le garde-corps et la cornière » ; « modules Poutre, Dalle,
  Prédalle » → « poutre, dalle, prédalle » ; « (module Assemblages) » ôté. Garde : tests/test_reperes_ecrans.py, qui lit
  chaque rubrique telle qu'elle s'ouvre ; la rubrique Béton · hourdis est à P10 (hors de son périmètre, nommée). Le
  regard sur les captures a trouvé ce que le motif du juge commun (« x/y.py ») ne voit pas, ôté de même : « acier/donnees/
  bibliotheques.json » (sources des nuances et des boulons, cotes d'un boulon), « — bibliotheques.json » (règle de β_w),
  « acier/resistances.Fv_Rd » (règle de F_v,Rd), « acier/donnees/profiles.json » (sources et fiche d'un profilé),
  « rdm/section_controle » (titre de l'annexe A3 de la note de la Section quelconque) ; la garde a désormais ses deux
  motifs propres (un chemin du dépôt de toute extension, un chemin d'un module du dépôt).

## 9. Audit du 23/12/2026 — les enrobages (corrigé le 24/12/2026)

Trois défauts du même calcul, tous trois venus d'une barre prise pour une autre. Preuves : `tests/test_audit2_enrobages.py`
(le recalcul à la main est dans son en-tête ; chaque correction retirée le fait rougir).

**L'adhérence se compte au nu de l'armature la plus extérieure (BETO-08, BETO-10, SECT-07).** L'enrobage se mesure à
l'armature la plus proche du parement, étrier compris (EN 1992-1-1 §4.4.1.1(1)P), et chaque armature demande au moins son
Ø (§4.4.1.2(3), tableau 4.2). La bibliothèque prenait le Ø de la barre principale devant l'étrier : jusqu'à 16 mm de trop
sous un petit étrier, et trop peu quand l'étrier ou la nappe extérieure est plus gros que la barre. Règle : **c_min,b =
max(Ø_ext ; Ø − Ø_ext)**, + 5 mm si d_g > 32 mm — celle que le module Poutres applique déjà ; Ø_ext = 0 (le défaut d'une
dalle ou d'un voile) ne change aucun nombre.

| Situation (Δc_dev 10) | avant | après |
|---|---|---|
| poutre XC1 C25/30, Ø25, étrier 8 | 35 | **27 mm** (la poutre, qui reçoit la valeur, accepte 27 et refuse 26) |
| poteau XC1, Ø32, étrier 10 ; poutre XC3, Ø32, étrier 10 | 42 ; 42 | **32 ; 35** |
| dalle XC1 C25/30, Ø10 et nappe 16 ; Ø12 et nappe 20 | 20 ; 22 | **26 ; 30** |
| voile XC1 C25/30, Ø12 et nappe 16 ; Ø16 et nappe 20 | 25 ; 26 | **26 ; 30** |
| poutre X0, Ø10, étrier 12 | 20 | **22** |

Reste, du côté sûr : au-delà de d_g = 32 mm, sous un étrier de Ø 6 ou 8 et quand rien d'autre ne gouverne, le module Poutres
demande encore 2 à 4 mm de plus que la bibliothèque (il majore aussi son plancher de 10 mm).

**Une dalle dont les deux nappes portent se lit au feu à l'axe du lit INFÉRIEUR (SECT-09).** Deux directions
(EN 1992-1-2 §5.7.2(2)) et plancher-dalle (§5.7.4, tableau 5.9) : a est la distance à l'axe des armatures du lit
inférieur, la nappe extérieure déclarée. La bibliothèque la lisait sur la nappe de derrière : le lit inférieur restait
(Ø + Ø_ext)/2 trop près du feu, la durée dite « atteinte ». Règle : **c_nom,feu = a − Ø_ext/2**, et la distance obtenue
comparée à a est c_nom + Ø_ext/2 (feuille de calcul, dessin, fiche). Une **dalle continue** porte dans une ou deux
directions (§5.7.3(1)) et la rubrique ne demande pas laquelle : le lit inférieur, du côté sûr, et la règle le dit. Une
dalle à **une** direction (la nappe extérieure est la répartition), un voile, une poutre et un poteau ne changent pas.

| Dalle C30/37, XC1, deux nappes de même Ø | avant (durée que donnait le lit inférieur) | après |
|---|---|---|
| plancher-dalle h 250, Ø12, REI 120 | 22 mm (REI 90) | **29 mm** |
| plancher-dalle h 300, Ø16, REI 180 | 26 (REI 90) | **37** |
| deux directions, 1,5 < l_y/l_x ≤ 2, h 200, Ø10, REI 180 | 25 (REI 120) | **35** |
| deux directions, l_y/l_x ≤ 1,5, h 220, Ø12, REI 240 | 22 (REI 120) | **34** |
| dalle continue h 200, Ø10, REI 180 | 20 (REI 120) | **25** |

**Le panneau d'une poutre au feu (BETO-09)** : § 2.4. La plus grosse barre de la poutre et son plus gros étrier fixaient
l'enrobage de toutes ses sections. Poutre b 300, R 120, A 2Ø25 / étrier 12 et B 2Ø12 / étrier 8 : avant 40,5 mm, le lit de
B à 54,5 mm du parement pour 65 exigés ; après **51 mm**. A Ø20 et B Ø12, étriers 8, R 90 : 32 → **36** ; une section,
Ø12 en bas et Ø25 en haut, R 90 : 35 → **36**. Sur 133 poutres tirées au sort, 64 avaient un lit trop près du parement ;
plus aucune.

**Un détour par un autre type d'élément (R-beton-01, relecture du 24/12/2026).** La rubrique ne relit que les paramètres de
l'élément choisi : regarder une dalle faisait oublier l'étrier et la largeur de la poutre, et le Ø ou le béton tapés pour la
dalle lui restaient au retour. Le panneau recollait alors le premier étrier de la note à un Ø venu d'ailleurs, sans un mot.
Règle : chaque élément garde les siens (`biblio_enrobages.PROPRES` : barres, étrier ou nappe, dimension, lecture de son
tableau ; dans le panneau d'une note, son béton et son granulat), portés par le paramètre `memoire` — jamais dans l'adresse ni
dans la fiche. À sa première visite, un élément part de ce qui est à l'écran. Même oubli, même règle dans un élément : passer un
poteau de la formule (5.7) au tableau et revenir remettait l_0,fi à 3 m, le nombre de barres à 4 et h à b ; décocher « porteur »
remettait un voile à une face exposée. Des valeurs que la formule refuse, elles, ne reviennent pas avec elle.

| Avant le détour | au retour, avant | au retour, après |
|---|---|---|
| la poutre ci-dessus (51 mm), « Dalle » | 47 mm | **51** |
| la même, « Poteau », un côté de 500 tapé | 36 | **51** |
| la même, étrier 6 tapé à la main (53 mm), « Dalle » | 47 | **53** |
| poutre C25/30, XC1, Ø12, étrier 8 (25 mm), « Voile », C50/60 tapé | 20 | **25** |
| page seule : plancher-dalle, nappes 12 et 12, REI 120 (29 mm), « Voile » | 22 | **29** |
| page seule : voile à deux faces exposées, REI 180 (45 mm), « Poutre » | 40 | **45** |
| page seule : poteau 350, Ø20, étrier 8, R 120, formule (5.7), μ_fi 0,5, l_0,fi 5 m (42 mm), « Tableau 5.2a » | 30 | **42** |

**Le granulat de la poutre (R-beton-02, relecture du 24/12/2026).** La bibliothèque calculait avec 20 mm, quel que fût le d_g réglé
dans la poutre : au-delà de 32 mm, il manquait les 5 mm du tableau 4.2, et la poutre refusait la valeur qu'on venait d'y
écrire. Poutre b 300, 2Ø25, étrier 8, XC1, d_g 40 : 27 → **32 mm**. Un d_g décimal y est lu au millimètre au-dessus (31,5 → 32,
sans majoration ; 32,5 → 33, avec). Même oubli pour le γ_s de la poutre : la rubrique « Aciers » s'ouvrait à 1,15, f_yd = 434,8 MPa,
à côté d'une note calculée à 1,5, 333,3 ; elle prend celui de la poutre, et le dit quand elle ne l'a pas (1,6).

**La fiche écrit ses calculs (R-beton-03, relecture du 24/12/2026).** Dans la note et sous « Pourquoi ? », une ligne n'a que sa règle :
c_min,b y donnait 17 mm sans dire « 25 − 8 ». La règle commence désormais par le calcul — « max(Ø_étrier ; Ø − Ø_étrier) = max(8 ;
25 − 8) = 17 mm, au nu de l'armature la plus extérieure » —, de même pour c_nom,feu (« a_sd − Ø/2 − Ø_étrier = 65 − 6 − 8 = 51 mm »)
et pour les termes de la formule (5.7) d'un poteau, qui n'avaient que leur référence.

## 10. Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **La règle et les sources d'une valeur** (« calculée · α_cc · f_ck / γ_c ») portent les indices de leurs symboles (`commun.phrase`) ; un
  coefficient entier garde sa décimale (« α_1 = 1,0 ») ; plus de chemin de fichier, de module ni d'écran d'origine dans les aides.
- **Les refus** des calculateurs (poutres, plaques, sections) répètent la saisie telle que tapée, avec la virgule et le signe « − ».
- **Un champ des bibliothèques montre la valeur gardée**, par l'écrivain des champs du site (`commun.valeur_champ`) : « 1 250 mm », « 6,005 m »
  (avant : « 1250 », et « 6,01 » pour 6,005 : deux décimales au plus). Les textes de la même page l'écrivent de même : « F_v,Ed / F_v,Rd = 1 250 /
  326,80 », « 1 000 ≤ I_y ≤ 20 000,5 cm⁴ », « M_Ed = 1 250 kN·m », « b = 1 250 mm », L, q, E et I des poutres et des plaques.
- **Un message nomme le champ**, pas la clé de l'adresse : « « A_s requis » ramené dans 0 à 1 000 000 » (avant : « « As_req » ramené dans 0 à 1000000 ») —
  `biblio_beton.NOMS_PARAMETRES`.
- Les avertissements du feu (« μ_fi = N_Ed,fi / N_Rd », « M_0Ed,fi / N_0Ed,fi ≤ e_max », « A_s < 0,04·A_c ») ont leurs indices, dans la bande et dans la
  fenêtre « Pourquoi ? » ; la flèche d'une travée dit « L = L₂ = 2,00 m ».

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 11. Révision du 31/12/2026 — au-dessus d'un tableau, seulement ce qui en ouvre un autre

**La demande du propriétaire** : « parfois on a les tableaux et au-dessus on a plein d'options qui ne servent pas à
grand-chose, parce que quand on clique sur une case, on a déjà toutes les valeurs ».

**La règle, la même pour toutes les rubriques.**

1. Au-dessus d'un tableau, il ne reste que ce qui ouvre un AUTRE tableau (un onglet, l'élément d'un tableau au feu) et
   ce qui CHERCHE dedans (une section demandée, un effort, un nom).
2. Un réglage qui ne change que la valeur d'une case quitte la barre : la fiche de la case choisie (la bande sous le
   tableau, ou la fiche à côté) donne la valeur dans TOUS les cas, et un clic sur un cas le choisit — le tableau suit.
3. Le tableau dit dans quel cas il est écrit : une courte légende au bout de la barre (« f_cd : α_cc = 1,0 · γ_c = 1,5 »),
   sauf si une ligne sous le tableau le dit déjà.
4. Une aide se lit sous le tableau, jamais au-dessus. Un groupe de champs ne porte pas de nom quand les champs le disent.

| Rubrique | Reste au-dessus | Se lit et se choisit dans la fiche de la case | Retiré |
|---|---|---|---|
| Béton · Bétons | EN 1992-1-1 / Méthode du bureau | f_cd pour α_cc 1,0 et 0,85 × γ_c 1,5 et 1,2 | — |
| Béton · Aciers | Nuances / Treillis soudés | f_yd et ε_yd pour γ_s 1,15 et 1,5 | — |
| Béton · Sections | Barres / Par mètre ; A_s requis | — ; un autre nombre, un autre espacement se tapent dans la dernière colonne du tableau | — |
| Béton · Enrobages, « Calcul » | les deux onglets | la saisie est dans le cadre, au-dessus du dessin ; les hypothèses y restent repliées | la phrase qui rappelait l'absence d'exigence au feu |
| Béton · Enrobages, « Tableaux » | l'onglet, la vue ; au feu, l'élément et ce qui choisit le tableau | — | — |
| Béton · Ancrages | l_bd / l_0 ; « Options » (nuance, sollicitation, forme, c_d, σ_sd / f_yd, pression, barre soudée) | les dix longueurs : l_bd et l_0 à 25, 33, 50 et plus de 50 %, en bonnes et en autres conditions | — |
| Béton · Hourdis | la vue, le profil, M_Ed, V_Ed, la couche collaborante | par élément et par mètre : M_Rd, V_Rd,c, M_Rd avec couche | — |
| Acier · Profilés | la recherche et le nombre de profilés ; les familles | — ; un clic sur un en-tête trie | les séries courantes, les trois filtres, le choix des colonnes et du nombre de lignes, « le plus léger » |
| Acier · Nuances | rien | — ; l'aide est sous le tableau | — |
| Acier · Boulons | Classiques / Précontraints ; Résistances / Dimensions | le plan de cisaillement, dans le filetage ou dans la tige | la vue « Classes » (f_yb, f_ub, α_v sont dans la fiche), la bande du bas |
| Acier · Barres | les trois familles | le filetage d'une tige, la nuance d'un fer | la recherche (chaque tableau se voit entier), la bande du bas |
| Autres · les trois outils | Formulaire / Calculer ; les données du calcul | — | les noms de groupes répétés ; la bande des fiches (l'exemple et trois boutons déjà en haut), l'adresse écrite |

**Les colonnes d'un profilé** sont fixes : h, b, t_w, t_f, m, A, A_vz, I_y, W_el,y, W_pl,y — ce qu'une prise de section
demande d'abord ; toutes les autres propriétés sont dans sa fiche, à côté. Le tableau tient en largeur aux quatre formats ;
au bout de deux cents lignes, une dernière ligne montre les autres. Les filtres par bornes et les 39 colonnes restent
dans le module « Catalogue des profilés », masqué de l'accueil : son adresse et ses notes ne changent pas.

**Les adresses d'avant se relisent.** Un paramètre dont la commande est partie garde son effet quand il change une valeur
(`alpha_cc`, `gamma_s`, `conditions`, `plan`, `filetage`, `nuance`…). Les anciens filtres d'un profilé (`f1`, `min1`…)
ne s'appliquent plus : l'écran dit que la liste est entière, et l'adresse s'en débarrasse, comme du choix des colonnes et
des séries courantes. `vue=classes` d'un boulon ouvre les résistances.

**Une feuille qui défile de côté** garde sa première colonne en place ; la dernière ne l'est plus : posée sur les
autres, elle cachait ce qu'on cherchait. Le bord s'estompe du côté de la suite, quel que soit le cadre qui défile ; les
hourdis, eux, tiennent en largeur au téléphone. Un calcul qui s'ouvre ne défile plus de lui-même jusqu'à son résultat : au
téléphone, il cachait la saisie.

**Mesuré au navigateur** (1 440 × 900, 1 180 × 820, 820 × 1 180, 390 × 844) : la barre des profilés passe à 60, 107, 107
et 86 px ; les nuances n'en ont plus. Preuves : les suites `tests/test_api_web_bibliotheque*.py` et
`site/web/verifier_site.js` (filtres « bibliotheque » et « bibliotheque_autres »), qui lisent à chaque format ce que la
barre porte, les cas de la fiche, et que rien n'y dépasse.
