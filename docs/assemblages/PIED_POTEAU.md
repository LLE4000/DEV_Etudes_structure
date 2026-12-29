# Pied de poteau sur béton — module `acier/assemblages/pied_poteau/platine_beton`

*Lot A (31/10/2026) : le MOTEUR. Il applique la méthode de l'étude
`PIED_POTEAU_ETUDE.md`. Lot B (31/10/2026) : l'ÉCRAN, les dessins, la note
de deux pages et l'intégration au projet d'assemblages — section 6. Lot C :
validation sur exemples publiés, CHS, tiges post-installées. **Lot D
(31/10/2026) : le CALCUL MANUEL de la platine est devenu le mode par défaut
du module** (boulons posés librement, éléments soudés, raidisseurs,
épaisseur requise lue comme sur une note à la main) — `PLATINE_MANUELLE.md` ;
la vérification complète décrite ici reste disponible pour une disposition
régulière (section 9).*

## 1 · Ce que le moteur calcule

Entrée (`entrees.py`) : poteau (I/H de la base de profilés, ou RHS/SHS par ses
dimensions), platine bp × lp × tp centrée, tiges en grille (2 files × 2 à 4
rangées, entraxes wx, wy), tige (diamètre, classe, tête ou crosse, hef, dh),
béton (classe, fissuré, αcc), massif bc × lc × hc centré, mortier (tg, fg),
cordons (a), efforts N (compression > 0), Mx (comprime y > 0), My (comprime
x > 0), Vx, Vy, T, hauteur du poteau et contreventement (classification),
coefficients partiels.

| Étape | Module | Modèle | Référence |
|---|---|---|---|
| fjd, bande c, aire efficace | `composants.beton_comprime`, `c_bande`, `geometrie.aire_efficace` | Ac0 = platine, Ac1 concentrique limitée par le massif, 3·Ac0 et la hauteur (2:1) ; union exacte de rectangles | EN 1993-1-8 §6.2.5 (6.4)–(6.6) ; EN 1992-1-1 §6.7 (6.63) |
| Répartition | `equilibre.elastique` | platine rigide, lit sans traction sur Aeff (kc = E·k13/(beff·leff)), tiges tendues (kb = E·As/Lb par tige, 0,8 fois avec effet de levier : la moitié de E·k16, section 11.2), minimum d'une énergie convexe (Newton, section 11.9) + intégrales de Green | EN 1992-4 section 6 ; EN 1993-1-8 §6.3.4 |
| Résistance, niveau 1 | `equilibre.capacite_niveau1` | résultante au centre de la bande comprimée, tiges opposées linéaires plafonnées ; arrachement au-delà : tiges des deux côtés tendues (section 11.10) ; interaction linéaire des deux axes | EN 1993-1-8 §6.2.8.3 (Table 6.7) ; convexité |
| Résistance, niveau 2 | `equilibre.domaine`, `capacite_direction` | bloc fjd, tiges du côté tendu à leur résistance (champ extrémal → frontière convexe), balayage de l'axe neutre | théorème statique — **modèle d'ingénieur** |
| Platine comprimée | moteur, `pc` | moment élastique du débord sous la répartition réelle, ≤ tp²·fy/(6·γM0) | §6.2.5 (élastique par construction) |
| Platine tendue | `composants.tstub_rangee` | longueurs efficaces par tige (convention demi-longueur des tableaux), modes 1-2-3, Lb* | §6.2.4, Tableau 6.2, 6.4, 6.6 |
| Platine tendue, tiges de coin ou plusieurs rangées | moteur, `sections_au_nu` ; `composants.section_au_nu` | section au nu de chaque face au-delà de laquelle une tige de coin ou plusieurs rangées tirent (section 11.1) : ΣT·m ≤ 0,25·b·tp²·fy/γM0, b = min(platine ; L + 2·m) | équilibre ; §6.2.4 (Mpl) — modèle d'ingénieur |
| Tiges acier | `tige_traction_EC3`, `tige_traction_EN1992_4`, `tige_cisaillement_*` | min(EC3, EN 1992-4) ; cisaillement EC3 avec frottement (Cf,d·N), EN 1992-4 sans, bras de levier si tg > d/2 ou fg < 30 | Tableau 3.4, §6.2.2 ; EN 1992-4 §7.2.1.3, §7.2.2.3 |
| Tiges béton | `cone_beton`, `groupes_ancrages`, `arrachement_tete`, `adherence_crosse`, `bord_beton`, `pryout` | tiges coulées en place (k1 = 7,7/11 ; k2 = 7,5/10,5 ; k9 = 1,7/2,4 ; k8) ; ψM,N = 1 ; un groupe : des tiges dont les cônes se touchent (section 11.3) | EN 1992-4 §7.2.1, §7.2.2, §7.2.3 ; EN 1993-1-8 §6.2.6.12 |
| Poteau | `inertie_wpl` | aile/paroi comprimée Fc,fc,Rd = Mc,Rd/(h − tf) contre l'effort de la bande | §6.2.6.7 par analogie |
| Cordons | `cordons` | groupe « en ligne », point le plus sollicité, σ⊥ = τ⊥ = σn/√2 | §4.5.3.2 |
| Rigidité | `rigidite` | Sj,ini = E·z²/Σ(1/ki), seuil 30 (ou 48) E·Ic/Lc | §6.3.4, §5.2.2.5 |

Verdict : toutes les vérifications actives hors « information » (`fc2`,
`bet`) et hors minimum de détail (`wa`) ; géométrie valide ; pinces du
Tableau 3.3. Les vérifications de nature `INT` (niveau 2, tiges de coin ou
latérales) portent la mention « modèle d'ingénieur ».

## 2 · Position des tiges et tronçon en T

| Classe | Où | Modèle | Nature |
|---|---|---|---|
| `ext` | au-delà d'une paroi, dans sa largeur | motifs du Tableau 6.6 par tige (la somme sur deux tiges redonne la rangée) | EC |
| `coin` | au-delà de l'aile et de son about | mêmes motifs, plafond 0,25·b par tige (demi-aile disponible) ; et la section de la platine au nu des DEUX faces de l'angle (section 11) | INT, alerte |
| `lat` | au-delà de l'about, entre les niveaux d'aile | appui réduit : plafond (tf + 4m)/2 | INT, alerte |
| `int` | entre les ailes, contre l'âme | Tableau 6.4 non raidi (conservatif) | EC, alerte |

Sans effet de levier si Lb > Lb* (Lb = 8d + tg + tp + 0,6d), et toujours au
périmètre « EC3 + EC2-4 » (section 11.4). La résistance
par tige est celle de sa rangée divisée par le nombre de tiges ; une tige du
milieu n'y compte que la moitié de chaque entraxe (section 11.11) ; la demande
est l'effort élastique de la tige.

## 3 · Ce qui est volontairement conservatif

- Ac0 = platine pour √(Ac1/Ac0) ; ψM,N = 1 ; η1 = 0,7 pour l'adhérence ; la
  crosse n'est pas comptée ; rupture de bord calculée pour la résultante de
  cisaillement sur le bord le plus défavorable (trous normaux : rangée
  voisine seule) ; cordons supposés transmettre aussi la compression ; aile
  comprimée vérifiée avec tout l'effort de sa bande.
- Niveau 1 : le modèle de la Table 6.7 ne compte que la bande de la paroi
  comprimée ; au-delà de N = 2·FC,Rd il ne s'applique plus (alerte), le
  niveau 2 renseigne.
- Niveau 2 : l'étude envisageait une répartition linéaire des tiges ; le lot
  A retient le champ extrémal (tiges tendues à leur résistance), seul à
  tracer la frontière convexe du domaine — c'est le niveau 1, conservatif,
  qui porte la prudence vis-à-vis des modes fragiles du béton d'ancrage, et
  les efforts d'ancrage sont toujours ceux de la répartition élastique.

## 4 · Validation (état au lot A)

- le banc (`tests/bancs_assemblages/platine_beton.py`, depuis le 29/12/2026) : VAL-A — chaque composant recalculé à
  la main sur le cas
  par défaut ; VAL-B — répartition élastique du script autonome de l'étude
  (massif large). **Aucun exemple publié rejoué** : MSB Part 5 (pied
  articulé) et SCI P398 (pied encastré) au lot B, document sous les yeux.
- `tests/test_pied_poteau_moteur.py` : géométrie exacte, équilibre
  (résidus, compression pure, soulèvement), convexité du domaine et
  niveau 1 ≤ niveau 2 (cas tirés au sort), composants à la main,
  configurations (RHS six tiges, int, géométries invalides), benchmark, temps.
- Lot C (section 8) : les exemples publiés restent **à compléter** (documents
  inaccessibles depuis l'environnement) ; à leur place, une validation
  croisée indépendante du moteur (grille de ressorts + programme linéaire,
  rapport daté) ; tiges post-installées (valeurs d'une ETA) ; les coins et le
  biaxial par éléments finis restent hors outil, le niveau 1 garde le verdict.

## 5 · Résultat sur l'exemple du bureau

HEA 300, platine 500 × 500 × 25 S355, 4 × M24 8.8 en coin (400 × 400),
C30/37 fissuré, massif 900 × 900 × 600, N = 300 kN, Mx = 50, My = 30 kNm,
Vy = 40 kN : fjd = 20,4 MPa, c = 59 mm, une seule tige tendue (43 kN),
p_max = 11,7 MPa, niveau 1 = 0,53, niveau 2 = 0,38 — mais **le massif de
900 mm fait gouverner le bord (EN 1992-4, 0,75) et l'interaction béton
(1,08)** : non vérifié ; avec un massif de 1 400 mm, vérifié. C'est le
résultat annoncé par l'étude : ce sont le béton d'ancrage et la longueur
efficace des coins qui décident, pas EC3-1-8. *(Depuis la correction de la
raideur des tiges, 24/12/2026, section 11.2 : deux tiges tendues, 30,3 et
1,6 kN, p_max = 13,4 MPa, interaction béton 0,96.)*

## 6 · L'écran, les dessins, la note (lot B)

Le pied est le quatrième type du projet d'assemblages (`acier/registre.py`,
famille « Pied de poteau », `etat="disponible"`) : « Créer » dans le
catalogue, repère A1…, sélecteur, 💾 / 📂 du projet, verrou 🔒, rapport du
projet (`acier/rapport_projet.py` assemble sa note de deux pages). Même
présentation que les trois assemblages poutre–poutre — préfixe de session
`ppb_`, colonne du dessin figée, carte par objet, onglets.

| Pièce | Fichier | Ce qu'elle porte |
|---|---|---|
| Dessins | `schemas.py` | **vue en plan** = la répartition : massif, platine, section du poteau hachurée, aire efficace (bande c, classe `ae`), zone comprimée de la répartition élastique (`ct`), axe neutre (`an`), résultante C, effort T de chaque tige tendue, poignées files / rangées ; **coupe A-A** (plan x–z : b, files, platine, mortier, tiges et têtes ou crosses, massif rompu, symbole de soudure) ; **coupe B-B** (plan y–z) ; **domaine (Mx, My)** à N donné (niveau 2 en polygone, niveau 1 en losange, point MEd). Cotes modifiables sur le dessin : bp, lp, tp, wx, wy, hef, dh, tg, bc, lc, a. |
| Kit partagé | `poutre_poutre/doubles_cornieres/schemas.py` | classes ajoutées pour les pieds : `be` béton, `gr` mortier, `tg` tige, `ae` / `ael` aire efficace, `ct` zone comprimée, `an` axe neutre, `d1` / `d2` / `pt` / `axe` / `grd` du domaine — `style_de` + `_css`, donc écran ET peintre PDF ; la parité des doubles cornières ne bouge pas (372 vues comparées). |
| Carte | `ecran_saisie.py` | poteau (forme, profilé ou dimensions, nuance), nuance de la platine, tiges (diamètre, classe, ancrage, files, rangées), visserie, béton (classe, fissuré, hc), efforts ; replis : coefficients (αcc, γc, γMc, γM0, γM2, Cf,d), mortier fg, Lc et contreventement, acier personnalisé. **Jamais de cote dans la carte.** |
| Résultats | `ecran_resultats.py` | bandeau (taux par élément : Pied, Béton, Platine, Tiges, Poteau, Soudure — les lignes d'information `fc2`, `bet` n'y comptent pas), alertes localisables (cotes et pièces en rouge), onglets **Vérifications** (six tableaux, formules, pince Tab. 3.3, paramètres retenus), **Répartition** (domaine, tiges, rangées), Note, Benchmark (VAL-A, VAL-B chargeables), Méthode. |
| Note | `note.py` | page 1 : colonne des dessins = vue en plan (répartition), coupe A-A, domaine, hypothèses ; tableaux Pied · Béton · Cordons / Platine · Tiges · Poteau ; conclusion « selon EN 1993-1-8 §6.2.8, EN 1992-1-1 §6.7 et EN 1992-4 (γM0 : ANB belge ; αcc = 0,85) » ; page 2 : plan de principe (coupe A-A, vue en plan, coupe B-B, échelle normalisée, cartouche TIGES + visserie). Les références courtes (`notation.ref_courte`) sont propres au module (trois normes) : la classe de note de la famille les reçoit par l'attribut `REF`. |
| Tests | `tests/test_pied_poteau_ecran.py` | 45 contrôles : navigation, écran, source unique (message du dessin, chip d'alerte, poignée, crosse, RHS), dessins (SVG, répartition, poignées, cotes de fabrication posées une fois), note (défaut + six cas figés, 2 pages sans débordement), benchmark, exports, projet, étanchéité. |

Les alertes du moteur portent désormais `dims` / `elems` (identifiants du
dessin) pour « Localiser », et une explication chiffrée `why` par alerte.

## 7 · Périmètre, et l'épaisseur de la platine « à la main » (lot B bis)

Le besoin d'origine du bureau est **l'épaisseur de la platine, avec le
moment qu'on prend pour la calculer** — pas le béton. Et la partie béton
d'ancrage (EN 1992-4) n'est validée que par les recalculs manuels de
l'outil (VAL-A), sans exemple publié rejoué. D'où deux décisions :

- **Périmètre** (entrée `perim`, premier bloc de la carte). Par défaut
  **« EN 1993-1-8 seule »** : platine, tiges (acier), poteau, cordons et
  béton d'appui (`fjd`, `N ≤ fjd·Aeff`) décident ; les cinq modes de ruine du
  béton d'ancrage (`cone`, `pull`, `edge`, `pry`, `cv`, groupe « Ancrages »)
  sont calculés, affichés **en information, hors verdict** (`R.info_keys`),
  avec une alerte `ancr_info` quand l'un dépasse 100 %. « Complet » les fait
  entrer dans le verdict (comportement du lot A). Le statut le dit :
  « VÉRIFIÉ (EC3 — béton d'ancrage en information) ». Ce que le périmètre
  EC3 ne garantit donc PAS : cône, arrachement, bord, pry-out, fendage.
  **Lot B (brief v12 § 19.1 point 4)** : un béton d'ancrage hors périmètre
  au-delà de 100 % ne laisse plus « Conforme » : le moteur nomme la raison
  (`R.a_verifier`, « béton d'ancrage à 105,1 %, hors périmètre EC3 »), le
  statut devient « PIED DE POTEAU À VÉRIFIER (…) », le bandeau de l'écran et
  de la note passe en ORANGE « À vérifier », le récapitulatif aussi. Les
  contrôles « pour information » d'une méthode plus prudente (`fc2`, `bet`)
  n'y entrent pas. La raison se dit UNE fois, dans le verdict ; l'avis
  `ancr_info` dit quoi faire (passer au périmètre complet) ; la phrase
  d'information se tait. Le taux s'écrit par le formateur de l'écran
  (`formats.a_pct` : « au-delà de 999 % », jamais « 1550,4 % »). Les
  dimensions et efforts saisis (en-tête, pièces, fenêtres, texte, note ; les
  six autres attaches aussi) s'écrivent comme leur champ, à la virgule
  (`formats.nb`, copie nommée de `commun.nb`, liée par un test : « platine
  500×500×260,5 », jamais « 260.5 ») ; restent à point les renvois de clause
  et les classes.
- **Épaisseur requise** (`R.plaque`, vérification `tpq`, en tête du tableau
  Platine et du bloc « Épaisseur de la platine — le calcul à la main ») :
  `tp ≥ max(tc ; tN ; tM ; tT)` —
  `tc = √(6·mEd·γM0/fy)` pour le **moment pris côté comprimé** (console au
  nu de l'aile sous la pression réelle de la répartition, sur la bande `c`) ;
  `tN` : `N ≤ fjd·Aeff(c(tp))` ; `tM` : niveau 1 ≤ 1 ; `tT` : `FT,Rd(rangée,
  tp) ≥ T` pour le **moment pris côté tendu `M = T·m`** (rangée de la tige
  la plus sollicitée, bras au nu de l'aile cordon déduit, `Σleff,1`,
  `Mpl,1`, effet de levier) ; et, quand une tige de coin tire, `tS` : la
  section au nu du poteau (section 11). Chaque épaisseur vient d'un balayage de `tp`
  (demi-millimètre jusqu'à 60 mm, puis 2 mm) à répartition élastique figée,
  cohérent avec le verdict par construction (`_epaisseurs_requises` : on
  descend depuis `tp` tant que le critère tient, ou on monte jusqu'à ce
  qu'il tienne — le niveau 1 n'est pas monotone en `tp` : une bande `c`
  plus large que le débord ramène la résultante vers l'axe, alerte
  `c_ecret`). Un **repère manuel** est donné à côté : Navier sur toute la
  platine (`σ = N/A ± 6Mx/W ± 6My/W`, console sur le débord géométrique),
  quand il n'y a pas de soulèvement.

Sur l'exemple du bureau (périmètre EC3) : console comprimée `mEd = 12,2
kNm/m` sur `c = 59 mm` → `tc = 14,4 mm` ; tronçon en T `M = 31,9 kN × 45,9
mm = 1,46 kNm`, `Σleff,1 = 150 mm` → `tT = 7,2 mm` ; section au nu `tS =
6,5` ; appui `tN = 4,0` ; niveau 1 `tM = 11,1` ; **épaisseur requise 14,4 mm
pour tp = 25 (57 %)**, VÉRIFIÉ pour l'EC3 ; le béton d'ancrage, hors
périmètre, est à 95,9 % (sous `Mx = 55` au lieu de 50, 105,1 % : « À
VÉRIFIER », lot B).

## 8 · Lot C — validation, tiges post-installées, ce qui reste ouvert

**Les exemples publiés n'ont pas pu être rejoués** : MSB Part 5 §6.5 et SCI
P398 sont des téléchargements gratuits (steelconstruction.info, page *The
Green Books* ; constructalia.arcelormittal.com), mais ces hôtes sont refusés
par la politique réseau de l'environnement de calcul, et la règle du
module est de ne reconstituer aucun nombre de mémoire. Deux **fiches** sont
prêtes dans `docs/validation/exemples_publies.json` (entrées, pages,
grandeurs du moteur à comparer) : une fiche marquée `"complet": true` est
rejouée automatiquement par l'onglet Benchmark (`benchmark.BENCH`). Il
suffit d'y copier les valeurs du document.

**Validation croisée indépendante** (`tools/validation_pied_poteau.py`,
numpy + scipy hors chemin de production ; rapport daté
`docs/validation/pied_poteau_validation_2026-10-31.md`, trois figures) :

| Contrôle | Méthode indépendante | Écart maximal (40 configurations, 468 directions) |
|---|---|---|
| Répartition élastique (C, position, p max, T de chaque tige) | grille de ressorts au pas de 4 mm, Newton analytique | C 0,012 % · position 0,03 mm · p max 0,020 % · T 0,29 ‰ |
| Domaine résistant du niveau 2 | programme linéaire (HiGHS) sur cellules de 5 mm — l'exact du théorème statique | fonction d'appui 0,042 % · capacité sur le rayon 0,042 % |
| Niveau 1 ≤ niveau 2, rayon du moteur intérieur | idem | 0 direction en défaut sur 468 |

Ce que cette validation prouve : le moteur calcule exactement ce que son
modèle dit (découpage des polygones, intégrales de Green, Newton, balayage
de l'axe neutre). Ce qu'elle ne prouve pas : le modèle lui-même (bande c,
raideurs k13 / k16, champ extrémal du niveau 2) et la longueur efficace des
tiges de coin ou latérales, qui demandent un calcul de plaque
élasto-plastique hors outil — c'est pourquoi le niveau 1 garde le verdict
et les coins restent signalés. Le script a trouvé un défaut : une tige déjà
à sa résistance en traction avec bras de levier (`MRk,s = 0`, `VRd,s = 0`)
faisait diviser par zéro l'interaction traction / cisaillement — corrigé,
test figé.

**Tiges post-installées** (`typ_a` = « Tige post-installée (valeurs de
l'ETA) ») : `τRk`, `τRk,ucr`, `k1`, `NRk,s`, `VRk,s` saisis depuis l'ETA ;
arrachement combiné du groupe (EN 1992-4 §7.2.1.6, `scr,Np = 7,3·d·√τRk,ucr ≤
3·hef`, section 11.8 ; `ψg,Np = 1` conservatif), cône avec le `k1` de
l'ETA, tige seule bornée par `π·d·hef·τRk/γMc` ; coupe dessinée avec la
gaine de scellement. `k9` et `k8` restent ceux des tiges coulées en place.

**CHS** : toujours hors V1. L'aire efficace d'un tube circulaire est un
anneau — le kit de géométrie travaille en unions de rectangles — et aucun
tableau de l'EN 1993-1-8 ne donne la longueur efficace d'un tronçon en T
autour d'un tube ; à traiter quand une référence sera sous les yeux.

## 9 · Lot D — deux modes dans un seul écran

Le module a deux modes, choisis dans le bloc MODE de la carte ; l'entrée du
projet garde le mode avec ses données (`mode`), et un fichier d'avant le lot D
(sans clé `mode`) s'ouvre en vérification complète.

| | Calcul manuel de la platine (défaut) | Vérification complète (sections 1 à 8) |
|---|---|---|
| Disposition | boulons libres (`tiges`), éléments soudés (`elems`), raidisseurs (`raid`) | grille centrée n × n (wx, wy), un profilé en I ou RHS à l'axe |
| Efforts des tiges | platine rigide, même solveur (`equilibre.elastique`), bande c ou toute la platine | platine rigide sur la bande c |
| Verdict | la PLATINE : tronçon en T par boulon, section au nu, bande comprimée, trous — épaisseur requise recalculée à chaque épaisseur | pied complet : Table 6.7 (niveau 1), platine, tiges, poteau, cordons, béton d'ancrage selon le périmètre |
| Information | tiges (acier), appui (fjd) | niveau 2, pression, béton d'ancrage en mode EC3 |
| Code | `manuel/` (elements, console, moteur, conversion, schemas, ecran, note, texte, benchmark, synthese) | les fichiers du module |
| Tests | `tests/test_platine_manuelle.py`, `tests/test_platine_manuelle_ecran.py` | `tests/test_pied_poteau_moteur.py`, `tests/test_pied_poteau_ecran.py` |

Le passage d'un mode à l'autre reprend la disposition (`manuel/conversion.py`) :
vers le manuel, toujours (la grille devient une liste de boulons, le profilé
un élément à l'axe) ; vers la vérification complète, seulement si la
disposition est régulière — sinon la bascule est refusée et la raison est
dite. `calcul.compute` appelle le moteur du mode ; `note.generer_note` et
`texte.construire_texte` aiguillent de même ; l'écran, le projet et le
rapport n'ont qu'un point d'entrée.

## 10 · L'écran sur le kit de la carte (31/10/2026) — écarts assumés

Charte ergonomique du 31/10/2026 (`docs/assemblages/ERGONOMIE.md` §4.4
vérification complète, §4.5 calcul manuel, §17 consolidation du 01/11/2026) :
les deux cartes sont rendues par `acier/assemblages/carte.py` à partir des
DONNÉES d'`ecran_saisie.py` (`D` complet, `D_MANUEL` manuel : `LIBELLE`,
`LIBELLE_MODE` « Tige » / « Boulon », `AIDES`, `AFFICHAGE`, `BLOCS`,
`AVANCES`, `CARTOUCHE`). Les clés `ppb_*`, les valeurs brutes et les fichiers
ne changent pas ; une seule exception décidée, le critère par défaut du calcul
manuel (élastique) : `docs/assemblages/PLATINE_MANUELLE.md` § 6.

- **En-tête** : Mode et Périmètre (complet) / Critère et Appui (manuel) en
  segmented_control ; le bloc PÉRIMÈTRE (un champ) et son doublon dans la
  fenêtre Efforts disparaissent ; PLATINE et BÉTON fusionnent en MATÉRIAUX.
- **Fenêtres d'objet** : titres courts, libellés et aides de la carte ;
  a_w seulement dans Soudure, αcc seulement dans les avancés ; tg nul dans
  la fenêtre Massif (le mortier n'est alors pas dessiné) ; le panneau Cotes
  (dessin fixe) liste toute la géométrie visible.
- **Alertes** : une ligne par alerte bloquante ; les alertes d'information,
  dès qu'il y en a deux, dans un repli « ⚠️ n remarques — … » (cinq au cas
  par défaut de la vérification complète : sans repli, le dessin sortait du
  premier écran du téléphone). Depuis la consolidation du 01/11/2026, c'est la
  forme des cinq écrans (`ui_commun.alertes`), bouton « Localiser » de largeur
  fixe aligné à droite.
- **Dimensions vides** (tube RHS / SHS ou profil Personnalisé sans dimensions,
  consolidation du 01/11/2026) : la vérification est suspendue — bandeau
  « Données incomplètes », message court sous la ligne ↳ perso — et le dessin
  garde provisoirement les dimensions du HEA 300 par défaut ; auparavant
  « Données incomplètes : ZeroDivisionError », dessin disparu.
- **Étiquette des efforts** du dessin : « NEd 300 · Mx 50 · My 30 + » (le « + »
  des poutre-poutre quand Vx, Vy ou T ne sont pas nuls ; « · V » se lisait
  comme un texte coupé), englobée par la boîte du dessin.
- **Notations** : la ligne du pied de la note (`notation.NOTATIONS`,
  `NOTATIONS_MANUEL`) est aussi le paragraphe « Notations » de l'onglet
  Méthode.
- **Rangées** : la clé que le moteur nomme (« y-:-200 ») est dite
  « y− (y = -200 mm) » à l'écran (Vérifications, Répartition) et dans la note
  (`notation.rangee_lisible`, relecture du 01/11/2026) ; le moteur garde sa
  clé. Sous 1351 px, « Côté comprimé » et « Côté tendu » passent l'une sous
  l'autre (à 1024, la seconde table sortait de la page).
- **Note** : HYPOTHÈSES en ≤ 3 lignes de ≤ 110 caractères (`note_kit.empaqueter`).
  Perte assumée : √(Ac1/Ac0) n'est plus imprimé sur la note complète (il reste
  dans « Paramètres retenus » à l'écran et dans l'export texte) ; C, pmax, les
  taux des niveaux 1 et 2 et le seuil de rigidité sortent parce qu'ils sont
  déjà sur la page. Le rédacteur est imprimé au cartouche du plan (p. 2) et dans
  l'export texte des deux modes.
- **Vocabulaire non suivi** : les messages du moteur gardent « périmètre
  complet » (alerte du béton d'ancrage) là où l'écran dit « EC3 + EC2-4 » ; le
  moteur ne change pas.

---

## Lot de clôture du 27/11/2026

Douze corrections (`ECARTS_ET_CORRECTIONS.md` §8.2) : aire de diffusion semblable à la platine (`fjd`), mortier de plus de 50 mm, toute alerte bloquante refuse le pied, tige dont le trou mord sur le profilé ou son cordon, crosse limitée à `fyb = 300 MPa`, libellé de `k1`, statut « À VÉRIFIER » pour la torsion (deux périmètres) et pour le fendage et l'éclatement latéral (périmètre complet), option « Appui direct » des cordons, bras `m` d'une tige entre les ailes (cordon et non congé), charnière droite `0,5·bp` du Tableau 6.6. **Le banc rejoue désormais cinq exemples publiés** (MSB Part 5 §6.5 ; SCI P358, pieds de poteau, exemples 1 à 3 ; SCI P398, annexe E, exemple E.1) : `docs/validation/exemples_publies.json`. Le périmètre par défaut reste « EN 1993-1-8 seule » (décision du lot B).

P13 : `γMs,V` de l'EN 1992-4 (tiges au cisaillement) vaut 1,5 dès que `fuk > 800 MPa` ou `fyk/fuk > 0,8` (tiges 10.9) — avant : `max(1,25 ; fuk/fyk)` seul, soit `VRd,s` surestimé de 20 % en 10.9. La seconde branche du Tableau 4.1 est citée de mémoire (deux lectures concordantes) : à confirmer sur le texte ; elle est appliquée parce qu'elle ne peut que rendre le calcul plus prudent.

---

## Traitement de l'étape 4 (lot DH, 22/12/2026)

La pression sous la platine s'écrit par la relation de ses nombres (`acier.ecriture.relation`, aux mêmes décimales) :
« p max = 21,9 MPa > fjd = 20,4 MPa », jamais « p max = 21,91 MPa ≤ fjd = 20,4 MPa » (constat de relecture
« écritures » 2 : « ≤ » était écrit en dur aux deux lignes de l'écran, élastique et rigide, dans les écrans Streamlit
et dans le message du calcul manuel). La note du calcul manuel écrit les positions saisies des éléments et des tiges
telles que saisies, avec le signe « − » (T2). Une résistance nulle sollicitée s'écrit « hors échelle »
(`ASSEMBLAGES_MOTEUR.md`, « Traitement de l'étape 4 »). RESTE pour l'étape 5 : d'autres nombres signés de l'écran du
pied de poteau écrivent encore le trait d'union (« -200 mm », « -2,64 MPa », la légende « à N = -100 kN ») ; le motif
« signe moins au trait d'union » n'entre pas encore à la garde de l'écran.

---

## 11 · Erreurs de calcul corrigées (24/12/2026)

Un contrôle indépendant a recalculé le pied depuis la norme, hors du moteur. Ce qui était faux est corrigé à sa source ;
les états et les recalculs à la main sont dans `tests/test_pied_poteau_recalculs.py` (un chapitre par ligne).

### 11.1 Une tige de coin loin de l'angle : la section de la platine au nu du poteau

**Avant.** Le tronçon en T d'une tige de coin (au-delà d'une face ET de son about) la compte contre une paroi : l'aile pour
un profilé en I, la paroi la plus proche pour un tube. Près de l'angle c'est juste ; loin de lui, aucune paroi n'est devant
elle, et la platine n'est tenue que par sa section. Un pied creux « Conforme » demandait plus de trois fois ce qu'elle porte.

**Règle.** On coupe la platine au nu de chaque face du poteau au-delà de laquelle une tige de coin tire :
`M = ΣT·m ≤ Mpl = 0,25·b·tp²·fy/γM0`, toutes les tiges tendues au-delà de la face comptées avec leur bras perpendiculaire
(cordon déduit), `b = min(platine ; L + 2·m)`, `L` le côté du poteau ; sans effet de levier. Une tige de coin tire sur les
deux faces de l'angle. C'est la section au nu du calcul manuel (`PLATINE_MANUELLE.md` § 2.3) ; la vérification `pts` et
l'épaisseur `tS` entrent dans le verdict et dans l'épaisseur requise. Une face devant laquelle UNE rangée tire, dans sa
largeur, garde le seul tronçon en T (Tableau 6.6, borné par la charnière droite `0,5·bp`) ; la ligne n'apparaît alors pas.

**Plusieurs rangées au-delà de la même face** (quatre rangées et plus sur une platine longue, ou deux colonnes de tiges du même
côté). Le Tableau 6.6 est écrit pour une rangée : sa charnière droite prend toute la platine, et chaque rangée la prenait pour
elle. La même section au nu les porte toutes : la vérification `pts` se fait aussi, sans tige de coin, dès que deux rangées
tirent au-delà d'une face (EN 1993-1-8 § 6.2.4.2 : les rangées seules, puis en groupe). Au périmètre EC3, une rangée calculée
avec effet de levier en dispense : la platine s'appuie au-delà des tiges et soulage le nu.

**Calcul manuel, même défaut autrement.** La section au nu d'un tube ou d'un I prenait `b = t + 2·m` à l'about de CHACUNE des
deux parois : loin de l'angle, les deux largeurs dépassaient ensemble la platine, comptée une fois et demie. Quand les
boulons d'un même côté tirent sur plusieurs sections (deux abouts, deux tangentes d'un rond), la platine est aussi coupée au
nu de tout l'acier soudé, sous tous ces boulons.

**Clause.** Équilibre (analyse limite : `m_pl = tp²·fy/(4·γM0)` par mm) ; EN 1993-1-8 § 6.2.4 et Tableau 6.6, dont les
longueurs efficaces valent pour une rangée DEVANT la paroi.

**Effet mesuré.** Tube 250 × 150 × 8, platine 550 × 410 × 15, 4 M20, N = 50, My = 60 : 85,8 % « Conforme » → 327,7 %, épaisseur
requise 27,5 mm. HEB 300, platine 700 × 480 × 20, 4 M20, N = −50, My = 80 : 79,2 % « Conforme » → 172,1 %. Calcul manuel, le même
tube, critère plastique, My = 25 : 92,7 % « vérifiée » → 124,4 %. HEA 200, platine 300 × 600 × 30, 12 M20 sur six rangées, périmètre
EC3 + EC2-4, N = 100, Mx = 100 : 91,9 % « Conforme » → 118,1 %, épaisseur requise 32,6 mm.

**Contrôle.** Pour tout pied « vérifié », le morceau de platine au-delà de chaque face du poteau est en équilibre.

### 11.2 La raideur d'une tige : la moitié de k16, pas k16

**Avant.** Chaque tige recevait `kb = E·k16`, `k16 = 2,0·As/Lb` (1,6 avec effet de levier) : la raideur de DEUX tiges. Trop
raides, elles reprenaient trop de moment : la zone comprimée était trop grande, la pression sous la platine sous-estimée (de
22 % en médiane quand une tige tire), le pied dit « RIGIDE » une fois sur trois à tort.

**Règle.** Une tige est une barre : `kb = E·As/Lb`, 0,8 fois avec effet de levier (`composants.raideur_tige`, les deux modes).
Dans la rigidité du pied, `k16 = nb·As/Lb` (0,8 fois avec effet de levier) pour les `nb` tiges de la rangée, soit `2,0·As/Lb`
pour deux.

**Clause.** EN 1993-1-8 § 6.3.4 et Tableau 6.11 : k16 (comme k10) vaut pour une rangée de deux tiges, `As` étant la section
d'une seule ; § 5.2.2.5 (classement).

**Effet mesuré.** HEB 260 sur platine 360 × 460 × 50, N = 200 kN, Mx = 135 kNm (calcul manuel) : pression maximale 15,8 →
19,7 MPa, soit 97,3 → 120,9 % de `fjd`, « Conforme » → « À vérifier » ; traction 146,9 → 137,9 kN. HEA 200 sur platine
260 × 350 × 30 : `Sj,ini` 51 → 30 MNm/rad pour un seuil de 44, rigide → semi-rigide. Cas par défaut : tiges 43,2 et 0 → 30,3
et 1,6 kN, p max 11,7 → 13,4 MPa, platine 55,9 → 57,5 %, interaction du béton d'ancrage 107,7 → 95,9 % ; calcul manuel :
épaisseur requise 19,8 → 17,4 mm. L'exemple de l'étude (VAL-B) est recalculé par une grille de ressorts hors du moteur, qui
retrouve aussi les anciennes valeurs avec la raideur double.

**Contrôle.** Une tige s'allonge de `T·Lb/(E·As)` ; quarante pieds fléchis autour d'un axe, dans les deux modes, contre une
dichotomie sur la ligne neutre. `tools/validation_pied_poteau.py` recalcule désormais ses propres raideurs : il reprenait
celles du moteur et ne pouvait pas voir l'erreur (le rapport du 31/10/2026 reste une mesure datée).

### 11.3 L'aire projetée du groupe tendu : la réunion des carrés

**Avant.** `Ac,N` était le rectangle qui ENTOURE les tiges tendues : juste pour une rangée ou une grille, trop grand dès que
trois tiges sur quatre tirent (flexion des deux axes) ou que deux tiges en diagonale tirent. Le cône était surestimé de 19 %
pour `hef = 200` et un entraxe de 400 (2,778 cônes au lieu de 2,333), de 33 % quand les cônes ne se touchent pas (4 au lieu
de 3).

**Règle.** `Ac,N` = l'aire de la réunion des carrés de côté `scr,N = 3·hef` centrés sur les tiges tendues, coupés aux bords
du massif (`composants._aire_projetee`, somme exacte de rectangles). Même règle pour l'arrachement combiné d'une tige scellée
(carrés de `scr,Np`) et pour le pry-out (toutes les tiges).

**Des cônes qui ne se touchent pas.** À l'entraxe critique ou au-delà, des tiges ne font plus un groupe : la somme de leurs
tractions ne dit rien de la plus tendue. En plus de toutes les tiges tendues ensemble, chaque groupe séparé (des tiges réunies de
proche en proche tant que leurs carrés se recouvrent, `composants.groupes_ancrages`) est jugé seul, sous sa propre traction et son
propre excentrement ; le plus sollicité gouverne, et la note et l'écran nomment alors ses tiges. Même règle pour une tige scellée,
avec `scr,Np`. Garder aussi la formule de tout le groupe est un choix prudent : aucun taux ne baisse.

**Clause.** EN 1992-4 § 7.2.1.4 (cône), § 7.2.1.6 (arrachement combiné), § 7.2.2.4 (pry-out).

**Effet mesuré.** Pied par défaut au périmètre complet, platine 30, `hef = 200`, massif 2 500, N = −20 kN, Mx = 30, My = 40
kNm : cône 93,3 % « Conforme » → 105,5 % « Non conforme » (raideur des tiges du § 11.2 comprise). Platine 40, `hef = 125`
(entraxe 400 pour `scr,N` = 375), N = 50, Mx = 30, My = 20 : 82,2 % « Conforme » → 106,5 % « Non conforme », la tige de 41,9 kN
dans son cône de 39,3 kN. Une rangée ou une grille entière dont les cônes se touchent ne change pas.

**Limite.** Quand l'entraxe est juste sous `scr,N`, la formule de groupe de la norme (`ψec,N`, un facteur par axe) laisse, sur trois
tiges tendues en équerre, la plus tendue jusqu'à 10 % au-delà de son propre cône. C'est la norme ; le moteur ne la durcit pas.

**Contrôle.** Trois tiges sur quatre à la main ; douze groupes au hasard contre un comptage maille par maille ; soixante pieds à
cônes séparés, par paires ou d'un seul tenant, le taux recompté groupe par groupe.

### 11.4 Platine mince et béton d'ancrage : pas d'effet de levier

**Avant.** Le tronçon en T comptait l'effet de levier du Tableau 6.2 (`Lb ≤ Lb*`) dans les deux périmètres. La platine tient
alors en s'appuyant sur le béton au-delà des tiges, et chaque tige porte `T + Q` ; le cône et l'arrachement étaient jugés sous
`T` seul, sans un mot. Au périmètre « EC3 + EC2-4 », où ils décident, des pieds « Conforme » demandaient plus de 1,4 fois ce
que leur cône porte.

**Règle.** Au périmètre « EC3 + EC2-4 », le tronçon en T est toujours pris sans effet de levier, `FT,Rd = min(2·Mpl,1/m ;
ΣFt,Rd)` : la platine tient sans appui au-delà des tiges, `T` est bien l'effort des ancrages. La raideur des tiges et celle du
pied suivent (`k16 = 2,0·As/Lb`). Au périmètre EC3 rien ne change ; le béton d'ancrage y est donné en information, sous `T`.
Ajouter `Q` aux ancrages aurait aussi été juste ; la voie retenue est la plus simple et la plus sûre.

**Clause.** EN 1993-1-8 § 6.2.4, Tableau 6.2 ; EN 1992-4 section 6 (efforts des fixations, forces de levier comprises).

**Effet mesuré.** Platine 500 × 500 × 14, 4 M24, `hef = 300`, N = 50 kN, Mx = 79 kNm, périmètre « EC3 + EC2-4 » : 99,9 %
« Conforme » → 183,5 % (épaisseur requise 19,5 mm). Même pied à tp = 15, `hef = 200`, N = 0, Mx = 40 : 87,8 → 95,3 %,
« Conforme » les deux fois. L'écran et la note disent « effet de levier non compté » quand `Lb ≤ Lb*`.

**Contrôle.** Pour tout pied « vérifié » à ce périmètre, `ΣT·m ≤ 2·Mpl,1` dans chaque rangée, et la platine coupée au nu du
poteau tient sans appui au-delà des tiges.

### 11.5 Une tige plus longue que le massif n'est haut

**Avant.** `hc` ne servait qu'à la diffusion de `fjd` et à la rupture du bord : `hef = 300` dans une dalle de 200 donnait un
pied « Conforme » (49,4 %), le cône et l'adhérence comptés sur une longueur qui n'existe pas.

**Règle.** Vérification complète, les deux périmètres, les trois types de tige : `hef ≥ hc` est une alerte bloquante
(`hef_hc`), `hc − hef < 40 mm` un avis (`hef_enr`, le statut dit « attention »). 40 mm : l'enrobage d'un massif coulé sur
béton de propreté, `k1` de la bibliothèque des enrobages. L'alerte est dans le moteur : elle vaut à la saisie comme à la
relecture d'une note. Le calcul manuel ne juge pas le béton d'ancrage : sans objet.

**Clause.** EN 1992-4 § 7.2.1.4 (hef se mesure dans le béton) ; EN 1993-1-8 § 6.2.6.12 (longueur d'ancrage d'une crosse) ;
EN 1992-1-1 § 4.4.1.3(4).

**Effet mesuré.** Dalle de 200, 4 M24, Mx = 40 kNm, `hef = 300` : « Conforme » → refus nommé ; avec les 150 mm qui tiennent
dans la dalle, le cône est dépassé. Crosse 4.6, `hef = 500`, `hc = 200` : 65,0 % « Conforme » → refus nommé.

### 11.6 Le moment N·e perdu au changement de mode

**Avant.** Le calcul manuel accepte un point d'application (xN ; yN) ; la vérification complète n'a pas ces deux champs et son
moteur ne les lisait pas. La bascule gardait `yN` dans les saisies, sans un mot : N = 400 kN à `yN = 150` avec Mx = 20 kNm
passait de 80 à 20 kNm sous la platine (76,1 % → 41,6 %, « Conforme »). Une note enregistrée ainsi se recalculait de même.

**Règle.** Vers la vérification complète, le torseur est ramené à l'axe : `Mx + N·yN`, `My + N·xN`, `T + xN·Vy − yN·Vx`, puis
`xN = yN = 0` (`entrees.efforts_a_l_axe`, une seule fonction : la bascule, la relecture d'une note, et le moteur si le point
lui arrive encore). L'écran le dit à la bascule ; à la relecture, l'avis `axe` nomme le point, une fois (la clé `axe_N` des
saisies le porte, la lecture suivante l'efface). Un effort laissé vide n'est pas pris pour 0 : l'écran le demande d'abord.

**Clause.** Équilibre.

**Contrôle.** Cinquante états au point d'application tiré au hasard : la platine équilibre le même torseur, et chaque tige porte
le même cisaillement, avant et après la bascule, après relecture, et par le moteur seul.

### 11.7 Calcul manuel, appui « Toute la platine » : la part de l'âme

**Avant.** La pression se partage entre les parois (chacune reprend ce qui lui est le plus proche), mais les deux faces de l'âme
d'un profilé en I n'étaient pas dans la liste des bandes : la part que le partage leur donne n'était vérifiée nulle part. Et
le contrôle `N ≤ fjd·Aeff` (bande c) était éteint dans ce mode. IPE 400, platine 300 × 580 × 25, N = 1 200 kN : « Conforme »
88,3 % sur le seul débord des ailes ; IPE 600, platine 420 × 700 × 30, C20/25, N = 2 100 kN : « Conforme » 84,3 % pour 1,17
fois ce que l'EN 1993-1-8 admet.

**Règle.** Les deux faces de l'âme de tout profilé en I, tourné ou non, portent en console la pression qui leur est la plus
proche ; pas de coefficient de plaque (plus sévère qu'un calcul de plaque, 2,04 pour 1,34 sur l'IPE 400 : c'est une borne
statique, du côté sûr). `N ≤ fjd·Aeff` reste calculé, en information : au-delà de 100 %, « À vérifier ». Avec la bande c rien ne
change : une bande longue de `c` sous `p ≤ fjd` tient par définition de `c`.

**Clause.** EN 1993-1-8 § 6.2.5 (platine en flexion élastique) et § 6.2.8.2.

**Effet mesuré.** IPE 400 : 88,3 → 203,7 % (la bande de l'âme, console de 146 mm ; épaisseur requise 22,1 → 35,7 mm, ou la
bande c : 44,4 %). IPE 600 : 84,3 % → refusé, et `N ≤ fjd·Aeff` à 117,3 %.

**Contrôle.** Les deux états à la main ; N seul au hasard : l'écran n'accepte jamais plus que `fjd·Aeff` de la bande c ; avec
la bande c, aucune bande ne demande plus que `p max/fjd`.

### 11.8 Tige scellée : l'entraxe critique vient du béton NON fissuré

**Avant.** `scr,Np = 7,3·d·√τRk` prenait la `τRk` saisie, celle du béton fissuré, « du côté de la sécurité ». C'est
l'inverse : une `τRk` deux fois plus petite donne un entraxe critique 1,4 fois trop court, un effet de groupe et un effet de
bord sous-estimés.

**Règle.** `scr,Np = 7,3·d·√τRk,ucr ≤ 3·hef`, `τRk,ucr` l'adhérence en béton non fissuré C20/25, même si le béton est fissuré :
un champ de plus (`eta_tau_ucr`), montré pour la seule tige scellée. Non donnée (0, et toute note d'avant), en béton NON fissuré : la
`τRk` saisie est elle, `scr,Np = 7,3·d·√τRk`. Plus petite que la `τRk` du béton fissuré : refusée, nommée (`eta_ucr`) — le béton non
fissuré tient mieux ; des valeurs inversées donneraient un groupe trop résistant. Non donnée, en béton fissuré : `scr,Np = 3·hef`.
Ce n'est pas toujours la borne défavorable : quand les tractions sont très inégales, `ψec,Np` remonte avec `scr,Np` ; on garde
alors la borne basse, `7,3·d·√τRk`, si elle donne moins (le minimum de `NRk,p` sur toute la plage est toujours à l'un des deux
bouts). Le groupe ne résiste donc jamais plus qu'avec la valeur du document. `ψg,Np = 1` est gardé ; `ψsus` (traction
permanente) n'est pas calculé, la méthode le dit.

**Clause.** EN 1992-4 § 7.2.1.6 ; exemple publié d'un logiciel d'ancrage (d = 16, `τRk,ucr = 14` : 437 mm).

**Effet mesuré.** 4 M24 à ± 200, `hef = 160`, `τRk = 5`, N = −150 kN : `scr,Np` 392 → 480 mm, arrachement 93,3 % « Conforme » →
111,0 %. M30, `hef = 240`, `τRk = 6`, N = −100, Mx = 40 : 97,4 → 108,5 %. Béton non fissuré, `hef = 300`, `τRk = 10`, N = −400,
`τRk,ucr` non donnée : `3·hef` l'aurait refusé à 127,1 % ; 89,5 % avec la `τRk` saisie.

**Contrôle.** L'exemple publié, l'état à la main (fissuré, non fissuré), et des pieds au hasard : sans `τRk,ucr`, jamais plus de résistance qu'avec une
valeur de 1 à 3 fois `τRk`.

### 11.9 Pied soulevé avec un petit moment : l'équilibre existe

**Avant.** Platine décollée, toutes les tiges tirent : le solveur s'arrêtait en chemin et refusait le pied, « équilibre
introuvable (soulèvement sans tiges suffisantes) », dans les deux modes, un pied soulevé en flexion d'un axe sur dix. Le pas de
Newton n'était accepté que si le résidu baissait ; il monte quand le dernier bout d'appui disparaît.

**Règle.** L'équilibre est le minimum d'une énergie convexe (lit sans traction, tiges sans compression, travail des efforts) :
Newton avec la raideur exacte de ce qui travaille, le pas réduit sur l'ÉNERGIE, qui baisse toujours ; départ « toutes tiges
tendues » quand N < 0. « Introuvable » n'est plus dit que d'un problème sans équilibre (résultante hors de l'appui sans tige du
bon côté).

**Clause.** Équilibre ; EN 1992-4 section 6 (platine rigide, répartition élastique).

**Effet mesuré.** HEB 400, platine 380 × 660 × 20, 4 M20, N = −200, Mx = −40 : tractions affichées 86,5 et 0 kN (173 pour 200),
refusé → 87,7 et 12,3 kN, 73,1 % comme à Mx = −39. 2 500 problèmes au hasard contre l'ancien solveur : mêmes tractions, même
pression à 7·10⁻¹⁰ partout où il aboutissait, 41 équilibres de plus, huit fois plus vite. 1 200 problèmes contre un programme
linéaire : aucun équilibre inventé ; un seul refus sur 213 où des forces de vingt fois la charge auraient suffi.

**Contrôle.** Les deux états à la main ; 200 pieds arrachés au hasard, dans les deux modes : contact et tiges rendent N, Mx et My
à 10⁻⁶, et `T = |N|/4 ± M/(2·w)` quand la platine est décollée.

### 11.10 Niveau 1 : les deux rangées tendues

**Avant.** Dès que l'arrachement dépassait ce que retient la rangée opposée au moment, le niveau 1 rendait `M,Rd = 0` :
« > 999 % », « aucune épaisseur ne suffit », alors que le Tableau 6.7 a ce cas. N = −400 kN avec Mx = 0 passait à 56,8 %, avec
Mx = 0,01 kNm était refusé.

**Règle.** Quand N < −ΣFt,Rd du côté opposé, les tiges des deux côtés tirent, sans contact : les plus opposées au moment à leur
résistance, le reste sur les suivantes, `M,Rd = ΣT·bras` ; 0 seulement quand toutes les tiges ne suffisent plus. Avec quatre
rangées, `M,Rd` ne dépasse pas sa valeur au bord du cas (où les rangées intermédiaires ne sont comptées qu'en partie) : pas de
saut, et la capacité ne remonte pas quand l'arrachement grandit. L'épaisseur `tM` suit la même fonction.

**Clause.** EN 1993-1-8 § 6.2.8.3, Tableau 6.7 (côté gauche et côté droit en traction).

**Effet mesuré.** Défaut, N = −400, Mx = 5 : `Mx,Rd` 0 → 60,8 kNm (niveau 2 : 60,9), refusé → tiges à 60,4 %, épaisseur requise
infinie → 13,5 mm pour ces critères (17,0 mm pour la section au nu des tiges de coin, § 11.1).

**Contrôle.** L'état à la main ; pas de saut du taux ni de l'épaisseur entre N = −351 et −353, ni entre Mx = 0 et 0,01 ; 300
grilles au hasard : jamais au-dessus du domaine exact.

### 11.11 Trois tiges et plus par rangée : la tige du milieu

**Avant.** Chaque tige recevait `m + 0,3125·ex + s/4`, la part d'une tige de RIVE dans une rangée de deux. Une tige du milieu n'a
que la moitié de chaque entraxe : la rangée dépassait le mécanisme de groupe de 30 % (trois tiges), 39 % (quatre).

**Règle.** Tige du milieu : au plus la moitié de la somme de ses deux entraxes en circulaire, le quart en non circulaire
(convention demi-longueur). La somme redonne le mécanisme de groupe, `2·m + 0,625·ex + Σs/2` (circulaire : `π·m + Σs`) ; une et
deux tiges par rangée : inchangé.

**Calcul manuel, même défaut au critère plastique.** Un boulon du milieu devant une face suit la même règle ; un boulon d'une
couronne autour d'un rond ne compte que son secteur du cône qui va du nu au bord de la platine (`ΣT·m = 2π·r_bord·m_pl`). Au
critère élastique, le défaut du module, la bande et la section au nu restent toujours en deçà du mécanisme : inchangé.

**Clause.** EN 1993-1-8 Tableaux 6.4 et 6.6 (une rangée intérieure d'un groupe vaut l'entraxe) ; théorème cinématique : tout
mécanisme borne la résistance par le haut.

**Effet mesuré.** HEB 600, trois M30 par rangée à 80 mm, platine 600 × 820 × 20 : `Σleff` 249 → 206 mm, FT,Rd 374,5 → 309,8 kN,
99,6 % « Conforme » → 113,7 %. Calcul manuel, critère plastique : jusqu'à 1,16 fois le mécanisme pour une rangée, 1,18 pour une
couronne de douze boulons, sans effet de levier.

**Contrôle.** 3 000 rangées d'une à cinq tiges : jamais au-dessus d'un mécanisme, et loin des bords exactement le plus petit ; les
deux modes ; la couronne.

### 11.12 Torsion : l'interaction traction / cisaillement, sur toutes les tiges

**Avant.** Une seule tige était essayée, celle où `T/Ft,anc + V/F2,vb,Rd` est le plus grand. Avec une torsion, ni l'interaction de
l'EN 1993-1-8 (`T/(1,4·Ft,Rd) + V/F2,vb,Rd`) ni celle de l'EN 1992-4 (au carré) ne sont forcément les plus grandes sur cette
tige : 91 pieds sur 700 tirés au hasard, avec torsion et traction, affichaient un taux trop petit, 2,9 fois au pire.

**Règle.** Chacune des deux interactions est prise sur toutes les tiges ; pour l'EN 1992-4, `VRd,s` de chaque tige, sa propre
traction dans `MRk,s` quand il y a un bras de levier. La note et la fenêtre de calcul nomment la tige retenue. Sans torsion c'est
la tige la plus tendue, comme avant.

**Clause.** EN 1993-1-8 Tableau 3.4 ; EN 1992-4 § 7.2.3.1 (tige la plus sollicitée) et § 7.2.2.3 (bras de levier).

**Effet mesuré.** 4 M20 4.6 à (± 200 ; ± 300), N = −100, My = 10, Vy = 40, T = 30 : 98,2 % → 108,4 %, la tige la plus cisaillée
(V = 27,6, T = 12,5 kN) au lieu de la plus tendue. 4 M30 4.6, N = 80, Mx = 57, My = 15, Vx = 100, Vy = 160, T = 15 : 99,7 % →
107,6 %, avec la raideur du § 11.2. Avec une torsion le statut reste au mieux « À vérifier ».

**Contrôle.** Le premier état à la main ; 150 pieds au hasard, avec et sans torsion : le taux est le plus grand de ceux recalculés
tige par tige.

### 11.13 Tige scellée : le pry-out par l'adhérence

**Avant.** `VRk,cp = k8·NRk,c`, le cône seul, même pour une tige scellée : résistance trop grande de 16 % en médiane, 2,3 fois au
pire.

**Règle.** Tige scellée : `VRk,cp = k8·min(NRk,c ; NRk,p)` du groupe entier, sans excentrement, avec le `scr,Np` du § 11.8. La note
et la fenêtre de calcul écrivent les deux valeurs. Tige à tête ou à crosse : inchangé.

**Clause.** EN 1992-4 § 7.2.2.4.

**Effet mesuré.** 4 M20 à ± 200, `hef = 200`, `τRk = 5`, `τRk,ucr = 10`, Vy = 200 kN : `VRk,cp` 662,7 → 437,8 kN, pry-out 45,3 → 68,5 %
(85,9 % sans `τRk,ucr`). Le bord du massif ou l'acier décidaient avant dans les groupes essayés.

**Contrôle.** L'état à la main ; avec une adhérence très forte, on retrouve le cône.

### 11.14 Une tige 10.9 cisaillée est hors de la clause

**Avant.** `αb = 0,44 − 0,0003·fyb` était prolongée jusqu'à `fyb = 900`, sans un mot, dans les deux modes : « Conforme ».

**Règle.** Tige d'un acier de plus de 640 MPa et cisaillée (effort tranchant ou torsion ; en calcul manuel, frottement déduit) :
« À VÉRIFIER », la raison dans le verdict, et un avis (`cis_fyb`) : prendre une classe 8.8, ou justifier. Pas un refus : la formule
prolongée reste sous la 8.8 (48,0 kN pour 56,0, M24). Sans cisaillement, rien.

**Clause.** EN 1993-1-8 § 3.3 (tiges d'ancrage : `fyb ≤ 640` au cisaillement) et § 6.2.2(7) (`235 ≤ fyb ≤ 640`).

**Effet mesuré.** 4 M24 10.9, Mx = 20, Vy = 80 : 62,7 % et 63,2 % « Conforme » → « À vérifier », mêmes taux.

### 11.15 Une dimension nulle est refusée, avec son nom

**Avant.** `tp`, `bp`, `lp` ou `hef` nul : « Calcul impossible », une division par zéro. `hc` nul en calcul manuel : accepté, et le
taux baissait (79,3 → 74,3 % : `fjd` plus petit, donc bande c plus large).

**Règle.** `bp`, `lp`, `tp`, `hef`, `hc` (`entrees.A_SAISIR`), dans les deux modes : 0, vide ou négatif se refuse à la saisie, et
l'ancienne valeur reste. Dans une note relue, ces dimensions rejoignent celles qui se demandent déjà (`DIMENSIONS`) :
« À compléter », leur nom, aucun taux, un dessin provisoire, pas de note de calcul. Le moteur appelé seul refuse aussi
(`DimensionNulle`) : le rapport d'un projet nomme la dimension.

**Contrôle.** Les cinq dimensions, dans les deux modes, au moteur, à la saisie et dans une note relue.

### 11.16 Ce que l'œil a trouvé sur l'écran et la note

- La fenêtre de calcul du site coupe le texte des valeurs à chaque « ; » et met en indice un mot court qu'elle prend pour un symbole :
  « tige (200 ; −200) » y tombait en deux lignes, « la pression qui lui est… » s'y lisait q_ui l_ui. Textes reformulés, aucun nombre
  changé ; contrôle : chapitre `ecriture`.
- Vue en plan : l'étiquette « AN » de l'axe neutre se pose la dernière, à la première place libre. Avec la raideur corrigée d'une tige,
  elle passait sous la tige (200 ; −200) au cas par défaut ; au calcul manuel, une tige de coin qui se met à tirer faisait se couvrir
  « AN », « T = 4,1 kN » et « m = 56 ». Au calcul manuel, « C = », « T = », « m = » et « mEd » ont plus de places à essayer, et
  l'étiquette des efforts de l'écran peut passer sous la platine ; là où rien ne gêne, chacune reste où elle était. Contrôle :
  `tests/test_pied_poteau_etiquettes.py`, qui regarde aussi la vue du calcul de la note A3 (au calcul manuel, il ne voyait que le plan
  de principe, sans étiquette).

### 11.17 La console comprimée : une longueur pressée comptée une fois

**Avant.** Le moment par mm au nu d'une face, `mEd = ∫p·s dA/l`, se divisait par la somme des longueurs pressées des morceaux de l'aire
efficace. Quand la bande `c` de l'âme dépasse aussi l'about des ailes (`c > (b − tw)/2` : petit profilé, platine épaisse), elle y est
derrière les bandes des ailes et la même longueur comptait deux fois : `mEd` jusqu'à 1,7 fois trop petit, et l'épaisseur `tc` avec.

**Règle.** `l` = la réunion des longueurs pressées le long de la face (`geometrie.longueur_reunie`). Rien ne change quand la bande de
l'âme reste entre les abouts.

**Effet mesuré.** IPE 200, platine 300 × 400 × 40, N = 300 kN, My = 20 kNm : `mEd` 13,8 → 22,1 kNm/m, `tc` 15,2 → 19,6 mm. Sur 1 500 pieds
à petit profilé, 333 sont touchés ; aucun des 807 « vérifiés » ne dépassait `mRd` : la bande `c` y veille.

**Contrôle.** Trois pieds recomptés tranche par tranche le long de chaque face (chapitre `console`).
