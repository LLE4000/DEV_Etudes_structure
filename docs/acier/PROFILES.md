# Catalogue des profilés métalliques — document de référence

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

*Livré le 04/11/2026. Page « Catalogue profilés » (tuile Acier), source unique
`acier/donnees/profiles.json`, moteur `acier/profiles/`.*

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `acier/donnees/profiles.json` | **la source unique** : 1 419 profilés en 21 familles, dimensions nominales et toutes les propriétés calculées, méta (date, sources, méthodes) |
| `acier/profiles/contours.py` | la construction des contours (congés et arrondis compris), en bibliothèque standard : un écran qui dessine un profilé ne charge pas numpy (30/12/2026) |
| `acier/profiles/geometrie.py` | le moteur de sections, avec numpy : intégration de Green sur ces contours, modules plastiques, aires de cisaillement EC3, torsion de Saint-Venant, gauchissement de Vlasov |
| `acier/profiles/familles.py` | le registre des familles (dimensions, norme, forme, série courante ou non) et `calculer(famille, dims)` |
| `acier/profiles/catalogue.py` | chargeur, colonnes nommées, filtres, tri, préférences enregistrées, forme ancienne pour les consommateurs d'avant |
| `acier/profiles/dessin.py` | le dessin SVG d'une section (contour du calcul, axes, cotes) |
| `modules/tableau_profiles.py` | la page |
| `tools/transcrire_profiles.py` | la transcription (hors production) : lit les dimensions, calcule, contrôle, écrit le fichier et la mesure datée |
| `docs/validation/profiles_transcription_2026-11-04.md` | la MESURE : contrôle croisé contre trois sources publiées, lecture de chaque dépassement |

Familles : IPE, IPE A, IPE O, IPN, HE A, HE B, HE M, HE AA, HL, HD, HP, UPE, UPN,
cornières égales (L) et inégales (LI), tubes ronds / carrés / rectangulaires finis à
chaud (EN 10210) et formés à froid (EN 10219). Profilés **non standard** saisis à
l'écran : PRS (I soudé), caisson, tube rond, plat, rond plein — calculés par le même
moteur, ajoutés au tableau, comparables.

## 2 · D'où viennent les nombres (R2, « aucun nombre de mémoire »)

**Les dimensions** sont des faits normatifs (EN 10365:2017, EN 10056-1:2017, DIN 1025-1,
DIN 1026-1, EN 10210-2, EN 10219-2) relevés dans des paquets publiés, lus comme des
DONNÉES par la transcription (aucun code étranger exécuté) :

- structuralcodes 0.7.3 (fib International, Apache-2.0) : IPE, HE A/B/M, IPN, UPN, UPE, HD, HP, L, LI ;
- steelsnakes 0.0.1a11 (GPL-2.0 — seules les dimensions nominales sont reprises, aucune
  propriété de ce paquet n'est livrée) : HE AA, HL, IPE A, IPE O, IPE 750, cornières
  complémentaires hors liste EN 10056-1 (gamme étendue du lamineur, hors « séries courantes ») ;
  gammes Blue Book EN 10210 / EN 10219 des creux — *le rayon des cinq IPE 750 y était faux
  (17 mm pour 20) : corrigé le 01/12/2026, § 9* ;
- eurocodepy 2027.0.12 (LGPL-3 — listes de tailles seulement) : CHS, SHS, RHS EN 10210.

**Toutes les propriétés sont calculées** depuis ces dimensions, par le moteur :

- A, centre de gravité, I_y, I_z, I_yz, axes principaux (α, I_u, I_v) : formule de Green sur
  le contour fermé, congés et arrondis discrétisés (36 segments par arc) ; U et IPN avec leurs
  semelles coniques (8 % / 14 %), cornières avec congé au talon et arrondis aux bouts ;
- W_el : minimal des deux fibres ; W_pl : axe d'aires égales par bissection ;
- A_v,z, A_v,y : EN 1993-1-1 §6.2.6(3), sans le plancher η·h_w·t_w ;
- I_t : **Saint-Venant** sur le contour exact (fonction de Prandtl, différences finies au
  schéma de Shortley-Weller, pas = épaisseur minimale / 20, erreur +0,12 % au pas t/20 sur le
  rectangle 100 × 10 et +0,05 % sur le cercle de 20 mm au pas R/20, contre les valeurs
  exactes — remesurée le
  28/11/2026 ; la mesure datée du 04/11 écrivait ≈ +0,5 %, que le commentaire du code
  reprenait : audit FC-18, `tests/test_audit_flambement_catalogue.py` rougit au-delà de 0,2 %)
  pour les laminés ; annexe B de l'EN 10210-2 (finis à chaud) ou de l'EN 10219-2 (formés à
  froid) — Bredt, la même formule — pour les creux ; Σ b·t³/3 pour les reconstitués ;
- I_w : I_z·(h − t_f)²/4 pour les I/H (forme des catalogues), Vlasov sur la ligne moyenne —
  à épaisseur variable pour les UPN — pour les U ; non défini pour les cornières ;
- masse : A × 7 850 kg/m³ ; surface : périmètre extérieur ; c/t de classification.

**Conventions retrouvées sur les aires publiées** (la mesure le prouve) : IPN, t_f à b/4 de
l'axe ; UPN 50–300, t_f à b/2 du bout d'aile ; UPN 320–400, t_f au milieu de la partie inclinée.

## 3 · Le contrôle croisé (la mesure datée)

306 comparaisons famille × propriété × source contre les valeurs publiées de steelsnakes
(ArcelorMittal, Blue Book), eurocodepy et steel-sections. Dix-sept dépassements de
tolérance, chacun lu et écrit dans le rapport ; aucun ne corrige une valeur à la main (RV2) :

- **arrondis de la source** (W_el,z publié à l'unité : « 4 » pour 3,69 ; i_y à une décimale) ;
- **erreurs de la source** (L 200 × 200 × 16 : I_y publié 2 430, calcul à la main 2 342 —
  chiffres inversés ; L 110 × 110 × 14 : masse publiée incohérente avec l'aire publiée ;
  HL 1100 : rayon 30 incompatible avec la masse publiée, **corrigé à 20 et dit dans la fiche**) ;
- **méthodes différentes, la nôtre retenue** : I_t des HE AA et HD légers (la formule
  empirique des catalogues surestime le terme de congé de 8 à 10 % pour r/t_f ≈ 2,5 ;
  la solution exacte est sécuritaire pour le déversement) ; W_pl,z des grands UPE (axe
  d'aires égales dans l'âme, calcul à la main 220 cm³ pour UPE 400 contre 191 publié) ;
  A_v,z des creux (eurocodepy n'emploie pas A·h/(b + h) de la norme).

Deux contrôles indépendants dans les tests : les 90 profilés du corrigé de référence des
assemblages (`acier/donnees/bibliotheques.json`, transcrit d'un moteur JS indépendant)
ont les **mêmes dimensions** que le catalogue sur tous les profilés communs (≥ 80) ; les
48 profilés que l'application portait avant (`tests/ref_profiles_legacy.json`) sont
retrouvés à 1 % près.

## 4 · La page

Une vue, trois formats (R1) : barre d'outils (🏠 Accueil, 💾 Garder par défaut, ↩ Rétablir,
« Séries courantes seulement », Toutes les familles / Aucune) ; pastilles de familles par
groupe (I/H, U, L, creux) avec le nombre de profilés ; recherche (« ipe200 », « 100x100 »)
; tri par n'importe quelle propriété ; trois filtres numériques (propriété, min, max —
« I_y ≥ 1 500 cm⁴, masse ≤ 30 kg/m ») ; colonnes au choix par groupe (39 propriétés :
dimensions, section, flexion y, flexion z, torsion, axes principaux, position,
classification), les colonnes vides pour les familles affichées se masquent ; le
tableau (clic sur une ligne → fiche, clic sur un en-tête → tri, recherche et plein écran
du tableau, export CSV) ; la fiche (dessin SVG à l'échelle avec axes et cotes, toutes les
propriétés avec unités et définitions au survol, méthode de I_t, export JSON) ;
comparaison de deux à cinq profilés ; profilé personnalisé ; « Méthode et sources ».

![Catalogue, PC](images/catalogue_pc.png)

![Catalogue, profilé personnalisé](images/catalogue_personnalise.png)

*Tablette : `images/catalogue_tablette.png` ; téléphone : `images/catalogue_telephone.png`
(captures du 04/11/2026, `tools/captures_profiles.js`).*

**Préférences.** « Garder par défaut » écrit `acier/donnees/preferences_profiles.json`
(familles, colonnes, tri, courants seulement) : c'est le réglage d'ouverture pour tout le
monde (fichier versionné = défaut du bureau). Sur Streamlit Community Cloud, le fichier
écrit vit jusqu'au redéploiement : pour un défaut durable, on le commit.

**Nombres.** Le tableau affiche les nombres au format du navigateur (fr-BE : espace des
milliers, virgule) et aux décimales de la colonne ; la fiche et les comparaisons en
français fixe.

## 4 bis · Sur le site : la Bibliothèque Acier (BIB5, 10/11/2026)

Sur le site Stab Méthodes, le catalogue se consulte dans la **Bibliothèque Acier** (page `bibliotheque-acier`,
`api_web/biblio_acier.py`, rubrique « Profilés » ; `docs/site/BIBLIOTHEQUES.md` § 2.3 et lot BIB5) : familles en
pastilles, recherche, séries courantes, trois filtres numériques, tri (sélecteur ou clic sur un en-tête), colonnes au
choix, lignes ; un clic sur une ligne ouvre le profilé (vignette et propriétés principales dans la bande), « Fiche du
profilé » montre la section à l'échelle, TOUTES ses propriétés et leurs formules ; « le plus léger qui satisfait les
filtres » est nommé. Rien n'y est refait : la liste, les colonnes, les valeurs écrites, le plus léger et les formules
sont ceux du module du site « Catalogue des profilés » (`api_web/catalogue.py` → `acier/profiles/consultation.py`), et
`tests/test_api_web_bibliotheque_acier.py` vérifie que les lignes de la bibliothèque sont, cellule par cellule, celles
du module, et leurs nombres ceux de `profiles.json` relu à part. Le module « Catalogue des profilés » est **masqué** de
l'accueil (sa page et ses notes restent ouvrables) ; ce qu'il garde en propre — profilés personnalisés (PRS, caisson,
tube, plat, rond), comparaison de deux à cinq profilés, export en texte — n'est pas (encore) dans la bibliothèque :
`docs/site/BIBLIOTHEQUES.md`, lot BIB5, « Ce qui reste ».

*Révision du 01/12/2026 — la rubrique refondue* (`api_web/biblio_profils.py` ; `docs/site/BIBLIOTHEQUES.md` § 2.3, même
date) : une barre compacte (recherche, séries courantes, menus « Filtres » et « Affichage », ce qui est posé en
pastilles), un APERÇU du profilé choisi à côté du tableau — sa section cotée de toutes ses dimensions (le dessin du
catalogue en mode « complet » : r d'un U, r₁ et r₂ d'un IPN, d'un UPN, d'une cornière, r_ext et r_int d'un creux), A, I,
W_el, W_pl, i sur les deux axes —, et « Agrandir la fiche » (toutes les propriétés et leurs formules, les absentes dites
avec leur raison, la remarque `note` du profilé, les sources). Les valeurs, la liste et le tableau ne changent pas.

## 5 · Consommateurs branchés sur la source unique (R2)

`modules/choix_profile.py` (choix de profilé EC3), `plancher/charges/bibliotheque.py`
(filières du plancher), `tests/test_charges_plancher_repartiteurs.py` et
`tests/test_assemblages_bibliotheques.py` lisent `catalogue.legacy()` — la forme de
l'ancien `profiles_test.json`, retiré du dépôt (son contenu vit dans
`tests/ref_profiles_legacy.json` comme référence de non-régression). La bibliothèque des
assemblages garde ses 90 dimensions (copie TENUE par le test de croisement).

## 6 · Tests

- `test_profiles_geometrie.py` (34) : rectangle, cercle, tube (formes fermées) ; congés ;
  Saint-Venant contre la série exacte du rectangle (aligné ou non sur la grille) et le
  cercle ; I/H, U (centre de cisaillement e = 3·b'²·t_f/(6·b'·t_f + h'·t_w) dérivé dans le
  test, I_w classique), L ; HEA 100, IPN 200, UPN 200/400, SHS 100 × 5 (EN 10210 et
  10219), CHS, PRS, PLAT, ROND ; pureté (numpy seul) ; numpy refusé, chaque famille du
  catalogue se dessine encore.
- `test_profiles_catalogue.py` (27) : contenu, cohérence fichier = moteur (24 tirés au
  sort), 48 profilés d'avant, 90 dimensions du corrigé, chargeur (recherche, filtres, tri,
  forme ancienne, préférences sur fichier temporaire, formatage).
- `test_tableau_profiles_ecran.py` (AppTest) : ouverture, recherche, filtre, tri,
  familles, colonnes, fiche, comparaison, personnalisé (et dimensions impossibles),
  préférences (fichier temporaire), exports, Accueil, clés.
- `test_navigation_accueil.py` (AppTest) : chaque page ouverte par `?page=` puis
  🏠 Accueil → accueil, paramètre d'URL effacé.
- `tools/captures_profiles.js` : états defaut, recherche, filtre, fiche, perso aux
  largeurs 1440 / 1280 / 1024 / 390 — aucun débordement, tableau et dessin visibles,
  compteur réduit, fiche attendue.

## 7 · Limites, dites

- I_t des sections ouvertes : solution exacte de Saint-Venant, pas la formule empirique
  des catalogues — jusqu'à 10 % d'écart sur HE AA / HD légers, du côté sûr.
- I_w des cornières non défini ; A_v des cornières et des pleins non définis (EC3 ne les
  donne pas).
- Les gammes de creux sont des listes de tailles (EN 10210 continentale ∪ Blue Book,
  EN 10219 Blue Book) : la disponibilité réelle est celle du fournisseur.
- Pas de classification de section ici (elle dépend de f_y) : les élancements c/t sont
  donnés, le classement reste au module qui vérifie.
- **Tubes rectangulaires et carrés : le c/t du catalogue est la largeur PLATE nominale**,
  (b − 2·r_o)/t et (h − 2·r_o)/t, r_o le rayon extérieur de la norme du tube. Finis à chaud
  (EN 10210, r_o = 1,5·t), c'est exactement le b − 3t que l'EN 1993-1-5 §4.4(2) prend pour la
  paroi d'un tube. **Formés à froid (EN 10219, r_o = 2·t, 2,5·t ou 3·t selon t), il est PLUS
  PETIT que (b − 3t)/t, de 1 à 3, sur les 233 tubes du catalogue** (RHS-F et SHS-F) : un
  classement qui le lirait tel quel donnerait une classe trop basse, du côté dangereux. Mesuré
  (10/11/2026) en compression pure, classe de la pire paroi : 7 tubes changent de classe en
  S235, 9 en S275, 29 en S355, 27 en S460. Le module Flambement prend b − 3t pour TOUS les
  tubes (`acier/flambement/section.py`, `B_MOINS_3T`) ; tout autre module qui classe un tube
  formé à froid doit faire de même. (Relevé : `docs/site/DEFAUTS_STREAMLIT.md`, « Le catalogue
  des profilés partagé » ; les valeurs du catalogue ne changent pas — c'est la largeur plate
  publiée, la lire comme une largeur de paroi EC3 est l'erreur ; `tests/test_profiles_catalogue.py`
  recompte ces nombres et rougit si ce paragraphe ne les dit plus.) Depuis le 28/11/2026 (audit,
  FC-03), l'écran le DIT : l'aide des colonnes c_f/t_f et c_w/t_w, et, pour chaque formé à froid,
  une note sous la ligne de la fenêtre et de la fiche de la Bibliothèque, avec le (b − 3t)/t que
  lit le module Flambement (RHS 200x100x8 formé à froid : 7,50 au catalogue, 9,50 en b − 3t).
- **Cornières inégales : pas de cornière inégale sous L 100x65** (la famille LI va de
  L 100x65x7 à L 250x90x16, 36 profilés). Des tailles courantes de l'EN 10056-1 manquent sans
  doute (60x40, 75x50, 80x60, 100x50, 100x75, 125x75, 200x150… : liste de mémoire, à confirmer
  sur le texte de la norme avant toute transcription). Des 18 cornières de la bibliothèque des
  assemblages (`acier/donnees/bibliotheques.json`), 17 sont au catalogue avec les mêmes
  dimensions ; une est absente du catalogue : L100x75x8. Le module Flambement ne peut donc pas
  la vérifier. `tests/test_audit_flambement_catalogue.py` croise les 18 et rougit si une autre
  manque, si une diverge, ou si cette liste ne la nomme plus (audit du 28/11/2026, FC-08).
- **« d âme » des IPN** : h − 2·t_f − 2·r avec le t_f nominal, mesuré à b/4 — la valeur
  conventionnelle. La semelle conique est plus épaisse contre l'âme : l'âme droite du contour
  exact est plus courte de 1,3 à 2,3 % (IPN 200 : 159,1 mm pour 162,4). c_w/t_w en ressort un
  peu plus grand, du côté sûr ; d_ame n'entre dans aucun calcul. L'aide de la colonne le dit
  (audit, FC-10). Pour les IPE, HE…, d_ame est exact.
- **Angle α d'un tube rond ou carré** : I_u = I_v, tout axe est principal ; le fichier écrit
  0° pour 370 tubes et 90° pour 173 (CHS 168.3x8 : 90,0°), selon le bruit numérique de
  I_y − I_z, et les écrans l'affichent tel quel. Aucun calcul ne le lit (le Flambement et le
  dessin ne prennent α que pour les cornières). Le corriger est un choix du bureau (audit,
  FC-11 — `docs/acier/CATALOGUE_MOTEUR.md` § 10).
- **Méthode de I_t des creux formés à froid** : le fichier livré écrit « Bredt, EN 10210-2
  annexe B » pour tous les creux rectangulaires ; la norme de produit d'un formé à froid est
  l'EN 10219-2 (même formule à son annexe B). La fenêtre de calcul cite la bonne norme et
  `familles.calculer` l'écrit ; le texte du fichier suivra à sa prochaine transcription (audit,
  FC-17 — le script de transcription a besoin des paquets sources, absents du dépôt).
- Pas de HE heavy (HE 1000 × 393…), ni UAP, ni T, ni Z/Sigma formés à froid.

## 8 · Audit du 28/11/2026

Ce qui a changé au catalogue et dans ses écrans (Catalogue des profilés, Bibliothèque Acier), chaque correction tenue
par `tests/test_audit_flambement_catalogue.py` (un contrôle par constat, l'ancien et le nouveau résultat dans son
intitulé, chacun rougit quand on retire la correction) :

- **FC-03** c/t des creux formés à froid : la largeur plate est dite, et le (b − 3t)/t de l'EC3 écrit (§ 7). Les
  valeurs du fichier ne changent pas.
- **FC-08** cornières : la limite et l'absente de la bibliothèque des assemblages écrites (§ 7), le croisement testé.
- **FC-10** d_ame des IPN : l'aide dit la valeur conventionnelle (§ 7).
- **FC-15** le signe moins dans la fenêtre de calcul : « −40,2 mm » (y_s de l'UPN 200), comme les valeurs substituées ;
  `CAT.formater` garde le trait d'union pour la fiche (parité avec l'écran Streamlit) et les exports.
- **FC-17** I_t des formés à froid : EN 10219-2 annexe B (§ 7).
- **FC-18** l'erreur de Saint-Venant au pas t/20 : +0,12 %, la même au code et ici (§ 2).

Le contrôle de `tests/test_api_web_catalogue.py` qui comparait le résultat des formules à l'écriture brute de
`CAT.formater` (« -40,2 ») suit (le harnais suit : il décrivait l'ancien texte). La photo de référence
`tests/reference_refonte/catalogue.json` est regelée (`--geler catalogue`, écran seul : les définitions de la fenêtre
« Méthode et sources » reprennent les nouvelles aides de FC-03 et FC-10) ; aucune valeur du catalogue ne change.

### Audit du 28/11/2026 — choix à trancher par le bureau

- **FC-11 · l'angle α des tubes ronds et carrés** et **FC-15 · le signe moins de la fiche** : les écrire autrement à
  l'écran (« — », « − ») rompt la parité avec l'écran Streamlit ; décision et effet mesuré :
  `docs/acier/CATALOGUE_MOTEUR.md` § 10.
- **FC-04 · « 1.000 » lu 1** dans les filtres, une convention de saisie de tout le site — `docs/acier/FLAMBEMENT_MOTEUR.md`
  § 8.

## 9 · Les cinq IPE 750 : r = 20 mm (01/12/2026)

Le rayon de congé des IPE 750 × 134, × 147, × 173, × 196 et × 220 était celui de la source des dimensions (steelsnakes,
17 mm) ; le fabricant (ArcelorMittal, *Sections and Merchant bars* 2024-1, p. 48) imprime **20 mm**, et d = 679 mm qui le
confirme. Corrigé dans la source partagée `acier/donnees/profiles.json`, **dans un commit à part** de la refonte de
l'écran : r = 20 pour les cinq, toutes leurs propriétés **recalculées** par la méthode du dépôt
(`tools/transcrire_profiles.py --corriger` → `recalculer` → `familles.calculer`, I_t par Saint-Venant) — aucune valeur
du fabricant recopiée —, noms et rangs gardés, la remarque `note` de chacun dit l'ancien rayon et la source, la méta passe
à la **version 2 du 01/12/2026** avec sa trace `corrections`. Effet : I_y du 750 × 134 150 708 → 151 899 cm⁴ (fabricant
151 890), I_t 119,66 → 124,67 cm⁴ (124,90), A_v,z 95,89 → 97,78 cm² (97,77) ; les 1 414 autres profilés identiques.

Le tableau des écarts grandeur par grandeur (site avant / après / fabricant / écart / cause), les trois écarts qui restent
et leur cause (A imprimé avec r = 17 : incohérence interne du catalogue ; I_w : I_z des semelles seules chez le fabricant,
I_z entier ici, + 0,3 à + 0,4 % ; i tronqués), l'incidence sur le déversement et sur les modules : la mesure datée
`docs/validation/profiles_ipe750_2026-12-01.md`. Tenu par `tests/test_profiles_ipe750.py` (ancien → nouveau des cinq,
empreinte des 1 414 autres, recalcul par la méthode, écarts au fabricant, mutations). Photos de référence regelées avec la
raison écrite : `catalogue`, `flambement`, `profil` ; `tests/test_barre_ec3_section.py` suit (V_pl,z,Rd de
l'IPE 750 × 147 en S235 : 1 369,4 → 1 395,0 kN).

**À trancher par le bureau** : la méthode de I_w des sections en I (§ 2 : I_z·(h − t_f)²/4 avec I_z entier) donne
+ 0,3 à + 0,4 % sur I_w par rapport aux catalogues de fabricant (I_z des semelles), + 0,05 à + 0,14 % sur M_cr pour les
IPE 750 — légèrement non conservatif, inchangé dans ce lot (un changement de méthode touche tout le catalogue).

## 10 · I_t : un nœud de la grille posé sur le contour est le bord (24/12/2026)

**Le défaut, NON CONSERVATIF.** Un nœud de la grille de Saint-Venant tombé exactement sur une arête du contour comptait dans la
section avec un pas entier jusqu'au bord : la paroi s'épaississait d'un pas. I_t était trop grand de 0,2 à 4,8 % pour quatorze
profilés (HEB 160 : 32,04 pour 31,26 cm⁴ ; HEAA 1000 : 402,9 pour 384,2), M_cr de 0,2 à 1,5 %.

**La règle.** φ = 0 au contour : un nœud à moins de 10⁻⁹ mm d'une arête est le bord (`acier/profiles/geometrie._noeuds`). Et le
contour de torsion d'une cornière borne l'arrondi r₂ à l'épaisseur (`familles.contours_torsion` ; L 45×45×3, 65×65×4, 75×75×4,
90×90×5 : le contour se recoupait) ; A, I et W gardent le r₂ nominal.

**L'effet.** Le SEUL I_t de 22 lignes change, seize de 0,2 à 4,6 %, six au cinquième chiffre ; rien d'autre. Les quinze profilés en I
encadrés par deux énergies sont entre leurs bornes à 0,1 % près ; M_cr d'un IPE 360 (cas L17a) : 221,09 kN·m pour 221,1 par
LTBeamN (avant : 223,33). Le tableau : `docs/validation/profiles_torsion_2026-12-24.md` ;
tenu par `tests/test_profiles_torsion.py` (le calcul à la main du HEB 160, aucun nœud sur une arête pour les 540 profilés ouverts,
I_t à moins de 0,5 % quand le pas change de ± 3 %, l'outil refait le fichier à l'octet).

## 11 · Une série laminée a un seul congé (24/12/2026)

- **HL 1000 × 883 et × 976** : r = 30 mm au lieu de 20, comme toute la série (fabricant : r = 30, d = 868 mm). La règle qui ramène
  les HL 1100 à 20 mm se faisait sur la hauteur et prenait ces deux-là ; elle se fait par le nom
  (`tools/transcrire_profiles.dims_hl`). A 1 121,0 → 1 125,3 et 1 237,1 → 1 241,4 cm² ; 880,0 → 883,4 et 971,1 → 974,5 kg/m ;
  d 888 → 868 mm.
- **L 75 × 75 × 6 et × 8** : r₁ = 9 mm au lieu de 10 (EN 10056-1, ISO 657-1 tableau 1), r₂ = 4,5 ; A 8,747 → 8,727 et
  11,467 → 11,447 cm² (publié 8,73 et 11,4). Dans le module Cornière d'appui, r₁ entre dans le bras de levier de l'aile
  (X + dx − e − r₁) : le taux de ces deux cornières monte de 0 à 3,8 % (81 cas essayés, un verdict change : 97,4 → 100,7 %).
- **La règle de contrôle** (`tests/test_profiles_catalogue.py` § 4 bis) : dans chacune des 57 séries en I et H, un seul r et un seul
  d = h − 2·t_f − 2·r (à 2 mm) ; dans chaque série de cornières, un seul r₁ et un seul r₂. Restent cinq cornières à relire sur
  l'EN 10056-1, gardées telles quelles : L 70x70x8 (r₁ = 10, la série 9), L 110x110x10, x11, x12 et x14 (13, la série 12) ; effet
  possible 0,1 à 0,2 % sur l'aire.

Les tableaux : `docs/validation/profiles_rayons_2026-12-24.md`.
