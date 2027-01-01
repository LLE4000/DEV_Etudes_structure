# Flambement — moteur `acier/flambement` et module du site

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

> **NOUVEAU CALCUL, À VALIDER PAR LE BUREAU.** L'écran Streamlit `modules/flambement.py` n'a aucun calcul : il
> affiche « Page en construction ». Ce moteur n'est donc pas extrait d'un écran existant, il est **écrit** ici,
> d'après l'EN 1993-1-1 §6.3.1 et l'ANB belge. Le site le dit en tête de chaque résultat et dans chaque fenêtre de
> calcul.

> **DÉFAUT NON CONSERVATIF trouvé à la relecture (07/11/2026) et CORRIGÉ** : la première version prenait la largeur
> des parois des tubes rectangulaires **formés à froid** dans le catalogue, qui y écrit la largeur plate nominale
> b − 2·r_o (r_o = 2t à 3t selon l'EN 10219-2, soit b − 4t à b − 6t). L'EN 1993-1-5 §4.4(2) prescrit **b − 3t** pour
> les parois des RHS, sans distinguer chaud et froid (et la tolérance de l'EN 10219-2 sur r_o, 1,6t à 2,4t pour
> t ≤ 6 mm, rend la largeur plate réelle incertaine). Effet : **72 couples tube × nuance (57 tubes)** classés une classe
> trop bas — 7 en S235, 9 en S275, 29 en S355, 27 en S460, classe de la section, recomptés par
> `tests/test_profiles_catalogue.py` (`docs/acier/PROFILES.md` § 7) — et une aire efficace **jusqu'à 9 % trop forte**
> (SHS 350×350×10 formé à froid en S460 : classe 3 au lieu de 4). *(Audit du 28/11/2026, FC-12 : cet encadré disait
> « 63 tubes », un nombre qu'aucun recompte ne retrouve.)*
> Le moteur prend désormais b − 3t pour tous les tubes rectangulaires (identique au catalogue pour les finis à
> chaud) ; un contrôle à la main et une mutation le gardent. **L'écran Streamlit n'est pas en cause** (il n'a pas
> de calcul de flambement) ; le catalogue partagé reste inchangé — signalé comme besoin commun.

Fichiers : `acier/flambement/` (`normes.py`, `section.py`, `entree.py`, `moteur.py`), le module du site
`api_web/flambement.py`, ses dessins `api_web/dessin_flambement.py`, sa feuille `site/web/css/modules/flambement.css`,
les tests `tests/test_flambement_moteur.py` et `tests/test_api_web_flambement.py`.

## 1. Ce qui est calculé

Une note contient **une ou plusieurs barres**. Chaque barre : un profilé du catalogue (`acier/donnees/profiles.json`,
source unique), une nuance (S235, S275, S355, S460), un effort de compression N_Ed (kN), une longueur L (m) et, **pour
chacun des deux axes**, ses appuis. Trois vérifications — quatre pour un I ou un H, dont la torsion (§ 10) —, la plus
chargée gouverne : c'est celle de la plus petite résistance (toutes comparent le même N_Ed) ; à égalité (barre très courte,
χ = 1), la résistance de la section :

| Vérification | Formule | Référence |
|---|---|---|
| Flambement autour de y-y (u-u) | N_Ed ≤ N_b,y,Rd = χ_y·A·f_y / γ_M1 | §6.3.1.1 éq. 6.46–6.47 |
| Flambement autour de z-z (v-v) | N_Ed ≤ N_b,z,Rd = χ_z·A·f_y / γ_M1 | idem |
| Flambement par torsion (I et H) | N_Ed ≤ N_b,T,Rd = χ_T·A·f_y / γ_M1, N_cr,T sur L_T (§ 10) | §6.3.1.4 |
| Résistance de la section | N_Ed ≤ N_c,Rd = A·f_y / γ_M0 | §6.2.4 éq. 6.10 |

En classe 4, A_eff remplace A partout (éq. 6.11 et 6.48, λ̄ par éq. 6.51).

### D'où vient chaque grandeur

| Grandeur | Source |
|---|---|
| A, I_y, I_z, i_y, i_z, I_u, I_v, i_u, i_v, masse | catalogue `acier/donnees/profiles.json` (propriétés recalculées sur le contour exact, voir `docs/acier/PROFILES.md`) |
| c/t des parois | catalogue (`cf_tf` : semelle, grande aile ; `cw_tw` : âme, petite aile), définitions du Tableau 5.2 ; **tubes rectangulaires : c = b − 3t et h − 3t** (EN 1993-1-5 §4.4(2)), finis à chaud comme formés à froid — voir l'encadré en tête |
| f_y | La table unique du site `acier/materiaux.py` : NBN EN 1993-1-1 ANB:2018 3.2.1(1), **option a** (tableaux 3.3 à 3.12 ANB, la norme de produit), selon le produit (laminé : tableaux 3.3 ANB et 3.4 ANB ; creux fini à chaud : 3.8 ANB et 3.9 ANB ; formé à froid : 3.10 ANB et 3.11 ANB) et l'épaisseur nominale. **f_y de calcul** : celle de la paroi la plus épaisse (t_f, t_w ou t), la plus petite. Laminés, t ≤ 16 / 16–40 / 40–63 / 63–80 mm : S235 235 / 225 / 215 / 215 ; S275 275 / 265 / 255 / 245 ; S355 355 / 345 / 335 / 325 ; S460 (S460N) 460 / 440 / 430 / 410 N/mm². Le module s'arrête à 80 mm (`normes.T_MAX_TABLEAU`) ; un creux formé à froid à 40 mm, un creux S460 fini à chaud à 65 mm (les tableaux s'y arrêtent). Au-delà : **refusé**. |
| I_t, I_w (torsion d'un I ou d'un H) | catalogue `acier/donnees/profiles.json` |
| E, G | 210 000 et 81 000 N/mm² (§3.2.6) ; G : `acier/barre/parametres.py` |
| ε | √(235 / f_y) ; pour la classe et λ̄_p, l'ε de **chaque paroi** avec la f_y de SON épaisseur (Tableau 5.2) |
| Classe en compression pure | Tableau 5.2 : parois internes 33 / 38 / 42·ε, en console 9 / 10 / 14·ε, tubes ronds 50 / 70 / 90·ε², cornières h/t ≤ 15·ε **et** (b + h)/2t ≤ 11,5·ε (classe 3, sinon 4) |
| A_eff (classe 4) | EN 1993-1-5 §4.4, compression uniforme ψ = 1 : λ̄_p = (b̄/t)/(28,4·ε·√k_σ), k_σ = 4 (interne), 0,43 (console) ; ρ = (λ̄_p − 0,22)/λ̄_p² au-delà de 0,673 (interne), (λ̄_p − 0,188)/λ̄_p² au-delà de 0,748 (console) ; A_eff = A − Σ n·(1 − ρ)·c·t. **Cornières** : b̄ = h (la grande aile) pour les deux ailes, comme le prescrit §4.4(2) pour les cornières à ailes égales et inégales. |
| L_cr | par axe : cas types (k = 1 ; 0,7 ; 0,5 ; 1 ; 2 — valeurs **théoriques** d'Euler), coefficient k saisi, longueur saisie ; entre deux articulations, n maintiens équidistants donnent L_cr = L / (n + 1) |
| N_cr | π²·E·I / L_cr² |
| λ̄ | √(A·f_y / N_cr) (et, en contrôle dans la fenêtre de calcul, L_cr / (i·λ₁) avec λ₁ = 93,9·ε) |
| Courbe, α | Tableau 6.2 (choix), Tableau 6.1 (α = 0,13 ; 0,21 ; 0,34 ; 0,49 ; 0,76) — voir §2 |
| φ, χ | φ = 0,5·[1 + α·(λ̄ − 0,2) + λ̄²] ; χ = 1 / (φ + √(φ² − λ̄²)) ≤ 1 (§6.3.1.2) |
| γ_M0, γ_M1 | 1,0 et 1,0 (ANB belge) ; modifiables entre 1,0 et 1,5 |
| Domaine des saisies | 0 ≤ N_Ed ≤ 10⁶ kN ; 0,01 ≤ L ≤ 100 m ; 0,01 ≤ k ≤ 10 ; 0,001 ≤ L_cr ≤ 1 000 m ; 0 à 9 maintiens. Au-delà : **refusé avec un message** (avant la relecture, L = 10²⁰⁰ m ou k = 10²⁰⁰ faisaient déborder le calcul, L = 10⁻³⁰⁰ m divisait par zéro, et une note .stab avec N = 10³⁰⁸ plantait l'affichage) |

### 2. Le choix de la courbe (Tableau 6.2)

| Profilé | Condition | y-y | z-z | S460 |
|---|---|---|---|---|
| Laminés en I et H (IPE, HE, HD, HL, HP, IPN) | h/b > 1,2 ; t_f ≤ 40 mm | a | b | a0 / a0 |
| | h/b > 1,2 ; 40 < t_f ≤ 100 mm | b | c | a / a |
| | h/b ≤ 1,2 ; t_f ≤ 100 mm | b | c | a / a |
| | h/b ≤ 1,2 ; t_f > 100 mm | d | d | c / c |
| Creux finis à chaud (CHS, SHS, RHS — EN 10210) | | a | a | a0 / a0 |
| Creux formés à froid (EN 10219) | | c | c | c / c |
| U (UPE, UPN) | | c | c | c / c |
| Cornières (L, LI) | autour de u-u et v-v | b | b | b / b |

h/b = 1,2 exactement relève de « h/b ≤ 1,2 ». La courbe d n'est jamais atteinte avec le catalogue : les laminés de
t_f > 100 mm sont hors du domaine du module (t > 80 mm), donc refusés avant.

**Cornières** : elles flambent autour de leurs axes **principaux**. L'axe « y » du module est l'axe fort u-u, l'axe
« z » l'axe faible v-v (I_u, I_v, i_u, i_v du catalogue, angle α du catalogue sur le dessin).

## 3. La preuve

`/usr/bin/python3.12 tests/test_flambement_moteur.py` — **143 contrôles, 0 échec** (mesuré le 24/12/2026, avec la torsion
du § 10 ; 130 le 16/11/2026, 114 le 07/11/2026 — aucun test ne tient ce compte : la dernière ligne de la suite fait foi) :

1. **La norme** : f_y selon l'épaisseur (tableaux 3.3, 3.4 et 3.8 à 3.11 ANB, valeurs écrites dans le test), ε, λ₁ = 93,9·ε, Tableau 6.1, chaque ligne du Tableau 6.2, les limites du Tableau 5.2
   (bornes incluses), les deux formules de ρ.
2. **Valeurs publiées** : les coefficients de réduction χ(λ̄) du **tableau 5.5.2 de l'ENV 1993-1-1:1992**
   (« Coefficients de réduction χ », courbes a, b, c, d), repris tels quels par les manuels (ex. b : 0,9641 ; 0,9261 ;
   0,8842 ; 0,8371 ; 0,7837 ; 0,7245 ; 0,6612 ; 0,5970 pour λ̄ = 0,3 à 1,0), et la courbe a0 (α = 0,13 : 0,7253 à
   λ̄ = 1,0) — 49 valeurs à 10⁻⁴. *Les valeurs de a0 viennent des tableaux usuels qui l'ajoutent ; leur source n'a pas
   été relue hors ligne : à recontrôler par le bureau.*
3. **À la main**, sans le moteur : HEA 200 S235 bi-articulé de 4 m (N_cr, λ̄, φ, χ, N_b,Rd sur les deux axes ;
   χ_z = 0,628, N_b,z,Rd = 794,0 kN, η = 63 %) ; λ̄ par L_cr/(i·λ₁) ; IPE 400 S355 de classe 4 (âme c/t = 38,5 >
   42·ε = 34,2, ρ = 0,884, A_eff recalculée) ; cornière L 100×100×10 (axes u, v) ; L 100×65×7 S355 de classe 4
   (b̄ = h) ; SHS 350×350×10 formé à froid S460 (paroi b − 3t = 320 mm, classe 4, A_eff recalculée ; le catalogue
   l'aurait dit de classe 3) ; RHS fini à chaud (b − 3t = la largeur du catalogue) ; longueurs de flambement ; γ_M0
   et γ_M1 ; f_y des profilés épais (HEM 1000 : 16–40 mm ; HL 920×588 : 40–63 mm) ; ε de chaque paroi avec la f_y de
   son épaisseur (HEB 300 S235, IPE 600 S460 ; IPE 600 et IPE 550 S235 : âme de classe 4 avec son ε, de classe 3 avec
   celui de la section).
4. **Parité** avec la seule expression de flambement que l'application Streamlit porte déjà :
   `ec3_buckling_chi` de `modules/choix_profile.py` (option « Vérifier flambement »), chargée telle quelle avec un faux
   `streamlit`. Sur **632 axes** tirés au hasard dans le catalogue (nuances, longueurs, appuis, maintiens), χ, λ̄,
   N_cr et N_b,Rd sont **égaux au bit près** pour les 492 axes de classe 1 à 3 (le moteur écrit les deux lignes de
   φ et χ mot pour mot, `normes.phi_chi`), et à 10⁻¹² en classe 4 (l'écran ne connaît pas A_eff : on la lui passe).
   Le menu des courbes de l'écran (« a0 (0.13) » … « d (0.76) ») est le Tableau 6.1 du moteur.
5. **Domaine** : saisies refusées avec un message (y compris les valeurs démesurées), le calcul aboutit aux bornes
   du domaine sans débordement, hors du domaine du module (t > 80 mm), tubes ronds de classe 4, couverture (courbes
   a0, a, b, c ; classes 1 à 4 ; f_y réduit), tri et « plus léger qui tient » des candidats, avertissements.
6. **Mutations** : 29 altérations plausibles (24/12/2026 : la torsion d'un I retirée, L_T = L_cr,z sans la case, L_T d'une
   console sans 2·L ; les 26 du 16/11/2026 : α, φ, χ ≤ 1, seuil h/b, S460, axes permutés, f_y épais et ses
   paliers, ε et produit de chaque paroi, ρ, N_cr, k, L/n, b̄ des cornières, largeur plate des tubes formés à froid, γ_M1,
   limite de classe, critère des cornières, écriture du refus de 80 mm ; lot B : la décimale qui départage entre 80 et
   80,05 mm, « épaisseur 80,04 mm > 80 mm » (`formats.f_ecart`), et le refus de la table à la virgule, « 40,5 mm »
   (`formats.mm_fr`)) font chacune rougir au moins un contrôle.
7. **Pureté** : le moteur se charge et calcule sous Python 3.12 et 3.13 (celui de Pyodide) dans un processus où
   streamlit, pandas, matplotlib, scipy, reportlab, PIL et fitz sont refusés.

`python3.12 tests/test_api_web_flambement.py` — **241 contrôles, 0 échec** (mesuré le 24/12/2026 ; 213 le 16/11/2026) : l'écran du site affiche ce que le moteur
calcule, et surtout **les chiffres AFFICHÉS** (N_b,Rd et N_c,Rd, λ̄, χ, courbe, f_y, classe, taux du résumé) de
**23 barres variées** — chaque famille (I/H laminés, U, cornières égales et inégales, tubes ronds, carrés et
rectangulaires finis à chaud et formés à froid), chaque nuance, classes 1 à 4, courbes a0 à c, k = 0,5 / 0,7 / 1 / 2,
une barre très courte (η ≈ 0), une très élancée (η = 6 639 %), une pile à la limite (η = 99,9997 % : vert foncé, 100 %,
« Conforme, attention ») — sont égaux à un **calcul refait à la main dans le test, sans le moteur** (catalogue brut et
tableaux de la norme réécrits), et χ, λ̄ à ceux d'`ec3_buckling_chi` de l'écran Streamlit avec la même aire, la même
courbe et le même f_y. Saisies absurdes refusées proprement ; dessins lisibles d'une barre de 1 cm à 100 m.

## 4. Ce qui n'est PAS couvert

- le flambement par **torsion** et par **flexion-torsion** (§6.3.1.4) des U et des cornières : il peut gouverner ; le module
  le **dit**. Un I ou un H, à deux axes de symétrie, n'a que la torsion : elle est vérifiée (§ 10) ;
- un I ou un H tenu sur une **seule semelle** (annexe BB.3.3.1 : il flambe autour d'elle) : le module le **dit** (§ 10) ;
- l'**excentricité des attaches** des cornières (annexe BB.1.2, λ̄_eff) : dit sur les cornières ;
- le **déversement** (§6.3.2) et la **flexion composée** (§6.3.3) : effort normal seul ;
- les **tubes ronds de classe 4** (EN 1993-1-6) : refusés ;
- le moment dû au **décalage e_N** du centre de gravité efficace d'une section de classe 4 non bi-symétrique (U,
  cornière, §6.2.2.5(4)) : dit quand une paroi est réellement réduite ;
- les **sections reconstituées soudées** (PRS, caissons : autres lignes du Tableau 6.2), les barres composées (§6.4),
  les barres à inertie variable ;
- l'option du §6.3.1.2(4) qui permet de **négliger** le flambement si N_Ed/N_cr ≤ 0,04 : non employée (côté sûr ; χ
  vaut de toute façon 1 pour λ̄ ≤ 0,2, ce que le résultat signale) ;
- ~~la note PDF~~ : faite le 31/12/2026 (§ 12).

## 5. Points à trancher par le bureau

- **P-1 · f_y** — **tranché par l'ANB** (lot A, 16/11/2026) : la NBN EN 1993-1-1 ANB:2018, 3.2.1(1), rend l'option a
  normative — f_y de la norme de produit (EN 10025-2 : paliers 16, 40, 63, 80 mm), lue dans la table unique
  `acier/materiaux.py` (tableaux 3.3 à 3.12 ANB). Le tableau 3.1 de l'EN (option b), que le module prenait, n'est pas
  admis en Belgique : il était bien non conservatif de 3 % entre 16 et 40 mm (S355 : 345 au lieu de 355 N/mm²).
- **P-2 · coefficients d'appui** : les cas types emploient les valeurs **théoriques** d'Euler (encastrée–encastrée
  k = 0,5 ; encastrée–articulée 0,7). Un encastrement parfait n'existe pas : la pratique retient souvent 0,65 à 0,7 et
  0,8 à 0,85. Le libellé affiche k, l'aide le rappelle, le coefficient de pratique se saisit (« Coefficient k saisi ») ;
  le bureau peut préférer que les cas types portent les valeurs de pratique.
- **P-3 · cornières** : u-u et v-v, b̄ = h pour les deux ailes en classe 4. Une cornière attachée par une aile
  relève de l'annexe BB.1.2, non couverte.
- **P-4 · paroi des tubes rectangulaires** (relecture du 07/11/2026) : b − 3t pour tous, comme l'écrit l'EN 1993-1-5
  §4.4(2). C'est le côté sûr ; si le bureau admet la largeur plate réelle des formés à froid (b − 2·r_o), il faudra le
  décider en connaissant r_o (tolérance de l'EN 10219-2), et le catalogue partagé devra dire laquelle il écrit.

## 6. Défauts trouvés dans l'écran Streamlit

`modules/flambement.py` n'a pas de calcul. Dans la seule expression de flambement existante,
`modules/choix_profile.py` (option « Vérifier flambement » du choix de profilé, qui n'est pas ce module mais que le
moteur reproduit au bit près pour la prouver), quatre défauts, **non corrigés** (l'écran Streamlit reste inchangé) :

1. **une seule courbe pour les deux axes**, choisie à la main (b par défaut), au lieu du Tableau 6.2 par axe : un
   HEA en flambement autour de z-z (courbe c) est calculé en courbe b — **non conservatif** ;
2. **pas de classe 4** : A au lieu de A_eff (un IPE 400 en S355 est surestimé de 4 %) — **non conservatif** ;
3. **f_y = la nuance**, sans réduction selon l'épaisseur (dès 16 mm, tableau 3.3 ANB) — **non conservatif** pour les
   profilés épais ;
4. **γ_M1 admis dès 0,8** (min_value = 0.8) sous la valeur de l'ANB (1,0) ; et un axe de L_cr nulle est
   **silencieusement ignoré** (`ec3_buckling_chi` rend None) au lieu d'être refusé.

Le module du site refuse ces cas avec un message (γ < 1, L ≤ 0, L_cr ≤ 0) et applique le Tableau 6.2, la classe 4
et la f_y selon l'épaisseur de la table unique (option a de l'ANB, tableaux 3.3 à 3.12 ANB).

## 7. L'écran du site

- **Données** (sections numérotées, repliables) : 1 Barre (nom, famille, profilé, nuance, f_y et classe rappelés),
  2 Effort et longueur, 3 Flambement autour de y-y et 4 Flambement autour de z-z — u-u et v-v pour une cornière —
  (appuis ; maintiens, coefficient ou longueur selon le cas ; L_cr et courbe rappelées), 5 Hypothèses (γ_M0, γ_M1 ;
  rubrique secondaire). Plusieurs barres par note
  (ajouter, copier, supprimer). Une note dont les « barres » ne sont pas une liste est refusée avec un message ; une
  note sans barre est une note neuve.
- **Résultat** : l'avertissement « Nouveau calcul EN 1993-1-1 §6.3.1, à valider par le bureau » en tête, le verdict
  (taux, vérification gouvernante, N_Ed ≤ N_Rd), une ligne par vérification (code couleur du bureau), le profilé sur
  la ligne « Section » ouvre le **sélecteur** (trié par masse, ✓ retenu, ★ le plus léger qui tient, familles en
  puces, creux formés à froid ; un taux de plus de 999 % s'y écrit « > 999 % », la valeur exacte au survol), les
  avertissements du moteur, la masse de la barre. N_Ed s'écrit avec ses milliers séparés, comme les résistances
  (« 12 500 kN »). Une résistance s'écrit au dixième, et plus finement quand N_Ed la touche (`_Rd`, 24/12/2026) : l'écran
  écrivait « 564,36 kN > 564,4 kN » pour une résistance de 564,353 kN, il écrit « > 564,35 kN ». Le résumé de la note (liste des notes, accueil) porte le taux de sa barre la plus chargée et le
  niveau le moins bon de ses barres (« Calcul impossible » dès qu'une barre l'est), comme son statut.
- **Fenêtre de calcul** : hypothèses, tableau des vérifications, puis chaque formule **substituée** (f_y, ε,
  c/t et classe de chaque paroi, λ̄_p, ρ, A_eff, N_c,Rd, puis par axe L_cr, N_cr, λ̄ (deux façons), α et sa règle,
  φ, χ, N_b,Rd, η ; pour un I ou un H, la torsion : L_T, i_0, N_cr,T, λ̄_T, α_T, φ_T, χ_T, N_b,T,Rd, η_T).
- **Dessins** : la **barre** dans ses deux plans de flambement, à l'échelle (largeur réelle du profilé dans le plan ;
  pour une cornière, l'étendue du contour exact selon v autour de u-u et selon u autour de v-v ; textes à l'échelle de
  la barre ou de six largeurs de section pour une barre courte),
  appuis, maintiens, N_Ed, déformée du mode (sinus, cosinus, mode encastré–articulé tan βL = βL ; amplitude
  amplifiée), cote de L_cr entre points d'inflexion ; la **section** à l'échelle (contour exact, hachures, axes de
  flambement et leur courbe, u-u/v-v pour les cornières, cotes, fiche du calcul) ; les **courbes χ(λ̄)** (a0 à d,
  Euler, le point de chaque axe ; un graphique, dit hors échelle par sa vue, « echelle »: false) ; et, à partir de
  deux barres, le tableau **« Toutes les barres »**.

## 8. Audit du 28/11/2026

Un audit indépendant, revu par un vérificateur adverse, a relevé dix-huit constats sur ce module, le choix de profilé,
le catalogue et la Bibliothèque Acier. Aucun n'est un défaut de calcul non conservatif du flambement. Chaque correction
a son contrôle dans `tests/test_audit_flambement_catalogue.py`, sur un cas chiffré, l'ancien et le nouveau résultat
dans son intitulé ; chacun rougit quand on retire la correction (essai fait). Le catalogue, le choix de profilé et la
Bibliothèque : `docs/acier/PROFILES.md` § 8, `docs/acier/CATALOGUE_MOTEUR.md`, `docs/acier/CHOIX_PROFIL_MOTEUR.md` § 9.

### Ce qui a changé ici

- **FC-01 · la vérification gouvernante à égalité.** Le moteur choisissait le plus grand taux, et à égalité la
  première de la liste (y-y). Il choisit désormais la plus petite résistance (les trois taux valent N_Ed / limite, le
  même N_Ed), la section à égalité ; η_max reste le plus grand taux. Effet mesuré : HEA 200 S235 de 4 m à N_Ed = 0 —
  avant « Flambement autour de y-y · N_b,y,Rd = 1 110,6 kN », après « autour de z-z · N_b,z,Rd = 794,0 kN » (la barre
  ne résiste qu'à 794,0 kN) ; à 0,1 m (χ = 1, trois résistances de 1 265,1 kN) — avant y-y, après « Résistance de la
  section ». Hors égalité, rien ne change (300 barres tirées au sort).
- **FC-02 · le résumé de la note.** Il ne retenait que les barres qui ont un taux : la note {HEA 200, HL 920x970}
  se résumait « Conforme 63 % » (liste des notes, accueil) quand l'écran disait « Calcul impossible ». Le niveau est
  maintenant le moins bon des barres, comme le statut de la note ; le taux reste celui de la barre la plus chargée.
- **FC-05 · une note abîmée.** Des « barres » qui ne sont pas une liste (« x », un objet, un nombre) ouvraient en silence
  une note neuve, que l'enregistrement suivant écrivait par-dessus le fichier. Elles sont refusées : « note illisible :
  « barres » doit être une liste de barres », comme la cornière, le bois et le catalogue. Une note sans barre (clé
  absente, nulle, liste vide) reste une note neuve.
- **FC-09 · b − 3t écrit deux fois.** `acier/flambement/section.B_MOINS_3T` et `acier/barre/ec3_classe.B_MOINS_3T`
  portent la même règle (EN 1993-1-5 §4.4(2)). Les deux copies restent — la campagne de mutations de chaque module
  altère la sienne sur son texte — mais elles sont NOMMÉES (le commentaire du flambement nomme l'autre) et un contrôle
  les lie : si l'une change, il rougit.
- **FC-12 · « 63 tubes ».** L'encadré en tête, `docs/site/DEFAUTS_STREAMLIT.md` et un commentaire de `section.py`
  disaient 63 tubes changés de classe par b − 3t ; le recompte donne 72 couples tube × nuance (57 tubes), le nombre de
  `docs/acier/PROFILES.md` § 7, que `tests/test_profiles_catalogue.py` recompte. Le contrôle de l'audit recompte et lit
  les trois écrits.
- **FC-13 · la rubrique 5.** La fiche disait « 5 Méthode », l'écran « Hypothèses » ; la fiche suit l'écran.
- **FC-14 · N_Ed sans séparateur de milliers.** N_Ed s'écrivait par `C.nb` (sans groupement, la règle des champs) à
  côté de résistances groupées : « N_Ed = 12500 kN > N_b,y,Rd = 2 942,5 kN ». Il s'écrit « 12 500 kN » partout où il est
  un résultat (tête, verdict, lignes, fenêtre, vue « Toutes les barres », résumé de la rubrique 2) ; le champ, lui,
  groupait déjà (`C.num`).
- **FC-16 · le sélecteur plafonnait à « 999 % ».** `min(η, 9,99)` faisait lire 999 % une barre à 12 594 %
  (HEA 200, N_Ed = 100 000 kN). Le sélecteur passe le taux entier à la pastille commune, qui écrit « > 999 % » et la
  valeur exacte au survol (la règle de `api_web/commun.PLAFOND_TAUX`). Le contrôle « chaque ligne porte le taux du
  moteur » de `tests/test_api_web_flambement.py` attendait le taux plafonné : le harnais suit.

Photo de référence `tests/reference_refonte/flambement.json` regelée (`--geler flambement` ; la garde n'y voit aucun
écart de calcul) : le cas « effort nul » nomme z-z et N_b,z,Rd = 794,0 kN au lieu de y-y et 1 110,6 kN (FC-01), le
sélecteur de la note neuve écrit « > 999 % » pour IPE 80, 100 et 120 au lieu de « 999 % » (FC-16). Rien d'autre ne
change.

### Audit du 28/11/2026 — choix à trancher par le bureau

- **FC-04 · « 1.000 » est lu 1 (convention de saisie de tout le site).** `api_web/commun.lire_nombre` (et
  `site/web/js/commun.js`, `valeurSaisie`) prennent le point ET la virgule pour séparateur décimal. Effet mesuré, HEA 200
  S235 de 4 m : N_Ed saisi « 1.000 » → 1 kN, taux 0 %, « Conforme », sans message ; « 1 000 » → 1 000 kN, 126 %,
  « Non conforme ». Le champ réaffiche « 1 » et le verdict écrit « N_Ed = 1 kN » : l'erreur se voit, mais le verdict est
  d'abord rendu sur 1 kN. Au catalogue, un filtre « I_y ≥ 1.000 » devient I_y ≥ 1 cm⁴. Refuser l'écriture
  `^\d{1,3}(\.\d{3})+$` serait nuisible : L = « 4.125 » m, k = « 0.700 », γ = « 1.050 » sont des saisies courantes et
  justes. **Décision à prendre** : garder la convention (rien à faire) ; ou émettre un AVIS non bloquant quand le texte
  tapé a la forme « 1.000 » / « 1,000 » (« lu 1 ; pour mille, écrire 1000 ou 1 000 »), dans `commun.lire_nombre` ou le
  routeur ET dans `valeurSaisie` pour les trois formats (R1) — un changement de tout le site, pas de ce module.

- **FC-11 · l'angle α des tubes ronds et carrés** et **FC-15 · le signe moins de la fiche** du catalogue : les corriger
  à l'écran rompt la parité avec l'écran Streamlit (essai fait) ; décision et effet mesuré : `docs/acier/CATALOGUE_MOTEUR.md`
  § 10.

Constats incertains : aucun. Constats écartés : aucun.

## 9. Les saisies relues telles que saisies (lot DH, étape 4 — décision du bureau du 19/12/2026)

Une saisie s'écrit telle que saisie ; une longueur de flambement s'écrit comme les longueurs du choix de profilé.
Avant, un seul formateur (`_m`, deux décimales) servait la longueur SAISIE et la longueur de flambement CALCULÉE, la
bande de l'en-tête écrivait N_Ed à une décimale et le dessin à l'entier dès 100 kN.

- **L** (saisie) : `api_web/flambement._L` = `commun.saisie(x, 2)` — tête des résultats, rubrique 2, liste des barres et
  son infobulle, en-têtes des vues, fenêtre de calcul, ligne de la masse ; le dessin appelle le même écrivain.
- **L_cr** : `api_web/flambement._lcr` = `commun.metres` — la saisie quand la valeur tombe sur le millimètre
  (« 1,0 × 4,005 = 4,005 m », « 4,005 / (2 + 1) = 1,335 m »), deux décimales sinon (« 0,7 × 4,005 = 2,80 m »). Une L_cr
  SAISIE au-delà du millimètre (« 3,1255 ») s'écrit donc « 3,13 m », la règle des longueurs du choix de profilé (qui,
  lui, refuse une telle saisie).
- **N_Ed** (saisie) : `_nEd` = `commun.saisie(x, 0)` (avant, une copie locale de la même écriture : sortie identique,
  vérifiée sur 20 020 valeurs) ; la bande de l'en-tête reçoit un texte déjà écrit, `_nEd_bande` = `commun.saisie(x, 1)`
  (« 500,0 », « 500,125 »), comme la bande des assemblages ; le dessin, `commun.saisie` (« N_Ed = 500,125 kN »), le style
  d'avant gardé pour une saisie ronde (« 500 kN », « 50,0 kN »).
- Le coefficient k reste écrit à trois décimales au plus, comme toute saisie écrite dans un texte du site.

Avant → après (L = 4,005 m, N_Ed = 500,125 kN) : en-têtes « L = 4,00 m · y-y : Lcr 4,00 m » → « L = 4,005 m · y-y : Lcr
4,005 m », bande « 500,1 » → « 500,125 », fenêtre « L_cr,y = k·L = 1,0 × 4,00 = 4,00 m » → « 1,0 × 4,005 = 4,005 m »,
dessin « N_Ed = 500 kN » et « L_cr = 1,0 × 4,00 = 4,00 m » → « N_Ed = 500,125 kN » et « 1,0 × 4,005 = 4,005 m », liste
« P1 · HEA 200 · 4,00 m » → « 4,005 m ». Une saisie ronde s'écrit comme avant : la photo de référence ne change pas.

Garde : l'entrée JUSTIFIES « flambement · L · cr / k·L / Lcr » de `tests/test_saisies_relues.py` est sortie (elle
excusait « 4,00 m » à côté de « L = 4,005 m ») ; un départ en plus (k saisi autour de y, L_cr saisie autour de z) sonde
les deux champs qu'aucun départ ne posait. Les 8 entrées du flambement au registre ne se reproduisent plus (à retirer à
la fusion). Contrôles : `tests/test_api_web_flambement.py` § 14 (dont quatre témoins de mutation : L_cr, L, la bande, N_Ed).

Même étape : la désignation affichée par `designation.ecrite` (en-têtes, menu Profilé — sa valeur garde la clé —,
dessin, résumé : « CHS 114,3×6,3 ») ; le refus d'une paroi de plus de 80 mm dit « hors du domaine de calcul », comme
celui d'un tube rond de classe 4 (« d/t = 52,6 > 90·ε² : EN 1993-1-6, hors du domaine de calcul » — il disait « hors du
champ du module », d/t écrit « :.1f » au pair puis « . » → « , » après coup ; désormais acier.formats.F).

## 10. Le flambement par torsion des I et des H (24/12/2026)

**DÉFAUT NON CONSERVATIF, corrigé.** Le module vérifiait y-y, z-z et la section ; la torsion n'était citée qu'au pied de la
fenêtre de calcul. Or un maintien de l'axe faible raccourcit L_cr,z sans empêcher la barre de se vriller : dès un maintien,
la torsion gouverne souvent. Le « Choix de profilé » du même site la vérifiait déjà.

**La règle** (EN 1993-1-1 § 6.3.1.4, sections à deux axes de symétrie : N_cr = N_cr,T) :

- N_cr,T = (G·I_t + π²·E·I_w / L_T²) / i_0², avec i_0² = i_y² + i_z² ; λ̄_T = √(A·f_y / N_cr,T) (A_eff en classe 4) ;
  courbe de l'axe z ; puis φ, χ et N_b,T,Rd comme pour un axe. Le calcul est celui du choix de profilé,
  `acier/barre/ec3_flambement.py`, **appelé** par `moteur._torsion`, pas recopié.
- **L_T**, la distance entre deux sections tenues en torsion (`entree.longueur_torsion`) : la longueur **entre appuis** par
  défaut, quels que soient les maintiens et le coefficient k ; L_cr,z quand elle est plus longue (barre encastrée–libre : 2·L,
  le bout libre n'est pas tenu). L'encastrement d'un bout n'est pas compté comme un blocage du gauchissement (côté sûr).
- La case **« ces maintiens tiennent aussi la torsion »** (rubrique 4, « L_cr vaut aussi pour la torsion » quand la longueur est
  donnée par k ou saisie) prend L_T = L_cr,z. Elle n'existe que pour un I ou un H dont L_cr,z < L ; elle se vide quand les
  maintiens disparaissent.
- **Case décochée, les maintiens sont supposés AU MILIEU DE L'ÂME.** Fixés sur une seule semelle (des lisses de bardage), ils ne
  tiennent pas la torsion et la barre peut flamber AUTOUR de cette semelle (EN 1993-1-1, annexe BB.3.3.1) :
  N_cr = [π²·E·(I_z·a² + I_w)/L_T² + G·I_t] / (i_0² + a²), a la distance de la semelle tenue au centre. C'est moins que N_cr,T : la
  barre du tableau, 472 kN au lieu de 853, 232 % au lieu de 150 %. Le module ne le vérifie PAS et le dit : sous la case
  (« maintiens au milieu de l'âme »), à l'infobulle des maintiens et au pied du calcul. **À TRANCHER PAR LE BUREAU** : une saisie « sur
  une semelle » et cette vérification.
- Les U et les cornières flambent par **flexion-torsion** : non vérifiée, dite sous leur résultat (§ 4). Les tubes ne sont pas
  concernés.

**Où elle se voit** : la ligne « Flambement par torsion » des résultats et du verdict, sa part de la fenêtre de calcul, le
sélecteur et « le plus léger qui tient » (même moteur), la vue « Toutes les barres », la note, la longueur L_T sous la barre et
le troisième point des courbes χ.

**L'effet mesuré** (avant → après) :

| État | Avant | Après |
|---|---|---|
| IPE A 300 S235, N_Ed = 849 kN, L = 8 m, trois maintiens d'axe faible | 94 %, « Conforme » (N_b,z,Rd = 894,1 kN) | **150 %, « Non conforme »** (N_cr,T = 852,7 kN, λ̄_T = 1,132, χ_T = 0,516, N_b,T,Rd = 564,4 kN) |
| la même, la case cochée (L_T = 2 m) | — | 94 %, « Conforme » : z-z gouverne |
| tous les I et H, 1 à 12 m, un, deux ou trois maintiens : résistance surestimée | 62, 72 et 75 % des barres (jusqu'à × 1,35, × 1,97, × 2,39) | aucune |
| « le plus léger qui tient » (IPE, HEA, HEB ; 5 à 10 m ; un à trois maintiens ; 180 cas) | 55 profilés à plus de 100 % | aucun |
| sans maintien d'axe faible | — | la ligne s'ajoute ; elle ne gouverne que des barres très courtes (× 1,01 au plus) |

Photo de référence `tests/reference_refonte/flambement.json` regelée : la ligne s'ajoute à chaque I et H ; un seul taux
change, « IPE 400, S355, maintiens z » : 19 % (z-z, 2 629,6 kN) → 26 % (torsion, 1 918,1 kN).

**Contrôles** : `tests/test_flambement_moteur.py` (le cas refait à la main, ses bornes, l'accord avec le choix de profilé à
10⁻¹² sur 200 barres tirées au sort, trois mutations) ; `tests/test_api_web_flambement.py` § 15 (l'écran, la case, la fenêtre
dont chaque ligne se refait, le sélecteur, les dessins).

## 11. Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Une grandeur, une écriture** : L et L_cr s'écrivent partout avec deux décimales au moins, dans leur champ aussi (« L 4,00 m » ;
  le champ montrait « 4 ») ; γ_M0 et γ_M1 avec une (« 1,0 ») ; N_Ed telle que tapée jusque dans la bande de l'en-tête
  (« 500 », « 500,125 » — la bande écrivait « 500,0 »), `_nEd_bande` disparaît ; les appuis disent « k = 1,0 », « k = 2,0 »,
  comme la fenêtre de calcul. Le dessin suit (`dessin_flambement`, la part des dessins de l'écran).
- **Les symboles** des en-têtes portent leur indice (« L_cr » abaissé ; ils se lisaient « Lcr »).
- **Les refus tapés** (γ, L, k, L_cr, N_Ed hors bornes) s'écrivent par `acier.ecriture.exacte` et `repete` : la virgule, les
  milliers à l'espace fine, la valeur tapée telle quelle (« nombre attendu, reçu « abc » »), jamais `repr`.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 12. La note PDF (31/12/2026, `api_web/note_flambement.py`)

Après la garde — le sommaire, le verdict et le taux de chaque barre —, une planche A4 paysage par barre. À gauche : la
section cotée et les deux plans de flambement, puis les données. À droite : la section — sa classe, sa résistance —, le
flambement autour de chaque axe, celui par torsion d'un I ou d'un H, chacun avec ses formules, leurs valeurs, puis ce
qu'il compare (« N_Ed = 900 kN ≤ N_b,z,Rd = 1 231,1 kN ») et son taux ; les hypothèses à la fin. Une barre que le calcul
refuse s'imprime avec le motif, à sa place. Preuves : `tests/test_notes_planches.py`, et les gardes des notes
(`docs/TESTS.md`).
