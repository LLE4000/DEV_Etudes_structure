# Résistance des barres : le contre-calcul — 01/12/2026

*Mesure datée du 01/12/2026. Elle ne se réécrit pas : une correction s'y porte en révision datée, dans un commit à part.
Base : branche de travail `rb-barres`, partie de f02c241 (branche `claude/refonte-bibliotheques`). Rien n'est poussé.*

> **Révision du 02/12/2026.** La rubrique a été refondue (docs/site/BIBLIOTHEQUES.md § 2.3, révision du 02/12/2026) : le
> fer à béton n'y porte plus ni l'hypothèse d'ancrage l_bd ni le cisaillement d'un joint de reprise (`interface.py` a
> quitté le dépôt), la tige de coffrage n'y porte plus de cisaillement « à vérifier » ni les cônes d'escalade. Les
> valeurs de ce contre-calcul qui restent affichées n'ont pas changé ; la règle du bureau, le facteur 1,5 et le
> contre-calcul des valeurs nouvelles (caractéristiques, admissibles du Bureau) : `barres_refonte_2026-12-02.md`.

La rubrique « Barres » de la Bibliothèque Acier (`api_web/biblio_barres.py`, docs/site/BIBLIOTHEQUES.md § 2.3, révision du
01/12/2026) affiche trois familles. Chaque valeur affichée est ici **recalculée à part** : les formules réécrites dans un
script hors du dépôt, qui n'importe aucun moteur pour calculer et ne lit l'écran (`api_web.biblio_acier.consulter`) que
pour comparer. Les mêmes valeurs attendues sont écrites, indépendamment du code, dans
`tests/test_barres_resistance_moteur.py` et `tests/test_api_web_bibliotheque_barres.py`.

## 1. Les sources

Les documents du fabricant et des producteurs sont gardés HORS du dépôt ; seules les valeurs utiles sont écrites dans le
code, avec leur page.

| Source | Ce qui en est lu | Où, dans le dépôt |
|---|---|---|
| EN 1993-1-8:2005, tableau 3.1 | f_yb, f_ub des classes 4.6 à 10.9 (la désignation : f_ub = 100 × premier nombre, f_yb = f_ub × second / 10) | `acier/tiges.py` (`CLASSES`, `f_ub`, `f_yb`) |
| EN 1993-1-8:2005, tableau 3.4 | F_t,Rd = k₂ · f_ub · A_s / γ_M2 (k₂ = 0,9) ; F_v,Rd = α_v · f_ub · A_s / γ_M2, α_v = 0,6 (4.6, 5.6, 8.8), 0,5 (4.8, 5.8, 6.8, 10.9) dans le filetage ; interaction F_v,Ed / F_v,Rd + F_t,Ed / (1,4 · F_t,Rd) ≤ 1 | `acier/resistances.py` (non modifié), `acier/tiges.ALPHA_V`, `acier/boulonnerie.verifier` |
| EN 1993-1-8:2005 §3.6.1(3), (4) | filet taillé non conforme à l'EN 1090 : × 0,85 ; trous à jeu normal | `acier/tiges.FILETAGES`, `applicabilite` |
| ANB belge de l'EN 1993-1-8 | γ_M2 = 1,25 | `acier/soudures/criteres.GAMMA_M2` |
| EN ISO 898-1 ; profil de base ISO (ISO 68-1) | H = (√3/2) · P, d₂ = d − 0,75 H, d₃ = d − 1,25 H − H/6, A_s = π/4 · ((d₂ + d₃)/2)², trois chiffres significatifs | `acier/tiges.geometrie` |
| Pas gros ISO (ISO 261) | M12 à M36 : `acier/boulonnerie.PAS` ; M8 1,25 · M10 1,5 · M14 2 · M18 2,5 · M33 3,5 : deux tables publiées concordantes (bd-warehouse 0.4.0 ; BOSL2, table des pas gros) | `acier/tiges.PAS_EN_PLUS` |
| A_s, seconde vérification | `acier/donnees/bibliotheques.json` (M12 à M36) ; blue-prints 0.8.0 (`BoltSize`) ; eurocodepy 2027.0.13 (`Bolts.Diameters.Athread`) | `tests/test_barres_resistance_moteur.py` |
| DYWIDAG, brochure « DYWIDAG Form Ties » (anglais, PDF du 27/05/2026, téléchargement du 26/05/2026, concrete.dywidag.com) | p. 3 : la gamme (Ø, nuance, « Max Load », « Working Load », masse, « f_tk = 1,100 N/mm² ») ; p. 5 : l'arrachement ; p. 7 à 10 : les accessoires ; p. 12 et 15 : le cisaillement, les cônes d'escalade | `acier/dywidag.py` |
| Riva Acier, « Aciers pour béton armé soudables en barres à verrous », édition 04/2021 | p. 2 et 3 : BE 500 S, R_e,réel 500 MPa, R_m,réel 550 MPa, R_m/R_e ≥ 1,08, A_gt ≥ 5,0 %, diamètres 8 à 40 | `beton/bibliotheque/fers.RIVA_BE500S` |
| SPW, memento technique Qualiroutes 4.24 « Armatures pour béton armé », décembre 2020 | p. 4 : BE 500 S = acier à haute ductilité | `beton/bibliotheque/fers.NUANCES` |
| EN 1992-1-1:2004 | tableau 2.1N (γ_s = 1,15) ; tableau 3.1 (f_ctm = 0,30 · f_ck^(2/3), f_ctk,0,05 = 0,7 · f_ctm) ; §3.1.6(2) (α_ct = 1) ; §8.4.2 (f_bd = 2,25 · η₁ · η₂ · f_ctd, η₂ = (132 − Ø)/100 au-delà de Ø 32) ; §8.4.3 (l_b,rqd = (Ø/4) · σ_sd / f_bd) ; §6.2.5 éq. (6.25), μ = 0,5 / 0,6 / 0,7 / 0,9, 45° ≤ α ≤ 90° | `beton/bibliotheque/ancrages.py` (non modifié), `beton/bibliotheque/interface.py` |
| Méthode du bureau | γ_s = 1,5 sur des efforts de service (« coefficient acier ELS » des modules Poutre, Dalle, Prédalle) | `beton/donnees/consultation.GAMMA_S_BUREAU` |

## 2. Tige filetée — géométrie, A_s, résistances (classe 8.8, filet roulé, γ_M2 = 1,25)

d₂, d₃, d_s en mm ; A_s en mm² ; F en kN. « Calcul » : la formule réécrite ; « écran » : ce que la matrice affiche.

| Tige | P | d₂ | d₃ | d_s | A_s exacte | A_s retenue | F_t,Rd calcul | F_t,Rd écran | F_v,Rd calcul | F_v,Rd écran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M8 | 1,25 | 7,188 | 6,466 | 6,827 | 36,61 | 36,6 | 21,08 | 21,08 | 14,05 | 14,05 |
| M10 | 1,50 | 9,026 | 8,160 | 8,593 | 57,99 | 58,0 | 33,41 | 33,41 | 22,27 | 22,27 |
| M12 | 1,75 | 10,863 | 9,853 | 10,358 | 84,27 | 84,3 | 48,56 | 48,56 | 32,37 | 32,37 |
| M14 | 2,00 | 12,701 | 11,546 | 12,124 | 115,44 | 115 | 66,24 | 66,24 | 44,16 | 44,16 |
| M16 | 2,00 | 14,701 | 13,546 | 14,124 | 156,67 | 157 | 90,43 | 90,43 | 60,29 | 60,29 |
| M18 | 2,50 | 16,376 | 14,933 | 15,655 | 192,47 | 192 | 110,59 | 110,59 | 73,73 | 73,73 |
| M20 | 2,50 | 18,376 | 16,933 | 17,655 | 244,79 | 245 | 141,12 | 141,12 | 94,08 | 94,08 |
| M22 | 2,50 | 20,376 | 18,933 | 19,655 | 303,40 | 303 | 174,53 | 174,53 | 116,35 | 116,35 |
| M24 | 3,00 | 22,051 | 20,319 | 21,185 | 352,50 | 353 | 203,33 | 203,33 | 135,55 | 135,55 |
| M27 | 3,00 | 25,051 | 23,319 | 24,185 | 459,41 | 459 | 264,38 | 264,38 | 176,26 | 176,26 |
| M30 | 3,50 | 27,727 | 25,706 | 26,716 | 560,59 | 561 | 323,14 | 323,14 | 215,42 | 215,42 |
| M33 | 3,50 | 30,727 | 28,706 | 29,716 | 693,55 | 694 | 399,74 | 399,74 | 266,50 | 266,50 |
| M36 | 4,00 | 33,402 | 31,093 | 32,247 | 816,72 | 817 | 470,59 | 470,59 | 313,73 | 313,73 |

- Les **91 cases** de la matrice (13 tiges × 7 classes), F_t,Rd et F_v,Rd : **0 écart** entre le calcul réécrit et l'écran.
  Filet taillé non conforme : chaque case × 0,85 (M20 8.8 : 119,95 / 79,97 kN), 0 écart.
- L'arrondi de A_s à trois chiffres significatifs (la présentation des sections nominales de l'EN ISO 898-1) : il redonne
  les treize valeurs de `bibliotheques.json` et des deux tables publiées. Garder la valeur exacte changerait au plus de
  0,4 % les résistances (M14 : 115,44 contre 115 mm² ; M24 : 352,50 contre 353 mm², soit 203,04 contre 203,33 kN en
  8.8) — la règle est fixée et testée (`CHIFFRES_A_S`, et sa mutation).

**La recette « Vérifier une tige »** (η écrits avec trois décimales ; η ≤ 1 en précision complète) :

| Tige, filet | F_v,Ed / F_t,Ed (kN) | F_v,Rd / F_t,Rd (kN) | η cisaillement | η traction | η interaction | Verdict |
|---|---|---|---:|---:|---:|---|
| M16 8.8, roulé — courant | 30 / 45 | 60,288 / 90,432 | 0,498 | 0,498 | 0,853 | conforme |
| M20 8.8, roulé — limite | 47,04 / 98,784 | 94,08 / 141,12 | 0,500 | 0,700 | **1,000** | conforme |
| M20 8.8, roulé — limite en traction | 0 / 141,12 | 94,08 / 141,12 | 0,000 | **1,000** | 0,714 | conforme |
| M20 8.8, roulé — dépassement | 75 / 50 | 94,08 / 141,12 | 0,797 | 0,354 | **1,050** | non conforme |
| M20 8.8, taillé non conforme | 47,04 / 98,784 | 79,968 / 119,952 | 0,588 | 0,824 | 1,176 | non conforme |

## 3. Tige DYWIDAG — la gamme de la brochure (p. 3) et ce qui s'en recalcule

A = π · Ø² / 4 sur le diamètre nominal ; A · f_tk avec f_tk = 1 100 N/mm² (publiée pour la DYWIDAG Threadbar seule) ;
écart = (charge maximale publiée − A · f_tk) / (A · f_tk) ; A · 900 N/mm² : la limite d'élasticité de la désignation
« St 900/1100 », un calcul, jamais une valeur du fabricant. Charges en kN.

| Référence | Ø nominal / sur filets (mm) | A (mm²) | A · f_tk | Charge maximale publiée (rupture) | Écart | A · 900 | Charge de service publiée | Écran (bande) | Rapport max / service |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 FA 0105 | 15 / 17 | 176,71 | 194,39 | 190 | −2,26 % | 159,04 | 90 | 90 | 2,111 |
| 20 FA 0105 | 20 / 23 | 314,16 | 345,58 | 345 | −0,17 % | 282,74 | 160 | 160 | 2,156 |
| 26 FA 0105 | 26,5 / 31 | 551,55 | 606,70 | 606 | −0,12 % | 496,39 | 283 | 283 | 2,141 |
| 12 FS 0000 | 12 / 14 | 113,10 | — | 60 | — | — | 30 | 30 | 2,000 |
| 15 FS 0000 | 15 / 17 | 176,71 | — | 170 | — | — | 80 | 80 | 2,125 |
| 15 VA 0000 (inox) | 15 / 17 | 176,71 | — | 140 | — | — | 70 | 70 | 2,000 |
| 20 FS 0000 | 20 / 23 | 314,16 | — | 275 | — | — | 140 | 140 | 1,964 |
| 26 ES 0000 | 26,5 / 30 | 551,55 | — | 500 | — | — | 240 | 240 | 2,083 |

- MUKUSOL (FS, VA, ES) : la nuance n'est pas publiée — rien ne se recalcule (« — »).
- Accessoires « sauf mention » (p. 7 à 10) : série 12 F 30 kN, 15 F 90 kN, 20 F 160 kN, 26 E 250 kN ; trois exceptions
  (26 E 2002/60 : 200 kN, p. 9 ; 15 F 2002/90 : 80 kN, p. 10 ; 26 E 3005/120 : 200 kN, p. 10). La **26 FA 0105** (283 kN)
  est limitée à **250 kN** par ses accessoires de série — dit dans sa fiche. La 15 VA n'a pas de série « sauf mention ».
- Le rapport charge maximale / charge de service (1,96 à 2,16) est un CONSTAT ; il n'est pas une règle et ne sert à
  aucune conversion.

## 4. Fer à béton — BE 500 S, f_yk = 500 MPa, C30/37, bonnes conditions d'adhérence

A_s = π · Ø² / 4 ; N_Rd = A_s · f_yk / 1,15 ; N_ser = A_s · f_yk / 1,5 ; f_ctm = 0,30 · 30^(2/3) = 2,8965 MPa,
f_ctk,0,05 = 0,7 · f_ctm = 2,0275 MPa, f_ctd = f_ctk,0,05 / 1,5 = 1,3517 MPa, f_bd = 2,25 · η₂ · f_ctd = 3,0413 MPa
(η₂ = 0,92 à Ø 40) ; l_b,rqd = (Ø/4) · f_yd / f_bd, α₁ … α₅ = 1 (barre droite tendue), retenue au cm supérieur.
« Variante tableau » : la même longueur avec f_ctk,0,05 = 2,0 MPa, la valeur ARRONDIE du tableau 3.1 (f_bd = 3,0 MPa).
V_Rd,s : la part de la barre au cisaillement d'un joint rugueux à α = 90°, A_s · f_yd · 0,7. Écran = calcul pour chaque
ligne (N_Rd, N_ser, l_bd retenue).

| Ø | A_s (mm²) | N_Rd (kN) | N_ser (kN) | l_b,rqd (mm) | l_bd retenue | Variante tableau | V_Rd,s joint rugueux 90° (kN) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 ¹ | 28,27 | 12,29 | 9,42 | 214,4 | 220 | 217,4 → 220 | 8,61 |
| 8 | 50,27 | 21,85 | 16,76 | 285,9 | 290 | 289,9 → 290 | 15,30 |
| 10 | 78,54 | 34,15 | 26,18 | 357,4 | 360 | 362,3 → **370** | 23,90 |
| 12 | 113,10 | 49,17 | 37,70 | 428,9 | 430 | 434,8 → **440** | 34,42 |
| 14 | 153,94 | 66,93 | 51,31 | 500,4 | 510 | 507,2 → 510 | 46,85 |
| 16 | 201,06 | 87,42 | 67,02 | 571,8 | 580 | 579,7 → 580 | 61,19 |
| 20 | 314,16 | 136,59 | 104,72 | 714,8 | 720 | 724,6 → **730** | 95,61 |
| 25 | 490,87 | 213,42 | 163,62 | 893,5 | 900 | 905,8 → **910** | 149,40 |
| 28 | 615,75 | 267,72 | 205,25 | 1 000,7 | 1 010 | 1 014,5 → **1 020** | 187,40 |
| 30 ¹ | 706,86 | 307,33 | 235,62 | 1 072,2 | 1 080 | 1 087,0 → **1 090** | 215,13 |
| 32 | 804,25 | 349,67 | 268,08 | 1 143,7 | 1 150 | 1 159,4 → **1 160** | 244,77 |
| 40 | 1 256,64 | 546,36 | 418,88 | 1 553,9 | 1 560 | 1 575,3 → **1 580** | 382,45 |

¹ hors de la gamme BE 500 S de Riva (8, 10, 12, 14, 16, 20, 25, 28, 32, 40) : marqué à l'écran.

- B400 (f_yk = 400 MPa), Ø 16 : N_Rd = 69,93 kN, N_ser = 53,62 kN — écran identique.
- Joints de reprise, calcul = écran : Ø 16 rugueux 90° **61,19 kN** ; Ø 20 à clés (μ = 0,9) 60° **174,76 kN** ; Ø 12 lisse
  (μ = 0,6) 45° **55,63 kN** ; Ø 25 très lisse (μ = 0,5) 90° **106,71 kN**.

## 5. Ce qui reste « À confirmer », et son effet

| Point | Ce qui est affiché | Effet |
|---|---|---|
| DYWIDAG 15 FA 0105 : la charge maximale publiée est 2,26 % sous A · f_tk (section réelle non publiée) | la valeur publiée (190 kN), l'écart dit « À confirmer » | aucun sur les charges publiées ; le recalcul n'est qu'un contrôle |
| DYWIDAG : édition de la brochure (PDF du 27/05/2026, dernière page « © Copyright 2023 ») ; une mise à jour de 12/2025 n'y est pas lisible | la date du PDF | à confirmer auprès du fabricant avant un usage contractuel |
| DYWIDAG : « Shear Load » des cônes d'escalade, unité imprimée « mm » | 30, 40, 50 « unité à confirmer », rappel seulement | aucun : ce n'est pas une capacité de la tige |
| DYWIDAG : pas et profil du filet non publiés | un schéma (« pas : non publié ») | dessin seulement |
| DYWIDAG MUKUSOL : nuance non publiée | « nuance non publiée » | aucun recalcul possible |
| Tiges : classes 4.8, 5.8, 6.8 — l'ANB belge peut exclure des classes (§3.1.1(2)) ; non vérifié | les sept classes du tableau 3.1 | si l'ANB les exclut, trois colonnes de la matrice ne sont pas admissibles en Belgique |
| Tiges : la norme de produit de la tige (désignation commerciale) | « tige entièrement filetée M16 (pas gros 2 mm) » | la classe doit être celle marquée sur le produit |
| Tiges : trous à jeu normal (§3.6.1(4)) | « à vérifier » dans l'applicabilité | à vérifier sur l'assemblage |
| Tiges inox (A2-70, A4-70, A4-80) | « À confirmer », aucune capacité | aucune valeur proposée |
| Fer B400 : désignation belge non sourcée | « À confirmer » | les valeurs (f_yk = 400) restent calculées |
| Fer Ø 6 et Ø 30 : hors de la gamme Riva | marqués | disponibilité à confirmer ; les valeurs sont calculées sur la section nominale |
| Fer : l_bd — le moteur des ancrages prend f_ctk,0,05 = 0,7 · f_ctm (2,03 MPa en C30/37), pas la valeur arrondie du tableau 3.1 (2,0 MPa) | l_bd du moteur des ancrages (son choix, écrit dans `beton/bibliotheque/ancrages.py`) | avec la valeur arrondie, l_b,rqd est 1,4 % plus longue : + 10 mm sur la longueur retenue pour Ø 10, 12, 20, 25, 28, 30, 32 et 40 (tableau du § 4). Non modifié ici (hors de la rubrique) ; au bureau de trancher |
| Fer : section nominale (NBN A 24-302 détermine R_e sur la section réelle, Riva p. 3) | la section nominale | la pratique de l'EN 1992-1-1 |
| Joint de reprise : c · f_ctd, μ · σ_n et le plafond 0,5 · ν · f_cd ne sont pas calculés (β, σ_n, c et ν viennent de la note et de l'annexe nationale) | la part de la barre seule, et le rappel des autres termes | la capacité du joint n'est pas affichée ; la part de la barre ne suffit pas à vérifier un joint |
| Effet de goujon | « À confirmer », aucune valeur | aucune méthode citable dans les normes applicables en Belgique |
| Verrous du fer : géométrie non sourcée | un schéma dit comme tel | dessin seulement |

*Hôtes refusés par le réseau du poste pendant la recherche d'une troisième source (non nécessaires : deux sources
concordantes ont été trouvées pour chaque valeur hors des documents) : eurocodeapplied.com, dlubal.com.*
