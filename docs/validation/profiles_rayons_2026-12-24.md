# Quatre rayons de congé du catalogue : HL 1000 × 883 et × 976, L 75 × 75 × 6 et × 8 — 24/12/2026

*Mesure datée du 24/12/2026. Elle ne se réécrit pas : une correction s'y porte en révision datée, dans un commit à part.
Base : commit 025c4c9, après la correction de I_t du même jour (`docs/validation/profiles_torsion_2026-12-24.md`).*

## 1. HL 1000 × 883 et × 976 : r = 30 mm, pas 20

- La source des dimensions portait r = 30 mm. L'outil de transcription ramène à 20 mm le congé des HL 1100 (leur masse publiée ne
  se retrouve qu'avec 20), mais sa règle se faisait sur la hauteur, « 1 090 mm et plus » : elle prenait aussi ces deux HL 1000 (1 092
  et 1 108 mm), et leur fiche citait la masse du HL 1100 A.
- Le fabricant (ArcelorMittal, série HL) imprime r = 30 et d = 868 mm pour les deux ; la masse le dit aussi : 883,4 et 974,5 kg/m
  pour des profilés nommés 883 et 976.
- La règle se fait par le nom (`tools/transcrire_profiles.dims_hl`). Dans les 57 séries en I et H du catalogue (254 profilés), le
  congé et la hauteur droite sont désormais les mêmes pour toutes les épaisseurs ; avant, seules ces deux lignes sortaient de leur série.

| | HL 1000 × 883 avant | après | HL 1000 × 976 avant | après |
|---|---:|---:|---:|---:|
| r (mm) | 20 | 30 | 20 | 30 |
| d (mm) | 888 | 868 | 888,2 | 868,2 |
| A (cm²) | 1 121,04 | 1 125,33 | 1 237,08 | 1 241,38 |
| masse (kg/m) | 880,0 | 883,4 | 971,1 | 974,5 |
| I_y (cm⁴) | 2 087 520 | 2 096 440 | 2 339 790 | 2 348 710 |
| W_el,y (cm³) | 38 233,0 | 38 396,3 | 42 234,4 | 42 395,4 |
| W_pl,y (cm³) | 45 069,6 | 45 265,3 | 50 101,1 | 50 296,9 |
| A_v,z (cm²) | 495,8 | 516,5 | 548,4 | 570,7 |
| I_z (cm⁴) | 104 929 | 104 972 | 118 471 | 118 521 |
| I_t (cm⁴) | 17 905,6 | 18 448,5 | 23 629,1 | 24 299,0 |
| I_t, bornes d'énergie (cm⁴) | | 18 446,2 à 18 446,9 | | 24 300,1 à 24 301,1 |

(I_t du × 976 : 24 105,8 avant la correction du même jour sur les nœuds de la grille.)

A à la main (rectangles et congés) : 69 536 + 42 224 + 773 = 112 533 mm² ; 76 954 + 46 410 + 773 = 124 137 mm². L'ancien catalogue
était du côté sûr (−0,4 % sur A et I_y, −2,8 à −2,9 % sur I_t), sauf la hauteur droite, trop longue de 20 mm.

## 2. L 75 × 75 × 6 et × 8 : r₁ = 9 mm, pas 10

- Les cinq autres épaisseurs de la série ont r₁ = 9 mm ; ces deux-là venaient d'une autre source, qui porte 10.
- Deux tableaux publiés impriment 9 : l'EN 10056-1 et l'ISO 657-1 (tableau 1 : 6,85 kg/m, 8,73 cm², r₁ 9, centre de gravité 2,05 cm pour
  le × 6 ; 8,99 kg/m, 11,4 cm², r₁ 9 pour le × 8). L'aire tranche : A = t·(2·a − t) + (1 − π/4)·(r₁² − 2·r₂²), r₂ = r₁/2, vaut 8,727 et
  11,447 cm² avec 9 ; 8,747 et 11,467 avec 10, qui s'arrondiraient à 8,75 et 11,5.

| | L 75 × 75 × 6 avant | après | L 75 × 75 × 8 avant | après |
|---|---:|---:|---:|---:|
| r₁ ; r₂ (mm) | 10 ; 5 | 9 ; 4,5 | 10 ; 5 | 9 ; 4,5 |
| A (cm²) | 8,747 | 8,727 | 11,467 | 11,447 |
| masse (kg/m) | 6,867 | 6,851 | 9,002 | 8,986 |
| I_y = I_z (cm⁴) | 45,57 | 45,83 | 58,87 | 59,13 |
| W_el (cm³) | 8,351 | 8,413 | 10,964 | 11,026 |
| I_v (cm⁴) | 18,91 | 18,94 | 24,40 | 24,46 |
| I_t (cm⁴) | 1,1718 | 1,1435 | 2,6456 | 2,5976 |

## 3. Rien d'autre

Les 25 anciennes lignes changées ce jour (`tests/donnees/profiles_avant_2026-12-24.json`) remises à leur place, le catalogue redonne
l'empreinte du fichier d'avant ; ce fichier d'avant, corrigé par l'outil, redonne le fichier livré à l'octet
(`tests/test_profiles_torsion.py`, `tests/test_profiles_catalogue.py` § 4 bis).

## 4. À relire sur l'EN 10056-1

Cinq cornières ont encore un r₁ différent du reste de leur série, sans que leur aire publiée tranche : L 70 × 70 × 8 (10 pour 9),
L 110 × 110 × 10, × 11, × 12 et × 14 (13 pour 12). Effet possible : 0,1 à 0,2 % sur l'aire. Les cinq sont gardées telles quelles.
