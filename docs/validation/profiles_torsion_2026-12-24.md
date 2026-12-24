# I_t des profilés ouverts : un nœud de la grille posé sur le contour — 24/12/2026

*Mesure datée du 24/12/2026. Elle ne se réécrit pas : une correction s'y porte en révision datée, dans un commit à part.
Base : commit 025c4c9.*

## 1. Ce qui a été trouvé

- I_t des 540 profilés ouverts du catalogue se calcule par la fonction de Prandtl, φ = 0 au contour, en différences finies
  (`acier/profiles/geometrie.torsion_saint_venant`). Un nœud de la grille tombé EXACTEMENT sur une arête comptait dans la
  section, et sa distance au bord, nulle, était écartée : il recevait un pas entier. La paroi s'épaississait d'un pas, I_t
  montait. Du côté non sûr, mais petit (M_cr : + 0,2 à + 1,5 %).
- Le défaut se démontre sans discuter la précision d'un schéma : deux énergies encadrent I_t (éléments finis Q2 sur le quart de
  section, congés maillés : la fonction de Prandtl donne une borne basse, le gauchissement une borne haute, à 1,5·10⁻⁴ près au
  pire). Douze valeurs du catalogue étaient AU-DESSUS de leur borne haute.
- Même famille : pour quatre cornières, l'arrondi r₂ dépasse l'épaisseur t ; le contour se recoupe au bout des ailes.

## 2. La correction

- `geometrie._noeuds` : un nœud posé sur le contour (à 10⁻⁹ mm) EST le bord ; il n'est plus une cellule.
- `familles.contours_torsion` : r₂ borné à t, dans le SEUL contour de torsion ; A, I et W gardent le r₂ nominal.
- Le catalogue : l'outil (`tools/transcrire_profiles.py --corriger`, `CORRECTION_TORSION`) recalcule les lignes touchées et refuse
  d'écrire si une autre grandeur que I_t change. Version 3 du 24/12/2026.

## 3. Les 22 lignes, avant et après

Une ligne change si et seulement si un nœud était posé sur une arête, ou si r₂ > t : 22 sur 540, comptées par
`tests/test_profiles_torsion.py`. Seize changent de 0,2 à 4,6 % ; six n'avaient qu'un à sept nœuds isolés et ne bougent
qu'au cinquième chiffre.

| Profilé | I_t avant (cm⁴) | I_t après (cm⁴) | Écart | Bornes (cm⁴) | Avant / borne haute |
|---|---:|---:|---:|---|---:|
| HEAA 1000 | 402,92 | 384,227 | −4,64 % | 384,572 à 384,578 | +4,77 % |
| HP 320 × 117 | 170,948 | 166,089 | −2,84 % | 166,123 à 166,126 | +2,90 % |
| HEB 160 | 32,0381 | 31,2564 | −2,44 % | 31,2581 à 31,2587 | +2,49 % |
| HEA 900 | 767,501 | 750,914 | −2,16 % | 751,271 à 751,286 | +2,16 % |
| IPE 360 | 37,8983 | 37,0949 | −2,12 % | 37,1042 à 37,1049 | +2,14 % |
| HL 1000 × 976 (r = 20) | 24 105,8 | 23 629,1 | −1,98 % | 23 629,5 à 23 630,9 | +2,01 % |
| HD 400 × 818 | 28 215,4 | 27 675,2 | −1,91 % | 27 673,9 à 27 676,8 | +1,95 % |
| HD 400 × 900 | 36 812,5 | 36 175,0 | −1,73 % | 36 174,1 à 36 178,7 | +1,75 % |
| HD 400 × 990 | 47 318,4 | 46 581,6 | −1,56 % | 46 577,4 à 46 584,5 | +1,58 % |
| HEB 650 | 763,489 | 751,949 | −1,51 % | 752,204 à 752,219 | +1,50 % |
| IPE A 160 | 1,91603 | 1,90800 | −0,42 % | 1,90800 à 1,90804 | +0,42 % |
| HEA 280 | 61,5648 | 61,4154 | −0,24 % | 61,4337 à 61,4349 | +0,21 % |
| L 75 × 75 × 4 | 0,367719 | 0,365356 | −0,64 % | r₂ > t et nœuds sur le bord | |
| L 65 × 65 × 4 | 0,324487 | 0,322636 | −0,57 % | r₂ > t et nœuds sur le bord | |
| L 45 × 45 × 3 | 0,0962936 | 0,0969237 | +0,65 % | r₂ > t | |
| L 90 × 90 × 5 | 0,851246 | 0,853616 | +0,28 % | r₂ > t | |
| UPN 180 | 9,52505 | 9,52428 | −0,008 % | 7 nœuds isolés | |
| HD 400 × 1086 | 60 040 | 60 035,5 | −0,007 % | 1 nœud isolé | |
| IPN 300 | 53,7904 | 53,7900 | −0,001 % | 1 nœud isolé | |
| IPN 500 | 376,126 | 376,123 | −0,001 % | 1 nœud isolé | |
| HEAA 320, HD 320 × 74,2 | 49,4984 | 49,4982 | −0,0004 % | 1 nœud isolé | |

Témoins, inchangés au dernier chiffre : HEB 200 (59,6104, bornes 59,6164 à 59,6175), HEA 200 (20,4410 ; 20,4443 à 20,4447),
IPE 300 (19,7665 ; 19,7634 à 19,7637).

HEB 160 par la formule fermée d'El Darwish et Johnston : 31,27 cm⁴ (le calcul est dans l'en-tête de la suite) ; les tableaux publiés
donnent 31,2 à 31,3.

## 4. Un logiciel extérieur : LTBeamN, cas L17a

IPE 360 de 6 m, 23,1 kN/m sur la semelle haute, −103,95 kN·m au bout droit (`docs/validation/barres_cas_ltbeam_scia.md` § 7) :
LTBeamN donne M_cr = 221,1 kN·m. Le solveur du site, avec les propriétés de son catalogue : 223,33 kN·m avant (+ 1,0 %, un écart
resté « à expliquer »), 221,09 kN·m après. Gardé par `tests/test_barre_benchmarks.py`.
