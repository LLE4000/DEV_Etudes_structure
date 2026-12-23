# Lot DH, étape 5, E3 — les écritures de l'écran, avant et après (mesure du 23/12/2026)

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Part E3 de l'étape 5 : ce que l'œil lit à
l'écran des vingt modules et des bibliothèques (décisions du bureau du 23/12/2026). Chaque correction est faite à sa source.

## Conditions

- **Avant** : db5bd3f (la tête de l'étape 5). **Après** : la branche `rs/dh5-e3`, au commit qui verse ce fichier.
- **Lecture** : chaque pas des 348 cas de référence et chaque rubrique des bibliothèques, rejoués par le routeur — 1 255 réponses,
  226 Mo de HTML et de SVG. Les mêmes règles lisent les deux états (`tests/outils_gardes/regle_grandeur.py`), exceptions nommées ôtées.
- Python 3.12, sans navigateur : ce que le routeur rend. Ce que l'œil voit aux trois formats est jugé par le harnais.

## Les quatre règles de `tests/test_ecritures_ecran.py`

| règle | avant | après |
|---|---:|---:|
| une grandeur écrite de deux façons sur son écran | 145 grandeurs, 923 lieux | @1@ |
| un symbole sans son indice, ou avec son tiret bas ; « kNm » | 233 symboles, 15 447 lieux | @2@ |
| un résultat aux décimales d'une saisie | 39 valeurs, 257 lieux | @3@ |
| un nombre de quatre chiffres au moins sans l'espace de ses milliers | 1 719 écritures, 16 320 lieux | @4@ |

Où elles étaient (avant) :
- grandeurs doubles : assemblages 51 (« V_Ed 125 » dans le champ, « 125,0 » dans la bande ; « h_c » et « hc » ; « kNm » et « kN·m »),
  catalogue 35 (« h = 80 » sur le dessin, « 80,0 » dans la fiche), bois 24 (« L 4 m », « L 4,00 m »), taux 7, flambement 5, profil 5,
  soudures 5, poutre 4, plancher 2, garde-corps 2, sol 2, cornière 1 (R et H, 53 lieux de plus, attendent les dessins de la note), dalle 1 ;
- symboles : assemblages 127 (« VEd », « fub/γM2 », « Mj,Rd » : la règle d'avant ne s'appliquait pas aux phrases, et prenait des mots
  français pour des symboles, « assemblage l_ong »), bibliothèque Béton 45 (« calculée · α_cc · f_ck / γ_c »), cornière 12, catalogue 10,
  soudures 10, bibliothèque Acier 7, plancher 5, sol 3, et un ou deux dans huit autres écrans ;
- milliers : assemblages 3 618 lieux (« 22300 mm² », « 11144,5 MPa »), fondations de grue 3 435 (« 0,1708 × 1200 × 12,96 »), choix de
  profilé 3 095, cornière 2 489 (« 1,995 × 10⁶ / 11250 »), dalle 2 266 (« 0,04 × 1000 × 200 = 8 000 mm² »), garde-corps 1 014, taux 185,
  et de 2 à 64 dans neuf autres écrans ;
- résultats : taux 25 (« L = n·l = 33 × 1,72 = 56,760 m »), âge 11 (« t = 12,192 j »), assemblages 2 (« M_pl,1 = 10,7972 kNm »),
  armatures 1 (« 18,964 kg/m »).

## Aucun calcul ne change

@preuve@

## Les repères internes à l'écran (`tests/test_reperes_ecrans.py`)

La garde lisait sept modules, à leur état final ; elle lit les vingt modules et les bibliothèques, à chaque pas, avec les motifs des notes.
Lus avant : cornière 3 486 lieux (les cellules du classeur au milieu des formules), bois 1 010 (« Non couvert par ce module »), dalle 244,
âge 207, enrobage 120, choix de profilé 111, catalogue 99, données béton 96, plancher 46, soudures 26, armatures 22, bibliothèques 20,
taux 3. Après : @reperes@.

## Le signe « − » et les refus

- « -200 mm », « -37,1 mm » au trait d'union : assemblages 63 lieux, catalogue 2, sol 1, une bibliothèque → @signe@.
- Les désignations brutes des menus des assemblages (« L90x90x10 ») : 4 428 → 0 (le cliquet descend).

## Les registres du moteur

@registres@

## Les mutations (chacune jouée dans une copie détachée, puis retirée)

@mutations@
