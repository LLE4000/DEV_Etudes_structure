# Résistance des barres, refonte : la règle du bureau, le facteur 1,5, le contre-calcul — 02/12/2026

*Mesure datée du 02/12/2026. Elle ne se réécrit pas : une correction s'y porte en révision datée, dans un commit à part.
Base : branche `claude/refonte-bibliotheques`, partie de 30cc848. Elle complète `barres_resistance_2026-12-01.md` (le
contre-calcul de la première version, toujours valable pour la géométrie, les classes et la brochure) ; ce qui y est dit
du joint de reprise et de la longueur d'ancrage ne concerne plus la rubrique (révision du 02/12/2026 de
docs/site/BIBLIOTHEQUES.md § 2.3).*

## 1. La règle du bureau retrouvée dans le dépôt

La demande : « Recherche la règle historique réellement utilisée dans le projet, par famille et par mode, y compris les
contraintes admissibles. » Quatre règles écrites, et deux seulement concernent cette rubrique.

| Où | La règle | Ce qu'elle divise par 1,5 | Pour la rubrique |
|---|---|---|---|
| Module Garde-corps, « Vérification à l'ELS » (`docs/acier/GARDE_CORPS.md` § 3 ; `acier/garde_corps/membres.methode_defaut()["gamma_F"]`, `fixation.py`) | « Boulons, chevilles : résistances de calcul / γ_F = 1,5 », sur des charges de service | la RÉSISTANCE DE CALCUL (F_Rd) | **tige filetée** : F_t,adm = F_t,Rd / 1,5 ; F_v,adm = F_v,Rd / 1,5 |
| Module Cornière, méthode ELS (`docs/acier/CORNIERE_MOTEUR.md` § « Le moteur (a41118d) » ; `acier/corniere/entree.RAPPORT_ELU_DEFAUT`) | « R_ELU (saisie ou 1,5·R) sert aux chevilles » | l'effort de service est multiplié par 1,5 — la même règle vue de l'autre côté | confirme la précédente |
| Modules Poutre, Dalle, Prédalle (`beton/donnees/consultation.GAMMA_S_BUREAU`, défaut de `beton/poutre/entree`) | « coefficient acier ELS » γ_s = 1,5 : f_yd = f_yk / 1,5, sur des charges de service | la valeur CARACTÉRISTIQUE f_yk | **fer à béton** : N_adm = A_s · f_yk / 1,5 |
| Module Barres acier, méthode ELS NBN B 51-001 ; Garde-corps (`acier/barre/historique.py`, `garde_corps/membres.GAMMA_ADM`) | σ_adm = f_y / 1,5 (s = 1,5), charges de service | la valeur caractéristique f_y | des pièces en acier (flexion, flambement), pas une tige ni un boulon |

**Pour la tige de coffrage**, aucune règle du bureau : la charge admissible du fabricant (« Working Load ») se compare
directement à l'effort de service, dans les conditions de la brochure. **Pour la tige filetée et le fer**, la valeur
Bureau est affichée sous « Comparer les valeurs » (replié), avec son origine et l'effort à lui comparer.

## 2. Le facteur 1,5 : ce qu'il est, ce qu'il n'est pas

Vérifier F_ser ≤ F_Rd / 1,5 revient à vérifier 1,5 · F_ser ≤ F_Rd : c'est la vérification ELU **quand l'effort ELU vaut
1,5 fois l'effort de service**. Mesuré sur des efforts écrits à la main (combinaison 6.10 : γ_G = 1,35 défavorable, 1,0
favorable ; γ_Q = 1,5 ; `tests/test_barres_resistance_moteur.py`, section 7) :

| Cas | G | Q | F_ser = G + Q | F_Ed | F_Ed / F_ser | « ÷ 1,5 » |
|---|---:|---:|---:|---:|---:|---|
| une action variable seule (un garde-corps, une poussée de béton frais) | 0 | 10 | 10 | 15,0 | 1,500 | **exact** |
| permanente défavorable + variable | 6 | 4 | 10 | 14,1 | 1,410 | du côté sûr (6 % de réserve) |
| soulèvement retenu par le poids propre | −4 | 10 | 6 | 11,0 | 1,833 | **non conservatif** (22 % d'effort manquant) |

Le cas qui trompe, chiffré : une tige de F_Rd = 9,75 kN a 6,50 kN admissibles au Bureau ; F_ser = 6 kN passe, alors que
F_Ed = 11 kN dépasse 9,75 kN. La règle se donne donc **avec son domaine** (« valable si l'effort ELU ne dépasse pas 1,5
fois l'effort de service »), jamais comme une conversion générale de l'ELU vers l'ELS.

**Pour le fer, « ÷ 1,5 » n'est pas la règle du bureau** : N_Rd / 1,5 = A_s · f_yk / 1,725 = 58,28 kN pour un Ø 16, quand la
règle des modules béton donne A_s · f_yk / 1,5 = 67,02 kN — 13 % de moins, sans source.

**Retirer le coefficient partiel de résistance** (F_Rk = γ_M · F_Rd) est une troisième opération : F_t,Rk = 0,9 · f_ub ·
A_s = 113,04 kN pour une M16 8.8 (F_t,Rd × 1,25) ; N_k = A_s · f_yk = 100,53 kN pour un Ø 16 (N_Rd × 1,15). C'est la
valeur caractéristique : un effort de service qui s'y compare n'a AUCUNE marge. Elle se lit dans le volet, sous « pas un
seuil ».

Ces trois opérations sont distinctes ; aucune n'est une conversion ELU ↔ ELS, et la rubrique n'offre aucun sélecteur
ELS / ELU commun aux trois familles.

## 3. Le contre-calcul

Chaque valeur ci-dessous est recalculée par un script tenu HORS du dépôt. Ce script réécrit les formules avec `math`
seul et ne lit l'écran (`api_web.biblio_acier.consulter`) que pour comparer. Les cas de la vérification sont un cas
COURANT, un cas à la LIMITE et un DÉPASSEMENT. Les mêmes valeurs attendues sont écrites, indépendamment du code, dans
les deux suites de tests.

| Valeur | Formule | Calcul ici | Écran | Égal | Source |
|---|---|---:|---:|:---:|---|
| M16 8.8 — A_s (mm²) | π/4·((d₂+d₃)/2)², 3 chiffres | 157 | 157 | oui | EN ISO 898-1 ; ISO 261, ISO 724 |
| M16 8.8 — Traction ELU F_t,Rd | 0,9·f_ub·A_s/γ_M2 | 90,43 | 90,43 | oui | EN 1993-1-8 tab. 3.4 ; γ_M2 = 1,25 (ANB) |
| M16 8.8 — Cisaillement ELU par plan F_v,Rd | α_v·f_ub·A_s/γ_M2 | 60,29 | 60,29 | oui | EN 1993-1-8 tab. 3.4 (plan dans le filetage) |
| M16 8.8 — F_t,Rk (caractéristique) | 0,9·f_ub·A_s | 113,04 | 113,04 | oui | volet, « pas un seuil » |
| M16 8.8 — Admissible Bureau traction / cisaillement | F_Rd / 1,5 | 60,29 / 40,19 | 60,29 / 40,19 | oui | règle bureau boulons (Garde-corps, Cornière) |
| M20 8.8 — A_s (mm²) | π/4·((d₂+d₃)/2)², 3 chiffres | 245 | 245 | oui | EN ISO 898-1 ; ISO 261, ISO 724 |
| M20 8.8 — Traction ELU F_t,Rd | 0,9·f_ub·A_s/γ_M2 | 141,12 | 141,12 | oui | EN 1993-1-8 tab. 3.4 ; γ_M2 = 1,25 (ANB) |
| M20 8.8 — Cisaillement ELU par plan F_v,Rd | α_v·f_ub·A_s/γ_M2 | 94,08 | 94,08 | oui | EN 1993-1-8 tab. 3.4 (plan dans le filetage) |
| M20 8.8 — F_t,Rk (caractéristique) | 0,9·f_ub·A_s | 176,40 | 176,40 | oui | volet, « pas un seuil » |
| M20 8.8 — Admissible Bureau traction / cisaillement | F_Rd / 1,5 | 94,08 / 62,72 | 94,08 / 62,72 | oui | règle bureau boulons (Garde-corps, Cornière) |
| M20 10.9 — A_s (mm²) | π/4·((d₂+d₃)/2)², 3 chiffres | 245 | 245 | oui | EN ISO 898-1 ; ISO 261, ISO 724 |
| M20 10.9 — Traction ELU F_t,Rd | 0,9·f_ub·A_s/γ_M2 | 176,40 | 176,40 | oui | EN 1993-1-8 tab. 3.4 ; γ_M2 = 1,25 (ANB) |
| M20 10.9 — Cisaillement ELU par plan F_v,Rd | α_v·f_ub·A_s/γ_M2 | 98,00 | 98,00 | oui | EN 1993-1-8 tab. 3.4 (plan dans le filetage) |
| M20 10.9 — F_t,Rk (caractéristique) | 0,9·f_ub·A_s | 220,50 | 220,50 | oui | volet, « pas un seuil » |
| M20 10.9 — Admissible Bureau traction / cisaillement | F_Rd / 1,5 | 117,60 / 65,33 | 117,60 / 65,33 | oui | règle bureau boulons (Garde-corps, Cornière) |
| M8 4.6 — A_s (mm²) | π/4·((d₂+d₃)/2)², 3 chiffres | 36,6 | 36,6 | oui | EN ISO 898-1 ; ISO 261, ISO 724 |
| M8 4.6 — Traction ELU F_t,Rd | 0,9·f_ub·A_s/γ_M2 | 10,54 | 10,54 | oui | EN 1993-1-8 tab. 3.4 ; γ_M2 = 1,25 (ANB) |
| M8 4.6 — Cisaillement ELU par plan F_v,Rd | α_v·f_ub·A_s/γ_M2 | 7,03 | 7,03 | oui | EN 1993-1-8 tab. 3.4 (plan dans le filetage) |
| M8 4.6 — F_t,Rk (caractéristique) | 0,9·f_ub·A_s | 13,18 | 13,18 | oui | volet, « pas un seuil » |
| M8 4.6 — Admissible Bureau traction / cisaillement | F_Rd / 1,5 | 7,03 / 4,68 | 7,03 / 4,68 | oui | règle bureau boulons (Garde-corps, Cornière) |
| COURANT M16 8.8 — 30 / 45 kN : η (cis., trac., interaction) | F_v/F_v,Rd ; F_t/F_t,Rd ; F_v/F_v,Rd + F_t/(1,4·F_t,Rd) | 0,498 · 0,498 · 0,853 | 0,498 · 0,498 · 0,853 | oui | EN 1993-1-8 tab. 3.4 |
| LIMITE M20 8.8 — 47.04 / 98.784 kN : η (cis., trac., interaction) | F_v/F_v,Rd ; F_t/F_t,Rd ; F_v/F_v,Rd + F_t/(1,4·F_t,Rd) | 0,500 · 0,700 · 1,000 | 0,500 · 0,700 · 1,000 | oui | EN 1993-1-8 tab. 3.4 |
| DÉPASSEMENT M20 8.8 — 75 / 50 kN : η (cis., trac., interaction) | F_v/F_v,Rd ; F_t/F_t,Rd ; F_v/F_v,Rd + F_t/(1,4·F_t,Rd) | 0,797 · 0,354 · 1,050 | 0,797 · 0,354 · 1,050 | oui | EN 1993-1-8 tab. 3.4 |
| M16 8.8 au Bureau — 20 / 30 kN de SERVICE : interaction | F_v,ser/F_v,adm + F_t,ser/(1,4·F_t,adm) | 0,853 | — (non affiché) | = ELU 30/45 | règle bureau ; même η que l'ELU quand F_Ed = 1,5·F_ser |
| 15 FA 0105 — Charge admissible fabricant | « Working Load », p. 3 | 90 | 90 | oui | DYWIDAG, brochure Form Ties, p. 3 |
| 15 FA 0105 — « Max Load » (volet) | publiée, p. 3 | 190 | 190 | oui | idem |
| 15 FA 0105 — A·f_tk (recalcul) | π·Ø²/4 · 1 100 | 194,39 | 194,39 | oui | f_tk = 1 100 N/mm², p. 3 |
| 20 FA 0105 — Charge admissible fabricant | « Working Load », p. 3 | 160 | 160 | oui | DYWIDAG, brochure Form Ties, p. 3 |
| 20 FA 0105 — « Max Load » (volet) | publiée, p. 3 | 345 | 345 | oui | idem |
| 20 FA 0105 — A·f_tk (recalcul) | π·Ø²/4 · 1 100 | 345,58 | 345,58 | oui | f_tk = 1 100 N/mm², p. 3 |
| 26 FA 0105 — Charge admissible fabricant | « Working Load », p. 3 | 283 | 283 | oui | DYWIDAG, brochure Form Ties, p. 3 |
| 26 FA 0105 — « Max Load » (volet) | publiée, p. 3 | 606 | 606 | oui | idem |
| 26 FA 0105 — A·f_tk (recalcul) | π·Ø²/4 · 1 100 | 606,70 | 606,70 | oui | f_tk = 1 100 N/mm², p. 3 |
| 15 FS 0000 — Charge admissible fabricant | « Working Load », p. 3 | 80 | 80 | oui | DYWIDAG, brochure Form Ties, p. 3 |
| 15 FS 0000 — « Max Load » (volet) | publiée, p. 3 | 170 | 170 | oui | idem |
| Ø 16 BE500S — Section nominale | π·Ø²/4 | 201,06 | 201,06 | oui | NBN A 24-302 (nominale) |
| Ø 16 BE500S — Traction ELU N_Rd | A_s·f_yk/1,15 | 87,42 | 87,42 | oui | EN 1992-1-1 tab. 2.1N |
| Ø 16 BE500S — Admissible Bureau | A_s·f_yk/1,5 | 67,02 | 67,02 | oui | « coefficient acier ELS » (Poutre, Dalle, Prédalle) |
| Ø 16 BE500S — N_k (caractéristique) | A_s·f_yk | 100,53 | 100,53 | oui | volet, « pas un seuil » |
| Ø 20 BE500S — Section nominale | π·Ø²/4 | 314,16 | 314,16 | oui | NBN A 24-302 (nominale) |
| Ø 20 BE500S — Traction ELU N_Rd | A_s·f_yk/1,15 | 136,59 | 136,59 | oui | EN 1992-1-1 tab. 2.1N |
| Ø 20 BE500S — Admissible Bureau | A_s·f_yk/1,5 | 104,72 | 104,72 | oui | « coefficient acier ELS » (Poutre, Dalle, Prédalle) |
| Ø 20 BE500S — N_k (caractéristique) | A_s·f_yk | 157,08 | 157,08 | oui | volet, « pas un seuil » |
| Ø 40 BE500S — Section nominale | π·Ø²/4 | 1256,64 | 1256,64 | oui | NBN A 24-302 (nominale) |
| Ø 40 BE500S — Traction ELU N_Rd | A_s·f_yk/1,15 | 546,36 | 546,36 | oui | EN 1992-1-1 tab. 2.1N |
| Ø 40 BE500S — Admissible Bureau | A_s·f_yk/1,5 | 418,88 | 418,88 | oui | « coefficient acier ELS » (Poutre, Dalle, Prédalle) |
| Ø 40 BE500S — N_k (caractéristique) | A_s·f_yk | 628,32 | 628,32 | oui | volet, « pas un seuil » |
| Ø 16 B400 — Section nominale | π·Ø²/4 | 201,06 | 201,06 | oui | NBN A 24-302 (nominale) |
| Ø 16 B400 — Traction ELU N_Rd | A_s·f_yk/1,15 | 69,93 | 69,93 | oui | EN 1992-1-1 tab. 2.1N |
| Ø 16 B400 — Admissible Bureau | A_s·f_yk/1,5 | 53,62 | 53,62 | oui | « coefficient acier ELS » (Poutre, Dalle, Prédalle) |
| Ø 16 B400 — N_k (caractéristique) | A_s·f_yk | 80,42 | 80,42 | oui | volet, « pas un seuil » |

50 valeurs affichées sur 50 égales au recalcul. La dernière ligne n'est pas affichée : la rubrique n'a pas de
vérificateur au Bureau. Elle montre que la vérification au Bureau, sous 20 / 30 kN de service, donne exactement le
taux de la vérification ELU sous 30 / 45 kN : c'est le cas « action variable seule ».

## 4. Ce qui change par rapport aux données antérieures

- **Aucune valeur antérieure ne change** : F_t,Rd et F_v,Rd des 91 cases, les huit charges du fabricant et leurs
  « Max Load », N_Rd et l'ancienne « ELS / méthode Bureau » d'un fer (devenue « Admissible Bureau », même valeur).
- **Nouvelles** : F_t,Rk et F_v,Rk (tige) et N_k (fer), dans le volet, « pas un seuil » ; F_t,adm et F_v,adm (tige,
  règle des boulons et chevilles), sous « Comparer les valeurs ».
- **Libellés** :
  - « Résistance de calcul à l'ELU » devient « Traction ELU » et « Cisaillement ELU par plan » ;
  - « Charge de service fabricant » devient « Charge admissible fabricant » (le « Working Load » du fabricant, une
    charge à comparer à un effort de service) ;
  - « Charge de rupture » devient « « Max Load » — charge maximale publiée », son libellé d'origine.
- **Retirés de la rubrique** :
  - le cisaillement « à vérifier » d'une tige de coffrage et les cônes d'escalade (des accessoires) ;
  - l'hypothèse d'ancrage l_bd et le cisaillement d'un joint de reprise d'un fer. Ce sont des vérifications du béton
    armé ; « Vérifier l'ancrage » renvoie à l'outil des ancrages.
- **Les accessoires de coffrage** :
  - les écrous et manchons qui gouvernent la 26 FA 0105 (250 kN, et 200 kN pour 26 E 2002/60 et 26 E 3005/120) sont
    dits en avertissement ;
  - pour la 15 FA 0105, la ligne des accessoires dit aussi le manchon 15 F 2002/90 à 80 kN, sous les 90 kN de la tige
    (p. 10). La fiche le disait déjà dans « Le montage » ; la ligne passe sous les résultats.

## 5. Ce qui reste à confirmer, et la donnée qui manque

| Point | La donnée qui manque |
|---|---|
| Le domaine de la règle Bureau des tiges filetées hors garde-corps | la confirmation du bureau que « résistance de calcul / 1,5 » vaut pour toute tige acier–acier, avec la limite du soulèvement (une action permanente favorable) |
| Classes 4.8, 5.8, 6.8 | le texte de l'annexe nationale belge de l'EN 1993-1-8 (la note du tableau 3.1) : les admet-elle ? |
| γ_s = 1,15 à l'ELU | la valeur de l'annexe nationale belge de l'EN 1992-1-1 (le site prend la valeur recommandée) |
| Tiges de coffrage | le pas et le profil du filet ; la nuance MUKUSOL ; la section réelle de la 15 FA (« Max Load » 2,3 % sous A · f_tk) ; la charge des accessoires de la 15 VA (inox) |
| B400 | sa désignation belge (norme de produit) |
| Inox (A2-70, A4-70, A4-80) | les valeurs et les règles de l'EN 1993-1-4 et de son annexe nationale |

## 6. Les tests réellement exécutés

- `tests/test_barres_resistance_moteur.py` : 59 contrôles, tous verts. Dont :
  - le lien γ_F de la tige ↔ module Garde-corps ;
  - F_Rk et F_adm recalculés pour 13 × 7 × 2 cas ;
  - le domaine du facteur 1,5 ;
  - les mutations.
- `tests/test_api_web_bibliotheque_barres.py` : 84 contrôles, tous verts. Dont :
  - l'ordre de la fiche, un croquis et une commande, les volets fermés, aucun chemin de fichier ;
  - la recette (courant 0,853, limite 1,000, dépassement 1,050) ;
  - le champ incomplet, le changement de barre (M16 → M12 : « M12 8.8 non conforme », 1,589) ;
  - « Comparer » recalculé, la recherche vide qui efface la fiche, les liens ;
  - 158 dessins ;
  - 11 mutations.
- Le harnais du navigateur, filtre `bibliotheque_acier`, aux quatre formats (PC 1440 × 900, tablette 1180 × 820, portrait
  820 × 1180, téléphone 390 × 844) : son compte rendu est dans le message de livraison.

## 7. Révision du 03/12/2026 — le domaine de la valeur du Bureau pour le fer, le rapport calculé, la nuance sur les efforts

*Révision datée, portée dans un commit à part. Les sections 1 à 6 restent telles qu'elles ont été mesurées le 02/12/2026 ;
aucune valeur affichée ne change. Accord du propriétaire le 03/12/2026 : écrire la limite sous « Admissible Bureau » du
fer, et dire qu'un rapport calculé peut remplacer 1,5.*

### 7.1 Le fer : A_s · f_yk / 1,5 ne couvre pas toujours l'ELU

N_adm = A_s · f_yk / 1,5 et N_Rd = A_s · f_yk / γ_s, γ_s = 1,15. Vérifier N_ser ≤ N_adm ne garantit N_Ed ≤ N_Rd que si
N_Ed / N_ser ≤ 1,5 / 1,15 = **1,304**. Au-delà, la règle admet trop d'effort de service : (N_Ed / N_ser) / 1,304 − 1.

| Actions | N_Ed / N_ser | Ce que la règle admet de trop | Ø 16 BE 500 S : service admis par l'ELU | Bureau |
|---|---:|---:|---:|---:|
| permanentes seules | 1,35 | 3,5 % | N_Rd / 1,35 = 87,42 / 1,35 = **64,75 kN** | 67,02 kN |
| variables seules | 1,50 | 15 % | N_Rd / 1,5 = 87,42 / 1,5 = **58,28 kN** | 67,02 kN |

Le cas qui trompe, écrit à la main : 67 kN de service permanents ≤ 67,02 kN (« vérifié » au Bureau), et
N_Ed = 1,35 × 67 = 90,45 kN > N_Rd = 87,42 kN (dépassé à l'ELU). À l'ELS la règle reste sous la limite de l'EN 1992-1-1
§7.2(5) (0,8 · f_yk, valeur recommandée de k_3) : f_yk / 1,5 = 0,667 · f_yk. La valeur n'est pas nouvelle (la production
affichait déjà 67,02 kN) et elle ne change pas : la fiche écrit désormais son domaine, et les deux efforts de service que
l'ELU admet pour la barre choisie. Afficher 58,28 kN à la place est un choix qui revient au bureau.

### 7.2 La tige : un rapport calculé peut remplacer 1,5

Sur une RÉSISTANCE de calcul, F_Rd / 1,5 est du côté sûr tant que toutes les actions sont défavorables : le rapport de
l'effort ELU à l'effort de service vaut (1,35 · G + 1,5 · Q) / (G + Q), de 1,35 à 1,5. Calculé sur les charges de l'ouvrage,
ce rapport donne exactement la vérification ELU : 1,40 pour deux tiers de permanentes, 1,41 pour 6 kN permanents et 4 kN
variables (une tige de F_Rd = 9,75 kN : 9,75 / 1,41 = 6,915 kN admis en service, pour 6,50 kN avec 1,5). Hors de ces
bornes — une action
permanente favorable, le soulèvement de la section 2 — aucun rapport ne remplace la vérification ELU.

### 7.3 Sur un EFFORT, la division par 1,5 n'est pas du côté sûr

Ramener au service un effort donné à l'ELU (les moments d'une note de bureau d'études, par exemple) en le divisant par 1,5
donne l'effort de service le plus FAIBLE possible :

- juste si les actions sont toutes variables ;
- 10 % trop bas si elles sont toutes permanentes : 135 / 1,5 = 90, pour 100 en réalité ;
- pour rester du côté sûr, diviser par 1,35, ou par le rapport calculé sur les charges.

Les deux divisions ensemble se neutralisent : un moment ELU / 1,5 comparé à un acier à f_yk / 1,5 revient à vérifier le
moment ELU avec f_yk, sans le γ_s = 1,15 de l'acier — 15 % de résistance en trop par rapport à la vérification ELU.
La rubrique ne convertit donc jamais un effort : elle dit à quel effort chaque valeur se compare.

### 7.4 Les tests réellement exécutés (03/12/2026)

- `tests/test_barres_resistance_moteur.py` : 70 contrôles, tous verts (11 de plus : le rapport limite 1,304, les deux
  efforts admis par l'ELU, ce que la règle admet de trop, le cas qui trompe, le rapport calculé égal à celui de la
  combinaison 6.10, la part permanente hors bornes refusée, les coefficients d'actions liés entre tige, fer et poutre
  bois, trois mutations).
- `tests/test_api_web_bibliotheque_barres.py` : 90 contrôles, tous verts (6 de plus : les deux notes lues à l'écran, les
  deux efforts qui suivent la barre choisie, trois mutations).
