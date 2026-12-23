# Renommages des fautes par les corrections de l'étape 4 (R7) — mesure du 19/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 4, tête : la décision
R7 du chef de lot (18/12/2026) demandait, AVANT les corrections de l'étape 4, de mesurer correction par correction si
réécrire un nombre (« . » → « , », signe « − », « × », milliers) RENOMME des fautes d'une AUTRE correction ; et, si cela
coûtait, de recréer l'identité des gardes en masquant le nombre entier (« P0-bis »). Conclusion : **cela ne coûte
pas — pas de P0-bis** (décision du bureau du 19/12/2026, E1).

## Conditions

- **Code** : branche `rs/defauts-classes`, commit cd0250f (fin de l'étape 3), dans une copie détachée ; aucun fichier
  du dépôt n'a changé pour la mesure.
- **Ce qui est lu** : les cinq registres versés à cd0250f — notes : `point_decimal_notes` (5 794 entrées),
  `sans_taux_valeurs` (4 742), `textes_dessins` (1 220) ; moteur : `point_decimal` (179 entrées, 3 062 fautes),
  `saisies_relues` (409 entrées).
- **La règle d'identité est celle de cd0250f, vérifiée d'abord** : recalculée depuis le contexte lu de chaque entrée,
  elle redonne l'identité inscrite pour 5 794 / 5 794 entrées du point des notes, 4 742 / 4 742 des notes sans les
  taux et 179 / 179 du point du moteur (0 écart).
- **La simulation** : chaque correction de l'étape 4 qui change l'écriture d'un nombre est appliquée au contexte lu de
  chaque entrée des genres qu'elle touche (K4.3 grue, K4.4 garde-corps, K4.5 refus, K4.6 SAF, K4.7 désignations dans
  tous les genres, le signe « − » dans le plancher, la SAF et le profil puis dans TOUS les modules, les milliers à
  l'espace fine de la SAF) ; l'identité est recalculée par la règle de cd0250f et comparée à l'identité inscrite. Pour
  `textes_dessins` (clé : le texte sans ses chiffres) le texte lui-même est réécrit ; pour `saisies_relues` (clé : les
  deux mots qui précèdent le nombre), on cherche une désignation ou un signe dans ces deux mots.
- La simulation est celle de la vérification du plan de l'étape 4, rejouée telle quelle sur cd0250f : mêmes chiffres.

## Résultats, correction par correction

Une entrée est classée : « la faute elle-même » (la correction réécrit SA faute : elle sortira) ; « contexte réécrit,
clé inchangée » (un nombre voisin change d'écriture, l'identité non) ; « autre correction » (un RENOMMAGE : la faute d'une
autre correction change de clé).

### Registres des notes

| registre | correction | entrées touchées | classe |
|---|---|---:|---|
| point_decimal_notes | K4.3 (grue) | 545 | la faute elle-même |
| point_decimal_notes | K4.6 (SAF) | 320 | la faute elle-même |
| point_decimal_notes | K4.7 (désignations) | 4 864 | contexte réécrit, clé inchangée (une désignation a UNE identité, « désignation de profilé écrite au point ») |
| point_decimal_notes | K4.4, K4.5, signe « − » (plancher, SAF, profil ; tous les modules), milliers fins | 0 | — |
| sans_taux_valeurs | toutes | 0 | aucun contexte ne porte un nombre réécrit |
| textes_dessins | toutes | 0 | aucun texte ne porte un nombre réécrit |

**Renommages dans les notes : 0** sur 11 756 entrées.

### Registres du moteur

| registre | correction | fautes (n) | classe |
|---|---|---:|---|
| point_decimal | K4.3 | 274 | la faute elle-même |
| point_decimal | K4.4 | 29 | la faute elle-même |
| point_decimal | K4.5 | 22 | la faute elle-même |
| point_decimal | K4.6 | 280 | la faute elle-même |
| point_decimal | K4.7 | 2 457 | contexte réécrit, clé inchangée |
| point_decimal | K4.7 | 2 | autre correction, MÊME part (P9) |
| point_decimal | signe « − » dans tous les modules | 18 | voir ci-dessous |
| saisies_relues | toutes | 0 | aucune paire de mots ne porte une désignation ni un signe |

Les trois clés que la simulation renomme :

1. `garde_corps · note · #x# · e = ⟦#.#⟧ mm, portée #` (n = 2, une faute K4.4) devient `#×# · e = …` quand le
   garde-corps écrit « Plat 30×8 » (K4.7). Les deux corrections sont dans la MÊME part (P9) : attendu.
2. et 3. `poutre · message · > # attendu (reçu ⟦-#.#⟧)` (n = 10) et `… ≥ # attendu (reçu ⟦-#.#⟧)` (n = 8) : la
   simulation y réécrit le signe. Ce sont les fautes K4.5 elles-mêmes — un refus qui répète la saisie à la façon de
   Python (`str` d'un nombre : « -20.0 ») ; ce texte n'est pas écrit par `commun.fr`, l'écrivain du signe de l'écran ne le
   touche pas : il change quand P10 corrige le refus (K4.5), c'est-à-dire avec sa propre correction. **0 renommage
   d'une autre part.**

Les deux clés de `saisies_relues` dont les mots portent un trait d'union (`taux · écran · champ recouvrements/l_com ·
« au-delà de »`, δ = 0,005 et 0,25) le portent dans un MOT (« au-delà ») : ce n'est pas un signe, rien ne change.

## Le masquage du nombre entier (P0-bis) ne gagnerait rien

Mesuré sur les mêmes registres, si l'identité masquait le NOMBRE ENTIER (signe, séparateurs, milliers, « × ») :

| registre | clés distinctes aujourd'hui | avec le nombre entier masqué |
|---|---:|---:|
| point_decimal_notes | 931 | 931 |
| sans_taux_valeurs | 3 940 | 3 936 |
| point_decimal (moteur) | 179 clés | 172 renommées |

Il ne fusionnerait presque rien dans les notes, et il renommerait 172 des 179 clés du registre du MOTEUR : la règle
d'identité est partagée (`tests/outils_gardes/regle_point.mots_autour` sert aussi `tests/test_point_decimal.cle_faute`),
ce que R6 refuse à l'étape 4 (une recréation pendant que les parts mesurent leurs entrées « à retirer » rendrait leurs
comptes caducs).

## Conclusion

- **Pas de P0-bis.** R7 est nul : aucune correction de l'étape 4 ne renomme une faute d'une autre correction dans les
  registres des notes ; au moteur, une clé (n = 2), dans la même part.
- Chaque part finit ses familles à 0 entrée. Un renommage vu sur un corpus partiel n'est attendu que dans sa propre
  part ; tout autre se dit (garde, document, motif, avant → après).
- La recréation des identités (notes et moteur) passe à l'étape 5, avec les reliquats 19, 24, 35, 43, 46 et 48.

Scripts de la mesure (hors du dépôt) : la simulation des réécritures, la validation des identités, le compte des clés
avec le nombre entier masqué.
