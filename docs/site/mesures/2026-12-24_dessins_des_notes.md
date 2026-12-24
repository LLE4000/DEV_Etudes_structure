# Les dessins des notes : taille et chevauchements, avant et après (lot DH, étape 5, E2) — mesure du 24/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Réponse du bureau du 19/12/2026 :
« Textes lisibles à l'impression, placés sans chevauchement ; vous verrez les photos avant et après. » Une règle de place
(`rdm/placement.py`), une passe des étiquettes (`acier/etiquettes.py`), une taille minimale par genre de note.

## Conditions

- **Code** : avant, `db5bd3f` (la tête de l'étape 5) ; après, branche `rs/dh5-e2`, commit `5a3d3fb` (la preuve), `4f0dcb4` (les deux
  grands corpus partiels).
- **Avant** : le corpus COMPLET des notes de la fin de l'étape 4 (2 769 documents à dessin), lu sans y toucher.
- **Après** : trois corpus PARTIELS, jugés par la garde elle-même (`tests/test_textes_dessins.py`) — les assemblages (1 452
  documents), la cornière (428 documents) ; puis la PREUVE, les 63 entrées dont un document portait une faute (toutes celles du béton,
  du plancher, de la SAF, des assemblages et les 23 entrées neuves ; douze du garde-corps et douze de la cornière, étalées). Le corpus
  complet se rejoue sur le code réuni, au contrôle final.
- **La taille** d'un texte est celle de son écriture dans le PDF, en points (1 pt = 0,35 mm) ; un INDICE se lit avec son symbole
  (0,70 de son corps, 5,2 pt au moins, comme dans les formules) : il est compté à part.
- **Un chevauchement** : ce que juge `tests/outils_notes/juge_dessins.py` — l'encre commune à deux textes, deux textes collés, un
  texte caché à plus de 15 %, coupé, posé sur le cartouche ou (nouveau) sorti de sa case.

## Le plus petit texte de dessin de chaque genre, et ce qui se touchait

« Fautes avant » : au registre + jamais inscrites. « Notes jugées après » : celles de la preuve (les assemblages et la cornière l'ont
été aussi en entier, au commit `4f0dcb4` : 0 faute).

| genre de note | notes à dessin (avant) | plus petit texte, avant (pt) | après (pt) | notes sous 6 pt, avant | fautes avant | notes jugées après | fautes après |
|---|---:|---:|---:|---:|---:|---:|---:|
| garde-corps | 304 | 3,00 | 6,08 | 304 | 93 + 1 | 16 | 0 |
| cornière | 398 | 6,08 | 6,12 | 0 | 148 | 24 | 0 |
| assemblages | 1 170 | 6,10 | 6,10 | 0 | 14 + 6 | 10 | 0 |
| plancher (charges) | 27 | 2,73 | 6,10 | 27 | 8 + 12 | 16 | 0 |
| dalle, prédalle | 8 | 5,20 | 6,00 | 8 | 7 + 16 | 13 | 0 |
| SAF (fondation d'une grue sur dalle) | 11 | 7,01 | 7,12 | 0 | 2 | 1 | 0 |
| poutre béton | 5 | 5,60 | 6,00 | 5 | 0 | 9 | 0 |
| poutre bois | 20 | 5,40 | 6,00 | 20 | 0 | 1 | 0 |
| document d'essai du kit | 1 | 5,60 | 6,00 | 1 | 0 | 1 | 0 |
| fondations de grue (classeurs) | 58 | 4,54 | inchangé | 33 | 0 | – | – |
| choix de profilé | 384 | 7,00 | inchangé | 0 | 0 | – | – |
| soudures | 376 | 6,95 | inchangé | 0 | 0 | – | – |
| sections (bibliothèque) | 7 | 6,00 | inchangé | 0 | 0 | – | – |

Avant, 272 fautes étaient au registre et 35 autres, que l'étape 4 ne voyait pas, ne l'étaient pas (cas de référence entrés au corpus
à la tête de l'étape 5 : dalle 16, plancher 12, assemblages 6, garde-corps 1). Après : 0 faute, 0 refus en légende ; les 272 entrées
sont « à retirer » (elles sortent du registre au contrôle final).

**Un genre reste sous 6 pt : les fondations de grue** (33 notes sur 58, 4,5 pt au plus bas). Sa note imprime les diagrammes que
l'écran dessine, à l'échelle de leur place : deux éléments par page et le tableau de leurs positions dessous réduisent tout. Les
agrandir demande de recomposer ces schémas, comme le garde-corps ici, ou un élément par page (une page de plus). Aucun
chevauchement. Son plancher est écrit à 4,5 pt (`PLUS_PETIT`) : il ne peut que monter.

## Le garde-corps

Trente états de la grille, étalés, sur les deux codes (la page lue, texte par texte) :

- l'élévation passe de 1:69 – 1:244 à 1:42 – 1:222 : de 1,01 à 2,37 fois plus grande, 1,79 au milieu ;
- 15 états tiennent en 2 pages et 15 en 3, comme avant ;
- hors des dessins, seuls changent l'échelle écrite, les titres « DESSINS — … » et « COUPE A-A … », la ligne de légende, et la mention
  « Suite p. 3 » de cinq états : aucun nombre calculé, aucun taux ;
- la grille entière (240 états) se regèle une fois, à la réunion des parts de l'étape, sur le code réuni.

## Ce que coûte la passe

- Une vue à l'écran, la passe comprise : 1 à 8 ms sur la machine de mesure (Python natif). Une vue où rien ne se touche est rendue
  telle quelle, au bit près.
- La note du garde-corps (temps de processeur, Python natif) : une droite 0,67 → 0,83 s, une en L 0,85 → 0,90 s, une en U 1,58 →
  1,55 s — les vues composées à leur taille coûtent ce que les mises en page essayées une seule fois ont rendu.

## Les témoins de mutation

Chaque mutation est posée dans une copie détachée, registre vidé dans cette copie seule ; la garde doit rougir.

| ce qu'on casse | notes jugées | la garde |
|---|---:|---|
| rien (témoin) | 11 | verte, 0 faute |
| l'intitulé « ÉCHELLE DE L'ÉLÉVATION » remis dans sa case | 11 | rouge : 2 « texte hors de sa case » |
| les textes des dessins du garde-corps à 3 pt | 2 | rouge : 3,00 pt au moins, plancher 6,0 |
| la passe des étiquettes éteinte (cornière, assemblages) | 6 | rouge : 18 fautes (« R = 35,00 kN » sur « aile horizontale rabattue ») |
| l'interligne des formules fixe | 2 | rouge : « z » caché sous la barre d'un radical |
| les libellés d'une coupe béton non rangés | 1 | rouge : 4 fautes (« mm²/m » sur « mm²/m ») |
