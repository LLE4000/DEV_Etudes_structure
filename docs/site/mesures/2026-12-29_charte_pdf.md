# Mesure du 29/12/2026 — la charte des notes PDF : les polices et les tailles des notes en un module

*Migration vers le seul site, étape 4, livraison 4-D (`../MIGRATION_ETAPE_4.md`, § 6 ; `../CHARTE_GRAPHIQUE.md`, § 8).
C'est le pendant, pour le papier, des deux mesures de la charte de l'écran (`2026-12-28_charte_ecran.md`,
`2026-12-29_charte_ecran_echelle.md`).*

## Conditions

- Dépôt `DEV_Etudes_structure`, branche `rs/mig4d-charte-pdf`, commit `6a3e5cc9` ; l'état d'avant est le commit
  `9e4ff8c0` (en ligne depuis le 29/12/2026, 03 h 31 UTC).
- Machine de travail, 4 cœurs ; Python 3.12.3, reportlab 5.1.0, pymupdf 2.3 (les versions que portent les témoins).
- Les relevés et les contrôles sont du 29/12/2026, entre 06 h 00 et 09 h 15 UTC.
- Les outils de travail nommés ici (`releve.py`, `nommer.py`, `tailles.py`) ne sont pas au dépôt : ce sont des outils à
  usage unique. Ce qui dure est dans `ndc_pdf/charte.py` et `tests/test_charte_pdf.py`.

## A. Le relevé d'avant

Le code est lu par le lecteur de Python (`ast`), pas par une recherche de texte : une chaîne égale à un nom de police
est vue où qu'elle soit écrite, un commentaire qui en cite un ne l'est pas.

**142 noms de police écrits en dur, dans 24 fichiers** (hors de la table des fichiers de police, `ndc_pdf/fonts.py`) :

| police | fois | | police | fois |
|---|---:|---|---|---:|
| `Carlito-Bold` | 74 | | `Poppins-Medium` | 3 |
| `Carlito` | 22 | | `Heros-Bold` | 2 |
| `Helvetica-Bold` | 15 | | `Poppins-Bold` | 2 |
| `Helvetica` | 11 | | `Sym` | 2 |
| `Carlito-Italic` | 5 | | `Heros-Italic` | 1 |
| `Heros` | 4 | | `Mono` | 1 |

Les fichiers qui en portaient le plus : la note des fondations de grues (22), la note des poutres en béton armé (22),
celle des charges sur plancher (15), celle des garde-corps (14), les deux notes d'assemblages sur une planche A4
(9 et 9). La même constante `BOLD = "Carlito-Bold"` était écrite six fois, dans six fichiers.

**Les tailles** : trois tables — la planche A4 (`ndc_pdf/styles.Style`, 7 tailles), la note A3
(`acier/note_a3/mise_en_page.py`, 7 tailles), les tableaux des notes d'assemblages (5 tailles) — et cette dernière en
DEUX exemplaires, un par note.

Le premier relevé, celui du plan, donnait 140 noms : il ne voyait pas les deux `Sym` du moteur des formules.

## B. Ce qui est fait

- `ndc_pdf/charte.py` (nouveau) : dix rôles de police et dix-neuf tailles, par gabarit. Le module ne lit rien, pour que
  toute note puisse le lire.
- **133 noms** deviennent des lectures de la charte, dans 23 fichiers ; **1** part avec un paramètre écrit et jamais
  lu (`SectionStyle.mono`) ; **8** restent dans `ndc_pdf/build.py`, un outil de démonstration du kit que rien ne lit —
  exempté PAR SON NOM, avec sa raison, à trancher à l'étape 7.
- Les trois tables de tailles lisent la charte ; celle des tableaux d'assemblages n'a plus qu'une source.

Après : **18 noms de police dans 2 fichiers** — les 10 de la charte, qui les définit, et les 8 de l'outil exempté.

## C. La méthode : un outil qui prouve son travail

Le remplacement n'est pas fait à la main. `nommer.py` lit l'arbre de chaque fichier, remplace chaque nom de police par
le rôle qui a cette valeur, puis PROUVE : l'arbre du fichier neuf, une fois chaque rôle remis à sa valeur, est l'arbre
d'avant — au nœud près, pour les 23 fichiers. Un remplacement qui aurait touché autre chose qu'un nom de police, ou
pris un rôle pour un autre de même valeur là où le sens diffère, se lit dans l'écart ; il n'y en a pas.

Les valeurs CHARGÉES sont comparées de même, avant et après : les sept tailles de la planche A4, les sept de la note
A3, les deux tables des tableaux d'assemblages, les valeurs par défaut du kit. Identiques.

## D. Ce qui reste écrit à l'appel : 323 tailles

Un nombre passé juste après une police dans un appel de dessin. `tailles.py` en trouve **323, dans 24 fichiers, pour
32 valeurs** (8 pt : 68 fois ; 6,2 pt : 26 ; 7,6 pt : 24 ; 8,6 pt : 20). Le plan disait « une quarantaine » : son
relevé ne voyait que celles qui suivent un NOM de police en dur, et la plupart suivent un rôle du style.

Elles ne sont pas nommées : ce sont, pour beaucoup, la même fonction recopiée d'une note à l'autre (le bandeau d'état,
la pastille), que l'étape 5 réunit. Elles sont COMPTÉES, fichier par fichier, dans
`tests/donnees/registres/charte_pdf.json` : ce registre ne peut que rétrécir.

## E. La preuve que les notes n'ont pas changé

- **Le témoin d'identité** tient, de chaque note PDF, le texte ET les pixels de chaque page. Les treize témoins qui
  portent des notes, plus la suite d'ensemble, rejoués sur ce commit : 14 suites vertes, aucune empreinte en écart —
  les 4 941 notes du témoin sont les mêmes, au mot et au pixel. Les neuf autres témoins n'ont pas de note et ne lisent
  aucun fichier touché.
- **La garde** (`tests/test_charte_pdf.py`, 13 contrôles) : six défauts plantés un à un, puis retirés, sont tous vus —
  un nom de police remis en dur dans une note ; une taille de plus à l'appel ; une table qui ne lit plus la charte ;
  un rôle qui nomme une police inconnue ; une taille changée dans la charte sans le document ; un import dans la
  charte.
- **La batterie complète** sur ce commit : 294 suites vertes sur 294, 21 549 contrôles, aucun rouge (174 suites
  rejouées, 120 que rien de changé ne touche).
- **Les dix gardes des notes** (le corpus de 3 324 documents : un texte qui déborde, deux textes qui se chevauchent,
  une page coupée) : vertes toutes les dix, 642 contrôles (48 pour les coupures de pages, 594 pour les neuf autres) —
  le nombre de la porte précédente.
- **La comptabilité des noms de contrôles**, face à la porte précédente : 21 592 noms avant, 21 605 après — aucun
  perdu, aucun déplacé ; 13 nés, ceux de `tests/test_charte_pdf.py`. Une suite n'est pas comparée
  (`tests/test_reperes_ecrans.py`, 13 contrôles, verte dans la batterie) : les gardes, jouées après elle, réécrivent
  un dossier qu'elle lit, et le lanceur tient alors son témoin pour périmé.
- **Le navigateur** : le parcours complet n'est PAS joué sur cette livraison seule. Rien de ce que la page charge pour
  l'écran ne change (§ F) ; la note, elle, est fabriquée dans le navigateur par le paquet des notes, qui gagne un
  fichier. Le parcours est joué une fois, sur la construction qui réunit cette livraison et la suivante (4-B) : son
  résultat est dans `2026-12-29_cles_renommees.md`, et cette livraison ne part pas en ligne avant.

## F. La construction

| | avant (`9e4ff8c0`) | après (`6a3e5cc9`) |
|---|---|---|
| versions des modules (`js/versions.js`) | — | identiques : le fichier n'a pas changé |
| paquet des notes (`moteur/note.zip`) | 159 fichiers | 160 : `ndc_pdf/charte.py` |
| tampon de version du site | `a58e8c1e5d08f59f` | `8fe783f56d6ca8b2` |

Les fichiers des notes ne sont pas dans l'empreinte du calcul d'un module : aucune version ne bouge, aucune marque
« Vérifié » ne tombe.

## G. Les lignes de code (tests à part)

| | avant (`029c09b7`) | après (`6a3e5cc9`) | écart |
|---|---:|---:|---:|
| hors tests | 176 574 | 176 620 | +46 |
| dont le site | 160 104 | 160 150 | +46 |
| tests, à part | 148 745 | 148 892 | +147 |

Cette livraison n'achète pas de lignes : le module de la charte en fait 23, et chaque fichier qui la lit gagne une
ligne d'import. Elle achète UN endroit où changer la police de toutes les notes. Les lignes se gagnent à l'étape 5,
quand les fonctions recopiées d'une note à l'autre n'en font plus qu'une — le registre du § D en tiendra le compte.

## H. Ce qui reste

- `ndc_pdf/build.py` et ses 8 noms de police : à garder ou à retirer, à l'étape 7.
- Les 323 tailles écrites à l'appel : l'étape 5.
- Les notes des poutres et des dalles en béton armé s'écrivent dans une police de BASE du format PDF (`Helvetica`),
  pas dans celle des autres notes. Les unifier SE VOIT, et ces deux générateurs sont validés par le bureau : c'est une
  décision du propriétaire, pas un rangement.
