# La taille du code du site, module par module

*Demande du propriétaire (13/11/2026) : « un petit tableau qui dit combien de lignes de code pour le site, combien par
module ; après chaque lot, on voit la réduction. S'il y a moins de code et que ça donne la même chose, en plus juste,
c'est optimisé. » L'unification commence par la poutre, les dalles et les prédalles.*

**L'outil** : `/usr/bin/python3.12 outils/taille_du_code.py` (le tableau d'aujourd'hui), `--comparer` (aujourd'hui face
à la première mesure, avec l'écart), `--enregistrer "étiquette"` (ajoute la mesure, datée, à
`docs/site/taille_du_code.json` — on en ajoute après chaque lot, on n'en réécrit pas). Son test :
`tests/test_taille_du_code.py`.

**Ce qui est compté** : une *ligne de code* porte une instruction — ni vide, ni commentaire, ni docstring ; « avec
commentaires » compte toutes les lignes. Le *site* est ce que la page charge : le Python du moteur embarqué (la liste
que la construction écrit, `site/web/moteur/manifeste.json`), les générateurs de la note PDF, le JavaScript et les
feuilles de style, la construction des pages. Chaque fichier du site tombe dans UN groupe ; un fichier sans règle fait
échouer le comptage. Hors du site, à part : l'ancien logiciel Streamlit et les tests. *Depuis le 28/11/2026 (règle de
compte 2, dernière section) : la note PDF entière est du site (`note.zip`) ; hors du site, le code que SEUL Streamlit
charge, celui que seuls des tests chargent, les outils et les tests, chaque fichier de code dans un groupe ;
`--comparer` compare à la première mesure de la même règle.*

## Mesure du 13/11/2026 — avant l'unification (commit c020cee)

| Module | Lignes de code | Avec commentaires | Fichiers |
|---|---:|---:|---:|
| Poutres béton armé | 3 618 | 5 215 | 13 |
| Dalles et prédalles | 5 019 | 7 647 | 20 |
| Charges sur plancher | 4 608 | 6 120 | 20 |
| Fondations de grues | 5 307 | 6 990 | 19 |
| Taux d'armature | 2 263 | 3 176 | 9 |
| Enrobage | 1 076 | 1 526 | 7 |
| Maturité du béton | 3 007 | 4 214 | 10 |
| Tableau des armatures | 903 | 1 282 | 6 |
| Données béton | 1 151 | 1 617 | 10 |
| Choix de profilé | 1 453 | 1 999 | 7 |
| Catalogue des profilés | 2 085 | 2 918 | 8 |
| Cornières | 2 902 | 4 228 | 8 |
| Flambement | 1 311 | 1 807 | 8 |
| Assemblages métalliques | 18 397 | 25 054 | 97 |
| Soudures | 3 771 | 4 934 | 13 |
| Garde-corps | 3 032 | 3 983 | 11 |
| Poutres bois | 1 828 | 2 712 | 9 |
| Rigidité du sol | 3 228 | 4 404 | 8 |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 307 | 23 |
| Code commun (écran, note PDF, construction) | 14 926 | 20 126 | 68 |
| **Total du site** | **85 533** | **117 259** | **374** |
| Ancien logiciel Streamlit (hors site) | 23 918 | 32 653 | 71 |
| Tests (hors site) | 66 563 | 81 528 | 146 |

À lire avec l'état des lieux UNI0 (`SUITE_DU_CHANTIER.md`) : la dalle et la prédalle ont un seul écran, mais deux
fichiers de site qui partagent 40 fonctions de même nom (dont 15 copies identiques) ; la poutre a sa propre copie de la
lecture des matériaux ; `beton/dalle/fichier.py` (la lecture des fichiers Streamlit des dalles) est encore expédié
alors que l'écran ne l'appelle plus, et `beton/predalle/fichier.py` ne sert plus qu'à un calcul de y_G — à examiner
au lot 2 (rangement).

## Mesure du 13/11/2026 — après le lot 2a (commit c401951) : l'écran de l'ancien module Prédalles retiré

Résultats identiques (les cas de référence des prédalles, figés avant, passent après). L'écart se lit depuis la
mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 618 | 5 215 | 13 | — |
| Dalles et prédalles | 4 431 | 6 853 | 20 | −588 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 1 453 | 1 999 | 7 | — |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 307 | 23 | — |
| Code commun (écran, note PDF, construction) | 14 912 | 20 115 | 68 | −14 |
| **Total du site** | **84 931** | **116 454** | **374** | **−602** |
| Ancien logiciel Streamlit (hors site) | 23 918 | 32 653 | 71 | — |
| Tests (hors site) | 65 954 | 80 810 | 146 | −609 |

## Mesure du 13/11/2026 — après le lot 3 (commit 85a6a83) : la règle de position des barres

La règle de position est écrite une seule fois (`beton/position.py`, 41 lignes de code, rangé dans le code commun) pour
la poutre, la dalle pleine et la prédalle. Depuis le lot 2a, le site gagne **+161** lignes (dalles et prédalles +30,
poutre +70, code commun +61) : ce que la règle ajoute — le détail de chaque axe dans la fenêtre de calcul, la position
réelle et l'axe de calcul de chaque couche, la relecture des anciennes notes, le cran des flèches, l'import Streamlit de
la poutre corrigé — pèse plus que ce qu'elle retire (les deux comparaisons ancienne/nouvelle règle, `chiffres_changes`,
l'ancienne fonction d'axe). La baisse attendue viendra du rangement des moteurs (une lecture des matériaux, un dessin
commun dalle/prédalle), reporté à un lot suivant (`SUITE_DU_CHANTIER.md`). L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 688 | 5 324 | 13 | +70 |
| Dalles et prédalles | 4 461 | 6 850 | 20 | −558 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 1 453 | 1 999 | 7 | — |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 308 | 23 | — |
| Code commun (écran, note PDF, construction) | 14 973 | 20 272 | 69 | +47 |
| **Total du site** | **85 092** | **116 718** | **375** | **−441** |
| Ancien logiciel Streamlit (hors site) | 23 918 | 32 653 | 71 | — |
| Tests (hors site) | 66 171 | 81 161 | 147 | −392 |

## Mesure du 13/11/2026 — après le lot 4 (commit 3a245b5) : la poutre comme la dalle

La poutre prend l'organisation, les mots et les boutons des dalles (`CHARTE_ERGONOMIE.md` E15). Depuis le lot 3, le site
gagne **+81** lignes : la poutre +54 (le cadenas et la lecture seule d'une poutre verrouillée, le verrou qui suit ses
poutres, le tableau des efforts), les dalles −25 et le code commun +52 — les « mots communs du béton armé » écrits une
fois dans `api_web/etabli_compact.py` (la hauteur détaillée, « A_s,néc ≤ A_s », « A_s néc. » / « A_s posé », les titres
des efforts, la ligne Méthode, le verrou), que la poutre, la dalle et la prédalle lisent ; les copies des dalles sont
retirées. La baisse attendue reste celle du rangement des moteurs (lot 7). L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 742 | 5 424 | 13 | +124 |
| Dalles et prédalles | 4 436 | 6 815 | 20 | −583 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 1 453 | 1 999 | 7 | — |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 308 | 23 | — |
| Code commun (écran, note PDF, construction) | 15 025 | 20 398 | 69 | +99 |
| **Total du site** | **85 173** | **116 909** | **375** | **−360** |
| Ancien logiciel Streamlit (hors site) | 23 918 | 32 653 | 71 | — |
| Tests (hors site) | 66 307 | 81 327 | 147 | −256 |

## Mesure du 14/11/2026 — après les lots 5 et 6 : le joint des prédalles, le gabarit du bureau

Deux fonctions nouvelles, donc du code en plus : depuis le lot 4, le site gagne **+631** lignes. Les dalles et prédalles
+427 — le joint des prédalles (`beton/predalle/joint.py` : la couture, sa pose, la vérification au joint, la longueur ;
son bloc dans « Armatures », sa ligne, sa fenêtre de calcul, son dessin, sa note PDF) et l'option du pas de la couture ;
la poutre +13 (son gabarit) ; le code commun +191 — le gabarit du bureau (`api_web/gabarit.py`, la page « Paramètres »,
`js/gabarit.js`, `js/ecran_parametres.js`) et la lecture d'une saisie partagée par les notes et la page
(`commun.valeurSaisie`, `viderAuFocus`, `segmentAEnvoyer` : sorties de `js/etabli.js`, pas recopiées). La baisse
attendue reste celle du rangement des moteurs (lot 7). L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 755 | 5 453 | 13 | +137 |
| Dalles et prédalles | 4 863 | 7 453 | 21 | −156 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 1 453 | 1 999 | 7 | — |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 308 | 23 | — |
| Code commun (écran, note PDF, construction) | 15 216 | 20 716 | 70 | +290 |
| **Total du site** | **85 804** | **117 894** | **377** | **+271** |
| Ancien logiciel Streamlit (hors site) | 23 918 | 32 653 | 71 | — |
| Tests (hors site) | 67 086 | 82 250 | 148 | +523 |

## Mesure du 14/11/2026 — après le lot 6 des barres en acier : l'écran « Choix de profilé » et sa note PDF

Un module de plus, en vrai : depuis les lots 5 et 6, le site gagne **+3 575** lignes. « Choix de profilé » passe de
1 453 à 4 662 lignes et de 7 à 26 fichiers (+3 209) — le site charge désormais le moteur des barres en acier
(`acier/barre` : la méthode historique NBN B 51-001, l'Eurocode 3 — classes, sections efficaces, flambement,
déversement, interaction —, la statique d'une barre chargée et ses combinaisons, l'écriture des formules), son écran
(`api_web/profil*.py`, `dessin_barre.py`) et sa note PDF (`api_web/note_profil.py`). Le code commun +385 : ce que le
kit des notes a reçu pour cette note (`ndc_pdf` : la substitution repliée et coupée, le texte riche, le petit tableau,
le peintre des dessins en mode riche) et le refus d'une saisie qui dit sa raison (`js/commun.js`). L'ancien moteur du
module (`acier/choix_profil`, un profilé et une flexion), que le site ne charge plus, est compté avec l'ancien logiciel
(+481) jusqu'à son retrait (lot 7 des barres). Les tests +3 709 : les suites des barres, de l'écran et de la note, et
le filtre « barres » du harnais du navigateur. L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 754 | 5 454 | 13 | +136 |
| Dalles et prédalles | 4 845 | 7 437 | 21 | −174 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 4 662 | 6 394 | 26 | +3 209 |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 308 | 23 | — |
| Code commun (écran, note PDF, construction) | 15 601 | 21 265 | 72 | +675 |
| **Total du site** | **89 379** | **122 823** | **398** | **+3 846** |
| Ancien logiciel Streamlit (hors site) | 24 399 | 33 372 | 75 | +481 |
| Tests (hors site) | 70 795 | 86 650 | 155 | +4 232 |

## Mesure du 14/11/2026 — après le lot 4 des barres en acier : l'âme et ses raidisseurs

Depuis le lot 6 des barres, le site gagne **+924** lignes, toutes dans « Choix de profilé » (de 4 662 à 5 586 lignes,
de 26 à 30 fichiers) : la partie 1-5 de l'Eurocode 3 — le voilement de l'âme par cisaillement, l'âme sous une force
concentrée et ses interactions (`acier/barre/ec3_ame.py`), la paire de plats d'un raidisseur (`raidisseurs.py`), le
bloc de l'âme d'une barre et sa décision lieu par lieu (`ame.py`) —, l'enveloppe des vérifications sortie du moteur
dans son fichier (`enveloppe.py`), et ce que l'écran et la note en montrent (la rubrique « Appuis », le bloc « Âme et
raidisseurs », le raidisseur dessiné sur la barre). Le code commun ne bouge pas. Les tests +952 : la suite de l'âme
(`tests/test_barre_ame.py`), les contrôles de l'arrondi d'affichage unique, le filtre « barres » du harnais du
navigateur. L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 754 | 5 454 | 13 | +136 |
| Dalles et prédalles | 4 845 | 7 437 | 21 | −174 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 5 586 | 7 703 | 30 | +4 133 |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 228 | 4 404 | 8 | — |
| Bibliothèques (béton, acier, autres) | 5 648 | 7 308 | 23 | — |
| Code commun (écran, note PDF, construction) | 15 601 | 21 265 | 72 | +675 |
| **Total du site** | **90 303** | **124 132** | **402** | **+4 770** |
| Ancien logiciel Streamlit (hors site) | 24 399 | 33 372 | 75 | +481 |
| Tests (hors site) | 71 747 | 87 812 | 156 | +5 184 |

## Mesure du 14/11/2026 — après les lots 1 et 2 du Générateur SAF : la fondation de grue

Depuis le lot 4 des barres, le site gagne **+3 630** lignes : un module neuf, le **Générateur SAF** (3 439 lignes, 19
fichiers — le moteur et l'écriture des fichiers SAF, `saf/` ; l'écran, son plan et sa note, `api_web/saf*.py`,
`dessin_saf.py`, `note_saf.py` ; les gestes du plan, `js/plan.js` ; sa feuille de style), la fonction d'accès à la
bibliothèque des châssis de grue rangée avec les bibliothèques (`grues/chassis/acces.py`, +79 ; sa base est une donnée,
non comptée), la page de résultats que « Rigidité du sol » prête au Générateur (+64), et le code commun (+48 : le carnet
d'un module, le routeur qui le porte, le .zip). Aucun autre module ne bouge. Les tests +2 789 : le calcul de référence
de l'annexe A, les suites du moteur, de l'export et de l'écran, le filtre « saf » du harnais du navigateur, les cas de
référence du module. L'écart se lit depuis la mesure de départ.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-13 (avant l'unification (poutre, dalle, prédalle)) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 754 | 5 454 | 13 | +136 |
| Dalles et prédalles | 4 845 | 7 437 | 21 | −174 |
| Charges sur plancher | 4 608 | 6 120 | 20 | — |
| Fondations de grues | 5 307 | 6 990 | 19 | — |
| Taux d'armature | 2 263 | 3 176 | 9 | — |
| Enrobage | 1 076 | 1 526 | 7 | — |
| Maturité du béton | 3 007 | 4 214 | 10 | — |
| Tableau des armatures | 903 | 1 282 | 6 | — |
| Données béton | 1 151 | 1 617 | 10 | — |
| Choix de profilé | 5 586 | 7 703 | 30 | +4 133 |
| Catalogue des profilés | 2 085 | 2 918 | 8 | — |
| Cornières | 2 902 | 4 228 | 8 | — |
| Flambement | 1 311 | 1 807 | 8 | — |
| Assemblages métalliques | 18 397 | 25 054 | 97 | — |
| Soudures | 3 771 | 4 934 | 13 | — |
| Garde-corps | 3 032 | 3 983 | 11 | — |
| Poutres bois | 1 828 | 2 712 | 9 | — |
| Rigidité du sol | 3 292 | 4 482 | 8 | +64 |
| Générateur SAF | 3 439 | 4 586 | 19 | +3 439 |
| Bibliothèques (béton, acier, autres) | 5 727 | 7 443 | 27 | +79 |
| Code commun (écran, note PDF, construction) | 15 649 | 21 353 | 73 | +723 |
| **Total du site** | **93 933** | **129 019** | **426** | **+8 400** |
| Ancien logiciel Streamlit (hors site) | 24 399 | 33 372 | 75 | +481 |
| Tests (hors site) | 74 536 | 91 059 | 161 | +7 973 |

## Mesure du 28/11/2026 — audit : le compteur corrigé (règle de compte 2, commit c63eb33)

**La règle de compte change ; le code, presque pas.** L'audit du 28/11/2026 a trouvé trois défauts du compteur, corrigés
dans `outils/taille_du_code.py` :

1. **Les générateurs des notes n'étaient pas comptés dans le site.** Le compteur prenait le paquet du moteur, `ndc_pdf/`
   et `modules/export_pdf*.py`, mais pas le reste du paquet de la note (`site/web/moteur/note.zip`). 19 de ses fichiers
   (5 813 lignes de code : `acier/**/note.py`, les méthodes des cornières et du garde-corps, le rapport d'un projet
   d'assemblages, `modules/treillis.py`) tombaient dans « Ancien logiciel Streamlit », et 2 (588 lignes :
   `plancher/charges/note.py`, `peintre.py`) n'étaient comptés nulle part. Le compteur lit désormais la liste de
   `note.zip` ; `modules/treillis.py` va aux dalles, `acier/rapport_projet.py` aux assemblages.
2. **« Streamlit » mêlait les écrans et du code mort.** La ligne « Streamlit » ne compte plus que le code que LUI SEUL
   charge (64 fichiers, 19 423 lignes). L'ancien moteur du choix de profilé (`acier/choix_profil`, 4 fichiers) et l'aide de
   parité des doubles cornières (`parite.py`), que seuls des tests chargent, ont leur ligne (564 lignes).
   `tests/test_taille_du_code.py` vérifie sur l'arbre des imports qu'aucun fichier du site n'importe un fichier rangé
   « Streamlit », et qu'aucun fichier hors des tests n'importe un fichier rangé « seuls des tests ».
3. **Les outils n'étaient comptés nulle part.** Le lanceur des tests, `outils/`, `tools/`, les maquettes, les scripts des
   docs ont leur ligne (98 fichiers, 15 060 lignes). Le code déposé des bibliothèques tierces (`site/web/vendor/`) n'est
   pas le nôtre : il n'est pas compté. Chaque fichier de code suivi tombe désormais dans UN groupe, et un fichier sans
   règle fait échouer le comptage, hors du site comme dans le site. Le test vérifie que la somme de tous les groupes est
   égale au compte de tous les fichiers de code du dépôt : rien n'est oublié, rien n'est compté deux fois.

**La preuve que seule la règle change** (même arbre, juste avant le retrait du code mort ci-dessous) : l'ancienne règle
donnait site 109 098 + Streamlit 25 800 = 134 898 lignes ; la nouvelle donne site 115 499 + Streamlit seul 19 423 +
seuls des tests 564 = 135 486. L'écart, +588, ce sont exactement les deux fichiers comptés nulle part jusqu'ici. Le
site gagne +6 401 lignes, uniquement par les générateurs des notes rangés chez eux : assemblages +3 079 (12 fichiers),
cornières +1 198 (3), garde-corps +969 (2), charges sur plancher +588 (2), soudures +528 (1), dalles +39 (1).

**Dans le même commit, le code mort hors du calcul est retiré** (−21 lignes du site, aucun résultat ni écran changé) :
`site/web/css/modules/predalle.css` (13 lignes, qu'aucune page ne charge depuis le retrait de l'écran Prédalles, lot 2a),
`construire.fichiers_du_moteur` (2 lignes) et `ndc_pdf/data.all_verdicts` (6 lignes), qu'aucune occurrence n'appelait.
Le reste du code mort relevé par l'audit est dans des fichiers de calcul ou dans `modules/` : il part avec le lot de
chaque module, ou avec la migration (`MIGRATION_STREAMLIT.md`).

**`--comparer` compare à la première mesure de la MÊME règle** (champ `regle` des mesures ; une mesure qui n'en porte pas
est de la règle 1). Comparer cette mesure à celle du 13/11/2026 montrerait un faux grossissement du site de 6 401 lignes.
Les mesures d'avant restent telles quelles.

| Module | Lignes de code | Avec commentaires | Fichiers |
|---|---:|---:|---:|
| Poutres béton armé | 3 753 | 5 453 | 13 |
| Dalles et prédalles | 4 870 | 7 494 | 21 |
| Charges sur plancher | 5 307 | 7 003 | 22 |
| Fondations de grues | 5 307 | 6 991 | 19 |
| Taux d'armature | 2 263 | 3 178 | 9 |
| Enrobage | 1 076 | 1 528 | 7 |
| Maturité du béton | 3 006 | 4 213 | 10 |
| Tableau des armatures | 901 | 1 280 | 6 |
| Données béton | 1 150 | 1 616 | 10 |
| Choix de profilé | 9 989 | 14 497 | 35 |
| Catalogue des profilés | 2 165 | 3 040 | 8 |
| Cornières | 4 113 | 5 829 | 11 |
| Flambement | 1 336 | 1 863 | 8 |
| Assemblages métalliques | 22 388 | 31 501 | 103 |
| Soudures | 4 434 | 5 798 | 14 |
| Garde-corps | 4 118 | 5 397 | 13 |
| Poutres bois | 2 263 | 3 374 | 11 |
| Rigidité du sol | 3 291 | 4 481 | 8 |
| Générateur SAF | 6 319 | 8 608 | 27 |
| Prix des grues | 5 527 | 6 802 | 22 |
| Bibliothèques (béton, acier, autres) | 5 808 | 7 568 | 27 |
| Code commun (écran, note PDF, construction) | 16 094 | 22 096 | 74 |
| **Total du site** | **115 478** | **159 610** | **478** |
| Ancien logiciel Streamlit, le code que lui seul charge (hors site) | 19 423 | 26 651 | 64 |
| Code que seuls des tests chargent : ancien moteur du choix de profilé, aide de parité (hors site) | 564 | 842 | 5 |
| Outils, maquettes et scripts des docs (hors site) | 15 060 | 18 589 | 98 |
| Tests (hors site) | 94 084 | 115 612 | 186 |

La migration hors de Streamlit fera tomber à zéro les deux lignes « Streamlit seul » et « seuls des tests » : c'est la
mesure du retrait (`MIGRATION_STREAMLIT.md` § 7).

## Mesure du 27/12/2026 — départ de la migration vers le seul site (commit 4fac9163)

Le point de départ de la réorganisation du code (`SUITE_DU_CHANTIER.md`, « La migration vers le seul site ») : l'affichage est
réuni et en ligne (étape 1), le témoin d'identité est posé (étape 2). **Demande du propriétaire (26/12/2026) : le moins de
lignes possible, et les lignes des TESTS comptées à part** — c'est ce que fait ce tableau depuis l'origine (sa dernière ligne).
Chaque étape de la migration ajoutera sa mesure ; l'écart se lit depuis l'audit du 28/11/2026 (même règle de compte).

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-11-28 (audit du 28/11/2026, compteur corrigé) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 4 085 | 6 022 | 13 | +332 |
| Dalles et prédalles | 5 367 | 8 301 | 21 | +497 |
| Charges sur plancher | 6 993 | 9 718 | 25 | +1 686 |
| Fondations de grues | 5 848 | 8 059 | 21 | +541 |
| Taux d'armature | 2 273 | 3 206 | 9 | +10 |
| Enrobage | 1 095 | 1 575 | 7 | +19 |
| Maturité du béton | 3 156 | 4 532 | 10 | +150 |
| Tableau des armatures | 907 | 1 295 | 6 | +6 |
| Données béton | 1 150 | 1 616 | 10 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | +1 653 |
| Catalogue des profilés | 2 293 | 3 307 | 9 | +128 |
| Cornières | 4 151 | 6 335 | 16 | +38 |
| Flambement | 1 510 | 2 149 | 8 | +174 |
| Assemblages métalliques | 29 493 | 42 213 | 148 | +7 105 |
| Soudures | 14 247 | 19 506 | 38 | +9 813 |
| Garde-corps | 6 481 | 9 001 | 15 | +2 363 |
| Poutres bois | 2 417 | 3 652 | 11 | +154 |
| Rigidité du sol | 5 326 | 7 543 | 12 | +2 035 |
| Générateur SAF | 7 135 | 9 989 | 28 | +816 |
| Prix des grues | 5 718 | 7 155 | 22 | +191 |
| Bibliothèques (béton, acier, autres) | 12 138 | 16 307 | 44 | +6 330 |
| Code commun (écran, note PDF, construction) | 28 838 | 40 913 | 135 | +12 744 |
| **Total du site** | **162 263** | **229 861** | **649** | **+46 785** |
| Ancien logiciel Streamlit, le code que lui seul charge (hors site) | 20 597 | 28 149 | 66 | +1 174 |
| Code que seuls des tests chargent : ancien moteur du choix de profilé, aide de parité (hors site) | 589 | 894 | 5 | +25 |
| Outils, maquettes et scripts des docs (hors site) | 18 191 | 22 701 | 106 | +3 131 |
| Tests (hors site) | 157 268 | 200 262 | 373 | +63 184 |

À lire :

- **Le site a grossi de 46 785 lignes de code en un mois** (+ 41 %) : les soudures (+ 9 813), les assemblages (+ 7 105), les
  bibliothèques (+ 6 330, dont l'éditeur de section), le code commun (+ 12 744 : les briques d'écran et de note partagées,
  les gardes de l'affichage). C'est ce que la migration doit maintenant réduire, sans rien changer à ce que le site rend
  (le témoin d'identité en est le juge).
- **Ce que l'étape 3 retire** : le code que seul Streamlit charge (20 597 lignes, 66 fichiers) et celui que seuls des tests
  chargent (589) tombent à zéro ; les tests perdent leurs suites d'écran.
- **Les tests comptent 157 268 lignes**, à part : dont 918 pour le témoin d'identité (ses outils et ses 23 suites ; ses
  2,9 Mo de parcours et d'empreintes sont des données, pas du code).


## Mesure du 28/12/2026 — migration, étape 3, premier temps : Streamlit retiré (commit bb52b81c)

L'application Streamlit est retirée du dépôt (`docs/site/mesures/2026-12-27_retrait_streamlit.md`) : ses écrans, ses
suites, ses outils. Le tableau se lit face à la mesure du 27/12/2026, le départ de la migration ; les deux groupes vidés
gardent leur ligne, le retrait se lit dans la colonne des écarts.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le 2026-12-27 (départ de la migration) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 4 085 | 6 023 | 13 | — |
| Dalles et prédalles | 5 367 | 8 302 | 21 | — |
| Charges sur plancher | 6 993 | 9 717 | 25 | — |
| Fondations de grues | 5 848 | 8 059 | 21 | — |
| Taux d'armature | 2 273 | 3 206 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 150 | 1 616 | 10 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 293 | 3 307 | 9 | — |
| Cornières | 4 151 | 6 335 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 29 406 | 42 090 | 148 | −87 |
| Soudures | 14 247 | 19 506 | 38 | — |
| Garde-corps | 6 481 | 9 001 | 15 | — |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 318 | 7 534 | 12 | −8 |
| Générateur SAF | 7 135 | 9 989 | 28 | — |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 138 | 16 307 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 830 | 40 902 | 135 | −8 |
| **Total du site** | **162 160** | **229 719** | **649** | **−103** |
| Ancien logiciel Streamlit, le code que lui seul chargeait (hors site, retiré le 27/12/2026) | 0 | 0 | 0 | −20 597 |
| Code que seuls des tests chargeaient : ancien moteur du choix de profilé, aide de parité (hors site, retiré le 27/12/2026) | 0 | 0 | 0 | −589 |
| Outils, maquettes et scripts des docs (hors site) | 17 029 | 21 303 | 100 | −1 162 |
| Tests (hors site) | 148 482 | 189 982 | 363 | −8 786 |

À lire :

- **Hors tests, le dépôt perd 22 451 lignes de code (−11,1 %)** : 201 640 → 179 189. Le code que seul Streamlit
  chargeait (20 597 lignes, 66 fichiers) et celui que seuls des tests chargeaient (589) sont à zéro ; les outils perdent
  1 162 lignes (les scripts de captures de l'écran, l'extracteur des maquettes).
- **Le site ne bouge presque pas** (−103 lignes) : ce premier temps retire ce que la page ne chargeait pas. Le second
  temps (les définitions que plus rien n'appelle dans les fichiers gardés) puis les étapes 4 à 6 réduisent le site
  lui-même.
- **Les tests, à part : 148 482 lignes** (−8 786, −5,6 %) : les 14 suites d'écran retirées et les parties d'écran des
  suites adaptées en moins ; la parité gelée en plus (son outil, sa garde — ses empreintes sont des données, pas du
  code).

## Mesure du 28/12/2026 — migration, étape 3, second temps : les définitions que seul Streamlit appelait (commit 26bc6adc)

Dans les fichiers que le site garde, les définitions que seuls les écrans Streamlit appelaient sont retirées : 123
définitions (`docs/site/mesures/2026-12-28_code_mort_streamlit.md`). Le tableau se lit face à la mesure du premier temps.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le premier temps (commit bb52b81c) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 4 085 | 6 023 | 13 | — |
| Dalles et prédalles | 5 367 | 8 302 | 21 | — |
| Charges sur plancher | 6 880 | 9 590 | 25 | −113 |
| Fondations de grues | 5 848 | 8 059 | 21 | — |
| Taux d'armature | 2 273 | 3 206 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 150 | 1 616 | 10 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | −8 |
| Cornières | 4 145 | 6 324 | 16 | −6 |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 258 | 40 675 | 147 | −1 148 |
| Soudures | 14 231 | 19 486 | 38 | −16 |
| Garde-corps | 6 474 | 8 991 | 15 | −7 |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 318 | 7 534 | 12 | — |
| Générateur SAF | 7 135 | 9 989 | 28 | — |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 138 | 16 307 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 709 | 40 719 | 135 | −121 |
| **Total du site** | **160 741** | **227 940** | **648** | **−1 419** |
| Outils, maquettes et scripts des docs (hors site) | 17 029 | 21 303 | 100 | — |
| Tests (hors site) | 148 427 | 189 916 | 363 | −55 |

À lire :

- **Hors tests, 1 419 lignes de code en moins (−0,8 %)** : 179 189 → 177 770. Depuis le départ de la migration :
  201 640 → 177 770, soit 23 870 lignes de code en moins (−11,8 %).
- **Le site lui-même : 162 160 → 160 741** (−1 419, un fichier de moins). Les assemblages métalliques en perdent 1 148
  (le rapport détaillé des doubles cornières, le texte de l'onglet « Méthode » des attaches sur poteau, les tables du
  panneau des cotes), le code commun 121 (dont 115 au modèle de la page projet), les charges sur plancher 113 (l'état
  de l'ancien écran), les soudures 16, le catalogue 8, le garde-corps 7, les cornières 6. Commentaires et lignes vides
  compris, ce sont 1 779 lignes de fichier.
- **Les tests, à part : 148 427 lignes** (−55) : les contrôles des définitions retirées.
- **Ce qui réduit encore le site** : les étapes 4 à 6 (une bibliothèque par sujet, les doublons, le rangement), puis
  l'audit — 385 définitions que plus rien n'atteignait déjà avant le retrait y sont inscrites.

## Mesure du 28/12/2026 — migration, étape 4, livraison 4-A1 : une bibliothèque par sujet (commit de74faf0)

Un fichier de données a un lecteur, et une liste que plusieurs modules proposent est écrite une fois
(`docs/site/mesures/2026-12-28_bibliotheques.md`). Le tableau se lit face à la mesure de l'étape 3.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis l'étape 3 (commit 26bc6adc) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 4 075 | 6 007 | 13 | −10 |
| Dalles et prédalles | 5 356 | 8 284 | 21 | −11 |
| Charges sur plancher | 6 870 | 9 574 | 25 | −10 |
| Fondations de grues | 5 849 | 8 060 | 21 | +1 |
| Taux d'armature | 2 274 | 3 207 | 9 | +1 |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | +24 |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 145 | 6 324 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 259 | 40 676 | 147 | +1 |
| Soudures | 14 229 | 19 482 | 38 | −2 |
| Garde-corps | 6 472 | 8 987 | 15 | −2 |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 318 | 7 534 | 12 | — |
| Générateur SAF | 7 136 | 9 990 | 28 | +1 |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 141 | 16 310 | 44 | +3 |
| Code commun (écran, note PDF, construction) | 28 711 | 40 725 | 135 | +2 |
| **Total du site** | **160 739** | **227 984** | **650** | **−2** |
| Outils, maquettes et scripts des docs (hors site) | 17 029 | 21 303 | 100 | — |
| Tests (hors site) | 148 729 | 190 330 | 364 | +302 |

À lire :

- **Hors tests, le compte ne bouge pas** : 177 770 → 177 768 (−2). Ce n'est pas le but de cette livraison : chaque
  copie retirée d'un module (la poutre −10, la dalle −11, le plancher −10) est remplacée par UNE source, écrite une
  fois dans les données béton (+24, deux fichiers neufs). Le gain est ailleurs : ajouter une classe de béton, un
  diamètre ou une nuance se fait en un endroit, et un test refuse le retour des copies.
- **Les tests, à part : 148 729 lignes** (+302) : la garde des sources uniques (`tests/test_bibliotheques_sources.py`).
- **Depuis le départ de la migration**, hors tests : 201 640 → 177 768 (−23 872, −11,8 %).

## Mesure du 28/12/2026 — migration, étape 4, livraison 4-A2 : les lecteurs des anciens fichiers partent (commit cafa6eee)

Le site n'ouvre plus les fichiers enregistrés par l'ancienne application : leurs lecteurs, leurs champs et leurs
boutons partent (`docs/site/mesures/2026-12-28_anciens_fichiers.md`). Le tableau se lit face à la livraison 4-A1.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis 4-A1 (commit de74faf0) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 969 | 5 874 | 13 | −106 |
| Dalles et prédalles | 4 963 | 7 784 | 19 | −393 |
| Charges sur plancher | 6 819 | 9 515 | 25 | −51 |
| Fondations de grues | 5 849 | 8 060 | 21 | — |
| Taux d'armature | 2 274 | 3 207 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 145 | 6 324 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 259 | 40 676 | 147 | — |
| Soudures | 14 215 | 19 465 | 38 | −14 |
| Garde-corps | 6 472 | 8 987 | 15 | — |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 247 | 7 447 | 12 | −71 |
| Générateur SAF | 7 136 | 9 990 | 28 | — |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 141 | 16 310 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 690 | 40 700 | 135 | −21 |
| **Total du site** | **160 083** | **227 163** | **648** | **−656** |
| Outils, maquettes et scripts des docs (hors site) | 17 029 | 21 303 | 100 | — |
| Tests (hors site) | 148 558 | 190 176 | 364 | −171 |

À lire :

- **Hors tests : 177 768 → 177 112 (−656).** Tout vient du site : les deux lecteurs des dalles et des prédalles
  (−393, deux fichiers), le traducteur de l'ancien fichier de poutre (−106), la reprise de l'ancien fichier du sol
  (−71), l'ouverture du fichier JSON du plancher (−51), l'import des soudures (−14), et ce que l'écran commun portait
  pour eux (−21).
- **Les tests, à part : 148 558 lignes** (−171) : les contrôles des lecteurs partis sont remplacés par ceux de leur
  refus, plus courts.
- **Depuis le départ de la migration**, hors tests : 201 640 → 177 112 (−24 528, −12,2 %) ; les tests, à part :
  157 268 → 148 558.

## Mesure du 29/12/2026 — migration, étape 4, livraison 4-C, premier temps : la charte de l'écran en un fichier (commit a2d49831)

La charte graphique de l'écran n'existe plus qu'en UN fichier, et une police, une taille ou une graisse ne s'y écrit
qu'une fois, sous un nom (`docs/site/CHARTE_GRAPHIQUE.md` ; la mesure : `docs/site/mesures/2026-12-28_charte_ecran.md`).
Rien ne change à l'écran. Le tableau se lit face à la livraison 4-A2.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis 4-A2 (commit cafa6eee) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 969 | 5 874 | 13 | — |
| Dalles et prédalles | 4 963 | 7 784 | 19 | — |
| Charges sur plancher | 6 819 | 9 515 | 25 | — |
| Fondations de grues | 5 849 | 8 060 | 21 | — |
| Taux d'armature | 2 274 | 3 207 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 145 | 6 324 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 259 | 40 676 | 147 | — |
| Soudures | 14 215 | 19 465 | 38 | — |
| Garde-corps | 6 472 | 8 987 | 15 | — |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 247 | 7 447 | 12 | — |
| Générateur SAF | 7 136 | 9 990 | 28 | — |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 141 | 16 310 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 711 | 40 732 | 135 | +21 |
| **Total du site** | **160 104** | **227 195** | **648** | **+21** |
| Outils, maquettes et scripts des docs (hors site) | 16 469 | 20 746 | 100 | −560 |
| Tests (hors site) | 148 734 | 190 440 | 366 | +176 |

À lire :

- **Hors tests : 177 112 → 176 573 (−539).** Aux outils, −560 : la copie de la charte que tenaient les maquettes part
  (−800) et l'outil de la charte naît (+240, `outils/charte_ecran.py` : le lecteur des feuilles, les écarts, la
  preuve). Au site, +21 : les noms des polices, des tailles et des graisses dans la charte (+22), une ligne de moins à
  la construction, qui ne recopie plus rien.
- **Aucun module ne bouge** : dans les 27 autres feuilles, une valeur devient un nom, sur la même ligne.
- **Les tests, à part : 148 734 lignes** (+176) : la garde de la charte (162), son aide (9), les suites qui suivent (5).
- **Ce premier temps n'achète pas des lignes.** Il fait que 1 606 déclarations de police ne s'écrivent plus qu'à un
  endroit. Les lignes viendront des doublons (étape 5).
- **Depuis le départ de la migration**, hors tests : 201 640 → 176 573 (−25 067, −12,4 %) ; les tests, à part :
  157 268 → 148 734.

## Mesure du 29/12/2026 — migration, étape 4, livraison 4-C, second temps, ce qui ne se voit pas (commit 029c09b7)

La charte de l'écran porte une graisse par fichier de police servi (cinq, au lieu de sept) et deux tailles nommées de
plus ; 63 écritures en dur quittent le registre (`docs/site/CHARTE_GRAPHIQUE.md` ; la mesure :
`docs/site/mesures/2026-12-29_charte_ecran_echelle.md`). Rien ne change à l'écran. Le tableau se lit face au premier
temps.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le premier temps (commit a2d49831) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 969 | 5 874 | 13 | — |
| Dalles et prédalles | 4 963 | 7 784 | 19 | — |
| Charges sur plancher | 6 819 | 9 515 | 25 | — |
| Fondations de grues | 5 849 | 8 060 | 21 | — |
| Taux d'armature | 2 274 | 3 207 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 642 | 17 467 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 145 | 6 324 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 259 | 40 676 | 147 | — |
| Soudures | 14 215 | 19 465 | 38 | — |
| Garde-corps | 6 472 | 8 987 | 15 | — |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 247 | 7 447 | 12 | — |
| Générateur SAF | 7 136 | 9 990 | 28 | — |
| Prix des grues | 5 718 | 7 155 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 141 | 16 310 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 711 | 40 733 | 135 | — |
| **Total du site** | **160 104** | **227 196** | **648** | **—** |
| Outils, maquettes et scripts des docs (hors site) | 16 470 | 20 749 | 100 | +1 |
| Tests (hors site) | 148 745 | 190 458 | 366 | +11 |

À lire :

- **Hors tests : 176 573 → 176 574 (+1).** Une ligne à l'outil de la charte, qui reconnaît un raccourci `font:` écrit
  tout en jetons. Au site, rien : une valeur devient un nom, sur la même ligne ; deux noms partent de la charte, deux
  y naissent.
- **Les tests, à part : 148 745 lignes** (+11) : le contrôle « une graisse par fichier servi », et trois cas de plus à
  celui des écritures en dur.
- **Cette partie n'achète pas de lignes non plus.** Elle fait que la charte n'a plus deux noms pour un même rendu, et
  que les douze tailles les plus employées du site sont toutes nommées.
- **Depuis le départ de la migration**, hors tests : 201 640 → 176 574 (−25 066, −12,4 %) ; les tests, à part :
  157 268 → 148 745.

## Mesure du 29/12/2026 — migration, étape 4, livraison 4-D : la charte des notes PDF (commit 6a3e5cc9)

Les polices et les tailles des notes PDF s'écrivent en un module, `ndc_pdf/charte.py` ; 133 noms de police écrits en
dur deviennent des lectures de ce module (`docs/site/CHARTE_GRAPHIQUE.md`, § 8 ; la mesure :
`docs/site/mesures/2026-12-29_charte_pdf.md`). Aucune note ne change. Le tableau se lit face à la livraison précédente.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis 4-C, second temps (commit 029c09b7) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 970 | 5 875 | 13 | +1 |
| Dalles et prédalles | 4 964 | 7 785 | 19 | +1 |
| Charges sur plancher | 6 820 | 9 516 | 25 | +1 |
| Fondations de grues | 5 850 | 8 061 | 21 | +1 |
| Taux d'armature | 2 274 | 3 207 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 643 | 17 468 | 41 | +1 |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 146 | 6 325 | 16 | +1 |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 262 | 40 679 | 147 | +3 |
| Soudures | 14 217 | 19 467 | 38 | +2 |
| Garde-corps | 6 473 | 8 988 | 15 | +1 |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 247 | 7 447 | 12 | — |
| Générateur SAF | 7 136 | 9 990 | 28 | — |
| Prix des grues | 5 719 | 7 156 | 22 | +1 |
| Bibliothèques (béton, acier, autres) | 12 142 | 16 311 | 44 | +1 |
| Code commun (écran, note PDF, construction) | 28 743 | 40 790 | 136 | +32 |
| **Total du site** | **160 150** | **227 267** | **649** | **+46** |
| Outils, maquettes et scripts des docs (hors site) | 16 470 | 20 749 | 100 | — |
| Tests (hors site) | 148 892 | 190 678 | 367 | +147 |

À lire :

- **Hors tests : 176 574 → 176 620 (+46).** Le module de la charte fait 23 lignes, et chaque fichier qui le lit gagne
  une ligne d'import. Cette livraison n'achète pas de lignes : elle achète UN endroit où changer la police de toutes
  les notes.
- **Les tests, à part : 148 892 lignes** (+147) : la garde de la charte des notes, `tests/test_charte_pdf.py`.
- **Les lignes se gagnent à l'étape 5.** 323 tailles restent écrites à l'appel, pour beaucoup dans des fonctions
  recopiées d'une note à l'autre ; elles sont comptées, fichier par fichier, dans un registre qui ne peut que rétrécir.
- **Depuis le départ de la migration**, hors tests : 201 640 → 176 620 (−25 020, −12,4 %) ; les tests, à part :
  157 268 → 148 892.

## Mesure du 29/12/2026 — migration, étape 4, livraison 4-B : un seul nom de clé par grandeur (commit 66dba26f)

27 clés d'état changent de nom dans cinq modules, et une table dans le routeur relit les notes d'avant
(`docs/site/MIGRATION_ETAPE_4.md`, § 7 ; la mesure : `docs/site/mesures/2026-12-29_cles_renommees.md`). Aucune valeur
ne change. Le tableau se lit face à la livraison précédente.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis 4-D (commit 6a3e5cc9) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 970 | 5 875 | 13 | — |
| Dalles et prédalles | 4 964 | 7 785 | 19 | — |
| Charges sur plancher | 6 820 | 9 516 | 25 | — |
| Fondations de grues | 5 850 | 8 061 | 21 | — |
| Taux d'armature | 2 274 | 3 207 | 9 | — |
| Enrobage | 1 095 | 1 575 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 643 | 17 468 | 41 | — |
| Catalogue des profilés | 2 285 | 3 294 | 9 | — |
| Cornières | 4 146 | 6 325 | 16 | — |
| Flambement | 1 510 | 2 149 | 8 | — |
| Assemblages métalliques | 28 262 | 40 679 | 147 | — |
| Soudures | 14 217 | 19 467 | 38 | — |
| Garde-corps | 6 473 | 8 988 | 15 | — |
| Poutres bois | 2 417 | 3 652 | 11 | — |
| Rigidité du sol | 5 247 | 7 447 | 12 | — |
| Générateur SAF | 7 136 | 9 990 | 28 | — |
| Prix des grues | 5 719 | 7 156 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 142 | 16 311 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 768 | 40 827 | 136 | +25 |
| **Total du site** | **160 175** | **227 304** | **649** | **+25** |
| Outils, maquettes et scripts des docs (hors site) | 16 470 | 20 749 | 100 | — |
| Tests (hors site) | 149 187 | 191 133 | 369 | +295 |

À lire :

- **Hors tests : 176 620 → 176 645 (+25).** La table des 27 noms d'avant et la fonction qui la lit, dans le routeur.
  Les cinq modules renommés ne gagnent ni ne perdent une ligne : un nom en remplace un autre, sur la même ligne.
- **Les tests, à part : 149 187 lignes** (+295) : la suite des clés renommées (`tests/test_cles_renommees.py`) et
  l'aide qui lit la table à l'envers pour les témoins qui ne se refont pas (`tests/noms_d_avant.py`).
- **Cette livraison n'achète pas de lignes non plus.** Elle achète des noms : `classe` ne veut plus dire trois choses,
  et un coefficient s'appelle `gamma_M0` dans tous les modules.
- **L'étape 4 a rangé, pas réduit** : 177 770 lignes hors tests à son départ, 176 645 après sa cinquième livraison
  (−1 125). Il lui reste la partie visible de la charte de l'écran, qui attend l'accord du propriétaire. La réduction
  est l'affaire de l'étape 5, les doublons.
- **Depuis le départ de la migration**, hors tests : 201 640 → 176 645 (−24 995, −12,4 %) ; les tests, à part :
  157 268 → 149 187.

## Mesure du 29/12/2026 — migration, étape 5, première livraison : les mises en page retirées et les copies réunies (commit 253a6970)

Première livraison de l'étape 5, les doublons (`docs/site/MIGRATION_ETAPE_5.md` ; la mesure :
`docs/site/mesures/2026-12-29_notes_retirees_et_copies.md`). Rien de ce que le site calcule, affiche ou imprime ne
change. Le tableau se lit face à la livraison précédente.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis 4-B (commit 66dba26f) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 3 172 | 4 748 | 13 | −798 |
| Dalles et prédalles | 4 459 | 7 084 | 18 | −505 |
| Charges sur plancher | 6 817 | 9 512 | 25 | −3 |
| Fondations de grues | 5 844 | 8 055 | 21 | −6 |
| Taux d'armature | 2 270 | 3 197 | 9 | −4 |
| Enrobage | 1 092 | 1 572 | 7 | −3 |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 590 | 17 393 | 41 | −53 |
| Catalogue des profilés | 2 277 | 3 280 | 9 | −8 |
| Cornières | 4 142 | 6 319 | 16 | −4 |
| Flambement | 1 508 | 2 144 | 8 | −2 |
| Assemblages métalliques | 26 123 | 37 872 | 150 | −2 139 |
| Soudures | 14 115 | 19 333 | 38 | −102 |
| Garde-corps | 6 464 | 8 975 | 15 | −9 |
| Poutres bois | 2 413 | 3 648 | 11 | −4 |
| Rigidité du sol | 5 246 | 7 446 | 12 | −1 |
| Générateur SAF | 7 116 | 9 961 | 28 | −20 |
| Prix des grues | 5 713 | 7 148 | 22 | −6 |
| Bibliothèques (béton, acier, autres) | 12 133 | 16 294 | 44 | −9 |
| Code commun (écran, note PDF, construction) | 28 754 | 40 805 | 136 | −14 |
| **Total du site** | **156 485** | **222 318** | **651** | **−3 690** |
| Outils, maquettes et scripts des docs (hors site) | 16 470 | 20 748 | 100 | — |
| Tests (hors site) | 149 232 | 191 335 | 370 | +45 |

À lire :

- **Hors tests : 176 645 → 172 955 (−3 690).** C'est la première livraison qui retire des lignes depuis le retrait de
  Streamlit. Trois modules portent l'essentiel : les assemblages (−2 139 : la page A4 de leurs notes, que le site
  n'imprimait plus, et leurs lectures réunies en trois modules communs), les poutres (−798) et les dalles (−505) :
  l'ancienne mise en page de leurs notes et la seconde table des treillis.
- **Les tests, à part : 149 232 lignes** (+45) : les contrôles qui lisaient la page A4 lisent la note A3, par une aide
  nouvelle (`tests/note_a3_lue.py`).
- **Depuis le départ de la migration**, hors tests : 201 640 → 172 955 (−28 685, −14,2 %) ; les tests, à part :
  157 268 → 149 232.

## Mesure du 29/12/2026 — migration, étape 5, seconde livraison : les notes sur le calcul du moteur (commit c408c81a)

Seconde livraison de l'étape 5 (`docs/site/MIGRATION_ETAPE_5.md` ; la mesure :
`docs/site/mesures/2026-12-29_notes_sur_le_calcul_du_moteur.md`). Les notes des poutres, des dalles et des prédalles
lisent le calcul du moteur au lieu de le refaire ; aucune note ne change. Le commit mesuré porte le code de `6dcba7cc`, la
tête contrôlée : il n'y ajoute qu'un document. Le tableau se lit face à la première livraison.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis la première livraison (commit 253a6970) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 739 | 4 148 | 11 | −433 |
| Dalles et prédalles | 4 112 | 6 583 | 17 | −347 |
| Charges sur plancher | 6 817 | 9 512 | 25 | — |
| Fondations de grues | 5 844 | 8 055 | 21 | — |
| Taux d'armature | 2 270 | 3 197 | 9 | — |
| Enrobage | 1 092 | 1 572 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 174 | 1 705 | 12 | — |
| Choix de profilé | 11 590 | 17 393 | 41 | — |
| Catalogue des profilés | 2 277 | 3 280 | 9 | — |
| Cornières | 4 142 | 6 319 | 16 | — |
| Flambement | 1 508 | 2 144 | 8 | — |
| Assemblages métalliques | 26 123 | 37 872 | 150 | — |
| Soudures | 14 115 | 19 333 | 38 | — |
| Garde-corps | 6 464 | 8 975 | 15 | — |
| Poutres bois | 2 413 | 3 648 | 11 | — |
| Rigidité du sol | 5 246 | 7 446 | 12 | — |
| Générateur SAF | 7 116 | 9 961 | 28 | — |
| Prix des grues | 5 713 | 7 148 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 133 | 16 294 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 754 | 40 805 | 136 | — |
| **Total du site** | **155 705** | **221 217** | **648** | **−780** |
| Outils, maquettes et scripts des docs (hors site) | 16 475 | 20 759 | 100 | +5 |
| Tests (hors site) | 149 236 | 191 411 | 370 | +4 |

- **Hors tests : 172 955 → 172 180 (−775).** Deux modules : les poutres (−433) et les dalles (−347) perdent la seconde
  copie du calcul de leurs notes et l'ancienne entrée ; le dossier `modules/` n'existe plus.
- **Les tests, à part : 149 236 lignes** (+4).
- **L'étape 5 a réduit** : 176 645 lignes hors tests à son départ, 172 180 après ses deux livraisons (−4 465, −2,5 %). Le
  site seul passe de 160 175 à 155 705 lignes.
- **Depuis le départ de la migration**, hors tests : 201 640 → 172 180 (−29 460, −14,6 %) ; les tests, à part : 157 268 →
  149 236.

## Mesure du 29/12/2026 — migration, étape 6 : le rangement, le complément de l'étape 5, la charte visible (commit 1dff41a1)

L'étape 6 (`docs/site/MIGRATION_ETAPE_6.md`), le complément de l'étape 5 et la partie visible de la charte de l'écran,
contrôlés et mis en ligne ensemble (la mesure : `docs/site/mesures/2026-12-29_rangement.md`). Rien de ce que le site
calcule ou imprime ne change ; à l'écran, 35 réglages de taille bougent d'un demi-pixel. Le tableau se lit face à l'étape
5. Mesuré sur `1dff41a1` ; les trois commits de correction de la porte n'ajoutent aucune ligne de code (quatre lignes de
commentaire).

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis l'étape 5 (commit c408c81a) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 739 | 4 148 | 11 | — |
| Dalles et prédalles | 4 112 | 6 583 | 17 | — |
| Charges sur plancher | 6 817 | 9 512 | 25 | — |
| Fondations de grues | 5 844 | 8 055 | 21 | — |
| Taux d'armature | 2 270 | 3 197 | 9 | — |
| Enrobage | 1 092 | 1 572 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 295 | 6 | — |
| Données béton | 1 173 | 1 704 | 12 | −1 |
| Choix de profilé | 11 590 | 17 393 | 41 | — |
| Catalogue des profilés | 2 276 | 3 279 | 9 | −1 |
| Cornières | 4 142 | 6 319 | 16 | — |
| Flambement | 1 508 | 2 144 | 8 | — |
| Assemblages métalliques | 24 033 | 35 442 | 152 | −2 090 |
| Soudures | 14 114 | 19 332 | 38 | −1 |
| Garde-corps | 6 464 | 8 975 | 15 | — |
| Poutres bois | 2 412 | 3 647 | 11 | −1 |
| Rigidité du sol | 5 246 | 7 446 | 12 | — |
| Générateur SAF | 7 116 | 9 961 | 28 | — |
| Prix des grues | 5 713 | 7 148 | 22 | — |
| Bibliothèques (béton, acier, autres) | 12 112 | 16 278 | 44 | −21 |
| Code commun (écran, note PDF, construction) | 28 241 | 40 158 | 136 | −513 |
| **Total du site** | **153 077** | **218 120** | **650** | **−2 628** |
| Outils, maquettes et scripts des docs (hors site) | 16 996 | 21 439 | 101 | +521 |
| Tests (hors site) | 151 246 | 193 956 | 380 | +2 010 |

- **Hors tests : 172 180 → 170 073 (−2 107) ; les tests, à part : 149 236 → 151 246 (+2 010).** L'étape 6 range, elle ne
  réduit pas : le site, les outils et les tests ensemble passent de 321 416 à 321 319 lignes (−97).
- **Ce qui quitte le site n'est pas supprimé.** La validation des exemples publiés des assemblages rejoint les tests (−2
  090 au module, avec le complément de l'étape 5) ; le générateur des maquettes, que la construction ne charge plus,
  rejoint les outils (−513 au code commun, +521 aux outils).
- **Ce qui part vraiment** : les aides recopiées d'un moteur d'assemblage à l'autre (le complément de l'étape 5) et 24
  lignes de réglages de la charte. Le rangement, lui, ajoute les neuf fichiers d'exemples et le catalogue des modules.
- **Depuis le départ de la migration**, hors tests : 201 640 → 170 073 (−31 567, −15,7 %) ; les tests, à part : 157 268 →
  151 246.

## Mesure du 30/12/2026 — migration, étape 7 : le code mort retiré, les calculs jamais parcourus relus (commit 29cc1f56)

L'étape 7 (`docs/site/MIGRATION_ETAPE_7.md`), livraisons 7-B, 7-C et 7-E (la mesure :
`docs/site/mesures/2026-12-30_relecture_du_calcul.md`). Rien de ce que le site calcule ou imprime ne change sur une saisie
ordinaire ; un défaut de lecture d'un nombre négatif est corrigé dans les prix des grues. Le tableau se lit face à l'étape
6.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis l'étape 6 (commit 1dff41a1) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 723 | 4 128 | 11 | −16 |
| Dalles et prédalles | 4 105 | 6 569 | 17 | −7 |
| Charges sur plancher | 6 807 | 9 497 | 25 | −10 |
| Fondations de grues | 5 844 | 8 055 | 21 | — |
| Taux d'armature | 2 267 | 3 192 | 9 | −3 |
| Enrobage | 1 092 | 1 572 | 7 | — |
| Maturité du béton | 3 156 | 4 532 | 10 | — |
| Tableau des armatures | 907 | 1 297 | 6 | — |
| Données béton | 1 173 | 1 704 | 12 | — |
| Choix de profilé | 11 588 | 17 389 | 41 | −2 |
| Catalogue des profilés | 2 276 | 3 279 | 9 | — |
| Cornières | 4 134 | 6 304 | 16 | −8 |
| Flambement | 1 505 | 2 139 | 8 | −3 |
| Assemblages métalliques | 23 971 | 35 323 | 152 | −62 |
| Soudures | 13 968 | 19 138 | 38 | −146 |
| Garde-corps | 6 443 | 8 941 | 15 | −21 |
| Poutres bois | 2 412 | 3 647 | 11 | — |
| Rigidité du sol | 5 246 | 7 446 | 12 | — |
| Générateur SAF | 7 109 | 9 947 | 28 | −7 |
| Prix des grues | 5 708 | 7 143 | 22 | −5 |
| Bibliothèques (béton, acier, autres) | 12 112 | 16 278 | 44 | — |
| Code commun (écran, note PDF, construction) | 28 211 | 40 111 | 136 | −30 |
| **Total du site** | **152 757** | **217 631** | **650** | **−320** |
| Outils, maquettes et scripts des docs (hors site) | 16 996 | 21 439 | 101 | — |
| Tests (hors site) | 151 424 | 194 235 | 381 | +178 |

- **Hors tests : 170 073 → 169 753 (−320) ; les tests, à part : 151 246 → 151 424 (+178).**
- **Ce qui part** : 64 unités que rien n'exécutait ni ne nommait. Les soudures d'abord (−146 : treize primitives du canevas
  de dessin, des aides de l'écran), puis les assemblages (−62), le code commun (−30), le garde-corps (−21).
- **Ce qui s'ajoute, aux tests** : `tests/test_audit3_branches.py`, 27 contrôles à la main sur les calculs qu'aucune suite
  ne parcourait.
- **Depuis le départ de la migration**, hors tests : 201 640 → 169 753 (−31 887, −15,8 %) ; les tests, à part : 157 268 →
  151 424.

## Mesure du 30/12/2026 — le rangement de nuit (commit 0204521f)

Les restes de l'audit d'après migration (A2 à A6 du plan, `SUITE_DU_CHANTIER.md` ; la mesure :
`docs/site/mesures/2026-12-30_rangement_de_nuit.md`). Rien de ce que le site calcule, affiche ou imprime ne change. Le
tableau se lit face à l'étape 7.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis l'étape 7 (commit 29cc1f56) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 659 | 4 050 | 11 | −64 |
| Dalles et prédalles | 3 996 | 6 457 | 17 | −109 |
| Charges sur plancher | 6 760 | 9 469 | 28 | −47 |
| Fondations de grues | 5 768 | 7 972 | 21 | −76 |
| Taux d'armature | 2 240 | 3 158 | 9 | −27 |
| Enrobage | 1 107 | 1 595 | 7 | +15 |
| Maturité du béton | 3 123 | 4 491 | 10 | −33 |
| Tableau des armatures | 889 | 1 279 | 6 | −18 |
| Données béton | 1 170 | 1 701 | 12 | −3 |
| Choix de profilé | 11 416 | 17 166 | 41 | −172 |
| Catalogue des profilés | 2 271 | 3 287 | 10 | −5 |
| Cornières | 4 045 | 6 189 | 16 | −89 |
| Flambement | 1 428 | 2 048 | 8 | −77 |
| Assemblages métalliques | 23 943 | 35 295 | 152 | −28 |
| Soudures | 13 929 | 19 111 | 42 | −39 |
| Garde-corps | 6 352 | 8 846 | 15 | −91 |
| Poutres bois | 2 348 | 3 565 | 11 | −64 |
| Rigidité du sol | 5 238 | 7 472 | 16 | −8 |
| Générateur SAF | 7 026 | 9 854 | 28 | −83 |
| Prix des grues | 5 688 | 7 121 | 22 | −20 |
| Bibliothèques (béton, acier, autres) | 11 950 | 16 091 | 44 | −162 |
| Code commun (écran, note PDF, construction) | 27 840 | 39 746 | 140 | −371 |
| **Total du site** | **151 186** | **215 963** | **666** | **−1 571** |
| Outils, maquettes et scripts des docs (hors site) | 16 993 | 21 442 | 101 | −3 |
| Tests (hors site) | 151 571 | 194 493 | 383 | +147 |

- **Hors tests : 169 753 → 168 179 (−1 574) ; les tests, à part : 151 424 → 151 571 (+147).**
- **Ce qui part** : les petites copies hors des assemblages — les gestes d'une liste d'éléments, l'identification d'une
  note, les formules du béton armé, les traits des dessins, le gabarit des notes en paysage —, le second lecteur du
  catalogue, et les imports, variables et textes que rien n'employait.
- **Ce qui s'ajoute** : les en-têtes des fichiers nés du découpage de trois écrans (plancher, soudures, sol : quatorze
  fichiers au lieu de trois) ; aux tests, `tests/test_branches_rares.py` et `tests/mutations.py`.
- **Depuis le départ de la migration**, hors tests : 201 640 → 168 179 (−33 461, −16,6 %) ; les tests, à part : 157 268 →
  151 571.

## Mesure du 31/12/2026 — deux notes, moins d'attente, des retouches (commit 7da2b07c)

La seconde livraison de la nuit (`SUITE_DU_CHANTIER.md`, « La même nuit, une seconde livraison » ; la mesure des attentes :
`docs/site/mesures/2026-12-31_moins_d_attente.md`). Celle-ci AJOUTE : deux notes PDF que le site n'avait pas. Le tableau se
lit face au rangement de nuit.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis le rangement de nuit (commit 0204521f) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 659 | 4 050 | 11 | — |
| Dalles et prédalles | 3 996 | 6 457 | 17 | — |
| Charges sur plancher | 6 761 | 9 470 | 28 | +1 |
| Fondations de grues | 5 768 | 7 972 | 21 | — |
| Taux d'armature | 2 384 | 3 367 | 10 | +144 |
| Enrobage | 1 106 | 1 594 | 7 | −1 |
| Maturité du béton | 3 306 | 4 771 | 11 | +183 |
| Tableau des armatures | 889 | 1 279 | 6 | — |
| Données béton | 1 169 | 1 700 | 12 | −1 |
| Choix de profilé | 11 417 | 17 183 | 41 | +1 |
| Catalogue des profilés | 2 271 | 3 287 | 10 | — |
| Cornières | 4 052 | 6 196 | 16 | +7 |
| Flambement | 1 428 | 2 048 | 8 | — |
| Assemblages métalliques | 23 961 | 35 329 | 152 | +18 |
| Soudures | 13 929 | 19 111 | 42 | — |
| Garde-corps | 6 352 | 8 846 | 15 | — |
| Poutres bois | 2 348 | 3 565 | 11 | — |
| Rigidité du sol | 5 238 | 7 472 | 16 | — |
| Générateur SAF | 6 872 | 9 671 | 28 | −154 |
| Prix des grues | 5 691 | 7 127 | 22 | +3 |
| Bibliothèques (béton, acier, autres) | 11 935 | 16 073 | 44 | −15 |
| Code commun (écran, note PDF, construction) | 28 109 | 40 118 | 141 | +269 |
| **Total du site** | **151 641** | **216 686** | **669** | **+455** |
| Outils, maquettes et scripts des docs (hors site) | 16 993 | 21 442 | 101 | — |
| Tests (hors site) | 152 277 | 195 409 | 386 | +706 |

- **Hors tests : 168 179 → 168 634 (+455) ; les tests, à part : 151 571 → 152 277 (+706).**
- **Ce qui s'ajoute** : les notes du taux d'armature et de la maturité (`api_web/note_taux.py`, `api_web/note_age.py`) ; aux
  tests, `tests/test_note_taux.py`, `tests/test_note_age.py` et `tests/test_raccourcis.py`, qui tient chaque raccourci de
  calcul à la règle écrite en clair.
- **Ce qui passe au code commun** : la planche à figures de la note du générateur SAF (154 lignes de moins à ce module)
  devient celle des trois notes (`ndc_pdf/figures.py`).
- **Depuis le départ de la migration**, hors tests : 201 640 → 168 634 (−33 006, −16,4 %) ; les tests, à part : 157 268 →
  152 277.

## Mesure du 01/01/2027 — six notes de plus, des bibliothèques plus simples, des notes plus lisibles (commit bd2598bf)

Une seule livraison (`SUITE_DU_CHANTIER.md`, « Le 31/12/2026, une troisième livraison » et les réponses du 01/01/2027) :
les six notes PDF qui manquaient, des bibliothèques plus simples, et des notes plus lisibles — garde-corps et plancher en
A3, une page de garde partout. Le tableau se lit face à la version EN LIGNE, celle des deux notes de la nuit.

| Module | Lignes de code | Avec commentaires | Fichiers | Écart depuis la version en ligne (commit 7da2b07c) |
|---|---:|---:|---:|---:|
| Poutres béton armé | 2 661 | 4 055 | 11 | +2 |
| Dalles et prédalles | 3 996 | 6 457 | 17 | — |
| Charges sur plancher | 6 467 | 9 189 | 30 | −294 |
| Fondations de grues | 5 771 | 7 978 | 21 | +3 |
| Taux d'armature | 2 384 | 3 367 | 10 | — |
| Enrobage | 1 173 | 1 697 | 8 | +67 |
| Maturité du béton | 3 306 | 4 771 | 11 | — |
| Tableau des armatures | 937 | 1 352 | 7 | +48 |
| Données béton | 1 245 | 1 822 | 13 | +76 |
| Choix de profilé | 11 382 | 17 147 | 41 | −35 |
| Catalogue des profilés | 2 337 | 3 388 | 11 | +66 |
| Cornières | 4 021 | 6 164 | 16 | −31 |
| Flambement | 1 490 | 2 148 | 9 | +62 |
| Assemblages métalliques | 23 964 | 35 335 | 152 | +3 |
| Soudures | 13 855 | 19 024 | 42 | −74 |
| Garde-corps | 5 604 | 7 892 | 16 | −748 |
| Poutres bois | 2 348 | 3 565 | 11 | — |
| Rigidité du sol | 5 410 | 7 734 | 17 | +172 |
| Générateur SAF | 6 873 | 9 676 | 28 | +1 |
| Prix des grues | 5 733 | 7 187 | 22 | +42 |
| Bibliothèques (béton, acier, autres) | 11 570 | 15 638 | 44 | −365 |
| Code commun (écran, note PDF, construction) | 28 368 | 40 453 | 142 | +259 |
| **Total du site** | **150 895** | **216 039** | **679** | **−746** |
| Outils, maquettes et scripts des docs (hors site) | 16 989 | 21 435 | 101 | −4 |
| Tests (hors site) | 151 325 | 194 123 | 386 | −952 |

- **Hors tests : 168 634 → 167 884 (−750) ; les tests, à part : 152 277 → 151 325 (−952).**
- **Ce qui s'ajoute** : les notes du flambement, de la rigidité du sol, de l'enrobage, du tableau des armatures, du
  catalogue des profilés et des données béton (`api_web/note_*.py`), sur un squelette commun (`api_web/note_planches.py`,
  rangé au code commun).
- **Ce qui part** : les deux notes A4 du garde-corps (6 352 → 5 604) et du plancher (6 761 → 6 467), remplacées par des notes
  écrites avec le kit A3 des notes acier ; les options au-dessus des tableaux des bibliothèques (11 935 → 11 570 ;
  `BIBLIOTHEQUES.md` § 11) ; les gestes de mise en page que plus aucune note n'appelait.
- **Depuis le départ de la migration**, hors tests : 201 640 → 167 884 (−33 756, −16,7 %) ; les tests, à part :
  157 268 → 151 325.
