# Garde-corps — proposition d'écran

*Proposition du 23/12/2026, en attente de décision. Rien n'est en ligne : ce sont des maquettes. Module concerné :
la page « Garde-corps » et son moteur `acier/garde_corps/` (référence : `GARDE_CORPS.md`). Les formules ne changent
pas : la méthode à l'ELS reste celle du moteur.*

## Synthèse

La demande : une interface plus intelligente, où l'on choisit ; un dessin du garde-corps mieux fait ; les charges des
normes, qu'on peut aussi définir à la main ; et une vérification qui se lit pièce par pièce (le montant : sa flexion,
sa déformation).

La réponse tient en une phrase : **on définit, on voit, on vérifie.** La rubrique ouverte à gauche choisit la pièce ;
le dessin la montre, avec son schéma de calcul ; la colonne de droite la détaille, critère par critère. La page garde
sa disposition (données, dessin, résultats) aux trois formats.

| | Aujourd'hui | Proposé |
|---|---|---|
| Les rubriques | six : Garde-corps, Tronçons, Remplissage, Charges, Fixation, Hypothèses | huit, une par pièce : Garde-corps, Travées, Charges, Montant, Main courante, Remplissage, Fixation, Hypothèses |
| Le type, la forme, la fixation | une liste de texte pour le type, des boutons de texte pour la forme et la fixation | des vignettes dessinées, et la phrase du moteur qui dit ce que le type contient |
| Les charges | une liste déroulante ; q_h verrouillée tant qu'on n'a pas choisi « valeur libre » ; l'origine des valeurs dans les infobulles | l'usage en pastilles avec sa charge ; l'origine de chaque valeur à côté d'elle ; on tape sa valeur, elle passe en « manuel », une flèche ramène la norme |
| Le choix d'une section | dans la colonne des résultats ; la plus légère qui tient au survol d'une étoile | dans la rubrique de la pièce, avec la plus légère qui tient et son taux, à appliquer d'un clic |
| Le dessin | six vues à choisir à la main ; l'élévation porte la géométrie, les charges, les noms et un taux | l'élévation (la géométrie seule) et UN détail qui suit la rubrique : coupe A-A, les quatre cas de charge, le schéma de calcul de la pièce, la fixation |
| Les résultats | un critère par pièce, le plus défavorable | la pièce choisie dépliée : flexion, cisaillement, flèche (déversement pour un barreau ; traction et interaction pour les ancrages) |
| Quand ça ne tient pas | le rouge dans les résultats | le rouge aussi sur la rubrique à ouvrir, et la valeur qui tiendrait à côté du champ qu'elle changerait |

**Les charges, à trancher d'abord.** Le module applique les valeurs recommandées de l'Eurocode. D'après la fiche de
Buildwise sur l'annexe belge, la charge linéaire vaut 1,0 kN/m en bureaux (B) et en C1, où le module prend 0,5, et
5,0 kN/m en C5, où il prend 3,0 ; d'après ses articles, la NBN B 03-004 compte aussi une charge ponctuelle en tête,
que le module laisse en option à 0 kN. Sur le garde-corps par défaut, 1,0 kN/m porte le montant de 64 % à 127 %.
La norme elle-même n'a pas été lue : le détail et les six points à trancher sont plus bas, dans « Les charges ».

## Les planches

Les captures sont celles de la page du site ; les fragments proposés y sont posés. Dessins et chiffres : le moteur,
sur le garde-corps par défaut (barreaudage droit de 3,60 m, catégorie A). Comment les refaire :
`site/maquettes/garde_corps/README.md`.

1. **Aujourd'hui : ce qui gêne.** La page en ligne, sans retouche.
   ![L'écran actuel et sept constats](images/garde_corps_proposition_01_aujourdhui.png)
2. **On définit, on voit, on vérifie.** L'écran proposé, rubrique Montant ouverte.
   ![L'écran proposé](images/garde_corps_proposition_02_proposition_ecran.png)
3. **Choisir le garde-corps.** Le type et la forme en vignettes ; le dessin donne la coupe A-A.
   ![Rubrique Garde-corps](images/garde_corps_proposition_03_choisir_le_garde_corps.png)
4. **Les charges : la norme, ou la main.** Valeur de la norme, valeur saisie à la main, dessin des quatre cas.
   ![Rubrique Charges](images/garde_corps_proposition_04_charges.png)
5. **Pièce par pièce.** Montant, main courante, barreau, fixation : le schéma de calcul et les critères.
   ![Le détail et les critères de chaque pièce](images/garde_corps_proposition_05_piece_par_piece.png)
6. **Quand ça ne tient pas : ce qui tiendrait.** Exemple en catégorie D : 127 %, puis 105 %, puis 97 %.
   ![Trois étapes](images/garde_corps_proposition_06_ce_qui_tiendrait.png)
7. **Sur tablette.** Paysage et portrait, dans la disposition actuelle du site.
   ![Tablette](images/garde_corps_proposition_07_tablette.png)
8. **Le dessin : avant, après.** La même place dans la page, le même garde-corps.
   ![Avant, après](images/garde_corps_proposition_08_dessin_avant_apres.png)

## Ce qui existe déjà, ce qui serait à écrire

| Dans la proposition | Existe aujourd'hui | À écrire |
|---|---|---|
| Les critères d'une pièce (flexion, cisaillement, flèche, déversement, traction, interaction) | oui : ce sont les lignes de la fenêtre de calcul (`_lignes_calcul`) | les afficher dans la colonne des résultats pour la pièce choisie |
| La section la plus légère qui tient | oui : `_optimaux` (l'étoile) | la montrer dans la rubrique, avec « Appliquer » |
| Les schémas de calcul du montant, de la main courante, d'un barreau | non : seuls les efforts de la fixation sont dessinés (vue Fixation) | les dessins de `site/maquettes/garde_corps/dessins.py`, à porter dans les schémas du moteur |
| Le dessin des quatre cas de charge | non (les cas sont nommés dans les résultats) | idem |
| Le détail qui suit la rubrique ouverte | non pour ce module | une table rubrique → détail, et le lien dans la page |
| Les rubriques Montant et Main courante | non : leurs champs sont dans Tronçons et dans les résultats | réorganiser le formulaire (`api_web/garde_corps.py`) |
| La saisie à la main sur une catégorie, avec retour | en partie : il faut choisir « valeur libre » d'abord | garder la catégorie de départ dans l'état de la note |
| La valeur qui ferait tenir la fixation | non | une recherche dans le moteur, testée (la maquette essaie les entraxes de 10 en 10 mm, sous les règles de pince du moteur) |
| Les vignettes du type, de la forme, de la fixation | non | des pictogrammes et leur style |

Les cotes en bleu (H, L, entraxes) sont celles qu'on modifierait d'un clic sur le dessin : c'est le lot M3 de
`docs/site/REFONTE_ETABLI.md`, déjà prévu ; la proposition ne le remplace pas.

## Les charges : ce que le module applique, ce que disent les normes

**Ce que le moteur applique aujourd'hui** (`acier/garde_corps/charges.py`) :

| Charge | Par défaut | Origine écrite dans le moteur |
|---|---|---|
| q_h, linéaire horizontale sur la main courante | selon la catégorie : A 0,5 · B 0,5 · C1 0,5 · C2 à C4 1,0 · D 1,0 · C5 3,0 · E 2,0 kN/m ; plateforme industrielle 0,3 kN/m | EN 1991-1-1 §6.4, Tab. 6.12, valeur recommandée (« l'ANB belge peut en fixer une autre ») ; plateforme : EN ISO 14122-3, à confirmer |
| q_v, linéaire verticale sur la main courante | 0,5 kN/m | usage du bureau (NBN B 03-004 : Q_kv, à confirmer) |
| Q_r, ponctuelle horizontale sur le remplissage | 0,5 kN | NBN B 03-004 : Q_kh,2 |
| q_r, pression sur le remplissage | 0,5 kN/m² | usage du bureau |
| Q, ponctuelle horizontale sur la main courante | 0 kN (une option) ; ajoutée à q_h, ou prise seule (réglage « Q et q_h : Ensemble / Séparées ») | aucune origine écrite |

Chaque charge agit seule (quatre cas), sauf cumul demandé de q_h et q_v. q_h s'applique en tête, à la hauteur H. Le
moteur met hors périmètre les chocs, les exigences géométriques (hauteur, ouvertures) et le vent sur un remplissage
plein (`methode.py`).

**Ce qui a été lu** (le 23/12/2026, une fois les sites autorisés pour la session). Lus en entier : la fiche de
Buildwise sur la NBN EN 1991-1-1 et son annexe belge (décembre 2015, en néerlandais), et quatre articles de
Buildwise sur la NBN B 03-004 (2016, 2018, 2024, 2025). **Pas lus :** la NBN B 03-004 elle-même (payante ; chez
Buildwise, réservée aux comptes), le texte de l'annexe belge, la version longue de l'article de 2016 (compte requis),
la page du CCTB (connexion coupée par le site), la fiche de la norme au catalogue de NBN (page anti-robot). Ce qui
suit est donc ce que Buildwise écrit des normes, pas les normes.

**1. Les valeurs par catégorie.** La fiche de Buildwise donne, « suivant l'EN et l'ANB », deux charges horizontales
par catégorie d'usage : une charge linéaire à la hauteur de protection, et une charge ponctuelle (sur 100 × 100 mm)
à la hauteur de protection ; elle ajoute une charge ponctuelle de 0,5 kN sous la hauteur de protection.

| Catégorie | Module : q_h par défaut | Fiche : charge linéaire | Fiche : charge ponctuelle |
|---|---|---|---|
| A · logement | 0,5 kN/m | 0,5 kN/m | 1,0 kN |
| B · bureaux | 0,5 kN/m | **1,0 kN/m** | 1,0 kN |
| C1 · tables (écoles, cafés) | 0,5 kN/m | **1,0 kN/m** | 1,0 kN |
| C2 à C4 | 1,0 kN/m | 1,0 kN/m | 1,0 kN |
| C5 · foules | 3,0 kN/m | **5,0 kN/m** (3,0 si la distance horizontale entre garde-corps ou séparations ne dépasse pas 2 m) | 2,0 kN |
| D · commerces | 1,0 kN/m | 1,0 kN/m | 1,0 kN |
| E · stockage, industrie | 2,0 kN/m | 2,0 kN/m | 1,0 kN |

Le module et la fiche s'accordent en A, C2 à C4, D et E, et sur les 0,5 kN de la charge ponctuelle du remplissage
(Q_r). Ils diffèrent en **B, C1 et C5** : le module y prend la valeur recommandée de l'Eurocode, la fiche la valeur
haute de la plage.

**2. Les charges de la NBN B 03-004, d'après les articles.**

- En Belgique, un garde-corps de bâtiment se conçoit suivant la NBN B 03-004 : il n'existe pas de spécification
  européenne (article de 2024). La norme de 2010 a été révisée (parution annoncée pour le premier trimestre 2017
  par l'article de 2016) ; une nouvelle version est annoncée « prochainement » (article de 2025).
- Trois charges horizontales, fonction de la catégorie d'usage, **prises séparément** et appliquées dans le sens de
  la chute : une charge linéaire q_k,h ; une charge concentrée Q_k,h1 ; une charge concentrée Q_k,h2 à l'endroit le
  plus défavorable sous la hauteur de protection. S'y ajoute, pour toutes les catégories, 0,5 kN/m dans le sens
  inverse de la chute si c'est plus défavorable (article de 2018).
- Une charge verticale Q_k,v de 1 kN, pour toutes les catégories, sur la main courante ou à l'endroit le plus
  défavorable (article de 2018). La révision de 2017 a supprimé la charge verticale répartie sur la main courante :
  seule la charge verticale ponctuelle reste (article de 2016).
- Depuis la révision de 2017 : la charge concentrée horizontale, appliquée à 1 000 mm ou sur la main courante,
  passe de 1 kN à 0,5 kN pour les bâtiments résidentiels ; la charge linéaire ne s'applique plus sur la main
  courante mais à 1 000 mm (article de 2016).
- Le vent ne se combine qu'avec la charge linéaire horizontale ; la norme propose des classes d'exposition
  (articles de 2016 et 2018).
- Un dimensionnement par essais majore les charges de 10 % ; les deux états limites se vérifient ; les chocs (corps
  mou, corps dur) ne se vérifient que par essais (article de 2018).
- La norme fixe aussi les combinaisons de charges et les coefficients partiels de sécurité, qui dépendent de
  l'élément vérifié : ancrages, montants, vitrages porteurs, éléments de remplissage (article de 2018). Leurs
  valeurs ne sont pas dans les articles ; la méthode à l'ELS du module n'est pas remise en cause ici.
- Domaine : tout ouvrage définitif, parkings et toitures accessibles au public compris ; ni les escaliers de
  secours, ni les ouvrages d'art, ni les installations industrielles (article de 2025).

Les valeurs de q_k,h et de Q_k,h1 par catégorie dans la NBN B 03-004 ne sont dans aucun des articles lus.

**3. Ce que cela change pour le module : six points à trancher sur le texte de la norme.** Les taux sont ceux du
moteur, sur le garde-corps par défaut (barreaudage droit, H = 1,10 m, un montant tous les 0,90 m, catégorie A :
montant à 64 %).

| | Le module | Les sources lues | Effet calculé par le moteur |
|---|---|---|---|
| 1 | q_h = 0,5 kN/m en B et en C1 | 1,0 kN/m (fiche) | montant de 64 % à 127 % : ne tient plus (la contrainte seule : de 58 % à 117 %) |
| 2 | q_h = 3,0 kN/m en C5 | 5,0 kN/m, ou 3,0 si les garde-corps sont à 2 m au plus l'un de l'autre (fiche) | montant de 382 % à 637 % (ce garde-corps n'est pas fait pour une foule : seul le rapport compte) |
| 3 | la charge ponctuelle en tête : une option, à 0 kN | une des trois charges horizontales, prise seule : 0,5 kN en logement depuis 2017 (article de 2016) ; 1,0 kN, 2,0 kN en C5 (fiche de 2015) | avec 0,5 kN prise seule : montant à 71 % ; avec 1,0 kN : 142 % |
| 4 | q_v = 0,5 kN/m, verticale et répartie | la répartie est supprimée ; une ponctuelle de 1 kN (articles) | non calculé |
| 5 | aucune charge dans le sens inverse | 0,5 kN/m dans le sens inverse de la chute, si c'est plus défavorable (article de 2018) | non calculé ; ne peut gouverner que si la fixation résiste moins dans ce sens |
| 6 | l'étiquette « NBN B 03-004 : Q_kh,1 » sur la charge linéaire | la charge linéaire s'appelle q_k,h ; Q_k,h1 est la charge concentrée (article de 2018) | une étiquette à corriger |

La charge ponctuelle en tête gouverne le montant dès que l'entraxe des montants passe sous Q / q_h : 1,0 m pour
0,5 kN et 0,5 kN/m. Sur un garde-corps à montants serrés, c'est elle qui dimensionne.

Deux écarts sont du côté sûr et ne demandent rien : le module applique q_h en tête (1,10 m ici) quand la norme,
d'après l'article de 2016, l'applique à 1,00 m ; et sa flèche limite par défaut (L/100, soit 11 mm ici) est plus
sévère que les 25 mm, mesurés à 1 000 mm lors d'un essai, que le même article donne pour un garde-corps à potelets.

**En attendant la décision, tout se saisit déjà à la main** dans le module : « valeur libre » pour q_h, la charge Q
sur la main courante, et le réglage « Séparées » pour la prendre seule.

**Une piste pour plus tard, hors de cette proposition.** L'article de 2025 donne les règles de géométrie de la
future version : hauteur de protection de 1,10 m pour un garde-corps mince (1,20 m si la hauteur de chute atteint
12 m), 0,90 m au nez de marche d'une rampe d'escalier ; ouvertures de 110 mm au plus jusqu'à 450 mm de hauteur, de
180 mm au-delà ; barreaux horizontaux ou croisés interdits jusqu'à 450 mm, sauf si un cube de 20 mm ne passe pas.
L'écran pourrait les dire à côté de H et de l'entraxe des barreaux, comme un conseil. Le moteur les met aujourd'hui
hors périmètre.

## Prochaines étapes

1. Le retour du bureau sur les planches : ce qui est retenu, ce qui est à revoir.
2. Trancher les six points des charges sur le texte de la NBN B 03-004 (édition en vigueur) : les valeurs de q_h en
   B, C1 et C5 ; la charge ponctuelle en tête (sa valeur par catégorie, prise seule) ; la charge verticale ; le sens
   inverse ; les étiquettes.
3. Corriger alors les valeurs par défaut et les étiquettes dans le moteur : un changement court, testé, qui peut
   passer avant le reste parce qu'il pèse sur les résultats.
4. Réaliser l'écran par lots, chacun utilisable seul et testé :
   1. les rubriques par pièce et la pièce dépliée critère par critère (formulaire et résultats, sans toucher au
      moteur) ;
   2. le dessin : l'élévation et son détail, les schémas de calcul portés dans les schémas du moteur ;
   3. les charges : pastilles, origine des valeurs, saisie à la main avec retour, la charge ponctuelle en tête
      parmi les charges de la norme ;
   4. « ce qui tiendrait » : la proposition sous le champ, avec la recherche de l'entraxe dans le moteur.
5. Vérifier chaque lot aux trois formats, avec ses images.

## Sources

Lues :

- Buildwise (WTCB) et NBN, fiche « Eurocode — EN 1991-1-1 », décembre 2015, page 2 « NBN EN 1991-1-1 ANB » :
  <https://www.buildwise.be/media/td4ltgij/nbn-en-1991-1-1.pdf>
- CSTC-Contact 2016/4, « Révision de la norme dédiée aux garde-corps » :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2016-04.08/> (le numéro en néerlandais :
  <https://www.buildwise.be/media/3hxnsgd0/contact_nl_04_2016.pdf>, pages 16 et 17)
- WTCB-Contact 2018/4, « Dimensionering van borstweringen: meer dan alleen maar schokproeven! », pages 10 et 11 :
  <https://www.buildwise.be/media/scpfhygo/contact_nl_04_2018.pdf>
- Buildwise Magazine, mars-avril 2024, « Révision des spécifications relatives aux garde-corps » :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2024-02.09/>
- Buildwise Magazine, septembre-octobre 2025, « Garde-corps : les nouvelles règles de géométrie » :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2025-05.07/>

Pas lues :

- La norme NBN B 03-004 chez Buildwise (compte requis) :
  <https://www.buildwise.be/fr/normes-et-reglementations/chercher/nbn-b-03-004-fr/>
- CCTB, art. 23.32.1a « Garde-corps et rampes en acier » (connexion coupée par le site) :
  <https://batiments.wallonie.be/files/unzip/html_CCTB_01.10/Content/23-32-1a-Garde-corps-et-rampes-en-acier.html>
