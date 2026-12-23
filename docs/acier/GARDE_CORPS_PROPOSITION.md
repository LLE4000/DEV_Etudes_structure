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
| Q, ponctuelle horizontale sur la main courante | 0 kN (une option) | aucune origine écrite |

Chaque charge agit seule (quatre cas), sauf cumul demandé de q_h et q_v.

**Ce que la recherche a donné.** Les textes des normes sont payants et n'ont pas été lus ; les articles de Buildwise
n'ont pas pu être ouverts depuis la session (adresses refusées par le réseau). Ce qui suit vient d'extraits rendus
par le moteur de recherche : **tout est à confirmer sur les textes.**

- En Belgique, un garde-corps de bâtiment se dimensionne suivant la **NBN B 03-004** (édition 2017, qui remplace
  celle de 2010) : il n'existe pas de spécification européenne. Un projet de révision est annoncé
  (prNBN B 03-004:2025).
- Selon un article WTCB-Contact (2018/4), la norme demande une charge linéaire horizontale q_k,h, une charge
  concentrée Q_k,h1, une charge concentrée Q_k,h2 à l'endroit le plus défavorable sous la hauteur de protection, et
  0,5 kN/m dans le sens inverse de la chute, pour toutes les catégories, si c'est plus défavorable.
- Selon un article de 2016 sur la révision, la charge concentrée horizontale est passée de 1 kN à 0,5 kN pour les
  bâtiments résidentiels, et la charge linéaire s'applique à 1 000 mm de hauteur et non plus sur la main courante.
- Selon le même article de 2018, un dimensionnement par essais majore les charges de 10 %, et les deux états
  limites sont à vérifier : pas de déformation excessive en service, et la protection contre la chute conservée à
  l'état limite ultime.
- Les valeurs par catégorie de l'annexe belge de la NBN EN 1991-1-1 (tableau 6.12) n'ont pas été trouvées.
- Le CCTB wallon (art. 23.32) renvoie à la section 6 de la NBN B 03-004 pour la résistance, et donne par défaut
  90 cm pour une rampe, 100 cm pour un palier, 110 cm pour un garde-corps.
- Les valeurs françaises (NF P06-111-2 : 0,6 kN/m en A et B, 1,0 kN/m en C1 à C4) ne sont pas belges.

**Trois points à vérifier sur le texte de la NBN B 03-004**, parce qu'ils touchent ce que le module applique :

1. Les valeurs de q_h par catégorie : le moteur prend les valeurs recommandées de l'Eurocode, pas celles de la norme
   belge ni de l'annexe nationale.
2. Le nom des charges : le moteur écrit « NBN B 03-004 : Q_kh,1 » à côté de la charge linéaire q_h ; d'après
   l'article de 2018, Q_k,h1 serait la charge concentrée en tête, et q_k,h la charge linéaire.
3. La charge concentrée en tête : c'est une option à 0 kN dans le module ; d'après les mêmes articles, elle ferait
   partie des charges de la norme (0,5 kN en résidentiel).

La proposition ne dépend pas de ces réponses : la rubrique Charges montre d'où vient chaque valeur et laisse la
saisir à la main. Elles décideront seulement des valeurs par défaut et de leurs étiquettes.

## Prochaines étapes

1. Le retour du bureau sur les planches : ce qui est retenu, ce qui est à revoir.
2. Confirmer les trois points ci-dessus sur le texte de la NBN B 03-004 (et lire les articles de Buildwise si
   leurs adresses sont autorisées pour la session).
3. Réaliser par lots, chacun utilisable seul et testé :
   1. les rubriques par pièce et la pièce dépliée critère par critère (formulaire et résultats, sans toucher au
      moteur) ;
   2. le dessin : l'élévation et son détail, les schémas de calcul portés dans les schémas du moteur ;
   3. les charges : pastilles, origine des valeurs, saisie à la main avec retour ;
   4. « ce qui tiendrait » : la proposition sous le champ, avec la recherche de l'entraxe dans le moteur.
4. Vérifier chaque lot aux trois formats, avec ses images.

## Sources

- Buildwise, fiche « NBN EN 1991-1-1 » : <https://www.buildwise.be/media/td4ltgij/nbn-en-1991-1-1.pdf> (même fiche :
  <https://www.cstc.be/media/y0alfw53/nbn-en-1991-1-1.pdf>)
- Buildwise, « Révision de la norme dédiée aux garde-corps » (2016) :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2016-04.08/>
- Buildwise, « Révision des spécifications relatives aux garde-corps » (2024) :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2024-02.09/>
- Buildwise, article de 2025 sur la nouvelle version de la norme :
  <https://www.buildwise.be/fr/publications/articles-buildwise/2025-05.07/>
- WTCB-Contact 2018/4, « Dimensionering van borstweringen: meer dan alleen maar schokproeven » :
  <https://www.buildwise.be/media/scpfhygo/contact_nl_04_2018.pdf> (repris sur
  <https://www.architectura.be/nl/nieuws/dimensionering-van-borstweringen-meer-dan-alleen-maar-schokproeven/>)
- WTCB-Contact 2016/4 : <https://www.buildwise.be/media/3hxnsgd0/contact_nl_04_2016.pdf>
- Buildwise, la norme NBN B 03-004 : <https://www.buildwise.be/fr/normes-et-reglementations/chercher/nbn-b-03-004-fr/>
- CCTB, art. 23.32.1a « Garde-corps et rampes en acier » :
  <https://batiments.wallonie.be/files/unzip/html_CCTB_01.10/Content/23-32-1a-Garde-corps-et-rampes-en-acier.html>
