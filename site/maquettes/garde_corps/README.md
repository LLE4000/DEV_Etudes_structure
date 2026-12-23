# Maquette « garde-corps » : la proposition d'écran

Ce dossier produit les huit planches de `docs/acier/GARDE_CORPS_PROPOSITION.md`. Rien n'y est dessiné à la main : une
planche est faite de captures de la page du site (`site/web`, servie en local), dans laquelle les fragments proposés
sont posés à la place de ceux qui sont en ligne. Les dessins et les chiffres viennent du moteur
(`acier/garde_corps`, `ET.verifier`) ; aucune formule n'est touchée, et rien de ce dossier n'est servi par le site.

## Refaire les planches

```
python3 site/web/outils/serveur_local.py 8770 &                  # la page du site, en local
python3 site/maquettes/garde_corps/maquette.py <scènes>          # les scènes : fragments et dessins, calculés
node site/maquettes/garde_corps/captures.js <scènes> <captures>  # la page du site, scène par scène
node site/maquettes/garde_corps/planches.js <captures> <planches>
python3 site/maquettes/garde_corps/ranger.py <planches>          # → docs/acier/images/garde_corps_proposition_*.png
```

`<scènes>`, `<captures>` et `<planches>` sont trois dossiers de travail, hors du dépôt. `captures.js` et
`planches.js` prennent en plus les noms des scènes ou les numéros des planches à refaire. Il faut Node avec
Playwright et son Chromium, la police Inter, et Pillow pour `ranger.py`.

## Les fichiers

- `dessins.py` : les dessins proposés, calculés depuis le résultat du moteur. `feuille()` compose l'élévation
  (la géométrie seule, la pièce de la rubrique ouverte en couleur) et UN détail : coupe A-A, les quatre cas de
  charge, le schéma de calcul du montant, de la main courante ou d'un barreau, la fixation.
- `maquette.py` : les scènes. Chacune part de l'état par défaut du site (`api_web.garde_corps.nouvel_etat`), le
  modifie par les fonctions du site (`modifier`, `choisir_section`), le fait vérifier par le moteur, puis écrit les
  fragments de la colonne des données, du dessin et des résultats. Les lignes de saisie reprises telles quelles
  sont découpées dans le formulaire en ligne ; les critères d'une pièce viennent du tableau de la fenêtre de
  calcul (`_lignes_calcul`), la section la plus légère qui tient de `_optimaux`.
- `maquette.css` : les seuls composants que la proposition ajoute à la charte (vignettes, pastilles d'usage,
  étiquettes d'origine d'une charge, proposition sous un champ, critères d'une pièce).
- `captures.js` : ouvre la page du site, y pose une scène et la photographie aux trois formats (PC 1440 × 900,
  tablette 1180 × 820 et 820 × 1180). Les scènes `actuel` et `actuel_charges` sont la page en ligne, sans retouche.
  Il écrit aussi la place de chaque zone repérée (`data-pin`), et signale une erreur de page ou un défilement.
- `planches.js` : compose les planches (titre, captures recadrées, repères numérotés, légendes) et signale un
  débordement. Les chiffres cités dans les légendes sont ceux des captures.
- `ranger.py` : allège les planches (palette de 256 couleurs, écart contrôlé point par point) et les range dans
  `docs/acier/images`.

## Ce que la maquette calcule et que le site n'a pas

- La proposition sous le champ de l'entraxe des ancrages (`Scene.essai_ancrages`) : le moteur est rappelé avec
  e_x augmenté de 10 en 10 mm, jusqu'à ce que les ancrages, la platine et la soudure tiennent. Le site n'a pas
  cette recherche.
- La charge saisie à la main sur une catégorie : la scène passe la catégorie du moteur à « valeur libre » et garde
  la catégorie de départ pour la phrase et la flèche de retour. Le site n'a pas ce second champ.
