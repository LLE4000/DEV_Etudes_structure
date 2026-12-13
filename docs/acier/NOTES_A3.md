# Notes de calcul A3 du module acier — le gabarit partagé et son mode d'emploi

Le gabarit des notes acier vit dans `acier/note_a3/` (un kit, une source ; il n'importe aucun module client,
`tests/test_note_a3.py` § 7 le vérifie). Les assemblages en sont le premier client, les huit types
(`acier/assemblages/note_a3*.py`). Le lot NA4 y a converti les **cornières**, le **choix de profilé** et les
**soudures** (le flambement n'a pas encore de note). Les décisions sont celles du 10/12/2026 et du 12/12/2026
(`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, « Lot du 12/12/2026 ») ; ce document dit comment s'en servir.

## Ce que la note est (et ne négocie pas)

- A3 paysage pour tout le document. **Page 1** : à gauche la colonne grise du DESSIN — les vues du type, cotées, aussi
  grandes que la colonne le permet (texte imprimé à 7 pt, jamais sous 6), puis les hypothèses courtes ; deux colonnes
  de calcul : « 1 Limites », les tableaux qui vérifient (les pinces), puis les vérifications numérotées. **Pages de
  suite** : trois colonnes de calcul, sans colonne grise. **Le plan** (« PLAN DE PRINCIPE », titre gardé) a sa propre
  page, après le calcul.
- Chaque vérification : titre numéroté, référence, taux à une décimale (la règle de l'écran du site) et OK / NON OK ;
  ligne « où / quoi » ; lignes formule | valeurs remplacées | résultat et unité ; dernière ligne η = Ed/Rd. Aucune
  formule retirée faute de place : la note prend une page de plus (deux au plus quand c'est possible) ; le texte garde
  sa taille ; seuls les espaces se resserrent pour ne pas laisser une page de quelques lignes.
- Le récapitulatif finit par « Taux maximal … — dimensionnant : … » ; la conclusion est le verdict et TOUTES les
  réserves ouvertes, nommées. Sans les taux : aucun pourcentage.
- Pas de blabla : aucune phrase qui ne dit rien, aucune information écrite deux fois (une hypothèse ne répète pas un
  coefficient des limites ni une valeur du calcul), contraintes en N/mm², signe moins « − », un renvoi par numéro.
- Aucune valeur nue (NA4, 13/12/2026) : une ligne qui imprime une valeur a sa formule et ses valeurs remplacées, sa
  source (« h/tw,lim (P358, S355) = 48 »), la condition qui la donne (« VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1 ») ou le
  renvoi au chapitre qui la calcule (« Vpl,N,Rd = VRd,g (§ 9) » : ``developpement.renvoi`` vaut aussi dans la formule
  d'une substitution) ; une ligne qui ne dit rien que le verdict ne dise disparaît (« Domaine : Valide »). Seules les
  grandeurs d'un ALGORITHME s'écrivent par leur valeur, avec leur phrase dans le même chapitre. Une somme terme à terme
  ne nomme pas deux nombres du même symbole : le moteur écrit sa forme littérale (« J = Σx² + Σy² », « d0·Σy² »), que
  l'écran et la note impriment. Preuve : `tests/test_note_a3_relecture.py` § 13 (les exceptions y sont nommées).

## Le kit (`acier/note_a3/`), une responsabilité par fichier

| Fichier | Responsabilité |
|---|---|
| `feuille.py` | le papier, les marges, les colonnes |
| `page.py` | la description d'une page : `Page`, `Bloc` (un chapitre ; `verdict` faux : une vérification que le moteur donne en information, son taux en gris et « hors verdict » à la place de OK / NON OK — ou `mot`, le mot de l'écran : « bloqué », « non couvert », « hors domaine »), `Ligne`, `Sens`, `Tableau`, `Limites`, `Groupe`, `Vue` |
| `mise_en_page.py` | `ranger` / `NoteA3` : range et dessine une `Page` (pages de suite, resserrement, relevés pour les tests) ; une unité plus large que sa colonne (« kg/(mm·cm) », « N·mm/mm ») pousse le résultat à gauche, rien ne sort de la colonne (`_x_resultats`, NA4 4/7) |
| `dessins.py` | la colonne du dessin (taille des vues, texte à 7 pt ; une vue qui n'atteint pas 7 pt garde son plus grand dessin lisible à `T_LISIBLE` = 6,2 pt) et le contrat `Dessinateur` |
| `composer.py` | lignes, limites, tableaux, numérotation, renvois, récapitulatif, casse d'un symbole, signe moins |
| `developpement.py` | le CONTRAT que remplit le moteur du client : `Developpement`, `Fin`, `Limite`, `SubFixe`, `SubLit`, `Taux`, `Texte`, `Directions`, `renvoi`, `colonnes` (un facteur d'unités « /1e5 », « *1e3 » d'un gabarit quitte la forme littérale et s'écrit « 10⁵ », « 10³ » dans les valeurs ; « pi**2 » s'écrit « π² »), `unite` ; un `Taux` qui porte `ecrire()` s'écrit par la règle de SON écran (les soudures : `affichage.taux_texte`, deux décimales près de 100 %) |
| `conclusion.py` | la conclusion : `Conclusion(verdict, etat, reserves)` et son dessin |
| `taux.py`, `sans_taux.py` | le taux écrit (une décimale, règle de l'écran ; seuils : copie nommée liée par test) ; la note sans les taux |
| `cartouche.py`, `document.py` | le cartouche des planches et l'en-tête des pages de suite ; le papier, `doc_meta`, `ecrire`, la garde d'un document A3 (`garde`, sans légende) |

Le moteur des substitutions est `acier/substitution.py` (`Sub` : grandeur = formule = valeurs = résultat). La règle
« un terme négatif élevé à une puissance s'écrit entre parenthèses » y a UNE écriture, `substitution.parentheses` : la
forme numérique de chaque substitution et les chaînes écrites à la main (l'écran des soudures) la suivent
(`tests/test_note_a3_relecture.py` § 12 ; NA4 4/7 : la copie des soudures, `formules.parentheses`, y est fondue).

## Convertir un module : les étapes

1. **Le moteur écrit son développement** — un `developpement.py` à côté du moteur, que seule la note lit : pour
   chaque vérification active, un `Developpement(cle, ou, lignes, fin)` ; ses `Limite` (« fy/γM0 = 355/1,00 |
   355,0 »). Chaque résultat imprimé est une grandeur du moteur ; un intermédiaire que le moteur ne garde pas est une
   **copie NOMMÉE**, listée en tête du fichier et prouvée par la ligne qui l'emploie. Une somme terme à terme écrit sa
   forme littérale (`SubLit`, « J = Σx² + Σy² ») ; un renvoi à un autre chapitre s'écrit `renvoi(clé)`.
2. **Ses cas passent l'évaluateur indépendant** (`tests/note_a3_evaluateur.py` : `verifier_developpements`,
   `verifier_limites`, `mutations`) : chaque « valeurs remplacées », évaluée telle qu'imprimée, redonne le résultat
   imprimé et celui du moteur. Ajouter le module à `tests/test_note_a3_substitutions.py`.
3. **La note compose une `Page`** (le modèle : `acier/assemblages/note_a3_textes.page`) : `bandeau`, `vues` et
   `dessinateur`, `hypotheses`, `chapitres` (`composer.chapitre_limites`, `composer.chapitre_tableau`), `groupes`
   (`composer.bloc`), puis `composer.numeroter` et `composer.renvoyer` ; `recap` (`composer.recap`) et `recap_fin`
   (la ligne « Taux maximal … — dimensionnant : … ») ; `conclusion` (`conclusion.dessin(Conclusion(...))` : le
   verdict, puis chaque alerte du moteur que la note ne lève pas). `document.ecrire(page, apres)` rend les octets ;
   `apres` dessine la planche (le plan), que le kit pose sur sa page.
4. **Un seul générateur** : il garde la signature de la note existante (`generer_note(R, infos, chemin)`) ; le site,
   le rapport de projet et le bouton « Note PDF » de l'écran l'appellent tous. Rien dans `modules/`.
5. **Les preuves** : étendre `tests/test_note_a3.py` (chaque ligne imprimée telle quelle, colonne grise, pages, taille
   du texte, plan seul sur sa page, aucun chevauchement au caractère, ≥ 6 pt dans les dessins) et les contrôles de la
   relecture (`tests/test_note_a3_relecture.py` : un taux partout, aucune formule à opérateur sans valeurs, chaque
   alerte nommée, N/mm², vocabulaire). Aucun taux ne change : rejouer les suites du module et sa référence gelée.

## Le branchement (NA4 5/7)

- **Un générateur par module, appelé partout** : le bouton « Note PDF » du site (le routeur : `api_web/note_corniere.pdf`,
  `api_web/note_profil.pdf`, `api_web/note_cas.pdf` → `generer_document` des soudures), le rapport de projet de
  Streamlit (les assemblages) et le bouton « 📄 Note » de l'écran Streamlit des soudures (`generer_note`, le cas actif).
  Les écrans Streamlit des cornières et du choix de profilé n'ont pas de bouton PDF. Preuve : `tests/test_note_a3.py`
  § 4 (les huit types) et § 13 (les trois modules : tout en A3, page à page le générateur A3 seul, la note Streamlit des
  soudures identique à celle du site).
- **L'aide du bouton** : une phrase, `document.aide_pdf(plan)` (`document.AIDE`), que lisent
  `acier/assemblages/note_a3.AIDE_PDF` (avec le plan de principe) et `acier/soudures/note.AIDE_PDF` (sans plan).
- **Le paquet de la note du site** (`site/web/construire.paquet_note`, `moteur/note.zip`) relève ce que chaque note
  charge en la faisant, sur la note riche de chaque module (`site/web/constantes_site.NOTES_RELEVE`) : rien à déclarer
  pour une note A3 nouvelle. Les cornières et les soudures déclarent en plus leur liste (`note_corniere.FICHIERS`,
  `soudures.NOTE.fichiers`), prouvée par leur sonde « comme dans le navigateur ».
- **Code mort, laissé en place jusqu'à la validation en ligne** : `acier/corniere/note.py` (l'ancienne note A4) et
  `acier/corniere/methode.py` (hors des tests, elle seule l'importe ; `tests/test_audit_corniere.py` l'importe encore) ; `api_web/dessin_profil.
  volets_du_bloc` et `api_web/profil_mots.resume_ame` (que seule l'ancienne planche A4 des barres appelait). Depuis
  NA3 : la note A4 des huit types d'assemblages (`<type>/note.py`) et la branche A4 du rapport de projet.

## Points propres au lot suivant

Toutes les notes acier sont au gabarit (le flambement n'a pas de note).

- **Cornières** (convertie, NA4 2/7 : `docs/acier/CORNIERE_MOTEUR.md` § 16) : sa garde A3 est celle du kit,
  `document.garde(S, d, meta, lignes, avant)` — la garde des notes (`ndc_pdf.styles.Style.garde_lignes`) sans la
  légende des couleurs, le sommaire A3 n'ayant pas de pastille (les assemblages la prennent par
  `rapport_projet.garde`). Le fichier commun `ndc_pdf/styles.py` ne change pas : le rendu et l'empreinte des notes
  béton et bois non plus. Plusieurs cornières dans un seul PDF : la disposition de chaque note est choisie sur un
  brouillon (`ranger`), puis rejouée par `NoteA3(page, air=…, recap_entier=…)` sur le document commun. Un dessin
  dont les cotes sont rangées en files à la taille du texte (la coupe) ne grandit pas avec son texte : le repli
  `T_LISIBLE` du kit, et le client plafonne la taille de ses vues (`FS_MAX`) là où ses étiquettes se chevauchent.
- **Choix de profilé** (converti, NA4 3/7 : `docs/acier/BARRES_ACIER.md` § 9.5) : `acier/barre/developpement.py` porte
  au contrat du kit les blocs que l'écran choisit (`profil_resultat.formules_de`), sans réécrire une ligne ; un
  chapitre de données par barre (« 2 Charges » ou « 2 Efforts imposés ») ; la colonne grise : la barre chargée et la
  section cotée, dessinées par l'écran (SVG, `api_web/note_profil_vues.py`) ; pas de plan. Une interaction à limite 1
  finit par « η = Σ » (la somme est le taux) ; une ligne identique déjà développée plus haut est reprise par son
  résultat et son renvoi. L'évaluateur indépendant lit 10⁵, 10⁷, 10⁸ et 10⁹ comme des constantes, comme 10³ et
  10⁶ (10² et 10⁴ restent le nombre 10 élevé à une puissance, comme avant).
- **Soudures** (converties, NA4 4/7 : `docs/acier/SOUDURES.md` § 7) : `acier/soudures/developpement.py` écrit le
  développement (le groupe, le transport en G, la force par mm, les contraintes dans le plan de gorge, chaque
  vérification) ; la colonne grise est le croquis de l'écran (la scène commune, `croquis.peindre` à l'échelle libre),
  puis l'élévation d'une pièce posée ou la coupe de deux plats ; pas de plan. Un document : la garde, puis une note par
  cas (`note.generer_document`, que `api_web/note_cas.pdf` demande tel quel). Les taux par la règle de l'écran des
  soudures (le crochet `ecrire()` du kit). Grandeurs d'algorithme nommées : les inerties d'un groupe à arcs, un groupe
  en ligne (`groupe.flexion`), le torseur saisi en G. Une disposition vérifiée va au récapitulatif avec son verdict ; une
  réserve ouverte à la conclusion seule ; « Taux maximal » ne dit pas « NON OK » pour des cordons « à vérifier ».
