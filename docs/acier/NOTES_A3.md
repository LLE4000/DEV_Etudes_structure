# Notes de calcul A3 du module acier — le gabarit partagé et son mode d'emploi

Le gabarit des notes acier vit dans `acier/note_a3/` (un kit, une source ; il n'importe aucun module client,
`tests/test_note_a3.py` § 7 le vérifie). Les assemblages en sont le premier client, les huit types
(`acier/assemblages/note_a3*.py`). Le lot NA4 y a converti les **cornières**, le **choix de profilé** et les
**soudures** (le flambement n'a pas encore de note). Les décisions sont celles du 10/12/2026 et du 12/12/2026
(`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, « Lot du 12/12/2026 ») ; ce document dit comment s'en servir.

**En ligne** : 14/12/2026 : NA3, NA4 et NA5 en ligne (adf7d2e) ; NA6 en ligne le 14/12/2026 à 19:22 (01d0cac) ; NA7 en
ligne le 15/12/2026 à 11:54 (2c45099) ; NA8 en ligne le 15/12/2026 à 19:53 (a35bd02).

## Ce que la note est (et ne négocie pas)

- A3 paysage pour tout le document. **Page 1** : à gauche la colonne grise du DESSIN — les vues du type, cotées, aussi
  grandes que la colonne le permet (texte imprimé à 7 pt, jamais sous 6), puis les hypothèses courtes ; deux colonnes
  de calcul : « 1 Limites », les tableaux qui vérifient (les pinces), puis les vérifications numérotées. **Pages de
  suite** : trois colonnes de calcul, sans colonne grise. **Le plan** (« PLAN DE PRINCIPE », titre gardé) a sa propre
  page, après le calcul.
- Chaque vérification : titre numéroté, référence, taux à une décimale (la règle de l'écran du site) et OK / NON OK ;
  ligne « où / quoi » ; lignes formule | valeurs remplacées | résultat et unité ; dernière ligne η = Ed/Rd. Aucune
  formule retirée faute de place : la note prend une page de plus (deux au plus quand c'est possible) ; le texte garde
  sa taille ; seuls les espaces se resserrent, juste de ce qu'il faut (NA7), pour ne pas laisser une page de quelques
  lignes.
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
| `feuille.py` | le papier, les marges, les colonnes ; (NA5 2/4) `Ecriture` : la toile sur laquelle le kit écrit, chaque texte écrit, mesuré, replié ou raccourci avec les unités de l'A3 (`developpement.unites`) — la page de calcul, la garde, le récapitulatif |
| `page.py` | la description d'une page : `Page`, `Bloc` (un chapitre ; `verdict` faux : une vérification que le moteur donne en information, son taux en gris et « hors verdict » à la place de OK / NON OK — ou `mot`, le mot de l'écran : « bloqué », « non couvert », « hors domaine »), `Ligne`, `Sens`, `Tableau`, `Limites`, `Groupe`, `Vue` ; (NA5) `TableauCalcul` (`Colonne`, `Rangee`) et `Figure` (la carte des cornières, les contraintes dans la section du choix de profilé ; NA5 4/4 : `flottante`, un dessin qui peut suivre son chapitre) |
| `tableau_calcul.py` | (NA5) le TABLEAU DE CALCUL : une ligne par coupe, une colonne par grandeur, la FORMULE dans l'en-tête (trois bandes alignées : symbole, formule repliée aux seules espaces que LA règle des coupures permet si le tableau ne tiendrait pas, `ndc_pdf/coupures.py`, unité), les cases alignées à droite, le taux et le verdict de chaque ligne ; relevé `tableaux_imprimes` |
| `mise_en_page.py` | `ranger` / `NoteA3` : range et dessine une `Page` (pages de suite, resserrement, relevés pour les tests) ; une unité plus large que sa colonne (« kg/(mm·cm) », « N·mm/mm ») pousse le résultat à gauche, rien ne sort de la colonne (`_x_resultats`, NA4 4/7) ; (NA5) une `Figure` dans une colonne de calcul, à sa largeur, son texte à 7 pt (`dessins.tailler`), relevé `figures_posees` ; (NA5 4/4) un chapitre qui ne tient pas avec son dessin `flottante` mais tiendrait sans lui est posé entier sans le dessin, qui ouvre la colonne suivante sous sa légende « <titre> (§ n) » (`_sans_dessin`, `_figure_suite`) ; (NA7) le resserrement juste de ce qu'il faut : le plus grand air de `AIRS` (0,9 … 0,2, au dixième : `PAS_AIR`) qui retire la page légère, par dichotomie (`_resserrer`) ; une ligne de fin du récapitulatif ne coupe pas un groupe insécable (`INSECABLE`), sauf s'il est plus large qu'elle — depuis le lot DH (étape 3), par LA règle des coupures du kit (`ndc_pdf/coupures.py`, `Doc.wrap`), qui remplace `_replier_fin` |
| `dessins.py` | la colonne du dessin (taille des vues, texte à 7 pt ; une vue qui n'atteint pas 7 pt garde son plus grand dessin lisible à `T_LISIBLE` = 6,2 pt) et le contrat `Dessinateur` (`ranger` : les étiquettes rangées à l'échelle imprimée, `acier/etiquettes.py` ; étape 5) |
| `composer.py` | lignes, limites, tableaux, numérotation, renvois, récapitulatif, casse d'un symbole, signe moins |
| `developpement.py` | le CONTRAT que remplit le moteur du client : `Developpement`, `Fin`, `Limite`, `SubFixe`, `SubLit`, `Taux`, `Texte`, `Directions`, `renvoi`, `colonnes` (un facteur d'unités « /1e5 », « *1e3 » d'un gabarit quitte la forme littérale et s'écrit « 10⁵ », « 10³ » dans les valeurs ; « pi**2 » s'écrit « π² »), `unite` et `unites` (LA règle des unités de l'A3, `UNITES_A3` : N/mm², et depuis le 13/12/2026 les moments en « kNm ») ; un `Taux` qui porte `ecrire()` s'écrit par la règle de SON écran (les soudures : `affichage.taux_texte`, deux décimales près de 100 %) |
| `conclusion.py` | la conclusion : `Conclusion(verdict, etat, reserves)` et son dessin |
| `taux.py`, `sans_taux.py` | le taux écrit (une décimale, règle de l'écran ; seuils : copie nommée liée par test) ; la note sans les taux |
| `cartouche.py`, `document.py` | le cartouche des planches (chaque case déclarée au relevé des gardes, étape 5) et l'en-tête des pages de suite ; le papier, `doc_meta`, `ecrire`, la garde d'un document A3 (`garde`, sans légende) |
| `recapitulatif.py` | le récapitulatif d'un document (NA4 7/7) : une ligne par élément (ses colonnes, son taux, la pastille de son état), le détail et « dimensionnant : » dessous ; une source pour toutes les notes A3 ; (NA5 2/4) la règle `pages` : aucun récapitulatif sous `MIN_ELEMENTS` = 2 éléments ; (01/01/2027) un nom plus long que sa colonne pousse les suivantes, il n'est plus coupé |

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

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`) : ce que cette
section dit de leurs boutons décrit l'état d'avant. L'aide de leur bouton « PDF » (`document.aide_pdf`, `document.AIDE`,
les deux `AIDE_PDF`) et la note d'un assemblage seul (`note_a3.note_seule`) sont parties au second temps du retrait —
`docs/site/mesures/2026-12-28_code_mort_streamlit.md`.*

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
- **Code mort, laissé en place jusqu'à la validation en ligne** — *(retiré depuis : voir la fin de ce point)* :
  `acier/corniere/note.py` (l'ancienne note A4) et `acier/corniere/methode.py` (hors des tests, elle seule l'importe ;
  `tests/test_audit_corniere.py` l'importe encore) ; `api_web/profil_mots.resume_ame`
  (que seule l'ancienne planche A4 des barres appelait ; `dessin_profil.volets_du_bloc` revit au lot NA5 2/4) ;
  (NA5 2/4) `api_web/note_profil_page.propres_ec3` et `MOT_MCR_*` : la note n'imprime plus ces sources (les limites et le
  chapitre du déversement les disent), `tests/test_audit_barres.py` (BSF-02) les lit encore. Depuis
  NA3 : la note A4 des huit types d'assemblages (`<type>/note.py`) et la branche A4 du rapport de projet.
  **Ce qui en reste au 29/12/2026 (migration vers le seul site)** : `acier/corniere/note.py` et `methode.py` sont partis
  à l'étape 3 (27/12/2026) ; `resume_ame`, `propres_ec3` et `MOT_MCR_*` à l'étape 5 (29/12/2026 — le contrôle BSF-02 lit
  désormais ce que le moteur dit avoir retenu). La mise en page A4 des `<type>/note.py` des assemblages et la branche
  A4 du rapport de projet sont parties le même jour (étape 5) : chaque `note.py` ne garde que ce que la note A3 lit —
  le bandeau, ses alertes, les segments des hypothèses et le plan de principe (`note_a3.Type`). La mesure :
  `docs/site/mesures/2026-12-29_notes_retirees_et_copies.md`.

## Lot du 13/12/2026 (NA4) : trois modules convertis, les retouches de clarté, la relecture du lot

Les décisions du propriétaire du 12/12/2026 (`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, « Lot du 12/12/2026 ») valent
pour toutes les notes du module acier ; ce lot les porte sur trois modules de plus et corrige ce que sa relecture a
trouvé. Aucun résultat de calcul ne change : les taux sont identiques au bit près à ddb8d7a, donc à b58c506.

1. **Trois modules convertis** au gabarit : les cornières d'appui (NA4 2/7, `docs/acier/CORNIERE_MOTEUR.md` § 16), le
   choix de profilé (3/7, `docs/acier/BARRES_ACIER.md` § 9.5) et les soudures (4/7, `docs/acier/SOUDURES.md` § 7),
   branchés au site et à Streamlit (5/7, « Le branchement » ci-dessus). *Où* : `acier/corniere/developpement.py`,
   `note_a3*.py` ; `acier/barre/developpement.py`, `api_web/note_profil*.py` ; `acier/soudures/developpement.py`,
   `note_a3_*.py`, `note.py`. *Preuves* : `tests/test_note_a3.py` § 13, `tests/test_note_corniere.py`,
   `tests/test_note_profil.py`, `tests/test_note_soudures.py`, `tests/test_soudures_note.py`,
   `tests/test_note_a3_substitutions.py` (l'évaluateur indépendant sur les quatre modules).
2. **Les retouches de clarté des assemblages** (1/7) : `ASSEMBLAGES_MOTEUR.md` § 7 — la règle « aucune valeur nue »
   (ci-dessus, « Ce que la note est »), « un symbole, un nombre » (J = Σx² + Σy²), la garde d'un document A3 sans la
   légende des couleurs (`document.garde`). *Preuves* : `tests/test_note_a3_relecture.py` § 13,
   `tests/test_api_web_eclisses.py` § 4, `tests/test_note_a3.py` § 3.
3. **La relecture du lot (7/7)** : vingt constats, dix majeurs ; aucun n'est une erreur de calcul. Les règles qui en
   sortent valent pour toutes les notes acier :
   - **Une valeur remplacée ne porte jamais le résultat de sa ligne.** Les contraintes dans le plan de gorge des
     soudures s'écrivent depuis q (le chapitre de la force par mm) et le repère (n, t, e) du cordon que le moteur
     donne (`developpement.repere` : `cordon.Cordon.n_t`, `t_perp`, `e_a`, l'arc à l'angle du point), une ligne nomme
     ce repère : « σ⊥ = (qx·nx + qy·ny + qz·nz)/a = (−293,4 × 0 − 354,6 × (−0,7071) + 0 × 0,7071)/10 = 25,07 N/mm² ».
     Avant : « (q·n)/a = 250,7/10 », où 250,7 était σ⊥·a. La copie nommée « f·n, f·t, f·e » a disparu.
   - **Ce que le moteur dit de la construction est dit** : un bout à bout « partielle p 6 » vérifié en pleine
     pénétration porte, au chapitre des cordons, la phrase du moteur (« p1 + p2 = 12 ≥ t = 12 mm : la pénétration est
     complète → … (§4.7.1) ») ; des efforts saisis dans les axes d'un profilé ont, en tête du transport en G, leur
     correspondance avec le repère du joint (« Fx = Vy = 10 kN · … · Mz,R = T = 2 kN·m » ; copie nommée
     `EFFORTS_PROFIL`, liée au moteur).
   - **Une réserve ou une hypothèse, jamais entre les deux.** Un point « À VÉRIFIER » du CAS est une réserve : la
     conclusion le nomme, les hypothèses ne le portent pas (la borne d'un lieu bloqué : ses chapitres et la conclusion).
     Un point du MODULE (une lecture du texte, du côté sûr) est une hypothèse écrite comme telle (« γG,sup ou γG,inf par
     cas permanent, chacun une source (côté sûr) »), ou n'est pas répété quand un chapitre le dit (« σ⊥ ≤ 0,9·fu/γM2,
     la traction seule ») ; l'édition de la norme est au bandeau, et l'édition 2024 choisie ouvre la réserve du moteur.
   - **Les hypothèses ne disent que ce que la note ne dit pas ailleurs**, sans mot du code ni renvoi interne : ni
     « (lot 8) », ni « décision n° », ni « (auto) », ni « DEVERSEMENTCAD » (« le classeur du déversement »), ni « sans
     objet » (une condition satisfaite s'écrit sans ce mot) ; le signe moins « − » ; un article cité avec sa norme
     (« EN 1993-1-5 § 8 ») — « (§ n) » est réservé aux renvois de la note, et un titre ne redit pas l'article de sa
     référence (« critère élastique à la jonction », un numéro d'équation reste : « (6.61) », « (6.62) »). Les γ des
     combinaisons ne sont plus une hypothèse : chaque vérification nomme la sienne.
   - **Un chapitre bloqué dit ce qui manque** : chaque vérification de l'âme bloquée faute d'une donnée commence par
     la ligne du moteur (« Décision impossible : ss à saisir. Non saisis : ss = 0, c = 0 (borne prudente). »), et la
     conclusion le nomme dans les mêmes mots. Sous Mcr, la ligne qui dit d'où vient λcr (« solveur de déversement du
     module … ; formule (E.1) de l'annexe E ANB hors domaine ») remplace « Formule hors domaine : solveur. ».
   - **Une ligne du récapitulatif est développée dans la note** : le taux de l'AUTRE mode d'une cornière en
     configuration A n'y est plus (il n'était développé nulle part et portait un autre nom que les chapitres) ; la garde
     « équilibre P1 » dépassée reste une réserve rouge.
   - **Un symbole par grandeur** : le jeu d'une cornière s'écrit Δx, Δy dans toutes les formules (± dx, ± dy de la
     saisie) ; un moment qui n'entre que par sa valeur absolue s'écrit sans signe, comme la ligne qui le calcule.
   - **Mêmes mots, même allure** : « dimensionnant : » s'écrit avec la capitale, puis « · » devant le lieu, dans les
     quatre modules ; le récapitulatif d'un document a UN dessin (`acier/note_a3/recapitulatif.py`, les assemblages et
     les barres ; « TAUX », « dimensionnant : ») ; FEd du tableau des lieux de l'âme s'écrit comme les chapitres.
   - **La colonne grise remplie** : sous le croquis des soudures, le plan de gorge au point qui gouverne (la fig. 4.5,
     la gorge cotée, σ⊥, τ⊥ et τ∥ du chapitre des contraintes : `note_a3_vues.DessinGorge`) ; une barre en efforts
     imposés a la barre et ses efforts de calcul au-dessus de la section (`note_profil_vues.svg_efforts`).
   - **La note sans les taux des cornières** passe par le site comme les autres (`note_corniere.infos_doc`).

   *Où elles s'appliquent* : `acier/soudures/developpement.py`, `note_a3_textes.py`, `note_a3_vues.py` ;
   `acier/barre/developpement.py`, `api_web/note_profil_page.py`, `note_profil_vues.py`, `note_profil_a3.py` ;
   `acier/corniere/developpement.py`, `note_a3_textes.py`, `api_web/note_corniere.py` ; `acier/note_a3/recapitulatif.py`,
   `acier/rapport_projet.py` ; le harnais (`site/web/verifier_site.js` : la note des barres égale le taux de l'écran à
   ± 0,5 point, l'arrondi de l'écran, au lieu d'« à moins d'un point »).
   *Preuves* : `tests/test_note_a3_relecture.py` § 17 (chaque correction, chacune avec sa mutation qui rougit) ;
   `tests/test_note_a3_substitutions.py` (les nouvelles lignes évaluées) ; aucun taux ne change.
4. **À trancher par le propriétaire** (rien n'est changé ; trois points de cette liste — les contraintes dans la section,
   la page de récapitulatif, l'unité des moments — sont tranchés le 13/12/2026 et sont des DÉCISIONS : « Lot du 13/12/2026
   (NA5) » ci-dessous ; la flèche d'une barre est tranchée le 14/12/2026 : « Lot du 14/12/2026 (NA6) » ; la mise en page
   resserrée est exécutée au plus près le 14/12/2026 : « Lot du 14/12/2026 (NA7) » ; le L de la flèche d'une console ou
   d'un débord est tranché les 14/12 et 15/12/2026 : « Lot du 15/12/2026 (NA8) » ; le blanc qui grandit au milieu de
   7 notes et la page légère de NA8 sont tranchés le 15/12/2026 : « Garder ainsi ») :
   - le taux des soudures près de 100 % : deux décimales, la règle de leur écran (« 99,96 % »), quand les autres notes en
     écrivent une ;
   - les termes sous 0,1 écrits à trois chiffres significatifs (« 0,0761 ») : juste à l'arrondi d'affichage près (la
     règle), un écart de 0,03 à 0,15 % à la calculette — quatre chiffres changeraient toutes les notes acier, les huit
     types d'assemblages compris ;
   - les étiquettes des dessins de l'écran (le croquis des soudures, les diagrammes M et V des barres) gardent
     l'arrondi de l'écran, les chapitres quatre chiffres significatifs (les contraintes dans la section du choix de
     profilé, elles, sont écrites comme leurs chapitres depuis NA5 4/4) ;
   - (vu sur les pages, 7/7) le taux maximal d'une barre quand le contrôle hérité du classeur (la contrainte
     équivalente, méthode ELS) est le plus fort : il ne décide jamais seul (`profil_resultat.tete`), la note écrit
     donc, comme la carte de l'écran, « Taux maximal 83,7 % — dimensionnant : … flexion composée », la flexion
     composée étant à 83,1 % — nommer le contrôle hérité à côté du taux, ou garder ;
   - (NA6) le L de « (L/…) » dans la flèche d'une barre (à l'écran et au récapitulatif de la note) : le moteur rapportait
     la flèche à 2 × la longueur d'une console et, avec un débord, à la plus grande de la travée et de 2 × chaque débord,
     même quand la flèche était au bout du débord (6,00 m et un débord droit de 2,00 m : « 10,5 mm (L/574) … x = 8,00 m »,
     rapporté à la travée ; 2 × le débord donne L/383). **Tranché** les 14/12/2026 (« Corriger ») et 15/12/2026 (« Le plus
     petit L/… ») : chaque zone à sa longueur, la zone la plus proche de sa limite, « L/… » avec sa base que le moteur
     NOMME et que l'écran et la note écrivent ensemble — « Lot du 15/12/2026 (NA8) » ci-dessous ;
   - (NA6) le récapitulatif coupé pour trois lignes d'une note sans les taux (HEB 260 S235, 5,50 m, N = 120 kN, Eurocode
     3 seul : page 3, trois lignes en bas de la colonne 1, la fin et la conclusion en tête de la colonne 2 sous
     « Récapitulatif (suite) », la règle `RECAP_MIN` du kit ; NA7 ne la change pas) : garder, ou ne couper un
     récapitulatif que s'il en reste davantage de chaque côté (il passerait entier à la colonne suivante). La mise en page
     resserrée que la ligne de la flèche déclenchait sur trois barres « méthode ELS seule » n'est plus à trancher : le
     kit resserre juste de ce qu'il faut depuis le 14/12/2026 (NA7 : air 0,9, les titres respirent) ;
   - (NA7) le blanc qui grandit au milieu de quelques notes resserrées au plus près (« Lot du 14/12/2026 (NA7) », les
     effets). **Tranché** le 15/12/2026 par le propriétaire : « Garder ainsi ». Le blanc tombe juste avant un nouveau
     chapitre, comme dans beaucoup de notes ordinaires, et la page entière est mieux remplie qu'avant. Le kit garde
     donc le plus grand air qui retire la page. Deux pistes sont écartées : départager les airs qui donnent les mêmes
     pages par le blanc des colonnes du milieu, et chercher l'air au vingtième (0,05) ;
   - (NA8, relecture du 15/12/2026) la page légère que la base du L ajoute à une note aux noms de cas longs : la continue
     6 + 3 m aux quatre cas de 12 caractères, imprimée « Eurocode 3 » seul, sans les taux, passe de 2 à 3 pages — sa
     seconde page de calcul ne porte que le récapitulatif et la conclusion (0,34 colonne), et même l'air le plus serré ne
     la retire pas (« Lot du 15/12/2026 (NA8) », ce que la ligne déplace). La même barre avec les taux en avait déjà deux
     à 2c45099 (la dernière : 0,37 colonne). **Tranché** le 15/12/2026 par le propriétaire : « Garder ainsi ». Le cas
     est rare (2 notes sur 324 essayées) et la page reste lisible. La règle du kit ne change pas ;
   - (NA8, relecture) la grille de la flèche de service sous-estime |f| d'environ 0,2 % au plus : le dernier chiffre de
     L/… peut dépasser d'une ou deux unités (`docs/acier/BARRES_ACIER.md`, « La flèche de service, zone par zone ») ;
     garder, ou affiner le maximum entre les points de la grille (des octets publiés changent) ;
   - (NA8, relecture) l'extrême de la règle acceptée le 15/12/2026 : un débord de moins de 1 cm prend la ligne avec
     « 0,0 mm · L/374, L = 2 × 0,001 m » (1 mm), et son abscisse est le bout du débord (« x = 6,001 m » depuis le lot DH,
     K5.2 ; au centimètre avant, elle tombait sur l'appui, « x = 6,00 m »).
5. **Code mort** (gardé jusqu'à la validation en ligne) : celui listé au « Branchement » ; ce lot n'en ajoute pas et
   retire un import que plus rien n'utilisait (`Sub` dans `acier/soudures/developpement.py`).
6. **Décision du propriétaire (13/12/2026, « Non, pas pour le moment »)** : les notes béton et bois (la planche du kit
   `ndc_pdf` qui se poursuit sur une page de suite, `planche_suite` : poutre, dalle, poutre bois, sections, SAF) gardent
   leur panneau gris sur les pages de suite. La règle « colonne grise en page 1 seulement » ne vaut que pour les notes
   acier. *Où* : `ndc_pdf/styles.py`, inchangé. *Preuve* : `tests/test_note_a3.py` § 3 (le fichier commun ne change
   pas).

## Lot du 13/12/2026 (NA5) : la note des cornières refaite, et les quatre réponses du propriétaire

**La demande** (13/12/2026, dictée, transcription fidèle) : « Pour les cornières, tu vois, on fait l'aile horizontale,
l'aile verticale. Après, tu fais les sections. Ce serait peut-être bien d'essayer de regrouper ça, que ça ait un truc un
peu plus efficace dans un seul tableau ou dans deux tableaux, qu'on aurait aile verticale, horizontale, deux tableaux
distincts et on a section 1, 2, 3, 4 qui se mettent correctement et qu'on ait quelque chose de plus efficace. À la
limite, ça met les bras de levier, les moments, les W, tout ça, mais en un seul. Sois plus efficace là-dedans. Donc
refais uniquement celle-là. Et aussi intègre, quand on compare les contraintes de von Mises et tout ça, il y a des
contraintes qui sont calculées aux éléments finis. Il faut que ça paraisse de manière harmonieuse et que ce soit
vraiment une belle note. » Puis, le même jour, quatre questions du chef de lot et leurs quatre réponses. Aucun résultat ne
change : les taux sont identiques au bit près à a9c97b2 (donc à la production b58c506) pour les quatre modules.

**Les décisions** (chacune UNE règle, au kit quand elle est commune) :

1. **Les sections des cornières en DEUX TABLEAUX**, « Aile horizontale » (1, 2) et « Aile verticale » (3, 4) : une ligne
   par coupe, en colonnes le bras de levier, le moment, W, σ, τ, σéq, le taux et OK, chacune avec sa FORMULE dans
   l'en-tête ; ce qui varie d'une coupe à l'autre se lit dans la ligne ou dans la note courte sous le tableau ; le
   maximum du congé est une ligne de son aile (« hors verdict » en méthode historique). Un second tableau dans une aile
   seulement quand la formule d'une grandeur, la source de N ou V, ou la combinaison qu'une formule lit change (NA5 4/4).
   Chaque case se refait depuis la formule de son en-tête et les valeurs de sa ligne ou celles imprimées au-dessus du
   tableau. *Où* : `acier/corniere/developpement_sections.py`, `note_a3_sections.py`, le kit `page.TableauCalcul` et
   `tableau_calcul.py` (que les autres notes n'emploient pas). *Preuves* : `tests/test_note_a3_substitutions.py`
   (`verifier_tableaux`), `tests/test_note_corniere.py` § 5 bis ; `docs/acier/CORNIERE_MOTEUR.md` § 16.
2. **La carte de von Mises de l'écran dans la note**, en tête de la dernière colonne, en face des tableaux ; ses nombres
   sont ceux des tableaux (même source, même arrondi) ; dessous, une ligne sobre : des contraintes de poutre sur un
   maillage, « pas un calcul par éléments finis ». La vue est celle de l'écran, inchangée : la note n'en remplace que des
   textes (`acier/corniere/note_a3_carte.py`, NA5 4/4 : `schemas.py` identique à l'octet, l'empreinte de calcul du module
   aussi). *Preuves* : `tests/test_note_corniere.py` § 5 bis (mailles et couleurs de l'écran, nombres des tableaux,
   ligne de vérité, la vue de l'écran sans crochet).
3. **Les hypothèses : les indispensables seulement** (Q1 : « Il en reste 24 lignes, je les trouve encore trop longues. »
   — R : « Trop long, juste les hypothèses indispensables. »). Une hypothèse reste si, sans elle, un vérificateur pourrait
   se tromper sur le résultat ou sur ce que la note couvre : une prémisse du cas que ni le bandeau ni un chapitre ne
   disent, la source d'un coefficient qu'un chapitre imprime sans elle, ce que la note ne couvre pas ; le reste (ce que
   les limites, les chapitres, le bandeau ou les références disent, la mécanique du module) s'en va, l'écran le garde.
   Huit lignes imprimées au plus pour le choix de profilé ; (NA5 4/4) la classe de la section et la dispense du voilement
   par cisaillement (« hw/tw = 39,2 ≤ 72·ε/η = 72,0 ») y reviennent, chacune sur sa ligne courte, et les appuis en fourche
   ne redisent plus « charges sur la semelle haute » du bandeau. *Où* : `api_web/note_profil_page.py` (`GARDEES`,
   `indispensable`, `sans_bandeau`, `non_verifies`), `acier/corniere/note_a3_textes.hypotheses`,
   `acier/soudures/note_a3_textes.hypotheses`, `acier/assemblages/note_a3_mots._DITS_AUX_CHAPITRES`. *Preuves* :
   `tests/test_note_a3.py` § 14 (huit lignes au plus, lues sur le PDF), `tests/test_note_corniere.py` (le budget),
   `tests/test_soudures_note.py`.
4. **Les contraintes dans la section reviennent dans la note du choix de profilé** (Q2 : « l'ancienne note du choix de
   profilé le montrait, la nouvelle non. On le remet ? » — R : « oui ») : le dessin de l'écran (`dessin_profil.contraintes`,
   données du moteur) sous la dernière formule des chapitres qu'il illustre (la flexion sous le déversement des classeurs
   ou la contrainte normale, le cisaillement et l'équivalente sous la contrainte équivalente, la flexion élastique de
   l'Eurocode 3), sans page de calcul de plus. (NA5 4/4) Il est écrit comme la note (`note_profil_vues.harmoniser`) : son
   texte de 7 pt (l'indice) à 8 pt (la valeur) — avant, 7 à 12,6 pt, le titre du dessin plus gros que celui du chapitre —,
   ses nombres à quatre chiffres significatifs comme les lignes du chapitre (« 84,19 », « σadm,d = 95,26 »), la valeur de
   l'autre fibre (une valeur nue) retirée ; un chapitre qui ne tient pas avec son dessin part sans lui et le dessin le suit
   en tête de la colonne suivante (`page.Figure.flottante` : 197 à 240 pt de blanc en bas d'une colonne avant, 106 au
   plus après). *Où* : `api_web/note_profil_vues.figure_contraintes`, `harmoniser`, `note_profil_page.bloc`,
   `acier/note_a3/mise_en_page.py`. *Preuves* : `tests/test_note_profil.py` § 8 (sous la dernière formule, la géométrie de
   l'écran, le texte de 7 à 8 pt, les nombres du chapitre, le blanc en bas des colonnes ; trois mutations).
5. **Un récapitulatif seulement quand le document a plusieurs éléments** (Q3 : « pour un seul élément, elle répète
   l'en-tête. Je la garde seulement quand la note a plusieurs éléments ? » — R : « oui ») : un seul élément, son bandeau
   suffit ; les cornières et les soudures gagnent la leur à plusieurs éléments. *Où* : le kit (`recapitulatif.pages`,
   `MIN_ELEMENTS` = 2), `acier/rapport_projet.py`, `api_web/note_assemblages.py`, `api_web/note_profil_a3.py`,
   `acier/corniere/note_a3.py`, `acier/soudures/note.py`. *Preuves* : `tests/test_note_a3.py` § 14 (avec sa mutation),
   `tests/test_note_profil.py`, `tests/test_note_corniere.py`, `tests/test_note_soudures.py`, `tests/test_note_assemblages.py`,
   `tests/test_note_a3_relecture.py` § 17.
6. **Les moments en « kNm »** dans toutes les notes acier (Q4 : « « kNm » comme dans vos notes, partout ? » — R : « kNm ») :
   une règle, `developpement.UNITES_A3`, que le kit applique à tout ce qu'il écrit (`feuille.Ecriture`) et que la note
   des barres applique à ses dessins SVG ; les écrans gardent « kN·m ». *Preuves* : `tests/test_note_a3.py` § 14 (aucun
   « kN·m » dans 22 documents des quatre modules ; la règle retirée, il revient), `tests/test_note_a3_relecture.py` § 7.

*Où elles s'appliquent* : toutes les notes acier A3 (assemblages, cornières, choix de profilé, soudures) pour 3, 5 et 6 ;
les cornières pour 1 et 2 ; le choix de profilé pour 4.

**La relecture du lot (NA5 4/4, 14/12/2026)** : huit constats (trois majeurs, cinq mineurs), aucun n'est une erreur de
calcul, tous corrigés ou tranchés : (1) un tableau des cornières qui reprenait une chaîne redéfinie entre-temps (la
preuve ne faisait varier ni y_c, ni u_V, ni Y) ; (2) trois tableaux sur une aile ; (3) le crochet de la note dans la vue
de l'écran, qui aurait fait tomber la pastille « vérifié » des cornières ; (4) jusqu'à 240 pt de blanc en bas d'une
colonne du choix de profilé ; (5) le dessin des contraintes du profilé à 12,6 pt et à l'arrondi de l'écran ; (6) la classe
et la dispense du voilement par cisaillement disparues des hypothèses, « semelle haute » redit ; (7) des lignes de chaîne
que rien ne lisait (cornières, B) ; (8) cette documentation, qui disait la `Figure` employée par les seules cornières.
Le détail : `docs/acier/CORNIERE_MOTEUR.md` § 16 et les décisions 3 et 4 ci-dessus.

## Lot du 14/12/2026 (NA6) : la flèche de service au récapitulatif du choix de profilé

**La question** (14/12/2026) : « Note du choix de profilé : la flèche donnée en information (par exemple « 10,0 mm
(L/599) sous G + Q ») a disparu avec le tri des hypothèses. On la remet ? » — **La réponse** : « Oui, au récapitulatif
(Recommandé) » : « Une ligne en information, sans limite, comme avant le tri. »

**Décision du propriétaire (14/12/2026, « Oui, au récapitulatif »)** : le récapitulatif de chaque barre porte UNE ligne
« Flèche de service, en information : 10,0 mm (L/599) sous G + Q, x = 3,00 m », juste avant « Taux maximal … —
dimensionnant : … », qui reste la dernière ; sans les taux, la même ligne (elle ne porte aucun %), juste avant
« Dimensionnant : … ». Ni limite, ni verdict, ni couleur ; jamais dans les hypothèses ; aucune ligne quand le moteur ne
donne pas de flèche (efforts imposés, flèche nulle). Ses nombres sont ceux du moteur (`statique["fleche"]` : la valeur,
L/…, la combinaison qu'il nomme, x), écrits comme l'écran les écrit (`profil_resultat.pied`) : 0,1 mm et la valeur
absolue (le bout d'un débord qui remonte : « 10,5 mm »), L/ entier, x au centimètre, les milliers à l'espace fine
(« L/1 132 », « 1 283,4 mm »). Elle diffère de la ligne d'avant le tri (4bdd96d) en trois points : pas de point final,
comme les lignes voisines ; les noms de combinaison écrits comme dans le reste de la note (« G + Q_1 + S₂ », plus
« G + Q1 + S2 ») ; l'espace fine des milliers, comme l'écran. Un document à plusieurs barres : chaque note de barre
porte sa ligne ; la page « Récapitulatif des barres » ne change pas. Le L de « (L/…) » d'une console ou d'un débord est
tranché les 14/12 et 15/12/2026 : « Lot du 15/12/2026 (NA8) ».
*Où* : `api_web/note_profil_page.py` (`FLECHE`, `DECIMALES_FLECHE` — les décimales de l'écran, copie nommée —, `fleche`,
`recap_fin`) ; l'écran ne change pas.
*Preuve* : `tests/test_note_profil.py` § 9 — la ligne lue sur le PDF, une par barre chargée, entière, à sa taille, dans
sa colonne, sans chevauchement, juste avant la ligne finale ; ses nombres ceux du moteur, relus dans le HTML de l'écran ;
une flèche négative (un débord) et une flèche nulle (une barre chargée sans charge transversale) ; la même sans les
taux, sans « % » ; la mise en page de chaque note de la suite ; treize mutations, chacune rougit.

**Ce que la ligne déplace** (158 états mesurés, 316 notes, contre adf7d2e) : aucune page de plus ; la fin du
récapitulatif et la conclusion descendent d'une ligne (de deux quand la ligne se replie). Trois barres imprimées
« méthode ELS seule », d'une page avec les taux (la barre neuve ; un HEA 240 de 5,00 m, G 9 et Q 4 kN/m ; un IPE 360 de
9,00 m, G 6 et Q 2 kN/m), auraient gagné une page presque vide (la barre neuve : 0,19 colonne) : le kit les garde sur une
page en resserrant les espaces (`AIR_SERRE`, règle du 12/12/2026 ; depuis NA7, juste de ce qu'il faut : air 0,9, « Lot
du 14/12/2026 (NA7) »). Une note sans les taux (HEB 260 S235, 5,50 m, N = 120 kN, Eurocode 3 seul) coupe son
récapitulatif : trois lignes, la fin et la conclusion passent en colonne suivante sous « Récapitulatif (suite) »
(`RECAP_MIN`, la règle du kit). Ni le kit ni le moteur ne changent : les taux sont identiques au bit près à adf7d2e ; les
notes des cornières, des soudures et des assemblages aussi.

## Lot du 14/12/2026 (NA7) : resserrer juste ce qu'il faut ; le nom de la combinaison d'un tenant

**La règle** (14/12/2026) : l'exécution au plus près de la décision du propriétaire du 12/12/2026
(`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, « Lot du 12/12/2026 », décision 3 : aucune page de calcul ne porte que quelques
lignes ; la mise en page se resserre, les espaces seulement ; le texte garde sa taille). Ce n'est pas une décision
nouvelle : elle sera montrée au propriétaire avant la mise en ligne. **La mise en page la moins resserrée qui retire la
page légère** (`mise_en_page.ranger`, la même règle pour toutes les notes acier) :

1. la mise en page ordinaire (air 1) ;
2. si sa dernière page de calcul porte moins d'une demi-colonne (`LEGERE`) et que la mise en page la plus serrée
   (`AIR_SERRE` = 0,2 : 80 % des espaces retirés) retire cette page, le PLUS GRAND air de la suite `AIRS` (0,9 ; 0,8 ; … ;
   0,2, au dixième : `PAS_AIR`) qui la retire encore, cherché par dichotomie (`_resserrer` : trois essais départagent les
   huit termes) ; sinon l'air 1 reste. Avant le 14/12/2026 : `AIR_SERRE` d'un coup, ou rien ;
3. si le récapitulatif passait d'une page à la suivante, il passe entier sur la dernière page, à l'air retenu.

Seuls les espaces bougent (au-dessus d'un titre, sous son filet, entre deux chapitres, autour d'un titre de groupe), jamais
la taille du texte ni son interligne. *Le pas* : mesuré au centième (air de 0,20 à 1,00) sur les 152 notes des suites où
la règle 2 s'applique, moins d'air ne donne jamais plus de pages ; à coût maximal égal, l'écart moyen au meilleur air
possible vaut 0,053 (au plus 0,09) pour la dichotomie au dixième, 0,087 (au plus 0,18) pour la suite 0,8 ; 0,6 ; 0,4 ;
0,2, et 0,39 pour le tout ou rien. *Le coût* : cinq constructions au lieu de deux pour une note resserrée (même quand son
meilleur air reste 0,2), aucune de plus pour les autres ; sous CPython, le rangement d'une note resserrée passe de 163 à
419 ms en moyenne (plus lent dans le navigateur, sous Pyodide).

**Les effets** (les 1 952 documents que font les neuf suites des notes, avec et sans les taux, contre 01d0cac ; 8 refus,
les mêmes des deux côtés) :

- 114 notes distinctes étaient resserrées à 0,2 (79 assemblages, 20 cornières, 15 choix de profilé, aucune soudure) ; 81
  passent à 0,3 … 0,9, 33 restent à 0,2 (leur meilleur air est sous 0,3) ; 83 documents changent d'air. Assemblages :
  0,9 × 3, 0,8 × 17, 0,7 × 8, 0,6 × 9, 0,5 × 7, 0,4 × 6, 0,3 × 2, 0,2 × 27 ; cornières : 0,9 × 4, 0,8 × 4, 0,7 × 6,
  0,5 × 2, 0,4 × 4 ; choix de profilé : 0,9 × 5, 0,8 × 2, 0,7 × 1, 0,5 × 1, 0,2 × 6. Par exemple : la platine d'about sur
  poteau BM4 à 0,8 ; les doubles cornières poutre–poutre BM3 à 0,4, BM2 à 0,2 ; la cornière Pivot 20 à 0,4 ; PRS-C en
  méthode historique à 0,5 (0,7 sans les taux).
- Aucune page, aucun récapitulatif entier, aucune conclusion ne change de place ; les mots restent, sauf les intertitres
  de suite (16 documents d'assemblages) : le titre « (SUITE) » d'un groupe dont un chapitre change de colonne, et, dans 3
  notes (6 documents : les éclisses « couverture semelles différentes » et « couverture catégorie B », les doubles
  cornières « corrigé N_compression_M_H_catB »), « Récapitulatif (suite) » : le récapitulatif n'y est plus coupé en deux
  colonnes. Les autres documents sont identiques à l'octet, hors date et identifiant du PDF.
- Les trois barres « méthode ELS seule » d'une page (la barre neuve ; un HEA 240 de 5,00 m, G 9 et Q 4 kN/m ; un IPE 360
  de 9,00 m, G 6 et Q 2 kN/m) : air 0,9 ; mesuré sur les pixels du PDF rendu, le blanc en bas des deux colonnes de calcul
  passe de 57 et 68 pt à 16 et 9 pt, l'espace au-dessus des titres de chapitre de 2 pt (collés aux lignes η qui précèdent)
  à 8,5 pt au moins et 10,5 pt en médiane (une note ordinaire : 11,75 pt en médiane).
- **Le blanc qui grandit** : dans 7 notes (13 documents), plus d'air fait passer un chapitre à la colonne suivante, et le
  blanc en bas d'une colonne du milieu de la note grandit de plus de 50 pt : les doubles cornières poutre–poutre BM3 (air
  0,4 : 22 → 145 pt), « corrigé BM3 » (0,4 : 32 → 154 pt) et « corrigé N_compression_M_H_catB » (0,7 : 16 → 70 pt), le
  cas de `tests/test_note_a3.py:578` (0,5 : 13 → 70 pt), les éclisses « couverture semelles différentes » (0,9 : 36 →
  91 pt) et « couverture catégorie B » (0,7 : 10 → 64 et 13 → 71 pt), le pied de poteau « gelé tige retirée » sans les
  taux (0,3 : 10 → 87 pt). Repère : dans les 1 830 notes des suites à l'air 1, le plus grand blanc d'une colonne du
  milieu vaut 86 pt en médiane, 144 pt au 9e décile, 332 pt au plus. Le blanc total des notes qui changent d'air baisse
  (médiane 177 → 101 pt). **Tranché** le 15/12/2026 par le propriétaire : « Garder ainsi » (lot NA4, point 4).

**Le nom de la combinaison d'un tenant** : dans la ligne finale du récapitulatif du choix de profilé (« Taux maximal … —
dimensionnant : … ») et dans la ligne de la flèche, la note écrit le nom de la combinaison que le moteur nomme avec des
espaces insécables (`api_web/note_profil_page.tenant` : la présentation seulement, le nom du moteur ne change pas). La
console comprimée K1 (deux pages à l'air 1 : elle n'est pas resserrée) finissait sur « … flexion composée · G + », « Q »
seul dessous ; elle finit sur « … flexion composée · », puis « G + Q ». Les 14 documents des suites qui coupaient un nom
(« G + » / « Q », « 1,35·G + » / « 1,5·Q », « Poids » / « propre + E ») le gardent entier. L'abscisse de la flèche aussi
(relecture du lot) : « x = 3,00 m » ne se coupe plus en « x = » / « 3,00 m » ni en « x » / « = 3,00 m » (des barres aux
noms de cas longs) ; la ligne ne se replie plus qu'après la virgule. Le kit (`mise_en_page._replier_fin` ; depuis le lot DH, étape 3, le repli de secours de LA règle des coupures,
`ndc_pdf/coupures.py`) ne coupe un groupe insécable que s'il est plus large que la ligne entière (une combinaison de six cas aux noms de douze lettres), pour
qu'il ne sorte pas de sa colonne ; sans un tel groupe, la ligne se replie exactement comme avant. Dans le PDF,
l'insécable s'écrit comme l'espace : une ligne qui n'était pas coupée garde ses octets. Relevé dans les autres notes :
aucun nom de combinaison coupé (cornières : 1 000 libellés « charge à X ± …, ancrage à Y ± … » ; éclisses : 100 noms ; les
soudures et les autres assemblages n'en écrivent pas).

*Où* : `acier/note_a3/mise_en_page.py` (`AIRS`, `PAS_AIR`, `_resserrer`, `INSECABLE`, `_replier_fin`) ;
`api_web/note_profil_page.py` (`tenant`, `nom_dimensionnant`, `fleche`, `recap_fin`). Les documents à plusieurs éléments
(`api_web/note_profil_a3.py`, `acier/corniere/note_a3.py`, `acier/soudures/note.py`) redessinent chaque note à l'air de
son brouillon (`NoteA3(page, air=n.air, …)`), inchangés ; les assemblages passent par `document.ecrire`. Le moteur et
l'écran ne changent pas : les taux sont identiques au bit près à 01d0cac, aucune empreinte de module ne bouge
(`site/web/js/versions.js`).
*Preuves* : `tests/test_note_a3.py` § 15 (la suite des airs liée au kit ; chaque note rangée du fichier et les trois
barres « ELS seule » : le plus grand air de la suite qui retire la page, l'air au-dessus ne la retire pas, les pages
d'AIR_SERRE ; une note non resserrée garde l'air 1 ; le repli d'un groupe insécable trop large ; une ligne sans groupe
trop large se replie comme avant ; cinq mutations) ; `tests/test_note_profil.py` § 9 (la mise en page des 28 notes de la
suite), § 10 (le nom de la combinaison et l'abscisse d'un tenant, lus sur le PDF ; deux mutations), § 11 (un document à
trois barres resserrées à 0,9 et 0,8 : chacune à l'air de son brouillon, ses pages celles de la barre seule ; une
mutation).

**La relecture du lot** (deux relecteurs indépendants, 15/12/2026) : dix constats, trois majeurs, aucun n'est une erreur
de calcul, tous reproduits : (1) le blanc qui grandit au milieu de 7 notes, que le premier commit ne disait pas : écrit
ci-dessus, puis tranché le 15/12/2026 (« Garder ainsi ») ;
(2) `docs/assemblages/ASSEMBLAGES_MOTEUR.md` décrivait encore le tout ou rien : corrigé ; (3)
cette documentation : cette section, la règle et la liste « À trancher » ; (4) l'abscisse de la flèche coupée, déjà en
01d0cac : d'un tenant, avec son contrôle ; (5) aucun document des suites n'avait d'élément resserré à un air
intermédiaire : `tests/test_note_profil.py` § 11 ; (6) la phrase « Il ne faut pas tout contracter en un » citée comme
fondement du resserrement : elle parle du plan de production (décision 4 du 12/12/2026), la règle des espaces est la
décision 3 (commentaires du kit et du test corrigés) ; (7) deux exemples faux dans le compte rendu de la réalisation (K1
n'est pas resserrée ; Pivot 20 est à 0,4) ; (8) « En ligne » ne disait pas NA6 ; (9) les pages avant / après de 18
documents seulement : planches des notes qui changent, jointes aux livrables ; (10) hors lot, ci-dessous.

**Relevé hors lot** (déjà en 01d0cac, rien n'est changé) :

- le dessin des contraintes dans la section du choix de profilé : l'étiquette « comprimée » touche sa valeur
  (« comprimée27,71 » : note « tirage 41 » de `tests/test_note_a3_substitutions.py`, page 2, avec et sans les taux ; les
  boîtes se recoupent de 0,7 pt) ; le contrôle « aucun chevauchement » ne lit pas le texte des dessins ;
- une note sans les taux des soudures (le cas v1 migré de `tests/test_soudures_note.py:265`) imprime « (« attention » dès
  85 %) » ;
- une ligne qui finit sur « = » et dont la valeur passe à la ligne suivante (300 lignes dans les 1 952 documents des
  suites : « Fz = » / « 25,00 kN » dans une réserve des doubles cornières, « 1,5·hef = » / « 450 mm », « npl = » /
  « 0,4041 » dans les grandeurs d'algorithme du choix de profilé) ;
- le point décimal d'une phrase du moteur des soudures, « direction (1.00 ; 0.00), M_x = 1.00 kNm » (un groupe en ligne :
  note « tirage 5 » de `tests/test_note_a3_substitutions.py`).

## Lot du 15/12/2026 (NA8) : la flèche de service rapportée à la longueur de sa zone

**Le défaut** (relevé au lot NA6, NON CONSERVATIF pour une information en ligne) : la flèche de service du choix de
profilé était la plus grande |f| des combinaisons de service, rapportée à max(plus grande travée × (2 si console),
2 × chaque débord), sans regarder où elle était. Le « L/… » ne se rapportait donc pas toujours à la zone de la flèche :
6 m et un débord droit de 2 m affichaient L/574 au lieu de L/383 ; 6 m et un débord gauche de 1,50 m, L/602 au lieu de
L/379 — à l'écran (« Flèche de service 10,5 mm · L/574 ») et dans la note A3 (« … 10,5 mm (L/574) sous G + Q, x = 8,00 m »).

**Les questions et les réponses du propriétaire** (mot pour mot) :

- 14/12/2026 — « Flèche d'une console ou d'un débord : le « L/… » ne se rapporte pas à la longueur affichée … Que
  fait-on ? » — **« Corriger »** : « Chaque zone est rapportée à sa longueur : la travée à sa portée, la console et le
  débord à 2 × leur longueur. La longueur s'écrit, par exemple « L/383, L = 2 × 2,00 m ». Écran et note ensemble ; le
  choix de profilé perd sa pastille « Vérifié ». »
- 15/12/2026 — « Flèche d'une barre à débord : quelle zone mettre sur la ligne ? » — **« Le plus petit L/… »** : « On
  affiche la zone la plus proche de sa limite : « 7,9 mm · L/379, L = 2 × 1,50 m ». C'est la vérification qu'on ferait à
  la main. Revers : un débord non chargé l'emporte presque toujours, même court, car sa pointe suit la rotation de
  l'appui. Les 10,0 mm de la travée ne s'affichent plus. »

**La règle** (le moteur CALCULE et NOMME ; l'écran et la note écrivent) : la barre est découpée en zones (le débord
gauche, chaque travée, le débord droit ; la console entière) ; chaque zone est rapportée à sa longueur (une travée à sa
portée, une console et un débord à 2 × leur longueur) ; la flèche rendue est celle du plus petit L/f, toutes zones et
toutes combinaisons de service confondues, lue sur la grille d'aujourd'hui ; ex aequo à 10⁻⁹ près (relatif) : la plus à
gauche, puis la première combinaison. La ligne écrit la base du L : « L = 2 × 2,00 m » (un débord ou une console),
« L = L2 = 3,00 m » (une travée parmi des travées inégales), « L = 6,00 m » (la travée d'une barre à débord) ; rien quand
la barre n'a qu'une longueur de référence (des travées toutes égales, ni console ni débord). La longueur à deux
décimales, trois quand la saisie a un millimètre (« L = 2 × 0,125 m »), jamais plus. Dans la note, « L/… », la base,
le nom de la combinaison et « x = … m » sont chacun d'un tenant (leurs espaces insécables, posés à la composition) : la
ligne ne se replie qu'après une virgule ou un mot ; à l'écran aussi, « L/… » et la base sont d'un tenant — le même texte
aux mêmes octets (`profil_mots.rapport_fleche` ; relecture du lot : à 320 px de large, le pied se coupait en
« L = 2 × » / « 3,00 m »). Le survol de l'écran : « la plus défavorable ». Le détail :
`docs/acier/BARRES_ACIER.md`, « La flèche de service, zone par zone ».

Exemples (écran ; la note met le même texte entre parenthèses) : la barre neuve « 10,0 mm · L/599 » (inchangée) ; la
console K1 « 6,0 mm · L/998, L = 2 × 3,00 m » ; D1 (6 m + débord droit de 2 m) « 10,5 mm · L/383, L = 2 × 2,00 m » (avant :
L/574) ; DG (débord gauche de 1,50 m) « 7,9 mm · L/379, L = 2 × 1,50 m » (avant : 10,0 mm · L/602) ; CIP (continue 6 + 3 m,
120 kN à 7,50 m) « 2,6 mm · L/1 134, L = L2 = 3,00 m » (avant : 2,9 mm · L/2 052 ; « L/1 135 » tant que la flèche était
lue sur une grille — lot DH, K7.1, 16/12/2026 : elle est exacte) ; D1q (le débord chargé jusqu'au bout,
la travée gouverne) « 7,4 mm · L/814, L = 6,00 m ».

*Où* : `acier/barre/moteur.py` (`_zones`, `_travee_de`, `_fleche_retenue`, `EGALITE_FLECHE` ; `FACTEUR_BOUT_LIBRE`, importé de
`rdm/poutres.py`, sa source unique — lot DH, K6.0 ; la plus grande flèche de chaque zone, exacte : `rdm/poutres.Recherche`,
K7.1) ; `api_web/profil_mots.py` (`longueur_base`, `base_fleche`, `rapport_fleche` — compté dans la seule empreinte
« profil ») ; `api_web/profil_resultat.py` (`pied`) ; `api_web/note_profil_page.py` (`fleche` ; la copie
nommée `DECIMALES_FLECHE["rapport"]` disparaît : « L/… » vient de `rapport_fleche`). L'empreinte « profil » change : le
choix de profilé perd sa pastille « Vérifié » (accepté par le propriétaire) ; les dix-neuf autres ne changent pas.
*Depuis le lot DH (16/12/2026)* : `longueur_base`, `base_fleche` et `rapport_fleche` vivent dans `api_web/fleche.py`,
l'écriture unique du rapport pour tout le site (le choix de profilé, la bibliothèque « Autres », le bois), aux mêmes
octets sauf un très grand rapport, « L/> 100 000 » ; `profil_mots` n'en garde que les enveloppes, et la longueur de la
base est écrite par la règle de saisie, `C.saisie(x, 2, 3)` (`docs/site/MODULES_SITE.md` § 4 bis,
`docs/site/BIBLIOTHEQUE_AUTRES.md` § 10).
*Preuve* : `tests/test_barre_moteur.py` § 11 (contre l'oracle `outils/oracle_fleche_zones.py`, figé dans
`tests/ref_fleche_zones.json` : 35 barres, ses deux empreintes recalculées, la précision que son en-tête annonce
confrontée à ses sorties ; la règle de choix sur des lectures fabriquées, deux zones de L_ref différentes comprises ; la
travée de C_mi,0 ; quatorze mutations) ; `tests/test_api_web_profil.py` § 24 (le pied, ses littéraux — le débord de
1 mm compris —, « L/… » et la base d'un tenant, neuf mutations) ; `tests/test_note_profil.py` § 9 (la base recomposée
depuis le moteur, quatre barres de plus, une source avec l'écran) et § 10 (« L/… » et la base d'un tenant, lus dans le
PDF ; la ligne repliée par le kit à toute largeur ; ce que la ligne déplace, LG1C) ; `tests/test_reference_refonte.py`
(la photo de la console : « L/3 367, L = 2 × 2,00 m ») ; `site/web/verifier_site.js` (barres : le pied aux trois
formats, visible, sur une ligne, non coupé — ni par un parent —, non recouvert, dans sa colonne, sans défilement
horizontal ; la mesure et le verdict du bloc `<pied-na8>`, dix mutations jouées).

**Ce que la ligne déplace** (relecture du lot, 15/12/2026 ; 162 états, 324 notes — trois jeux de noms de cas × six
barres : D1, DG, K1, CI, CIP, D1q × trois variantes : telle quelle, N = 50 kN, IPE 330 × trois impressions × avec et sans
les taux —, contre 2c45099) : la ligne de 298 notes garde son nombre de lignes et le reste de leur mise en page ne bouge
pas ; dans 26 notes, toutes aux noms de cas longs (quatre cas de 12 caractères : CIP × 18, la console en IPE 330 × 6,
CI « Eurocode 3 » sans les taux × 2), la base fait passer la ligne d'une à deux lignes (repliée après « sous » ou après
une virgule) et la fin du récapitulatif descend d'une ligne ; deux de ces notes gagnent une page : la continue 6 + 3 m
(LG1C), telle quelle et en IPE 330, imprimée « Eurocode 3 » sans les taux (2 → 3 pages) — sa seconde page de calcul ne
porte que le récapitulatif et la conclusion, et même l'air le plus serré (`AIR_SERRE`) ne la retire pas : le kit garde
l'air 1 (sa règle, NA7). La décision 3 du 12/12/2026 (aucune page de calcul ne porte que quelques lignes) ne s'y tient
pas par les espaces seuls. **Tranché** le 15/12/2026 par le propriétaire : « Garder ainsi » (point 4 ci-dessus). La
même barre avec les taux avait déjà, à 2c45099, deux pages de calcul et une dernière page de 0,37 colonne. Les 76 cas
mesurés à la réalisation ne changeaient pas de page (ses barres aux noms longs n'y
étaient imprimées qu'en « deux méthodes ») : « aucune page ne change » ne valait que pour eux. Preuve :
`tests/test_note_profil.py` § 10 fige LG1C comme changement connu (sa mutation, la base non écrite, la rend à une page de
calcul et rougit).

**La relecture du lot** (deux relecteurs indépendants, 15/12/2026, « le calcul » et « l'œil ») : huit constats, deux
majeurs, aucune erreur de calcul (57 barres recalculées en nombres rationnels exacts et 120 tirées au hasard : la zone,
la combinaison, le signe, L_ref et la base sont justes partout) ; tous reproduits :
(1) la page légère de LG1C (majeur) : mesurée, écrite ci-dessus, figée dans § 10 et portée au propriétaire, qui l'a
gardée le 15/12/2026 (« Garder ainsi ») ; (2) le
contrôle du pied dans le harnais (majeur) ne voyait ni un pied coupé par un parent, ni recouvert, ni transparent, ni —
au PC et à la tablette — sorti de sa colonne, ramené par le défilement horizontal du panneau : la mesure ne défile plus
qu'à la verticale et lit chaque garantie (bloc `<pied-na8>`), chacune a sa mutation, rouge aux trois formats ; (3) à
320 px, le pied se coupait dans la base : « L/… » et la base d'un tenant à l'écran aussi, avec leur contrôle et sa
mutation ; (4) la borne de la grille (« 0,1 % au plus ») : environ 0,2 %, corrigée dans `docs/acier/BARRES_ACIER.md` ;
(5) l'en-tête de l'oracle annonçait 10⁻⁷ : 10⁻⁵ (8,8·10⁻⁶ pour un débord de 5 cm), et le test confronte désormais cette
phrase aux sorties figées (mutation : l'en-tête d'avant rougit) ; (6) le contrôle (C5) ne distinguait pas « le plus petit
L/f » de « la plus grande |f| » : deux zones de L_ref différentes de plus, et la mutation « la plus grande |f|, la règle
d'égalité gardée » le fait rougir ; (7) un commentaire de `tests/test_note_profil.py` § 10 donnait « ~430 pt » de
colonne : 320 et 345,5 pt, mesurés ; (8) l'extrême du débord de 1 mm : écrit (`docs/acier/BARRES_ACIER.md`, la
conséquence acceptée) et figé à l'écran (§ 24).

**Relevés hors lot** (rien n'est changé) : le bandeau de la note arrondit un débord saisi au millimètre à deux décimales
(« débord droite 0,13 m » pour 0,125 m), quand la base écrit « L = 2 × 0,125 m » ; la bibliothèque « Autres » écrit
« 2L/315 » (`docs/site/BIBLIOTHEQUE_AUTRES.md`, PBA-02), le choix de profilé « L/…, L = 2 × … » : deux notations
coexistent sur le site ; à 320 px de large (hors des trois formats du bureau), le pied se replie désormais après la
virgule de « L/… » (« 6,0 mm · L/998, » / « L = 2 × 3,00 m ») et son libellé « Flèche de service » aussi.

## Lot du 18/12/2026 (lot DH, étape 3) : LA règle des coupures de ligne, les troncatures repliées

**Le défaut** (le propriétaire, 15/12/2026) : une valeur coupée de son égalité en fin de ligne — « Mj,Rd = » puis
« 241,3 kNm » sur la ligne suivante (la note des éclisses). La même erreur dans toutes les notes : « Fz = » / « 25,00 kN »,
« 73,2 » / « cm », « selon EN » / « 1993-1-8 », « § » / « 29) », « = 2 » / « 560,0 kN »… Chaque repli du kit coupait à la
dernière espace qui tenait ; d'autres textes, trop longs pour leur case, perdaient leur fin sous « … ».

**LA règle, écrite une fois** : `ndc_pdf/coupures.py` dit où une ligne peut finir. On ne coupe jamais à une espace
ordinaire : après « = » devant une valeur ; après une relation (≤ ≥ < > ≈ ≠ →, qui ouvre la ligne suivante) ; avant
« = » ; entre un nombre et son mot (unité ou chose comptée) ; entre une désignation et son numéro (un sigle, élidé ou non,
« § », et une liste fermée assumée : `DESIGNATIONS`) ; dans le trait d'union d'une référence ; avant « ; : ? ! » , ) ] » ;
après « ( [ « » ; avant « · » posé entre deux espaces ; dans les milliers d'un nombre (« 2 » / « 560,0 kN ») ; entre un
signe seul et son nombre. Toute autre coupure est permise. Un groupe que rien ne permet de couper et plus large que la
ligne passe par UN repli de secours : devant un « = », sinon à la dernière espace qui tient, sinon, en dernier recours, à
une insécable — jamais dans un mot. Elle remplace `mise_en_page._replier_fin` (NA7) : les lignes de fin du
récapitulatif passent par `Doc.wrap`, comme le reste.

**Le dernier cran du repli de secours** (décision du bureau du 18/12/2026 : une note ne doit jamais être refusée parce
qu'une formule ne tient pas dans sa colonne). Un poteau en flexion déviée (Mz,Ed et Vy,Ed saisis) faisait REFUSER sa note
(« ne tient pas dans sa mise en page ») : deux formules d'un seul tenant, sans espace, « bLT = 0,5·aLT·λ̄0²·My,Ed/
(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd » et « dLT = …·Mz,Ed/(Cmz·Mpl,z,Rd) », dépassaient leur colonne de 7 et 20 pt. Une telle
formule se coupe désormais après un signe de produit (« · », « × ») du niveau de parenthèses le plus bas, puis, à défaut,
après « / » ; le niveau suivant seulement si aucun signe du niveau plus bas ne laisse une tête qui tient ; jamais dans un
nom (« Mpl,y,Rd » reste entier) ; le signe à la place que dit la fonction de repli (`Doc.wrap` : il finit la ligne ;
`riche.envelopper` : il ouvre la suivante), la tête finit SA ligne et se relit collée à la suite. Une ligne qui tient ne
passe jamais par ce cran : rien d'autre ne change (mesuré sur les 2 866 documents du corpus figé des notes : aucun texte
ne dépassait sa ligne après le repli de secours, aucune note n'était refusée pour sa mise en page — les 27 refus du
corpus sont des saisies invalides voulues par les suites).

**Qui l'appelle** : chaque repli du kit — `Doc.wrap` (notes A3, notes du kit), `riche.envelopper` (texte riche),
`tableau_calcul._couper` (la formule repliée d'un en-tête de tableau A3). Les substitutions de `riche.formule_calee`
gardent leur méthode : des lignes de suite qui commencent par « = » (décision du bureau du 17/12/2026).

**La place de ×, + et − se décide par la FONCTION de repli, pas par la matière** (décision du bureau du 17/12/2026) :
`Doc.wrap` et les tableaux A3 laissent le signe en FIN de ligne ; `riche.envelopper` le met en TÊTE de la ligne
suivante ; `formule_calee` aussi (ses lignes de suite). Deux notes où matière et fonction diffèrent : le **garde-corps**
(une note acier, écrite en texte riche : le signe ouvre la ligne suivante) et le **plancher** (une note béton, écrite par
`Doc.wrap` : le signe finit la ligne).

**Les troncatures** (décisions du bureau du 17/12/2026) : un texte que le site compose ne prend plus jamais « … » — il
se replie chez celui qui le pose. `Doc.fit` et `riche.ajuster` restent, réservés à l'exception nommée : un champ LIBRE
d'identification (projet, partie, chantier, nom du cas) abrégé dans un cartouche, chacun de ses champs écrit en entier en
page 1. Chaque appel qui peut tronquer est recensé, fichier par fichier, par un cliquet (`tests/test_troncatures.py` :
la liste ne fait que rétrécir). Les libellés clé/valeur du kit (`kit.kv_rows`) : entiers, au plus près de leur valeur,
sinon sur leur propre ligne, au-dessus.

*Où* : `ndc_pdf/coupures.py` ; `ndc_pdf/kit.py` (`Doc.wrap`, `fit`, `kv_rows`) ; `ndc_pdf/riche.py` (`envelopper`) ;
`acier/note_a3/tableau_calcul.py` (`_couper`) ; `acier/note_a3/mise_en_page.py` (les lignes de fin du récapitulatif).
*Preuves* : `tests/test_coupures.py` (la table des coupures, jouée contre la règle et contre le juge indépendant des
gardes des notes, les désaccords voulus écrits un à un ; le repli de secours et son dernier cran — les deux formules du
poteau en flexion déviée à la largeur réelle de leur colonne, le texte riche, « une ligne qui tient ne change pas » balayé
de 60 à 420 pt, sa mutation ; « sans coupure interdite, comme avant » ; six mutations) ; `tests/test_note_a3.py` § 15 ;
`tests/test_note_profil.py` § 12 (le poteau en flexion déviée : la note se fait, chaque texte dans son cadre ; le cran
retiré, elle est refusée) ; `tests/test_troncatures.py` ; les gardes des notes (`tests/test_coupures_notes.py` : ses
témoins, un par point d'écriture, et le plancher des coupures vues).

## Lot du 18/12/2026 (lot DH, étape 3) : la note sans les taux d'une interaction

**La décision** (décision du bureau du 16/12/2026, « somme sans sa valeur ») : dans la note sans les taux, une
interaction écrit ses efforts et ses résistances, jamais le rapport — « 12,3/(1,4 × 45,2) + 8,1/37,6 ≤ 1 : OK ». La
preuve se refait à la main ; le taux ne se lit plus d'un coup d'œil. Avant, la ligne de la somme finissait par sa valeur
(« = 0,6938 »), la fin disait « sollicitant : Σ = 0,6938 · résistant : limite = 1 » et le récapitulatif « 0,6938 | 1 » :
le taux, écrit en décimal.

**Le mécanisme, dans le gabarit, OPTIONNEL par client** (un client qui ne marque rien est inchangé : les assemblages, la
cornière et les soudures, à leur tour). Le contrat (`acier/note_a3/developpement.py`) laisse le client MARQUER :
- `Developpement.interaction` (`Interaction(somme, limite, tient)`) : la somme (« Σ » ; « η2 + 0,8·η1 » pour (7.2)), sa
  limite (« 1 » ; « 1,4 ») et la comparaison du MOTEUR (`tient` : sa comparaison Ed ≤ Rd, jamais une réévaluation de la
  substitution imprimée — une somme de 1,0003 dont la substitution se relit 1,000 s'écrit « > 1 ») ;
- `SubSomme` : la ligne de la somme garde formule et substitution, sa troisième colonne devient « ≤ 1 » (ou « > 1 ») ;
  `seulement_sans` : une ligne que seule la note sans les taux écrit (la somme de (7.2), que la note avec les taux dit par
  son taux) ;
- `SubRapport` : un rapport qui n'est pas repris s'écrit sans sa valeur (formule et substitution) ;
- `SubReprise` (et `Sub.sans`) : une formule qui REPREND un rapport l'écrit en QUOTIENT là où elle le reprend
  (« MN,y,Rd = 151 × (1 − 400/1835)/(1 − 0,5 × 0,2316) » ; « Cyy = … × 400/(1835/1) − … ») — `sans_taux.en_quotient`,
  parenthèses seulement quand l'ordre des opérations les demande ;
- `Texte.sans` : ce qu'un texte devient sans les taux (« » : il est omis).
La fin dit « Σ ≤ 1 : OK » (`sans_taux.fin_interaction`, le mot du moteur : OK, NON OK, bloqué…) ; le récapitulatif écrit
« Σ » et « 1 » (« η2 + 0,8·η1 » et « 1,4 »). La note AVEC les taux ne change pas d'un caractère (mesuré sur les 185
notes du choix de profilé du corpus figé, et les notes avec et sans les taux de la cornière et des soudures : PDF
identiques à l'octet).

**Le choix de profilé** (`acier/barre/developpement.py`) marque (6.61), (6.62), le critère élastique 6.2.1(5) (une
somme de carrés avec un terme croisé : la ligne garde sa formule et sa substitution, « ≤ 1 »), E-NM (n = NEd/Npl,Rd,
repris en quotient par MN,y,Rd), l'annexe A (npl, repris par Cyy, Czy et « (1 − n^1,7) » d'un tube), (7.2) (η2 et η1
sans leur valeur, la ligne « η2 + 0,8·η1 = 119,6/322,2 + 0,8 × 46,32 × 10³/(388,7 × 235/1) ≤ 1,4 », la fin
« η2 + 0,8·η1 ≤ 1,4 : OK ») et les renvois « η… = … (§ n) » (le quotient à la place de la valeur). Les messages du
moteur qui portent un rapport sont NOMMÉS par le moteur (un champ, jamais un texte gratté) : une information
(« η₁ plastique (classe 1, variante) : … », « Contrôle élastique (6.1) : … ») est omise de la note sans les taux ; une
réserve (« n_pl avec γM0 … — à confirmer ») reste, sans ses valeurs. L'écran ne change pas.

**La garde** (`tests/outils_notes/juge_sans_taux.py`) lit aussi la FORME dans une note sans les taux : une fin
« sollicitant : Σ = 0,74 » sans unité, une case Ed sans unité d'une interaction au récapitulatif, une ligne
« η… = 0,46 » — la seule qui voie la somme de (7.2), qu'aucun taux imprimé n'égale. Elle EXCUSE par la forme ce qui n'est
pas un taux : la valeur donnée à un coefficient nommé (« Cyy = 1,003 », « γM1 = 1,00 ») et sa reprise dans une
substitution, la composante d'un vecteur unitaire (« n = (0,7071 ; 0 ; 0,7071) »), la valeur d'un dessin. Les genres
que la forme ne juge pas encore (aujourd'hui les assemblages, dont la note écrit encore la valeur de ses interactions)
sont nommés, avec leur raison, dans une liste qui ne fait que rétrécir (un cliquet, lu par git).

*Où* : `acier/note_a3/developpement.py`, `composer.py`, `page.py`, `mise_en_page.py` (`_fin_sans_taux`),
`sans_taux.py` ; `acier/barre/developpement.py`, `resultat.py` (`tient`), `formules.py` (« a_72_somme »), `ame.py`,
`ec3_interaction.py`, `ec3_section.py` ; `api_web/note_profil_page.py` (`RESERVES_SANS_VALEURS`).
*Preuves* : `tests/test_note_profil.py` § 2 et § 3 (chaque note sans les taux de la suite : aucun rapport avec sa valeur,
chaque quotient évalué redonne la valeur du moteur, la fin et le récapitulatif ; le cas construit à 1,0003 ; la
mutation « relation recalculée sur la substitution » rougit) ; `tests/test_sans_taux_valeurs.py` (la forme, les
excuses, le cliquet ; la somme de (7.2) remise rougit) ; sur les 185 notes du choix de profilé du corpus figé : 184
quotients et 366 lignes de somme prouvés par l'évaluateur indépendant, aucun écart.

## Lot du 18/12/2026 (lot DH, étape 3) : ce que les relectures ont trouvé derrière les gardes

- **Une valeur écrite par son CALCUL reste avec son « = »**. LA règle ne retenait que la valeur d'un seul tenant :
  « η = Fw,Ed / Fw,Rd = » puis « (3,2 + 1,1)/9,8 », « npl = » puis « 108/(5382/1) » passaient. Une expression sans
  aucune lettre (des nombres, des opérateurs, des parenthèses, un vecteur « (−0,9996 ; 0,0287 ; 0) ») est une valeur
  (`coupures.est_expression_numerique`) ; une FORMULE (« k = » puis « 3·E·I·L/(a²·(L − a)²) ») peut ouvrir la ligne
  suivante. Le juge des gardes le voit par sa propre lecture (`juge_coupures.est_calcul`).
- **Un champ libre se DÉCLARE là où on le pose** (décision du bureau du 17/12/2026 : l'exception du cartouche ne couvre
  que les champs libres d'identification). `Doc.fit(…, libre=True)` et `riche.ajuster(…, libre=True)` le disent au
  relevé ; le juge n'excuse plus que ce champ, chacun de ses morceaux écrit en entier en page 1 — avant, toute troncature
  du cartouche dont le texte se retrouvait en page 1 passait, un texte composé par le site compris. Le cartouche A3
  déclare ses champs libres (`cartouche.LIBRES` : projet et partie ; le plan des cornières, les siens).
- **La case CHARGES du cartouche du plancher** coupait son texte au 70e caractère (`[:70]`), sans « … » et sans relevé :
  elle écrit les repères et leur nature quand ils tiennent, sinon les repères seuls — un libellé court, entier
  (`Calcul.charges_courtes`). Les autres découpes d'un texte composé (`texte[:n]`) sont comptées fichier par fichier par
  un cliquet (`tests/test_troncatures.py`, `DECOUPES`) : la liste ne fait que rétrécir.
- **Un cliquet se juge au plus bas atteint** : les registres du moteur et des notes, la liste des appels qui tronquent
  et celle des genres que la forme ne juge pas encore ne peuvent plus regagner une entrée qu'un commit avait retirée
  (lu par git depuis leur création ; une recréation n'est admise que nommée, `outils_gardes.registre.RECREATIONS`).
  Avant, la comparaison se faisait avec la création seule.
- **Les replis écrits à part ont leur témoin** : l'en-tête d'un tableau A3 et la légende des diagrammes de la grue —
  aucune note du corpus ne les replie aujourd'hui ; sans témoin, un crochet perdu laisserait la garde verte.
- **Les ESSAIS de mise en page ne sont pas des documents** : le rapport A4 détaillé des doubles cornières se rend une
  fois en brouillon (`rapport._essai`, un fichier temporaire effacé) pour lire ses débordements ; ce format n'a aucun
  chemin dans le site (l'interface Streamlit seule). Le corpus des notes ne relève plus ces brouillons
  (`tests/outils_notes/sources.ESSAIS`) : leurs trois documents sortent de la suite, avec leur raison.
  *(28/12/2026) Ce rapport détaillé est parti avec l'écran, au second temps du retrait : `rapport._essai`, la liste
  `sources.ESSAIS` et son test de pile aussi. La règle n'a plus d'objet aujourd'hui.*

*Preuves* : `tests/test_coupures.py` (les paires et la mutation de la valeur écrite par son calcul ; l'exception, ses
cas et deux mutations) ; les cas des deux juges (`juge_coupures.CAS`, `juge_sans_taux.CAS`) ; `tests/test_troncatures.py`
(la case CHARGES remise rougit) ; `tests/test_coupures_notes.py` (les témoins, leurs mutations). Mutations jouées dans
une copie détachée : le juge sans `est_calcul` (3 cas rouges), une entrée retirée réinscrite dans un registre du moteur
(rouge).

*Mesure* : les quatre registres des gardes des notes rétrécis par leur outil au corpus complet, fin de l'étape 3 —
aucune faute nouvelle, aucun renommage ; le registre des coupures est vide —
`docs/site/mesures/2026-12-18_registres_notes_corpus_complet.md`.

## Lot du 19/12/2026 (lot DH, étape 4, P8) : la saisie telle que saisie, l'Ed saisi nommé par le moteur

Décision du bureau du 19/12/2026 (R10, K5.3a, reliquat 48) : une SAISIE relue s'écrit TELLE QUE SAISIE dans les notes
des assemblages et de la cornière, comme à l'écran — bandeaux des efforts, cartouches du plan, textes des
vérifications, dessins, coefficients saisis (« γM2 = 1,375 », « facteur 0,925 », jamais « 1,38 », « 0,93 »).
L'écrivain : `acier/assemblages/ed_saisi.saisie` (les décimales de `acier.ecriture`, le signe « − » ; les milliers à l'espace
fine depuis l'étape 5) ;
le kit des substitutions reçoit les décimales de la saisie en troisième élément d'un terme (`developpement_briques.coef`).

- **L'Ed saisi** : chaque moteur d'assemblage NOMME les vérifications dont l'Ed est un effort saisi (`ED_SAISIS`,
  `ed_saisi.nommer` ; sans entrée dans la table, l'Ed qui VAUT un effort saisi de son unité). La note écrit cet Ed tel
  que saisi dans la fin du chapitre, la ligne η, la ligne qui le calcule (« NT = 2·nP·Ft,Ed = 2 × 4 × 37,52 =
  300,125 kN » : `note_a3_textes.ed_saisi_ecrit`, une `SubSaisie` qui garde sa formule) et la case Ed du récapitulatif.
  Un Ed CALCULÉ garde sa règle (quatre chiffres significatifs).
- **Les substitutions** gardent la règle des formules (quatre chiffres significatifs) ; la garde des saisies relues
  les excuse par une règle resserrée (`tests/test_saisies_relues.py`, `SUBSTITUTION` : un nombre lié par un opérateur
  à un autre nombre, et un « = » avant lui ou un nombre de chaque côté), la cornière comprise (R et R_ELU).
- **Une grandeur calculée qui VAUT la saisie** (le moment ramené à l'axe de la platine, la torsion au centre d'un
  groupe centré, la force de chaînage) s'écrit comme elle (`ed_saisi.selon`).
- **Mj,Rd non défini** (joint par éclisses, reliquat 14) : une résistance nulle ou négative n'est pas un moment
  résistant ; le moteur nomme le cas (« Mj,Rd non défini : … ») et ne classe pas le joint ; la note, le texte et
  l'écran écrivent ce nom.

### La note sans les taux des INTERACTIONS des assemblages (K2.5, décision du bureau du 16/12/2026)

« Somme sans sa valeur » : efforts et résistances écrits, sans calculer le rapport. Les assemblages adoptent le contrat
du gabarit (`SubRapport`, `SubSomme`, `Interaction`, ci-dessus « La note sans les taux d'une interaction »), par UNE
règle, `acier/assemblages/note_a3_textes.interaction_sans` — la source unique du développement que la note imprime
(`note_a3_textes.developpement`, que relisent tests/test_note_a3.py et tests/test_note_a3_substitutions.py) :

- une INTERACTION est une vérification dont la dernière ligne compare une somme sans unité à sa limite
  (`D.fin(c, quoi, "Σ", "limite")` : platine d'about, doubles cornières, éclisses, pied de poteau et son calcul
  manuel) ;
- sa somme s'écrit « Σ = Fv,Ed/Fv,Rd + Ft,Ed/(1,4·Ft,Rd) | = 13,33/94,08 + 10/(1,4 × 141,1) | ≤ 1 » ; la dernière
  ligne « Σ ≤ 1 : OK » ; au récapitulatif « Σ » et « 1 ». La relation et le mot sont ceux du MOTEUR (`c.ok`) ;
- les rapports que la somme reprend (ΣEC3, ΣEN, βN, βV) s'écrivent sans leur valeur, et un max de rapports s'écrit max
  des QUOTIENTS : « βN = max(ηcône ; ηarr.) | = max(49,65/146,1 ; 49,65/120,6) » (les taux de leurs chapitres, tels que
  leur propre dernière ligne les écrit : `developpement_tiges._quotient`) ; la somme, ses termes en quotient (« Σ =
  max(ΣEC3 ; ΣEN) | = max(0,625/56,03 + 166,3/(1,4 × 203,3) ; (166,3/188,3)² + (9,375/3,996)²) | > 1 ») ;
- le joint par éclisses écrit sa somme par son seul taux (« η = |VEd|/Veff,Rd ») : sans les taux, la ligne de la
  somme est écrite (`SubSomme.seulement_sans`) — « Σ = |VEd|/Veff,Rd | = 88/361,6 | ≤ 1 » ;
- une résistance nulle sollicitée (la sentinelle du moteur, Σ = 10⁹ + 10⁹) : la ligne « … : Σ hors échelle » reste, la
  fin dit « Σ > 1 : NON OK » ; aucun nombre n'est plus écrit à la place de la somme.
La note AVEC les taux ne change pas d'un caractère. L'évaluateur des tests prouve chaque quotient écrit.
Le juge des notes sans les taux lit désormais la FORME des assemblages (`PAS_ENCORE_PAR_LA_FORME` vidée) ; ses
coefficients que la forme lirait pour un rapport sont des exceptions NOMMÉES (η1 géométrique de l'âme du poteau ×12,
« (η1 = 0,7) » de la crosse : `tests/outils_notes/juge_sans_taux.EXCEPTIONS_FORME`) ; l'excuse « coefficient » est une
liste FERMÉE (plus d'initiale : « Cu = 0,7400 », « kη = 0,7400 » sont des fautes), elle lit l'en-tête de colonne d'un
tableau (« ρ = » de la cornière) ; une ligne qui finit par un signe binaire se lit avec la suivante (« p1/(3·d0) − » ⏎
« 0,25 »), jamais après « = ».

### R11 — une chaîne d'égalités qui finit par une valeur se tient comme une valeur (décision du 19/12/2026)

LA règle des coupures (`ndc_pdf/coupures.py`, `MOTIF_CHAINE`) : après « = », « symbole = valeur » se tient comme la
valeur elle-même — « … · My,R = » ⏎ « Mz = 0 kNm » (la note des soudures, la forme du défaut (3) du propriétaire) ne se
coupe plus ; la coupure se fait avant le premier membre de la chaîne. Un symbole porte une lettre et aucun opérateur :
une formule après « = » (« Fv,Ed/Fv,Rd ») reste une coupure permise. `tests/test_coupures.py` : trois paires, la
mutation « sans la chaîne » rougit ; le juge de la garde des notes lit « = » devant un symbole comme une formule, les
paires sont des désaccords voulus (la règle seule). Mesuré au corpus figé de l'étape 3, tous genres (P8, rapport du
19/12/2026) : les seuls replis qui changent sont des chaînes d'égalités coupées.

### Les repères internes des notes (K2.6) et la légende du croquis des soudures (décision du bureau du 19/12/2026)

- **Repères internes** (décision Q3 a : on retire les identifiants, pas le sens). Assemblages : « l'outil » devient « la
  méthode » dans les références des vérifications, les alertes et les textes de méthode ; la référence courte d'une
  vérification écrit « hyp. méthode » — et la table des références courtes garde l'ancienne formule du moteur, pour
  qu'un résultat calculé avant (gelé) s'écrive comme un résultat d'aujourd'hui (`docs/assemblages/ASSEMBLAGES_MOTEUR.md`).
  Cornière : « méthode historique du bureau » au lieu de « méthode historique (classeur P8) » ; la prose de la note
  n'écrit plus les cellules du classeur (`docs/acier/CORNIERE_MOTEUR.md`). « γM1 = 1,00 (ANB) » s'écrit avec son « = »
  (plat d'âme, plat d'âme sur poteau, éclisses) : un coefficient nommé, que le juge excuse.
- **La légende du croquis des soudures** (reliquat 32) : le centre de gravité G et le bras, sans place libre sur le
  dessin, ne sont plus posés de force par-dessus un autre texte ; la légende du croquis les nomme (« G (100,00 ; 0,00) »,
  `acier/soudures/croquis.legende`, `note_a3_vues.mots_legende`). `acier/soudures/scene.POSES_FORCEES` compte toute
  étiquette posée sans place libre : 0 au corpus figé (`docs/acier/SOUDURES.md` § 15).
- **Reste pour la suite** (K1.2, K1.4, non faits dans cette part) : la même mécanique de légende pour les étiquettes que
  `rdm/placement.py` refuse dans les dessins de la cornière et des assemblages, la taille finale des textes donnée aux
  deux `_vue` AVANT le placement (au lieu de `texte_minimal` après), et le test qui compte les refus et les
  chevauchements.

## Traitement de l'étape 4 (lot DH, 22/12/2026) : une relation écrite dit celle du moteur

Constats des relectures de l'étape (« calcul » 1 à 4, « écritures » 2 et 3). Ce qui s'applique : R10 (décision du bureau
du 19/12/2026) et la règle « jamais a < a » d'`acier.formats.f_ecart`.

- **Le Rd départagé** (« calcul » 1). R10 écrit l'Ed saisi tel que saisi ; le Rd, calculé, garde ses quatre chiffres
  significatifs : « NEd = 937,43 kN / Nb,z,Rd = 937,4 kN » se lisait faux pour Nb,z,Rd = 937,4403 kN (le moteur dit
  OK), comme « 468,01/468 » pour VRd,g = 468,0174 kN. Quand ses chiffres, lus à côté de l'Ed tel qu'il est ÉCRIT, ne
  disent plus la relation du moteur, le Rd prend les décimales qui la disent (`acier.ecriture.decimales_ecart` :
  « 937,44 », « 468,02 »), partout où il s'imprime : sa ligne de calcul, les cases des directions, la fin du chapitre,
  le récapitulatif, le terme Rd de « η = Ed/Rd » (`developpement.departager`, appelé à la construction du
  développement ; `SubEcart`). Un Rd écrit autrement qu'à quatre chiffres n'est pas touché. La même règle à l'écran :
  `ES.ed_rd` des assemblages (« 468,01 kN · 468,02 kN »), `profil_mots.rd` du choix de profilé (« N Ed 937,43 ≤
  N b,z,Rd 937,44 kN »).
- **La sentinelle hors échelle** (« calcul » 4). Une capacité nulle sollicitée : le moteur pose 10⁹ par terme, et la
  note écrivait « η = Σ/limite = 2000000000/1 > 999 % », « 2000000000 » au récapitulatif. Un sollicitant au-delà de
  `developpement.HORS_ECHELLE` (10⁸ ; une source, que `developpement_tiges.GRAND` lit) s'écrit par son nom, « hors
  échelle » (`SubHorsEchelle`), sans division ; le taux, « > 999 % ».
- **Deux valeurs calculées comparées** (`acier.ecriture.relation`) : la relation de leurs nombres, « ≤ » ou « > »,
  écrits aux mêmes décimales, et plus quand ils s'écriraient égaux sous « > » — « p max = 21,9 MPa > fjd = 20,4 MPa »
  au pied de poteau (« écritures » 2 : « ≤ » était écrit en dur). La gauge p3 des doubles cornières écrit la relation
  que le moteur établit (« calcul » 3 : « gauge p3 88,6 ≥ 102,0 mm » en page 1, « Impossible » en page 2).
- **Les gardes.** La règle, écrite une fois : `tests/outils_gardes/regle_relation.py` — une relation entre deux nombres
  écrits se lit sur eux ; une valeur d'un langage (« None », « nan », « undefined », « null ») n'est pas une écriture ;
  exclusions nommées (« > 999 % », le taux d'un sollicitant hors échelle ; « inf » d'un indice, « dc,inf »).
  L'ÉCRAN : `tests/test_relations_ecrites.py` (les cas de la règle, les écrivains, trois états provoqués — profil N et
  My, plat d'âme sur poteau V_Ed = 468,01 kN — à l'écran et dans les notes avec et sans les taux, puis chaque pas des
  348 cas de référence ; des témoins de mutation en mémoire). Les NOTES : le juge du point
  (`tests/outils_notes/juge_point.py`) lit au corpus complet deux motifs de plus — la relation fausse, la valeur non
  écrite —, MESURÉS au corpus complet avant d'entrer : 0 lieu pour chacun sur les 2 860
  documents du 23/12/2026, une fois la règle corrigée — la première mesure lisait 36 fois « 35 mm < 2d » comme
  « 35 < 2 » : un nombre collé à une lettre est un coefficient, pas un terme.

## Lot du 23/12/2026 (lot DH, étape 5, E2) : les étiquettes d'un dessin, rangées ensemble à leur taille finale

Décision du bureau du 19/12/2026 pour les dessins des notes : « Textes lisibles à l'impression, placés sans chevauchement ».

- **Le défaut.** Chaque schéma posait ses étiquettes une à une, à leur place d'écran, sans les connaître toutes ; la note
  grandissait les plus petites APRÈS les avoir posées (jamais sous 6 pt), et une pièce peinte après une étiquette la
  couvrait : « R = 35 kN » sur « aile horizontale rabattue », « r = 6 » qui cachait la moitié de « dy = 2 », « T = 25 kN »
  sur « m = 56 », « 8×Ø22 » sous la platine. 162 fautes au registre à la fin de l'étape 4 (148 cornière, 14 assemblages).
- **La passe** (`acier/etiquettes.py`, une seule mécanique pour la cornière, les assemblages, les soudures et le
  garde-corps ; moteur, bibliothèque standard). Sur le dessin FINI, quand son échelle d'impression est connue
  (`Dessinateur.ranger(dessin, echelle)`, appelé par `dessins.tailler`, et le plan de principe) : la taille finale
  d'abord ; les formes, puis les textes ; les étiquettes rangées ensemble par la règle commune (`rdm/placement.py`) —
  celles qui ont leur place la gardent, une cote glisse le long de sa ligne, les autres vont à la place libre la moins
  chère, reliées à leur point d'un trait fin quand elles s'en écartent.
- **La légende d'une vue.** Une étiquette sans place n'est jamais posée sur une autre ni perdue : elle s'écrit sous la vue,
  à la taille du dessin, dans sa boîte (`legender`) — la vue grandit d'autant. Sur le corpus : aucun refus.
- **La taille minimale.** Aucun texte d'un dessin de note sous 6 pt imprimés (`TEXTE_MIN_PT`) ; un indice se lit avec son
  symbole (0,70 de son corps, 5,2 pt au moins, comme les formules).
- **Les symboles à indice** (« h_ef », « b_p », « σ_éq ») se notent « _ » dans un schéma ; ses deux peintres (`vers_svg`,
  `rapport.peindre`) les composent. La note des cornières, dont les formules écrivent l'indice en ligne (« σéq »,
  « fy/γM0 »), écrit ses dessins de même (`note_a3_plan.en_ligne`).
- **L'écran** peint par la même passe (`vers_svg` → `etiquettes.degager`) : un dessin dont rien ne se touche est rendu tel
  quel ; sinon l'étiquette se déplace sur place, dans son groupe (la cote et sa valeur se survolent ensemble).
- **Une grandeur, une écriture** (S3, 6) : la cornière écrit R et H à deux décimales au moins dans ses dessins (« R = 35,00
  kN », comme son champ et ses résultats) ; le pied de poteau, C et T au dixième, comme ses résultats ; le cartouche de la
  cornière, e1 comme la page 2 (« 37,5 »).
- **Les cases du cartouche.** Le kit déclare chaque case (une zone « cartouche » par case, `ndc_pdf/releve_textes.py`) ; le
  juge des textes de dessin signale un texte qui sort de la sienne de plus de 0,5 pt (« ÉCHELLE DE L'ÉLÉVATION » en
  sortait de 5,2 pt).
- **Les contrôles** : `tests/test_etiquettes.py` (la passe, la légende, la famille des vues des quatre modules : 0 refus, 0
  chevauchement, à l'écran et à l'échelle de la note) ; `tests/test_textes_dessins.py` (l'encre lue sur le PDF de chaque
  note du corpus, les cases, la plus petite taille de texte de dessin par genre de note).

## Lot du 23/12/2026 (lot DH, étape 5) : l'indice d'un symbole, les nombres calculés, la bande sans les taux

Décisions du bureau du 23/12/2026. Aucun calcul ne change ; chaque règle a son contrôle au juge des notes.

- **L'indice d'un symbole** : une note A3 écrit ses symboles en ligne (« Fv,Ed », « γM2 », « Leff ») ; aucun texte du moteur n'y
  arrive plus avec son tiret bas. Le joint par éclisses écrit « ntrous » (72 notes : « n_trous ») et le nomme à ses
  notations ; les soudures, « Mx » et « Leff » (`note_calcul.ecrire`). Les autres notes composent (`ndc_pdf/riche.auto`, qui
  compose aussi autour d'un symbole déjà composé).
- **Une petite valeur calculée garde trois chiffres utiles** (`acier.ecriture.decimales_utiles`) : le résultat d'une ligne de
  calcul (`acier.substitution.imprime` : au moins ses décimales, au moins trois chiffres utiles) et un terme trop petit pour
  quatre décimales (`substitution.decimales` : « 0,00686 », jamais « 0,0069 ») ; hors des lignes, la flèche de service
  (« 0,808 mm (L/3 714) »), les efforts des soudures et du garde-corps.
- **Les milliers à l'espace fine, dans les formules aussi** (S3 point 10) : « = 1 457 kN », « 2 065 718 mm³ », « 0,5 × 1 029/10³ »,
  « 22 000·((fck + 8)/10)^0,3 » — un nombre se lit de la même façon dans le tableau, la phrase et la formule d'une page (à la fin de
  l'étape 4 : 20 512 valeurs collées, dont 16 921 dans les notes d'assemblage). UNE source, `acier.ecriture.milliers`, appelée par les écrivains : le kit
  (`substitution.fmt`, qui groupe aussi une constante du gabarit), les barres (`barre/ecriture.nombre`), les saisies des
  assemblages (`ed_saisi.saisie`), les soudures et le garde-corps (`affichage`), le béton (`ndc_pdf/data.fn`). Les lecteurs d'un
  nombre imprimé la relisent (`substitution.nombre`, `barre/ecriture._lu`, l'évaluateur `tests/note_a3_evaluateur.py`). Aucune
  page de plus (119 notes comparées, 502 pages). Remplace « sans milliers » des étapes 3 et 4.
- **Une valeur calculée n'a jamais les décimales d'une saisie** : « espacement 75,7 mm », plus « 75,664 ». Le moment au centre
  des gorges garde son millième sur le croquis, comme sur la carte de l'écran (nommé au juge).
- **La bande 95–100 % est un taux** : sans les taux, un état dans la bande se dit et se colore « conforme » — le choix de
  profilé depuis le Traitement de l'étape 4 ; les trois autres modules ne l'ont jamais dite. Un cas CONSTRUIT dans la bande
  par module (cornière 96 %, soudures 96,4 %, assemblages 97 %, profilé 97 %), comparé au même élément vers 55 % : aucun
  mot de la bande, la même pastille (`tests/note_cas_outils.ecarts_bande`).
- **Le signe moins** : la règle unique de l'écran (`tests/outils_gardes/regle_signe.py`) lit aussi les notes ; l'étalon du
  kit en est exclu par son nom.

## Points propres au lot suivant

Toutes les notes acier sont au gabarit, sauf le flambement et le catalogue, qui tiennent sur une planche A4 (31/12/2026). Le
plancher, dont les répartiteurs sont en acier, y est aussi (01/01/2027).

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
- **Garde-corps et charges sur plancher** (convertis le 01/01/2027 : `GARDE_CORPS.md` § 18,
  `docs/plancher/CHARGES_PLANCHER.md` § 9) : leur document est celui des soudures (`document.des_cas` : la garde, le
  récapitulatif de plusieurs cas, la note de chacun) et leur bandeau celui de toutes (`cartouche.bandeau`) : les
  cornières, les profils et les soudures en avaient chacun une copie.
- **Soudures** (converties, NA4 4/7 : `docs/acier/SOUDURES.md` § 7) : `acier/soudures/developpement.py` écrit le
  développement (le groupe, le transport en G, la force par mm, les contraintes dans le plan de gorge, chaque
  vérification) ; la colonne grise est le croquis de l'écran (la scène commune, `croquis.peindre` à l'échelle libre),
  puis l'élévation d'une pièce posée ou la coupe de deux plats ; pas de plan. Un document : la garde, puis une note par
  cas (`note.generer_document`, que `api_web/note_cas.pdf` demande tel quel). Les taux par la règle de l'écran des
  soudures (le crochet `ecrire()` du kit). Grandeurs d'algorithme nommées : les inerties d'un groupe à arcs, un groupe
  en ligne (`groupe.flexion`), le torseur saisi en G, le repère (n, t, e) du cordon au point, la correspondance des
  efforts d'un profilé avec le repère du joint (NA4 7/7 : « Lot du 13/12/2026 » ci-dessus). Sous le croquis, le plan de
  gorge au point qui gouverne. Une disposition vérifiée va au récapitulatif avec son verdict ; une
  réserve ouverte à la conclusion seule ; « Taux maximal » ne dit pas « NON OK » pour des cordons « à vérifier ».
