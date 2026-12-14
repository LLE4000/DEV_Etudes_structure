# Notes de calcul A3 du module acier — le gabarit partagé et son mode d'emploi

Le gabarit des notes acier vit dans `acier/note_a3/` (un kit, une source ; il n'importe aucun module client,
`tests/test_note_a3.py` § 7 le vérifie). Les assemblages en sont le premier client, les huit types
(`acier/assemblages/note_a3*.py`). Le lot NA4 y a converti les **cornières**, le **choix de profilé** et les
**soudures** (le flambement n'a pas encore de note). Les décisions sont celles du 10/12/2026 et du 12/12/2026
(`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, « Lot du 12/12/2026 ») ; ce document dit comment s'en servir.

**En ligne** : 14/12/2026 : NA3, NA4 et NA5 en ligne (adf7d2e).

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
| `feuille.py` | le papier, les marges, les colonnes ; (NA5 2/4) `Ecriture` : la toile sur laquelle le kit écrit, chaque texte écrit, mesuré, replié ou raccourci avec les unités de l'A3 (`developpement.unites`) — la page de calcul, la garde, le récapitulatif |
| `page.py` | la description d'une page : `Page`, `Bloc` (un chapitre ; `verdict` faux : une vérification que le moteur donne en information, son taux en gris et « hors verdict » à la place de OK / NON OK — ou `mot`, le mot de l'écran : « bloqué », « non couvert », « hors domaine »), `Ligne`, `Sens`, `Tableau`, `Limites`, `Groupe`, `Vue` ; (NA5) `TableauCalcul` (`Colonne`, `Rangee`) et `Figure` (la carte des cornières, les contraintes dans la section du choix de profilé ; NA5 4/4 : `flottante`, un dessin qui peut suivre son chapitre) |
| `tableau_calcul.py` | (NA5) le TABLEAU DE CALCUL : une ligne par coupe, une colonne par grandeur, la FORMULE dans l'en-tête (trois bandes alignées : symbole, formule repliée à ses espaces si le tableau ne tiendrait pas, unité), les cases alignées à droite, le taux et le verdict de chaque ligne ; relevé `tableaux_imprimes` |
| `mise_en_page.py` | `ranger` / `NoteA3` : range et dessine une `Page` (pages de suite, resserrement, relevés pour les tests) ; une unité plus large que sa colonne (« kg/(mm·cm) », « N·mm/mm ») pousse le résultat à gauche, rien ne sort de la colonne (`_x_resultats`, NA4 4/7) ; (NA5) une `Figure` dans une colonne de calcul, à sa largeur, son texte à 7 pt (`dessins.tailler`), relevé `figures_posees` ; (NA5 4/4) un chapitre qui ne tient pas avec son dessin `flottante` mais tiendrait sans lui est posé entier sans le dessin, qui ouvre la colonne suivante sous sa légende « <titre> (§ n) » (`_sans_dessin`, `_figure_suite`) |
| `dessins.py` | la colonne du dessin (taille des vues, texte à 7 pt ; une vue qui n'atteint pas 7 pt garde son plus grand dessin lisible à `T_LISIBLE` = 6,2 pt) et le contrat `Dessinateur` |
| `composer.py` | lignes, limites, tableaux, numérotation, renvois, récapitulatif, casse d'un symbole, signe moins |
| `developpement.py` | le CONTRAT que remplit le moteur du client : `Developpement`, `Fin`, `Limite`, `SubFixe`, `SubLit`, `Taux`, `Texte`, `Directions`, `renvoi`, `colonnes` (un facteur d'unités « /1e5 », « *1e3 » d'un gabarit quitte la forme littérale et s'écrit « 10⁵ », « 10³ » dans les valeurs ; « pi**2 » s'écrit « π² »), `unite` et `unites` (LA règle des unités de l'A3, `UNITES_A3` : N/mm², et depuis le 13/12/2026 les moments en « kNm ») ; un `Taux` qui porte `ecrire()` s'écrit par la règle de SON écran (les soudures : `affichage.taux_texte`, deux décimales près de 100 %) |
| `conclusion.py` | la conclusion : `Conclusion(verdict, etat, reserves)` et son dessin |
| `taux.py`, `sans_taux.py` | le taux écrit (une décimale, règle de l'écran ; seuils : copie nommée liée par test) ; la note sans les taux |
| `cartouche.py`, `document.py` | le cartouche des planches et l'en-tête des pages de suite ; le papier, `doc_meta`, `ecrire`, la garde d'un document A3 (`garde`, sans légende) |
| `recapitulatif.py` | le récapitulatif d'un document (NA4 7/7) : une ligne par élément (ses colonnes, son taux, la pastille de son état), le détail et « dimensionnant : » dessous ; une source pour les quatre modules ; (NA5 2/4) la règle `pages` : aucun récapitulatif sous `MIN_ELEMENTS` = 2 éléments |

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
  `acier/corniere/methode.py` (hors des tests, elle seule l'importe ; `tests/test_audit_corniere.py` l'importe encore) ; `api_web/profil_mots.resume_ame`
  (que seule l'ancienne planche A4 des barres appelait ; `dessin_profil.volets_du_bloc` revit au lot NA5 2/4) ;
  (NA5 2/4) `api_web/note_profil_page.propres_ec3` et `MOT_MCR_*` : la note n'imprime plus ces sources (les limites et le
  chapitre du déversement les disent), `tests/test_audit_barres.py` (BSF-02) les lit encore. Depuis
  NA3 : la note A4 des huit types d'assemblages (`<type>/note.py`) et la branche A4 du rapport de projet.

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
   (NA5) » ci-dessous ; la flèche d'une barre est tranchée le 14/12/2026 : « Lot du 14/12/2026 (NA6) ») :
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
   - (NA6) le L de « (L/…) » dans la flèche d'une barre (à l'écran et au récapitulatif de la note) : le moteur rapporte la
     flèche à 2 × la longueur d'une console (bandeau « Console L = 3,00 m », ligne « 6,0 mm (L/998) » : 998 = 6 000/6,01)
     et, avec un débord, à la plus grande de la travée et de 2 × chaque débord, même quand la flèche est au bout du débord
     (6,00 m et un débord droit de 2,00 m : « 10,5 mm (L/574) … x = 8,00 m », rapporté à la travée ; 2 × le débord
     donnerait L/383). Aucune ligne ne dit quel L. Écrire « 2L/… » comme la bibliothèque (`docs/site/BIBLIOTHEQUE_AUTRES.md`,
     PBA-02), ou « L/… » avec sa base, que le moteur NOMME (la longueur, son origine, la zone du maximum) et que l'écran et
     la note écrivent ensemble ; la correction part du moteur (aucun calcul ne change dans le lot NA6) ;
   - (NA6) la mise en page resserrée (`AIR_SERRE`) que la ligne de la flèche déclenche sur trois barres imprimées
     « méthode ELS seule », d'une page avec les taux (la barre neuve : ses titres de chapitre se rapprochent des lignes qui
     les précèdent), et le récapitulatif coupé pour trois lignes d'une note sans les taux : garder, ou un resserrement
     gradué dans le kit (toutes les notes acier changeraient).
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
porte sa ligne ; la page « Récapitulatif des barres » ne change pas. Le L de « (L/…) » d'une console ou d'un débord reste
à trancher (liste du lot NA4, point 4).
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
page en resserrant les espaces (`AIR_SERRE`, règle du 12/12/2026). Une note sans les taux (HEB 260 S235, 5,50 m, N =
120 kN, Eurocode 3 seul) coupe son récapitulatif : trois lignes, la fin et la conclusion passent en colonne suivante sous
« Récapitulatif (suite) » (`RECAP_MIN`, la règle du kit). Ni le kit ni le moteur ne changent : les taux sont identiques au
bit près à adf7d2e ; les notes des cornières, des soudures et des assemblages aussi.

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
  en ligne (`groupe.flexion`), le torseur saisi en G, le repère (n, t, e) du cordon au point, la correspondance des
  efforts d'un profilé avec le repère du joint (NA4 7/7 : « Lot du 13/12/2026 » ci-dessus). Sous le croquis, le plan de
  gorge au point qui gouverne. Une disposition vérifiée va au récapitulatif avec son verdict ; une
  réserve ouverte à la conclusion seule ; « Taux maximal » ne dit pas « NON OK » pour des cordons « à vérifier ».
