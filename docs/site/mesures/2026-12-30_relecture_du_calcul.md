# Relecture du calcul : ce qui part, ce qui est relu, ce qui est corrigé — mesure du 30/12/2026

Suite de `2026-12-30_carte_du_calcul.md`, qui désignait ce qu'aucune suite n'exécute. Cette mesure dit ce qu'on en a fait
(plan : `../MIGRATION_ETAPE_7.md`, livraisons 7-B, 7-C et 7-E), sur le commit `29cc1f56`.

## A. Ce qui part : 64 unités

La carte listait les unités jamais exécutées d'après leur NOM : 62 « mortes » (aucun autre fichier ne les nomme) et 50
« nommées ». Avant de retirer, un index plus précis a relu chaque nom : il résout les imports relatifs (`from . import
formules`), suit les appels d'attribut et lit aussi les tests. Il a changé la liste dans les deux sens.

| | Dans la carte | Parties | Gardées |
|---|---:|---:|---:|
| Unités « mortes » (D.1) | 62 | 50 | 12 |
| Unités « nommées » (D.2) | 50 | 14 | 36 |
| **Total** | **112** | **64** | **48** |

Les 64 unités font 372 lignes non blanches (journal du retrait). Avec les imports devenus inutiles, 40 fichiers changent : 7
lignes ajoutées, 502 retirées (hors site construit).

| Module | Unités parties | Lignes non blanches |
|---|---:|---:|
| Soudures | 22 | 167 |
| Assemblages métalliques | 12 | 79 |
| Code commun (écran, note PDF, construction) | 10 | 31 |
| Garde-corps | 4 | 25 |
| Cornières | 3 | 10 |
| Générateur SAF | 3 | 9 |
| Dalles et prédalles | 2 | 10 |
| Charges sur plancher | 2 | 12 |
| Prix des grues | 2 | 5 |
| Poutres béton armé | 1 | 18 |
| Flambement | 1 | 2 |
| Choix de profilé | 1 | 2 |
| Taux d'armature | 1 | 2 |
| **Total** | **64** | **372** |

Les 14 « nommées » qui partent ne l'étaient que par un homonyme (une méthode du même nom sur un autre objet), par une
réexportation que personne ne lisait, ou par l'espion d'un test (`tests/test_note_poutre.py`, qui suit le retrait).

**Les 12 « mortes » gardées**, et pourquoi :

- `matrice` (`acier/boulonnerie.py`) : le fichier est protégé, on n'y change pas le code ; à trancher à l'audit.
- Les méthodes spéciales, que Python appelle lui-même : `AttrDict.__delattr__` (`acier/js.py`), `Bar.__init__`
  (`ndc_pdf/mathx.py`, créée par l'analyseur de formules), `Arc.__repr__` et `Segment.__repr__` (`rdm/geometrie_plane.py`).
- Les défauts de classes de base, que chaque classe fille remplace : `Dessinateur.peindre` (`acier/note_a3/dessins.py`),
  `Plancher.type` (`plancher/charges/modele.py`).
- Les fonctions d'interface, que l'aiguillage du site appelle par leur nom sur chaque module : `choisir_section` et
  `selecteur` (`api_web/fondation_grue.py`), `choisir_section` (`api_web/sol.py`).
- `Arc.direction` (`rdm/geometrie_plane.py`) : le pendant de `Segment.direction`, appelé sans savoir lequel des deux on
  tient.
- `textes` (`acier/assemblages/poutre_poutre/eclisses/formules.py`) : appelée par `eclisses/texte.py` dans une branche
  jamais prise. Le relevé par le nom ne voyait pas cet appel (import relatif) : c'est ce que le recoupement a rattrapé.

**Les 36 « nommées » gardées** — du code vivant les nomme, aucune suite ne les exécute :

- Des aides de mise en page des notes et des dessins, appelées depuis des branches jamais prises (19) : `_deux_lignes`,
  `Note.taux`, `Note.texte_libre`, `Note.taux_assemblage` (`plat_ame/note.py`) ; `Note.taux`, `Note.texte_libre`,
  `Note.taux_assemblage` (`doubles_cornieres/note.py`) ; `_couper`, `_Colonne.replier` (`acier/note_a3/tableau_calcul.py`) ;
  `_Decale.line` (`acier/note_a3/mise_en_page.py`) ; `blocs_moteur` (`acier/barre/developpement.py`) ; `_comb`
  (`bois/poutre/note.py`) ; `_scinder` (`ndc_pdf/riche.py`) ; `_bezier` (`ndc_pdf/svg.py`) ; `_chenilles`
  (`plancher/charges/symboles.py`) ; `_image`, `_carte_elements` (`api_web/dessin_saf.py`) ; `echelle`
  (`acier/soudures/croquis.py`) ; `_calcule` (`rdm/section_formes.py`, le texte d'un refus).
- Des défauts de classes de base (7) : `Dessinateur.boite`, `Dessinateur.fs`, `Dessinateur.plus_petit_texte` ; `Plancher.B`,
  `Plancher.elements`, `Plancher.EI_element`, `Plancher.g_perm`.
- Le rendu d'origine du kit des notes et son outil de démonstration (7) : `_lerp_col`, `_metal`, `_barre_acier`, `_hatch`
  (`ndc_pdf/section.py`) ; `build_all`, `_index`, `catalogue` (`ndc_pdf/build.py`).
- Des membres d'interface (2) : `CordonArc.u_B` (`acier/soudures/arc.py` : l'aile d'un cordon droit, que l'arc porte aussi ;
  aucune suite ne la lit sur un arc) ; `elements` (`api_web/soudures.py`).
- Une action de l'écran sans suite (1) : `annuler_demande` (`grues/prix/import_loueur.py`, retirer une demande de prix en
  cours).

Aucune de ces 36 unités ne porte une formule de résistance. Aucune n'a reçu de contrôle propre : elles vont à l'audit
d'après la migration, avec `ndc_pdf/build.py` et ses données de démonstration (`ndc_pdf/data.py`), environ 250 lignes
qu'aucune page ne charge.

## B. Ce qui est relu : les 414 branches « qui calculent »

La carte comptait 414 branches jamais prises portant au moins une instruction de calcul (824 lignes). Elles sont toutes
relues, dans l'ordre du plan : les assemblages d'abord, les prix des grues en dernier.

- **Assemblages (109 branches).** Aucun des six moteurs des assemblages de poutres, ni celui des éclisses, n'a une ligne de
  calcul jamais prise. Ce sont des variantes de dessin, des développements affichés, des bandeaux d'alerte des notes, des
  retouches du prédimensionnement et des gestions d'erreur ; les seules entrées de moteur sont des alertes du pied de
  poteau.
- **Soudures (76 branches).** Surtout des gestions d'erreur et des refus ; le calcul des contraintes (`mecanique.py`) n'y
  compte qu'une échelle de dessin et deux gestions d'erreur.
- **Prix des grues (42 branches).** Des gestions d'erreur, des variantes de lecture des classeurs, la tenue de l'historique,
  des textes.
- **Les autres modules (187 branches).** Des gestions d'erreur, des variantes d'affichage, et une poignée de vrais calculs.

Chaque vrai calcul que rien ne parcourait est relu contre sa norme et reçoit un contrôle dont la valeur attendue est refaite
À LA MAIN, jamais recopiée de ce que le code rend : `tests/test_audit3_branches.py`, 9 fonctions, 27 contrôles.

| Fonction de la suite | Ce qui n'était jamais parcouru | Référence | Valeurs faites à la main |
|---|---|---|---|
| `prs_ame_toute_comprimee` | `acier/barre/prs.py`, `module_efficace` : l'âme entièrement comprimée (ψ ≥ 0), et l'âme que le moment ne comprime pas | EN 1993-1-5, tableau 4.1 | ψ = 0,0193 ; k_σ = 7,668 ; ρ = 0,5815 ; b_eff = 342,3 mm ; W_eff = 1 714·10³ mm³ |
| `raidisseur_souple` | `acier/barre/raidisseurs.py`, `ecrire` : le raidisseur qui n'a pas l'inertie d'un appui de l'âme | EN 1993-1-5 § 9.3.3(3) | I_st,min = 0,75·h_w·t_w³ = 93 cm⁴ ; verdict « non conforme » et son alerte |
| `platine_sans_bras` | `acier/garde_corps/fixation.py`, `_flexion_platine` : les ancrages au nu du montant | statique | m ≤ 0 : σ_p = 0 ; témoin m = 20 mm : σ_p = 50 N/mm², t_p requis 4,61 mm |
| `montant_sans_inertie_et_travee_seule` | `acier/garde_corps/membres.py` : une seule travée ; une section sans inertie | statique | L/2 à chaque appui ; M = 10⁶ N·mm, flèche infinie |
| `joint_tourne_autour_de_z` | `acier/soudures/configurations.py`, `_tourner` : l'axe Z | règle de la main droite | à 30° : (2 ; 1 ; 5) → (1,2321 ; 1,8660 ; 5) |
| `arc_isole_raccourci` | `acier/soudures/arc.py`, `CordonArc.angles` : un arc isolé, sans retours | EN 1993-1-8 § 4.5.1(1) | rayon 100, quart de tour, a = 5 : l − 2·a = 147,08 mm |
| `deux_plats_moitie` | `acier/soudures/deux_plats.py`, `proposer_par_plat` hors cordons libres | une proposition | la moitié de chaque effort saisi |
| `sondage_rapport_de_frottement` | `sol/imports.py`, `parse_gef` : un fichier sans f_s, avec le rapport de frottement R_f | f_s = R_f·q_c | 150, 200, 120 et 100 kPa ; R_f = 0 : aucune valeur |
| `prix_lecture_des_nombres` | `grues/prix/valeurs.py`, `lire_nombre` : trois écritures d'un nombre | la règle du module | « 1,234.56 » = 1 234,56 ; « 1.234 » = 1 234 ; « 0.285 » = 0,285 |

Les deux largeurs efficaces jamais parcourues (`acier/barre/ec3_classe.py` et `acier/barre/prs.py`) sont conformes au
tableau 4.1. Celle du PRS est atteignable — l'axe neutre dans une semelle massive — et tenue ici ; celle des profilés du
commerce ne l'est pratiquement pas (il faudrait que le centre de gravité sorte de l'âme d'un profilé bisymétrique).

## C. Un défaut trouvé, corrigé

`grues/prix/valeurs.py`, `lire_nombre` lit un nombre écrit en texte : la case d'un fichier de loueur, une valeur de l'état.
Sa règle : un point suivi de trois chiffres est un séparateur de milliers, à la belge (« 1.234 » = 1 234), sauf derrière un
zéro (« 0.285 » = 0,285). Le signe comptait dans la partie entière : « -0 » n'était pas reconnu comme un zéro, et « -123 »
comptait quatre caractères.

| Écrit | Lu avant | Lu après |
|---|---:|---:|
| « -0.500 » | −500 | −0,5 |
| « +0.250 » | 250 | 0,25 |
| « -123.456 » | −123,456 | −123 456 |

Mesuré par le contrôle avant la correction (rouge, sur ces trois valeurs) et après (vert) ; il rougit si l'on retire la
correction. La règle elle-même ne change pas. Les réglages refusaient déjà un prix ou un taux négatif.

## D. Les en-têtes qui parlaient de l'ancien écran au présent

28 phrases de 13 fichiers disaient « l'écran Streamlit garde », « lit aussi », « un test les lie à l'écran » : l'écran est
retiré depuis le 27/12/2026. Elles passent au passé. Les « copies nommées » dont l'original est parti sont dites pour ce
qu'elles sont devenues, la source, et leur preuve pour ce qu'elle est, le gel (`tests/parite_gelee`). Aucun code ne change.

Elles ont été cherchées par un motif — l'ancien écran sujet d'un verbe au présent — parmi les 333 lignes de 118 fichiers qui
le nomment, hors tests et outils. Les autres lignes n'ont pas été relues une à une. `api_web/note_cas.py` et
`beton/position.py`, protégés, gardent leur phrase.

## E. La taille du code

Mesurée par `outils/taille_du_code.py` sur `29cc1f56` (le détail par module : `../TAILLE_DU_CODE.md`). Le site passe de
153 077 à 152 757 lignes de code (−320) ; hors tests, de 170 073 à 169 753 ; les tests, à part, de 151 246 à 151 424 (+178).

## F. Le contrôle

Les 295 suites jouées sur le commit du retrait seul (`ec21af7e`) : 295 vertes, 21 576 contrôles, aucun rouge (247 rejouées
en 5 061 s, 48 inchangées). La suite neuve : 27 contrôles sur 27.

Le contrôle complet d'avant mise en ligne, sur le commit `393ff872` (30/12/2026 ; 6 262 s pour les suites et les notes) :

- **Les suites** : 296 vertes sur 296, 21 603 contrôles (211 rejouées en 4 434 s, 85 inchangées).
- **Les gardes des notes** : la coupure des notes, 48 contrôles sur 48 (1 123 s, le corpus rendu) ; les neuf autres, 593
  contrôles verts et UN rouge, `tests/test_formats_lus.py` : « 3 à retirer ». **La suite SUIT** : trois lignes de son
  registre comptaient les formats de nombres de `libelle` (`acier/garde_corps/bibliotheque.py`) et de `phrase`
  (`acier/garde_corps/charges.py`), deux fonctions que le § A retire. Le registre les rend
  (`outils/registres_gardes.py --retirer formats_lus` : 3 retraits, 0 refus) et la suite repasse, 45 contrôles sur 45.
- **La comptabilité des contrôles** contre la version en ligne : 21 587 noms avant, 21 614 après, 0 perdu, 0 déplacé. Deux
  suites restent hors comparaison à ce passage : celle du registre, rouge ; `tests/test_reperes_ecrans.py`, verte, dont le
  témoin date d'avant le rendu des notes.
- **Les notes PDF** contre le corpus de la version en ligne : 3 328 notes des deux côtés, 3 300 identiques à l'octet. Les
  28 autres sont toutes des notes d'assemblages et ne diffèrent que par la date du jour qu'elles impriment (« 29/12/2026 »
  d'un côté, « 30/12/2026 » de l'autre : le corpus de référence avait été rendu la veille). La preuve : le relevé de
  chacune des 28 (ses textes et leurs places), la date remplacée, est identique à l'octet à celui d'en face.
- **Le navigateur** : 95 morceaux, 8 644 contrôles, les mêmes noms qu'à la référence une fois les chiffres normalisés
  (dates, durées, port du serveur). Au premier passage (quatre morceaux à la fois), 94 morceaux verts et UN rouge : sur la
  fiche « Boulons » de la bibliothèque acier, à la tablette, « M30 » mesuré hors du dessin (boulon précontraint M30,
  classe 10.9). Rejoué seul, le morceau est vert, 25 contrôles sur 25. **Ni la suite qui suit, ni un défaut trouvé** : ce
  que le moteur envoie pour cette fiche est identique à l'octet dans la version en ligne et dans celle-ci (six jeux de
  paramètres), et aucun fichier JavaScript ou CSS servi ne change, hors celui des versions. C'est la première instabilité
  de ce contrôle en quatre passages complets. Sa cause n'est pas établie ; elle va à l'audit.
- **Deux nombres bougent dans des noms de contrôles**, et aucun ne vient de la livraison. Le nombre de vues du dessin des
  soudures (11 et 14 ici, 13 et 15 à la référence) variait déjà d'un passage à l'autre avant elle : 11 le 28/12, 14 le
  29/12. La position de défilement de l'accueil (200 px ici, 191 px à la référence) vaut 200 px aussi sur la version en
  ligne, rejouée le même jour par le même contrôle ; et l'accueil, mesuré bloc par bloc (440 blocs à 1440 × 520), est
  identique dans les deux versions.

## G. Ce que cette mesure ne dit pas

- Une branche relue n'est pas une branche prouvée : seules les neuf familles du tableau ont un contrôle à la main. Les
  gestions d'erreur, les variantes d'affichage et les textes d'alerte sont lus, sans contrôle propre.
- La couverture est une couverture de LIGNES : les deux côtés d'une expression conditionnelle écrite sur une ligne ne se
  distinguent pas.
- Relevé au passage, pour l'audit : `acier/soudures/dessin.py` importe `numpy` sans s'en servir, et onze fichiers d'écran
  chargent ce canevas (un gain de démarrage possible) ; les deux largeurs efficaces de `ec3_classe.py` et de `prs.py` sont
  jumelles.
