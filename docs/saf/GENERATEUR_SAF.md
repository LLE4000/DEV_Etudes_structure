# Générateur SAF — premier outil : la fondation de grue

*Module du site « Générateur SAF » (page `generateur-saf`, clé `saf`), livré le 14/11/2026 : lots 1 (calcul et export)
et 2 (écran et note) du cahier des charges du bureau. Le lot 3 (automatisation SCIA : XML, ESA_XML, assemblage de la
note) attend les essais S2 à S7 dans SCIA, faits par le bureau. Le lot 4 (15/11/2026 : efforts, ferraillage, plan
ferraillé, coupes, bordereau) est décrit au § 8 ; le lot 5 (15/11/2026, cahier des charges version 4 : SIMPLIFICATION —
principe d'armatures avec le moteur Dalles, efforts SCIA recopiés, note refaite, ferraillage détaillé RETIRÉ) au § 10.
Là où le § 8 et le § 10 diffèrent, le § 10 fait foi.*

## 1. Ce que fait le module

Une dalle en béton armé sur sol élastique sous les quatre pieds d'une grue à tour. On dessine la dalle (rectangle ou
contour), on pose le châssis (celui de la bibliothèque des châssis de grue, ou saisi), on donne les jeux de réactions,
et l'écran dit **tout de suite** la contrainte de contact face à la limite, pour chaque raideur de sol k. On joue sur la
dalle, les appuis et les plots en direct ; « Proposer » cherche la plus petite dalle qui tient (un clic l'applique,
« Annuler » revient) ; « Exporter le SAF » rend LE fichier SAF (le classeur Excel que SCIA Engineer importe, écrit avec
le premier k coché « SCIA ») ; les efforts lus dans SCIA se recopient dans le bloc 3 ; « Imprimer la note » sort la note
PDF, les notes SCIA jointes à la fin.

Depuis le lot 5, le module est une **vérification complémentaire de SCIA, par un calcul indépendant** (décision 11) :
« SCIA donne le niveau, le module donne la forme » — les efforts SCIA saisis recalent le principe d'armatures.

## 2. Les fichiers

| Où | Quoi |
|---|---|
| `saf/classeur.py` | l'écriture d'un classeur .xlsx avec la bibliothèque standard seule (valeurs, nombres, dates, tableaux nommés) |
| `saf/fondation_grue/geometrie.py` | polygones, pieds, plaques d'appui, plots, bandes d'intégration, contour décalé |
| `saf/fondation_grue/positions.py` | les positions des charges « qui tournent » (rotations, miroirs, doublons retirés) et les cas nommés « j.x » |
| `saf/fondation_grue/plaque.py` | la plaque mince (Kirchhoff, élément ACM à 12 ddl) sur sol de Winkler + Pasternak, en compression seule |
| `saf/fondation_grue/verification.py` | la vérification rapide : tous les cas, plusieurs k ; la recherche de « Proposer » |
| `saf/fondation_grue/chassis.py` | le châssis d'un projet : lu dans la bibliothèque (jamais modifiée) ou saisi |
| `saf/fondation_grue/projet.py` | le projet : valeurs par défaut, relecture stricte, modèle (contour, plaques, plots, bandes, cas, contrôles) |
| `saf/fondation_grue/proposition.py` | « Proposer » : par épaisseur, la plus petite dalle sous la limite |
| `saf/fondation_grue/ecriture.py` | les feuilles du SAF d'un projet, la règle des Id ; `ndc_type.json` : le fichier SAF du bureau (textes neutralisés) |
| `saf/fondation_grue/efforts.py` | les efforts ELS lus dans les solutions (moments aux nœuds, bandes intégrées sur la largeur exacte, enveloppes, le cas et le k de chaque valeur — sans torsion depuis le lot 5) |
| `saf/fondation_grue/armatures.py` | lot 5 : le principe d'armatures (l'annexe A, `principe`), avec le moteur du module Dalles pour m_Rd, A_s(), la hauteur de béton et l'effort tranchant |
| `saf/fondation_grue/scia.py` | lot 5 : les efforts SCIA recopiés, r = SCIA ÷ module, l'échelle du principe, l'écart |
| `grues/chassis/` | la bibliothèque des châssis de grue : la base (`donnees/chassis_grues.json`, 21 châssis), son moteur de dessin d'origine (`src/chassis_dessin.js`) et son test (`tests/verifier_bibliotheque.js`), tels que livrés ; `acces.py` traduit en Python ses fonctions d'accès, sans changer un résultat |
| `api_web/saf.py` | le module : l'état, la saisie (`modifier`), le sélecteur des châssis, le résultat, l'export, le carnet |
| `api_web/saf_saisie.py` | la colonne de gauche (quatre blocs sans sous-titre : Dalle et sol, Grue et charges, Ferraillage, Options) |
| `api_web/saf_resultat.py` | la colonne de droite (ligne d'étapes, cartes SOL, ÉQUILIBRE, CONTRÔLES, Proposer, les deux boutons), la barre du centre et les fenêtres de détail |
| `api_web/saf_armatures.py` | lot 5 : la carte ARMATURES, sa fenêtre, le tableau des efforts SCIA et son aide — les PHRASES, une fois, pour l'écran et la note |
| `api_web/dessin_saf.py` | le plan à l'échelle, ses gestes, ses cotes, la carte (contrainte, tassement, armatures) |
| `api_web/dessin_armatures.py` | lot 5 : la couche « Armatures » du plan (zones rouges, renforts, repères, légende) |
| `api_web/dessin_efforts_saf.py` | lot 5 : les diagrammes enveloppes M(s), V(s) de la note, dessinés en points (7,5 pt imprimés) |
| `api_web/note_saf.py` | la note de calcul PDF (lot 5, § 10) |
| `site/web/js/plan.js` | les gestes du plan (glisser, tourner, cote à taper, sommets), au doigt comme à la souris |
| `site/web/js/carnet.js` | le carnet d'un module (les grues enregistrées), dans le navigateur |
| `site/web/css/modules/saf.css` | la feuille du module |

Le moteur n'utilise que la bibliothèque standard et numpy (pas de scipy : le navigateur ne l'a pas). Le calcul de
référence indépendant, avec scipy, est `tests/fondation_grue_ref.py` (l'annexe A du cahier des charges, avec les corrections
du second audit : § 14).

## 3. Le calcul

- **Plaque** : élément rectangle ACM (w, ∂w/∂x, ∂w/∂y), grille régulière (maille 0,20 m par défaut depuis le lot 4) ; un élément est
  gardé si son centre est dans le contour ; un plot coulé en place épaissit les éléments dont le centre est dedans.
- **Sol** : un ressort k × surface tributaire à chaque nœud, plus C2 (Pasternak, k/10 par défaut, décision 2) ; en
  **compression seule** — les nœuds qui se soulèvent sont libérés, et on recalcule jusqu'à stabilité. Dès qu'un nœud se
  soulève, σ est aussi calculé avec C2 = 0 (« σ sans C2 », § 14).
- **Résolution** : matrice bande résolue par blocs (LDLᵀ tridiagonale par blocs) et formule de Woodbury pour les nœuds
  libérés ; une dalle déjà factorisée est gardée en cache (déplacer la grue ne refactorise rien).
- **Charges** (ELS caractéristiques, comme les combinaisons du SAF) : poids propre γ·h, poids des plots, chaque réaction
  répartie sur sa surface d'appui — sous un plot (préfabriqué ou coulé), sur le carré de diffusion à 45° depuis une plaque
  de 0,50 × 0,50 m (0,50 + 2 × hauteur du plot, borné par le plot ; lot 5, § 10 — la règle du lot 4, « côté du carré de
  même aire que la surface d'appui », n'est plus celle du code : corrigé ici à l'audit du 28/11/2026) ; chaque charge est
  normalisée (sa somme vaut exactement la réaction).
- **Positions** : la grue tourne ; châssis carré : 4 rotations et 4 miroirs, rectangulaire : 2 et 2, doublons retirés.
  Les cas « 1.a, 2.a, 3.a, 1.b… » sont rangés comme dans le fichier du bureau.
- **À égalité** (deux positions que la symétrie rend égales, deux nœuds symétriques), c'est la PREMIÈRE qui gouverne
  (`verification.premier_max`, à 1e-9 près) : sur la dalle type, carrée sous un châssis carré centré, les huit positions
  du jeu 3 sont égales et le cas nommé est « 3.a ». Sans cette règle, le bruit de la virgule flottante choisissait
  « 3.f » en Python et « 3.g » dans le navigateur (trouvé par `tests/test_moteur_partage.py`).
- **Contrôles** : surfaces d'appui dans la dalle, distance au bord ≥ distance mini (une alerte, pas un refus), plots dans
  la dalle, séparés, couvrant leur surface d'appui, équilibre (réaction du sol = charges, à moins de 0,1 % — le seuil de
  l'écran et de la note, `saf_resultat.equilibre_ok` ; les écarts réels sont de l'ordre de 10⁻⁷).
- **Proposer** : pour chaque épaisseur (0,30 à 1,20 m par pas de 0,10 m par défaut), le plus petit agrandissement d, au
  pas de 5 cm, qui met σ max sous la limite pour TOUS les k cochés « SCIA » (borne cherchée en doublant, puis
  dichotomie) ; la ligne au plus petit volume de béton est mise en évidence ; un clic l'applique.

## 4. Le fichier SAF

Mêmes feuilles, même ordre, mêmes en-têtes et mêmes tableaux Excel nommés que le fichier SAF du bureau ; des valeurs
seulement (aucune formule), les nombres en cellules numériques, Created et Last update en cellules date (la date de la
page à 0 h : le moteur n'a pas d'horloge), les listes en texte séparé par « ; », les coordonnées arrondies au mm.
L'Id d'un objet du fichier du bureau (même feuille, même nom) est repris ; un objet nouveau reçoit un UUID v5 (espace de
noms `cd663d86-b1df-5f4f-b40e-3c708345d746`, nom « feuille/objet ») : le même objet a toujours le même Id, et le modèle
SCIA type reconnaît ses objets à la mise à jour. Une charge surfacique vaut R ÷ aire du polygone ÉCRIT (sommets arrondis
au mm), pour que la somme fasse exactement R. Depuis le lot 4 : UN seul fichier, « <Projet>.xlsx », écrit avec le
premier k coché « SCIA » (le bureau fait varier k dans SCIA ; la note rappelle les k à passer). Options : anneau D2
de 1, 2 ou 3 cm, arêtes internes sur les axes des bandes, combinaisons Nonlinear, platine ronde en carré de même aire
ou en 48 côtés.

## 5. L'écran

- **À gauche**, huit rubriques, une ouverte à la fois : Projet, Dalle (rectangle ou contour, épaisseur, béton), Sol
  (les valeurs de k, chacune cochée ou non « SCIA » ; « Reprendre » une note de « Rigidité du sol »), Grue (châssis de
  la bibliothèque ou saisi, appuis réels ou rectangle, plots, position, angle, distance mini, grues enregistrées),
  Réactions (des jeux P1 à P4, avec le schéma de numérotation), Bandes, Limite, et un panneau Options replié.
- **Au centre**, le plan à l'échelle, où l'on joue :
  - le châssis se **glisse** (accroches : centre et axes de la dalle, sommets et milieux des bords, grille de 5 cm,
    « plaque à la distance mini » d'un bord pour une dalle rectangulaire) ; l'étiquette dit e_x et e_y pendant le geste ;
  - il se **tourne** par sa poignée (accroches : 0°, 45°, 90°, et parallèle à chaque bord de la dalle) ;
  - une **cote se tape** : un clic sur L_x, L_y ou sur une cote de position pose un champ sur elle ;
  - un clic sur un **bord** le choisit comme repère : les cotes de position se mesurent depuis lui ;
  - les deux bords libres d'un rectangle se tirent pour l'agrandir ;
  - en **contour** : un clic dans le vide ajoute un sommet, un sommet se tire, deux appuis sur un bord y ajoutent un
    sommet, deux appuis sur un sommet le retirent ;
  - un clic sur le châssis ouvre la rubrique Grue, sur la dalle la rubrique Dalle ;
  - la **carte** : contrainte (vert → orange jusqu'à la limite, puis rouge), tassement, ou rien ; la position et le k
    affichés se choisissent au-dessus du plan, le plus défavorable par défaut.
- **À droite** : σ max en kg/cm² et en kPa face à la limite, le cas et le k qui gouvernent ; le tableau par k
  (k | σ max | tassement | décollé | case SCIA ; un clic sur un k l'affiche) ; σ moyen ; les contrôles ; les positions
  (liste repliée, un clic en affiche une) ; « Proposer » (barre de progression, « Arrêter ») ; le bouton unique
  « Exporter · n SAF + note », éteint avec sa raison écrite dessous quand l'export est impossible.

Mêmes fonctions aux trois formats (PC, tablette, téléphone) ; au doigt, chaque bouton fait 44 px au moins.

## 6. Ce qui sert aussi aux autres modules

- **Le carnet d'un module** (`CARNET = True` dans le module) : une liste qui vit dans le navigateur
  (`localStorage["stab.carnets.v1"]`, `js/carnet.js`) et part avec chaque requête ; le module la relit
  (`lire_carnet`) et la rend modifiée (`etat["carnet"]`) — ici, les grues enregistrées (châssis, appuis, plots,
  réactions ; 40 au plus), réutilisables d'un projet à l'autre. Le carnet n'est jamais dans la note.
- **Le plan qui se manipule** (`js/plan.js`) : le moteur écrit dans le dessin ce que chaque geste règle
  (`data-plan-glisser`, `data-plan-tourner`, `data-plan-cote`, `data-plan-clic`, `data-plan-sec`, `data-plan-bord`,
  `data-plan-fond`) ; au lâcher, la valeur part au moteur (« modifier »), qui la relit et redessine.
- `data-agir` (un bouton ou une case du résultat qui modifie la note), `data-suite` (une suite de lectures avec barre de
  progression), `data-reprendre` (choisir une note d'un autre module), le téléchargement d'un .zip
  (`commun.TYPES_BINAIRES`).
- **Le lien avec « Rigidité du sol »** (§ 9 du cahier des charges) : `sol.page_resultats(etat)` rend la page de
  résultats d'une note de sol ; « Reprendre » prend k bas et k haut de sa fondation ouverte (les valeurs distinctes,
  toutes cochées « SCIA ») et la note PDF joint cette page en annexe. Une note en mode abaque (sans k) est refusée, une
  note dont le k dépasse 500 MN/m³ (un plat de béton) aussi, avec la valeur et le nom de la note. Une note reprise avec une
  RÉSERVE — « À compléter » (profil trop court : k surestimé ; un sondage écarté ou incalculable) ou un ordre de grandeur
  (méthode « Théories ») — la dit sous « Repris de », dans la carte SOL et sur la page Sol de la note, et la fondation n'est
  jamais « Conforme » : au mieux « À vérifier » (audit du 28/11/2026, § 12).

## 7. Les tests

| Suite | Ce qu'elle prouve |
|---|---|
| `tests/fondation_grue_ref.py` | le calcul de référence de l'annexe A, corrigé par le second audit (§ 14) : sa sortie reste celle du cahier des charges, sauf les lignes « plots coulés en place » |
| `tests/test_saf_grue_moteur.py` | T1 à T13, le moteur face au calcul de référence cas par cas, la pureté (aucun scipy chargé), des mutations |
| `tests/test_saf_grue_export.py` | S1 (non-régression du fichier du bureau), S1b (plots), les règles d'écriture, les options, B1 à B5 côté moteur, la bibliothèque (Python face au moteur d'origine joué par node, sur les 21 châssis, et son propre test), des mutations |
| `tests/test_api_web_saf.py` | l'écran : la saisie et ses refus, la colonne de droite égale au moteur, le plan et ses gestes, B1 à B5 à l'écran, Proposer appliqué et Annuler, le lien sol, le carnet, S0 (le SAF à l'octet du moteur), U1 à U11, T18, les étapes, le collage, E1 à E4 à l'écran (lot 5), des mutations |
| `tests/test_saf_grue_efforts.py` | T14, T15, les règles des efforts (sans torsion), la parité avec le calcul de référence (11 cas), des mutations |
| `tests/test_saf_grue_armatures.py` | lot 5 : T19 (la sortie de l'annexe A, 8 cas), A1 à A4, E1 à E4 côté moteur, la parité avec `principe_armatures` (scipy), A2 (le sol jamais recalculé), la pureté, des mutations |
| `tests/test_saf_grue_note.py` | lot 5 : NC1 à NC8, A3 dans la note, la taille du texte des dessins, les données, des mutations |
| `tests/test_audit_saf_sol.py` | l'audit du 28/11/2026 (§ 12) : une section par constat corrigé, l'ancien et le nouveau résultat dans l'intitulé, sur un cas chiffré |
| `tests/test_audit2_saf.py` | le second audit (24/12/2026, § 14) : une section par constat — le recalcul à la main, l'état du constat avant et après, la relation générale balayée — et ses mutations (`--mutations`) |
| harnais, filtre « saf » | dans le vrai navigateur, aux trois formats : la page égale au moteur du dépôt après chaque pas, les gestes mesurés (souris et doigt), la carte peinte, Proposer, le SAF et la note téléchargés (les étapes cochées), les notes SCIA jointes, la carte Armatures, le collage d'Excel, Reprendre, les grues enregistrées, le contour, 44 px au doigt |

Les essais S2 à S7 se font dans SCIA, par le bureau ; leurs fichiers SAF sont produits par le module lui-même.

## 8. Lot 4 (15/11/2026) : efforts, ferraillage, plans

- **L'écran** (comme le module « Poutres béton armé ») : à gauche quatre blocs (Dalle et sol, Grue et charges, Armatures,
  Options) ; au centre une ligne — les onglets Plan, Ferraillage, Coupes ; la carte (Contrainte, Tassement, Moments, Sans
  carte), le cas et le k, « Enveloppe » en tête ; à droite des cartes sobres (SOL, CONTRÔLES, DALLE, BX1 à BY2, PLOTS), la
  ligne « Non vérifiés », le pied « Méthode du bureau · moteur poutre ». Dégradé « turbo » de 0 au maximum, la limite en
  trait noir sur la légende et en ligne noire sur le plan ; l'unité des contraintes de sol (kg/cm² par défaut) partout.
- **Les efforts** (`efforts.py`) se LISENT dans les solutions de la contrainte de contact (aucun calcul de plus) : moments
  aux coins moyennés aux nœuds, V au centre moyenné ; M(s) et V(s) intégrés sur la largeur EXACTE de chaque bande (bords
  interpolés, pas maille / 4), en enveloppe des cas et des k cochés ; V à d du nu des zones chargées (surface d'appui,
  carré de diffusion, plot coulé ; platine tournée, effort près d'un bord : § 14), d étant celui du moteur poutre ; moments de calcul m ± |mxy| au centre des éléments ;
  zones de renfort prolongées jusqu'au bord quand la lisière restante est plus étroite qu'une bande.
- **Le ferraillage** (`ferraillage.py`) appelle `beton.poutre.moteur.verifier` sans le modifier (une bande = une poutre
  b × h, h + plot au droit d'un plot coulé en face inférieure ; le treillis et les renforts locaux par mètre). Treillis
  Ø10/Ø12 e = 10/15 cm par face, le plus léger au total (treillis + renforts locaux + renforts de bandes) ou imposé ;
  renforts Ø12/16/20, le plus léger qui couvre ; renforts locaux là où le treillis ne suffit pas (rectangles allongés d'un
  recouvrement) ; C verticaux d'effort tranchant quand le moteur en demande ; U de fermeture ; cage des plots coulés ;
  bordereau (T, R, L, U, C, V), béton et ratio. Le poinçonnement : non vérifié (le logiciel n'en a pas selon la méthode
  du bureau) ; les brins verticaux sous le pied : « à dimensionner » ; l'arrachement : refusé à la saisie.
- **Choix faits seul, à revoir avec le bureau** : la face opposée la plus défavorable (Ø20) pour le terme « 0,25·A_s,req
  opposé » ; un renfort dans le plan des barres de sa direction, entre les barres du treillis (un tous les m
  intervalles, ou deux par intervalle si l'espacement libre du moteur poutre le permet) ; le lit d'une direction pris au
  centre de sa plus grosse barre (≤ 4 mm côté sécurité) ; les C d'effort tranchant à retours de 10 Ø ; recouvrement 50 Ø
  (le logiciel n'a pas de règle).
- **Plans** (`dessin_ferraillage.py`) : le plan ferraillé (treillis, renforts de bandes hachurés, renforts locaux, U,
  cages, repères des coupes ; fond « taux de travail du treillis seul » avec sa ligne noire à 100 %) et les coupes A-A
  (BX1) et B-B (BY1), à l'échelle, avec les repères du bordereau. La note PDF y ajoute quatre planches : Efforts
  (diagrammes M(s), V(s)), Ferraillage, Coupes, Bordereau.
- **Défaut trouvé par le harnais navigateur** : la vue gardait un k que la liste du sol n'avait plus (« Reprendre »
  pendant que k = 30 était affiché) — plus aucune carte ne se peignait. `projet.lire` rend désormais la vue à
  l'enveloppe ; `tests/test_api_web_saf.py` le tient (le contrôle rougit sans la correction).
- **Relecture adverse du lot 4 (15/11/2026)** — 15 constats, tous confirmés par un second relecteur chargé de les
  réfuter, regroupés en 10 défauts, tous corrigés et figés (« relecture 1 » à « relecture 13 » dans
  `test_saf_grue_ferraillage.py`, `test_api_web_saf.py`, `test_saf_grue_plans.py`, chacun avec sa mutation) :
  1. *(non conservatif)* dans la zone d'une bande, la direction PERPENDICULAIRE n'était contrôlée nulle part (une BX ne
     pose que des barres en x) : jusqu'à 180 % de travail affiché « Conforme ». Le contrôle des treillis et la hauteur
     de la zone courante se font désormais direction par direction (`zone_x`, `zone_y`) ; la « zone courante » des
     efforts reste celle de l'annexe A (hors de toutes les zones : les valeurs T14 du cahier). Dalle type : plus de
     renforts locaux, bordereau 2 702 kg au lieu de 2 628, hauteur de la zone courante 74 %.
  2. *(non conservatif)* les C d'effort tranchant s'arrêtaient à d du bord de la zone chargée, là où |V| est le plus
     fort (h = 0,35 m : 36 C posés pour 72 demandés). V à d fixe le CONTRÔLE ; les C vont partout où |V(s)| dépasse ce
     que la dalle reprend sans armatures, jusqu'au bord de la zone chargée.
  3. le treillis automatique retenait un candidat dont les renforts sont impossibles (ils « pesaient » 0 kg) : il
     choisit désormais le plus léger de ceux qui CONVIENNENT.
  4. τ en bande IV (le moteur poutre demande barres inclinées ET étriers) s'affichait « Conforme » : la bande est
     « à vérifier », la ligne « Barres inclinées » et « Non vérifiés » le disent.
  5. V à d illisible (aucune abscisse à d des zones chargées, plots coulés proches) valait 0 et passait pour conforme :
     il est « non vérifié ».
  6. le résumé de la note et les pastilles des planches ne disaient que le SOL : ils disent le plus défavorable du sol
     et du ferraillage (« À vérifier » pour une bande que le module ne peut pas conclure).
  7. la planche Ferraillage ne dessinait pas ses verdicts ; ils disent désormais « Contrôles du moteur poutre
     conformes » (jamais « Ferraillage conforme ») et, avec des plots coulés, « Plots : non vérifié — brins verticaux
     sous le pied à dimensionner ».
  8. « ≤ » était écrit même quand la vérification échoue : le signe suit le taux, écran et note (une seule source,
     `saf_ferraillage.signe`, `face_bande`, `ligne_tranchant`, `hauteur`).
  9. un renfort de bande impossible : l'écran inventait 999 %, la note écrivait « treillis seul » à 526 % — les deux
     disent « renfort impossible : augmenter h » avec le vrai taux.
  10. les coupes dessinaient le renfort de bande empilé sur le treillis (≈ 1,1 cm de d perdu sur chantier) : il est au
     niveau du lit CALCULÉ.
- **Choix faits seul, à revoir avec le bureau (relecture)** : aucun C sous la zone chargée elle-même (le pied, le plot
  coulé) — les brins sous le pied relèvent du poinçonnement, non vérifié ; une bande en τ bande IV n'est ni conforme ni
  non conforme mais « à vérifier ».
- **Barre du centre** : les menus se partagent la place à parts égales ; un choix qui ne tient pas prend son libellé
  court (σ, w, M, « Env. cas », « Env. k »…, `js/plan.js`, `data-courts`) ; si même le court ne tient pas (toile très
  étroite : petit portable 1 280 px avec trois menus), la barre passe exceptionnellement sur deux lignes plutôt que de
  couper un mot. Tablette 1 024 px : une ligne, libellés entiers. Le zoom de la toile est posé au bord de la partie VUE
  du dessin (il tombait sous la colonne des résultats au PC) et existe au téléphone (il y était caché).

## 9. Points signalés au bureau (14/11/2026)

1. **Le module « Bibliothèque des châssis de grue » n'existe pas encore comme écran du site** : la base, son moteur de
   dessin et son test ont été livrés ; le Générateur SAF lit la base par `grues/chassis/acces.py`, dont la parité avec
   le moteur d'origine est testée sur les 21 châssis. Le choix du châssis se fait dans le sélecteur du module.
2. Le fichier SAF du bureau est versionné **sans ses textes de projet** (`ndc_type.json` : le dépôt est public) ; les
   Id, feuilles, en-têtes et lignes fixes sont ceux du fichier.
3. « Reprendre » prend les k de la fondation **ouverte** de la note de sol choisie ; le module « Rigidité du sol »
   n'ayant pas de note PDF, l'annexe est sa page de résultats, mise en page par le module.
4. L'accroche « plaque à la distance mini » n'existe que pour une dalle rectangulaire ; la rotation s'accroche
   parallèlement à **chaque** bord (pas seulement au bord choisi comme repère).
5. La charge d'une surface d'appui dans le SAF vaut R ÷ aire du polygone écrit au mm : q diffère de −R ÷ 0,25 de moins
   de 0,5 % (B5).
6. **Durées mesurées** (navigateur sans écran, machine de travail) : déplacer la grue → résultat en ≈ 0,22 s ; changer
   la dalle → ≈ 0,45 à 0,6 s (cinq k à refactoriser) : au-dessus de la cible de 0,3 s pour ce geste-là ; « Proposer »
   aux valeurs par défaut (dix épaisseurs, trois k cochés, trois jeux) → ≈ 34 s, sous sa barre de progression
   (« Arrêter » l'interrompt) ; l'export en un clic → moins d'une seconde.
7. Les grues enregistrées vivent dans **ce navigateur** (comme le gabarit du bureau) : elles ne passent pas d'un
   appareil à l'autre.

8. **« Proposer » ne regarde que le SOL** (lot 1) : la dalle qu'il propose peut ne pas tenir en ferraillage — dalle type,
   la meilleure ligne (h = 0,30 m, 11,00 × 11,00 m) tient pour le sol (48,7 ≤ 49,0 kPa) mais la hauteur du ferraillage
   est à 126 %. Depuis la relecture du lot 4, le résumé de la note le dit (« Non conforme · ferraillage 126 % »). Faire
   entrer le ferraillage dans « Proposer » est une décision du bureau (à trancher).

## 10. Lot 5 (15/11/2026) : simplification — cahier des charges version 4

Le cahier des charges version 4 est le seul du lot 5 (il remplace les versions 1 à 3). La référence est son annexe A
(`tests/fondation_grue_ref.py`, remplacé tel quel ; sa sortie est celle du cahier, seules les durées changent).

- **Retiré** (§ 2) : le treillis automatique, la torsion, les C d'effort tranchant, les cages des plots, les
  recouvrements et la longueur maxi des barres, le bordereau, les onglets Ferraillage et Coupes, le plan ferraillé
  détaillé et les coupes, les sous-titres des blocs de gauche ; les fichiers `ferraillage.py`, `saf_ferraillage.py`,
  `dessin_ferraillage.py`, `note_saf_ferraillage.py` et leurs suites (R1 à R8, D1 à D3, T17).
- **L'écran** : la ligne d'étapes (Données · Vérification · SAF · Efforts SCIA · Note, cochées au bon moment : une étape
  faite se décoche quand les données qu'elle porte changent) ; quatre blocs sans sous-titre ; au centre la carte
  (Contrainte, Tassement, Armatures avec « Bas · Haut », Sans carte), le cas, le k ; à droite les cartes SOL, ÉQUILIBRE
  (résultante du sol = grue + dalle + plots, en kN), CONTRÔLES, ARMATURES, la ligne « Non vérifiés », Proposer (un clic
  applique, « Annuler »), « Exporter le SAF », « Imprimer la note », « Joindre les notes SCIA ». Un tableau copié d'Excel
  se colle dans les réactions (un jeu par ligne).
- **Plots** (§ 6) : la charge d'un pied sur un plot (préfabriqué ou coulé) est répartie sur le carré de diffusion à 45°
  depuis une plaque de 0,50 × 0,50 m (0,50 + 2 × hauteur, borné par le plot), centré sur le pied ; un plot coulé garde
  sa raideur (régions PL du SAF inchangées).
- **Le principe d'armatures** (§ 7, `armatures.py`) : l'ingénieur CHOISIT les treillis (Ø12 e 15 par défaut) ; le
  moteur du module Dalles (`beton/dalle/moteur.verifier`, sans le modifier) dit ce que chaque treillis reprend
  (m_Rd = A_s ÷ A_s,req(1 kNm/m), A_s,req étant linéaire) ; les renforts des bandes (sur toute la largeur de la bande)
  et les zones rouges / renforts locaux sont ceux de l'annexe A (T19) ; n = ⌈(A_s(m_dim) − A_s du treillis) × largeur ÷
  aire d'une barre⌉ avec A_s() du moteur ; la hauteur de béton (d_min ≤ d) et l'effort tranchant (τ ≤ τ_adm,I) par le
  moteur Dalles — les deux seuls cas, avec le sol, où le module dit d'épaissir.
- **Les efforts SCIA** (§ 8, `scia.py`) : six valeurs (trois quand tout est symétrique, case « x = y »), la valeur du
  module en gris dans le champ ; r = SCIA ÷ module multiplie les moments du module (le principe est refait) ; V SCIA va
  directement au moteur ; σ max : comparaison seule ; écart hors de 0,85 à 1,15 : pastille orange ; un champ vide reste
  vide (r = 1).
- **La note** (§ 10, `note_saf.py`) : garde en deux parties (la vérification complémentaire, une seule pastille ;
  l'annexe Note SCIA, jointe ou à joindre) ; la page Données, seule avec la bande grise ; puis les chapitres en flux à
  deux colonnes (un chapitre court partage la page avec le suivant ; l'en-tête de chaque page nomme ses chapitres) :
  Charges et combinaisons (lues dans les feuilles du SAF : LC1, R et q des lignes FF, surfaces, combinaisons, sol pour
  SCIA), Sol (tous les cas pour chaque k coché), Efforts (diagrammes M(s), V(s) en grand, le treillis en tirets, les
  cartes des moments avec la ligne à m_Rd), Principe d'armatures (deux plans, le tableau des renforts, les contrôles du
  moteur Dalles, « Principe d'armatures, pas un plan d'exécution. »), Comparaison avec SCIA, l'annexe sol. Le texte des
  dessins fait 7 pt au moins imprimé (le dessin est grossi jusqu'à ce que ce soit vrai). Les notes SCIA jointes vont à la
  fin du PDF (`pdf_reunion.reunir`) ; un PDF illisible n'empêche pas la note, l'écran le dit.
  *(Révision du 31/12/2026)* le volume de béton se lit dans « Dalle et sol », avec son calcul (celui des plots coulés en
  place à part, puis le total) : seul dans son bloc, il ouvrait une page de suite presque vide.
  *(Révision du 01/01/2027)* sur la page Données, les entraxes, la position du centre et l'angle se lisent une seule fois,
  sous le plan coté (la colonne des données les répétait) ; l'identifiant interne du châssis n'est plus imprimé. La place
  rendue va aux titres, qui étaient collés au bloc du dessus (14,5 pt ; 19 désormais). Les bandes et leur tableau ne se
  coupent plus entre deux pages ; une phrase ne touche plus l'en-tête du tableau qu'elle annonce.

**Points signalés (choix faits seul, cahier « prends la solution la plus simple qui respecte le document »)**

1. L'écran du module est celui du site (établi compact), pas un écran Streamlit : l'audit du § 3 a été fait sur lui.
2. V à d se lit à d = h − 6 cm du nu des zones chargées (l'annexe A ; le nu d'une platine à 45° : § 14) ; le moteur Dalles, lui, calcule d = 43 cm (Ø12, enrobage
   5 cm) pour la flexion : les deux valeurs coexistent, chacune là où le cahier la met.
3. Les champs γs, jeu et arrondi (options du moteur poutre) sont retirés : le moteur Dalles prend ses valeurs par défaut
   (γs = 1,5 ; jeu 1 cm ; arrondi 0,5 cm). h est passé au moteur arrondi au cm inférieur (d plus petit : côté sécurité).
4. Le moteur Dalles ne connaît ni C45/55, ni C50/60, ni h > 1,00 m : les armatures y sont « non vérifiées » (à
   vérifier, jamais conformes).
5. Le moteur Dalles n'a pas de règle d'ancrage : 50 Ø par défaut (Options) ; ni d'espacement mini : celui du moteur
   Poutres (EC2 8.2(2)).
6. Le Ø des renforts (« Auto ») est choisi face par face et direction par direction : le plus léger de Ø12, Ø16, Ø20 (à
   poids égal le plus gros ; un espacement trop serré en dernier). Châssis tourné : une bande prend le m_Rd le plus
   faible des deux directions de sa face.
7. La carte Armatures montre toujours l'enveloppe (le principe) : « Bas · Haut » remplace les listes cas et k.
8. Positions symétriques à égalité : le premier cas dans l'ordre de l'annexe (jeu, puis lettre) donne la valeur ; la
   parité avec la référence accepte un cas symétrique de même valeur.
9. Partagés avec les autres modules : le type MIME .xlsx (`commun.TYPES_BINAIRES`), trois crochets JavaScript
   génériques de l'établi (`data-coller`, `data-apres`, `data-joindre`) et `etabli_compact.etapes` (la ligne d'étapes).
10. La note : les grands tableaux tiennent dans une colonne (en-têtes courts R1, q1…) plutôt que sur toute la page ;
    sur les plans du principe, les renforts locaux sont en contour (tirets), sans barres ni repère — le tableau des
    renforts les dit — pour rester lisibles imprimés.

**Relecture indépendante (15/11/2026) : ce qu'elle a trouvé et ce qui a été corrigé** — cinq relecteurs, chaque défaut
contre-vérifié par un second ; chaque correction est figée par un contrôle qui rougit sans elle (une mutation le prouve).

- *Non conservatif* : (1) châssis à 90° : le sens d'une bande se tirait de son NOM — les barres en x n'étaient plus
  contrôlées au point dans les bandes BX devenues verticales ; le sens vient maintenant de la direction de la bande
  (`armatures.axe_bande`, l'axe le plus proche ; à 45° tout juste, celui du nom comme l'annexe A — à moins de 45°, rien ne
  change par rapport à l'annexe) ; l'échelle SCIA du bas suit le nom (r des bandes BX pour BX), celle du haut et celle de
  la carte au point suivent le sens des barres (`echelle_carte`). (2) A_s,min est lu au cm SUPÉRIEUR de h (d reste au cm
  inférieur) : 0,509 m donnait un treillis « au-dessus du minimum » à tort. (3) r = |SCIA| ÷ |module| : un moment tapé
  avec le signe opposé effaçait les renforts de la face ; c'est maintenant une alerte. (4) « x = y » n'est cochée d'office
  que si les appuis, les plots et les ressorts du sol sont symétriques par l'échange x ↔ y. (5) Les valeurs SCIA sont liées
  au modèle pour lequel elles ont été tapées (`scia.signature`, gardée dans `scia.base`) : les données changent, elles ne
  servent plus (« à ressaisir »), l'étape 4 se décoche, retaper une valeur efface les autres. (6) Le collage Excel est tout
  ou rien (plus de lignes que de jeux, case vide : refusé avec la raison).
- *Faux / écarts au cahier* : σ max SCIA en écart compte dans les alertes et dans « saisi » ; la note ne plante plus sur
  une valeur SCIA sans valeur du module (« SCIA seul ») ; les valeurs écrites sous les cartes des moments sont × le rapport
  SCIA ; le carré de diffusion d'un châssis tourné donne ses côtés ; le chapitre Efforts reste hors du moteur Dalles (sans
  trait m_Rd) ; la page Données tient en une colonne large ; un titre part avec son premier diagramme ; « Tous les cas » :
  trois k par tableau ; plus aucun texte sur un autre dans la note (repères x et y décalés le long des barres, liseré blanc
  des diagrammes, valeur pointée et plot dans la marge des cartes imprimées, distances plaque–bord seulement sur la page
  Données) ; l'étape « SAF » ne se décoche plus quand on change un treillis ; la carte ARMATURES dit l'acier demandé, le U
  de fermeture (le treillis le plus FORT, A_s au mètre) et « Ferraillage du plot : à prévoir (non dimensionné) » ; « Non
  vérifiés » garde le poinçonnement et les plots hors du moteur Dalles ; l'aide « Dans SCIA » donne la limite de chaque
  carte et de chaque face ; les alertes SCIA (§ 8.2) sont écrites à l'écran ; un renfort local est coupé par le contour réel
  (sur les lignes de ses barres) — l'annexe A a le même défaut, son principe reste celui de l'annexe, la coupe se fait dans
  `armatures.calculer` (`dans_dalle`).
- *Tests renforcés* : T11 à « 0,0000 % » (5·10⁻⁷, au lieu de 0,01 %), A3 (largeur lue sur le rectangle, barres liées à
  leur repère), NC6 (la ligne M−), U8 (la barre du centre sur une ligne à la tablette, harnais).

## 11. Lot 6 (15/11/2026) : le calcul des bandes

Demande du propriétaire : « une note de calcul au droit des bandes, aux appuis », avec ce que le treillis ne couvre pas et
les renforts inférieurs et supérieurs. Le principe d'armatures (§ 10) calculait déjà les renforts ; le lot 6 les ÉCRIT.

- **La section de calcul de chaque bande** (`saf/fondation_grue/sections.py`) : le moteur du module Dalles
  (`beton/dalle/moteur.verifier`, sans le modifier) calcule la bande comme UNE section b × h (b = 50 ou 100 cm, ou la largeur
  de béton d'une bande qui déborde de la dalle : § 14 ; h au cm inférieur), avec ce que le principe y pose : le treillis de chaque face et le renfort qui gouverne (« n barres » dans la
  bande, à l'axe du treillis de sa direction) ; ses moments M⁺ (celui du renfort, le plus fort de son tronçon) et M⁻ (le
  plus fort de la bande, ou celui de son renfort) pris ENSEMBLE — ils ne sont pas au même endroit de la bande : côté
  sécurité —, V à d. Ses vérifications : la hauteur, les deux faces de la direction de la bande, τ.
- **Elle redit le principe** (test L6-2, six dalles) : l'acier demandé est A_s,néc du renfort × b, l'acier posé
  (treillis + n barres) × b, le même τ ; h non entier (0,505 m) : A_s,min au cm supérieur, comme le principe (L6-5).
- **Elle le contrôle** : le principe dimensionne chaque face SEULE ; le moteur Dalles applique toute sa méthode, dont le
  minimum 0,25·A_s,req de la face opposée et le maximum 0,04·b·h. Une face qu'il dit non conforme pour une raison que le
  principe ne voit pas est une alerte ROUGE (« Bande BY1, armature supérieure Y : sous le minimum 0,25·A_s,req de la face
  opposée (moteur Dalles) — renforcer ou épaissir ») ; la hauteur, τ et le minimum de la dalle, déjà dits par le principe,
  ne sont pas redits. *Défaut non conservatif trouvé ainsi* : dalle 10,70 × 0,50, réactions × 2,05 — la hauteur tient
  (99 %) mais le haut des bandes BY est sous le minimum de la face opposée ; le principe seul le disait conforme en flexion
  (L6-4). Sur la dalle de contrôle, rien ne change.
- **La couverture de M(s)** (`dessin_efforts_saf.couverture`) : M⁺ et M⁻ de la bande, et ce que reprennent ses armatures —
  le treillis, puis sur chaque renfort treillis + renfort (m_Rd = A_s posée ÷ A_s,req(1 kN·m/m), le moteur Dalles étant
  linéaire), atteint en rampe sur l'ancrage de chaque extrémité (au bord de la dalle : tout de suite). La courbe des moments
  reste partout dessous (L6-2, six dalles). Dans la zone grise d'un plot coulé, M n'est pas comparé : le plot est hors du
  principe, son ferraillage est à prévoir (la légende le dit).
- **L'écran** : une fenêtre de calcul par direction (« bd-x », « bd-y ») — les lignes Flexion, Hauteur et Effort tranchant
  de la carte ARMATURES l'ouvrent : les hypothèses du module Dalles, le tableau de ses vérifications, la légende et le
  diagramme de couverture, puis le détail de chaque vérification ; deux bandes pareilles (« BX1 = BX2 ») une fois, la plus
  chargée ; différentes (la grue décalée), chacune. Les formules sont celles du module Dalles (`api_web/dalle._formule`),
  une seule écriture (`api_web/saf_bandes.py`).
- **La note** : le chapitre « Calcul des bandes », après le principe d'armatures — un bloc par section écrite, ses efforts,
  ses armatures, le diagramme de couverture, chaque vérification avec ses formules et son verdict.
- **Point signalé au bureau** : la hauteur s'écrit de deux façons équivalentes — le principe (cahier § 7.2) :
  d_min = h_u,min ≤ d = h − y_G, taux d_min ÷ d (68 % sur la dalle de contrôle) ; la section du module Dalles :
  h_min = h_u,min + y_G ≤ h, taux h_min ÷ h (72 %). Le verdict est le même ; la fenêtre et la note le disent. Le décalage
  de la courbe des moments (a_l, EC2 9.2.1.3) n'est pas appliqué au principe (l'annexe A ne le fait pas) : il reste dans
  les « Non vérifiés » (les ancrages).

## 12. Audit du 28/11/2026

Un audit indépendant (formules et essais), chaque constat revu par un vérificateur adverse, les graves par un second. Ce qui
est corrigé est figé par `tests/test_audit_saf_sol.py` : une section par identifiant, l'ancien et le nouveau résultat dans
l'intitulé du contrôle, sur un cas chiffré. Chaque correction a été retirée une à une sur une copie (36 mutations) : la
section de son test rougit à chaque fois. Le module « Rigidité du sol » a sa part dans `docs/sol/RIGIDITE_SOL_MOTEUR.md` § 8.

**Corrigé — les défauts non conservatifs d'abord**

- **SAFSOL-01 — maille grossière.** Le champ « Maille » accepte 0,10 à 0,50 m ; au-delà de 0,20 m (la maille des efforts du
  lot 4), M et V à d sont sous-estimés jusqu'à 9 à 17 % sans un mot (dalle type, BX1 : V à d 94,0 kN à 0,20 m, 86,1 kN à
  0,25 m, 78,5 kN à 0,50 m ; M+ 60,4 au lieu de 70,0 kN·m à 0,40 m), le sol restant juste à 1 % près. Désormais
  (`projet.MAILLE_EFFORTS_MAX`, `armatures.calculer`) : une maille plus grossière met les armatures « à vérifier » avec la
  raison (« Maille de 0,40 m, plus grossière que 0,20 m : M et V à d peuvent être sous-estimés… »), et l'aide du champ le
  dit. Effet mesuré : réactions × 1,2, limite 2,0 kg/cm², maille 0,25 m — « Conforme, attention 98 % » avant, « À vérifier »
  après (à 0,20 m : « Non conforme 107 % », τ > τ_adm, inchangé). La plage des mailles n'est pas réduite : une note d'avant
  le lot 4, enregistrée à 0,25 m, s'ouvre et reçoit l'alerte.
- **SAF-E01 — écart module / SCIA.** « SCIA donne le niveau » (§ 10) reste la règle ; mais un écart que le module DÉTECTE
  (r hors de 0,85 à 1,15, un signe opposé, σ max SCIA en écart) laissait la note « Conforme » : V à d SCIA tapé 9,4 kN
  (module 94,0 kN) donnait τ = 0,05 N/mm², « Conforme 61 % ». Désormais l'écart est une alerte « à vérifier » des
  armatures (`armatures.ALERTE_SCIA`) : la carte ARMATURES, le résumé, la garde et les en-têtes de la note disent « À
  vérifier ». r = 0,86 : rien ne change ; r = 0,84 : « À vérifier ».
- **SAF-E10 / SAFSOL-02 — « Reprendre » une note de sol avec réserve.** La note de sol au profil de 6 m (« À compléter »,
  k = 7,51 MN/m³ au lieu de 5,61 pour le profil complet, +34 %) était reprise sans un mot : « Repris de … » seulement, résumé
  « Conforme 88 % » ; la réserve n'était que dans l'annexe du PDF. Désormais `sol.page_resultats` rend `niveau`, `statut`,
  `mode` et `reserves` (profil trop court, sondage écarté, k non calculable, un ordre de grandeur — la méthode « Théories ») ;
  le Générateur SAF les écrit en orange sous « Repris de », dans la carte SOL (ligne « Raideur reprise », carte « À
  vérifier ») et en verdict orange sur la page Sol de la note, et la fondation n'est plus jamais « Conforme »
  (`saf_saisie.reserves_sol`, `saf.synthese_note`). Une reprise enregistrée avant (sa page sans `reserves`) est relue par ses
  messages graves ; un k retapé à la main ne vient plus de la note : la réserve tombe. *Choix fait seul, à confirmer* : la
  méthode « k = q / w » n'est pas une réserve (sa condition — « valable si w provient d'un vrai calcul de tassement » —
  reste dans l'annexe) : la faire compter mettrait « À vérifier » toute note fondée sur un tassement calculé ailleurs.

**Corrigé — le reste**

- **SAFSOL-03 — la carte ÉQUILIBRE.** Le poids propre est appliqué sur l'aire MAILLÉE (les éléments dont le centre est dans
  le contour : la règle de l'annexe A, gardée), la ligne du cas le comparait à γ·h × l'aire du contour : quadrilatère
  biais à 0,50 m, ligne rouge à 0,47 % dans une carte « Conforme » (pentagone à 0,20 m : 0,24 %). La ligne lit désormais la
  charge réellement appliquée (une source) et écrit « dalle 926,0 (aire maillée 74,08 m²) » ; écart < 10⁻⁶ %.
- **SAFSOL-04, SAF-E08, SAF-E09 — les refus.** Les bornes sont dites dans l'unité de la saisie (« la limite doit être entre 0
  (exclu) et 490,3 kPa », « σ max SCIA … 101,97 kg/cm² », « l'enrobage … entre 1 et 15 cm ») ; une borne exclue le dit ; la
  phrase ne met plus de majuscule devant un symbole (« Σ max SCIA », « K », « E_x » devenaient faux) ; « C2x » et non « C2X » ;
  « Reprendre » une note de plat (k = 300 000 MN/m³) nomme la note, la valeur et la plage. Les bornes sont nommées une fois
  (`projet.K_MAX`, `LIMITE_MAX`, `SIGMA_SCIA_MAX`, `ENROBAGE_MIN/MAX`) pour la relecture et pour le message.
- **SAFSOL-05** — la note écrivait « Winkler, C2 = k × C2x » même avec C2y différent : elle écrit la phrase de l'écran,
  « Winkler + Pasternak : C2x = k × 0,1 · C2y = k × 0,3 (MN/m) » (`saf_resultat.ligne_c2`).
- **SAFSOL-08 — l'espacement libre des renforts** compte les barres du treillis posées dans le même lit (le renfort est
  « entre les barres du treillis », § 8) : 9 Ø12 sur 0,50 m dans un Ø12/100 laissent 23,7 mm, et non 43,6 mm, pour un
  minimum de 25 mm — « Renforts serrés » désormais (dalle 10 × 10 × 1,00, réactions × 4,5). La dalle type et la dalle de
  10,70 m n'ont aucun renfort serré (79,3 et 56,2 mm au plus serré) : rien ne change pour elles.
- **SAF-E04** — « Grue … enregistrée », « … retirée », « n jeux collés » partaient comme des REFUS (toast d'erreur, repris
  comme refus à l'écran suivant) : ce sont des informations (`C.Info`).
- **SAF-E05** — un enrobage et des treillis qui ne tiennent pas dans h (h = 0,10 m, enrobage 15 cm : d = −7,0 cm, 1 795 Ø12
  par renfort) : la saisie qui y mène est refusée (« l'enrobage et les treillis des deux faces dépassent l'épaisseur de la
  dalle… », `projet.lits_hors_epaisseur`) ; une note enregistrée ainsi s'ouvre, ses armatures « non vérifiées ».
- **SAF-E06** — une proposition de CONTOUR dépend de ses sommets : un sommet déplacé sans changer la boîte gardait la
  proposition (et « Appliquer » effaçait le sommet), la clé du cache rendait la ligne de l'ancien contour. Les sommets
  entrent dans `_signature_proposition` ; une proposition appliquée se compare à son contour de départ (« Annuler » marche).
- **SAF-E07** — la mémoire est bornée, pas seulement les nœuds : `verification.octets_prevus` (les blocs A et S⁻¹ d'un k)
  ≤ `MEMOIRE_MAX` = 500 Mo. Une dalle de 16 × 16 m à 0,10 m (601 Mo prévus, 0,9 Go mesurés pour un k) est refusée avec le
  message de la maille ; 12 × 12 m à 0,10 m (255 Mo) et 30 × 30 m à 0,20 m (496 Mo) passent. Une `MemoryError` devient un
  calcul impossible avec sa raison. *Le seuil est à confirmer par une mesure dans le navigateur.*
- **SAF-E11** — un type de plot qui n'est pas un texte (requête forgée) : un refus, plus une `TypeError`.
- **SAF-E12** — un seul comparateur d'équilibre (`saf_resultat.equilibre_ok`, « < 0,1 % ») pour l'écran et la note ; la
  constante `verification.EQUILIBRE` (0,01 %, lue nulle part) est retirée ; le § 3 disait 0,01 %.
- **SAF-E13** — « sur 80 cas et 5 k » devient « sur 16 cas × 5 k (80 calculs) », à l'écran et dans la note.
- **SAF-E14** — un jeu de quatre zéros : « réactions toutes nulles » (résumé, carte SOL, note), « les réactions saisies
  sont toutes nulles » (export), « réactions nulles » (bloc 2), au lieu de « réactions à saisir » et « aucun jeu complet ».
- **SAF-E15** — l'annexe sol de la note écrit k = q<sub>net</sub> / w et C<sub>1z</sub> en indices, plus « q_net ».

**Les attentes des suites qui ont suivi** (elles décrivaient l'ancien texte ou l'ancien canal — le harnais suit) :
`tests/test_api_web_saf.py` (le carnet et le collage rendent « info », plus « message » ; « sur 16 cas × 5 k (80
calculs) » ; les ancres de trois mutations dont le code a changé de forme : la limite, la proposition périmée, l'export sans
réaction), `tests/test_saf_grue_note.py` (« sur 16 cas × 5 k (80 calculs) »), `tests/test_api_web_sol.py` (« — biaisée »
une fois) ; les photos `tests/reference_refonte/saf.json` (le seul texte de l'écart d'équilibre : un écart d'écran) et `sol.json`
(ses refus : un écart de message, la raison écrite dans sa clé « regels ») sont regelées. Le harnais du navigateur (`verifier_site.js`, section saf) compare la page au moteur pas à pas : aucune de ses
attentes écrites ne change (les toasts « 3 jeux collés » et « enregistrée » gardent leur texte ; la note de sol qu'il reprend
est complète, sans réserve).

### Audit du 28/11/2026 — choix à trancher par le bureau

Ces constats sont confirmés et mesurés, mais les corriger change la MÉTHODE (le cahier des charges v4, l'annexe A, la
parité avec SCIA) : ils ne sont pas codés.

1. **SAF-E02 — les moments au point sans torsion** (non conservatif, majeur). Le cahier v4 (§ 2) a retiré la torsion ; les
   zones rouges et le contrôle au point lisent mx et my seuls. Dalle type, avec m ± |mxy| (Wood-Armer, de mémoire) : en bas
   153,1 → 210,5 kN·m/m (+37 %), en haut −140,8 → −177,5 (+26 %) ; hors des bandes +42 % en bas ; zones rouges du bas en x
   0,64 → 6,08 m², du haut en x 8,96 → 33,72 m² ; renforts locaux 16 (91 kg) → 22 (528 kg) ; bandes BX1, ∫|m_un| : M+ 71,6 →
   100,3 kN·m (à confirmer : la méthode des bandes de SCIA n'intègre que les efforts de base). Le recalage SCIA ne rattrape
   rien (l'aide fait lire les efforts de base). *À décider* : rétablir m* = m ± |mxy| au moins au point (et lire dans SCIA
   les efforts de dimensionnement), ou écrire l'ordre de grandeur à côté de « Non vérifiés : la torsion ».
2. **SAFSOL-06 — la diffusion sous plot depuis 0,50 × 0,50 m quelle que soit la platine** (non conservatif). Wolff KR 6-40
   (platine 0,32 m), plots 2,0 × 2,0 × 0,35, dalle 9 × 9 × 0,50, k = 10 : carré 1,20 m (module) contre 1,02 m (depuis la
   platine) ; BY1 M+ 64,89 → 71,53 kN·m (−9 %), V à d 52,6 → 59,3 kN (−11 %) ; réactions × 1,85 : τ 0,92 → 1,04, le verdict
   bascule. 12 châssis sur 21 ont une platine de moins de 0,50 m ; pour les grandes (390 HC, 0,70 m) le module est prudent
   (+11 %). Le SAF envoyé à SCIA porte le même carré : SCIA ne le rattrape pas. *À décider* : (A) prescrire sur chantier une
   plaque de répartition ≥ 0,50 × 0,50 m et alerter quand la platine est plus petite, ou (B) diffuser depuis max(platine ;
   plaque posée) — l'annexe A (T16), la mutation de `test_saf_grue_moteur.py` et le moteur embarqué changeraient.
3. **SAF-E03 — σ = k·w ne compte pas ce que porte la couche de Pasternak** (non conservatif ; majeur sous une petite dalle qui
   se soulève : second audit du 24/12/2026, GRUE-08).
   - *Dalle qui porte partout* : −0,3 à −6 %. Dalle 4 × 4 × 3,00 m, châssis 3 × 3, P = (1000 ; 600 ; 300 ; 600), k = 2 (N/A + M/W
     = 428,1 kPa) : σ max 427,15 (C2 = 0), 413,55 (C2 = k/10, −3,4 %), 401,71 (C2 = k/5, −6,2 %) ; dalle type −0,3 à −1,4 %.
   - *Dalle qui se soulève* : **−2 à −29 %**, et non −4,3 à −5,2 % comme il était écrit ici. σ avec C2 = k/10 contre σ avec C2 = 0,
     sur 42 calculs (k = 5, 10, 30) : dalle de 5 × 5 m, −5 à −29 % ; 7 × 7 m, −3 à −12 % ; 8 × 8 m, −2 à −4 %. Au plus fort, 5 × 5 ×
     0,50 m, 0 / 0 / 1500 / 0 kN, k = 10 : 566 kPa au lieu de 786. La statique d'une semelle rigide (N et M sur l'aire en contact)
     donne la valeur sans C2.
   - *La cause* : la couche C2 agit aussi sous la partie DÉCOLLÉE (seuls les ressorts k y sont libérés), et σ = k·w ne compte pas ce
     qu'elle porte. La retirer des seuls éléments décollés ne suffit pas (il reste 4 à 14 %) : seul le plus grand de σ(C2) et σ(C2 = 0)
     redonne la statique. La surface décollée est aussi sous-estimée (59 au lieu de 73 % dans le même état). M et V, eux, ne le sont
     pas : ils baissent sans C2.
   - C'est le modèle de l'annexe A et de SCIA (décision 2) ; ce que SCIA fait de C2 sous une zone décollée n'a pas pu être vérifié.

   *Depuis le 24/12/2026*, sans changer σ : dès qu'un nœud se soulève, « σ sans C2 » est calculé et écrit à côté (§ 14). *Reste à
   décider* : retenir le plus grand des deux comme σ du module (« Proposer » compris, ≈ 2 fois plus long).
4. **SAFSOL-07 — l'effort tranchant à d** : τ ≤ τ_adm,I à l'ELS (méthode du bureau, moteur Dalles, cahier v4 § 7). Dalle
   type : τ = 0,501 ≤ 0,564 N/mm² (89 %) ; l'EC2 6.2.2 sans majoration (de mémoire, V_Ed = 1,35 à 1,5 × V_ELS) donnerait
   141 à 157 %, avec la majoration 2d/a des semelles 71 à 78 %. *À décider* : garder la méthode du bureau et l'écrire dans
   « Non vérifiés » (« l'effort tranchant selon l'EC2 6.2.2 »), ou ajouter le contrôle EC2.
5. **SAFSOL-01, la part qui reste** : (a) V à d est lu sur la grille s = n × maille/4 (l'annexe A) — à 0,20 m, jusqu'à 1,3 à
   2,5 % sous la valeur à d exact (grue décalée de 1,1 cm) ; lire aussi aux abscisses s1 − d et s2 + d déplacerait T14
   (+1,3 % sur V à d) ; (b) petite platine (Wolff 0,32 m) : −3,5 % sur V à d à 0,20 m — un second seuil relatif au côté de
   la platine reste à calibrer (côté ÷ 2,5 imposerait 0,13 m).
6. **SAF-E01, la part qui reste** : retenir max(SCIA ; module) quand r < 0,85, tant que l'ingénieur n'a pas confirmé la
   valeur SCIA — contredit « SCIA donne le niveau » ; aujourd'hui l'écart rend « À vérifier », la valeur SCIA reste celle du
   calcul.

**Incertains** : aucun dans ce module (le seul, SAFSOL-10, est au module « Rigidité du sol », § 8). **Écartés** : aucun.

## 13. Les nombres et les phrases (décision du bureau du 19/12/2026)

- **La saisie relue telle que saisie** : dimensions, efforts et limite du sol s'écrivent tels que saisis (« 49,0333 kPa »,
  « 0,049033 MPa ») ; dans une ligne qui compare une saisie à une valeur calculée, le côté calculé prend les décimales
  qui l'en départagent (`commun.ecart`) : jamais « 0,50 m < 0,50 m ». Deux valeurs que six décimales ne séparent pas sont
  égales et s'écrivent égales (24/12/2026 : le châssis tourné de 90° et décentré écrivait « 0,500000 m ≥ 0,50 m »).
- **Un effort calculé n'est pas une saisie** : M⁺, M⁻ et V à d d'une bande sont CALCULÉS par le générateur ; ils
  s'écrivent au dixième (`saf_armatures.effort`), la même écriture dans l'en-tête de la bande, la ligne de l'effort
  tranchant et les formules du moteur Dalles (`dalle._formule(f, effort, effort_v)`) — « M⁺ = 71,6 kN·m » puis
  « 71,6 × 10⁶ », jamais « 71,604 × 10⁶ » (l'écriture « telle que saisie » des formules du module Dalles vaut pour ses
  saisies). Le V à d LU DANS SCIA, lui, est une saisie (la valeur tapée va telle quelle au moteur) : tel que saisi
  partout, « V à d = 84,125 kN (SCIA) » et « 84,125 × 10³ » (avant : « 84,1 »).
- **Les sommets des châssis dans la note** s'écrivent à la virgule, séparés par « ; » (« 2,264 ; 1,854 ; … ») ; le
  fichier SAF, un format de machine, garde le point (`tests/test_saf_grue_export.py` fige les deux).
- **Les milliers à l'espace fine** sont gardés dans la note (le texte n'est plus « nettoyé » de ses insécables) ; une
  dimension (« 8,13 × 8,00 × 0,50 m ») est d'un tenant (`saf_saisie.dimension`), jamais coupée au « × ».
- **Le signe « − »** d'un nombre négatif (armatures, châssis, positions, projet, écart SCIA « −5,0 % ») vient de
  l'écrivain du signe : `saf/fondation_grue/signe.py`, COPIE NOMMÉE d'`acier.ecriture.signe` (le moteur du générateur
  ne charge pas `acier` : il tourne seul dans le navigateur), liée valeur par valeur par `tests/test_saisies_beton.py`.
- **« Le calcul », jamais « le module »** : « Écart calcul / SCIA », « SCIA ÷ calcul », « Valeurs calculées », « la valeur
  calculée », « la plage admise » ; aucun renvoi de paragraphe interne dans le texte.
- **Étape 5** (décision du bureau du 23/12/2026) : le tableau des bandes de la note ne titre plus « (T14 : …) », le code d'un essai
  du cahier des charges ; « m_x max » ne se coupe plus en fin de ligne ; les symboles des hypothèses se composent
  (`note_saf`, `ndc_pdf/riche.auto`) ; le moment résistant d'un treillis porte tout son indice, « m_Rd » (il s'imprimait « m »,
  « R » en indice, puis « d » sur la ligne : un indice de plusieurs lettres veut ses accolades, « m_{Rd} ») ; les verdicts des
  contrôles et les titres des cartes composent aussi leurs symboles (« mRd », « As,néc », « dmin », « τadm,I »
  s'écrivaient à plat sous « m_Rd » composé). La note dit « le calcul des dalles », comme l'écran, plus « moteur Dalles », un nom
  du code.
- **Rien de coupé en silence** : le nom, les messages et l'avis de la note s'écrivent en entier ; le nom d'une grue
  au-delà de 60 caractères finit par « … ».

Contrôles : `tests/test_saisies_beton.py` (la SAF, les milliers des notes) et les suites du module, qui suivent.

Ce qui reste au registre des textes de dessin (corpus complet du 23/12/2026) : 2 entrées, dans une note
(« hors plan ») — « BX1 » et « BY2 » cachés sur le plan de la page 2 d'un contour à trois sommets ; à l'étape 5, avec les
dessins.

## 14. Second audit (24/12/2026)

Un second audit indépendant a recalculé le module depuis la norme ; un autre a contre-vérifié chaque constat, avec deux
calculs à lui : une plaque mince (élément de Bogner-Fox-Schmit) et une plaque ÉPAISSE (Reissner-Mindlin, où V est calculé
directement). Ce qui est corrigé est figé par `tests/test_audit2_saf.py`, une section par identifiant. **Les notes déjà faites
sont à recalculer quand elles ont : une platine à 45° sans plot (16 des 19 châssis à platine connue), un pied à moins de h d'un
bord de la dalle, une bande qui déborde de la dalle, un contour à bords obliques ou à encoche, des plots (coulés en place, ou mal
posés), un jeu de réactions à moitié saisi, un k repris d'une note de sol faite pour une autre semelle, une dalle qui se soulève.**

**L'effort tranchant (GRUE-11, 16, 12 et 07)**

- **Le nu d'où se compte d** (GRUE-11, `geometrie.nu_charge` ; EN 1992-1-1 § 6.2.1(8)). Une surface d'appui dont les côtés
  sont parallèles aux bandes : ses côtés. Sinon — une platine à 45°, un octogone, un cercle en 48 côtés — le CARRÉ DE MÊME
  AIRE, au même centre, côtés parallèles au châssis : la règle déjà prise pour la platine ronde. Avant, V se lisait depuis la
  pointe de la platine, 6 à 12 cm trop loin. Une seule fonction, lue par le calcul, l'aide « Dans SCIA », le dessin de V(s) et la
  note (« … du nu des zones chargées (surface d'appui : son carré de même aire, 0,482 m de côté) »).
  *Effet* : dalle 8 × 8 × 0,50, platine 0,50 × 0,50, réactions 665/836/836/665 : à 45°, V à d 97,2 → 110,2 kN, « Conforme » 92 % →
  « Non conforme » 104 %, comme à 0°. 132 HC (0,58 × 0,40 à 45°), dalle de 6,6 m : 98,2 → 112,9 kN, 93 → 107 %. Les 19 châssis à
  platine connue : + 6 à + 14,5 % sur 17, rien sur 2.
- **Près d'un bord libre** (GRUE-16, `efforts.tranchant`). La plaque mince laisse courir, LE LONG DU BORD, un effort concentré égal
  au moment de torsion m_τν pris dans le repère de ce bord (τ le long, ν en travers) ; l'intégrale de v_x, v_y sur la bande ne le voit
  pas. Dans la dalle, il passe sur une couche de l'ordre de h/2 (plaque épaisse : la torsion s'annule au bord en exp(−√10·x/h)), que la
  coupe de la bande traverse tout entière, quel que soit l'angle. Désormais :

      V(s) = ∫ (v_x·u_x + v_y·u_y) dt − (1 − f₁)·m_τν(+b/2) + (1 − f₂)·m_τν(−b/2)
      ∫ (v_x·u_x + v_y·u_y) dt = [M(s + δ) − M(s − δ)] ÷ 2δ + m₁ − m₂         (l'équilibre d'une tranche de bande, δ = une maille)
      f = (1 − e^(−√10·x/h)) ÷ (1 − e^(−√10)), 1 au-delà de h ; x : du côté de la bande au bord libre, en travers du bord ; f = 0 hors de la dalle
      m₁, m₂ : m_sn (le repère de la bande) sur un côté qui est dans la dalle, m_τν sur un côté qui est au bord

  Pour un bord parallèle à la bande, m_τν = m_sn. *Effet* : appuis à 0,15 m du bord
  (e_y = 0,6) : 90,9 → 113,5 kN, « Conforme » 86 % → « Non conforme » 107 % ; à 0,05 m : 84,1 → 134,5 kN, 80 → 127 % ; dalle
  6,7 × 6,7 × 0,90, appuis à 0,10 m : 167,0 → 317,6 kN, 88 → 167 %. Contre la plaque épaisse, 17 dalles : − 2,4 à + 3,0 % (avant :
  jusqu'à − 49 %). La somme des V d'une coupe entière équilibre les charges à 0,3 % près (avant : il manquait 7 à 84 %).
- **Un châssis tourné dans une dalle droite** (relecture du 24/12/2026) : le bord n'est pas parallèle à la bande, et prendre m_sn au lieu de
  m_τν laissait V à d trop bas de 20 à 39 % entre 20 et 45°, un appui à moins de 0,80 m du bord. *Effet* : dalle 8 × 8 × 0,50, châssis 5 × 5 à
  30°, e_y = 0,19 (appui à 0,05 m du bord) : 171 → 262 kN/m (plaque épaisse du relecteur : 282), « Conforme » 81 % → « Non conforme » 124 %.
  Contre cette plaque, 232 bandes de 0 à 45°, h 0,50 et 1,00 : − 6 à + 5 %. Une coupe entière inclinée de 0 à 60° équilibre les charges à 4 %.
- **Une encoche au ras des appuis** (même relecture) : (1) quand le fond maillé de l'encoche tombe sur l'axe de la bande, la torsion se lisait
  nulle et V à d perdait la moitié — l'état même de GRUE-12, 221 → 451 kN/m pour 445 ; elle se lit maintenant au premier point maillé, au-delà
  de l'axe s'il le faut ; (2) à un angle rentrant, une plaque mince fait un creux et une pointe qui montent quand la maille s'affine, alors
  que V (en kN) y passe sans saut : V se lit à une maille (ou h/2) de part et d'autre, et va en ligne droite jusqu'à sa valeur au coin, celle
  de la section réduite prolongée (`efforts._au_coin`) ; (3) l'échelle béton ÷ largeur maillée ne porte plus que sur l'intégrale : ce qui court
  au bord ne dépend pas de la largeur. *Effet*, 30 dalles entaillées tirées au hasard, V à d de BX1 contre la plaque épaisse, mailles de 0,20 et
  0,10 m : − 50 à + 116 % et − 39 à + 176 % → − 13 à + 19 % et − 9 à + 9 %. Dalle 7,5 × 8 × 0,60 en U, fond à 0,20 m de l'axe : « épaissir la dalle »
  137 % → 59 % (64). *Ce qui reste* : ces ± 15 à 20 % d'une bande entaillée à la maille de 0,20 m ; les moments M(s), eux, gardent au coin un pic
  de quelques kN·m, du côté sûr (+ 30 % au plus sur M⁻).
- **La même formule partout, et T14 ne bouge pas.** Le cahier ne donne aucune tolérance à T14 ; la suite le fige au dixième.
  Tirer V des moments PARTOUT aurait déplacé T14 de + 1,1 à + 2,5 % (94,0 → 96,2 kN ; 172,8 → 177,2 en bandes de 1,00 m) — une
  différence de calcul, pas de statique : loin des bords, V de l'annexe A est à + 0,4 % de la plaque épaisse, V tiré des moments
  à + 2 %. Le module garde donc l'intégrale de l'annexe A quand les bords suivent la grille : à h ou plus d'un
  bord, f = 1 et V est inchangé au chiffre près (T14, T19 sans plot coulé, la dalle type) ; plus près, seuls les deux termes de
  bord s'ajoutent, sans saut (un pied qui s'approche d'un bord ne fait jamais baisser V à d).
- **Les bords obliques** (GRUE-07). Un bord oblique est maillé en escalier ; les dérivées troisièmes de w n'y convergent pas et
  V « à d », lu jusqu'au bord, y prenait n'importe quelle valeur. V s'y tire des moments (l'équilibre d'une tranche) à moins d'une demi-maille
  d'un bord oblique, de l'intégrale au-delà d'une maille et demie, sans saut ; au bout d'une bande sur un bord oblique, il descend
  en ligne droite à 0, sa valeur au bord libre, sur deux mailles. *Effet* : la dalle 8,0 × 7,4 du constat, tournée de 45° avec son
  châssis : 160,1 → 82,3 kN dans BY1 (80,3 droite), « Non conforme » 151 % → « Conforme » 79 % (77 % droite). Dalles tournées au
  hasard : V à d à 5 % près de la dalle droite dans 118 cas sur 120, 7,9 % au plus (avant : 33 sur 60). *Ce qui reste* : un pied à
  5 à 15 cm d'un bord oblique, − 10 à + 18 % à la maille de 0,20 m (0,10 m : la moitié) ; la distance mini l'annonce.
- **Le béton sous la bande** (GRUE-12, `efforts.beton_de_bande` ; EN 1992-1-1 § 6.2.2). M et V par mètre sont divisés par la
  largeur de BÉTON sous la bande à l'abscisse lue, la même partout : le principe, la section du moteur Dalles, le nombre de
  barres. Un renfort de bande s'arrête au contour (`armatures.bande_dans_dalle`). Quand M⁺, M⁻ et V à d se lisent sur des
  largeurs différentes (une encoche), la bande a une section de calcul par largeur. *Effet*, bandes de 1,00 m, dalle de 7,0 ;
  6,8 ; 6,6 m : 103, 97, 89 % → 140, 159, 181 % (« Non conforme » trois fois) ; bandes de 0,50 m : 108, 112, 113 → 120, 145, 197 %.
  Encoche au ras des pieds : M⁻ de BX1, 102 → 208 kN·m par mètre de béton. L'écran et la note ne le disent que quand une bande
  déborde : « V à d = 306,3 kN sur 0,80 m », « béton sous la bande : BX1 et BX2 0,80 m ».

**Les moments au point au bord d'un plot coulé (GRUE-18, `efforts.lecture_au_point`)**

- Au coin d'un plot coulé en place (une partie plus épaisse), le moment d'une plaque est un pic qui monte sans fin quand la maille
  s'affine ; la moyenne au nœud y mélangeait en plus la dalle et le plot, et un nœud du bord tombé dans le plot était perdu. Les
  zones rouges, les renforts locaux et la hauteur de béton en dépendaient : trop peu d'acier ou « Non conforme » à tort, selon la
  maille. La maille de 0,20 m, tenue pour juste au § 12 (SAFSOL-01), ne l'est pas à cet endroit.
- **La règle** : à moins de 0,50 m d'un plot coulé, m_x et m_y au point se lisent dans les éléments de la DALLE seulement, en MOYENNE sur
  0,50 m en travers des barres (la largeur des bandes), une fenêtre qui s'arrête au coin (le long du bord du plot). La même lecture
  sert à l'angle rentrant d'un contour (une dalle en L, une encoche), de l'angle vers l'intérieur de la dalle. Ailleurs, rien ne
  change. L'écran et la note le disent en une ligne, avec des plots coulés ou un angle rentrant seulement ; l'aide « Dans SCIA » aussi.
- *Effet* (h, plots, réactions ; m au nu du plot aux mailles 0,20 et 0,10 m ; sa valeur par une plaque dont les lignes suivent les bords
  des plots) : 0,40 m, 1,50 × 1,50 × 0,50, 100/200/1400/200 : 130 et 365 → 182 et 191 kN·m/m (173), « Conforme » 92 % et « Non
  conforme » 127 % → « Conforme » aux deux mailles ; 0,35 m, 1,30 × 1,30 × 0,50, 100/200/1000/200 : 212 et 284 → 123 et 139 (126), « Non
  conforme » 115 et 133 % → « Conforme » ; 0,50 m, 2,00 × 2,00 × 0,35, 150/300/1200/300 : 236 et 266 → 129 et 130 (128). Dalle type, plots
  coulés (T14) : 199,6 / −169,0 → 117,8 / −143,7 kN·m/m ; T19, zones rouges du bas 1,28 → 0,32 m². Angle rentrant d'une dalle en L :
  258 et 311 → 199 et 205 (198).
- *Un châssis tourné* : la relecture tenait cette lecture pour 34 à 52 % trop sévère à 45°. Elle comparait aux appuis de β = 0 ; à 45°, chaque
  appui est à 1,66 m du bord et non à 2,70 m. Sa plaque épaisse, les appuis à leur vraie place, donne 372, 240, 365 (30°) et 158 kN·m/m là où le
  module lit 325 à 356, 177 à 195, 337 à 365 et 137 : rien n'est trop sévère, et rien ne change.
- *Ce qui reste* : un plot dont le bord tombe entre deux lignes de la grille est maillé à une demi-maille près : m au nu varie de
  ± 15 % entre 0,20 et 0,10 m (moins de 3 % quand les bords suivent la grille). M(s) et V à d des bandes, eux, ne changent pas.

**V à d SCIA d'une note d'avant (`scia.v_a_relire`)**

- Un V à d recopié de SCIA remplace celui du module. Dans une note d'avant le 24/12/2026 à platine tournée (45°, octogone), il a été lu depuis la
  pointe de la platine, à la place que donnait l'ancienne aide : rouverte, la note disait « Conforme » 92 % sans un mot, alors que le nu corrigé
  donne « Non conforme » 104 %. Ce V ne sert plus ; l'écran et la note disent de le relire « à la place que donne « Dans SCIA » ». Un V tapé
  aujourd'hui garde le nu d'où il se lit (`scia.nu`). Une surface d'appui parallèle aux bandes, un plot : rien ne change.

**Le tableau des bandes de la note** : M et M par mètre de béton se lisent au même endroit, celui du dessin de M(s) — le plus fort par mètre. Devant
une encoche, le plus grand M (là où la bande est entière) était écrit à côté du plus grand M par mètre (là où elle est réduite).

**Une bande que le contour coupe (GRUE-13, `geometrie.bandes_integration`)**

- *Règle* : quand l'axe de deux pieds sort de la dalle entre eux (une encoche, une dalle en U ou en H), chaque morceau de BÉTON qui porte un
  pied est une bande, nommée avec lui : BX1-P1 et BX1-P2. M, V à d, les renforts et la section de calcul s'y lisent comme dans les autres. Un
  morceau sans pied n'est pas une bande. Un bord qui longe l'axe, la pointe d'une entaille qui le touche ne le coupent pas : la bande
  reste entière (sa largeur de béton compte seule).
- *Avant* : la bande était cherchée au milieu des deux pieds ; dans une encoche, il n'y a rien. Dalle en U (encoche de 2,60 à 5,40 m, fond à
  y = 6), 350 / 440 / 440 / 350 kN : BX1 n'était ni calculée ni dite nulle part, « Conforme » 67 % ; en H, l'écran plantait (« list index
  out of range »), le sommet était refusé et la note de toutes les fondations tombait avec.
- *Effet* : en U, BX1-P1 et BX1-P2 à 42 % (la bande retirée n'aurait pas gouverné : 61 %, BY1 et BY2) ; en H, « Conforme » 64 %. Les noms des
  morceaux sont partout où les bandes le sont : la fenêtre de calcul, l'aide « Dans SCIA » (« Créer 5 bandes »), la note, les arêtes internes et
  la feuille « bandes » du fichier SAF ; la carte ARMATURES garde « BX1 · BX2 », le plan écrit « BX1 » une fois, au bout de l'axe,
  au-delà d'un appui ou d'un plot qui passe ce bord (il se peignait sur le nom).
- Un morceau trop court pour y lire V à d (la zone chargée à moins de d des deux bouts) est nommé : « V à d ne se lit pas sur BX1-P1 (à moins
  de d d'un bord ou d'une autre zone chargée) : effort tranchant non vérifié », et la fondation est au mieux « À vérifier ».
- *La garde* : si un pied n'est porté par aucune de ses bandes (`geometrie.pieds_sans_bande` ; aucun cas connu), « Armatures : non vérifiées
  pour la bande BX1 sous P1 », la bande est nommée dans « Non vérifiés », et la fondation est au mieux « À vérifier ».

**Une faute de pose n'est jamais « Conforme » (GRUE-05 et CROI-05)**

- La carte CONTRÔLES disait « Non conforme » (un appui déborde de son plot, deux plots se chevauchent), l'export était refusé, mais le
  résumé et la garde du PDF disaient « Conforme ». Une seule liste désormais (`saf_resultat.controles_de_pose`), lue par la carte,
  l'export, le résumé, la garde et la page Sol de la note : une faute grave (un plot sort, en chevauche un autre, ne porte pas toute sa
  surface d'appui) rend la fondation « Non conforme » avec sa phrase, avant le taux ; un appui sous la distance mini, « À vérifier »
  (l'export reste possible, avec son avertissement). Le taux écrit reste celui du calcul : rien n'est inventé. Un k non coché « SCIA »
  bloque l'export sans rien dire de la dalle : il n'entre pas dans le résumé.
- `saf.resume_note` relisait le niveau sur le seul taux : une fondation « Non conforme » à 56 % y redevenait « Conforme ». Le niveau de
  chaque fondation est gardé.
- *Effet* : platine 0,80 sur plot 0,60 : « Conforme » 56 % → « Non conforme » 56 % ; appui 0,50 sur plot coulé 0,40 : 50 % ; un appui à
  0,35 m du bord pour 0,50 m : « Conforme » → « À vérifier ».
- *Le taux écrit est toujours celui d'un calcul.* Quand les armatures ne passaient pas sans qu'un taux dépasse 100 % (un treillis sous le
  minimum), le résumé écrivait 101 %, un taux inventé pour forcer « Non conforme ». Le niveau ne se lit plus sur le taux
  (`commun.pire_niveau`) : le résumé écrit le plus grand taux de ce qui ne passe pas (`armatures.calculer`, « taux_defaut »). Treillis Ø12 e 25
  dans 50 cm : 101 → 166 % (A_s,min 753 mm²/m pour 452 posés).

**Un jeu de réactions à moitié saisi (GRUE-01)**

- Un jeu dont une à trois cases sont vides était écarté du calcul sans un mot : « Conforme » 55 % avec 150 / 150 / 1900 / (vide), au lieu
  de « Non conforme » 205 % une fois P4 saisi ; le fichier SAF et « Proposer » l'ignoraient aussi. `projet.jeux_complets` écarte toujours
  ce jeu (le moteur ne calcule que des jeux complets), mais `projet.jeux_incomplets` le nomme : la fondation est « Données incomplètes »,
  avec la phrase « jeu 2 : P4 à saisir » (`saf_saisie.jeux_a_finir`, une fois) dans la rubrique Réactions, la carte SOL, le résumé, la garde
  et la page Données de la note ; l'export et « Proposer » sont refusés avec elle. Un jeu entièrement vide reste sans effet.

**Le k repris d'une note de sol (GRUE-06 et GRUE-03, `saf_saisie.reserves_sol`)**

- **La semelle de la note n'est pas la dalle** (GRUE-06). k = q/w dépend de la taille de la fondation et du point de calcul : une note de sol
  laissée à sa semelle de départ (2 × 2 m) donne k = 17,6 MN/m³ là où la dalle de 8 × 8 m a 5,9 (« Conforme, attention » 98 % au lieu de
  « Non conforme » 104 %) ; à l'angle, 59,9 (87 %). Désormais, À CHAQUE CALCUL (donc aussi quand la dalle change après la reprise, ou par
  « Proposer »), la semelle est comparée à la dalle, petit côté avec petit côté, grand avec grand (`geometrie.petit_grand` : les côtés
  d'une dalle tournée sont les siens) : au-delà de 10 % de la dalle, « k calculé pour une semelle de 2,00 × 2,00 m ; la dalle fait
  8,00 × 8,00 m » ; k lu ailleurs qu'au centre, « k lu à l'angle de la semelle, pas au centre ». La réserve se dit comme les autres et la
  fondation est au mieux « À vérifier ». Les nombres viennent de `sol.page_resultats` (« B », « L », « position ») ; une page reprise avant le
  24/12/2026 ne les a pas : ils se lisent dans son texte, « taille de la semelle non connue » à défaut. Une méthode sans semelle (« k = q / w »,
  un tassement calculé ailleurs) n'a pas de réserve de taille : sa condition reste dans l'annexe (§ 12, SAF-E10).
- **Une note « À compléter » n'est jamais reprise en silence** (GRUE-03) : quand la page reprise est « À compléter » ou au calcul
  impossible et ne porte aucune réserve, une réserve générale « note de sol à compléter » — la garde de toute la classe, y compris des
  pages déjà enregistrées. Assise en cote au-dessus du terrain d'un sondage : « Conforme » 51 % → « À vérifier ».
- **Une page reprise AVANT le 24/12/2026 dont un sondage n'a pas de k** (il s'arrête au-dessus de l'assise, sa pression nette est nulle) sortait de
  la note de sol en « Consultation », sans réserve : sa ligne « CPT02 · k non calculable · — » donne maintenant « k non calculable pour CPT02 »,
  et la fondation est « À vérifier », sans qu'il faille reprendre la note de sol.

**σ sans C2, quand la dalle se soulève (GRUE-08, `verification.sans_c2`)**

- *Règle* : dès qu'un nœud se soulève (surface décollée > 0 pour l'un des k cochés « SCIA ») et que C2 n'est pas nul, le même calcul est
  refait avec C2 = 0 pour chacun de ces k, ceux que σ lit ; sa plus grande contrainte s'écrit sur la ligne « σ sans C2 » de la carte SOL, face à la limite, et dans la page Sol de la note. **σ, lui, ne change pas** : c'est
  le modèle du bureau et de SCIA, et le choix reste ouvert (§ 12, choix 3). Quand σ tient la limite et que σ sans C2 la dépasse, la
  fondation est « À vérifier » (carte SOL, résumé, garde) — jamais « Conforme ». M, V, le tassement et la surface décollée restent ceux du
  calcul avec C2 ; la fenêtre de calcul donne, pour chacun de ces k et pour eux seuls, σ et la surface décollée sans C2
  (jusqu'au 01/01/2027, un k décoché y gardait sa ligne si elle avait été calculée avant).
- *À la main*, 5 × 5 × 1,00 m, pieds à 3,8 m, 0 / 0 / 700 / 700 kN : N = 2 025 kN, e = 1,314 m, contact 3,559 m, σ = 2N ÷ (3·(L/2 − e)·L) = 2,32 kg/cm².
- *Effet* : cet état, limite 2,30 : « Conforme, attention » 95 % → « À vérifier », σ sans C2 = 2,32 ; 5 × 5 × 0,80 m, 0 / 0 / 800 / 0, limite 2,60 : 96 %
  → « À vérifier », 2,81. Une dalle qui porte partout : rien de plus, ni ligne, ni durée. Une dalle qui se soulève : un calcul de plus par
  k coché, gardé (changer la limite ou un treillis ne le refait pas) — le recalcul de la dalle type à trois jeux, 0,8 → 1,2 s de processeur.
- « Proposer » cherche toujours sa dalle avec σ (le choix ouvert) : la dalle proposée peut donc être « À vérifier » une fois appliquée.

**La stabilité sous charges majorées, nommée (GRUE-14)**

- La ligne « Non vérifiés » (l'écran et la note) nomme désormais « la stabilité sous charges majorées (un pied qui s'arrache) ». Rien d'autre
  ne change : la surface décollée reste une valeur, sans seuil. La note d'un béton hors du moteur des dalles (C45/55) écrit aussi la ligne ;
  elle ne l'avait pas.
- *Pourquoi pas une vérification* : le module refuse une réaction négative ; quatre réactions positives posées dans la dalle ont
  toujours leur résultante entre les pieds, même avec 1,5 sur elles et 0,9 sur le poids. (L/2)/e n'est donc pas ici une sécurité au
  renversement. Ce qui renverse une grue, c'est un pied qui s'arrache sous les charges majorées, et ces réactions-là ne sont pas saisies.
- *Resté ouvert* : un seuil sur l'excentricité (EN 1997-1 § 6.5.4 : précautions au-delà du tiers de la largeur) ou sur la surface
  décollée, à calculer alors sans C2 (§ 12, choix 3).

**L'enrobage saisi, dans la note (CROI-13)**

- L'enrobage fixe la hauteur utile et change les armatures (5 cm : m_Rd = 97,3 kN·m/m, treillis suffisant ; 9 cm : 88,2, deux renforts), et
  la note ne l'écrivait nulle part. La page « Principe d'armatures » l'écrit devant d, par la phrase de la fenêtre de calcul
  (`saf_armatures.lits`, une seule source) : « Lits : x contre l'enrobage (9 cm), y posé dessus · jeu de pose 1 cm, arrondi 0,5 cm. »
- Le contrôle change 25 saisies qui entrent dans le calcul et les cherche une à une dans la note : c'était la seule absente.

## 15. Les étiquettes du plan et des diagrammes (lot DH, étape 5, 23/12/2026)

- **Le plan** (`api_web/dessin_saf.py`, classe `Etiquettes`) : les noms des bandes, les cotes, « P1 » à « P4 », β, la valeur de la
  limite et la valeur pointée se placent à la FIN, ensemble, à leur taille finale — la première place qui ne touche ni un texte,
  ni une surface d'appui, ni un trait. Un nom de bande dont le bout est sous une surface d'appui va au-delà d'elle, sur son
  axe (« BX1 » et « BY2 » se cachaient) ; la valeur de la limite ne traverse plus sa ligne ni le bord d'un plot ; l'origine x, y est à
  l'écart des cotes ; rien ne s'écrit sur l'échelle des couleurs ni hors de la feuille (« σ max 1,38 kg/cm² » était coupé au bord).
  La distance d'une plaque au bord se compare à son minimum au micron près : un châssis tourné de 90° donnait 0,49999999999, écrit
  « 0,500000 ». Écran et note par le même code.
- **Les diagrammes** (`dessin_efforts_saf.py`) : « treillis haut −48,6 » s'écrivait sur la barre de la zone chargée ; le nom d'un
  trait cherche sa place le long de lui ; le « d » d'une abscisse où V se lit est à côté de son trait. « m_Rd » s'écrit avec son
  indice.
- **Le liseré** des étiquettes (le contour blanc qui les détache de la carte) s'imprime en blanc : la note le peignait en NOIR,
  une ombre sous chaque texte (`ndc_pdf/svg.py`).
- **Le contrôle** : `tests/test_dessins_saf.py` (dix-huit états, quatre dalles calculées ; mutations en mémoire).

## 16. Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- Les textes ne nomment plus ni module ni fichier ; les refus répètent la saisie telle que tapée.
- **Justifiés par leur nom** (`tests/test_saisies_relues.py`) : sur les cartes de la note, « 10,00 » au rang d'une cote de L_y est la cote
  de L_x, et « 2,00 » d'une étiquette de plot « 2,00 × 2,005 × 0,35 » est son côté a : la garde COMPTE maintenant les écritures exactes
  d'une cote seule (`nommer_les_seuls`) au lieu de suivre son rang.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.
