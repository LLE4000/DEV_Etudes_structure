# Soudures — document de référence

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

*Livré le 04/11/2026, complété le 05/11/2026 (types de jonction, schémas sur le kit des
assemblages, formules dans la note). Page « Soudures » (tuile Acier), moteur
`acier/soudures/`, étude de conception `docs/acier/SOUDURES_ETUDE.md`.*

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `acier/soudures/cordon.py` | le cordon : segment de gorge a dans un dièdre, et la décomposition EXACTE d'une force par unité de longueur sur sa gorge (σ⊥, τ⊥, τ∥, EN 1993-1-8 fig. 4.5, σ⊥ > 0 en traction) ; cordon d'angle, bout à bout à pénétration partielle (coplanaire ou en T), **lignes de pleine pénétration** (trois lignes de gorge à poids de Simpson qui rendent exactement la section t·l de la pièce), **bande d'une pénétration partielle** (`lignes_bande` : les mêmes trois lignes sur [face − p ; face], audit du 28/11/2026), longueur efficace, βLw |
| `acier/soudures/trace.py` | le tracé : chemins, arcs, chaînes (polyligne → segments de calcul), **tronçons** (soudures discontinues), espacement §4.3.2.2 |
| `acier/soudures/groupe.py` | le groupe de cordons : A_w, G, I_x, I_y, I_xy, J des gorges ; répartition élastique des six composantes d'effort |
| `acier/soudures/criteres.py` | les critères : Eurocode directionnelle (§4.5.3.2) et simplifiée (§4.5.3.3), méthode ELS du bureau, **métal de base** (pleine pénétration : √(σ² + 3τ²) ≤ fy/γM0, fy/γ_F en service), gorge de pleine résistance (a ≥ 0,46·t en S235 jusqu'à 16 mm), k équivalent Eurocode |
| `acier/soudures/configurations.py` | huit configurations C1 … C8 : dimensions → groupe de cordons, efforts au bon point et dans le bon sens, pièces du dessin ; **type de jonction** d'une pièce en T (angle / pénétration partielle ± renfort / pleine) ; support = aile d'un poteau du catalogue ou plat |
| `acier/soudures/etat.py` | les cas, les défauts, le JSON (version 2, ``migration``), la vérification complète (points, cordons, chaînes, comparaison des méthodes, messages, contrôles et statut, mécanique exposée) — le contrat de ``verifier`` : § 11 |
| `acier/soudures/libres.py` | les cordons libres C8 (04/12/2026, sortis de `configurations.py`) : éléments, passes, types de soudure (angle, pénétrations, bout à bout), tronçons d'une passe entière, recouvrement long, clés v2 (`actif`, `passe`, `piece`, `face`, `paire`, `id`…) |
| `acier/soudures/doublons.py` | les doublons des cordons libres (constat 1) : recouvrements sur la même face, l'identité physique, les propositions calculées |
| `acier/soudures/mecanique.py` | la mécanique exposée : transport, ligne de charge, hors-plan, flux direct / moment, stations, points critiques ex æquo, bilans exacts, résultantes par cordon |
| `acier/soudures/deux_plats.py`, `referentiel.py` | deux plats (symétrie établie ou efforts de chaque plat) ; le référentiel figé dans le cas |
| `acier/soudures/prereglages.py`, `personnaliser.py` | les sept tuiles (générateurs d'éléments C8, bords candidats) ; « Personnaliser » C1 … C7 → C8 exact |
| `acier/soudures/migration.py` | les notes de la version 1 relues, recalculées, leur convention d'origine gardée |
| `acier/soudures/schemas.py` | les **schémas techniques** sur le kit de dessin des assemblages : deux ou trois vues par configuration, profilés réels, hachures, ruptures, bandes de cordon a·√2, symboles EN 22553, cotes, efforts, point gouvernant ; peints en vectoriel dans la note |
| `acier/soudures/dessin.py` | l'encart « la gorge » (section du cordon gouvernant, σ⊥ / τ⊥ / τ∥) et la carte des taux |
| `acier/soudures/formules.py` | les **formules de la méthode choisie** de l'écran, écrites comme à la main (substitutions numériques testées contre le moteur) : groupe, point gouvernant, critère ; un terme négatif élevé à une puissance s'écrit entre parenthèses par la règle unique `acier.substitution.parentheses` (NA4 4/7) |
| `acier/soudures/developpement.py` | le **développement de la note A3**, écrit par le moteur : les limites, le groupe, le transport en G, la force par mm, les contraintes dans le plan de gorge, chaque vérification et sa dernière ligne η — formule, valeurs remplacées, résultat ; prouvé par l'évaluateur indépendant des tests |
| `acier/soudures/methode.py` | les textes de méthode (onglet Méthode et page 2 de la note) |
| `acier/soudures/note.py`, `note_a3_textes.py`, `note_a3_vues.py`, `note_calcul.py` | la note de calcul PDF au gabarit A3 des notes acier (`acier/note_a3/`) : le document (la garde, puis une note par cas), la page d'un cas (bandeau, chapitres, récapitulatif, conclusion), la colonne grise (le croquis de l'écran, coté, et l'élévation ou la coupe), les mots que l'écran partage (la phrase, le statut, les cordons, les réserves) |
| `ndc_pdf/svg.py` | le peintre SVG → reportlab partagé par toutes les notes (hachures, arcs, dégradés) — sert encore à l'encart de la gorge |
| `modules/soudures.py` | l'écran ; `modules/liaison.py` : la liaison état → widgets partagée avec « Charges sur plancher » |
| `tests/test_soudures_moteur.py`, `test_soudures_schemas.py`, `test_soudures_formules.py`, `test_soudures_ecran.py`, `test_soudures_note.py` | les tests (103 + 32 + 27 + 52 + 44) ; `tools/captures_soudures.js` : captures et mesures aux trois formats |

## 2 · Le modèle (une seule règle pour tous les cas)

**Le cordon** est un segment de gorge a posé dans le dièdre de deux faces
perpendiculaires. Il porte l'axe e_a et les directions u_A, u_B de ses deux ailes (de la
racine vers chaque face). Le plan de gorge passe par la racine et coupe l'angle droit en
deux : sa normale est n_t = (u_B − u_A)/√2, orientée vers la pièce rapportée qui
s'arrache (σ⊥ > 0 : traction sur la gorge, σ⊥ < 0 : la pièce comprime le cordon — le
signe COMPTE : le plafond σ⊥ ≤ 0,9·fu/γM2 ne borne que la traction, EN 1993-1-8
§4.5.3.2(6), éq. (4.1) ; ANB : à confirmer sur le texte, édition 2024 non vérifiée ; avant
le 03/12/2026, le moteur prenait |σ⊥|), la direction en travers dans la
gorge est t_⊥ = (u_A + u_B)/√2. Une force f (N/mm) sur le cordon donne **σ⊥ = f·n_t/a,
τ⊥ = f·t_⊥/a, τ∥ = f·e_a/a** — c'est la figure 4.5 appliquée sans règle de pouce : un
effort en travers dans le plan de joint et un arrachement donnent tous deux
|σ⊥| = |τ⊥| = f/(a√2), mais ne se combinent pas de la même façon.

**Le groupe** traite les cordons comme des lignes d'aire a·dl : A_w, centre G,
I_x, I_y, I_xy, J. Les six composantes données au point de référence sont transportées en
G ; f = a·[F/A_w + σ_flexion·e_z + (M_z/J)·e_z × GP], σ_flexion linéaire (axes
quelconques, I_xy compris). Sur un segment, f est évaluée au début, au milieu et à la fin
de la longueur efficace (f affine, repère fixe : les critères sont convexes, leur maximum
est à un bout). Sur un ARC, le repère de gorge tourne : les bouts, le milieu et le maximum
intérieur de chaque critère sont vérifiés (σ⊥ est de degré 1 en cos θ, sin θ : son extremum
se lit ; σ_c² et |f|² sont de degré 2 : grille d'un degré puis section d'or ; précision
démontrée ≤ 10⁻⁴, mesurée 10⁻¹¹, `tests/test_soudures_arcs.py`). Le point le plus chargé
gouverne.

**Arcs exacts (03/12/2026, constat 3 du cahier).** Un cordon est un segment OU un arc
(centre, rayon, angle de départ, balayage signé ; ou longueur développée), `arc.py` : L,
A, G, I_x, I_y, I_xy et J en formes fermées. Un tube rond est UN arc fermé (A = 2πra,
J = 2πar³ à la racine), un tube carré ou rectangulaire quatre côtés et quatre quarts de
cercle. Avant : des cordes de 15° (C8) et 24 cordes (C6) — CHS 88,9 × 8, a 4, T 10,25 kN·m :
J 217,6 cm⁴ au lieu de 220,73, η 100,74 % au lieu de 99,31 % ; un tronçon de 40 mm : y_G
43,25 mm au lieu de 43,50 (côté non sûr). Un arc saisi à cheval sur 0°/360° (350 → 10) est
admis. Le pas du DESSIN (`schemas.PAS_DESSIN_DEG`) ne touche aucun résultat.

**Longueurs.** l_eff = l − 2a sans retours d'angle (§4.5.1) ; un cordon ne compte que si
l_eff ≥ max(30 mm ; 6a) et a ≥ 3 mm (§4.5.2). Un arc, un pourtour ou une PASSE (cordons
libres contigus portant la même étiquette `passe`, soudés d'un trait, quel que soit leur ordre
dans la liste) est une CHAÎNE : raccourcie de a à ses deux bouts libres si elle est ouverte,
entière si elle est fermée ; une subdivision (un sommet, la couture d'un cercle) ne crée pas
de bout ; des morceaux non contigus de la même étiquette sont dits (« 2 morceaux non
contigus »). Les retours d'angle d'un arc comptent comme ceux d'un cordon droit. Le C du bureau en
trois passes : l_eff = 130 + 180 + 130 = 440 mm (le défaut, comme la note du bureau) ; en
une passe continue autour des angles : 480 mm. Recouvrement long : βLw,1 (§4.11).

**Soudure discontinue (par tronçons).** Toute configuration accepte « n tronçons de l mm » —
sauf une pénétration qui traverse la pièce, refusée (§ 16, SOUD-10) :
aux deux bouts et régulièrement entre sur un cordon droit, régulièrement à partir du haut
sur un pourtour ou un cercle. Une pénétration partielle par tronçons est une soudure bout à bout
discontinue, que le §4.3.4 écarte : admise dans le calcul, dite « à vérifier » (§ 16, SOUD-07).
Chaque tronçon est une chaîne ouverte (l − 2a) ; l'espacement
est rappelé avec la limite de l'EN 1993-1-8 §4.3.2.2 (≤ min(200 mm ; 12 t en compression ou
cisaillement ; 16 t en traction), t la plus mince des deux pièces que ces cordons assemblent :
§ 16, SOUD-12) et marqué « DÉPASSÉ » au-delà de 16 t, « DÉPASSÉ en
compression ou en cisaillement » entre 12 t et 16 t (audit du 28/11/2026, SDR-07). On n'est
donc pas obligé de souder partout — un CHS sur platine par quatre tronçons se calcule comme
le reste.

**Tube : charge au point réel, poses, repères (C6, 03/12/2026).** Les efforts s'appliquent au
point R = (x_R, y_R, z_R) du repère du JOINT (u, v, n : u et v dans le plan de joint, x et y
des dessins de face ; n l'axe du tube, de la platine vers le tube) — z_R est la hauteur réelle
de la charge ; ou bien le torseur se saisit déjà réduit en G (`efforts_en` = « G », sans
transport ; aussi en C8) : deux saisies distinctes. Les composantes se donnent dans le repère
du PROFILÉ (le défaut, les notes d'avant : N, V_y, V_z, M_y, M_z, T suivent le tube) ou du
CHANTIER (`repere` = « chantier » : F_X, F_Y, F_Z, M_X, M_Y, M_Z fixes, Z vers le haut), que le
moteur projette sur la base (u, v, n) de la POSE : « tube debout sur platine » (n = Z),
« tube contre paroi » (n = X, v = Z), « sous-face » (n = −Z), ou une base personnalisée
contrôlée (unitaire, orthogonale et DIRECTE à 10⁻³, puis rendue exacte), plus une
`inclinaison` autour de X, Y ou Z. Changer la pose sous des charges du chantier fixes change
le résultat (montant de 1 000 mm incliné de 30° : F du joint (866,03 ; 0 ; +500) N, M_y,G =
0,8660 kN·m) ; tourner la caméra ne change rien (le dessin n'est pas une donnée). `verifier`
rend le torseur transporté (`torseur_G` : R, G, F, M_R, (R − G) × F, M_G) et la base
(`pieces["repere"]`). Pleine pénétration d'un tube : la paroi en trois anneaux exacts de
Simpson (avant : une ligne moyenne, −6,8 % non conservatif sur la fibre extrême en flexion).

**Types de jonction (C2, C3, C5, C6 ; C7 pour le bout à bout coplanaire).** Une pièce
posée en T sur une face se soude de trois façons, choisies à l'écran :

- **cordons d'angle** : gorge a sur une ou deux faces (ci-dessus) ;
- **pénétration partielle** (§4.7.2) : pénétration p par face, **p ≤ t** (au-delà : refus
  nommé) ; sans renfort, la gorge p est parallèle à la face d'appui (σ⊥ = effort normal à la
  face / (p·l)) et la soudure occupe la **bande [face − p ; face] DANS l'épaisseur de la
  pièce** : trois lignes de gorge (face p/6, milieu 2p/3, racine p/6 — Simpson, comme la pleine
  pénétration, `cordon.lignes_bande`) rendent l'aire p·l et l'inertie exactes de la bande, la
  fibre extrême est vérifiée ; un tube a la couronne [r − p ; r] (trois contours rentrés) ;
  avec un cordon de renfort a_r, cordon d'angle à pénétration profonde de gorge p + a_r
  (§4.5.2(3)), posé à la face (sa place est un choix, § 10) ; deux faces avec p₁ + p₂ ≥ t et
  c = t − 2p ≤ min(t/5 ; 3 mm) → traitée comme pleine (§4.7.3) ; **une face avec p = t** : la
  soudure traverse la pièce → pleine pénétration (§4.7.1). En C5, la face intérieure des
  semelles s'arrête à t_w/2 + r de l'axe, comme en cordons d'angle ;
- **pleine pénétration** (§4.7.1) : la soudure vaut la pièce la plus faible. Le groupe
  reçoit trois lignes de gorge (bords ±t/2 à t/6, milieu à 2t/3 — poids de Simpson) qui
  rendent EXACTEMENT l'aire t·l et l'inertie l·t³/12 de la section de la pièce ; chaque
  point est vérifié au MÉTAL DE BASE, √(σ² + 3τ²) ≤ fy/γM0 (efforts de calcul) ou
  ≤ fy/γ_F (méthode ELS, efforts de service). Un groupe peut mélanger les deux : semelles
  à pleine pénétration et âme en cordons d'angle, chaque point selon son critère.
  L'écran dit aussi la gorge de cordon d'angle qui égalerait la pièce en traction
  (a ≥ 0,46·t en directionnelle, 0,57·t en simplifiée pour le S235 jusqu'à 16 mm ; au-delà, la f_y
  de la paroi à son épaisseur : 0,44·t et 0,54·t de 16 à 40 mm).

Bout à bout coplanaire (C7) : pleine pénétration → une soudure de gorge t vérifiée au métal
de base (σ = N/(b·t) + 6M/(t·b²), τ = V/(b·t)) ; pénétration partielle des deux faces → une
soudure de gorge p par face, gorge perpendiculaire à l'effort normal ; p₁ + p₂ ≥ t → pénétration
complète, la pièce gouverne ; pénétration partielle d'UNE seule face → la bande de C2 et de C3,
à (t − p)/2 du plan moyen où passent les efforts (§4.12 ; § 16, SOUD-01).

## 3 · Les deux méthodes et le switch

| | Eurocode (ELU) | Méthode ELS du bureau |
|---|---|---|
| efforts | de calcul (γG·G + γQ·Q) | de service, sans coefficient |
| critère | directionnelle : √(σ⊥² + 3(τ⊥² + τ∥²)) ≤ fu/(βw·γM2) et, en traction, σ⊥ ≤ 0,9·fu/γM2 (option nommée, désactivée par défaut : « plafond aussi en compression (convention interne, plus sévère que l'EC3) ») ; simplifiée en option : \|f\| ≤ f_vw,d·a | résultante \|f\| ≤ k·a avec k = 100 kg par mm de gorge et par cm de cordon (98,1 N/mm² à 9,81 N/kg) |
| acier | fu et βw de la pièce la plus faible (Tab. 4.1), γM2 = 1,25 (ANB) | — |
| équivalent affiché | le taux selon le bureau avec les mêmes efforts | f_vw,d/γ_F avec γ_F = 1,5 : 138,6 N/mm² = 141 kg/(mm·cm) pour le S235, et un bouton pour prendre cette valeur |

La carte RÉSULTAT de l'ÉCRAN donne toujours les quatre taux (directionnelle, simplifiée,
bureau, bureau avec k Eurocode) pour les mêmes efforts, la méthode choisie marquée ◀ : la
même console est « à 61 % » selon l'Eurocode et « à 156 % » selon la règle du bureau avec
des efforts ELU — c'est exactement ce que le switch rend visible. La NOTE, elle, n'imprime
que la méthode choisie (bandeau, vérification au point gouvernant avec ses formules, textes
de méthode de la page 2) : on choisit sa méthode, le rapport ne porte que celle-là. Les
points à trancher par le bureau (k, g, γ_F, γM2, longueur efficace, critère par défaut)
sont dans l'étude, §8.

## 4 · Les configurations

| Code | Cas | Jonction | Vues | Tronçons |
|---|---|---|---|---|
| C1 | Recouvrement : latéraux ± frontaux | angle | vue en plan (bout de A caché) · coupe A-A | latéraux |
| C2 | Jonction en T : une ou deux faces | angle / partielle ± renfort / pleine | coupe A-A (la jonction, N, V⊥, M) · vue en plan (l, V∥) | oui |
| C3 | Console fléchie : V à e, N ; support = aile d'un poteau du catalogue ou plat | angle / partielle / pleine | élévation (poteau vu de côté, V à e) · coupe horizontale (section réelle du poteau, la jonction) · vue de face | oui |
| C4 | Gousset en torsion : 1 à 4 côtés, point d'application ; support poteau ou plat | angle | vue en plan (V, H, N ⊙) · coupe A-A | oui |
| C5 | Platine d'about de profilé I/H du catalogue : semelles (une ou deux faces), âme, épaisseur de platine | semelles et âme chacune : angle / partielle / pleine | vue de face (section coupée, les six efforts) · élévation (platine, semelles, M_y, V_z, N) | semelles, âme |
| C6 | Tube CHS / SHS / RHS du catalogue sur platine | angle / partielle / pleine (pourtour) | vue de face (couronne hachurée) · élévation | pourtour |
| C7 | Bout à bout coplanaire : pleine ou partielle (p par face) | — | vue en plan · coupe A-A (chanfrein en X, ou les deux pénétrations et le talon) | — |
| C8 | Cordons libres : segments et arcs, continus ou par tronçons, passes, six composantes au point R ou en G (§ 11 : doublons, préréglages, deux plats) | angle ; les types des gabarits (partielle, pleine, bout à bout) que « Personnaliser » reprend | vue du plan de joint (chaînes nommées avec leur gorge, R, G) | par élément, ou sur une passe entière |

## 5 · Les schémas (le kit de dessin des assemblages)

Depuis le 05/11/2026 les schémas sont des SCÈNES du kit de dessin des assemblages
(`acier/soudures/schemas.py` sur `acier.assemblages.poutre_poutre.doubles_cornieres.schemas`,
le même générateur que les attaches poutre–poutre et poutre–poteau) — le premier jeu
« carrés et rectangles » du 04/11 ne tenait pas la comparaison avec les dessins
d'assemblage. Le trait est donc le même : pièces au trait fort, sections hachurées, lignes
de rupture là où une pièce continue, arêtes cachées en interrompu, profilés RÉELS du
catalogue (section en I avec ses congés, couronne d'un tube, aile d'un HEB), feuille de
cotation à rangées, noms des pièces, bandes de cordon en ocre à leur taille a·√2, symbole
de soudure EN 22553 (triangle « a 5 » pour un cordon d'angle, demi-V « s 6 + a 3 » pour une
pénétration partielle avec renfort, V « pleine pénétration »). Deux ou trois vues par
configuration (§4) : la vue du plan de joint montre les cordons TELS QUE CALCULÉS
(chaînes, tronçons, exclus en interrompu), une coupe ou une élévation montre la jonction
(triangles des cordons d'angle, chanfreins remplis, chanfrein K).

Les efforts sont en rouge dans le sens saisi : dans une vue du plan de joint, flèches V_x
et V_y, ⊙ / ⊗ pour N, vecteurs ⇒ pour M_x et M_y, arc pour M_z, et les valeurs dans un
bloc sous le dessin ; dans une coupe ou une élévation, chaque effort porte sa valeur.
◉ marque le point gouvernant avec son taux, G le centre des gorges, R le point de
référence. La boîte de vue englobe tout le corps : rien n'est coupé (une flèche, un
symbole, un nom de cordon) — `tests/test_soudures_schemas.py` le garde. L'écran les affiche
en SVG (vue principale sur la largeur, les autres côte à côte) ; la note peint les mêmes
scènes en vectoriel avec le peintre du kit (`rapport.peindre`).

L'encart « LA GORGE » (`dessin.py`) montre la section du cordon gouvernant — cordon
d'angle, pénétration partielle, ou pleine pénétration (la gorge est la section de la
pièce) — le plan de gorge en interrompu, σ⊥ sortante (traction) ou entrante
(compression), τ⊥, τ∥ et les valeurs.

![Les trois vues de la console et la platine à pleine pénétration](images/soudures_schemas_c3.png)

## 6 · L'écran

Barre d'outils (Accueil, cas, ＋, ⧉, 🗑️, Enregistrer, Ouvrir, 📄 Note, nom du cas) ; le
SWITCH « Eurocode (ELU) | Méthode ELS (bureau) » avec une ligne qui dit ce que chaque
position change ; à gauche le choix de configuration, le dessin, l'encart de la gorge et la
carte des taux ; à droite la carte RÉSULTAT puis cinq onglets à libellé fixe :
1 · Configuration (dimensions, profilé du catalogue, support — aile d'un poteau du
catalogue ou plat —, **jonction** « cordons d'angle | pénétration partielle | pleine
pénétration » avec les champs qui vont avec (gorge a ; pénétration p et renfort a_r ; rien
pour la pleine, qui dit l'équivalent en cordons d'angle), tronçons, nuances ; en C8 un
tableau éditable d'éléments), 2 · Cordons (chaînes, l_eff, propriétés du groupe),
3 · Efforts (sens du dessin, nature selon la méthode), 4 · Méthode (critère, γM2, k, g,
γ_F, bouton « prendre la valeur Eurocode », identification, textes de méthode),
5 · Détail (par point : f, σ⊥, τ⊥, τ∥, σ_c, η selon chaque méthode ; et les formules de la
méthode choisie au point gouvernant, écrites comme à la main). Trois formats (R1), clés
`sdr_`, JSON.

**Liaison état → widgets (`modules/liaison.py`).** Un widget à clé garde son identité d'un
rendu à l'autre et le navigateur garde sa dernière valeur tant qu'on ne la lui réassigne
pas : supprimer la clé ne suffit pas (défaut trouvé par les captures du 04/11/2026 : après
C3 → C6 la gorge affichait 5 alors que le calcul prenait 4 ; sur « Charges sur plancher »,
après « ＋ Cas », la portée affichait celle du cas précédent). Chaque widget est enregistré
avec son chemin dans le cas ; à tout changement d'état hors widget, les clés sont RÉÉCRITES
depuis l'état (dans un callback directement, depuis le corps du script au rendu suivant).
Le harnais AppTest ne voit pas ce défaut (pas de navigateur) : c'est le contrôle Playwright
de `tools/captures_soudures.js` (état « tube ») qui le garde.

## 7 · La note

**Au gabarit A3 des notes acier depuis le 13/12/2026 (NA4 4/7)** — le gabarit partagé `acier/note_a3/`, ses règles :
`docs/acier/NOTES_A3.md`. Le document : la garde (sans légende, le sommaire des cas), puis une note par cas, l'une après
l'autre ; A3 paysage. Page 1 d'un cas : à gauche la colonne grise du DESSIN — le croquis de l'écran (la scène,
`croquis.peindre` à l'échelle qui remplit la colonne, textes à 7 pt), puis l'élévation d'une pièce posée ou la coupe de
deux plats, et les hypothèses courtes ; deux colonnes de calcul : **1 Limites** (fu/(βw·γM2), 0,9·fu/γM2 ; fvw,d ; τadm ;
fy/γM0), **2 Cordons** (L déposée, Leff, a, passe, η de chaque cordon), **3 Groupe de cordons** (A, xG, yG, Ix, Iy, Ixy,
J — chacun avec ses valeurs ; les inerties d'un groupe à arcs par leur valeur et leur phrase, « intégrales exactes… »),
**4 Transport en G**, **5 Force par mm au point qui gouverne** (X, Y, b et c du hors-plan, q,F, q,M, q, |q|, |f| d'un
joint long), **6 Contraintes dans le plan de gorge** (σ⊥, τ⊥, τ∥), puis les vérifications numérotées de la méthode
(contrainte de comparaison et contrainte normale σ⊥ ; résistance du cordon ; force admissible du cordon ; pièce soudée),
chacune finie par η = Ed/Rd ; le **récapitulatif** (les vérifications, les dispositions vérifiées avec leur verdict, les
autres lectures en information, « Taux maximal … — dimensionnant : … ») et la **conclusion** (le verdict et chaque réserve
ouverte, nommée une fois, sa référence une fois). Chaque ligne est écrite par le moteur (`developpement.py`) et prouvée
par l'évaluateur indépendant (`tests/test_note_a3_substitutions.py`) ; les taux s'écrivent par la règle de l'écran des
soudures (`affichage.taux_texte` : deux décimales près de 100 %). Une page de calcul par cas aujourd'hui (deux au plus),
aucune page de plan (pas de planche à l'échelle). Sans les taux (`infos["sans_taux"]`, que le chemin du bouton transmet) :
aucun pourcentage, les points critiques du croquis restent marqués ◉. Ce que la note A4 avait et que l'A3 n'a plus : le
tableau A1 de tous les points (chaque cordon garde son taux dans le tableau des cordons), les lignes « bras » (dessiné au
croquis) et « bilans » (des résidus d'équilibre, prouvés par les tests du moteur) ; A2 est devenue les hypothèses et le
pied de page, A3 la ligne « En information, les autres lectures », A4 le sommaire de la garde.

**Relecture du lot (NA4 7/7)** — « Lot du 13/12/2026 » de `docs/acier/NOTES_A3.md` : σ⊥, τ⊥, τ∥ s'écrivent depuis q et le repère (n, t, e) du cordon
que le moteur donne (avant, « (q·n)/a = 250,7/10 » portait σ⊥·a) ; le chapitre des cordons porte ce que le moteur dit de
leur construction (un bout à bout « partielle » vérifié en pleine pénétration) ; un profilé a la correspondance de ses
efforts avec le repère du joint en tête du transport ; les hypothèses n'ont plus de « À confirmer » du module ; le plan
de gorge au point qui gouverne sous le croquis ; « dimensionnant : Contrainte de comparaison · haut, … ». Preuve :
`tests/test_note_a3_relecture.py` § 17.

**La forme du groupe (24/12/2026)** — un groupe de beaucoup de lignes de gorge (une pénétration partielle en a trois par cordon, chaque
tronçon les siennes) développé ligne par ligne dépassait sa colonne : la note ne sortait pas. Elle prend la première forme qui tient
(`note_a3_textes.formes`) : chaque ligne développée ; sinon les inerties par leur valeur et leur phrase, comme un groupe à arcs ; sinon A et
G aussi, les tronçons d'un cordon sur une ligne du tableau, les réserves semblables de plusieurs cordons en une. Ce qui tenait reste
développé. Limite connue : au-delà d'une vingtaine de cordons libres tous par tronçons, aux espacements tous différents, la note est
encore refusée, en le disant.

**Réponses du propriétaire du 13/12/2026 (lot NA5)** — « Lot du 13/12/2026 (NA5) » de `docs/acier/NOTES_A3.md`, décisions
3, 5 et 6 : les hypothèses indispensables seulement (le domaine, l'acier de référence, le hors-domaine), un récapitulatif
quand le document a plusieurs cas, les moments en « kNm » ; le taux près de 100 % à deux décimales reste à trancher.
Preuves : `tests/test_soudures_note.py`, `tests/test_note_soudures.py`, `tests/test_note_a3.py` § 14.

*Avant — refaite le 07/12/2026 (RS5, partie 2) : une note qui se lit comme une note faite à la main.* `acier/soudures/note.py`
(la mise en page, kit `ndc_pdf`), `note_calcul.py` (les lignes : chaque formule avec ses nombres substitués, son résultat
et son unité), `croquis.py` (le peintre PDF de la SCÈNE commune, `scene.py`). Par cas, A4 paysage :

- **la feuille** — le bandeau : le titre est **LA PHRASE de l'écran** (`api_web/soudures_phrase.py`, une composition :
  elle titre aussi le résumé du .stab — R2), la pastille (statut et taux du même `statut` que la carte), la ligne du
  référentiel figé (édition, ANB, fu, βw, γM2) et des actions : « actions de calcul du groupe entier », ou
  « ½ par plat (symétrie établie) · charge totale … · par plat … », ou « efforts de chaque plat » ; puis **1 croquis**
  (la scène, à l'échelle normalisée, « vu depuis +z » ; l'élévation d'une pièce posée, la coupe des deux plats ; la
  légende ne nomme que les symboles dessinés), **2 cordons** (L déposée, Leff, a, passe, η), **3 le groupe**
  (A = Σ a·Leff, G, Ix, Iy, Ixy, J — chacun avec ses nombres), **4 transport en G** (MG = MR + (R − G) × F, le bras,
  les bilans), **5 au point critique** (q direct + q moment = q, |q|, et b, c du hors-plan), **6 projection sur la
  gorge** (σ⊥, τ⊥, τ∥), **7 vérification EC3** (le critère de la méthode, puis la simplifiée au même point en
  rappel), la **conclusion** (libellé et taux — le taux s'écrit deux fois : la pastille et la conclusion —, les
  réserves ouvertes avec leur référence, ce qui est vérifié ici et ce qui ne l'est pas). La règle du bureau écrit
  son bloc 7 en « efforts de service » ; une hypothèse sans source s'écrit « à confirmer ». Aucune redondance : la
  méthode et l'acier une fois, les efforts une fois.
- **les annexes** — A1 TOUS les points vérifiés (les stations, poursuivies sur une page de suite s'il le faut — avant :
  le pire point de chaque cordon), A2 méthode, clauses, édition, ANB, sources (et l'acier de référence entier), A3 les
  quatre lectures, A4 les autres cas de la note.

Les nombres du croquis (G, bras, Mz,G, taux des points critiques) sont ceux du dessin de l'écran, mot pour mot :
`tests/test_soudures_scene.py` § 7 le prouve par un espion sur `scene.etiquettes`, la seule porte des deux dessins ;
`tests/test_soudures_note.py` garde les nombres du C du bureau, le titre = la phrase, η PDF = η carte ; le harnais
(P13) les relit dans le PDF que le bouton « Note PDF » du site télécharge. L'identification (ⓘ) du PDF est celle de la
note du site, comme dans tous les modules : la note des soudures n'en ajoute pas.

Les notes des trois cas du livrable (le C du bureau, deux plats symétriques à −65 kN au total, le montant CHS 88,9×4
sous Fx 1 kN à 1 000 mm) se refont par `S.telecharger(etat, "note_pdf", infos)` — le chemin du bouton.

![La note A3 du C du bureau (page de calcul)](images/soudures_note_p1.png)

## 8 · Les preuves

- `tests/test_soudures_moteur.py` (103) : décomposition contre la figure 4.5 (et le SIGNE :
  l'arrachement tend la gorge), console de l'étude (σ⊥ = τ⊥ = 95,5, τ∥ = 30, η 0,550 /
  0,665 / 0,94), torsion d'un cordon seul, recouvrement, T, platine (M/(h·b)), tube
  (N/périmètre, Bredt), bout à bout, βLw, conversions k ; chemins, chaînes, tronçons
  (positions, exclusion, refus), arcs ; CHS et SHS par tronçons, console par tronçons
  contre l'inertie à la main, espacement dépassé, cercle et demi-cercle libres, ancien
  fichier converti ; **types de jonction** : pleine pénétration N/(l·t) et 6M/(l·t²)
  exacts par les trois lignes de Simpson, fy/γ_F en ELS, pénétration partielle avec et sans
  renfort, règle du T §4.7.3, semelles pleines d'un IPE 200 (I exact), âme pleine, tube
  plein, gorge de pleine résistance 0,46·t / 0,57·t (S235 jusqu'à 16 mm), poteau du catalogue en support.
- `tests/test_soudures_schemas.py` (32) : les vues de chaque configuration (nombre, SVG
  valides, RIEN de coupé), ce qui doit s'y lire (profilé, cotes, symboles selon la
  jonction, point gouvernant, efforts, tronçons, exclus), le peintre PDF, la pureté.
- `tests/test_soudures_formules.py` (27) : chaque substitution imprimée redonne le résultat
  du moteur (≥ 150 substitutions sur quatorze cas × méthodes), les textes attendus, les
  critères en typographie mathématique.
- `tests/test_soudures_ecran.py` (52) : navigation, switch, source unique, huit
  configurations avec leurs champs de jonction, semelles pleines, cordons libres, cas
  multiples, JSON, Note, étanchéité des clés.
- `tests/test_soudures_note.py` (44) : treize notes sans débordement, contenus, scènes
  peintes, vérification au point gouvernant, page 2 de la méthode choisie, méthode ELS.
- `tools/captures_soudures.js` : cinq états × quatre largeurs, aucune exception ni
  débordement, dessin et encart visibles, pastilles attendues, gorge qui suit l'état.
- `tests/test_audit_soudures.py` (52) : les corrections de l'audit du 28/11/2026, une section
  par constat, l'ancien et le nouveau résultat dans l'intitulé de chaque contrôle (§ 10).
- `tests/test_soudures_recette.py` (273) : la recette chiffrée du cahier, ligne par ligne, contre un oracle écrit dans le
  test ; le tableau « cas / attendu / obtenu / écart / statut » est imprimé (§ 12).
- `tests/test_soudures_relecture.py` (713) : la relecture adverse — un SECOND oracle (quadrature, recherche ternaire),
  dix familles de cas, 40 tirages et leurs invariances, les huit défauts qu'elle a trouvés (§ 13).
- `tests/test_soudures_gestes.py` (96) : les gestes de l'écran rejoués comme le navigateur les envoie (la note relue avant
  chaque action), chaque constat du second audit et son recalcul à la main, la règle commune sur 93 natures de cas (§ 17).

![Écran PC](images/soudures_pc.png)

![Tablette, tube par tronçons](images/soudures_tablette_tube.png)

*Téléphone : `images/soudures_telephone_els.png` ; note A3, bout à bout (la pièce gouverne, §4.7.1) :
`images/soudures_note_c7.png`.*

## 9 · Couverture : ce que l'outil calcule, ce qu'il ne calcule pas

**Une seule règle couvre tous les cas** : un groupe de cordons dans UN plan de joint, six
composantes d'effort, répartition élastique, critère au point le plus chargé. Les huit
configurations ne sont que des constructeurs de groupe ; C8 (cordons libres : segments,
arcs, tronçons, côté de la pièce, gorge par élément) construit n'importe quel groupe plan.
Il n'y a donc pas de « cas spécifique à introduire à chaque fois » tant que la soudure
tient dans un plan.

| Couvert | Comment |
|---|---|
| cordons d'angle, continus ou par tronçons, retours d'angle | toutes les configurations |
| recouvrements longs (βLw, §4.11) | C1, et les cordons libres C8 qui le déclarent (`recouvrement` : oui ou non ; βLw relu à chaque calcul, cordon par cordon : § 17, SOUD-05) ; le gousset C4 garde βLw = 1 et le dit au-delà de 150·a (§ 10, SDR-16) |
| pénétration partielle, avec ou sans cordon de renfort, règle du T (§4.7.3) | jonction « partielle » (C2, C3, C5, C6), C7 |
| **pleine pénétration** : la soudure vaut la pièce, métal de base (§4.7.1) | jonction « pleine » (C2, C3, C5, C6), C7 |
| mélange dans un même groupe (semelles pleines + âme d'angle) | C5, chaque point selon son critère |
| profilés et tubes du catalogue, support = aile d'un poteau | C3, C4, C5, C6 |
| Eurocode directionnelle / simplifiée (efforts de calcul) et règle du bureau k·a (efforts de service) | le switch, γM2, k, g, γ_F modifiables |

**L'exemple du bureau — la cornière reconstituée de deux plats de 30 mm soudés à pleine
pénétration.** C'est la jonction en T (C2) avec t_B = 30, t_A = 30, jonction « pleine » :
le groupe reçoit la section 30 × l de l'aile rapportée, chaque point est vérifié au métal
de base √(σ² + 3τ²) ≤ fy/γM0 — sous N = 400 kN sur 200 mm, σ = N/(l·t) = 66,7 N/mm²,
η = 66,7/225 = 29,6 % (f_y = 225 N/mm² : S235 de 30 mm, 16 < t ≤ 40 mm, tableau 3.3 ANB) ;
sous un moment, σ = 6M/(l·t²) exactement. L'écran dit aussi ce que coûterait la
même résistance en cordons d'angle : a ≥ 0,44·t = 13,3 mm de chaque côté (directionnelle),
0,54·t = 16,2 mm (simplifiée), à la f_y de la paroi rapportée (225 à 30 mm) — ce qui est
précisément pourquoi on soude à pleine pénétration à 30 mm. Le cas se saisit, il ne
s'introduit pas ; la console (C3) et la platine (C5) ont le même choix de jonction.

| Pas couvert (V1) | Ce qu'on fait en attendant |
|---|---|
| groupes de cordons dans PLUSIEURS plans (une soudure sur les quatre faces d'un tube ET sur une platine perpendiculaire) | un cas par plan, les efforts partagés à la main |
| soudures en bouchon et en entaille (§4.3.3), cordons sur bords arrondis de profilés creux dans les nœuds de treillis (EN 1993-1-8 §7) | hors outil |
| fatigue (EN 1993-1-9), aciers au-delà du S460, acier inoxydable (EN 1993-1-4) | hors outil, dits dans « ce que l'outil ne fait pas » |
| pièces de moins de 4 mm, parois de profil creux de moins de 2,5 mm (EN 1993-1-3) | calculées par l'EN 1993-1-8, « à vérifier » (§ 16, SOUD-11) |
| vérification des PIÈCES assemblées hors de la pleine pénétration (section nette du gousset, voilement d'une platine, pression diamétrale) | les modules d'assemblage ou le calcul à la main |
| répartition plastique entre cordons | non : élastique (du côté sûr pour N et M ; pour l'effort tranchant de C5 et C6, réparti sur tous les cordons comme une pièce rigide, ce ne l'est pas toujours : § 10, SDR-05) |

## 10 · Audit du 28/11/2026

Un audit indépendant, chaque constat revu par un vérificateur adverse (les graves par deux), a relevé treize défauts à
corriger et six points qui demandent une décision du bureau. Chaque constat a été rejoué sur le code avant d'être
corrigé ; chaque correction est figée par `tests/test_audit_soudures.py` (52 contrôles, une section par constat,
l'ancien et le nouveau résultat dans l'intitulé), et chaque section **rougit quand on retire sa correction** (essai
fait sur les fichiers, sauvegardés puis remis : 13 retraits, 13 sections rouges ; seuls les contrôles « avant comme
après » restent verts, par construction).

### 10.1 Ce qui a changé (les non conservatifs d'abord)

| Constat | Ce qui change | Effet mesuré |
|---|---|---|
| **SDR-01** (critique) | une pénétration partielle sans renfort est posée DANS l'épaisseur de la pièce, la bande [face − p ; face] en trois lignes de Simpson (`cordon.lignes_bande`), au lieu d'une ligne de gorge p sur la FACE ; tube : la couronne [r − p ; r] (C2, C3, C5, C6 ; le garde-corps la reçoit par C3 et C6) | C2 l 200, t 10, p 4, N 40, M 1 : I_x 40 000 → 16 533 mm⁴, η 57,9 → 126,3 % ; p = 4,99 : 46,4 % (I_x = 3 fois le plat) → σ = 320 N/mm², celui de la pleine ; C6 CHS 48,3 × 3,2, p 3, M_y 0,5 : σ 92,3 → 111,4 N/mm² (couronne exacte 109,8) ; le sélecteur ne propose plus ★ p = 3 « qui tient » |
| **SDR-02** | L_rec ≥ 900·a (βLw,1 ≤ 0) : refus nommé « recouvrement trop long … §4.11 » ; un taux non fini n'est jamais « ok » (`etat._statut`), s'écrit « — » à l'écran, compte « calcul impossible » dans le statut de la note | C1 L_rec 4 500, a 5 : « ok », taux NaN → refus ; avant, l'écran levait ValueError et une note de deux cas se disait « Conforme » |
| **SDR-03** | p > t refusé (C2, C3, C5, C6, C7) ; p = t d'une face → pleine pénétration, la pièce gouverne (§4.7.1) ; le sélecteur ne propose plus de pénétration plus épaisse que la paroi | C7 t 12, une face, p 16 : 32,2 % → refus ; p 12, N 200 : 42,9 % → 47,3 % (= la pleine) ; C6 SHS 100 × 100 × 5, p 5, N 200 : 39,9 → 45,9 % ; C3 une face, p 10 : 52,1 → 61,6 % ; C7 N 600 : « 16 mm · 96 % » → aucune proposition |
| **SDR-04** | C5 en pénétration partielle des deux faces : la face intérieure des semelles en deux segments de ±(t_w/2 + r) à ±b/2, comme en cordons d'angle | IPE 200, p_f 3, M_y 30 : deux cordons de 100 mm → quatre de 35,2 mm, η 84,5 → 95,2 % (bande comprise) ; avec renfort 3 : segments < 6a exclus, 47,7 → 80,3 % |
| **SDR-07** | « DÉPASSÉ en compression ou en cisaillement » entre 12 t et 16 t ; libellés « 12 t en compression ou cisaillement » (moteur, méthode, note) ; la borne 0,25·b et les 0,75·b d'extrémité dites non contrôlées | C2 l 250, 2 × 50, V∥ 50 : espacement 150 > 120, rien → avertissement, et « à revoir » dans la conclusion de la note |
| SDR-09 | l'aide de M en C7 : « > 0 : tend le bord y < 0, en bas du dessin » | le moteur tend bien y < 0 (σ⊥ = +222,2 au point « bas » sous M 10) |
| SDR-10 | le texte de f_u dit « S355 (fu 490) (lue comme S355JR) » ; le nom et f_u = 470 restent (décision écrite, docs/site/BIBLIOTHEQUES.md) | — |
| SDR-11 | page 1 de la note : « tenir » se compte en lignes (un nom replié compte deux) ; au-delà, le pire point de chaque cordon | C6 SHS 100 × 100 × 5 par 4 × 40 : note refusée (7 pt) → produite en taille normale |
| SDR-12 | note : « (−157,9)² », composantes et I_x, I_y à une décimale comme leurs lignes, « max(60,7 % ; 40,8 %) », titres de blocs raccourcis et entiers, titres de vues dans leur casse, cartouche replié sur trois lignes au lieu d'être coupé (les nuances dans la case ACIER), « Aw », « fvw,d », « γF » sans souligné dans le texte courant (`formules.ecrire`) | les notes C3, C5, C7 : plus aucun titre ni cartouche coupé |
| SDR-14 | « cordon 1 : longueur nulle (P1 = P2) » au lieu de « vecteur nul » ; le refus d'une jonction soudée d'une seule face dit le moment M_x et l'excentricité t/2 (§4.12, « souder les deux faces ») ; |f| = |f|₁/βLw écrit ; sens positif de V_z, V_y (C5, C6) ; un arc de rayon ≤ 0 refusé | C1 L_rec 1 000 : « |f| = √(43,29² …) » → « |f|₁ = 40,4, |f| = 40,4/0,933 = 43 N/mm » |
| SDR-15 | SOUDURES_SITE (la note PDF est sur le site), SOUDURES_ETUDE §2.1 (n_t = (u_B − u_A)/√2) | — |
| SDR-18 | vecteurs d'un cordon et propriétés d'un groupe calculés une fois, produits vectoriels écrits à la main : mêmes nombres, sortie du sélecteur identique à l'octet | sélecteur [CHS] de C6 : 2,3 → 1,0 s ; profilés SHS : 1,6 → 0,9 s (CPython, machine chargée) |
| SDR-19 | un NaN brut du JSON est « Nombre illisible » (`api_web/soudures._nombre`) ; `resume.gouvernant` documenté texte brut, comme tous les modules | avant : ValueError dans la réponse du routeur |

Effet de bord voulu de SDR-01 : une jonction en T à pénétration partielle soudée d'UNE seule face sous N se calcule
(la bande a sa propre inertie : N, appliqué au plan moyen, est excentré de t/2 − p/2) au lieu d'être refusée
« cordons alignés » ; C2 t 10, p 4, N 40 : η = 106,1 %.

Les attentes des suites existantes qui ont changé — le harnais **suit** (il décrivait l'ancien calcul ou l'ancienne
écriture), la raison en commentaire à côté : `test_soudures_moteur` (C6 partielle : la couronne, plus le pourtour
extérieur), `test_soudures_note` (l'écriture des formules, « Aw », la casse des vues), `test_note_soudures` (« Vx » de
la ligne des efforts réduits). La photo `tests/reference_refonte/soudures.json` est regelée (le texte de la vue
Méthode). Aucun test de parité avec l'écran Streamlit ne change : deux retouches qui l'auraient rompu sont restées
à la note (ci-dessous). `site/web/moteur/moteur.zip` est à reconstruire.

### 10.2 Audit du 28/11/2026 — choix à trancher par le bureau

Rien de ce qui suit n'est codé ; chaque point porte son effet mesuré sur le moteur actuel et la décision à prendre.

- **SDR-05 · effort tranchant de C5 et C6 réparti sur tous les cordons (pièce rigide).** IPE 200, a_w 4, a_f 5,
  V_z 200 : 32,3 % (τ∥ âme = V/A_w = 67,2 N/mm²) ; l'âme seule : 75,6 % (×2,3). HEB 300, a_f 6, a_w 4, V_z 644
  (= V_pl,Rd) : 38,3 % « ok » contre 186 % l'âme seule. C6 SHS 100 × 100 × 5, V_z 100 : 31,1 % contre 70,8 % (parois
  parallèles à V) ; CHS 114,3 × 5 : 33,5 % contre 67,0 % (flux V·sinθ/(πR)). Le taux dépend aussi du signe de V_z
  (C5, M_y 30 : 67,8 % pour +60, 62,4 % pour −60). Le pied de poteau du site fait reprendre V par les seuls cordons
  d'âme. *Décision :* garder la pièce rigide, ou faire reprendre V_z par l'âme (V_y par les semelles) et, en C6, V par
  les parois parallèles (ou le flux d'un rond) ; à défaut, un avertissement « âme seule : η = … ».
- **SDR-06 · « retours d'angle exécutés » coché par défaut en C5**, seul cas où P-5 (l − 2a par défaut) ne vaut pas.
  IPE 200 par défaut : 67,8 % ; décoché : 110,4 % (les cordons intérieurs de 25,2 mm sortent) ; retours réalistes
  (intérieurs l − a, âme l − 2a, monté en C8) : 72,5 % ; contour continu complet (congés comptés) : 56,3 %. *Décision :*
  garder le défaut en l'écrivant (« cordon continu tout autour du profilé ») dans P-5, l'aide et la note, ou le décocher.
- **SDR-08 · gorge d'une pénétration partielle avec renfort prise égale à p + a_r.** Avec p mesuré dans l'épaisseur
  (la convention du dessin et de la règle du T), la distance racine–face vaut p/√2 + a_r (ou √(p² + 2a_r²)) : C2
  t 20, p 6 + a_r 3, N 200 : gorge 9 → 7,35 mm, η 21,8 → 26,7 % (×1,22, au plus √1,5). *Décision :* la définition de p
  (profondeur du chanfrein, ou le long de la bissectrice) et la gorge qui s'en déduit ; l'écrire dans l'aide.
- **Place de la gorge avec renfort (reste de SDR-01).** Le cordon de renfort de gorge p + a_r reste posé à la face,
  comme tout cordon d'angle : C2 t 10, p 4 + a_r 3, N 40, M 1 : I_x = 65 100 mm⁴ (3,9 fois le plat), η = 36,2 %, contre
  126,3 % sans renfort pour la même pénétration. Le §4.5.3.1(3) concentre la gorge à la racine (t/2 − p). *Décision :* la
  position de la gorge d'un cordon à pénétration profonde (face, centre, racine).
- **SDR-16 · βLw (§4.11) jamais appliqué au gousset C4 ni aux cordons libres C8.** C4 b_x 1 000, deux cordons de
  1 000 mm, a 5, H 300 : 14,6 % (βLw = 1) au lieu de 15,6 % (βLw,1 = 0,933) ; H 2 000 : 97,2 % « attention » en C4,
  104,1 % NON CONFORME pour le même joint saisi en C1 (rapport 1/βLw). *Décision :* la longueur L_j d'un gousset (le
  sens de l'effort ; la torsion), et une case « recouvrement long » avec L_j en C8. *Depuis le 24/12/2026 :* les cordons libres posent la
  question (§ 17) ; le gousset garde βLw = 1, et le gabarit comme son cas « personnalisé » écrivent « βLw (§4.11) non appliqué » dès
  qu'un côté soudé dépasse 150·a.
- **SDR-13 · le sélecteur de gorge au-delà de la pleine résistance de la pièce.** C3 par défaut, V 250 : « La plus
  petite gorge qui tient : 18 mm · 94 % » sur un plat de 10 mm, alors que a_pleine = 4,6 mm et que le plat lui-même est
  à 562,5/235 N/mm² ; C5 a_f 6 (cordons intérieurs exclus) : aucune étoile sur a_w, bien que l'âme tienne. *Décision :*
  dire « au-delà de a = 4,6 mm la pièce gouverne : à vérifier dans son module », et ne compter dans « tient » que les
  exclusions des cordons que le paramètre nourrit.
- **SDR-17 · longueur efficace d'une pénétration partielle.** Sans renfort, longueur entière (retours forcés) ; avec
  renfort, l − 2(p + a_r) si « retours » n'est pas coché : C2 p 4 + a_r 3 : l_eff 186 (36,2 %) ou 200 coché (33,7 %) ;
  sans renfort : 200. *Décision :* une seule règle pour les deux variantes (ou les talons écrits dans les hypothèses),
  et la case « retours » montrée seulement là où elle agit.
- **Écriture de l'écran du site (reste de SDR-12).** L'écran garde les termes d'un « max(η_c, η⊥) » en fraction et
  « 31,58 », « 4,75 » dans σ_c et J : la parité des nombres avec l'écran Streamlit (tests/test_api_web_soudures.py,
  section B) et les photos de l'écran du garde-corps, qui reçoit les mêmes formules, l'imposent. Seule la note les
  écrit en pourcentage et à une décimale (`formules.ecrire`). *Décision :* changer les substitutions du moteur avec le
  garde-corps (et sa photo) ; les symboles des formules imprimées (« lim_c », « f_u ») gardent leur souligné, faute de
  composer les substitutions en texte riche comme la note du garde-corps.
- **SDR-18 · la cible de 0,3 s du sélecteur de tube** n'est pas atteinte (1,0 s) sans changer ce qu'il montre : chaque
  ligne porte son taux, donc chaque tube est recalculé. *Décision :* calculer seulement les lignes visibles (les autres
  sans pastille) ou le faire en tâche de fond.

Incertains et réfutés : aucun dans le lot de l'audit.

## 11 · Doublons, mécanique exposée, deux plats, référentiel, préréglages, migration (04/12/2026)

*Chantier RS4, part 3. Preuves : `tests/test_soudures_doublons.py` (40), `tests/test_soudures_mecanique.py` (55, un oracle de
Simpson écrit dans le test), `tests/test_soudures_migration.py` (37, sur de vraies notes v1 faites avec le code d'avant :
`tests/donnees/soudures_v1/`, et leur fabrique `fabriquer_v1.py`).*

**Doublons (constat 1).** Deux copies du segment (0 ; −100) → (0 ; +100), a 5, V_y −250 kN donnaient 63,31 % « conforme »
au lieu de 126,61 %. Les cordons libres sont comparés sur leur géométrie VRAIE et leurs portions DÉPOSÉES (tronçons
compris) : segments sur la même droite, arcs sur le même cercle (à travers 0°/360°, dans les deux sens), une longueur
commune > 0,001 mm ; une jonction par un bout n'est pas un doublon. Même face → verdict INTERROMPU (« à corriger », aucun
taux), la portion commune et deux propositions calculées (garder un seul ; fusionner, refusée si les gorges diffèrent).
Côtés opposés → « deux faces d'un même plat ? », sauf `paire` déclarée ; deux `piece` ou deux `face` distinctes → admis.
Une copie reprend les étiquettes de son modèle : elle reste un doublon.

**Mécanique exposée** (`mecanique.py`, tirée du calcul, sans second calcul de résistance) : le transport une fois, la
ligne de charge et son bras, le hors-plan (axe neutre, côté tendu), q direct + q moment aux points critiques — TOUS les ex
æquo (le C du bureau : ses deux pointes libres, quel que soit l'ordre de saisie) —, des stations par cordon, les bilans
∫q = F et ∫(P − G) × q = M_G en formes fermées (résidus normalisés ≤ 10⁻⁹ ; un couple pur a une échelle de forces M/ρ),
les résultantes F_x, F_y, F_z de chaque cordon et de chaque chaîne, et leur moment en G.

**Deux plats.** `params["deux_plats"]` : « symetrie » (déclarée : `symetrie_etablie`) — chaque plat sous ½ F_x, ½ F_y,
½ M_z, admis seulement si F_z = M_x,G = M_y,G = 0 (au centre des gorges) ; sinon « à corriger » et la proposition des
efforts de chaque plat (½ dans le plan, le hors plan à l'utilisateur) ; « par_plat » — chaque plat sous ses actions, le
plus grave gouverne. Le résultat dit la charge totale ET la charge par plat. Sans réglage, aucun ÷ 2. « Personnaliser »
ôte le réglage : un cas par plat, sous la charge de ce plat (§ 17, SOUD-19).

**Référentiel figé.** Chaque cas garde `referentiel` = {édition, annexe} (2005 + AC:2009 et l'ANB par défaut ; une note
v1 reçoit l'édition 2005). L'édition 2024 se choisit, « applicabilité à confirmer : ANB et transition » : une réserve
ouverte, le calcul de 2005. Le résultat dit nuance, épaisseur et produit des deux pièces, f_u, β_w, γM2, ce qui reste
« à confirmer » (le plafond σ⊥ sur l'ANB, l'édition 2024, k et k·g/10 du bureau), la lecture indicative f_vw,d/γF
DISTINCTE, et le hors domaine (groupe non coplanaire, fatigue, pièces flexibles).

**Préréglages et « Personnaliser ».** Sept tuiles C8 (une ligne, deux parallèles, C ouvert à gauche ou à droite,
rectangle, tube du catalogue — pourtour, arcs par centre ou départ et longueur ou balayage, « × 2 opposés », faces et
coins —, contour de profilé I/H en une passe fermée) ; chaque bord candidat est un élément (`id`, `actif`) ; régénérer
garde l'état de chaque bord ; une tuile garde la charge (le torseur du joint, au même point) et la méthode.
`personnaliser(cas)` : C1 … C7 → C8, mêmes G, J et quatre lectures à 10⁻⁹ près (28 gabarits et variantes testés ;
refus nommé : la pleine pénétration d'un tube carré). Les cordons libres savent pour cela les types de soudure des
gabarits (`soudure` : angle, partielle, pleine, bout, bout_pleine ; `t`, l'épaisseur de la pièce : § 17, SOUD-02 et 06), les tronçons d'une passe entière
(`params["passes"]`), le recouvrement long (`recouvrement` : oui ou non, § 17), les produits
des pièces (`produit_A`, `produit_B`) et le gabarit d'origine (`gabarit`, pour le dessin). Une pleine pénétration de
cordons libres sans l'épaisseur des pièces (`tA`, `tB`) est REFUSÉE en le nommant : sa limite f_y dépend de l'épaisseur
(avant ce refus, une exception sans verdict). L'étiquette d'une chaîne dit la gorge de la SOUDURE
(`affichage.gorge_soudure` : t, p ou a — une pénétration partielle p = 6 écrivait « a 4 », le poids de sa ligne du milieu).

**Migration .stab.** `etat.VERSION = 2`. Une note v1 se lit, chaque cas reçoit `origine` = {version 1, conventions} — les
conventions de la v1 qui le touchent : plafond |σ⊥|, statut lu sur le seul taux, taux à l'entier (toujours) ; arcs en cordes
de 15°, tube rond en 24 cordes ou coins en 4 cordes, pleine pénétration du tube en une ligne, espacement « dépassé »,
doublons non détectés, hors-plan d'un groupe en ligne oblique (selon le cas). Aucune clé n'est ôtée ; une version plus
récente que le moteur est refusée. L'écran garde les clés v2 des cordons libres (avant, sa relecture les jetait).

**Le contrat de `etat.verifier(cas)`** (N, mm, N·mm, N/mm, N/mm² ; repère du joint direct ; traction positive) — en plus des
clés d'avant (`points`, `cordons`, `chaines`, `proprietes`, `comparaison`, `gouvernant`, `taux_max`, `messages`, `acier`,
`resistances`, `pieces`, `efforts`) :

| clé | contenu |
|---|---|
| `statut`, `libelle`, `controles`, `portee` | le statut (`controles.STATUTS`), son libellé, les contrôles par famille, la phrase de portée |
| `taux_texte`, `bande` | l'écriture unique du taux et sa bande de couleur (`affichage`) ; None sur un verdict interrompu |
| `torseur` (= `torseur_G`) | `R`, `G`, `F`, `M_R`, `R_moins_G`, `transport` = (R − G) × F, `M_G`, `en_G` |
| `ligne_charge` | None, ou `point`, `direction`, `pied`, `bras` (mm, signé : bras × \|F\| = part du transport dans M_z,G), `force` |
| `hors_plan` | None, ou `s0` = F_z/A, `b`, `c` (s = s0 + b·X + c·Y, N/mm² par mm de gorge), `axe_neutre` [P1, P2], `vers_traction` |
| `critiques` | TOUS les points ex æquo du plus grand taux : `id` (indice dans `points`), `cordon`, `chaine`, `s`, `position`, `nom`, `bout_libre`, `point`, `q_direct`, `q_moment`, `q`, `q_n`, σ⊥, τ⊥, τ∥, `taux` {choisie, directionnelle, simplifiee, bureau, bureau_equiv}, `beta_Lw` |
| `stations` | par cordon de calcul : `cordon`, `chaine`, `element`, `s`, `point`, `q_direct`, `q_moment`, `q`, `q_n` (3 par segment, 5 par arc) |
| `echelle_q` | l'échelle commune des flèches (1, 2 ou 5 × 10ⁿ N/mm) |
| `bilans` | `F`, `M_G`, `F_integre`, `M_G_integre`, `force`, `moment` (résidus normalisés), `echelle_force`, `echelle_moment`, `ok`, `beta_Lw` |
| `cordons[i]`, `chaines[i]` | + `F_integre`, `M_G_integre`, `q_max` ; un cordon + `element` (l'élément saisi d'origine) |
| `elements` (C8) | une ligne par élément saisi, actif ou non : `index`, `nom`, `type`, `actif`, `passe`, `a`, `soudure`, `piece`, `face`, `paire`, `id`, `l_depose`, `corde`, `balayage`, `l_eff`, `taux`, `q_max`, `F_integre`, `M_G_integre`, `cordons` |
| `doublons` (C8) | `elements` [i, j], `noms`, `nature` (doublon, question, admis), `raison`, `type`, `portions` [{debut, fin, longueur, arc}], `longueur`, `debut`, `fin`, `garder_un` {retire, garde, statut, taux}, `fusion` {possible, raison, element, statut, taux}, `deux_faces` {paire, statut, taux} |
| `cordons_saisis` | sur un verdict interrompu par un doublon : les cordons de calcul utiles, la MÊME ligne que `cordons` sans `taux`, `position`, `f_max` (`etat._ligne_cordon`) — le dessin y trace les mêmes bandes |
| `deux_plats` | None, ou `mode`, `libelle`, `refus`, `total` {efforts}, `par_plat` [{nom, efforts, statut, taux_max}], `gouverne`, `proposition` |
| `referentiel` | `edition`, `texte_edition`, `annexe`, `texte_annexe`, `applicabilite`, `fu`, `bw`, `gamma_M2`, `nuance_ref`, `piece_fu`, `pieces` {A, B : nuance, t, produit, fu, fy}, `methode`, `a_confirmer`, `hors_domaine`, `bureau`, `lecture_indicative` |
| `noms_axes` | les noms des axes du joint (x, y, z ; X, Y, Z ; u, v, n selon la pose) |
| `origine` | None, ou {`version` : 1, `conventions`} (une note migrée) |

## 12 · La recette § 6 du cahier (04/12/2026)

*Chantier RS4, part 4. `tests/test_soudures_recette.py` : chaque ligne du tableau § 6 contre un ORACLE INDÉPENDANT écrit
dans le test — formes fermées des segments et des arcs, maximum cherché sur l'arc (2 001 points puis section d'or), bilans
par Gauss-Legendre, écriture publiée du taux. Aucun attendu n'est tiré du moteur ; la géométrie est une donnée écrite une
fois, que le moteur reçoit telle quelle et que l'oracle traduit.*

**Résultat.** 273 lignes, aucun écart du moteur. Tolérances du cahier : segments 10⁻⁶ (mesuré ≤ 5·10⁻¹⁵), arcs et maxima
10⁻⁴ (mesuré ≤ 6·10⁻¹³), bilans normalisés 10⁻⁹ (mesuré ≤ 1,4·10⁻¹⁴). Chaque valeur publiée par le cahier (arrondie à 4 à
6 chiffres) est retrouvée par l'oracle à son dernier chiffre. S'y ajoutent 51 groupes et 30 passes tirés au hasard (graine
fixe, segments, arcs trigonométriques, horaires et fermés). La recette rougit quand on remet un défaut d'avant : plafond
|σ⊥| (6 rouges), transport doublé (90), inerties d'arc fausses de 0,1 % (33), doublons non détectés (20), taux toujours à
une décimale (6), pièce vue du mauvais côté (σ⊥ et τ⊥ échangés : 26).

**Ce qu'elle fixe en plus du tableau** : le même C par le gabarit C4 ; le torseur saisi en G (C8 et C6) ; la décision à
99,96 % et 100,04 % et son écriture à deux décimales dans le résultat, à l'écran et dans le PDF ; le PDF d'un doublon
(« À CORRIGER », aucun taux) ; σ⊥ signé dans le PDF, en compression et en traction ; un arc parcouru dans le sens horaire
(côté −1) ; deux cordons en croix (pas un doublon) ; un rectangle d'une passe fermée ; le miroir d'un groupe qui a un arc
(la lecture depuis l'autre face) ; la note sauvée puis rouverte ; une note v1 recalculée.

**Le contrat de `verifier`, en complément du § 11.**
- Unités : mm, N, N·mm, N/mm, N/mm² ; un taux est une fraction (1,0 = 100 %), écrit par `taux_texte` seulement ; les angles
  en degrés (`arc`, `position` « θ = 110,6° »).
- Signes : repère du joint direct (C6 : u, v, n de la pose, nommés par `noms_axes`) ; F = (V_x, V_y, N), N > 0 arrache la
  pièce ; M_x > 0 tend Y > 0, M_y > 0 comprime X > 0, M_z > 0 tourne dans le sens trigonométrique vu de +z ; q est la force
  que la pièce rapportée transmet au cordon (∫q ds = +F ; vue de l'autre pièce, −q) ; σ⊥ > 0 en traction ;
  `ligne_charge.bras` > 0 quand la force tourne dans le sens trigonométrique autour de G.
- Présence selon le statut : calculé (conforme, non conforme, à vérifier) → toutes les clés ; interrompu (à corriger) →
  `taux_max`, `taux_texte`, `bande`, `gouvernant` à None, `points`, `cordons`, `chaines`, `critiques`, `stations` vides,
  `cordons_saisis` et `doublons` ou `deux_plats` à la place, ni `torseur`, ni `bilans`, ni `proprietes`, ni `elements` ;
  impossible → le premier message « Refus : … » dit pourquoi, ni `proprietes`, ni `torseur`, ni `bilans`.
- Formes : `points[].point` a trois composantes (z = 0), `critiques[].point` et `stations[].point` deux ; `efforts` et
  `methode` sont des objets Python, pas du JSON : l'écran et la note lisent le torseur (`torseur`) et la méthode du cas.

## 13 · La relecture adverse (04/12/2026)

*Chantier RS4, part 5. `tests/test_soudures_relecture.py` : un SECOND oracle, indépendant du moteur et de celui de la
recette — les propriétés par quadrature de Gauss-Legendre (pas de formes fermées), le maximum de chaque lecture par un
échantillonnage dense puis une recherche ternaire (le moteur : formes trigonométriques et section d'or), la géométrie des
gabarits écrite d'après leur description.*

**Ce qui a été comparé, sans écart du moteur** (taux ≤ 1,2·10⁻¹¹ relatif — les maximums d'arc —, propriétés ≤ 3·10⁻¹⁵, bilans normalisés ≤ 2·10⁻¹⁴) : un arc ouvert à cheval
sur 0° sous V_x + M_z et ses cinq saisies équivalentes ; un groupe asymétrique à gorges 8/5/6/4 en flexion biaxiale (ordre,
sens, torseur en G) ; les doublons (segment à l'envers, arcs horaires à travers 0°, fusion, cercle + arc, tronçons, passe) ;
la compression signée en directionnelle (77,78 % ; 108,03 % tendue), simplifiée (134,72 % dans les deux sens) et le plafond
qui gouverne du côté tendu d'une flexion ; un CHS 168,3 incliné sous charges du chantier, trois poses, trois bases
quelconques, les tronçons ; un RHS 200 × 100 × 8 à coins arrondis en torsion (|q|max = a·T·(|C| + r_o)/J) et un SHS formé
à froid ; deux plats symétriques ; le seuil de 100 % ; les gabarits C3 et C5 ; 40 tirages au hasard et leurs invariances
(hors du dépôt : 400 tirages, 6 790 lignes).

**Huit défauts trouvés, corrigés** (chacun rougit la suite quand on retire sa correction) :

| | défaut | avant | après |
|---|---|---|---|
| D1 | le premier tronçon d'une passe FERMÉE centré au point du contour le plus proche de (0 ; y_max) : le résultat dépendait de la position du dessin (`libres.point_haut`) | carré de 200, 4 × 60 mm, V_x 20, M_z 3 : 22,02 % à l'origine, 17,66 % translaté (côté non sûr) | 22,02 % partout, = l'oracle |
| D2 | une passe étiquetée ne se suivait que dans l'ordre de la liste (`libres.passes`) | le C du bureau d'un trait saisi haut, bas, verticale : deux passes en silence, 460 mm, 21,69 % | 480 mm, 20,51 % dans tout ordre et tout sens ; des morceaux non contigus sont dits |
| D3 | `elements[].l_eff` d'une pénétration partielle ou pleine additionnait les trois lignes de Simpson | 600 mm pour 200 | 200 mm (`mecanique.l_eff_soudure`) |
| D4 | les retours d'angle d'un arc ignorés | 38 mm d'arc, a 4, retours : l_eff 30 | 38 |
| D5 | la formule η de la note PDF à une décimale (`formules.morceaux`) | CHS à 99,96 % conforme et à 100,04 % non conforme : « … = 100,0 % » | « 99,96 % », « 100,04 % » (`taux_texte`) |
| D6 | les tronçons d'une passe donnés à son PREMIER élément | carré : 4 tronçons sur le premier côté, rien sur les autres | un tronçon par côté (`libres.element_porteur`) |
| D7 | la même cause dans les doublons : deux éléments d'une passe soudée par tronçons jamais comparés | passe aller-retour de l'autre côté, 160 mm superposés : « à vérifier » 10,48 % | « à corriger », la question « deux faces ? » |
| D8 | un cordon libre plus long que 150·a : rien sur le §4.11 (la réduction βLw d'un recouvrement, que le dessin ne dit pas) | deux cordons de 1 200 mm, a 5, V_x 300 kN : « conforme » 12,13 % ; en recouvrement βLw,1 = 0,88 → 13,78 % (0,4 pour 3 m : × 2,5) | « à vérifier », la question posée (`controles.joint_long`) ; recouvrement déclaré : βLw ; déclaré absent (`recouvrement: false`, que le moteur lit — l'écran « phrase » l'écrit depuis la carte et `api_web.soudures.controler_cas` l'accepte, 07/12/2026) : la question tombe ; un contour de tube ou de profilé n'en a pas (la règle d'aujourd'hui : § 17, SOUD-05, 16 et 20) |

**Soupçons infirmés** : aucun non-conservatisme du calcul lui-même (transport, hors-plan, I_xy, repère tournant des arcs,
plafond signé, bilans) ; aucune dépendance à l'ordre ni au sens de saisie des éléments sans passe ; le pas du dessin
n'agit sur rien ; les clés v2 traversent l'écran et le JSON sans perte ; aucun texte ne dit encore « |σ⊥| » ou « cordes
de 15° » hors des rappels historiques.

**Limites ouvertes** : un arc ouvert à pénétration partielle est raccourci de p à ses bouts, un segment ne l'est pas
(côté sûr ; convention à trancher) ; deux tracés parallèles à plus d'un micron l'un de l'autre ne sont pas un doublon
(tolérance de saisie, pas de « presque doublon » ; à trancher).

**Fermées le 07/12/2026 (RS5, partie 2)** : le flux d'une soudure à pénétration est celui de la soudure ENTIÈRE —
`q_max`, les stations et les flèches somment ses trois lignes de calcul (`mecanique.soudures_entieres` : 199,44 N/mm au
lieu de 132,96 sur le cas de `tests/test_soudures_mecanique.py` § 8) ; le point critique et ses contraintes restent ceux
de la ligne de calcul qui gouverne (σ⊥, τ⊥, τ∥ par ligne : la vérification ne change pas) ; chaque point porte q direct +
q moment = q ; la bande « efficace » d'un cordon est le segment que le moteur nomme (`efficace`), les bouts non efficaces
se voient ; une passe coupée en morceaux non contigus est dite sur la carte, nommée sur le dessin (« passe … · 1/2 ») et
dans la note ; tous les ex æquo sont nommés ; « aucun cordon utile » dit ce qui manque ; le transport s'écrit avec le
signe moins typographique (« 0 − … ») ; la note du garde-corps écrit le taux de sa soudure par `affichage.taux_texte`,
comme la carte (`tests/test_garde_corps_note.py`, section RS5).

**Fermées le 07/12/2026 (RS5, partie 4 : la relecture de l'écran)** — un défaut NON CONSERVATIF : la gorge saisie d'un
tube ou d'un profilé (préréglages « cercle et arcs », « contour de profilé ») était écrite dans la phrase et ignorée par le
calcul — `prereglages.regenerer` reprenait la gorge de l'ancien élément. CHS 88,9×4, Fx 1 kN à 1 000 mm, a 3 : 15,6 %
publiés (a 4 calculé, A_w 1 117 mm²) au lieu de 20,9 % (A_w 837,9 mm²) ; les gorges proposées affichaient toutes le même
taux. La gorge d'un tube ou d'un profilé est une DIMENSION (« a », « a » de chaque arc ; `prereglages.ETAT_BORD_TUBE`) ;
un plat garde la gorge de chaque bord. Preuve : `tests/test_soudures_phrase.py` § 9 (rougit si l'on remet l'ancienne
reprise). S'y ajoute `configurations.base_depuis_axe` : l'orientation libre d'un joint donnée par son axe (la base directe
u, v, n ; les poses nommées en sont des cas, au bit près).


## 14 · Les écritures du lot DH (18/12/2026)

**Les nombres du moteur, à la française dès la composition** (décision du bureau du 17/12/2026). Le moteur composait ses
messages, ses contrôles, ses refus et ses notes au point (« direction (1.00 ; 0.00), M_x = 1.00 kN·m », « gorge 2.5 mm »,
« 37.5 mm en commun », « N = +5.5 kN », « l = 500.5 mm ») et l'écran les rattrapait après coup (`api_web.soudures.texte_fr`) ;
la note, elle, les imprimait tels quels. Il les écrit désormais au moment où il compose, par `affichage.py` sur
`acier/formats.py` (appelé, jamais modifié) :
- `nombre(x, nd)` : un résultat à `nd` décimales (« M_x = −1,50 kN·m », « βLw = 0,850 ») ;
- `saisie(x)` : une saisie telle que tapée, trois décimales au plus (« tronçons de 37,5 mm », « a = 2,5 ») ;
- `ecart(x, limite)` : une valeur comparée à une limite — écrite comme une saisie, sauf quand cette écriture tomberait sur
  celle de la limite : alors avec les décimales qui les départagent (`f_ecart`) — « l − 2a = 29,996 mm < 30 mm », jamais
  « 30 mm < 30 mm » ; de même la gorge sous 3 mm, l'espacement au-delà de la fig. 4.1, l > 150·a, L_j ≥ 900·a, p > t.
  Au-delà des six décimales de `f_ecart`, `ecart` en ajoute jusqu'à dix (`DECIMALES_ECART` ; constat de relecture du
  18/12/2026 : une gorge tapée 2,9999999 mm s'écrivait « 3,000000 mm » contre 3 mm, et « a = 3 » dans le message du
  cordon qui ne compte pas, qui passe aussi par `ecart`) ; le refus d'une gorge sous 1 mm ne nomme plus l'écran
  Streamlit. Depuis le lot DH, étape 4 (reliquat 49), la VALEUR écrite est comparée à celle de la limite au MÊME nombre
  de décimales (`_valeur_ecrite`) : 2,999999 contre 3 s'écrit « 2,999999 » (l'ancienne condition en ajoutait un zéro,
  « 2,9999990 »), −1e-7 contre 0 « −0,0000001 » (jamais « −0,000000 », égal à sa limite), 2,9999995 contre 3
  « 2,999999 » ; trois cas et deux mutations dans `tests/test_soudures_francais.py` ;
- `signee(x)` : une composante qui porte toujours son signe (« N = +5,5 kN ») ;
- `signe(s)` : la SEULE fonction du module qui pose « − » (jamais « −0 ») ; aucun site ne remplace lui-même le trait
  d'union. Depuis le lot DH, étape 4 (T2), elle APPELLE l'écrivain du signe de tout le moteur, `acier.ecriture.signe`
  (`docs/site/MODULES_SITE.md` § 4 bis).
Les limites de l'espacement (min(200 ; 12 t), min(200 ; 16 t)) sont une seule règle, `controles.limites_espacement`, que le
contrôle et le message lisent ; elles s'écrivent exactes (« 12 t = 128,4 », avant « 128 »). Les refus d'une note abîmée
(`api_web.soudures.controler_cas`) répètent la valeur lue à la française (« g = 9,8 N/kg », « tronçons n = 1,5 ; l = 37,5 »,
jamais « {'n': 1.5, 'l': 37.5} »). `texte_fr` reste le FILET de la carte ; `tests/test_soudures_francais.py` exige qu'il
n'ait plus rien à rattraper (`texte_fr(t) == t` pour chaque message et contrôle, sur les cas du routeur pas à pas, les
états provoqués de `tests/test_point_decimal.py`, la recette et les cas du corpus des notes), et les états que les cas
n'atteignaient pas (un recouvrement de 37,5 mm, deux plats avec N = 5,5 kN, une passe d'un trait de 500,5 mm, la pleine
pénétration en service, une note abîmée) sont provoqués par la garde du point. L'écho d'une saisie (`site/web/js/soudures.js`,
`texteEcho`) écrit « , » pour « . » et « − » pour « - », comme la phrase.

**La note d'une note de la version 1 ne cite que les conventions de CALCUL** (décision du bureau du 17/12/2026 ; défaut
du propriétaire : « « attention » dès 85 % » imprimé dans la note SANS les taux). `migration.NATURE` classe chaque
convention, explicitement : « calcul » (elle change un chiffre ou un verdict : le plafond |σ⊥|, les arcs en cordes, le tube
en cordes, la pleine pénétration du tube, l'espacement « dépassé », les doublons, le hors-plan oblique) ou « affichage »
(le statut lu sur le seul taux, le taux écrit à l'entier, l'ancienne clé « cordons » du fichier). La note n'écrit que les
premières (`migration.de_calcul`) ; la carte de l'écran garde la liste entière. Les textes des conventions sont FIGÉS : une
note enregistrée les garde (`tests/test_soudures_migration.py` § 5 compare leur texte exact et rougit pour une convention
sans nature ; `tests/test_soudures_note.py` vérifie la note v1 avec et sans les taux). Une note sans charge écrit
« CHARGE À POSER : aucun effort saisi. » (avant : « …, aucun taux. »).

**Une saisie s'écrit telle que saisie** (décision du bureau du 17/12/2026 ; douze lieux relevés par la garde
`tests/test_saisies_relues.py`). Une saisie relue par le formateur d'un résultat perdait ses décimales (« k = 100 » pour
100,125 dans « τadm = k·g/10 = 100 × 9,81/10 » : la formule ne redonnait plus son résultat ; « γM2 = 1,38 » pour 1,375 ;
« V x = 80,13 kN » pour 80,125 ; la cote « 101 » d'un plat de 100,5). La règle est UNE, dans `affichage.py` :
`est_saisie(x)` (la valeur tombe sur le millième : une saisie, ou ce qui s'en déduit exactement), `decimales_saisie(x, nd)`
(au moins `nd` décimales, plus si la saisie en a — depuis le lot DH, étape 4, T1, elle APPELLE l'écrivain « comme saisi »
du moteur, `acier/ecriture.decimales`, que les fondations de grue appellent aussi : sortie identique à l'octet),
`effort(x, nd)` (un effort tel que saisi, ou un résultat à `nd`
décimales s'il est tourné dans le repère du joint). La note (`developpement.py`, `schemas.py` — les légendes des efforts,
les cotes et les noms des pièces des dessins), l'écran (`api_web/soudures._relu`, la carte `soudures_phrase.relu`) la
lisent. Un effort saisi écrit DANS une substitution garde l'écriture de ses termes (quatre chiffres significatifs) : c'est
la règle de la substitution, justifiée par son contexte dans la garde (`JUSTIFIES`, efforts des soudures), jamais lieu par
lieu.

**Le croquis de la note : chaque texte à une place libre** (décision du bureau du 17/12/2026 : UNE règle de place libre,
`rdm/placement.py`, que chaque dessin importe sans la changer ; classe 1 de la demande du 15/12/2026, des textes qui se
touchent ou se coupent). Le croquis peignait à une place FIXE, sans que la scène le sache, le repère (« x », « y », « z »),
le nom du support (« âme », « platine », « paroi ») et le nom de l'axe neutre, au bout de l'axe prolongé : un taux se posait
sur « âme », « x » ou « z », et « axe neutre » sortait du cadre (coupé ou invisible dans 106 notes du corpus ; registre
`textes_dessins`, correction K1.3). Désormais (`croquis.mise_en_place`) :
- ce que le croquis peint à une place fixe est décrit UNE fois et sert deux fois — au peintre et à la scène : le repère
  (`_repere` : ses noms, ses flèches, son ⊙), les noms des pièces (`_nom_piece`), les ⊙/⊗ du flux (`_symboles_hors_plan`) ;
- la scène les reçoit pour la vue « note » SEULEMENT (`scene.etiquettes(..., fixes=..., pt=...)`), inscrits AVANT les taux :
  une étiquette s'en tient à l'écart lisible de la règle (`rdm.placement.gene` : 1/6 de la taille côte à côte, 0,5 pt
  imprimé l'un sur l'autre), mesuré sur la police de la note (Carlito) ; les vues de l'écran ne changent pas (207 scènes du
  corpus, deux vues, trois échelles, deux cadres : les mêmes étiquettes, à l'octet) ;
- le nom de l'axe neutre est une étiquette de la scène, posée à une place LIBRE seulement ; sans place, la légende le nomme
  (« –·– axe neutre ») et prend au croquis la ligne qu'il lui faut, jamais sous le cadre de la vue ;
- un ex æquo sans place libre se tait, comme dans la vue Efforts de l'écran : son point reste marqué ◉, son taux est celui
  du premier ; le premier point critique garde toujours le sien.
`tests/test_soudures_scene.py` § 9 le vérifie sur la note A3 de 23 cas (la recette de l'écran, les gabarits C1 à C8, C3 ELS)
et rougit quand on peint « âme » ailleurs que sa place déclarée, quand la scène oublie la règle, quand « axe neutre » est
poussé hors de sa place, quand la légende ne le nomme pas, ou quand elle s'écrit sans sa place.

**Le nom d'un profilé s'écrit à la française** (décision du bureau du 17/12/2026 ; correction K4.7). La clé du catalogue
reste celle des fabricants (« CHS 88.9x4 », « HD 260x54.1 ») — les fichiers, les menus et le catalogue la gardent ; l'écran
et la note l'ÉCRIVENT par `acier/profiles/designation.ecrite` (« . » entre deux chiffres → « , », « x » entre deux
chiffres → « × » : « CHS 88,9×4 », « HD 260×54,1 » ; « IPE 300 » ne bouge pas). Elle ne reçoit qu'un nom de profilé,
jamais un message ni un boulon (« M20 8.8 » s'écrit au point). Les sites des soudures la lisent : `soudures_phrase.nom_profil`
(la carte, la phrase, le catalogue — c'est la même fonction), la scène (le nom du tube ou du profilé dessiné), les schémas
(`schemas._nom_profil`, le titre des vues — la note du garde-corps les lit aussi), l'écran (les menus « Profilé » et
« Poteau » : libellé écrit, valeur = la clé ; le bouton de la carte ; les résumés des rubriques C3, C5, C6) et la phrase d'un
C3 sur un poteau du catalogue (« plat 200 × 10 sur HD 260×54,1 »). Le sélecteur d'un profilé (la liste ouverte par le bouton
de la carte, `api_web/commun.selecteur`, commun à tous les modules) écrit encore la clé : depuis le lot DH, étape 4 (T3),
chaque ligne peut porter un `libelle` (le texte montré, `data-choix` garde la clé) — les parts le remplissent par
`ecrite`. `tests/test_designation.py` lie les copies nommées (`nom_profil`, `corniere.entree.designation`) sur les 1 419
noms du catalogue et vérifie qu'aucun appelant ne passe autre chose qu'un nom de profilé ; depuis l'étape 4 (T4), il
trouve SEUL les importeurs d'`ecrite` (arbre syntaxique : import direct, différé ou relatif — `importeurs()`), un module
neuf qui l'importe est espionné sans qu'on l'inscrive. La garde du point (`tests/test_point_decimal.py`) provoque un C6
en CHS 88.9x4, un C5 en HD 260x54.1 et un C3 sur un poteau HD 260x54.1 ; depuis l'étape 4 (T4), elle lit aussi le motif
« x entre deux chiffres » (une désignation écrite brute, « IPE 750x134 ») à l'écran, dans les notes, les options des
menus et les lignes des sélecteurs, avec des états provoqués décimaux (flambement et profil en CHS 114.3x6.3, un PRS
non rond, la fiche CHS du catalogue) et un CLIQUET PAR MODULE (`DESIGNATIONS_X`, compté à cd0250f : il ne fait que
descendre, et se baisse dans le commit qui corrige).

**La vue « Méthode et sources » sans repère interne** (décision du bureau du 17/12/2026 : on retire les repères, pas le
sens ; correction K2.6, à l'écran). « l'outil vérifie la pièce élastiquement » → « la pièce est vérifiée élastiquement » ;
« Ce que l'outil ne fait pas (V1) » → « Ce que la vérification ne couvre pas » ; « à vérifier dans leur propre module » →
« à vérifier par ailleurs » (`methode.SECTIONS`). Les mentions de l'écran Streamlit (l'import d'un fichier JSON) restent :
elles disent d'où vient un fichier. `tests/test_api_web_soudures.py` (H) lit la vue avec les motifs du juge commun des notes
(`tests/outils_notes/juge_sans_taux.regle`, importé) et rougit si « l'outil » revient.

## 15 · Le lot DH, étape 4 (19/12/2026, P8) : G et le bras jamais posés de force, les moments en ligne, la chaîne d'égalités

Décision du bureau du 19/12/2026 (reliquats 32, 40 et 47 du lot DH).

- **G et le bras du croquis** (`scene.etiquettes`) : comme Mz,G et les noms des faces, ils ne se posent qu'à une place
  LIBRE (`force=False`). Posés de force (le repli du placeur), ils couvraient un taux ou un cordon : 16 poses de G dans
  8 notes et 8 du bras dans 4, au corpus figé de l'étape 3. Sans place, rien n'est posé sur le dessin : la légende du
  croquis de la note les nomme (`croquis.legende` : « g », « bras » ; leurs textes, `scene.texte_g`, `scene.texte_bras`,
  une seule écriture pour l'étiquette et la légende), l'écran les dit dans sa carte. `scene.POSES_FORCEES` compte les
  étiquettes posées sans place libre : `tests/test_soudures_scene.py` exige 0 pour G et le bras.
- **Les moments du moteur dans la note** (reliquat 40) : le moteur écrit « M_x », « M_y », « M_z » ; l'écran les écrit
  Mₓ (`api_web/soudures._texte_indices`) ; la note les écrit en ligne, « Mx = −0,20 kNm », comme ses symboles (« Mz,G »,
  « My,R ») — `note_calcul.ecrire`, appelée par la conclusion. l_eff : à l'étape 5 (la famille).
- **La chaîne d'égalités** (R11, `ndc_pdf/coupures.py`) : « … · My,R = » ⏎ « Mz = 0 kNm » ne se coupe plus après
  « My,R = » ; la chaîne se tient comme une valeur, la coupure se fait avant son premier membre.

La légende du croquis écrit G comme la page (Traitement de l'étape 4, 22/12/2026 — constat de relecture
« écritures » 11) : « G = (100 ; 0) mm » (`developpement.texte_g`, la même écriture que la ligne du transport en G),
et non plus « G (100,00 ; 0,00) », deux décimales sans unité.

## 16 · Second audit (23/12/2026) : les gabarits, les contrôles, la soudure du garde-corps

Un second audit indépendant a recalculé le module depuis la norme ; chaque constat a été contre-vérifié, puis rejoué ici avant
d'être corrigé (24/12/2026). `tests/test_audit_soudures_gabarits.py` : une section par constat, le recalcul à la main écrit dans le test, la
relation générale balayée sur plusieurs états. Unités : mm, kN, N/mm².

| Constat | La règle | Effet mesuré (avant → après) |
|---|---|---|
| **SOUD-01** (critique) | **Bout à bout (C7) partiel d'UNE seule face, p < t.** Le métal fondu occupe [t/2 − p ; t/2] de l'épaisseur, à e = (t − p)/2 du plan moyen où passent les efforts : l'excentricité se compte (EN 1993-1-8 §4.3.4, §4.12). C'est la soudure d'une pièce debout soudée d'une seule face : la même bande et les mêmes règles que C2 et C3 (traction, compression, moment), dans leur repère — le plan de joint est la section du plat, x dans l'épaisseur, y le long de la soudure, z le long de N. À la racine : σ⊥ = N/(b·p) + 6·N·e/(b·p²). « Personnaliser » reprend la bande, et une note enregistrée avant, déjà personnalisée, est relue avec elle (`migration.reprendre`) ; la phrase dit « une face » ; les dessins gardent les plats. Dans les cordons libres, un bout à bout partiel sans la même pénétration en face (un C7 des deux faces « personnalisé », dont une est retirée) est une ligne du plan des plats, qui ne sait pas où est le métal dans l'épaisseur : « à vérifier » (§4.12(2), `controles.une_seule_face`). | b 200, t 10, p 4, N 40 : 19,3 % « Conforme » → 275 N/mm², 106,1 % (= C2) ; 173 tirages contre le métal maillé : jusqu'à −93 %, 20 verdicts inversés → écart ≤ 3·10⁻⁴. Deux faces, pleine : inchangées. « Personnalisé » des deux faces, une retirée : 19,3 % « Conforme » → « à vérifier » |
| **SOUD-10** (critique) | **Des tronçons sur une pénétration partielle qui TRAVERSE la pièce** (p₁ + p₂ ≥ t des deux faces, ou p = t d'une face) : refus nommé dans C2, C3, C5 et C6 (`configurations.refuser_troncons`), la règle que les cordons libres avaient déjà (`libres.cordons_element`). La soudure vaut alors la pièce sur la longueur soudée seulement (§4.7.1), et une soudure bout à bout ne se pose pas par tronçons (§4.3.4). « Personnaliser » refuse aussi ; le sélecteur ne propose plus ces pénétrations. « Pleine » choisie telle quelle reste continue : son champ « par tronçons » n'est pas montré. | C2 l 600, t 10, p 6 (les valeurs par défaut), 3 × 60, N 450 : 600 mm comptés, 31,9 % → refus (attendu 106,4 %) ; C5 HEB 200, p_f 7,5, 2 × 60, N 900 : 63,8 % « Conforme » → refus ; C6 CHS 168,3 × 5, p 5, 3 × 40 : 24,9 % → refus. 290 états : refusé si et seulement si la pénétration traverse |
| **SOUD-08** (majeur) | **La soudure du garde-corps** (GARDE_CORPS.md § 14) : un rond plein, un plat d'angle, une section saisie par ses dimensions passent par les cordons libres avec leur vrai type (« partielle », « pleine »), plus un cordon d'angle posé sur la face ; p > t refusé. Pour cela, la bande d'une pénétration partielle se rentre à l'ONGLET aux angles vifs d'un chemin soudé d'un trait (`cordon._onglets`) : un rectangle h × b rentré de d mesure 2(h + b) − 8d, Simpson rend l'aire et l'inertie exactes de l'anneau ; une simple translation comptait deux fois le métal des coins. | Rond Ø30, p 5 : 64,0 → 104,7 % ; Plat 80 × 20 d'angle, p 5 : 42,4 → 53,7 % (900 mm², et non 1 000) ; « pleine » : le taux de la section. Les cordons d'angle et les gabarits C1 à C7 ne changent pas |
| **SOUD-14** (majeur) | **Recouvrement C1 à deux frontaux : le signe du « bout de A ».** Ce cordon est SOUS la pièce rapportée B, contre le bout de A : ses ailes suivent B (+x) et A (−z). Tiré, il est tendu comme celui du bout de B : même normale de gorge, (x + z)/√2, donc le côté −1 (`configurations.c1`, `personnaliser._c1`). Une marque du cordon (`dessous`) garde sa bande dessinée à x > L. Une note enregistrée avant, « personnalisée », est relue au bon côté (`migration.reprendre`). | N +100, b 100, a 5 : σ⊥ au bout de A −78,6 → +78,6 N/mm² ; aucun taux de C1 ne change (400 états). « Personnaliser », puis M_y 2, 4, 6, 8 kN·m : 40,4 / 50,5 / 60,6 / 70,7 → 52,5 / 63,4 / 75,6 / 88,5 % (la statique de la gorge, et le joint retourné) |
| **SOUD-07** (majeur) | **Une pénétration partielle par tronçons se déclare partout.** Décision : elle reste admise dans le calcul ; C5 (semelles, âme) dit ce que C2, C3 et C6 disaient — espacement, tronçon à chaque bout, ambiance — et un contrôle nomme le §4.3.4, qui écarte les soudures bout à bout discontinues : « à vérifier » (`controles.bout_a_bout_discontinu`). Avec un cordon de renfort, le calcul est celui d'un cordon d'angle à pénétration profonde : ses règles seules. | HEB 300, semelles p 6, 3 × 60 : 26,6 % « Conforme » → « à vérifier » ; HEB 400, 1 × 60 : 9,6 % « Conforme » → « non conforme » (§4.3.2.2(4)). Aucun taux ne change |
| **SOUD-13** (majeur) | **Une seule face, tirée hors du plan (§4.12(2)).** Semelles d'une platine d'about soudées « Extérieur seul » quand une semelle est tendue ; un cordon d'angle seul (C2, C3, C4, cordons libres), tiré hors du plan : l'effort passe à côté du cordon et tend sa racine. Décision : cette excentricité locale n'est pas calculée (l'âme retient la semelle en partie), elle est dite, « à vérifier » : souder les deux faces, ou la justifier (`controles.une_seule_face`). « Personnaliser » garde la réserve. | HEB 200, a 6, M_y 20 : 32,7 % « Conforme » → « à vérifier » ; partielle p 5 : 40,6 %, de même. Deux faces, semelles comprimées, pleine pénétration : rien. Aucun taux ne change |
| **SOUD-12** (mineur) | **L'espacement des tronçons se compare à la plus mince des DEUX pièces assemblées** (fig. 4.1), soudure par soudure (`controles.epaisseur_jointe`) : semelle min(t_f ; t_p), âme min(t_w ; t_p), tube min(t ; t_p). Les cordons libres lisent t_A et t_B au moment du calcul ; `t_min` n'est plus gardé. | HEB 300 sur platine de 6, 2 × 100 : 12 t = 132 mm « ok » → 72 mm, « à vérifier » ; C2 12/12 « personnalisé », puis t_A 6 : 144 → 72 mm |
| **SOUD-11** (mineur) | **Une pièce sous 4 mm, une paroi de profil creux sous 2,5 mm** (§4.1(1)) est hors du domaine de la norme : « à vérifier », avec le renvoi à l'EN 1993-1-3 (`controles.pieces_minces`). Le garde-corps le dit sous son résultat, et son état devient « attention » (GARDE_CORPS.md § 14). | C2 de 2 mm : 6,7 % « Conforme » → « à vérifier » ; C1 de 1,5 mm : 19,9 %, de même ; garde-corps, SHS 40 × 40 × 2 : « ok » → « attention ». Aucun taux ne change |
| **SOUD-17** (mineur) | **Un tube carré ou rectangulaire formé à froid** se soude jusqu'à ses coins : à moins de 5·t d'un coin, le §4.14 demande un acier apte au soudage. L'acier du tube n'est pas saisi : une ligne d'hypothèse à l'écran et dans la note, « à confirmer », sans verdict (`configurations.HYPOTHESE_FROID`). Les valeurs du tableau 4.2 ne sont pas reprises. | SHS 100 × 100 × 5 (froid) : 55,1 % « Conforme », inchangé, l'hypothèse en plus ; tubes finis à chaud, CHS : rien |

**Mutations** (24/12/2026, dans une copie détachée) : 28 corrections retirées une à une, 28 rouges, chacune dans la section de son
constat — 01 : 4 ; 10 : 1 ; 08 : 6 ; 14 : 4 ; 07 : 2 ; 13 : 3 ; 12 : 2 ; 11 : 5 ; 17 : 1.

## 17 · Second audit (23/12/2026) : les gestes, les cordons libres, la phrase

Un second audit indépendant a rejoué les gestes de l'écran et relu ce qu'ils écrivent ; chaque constat a été contre-vérifié, puis
rejoué ici avant d'être corrigé. `tests/test_soudures_gestes.py` : une section par constat, le recalcul à la main écrit dans le
test, la relation générale balayée ; la section CLASSE tient la règle commune — la charge écrite est la charge calculée, la
longueur écrite est la longueur déposée, « Personnaliser » ne change ni le taux, ni le statut, ni les réserves. Unités : mm, kN, N/mm².

| Constat | La règle | Effet mesuré (avant → après) |
|---|---|---|
| **SOUD-19** (critique), **SOUD-09** | **« Personnaliser » deux plats sur l'âme.** Des cordons libres n'ont pas de « deux plats » : le partage est dit une fois (`deux_plats.partage`) et « Personnaliser » le consomme (`deux_plats.separer`). Symétrie établie : un cas « … par plat » sous la moitié de chaque effort ; efforts de chaque plat : deux cas, « … avant » et « … arrière », chacun sous les siens, ouvert sur celui qui gouverne ; partage refusé : refus, avec sa raison. Une note d'avant qui portait encore le réglage caché se relit de la même façon : même calcul, la charge montrée est la charge calculée. | C 150/200/150, a 10, à 260 ; efforts par plat, « Personnaliser », puis V_y −65 : 19,8 % → 39,7 % ; −650 : 19,8 % « Conforme » → 396,7 % « Non conforme ». Symétriques, puis −65 : 19,8 % → 39,7 %. Le taux au moment de « Personnaliser » ne change pas |
| **SOUD-05** (critique), **SOUD-16** (majeur), **SOUD-20** | **Recouvrement long (§4.11).** Le cas ne garde que la RÉPONSE, oui ou non (`recouvrement`) ; βLw,1 = 1,2 − 0,2·L_j/(150·a) ≤ 1 se relit à chaque calcul et CHAQUE cordon porte le sien, avec sa gorge (`libres.reduire`, `Cordon.beta_Lw`, `Groupe.beta`). L_j : la plus grande longueur d'élément — des éléments alignés bout à bout sont une seule longueur ; jamais la passe, qui tourne aux angles ; un contour fermé qui porte un arc (tube, profilé) et le cordon frontal d'un C1, en travers de l'effort (§ 19), n'en sont pas. La question se pose pour chaque longueur de plus de 150 fois SA gorge, en une passe comme en trois. « Personnaliser » écrit la réponse du gabarit : C1 oui, les autres non (C4 garde βLw = 1 : § 10, SDR-16). Un cordon long ajouté ou allongé efface un « non » : la question revient. βLw,1 ≤ 0 (L_j ≥ 900·a) : refus nommé, comme C1. L'écran et la note écrivent la formule de βLw au point qui gouverne. Une note d'avant : {L_j, a} se lit « oui » ; un gabarit personnalisé reçoit sa réponse. | C1 L 1200, a 8, N 1000, « Personnaliser », a 3 : 67,2 % « Conforme » → 100,7 % ; deux parallèles b 1000 → 3000 et a 5 → 4 après « oui », V_x 1200 : 25,8 % « Conforme » → 120,6 % ; gorges proposées à L 2000, V_x 1900 : « a 3 ★ 88,2 % » → 245,6 %, ★ sur a 5 (68,9 %) ; 1300 mm, a 8 et 3, V_x 2200 : 80,4 % « Conforme » → 127,1 %, comme son miroir ; C 500/300/500 d'un trait, V_x 500 : 43,7 % → 37,3 % ; C 150/700/150, a 8/3/8 d'un trait : 27,3 % « Conforme » → « À vérifier », la question posée |
| **SOUD-02** (critique) | **Une pénétration partielle de cordons libres** suit la règle des gabarits, à chaque calcul (`libres.penetrations`) : p > t, l'épaisseur de SA pièce, est refusé ; une face où p = t, deux faces en regard où p₁ + p₂ ≥ t TRAVERSENT la pièce : c'est une seule pleine pénétration, la pièce gouverne (EN 1993-1-8 §4.7.1, §4.7.2) ; refusée par tronçons (§4.3.4), ou quand les deux faces ne se couvrent pas (la semelle d'un C5, dont la face intérieure s'arrête aux congés). « Personnaliser » garde chaque face, sa profondeur p et l'épaisseur `t` de sa pièce ; il n'écrit une pleine pénétration que là où le gabarit la choisit — ou pour la semelle d'un C5 et une face à renfort, avec la profondeur p₁ + p₂ dont elle vient ; un cordon de renfort garde la pénétration qu'il couvre (§ 19). Les gorges proposées passent par le même calcul, « p » écrit pour une pénétration. | C7 b 200, t 12, p 5 des deux faces, N 600, personnalisé : « a 6 ★ 96,5 % », a 8 72,3 %, a 20 28,9 % « Conforme » → 106,4 % « Non conforme » de p 6 à p 12, refus au-delà ; C2 t_B 10, p 4, N 500 : « a 5 ★ 96,5 % », a 8 60,3 % → 106,4 % ; tube C6 CHS 88,9×4, a 8 : 51,0 % → refus. 144 états C2, C3, C7 : le gabarit à la même pénétration, à 10⁻⁹ près |
| **SOUD-06** (majeur) | **L'épaisseur t_A ou t_B changée dans des cordons libres** se reporte sur ses cordons (`personnaliser.changer_epaisseur`) : une pleine pénétration vaut la pièce à SON épaisseur (§4.7.1), un bout à bout la plus mince des deux, et les deux faces d'une pièce debout restent à ±t/2 de son plan moyen — cordons d'angle compris. L'âme d'un C5 garde la sienne (t_B y est la semelle), comme une épaisseur saisie sur la ligne d'un cordon ; un support « plat » pris égal à la pièce (C3) la suit. Une pleine pénétration n'a pas de gorge : sa ligne montre t (au plus la pièce), la phrase écrit « pleine pénétration t 10 », une gorge y est refusée. Une note d'avant reçoit l'épaisseur de ses pièces, et celle qu'elle montre devient celle du calcul. | C2 pleine l 200, t_B 20 → 10, N 600 : 66,7 % « Conforme » → 133,3 % ; C7 N 700, t 20 → 10 : 74,5 → 148,9 % ; C3 V 150 : 80,4 → 153,9 % ; C2 p 6, N 400 : 64,3 → 88,9 % ; C2 en cordons d'angle a 5, N 200, M 2 : 82,7 % « Conforme » → 124,1 %. 48 états : le gabarit à cette épaisseur, à 10⁻⁹ près ; C5 personnalisé : inchangé |
| **SOUD-03** (critique), **SOUD-04** | **Un tube carré ou rectangulaire se soude tout autour.** Des arcs n'existent que sur un tube rond (`prereglages.est_rond`) : le moteur les refuse sur un autre, à la saisie comme au calcul d'une note d'avant (`prereglages.controler`, le bouton « tout autour » la répare) ; l'écran ne les offre qu'à un tube rond ; un rond soudé par arcs qui devient carré est soudé tout autour, et la notice le dit. Soudé tout autour, un tube n'a pas de réserve (EN 1993-1-8 §4.12(3)) : ses quatre coins arrondis ne sont pas des arcs. | SHS 100×100×5, a 4, F_z +80, « 2 × 40 mm opposés » : 387 mm comptés, 20,3 % → refus (attendu sur 64 mm : 122,8 %). Tout autour, F_z −20 : 5,1 % « À vérifier » → « Conforme », comme C6 |
| **SOUD-15** (majeur) | **Un arc de tube se dit d'une seule façon** : sa longueur développée, ou son balayage. Une poignée glissée écrit la longueur et ôte le balayage ; une note qui porte les deux garde la longueur, celle que la phrase écrit (`prereglages.balayage_arc`, une seule lecture). Un arc plus long que le tour, un bord soudé plus long que son arête sont refusés ; une arête devenue plus courte que sa partie soudée récrit la longueur déposée. | CHS 273×6,3, a 4, F_x 20, arc de 270° dont la fin glisse à 30° : « 71,5 mm » écrits, 643 mm calculés, 4,2 % → 133,4 %. 105 gestes d'arc : la longueur de la phrase est celle du calcul |
| **SOUD-18** | **La réserve d'un tube soudé en partie** (§4.3.2.2, §4.12) se lit sur ses cordons, tuile ou « Personnaliser » : `controles.arcs_sur_tube`, l'`id` de chaque élément du pourtour ; elle tombe quand ils en font le tour. | CHS 168,3×5, a 4, F_z 20, un arc de 270°, personnalisé : 10,6 % « Conforme » → « À vérifier », comme avant « Personnaliser » |
| **CROI-07** (majeur) | **Un gabarit attend SA charge, comme une tuile** : la note n'a pas de cas par défaut. Choisi sur l'écran « phrase » (note neuve, tuile, menu « Type »), un gabarit est « Charge à poser » — champs vides, aucun taux, aucun point, aucune ★, dans la note aussi ; une charge déjà saisie n'est pas remplacée par celle d'un exemple. Un cas d'origine (sans les réglages de cet écran) garde la charge d'exemple du moteur. La règle qui l'aurait trouvé : une commande rend un état déjà relu, et la relecture n'y change rien (1 060 commandes, 19 états). | Tuile « rectangle » puis C2, aucune charge saisie : note « CONFORME » η 49,6 %, écran « Conforme » au clic suivant → « Charge à poser » partout ; V_y −250 (112,8 %) puis C2 : 49,6 % « Conforme » → « Charge à poser » ; C5, V_z 20 seul saisi : 64,8 % → 3,2 % |
| Même classe (vu en corrigeant) | **La semelle d'un C5 soudée des deux faces par tronçons** est UNE pièce : un tronçon à chacun de ses bouts par sa face extérieure, un par demi-semelle en dedans (§4.3.2.2(4)). « Personnaliser » la dit (`piece`), et un tronçon seul n'est plus reproché à une pièce qu'un autre de ses cordons soude à ses bouts (`libres._aux_bouts`) ; ce cordon ôté, le reproche revient. | HEB 200, semelles 3 × 40 : « à vérifier » au gabarit, « Non conforme » personnalisé → « à vérifier » ; taux inchangé |

**La règle commune** (section CLASSE du test) : 93 natures de cas — tuiles, un ou deux plats, torseur en G, tubes et leurs poses,
gabarits, leurs jonctions et leurs tronçons —, avant et après « Personnaliser » : les charges montrées doublées doublent le taux, le torseur du
calcul est celui que l'écran montre, « Personnaliser » garde le taux (10⁻⁹), le statut et les réserves.

**Mutations** (24/12/2026, dans une copie détachée) : 33 jouées, une correction ôtée à chaque fois, `tests/test_soudures_gestes.py`
rougit 33 fois — le partage caché gardé, la note d'avant non relue, la charge du groupe sur un plat (SOUD-19, 09) ; βLw de la plus grande
gorge, L_j du plus court, L_j qui suit la passe, la question tue (un « non » gardé, un gabarit), βLw tu dans la carte (05, 16, 20) ; la règle des
pénétrations ôtée, deux faces comptées deux fois, p > t (02) ; t_B sans effet, l'âme entraînée, les faces immobiles, une gorge sur une pleine
pénétration, la note d'avant muette (06) ; des arcs sur un tube carré dans le moteur, dans une note d'avant, à l'écran, au changement de profilé
(03) ; l'ancien balayage, un arc plus long que le tour, une longueur non récrite (15) ; la réserve lue sur la tuile, les coins pris pour des arcs
(18, 04) ; la semelle d'un C5 en morceaux ; la charge d'exemple gardée, rouverte, montrée, étoilée, dessinée, un calcul impossible résumé
« Charge à poser » (CROI-07).

## 18 · Second audit (24/12/2026) : les deux parts réunies

Les corrections des § 16 et 17 se croisent dans les cordons libres : une épaisseur, une pièce, un refus s'y lisent à un seul endroit.
`tests/test_audit_soudures_gabarits.py`, section RÉUNION.

| Sujet | La règle | Effet mesuré (avant → après) |
|---|---|---|
| **Bout à bout d'une seule face, « personnalisé »** | L'épaisseur d'un C7 reste la plus mince des DEUX pièces, même quand sa bande est posée dans la section du plat (`libres.epaisseur_soudee`) : t_A ou t_B changée, la soudure suit, et p > t est refusé. | C7 b 200, t 10, p 4, N 40, puis t_A 6 : 106,1 → 48,2 % (= C7 de 6) ; t_A 3 : calculé → refus ; t_B 20 : 250,8 → 106,1 % |
| **Garde-corps, platine latérale** | La pénétration d'une barre pleine se mesure dans l'épaisseur que SA soudure traverse, la largeur du contact ; le cordon la porte (`fixation._jonction_libre`). | Plat 20 × 60, p 25 : « p plus grande que t = 20 », refusé → 1,1 % |
| **Un cordon renommé** | L'épaisseur et la semelle d'un cordon libre se lisent sur son élément (`t`, `piece`), jamais sur son nom, que l'écran laisse changer (`controles.epaisseur_jointe`, `pieces_minces`, `une_seule_face`). Une épaisseur saisie sur la ligne d'un cordon se compare aux 4 mm du domaine ; un cordon éteint ne compte pas. | C5 personnalisé, âme renommée : espacement comparé à t_f → à t_w ; t 3 saisi sur sa ligne : « Conforme » → « à vérifier » |
| **Tronçons sur une pénétration qui traverse** | Un seul refus, les mêmes mots (`configurations.refuser_troncons`) pour les gabarits, les cordons libres et le garde-corps. | — |
| **La note PDF de chaque soudure sort** | La forme du groupe de cordons (§ 7), choisie pour tenir ; la ligne sous son titre dit d'où vient « a = 0,6667 » d'une pénétration p 4 (trois lignes : 1/6, 2/3 et 1/6 de sa gorge). `tests/test_note_soudures_gabarits.py` : chaque gabarit × cordons d'angle, pénétration partielle, pleine × continu, trois et dix tronçons, avec et sans les taux, et ses cordons libres. | C5 à pénétration partielle, continu ou par tronçons, C2 et C3 partielles par trois tronçons, C2 d'angle par dix : « ne tient pas dans sa mise en page » → une page ; 102 notes, 102 sorties (18 états sur 51 ne sortaient pas) |
| **Le plan de gorge de la note** | La fig. 4.5 est celle d'un cordon d'angle : elle n'est plus dessinée pour une soudure à pénétration (`note_a3_vues.a_une_gorge`). | C2 partielle p 4 : un cordon d'angle coté « a = 0,6667 mm » ; C7 : un cordon dans l'angle d'un T → pas de dessin faux |
| **Le croquis d'une soudure longue et plate** | Les lignes que la légende ajoute (l'axe neutre, G sans place sur le dessin) se prennent sur la vue, pas sur un croquis qui n'a pas de hauteur à céder (`note_a3_vues.croquis`). | C2 l 600 par trois tronçons : échelle négative, dessin retourné, « flux q : 500 N/mm = −16 mm » → à l'échelle, 12 mm |

## 19 · La relecture indépendante des deux parts (24/12/2026)

Chaque part a été relue avec d'autres formules que les siennes : ses corrections (§ 16, § 17) sont justes, il restait des erreurs que l'audit n'avait
pas vues. Contrôles : les sections RELECTURE de `tests/test_soudures_gestes.py` et de `tests/test_audit_soudures_gabarits.py`.

| Sujet | La règle | Effet mesuré (avant → après) |
|---|---|---|
| **Recouvrement C1 tiré en travers (V)** | L_j se mesure DANS LE SENS de l'effort (§4.11(3)) : L_rec pour N, que les cordons latéraux portent sur leur longueur ; b pour V, que les frontaux portent sur la leur (`configurations.c1`). En cordons libres, un cordon `frontal` ne sort de L_j que si ni effort du plan ni torsion ne court le long de lui (`libres._en_travers`). | b 800, L_rec 100, a 3, V 1 000 : 90,3 % « Conforme » → 106,9 % ; b 1 200, a 5, V 2 000 : 75,2 → 85,4 % ; b 3 000, V 2 700 : 42,2 % « Conforme » → 105,4 %. Le même joint tourné d'un quart de tour rend le même taux ; sous N seul, rien ne change |
| **Pénétration partielle AVEC cordon de renfort, « personnalisée »** | Le cordon de gorge p + a_r garde sa pénétration `p`, que le calcul juge comme au gabarit (`libres.profondeur`, `libres.penetrations`) : p₁ + p₂ ≥ t, la pièce gouverne (§4.7.1). La phrase et la carte disent « p 6 + a 3 ». | C2 l 200, p 6 + 3, N 600, t_B 20 → 10 : 71,9 % « Conforme » → 133,3 % ; C3 h 200, V 80, de même : 64,3 → 106,3 % |
| **Une seule face, sous un moment** | Une pénétration partielle d'une seule face compte l'excentricité (t − p)/2 d'un effort normal (§ 16, SOUD-01). Elle ne compte pas celle d'une traction qui varie le long d'elle (M en C7, V·e en C3), ni celle d'une charge donnée au centre de la soudure (« réduite en G ») : « à vérifier » (§4.12(2)), la réserve du cordon d'angle (`controles.une_seule_face`). Aucun calcul neuf ; le message de C7 ne parle plus que de N et de V. | C7 b 200, t 10, p 4, M 4 : 57,9 % « Conforme » → « à vérifier » ; C3 h 200, e 150, V 20 : 43,4 %, de même ; C2, N 40 en G : 19,3 %, de même. Aucun taux ne change. N seul, V, une compression, deux faces, une pleine pénétration : rien |
| **Les notes d'avant, « personnalisées »** | Une pénétration par tronçons qui traverse la pièce y était une pleine pénétration sur toute la longueur : ses tronçons, que le gabarit d'origine garde, reviennent sur le cordon ; le calcul la refuse en les nommant (§4.3.4), et sa carte les montre — n = 0 la soude en continu (`personnaliser.completer`). Un cordon d'un gabarit se reconnaît à sa PLACE, pas à son nom, que l'écran laisse changer : le « bout de A » d'un C1 (`migration._reprendre_c1`), la semelle et l'âme d'un C5, le pourtour d'un tube. | C2 l 600, p 6, 3 × 60, N 450 : 31,9 % « Conforme » → refus ; C3, C5, C6 de même. C1 à deux frontaux, l'un renommé, M_y 4 : 50,5 → 63,4 % |
| **La tuile « contour de profilé »** | L'âme porte SON épaisseur (`prereglages._profil`), t_B est celle de la semelle : sous 4 mm, « à vérifier » (§4.1(1)), comme en C5, « personnalisée » ou non. | IPE 80, a 3, F_z 10 : 4,0 % « Conforme » → « à vérifier » (t_w = 3,8 mm) ; les autres profilés : rien |
| **Deux plats, un sans charge** | Un plat vide ne gouverne pas un plat chargé ; il est dit (`deux_plats.gouvernant`, `verifier`). | V_x 150 et 0 : « 0,0 % · plat arrière gouverne » → 47,0 %, « à vérifier », « plat arrière : aucune charge » |
| **βLw : ce qui compte, ce que l'on dit** | Un cordon trop court pour compter (§4.5.1(2)) n'entre pas dans βLw (`libres.reduire`). « Déclaré sans recouvrement » est la réponse de l'ingénieur, jamais celle d'un gabarit ; un gousset C4 : § 10, SDR-16. La note écrit f_x = q_x/βLw et f_y avant de s'en servir, avec un seul arrondi de βLw. | 2 × 2 700 mm, a 5, et un bout de 25 mm, a 3 : « Calcul impossible » → 37,3 % ; C4 b_x 1 000, H 2 000 : 90,8 %, inchangé |
| **Le croquis d'une pénétration** (écran et note) | Dans la pièce, à sa profondeur : p depuis la face, l'épaisseur t autour du plan moyen, la paroi d'un tube ; un cordon d'angle, a·√2 dehors (`scene.emprise`, `scene.bande_cordon`). | Plat de 20 à pleine pénétration : 28 mm de soudure d'un seul côté → la bande du plat |
| **« Personnaliser » une tuile** | N'emporte que ses bords SOUDÉS. Dans une note d'avant, un bord non soudé dit « non soudé », avec sa case « Soudé ». | Rectangle sans son bord gauche : une quatrième carte, dont la gorge ne faisait rien → trois |
| **La phrase** (écran, titre de la note) | Dit une soudure discontinue, « par tronçons 3 × 60 », et « extérieur seul » (C5). Trop longue, elle se replie : dans son mot à l'écran, sous sa ligne au sommaire d'un document (`note._au_sommaire`). | Sommaire, platine d'about par tronçons : coupée par le bord de la page → entière |

**Mutations** (24/12/2026, dans une copie détachée) : 48 corrections retirées une à une, 48 rouges, chacune dans la section qui la garde — réunion
(§ 18) : 5 sur les effets croisés, 4 sur la note ; relecture : 17 sur le recouvrement, le renfort, le croquis, les deux plats, le gousset, la tuile
et la note, 2 sur la phrase, 14 sur la seule face, les notes d'avant et le contour (dont deux qui la rendaient trop sévère), le signe de M d'une
ancienne note C7 et l'onglet d'un angle qui n'est pas droit ; et deux de chaque part (§ 16, § 17) rejouées sur le code réuni.

## 20 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Un effort au point de référence** s'écrit d'une façon dans le cadre Efforts et dans la fenêtre : tel que tapé quand il tombe sur
  le millième (« 80 », « 80,125 »), à deux décimales quand il est tourné dans le repère du joint (`soudures._effort`).
- **Une unité par écran** : « N/mm² » partout (la carte écrivait « MPa » à côté des « N/mm² » de la fenêtre) ; **un symbole, son
  indice** : la charge de la phrase (« V_y −32,5 kN »), les moments (« M_x,G »), la règle de la main droite, les paramètres (« f_u »).
- **Les milliers** d'une ligne du moteur sont groupés (« I_x = 1 857,4 cm⁴ », « max(1 527, 0)/259,2 »).
- Reste VOULU, et nommé dans la garde : la bulle au survol écrit ses contraintes à une décimale, la carte à deux (la
  spécification de l'écran, dite dans `api_web/soudures_carte.py`).
- « Importer un ancien fichier (.json) » : le nom de l'écran d'origine ne se lit plus. *(28/12/2026, migration,
  étape 4 : le bouton et son lecteur sont retirés ; une note du site, version 1 comprise, se relit toujours.)*

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 21 · Le lot DH, étape 5 (23/12/2026) : trois chiffres utiles, jamais les décimales d'une saisie

Décisions du bureau du 23/12/2026 ; aucun calcul ne change, seule l'écriture.

- **Une petite valeur calculée garde trois chiffres utiles** : `affichage.nombre` et `affichage.effort` (l'écrivain que le
  garde-corps appelle aussi) écrivent au moins `nd` décimales ET au moins trois chiffres significatifs — « M_x = 0,0675
  kN·m », plus « 0,07 » (3,7 % d'écart pour qui relit le calcul) ; « 0,825 » ; « 12,35 » pour 12,345. L'écriture s'arrête
  quand elle est exacte (« 0,20 ») ; le bruit d'un calcul nul reste « 0,00 ». La règle : `acier.ecriture.decimales_utiles`,
  une source pour le moteur. Un taux garde SA règle (une décimale, deux au seuil : `taux_texte`), un pour cent de la
  méthode son entier (« plus sûre de 29 % »). Une saisie se relit telle que saisie (inchangé).
- **Les milliers à l'espace fine** partout (`affichage.nombre`, `saisie`, `effort`, `ecart` ; les formules par le kit) :
  « A_w = … = 1 900 mm² », « η = 764,4/1 039 » (avant : « 1900 », « 1039 », à côté de « 1 000 du pied » de l'en-tête).
- **Une valeur CALCULÉE comparée à une limite s'écrit au dixième** (`affichage.ecart`) : « espacement 75,7 mm », plus
  « 75,664 mm », les trois décimales d'une saisie ; plus de décimales seulement pour dire sa relation (« 127,96 ≤ 128 »). Une valeur
  que dix décimales ne séparent pas de sa limite (le bruit d'un calcul, que le moteur tient pour égal) s'écrit comme elle :
  « 1,74 », jamais « 1,740000 » contre « 1,74 ».
- **Les longueurs dans la note** (reliquat 40) : « L = 500 mm, Leff = 480 mm », comme les formules de la même note — plus
  « l_eff » avec son tiret bas ; les moments du moteur restent « Mx », « My », « Mz » (`note_calcul.ecrire`, appliquée aussi
  au récapitulatif et aux notes de construction).
- Preuves : `tests/test_soudures_francais.py` (les cas de l'écriture), le juge des notes (`tests/outils_notes/
  juge_nombres.py`, `juge_point.py`).
