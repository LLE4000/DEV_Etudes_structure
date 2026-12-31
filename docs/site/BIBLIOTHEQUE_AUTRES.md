# Bibliothèque « Autres » — conception et état construit (11/11/2026)

*Révision du 01/12/2026 : § 9 — deux vues par outil, « Formulaire » (des fiches lisibles et imprimables sans rien
saisir) et « Calculer » (l'outil des §§ 1 à 8, inchangé). Les §§ 1 à 8 restent l'état du 11/11/2026 et du 28/11/2026.*
*Révision du 16/12/2026 (lot DH) : § 10 — le rapport de flèche d'une poutre est le plus petit L/… travée par travée, sa
base est écrite (une continue rapportait sa plus grande flèche à sa plus grande travée : NON CONSERVATIF, corrigé).*
*Révision du 24/12/2026 : § 12 — plaques, le moment de torsion et le plus grand moment principal ; § 13 — poutres, une cornière
libre latéralement fléchit aussi de côté (les deux étaient NON CONSERVATIFS, corrigés) ; § 14 — section quelconque, le contrôle de
la note d'un tube largement ouvert ; § 15 — la ligne de commande se lit mot à mot.*

Demande de l'ingénieur du 11/11/2026 : « créer la bibliothèque « Autres » de Stab Méthodes. Elle doit réunir trois
outils : 1. Formulaire de RDM (poutres) ; 2. Calcul de plaques ; 3. Calcul des caractéristiques de sections
quelconques […] La justesse et la vérifiabilité des calculs passent avant le nombre de cas proposés […] Commence par
analyser l'existant […] puis propose un périmètre réaliste pour une première version. »

Ce document est écrit AVANT le code : ce qui existe et se réutilise, le périmètre de la première version, les formules
et leurs références, la méthode de calcul des sections, l'écran, les contrôles. La référence d'usage sera tenue dans
`docs/site/BIBLIOTHEQUES.md` (§ 2.6).

## 1 · Ce qui existe et se réutilise

| Existant | Ce qu'il apporte |
|---|---|
| Le cadre des bibliothèques (`api_web/biblio_beton.py` : `Lecture`, briques de la barre, bande, « Pourquoi ? », fiche ; `js/biblio.js` ; `construire.page_bibliotheque` ; `css/bibliotheque.css`) | une page par bibliothèque, des rubriques, les paramètres dans l'adresse (une adresse se partage), le même HTML dans la page et dans le panneau d'une note ; la carte de l'accueil prend déjà la hauteur de deux rangées quelle que soit la famille |
| `acier/donnees/profiles.json` (1 419 profilés, 21 familles : IPE, IPN, HE A/B/M/AA, HL, HD, HP, UPE, UPN, L, CHS, SHS, RHS, laminés et formés à froid) lu par `acier/profiles/catalogue.py` | A, I_y, I_z, W_el, W_pl, masse, dimensions — repris tels quels |
| `acier/profiles/contours.py`, `geometrie.py` et `familles.py` | le CONTOUR exact de chaque profilé (congés et pentes compris), les intégrales de Green d'un polygone (A, moments statiques, inerties, produit d'inertie), le découpage d'un polygone par un demi-plan, les axes principaux, les modules élastiques et plastiques : la méthode même qui a calculé le catalogue |
| `bois/poutre/donnees.py` | classes de résistance EN 338:2016 et EN 14080:2013 (E_0,mean), sections courantes du bois massif et du lamellé-collé |
| `beton/donnees/ec2.py` | E_cm d'une classe de béton (tableau 3.1) |

Les modules Béton et Acier ne sont pas modifiés. Le câblage partagé `js/biblio.js` gagne quatre gestes génériques,
utiles à toutes les bibliothèques : un champ ou un bouton DANS le cadre du tableau règle un paramètre ; un élément du
dessin se GLISSE (le moteur écrit dans le dessin ce que le glisser règle) ; « Imprimer » ; le champ en cours de saisie
garde le focus quand la page se réécrit.

## 2 · Règles communes aux trois outils

- Le calcul vit dans le moteur Python (`rdm/poutres.py`, `rdm/plaques.py`, `rdm/sections.py`), sans écran ; l'écran
  choisit, compose et formate. Chaque formule affichée est ÉVALUÉE par le moteur : forme générale, valeurs, résultat.
- Une donnée n'est demandée que si la formule s'en sert. La rigidité E·I d'une poutre n'est demandée que pour la
  flèche (les efforts d'une poutre de rigidité constante n'en dépendent pas) ; le coefficient de Poisson d'une plaque
  vient du matériau choisi et s'écrit comme hypothèse.
- Un cas qui n'a pas de solution classique dans le périmètre est REFUSÉ avec sa raison, jamais approché en silence.
- Unités : m, kN, kN/m, kN·m ; flèches en mm ; E en MPa, I en cm⁴ ; sections en mm, cm², cm⁴, cm³.

## 3 · Formulaire de poutres (`rdm/poutres.py`)

### 3.1 Périmètre de la première version

| Modèle | Clé |
|---|---|
| poutre sur deux appuis simples | `appuis` |
| console (encastrée à gauche, libre à droite) | `console` |
| poutre encastrée à gauche et appuyée à droite | `enc_app` |
| poutre bi-encastrée | `bi_enc` |
| poutre continue de 2 à 5 travées sur appuis simples, rigidité constante | `continue` |

| Charge | Données |
|---|---|
| répartie uniforme, totale ou partielle | q (kN/m), de a à b |
| triangulaire, totale ou partielle, croissante ou décroissante | q_max (kN/m), de a à b, sens |
| ponctuelle | P (kN), abscisse a |
| couple | C (kN·m), abscisse a |

Plusieurs charges se superposent (jusqu'à huit) : le comportement est linéaire, les effets s'additionnent.

Non traités dans cette version, et dits à l'écran : porte-à-faux d'une poutre sur appuis, encastrements d'extrémité
d'une poutre continue, appuis élastiques ou dénivelés, rigidité variable, déformation d'effort tranchant. (Le moteur
`rdm/poutres.py` sait les porte-à-faux depuis le lot C des barres — `debords=(g, d)`, modèles « appuis » et « continue »,
un débord d'au plus 10⁻⁹·max(1, L) m compté nul — et le module Barres les propose ; l'écran de ce formulaire, pas encore.)

### 3.2 Conventions

x se compte depuis l'appui de gauche A. Une charge vers le bas est positive. V(x) est la somme des forces à gauche de
la section (une réaction vers le haut est positive) : V = dM/dx. M(x) est positif quand il tend la fibre inférieure
(les diagrammes le dessinent du côté tendu). La flèche f(x) est positive vers le bas : E·I·f″ = −M. Un couple C est
positif dans le sens horaire.

### 3.3 Formules et références

Tout repose sur trois familles de formules de formulaire, que l'on additionne :

**a) La travée isostatique sur deux appuis** (formulaires de RDM : *Techniques de l'ingénieur* C 2 060 « Formulaire
de la résistance des matériaux — poutres droites » ; Roark, *Formulas for Stress and Strain*, tableau 8.1, cas 1e, 2e,
3e ; Timoshenko, *Résistance des matériaux*, t. 1). Avec b = L − a pour une charge ponctuelle :

| Charge | R_A | R_B | E·I·ω_A | E·I·ω_B |
|---|---|---|---|---|
| q sur toute la travée | q·L/2 | q·L/2 | q·L³/24 | q·L³/24 |
| P en a | P·b/L | P·a/L | P·a·b·(L + b)/(6·L) | P·a·b·(L + a)/(6·L) |
| C en a | −C/L | C/L | C·(3·b² − L²)/(6·L) | C·(L² − 3·a²)/(6·L) |
| q de a à b | W·(L − x_c)/L | W·x_c/L | q·[F(b) − F(a)]/(6·L) | q·[G(b) − G(a)]/(6·L) |

avec W = q·(b − a), x_c = (a + b)/2, F(ξ) = L²·ξ² − L·ξ³ + ξ⁴/4, G(ξ) = L²·ξ²/2 − ξ⁴/4 (les rotations d'une charge
répartie sont celles de la charge ponctuelle sommées sur sa longueur). ω_A = f′(0) et ω_B = −f′(L) sont les rotations
de la travée isostatique à ses appuis, toutes deux positives pour une charge vers le bas. La charge triangulaire a les
mêmes écritures fermées (polynômes d'un degré de plus).

Les expressions le long de la travée sont celles des **paramètres initiaux** (Clebsch ; Macaulay, 1919 ; Roark,
tableau 8.1), où ⟨x − a⟩ vaut x − a quand x > a et 0 sinon :

- V(x) = R_A − P·⟨x − a⟩⁰ − q·(⟨x − a⟩ − ⟨x − b⟩)
- M(x) = R_A·x − P·⟨x − a⟩ − q·(⟨x − a⟩² − ⟨x − b⟩²)/2 + C·⟨x − a⟩⁰
- E·I·f(x) = E·I·ω_A·x − R_A·x³/6 + P·⟨x − a⟩³/6 + q·(⟨x − a⟩⁴ − ⟨x − b⟩⁴)/24 − C·⟨x − a⟩²/2

Pour les cas d'école, l'écran affiche la formule classique (q·L²/8, 5·q·L⁴/(384·E·I), P·a·b/L, P·L³/(48·E·I)…) et
le moteur vérifie à chaque calcul qu'elle donne le même nombre que l'écriture générale (deux calculs indépendants ;
un écart arrête le calcul).

**b) Les moments aux appuis d'une travée** M_A et M_B (négatifs quand ils tendent la fibre supérieure) :
M(x) = M_A·(1 − x/L) + M_B·x/L ; V = (M_B − M_A)/L ;
E·I·f(x) = M_A·x·(L − x)·(2·L − x)/(6·L) + M_B·x·(L² − x²)/(6·L).

**c) Les liaisons hyperstatiques**, par l'égalité des rotations (méthode des forces ; Clapeyron, 1857) :

- encastrée en A, appuyée en B : M_A = −3·(E·I·ω_A)/L ;
- bi-encastrée : M_A = −2·(2·E·I·ω_A − E·I·ω_B)/L et M_B = −2·(2·E·I·ω_B − E·I·ω_A)/L ;
- poutre continue, appui i entre les travées i et i + 1 (théorème des trois moments, E·I constant) :
  M_{i−1}·L_i + 2·M_i·(L_i + L_{i+1}) + M_{i+1}·L_{i+1} = −6·(E·I·ω_B,i + E·I·ω_A,i+1).

E·I se simplifie : les efforts n'en dépendent pas. Les formules de formulaire usuelles en découlent (q·L²/8 et
q·L²/12, P·a·b²/L², 9·q·L²/128…) et servent de contrôles.

**d) La console** (encastrée en A) : R_A = somme des charges, M_A = −somme de leurs moments en A ;
E·I·f(x) = −M_A·x²/2 − R_A·x³/6 + les mêmes termes de charge qu'en a). Cas d'école : q·L⁴/(8·E·I),
P·a²·(3·L − a)/(6·E·I).

Les extremums sont cherchés sur les expressions fermées : M est extrême où V s'annule ou saute, f où la rotation
s'annule (dichotomie sur l'expression, à 10⁻⁹·L) ; aucune intégration numérique n'intervient.

### 3.4 Rigidité

Sans rigidité : réactions, V, M. Pour la flèche, au choix : un **profilé acier** du catalogue (E = 210 000 MPa,
EN 1993-1-1 §3.2.6 ; I_y ou I_z selon le sens de pose ; σ = M/W_el affiché ; une cornière : § 13) ; une **section bois** du module bois
(classe → E_0,mean ; b × h → I = b·h³/12, W = b·h²/6, sur chant ou à plat) ; ou E et I saisis. La flèche bois est la
flèche instantanée élastique (ni fluage k_def ni effort tranchant : le module « Poutres bois » les traite).

## 4 · Plaques rectangulaires (`rdm/plaques.py`)

### 4.1 Périmètre de la première version

Plaque mince rectangulaire a × b, épaisseur t constante, charge UNIFORME q, matériau élastique isotrope (théorie de
Kirchhoff-Love, petites flèches). Chaque bord est simplement appuyé, encastré ou libre.

| Configuration | Méthode | Référence |
|---|---|---|
| quatre bords appuyés | série de Navier et série de Lévy (les deux, comparées) | Timoshenko & Woinowsky-Krieger, *Theory of Plates and Shells*, 2ᵉ éd., §§ 28-30, tableau 8 |
| deux bords opposés appuyés, les deux autres appuyés, encastrés ou libres (toute combinaison) | série de Lévy | ibid., §§ 41-43, 46-48 |
| toute combinaison de bords appuyés et encastrés (dont quatre bords encastrés, deux bords adjacents encastrés, trois bords encastrés) | superposition de Timoshenko : plaque appuyée + moments de bord en séries, rotations nulles sur les bords encastrés | ibid., §§ 42-45, tableau 35 |
| un bord libre dont les deux bords voisins ne sont pas tous deux appuyés (console, trois bords encastrés et un libre, coin libre…) | **non pris en charge** : pas de solution de Lévy, la superposition ci-dessus ne traite pas le bord libre | — |

Résultats : flèche maximale et sa position, M_x et M_y au centre, moments au milieu des bords encastrés et du bord
libre, M_xy, plus grand moment principal M_max, forces de coin, σ_max = 6·M_max/t² (§ 12). Écriture : w = α·q·a⁴/D, M = β·q·a², D = E·t³/(12·(1 − ν²)) ; α et β sont affichés pour être
comparés aux tableaux publiés (qui valent pour ν = 0,3).

### 4.2 Le coefficient de Poisson

D et les moments en dépendent : la formule en a besoin. Il n'est pas demandé pour autant : il vient du MATÉRIAU —
acier E = 210 000 MPa, ν = 0,3 (EN 1993-1-1 §3.2.6) ; béton non fissuré E_cm de la classe, ν = 0,2 (EN 1992-1-1
§3.1.3(4)) ; aluminium E = 70 000 MPa, ν = 0,3 (EN 1999-1-1 §3.2.5) ; « autre » : E et ν saisis. L'hypothèse est
écrite à l'écran.

### 4.3 Limites dites à l'écran

Plaque mince (t ≤ petit côté / 10 environ) ; flèche petite devant l'épaisseur (au-delà de t/2 l'effet de membrane
raidit la plaque : la flèche affichée est alors majorée, l'écran le signale) ; coins maintenus (une plaque appuyée
tend à se soulever aux coins) ; charge uniforme seule ; pas de vérification de résistance au sens d'un Eurocode.

### 4.4 Contrôles prévus

Valeurs publiées (Timoshenko, tableaux 8 et 35 : plaque carrée appuyée α = 0,00406, β = 0,0479 ; encastrée
α = 0,00126, moment d'encastrement −0,0513·q·a², au centre 0,0231·q·a²) ; limites de poutre quand b/a → ∞
(5/384 = 0,01302, 1/8 ; 1/384 = 0,00260, −1/12, 1/24) ; accord des deux méthodes là où elles se recouvrent (Navier,
Lévy, superposition) ; symétries ; convergence (doubler le nombre de termes ne change pas la 4ᵉ décimale).

## 5 · Section quelconque : le moteur exact (`rdm/section_*.py`)

Refonte de décembre 2026 (parties 1 à 7/8). La section est un **document v2** : une liste d'objets dans l'ordre de
l'historique — pièces pleines (profilé du catalogue, plat, rond, tube, tube rectangulaire, contour à arcs), trous,
entailles d'un tube, coupes par une droite —, chacun placé (pos, rot, miroir), visant des cibles, répété (polaire,
linéaire, miroir) ou lié (le tube posé sur la médiatrice de deux autres). Le moteur forme la frontière EXACTE (segments
et ARCS vrais, union, soustraction, coupe : une zone commune compte une fois, un outil qui déborde n'enlève que son
intersection) et y intègre Green : A, G, Iy, Iz, Iyz (convention écrite), axes principaux, giration, Ip,G, masse et poids,
fibres extrêmes cherchées sur les arcs (aussi selon les axes principaux), W des quatre côtés, Wpl et leurs axes
d'égales aires. La torsion, le gauchissement et le cisaillement viennent avec leur méthode et leur domaine (catalogue
pour un profilé entier, anneau, plat, Bredt, pièces disjointes) ou « non calculé » et la raison. Chaque objet a sa ligne
dans le tableau par opération (aire réellement ajoutée ou enlevée, centre, inerties propres, transferts ; « déjà vide »,
« hors matière ») : la somme redonne les totaux. Un contrôle indépendant (polygone fin, Richardson, forme fermée quand le
cas est reconnu) sert la note. Le moteur NOMME aussi ce que l'éditeur montre : cotes, accroches, propositions, liens,
fibre d'origine et « enlevée par », et la SCÈNE commune à l'écran et à la note (étiquettes placées sans chevauchement).
Contrat complet : `rdm/section_libre.py`, `rdm/section_scene.py` (en-têtes).

## 6 · L'écran

Une page `bibliotheque-autres` (carte « Bibliothèque Autres » à l'accueil, de la hauteur de deux rangées), trois
rubriques : **Poutres**, **Plaques**, **Sections**. Même disposition pour les trois : la barre (le modèle et les
données générales), puis un cadre — le DESSIN à gauche, toujours visible pendant la saisie, les DONNÉES et les
RÉSULTATS à droite, la FEUILLE DE CALCUL dessous (formule générale → valeurs → résultat) ; la bande donne le résultat
choisi en grand ; « Imprimer » sort la feuille (données, hypothèses, dessin, calculs, sources). Trois formats : PC et
tablette en deux colonnes, téléphone en une colonne.

- Poutres : le schéma (appuis, charges, cotes, réactions), puis V, M et la déformée alignés sous lui ; une charge se
  glisse le long de la poutre ; un curseur lit V, M et f dans une section au choix (la feuille montre alors chaque
  formule évaluée en cette section).
- Plaques : le plan de la plaque avec le symbole de chaque bord (un clic sur un bord change sa condition), les
  lignes de niveau de la flèche, les points où les moments sont donnés.
- Sections : l'ÉDITEUR aux gestes (§ 6.1).

### 6.1 L'éditeur de section (`api_web/biblio_sections*.py`, `js/sections_*.js`)

Une adresse vide ouvre une section vide, le choix de la première pièce ouvert (Profilé, Tube, Plat, Rond, Contour,
Exemples). Quatre verbes toujours visibles — Ajouter, Couper, Enlever, Répéter — et Annuler, Rétablir, Vue entière : à
gauche au PC, sous le pouce au téléphone. On trace, puis on chiffre : chaque cote est écrite sur le dessin sous la forme de
ce qu'elle mesure (« ◠ 150 · R ext 550 » en arc, « ⌐ 150 » en corde, « entraxe 300 », « 250 au-dessus des centres », « 95 du
bas ») ; on la touche, on tape (le pavé du site au doigt, un champ sur place à la souris). Le logiciel propose (« ✓ ×3
autour du centre », « Symétrique ») sur le dessin. Toucher un résultat l'explique sur le dessin (W haut : la fibre, G, v,
l'ancienne fibre « enlevée par ② », la ligne de formule chiffrée). Résultats : la bande (téléphone) ou la colonne (PC),
la rose des W, puis Détails et Opérations repliés ; au téléphone, la poignée de la bande (ou un glisser vers le haut)
ouvre la feuille des résultats, la poignée la referme. Détails et la note disent la torsion, le gauchissement, le centre et
les aires de cisaillement avec leur méthode, ou « non calculés » et la raison, une fois. Un contour libre se cintre en
tirant la poignée du milieu d'une arête ; sa table « Sommets » (mini-barre) donne y, z et le rayon R de chaque arête, au
pavé ou au clavier. Un point accroché sur un axe ou une médiatrice suit aussi la grille le long de cette droite. Un
doigt posé dans un outil, contre la matière, demande « Lequel ? ». Quand la place manque à côté de la matière, la cote v
d'une explication vient le long de son étiquette. Un aperçu (la chute d'une coupe) garde la vue telle quelle, et une
pièce qui suit le pointeur ne change les résultats qu'à son dépôt. Une forme impossible (t ≥ d/2) n'est pas posée : sa saisie se rouvre
avec la raison du moteur. La
note PDF part de la même scène. L'adresse porte le document
(`d`, base64url) ; une ancienne adresse est relue et l'écart avec l'ancien calcul est dit une fois. Au PC, une lettre
tapée ouvre la ligne de commande (« tube 1100 10,2 », « entaille 150 x3 »). Disposition et gestes : la spécification
RS2 (§ 2 à § 11) ; la page reste celle des bibliothèques (`js/biblio.js` monte l'éditeur quand la réponse porte
« editeur »).

## 7 · Les contrôles

- Sections : `tests/test_rdm_section_*.py` (le moteur exact contre deux oracles indépendants, les preuves du cahier à
  10⁻¹⁴), `tests/test_api_web_biblio_sections_{phrases,note,editeur}.py` (les mots, la note, la réponse « editeur »,
  l'adresse, les anciennes adresses, la ligne de commande), `tests/test_sections_editeur_js.py` (aucun calcul en JS,
  les copies nommées de `js/plan.js`) ; `verifier_site.js`, bloc « Section quelconque » : les parcours du cahier aux cinq
  formats sur le vrai moteur, gestes comptés.
- `tests/test_rdm_poutres.py`, `tests/test_rdm_plaques.py` : chaque cas d'école contre
  sa formule écrite dans le test (copie nommée), les valeurs publiées, l'équilibre (Σ R = Σ charges, Σ moments = 0),
  la continuité, les symétries, le catalogue ; des mutations rejouées.
- `tests/test_api_web_bibliotheque_autres.py` : le contrat des bibliothèques, ce que l'écran affiche = le moteur,
  les refus, l'échappement, l'adresse.
- `verifier_site.js`, filtre « bibliotheque » : les trois rubriques aux quatre formats, les gestes (glisser,
  ajouter, supprimer), l'impression.

## 8 · Ce qui a été construit (état au 11/11/2026)

Les §§ 1 à 7 sont la conception, écrite avant le code. Ce paragraphe dit ce qui EXISTE, là où le code a précisé ou
corrigé la conception.

### 8.1 Les fichiers

| Fichier | Rôle |
|---|---|
| `rdm/poutres.py`, `rdm/plaques.py`, `rdm/sections.py` | les trois moteurs, sans écran, bibliothèque standard seule sur le chemin de calcul |
| `api_web/biblio_autres.py` | le cadre de la bibliothèque (rubriques, feuille de calcul, bande, hypothèses, impression, refus) |
| `api_web/biblio_poutres.py`, `biblio_poutres_dessin.py`, `biblio_plaques.py`, `biblio_sections.py` | un écran par outil |
| `site/web/css/bibliotheque-autres.css` | la mise en page des trois outils, quatre formats et l'impression |
| `site/web/js/biblio.js` | les gestes génériques : champ dans le cadre, glisser (`data-glisser`), `data-imprimer`, foyer gardé, clavier |

### 8.2 Poutres

Quinze cas d'école sont reconnus et écrits avec LEUR formule du formulaire (q·L²/8, P·a·b/L, 5·q·L⁴/384·E·I…) ; tout
autre chargement est résolu par la solution générale (paramètres initiaux : chaque charge apporte son terme à V, M,
E·I·ω, E·I·f) et la feuille l'écrit terme à terme, évaluée dans la section lue. La poutre continue passe par le
théorème des trois moments (les rotations isostatiques viennent du formulaire). À chaque résolution, le moteur contrôle
lui-même l'équilibre, les conditions d'appui et l'accord des rotations du formulaire avec celles des paramètres
initiaux : un écart lève une erreur au lieu d'afficher un chiffre. Aucune intégration numérique n'est présentée.

Un appui intermédiaire se reconnaît à 10⁻⁹·max(1, L) près (`TOL_APPUI`, lot B, 17/11/2026) : sa position est une somme
de portées, rarement exacte en binaire (3,37 + 2,18 = 5,550000000000001), et la barre d'acier lit ses sections arrondies
à 10⁻⁹. Comparé exactement, l'appui lu à 5,55 mettait ses deux côtés dans la même travée : l'effort tranchant de droite
et le moment maximal de la travée suivante étaient perdus (non conservatif ; test_rdm_poutres, test_barre_moteur).

### 8.3 Plaques

- Écriture retenue : w = α·q·L⁴/D et M = β·q·L², **L = le petit côté** (convention des tableaux de Timoshenko).
- Des 81 combinaisons de bords : **17** par la série de Lévy (deux bords opposés appuyés, 30 harmoniques, base
  d'exponentielles décroissantes pour rester stable sur une plaque longue) ; **9** par la superposition de Timoshenko
  (appuis et encastrements sans paire d'appuis opposés, 36 termes par bord) ; **55 refusées** — tout bord libre dont les
  deux voisins ne sont pas appuyés. Le refus s'affiche avec sa raison, sans aucune valeur.
- La plaque sur quatre appuis est calculée deux fois (Navier et Lévy) et l'écart est donné ; la convergence est
  contrôlée à chaque calcul (demi-nombre de termes) et affichée.
- **La recherche des maximums** (flèche maximale, moments maximaux en travée, moment d'encastrement le long de chaque
  bord encastré, flèche d'un bord libre ; la table EAEA du formulaire) : les points d'une grille ET les bords comptent ;
  les maximums LOCAUX de la grille (les trois plus hauts) sont affinés EN DEUX DIMENSIONS — des cycles de Powell : une
  recherche en x, une en y, une en x, puis le long de la direction CONJUGUÉE (le déplacement entre les deux recherches
  en x), la fenêtre resserrée jusqu'à ce qu'un cycle ne gagne plus rien — et l'affinage ne rend jamais moins que le
  meilleur point lu ; le long d'un bord, 129 points, puis la section d'or, bouts compris. Borne MESURÉE (lot DH, 16 et
  17/12/2026) contre une lecture dense du MÊME champ — 201 × 201 points, bords compris, puis affinée en motif (huit
  directions, jusqu'à 10⁻¹²) ; 2 001 points le long d'un bord (`outils/oracle_plaques.py`, figée dans
  `tests/donnees/plaques_maxima_denses.json` : 24 plaques, dont quatre bosses en crête oblique, et la table EAEA) :
  1,2·10⁻¹¹ au pire, sous la borne écrite 10⁻⁹ (`rdm/plaques.BORNE_RECHERCHE`) ; 4,5·10⁻¹³ sur 41 plaques contre la
  lecture du relecteur. Le 16/12, l'affinage allait coordonnée par coordonnée, trois tours : sur une bosse en CRÊTE
  OBLIQUE, il zigzaguait sans remonter la crête — le moment Mx d'une plaque ELAA 1 × 6 m était publié 1,14·10⁻⁶ sous son
  maximum, 1 140 fois la borne écrite, que la garde croyait tenue (relecture du 17/12/2026 ; invisible aux trois ou quatre
  chiffres de l'écran). Avant le 16/12, seul le meilleur point de la
  grille était affiné et la section dorée rendait le milieu de son dernier intervalle, jamais un bord : un maximum posé
  SUR un bord libre était manqué (flèche AAAL 1 × 10 : −4,4·10⁻⁶ ; AAAL 1 × 1 : −6,4·10⁻⁷), et le moment d'encastrement
  lu sur 33 points d'un bord manquait une ondulation (EAEA 4 × 1 : −2,0·10⁻⁴). Le prix : environ 2,5 fois plus de
  lectures du champ (EEEE 10 × 1 : 0,3 → 0,8 s ; table EAEA : 0,4 → 1,0 s, mesurés sous CPython), puis + 22 % pour
  l'affinage en deux dimensions (41 plaques : 12,1 → 14,8 s).
- Béton : E = E_cm de la classe (en MPa — `beton/donnees/ec2.Ecm` rend des GPa : conversion faite et verrouillée par
  un test), ν = 0,2.

### 8.4 Sections

Remplacé en décembre 2026 par l'éditeur (§ 5 et § 6.1). L'ancien constructeur (dix éléments polygonaux, arcs
discrétisés, recouvrements comptés deux fois et seulement signalés) n'existe plus ; sa lecture des adresses est gardée
figée dans `tests/ancien_biblio_sections.py`, l'oracle de `rdm/section_migration`. Écarts mesurés au recalcul :
l'adresse par défaut d'hier (HEA 200 + plat 220 × 12) donne Iy = 5 502,24 cm⁴ à la frontière exacte, contre 5 502,47
avec les congés en segments (−4,3·10⁻⁵, non signalé) ; le Plat percé à +89 : W droite 62,82 → 76,98 cm³ (signalé).

### 8.5 L'écran, quatre formats

PC : deux colonnes (dessin | données et résultats), la feuille dessous, le cadre défile. Tablette en paysage (901 à
1 200 px) : deux colonnes, le dessin la plus large. Tablette en portrait et téléphone (≤ 900 px) : une colonne ; au
téléphone c'est la page qui défile. Les textes du dessin sont grossis par format pour faire 10 px au moins à l'écran ;
au doigt, toute cible fait 40 px au moins et ce qui se glisse porte `touch-action: none`.

### 8.6 Les contrôles, et ce qu'ils prouvent

| Suite | Ce qui est comparé |
|---|---|
| `tests/test_rdm_poutres.py` (91) | les quinze cas d'école contre leur formule écrite dans le test ; les débords (porte-à-faux aux rives) ; les coefficients des poutres continues de 2 à 5 travées égales (fractions des tableaux) ; une intégration numérique indépendante de V → M → rotation → flèche ; équilibre ; mutations |
| `tests/test_rdm_plaques.py` (100) | les valeurs PUBLIÉES des tableaux 8, 29, 30 et 35 et des §§ 46-47 de Timoshenko & Woinowsky-Krieger ; la plaque carrée encastrée contre Taylor & Govindjee (2004) ; le résidu de l'équation ∇⁴w = q/D et des conditions de bord par différences finies sur 20 configurations ; Navier = Lévy, Lévy = superposition là où elles se recouvrent ; limites de poutre ; refus ; mutations ; la RECHERCHE des maximums contre la lecture dense figée (24 plaques, dont quatre à crête oblique, borne 10⁻⁹), des champs connus (deux bosses, un sommet sur un bord, une crête oblique étroite) et les recherches d'avant, remises, vues |
| `tests/test_rdm_sections.py` (47) | formes simples contre leurs formules ; 17 profilés contre le catalogue (10⁻⁵) et un profilé sur sept de tout le catalogue ; un calcul croisé numpy ; cinq sections composées calculées à la main dans le test (PRS, caisson, HEA + plat, demi-HEA, Z) ; invariants (rotation, translation) ; recouvrements ; mutations |
| `tests/test_api_web_bibliotheque_autres.py` (66) | l'écran dit les chiffres du moteur ; chaque ligne « valeurs » de la feuille est RÉ-ÉVALUÉE et redonne le résultat affiché ; refus ; échappement ; adresse |
| `site/web/verifier_site.js`, filtre « bibliotheque » | les trois outils aux quatre formats (rien ne dépasse, textes du dessin, cibles au doigt, bande) ; les gestes au PC ; l'impression |

**Deux valeurs du tableau 35 (1959) diffèrent du calcul à la 3ᵉ décimale** (−0,0571 publié, −0,05699 calculé ;
−0,0697 publié, −0,06984 calculé) : la tolérance du test est de deux unités du dernier chiffre publié pour ces deux
cases, et le résidu de l'équation confirme le calcul.

**Ce qui n'a PAS été comparé à une valeur publiée**, et repose sur le résidu de l'équation, les recoupements entre
méthodes et les limites de poutre : les combinaisons de bords hors des tableaux cités (par exemple trois bords
encastrés et un appuyé à un rapport a/b quelconque, ou un bord libre entre deux appuis avec le bord opposé encastré).

### 8.7 Audit du 28/11/2026 (lot « petits béton A » ; index et choix : `docs/site/BIBLIOTHEQUES.md` § 7)

Figé par `tests/test_audit_petits_beton_a.py` (chaque correction retirée rougit).

- **PBA-01 — un polygone qui se recoupe.** La formule de Green compte les boucles de sens opposés avec des signes
  contraires, alors que le dessin (remplissage pair-impair) montre une autre matière : le polygone
  (16,−68)(−14,−21)(45,99)(90,9)(−11,−46) affichait « A = 63,95 cm² » sans message pour 67,48 cm² dessinés (−5,2 %), et
  le polygone par défaut dont on monte le sommet 2 à z = 100 faisait planter l'écran (« ValueError : math domain
  error », I_y < 0). `sections.polygone` refuse désormais un contour dont deux côtés NON voisins se coupent ou se
  touchent (« le polygone se recoupe (côtés i et j) : réordonner les sommets ») : l'élément est écarté et la bande le
  dit. Le contrôle vit dans `polygone` et pas dans `element`, car `couper_demi_plan` relie volontairement les morceaux
  d'un contour coupé par des allers-retours d'aire nulle (le Demi-HEA reste juste). Deux sommets consécutifs confondus
  ne sont pas une coupe. Et `caracteristiques` refuse une inertie nulle ou négative (« un évidement sort de la matière
  ou un contour se recoupe ») au lieu de planter : un plat 100 × 10 avec un évidement 10 × 10 posé à z = 1 000 donne
  « Section refusée ». Gardes : 400 polygones étoilés tirés au hasard acceptés, les six exemples inchangés, les sommets
  ajoutés par le bouton « Sommet » acceptés ; sur 1 500 polygones aléatoires, ceux qui passent ont une aire de Green
  égale à l'aire pair-impair (à 0,04 % près, le pas du balayage).
  *Depuis l'éditeur (décembre 2026, § 5)* : le moteur exact fait la vraie différence des contours. L'évidement posé à
  z = 1 000 n'enlève rien et le dit (`outil_sans_effet`, en rouge pointillé) : la section reste celle du plat,
  A = 10,00 cm². Le contour qui se recoupe est signalé et bloque la note.
- **PBA-02 — la flèche d'une console.** Le rapport est calculé sur 2 × la portée (la convention des limites de flèche,
  celle du module Acier) mais s'écrivait « L/… » sous le champ « Portée L » : une console L = 2 m, f = 12,70 mm, lisait
  « L/315 » alors que L/f vaut 157. Il s'écrit maintenant « 2L/315 » (ligne des résultats et bande), et l'avertissement
  « Flèche supérieure à 2L/100 » (il se déclenche à f > L/50). Le calcul ne change pas ; garder 2L ou passer à L est un
  choix du bureau. *Même grandeur, ailleurs* : le choix de profilé (l'écran et sa note A3) rapporte depuis le 15/12/2026
  chaque zone à sa longueur — une console et un débord à 2 × leur longueur — et écrit « L/…, L = 2 × … » (« 6,0 mm ·
  L/998, L = 2 × 3,00 m » ; décisions du propriétaire des 14/12 et 15/12/2026, `docs/acier/NOTES_A3.md`, « Lot du
  15/12/2026 (NA8) »). **Deux notations coexistent sur le site** pour le même rapport : « 2L/315 » ici, « L/…, L = 2 × … »
  au choix de profilé — signalé, pas corrigé (la bibliothèque ne change pas dans le lot NA8).
  *Depuis le lot DH (16/12/2026, § 10)* : une seule notation — « L/315, L = 2 × 2,00 m » (ligne, bande) et « Flèche
  supérieure à L/100, L = 2 × 2,00 m », écrits par `api_web/fleche.py` comme au choix de profilé ; « 2L » a disparu, le
  calcul est inchangé (même facteur 2, importé de `rdm/poutres.py`).
- **PBA-07 — les champs entiers** (nombre de charges `n`, de sommets `pn`, d'éléments) : l'arrondi se dit
  (« arrondi à 2 : un nombre entier est attendu ») et la moitié va vers le haut (1,5 → 2, 2,5 → 3).

## 9 · Révision du 01/12/2026 — deux vues : « Formulaire » et « Calculer »

Demande du 01/12/2026 (refonte des trois bibliothèques, partie « Autres ») : pour Poutres et Plaques, deux modes bien
visibles, « Formulaire » comme accès initial et « Calculer » ; une ancienne adresse de calcul ouvre « Calculer » ; la
saisie est gardée quand on passe à une fiche et qu'on revient ; chaque fiche a un lien direct et « Ouvrir ce cas dans le
calculateur » ; une fiche se lit et s'imprime sans rien saisir ; « Calculer » garde tout ce qu'il fait. Pour Sections :
tout garder, choisir une pièce sur le dessin ou par sa ligne, et une fiche « Formules de section ».

### 9.1 Les deux vues et l'adresse (`api_web/biblio_formulaire.py`)

- Les onglets **Formulaire | Calculer** sont en tête de la barre des trois rubriques (le composant des onglets des autres
  bibliothèques). Le calculateur de chaque rubrique est celui des §§ 3 à 8 : il est rendu tel quel dans « Calculer ».
- **La vue lue** : `vue` si l'adresse la porte ; sinon une `fiche` ouvre le Formulaire ; sinon une DONNÉE DE CALCUL
  (`est_calcul` de chaque écran : `modele`, `L1`, `t1`… pour Poutres ; `a`, `b`, `t`, `q`, `bords`… pour Plaques ;
  `n`, `sel`, `k1`, `y1`… pour Sections) ouvre « Calculer » — c'est la compatibilité des anciennes adresses ; sinon la
  vue par défaut : **Formulaire pour Poutres et Plaques**, **Calculer pour Sections** (le constructeur EST l'outil ; sa
  fiche est une page de formules, à un clic).
- **La saisie gardée** : dans le Formulaire, les paramètres de calcul reçus sont rendus tels quels (80 caractères au plus
  chacun) ; l'adresse les garde et le retour à « Calculer » les relit. Dans « Calculer », la dernière fiche ouverte
  (`fiche`, `var`, si elle existe) reste dans l'adresse pour le retour au Formulaire.
- **Le lien direct d'une fiche** est `?rubrique=poutres&fiche=appuis_P&var=milieu` (de même `rubrique=plaques&fiche=EEEE`,
  `rubrique=sections&fiche=formules`) : copié par le bouton « Lien direct » — un bouton et non un lien, que la navigation
  du site intercepterait en perdant la saisie. *(Jusqu'au 31/12/2026, l'adresse était aussi écrite sous le titre.)*
- **« Ouvrir ce cas dans le calculateur »** règle le modèle, les appuis, les portées et les charges de l'exemple de la
  fiche (Poutres), les quatre bords et les dimensions (Plaques), l'exemple (Sections) ; la saisie en cours est remplacée
  par ce cas, c'est le geste demandé.
- **« Formules de ce cas »** (en-tête des Résultats de « Calculer ») ouvre la fiche du cas actif : Poutres — une seule
  charge ponctuelle, ou répartie sur toute la portée, d'un modèle à une travée, ou une continue à travées égales sous
  charge uniforme (`biblio_poutres.fiche_du_calcul`) ; tout autre cas (plusieurs charges, charge partielle, triangle,
  couple, travées inégales) ouvre la fiche « Méthode générale ». Plaques — la fiche du préréglage dont les bords sont ceux
  du calcul, sinon la méthode générale (aussi depuis le bloc d'un cas refusé). Sections — « Formules de section ».

### 9.2 Une formule a une seule écriture (`rdm/formules.py`, `rdm/formulaire_*.py`)

Le moteur ÉCRIT chaque formule une fois, sous la forme qu'affiche la fiche (« P·a·b/L », « 5·q·L⁴/(384·E·I) ») ; un petit
évaluateur (`rdm/formules.py` : descente récursive, sans `eval`, identifiants et fonctions min/max seulement) calcule la
même chaîne pour l'exemple numérique et pour les contrôles. L'écran choisit la fiche, compose et formate ; il ne recopie
aucune formule.

- **Poutres** (`rdm/formulaire_poutres.py`) : pour chaque fiche, le domaine de validité, les réactions, puis V(x), M(x),
  θ(x) et w(x) **par tronçon** (bornes écrites), les extrema avec leur position. `verifier()` compare chaque formule, en
  cinq points de chaque tronçon, à la **résolution générale** (`rdm.poutres.resoudre` : paramètres initiaux, équilibre et
  conditions d'appui contrôlés), à 10⁻⁷ de l'échelle de la grandeur près. La poutre continue à travées égales vient
  des **fractions exactes** du théorème des trois moments (M_{i−1} + 4·M_i + M_{i+1} = −q·L²/2, `continue_egales`, Σ R
  contrôlée), comparées aux coefficients publiés et à la résolution générale ; sa fiche dit qu'elle se distingue de la
  méthode générale (travées inégales, autres charges : l'équation des trois moments et le calculateur).
- **Plaques** (`rdm/formulaire_plaques.py`) : les cinq préréglages du calculateur ; pour chacun, les coefficients α (flèche,
  w = α·q·L⁴/D) et β (moments, M = β·q·L²) pour b/a = 0,5 ; 0,75 ; 1 ; 1,25 ; 1,5 ; 2 à ν = 0,3, **L = min(a ; b)**,
  calculés par les séries de `rdm/plaques.py` — les mêmes que « Calculer » — avec le point où chaque valeur est lue (un
  maximum hors du centre est situé). Domaine : la table va de 0,5 à 2 ; le calculateur accepte 0,1 ≤ a/b ≤ 10 et
  signale la plaque épaisse (t > L/10) et la grande flèche (w > t/2) ; les cas non calculables sont dits.
- **Sections** (`rdm/formulaire_sections.py`) : les intégrales de Green d'un contour, Huygens–Steiner, les axes
  principaux, quatre formes simples (rectangle, triangle rectangle, disque, couronne) évaluées par le moteur des sections
  et par leur formule ; l'écart d'un disque décrit par un polygone inscrit de 180 côtés est calculé exactement et dit
  (−0,020 % sur l'aire, −0,041 % sur l'inertie).

### 9.3 Les fiches

| Rubrique | Fiches (adresse `fiche=` · variantes `var=`) |
|---|---|
| Poutres — choix visuel : schéma d'appuis → chargement → variante | `appuis_P` (`milieu` : centrée, `a` : à la distance a), `appuis_q`, `console_P` (`bout`, `a`), `console_q`, `enc_app_P` (`milieu`, `a`), `enc_app_q`, `bi_enc_P` (`milieu`, `a`), `bi_enc_q`, `continue_2_q` (3 appuis, 2 travées), `continue_3_q`, `continue_4_q` (5 appuis, 4 travées), `continue_5_q`, `generale` (superposition, trois moments, deux travées inégales) |
| Plaques — choix des bords sur un petit plan | `AAAA` (quatre appuis : Navier), `EEEE` (quatre encastrements : superposition), `AAEE` (Lévy), `AAAL` (trois appuis, un bord libre : Lévy), `EAEA` (deux bords adjacents encastrés : superposition), `generale` (méthodes, 17 combinaisons par Lévy, 9 par superposition, 55 refusées) |
| Sections | `formules` (aire, centre de gravité, Huygens–Steiner, axes principaux, formes simples, ce qui n'est pas calculé et pourquoi ; six exemples qui s'ouvrent dans le constructeur) |

**L'ordre d'une fiche** (retour du propriétaire, 01/12/2026 : « domaine de validité, convention, légende, ça prend
beaucoup de place ; je ne vois pas les formules ») : le schéma, puis **les formules** — à côté du schéma dans une fiche
large de 800 px au moins (le PC, la tablette en paysage ; `FO.flux`, une requête de conteneur), dessous ailleurs ; puis
un **bloc replié** « Domaine de validité, convention de signes, légende » (`FO.repli` : fermé à l'écran, ouvert d'un
clic ou au clavier et gardé ouvert d'une fiche à l'autre, imprimé en entier) ; puis l'exemple numérique. À 1 440 × 900,
la première formule est à 264–397 px, dans le premier écran (elle était à 864 px, sous le cadre, et à 1 206 px pour
une plaque).

Chaque fiche de poutre porte : le schéma coté (appuis, charge, cotes, réactions), les formules symboliques — valeurs
immédiates de la variante choisie, puis réactions, V(x), M(x), θ(x), w(x) par tronçon, valeurs remarquables —, AVANT
l'exemple numérique (IPE 300 axe fort, E = 210 000 MPa) et ses diagrammes V, M, w (figés : rien ne s'y glisse) ; la
poutre continue écrit ses réactions et ses moments sur appuis en fractions exactes (R_A = 11/28·q·L…). Chaque fiche de
plaque : les quatre bords nommés sur le plan (x = 0 appui simple…), D = E·t³/(12·(1 − ν²)), la normalisation, le point
de lecture, la méthode et sa référence, la table des coefficients ; les bords, l'hypothèse (plaque mince de
Kirchhoff-Love, petites flèches) et la légende (a, b, t, E, ν, q, axes) dans le bloc replié ; les alertes de domaine
avec l'exemple. Au clavier, un choix activé (Entrée, Espace) garde le focus ; un bouton qui change de vue le pose sur
l'onglet de la vue ouverte.

### 9.4 Ce qui a bougé dans « Calculer »

Rien n'est retiré. **Poutres** et **Plaques** : le calculateur passe sous l'onglet « Calculer » (il n'est plus la page
d'arrivée) ; un bouton « Formules de ce cas » s'ajoute à l'en-tête des Résultats. **Sections** : le panneau d'un élément
s'intitule « Modifier l'élément choisi · n° i » ; un clic sur une pièce du dessin la choisit et, au téléphone, la page
descend jusqu'à son panneau (`data-voir`, js/biblio.js) ; les boutons d'ajout sont précédés de « Ajouter un élément : » ;
la ligne « non calculés » (centre de cisaillement, I_t, I_w) renvoie à « Formules de section », dont un bouton s'ajoute à
l'en-tête des Résultats.

**Défaut corrigé au passage (téléphone, antérieur à cette révision).** Au téléphone, c'est la page qui défile (§ 8.5) ;
mais la bibliothèque gardait la hauteur de l'écran (`flex: 1 1 0` de `css/bibliotheque.css`), son contenu en débordait,
et la barre du bas — collante dans `.main` — remontait avec le bord de `.main` : à 453 px de haut sur 844 après 391 px
de défilement, posée SUR le panneau de la pièce choisie (vu sur une capture, puis mesuré). La page Autres donne désormais à
la bibliothèque la hauteur de son contenu (`css/bibliotheque-autres.css`) ; le harnais mesure la barre après défilement.
**Le même défaut existe sur la page Béton** (barre à 663 px au lieu de 782 après 181 px de défilement, mesuré le
01/12/2026) : il n'est pas corrigé ici, la règle commune (`css/bibliotheque.css`) relevant des trois bibliothèques.

### 9.5 Les contrôles

| Suite | Ce qui est comparé |
|---|---|
| `tests/test_rdm_formulaire.py` (28) | l'évaluateur ; chaque formule des 8 fiches de poutres à une travée, variantes comprises, contre la résolution générale sur 40 jeux de données tirés au hasard (20 440 comparaisons) ; la couverture des tronçons ; les fractions des continues (2 à 5 travées) contre les coefficients publiés et la résolution générale ; les rotations du formulaire ; les tables de plaques contre « Calculer » et contre 14 valeurs publiées (Timoshenko & Woinowsky-Krieger, tableaux 8, 29 et 35, § 46) ; les formes simples des sections ; la recette ; des mutations (une formule faussée, un coefficient faussé de 1 % : rouge) |
| `tests/test_api_web_bibliotheque_autres_formulaire.py` (53) | la vue de départ ; les anciennes adresses ; la saisie gardée ; le contenu des fiches et leur exemple = le moteur ; « Ouvrir ce cas dans le calculateur » ; « Formules de ce cas » ; le lien direct ; une fiche refusée plutôt qu'un chiffre faux ; HTML bien formé ; l'ORDRE des 24 fiches (schéma, formules, bloc replié fermé, exemple) ; les indices composés (z<sub>k+1</sub>) ; mutations de la lecture de la vue, de la saisie gardée, du bloc replié, des formules perdues |
| `tests/test_api_web_bibliotheque_autres.py` (69) | inchangé sur le fond : il SUIT le changement (ses appels au calculateur portent `vue=calculer`) |
| `site/web/verifier_site.js`, filtre `bibliotheque_autres` (229 contrôles, 01/12/2026) | aux quatre formats (1 440 × 900, tablette 1 180 × 820 et 820 × 1 180, téléphone 390 × 844) : le Formulaire au départ, la fiche mesurée comme un outil (rien ne dépasse, textes du schéma de 10 px au moins, cibles de 40 px au doigt, les deux choix d'une étape côte à côte), le bloc replié (fermé, ouvert d'un geste, refermé ; imprimé en entier), une fiche par lien direct, « Ouvrir ce cas dans le calculateur », le retour à la fiche avec la saisie gardée, une ancienne adresse qui ouvre « Calculer », l'impression d'une fiche sans saisie, une pièce de section choisie sur le dessin ; au PC, la PREMIÈRE FORMULE dans le premier écran (Poutres, Plaques, Sections, la continue), le lien direct copié, le choix au clavier (le focus gardé) ; au téléphone, la barre du bas au bas de l'écran une fois la page défilée |

### 9.6 Limites, et ce qui reste à contrôler

- Les coefficients de plaques sont ceux du MOTEUR, à ν = 0,3 ; la table publiée n'est comparée que sur 14 cases (les
  autres reposent sur les contrôles du § 8.6). La fiche `EAEA` n'a pas de tableau publié cité : la table est calculée.
- La poutre continue n'a de fiche qu'à travées égales sous charge uniforme sur toutes les travées ; les autres cas sont
  dans la fiche « Méthode générale » et le calculateur.
- Les ouvrages cités en référence (Timoshenko & Woinowsky-Krieger, *Techniques de l'ingénieur* C 2 060) n'ont pas été
  rouverts pour cette révision : les valeurs comparées sont celles déjà relevées dans les tests du § 8.6.


## 10 · Lot DH (16/12/2026) — le rapport de flèche : le plus petit L/…, sa base écrite

**Le défaut, NON CONSERVATIF.** Une poutre continue rapportait sa PLUS GRANDE flèche à sa PLUS GRANDE travée. La continue
8 + 2 m, q = 30 kN/m sur la seule travée 2, E·I = 2 100 kN·m², écrivait « −5,87 mm · x = 4,62 m · L/1 364 » : la flèche
de la travée 1 (qui se soulève), rapportée à 8 m. Or la travée 2 descend de 2,62 mm sur 2 m : L/763 — la travée la plus
proche de sa limite se lisait presque deux fois plus large qu'elle n'est. La console écrivait « 2L/315 », une notation que
le reste du site n'emploie pas (§ 8.7, PBA-02).

**La règle** (celle du choix de profilé, décisions du propriétaire des 14 et 15/12/2026, étendue à la bibliothèque) :

- chaque travée est rapportée à SA portée, la console à 2 × sa longueur — `rdm.poutres.FACTEUR_BOUT_LIBRE`, la source de
  la convention, importée (le littéral « 2.0 if console » de l'écran a disparu) ;
- le rapport écrit est le PLUS PETIT des L_i/|f_i|, travée par travée, sur les extrêmes exacts de chaque travée que le
  moteur nomme (`extremes["travees"]`) ; deux rapports égaux à 10⁻⁹ près : la travée de la plus grande flèche, sinon la
  plus à gauche (`api_web/biblio_poutres.fleche_rapportee`) ;
- « L/n » est suivi de sa base, « , L = … », quand L n'est pas la portée unique de la poutre : « L = L2 = 2,00 m » (une
  travée parmi des travées inégales), « L = 2 × 2,00 m » (la console) ; rien pour une travée unique ou des travées toutes
  égales ;
- la ligne « f_max » du tableau et la bande gardent la PLUS GRANDE flèche et son x (c'est ce que dit « flèche
  maximale ») ; le rapport qui suit est celui de la travée qui gouverne et, quand ce n'est pas la travée de f_max, SA flèche
  et SON x entre parenthèses (décision du bureau du 16/12/2026 : écrire 9,02 m à côté de −5,87 mm le ferait lire là, et
  remplacer la valeur ferait de « f_max » une flèche qui n'est pas la plus grande) ; la feuille de calcul écrit la flèche
  de cette travée (« Flèche de la travée L2, qui gouverne le rapport ») ;
- l'avertissement des grandes flèches se décide sur le même rapport et dit sa base : « Flèche supérieure à L/100,
  L = 2 × 2,00 m : hors du domaine des petites déformations… » ;
- un très grand rapport s'écrit « L/> 100 000 » (avant : rien), décidé sur le nombre ÉCRIT ;
- **plaques** : la bande écrit sa base, « L/62, L = b = 2,00 m » (le côté nommé : « a » quand a ≤ b) ; la convention
  L = min(a ; b) est gardée — le plus petit côté donne le plus petit rapport, le sens sûr.

| Cas | Avant | Après |
|---|---|---|
| Continue 8 + 2 m, q = 30 kN/m sur la travée 2, E·I = 2 100 kN·m² | « −5,87 mm · x = 4,62 m · L/1 364 » | « −5,87 mm · x = 4,62 m · L/763, L = L2 = 2,00 m (2,62 mm en x = 9,02 m) » |
| Continue 6 + 4 m (2 kN/m sur la travée 1, 40 kN/m sur la travée 2), E·I = 21 000 kN·m² | « 4,58 mm · x = 8,10 m · L/1 309 » | « 4,58 mm · x = 8,10 m · L/873, L = L2 = 4,00 m » |
| Console 2 m, P = 10 kN au bout, E·I = 2 100 kN·m² | « x = 2,00 m · 2L/315 » | « x = 2,00 m · L/315, L = 2 × 2,00 m » |
| La même, E·I = 420 kN·m² | « 2L/63 » ; « Flèche supérieure à 2L/100 » | « L/63, L = 2 × 2,00 m » ; « Flèche supérieure à L/100, L = 2 × 2,00 m » |
| Plaque 3 × 2 m (acier, t = 10 mm, les autres saisies par défaut) | « L/62 » | « L/62, L = b = 2,00 m » |
| Plaque 4 × 1 m, bords x = 0 et x = a libres, y = 0 et y = b en appui simple, t = 200 mm | « L/2 021 756 » | « L/> 100 000, L = b = 1,00 m » |

**Une écriture pour tout le site.** Le texte « L/… » et sa base s'écrivent dans `api_web/fleche.py` (le choix de profilé,
la bibliothèque, le bois : écran, dessin et note), un fichier versionné ; la longueur de la base est une saisie, écrite par
la règle de saisie (`docs/site/MODULES_SITE.md` § 4 bis). Les contrôles : `tests/test_notation_fleche.py` (la garde de
classe — le n écrit est le plus petit L_zone/max|f_zone| d'une référence indépendante, l'oracle rationnel et une lecture
dense ; aucun « 2L », aucune base manquante, aucun « L/{…} » écrit hors du formateur) ; `tests/test_api_web_ecritures.py`
(les sorties figées à l'octet, les textes ci-dessus par le routeur) ; `tests/test_audit_petits_beton_a.py` (PBA-02, le
contrôle suit) ; le harnais, filtre `bibliotheque_autres` : la ligne « f_max » et la bande de la continue 8 + 2 m et de la
console, vues aux quatre formats, rouges sur « L/1 364 » et « 2L/315 ».

## 11 · Lot DH, étape 4 (P11) — les décisions du bureau du 19/12/2026

- **L'annexe A2 de la note de la Section quelconque** (« Frontière exacte ») : chaque boucle en ligne de groupe
  (« contour 1 », « trou 2 »), chaque arête par son seul numéro — « 1.1 … 4.4, 2.1 (trou) » se lisait comme un nombre
  décimal (reliquat 2).
- **La désignation affichée** (K4.7) : les boutons de taille de la Section quelconque écrivent `ecrite(nom)` sans la
  famille (« 114,3×6,3 » ; la clé reste dans data-sq-profil), la phrase et le nom d'objet aussi.

## 12 · Plaques : le moment de torsion et le plus grand moment (24/12/2026)

**Le défaut, NON CONSERVATIF.** « M_max, plus grand moment de flexion » et « σ_max » étaient le plus grand de |M_x| et |M_y| :
les moments de deux directions choisies. Le moment de torsion M_xy, que le moteur calculait déjà, n'était ni lu ni montré. Sur
trois appuis et un long bord libre, la plaque se tord et la charge descend surtout par deux forces de coin : M_max était 1,02
fois trop faible à a/b = 2,5, 1,12 à 3, 1,42 à 4, 2,13 à 6 et 3,66 à 10, sans avertissement. Les 22 autres jeux de bords calculés
avaient le bon M_max, mais ni M_xy, ni la force des coins, ni von Mises.

**La règle** (`rdm/plaques.py`) :

- M_max est le plus grand moment PRINCIPAL de la plaque : M = (M_x + M_y)/2 ± √(((M_x − M_y)/2)² + M_xy²) (Timoshenko &
  Woinowsky-Krieger, § 10), avec sa position ; σ_max = 6·M_max/t². M_x et M_y affichés n'ont pas changé ;
- M_xy, le plus fort moment de torsion, et la FORCE DE COIN R = 2·|M_xy| (§ 22) ont leur ligne. Vers le bas, le coin tend à se
  soulever et l'appui doit le tenir ; vers le haut (le bout d'un bord libre), l'appui la porte. Un coin qui touche un
  encastrement n'en a pas ;
- acier et aluminium : la contrainte de VON MISES, 6·√(M_x² + M_y² − M_x·M_y + 3·M_xy²)/t² (EN 1993-1-1 § 6.2.1(5)), la même sur
  les deux faces ;
- béton : les moments des ARMATURES, |M_x| + |M_xy| et |M_y| + |M_xy| au point le plus chargé (règle de Wood et Armer, prise du
  côté sûr quand les deux termes sont de signes contraires) — pas M_max, qui n'est dans aucune des deux directions des barres ;
- « autre matériau » : ni l'un ni l'autre ;
- l'écart de convergence (la moitié des termes) couvre aussi M_max et M_xy ; les fiches portent β_xy, le moment de torsion au
  coin de deux bords appuyés ;
- plaque symétrique : de deux points jumeaux à égalité, chaque maximum nomme le plus à gauche, puis le plus bas (avant, l'arrondi
  du calcul en décidait).

| Trois appuis, y = b libre | Avant | Après | Éléments finis indépendants |
|---|---|---|---|
| Acier, 2 × 0,4 m, t = 30 mm, 200 kN/m² | M_max 10,28 kN·m/m ; σ_max 68,5 MPa | 18,11 ; 120,7 ; von Mises 194,6 MPa ; coins 33,7 kN vers le bas, 31,9 vers le haut | 18,110 ; 120,7 ; 194,7 |
| Dalle C30/37, 4 × 1,2 m, t = 120 mm, 10 kN/m² | 4,09 | 5,11 ; armatures 6,30 (x) et 4,87 (y) | 5,118 ; 6,299 |
| La même, 6 × 1,2 m | 4,29 | 8,05 ; armatures 9,30 (x) | 8,052 ; 9,302 |
| Acier, 4 × 0,4 m, t = 30 mm, 40 kN/m² | 2,08 | 7,61 | 7,606 |

**Les contrôles** (`tests/test_rdm_plaques.py`, § 7) : l'état à la main (en-tête de la suite) ; les 26 jeux de bords calculés ×
7 rapports de 0,1 à 10, M_max jamais sous le moment principal lu sur une autre grille ; la force de coin contre la double série
de Navier et la valeur publiée (0,065·q·a² pour la plaque carrée) ; l'ÉQUILIBRE — réactions des bords et forces de coin font q·a·b
et le moment de la charge autour des deux axes ; la recherche du maximum contre la lecture dense (`outils/oracle_plaques.py`,
26 plaques, borne 10⁻⁹, 10⁻⁶ pour les armatures). À l'écran (`tests/test_api_web_bibliotheque_autres.py`) : aucun moment écrit ne
dépasse le M_max écrit, sur tous les jeux de bords.

*Le temps.* Le moteur cherche trois à cinq maximums de plus. Le champ s'écrit désormais en facteur (`Famille.derivees` : la même
somme, quatre à cinq fois moins d'opérations) : le calcul d'une plaque prend à peu près le temps d'avant (quatre encastrements :
0,9 → 0,6 s de processeur ; trois appuis et un libre : 0,11 → 0,13 s).

## 13 · Poutres : une cornière libre latéralement (24/12/2026)

**Le défaut, NON CONSERVATIF.** Une cornière était calculée avec I_y et W_el,y comme si son aile était un axe principal, et y
s'appelait « axe fort ». Ce n'est vrai que si elle est tenue de côté sur toute sa longueur, ce que rien ne disait. Libre, elle
part aussi de côté : flèche 1,39 à 1,54 fois et contrainte 1,14 à 1,30 fois plus grandes (les 233 cornières, les deux axes).

**La règle** (`rdm/flexion_deviee.py`) : pour un profilé dont I_yz n'est pas nul — les familles L et LI, et elles seules —, un
réglage « Latéralement : libre | tenue », LIBRE par défaut (aussi pour une ancienne adresse).

- *Libre*, flexion autour de y : I = I_y − I_yz²/I_z ; σ = M·(I_z·z − I_yz·y)/(I_y·I_z − I_yz²) lue à tous les points du contour,
  donc W = (I_y·I_z − I_yz²)/max|I_z·z − I_yz·y| ; la flèche latérale vaut |I_yz|/I_z fois l'autre. Autour de z, y et z échangent
  leurs rôles. La somme M_u/W_u + M_v/W_v n'est pas employée : les deux fibres extrêmes ne sont pas au même point, elle dépasse la
  contrainte de 1 à 67 %.
- L'avertissement « hors du domaine des petites déformations » (L/100) regarde les deux flèches et nomme celle qui dépasse. L 200×100×10,
  10 m, 1,3 kN/m : 96,9 mm (L/103), mais 131,5 mm de côté (L/76) — « Flèche latérale supérieure à L/100 ».
- *Tenue* : I_y et W_el,y, le calcul d'avant ; l'hypothèse écrit « tenue latéralement sur toute sa longueur ».
- Dans les deux cas, la charge est supposée passer par le centre de cisaillement (pas de torsion), et les appuis tenir la barre
  de la même façon dans les deux plans.
- Les axes d'une cornière se nomment par l'aile à laquelle ils sont parallèles (« y (parallèle à l'aile de 90) »).

| Deux appuis, charge répartie | Avant | Après (libre) | Fibres indépendantes |
|---|---|---|---|
| L 100×100×10, 3 m, 3 kN/m | 8,53 mm ; 137,1 MPa | 13,01 mm ; latérale 7,63 ; 170,5 MPa | 13,01 ; 7,63 ; 170,4 |
| L 150×90×10, 4 m, 3 kN/m, axe y | 8,93 ; 112,6 | 13,33 ; latérale 14,64 ; 142,8 | 13,34 ; 14,64 ; 142,5 |
| L 150×90×10, 3 m, 1,5 kN/m, axe z | 5,16 ; 80,5 | 7,70 ; latérale 2,32 ; 96,7 | 7,70 ; 2,32 ; 96,7 |
| L 200×100×10, 5 m, 4 kN/m, axe y | 12,72 ; 134,1 | 18,64 ; latérale 25,28 ; 168,2 | 18,64 ; 25,28 ; 168,2 |

**Les contrôles** : `tests/test_rdm_flexion_deviee.py` (le calcul à la main ; les 466 calculs contre une intégration par fibres
écrite dans la suite, à 0,5 %) et `tests/test_api_web_bibliotheque_autres.py` (un calcul fait avec I_y seul porte toujours la mention
« tenue latéralement »). Au passage, E·I et W s'écrivent avec quatre décimales dans les lignes d'une petite section (moins de 50) :
« 0,5 » pour 0,46 kN·m² ne se refaisait pas à la main.

**Une seule charge, de valeur 0** (relecture du 24/12/2026) : tout est nul. Avant, le calcul s'arrêtait sur la comparaison des formules à la
résolution générale (« x_M (3 ≠ 6) ») : l'abscisse d'un maximum nul n'a pas de sens (`rdm/poutres.cas_ecole`).

## 14 · Section quelconque : le contrôle de la note, sans fausse alerte (24/12/2026)

**Le défaut.** La note écrivait « Le contrôle NE TIENT PAS : à signaler au bureau » alors que ses valeurs étaient justes. Sept causes,
toutes dans le CONTRÔLE, aucune dans le calcul. Un tube ouvert d'environ un demi-tour ou plus (19 alertes sur 46 tubes essayés) :

- la forme fermée du tube entaillé prenait R·cos Δ au bord de l'entaille ; au-delà d'un quart de tour, le coin le plus avancé est
  INTÉRIEUR, r·cos Δ ;
- le polygone fin ne donnait pas les mêmes sommets au tube et à son entaille : au bord de l'entaille, un copeau déplaçait la fibre
  extrême (W faux de 4·10⁻⁴ à 3·10⁻², pour un seuil de 10⁻⁴).

Et cinq autres, trouvées sur des sections tirées au hasard :

- une pointe taillée par des coupes (un gousset en triangle) : le polygone la lisait à mi-hauteur de sa bande, W au double ;
- un outil qui affleure la pièce (un trou qui enlève tout un bout) : le copeau d'arrondi, 10⁻¹⁴ mm, passait pour la face enlevée
  (33 plats sur 240) ;
- deux entailles qui se touchent : leur bord commun passait pour de la matière (22 tubes sur 40) ;
- une matière sans arc : l'écart n'est que l'arrondi, qui ne décroît pas, et la note disait « NE CONVERGE PAS » ;
- une tôle cintrée : à 1 024 côtés par tour, un arc presque plat n'avait que quelques cordes (49 tôles sur 60).

**La règle** (`rdm/section_formes_fermees.py`, `rdm/section_controle.py`) : la fibre au bord d'une entaille se cherche sur les deux
rayons ; un cercle n'a qu'UNE liste de sommets — les angles de la grille et les bouts de tous ses arcs —, la même pour toutes les
formes qui le touchent. Les fibres d'une bande se lisent sur les deux droites qui bordent la matière, d'un bout à l'autre ; ce qui est
plus mince que 10⁻⁹ fois la section n'est pas de la matière ; deux lignes de la grille à 10⁻⁹ mm, deux entailles qui se touchent n'en
font qu'une ; sous 10⁻⁹, un écart n'a plus à décroître. Un cercle dont aucun arc n'atteint 45° a une grille plus serrée : son plus
grand arc reçoit le quart des côtés d'un tour, et la note le dit (« plus serré sur un arc de moins de 45° »). Les seuils ne changent
pas (10⁻⁴ pour le polygone, 10⁻⁹ pour la forme fermée), les valeurs calculées non plus.

| Tube, entaille radiale en haut | W haut de la note (cm³) | Contrôle avant | Contrôle après |
|---|---|---|---|
| Ø 100 × 10, 200 mm | 3,687 (la main : 3,687) | ne tient pas (forme fermée 27 %, polygone 1,1 %) | tient (2·10⁻¹⁴ ; 2,1·10⁻⁵) |
| Ø 100 × 10, 157 mm | 9,720 | ne tient pas (polygone 0,7 %) | tient (1,7·10⁻⁵) |
| Ø 168,3 × 8, 280 mm | 20,194 | ne tient pas (1,6 % ; 0,14 %) | tient (1,8·10⁻⁵) |
| les 46 tubes | | 19 alertes | 0, écart du polygone au plus 4,3·10⁻⁵ |

**Les contrôles** (`tests/test_rdm_section_operations.py` § 3 et § 4) : le calcul à la main du tube ouvert, du gousset (0 ; 0),
(40 ; 0), (100 ; 80), du plat qui reste et d'une tôle cintrée (R 2 000 × 10, 300 mm d'arc : I_y = 33 258 mm⁴) ; les 46 tubes, 127 plats
affleurés, les entailles qui se touchent, 60 tôles cintrées, seuils inchangés ; et le contraire — A, I ou l'un des quatre W faussé
exprès de 10⁻³, le contrôle dit « ne tient pas » ; une mutation par cause.

## 15 · Section quelconque : la ligne de commande se lit mot à mot (24/12/2026)

**Le défaut.** La lecture jetait les mots qu'elle ne comprenait pas, sans rien dire. « hea 200 » puis « plat 220 12 z 101 » posait le
plat à z = 0 (I_y = 3 695 cm⁴ au lieu de 5 502) ; « plat 220 z 101 » posait un plat 220 × 101 ; « coupe y 10 z 20 » ne faisait
qu'une des deux coupes ; « plat 1_0 1_2 » un plat 10 × 12.

**La règle** (`api_web/biblio_sections_commande.py`) :

- « y … » et « z … » se lisent pour toutes les pièces (tube, plat, rond, profilé) comme pour un trou ;
- la commande se lit mot à mot : un mot ou un nombre de trop, une cote qui manque, un « y » ou un « z » sans son nombre, une
  répétition hors de 2 à 360 — « Commande non comprise : « … » », et le document ne change pas ;
- un nombre se lit comme dans les champs du site (`commun.lire_nombre`) : « 1_0 », « inf » et « nan » sont refusés ;
- un profilé se nomme par sa taille (« hea 200 ») ou par son nom entier (« hl 1000 a », « chs 168,3x8 ») : chaque complétion
  proposée s'exécute (avant, 66 des 128 essayées étaient refusées : les creux, les cornières, les HL).

| Commande | Avant | Après |
|---|---|---|
| « hea 200 », « plat 220 12 z 101 » | le plat à z = 0 : I_y 3 695 cm⁴, W haut 389 cm³ | à z = 101 : 5 502 cm⁴, 746 cm³ (la main : 5 502 ; 746) |
| « trou 30 z abc » | percé à z = 0 | refusée |
| « coupe y 10 z 20 » | une coupe sur deux | refusée |
| « ipe 300 plat 100 10 » | l'IPE seul | refusée |

**Les contrôles** (`tests/test_api_web_biblio_sections_editeur.py` § 4) : l'état du constat à la main ; les sept commandes, chacune avec
neuf fins fausses, rendent un message et le même document ; chaque complétion s'exécute ; deux mutations.

## 16 · Section quelconque : quatre cornières dont l'arrondi dépasse l'épaisseur (24/12/2026)

**Le défaut.** Pour L 45×45×3, 65×65×4, 75×75×4 et 90×90×5, l'arrondi du bout de l'aile, r₂, est plus grand que l'épaisseur t : l'arc
traversait la face extérieure et revenait par une boucle de 0,5 mm hors de la cornière. La boîte faisait 45,5 mm pour 45, les
modules du côté du talon étaient 2 à 4 % trop petits (45×45×3 : 3,99 cm³ au lieu de 4,16), et la note d'une de ces cornières, seule et
entière, disait « à signaler au bureau ».

**La règle** (`rdm/section_profils._corniere_mince`) : l'arc s'arrête à la face extérieure, à r₂ − √(r₂² − (r₂ − t)²) du bout de l'aile
(0,02 à 0,04 mm). A, I et G restent ceux du catalogue (à 2·10⁻⁴) ; W du côté du bout de l'aile, 0,04 à 0,13 % de plus que lui. Le
catalogue ne change pas, une cornière de la rubrique Poutres non plus. Tenu par `tests/test_rdm_section_libre.py` § 4 (le calcul à la main ;
la boucle du polygone nominal, seule différence avec le catalogue).

## 17 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **La feuille de calcul des poutres écrit le calcul du RAPPORT de flèche** qu'elle publie (reliquat 6) : « L₂/|f₂| = 2 000 / 2,62 = L/763 »,
  « 2·L/|f_max| = 2 × 6 000 / 771,43 = L/16 » pour une console. |f| garde les deux décimales de sa ligne, et n'en prend une de plus que
  s'il la faut pour retrouver le rapport publié (`biblio_poutres._groupe_rapport`).
- **L'exemple d'une fiche** écrit ses données d'une façon : une charge entière (« P = 20 kN »), une longueur à deux décimales.
- **Les refus de la Section quelconque** (tube trop épais, rayons, secteur, perçage…) répètent la saisie avec la virgule et le signe
  « − » (`acier.ecriture`) — « t = 5.5 mm », « r_int = 12.5 mm » se lisaient ; `tests/test_point_decimal.py` les provoque.
- **Une saisie, la même écriture dans le champ et dans la feuille** (24/12/2026) : L, a, b et q à deux décimales au moins, plus celles qu'on a tapées
  (« 6,00 m », « 6,005 m » — la feuille écrivait « 6,01 ») ; E, I et ν tels que tapés, l'E_cm d'un béton au MPa ; D = E·t³/(12·(1 − ν²)) à quatre
  chiffres (« 19,23 kN·m », décision 7 bis). Un début de charge après sa fin : « « charge 1, début » remis à 0, la fin au bout de la poutre ».

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 18 · Révision du 31/12/2026 — moins de choses autour des outils

Demande du propriétaire, pour les trois bibliothèques (`docs/site/BIBLIOTHEQUES.md` § 11). Ici :

- **une fiche du Formulaire n'a plus de bande** au bas de l'écran : elle répétait l'exemple, écrit dans la fiche, et trois
  boutons déjà posés en haut à droite (« Ouvrir ce cas dans le calculateur », « Lien direct », « Imprimer ») ; l'adresse
  n'est plus écrite sous le titre ;
- **la barre d'un calcul** ne nomme plus ses groupes quand les champs le disent ; celle des plaques tient sur une ligne ;
  « Rigidité » dit à quoi elle sert : « pour la flèche » ;
- **les tronçons d'une fiche de poutre** ont leur titre, « Par tronçon ».

Aucune formule, aucune valeur n'a changé.
