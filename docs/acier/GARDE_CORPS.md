# Garde-corps — document de référence

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

*Version 3.2, livrée le 06/11/2026 (versions 3 et 3.1 le 05/11/2026, version 2 le 05/11/2026,
version 1 le 04/11/2026). Page
« Garde-corps » (tuile Autres), moteur `acier/garde_corps/`, étude de conception
`docs/acier/GARDE_CORPS_ETUDE.md`.*

**Ce que la version 3 change.** Trois cas courants de plus, pour couvrir l'essentiel des
garde-corps d'un bureau : la FIXATION LATÉRALE en nez de dalle (platine verticale en applique,
couple d'ancrages, montant vérifié sur H + d_h, soudure par deux cordons longitudinaux), le
garde-corps SANS MONTANT entre deux murs (la main courante porte de mur à mur sur toute la
longueur, ses réactions aux murs sont données) et le garde-corps RAMPANT (escalier : la pente
incline l'élévation, les entraxes se mesurent suivant la pente) ; la catégorie « plateforme
industrielle » (EN ISO 14122-3, 0,3 kN/m à confirmer) ; les panneaux disent « verre, tôle »
(et « câbles », retiré le 24/12/2026 : § 12). La NOTE est composée en vraie typographie (symboles indicés, formules par groupe dans
l'ordre de lecture, résultat À LA SUITE du calcul et seuls les taux η calés à droite), elle dit
« vérification à l'ELS » et non plus « méthode du bureau », l'épaisseur de la platine t_p est
imprimée face à l'épaisseur requise, et les chevilles sont au pluriel. La version 2 avait
apporté le menu des types, les quatre charges nommées en cas distincts, la main courante sur
deux appuis ou continue, la portée des barreaux déduite, les tableaux cliquables et les six
vues en dessin technique.

**Version 3.1 — relecture du bureau (05/11/2026).** Les contraintes admissibles sont DÉRIVÉES
de la nuance et de l'épaisseur de chaque pièce (lot A : tableau 3.3 ANB, 3.4 ANB pour le S355 N/NL
et le S460 N/NL) : σ_adm = f_y/1,5 (156,7 N/mm² pour le S235 jusqu'à 16 mm), τ_adm = σ_adm/√3 (90,5), et la
contrainte équivalente σ_eq = √(σ² + 3τ²) ≤ σ_adm est vérifiée (les constantes 160 et 90 étaient
fausses — P-12 de l'étude). Relecture complète des douze notes avec un RECALCUL INDÉPENDANT
(452 grandeurs, aucun écart) : six défauts corrigés — les lisses intermédiaires étaient prises
sur l'axe fort (P-13), un montant d'angle imprimait le cisaillement d'une direction et le taux
de l'autre, les blocs console et barreaux n'écrivaient ni V ni τ ni la formule de flèche, la
conclusion annonçait « remplissage et ancrage vérifiés » même sans remplissage ni ancrage
vérifié, la ligne des références se tronquait, et des détails de forme (σ_lim nommée σ_adm à
l'ELS, « 0.5 » et « 0.125 » à point décimal, N signé sans dire compression ou traction,
« verre, tôle » sans câbles). L'écran propose l'OPTIMAL à chaque choix de profilé (★ le plus
léger qui tient, son taux, le bouton « Prendre l'optimal », la ligne marquée ★ dans le tableau).

**Version 3.2 — la disposition refondue (06/11/2026).** Le bureau a refusé l'écran de la 3.1 :
« quatre dessins l'un en dessous de l'autre », « un montant, puis une liste de tableaux, un
montant, une liste de tableaux », « un menu avec charges, montant, ancrage… ça ne va pas du
tout ». PLUS D'ONGLETS. À gauche ce que le calcul PRODUIT : l'élévation, UN SEUL dessin de
détail à la fois (coupe A-A, plan, platine, fixation, section — un sélecteur), et la carte
RÉSULTAT qui porte une ligne par élément avec, pour chaque élément dimensionné, SA SECTION à
choisir sur place et le bouton « ★ » qui nomme le plus léger qui tient et ouvre, en popover, le
tableau des profilés (un clic retient). À droite ce qu'on SAISIT, en trois cartes toujours
visibles : DÉFINITION, CHARGES, FIXATION. En bas, repliés : efforts, formules, identification,
méthode ; les paramètres de la méthode en popover à côté du switch. Même moteur, mêmes clés de
widgets, mêmes résultats (§6). Et un CODE COULEUR des taux, le même partout (tableaux des
profilés, pastilles, barres, pastilles η de la note) : ROUGE au-dessus de 100 %, VERT FONCÉ de
95 à 100 %, VERT PÂLE en dessous — ce sont les trois statuts du moteur, dont le seuil
d'attention passe de 0,85 à 0,95 (P-14 de l'étude).

**Audit du 28/11/2026 — trente-trois constats corrigés** (§10) : la fixation est vérifiée sur CHAQUE montant (et non
plus sur le seul montant au taux de section le plus haut), la charge Q de la main courante et la pression q_r du
remplissage descendent jusqu'aux montants, à leur fixation et aux murs, la platine tirée prend l'enveloppe annoncée, la
soudure d'un plat d'angle porte P₂, les barreaux plats de champ sont vérifiés au DÉVERSEMENT (le cas par défaut passe de
64 % à 78 %, gouverné par les barreaux), une pièce de fixation refusée rend le statut « refus » (plus jamais « Conforme »),
les saisies hors domaine sont refusées par leur nom. Les choix de modèle qui restent au bureau sont au §10.

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `acier/garde_corps/types.py` | les cinq TYPES du menu ; chacun pose le système (montants verticaux, consoles au mur) et le remplissage (barreaux, lisses, panneau, aucun) |
| `acier/garde_corps/charges.py` | les quatre charges nommées : q_h (Tab. 6.12 par catégorie — dont « plateforme industrielle », EN ISO 14122-3 —, ou valeur libre, ou P direct), q_v, Q_r (NBN B 03-004 : Q_k,h2), q_r ; en option Q, ponctuelle en tête (NBN B 03-004 : Q_k,h1) ; les cas de charge (distincts, ou cumul 1 + 2) ; le tableau des hypothèses avec l'origine de chaque valeur |
| `acier/garde_corps/geometrie.py` | la forme en plan (droit, L, U), les tronçons à entraxes libres (réguliers ou saisis), les extrémités (montant, mur), les MONTANTS avec leur longueur tributaire par direction (angles compris) ; SANS MONTANT quand les deux bouts sont ancrés et qu'il n'y a qu'une travée ; la PENTE d'un rampant |
| `acier/garde_corps/bibliotheque.py` | les sections : 879 creux du catalogue, 56 plats et 8 ronds de stock, sections libres (tube, caisson, plat, rond) par `familles.calculer` ; axe fort = sens de h |
| `acier/garde_corps/membres.py` | la mécanique : console (M = P·H, f = PH³/3EI), poutre sur deux appuis (qL²/8 + QL/4, 5qL⁴/384EI) ou CONTINUE (charge sur les travées les plus défavorables : 0,125 / 0,1167 / 0,1206 qL²), vérification σ = M/W + N/A, τ = V/A_v, flèche ; limites ELS et Eurocode |
| `acier/garde_corps/fixation.py` | la soudure sur la platine comme cas du module Soudures (C6 tube, C3 plat, C8 rond plein, plat d'angle et section libre ; C8 à deux cordons longitudinaux pour la platine latérale) ; la platine boulonnée sur la dalle (bras de levier, rangée tendue, boulons EN 1993-1-8 ou chevilles ETA, flexion de la platine, épaisseur requise) ; la PLATINE LATÉRALE en nez de dalle (couple d'ancrages z = e_x, arrachement P, torsion d'un montant d'angle, platine en console du nu du montant à la colonne d'ancrages) |
| `acier/garde_corps/etat.py` | les cas, les défauts (RHS 50x30x3), le JSON (version 3), la vérification complète sous chaque cas de charge (montants un à un — sur H + d_h en latéral —, main courante, barreaux ou lisses, consoles, soudure et platine ; sans montant : la main courante porte de mur à mur et ses réactions sont nommées), les CANDIDATS par rôle et le plus léger qui tient |
| `acier/garde_corps/formules.py` | les formules écrites comme à la main, par BLOC (cas gouvernant, autres cas et leur taux, substitutions testées contre le moteur) : montant, console, main courante (deux appuis ou continue), barreaux, platine ; la soudure reprend celles du module Soudures |
| `acier/garde_corps/schemas.py` | les six vues en dessin technique : élévation (inclinée pour un rampant), coupe A-A, vue en plan, platine en plan ou platine latérale vue de face, coupe sur la fixation ou coupe horizontale, section |
| `acier/garde_corps/note.py`, `note_a3_textes.py`, `note_a3_vues.py` | la note PDF (§ 18) : le document (la page de garde, le récapitulatif, la note A3 de chaque garde-corps) ; ce que chaque note dit ; ses dessins |
| `modules/garde_corps.py` | l'écran sans onglets (version 3.2) : élévation + un dessin de détail au choix, carte RÉSULTAT avec la section de chaque élément et son bouton « ★ » (tableau des profilés en popover), cartes DÉFINITION / CHARGES / FIXATION, détail replié ; `modules/liaison.py` : la liaison état → widgets partagée |
| `tests/test_garde_corps_moteur.py`, `_formules.py`, `_schemas.py`, `_ecran.py`, `_note.py` | les tests (110 + 62 + 75 + 66 + 71) ; `tools/captures_garde_corps.js` : neuf états × quatre largeurs, mesures de ce que l'œil voit, clic sur une ligne de tableau (dans son popover) dans un vrai navigateur |

## 2 · Le modèle

**Types.** Barreaudage vertical (défaut), lisses horizontales, remplissage en panneau, main
courante seule sur montants, main courante murale sur consoles. Le type est un préréglage :
il pose le système et le remplissage, tout le reste reste libre.

**Montants.** Le garde-corps est une ligne en plan (droit, L, U) découpée en travées ; les
entraxes sont réguliers (longueur et entraxe maximal) ou saisis un à un. Chaque montant est une
console de hauteur H chargée en tête par P₁ = q_h × s_trib (s_trib = demi-somme des entraxes
voisins) et N = q_v × s_trib ; un montant d'angle reçoit une demi-travée de chaque tronçon,
dans deux directions perpendiculaires. **La pièce d'angle** se pose dans l'axe d'un tronçon ou de
l'autre, ce que rien ne dit : elle est vérifiée dans les deux orientations (les deux poussées échangées),
la pire gardée — la section d'un montant ni carré ni rond, sa soudure (second audit du 23/12/2026), sa
platine latérale (quelle que soit la section : elle s'applique sur l'un ou l'autre nez de dalle), et la
console d'angle d'une main courante murale, sa soudure, sa platine et ses ancrages (contre l'un ou l'autre
mur). La saisie par un bout ou par l'autre rend donc les mêmes taux. Depuis l'audit du 28/11/2026 (§10) : la charge ponctuelle Q de la main
courante, posée au droit du montant, s'ajoute à P₁ (« somme ») ou forme un cas à part (« max ») ;
sous une main courante CONTINUE, un appui intérieur reçoit la réaction de la poutre continue, la
charge sur les travées les plus défavorables
(k_R·q·L : 1,25 / 1,20 / 1,223 pour 2 / 3 / 4 travées égales ; travées inégales : k_R·q·s_trib, la même réaction rapportée à la
demi-somme des entraxes) ; la pression q_r du remplissage
(cas 4) arrive par ses réactions à leur hauteur (barreaux et panneau : la moitié à la main courante,
la moitié à la lisse basse ; lisses : chacune sa bande). Une extrémité ancrée dans un mur n'a pas de montant : le mur reprend la
demi-travée, et la note dit l'effort à justifier avec la cheville.
La hauteur H : une valeur nulle ou négative est refusée (« Refus : hauteur nulle (H = 0 mm) »,
« … négative (H = −1100,5 mm) ») ; un champ vidé prend 1 100 mm, et l'écran (« Hauteur non saisie :
H = 1 100 mm par défaut ») comme la note (« (champ vide : valeur par défaut) ») le disent — lot B,
brief v12 § 19.1 point 8. Le champ se vide dans la page (champ « vide = défaut », texte indicatif
« 1 100 par défaut ») et l'en-tête de la rubrique dit alors « H 1100 (défaut) ». Comme tout champ
numérique, il se vide quand on clique dedans (sa valeur en gris) et la reprend si on le quitte sans
rien taper ; pour revenir au défaut, on efface (Retour arrière ou Suppr, ou ce qu'on vient de taper : la voie des
claviers de téléphone) — `js/commun.js`,
`viderAuFocus`. Une hauteur de
−0,04 mm s'écrit « −0,04 mm », jamais « −0 mm » (`formats.f_ecart`). L'exemple chiffré de la page 2 d'une note ELS suit la nuance
(σ_adm = f_y/1,5 à 16 mm : 156,7 en S235, 236,7 en S355, 306,7 N/mm² en S460 N/NL).

**Main courante murale.** La main courante est l'élément principal (poutre sur les consoles,
portée l'entraxe le plus grand) ; les consoles, aux mêmes entraxes, sont des consoles de
longueur e sous R_v = q_v·s_trib (flexion, cas 2), R_h = q_h·s_trib (axial, tire la console
hors du mur, cas 1) ; leur platine est tirée (enveloppe des deux modèles).

**Main courante, remplissage.** La main courante est une poutre entre montants fléchie dans
deux plans (q_h horizontal → axe faible, q_v vertical → axe fort), sur deux appuis (défaut :
les lisses sont rarement continues d'un montant à l'autre) ou continue sur n travées. **La règle de la continue**
(second audit du 23/12/2026) : la charge d'exploitation est une action variable LIBRE (EN 1991-1-1 §2.2(1), EN 1990
§1.5.3.9) ; elle se pose sur les travées les plus défavorables pour chaque grandeur — k_M 0,125 / 0,1167 / 0,1206, k_V 0,625
/ 0,6167 / 0,6206, k_f 0,00916 / 0,00992 / 0,00976 pour 2 / 3 / ≥ 4 travées égales, arrondis au-dessus. Sur des MONTANTS,
appuis souples, la flèche se prend comme sur deux appuis (5qL⁴/384EI : § 10.2, point 9). Un barreau est une poutre entre le dessus de la lisse basse (axe à
h_bas) et le dessous de la main courante — sa portée se DÉDUIT de H, de h_bas et des sections ;
une lisse intermédiaire est une poutre entre montants ; chacun sous Q_r à mi-portée (cas 3) OU
q_r × entraxe (cas 4), le pire des deux. Un barreau PLAT posé de champ est aussi vérifié au
déversement (EN 1993-1-1 §6.3.2.2, courbe d, appuis à fourche, η_LT = σ/(χ_LT·σ_adm) ; audit
GC-13). La main courante continue se calcule tronçon par tronçon, sur les travées égales d'un
tronçon (des travées inégales sont prises sur deux appuis ; leurs montants reçoivent la réaction de la poutre continue) ; elle
reprend sa part de q_r. Orientation (version 3.1) : un barreau a sa hauteur h
dans le sens de la poussée (plat de champ : W_el = b·h²/6), une lisse intermédiaire est posée
h vertical comme la main courante, la poussée horizontale fléchit donc son AXE FAIBLE (W_el,z,
I_z) — jusqu'à la version 3 elle était prise sur l'axe fort, côté optimiste. Un panneau n'est
pas vérifié (à justifier par le fournisseur), la lisse basse n'est pas calculée.

**Cas de charge.** Les quatre charges agissent SÉPARÉMENT : cas 1 (q_h seule), 2 (q_v seule),
3 (Q_r seule), 4 (q_r seule) ; le pire gouverne — la note nomme le cas gouvernant de chaque
élément et les autres cas avec leur taux. q_h et q_v chargent la main courante, les montants (ou
consoles) et leur fixation ; Q_r ne charge que le remplissage (son effet sur les montants est un
choix à trancher, §10) ; q_r charge le remplissage, puis la main courante, les montants et leur
fixation. L'option « cumul » fait agir q_h et q_v ensemble (cas 1 + 2, côté sûr) — la fixation
garde AUSSI q_h seule, car q_v comprime la platine et soulage les ancrages ; les charges 3 et 4
restent des cas séparés. Sans remplissage (main courante seule, murale), il n'y a que deux cas.

**Fixation sur la dalle.** La soudure du montant (ou de la console) sur la platine est un cas
du module Soudures : tube sur platine (C6) pour un tube du catalogue, console fléchie (C3) pour
un plat, cordons libres sur le contour (C8) pour un rond plein, un plat d'angle ou une section
libre — avec la jonction choisie (angle, pénétration partielle, pleine : § 14) et la méthode du
garde-corps. Les ancrages : deux rangées
de n chevilles à ±e_x/2, z = e_x/2 + h_p/2, Z = (M − N·h_p/2)/z (sous traction N_t :
l'enveloppe max(… ; M/e_x + N_t/2), les deux rangées tirent quand l'appui se décolle) ;
F_t = Z/n_t, n_t les chevilles de la rangée au droit du montant (|y| ≤ b/2), sinon les plus
proches de lui (une de chaque côté) ; à TROIS par rangée, celle du milieu et celles du bord se
partagent Z selon leurs raideurs (§ 13.3) ; sous N_t, plus le LEVIER F_Q de la platine arrachée ;
sous un moment, ce levier n'est pas compté mais jugé : « À vérifier — platine souple » quand il
mènerait les ancrages au-delà de leur résistance ; F_v = V/(2n), toutes comptent ; boulon (Tab. 3.4) ou cheville (N_Rd, V_Rd de
l'ETA, interaction (β)^1,5). La platine, son épaisseur comprise, EST vérifiée dans ses deux
sens, le plus grand taux gardé, avec son épaisseur requise face à t_p : DE FACE, une bande en
console du nu du montant à la rangée tendue (m, b_eff, σ_p ≤ σ_lim) ; SES AILES, de part et
d'autre du montant, quand l'ancrage tendu est plus loin du nu latéral que du nu de face
(m_y = e_y/2 − b/2 − 0,8·a·√2 > m) : chacune tordue par M/2 et fléchie par N_t/2,
σ_ailes = √((3·N_t·m_y)² + 3·M²)/(b_p·t_p²) ≤ σ_lim. Le modèle, ses limites et ce qu'il a
changé : § 13. La soudure et la
platine sont vérifiées pour CHAQUE montant (ou console) et sous chaque cas : le pire de chaque pièce
gouverne, et la note nomme son montant (« en pied du montant M2 »). Refus nommés : pince sous
1,2·d₀ (EN 1993-1-8 Tab. 3.3 : ancrages trop près du bord ou hors de la platine), trous qui
mordent le cordon, soudure sans cordon utile ; une pièce refusée rend le statut « refus ». **Soudé sur un
plat existant** : seule la soudure est vérifiée ; l'écran et la note disent que le plat et ses ancrages restent à
vérifier, avec les efforts qu'ils reçoivent (N, V, M : le plus grand de chacun, tous montants et tous cas).
**Scellé** : la fixation entière reste à justifier. Au mur, les mêmes mots nomment la console.

**Fixation latérale en nez de dalle (version 3).** La platine est verticale, en applique sur le
nez de dalle, descendue de d_h sous le dessus de dalle ; le montant est soudé LE LONG d'elle par
deux cordons longitudinaux de la hauteur b_p (cas C8 du module Soudures, torseur transporté au
centre des cordons). Le montant est une console de H + d_h ; au centre de la platine,
M = P·y_P + N_v·(t_p + h/2), y_P = H + d_h + b_p/2 : P ARRACHE la platine (N = −P), N_v = q_v·s_trib
la cisaille, dans l'axe du montant, à t_p + h/2 du nez de dalle (§ 13). Deux
rangées horizontales de n ancrages à ±e_x/2, la haute tendue : z = e_x, Z = M/z + P/2,
F_t = Z/2 (les deux colonnes voisines du montant ; à quatre par rangée, les deux autres ne
comptent qu'au cisaillement, § 13) plus le levier F_Q de la platine (§ 13.3), F_v = V/(2n) ; un montant d'angle ajoute la torsion M_z·r/Σr² à F_v
et P₂·(t_p + h/2)/(2·e_y) à F_t.
Platine en console du nu du montant à la colonne d'ancrages : m = e_y/2 − b/2 − 0,8·a·√2,
b_eff sur b_p (deux motifs, ceux des deux colonnes), M_p = 2·F_t·m sans le levier (= Z·m sans P₂), σ_p, t_req.
Refus explicites : chevilles par paires (une colonne de chaque côté du montant), colonnes qui
tombent dans le montant, rangées hors de la platine.

**Sans montant (version 3).** Les deux bouts ancrés dans un mur et UNE seule travée : il n'y a
pas de montant, la main courante est l'élément porteur et porte de mur à mur sur toute la
longueur (c'est le cas de la loggia et de la main courante d'escalier scellée aux deux bouts) ;
les barreaux ou lisses restent calculés ; la note nomme les réactions H (du q_h) et V (du q_v)
à justifier à chaque mur, il n'y a rien d'autre à fixer. La lisse basse, non calculée, porte alors elle aussi de
mur à mur : l'écran et la note le disent (§ 12). Avec des montants intermédiaires, la
portée de la main courante est l'entraxe (le mur compte pour un appui) : un garde-corps de 8 m
entre deux murs avec des montants tous les mètres se calcule sur 1 m ; sans montant, sur 8 m —
et un RHS 50x30x3 n'y tient pas (η = 244 % sur 3,60 m).

**Rampant (version 3).** La pente α du garde-corps d'escalier incline l'élévation (les montants
restent verticaux, les entraxes se mesurent suivant la main courante) et se lit dans les
hypothèses ; elle ne change pas les formules — q_h reste horizontale et perpendiculaire au
garde-corps, q_v verticale, les longueurs tributaires suivent la pente.

## 3 · Les deux méthodes et le switch

| | Vérification à l'ELS — défaut | Eurocode (ELU) |
|---|---|---|
| Charges | de service, sans coefficient | × γ_Q = 1,5 (flèche : service) |
| σ | M/W_el + N/A ≤ σ_adm = f_y/γ_adm, γ_adm = 1,5, f_y de la nuance et de l'épaisseur de chaque pièce (156,7 N/mm² pour le S235 jusqu'à 16 mm) | ≤ f_y/γ_M0 (élastique, W_el) |
| τ | V/A_v ≤ τ_adm = σ_adm/√3 (90,5 N/mm²) | ≤ f_y/(√3·γ_M0) |
| σ_eq | √(σ² + 3τ²) ≤ σ_adm | ≤ f_y/γ_M0 (EN 1993-1-1 §6.2.1(5)) |
| Flèche | ≤ H/100 (montants), L/100 (lisses, barreaux), e/100 (consoles) — ou mm | idem |
| Soudure | vérification à l'ELS, |f| ≤ k·a avec k = 100 kg/(mm·cm) | directionnelle EN 1993-1-8, γ_M2 = 1,25 |
| Boulons, chevilles | résistances de calcul / γ_F = 1,5 | résistances de calcul |

Les deux se nomment « Vérification à l'ELS » et « Eurocode (ELU) » partout — écran, note,
hypothèses — ; la note ne parle plus de « méthode du bureau » (version 3). **Les contraintes
admissibles sont DÉRIVÉES de la nuance** depuis la version 3.1 (règle du bureau, 05/11/2026) :
σ_adm = f_y/1,5, τ_adm = σ_adm/√3, et la contrainte équivalente σ_eq = √(σ² + 3τ²) a la limite
de σ — les anciennes constantes 160 et 90 N/mm² étaient fausses ; γ_adm est modifiable dans les
paramètres de la méthode. Dans la note, σ_adm et τ_adm sont écrites une fois dans les
hypothèses ; chaque bloc écrit σ, τ et son taux, σ_eq et son taux, et η = max(η_τ, η_eq, η_f)
(σ_eq ≥ σ avec la même limite : le taux de σ seule n'est plus imprimé).

Le cas par défaut (barreaudage, RHS 50x30x3, H = 1,10 m, 0,45 kN en tête du montant M2)
donne 78 % en ELS, gouverné par les barreaux Plat 30x8 au DÉVERSEMENT (cas 3, Q_r : σ = 99,0
N/mm² pour χ_LT·σ_adm = 0,811 × 156,7 ; 63 % sur σ_eq seule, avant l'audit du 28/11/2026) ; le
montant M2 est à 64 % (flèche 7,0 mm pour 11 admissibles, cas 1), la soudure à 59 %, les
chevilles à 55 %, la platine à 36 % (ses ailes ; 35 % avant le § 13). Le même garde-corps en fixation latérale (d_h = 50,
platine 150 × 150 × 10) : les barreaux 78 %, le montant 70 % (une console de 1150 mm), la
soudure 21 %, les chevilles 48 %, la platine 45 %.

## 4 · Les charges

| N° | Charge | Valeur par défaut | Origine |
|---|---|---|---|
| 1 | q_h — charge linéaire horizontale sur la main courante, à la hauteur H | 0,5 kN/m (catégorie A) | EN 1991-1-1 §6.4, Tab. 6.12 (NBN B 03-004 : q_k,h) |
| 2 | q_v — charge linéaire verticale sur la main courante | 0,5 kN/m | usage du bureau |
| 3 | Q_r — charge ponctuelle horizontale sur le remplissage | 0,5 kN | NBN B 03-004 : Q_k,h2 |
| 4 | q_r — pression horizontale répartie sur le remplissage | 0,5 kN/m² | usage du bureau |
| + | Q — charge ponctuelle horizontale en tête, sur la main courante | 0 : NON PRISE, et dite telle | NBN B 03-004 : Q_k,h1 — 1 kN, 0,5 kN en logement (catégorie A) |

**La charge ponctuelle en tête** (24/12/2026, second audit). D'après les extraits publics du CSTC (CSTC-Contact 2018/4),
la NBN B 03-004:2017 prend séparément une charge linéaire q_k,h, une charge ponctuelle en tête Q_k,h1, une charge
ponctuelle sur le remplissage Q_k,h2 et une charge verticale PONCTUELLE Q_k,v = 1 kN. Choix du bureau : le calcul par
défaut ne change pas, Q reste à 0. Mais il le DIT : l'état est « À vérifier » (jamais « Conforme » tout court), et l'écran
comme la note écrivent « charge ponctuelle en tête non prise : 1 kN (0,5 kN en logement), NBN B 03-004 ». À l'écran, un
bouton la pose en cas séparé, à la valeur de la catégorie. Une charge posée porte son nom dans les cas : « cas 1 · Q
seule », « cas 1 · q_h et Q » (« Ensemble ») ; la main courante en cas séparés, « cas 1 · q_h ou Q » (chaque effet est le
plus grand des deux).

Catégories du Tableau 6.12 (valeurs RECOMMANDÉES de l'EN : A, B, C1 0,5 ; C2–C4, D 1,0 ;
C5 3,0 ; E 2,0 kN/m, ou valeur libre) : l'annexe belge peut en fixer d'autres (point P-1 de
l'étude) ; la note imprime la valeur retenue et son origine. Depuis la version 3, la
catégorie « plateforme industrielle (machines) » propose 0,3 kN/m d'après l'EN ISO 14122-3,
marquée « à confirmer sur l'édition en vigueur » dans l'origine. En option : P directe par
montant (la main courante reçoit alors P/s).

## 5 · Les schémas

![schémas](images/garde_corps_schemas.png)

Six vues à l'échelle, en style dessin technique, les mêmes à l'écran et dans la note :
ÉLÉVATION (dalle hachurée, montants à leurs entraxes, main courante, lisse basse, barreaux
centrés par travée à leur entraxe — ou lisses, ou panneaux —, platines et chevilles, murs
d'extrémité, angles d'un L ou d'un U, q_h ⊙, q_v ↓, Q_r ⊙, ◉ le montant gouvernant et son
taux, chaîne des entraxes, L, H, h_bas, e_b, le repère A-A) ; COUPE A-A (le garde-corps vu de
bout dans une travée : dalle, platine et chevilles, montant vu de côté, main courante et lisse
basse coupées avec leur contour du catalogue hachuré, q_h, q_v, Q_r, H, h_bas, b_p, e_x) ; VUE
EN PLAN (droit / L / U, main courante en bande, montants orientés, charges perpendiculaires,
L₁ L₂ L₃, repère A-A) ; PLATINE EN PLAN (section du montant avec sa bande de cordon, trous des
chevilles et leurs axes, e_x, e_y, b_p, l_p, chaînes des bords) ; COUPE SUR LA FIXATION (montant
et platine coupés, la soudure choisie — un cordon d'angle à a·√2, ou la pénétration dans la paroi —, chevilles dans le béton ou boulons dans l'acier, bras m et
z, V N M du cas gouvernant) ; SECTION (contour, axes y et z, h × b ou Ø, t). Au mur : les mêmes
vues avec la console et la platine verticale.

Version 3 : en fixation LATÉRALE, l'élévation montre les platines sur le nez de dalle (de d_h à
d_h + b_p sous le dessus) avec leurs chevilles vues de face, et la coupe A-A la platine contre le
nez ; les deux vues de détail deviennent PLATINE LATÉRALE VUE DE FACE (platine, montant qui la
traverse, bande des deux cordons, trous à ±e_x/2 et ±e_y/2, z = e_x, m, P ⊙) et COUPE
HORIZONTALE SUR LA FIXATION (dalle à gauche, platine, chevilles horizontales, section du montant
h vers le vide, cordons coupés, P d'arrachement, V ⊗ s'il existe, M). SANS MONTANT : quatre
vues (élévation entre deux murs, coupe, plan, section de la main courante avec q_h). RAMPANT :
l'élévation est inclinée de la pente, les montants restent verticaux, la chaîne des entraxes
suit la main courante.

![schémas version 3 : latéral, latéral en L à boulons, sans montant, rampant](images/garde_corps_schemas_v3.png)

## 6 · L'écran

![écran PC](images/garde_corps_pc.png)

Version 3.2 : PLUS D'ONGLETS, tout est à portée de main sur une page. Barre d'outils du cas,
switch de méthode (« Vérification à l'ELS » par défaut) avec le popover **Paramètres** (nuance,
E, flèche admissible, γ_adm, k, γ_F — ou γ_Q, γ_M0, γ_M2, critère des cordons en Eurocode), puis
deux colonnes.

**À gauche, ce que le calcul produit.**

- L'**ÉLÉVATION**, toujours, légendée du type et de la phrase de géométrie ; sous elle, UN SEUL
  dessin de détail à la fois, choisi par le sélecteur **Coupe A-A · Plan · Platine · Fixation ·
  Section** (les vues qui n'ont plus d'objet disparaissent du sélecteur : ni platine ni fixation
  pour un montant scellé ou un garde-corps sans montant ; en latéral, « Platine latérale (vue de
  face) » et « Coupe horizontale sur la fixation »). La note imprime toutes les vues.
- La carte **RÉSULTAT** : statut, η, l'élément gouvernant avec son critère et son cas, la ligne
  de méthode ; puis **une ligne par élément** — son nom, ce qui le décrit (portée, entraxe,
  cordon, chevilles), son critère et son cas, sa barre η. Pour chaque élément DIMENSIONNÉ
  (montant, main courante avec son modèle « 2 appuis | continue », barreaux ou lisses
  intermédiaires, console), la ligne porte en dessous **sa section à choisir sur place** et le
  bouton **« ★ RHS 50x30x2.5 · 73 % »**, qui nomme le plus léger qui tient parmi les familles
  cochées (« ★ optimal retenu » quand c'est la section en place) et ouvre en popover le TABLEAU
  des profilés compatibles : familles (RHS par défaut pour le montant et la main courante, plats
  et ronds pour les barreaux), masse maxi, « seulement ceux qui tiennent », tubes formés à froid,
  la ligne « ★ Optimal pour … » avec le bouton « Prendre l'optimal », et le tableau (section,
  dimensions, kg/m, η σ_eq, η flèche, η, ◀ la retenue, ★ l'optimal) — un CLIC sur une ligne
  retient la section, le popover reste ouvert pour comparer. Soudure, ancrages et platine
  n'ont qu'une ligne : leurs réglages sont dans la carte Fixation. La masse indicative et le
  rappel du code couleur ferment la carte.
- Le **code couleur des taux**, partout le même : chaque taux est une pastille — ROUGE au-dessus
  de 100 %, VERT FONCÉ de 95 à 100 %, VERT PÂLE en dessous — et les barres η prennent la même
  teinte ; dans le tableau des profilés, les trois colonnes η σ_eq, η flèche et η sont des
  cellules colorées de même (un `Styler` pandas sur le `st.dataframe`). Le statut de la carte
  (« Conforme » pâle, « Conforme, attention » vert foncé, « Non conforme » rouge) suit les mêmes
  seuils, qui sont ceux du moteur.

**À droite, ce qu'on saisit, en trois cartes toujours visibles.**

- **DÉFINITION** — le TYPE en menu déroulant, la forme en plan, H, la pente du rampant, les
  tronçons (longueur, entraxe maxi, entraxes saisis), les extrémités (les deux bouts ancrés et
  une seule travée : « Sans montant », la carte le dit), le remplissage du type (e_b, h_bas et la
  lisse basse ; ou le nombre et l'entraxe des lisses ; ou h_bas du panneau) avec la portée des
  barreaux déduite.
- **CHARGES** — les quatre charges numérotées avec leur nom et leur origine, en quatre cellules
  ; la catégorie d'usage, q_h (verrouillé hors « valeur libre »), q_v, Q_r, q_r sur une ligne ;
  la case « cumuler q_h et q_v » ; le popover **Options** (P par montant saisie directement, Q
  sur la main courante) ; la phrase des charges retenues.
- **FIXATION** — QUATRE fixations en segments courts (platine sur la dalle, platine latérale en
  nez de dalle, soudé sur plat existant, scellé), la console au mur, la soudure (jonction, gorge
  ou pénétration, t_p, le popover **Dessins de la soudure**), la platine (b_p, l_p, e_x, par
  rangée, e_y ; en latéral : d_h, b_p hauteur, l_p largeur, e_x vertical, e_y horizontal, par
  paires), chevilles ou boulons, et le RÉSUMÉ chiffré sur une ligne (soudure, ancrages avec Z,
  F_t, F_v, interaction, arrachement P en latéral, platine avec σ_p et l'épaisseur requise face
  à t_p) ; sans montant, la carte dit qu'il n'y a rien à fixer.

**En bas, repliés** : les efforts et taux (éléments avec leur cas, montants ou consoles un à
un), les formules écrites comme à la main, l'identification de la note, la méthode et les
sources. Au téléphone les colonnes s'empilent : dessins, résultat, puis la saisie.

![PC, le tableau des profilés du montant dans son popover](images/garde_corps_pc_biblio.png)

Le code couleur sur un cas non conforme (catégorie C5, 3 kN/m) : les pastilles rouges du
montant, de la soudure, des ancrages et de la platine, les pâles de la main courante et des
barreaux, le η de la carte en grande pastille rouge :

![PC, non conforme : le code couleur](images/garde_corps_pc_nok.png)

![tablette](images/garde_corps_tablette_lisses.png) ![téléphone](images/garde_corps_telephone_murale.png)

La fixation latérale sur PC (carte Fixation : d_h, b_p, l_p, e_x, e_y ; la vue de face au
sélecteur ; l'arrachement P dans le résumé) et le garde-corps sans montant au téléphone (« Non
conforme » : un RHS 50x30x3 ne porte pas 3,60 m de mur à mur, η = 244 % en flèche) :

![PC, fixation latérale](images/garde_corps_pc_laterale.png) ![téléphone, sans montant](images/garde_corps_telephone_loggia.png)

## 7 · La note

![note p1](images/garde_corps_note_p1.png)

![note p1, fixation latérale](images/garde_corps_note_laterale_p1.png)

Version 3 (05/11/2026) : la note est composée pour être LUE — les symboles en vraie
typographie (`ndc_pdf/riche.py` : q_h, W_el,y, σ_adm, s_trib avec leurs indices, jusque dans
les hypothèses, les tableaux et la prose de méthode), les formules par groupe et peu de prose ;
le résultat de chaque formule vient À LA SUITE du calcul (« M₁ = P₁·H = 0,45 × 1100/10³ =
0,495 kN·m ») et seuls les taux η sont calés à droite de la colonne, en couleur.

Page 1 · CALCUL, les hypothèses d'abord : bandeau (statut, η, élément gouvernant, critère, cas
de charge, « Vérification à l'ELS (charges de service, contraintes admissibles) ») ; HYPOTHÈSES
en lignes « libellé · valeur » (garde-corps, hauteur — avec la descente d_h et la console de
H + d_h en latéral —, montants — « aucun : la main courante porte de mur à mur » sans
montant —, main courante, barreaux, lisse basse, acier, VÉRIFICATION et ses limites, fixation) ;
les QUATRE CHARGES, une à une — le symbole et la valeur sur la première ligne, le nom dessous,
l'origine en gris — et la règle des cas distincts ; les dessins (depuis le 23/12/2026, § 16 :
l'élévation sur toute la largeur de la colonne, la vue en plan dessous ou au bas d'une autre
colonne ; la coupe A-A est en page 2). Puis 1 · MONTANT, 2 · MAIN COURANTE, le RÉCAPITULATIF (barres de taux),
3 · BARREAUX, 4 · ANCRAGE, la CONCLUSION : chaque élément porte sa pastille η, son cas
gouvernant et les autres cas avec leur taux, une ligne de données (H, s_trib, L, appuis), puis
ses formules développées par GROUPE dans l'ordre de lecture — charges → sollicitations →
contraintes (chaque taux sous sa contrainte, avec la limite) → flèche → taux. L'ancrage enchaîne
soudure (résultante et critère du module Soudures), ancrages — efforts, ancrages — résistances
et taux (traction, cisaillement, interaction), platine en flexion (σ_p et σ_ailes, puis t_p face à
t_req) ; quand les ancrages et la platine ne gouvernent pas au même montant, chaque titre nomme le
sien. En latéral : « ANCRAGE — platine
latérale en nez de dalle », P (arrachement), z = e_x, Z = M/z + P/2, m = e_y/2 − b/2 − 0,8·a·√2.
Sans montant : « 1 · MAIN COURANTE » porteuse sur L de mur à mur, puis « ANCRAGE — main
courante ancrée dans les murs » avec H et V de chaque mur.
Page 2 · DÉTAILS ET MÉTHODE : la coupe A-A, la platine en plan et la coupe sur la fixation (ou
vue de face et coupe horizontale), les montants un à un avec leur cas, la section et la bibliothèque, la soudure
(vue et formules par groupe ; les deux cordons C8 par leurs formules), la méthode choisie —
avec la section « Ancrage latéral » quand la fixation l'est —, les références, le cartouche avec
l'échelle de l'élévation.

![note p2](images/garde_corps_note_p2.png)

## 8 · Les preuves

- `tests/test_garde_corps_charges.py` (second audit du 23/12/2026, § 12) : une section par constat corrigé, le recalcul à la
  main en tête, l'état du constat, ses bornes, puis la relation générale sur des états tirés ;
- `tests/test_audit_garde_corps.py` (59, audit du 28/11/2026) : une section par constat corrigé, l'ancien et le nouveau
  résultat dans l'intitulé de chaque contrôle, sur un cas chiffré ; chaque contrôle rougit quand on retire sa correction
  (essai fait sur une copie des fichiers) ;
- `tests/test_garde_corps_ancrages.py` (second audit du 23/12/2026, § 13) : la platine et ses ancrages, le recalcul à la
  main de chaque constat, puis les relations balayées (écarter les ancrages, en ajouter, épaissir la platine) ;
- `tests/test_garde_corps_soudure.py` (relecture du 24/12/2026, § 14) : la soudure du montant telle que l'écran, la note et les
  dessins la montrent — refus nommé, un seul mot, le plus léger qui tient, les étiquettes ;
- `tests/test_garde_corps_moteur.py` (110) : types, charges nommées et cas, géométrie (entraxes
  saisis, angles, mur, sans montant, pente), mécanique (console, poutre sur deux appuis et
  continue, limites), bibliothèque, vérification complète sous chaque cas, fixation sur la dalle
  et latérale (couple z = e_x, arrachement, torsion d'un angle, refus par paires, H + d_h), la
  catégorie industrielle, candidats par rôle, JSON version 3, les limites dérivées de la nuance et
  σ_eq, les lisses intermédiaires sur l'axe faible, les efforts d'ancrage nommés ;
- `tests/test_garde_corps_formules.py` (62) : plus de 300 substitutions ré-évaluées sur seize
  cas (dont latéral, latéral en L à boulons, sans montant), les blocs nomment leur cas
  gouvernant et les autres, les groupes dans l'ordre de lecture, chaque taux reprend le nombre
  imprimé, chaque morceau se compose, chaque bloc écrit V, τ, σ_eq et sa flèche (console et barreaux
  compris), le montant d'angle nomme V₁, V₂ et la direction de τ ;
- `tests/test_garde_corps_schemas.py` (75) : les six vues et leur contenu à l'échelle, la vue
  de face et la coupe horizontale de la platine latérale (trous, bandes, z, m, P, V seulement
  s'il existe), les quatre vues sans montant, l'élévation inclinée du rampant, le peintre, la
  pureté ;
- `tests/test_garde_corps_ecran.py` (66) : navigation, écran (deux dessins, le sélecteur de
  vue et ce qu'il montre, une ligne par élément avec son sélecteur de section et son bouton
  « ★ » nommant l'optimal, le code couleur des taux — pastilles par niveau, grande pastille
  rouge à 127 %, « Conforme, attention » vert foncé entre 95 et 100 %, cellules colorées du
  tableau lues dans le Styler —, aucun onglet : trois cartes et quatre volets repliés,
  paramètres et options en popover), le menu des types, source unique, switch (« Vérification à l'ELS »),
  tableaux cliquables dans leur popover (colonnes, familles par défaut, réglages par élément,
  section retenue ◀, « optimal retenu », génération de la clé après un changement), la fixation
  latérale (champs, vues au sélecteur, méthode « Ancrage latéral »), le montant scellé et le
  sans montant qui retirent des vues au sélecteur, la pente, la catégorie industrielle, cas
  multiples, note, étanchéité ;
- la grille de 240 états (5 types × 3 formes × cumul × 4 fixations × 2 méthodes) : `tests/test_garde_corps_note.py` en rend
  assez pour que chaque triplet de choix s'y rencontre, depuis la note A3 (§ 18) ; sa suite et sa référence figées sont
  parties avec la note A4 ;
- `tests/test_garde_corps_note.py` (71) : deux pages sans débordement sur douze cas, les
  hypothèses d'abord (« Vérification » et non « Méthode »), les symboles composés (aucun
  « q_h » brut hors les cotes des dessins), le calcul 1 à 4 dans l'ordre de lecture avec le
  résultat à la suite et les η seuls à droite (mesuré sur les mots du PDF), les dessins peints,
  la page 2 et ses sections de méthode, les variantes — latérale, sans montant (titre « de mur
  à mur », réactions des murs), rampant industriel ; les conclusions construites sur les éléments
  réellement vérifiés, les limites 156,7 / 90,5 (S235, pièces de 16 mm au plus ; « valeur la plus faible » quand
  les pièces n'ont pas toutes la même f_y), les références en section, le tableau de l'ANB de la nuance ;
- `tools/captures_garde_corps.js` : neuf états × quatre largeurs (défaut, lisses, murale,
  biblio, nok, latérale, loggia, rampant, plan), mesures de ce que l'œil voit — exactement deux
  dessins visibles, le sélecteur de vue et ses options, aucun onglet, une ligne et un bouton
  « ★ » par élément dimensionné SANS CHEVAUCHEMENT (chaque élément de la carte finit avant que
  le suivant commence : le défaut trouvé le 06/11/2026, un conteneur sans espacement et la marge
  négative des blocs markdown de Streamlit, se mesure ainsi), dont le CLIC sur une ligne de
  tableau dans son popover, dans un vrai navigateur (le sélecteur affiche la section cliquée).

## 9 · Couverture : ce que l'outil calcule, ce qu'il ne calcule pas

**Calculé** : tout garde-corps droit, en L ou en U, à entraxes libres, horizontal ou RAMPANT,
des cinq types, sur montants verticaux (tubes, plats, ronds, sections libres) encastrés sur
platine SUR LA DALLE (soudée, boulonnée par chevilles ou boulons, ou scellée sans
vérification), sur platine LATÉRALE en nez de dalle, ou sur un plat existant (la soudure seule) ; SANS MONTANT
entre deux murs (la main courante porte) ; la main courante murale sur consoles ; main courante
sur deux appuis ou continue, barreaux (portée déduite), lisses intermédiaires ; les quatre
charges en cas distincts ou q_h + q_v cumulées, pour les catégories d'usage de l'EN 1991-1-1
et les plateformes industrielles. C'est l'essentiel des garde-corps qu'un bureau rencontre :
balcons, terrasses, loggias, escaliers, mezzanines, plateformes d'accès ; le reste (ci-dessous)
se traite avec un autre module ou n'a pas vocation à l'être ici.

**Non calculé** : béton sous la platine et modes de ruine du béton d'ancrage (module Pied de
poteau ; les chevilles sont prises à leur N_Rd, V_Rd de l'ETA), scellement, plat existant sous une soudure et ses
ancrages, lisse basse, panneaux (verre, tôle : résistance par le fournisseur, l'ossature est calculée), CÂBLES tendus (leur
tension tire sur les montants d'extrémité, sur leur axe faible : un calcul à part), chocs et fatigue,
flambement et déversement du montant (un montant plat n'est pas vérifié au déversement : sa tête
est tenue par la main courante — choix au §10), exigences géométriques de la NBN B 03-004
(hauteur minimale, ouvertures) et vent sur un remplissage plein (EN 1991-1-4), aluminium et inoxydable, garde-corps de véhicules (EN 1991-1-1
annexe B), montants inclinés ou fixés sous la dalle (en applique sous le plancher), garde-corps
autoportants (lest), fixation sur maçonnerie (prendre la cheville adaptée et ses valeurs).

## 10 · Audit du 28/11/2026

Un audit indépendant, revu par un vérificateur adverse (et les constats graves par un second), a relevé quarante
constats sur le module (trente-trois à corriger, six choix de modèle, un incertain). Trente-trois sont corrigés ci-dessous, chacun mesuré sur un cas chiffré et tenu par un contrôle
de `tests/test_audit_garde_corps.py` (l'ancien et le nouveau résultat sont dans l'intitulé ; chaque contrôle rougit quand
on retire sa correction — essai fait sur une copie des fichiers). Les défauts non conservatifs d'abord.

### 10.1 · Ce qui a changé

| Constat | Ce qui change | Avant → après (cas chiffré) |
|---|---|---|
| GC-01 (critique) | la soudure et la platine de CHAQUE montant (ou console) sont vérifiées, le pire de chaque pièce gouverne et la note nomme son montant ; avant, seul le montant au taux de SECTION le plus haut — l'angle d'un L ou d'un U, qui porte le moment le plus faible — l'était | L 3000/1000 + 3000/1000, catégorie D, RHS 60x40x4, b_p 200, e_x 120 : ancrages 72,0 % (angle M4) → 103,3 % (M2, F_t = 6,11 kN), platine 56,2 → 79,5 %, « ok » → « nok » ; la même L en latéral (catégorie A) : 26,6 → 53,1 % |
| GC-02, GC-E04 (critique) | la charge ponctuelle Q de la main courante descend par ses appuis : au droit d'un montant (ou d'une console, ou contre un mur) elle lui arrive entière, en « somme » avec q_h ou en cas à part (« max ») ; les réactions des murs sont nommées par le moteur et lues par la note | défaut + Q = 1 kN : montant 63,7 → 205,3 % (P₁ = 450 → 1450 N), soudure 59,4 → 191,5 %, ancrages 55,0 → 236,9 % ; en « max » 141,6 % ; murale : R_h de la console 450 → 1450 N ; sans montant 3,60 m : H d'un mur 0,90 → 1,90 kN |
| GC-E01 (critique) | une soudure refusée par le module Soudures (aucun cordon utile) rend le statut « refus », le motif en tête ; avant elle disparaissait | gorge a = 2,5 mm : « Conforme » 63,7 %, « ancrage vérifiés » → « Calcul impossible — Refus : soudure — aucun cordon utile » |
| GC-E05 | une platine refusée (rangées dans le montant, colonnes impaires…) rend le statut « refus » | e_x = 40 mm : « Conforme » → « refus » ; la conclusion ne dit « ancrage vérifiés » que si toutes ses pièces le sont |
| GC-03, GC-E02 | platine tirée : l'enveloppe Z = max((M + N_t·h_p/2)/z ; M/e_x + N_t/2) annoncée (étude §2.4, méthode, note) est calculée | murale C5, cas 1 : Z = 900 → 1350 N, F_t = 450 → 675 N ; cumul : 1500 → 1800 N ; la ligne Z de la note se ré-évalue |
| GC-04, GC-E12 | un plat qui porte P₂ (montant d'angle, console d'angle) est soudé par les cordons de son contour (C8), qui portent M₂ ; le C3 reste pour un plat sans P₂ et en pleine pénétration | L 3000 + 3000, Plat 80x20 soudé : 32,85 → 76,65 % ; Plat 60x12, P₂ = 0,2 kN : 52,6 → 130,4 % |
| GC-05 | la pression q_r (cas 4) arrive aux montants (réactions du remplissage à leur hauteur : M = Σ R·y, f = Σ R·y²·(3H − y)/(6EI)), à leur fixation et à la main courante (q₄ = q_r·L_b/2) | q_r = 1,5 kN/m² : montant sans cas 4 (63,7 %) → cas 4 à 91,9 % (M = 0,770 kN·m), soudure 59,4 → 92,4 %, ancrages 55,0 → 85,5 % ; à q_r = 0,5 (défaut) le cas 4 ne gouverne pas |
| GC-06 | main courante continue : un montant (ou une console) intérieur reçoit la réaction de la poutre continue (trois moments), quand elle dépasse sa longueur tributaire | défaut en continue (4 × 900) : M2 P₁ = 450 → 514,3 N (1,143·q·L), η 63,7 → 72,8 % ; murale : R_v de C2 450 → 514,3 N |
| GC-13 | un barreau plat posé de champ est vérifié au DÉVERSEMENT (EN 1993-1-1 §6.3.2.2, courbe d) : η_LT = σ/(χ_LT·σ_adm) ; la note l'écrit (M_cr, λ_LT, η_LT) | Plat 30x6, L = 950, Q_r = 0,5 kN : 84,2 → 118,6 % (λ_LT = 0,600, χ_LT = 0,710) ; le Plat 30x8 du défaut : 63,2 → 77,9 %, il gouverne le cas par défaut (64 → 78 %) ; le plus léger barreau qui tient : Plat 30x6 → Plat 30x8 |
| GC-E08 | en cumul, la fixation garde aussi q_h seule (q_v, favorable aux ancrages, se retire) | cumul, q_v = 2 kN/m : ancrages 50,0 → 55,0 %, platine 31,4 → 34,5 % |
| GC-07, GC-E10 | main courante continue tronçon par tronçon (la portée et le nombre de travées d'un même tronçon) ; des travées inégales sont prises sur deux appuis, avec un message | entraxes [1200, 600] : f_h = 0,450 → 1,082 mm (≥ 0,603 exact) ; U [3 × 900, 2 × 1000, 3 × 900] : M_h = 50 000 → 62 500 N·mm |
| GC-09, GC-E18 | refus nommés : pince sous 1,2·d₀ (EN 1993-1-8 Tab. 3.3 : ancrages au ras du bord ou hors de la platine), trous qui mordent le cordon du montant, sur les deux platines | b_p 150, e_x 200 : « ok » 71 % → refus ; l_p 110, e_y 100 : refus ; e_x = 52 : platine « 0 % » sans message → refus |
| GC-E06 | une main courante murale ancrée aux deux bouts, une seule travée, se calcule de mur à mur | `ValueError: max() iterable argument is empty` → calcul, deux réactions, écran et note |
| GC-10 | l'en-tête du bloc ANCRAGE de la note : une ligne par pièce (soudure, platine) avec SON cas et SES efforts quand ils diffèrent | murale C5 : « Gouverne : cas 1 … V = 0,45 kN » (efforts du cas 2) → « Soudure — gouverne : cas 2 … » et « Platine — gouverne : cas 1 … N = 2,70 kN (traction) » |
| GC-11 | une travée saisie de moins de 100 mm est refusée (la virgule sépare les entraxes) | « 1200,5 900 » : [1200, 5, 900] → refusé, l'état intact |
| GC-12 | murale + « Latérale » : la console est vérifiée sur sa platine boulonnée | rien de vérifié → soudure 13,8 %, ancrages 11,25 %, platine 7,1 % |
| GC-15 | des lisses intermédiaires qui descendent sous la platine sont refusées | 5 lisses à 330 mm sous H = 1100 : « ok » → refus (H − n·e_l = −550 mm) |
| GC-E07, GC-E13, GC-E14 | une saisie hors domaine (t_p, γ, E, k ≤ 0 ; d_h, h_bas < 0 ; h_bas ≥ H ; x ≤ 1 ; e_b, e_l, e, s, e_y ≤ 0 ; n hors bornes) est refusée par son nom, à la saisie et au calcul d'un fichier (une seule table, `etat.controle_saisie`) ; t_p se lit d'une seule façon | plantages bruts (« could not convert '—' », « ZeroDivisionError », « math domain error ») → refus nommés ; d_h = −100 : montant 69,7 → 53,0 % (plus favorable) → refus ; flèche en mm à 0 : 100 mm admis → refus |
| GC-E11 | le site propose « Main courante : 2 appuis / Continue » et, avec Q > 0, « Q et q_h : Ensemble / Séparées » ; la ligne dit « continue » | aucun champ → les deux champs de l'écran Streamlit |
| GC-E15 | la flèche : « L/x » ou « x mm » partout (une fonction) ; à la bascule, la flèche admise du montant ne change pas | « flèche L/20 » pour 20 mm → « flèche 20 mm » ; passer en mm : 100 mm admis → 11 mm (H/100) |
| GC-E16 | h_bas se lit d'une seule façon (0 compris) : calcul, note, dessins | H = 1300, h_bas = 0 : « h_bas = 100 mm » imprimé → 0 |
| GC-E17 | le résumé d'une note dont un garde-corps est refusé dit « Calcul impossible » | « Conforme » → « Calcul impossible » |
| GC-E19, GC-E20, GC-16, GC-E21 | textes : nombres à la française et symboles composés à l'écran ; l'aide de H selon la fixation ; le résumé en mode P ; sans remplissage, ni Q_r ni q_r (deux cas de charge) ; un refus n'est dit qu'une fois, sans masse, et la note garde le remplissage du type | « 1.20 m » → « 1,20 m » ; « Q_r » brut → composé ; « au-dessus de la platine » → « au-dessus du dessus de la dalle » en latéral ; « quatre cas de charge » → « deux » en murale |

Ce que ces corrections ont fait suivre : la photo `tests/reference_refonte/garde_corps.json` et la référence de la grille
des notes `tests/ref_note_garde_corps_grille.json` sont regelées avec leur raison écrite (clé « regels » ; la grille par
`--regeler`, qui refait la partition « tenait / débordait » par l'ancienne conduite et garde les écarts nommés) ; les
suites existantes qui décrivaient l'ancien calcul suivent (un commentaire « le harnais suit » à chaque attente changée) ;
le harnais du navigateur (`site/web/verifier_site.js`, section « garde ») attend 78 % au défaut et 98 % à H = 1 300 mm.
Des notes qui tenaient en deux pages en prennent trois (page de SUITE) quand le bloc ancrage s'allonge (une ligne par
pièce, la soudure d'un plat d'angle) ou que le déversement des barreaux ajoute ses trois lignes : 147 états de la grille
tiennent en deux pages (154 avant), 8 prennent une page de suite, 1 en sort. La note du cas par défaut tient en deux pages
à l'ELS ; en Eurocode, son bloc ancrage passe en page de suite (16 pt de trop, les trois lignes du déversement).
Le déversement se calcule par deux modules purs (`acier.barre.mcr` pour M_cr, `acier.flambement.normes.phi_chi` pour Φ et
χ) : `membres` ne charge pas numpy — la note du bois l'importe pour les seuils du code couleur, et `tests/test_note_bois.py`
l'exige (un premier essai par `acier.barre.ec3_deversement`, qui charge numpy, l'avait fait rougir ; un contrôle de l'audit
le garde).

**Audit du 23/12/2026 (BETO-06, corrigé le 24/12/2026)** : un nombre entier — ancrages par rangée, lisses, tronçons de
cordon (`etat.ENTIERS_BORNES`) — refuse une décimale en se nommant, à la saisie comme au calcul d'un fichier (« Refus : le
nombre d'ancrages par rangée n = 2,4 — un nombre entier est attendu ») ; elle était arrondie sans un mot (2,4 → 2, 1,6 →
2). Aucun calcul ne change. Contrôle : `tests/test_audit2_poutre.py`.

### 10.2 · Audit du 28/11/2026 — choix à trancher par le bureau

Ces points ne sont PAS codés (choix de modèle, paramètre national ou méthode du bureau) ; chacun a son effet mesuré et
la décision à prendre.

1. **P-5 — le moment résultant aux chevilles d'un montant d'angle (GC-08, GC-E03).** Le moteur applique √(M₁² + M₂²)
   dans le sens de b_p (z = e_x/2 + h/2, n chevilles). L, mode P 0,5 kN, RHS 50x30x3, 2 × 2 chevilles à ±50 : F_t =
   5,19 kN (86 %) ; superposition M₁/(2·z₁) + M₂/(2·z₂), z₂ = e_y/2 + b/2 : 7,90 kN (132 %) ; platine rigide pivotant
   sur la diagonale : 6,75 kN (113 %) ; CHS 48,3 : +38 à +41 %. En mode q, depuis GC-01, ce sont les montants courants
   qui gouvernent (L par défaut : 55 %, l'angle par superposition ≈ 56 %). L'affirmation « côté sûr pour un tube rond »
   de P-5 était fausse : elle est corrigée dans l'étude. *Décision* : garder la résultante, ou adopter la superposition
   (ou la répartition de la platine rigide), et le dire dans la note.
2. **Q_r (cas 3) sur les montants (GC-E09).** La pression q_r (cas 4) est codée (GC-05) ; Q_r ne charge que le
   remplissage. Posée en haut des barreaux au droit d'un montant (y = 1 075 mm), Q_r = 0,5 kN donne au montant par
   défaut une flèche de 7,52 mm, 68,4 % contre 63,7 % : il gouvernerait le montant. *Décision* (NBN B 03-004, Q_k,h2 :
   vérification locale du remplissage ou de toute l'ossature ?) : ajouter le cas 3 aux montants et à la fixation, ou
   l'écrire comme contrôle local.
3. **b_eff de la platine (GC-14).** 4m + 1,25e prend la pince LATÉRALE ; le Tab. 6.6 de l'EN 1993-1-8 prend celle du
   sens de m. L'exemple de l'audit (b_p 120, e_x 100, l_p 200 : b_eff 200 contre 188,8, 6 %) est désormais refusé par
   la pince (GC-09 : e₁ = 10 < 16,8 mm) ; à pinces admises (b_p 140), les deux lectures donnent 200 mm. Le modèle
   élastique en console reste bien plus sévère que le tronçon en T. *Décision* : écrire la simplification, ou adopter
   les motifs du Tab. 6.6.
4. **Platine latérale, une bande pour toute la rangée (GC-E22).** Les chevilles vont par paires, une colonne de chaque
   côté du montant ; le moteur met les tendues dans UNE bande : σ_p = 69,9 N/mm² (44,6 %) au latéral par défaut,
   35,0 (22,3 %) côté par côté. Du côté sûr À DEUX PAR RANGÉE seulement (mesuré le 23/12/2026 : le pic de la plaque vaut
   0,49 à 0,78 fois ce taux ; divisé par deux, il ne le couvrirait plus, 0,98 à 1,57 fois) ; à quatre, ce paragraphe disait
   « sûr » à tort : les colonnes éloignées étaient comptées au bras de la plus proche (corrigé, § 13). *Décision* (P-10),
   toujours à prendre pour deux par rangée.
5. **Couverture : géométrie et vent (GC-E24).** H = 500 mm sort « Conforme » (27 %) sans un mot ; l'ouverture entre
   barreaux n'est pas comparée à un maximum ; le vent sur un panneau plein n'est pas compté. C'est désormais écrit au §9
   (« Non calculé ») et dans la page Méthode. *Décision* : ajouter des avertissements (H < 1 000 mm, ouverture
   > 110 mm, valeurs à confirmer sur la NBN B 03-004) et le vent d'un remplissage plein.

Et les hypothèses que les corrections ont dû prendre, du côté sûr, à confirmer :

6. **Déversement des barreaux (GC-13)** : fourches aux deux bouts, charge au centre de cisaillement, C₁ = 1,35 (Q_r à
   mi-portée) ou 1,13 (q_r), W_el, courbe d ; à l'ELS, χ_LT·σ_adm (l'équivalent de l'ELU γ_Q = 1,5, γ_M1 = 1). Plat 30x8
   du défaut : fourches 77,9 % ; bouts tenus latéralement par leurs soudures (k_z = 0,5) 69,6 % ; charge sur la face
   comprimée (z_g = h/2, C₂ = 0,59) 78,3 %. Un montant PLAT (console) n'est pas vérifié au déversement : sa tête est tenue
   par la main courante. *Décision* : la tenue des bouts, et le déversement d'un montant plat.
7. **Q au droit d'un appui (GC-02)** : Q y arrive entière (côté sûr) ; en mode P, P + Q ; à un angle, la direction la
   pire. *Décision* : Q à mi-portée (la moitié à chaque appui) si le bureau le préfère.
8. **Le chemin de q_r (GC-05)** : barreaux et panneau, la moitié à la main courante, la moitié à la lisse basse (un
   panneau tenu par ses montants chargerait moins la main courante) ; lisses, chacune sa bande. *Décision* : le maintien
   du panneau.
9. **Continue sur appuis rigides (GC-06)** — RÉGLÉ le 24/12/2026 (second audit). Les coefficients et les réactions sont ceux
   d'appuis rigides ; un montant est un appui souple (k = 3EI/H³). L'option reste permise sur des montants, parce que la
   répartition des appuis rigides est en ÉQUILIBRE avec chaque disposition de la charge (théorème statique). Vérifié sur 3,1
   millions d'états acceptés par le module (toutes les sections du catalogue en main courante, le montant accepté le plus
   souple ; q_h de 0,3 à 5 kN/m, L de 0,40 à 3,00 m, H de 0,90 à 1,30 m, 2 à 8 travées, S235 et S355), par le calcul élastique
   sur appuis souples, la charge sur les travées les plus défavorables :
   - *contraintes* : la contrainte élastique vraie reste sous σ_adm partout, sauf dans 26 états, tous des ronds pleins Ø12 à Ø20
     sur 0,40 m (113 % au plus, soit 0,75·f_y en service : section de classe 1, l'équilibre suffit) — tous les tubes et tous les
     plats sont donc couverts, quelle que soit leur classe ;
   - *réaction du montant* : la vraie reste sous celle du module pour un montant INTÉRIEUR (0,996 fois au plus) ; aux bouts, elle va
     jusqu'à deux fois la demi-travée, sans effet : la même section y reste moins chargée qu'à l'intérieur ;
   - *flèche* : l'équilibre n'y dit rien. Avec le k_f d'appuis rigides, 3 309 états acceptés dépassaient leur limite (117 % au
     plus : Plat 70x6, 2 travées de 0,40 m). Sur des montants, la flèche se prend donc comme sur deux appuis (5/384) : plus
     aucun état accepté ne dépasse sa limite (88 % au plus).
   Réserver l'option à la murale aurait rendu aux montants d'une main courante continue la demi-somme des entraxes, moins que
   leur vraie réaction (1,03 à 1,14·q·L) : la faute de GC-06. Au défaut (4 × 900 mm), la main courante porte en réalité 74 400
   N·mm (0,184·q·L²) quand le module en écrit 48 800 : 12 % de sa résistance au lieu de 8 %.
10. **Travées inégales en continue (GC-07)** : la MAIN COURANTE est prise sur deux appuis (q·L²/8, du côté sûr) plutôt que résolue par
    les trois moments. Ses montants et ses consoles reçoivent la réaction de la poutre continue (24/12/2026, § 12.1 : ils gardaient la
    demi-somme des entraxes, 1,17 à 1,33 fois trop peu). *Décision* : la résolution exacte de la main courante, si l'option sert.
11. **Pince des chevilles (GC-09)** : 1,2·d₀ pour la platine d'acier, d₀ tiré du nom de la cheville (§ 13 ; d₀ = 14 mm
    quel que soit le nom, que ce point disait « du côté sûr », ne l'était plus dès M16) ; la distance au bord du BÉTON
    (c_min de l'ETA) n'est pas contrôlée. *Décision* : un champ c_min.
12. **Flèche à la bascule L/x ↔ mm (GC-E15)** : la valeur est convertie pour garder la flèche admise du montant, à la longueur
    que le moteur emploie pour sa limite (24/12/2026, § 11 point 1). En mm, la même valeur vaut pour toutes les pièces : sur
    des montants, la main courante et les barreaux, plus courts, y gagnent (9 → 11 mm) — l'aide du champ le dit. Sans montant,
    la conversion garde la plus stricte des limites : au mur, L/100 devient 1 mm (la console), trop peu pour la main courante
    (18 → 61 % au défaut) — une ligne le dit sous le champ, et le retour à « longueur / x » rend L/100.
13. **Lisses qui descendent sous la platine (GC-15)** : refus (et non avertissement).

À confirmer (incertain) : **GC-E23** — le temps de la note de dix garde-corps (≈ 7 à 10 s en CPython) et du premier
optimal (≈ 1 s, catalogue à froid) : à mesurer dans le navigateur avant de conclure.
Écartés : aucun.

## 11 · Lot DH, étape 4 — les écritures du garde-corps (décision du bureau du 19/12/2026)

Ce que la note et l'écran ÉCRIVENT ; aucun calcul ne change, sauf la flèche admise à la bascule de mode (non conservatif,
ci-dessous).

1. **La flèche admise à la bascule « L/x » → « mm » (non conservatif).** La valeur dérivée H/x s'arrondit VERS LE BAS au
   dixième de mm (H = 1 100, x = 300 : 3,6 mm, et non 3,7 — 3,67 arrondi au plus proche donnait une flèche admise PLUS
   GRANDE que H/x) ; dans l'autre sens, x s'arrondit vers le haut (``api_web/garde_corps.fleche_derivee`` ;
   tests/test_audit_garde_corps.py : 60 couples (H, valeur), dans les deux sens, jamais au-dessus). Depuis le 24/12/2026, la
   longueur est celle du MOTEUR, lue dans son résultat même quand il refuse le calcul (``longueur_fleche``), et non H partout :
   le montant (H + d_h en latéral) ; sans montant, où la valeur vaut pour deux pièces principales — la main courante, et la console
   (e) au mur ou les barreaux de mur à mur —, la plus courte vers « mm », la plus longue vers « longueur / x » (sous 1 mm,
   l'arrondi se fait au centième). L'aller-retour rend la valeur quittée (``methode.fleche_quittee``) tant que la valeur convertie
   n'est pas retouchée et que les longueurs n'ont pas changé : L/100, 1 mm, L/100 ; 300, 3,6 mm, 300.
2. **Une saisie se relit telle que saisie** (K4.4/K5.3b, D1–D4 a) : « 10,5 », « 30,5° », « 110,125 », « 4,125 » partout —
   écran, dessins, note ; une LIMITE saisie dans une ligne de vérification (N_Rd, V_Rd en Eurocode, f_adm en mm) aussi ;
   les milliers à l'espace fine partout — les formules aussi depuis l'étape 5 (« 1 100/100 »). Les efforts
   CALCULÉS par l'écrivain de la vue des soudures (``acier/soudures/affichage.effort``, reliquat 30) : « V = 0,675 kN »
   partout sur la page. Les longueurs en m tirées d'une saisie en mm par la règle des mètres (reliquat 18) :
   « 3,62 m en 4 travées de 0,905 m ».
3. **Les désignations s'écrivent à la française** (K4.7) : « RHS 50×30×3 », « CHS 48,3×3,2 » (``designation.ecrite``) ;
   les clés restent brutes (l'état, la valeur des menus et des lignes du sélecteur).
4. **La limite de flèche nomme SA longueur** (K6.2, Q4 a, D8, D8b, D8c) : « f_adm = H/x » pour un montant (une console de
   hauteur H), « e/x » pour une console au mur, « L/x » pour la main courante, les lisses et les barreaux. La lettre de
   la console est **e** : la note au mur nomme déjà ainsi sa longueur (« consoles à e = 100 mm du mur », « M = R_v·e »,
   « Console C2 · Plat 50×10 · e = 100 mm ») et, dans une note ou un écran où la console paraît, « e » ne nomme rien
   d'autre. Une autre lettre dans la seule ligne « f_adm » aurait contredit ce nom. RESTE à trancher : les libellés des
   barreaux et des lisses intermédiaires écrivent encore leur entraxe « e = 110 mm » (« e_b », « e_l » dans les
   hypothèses et les dessins) — jamais dans un document avec des consoles, mais l'aide du champ de la flèche, commune à
   tous les types, dit « e/100 pour une console au mur » ; proposé : écrire ces entraxes e_b et e_l à la source (les
   conclusions des notes à barreaux et à lisses changent : un écart nommé de la grille).
   Les textes globaux : « flèche ≤ H/100 (montants), L/100 (lisses, barreaux) — ou une valeur en mm », avec la valeur
   SAISIE (la page de méthode écrivait le défaut). L'écran et la note écrivent par ``api_web/fleche.limite`` (la lettre,
   x tel que saisi : ajout additif). La limite calculée ne change pas.
5. **Aucun repère interne** (K2.6, D9 a) : « (à vérifier par ailleurs : pied de poteau) », « cas C6 (tube), C3 (plat) ou C8
   (section libre ou plat d'angle) », « Soudure — C6, … » ; un libellé en capitales garde ses lettres grecques (θ).
6. **Les textes des dessins sur une place libre** (K1.5, D6 a) : les noms des montants posés CONTRE leur montant par la
   règle commune (``rdm/placement.py``) — ceux du 2e tronçon étaient posés hors de la vue ; « y » et « t » de la section
   aussi. La note n'imprimant aucun texte sous 3 pt, elle redessine la vue en plan et la section à la taille IMPRIMÉE de
   leurs textes (``note._imprimee``) ; peinte petite, la vue en plan range son titre et son bloc de charges à gauche.
7. **Le champ « Entraxes imposés »** (D11) s'écrit « 1200,5 ; 900 » et se lit dans les deux écritures ; seule l'écriture
   ambiguë (sans « ; », une virgule suivie de trois chiffres : « 1200,900 ») est refusée, avec la règle.
8. **La note** : le bandeau « — gouverne » court (reliquat 23, D13 a), la case « ÉCHELLE » (reliquat 22, D12 a), plus
   aucune découpe (reliquat 42, D14 : le critère et les montants entiers — une assertion aurait fait échouer la note d'une
   soudure à pleine pénétration et d'un garde-corps de plus de 16 montants).
9. **Les contrôles** : la grille de la note (``tests/test_note_garde_corps_grille.py``) regelée UNE fois le 22/12/2026,
   147 états tiennent en deux pages (145 avant : le bandeau court ramène deux notes « murale · droite · cumul · … ·
   eurocode »), 93 ont leur page de suite ; son espion reconnaît un dessin à ce qu'il MONTRE (sa description et ses
   mots), la note redessinant la vue en plan et la section pour leur zone. La garde de la notation des flèches
   (``tests/test_notation_fleche.py``) lit la lettre de chaque limite nommée — « H/100 (montants) », « e/100 (consoles) »,
   « L/100 (lisses, barreaux) » — au défaut et au mur. La garde des grilles dit, dans ses JUSTIFIES, le choix de la
   taille imprimée des textes d'une vue (``note._imprimee`` : un dessin, aucun effort publié). Les écritures avant →
   après : ``tests/test_garde_corps_ecritures.py`` ; les noms posés dans la vue et les textes qui ne se touchent pas :
   ``tests/test_garde_corps_schemas.py`` § 9 bis.
10. **La console d'un montant en fixation latérale s'écrit par SES lettres** (Traitement du 22/12/2026, constat de
    relecture « écritures » 1 ; E5 : la limite calculée ne change pas). En latéral, le montant descend de d_h le long
    du nez de dalle : la console vaut H + d_h. L'écran et la note écrivaient « f_adm = H/x = 1150/100 » et « M₁ = P₁·H =
    0,45 × 1150/10³ » à côté de « H = 1 100 » : une lettre, deux valeurs. Ils écrivent « (H + d_h) » —
    « f_adm = (H + d_h)/x = (1100 + 50)/100 = 11,5 mm », « M₁ = P₁·(H + d_h) », « f = P₁·(H + d_h)³/(3·E·I_y) », le
    remplissage de même (`formules.hauteur_console`, qui décide aussi de la ligne de la note) ; dans la note, une ligne
    COURTE, « H + d_h = 1 100 + 50 = 1 150 mm » (les hypothèses disent ce que sont H et d_h ; une ligne plus longue
    faisait passer deux notes latérales en page 3, ce que la grille a trouvé) ; la limite de la méthode « (H + d_h)/100
    (montants) ». Gardes : `tests/test_notation_fleche.py` (`fautes_laterale` : une lettre, une valeur, dans chaque
    réponse latérale ; la mutation « H » remise rougit) ; la grille regelée une seconde fois le 22/12/2026 (27 empreintes
    de notes latérales, aucun état qui bascule : 147 tiennent en deux pages, 93 ont leur page de suite).
    À TRANCHER (reliquats de l'étape 5) : si la limite « H/100 » vise la hauteur H du garde-corps et non la longueur de
    sa console, la flèche admise en latéral serait 11,0 mm au lieu de 11,5 (4,5 % de moins).
11. **Ce qui reste au registre des textes de dessin** (corpus complet du 23/12/2026) : 93 entrées, un seul lieu : l'indice
    z de f_z, dans « |f| = √(f_x² + f_y² + f_z²) » du bloc SOUDURE (page 1, ou 3), passe sous la barre du radical de la
    ligne suivante (« σ_c = √… ») — deux lignes à radical trop serrées dans la colonne ; pas un texte de dessin (« hors
    plan ») ; à l'étape 5, avec les textes de dessin agrandis. Les trois autres registres sont vides. Corrigé le 24/12/2026 (§ 13
    déplaçait ces lignes, et une note de plus tombait dans ce cas) : un cinquième de ligne sous |f| (`note.formules`), plus aucun
    indice caché ; les 93 entrées sortent du registre par leur outil, sur le corpus complet.

12. **Lot DH, étape 5 (décision du bureau du 23/12/2026) : les petites valeurs calculées.** Les efforts (ligne « Gouverne »,
    vues, tableau des montants) gardent trois chiffres utiles par l'écrivain des soudures (`affichage.effort`) : « M = 0,0675
    kN·m », plus « 0,07 » ; « V = 0,514 kN » partout, plus « 0,51 » à côté de « 0,514 ». Un résultat de formule garde trois
    chiffres utiles au moins (`acier.substitution.imprime`) : « f = 0,00686 mm », plus « 0,007 » ; « M_h = 0,0506 kN·m », la
    valeur que la ligne suivante reprend, plus « 0,051 » ; « τ∥ = 0,703 N/mm² », plus « 0,7 ». Le terme qui le reprend dans la
    ligne du taux suit (`formules._arr`). Une largeur d'influence CALCULÉE (7 200 mm en sept travées : 7200/7) s'écrit
    « 1 029 » dans les formules, plus « 1028,571 », les trois décimales d'une saisie (`formules._s`). Les formules écrivent leurs
    milliers à l'espace fine, comme les phrases et les tableaux. Aucun
    calcul ne change. La note composait mal un message qui portait déjà un symbole composé (« σ_adm = f_y/1,5 » brut en
    fixation latérale) : corrigé dans le kit (`ndc_pdf/riche.auto`). Les arguments d'un max s'y séparent par « ; » : « η = max(0,0183 ;
    0,5827 ; 0,6373) », plus « max(0,0183, 0,5827, 0,6373) » où la virgule est aussi décimale (`riche.arguments`).

## 12 · Second audit du 23/12/2026 — charges, main courante, pièce d'angle, saisies, conclusion

Un second audit indépendant a recalculé le module depuis la norme ; chaque constat a été contre-vérifié. Ceux de cette section
sont corrigés à leur source et tenus par `tests/test_garde_corps_charges.py` (un recalcul à la main en tête de chaque section,
l'ancien et le nouveau résultat dans l'intitulé ; chaque contrôle rougit quand on retire sa correction).

### 12.1 · Ce qui a changé

| Constat | Ce qui change | Avant → après (cas chiffré) |
|---|---|---|
| Charge négative | q_h, q_v, Q, P, Q_r, q_r négatives sont REFUSÉES par leur nom, à la saisie et au calcul d'un fichier (`etat.POSITIFS_OU_NULS`) ; `charges.normaliser` ne les ramène plus à 0. La même règle pour la longueur d'un tronçon (un tronçon de L < 0 disparaissait), le renfort d'une soudure, N_Rd et V_Rd. Un coefficient de sécurité inférieur à 1 est accepté, et dit | catégorie D, « valeur libre », q_h = −1 : 127 % « Non conforme » → 78 % « Conforme », le champ gardant « −1 » → refus « la charge q_h = −1 kN/m — la valeur ne peut pas être négative » ; γ_adm = 0,15 : « Conforme » 64 % sans un mot → « À vérifier — γ_adm = 0,15 : coefficient inférieur à 1 » |
| Main courante « Continue » | la charge se pose sur les travées LES PLUS DÉFAVORABLES (action variable libre : EN 1991-1-1 §2.2(1), EN 1990 §1.5.3.9), et non sur toutes à la fois : coefficients et réactions du § 2 (`membres.COEF_CONTINUE`, `membres.reactions_continue`) ; sur des montants, la flèche est celle de deux appuis (§ 10.2, point 9). La note, la méthode et l'aide du champ le disent. « Choix de profilé » prenait déjà cette disposition : la même poutre y donne le même moment | neuf, 3 travées de 1 200 mm : montant 93,5 % « Conforme » → 102,0 % « Non conforme » (R = 1,10 → 1,20·q·L) ; murale, foules, 3 × 2,00 m, RHS 60x40x4 : main courante 91,0 % « Conforme » → 105,9 %, flèche 9,3 → 13,3 mm ; neuf, 4 × 900 : montant 72,8 → 78,0 %. 1 200 états tirés : seuls ceux en « Continue » bougent, tous vers le haut |
| … à travées INÉGALES (relecture du 24/12/2026) | la main courante y est prise sur deux appuis, du côté sûr ; ses montants et ses consoles, eux, gardaient la demi-somme des entraxes, qui ne l'est pas : chaque appui intérieur reçoit la plus grande réaction de la poutre continue, travées égales ou non (`etat.montants_portes`, écrite k_R·q·s_trib). Le message le dit, il ne dit plus « côté sûr » | 1 200 + 1 185 + 1 215 mm : M3 600 → 722 N, 85,0 % → 102,2 % « Non conforme » (trois travées de 1 200 : 102,0 %) ; murale, 1 kN/m, 1 800 + 1 600, console Plat 40x10 : R_v 1 700 → 2 131 N, soudure 81,4 → 102,0 % |
| Pièce d'angle (L, U) | vérifiée dans ses DEUX orientations, la pire gardée (§ 2) : la console d'angle — section, soudure, platine, ancrages —, la soudure d'un montant ni carré ni rond, la platine latérale ; avant, seule la section du montant l'était, et le même ouvrage saisi par l'autre bout changeait de verdict (`etat.verifier_console`, `etat._orientations`). La console d'angle écrit sa part latérale (R_h,2, M₂, V₂, f₂) | murale en L 1 200 + 600, foules, Plat 50x10 : console 71,2 % « Conforme » (saisie dans ce sens) ou 139,1 % « Non conforme » (dans l'autre) → 139,1 % dans les deux ; montants RHS 60x40x4 en L 1 550 + 600, 1 kN/m : soudure 91,1 ou 101,3 % → 101,3 %. 1 200 états tirés : 70 bougent, tous des angles, tous vers le haut |
| « Soudé » sur un plat existant | le plat et ses ancrages, que le module ne calcule pas, sont DITS à vérifier (écran, bloc ANCRAGE et conclusion de la note, « Hors périmètre » de la méthode), avec les efforts N, V, M qu'ils reçoivent (`etat._fixation`, clé `reste`). La règle GC-E01 / GC-E05 (« ancrage » vérifié seulement si toutes ses pièces le sont) vaut pour toutes les fixations, au mur aussi ; une console scellée le dit dans la conclusion | neuf, « Soudé » : aucun message, « montant, main courante, barreaux et ancrage vérifiés » → « … et soudure du pied vérifiés (plat existant et ses ancrages à vérifier) » ; N = 0,45 kN, V = 0,45 kN, M = 0,495 kN·m par montant. Aucun taux ne change |
| Câbles tendus | « câbles » sort du nom du type et de la note : la tension de câbles tire sur les montants d'extrémité et d'angle, ce que le module ne calcule pas. L'aide des types « panneau » et « lisses » dit « câbles tendus : calcul à part, leur tension tire sur les montants d'extrémité » (`types.CABLES`). Une note enregistrée s'ouvre sans changement | « panneau (verre, tôle, câbles) » → « panneau (verre, tôle) » ; 10 câbles à 1 kN sur le RHS 50x30x3 du défaut : 1 389 N/mm², 887 %, quand l'écran disait « Conforme » 64 % sans un mot. Aucun taux ne change |
| Charge ponctuelle en tête (NBN B 03-004 : Q_k,h1) | dite quand elle n'est pas prise (§ 4) : le moteur la nomme (`etat.a_verifier`), l'état est « À vérifier » (statut « ok » → « attention »), l'écran et la note écrivent la ligne, un bouton la pose en cas séparé. Un coefficient de sécurité inférieur à 1 est dit de même. Les noms justes : q_h → q_k,h, Q_r → Q_k,h2, q_v → usage du bureau. Chaque cas où Q agit porte son nom. « Q et q_h : Séparées » vaut aussi en main courante « Continue » (`membres.poutre_continue` : la somme y était prise, toujours). La réaction d'un mur nomme la charge qui la donne | neuf : « Conforme » 78 % sans un mot → « À vérifier » 78 %. La charge posée : bureaux (1 kN) montant 63,7 → 141,6 %, « Non conforme » ; logement (0,5 kN) 70,8 %, « Conforme ». Aucun taux ne change à Q = 0 ; avec Q, seules les mains courantes « Continue » et « Séparées » baissent |
| Bascule de la flèche | la conversion « en mm » ↔ « longueur / x » prend la longueur que le moteur emploie pour sa limite (§ 11, point 1) ; une flèche admise ne grandit plus, en latéral ni au mur. La limite de la latérale, (H + d_h)/100, ne change pas. Une flèche saisie sous 0,1 mm est la limite (elle était portée à 0,1 mm) | latéral, d_h = 200, 11 mm → « longueur / x » : x = 100, 13 mm admis, « Conforme » 89,0 % → x = 119, 10,92 mm, « Non conforme » 105,9 % ; au mur, L/100 → « en mm », console de 100 mm : 11 mm → 1 mm |
| … sans montant, pendant un refus, et au retour (relecture du 24/12/2026) | la longueur se lit même dans un calcul refusé ; de mur à mur, le barreau compte comme la console au mur : la plus stricte des deux limites est gardée, une ligne le dit sous le champ ; l'aller-retour rend la valeur quittée (§ 11, point 1) | de mur à mur, 3,60 m, L/200, barreaux Ø20 : 18 mm admis en mm, 108 → 98 % « Conforme » → 4,6 mm, « Non conforme » ; latéral, d_h = 200, quatre lisses refusées pendant la bascule : x = 100 → 119 ; murale, L/100 → 1 mm → L/900 → L/100 |
| Lignes de calcul | chaque ligne écrite, refaite avec ses nombres, redonne son résultat : V, f et f_h de la main courante quand Q et q_h sont séparées (« max(… ; …) » au lieu de la somme) ; q_h = P/s à l'entraxe le PLUS GRAND ; la part latérale d'une console d'angle ; le bras m de la platine (la déduction du cordon que le moteur a prise : § 13). Main courante en cumul : le cisaillement qui gouverne (V_h ou V_v, τ) s'écrit, son taux y était sans lui ; à l'angle, η_f reprend « f_rés » | neuf, Q = 1 kN séparée : « V = 0,5 × 900/2/10³ + 1/2 = 0,5 kN » (la ligne vaut 0,725) → « V = max(… ; …) = 0,5 kN » ; f écrite 1,56 pour 1,22 mm. Aucun résultat ne change. Contrôle : 140 garde-corps tirés dans tout l'écran, plus de 4 000 lignes |
| De mur à mur | la lisse basse n'est pas calculée (choix du bureau, § 9), mais elle porte alors de mur à mur comme la main courante : le message de l'écran et la conclusion de la note le disent (« lisse basse non calculée, elle porte de mur à mur ») | loggia de 3,60 m, main courante RHS 100x60x4 : 75 % sans un mot, quand la lisse basse RHS 50x25x2.5 est à 204 % en flèche (73,5 mm pour 36, recalcul à la main) → dite. Aucun taux ne change |

### 12.2 · Ce qui reste au bureau

1. **NBN B 03-004:2017, norme en main.** Les noms et les valeurs (Q_k,h1 = 1 kN, 0,5 kN en logement) viennent d'extraits
   publics. Restent à lire : la charge verticale PONCTUELLE Q_k,v = 1 kN, que le module ne prend pas (à mi-portée de la main
   courante du défaut : 0,225 kN·m sur l'axe fort, 26 %, sans effet sur le verdict), et les coefficients partiels propres
   aux ancrages, aux montants et au remplissage (le module prend γ_Q = 1,5 partout).
2. **Charge P par montant, main courante « Continue », tronçons inégaux.** La main courante reçoit q_h = P/s, s l'entraxe le
   plus grand de tout le garde-corps ; un tronçon un peu plus court en recevrait P/L, plus que P/s : 3,5 % de moment en
   moins au plus (deux travées de 0,97·s à côté de trois travées de s). Non changé.
3. **L'ancien écran** (`modules/garde_corps.py`, la référence de parité) garde trois textes de l'ancienne règle : écarts
   assumés, nommés avec leur raison dans `tests/test_garde_corps_ecran.py` § 10.

## 13 · Second audit du 23/12/2026 — la platine et ses ancrages

Un second audit a recalculé la platine et ses ancrages par une plaque en éléments finis posée sur le béton (contact d'un
seul côté, chacun des ancrages à sa raideur), puis à la main. Corrigé le 24/12/2026. Chaque constat a sa section, son
recalcul à la main et sa relation générale dans `tests/test_garde_corps_ancrages.py`.

### 13.1 · Ce qui change

| Constat | La règle et sa clause | Avant → après |
|---|---|---|
| **Les ailes de la platine** (CORN-01, non conservatif) : la platine n'était vérifiée que de face ; écarter les ancrages d'un montant étroit faisait BAISSER son taux | dès que l'ancrage tendu est plus loin du nu latéral que du nu de face (m_y > m) : √(σ² + 3τ²) = √((3·N_t·m_y)² + 3·M²)/(b_p·t_p²) ≤ σ_lim ; le plus grand des deux taux. Équilibre de la platine au-delà du nu du montant ; EN 1993-1-8 §6.2.6.11 et Tab. 6.6 | 110 × 340 × 5, e_x 76, e_y 300 : « Conforme » 96 % → 199 % ; commerces, 120 × 340 × 7 : 84 → 186 % ; console murale C5, 150 × 250 × 6, e_y 200 : platine 17 → 115 % ; e_y de 100 à 300 mm (150 × (e_y + 50) × 8) : 54 à 36 % → 57 % partout |
| **Quatre ancrages par rangée en latérale** (CORN-02, non conservatif) : partage égal Z/4, mais tous au bras de la colonne proche | F_t = Z/2, les deux colonnes voisines du montant ; b_eff sur ces deux-là ; les autres au cisaillement | C5, RHS 100×50×5, 200 × 290 × 8, N_Rd 10 : « Conforme » 89 % → 239 % (F_t 5,96 → 11,93 kN) |
| **Trois ou quatre par rangée sur la dalle** (CORN-16, non conservatif) : partage égal Z/n sur une platine qui plie | F_t = Z/n_t, n_t les ancrages au droit du montant, sinon les plus proches de lui. EN 1992-4 §6.2.1 : le partage linéaire demande une platine rigide | 150 × 260 × 8, quatre à 70 mm, N_Rd 3 : 83 → 212 % ; trois à 100 mm, N_Rd 3,8 : 87 → 421 % ; commerces, quatre à 110 mm, N_Rd 5 : 87 → 231 % |
| **Le levier d'une platine arrachée** (CORN-17, non conservatif) : consoles au mur | par côté F = N_t/2 et F_Q = F·(m²/2 − r_Q)/(e_Q·m + e_Q²/3 + r_Q) ≥ 0, r_Q = E·b_p·t_p³/(24·k_a·e_Q), k_a = 100 kN/mm par cheville ; F_t = Z/n + F_Q/2. EN 1993-1-8 §6.2.4 et Tab. 6.2 | murale C5, 150 × 250 × 6, e_y 200, N_Rd 2 : « Conforme » 68 % → 225 % (F_t 0,90 → 2,29 kN) ; platine neuve : F_t + 17 % |
| **Le levier sous un moment** (CORN-17) : il n'était ni compté ni dit | « platine souple … t_p ≥ … » quand m²/2 > 3·r_Q, avec l'épaisseur qui l'écarte ; jugé, et dans l'état, depuis la relecture (§ 13.3) | 150 × 250 × 8, e_y 200 : rien → « t_p ≥ 12 mm » |
| **Le bras de la charge verticale en latérale** (CORN-18, non conservatif) : le cisaillement agit dans l'axe du montant, pas dans le plan du béton ; ce moment manquait | N_v·(t_p + h/2) au moment des ancrages et de la platine, N_v·h/2 à celui des cordons (z_R = h/2) ; même statique pour P₂ à un angle : P₂·(t_p + h/2)/(2·e_y) sur l'ancrage le plus tendu, et la platine fléchit sous lui (M_p = 2·F_t·m) | latéral neuf en cumul : ancrages 47,8 → 49,1 %, platine 44,6 → 45,9 % ; q_v 1 kN/m, N_Rd 4,5 : 95,6 → 101,8 % ; angle en mode P, RHS 100×60×5 : F_t + 6,2 %, platine 37,4 → 39,7 % |
| **Le taux d'un autre montant** (CORN-10) : « Ancrages » et « Platine » lisaient un seul résultat, celui du plus fort des deux taux ; quand ils gouvernent à deux montants, l'un des deux était trop bas | deux résultats, `ancrage` et `flexion`, chacun avec son montant, son cas et ses efforts (`etat._garder_platine` ; au même taux, la platine garde le cas de ses ancrages) ; la fenêtre de calcul et la note nomment les deux montants | L latérale, commerces, N_Rd 15, V_Rd 4 : ancrages 57,4 % (M2) → 72,9 % (M5, l'angle) ; L, P = 1 kN : 14,3 → 35,8 % ; verdict inchangé |
| **Le cisaillement seul** (CORN-12) : quand il gouverne les ancrages, son taux s'affichait sans la ligne qui le donne | η_v = F_v/V_Rd (F_v,Rd pour un boulon) écrit avec η_t et l'interaction, dès que F_v > 0. EN 1992-4 §7.2.2 ; EN 1993-1-8 Tab. 3.4 | console de 60 mm, q_v 2 kN/m, V_Rd 3 : « 23 % — 0,13 ≤ 1,00 » → « Cisaillement 0,45 ≤ 2,0 kN », 22,5 % ; aucun taux ne change |
| **Le trou d'une cheville** (CORN-14, non conservatif) : 14 mm quel que soit le nom saisi | d₀ tiré du diamètre écrit dans le nom (M8 à M36) : d + 2 mm (EN 1992-4 tableau 6.1), jamais moins que le jeu normal de la bibliothèque ; sans diamètre lisible, M12 et 14 mm. Les pinces, les trous qui mordent le cordon et les dessins le lisent (`fixation.percage`) ; « trou de 14 mm » s'écrit à côté du nom, à l'écran et dans la note | « cheville M16 », pince de 17 mm : acceptée → refusée (17 < 21,6 mm) ; M20 : < 26,4 mm ; M12 inchangé |

Le garde-corps neuf : la platine passe de 34,5 à 36,5 % (ses ailes ; t_req 5,87 → 6,04 mm) ; sa soudure (59 %), ses
ancrages (55 %) et son verdict (78 %, les barreaux) ne bougent pas. En latérale à deux par rangée, rien ne bouge
(ancrages 48 %, platine 45 %). Murale neuve : platine 3,1 → 3,3 %.

La note écrit ces vérifications sans s'allonger : les efforts « (service) » en un mot, F_adm, F_v et V_Rd/γ_F à mi-colonne.
Sur les 240 états de la grille, 152 tiennent en deux pages (147 avant) ; aucun ne passe de deux à trois.

### 13.2 · Le modèle et ses limites

1. **Les ailes se tordent, elles ne fléchissent presque pas.** Sous un moment, le béton équilibre l'ancrage à la même
   distance du montant : la plaque montre 71 à 95 % de M/2 en TORSION dans chaque aile. τ = M/(b_p·t_p²) est la torsion
   plastique d'un rectangle mince sous M/2. « F_t × bras » (la flexion vers l'ancrage) donnerait jusqu'à 3,5 fois la
   contrainte de la coupe : écartée. Sur 45 platines ordinaires, la règle refuse les six dont toute la coupe est dépassée,
   n'en refuse aucune de juste, et les pics locaux qu'elle laisse (deux sur onze) restent en coin de montant.
2. **Une platine arrachée fléchit pour de bon** : σ = 6·(N_t/2)·m_y/(b_p·t_p²), sans compter l'appui de son bord, qui la
   soulage (115 % annoncés pour 58 à 67 % dans la plaque) : du côté sûr.
3. **Les ancrages qui tirent.** Montant étroit : la plaque donne 0,67 à 0,81 fois l'effort de la règle (0,90 à 0,93 en
   latérale, platine épaisse). Trois ancrages au droit d'un montant de 100 mm se partagent Z (la plaque : 0,89·Z/3) : le partage
   égal, juste là, est gardé. À quatre par rangée, ce que les ancrages éloignés prendraient en plus est de la réserve.
4. **La raideur k = 100 kN/mm par cheville** est du côté sûr (une cheville courante en fait 15 à 60) et n'est pas saisie. Sur
   les platines arrachées essayées, la règle vaut 0,98 à 1,35 fois la plaque avec des chevilles de 30 kN/mm, 0,85 à 1,1 fois
   avec des chevilles de 100 kN/mm. Un BOULON est plus raide encore : pris rigide (r = 0), 1,07 à 1,4 fois la plaque.
5. **Sous un moment, le levier n'est pas dans F_t.** Le bras court z = e_x/2 + h_p/2 garde 20 à 35 % de réserve sur une
   platine raide ; au-delà de m²/2 = 3·r_Q, le levier la mange. Sur 150 platines tirées au sort : 77 au-delà, dont 59 où la
   cheville la plus tendue dépasse F_t (jusqu'à 2,5 fois) ; 73 en deçà, la pire à 1,13·F_t (chevilles de 100 kN/mm). Au-delà,
   F_t·(1 + F_Q/F) est comparé à la résistance (§ 13.3) ; une console au mur fléchie ET arrachée aussi (la plaque : jusqu'à
   1,25 fois la règle).
6. Une seule platine, deux sens : le levier se prend dans le sens où l'ancrage est le plus loin du montant (vers ses ailes
   ou de face, F_t = (Z + Q)/n). Dans l'autre sens, la formule rate une platine haute et étroite (la plaque : 1,9 à 3,1 fois).
7. **Le bras du cisaillement SUR LA DALLE n'est pas ajouté** : H se mesure du dessus de la platine, P·t_p manque donc au
   moment des ancrages (0,9 % au garde-corps neuf, 10 mm sur 1 100). Au mur, e se mesure du mur : rien ne manque.

### 13.3 · Après relecture (24/12/2026)

Une seconde plaque, écrite par un relecteur, a retrouvé les corrections du § 13.1 et quatre points à reprendre. Contrôles :
`tests/test_garde_corps_ancrages.py`, section « Relecture ».

| Constat | La règle | Avant → après |
|---|---|---|
| **Platine latérale mince** (non conservatif) : son levier n'était ni compté ni dit | T = Z/2 (+ P₂·(t_p + h/2)/(2·e_y) à l'angle), F_t = T + F_Q, F_Q = T·(m²/2 − r_Q)/(e_Q·m + e_Q²/3 + r_Q) ≥ 0, r_Q = E·b_p·t_p³/(24·k_a·e_Q), e_Q = (l_p − e_y)/2 ; la platine garde Z·m, que le levier soulage au nu. Les lignes ne s'écrivent que si F_Q > 0 | 230 × 250 × 6, e_x 200, e_y 180, N_Rd 2,5 : « Conforme » 93 % → F_t 1,55 → 3,19 kN, « Non conforme » (la plaque : 127 à 165 %) ; platine neuve : rien ne bouge |
| **« Platine souple » à côté de « Conforme »** (non conservatif) | sous un moment, au-delà de m²/2 = 3·r_Q, F_t·(1 + F_Q/F) est comparé à la résistance dans CHAQUE cas et pour chaque montant ; s'il la dépasse, « À vérifier — platine souple … (t_p ≥ … l'évite) » entre dans l'état, comme une soudure hors domaine ; sinon, rien | 180 × 250 × 6, N_Rd 4,4 : « CONFORME 94 % … ancrage vérifiés » → « À vérifier » ; ancrages à 14 % : l'avertissement disparaît (39 fois sur 42, il était sans objet) ; au mur, la charge verticale n'est plus cachée par l'arrachement |
| **Trois ancrages par rangée** (trop sévère) : toute la rangée sur celui du milieu | k_i = 1/(4·ℓ_i³/(E·min(b_p/2 ; ℓ_i + 25)·t_p³) + 1/k_a), ℓ_0 = m, ℓ_1 = √(m² + (e_y − b/2 − 0,8·a·√2)²) ; F_t = (Z + F_Q)·k_0/(k_0 + 2·k_1) | garde-corps neuf, un ancrage AJOUTÉ au milieu de chaque rangée : 55 → 115 %, « Non conforme » → 53 % (la plaque : 32 à 44 %) |
| **Une lettre, deux valeurs** : la charge ponctuelle Q et le levier Q | le levier s'écrit F_Q, sa souplesse r_Q (r reste le bras de la torsion d'un angle), comme e_Q | murale D, Q = 1 kN : « Q = 1,00 kN » et « Q = 1,326 kN » sur la même page → « F_Q = 1,326 kN » |

- **En latérale, la règle vaut 1,02 à 2,04 fois la plaque** (60 platines, chevilles de 100 kN/mm) ; sur 68 latérales « Conforme » tirées
  au sort, une seule change d'état.
- **Le jugement d'une platine souple** : F_t·(1 + F_Q/F) vaut 1,06 à 3,14 fois la plaque ; trop pour être compté, assez sûr pour alerter.
  L'épaisseur dite est la plus petite, au millimètre, qui lève l'avertissement.
- **À trois par rangée**, la règle vaut 1,08 à 1,67 fois la plaque sur 36 platines (chevilles de 100 kN/mm) ; sur 18 autres tirées au sort, à la limite du
  moteur, 0,89 fois au pire en deçà de 3·r_Q (le 1,13 du § 13.2, point 5). La part du milieu va de 1/3 (les trois au droit du montant,
  sans saut avec le partage égal) à 1 ; un boulon, rigide, n'a pas de terme 1/k_a. La platine reste vérifiée avec Z entier sur
  l'ancrage du milieu : plus que ce que ses ailes reçoivent des ancrages du bord. Au mur, sous l'arrachement, la même part : 0,94 à
  1,18 fois la plaque sur huit platines, et la neuvième (0,72), fléchie aussi, est dite souple. 25 mm : la largeur tenue au droit
  d'un ancrage, sa rondelle.

## 14 · Second audit du 23/12/2026 — la soudure du montant

**La règle (24/12/2026).** Un rond plein, un plat d'angle et une section saisie par ses dimensions sont soudés en cordons libres
(C8) : la jonction choisie y garde son vrai type, avec les règles des gabarits du module Soudures (`fixation._jonction_libre`).
- **Pénétration partielle, sans renfort** (EN 1993-1-8 §4.7.2) : le métal fondu est l'anneau [face − p ; face] DANS la section,
  soudé d'un trait comme le pourtour d'un tube ; aux angles vifs d'un plat ou d'un caisson, les côtés se rentrent à l'onglet et
  le métal du coin compte une fois. Avec un renfort a_r : cordon d'angle de gorge p + a_r (§4.5.2(3)), inchangé.
- **La borne** : p plus grand que la paroi du tube (que l'épaisseur du plat, que le diamètre du rond) est refusé, avec les mots
  des gabarits. Une pénétration qui traverse (p = t d'un tube ; 2p ≥ l'épaisseur d'une section pleine) est une pleine
  pénétration ; par tronçons, elle est refusée (§4.3.4).
- **Pleine pénétration** (§4.7.1) : la soudure vaut la section du montant, son taux est celui de ses contraintes,
  √(σ² + 3τ²)/(f_y/γ_M0), M₂ d'un montant d'angle compris (avant, un plat d'angle en pleine pénétration passait en C3, sans M₂).
- **Platine latérale** : les mêmes règles sur les deux soudures longitudinales — deux bandes de p mm en dedans des bords du
  contact, les deux parois d'un tube, ou toute la largeur d'une section pleine.
- La coupe sur la fixation et la ligne « m » de la note lisent la soudure choisie : pour ces sections, elles lisaient « a 4 »
  (et un cordon nul) quelle que soit la saisie.
- **Dit, sans changer aucun taux** : une paroi de montant de moins de 2,5 mm, un plat, un rond ou une platine de moins de 4 mm sont
  hors du domaine de l'EN 1993-1-8 (§4.1(1), SOUDURES.md § 16, SOUD-11) — la raison se lit sous le résultat (« À vérifier — Soudure :
  … ») et l'état de la fixation et de l'ensemble n'est plus « ok » mais « attention » (bloc FIXATION et résumé de l'écran, bandeau
  de la note) ; un montant carré ou rectangulaire formé à froid : une ligne d'hypothèse, l'acier apte au soudage près des coins
  est à confirmer (§4.14, SOUD-17).
- **L'ensemble n'est jamais dit meilleur que sa fixation** : une règle de la soudure violée à faible taux (un seul tronçon centré,
  §4.3.2.2(4), dans une note enregistrée) rendait la fixation « non conforme » et l'ensemble « Conforme ».

Avant, la partielle et la pleine de ces sections étaient un cordon d'angle de gorge p, ou t, posé SUR la face.

| Cas (Eurocode) | Avant → après |
|---|---|
| Rond Ø30, H 1100, travées de 700, p 5 (W de l'anneau 2127 mm³, σ⊥ 271,5 N/mm²) | 64,0 % « conforme » → 104,7 % |
| le même, « pleine » (σ = M/W_el = 217,9 N/mm², f_y 225) | 10,7 % → 96,8 % = le taux de contrainte du montant |
| le même, travées de 300, p 6 | 22,8 % → 41,4 % |
| Plat 80 × 20 d'angle (L 2400 + 2400, travées de 1200, q_h 1), p 5 (anneau de 900 mm²) | 42,4 % → 53,7 % |
| Plat 60 × 12 d'angle, « pleine » | 34,1 % → 102,4 % = le montant |
| Plat 60 × 15 d'angle, H 1000, travées de 1000, p 3, flèche 25 mm | ensemble 95,3 % « Conforme, attention » → 108,4 %, non conforme |
| Tube 48,3 × 3,2 saisi par ses dimensions, travées de 1000, p 3 | 58,6 % → 69,9 % (le tube du catalogue) |
| le même, p 6 dans la paroi de 3,2 | 29,3 % → refus |

3 000 soudures tirées au hasard (sections, jonctions, efforts, deux méthodes) : aucun des 1 508 cordons d'angle ne change ;
les tubes du catalogue ne changent pas (sauf le refus des tronçons sur une pénétration qui traverse, SOUDURES.md § 16).
Preuves : `tests/test_audit_soudures_gabarits.py`, section SOUD-08 — toutes les sections pleines du stock, p de 3 mm à t, le
taux refait à la main à 10⁻⁵ près.

**Relecture du 24/12/2026** — ce que l'écran, la note et les dessins disent de cette soudure (`tests/test_garde_corps_soudure.py`).
- **p plus grand que la paroi en latérale** : une panne (« IndexError ») à l'écran, dans la note et en rouvrant le fichier → le refus
  nommé, « pénétration p = 4 mm plus grande que l'épaisseur t = 3 mm ». Quatre fixations, trois jonctions, parois de 2 à 8 mm : plus
  aucune exception.
- **Un seul mot pour un état** (`api_web.garde_corps._niveau_cas`, par `commun.pire_niveau`) : la pastille de la note, son résumé et la grande pastille du taux
  prennent le même niveau, jamais meilleur que l'état du moteur ; « non conforme » l'emporte sur « à vérifier ». Avant, une note de
  deux garde-corps disait « Conforme » dans sa pastille et « À vérifier » dans son résumé.
- **« Le plus léger qui tient »** ne propose, pour un montant ou une console soudés, que ce que la soudure accepte sans réserve
  (`fixation.soudable` : paroi ≥ 2,5 mm, 4 mm pour une section pleine, et p ≤ t) ; la note n'imprime rien d'autre que ces sections et
  celle retenue. Neuf : RHS 50×30×2 (91 %, « pièces minces » aussitôt posé) → la première qui se soude.
- **Les dessins montrent la soudure choisie** (`schemas._soudure`) : le triangle d'un cordon d'angle et « a 4 » ; pour une pénétration,
  le métal dans la paroi, sans triangle, et « s 3 » (p, ou p + a_r et le triangle de son renfort) ; en pleine pénétration, aucune cote.
  Avant, la platine latérale montrait « a 4 » et deux cordons d'angle quelle que soit la saisie, et un plat de 60 en pleine
  pénétration « s 36 ».

## 15 · Second audit du 23/12/2026 — le bloc « Fixation » porte l'état de la fixation (CROI-09)

**Le défaut.** Une pièce de la fixation refusée par le moteur — une gorge de 2 mm : sous 3 mm, le cordon ne compte pas
(EN 1993-1-8 §4.5.2(2)) — perdait sa ligne à l'écran, et le bloc prenait la couleur des pièces qui restaient. Le verdict disait
« Calcul impossible », le bloc juste dessous « Fixation · Conforme · 55 % », en vert. Huit façons de refuser une fixation ont été
essayées, huit blocs verts.

**La règle** (24/12/2026). Le bloc « Fixation » porte l'état que le MOTEUR donne à la fixation (`res["fixation"]["statut"]`), jamais la
couleur des seules pièces calculées :

| `fixation.statut` | le bloc | ses lignes |
|---|---|---|
| `refus` | « Calcul impossible », rouge, sans taux | la pièce refusée d'abord, « non vérifiée » ; les pièces calculées gardent leur taux |
| `nok` | « Non conforme · … % », rouge, même sous 100 % | les pièces et leur taux |
| sinon | l'état du plus grand taux | les pièces et leur taux |

La raison du refus se lit une fois : dans le verdict, juste au-dessus. « Tout le calcul » du bloc la porte en entier, à la ligne de la
pièce. La note PDF n'a pas changé : elle disait déjà « CALCUL IMPOSSIBLE » et le motif.

**Le moteur** (`etat._verifier`). Une règle violée de la soudure — un seul tronçon centré, quand un tronçon est exigé à chaque bout,
§4.3.2.2(4) — rendait la fixation « nok » mais pas le garde-corps, « ok » au seul taux. Le garde-corps la suit. Aucun champ de l'écran
ne pose de tronçons ; un fichier le peut.

| Cas | Avant | Après |
|---|---|---|
| garde-corps neuf, gorge de 2 mm | bloc « Conforme · 55 % » | bloc « Calcul impossible », ligne « Soudure · gorge a = 2 mm · non vérifiée » |
| platine de 60 mm (les ancrages dehors) | « Conforme · 59 % » | « Calcul impossible », ligne « Platine et ancrages · non vérifiés » |
| soudé sur un plat, gorge de 2 mm | aucun bloc | « Calcul impossible », la soudure nommée |
| murale, console Plat 50 × 10, un tronçon de 40 mm | « Conforme » 78 % | « Non conforme » 78 % |

Aucun cas de référence ne change : aucun n'a de fixation refusée. Contrôle : `tests/test_garde_corps_fixation_refusee.py`.

*Depuis le 25/12/2026 (l'écran refait, `docs/site/CHARTE_ERGONOMIE.md` E19) : la pièce refusée garde SA ligne du tableau,
à sa place — « Soudure | gorge a = 2 mm | — | Non vérifiée » ; une platine refusée garde ses DEUX lignes, « Ancrages » et
« Platine » (plus « Platine et ancrages · non vérifiés », qui se coupait) ; le motif se lit une fois, en rouge, sous
« Calcul impossible », et le détail du moteur suit dans « tout le calcul ».*

## 16 · Lot DH, étape 5 — les dessins de la note, lisibles à l'impression (décision du bureau du 19/12/2026)

« Textes lisibles à l'impression, placés sans chevauchement. » Aucun calcul, aucun taux ne change : la place et la taille des
dessins, et l'écriture de leurs symboles.

1. **Ce qui n'allait pas.** Les textes de l'élévation s'imprimaient à 3 pt (« q_h » de 1 mm de haut) sur les 304 notes du
   corpus, les vues étant réduites de l'écran à une demi-colonne ; les symboles s'y lisaient « q_h », « b_p » avec leur tiret
   bas ; et dans les blocs de calcul, l'indice z de f_z passait sous la barre du radical de la ligne suivante (93 notes).
2. **Chaque vue se compose À SA TAILLE IMPRIMÉE** (`note._a_l_echelle`, `schemas.Papier`) : la vue reçoit le corps de ses
   textes — celui qui s'imprime à 6,1 pt dans la place qu'elle a —, range ses cotes à cette taille, abrège une chaîne
   d'entraxes égaux (« 8 × 900 »), et la passe commune (`acier/etiquettes.py`) range ensemble ce qui reste. Aucun texte de
   dessin sous 6 pt ; un indice, comme dans les formules, à 0,70 de son symbole.
3. **La place.** L'élévation prend toute la largeur de la colonne 1 ; la vue en plan va dessous, ou au bas de la colonne 2 ou
   3 quand il y reste de la place (`Note.plan`) ; la coupe A-A est en page 2, à côté de la soudure ; la section, à gauche de
   son tableau. Aucune page de plus : mêmes pages sur les 47 états de la grille mesurés (un sur cinq), une de moins sur une note
   d'essai (panneaux en L, fixation soudée, Eurocode : trois pages, puis deux).
   **Quand le partage de la colonne ne suffit pas** (27/12/2026, contrôle final de la réunion : la vue en plan d'un garde-corps
   en U en fixation latérale s'imprimait à 5,45 pt, trouvée par la garde des dessins sur le corpus entier). Deux causes, deux
   corrections. (a) La recherche de la taille d'une vue (`_a_l_echelle`) passait à côté d'une taille qui s'y lisait (6,08 pt)
   et courait vers une vue toute en texte (« 585 037 × 770 582 ») : elle est BORNÉE — `PLUS_GRAND` fois la taille de départ —
   et rend son sommet. Le U en fixation latérale se lit dans son premier partage. (b) Une vue qui ne se lit vraiment pas dans
   son partage reçoit la hauteur qu'il lui faut (`Calcul.lisible`, `Calcul.besoin`) ; si aucune hauteur de la colonne ne
   suffit (un garde-corps de 36 m), les deux vues gardent leur grandeur, la colonne déborde et le bloc passe en page de suite,
   où la place ne manque pas ; la vue en plan ne part au bas d'une autre colonne que si elle s'y lit. `TEXTE_MINI` (6,0 pt)
   est le plancher que la garde mesure (`juge_dessins.PLUS_PETIT`) ; `tests/test_garde_corps_note.py` lie les deux et rejoue
   un U en fixation latérale (premier partage), un U à lisses (partage refusé, place redonnée) et un U de 36 m (page de
   suite), avec leurs mutations. Mesuré sur 99 géométries extrêmes (trois formes, trois fixations, trois types, jusqu'à 36 m
   et un montant tous les 400 mm) : aucune vue peinte sous 6 pt, aucun débordement ; les temps sont dans la mesure datée
   `docs/site/mesures/2026-12-27_registres_notes_reunion_etape5.md`.
4. **Les symboles** des dessins s'écrivent comme dans les formules de la même page (q abaissé h), et la légende des charges
   sous l'élévation les relit.
5. **L'interligne des formules** suit l'encre de ses lignes (`ndc_pdf/riche.descendre`) : la barre d'un radical ne touche plus
   l'indice de la ligne du dessus. Les 93 entrées du registre des textes de dessin sortent. L'encre d'une ligne dont le résultat
   est calé à droite compte TOUTE la ligne (27/12/2026 : le « p » de t_p² passait encore sous la barre du radical suivant —
   `Note.formules` ne gardait que l'encre du résultat).
6. **Un refus** (« e_x/2 − h_p/2 = 10 mm < d₀/2 + a·√2 ») s'écrit composé et replié, au bandeau, à la place des dessins et à la
   conclusion ; la longueur tributaire CALCULÉE d'un montant, au millimètre (« 1 029 », avant « 1 028,571 »).
7. **À l'écran**, les vues gardent leur dessin ; deux étiquettes qui s'y touchaient (« b 30 » sur « P » en fixation latérale, une
   chaîne d'entraxes sur « L = 12300 ») se dégagent par la même passe. Aucun trait ne barre plus le nom d'une charge : la cote e_b
   se prend entre deux barreaux dont les attaches montent à l'écart des noms, et « q_h », « q_v » s'écrivent sur la première charge
   que ni le repère A-A ni l'axe d'un angle ne traverse. Un écran étroit compose ses vues sur le même papier que la note ; il n'a pas
   son tableau CHARGES à côté : `Papier(…, page=False)` écrit sous la vue les valeurs des charges et la règle des cas.
8. **Les contrôles** : `tests/test_garde_corps_schemas.py` § 9 bis (chaque vue sur son papier : la taille, aucun
   chevauchement), `tests/test_garde_corps_note.py` (6 pt au moins, lus sur le PDF), la grille — regelée une fois, à la réunion des
   parts de l'étape 5 : son en-tête dit la raison et la date —, `tests/test_etiquettes.py`.

## 17 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Une grandeur, une écriture** : une charge (q_h, q_v, Q_r, q_r, P, Q) s'écrit telle que saisie, deux décimales au moins —
  `charges.DECIMALES` le dit une fois, pour le champ, le panneau, l'en-tête, le dessin et la note : « q_h 0,5 kN/m » se lisait à côté
  de « q_h = 0,50 kN/m ». Les symboles des en-têtes gardent leur indice (« q_h », non « qh »).
- **Justifié par son nom** (`tests/test_saisies_relues.py`) : dans la note, le « 100 % » d'une case η du tableau des profilés est un
  TAUX — η = w·x/(H + d_h), proportionnel à la limite x saisie —, pas la saisie relue ; elle s'écrit « /100,125 ».

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`), à l'écran comme dans la note
depuis la réunion de l'étape 5 (« 1 100/100,125 », § 11, point 12). Un résultat REPRIS s'écrit dans la ligne qui le reprend comme sur la
sienne (`formules._reprises`, trouvé par la garde à la réunion : « Z = 10,296 kN » puis « F_t = Z/n = 10,3/2 »). Un résultat CALCULÉ
écrit à trois décimales ou plus s'arrête à quatre chiffres significatifs (`formules._quatre_au_plus`, décision 7 bis, 27/12/2026 :
« Z = 10,3 kN », et la ligne qui le reprend l'écrit de même) ; une ligne SANS calcul dit une saisie et garde ses décimales
(« f_adm = 10,125 mm », la flèche admissible tapée ; au-delà du millième, « 10,1234 », elle suit la règle des formules — l'écran
tombait). L'épaisseur que la table des aciers refuse se redit comme saisie (« S235 laminé de 1 234 567,5 mm », `etat.acier`). La règle, ses écrivains et sa garde sont communs à tout le site :
`docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 18 · La note au format A3 (01/01/2027)

Décision du propriétaire sur une proposition du 31/12/2026 : la note en A3, parce que le texte était trop petit ; sans les
explications de méthode ; une page de garde à chaque fois.

- **Le gabarit des notes acier** (`acier/note_a3`, `NOTES_A3.md`) : la page de garde, le récapitulatif quand la note a
  plusieurs garde-corps, puis une page A3 par garde-corps. Avant : deux ou trois pages A4, trois colonnes serrées, sans
  garde.
- **Mesuré sur la grille de 240 états** : 220 tiennent en une page, 20 en deux ; aucun ne déborde ; le plus petit texte
  imprimé est à 6,9 pt (avant : 5 à 7 pt).
- **La méthode n'y est plus** ; ce que le calcul ne couvre pas reste, en une ligne. Le fichier `methode.py`, que seule la
  note lisait encore, est retiré.
- **Ce qui se répétait se dit une fois** : des montants identiques partagent une ligne (« M2 à M4 ») ; les profilés essayés
  tiennent en une ligne, le plus léger qui convient ; la vue en plan ne s'imprime que s'il y a plusieurs côtés.
- **Les cordons sont dessinés** à la place de la section du montant ; sur une platine latérale, dont la vue les montre déjà, la
  section reste.
- **Une contrainte admissible de service** (σ_adm = f_y/1,5) ne se cite que dans une note de service.
- **Un calcul refusé** ne dit ni taux maximal ni élément dimensionnant : le motif du refus, seul.
- **Un défaut ancien, trouvé en chemin** : une gorge de 0 mm sur une platine latérale, ou sur un plat d'angle, arrêtait le
  calcul (« float division by zero » à l'écran). Elle se refuse : « aucun cordon utile » (`acier/soudures/cordon.beta_Lw`).
