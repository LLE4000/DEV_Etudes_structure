# Charges sur plancher — document de référence (moteur, lot 1 · écran, lot 2 · note, lot 3)

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

> **Défaut NON CONSERVATIF de P-3 — CORRIGÉ le 28/11/2026 (audit, F4 et PL-E03).** Avec une part du tranchant
> `part_tranchant_element` **< 1** et aucun voisin qui reçoive une part de l'annexe C (hourdis « posés », parts
> absentes, parts « 0:1 », plancher d'un élément, voisins hors du plancher), le moteur ne donnait à l'élément chargé que
> `part × P` et le reste n'était porté par **aucun** élément (Σ réactions = 70 kN pour un étançon de 100 kN). La
> correction que ce document nommait depuis le 07/11/2026 est faite : sans voisin qui reçoive une part, la réaction
> reste **entière** sur l'élément chargé (Σ = 100 kN) ; le moteur le dit dans une ligne d'hypothèse. Les cas gelés
> (`tests/ref_chp.json`, part = 1) ne changent pas ; l'alerte rouge du site (`_alerte_p3`) est retirée. Voir § 11.

*Lot 1 livré le 02/11/2026 : le moteur, sans écran. Lot 2 livré le 02/11/2026 :
l'écran (section 8). Lot 3 livré le 02/11/2026 : la note PDF et l'onglet
Méthode (section 9). Étude de conception : `CHARGES_PLANCHER_ETUDE.md`
(décisions P-1 à P-17, section 12 pour la revue des remarques extérieures).
Ce document dit ce que le moteur calcule, avec quels paramètres, ce qu'il
refuse, ce qui reste à transcrire, comment il est tenu par ses tests, et
comment l'écran et la note s'en servent.*

## 1 · Ce que le paquet contient

```
plancher/charges/
  modele.py         Hourdis · DalleBA · Predalle (éléments, raideur k = 3·E·I·L/(a²(L−a)²), g_total)
                    Empreinte · ChargeLineaire · ChargeSurfacique · AppuiGabarit · Gabarit · Engin
                    Plateau · Filiere · Chape (P-17)
  diffusion.py      Heft 240 : t_y, b_v, b_m · lignes d'influence · règle du levier · parts annexe C fournies · créneaux
  repartiteurs.py   bande efficace c (EN 1993-1-8 §6.2.5) · section en I (repli) · poutre sur ressorts (numpy) · flexion de la filière
  resistances.py    formules BA de l'application inversées · natures de catalogue · chape · EN 1992-1-1 §6.7 et §6.4
  verification.py   verifier() · balayer() · dimensionner_filiere()
  bibliotheque.py   gabarits, types de hourdis, plateaux (plancher/donnees/*.json) · profilés (acier/donnees/profiles.json) · aciers
                    · catalogues des fabricants de hourdis (beton/hourdis, Ergon 2018 : 53 types, docs/beton/HOURDIS.md)
  parametres.py     Parametres : décisions du bureau et valeurs « à transcrire », défauts conservatifs
plancher/donnees/   engins.json · hourdis.json · plateaux.json (génériques, sources, charges à saisir)
tests/              test_charges_plancher_diffusion.py · _repartiteurs.py · _moteur.py · ref_chp.json (cas gelés)
```

Le paquet est **pur** : ni Streamlit, ni dessin, ni note (test 10 du moteur).
Dépendance : numpy, déjà présent dans l'application.

## 2 · Appel

```python
from plancher.charges import modele as M, verification as V, bibliotheque as BIB
from plancher.charges.parametres import Parametres

h = M.Hourdis(nom="SP 200", L=7.2, n_elements=8, I=1.05e-3, M_Rd=90, V_Rd=95, nature=M.RD,
              p_loc_adm=0.70, q_presentes=1.0, etat=M.CLAVETES, parts_annexe_C=None)
gab = BIB.gabarits()["Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs"]
for a in gab.appuis: a.P = 60.0                      # tableau de stabilité, par opération
engin = M.Engin("E1", gab, x=3.0, y=4.8, angle=0)
plateau = BIB.plateaux()["Tôle acier S235 · 600 × 600 × 20"]
res = V.verifier(h, [engin], {e.ref: plateau for e in engin.empreintes()}, Parametres())
res["statut"], res["taux_max"], res["gouverne"], res["elements"], res["verifications"]
```

`verifier` ne lève jamais : un refus est un résultat `{"statut": "refus", "message": …}`.
`balayer(plancher, charges, repartiteurs, ref_engin)` déplace l'engin le long de la portée.
`dimensionner_filiere(plancher, charges, repartiteurs, groupes, candidats, fabrique)` parcourt
les profilés par masse croissante, une filière en travers par groupe de pieds, et retient le
premier candidat dont **tout le système** est ≤ 1 (P-14), avec la liste des taux qui ont monté.

## 3 · Ce que le moteur calcule

**Charges.** Empreintes de service `P` avec coefficient dynamique `φ` par appui (P-6) ; charges
linéaires et surfaciques discrétisées (pas 0,25 / 0,30 m) ; gabarits d'engin tournés de 0 à 270°.
Un gabarit sans charge par appui est un refus (P-13).

**Répartiteurs.** Plateau : aire efficace (a + 2c)(b + 2c), c = t·√(f/(3·p_Ed)) itéré avec la pression
ELU p_Ed = γQ·P / aire (vérification plastique de l'acier), c plafonné par le bord du plateau, et par l'épaisseur
pour un bois massif (§ 14) ; plaque déclarée rigide : plaque entière, pression de service comparée à la valeur publiée, « à
vérifier » sans elle (§ 14) ; en bois, écrasement et cisaillement en plus (§ 14). Un plateau **décalé** (Δx, Δy)
ne déplace pas la charge : la résultante reste sous la semelle et l'aire efficace est centrée sur elle, dans la partie
du plateau symétrique autour d'elle, (A − 2|Δx|) × (B − 2|Δy|) ; une semelle qui sort du plateau est un refus (audit du
28/11/2026, F2 et PL-E02). Filière en travers :
poutre d'Euler libre sur un ressort par élément croisé, k = 3·E·I·L/(a²(L − a)²) à l'abscisse de la
filière (L : portée de calcul) ; réactions = charges des éléments ; flexion de la filière à l'ELU, γQ·M ≤ W·fy/γM0 ; un
ressort qui tire est signalé. Filière dans le sens porteur : elle ne répartit pas la flexion, chaque charge garde sa place ;
elle n'étale que l'effet local, sur a + 2c (24/12/2026, § 13). Le POIDS d'un répartiteur (la masse de sa fiche) est une charge
permanente du plancher, sur les éléments qu'il touche (24/12/2026, § 13). Une charge n'est répartie par une filière que si elle est **sur** elle
(l'AXE de la charge sur le profilé, depuis le 24/12/2026, § 14 — en travers : |x − x_fil| ≤ b_semelle/2 ; dans le sens porteur : x sur sa
longueur, |y − y_fil| ≤ b_semelle/2), sinon refus « hors de la filière » (audit du 28/11/2026, F1) ; au balayage, une filière qui ne porte que des appuis de
l'engin le suit (PL-E04).

**Hourdis.** Par élément : règle du levier (part proportionnelle au recouvrement de l'empreinte),
parts de l'annexe C si elles sont fournies et si les joints sont clavetés ou le plancher chapé
(flexion seulement ; jamais une charge passée par une filière en travers, déjà partagée : 24/12/2026, § 13), tranchant à `part_tranchant_element` sur l'élément chargé (P-3, défaut 100 % ; une part plus
petite ne part qu'aux voisins qui reçoivent une part de l'annexe C, sinon la réaction reste entière, § 11) ;
M cherché aux abscisses des charges et, entre deux charges, là où l'effort tranchant de la combinaison s'annule —
le maximum EXACT (son maximum tombe entre la charge et la mi-portée, § 10) —, V aux appuis ; les efforts sollicitants comptent les
**poids propres** (`g + chape`, et le poids des répartiteurs, part G) et les charges de chantier (`q_presentes` et charges
concentrées × φ, part Q). **Résistances de calcul** (nature Rd) : M_Ed = γG·M_G + γQ·M_Q ≤ M_Rd avec
γG = 1,35 et γQ = 1,5 (P-2, tranché le 02/11/2026 — plus de « ÷ 1,5 uniforme », qui pondérait le poids
propre à 1,5) ; **valeurs admissibles de service** : M_G + M_Q ≤ M_adm, coefficients 1 ; valeurs
« avec chape » seulement si la chape est collaborante, la classe exigée atteinte et l'épaisseur exigée par le fabricant
tenue (P-17, révisée le 11/11/2026 : M et V **séparément** — le catalogue Ergon ne publie que M_Rd avec chape, le
moteur juge alors M_Rd avec chape et V_Rd nu, et l'hypothèse le dit). La V_Rd du catalogue vaut en zone non fissurée :
là où une charge concentrée fissure l'élément, une ligne « zone fissurée » non vérifiée le dit et le cas est « À vérifier »
(24/12/2026, § 13). Hourdis « posés » : la torsion d'une charge hors de l'axe s'ajoute à l'effort tranchant (24/12/2026, § 13). La ligne de fissuration
(M_cr) compare le moment de service à SON maximum — au zéro de l'effort tranchant de service (coefficients 1), pas au
droit du maximum de calcul (lot DH, 16/12/2026 : sur l'exemple hourdis, M_G + M_Q lu en x_M passait de 39,0 à 38,9 kN·m
quand le maximum de calcul devint exact ; c'était le moment de service d'une autre section). Membrure : pression P/(aire efficace
+ diffusion à 45° dans la chape) ≤ `p_loc_adm` ; sans donnée : non vérifié si un répartiteur efficace
est présent, défaut « répartiteur exigé » sinon (P-5) — pour une charge LOCALE : ni un morceau de stock (kN/m²) ni une
charge nulle n'exigent de répartiteur (audit du 28/11/2026, PL-E05). Joints : effort transmis par les parts de
l'annexe C, vérifié si `joint_adm_kN_m` et `joint_longueur_m` sont renseignés (P-15). Fissuration :
information si M_cr est renseigné (P-11).

**Dalle et prédalle.** Par mètre : t_y = b + 2·h1 + h ≤ 0,8·l (le revêtement h1 compte aussi en POIDS, à
`gamma_revetement` = 25 kN/m³ : audit du 28/11/2026, PL-E08) ; b_v = t_y + 0,5·a ; b_m = t_y tant que
`k_flexion_heft240` est `None` (P-4, **très conservatif** sous charge concentrée, voir § 5) ;
superposition en créneaux, maximum sur la largeur ; résistances = formules de `poutre.py` inversées
(§ 2.1 de l'étude) sur la classe saisie ou la classe arrondie vers le bas de fck(t). Effets locaux
EN 1992-1-1 §6.7 et §6.4 à l'ELU avec γQ sur la charge concentrée (P-9) — ρl = √(ρly·ρlz), ρlz = 0,2·ρly (le
minimum que garantit la case « armature transversale ≥ 20 % », 0 sans elle : v_Rd,c = v_min) ; près d'un bord libre
(y = 0, y = B) l'aire chargée est coupée au bord, le contour de bord de la fig. 6.15 est retenu s'il est plus court que
l'intérieur et A_c1 reste dans le béton ; une filière dans le sens porteur est jugée sous chaque charge sur ce que le
profilé étale, a + 2c (audit du 28/11/2026, F5, PL-E07, F6, F7 ; 24/12/2026, § 13) ; des semelles à moins de 4d l'une de
l'autre se jugent aussi ensemble, sur le contour de leur enveloppe (24/12/2026, § 13) ; la flexion et le tranchant
par mètre restent en service (coefficients 1), méthode de l'application. Prédalle : largeur plafonnée à la prédalle si
joints non armés ou charge à cheval sur un joint (P-16) ; étais en place = portée de CALCUL réduite à l'entraxe des
étais — statique, largeurs efficaces et ressorts des filières (`portee_calcul`) — avec avertissement, et refus d'une
charge au-delà du premier étai (P-8 ; audit du 28/11/2026, F3 et PL-E01) ; chape non durcie = refus, quelles que soient
les charges, même sans charge (P-7 ; 24/12/2026, § 13).

**Statuts.** `ok`, `attention` (≥ 0,85), `nok` (> 1), `info`, `non_verifie` (paramètre à transcrire
absent), `refus`. Le statut global est `nok` dès qu'une ligne l'est ; `non_verifie` ne masque rien :
la liste `non_verifies` est rendue à part.

## 4 · Paramètres (`parametres.Parametres`)

| Champ | Défaut | Décision |
|---|---|---|
| `gamma_G`, `gamma_Q` | 1,35 · 1,5 | P-2 (02/11/2026) : ELU quand la résistance est une valeur de calcul — γG sur les poids propres, γQ sur les charges de chantier (hourdis Rd, effets locaux, filière, bande plastique du plateau) ; 1 et 1 avec une valeur admissible de service |
| `part_tranchant_element` | 1,0 | P-3 : part de la réaction d'appui d'une charge concentrée reprise en tranchant par l'élément chargé ; 1 = aucun partage par les joints (prudent : l'annexe C répartit la flexion, pas le tranchant près de l'appui) ; une part < 1 ne s'applique que si un voisin reçoit une part de l'annexe C, sinon la réaction reste entière (28/11/2026) |
| `k_flexion_heft240` | `None` → b_m = t_y | P-4, **à transcrire** du Heft 240 |
| `joint_adm_kN_m`, `joint_longueur_m` | `None` → non vérifié | P-15, **à transcrire** de l'EN 1168 |
| `gamma_c`, `alpha_cc`, `beta_poinconnement` | 1,5 · 1,0 · 1,0 | P-9 ; αcc de l'ANB belge à confirmer |
| `coef_vrd_max` | 0,4 (ν·fcd) | §6.4.5(3), coefficient à confirmer sur l'ANB ; `None` = contrôle u0 non fait |
| `seuil_attention`, `seuil_defaut` | 0,85 · 1,0 | affichage |
| `pas_lineaire`, `pas_surfacique`, `pas_balayage` | 0,25 · 0,30 · 0,10 m | discrétisation |

Les parts de l'annexe C ne sont pas un paramètre global mais une donnée du hourdis
(`parts_annexe_C = {0: part de l'élément chargé, 1: chaque premier voisin, …}`), fournies par le
bureau après transcription de la figure C.1 ; `None` = l'élément chargé porte tout.

**Le champ « Parts C.1 » du site** (lot DH, K4.2 ; décision du bureau du 16/12/2026 : les nombres à la française) s'écrit
`0:0,5 ; 1:0,25` — des couples « rang:part » séparés par « ; », la part à la virgule, telle que l'état la garde
(`operations.texte_parts_annexe_c`, jusqu'à six décimales comme un champ numérique). Il se lit avec « , » ou « . » comme
virgule décimale (`operations.lire_parts_annexe_c`) ; l'ANCIENNE écriture `0:0.5, 1:0.25` (couples séparés par « , »,
parts au point : celle de l'écran Streamlit et des notes enregistrées avant) reste lue, à l'identique — une note enregistrée
garde ses parts dans l'état (`{"0": 0.5, "1": 0.25}`) et s'ouvre et calcule sans changement. Un couple illisible est refusé,
nommé. Écart nommé avec l'écran Streamlit, qui lisait « 0:0,5 » comme {0: 0} (la virgule coupait le couple, en silence) :
`tests/test_charges_plancher_parite.py`.

**γG et γQ (décision du bureau du 02/11/2026)** : quand la résistance est une valeur de CALCUL, les efforts sont pris à
l'ELU avec γG = 1,35 sur les poids propres et γQ = 1,5 sur les charges de chantier (P-2 de l'étude) ; la note l'écrit en
page 2 sans y citer la décision ni sa date (lot DH, étape 3 : aucun repère interne dans une note) — c'est ici qu'elle
est écrite. Les deux valeurs sont composées à la virgule par `acier.formats.nb` au moment où la phrase de la méthode
s'écrit (`methode.SECTIONS`) ; `tests/test_audit_plancher.py` (PL-E14) lit la page 2 du PDF rendu.

**Une saisie se relit TELLE QUE SAISIE** (lot DH, K5.3c ; décision du bureau du 16/12/2026) — à l'écran, dans les
infobulles, les messages, la note et l'en-tête des vues : « L 7,325 m », « F1 = HEB 140 × 3,605 m », « h 200,5 mm »,
et non « 7,33 », « 3,60 », « 201 ». L'écran écrit par `C.saisie(x, nd, 3)` (au moins `nd` décimales, au plus trois) ;
le moteur et la note par `plancher/charges/ecriture.py` (`saisie`, `charge`), sa copie NOMMÉE bâtie sur
`acier.formats.nb`, que `tests/test_audit_plancher.py` lie à `C.saisie` valeur par valeur. Une résistance que le moteur
NOMME saisie (le catalogue d'un hourdis, M_cr, une valeur déclarée : clés `R_saisie` d'une vérification, `adm_saisie`
d'un élément) se relit de même. La charge d'un appui P·φ est la saisie P quand φ = 1, le produit sinon
(`ecriture.charge`). Les nombres CALCULÉS gardent la règle d'un résultat, même égaux à une saisie : le total de
l'en-tête (une somme), w_Q = q·b, la position et la charge d'une empreinte après répartition, les substitutions d'une
formule ; `tests/test_saisies_relues.py` les justifie par leur contexte (`JUSTIFIES`), jamais lieu par lieu. Une
longueur saisie en mètres et écrite en millimètres (h, d, chape) n'a pas d'écho pour cette garde : des états provoqués
de `tests/test_audit_plancher.py` la relisent (« d = 170,5 mm » au poinçonnement, qui écrivait « 171 »).

## 5 · Ce qui reste à transcrire avant un usage en production

1. **k du Heft 240** (largeur efficace en flexion) : sans lui, une charge concentrée sur une dalle
   est jugée sur t_y seul, ce qui multiplie le moment par mètre par un facteur de l'ordre de 3 à 5 par
   rapport à la largeur efficace réelle. Le moteur le dit dans une ligne d'hypothèse.
2. **Parts de la figure C.1 de l'EN 1168** : sans elles, aucun partage entre hourdis clavetés
   (conservatif pour l'élément chargé).
3. **Résistance du joint longitudinal** (EN 1168) : sans elle, l'effort transmis est calculé et la
   ligne est « non vérifié ».
4. **αcc et v_Rd,max** de l'ANB belge pour les effets locaux.
5. **Valeurs de catalogue** des hourdis : **le catalogue Ergon 2018 est transcrit** (11/11/2026, 7 profils, 53 types
   au menu : M_Rd, V_Rd,c, nature Rd, I, h, g, E, M_Rd avec 50 mm de chape C30/37 — `docs/beton/HOURDIS.md`). Restent
   ce qu'Ergon ne publie pas — **V_Rd,c avec chape** (le V nu s'applique), **M_cr**, **p_loc_adm** — et les catalogues
   des autres fabricants. Depuis le 11/11/2026 un cas neuf part du **SP 200-4X** du catalogue (la fiche générique « à
   renseigner » reste au menu ; un ancien fichier est complété des valeurs neutres, `etat.cas_neutre`).

## 6 · Tests

- `test_charges_plancher_diffusion.py` (39) : Heft 240, lignes d'influence, levier, parts annexe C,
  créneaux (plateau déterministe, fenêtre d'évaluation d'une bande sans re-concentration).
- `test_charges_plancher_repartiteurs.py` (23) : bande c itérée à la main, section en I à 2 % du
  catalogue sur tous les profilés, poutre sur ressorts (statique, rigide, souple, Σ R = Σ P, symétrie,
  erreurs), flexion de la filière.
- `test_charges_plancher_moteur.py` (98) : **copie tenue** des formules BA (les expressions de
  `poutre.py` retrouvées mot pour mot, inversions exactes, exemple de l'étude), classes et Ecm,
  natures et chape (P-17, et sa révision du 11/11/2026 sur un type Ergon : M avec chape et V nu, chape de 40 mm ou à
  25 MPa refusée, hypothèse nommée), §6.7 et §6.4 à la main, pipeline hourdis (P·L/4, levier, plateau avec
  bande plastique sous la pression ELU, chape, P-5, filière rigide et souple, annexe C, P-3, P-15,
  P-11, φ), **P-2** (poids propres dans les efforts : M_G et M_Q nommés, M_Ed = 1,35·M_G + 1,5·M_Q,
  V de même, nature service → coefficients 1, γG = γQ = 1 retrouve le service, l'ancien ÷ 1,5 refusé,
  fissuration en service), pipeline dalle et prédalle (P-4, P-16, P-8, P-7, effets locaux à γQ),
  refus (dont le hourdis sans M_Rd / V_Rd), taux par bande d'une dalle bornés par le taux global,
  balayage, dimensionnement (P-14), bibliothèque, JSON, **sections de moment** (le maximum de M_Ed
  cherché ENTRE la charge et la mi-portée, § 10), cas gelés `ref_chp.json` (régénérés le
  02/11/2026 sur la règle P-2, puis sur la correction des bandes, puis sur les sections au pas
  L/60 ; le 04/11/2026 quand les filières ont pris leurs profilés dans le catalogue
  `acier/donnees/profiles.json` — Iy et Wel calculés au lieu des valeurs arrondies de
  l'ancien `profiles_test.json`, écarts ≤ 0,1 % ; le 24/12/2026 sur les corrections du second audit, § 13), pureté.
- `test_audit2_plancher_moteur.py` (second audit, 24/12/2026) : une section par constat du § 13 — l'état du constat et son
  recalcul à la main (la docstring), ses bornes, une relation balayée sur plusieurs états, ce que l'écran, la fenêtre de
  calcul et la note en disent ; chaque contrôle rougit quand on retire sa correction (61 mutations).
- `test_audit_plancher.py` (69, audit du 28/11/2026) : une section par constat corrigé (§ 11), l'ancien et le nouveau
  résultat dans l'intitulé de chaque contrôle ; chaque contrôle rougit quand on retire sa correction (44 mutations).
- `test_charges_plancher_validation.py` (6, lot 4) : le script de validation croisée rend VALIDÉ en
  mode rapide (6 filières, 60 jeux de créneaux), ses figures sont produites puis retirées, le cas A
  tient le défaut des sections (maximum ni à la charge ni à mi-portée), le rapport daté et ses trois
  figures existent, le moteur n'importe ni scipy, ni matplotlib, ni streamlit.
- `test_charges_plancher_note.py` (52, lot 3) : deux pages A4 paysage sans débordement sur quatre
  cas (hourdis complet, dalle + étançon + stock, prédalle + file + grue araignée + filière en sens 2,
  refus), contenu de la page 1 (statut, η max, gouverne, familles, données, éléments, charges,
  vérifications groupées, conclusion, légende), plan et coupe peints depuis le SVG de l'écran (textes
  retrouvés, rien de l'interface), page 2 (sections de `methode.py` mot pour mot, bibliothèque et
  sources, balayage, à transcrire, cartouche), peintre (composition des transformations, texte
  vertical, motif, balise inconnue), groupement des lignes.
- `test_charges_plancher_ecran.py` (74, lots 2 et 3, AppTest sur l'application réelle) : navigation et
  tuile, composant du plan, « Données manquantes », onglets, source unique widgets → état → moteur
  et plan (M_Rd, L, hourdis / dalle / prédalle), engin de la bibliothèque et charges par appui
  (refus P-13 puis calcul, bandes teintées, semelles cliquables), plan → état (glisser, cote,
  sens, ±, fenêtres d'engin et de semelle, plateau, idem, filière, dupliquer / supprimer),
  répartiteur par l'onglet 3, proposition de filière, vues Coupe et Balayage, cas multiples,
  JSON aller-retour, fiches ajoutées (engin, plateau azobé, madrier sur champ, fiche de hourdis
  gardée depuis l'onglet Plancher et réappliquée), onglet Méthode (sections, bibliothèque,
  identification), bouton « 📄 Note » (PDF de deux pages produit, bouton de téléchargement,
  identification portée), étanchéité des clés.
- `test_recalcul_plancher_ecran.py` (48, second audit, 24/12/2026) : une section par constat du § 14 — l'état du constat refait à la
  main, des états tirés au sort, ce que l'écran, la fenêtre de calcul et la note en disent ; chaque contrôle rougit quand on
  retire sa correction.
- `tools/captures_plancher.js` : captures et mesures aux quatre largeurs (états vide, engin,
  plateau, clic, glisser, coupe, balayage, methode, note) — aucun débordement, plan visible, calcul
  abouti, plateau hachuré, fenêtre ouverte au clic sur une semelle, position changée au glisser,
  onglet Méthode lisible, bouton de téléchargement de la note apparu.

![Contrôles du lot 1](images/lot1_controle.png)

*Trois contrôles calculés par le moteur : a · partage d'une filière sur trois hourdis selon sa raideur
relative, de « tout sur un » à « trois tiers » ; b · balayage d'un rotatif le long de la portée ;
c · part efficace d'un plateau selon son épaisseur. Valeurs d'illustration.*

## 7 · Limites de la V1 (reprises de l'étude)

Deux appuis seulement ; filières à 0° ou 90° ; éléments supposés indépendants sous une filière
(conservatif pour le plus chargé) ; pas de chaîne d'étaiement entre étages (P-8) ; pas de
continuité ni de porte-à-faux ; prédalle avant chape refusée ; poinçonnement au sens EN 1992-1-1
réservé aux dalles et prédalles (pour un hourdis, la membrure se juge sur la donnée fabricant).

## 8 · L'écran (lot 2)

```
modules/charges_plancher.py   la vue Streamlit : barre d'outils du cas, plan, coupe, balayage, carte résultat,
                              quatre onglets (Plancher · Charges · Répartiteur · Hypothèses), détail, bibliothèque
plancher/charges/etat.py      l'ÉTAT (dict JSON, source unique) : cas multiples, fiches ajoutées ; construire() →
                              objets du moteur ; contexte_dessin() → plan ; appliquer_changements() ← plan
plancher/charges/dessin.py    le plan cliquable et glissable, la coupe sous un appui, le bandeau de balayage (SVG en mm)
plancher/charges/symboles.py  symboles d'engins en vue de dessus, au trait, À L'ÉCHELLE de leur fiche
tools/captures_plancher.js    captures et mesures PC 1440 / 1280, tablette 1024, téléphone 390 (états vide, engin,
                              plateau, clic, glisser, coupe, balayage)
tests/test_charges_plancher_ecran.py   harnais AppTest + état (source unique, plan → état, JSON, fiches)
```

`plancher/charges` reste **pur** (le test 10 du moteur le garde) : l'état, le dessin et les symboles
n'importent pas Streamlit ; seule la vue `modules/charges_plancher.py` le fait.

**Organisation** (étude § 7, maquette « digeste ») : à gauche le **plan** — appuis A et B en trait
épais, bords libres fins avec une poignée ○ qui change le sens porteur, cote L cliquable, poignées
± du nombre de hourdis, bandes teintées seulement à partir de 85 % (orange) et au-delà de 100 %
(rouge), taux et famille gouvernante **hors du dessin**, engins dessinés à l'échelle de leur fiche,
semelles et étiquettes « P2 · 95 kN », plateaux hachurés avec leur aire efficace en pointillé bleu,
filières, échelle graphique ; sous le plan, la **coupe** sous l'appui sélectionné (éléments voisins,
couche de compression, plateau, semelle, charge, diffusion à 45°). À droite la **carte résultat**
(pastille, une phrase « Flexion · H7 — 343 % », barres par famille, lignes non vérifiées,
« Proposer une filière », « Balayer la position »), puis les quatre onglets. En bas, le détail des
vérifications par élément et par famille.

**Ce qui se règle sur le plan** (composant partagé `acier/composants/svg_cliquable`, retours en mm) :
glisser un engin, une charge, un plateau, une filière ; clic sur un engin (angle, charges par appui,
dupliquer, supprimer), sur une semelle (répartiteur : aucun, plateau, filière, « idem tous les
appuis »), sur un plateau (même fenêtre, et le plateau se décale), sur une filière (élément,
longueur, orientation), sur la cote L, sur les poignées ± et ○. Grammaire des clés :
`<objet>:<réf>.<champ>` avec objet ∈ engin · charge · rep · fil (`dessin.py`, en-tête). Tout retour
passe par `etat.appliquer_changements`, qui écrit dans le cas ; les widgets des onglets (clés
`chp_w_…`) sont des **vues** du même état, relues dès qu'il change par ailleurs.

**Bibliothèque extensible** (exigence du 02/11/2026) : la fenêtre « Ajouter depuis la bibliothèque »
pose un engin de `plancher/donnees/engins.json` ou une **fiche ajoutée** (nom, type d'appuis,
silhouette, appuis avec positions, empreintes, charges, φ, source) ; l'onglet Répartiteur accepte un
**nouvel élément** (plateau ou filière : matériau, f, E, masse, dimensions, profilé du catalogue ou
rectangle b × h posé sur champ — plateau azobé, madrier C24, profilé, plaque de grue) ; l'onglet
Plancher garde les valeurs saisies d'un hourdis comme **fiche du catalogue** (« ＋ Fiche de
hourdis », P-1 : un catalogue transcrit sert de défaut, le bureau indique les siennes). Les fiches
ajoutées voyagent avec la note (son fichier `.stab`). *28/12/2026 (migration, étape 4)* : le
fichier JSON de l'ancien écran (`💾 Enregistrer` / `📂 Ouvrir`) et son lecteur sont retirés.

**Deux décisions d'écran prises le 02/11/2026, chacune tenue par un test :**

- les quatre étapes sont des **onglets à libellé fixe**, pas des expanders au titre résumé : un
  expander dont le titre change se referme à chaque saisie qui le change (Streamlit le remonte), ce
  qui coupait la saisie des charges par appui ; le résumé vit en tête de chaque onglet ;
- `diffusion.max_creneaux` nomme le **premier** plateau maximal à 1e-9 relatif près : la valeur
  d'un plateau n'est jamais plate au bruit numérique, et le cas gelé `dalle_etai` donnait
  « y = 3,65 m » sous numpy 2.4 et « y = 3,90 m » sous numpy 2.5 pour la même valeur. Le cas gelé
  a été réécrit sur la valeur déterministe (révision du 02/11/2026).

Textes du plan : constants à l'écran quelle que soit la taille du plancher (facteur k sur les tailles
de police et d'étiquette au-delà d'un plan de référence de 11,4 m de large) ; sur téléphone, le
plan garde une largeur minimale lisible et le conteneur du composant défile horizontalement.

L'onglet **5 · Méthode** porte les sections de `plancher/charges/methode.py` (mêmes textes que la
page 2 de la note), les références, ce qui reste à transcrire, la bibliothèque livrée avec ses
sources et l'identification de la note (projet, partie, indice). Le bouton **📄 Note** de la barre
d'outils produit la note du cas actif puis offre son téléchargement.

![Écran PC](images/ecran_pc.png)

*PC 1440 : télescopique rotatif posé depuis la bibliothèque, charges d'essai par appui, plateau
600 × 600 × 20 sous P2. Les valeurs de résistance (M_Rd 60 kN·m, V_Rd 80 kN) sont des valeurs
d'ESSAI du harnais, pas un catalogue.*

![Écran tablette](images/ecran_tablette.png)

*Tablette 1024 : le plan tient dans sa colonne (largeur minimale 440 px), textes à 9 px.*

![Écran téléphone](images/ecran_telephone.png)

*Téléphone 390 : mêmes fonctions, colonnes empilées, plan défilant dans son cadre.*

## 9 · La note PDF (lot 3)

```
plancher/charges/note.py      la note : page 1 CALCUL, page 2 MÉTHODE ET DÉTAIL (kit ndc_pdf, palette Encre,
                              mêmes marges et polices que les notes d'assemblage) ; generer_note(etat, cas, infos)
plancher/charges/peintre.py   le sous-ensemble SVG de dessin.py et symboles.py peint sur le canevas reportlab
plancher/charges/methode.py   les sections de méthode, les références, la liste « à transcrire »
tests/test_charges_plancher_note.py
```

**Page 1 · CALCUL.** Bandeau : bureau, titre avec le type de plancher, projet · partie · cas, date ·
indice ; pastille (CONFORME, CONFORME · ATTENTION, NON CONFORME, DONNÉES MANQUANTES), η max, famille
et objet gouvernants, taux par famille, lignes non vérifiées ; deux lignes de données (plancher ;
charges et répartiteurs). Trois colonnes : le **PLAN** et la **COUPE** tels qu'à l'écran, peints depuis
le MÊME SVG (source unique, R2) sans poignées ni invites de clic (`ctx["impression"]`), puis les
**HYPOTHÈSES** du moteur (y compris ses notes P-4, P-8, P-16, chape) ; le tableau des **ÉLÉMENTS**
(M_Ed, M_Rd, η_M, V_Ed, V_Rd, η_V — les douze pires si plus de treize) et celui des **CHARGES**
(engin et ses appuis, étançons, files, stocks, répartiteur de chaque appui) ; le tableau des
**VÉRIFICATIONS** (plateaux, filières, effets locaux, joints, fissuration) et la **CONCLUSION**.
Les empreintes d'une charge discrétisée (« S1.3.7 ») et les éléments sous une filière (« F1 →
H3 ») donnent UNE ligne, la pire, comptée (« local ×32 ») — un stock de 32 empreintes écrivait 96
lignes d'effets locaux. Pied de page : légende P-2 / P-3 et notations.

**Page 2 · MÉTHODE ET DÉTAIL.** Les sections de `methode.py` (charges et combinaisons,
répartiteurs, hourdis, dalle et prédalle, ce que l'outil ne fait pas), la **bibliothèque utilisée**
avec la source de chaque fiche (gabarit d'engin et ses appuis, plateau, filière, hourdis), le
**balayage** de position s'il y a un engin, ce qui reste **à transcrire**, et le cartouche (cas,
plancher, charges, répartiteurs, date · indice, échelle du plan). La case CHARGES du cartouche écrit
les repères et leur nature (« E1 engin · T1 étançon · S1 stock ») quand ils tiennent dans la case,
sinon les repères seuls (`Calcul.charges_courtes`) : un libellé court, toujours entier — la liste
complète est au tableau des charges de la page 1 (lot DH, constat de relecture du 18/12/2026 : la case
coupait son texte au 70e caractère, sans « … » ; seul le nom du cas, un champ libre, s'y abrège).

**Peintre SVG → reportlab.** Pas de svglib ni de cairosvg dans l'environnement : `peintre.py` rend
le sous-ensemble émis par les dessins (rect, circle, line, polygon, polyline, text, g avec
translate · rotate · matrix · scale composés, fill / stroke / dasharray / opacity, text-anchor,
font-weight) ; les motifs de hachures deviennent des aplats clairs, les textes sont posés à
l'endroit avec l'angle de la matrice courante (un `rotate(-90)` donne un texte qui monte), les
traits sont pris en points, bornés. Le test retrouve dans le PDF les textes du plan (« L = 7,20 m »,
« P2 · 95 kN ») et rien de l'interface.

**Deux défauts trouvés par la note le 02/11/2026, corrigés et tenus par un test :**

- `diffusion.max_creneaux` recevait la bande d'affichage comme plancher : une empreinte hors de la
  bande, « tronquée » à une largeur nulle, y était concentrée sur 1e-9 m — des taux de 10⁹ % sur les
  bandes non chargées d'une dalle (visibles aussi à l'écran dès qu'une dalle portait une charge).
  La fonction prend désormais une `fenetre` d'évaluation distincte du plancher ; cas gelés régénérés ;
- le groupement des lignes de la note fusionnait deux vérifications distinctes d'une même filière
  (flexion, ressort qui tire) : seules les lignes « sous <charge> » se groupent.

Les textes de méthode sont écrits une fois (`methode.py`) et lus par l'onglet Méthode et par la
page 2 : le test de la note retrouve un fragment de chaque section mot pour mot, celui de l'écran
aussi.

## 10 · Validation croisée (lot 4)

```
tools/validation_charges_plancher.py              le script : cinq contrôles, rapport daté, trois figures
docs/validation/charges_plancher_validation_2026-11-02.md   la MESURE (ne se réécrit pas)
docs/validation/figures/plancher_validation_{A_roue,C_dalle,D_filiere}.png
tests/test_charges_plancher_validation.py         le script en mode rapide, VALIDÉ exigé
```

Cinq contrôles, chacun par une méthode qui **ne passe pas par le moteur** (numpy et matplotlib, hors
chemin de production — le moteur reste pur, le test le vérifie) :

| Cas | Ce qui est vérifié | Méthode indépendante | Écart mesuré |
|---|---|---|---|
| A · une roue sur un hourdis | M_Ed, son abscisse, V_Ed, η_M, η_V de H3, M_Ed d'un élément non chargé | M_Ed = 1,35·M_G + 1,5·M_Q sur 7 201 sections ; statique | ≤ 3·10⁻⁵ % (abscisse : 3 mm) |
| B · un stabilisateur sur tôle à cheval sur deux hourdis | bande plastique c, aire efficace, pression de service, part de H3, M_Ed de H3 = M_Ed de H4, V_Ed | point fixe c = t·√(f/(3·p_Ed)) sous la pression ELU, règle du levier, moments | 0 |
| C · un Manitou sur une dalle de 20 cm | M et V par mètre en service, abscisse, §6.7 F_Rdu et γQ·P, §6.4 v_Ed et v_Rd,c | Heft 240 réécrit (t_y, b_v), quatre roues superposées sur une grille transversale de 5 mm, formules depuis la norme | ≤ 2·10⁻¹³ % |
| D · filière sur ressorts | réactions, moment maximal, flèches aux nœuds de 24 configurations tirées au sort | éléments finis d'Euler-Bernoulli, Hermite cubique, 400 éléments | ≤ 0,003 % |
| E · créneaux | maximum sur la largeur et dans une fenêtre de bande, 300 jeux tirés au sort | évaluation exhaustive aux arêtes | 0 |

Les cas A à C emploient des résistances d'ESSAI (M_Rd 60 kN·m et V_Rd 80 kN par hourdis ; dalle de
20 cm à 524 mm²/m), pas un catalogue : ils valident les efforts, les largeurs efficaces, les
répartiteurs et les effets locaux, pas une valeur de fabricant.

**Un défaut NON CONSERVATIF trouvé par le cas A, corrigé le 02/11/2026 et tenu par deux tests.**
Le moteur n'évaluait le moment d'un hourdis qu'aux abscisses des charges et à mi-portée. Or, sous
une charge concentrée hors du milieu, le maximum de M_Ed = 1,35·M_G + 1,5·M_Q tombe ENTRE la
charge et la mi-portée dès que la pente du réparti à la charge, w_Ed·(L/2 − a), dépasse celle du
terme concentré, γQ·φ·P·a/L : sur le cas A (roue de 12 kN, φ 1,4, à 2,00 m d'une portée de 7,20 m
sous 2,90 + 1,00 kN/m²), 71,08 kN·m en x = 2,52 m contre 70,19 à la charge — **−1,3 %**. Le moteur
a ensuite regardé une grille au pas L/60 ; sur les cas gelés, M_Ed monte jusqu'à +3,2 % et deux statuts
passent d'« ok » à « attention ». Le verrou du moteur emploie un cas dont l'optimum analytique
x* = L/2 − γQ·φ·P·a/(L·w_Ed) est intérieur ; le test de validation exige que le cas A ne culmine ni à la charge
ni à mi-portée.

**Le maximum exact (16/12/2026).** La grille au pas L/60 manquait encore le sommet tombé entre deux de ses points
(jusqu'à w·(L/120)²/2, +0,028 %). Le moteur évalue désormais M aux charges, aux appuis et, intervalle par intervalle
entre deux charges, là où l'effort tranchant s'annule (`diffusion.abscisses_moment_max`, `verification._sections`) : sur
chaque intervalle M est une parabole de courbure −w, son maximum est à un bout ou à ce zéro — EXACT. Pour un hourdis,
c'est le V de la combinaison dont on prend le maximum (γG·w_g + γQ·w_q et les charges de FLEXION de l'élément), pas le
tranchant vérifié (qui porte la part P-3). Pour une dalle, M_Ed est le maximum sur x d'un maximum sur y (les
créneaux) : le zéro est celui de CHAQUE bande de y où l'ensemble des créneaux présents ne change pas
(`diffusion.bandes_creneaux`), pas celui de la somme des charges — deux charges de 10 kN en (1 ; 0,75) et (5 ; 3,25)
sur une dalle de 6 × 4 m (w = 10 kN/m², b_m = 1 m) donnent 1 805/36 = 50,139 kN·m/m, la grille et le zéro de la
somme 50,133. Sur les cas gelés, M_Ed monte au plus de +0,015 % (`tests/ref_chp.json`).

Ce que la validation **ne couvre pas** : les formules béton armé de l'application (reproduites, pas
jugées), le coefficient k du Heft 240 en flexion, les parts de l'annexe C et la résistance du joint
(non transcrits, § 5), les valeurs de catalogue, et les deux décisions du bureau (P-3, éléments
indépendants sous une filière) qui sont des choix, pas des mesures.

**Registre.** Le module est inscrit dans l'application : page « Charges sur plancher » dans
`streamlit_app.py`, tuile de la rangée Béton dans `modules/accueil.py` (le harnais d'écran les
contrôle tous deux) ; ses documents sont ce fichier, l'étude `CHARGES_PLANCHER_ETUDE.md` et la
mesure datée de `docs/validation/`.

## 11 · Audit du 28/11/2026

Un audit indépendant du module (formules, écran, note), chaque constat revu par un vérificateur adverse, les graves par
un second. Chaque constat retenu a été **reproduit sur le code** avant d'être corrigé ; chaque correction est tenue par
`tests/test_audit_plancher.py` (une section par identifiant, l'ancien et le nouveau résultat dans l'intitulé du contrôle),
et **chaque contrôle rougit quand on retire sa correction** : 44 mutations, une correction retirée à la fois sur une copie
du dépôt, toutes rouges dans la section de leur identifiant. Les cas gelés `tests/ref_chp.json` ne changent pas (aucune
correction ne touche leurs configurations : part P-3 = 1, plateaux centrés, filières sous leurs charges, charges loin
des bords, prédalle sans étais) ; la parité avec l'écran Streamlit reste au bit près (même moteur des deux côtés).

### 11.1 Ce qui a été corrigé, les défauts non conservatifs d'abord

| Id | Défaut | Avant → après (cas chiffré) |
|---|---|---|
| F1 | Filière : la charge était posée à l'abscisse de la filière quelle que soit sa position (en travers : seul y était contrôlé ; dans le sens porteur : rien) | étançon de 60 kN en x = 3,6, filière déplacée en x = 0,5 : 106,4 % sans message → refus « hors de la filière » ; moteur, charge en 3,0, filière en 0,5 : 12,9 % → refus |
| PL-E04 | Balayage : les filières restaient en place pendant que l'engin se déplaçait (enveloppe plate, positions dites admissibles à tort) | MRT 2150, 4 × 30 kN, quatre HEB 140 : point x = 2,35 à 132,5 % (plat) → 128,0 % = calcul direct de l'engin et de ses filières placés en 2,35 ; une filière qui porte aussi une autre charge reste en place (un pied qui la quitte est un refus) |
| PL-E02, F2 | Plateau décalé : la résultante partait avec le plateau, sans borne ; c plafonné comme pour un plateau centré | tôle 600 décalée de −3,3 m : 98,7 % « conforme » → refus ; étançon en y = 4,5, Δy = 0,2 : 221,3 % → 291,9 % (= centrée) ; x = 1,0, tôle 800, Δx = −0,325 : 150,7 % → 192,6 % ; aire efficace dans (A − 2·abs(Δx)) × (B − 2·abs(Δy)), dessinée sous la semelle |
| F3, PL-E01 | Prédalle étayée : la statique prenait l'entraxe des étais, mais les largeurs efficaces et les ressorts la portée entière ; une charge au-delà du premier étai recevait un moment négatif | L = 7,2, étais à 3,6, 30 kN en x = 3,0 : V_B 21,11 → 49,26 kN/m ; L = 5, étais à 2,5, 40 kN en x = 3,75 : 80,2 % « attention » → refus ; x = 2,4 : 34,9 % → 120,9 % ; HEB 200 sous 80 kN : 90,8 % → 116,4 % ; L_ét > L : refus |
| F4, PL-E03 | P-3 : avec une part < 1 sans voisin qui reçoive une part (hourdis posés, parts absentes, « 0:1 », un élément), (1 − part)·P n'était porté par aucun élément | étançon de 100 kN, part 0,7 : Σ réactions 70 → 100 kN ; parts « 0:1 », 100 kN en x = 0,5 : V_Ed de H4 120,40 → 162,28 kN ; ligne d'hypothèse du moteur ; l'alerte rouge du site retirée |
| F5, PL-E07 | Poinçonnement : ρl pris dans le seul sens porteur | As 1 571 mm²/m, d 170, C30/37 : v_Rd,c 0,726 → 0,556 N/mm² ; As 1 005 : 0,626 → 0,542 (v_min) ; case « armature transversale » décochée : v_min |
| F6 | Poinçonnement et pression localisée près d'un bord libre : contour et aire de diffusion d'une charge intérieure | roue 300 × 250 à 25 mm du bord : u1 3 236 → 1 918 mm, taux 26,5 → 47,5 % ; F_Rdu 2 598 → 2 121 kN |
| F7 (en partie) | Poinçonnement des morceaux d'une filière dans le sens porteur : un contour complet par morceau | 250 kN sur une HEB 140 de 1,2 m : 26,4 % → 84,5 %, et le même taux quel que soit le pas de découpage (avant 12,2 % au pas de 0,10 m) |
| PL-E08 | Dalle : le revêtement h1 élargissait la diffusion sans compter en poids ; aucune borne haute | L = 5, q = 1, h1 = 80 mm : M 18,75 → 25,00 kN·m/m ; h1 borné à 2 m |
| PL-E05 | Hourdis sans p_adm (tout le catalogue Ergon) : chaque morceau d'un stock, et une charge nulle, « répartiteur exigé » | stock de 0,5 kN/m² sur SP 200-4X : non conforme → conforme à 83 % ; un étançon de 40 kN sans répartiteur reste « répartiteur exigé » |
| F10, PL-E09 | Parts de l'annexe C renormalisées en silence | « 0:0.6 ; 1:0.3 ; 2:0.1 » (somme 1,4) : l'élément chargé portait 0,43 → refusée ; « 1:0.25 », « 0:1 ; 3:1 », « 0:0.1 ; 1:0.45 » refusées (rang 0 obligatoire, rangs consécutifs, parts non croissantes, p0 + 2·Σpk = 1 à 1 % près) |
| F11 | Nature « service » choisie sur un type du catalogue Ergon (valeurs Rd), en silence | 133 % → 93 % sans message → message rouge « Nature des valeurs » |
| F12 | Libellés M_Ed / M_Rd figés dans la note (même pour une dalle jugée contre M_adm) et M / M_adm figés dans la vue Détail ; la ligne de données de la note montrait M_Rd nu | une fonction `methode.libelles_efforts(type, nature)` ; SP 200-4X avec 50 mm de chape C30 : « M_Rd 51,0 » → « M_Rd 66,0 kN·m (M avec chape, V nu) » |
| PL-E12 | γG, γQ acceptés entre 0 et 1 ; γs et fyk sans borne utile | γ = 0,1 : taux 80 % → 5,8 % accepté → refusé (au moins 1 ; γ = 1 reste admis) ; γs ≥ 1 ; fyk ≤ 600 MPa |
| PL-E13 | Étançon sur le bord y = B : le bloc « Étançons » perdait son élément et son taux | « — » → « porté par H8 », 291,9 % |
| PL-E16 | Une valeur NaN (requête forgée) passait la borne puis plantait le résultat | trace Python → « Nombre illisible », note intacte (dans `api_web/plancher._lire` ; la même garde manque à `api_web/commun.lire_nombre`, commun à tous les modules) |
| PL-E18 | Fiche MRT 2150 : « semelles aux coins de l'emprise » alors que les positions (±2,35 ; ±2,52) m ne reproduisent pas l'emprise citée de 5,55 × 5,19 m | la note de la fiche écrit les positions, l'écart et « à confirmer sur la fiche du constructeur » (les positions ne sont pas changées : la brochure n'est pas dans le dépôt, et les cas gelés les emploient) |
| F13 | Fenêtre d'un élément chapé : « γ_c » pour le poids volumique de la chape (γ_c est le coefficient du béton, 1,5) | « (g + γ_b·e)·b », 25 lu dans `Chape.gamma` |
| PL-E14 | Note PDF : « y = 3.74 m », « γQ = 1.5 », « 100% », « clavetes », « .. », « DONNÉES MANQUANTES » pour un refus P-7, « tranchant 100 % » écrit en dur | la mise à la française de l'écran devient `methode.a_la_francaise`, source unique de l'écran, de la vue Détail et de la note ; « clavetés » ; « HORS PÉRIMÈTRE » pour un refus qui n'est pas une donnée absente ; la légende lit la part du tranchant retenue. **RÉCIDIVE** (lot DH, 18/12/2026) : la page 2 imprimait encore « γG = 1.35 et γQ = 1.5 » — la méthode n'y passait pas par le convertisseur, et le contrôle relisait le convertisseur sur une phrase recopiée. Corrigé à la SOURCE : le moteur compose ses textes à la virgule (`acier.formats.F` et `nb`) ; `a_la_francaise` reste un filet qui ne change plus rien (contrôlé) ; le contrôle lit le PDF rendu (pages 1 et 2 de trois notes, la règle du point des gardes) |
| PL-E15 | Fichier non JSON : message de Python en anglais ; « proposer une filière » sans appui en défaut : « (0 essais) » | « Fichier illisible : ce n'est pas un fichier JSON… » ; « Aucun appui en défaut : rien à proposer. » (sur le site : `operations.py` reste mot pour mot l'écran d'origine) |
| PL-E19 | Texte P-3 « sans partage par les joints » même quand 30 % partaient aux voisins | « 70 % … les 30 % restants aux voisins selon les parts de l'annexe C » ; part 1 : le texte d'origine, « 100 % » composé à la source (lot DH, K4.2 : les cas gelés `ref_chp.json` suivent) |

Où vit chaque correction : `plancher/charges/modele.py` (`portee_calcul`, `raideur`, `rho_ly` / `rho_lz` / `rho_l`,
`gamma_revetement`), `plancher/charges/resistances.py` (`contour_u1`, bornes de bord de `poinconnement` et
`pression_localisee_Rd`), `plancher/charges/verification.py` (filière, plateau, P-3, P-5, étais, `geometrie_locale`,
`effets_locaux_dalle`, `_locaux_dalle`, balayage), `plancher/charges/methode.py` (`a_la_francaise`, `libelles_efforts`,
texte P-3), `plancher/charges/note.py`, `plancher/charges/etat.py` et `dessin.py` (aire efficace sous la semelle),
`plancher/donnees/engins.json`, `api_web/plancher.py`, `api_web/dessin_plancher.py`. Le moteur embarqué
(`site/web/moteur/moteur.zip`) est à reconstruire : ces fichiers y sont expédiés.

Contrôles existants qui ont SUIVI le changement (ils décrivaient l'ancien calcul) : `tests/test_api_web_plancher.py`
§ 6 bis (Σ réactions P-3 = 100 kN et plus d'alerte ; l'exemple « dalle » passé en prédalle étayée à 2,5 m est un refus,
l'« attention » P-8 se contrôle avec des étais à 4,2 m) et § 3 (γG = −1 : « au moins 1 » au lieu de « strictement
positif ») ; la photo `tests/reference_refonte/plancher.json` regelée (v_Rd,c de l'exemple dalle 0,576 → 0,542 N/mm²,
texte P-3 de la méthode), la raison écrite dans la photo ; `tests/test_note_plancher.py` lit le libellé d'un refus dans
`note.libelle_statut` (« HORS PÉRIMÈTRE » pour le refus P-7 de l'exemple prédalle) et y attend l'objet gouvernant écrit
à la française (« y = 3,74 m »).

### 11.2 Choix à trancher par le bureau

Les constats ci-dessous ne sont PAS codés : soit ils demandent une méthode, un paramètre ou une lecture du bureau, soit
leur correction change les cas gelés `tests/ref_chp.json` (une référence : la regeler est une décision). Chacun avec son
effet mesuré sur le code du 28/11/2026.

- **PL-E06 · Dalle : moment de SERVICE comparé à As·fyd·0,9d.** La méthode de l'application (P-10) compare M_G + M_Q
  (coefficients 1) à As·fyd·0,9d, alors que la même note juge les hourdis à l'ELU (P-2). Le défaut mesuré le 28/11/2026
  (exemple « dalle » du site, 49,90 ≤ 52,22 kN·m/m, 95,6 % conforme, pour 139 % à l'ELU) venait du γs = 1,15 : le
  « coefficient acier ELS » des Dalles, des Poutres, des SAF et des grues est 1,5, et le plancher le prend depuis le
  24/12/2026 (§ 13, CROI-10). Le même exemple (A_s 785 mm²/m), poids des tôles compté : 50,90 pour 40,03 kN·m/m, **127 % non conforme** ; à
  l'ELU avec le même bras de levier, 1,35 × 16,56 + 1,5 × 34,34 = 73,87 pour 52,22, **141 %**. Reste à décider : garder
  P-10 (service, comme ces quatre modules), ou comparer γG·M_G + γQ·M_Q à As·(fyk/1,15)·z, comme les hourdis Rd.
- **F9 · αcc = 1,0 pour le §6.7 et v_Rd,max**, alors que `beton/bibliotheque/feu.py` déclare 0,85 « de l'annexe belge ».
  Exemple « dalle » : F_Rdu 15 100 → 12 835 kN (−15 %), v_Rd,max 4,22 → 3,59 N/mm² ; le taux du cas, celui de la flexion, ne
  bouge pas. À décider : la valeur de l'ANB, puis UNE source pour tout le dépôt, liée par un test.
- **PL-E10 · Écran « Conforme », note PDF « CONFORME · ATTENTION » entre 85 et 95 %.** Étançon de 40 kN en (0 ; 4,2) sur
  une tôle 600 : moteur « attention » à 92,9 %, écran du site « Conforme » (seuil du site, 95 %), note « CONFORME ·
  ATTENTION ». À décider : une règle commune (le seuil du site dans la note, ou l'« attention » du moteur à l'écran).
- **PL-E11 · Un type du catalogue modifié garde son nom et sa source.** SP 200-4X avec M_Rd = 120 : la note imprime
  « Hourdis SP 200-4X … M_Rd 120,0 kN·m » et la source « Ergon p. 30 » (le catalogue dit 51) ; taux 80,1 → 34,0 %. Une
  fiche du fichier peut reprendre le nom d'un type livré (voulu : `bibliotheque.types_hourdis`). À décider : marquer
  « (modifié) » le type dont une valeur diffère du catalogue, et refuser un nom de type livré pour une fiche. (La nature
  contraire au catalogue est, elle, dite en rouge depuis F11.)
- **PL-E17 · Proposition de filière : la plus courte d'abord** (P-14, ordre écrit). SP 265-6X, étançon de 60 kN au
  centre de H4 (201,8 %) : IPE 750x196 × 2,40 m proposée (472,5 kg, pire taux 99,99 %) alors qu'une IPE 400 × 4,80 m
  (environ 318 kg, 89 %) tient. À décider : trier par masse totale toutes longueurs confondues. (Depuis le 24/12/2026 le poids
  de la filière compte : la proposition est une IPE 330 × 4,80 m, 97,3 %, § 13 ; l'ordre, lui, n'a pas changé.)
- **F7 (le reste) · Poinçonnement des morceaux d'une filière EN TRAVERS et d'une file d'étais — CORRIGÉ le 24/12/2026 (§ 13,
  BOIS-23).** Le même défaut que la filière dans le sens porteur (un contour complet par morceau). Mesure du 28/11/2026 :
  HEB 140 de 3 m en travers sous 250 kN, dalle 200/170, As 785 : 39,7 % par morceau → 48,3 % sur l'emprise. Reste une
  décision d'écran : pour une file d'étais, la semelle réelle de chaque étai disparaît dans la ligne ; saisir l'entraxe et
  la semelle des étais.
- **F8 · Prédalle à joints non armés (P-16) : la largeur plafonnée reste centrée sur la charge et franchit le joint.**
  Tronquer au joint comme à une rive change le cas gelé `predalle_etais_filiere`, et la lecture de P-16 est à confirmer.
  Mesure : prédalle L 6, joints non armés, étai de 50 kN en x = 3, y = 2,30 (à 0,10 m du joint) : 236,79 → 295,23
  kN·m/m (+25 %). À décider : « plafonnée ET tronquée au joint » (et le partage d'une charge à cheval par le levier).
- **F14 · Dalle : taux de chaque bande évalué à l'abscisse du maximum GLOBAL.** Le verdict est juste ; le taux affiché
  d'une bande peut être sous-estimé. Chercher le maximum propre de chaque bande change les cas gelés `dalle_etai` et
  `predalle_etais_filiere` (leurs `elements`). Mesure : dalle L 5, charges de 12 kN en (2,5 ; 1,5) et 11 kN en
  (0,8 ; 7,5) : bande B8 31,32 → 33,43 kN·m/m (60,0 → 64,0 %). À décider : regeler.
- **Restes nommés des corrections faites** (non codés, à confirmer) : le poids volumique du revêtement h1 (25 kN/m³,
  comme la chape d'un hourdis ; 22 pour un mortier) ; ρlz = 0,2·ρly faute de saisie — un champ « As transversale »
  rendrait la valeur réelle d'un treillis carré, et d_eff = (dy + dz)/2 (non pris : d du sens porteur, environ −6 % sur
  v_Ed) ; u0 de bord (§6.4.5(3), le nu au bord) et A_c1 homothétique (§6.7(1)) ; la diffusion dans la chape d'un hourdis
  coupée au bord libre (membrure) ; le décalage d'un plateau imprimé dans la note ; la ligne des étais dessinée sur le plan.
  (La filière dans le sens porteur qui ramenait la résultante au centre est corrigée depuis le 24/12/2026, § 13.)

### 11.3 Constats incertains ou écartés

Aucun : les 33 constats du lot ont été confirmés par la vérification adverse (28 à corriger, 5 choix de modèle).

## 12 · Lot DH, étape 4 — décision du bureau du 19/12/2026

**Les repères internes sortent de l'écran et de la note (K2.6).** Les décisions P-1 à P-17 de l'étude
(`CHARGES_PLANCHER_ETUDE.md`, § « Décisions », P-1 à P-17) restent écrites ICI et dans l'étude ; aucun texte affiché
(note PDF, écran, infobulle, message) ne cite plus « (P-n) », « l'application », « l'outil », « module Poutre »,
« module Âge du béton », « module Charges sur plancher », ni un chemin de fichier (`acier/donnees/profiles.json`). La
phrase entière a été récrite en une fois, son sens gardé :

| Décision | Ce que la phrase dit désormais, sans le repère |
|---|---|
| P-1 | les résistances du catalogue, « dans leur nature (calcul ou service) » |
| P-2 | γG = 1,35 sur les poids propres, γQ = 1,5 sur les charges de chantier, à l'ELU ; coefficients 1 en service |
| P-3 | « Effort tranchant : 100 % de la réaction d'appui de chaque charge concentrée reste sur l'élément chargé… » |
| P-4 | b_m = t_y tant que k n'est pas transcrit (très conservatif sous charge concentrée) |
| P-5 | pression locale admissible du fabricant ; sans elle, un répartiteur efficace est exigé |
| P-7 | chape non durcie : pas de calcul, tables d'étaiement du fabricant (24/12/2026 ; avant : « ni engin ni étai ») |
| P-8 | étais en place : portée réduite, report sur l'étage inférieur non modélisé |
| P-9 | effets locaux EN 1992-1-1 §6.4 et §6.7 à l'ELU, γQ sur la charge |
| P-11 | moment de fissuration : une ligne d'information en service |
| P-13 | la charge par appui se relit sur le tableau de stabilité du constructeur pour l'opération prévue |
| P-14 | une proposition affiche le pire taux du système |
| P-15 | joint longitudinal vérifié quand sa résistance est transcrite de l'EN 1168 |
| P-16 | largeur plafonnée à la prédalle, charge à cheval sur un joint |
| P-17 | valeurs « avec chape » seulement si la chape est collaborante et atteint la classe et l'épaisseur exigées |

« Méthode de l'application (module Poutre) » devient « contraintes admissibles (αb, μ, τadm,I) » ; le titre « Ce que
l'outil ne fait pas (V1) » devient « Ce que le calcul ne couvre pas ».

**Les nombres (reliquats 16, 38, 15, 50 ; R8).**
- Les milliers à l'espace fine et le signe « − » : `ecriture.resultat` (note, plan, opérations — trois formateurs à
  l'espace ordinaire et au trait d'union avant) ; `ecriture.saisie` est l'écrivain du moteur (`acier.ecriture.saisie`),
  et sa liaison avec `api_web.commun.saisie` est STRICTE, signe compris (`tests/test_audit_plancher.py`).
- Une dimension « a × b (× c) unité » s'écrit d'un tenant, par `ecriture.dimension` (l'insécable autour de « × » et
  devant l'unité).
- L'écran d'origine (`modules/charges_plancher.py`, qui n'est pas modifié) garde son écriture : `_fmt` (espace
  ordinaire, trait d'union, un demi arrondi au pair, « -0,00 ») et l'espace ordinaire autour de « × ». ÉCART NOMMÉ,
  tenu par `tests/test_charges_plancher_parite.py` : l'écran y est rejoué avec l'écrivain du site, ses insécables
  ramenées à l'espace ordinaire, et tout autre écart rougit. Au site, un demi s'arrondit vers l'extérieur (un total de
  172,5 kN s'écrit « 173 kN au total », l'écran écrivait « 172 ») et un zéro n'a pas de signe.
- Une donnée absente d'une fiche s'écrit « à renseigner », une seule fois, sans unité (« f à renseigner », jamais
  « f — MPa »).
- R8 : la position d'une empreinte après répartition s'écrit par la règle des mètres (`ecriture.metres`, copie nommée
  de `api_web.commun.metres`, liée par `tests/test_audit_plancher.py`) : telle que saisie sur le millimètre
  (« 2,005 m », sans répartiteur), deux décimales si un répartiteur la calcule. Une position saisie au-delà du
  millimètre est REFUSÉE avec son message, l'état inchangé (« Position : au millimètre près »).
- **Les menus écrivent la désignation** (Traitement du 22/12/2026, constat de relecture « gardes » 4, K4.7) : le menu
  « Section » de la fiche d'un répartiteur, les éléments d'une filière, le titre de sa carte et les options « F1 · … »
  écrivent « IPE 750×134 » (`designation.ecrite`, `plancher.nom_element`) ; la valeur des menus et de l'état garde la
  CLÉ du catalogue. Le cliquet des désignations brutes du plancher (`tests/test_point_decimal.py`,
  `DESIGNATIONS_X["plancher"]`) passe de 180 à 0.
- **Ce qui reste aux registres des notes** (corpus complet du 23/12/2026) : 8 entrées de `textes_dessins`,
  dans cinq notes, sur la vue en plan de la page 1 (« hors plan ») — l'étiquette d'une filière (« F1 · 4,0 kN/m ») ou d'un
  profilé (« HEB 140 ») sous une charge, « E1 · Grue araignée (…) » sur « P2 · 40 kN » — ; à l'étape 5, avec les dessins.
  Les trois autres registres sont vides : les « (P-n) » ne restent que dans l'état d'une note ENREGISTRÉE avant l'étape 4
  (le texte du gabarit y est recopié), que l'étape 5 migre.

## 13 · Second audit du 23/12/2026 — résistances et partages de charge

Un second audit indépendant a recalculé le module depuis la norme, puis une contre-vérification a refait chaque constat par
un autre chemin. Les corrections ci-dessous sont du 24/12/2026 ; chacune est tenue par une section de
`tests/test_audit2_plancher_moteur.py` (l'état du constat, son recalcul à la main, une relation balayée sur plusieurs états),
qui rougit quand on retire la correction.

**CROI-10 · Dalle et prédalle : le coefficient acier est 1,5, celui des moments de service (méthode du bureau, P-10 ; le 1,15 de
l'EN 1992-1-1 §2.4.2.4 vaut à l'ELU). CRITIQUE.** L'étude avait copié 1,15 à la place du « coefficient acier ELS » qu'elle
citait ; toute dalle neuve dont l'acier limite le moment avait 30 % de résistance en trop, et le module Dalles jugeait
autrement la même dalle. γs se lit désormais à UNE source, la dalle neuve du module Dalles
(`beton.dalle.entree.DEFAUTS_DALLE`, par `modele.GAMMA_S`) ; plus aucun 1,15 n'est écrit au plancher, et un test lie la
VALEUR, plus seulement la formule. Une note enregistrée avec moins de 1,5 garde sa valeur, mais ne conclut plus seule : une ligne
rouge sous le verdict (« coefficient acier γs = 1,15 sous des moments de service, 1,5 dans la méthode »), l'état « À vérifier »,
et la même phrase dans la conclusion de la note. Les hourdis, au M_Rd du catalogue, ne sont pas concernés.
C30/37, h 0,20, d 0,17, As 524, L 5,20 m, 4 kN/m² : « Conforme · 87 % » → « Non conforme · 114 % », comme aux Dalles (114 %) et comme
à l'ELU (43,1 pour 37,4 kN·m/m, 115 %). Sur 40 dalles au hasard, le taux de flexion est celui du module Dalles à 10⁻⁶ près, et le
taux à l'ELU ne le dépasse pas de plus de 15 % (40 % avec 1,15). Cas gelés : `dalle_etai` 582 → 759 %, `predalle_etais_filiere`
230 → 300 % (la flexion seule, × 1,5/1,15) ; les hourdis inchangés.
Une dalle ou une prédalle sous l'armature minimale est « À vérifier » (relecture du 24/12/2026) : le module Dalles la dit non conforme, le plancher la
disait « Conforme ». La limite est la sienne, ses coefficients lus chez lui (`resistances.As_min` : max(0,26·f_ctm/f_yk ; 0,0013)·b·h, EN 1992-1-1
§9.3.1.1). C30/37, h 0,20, As 251 mm²/m, L 3 m, 1 kN/m² : « Conforme · 53 % » → « À vérifier · 53 % », « sous l'armature minimale de 302 mm²/m ».

**CROI-12 · La note se refait avec ce qu'elle écrit.** La ligne de données d'une dalle ou d'une prédalle écrit γs et le fyd
qu'il donne (« γs 1,5 (fyd 333,3 MPa) ») : les notes à 1,15 et à 1,5 se lisaient pareil. La règle des combinaisons (page 2 et vue
« Méthode ») écrit les γG et γQ du CAS (`methode.sections`), plus ceux par défaut. En cherchant chaque nombre saisi qui
change le calcul dans le texte de la note, trois autres manquaient, écrits désormais dans les hypothèses : k de la largeur
efficace, αcc (avec γc) des effets locaux, et les parts C.1 fournies par le bureau. La relecture en a trouvé d'autres, que les corrections
ci-dessous avaient mis dans le calcul : la masse de chaque répartiteur (page 2, avec sa fiche), et, de hourdis posés, les âmes b, b_w, Σb_w, T_Ed et
V_ET de la torsion la plus forte (hypothèses ; `methode.phrase_torsion`).

**BOIS-01 · Prédalle dont la chape n'est pas durcie : pas de calcul (P-7, étude § 3.3).** Avant le durcissement, seule la peau
préfabriquée travaille ; le moteur jugeait un stock, ou le seul poids propre, avec la résistance de la dalle FINIE. C'est un
refus quelles que soient les charges, avec le renvoi aux tables d'étaiement du fabricant ; le message ne conseille plus de
« ne garder que des stocks ». L = 4 m, As 785, stock de 5 kN/m² : « Conforme · 42 % » (52,2 kN·m/m admis pour une peau de
60 mm qui en vaut 3,5) → refus ; sans charge : 23 % → refus.

**BOIS-02 · Filière dans le sens porteur : elle ne répartit pas la flexion du plancher (équilibre ; étude § 6.4, « utile
seulement pour le local »).** Le moteur étalait la charge uniformément sur toute la longueur du profilé. Cette pression
suppose qu'il porte P·l/8 (54 kN·m pour 40 kN sur 7,2 m) ; une IPE 80 en vaut 4,7 : elle plie, et la charge reste où elle est.
Désormais, pour la flexion et le tranchant, chaque charge garde SA place (x et y), que la filière soit souple ou raide —
sous un profilé vraiment raide (HEB 300) le calcul est prudent. La filière n'étale que l'effet LOCAL (membrure d'un
hourdis, pression localisée et poinçonnement d'une dalle), sur a + 2c : c est la console que porte le profilé sous
p = γQ·P/(a + 2c), p·c²/2 ≤ W_el·fy/γM0, soit c = (2M + √(4M² + 2·F_d·M·a))/F_d, plafonnée au bout du profilé
(`repartiteurs.console_filiere`). Une charge excentrée sur la semelle n'emploie que la partie symétrique autour d'elle,
comme un plateau décalé. Le partage par les raideurs, M/(1 + EI_f/EI_h), n'est pas pris : il demanderait de vérifier
aussi la flexion du profilé.
SP 200-5-2X, L 7,2 m, 40 kN sur une IPE 80 de 7,2 m : « Conforme · 71 % » → 111 % (contact de deux poutres : 110 %) ;
SP 265-6X, 30 kN : 87 → 125 % ; prédalle L 6, 80 kN : 84 → 120 % ; poinçonnement sous une IPE 80 de 5 m (90 kN, d 170) :
9 → 35 %. Le stabilisateur de 250 kN sur une HEB 140 de 1,2 m (F7) garde ses 84,5 % : le profilé y porte toute sa longueur.

**BOIS-20 · Une charge passée par une filière en travers ne passe plus par les parts de l'annexe C (étude § 4.2 : « Annexe C
et filière ne se cumulent pas »).** Le moteur partageait deux fois : la filière entre les hourdis, puis chaque réaction
entre voisins. Chaque hourdis reçoit maintenant la réaction de la filière, entière, et aucun joint n'est chargé par elle ;
une charge posée directement, ou sur une filière dans le sens porteur (qui la laisse sur son élément), se partage comme
avant (`verification.par_filiere_en_travers`, que la fenêtre d'un élément emploie aussi). SP 200-6X, 34 kN sur une HEB 140
de 3,6 m, parts 0,5 et 0,25 : H4 porte 12,2 → 14,9 kN, « 97 % » → 107 %. Cas gelé `hourdis_mrt_filiere` : l'élément le
plus chargé sous la filière passe de 93 à 106 % (le taux du cas, 109 %, est celui de H2, hors de la filière : inchangé).

**BOIS-03 · Tranchant d'un hourdis en zone fissurée : « non vérifié, à demander au fabricant » (EN 1992-1-1 §6.2.2, EN 1168
§4.3.3.2.2).** Les 53 V_Rd,c du catalogue suivent la formule de la zone NON fissurée, (6.4). Une charge concentrée posée à
1 ou 2 m d'un appui fissure l'élément avant ; là vaut (6.2.a), qui demande la précontrainte, que le fabricant ne publie
pas : rien n'est calculé, une ligne `zone_fissuree` le dit et le cas est « À vérifier », jamais « Conforme » tout court.
La règle, sous chaque charge concentrée (étançon, pied d'engin, file, réaction d'une filière ; pas un stock) :
M_Ed(x) > M_cr du fabricant, ou 0,54·M_Rd s'il n'est pas saisi, **et** V_Ed(x) > 0,43·V_Rd (`resistances.limites_fissuration`).
Ce sont les plus petits rapports M_cr,d/M_Rd et (6.2.a)/V_Rd des 53 variantes Ergon 2018, sections relevées sur leurs coupes,
pertes de 25 %. La limite sur l'effort tranchant remplace la distance à l'appui (« entre d et 2,5 m environ ») : à 2,5 m un
hourdis de 400 ou de 500 mm peut encore être en défaut, et sans elle la ligne sortait aussi là où (6.2.a) tient.
Mesures : les 300 états de la contre-vérification (dits conformes de 55 à 100 %, charge à 0,6–2,5 m) — 30 en défaut avec 15 %
de pertes, 54 avec 25 % : tous portent la ligne ; elle paraît sur 149 états, au lieu de 223 sans la limite sur V_Ed.
200 états sous charge répartie seule : aucune ligne (V_Rd y est dans son domaine : pire rapport 0,95 sur 1 232 cas).
SP 320-6, L 9 m, 95 kN en x 1,5 et SP 400-7, L 10 m, 120 kN en x 1,8 : « Conforme, attention · 97 % » → « À vérifier · 97 % ».
Une filière proposée lève la réserve quand une autre le peut, et l'étoile du sélecteur ne va plus à un choix qui la laisse.
La règle est écrite dans la méthode et dans la bibliothèque des hourdis. Cas gelés `hourdis_mrt_plateaux` et
`hourdis_mrt_filiere` : deux lignes de plus (H2 et H7), aucun taux ne bouge.

**BOIS-08 · Hourdis « posés » : la torsion d'une charge hors de l'axe s'ajoute à l'effort tranchant (EN 1168 §4.3.3.2.2).**
Aux joints non remplis, rien ne retient un élément chargé hors de son axe ; le résultat était celui de la même charge posée
sur l'axe. Une ligne « torsion » par élément tordu : V_Ed + T_Ed·Σb_w/(2·b_w·(b − b_w)) ≤ V_Rd, à l'appui le plus chargé, avec
T_Ed = |Σ γ·R·e| — R la réaction de chaque charge à cet appui (γ_Q ; γ_G pour le poids d'un répartiteur), e l'écart SIGNÉ à l'axe
du centre de ce que l'élément porte (deux charges symétriques s'annulent, un stock sur toute la largeur ne tord rien). b_w est l'âme extrême, Σb_w la somme
des âmes, b la largeur, à l'axe neutre, lues sur la coupe du catalogue (`beton.hourdis.catalogue.ames`) : 34,4, 264,6 et
1 157,2 mm pour un SP 200, dont la clé du joint creuse l'âme de rive (53,5 mm à la cote). La relation est refaite par le flux
de Bredt ; le texte de l'EN 1168 n'a pas été relu, et b y est pris à l'axe neutre (avec la largeur totale de 1 196 mm, 146 % au lieu
de 148). Sans ces cotes (fiche libre, hauteur ou largeur changée) : « torsion non vérifiée », état « À vérifier », dès que
l'écart dépasse 5 cm à un appui. Clavetés ou chapés : pas de ligne, les joints reprennent la torsion (l'hypothèse de l'annexe C),
elle n'est pas chiffrée. Le taux de l'élément (plan, étançons, proposition de filière) est celui de la torsion quand elle gouverne.
SP 200-6X posés, L 7,2 m : 40 kN en (0,5 ; 3,9), 85 → 148 % ; 55 kN sur le joint, la position proposée par défaut, 68 → 131 % ;
SP 200-5-2X, 45 kN en (0,6 ; 5,1), 88 → 154 % ; SP 265-6X, 80 kN sur le joint, 67 → 114 %. Sur 250 états « posés » dits
conformes tirés par la contre-vérification, 55 dépassaient V_Rd : 0 aujourd'hui. Aucun cas gelé n'a de hourdis posés.
Elle se juge aux appuis ET des deux côtés de chaque charge (relecture du 24/12/2026) : deux charges posées de part et d'autre de l'axe se
compensent aux appuis, pas entre elles. SP 150-9X posés, L 4,5 m, 28 kN en (0,4 ; 4,5) et 32 kN en (1,1 ; 3,9) : 90 % aux appuis, 110 % juste après la
première charge, où la ligne et la fenêtre se lisent alors ; de même pour l'écart de 5 cm quand les âmes ne sont pas connues.
La torsion compte aussi en zone fissurée (BOIS-03 ; relecture du 24/12/2026) : l'effort comparé à 0,43·V_Rd, de chaque côté d'une charge, est
V_Ed + V_ET, plus V_Ed seul. SP 150-7X posés, L 4,2 m, 28 kN en (1,01 ; 4,5) : 38 kN sous la limite de 43, mais 92 avec la torsion —
« Conforme, attention · 99 % » → « À vérifier · 99 % ». Sur 300 états posés dits conformes, 10 dépassaient (6.2.a) avec la torsion : 0 aujourd'hui.

**BOIS-07 · Le module E d'une filière suit son matériau (EN 338 ; étude § 5.2 : la rigidité relative décide du partage).** La
fiche « Nouvel élément » proposait 210 000 MPa et les gardait quand on choisissait un bois : la filière, 10 à 19 fois trop
raide, partageait la charge presque également et l'élément chargé paraissait déchargé. E se lit maintenant au même endroit que
le matériau (`bibliotheque.module_E`) : 210 000 MPa pour un acier, E_0,mean de la classe pour un bois, lu dans
`bois/poutre/donnees.py` — C24 11 000, azobé (D70) 20 000 ; vide pour l'OSB et « Autre », et exigé pour une filière. Un E absent
d'un fichier vaut celui du matériau, ou « module E absent » (plus jamais 210 000 par défaut). Une fiche déjà enregistrée garde
SA valeur, que le calcul emploie ; si elle sort de 0,5 à 1,5 fois celle de son matériau, un avis rouge le dit à l'écran et dans
la note (`etat.avis_E_enregistre` ; une valeur de calcul ou une classe voisine n'en reçoit pas ; « Autre » n'a pas de E à
comparer ; E ne sert pas à un plateau). SP 265-6X, L 7,2 m : C24 150 × 300, 40 kN, 84 → 101 % ; azobé 150 × 200, 35 kN, 82 → 103 %.
Sur 200 filières en bois à E laissé, dites conformes, 27 dépassaient 100 % avec le vrai E.

**BOIS-21 · Les résistances d'une fiche ne se lisent que pour SA largeur d'élément (catalogue : valeurs par élément de
1 200 mm).** Changer « largeur d'élément » divisait la charge de chaque hourdis et gardait la résistance entière. Aucun
prorata n'est inventé : tant que M_Rd ou V_Rd EMPLOYÉS (avec chape si elle est admise) sont ceux de la fiche du type et que la
largeur n'est pas la sienne, c'est un refus nommé (« M_Rd et V_Rd de « SP 200-6X · Ergon 2018 » valent pour un élément de 1,20 m ;
à renseigner pour 0,60 m » ; « M_Rd avec chape » quand c'est elle qui sert), état « À compléter », sans taux. Saisir les valeurs de l'élément rétréci lève le refus. L'élément de
1 196 mm et son module de 1 200 mm sont la même largeur (tolérance 5 mm, `modele.TOLERANCE_LARGEUR`) ; une fiche du fichier a la
sienne aussi ; la fiche générique n'en a pas (`bibliotheque.selon_la_fiche`). L'inertie de la fiche, qui ne sert qu'à la raideur
sous une filière, reste à ressaisir avec elles. SP 200-6X, L 7,2 m, 5 kN/m² en 16 × 0,60 m : « Conforme · 58 % » (115 % en
8 × 1,20 m) → refus ; largeur publiée de 0,89 m, 15 kN : 93 % → refus.

**BOIS-22 · Le poids des tôles et des filières est une charge permanente du plancher (EN 1990, équilibre).** La masse des
fiches ne servait qu'à trier les choix. G = masse (× longueur) × 9,81·10⁻³ kN, avec γG = 1,35 (1 en valeurs admissibles de
service), s'ajoute aux poids propres : une tôle sous l'appui qu'elle porte ; une filière en travers sur les éléments qui en
reçoivent une réaction, selon la largeur qu'elle en couvre ; une filière dans le sens porteur le long du profilé. Ce poids reste
sur l'élément touché (les parts C.1 ne le partagent pas), entre dans la flexion, l'effort tranchant, la torsion d'un hourdis
posé, la zone fissurée et le moment de service, et dans le moment et le tranchant par mètre d'une dalle ; les effets locaux
(membrure, pression localisée, poinçonnement) restent ceux de la charge concentrée seule, et la flexion propre de la filière
néglige toujours son poids. Une fiche sans masse : même calcul, et la ligne « poids de « … » non compté ». La proposition d'une
filière et le choix d'un plateau jugent avec lui. SP 265-6X, L 7,2 m, 60 kN : IPE 750 × 196 de 2,40 m (474 kg), 99,99 → 105,3 %, non
conforme ; la proposition devient une IPE 330 de 4,80 m, 97,3 %. Sur 40 propositions appliquées, 8 dépassaient 100 % avec leur
poids : 0 aujourd'hui. Cas gelés : `hourdis_mrt_plateaux` 101,7 → 102,5 %, `predalle_etais_filiere` 229,0 → 230,2 %,
`hourdis_mrt_filiere` H7 105,7 → 106,4 % (le taux du cas, 109 % en H2, ne bouge pas), `dalle_etai` (sans répartiteur) inchangé.
Avec le poids de la tôle, les états ci-dessus passent de 148 à 150 % et de 131 à 132 % (BOIS-08), de 97 à 98 % (BOIS-03).

**BOIS-23, et le reste de F7 (§ 11.2) · Des charges voisines se jugent aussi ensemble (EN 1992-1-1 §6.4.2(1) et §6.7(2)).**
Chaque charge, et chaque morceau d'une filière en travers ou d'une file d'étais, avait son contour de poinçonnement complet :
la même charge saisie en deux moitiés voyait son taux divisé par deux. Des semelles à moins de 4d l'une de l'autre (leurs
contours à 2d se recouvrent) sont désormais jugées une par une ET ensemble : Σ P sur le plus court contour qui les entoure,
u1 = le tour de leur enveloppe convexe + 4π·d, ou celui de bord (`resistances.contour_groupe`). Dans chaque voisinage, le
groupe le plus défavorable a sa ligne (« poinçonnement sous T1 + T2 ») s'il dépasse la pire des charges seules ; le nu des
semelles et la pression localisée suivent la même règle, à moins de h (leurs aires de diffusion se recouvrent). La recherche
part de chaque charge et ajoute la voisine qui monte le plus le taux (`verification._groupes_voisins`) : sur 1 500 dalles
tirées au sort, le pire de tous les sous-ensembles, recalculé par une autre route, à 10⁻⁶ près. Une file d'étais est jugée
entière, quel que soit le pas de son découpage (la semelle réelle de chaque étai n'est pas saisie : elle reste à vérifier à
part) ; une filière en travers, sur ses morceaux réunis. Un stock n'entre dans aucun groupe : charge répartie (P-5), son
tranchant est jugé par mètre. Même règle sous la membrure d'un hourdis : Σ P sur l'aire que couvrent des pressions qui se
recouvrent. Dalle h 0,20, d 0,17, L 5 m, As 2 000 : 2 × 70 kN au même point, 37 → 75 % (comme 140 kN) ; quatre fois 60 kN en
carré de 0,20 m, 32 → 99 % ; deux fois 80 kN à 0,30 m, 43 → 70 % ; file de 2 m à 60 kN/m, 8 → 28 % ; HEB 140 de 3 m en travers
sous 250 kN (L 6 m, As 785), 31 → 48 %. Aucun verdict ne bascule sur 4 500 dalles tirées au sort, du C25/30 au C40/50 : la flexion ou l'effort tranchant
gouvernent avant. Cas gelés : des lignes en plus dans `dalle_etai` (la file) et `predalle_etais_filiere` (la filière), aucun taux
ne bouge.

**BOIS-11 · L'effet du découpage sur le moment d'une dalle : gardé, il est du côté sûr.** Chaque morceau d'une charge étendue reçoit
sa propre largeur efficace, les largeurs voisines se recouvrent et s'ajoutent : sans k, un stock posé sur toute la dalle pèse 1,17 fois
(h = 0,30 m) à 1,47 fois (h = 0,15 m) la même valeur saisie en « charges présentes », ce que la méthode annonce déjà (« très
conservatif sous charge concentrée »).

**Effet sur les cas de référence du site** (`tests/reference_refonte/plancher.json`, chaque écart classé) :

| Cas | Avant → après | Constats |
|---|---|---|
| exemple « hourdis » | « Conforme, attention · 96 % » → « À vérifier · 96 % » (H2 en zone fissurée, comme H3 et H7 ; tranchant 95,6 → 96,2 %) ; H3 et H6 66 → 65 % et 61 → 59 %, H4 et H5 59 → 60 % | 03, 20, 22 |
| exemple « dalle » | « Conforme, attention · 96 % » → « Non conforme · 127 % » (γs = 1,5 : 95,6 → 124,6 % ; le poids de quatre tôles de 100 kg : 127,1 %) ; enregistré avant (γs = 1,15) et rouvert : « À vérifier · 97 % » ; l'exemple reçoit depuis l'acier qu'il lui faut, 1 131 mm²/m (Ø 12 tous les 100 mm) au lieu de 785 : « Conforme · 88 % » ; poinçonnement 9 → 12 % (deux roues et la file d'étais, ensemble) | CROI-10, 22, 23 |
| hourdis en valeurs de service | « Conforme », 65 → 66 % | 20, 22 |
| hourdis non conforme, sa filière retirée | trois lignes « zone fissurée » de plus ; le verdict reste « Non conforme » | 03, 22 |
| exemple « prédalle » (chape non durcie) | le refus reste, son texte change | 01 |
| les cinq autres | aucun nombre du calcul ; la page « Méthode » seule | — |

## 14 · Second audit du 23/12/2026 — états, positions admissibles, répartiteurs, saisies

La suite du § 13 : ce que l'écran et la note DISENT du calcul, les répartiteurs, les saisies. Corrections du 24/12/2026, chacune
tenue par une section de `tests/test_recalcul_plancher_ecran.py` (l'état du constat, son recalcul à la main dans la docstring, une
relation balayée sur des états tirés au sort), qui rougit quand on retire la correction (36 mutations, une correction retirée à la fois).
Les états « avant → après » sont ceux des constats. Sur 424 états tirés, le résultat du moteur ne change que là où une pièce est en
bois ou une plaque déclarée rigide, et dans l'effort écrit des filières et des joints (BOIS-15).

**« À vérifier » : une ligne qui empêche de conclure.** Une vérification « non vérifiée » qui empêche de conclure porte `a_verifier` ;
`verifier()` les rend dans `a_verifier` et le statut « ok » devient « attention ». L'écran et la note disent « À vérifier », jamais
« Conforme », avec les objets et le motif écrits une fois (`operations.a_verifier`). Une valeur seulement à transcrire (P-4, P-11,
P-15) garde « Conforme » et sa ligne.

**BOIS-05 et BOIS-04 · Les positions admissibles d'un engin.** Une position est admissible quand le cas y est conforme, tout court : le
balayage ne regardait que le taux, or « répartiteur exigé » n'en a pas. Les positions se rendent en ZONES d'un seul tenant
(`verification.balayer`, `zones`), toutes écrites ; la phrase ne gardait que la première et la dernière. Le bandeau a la couleur de
l'état de chaque position (vert, rouge, ocre pour « à vérifier ») ; la courbe du taux s'interrompt là où le moteur refuse. Quand c'est
un répartiteur qui manque, la phrase le dit et le conseil n'envoie plus au balayage ; la note l'écrit à la place du taux, comme l'écran
(elle imprimait « nok », le mot du moteur). Nacelle, 4 × 8 kN, SP 320-11, sans répartiteur :
« de 0,85 à 6,35 m (56 positions sur 56) » → « Aucune position admissible : répartiteur exigé. » Étançon de 25 kN, SP 200-4X : « de 0,00 à
7,20 m (22 sur 73) », 146 % au milieu → « de 0,00 à 1,00 m et de 6,20 à 7,20 m ». Nacelle sur tôles, SP 200-6X : « de 0,85 à 6,35 m » → « de
0,85 à 1,15 m et de 6,05 à 6,35 m ». La dernière position (un pied sur l'appui B) n'est plus perdue par l'arrondi de la machine.
Les positions conformes sauf une ligne « à vérifier » (la zone fissurée et la torsion du § 13, une plaque sans pression) sont nommées
à la suite (`zones_a_verifier`), et la phrase commence par elles quand aucune n'est admissible tout court : l'exemple « hourdis », lui-même
« À vérifier · 96 % », disait seulement « Aucune position admissible » → « Positions à vérifier du centre de l'engin : de 3,45 à 3,75 m … ;
aucune n'est admissible telle quelle ».

**BOIS-14 · Le bloc « Appuis de E1 ».** Un appui se rattache à l'élément qui le porte par la règle du moteur
(`operations.element_porteur`) ; au bord y = B, il n'en avait aucun. Le bloc a l'état de la pire vérification de ses appuis — les
éléments qu'il charge, l'effet local, son plateau ou sa filière —, et non du seul taux de flexion. MRT 2150, deux pieds en y = B :
« — » et « Conforme · 37 % » → « porté par H8 » et 94 %. Nacelle sans répartiteur, SP 320-11 : « Conforme · 29 % » → « Non conforme · 29 % »,
« répartiteur exigé » dans la ligne. Une réserve de l'élément porteur (« à vérifier ») laisse son taux à l'appui ; le bloc la dit.

**BOIS-06 · Un répartiteur en bois : l'écrasement et le cisaillement (EN 1995-1-1 §6.1.5 et §6.1.7, EN 338).** La flexion seule était
vérifiée. `repartiteurs_bois.py` ajoute, à l'ELU : l'écrasement sous la semelle, γQ·P/(b·l_ef) ≤ k_c,90·f_c,90,d, l_ef = a + 30 mm de
chaque côté (au plus le débord, a, et la moitié de l'espace jusqu'à la charge voisine) ; le cisaillement d'une filière,
1,5·γQ·V/(k_cr·b·h) ≤ f_v,d, V lu à h du bord de la semelle. **k_c,90 = 1,25** pour un résineux massif : la pièce est posée sur le plancher,
un appui continu (§6.1.5(3)) ; le 1,5 du §6.1.5(4) vaut pour des appuis discrets, à 2h au moins de la charge. 1,0 pour l'azobé, et quand deux
charges sont à moins de 2h (l'espace se lit au micromètre : à 2h exactement, 1,25 partout). f_c,90,k et f_v,k sont ceux de la classe
(`bois/poutre/donnees.py`), réduits comme la résistance f de la fiche l'est de f_m,k, au plus 0,90/1,30. OSB et « Autre » (un chêne, un
lamellé) : une filière rectangulaire est « À vérifier », un plateau aussi, pour son écrasement et pour son étalement en travers du fil
(relecture du 24/12/2026 : il passait sans un mot, 30 % au lieu des 132 % du C24, 88 % au lieu de 118) ; de même une fiche en bois à qui
l'on a donné un profilé du catalogue. Un profilé d'acier ne change pas.
C24 100 × 300, L 2,4 m, 80 kN, semelle 150 : « Conforme · 63 % » → écrasement 264 %, cisaillement 89 %. Plateau C24 600 × 600 × 75, 60 kN :
« Conforme · 30 % » → 132 %.
Une semelle posée au bord ou au bout du bois n'appuie que sur la partie symétrique autour de l'axe de la charge : la résultante passe
sous elle. C'est la règle d'un plateau décalé (F2) et d'une filière dans le sens porteur (BOIS-02), écrite une seule fois
(`modele.Filiere.autour`). C24 100 × 200, 20 kN, semelle 150 : à 30 mm de l'axe du bois, 40 mm de contact au lieu de 100, 66 → 165 % ; à
40 mm du bout, 96 → 126 %.

**BOIS-09 · Une plaque « déclarée rigide » se prend avec la pression que son fournisseur publie (étude § 5.1).** Sans elle, la plaque
livrée comptait entière sans un mot. Elle est maintenant « À vérifier », la plaque nommée, et n'est pas un répartiteur efficace d'un
hourdis (P-5). La fiche a deux champs de plus : « déclarée rigide » et la pression admissible, en N/mm². Dalle, 40 kN : « Conforme · 94 % »
→ « À vérifier · 94 % » ; SPZ 500, 150 kN : « Conforme · 36 % » → « Non conforme, répartiteur exigé » ; avec 0,10 N/mm² saisis, 150 %, avec 0,20,
75 %.

**BOIS-13 · L'axe d'une charge doit être sur le profilé d'une filière.** La condition du 28/11/2026 (F1) admettait une semelle qui touche
encore la filière, son axe dehors : la filière verserait. En travers |x − x_fil| ≤ b_semelle/2 ; dans le sens porteur |y − y_fil| ≤
b_semelle/2 et x entre les deux bouts. Étançon de 53 kN poussé de 0,22 m hors de l'axe d'une HEB 140 : « Conforme, attention · 99 % », le
taux figé depuis l'axe → refus dès 0,07 m. Avant ce bord, les réactions de la filière sont posées sous la charge (sous la résultante, s'il y
en a plusieurs), et ne pressent que la partie de la semelle symétrique autour d'elle : l'équilibre ne les laisse pas sous l'axe du profilé
(relecture du 24/12/2026). Le même étançon à 0,07 m : 99,1 → 100,7 %, non conforme. Le poids du profilé reste sous son axe. Une charge
sur l'axe ne change pas.

**BOIS-15 · L'effet d'une ligne est l'effort de calcul.** Le taux d'une filière et d'un joint comptait γQ, l'effet imprimé non : la note
écrivait « 10,7 kN·m · 50,7 kN·m · 32 % ». Pour toute ligne chiffrée, taux = E/R ; la valeur de service reste dans `E_service`. La note :
« 16,0 · 50,7 · 32 % » ; un joint : « 11,5 · 20,0 · 86 % » → « 17,3 · 20,0 · 86 % ». Aucun taux ne change ; dans `tests/ref_chp.json`, E de trois
filières et de 26 joints (× 1,5), et leur E_service.

**BOIS-16 · Deux pièces ne tiennent pas à la même place.** La proposition posait une filière par appui, sans regarder les autres. Les
appuis de même x dont les filières se toucheraient sont réunis sous une seule (`dimensionner_filiere`, `reunir`), et deux filières, deux
plateaux, ou l'un et l'autre dont les emprises se recouvrent de plus d'un millimètre donnent un avis nommé, à l'écran et dans la note
(`etat.avis_recouvrement`) ; le calcul de chacune ne change pas. Engin de quatre roues de 80 kN, SPN 200-4-6x : deux IPE 450 de 4,80 m superposées sur
2,85 m → une IPE 500 de 6,00 m sous les deux roues de chaque essieu, 96 %. Une filière déjà posée garde sa place : un candidat qui la
recouvrirait est écarté, et quand rien ne tient à côté, le texte la nomme (« … sans recouvrir F1 · HEB 140 »).
Relecture du 24/12/2026 : un refus sur cinq était faux. Quand rien ne tient aux places centrées, les filières qui se gênent se glissent le
long d'elles-mêmes, bout à bout ou à côté de celle qui est en place, chaque semelle restant entière sur la sienne (`_glisser_filieres`) :
deux étançons à 2,86 m l'un de l'autre, deux IPE 220 de 3,00 m écartées de 7 cm, 94 %. Et un répartiteur exigé sous un autre appui n'écarte
plus un candidat ; le texte dit ce qui reste (« Reste : répartiteur exigé sous T2 »).

**BOIS-17 · Trois saisies ont leur borne.** φ d'une fiche d'engin : au moins 1, il amplifie la charge (EN 1991-1-1 §6.3.2.3) ; k du Heft 240 :
au plus 2,5, celui d'une poutre sur deux appuis ; part du tranchant : au moins celle de l'élément chargé dans l'annexe C, 0,5 sans parts.
Le motif est dans le message. φ = 0,1 comptait 4 kN par roue de 40 ; k = 25 (la virgule oubliée) faisait passer 85 % à 59 % ; une part de 0,
132 % à 79 %.

**BOIS-19 · Les bornes de la saisie se lisent aussi à l'ouverture d'une note.** Une seule lecture des bornes (`_hors_borne`,
`_coherence`), pour la saisie et pour une note ouverte (`hors_bornes`) : la note s'ouvre, l'erreur en rouge, sans aucun taux ni note PDF
jusqu'à la correction ; une longueur fausse ne se dessine pas. Les bornes hautes qui protègent le navigateur refusent le fichier, comme
avant. Un fichier avec γQ = 0,5 : « Conforme · 67 % » au lieu de 125 % ; d = 0,35 sous h = 0,20 : 68 % au lieu de 146 % ; une largeur de
prédalle nulle : un calcul sans fin.

**BOIS-18 · Un plateau en bois massif n'étale la charge que de son épaisseur.** c = t·√(f/(3·p_Ed)) est la règle de l'acier, égal dans les
deux sens. Le C24 et l'azobé ne portent presque pas en travers du fil, et le sens du fil n'est pas saisi : c ≤ t dans les deux sens (45° dans
l'épaisseur). Azobé 800 × 800 × 80, semelle 300, 30 kN : aire comptée 800 × 800 → 460 × 460 mm, « Conforme · 88 % » → 118 %. L'acier
ne change pas, ni un madrier de 600 × 250 × 75 sous une semelle de 100 mm et plus ; l'OSB et « Autre » gardent leur aire, « À vérifier » (BOIS-06).
Un bois massif qui étale de toute son épaisseur est un répartiteur efficace d'un hourdis (P-5), même si ses bords dépassent : ce bois en plus
ne sert pas, il ne rend pas le plateau moins bon (relecture du 24/12/2026 : l'azobé de 800 « exigeait un répartiteur » sur les 53 hourdis du
catalogue, le même scié à 460 non). Une tôle que sa flexion empêche de travailler entière n'en est pas un, comme avant.

**BOIS-10 · Le conseil d'un cas non conforme nomme une action possible.** Une file d'étais sur un hourdis du catalogue reste « Non
conforme, répartiteur exigé » (P-5) ; comme rien ne se pose sous une file, le conseil dit de décrire chaque étai comme un étançon, ou de
saisir p_adm de la membrure. Un cas sans engin ni étançon ne se voit plus proposer « une filière sous les appuis en défaut », ni par le conseil
ni par le bouton. Les deux suivent la même liste (`operations.groupes_en_defaut`) : les appuis dont l'élément, l'effet local ou le plateau
dépasse 100 % ; à défaut, ceux qui exigent un répartiteur ; jamais un appui déjà sur une filière, à qui le conseil dit « une filière plus
longue ou plus raide » (relecture du 24/12/2026 : 16 conseils sur 94 menaient à « rien à proposer »). **À trancher par le bureau** :
saisir l'entraxe et la semelle des étais d'une file (chaque étai deviendrait un appui qui accepte un plateau).

**La note d'un cas de beaucoup d'appuis.** Le tableau des vérifications (page 1) passait sous l'encadré « Conclusion » dès sept appuis sur
des plateaux en bois, et le site refusait la note. Quand la taille réduite ne suffit pas, les lignes d'un même plateau se réunissent en une,
la pire, nommée par son appui et comptée (« plateau ×7 »), puis celles d'un même effet local (`note.REUNIES`). Une note qui tenait ne change
pas (relecture du 24/12/2026).

**Le § 13 et le § 14 ensemble.** Les deux séries de corrections ont été réunies le 24/12/2026 ; les contrôles « RÉUNION » de
`tests/test_audit2_plancher_moteur.py` tiennent ce que l'une change à l'autre : le contact d'une semelle décalée sur un bois (BOIS-06, avec
la règle de BOIS-02), les positions à vérifier du balayage (BOIS-04, avec BOIS-03 et BOIS-08), la fenêtre d'une filière en bois dans le sens
porteur (elle n'est pas une poutre sur des ressorts), et une fiche à E = 0 dans un fichier, vide comme à la saisie (BOIS-07 et BOIS-19).
Les états du § 14 sont refaits sans le poids des répartiteurs ; avec lui (BOIS-22) et la zone fissurée (BOIS-03) : étançon de 25 kN, 146 →
148 % au milieu, les mêmes positions ; pieds en y = B, 94 → 95 %, « À vérifier » ; HEB 140 sous 53 kN, 99 → 100 %, « À vérifier » ; deux
IPE 500 sous les essieux, 96 → 98 %, « À vérifier ». Dans l'exemple « hourdis », le joint H3 | H4 passe 8,6 kN en service au lieu de 14,0 (la
charge d'une filière ne passe plus par les joints, BOIS-20) et 12,9 en calcul (BOIS-15). Les corrections venues des deux relectures
indépendantes du 24/12/2026 se retirent une par une elles aussi : 37 mutations, toutes rouges.

## 15 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Une longueur, une position** : deux décimales au moins, dans son champ (`nd=2`), les textes et la fenêtre (« L = 7,20 m », « x = 3,605 m »,
  `api_web/plancher._m`) ; φ à deux décimales.
- **Les phrases du moteur** (hypothèses, méthode d'une vérification, objet d'une ligne) se posent par `plancher._html` : l'écriture
  française de la note, les symboles avec leur indice.
- **Les états d'avant** (`plancher/charges/migration.py`, reliquats 51 et 62) : à l'ouverture, un texte égal MOT POUR MOT à un ancien
  gabarit (les renvois « (P-n) » de la source d'un hourdis, l'ancien nom du catalogue des profilés) devient celui d'aujourd'hui ; un
  texte retouché par l'utilisateur n'est jamais touché, aucun filtre à l'affichage. Une position enregistrée hors du millimètre est
  nommée, « à ressaisir ». `tests/test_etats_anciens.py` : ouvert avant et après, même calcul au bit.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 16 · Lot DH, étape 5 — décision du bureau du 23/12/2026

- **Un symbole se compose** : la note écrivait « M_Ed », « γG », « αb », « A_s », « b_v » bruts (1 074 lieux dans ses 27 notes
  du corpus). Les textes du moteur nomment chaque symbole avec son indice (« γ_G », « f_yd », « τ_adm,I », « f_ck(t) ») ; l'écran
  les compose, la note aussi (`note._Textes` : `ms`, `tx`, `plier`, `poser`, sur le texte riche du kit — bandeau, tableaux,
  hypothèses, conclusion, méthode, légende). Les textes qui se coupaient par des points de suspension se replient : il ne
  reste que les deux du cartouche (`tests/test_troncatures.py` : 9 → 2).
- **Le titre « VÉRIFICATIONS — répartiteurs, effets locaux, joints »** tient dans sa colonne : l'ancien (« …, information »,
  275 pt dans 258) sortait du cadre. `tests/test_charges_plancher_note.py` contrôle qu'aucun texte ne passe les marges.
- **Une source recopiée d'un gabarit** (« fy = 225 MPa …, f = fy/γM0 ») s'imprime avec ses indices (`note._src`) ; le texte du
  gabarit et l'écran ne changent pas.
- **La source d'une filière** s'écrit « catalogue des profilés du site » (`bibliotheque.SOURCE_PROFILS`), plus le chemin d'un
  fichier du dépôt. Le juge des notes lit désormais les deux motifs d'un chemin (`tests/motifs_chemins.py`).
- **Un résultat** que ses décimales réduiraient à un seul chiffre utile en garde trois (`ecriture.resultat`).
- **Les mots « f absente (fy/γM0 … »** d'un refus restent tels quels : l'écran les reconnaît pour dire quoi compléter
  (`api_web/plancher.OU_COMPLETER`).
- **Une note sans charge** (vu à l'œil sur la note neuve) : « aucune charge posée » s'écrit d'un seul tenant sur la largeur du
  tableau (une cellule seule d'une ligne prend toute la largeur ; avant, un mot par ligne dans la colonne « RÉF ») ; la
  conclusion ne nomme que ce que le cas porte — « Le plancher porte son poids propre et les charges présentes », les charges
  posées s'il y en a, les répartiteurs s'il y en a. `tests/test_charges_plancher_note.py`, § 9, avec ses mutations.
- **À la réunion de l'étape 5 (26/12/2026)**, deux croisements avec le second audit, que ses suites ont trouvés : le message
  « coefficient acier γ_s = 1,15 … » s'écrit maintenant avec l'indice, et la ligne « Où compléter · Section 2 » qui le suivait se
  taisait (`OU_COMPLETER` cherchait « γs ») — le morceau suit, `tests/test_audit2_plancher_moteur.py` (CROI-10) ; le NOM d'une
  fiche cité dans une phrase (« À vérifier — Plaque de grue composite · 1000 × 1000 · déclarée rigide sous T1 … ») y prenait
  l'espace des milliers, à côté du même nom écrit tel quel dans la liste et dans la note — `api_web/plancher._noms_fiches`,
  `commun.phrase(…, noms=…)`, `tests/test_recalcul_plancher_ecran.py` (09).

## 17 · La note relue le 31/12/2026

- **Un nombre et ce qu'il compte s'accordent** (E29 de `docs/site/CHARTE_ERGONOMIE.md`) : « 10 lignes non vérifiées »,
  « 4 plateaux, 1 filière » — plus aucun « (s) » ni « (x) » dans la note, ni dans la phrase du moteur sur le tranchant
  des charges sans voisin (`ecriture.compte`).
- **Les charges et les répartiteurs ont chacun leur ligne**, sous le verdict ; un même répartiteur se dit une fois, avec
  tous ses appuis (« E1.P1, E1.P2 : Tôle acier S235 »).
- **Le nom d'un répartiteur ne touche plus le nombre** qui le précède, dans le tableau des charges (`ndc_pdf/kit.ECART_COL`).
- **À trancher par le propriétaire** : cette note et celle du garde-corps restent les plus denses du site (trois colonnes
  sur une page A4, des textes de 5 à 7 pt) ; un format A3, comme les notes de l'acier, leur donnerait la place.
