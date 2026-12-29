# Dalle béton armé — le moteur sans Streamlit

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

> **⚠ Défaut NON CONSERVATIF de l'écran Streamlit, reproduit (parité) et signalé à l'écran du site.** Les nappes X et
> Y d'une même face sont calculées **au même niveau** : l'axe automatique ne dépend que de l'enrobage et du Ø de la
> couche, si bien que les deux treillis inférieurs par défaut sont tous deux à 3,5 cm du parement. Posées l'une sur
> l'autre, la nappe du dessus est au moins (Ø_x + Ø_y)/2 = 1,0 cm plus loin : sur une dalle de 20 cm, son d réel est
> 15,5 cm et non 16,5 cm — **A_s,req sous-estimé de 6,5 %** (16,5 / 15,5) et **h_min sous-estimé de 1 cm**. Le moteur
> rend l'avertissement `nappes_confondues` ; le site l'affiche sous le résultat de chaque section concernée et invite à
> saisir l'axe de la nappe du dessus. Le bureau doit trancher (§ 7, défaut 1).
>
> **Révision du 09/11/2026 — tranché par le bureau (chantier `docs/site/DALLES_FUSION.md`, § 4).** Le SITE pose la
> direction secondaire d'une nappe SUR la principale (axe = axe principal + ⌈Ø_p/2⌉₀,₅ + ⌈Ø_s/2⌉₀,₅, les barres en
> contact, la convention d'arrondi du moteur), par le canal `dist` que le moteur honore déjà (`api_web/dalle_positions.py`)
> — le moteur lui-même ne change pas (parité Streamlit intacte). Option de NOTE « nappes empilées » : vraie pour une
> note neuve, fausse pour une note d'avant ou un fichier Streamlit importé (leurs chiffres ne bougent pas) ; l'ingénieur
> peut la cocher sur une ancienne note. Empilée, la nappe n'est plus « confondue » et l'avertissement s'éteint de
> lui-même ; mesuré sur le cas « dalle 22 cm réaliste » : d_inf,x 18,5 → 17,5 cm, A_s,req 270,3 → 285,7 mm²/m (+5,7 %).
>
> **Révision du 09/11/2026 (soir) — décision de l'ingénieur.** Plus d'option : les nappes sont TOUJOURS posées l'une sur
> l'autre, anciennes notes et fichiers Streamlit importés compris (la comparaison avec les anciennes valeurs Streamlit
> n'a plus cours) ; une note d'avant dont les chiffres changent le dit une fois, à l'ouverture. Et un RENFORT de la
> direction secondaire se pose sur sa nappe, comme sa base (S3) : axe principal + ⌈Ø_p/2⌉₀,₅ + ⌈Ø_r/2⌉₀,₅ — mesuré :
> A_s,req +2,0 % (3 Ø12), +5,5 % (Ø25/150), +6,4 % (4 Ø20 en sup.). Le moteur ne change toujours pas
> (`docs/site/DALLES_FUSION.md` § 4.3, révision NAP).

*Livré le 07/11/2026. Moteur `beton/dalle/` et base des treillis `beton/treillis.py` : bibliothèque standard seule,
Python 3.12 et 3.13 (donc Pyodide 0.29.5). Extrait de l'écran Streamlit `modules/dalle.py` v2.2 (dalle
BIDIRECTIONNELLE), qui reste la **référence** ; la preuve de parité est `tests/test_dalle_moteur.py`. Le module du site
qui l'emploie est `api_web/dalle.py` (dessins : `api_web/dessin_dalle.py`, tests : `tests/test_api_web_dalle.py`) ;
son écran est l'établi compact des trois modules béton armé, aux places de la poutre (`api_web/plaque_compact.py`,
`api_web/etabli_compact.py` ; `docs/site/REFONTE_ETABLI.md`, « Un seul établi pour les trois modules béton armé »).*

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `beton/treillis.py` | la base des treillis soudés (Øl/Øt/el/et), la SEULE du site depuis le 29/12/2026 (la copie de l'écran Streamlit, `modules/treillis.py`, que la note PDF lisait encore, est retirée : migration, étape 5) ; plus `est_canonique` et `fils`. Le module Prédalles l'emploiera |
| `beton/dalle/entree.py` | les listes, bornes et défauts de l'écran, les classes de béton (`beton_classes.json`, lu depuis le paquet), la normalisation stricte d'une dalle |
| `beton/dalle/moteur.py` | les couches, le centre de gravité, le calcul d'une section, les vérifications dans l'ordre de l'écran, les avertissements, le sélecteur de la nappe de base — et le **format complet** (entrée, sortie) dans sa docstring |
| ~~`beton/dalle/fichier.py`~~ | RETIRÉ le 28/12/2026 (migration, étape 4) : il lisait un fichier de l'écran (« 💾 Enregistrer » : `dalle_ba.json`) ; le site n'ouvre plus les fichiers de l'ancienne application |
| `tests/test_dalle_moteur.py` | données, contrôles à la main, parité (calcul, couches, écran, note PDF, fichier), couverture, sélecteur, fichiers, format, pureté, **mutations** (169 contrôles, 5 s) |

Chaque fonction reprend l'expression de l'écran **dans le même ordre d'opérations** : les flottants sont identiques au
bit près (99,6 % des comparaisons ; le reste est relu dans les pourcentages de l'écran, à 2·10⁻¹⁶ près).

## 2 · L'API

```python
from beton.dalle import moteur as M

M.classes_beton() -> dict                       # beton_classes.json (copie ; lecteur : beton/donnees/classes.py)
M.nouvelle_dalle() -> dict                      # « Dalle 1 », bande 100 × 20 cm, C30/37, B500, enrobage 3, principale Y, γs 1,5
M.nouvelle_section(nom="A") -> dict             # sans sollicitation, un treillis 10/10/100/100 sur chacune des quatre nappes
M.nouvelle_couche(base=True) -> dict            # base : treillis 10/10/100/100 ; renfort (bouton ＋) : 3 Ø12 « n barres »
M.nom_section_suivant(dalle) -> str             # la première lettre libre (A, B, …, Z, AA…)
M.normaliser(dalle) -> dict                     # complétée et contrôlée ; ValueError hors du domaine de l'écran
M.verifier(dalle) -> dict                       # le calcul de toutes les sections
M.candidats_base(dalle, i_section, face, familles=None) -> list   # face = "inf_x" | "sup_x" | "inf_y" | "sup_y"
```

**Entrée** (cm, kN, kN·m par bande ; Ø et espacements en mm ; une clé absente ou `null` prend le défaut de l'écran) :

```json
{"nom": "D1", "b": 100, "h": 20, "beton": "C30/37", "fyk": 500, "enrobage": 3.0, "dir_principale": "Y",
 "gamma_s": 1.5, "jeu_premier_lit": 0.0,
 "sections": [{"nom": "A", "Mx_inf": 28, "Mx_sup": 12, "My_inf": 35, "My_sup": 9, "V": 60,
               "faces": {"inf_y": {"couches": [{"type": "treillis", "treillis": "10/10/100/100"},
                                               {"type": "n_barres", "n": 3, "d": 12, "dist": 8.0}], "yG": null},
                         "inf_x": {}, "sup_x": {}, "sup_y": {}}}]}
```

Une couche garde ses quatre réglages (treillis, Ø, espacement, nombre) quel que soit son type, comme l'écran : seul le
type dit lequel compte. `dist` (axe imposé, cm) et `yG` (centre de gravité imposé) valent `null` tant que rien n'est
saisi : le calcul prend alors l'automatique.

**Sortie** de `verifier` (JSON strict, nombres non arrondis) : `reference`, `dalle` (normalisée), `materiaux`,
`sections` (chacune : `titre`, sollicitations, `principale`, `statut`, `taux_max`, `gouvernant`, `grandeurs`,
`faces` — la géométrie de chaque couche —, `verifications` dans l'ordre de l'écran), `taux_max`, `statut`,
`gouvernant` (`section`, `nom`, `cle`, `titre`, `taux`), `avertissements` (`enrobage_nul`, `d_utile_negatif`,
`nappes_confondues`). Chaque vérification porte `valeur`, `limite`, `taux` = valeur / limite (le pourcentage du
bandeau de l'écran ÷ 100), `etat`, `motifs` et ses `formules` (`termes` → `resultat`), recalculables depuis leurs seuls
termes (le test le fait pour les 5 478 formules des cas).

## 3 · La méthode du bureau (celle de l'écran, formules de la poutre appliquées à une bande)

Unités : b, h, axes en cm ; Ø et espacements en mm ; M en kN·m et V en kN **par bande** de largeur b ; aires en mm².

1. **Matériaux.** fyd = fyk / γs (γs « coefficient acier ELS », 1,5 par défaut, commun à toutes les dalles de la note) ;
   fctm = 0,30·fck^(2/3) ; α_b et μ (μ_a500 ou μ_a400) lus dans `beton_classes.json` ;
   τ_adm,I = 0,016·fck,cube / 1,05.
2. **Couches.** Treillis : As/m = π·Øl²/4 × 1000 / el (la nomenclature est la seule source) ; barres Ø/e :
   π·Ø²/4 × 1000 / e ; « n barres » : n·π·Ø²/4 / (b/100) — n barres posées dans la bande. Les couches d'une nappe
   **s'additionnent** ; As de la nappe = Σ As/m × b/100.
3. **Axe d'une couche** (automatique) : enrobage + ½ Ø arrondi au 0,5 cm **supérieur** + jeu premier lit (Ø porteur
   pour un treillis) ; un enrobage nul est lu 3,0 cm. Un axe saisi le remplace. **Révisé le 13/11/2026 (lot 3, la règle
   de position, `beton/position.py` ; `docs/site/DALLES_FUSION.md` § 9)** : la position RÉELLE de la couche est
   c + Ø/2 (Ø réel) — ou la position saisie ; son axe de CALCUL est ⌈réel + jeu de pose⌉ au pas d'arrondi (0,5 cm par
   défaut) : Ø12, c = 3, jeu 1 : 3 + 0,6 + 1 = 4,6 → 5,0 cm.
4. **Centre de gravité et hauteur utile.** y_G = Σ As/m·e / Σ As/m (ou la valeur saisie) ; d = h − y_G ; d ≤ 0 rend
   la nappe « nok » ; les formules prennent max(d ; 0,1 cm).
5. **Hauteur.** h_u,min(M) = √(M·10⁶ / (α_b·b·μ)) (b en mm) ; CHAQUE famille sollicitée (inf. X, sup. X, inf. Y,
   sup. Y) demande h_u,min(M) + son y_G, et la **plus exigeante** est retenue (audit C-1 du 15/09/2026 ; à égalité,
   l'ordre inf. X, sup. X, inf. Y, sup. Y) ; sans moment, h_min = y_G de la nappe inférieure X. Conforme si h_min ≤ h ;
   taux h_min / h.
6. **Flexion, nappe par nappe, direction par direction.** As,req = M·10⁶ / (fyd·0,9·d) ; As,min = max(0,26·fctm/fyk·b·h ;
   0,0013·b·h ; 0,25·As,req de la face **opposée de la même direction**) — h et non d, comme la poutre ;
   As,max = 0,04·b·h. Conforme si d > 0, As ≥ max(As,req ; As,min) et As ≤ As,max ; taux max(As,req ; As,min) / As.
7. **Effort tranchant** (v2.1) : une dalle ne reçoit pas d'étriers. τ = V·10³ / (0,75·b·h) ≤ τ_adm,I (le seuil
   « pas besoin d'étriers ») ; vérifié seulement si V > 0 ; taux τ / τ_adm,I.
8. **Statuts.** Section : « nok » si une vérification l'est ; dalle : la même fusion sur ses sections. Toutes les
   comparaisons sont larges (≤) : une valeur pile à la limite est conforme (bornes exactes prouvées).
9. **Ordre** (audit I-3) : hauteur, inf. principale, inf. secondaire, sup. principale, sup. secondaire, tranchant. La
   direction principale (Y par défaut) n'entre dans **aucune** formule : elle ordonne l'affichage, la note, les dessins.

## 4 · D'où vient chaque grandeur

`grandeurs` d'une section → `modules/dalle.py` (`r` = le dict rendu par `_dimensionnement_compute_states`, `D` =
`r["dirs"][dk]` ; `<f>` = `inf_x`, `sup_x`, `inf_y`, `sup_y`).

| Grandeur | Sens | Dans l'écran |
|---|---|---|
| `beton`, `fck`, `fck_cube`, `alpha_b`, `mu` | classe et données de `beton_classes.json` | `r["beton"]`, `beton_data[beton]`, `r["alpha_b"]`, `r["mu_val"]` |
| `fctm` | 0,30·fck^(2/3) | `r["fctm"]` |
| `fyk`, `gamma_s`, `fyd` | nuance, coefficient acier, fyk / γs | `r["fyk"]`, `r["gamma_s"]`, `r["fyd"]` |
| `tau_1`, `tau_2`, `tau_4` | τ_adm,I, II, IV (seul I est employé) | `r["tau_1"]`, `r["tau_2"]`, `r["tau_4"]` |
| `b`, `h` | largeur de bande, épaisseur (cm) | `r["b"]`, `r["h"]` |
| `enrobage`, `enrobage_calcul` | saisi ; lu par le calcul (0 → 3,0) | `KD("enrobage_beton")`, `_auto_dist_couche` (« or 3.0 ») |
| `jeu_premier_lit` | le JEU DE POSE (règle du 13/11/2026, `beton/position.py`) : ajouté à la position réelle de chaque couche avant l'arrondi ; 1 cm par défaut | `jeu_enrobage_cm` (paramètre global ; l'écran l'ajoutait après le demi-Ø arrondi, 0 par défaut) |
| `arrondi` | le pas d'arrondi de l'axe de calcul (0, 0,5 ou 1 cm ; 0,5 par défaut) : e = ⌈réel + jeu⌉ | — (l'écran arrondissait le seul demi-Ø, au 0,5 cm) |
| `Mx_inf`, `Mx_sup`, `My_inf`, `My_sup`, `V` | sollicitations de la section | `KS("Mx_inf")`… ; `r["V_val"]` |
| `principale` | direction principale (« x » / « y ») | `r["principale"]` |
| `As_pm_<f>` | Σ As/m des couches | `D["As_inf_pm"]`, `D["As_sup_pm"]` |
| `As_<f>` | As de la nappe sur la bande | `D["As_inf_total"]`, `D["As_sup_total"]` |
| `yG_calcule_<f>` | Σ As·e / Σ As | `_layers_geometry(…, use_manual=False)` |
| `yG_<f>` | y_G retenu (saisi ou calculé) | `D["e_cdg_inf"]`, `D["e_cdg_sup"]` |
| `yG_impose_<f>` | y_G saisi ? | `_ycdg_manual` |
| `d_<f>` | h − y_G | `D["d_utile_inf"]`, `D["d_utile_sup"]` |
| `d_calc_<f>` | max(d ; 0,1) | `d_calc_inf`, `d_calc_sup` (locales) |
| `geometrie_<f>_ok` | d > 0 | `D["geom_inf_ok"]`, `D["geom_sup_ok"]` |
| `M_<f>` | le moment de la nappe | `D["M_inf_val"]`, `D["M_sup_val"]` |
| `As_req_<f>` | M / (fyd·0,9·d) | `D["As_formule_*"]` = `D["As_req_*_final"]` |
| `As_min_ec`, `As_min_plancher`, `As_min_base` | 0,26·fctm/fyk·b·h ; 0,0013·b·h ; leur max | `r["As_min_ec"]`, `r["As_min_plancher"]`, `As_min_base` (local) |
| `As_min_opposee_<f>` | 0,25·As,req de la face opposée, même direction | `0.25 * As_formule_*` (local) |
| `As_min_<f>` | As,min retenu | `D["As_min_inf_eff"]`, `D["As_min_sup_eff"]` |
| `As_min_terme_<f>` | le terme qui gouverne (`ec`, `plancher`, `opposee`) | nommé par le moteur |
| `besoin_<f>` | max(As,req ; As,min) | `besoin_dim` (`_render_face_armatures`) |
| `etat_<f>` | état de la nappe | `D["etat_inf"]`, `D["etat_sup"]` |
| `As_max` | 0,04·b·h | `r["As_max"]` |
| `face_hauteur`, `M_hauteur`, `yG_hauteur` | la famille la plus exigeante | `r["M_max"]`, `r["e_cdg_gov"]` (la face est nommée par le moteur) |
| `hu_min`, `h_min`, `etat_hauteur` | h_u,min ; h_u,min + y_G ; état | `r["hmin_calc"]`, `r["h_min_dalle"]`, `r["etat_h"]` |
| `etat_inf`, `etat_sup` | fusion des deux directions (les bandeaux de synthèse) | `r["etat_inf"]`, `r["etat_sup"]` |
| `tau`, `tau_adm`, `etat_tau` | τ ; τ_adm,I ; état | `r["tau"]`, `r["tau_adm"]`, `r["etat_tau"]` |

Chaque couche (`faces[<f>]["couches"]`) : `As_pm` = `_couche_as_per_m`, `e` = `_dist_couche_eff`, `e_auto` =
`_auto_dist_couche`, `libelle` = `_couche_label`, `d` = `_couche_diam_mm`, `valeur` (légende de la coupe) =
`_couche_valeur` de la note PDF.

## 5 · La preuve de parité

`tests/test_dalle_moteur.py` charge chaque note dans l'état de l'écran (`st.session_state`, clés `KD` / `KS`), passe
par le début d'un run (`_ensure_global_defaults`, `_init_dalles_if_needed` : défauts, migrations, coercitions) et les
synchronisations des champs « Dist. axe » et « CDG », puis compare au moteur :

- **le calcul** : TOUTES les clés de `_dimensionnement_compute_states` et de ses `dirs` (une clé ajoutée à l'écran
  fait rougir le test tant qu'elle n'est pas comparée) ; chaque couche (`_couche_as_per_m`, `_dist_couche_eff`,
  `_auto_dist_couche`, `_couche_label`, `_couche_diam_mm`) ; chaque nappe (`_layers_geometry`, avec et sans y_G saisi) ;
- **l'écran** : `render_dimensionnement_right` est exécuté avec un faux `st` qui enregistre, et un espion sur
  `open_bloc_left_right` lit le titre, le texte de droite, l'état et le POURCENTAGE EXACT (flottant) de chaque bloc ;
  les deux lignes de la hauteur, la ligne de τ, les lignes Aₛ,req / Aₛ,min / Aₛ,max / Aₛ fourni ET leurs infobulles
  (formules et valeurs), le message « d utile ≤ 0 », les lignes du tableau des couches, l'icône de chaque section et de
  chaque dalle ;
- **la note PDF** : `modules/export_pdf_dalle._compute_section`, seconde copie du calcul dans l'écran (*29/12/2026 :
  cette copie est retirée — la note du site lit ce moteur, migration, étape 5*) ;
- **le fichier** : ce que « 💾 Enregistrer » écrit (`_build_save_payload`), relu par `beton/dalle/fichier.py`,
  redonne la note (*28/12/2026 : ce lecteur est retiré ; ses six empreintes ont quitté le gel par une révision écrite*).

**79 notes, 88 dalles, 135 sections** : 47 cas écrits (défauts, bidirectionnelle complète, principale X, renforts en
« n barres » posés à l'automatique et à 8 cm, audit C-1, barres partout, les cinq bétons, B400, γs 1,0 / 1,15 / 1,5 /
2,0, jeux, enrobages 0 à 20 cm, bandes de 20 à 500 cm, épaisseurs de 5 à 100 cm, τ au-delà, acier insuffisant et
excessif, chaque terme de As,min, y_G saisis, axes saisis au-delà de h, V seul, égalités, chaque famille qui gouverne
la hauteur, treillis hors de la base, espacements et nombres aux bornes, valeurs non entières, plusieurs dalles), 24
tirages à graine fixe, 6 notes tirées à deux dalles et 2 **bornes exactes** construites avec l'écran (τ = τ_adm,I et
h = h_min au flottant près : les comparaisons sont « ≤ » et non « < »). 25 145 comparaisons numériques, 25 043
identiques au bit près, écart maximal 1,7·10⁻¹⁶ (tolérance 10⁻⁹). Un contrôle de **couverture** exige que les cas
atteignent 63 situations (chaque état, chaque motif, chaque terme de As,min, chaque type de couche en base et en
renfort, 1 à 4 couches, chaque famille qui gouverne la hauteur, chaque avertissement, les bornes…).

Aussi : quatre cas recalculés **à la main** (formules en N et mm : les chiffres de `tests/test_dalle_bidir.py`,
707 / 566 / 182 / 242 mm², y_G = 4,86 cm, l'audit C-1 19,6 cm), la base des treillis contrôlée **à la main** (ses dix
treillis et chaque fonction, sur des valeurs écrites dans la suite — jusqu'au 29/12/2026, comparée fonction par fonction
à la copie `modules/treillis.py`, retirée), le **sélecteur** (6 nappes × 40 candidats repassés par l'écran), les **fichiers**
de l'écran (migration v1, saisies remplacées en silence et relevées, refus), le **format** (JSON strict, 37 saisies
hors domaine refusées, formules recalculées depuis leurs termes, les 53 grandeurs nommées ici et dans la docstring) et
la **pureté** : un sous-processus dont `sys.meta_path` refuse streamlit, pandas, reportlab, numpy, matplotlib, scipy et
`modules/` charge le moteur, calcule les 88 dalles, le sélecteur et un fichier, et ne charge que la bibliothèque
standard — sous Python 3.12 et 3.13, résultats identiques.

**Mutations** (section 9 du test) : 25 altérations de la source du moteur, rechargée sous un autre nom et comparée à ce
que l'écran a rendu — coefficients (0,9 ; 0,25 ; 0,26 ; 0,0013 ; 0,04 ; 0,75 ; exposant de fctm ; fyd), bornes « ≤ »
changées en « < » (τ, hauteur), τ_adm,II au lieu de I, la face opposée de As,min, As ≤ As,max oublié, la règle de
l'audit C-1, b en cm dans h_u,min, l'arrondi du demi-Ø, le jeu, l'enrobage nul, l'axe et le y_G saisis ignorés, la
largeur de bande ignorée (« n barres », As de la nappe), le plancher de d, l'ordre de l'écran, la direction
principale : **chacune fait rougir au moins une note**.

## 6 · Ce que le moteur ne couvre pas (et le site non plus)

- la **note de calcul PDF** (`modules/export_pdf_dalle.py`) : le bouton est grisé sur le site ; *révision du 09/11/2026
  (PDF-D)* : le site la fait désormais lui-même, par ce générateur inchangé, sur les axes du site et contrôlée contre ce
  moteur (`api_web/note_dalle.py`, `docs/site/DALLES_FUSION.md` § 6) — le bouton s'allume quand
  `site/web/construire.NOTE_PDF` la nomme ; *révision du 29/12/2026 (migration, étape 5)* : ce générateur et son second
  calcul sont retirés, la planche lit ce moteur (`api_web/note_dalle.planche`) — la mise en page reste celle de `ndc_pdf/` ;
- l'écran Streamlit : **unités d'affichage** (cm / mm, mm² / cm² : le site écrit toujours cm et mm², comme la note),
  **informations du projet** (le site a les siennes : note, chantier, indice), **Réinitialiser** (le site : nouvelle
  note) ;
- les **surépaisseurs** (annoncées « non couvertes » par l'écran lui-même) ;
- l'écran ne vérifie **ni l'espacement maximal des barres** (EC2 §9.3.1.1(3) : 3h ≤ 400 mm en principale, 3,5h ≤ 450 mm
  en secondaire) **ni la section minimale de la direction secondaire** (20 % de la principale, §9.3.1.1(2)) : la
  direction principale n'entre dans aucune formule. Le moteur reproduit l'écran ; ces deux contrôles sont à décider
  par le bureau (ils seraient du calcul NOUVEAU, à valider). *Audit du 28/11/2026 (DE-02) : le site le DIT désormais —
  sous le résultat, dans les fenêtres de calcul et dans la note PDF (« Non vérifiés : l'espacement des barres et
  l'armature secondaire minimale (EN 1992-1-1 §9.3.1.1), la flèche et la fissuration. ») ; le choix reste au bureau (§ 9).*

## 7 · Défauts constatés dans l'écran Streamlit (non corrigés : le moteur reproduit, le site les dit)

1. **Nappes X et Y d'une même face calculées au même niveau** — **non conservatif.** L'axe automatique ne dépend que
   de l'enrobage et du Ø de la couche : les nappes inférieures X et Y (deux treillis 10/10/100/100 par défaut) sont
   toutes deux à 3,5 cm, alors que croisées l'une passe sur l'autre (au moins (Øx + Øy)/2 = 1,0 cm plus haut). La nappe
   du dessus a en réalité d = 15,5 cm et non 16,5 : l'As,req réel est 6,5 % plus grand que celui calculé (16,5 / 15,5), et
   h_min est sous-estimé de 1 cm. Le moteur reproduit et
   rend l'avertissement `nappes_confondues` ; le site l'affiche et propose de saisir l'axe. *Révision du 09/11/2026 :
   tranché — le site empile la direction secondaire sur la principale par `dist` (option de note « nappes empilées »,
   vraie pour une note neuve ; voir l'encadré en tête et `docs/site/DALLES_FUSION.md` § 4) ; le moteur reste tel quel.
   Le soir même, l'option est retirée : toujours empilé, renforts secondaires compris (encadré en tête).*
2. **Saisies ramenées en silence.** Un moment ou un effort tranchant saisi négatif devient 0 (`max(0, …)` au début de
   chaque run : la nappe passe « ok ») ; un axe (« Dist. axe ») ou un centre de gravité (« CDG ») illisible ou nul est lu
   « automatique » ; une désignation de treillis illisible (ancien fichier) est lue 0 mm²/m avec un Ø de 10 mm ; à
   l'ouverture d'un fichier, une classe de béton inconnue devient C30/37, une nuance autre que 400/500 devient 500, un
   type ou un Ø inconnu le défaut, un espacement ou un nombre hors bornes est borné. Le moteur et le site **refusent**
   ces saisies avec un message ; la lecture d'un fichier les **relève** (`remarques`).
3. **Enrobage nul lu 3,0 cm.** Le champ accepte 0 (`min_value=0.0`), `_auto_dist_couche` lit `enrobage or 3.0` : le
   champ affiche 0, le calcul et la note PDF prennent 3 cm. Reproduit, avec l'avertissement `enrobage_nul`.
4. **Le calcul est écrit deux fois** : `_dimensionnement_compute_states` (écran) et `_compute_section` (note PDF). Elles
   sont aujourd'hui identiques (le test le prouve à chaque passage) ; une correction dans l'une seulement les ferait
   diverger.
5. **Unités cm² partielles** : en « cm² », seul le bandeau d'une nappe change d'unité ; les lignes Aₛ,req, Aₛ,min,
   Aₛ,max et Aₛ fourni restent en mm².
6. Ni « ajouter une dalle » (seulement « copier »), ni suppression de la dalle 1 ou de la section 1 : le site permet
   d'ajouter, copier et supprimer n'importe quel élément (jamais le dernier).
7. **Aucune borne haute** sur les sollicitations (champ texte), le jeu premier lit, l'axe d'une couche ni le centre de
   gravité : 10³⁰⁰ kN·m donne un taux de 10¹⁵⁰ %, 10³⁰⁸ un « inf ». Le site refuse l'absurde (ci-dessous, § 8).

## 8 · Le module du site : ce que la relecture indépendante du 07/11/2026 a vérifié et changé

**Vérifié.** Les chiffres AFFICHÉS par le site (routeur → fragments HTML) contre ceux que l'écran Streamlit AFFICHE
(`render_dimensionnement_right` rejoué avec un faux `st`), sur 23 notes variées (défauts, bidirectionnelle, principale
X, renfort posé à 8 cm, audit C-1, barres partout, B400 et γs 1,15, enrobage nul, bandes de 20 et 500 cm, h = 5 et
100 cm, τ dépassé, **τ et A_s pile à la limite**, acier excessif, A_s,min de la face opposée, y_G saisis, quatre couches,
décimales et jeu, trois sections et deux dalles, V seul, C50/60) : 1 664 comparaisons (h_u,min, h_min, y_G, h,
A_s,req, A_s,min, A_s,max, A_s, A_s/m, τ, τ_adm,I, titres, états, couleurs, pourcentages), **aucun écart** hors la règle
d'arrondi du site qui ne change jamais de bande de couleur (`C.pct`).

**Changé dans le module du site** (le moteur et ses chiffres sont inchangés ; `tests/test_api_web_dalle.py`, § 12) :

- **Le verdict ne nomme plus une vérification conforme quand la dalle ne l'est pas.** Le moteur nomme la plus chargée ;
  une nappe peut être non conforme SOUS 100 % (acier excessif A_s > A_s,max, d utile ≤ 0) pendant qu'une autre, conforme,
  est plus chargée : le verdict affichait alors « hauteur 59 % ≤ … » sur fond rouge. La règle du site (`gouvernante`,
  un CHOIX parmi les vérifications du moteur) : dans une dalle non conforme, la plus chargée des non conformes, avec la
  comparaison qui la rend non conforme (« A_s = 50 265 mm² > A_s,max = 8 000 mm² · acier excessif ») ; le résumé de la
  note, la liste des dalles, les sections et la ligne gouvernante du tableau suivent la même règle. Une ligne non
  conforme sous 100 % dit pourquoi (« Ø40/25 · acier excessif »).
- **Bornes propres au site, contre l'absurde** (l'écran n'en a pas) : une sollicitation au plus 100 000 kN·m ou kN (la
  plus forte bande du domaine, 5 m × 100 cm en C50/60, porte moins de 20 000 kN·m et 4 000 kN) ; le jeu premier lit,
  l'axe d'une couche et un centre de gravité au plus 100 cm (l'épaisseur maximale). Refus avec un message à la saisie,
  erreur claire à la relecture d'un .stab. Le verrou ne lit plus « false » comme vrai ; un chemin introuvable est dit en
  français ; « dalles » qui n'est pas une liste est une note abîmée (refusée) et non une note neuve.
- **La lecture d'un fichier de l'écran** suit `_load_from_payload` quand « dalles » n'est pas une liste (la dalle 1
  neuve) au lieu de lever une erreur de Python (`tests/test_dalle_moteur.py`, § 6).
- **Les dessins** : la hauteur utile cotée dans chaque coupe est celle de la face TENDUE de la direction (la supérieure
  sur appui) et non toujours l'inférieure ; la légende écrit « axe à 35 » (le « e = » se confondait avec l'espacement
  des barres Ø/e).
- **Les formules** écrivent y_G et d au 1/100 de cm (« 13,1 + 3,8 », et non « 13,1 + 3,7951 ») ; les comparaisons du
  verdict ne se coupent plus au milieu d'un membre ; une couche de treillis dit ses fils porteurs « Ø10/100 » ; le champ
  de l'axe d'une couche est nommé « axe », suivi de « auto » ou du bouton « saisi ↺ » (retour à l'automatique).

**Non couvert, écrit ici :** les unités d'affichage de l'écran (cm / mm, mm² / cm² : partielles dans l'écran lui-même,
défaut 5) — le site écrit toujours cm et mm², comme la note PDF ; la note PDF (bouton grisé).


## 9 · Audit du 28/11/2026 — ce qui a changé, pourquoi, l'effet mesuré

Un audit indépendant du module (formules et essais), chaque constat revu par un vérificateur adverse. Les corrections
sont MINIMALES et chacune a son contrôle dans `tests/test_audit_dalle.py` (l'ancien et le nouveau résultat dans
l'intitulé ; chacun rougit quand on retire sa correction — essayé constat par constat). **Aucun chiffre du moteur des
dalles ne change** ; deux chiffres du JOINT d'une prédalle changent dans un cas déjà averti (DE-12). Les défauts non
conservatifs d'abord.

| Constat | Ce qui a changé | Effet mesuré (avant → après) |
|---|---|---|
| **DE-01** (non conservatif, majeur) | `api_web/dalle_positions.avertissements_positions`, appelé par `annoter` : une couche dont le bord entre dans l'enrobage (`couche_dans_enrobage`, grave), deux couches de directions différentes qui se traversent (`couches_croisees`, sauf les paires que le moteur dit déjà : `nappes_confondues`, `croisement_sur_predalle`), un y_G imposé hors des axes de calcul de sa face (`yG_hors_couches`, grave quand il est au-dessous). Écran et note PDF, une source (`r["avertissements"]`). | Note neuve, M_y,inf = 30, fils Y saisis à 1 cm (c = 3) : d = 18,0 au lieu de 15,5 cm, A_s,req = 556 au lieu de 645 mm² (− 14 %), « Conforme » **sans un mot** → le même calcul et l'avertissement grave « le bord de ses fils (0,5 cm) entre dans l'enrobage (c = 3 cm ; au moins c + ½ Ø = 3,5 cm d'axe) — le d de la face est surestimé ». y_G imposé à 2 cm : − 14 % sans un mot → « y_G imposé à 2 cm, hors de ses couches … surestimé ». Renfort Y saisi au niveau des fils X : « … se traversent ». |
| **DF-09** (non conservatif, mineur) | `beton/predalle/joint.ecart_libre` et l'avertissement `joint_recouvrement_ecarte` : la distance libre verticale entre la couture et la base qu'elle recouvre, au-delà de min(4 Ø ; 50 mm). La longueur ne change pas (la lecture de §8.7.2(3) est au bureau, ci-dessous). | Prédalle 25 / 12, treillis 8/8/150/150 : 74 mm > 32 mm, l₀ = 428,9 mm (2 × 45 cm) **sans un mot** → l'avertissement « … §8.7.2(3) allonge alors le recouvrement ; la longueur affichée … ne le fait pas : à vérifier ». Peau de 6 cm : 10 mm, rien. |
| **DE-12** (non conservatif, mineur) | `joint.poser` (alors `termes_pose`) : quand la base principale sort de la peau, la couture repose SUR elle (le plus haut des appuis porte) ; `couture["pose_sur"]` et l'écran le disent. | Prédalle 20 / 3, treillis 10/10/100/100, couture Ø8/100, M_x,inf = 22,5 : couture 3,4 → 4,4 cm, axe 4,5 → 5,5, d 15,5 → 14,5 cm, A_s,req 483,9 → 517,2 mm², 96 % conforme → **103 % non conforme**. Peau de 3 à 6 cm : d au joint n'est plus jamais plus grand qu'en pleine prédalle (avant : 15,5 > 14,5 à h_p = 3). |
| **DE-02** (majeur) et **DF-06** | Le périmètre de la dalle n'est plus la phrase de la poutre (`api_web/dalle.NON_VERIFIEES_CSP`, `dalle_predalle.NON_VERIFIEES_DALLE`, `TAU_NOTE`) : il dit l'espacement des barres et l'armature secondaire minimale (EC2 9.3.1.1) non vérifiés, et que τ ≤ τ_adm,I est le seuil de la méthode du bureau aux efforts de service, pas le V_Rd,c. Le « Vérifié » de la prédalle est resserré : la note PDF garde ses observations sous la coupe (mesuré : au-delà d'environ 450 caractères, deux prédalles d'essai les renvoyaient en fin de planche, sur une seconde page). | « Non vérifiées : la flèche et la fissuration. » → « Non vérifiés : l'espacement des barres et l'armature secondaire minimale (EN 1992-1-1 §9.3.1.1), la flèche et la fissuration. » (dalle 20 cm, Ø16/500 — 500 > 400 mm —, « Conforme »). |
| **DF-03** | L'option γs : « γs acier ELS », aide « Coefficient acier ELS de la méthode du bureau … Ce n'est pas le γs = 1,15 de l'EC2 : les moments saisis sont de service » (le mot de la note PDF) ; bornes inchangées. | γs = 1,15 saisi : A_s,req 494,6 au lieu de 645,2 mm² (− 23 %) — le libellé « coefficient partiel » y invitait. |
| **DF-07** | `POS.candidats_base` : un candidat qui fait passer une AUTRE vérification de conforme à non conforme ne tient pas (`degrade`) ; l'étoile ne va jamais à lui ; sa ligne est rouge et dit « rend non conforme : inf. X ». | Dalle 20 cm, Ø10/100 en Y, Ø10/150 en X, M_x,inf = 22, M_y,inf = 20 : ★ Ø12/250 (posée : inf. X 100,04 %, section non conforme) → ★ Ø8/100, section conforme. |
| **DF-08**, **DE-04** | Note PDF (`note_dalle.hauteur_joint`) : quand le joint gouverne la hauteur, le verdict du bloc 1 dit la hauteur minimale AU JOINT (les mots du verdict du joint, sur une ligne : plus long, il passait sur deux lignes et la planche de l'exemple du lot 5 sur deux pages) ; à l'écran, la ligne Hauteur finit par « · joint X ». | Prédalle 14 / 6, M_x,inf = 12,5 : bloc 1 vert « 14 cm ≥ … 13,0 cm » → rouge « 14 cm < hauteur minimale au joint : 15,0 cm », comme l'écran (107 %). |
| **DE-05** | `ndc_pdf/section._bande_dalle` : un libellé de d₁ plus long que son segment s'écrit à DROITE de la ligne de cote (`_libelle_v_droite`), après la cote h. | « d₁ = 4,5 cm » recouvrait « d = 15,5 cm » (pdftotext : « … cmd = 15,5 cm ») → aucune boîte de d₁ ne chevauche une boîte de d (h = 12 à 45 cm, dalle et prédalle). |
| **DE-07** | Les refus disent « (bornes du module) » et « un nombre entier de cm » ; plus de phrase sur l'écran Streamlit ; « Enrobage nul : le calcul pose les couches avec un enrobage de 3 cm. » (écran et note) ; « 1 renfort … le retirerait ». | Textes seulement. |
| **DE-09** | La copie d'une dalle coupe son nom pour que « (copie) » tienne dans 60 caractères. | 58 « D » : 66 caractères puis l'avis « coupé à 60 à l'ouverture » → 60, sans avis. |
| **DF-10** | `ndc_pdf/data._verif_hauteur_dalle` : « √(…) / 10 = 11,6 cm ». | La racine donne des mm (116,4) ; le résultat est en cm. |
| **DE-10** | `dalle.deux_membres` : deux membres qui s'écriraient pareil autour de « > » prennent une décimale de plus, puis deux ; égaux encore, « ≈ » (le taux porte le verdict). | « 785 > 785 » → « 785,43 > 785,40 » ; « 20,0 cm > h = 20 cm » → « ≈ » ; « τ = 0,56 > 0,56 » → « ≈ ». |
| **DE-11** | La formule y_G écrit son résultat au 1/100, comme d et h_min. | « y_G = … = 5,6 cm » puis « d = 20 − 5,56 » → « 5,56 » partout. |

**Non corrigé : DE-08** (« ValueError : » dans un refus) — la correction est dans le routeur COMMUN à tous les modules
(`api_web/routeur.traiter`) : elle change les attentes de cinq suites et trois photos d'autres modules (bois, SAF,
fondation de grue), que d'autres corrections touchent en même temps. À faire une fois, après la fusion : `str(e)` seul
pour une `ValueError`, la classe dans un champ à part.

### Audit du 28/11/2026 — choix à trancher par le bureau

Ces constats sont confirmés, mais les corriger demande une méthode, une lecture de norme ou un paramètre que seul le
bureau fixe : ils ne sont PAS codés. Chacun avec son effet mesuré (moteur du 28/11/2026) et la décision à prendre.

1. **DF-01 — l'effort tranchant (non conservatif, majeur).** La méthode du bureau vérifie τ = V·10³/(0,75·b·h) ≤
   0,016·f_ck,cube/1,05 avec V de SERVICE, sur h, sans effet d'échelle ni ρl. C30/37, treillis 10/10/100/100,
   M_y,inf = 10 : le site rend 94,6 % pour h 20 / V 80, h 30 / V 120 et h 50 / V 200 ; l'EC2 6.2.2 (valeurs recommandées,
   de mémoire) donne V_Rd,c = 92,2 / 126,6 / 187,1 kN, soit 1,35·V/V_Rd,c = 117 / 128 / 144 % (et V seul déjà 107 % à
   h = 50). **À décider** : garder la méthode (le périmètre le dit désormais, DF-06), ou ajouter une vérification
   V_Ed ≤ V_Rd,c (γ_F déclaré, ANB à relire), ou au moins travailler sur d comme le classeur des grues.
2. **DF-02 — la flexion à l'ELS contre l'ELU de l'EC2 (non conservatif, mineur).** A_s = M_ser/(f_yk/1,5·0,9·d) : pile à
   la limite h_u,min (M_y,inf = 53,21 sur 20 cm, A_s,req = 1 144 mm²), l'ELU de l'EC2 demande 1 230 mm² pour
   r = M_ELU/M_ELS = 1,40 (rapport 0,93), 1 330 pour r = 1,50 (0,86), avec α_cc = 0,85 ; à 20 % de la limite, la méthode
   donne plus que l'ELU (1,02 à 1,05). **À décider** : garder la méthode (question 6, α_cc et γs), écrire son domaine de
   validité, ou ajouter un contrôle ELU quand M_Ed est saisi.
3. **DF-05 — l'EC2 9.3.1.1(2) et (3) (non conservatif, mineur ; question 11).** Ni les 20 % de la direction secondaire ni
   l'espacement maximal ne sont vérifiés. h = 25, Ø16/100 en Y (2 010,6 mm²/m), Ø10/200 en X (392,7 = 19,5 %),
   M_y,inf = 60 : « Conforme ». h = 10, c = 2, Ø8/250 : l'étoile peut proposer 250 mm > 2h = 200 mm (zone de moment
   maximal). Le site le DIT désormais (DE-02). **À décider** : la lecture des 20 % (armature posée ou requise), les
   valeurs de s_max,slabs de l'ANB, avertissement ou état « non conforme », et le filtre de l'étoile.
4. **DF-04 — μ de la table du bureau (mineur).** Les μ de `beton_classes.json` sont ½k(1 − k/3) avec k pour σs = 0,6·f_yk
   (C30/37 B500 : 0,1708 ≈ 0,1709), alors que l'acier est dimensionné à f_yk/1,5 : avec σs = 333,3, μ = 0,1616 et
   h_u,min serait 2,8 % plus grand (11,64 → 11,97 cm pour M = 30). Déjà écrit dans `FONDATIONS_GRUE_ETUDE.md` § 4.
   **À décider** : garder la table (et l'écrire ici), ou la recalculer (octets publiés, regel, RV3).
5. **DE-06 — d ≤ 0 sur une face, A_s,min absurde sur l'opposée (mineur).** Fils Y saisis à 25 cm sur h = 20 : d = − 6 cm,
   A_s,req pris sur d = 0,1 cm (100 000 mm²), la face supérieure Y demande 0,25 × 100 000 = 25 000 mm² et s'affiche
   « > 999 % ». La dalle est déjà non conforme (rien de non conservatif) ; c'est la parité Streamlit. **À décider** :
   l'affichage seul (« A_s,min fictif : la face opposée est hors de l'épaisseur »), le moteur restant tel quel.
6. **DE-13 — des couches très écartées au même bras de levier (mineur, à confirmer).** h = 30, M_y,inf = 65, un renfort
   3 Ø12 monté à 24 cm (5 cm du dessus, dans la zone comprimée) : y_G = 10,68, d = 19,32, A_s,req = 1 122 ≤ 1 125 mm²,
   « Conforme » ; à l'ELS élastique, le renfort est comprimé et la base travaille à environ 357 N/mm² > 333. **À
   décider** : un avertissement (couche au-delà de h/2, ou écart > 0,1·h), une borne aux flèches ▲, ou une méthode qui
   pondère chaque couche.

Et ce que les corrections laissent au bureau :

- **DE-01** : REFUSER à la saisie une position dont le bord entre dans l'enrobage (comme les flèches ▲▼) plutôt que
  l'avertir — le site avertit seulement (la saisie reste libre).
- **DE-03** : la gravité de « superieure_dans_predalle » (grave aujourd'hui, comme les deux avertissements de la peau).
- **DF-09** : la lecture de §8.7.2(3) — seuil min ou max(4 Ø ; 50 mm), allongement de l'excédent ou de la distance
  entière, et son application à un écart vertical au travers d'une reprise (EN 13747) — avant d'allonger l₀
  (h_p = 12, Ø8 : 45 cm → 50 ou 55 cm de chaque côté selon la lecture).
- **DF-03** : une borne basse de γs à 1,25 (σs ≤ 0,8·f_yk) ou un avertissement sous 1,5 — les bornes 1 à 2 sont celles
  de l'écran d'origine (les tests de parité jouent 1,0 et 1,15).

**Incertains** : aucun. **Réfutés** : DE-14 (un emoji dans un nom imprimé avec un autre glyphe) — écarté : l'image de la
page montre le bon glyphe ; seul le calque de texte (copier-coller) le perd, un défaut du kit, pas du module.

## 10 · Les saisies, les refus et le rappel du jeu de pose (décision du bureau du 19/12/2026)

- **Un refus répète ce qui a été tapé** par `beton/refus.repete` (le même que la poutre, `POUTRE_MOTEUR.md` § 9) :
  « (reçu −20) », « une valeur non finie », un texte entre « » — jamais « -20.0 » ni « nan ».
- **Le rappel du jeu de pose** sous les coupes de la dalle et de la prédalle (« Barres dessinées à leur position réelle · le
  calcul ajoute … ») se replie à la largeur de la vue (`dessin_dalle.rappel_replie`, l'estimation de l'écran
  `commun.largeur_ecran`) : sur une seule ligne, il sortait de la vue d'une bande de 20 cm (118 unités au-delà du bord).
  L'insécable entre un nombre et son unité, et devant « · », garde « 5 mm » d'un tenant.

- **La hauteur utile** de la note, « d_u = h − e », s'écrit avec le signe moins (`\minus` dans `ndc_pdf/data.py`,
  Traitement du 22/12/2026, T2 ; avant, le trait d'union) ; le jeu d'essai figé, étalon de `NOTE_DE_CALCUL.pdf`, ne
  change pas.
- **Ce qui reste au registre des textes de dessin** (corpus complet du 23/12/2026) : 7 entrées, dans quatre notes
  (« hors plan ») — à la coupe de la page 2 (ou 4), les deux lignes d'une étiquette d'armatures se touchent (« 339 mm²/m »
  et « Inf. Y : 10/10/100/100 ») ; à l'étape 5, avec les dessins.

Contrôle : `tests/test_saisies_beton.py` (bandes de 20 à 100 cm, dalle coulée et prédalle).

## 11 · Les libellés des coupes de la note (lot DH, étape 5, 23/12/2026)

`ndc_pdf/section.py` (la dalle, la prédalle, la poutre). Les libellés de droite se rangent ENSEMBLE, de haut en bas dans l'ordre
des barres qu'ils nomment, chacun à sa hauteur réelle (une ou deux lignes), au plus près de sa barre (`_ranger_libelles` : la
somme des carrés des écarts la plus petite). Avant, dans une dalle mince, « Inf. Y : 10/10/100/100 » s'écrivait sur « 785 mm²/m »
et les lignes de rappel se croisaient ; « prédalle : 6 cm » est un libellé comme les autres. Aucun texte d'une coupe sous 6 pt.
La ligne « On prend … » plus large que sa colonne se replie (`ndc_pdf/styles.py`). Contrôle : `tests/test_note_dalle.py`.

## 12 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Un avertissement** (« y_G imposé à 5 cm, hors de ses couches… d = h − y_G ») porte l'indice de ses symboles ; le titre de la
  section, tapé, est échappé (`dalle_predalle.message_html`, une source pour la dalle et la prédalle).
- **Les refus** (positions, pas, épaisseurs) répètent la saisie telle que tapée ; les textes ne nomment plus ni fichier, ni module.
- La fenêtre des coefficients écrit « l_0 » et « α_6 » comme la note.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 13 · La note : le signe, les petites contraintes, les symboles, les milliers (lot DH, étape 5, décision du bureau du 23/12/2026)

- **Le signe « − »** d'une valeur négative (« d = −2,0 cm ≤ 0 », « espacement entre barres : −19 mm ») : `ndc_pdf/data.fn`, par
  l'écrivain du signe (`acier.ecriture.signe`).
- **Une hauteur utile négative ou nulle** : la formule de l'acier requis prend d = 0,1 cm, comme le moteur et comme la note de la
  poutre — « 10·10⁶ / (333,3 · 0,9 · 1) = 33 333 mm² » ; elle écrivait « … · -20 », qui ne se recalcule pas. Le verdict dit
  « d = −2,0 cm ≤ 0 ».
- **Une petite contrainte garde trois chiffres utiles** : « τ = 0,0716 N/mm² », jamais « 0,07 » (`data.petite`).
- **Les symboles des observations se composent** comme dans les formules (« y_G », « A_s,req », « τ_adm,I ») : la planche
  recopiait le texte de l'écran, sans ses indices (`note_dalle.compose`).
- **Les milliers à l'espace fine** dans les formules et les phrases : « A_s,max = 0,04 · 1 000 · 220 = 8 800 mm² ».
- Le jeu d'essai figé du kit, étalon de `NOTE_DE_CALCUL.pdf`, ne change pas.

Contrôles : `tests/test_ecritures_kit.py` (les écrivains, à l'octet), `tests/test_point_decimal_notes.py` (les notes rendues).
