# Poutre béton armé — le moteur sans Streamlit

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

*Livré le 06/11/2026. Moteur `beton/poutre/` : bibliothèque standard seule, Python 3.12 et 3.13
(donc Pyodide 0.29.5). Extrait de l'écran Streamlit `modules/poutre.py` v2.40 (APP_VERSION 1.2.41),
qui reste la **référence** ; la preuve de parité est `tests/test_poutre_moteur.py`.*

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `beton/poutre/entree.py` | les listes et les valeurs par défaut du module, les classes de béton (`beton_classes.json`, lu depuis le paquet : `beton/poutre/../../beton_classes.json`), la normalisation stricte d'une poutre |
| `beton/poutre/geometrie.py` | la position de chaque lit (distance parement → axe), le centre de gravité y_G d'une face, les aires, la section des étriers |
| `beton/poutre/moteur.py` | le calcul d'une section, les cinq vérifications de l'écran, l'agrégation, le sélecteur d'armatures — et le **format complet** (entrée, sortie) dans sa docstring |
| `tests/test_poutre_moteur.py` | parité avec le module, contrôles à la main, couverture, sélecteur, format, pureté (122 contrôles, 1,5 s) |

Chaque fonction de `geometrie.py` et de `moteur.py` reprend l'expression du module **dans le même
ordre d'opérations** : les flottants sont identiques au bit près (98 % des comparaisons ; le reste
est relu dans les pourcentages de l'écran, à 3·10⁻¹⁶ près).

## 2 · L'API

```python
from beton.poutre import moteur as M

M.classes_beton() -> dict                       # beton_classes.json (copie ; lecteur : beton/donnees/classes.py)
M.nouvelle_poutre() -> dict                     # « Poutre 1 », 20 × 40, C30/37, B500, γs 1,5, une section « A »
M.nouvelle_section(nom="A") -> dict             # 2Ø16 / 2Ø16, un étrier Ø10, pas 30 cm, sans sollicitation
M.nom_section_suivant(poutre) -> str            # la première lettre libre (A, B, …, Z, AA…)
M.normaliser(poutre) -> dict                    # complétée et contrôlée ; ValueError hors du domaine de l'écran
M.verifier(poutre) -> dict                      # le calcul de toutes les sections
M.candidats_armatures(poutre, nom_section, face) -> list   # face = "inf" | "sup"
```

**Entrée** (cm, kN, kN·m ; Ø en mm ; une clé absente ou `null` prend le défaut du module) :

```json
{"nom": "V1", "b": 30, "h": 50, "beton": "C30/37", "fyk": 500, "gamma_s": 1.5,
 "enrobage": 3.0, "jeu_premier_lit": 0.0, "jeu_entre_lits": 1.5,
 "sections": [{"nom": "A", "M_inf": 122, "M_sup": 0, "V": 60,
               "inf": [{"n": 3, "d": 20}], "sup": [{"n": 2, "d": 16}],
               "etriers": [{"type": "etrier", "d": 8}], "pas": 20,
               "yG_inf": null, "yG_sup": null}]}
```

`M_inf` tend la face inférieure (travée), `M_sup` la face supérieure (appui), en valeur absolue.
Lits : du parement vers le cœur, 1 à 4 par face, Ø parmi 6 8 10 12 16 20 25 32 40. Étriers : une
ligne = un étrier (`"etrier"`, 2 brins) ou une épingle (`"epingle"`, 1 brin), Ø parmi 6 8 10 12 ;
les libellés du module (« Étrier », « Épingle ») sont admis. `yG_inf` / `yG_sup` : le champ
« CDG (cm) » de l'écran (null = calculé).

**Sortie de `verifier`** (JSON strict, nombres non arrondis — le site formate) : `reference`,
`poutre` (normalisée), `materiaux`, `sections`, `taux_max`, `statut` (`"ok"`, `"warn"`, `"nok"` :
les états du module), `gouvernant` (`section`, `cle`, `nom`, `taux`), `avertissements`. Une section
de la sortie, abrégée (la section A ci-dessus) :

```json
{"nom": "A", "M_inf": 122.0, "M_sup": 0.0, "V": 60.0, "statut": "ok",
 "taux_max": 0.9588594102326534, "gouvernant": "inf",
 "grandeurs": {"fyd": 333.3333333333333, "alpha_b": 12.96, "mu": 0.1709, "fctm": 2.896468153816889,
               "fck_cube": 37.0, "d_inf": 45.0, "d_sup": 45.0, "yG_inf": 5.0, "yG_sup": 5.0,
               "hu_min": 42.849499727073365, "h_min": 47.849499727073365,
               "As_req_inf": 903.7037037037037, "As_min_ec": 225.92451599771738, "As_min_plancher": 195.0,
               "As_min_opposee_sup": 225.92592592592592, "As_min_sup": 225.92592592592592,
               "As_min_terme_sup": "opposee", "As_max": 6000.0, "As_inf": 942.4777960769379,
               "tau": 0.5333333333333333, "tau_1": 0.5638095238095238, "bande_tau": "I",
               "Ast": 100.53096491487338, "s_th": 25.132741228718345, "s_max": 30.0,
               "s_lim": 25.132741228718345, "s_th_tronque": 25.1, "…": "70 grandeurs en tout"},
 "verifications": [
   {"cle": "inf", "nom": "Armatures inférieures", "valeur": 903.7037037037037,
    "limite": 942.4777960769379, "unite": "mm²", "taux": 0.9588594102326534, "etat": "ok",
    "motifs": [], "As_max": 6000.0, "libelle": "3Ø20",
    "formules": [{"cle": "As_req", "termes": [{"symbole": "M", "valeur": 122.0, "unite": "kN·m"},
                                              {"symbole": "fyd", "valeur": 333.3333333333333, "unite": "N/mm²"},
                                              {"symbole": "k", "valeur": 0.9, "unite": ""},
                                              {"symbole": "d", "valeur": 45.0, "unite": "cm"}],
                  "resultat": 903.7037037037037, "unite": "mm²"},
                 {"cle": "As_min", "…": "…"}, {"cle": "besoin", "…": "…"}, {"cle": "As_max", "…": "…"}]},
   {"cle": "tau", "nom": "Vérification de l'effort tranchant", "valeur": 0.5333333333333333,
    "limite": 0.5638095238095238, "taux": 0.945945945945946, "etat": "ok", "bande": "I",
    "besoin": "pas_d_etriers", "etat_bande": "ok", "…": "…"},
   {"cle": "hauteur", "…": "…"}, {"cle": "sup", "…": "…"}, {"cle": "pas", "…": "…"}],
 "geometrie": {"b": 30.0, "h": 50.0, "enrobage": 3.0, "enrobage_calcul": 3.0,
               "inf": {"lits": [{"n": 3, "d": 20, "distance": 5.0, "As": 942.4777960769379}],
                       "As": 942.4777960769379, "yG": 5.0, "yG_calcule": 5.0, "libelle": "3Ø20"},
               "sup": {"…": "…"},
               "etriers": {"lignes": [{"type": "etrier", "d": 8, "brins": 2}], "d_max": 8.0,
                           "pas": 20.0, "Ast": 100.53096491487338, "resume": "Étrier Ø8"}}}
```

Les vérifications viennent dans l'ordre des blocs de l'écran : `hauteur`, `inf`, `sup`, puis `tau`
et `pas` si V > 0. `taux` = `valeur` / `limite` est le pourcentage du bandeau divisé par 100.
`formules` donne, pour chaque ligne « formule = valeurs = résultat », les termes dans l'ordre de la
formule avec leur unité : le site écrit la phrase, il ne recalcule rien (le test le prouve en
retrouvant chaque résultat à partir de ses seuls termes). `motifs` dit ce qui rend un état non
conforme : `hauteur_insuffisante`, `d_utile_negatif`, `acier_insuffisant`, `acier_excessif`
(As > As,max), `barres_inclinees` (état warn), `cisaillement_excessif`, `pas_trop_grand`.

**Sortie de `candidats_armatures`** : les 30 dispositions d'UN lit (n de 2 à 6, Ø 10 12 16 20 25 32)
pour la face demandée ; chacune remplace les lits de la face et la section est recalculée (le Ø
déplace le lit, donc d), triées par aire : `n`, `d`, `nom` (« 3Ø20 »), `aire`, `distance`, `yG`,
`taux` (besoin / aire), `etat`, `ok`, `statut_section`, `retenue` (la disposition actuelle), `possible` (elle se
pose), `serree` (sous l'espacement de l'EC2), `degrade` et `laisse` (ce qu'elle rend, ou laisse, non conforme : § 10),
`optimal` (l'étoile de l'écran : la plus petite aire qui tient, se pose à l'espacement de l'EC2 et ne rend ni ne laisse
rien non conforme ; aucune quand aucune ne convient).

**Domaine.** `normaliser` refuse (ValueError, avec le chemin du champ) tout ce que l'écran ne permet
pas : clé inconnue, Ø non proposé (Ø14 par exemple), nuance autre que 400 / 500, classe inconnue,
plus de 4 lits, aucune barre, nombre négatif ou infini, pas ou y_G nul. Le module, lui, remplace
sans rien dire quand il relit un fichier (Ø → 16, nuance → 500, classe → C30/37, Ø d'étrier → 10,
lits ramenés à 4) : le moteur ne reproduit pas ces substitutions, il refuse.

**Bornes de l'écran ajoutées par l'audit du 28/11/2026** (la phrase ci-dessus n'était pas tenue) : le « Coefficient
acier ELS » γs de **1 à 2** (`entree.GAMMA_S_MIN`, `GAMMA_S_MAX`, les bornes de la dalle et de la prédalle, une source —
PF-01, F6 : γs = 0,5 donnait f_yd = 1 000 N/mm² et A_s,req = 309 mm² au lieu de 926, section « ok ») ; au plus **50
barres** par lit et un enrobage de **20 cm** (les `max_value` de l'écran Streamlit). Et des bornes propres au site, qui
ne refusent que l'absurde (F14 : 10⁵ barres rendaient 16 Mo, V = 10³⁰⁸ levait une division par zéro) : b, h ≤ 500 cm ;
jeux ≤ 20 cm ; M, V ≤ 10⁵ (la borne des dalles) ; 20 latérales par face. Les messages du moteur gardent le chemin du
champ ; l'écran le dit en mots (« Section A · lit 1 inférieur · nombre de barres : … », `api_web/poutre._en_mots`).

## 3 · La méthode du bureau

Unités du module : b, h, distances en cm ; Ø en mm ; M en kN·m ; V en kN ; aires en mm².

1. **Matériaux.** fyd = fyk / γs (γs = « coefficient acier ELS », 1,5 par défaut) ;
   fctm = 0,30·fck^(2/3) ; α_b et μ (μ_a500 ou μ_a400 selon la nuance) lus dans
   `beton_classes.json` ; τ_adm,I = 0,016·fck,cube/1,05, τ_adm,II = 0,032·fck,cube/1,05,
   τ_adm,IV = 0,064·fck,cube/1,05.
2. **Position des lits** (automatique) : lit 1 = c + arr½(Ø_étrier/10 + Ø₁/20) + jeu premier lit ;
   lit i = lit(i−1) + arr½(Ø(i−1)/20) + jeu entre lits + arr½(Øᵢ/20) — arr½ : arrondi au 0,5 cm
   supérieur ; Ø_étrier = le plus grand Ø des étriers et épingles ; un enrobage c nul est lu 3,0 cm.
   **Révisé le 13/11/2026 (lot 3, la règle de position, `beton/position.py` ; `docs/site/DALLES_FUSION.md` § 9)** :
   chaque lit a sa position RÉELLE — lit 1 = c + Ø_étrier + Ø₁/2 (la barre dans l'angle du cadre), lit i = lit(i−1) +
   Ø(i−1)/2 + jeu entre lits + Øᵢ/2, les Ø réels, sans arrondi : c'est ce que les dessins montrent, et ce que lisent les
   dispositions constructives (l'espace libre entre lits = le jeu entre lits) et les armatures de peau ; l'axe de
   CALCUL est ⌈réel + jeu de pose⌉ au pas d'arrondi (0,5 cm par défaut ; « jeu_premier_lit » est le jeu de pose, 1 cm
   par défaut ; clé « arrondi »). Exemple : étrier Ø8, Ø16, c = 3 : 3 + 0,8 + 0,8 = 4,6 cm réel, 4,6 + 1 = 5,6 → 6,0 cm
   au calcul. Une position imposée (« pos ») est une position réelle (lit 1 : depuis le parement ; lit i : l'entraxe
   depuis le lit précédent).
3. **Centre de gravité et hauteurs utiles.** y_G = Σ Asᵢ·eᵢ / Σ Asᵢ (ou la valeur imposée) ;
   flexion : d = h − y_G de la face ; cisaillement : d_v = h − min(lit 1 inf. ; lit 1 sup.).
   d ≤ 0 rend la vérification « nok » ; les formules prennent max(d ; 0,1 cm).
4. **Hauteur.** h_u,min(M) = √(M·10⁶ / (α_b·b·μ)) (b en mm) ; parmi les faces sollicitées, la
   famille la PLUS EXIGEANTE est celle de h_u,min(M) + y_G le plus grand (à égalité, l'inférieure) ;
   h_min = h_u,min + y_G ≤ h ; sans moment, h_min = y_G inférieur. Taux h_min / h.
5. **Flexion.** As,req = M / (fyd·0,9·d) ; As,min = max(0,26·fctm/fyk·b·h ; 0,0013·b·h ;
   0,25·As,req de la face opposée) — h et non d, « en cohérence avec le rapport PDF » ;
   As,max = 0,04·b·h. Conforme si d > 0, As ≥ max(As,req ; As,min) et As ≤ As,max.
   Taux max(As,req ; As,min) / As.
6. **Effort tranchant.** τ = V / (0,75·b·h) ; bande I (τ ≤ τ_adm,I : ok, pas besoin d'étriers),
   II (≤ τ_adm,II : ok, étriers), IV (≤ τ_adm,IV : warn, barres inclinées et étriers), au-delà
   (nok, inacceptable). Taux τ / τ_adm de la bande atteinte ; d_v ≤ 0 → nok.
7. **Étriers.** A_st = Σ brins·π·Ø²/4 ; s_th = A_st·fyd·d_v / V ; s_max = min(0,75·d_v ; 30 cm) ;
   s_lim = min(s_th ; s_max). Conforme si pas ≤ s_lim (et d_v > 0). Taux pas / s_lim. L'écran
   affiche s_th et s_max **tronqués** au mm inférieur (recopiables sans changer le verdict) ; la
   comparaison porte sur la valeur exacte.
8. **Statuts.** Section : « nok » si une vérification l'est, sinon « warn » si une l'est, sinon
   « ok » ; poutre : la même fusion sur les sections. Sans effort tranchant, τ et pas sont « ok »
   et ne sont pas affichés. Toutes les comparaisons sont larges (≤) : une valeur pile à la limite
   est conforme.

## 4 · D'où vient chaque grandeur

`grandeurs` d'une section → `modules/poutre.py` (`r` = le dict rendu par
`_dimensionnement_compute_states`).

| Grandeur | Sens | Dans le module |
|---|---|---|
| `beton`, `fck`, `fck_cube`, `alpha_b`, `mu` | classe et données de `beton_classes.json` | `r["beton"]`, `beton_data[beton]`, `r["alpha_b"]`, `r["mu_val"]` |
| `fctm` | 0,30·fck^(2/3) | `r["fctm"]` |
| `fyk`, `gamma_s`, `fyd` | nuance, coefficient acier, fyk/γs | `_get_fyk_and_mu_ref`, `_get_gamma_s`, `r["fyd"]` |
| `tau_1`, `tau_2`, `tau_4` | τ_adm,I, II, IV | `r["tau_1"]`, `r["tau_2"]`, `r["tau_4"]` |
| `b`, `h` | largeur, hauteur (cm) | `r["b"]`, `r["h"]` |
| `enrobage`, `enrobage_calcul` | saisi ; lu par le calcul (0 → 3,0) | `KB("enrobage_beton")`, `_auto_dist_lit` (« or 3.0 ») |
| `d_etrier` | Ø max des étriers (mm) | `_stirrup_diam_mm` |
| `M_inf`, `M_sup`, `V` | sollicitations | `r["M_inf_val"]`, `r["M_sup_val"]`, `r["V_val"]` |
| `dist_lit1_inf`, `dist_lit1_sup` | axe du lit 1 (cm) | `r["dist_l1_inf"]`, `r["dist_l1_sup"]`, `_get_dist_lit` |
| `yG_calcule_inf`, `yG_calcule_sup` | Σ As·e / Σ As | `_layers_geometry(…, use_manual=False)` |
| `yG_inf`, `yG_sup` | y_G retenu (imposé ou calculé) | `r["e_cdg_inf"]`, `r["e_cdg_sup"]` |
| `yG_impose_inf`, `yG_impose_sup` | y_G imposé ? | `_ycdg_manual`, `ycdg_auto_*` |
| `As_inf`, `As_sup` | As réel de la face | `r["As_inf_total"]`, `r["As_sup_total"]` |
| `d_inf`, `d_sup`, `d_cisaillement` | h − y_G ; h − min(lit 1) | `r["d_utile_inf"]`, `r["d_utile_sup"]`, `r["d_utile_shear"]` |
| `d_calc_inf`, `d_calc_sup`, `d_calc_cisaillement` | max(d ; 0,1) | `d_calc_inf`, `d_calc_sup`, `d_calc_shear` (locales) |
| `geometrie_inf_ok`, `geometrie_sup_ok`, `geometrie_cisaillement_ok` | d > 0 | `r["geom_inf_ok"]`, `r["geom_sup_ok"]`, `r["geom_shear_ok"]` |
| `face_hauteur`, `M_hauteur`, `yG_hauteur` | famille la plus exigeante | `r["M_max"]`, `r["e_cdg_gov"]` (la face est nommée par le moteur) |
| `hu_min`, `h_min` | h_u,min ; h_u,min + y_G | `r["hmin_calc"]`, `r["h_min_poutre"]` |
| `As_req_inf`, `As_req_sup` | M / (fyd·0,9·d) | `r["As_formule_*"]` = `r["As_req_*_final"]` |
| `As_min_ec`, `As_min_plancher`, `As_min_base` | 0,26·fctm/fyk·b·h ; 0,0013·b·h ; leur max | `r["As_min_ec"]`, `r["As_min_plancher"]`, `r["As_min_formula"]` |
| `As_min_opposee_inf`, `As_min_opposee_sup` | 0,25·As,req de la face opposée | `0.25 * As_formule_*` (local) |
| `As_min_inf`, `As_min_sup` | As,min retenu | `r["As_min_inf_eff"]`, `r["As_min_sup_eff"]` |
| `As_min_terme_inf`, `As_min_terme_sup` | le terme qui gouverne (`ec`, `plancher`, `opposee`) | nommé par le moteur |
| `besoin_inf`, `besoin_sup` | max(As,req ; As,min) | `besoin_dim` (`_render_face_armatures`) |
| `As_max` | 0,04·b·h | `r["As_max"]` |
| `tau`, `bande_tau`, `tau_lim`, `besoin_tau` | τ et sa bande | **code d'écran** : `_bloc_pas`, `_shear_need_text` |
| `Ast`, `pas` | section des étriers ; pas choisi | `_shear_lines_total_Ast_mm2`, `KS("shear_pas")` |
| `s_th`, `s_max`, `s_lim` | pas théorique, maximal, limite | **code d'écran** : `_bloc_pas` (`pas_th`, `s_max`, `pas_lim`) ; état : `_pas_state` |
| `s_th_tronque`, `s_max_tronque`, `s_lim_tronque` | tronqués au mm inférieur | `pas_th_aff`, `s_max_aff` (v2.41) |

Les états : `etat_h`, `etat_inf`, `etat_sup`, `etat_tau`, `etat_pas`, `etat_global` de `r` ;
`etat_bande` (la couleur du bandeau τ) vient de `_shear_need_text`. La géométrie du dessin :
`_get_dist_lit` pour chaque lit, `_shear_lines_summary` pour le résumé des étriers.

## 5 · La preuve de parité

`tests/test_poutre_moteur.py` charge chaque poutre dans l'état du module (`st.session_state`, clés
`KB` / `KS`), passe par le début d'un run de l'écran (`_ensure_global_defaults`,
`_init_beams_if_needed` : défauts, migrations, coercitions), puis compare au moteur :

- **le calcul** : TOUTES les clés de `_dimensionnement_compute_states` (49, dont les six états ; une
  clé ajoutée au module fait rougir le test tant qu'elle n'est pas comparée), chaque
  `_get_dist_lit`, `_layers_geometry` (y_G calculé), `_shear_lines_total_Ast_mm2`,
  `_stirrup_diam_mm`, `_shear_lines_summary` ;
- **l'écran** : `render_dimensionnement_right` est exécuté avec un faux `st` qui enregistre au lieu
  d'afficher, et un espion sur `open_bloc_left_right` lit le titre, le texte de droite, l'état et le
  POURCENTAGE EXACT (flottant) de chaque bloc. τ et s_lim, que le module ne calcule que dans son
  code d'écran, en sont tirés ; la ligne « τ = … ≤ τ_adm_… → … » donne la bande et le besoin ;
  s_th et s_max tronqués, la ligne « hᵤ,min + d₁ = … » et l'icône d'état de chaque section et de la
  poutre sont relus aussi.

**75 poutres, 99 sections** : 46 cas écrits (défauts, travée seule, appui seul, les deux, moments
nuls, V nul, 1 à 4 lits, Ø 6 à 40, B400 / B500, les cinq bétons, γs 1,15 / 1,35 / 1,5, enrobages 0 à
5 cm, jeux 0 à 2,5 cm, étriers + épingles, y_G imposés, géométrie impossible, sections qui ne
tiennent pas), 24 tirages à graine fixe et 5 **bornes exactes** construites avec le module (pas =
s_lim, h = h_min, τ = τ_adm,I / II / IV au flottant près : elles prouvent que les comparaisons sont
« ≤ » et non « < »). 6 375 comparaisons numériques, 6 266 identiques au bit près, écart maximal
2,75·10⁻¹⁶ (tolérance 10⁻⁹) : les autres sont relues dans les pourcentages de l'écran (×100, ÷100).
Un contrôle de **couverture** exige que les cas atteignent 82 situations (chaque bande de τ, chaque
état, chaque motif, chaque terme de As,min, chaque borne…).

Aussi : deux sections recalculées **à la main** (formules écrites en N et mm dans le test), le
**sélecteur** (6 faces × 30 dispositions repassées par le module), le **format** (JSON strict,
26 saisies refusées, avertissement d'enrobage nul, les 2 019 formules recalculées depuis leurs seuls
termes) et la **pureté** : un sous-processus dont `sys.meta_path` refuse streamlit, pandas, reportlab,
numpy, matplotlib, scipy et pymupdf charge le moteur, calcule les 75 poutres et ne charge que la
bibliothèque standard — sous Python 3.12 et 3.13, avec des résultats identiques.

**Chaque contrôle rougit si l'on retire ce qu'il protège** : 40 mutations volontaires (06/11/2026)
font toutes rougir le test — coefficients et formules (0,9 ; 0,25 ; 0,75 ; 30 cm ; exposant de
fctm ; μ_a400), arrondi ½ cm, jeux, Ø d'étrier, « ≤ » changé en « < » (hauteur, bandes de τ, pas),
famille gouvernante, d du cisaillement, contrôles de d ≤ 0 (flexion, τ, pas), As,max, brins de
l'épingle, fusion des statuts, y_G imposé, enrobage nul, troncature, sélecteur (n, tri, optimal),
import de streamlit, valeurs par défaut, normalisation (moment négatif, classe inconnue), termes
des formules, taux arrondi, gouvernant, doc incomplète, bornes exactes retirées. Une mutation
témoin (renommer un cas) reste verte. Deux trous trouvés ainsi ont été bouchés : avec d ≤ 0, les
formules prennent d = 0,1 cm (s_max = 0,075 cm, As,req immense) et refusent déjà presque tout ; deux
cas (pas de 0,05 cm, face sans moment) isolent les contrôles de d.

## 6 · Ce que le moteur ne couvre pas

- le **taux d'armature** (kg/m³ par section et pour la poutre, longueurs de section, majoration,
  retour d'étrier, arrondi) et la **masse** d'acier ;
- les **armatures technologiques** (barres de peau du dessin PDF) et la **position** « de barre X
  à barre Y » des étriers et épingles (dessin seulement, sans effet sur le calcul) ;
- la **note de calcul PDF** (`modules/export_pdf.py`, qui porte sa propre copie du calcul) — *29/12/2026 : cette
  copie est retirée ; la note du site lit ce moteur (`api_web/note_poutre.py`, migration, étape 5)* ;
- la **zone réduite** (effort tranchant réduit, supprimé du module) et le **dimensionnement des
  barres inclinées** : la bande IV est nommée, rien n'est calculé ;
- l'**ancienne saisie manuelle** des distances de lit (override, retiré de l'écran) et les
  **migrations** des anciens fichiers (second lit, cadres multiples, « 3 brins », M_sup optionnel,
  statut « Validé ») ;
- l'écran : unités d'affichage, verrouillage, informations du projet, enregistrement JSON au format
  du module.

## 7 · Défauts constatés dans le module (non corrigés : le moteur reproduit)

1. **Enrobage nul lu 3,0 cm.** L'écran accepte 0 cm (`min_value=0.0`) mais `_auto_dist_lit` lit
   `float(enrobage or 3.0)`. Reproduit, avec l'avertissement `enrobage_nul` (cas « enrobage nul ») — depuis l'audit du
   28/11/2026 (F19) dans les mots de la dalle, sans citer de code (« comme l'écran Streamlit, le calcul pose les lits avec
   un enrobage de 3 cm. Saisir l'enrobage réel. ») ; les hypothèses de l'écran écrivent l'enrobage LU, « 3 cm (saisi
   0 cm) », celui de la note.
2. **Bandeau τ sans le contrôle de d.** `_bloc_pas` recalcule l'état de τ par `_shear_need_text`
   sans `geom_shear_ok` : avec d_v ≤ 0 (h = 5 cm, lit 1 à 5,0 cm), le bandeau τ est vert alors que
   la section est rouge. Le moteur rend les deux (`etat` et `etat_bande`).
3. **« ≤ » écrit même quand τ dépasse τ_adm,IV** : « τ = 2.67 N/mm² ≤ τ_adm_IV = 2.26 N/mm² → Pas
   acceptable » (et τ y est écrit avec un point décimal).
4. **d du cisaillement au lit 1** : d_v = h − min(lit 1 inf. ; lit 1 sup.) et non la hauteur utile
   des aciers tendus ; avec plusieurs lits, s_th et s_max sont surestimés (**non conservatif**) :
   cas « audit C-1 », d_v = 55,0 cm contre d = 52,0 cm en flexion, s_th + 5,8 %.
5. **Saisies ramenées sans avertissement** au début de chaque run (`_sync_float_raw_keys`,
   `max(0.0, …)`) : un moment saisi négatif devient 0 (la face passe « ok » : non conservatif), un
   pas saisi 0 ou négatif est vérifié à 30 cm (`or 30.0`) alors que le champ affiche 0. Le moteur
   refuse ces saisies.
6. **Commentaire périmé** dans `_dimensionnement_compute_states` : « γs paramétrable, défaut 1.15 »,
   le défaut est 1,5 ; l'en-tête dit « VERSION 2.40 » pour un code qui porte des évolutions v2.41.
7. `beton_classes.json` porte un `tau_lim` par classe que le module ne lit pas (τ_adm est recalculé
   depuis fck,cube) : une seconde valeur, non tenue.

## Le taux d'armature simplifié (option, 10/11/2026)

`beton/poutre/taux.py` — l'option « Taux d'armature » de l'écran Streamlit (`_taux_armature_section`,
`_section_poids_vol`, `_beam_totals`, v2.39+), extraite et branchée sur la géométrie que le moteur calcule déjà pour le
dessin (`<section>["geometrie"]` : les lits, l'emprise de chaque cadre, les armatures latérales). C'est un RATIO
d'avant-métré au mètre courant de poutre, pas un bordereau : le module « Taux d'armature » du site détaille
(`docs/beton/TAUX_ARMATURE_MOTEUR.md`).

**Entrée** (deux clés facultatives ; absentes, la poutre normalisée et la sortie de `verifier` sont celles d'avant, à
l'octet) :

- `poutre["taux"] = {"actif": bool, "note": bool, "majoration": % (0 à 50, défaut 5), "retour": cm (0 à 50,
  défaut 10), "arrondi": kg/m³ entier (1 à 50, défaut 5)}` — éteinte aux réglages par défaut, la clé disparaît à la
  normalisation ; éteinte avec un réglage changé, elle est gardée (le réglage n'est pas perdu). `note` (faux par
  défaut, écrite seulement vraie) : le taux de la poutre s'écrit AUSSI dans la note de calcul PDF — sans elle, le taux
  reste à l'écran (« des fois, on n'a pas envie de donner le taux d'armature aux gens », l'ingénieur, 10/11/2026) ;
  éteindre l'option à l'écran retire `note` : rallumée, elle repart sans la note ;
- `section["longueur"]` (m, > 0, ≤ 200) — la longueur de poutre que la section représente ; absente : la section n'entre
  pas dans le taux de la poutre.

**Calcul**, au mètre courant :

| Armature | Compté | Longueur d'une pièce |
|---|---|---|
| lits inférieurs et supérieurs | n barres | 1 m |
| cadre | 100 / pas par mètre | 2·(w + h − 2c) + 2·retour — w : b − 2c s'il entoure toute la largeur, sinon l'emprise des barres entourées, étrier compris |
| épingle | 100 / pas par mètre | (h − 2c) + 2·retour |
| latérales (de peau) | 2·n (n par face, automatiques ou imposées) | 1 m |

masse linéique = 7 850 kg/m³ · π·Ø²/4 ; taux brut = masse · (1 + majoration) / (b·h·1 m) ; taux = le taux brut arrondi au
multiple SUPÉRIEUR de « arrondi ». Poutre : Σ(masse majorée_i · l_i) / Σ(b·h · l_i) sur les sections qui ont une longueur.

**Sortie** : `verifier(p)["taux_armature"]` (seulement si l'option est allumée) = `{"reglages", "sections": [{"nom",
"longueur", "lignes": [{"cle", "position", "famille", "n", "d", "aire", "masse_lineique", "l_barre", "l_totale", "masse",
"part"[, "formule"]}], "masse", "majoration", "masse_majoree", "volume", "taux_brut", "arrondi", "taux", "retour", "pas",
"cours"}], "poutre": {"longueur", "masse", "volume", "taux_brut", "taux", "comptees", "sans_longueur"} | None}`.

**Ce qui n'est pas compté** : les ancrages, les recouvrements, les arrêts de barres, les abouts, les crochets des barres
longitudinales — la majoration les couvre forfaitairement.

**Écarts avec l'écran Streamlit** : aucun sur ce que les deux écrans savent décrire. Le site compte en plus ce que son
ferraillage détaillé permet (une répartition imposée des barres du lit 1 déplace l'emprise d'un cadre intérieur ; des
latérales imposées remplacent les automatiques) ; une épingle du site est verticale (elle n'a qu'une position), là où
l'écran Streamlit comptait aussi une épingle « horizontale » entre deux barres.

**Preuves** : `tests/test_poutre_taux.py` (48 contrôles : l'exemple 30 × 60 à deux sections recalculé à la main —
A : 15,34 kg/m → 90 kg/m³ ; B : 19,42 kg/m → 115 kg/m³ ; poutre 4 m + 2 m : 100 kg/m³ —, les invariants, l'option, l'écran
comparé au calcul à la main, la note PDF qui ne donne le taux que sur demande, 17 mutations du moteur, 7 de l'écran et
une de la note, toutes rejetées) ;
`tests/test_poutre_moteur.py` § 9 (la PARITÉ : 99 sections et 60 poutres, trois jeux de réglages, égales à l'option du
module rejouée, à 1e-9 près) ; `tests/reference_refonte` (deux cas gelés).

## 8 · Audit du 28/11/2026

Un audit indépendant (formules et essais), chaque constat revu par un vérificateur adverse. Les corrections sont figées
par `tests/test_audit_poutre.py` (un contrôle par identifiant, l'ANCIEN et le NOUVEAU résultat dans son intitulé) ; chaque
correction retirée sur une copie de l'arbre fait rougir son contrôle (43 mutations, toutes rejetées). Le calcul de la
méthode du bureau (le `statut`, la parité avec l'écran Streamlit) n'a pas bougé : les tests de parité sont inchangés.

### Ce qui a été corrigé

Non conservatifs d'abord :

- **PF-01, F6 — γs sans borne.** 0,5 donnait f_yd = 1 000 N/mm² et A_s,req = 309 mm² au lieu de 926 (30 × 60, M = 150,
  4Ø20), section « ok » ; un gabarit du bureau à 0,2 touchait toutes les notes neuves. γs se saisit de 1 à 2 (les bornes de
  l'écran Streamlit, celles de la dalle et de la prédalle : `beton/dalle/entree.GAMMA_S_MIN`, `_MAX`, une source) ;
  l'écran le nomme « γs acier ELS » (le mot de la note) et la note écrit « SOLLICITATIONS (ELS) ».
- **PF-04 — ρw,min**, **PF-05 — écartement transversal des brins**, **PF-06 / F3 — lit 1 imposé dans l'enrobage**,
  **PF-07 / F8 — Δc_dev et l'enrobage de l'étrier**, **F7 — y_G imposé plus près du parement que le lit 1** : six
  contrôles des dispositions, décrits dans `docs/beton/POUTRE_FERRAILLAGE.md` § 2 (points 11 à 16), avec leur effet mesuré.

La note PDF (`api_web/note_poutre.py`, `ndc_pdf/data.py`) :

- **F2, PF-09** — en bande IV, la planche disait « À surveiller » sans dire pourquoi : elle écrit τ_adm,IV et « bande IV :
  barres inclinées et étriers (barres inclinées non dimensionnées par la méthode) », les mots de l'écran (`P.BESOINS`).
- **F1** — « 3217 mm² < section d'armature requise : 145 mm² » (faux) pour un acier excessif : le verdict dit
  « 3217 mm² > section d'armature maximale : 2400 mm² (acier excessif) », comme la dalle ; d ≤ 0 est dit, et la formule
  écrit d = 0,1 cm (celui du calcul : elle se recalcule telle qu'elle est écrite).
- **F4, PF-11, F16** — une rubrique « Observations » (sous les données du panneau de gauche, ou en fin de planche quand la
  place manque — la mécanique de la note des dalles) : les avertissements de la poutre (enrobage nul…), ce qui n'est pas
  vérifié (la phrase de l'écran ; sans effort tranchant, τ et les étriers « non effectués »), le rappel du jeu de pose et
  de l'arrondi (`C.rappel_jeu`, la ligne sous le dessin de l'écran). Les quatorze cas de `tests/test_note_poutre.py`
  gardent leur nombre de pages.
- **PF-13, F13** — « ≤ pas maximal : 9,0 cm » nommait s_adm du nom de s_max : « ≤ pas admissible ».
- **F12** — « 15,1 cm ≤ 15,0 cm » (pas arrondi, s_lim tronqué) : assez de décimales pour que les chiffres disent le
  verdict (« 15,079 ≤ 15,079 ») ; la même règle à l'écran (`P._pas_et_limite`) et dans la note (`ND.pas_et_limite`),
  deux copies nommées que le test lie (le paquet de la note n'est chargé qu'à la demande dans le navigateur).
- **PF-12** — y_G de la ligne de hauteur au centième, sans zéro inutile (« 47,5 + 7,35 », la règle de l'écran) ; à
  l'écran, s_th, s_max et s_lim tronqués au mm, comme la note (« 15,0 cm » partout).
- **F18** — un nom de plus de 60 caractères (la borne des dalles et des barres) est refusé à la saisie, et coupé (« … »)
  dans le titre d'une planche d'une note d'avant.

L'écran (`api_web/poutre.py`) :

- **PF-10, F5** — τ en bande IV (« warn ») était vert pâle (66 % à V = 200 kN après 99 % à 150) : ambre « à vérifier ».
- **F10** — bande I : « étriers de calcul non requis (minimum constructif) » à côté d'un pas vérifié au s_th : « bande I
  (τ ≤ τ_adm,I) : étriers vérifiés au pas s_th et au minimum ρw ».
- **F11** — « Non conforme · 90 % » nommait une hauteur conforme : le verdict nomme la vérification non conforme la plus
  chargée (la règle des dalles, `gouvernante`), ou « Dispositions constructives » quand elles seules le sont.
- **PF-14** — « Non vérifiées : la flèche, la fissuration, la torsion, les ancrages et l'arrêt des barres. »
  (`P.NON_VERIFIEES_POUTRE`, la phrase de l'écran et de la note ; la dalle garde la sienne).
- **PF-15** — les latérales s'écrivent avec leur espacement libre ; **F17** — le sélecteur dit la position posée et
  l'axe de calcul (« un lit posé à 4,8 cm du parement (axe de calcul 6 cm) ») ; **F19** — l'enrobage nul dit en mots
  (§ 7.1) ; **F15** — les messages de refus en mots (« Section A · lit 1 inférieur · nombre de barres : … »), un champ
  introuvable dit tel, un nom de section déjà pris refusé (il était corrigé sans un mot), le cadenas dit le même message
  au sélecteur ; **F14** — les bornes hautes (§ 2) ; **PF-16** — la docstring de `api_web/dessin_poutre.py`.

Les photos de `tests/reference_refonte/poutre.json` sont regelées avec cette raison (les dispositions ont trois items de
plus, les mots de la bande I, du sélecteur et des refus ont changé, s_th est tronqué). Le paquet du moteur
(`site/web/moteur/moteur.zip`) est à reconstruire : `beton/poutre/` et `api_web/` y sont expédiés.

### Choix à trancher par le bureau (non codés)

- **PF-02 — γs = 1,15 permis avec des moments de service.** C'est dans le domaine de l'écran Streamlit (1 à 2, son aide
  cite 1,15). Mesure (30 × 60, M_ser = 150 kN·m, 4Ø20, d = 54 cm) : γs 1,5 → A_s,req 925,9 mm², σs (section fissurée,
  n = 15) 338 MPa ; 1,25 → 771,6 mm², 402 MPa ; 1,15 → 709,9 mm², σs = 435 MPa > 0,8·f_yk = 400 (EC2 7.2(5)), et
  M_Rd ELU / M_Ed = 0,74 (γ_F = 1,425) à 0,78 (1,35). Le verdict bascule : 3Ø20, M = 190 kN·m est « nok » à 1,5 et « ok » à
  1,15 (σs = 421 MPa, M_Rd = 207 kN·m < 1,35 × 190). À décider : une borne basse (1,25 ne couvre que 7.2(5) ; l'ELU demande
  ≈ 1,4 à 1,5), ou un avertissement sous 1,5. Le libellé « acier ELS » est fait (F6).
- **PF-03 — la méthode ELS (z = 0,9·d, f_yk / 1,5) contre l'ELU de l'EC2.** 30 × 60, M_ser = 150 : la méthode donne
  925,9 mm² ; l'ELU (bloc rectangulaire, α_cc = 1) 919,2 (γ_F 1,35, rapport 1,007), 974,1 (1,425 : 0,951), 1 029,4 (1,5 :
  0,899). À la limite de hauteur de la méthode, jusqu'à 0,878 (C30/37 B500) et 0,849 (C40/50 B400). À décider : écrire
  la limite de validité (charges permanentes dominantes) à l'écran et dans la note, ou ajouter une vérification ELU.
- **PF-08 — la hauteur et la flexion ne reposent pas sur le même état de contraintes** (μ calé à σs = 0,6·f_yk, n = 15 ;
  A_s à f_yk / 1,5 et z = 0,9·d). À h = h_min avec A_s = A_s,req : σc ≈ 1,05·α_b, σs ≈ 1,03 à 1,08·f_yd, z ≈ 0,84 à
  0,88·d (sous 0,6·f_ck et 0,8·f_yk). À décider : l'écrire au § 3, ou prendre z = d·(1 − α/3) près de h_min.
- **F9 — dispositions d'effort tranchant.** (a) une section sans cadre fermé (une épingle seule) reste « Conforme » :
  observation « à examiner » ou refus écrit au § 5 de POUTRE_FERRAILLAGE.md ; (b) l'écartement des brins et (c) ρw,min sont
  CORRIGÉS (PF-05, PF-04). À confirmer avec eux : ρw,min et s_t,max sont les valeurs RECOMMANDÉES de l'EC2 (ANB à
  confirmer), « non conforme » (le bureau peut préférer « à examiner »), et s_t,max prend le d du s_max longitudinal
  (d_v = h − min(lit 1), plus grand que d en flexion avec plusieurs lits : § 7.4).
- **Δc_dev (PF-07)** : 10 mm, la valeur du bureau dans la bibliothèque Enrobages ; une fabrication sous assurance qualité
  (5 mm) n'a pas de réglage dans la poutre — à ouvrir si le bureau le veut.

Aucun constat de ce lot n'est incertain ni écarté.

## 9 · Les saisies, les refus et le rappel du jeu de pose (décision du bureau du 19/12/2026)

- **Une saisie relue telle que saisie** : les efforts de la bande de l'en-tête (« 120,125 », jamais « 120,1 ») et les
  dimensions saisies des messages s'écrivent par l'écrivain de la saisie (`commun.saisie`, dans le moteur
  `acier.ecriture.saisie`).
- **Un refus répète ce qui a été tapé** par `beton/refus.repete` — un nombre comme une saisie, le signe « − », un texte
  entre « », coupé par « … » au-delà de 60 caractères : « (reçu −20) », « (reçu 2,5) », « 5 000,5 hors du domaine (0 à
  5 000) », « une valeur non finie ». Avant : « reçu -20.0 », « 5000.5 », « nan », la représentation Python du texte. Une
  valeur hors de la liste « n'est pas une valeur proposée ». Le moteur ne charge que la bibliothèque standard :
  `beton/refus.nombre` est une COPIE NOMMÉE de l'écrivain de la saisie (`acier.ecriture.saisie(x, 0, 6)`, que les
  moteurs béton n'importent pas), liée valeur par valeur par `tests/test_saisies_beton.py`.
- **Le rappel du jeu de pose** (« Lits dessinés à leur position réelle · le calcul ajoute un jeu de pose de 10 mm et
  l'arrondi au 5 mm ») se replie à la largeur de son dessin, mesurée par l'estimation de l'écran (`commun.largeur_ecran`,
  copie nommée de `dessin_profil.largeur_ecran`, liée caractère par caractère) : sur une seule ligne il sortait du dessin
  d'une poutre étroite et de la vue d'une dalle de 20 cm (118 unités au-delà du bord). L'insécable entre un nombre et son
  unité, et devant « · », garde « 5 mm » d'un tenant. Mêmes règles pour la dalle et la prédalle
  (`dessin_dalle.rappel_replie`).

- **La hauteur utile** de la note, « d_u = h − e », s'écrit avec le signe moins (`\minus` dans `ndc_pdf/data.py`,
  Traitement du 22/12/2026, T2 ; avant, le trait d'union) ; le jeu d'essai figé plus bas, étalon de
  `NOTE_DE_CALCUL.pdf`, ne change pas.

Contrôle : `tests/test_saisies_beton.py` (poutre de 8 à 60 cm, bandes de 20 à 100 cm, dalle et prédalle ; aucune ligne
plus large que son dessin, rien de perdu, aucun « 5 ⏎ mm »).

## 10 · Audit du 23/12/2026

- **BETO-05 — l'étoile du sélecteur d'armatures ne rend plus la poutre non conforme** (corrigé le 24/12/2026). Elle allait
  à la plus petite section qui tient et se pose, sans regarder ce que le Ø change d'autre : l'enrobage des barres
  (c + Ø_étr ≥ Ø + Δc_dev, EN 1992-1-1 § 4.4.1.2(3)) et la hauteur (y_G). La règle est celle des dalles (audit du
  28/11/2026) : chaque disposition est vérifiée sur la section complète ; `degrade` nomme ce qu'elle ferait passer de
  conforme à non conforme (n'importe quelle vérification ou disposition), `laisse` ce qui est déjà non conforme par le
  lit retenu (l'enrobage, la hauteur, le jour entre les deux faces) et qu'une autre disposition de la liste lèverait —
  sans lui, l'étoile restait à 3Ø25 une fois 3Ø25 choisies. Ce que toutes laissent (la hauteur d'une section trop
  petite), et ce qui se règle ailleurs (l'autre face, les étriers), n'écarte personne. L'étoile va à la première, par
  aire, qui n'a ni l'un ni l'autre ; aucune étoile quand aucune ne convient (elle allait alors à une disposition sous
  l'espacement de l'EC2). La ligne d'une disposition écartée est rouge et le dit : « rend non conforme : enrobage ».
  Effet : étrier Ø8 tous les 15 cm, 40 × 60, c 2,5 cm, M = 220 kN·m : 3Ø25 → 5Ø20 ; 30 × 80, c 2,5, M = 294 : 3Ø25 → 5Ø20 ;
  40 × 60, c 3, M = 258 : 2Ø32 → 6Ø20. Aucun taux ne change. Contrôle : `tests/test_audit2_poutre.py` (l'étoile refaite à
  la main sur 400 poutres), `tests/test_api_web_poutre.py`.
- **BETO-06 — un champ entier refuse une décimale, et la largeur part telle quelle à la bibliothèque** (corrigé le
  24/12/2026). L'écran arrondissait avant le moteur : « 2,5 » barres en devenaient 2, « 1,4 » latérale une, sans un mot.
  Il ne l'arrondit plus, et le moteur la refuse en nommant le champ (« Section A · lit 1 inférieur · nombre de barres :
  entier attendu (reçu 2,5) »), l'état intact ; la page la refuse avant (`docs/site/MODULES_SITE.md`). La largeur
  transmise à la bibliothèque des enrobages était arrondie au millimètre, du côté non sûr près d'un seuil du feu
  (EN 1992-1-2, tableau 5.5) : b = 19,95 cm, R 90 : 200 mm transmis, c = 37 mm ; désormais 199,5 mm, 47 mm. 29,96 cm :
  32 → 37 mm. Contrôle : `tests/test_audit2_poutre.py`.
- **BETO-11 — « Ajouter une poutre » reprend les options de la poutre ouverte** : `docs/site/MODELES_DIMENSIONNEMENT.md`
  § 7.

## 11 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Les efforts saisis** s'écrivent tels que tapés dans la bande de l'en-tête (« M_inf 120 kN·m », non « 120,0 ») ; le pas des étriers
  « 30 » comme dans leur résumé (non « 30,0 ») ; s_max comme les autres longueurs saisies ou rondes.
- **Les symboles** des dispositions constructives portent leur indice (« ρ_w », « s_l,max »).
- **Les refus** répètent la saisie telle que tapée ; les textes ne nomment plus de module (« n'est pas une nuance proposée »).

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 12 · La note : le signe, les petites contraintes, les symboles, les milliers (lot DH, étape 5, décision du bureau du 23/12/2026)

- **Le signe « − »** d'une valeur négative (« d = −2,0 cm ≤ 0 », « espacement entre barres : −19 mm ») : `ndc_pdf/data.fn`, par
  l'écrivain du signe (`acier.ecriture.signe`).
- **Une petite contrainte garde trois chiffres utiles** : « τ = 0,0716 N/mm² », jamais « 0,07 » (`data.petite`).
- **Les symboles des observations et du verdict de l'effort tranchant se composent** comme dans les formules (« y_G »,
  « A_s,req », « τ_adm,IV ») : la planche recopiait le texte de l'écran sans ses indices (`note_dalle.compose`), et le verdict
  écrivait « τadm,IV » à plat sous le symbole composé (`ndc_pdf/data.py`).
- **Les milliers à l'espace fine** dans les formules et les phrases : « A_s,max = 0,04 · 200 · 400 = 3 200 mm² ».
- Le jeu d'essai figé du kit, étalon de `NOTE_DE_CALCUL.pdf`, ne change pas.

Contrôles : `tests/test_ecritures_kit.py` (les écrivains, à l'octet), `tests/test_point_decimal_notes.py` (les notes rendues).
