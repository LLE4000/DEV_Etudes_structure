# Cornières d'appui — le moteur refondu sur la méthode du classeur (10/11/2026)

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

*Moteur `acier/corniere/` (`entree.py`, `statique.py`, `moteur.py`) : bibliothèque standard, le catalogue des profilés
`acier/profiles` (numpy, présent dans le navigateur) et les nuances d'`acier/flambement/normes.py` ; Python 3.12 et
3.13 (Pyodide). Référence : le **classeur de l'ingénieur**, feuille `P8`, analysé dans
`docs/acier/corniere_excel/ANALYSE_CORNIERE_EXCEL.md` (07/11) ; les choix sont ceux de `CORNIERE_DECISIONS.md` (10/11),
qui font foi. Preuve : `tests/test_corniere_moteur.py` (106 contrôles, 15 s). Ce document dit ce qui est LIVRÉ : le
moteur (lot « moteur »), les vues (`acier/corniere/schemas.py`, lot « schémas », § 10), le module du site
(`api_web/corniere.py`, lot « écran », § 11) et la note PDF — A3 au gabarit partagé des notes acier depuis le lot NA4
(`acier/corniere/note_a3.py`, `api_web/note_corniere.py`, § 16), après la note A4 du lot « note » (§ 12).*

## 1 · Ce qui est livré

| Pièce | Rôle |
|---|---|
| `acier/corniere/entree.py` | les champs du § 2 des décisions (mm, kN, N/mm²), leurs défauts et leur domaine ; le catalogue (familles L et LI, tri par masse, désignation tapée) ; les nuances du site (source unique) ; `normaliser` stricte ; la relecture d'une note v1 (modèle lame) |
| `acier/corniere/statique.py` | la statique d'UNE combinaison (une position de la charge, une de l'ancrage) : M, N, V le long des deux ailes pour chaque mode et configuration ; l'épaisseur du congé t(s) ; la recherche du maximum (grille ≤ 0,1 mm, puis chaque maximum local de la grille — le meilleur et les trois plus hauts — affiné par section dorée, jamais moins que le meilleur point lu : lot DH, 16/12/2026 ; borne `BORNE_RECHERCHE` = 10⁻¹² MESURÉE contre la lecture dense d'`outils/oracle_corniere.py`, figée dans `tests/donnees/corniere_maxima_denses.json` et tenue par `tests/test_corniere_moteur.py` § 7 bis : douze cornières, des ailes à deux bosses — le sommet du congé et un coude —, dont une que la recherche d'avant, qui n'affinait que le meilleur point, sous-estimait de 1,8·10⁻⁶) |
| `acier/corniere/moteur.py` | l'enveloppe des neuf combinaisons, les vérifications (S1–S4, maxima, section nette), les ancrages, les diagrammes, les formules du détail (avec la cellule du classeur en historique), les avertissements, la comparaison des modes, la garde, le sélecteur — et le **contrat complet** dans sa docstring |
| `tests/test_corniere_moteur.py` | cas de contrôle à 1e-9 face aux 93 formules de `P8` codées dans le test, 240 saisies au sort, enveloppe, équilibre, B, ailes inégales, maxima, L_eff, formules, domaine, relecture v1, sélecteur, pureté 3.12 et 3.13, 28 mutations |
| `acier/corniere/schemas.py` (lot « schémas », 11/11 ; révisé le 10/11 au soir, § 9 des décisions) | les quatre VUES partagées par l'écran et la note — coupe (plan de principe : support, ancrage, rondelles, profondeur), moments SUR la cornière, contraintes en MAILLAGE de von Mises, élévation — construites sur le kit de dessin des assemblages à partir de la seule sortie de `verifier` ; les coupures ; le dégradé imposé ; le contrat de sélection `data-sel` ; `ajuster`, `legende`, `secours` (§ 10) |
| `api_web/dessin_corniere.py` | la couche mince de l'écran : `vues(res, ident)` → `[{cle, titre, court, svg, legende, echelle}]`, ajustées à la toile de l'établi (13 px dans 626 × 682) |
| `tests/test_corniere_schemas.py` | 193 contrôles : vingt états, échelle, orientation A/B, sections exactes, bras du mode, support et ancrage, data-sel, moments perpendiculaires à échelle commune, maillage maille par maille face au dégradé recopié des décisions, élévation et coupures, peintres de la note, pureté, 19 mutations et un témoin |
| `api_web/corniere.py` (lot « écran », 11/11) | le module du site sur l'établi compact : l'état, les saisies refusées avec le message du moteur, quatre rubriques, les vues, le verdict, trois blocs thématiques, cinq fenêtres de calcul, le sélecteur, la note v1, `telecharger` (§ 11) |
| `tests/test_api_web_corniere.py` | 134 contrôles : seize états face au moteur, 23 refus, le sélecteur, le contrat de sélection, 1 768 lignes de formules réévaluées, la note v1, onze mutations |
| `acier/corniere/note.py`, `formules.py`, `methode.py`, `api_web/note_corniere.py` (lot « note », 11/11 ; révisé le 10/11 au soir, § 9 des décisions) | la note PDF : la garde du site puis deux pages par cornière — page 1 CALCUL (hypothèses compactes, charge et ancrage en lignes séparées, ELS ou ELU), page 2 DÉTAILS ET MÉTHODE dominée par les dessins (résumé en trois lignes, trois colonnes graphiques, limites, références) —, une page de suite au besoin pour la page 1 seule ; les gabarits des formules (et `renommer` pour la limite de l'ELU) ; le résumé et les références de méthode ; la plomberie du site (§ 12) — branchée le 11/11 (`construire.NOTE_PDF`) |
| `acier/corniere/developpement.py`, `note_a3.py`, `note_a3_textes.py`, `note_a3_plan.py` (lot NA4, 13/12/2026) | la note PDF A3 au gabarit partagé des notes acier : la garde A3, puis par cornière UNE page de calcul (le dessin coté dans la colonne grise, « 1 Limites », les vérifications développées) et son PLAN DE PRINCIPE ; la note A4 du lot « note » (`note.py`, `methode.py`) n'est plus appelée (§ 16) |
| `tests/test_audit_corniere.py` (28/11/2026) | 50 contrôles : les corrections de l'audit, une section par constat, l'ancien et le nouveau résultat dans chaque intitulé (§ 15) |
| `tests/test_note_corniere.py` | 90 contrôles : dix-sept états (dont ELU, poutre A et B, traversant à deux rondelles, entraxe saisi, ELS + ELU), la parité pdftotext avec `verifier` (bandeau et sommaire avec l'état limite, hypothèses compactes, charge et ancrage, page 2, mailles colorées par pymupdf), 1 551 formules ré-évaluées, l'identification piégée, la page de suite, les refus, la sonde navigateur, note.zip, dix mutations |

## 2 · L'API et le contrat

```python
from acier.corniere import moteur as M

M.nouvelle_corniere()                 # L 120×120×15, A, historique, S355, coef 1,5, R = 35 kN, L = 300, X = 75 ± 10, Y = 85 ± 5, 3 Ø16
M.normaliser(c)                       # complétée et contrôlée ; ValueError hors domaine, jamais une valeur ramenée en silence
M.verifier(c)                         # le calcul complet (= calculer(c, diagrammes=True, annexes=True))
M.calculer(c, diagrammes=False, annexes=False)   # le même sans les tableaux des diagrammes ni la comparaison / la garde (le sélecteur)
M.combinaisons(c)                     # les 1, 3 ou 9 combinaisons de jeux, la nominale d'abord
M.candidats(c, familles=None)         # les 233 cornières triées par masse, chacune calculée avec les charges de c
M.optimal(c)                          # la plus légère qui tient ET dans le domaine
M.section(c) · M.cornieres() · M.section_catalogue(nom) · M.nom_catalogue("80x80x8") · M.designation("L 45x45x4.5")
```

**Entrée** (une clé absente ou `null` prend le défaut ; `a`, `R_ELU`, `uV` vides = auto) : `nom`, `standard`, `profil`
(catalogue) ou `A`, `B`, `t`, `r` (saisie libre), `aile_horizontale` (« A » : la première aile du nom porte la
charge), `configuration` (« A » en bas, « B » en haut), `fy` (235, 275, 355, 460), `coef` (σ_adm = f_y/coef,
τ_adm = σ_adm/√3), `R` (kN ELS), `L`, `X`, `dx`, `a` (vide = L), `R_ELU` (vide = 1,5·R), `Y`, `dy`, `n`, `d`
(d0 = d + 2), `mode` (« historique » ou « equilibre » ; B impose l'équilibre), `jeu_ancrage` (le C76 du classeur),
`yc`, `uV` (vide = e/2), `v1` (relue d'une note du module d'avant). Y se compte depuis la **face extérieure de l'aile
horizontale** dans les deux configurations : la même cote pour le même trou quand on retourne la cornière.

**Domaine** (ValueError avec message) : e + r < X − dx et X + dx ≤ larg (la charge sur la partie droite pour ses
trois positions) ; Y − dy − d0/2 ≥ e + r et Y + dy + d0/2 ≤ haut (l'ancrage, trou compris, dans la partie droite — les
mêmes deux conditions en A et en B) ; t < A, t < B, e + r < A, e + r < B ; r ≥ 0 ; L > 0 ; R ≥ 0 ; coef ≥ 1 ; dx ≥ 0 ;
dy ≥ 0 ; n ≥ 1 entier ; d > 0 ; n·d0 < L ; a > 0 ou vide ; R_ELU ≥ 0 ou vide ; 0 ≤ jeu_ancrage < Y ; 0 ≤ yc < bras le plus
court (A : Y − dy ; B : haut − Y − dy) ; 0 ≤ uV ≤ e ; f_y parmi les nuances du site ; nom ≤ 60 caractères ; révision § 9 :
entraxe s ≥ 2,4·d0 (p₂, audit du 28/11/2026 — 2,2·d0 avant) et distance au bout ≥ 1,2·d0 ; sur une poutre, les trous dans
la poutre et le contact de la compression — le bout libre en B, le talon en A (étendue au-dessous ≥ 0, audit du 28/11/2026).

**Sortie** (JSON strict, nombres non arrondis ; le contrat clé par clé est dans la docstring de `moteur.py`) :
`corniere`, `section` (dont `larg`, `haut`, `e`, `r`, masse et aire — calculées en saisie libre, +0,5 % sans les
arrondis de bout d'aile), `configuration`, `mode` (effectif) et `mode_demande`, `materiau`, `geometrie` (sections
repères, congé, bloc d'angle, positions de la charge et de l'ancrage, L_eff), `combinaisons`, `efforts` (Mmax, H,
H_sections, C, M_angle), `verifications` (S1, S2, S3, S4, max_h, max_v, nette en B — chacune avec s, t, largeur, W, A,
M signé, N, V, σ, τ, σ_éq, taux, taux_σ, taux_τ, ok, `verdict`, sa **combinaison**, sa **cellule** en historique),
`informations` (pression diamétrale, arrachement, compression du mur ou pression sur le support, taux de l'autre mode,
L_eff), `ancrages` (N et V ELS et ELU par ancrage, positions z, bras, méthode), `diagrammes` (par aile : les points de
l'enveloppe, les trois courbes de moment, les tronçons N/V, les repères), `maxima`, `comparaison`, `garde`,
`taux_max`, `statut`, `gouvernant`, `calcul` (les blocs de formules « symbole = expression = valeurs = résultat »),
`hypotheses`, `avertissements`.

Signe des moments : M > 0 quand la face côté congé (l'intérieur de l'angle) est tendue — tout positif en A (u_V = e/2),
tout négatif en B. Abscisse commune `s` = distance au dos de l'autre aile : la charge est à s = X′, l'ancrage à s = Y′,
dans les deux configurations ; sous s = e le bloc d'angle ; le congé entre e et e + r.

## 3 · La méthode

### 3.1 Géométrie commune
e = t ; r = congé (r1 au catalogue, saisi sinon) ; larg = aile qui porte la charge, haut = l'autre ; X′ = X + Δx,
Y′ = Y + Δy pour une combinaison ; W(t) = L·t²/6, A(t) = L·t ; épaisseur dans le congé t(s) = e + r − √(r² − (e + r − s)²)
pour e ≤ s ≤ e + r, t = e au-delà. Sections repères : S1 (aile horizontale, s = e + r, t = e), S2 (s = e, t = e + r),
S3 (aile verticale, s = e + r, t = e), S4 (s = e, t = e + r). Contraintes sur la fibre la plus sollicitée :
σ = |M|/W + |N|/A, τ = |V|/A, σ_éq = √(σ² + 3τ²), taux = σ_éq/σ_adm.

### 3.2 Les jeux : trois positions et l'enveloppe (décisions § 3.0)
La charge à X − dx, X, X + dx ; l'ancrage à Y − dy, Y, Y + dy : neuf combinaisons (une quand dx = dy = 0, trois quand un
seul jeu est nul), la nominale d'abord. Chaque grandeur vérifiée — chaque section, chaque point des diagrammes, la
traction, la compression du mur, la section nette, la largeur efficace — est calculée pour chaque combinaison et garde
la plus défavorable, avec la combinaison qui la gouverne (« charge à X + 20, ancrage à Y − 10 » ; à égalité la
nominale). L'enveloppe retrouve seule que l'ancrage haut charge les sections en A et l'ancrage bas la traction (en B
aussi, « bas » = vers le bout libre = Y + dy).

| Cas de contrôle (L120×120×15, R = 42,76, X = 75, Y = 85) | taux max | M1 | M3 | traction / ancrage |
|---|---|---|---|---|
| dx = dy = 0 (P8 exactement) | **88,86 %** (S3) | 2,00972 | 2,35870 | 14,253 kN |
| dx = 20 | 112,43 % | 2,86492 | 2,98768 | 18,054 |
| dy = 20 | 95,38 % | 2,00972 | 2,53271 | 14,253 (les ancrages du classeur ne lisent pas Yj) |
| dx = dy = 20 | 120,69 % | 2,86492 | 3,20810 | 18,054 |
| jeu_ancrage = 20 | 88,86 % | — | — | 16,446 |

Les diagrammes rendent, par aile, **une courbe de moment par position du paramètre qui déplace son zéro** — la charge
sur l'aile horizontale, l'ancrage sur l'aile verticale depuis la révision § 9.8 (chacune enveloppe des trois positions
de l'autre paramètre, point par point ; celle qui gouverne la section de référence est nommée) — et l'**enveloppe**
(le maximum point par point des courbes, qui est aussi celui des neuf combinaisons), les contraintes σ, τ, σ_éq et le
taux de l'enveloppe, l'épaisseur t(s), les tronçons N/V, les repères (sections, congé, bloc d'angle, positions de la
charge, bande de l'ancrage, contact, maximum). Le pas : ≈ r/26 dans le congé, ≈ 1/40 de la partie droite.

### 3.3 Mode historique (A) — `P8` mot pour mot
Xe = X − r − e (`C19`), Xe+r = X − e (`C20`), Ye = Y − e − r (`C23`), Ye+r = Y − e (`C24`), YH = Y − e/2 (`C25`), tous
NOMINAUX ; le jeu de la charge Xj = Δx s'ajoute dans les moments : M1 = R·(Xe + Xj) (`C35`), M2 = R·(Xe+r + Xj) (`C45`),
Mmax = R·(X + Xj) (`C55`) ; le jeu de l'ancrage Yj = Δy entre dans ρ₃ = (Ye + Yj)/(YH + Yj) (`C56`) et ρ₄ (`C64`) ;
M3 = ρ₃·Mmax (`C57`), M4 = ρ₄·Mmax (`C65`) ; σᵢ = Mᵢ/Wᵢ (`G31`…), τᵢ = R/(L·tᵢ) (`G34`… — le classeur, même dans
l'aile verticale où c'est en réalité un effort normal), σ_éq,ᵢ (`G37`…), taux (`I37`, `I47`, `I57`, `I67`) ; le verdict
est le maximum des quatre (`D3`). Diagrammes : M(s) = R·(X′ − s) sur l'aile horizontale, M(s) = H_s·(Y′ − s) sur la
verticale avec H_s = Mmax/(YH + Yj). Ancrages : N_ELS = Mmax/((Y − jeu_ancrage)·n) (`C82`), V_ELS = R/n (`C83`), ELU ×
R_ELU/R (`C85`, `C86`) ; pression diamétrale V_ELS/(d·e) (`C88`) et arrachement V_ELS/(2·(haut − Y)·e) (`C90`) en
information, Y nominal comme le classeur (l'arrachement en A seulement : en B l'effort du boulon sur l'aile va vers
l'angle, où la matière continue — sans objet, `None`). Les **maxima du congé** sont calculés et rendus (vue Contraintes) mais restent
en **information** dans ce mode (`verdict: false`) : le classeur ne les a pas, et son cas de contrôle doit rendre
88,8621 %.

Exemple, le cas de contrôle (dx = dy = 0, jeu 10, R_ELU = 68,9) : M1 = 2,009720 ; M2 = 2,565600 ; M3 = 2,358697 ;
M4 = 2,896645 kN·m ; σ₃ = 209,662, τ₃ = 9,502, σ_éq,3 = 210,307 N/mm², σ_adm = 236,667 → **88,8621 %** en S3 ;
N_ELS = V_ELS = 14,2533 kN, N_ELU = V_ELU = 22,9667 kN (rapport 1,61132) ; maximum du congé à 1,66 mm du pied de S3
(+1,45 %, 90,15 %, information) ; comparaison : l'équilibre P0 donne 77,94 %.

### 3.4 Mode équilibre (A) — un seul corps libre
Pour une combinaison : H = R·(X′ − u_V)/(Y′ − y_c) (pivot y_c depuis le dessous, cisaillement d'ancrage à u_V du nu du
mur, frottement nul). Aile horizontale : M = R·(X′ − s), V = R, N = 0. Aile verticale entre le pivot et l'ancrage :
M = H·(Y′ − s) − R·(e/2 − u_V), N = +R, V = H ; rien au-dessus ; sous le pivot (s < y_c, dès que y_c > e) M = R·(X′ − e/2)
constant, N = +R, V = 0 — formule `M_sous_pivot_A` (audit du 28/11/2026, COR-E07 : le prolongement de H·(Y′ − s) y
surestimait le moment, y_c = 40 rendait 138,5 % pour 105,7 %). Vérifications : S1–S4 et le **maximum le long de t(s)
dans chaque aile** (dans le verdict). Ancrages : N_ELS = H/n, V_ELS = R/n, ELU × R_ELU/R ; compression du mur C = H à
y_c (information) ; arrachement avec l'ancrage le plus près du bord (Y + dy).

Exemple, le cas de contrôle en P0 (y_c = 0, u_V = 7,5) : H = 33,956 kN, M3 = 1,93552 kN·m, S3 76,91 %, maximum de l'aile
verticale 77,94 % (verdict) ; en P1 (y_c = 7,5) : H = 37,243, S3 83,96 % ; en Q1 (y_c = 7,5, u_V = 0) : H = 41,381,
M3 = 2,03800, 80,84 %.

**Garde** (mode historique) : le moteur calcule aussi l'équilibre P1 (y_c = e/2, u_V = e/2) ; si son taux sur l'aile
verticale (S3, S4) dépasse celui de la méthode historique, un avertissement **rouge** le dit avec les deux chiffres
(ancrage bas : Y = 40 mm sur le cas de contrôle, 46,3 % contre 45,0 % ; le seuil est 43,5 mm). Dans chaque mode, le
taux maximal de l'autre mode est rendu en information (`comparaison`).

### 3.5 Configuration B — aile horizontale en haut (toujours l'équilibre)
y_a = haut − Y′ (hauteur de l'ancrage au-dessus du bout libre), contact à c = y_c du bout libre :
H = R·(X′ − u_V)/(y_a − c). Aile horizontale comme en A (face du congé comprimée). Aile verticale entre l'angle et
l'ancrage : **M = R·(X′ − e/2) constant** (statique de la partie au-dessus de la coupe, où seule la charge agit : il
ne dépend pas de l'ancrage), N = −R, V = 0 ; entre l'ancrage et le contact : M = H·(y − c), V = H, N = 0. **Section
nette** au droit du trou (largeur L − n·d0, épaisseur e), la face la plus sollicitée du trou — au-dessus (M = R·(X′ −
e/2), N = −R) ou au-dessous (M = R·(X′ − u_V), V = H). **Pression sur le support** au bout libre C/L (N/mm), en
information et en avertissement. Les formules du classeur donneraient −18,3 % sur M3 : le mode historique est
imposé à « équilibre » en B (avertissement `mode_impose_B` quand il était demandé).

Exemple, le cas de contrôle retourné (Y = 85, dx = 0) : H = 82,47 kN (bras 35 mm), M3 = M4 = 2,886 kN·m, σ = 256,56 +
9,50 = 266,06 N/mm² → S3 112,42 % ; section nette (3 trous Ø18 sur 300) **137,1 %**, qui gouverne ; C/L = 274,9 N/mm ;
Y = 45 → H = 38,48 kN ; c = 10 → 115,45 kN ; ancrage décalé de 10 mm vers le bout libre → 115,45 kN, vers l'angle →
64,14 kN ; dx = 20 → S3 144,54 %.

### 3.6 Ailes inégales, largeur d'appui, ancrages
L'orientation est le paramètre `aile_horizontale` (le catalogue reste la source unique, r1 = congé) : L150×100×12,
150 horizontal, Y = 65 → taux 1 128,3 %, taux 3 131,1 %, traction 58,31 kN ; 100 horizontal, Y = 115 → 128,3 %,
157,4 %, 30,54 kN. Largeur d'appui `a` : L_eff = min(L ; a + 2·Xe) avec Xe = X′ − r − e (diffusion à 45° jusqu'à la
section 1), appliquée à toute l'aile horizontale (W et A) : a = 100 → L_eff = 194, σ₁ × 1,546, taux 1 117,2 % ; a vide →
L. Ancrages : n sur L à l'entraxe L/n, le premier à L/(2n) (z = 50, 150, 250 pour n = 3) ; N et V ELS et ELU par ancrage,
la combinaison qui gouverne N ; R_ELU vide = 1,5·R dit « auto » (avertissement `R_ELU_auto`).

## 4 · D'où vient chaque grandeur (mode historique : la cellule de `P8`)

| Grandeur | Cellule | Dans le moteur |
|---|---|---|
| larg, haut, e, r | `C4`…`C7` (ou `K4`…`K7` en saisie libre) | `section` |
| Xe, Xe+r, Ye, Ye+r, YH | `C19`, `C20`, `C23`, `C24`, `C25` | formules des blocs S1–S4 (nominales) |
| M1, M2, Mmax, ρ₃, M3, ρ₄, M4 | `C35`, `C45`, `C55`, `C56`, `C57`, `C64`, `C65` | `verifications[Sᵢ].M`, formules `M_bras_j`, `Mmax_j`, `rho`, `M_rho` |
| tᵢ, Wᵢ, σᵢ, τᵢ, σ_éq,ᵢ | `C31`/`C32`/`G31`/`G34`/`G37` (S1) … `C61`/`C62`/`G61`/`G64`/`G67` (S4) | `verifications[Sᵢ]` : t, W, sigma, tau, sigma_eq |
| taux σ, taux τ, taux | `I31`, `I34`, `I37` … `I61`, `I64`, `I67` | taux_sigma, taux_tau, taux |
| σ_adm, τ_adm | `H31`, `H34` | `materiau` |
| taux max | `D3` | `taux_max` |
| N_ELS, V_ELS, N_ELU, V_ELU | `C82`, `C83`, `C85`, `C86` | `ancrages` |
| pression diamétrale, arrachement | `C88`, `C90` | `ancrages`, `informations` |
| R, R_ELU, L, X, Xj, Y, Yj, n, d, jeu | `C12`, `C71`, `C8` (cm), `C13`, `C14`, `C16`, `C17`, `C73`, `C74`, `C76` (cm) | l'entrée, en mm |

Le test code les **93 formules de `P8`** (annexe A de l'analyse) dans les unités du classeur et les évalue par un petit
interpréteur indépendant : sur le cas de contrôle et sur 240 saisies au sort, chaque cellule qui a une grandeur dans le
moteur lui est égale à 1e-9 (58 cellules ; les copies `F31` = `C35`… et `L22` = 864,69 sont vérifiées comme telles).

## 5 · Avertissements, informations, hypothèses

Toujours (niveau info) : « Chevilles non vérifiées : efforts N et V par ancrage fournis pour Hilti PROFIS, ELS et
ELU séparés » ; « Pic de contrainte au congé non vérifié (≈ 1,3 × la contrainte de poutre : statique seulement, à
considérer en fatigue) » ; « Effet de levier non couvert si les chevilles sont très raides (> ≈ 250 kN/mm) ». Selon le
cas : `equilibre_plus_severe` (rouge, la garde), `pression_support` (attention, B), `mode_impose_B`, `R_ELU_auto`,
`note_v1` (attention), `fy_epaisseur` (dès que la f_y de l'épaisseur e — la table unique `acier/materiaux.py`, option a de
l'ANB:2018 3.2.1(1), tableaux 3.3 ANB et 3.4 ANB — est sous la valeur nominale saisie, donc dès e > 16 mm : elle est
employée, la valeur saisie est gardée dans la note). Depuis l'audit du 28/11/2026 (§ 15), quatre signaux de sortie du
domaine du modèle, qui ne changent aucun chiffre : `tranche_longue` (rouge, en tête : chaque ancrage reprend
max(s ; 2·e₁) de cornière, plus que la largeur de diffusion d'un tronçon en T, min(2π·m ; 4·m + 1,25·(haut − Y)),
m = Y − e − 0,8·r — seuil à confirmer), `bord_libre` (attention, A : haut − (Y + dy) < 1,2·d0), `rondelle_aile` (attention :
la rondelle contre l'aile monte sur le congé ou déborde du bout libre), `R_ELU_faible` (attention, ELS : R_ELU < R). Les lignes
d'information (pression diamétrale, arrachement, compression du mur, pression sur le support, taux de l'autre mode,
L_eff) n'entrent pas dans le verdict. Les `hypotheses` disent la méthode aux contraintes admissibles (« efforts ELS non
majorés, coefficient sur f_y : ce n'est pas une justification EC3 aux états limites »), la configuration et le mode,
le pivot et u_V, les jeux et le nombre de combinaisons, L_eff, R_ELU.

## 6 · Ce qui n'est pas couvert

- la **cornière longue** à ancrages multiples (modèle longitudinal, analyse § 5) : tranche courte seulement, R/n et
  traction partagée ; les ancrages sont déjà positionnés sur L ; depuis le 28/11/2026, la sortie de ce domaine est
  SIGNALÉE en rouge (`tranche_longue`, § 15), pas calculée ;
- les **chevilles** (cône de béton, bords, support) : efforts fournis, rien de vérifié ;
- le **pic de contrainte** au congé (contrainte de pointe ≈ 1,3 × la poutre, fatigue) ; le **support souple** (pivot
  qui remonte) et l'**effet de levier** (chevilles très raides) : avertis, pas calculés ;
- les cornières **PRS** (deux plats soudés) ; le maillage de contrôle ;
- la nuance S420 (absente de la table du site). (f_y selon l'épaisseur n'est plus une limite : elle est lue dans la
  table unique et employée ; au-delà du tableau — 250 mm, 200 mm en S460 — la saisie est refusée.)

## 7 · La preuve (`tests/test_corniere_moteur.py`, 106 contrôles, ~15 s)

1 cas de contrôle à 1e-9 face aux 93 formules de `P8` codées dans le test, et aux chiffres de l'analyse à leur dernière
décimale (M1…M4, 88,8621 %, σ, τ, σ_éq, ancrages, pression, arrachement, ρ₃, ρ₄, H) ; cellules nommées. 2 P8 sur 110
saisies sans jeu (une combinaison : P8 exactement) et 130 avec jeux (l'enveloppe = P8 à Xj = +dx, Yj = +dy pour les
sections, Xj = +dx pour les ancrages). 3 l'enveloppe : 1/3/9 combinaisons, positions nommées, le tableau des jeux,
dy < 0 refusé, balayage (aucune grandeur ne baisse quand dx ou dy croît : A historique, A équilibre avec y_c = 0 et
y_c = 5 / u_V = 0, B), combinaisons gouvernantes justes, diagrammes face à une statique recalculée dans le test (trois
courbes, enveloppe = max point par point, σ_éq des neuf combinaisons, t(s)). 4 équilibre P0, P1, Q1, comparaison,
garde (Y = 40 rouge, Y = 45 et 85 rien). 5 B : 82,47 kN, 2,886 kN·m, 112,42 %, nette 137,1 % qui gouverne, moment
indépendant de l'ancrage, Y = 45, c = 10, u_V = 0, jeux, mode imposé, pression sur le support, pas d'arrachement vers le
bord (rendu en A seulement). 6 ailes inégales. 7 maxima (S1 +2,11 % à 1,98 mm ; S3 +1,45 % à 1,66 mm ; information en historique, verdict en
équilibre ; jamais sous une grille fine indépendante). 8 L_eff. 9 les 11 428 formules de 131 cornières recalculées à
partir de leurs seuls termes (1e-9), blocs et combinaisons, taux/ok/état/gouvernant. 10 domaine : 40 refus avec leur message, 18 bornes
admises, -0, idempotence, JSON strict, entrée intacte, défauts du § 2, nuances (source unique), masse en saisie libre.
11 relecture v1 : les six photos du gel d'avant la refonte et une saisie libre. 12 sélecteur. 13 pureté (sources ;
sous-processus sans streamlit, pandas, reportlab, matplotlib, scipy, PIL, fitz, sous 3.12 et 3.13, résultats identiques).
14 **28 mutations** rechargées depuis les sources (ρ₃ sans Yj, pivot, N en B, nette sans trous, L_eff, dx oublié,
M_angle, u_V, M de l'équilibre sans le terme R·(e/2 − u_V), t(s), σ_éq, τ, bras, ELU, enveloppe inversée, maximum
grossier, garde muette, gouvernant, verdict, refus, défaut, tri, optimal, v1, diagrammes, positions, nuance, contact)
toutes rejetées, 1 à 9 reproches chacune ; témoin (un commentaire) non rejeté.

## 8 · Écarts et conventions notés pendant le lot (à lire avec les décisions)

- **B, moment entre l'ancrage et l'angle** : les décisions écrivent R·(X′ − u_V) ; la statique de la partie au-dessus de
  la coupe (« certain, sans hypothèse de pivot ») donne **R·(X′ − e/2)** autour de l'axe de l'aile, identique avec
  u_V = e/2 (le défaut, le seul cas chiffré par l'analyse : 2,886 kN·m). Le moteur rend R·(X′ − e/2) ; le saut
  R·(e/2 − u_V) à l'ancrage est le couple du cisaillement d'ancrage excentré, et la section nette regarde les deux faces.
- **Maxima du congé en historique** : calculés (vue Contraintes, +1,45 % sur S3) mais hors verdict, pour que la méthode
  historique rende le classeur exactement (88,8621 %, § 1 et § 3.2 des décisions) ; en équilibre ils entrent dans le
  verdict (§ 3.3).
- **Arrachement** (`C90`) : Y nominal en historique (P8 mot pour mot), l'ancrage le plus près du bord (Y + dy) en
  équilibre.
- **Nuances** : les décisions citent 235, 275, 355, 420, 460 ; la table du site (`acier/materiaux.py`, option a de
  l'ANB:2018 3.2.1(1), tableaux 3.3 ANB et 3.4 ANB) n'a pas S420 ; la note garde la valeur nominale saisie (235, 275,
  355, 460 : `acier/flambement/normes.NUANCES`, le nombre du nom) et le calcul prend la f_y de l'épaisseur e lue dans
  la table — ajouter S420 se fait là, pas ici.
- **Relecture v1** : « charges et ancrage aux défauts » poserait la charge hors des petites cornières (X = 75 sur une
  L 45) et ferait refuser la note ; les défauts sont donc posés **dans les ailes** de la cornière relue, au rapport du
  cas de contrôle (X, dx sur larg/120 ; Y, dy sur haut/120 ; d ramené au trou qui tient), l'avis disant qu'ils sont à
  ressaisir. La L 120 redonne les défauts exacts. Le congé d'une saisie libre v1, inconnu du modèle lame, vaut 0.
- **Masse en saisie libre** : calculée sans les arrondis de bout d'aile (+0,5 % sur la L 120×120×15), dite « calculée ».

## 9 · L'ancien modèle lame (07/11 – 10/11)

Le premier moteur `acier/corniere` (07/11) reproduisait au bit près l'écran Streamlit `modules/corniere.py` : une bande
d'acier de 1 m, M = V·e sur W = b·t²/6, sans congé, sans aile verticale, sans ancrage, et une vérification
« longitudinale » qui répétait la transversale (défaut non conservatif, `docs/site/DEFAUTS_STREAMLIT.md`). L'analyse du
classeur l'a mesuré : 120,65 % sur le cas de contrôle avec σ_lim = f_y/1,5 saisie, 184,22 % avec ses défauts. Il est
**retiré** avec sa preuve de parité, remplacé par la méthode du classeur ; **l'écran Streamlit n'est plus reproduit par
le site** (il reste tel quel dans l'application du bureau). Les notes enregistrées avec lui (version 1 : clés V, e, s,
gamma_ELU, bord, sig_lim_*) se rouvrent : le nom et la cornière sont gardés, le reste est à ressaisir (§ 8).

## 10 · Les vues (lot « schémas », 10/11/2026 ; révision § 9 des décisions le 10/11 au soir) — `acier/corniere/schemas.py`

Quatre vues (décisions § 4, § 9.1 à 9.3 ; modèles visuels : figures a, b, c de l'analyse), chacune une fonction
`(res, fs=None, interactif=True) -> Dessin` du kit de dessin des assemblages, qui ne lit que la SORTIE de `verifier`
(rien n'est recalculé : un bras de levier est une cote mesurée sur le dessin, un moment est un point du diagramme du
moteur, une maille porte le taux que le moteur lui a donné). Les quatre dessinent la cornière À L'ÉCHELLE, dans le
même repère (talon à l'origine, aile horizontale vers la droite, aile verticale vers le haut en A, vers le bas en B) :

| Vue | Ce qu'elle montre | Échelle |
|---|---|---|
| `coupe` | LE plan de principe coté : le SUPPORT — « voile » : le mur sans limite, rompu en haut et en bas ; « poutre » : ses deux arêtes réelles à y = −support_haut et +support_bas, cotées depuis l'axe d'ancrage le plus proche de chaque bord (`bord haut`, `bord bas` = `bords_poutre`, la distance que Hilti demande), COUPÉE par des lignes de rupture quand elle dépasse 1,5 × haut (la cote traverse la coupure et garde sa vraie valeur) — ; la cornière (congé r₁, bouts r₂) ; la charge R à X en plein et X ± dx en tirets ; l'ANCRAGE : la tige jusqu'à −profondeur (cotée « hef », « ép. » pour le traversant ; coupée au-delà de 1,2 × haut), les rondelles selon `rondelles` aux dimensions de `geometrie["rondelle"]` (ISO 7093-1 large contre l'aile, ISO 7089 sous l'écrou), l'écrou, le rendu du `type_ancrage` (mécanique : douille d'expansion au fond ; chimique : tige dans son scellement hachuré fin ; traversant : le support a l'épaisseur `profondeur`, face arrière droite, écrou et rondelle derrière), l'axe et Y ± dy en tirets fins ; la résultante C au pivot (A) ou au contact du bout libre (B) ; la ligne u_V (équilibre) ; les sections 1 à 4 en orange avec pastilles ; les cotes larg, haut, e, r, X, Y et les bras DU MODE ; les valeurs R, H, C. L'état limite (ELS, ELU) est dit par la légende, les étiquettes restent « R = 35 kN » | mm |
| `moments` | « les moments sur la cornière », le principe du classeur (figure c) : l'axe de chaque aile tracé et nommé « M = 0 » ; le diagramme de chaque aile porté PERPENDICULAIREMENT à l'aile depuis cet axe, HORS de l'angle (horizontale : vers la face extérieure, c'est-à-dire vers le bas en A et vers le haut en B — le signe de B se lit au côté ; verticale : côté support), à une ÉCHELLE COMMUNE aux deux ailes (`PART_MOMENT` = 0,7 : le plus grand moment, Mmax, occupe 0,7 × haut) ; les courbes du moteur (`courbes` : une par position du paramètre qui déplace le ZÉRO de l'aile — la charge X ± dx sur l'horizontale, l'ancrage Y ± dy sur la verticale (§ 9.8 : « 85 ± 5, trois zéros ») —, extrêmes `cvf` fines, nominale `cvm` moyenne), l'ENVELOPPE `env` en gras, la zone entre l'axe et l'enveloppe REMPLIE (`envf`, rouge à 12 %) JUSQU'AU BOUT du prolongement ; le prolongement en pointillé (`envp`) dans le bloc d'angle jusqu'à Mmax au nu du support (et, en historique, jusqu'au pivot du classeur à e/2 ; en B le moment constant jusqu'à l'axe), chacun étiqueté — « Mmax = » en bas ET à gauche, « M angle = » en B ; les sections 1 à 4 (trait, tirets jusqu'à l'enveloppe, pastille au-delà) avec la valeur de l'enveloppe « M1 = 2,010 » (la grandeur, trois décimales), en B « M4 = M angle = » ; l'ancrage (axe, trou, bande ± dy, « Y = 85 ± 5 ») ; R en petite flèche à X et ses positions ± dx. Rien d'autre : pas de paragraphe | mm ; moments : 0,7 × haut / Mmax |
| `contraintes` | « le maillage de von Mises » : les mailles (s_i, s_{i+1}) × (ζ_j, ζ_{j+1}) de `res["maillage"]` (96 × 12 par aile, § 9.9) posées sur la vraie géométrie (face extérieure, face du congé qui suit l'arc t(s)) ET les 12 × 12 mailles du coin (`maillage["coin"]`, le bloc d'angle, § 9.8), le tout dessiné DÉFORMÉ (§ 9.9) : chaque nœud déplacé du déplacement RÉEL de `maillage["deformee"]` (poutre élastique de la combinaison gouvernante — l'aile horizontale bouge en y, la verticale en x, le bloc d'angle translate d'un bloc) amplifié pour que le plus grand fasse `PART_DEFORMEE` × haut (10 %), le contour d'ORIGINE en tirets fins (`hd`) et le contour déformé par-dessus ; chaque maille colorée (`fill` sur la primitive) par le PLUS GRAND des taux de ses quatre nœuds selon l'échelle imposée (`couleur_taux`, `PALETTE_TAUX` : 0 bleu #2563EB → 25 % cyan #06B6D4 → 50 % vert #22C55E → 75 % jaune #FACC15 → 100 % orange #F97316, par morceaux ; 100 → 105 % orange → rouge-orangé #C2410C ; au-delà rouge #DC2626) ; le maximum ◉ de chaque aile à `maxima[aile]["s"]` sur la face ζ du maillage déformé, étiqueté avec le taux de la VÉRIFICATION (« 90,2 % · s = 26,3 ») ; les sections 1 à 4 en pastilles HORS de la pièce, reliées à la face extérieure par un pointillé léger (`sl`) qui s'arrête au contour — rien ne traverse le dessin ; l'axe de l'ancrage et ± dy en repères courts hors de la pièce ; la barre de couleur de 0 au MAXIMUM du maillage, sa valeur écrite en haut (« 90,2 % »), 50 / 100 % / 105 % seulement sous le maximum et à plus de `ECART_GRADUATION` (7 %) de toute graduation gardée, graduée des DEUX côtés — σéq en N/mm² à gauche (la limite « 236,7 » quand l'échelle l'atteint), le taux en % à droite —, titrée « σéq N/mm² » et « taux σéq / σadm » (ou « / fy/γM0 ») ; trois lignes sous le dessin : « σ = M·ζ/W + N/A, τ = V/A (poutre, classeur) · enveloppe des positions », « coin : sections 2 et 4 prolongées · pas un calcul par éléments finis », « déformée élastique · charge à X, ancrage à Y · u max = 0,62 mm · × 20 » ; coordonnées arrondies à 4 décimales (`_r4`, ≈ 300 ko) | mm ; déformée : 0,1 × haut / u_max |
| `elevation` | la tranche L vue de face (les n ancrages à `ancrages["positions_z"]`, la chaîne de cotes e₁ · s · … · e₁, « N ELS = 14,25 kN » / « V ELS = … » par ancrage — « N ELU » quand l'état limite saisi est l'ELU — sous chaque ancrage si la place le permet, sinon une ligne pour tous) et l'aile horizontale RABATTUE (la charge de largeur a à X, la position X′ qui gouverne en tirets, le trapèze de diffusion à 45° dont la base mesure L_eff, coté) ; des COUPURES entre les ancrages quand L > 2,5 × haut (L = 900 : deux coupures, la tranche dessinée ≈ 630, la cote « L = 900 » et la chaîne 150 · 300 vraies) ; très peu de texte | mm (tranche coupée au-delà de 2,5 × haut) |

**Les coupures** (`_Coupures`, `_rect_coupe`, `coupures_elevation`). Une tranche de l'axe est retirée du dessin et remplacée
par un intervalle entre deux lignes de rupture (`_rect_rompu` du kit) ; ce qui est au-delà se rapproche ; une cote qui
traverse la tranche est dessinée plus courte que sa valeur — la convention du dessin de bureau, et la seule entorse à
« à l'échelle ». Elles ne s'appliquent qu'à ce qui est long et vide : le support au-delà de 1,5 × haut, les intervalles
entre ancrages (jamais la zone d'un ancrage, ni la charge et sa diffusion ; les bouts e₁ seulement s'ils dépassent
1,2 × haut) quand L > 2,5 × haut et que la coupure retire au moins une demi-hauteur, la tige d'une cheville plus
profonde que 1,2 × haut. Toutes les décisions sont en PROPORTION DE LA PIÈCE (haut), jamais de la taille du texte :
`ajuster` fait varier `fs`, le dessin ne doit pas changer de forme sous lui (piège rencontré : des zones protégées
dimensionnées sur les étiquettes faisaient apparaître et disparaître les coupures d'une passe à l'autre).

**La couleur d'une maille.** Le kit ne connaît que des classes ; une maille porte sa couleur elle-même : `style_prim(p,
ctx, palette)` (kit, additif) applique `fill`, `fo`, `stroke`, `sw` posés sur la primitive par-dessus `style_de`, et les
deux peintres (SVG `vers_svg`, PDF `rapport._peindre_prim`) passent par lui — la couleur est donc dans l'attribut `fill`
du SVG (lisible sans feuille de style, en thème sombre, par le peintre PDF). Dans la matière du congé, les deux modèles
de poutre se RECOUVRENT (chaque aile y a ses mailles) : l'aile la plus sollicitée est dessinée en dernier, c'est elle
qu'on voit. Le maximum ◉ est à la position de la vérification (section dorée), pas à un nœud du maillage ; la face ζ
est celle du maillage (à égalité, N = 0, le moteur retient ζ = −1, la face extérieure).

**Mise en page.** `fs` est la taille du texte en unités de la scène ; par défaut (larg + haut)/34 pour la coupe, les
moments et le maillage, (min(L ; 2,5·haut) + 1,5·(larg + haut))/44 pour l'élévation. `ajuster(construire, toile,
texte_px, fs0)` reconstruit une vue jusqu'à ce que son texte se lise à `texte_px` dans la toile : le texte à l'écran
croît avec `fs` mais de moins en moins vite (une partie de la boîte est en tailles de texte) ; on corrige du rapport
manquant en accélérant quand la boîte suit à peine, puis on interpole entre deux passes qui encadrent la cible, et on
s'arrête quand le texte est trop petit et ne grandit plus (toile trop petite) ; la meilleure passe est gardée (l'ancien
point fixe laissait la coupe de B à 14 px et le maillage à 16 px). Les étiquettes principales (cotes, valeurs M, maxima)
sont à `fs`, les mentions à 0,85 fs — à l'écran : 13 px et 11 px ; dans une colonne de la page 2 de la note (≈ 260 ×
300 pt), les vues se lisent à 5,5 pt. Hauteurs conseillées des toiles : la coupe et le maillage sont à peu près carrés,
les moments un peu plus larges que hauts (le diagramme de l'aile verticale s'étend côté support), l'élévation large.

**Contrat de sélection.** Chaque pièce qu'une donnée pilote est un groupe `<g class="pc" data-sel="<clé>">` sous la
clé de sa ligne dans les données (`schemas.CLES_SEL`) : coupe → X, dx, Y, dy, R, d, profil, jeu_ancrage (historique)
ou yc et uV (équilibre) ; élévation → L, a, n, d, X, Y, profil. Les pièces nouvelles (support, profondeur, rondelles,
type) sont posées à plat, SANS `data-sel`, tant que l'écran n'a pas de ligne de données sous ces clés (le contrat de
l'écran exige que chaque `data-sel` ait sa `data-cible`) : à poser ensemble, dans le lot écran. `interactif=False` n'en
pose aucun (la note). Les moments et le maillage n'en portent pas.

**Styles ajoutés au kit** (`doubles_cornieres/schemas.py`, additifs) : `sc`/`scb`/`scg` (sections et pastilles orange),
`env`/`cvm`/`cvf` (courbes), `envf` (zone sous l'enveloppe, rouge à 12 %), `envp` (prolongement pointillé), `m0` (axe
M = 0, mixte fin gris), `mz` (maille : couleur portée par la primitive, sans trait), `ctr` (contour par-dessus un champ),
`scel` (scellement, teinte mortier), `sig`, `lim`, `fzd` (charge déplacée en tirets), `tol`, `cong`, `fc`/`fch`/`fcp`/`fcl`
(résultante de compression, vert `PALETTE["comp"]`) ; l'attribut `sel` d'un groupe → `data-sel` ; `style_prim`.

**Pour la note.** `schemas.svg(dessin, identifiant)` donne le SVG ; le peintre de scène du kit
(`doubles_cornieres.rapport.peindre(d, dessin, x, y, w, h)`) honore l'opacité du remplissage et la couleur de chaque
maille — c'est lui que la note utilise ; `ndc_pdf.svg.peindre_svg` ignore `fill-opacity` (la zone sous l'enveloppe y
sortirait en rouge plein). Les quatre vues étant à l'échelle, la note gagnerait à les passer toutes par
`schemas.ajuster` (aujourd'hui `note.Calcul.vue` n'ajuste que la coupe et l'élévation ; les deux autres prennent leur
taille par défaut, lisible dans la colonne). Les légendes (`schemas.legende(res, cle)`) sont la source unique du texte
sous chaque vue (écran et note) : une ligne chacune, avec la configuration, le mode, l'ÉTAT LIMITE et la réaction
(« ELS : R = 42,76 kN »), le support et l'ancrage pour la coupe, le côté et le signe pour les moments, la limite et la
mention « pas un calcul par éléments finis » pour le maillage, l'entraxe, e₁, L eff et « tranche coupée » pour
l'élévation ; clés : `coupe`, `moments`, `contraintes`, `elevation`.

**Dessin impossible.** `coupe`, `moments`, `contraintes` et `elevation` lèvent `ValueError` quand la hauteur de la
cornière vaut moins de 1,6 ligne de texte (une tranche de plusieurs mètres face à une petite aile : l'ajustement à la
toile grossit le texte jusqu'à l'impossible) ; `dessin_corniere.vues` rend alors le cadre `schemas.secours` « Dessin
impossible à cette échelle » pour cette vue seule. Sans diagrammes (`calculer(…, diagrammes=False)`), `moments` et
`contraintes` refusent avec un message qui le dit.

**Choix tranchés sans l'ingénieur.** Les diagrammes de moment sont portés HORS de l'angle (vers la face extérieure de
l'aile horizontale, côté support pour l'aile verticale), comme la figure c du classeur — en A la face extérieure de
l'aile horizontale est la face comprimée : le côté n'est donc pas celui de la fibre tendue, et la légende dit le signe
(M > 0 : face du congé tendue ; tout négatif en B). Les valeurs M1 à M4 sont écrites en grandeur (le moteur les signe) ;
en B « M4 = M angle = 2,712 » porte le moment constant de l'ancrage à l'angle. La cote des bords de poutre est la
distance de l'axe d'ancrage LE PLUS PROCHE du bord (Y ± dy), celle de Hilti, plutôt que l'étendue du support depuis
y = 0 ; « hef » nomme la profondeur d'une cheville, « ép. » l'épaisseur traversée. Les rangées de cotes de gauche
commencent au-delà du fond de la cheville (rien ne croise la tige) : la coupe est plus large de la profondeur.

**La preuve** (`tests/test_corniere_schemas.py`, 193 contrôles, ~90 s) : vingt états ; chaque maille comparée à la
couleur attendue par le dégradé recopié des décisions dans le test (768 mailles par état) ; les moments vérifiés
perpendiculaires, hors de l'angle, à une échelle commune entre 0,6 et 0,8 × haut, avec autant de courbes et de points
que le moteur ; la coupe mesurée (contour, ancrage, charge, pivot, sections, bras, arêtes et cotes de la poutre depuis
l'ancrage le plus proche, tige au fond, rondelles aux dimensions de la table, douille / scellement / pile arrière) ;
l'élévation (positions z_i, chaîne, N et V dans l'état limite, coupures de L = 900) ; 19 mutations rejetées (dont
« dégradé inversé », « une courbe de moment oubliée », « enveloppe non remplie », « profondeur non dessinée », « cote
L prise sur la longueur dessinée », « maille colorée par le plus petit taux ») et un témoin accepté. Les rendus ont été
regardés (Playwright, 626 × 682 et 260 × 300) sur dix-sept états ; ils ont conduit à : des coupures en proportion de la
pièce (pas du texte), deux coupures et non quatre sur L = 900, le nom du support dans son coin libre, le renvoi « r »
posé au premier emplacement libre des étiquettes, les valeurs à la taille du texte, un ajusteur qui converge.

## 11 · Le module du site (lot « écran », 10/11/2026) — `api_web/corniere.py`

Le module est RÉÉCRIT sur l'établi compact, le modèle de la poutre (`api_web/poutre.py`, `api_web/etabli_compact.py` ;
`construire.ETABLI_COMPACT` et `ARBRE_COMPACT` le portent, décisions § 4). Il ne calcule rien : toute saisie passe par
`moteur.normaliser` (hors domaine, elle est refusée avec le message du moteur et la cornière reste intacte), tout ce qui
s'affiche vient de `moteur.verifier`.

**L'état** : `{"version": 2, "cornieres": [...], "actif": 0}` ; `nouvel_etat()` donne une cornière « C1 » aux défauts du § 2
(les noms neufs sont courts, « C1 », « C2 »…, comme « V1 » de la poutre : « Cornière 1 » ne tenait pas entier dans la ligne de
l'élément à la tablette portrait) ;
`normaliser` relit une note (une liste abîmée est refusée, une note vide est une note neuve) ; `gerer_elements` (ouvrir,
ajouter, copier — la copie s'insère après —, supprimer, jamais la dernière) ; `choisir_section` (le sélecteur) ;
`telecharger(etat, "note_pdf", infos)` appelle `api_web/note_corniere.fichier` par un import paresseux — tant que ce
fichier (lot « note ») n'est pas là, la demande est refusée avec un message clair, jamais une exception.

**La colonne de gauche** : la ligne de la cornière ouverte (nom, liste « nom · désignation · configuration », copier,
supprimer) puis quatre rubriques — **1 Cornière** (catalogue ou saisie libre : passer en saisie libre part des
dimensions de la cornière affichée ; la désignation tapée est relue au catalogue, « 100 x 150 x 12 » comme
« L 150×100×12 » ; la fiche du catalogue : congés r₁/r₂, masse, aire ; l'aile horizontale en segments avec les
longueurs réelles « A = 150 mm · B = 100 mm » ; la configuration A/B en segments avec deux pictogrammes ; la nuance en
menu, le coefficient), **2 Charge** (R, L, X ± dx, a « auto · L », R_ELU « auto · 1,5·R »), **3 Ancrage** (Y ± dy, n,
Ø d), **4 Hypothèses** (secondaire : le mode — verrouillé en B avec la raison écrite —, le jeu C76, y_c, u_V « auto ·
e/2 »). Données condensées à deux champs par ligne ; chaque champ est une PIÈCE (`data-cible`, la clé de sa pièce sur
le dessin) ; les ⓘ disent le sens des jeux (trois positions, l'enveloppe), de Y (depuis la face extérieure de l'aile
horizontale), de R_ELU (à remplacer par 1,35·G + 1,5·Q).

**Le centre** : les quatre vues du § 10 (`dessin_corniere.vues`), chacune sous son en-tête technique — depuis le
24/11/2026 (le propriétaire : « le nom de la section, la qualité, c'est tout — trois lignes maximum »), la ligne du
titre (« L 120×120×15 · S355 · ELS · σ_adm = 236,7 N/mm² » : le profil, son acier, l'état limite et sa limite), UNE
ligne courte (« A · en bas · historique (P8) · R 35 kN · L 300 mm » : la pose comme les segments des données,
`POSES_COURTES`, le mode court, R, L), la bande R, M_max, H — chaque ligne tient à côté de la bande au PC (1440 px) ; la
légende de `schemas.legende` est au survol de l'en-tête ; X ± dx, Y ± dy, n Ø d, le coefficient de la limite se lisent
dans les données, sur le dessin, dans le verdict (`etabli_compact.entete`, `docs/site/MODULES_SITE.md` § 4 bis). Le CONTRAT DE
SÉLECTION : chaque `data-sel` des dessins (X, dx, Y, dy, R, L, a, n, d, profil ; jeu_ancrage en historique, yc et uV en
équilibre) a sa ligne dans les données sous la même clé — un appui sur une pièce ouvre sa rubrique et éclaire sa ligne
(js/compact.js), un clic dans un champ éclaire la pièce.

**La colonne de droite** : le VERDICT (η, section gouvernante et son aile, σ_éq face à σ_adm, la combinaison de jeux
qui gouverne, configuration et mode) ; trois blocs THÉMATIQUES (`etabli_compact.bloc(theme=True)`, toujours visibles,
repliables) — **Sections** (la ligne « Cornière », qui ouvre le sélecteur ; les efforts M_max et H avec leur
combinaison ; L_eff si a est donnée ; puis S1 à S4, les maxima du congé, la section nette en B : deux lignes chacune,
colorées par `commun.niveau`, rouges dès que ça ne tient pas, chaque ligne avec la combinaison qui la gouverne ; en
historique, les maxima du congé sont « hors verdict », leur taux dans la phrase), **Ancrages** (N et V par ancrage, ELS
et ELU, la combinaison de la traction, les positions z, le bras ; pression diamétrale, arrachement, compression du mur
en A ou pression sur le support en B : lignes d'information grises, « hors verdict », comme le pied de poteau),
**Comparaison** (A seulement : le taux maximal de l'autre mode en information — la ligne le nomme en court, « Mode
historique (P8) », `MODES_COURTS` ; en historique la garde P1, rouge quand elle dépasse) ; les avertissements du
moteur, titrés, le grave en tête ; les hypothèses du moteur ; la masse.
Cinq FENÊTRES DE CALCUL (`s0` sections, `s1` ancrages, `s2` comparaison, `geometrie`, `efforts`) : chaque ligne
« symbole = expression = valeurs = résultat » s'écrit à partir des seuls termes de la formule du moteur (`_fx`, la table
des clés de la docstring du moteur), le résultat est le sien ; en historique la cellule du classeur suit le symbole
(« M3 (C57) », « taux (I37) »). Le test réévalue CHAQUE ligne affichée (1 768 lignes sur seize états) : les valeurs
écrites, recalculées, retombent sur le résultat affiché à sa précision.

**Le sélecteur** (ligne « Cornière ») : `moteur.candidats` — les 233 cornières par masse, chacune calculée avec les
charges de la cornière ouverte ; ✓ la retenue, ★ la plus légère qui tient ET dont la charge et l'ancrage sont dans les
ailes ; une cornière hors domaine porte une pastille grise « exclue » à la place du taux, sa raison au survol, et
sa ligne est inactive (`aria-disabled` : le parcours ne la choisit pas ; cliquée, le refus du moteur se lit) ; une qui
ne tient pas est rouge. Mesuré : 0,6 à 0,8 s en CPython (233 calculs sans diagrammes).

**La note v1** (§ 9) : `entree.est_v1` la reconnaît, le moteur la relit (nom et cornière gardés, défauts dans ses
ailes), l'écran pose l'AVIS d'ouverture (`CLE_AVIS`, le mécanisme des anciennes dalles : dit une fois, en tête du
résultat et dans « avis » pour le téléphone, puis retiré de l'état) ; l'avertissement `note_v1` du moteur n'est pas redit
à cet instant, il reste ensuite tant que la charge ou l'ancrage ne sont pas ressaisis (R, L, X, dx, a, R_ELU, Y, dy, n,
d : la clé `v1` retombe) — renommer ne vaut pas ressaisir.

**Chiffres à l'écran** (la cornière neuve, *avant la révision § 9, aux jeux de 20 et 10 mm — depuis, 84,2 % « charge à
X + 10, ancrage à Y + 5 », voir plus bas ; daté le 28/11/2026, audit COR-E15*) : η = 95,8 % en section 3 (« 96 % », vert foncé), « charge à X + 20,
ancrage à Y + 10 » ; équilibre 89,2 % (maximum du congé de l'aile horizontale) ; B 144,3 % en section nette, non
conforme, H = 82,5 → le bloc Ancrages dit la pression sur le support ; le cas de contrôle du classeur (R = 42,76, sans
jeu, R_ELU = 68,9) rend 88,86 % (« 88,9 % »), une seule combinaison, N_ELS = 14,25 kN.

**Preuves** : `tests/test_api_web_corniere.py` (133 contrôles : seize états face au moteur, 23 refus, le sélecteur, la
note v1, le contrat de sélection, les 1 768 lignes de formules réévaluées, les éléments, les vues, la note PDF refusée
tant que le lot « note » n'est pas là, onze MUTATIONS vues rouges — le drapeau v1 qui ne retombe plus, 3·τ au lieu de
3·τ², une couleur figée, la combinaison tue, l'avis non posé ou non retiré, le gris du sélecteur, le grave plus en tête,
une pièce sans cible, un bloc non thématique, une fenêtre non annoncée — et un témoin) ; `tests/test_api_web_modules.py
corniere` (le contrat commun, 22 OK) ; `tests/test_reference_refonte.py` (treize cas regelés, § 7 des décisions) ;
`site/web/verifier_site.js`, filtre « corniere » (joué aussi par « module:corniere ») : A puis B à l'écran (la coupe se
retourne : la charge passe au-dessus de l'ancrage, le contact au bas de la cornière, mesuré dans le SVG), dx = 0 qui fait
baisser le taux, l'appui sur l'ancrage du dessin qui ouvre la rubrique, le sélecteur et le choix de l'optimale,
l'équilibre (le pivot dessiné), une inégale tapée dans l'autre ordre, X = 10 refusé (toast, valeur rendue), la note v1
rouverte avec son avis, puis A et B au PC 1440, à la tablette 1024 et à l'iPhone 13 (rien ne déborde, 44 px au doigt,
16 px dans les champs). Les captures `site_corniere_*.png`.

**Ce que l'intégration a fait (10/11/2026)** : `construire.NOTE_PDF` porte « corniere » (`api_web/note_corniere.py`
est là, § 12), avec sa note riche (`NOTES_RELEVE["corniere"]` : deux cornières, A historique avec R_ELU saisie et
a = 100, puis B avec l'ancrage à Y = 45 et dy = 0) ; le paquet de la note reçoit `acier/corniere/{note,formules,
methode}.py` (107 fichiers, 2,22 Mo ; `docs/site/MODULES_SITE.md` § 4 quinquies) ; `tests/test_site_web.py` et
`tests/test_note_identification.py` comptent sept modules. Le gel `corniere.json` est regelé par le lot écran (commit
distinct).

**Ce que la relecture de l'écran a trouvé (10/11/2026, lot « revue_ecran », arbre `cor_revue_ecran`)** — mesuré dans
Chromium sur huit cas (A historique et équilibre, B à Y = 85 et 45, les deux inégales, L 40×40×4, L 200×200×20) au PC
1440, aux tablettes 820 × 1180, 1180 × 820, 1024 × 768 et 768 × 1024, à l'iPhone 13, en clair et en sombre. Deux
défauts CORRIGÉS, tous deux des textes trop longs pour la 1ʳᵉ ligne d'un résultat (316 px au PC, jamais de retour à la
ligne) : l'état de l'en-tête du bloc Ancrages (« efforts par ancrage · chevilles non vérifiées », 254 px) réduisait le
TITRE du bloc à 6 px au PC, 0 à la tablette, 21 au téléphone — le bloc n'avait plus de nom ; il dit maintenant
« chevilles non vérifiées » ; et le nom de la ligne du bloc Comparaison en A équilibre, « Mode méthode historique
(classeur P8) » (241 px pour 185), coupé à l'ellipse avec sa pièce « information » : « Mode historique (P8) »
(`MODES_COURTS`, le libellé entier reste dans les fenêtres et les en-têtes). Le bloc s'appelle « Comparaison » (le
mot des décisions § 4) : avec « garde dépassée » à côté, « Comparaison des modes » perdait sa fin au PC et à la
tablette (173 px pour 166 et 154). Figé par `test_api_web_corniere.py` (titre + état d'un en-tête ≤ 32 caractères, nom
d'une ligne ≤ 24, sur les seize états ; deux mutations qui rougissent) et par le harnais, qui lit désormais les titres
des blocs parmi les « noms coupés » et joue l'état A équilibre aux trois formats. Vérifié sans défaut : les trois
courbes de moment et l'enveloppe (A et B, le moment constant de B entre l'angle et l'ancrage, le contact), les sections
1 à 4 mesurées dans le SVG (S1 à e + r, S2 à e, S3 à e + r, S4 à e, en A comme en B), aucun chevauchement de textes
dans les quatre vues (mesuré par les boîtes de chaque `<text>`), chaque `data-sel` a sa ligne de données, douze
saisies reprises après avoir quitté et rouvert la note (a, R_ELU, dx, L, dy, n, d, jeu, y_c, u_V, coef, f_y), six
refus avec leur message et la valeur rendue, le mode verrouillé en B avec sa raison, le sélecteur (233, ✓, ★, 117
exclues, 61 rouges, 46 px au doigt), la note PDF téléchargée aux trois formats (5 pages, lisible), la poutre et la dalle
inchangées (captures identiques à l'horodatage près). Restent OUVERTS, à trancher : les textes secondaires des dessins
sont sous 13 px (diagrammes : 12,6 px le texte principal, 10,1 px les graduations au PC ; 7–9 px à la tablette portrait,
où la toile commune est basse) ; à la tablette 768 × 1024 (hors gabarit du projet) les lignes « Pression diamétrale ·
hors verdict » perdent 1 à 2 px ; dans la vue Contraintes, la 2ᵉ ligne du bloc du maximum peut se poser sur la ligne de
base de l'étiquette « S1 : 88,3 » (sans la couvrir) ; le moteur écrit certains nombres avec le point (« 236.7 N/mm² »,
« pas 2.5 »), déjà noté au § 12.

**Révision § 9 de l'écran (10/11/2026 soir, lot « cor2_ecran », décisions § 9.2, 9.3, 9.5, 9.7)** — ce que l'écran montre
depuis le moteur révisé (défauts dx = 10, dy = 5 ; état limite ; ancrages ; support) :
- **colonne de gauche** — rubrique 1 : en « Catalogue », le profil choisi reste et la fiche du catalogue (ailes, épaisseur,
  congés, masse, aire) passe dans un VOLET dépliable « Détails » (`<details class="et-volet" data-volet="fiche">`), replié
  par défaut, son résumé fermé « Ailes égales · EN 10056-1 · 26,64 kg/m » ; `js/etabli.js` garde l'état d'ouverture d'un
  calcul à l'autre et pour la session (`stab.volets.corniere`, brique décrite dans `docs/site/MODULES_SITE.md` § 4 bis) ;
  en « Saisie libre », A, B, t, r s'affichent directement ; la nuance reste, le **coef en ELS seulement**. Rubrique 2 : R
  se nomme « R (ELS) » ou « R (ELU) » (son ⓘ le dit), L, X ± dx, a « auto · L » ; **R_ELU en ELS seulement** (à l'ELU, R
  est déjà la réaction ELU : masqué, sans effet). Rubrique 3 : Y ± dy, n, Ø d, l'**entraxe s** « auto · L/n = 100 » (vide =
  L/n, la valeur automatique affichée comme pour a), la **profondeur** h_ef, le **type** d'ancrage en segments
  (Mécanique · Chimique · Traversant : le mot court sur le bouton, le libellé entier d'`entree.LIBELLES_TYPE_ANCRAGE` au
  survol et dans les hypothèses), les **rondelles** 0 · 1 · 2 (l'aide donne les Ø ISO 7089 / 7093-1 du diamètre, par la
  table du moteur), le **support** Voile · Poutre et, pour la poutre, « ↑ au-dessus » et « ↓ au-dessous » (mm, l'aide dit
  le repère : la face extérieure de l'aile horizontale). Rubrique 4 : l'**état limite** ELS · ELU en tête (aide : ELS =
  f_y/coef sur les efforts ELS ; ELU = f_y/γ_M0, γ_M0 = 1,0, R saisie à l'ELU, le 1,5 ne s'applique pas), puis le mode, le
  jeu C76, y_c, u_V comme avant ; le résumé de la rubrique dit l'état limite (« ELS · historique · jeu 10 »). Chaque
  champ reste une pièce `data-cible` ; les cibles NOUVELLES, que les dessins peuvent viser (`schemas.CLES_SEL` à étendre
  par le lot des dessins) : `entraxe`, `profondeur`, `type_ancrage`, `rondelles`, `support`, `support_haut`, `support_bas`.
  Tout passe par `moteur.normaliser` ; un refus (entraxe 30 → « s = 30 mm < 2,4·d0 = 43,2 mm (EN 1993-1-8 Tableau 3.3, p₂) » —
  2,2·d0 = 39,6 mm avant l'audit du 28/11/2026, § 15 —,
  rondelles 3, poutre trop basse…) est un toast avec le message du moteur, la valeur rendue. `RESSAISIE` compte les
  champs d'ancrage et de support (une saisie fait retomber l'avis v1) ; l'état limite et le mode sont des hypothèses.
- **résultat** — le verdict, la tête et l'en-tête des vues disent l'état limite (« ELS · σ_adm = f_y/1,5 », « ELU ·
  f_y/γ_M0, γ_M0 = 1 ») ; les SYMBOLES des limites sont ceux que le moteur nomme (`materiau.symbole_sigma`,
  `symbole_tau` : « σ_adm », « τ_adm » en ELS ; « f_y/γ_M0 », « f_y/(√3·γ_M0) » en ELU), sur la ligne Cornière, dans
  chaque ligne de vérification, dans les fenêtres (`_renommer` : les noms de la sortie du moteur, σ_adm et τ_adm, restent
  les clés de son contrat ; à l'écran ils se lisent avec le symbole de l'état limite, un quotient reçoit des
  parenthèses : « taux = σ_éq / (f_y/γ_M0) »). Bloc Ancrages : en ELS les lignes N_ELS, V_ELS, N_ELU, V_ELU comme avant ; à
  l'ELU seulement N_ELU = H/n et V_ELU = R/n (R saisie à l'ELU, le moteur ne rend pas d'ELS, l'écran n'en invente pas) ;
  la ligne Positions dit « e₁ = 50 · s = 100 (L/n) · z = 50 · 150 · 250 mm sur L = 300 » (« (saisi) » quand l'entraxe
  l'est), l'état « entraxe 100 » ; les informations `bord_poutre_haut` / `bord_poutre_bas` du moteur (« Poutre · bord
  supérieur », « Poutre · bord inférieur », mm) en lignes grises hors verdict ; l'en-tête du bloc nomme le type d'ancrage
  et le support. La table `_fx` reçoit `sigma_lim_ELU`, `tau_lim_ELU`, `N_ELU_direct`, `V_ELU_direct` ; `H_hist` lit son
  bras par le nom du terme (« YH » pour les sections, « Y − jeu » pour la traction en ELU historique) ; `p_diam` et
  `arrachement` lisent « V_ELS » ou « V_ELU » (le premier terme). Le titre du groupe « Matériau » des fenêtres est celui
  du bloc du moteur (« contraintes admissibles (ELS) », « limites ELU (EN 1993-1-1 § 6.2.1(5), γ_M0 = 1,0) »).
- **chiffres à l'écran** (défauts 10/5) : la cornière neuve η = 84,2 % en section 3 (« 84 % », vert pâle), « charge à
  X + 10, ancrage à Y + 5 » ; ELU sous R = 60 kN : 96,2 % ; l'invariant du moteur à l'écran : ELU sous 52,5 kN = ELS sous
  35 kN (même résumé) ; poutre 160/120 : bords 70 et 200 mm ; poutre 150/150 : 60 et 230 mm ; entraxe 80 : e₁ = 70, z = 70 ·
  150 · 230.
- **preuves** : `tests/test_api_web_corniere.py` (199 contrôles : 24 états face au moteur, dont ELU historique / équilibre
  / B, A et B sur poutre, entraxe 80, traversant à deux rondelles, chimique ; 2 657 lignes de formules réévaluées ; 37
  refus avec message ; le volet replié, la saisie libre, les segments, les bascules par la saisie, l'invariant ELS/ELU ;
  vingt-trois mutations rouges — dont le volet toujours ouvert, le coef visible en ELU, R_ELU visible en ELU, l'entraxe non
  affiché, les positions sans s, les bords de poutre non affichés, RESSAISIE sans les nouveaux champs, le symbole figé, les
  lignes ELS gardées en ELU, la cible entraxe perdue) ; `test_api_web_modules.py corniere` (22) ; le harnais, filtre
  « corniere » : la bascule ELS → ELU (236,7 → 355, coef et R_ELU masqués puis rendus), la poutre (deux étendues, bords 60
  et 230, la coupe reste un dessin, 90 mm refusé), le volet Détails (replié, ouvert, gardé après une saisie, refermé),
  l'entraxe 80 dans les positions, la saisie libre ; `formats:corniere` joue aussi ELU et poutre aux trois formats.
  Le gel `corniere.json` est regelé par ce lot (commit distinct, décisions § 7). Un rouge classé « le harnais suit » :
  « la fenêtre de la géométrie liste les 9 combinaisons » cherchait « charge à X + 20, ancrage à Y + 10 » (les anciens
  jeux) ; le harnais du navigateur aussi (η entre 90 et 100 % de la cornière neuve, dx = 20 qui rend le taux : ils
  décrivaient les défauts 20/10). **Non fait ici** : les dessins (lot parallèle : `schemas.py`, `dessin_corniere.py`), la
  note PDF (sa suite `test_note_corniere.py` attend un état ELU pour ses gabarits `N_ELU_direct`, `V_ELU_direct`,
  `sigma_lim_ELU`, `tau_lim_ELU` : 1 rouge au lot « note », pas à l'écran).

## 12 · La note PDF (lot « note », 10/11/2026 ; révisée le 10/11 au soir, § 9 des décisions) — `acier/corniere/note.py`

**Ce qu'elle est.** Une note = la page de garde du site (A4 portrait — projet, partie, date, indice, sommaire avec le
statut, l'ÉTAT LIMITE et la page de chaque cornière : `ndc_pdf.styles.Style.garde_lignes`, la garde des notes Poutre,
Dalle et Assemblages ; sa légende reste GÉNÉRALE, une note pouvant mêler des cornières à l'ELS et à l'ELU), puis, PAR
CORNIÈRE, deux pages A4 paysage sur le kit `ndc_pdf` (palette Encre, polices et marges des notes du garde-corps et des
soudures) :

| Page | Contenu |
|---|---|
| 1 · CALCUL | bandeau (statut, η max, section gouvernante et sa combinaison de jeux, configuration · mode · état limite) ; colonne 1 : HYPOTHÈSES en lignes « libellé · valeur » COURTES, dix au plus (cornière ; configuration et mode ; acier ; **état limite** avec ses limites et son symbole — « ELS · σ_adm = f_y/1,5 = 236,7 N/mm² · τ_adm = σ_adm/√3 = 136,6 N/mm² » ou « ELU · f_y/γ_M0 = 355,0 N/mm² · f_y/(√3·γ_M0) = 205,0 N/mm² · γ_M0 = 1,0 » ; le mode — pivot e/2, YH et le bras Y − jeu en historique, y_c et u_V en équilibre, c et u_V en B ; les jeux dx et dy avec le nombre de combinaisons ; la tranche L, n et L_eff), sans les phrases du moteur ; CHARGE ET ANCRAGE en lignes séparées « grandeur : valeur unité » (R et son état limite, L, X ± dx, a ou « = L », R_ELU à l'ELS seulement — auto ou saisie ; n × type Ø d avec d0, profondeur h_ef ou épaisseur traversée, rondelles avec leurs dimensions, Y ± dy, entraxe s auto ou saisi et e₁, support — voile, ou poutre avec ses étendues et la distance de l'axe d'ancrage à chaque bord) ; la COUPE cotée (scène `coupe` ajustée à la colonne) et sa légende ; colonnes 2 et 3 : **1 · géométrie des sections**, **2 · efforts et bras de levier**, **3 · vérification des sections** (la limite porte le SYMBOLE de l'état limite : « η = σ_eq/σ_adm » à l'ELS, « η = σ_eq/(f_y/γ_M0) » à l'ELU — `formules.renommer`, le moteur gardant `sigma_adm` pour le nom de la limite), **4 · ancrages** (ELS : la chaîne et N_ELS, V_ELS puis les ELU déduits de R_ELU ; ELU : la chaîne et les seules N_ELU = H/n, V_ELU = R/n — rien n'est inventé pour l'ELS), RÉCAPITULATIF, CONCLUSION (« méthode aux contraintes admissibles (efforts ELS, coefficient 1,5 sur f_y) » ou « à l'ELU, critère de von Mises (EN 1993-1-1 § 6.2.1(5)), γ_M0 = 1,0 », les efforts à donner au calcul des chevilles dans l'état limite saisi) ; la légende du bas de page dit l'état limite (`legende_coupe`) |
| 2 · DÉTAILS ET MÉTHODE | une page DOMINÉE PAR LES DESSINS : sous le titre, le RÉSUMÉ de méthode en trois lignes au plus (`methode.resume` : le modèle et l'état limite avec ses limites ; le mode et la configuration avec ses bras ; les jeux et l'enveloppe, la largeur efficace) ; puis TROIS COLONNES ÉGALES, chacune un titre court, la vue aussi grande que la colonne le permet et une légende courte qui dit l'état limite (`Calcul.legende_vue`, deux lignes au plus — sa taille descend avant le dessin) : à gauche **LARGEUR EFFICACE ET ÉLÉVATION** (scène `elevation`), au centre **MOMENTS SUR LA CORNIÈRE** (`moments`), à droite **CONTRAINTES DE VON MISES** (`contraintes`, le maillage coloré par le taux avec sa barre de couleur et ses deux mentions) ; les quatre vues passent par `schemas.ajuster` pour un texte de 5,6 pt dans leur boîte (la coupe de la page 1 aussi) ; la rangée prend la hauteur de sa plus haute colonne (les dessins sont limités par la largeur des colonnes) et les textes la suivent directement : les LIMITES — les avertissements du moteur, trois lignes au plus, entiers s'ils tiennent, sinon ceux d'information puis d'attention ABRÉGÉS à leur proposition principale (`abreger` : ce qui précède la première parenthèse ou le premier « : »), un avertissement rouge jamais abrégé, puis la taille réduite, puis — jamais vu — tronqués « … » —, la ligne des RÉFÉRENCES (`methode.REFERENCES`, deux lignes au plus), le blanc restant au-dessus du cartouche comme sur une planche ; le cartouche (cornière, section, configuration · mode, acier · état limite, date · indice, échelle de la coupe). Le dégradé des mailles (vert → orange → rouge) sort tel quel : le peintre du kit honore la couleur portée par chaque primitive et l'opacité du remplissage (mesuré : 623 à 818 chemins remplis colorés par page 2, les couleurs du dégradé maille par maille). **Cette page ne passe JAMAIS en page de suite** (`BLOCS` ne porte que la page 1 ; des avertissements en masse donnent trois lignes et pas de refus) |
| 3 · SUITE (si besoin) | la note est composée en taille normale, puis serrée (0,92) ; si une colonne de la PAGE 1 déborde encore, ses derniers blocs passent un à un sur une page de suite (le mécanisme de la note du garde-corps : `Suite`, `mise_en_page`, `BLOCS`), la colonne d'origine dit « Suite p. 3 : … », le sommaire compte la page. Sur les dix-sept états d'essai aucune cornière n'en a besoin (quatre notes serrées : B, poutre B, deux cornières) ; une note qui ne tiendrait toujours pas est refusée avec un message, jamais tronquée |

Les dessins sont ceux de l'écran (`schemas.coupe`, `moments`, `contraintes`, `elevation`, `interactif=False`), peints
par `doubles_cornieres.rapport.peindre` (qui honore l'opacité du congé, de la bande de tolérance et de la zone sous
l'enveloppe, la couleur de chaque maille, et — depuis ce lot, de façon additive — l'ancre « end » des textes, calée à
droite : le nom du support, « uV ») ; une vue impossible (proportions extrêmes) laisse le cadre « Dessin impossible à
cette échelle », le calcul est rendu. Les légendes de la page 2 sont la forme brève de `schemas.legende` (celles de
l'écran, trop longues pour une colonne de 258 pt) ; la coupe de la page 1 garde `schemas.legende(res, "coupe")`.

**Budgets mesurés** (sans blancs, pdftotext ; les seuils du test sont le plus grand observé + ≈ 15 à 20 %) : le bloc
Hypothèses de la page 1 : 495 à 557 caractères, seuil 760 (les anciennes phrases en donnaient ≈ 1 200) ; la page 2 hors
cartouche : 2 358 à 2 736 caractères, seuil 3 300 (avant la révision : ≈ 6 500).

**Les formules** (`acier/corniere/formules.py`). Le moteur nomme chaque formule (`calcul` : clé, symbole, termes,
résultat, cellule) ; `formules.GABARITS` ajoute le seul savoir qui manque pour l'écrire — l'expression Python des termes,
dans l'ordre du moteur — et en fait des substitutions `Sub` du kit des assemblages : « M3 = ρ₃·Mmax = 0,7657 × 3,325
= 2,546 kN·m ». Chaque ligne est ré-évaluée deux fois par le test : avec les nombres imprimés (`verifier`, l'arrondi
d'affichage) et avec les termes exacts (`exact`, 1e-9) — 1 551 formules sur 19 cornières, aucun écart ; chaque clé du
moteur a son gabarit et chaque gabarit sert, dont les quatre de l'ELU (`sigma_lim_ELU`, `tau_lim_ELU`, `N_ELU_direct`,
`V_ELU_direct`). La note renomme « taux » en η et le moment d'une section repère par son numéro (M3) ; `renommer` écrit
la limite avec le symbole de l'état limite ; η_σ et η_τ (I31, I34…) restent des lignes du détail, non imprimées. Les
cellules du classeur sont imprimées avec les étiquettes. Les nombres des messages du moteur passent par `note.francais`.

**La plomberie du site** (`api_web/note_corniere.py`, inchangée). `fichier(etat, infos) -> {"nom", "type", "base64"}`,
le contrat de `note_poutre.fichier` : `api_web/corniere.telecharger(etat, "note_pdf", infos)` l'appelle par import
paresseux ; `infos_doc` traduit la note du site (nom, chantier, indice, date) comme la poutre ; le fichier s'appelle
« Note de calcul - <nom>.pdf ». `FICHIERS` déclare ce que la note charge en plus de l'écran et du paquet de la note de la
poutre : `acier/corniere/note.py`, `formules.py`, `methode.py` et `acier/assemblages/poutre_poutre/doubles_cornieres/
rapport.py` (aucun module nouveau dans ce lot). Dans le navigateur (sonde du test), la note se fait et son texte est
celui de CPython ; numpy est déjà chargé par le catalogue des cornières. Génération : 0,35 à 1,2 s par note en CPython
(une à deux cornières), ≈ 150 ko par cornière.

**La preuve** (`tests/test_note_corniere.py`, 90 contrôles, ~3 min) : dix-sept états (les onze d'avant — A historique,
A équilibre, B avec Y = 85 et Y = 45, ailes inégales 150 et 100 horizontal, L 40×40×4, L 250×250×35 en équilibre à
quatre ancrages, deux cornières dans une note, la garde avec R_ELU saisie, une note v1 relue — et six de la révision :
l'ELU avec R = 60 saisie à l'ELU, une poutre en A (160/120) et une en B, un boulon traversant à deux rondelles et
200 mm d'épaisseur, un entraxe saisi de 80, une note ELS + ELU) ; la parité avec `verifier` par pdftotext (la ligne du
bandeau et celle du sommaire avec l'état limite, chaque taux, M1 à M4, H, N et V — à l'ELU les seules N_ELU et V_ELU et
rien qui dise « ELS » —, le résultat de chaque formule écrite, les hypothèses compactes — dix lignes au plus, le budget,
la limite σ et τ avec son symbole —, chaque ligne de charge et d'ancrage, le résumé de la page 2, les trois colonnes et
leurs légendes, les avertissements entiers ou abrégés, les références entières, le budget de la page 2, les mailles
colorées par pymupdf — ≥ 90 % des mailles du moteur en chemins remplis, ≤ 3 % des couleurs du dégradé absentes, le rouge
#C62828 — ou, sans pymupdf, la page rendue par pdftoppm) ; le résumé en trois lignes et les limites en trois lignes sur
chaque état ; l'identification piégée ; la page de suite forcée depuis la page 1 (1 + 3 + 3 pages, sommaire juste) et la
page 2 qui ne se reporte jamais ; les refus ; la sonde du navigateur (dont ELS + ELU et la poutre) ; dix mutations qui
rougissent (une cornière oubliée, la tolérance dy non transmise, le mode mal nommé, un gabarit faux, l'indice perdu,
l'η max du bandeau pris sur S1, l'état limite non imprimé, la page 2 sans sa troisième vue, les hypothèses en prose
longue, les rondelles non imprimées). `tests/test_note_identification.py` range « corniere » avec la poutre, la dalle et
les assemblages (garde + « date · indice » sur chaque page).

**Regardé** (pdftoppm, 80 et 150 dpi) : les états ELS A, ELU, B, poutre A et B, traversant, entraxe 80, inégale 150,
équilibre, deux cornières ELS + ELU, petite, grosse, L = 900 (coupures). Corrections venues du regard : le cartouche
« ACIER · ÉTAT LIMITE » élargi (la limite y était tronquée), la rangée des vues prise à la hauteur de sa plus haute
colonne avec les textes dessous (un blanc coupait la page en deux), γ_M0 écrit « 1,0 », le quotient « σ_eq/(f_y/γ_M0) »
entre parenthèses, l'ancre « end » des textes du dessin. Reste visible : la vue des contraintes est plus petite que les
deux autres dans la même largeur de colonne (sa boîte porte la barre de couleur et ses deux mentions) — une affaire de
scène, notée pour le lot schémas.

## 13 · Relecture adverse de la mécanique (10/11/2026, lot « revue_meca », depuis l'intégration 0216684)

**Ce qui a été RECALCULÉ à la main** (scripts à part, `/usr/bin/python3.12 -I`, formules réécrites depuis les décisions
§ 3 et l'annexe A de l'analyse, sans lire `statique.py`) et comparé à `verifier` à 1e-9 : le cas de contrôle en
historique (M1…M4, 88,8621 %, N_ELS = V_ELS = 14,2533, N_ELU = 22,9667 kN, pression 59,389, arrachement 13,575), P0 / P1 /
Q1 / P15 (76,91 / 83,96 / 80,84 / 92,53 % en S3 ; 33,956 / 37,243 / 41,381 / 41,233 kN), B à Y = 85 et 45 (82,47 et
38,48 kN ; 2,886 kN·m ; 112,42 % ; nette 137,1 % ; 274,9 N/mm ; c = 10 → 115,45 kN ; u_V = 0 → 91,63 kN ; dx = 20 →
144,54 %), les jeux (112,43 / 95,38 / 120,69 % ; jeu_ancrage = 20 → 16,446 kN), a = 100 (L_eff = 194, 117,2 %), les
inégales L150×100×12 dans les deux orientations (128,3 / 131,1 % et 58,31 kN ; 128,3 / 157,4 % et 30,54 kN), une
L 40×40×4 et une L 250×250×35 dans les trois statiques, n = 1, 2, 5, d = 12 et 20, f_y = 235 et 460, coef = 1 et 2, les
saisies libres (r = 0 → 109,02 %, r = 6,5 → 98,94 %), L = 250 (106,63 %), R = 0 : 3 971 égalités, aucun écart. Les
signes et les faces (A : M > 0 et N = +R sur l'aile verticale, face du congé tendue ; B : M < 0, N = −R, V = 0 entre
l'angle et l'ancrage, V = H dessous), la section nette au niveau Y′ de sa combinaison, la pression sur le support, la
monotonie de l'enveloppe (aucune grandeur ne baisse quand dx ou dy croît : 8 statiques × 2 jeux × 7 pas), les
gouvernants nommés (S3 ← ancrage haut, H ← ancrage bas, B ← ancrage bas), les trois courbes de moment et l'enveloppe =
leur maximum point par point (et σ_éq, τ, t(s) de l'enveloppe = le maximum des neuf combinaisons), L_eff (jamais une
baisse de σ, l'aile verticale intacte, τ sur L_eff aussi), le maximum du congé balayé à 0,002 mm sur douze cas
(valeur jamais au-dessus du moteur, position à 0,003 mm), le catalogue (233 × A/B × 2 modes aux charges du contrôle :
544 calculs, 388 refus de domaine ; charges posées dans les ailes : 1 864 calculs ; aucun plantage, aucun NaN ou inf),
la garde (bascule à Y = 43,547 mm, ma bissection donne la même ; 33,2 mm serait P0), 60 refus de domaine chaque borne
des deux côtés, la note PDF sur quatre états neufs et une note à trois cornières (916 contrôles : chaque nombre imprimé
retrouvé à l'écran `api_web` ou dans le moteur à la précision imprimée, les deux pages, la page de suite, la sonde du
navigateur), les mutations annoncées rejouées PHYSIQUEMENT dans les sources (ρ₃ sans Δy, nette sans trous, M_angle = R·X′,
σ_éq sans le 3, enveloppe inversée : 4 à 22 échecs chacune ; note : dy non transmise, gabarit Xe faux, M du tableau à
zéro : rouges).

**Trouvé et corrigé** : la parité de la note cherchait « η max 95,8 % » n'importe où dans la page 1 — le récapitulatif
le répète, et la mutation « le bandeau imprime l'η de S1 » SURVIVAIT (60 OK). La parité lit désormais la ligne entière
du bandeau et la ligne du sommaire de la garde ; la mutation est dans la suite (61 contrôles).

**Deux points ouverts par la relecture, corrigés ensuite par le coordinateur (intégration finale, photo regelée dans un
commit distinct)** : le moteur écrivait neuf nombres de ses textes avec le point décimal — `_hypotheses` (σ_adm, τ_adm,
L_eff, facteur), `_avertissements` (garde × 2, pression du support × 2, R_ELU auto), `_informations` (C, facteur) — et
l'écran les affichait tels quels (« 236.7 N/mm² », « × 1.026 », « 52.50 kN ») ; ils passent par `entree._f` (décimales
fixes, virgule), et `test_corniere_moteur.py` refuse tout `\d.\d` dans les hypothèses, avertissements et informations de
cinq états (mutation « σ_adm au point » rejetée). L'arrachement vers le bord (`C90`) était calculé en B vers le bout
libre (haut − Y′) alors que l'effort du boulon sur l'aile y est dirigé vers l'angle (il retient la cornière qui descend),
où la matière continue dans l'autre aile : en B il n'est plus rendu (`ancrages.arrachement = None`, pas de ligne
d'information, l'hypothèse de B le dit) ; en A il reste (mutation « arrachement rendu en B » rejetée). Réfutés : σ = |M|/W + |N|/A toujours sur la même fibre (conservatif quand M et N sollicitent des fibres opposées :
A équilibre avec u_V < e/2 près de l'ancrage) ; la garde ne « voit » pas un ancrage bas dans la bande ± dy quand
Y + dy > 43,5 mm (les deux enveloppes sont gouvernées par l'ancrage haut : la méthode historique reste du côté sûr sur
le taux retenu) ; B, moment R·(X′ − e/2) et non R·(X′ − u_V) des décisions (le moteur est juste, § 8). Une note B
chargée (L 150×150×15, R = 60 kN, a = 120, Ø20) prend une page de suite (le tableau des sections y passe) : prévu, parité
tenue.

## 14 · La révision § 9 des décisions (10/11/2026 au soir) — état limite, ancrages, support, maillage, jeux

**La demande.** Le 10/11 au soir, l'ingénieur a demandé une mise à jour en une seule intervention : la page 2 de la
note en trois colonnes graphiques (largeur efficace et élévation ; les moments dessinés SUR la cornière, les trois
courbes et l'enveloppe ; un maillage de von Mises coloré), les paramètres des ancrages (nombre, entraxe, type,
profondeur, rondelles), le support (voile ou poutre avec ses limites), les jeux par défaut dx = ±10 et dy = ±5, le
choix ELS/ELU dans les hypothèses ; puis la page 1 resserrée et la colonne de gauche de l'écran avec un volet de
détails. Les décisions sont écrites AVANT le code dans `CORNIERE_DECISIONS.md` § 9 ; ce chapitre dit ce que le moteur
fait, renvoie aux chapitres des lots (§ 10 vues, § 11 écran, § 12 note), et donne les comptes de l'intégration.

**Le moteur (a41118d).**

- *État limite* (`etat_limite` = `ELS` | `ELU`, défaut ELS). En ELS, rien ne change : σ_adm = f_y/coef, τ_adm =
  σ_adm/√3, la réaction R est une valeur de service, R_ELU (saisie ou 1,5·R) sert aux chevilles. En ELU, R est saisie
  à l'ELU, la limite est f_y/γ_M0 avec γ_M0 = 1,0 (`entree.GAMMA_M0`, l'ANB belge), τ_lim = f_y/(√3·γ_M0), le critère
  reste von Mises (EN 1993-1-1 § 6.2.1(5)) — plus de 1,5 nulle part ; les chevilles reçoivent directement N = H/n et
  V = R/n (`N_ELU_direct`, `V_ELU_direct`), et `N_ELS`/`V_ELS`, `R_ELU`, `rapport` valent `None`. Les clés `sigma_adm`
  et `tau_adm` du résultat SONT la limite de l'état choisi (un seul nom pour l'écran et la note) ; `materiau` porte
  `etat_limite`, `gamma_M0`, `symbole_sigma` (« σ_adm » ou « f_y/γ_M0 ») et `symbole_tau`. L'invariant prouvé :
  taux(ELS, R) = taux(ELU, coef·R) à 1e-9 (le cas de contrôle en ELU à 64,14 kN rend 88,8621 %).
- *Ancrages* : `entraxe` (vide = L/n), positions z_i = L/2 + (i − (n−1)/2)·s (`entree.positions_ancrages`), distance au
  bout e₁ = (L − (n−1)·s)/2 ; refus de domaine aux minima de l'EN 1993-1-8 tableau 3.3 (s ≥ 2,2·d0 pour n ≥ 2 — 2,4·d0, p₂,
  depuis l'audit du 28/11/2026, § 15 —, e₁ ≥
  1,2·d0), `type_ancrage` (mécanique, chimique, traversant), `profondeur` (défaut 100 mm ; l'épaisseur traversée pour
  un traversant), `rondelles` 0/1/2 avec la table ISO 7089 / 7093-1 (`entree.RONDELLES`, `rondelle(d)`). Les ancrages
  sont toujours sur UNE ligne horizontale : ce lot ne change pas la statique, il la paramètre et la dessine.
- *Support* : `support` = voile (défaut, infini) ou poutre avec `support_haut`/`support_bas` mesurés depuis la face
  extérieure de l'aile horizontale ; refus si l'ancrage (Y ± dy, plus d0/2) sort de la poutre ou si le contact de la
  configuration B tombe hors d'elle ; `geometrie["bords_poutre"]` donne les distances de l'ancrage le plus proche aux
  deux bords (informations `bord_poutre_haut`/`bord_poutre_bas`).
- *Champ de von Mises* (`calculer(...)["maillage"]`, `PAS_MAILLAGE = (12, 36)` × `ZETA` neuf niveaux à l'origine ;
  (24, 72) × treize niveaux depuis § 9.9, soit 97 abscisses × 13 par aile) : pour chaque aile, σ_x = M·ζ/W + N/A et
  τ = V/A uniforme (le modèle du classeur, pas un calcul par éléments finis), σ_éq et le taux, l'ENVELOPPE des
  combinaisons de jeux maille par maille (jamais le moment d'une position avec le tranchant d'une autre), et le maximum
  nommé ; sur les sections S1 à S4, max_ζ σ_éq retrouve la vérification à 1e-9, et le maximum du champ est à moins de
  1 % du maximum réel du congé. Le COIN (`maillage["coin"]`, § 9.8 : 13 × 13 nœuds) et la DÉFORMÉE
  (`maillage["deformee"]`, § 9.9, ci-dessous) complètent le dictionnaire. `diagrammes=False` → `None`.
- *Jeux* : dx = 10, dy = 5 par défaut (étaient 20 et 10) ; R par défaut 35 kN.
- Preuve : `tests/test_corniere_moteur.py` § 10 bis — 118 contrôles, 41 mutations rejetées (parmi elles : la limite
  ELU qui garderait le coefficient 1,5, un maillage sans τ ou sur une seule combinaison, l'entraxe minimal oublié, le
  contact hors de la poutre, les positions sans e₁, le coin à un seul champ, la courbure du signe de M, le bloc d'angle
  qui ne tourne pas, le pivot pris au talon).

**Les lots.** Vues : 923576f (kit : la couleur portée par la primitive, `style_prim`) et 7bcb820 → § 10 révisé.
Écran : 5c70c4f, 2ea8561 (regel), c8a59aa, e37b5ac (γ_M0 « 1,0 », placeholders courts), e5031f3 (regel) → § 11.
Note : 1e9df24, dc22572 (page 2 dominée par les dessins, page 1 compacte, ELS/ELU, `formules.renommer`, peintre du kit : l'ancre
`end` calée à droite), 18ca8cc (doc) → § 12 ; intégration 5cb2f4e (légende des contraintes à la nouvelle échelle, le coin
compté, trois cornières dans `construire.NOTES_RELEVE`).

**Révision § 9.8 (f70b393, regel f8ac262)** — les remarques de l'ingénieur devant les captures : les courbes de l'aile
verticale par position de l'ANCRAGE (trois zéros à Y ± dy ; `courbes[].parametre`, `jeu`), le remplissage jusqu'à Mmax
sur les deux ailes et Mmax écrit à gauche, l'échelle de couleurs bleu → orange → rouge, le COIN maillé
(`maillage["coin"]`, § 9.6 révisé : sections 2 et 4 prolongées à la fibre de même distance à la face extérieure,
enveloppe des deux), la barre graduée en N/mm² et en %, le menu déroulant des 233 cornières à l'écran.

**Révision § 9.9** — la seconde remarque de l'ingénieur devant les captures : la barre de couleur s'ARRÊTE au maximum
du maillage (`t_haut`, sa valeur écrite ; 50/100/105 % gradués seulement sous ce maximum et à plus de
`ECART_GRADUATION` = 7 % de toute graduation gardée), les repères 1 à 4 HORS du dessin (pastilles reliées à la face
extérieure par le pointillé `sl` du kit, qui s'arrête au contour ; l'axe de l'ancrage en repères courts), le maillage
deux fois plus fin (96 × 12 par aile, 12 × 12 dans le coin, coordonnées arrondies à 4 décimales), et le maillage dessiné
DÉFORMÉ. La déformée est un MODÈLE du moteur (`_deformee`, `maillage["deformee"]`) : la poutre élastique de la
combinaison gouvernante — κ = −M(s)/(E·I(s)), E = 210 000 N/mm², I = b·t(s)³/12 avec la largeur du modèle de
contraintes et l'épaisseur vraie du congé —, double intégration par trapèzes sur les abscisses du maillage depuis le nu
de l'angle, bloc d'angle rigide (rotation θ, translation `u_bloc`), l'aile verticale fixée à l'ANCRAGE (Y′ de la
combinaison gouvernante) et à l'APPUI du schéma statique (pivot e/2 en historique, y_c en équilibre ; contact
haut − y_c en B), l'aile horizontale partant de l'angle avec la pente −θ ; u > 0 vers la face du congé ; `u_max`, `theta`,
`appuis` nommés. Cas de contrôle : u_max = 0,62 mm au bout de l'aile horizontale, θ = 2,9 mrad ; par défaut (R = 35, dx
= 10, dy = 5) 0,65 mm ; B : 1,59 mm (positif). La scène amplifie à `PART_DEFORMEE` × haut (10 %) et l'écrit. Ce que ça
vaut et ce que ça ne vaut pas : décisions § 9.9. Preuve : `fautes_deformee` (recalcul indépendant : κ, intégration,
appuis, θ, bloc, signe du bout en A et en B) et trois mutations dans la suite du moteur ; les nœuds déformés, le
contour, les pastilles, la barre et trois mutations (déformée non dessinée, barre jusqu'à 105 %, repère à travers le
dessin) dans celle des schémas ; la légende de la note dit la déformée et son u_max ; le rouge franc n'est dans le PDF
que si le maillage dépasse 105 % (suite de la note).

**Intégration (le coordinateur, sur l'arbre réuni).** Les trois lots apportés dans l'ordre schémas → écran → note
(cherry-pick ; un conflit de doc résolu à la main dans ce fichier : § 12 face au paragraphe de l'écran), puis
l'intégration propre : 5cb2f4e (la légende des contraintes à la nouvelle échelle, le coin compté dans les mailles, trois
cornières dans `construire.NOTES_RELEVE`) et db4c08e (site reconstruit) ; la révision § 9.8 (f70b393, regel f8ac262) ;
la révision § 9.9 (bb436b1), son site reconstruit et la photo de référence regelée (9fe3d3a — seules la légende de la vue
des contraintes et les nombres écrits dans le dessin changent, le calcul est identique : le regel a été accepté sans
raison à donner). Preuves sur l'arbre réuni après § 9.9 : moteur 118 OK (41 mutations rejetées), schémas 203 OK (26),
note 90 OK, kit 52 OK, module web 201 OK, photo de référence 21 OK ; harnais `module:corniere` 85 OK, `formats:corniere`
117 OK, `note_pdf` 119 OK, `pilote` 63 OK — 0 KO partout ; suite complète 119/119 suites vertes, 9 471 OK, 0 échec
(706 s sur 4 processus). Regardé, pas seulement compté :
les quatre vues rendues en PNG à la taille de l'écran et de la colonne de la note (A par défaut, B, ELU, B sur poutre),
les pages calcul et détails des notes PDF (els_A, B, elu, poutre_B), les captures du harnais (vue Contraintes sur PC,
dessin au téléphone). Les trois arbres de travail des lots ont été retirés une fois chacun de leurs commits reconnu dans
l'arbre réuni.

**Non fait, et pourquoi.** Le dimensionnement automatique (hors demande). Les autres modules (hors demande, le peintre du
kit n'a été touché que de façon additive : six classes puis `sl`). La déformée, d'abord non faite (« seulement si
disponible et justifiée »), a été demandée expressément ensuite et faite avec son modèle écrit (§ 9.9) ; aucun critère
de flèche n'est posé dessus.

**À confirmer par l'ingénieur.** Les défauts dx = 10 et dy = 5 (sa demande) ; R_ELU = 1,5·R comme valeur initiale en
ELS ; γ_M0 = 1,0 (ANB) et non 1,05 ; la profondeur par défaut 100 mm ; une rondelle par défaut.

## 15 · Audit du 28/11/2026 — les corrections, et les choix à trancher par le bureau

Un audit indépendant du module (formules et essais) a relevé 26 constats, chacun revu par un vérificateur adverse, les
graves par un second : 18 à corriger, 8 qui sont des choix de modèle. Chaque constat à corriger a été REJOUÉ sur le code
avant d'être corrigé (tous se reproduisent). La preuve : `tests/test_audit_corniere.py` (50 contrôles, une section par
constat, l'ancien et le nouveau résultat dans l'intitulé de chaque contrôle). Chaque correction a été RETIRÉE à son tour
(30 essais, le fichier modifié en place puis remis) : chaque essai fait rougir 1 à 3 contrôles de sa section, le témoin
(rien de retiré) reste à 50 OK. Les décisions qui changent sont écrites en révision datée : CORNIERE_DECISIONS § 10.

### 15.1 Ce qui a été corrigé (les défauts non conservatifs d'abord)

| Constat | Ce qui change | Avant → après (cas chiffré) |
|---|---|---|
| **F7**, **COR-E01** (non conservatif, majeur) | `entree.normaliser` : en A sur poutre, le talon doit porter sur la poutre (étendue au-dessous ≥ 0), refus chiffré ; les refus « l'ancrage sort de la poutre par le bas / par le haut » donnent leurs chiffres ; à l'écran le champ « ↓ au-dessous » a un minimum 0 et son aide parle du talon | poutre 150 / −40 : « ok » 84,16 %, N_ELS 13,22 kN — la statique vraie (contact au bord de la poutre) donne au moins 105,2 % et 22,6 kN par ancrage (× 1,7) → REFUSÉ, « le talon de la cornière ne porte pas sur la poutre … 40 mm » ; −72 : « … par le bas » sans chiffre → « Y − dy − d0/2 = 71 mm < 72 mm » |
| **COR-E02** (non conservatif, majeur) | `moteur._avertissements_domaine` : avertissement ROUGE `tranche_longue` quand max(s ; 2·e₁) (L pour un ancrage) dépasse la largeur de diffusion autour d'un ancrage, prise comme la longueur efficace d'un tronçon en T (EN 1993-1-8, rangée seule) min(2π·m ; 4·m + 1,25·(haut − Y)), m = Y − e − 0,8·r — l'analogie de l'analyse du classeur § 5.3 ; l'aide de L le dit | L = 3000, un ancrage : 8,42 % « ok » sans rien (la seule flexion longitudinale vaut 106 %) → même taux, rouge en tête « 3000 mm … ≈ 282 mm » ; L = 3000, 3 ancrages, R = 350 : 84,2 % sans rien → rouge (1000 mm) ; cornière neuve (100 mm) : rien |
| **F3** (non conservatif, mineur) | `entree.ENTRAXE_MIN` = 2,4 (p₂ : la file est perpendiculaire à V) ; le message, l'aide de l'écran (qui lit la constante) et les références de la note | entraxe 40 mm (d0 = 18) : admis → refusé, « 40 mm < 2,4·d0 = 43,2 mm … p₂ » ; 43,2 admis |
| **COR-E04** | l'aide de dy est composée selon le mode : en historique la traction suit le classeur (bras Y − jeu C76) et ne lit pas dy | « l'ancrage bas charge la traction » partout (faux en historique : N_ELS = 13,22 kN pour dy = 0, 5, 20) → dit seulement en équilibre (et pour B) |
| **COR-E05** | avertissement `bord_libre` (attention, A) : haut − (Y + dy) < 1,2·d0 — la pince dans le sens de l'effort du boulon | Y = 100, dy = 0 : « ok » 87,16 % sans rien → même taux, « 20,0 mm < 1,2·d0 = 21,6 mm » ; le refus reste un choix (F4, ci-dessous) |
| **COR-E06** | avertissement `rondelle_aile` (attention) : la rondelle contre l'aile (la large en 2, la normale en 1) monte sur le congé ou déborde du bout libre | Y = 95, rondelle large Ø50 : rien → « 125,0 mm > 120,0 mm » ; Y = 47 : « 17,0 mm < e + r = 28,0 mm » |
| **COR-E07** (conservatif) | `statique` : en équilibre A sous le pivot (s < y_c > e) M = R·(X′ − e/2), N = R, V = 0 ; formule `M_sous_pivot_A` (moteur, écran, note) ; le pivot est un coude des efforts ; les tronçons N/V et l'hypothèse le disent | y_c = 40 : S3 136,18 %, maximum 138,46 % → S3 105,16 % (σ = 241,11 + 7,78 = 248,89 N/mm²), maximum 105,7 % au pivot ; y_c = 0 (76,24 %) et y_c = 7,5 (80,96 %) inchangés |
| **COR-E09** | la bande des efforts des vues écrit M au millième (le composant partagé `etabli_compact.entete` accepte un 5ᵉ élément facultatif, les décimales — les autres modules sont inchangés) | L 40×40×4, R = 1 : « M max 0,0 kN·m » → « 0,032 » ; cornière neuve « 3,0 » → « 2,975 » |
| **COR-E10** | avertissement `R_ELU_faible` (attention, ELS) : R_ELU < R | R_ELU = 20 (N_ELU 7,56 < N_ELS 13,22 kN) : rien → averti |
| **COR-E11**, **F8** | `methode.resume` : l'accord (« 1 ancrage qui reprend R »), un jeu nul ne s'écrit pas « ± 0 », « une courbe par position de la charge (aile horizontale) et de l'ancrage (aile verticale) » ; même règle des jeux nuls dans l'hypothèse des jeux du moteur (« ancrage à Y, sans jeu ») et dans la légende des moments | « 1 ancrage qui se partagent », « ancrage à Y ± 0 », « Y − 0, Y, Y + 0 » → corrigés |
| **COR-E12** | fenêtres de calcul : la ligne du bras s'appelle « bras » (le nom que H lit), les négatifs avec le vrai signe moins, |x| sans parenthèses | « Y′ − y_c = Y′ − y_c = 80 − 0 », « |(-2,7125)| … |(-35)| » → « bras = Y′ − y_c = 80 − 0 », « |−2,7125| … |−35| » |
| **COR-E13** | la copie coupe le nom AVANT le suffixe et numérote un nom pris ; renommer en un nom déjà porté est refusé | « N » × 60 copié deux fois : trois noms identiques → trois noms distincts ≤ 60 caractères ; C2 → « C1 » : admis → refusé |
| **COR-E14** | le routeur rend le refus de `choisir` sans « ValueError : » (comme telecharger et transmettre) ; le refus de f_y écrit la valeur saisie exactement | « ValueError : la charge tombe au-delà… » → le message seul ; « f_y = 355 N/mm² : pas une nuance » pour 355,0000001 → « 355,0000001 » |
| **COR-E15**, **F9** | docstring du moteur et § 2 de ce document aux défauts d'aujourd'hui (75 ± 10, 85 ± 5) ; § 11 daté ; § 3.2 (courbes de l'ancrage) ; les décisions § 1, § 2, § 8 annotées, jamais réécrites | « 75 ± 20, 85 ± 10 », « η = 95,8 % » sans réserve → à jour ou datés |
| **COR-E16** | `api_web/corniere._calculer` : les cornières non ouvertes sans diagrammes, maillage ni annexes | note de 20 cornières : 1,1 s par résultat → 0,18 s (CPython) ; MO.verifier appelé une fois au lieu d'une par cornière |

**Le harnais suit** (attentes existantes changées, chacune commentée dans son test) : `tests/test_corniere_moteur.py`
(les refus de l'entraxe disent 2,4·d0 ; L = 129 avec trois ancrages — s = 43 mm — est maintenant refusé par l'entraxe, le
refus du bout se joue avec un ancrage, L = 40 ; la formule `M_sous_pivot_A` ajoutée à la table de réévaluation ; le nom
d'une mutation) ; `tests/test_api_web_corniere.py` (deux refus de l'entraxe : 2,4·d0 = 43,2) ; `tests/test_note_corniere.py`
(un état de plus, « A équilibre, pivot haut y_c = 40 », pour que le nouveau gabarit serve) ; la photo
`tests/reference_refonte/corniere.json` regelée avec sa raison (aucun taux ne change : le message de l'entraxe 30, le
cas renommé, l'avertissement rouge sur l'ancrage bas Y = 40, les « ± 0 », l'écriture des fenêtres). `site/web/verifier_site.js` :
aucune attente ne décrit un résultat changé (à regarder au passage : la bande « M max 2,975 » est plus large de deux
caractères). Le moteur embarqué (`site/web/moteur/moteur.zip`) est à reconstruire : `entree.py`, `statique.py`,
`moteur.py`, `methode.py`, `formules.py`, `schemas.py` ont changé.

**Non fait, et pourquoi.** F3 : le NOM « e₁ » de la distance au bout le long de L (c'est un e₂ au sens de l'EN, même
minimum 1,2·d0) est gardé — le changer touche les cotes des dessins, la note, l'écran et le harnais pour aucun chiffre.
COR-E14 : l'« except » général du routeur garde son « ValueError : » — cinq suites d'autres modules (catalogue, dalle,
dalles, flambement, sol) l'attendent pour une note illisible ; seul le refus de `choisir` est rendu tel quel.

### 15.2 Choix à trancher par le bureau (non codés)

| Constat | Ce qui se passe aujourd'hui (mesuré sur le code corrigé) | La décision à prendre |
|---|---|---|
| **F1** (majeur) — historique : le maximum du congé hors verdict | X = 60, Y = 55, R = 62 : « ok » 99,87 % (S3), maximum du congé 100,89 % (aile horizontale) et 104,25 % (verticale), l'équilibre P0 « nok » 100,89 % ; X = 40, a = 20, R = 28 : « ok » 91,47 % (S1), maximum 111,10 % ; aucune alerte | (a) faire entrer le maximum de l'aile HORIZONTALE dans le verdict historique — sa statique est la même dans les deux modes ; le cas de contrôle reste à 88,8621 % (max_h 77,40 % < S3) ; le test de parité ligne 664 et la mutation ligne 1384 sont à revoir ; (b) un avertissement rouge quand le maximum de l'aile verticale dépasse 100 % ; ou garder |
| **COR-E08** — le même écart, en petit | défaut : S3 84,16 %, maximum du congé 85,21 % ; R = 41,2 : « ok » 99,07 % pour un congé à 100,30 % ; sur le catalogue, +1 % en médiane, jusqu'à +4 % | un avertissement « attention » (ou la ligne orange) quand le congé passe 100 % sous un verdict conforme |
| **COR-E03** (majeur), **F2** — historique : la traction ignore dy | Y = 60, dy = 20 : 19,83 kN par ancrage en historique, 22,60 en équilibre P0 (+14 %), 27,82 en P1 (+40 %), garde muette ; dy = 20, Y = 85 : 13,22 / 13,91 / 15,73 ; défaut (dy = 5) du côté sûr (13,22 / 11,30 / 12,47) ; seuils dy > 9,1 mm (P1), > 16,6 mm (P0) | étendre la garde aux efforts d'ancrage (rouge si H de P1 > H historique) ; ou bras historique min(Y − jeu ; Y − dy − e/2) — casse la parité avec le classeur (test ligne 335) ; ou garder (l'aide le dit depuis COR-E04) |
| **F6** — largeur d'appui a : seule l'aile horizontale réduite | X = 45, dx = 5, a = 100, R = 55 : « ok » 96,50 % (S1) ; S3 78,13 % sur L = 300, 103,72 % sur 226 mm (a + 2·(X′ + r)) ; un calcul de plaque de vérificateur donne 105,6 à 117,9 % | une largeur min(L ; a + 2·(X′ + r)) à S3 et S4 après validation sur un calcul de plaque ; au minimum l'hypothèse « l'aile verticale et les ancrages restent calculés sur L » |
| **F4** — la pince vers le bout libre en A | aujourd'hui AVERTIE (COR-E05) : Y = 100 → « ok » 87,16 % + `bord_libre` ; Y = 110, d = 12 → « ok » 89,57 %, arrachement 38,89 N/mm² en information ; F_b,Rd non calculée (≈ 40 à 125 kN contre 17,5 kN par ancrage) | refuser (le sélecteur perd des petites cornières, des notes v1 peuvent être refusées) ou garder l'avertissement ; F_b,Rd en information à l'ELU |
| **F5** — B : charge près du mur refusée | B, X = 25, dx = 0 : refusé (« dans l'angle », X − dx ≤ e + r = 28) alors que la charge porte sur la face plate ; X = 29 : « ok » 38,47 % | en B, la borne X − dx > e/2 (ou > u_V), dessins et note à vérifier ; aujourd'hui du côté sûr (refus) |
| **COR-E17** — ELU élastique | W = b·t²/6 ; un plat plein a W_pl/W_el = 1,5 (gain réel moindre avec N et V) | une option « vérification plastique à l'ELU », désactivée par défaut, ou garder |
| **Seuil de `tranche_longue`** (introduit par COR-E02) | tronçon en T : 282 mm (cornière neuve, rien) ; ancrage bas Y = 40 → 92 mm, rouge (100 mm par ancrage) ; L 40×40×4 à 100 mm par ancrage → 92 mm, rouge ; n = 10 sur 3000 (300 mm) → rouge, à la limite. La diffusion élastique 2·(Y − dy − e − r) + Ø rondelle serait plus sévère (134 mm sur la neuve, 44 mm à Y = 40). Le sélecteur garde son ★ : L = 3000, un ancrage → ★ L 100×100×6 à 57,8 %, qui porte le rouge | le seuil (tronçon en T, diffusion élastique, ou un autre) ; refuser l'étoile à une cornière qui porte l'avertissement ; le modèle longitudinal reste l'étape 4 |
| **Les autres seuils introduits** | `bord_libre` et `rondelle_aile` en « attention » ; sans rondelle (0), l'écrou n'est pas contrôlé (pas de table d'écrous) ; R_ELU < R averti, jamais refusé | les niveaux, et l'écrou |

**Incertains** : aucun. **Réfutés** : aucun.

## 16 · La note A3 (lot NA4, 13/12/2026) — `acier/corniere/note_a3.py`

Elle remplace la note A4 du § 12 sur le site (`api_web/note_corniere.pdf`) ; `note.py` et `methode.py` restent dans
le dépôt sans appelant, à retirer quand l'A3 aura été validée en ligne. Le gabarit et ses règles :
`docs/acier/NOTES_A3.md` et les décisions du 12/12 (`docs/assemblages/ASSEMBLAGES_MOTEUR.md`).

| Fichier | Responsabilité |
|---|---|
| `developpement.py` | côté moteur, lu par la note seule : le `Developpement` de chaque vérification (S1 à S4, maxima du congé, section nette en B) — où / quoi, la chaîne des formules du moteur (`formules.GABARITS`) avec ses valeurs remplacées, la fin η — ; les limites du chapitre 1 ; la largeur efficace et les efforts par ancrage (chapitres sans verdict) |
| `note_a3_textes.py` | la `Page` : bandeau, hypothèses courtes, chapitres, groupes « Sections » et « Ancrages », récapitulatif et « Taux maximal … — dimensionnant : … », conclusion (le verdict, puis chaque avertissement du moteur, nommé) |
| `note_a3_plan.py` | la colonne grise (la coupe et l'élévation de l'écran) et le PLAN DE PRINCIPE (la coupe à la plus grande échelle normalisée qui tient sur la page, texte ≥ 6,1 pt, cartouche) |
| `note_a3.py` | le document : la garde A3 sans légende, puis par cornière ses pages de calcul et son plan, dans un seul PDF ; la disposition de chaque note est choisie sur un brouillon (`ranger`), puis rejouée |

**Copies nommées** (en tête de `developpement.py`, prouvées par l'évaluateur indépendant) : τadm = σadm/√3 (ELS) ;
b = min(L ; a + 2·(X′ − r − e)), la largeur efficace quand a est saisie ; C = Mmax/(Y − jeu) (historique) ; dsup et
dinf (support poutre).

**Ce qui ne s'écrit pas en formule.** La position s des maxima du congé (recherche numérique : grille puis section
dorée) et la face retenue par la section nette : la ligne « où » les nomme. Les taux partiels σ/σadm et τ/τadm ne sont
pas imprimés : η (von Mises) les borne, comme dans la note A4. Une chaîne déjà écrite dans une section précédente est
reprise par son renvoi (« Mmax = 2,975 kN·m · YH = 77,5 mm (§ 3) »).

**Hors verdict.** En méthode historique, les maxima du congé sont donnés en information (le classeur ne les a pas) :
comme à l'écran, leur taux s'écrit en gris avec « hors verdict » à la place de OK / NON OK, à leur titre et au
récapitulatif (`composer.bloc(…, en_verdict=False)`) ; la ligne « où » le dit aussi. Ils n'entrent ni dans le
« Taux maximal » ni dans la conclusion (§ 15.2, F1 et COR-E08 : à trancher par le bureau).

**Les dessins.** Les cotes de la coupe sont rangées en files à la taille du texte : quand fs grandit, le dessin grandit
plus vite et se réduit dans la colonne ; son texte plafonne vers 6,4 pt. Le kit garde alors le plus grand dessin essayé
dont le texte s'imprime à 6,2 pt au moins (`acier/note_a3/dessins.T_LISIBLE` ; aucune vue des assemblages n'est
concernée, mesuré). Une vue n'est jamais refaite au-delà de 1,45 × le fs de l'écran (`note_a3_plan.FS_MAX` : au-delà,
les étiquettes de la L 40×40×4 se chevauchent) ; chaque étiquette est relevée à la taille du texte des cotes
(`texte_minimal`).

**Pages.** Défaut, B, deux cornières (a = 100 et B) et les dix-huit états de `test_note_corniere.py` : une page de
calcul par cornière, puis son plan (avant : une garde A4 portrait, puis deux pages A4 paysage par cornière). La
garde compte les pages ; une note qui ne tiendrait pas dans sa mise en page est refusée, jamais tronquée.

**Preuves.** `test_note_corniere.py` (parité avec `verifier`, identification, refus, sonde navigateur, mutations),
`test_note_a3.py` § 10, `test_note_a3_substitutions.py` (137 cas nommés et tirés au sort), `test_note_a3_relecture.py`
§ 14.

**Reste.** L'écran n'a pas d'option « sans taux » (le générateur la prend : `infos["sans_taux"]`, et le site la
transmet depuis la relecture du lot) ; le module Streamlit n'a pas de bouton PDF.

**Relecture du lot (NA4 7/7)** — « Lot du 13/12/2026 » de `docs/acier/NOTES_A3.md` : le récapitulatif n'imprime plus le taux de l'autre mode de la
configuration A (aucun chapitre ne le développe ; la garde « équilibre P1 » dépassée reste une réserve rouge) ; le jeu
s'écrit Δx, Δy dans toutes les formules ; |M| sans signe dans σ ; « (par défaut) » au lieu de « (auto) » ; la note du
site sans les taux. Preuve : `tests/test_note_a3_relecture.py` § 17.

**Les sections en deux tableaux et la carte de von Mises (NA5, 13/12–14/12/2026)** — demande du propriétaire (13/12,
dictée) : « Pour les cornières, tu vois, on fait l'aile horizontale, l'aile verticale. Après, tu fais les sections. Ce serait
peut-être bien d'essayer de regrouper ça […] deux tableaux distincts, aile verticale, horizontale […] section 1, 2, 3, 4
qui se mettent correctement […] les bras de levier, les moments, les W, tout ça, mais en un seul » ; « intègre, quand on
compare les contraintes de von Mises […] Il faut que ça paraisse de manière harmonieuse ». Aucun résultat ne change (taux
identiques au bit près à a9c97b2 et b58c506 ; les vues de l'écran identiques à l'octet, `schemas.py` compris).

| Fichier | Responsabilité |
|---|---|
| `developpement_sections.py` | côté moteur, lu par la note seule : les deux chapitres des ailes — par tableau, ses lignes (une par coupe : sections, maximum du congé « ◉ », section nette), ses colonnes (s, t, b quand elle varie, bras, ρ, M, W, A, σ, τ, σéq), ses données, sa chaîne commune et la ligne de ses lieux ; `regrouper` (les coupes de même signature dans un tableau, quel que soit leur ordre), `Ligne.lue` (la chaîne que la coupe LIT), `ecrite` (une ligne n'est réécrite que redéfinie) |
| `note_a3_sections.py` | la composition : un chapitre par aile (son verdict OK / NON OK à droite du titre ; « dimensionnant »), ses tableaux (`page.TableauCalcul`), la carte (groupe « Maillage »), la ligne de vérité, le récapitulatif ; `EtiquettesCarte` : les nombres que la note écrit sur la carte, ceux des tableaux |
| `note_a3_carte.py` | (NA5 4/4) la carte de la note : la vue `schemas.contraintes` de l'écran, INCHANGÉE, dont la note ne remplace que des textes (le maximum ◉ de chaque aile, σéq à côté de chaque pastille, le haut de la barre, la barre sans % sans les taux, la seule ligne de la déformée) |

**La disposition.** Un chapitre par aile, « Aile horizontale » (1, 2, ◉) et « Aile verticale » (3, 4, ◉, section nette) ;
dans chacun, UNE ligne par coupe, la formule de chaque grandeur dans l'en-tête de sa colonne, le taux et OK / NON OK au
bout de la ligne ; au-dessus, les données que ses formules lisent (une fois par chapitre) et la chaîne commune (X′, Y′, H,
le moment constant de B, la largeur b) ; dessous, en petit, où est chaque coupe et les lignes propres à une coupe (t(s)
au maximum du congé, d0 et bnet). Le maximum du congé de la méthode historique est une ligne de son tableau, son taux en
gris et « hors verdict ». **Un second tableau** dans une aile seulement quand la FORMULE d'une grandeur change d'une
coupe à l'autre (le moment sous le pivot de l'équilibre, M = R·(X′ − e/2) ; sous l'ancrage de B à u_V = 0,
M = H·(sc − s)), quand N ou V changent de source (B : N = −R et V = 0 pour 3 et 4, N = 0 et V = H au maximum) ou quand
la combinaison change ce qu'une formule lit (H d'une autre combinaison) ; il n'imprime que les données et la chaîne
qui changent. Mesuré le 14/12/2026 sur les 84 cornières de la relecture : 68 ont un tableau par aile, 16 un second
tableau sur l'aile verticale (B à u_V = 0, B en équilibre, le pivot), aucune trois (avant : 4 en avaient trois).
Une ligne de chaîne que rien ne lit ne s'imprime pas (B : Y′, ya, bras et H, quand N = −R et V = 0 ; avant, quatre
lignes inutiles et un second H sur la page).

**La carte** est posée en tête de la dernière colonne de la page, EN FACE des deux tableaux (les ancrages suivent les
tableaux dans leur colonne) : dans la colonne grise avec la coupe et l'élévation, la coupe tombait sous 6 pt (la note
par défaut refusée, 5,7 pt) et les trois vues à 234 pt de large au lieu de 300. Ses nombres sont les cases des tableaux
(même source, même arrondi : `note_a3_sections.nombre`) ; dessous, la ligne de vérité : « Contraintes de poutre dans
l'épaisseur (σ = M·ζ/W + N/A … ; τ = V/A) aux nœuds d'un maillage de l'enveloppe des combinaisons, le coin par les
sections 2 et 4 prolongées : pas un calcul par éléments finis. » (NA5 4/4) La vue est celle de l'écran, sans crochet :
`schemas.py` est identique à l'octet à a9c97b2 (la production b58c506), et l'empreinte de calcul du module avec lui — la
pastille « vérifié » des cornières ne tombe pas pour un changement de la seule note. La barre garde le haut de l'écran
(le maximum du maillage, que le maximum du moteur dépasse de moins de 0,1 %) ; son étiquette dit le maximum des tableaux.

**Copies nommées** (en tête de `developpement_sections.py`, prouvées case par case) : bras = X − s (historique) ou
X′ − s (équilibre), aile horizontale — Xe et Xe+r du moteur, et au maximum du congé, où le moteur écrit
M(s) = R·(X′ − s), le bras et M = R·(bras + Δx) (ou R·bras) ; bras = Y − s et ρ = (bras + Δy)/(YH + Δy) (historique,
aile verticale) — au maximum, où le moteur écrit Hs = Mmax/(YH + Δy) et M(s) = Hs·(Y′ − s) = ρ·Mmax ; N et V de
l'équilibre écrits par leur source (« N = R », « V = H », « N = −R », « V = 0 ») ; sc = haut − c, le contact au bout libre
de la configuration B (`statique` : s_contact), que lit M = H·(sc − s) sous l'ancrage. Les lignes X′, Y′ et Hs d'un maximum de
la méthode historique ne sont donc pas imprimées (`developpement_sections.REECRITES`).

**Ce qui change à la lecture** : 4 à 7 chapitres (sections et congé, 458 + 252 pt par défaut, 51 lignes) deviennent
deux tableaux (285 pt, 18 lignes) ; la page de calcul reste une ; « au pied du congé » ne se dit plus d'un maximum hors
du congé (B à u_V = 0 : « maximum de l'aile, hors du congé »).

**La relecture (NA5 4/4, 14/12/2026)** a trouvé, et le lot a corrigé : (1) un tableau qui reprenait une chaîne « déjà
écrite » alors qu'un tableau intermédiaire l'avait redéfinie (A en équilibre, pivot y_c ≥ 10 et jeu Δy : la ligne ◉ de
l'aile verticale se refaisait avec les Y′ et H de la section 4, d'une autre combinaison ; les nombres imprimés étaient
justes) — les coupes sont regroupées par signature quel que soit leur ordre et une ligne redéfinie est réécrite ; les
tirages de la preuve font varier y_c, u_V et Y ; (2) trois tableaux sur une aile (18 % des tirages) — un au plus par
signature, les données une fois ; (3) le crochet de la note dans `schemas.py` — retiré ; (4) quatre lignes de chaîne que
rien ne lisait en B. Une autre faute, trouvée par les nouveaux tirages et présente avant le lot : un même moment calculé
par deux chemins du moteur (3,0625 et 3,0624999…) s'imprimait « 3,063 » au-dessus d'un tableau dont une case lisait
« 3,062 » ; l'évaluateur accepte un terme imprimé à sa dernière décimale au demi près (`note_a3_evaluateur.arrondi_de`),
pas davantage.

**Preuves.** `tests/test_note_a3_substitutions.py` (l'évaluateur indépendant, `verifier_tableaux` : chaque en-tête est la
formule de chaque case de sa colonne, chaque terme est imprimé dans la ligne ou autour du tableau, chaque case se refait
depuis son en-tête et sa ligne, chaque grandeur du moteur à l'identique ; les tirages font varier Y, y_c, u_V et Δy, deux
cas fixes du pivot ; le regroupement d'avant, cassé exprès, rougit), `tests/test_note_corniere.py` § 5 bis (deux
tableaux, une ligne par coupe, les cases du moteur, la carte aux mailles et couleurs de l'écran et aux nombres des
tableaux, la ligne de vérité ; (NA5 4/4) un tableau par signature, chaque ligne de chaîne lue par une formule, une
donnée une fois par chapitre, deux tableaux par aile au plus, la vue de l'écran sans crochet ; chacun avec sa version
cassée exprès), `tests/test_note_a3.py` § 10, `tests/test_note_a3_relecture.py` § 14.

## Lot du 19/12/2026 (lot DH, étape 4, P8) : la saisie telle que saisie, à l'écran et dans la note

Décision du bureau du 19/12/2026 (K5.3a, D7 a). Le moteur NOMME les termes saisis de ses formules (`moteur._nommer_saisies`,
`TERMES_SAISIS` : `t["saisi"]`) ; l'écran les écrit tels que saisis dans ses substitutions (`api_web/corniere._v` : « 35,125 ×
(75 + 10) ») et un nombre calculé par l'arrondi des moteurs (demi vers l'extérieur), jamais par `round()` de Python qui
arrondit au pair (35,125 → « 35,12 » : la substitution montrait un effort PLUS PETIT que la saisie). La bande de
l'en-tête, le cartouche du plan (Y, s saisi, L, Ø d, trous), les limites (coef), les données R des tableaux, l'entraxe
saisi (écran, dessin, hypothèse, note) et les dessins (cotes X, Y, L ; dx, dy, d, r, hef) écrivent la saisie telle que
saisie ; les substitutions de la note gardent la règle des formules (la garde des saisies : R et R_ELU dans
EFFORTS_SUBSTITUES). La désignation s'écrit par l'écrivain commun (`acier.profiles.designation.ecrite`, K4.7) ; le
sélecteur garde la clé du catalogue et écrit la désignation. Le moteur ne charge que la bibliothèque standard, le
catalogue et les nuances (l'entraxe saisi de l'hypothèse par `_g`, l'écrivain des saisies du module).

### Les repères internes (lot DH, étape 4, P8 — K2.6, décision du bureau du 19/12/2026)

Décision Q3 (a) : on retire les repères internes, pas le sens. « méthode historique (classeur P8) » devient « méthode
historique du bureau » (`entree.LIBELLES_MODE`, lu par l'écran, les infobulles, les messages et les notes) ; le mode court
de l'écran « historique (P8) » devient « historique », le sélecteur « Historique » (un mot, comme « Équilibre » :
« Historique · méthode du bureau » se repliait sur deux lignes au téléphone et à la tablette — vu sur les captures du
harnais ; le nom entier est dans l'aide et dans les résultats) ; « Formules de la
feuille P8 » (hypothèse) devient « Formules de la méthode historique » ; les références de la note et de la vue Méthode
nomment « la méthode historique du bureau » ; « (C88 du classeur) », « (C90 du classeur) » sortent des messages des
ancrages ; l'aide du sélecteur dit « les formules de la méthode historique du bureau ». La note n'écrit plus les
cellules du classeur dans sa prose (« … · classeur C19 C35 … » de la ligne « où » d'une section et de celle des
ancrages, « (classeur C19 …) » de la ligne sous un tableau des sections). Reste, à l'écran : la cellule du classeur
entre parenthèses derrière une formule du mode historique (la comparaison avec le classeur), dans l'hypothèse du bras
d'ancrage (« C76 = … ») et dans le libellé du champ « jeu C76 » (et son aide) — elles iront dans une colonne dédiée (à
l'étape suivante). Le juge commun lit aussi « feuille
P8 » (`tests/outils_notes/juge_sans_taux.py`, constat C21). Garde de l'écran :
`tests/test_api_web_corniere.py` lit chaque réponse des cas de référence avec les motifs du juge ; la mutation « méthode
historique (classeur P8) » remise le fait rougir.

### Traitement de l'étape 4 (22/12/2026)

- **Le signe « − »** (T2) : les refus de l'entrée écrivent une valeur négative avec le signe moins (« l'ancrage entre
  dans le congé de l'aile verticale : Y − dy − d0/2 = −34 mm », jamais « -34 ») — `entree._g`, `_exact`, `_f` passent
  par `acier.ecriture.signe`, importé seul (la pureté du moteur, `tests/test_corniere_moteur.py` § 13, l'admet).
- **Ce qui reste au registre des textes de dessin** (corpus complet du 23/12/2026) : 148 entrées (K1.2),
  cinquante cas, avec et sans les taux — le dessin des sections de la page 2 (142) et de la page 3 (6) : « R = 35 kN » sur « aile horizontale
  rabattue » (42) ou sur « dy = 5 » et « r = 6 », les cotes « dx » et « dy » cachées ; à l'étape 5 : la taille finale donnée
  aux vues avant le placement, une légende sous la vue pour une étiquette sans place. Les trois autres registres sont
  vides.

### Second audit du 23/12/2026

- **Une épaisseur à plus de 9 décimales** (saisie libre, valeur collée d'un tableur : 25/3 = 8,3333333333) faisait planter
  tout affichage (TypeError ; 106 épaisseurs sur 200 à 12 décimales). Les abscisses des ailes s'arrondissent à 9 décimales :
  l'une d'elles tombait juste sous e, où `statique.t_conge` ne rend pas d'épaisseur (le bloc d'angle). Une abscisse à moins
  de 1e-8 mm sous e est désormais lue e — un seul lieu, qui couvre les trois arrondis (`statique.abscisses_exploration`,
  le maillage et l'enveloppe du moteur). Le résultat est celui de l'épaisseur arrondie à 6 décimales ; aucun autre ne change.
  Contrôle : `tests/test_corniere_moteur.py` § 10, et sa mutation § 14.

## Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **R et R_ELU** s'écrivent avec deux décimales au moins, dans leur champ, la bande, les blocs, la fenêtre et les en-têtes (« 35,00 »,
  « 52,50 », « 35,125 ») — la même réaction se lisait « 35 », « 35,0 » et « 35,00 » (`api_web/corniere._effort`) ; ρ_ELU « 1,5 »,
  jamais « 1,5000 » ; γ_M0 « 1,0 » dans l'hypothèse. Les quatre dessins et la note suivent (la part des dessins des notes).
- **Les cellules du classeur** (mode historique) se lisent en TÊTE de chaque groupe de formules, comme dans la note, plus au milieu
  d'une ligne (`_cellules`, copie nommée de `acier.corniere.formules.cellules`, liée par `tests/test_api_web_corniere.py`).
- **Les textes du moteur** (hypothèses, avertissements, informations) sont posés par `commun.phrase` : « σ_adm = f_y/1,5 », « V_ELS/(d·e) »,
  « y_c », « u_V » se lisaient avec leur tiret bas.
- **Les refus** répètent la saisie par `acier.ecriture.repete` — une seule source : `entree._lu` disparaît.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.
