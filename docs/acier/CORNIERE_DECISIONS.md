# Cornières d'appui — décisions de conception du module refondu (10/11/2026)

*Écrit par le coordinateur avant de lancer la refonte, à la demande de l'ingénieur du 10/11/2026 : « module des deux
cornières, organisé comme la poutre (données à gauche, schémas au centre, résultats à droite), avec sa note de calcul ;
mon classeur Excel ne traite que la cornière vers le bas, il faut réfléchir à la cornière vers le haut ».
Base : l'analyse critique du classeur, `docs/acier/corniere_excel/ANALYSE_CORNIERE_EXCEL.md` (07/11/2026), dont les
chiffres font foi (chaque nombre y sort d'un script). Ce document FIXE les choix ; `CORNIERE_MOTEUR.md` (réécrit par le
lot) décrit ensuite ce qui est livré. Les questions 8.6 de l'analyse restent ouvertes : là où il a fallu trancher sans
l'ingénieur, le choix est marqué **[à confirmer]** et repris dans `docs/site/SUITE_DU_CHANTIER.md`.*

## 1. Ce que le module devient

- **La référence n'est plus l'écran Streamlit `modules/corniere.py`** (modèle « lame », vérification longitudinale qui
  répète la transversale : défaut non conservatif signalé dans `DEFAUTS_STREAMLIT.md`) mais **le classeur de l'ingénieur**
  (feuille `P8`, cas de contrôle L120×120×15, S355, L = 300 mm, R = 42,76 kN, X = 75, Y = 85, Xj = Yj = 0,
  coefficient 1,50 → M1 = 2,00972 ; M2 = 2,56560 ; M3 = 2,35870 ; M4 = 2,89665 kN·m ; taux 88,8621 % en section 3).
  L'ancien moteur lame (`acier/corniere/entree.py`, `moteur.py` du 07/11) et sa preuve de parité
  (`tests/test_corniere_moteur.py`) sont RETIRÉS : ils ne décrivent plus le module. L'écran Streamlit n'est pas modifié
  (il reste tel quel dans l'application du bureau ; sa ligne de `DEFAUTS_STREAMLIT.md` est complétée : « le site ne le
  reproduit plus »).
- **Deux configurations**, chacune avec son propre équilibre (analyse § 6) :
  - **A — aile horizontale EN BAS** (celle du classeur) : la charge pose sur l'aile horizontale, l'aile verticale monte
    le long du mur, l'ancrage est au-dessus de l'angle. Le talon (arête inférieure) s'appuie sur le mur, l'ancrage est
    tendu, l'aile verticale est TENDUE (N = +R), son moment est nul à l'ancrage et croît vers l'angle.
  - **B — aile horizontale EN HAUT** : la charge pose sur l'aile horizontale, l'aile verticale DESCEND le long du mur,
    l'ancrage est au-dessous de l'angle. La cornière tourne autour du BOUT LIBRE de l'aile verticale, qui s'appuie sur
    le mur ; l'ancrage est tendu ; l'aile verticale est COMPRIMÉE (N = −R) ; entre l'ancrage et l'angle, le moment est
    CONSTANT et MAXIMAL, M = R·(X' − u_V), quelle que soit la position de l'ancrage (statique de la partie au-dessus de
    la coupe : certain) ; le trou d'ancrage est dans ce moment maximal (section nette à vérifier) ; la compression du
    mur au bout libre est une pression locale à signaler. **Les formules du classeur ne s'appliquent pas à B**
    (elles donneraient −18,3 % sur M3) : B se calcule TOUJOURS en mode « équilibre ».
- **Deux modes de calcul** pour la configuration A :
  - **« Méthode historique »** (par défaut en A) : les formules de `P8` mot pour mot, chaque grandeur portant le nom de
    sa cellule dans la fenêtre de calcul (`C19` Xe, `C25` YH, `C56` ρ₃, `C82` N_ELS…). C'est la méthode validée de
    l'ingénieur ; le test la reproduit à l'identique.
  - **« Équilibre »** : un seul corps libre, pivot y_c et ligne d'action du cisaillement u_V nommés et dessinés ;
    efforts N et V exacts dans chaque aile ; maximum cherché le long du congé. Le même mode sert à B.
  - Dans chaque mode, le résultat montre EN INFORMATION le taux maximal de l'autre mode (A seulement), pour que
    l'ingénieur voie l'écart (sur le cas de contrôle : historique 88,86 %, équilibre P0 76,91 %). *Précisé le 28/11/2026
    (audit F9) : équilibre P0 76,91 % en S3, 77,94 % en taux maximal — c'est ce dernier que la ligne de comparaison rend.*
  - **Garde** (mode historique) : le moteur calcule aussi l'équilibre P1 (pivot e/2, u_V = e/2) ; si l'équilibre donne
    un taux PLUS GRAND que la méthode historique sur l'aile verticale (ancrage bas : Y′ sous ≈ 33 à 43 mm pour le cas
    de contrôle, analyse § 1.3 et D.3), un avertissement rouge le dit avec les deux chiffres. La méthode historique
    n'est alors plus du côté sûr.
- **Ailes inégales** : l'orientation est un PARAMÈTRE (`aile_horizontale` : laquelle des deux ailes porte la charge),
  jamais une ligne en double du catalogue. Le catalogue du site (`acier/profiles`, familles L et LI, r1 = congé,
  r2 = bout d'aile) reste la source unique ; la saisie libre demande A, B, t et r.
- **Tranche courte, comme le classeur** : longueur reprise L, n ancrages sur L qui se partagent R/n et la traction. La
  cornière LONGUE à ancrages multiples (modèle longitudinal, analyse § 5 ; « deuxième grand développement » de
  l'ingénieur) n'est PAS dans ce lot : l'architecture le prévoit (charges et ancrages déjà nommés et positionnés sur
  L dans l'élévation), rien n'est inventé. Écrit comme suite dans SUITE_DU_CHANTIER.

## 2. Les grandeurs d'entrée (toutes en mm, kN, N/mm² — plus de cm : les pièges d'unités du classeur disparaissent)

| Rubrique | Champ | Défaut (cornière neuve) | Sens |
|---|---|---|---|
| 1 Cornière | `standard` / `profil` ou `A`, `B`, `t`, `r` | catalogue, **L 120x120x15** | la section ; `r` = congé r1 (catalogue) ou saisi |
| | `aile_horizontale` | `"A"` | laquelle des ailes porte la charge (A = la première du nom, h au catalogue) |
| | `configuration` | `"A"` | A = aile horizontale en bas (classeur), B = en haut |
| | `fy` | 355 | nuance (235, 275, 355, 420, 460 : les nuances du site) |
| | `coef` | 1,50 | coefficient global sur f_y : σ_adm = f_y / coef, τ_adm = σ_adm / √3 (méthode aux contraintes admissibles, efforts ELS non majorés — dit tel quel à l'écran et dans la note : ce n'est pas une justification EC3 aux états limites) |
| 2 Charge | `R` (kN, ELS) | **35** | la réaction posée sur l'aile horizontale, sur la longueur reprise L (le cas de contrôle en met 42,76 : le défaut est plus bas pour qu'une cornière neuve, avec son jeu de 20 mm, soit conforme) |
| | `L` (mm) | 300 | longueur reprise : largeur de toutes les sections |
| | `X` (mm) | 75 | distance du nu du mur (dos de l'aile verticale) à la ligne d'action de R |
| | `dx` (mm) | **20** **[à confirmer]** — *révisé § 9.4 : dx = 10, dy = 5 (annoté le 28/11/2026, audit F9)* | jeu de position de la charge, dans les DEUX sens : la charge est calculée à X − dx, X et X + dx, et chaque grandeur vérifiée garde la plus défavorable des trois (§ 3.0, l'ENVELOPPE — idée de l'ingénieur du 10/11). Le classeur l'appelle Xj (`C14`), à 0 dans la note validée ; l'ingénieur demande 20 mm par défaut (sa demande du 07/11, § 3). Le cas de contrôle du test est joué avec dx = 0 ; l'écran dit, dans l'ⓘ et dans la fenêtre, le taux sans jeu |
| | `a` (mm) | vide = L | largeur d'appui réelle de la charge ; si a + 2·Xe < L, la largeur efficace à la section 1 vaut L_eff = min(L ; a + 2·Xe) (diffusion à 45° jusqu'au pied du congé, analyse § 5.3) et σ de l'aile horizontale est majorée de L/L_eff ; information, du côté sûr, sans effet quand a est vide |
| | `R_ELU` (kN) | vide = 1,5·R **[à confirmer]** | la réaction ELU pour les efforts d'ancrage à donner à Hilti ; vide : 1,5·R affiché « auto · 1,5·R » avec l'ⓘ « à remplacer par la combinaison réelle 1,35·G + 1,5·Q » ; jamais un coefficient caché (le classeur tapait 68,9) |
| 3 Ancrage | `Y` (mm) | 85 | distance de la FACE EXTÉRIEURE de l'aile horizontale (le dessous en A, le dessus en B) à l'axe de l'ancrage : la même cote pour le même trou quand on retourne la cornière |
| | `dy` (mm) | **10** **[à confirmer]** — *révisé § 9.4 : dx = 10, dy = 5 (annoté le 28/11/2026, audit F9)* | tolérance de position de l'ancrage (perçage), dans les DEUX sens : l'ancrage est calculé à Y − dy, Y et Y + dy et chaque grandeur garde la plus défavorable (§ 3.0). En A, c'est l'ancrage HAUT qui charge les sections 3 et 4 (le Yj du classeur, `C17`) et l'ancrage BAS qui charge la traction ; en B, l'ancrage bas (vers le bout libre) charge la traction, les sections n'en dépendent pas — l'enveloppe le trouve seule, sans qu'on ait à raisonner le sens. 0 dans la note validée : le cas de contrôle est joué avec dy = 0 |
| | `n` | 3 | nombre d'ancrages sur L, répartis à l'entraxe L/n, le premier à L/(2n) du bord (convention de dessin et de calcul) |
| | `d` (mm) | 16 | diamètre de l'ancrage ; trou d0 = d + 2 (section nette en B, pression diamétrale) |
| 4 Hypothèses (rubrique secondaire, repliée) | `mode` | `"historique"` | « historique » ou « equilibre » (sans effet en B : toujours équilibre, l'écran le dit) |
| | `jeu_ancrage` (mm) | 10 | mode historique seulement : le `C76` du classeur (1 cm) — bras de la traction d'ancrage Y − jeu_ancrage |
| | `yc` (mm) | **0** **[à confirmer]** | mode équilibre : position de la résultante de compression sur le mur, comptée depuis la face extérieure de l'aile horizontale en A (0 = l'arête, ce que trouve le maillage sur un support raide ; e/2 = 7,5 mm redonnerait l'équilibre P1, proche du classeur) ; en B, comptée depuis le bout libre (0 = le bout libre, confirmé par le maillage) |
| | `uV` (mm) | e/2 (vide = auto) | mode équilibre : ligne d'action du cisaillement d'ancrage, depuis le nu du mur (e/2 = l'axe de l'aile verticale) |

Relecture d'une note : tout passe par `normaliser` ; hors domaine → refus avec message (jamais une valeur ramenée en
silence). Refus de domaine (analyse § 2.2, § 7 : « aucun contrôle de domaine » dans le classeur) :
- la charge doit tomber sur la partie droite de l'aile horizontale : e + r < X′ ≤ larg (sinon : « la charge tombe dans
  l'angle » / « au-delà de l'aile ») ;
- l'ancrage doit être dans la partie droite de l'aile verticale, trou compris : en A, Y′ − d0/2 ≥ e + r et Y + d0/2 ≤ haut ;
  en B, l'axe à y_a = haut − Y au-dessus du bout libre avec y_a − d0/2 ≥ 0 et Y − d0/2 ≥ e + r ;
- t < A et t < B (une cornière), r ≥ 0, L > 0, n ≥ 1, R ≥ 0, coef ≥ 1, dx ≥ 0, dy ≥ 0, 0 ≤ yc < bras.

## 3. Le calcul

### 3.0 Les jeux : trois positions, et l'enveloppe (décision du 10/11, sur l'idée de l'ingénieur)
Les jeux ne s'appliquent pas « dans le sens défavorable » décidé à l'avance : le moteur calcule la cornière pour les
TROIS positions de la charge (X − dx, X, X + dx) et les TROIS positions de l'ancrage (Y − dy, Y, Y + dy), soit neuf
combinaisons, et chaque grandeur vérifiée — chaque moment (aux sections et en tout point des diagrammes), la traction
d'ancrage, le cisaillement, la compression du mur, la section nette, la largeur efficace — garde la valeur la plus
défavorable des neuf, avec la combinaison qui la donne (« charge à X + 20, ancrage à Y − 10 »). Les diagrammes montrent
les trois courbes de moment (une par position de la charge, les extrêmes en trait fin) et l'ENVELOPPE en gras ; la
tolérance d'ancrage se lit en bande. Trois réactions, trois diagrammes, on garde le pire : c'est ce que l'ingénieur a
décrit. Propriétés attendues (et testées) : avec dx = dy = 0, une seule combinaison, le classeur exactement ; aucune
grandeur ne baisse quand dx ou dy augmente ; avec dx = 20 et dy = 0 l'enveloppe redonne le classeur à Xj = 20
(112,43 %) ; avec dy = 20, le classeur à Yj = +20 pour les sections (95,38 %). En mode historique, les formules de
`P8` sont évaluées pour chaque combinaison (Xj = −dx, 0, +dx ; Yj = −dy, 0, +dy) ; les ancrages du classeur ne lisent
pas Yj (ils ont leur propre `C76`, § 3.2) : l'enveloppe ne les change pas.

### 3.1 Géométrie commune
e = t ; r = congé ; larg = aile horizontale ; haut = aile verticale ; X′ = X + dx ; Xe = X′ − r − e ; Xe+r = X′ − e ;
W(t) = L·t²/6 ; A(t) = L·t ; épaisseur dans le congé t(s) = e + r − √(r² − (e + r − s)²) pour e ≤ s ≤ e + r (s =
distance au dos de l'autre aile), t = e au-delà ; sous s = e : le bloc d'angle, hors théorie des poutres (grisé).
Sections repères : S1 aile horizontale au pied du congé (u = e + r, t = e) ; S2 aile horizontale au nu intérieur de
l'aile verticale (u = e, t = e + r) ; S3 aile verticale au pied du congé (t = e) ; S4 aile verticale au niveau de la face
intérieure de l'aile horizontale (t = e + r).

### 3.2 Mode historique (A) — `P8` mot pour mot
M1 = R·(Xe + dx)… **non** : attention, dans `P8` le jeu Xj est AJOUTÉ aux bras : M1 = R·(Xe₀ + Xj) avec Xe₀ = X − r − e,
soit R·(X′ − r − e) ; M2 = R·(X′ − e) ; Mmax = R·X′ ; YH = Y − e/2 ; Ye = Y − e − r ; Ye+r = Y − e ;
ρ₃ = (Ye + dy)/(YH + dy) ; ρ₄ = (Ye+r + dy)/(YH + dy) ; M3 = ρ₃·Mmax ; M4 = ρ₄·Mmax ; H_hist = Mmax/(YH + dy) ;
σᵢ = Mᵢ/Wᵢ ; τᵢ = R/(L·tᵢ) (le classeur, même dans l'aile verticale où c'est en réalité un effort normal) ;
σ_éq,ᵢ = √(σᵢ² + 3τᵢ²) ; tauxᵢ = σ_éq,ᵢ/σ_adm ; taux τᵢ/τ_adm aussi (`I34`…) ; taux max = max des quatre.
Ancrages : N_ELS = Mmax/((Y − jeu_ancrage)·n) ; V_ELS = R/n ; N_ELU, V_ELU = × R_ELU/R ; pression diamétrale
V_ELS/(d·e) et arrachement V_ELS/(2·(haut − Y)·e) : en INFORMATION, sans limite (le classeur n'en a pas). *L'arrachement
en configuration A seulement : en B l'effort du boulon sur l'aile est dirigé vers l'angle, où la matière continue dans
l'autre aile — sans objet (relecture de la mécanique, 10/11/2026).*
Le cas de contrôle (dx = 0, dy = 0, jeu_ancrage = 10, R_ELU = 68,9) rend M1…M4 et 88,8621 % à 1e-9 près, et
N_ELS = V_ELS = 14,2533 kN, N_ELU = 22,9667 kN. Diagrammes du mode : M(u) = R·(X′ − u) ; M(y) = H_hist·(Y′ − y).

### 3.3 Mode équilibre, configuration A (analyse § 1.2, `synthese/s_commun.corps_libre_A`)
Pour une combinaison (X′ = position de la charge, Y′ = position de l'ancrage) : H = R·(X′ − u_V)/(Y′ − y_c). Aile
horizontale (e ≤ u ≤ X′) : M(u) = R·(X′ − u), V = R, N = 0. Aile verticale (e ≤ y < Y′) : M(y) = H·(Y′ − y) −
R·(e/2 − u_V), N = +R (traction), V = H ; au-dessus de l'ancrage : 0. Contraintes : σ = M/W + N/A (fibre côté congé, N
ajouté quand il tend cette fibre), τ = V/A, σ_éq = √(σ² + 3τ²). Vérifications : S1, S2, S3, S4 (repères) + **maximum
le long de t(s) dans chaque aile** (le pas d'exploration ≤ 0,1 mm dans le congé ; la position et la valeur du maximum
sont rendues ; chaque maximum LOCAL de cette lecture — le meilleur point et les trois plus hauts — est affiné par section
dorée, jamais moins que le meilleur point lu : une aile à deux bosses, le sommet du congé et un coude des efforts, garde
le plus haut ; borne mesurée 10⁻¹² contre une lecture dense, lot DH du 16/12/2026, `docs/acier/CORNIERE_MOTEUR.md`). Ancrages : N_ELS = H/n ; V_ELS = R/n ; ELU × R_ELU/R ; compression du mur C = H (information,
« résultante à y_c »). Puis l'enveloppe des neuf combinaisons (§ 3.0) — elle retrouve d'elle-même que l'ancrage haut
charge les sections et l'ancrage bas la traction.

### 3.4 Mode équilibre, configuration B (analyse § 6.1, `synthese/s04_retournee.py`)
y compté depuis le bout libre de l'aile verticale ; y_a = haut − Y′ (axe de l'ancrage, Y′ la position de la
combinaison) ; contact à c = yc (0 = bout libre). H = R·(X′ − u_V)/(y_a − c). Aile horizontale : comme en A (face du
congé comprimée). Aile verticale : entre l'ancrage et l'angle (y_a ≤ y ≤ haut − e), M = R·(X′ − u_V) constant, N = −R,
V = 0 ; entre le contact et l'ancrage (c ≤ y < y_a), M = H·(y − c), V = H, N = 0. S3 et S4 sont dans la zone de moment
constant (sinon refus : l'ancrage est dans le congé). Contraintes : σ = |M|/W + |N|/A, τ = V/A, σ_éq. **Section nette**
au droit de l'ancrage : W_net = (L − n·d0)·e²/6, A_net = (L − n·d0)·e, M = R·(X′ − u_V), N = R → vérification « nette ».
**Pression sur le support** au bout libre : C = H, soit C/L en N/mm, en information avec un avertissement (le
support n'est pas connu du module). Ancrages : N_ELS = H/n, V_ELS = R/n, ELU × R_ELU/R. Puis l'enveloppe (§ 3.0 : ici
l'ancrage bas charge la traction ; le moment constant R·(X′ − u_V) ne dépend que de la charge). Cas de contrôle retourné
(L120×120×15, R = 42,76, X = 75, Y = 85, dx = 0) : H = 82,47 kN, M3 = M4 = 2,886 kN·m, taux S3 = 112,42 % (σ = M/W + R/A
= 256,56 + 9,50 = 266,06 N/mm²), section nette (3 trous Ø18) 137,1 % ; Y = 45 : H = 38,48 kN.

### 3.5 Verdict, avertissements
- `taux_max` = max des vérifications du mode (sections repères, maxima du congé, section nette en B) ; `statut`
  ok/nok ; `gouvernant` (clé, nom, aile, position). Les taux τ/τ_adm sont des lignes du détail, pas du verdict (comme
  le classeur, dont le taux max est MAX(I37, I47, I57, I67)).
- Avertissements, toujours : « Chevilles non vérifiées : efforts N et V par ancrage fournis pour Hilti PROFIS, ELS et
  ELU séparés » ; « Pic de contrainte au congé non vérifié (contrainte de pointe ≈ 1,3 × la contrainte de poutre :
  statique seulement, à considérer en fatigue) » ; « Effet de levier non couvert si les chevilles sont très raides
  (> ≈ 250 kN/mm) ». Configuration B : « Pression du bout libre sur le support à vérifier ». Mode historique : la garde
  du § 1 (équilibre P1 plus sévère). Charge dans le congé de l'aile horizontale ou ancrage dans celui de l'aile verticale :
  REFUS (pas un avertissement).
- Les lignes « information » (pression diamétrale, arrachement, pression sur le support, taux de l'autre mode)
  n'entrent pas dans le verdict et ne portent pas de taux coloré (comme « hors verdict » du pied de poteau).

## 4. L'écran (établi compact, le modèle de la poutre)
- Gauche : la ligne de l'élément (nom, liste, copier, supprimer — `etabli_compact.arbre(…, compact=True)`), puis les
  rubriques 1 Cornière, 2 Charge, 3 Ancrage, 4 Hypothèses (secondaire). Données condensées (`commun.ligne2`), ⓘ.
  La configuration A/B en segments avec deux pictogrammes (l'aile en bas / en haut).
- Centre, les VUES (`acier/corniere/schemas.py`, partagées avec la note ; `api_web/dessin_corniere.py` ne fait que les
  poser). **Règle de l'ingénieur (10/11) : pas de schéma pour le schéma — chaque vue porte une information que les
  autres n'ont pas, et elle est faite comme un dessin de bureau.** La vue « section seule » prévue au départ est
  SUPPRIMÉE : la coupe montre déjà la cornière à l'échelle avec e, r, larg et haut, et la fiche du catalogue (données)
  donne r2, l'aire et la masse. Quatre vues :
  1. **Coupe** — LE dessin, le schéma statique coté (figure a de l'analyse) : mur hachuré, cornière à l'échelle (congé,
     bouts), la charge R à X en trait plein et ses deux positions extrêmes X ± dx en tirets, l'ancrage (axe, Ø, écrou)
     et ses deux positions Y ± dy en tirets fins, la résultante de compression (pivot y_c en A, bout libre en B), les
     bras de levier du mode (Xe, Xe+r, Ye, Ye+r, YH en historique ; X′ − u_V, Y′ − y_c en équilibre), les sections 1 à
     4 (orange, numérotées, pastille au bout du trait), les cotes larg, haut, e, r, X, Y, les valeurs R, H, C. A et B.
     Chaque pièce cliquable (`data-sel`) sous la clé de sa donnée (X, dx, Y, dy, R, profil…).
  2. **Moments** — les deux ailes développées (l'horizontale, l'angle, la verticale ; figure b) : les TROIS courbes de
     moment (une par position de la charge, les extrêmes en trait fin, la nominale en trait moyen) et l'ENVELOPPE en
     gras ; la tolérance d'ancrage en bande grisée sur l'aile verticale ; N et V en étiquettes par tronçon ; sections
     1 à 4 repérées avec la valeur de l'enveloppe ; congés et bloc d'angle grisés. Hors échelle (`echelle: False`).
  3. **Contraintes** — le long des mêmes ailes : la bande d'épaisseur t(s) (le congé), σ_éq de l'enveloppe et le TAUX
     avec la ligne des 100 %, le maximum marqué avec sa position (il n'est pas à la section : c'est ce que cette vue
     montre et que la précédente ne peut pas montrer), les sections repérées. Hors échelle.
  4. **Élévation** — la tranche L vue de face : la cornière, les n ancrages à l'entraxe L/n avec N et V ELS de
     l'enveloppe, la charge de largeur a (ou L) et sa diffusion à 45° jusqu'à la section 1 (le trapèze qui donne
     L_eff) : c'est la seule vue qui montre d'où viennent R/n et L_eff.
- Droite : verdict (taux max, section gouvernante, mode et configuration), bloc « Sections » (S1 à S4 + maxima +
  nette, deux lignes par vérification, colorées, chacune avec la combinaison de jeux qui la gouverne), bloc
  « Ancrages » (N, V ELS et ELU par ancrage et la combinaison qui gouverne, positions ; pression diamétrale,
  arrachement, pression sur le support en information), bloc « Comparaison » (l'autre mode, information), hypothèses,
  avertissements, masse. Fenêtres de calcul : « symbole = expression = valeurs = résultat », chaque ligne
  réévaluée par le test ; en mode historique, la cellule du classeur entre parenthèses (« M3 = ρ₃ · Mmax (C57) »).
- Sélecteur de cornières (ligne « Cornière » du résultat) : les 233 cornières du catalogue triées par masse, chacune
  calculée avec les charges de la cornière ouverte, ✓ la retenue, ★ la plus légère qui tient ET où la charge et
  l'ancrage sont dans le domaine ; une cornière hors domaine est grise avec sa raison.
- Téléphone : onglets Données · Dessin · Résultat (D6).

## 5. La note PDF (`acier/corniere/note.py`, kit `ndc_pdf`, A4 paysage, comme le garde-corps)
Une note = la page de garde du site (nom, chantier, indice, date — `infos` du site, comme les six autres modules) puis,
par cornière, DEUX pages : page 1 CALCUL — bandeau (statut, η max, section gouvernante, configuration, mode) ;
colonne 1 : identification et hypothèses (méthode aux contraintes admissibles, coef affiché, σ_adm, τ_adm, pivot,
frottement nul, configuration), charges ELS et ELU, la COUPE cotée peinte depuis `schemas` ; colonnes 2 et 3 :
1 géométrie et bras de levier (formules développées), 2 efforts (H, Mmax, M1…M4 ou M(s), avec la combinaison de jeux
qui gouverne), 3 vérification des sections (σ, τ, σ_éq, taux à droite, le maximum du congé, la section nette en B),
4 ancrages (N et V par ancrage, ELS et ELU, la position de chaque ancrage, les informations), récapitulatif des taux
(barres), conclusion. Page 2 DÉTAILS — les vues MOMENTS et CONTRAINTES (les trois positions et l'enveloppe),
l'ÉLÉVATION, les textes de méthode (historique ou équilibre, A ou B — ce qui change quand on retourne la cornière ;
les jeux et l'enveloppe), les limites (chevilles non vérifiées, effet de levier, pic au congé, support), références,
cartouche. Le nom du fichier : « Note de calcul - <nom de la note>.pdf ». Chaque chiffre de la note est celui de l'écran
(test de parité par pdftotext), chaque formule réévaluée.

## 6. Les notes d'avant (version 1, modèle lame)
Une note du module d'avant (clés V, e, s, gamma_ELU, sig_lim_*…) se rouvre : le nom, la cornière (catalogue ou A, B, t)
sont gardés, le reste prend les défauts ci-dessus, et un AVIS le dit à l'ouverture (« note d'avant le 10/11/2026, modèle
lame : charges et ancrage à ressaisir, les anciens chiffres ne sont plus calculés »). Rien n'est refusé ; rien n'est
converti en silence.

## 7. Le gel et les tests
- `tests/reference_refonte/corniere.json` est REGELÉ (`--geler --accepter="Refonte du module Cornières sur la méthode du
  classeur de l'ingénieur (décision du 07/11, demande du 10/11) : l'ancien modèle lame disparaît"`), dans un commit
  distinct ; 239 contrôles toujours. *Regelé une seconde fois le 10/11/2026 par la relecture de l'écran (`--geler
  corniere`, sans `--accepter` : la garde n'a vu aucun écart de calcul), dans un commit distinct : trois LIBELLÉS de
  l'écran changent — l'état de l'en-tête du bloc Ancrages (« chevilles non vérifiées », l'ancien effaçait le titre du
  bloc), le nom de la ligne du bloc Comparaison (« Mode historique (P8) », l'ancien était coupé à l'ellipse) et le titre
  du bloc, « Comparaison » (le mot de ce document, § 4) ; aucun nombre, aucun message, aucun état ne bouge
  (`CORNIERE_MOTEUR.md` § 11). Regelé une troisième fois le même jour, après la relecture de la mécanique (`--geler
  --accepter="Textes du moteur à la virgule, pas d'arrachement vers le bord en B" corniere`, commit distinct) : les
  TEXTES du moteur changent (« 236,7 N/mm² » au lieu de « 236.7 »), la ligne d'information « Arrachement » disparaît
  des états B et l'hypothèse de B le dit ; aucun taux, aucun effort ne bouge (`CORNIERE_MOTEUR.md` § 13).
  Regelé une quatrième fois par la révision § 9 (`--geler --accepter="Révision § 9 : jeux par défaut 10/5, état limite
  ELS/ELU, ancrages, support" corniere`, commit distinct du module de l'écran) : les CALCULS changent cette fois — les
  jeux par défaut passent à dx = 10, dy = 5 (§ 9.4 : la cornière neuve rend 84,2 % au lieu de 95,8 %, « charge à X + 10,
  ancrage à Y + 5 »), l'état porte les nouvelles clés (`etat_limite`, `entraxe`, `type_ancrage`, `profondeur`,
  `rondelles`, `support`, `support_haut`, `support_bas`), l'écran gagne les segments de l'état limite, du type, des
  rondelles et du support, le volet « Détails », les positions e₁ · s · z, et cinq cas de plus (ELU R = 60 kN ; A sur
  poutre 160/120 ; B sur poutre ; entraxe 80 avec boulons traversants et deux rondelles ; entraxe 30 refusé) — dix-huit
  cas ; le cas « chargée près de 100 % » passe de R = 36 kN (98,5 % avec les jeux 20/10) à R = 40 kN (96,2 % avec 10/5),
  la photo le note (« cas retiré », un cas neuf à sa place). Le cas de contrôle du classeur (dx = dy = 0) ne bouge pas :
  88,86 % (`CORNIERE_MOTEUR.md` § 11, révision § 9).*
- `tests/test_corniere_moteur.py` est RÉÉCRIT : le cas de contrôle (M1…M4, 88,8621 %, ancrages) à 1e-9 ; les 93 formules
  de `P8` (annexe A de l'analyse) recalculées telles qu'elles sont écrites sur ≥ 200 saisies tirées au sort (dx, dy,
  jeu_ancrage, L, X, Y, R, R_ELU, e, r, f_y, coef) face au mode historique — avec dx = dy = 0 d'abord (une seule
  combinaison : P8 exactement), puis avec des jeux (l'enveloppe = P8 évalué à Xj = +dx, Yj = +dy pour les sections) ;
  l'ENVELOPPE : aucune grandeur ne baisse quand dx ou dy croît (balayage), la combinaison gouvernante est rendue et
  juste (l'ancrage haut pour S3 en A, l'ancrage bas pour la traction, en B l'ancrage bas), les trois courbes de moment
  des diagrammes sont celles des trois positions et l'enveloppe est leur maximum point par point ; la configuration B sur le cas de contrôle
  retourné (82,47 kN ; 2,886 kN·m ; 112,42 % ; nette 137,1 %) et sur Y = 45 (38,48 kN) ; l'équilibre P0 et P1 sur le cas
  de contrôle (76,91 %, 83,96 %) ; les effets des jeux (tableau § 2.2 de l'analyse : dx = 20 → 112,43 %, dy = 20 →
  95,38 %, jeu_ancrage = 20 → 16,446 kN) ; la garde (ancrage bas → avertissement) ; les ailes inégales (tableau § 6.2 :
  L150×100×12 r = 12, 150 horizontal → taux 1 128,3 %, taux 3 131,1 %, traction 58,31 kN ; 100 horizontal → 157,4 %,
  30,54 kN) ; le maximum dans le congé (cas de contrôle : S1 +2,11 % à 1,98 mm du pied, S3 +1,45 % à 1,66 mm) ; les
  refus de domaine ; la pureté (bibliothèque standard + numpy du catalogue, sous 3.12 et 3.13) ; des mutations (une par
  formule clé : ρ₃ sans dy, pivot, N en B, section nette sans trous, L_eff, dx oublié…).
- `tests/test_api_web_corniere.py` réécrit (ce que le site affiche = ce que le moteur calcule, les deux configurations,
  les deux modes, le sélecteur, la relecture d'une note v1, les refus) ; `tests/test_note_corniere.py` (parité écran ↔
  PDF, conditions du navigateur, mutations) ; le contrat commun `test_api_web_modules.py` ; `verifier_site.js` :
  `module:corniere`, `formats:corniere`, `note_pdf` (NOTES_RELEVE["corniere"] : une note riche à deux cornières, A et B).

## 8. Ce qui reste ouvert pour l'ingénieur (repris dans SUITE_DU_CHANTIER)
Les dix questions 8.6 de l'analyse ; les quatre **[à confirmer]** ci-dessus (dx = 20 mm et dy = 10 mm par défaut —
*révisé § 9.4 : dx = 10, dy = 5, annoté le 28/11/2026* —, dans les deux sens avec l'enveloppe ; R_ELU = 1,5·R par défaut ; y_c = 0 en mode équilibre) ; la cornière longue (étape 4) ;
le maillage de contrôle (option, pas dans ce lot) ; les cornières PRS (architecture seulement).

*Révision du 10/11/2026 (après le lancement, à la demande de l'ingénieur) : les jeux passent de « appliqués dans le sens
défavorable » à « trois positions et enveloppe » (§ 3.0) — sur son idée ; dy prend 10 mm par défaut ; la vue « section
seule » est supprimée et les diagrammes deviennent deux vues, Moments et Contraintes, qui montrent les trois positions
(§ 4). Le premier lancement a été arrêté avant tout code.*

## 9. Révision du 10/11/2026 (soir) — « mise à jour complète en une seule intervention » (demande de l'ingénieur)

Ce que l'ingénieur demande, pris tel quel sauf où une raison technique est dite ; aucune autre fonction. Les numéros
sont les siens.

**9.4 · Jeux par défaut** : dx = **10 mm** (au lieu de 20), dy = **5 mm** (au lieu de 10) ; la mécanique de l'enveloppe
(§ 3.0) ne change pas. Le cas de contrôle (dx = dy = 0) non plus.

**9.5 · État limite, champ `etat_limite` (« ELS » par défaut, « ELU »)**, rubrique Hypothèses, en tête :
- ELS, la méthode actuelle : R est la réaction ELS ; σ_lim = f_y/coef, τ_lim = σ_lim/√3 ; σ_éq = √(σ² + 3τ²) ≤ σ_lim ;
  R_ELU (vide = 1,5·R) sert aux efforts d'ancrage ELU pour Hilti.
- ELU : l'ingénieur saisit **R à l'ELU directement** ; σ_éq ≤ f_y/γ_M0, τ ≤ f_y/(√3·γ_M0) avec **γ_M0 = 1,0** (NBN EN
  1993-1-1 ANB) — le critère élastique de l'EN 1993-1-1 § 6.2.1(5) ; le coefficient 1,50 de l'ELS ne s'applique pas
  (les champs `coef` et `R_ELU` sont sans effet, l'écran les masque) ; les ancrages rendent N_ELU = H/n et V_ELU = R/n,
  pas d'ELS (rien n'est inventé). La nuance choisie donne f_y : la valeur nominale est saisie (`normes.NUANCES`), le
  calcul prend la f_y de l'épaisseur e (table unique `acier/materiaux.py`, option a de l'ANB:2018 3.2.1(1), tableaux
  3.3 ANB et 3.4 ANB).
- Dans la sortie du moteur, les clés `sigma_adm`/`tau_adm` restent le nom des LIMITES (écran, note, dessins les lisent),
  `materiau` dit `etat_limite`, `gamma_M0`, `symbole_sigma` (« σ_adm » ou « f_y/γ_M0 ») et `symbole_tau`.
  Formules nommées en plus : `sigma_lim_ELU` f_y/γ_M0, `tau_lim_ELU` f_y/(√3·γ_M0), `N_ELU_direct` H/n, `V_ELU_direct` R/n.
  Invariant (test) : le taux d'un calcul ELS sous R vaut celui du calcul ELU sous coef·R.

**9.2 · Boulons et ancrages** (dessin, note et répartition ; les chevilles restent non vérifiées, Hilti) :
- `entraxe` (mm, vide = L/n) : positions centrées sur L, z_i = L/2 + (i − (n − 1)/2)·s ; distance au bout
  e₁ = (L − (n − 1)·s)/2. REFUS normatifs (EN 1993-1-8 Tableau 3.3, trous dans une pièce d'acier) : s ≥ 2,2·d0 et
  e₁ ≥ 1,2·d0 — aussi pour l'entraxe automatique. *Révisé le 28/11/2026 (§ 10) : s ≥ 2,4·d0 — la file des ancrages est
  perpendiculaire à l'effort V, c'est un p₂, pas un p₁.*
- `type_ancrage` : « mecanique » (cheville mécanique, par défaut), « chimique » (tige filetée scellée), « traversant »
  (boulon traversant : écrou et rondelle sur l'autre face du support) ; `profondeur` (mm, 100 par défaut) : h_ef de la
  cheville, ou l'épaisseur traversée du boulon traversant ; `rondelles` : 0, **1** (une rondelle ISO 7089 sous l'écrou,
  par défaut) ou 2 (une rondelle LARGE ISO 7093-1 contre l'aile — le trou peut être oblong pour le jeu dy — et une
  rondelle ISO 7089 sous l'écrou). Dimensions par la table `entree.RONDELLES` (d → diamètre extérieur, épaisseur).
  Les positions z_i, e₁ et s sont cotées sur l'élévation ; la profondeur, les rondelles et l'écrou sur la coupe.

**9.3 · Support** : `support` = « voile » (par défaut, le mur sans limite, rompu) ou « poutre » ; pour la poutre,
`support_haut` et `support_bas` (mm, 150 et 150 par défaut) : l'étendue de la poutre AU-DESSUS et AU-DESSOUS de la face
extérieure de l'aile horizontale (le repère y = 0 du § 2), comptée vers le haut et vers le bas dans le monde réel
(configuration A : la cornière monte de 0 à haut ; B : elle descend de 0 à −haut). Refus : hauteur haut + bas > 0 ;
chaque trou d'ancrage (Y ± dy ± d0/2) dans la poutre ; en B le contact du bout libre (haut − c) sur la poutre. *Révisé le
28/11/2026 (§ 10) : en A le talon sur la poutre, étendue au-dessous ≥ 0.*
Informations (hors verdict, pour Hilti) : la distance de l'axe d'ancrage le plus proche au bord supérieur et au bord
inférieur de la poutre. Dessin : le support avec ses deux limites cotées, des COUPURES quand il dépasse 1,5 fois la
cornière dans une direction ; la profondeur d'ancrage dans le support ; le plan de principe est la coupe cotée.

**9.1 · Page 2 de la note, trois colonnes graphiques** — le texte réduit à une légende d'une ligne par colonne, les
limites en trois lignes au plus, les références, le cartouche :
- gauche, **Largeur efficace et élévation** : la scène `elevation` (tranche L, les n ancrages à leurs positions z_i,
  e₁ et s cotés, la charge de largeur a et sa diffusion à 45°, L_eff), coupures si L ≫ la cornière ;
- centre, **Moments sur la cornière** : la scène `moments` REFAITE — la cornière dessinée (les deux ailes, le congé,
  l'axe des ancrages), le diagramme de moment de chaque aile porté PERPENDICULAIREMENT à l'aile (horizontale : vers le
  bas en A, vers le haut en B — du côté de la face tendue ; verticale : côté mur), les trois courbes (une par position
  de la charge, les extrêmes en trait fin, la nominale en trait moyen) et l'ENVELOPPE en gras, la zone sous l'enveloppe
  remplie légèrement, l'axe M = 0 tracé et nommé sur chaque aile, les sections 1 à 4 avec les valeurs de l'enveloppe,
  Mmax — le principe du classeur de l'ingénieur ;
- droite, **Contraintes de von Mises, maillage** : la scène `contraintes` REFAITE — la cornière maillée (chaque aile :
  ~48 pas en s, 9 niveaux ζ dans l'épaisseur, le congé suit t(s)), chaque maille colorée par le TAUX de l'enveloppe
  `res["maillage"]` (§ 9.6), le bloc d'angle (s < e) hachuré gris « hors modèle de poutre », le maximum ◉ avec sa
  valeur et sa position, les sections 1 à 4, l'axe des ancrages, la barre de couleur ; légende : « contraintes de
  poutre σ = M·ζ/W + N/A, τ = V/A uniforme (comme le classeur), enveloppe des positions — pas un calcul par éléments
  finis » ; pas de déformée (aucune condition d'appui justifiée dans ce modèle).
  Dégradé : taux 0 → 100 % vert progressif (#E8F5E9 → #1B5E20) ; 100 → 105 % orange progressif (#FFB74D → #E65100) ;
  > 105 % rouge #C62828 — *révisé le soir même, § 9.8 : échelle bleu → orange, coin maillé, barre en N/mm² et en %, les
  courbes de l'aile verticale par position de l'ancrage, le remplissage jusqu'à Mmax ; puis § 9.9 : barre arrêtée au
  maximum du maillage, repères hors du dessin, maillage 96 × 12, et la DÉFORMÉE élastique dessinée (le « pas de
  déformée » ci-dessus est levé, le modèle et ses limites sont écrits là).*
Les vues de l'ÉCRAN sont les mêmes scènes (cohérence écran ↔ note) : Coupe, Moments, Contraintes, Élévation.

**9.6 · Le champ de contraintes, dans le moteur (R3)** : `res["maillage"] = {"horizontale": <champ>, "verticale":
<champ>}` (None quand `diagrammes=False`) ; `<champ> = {"aile", "s": [s…] (du nu e à la fin ; le congé en 12 pas, la
partie droite en 36), "t": [t(s)…], "zeta": [−1, −0,75 … +1] (−1 = face extérieure, +1 = face du congé), "taux":
[[taux(s, ζ) par ζ] par s], "sigma_eq": idem (N/mm²), "max": {"s", "zeta", "taux", "sigma_eq"}}`. Pour chaque
combinaison k : σ_x = (M_k/W)·ζ + N_k/A (M signé, > 0 = face du congé tendue), τ = |V_k|/A uniforme, σ_vm,k = √(σ_x² +
3τ²) ; la maille garde max_k. Aucun mélange de positions. Propriété (test) : max_ζ σ_vm = |M|/W + |N|/A à tout s — le
maximum du maillage retrouve les vérifications S1 à S4 et les maxima du congé.

**9.6 · Page 1** : le bloc Hypothèses en lignes « libellé · valeur » courtes (≤ 10 lignes) ; le bloc « Charge et
ancrage » en lignes séparées « grandeur : valeur unité » (R et son état limite, L, X ± dx, a ; n × Ø d, type,
profondeur, rondelles, Y ± dy, entraxe, support) ; colonnes 2 et 3 inchangées.

**9.7 · Écran, colonne de gauche** : catalogue → le profil choisi et un volet DÉPLIABLE « Détails » (ailes, épaisseur,
congés, masse, aire), replié par défaut ; saisie libre → A, B, t, r affichés directement ; les choix des ailes, de la
pose et les rubriques Charge, Ancrage, Hypothèses gardés — Ancrage reçoit entraxe, type, profondeur, rondelles et le
support ; Hypothèses reçoit l'état limite en tête (coef en ELS seulement).

**Hors demande, donc non fait** : dimensionnement automatique (le choix reste manuel ; le sélecteur existant n'est
qu'une liste), autres modules. La déformée, non faite ici, l'a été ensuite sur demande expresse (§ 9.9).

**9.8 · Révision du 10/11 au soir, devant les captures des scènes (remarques de l'ingénieur)** — quatre retouches qui
MODIFIENT § 9.1 et § 9.6 ci-dessus :
- *Moments* : les trois courbes de l'aile verticale sont désormais celles des trois positions de l'ANCRAGE (Y − dy, Y,
  Y + dy ; chacune l'enveloppe des trois positions de la charge, le gouvernant nommé) — « 85 ± 5, il faut trois
  zéros » : le zéro de l'aile verticale est à l'ancrage, celui de l'aile horizontale à la charge, chaque aile montre le
  jeu qui déplace SON zéro ; ce n'était pas une erreur de calcul (l'enveloppe couvrait les neuf combinaisons) mais une
  représentation incomplète. Le remplissage de l'enveloppe va JUSQU'AU BOUT du prolongement (Mmax au nu du support,
  le pivot pour l'aile verticale) sur les deux ailes, et Mmax est écrit en bas ET à gauche (M angle en B).
- *Contraintes* : la barre de couleur est graduée des DEUX côtés — σéq en N/mm² à gauche (0, la moitié, la LIMITE
  σadm ou fy/γM0 écrite à 100 %, 105 %), le taux en % à droite ; l'échelle de couleurs n'est plus le vert progressif
  (« ça ne rend pas bien ») mais une vraie échelle de calcul : bleu #2563EB (0) → cyan #06B6D4 (25 %) → vert #22C55E
  (50 %) → jaune #FACC15 (75 %) → orange #F97316 (100 %), de 100 à 105 % l'orange vire au rouge-orangé #C2410C, au-delà
  rouge franc #DC2626 (les seuils 100 et 105 % de la demande initiale sont gardés). Le COIN (bloc d'angle) est maillé
  lui aussi : `res["maillage"]["coin"]` (9 × 9, § 9.6) = le plus grand des deux champs prolongés — la section au nu de
  l'aile horizontale (s = e, section 2, épaisseur e + r) et celle de l'aile verticale (section 4), chaque fibre du coin
  recevant la contrainte de la fibre de même distance à la face extérieure ; c'est une enveloppe, jamais moins que l'une
  ou l'autre aile, dite dans la mention (« coin : sections 2 et 4 prolongées · pas un calcul par éléments finis »).
- *Écran* : la désignation du catalogue n'est plus tapée mais choisie dans un MENU DÉROULANT des 233 cornières (deux
  familles, par dimensions croissantes) ; la liste calculée avec les charges (taux, ★) reste celle de la ligne
  « Cornière » du résultat.

**9.9 · Seconde révision du 10/11 au soir, devant les captures de § 9.8 (remarques de l'ingénieur)** — quatre
retouches de la scène `contraintes`, dont une qui ajoute un MODÈLE au moteur ; elles MODIFIENT § 9.1, § 9.6 et § 9.8 :
- *La barre de couleur s'arrête au maximum du maillage.* « Dans le maillage il n'y a pas de rouge, mais l'échelle met du
  rouge… si on dépasse de 102 %, l'échelle va de 0 à 102 % » : la barre va de 0 au plus grand taux du maillage (les
  deux ailes et le coin) et écrit cette valeur en haut (« 90,2 % », « 144,5 % ») ; 50, 100 et 105 % ne sont gradués que
  s'ils sont SOUS ce maximum et à plus de `ECART_GRADUATION` (7 % du maximum) de toute graduation déjà gardée — jamais
  deux chiffres superposés. L'ÉCHELLE DE COULEURS, elle, ne change pas (§ 9.8 : une couleur = un taux, partout) : la
  barre n'en montre que la partie atteinte. Le cas de contrôle monte au jaune (90,2 % · 213,4 N/mm²) ; la limite
  (236,7) ne s'écrit que si l'échelle l'atteint (B chargée : 0 → 144,5 %, « 236,7 » face à « 100 % », 105 % tu).
- *Rien ne traverse le dessin.* Les repères 1 à 4 restent écrits, mais HORS de la pièce : chaque pastille est reliée à
  la face extérieure (déformée) par un pointillé noir très léger — classe `sl` du kit : trait 0,45, tirets 1,2/1,8,
  couleur atténuée — qui s'ARRÊTE au contour ; plus aucun trait de section à travers la cornière ; l'axe de l'ancrage et
  ses positions ± dy en repères courts de part et d'autre de l'aile verticale (à l'ancrage la déformée est nulle).
- *Un maillage plus fin.* « Trop de carrés, les carrés plus petits » : `PAS_MAILLAGE` = (24, 72) — 96 pas en s par aile
  au lieu de 48 — et `ZETA` à TREIZE niveaux (−1, −5/6 … +1) au lieu de neuf ; le coin suit (13 × 13 nœuds, 144
  mailles) : 2 448 mailles par dessin au lieu de 832. Les coordonnées du SVG sont arrondies à 4 décimales (`_r4`) pour
  que le dessin reste à ≈ 300 ko ; rien ne se voit.
- *Le maillage est dessiné DÉFORMÉ* (« tu avais envoyé hier une photo avec le maillage déformé, je préfère »). § 9.1 et
  § 9.8 disaient « pas de déformée : aucune condition d'appui justifiée dans ce modèle » ; on en écrit une, et on dit ce
  qu'elle vaut. **Le modèle** (`maillage["deformee"]`, calculé par le moteur — R3) : la déformée ÉLASTIQUE de la
  combinaison gouvernante par la poutre qui porte déjà les contraintes — courbure κ(s) = −M(s)/(E·I(s)), E = 210 000
  N/mm² (`E_ACIER`), I = b·t(s)³/12 avec b la largeur du modèle de contraintes (L ou L_eff) et t(s) l'épaisseur vraie,
  congé compris ; M(s) le moment signé du moteur (> 0 = face du congé tendue) ; la flèche de chaque aile par double
  intégration (trapèzes sur les abscisses du maillage) depuis le nu de l'angle s = e ; le bloc d'angle (s < e) RIGIDE,
  qui tourne de θ et translate avec le pied de l'aile verticale, l'aile horizontale quittant l'angle avec la pente −θ.
  **Les appuis** sont ceux du schéma statique : l'aile verticale ne bouge pas à l'ANCRAGE (s = Y′ de la combinaison
  gouvernante) ni à l'APPUI du modèle — le pivot du classeur (e/2 en historique, y_c en équilibre) en A, le CONTACT du
  bout libre (s = haut − y_c) en B ; ces deux zéros fixent θ et la translation du bloc. u > 0 vers la face du congé.
  Cas de contrôle : u_max = 0,62 mm au bout de l'aile horizontale (vers le bas), θ = 2,9 mrad ; B chargée : 2,24 mm.
  **La scène** amplifie pour que le plus grand déplacement fasse `PART_DEFORMEE` × haut (10 %), translate le coin d'un
  bloc, garde le contour d'ORIGINE en tirets fins et écrit, en troisième mention, « déformée élastique · charge à X,
  ancrage à Y · u max = 0,62 mm · × 20 ». **Ce que ça vaut** : une déformée de POUTRE — la même approximation que les
  contraintes (Euler–Bernoulli : ni cisaillement, ni déformation locale sous l'écrou ou du support, ni plastification) —,
  à lire comme l'image de la flexion qui produit les couleurs, pas comme une flèche à comparer à un critère. Le moteur
  garde `u_max` et `theta` en vrais mm et rad ; aucun critère n'est posé dessus (hors demande). Preuve : la déformée est
  recalculée indépendamment dans `tests/test_corniere_moteur.py` (κ, intégration, appuis, θ, bloc, signe du bout en A et
  en B), les nœuds déformés dans `tests/test_corniere_schemas.py` ; mutations rejetées : courbure du signe de M, bloc qui
  ne tourne pas, pivot pris au talon, déformée non dessinée, barre jusqu'à 105 % quel que soit le maillage, repère de
  section à travers le dessin.

## 10. Révision du 28/11/2026 — l'audit indépendant (le détail, les chiffres et les choix restés ouverts : CORNIERE_MOTEUR § 15)

Ce qui CHANGE dans les décisions (révision datée, les paragraphes d'origine restent tels quels) :
- **§ 9.2, l'entraxe minimal** : s ≥ **2,4·d0** (et non 2,2·d0). Les ancrages forment une file le long de L ; l'effort
  qu'ils transmettent dans le plan de l'aile verticale, V = R/n, est vertical (N sort du plan) : l'entraxe est
  perpendiculaire à l'effort, c'est un p₂ du Tableau 3.3 de l'EN 1993-1-8, pas un p₁ (le site prend déjà 2,4·d0 pour p₂
  dans les assemblages). La distance au bout garde 1,2·d0 (même minimum pour e₁ et e₂ ; son nom « e₁ » n'est pas changé,
  question laissée au bureau). Une note enregistrée avec 2,2·d0 ≤ s < 2,4·d0 est désormais refusée à la relecture.
- **§ 9.3, le support poutre** : en configuration A, le TALON de la cornière — là où la compression du mur se pose —
  doit porter sur la poutre : étendue au-dessous ≥ 0, refus sinon (le cas symétrique de B était déjà refusé). Avant, un
  talon qui pendait jusqu'à 71 mm sous la poutre se calculait comme sur un voile.
- **§ 3.3, l'équilibre A** : sous le pivot (s < y_c, quand y_c > e), M = R·(X′ − e/2) constant, N = +R, V = 0 — la
  statique du corps libre ; le prolongement de H·(Y′ − s) y surestimait le moment (du côté sûr).
- **§ 3.5, les avertissements** : quatre signaux de plus, qui ne changent aucun chiffre — la cornière longue (rouge, seuil
  à confirmer), l'ancrage à moins de 1,2·d0 du bout libre en A, la rondelle qui ne porte pas à plat, R_ELU < R.
