# Barres en acier — Méthode ELS (NBN B 51-001) et Eurocode 3

*Ouvert le 14/11/2026. Ce document est la SPÉCIFICATION VÉRIFIÉE du chantier « barres acier » : il remplace le brief
reçu ce jour-là (rédigé en conversation à partir des classeurs du bureau), qu'il reprend, corrige et complète. Il est
tenu à jour lot par lot.*

*16/11/2026 : le brief version 11 change plusieurs points de ce document, dont quatre où le module en service n'est pas
conservatif. L'inventaire, les écarts et le plan sont dans `BARRES_ACIER_V11.md` ; ce document sera mis à jour lot par
lot à mesure des corrections.*

*16/11/2026, lot A (deuxième passe) : la méthode du bureau se NOMME « Méthode ELS (NBN B 51-001) » — à l'écran, dans
la note, dans ce document — et « ELS » seul là où la place manque ; sa clé interne reste « historique » (état, notes
enregistrées, `historique.py`, `test_barre_historique.py`). Les phrases que le lot A a rendues fausses (matériau, couple
(λ̄_LT,0 ; β), η, A_v,y, poids propre, âme) sont corrigées en place.*

*18/11/2026, lot C (revue finale, bloc C8) : ce document suit le **brief version 12** (16/11/2026) — méthode ELS = les
classeurs du bureau, deux gros lots B et C, puis la mise en ligne. Les paragraphes des blocs du lot C (§ 9.1 à 9.4) sont
relus ; la table des lots (§ 9) dit la preuve de chacun, un test ; la comparaison des deux méthodes sur tous les cas, les
listes restantes et l'avant/après des notes enregistrées sont dans `docs/validation/barres_revue_finale_2026-11-18.md`.*

**Demande du propriétaire (14/11/2026).** Vérifier un profilé métallique — poutre, poteau, poutre-poteau — avec ses
instabilités (flambement, déversement, voilement local, raidisseurs), par DEUX méthodes calculées ensemble : la méthode
ELS du bureau (ancienne norme belge NBN B 51-001, contraintes admissibles, charges de service) et l'Eurocode 3
(NBN EN 1993-1-1 et 1993-1-5, annexes belges). À l'impression : l'une, l'autre ou les deux. Dans le module existant
« Choix de profilé ». « Quand mon supérieur lit, il retrouve sa méthode. » Écran simple, messages courts, raidisseurs et
appuis ajoutables.

## 1. Les sources, et ce qui n'est PAS dans le dépôt

| Source | Ce que c'est | Où |
|---|---|---|
| Six classeurs « Flambement » du bureau | quatre récents de même gabarit (HEB 200, HEA 120, CHS 168,3, tube Ø610) et deux anciens (FLAMBECBD, FLAMBEBAD) | reçus en conversation — **pas dans le dépôt** |
| Documentation théorique du bureau | 26 pages numérisées : « 4. Instabilité élastique » (compression simple, flexion composée plane, déversement, flexion composée déviée, exemples) ; citée ici « doc p. X » | reçue en conversation — **pas dans le dépôt** |
| Brief du 14/11/2026 | le cahier des charges d'origine | reçu en conversation ; ce document le remplace |
| EN 1993-1-1, EN 1993-1-5, ANB belges | les textes | **absents** : voir § 8 |

**Pourquoi pas dans le dépôt** : ce dépôt est PUBLIC. Les classeurs et la documentation sont des documents du bureau
(et un cours annoté) ; les normes sont sous droits. Ce document garde ce qu'il faut pour travailler sans eux : chaque
formule avec sa page, chaque donnée et chaque résultat des classeurs (§ 6), figés par `tests/test_barre_historique.py`.

## 2. Le deuxième avis : ce qui a été vérifié, et comment

Tout a été RECALCULÉ de façon indépendante (les formules de la documentation, écrites à neuf — pas celles des
classeurs), puis comparé.

| Objet | Contrôle | Résultat |
|---|---|---|
| Les 108 valeurs du tableau φ (doc p. 5) | la formule de la doc p. 3, de λ̄ = 0,05 à 1,80, courbes a, b, c | **108 sur 108** au millième |
| Les 4 classeurs récents | chaque cellule de formule relue ; recalcul depuis les seules données | écart relatif ≤ 5·10⁻¹⁵ |
| Les 2 anciens classeurs | idem | écart relatif ≤ 4·10⁻¹⁵ |
| Les 5 exemples de la doc (p. 6, 8, 14, 23, 25) | recalcul sans arrondi intermédiaire | conformes à l'arrondi de la doc près (§ 6.3) |
| χ de l'EN 1993-1-1 (20 valeurs du brief) | recalcul | **20 sur 20** |
| Le moment critique M_cr (7 cas R1 du brief) | un solveur par éléments finis écrit à neuf (numpy/scipy, hors moteur), convergence vérifiée | **7 sur 7** au centième de kN·m |
| Le déversement R3 (2 niveaux de charge × 2 jeux de paramètres) | idem | conformes |
| L'âme sous charge concentrée R4 (5 cas) | recalcul | **5 sur 5** |
| Les formules EN 1993-1-1 et 1993-1-5 du brief | relues une à une, de mémoire du texte et par dérivation quand c'est possible | deux erreurs de recopie (E1, E2), une valeur à pointer (E3) — § 3 |

**Conclusion.** Les classeurs calculent juste ce qu'ils calculent ; leurs défauts sont ceux que le brief avait vus (§ 4.3).
Le brief est fiable ; trois corrections et quelques précisions ci-dessous.

## 3. Les écarts relevés

| # | Où | Écart | Effet | Décision |
|---|---|---|---|---|
| E1 | brief § 7.7, facteur k_c (tableau 6.6) | charge concentrée à mi-portée : **0,86**, pas 0,90 (0,90 est la charge répartie sur poutre bi-encastrée). Contrôle : k_c ≈ 1/√C₁ → 1/√1,348 = 0,861 ; 1/√1,127 = 0,942 | f, donc χ_LT,mod : ≈ 2 % | corrigé |
| E2 | brief § 7.8, tableau A.2 | les deux cas sont INVERSÉS. La formule générale du même tableau le prouve : charge répartie π²·(5/384)·8 − 1 = +0,028 → C_m,0 = 1 **+ 0,03**·N_Ed/N_cr ; charge centrale π²/12 − 1 = −0,178 → 1 **− 0,18**·N_Ed/N_cr | k_yy, k_zz : quelques % | corrigé |
| E3 | brief § 7.1, f_u du S355 | tableau 3.1 de l'édition 2005 (EN 10025-2) : 355 / **510** (t ≤ 40 mm), 335 / 470 ; 490 est la valeur du S355 N/NL (et de l'édition 2022) | aucun en v1 (f_u n'entre dans aucune vérification retenue) | lot A : le tableau 3.1 n'est plus lu — f_u et f_y selon l'épaisseur, option a de l'ANB:2018 3.2.1(1), tableau 3.3 ANB : S355, f_u = 470 de 3 à 100 mm (§ 5.1) |
| E4 | brief § 11.2, HEB 200 en compression | N_b,z,Rd = 570,1 kN suppose λ = L/i avec i = 5,07 cm (l'arrondi du classeur). Avec N_cr = π²·E·I_z/L² (la définition de l'EC3, I_z = 2003 cm⁴) : λ̄ = 1,5139, χ = 0,3101, **569,1 kN** | 0,2 % | les deux valeurs sont dans le test ; le moteur suit la définition de l'EC3 |
| E5 | brief § 4.1 | « tableau 13.2 » : c'est le tableau 13.1 (doc p. 16) | — | corrigé |
| E6 | brief § 6.4, « tubes : φ_ed = 1 » | la doc (p. 17-18) donne une formule pour les profils FERMÉS : λ_ed = √(π·√(E/G)·ℓ·W_x/√(I_y·J_T)) (« 5,1 », exact 5,066), « généralement proche de l'unité ». Exact pour un tube rond ou carré (pas de déversement) ; pour un tube RECTANGULAIRE fléchi autour de l'axe fort, la formule de la doc s'applique | ≤ 2 % | tube rond ou carré : 1 ; rectangulaire : la formule de la doc, avec la courbe du tube |
| E7 | doc p. 18 et 19 | deux coquilles dans les formules INTERMÉDIAIRES du moment critique des profils ouverts : (h_a/2ℓ)² pour (h_a/2ℓ²)² (p. 18) ; π⁴ pour π² au premier terme (p. 19) | aucun : la méthode n'emploie que les formules (3) et (4) de la p. 19 | noté |
| E8 | doc p. 20, dispense « C/φ_ed = 1 si P/(A·φ) ≤ 0,15·σ_adm » | annotée « FAUX » dans la marge ; l'exemple de la p. 23 l'applique pourtant (à 0,17·σ_adm). Sans elle, cet exemple (HEA 200, 8 m, sans maintien) donne φ_ed = 0,307 et σ = 422 N/mm² au lieu de 130 | majeur pour une poutre non maintenue | la dispense n'est PAS reprise (brief) ; voir § 4.5 et la question Q4 |
| E9 | classeurs, poids propre | 78,6 kN/m³ × A (g = 10) ; la doc p. 8 prend 7,85 t/m³ × 9,81 = 77,0 | 2 % sur un terme mineur | lot A : 78,6 kN/m³ × A (brief H13), la valeur nommée par le moteur (`statique.POIDS_VOLUMIQUE`) ; le test des classeurs reprend leur saisie |

Données des classeurs à signaler (non corrigées dans les tests, § 6) : A = 2520 mm² pour le CHS 168,3 × 6 (catalogue :
3059) ; « section ailes » du HEA 120 = une seule aile (960 au lieu de 1920 mm²) ; W = 3506 cm³ pour le tube Ø610 × 12,5
(I/(D/2) = 3435 : le classeur divise par le rayon MOYEN) ; valeurs d'axe faible dans les cases « fort » de FLAMBECBD ;
f_y = 450 N/mm² pour le tube Ø610 (hors des nuances AE235 à AE355 de la doc).

## 4. La méthode ELS (NBN B 51-001, contraintes admissibles)

Charges de SERVICE, non pondérées (le « cumul I » de la doc : poids propre + exploitation + neige…) ; la sécurité est
portée par s = 1,5 : σ_adm = f_y / s. Unités internes : N, mm.

### 4.1 Les formules

Pour chaque axe (y fort, z faible ; la doc écrit x pour le fort, y pour le faible) :

| N° | Grandeur | Formule | Référence |
|---|---|---|---|
| H1 | Élancement limite | λ_E = π·√(E / f_y), E = 210 000 N/mm² | doc p. 2 et 5 |
| H2 | Élancement | λ = u·L / i | doc p. 1 |
| H3 | Élancement réduit | λ̄ = λ / λ_E | doc p. 3 |
| H4 | Termes | A′ = 0,5 + α·λ̄² ; B′ = β·λ̄² | doc p. 3 |
| H5 | Coefficient de flambement | φ = 1 / (A′ + √(A′² − B′)) | doc p. 3 |
| H6 | Charge admissible | P_adm = A·φ·f_y / s | doc p. 2 et 6 |
| H7 | Charge critique | P_cr = π²·E·I / (u·L)² | doc p. 1, 23 et 25 |
| H8 | Facteur du second ordre | PE = 1 − s·P / P_cr, doit rester > 0 | doc p. 11 |
| H9 | Flexion composée plane | σ = P/(A·φ_min) + C·M/(φ_ed·W·PE) ≤ f_y / s ; φ_ed = φ_d des classeurs (§ 4.5) | doc p. 20, formule (5) |
| H10 | Flexion composée déviée | σ = P/(A·φ_min) + C_y·M_y/(φ_ed·W_y·PE_y) + C_z·M_z/(W_z·PE_z) ≤ f_y / s | doc p. 26 |
| H10 bis | Section, quand C < 1 (§ 4.4) | σ_sec = \|P\|/A + M_y/W_y + M_z/W_z ≤ f_y / s | équilibre de la section ; doc p. 20 et 21 |
| H11 | Cisaillement | τ_z = \|V_z\| / A_âme ; τ_y = \|V_y\| / A_ailes ; τ = τ_y + τ_z (PRS : A_âme = h_w·t_w, A_ailes = b₁·t₁ + b₂·t₂) | classeurs |
| H12 | Contrainte équivalente | σ_eq = √(σ² + 3·τ²) ≤ f_y / s, avec la plus grande de σ et σ_sec | classeurs |
| H13 | Poids propre | q = 78,6 kN/m³ × A ; M = q·L²/8 ; V = q·L/2 (poutre sur deux appuis) | classeurs (E9) |

Courbes (doc p. 3) : a : α = 0,514, β = 0,795 ; b : α = 0,554, β = 0,738 ; c : α = 0,532, β = 0,377.

φ_min = min(φ_y ; φ_z) : la doc demande φ(λ_max), « le plan de flambement le plus défavorable » (p. 20 et 26) — le plus
petit φ, puisque la courbe change avec l'axe. Conséquence dite par la doc : le flambement en compression simple dans
l'autre plan n'a plus à être vérifié à part.

### 4.2 Le choix de la courbe (doc p. 4)

| Profil | Axe faible | Axe fort |
|---|---|---|
| I ou H laminé, h/b > 1,2 | b | a |
| I ou H laminé, h/b ≤ 1,2 | c | b |
| I ou H soudé, semelles oxycoupées | b | a |
| I ou H soudé, semelles en larges plats | c | b |
| I ou H laminé avec semelles additionnelles | a | b |
| I ou H recuit | b | a |
| Tube rond ou carré fini à chaud, ou recuit | a | a |
| Profil creux fini à froid, paroi ≤ 6 mm (lecture de la numérisation : « ≤ » ou « < ») | c | c |
| Caisson soudé non recuit | b | b |
| Caisson soudé recuit | a | a |
| Té, U, cornière | c | c |

**U et cornières (lot C, C1b ; brief v12 § 3).** En efforts imposés seulement (une barre chargée est refusée en une
ligne) : la compression simple de la méthode ELS, courbe c ; toute flexion « non couverte » ; l'Eurocode 3 « non couvert »
en une ligne (« Eurocode 3 : non couvert pour une cornière (v1). »). Une cornière flambe autour de ses axes principaux
u-u et v-v (`section.py`) : chacun prend la plus grande longueur de flambement saisie, v-v (le plus petit rayon) gouverne
(À VÉRIFIER). Doc p. 8 : L 60 × 60 × 8 de 2 m, λ̄ 1,820, φ_c 0,236, P_adm 33,4 kN (`tests/test_barre_nuances.py`).

### 4.3 Ce que le module corrige ou ajoute par rapport aux classeurs

1. P_cr avec (u·L)² — le classeur oublie u (sans effet quand u = 1, ce qui est le cas des six classeurs).
2. u et L séparés par axe.
3. φ_min dans la flexion composée — les classeurs récents prennent φ de l'axe faible, les anciens φ de l'axe fort.
4. Verdicts explicites : P ≤ P_adm par axe ; σ ≤ f_y/s ; σ_eq ≤ f_y/s ; chacun avec son taux.
5. Garde-fous : une seule courbe par axe (le classeur rend φ = 1 sans choix, et ADDITIONNE α et β si deux cases sont
   cochées) ; alerte si λ̄ > 1,8 (fin du tableau de la doc ; les courbes b et c se croisent vers λ̄ = 2,67) ; alerte si
   λ > 200 (doc p. 7) ; ARRÊT si PE ≤ 0, avec l'inertie minimale I_min = s·P·(u·L)² / (π²·E).
6. « Coef secu » (P_adm / P) s'appelle « réserve P_adm / P ».
7. Poids propre ajouté à P pour un poteau (option).
8. Hors du domaine de la doc — nuance hors AE235 à AE355 (lue sur la valeur NOMINALE), profil creux formé à froid de
   paroi de plus de 6 mm, paroi de plus de 80 mm (13 HD et HL), et, pour le déversement, un PRS monosymétrique : statut
   « hors domaine » (lot A, brief § 9 ; lot B, brief v12 § 19.1 point 5 et § 18.6) — le calcul est montré, jamais
   « vérifié », jamais caché derrière le taux de la barre. **f_y : la NOMINALE de la nuance** (235, 275, 355 N/mm²) quelle
   que soit l'épaisseur, comme les classeurs (lot B, brief v12 § 6.1, § 13.2 point 5, § 18.3 ; la note l'écrit « f_y
   nominale, comme les classeurs du bureau ») ; l'Eurocode 3 garde la table selon l'épaisseur (HEB 300 S235 : 235 ici,
   225 en EC3). **Verdict bloqué** (« non couvert », le calcul reste montré du côté défavorable) quand une donnée manque ou
   se contredit : bords des semelles d'un PRS ou fabrication d'un tube non saisis ; un I dont I_y ≤ I_z (des valeurs de
   l'axe faible dans les cases de l'axe fort, comme FLAMBECBD).
9. La tolérance de 5 % de la doc (p. 13 et 23) n'est PAS appliquée (option éteinte ; question Q4).
10. Le coefficient C et le déversement de la doc (§ 4.4, 4.5), que les classeurs ne calculent pas.
11. La traction et la flexion simple : la doc ne traite que la compression. Le module écrit alors la résistance simple
    σ = |N|/A + M/(φ_ed·W) ≤ f_y/s — φ = 1 et PE = 1 pour l'effort normal, φ_ed garde le déversement —, et le dit (audit
    du 28/11/2026, F6 : le texte annonçait M/W, le calcul prenait déjà M/(φ_ed·W) ; HEB 200, N −300 kN, M_y 20 kN·m :
    89,4 N/mm², 57,1 % ; P_cr,y et P_cr,z ne sont plus montrés en traction). Garder φ_ed quand la section est entièrement
    tendue (σ_N ≥ σ_M) est une question au bureau (§ 11.2).

### 4.4 Le coefficient C (doc p. 20 et 21)

C = 1 par défaut (comme les classeurs). Options : moments d'extrémité seuls, C = √(0,3·(1 + ψ²) + 0,4·ψ), ψ = M₂/M₁,
|M₂| ≤ |M₁| (de 1 pour ψ = 1 à 0,447 pour ψ = −1) ; charges appliquées sur la barre : C = 0,85.

**La section la plus fléchie** (24/12/2026, « H-SEC », « Contrainte de la section ») : C pondère l'effet du second ordre
ENTRE les bouts ; il ne réduit pas la contrainte de la section où le moment est le plus grand. Quand C < 1 sur un axe
fléchi, cette section se vérifie au premier ordre, sans C, ni φ, ni PE : σ_sec = |P|/A + M_y/W_y + M_z/W_z ≤ f_y/s ; σ_eq
prend la plus grande de σ et σ_sec. C = 1 : φ ≤ 1 et PE ≤ 1, σ la couvre, la ligne n'est pas rendue ; ni quand le
déversement des classeurs compare déjà M/W à σ_adm,d (flexion simple d'axe fort). Écartée : « max(1 ; C/PE) » à la
place de C/PE, qui refuserait (106,2 %) l'exemple de la doc p. 24-25, que la doc et le module acceptent (97,9 % ; sa
section : 65,3 %).

### 4.5 Le déversement : la méthode des classeurs « Déversement » (lot B, brief v12 § 6.4)

`acier/barre/historique_deversement.py`. **Par défaut** pour un I ou un H fléchi autour de l'axe fort (DÉCISION BUREAU
n° 5, tranchée le 16/11/2026) :

    λ_e,d = 3,9·√(l·h / (b·t_f·C_d))      λ̄ = λ_e,d / λ_E (f_y nominale : 93,91 / 86,81 / 76,41)
    Φ = 1 + n·(λ̄ − 0,2) + λ̄²     φ_d = [Φ − √(Φ² − 4·λ̄²)] / (2·λ̄²) ; φ_d = 1 si λ̄ ≤ 0,2     (NBN B 51-002, § 4.3.3.5.3)
    σ_adm,d = f_y/s × φ_d        vérification « déversement » : σ_M = M_y/W_y ≤ σ_adm,d (avec son taux)

l = L_d, distance entre maintiens latéraux de la semelle COMPRIMÉE (donnée distincte de L_cr,y et L_cr,z ; barre
chargée : section par section, l'intervalle entre les deux points tenus de SA semelle comprimée qui l'encadrent — § 9,
« Le maintien d'une seule semelle », lot DH, K7.3) ; b et t_f de la semelle comprimée (un moment positif comprime la semelle haute) ; C_d saisi,
1 par défaut (1 à 3 : borne de saisie du module, À VÉRIFIER). Le 3,9 : √(3π·√2,6) = 3,899 (doc p. 18, torsion de
Saint-Venant seule, deux semelles égales), gardé comme les classeurs ; la note le dit une fois, dans les hypothèses (barre
chargée : celles de la ligne qui gouverne, plus celles des lignes des contraintes et du déversement, sans doublon — elles
restent dites quand H-EQ gouverne à l'appui ; deux tronçons de L_d différents, par exemple H-EQ et H-DEV de part et
d'autre d'un appui intermédiaire : chaque ligne « Déversement » dit son tronçon et sa vérification, celle de la gouvernante
d'abord, en une ligne de moins de 110 caractères — « Déversement sur 0–2 m (contrainte équivalente) : C_d = 1, classe b (…) » :
le sujet perd sa source (norme, page, « classeurs ») et garde ce qui décrit le cas (« profil fermé ») ; L_d est tu, en tête
ou en fin, quand il vaut la longueur du tronçon ; deux vérifications sur le même tronçon : le premier mot de chaque titre,
« (flexion, déversement) »). n (tableau 11) : a 0,206 ; b 0,339 ; c 0,489 ; d 0,756. Classe (tableau 12, ligne « axe
faible », un seul choix) : I laminé h/b > 1,2 → b (t_f ≤ 40), c (≤ 80), d au-delà (pas de ligne : note 3, prudent) ;
h/b ≤ 1,2 → c (≤ 80), d au-delà ; PRS oxycoupé → c (t_f ≤ 40), d au-delà ; larges plats → d ; U → c (fonction seule) ;
un autre profil (I recuit, à semelles additionnelles) : classe « à fournir » (le message nomme le profil) — la flexion est
non couverte, le flambement se calcule. Colonne lue : f_y ≤ 430 N/mm² ; au-delà (S460), la même, et l'hypothèse le dit (À VÉRIFIER : l'autre colonne
n'est pas dans le brief). Une classe imposée (`historique.classe_d` ; vide ou None : celle du tableau 12) est comparée à celle du tableau 12
(alerte ; S460 : elle dit la colonne f_y ≤ 430, À VÉRIFIER). φ_ed = φ_d entre dans le terme de moment fort de H9 et H10 : avec P = 0 et
C = 1, H10 redonne la vérification des classeurs — la ligne des contraintes n'est alors pas répétée.

Messages (sans changer les valeurs) : C_d > 1 avec la charge sur la semelle haute (« gardez C_d = 1 ») ; PRS : « formule
prudente : elle néglige le gauchissement » sur la ligne, « classes du flambement et du déversement différentes » dans les
hypothèses (pas avec une classe imposée) ; PRS monosymétrique : hors domaine (H-DEV, H-SIGMA et H-EQ, classeurs ou variante du fascicule), calcul avec
la semelle comprimée, W = W_el,y,min (déversement et H10). Un PRS à I_y ≤ I_z (semelles larges, âme basse) : les
charges, dans le plan de l'âme, le fléchissent autour de son axe faible, que la méthode ne traite pas — verdict bloqué,
avec ce message.

**Les corrections des classeurs** (brief § 6.7) sont NOMMÉES par le moteur (`historique_deversement.CORRECTIONS`) et
imprimées « Correction du classeur : … » dans la vérification concernée, seulement quand elles jouent sur le cas :
P_cr avec (u·L)² et φ_min (ligne des contraintes), |V_y| + |V_z| (contrainte équivalente), et pour le déversement :
(1) φ_d = 1 sous λ̄ = 0,2 (la seule ligne qui le dit) ; (2) une classe pour 40 < t_f ≤ 80 mm et pour t_f = 80 mm ;
(3) les seuils de 40 et 80 mm du tableau 12 (la feuille « Calcul automatique » prenait 100 mm, joue pour
80 < t_f ≤ 100 mm) ; (4) σ_adm,d avec la f_y de la nuance (DEVERSEMENT_CAD, feuille S355 : 157) — dite à f_y = 355
seulement, la seule erreur connue (À VÉRIFIER pour une S275) ; (5) la classe du type de profilé ; (6) la ligne « axe
faible » seule — pas pour un laminé de plus de 80 mm, où les deux lignes donnent sans doute d (À VÉRIFIER : la ligne
« axe fort » du tableau 12 est à fournir). Une classe imposée : aucune correction de classe. « Une seule courbe par axe » est un garde-fou de la saisie : il ne joue sur aucun cas calculé. Les choix du
bureau (f_y nominale, s, C, C_d, courbes et classes) ne sont jamais présentés comme des corrections. La page « Écarts
avec les classeurs du bureau » (lot C) lira la liste `corrections` du résultat (barre chargée : le texte de l'occurrence
retenue de sa vérification, car il change d'un tronçon à l'autre).

**Profils fermés** (RHS, caissons ; doc p. 17-18) : λ_ed = √(π·√(E/G)·L_d·W_y / √(I_z·I_t)), G = E/2,6 = 80 769 N/mm²,
facteur π·√2,6 = 5,0657 (variante « facteur de la doc 5,1 », `historique.facteur_doc` : λ_ed + 0,338 %), courbe du fascicule (caisson soudé b,
recuit a ; autres : leur ligne du tableau p. 4). **Tube rond ou carré** : φ_ed = 1, règle complémentaire (EC3
§ 6.3.2.1(2) : I_y = I_z), dite comme telle ; le flambement sous P reste vérifié.

**La variante du fascicule p. 19** (le défaut jusqu'au lot A), éteinte : ni calculée ni affichée tant qu'on ne la choisit
pas (`historique.variante` = « fascicule ») — la semelle comprimée et un sixième de l'âme vus comme une barre comprimée :
I_d = t_f·b³/12, A_d = b·t_f + h_w·t_w/6, λ_ed = L_d/r_d, courbe de l'axe faible du fascicule. Elle sert aux exemples de
la doc (p. 23, p. 25) et aux anciennes lectures de FLAMBECBD et FLAMBEBAD. La note dit quelle variante décide.

**À savoir** (E8) : la formule des classeurs néglige le gauchissement (torsion de Saint-Venant seule) ; celle du
fascicule, la torsion de Saint-Venant (la semelle comprimée vue comme une barre). Elles sont prudentes pour une poutre haute (PRS-C,
poutre de 28 m : 18 maintiens selon les classeurs, 8 selon l'Eurocode 3). Une semelle comprimée maintenue en continu
(dalle, bac) donne φ_ed = 1.

### 4.6 Hors de la méthode ELS

La doc ne traite ni le voilement local, ni l'âme sous charge concentrée, ni les raidisseurs, ni le flambement par torsion.
Dans une note « méthode ELS seule », ces contrôles paraissent dans un bloc séparé « Contrôles complémentaires EN 1993-1-5 »
(§ 5.9), avec la torsion quand elle peut gouverner.

**Le flambement par torsion d'un I ou d'un H** (EN 1993-1-1 § 6.3.1.4 ; 24/12/2026, second audit). Le fascicule ne connaît
que le flambement dans un plan. Affichée seule, la méthode ELS disait donc « Conforme » une barre tenue sur l'axe faible mais
libre de se vriller — un défaut NON CONSERVATIF. Comme pour l'âme, la ligne « Flambement par torsion » de l'Eurocode 3, déjà
calculée (E-Nb-T, § 5.5 : L_T, la courbe de l'axe z ; elle n'existe que quand N_cr,T < N_cr,z), rejoint les contrôles
complémentaires, à l'écran et dans la note (`profil._avec_torsion`) :

- la barre prend son statut et son taux, qu'elle passe ou non (un raidisseur dimensionné au plus juste, lui, ne compte que
  s'il ne passe pas : il ne dit rien du profilé) ;
- elle se vérifie sous les efforts de CALCUL : en efforts imposés, un N de service sans N de calcul la rend « bloquée »
  (« N de calcul (ELU) à saisir ») au lieu de la taire — même quand le poids propre est ajouté « dans P » : il ne remplace pas
  l'effort oublié (3,95 kN, 1 % « conforme » pour 600 kN en service) ; quand l'Eurocode 3 refuse la barre (un ψ₀ à saisir), elle
  prend son statut et sa raison ;
- elle suppose les maintiens de l'axe faible AU MILIEU DE L'ÂME. Une barre comprimée dont l'axe faible est raccourci par une
  saisie (u_z ; L_z plus courte que L_c, ou que L_y quand L_c est vide) et qui n'est tenue que sur une semelle flambe autour
  d'elle, sous un effort plus petit (EN 1993-1-1, annexe BB.3.3.1 ; la barre ci-dessous : 472 kN au lieu de 853, 232 % au lieu de
  150 %) : non vérifié, dit dans « Non vérifiés » (§ 9.4), À TRANCHER PAR LE BUREAU. Un maintien « semelle haute » ou « semelle
  basse » POSÉ sur une barre chargée ne raccourcit pas l'axe faible : là, le calcul est du côté sûr ;
- un PRS monosymétrique comprimé : « non couvert », comme dans l'Eurocode 3 ; un U ou une cornière : la flexion-torsion n'est
  vérifiée par aucune des deux méthodes, la note et « Tout le calcul » le disent (§ 9.4).

Affichage « Les deux » ou « Eurocode 3 » : rien ne change, la ligne y était. Le sélecteur vérifie toujours par les deux
méthodes ; un profilé n'y est jamais dit mieux que l'écran ne le dirait (`profil._statut_vu`) : un N de calcul oublié, et ceux dont
la torsion peut gouverner — tous, en affichage « Les deux » — y sont à vérifier, sans étoile.

IPE A 300 S235, N = 849 kN (ELU) et 600 kN (service), L_y = L_z = 8 m, u_z = 0,25, L_c = 8 m, ELS seule : « Conforme,
attention » 99 % (P_adm,z = 607,2 kN) → **« Non conforme » 150 %** (N_b,T,Rd = 564,4 kN). Contrôles :
`tests/test_audit2_ecran_barres.py`, `torsion_els`.

## 5. L'Eurocode 3 (EN 1993-1-1:2005 + AC:2009 + A1:2014, ANB:2018 ; EN 1993-1-5:2006)

Le brief (§ 7 et 8) est repris tel quel, SAUF les corrections E1 à E3. Ne sont notés ici que les points vérifiés un à un
et les paramètres nationaux ; chaque module du moteur (`acier/barre/ec3_*.py`) porte ses formules et leurs clauses.

### 5.1 Matériau — § 3.2
E = 210 000 N/mm² ; G = 81 000 N/mm² ; ν = 0,3 ; ε = √(235/f_y). Lot A : f_y et f_u selon l'épaisseur ET le produit,
la table unique du site (`acier/materiaux.py` ; NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a) — tableau 3.3 ANB pour
les laminés (S235 235 / 225 / 215 au-delà de 16 et 40 mm ; S275 275 / 265 / 255 / 245 au-delà de 16, 40 et 63 mm ;
S355 355 / 345 / 335 / 325 ; f_u de 3 à 100 mm : 360, 410, 470), tableau 3.4 ANB (S460N : 460 / 440 / 430 / 410 ;
f_u 540), tableaux 3.8 et 3.10 ANB pour les creux finis à chaud et formés à froid. La f_y de CALCUL est celle de la paroi
la plus épaisse, max(t_f ; t_w) ; l'ε, celui de CHAQUE paroi, avec la f_y de SON épaisseur (classe, largeurs efficaces,
λ̄_p, 72·ε/η, λ̄_w, λ̄_F, 15·ε·t_w). Au-delà de 80 mm : hors du domaine du module (refus, `normes.T_MAX_TABLEAU`).

**Nuances et norme produit (lot C, C1b ; brief v12 § 4.1, § 7.1).** La liste du SEUL module Barres est
`acier/barre/nuances.py` : S235, S275, S355, S420, S460 (les modules Flambement, cornière et le Catalogue gardent
`materiaux.NUANCES`, sans S420). La clé `norme_produit` de la barre choisit la ligne de S420 et S460 : vide = N/NL
(EN 10025-3, tableaux 3.4, 3.9 et 3.11 ANB), « M » = M/ML (EN 10025-4, tableau 3.5 ANB ; tubes formés à froid :
tableau 3.12 ANB) ; elle est sans effet sur S235 à S355 (EN 10025-2). Valeurs : S420N 420 / 400 / 390 / 370 au-delà de
16, 40 et 63 mm (f_u 520) ; S420M 420 / 400 / 390 / 380 (f_u 520 / 500 / 480) ; S460M comme S460N jusqu'à 100 mm
(f_u 540 / 530 / 510). Le défaut N/NL est le côté sûr pour f_y (au plus M/ML à toute épaisseur), pas pour f_u, qu'aucune
vérification n'emploie en v1 (À VÉRIFIER). Un produit sans ligne dans l'ANB (S420 formé à froid N/NL, un creux fini à
chaud M/ML) : refus « valeur à fournir ». Le résultat Eurocode 3 (`ec3_section.verifier`, `ec3.verifier`) rend
`norme_produit` (celle qui sert), `fu`, `fu_source` et `fu_ref` (la note dit l'origine de f_y et de f_u, option a) ; la
norme produit est dite une fois, dans la source de f_y. Les plats d'un raidisseur et un PRS prennent la même liste (S420
compris) ; `raidisseurs.dimensionner` reçoit aussi la norme produit. `moteur.py` et `ame.py` passent la clé
`norme_produit` de la barre à `ES.lire`, `ES.verifier`, `EC.verifier` et `RA.dimensionner` (audit du 28/11/2026, BSF-03 ;
avant, « M » était ignoré sans rien dire par `moteur.verifier`) : HL 920x725 S420 « M » : f_y 380, f_u 480 (tableau 3.5
ANB, S420M — avant 370 et 520, S420N) ; un creux fini à chaud « M » est refusé, « valeur à fournir » (avant : calculé en
S420NH). Méthode ELS : f_y nominale (420 pour S420), « hors domaine »
hors AE235 à AE355, comme S460.

### 5.2 Classification — § 5.5, tableau 5.2 (vérifié)
Âme en flexion 72ε / 83ε / 124ε ; en compression 33ε / 38ε / 42ε ; en flexion composée : classe 1 396ε/(13α − 1) si
α > 0,5, sinon 36ε/α ; classe 2 456ε/(13α − 1), sinon 41,5ε/α ; classe 3 42ε/(0,67 + 0,33ψ) si ψ > −1, sinon
62ε·(1 − ψ)·√(−ψ). Semelle en console comprimée 9ε / 10ε / 14ε. Tube rond d/t ≤ 50ε² / 70ε² / 90ε². Parois d'un
tube rectangulaire : c = h − 3t, b − 3t. La classe se refait par combinaison (elle dépend de N).

**Ce que le moteur a tranché** (`acier/barre/ec3_classe.py`, lot 2) :
- UNE classe par combinaison — celle de l'état réel (N et M ensemble) — employée par toutes les vérifications de la
  combinaison (comme le logiciel du bureau) ;
- âme fléchie et comprimée : α = 0,5 + N_Ed/(2·c·t_w·f_y) (deux âmes pour un tube : 2·t) et ψ = 2·N_Ed/(A·f_y) − 1,
  les formules d'usage ; N_Ed = 0 redonne 72ε / 83ε / 124ε ;
- du côté sûr : une semelle — ou la paroi d'un tube qui sert de semelle à l'un des deux moments — est classée en
  compression UNIFORME. Pour un I, rien n'est perdu. Pour un tube rectangulaire en flexion DÉVIÉE, la classe peut en
  être dégradée (RHS 200x100x5 S355 : classe 1 sous M_y, classe 4 dès qu'un M_z s'ajoute) — dit dans les hypothèses,
  et inscrit aux améliorations (`AMELIORATIONS_PAR_MODULE.md`, B1).

### 5.3 Classe 4 — EN 1993-1-5 § 4.4 (vérifié)
λ̄_p = (b̄/t)/(28,4·ε·√k_σ) ; paroi interne ρ = (λ̄_p − 0,055·(3 + ψ))/λ̄_p² ≤ 1 au-delà de 0,5 + √(0,085 − 0,055ψ) ;
console ρ = (λ̄_p − 0,188)/λ̄_p² ≤ 1 au-delà de 0,748. A_eff, W_eff, e_N. Tube rond de classe 4 : non couvert.

**Ce que le moteur a tranché** : A_eff sous la compression SEULE et W_eff sous la flexion SEULE (EN 1993-1-5 § 4.3(3)
et (4)) ; e_N = 0 (deux axes de symétrie) ; pour W_eff, la membrure comprimée d'abord, puis l'âme avec le ψ de la
section à membrure réduite (§ 4.4(3)) ; les parties inefficaces sont RETIRÉES de la section brute du catalogue, congés
compris ; W_eff se rapporte à la fibre comprimée de la section BRUTE (du côté sûr quand le bout d'une console est
retiré). I, H, tubes carrés et rectangulaires — le brief ne demandait que les I et H. Contrôle : recalcul par
ASSEMBLAGE des parties efficaces sur des sections sans congé, à 10⁻⁹.

### 5.4 Résistances de section — § 6.2 (vérifié)
N_pl,Rd, N_c,Rd, M_c,Rd par classe ; V_pl,Rd = A_v·(f_y/√3)/γ_M0 — A_v,z = A − 2·b·t_f + (t_w + 2r)·t_f ≥ η·h_w·t_w
pour un I LAMINÉ (le catalogue porte la première expression, sans le plancher) ; un I SOUDÉ (et un PRS) : A_v,z = η·h_w·t_w
seul, 6.2.6(3) d) (audit du 28/11/2026, BSF-06 : la formule des laminés le dépassait dès que t_f > (η − 1)·h_w —
300×300×20×50 saisi soudé : 5 000 → 4 800 mm²) ; A_v,y = 2·b·t_f pour un I ou H LAMINÉ (lot A, DÉCISION
BUREAU n° 3 ; le catalogue et la Bibliothèque Acier portent encore A − h_w·t_w), A − h_w·t_w pour un I soudé (cas (e)) ;
U (fonction `aires_cisaillement` seulement : le module ne vérifie pas un U, E-SECTION « non couvert ») : A_v,z du catalogue
(cas (b)), A_v,y = min(2·b·t_f, A − h_w·t_w) pour un U laminé — aucun cas de 6.2.6(3) ne le vise, (e) nomme les U
soudés : la plus petite des deux (troisième passe du lot A ; avant, l'A_v,z de l'âme : UPN 380 52,43 cm² au lieu de
32,64) — A − h_w·t_w pour un U soudé ; une cornière est refusée ; la variante de la DÉCISION BUREAU n° 3 (lot C, C1b) :
l'autre règle d'un I ou H laminé (A − h_w·t_w si le défaut 2·b·t_f décide, et l'inverse), son V_pl,y,Rd et son taux,
rendus pour information (`grandeurs["A_v_variante"]` ; HEB 200 S235 : 814,1 kN décide, la variante 851,8 kN), avec SON
texte (`MSG_AVY_VARIANTE` : « Pour information (variante non retenue) : A_v,y = … », jamais celui de la
règle prise) — I soudé, IPN et PRS n'en ont pas. Aucun texte du moteur, de l'écran ou de la note ne nomme une décision
du bureau ni un brief (lot DH, constat de relecture du 18/12/2026 : « (DÉCISION BUREAU n° 4 : § 6.3.2.3 décide) »,
« (décision du bureau n° 3, non retenue) », « solveur du module » s'affichaient) : le moteur NOMME la méthode retenue
(`information["retenue"]`, « § 6.3.2.3 »), l'écran compose « (§ 6.3.2.3 retenu) » ; une variante dit « variante choisie
dans la table » ; M_cr dit « solveur de déversement ». Les numéros des décisions restent dans cette doc (table des
paramètres, § 5.8). Contrôles : `tests/test_api_web_profil_resultat.py` § 9 (les réponses de l'écran du choix de
profilé, aucune ne porte un repère interne ; la mutation remise rougit) et le juge des notes (« décision du bureau »,
« brief », « l'écran Streamlit ») ;
tube rectangulaire A·h/(b + h) ; tube rond 2A/π. Flexion + effort
tranchant (6.2.8) ; flexion + effort normal (6.2.9 : (6.33) à (6.41)) ; classe 3 (6.42) ; classe 4 (6.44) ; 6.2.10.
Tube rond en N + M : M_N,Rd = M_pl,Rd·(1 − n^1,7) (§ 6.2.9.1(6), ligne de l'AC:2009 ; lot B — le critère linéaire (6.2)
d'avant était plus sévère : CHS 168,3x6,3, N = 200 kN, M = 14,1 kN·m : 62,9 % → 40,6 %). IPN : A_v,y = min(2·b·t_f ;
A − h_w·t_w), comme les U (brief v12 § 19.2 ; IPN 200 : 20,13 cm² au lieu de 20,34). PRS : § 5.10.

**Ce que le moteur a tranché** (`acier/barre/ec3_section.py`, lot 2) :
- tube rond : la RÉSULTANTE des deux moments et celle des deux efforts tranchants (sa SECTION n'a pas d'axe) ; M_Ed ≤
  M_N,Rd ; la stabilité, elle, a des axes : § 5.7, « Tube rond » ;
- contrôle élastique (6.1) — § 6.2.1(5), POUR INFORMATION (lot B, test 28 du § 11.5) : aux fibres extrêmes et aux
  jonctions âme-semelles d'un I, σ_x = N/A + M_y·z/I_y + M_z·y/I_z et τ = V_z·S/(I_y·t_w) au même point, σ_z = 0 ; il
  n'entre dans aucun verdict (grandeur « controle_elastique ») ; au-delà de 1, ses formules et un message court. V_y n'y
  est pas compté. La charge sur la semelle tendue (EN 1993-1-5, 7.2(2)), où il décide, est au bloc de l'âme ;
- semelle en console fléchie (M_z présent) : les limites du tableau 5.2 (9ε/α, 10ε/α au bord libre comprimé ;
  9ε/(α·√α), 10ε/(α·√α) au bord libre tendu ; 21ε·√k_σ) sont dans `ec3_classe.limites_console_flechie` ; `classer` les
  prend à leur borne prudente, sans calculer α ni ψ de la console : 9ε et 10ε (classes 1 et 2), et 21ε·√0,43 = 13,77ε
  en classe 3 — le plus petit k_σ du tableau 4.2 de l'EN 1993-1-5, sous les 14ε de la compression uniforme, que
  21ε·√k_σ passe quand ψ approche 1 (lot B ; À VÉRIFIER ; test 29 sur `classer`) ;
- un I ou un H saisi avec I_y < I_z : refusé, « axes inversés ? » (test 15 ; `section.saisie`) ;
- effort tranchant élevé (V_Ed > 0,5·V_pl,Rd) : (6.30) pour un I de classe 1 ou 2 fléchi autour de l'axe fort ; partout
  ailleurs, et dès qu'un effort normal s'ajoute (§ 6.2.10), (1 − ρ) sur TOUTE la section — du côté sûr, et c'est dit ;
- le plancher η·h_w·t_w de l'aire de cisaillement : avec η = 1,00 des laminés (lot A), il ne gouverne pour aucun I du
  catalogue (avec 1,20, il gouvernait 61 profilés : IPE 750, HL, HE 900 et 1000 — mesuré le 16/11/2026) ;
- h_w/t_w > 72·ε/η : le voilement par cisaillement est VÉRIFIÉ depuis le lot 4 (`ec3_ame.cisaillement`, « A-Vb » et
  « A-VbM », § 5.9) — il était rendu « non couvert » avant (11 profilés en S235, 46 en S355, 93 en S460 — tous des tubes
  minces en S235) ;
- chaque paramètre se lit dans `parametres.py` ; une barre peut en surcharger (`"parametres": {…}`) pour rejouer un
  exemple publié avec d'autres coefficients.

**Les benchmarks ECCS N°119** (critère d'acceptation du brief pour ce lot) : leurs pages (aide de SCIA Engineer) ne
sont pas joignables d'ici (domaine hors de la liste autorisée du réseau ; essayé encore au lot B, le 16/11/2026). Les
classes et les résistances sont donc prouvées autrement : limites du texte aux points donnés en clair, profilés de
classe connue, calculs à la main sur les valeurs du catalogue, recoupement avec le module Flambement en service sur tout
le catalogue. `tests/test_barre_benchmarks.py` tient la liste : les benchmarks 17 à 20 et 22 y sont « bloqués — données
à fournir » ; le 21 et les recoupements SCIA (S1 à S3) et LTBeam (L17a) y sont comparés (§ 5.7).

### 5.5 Flambement — § 6.3.1 (vérifié ; déjà en service dans `acier/flambement`)
χ, Φ, λ̄ = √(A·f_y/N_cr) ; α : a₀ 0,13, a 0,21, b 0,34, c 0,49, d 0,76 ; tableau 6.2 ; négligé si λ̄ ≤ 0,2 ou
N_Ed/N_cr ≤ 0,04. Flambement par torsion des I/H (§ 6.3.1.4) : N_cr,T = (G·I_t + π²·E·I_w/L_T²)/i₀², courbe de l'axe z.

**Ce que le moteur a tranché** (`acier/barre/ec3_flambement.py`, lot 3) : les courbes et χ sont ceux du module
Flambement en service (une seule source) ; s'y ajoutent le I soudé (b et c, puis c et d au-delà de 40 mm de semelle) et
le caisson soudé (b en général ; c pour des soudures épaisses, a > 0,5·t_f avec b/t_f et h/t_w < 30, et c quand la gorge
n'est pas donnée alors que la ligne peut s'appliquer — `courbes_caisson`, audit du 28/11/2026, BSF-09 ; la gorge « a »
est une donnée de `section.saisie` ; aucun écran ne saisit encore de caisson). La torsion n'est rendue que si
N_cr,T < N_cr,z — sinon elle ne peut pas gouverner. La LONGUEUR DE LA TORSION est la distance entre sections tenues en
torsion, jamais moins que u_z·L_z : L_T = max(u_z·L_z ; L_c) en efforts imposés (L_c : « sections tenues latéralement et
en torsion »), L_T = max(u_z·L_z ; le tronçon de M_cr entre appuis et maintiens complets) en barre chargée, u = 1 ; une
hypothèse le dit quand L_T n'est pas L_cr,z (`moteur._torsion`, audit du 28/11/2026, BSF-01 : la torsion prenait
toujours u_z·L_z — IPE A 300, L_z 2 m, L_c 8 m, N 849 kN : « ok » 95 % → E-Nb-T 150,4 %). À défaut d'indication (L_c vide),
la torsion et le déversement prennent L_z, la longueur de l'axe faible SANS u_z — celle que l'écran écrit sous L_c en
« auto » : u_z < 1 dit que l'axe faible est tenu entre les bouts, pas que la torsion l'est (24/12/2026 ; avant, L_c vide,
la torsion prenait encore u_z·L_z : § 13, BARR-06). Une longueur NULLE (L_cr = 0, axe tenu en continu)
est dite dans les deux méthodes (« L_cr,z = 0 : axe z-z tenu en continu, flambement non vérifié » ; la ligne ELS titrée
« Compression, axe z-z tenu » — audit du 28/11/2026, F7). Le HEB 200 du classeur (7,20 m,
432,72 kN) : N_b,z,Rd = 569,2 kN, taux 76 % (la méthode ELS : 112 %).

### 5.6 Déversement — § 6.3.2 (vérifié ; E1)
M_b,Rd = χ_LT·W_y·f_y/γ_M1 ; laminés (§ 6.3.2.3) : Φ_LT = 0,5·[1 + α_LT·(λ̄_LT − λ̄_LT,0) + β·λ̄_LT²], χ_LT ≤ 1 et
≤ 1/λ̄_LT² ; tableau 6.5 (h/b ≤ 2 : b ; > 2 : c). Facteur f = 1 − 0,5·(1 − k_c)·[1 − 2·(λ̄_LT − 0,8)²] ≤ 1 ;
χ_LT,mod = min(χ_LT/f ; 1 ; 1/λ̄_LT²) (AC:2009). f et tableau 6.6 : obligatoires en Belgique (ANB:2018,
6.3.2.3(2)). k_c (tableau 6.6) : moment constant 1,0 ; linéaire 1/(1,33 − 0,33ψ) ; deux appuis simples, charge répartie
**0,94**, charge concentrée à mi-portée **0,86** ; deux encastrements 0,90 et 0,77 ; un encastrement et un appui simple
0,91 et 0,82 ; diagramme hors tableau : k_c = 1. Négligé si λ̄_LT ≤ λ̄_LT,0 ou M_Ed/M_cr ≤ λ̄_LT,0².

**M_cr : la formule (E.1) tronçon par tronçon dans son domaine, le solveur numérique ailleurs (DÉCISION BUREAU
n° 12).** La règle, écrite dans `ec3_deversement.ajouter` et `formule_annexe_e` (mise à jour 1, § 1.2 ; `mcr_retenu` =
« annexe_E », le défaut de la table) :
- la formule (E.1) de l'annexe E ANB, k_z = k_ω = 1, est retenue dans son DOMAINE — deux appuis à fourche sans débord ni
  console, un moment d'un seul signe, un diagramme d'une ligne des tableaux E.1 ou E.2 ANB ; avec des maintiens de la
  semelle comprimée, des sous-tronçons d'un maintien au suivant, chacun sous un moment CONSTANT égal à son |M_y|max
  (C₁ = 1, C₂ = 0, z_g = 0), et le sous-tronçon qui gouverne (le plus grand M_Ed/M_b,Rd, k_c = 1) décide ;
- le solveur est retenu hors de ce domaine, ou quand la formule le dépasse de plus de 2 % (`GARDE_FORMULE` = 1,02 : une
  formule jusqu'à 2 % au-dessus du M_cr exact peut donc être retenue — charge au milieu sous la semelle basse : +0,95 %
  sur un IPE 300 de 6 m, M_b,Rd +0,46 % ; choix à trancher, § 11.2) ;
- les deux sont toujours calculés et affichés (« M_cr retenu : formule… », « Solveur (poutre entière) : … ») ; dans la
  vérification E-Mb, le seul bloc « M_cr » est celui qui entre dans λ̄_LT — l'autre s'appelle « M_cr,solveur » (audit du
  28/11/2026, BSF-04) ; la note écrit la source retenue (BSF-02) ; (E.1) sans terme de hauteur ni de Wagner s'écrit à deux
  termes (`p_M_cr_E1_simple`, BSF-05) ;
- le C₁ de l'étape 1 de l'annexe D ANB est toujours celui du solveur (M_cr,c/M_cr,0) ;
- (lot DH, K7.1 ; décision du bureau du 16/12/2026) la formule lit M_Ed, le SIGNE du moment — c'est-à-dire son
  domaine — et l'abscisse du plus grand |M| (qui pèse z_g) aux SECTIONS du tronçon que le moteur lui passe (le chercheur
  d'extrêmes, § 9 : ruptures, sommets et racines de V, racines de M ; `ec3_deversement._moments_sections`), jamais sur
  une grille. Entre deux sections, M est monotone : ces lectures sont exactes, et une zone de signe contraire, si courte
  soit-elle, met la formule hors domaine (avant : 400 intervalles ; une zone plus courte que L/400 passait). Un tronçon
  sans ses sections est hors domaine (le solveur, toujours calculé, est retenu).
Le solveur est la référence de CONTRÔLE de la formule.

**Le solveur.** Éléments finis de poutre à deux champs (déplacement latéral v, rotation de torsion φ, fonctions
d'Hermite) :

    Π = ½∫(E·I_z·v″² + E·I_w·φ″² + G·I_t·φ′²)dx + ∫M_y·v″·φ dx − ½∫q·z_g·φ² dx − ½·Σ P_i·z_g,i·φ(x_i)²

z_g > 0 pour une charge vers le bas appliquée au-dessus du centre de cisaillement. Appui à fourche : v = φ = 0.
M_cr = λ_cr·|M_y|max. Par TRONÇON entre deux sections tenues en déplacement latéral ET en torsion ; un maintien d'une
seule semelle est une liaison à l'intérieur du tronçon (v ∓ (h − t_f)/2·φ = 0). Contrôle : formule du NCCI SN003.

**Ce que le moteur fait** (`acier/barre/mcr.py`, `ec3_deversement.py`, lot 3) :
- le solveur est en Python pur (il tourne dans le navigateur) : matrices en bande, décomposition LDLᵀ. Le COMPTE des
  pivots négatifs encadre le premier multiplicateur critique ; dans l'encadrement, la sécante sur le déterminant (le
  produit des pivots) converge en une dizaine de décompositions — la bissection seule en demandait 35. Deux chargements
  proportionnels (1,35·G et 1,00·G ; G et Q de même forme) ont le même M_cr : il n'est calculé qu'une fois — dans UNE
  barre : cette mémoire, dont la clé est arrondie, ne passe plus d'une barre à l'autre (27/12/2026, `mcr.oublier` : elle
  rendait le résultat d'une barre dépendant des barres calculées avant, `docs/site/mesures/2026-12-27_temoin_identite.md`). Mesuré le
  14/11/2026 : 5 millièmes de seconde par moment critique (33 avant), 9 pour la barre neuve de l'écran (80 avant),
  140 pour une poutre continue de trois travées à trois cas (590 avant) — résultats inchangés à 10⁻¹⁰.
  Convention : z vers le haut, φ dans le sens
  direct, u(z) = v − z·φ, donc Π porte **− ∫M_y·v″·φ** (le signe ne compte que pour un maintien d'une seule semelle) ;
- il redonne les sept valeurs R1 du solveur indépendant au centième de kN·m, la formule fermée à 10⁻⁶, la console
  classique (4,013), et « un maintien de la semelle comprimée à mi-portée vaut un maintien complet » (250,95 kN·m) ;
- bouts d'un tronçon : fourche, encastrement, libre (la console) ; maintien d'une semelle : liaison exacte ;
- **un tronçon « fourche – libre »** (un débord, la partie extérieure d'une console tenue par un maintien complet), sans
  maintien ailleurs que sur la fourche, est un MÉCANISME : v = θ·(x − x_f), φ = 0 ne travaille ni dans K ni dans K_g.
  v′ est bloqué au nœud de la fourche, ce qui ôte ce seul mode sans changer λ_cr (Π ne dépend pas de θ ; vérifié : 107,525
  kN·m avec v′ bloqué ou un ressort de 10 à 10⁹ N·mm/rad, solveur indépendant). Avant (audit du 28/11/2026, BSF-01, F1,
  F2) : le compte des pivots tenait aux arrondis — M_cr au hasard du maillage (IPE 300, 2 m : 20,2 à 106,5 kN·m, ou aucun),
  lu « déversement empêché » et E-Mb retiré en silence ; la bissection descendait jusqu'à λ = 0 (F3 : 7 654
  décompositions pour une barre neuve à débord, 178 aujourd'hui). Une recherche franchie sous 10⁻⁹ fois l'estimation de
  départ rend le signal « singulier » ; un tronçon SANS maintien dont aucun moment critique n'est trouvé (ou singulier)
  rend E-Mb « non couvert » (alerte `mcr_introuvable`), jamais « empêché ». Le débord reste calculé SEUL (fourche à
  l'appui) : c'est du côté sûr ; le calculer avec la travée voisine est un choix à trancher (§ 11.2, BSF-04) ;
- mode « efforts imposés » : quatre diagrammes (constant, linéaire ψ, charge répartie, charge concentrée), la charge
  au centre de cisaillement, sur la semelle haute ou sous la basse, DESCENDANTE quand M_y,Ed > 0 ; quand M_y,Ed < 0,
  le sens réel n'est pas connu (une charge de gravité, ou un soulèvement, le seul qui donne ce diagramme entre deux
  fourches) : le module calcule M_cr dans les DEUX sens et garde le plus petit, pour toute section, et l'hypothèse le dit
  en une ligne — À VÉRIFIER (PRS-B, 10 m, charge répartie sous la semelle basse : 628,60 kN·m et non 1 343,80, Ritz
  indépendant ; un laminé : sous la semelle basse comme sur la haute). Le signe change aussi z_j et la semelle comprimée
  d'un PRS monosymétrique ; un diagramme non décrit est pris CONSTANT ;
- un tube rectangulaire relève du cas général (§ 6.3.2.2, courbe d) ; tubes ronds et carrés : pas de déversement ;
- le couple (λ̄_LT,0 ; β) : (0,2 ; 1,0), UN couple (lot A) — NBN EN 1993-1-1 ANB:2018, 6.3.2.3(1) : M_cr calculé sur la
  section brute avec les combinaisons, la distribution réelle des moments et les maintiens, ce que fait le solveur du
  module, maintiens présents ou non ; (0,4 ; 0,75) suppose les maintiens TOTALEMENT ignorés dans M_cr, une option que le
  module n'a pas. Le seuil de 6.3.2.2(4) des tubes lit le même λ̄_LT,0 (0,2). Les clés « sans maintiens » de la table
  sont retirées, et une surcharge qui les nomme est refusée avec son motif ;
- **le M_max de M_cr** (M_cr = λ_cr·M_max ; lot DH, K7.1, 17/12/2026) : le moteur le passe TOUJOURS — le plus grand |M|
  EXACT du tronçon (`moteur._moment_max`, lu aux points du chercheur d'extrêmes, § 9), 1 sous un moment unitaire, |M| d'un
  tronçon des efforts imposés (`troncon_impose` ; le tronçon « charge montante » et `_au_centre` le gardent). Le repli de
  `mcr.moment_critique` quand il manque (« M_max sur 801 points ∪ nœuds du maillage ») n'est donc jamais atteint par le
  moteur : seuls des tests et `tools/comparaison_barres.py` l'appellent sans lui. Il reste tel quel : le chercheur ne peut
  pas y entrer (la fonction ne reçoit qu'une fonction du moment), et M_max n'y fait que mettre à l'échelle (un M_max trop
  petit baisse M_cr, du côté sûr). `tests/test_barre_extremes.py` enveloppe `moment_critique` pendant ses 191 barres et
  rougit sur un appel sans M_max (`tests/test_grilles.py`, JUSTIFIES) ;
- **la quadrature de M_cr** (32 éléments au moins, Gauss à quatre points par élément) : mesurée le 17/12/2026 sur cinq
  barres du JSON exact (ANNEXE_E, CONT_MAINT, DEBORD_MAINT, CONSOLE_V, BIENC8 : 115 moments critiques), chaque appel du
  moteur rejoué à 32, 64 et 128 éléments. L'écart relatif entre 32 et 128 éléments vaut au plus **2,8·10⁻⁵** (CONT_MAINT ;
  1,3·10⁻⁵ pour DEBORD_MAINT, 0,9 à 1,6·10⁻⁶ pour les trois autres), entre 64 et 128 au plus 1,6·10⁻⁶ : il se divise par
  16 environ à chaque doublement (les éléments cubiques), et la borne de M_cr à 32 éléments est donc de **3·10⁻⁵ en
  relatif** — au-delà de 10⁻⁶, sans effet sur un taux écrit au dixième de pour cent (mesure hors suite ; le nombre
  d'éléments n'est pas changé).

**Ce que le lot B a ajouté** (brief v12, § 7.7 et 19.2 ; `ec3_deversement.py`, `mcr.py`, tests 1, 9, 10, 20 et 21
du § 11.5 dans `tests/test_barre_ec3_barre.py`) :
- **k_c reconnu sur tout le tableau 6.6** (`kc_portee`) : une portée seule, tronçon = la portée, sans maintien intérieur,
  sous des charges uniformes sur toute la portée ou des charges à mi-portée seulement — deux appuis 0,94 / 0,86 ;
  bi-encastrée 0,90 / 0,77 ; encastrée-appuyée 0,91 / 0,82 ; et le moment linéaire sur un tronçon de la barre chargée
  entre deux fourches, sans maintien ni charge dedans (`kc_lineaire`, ψ lu sur le diagramme de la combinaison). Tout le
  reste garde k_c = 1 (f = 1) : un encastrement partiel (couples d'extrémité et charge répartie), des charges mêlées
  (cas S1 de SCIA : 1,099), une console, une travée de poutre continue chargée ;
- **la variante (0,4 ; 0,75)** de l'ANB:2018, 6.3.2.3(1), sur demande seulement (`deversement.couple` = « variante ») :
  poutre de bâtiment (`ouvrage`), au moins un maintien présent et TOUS ignorés dans M_cr (`maintiens_negliges`). Le
  module ne l'admet que s'il voit que M_cr ne compte aucun maintien : M_cr du solveur (pas un M_cr donné), aucun
  maintien dans le tronçon, et un tronçon qui va d'un appui à l'autre — la barre chargée le dit pour chaque tronçon
  (`entre_appuis`, faux s'il est borné par un maintien complet), en efforts imposés L_c doit couvrir la barre (la plus
  grande longueur des axes). Ailleurs elle est refusée, avec un motif court (« hors bâtiment », « aucun maintien »,
  « M_cr donné », « maintiens comptés dans M_cr », « portée non donnée »), et (0,2 ; 1,0) s'applique. Un couple par
  défaut changé par surcharge de la table (autre annexe, cas d'essai) s'applique partout, sans ce contrôle : l'alerte
  « couple_hors_anb » le dit ;
- **DÉCISION BUREAU n° 4** : le § 6.3.2.3 décide pour les I et H laminés (`methode_deversement_lamines`, table des
  paramètres) ; le § 6.3.2.2 (tableau 6.4 : courbe a si h/b ≤ 2, b au-delà) est calculé à côté et rendu « pour
  information » (`grandeurs.deversement.information` : χ_LT, M_b,Rd, taux, source). R3 : 0,5838 / 86,22 / 0,797 et
  0,4687 / 69,21 / 0,993. L'affichage à l'écran et dans la note est au lot C ;
- **le contrôle analytique de l'annexe E ANB** : une seule table, celle du moteur (`mcr.py` : `coefficients_annexe_e`,
  `annexe_e`, `kwt` ; § 5.10 pour z_j et C₃) — (E.1), qui redonne (E.8) quand z_j = 0, tableaux E.1 ANB et E.2 ANB pour
  k_z = k_ω = 1, note b (C₁/1,05 si K_ωt ≤ 1, jamais sous 1). Un ψ qui n'est pas une ligne du tableau E.1 ANB : contrôle
  bloqué, le solveur seul (l'équation (E.2) n'est pas employée). Il redonne les sept valeurs R1 de la colonne ANB au
  centième, avec G = 81 000 et avec G = E/2,6. Depuis la mise à jour 1, la formule est retenue dans son domaine
  (DÉCISION BUREAU n° 12, plus haut) ; le solveur est la référence de contrôle ;
- **C₁ de l'annexe D ANB** (étape 1) : M_cr/M_cr,0 du solveur, les charges ramenées au centre de cisaillement (annexe E
  ANB, méthode avancée) — et non k_c⁻² (AC:2009), que l'ANB écarte. Charge centrale : 1,36 au lieu de 1,352.

### 5.7 Flexion composée avec instabilité — § 6.3.3, annexe D ANB (vérifié ; E2 ; lot B)
(6.61) et (6.62) ; méthode 1. Tableau A.2 : moment linéaire C_mi,0 = 0,79 + 0,21ψ + 0,36·(ψ − 0,33)·N_Ed/N_cr,i ;
charge répartie **1 + 0,03**·N_Ed/N_cr,i ; charge concentrée **1 − 0,18**·N_Ed/N_cr,i ; cas général
1 + (π²·E·I_i·|δ_x|/(L²·|M_i,Ed(x)|) − 1)·N_Ed/N_cr,i.

**Ce que le moteur fait** (`acier/barre/ec3_interaction.py`, lot 3) : (6.61) et (6.62) avec tous les facteurs de
l'annexe A (μ, w ≤ 1,5, n_pl, a_LT, C_my, C_mz, C_mLT, b_LT à e_LT, C_yy à C_zz et leurs planchers, k_yy à k_zz ;
facteurs élastiques en classes 3 et 4) ; C₁ = 1/k_c² ; une barre sans déversement possible a λ̄_0 = 0 ; une flexion
déviée SANS effort normal passe par les mêmes expressions ; une barre tendue est prise sans effort normal (du côté
sûr). Une CONSOLE sous effort normal et flexion : (6.61)/(6.62) rendues « non couvert » (lot A, brief § 7.8, DÉCISION
BUREAU n° 9 : aucun C_m ne vaut pour une console) ; N seul et M seul restent vérifiés.

**Lot B : l'annexe D ANB codée en entier** (ANB:2018, 6.3.3(5) : méthode 1 normative, écrite par l'annexe D ANB, prise
comme un tout ; pages 21 à 28 relues) :
- **étape 1** : I_t ≥ I_y → « non susceptible de se déformer par torsion » ; sinon le critère
  λ̄_0 ≤ 0,2·√C₁·[(1 − N_Ed/N_cr,z)·(1 − N_Ed/N_cr,TF)]^¼, avec N_cr,TF = N_cr,T pour une section à deux axes de
  symétrie ((F.4) redonne (F.3)) et C₁ de l'annexe E ANB (§ 5.6) ;
- **étape 2.a** : ni χ_LT ni C_mLT dans (6.61) et (6.62), C_my = C_my,0, C_ij sans b_LT, c_LT, d_LT, e_LT ;
  **étape 2.b** : les formules complètes. La note dit l'étape et sa raison ;
- **C_mi,0 sans borne inférieure** (tableau D.1 ANB ; réponse du propriétaire, brief § 19.1 point 2) : ψ = −1 et
  N_Ed/N_cr = 0,1 donnent 0,5321. Le paramètre « borne_Cmi0 » est retiré de la table (une surcharge qui le nomme est
  refusée). SCIA S2 : (6.61) 0,600 et (6.62) 0,648, comme SCIA (0,60 ; 0,65) — 0,631 et 0,667 avec l'ancienne borne ;
- **C_zz : e_LT DANS le facteur n_pl** (annexe D ANB p. 28 ; AC:2009, modification 35 b). Le moteur gardait l'écriture
  de 2005 (e_LT dehors), plus sévère : quand N_Ed tend vers 0, C_zz tend maintenant vers 1. Effet sur une barre
  comprimée et fléchie autour des deux axes, à l'étape 2.b : k_zz baisse (benchmark 21 : (6.62) 0,986 → 0,873) ;
- **n_pl avec γ_M1** (annexe D ANB) ; si le client fixe γ_M0 ≠ γ_M1, la variante γ_M0 de l'annexe A corrigée est
  calculée et affichée (message, paramètre « npl_gamma » à confirmer) : l'équivalence n'est pas établie. Le message et
  la ligne « pour information » de l'écran écrivent chaque variante avec les décimales qui la DÉPARTAGENT de 1
  (`ec3_interaction.departage`, la règle de `f_ecart`, six décimales de plus au plus ; lot DH, étape 4, T6) : 1,00031
  s'écrit « 1,0003 », jamais « 1,000 » à côté de sa limite ;
- **classes 3 et 4** : w = 1, C_yy = C_zz = 1, C_yz = C_zy = 0,6 — les k_ij sont ceux de l'annexe A sans ses facteurs.

**Tube rond** (24/12/2026, `ec3_interaction._tube_rond`) : dans (6.61) et (6.62), chaque moment va avec le N_cr, le χ et
le C_mi,0 de SON axe. La section n'a pas d'axe, mais les longueurs de flambement et les diagrammes en ont. Un seul
moment : le texte. Deux moments : le plus petit de deux taux, tous deux sûrs (20 000 états refaits à part : jamais sous
le taux d'un seul des deux moments) — les moments séparés (le texte), ou la résultante M_Ed tout entière dans le plan de
plus petit N_cr, avec le plus grand C_mi,0 des deux diagrammes. À longueurs et diagrammes égaux, c'est la résultante,
comme avant : séparés, les moments s'ajouteraient (+ 2 à + 27 %). La même barre tournée de 90° donne le même taux.

**Le benchmark 21 de l'aide de SCIA Engineer** (ECCS N°119, exemple 5 : IPE 500 S235, 3,75 m, N_Ed = 500 kN, flexion
déviée). Sa page n'est pas joignable d'ici ; la recherche en a rendu les données et une partie des résultats. Sont
reproduits : classe 1, N_c,Rd 2 715 kN, M_c,y,Rd 516, M_c,z,Rd 78,9 kN·m, V_pl,z,Rd 814 kN (0,3 %), V_pl,y,Rd 912 kN
(1 %, avec A − h_w·t_w ; le module prend 2·b·t_f depuis le lot A, DÉCISION BUREAU n° 3 : 868,3 kN) ; μ_y 1,00, w_y 1,138, μ_z 0,937, w_z 1,5, C_mz,0 0,771, M_cr,0 899 kN·m, λ̄_0 0,757, a_LT 0,998 (0,2 %).
Lot B : les six facteurs du brief qui dépendent du diagramme de M_y, avec M_y = 200 kN·m sous une charge concentrée à
mi-portée — diagramme DÉDUIT de C_my,0 = 0,999 = 1 − 0,18·N_Ed/N_cr,y, à vérifier sur la page (Q8) : C_my,0, b_LT et
C_yy au chiffre près ; c_LT, d_LT, e_LT 1,8 à 2,0 % au-dessus (tous ∝ 1/χ_LT : ils impliquent χ_LT ≈ 0,826 dans la
référence, le module prend 0,811 : § 6.3.2.3, courbe c, f avec k_c = 0,86). Ce 0,826 reste à expliquer (règle 7) :
aucune lecture essayée ne le donne — § 6.3.2.2 courbe b 0,812 ; § 6.3.2.3 courbe b avec f 0,836 (k_c = 0,94) et
0,870 (0,86) ; couple (0,4 ; 0,75) courbe c 0,857 (k_c = 1) et 0,919 (0,86) ; un extrait de la page dit que la référence prend le
cas général du déversement en méthode 1 (À VÉRIFIER, Q8). Le test les tient à ± 3 %, sans borne basse. χ_z 0,644,
λ̄_y 0,195, λ̄_z 0,927 et les courbes a / b de la référence sont aussi reproduits. Les taux de la référence manquent.
L'annexe D ANB est recalculée d'une traite dans le test, pour neuf barres, à 10⁻⁹ (plus un tronçon court en étape 2.a
avec χ_LT < 1, et un HEB 200 court dont λ̄_0 tombe entre les limites avec et sans le facteur (1 − N_Ed/N_cr,TF)).

### 5.8 Les paramètres nationaux (une seule table dans le moteur : `acier/barre/parametres.py`)

Cette table est une COPIE NOMMÉE de `acier/barre/parametres.py` (`PARAMETRES`, la source unique) : `tests/test_barres_revue.py`
la compare ligne pour ligne, et `python3 tools/comparaison_barres.py --parametres` la réécrit. Ne pas l'éditer à la main.

<!-- parametres.py : debut (tools/comparaison_barres.py --parametres) -->
| Clé | Grandeur | Valeur | Statut | Source |
|---|---|---|---|---|
| `gamma_M0` | γ_M0 | 1 | pointé | NBN EN 1993-1-1 ANB:2018, 6.1(1)B (bâtiments) |
| `gamma_M1` | γ_M1 | 1 | pointé | NBN EN 1993-1-1 ANB:2018, 6.1(1)B (bâtiments) |
| `gamma_M2` | γ_M2 | 1,25 | pointé | NBN EN 1993-1-1 ANB:2018, 6.1(1)B (bâtiments) |
| `E` | E | 210 000 | pointé | EN 1993-1-1 § 3.2.6(1) |
| `G` | G | 81 000 | pointé | EN 1993-1-1 § 3.2.6(1), valeur arrondie |
| `lambda_LT0_avec_maintiens` | λ̄_LT,0 | 0,2 | pointé | NBN EN 1993-1-1 ANB:2018, 6.3.2.3(1) : M_cr avec les combinaisons, la distribution réelle des moments et les maintiens |
| `beta_avec_maintiens` | β | 1 | pointé | NBN EN 1993-1-1 ANB:2018, 6.3.2.3(1) : M_cr avec les combinaisons, la distribution réelle des moments et les maintiens |
| `lambda_LT0_variante` | λ̄_LT,0 (variante) | 0,4 | pointé | NBN EN 1993-1-1 ANB:2018, 6.3.2.3(1) : poutre de bâtiment, maintiens totalement ignorés dans M_cr |
| `beta_variante` | β (variante) | 0,75 | pointé | NBN EN 1993-1-1 ANB:2018, 6.3.2.3(1) : poutre de bâtiment, maintiens totalement ignorés dans M_cr |
| `methode_deversement_lamines` | méthode de déversement des I et H laminés | « 6.3.2.3 » | **décision n° 4** (variante : « 6.3.2.2 ») | NBN EN 1993-1-1 ANB:2018, 6.3.2.2(2) et 6.3.2.3 : DÉCISION BUREAU n° 4, § 6.3.2.3 par défaut |
| `prs_soudee_equivalente` | I soudé (PRS) « section soudée équivalente » | non | **décision n° 10** (variante : oui) | EN 1993-1-1 § 6.3.2.3(1) : laminés et sections soudées dites équivalentes (équivalence non définie) ; DÉCISION BUREAU n° 10 |
| `eta1_ame` | η₁ de l'interaction (7.2), EN 1993-1-5 | « elastique » | **décision n° 1** (variante : « plastique ») | EN 1993-1-5 § 7.2 : η₁ élastique (défaut) ; plastique en classes 1 et 2 (commentaire JRC EUR 22898) — DÉCISION BUREAU n° 1 |
| `contact_inconnu` | contact d'extrémité inconnu (type (c)) pris pour | « non » | **décision n° 2** (variante : « oui ») | EN 1993-1-5 § 6, (6.10) : contact inconnu, verdict sur s_s = 0 (défaut ; commentaire JRC EUR 22898, p. 79) — DÉCISION BUREAU n° 2 |
| `avy_lamine` | A_v,y d'un I ou H laminé | « 2btf » | **décision n° 3** (variante : « A_moins_hwtw ») | EN 1993-1-1:2022 § 8.2.6(3)b) : 2·b·t_f (défaut) ; variante A − h_w·t_w (6.2.6(3) e)) — DÉCISION BUREAU n° 3 |
| `console_NM` | console en flexion composée (N + M), § 6.3.3 | « non_couvert » | **décision n° 9** (variante : aucune) | EN 1993-1-1 § 6.3.3, annexe D ANB : aucun C_m pour une console — non couvert (défaut v1) ; méthode à fixer par le bureau (À VÉRIFIER) — DÉCISION BUREAU n° 9 |
| `ame_classe_3` | âme de classe 3 (I soudé, PRS, flexion d'axe fort) | « classe_2_efficace » | **décision n° 11** (variante : « elastique ») | NBN EN 1993-1-1:2005 § 5.5.2(11) et § 6.2.2.4 (ANB:2018 sans modification) : classe 2 efficace (défaut) ; variante élastique — DÉCISION BUREAU n° 11 |
| `mcr_retenu` | M_cr retenu | « annexe_E » | **décision n° 12** (variante : « solveur ») | NBN EN 1993-1-1 ANB:2018, annexe E, (E.1) : formule par tronçon (défaut) ; solveur du module (méthode avancée) — DÉCISION BUREAU n° 12 |
| `methode_interaction` | méthode du § 6.3.3 | « annexe_D_ANB » | pointé | NBN EN 1993-1-1 ANB:2018, 6.3.3(5) : méthode 1 normative, écrite par l'annexe D ANB (prise comme un tout) |
| `npl_gamma` | γ_M de n_pl quand γ_M0 ≠ γ_M1 | « gamma_M1 » | **à confirmer** | annexe D ANB : γ_M1 (appliqué) ; annexe A corrigée par l'AC:2009 : γ_M0 (affiché) — équivalence non établie |
| `eta` | η | 1 | pointé | NBN EN 1993-1-5 ANB:2011, 5.1(2), note complémentaire : I et H laminés, tubes |
| `eta_soude` | η (section soudée) | 1,2 | pointé | NBN EN 1993-1-5 ANB:2011, 5.1(2) : sections soudées (PRS, I, caissons) jusqu'au S460 |
| `gamma_G_sup` | γ_G,sup | 1,35 | pointé | NBN EN 1990 ANB:2021, tableau A1.2(B), CC2 |
| `gamma_G_inf` | γ_G,inf | 1 | pointé | NBN EN 1990 ANB:2021, tableau A1.2(B), CC2 |
| `gamma_Q` | γ_Q | 1,5 | pointé | NBN EN 1990 ANB:2021, tableau A1.2(B), CC2 (0 si favorable) |
| `xi` | ξ | 0,85 | pointé | NBN EN 1990 ANB:2021, tableau A1.2(B), (6.10b) |
| `xi_geotechnique` | ξ (application géotechnique) | 1 | pointé | NBN EN 1990 ANB:2021, tableau A1.2(B), (6.10b) : application géotechnique (brief § 5) |
| `psi_A` | ψ, catégorie A | 0,7 ; 0,5 ; 0,3 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_B` | ψ, catégorie B | 0,7 ; 0,5 ; 0,3 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_C` | ψ, catégorie C | 0,7 ; 0,7 ; 0,6 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_D` | ψ, catégorie D | 0,7 ; 0,7 ; 0,6 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_E` | ψ, catégorie E | 1 ; 0,9 ; 0,8 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_F` | ψ, catégorie F | 0,7 ; 0,7 ; 0,6 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_G` | ψ, catégorie G | 0,7 ; 0,5 ; 0,3 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_H` | ψ, catégorie H | 0 ; 0 ; 0 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_neige` | ψ, neige | 0,5 ; 0 ; 0 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 (neige, altitude ≤ 1 000 m) |
| `psi_vent` | ψ, vent | 0,6 ; 0,2 ; 0 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 |
| `psi_temperature` | ψ, température | 0,6 ; 0,5 ; 0 | pointé | NBN EN 1990 ANB:2021, tableau A1.1 (température hors incendie) |
| `psi0_courte_duree` | ψ₀ de courte durée | 0,3 | pointé | NBN EN 1990 ANB:2021, tableau A1.1, note 3 |
<!-- parametres.py : fin -->

Hors de la table, pour mémoire : le facteur f et le tableau 6.6 (§ 6.3.2.3(2)) — formule de l'EN, tableau complet,
normatifs (ANB:2018, 6.3.2.3(2)) ; la borne inférieure de C_mi,0 — aucune, clé retirée au lot B (`parametres.RETIREES`,
tableau D.1 ANB) ; le ψ₀ de l'exécution et des machines — une donnée de la barre, saisie, sans défaut (tableau A1.1 ANB,
notes 1 et 2) ; la combinaison de la méthode ELS — G + ΣQ, tout à 100 % (brief § 13.2 point 5, tranché : Q4).

Les DÉCISIONS BUREAU (n° 1, 2, 3, 4, 9, 10) ont UN statut dans la table (`DECISION`) et une entrée {valeur par défaut,
variante, valeurs admises, point du § 13.2, source} ; chaque moteur lit la sienne par `parametres.jeu()` — changer le
défaut dans la table change le verdict, l'autre variante est rendue à côté (`tests/test_barre_moteur.py`, mutations du
lot C). `parametres.decisions()` les rend dans l'ordre de leur numéro (ce que la note imprime, C5). Le seuil de 95 %
(n° 7) n'y est pas : c'est celui du site (`acier/garde_corps/membres.SEUIL_ATTENTION`, lu par `api_web/commun.py` et la
note). `tests/test_barres_revue.py` garde qu'aucun défaut de décision n'est écrit en dur hors de la table.

« À pointer » (plus aucune entrée depuis le lot C : les trois annexes belges sont lues, brief § 13.1) : la valeur de l'EN,
connue, restait à lire sur le texte belge. « À CONFIRMER » : la valeur change un résultat et sa source n'est pas le
texte — elle est imprimée comme telle dans la note ; il n'en reste qu'un, n_pl (`tests/test_barre_combinaisons.py`).

**Les combinaisons, telles que le moteur les écrit** (`acier/barre/combinaisons.py` ; lot 5, puis lot C, C2) : pour
chaque ARRANGEMENT des cas variables (chacun présent ou absent), chaque JEU de γ_G et chaque nature en tête parmi les
présentes ; et, pour les charges d'exploitation, chaque DISPOSITION défavorable, travée par travée (ci-dessous) :

- **(6.10)**, le défaut : Σ γ_G·G + 1,5·Q₁ + Σ 1,5·ψ₀·Q_i ;
- **(6.10a) et (6.10b)**, l'option « 6.10ab » : (6.10a) 1,35·G_sup + Σ 1,5·ψ₀·Q_i (toutes les variables à ψ₀ ; Q₁,
  l'accompagnement principal, à son ψ₀,₁) ; (6.10b) ξ·1,35·G_sup + 1,5·Q₁ + Σ 1,5·ψ₀·Q_i ; G_inf = 1,00 dans les deux ;
  ξ = 1,00 en géotechnique. Les deux sont versées : l'enveloppe garde la plus défavorable. Sans action variable,
  (6.10b) vaut ξ fois (6.10a) sur les G défavorables : elle n'est pas versée.
- Les cas d'une MÊME nature sont une seule action disposée librement : en tête, ils reçoivent tous γ_Q.
- **Une charge d'exploitation, travée par travée** (24/12/2026, `acier/barre/dispositions.py`) : EN 1991-1-1, 6.2.1(1)P —
  l'exploitation d'un plancher ou d'un toit (catégories A à H) est une action libre, placée au plus défavorable. Chaque
  charge d'exploitation est coupée aux appuis ; chaque travée et chaque débord en porte un morceau, présent ou absent,
  dans la même action : un seul γ_Q, un seul ψ₀, la même déclaration de courte durée ; l'effort normal du cas l'accompagne
  dès qu'un morceau est là. Le nom dit les travées chargées : « 1,35·G + 1,5·Q (L1, L3) » ; toutes chargées, « 1,35·G +
  1,5·Q ». Les réactions d'un cas restent celles du cas entier. Une barre d'une seule travée, une charge sur une seule
  travée, la neige, le vent : rien ne change. Option « Q d'un bloc » (`combinaisons["exploitation_bloc"]`, éteinte par
  défaut, à l'écran seulement quand elle compte) : une charge qui ne se sépare pas, présente partout ou nulle part ; la
  note l'écrit.
- **Les dispositions se cherchent par superposition**, sans énumérer les 2ⁿ − 1 : dans une section, le plus grand M, V, R
  ou f porte les morceaux qui l'augmentent, et eux seuls ; leur signe ne change qu'aux racines de M, de V et, pour la flèche,
  de f, exactes. Cinq
  travées et deux débords : 16 dispositions au lieu de 127. Une disposition n'est vérifiée que là où elle est la plus
  défavorable (une section ; un tronçon, à son plus grand ou à son plus petit moment ; une réaction ; la flèche d'une
  travée) ; les cas entiers le restent partout. Contre l'énumération complète, 130 barres au hasard (1 à 4 travées,
  débords, charges partielles et triangulaires, neige, deux catégories, (6.10a)/(6.10b)) : mêmes extrêmes, mêmes
  verdicts, taux égaux à 0,2 % près (le déversement et (6.61)/(6.62) ne sont pas linéaires). Temps d'un calcul (CPU, 24/12/2026, avant →
  après) : 3 × 6 m, 26 → 65 ms ; cinq travées et deux débords, 61 → 198 ms ; la liste de 23 IPE, 0,9 → 2,7 s et 2,5 →
  7,1 s ; la barre la plus lourde (cinq travées, deux débords, trois sources permanentes, quatre natures), 18 → 25 s ; une
  travée : inchangé. L'énumération complète aurait demandé 0,3 s pour UN calcul de 3 × 6 m, 1 s pour quatre travées.
- **γ_G par source** (`À VÉRIFIER`) : chaque cas permanent est une source, γ_G,sup ou γ_G,inf indépendamment (le
  côté sûr ; le texte de l'EN 1990 n'est pas lu) — un G défavorable sur une travée (ou un débord), un G favorable sur
  l'autre. Deux cas de même répartition (charges proportionnelles, aux mêmes abscisses et niveaux : le poids propre et
  un G réparti sur toute la barre) font une source : mêlés, leurs γ donneraient les mêmes efforts multipliés par un
  facteur compris entre les deux extrêmes. Continue de deux travées de 5 m, G₁ = G₂ = 10 kN/m : « 1,35·G1 + G2 »
  donne 25,826 kN·m en travée 1, contre 23,730 pour 1,35·(G₁ + G₂).
- **Règle belge de courte durée** (note 3 du tableau A1.1 ANB), mise en œuvre RESTREINTE du brief § 5 : seules la
  neige et le vent reçoivent ψ₀ = 0,3 — derrière l'autre, d'office ; derrière une action déclarée « de courte durée »
  (tous les cas présents de sa nature) ; « derrière » : en tête dans (6.10) et (6.10b), accompagnement principal dans
  (6.10a). Une charge d'exploitation ou une température d'accompagnement garde le ψ₀ du tableau. Option « règle
  désactivée » : le tableau partout. Quand deux actions de courte durée suivent une action de longue durée, la
  combinaison porte « limite » et la note le dit.
- **Exécution, machines** : ψ₀ saisi par cas, sans défaut ; demandé seulement quand il sert (le cas accompagne une
  autre nature, ou l'expression est (6.10a)). S'il manque alors, `combinaisons.elu` lève `AFournir` (« ψ₀ à fournir »),
  que le moteur et l'âme rendent en statut « bloqué » (`combinaisons.statut_refus`, lu par `moteur.py` et `ame.py` ;
  intégration du lot C) : l'Eurocode 3 et l'âme « bloqué », la raison en une ligne, la comparaison « bloqué », la
  méthode ELS (qui ne lit pas ψ₀) calculée et jugée — jamais une exception (elle arrêtait l'écran et la construction
  du site ; le contrôle : `tests/test_barre_combinaisons.py`, « de bout en bout »). Non saisi et sans emploi (l'exécution seule, en (6.10)) : les hypothèses
  disent « non saisi, sans emploi ici ». Un ψ₀ saisi sur une autre nature ne sert pas. À la saisie, l'écran contrôle
  par `combinaisons.controler`, où un ψ₀ manquant n'est pas un refus (le calcul est bloqué, la saisie reste libre).
- **Limites** : au plus quatre NATURES variables (le nombre de cas : `entree.CAS_MAX` = 6). Au plus 512 combinaisons
  ELU quand il y a plusieurs sources permanentes (une seule est toujours admise) : au-delà, la barre est refusée
  (« au plus k cas permanents de répartitions différentes »), jamais une combinaison abandonnée en silence. Ce budget
  compte des combinaisons, pas du temps, et aucune barre que l'écran admet ne l'atteint (six cas et le poids propre :
  573 au plus, à une source ; 439 à trois) — un budget en temps, ou γ_G,sup et γ_G,inf mêlés seulement là où cela
  peut gouverner, est une décision du propriétaire (`À VÉRIFIER`, mesures ci-dessous).
- **Noms** : « 1,35·G + 1,5·Q » — plusieurs cas permanents au même γ s'écrivent « G » (chacun sinon : « 1,35·G1 +
  G2 ») ; « (6.10a) » ou « (6.10b) » en suffixe ; le facteur s'écrit à deux décimales (1,1475 → « 1,15 »).
  `combinaisons.hypotheses(options, cas)` rend les lignes de la note, une chacune.

Mesures (17/11/2026, CPython, `moteur.verifier`) — nombre de combinaisons ELU, quatre natures (Q, neige, vent,
température), un cas chacune :

| Sources permanentes | (6.10) | (6.10a)/(6.10b) |
|---|---|---|
| 1 | 65 | 109 |
| 2 | 131 | 219 |
| 3 | 263 | 439 |
| 4 | refusée (527) | refusée (879) |

Six cas variables de quatre natures, une source : 321 et 537 ; la barre la plus lourde que l'écran admet : 573
((6.10a)/(6.10b), une source, six cas de quatre natures). Continue HEA 200 de 5 × 5 m, quatre natures — la plus
défavorable de deux séries de mesures (17/11/2026) : deux sources, 3,9 s en (6.10) et 7,5 s en (6.10a)/(6.10b) ; trois
sources, 8,1 s et 15,5 s ; la barre à 573 combinaisons, 16,9 s (avant le lot C : 65 combinaisons, 2,0 s). Le seuil du
plan (deux fois le temps du lot B) est dépassé ; le navigateur est plus lent et le sélecteur multiplie ce temps par le
nombre de profilés essayés. Sélecteur d'une barre de 6 m, poids propre + G réparti et ponctuel (deux sources) : 1,1 → 2,5 s ;
la barre neuve (une source) : inchangée (0,6 s).

Méthode ELS : G + ΣQ à 100 % pour chaque arrangement (décision du bureau du 16/11/2026, brief § 13.2 point 5), et pour
chaque disposition des charges d'exploitation.

### 5.9 EN 1993-1-5 : âme et raidisseurs (vérifié ; en service depuis le lot 4)

**Le texte** (EN 1993-1-5:2006 ; η = 1,20 jusqu'au S460 dans l'EN — la NBN EN 1993-1-5 ANB:2011, 5.1(2), le réserve aux
sections soudées : 1,00 pour les laminés et les tubes, lot A). Voilement par cisaillement (§ 5 : à vérifier si
h_w/t_w > 72·ε/η ; V_bw,Rd = χ_w·f_yw·h_w·t/(√3·γ_M1) ; λ̄_w = h_w/(86,4·t·ε) avec des raidisseurs aux seuls appuis ;
χ_w du tableau 5.1 ; V_bf,Rd ; k_τ = 5,34 + 4·(h_w/a)² si a/h_w ≥ 1, sinon 4 + 5,34·(h_w/a)²). Âme sous une force
concentrée (§ 6 : types (a), (b), (c) ; k_F ; F_cr = 0,9·k_F·E·t_w³/h_w ; m₁ = f_yf·b_f/(f_yw·t_w) ; m₂ = 0,02·(h_w/t_f)²
si λ̄_F > 0,5 ; l_y ; l_e = k_F·E·t_w²/(2·f_yw·h_w) ≤ s_s + c — le facteur 2 est celui du texte (6.13) ; λ̄_F ;
χ_F = 0,5/λ̄_F ≤ 1 ; F_Rd = f_yw·χ_F·l_y·t_w/γ_M1 ; s_s ≤ h_w). Interactions (§ 7.1 ; § 7.2 : η₂ + 0,8·η₁ ≤ 1,4).
Voilement induit par la semelle (§ 8). Raidisseurs (§ 9 : section efficace — les plats et 15·ε·t_w d'âme de chaque
côté ; flambement sur 0,75·h_w, courbe c ; I_T/I_p ≥ 5,3·f_y/E ; raidisseurs intermédiaires I_st, N_st).

**Ce que le moteur fait** (`acier/barre/ec3_ame.py`, `raidisseurs.py`, `ame.py` ; lot 4). Un TROISIÈME bloc de
résultats, « âme », à côté des deux méthodes, et TOUJOURS calculé — sous les combinaisons ELU (6.10) de la barre
chargée, quelle que soit la méthode cochée : la méthode ELS ne traite rien de tout cela (§ 4.6).

- **Voilement par cisaillement** (« A-Vb »), dans chaque section à vérifier de chaque combinaison, dès que l'âme est
  élancée : V_Ed ≤ V_bw,Rd. Du côté sûr : pas de raidisseur intermédiaire, montant d'extrémité NON rigide
  (χ_w = 0,83/λ̄_w), la contribution des semelles V_bf,Rd négligée. Un tube carré ou rectangulaire a deux âmes. Puis
  l'interaction (7.1) (« A-VbM ») quand V_Ed > 0,5·V_bw,Rd et M_Ed > M_f,Rd — vérifiée dans toutes les sections, même à
  moins de h_w/2 d'un appui (du côté sûr) ; sous un effort normal, ou pour un tube, elle est rendue « non couvert ».
  Avec η = 1,00 des laminés (lot A), 55 couples profilé – nuance du catalogue ont une âme élancée en S235, S355 et S460
  (60 avec le S275) : l'IPE 750x134 en S355, des IPE, IPE A, HEA, HEAA et HL hauts en S460, des tubes minces — 147 avec
  η = 1,20 (170 avec le S275 ; 150 avant le lot A, avec l'ancienne f_y et un seul ε) — compté le 16/11/2026 sur la table
  actuelle (`ec3_section.lire` puis `ec3_ame.elancement`, ε de l'âme, sur tout le catalogue).
- **Les LIEUX** où une force appuie sur l'âme : chaque APPUI simple où la barre est POSÉE (la réaction pousse la semelle
  basse) ; chaque CHARGE PONCTUELLE qui pousse la semelle où elle est posée (vers le bas sur la semelle haute, vers le
  haut sous la semelle basse) ; chaque charge RÉPARTIE ou triangulaire plus courte que l'âme (h_w ; 24/12/2026) : la même
  force, sa résultante, à son centre, sur sa longueur (s_s) — des charges réparties bout à bout, de même valeur, n'en font
  qu'une. Un appui « par l'âme » (platine, cornières, gousset), une charge appliquée au centre de
  cisaillement, un encastrement n'appuient sur aucune semelle : ils ne sont pas des lieux, et les hypothèses le disent.
  Les charges ponctuelles de plusieurs cas à la même abscisse sont UNE force (la plus courte de leurs longueurs
  d'appui) ; une charge qui couvre l'axe d'un appui partage son lieu.
- **Au droit d'un appui** (24/12/2026) : dès que les longueurs chargées se recouvrent, |x_P − x_A| < (s_s,P + s_s,A)/2 — avant,
  à la même abscisse à 10⁻⁶ m près : un millimètre d'écart, et la force qui traverse l'âme n'était plus vue. Cette force, la
  plus petite des deux, est vérifiée à l'appui en type (b), sur la plus courte des longueurs ; V se lit de part et d'autre de
  l'ensemble (entre l'appui et la charge, la force va droit dans l'appui), M est le plus grand entre ses bouts. Tant que la
  charge couvre l'axe de l'appui, elle partage son lieu : un raidisseur d'appui est sous elle. Sinon elle garde le sien, en
  type (a) : le raidisseur qu'elle demande est sous ELLE ; la fourche de l'appui la tient. Une longueur NON SAISIE n'exclut pas
  le recouvrement : elle compte ici pour h_w, la plus grande que lise la norme (§ 6.3(1)), et la force transmise se vérifie à la
  borne s_s = 0 — si elle ne passe pas, « s_s à saisir » (ou « s_s de la charge voisine »). Au-delà, jusqu'à h_w de l'appui (le
  voilement d'une plaque par éléments finis : + 16 % à h_w/2, + 52 % à h_w), la force est vérifiée en type (a) et une ligne le
  dit : « Charge à 4,25 m, proche de l'appui B : choisir le type b ou prévoir un raidisseur. » Un mode d'introduction déclaré
  (a, b, c) garde la charge à son lieu, sans cette ligne. L'effort tranchant entre l'axe de l'appui et celui de la charge reste
  compté dans la barre (E-Vz, H-TAU), même à un millimètre : du côté sûr.
- **Le TYPE** (figure 6.1) se déduit de la géométrie — il n'est pas saisi : (c) près d'un bout de la barre, tant que
  2 + 6·(s_s + c)/h_w < 6, c étant la distance du bout de la barre au bord de la longueur chargée (le débord saisi,
  pour un appui de rive) ; (a) ailleurs ; (b), en plus, pour la force qui passe d'une semelle à l'autre quand un lieu
  est chargé des deux côtés (la plus petite des deux forces, la plus courte des deux longueurs d'appui).
- **La longueur d'appui rigide s_s** se saisit — pour les appuis (une valeur pour la barre, avec le débord c en rive),
  et pour chaque charge ponctuelle. Elle n'est jamais supposée (brief § 8.2) : « non saisie » (None) n'est pas 0 saisi —
  elle est prise à sa borne, et dite (ci-dessous).
- **s_s ou c NON SAISI** (champ vide : « borne 0 » ; brief § 8.3, point 5, À VÉRIFIER) : calcul à la borne 0, sous F_Rd
  réel (balayage). Tout passe : « sans raidisseur (… : borne prudente) » ; sinon « décision impossible : … à saisir », taux
  à la borne.
  (Seul est demandé ce dont dépend ce qui ne passe pas : le critère 6.2.1(5) ne lit que s_s, et le prend, s_s vide, au pire de
  0 et h_w. Une note du site d'avant le lot B — sans la clé « zero_saisi » — est relue avec ses 0 « non saisis ».)
- **DÉCISION IMPOSSIBLE** — le lieu est « non couvert », jamais « pas de raidisseur », une ligne par manque en pied du
  bloc, son taux donné pour information : s_s ou c quand la borne ne passe pas ; le MAINTIEN latéral de la semelle
  chargée (§ 6.1(1) : la section 6 la suppose tenue), qui n'a pas de borne — tenue à un appui (une fourche), ou par un
  maintien « complet » ou de cette semelle au droit de la force (à son abscisse, ou sous sa longueur d'appui) ; quand elle n'est pas comprimée partout, l'autre aussi ; pour
  un raidisseur sous une charge, les DEUX semelles (longueur 0,75·h_w, § 9.4(2)). Seul le maintien manque : le fait, le taux
  des vérifications (faites comme si elle était tenue) et le remède, en une ligne — « Semelle haute sans maintien
  (EN 1993-1-5, 6.1(1)) — 37 % si elle est tenue ; ajouter un maintien (À VÉRIFIER). » ; au-delà de 100 %, « ajouter un maintien
  complet et un raidisseur » ; la ligne du lieu le dit sans le taux, que sa pastille donne (règle prudente gardée ; le brief
  § 11.3 dit « pas de raidisseur » pour R2 : À TRANCHER). Le raidisseur d'appui d'une âme élancée (§ 5.1(2)) est dû
  quelles que soient les données. Barre neuve : « s_s à saisir » (157 % à la borne, critère 6.2.1(5)) ; à
  s_s = 100 mm, sans raidisseur (22 %, c = 0 : borne). R2 : appuis sans raidisseur (borne, 61 %) ; sous la charge, sans
  maintien à mi-portée, la ligne ci-dessus (37 %) ; avec un maintien à 3 m, sans raidisseur.
- **La résistance de l'âme** (lot A) : F_Rd = f_y·χ_F·l_y·t_w/γ_M1 avec la f_y de CALCUL de la section ; λ̄_F avec la f_y
  de l'âme selon t_w. Les DEUX branches de m₂ (m₂ = 0,02·(h_w/t_f)², cohérente si λ̄_F > 0,5 ; m₂ = 0, si λ̄_F ≤ 0,5) sont
  calculées : quand les deux sont cohérentes, la plus PETITE F_Rd est retenue, et dite (brief § 8.2). Type (c) : le
  CONTACT d'extrémité est « inconnu » (DÉCISION BUREAU n° 2) — s_s = 0 dans (6.10) seulement, k_F et le plafond de l_e
  gardent s_s ; la variante avec contact est donnée pour information (IPE 300, s_s = 100 mm, c = 0 : 199,8 kN, 248,9 kN
  avec contact).
- **L'âme seule**, par lieu et par combinaison : η₂ = F_Ed/F_Rd (« A-Lnn-F » ; « A-Lnn-B » pour la force transmise),
  puis, dès qu'un moment ou un effort normal s'y trouve, (η₂ + 0,8·η₁)/1,4 ≤ 1 (« A-Lnn-FM ») avec η₁ ÉLASTIQUE —
  |N|/(f_y·A) + |M|/(f_y·W_el), A_eff et W_eff en classe 4 (Q10) — la classe prise sous le N et le M de l'occurrence
  (l'IPE 400 est de classe 3 en compression pure, de classe 1 sous un moment).
- **LA DÉCISION**, lieu par lieu : « sans raidisseur », avec les taux ; ou « raidisseur » dès qu'une combinaison dépasse
  η₂ = 1 ou l'interaction — et à chaque appui posé d'une âme élancée au cisaillement (§ 5.1(2)). La raison est écrite
  (« Sans raidisseur : F_Ed = 675,0 kN > F_Rd = 585,2 kN » ; ou le critère 6.2.1(5) d'une semelle tendue).
- **Le raidisseur** : une paire de plats symétriques, sur toute la hauteur de l'âme. Épaisseur : la première de 8, 10,
  12, 15, 20 mm qui porte la plus grande force du lieu. Largeur : la demi-semelle (b − t_w)/2 au plus, au pas de 5 mm,
  réduite tant que le plat est trop élancé pour son épaisseur (b_s/t_s ≤ 14·ε ; I_T/I_p ≥ 5,3·f_y/E — c'est la torsion qui
  décide : b_s/t_s ≤ 12,97 en S235). Chanfrein : le congé du profilé, arrondi à 5 mm vers le haut (un IPN : r₁ = t_w).
  Deux vérifications : l'ÉCRASEMENT au contact de la semelle, plats moins chanfreins (« A-Lnn-R » : F_Ed ≤ A_c·f_y/γ_M0)
  — c'est lui qui dimensionne sur un laminé — et le FLAMBEMENT hors du plan de l'âme (« A-Lnn-Rb » : la section en
  croix, 15·ε·t_w d'âme de chaque côté dans la limite de l'âme disponible — le bout de la barre, la moitié de la
  distance au raidisseur voisin —, longueur 0,75·h_w, courbe c). Le raidisseur d'appui d'une âme élancée doit aussi
  avoir la rigidité d'un appui (I_st ≥ 0,75·h_w·t_w³). Il porte TOUTE la force ; il est de la nuance de la barre, chaque
  plat à la f_y de SON épaisseur (lot A : 20 mm en S235 → 225) ; la section en croix est calculée à min(f_y des plats ;
  f_y de l'âme), 15·ε·t_w avec l'ε de l'âme ; l'écrasement au contact, et 14·ε, gardent la f_y du plat.
- **Voilement induit par la semelle** (§ 8), avec k = 0,4 (du côté sûr) et f_y des semelles : aucun I du catalogue ne le
  dépasse, même en S460 ; une ligne d'hypothèse le dit, la vérification « A-S » ne paraît que s'il est dépassé. Semelles
  inégales (PRS) : la plus grande des deux aires (NBN EN 1993-1-5 ANB:2011, 8(2)).
- **Les PRS en I** (lot B ; section selon le contrat de `acier/barre/prs.py`) : section soudée, donc η = 1,20 partout, même
  quand les bords des semelles ne sont pas saisis ; h_w = l'âme saisie entre semelles ; b_f et t_f de la semelle CHARGÉE
  (m₁, m₂, l_y) ; force transmise (type b) : la semelle qui donne la plus petite F_Rd (choix prudent déclaré) ; M_f,Rd
  (§ 7.1) : la plus petite semelle EFFICACE sur le bras entre plans moyens, et M_pl,Rd avec la semelle comprimée efficace
  et l'âme entière (§ 7.1(1)) — la semelle comprimée de classe 4 y entre réduite, ρ de la console uniformément comprimée,
  le c de la classification (`ec3_ame.semelle_efficace`, `module_plastique_efficace` ; audit du 28/11/2026, BSF-02 : les
  semelles brutes écartaient l'interaction à tort — PRS 400×12 / 1200×8 / 400×12 S355, M 1 950, V 740 kN : aucune A-VbM →
  107,0 %, M_f,Rd 2 065 → 1 591,4 kN·m) ; raidisseur : chanfrein qui dégage le cordon (a·√2),
  largeur sur la plus étroite semelle. PRS-A : h_w/t_w = 36,0 ≤ 72·ε_w/η = 48,82.
- **Semelle chargée comprimée ou tendue** (lot B ; § 7.2(2)) : σ_x = N/A + M·z/I au plan moyen de la semelle chargée
  (compression positive). Comprimée : l'interaction (7.2). Tendue : pas d'interaction — le critère 6.2.1(5) de
  l'EN 1993-1-1 à la jonction âme-semelle (« A-Lnn-EL »), avec σ_x, σ_z,Ed = F_Ed/(s_e·t_w), s_e = s_s + 2·t_f
  (§ 3.2.3, z = 0) et τ = V·S_f/(I_y·t_w). σ_x nulle ou de signes mêlés (un appui d'extrémité) : les deux, le plus
  défavorable retenu. Le critère décide aussi le raidisseur : à un appui d'extrémité avec s_s = 0 SAISIE,
  σ_z,Ed = F/(2·t_f·t_w) — l'IPE 300 de la barre neuve (44,4 kN) demande un raidisseur (critère 1,57) ; avec
  s_s = 100 mm, non (6 %). σ_z,Ed garde s_s même sans contact d'extrémité établi (le brief ne met s_s = 0 que dans
  (6.10), « les autres paramètres inchangés » — À VÉRIFIER).
- **Seuil de résistance locale** (lot B) : à M_Ed imposé, min(F_Rd ; (1,4 − 0,8·η₁)·F_Rd) — R4 : 380,08 kN (η₁
  élastique), 387,76 kN (η₁ plastique) ; une phrase dit que ce n'est pas la capacité de la barre. η₁ plastique
  (classes 1 et 2, DÉCISION BUREAU n° 1) est affiché en variante ; le verdict reste élastique.
- **Contact d'extrémité saisi** (lot B ; DÉCISION BUREAU n° 2) : « appuis.contact » et « contact » d'une charge
  ponctuelle, « oui » | « non » | « inconnu » (défaut, gardé absent de la barre tant qu'il n'est pas saisi) ; « inconnu » :
  verdict de « non » et message « hypothèse de contact non établie » avec la valeur « oui » pour information.
- **Raidisseur et cisaillement** (lot B) : sous une charge, dans une âme élancée, le flambement du raidisseur porte
  N = F_Ed + N_st, N_st = V_Ed − h_w·t·f_y/(√3·λ̄_w²·γ_M1) ≥ 0 (§ 9.3.3(3)), V_Ed à 0,5·h_w du bord le plus sollicité de
  chacun des deux panneaux qu'il borde (les bords : les raidisseurs et les bouts de la barre ; le plus grand, sur
  toutes les combinaisons) ; I_st,min (9.5)/(9.6) avec le seuil √2. PRS 300 × 20 / 1 000 × 6 / 250 × 20 en S355, 10 m,
  q_Ed = 50 kN/m, F_Ed = 300 kN à mi-portée : V_Ed = 375 kN à 0,5 m de l'appui, N_st = 162,4 kN (au droit de la charge,
  150 kN, il serait nul).
- **La vue avant/après** (§ 15.4, calcul ; l'affichage est au lot C) : chaque lieu rend « sans » (σ_z,Ed, F_Rd, η₂,
  interaction et sa variante plastique, critère 6.2.1(5), seuil, état de la semelle, contact) et « avec » (A_st,
  σ = N/A_st, N_b,Rd, taux ; A_c, σ de contact, f_y du plat, taux), et le rappel « un raidisseur transversal ne réduit
  pas τ » (une fois par bloc, dans les hypothèses) ; le cisaillement qui ne passe pas le dit aussi (plaque de doublage ou
  profil plus lourd) : le voilement (« A-Vb ») et, pour un laminé, V_pl,Rd (« E-Vz », brief § 8.3, point 8) ; E-Vz qui passe
  mais a le plus fort taux de l'Eurocode 3 et de l'âme, quand une force concentrée appuie sur l'âme (un lieu au moins) :
  « le cisaillement gouverne », sans le remède (À VÉRIFIER) ; sans lieu, pas de question de raidisseur : rien.
- **Efforts imposés** : seuls le voilement par cisaillement et le § 8 sont vérifiés — les appuis et les charges ne sont
  pas décrits, et le bloc le dit.
- **Ce qui n'est PAS fait** (v1), et dit — jamais rendu « ok » : la paroi d'un profil creux sous une force concentrée
  (EN 1993-1-8 : un avertissement) ; les raidisseurs intermédiaires d'une âme élancée et le montant d'extrémité rigide
  (k_τ, χ_w = 1,37/(0,7 + λ̄_w), V_bf,Rd : sans objet tant que a → ∞) ; les exemples du commentaire JRC (EUR 22898) :
  données à fournir ;
  les soudures des raidisseurs (EN 1993-1-8) ; DEUX FORCES RAPPROCHÉES sur la même semelle — leurs longueurs chargées
  l_y se recouvrent —, que le § 6.3(2) demande de vérifier aussi ensemble : la vérification « A-GR » est alors rendue
  « non couvert » — semelle par semelle : un appui, qui charge l'autre, ne les sépare pas (24/12/2026), et l'écart se mesure
  d'une force à l'autre, jamais depuis l'axe d'un appui ; deux charges qui couvrent l'axe du même appui s'y ajoutent, sur la
  plus courte de leurs longueurs, du côté sûr, et n'en ont pas besoin ; une
  réaction de soulèvement (ancrage : un avertissement).

**La preuve** — `tests/test_barre_ame.py`, 230 contrôles (lot B : PRS-A et PRS-C, tests 2, 13, 17, 18, 31 à 34 et 36 du
brief, seuil de R4 ; 31 mutations neuves) ; avant, 181 (lot A, deuxième passe) : le cas R4 du brief (IPE 300 : 283,2 /
387,8 / 425,1 kN en type (a) ; en type (c), 199,8 kN sans contact — 248,9 et 335,9 kN avec contact, pour information —,
avec leurs valeurs intermédiaires) ; un témoin écrit depuis le texte de la norme, égal au moteur sur les 275 I et H du
catalogue, deux nuances, douze charges ; l'IPE 750x134 S355 à la main (V_bw,Rd = 1 722,0 kN ; l'IPE 750x147 n'est plus
élancé avec η = 1,00) et l'interaction (7.1) ; un caisson soudé saisi (η = 1,20 : 72·ε/η = 60·ε, plateau χ_w = 1,20) ; les raidisseurs à la main (IPE 300, HEB 300) et la forme du plat sur
tout le catalogue (4 125 plats : chaque I, trois nuances, cinq épaisseurs) ; la décision lieu par lieu (R2 : la charge de 36 kN, η₂ = 0,093, « pas de
raidisseur ») ; 623 formules recalculées par leur gabarit et relues sur leurs nombres imprimés ; 82 mutations.

### 5.10 Profilés reconstitués soudés (PRS) en I — brief v12 § 18 (lot B, bloc B2)

**Le moteur** : `acier/barre/prs.py` — `section_prs(b1, t1, hw, tw, b2, t2, a, nuance, bords, nom)` rend une section au
format de `section.py` (forme « I » ; 1 = semelle haute), avec ce que les autres blocs lisent : `prs` (les plats),
`monosymetrique`, `z_g`, `z_s`, `int_z_y2z2`, `Wel_y_haut`, `Wel_y_bas`, `Wel_y` (le plus petit), `Wpl_y`, `Iw`, `It`,
`If_haut`, `If_bas`, `Avz` = 1,20·h_w·t_w, `Avy` = A − h_w·t_w, `eta`, `fabrication` (« soude_oxycoupe »,
« soude_larges_plats », None si les bords ne sont pas saisis) ; `zj_psi(section, semelle_comprimee)` par tronçon. Les
clés communes d'un I : `b` = la plus petite largeur (h/b du déversement), `tf` = la plus grande épaisseur (tableau 6.2,
f_y de calcul) — choix prudents déclarés.

**Les propriétés** (18.4), sur les trois rectangles, cordons non comptés : I_t = Σ (b·t³/3)·(1 − 0,63·t/b) sur les TROIS
plats ; I_w = h_s²·I₁·I₂/(I₁ + I₂) ; centre de cisaillement à h_s·I₂/(I₁ + I₂) sous le plan moyen de la semelle haute ;
W_pl,y autour de l'axe neutre plastique ; z_j = z_s − 0,5·∫z·(y² + z²)dA/I_y, positif vers la semelle comprimée
(annexe E ANB, 2(7)) ; (E.3), (E.4), (E.5) pour information.

**La saisie** (18.2) : refus bloquants — dimension non positive, t_w ≥ b, c ≤ 0 ; gorge non saisie : s = 0 et un
message ; bords non saisis : verdict de la méthode ELS bloqué, calcul pour information en larges plats (le cas
défavorable ; une seule règle, `historique.verifier` — intégration du lot B : le refus du moteur, qui ne montrait rien, est
retiré), l'Eurocode 3 se calcule. Le moteur prend un PRS par ses plats
(`"prs"`) ou par son nom (`"profil"`) dans une bibliothèque (`"bibliotheque"`) au FORMAT des profilés personnalisés du
Catalogue (`{"famille": "PRS", "dims": {"h", "b", "tw", "tf"} (+ "b2", "tf2", "a")}`, la nuance) : seules les
dimensions et la nuance sont stockées, tout se recalcule.

**L'écran (lot C, bloc C6 ; `api_web/profil_prs.py`)** — rubrique « Barre », sous l'acier : « Catalogue · PRS ». Un PRS
part des plats du profilé en I de la barre (IPE 300 : 150 × 10,7 / 278,6 × 7,1), gorge et bords NON saisis ; il se saisit
en trois lignes « b × t » (semelle haute ; âme et gorge a ; semelle basse : chemins `prs/b1` … `prs/a`), puis les bords
(`prs/bords` ; vides : la méthode ELS « Bloqué », puce jamais verte) ; une ligne d'aide dit h = t₁ + h_w + t₂ et la norme
produit (la table des aciers : EN 10025-2) ; un refus est celui de `section_prs`, en une ligne (« Saisie refusée : PRS :
… »). La case « section soudée équivalente » (`prs/soudee` → `parametres.prs_soudee_equivalente`) n'est offerte qu'à un
PRS bisymétrique, et retirée quand il devient monosymétrique. Retour au catalogue : le profilé en I le plus proche (h,
puis b). **La bibliothèque** est le CARNET du module (`profil.CARNET`, il voyage avec chaque requête ; l'écran le garde
dans ce navigateur, `js/carnet.js`), au format de `prs.vers_bibliotheque` (aucune propriété), relu par
`prs.de_bibliotheque` ; « Enregistrer dans la bibliothèque » / « Retirer » sous le bouton du profilé, qui ouvre la
bibliothèque (le sélecteur d'un PRS : chaque PRS vérifié avec la barre, sans ★). La barre garde une COPIE de ses plats
(`prs`) : la note se suffit. À VÉRIFIER : la page Catalogue garde ses profilés personnalisés dans SA note et ne lit pas
ce carnet en v1. **La vue « Section »** est le croquis coté (`dessin_profil.section_prs`) : plats, cordons, axes PAR LE
CENTRE DE GRAVITÉ, G (cercle barré) et C (losange), une lettre et un symbole chacun ; « mm » et la méthode dessous ; le
tableau des propriétés avec leur origine (`profil_prs.proprietes` : A, z_g, I_y, I_z, W_el,y, W_pl,y, I_t, I_w ; z_s, z_j
et ψ_f d'un monosymétrique, semelle haute comprimée ; f_y de chaque plat et de calcul) — le même tableau que la fiche de
la note (`profil.fiche_profil(nom, barre)`, clé « tableau », que la note imprime : C5). La masse au bouton : ρ·A
(`prs.MASSE_VOLUMIQUE`). Preuve : `tests/test_api_web_profil_prs.py` (74 contrôles, 22 mutations).

**L'âme de classe 3 en « classe 2 efficace »** (décision n° 11 ; `ec3_section.classe_2_efficace` ; § 5.5.2(11), § 6.2.2.4) :
deux bandes b = 20·ε_w·t_w gardées, contre la semelle comprimée et contre l'axe neutre plastique, qui partage l'aire
EFFICACE en deux moitiés, où qu'il tombe. Dans l'âme : z_p = h_w − (A_c + 2·b·t_w − A_t)/t_w. Dans la semelle tendue
(A_t > A_c + 2·b·t_w ; 24/12/2026) : à s_t = (A_t − A_c − 2·b·t_w)/(2·b_t) de sa face intérieure, la seconde bande contre
cette semelle ; W_pl,eff = A_c·(h_w + s_t + t_c/2) + b·t_w·(h_w + s_t − b/2) + b·t_w·(s_t + b/2) + b_t·(s_t² + (t_t − s_t)²)/2.
Pas de trou : W_pl. Contrôle : 500 PRS au hasard contre l'équilibre plat par plat, à 10⁻⁶ près.

**Les règles EC3** (18.5) : c depuis le pied des cordons (s = a·√2) ; âme d'un monosymétrique fléchi en paroi fléchie et
comprimée (α plastique, ψ élastique, bord de c à f_y) même sans N ; semelle tendue sans limite ; ε et f_y plat par plat,
f_y de calcul = la plus petite ; classe 4 (b̄ = b_w), avec e_N et ΔM_y = N_Ed·|e_N| (du côté sûr) ; η = 1,20 partout ;
N + M : (6.36) à semelles égales, sommation linéaire (6.2) sinon ; M + V : (6.30) à semelles égales, (6.29) sinon (âme à
(1 − ρ)·f_y, axe neutre plastique recalculé) ; flambement : I soudé (t_f ≤ 40 : b/c ; > 40 : c/d) ; torsion (F.3) pour un
bisymétrique, flexion-torsion « non couvert » pour un monosymétrique comprimé ; déversement : M_cr du solveur AVEC le
terme de Wagner ∫M_y·z_j·φ′² (`mcr.py`), charges et maintiens repérés depuis le centre de cisaillement ; § 6.3.2.2 par
défaut (courbes c/d, b = la plus petite largeur) ; § 6.3.2.3 seulement pour un bisymétrique déclaré « section soudée
équivalente » (paramètre `prs_soudee_equivalente`, DÉCISION BUREAU n° 10, défaut non coché ; l'autre méthode affichée
pour information, écrite une seule fois pour les laminés et les I soudés : `grandeurs.deversement.information`, avec f
et le couple qu'elle emploie — la variante (0,4 ; 0,75), quand elle est admise, est dite : « § 6.3.2.3 (variante 0,4 ;
0,75) pour information » ; un PRS monosymétrique n'en a pas). La même règle vaut pour un I saisi « soudé » qui n'est pas
un PRS (intégration du lot B) : les tableaux 6.4 et 6.5 lui donnent les mêmes courbes c et d et le § 6.3.2.3 divise par
f ≤ 1 — il restait au § 6.3.2.3, M_b,Rd trop haut de 2 à 7,5 % (défaut non conservatif, latent : aucun écran ne saisit
encore un tel I) ; contrôle (E.1) de l'annexe E ANB (`mcr.annexe_e`, tableau E.1 ANB : C₁ et la colonne C₃ de k_z = 1,
selon le signe de ψ_f — 1 de ψ = 1 à 0 ; pour ψ_f > 0 : 0,850 ; 1,3 − 1,2·ψ_f ; 0,55 − ψ_f (1 sinon) ; −ψ_f à ψ = −1
dans les deux colonnes ; tableau E.2 ANB ;
z_g positif quand la charge va vers le centre de cisaillement, annexe E ANB 2(8) ; −0,9 ≤ ψ_f ≤ 0,9, sinon bloqué).
Sous moments d'extrémité, (E.1) reste sous le solveur (PRS-B, ψ = 0 : 2 093,2 contre 2 274,32 kN·m, Ritz 2 274,31) ;
6.3.3 : bisymétrique comme un laminé, monosymétrique « non couvert ».

**La bibliothèque, deux lecteurs** : le Catalogue (`api_web/catalogue._def_perso`) relit un PRS bisymétrique du module
Barres sous le même nom ; il REFUSE un PRS monosymétrique (il ne calcule que des semelles égales) et une dimension
inconnue — jamais une relecture bisymétrique d'un monosymétrique. Un fichier qui porte un PRS monosymétrique n'est pas
perdu : cet enregistrement seul est écarté (gardé tel quel, `persos_ecartes`), une ligne le dit, les autres sont lus.

**Une source pour les propriétés d'un PRS** (R2) : le Catalogue prend I_t (18.4), I_w, A_v,z = 1,20·h_w·t_w et
A_v,y = A − h_w·t_w de `prs.proprietes_catalogue` (PRS 600x300x15x30 : I_t = 565,67 cm⁴ au lieu de Σ b·t³/3 = 600,8, non
conservatif) ; ses réserves sur I_t et A_v,z ne s'affichent plus. C'est la seule divergence avec l'écran Streamlit,
NOMMÉE (`api_web/catalogue.PRS_BARRES`) : la parité (`tests/test_catalogue_moteur.py`) se prouve divergence retirée, A, I
et W restent les deux calculs liés par un test.

**La preuve** — `tests/test_barre_prs.py` : PRS-A et PRS-B du brief (§ 11.8) à sa tolérance (M_cr à 0,01 kN·m :
1 241,73 / 715,69 kN·m sous moment constant, 942,71 sans Wagner ; M_b,Rd 797,39 et 617,55 kN·m) ; les « autres tests
PRS » 1 à 5 ; la section efficace recalculée autrement (un I saisi ; un assemblage de parties efficaces) ; le moteur
(plats, bibliothèque, barre chargée, laminés inchangés) ; le sens des charges (efforts imposés, M < 0, les deux sens aux
trois niveaux, charge répartie et ponctuelle : 806,49 / 912,30 / 628,60 et 965,87 / 1 131,52 / 705,91 kN·m ; soulèvement
en barre chargée : 1 033,76, ponctuel 1 328,40 ; console : 4 000,51 — recoupés par un solveur de Ritz indépendant) ;
PRS-C (§ 11.9, 28 m, § 6.3.2.2 courbe d, 7 / 8 / 9 maintiens de la semelle haute : taux 1,007 / 0,967 / 0,937 ; M_cr à 8
maintiens 28 294,6 kN·m, Ritz 28 279,2, +0,05 %), par les fonctions du moteur (poids de l'acier au centre de gravité) et
de bout en bout par la barre chargée (un seul niveau de charge : l'acier aussi sur la semelle haute, M_cr −0,1 %) ;
93 mutations, dont le terme de Wagner retiré ou de signe inversé et les charges ramenées au centre de cisaillement (PRS-C :
les mêmes charges au centre de cisaillement donnent un M_cr plus grand d'au moins 0,5 %, contrôle direct). Reste (brief
§ 13.4) : la qualification externe d'un M_cr monosymétrique par LTBeam (cas L12 à L16,
`docs/validation/barres_cas_ltbeam_scia.md`).

**Lot C, deux manques du modèle de la barre** (vus sur PRS-C) : (1) une hauteur de charge PAR CHARGE (au moins le
centre de gravité pour le poids propre) — la barre chargée n'a qu'un `niveau` pour toutes ses charges ; (2) une nature
d'action « exécution » (γ_Q = 1,5, ψ à fixer) — `combinaisons.NATURES` n'en a pas, le béton frais de PRS-C passe en
« exploitation_A » pour avoir 1,5.

## 6. Les valeurs de référence

### 6.1 Les quatre classeurs récents (u = 1 ; unités des classeurs : N, cm, cm⁴, cm³, mm²)

| Cas | Données | Résultats (cellules) |
|---|---|---|
| HEB 200 | P = 432 720 ; f_y 235 ; s 1,5 ; L 720 ; i 8,54 / 5,07 ; I 5696 / 2003 ; W 569,6 / 200,3 ; A 7810 ; âme 2483 ; ailes 6000 ; courbes b (fort) / c (faible) ; M = 0 | λ̄_z 1,512164186 ; φ_z 0,316435900 ; φ_y 0,668818546 ; P_adm,z 387 180,42 ; P_cr,z 800 820,16 ; PE_z 0,189480942 ; σ 175,0935651 → taux 1,118 |
| HEA 120 | P = 112 000 ; L 100 ; i 4,89 / 3,02 ; I 606 / 231 ; W 106 / 38,5 ; A 2534 ; âme 846 ; ailes 960 ; b / c | φ_z 0,918065630 ; φ_y 0,982155600 ; P_adm,z 364 465,93 ; PE_z 0,964910413 ; σ 48,14350259 |
| CHS 168,3 × 6 | P = 35 000 ; L 700 ; i 5,74 ; I 1009 ; W = 1009/8,415 ; A 2520 ; c / c ; M faible = 0,05·P + poids (78 600·A/10⁶ N/m)·L²/8 = 1750 + 1213,191 N·m | φ 0,393034043 ; PE 0,876988652 ; σ_P 35,33762314 ; σ_M 28,17919784 ; σ 63,51682099 |
| Tube Ø610 × 12,5 | P = 5 000 000 ; f_y 450 ; L 1000 ; i 21,13 ; I 104 754 ; W 3506 ; A 23 464 ; a / a | φ 0,855232758 ; P_adm 6 020 154,43 ; PE 0,654560809 ; σ 249,1630435 |

### 6.2 Les deux anciens classeurs

| Cas | Données | Résultats |
|---|---|---|
| FLAMBECBD (HEA 160) | P = 300 000 ; f_y 235 ; L 175 ; i 3,98 sur les deux axes ; A 3877 ; c (faible) / b (fort) ; I 615,6 ; W 76,95 ; M 3000 N·m | φ 0,860491946 / 0,913104363 ; P_adm 522 659,94 ; P_cr 4 166 213,81 ; PE 0,891988261 ; σ du classeur (φ fort) 128,4504854 ; avec φ_min : 133,63 |
| FLAMBEBAD (IPE 270) | P = 185 000 ; f_y 355 ; L 340 ; i 3,02 / 11,23 ; A 4594 ; b (faible) / a (fort) ; I 5790 ; W 428 ; poids 361 N/m | φ 0,351913858 / 0,960096134 ; P_adm,z 382 617,17 ; M 521,645 N·m ; σ du classeur 43,19590210 ; avec φ_min : 115,68 |

### 6.3 Les exemples de la doc (recalculés sans arrondi ; entre parenthèses, ce que la doc imprime)

- p. 6, caisson 100 × 100 × 1 cm, AE235, 20 m : λ̄ 0,522 (0,54), φ_b 0,891 (0,88), P_adm 5582 kN (5500).
- p. 8, cornière L 60 × 60 × 8, 2 m : λ 170,9 (171), λ̄ 1,820 (1,82), φ_c 0,236 (0,23), P_adm 33,4 kN (32,6).
- p. 14, HEA 220, 5 m, P = 500 kN, M = 25 kN·m : P_cr 4485 kN (4496), φ_b 0,863 (0,86), σ = 90,1 + 58,3 = 148,4 (149) ;
  148,3 avec le HEA 220 du catalogue (la valeur du brief v12).
- p. 23, poutre HEA 200, 8 m, P = 38 kN, M = 48 kN·m, avec la dispense : φ_c 0,2614 (0,264), σ = 27,0 + 129,6 = 156,6
  (26 + 130 = 156) ; 27,0 + 129,7 = 156,7 avec le HEA 200 du catalogue (le brief v12) ; sans la dispense (variante du
  fascicule) : φ_ed 0,307 → 422 N/mm².
- L'écart de 0,1 N/mm² vient des DONNÉES, pas de la formule : la doc imprime A et W arrondis (HEA 200 : 53,8 cm² et
  389 cm³ ; le catalogue : 53,83 et 388,67), le brief a recalculé avec le catalogue. Les deux lectures sont figées.
- p. 24-25, colonne HEA 300, 6 m, u = 1,5, P = 168 kN, M = 110 kN·m, C = 0,85, variante du fascicule : φ_c 0,4009 (0,4),
  r_d 8,30 cm, φ_ed 0,676 (0,7), P_cr 4673 kN, PE 0,9461 (0,95), σ = 37,3 + 116,0 = 153,3 (37,3 + 111,5 = 148,8) ;
  37,3 + 116,1 = 153,3 avec le HEA 300 du catalogue (le brief v12).

### 6.3 bis Le déversement des classeurs, les lectures cohérentes et les PRS (lot B, brief v12 11.1, 11.1 bis, 11.8, 11.9)

`tests/test_barre_historique.py` § 4 bis les retrouve tous, à 0,01 N/mm² et 0,0001 près : les sept cas du tableau 11.1 bis
(HE 200 B 115,70 ; feuille S355 147,50 ; U 65,32 ; φ_d = 1 ; t_f 50 et 80 mm ; IPE 600 avec C_d = 1 et 1,12) et la table de
φ_d ; FLAMBECBD 133,63 / 107,52 / 105,96 (et le mélange bloqué) ; FLAMBEBAD 117,42 / 117,20 ; CHS 59,75 (C = 0,85 : 55,15) ;
REALEX 0,831 / 0,984 / 1,018 / 0,865 ; PRS-A (classeurs 90,31 et 78,79 ; fascicule 0,3005 et 0,2847) ; PRS-C (σ = 117,08 ;
8 maintiens 89,68, ne passe pas ; aux tiers 42,91 ; 18 maintiens 118,3).

### 6.4 L'Eurocode 3 (du brief, recalculé)

- χ pour λ̄ = 0,5 / 1,0 / 1,5 / 2,0 — a₀ : 0,9513 / 0,7253 / 0,3953 / 0,2323 ; a : 0,9243 / 0,6656 / 0,3724 / 0,2229 ;
  b : 0,8842 / 0,5970 / 0,3422 / 0,2095 ; c : 0,8430 / 0,5399 / 0,3145 / 0,1962 ; d : 0,7793 / 0,4671 / 0,2766 / 0,1766.
- R1, IPE 300 (I_z 603,8 cm⁴, I_t 20,12 cm⁴, I_w 125,9·10³ cm⁶), 6 m, fourches : moment constant 90,47 kN·m (exact) ;
  charge répartie au centre de cisaillement 102,31, semelle haute 78,83, semelle basse 132,69 ; charge centrale 123,12,
  89,19, 168,95 (z_g = ±150 mm).
- R2 : G = 2,42 kN/m, P_G = 10 kN, P_Q = 15 kN → q_Ed 3,267 kN/m, P_Ed 36,00 kN, M_Ed 68,70 kN·m, V_Ed 27,80 kN.
- R3 (W_pl,y 628,4 cm³, S235, f = 1) : au centre M_cr 118,18 kN·m, λ̄_LT 1,1179 → (0,2 ; 1,0) χ_LT 0,5246, taux 0,887 ;
  semelle haute M_cr 86,98, λ̄_LT 1,3030 → 0,4254, 1,094 (le couple (0,4 ; 0,75), retiré au lot A, donnait 0,6278, 0,741
  et 0,5220, 0,891).
- R4 (h_w 278,6 ; m₁ 21,13) : (a) s_s 50 → F_Rd 283,2 kN ; 100 → 387,8 ; 150 → 425,1 ; (c) s_s 100, c = 0 → 199,8
  (contact non établi, lot A ; 248,9 avec contact — 261,9 avant le lot A, qui gardait la plus grande des deux branches de
  m₂) ; c = 50 → 199,8 (335,9 avec contact) ; A_v 2568 mm², V_pl,Rd 348,4 kN.

## 7. L'inventaire du dépôt (14/11/2026)

| Besoin | Ce qui existe | Ce qui manque |
|---|---|---|
| Profilés | `acier/donnees/profiles.json` : 1 419 profilés (IPE, IPE A/O, IPN, HEA/B/M/AA, HL, HD, HP, UPE, UPN, L, CHS, SHS, RHS, finis à chaud et formés à froid) ; tous les champs : h, b, t_w, t_f, r, A, I_y, I_z, W_el, W_pl, i, I_t, I_w, A_v,z, A_v,y, masse, c/t | rien pour la v1 (I_t et I_w sont calculés sur le contour exact : IPE 300 19,77 cm⁴ et 126 333 cm⁶, contre 20,12 et 125 900 dans les catalogues) |
| Flambement EC3 | `acier/flambement` : compression seule, classe 4, tableau 6.2, sélecteur ; module « Flambement » du site | N + M, déversement, section |
| Choix de profilé | `acier/choix_profil` : la copie de l'ancien écran (efforts saisis, résistances élastiques, flambement à courbe choisie) ; sept défauts non conservatifs écrits (`CHOIX_PROFIL_MOTEUR.md` § 7) dont « déversement non calculé » | tout le reste : c'est le module à refaire |
| Statique | `rdm/poutres.py` : formules fermées, deux appuis, console, encastrements, poutre continue de 2 à 5 travées ; charges réparties, triangulaires, ponctuelles, couples ; M, V, flèche ; contrôles internes | cas de charge et combinaisons ; effort normal ; 8 charges au plus |
| Combinaisons EN 1990 | seulement G / G + Q dans la poutre en bois | un moteur (6.10), catégories et ψ |
| Note PDF | le gabarit `ndc_pdf` (planche : schémas à gauche, deux colonnes de calcul, page de suite) ; le kit des formules « grandeur = formule = valeurs = résultat » des notes acier | la note des barres ; « Choix de profilé » n'a pas de note aujourd'hui |
| Écran | l'établi compact (rubriques à gauche, dessin au centre, résultats à droite ; PC, tablette, téléphone) | l'écran des barres |

## 8. Les textes des normes

Le brief demande que les textes priment. Ils ne sont pas dans le dépôt et ne doivent pas y entrer (dépôt public,
normes sous droits). Depuis le brief v12 (§ 13.1), les trois annexes belges sont lues : plus aucun paramètre n'attend un
texte (aucune entrée « à pointer » dans la table, § 5.8). Restent jamais lus : le texte de l'EN 1990 (son annexe belge
est lue) et la NBN B 51-001 elle-même (la méthode ELS repose sur le chapitre de cours du bureau et sur les extraits de la
NBN B 51-002 que citent ses classeurs). Le seul « À CONFIRMER » (n_pl quand γ_M0 ≠ γ_M1) attend une décision, pas une page.

## 9. L'architecture et les lots

Un paquet neuf, `acier/barre/`, bibliothèque standard seule (il tourne dans le navigateur), unités internes N et mm :

| Fichier | Rôle |
|---|---|
| `parametres.py` | LA table des paramètres nationaux (valeur, source, statut) |
| `section.py` | un profilé du catalogue — ou des propriétés saisies — vu par les deux méthodes |
| `historique.py` | la méthode du § 4 |
| `resultat.py` | la forme commune de ce que rend une méthode (vérifications, blocs de formules, alertes, synthèse) ; `fixe` : L'ARRONDI D'AFFICHAGE du module, le seul |
| `longueurs.py` | l'écriture d'une longueur en mètres dans les hypothèses du moteur (« L_d = 3,125 m », « tronçon de 3,125 m ») : la COPIE NOMMÉE de `C.metres` de l'écran (lot DH, K5.2), liée valeur par valeur par `tests/test_api_web_ecritures.py` § 1 bis |
| `ec3_classe.py`, `ec3_section.py`, `ec3_flambement.py`, `mcr.py`, `ec3_deversement.py`, `ec3_interaction.py` | EN 1993-1-1 |
| `ec3.py` | la barre vérifiée selon l'Eurocode 3 : la lecture, puis la section, le flambement, le déversement, l'annexe A |
| `ec3_ame.py`, `raidisseurs.py` | EN 1993-1-5 : les formules de l'âme (cisaillement, force concentrée, interactions, semelle) ; la paire de plats |
| `ame.py` | le bloc de l'âme d'une barre : où une force appuie, sous quelle combinaison, faut-il un raidisseur (§ 5.9) |
| `enveloppe.py` | l'occurrence la plus défavorable de chaque vérification, sur toutes les combinaisons et les sections |
| `combinaisons.py`, `statique.py` | les cas de charge, les combinaisons, les efforts le long de la barre (sur `rdm/poutres.py`) |
| `entree.py`, `moteur.py` | la barre, sa relecture ; les deux méthodes, la synthèse |
| `formules.py` | les gabarits des formules de la note (un facteur d'unités s'y écrit `1eN`) |
| `ecriture.py` | ce qui s'imprime : « symbole = formule = valeurs = résultat », la même ligne à l'écran et dans la note ; `relire` refait le calcul sur les nombres imprimés |

Chaque vérification rend `{id, methode, titre, reference, formule, termes, valeur, limite, taux, statut, unite,
hypotheses, messages}` ; le moteur calcule et nomme, l'écran et la note composent et formatent.

**La barre chargée** (`statique.py`, `entree.py`, `moteur.py`, lot 5). Deux modes : « efforts » (les classeurs : les
efforts de service vont à la méthode ELS, ceux de calcul à l'Eurocode) et « chargee » — appuis (deux appuis,
console, encastrée–appuyée, bi-encastrée, continue de 2 à 5 travées), cas de charge (répartie, triangulaire,
ponctuelle, couple ; un effort normal par cas), poids propre, maintiens (complet, semelle haute, semelle basse). La
statique est celle du formulaire du dépôt (`rdm/poutres.py`), cas par cas, puis superposée.
- L'enveloppe : pour chaque vérification, l'occurrence la plus défavorable — sa combinaison, son abscisse ou son
  tronçon, et les formules de CETTE occurrence.
- Les sections à vérifier : les appuis, chaque rupture de chargement, les SOMMETS de l'effort tranchant (là où la
  densité de charge s'annule : une triangulaire qui change de signe, une répartie et une triangulaire opposées) et les
  extremums du moment — là où l'effort tranchant de la combinaison s'annule. Les lectures des cas sont gardées : toutes
  les combinaisons relisent les mêmes sections.
- **Les extrêmes EXACTS : un seul chercheur** (`rdm/poutres.Recherche`, lot DH, K7.1, 16/12/2026). Les solutions des cas
  s'ajoutent terme à terme (`rdm/poutres.combiner` : un seul E·I, des appuis rigides) ; sur la COMBINAISON, chaque
  morceau entre deux ruptures est un polynôme — densité p de degré 1 au plus, V 2, M 3, θ 4, f 5. Le chercheur descend la
  cascade : les zéros de p (les sommets de V), les racines de V (les extremums de M), les racines de M, les racines de θ
  (les extremums de f). Entre deux points de la cascade, la grandeur suivante est monotone : une racine au plus par
  intervalle, en forme fermée pour la densité (affine), par bissection à 10⁻¹² relatif pour les autres ; les abscisses sont
  arrondies à 10⁻⁹ m ; une valeur sous 10⁻⁹ fois le plus grand |·| de sa grandeur est nulle. V se lit à ses sommets, M
  aux racines de V, f aux racines de θ — même quand θ s'annule au bout d'un intervalle. Il sert : la bibliothèque
  (`rdm._extremes`, `extremes["travees"]`), les sections ci-dessus (`statique.sections`), la flèche de service (méthode
  ELS et écran), le δ de C_mi,0, le M_max de chaque tronçon de déversement (`moteur._moments_troncon`), la formule
  (E.1) (§ 5.6) et les enveloppes (`moteur.enveloppe_diagrammes` : la grille ∪ les sections ∪ les sommets de V ∪ les
  racines de CHAQUE combinaison — le dessin et la bande de l'en-tête deviennent exacts sans être touchés). Avant, des
  grilles : 400 intervalles pour (E.1), 25 points pour le M_max d'un tronçon, L_zone/40 pour la flèche, 32 parts par
  travée dans la bibliothèque — des extrêmes jusqu'à 44 % trop bas (l'effort tranchant d'une console de 4 m sous
  G = 10 kN/m et une triangulaire de −18 kN/m : 5,4 kN lus en x = 0, 9,6 kN au sommet, x = 20/9 m). La garde :
  `tests/test_barre_extremes.py`, contre l'oracle rationnel (`outils/oracle_extremes_exacts.py`) à 10⁻⁹ — chaque
  vérification, le M_max et le δ de chaque tronçon, le DOMAINE de (E.1) sur chaque tronçon (le signe exact du moment),
  ses sous-tronçons et leur M_Ed, le haut et le bas SIGNÉS des enveloppes, la flèche ; et une console dont θ a deux
  racines à 0,02 m l'une de l'autre près du bout libre (EI·f = 34,82222587 en x = 1,977671 m ; l'ancienne lecture
  rendait 34,82222544 au bout). `tests/test_grilles.py` refuse un nouveau balayage d'extrêmes dans les fichiers
  expédiés. CE QUE L'EXACTITUDE A DÉPLACÉ (mesuré le 17/12/2026 sur les 1 295 barres des suites et 400 barres tirées au
  hasard) : 46 pieds de 1 295 (L/… de −1 à −8 unités ; la flèche écrite gagne 0,1 mm sur deux barres : « 4,5 » → « 4,6 mm »
  pour la continue 5 + 5 m, « 4,7 » → « 4,8 mm »), 106 abscisses de la flèche au centimètre ; 6 taux 6.61/6.62 montent de
  0,053 % au plus, E-Mb de 0,18 % au plus (63,50 → 63,61 %), E-Vz de 0,017 % ; la formule (E.1) ne change de domaine sur
  aucun de ses 24 713 appels (tronçons × combinaisons). Et une ligne de la
  méthode ELS baisse : H-EQ (la contrainte équivalente) n'est lue que là où l'effort tranchant est réel (audit du
  28/11/2026, F4). La racine de V, arrondie au micromètre, y laissait 3·10⁻⁷ kN : H-EQ s'y calculait, au taux de H-SIGMA
  ou de H-DEV (τ y est nul) ; arrondie à 10⁻⁹ m, elle n'y laisse plus que |q|·δx — 6 barres des suites et 17 des 400 ont
  perdu ce calcul (de −0,0007 % à −13,3 % sur la ligne H-EQ), sans changer ni le taux de la méthode ni le statut.
- **H-EQ à une racine de V : nulle POUR LE MOTEUR** (décision du chef de lot du 17/12/2026 ; le sens de F4 gardé). Une
  racine de V rendue par le chercheur d'extrêmes est arrondie à δx = 10⁻⁹ m : le reste |q|·δx atteint quelques 10⁻⁹ kN,
  au-dessus du seuil absolu de F4 (10⁻⁹ kN), et la ligne H-EQ dépendait de ce reste — IPE 80 S355 sur deux appuis de 6 m,
  G = Q = 5 kN/m, poids propre, une ponctuelle de plus dans G en 1 m : 5 799,6 % (à la racine, pour 0,001 et 0,0037 kN) ou
  3 222,5 % (en x = 1 m, pour 0,0021 et 0,0042 kN), d'un gramme à l'autre. LA RÈGLE : la méthode ELS vérifie une section
  avec V = 0 quand |V| ≤ |q(x)|·δx + NEGLIGEABLE·max|V| de la combinaison (`moteur._V_cisaille` ; |q(x)|, la densité de
  charge lue des deux côtés, `statique.Combinaison.densite` ; δx, `statique.DX_RACINE`, l'arrondi des abscisses du
  chercheur) : le reste d'une racine arrondie, et le bruit de la somme des cas. Là, H-EQ ne se calcule pas : elle y
  vaudrait H-SIGMA de la même section (τ = 0), PUBLIÉE exactement — rien n'est perdu ; entre deux sections, le plus grand
  σ_eq est sa limite à la racine de V, cette même H-SIGMA (ou H-DEV). Le critère est MESURÉ (17/12/2026, sur les
  35 668 côtés de sections ELS des barres des suites et des 400 tirées) : il rend nulles toutes les racines de V du
  chercheur (3 324 ; le plus grand reste à 0,34 fois le seuil) et les côtés déjà nuls au sens de F4, AUCUN
  autre ; le plus petit V réel est à 2 114 fois le seuil. Il donne exactement ce que donnerait la provenance de la
  section (une racine de V), et couvre de plus le bruit d'une section que le chercheur ne range pas parmi les racines
  (une rupture où V s'annule). (Écartée : la limite à la racine, H-EQ ≥ H-SIGMA partout — elle défaisait F4, « 209 % au lieu de 21 % », et la
  définition du classeur, où H-EQ n'existe que là où la section est cisaillée.) Ses effets, mesurés le 17/12/2026 : la
  ligne H-EQ change sur 29 barres des suites et 41 des 400 — toujours vers le taux d'une section cisaillée (de
  −53,2 % à −8·10⁻¹⁰ %, celle-ci au dernier chiffre près) ; aucun statut de barre ni de méthode ne bouge, aucun taux de méthode (au dernier chiffre près :
  sur 16 barres, la méthode était gouvernée par H-EQ calculée à la racine, à la valeur de H-DEV ; elle l'est maintenant
  par H-DEV). QUATRE LIGNES H-EQ passent de « non conforme » à « conforme » (3 barres des suites, 1 des 400 : 100,05 →
  99,69 %, 200,18 → 93,75 %, 124,10 → 63,06 %, 111,48 → 87,17 %) : chacune, à la racine, recopiait H-DEV de la même
  section, au dernier chiffre près, qui reste publiée « non conforme » — le verdict de la barre ne bouge pas. Sur une
  barre à débord (4 m + 2,5 m, poids propre, N = 50 kN), la H-EQ retenue devient celle du tronçon du débord, « hors
  domaine » par elle-même (48,60 %), au lieu de la copie de H-SIGMA à la racine (66,89 %) ; le verdict de la méthode,
  « hors domaine », ne bouge pas. Garde :
  `tests/test_barre_els_semelle.py` § 7 (l'IPE 80 ci-dessus : la même ligne H-EQ, en x = 1 m, de 0,001 à 0,0042 kN).
  La ligne H-EQ est donc DISCONTINUE en V = 0, et c'est VOULU (même décision) : à une section où V est petit mais réel,
  H-EQ se calcule et vaut presque H-SIGMA ou H-DEV de la section ; à la racine de V, elle ne se calcule pas — la
  contrainte équivalente n'existe que là où la section est cisaillée. Le taux de la méthode n'en dépend pas.
- **Les critères d'interaction, là où l'interaction AGIT** (décision du chef de lot du 17/12/2026, sur la mesure de la
  relecture). OÙ CHACUN SE LIT : E-MV, E-NM et A-VbM aux sections de l'Eurocode 3 (`statique.sections`), H-EQ aux
  sections de la méthode ELS. (1) Les BORNES des tronçons d'effort normal (N par tronçon) sont des sections, avec leurs
  DEUX côtés (`statique.Combinaison.bornes_N`, `cotes_n`) : N y saute, et E-NM y porte tout son N — un vrai maximum, que
  (6.61) ne couvre pas en général (k_yy, χ) : la seule part possiblement NON CONSERVATIVE du constat. Avant, E-NM y
  manquait : IPE 300 S235 sur deux appuis de 6 m, G = Q = 5 kN/m, N = 30 kN sur [0 ; 2 m] dans G — E-NM absente, 40,15 %
  en x = 2 m (côté gauche) maintenant. (2) À la FRONTIÈRE de leur domaine — |V| = 0,5·V_pl,Rd pour E-MV (ρ = 0),
  η̄₃ = 0,5 pour A-VbM ((2η̄₃ − 1)² = 0) —, le terme d'interaction s'annule : le critère y ÉGALE son critère de base au même
  point (E-My(x) ; η̄₁(x) ≤ E-My(x)), publié exactement. Ces abscisses ne deviennent PAS des sections : une ligne
  d'interaction qui recopierait E-My ne dirait rien de l'interaction, et « E-MV 128 % » ferait croire que le cisaillement
  fait défaut. (3) Au-delà de V_pl,Rd, E-Vz (exacte) dit déjà « non conforme ». LA MESURE DE LA RELECTURE (17/12/2026,
  avant la règle) : 400 barres tirées au hasard (graine 11), 1 314 barres des suites (1 039 lues ; 30 refusées par le
  moteur ; 245 à efforts imposés, NON lues : un diagramme imposé n'a pas d'« entre deux sections ») et 60 barres à âme
  élancée ; chaque intervalle entre deux sections, chaque combinaison : 64 lectures, puis la section d'or jusqu'à 10⁻⁹ m
  (environ 1 h 05 de calcul ; outils hors dépôt). BORNE MESURÉE : E-My, E-Vz, H-DEV et H-SIGMA sont exacts — leur maximum
  entre deux sections ne dépasse pas le publié de plus de 2,1·10⁻¹⁵ relatif ; relu aux sections, l'évaluateur redonne le
  publié. 72 lignes d'interaction sous leur maximum entre deux sections, sur 1 774 barres — E-MV 66 (absente 58,
  « non conforme » sans taux 1, publiée plus basse 7), E-NM 4 (absente), A-VbM 2 (absente) — ; AUCUNE ne change un
  verdict ni un taux de méthode. Le plus grand écart : HEA 200, appuis 7,068 m + débord 0,324 m (barre tirée n° 104) —
  E-MV publiée 43,15 % en x = 6,797 m, 128,33 % à la frontière x = 6,182 m (1,35·G + 1,5·Q1), où elle égale E-My(x),
  couverte par E-My (264,67 %) ; E-Mb (401,27 %) gouverne. Les 16 barres où V atteint V_pl,Rd entre deux sections sont déjà
  non conformes par E-Vz (107 à 363 %). CE QUI RESTE APRÈS (1), rejoué le 17/12/2026 avec les mêmes outils sur le moteur
  corrigé — 1 499 barres lues (les 400 tirées, 1 039 des suites, 60 à âme élancée ; les barres à efforts imposés,
  toujours non lues) : E-NM, plus aucun écart (les 4 sont levés par (1)) ; E-MV, 66 lignes sous leur maximum entre deux
  sections — 50 à la frontière |V| = 0,5·V_pl,Rd, où E-MV égale E-My(x) (à 10⁻¹² près, et même exactement ; pour une, le
  relevé de la relecture s'arrêtait 4 mm avant la frontière, où E-MV = E-My(x) = 359,87 %), et 16 où V atteint V_pl,Rd
  entre deux sections (E-MV → ∞ ; E-Vz, exacte, y dit déjà « non conforme », de 107,6 à 363,3 %) ; A-VbM, 2, à la
  frontière η̄₃ = 0,5 (A-VbM = η̄₁(x) ≤ E-My(x)) ; H-EQ, 842 lignes sous leur maximum entre deux sections, chacune au
  plus égale à H-SIGMA ou H-DEV publiés (sa limite à la racine de V). AUCUN écart à l'intérieur d'un domaine ; aucun
  verdict, aucun taux de méthode ne bouge ; relu aux sections, l'évaluateur redonne le publié sur toutes. Les effets de
  (1) : E-NM apparaît
  sur 4 barres des suites (40,15 %, les quatre états de la barre ci-dessus) ; leur ligne H-EQ monte de 14,59 à 76,09 %
  (la nouvelle section, cisaillée, x = 2 m ; H-SIGMA, 84,75 %, gouverne toujours) ; aucune des 400 barres tirées ne
  change (sans N par tronçon) ; aucun statut, aucun taux de méthode. Garde : `tests/test_barre_extremes.py` (D2) — chaque
  côté de chaque borne d'un tronçon de N est vérifié avec son N ; à la frontière, E-MV = E-My(x) et A-VbM = η̄₁(x) à 10⁻¹²
  près (la barre n° 104 ; une IPE 750x134 S460 de 5,065 m).
- Eurocode 3 : la SECTION dans chaque section à vérifier, avec les
  efforts qui s'y trouvent ENSEMBLE ; la BARRE par tronçon de déversement, sous le diagramme réel (M_cr numérique,
  charges à leur niveau). k_c n'est lu dans le tableau 6.6 que si le tronçon EST un de ses cas ; C_my,0 par la formule
  générale (flèche et moment de la portée) sur deux appuis, sinon moment constant.
- Méthode ELS : dans chaque section ET aux deux bouts de chaque tronçon (un maintien qui n'est ni un appui ni un point
  de charge), avec la longueur de déversement de son tronçon ; à une frontière, le côté gauche avec le tronçon de gauche,
  le côté droit avec celui de droite (le moment est le même, pas L_d) : la poutre retournée donne le même taux. Avant le
  lot B, la section frontière prenait le L_d du tronçon de gauche pour ses deux côtés, et le bout d'un tronçon sans
  charge n'était pas vérifié (non conservatif : 2 + 6 m → 173 %, 6 + 2 m → 210 % ; maintiens à 4,5 et 5,5 m d'une poutre
  de 10 m → 119 % au lieu de 198 %). Un maintien d'une seule semelle : section par section (ci-dessous).
- **Le maintien d'une seule semelle, SECTION PAR SECTION** (lot DH, K7.3 ; décision du bureau du 16/12/2026 — « Chaque
  zone de même signe est vérifiée avec son propre moment et la longueur entre les maintiens de SA semelle comprimée. Le
  taux ne saute plus et suit la mécanique. » —, lue section par section ; `moteur.semelle_els`, `points_tenus`,
  `_Lc_historique`, `_sections_els`). Dans un tronçon (entre deux sections tenues : appuis, fourches, encastrements,
  maintiens complets), CHAQUE SECTION est vérifiée avec SON moment et le L_d de SA semelle comprimée :
  - la semelle comprimée se lit sur le SIGNE de M de ce côté de la section (M ≥ 0 : la haute) ; l'effort normal ne change
    pas la règle (σ_x = N/A + M·z/I_y : la plus comprimée est toujours celle que M comprime) ; un M de l'ordre du bruit
    (|M| ≤ 10⁻⁹ × le plus grand |M| de la combinaison, `statique.NEGLIGEABLE`) est nul : la haute, sans effet sur le taux ;
  - les points tenus d'une semelle : les deux bouts du tronçon et les maintiens de CETTE semelle (une abscisse qui porte un
    maintien « haut » et un « bas » est tenue pour les deux) ; un point d'inflexion (M = 0) N'EST PAS un point tenu ;
  - L_d d'une section = la longueur de l'intervalle entre les deux points tenus consécutifs de sa semelle qui
    l'ENCADRENT, jamais coupé à une racine de M ; à un point tenu, ses deux côtés — le gauche avec l'intervalle de gauche,
    le droit avec celui de droite ;
  - les sections vérifiées gagnent les abscisses des maintiens d'une seule semelle, des deux côtés : le plus grand |M|
    d'un intervalle tombe souvent sur l'un d'eux. Sans elles, la règle serait NON CONSERVATIVE (IPE 300 de 6 m, G = Q =
    5 kN/m, poids propre, maintiens hauts à 2,5 et 3,5 m : 62,98 % au lieu de 78,79 %) ;
  - une section où M est nul reste vérifiée (H-EQ, H-SIGMA, l'effort normal : à un appui simple, M = 0 et V est
    maximal ; IPE 300 sur 1 m, G = Q = 5 kN/m : H-EQ gouverne à l'appui) ;
  - le bout LIBRE d'une console ou d'un débord garde sa longueur imposée (`_libres`), pour toutes ses sections.
  Chaque vérification rendue garde son tronçon et son INTERVALLE (« intervalle » : les deux points tenus qui encadrent la
  section, la semelle comprimée, L_d, en m) ; l'écran et la note écrivent le L_d de l'occurrence qui gouverne (l'hypothèse
  « Déversement … : L_d = … m » et λ_e,d), aux trois formats.

  POURQUOI PAS UNE LONGUEUR UNIQUE PAR ZONE (« le plus long intervalle qui rencontre la zone de même signe ») : elle donne
  à toute la zone l'intervalle qu'une racine de M vient d'effleurer, et le taux saute encore. IPE 300 encastrée en 0,
  appuyée en 8 m, sans poids propre, G = 5 kN/m, Q = P à 4 m, maintiens bas tous les 0,25 m jusqu'à 1,75 m puis à
  2,002 m, hauts à 1…7 m : 47,62 % à P = 0,20 kN, 119,85 % à 0,25 kN (L_d de 0,252 à 5,998 m) ; section par section, 47,60
  → 47,69 % ; à Q nul, le dernier maintien bas à 1,99 puis 2,01 m : 47,24 % les deux fois (118,92 → 47,34 % avec une
  longueur par zone ; l'ancienne lecture : environ 150 %, L_d = 8 m).

  AVANT : un maintien d'une seule semelle ne comptait que si le moment, lu en 23 points du tronçon (i·L/24), gardait un
  seul signe sur tout le tronçon — une zone négative plus courte que L/24 n'était pas vue, une plus longue faisait tomber
  les maintiens du tronçon entier —, et le plus long intervalle servait à toutes ses sections. LE CAS DU SAUT : IPE 300,
  travée 6 m + débord droit 0,30 m, sans poids propre, G = 5 kN/m sur la travée, Q = P au bout (6,30 m), un maintien
  haut à 3 m ; sous G + Q, la racine de M est en x0 = 6 − 0,02·P. Jusqu'à P = 12,50 kN, elle est sur le 23e point
  (5,75 m) ou au-delà : H-DEV 42,40 % (G, x = 3 m, L_d = 3 m) ; dès 12,55 kN, la zone [x0 ; 6] (25 cm, M = −0,3·P ≈
  −3,77 kN·m à l'appui) est vue : 61,33 % (G + Q, L_d = 6 m ; 61,31 % à 12,6 kN). Section par section, de 12,0 à
  13,0 kN : H-DEV reste à 42,40 % (G, x = 3 m, L_d = 3 m) ; la zone négative est vérifiée avec SA semelle, la basse,
  tenue aux seuls bouts (L_d = 6 m : 3,78 kN·m, 11,2 %). La règle « toute zone négative retire le maintien », que le
  bureau n'a pas retenue, donnerait 61,57 → 61,14 % (66,36 % à P = 1 kN, où la zone n'a que 2 cm).

  DES TAUX PUBLIÉS BAISSENT, par décision du bureau : 61,33 → 42,40 % au-delà de 12,55 kN dans le cas du saut ; et sur un
  tronçon d'UN SEUL SIGNE aux maintiens inégaux, chaque section prend désormais SON intervalle (le plus long ne sert plus
  à toutes) : IPE 300 de 6 m, G = Q = 5 kN/m, maintiens hauts à 2,5 et 3,5 m, H-DEV 81,04 → 78,79 % (x = 2,5 m, L_d =
  2,5 m ; l'ancienne lecture prenait 2,5 m au milieu, où l'intervalle tenu n'a que 1 m). ET UNE LIGNE MONTE : la
  contrainte équivalente (H-EQ, σ_eq = √(σ² + 3τ²) où σ porte φ_ed) se lit désormais aussi aux abscisses des maintiens ;
  là où l'effort tranchant n'y est pas nul, elle vaut presque H-DEV en cette section (cas du saut : H-EQ 13,09 → 38,84 %
  à 12,6 kN, en x = 3 m sous G + Q, où V = −0,05·P ; continue de 39,01 % à 12,0 kN à 38,72 % à 13,0 kN). CE QUE LA
  RÈGLE A DÉPLACÉ (mesuré le 17/12/2026) — sur 400 barres tirées au hasard (graine 11), H-DEV change sur 56 et BAISSE sur
  toutes, de −0,002 à −244,5 points : 54 ont un tronçon à maintien d'une seule semelle où M change de signe (l'ancienne
  lecture y retirait les maintiens du tronçon entier ; IPE 200 continue 5,96 + 8,04 + 6,49 m tenue en haut : 1 024,6 →
  780,1 %), 2 sont d'un seul signe aux maintiens inégaux (−0,28 et −1,61 point) ; H-EQ change sur 60 (57 baisses, 3
  hausses de +0,008 à +4,67 points, aux abscisses des maintiens) ; le taux de la méthode baisse sur 58 barres et ne monte
  sur aucune ; 4 verdicts quittent « non conforme » (105,8 → 98,3 % ; 110,7 → 86,3 %, hors domaine ; 100,1 → 79,4 % ;
  206,9 → 92,7 %). Sur les 1 295 barres des suites, H-DEV ne bouge qu'au bruit (6 barres, moins de 10⁻⁹ en relatif : les
  points tenus arrondis à 10⁻⁹ m) ; H-EQ change sur 18 — 14 d'un seul signe aux maintiens inégaux (de −0,74 à +0,91
  point) et 4 PRS de 28 m tenus en haut tous les 5,6 m (11,10 → 155,90 % en x = 11,2 m, sous H-DEV, 162,38 %, qui
  gouverne) ; aucun verdict, aucun pied, aucune flèche ne change. L'Eurocode 3, l'âme et la flèche ne bougent sur aucune
  barre des deux corpus.

  La garde : `tests/test_barre_els_semelle.py` — le cas du saut (12,0 → 13,0 kN par 0,05) et le cas construit (P de 0,05
  à 0,30 kN ; Q nul, dernier maintien bas à 1,99 puis 2,01 m), sans saut, contre une lecture INDÉPENDANTE de la règle
  (moment et effort tranchant en forme fermée, intervalles relus, historique.verifier appelé comme le moteur) et une
  lecture DENSE de H-DEV (1 mm, les deux côtés des points tenus) ; la continuité seule ne voit pas la règle « toute zone
  négative retire le maintien » (continue sur cet intervalle) : ce sont les valeurs qui la refusent. Mutations jouées
  dans une copie (17/12/2026), toutes rouges : la lecture en 23 points remise (25 contrôles, et `tests/test_grilles.py`) ;
  « un seul signe sur tout le tronçon » remis, au signe exact (27 ; la continuité du cas du saut reste verte, ses valeurs
  rougissent) ; une longueur unique par zone (18 : 47,35 → 120,07 %) ; l'intervalle coupé à la racine de M (2) ; un
  maintien de l'autre semelle compté (2) ; les abscisses des maintiens retirées des sections (5 : 62,98 %) ; une section
  où M est nul sautée (1 : H-EQ à l'appui). Le harnais (`site/web/verifier_site.js`, CONFIGS_B « saut », 12,6 kN au bout)
  lit aux trois formats la ligne « Déversement 42 % … x = 3,00 m », sa fenêtre (η = 42,4 %, λ_e,d sur L_d = 300 cm) et
  « L_d = 3,00 m » dans « Tout le calcul » ; joué sur le site d'avant, il rougit (« Déversement 61 % … x = 2,87 m »,
  « L_d = 6,00 m »). `tests/test_grilles.py` refuse le retour d'une lecture sur une grille.
- Les deux méthodes : un appui à une somme de portées inexacte en binaire (3,37 + 2,18 = 5,550000000000001) est reconnu
  à 10⁻⁹·max(1, L) près (rdm/poutres.py, lot B) ; avant, l'abscisse lue à 5,55 perdait le côté droit de l'appui et le
  moment maximal de la travée suivante (IPE 300, 3,37 + 2,18 + 3,45 m : E-My 27,5 % au lieu de 28,6 %, E-Vz 22,7 % au
  lieu de 23,3 %, H-DEV 60,4 % au lieu de 63,7 %, selon le sens de dessin). Une charge ponctuelle ou un couple tapé
  sur un tel appui (lot DH, 16/12/2026 : 2,493 + 9,367 = 11,860000000000001, la charge à 11,86) est POSÉ sur l'appui
  (`rdm/poutres._repartir`, même tolérance) ; avant, il tombait 10⁻¹⁵ m dans la travée, et l'effort tranchant du bout
  le comptait en plus de sa réaction — E-Vz 373,1 kN au lieu de 190,8 (du côté sûr, mais faux).
- Ce que ces deux lectures justes déplacent (balayage du lot B ; à attendre, ce n'est pas un réglage) : Eurocode 3,
  E-MV jusqu'à +22 %, E-Vz +10,5 %, E-Mb +6,7 % ; méthode ELS, H-EQ jusqu'à +13,1 %, et des baisses — jusqu'à −2,1 %,
  puis jusqu'à −15 % quand l'effort tranchant du côté droit d'une frontière n'est plus lu avec le L_d du tronçon de
  gauche. Une abscisse TAPÉE au bout d'une barre à portées sommées (2,8 + 3,4 m : une fin de charge ou un maintien à
  6,2) est ramenée au bout dans la même tolérance (`rdm/poutres.ramener`, intégration du lot B) ; au-delà (6,2 + 10⁻⁶),
  elle reste refusée.
- Hypothèses dites dans la note : les appuis tiennent le déplacement latéral et la torsion (fourches) ; une console est
  encastrée à sa racine.
- Longueurs de flambement d'un champ vide (`moteur._longueurs`) : axe fort, la plus grande travée ; axe faible, le plus
  long tronçon entre sections tenues ; la torsion prend celle de l'axe faible. Une CONSOLE : 2,1·L autour des DEUX axes
  tant que son bout est libre — il se déplace latéralement comme dans le plan (brief § 13.3, « encastrée – libre », u
  recommandé 2,1 ; `moteur.U_CONSOLE`). Lot B : l'axe faible prenait L, défaut non conservatif corrigé (console de 2 m :
  2 → 4 m, puis 4,2 m à l'intégration : 2 → 2,1). La longueur proposée EST la longueur de flambement ; u reste le
  multiplicateur saisi (1 par défaut). Un maintien complet au bout en fait une section tenue : la plus grande distance
  entre sections tenues. Des maintiens complets intermédiaires seuls laissent 2,1·L (la longueur exacte est plus courte —
  3,77 m pour une console de 3 m tenue à mi-longueur, au lieu de 6,30 — mais la partie libre ne se prend pas isolément
  sans justification) : hypothèse prudente, avis « À VÉRIFIER » d'une ligne, dit une fois (sous la première méthode
  rendue) et seulement si la barre est comprimée — sans N > 0, L_cr,z ne change aucun résultat. Une longueur saisie est
  prise telle quelle.
- Méthode ELS d'une console à bout libre (intégration du lot B) : le bout libre n'est plus compté comme une section tenue
  (L_d valait la longueur de la console) ; L_d = 2,1·L, la règle du flambement, maintiens intermédiaires non comptés, et
  le déversement est « hors domaine » (la formule des classeurs suppose deux sections tenues ; brief § 6.2, point 8) :
  calcul pour information, jamais « vérifié », À VÉRIFIER. IPE 300 de 3 m, 20 kN au bout : H-DEV 113 % → 185 % ;
  IPE 240 de 2 m tenu à 1 m, N = 50 kN : 38 % (« ok ») → 67 % (« hors domaine »). Un maintien complet au bout : L_d =
  la longueur de la console, dans le domaine.
- Une méthode qui REFUSE la barre (une paroi de plus de 80 mm : au-delà du domaine du module ; une section sans courbe)
  est rendue « non couverte » avec son motif ; l'autre reste calculée. Depuis le lot A, la méthode ELS refuse elle aussi
  au-delà de 80 mm (13 HD et HL du catalogue).
- Hors de la barre chargée (v1) : la flexion d'axe faible et les charges horizontales (le mode « efforts » les
  prend) ; la flèche de service est donnée à titre d'information, sans verdict (à l'écran ; dans la note A3, au
  récapitulatif de chaque barre).
- **La flèche de service, zone par zone** (décisions du propriétaire du 14/12/2026, « Corriger », et du 15/12/2026,
  « Le plus petit L/… » ; lot NA8). La barre est découpée en ZONES : le débord gauche, chaque travée, le débord droit,
  ou la console entière. Chaque zone est rapportée à SA longueur : une travée à sa portée, une console et un débord à
  2 × leur longueur (`FACTEUR_BOUT_LIBRE`, défini UNE fois, dans `rdm/poutres.py`, et importé par le moteur : lot DH,
  K6.0). La flèche rendue est celle du **plus petit L/f**, toutes zones et toutes combinaisons de service confondues — la
  zone la plus proche de sa limite, « la vérification qu'on ferait à la main ». Elle est **EXACTE** (lot DH, K7.1,
  16/12/2026) : le chercheur d'extrêmes la lit aux points de la grille, aux sections et aux racines de θ de la zone
  (`Recherche.max_abs`) — le plus grand |f| d'une zone est à un bout ou là où θ s'annule. Avant, elle était lue sur la
  grille seule (pas L_zone/40) : |f| sous-estimée d'au plus ½·κ·(h/2)² en relatif, « environ 0,2 % au plus » —
  0,17 % sur une bi-encastrée de 8 m (G = 0,5 kN/m, N = 150 kN, Q = 50 kN à 4,21 m), dont le pied disait
  « 7,8 mm · L/1 020 » ; exact : 7,85 mm, L/1 018,5, « 7,9 mm · L/1 019 ». Deux L/f égaux à 10⁻⁹ près en relatif
  (`EGALITE_FLECHE`) : la plus à GAUCHE, puis la première combinaison (une barre symétrique ne dépend plus du bruit
  d'arrondi : la continue 5 + 5 m passe de x = 7,88 à 2,13 m — 2,11 m, 5·(1 + √33)/16, depuis qu'elle est exacte). Le
  moteur NOMME la
  zone (`statique["fleche"]` : `valeur`, `x`, `combinaison`, `rapport`, et `origine`, `travee`, `longueur`, `facteur`,
  `L_ref`, `portee`) ; l'écran et la note écrivent la BASE du L, le même texte aux mêmes octets — « L/… » et la base
  chacun d'un tenant, ses espaces insécables : ni la note ni l'écran étroit ne les coupent (`fleche.rapport_fleche`) :
  « 10,5 mm · L/383, L = 2 × 2,00 m » (un débord), « L = 2 × 3,00 m » (une console), « L = L2 = 3,00 m » (une travée
  parmi des travées inégales, numérotée comme le bandeau de la note), « L = 6,00 m » (la travée d'une barre à débord :
  sans elle, au téléphone, sans survol, rien ne dirait si L vaut la travée ou 2 × le débord). La base ne s'écrit pas
  quand la barre n'a qu'une longueur de référence (des travées toutes égales, ni console ni débord : `portee`) — la
  portée que la tête de l'écran et le bandeau donnent déjà. La longueur à deux décimales, comme le bandeau ; trois quand
  la saisie a un millimètre (« L = 2 × 0,125 m ») ; jamais plus. Le survol : « Flèche de service la plus défavorable
  (G + Q, à 8,00 m) ». **La conséquence acceptée le 15/12/2026** : un débord non chargé l'emporte presque toujours,
  même court — sa pointe suit la rotation de l'appui (f ≈ θ·a, donc L/f ≈ 2/θ quelle que soit sa longueur a) : 6 m et
  un débord de 0,05 m, « 0,3 mm · L/374, L = 2 × 0,05 m » ; débord gauche de 1,50 m, « 7,9 mm · L/379, L = 2 × 1,50 m »
  — les 10,0 mm de la travée (L/599, L/602) ne s'affichent plus. À l'extrême (relecture NA8), un débord de 1 mm gouverne
  encore : « 0,0 mm · L/374, L = 2 × 0,001 m », et son abscisse est le bout du débord (« à 6,001 m », « x = 6,001 m » dans
  la note — elle tombe sur le millimètre et s'écrit comme la saisie, lot DH, K5.2 ; écrite au centimètre jusqu'au 17/12/2026,
  elle tombait sur l'appui, « 6,00 m ») ; à 1 cm, « 0,1 mm · L/374, L = 2 × 0,01 m », x = 6,01 m.
  *Avant* : la plus grande |f| de la barre, rapportée à max(plus grande travée × (2 si console), 2 × chaque débord) sans
  regarder où elle était — 6 m et un débord droit de 2 m affichait L/574 au lieu de L/383, un débord gauche de 1,50 m
  L/602 au lieu de L/379 (NON CONSERVATIF).
  *Où* : `acier/barre/moteur.py` (`_zones`, `_zone_de`, `_travee_de` — la travée de C_mi,0 lit les mêmes zones —,
  `_fleche_retenue`) ; `api_web/fleche.py` (`longueur_base`, `base_fleche`, `rapport_fleche` — depuis le lot DH, 16/12/2026,
  l'écriture unique du rapport de flèche pour tout le site ; `api_web/profil_mots.py` n'en garde que les enveloppes
  `base_fleche` et `rapport_fleche`) ;
  `api_web/profil_resultat.py` (`pied`) ; `api_web/note_profil_page.py` (`fleche` : « L/… » et la base d'un tenant).
  *Preuve* : `tests/test_barre_moteur.py` § 11 — contre l'ORACLE `outils/oracle_fleche_zones.py` (déplacements en long
  double et formules fermées, sans le code du moteur ; numpy et scipy, lancé à la main, jamais importé), figé dans
  `tests/ref_fleche_zones.json` (35 barres, ses deux empreintes recalculées ; la précision que son en-tête annonce,
  ≤ 10⁻⁵, confrontée à ses sorties) ; `tests/test_api_web_profil.py` § 24 ; `tests/test_note_profil.py` § 9 et § 10 ;
  chaque contrôle a sa mutation. Depuis le 24/12/2026, la flèche suit la disposition défavorable des charges d'exploitation
  (§ 5.8 : continue 3 × 6 m, L/1 132 → L/936) ; l'oracle combine des cas entiers, ses barres portent « Q d'un bloc ».
- R2 du brief, de bout en bout depuis les charges (critère du lot C, `tests/test_barre_moteur.py`) : M_Ed 68,70 kN·m,
  V_Ed 27,80 kN ; déversement Eurocode 3 sur la semelle haute 109,9 % (M_cr 86,36 kN·m, le catalogue du site ; le
  brief : 1,093 avec 86,98), 89,0 % au centre de cisaillement (brief 0,887) — et 143,7 % par la méthode ELS
  (déversement des classeurs, lot B ; 184 % avec l'ancienne formule de la doc, Q4).

**Intégration** : dans « Choix de profilé » (demande du propriétaire). Le module garde ce qu'il sait faire — comparer
des profilés et retenir le plus léger qui tient — et gagne la barre : ses appuis, ses charges, ses maintiens, ses
raidisseurs ; ses deux méthodes ; sa note. La copie de l'ancien écran (`acier/choix_profil`) est remplacée quand le
nouvel écran la couvre ; le module « Flambement » reste en l'état (`AMELIORATIONS_PAR_MODULE.md`, A1).

**L'écran et la note** (lot 6, 14/11/2026). Le module « Choix de profilé » est l'écran des barres ; son ancien écran
(un profilé, une flexion, `acier/choix_profil`) n'est plus chargé par le site.

| Fichier | Rôle |
|---|---|
| `api_web/profil.py` | la note (version 2 : `{"zero_saisi": true, "elements": [barre…], "actif"}` — sans changer de version : le site d'avant le lot B relit une note neuve telle quelle, ou la refuse si une donnée y est vide ; mais il suffit qu'il l'OUVRE pour la réécrire sans la clé, ses 0 saisis redevenant « non saisis »), ses saisies, le sélecteur de profilés, les vues, la relecture des notes de la version 1 et du site d'avant le lot B (sans « zero_saisi », un 0 de s_s ou de c est « non saisi ») ; une autre version — ou une version qui n'est pas un entier — est refusée |
| `api_web/profil_saisie.py` | la colonne de gauche : cinq rubriques — Barre, Charges (ou Efforts), Maintiens et flambement, Appuis (barre chargée qui a un appui simple), Méthodes ; chaque champ du lot C seulement là où il compte |
| `api_web/profil_resultat.py` | la colonne de droite et les fenêtres de calcul : un verdict par méthode, un bloc par méthode, la comparaison, les paramètres à confirmer |
| `api_web/profil_mots.py` | les mots et les nombres de l'écran — et de la note |
| `api_web/fleche.py` | le rapport de flèche « L/… » et sa base, écrits une fois pour tout le site (lot DH, 16/12/2026) : le choix de profilé, la bibliothèque « Autres », le bois |
| `api_web/dessin_barre.py` | la barre : ses cas de charge, ses appuis, ses maintiens, les enveloppes de M et de V ; les taux de toutes les vérifications |
| `api_web/dessin_profil.py` | la section à l'échelle (I, H, tubes ronds, carrés, rectangulaires) ; les contraintes dans la section (mise à jour 1) |
| `api_web/note_profil.py` | la note PDF : son nom, les infos du document, l'appel du générateur (signature inchangée) |
| `api_web/note_profil_a3.py` | le document A3 (13/12/2026, § 9.5) : la garde, le récapitulatif des barres, une note par barre |
| `api_web/note_profil_page.py` | la page A3 d'une barre : bandeau, chapitres de données, vérifications, récapitulatif, conclusion |
| `api_web/note_profil_vues.py` | les vues de la colonne grise : la barre chargée et la section, dessinées par l'écran |

- **Une barre garde ses deux modes** : passer de « barre chargée » à « efforts imposés » ne perd aucune saisie. La barre
  neuve est une IPE 300 de 6 m, tenue à mi-portée : elle tient par les deux méthodes (ELS 88,4 % depuis le lot B, le
  déversement des classeurs — 74 % avant ; Eurocode 3 57,6 %) ; son âme est « bloqué » tant que s_s n'est pas saisi
  (157 % à la borne s_s = 0, brief § 8.3 point 5). Sans ce maintien : ELS 139,3 %, Eurocode 3 112,8 %.
- **Un verdict par méthode**, jamais un seul chiffre : la méthode ELS et l'Eurocode 3 ne comparent pas la même
  chose (des contraintes de service à σ_adm ; des efforts pondérés à des résistances). Le bloc « Comparaison » met leurs
  taux côte à côte, sujet par sujet.
- **Chaque vérification ouvre SA fenêtre de calcul** : ses formules, écrites par `ecriture.py`, la combinaison et
  l'abscisse où elle a été trouvée. « Tout le calcul » d'une méthode y ajoute le bilan de ses combinaisons.
- **Un seul arrondi d'affichage** : le demi vers l'extérieur, sur la valeur exacte — la règle de l'écran
  (`api_web/commun.fr`) et des moteurs (`acier/js.to_fixed`), appelée par `resultat.fixe`. Une formule, une phrase, un
  tableau et la fiche du catalogue écrivent donc le même chiffre d'un même nombre. Trouvé sur une photo du lot 4 :
  un raidisseur qui porte 1950 × 235 / 10³ = 458,25 kN s'écrivait « 458,3 kN » au tableau et « 458,2 kN » au bout de sa
  formule — l'arrondi de Python va au chiffre pair sur un demi exact. Le même défaut touchait 29 valeurs du catalogue
  (HEB 180 : I_y = 3 831,25 cm⁴, écrit « 3 831,2 » dans la barre et « 3 831,3 » dans le catalogue). Aucun calcul ne
  change : seul le dernier chiffre ÉCRIT d'un demi exact. `tests/test_barre_ecriture.py` et `tests/test_api_web_profil.py`
  refusent qu'un format de Python (« {x:.1f} ») revienne écrire un nombre du module.
- **Une saisie se relit telle que saisie** (lot DH, K5.2 ; décisions du 17/12/2026). Toute ligne qui ÉCRIT une donnée
  saisie — note, écran, dessin — l'écrit par `C.saisie(x, nd, 3)`, nd les décimales de son unité (2 en m, 1 en kN, 0 en
  mm) : une saisie ronde garde ses octets (« 6,00 m », « 30,0 kN »), 6,005 m, 0,125 m, 420,125 kN ou s_s = 80,5 mm se
  relisent tels quels (avant : « débord 0,13 m » pour 0,125, « x = 6,13 m » à côté de « L = 6,125 m »). Toute abscisse
  ou longueur en mètres passe par `C.metres` (`docs/site/MODULES_SITE.md` § 4 bis ; dans le moteur, sa copie nommée
  `longueurs.metres`) : l'écriture de la saisie quand la valeur tombe sur le millimètre (un appui, un maintien, une borne
  de charge, le bout d'un débord, un tronçon, L_d, une longueur d'Euler arrondie au millimètre), deux décimales pour une
  position calculée (« x = 2,22 m », l'extrême de la console de 4 m). Les maintiens réguliers s'écrivent comme le geste
  les garde (« 3,111 · 6,222 · … », au millimètre). Ne la suit pas, par décision : une SUBSTITUTION (la valeur dans
  une formule développée garde l'écriture du calcul, « 420,1 ») — justifiée par son contexte dans `JUSTIFIES` de
  `tests/test_saisies_relues.py`, jamais une à une. Garde : `tests/test_saisies_relues.py` (le registre du choix de
  profilé est vide : ses 75 entrées sont sorties) ; les départs « 6,005 avec un maintien, débord 0,125 » y sont joués.
- **Un Ed SAISI s'écrit tel que saisi, aussi dans une ligne « Ed ≤ Rd »** (lot DH, étape 4, R10 ; décision du bureau du
  18/12/2026, précisée le 19/12/2026). Le moteur le NOMME : en efforts imposés, chaque vérification (méthode ELS,
  Eurocode 3, âme) porte `ed_saisi` (`moteur.nommer_ed_saisi`, `moteur.ed_saisi`, `moteur.efforts_saisis`,
  `moteur.ED_EFFORTS`) — vrai quand l'effort que nomme le premier membre de son critère entre TEL QUE SAISI : sans le
  poids propre que les interrupteurs y ajoutent (« dans P » : N ; « en flexion » : My et Vz), une seule composante non
  nulle (une résultante, M_Ed ou V_Ed d'un tube rond, est calculée), égal à la saisie ; jamais en barre chargée. La
  règle « la valeur tombe sur le millième » est refusée : un V z,Ed calculé de 27,801 (R2) y passait. L'écran
  (`api_web/profil_mots.ed` : la ligne de la vérification, la table de sa fenêtre) l'écrit par `C.saisie(x, 1, 3)`, la
  copie nommée de l'écrivain du moteur `acier.ecriture.saisie` (une décimale au moins, trois au plus, milliers fins,
  comme la résistance de sa ligne, « 1 835,0 ») : « N Ed 420,125 ≤ N c,Rd … », « M z,Ed 6,125 ≤ M c,z,Rd … »,
  « N Ed = 420,125 kN ». La note (`developpement.fin` : la fin de chapitre et la case Ed du récapitulatif, par
  `SubSaisie` / `saisie` / `decimales_saisie` du gabarit `acier/note_a3/developpement.py`) l'écrit avec les décimales
  de la saisie (`acier.ecriture.decimales`, trois au plus), à la manière de la note — zéros inutiles ôtés, sans
  milliers, comme la résistance de sa ligne (« 1835 ») : « NEd = 420,125 kN », « My,Ed = 28,125 kNm », « 290 kN » (avant :
  « 420,1 », « 28,13 » sous « N = 420,125 kN » de la page 2) ; la ligne du taux qui le reprend l'écrit à l'identique
  (« η = 420,125/1835 ») — la garde de cohérence des notes A3 (`tests/note_a3_evaluateur.py` : un symbole s'imprime
  partout comme sur sa ligne) a refusé « P = 290,0 kN » au-dessus de « η = 290/1835 », et « 1 234,5 » ne se lirait pas
  dans une formule (étape 5 : les formules écrivent désormais leurs milliers à l'espace fine, l'évaluateur les relit —
  « η = 420,125/1 835 »). Un Ed calculé garde sa règle (au dixième à l'écran, quatre chiffres significatifs dans la note). L'entrée « Ed ≤ Rd » du choix de profilé est SORTIE de `JUSTIFIES` (56 lieux justifiés de moins : 164 → 108,
  il ne reste que des substitutions). Preuves : `tests/test_api_web_profil_resultat.py` § 10 et `tests/test_note_profil.py`
  § 14 (sondes N 420,125, My 28,125, Mz 6,125 ; poids propre ; barre chargée ; mutations : r1 remis à l'écran, quatre
  chiffres remis en fin de chapitre → rouge).
- **Les textes des dessins sur une place LIBRE** (lot DH, K1.1 ; décisions du 17/12/2026). La barre (`dessin_barre`) et
  les contraintes dans la section (`dessin_profil`) posent leurs textes par LA règle de place libre du dépôt
  (`rdm/placement.py`, `docs/site/MODULES_SITE.md` § 4 bis) : à leur taille FINALE, contre tous les textes déjà posés,
  avec un écart lisible (côte à côte, 1/6 de la plus petite des deux tailles ; l'un sur l'autre, 0,5 pt imprimé) ; sans
  place, une LIGNE DE PLUS — jamais une place prise. L'écriture est DONNÉE avant le placement (`dessin_profil.Ecriture`,
  `dessin_barre.Ecriture`) : l'écran, ses tailles et une largeur estimée PRUDENTE (`dessin_profil.largeur_ecran`,
  au-dessus d'Inter et d'Arial) ; la note, la table des tailles de son kit et ses nombres (`note_profil_vues.
  ecriture_contraintes`), le facteur de ses polices et ses unités (`ecriture_barre`), la métrique de sa police (Carlito)
  — et rien n'y change après (la note « harmonisait » les contraintes et grossissait la barre APRÈS coup). Ce que l'œil
  voit : « comprimée » ne touche plus « 27,71 » (il passe à la ligne) ; des portées trop serrées pour leur cote passent
  en quinconce (« L1 = 6,00 mL2 = 6,00 m » disparaît) ; la valeur de l'autre fibre et le nom de la limite suivent la même
  règle (la marge `MARGE_NOM` est dans la largeur prudente de l'écran). LA MARGE GAUCHE de la barre (décision Q-K a) se
  calcule sur le nom de cas — ou sa nature — le plus large à sa taille finale, mesuré par la police de l'appelant, suivi de
  l'écart lisible : « Permanentes », « Exploitation », « NeigeToiture », « ABCDEFGHIJK0 » ne passent plus sous les fonds
  des charges ; un nom court garde la marge de 78 (la poutre raccourcit d'autant, sinon). Preuves : `tests/test_placement.py`
  (la règle ; ses seuils liés à ceux du juge des dessins ; l'encre dans la boîte), `tests/test_dessins_profil.py` (le juge
  des notes sur les quatre cas du registre, avec et sans les taux ; le SVG peint est le SVG posé ; la marge ; la largeur
  prudente de l'écran), `tests/test_note_profil.py` § 8, `tests/test_barre_maj1.py` (le nom de la limite).
- **Le sélecteur** : les profilés de la famille de la barre (ou de celles qu'on coche), triés par masse, chacun vérifié
  par le moteur — les DEUX méthodes, toujours (lot C, C0d) ; ✓ le retenu, ★ le plus léger qui tient aux deux.
- **Une note de la version 1** (l'ancien écran) est relue en « efforts imposés », Eurocode seul : ses efforts de calcul,
  sa longueur de flambement, son profilé.
- **La note PDF** a la planche des notes Poutre et Dalle (`ndc_pdf/styles.py` : le panneau de gauche et son dessin, deux
  colonnes de calcul, des vérifications numérotées, une bande de verdict ; une planche qui déborde se poursuit sur une
  page suivante). Depuis le lot C (C5, § 9.4), elle imprime ce que son OPTION dit (« Les deux », « Méthode ELS »,
  « Eurocode 3 »), dans l'ordre du brief § 9 : la barre et les hypothèses communes, la synthèse, les écarts avec les
  classeurs, le détail de chaque méthode, l'âme, les décisions du bureau, les paramètres à confirmer, ce que la note
  ne vérifie pas. Le dessin du panneau est celui de l'écran, peint tel
  quel ; chaque formule est la ligne de la fenêtre de calcul. Deux allégements, pour la lecture : la ligne du taux n'est
  pas répétée (le verdict dit les deux membres et le taux) ; (6.62) ne réécrit pas les facteurs que (6.61) vient
  d'écrire. Sous le nom de la barre, la garde et l'en-tête écrivent le taux AVANT la méthode, comme le verdict de
  l'écran (« S235 · 6,00 m · 74 % ELS · 58 % Eurocode 3 » : « Eurocode 3 9 % » se lisait « 39 % ») ; l'en-tête
  d'une planche garde ce résumé entier s'il tient, sinon ses seuls taux, sinon rien — et un nom qui passerait sous la
  pastille d'état cède par « … » (un nom de 60 caractères, sur la garde).
- **Ce que le kit des notes a reçu** (`ndc_pdf`, sans effet sur les notes qui ne s'en servent pas — les notes de la
  poutre et des fondations de grues sortent identiques, page à page) : `\bar{λ}` (mathx) ; trois genres d'éléments d'une
  planche — une substitution repliée sur ses « = » et, si une ligne dépasse encore la colonne, coupée devant un
  opérateur (jamais réduite tant qu'elle peut se couper) ; un paragraphe en texte riche ; un petit tableau — ; un
  verdict en texte riche, avec son taux calé à droite ; la hauteur à garder sous la figure du panneau (`reserve`) ; le
  peintre des dessins en mode riche (indices des symboles, aires translucides).
- **Trouvé en faisant le lot, et corrigé** : le facteur de déversement écrit « χ_LT » alors que sa valeur était celle
  de χ_LT,mod (le contrôle « une grandeur écrite deux fois garde sa valeur », 199 000 termes) ; les enveloppes de M et
  de V portent LEURS abscisses, doublées là où le diagramme saute (le tracé prenait le zéro du dehors aux deux bouts) ;
  « N_Ed/N_cr,y = N_Ed/N_cr,y = … » écrit deux fois ; la section d'un tube rond, que l'écran ne savait pas dessiner
  (il n'a ni h ni b) — trouvé par la suite de la note ; le nom d'une barre borné à 40 caractères, quand un élément du
  site en admet 60 partout (dalle, cornière, fondation de grue) — trouvé par le harnais du navigateur, qui en saisit 58
  sur la tablette en portrait : la borne est 60 (`profil.NOM_MAX`), 12 pour le nom d'un cas de charge, qui s'écrit sur
  le dessin (`NOM_CAS_MAX`).
- **Trouvé par le harnais des barres** (filtre « barres », ci-dessous), et corrigé : le titre d'un bloc de méthode
  ROGNÉ dès que son état est long (« MÉTHODE HIS… » devant « Conforme, attention · 97 % » ou « Non conforme ·
  179 % ») — le bloc porte le titre court, celui du bouton de la rubrique Méthodes (« Historique », « ELS » depuis le
  16/11/2026), et la feuille du
  module fait passer l'état dessous plutôt que de rogner un titre ; sur une poutre continue, la cote du minimum de V
  (au milieu de la barre) écrite SUR la légende des maintiens — vu à l'œil sur une capture, mesuré depuis par le
  harnais (aucun texte du dessin n'en recouvre un autre) et par `tests/test_api_web_profil.py` ; une portée hors des
  bornes de son champ refusée par la page sans dire la borne (« Valeur refusée : « 80 » ») — le refus dit sa raison,
  pour tous les modules (`js/commun.js`, `valeurSaisie` et `motRefus` : « … — entre 0,05 et 60 »).
- **Trouvé par la batterie complète**, et corrigé : (1) la ligne « Profilé » disait « plus léger : IPE 300 » seulement
  quand le sélecteur avait déjà vérifié la famille — le résultat d'une note dépendait de ce qui avait été ouvert avant,
  ce que le moteur partagé du site interdit (un écran rend ce que rend un moteur neuf : `tests/test_moteur_partage.py`,
  P1, la référence rejouée dans l'ordre inverse dans le même interpréteur). La ligne ne le dit plus ; il se lit dans le
  sélecteur (★), et `tests/test_api_web_profil.py` garde que la même note rend les mêmes octets, sélecteur ouvert ou non
  (A12 : le redire sur la ligne, calculé en tâche de fond ?). (2) Le mot calé à droite d'un verdict de la note
  s'appelait « droite » dans le kit — un verdict porte déjà « gauche », « op », « droite », les deux membres de ce
  qu'il compare (`ndc_pdf/data.py`) : la note de démonstration du kit imprimait son membre de droite une seconde fois
  (`tests/test_export_pdf_ndc.py` : texte et pixels de la référence). La clé s'appelle « cale ». (3)
  `tests/test_note_identification.py` ne connaissait pas la note des barres : elle y est, avec les huit autres — le nom,
  le chantier, l'indice et la date de la note du site, aux endroits prévus.
- **Le harnais du navigateur** (`site/web/verifier_site.js`) : le contrôle commun (« module:profil », « formats:profil »)
  ouvre la barre neuve aux cinq formats ; « note_pdf » télécharge la note riche aux trois formats et y relit les taux de
  l'écran ; le filtre **« barres »** (rejoué par « module:profil ») joue les GESTES de l'ingénieur sur une même note —
  une charge saisie, une ponctuelle ajoutée, déplacée, retirée, le maintien retiré puis remis, la poutre continue de
  trois travées, les méthodes, un profilé choisi dans le sélecteur (la page, sélecteur ouvert, rend ce que rend le témoin, qui ne l'a pas ouvert),
  deux saisies refusées (par la page, par le moteur), les efforts imposés et le retour à la barre chargée. Son TÉMOIN : les mêmes gestes rejoués hors du navigateur par le
  moteur du dépôt (CPython) ; après chaque geste, le texte de la colonne des résultats, les textes du dessin de la barre
  et la liste des vues sont ceux du témoin — un bouton qui enverrait un autre champ, un paquet du moteur en retard sur
  le dépôt, un nombre que Pyodide calculerait autrement se voient là. Puis trois barres plus chargées que la neuve (une
  ponctuelle ; trois travées et trois cas ; des efforts imposés) aux trois formats : rien ne déborde, aucun nom coupé,
  chaque valeur lisible dans son champ, les cibles au doigt, le dessin visible et sans texte sur un autre.
- **Mesuré** (Chromium sans tête, moteur dans le navigateur) : moteur prêt en 3,5 s ; un recalcul en 0,13 s ; le
  sélecteur d'une famille de 23 profilés en 0,8 s. La note, hors navigateur : 0,5 s pour une barre, 1,1 s pour trois.

**Les contraintes dans la section** (mise à jour 1, étape 2 ; `dessin_profil.contraintes`, `volets`). Un à trois volets :
la coupe peinte (40 bandes, la teinte monte avec la contrainte rapportée à sa limite) et son diagramme le long de la hauteur.
- **Rien n'est recalculé** : chaque vérification rend les grandeurs de SA section, `v["section"] = {N, My, Mz, Vz, Vy, sigma,
  tau}` (H-SIGMA, H-DEV, H-EQ ; E-My en élastique seulement, avec sa limite f_y/γ_M0). Le maximum dessiné est la valeur de
  la formule.
- « Flexion » : σ(z) = N/A + M_y·(z − z_g)/I_y — la section du déversement (H-DEV) quand N = 0 ; sous un effort normal, celle
  de la contrainte normale (H-SIGMA), car σ_M ne porte pas N. Eurocode 3 : M_Ed·z/I_y, limite f_y/γ_M0. Un profil remis à
  l'échelle de la formule (φ, PE, ou une somme de valeurs absolues) n'écrit pas la valeur de l'autre fibre : elle ne serait
  celle d'aucune formule. Les mots « comprimée » et « tendue » disent l'état réel de la fibre.
- « Cisaillement » : τ = V_z/A_âme sur l'âme ; repère σ_adm/√3 (un repère, pas une vérification). « Contrainte
  équivalente » : √(σ(z)² + 3τ²), τ sur toute la hauteur.
- Pas de dessin : tube rond, M_z ≠ 0 ; V_y ≠ 0 retire le cisaillement et l'équivalente.
- Écran : la vue « Contraintes » après « Section », les volets de la méthode affichée (« Les deux » : une rangée par
  méthode). Note : sous la dernière formule de « ELS · déversement » (ou contrainte normale), « ELS · contrainte
  équivalente » et « Eurocode 3 · flexion » en élastique ; le kit ne change pas.
- Contrôles : `tests/test_barre_maj1.py` (§ 7 à 11, avec les mutations de la relecture), le harnais « barres » (la vue sur
  les trois formats : visible, chaque texte dans le dessin, aucun sur un autre).

**L'âme et ses raidisseurs à l'écran et dans la note** (lot 4, `api_web/profil*.py`, `dessin_barre.py`,
`note_profil.py`).
- **La saisie** : une rubrique de plus, « Appuis » (barre chargée qui a un appui simple) — la barre POSÉE sur ses appuis
  ou tenue « par l'âme » ; posée, sa longueur d'appui s_s et son débord c en rive (mm). Chaque charge ponctuelle dit sa
  longueur d'appui (« à 3 m · sur 100 mm ») tant que les charges ne sont pas appliquées au centre de cisaillement. Une
  note d'avant se relit : posée, s_s = 0, c = 0.
- **Les résultats** : sous les verdicts des deux méthodes, UNE ligne « Âme » — et seulement s'il y a quelque chose à
  faire : des raidisseurs à poser (« Âme · Raidisseur : 2 plats 140 × 15 mm (charge à 2,00 m) », en or), une
  vérification qui ne passe pas ou qui n'est pas couverte (en rouge). Puis, après les blocs des méthodes, le bloc « Âme
  et raidisseurs » : son état (« Sans raidisseur · 77 % », « 1 raidisseur · 87 % »), une ligne par LIEU — sa décision,
  ce que sa vérification la plus défavorable compare, son taux — qui ouvre la fenêtre de calcul du lieu (toutes ses
  vérifications : l'âme seule et la flexion, ou la raison du raidisseur, son écrasement, son flambement). Le bloc
  s'efface quand rien n'appuie sur l'âme. La comparaison des deux méthodes porte le taux de l'âme sur une ligne à part,
  à cheval sur les deux colonnes : il vaut pour les deux. Le statut de la barre est le plus sévère des méthodes cochées
  ET de l'âme ; son taux affiché reste celui des méthodes (un raidisseur dimensionné au plus juste est souvent à 95 %
  et plus : c'est son métier).
- **Les dessins** : un raidisseur est un plat debout sur la barre, à son abscisse, avec sa légende ; la vue des taux a un
  groupe « Âme et raidisseurs », une barre par lieu (« Appui A · 2 plats 70 × 15 »).
- **La note** : après les méthodes, le bloc « Âme et raidisseurs — NBN EN 1993-1-5 » — « Contrôles complémentaires
  EN 1993-1-5 » dans une note « méthode ELS seule » (brief § 6.5) — : ses hypothèses, le tableau des décisions
  (lieu, force, décision, taux), le bilan de ses combinaisons, son verdict, puis chaque vérification avec ses formules
  (deux appuis identiques ne répètent pas leurs facteurs). Le résumé sous le nom de la barre dit les raidisseurs
  (« … · 52 % Eurocode 3 · 1 raidisseur »). Ce que la note ne vérifie pas : les assemblages, les appuis et les soudures
  des raidisseurs (EN 1993-1-8), les raidisseurs intermédiaires d'une âme élancée, le feu et la fatigue.
- **Le harnais du navigateur** (« barres ») : huit gestes de plus — la longueur d'appui des appuis, une charge de
  150 kN posée près de l'appui (le raidisseur paraît : la ligne « Âme », le plat dessiné), sa longueur d'appui saisie
  (il s'efface), les appuis « par l'âme » —, la fenêtre d'un lieu, et une quatrième barre aux trois formats (un
  raidisseur : la ligne « Âme » se lit en entier, à 44 px au doigt).
- **Trouvé en faisant le lot** : (1) le congé d'un IPN n'est pas rangé sous « r » dans le catalogue (r₁, r₂) — le
  chanfrein d'un raidisseur d'IPN valait 0 : il prend r₁ = t_w (`tests/test_barre_ame.py`, les 4 125 plats du catalogue) ;
  (2) deux charges ponctuelles rapprochées n'étaient vérifiées qu'une à une — le § 6.3(2) les veut aussi ensemble : le
  bloc est rendu « à vérifier » (A14) ; (3) la vérification « E-Vb », « non couverte » depuis le lot 2, est remplacée par
  le calcul (« A-Vb ») dans `ec3_section.py` aussi : la section vérifiée seule ne se tait pas non plus.

**Les lots du brief v12** (section 12). La preuve d'un lot est son test (D-049) : il rougit si le travail est défait.
Les lots 1 à 6 du premier brief (14/11/2026 : méthode ELS, section, barre, âme, barre chargée, écran et note) sont
fondus dans A, B et C ; leurs suites gardent leurs contrôles.

| Lot | Contenu | Preuve |
|---|---|---|
| 0 | inventaire du dépôt et plan (§ 2, § 7) | ce document ; `docs/acier/BARRES_ACIER_V11.md` |
| A | résultats faux corrigés, table unique f_y / f_u | `tests/test_materiaux.py`, `tests/test_barre_ec3_section.py` ; `docs/validation/lot_a_avant_apres_2026-11-16.md` |
| B | tous les moteurs : méthode ELS (classeurs), Eurocode 3 de la barre, PRS, EN 1993-1-5 | `tests/test_barre_historique.py` (11.1, 11.1 bis, chaque correction de 6.7), `tests/test_barre_ec3_section.py`, `tests/test_barre_ec3_barre.py` (11.2, R1, R3), `tests/test_barre_ame.py` (R4, 11.5), `tests/test_barre_prs.py` (11.8, 11.9), `tests/test_barre_benchmarks.py` (11.4 : ECCS 21, S1 à S3, L17a ; ECCS 17 à 20 et 22 bloqués) ; `docs/validation/lot_b_2026-11-17.md` |
| C | barre chargée de bout en bout, combinaisons, interface, note dans les trois options, PRS à l'écran, débords, revue finale | `tests/test_barre_moteur.py` (R2 depuis les charges), `tests/test_barre_combinaisons.py` (tests 23 et 24), `tests/test_barre_nuances.py`, `tests/test_barre_comparaison.py`, `tests/test_rdm_poutres.py` (débords), `tests/test_api_web_profil.py`, `tests/test_api_web_profil_resultat.py`, `tests/test_api_web_profil_prs.py`, `tests/test_note_profil.py` (R2, HEB 200, PRS-C × trois options), `tests/test_barres_revue.py` (la revue) ; le harnais « barres », « note_pdf » ; `docs/validation/barres_revue_finale_2026-11-18.md` |
| 8 | torsion (section 17), optionnel, après la mise en ligne | tests 11.7 du brief — à écrire avec le lot |
| 9 | calcul de section par éléments finis, cartes de contraintes (sections 15, 16), optionnel | tests 11.6 du brief — à écrire avec le lot |

**Ce que le module ne vérifie pas** (LIMITES : `api_web/profil_mots.limites`, la même liste à l'écran, au pied de « Tout
le calcul », et dans la note, « Ce que la note ne vérifie pas ») : la torsion (lot 8) ; les assemblages, les appuis et
les soudures des raidisseurs (EN 1993-1-8) ; les raidisseurs intermédiaires d'une âme élancée (calcul sans eux, côté
sûr) ; la flexion d'axe faible d'une barre chargée (M_z en efforts imposés seulement) ; un appui intermédiaire encastré,
une continue à rive encastrée ; les tassements d'appui (aucune nature « tassements ») ; le feu et la fatigue ; pour un
PRS, ses soudures âme-semelles et la qualité d'acier des plats épais (EN 1993-1-10).

### 9.1 Le socle du lot C (C0, 17/11/2026)

- **Le statut « bloqué »** (`resultat.BLOQUE`) : une donnée manque ou se contredit — les bords des semelles d'un PRS, la
  fabrication d'un tube, une classe de déversement à fournir (méthode ELS), une décision de l'âme impossible (s_s à
  saisir). Le calcul reste fait du côté défavorable, son taux montré POUR INFORMATION, jamais jugé. Gravité :
  non conforme > bloqué > non couvert > hors domaine > conforme (`resultat.pire_statut` ; un statut inconnu lève).
  À l'écran et dans la note : « Bloqué », en un mot ; la raison en une ligne (le premier message de la vérification).
- **La couleur d'un taux sous son statut** : UNE fonction, `profil_mots.couleur_taux(statut, taux)` — rouge si la
  vérification ne passe pas ; « à vérifier » (v) sous bloqué, non couvert ou hors domaine ; sinon la couleur du taux.
  La pastille du verdict, la ligne « Profilé », les cases de la comparaison (écran et note) la lisent. Sous le verdict
  d'une méthode, une ligne dit ce que le taux ne juge pas : « + 1 non couvert : flexion composée ». Mesuré : console de
  3 m, N = 50 kN — la puce Eurocode 3 (57 %) était verte, elle est « v ».
- **Les deux méthodes toujours calculées** : `moteur.verifier` rend toujours la méthode ELS et l'Eurocode 3 ;
  `b["methodes"]` reste lu (anciennes notes) mais ne décide plus du calcul. La NOTE imprime `etat["impression"]` :
  « deux » (défaut), « historique » ou « ec3 ». Une note sans cette clé : version 1 → « ec3 » ; une seule et même méthode
  cochée dans toutes ses barres → celle-là ; sinon « deux ». La ligne « Note (toutes les barres) » de la rubrique Méthodes
  écrit cette clé.
- **La comparaison par sujets** (`acier/barre/comparaison.py`) : sept sujets (flambement axe faible, axe fort, flexion
  composée, déversement, cisaillement, âme sous charges, raidisseurs) ; une ligne {sujet, historique, ec3, commun,
  ecart} ; une case {taux (le plus fort JUGÉ), statut (le pire), gouvernant}. Tout identifiant que rend le moteur est
  rangé (`tests/test_barre_comparaison.py`, quinze barres). Une méthode qui refuse la barre (E-SECTION) est « non
  couvert » sur chaque ligne. Les lignes « Le plus défavorable » et l'âme comme méthode sont parties.
- **Le contrat des entrées du lot C** (`entree.normaliser`, chaque clé son défaut et son refus d'une ligne) : `prs`,
  `norme_produit`, `ouvrage`, `combinaisons` {expression, geotechnique, regle_courte_duree}, cas `courte_duree`, `psi0`,
  `N_troncons`, charge `niveau`, ponctuelle `introduction`, maintien `neglige`, `position`, `angle`, `appuis.detail`,
  `points`, `flambement.{y,z}.courbe`, `poids_propre_efforts`, `debords` ; au plus 24 maintiens. Rien de neuf n'est
  CALCULÉ (les blocs C1 à C7 le feront). La tolérance de 5 % de la méthode ELS est retirée (brief § 13.2, point 5) : forcée
  à non, l'ancienne valeur gardée (`tolerance_retiree`) pour la note.
- **La saisie du lot C (C3)** : chaque clé du contrat a son champ, d'une ligne, son défaut affiché, et n'apparaît que là
  où elle compte — ce que le moteur NOMME décide : le contact d'extrémité sur un lieu du type (c) de l'âme ; la classe de
  déversement imposée quand la méthode ELS la dit « à fournir » ; le facteur 5,1 pour un profil fermé (cas « ferme ») ;
  la courbe par axe, en efforts imposés, quand le tableau n'en donne pas ; C_d et la variante pour un I ; ψ₀ pour
  l'exécution et les machines ; la case « courte durée » et la règle de courte durée quand la barre porte de la neige ou
  du vent ; ξ = 1 en (6.10a)/(6.10b) ; la norme produit pour S420 et S460 ; l'angle pour une barre inclinée (45° écrits
  au clic, à corriger — À VÉRIFIER). Le niveau d'une charge (▲ ● ▼) égal au niveau par défaut est gardé vide (il le suit).
  « n maintiens réguliers » : « 8 » pose 8 maintiens complets à (b − a)/(n + 1) entre les bouts de la barre (PRS-C,
  28 m : 3,111 m), « 8 2 20 » entre 2 et 20 m ; ceux qui y étaient sont remplacés. Un débord gauche fait glisser les
  abscisses (elles partent du bout gauche de la barre). Les U et les cornières (UPN, UPE, L) ne se choisissent qu'en
  efforts imposés. Le lien « k paramètres à confirmer » devient une ligne près de γ_M0 et γ_M1 quand ils diffèrent
  (`npl_gamma`). Tests : `tests/test_api_web_profil.py` § 23.
- **Les DÉCISIONS BUREAU** dans la table (§ 5.8) : aucun défaut ne change, aucun taux ne bouge.
- **Reprise de C0 (17/11/2026, après la contre-vérification)** :
  - le passage en efforts imposés copie les longueurs de flambement automatiques en données, et s'en SOUVIENT
    (`profil.COPIEES`) : au retour en barre chargée, une longueur copiée et pas retouchée redevient automatique. Mesuré
    avant : barre neuve → efforts imposés → retour → console de 3 m : L_z = 3 m gardé au lieu de 2,1 × 3 = 6,3 m (IPE 330,
    N = 50 kN : E-Nb-z 6,9 % au lieu de 19,8 %). Une note enregistrée avant la correction n'a pas ce souvenir : ses
    longueurs restent des données (À VÉRIFIER) ;
  - la note PDF peint les tableaux des lieux de l'âme et des combinaisons par `couleur_taux`, comme l'écran : un taux
    bloqué, non couvert ou hors domaine n'est plus vert (avant : 156,7 % « décision impossible » en vert) ;
  - une barre PRS (venue d'un fichier) se relit et se calcule ; l'écran, le sélecteur et la note la refusaient en une
    ligne (`profil.refus_prs`) en attendant sa fiche et son croquis — faits depuis (C6 à l'écran, § 5.10 ; C5 dans la note).

### 9.2 La barre chargée de bout en bout (lot C, C1, 17/11/2026)

Le moteur (`moteur.py`, `statique.py`, `ame.py`) emploie les clés posées par C0. L'écran (C3, C4) et la note (C5) lisent
ce qu'il rend (§ 9.3, 9.4).

- **Appui « par l'âme », âme élancée** (défaut NON CONSERVATIF corrigé) : le raidisseur d'appui du § 5.1(2) de l'EN 1993-1-5
  est dû à chaque appui, posé ou tenu par l'âme ; dimensionné sous la réaction entière (À VÉRIFIER).
- **Une hauteur par charge** (`niveau`, à défaut celle de la barre) ; le **poids propre au centre de gravité** (z_g = −z_s,
  0 pour un I bisymétrique). M_cr lit chaque charge à sa cote ; l'âme, chaque ponctuelle sur sa semelle ; le message de
  C_d > 1 (méthode ELS) tombe dès qu'une charge est sur la semelle haute. Un PRS sous charges à plusieurs hauteurs : le
  contrôle (E.1) n'a qu'un z_g, le solveur seul.
- **Charges d'exploitation, travée par travée** (24/12/2026 ; § 5.8) : la case « Q d'un bloc », sous les cas de charge, paraît
  seulement quand une charge d'exploitation couvre plusieurs travées ou un débord.
- **Maintiens au même endroit** (24/12/2026, `entree._fondre_maintiens`, à la relecture de la barre) : deux fois la même
  semelle, une ; « semelle haute » et « semelle basse », ou « complet » et un autre, « complet » (la section ne se déplace ni
  ne tourne). Un maintien négligé dans M_cr au droit d'un maintien compté ne reste que s'il tient davantage.
- **Maintiens négligés dans M_cr** : les tronçons de M_cr les ignorent (`statique.troncons(…, pour_mcr=True)`) ; le
  flambement et L_d de la méthode ELS les gardent. Tous négligés : la variante (0,4 ; 0,75) est demandée, l'Eurocode 3
  l'admet (bâtiment) ou la refuse (« hors bâtiment ») — test 9 du § 11.5 : R2 0,741 et 0,891. Un tronçon n'est « entre
  appuis » que si ses deux bouts sont des appuis : le bout libre d'une console ou d'un débord n'en est pas un — une console
  au maintien négligé garde le couple par défaut (IPE 300, 3 m : 0,872 et non 0,751 ; contre-vérification du lot C).
- **Position de la barre** : horizontale (poids propre en flexion), verticale (q·L dans N, sur toute la barre — prudent,
  À VÉRIFIER), inclinée de α (q·cos α en flexion, q·L·sin α dans N ; sans angle : refusée). Efforts imposés : les
  interrupteurs « dans P » (|P| += q·L) et « en flexion » (|M| += q·L²/8, |V| += q·L/2) ajoutent le poids propre au service
  et, × γ_G,sup, à l'ELU — compté deux fois si les efforts saisis le contiennent (À VÉRIFIER) ; la note écrit l'effort vérifié
  sous l'effort saisi (« N avec le poids propre »).
  **Dans N, le poids propre prend le sens de l'effort normal** (24/12/2026 ; EN 1990, 6.4.3.1), dans les deux saisies : il
  s'ajoute à la compression d'un poteau comme à la traction d'un tirant suspendu (en tête : N + q·L) — il n'allège jamais
  une barre tendue (`statique.SuitLeSens`, `moteur._efforts_avec_poids`).
- **Courbe imposée par axe** : celle de la méthode ELS (forcée, dite) ; l'Eurocode 3 garde son tableau 6.2.
- **Sections critiques** : les points demandés et les racines du moment sont des sections vérifiées, rendues pour le
  dessin (`statique["sections"]`).
- **Une charge saisie ne suit pas l'angle** : la position ne sert QU'AU poids propre ; une charge saisie reste
  perpendiculaire à la barre. C'est un choix écrit, il ne change pas ; depuis le 24/12/2026, l'écran le dit sous
  « Position » dès que la barre n'est pas horizontale (« L'angle ne sert qu'au poids propre. Les charges saisies restent
  perpendiculaires à la barre ; leur effort normal se saisit dans N. »). IPE 300, 8 m, 60°, q = 10 kN/m :
  M_Ed = 110,3 kN·m avant comme après.
- **Changer une portée, une travée, un débord ou le modèle** (24/12/2026, second audit ; `profil._suivre`). Les abscisses se
  mesurent depuis le bout gauche de la barre : une portée changée laissait les charges à leur abscisse, elles changeaient de
  travée sans un mot — défaut NON CONSERVATIF. La règle : tout ce que porte la barre (charges, maintiens, points vérifiés,
  tronçons de N) reste où il était SUR elle.
  - Sur un appui, il suit cet appui ; dans une travée, il garde sa distance à l'appui gauche ; dans un débord, sa distance à
    l'appui du débord ; au bout de la barre, il reste au bout — une charge répartie qui couvrait la barre la couvre encore,
    débord ajouté compris, à droite comme à gauche.
  - Ce qu'une travée raccourcie ne contient plus est ramené à son bout (une force), coupé (une répartie) ou ôté (un maintien).
  - Une travée retirée part avec ses charges et avec SON appui : celui de droite ; pour la première, celui de gauche (rien
    n'est plus à sa gauche). Les données des appuis « un par un » (s_s, c, torsion) suivent.
  - Une ligne le dit : « Charges et maintiens de la travée 2 décalés de 2,00 m. », « Travée 1 retirée avec ses charges ;
    charges suivantes décalées de −4,00 m. ». Rien n'est dit quand rien n'a bougé sur la barre.
  - La CONSOLE garde sa règle : une force garde sa distance à l'encastrement, une répartie qui allait au bout la suit.

  | État | Avant | Après |
  |---|---|---|
  | continue 5 + 5 m, P 60 kN et maintien au milieu de la travée 2, q 15 kN/m sur elle ; travée 1 → 7 m | 63 kN·m, 79,6 %, « Conforme » | 141,1 kN·m, 110,7 %, « Non conforme », et la ligne |
  | continue 4 + 5 + 5 m, s_s 100, 200, 300, 400 mm ; travée 1 retirée | s_s 100, 200, 300 | s_s 200, 300, 400 |
  | barre neuve de 6 m (G et Q de 0 au bout), débord droit de 2 m | débord nu, −1,1 kN·m à l'appui | −29,6 kN·m |
  | HEA 700, 4 + 4 m, 1 000 kN sur l'appui B, « Non conforme » 136 % ; première portée → 3,95 m | la charge à 5 cm de l'appui : « Conforme » 94 % | la charge sur l'appui : « Non conforme » 136 % |

  Contrôles : `tests/test_audit2_ecran_barres.py`, `portees` — dont 400 barres dites par ce qui porte chaque charge, changées
  puis comparées à la barre écrite d'emblée.
- **C_mi,0 de la travée extraite** (continue, encastrée, bi-encastrée) : la formule générale avec la flèche et la portée de
  la travée du tronçon ; le M du tronçon (jamais plus grand que celui de la travée : du côté sûr).
- **Appuis un par un** (`appuis.detail`) : la torsion (fourche ou encastrée) entre dans M_cr ; s_s, c et le contact, dans
  les lieux de l'âme.
- **PRS chargés depuis leurs charges** : la semelle comprimée d'un tronçon est celle que σ_x = N/A + M·z/I_y comprime le
  plus, au plan moyen, à la section du plus grand |M| ; aucune comprimée (une traction l'emporte) : le signe de M, dit
  (À VÉRIFIER). PRS-C : M_ELS 2 853,66 kN·m, σ 117,11 ; EC3 M_Ed 4 200,2 ; 1,007 / 0,967 / 0,937 (7, 8, 9 maintiens).
- **N par tronçon** (`N_troncons`) : chaque section à son N, dans les deux méthodes ; le flambement et (6.61), (6.62) au
  plus grand N de la barre (prudent, À VÉRIFIER) — la méthode ELS, qui les lit dans le même calcul, vérifie la section
  aux deux (un tirant HEB 200 de −300 / −100 kN : 1,517 et non 1,353, contre-vérification du lot C) ; η₁ de l'âme au N du
  lieu.
- **Mode d'introduction déclaré** d'une ponctuelle (a, b, c) : appliqué tel quel ; « auto », la règle du module.
- **Débords** (porte-à-faux, rdm/poutres) : la barre va de 0 à g + Σ portées + d ; le bout d'un débord est libre. La
  longueur de flambement d'un axe où le bout du débord est libre est celle d'Euler de la barre ENTIÈRE sur ses points
  tenus (`statique.longueur_euler` : E·I et N constants, appuis articulés — la travée voisine tourne avec le débord), au
  moins 2,1 × le débord ; elle sert aussi de L_d au tronçon du débord (méthode ELS, hors domaine). 4 m + 2,5 m : 7,89 m
  (2,1 × 2,5 = 5,25 m surestimait N_cr 2,26 fois — contre-vérification du lot C) ; 6 m + 1,5 m : 7,91 m. Une alerte,
  dite une fois (À VÉRIFIER) ; le verdict ELS reste « hors domaine » quand la travée gouverne le déversement.
- **Origine des longueurs rendues** (`longueurs[a]["origine"]`) : « portee », « troncon », « console », « debord »,
  « saisie ».
- **R2 de bout en bout** (critère du lot C) : `tests/test_barre_moteur.py`, § 10 — M_Ed 68,70, V_Ed 27,80 ; propriétés du
  brief : 118,18 / 0,887 et 86,98 / 1,093 ; catalogue (I_t 19,77 cm⁴) : 117,52 / 0,890 et 86,35 / 1,0996.

### 9.3 Les résultats à l'écran (lot C, C4, 18/11/2026)

`api_web/profil_resultat.py`, `profil_mots.py`, `dessin_barre.py` ; contrôles : `tests/test_api_web_profil_resultat.py`.

- **Une information à un endroit.** Le taux d'une méthode est écrit au seul verdict : ni l'en-tête des blocs, ni la ligne
  « Profilé » (plus de masse : le bouton du profilé, à gauche, la dit), ni le pied. R2 : « 144 % » 7 → 5 fois dans la
  colonne, « 110 % » 4 → 3 (le verdict, les lignes de vérification, les cases de la comparaison).
- **Le verdict ELS** montre la flexion, le déversement ou le flambement — jamais le contrôle hérité H-EQ (brief § 6.1) ;
  quand H-EQ s'écrit plus haut, son taux est dit sous le verdict (À VÉRIFIER : le mettre en tête quand il refuse seul).
- **Comparaison** : par sujet, ELS, Eurocode 3, l'écart (points, nommé par `comparaison.py`) et ce qui gouverne.
- **Écarts avec les classeurs** (brief § 6.7) : la ligne « n corrections des classeurs » du bloc ELS ouvre la fenêtre
  « ecarts » — une ligne par correction rendue (`corrections`), où elle joue ; jamais un choix du bureau.
- **Avant/après raidisseur** (§ 15.4) : en tête de la fenêtre du lieu raidi, grandeur · sans · avec (F_Rd, σ_z,Ed, η₂,
  interaction ou critère 6.2.1(5) ; σ de la section efficace, N_b,Rd, contact), puis le rappel sur τ. Test 18 : 387,8 kN ;
  1,161 (450/387,76 ; le brief écrit 1,160) ; 1 002,2 kN · 0,449 ; 204,5 ≤ 225 N/mm² · 0,909.
- **Fenêtres** : une vérification ne montre que ses formules et ses messages (les hypothèses : « Tout le calcul ») ;
  P_cr,y et P_cr,z cachés sans effort normal ; « Tout le calcul » de l'Eurocode 3 dit l'autre variante de chaque décision
  (§ 6.3.2.2 pour information, A_v,y, n_pl avec l'autre γ_M). -FM écrit comme la norme : η₂ + 0,8·η₁ = 0,513 ≤ 1,4
  (`ame.py` : valeur = la somme, limite 1,4 ; le taux 0,366 ne change pas).
- **Dessin** : le signe du niveau de chaque charge (▲ ● ▼, des formes) quand les niveaux sont mêlés, le maintien négligé
  creux, la position (verticale, inclinée), N par tronçon, les débords (barre entière, appuis de `statique.appuis_x`), les
  points vérifiés (p1, p2…) ; chaque repère a sa légende en mots.

### 9.4 La note de calcul (lot C, C5, 18/11/2026)

*La planche A4 décrite ici est remplacée par la note A3 du § 9.5 (13/12/2026). Ce paragraphe en garde l'historique et
les règles qui valent encore : les trois options, le statut imprimé, la méthode non imprimée plus défavorable.*

- **Trois options d'impression** (`etat["impression"]` : « deux », le défaut ; « historique » ; « ec3 ») ; le moteur
  calcule toujours les deux méthodes. Par barre, dans l'ordre du brief § 9 : (1) la barre, ses charges et les
  hypothèses COMMUNES — combinaisons (`combinaisons.hypotheses`), type d'ouvrage, poids propre et sa position, origine
  des longueurs (« L_y et L_z : 2,1 × 3,00 m (console, doc p. 16) »), torsion non couverte ; (2) « Les deux » : la
  SYNTHÈSE, sujet par sujet (`comparaison.py`) — « — » quand une méthode n'a rien sur le sujet, l'âme (EN 1993-1-5,
  commune) dans la colonne Eurocode 3, l'écart en points, le numéro de la vérification qui gouverne ; (3) « Les deux »
  et « ELS seule » : les ÉCARTS AVEC LES CLASSEURS DU BUREAU, une ligne par correction qui joue (jamais un choix du
  bureau : brief § 6.7) ; (4) le détail de chaque méthode imprimée, ses hypothèses PROPRES en tête, puis l'âme
  (« Contrôles complémentaires EN 1993-1-5 » dans une note ELS seule) ; (5) les décisions du bureau appliquées (le
  défaut, l'autre variante et son résultat — n° 1 : l'interaction plastique la plus forte, « sans objet » sans variante
  plastique (classes 3 et 4) — ou la vérification qui l'IMPRIME ; n° 7, le seuil « à la limite » du site),
  les paramètres à confirmer (Eurocode 3 imprimé), ce que la note ne vérifie pas (`profil_mots.limites`).
- **À l'écran** (R1), « Tout le calcul » de l'âme dit les soudures des raidisseurs proposés (`ame.HYP_SOUDURES`, dans les
  hypothèses de l'âme) et le calcul sans raidisseur intermédiaire ; la note dit les soudures une fois, dans « Ce que la
  note ne vérifie pas » (`tests/test_note_profil.py`, « soudures : écran et note »). La liste entière
  (`profil_mots.limites`, la torsion comprise) n'était lue que par la note ; depuis le 24/12/2026 (second audit), « Tout le
  calcul » de chaque méthode écrit à son pied la phrase « Non vérifiés » de la note, la même : ce que cette barre pourrait
  laisser croire couvert (`profil_mots.non_verifies`, une source pour les deux).
- **Trois limites tues, dites depuis le 24/12/2026** (aucun calcul ne change). Une barre comprimée, son axe faible raccourci par une
  saisie, tenue sur une seule semelle (§ 4.6 ; `profil_mots.axe_faible_raccourci` : dite à cette barre-là seulement). Les trous de boulons dans la barre : N_t,Rd et
  M_c,Rd sont ceux de la section BRUTE ; la section nette (EN 1993-1-1 § 6.2.3(2)b, § 6.2.5(4)) est à vérifier à part, comme le
  traînage de cisaillement d'une semelle large (EN 1993-1-5 § 3). IPE 300 S355 tendu à 1 850 kN : « Conforme » 97 % ; avec
  quatre trous de 22 mm, A_net = 4 440 mm² et N_u,Rd = 1 502 kN : 123 %. Et, pour un U ou une cornière, la flexion-torsion
  (§ 4.6). Cas de référence du module : les 23 gagnent la phrase, aucun nombre ni taux ne change ; aucune note ne gagne de
  page (deux resserrent leurs espaces d'un dixième ou deux).
- **La longueur de torsion, dite même quand elle est celle de l'axe faible** (24/12/2026, `profil._avec_longueur_de_torsion` ; aucun calcul
  ne change). Aux efforts imposés, l'Eurocode 3 n'écrit L_T que si elle n'est pas L_cr,z. La barre du § 4.6, avec L_c = 2 m,
  L_c = 0, ou L_c vide devant L_z = 2 m, est vérifiée en torsion sur 2 m (99 %) au lieu de 8 (150 %), et ni l'écran ni la note
  ne le disaient. Sa phrase paraît maintenant dès que L_T est plus courte que la barre (la plus grande de L_y, L_z et L_c), à
  l'écran (« Tout le calcul ») et dans la note ; l'infobulle de L_c dit que 0 laisse la torsion sur u_z·L_z.
- **Le statut imprimé** est le plus défavorable des méthodes IMPRIMÉES et de l'âme ; la méthode non imprimée, quand elle
  est plus défavorable, est dite en une ligne au bloc 1 (« Eurocode 3, non imprimé : non conforme, 110 % »).
- **PRS** : le croquis coté sous la barre, dans le même dessin du panneau (seul en efforts imposés) ; dimensions et
  propriétés lues dans `profil_prs` (z_s, z_j, ψ_f, f_y de chaque plat et de calcul) ; leur origine dite une fois dans les
  hypothèses de l'Eurocode 3.
- **La charte** : celle des notes du site, reprise telle quelle (brief § 9 : « reprendre exactement la charte ») — la
  référence normative d'une vérification s'écrit SOUS son titre, avec l'endroit où elle a été trouvée, comme dans les
  notes Poutre et Dalle ; le brief la place « à droite », la charte existante l'emporte.
- **Une chose dite une fois, une ligne de 120 caractères au plus** : un message déjà imprimé sur la planche n'est pas
  répété dans une vérification suivante (la remarque du type (c), commune aux deux appuis) ; un titre trop long pour la
  colonne perd le nom de sa méthode. La GARDE des textes (`tests/test_note_profil.py`) mesure l'écran et la note sur les
  quinze barres d'essai et les notes du critère : chaque message ≤ 120 caractères, aucun répété dans un bloc ; exempté
  par son nom : `MESSAGE_CD` (texte du brief § 6.4).
- **Le critère du lot C, deuxième partie** : les notes de R2 (depuis les charges), du HEB 200 (efforts imposés,
  P = 432,72 kN de service et 649,08 kN de calcul, deux données) et du PRS-C (barre chargée, 8 maintiens ; l'acier au
  centre de gravité, le béton frais, le travail et la zone en nature « exécution », ψ₀ = 1,0 : M_Ed 4 199,4 kN·m, 0,967),
  chacune dans les trois options — `tests/test_note_profil.py`, § 9.

### 9.5 La note de calcul en A3 (NA4 3/7, 13/12/2026)

La planche A4 du § 9.4 devient une note A3 paysage au gabarit partagé des notes acier (`acier/note_a3/`,
`docs/acier/NOTES_A3.md`, décisions du 12/12/2026). Le document : la garde A3 sans légende, le « Récapitulatif des
barres » (n°, barre, profilé retenu, modèle, taux, état, et la ligne « dimensionnant »), puis une note par barre, dans
l'ordre de l'écran.

- **Page 1 d'une barre** : le bandeau (la barre et son profilé, l'état, η max et le dimensionnant, les méthodes
  imprimées, deux lignes de données) ; la colonne grise : la barre chargée (appuis, portée, cas de charge, enveloppes
  de M et de V : `dessin_barre.barre`) et la section cotée (`profil.vue_section`), aussi grandes que la colonne le
  permet, texte à 7 pt ; en efforts imposés, la section seule, les hypothèses sous elle. Puis « 1 Limites » (σadm = fy/s
  de la méthode ELS ; fy/γM0 et fy/γM1 de l'Eurocode 3, la pièce nommée par son épaisseur), « 2 Charges » (valeurs
  caractéristiques) ou « 2 Efforts imposés » (service et calcul), les hypothèses courtes (combinaisons, ouvrage,
  torsion, celles de chaque méthode, sans répéter σadm ni γM0), puis les vérifications numérotées, groupées par méthode
  imprimée, l'âme et ses raidisseurs en dernier (les lieux sous force concentrée en tête). Pages de suite : trois
  colonnes, sans colonne grise. Une barre tient en une ou deux pages de calcul ; aucune formule n'est retirée.
- **Les lignes sont celles de l'écran** : `acier/barre/developpement.py` porte au contrat du kit les blocs que l'écran
  choisit (`profil_resultat.formules_de`) — les `formules.GABARITS` et leurs valeurs —, sans réécrire une ligne. La
  dernière ligne est η = Ed/Rd (les deux membres du critère du moteur), η = (η2 + 0,8·η1)/1,4 quand un gabarit du
  moteur donne le taux (a_72), η = Σ pour une interaction à limite 1. Une ligne déjà développée plus haut est reprise
  par son résultat et son renvoi (« kF = 2 · Fcr = 485,6 kN (§ 10) ») ; un message du moteur ne s'imprime qu'une fois.
  « bloqué », « non couvert », « hors domaine » s'écrivent par le mot de l'écran (`Bloc.mot`), jamais OK / NON OK.
  Copies nommées : fy/γM0 et fy/γM1 (les limites de l'Eurocode 3), liste en tête du fichier.
- **Ce qui ne s'écrit pas en formule** : les messages du moteur (une fois, en texte), le Mcr du solveur (sous Mcr, la
  ligne qui dit d'où vient λcr : relecture du lot, ci-dessous), les hypothèses, le tableau des lieux sous force
  concentrée et celui « sans et avec le raidisseur proposé » (des taux que les vérifications développent).
- **Ce que la planche A4 avait, rangé autrement** : la synthèse par sujet devient le taux maximal de chaque méthode
  imprimée, sous le récapitulatif ; les écarts avec les classeurs sont les messages de correction du moteur, dans leur
  vérification ; les décisions du bureau (n° 1, 3, 4 et 10), une ligne d'information sous le récapitulatif ; la flèche de
  service, une ligne d'information au récapitulatif, avant la ligne finale (réponse du 14/12/2026) ; ce que la
  note ne vérifie pas, la ligne « Non vérifiés : … » des hypothèses ; la méthode non imprimée plus défavorable, une
  réserve de la conclusion. Ne sont pas repris : f_u (aucune vérification de la barre ne le lit) et les contraintes
  dans la section sous trois formules (mise à jour 1) : elles restent à l'écran (vue « Contraintes »).
- **La conclusion** : « BARRE CONFORME / NON CONFORME / À VÉRIFIER — profilé nuance : méthodes », puis chaque réserve
  ouverte : alertes du moteur, paramètres à confirmer, méthode non imprimée qui ne passe pas. Sans les taux : aucun
  pourcentage, pas même dans un message du moteur (`note_profil_page.sans_pourcentage`).
- **Sans les taux, une interaction n'écrit pas son rapport** (décision du bureau du 16/12/2026, « somme sans sa
  valeur » ; « Lot du 18/12/2026 (lot DH, étape 3) : la note sans les taux d'une interaction » de
  `docs/acier/NOTES_A3.md`) : (6.61), (6.62), 6.2.1(5) et (7.2) gardent formule et substitution, la troisième colonne
  dit « ≤ 1 » (« ≤ 1,4 » pour η2 + 0,8·η1), la fin « Σ ≤ 1 : OK », le récapitulatif « Σ | 1 » — la relation et le mot du
  moteur. Un rapport repris par une autre formule s'y écrit en quotient (n dans MN,y,Rd, npl dans Cyy et Czy, les
  renvois « η… = … (§ n) ») ; η1 et η2 de (7.2), n et npl s'écrivent sans leur valeur. L'information
  « η₁ plastique (classe 1, variante) » est omise ; la réserve « n_pl avec γM0 » reste, sans ses valeurs, mais avec
  la RELATION de chaque variante (lot DH, étape 4, R9 ; décision du bureau du 18/12/2026) : « npl avec γM0 : (6.61) ≤ 1 ;
  (6.62) > 1 — à confirmer. » (avant : « (6.61) et (6.62) — à confirmer. ») — une variante qui fait passer 1 est une
  information de verdict. La relation est celle du MOTEUR (`resultat.tient` sur t61, t62 ;
  `note_profil_page.RESERVES_SANS_VALEURS`), jamais relue sur une valeur arrondie (1,00031 s'écrit « 1,000 » à trois
  décimales : sa relation reste « > 1 »). R9 vaut pour toute réserve écrite sans valeurs. Preuve : `tests/test_note_profil.py`
  § 13, texte littéral, N = 855,54 kN et N = 854,238 kN, trois mutations. La note avec les taux et l'écran ne changent
  pas, sauf l'écriture de la variante (ci-dessous, T6).
- **Preuves** : `tests/test_note_profil.py` (réécrit : parité écran / note sur 27 états, lignes dessinées, taux,
  alertes, note sans les taux, refus, sonde du navigateur, 7 mutations), `tests/test_note_a3.py` § 11, la section
  « choix de profilé » de `tests/test_note_a3_substitutions.py` (76 cas : 626 développements, 3 082 substitutions
  prouvées par l'évaluateur indépendant, 191 limites), `tests/test_note_a3_relecture.py` § 15. Aucun taux ne change :
  229 barres, 3 488 lignes identiques au bit à ddb8d7a ; l'écran et ses empreintes ne changent pas.
- **Relecture du lot (NA4 7/7)** — « Lot du 13/12/2026 » de `docs/acier/NOTES_A3.md` : les hypothèses sans ce que la note dit ailleurs (les γ des
  combinaisons, l'appui saisi), sans mot du code (« (lot 8) », « décision n° », « sans objet », « DEVERSEMENTCAD »), un
  article avec sa norme ; un point « À VÉRIFIER » est une réserve de la conclusion ; chaque chapitre bloqué de l'âme
  dit ce qui manque (« Décision impossible : ss à saisir. Non saisis : ss = 0, c = 0 (borne prudente). ») ; sous Mcr,
  d'où vient λcr ; un titre sans l'article de sa référence ; FEd des lieux à quatre chiffres ; en efforts imposés, la
  barre et ses efforts dans la colonne grise ; le récapitulatif du document est celui du kit
  (`acier/note_a3/recapitulatif.py`). Les contraintes dans la section (mise à jour 1) restent hors de la note : une
  décision du propriétaire, à prendre. Preuve : `tests/test_note_a3_relecture.py` § 17.
- **Réponses du propriétaire du 13/12/2026 (lot NA5)** — « Lot du 13/12/2026 (NA5) » de `docs/acier/NOTES_A3.md`,
  décisions 3 à 6 : huit lignes d'hypothèses au plus (la classe de la section et la dispense hw/tw y restent) ; le dessin
  des contraintes dans la section revient sous les chapitres qu'il illustre, écrit comme la note (7 à 8 pt, quatre
  chiffres significatifs) et qui suit son chapitre à la colonne suivante quand il ne tient pas avec lui ; pas de
  récapitulatif pour une seule barre ; les moments en « kNm ». Preuves : `tests/test_note_profil.py` § 8,
  `tests/test_note_a3.py` § 14.
- **Réponse du propriétaire du 14/12/2026 (lot NA6)** — « Lot du 14/12/2026 (NA6) » de `docs/acier/NOTES_A3.md` : la
  flèche de service revient, une ligne « Flèche de service, en information : 10,0 mm (L/599) sous G + Q, x = 3,00 m »
  juste avant « Taux maximal … — dimensionnant : … », écrite comme l'écran (`note_profil_page.fleche`). Son « L/… »
  (rapporté alors à 2 × la longueur d'une console ou d'un débord, ou à la travée quand elle était plus longue) : tranché
  les 14/12 et 15/12/2026 (lot NA8) — chaque zone à sa longueur, le plus petit L/…, la base écrite (« La flèche de
  service, zone par zone », ci-dessus). Preuve : `tests/test_note_profil.py` § 9.

## 10. À confirmer par le bureau

*Revue finale du lot C (18/11/2026) : tranchées par le brief v12 — Q1, Q2, Q3, Q4, Q7, Q13 ; caduques — Q9 (l'impression
au choix) et Q11 (s_s à la borne 0) ; ouvertes — Q5 (décision n° 6), Q6 (n° 7), Q8, Q10 (n° 1), Q12, Q14 ; nouvelles des
lots B et C — Q15 à Q20. Le détail, avec les hypothèses prises : `docs/validation/barres_revue_finale_2026-11-18.md` § 4.*

| # | Question | En attendant |
|---|---|---|
| Q1 | ANB de l'EN 1993-1-1 : la méthode 1 imposée ; la borne de C_mi,0 | tranchés au lot B : méthode 1 sous l'écriture de l'annexe D ANB (6.3.3(5)) ; pas de borne (tableau D.1 ANB) |
| Q2 | ANB de l'EN 1990 : ψ de la neige, du vent, de la température | valeurs EN |
| Q3 | f_u du S355 ; A_v,y des I laminés | tranchés au lot A : f_u selon l'épaisseur, tableau 3.3 ANB (470) ; A_v,y = 2·b·t_f (DÉCISION BUREAU n° 3) |
| Q4 | Méthode ELS : combinaison de service à 100 % ; tolérance de 5 % (non) ; C = 1 par défaut ; déversement activé par défaut | tranché le 16/11/2026 (brief v12 § 13.2 point 5) : la méthode des classeurs « Déversement », C = C_d = 1, f_y nominale ; la variante du fascicule éteinte |
| Q5 | Tube Ø610 : fini à chaud (courbe a) ou formé à froid et soudé (c) ; horizontal ou vertical (poids propre) | a ; non compté |
| Q6 | Seuil du statut « à la limite » dans la note | celui des notes existantes (95 %) |
| Q7 | Les fichiers d'origine (classeurs, documentation) : les garder hors du dépôt public | hors du dépôt |
| Q9 | La note imprime les méthodes cochées à l'écran (pas de choix au moment d'imprimer) ; la méthode ELS y vient la première | lot C (C0d) : l'écran montre toujours les deux ; la note imprime « les deux » (défaut), l'ELS seule ou l'Eurocode 3 seul — le choix de la NOTE (etat « impression ») ; la méthode ELS vient la première |
| Q8 | Les pages « Benchmarks 17 à 22 » de l'aide de SCIA Engineer (ECCS N°119), en pièce jointe (captures ou PDF), avec les remarques de SCIA sur les erreurs de la référence : elles ne sont pas joignables d'ici | benchmark 21 : quatorze valeurs du brief comparées (diagramme de M_y déduit) ; 17 à 20 et 22 bloqués (`tests/test_barre_benchmarks.py`) |
| Q10 | Âme sous force concentrée et flexion (EN 1993-1-5 § 7.2) : η₁ ÉLASTIQUE (M_Ed/(W_el·f_y)), même pour une section de classe 1 ou 2 — prudent ; le brief le laisse « à confirmer » | élastique |
| Q11 | La longueur d'appui s_s non saisie : le bureau a-t-il une valeur d'usage (la largeur d'un appui courant) à proposer par défaut ? | lot B : vide, calcul à la borne 0 (prudent) ; « décision impossible : s_s à saisir » si la borne ne passe pas (brief § 8.3, point 5) |
| Q12 | Les appuis sont « posés » par défaut (la réaction appuie sur l'âme) ; le bureau attache-t-il plutôt ses poutres par l'âme (platine, cornières) ? | posés |
| Q13 | Les raidisseurs proposés : plats de 8, 10, 12, 15, 20 mm, largeur au pas de 5 mm jusqu'à la demi-semelle, chanfrein égal au congé arrondi à 5 mm — les habitudes de l'atelier ? | ainsi |
| Q14 | Les jeux de données JRC (« Commentary and worked examples to EN 1993-1-5 ») cités par le brief pour le lot 4 ne sont pas joignables d'ici : en pièce jointe, ils s'ajouteraient au cas R4 | R4, le témoin écrit depuis la norme, les calculs à la main |
| Q15 | R2 sans maintien sous la charge : le brief dit « pas de raidisseur », l'EN 1993-1-5 § 6.1(1) demande la semelle chargée tenue — corriger le brief ? | « décision impossible » (règle du lot B, côté sûr) |
| Q16 | Barre neuve : pré-remplir s_s (100 mm ?) pour qu'elle ne s'ouvre pas « bloqué » ? | vide, calcul à la borne 0 |
| Q17 | Le message « formule prudente » des classeurs pour les laminés hauts peu maintenus (IPE 750 de 8 m : 171 % ELS, 83 % EC3) ? | réservé aux PRS |
| Q18 | Une seule bibliothèque des PRS pour la page Catalogue et les Barres ? | deux (le carnet du navigateur ; la note du Catalogue) |
| Q19 | Le béton frais du PRS-C en nature « exécution » (ψ₀ = 1,0), comme la note du bureau ? | exécution (M_Ed 4 199,3 ; 3 893,5 en permanent) |
| Q20 | L'ancien écran Streamlit (`modules/tableau_profiles.py`) : I_t d'un PRS = Σ b·t³/3 (+6,2 %, non conservatif) — le retirer ? | hors du site, non corrigé |

## 11. Audit du 28/11/2026

*Un audit indépendant du module (formules de section, formules de stabilité, essais de bout en bout), chaque constat revu
par un vérificateur adverse, les graves par un second. Les corrections sont gardées par `tests/test_audit_barres.py` (une
section par constat, l'ancien et le nouveau résultat dans l'intitulé de chaque contrôle ; chaque contrôle rougit quand on
retire sa correction — essai fait sur une copie des fichiers).*

### 11.1 Ce qui a changé (défauts non conservatifs d'abord)

| Constat | Ce qui était faux | Ce qui est fait | Effet mesuré (avant → après) |
|---|---|---|---|
| BSF-01 (section), F1, F2, F3 — **non conservatif, critique** | Un tronçon « fourche – libre » (tout débord, la partie extérieure d'une console tenue par un maintien complet) est un MÉCANISME : v = θ·x, φ = 0 ne travaille ni dans K ni dans K_g, K + λ·K_g est singulière pour tout λ. Le compte des pivots tenait aux arrondis : M_cr au hasard du maillage, ou aucun (lu « déversement empêché par les maintiens », E-Mb retiré en silence) ; la bissection descendait jusqu'à λ = 0 | `mcr._bandes` bloque v′ au nœud de la fourche quand aucun maintien n'est posé ailleurs (exact : Π ne dépend pas de θ, le multiplicateur est inchangé) ; `mcr._premier` s'arrête sous 10⁻⁹ fois l'estimation de départ et rend le signal SINGULIER ; `ec3_deversement` : un tronçon sans maintien dont aucun M_cr n'est trouvé (ou singulier) rend E-Mb « non couvert » (alerte `mcr_introuvable`), jamais « empêché » | IPE 300, 2 m, fourche – libre : 20,2 / 106,5 / 14,4 / 39,8 / None / None / 16,7 kN·m selon le maillage → 107,877 partout (solveur indépendant : 107,877). 6 m + débord gauche 3 m, maintiens à 4…8 m : « ok » 98,6 % → « nok » 206,9 % (à la main 2,069). Débord gauche 3 m sous 20 kN : 61,9 % (travée) → 123,1 % sur le débord ; miroir 138,6 % → 123,1 %. Console 3 m tenue à 1,5 m : 132,3 % → 63,7 % (sans maintien : 96,9 %). Barre neuve + débord 1 m : 7 654 → 178 décompositions |
| BSF-01 (stabilité) — **non conservatif, critique** | Le flambement par torsion prenait toujours L_T = u_z·L_z, même quand L_c (efforts imposés) ou le tronçon de M_cr (barre chargée) disent que la torsion n'est tenue qu'aux bouts | `moteur._torsion` : L_T = max(u_z·L_z ; L_c ou le tronçon), u = 1 ; une hypothèse « Flambement par torsion : L_T = … m » quand L_T n'est plus L_cr,z | IPE A 300, L_y 8, L_z 2, L_c 8 m, N 849 kN : « ok » 95 % → E-Nb-T 150,4 % (N_cr,T 4 010 → 852,7 kN). Barre chargée IPE A 300 de 8 m, L_z saisi 2 m, N_G 430 kN : E-Nb-T absent → 102,9 %, C_mLT 1,23 → 2,01 |
| BSF-02 (section) — **non conservatif, majeur** | L'interaction (7.1) de l'EN 1993-1-5 prenait M_f,Rd et M_pl,Rd avec les semelles BRUTES (le § 7.1(1) dit « efficaces ») | `ec3_ame.semelle_efficace`, `moment_semelles(…, efficace)`, `module_plastique_efficace` : la semelle comprimée de classe 4 entre réduite (ρ de la console, les fonctions de ec3_classe) ; le cisaillement reçoit la semelle comprimée et sa f_y | PRS 400×12 / 1200×8 / 400×12 S355, M 1 950, V 740 kN : aucune A-VbM → 107,0 % non conforme (M_f,Rd 2 065 → 1 591,4 ; M_pl,Rd 3 087,6 → 2 837,3 kN·m). PRS 500×10 / 1500×10 / 500×10 S235 : 94,3 % → 113,6 % |
| BSF-06 (section) — non conservatif, latent | A_v,z d'un I soudé saisi par la formule des laminés | η·h_w·t_w seul (6.2.6(3) d)), comme un PRS | 300×300, t_f 50, t_w 20 : 5 000 → 4 800 mm² (V_pl 678,4 → 651,3 kN) |
| BSF-09 — non conservatif, latent | Caisson soudé : courbe b sans condition | `ec3_flambement.courbes_caisson` : c pour des soudures épaisses (a > 0,5·t_f, b/t_f et h/t_w < 30), c si la gorge n'est pas donnée et que la ligne peut s'appliquer (côté sûr, dit dans la règle) ; `section.saisie` admet « a » | caisson 300×300×20, a = 12, N 4 500 kN, 8,76 m : 96,1 % « ok » → 106,2 % |
| BSF-03 (section) | La norme produit « M » (S420, S460) n'arrivait pas au calcul de la barre | `moteur.py` et `ame.py` passent `norme_produit` à ES.lire, ES.verifier, EC.verifier, RA.dimensionner | HL 920x725 S420 M : f_y 370 / f_u 520 (S420N) → 380 / 480 (S420M) ; RHS 200x100x5 S420 M : calculé en S420NH → refusé « valeur à fournir » |
| BSF-02 (stabilité) | La note écrivait « M_cr : solveur du module » même quand la formule (E.1) décidait | `note_profil.propres` lit `D["mcr"]["retenu"]` | HEB 200, ψ = 0 : « solveur » → « formule (E.1) de l'annexe E ANB, tronçon par tronçon (décision n° 12) ; solveur affiché » |
| BSF-04 (stabilité) | Deux blocs « M_cr » (586,2 et 543,1 kN·m) dans la même vérification | le bloc du solveur s'appelle « M_cr,solveur » quand la formule est retenue | un seul « M_cr », celui de λ̄_LT |
| BSF-05 (stabilité) | (E.1) imprimée avec « (1 / 1)² » et « (0 × 0 − 0 × 0)² », un facteur d'unités nu « ·10 » | gabarit `p_M_cr_E1_simple` (C₂·z_g = C₃·z_j = 0) ; « *10 » → « *1e1 » | la ligne ne porte plus de terme nul |
| BSF-06 (stabilité) | La décision n° 12 n'était écrite que dans le code | § 5.6 ci-dessus, docstring de ec3_deversement | — |
| F4 | H-EQ suivait un V de bruit (−1,1·10⁻¹³ kN à mi-portée) | un V de moins de 10⁻⁹ kN est nul pour la méthode ELS (depuis le 17/12/2026 : nul pour le moteur, |V| ≤ |q(x)|·δx + 10⁻⁹·max|V| — « H-EQ à une racine de V », § 9) | barre neuve IPE 220 : H-EQ 209,0 % à 3 m → 21,4 % à l'appui ; verdict inchangé |
| F5 | N_Ed ≥ N_cr : seul E-661 refusé, E-662 gardait le taux d'une combinaison moins chargée | E-661 ET E-662 refusés sans taux, message chiffré (« N_Ed = 420,0 kN ≥ N_cr,z = 347,6 kN : la barre flambe ») ; la comparaison : une vérification refusée sans taux l'emporte (comme `resultat.synthese`) | « Flexion composée » 136 % → refusée sans taux |
| F6 | Traction : le message annonçait σ = N/A + M/W | « σ = |N|/A + M/(φ_ed·W), déversement compté » ; P_cr retirés de la fenêtre en traction | HEB 200, N −300, M_y 20 : le texte dit 89,4 N/mm² (57,1 %), ce que fait le calcul |
| F7 | L_cr = 0 accepté sans un mot | hypothèse « L_cr,a = 0 : axe tenu en continu, flambement non vérifié » dans les deux méthodes ; la ligne ELS titrée « Compression, axe z-z tenu » | — |
| F8 | Aucune borne haute sur les efforts et les charges (OverflowError, nombres à vingt chiffres) | `entree.EFFORT_MAX` = 10⁶ (kN, kN·m, kN/m) : refus en une ligne | « OverflowError : (34, …) » → « au plus 1 000 000 en valeur absolue » |
| F10 | La courbe d'une note de la version 1 ignorée sans message | gardée (`profil.MIGRATION`, état de l'écran) et dite en hypothèse de l'Eurocode 3 | « Ancienne note : courbe « d » choisie, remplacée par le tableau 6.2 (b, c) » |
| F11 | « eurocode 3 », « n : », « my : », « c_d : » | `profil_mots.minuscule` garde un nom propre et un symbole en tête ; les refus nomment N, M_y, M_z, V_z, V_y | — |
| F12 | Sélecteur : « 999 % » pour 5 386 % | le taux brut à la pastille (« > 999 % ») | — |
| F15 | ELU nuls, service saisi : Eurocode 3 « ok » sans vérification, la note « Conforme » | une méthode montrée (écran et note) dont tous les efforts SAISIS sont nuls alors que l'autre en a est « bloqué », la raison en une ligne (`moteur.bloquer_sans_efforts`, appliquée par `profil.vue`) — le poids propre ajouté « dans P » n'est pas une saisie (24/12/2026) ; une note qui n'imprime que l'autre méthode n'en dit rien, et le moteur rend ses deux méthodes telles quelles (le sélecteur et la relecture des notes de la version 1, Eurocode 3 seul, les lisent) | HEB 200, service 200 / 15 / 4, ELU nuls : « Conforme 74 % » → « bloqué » |
| BSF-07, BSF-08 | `statique.py` appelait FMT sans l'importer ; docstring de ec3_section périmée | import ; docstring | — |

Le moteur embarqué du navigateur (`site/web/moteur/moteur.zip`) porte ces fichiers : il est reconstruit après la fusion.

### 11.2 Audit du 28/11/2026 — choix à trancher par le bureau

Ces constats ne sont PAS codés : ils demandent une méthode, un sens, un seuil que le bureau doit fixer. Chacun avec son
effet mesuré et la décision à prendre.

| Constat | Ce qui est fait aujourd'hui | Effet mesuré | Décision à prendre |
|---|---|---|---|
| BSF-04 (section) — le débord modélisé SEUL (conservatif) | Un débord est un tronçon isolé : fourche à l'appui, bout libre (§ 5.6, « par tronçon entre sections tenues »). Calculé juste depuis BSF-01, il reste prudent | IPE 300, 6 m + débord 3 m, G 3 kN/m, Q 15 kN au bout : isolé M_cr 102,7 kN·m, E-Mb 124,9 % ; poutre entière (continuité sur l'appui, solveur du vérificateur) 130,6 kN·m, ≈ 107 %. Débord gauche 3 m, 20 kN : 123,1 % isolé, 102,3 % poutre entière (M_cr 122,4) | Calculer le M_cr d'un débord sur le débord PROLONGÉ par la travée voisine (fourche intérieure à l'appui, comme `statique.longueur_euler` le fait déjà pour le flambement), ou garder le tronçon isolé et le dire dans la note |
| BSF-03 (stabilité) — « Encastré » en torsion | L'appui « Encastré » bloque v, v′, φ, φ′ (encastrement COMPLET, k_z = k_ω = 0,5) ; l'hypothèse dit « encastré en torsion » | IPE 300, 6 m, moment constant : fourches 89,97 ; encastrement complet 250,43 ; torsion et gauchissement seuls empêchés (v′ libre) 140,88 kN·m (exact) — 1,78 fois moins. Barre neuve, A et B « Encastré » : E-Mb 109,8 % → 62,8 %. Appui central d'une continue mis « Encastré » : +32 à +42 % sur M_cr | Le sens de « Encastré » : torsion et gauchissement empêchés seuls (proposé), l'encastrement complet en option nommée ; une aide au survol et un libellé « torsion » |
| BSF-05 (section) — type (c) → (a) d'une charge près d'un bout | Le type suit 2 + 6·(s_s + c)/h_w < 6 ; la règle s_s = 0 du contact inconnu (décision n° 2) ne vaut qu'au type (c) | IPE 300 S235, s_s 100 : c = 85 mm 199,8 kN, c = 87 mm 387,8 kN (×1,94) ; s_s 190, c = 0 : 452,8 kN au type (a) contre 392,1 (type (c) de la norme) et 199,8 (décision n° 2) ; la décision « raidisseur » bascule sur 1 mm | Garder min(type (a) ; type (c)) dans une zone d'extrémité (c < h_w proposé) et jamais le type (a) à c = 0 ; ou écrire que la règle s'arrête au seuil |
| BSF-07 (stabilité) — la garde de 2 % de la décision n° 12 | La formule (E.1) est retenue tant qu'elle ne dépasse pas le solveur de plus de 2 % (`GARDE_FORMULE` = 1,02) | IPE 300, 6 m, charge au milieu sous la semelle basse : formule 169,89 contre solveur 168,30 kN·m (+0,95 %), M_b,Rd +0,46 % ; PRS jusqu'à +1,40 % sur M_b,Rd ; 37 cas sur 441 laminés | Garder 1,02 (écrit au § 5.6), ou 1 + 10⁻⁶ (min(formule ; solveur), toujours du côté sûr) |
| BSF-08 (stabilité) — efforts imposés, la forme du diagramme sur L_c | « Charge répartie » et « Charge à mi-portée » se posent sur le seul tronçon L_c, avec k_c du tableau 6.6 | IPE 300, M 60 kN·m, L_c 3 m sur 6 m, charge sous la semelle basse : M_cr 411,1 contre 374,1 (vraie demi-poutre, +9,9 %) ; E-Mb 47,3 % contre 49,4 % en barre chargée (−4,2 %) ; IPE 500 de 10 m tenu aux tiers : −12 % | N'admettre ces formes (et leur k_c) que si L_c couvre la portée, sinon le tronçon sous moment constant, k_c = 1 ; ou une aide « forme sur le tronçon L_c » |
| F9 — la gorge d'un PRS sans borne haute | c se mesure depuis le pied du cordon (s = a·√2), juste pour la gorge saisie ; aucune alerte | PRS 300×12 / 500×8 / 300×12 S235, M 140 kN·m : a = 5 mm classe 3, 28,1 % ; a = 20 mm classe 2, 25,4 % ; a = 50 mm accepté sur une âme de 8 mm | Un seuil d'ALERTE (pas de refus) : a > 0,7·t_min (pratique, aucune norme EN ne le donne) et a < 3 mm (EN 1993-1-8 § 4.5.2) |
| F13 — l'étoile du sélecteur et s_s non saisi | « Le plus léger qui tient » exige « ok » : une âme bloquée faute de s_s ne tient pas | Note neuve : ★ sur l'IPE 360 ; avec s_s = 100 mm, sur l'IPE 300 | Q16 : pré-remplir s_s, ou une étoile qui le dit (« ★ si s_s ≥ … ») |
| F14 — ELS, tube rond en flexion déviée | La formule H10 de la doc du bureau additionne σ_My et σ_Mz (conservatif) | CHS 168,3×6,3, N 200, M_y 10, M_z 5 kN·m (service) : 204,96 N/mm² (130,8 %) ; avec la résultante 170,1 (108,6 %) | La résultante pour un tube rond (parité avec l'Eurocode 3 du module), ou l'écrire en hypothèse |

Constats incertains : aucun. Constats réfutés : aucun dans ce lot ; deux sous-points écartés par les vérificateurs —
F5 « le critère s'écrit N_Ed < N_cr » (écarté : c'est la condition exigée, écrite comme les autres lignes) et F5 « donner
au verdict le plus fort taux jugé » (écarté : `resultat.synthese` fait gouverner la vérification refusée sans taux, règle
écrite) ; F7 « L_c = 0 sans un mot » (écarté : les deux méthodes l'écrivent déjà dès que M_y > 0). Question ouverte de F6 :
garder φ_ed en traction quand la section est entièrement tendue (σ_N ≥ σ_M) — à poser au bureau.

## 12. Lot DH, étape 4 (P11) — les décisions du bureau du 19/12/2026

- **Le PRS relu tel que saisi.** Aucun départ de la garde des saisies ne posait un PRS : un départ « PRS monosymétrique
  non rond avec sa gorge » (tests/test_saisies_relues.py) en faisait paraître 23 fautes (38 lieux, écran et note).
  Corrigées à leur source : le moteur NOMME les termes de ses formules qui sont une dimension saisie d'un PRS
  (`moteur.nommer_dimensions_saisies`, `prs.dimensions_saisies`) et la fenêtre comme la note les écrivent avec les
  décimales de la saisie (« A_v,z = 1,2 × 278,725 × 7,1 ») ; l'hypothèse de la gorge s'écrit « Gorge a = 5,25 mm,
  s = a·√2 = 7,42 mm » ; le croquis coté et l'épaisseur qui donne f_y, au millième.
- **La désignation affichée** (K4.7) : partout où l'utilisateur la lit, par `acier.profiles.designation.ecrite`
  (« IPE 750×134 », « CHS 114,3×6,3 », « PRS 600×300×15×30×200×30 ») ; la CLÉ du catalogue reste celle de l'état, des
  menus et du carnet des PRS.
- **Le signe moins à la source** : `acier/barre/resultat.fr`, l'écrivain des phrases du moteur, pose « − »
  (`acier.ecriture.signe`) ; l'écran et la note ne le rajoutent plus après coup (test_barre_ecriture § 1 bis le garde).
- **« EN 1993-1-5, § 6.1(1) »** et « § 9.4(2) » (`ame.REF_MAINTIEN`, `REF_RAIDISSEUR_TENU`) : une référence sans son
  marqueur se lisait un décimal.
- **Une longueur au millimètre** (reliquat 37) : une longueur ou une abscisse en mètres (débords, portées, tronçons,
  charges, maintiens, points vérifiés, longueur de flambement, L_c) saisie avec plus de trois décimales est REFUSÉE avec
  un message, l'état inchangé (`api_web/profil._au_mm`). Avant, « 0,0005 » écrivait « débord 0,00 m » au dessin et
  « L = 2 × 0,001 m » dans la base de la flèche.
- **Les mots de l'écran** (K2.6) : le refus d'une paroi de plus de 80 mm dit « hors du domaine de calcul » (et non « du
  module ») ; le catalogue et les bibliothèques nomment « le choix de profilé », jamais « le module Barres ».

### Traitement de l'étape 4 (22/12/2026)

- **Le Rd d'une ligne dont l'Ed est saisi** (constat de relecture « calcul » 1 ; R10, décision du bureau du
  19/12/2026) : `profil_mots.rd` l'écrit au dixième, avec les décimales qui disent la relation du moteur quand l'Ed est
  écrit tel que saisi — « N Ed 937,43 ≤ N b,z,Rd 937,44 kN », jamais « 937,43 ≤ 937,4 » pour N_b,z,Rd = 937,4403 kN
  (`commun.ecart`) ; la note de même (docs/acier/NOTES_A3.md, « Traitement de l'étape 4 »).
- **Le signe « − »** (T2) : « maintien à −20 m : hors de la barre » (`acier/barre/entree.py`, `statique.py`).
- **La note SANS les taux ne dit pas la bande « attention »** (trouvé au corpus complet du Traitement, la garde des
  notes sans les taux) : une barre de la bande 95 à 100 % s'écrivait « CONFORME, ATTENTION » dans la note sans les
  taux (les quatre notes des réserves R9) — la bande EST un taux. Sans les taux, l'état se dit et se colore
  « Conforme » (`note_profil_page.niveau(rv, sans)`, au bandeau et au récapitulatif) ; avec les taux, « CONFORME,
  ATTENTION », le mot de l'écran. Témoin : `tests/test_note_profil.py`.

## 13. Second audit (24/12/2026)

*Un second audit indépendant, recalculé depuis la norme, puis contre-vérifié constat par constat. Les corrections sont
gardées par `tests/test_audit2_barres.py` : une fonction par constat, le calcul à la main dans sa docstring, et les
relations qui valent pour toute barre — la tourner de 90°, la retourner bout pour bout ou haut-bas, taper la valeur
« auto », couper une charge en deux ou par travée, la déplacer d'un millimètre : le verdict ne change pas.*

| Constat | Ce qui était faux | Ce qui est fait | Effet mesuré (avant → après) |
|---|---|---|---|
| BARR-01 — **non conservatif, critique** | Tube rond en efforts imposés : la résultante des deux moments passait pour un M_y dans (6.61) et (6.62) ; un moment M_z était vérifié avec le N_cr, le χ et le C_m de l'autre axe | § 5.7, « Tube rond » | CHS 168,3×6,3 S235, N 150 kN, M_z 15 kN·m, L_y 3 m, L_z 8 m : « ok » 79,7 % → « nok » 118,4 %, le taux de la même barre saisie en M_y. 300 tubes tournés de 90° : 278 changeaient de taux, 43 de verdict → aucun |
| BARR-06 — **non conservatif, critique** | Efforts imposés, L_c laissé vide, u_z < 1 : la torsion prenait u_z·L_z (la correction BSF-01 du 28/11/2026 ne valait que L_c tapé), quand l'écran écrit « auto · 8,00 » et que le déversement prend 8 m | `moteur._efforts_imposes` donne à `_torsion` la longueur prise, L_z sans u_z (§ 5.5) ; L_c = 0 tapé garde son sens | IPE A 300 S235, N 849 kN, 8 m, u_z 0,25 : « ok » 95,0 % → « nok » 150,4 % (E-Nb-T). u_z = 0,5 : 215 barres comprimées sur 400 changeaient de taux quand on tapait la valeur « auto » → aucune ; à u_z = 1 ou L_c tapé, rien ne bouge |
| BARR-13 — **non conservatif, majeur** | Poutre continue ou à débord : une charge d'exploitation saisie d'un bloc (ce que l'écran pose de lui-même) n'était que présente ou absente partout, quand la doc annonçait « la disposition défavorable, travée par travée » | § 5.8, « Une charge d'exploitation, travée par travée » : le moteur la coupe aux appuis ; option « Q d'un bloc », éteinte par défaut, écrite dans la note | IPE 300, 6 m + débord de 2 m, G 5, Q 15 kN/m : M 104,0 → 125,0 kN·m, « ok » 92,0 % → « nok » 108,6 % (ELS 134 → 160 %). 3 × 6 m, G 6, Q 20 : 109,7 / −137,2 → 132,4 / −155,2 kN·m, 213,5 → 236,2 % (ELS 280,8 → 316,2 %), flèche 13,2 → 17,7 mm |
| BARR-15 — **non conservatif, majeur** | Une charge ponctuelle à un millimètre de l'axe d'un appui ne partageait plus son lieu : type (a) au lieu de (b), le raidisseur disparaissait | § 5.9, « Au droit d'un appui » : jointes dès que leurs longueurs chargées se recouvrent ; une ligne jusqu'à h_w | HEA 700, 1 000 kN, s_s 100 et 300 mm, à 1, 50, 100 et 199 mm de l'axe : âme « ok » 96,8 %, sans raidisseur → « raidisseur », 136 %, comme sur l'axe ; à 250 mm : inchangé, avec la ligne |
| BARR-02 — **non conservatif, majeur** | Méthode ELS, « Coefficient C : Selon la norme » : la contrainte réelle de la section n'était comparée à rien (M × 0,85, jusqu'à × 0,447), même sans effort normal | § 4.4, « La section la plus fléchie » : ligne « Contrainte de la section », et σ_eq avec elle | SHS 200×200×8, 6 m, G 14 kN/m : « ok » 92,2 → « nok » 108,4 % ; HEB 200, M_y 150, ψ −1 : 75,2 → 168,1 % ; HEB 200, P 400, M_y 70 : 98,9 → 111,1 %. 900 barres au hasard : 172 « ok » à tort → 0. C = 1 (le défaut) : rien ne bouge |
| BARR-04 — **majeur** (un module négatif : non conservatif) | PRS à âme de classe 3 : la formule de W_pl,eff cherchait l'axe neutre plastique dans l'âme seulement ; dès qu'il tombe dans la semelle tendue, le module était dix fois trop petit, ou négatif ; en poutre continue, la frappe d'un PRS ordinaire était refusée | § 5.10, « L'âme de classe 3 en classe 2 efficace » | PRS 200×20 / 500×8 / 400×30 S235, 300 kN·m : 140 → 2 841,5 cm³, 952 → 46,9 % ; PRS 180×30 / 410×6 / 490×25 S275, 1 500 kN·m : −429 → 2 705 cm³, « −1 318 % OK » → « nok » 209 % ; continue 5 + 5 m, PRS parti de l'IPE 300, b₁ = 600 : « math domain error » → pris. L'axe dans l'âme : rien ne bouge |
| BARR-08 — non conservatif, mineur | La garde « forces rapprochées » (A-GR) ne comparait que des lieux qui se suivent : un appui entre deux charges la faisait taire | § 5.9, « Ce qui n'est pas fait » : semelle par semelle | HEA 700, 4 + 4 m, deux fois 640 kN (s_s 50) à 0,12 m de part et d'autre de l'appui B : âme « ok » 85,6 % → appui de 600 mm, « raidisseur » sous leur somme (BARR-15), et A-GR « à vérifier ensemble » ; appui de 100 mm, A-GR |
| BARR-09 — non conservatif, mineur | Une charge répartie ou triangulaire sur quelques centimètres échappait à la vérification de l'âme sous force concentrée, sans un mot | § 5.9, « Les LIEUX » : plus courte que h_w, elle est une force | HEA 300, 290 kN sur 0,10 m : « ok » 47,5 % → « raidisseur » 87,7 %, comme la même force en ponctuelle (s_s 100) |
| BARR-10 — non conservatif, mineur | Tirant : le poids propre s'ajoutait toujours en compression (« dans P », ou barre chargée verticale) et faisait baisser la traction ; aux efforts imposés, la note n'écrivait pas l'effort vérifié | § 9.2, « Position de la barre » : il prend le sens de N ; la note écrit « N avec le poids propre » sous l'effort saisi | HEB 300 S235, 12 m, N −200 kN : 5,40 → 6,53 % (ELS 7,96 → 9,16 %) ; barre chargée verticale : 7,63 → 8,62 % (7,96 → 9,16 %). Poteaux : rien ne bouge |
| BARR-05 et BARR-16 — mineurs (côté sûr) | Deux maintiens de la même semelle à la même abscisse : « ZeroDivisionError », saisie refusée. Semelle haute et semelle basse à la même abscisse : une seule comptée, selon l'ordre de saisie | § 9.2, « Maintiens au même endroit » : fondus à la relecture | IPE 300, 6 m, deux « semelle haute » à 3,00 m : refusé → 60,7 %, comme un seul. Haute + basse (G 12 kN/m) : 122,5 ou 66,4 % selon l'ordre → 63,1 %, comme « complet » |

**La relecture de ces corrections (24/12/2026)**, par un second calcul de barres et des états tirés au sort. Les enveloppes de M, de
V et des réactions sous Q travée par travée sont confirmées : 60 poutres continues ou à débords, toutes les dispositions
énumérées par la méthode des déplacements, aucun écart. Ce qu'elle a trouvé, corrigé :

| Ce qui était faux | Ce qui est fait | Effet mesuré (avant → après) |
|---|---|---|
| **Non conservatif.** Une charge posée sur la longueur d'un appui, loin de son axe, partageait son lieu : un seul raidisseur, sur l'axe, ne la tenait pas | § 5.9, « Au droit d'un appui » : elle garde le sien | PRS 300×12 / 600×8 S235, 325 kN (s_s 50) à 170 mm de l'axe d'un appui de 300 mm : âme « ok » → un raidisseur sous la charge (119,1 % sans lui) |
| **Non conservatif.** L'écart de deux forces rapprochées partait de l'axe de l'appui | § 5.9 : de force à force | Le même PRS, 2 × 195 kN à 4,17 et 4,37 m, appui à 4,00 : « ok » → « à vérifier ensemble » (110,6 % ensemble) |
| **Non conservatif.** Une longueur d'appui non saisie comptait pour 0 : à 1 mm de l'axe, rien ne se recouvrait plus | § 5.9 : elle compte pour h_w | HEA 700, 700 kN à 1 mm de l'axe, s_s vides : « ok » 96,7 % → « s_s à saisir », comme sur l'axe |
| Flèche d'un débord sous Q et un vent ou une neige : L/f trop grand, de 4 % au plus | § 5.8 : aux racines de la flèche | IPE 300, 4,4 + 6,1 m + débord de 2,3 m, G 5, Q 9,5, vent 18,2 kN/m : L/468,4 → L/449,4 |
| Du côté sûr : à un millimètre d'une charge, un maintien ne la tenait plus | § 5.9 : sous sa longueur d'appui | IPE 300, 30 kN à 3,001 m, maintien à 3,000 : « non couvert » → « ok » |
| **Non conservatif.** Efforts imposés, N de calcul oublié, « poids propre dans P » coché : l'Eurocode 3 vérifiait le poids propre seul | § 11, F15 : le poids propre n'est pas une saisie | IPE A 300 S235, 8 m, 600 kN en service, « Les deux » : « Conforme, attention 99 % » → « À vérifier » (N 849 saisi : 151 %) |

**Choix du bureau, inchangé (BARR-11).** Une seule classe de section par combinaison, celle de N et M ensemble (§ 5.2) :
un moment infime peut faire passer une âme de la classe 4 à la classe 3 (IPE 750×173 S235, N 4 083,1 kN : 101,0 % sous N
seul, 96,8 % avec 0,001 kN·m ; écart de 4,4 % au plus). L'EN 1993-1-1 l'admet ; rien n'est changé.
