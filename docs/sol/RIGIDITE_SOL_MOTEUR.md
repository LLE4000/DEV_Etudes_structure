# Rigidité du sol — le moteur sans Streamlit et le module du site

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

L'écran Streamlit `modules/rigidite_sol.py` v5.0 (« Raideur élastique des sols », avec `sol_base.py`, `sol_theorie.py`,
`sol_import.py`) reste la **référence** et le **secours** : il n'est pas modifié. Son calcul est extrait dans le paquet
`sol/` (bibliothèque standard seule), qui tourne aussi dans le navigateur (Pyodide) ; le site « Stab Méthodes » le met en
forme dans `api_web/sol.py` (clé `sol`, établi `rigidite-sol`).

> **Défauts NON CONSERVATIFS de l'écran Streamlit** (au sens du module lui-même : « un k surestimé est un écart du
> mauvais côté pour les moments de la dalle »). Le moteur les REPRODUIT (parité) ; le site les signale.
>
> 1. **Le conseil « Prolonge le profil : … il faut typiquement descendre à 2,5·B m » ne dit pas d'où se comptent ces
>    2,5·B.** Le profil se saisit depuis le terrain naturel, la zone d'influence commence à l'assise : sous une semelle
>    à D = 3 m de 2 m de large, l'écran conseille « 5 m » alors qu'il faut au moins D + 2,5·B = 8 m. Qui suit le conseil
>    garde un profil tronqué et un k SURESTIMÉ (le message reste affiché, l'erreur n'est donc pas silencieuse). Le site
>    reprend le message et ajoute « D + 2,5·B = … m sous le TN » ; il met la note « À compléter » (un profil épuisé est
>    une donnée incomplète) et pose ce message sous le verdict, avant les lignes.
> 2. **L'abaque (mode 5) n'a pas de longueur L** : la correction de forme de Terzaghi (sable : ·(1 + 0,5·B/L)/1,5) n'est
>    jamais appliquée ; pour une semelle filante sur sable, le k de l'abaque est SURESTIMÉ jusqu'à 1,5 fois. L'écran (et
>    le site) le présentent comme un ordre de grandeur.
> 3. **Profil trop court quand l'arrêt est le plafond 6·B** : k surestimé lui aussi ; l'écran le dit, mais en accusant à
>    tort le profil saisi (défaut 5 ci-dessous).
> 4. **Un essai SANS frottement (cône mécanique, qc seul) devient UNE couche au qc moyen** ; avec le module suggéré par un
>    type de sol, k sort 12 à 60 fois trop grand (premier cas réel, 02/12/2026). Le site ne suit PLUS l'écran sur ce
>    point : § 9.
> 5. **Le « M suggéré (qc) » vaut 4 à 5 fois celui des rapports de sondage belges** (1,5 · qc) : § 9.2.
> 6. **« Un k élevé augmente les moments de pointe »** : c'est l'inverse sous une charge ; le site l'écrit dans le bon
>    sens (§ 9.1, défaut 19).
> 7. **Un essai À frottement devient UNE couche par nature de sol**, à cheval sur l'assise : une veine molle plus mince que
>    l'épaisseur minimale fond dans sa voisine, une argile dont la pointe croît reste une couche de treize mètres — k sort
>    jusqu'à 2,5 fois trop grand sur les essais de test. Le site ne suit PLUS l'écran sur ce point : § 10.
> 8. **L'unité écrite d'un essai est effacée** : qc est toujours lu en MPa, fs en kPa. En kg/cm², k sort dix fois trop grand,
>    en kPa mille fois, sans un mot. Et le rapport de frottement (« Friction ratio (%) »), l'effort total (« Qt (kN) ») passent
>    pour fs et pour qc. Le site ne suit PLUS l'écran sur ce point : § 13.1.
> 9. **Un sondage sans k quitte l'« Enveloppe tous sondages » sans être nommé**, et son zéro ouvre chaque zone du zonage
>    (« 0,00–22,64 »). Le site le nomme, met la note « À compléter » et écrit « — » : § 13.2.

## 1 · Ce qui est livré

| Fichier | Rôle |
|---|---|
| `sol/base.py` | la base des sols (22 types) : COPIE CONFORME de `modules/sol_base.py` v2.0 (octet pour octet hors de l'en-tête) |
| `sol/theorie.py` | Boussinesq/Newmark, tassement par tranches, k zoné, Robertson, découpage CPT : COPIE CONFORME de `modules/sol_theorie.py` v1.0 |
| `sol/imports.py` | lecture GEF et CSV, contrôle des profondeurs, exports CSV : les fonctions de `modules/sol_import.py` v1.0, sans les PDF (PyMuPDF) |
| `sol/rigidite.py` | ce que l'ÉCRAN fait de ces briques : fondation, sondages, couches, préremplissage par type, import d'un essai (aperçu, découpage, « Remplir le tableau »), k encadré et zoné, enveloppe, profil trop court, données des graphiques, modes 3 à 6, relecture du fichier « Enregistrer », bornes des champs |
| `sol/qc_seul.py` | ce que le SITE ajoute pour un essai sans frottement (§ 9) : le tableau du laboratoire collé tel quel, les couches sur qc seul (naturelles, coupées à l'assise, affinées pour la fondation), M = a · qc, l'écart d'un tableau avec le calcul mesure par mesure. N'est PAS une copie de l'écran |
| `sol/frottement.py` | ce que le SITE ajoute pour un essai À frottement (§ 10) : les couches de l'écran (Robertson) coupées à l'assise et affinées pour la fondation, aux deux bornes du module ; la profondeur sans mesure ; les lignes du tableau ; l'écart avec le calcul mesure par mesure. N'est PAS une copie de l'écran |
| `sol/cotes.py` | ce que le SITE ajoute pour l'assise saisie en COTE (§ 11) : la profondeur d'assise de chaque sondage (terrain − assise), et le résultat de la fondation, chaque sondage calculé à la sienne. N'est PAS une copie de l'écran |
| `sol/lecture.py` | ce que le SITE ajoute AVANT l'analyseur de l'écran (§ 13.1) : la colonne de chaque grandeur, son unité lue et convertie, une unité inconnue refusée, les bornes de ce qu'un cône mesure. N'est PAS une copie de l'écran |
| `api_web/sol.py` | le module du site : état de la note (plusieurs fondations), ce qu'une saisie écrit, le calcul, la réponse de l'écran |
| `api_web/sol_mots.py`, `sol_essais.py`, `sol_saisie.py`, `sol_resultat.py` | les mots et les nombres ; l'essai importé ; le cadre Données ; les résultats des six méthodes (30/12/2026 : un fichier par sujet) |
| `api_web/dessin_sol.py` | les graphiques et coupes en SVG (axes, graduations, légendes ; coupes à l'échelle) |
| `site/web/css/modules/sol.css` | la feuille propre au module (k en grand, plages de k, cartes de couches, import, tableaux) |
| `tests/test_sol_moteur.py` | la PARITÉ avec l'écran Streamlit (faux `st`, faux pandas, faux matplotlib), à la main, mutations, pureté |
| `tests/test_api_web_sol.py` | ce que le site affiche = ce que le moteur calcule ; saisies, refus, effets de bord, import, échappement, SVG ; § 11 : l'essai sans frottement, le découpage vérifié, le tri de l'écran ; § 12 : l'essai à frottement ; § 13 : l'assise en cote |
| `tests/test_sol_qc_seul.py` | `sol/qc_seul.py` : l'ancien résultat (l'écran, inchangé) et le nouveau, la fidélité de k mesurée par le moteur, mutations, pureté |
| `tests/test_sol_frottement.py` | `sol/frottement.py` : de même — l'écart de l'écran mesuré sur cinq essais de synthèse, la copie nommée de sa passe 1, la coupe, l'affinage, le préforage, la couche sans module, mutations, pureté |
| `tests/test_sol_cotes.py` | `sol/cotes.py` : à profondeurs égales, le résultat du moteur clé pour clé (seize fondations, chaque branche de l'assemblage) ; à profondeurs différentes, chaque sondage à la sienne ; mutations du source, pureté |
| `tests/test_sol_lecture.py` | `sol/lecture.py` (§ 13.1) : le même essai écrit en huit unités et donné de quatre façons rend le même k ; les titres de colonnes ; les refus ; la nappe à 0,00 m ; ce que l'analyseur lisait juste, au bit près ; mutations |
| `tests/test_sol_reserves.py` | ce qui met un k en doute (§ 13.2 à 13.4) : huit causes lues partout — la note, le résultat, le zonage, la page reprise, le Générateur SAF —, k refait à la main, 120 notes tirées au hasard ; les théories d'une semelle qui n'est pas carrée ; mutations |
| `site/web/verifier_site.js`, filtre « sol » | le parcours dans le navigateur aux trois formats : l'essai collé, l'aperçu, les couches, « Redécouper », la pression brute, puis l'essai à frottement (les noms de sol, la tourbe et son geste), puis l'assise en cote — la page contre le témoin à chaque pas |
| `tests/test_audit_saf_sol.py` | l'audit du 28/11/2026 (§ 8) : les constats corrigés, l'ancien et le nouveau résultat de chacun |
| `tests/reference_refonte/sol.json` | la photo gelée du module (`tests/test_reference_refonte.py sol`, 34 cas) : regelée trois fois le 03/12/2026, chaque raison écrite dans la photo (§ 9.3, § 10.4, § 11.4) |

## 2 · La méthode (celle de l'écran, inchangée)

Une **fondation** B × L (B le petit côté : échangés si L < B, modes 1 et 2 seulement), assise à D sous le terrain naturel,
pression de contact q (ELS). Le sol est un profil de couches depuis le TN : épaisseur h, module OEDOMÉTRIQUE M, γ.

1. σ_v0(D) = Σ γ·h au-dessus de l'assise (au-delà du profil : le γ de la dernière couche) ; q_net = max(q − σ_v0(D) ; 0)
   (option « pression NETTE », cochée par défaut) ou q (pression brute).
2. Δσ(z) = q_net · I(z) ; I = 4·I_coin(B/2 ; L/2 ; z) au centre, 2·I_coin(B ; L/2) au milieu du grand côté, 2·I_coin(B/2 ; L)
   au milieu du petit côté, I_coin(B ; L) à l'angle (Newmark ; l'arctangente prise par atan2).
3. w = Σ Δσ_i·h_i / M_i par tranches de 5 cm sous l'assise ; arrêt à la première tranche au-delà de B où
   Δσ ≤ critère · σ'_v0 (critère 10 à 30 %, 20 % par défaut), ou à la fin du profil saisi (« profil épuisé »), ou à 6·B
   (« plafond 6·B »). Une couche SANS module dans la zone d'influence : k non calculable (jamais incompressible).
4. k = q_net / w (kN/m³ ; ÷ 1 000 → MN/m³), aux quatre positions, pour la borne BASSE (M) et la borne HAUTE (M haut de
   l'import CPT) des modules : k encadré [min ; max].
5. Le panneau SCIA : k de chaque sondage à la position de référence ; l'enveloppe des sondages ; le zonage de la dalle
   (min des k bas, max des k haut par position).

Modes 3 à 6 : k = q / w (3) ; sol homogène de 60 m comparé aux formules élastiques (E/(B(1−ν²)·Is), Is = 0,88 et 1,12), à
Vesić et à l'ancienne formule E/(2B) (4) ; abaque des 21 sols de la base, k de plaque 0,30 m corrigé par Terzaghi
(sable ·((B+0,3)/2B)², argile ·0,3/B), q = k·w_réf (5) ; plat en béton k_c = E_c/h_c, h_c = α·min(B, L), mortier en série
1/k_eq = 1/k_c + 1/k_g (6).

L'import d'un essai : GEF (colonnes et nappe du fichier), CSV (en-têtes reconnus), ou tableau collé (site seulement : le
MÊME analyseur CSV ; sans en-tête, colonnes profondeur, qc, fs) ; sur le site, chaque colonne est d'abord reconnue à son titre
et convertie de son unité (§ 13.1). Le découpage (`profil_depuis_cpt`) : Ic de Robertson point
par point, regroupement sur la stabilité de Ic (finesse 0,10 à 0,60), fusion des couches plus minces que l'épaisseur
minimale, modules M bas / M haut encadrés. « Remplir le tableau » : type de sol reconnu d'après la classe de Robertson,
Rf = fs/qc, M bas arrondi au dixième, M haut gardé ; la nappe de l'aperçu reportée sur le sondage ET sur la fondation.

Un essai SANS frottement (aucune mesure ne porte fs) ne passe plus par ce découpage (§ 9) : ses couches sont découpées sur
qc seul et portent M = a · qc, a = 1,5 (bas) et 2,25 (haut).

## 3 · La preuve de parité (`tests/test_sol_moteur.py` : 118 contrôles, 0 échec)

1. **Copies conformes** : `sol/base.py` et `sol/theorie.py` = les fichiers de l'écran octet pour octet (hors en-tête) ;
   chaque fonction de `sol/imports.py` a la source de celle de `sol_import.py`.
2. **Mêmes fonctions, mêmes flottants** : 6 625 appels de la théorie rejoués dans les deux copies (Newmark, contraintes,
   tassement, k zoné, élasticité, Vesić, Terzaghi, Robertson, découpage CPT), la base sur 48 libellés, l'import sur 51
   fichiers (GEF, CSV français et anglais, tabulations, Rf, cotes, cm, vides, illisibles) — égalité stricte.
3. **À la main** : Newmark contre les tables publiées (0,1752 ; 0,1999 ; 0,0840 ; 0,1202 ; 0,2439 ; 0,0179) ; tassement d'un
   sol homogène recalculé tranche par tranche ; k = q/w ; plat en béton ; théories ; Terzaghi ; l'itération de Robertson
   refaite au bit près.
4. **L'écran rejoué** : `modules/rigidite_sol.show()` exécuté avec un faux `st` (les widgets rendent l'état), un faux
   pandas (un tableau = ses lignes), un faux matplotlib (une figure = ses séries) sur 53 fondations (défauts de l'écran, L < B,
   nappe, critères, positions, profil trop court, plafond 6·B, sondage écarté, tous écartés, couche sans M, bornes encadrées,
   pression nette nulle, assise sous le profil, roche, fondation de 0,2 m, 30 tirages au hasard, sondage importé) et 40
   fondations des modes 3 à 6 : chaque ligne de la colonne Résultats (avertissements, tableaux SCIA et zonage, enveloppe,
   profil trop court, détail, tranches, métriques), chaque série tracée (diffusion, k(B), CPT) et chaque appel à
   `tassement()` comparés au moteur — **3 027 666 comparaisons strictes**, aucune tolérance.
5. **Les couches** : la légende de 244 lignes ; 286 changements de type (préremplissage) ; les boutons (sondage ➕ 📋 🗑️,
   couche ＋ 🗑️).
6. **L'import** : l'aperçu de 46 essais (réglages changés une fois sur trois), « Remplir le tableau » sur 36 essais, les
   exports CSV.
7. **Le fichier « Enregistrer »** de l'écran relu par le moteur (93 notes) ; les défauts du moteur = l'écran neuf.
8. **Format et domaine** : JSON strict, normalisation idempotente, 38 saisies hors bornes REFUSÉES, bornes lues dans les
   widgets de l'écran.
9. **Mutations** (chacune rougit) : pression nette toujours appliquée, B et L jamais échangés, M haut ignoré, un flottant
   altéré au DERNIER BIT, critère 21 %, abaque avec correction de forme, mortier en parallèle, préremplissage quand qc est
   saisi, M bas non arrondi.
10. **Pureté** : sous Python 3.12 et 3.13 (celui de Pyodide), streamlit, pandas, numpy, matplotlib refusés par
    `sys.meta_path` : le moteur se charge, calcule, et rend les mêmes nombres au bit près.
11. **Le SITE contre l'écran** (ajouté à la relecture) : pour les 93 fondations des sections 4 (53 des modes 1 et 2, 40
    des modes 3 à 6), les chiffres que le SITE affiche — passés par le routeur, lus dans ses fragments HTML : tableau
    SCIA, zonage, enveloppe, w et k au centre, z d'influence, q_net, tranches, chaque nombre de chaque avertissement, k
    des modes 3 à 6, tableau de l'abaque — sont ceux que l'écran rejoué affiche, à l'arrondi d'affichage près (le site
    écrit 2 397,10 où l'écran écrit 2397,10). Contre-épreuve : un k du verdict décalé d'un centième, la comparaison
    rougit. C'est ce contrôle qui a trouvé le « 2.00 m » à l'anglaise des motifs d'arrêt (§ 6). Un écart ASSUMÉ depuis le
    24/12/2026, compté par la suite : un k qui n'est pas calculé (§ 13.2).

Le site (`tests/test_api_web_sol.py`, 77 contrôles) : le k, le tassement, le zonage affichés sont ceux du moteur ; les cinq
méthodes ; 14 saisies refusées avec un message qui nomme le champ, la valeur et la borne ; préremplissage au changement de
type (40 tirages) ; ajout, copie, suppression de sondages et de couches ; import GEF, tableau collé, « Remplir le tableau »
(= `valider_import`), « Abandonner », fichier illisible ; reprise du fichier Streamlit ; les avertissements et le statut de
la note (écarté, tous écartés, incalculable, profil court, pression nette nulle, plafond, encadré) ; les formules
substituées (σ_v0(D) écrit terme à terme redonne la valeur du moteur sur 60 tirages) ; échappement ; SVG bien formés.
Le contrat commun (`tests/test_api_web_modules.py sol`) : 17 OK, parcours de 200 requêtes sans erreur. La section 9 de
`tests/test_api_web_sol.py` fige les corrections de la relecture (§ 6) : chacune rougit si on la retire.

## 4 · L'écran du site : inventaire de l'écran Streamlit, et où il se trouve

*(03/12/2026 : l'écran du site a été TRIÉ — § 9.3 ; ce tableau dit où est aujourd'hui chaque élément de l'écran Streamlit.)*

| Écran Streamlit | Site |
|---|---|
| « Que veux-tu faire ? » (6 modes) | section 1 « Fondation » : menu Méthode (une méthode PAR fondation ; plusieurs fondations par note) — « Sondage CPT ou couches », puis quatre « Outil · … » ; le mode « profil » reste lu, plus proposé |
| Fondation B, L, D, q, Nappe (case + profondeur), « k dépend de la fondation » | section 2 « Semelle et charge » (bornes de l'écran refusées, pas ramenées) |
| Options : critère, ν, pression nette | section « Options de calcul » (repliée, comme l'expander de l'écran) |
| Position de référence (radio du panneau SCIA, toujours visible) | section 2, ligne « k SCIA » (ouverte : le cadre Résultat du site n'a pas de champ) |
| Sondages : nom, ➕, 📋, 🗑️, source | une section par sondage (nom, source, « Copier ce sondage », « Ajouter un sondage », « Supprimer ce sondage ») ; à partir de DEUX sondages, la section « Sondages » (cartes, k de chacun, menu « Dessiné ») |
| Import GEF/CSV/TXT/ASC : aperçu, avertissements, absence de fs, nappe / finesse / épaisseur, tableau découpé, « Remplir le tableau », CSV des mesures et des couches | bloc « Essai de sol » de chaque sondage (un tableau COLLÉ d'abord — il part dès le collage —, ou un fichier), carte de l'essai en attente, couches découpées, boutons, liens CSV ; « Redécouper l'essai » rouvre l'aperçu sur les mesures gardées ; vues « Import » et « Découpage ». Un essai sans frottement a son propre aperçu (§ 9) |
| Couches : h, type, qc, Rf, M, γ, ＋/🗑️, légende (prise en compte, Ic, classe CPT, M encadré / suggéré, roche) ; aides de M (module OEDOMÉTRIQUE) et de γ | une LIGNE par couche (profondeurs, sol, qc, M), l'assise marquée ; celle qu'on modifie se déplie : type et sa description, h, qc, M, module haut, γ, Rf s'il existe, légende (le rapport M / qc, « Prudent : M = 1,5 × qc », la valeur de la littérature dite haute) ; les deux aides sous « Couches, depuis le terrain naturel » |
| « Exporter les mesures brutes en CSV » | lien dans la section du sondage |
| Panneau SCIA : écartés, incalculables, position, tableau, enveloppe, profil trop court, zonage | cadre Résultat (k en grand, lignes par sondage et par zone sur une barre de k commune, messages) et vue « Tableau » (les colonnes de l'écran) |
| Graphique de diffusion (sélecteur de sondage) et sa légende | vue « Diffusion » du sondage dessiné, la légende de l'écran sous le graphique |
| k en fonction de B et sa légende | vue « k(B) », la légende de l'écran sous le graphique |
| Courbes CPT et classification | vue « CPT » (si le sondage a des mesures) |
| Détail par sondage (tassement, q_net, z d'influence, k, arrêt, formules, tranches, h sans module) | fenêtre de calcul de chaque sondage (positions, formules substituées, tranches, arrêt) et fenêtre « Zonage » |
| Modes 3 à 6 : champs, bloc, formules, tableaux, avertissements, légendes | section 2 du mode, verdict, lignes, fenêtre de calcul ; vues « q = k·w », « Comparaison » et « Diffusion » (sol homogène), « Graphique » et « Tableau » de l'abaque, « Coupe » du plat |
| Fiche mémo, pied de page | section « Fiche mémo », messages du résultat |
| 💾 Enregistrer / 📂 Ouvrir (raideur_sol.json) | le fichier .stab du site (la reprise d'un `raideur_sol.json` est retirée le 28/12/2026 : migration, étape 4) |
| Nouveaux sur le site (dessins seulement) | vue « Coupe » (semelle sur le profil, à l'échelle, profondeur d'influence) et vue « Sondages » (côte à côte) |

**Non couvert sur le site** : l'import d'un PDF à courbes vectorielles (PyMuPDF n'existe pas dans le navigateur : le
bouton accepte GEF, CSV et TXT, et le dit) ; le champ « Nom du projet » (le site a le nom de la note ; la note PDF, faite
le 31/12/2026, est au § 15) ; la case « Détail des
calculs » (le site montre toujours le détail, dans la fenêtre de calcul) ; « Réinitialiser » (le site crée une note neuve) ;
l'enregistrement AU FORMAT de l'écran (le site enregistre son .stab ; depuis le 28/12/2026 il ne relit plus
raideur_sol.json). Pas de sélecteur
trié ✓/★ : ce module n'a aucun choix dans un catalogue à dimensionner (le type de sol est une description du terrain).

## 5 · Défauts constatés dans l'écran Streamlit (reproduits par le moteur, écrits ici)

1. **Le découpage d'un essai PLANTE** (TypeError dans `sol_theorie.profil_depuis_cpt`) quand les dernières mesures, sur
   moins que l'épaisseur minimale, n'ont pas d'indice Ic (frottement nul ou absent, capteur muet au refus) : l'écran
   affiche une exception. Le moteur ne corrige pas le calcul : il rend un message (« réduire l'épaisseur minimale, ou
   retirer ces dernières lignes »), le site l'affiche et trace qc et fs sans Ic.
2. **L'export « CSV des couches » PLANTE** dès qu'une couche découpée n'a pas de module (pas d'Ic : un essai sans fs)
   (`sol_import.couches_vers_csv` : `{None:.1f}`) ; l'exception s'affiche sous le bouton « Remplir le tableau ». Le site
   n'offrait pas ce lien et le disait ; depuis le 03/12/2026 un essai sans frottement a ses couches (§ 9) et le site écrit
   leur CSV lui-même (de, à, h, qc, M bas, M haut).
3. **« 💾 Enregistrer » n'enregistre pas les modes 3 à 6** : leurs clés (`rs3_*`, `rs4_*`, `rs5_B`, `rs6_*`) ne commencent
   par aucun préfixe du module (`snd`, `rs_`, `sol_`) ; le fichier rouvert rend les valeurs initiales (seul `rs_w_ref`
   survit). Même cause : « 🧹 Réinitialiser » ne les remet pas à zéro.
4. **Le fichier n'enregistre pas les mesures brutes d'un CPT** (une liste, pas un scalaire) : rouvert, le sondage perd ses
   courbes CPT et l'export des mesures.
5. **« Profil trop court — k surestimé » quand l'arrêt est le plafond 6·B** : le message dit que « les couches saisies
   s'arrêtent là » alors que le profil est plus long ; le site reprend le message et ajoute une précision. *Depuis le
   31/12/2026, un message par CAUSE : le plafond 6·B, ou le profil (§ 15).*
6. **Le graphique k(B) ignore l'option « pression nette »** (toujours nette) et intègre par tranches de 10 cm (5 cm pour
   le résultat) : avec la pression brute, la courbe ne passe pas par le k affiché.
7. **Les courbes CPT de l'écran découpent avec les réglages par défaut** (finesse 0,25, épaisseur 0,50 m, ν 0,30), pas ceux
   de l'aperçu d'import : l'Ic tracé peut différer des couches du tableau.
8. **L'abaque n'applique pas la correction de forme** de Terzaghi (L n'est pas transmis à `k_terzaghi_taille`).
9. **Mode 4 : B et L ne sont pas échangés** si L < B (seulement dans les modes 1 et 2) ; les formules élastiques n'utilisent
   que B, au coefficient de forme du CARRÉ : pour une semelle allongée, leur k est surestimé (la ligne « souple » : +37 % à
   L/B = 2, +88 % à L/B = 5). Le site écrit « semelle carrée » sur ces deux lignes dès que L ≠ B (§ 13.4).
10. **Deux sondages du même nom** : le menu du graphique choisit par NOM, l'écran ne trace que le premier (le site choisit
    par position).
11. **La nappe proposée à l'import** est celle de la fondation même quand la nappe n'y est pas cochée — et, avant le § 13.1,
    même quand le fichier mesure la nappe à 0,00 m.
12. **Les champs ramènent EN SILENCE une saisie hors bornes à la borne** (min_value, max_value des widgets : B ≥ 0,2 m,
    ν ≤ 0,49, γ de 8 à 26, finesse 0,10 à 0,60…) : le site REFUSE la saisie avec un message qui nomme le champ, la valeur et
    la borne (`rigidite.BORNES`, lues dans les widgets et contrôlées par le test).
13. **Le conseil « descendre à 2,5·B m »** du message « Profil trop court » ne dit pas qu'il se compte sous l'assise
    (défaut non conservatif n° 1, en tête de ce document) ; le site ajoute « D + 2,5·B = … m sous le TN »
    (`courts.profondeur_conseillee_tn`, calculé par le moteur). *Depuis le 31/12/2026, il n'écrit qu'UNE profondeur,
    comptée depuis le terrain naturel (§ 15).*
14. **Les motifs d'arrêt sont écrits à l'anglaise** (« profil incomplet : 2.00 m sans module M », « Δσ ≤ 20% ») : le site
    les écrit à la française (« 2,00 m », « 20 % »).
15. **Aucune borne haute** sur la plupart des champs (q, M, B, w…) : 1e308 y donne « inf » ou une exception (B = L = q =
    1e308 : division par zéro). Le site refuse toute donnée au-delà de 10⁶ dans l'unité du champ
    (`rigidite.VRAISEMBLANCE`, « hors de toute vraisemblance »).
16. **« 📂 Ouvrir » accepte en silence un fichier mal formé** : un ordre de couches « abc » devient trois couches par défaut
    (h = 1 m, M = 0) ; un sondage sans identifiant lève une exception Python. Le moteur du site les refuse avec un message
    en français (« ordre des couches du sondage 1 illisible », « sondage illisible dans le fichier »).
17. **Un essai sans frottement devient UNE couche au qc moyen, sans module** (§ 9.1) — non conservatif.
18. **Le tableau d'un laboratoire collé tel quel donne la COTE pour qc** (§ 9.1) — non conservatif.
19. **« Un k élevé augmente les moments de pointe »** : l'inverse sous une charge (§ 9.1).

Les défauts 20 à 24 (l'essai à frottement) sont au § 10.1 ; 25 à 28 (les unités et les titres d'un essai, la nappe à 0,00 m, le
k qui n'est pas calculé) aux § 13.1 et 13.2.

## 6 · Relecture indépendante (07/11/2026)

Une relecture par un agent qui n'avait pas construit le module : chiffres du site contre l'écran rejoué (27 cas variés
à la main, puis les 93 fondations du test, § 3.11), couverture ligne à ligne de l'écran, captures regardées (PC,
tablette, téléphone, chaque vue, l'import, deux sondages, une assise profonde sur un profil court, les quatre autres
méthodes), saisies absurdes et notes abîmées. Corrigé :

- **chiffres** : aucun écart de valeur ; les motifs d'arrêt à l'anglaise « 2.00 m » (défaut 14) ; le double
  échappement guetté (aucun) ;
- **non conservatif** : la précision « D + 2,5·B » (défaut 13), le message « Profil trop court » posé sous le verdict
  avant les lignes, la note « À compléter » quand un profil est épuisé ;
- **robustesse** : plafond de vraisemblance 10⁶ (OverflowError et ZeroDivisionError rendues jusque-là par le
  routeur), mesures CPT non finies refusées dans une note, fichier Streamlit mal formé refusé en français ;
- **couverture** : les légendes de l'écran sous les graphiques de diffusion et k(B) (elles manquaient), « k dépend de la
  fondation », les aides de M et de γ, la position de référence SCIA sortie des options repliées ;
- **écran** : libellés du menu Méthode qui ne se coupent plus, unités une seule fois dans les cartes de couches,
  indices écrits en indice dans les dessins (q<sub>net</sub>, h<sub>c</sub>, E<sub>c</sub>, t<sub>g</sub>, σ'<sub>v0</sub>, et
  non « q_net »), espace fine insécable des milliers dans les dessins et tableaux, repères « assise » et « nappe » de la
  vue « Sondages » qui ne chevauchent plus les colonnes, pied sur une ligne (méthode · moteur · v5.0), l'avertissement
  de pré-dimensionnement une seule fois.
- **le pied du résultat (25/12/2026, charte E27)** : l'avertissement de pré-dimensionnement est trois phrases nommées
  (`PIED_QUOI`, `PIED_POURQUOI`, `PIED_RENVOI`) ; l'écran écrit la première et la dernière, le pourquoi (les corrélations
  qui divergent d'un facteur 2 à 4) est dans le volet replié « Hypothèses et limites », avec « Valeur unique… » et le
  rappel « le centre tasse plus que les bords… », sorti du bloc du zonage (sa fenêtre de calcul le dit toujours). La page
  de résultats reprise par le Générateur SAF garde la phrase entière (`PIED`).

## 7 · Besoins communs relevés

- Une **ligne de résultat sans taux** (valeur et plage, sur une barre commune) et un **verdict de valeur** (k en grand) pour
  les modules de consultation : `C.ligne_res` et `C.chip` ne savent écrire qu'un taux (ici `_ligne_k` et `_verdict`, mêmes
  classes que les briques).
- Une **fenêtre de calcul à colonnes libres** : `C.fenetre_calcul` impose « Vérification, Formule, Valeur, Limite, Taux » ;
  le module remplace son tableau vide par le sien (contrôlé par une assertion).
- Un **bouton de téléchargement** (exports CSV) : le module pose un lien `download` en `data:` (permis par la politique de
  sécurité, aucune ressource externe).
- La mention « mm · à l'échelle » de la feuille ne convient pas aux graphiques : le module la masque dans sa feuille de style.
- Au téléphone, l'établi n'a pas encore d'onglets Données / Dessin / Résultat (le `data-tab` du banc est fixe).
- Un champ dans le cadre Résultat (la position de référence SCIA est un choix de LECTURE du résultat, comme le radio de
  l'écran Streamlit) : l'établi ne relie que les champs du cadre Données.
- Sur tablette, la toile est étroite : les graphiques (700 unités de large) y sont lus à environ 0,6 ; un zoom de la toile
  servirait tous les modules à graphiques.

## 8 · Audit du 28/11/2026

Un audit indépendant, chaque constat revu par un vérificateur adverse ; corrigé et figé par `tests/test_audit_saf_sol.py`
(l'ancien et le nouveau résultat dans l'intitulé de chaque contrôle ; chaque correction retirée sur une copie fait rougir sa
section). La part du Générateur SAF est dans `docs/saf/GENERATEUR_SAF.md` § 12.

- **SOL-E01** — mode Théories : la ligne de l'ancienne formule se lisait « ⚠ contrainte supposée uniforme — biaisée ·
  biaisée » (l'écran ajoutait « · biaisée » à un domaine qui finit déjà par « biaisée ») : une fois, et la ligne reste orange.
- **SOL-E02** — les refus : « Saisie refusée : Largeur B = 0 refusé : au moins 0,2 (borne de l'écran Streamlit, qui ramène la
  saisie à la borne sans le dire) » devient « Saisie refusée : Largeur B : au moins 0,2 (saisi : 0) » (le champ, la borne,
  la valeur ; l'origine des bornes — les widgets de l'écran Streamlit — reste écrite au § 5.12, pas dans le message) ; un
  chemin ou une valeur forgés rendent « sondage ou couche inconnu », « champ inconnu », « valeur illisible », et non plus
  « list index out of range » ou « unhashable type: 'list' ».
- **Ce que le Générateur SAF reprend** (SAF-E10, SAFSOL-02) : `page_resultats` rend aussi `niveau`, `statut` et `mode` de
  la fondation ouverte, et `reserves` — les messages qui mettent ses k en doute (profil trop court : k surestimé ; sondage
  écarté ; k non calculable ; « Théories » : un ordre de grandeur). Sa docstring disait « [] : k n'est pas calculé — l'abaque,
  un profil à compléter » : un profil ÉPUISÉ donne bien un k, surestimé, et c'était ce k que le Générateur SAF reprenait sans
  un mot. Le texte « k = q_net / w · paramètre de sol C_1z » est composé en indices dans la note (SAF-E15).

### Audit du 28/11/2026 — choix à trancher par le bureau

1. **SAFSOL-09 — « Vesić (1961) » du mode 4 sans le facteur de raideur relative.** La ligne écrit k = E/(B·(1 − ν²)) ; la
   formule complète (de mémoire) est k = 0,65/B·(E_s·B⁴/(E_f·I_f))^(1/12)·E_s/(1 − ν²), et la docstring de `theorie.k_vesic`
   dit le facteur « 0,9 à 1,1 dans les cas courants ». Mesuré : semelle 2 m × 0,50 m en béton (E_f·I_f = 683 333 kN·m²,
   E_s = 25 MPa) : facteur 0,62, k = 8,54 au lieu des 13,74 MN/m³ affichés (×1,6) ; dalle de grue 8 m × 0,50 m : facteur 0,88.
   Effet sur les calculs : nul (le mode 4 compare ; le k retenu et repris est celui du tassement, 18,71 MN/m³ ici).
   `sol/theorie.py` est une COPIE CONFORME de l'écran Streamlit (§ 3.1) : on n'y touche pas. *À décider* : renommer la ligne
   « Vesić simplifié (Bowles) » dans `sol/rigidite.py` (et « k_Vesić,simplifié » à l'écran), le domaine disant « sans la raideur
   de la fondation, 0,65·(E_s·B⁴/E_f·I_f)^(1/12) pris égal à 1 » ; ou appliquer le facteur avec la raideur de la fondation.

**Incertain** — **SAFSOL-10** : la correction de forme de Terzaghi n'est appliquée qu'au sable (`theorie.k_terzaghi_taille`,
copie conforme) ; de mémoire, Terzaghi (1955) et les manuels la donnent aussi pour l'argile raide, et le défaut non
conservateur n° 2 (en tête) vaudrait alors aussi pour l'argile. À confirmer sur la source ; sans effet aujourd'hui (l'abaque
ne reçoit jamais L). **Écartés** : aucun.

## 9 · Premier cas réel (02/12/2026) : l'essai sans frottement, puis le tri de l'écran (03/12/2026)

Le module a servi pour la première fois sur un vrai rapport géotechnique : quatre sondages au cône MÉCANIQUE (CPT-M
200 kN, qc seul, une mesure tous les 20 cm, 18 m de profondeur) et une dalle de 6,3 × 17,5 m au fond d'un terrassement de
2,25 m. Les mesures ne sont pas dans le dépôt ; cette section en donne les chiffres agrégés. Le moteur de l'écran
(`sol/base.py`, `sol/theorie.py`, `sol/imports.py`, `sol/rigidite.py`) ne change pas : ce que le site ajoute est dans
`sol/qc_seul.py` (bibliothèque standard seule) et dans `api_web/sol.py`.

### 9.1 · Trois défauts NON CONSERVATIFS de plus, que le site ne suit plus

17. **Un essai sans frottement devenait UNE couche au qc MOYEN, sans module.** Le découpage de l'écran regroupe les
    mesures sur l'indice Ic de Robertson, qui demande fs : sans lui, tout le sondage est un seul groupe. Sur les quatre
    sondages : une couche de 18 m à 11 à 14 MPa, alors que les cinq premiers mètres sous la dalle tenaient entre 0,4 et
    2 MPa. Le texte de l'import disait pourtant « Les couches seront créées d'après qc seul ». Un type de sol choisi
    ensuite (« Sable moyennement compact » : 67 à 93 MPa suggérés) donnait k = 13 à 18 MN/m³ pour 0,29 à 1,14 calculés
    couche par couche — 12 à 60 fois trop. Le site découpe maintenant sur qc seul (`qc_seul.decouper`, § 9.2).
18. **Le tableau du laboratoire collé tel quel donnait la COTE pour qc.** Le classeur d'un laboratoire belge porte quatre
    colonnes (profondeur, cote TAW / DNG, qc, effort total) ; sans en-tête reconnu, l'écran lit « profondeur, qc, fs » :
    sur l'essai de test, qc = 50,99 MPa (la cote) et fs = 2,20 kPa (le qc). La colonne des cotes se reconnaît à son CONTENU
    (profondeur + cote = constante à 3 cm près) : `qc_seul.preparer_colle` l'écarte et rend la cote de la surface du
    sondage. Un tableau sans colonne de cotes est rendu tel quel. Le même classeur enregistré en CSV était refusé
    (« Colonnes non reconnues ») : il est lu de même.
19. **« Un k élevé augmente les moments de pointe » : c'est l'inverse.** Le message du résultat et la fiche mémo (« un k
    trop faible … diminue souvent les moments de pointe sous poteaux ») envoyaient vérifier les moments à la borne HAUTE.
    Sous une charge, le moment d'une poutre sur sol élastique vaut P / (4·β), β = (k·b / 4·E·I)^¼ : il croît quand k
    baisse. Mesuré sur la dalle du cas réel (15 cm, solveur de plaque du Générateur SAF, enveloppe ELS, torsion comprise) :
    28 kNm/m à k = 0,3 MN/m³, 19 à 0,5, 12 à 1, 9,6 à 2, 8,4 à 3. Le site écrit désormais « un k faible augmente les
    tassements et les moments de flexion sous les charges ; un k élevé concentre les pressions sous les charges ».
    L'écran Streamlit garde sa phrase (`modules/` ne se modifie pas).

Et un cul-de-sac : **une dalle plus légère que les terres enlevées** (10 kPa pour 41 kPa à l'assise) rend, en pression
nette, « Calcul impossible — pression nette nulle », sans dire quoi faire. La rubrique « Fondation » le dit maintenant, avec
le geste qui en sort : « Calculer en pression brute », qui rend une valeur BASSE de k (le sol, seulement rechargé, est plus
raide qu'au premier chargement). Le calcul en rechargement lui-même n'est pas fait : son facteur (2 à 6 selon les sols,
3 par défaut dans un logiciel de géotechnique) n'est ni dans une norme ni dans un rapport — il attend l'avis d'un
géotechnicien (§ 9.4).

### 9.2 · Le module tiré de la pointe, et le découpage VÉRIFIÉ

**M = a · qc, deux bornes.**

- **a = 1,5 (bas)** : la valeur des rapports de sondage belges — formule de Terzaghi, constante de compressibilité
  C = a · qc / p_b (Buisman, De Beer), dont le module tangent vaut a · qc. Leur texte type : « a = 1,5 pour les couches de
  sable peu compact et les couches faibles ; 2,0 pour les sables compacts et les couches consolidées de cohésion normale ;
  2,5 pour les couches rigides et surconsolidées ; 0,5 à 0,7 pour l'argile organique et la tourbe ». Recalculés avec cette
  formule, les tassements publiés par le rapport du cas réel sont retrouvés à 6 % près (médiane de 30 valeurs).
- **a = 2,25 (haut)** : 1,5 / (2/3) — « le tassement effectif équivaut à environ 2/3 du tassement calculé » (même texte).
- Les deux rapports se règlent dans l'aperçu de l'essai (de 0,3 à 10) et se lisent avec le résultat : « Module tiré de la
  pointe : M = 1,5 × qc (bas) à 2,25 × qc (haut) ». Une couche de tourbe se corrige à la main (module et module haut).
- **Le « M suggéré (qc) » de l'écran** (base des sols : E = α·qc, puis × 1,35) vaut 4 à 5 fois 1,5 · qc. Avec lui, les
  quatre sondages donnent k = 1,29 à 4,73 MN/m³ au lieu de 0,29 à 1,14. Il reste dit, sous une couche dépliée, comme
  « littérature, valeur haute » ; le rapport M / qc de la couche est écrit en clair, et dit « élevé » au-delà de 2,5 ; un
  bouton pose la valeur prudente. *À confirmer sur le texte officiel* : l'annexe D.4 de l'EN 1997-2 donnerait en exemple
  (Sanglerat) 1,5 à 2 pour les sables et 2 à 8 pour les argiles et limons — lue dans une copie en ligne, pas dans la norme.

**Le découpage** (`qc_seul.decouper`), en trois temps. La référence est le calcul MESURE PAR MESURE — celui des rapports
de sondage, qui tassent chaque mesure de 20 cm ; les couches n'en sont que le résumé, et ce résumé est VÉRIFIÉ.

1. *Les couches naturelles* : une segmentation binaire sur ln qc (deux parties qui diffèrent d'un facteur 1,5 et font
   chacune 0,40 m — deux mesures) ; le qc d'une couche est la moyenne HARMONIQUE de ses mesures. La profondeur sans mesure
   en tête (le préforage) est une couche SANS module : si l'assise est au-dessus, le moteur refuse de calculer (« profil
   incomplet »), comme le rapport lui-même (« pas de calcul pour les niveaux d'assise supérieurs à la profondeur préforée »).
2. *Une limite imposée à l'ASSISE* : la couche qui la contient est scindée, chaque part gardant la moyenne de SES mesures
   (une couche à cheval mêle des mesures d'au-dessus de l'assise, qui ne tassent pas, à celles d'en dessous : −24 % sur k
   sur un essai de test). À moins d'une demi-tranche du moteur (2,5 cm) d'une limite de mesure, c'est cette limite qui vient
   sur l'assise.
3. *L'affinage pour la fondation* : la diffusion des contraintes sous elle (les tranches du moteur : Δσ·dz à chaque
   profondeur, aux quatre positions — elles ne dépendent pas des modules) dit ce que chaque profondeur pèse dans le
   tassement. L'écart d'une couche avec ses mesures est la covariance, sur son épaisseur, de la contrainte et de la
   compressibilité ; tant que k s'écarte de plus de 2 % à une position, ou qu'une couche seule pèse plus de 2 %, la couche
   qui pèse le plus est recoupée là où la coupe sépare le mieux ses mesures. Au pire, l'affinage rend le profil mesure par
   mesure.

Mesuré par le MOTEUR, aux quatre positions, sur les lignes du tableau arrondies comme le site les écrit — quatre sondages
réels × 120 fondations (l'assise balayée tous les 10 cm de 1,5 à 4 m sous quatre tailles, plus seize géométries de 0,5 à
30 m), soit 480 cas :

| | écart médian de k | maximum | lignes par sondage |
|---|---|---|---|
| couches naturelles, coupées à l'assise | 2,3 % | 13 % | 11 à 14 (12,7 en moyenne) |
| avec l'affinage | 0,8 % | 2,0 % | 11 à 17 (13,6) |

Sur les essais de test du dépôt (`tests/test_sol_qc_seul.py`, 900 cas) : une veine molle d'UNE mesure juste sous une
semelle de 1 m faussait k de +291 % sans affinage (elle fond dans sa couche) — 2,0 % avec, en 3 à 7 lignes ; une pointe qui
croît avec la profondeur, jusqu'à +20 % sans, 2 % avec. Une première version (03/12/2026, jamais livrée) redécoupait le sol
de part et d'autre de l'assise : un copeau de sol mou sous la coupe, plus mince que 0,40 m, fondait dans sa voisine raide
et k sortait jusqu'à 88 % trop grand — d'où la scission des couches naturelles, sans les redécouper. Un essai plus fin que
le moteur (un pas sous 5 cm) est d'abord ramené à des cellules de 10 cm : le moteur lit le sol au milieu de tranches de 5 cm.

Le découpage est fait pour UNE fondation. Si son assise ou sa taille change ensuite, le tableau peut ne plus résumer
l'essai : à chaque affichage, le site recalcule l'écart du tableau avec le calcul mesure par mesure (`qc_seul.ecart_k`,
sur les épaisseurs et les pointes du tableau) et, au-delà de 5 %, le dit dans la rubrique du sondage, avec le geste
« Redécouper l'essai » (l'aperçu rouvert sur les mesures gardées). Mesuré sur le cas réel : la dalle remplacée par une
semelle de 1 m, l'écart d'un des quatre sondages passe à −11 %. *Depuis le 24/12/2026*, le résultat, le niveau de la note et la
page reprise le disent aussi (§ 13.2).

### 9.3 · Le tri de l'écran (demande du propriétaire : « il y a plein de trucs, c'est compliqué à comprendre »)

| Avant | Maintenant |
|---|---|
| Menu « Méthode » : six entrées, dont deux (« Sondage CPT importé », « Profil saisi à la main ») demandent les mêmes données | « Sondage CPT ou couches », puis quatre « Outil · … » ; le mode « profil » reste lu (une note qui le porte le garde) |
| L'import d'un essai : le fichier d'abord, le tableau collé ensuite ; un tableau collé ne partait qu'en QUITTANT la zone | « Essai de sol » : coller d'abord (le geste courant), ou un fichier ; le tableau collé part dès le collage (`data-coller` sur la zone, `js/etabli.js`) |
| Rubrique « Sondages » (liste, « Dessiné ») toujours là | Seulement à partir de deux sondages ; « Ajouter un sondage » est aussi dans les actions de chaque sondage |
| Une carte de six champs par couche (douze couches : trois écrans de téléphone) | Une LIGNE par couche (profondeurs, sol, qc, M) ; celle qu'on modifie se déplie (`ouverte`) : épaisseur, pointe, module, puis module haut, poids, et le frottement seulement s'il existe |
| Rien ne montre où est la fondation dans les couches | L'ASSISE est marquée dans la liste des couches et dans l'aperçu d'un essai : au-dessus d'elle, rien n'entre dans le calcul |
| Aperçu d'un essai sans frottement : « finesse » et « épaisseur mini », sans effet utile | La nappe et les deux rapports M / qc ; un tableau (profondeur, qc, M) ; une phrase : ce que ces couches gardent d'écart avec le calcul mesure par mesure |
| « M suggéré (qc) » sous la couche | Le rapport M / qc de la couche, le bouton « Prudent : M = 1,5 × qc », la valeur de la littérature dite haute |
| Le module haut ne venait que d'un import | Champ « module haut » de chaque couche (vide : pas d'encadrement) |
| Rien ne dit d'où vient le résultat | Sous les blocs : le rapport M / qc retenu, et « Où se fait le tassement » (les deux couches qui pèsent le plus, pour le sondage qui gouverne) |
| Dessins : une couche sans type s'appelle « — », un module faible s'écrit « M = 1 MPa » | Sa pointe (« qc 0,33 MPa ») et son module au dixième ou au centième (« M = 0,5 MPa ») ; l'étiquette « nappe » ne passe plus sur celle d'une couche |

Ce que le site ajoute à la fondation du moteur (`api_web/sol.PROPRES`) : `trace`, `qc_seul` (les deux rapports) et
`ouverte` (la couche dépliée). Une note d'avant (sans ces clés) se relit avec les défauts.

Ce que la suite complète de fin de lot a fait SUIVRE, et ce qu'elle a TROUVÉ :

- *suit* — la photo gelée du module (`tests/reference_refonte/sol.json`) décrivait l'ancien écran. Comparée en entier à
  la nouvelle avant d'être refaite : aucun k, aucun tassement, aucun verdict, aucun dessin ne change, aucune valeur
  montrée ne disparaît ; s'ajoutent les clés `ouverte` et `qc_seul` de la note et l'avis « Où se fait le tassement ».
  Les champs d'une couche ne se voient plus que dans sa ligne dépliée : neuf cas de plus les photographient (une couche
  ouverte, l'essai sans frottement collé puis versé, l'assise déplacée, « Redécouper », la pression nette nulle puis
  brute, un rapport hors domaine). Regel accepté avec sa raison, écrite dans la photo ;
- *suit* — la section « sol » du parcours du navigateur n'était pas dans la table des morceaux
  (`outils/parcours_parallele.py`, MORCEAUX et SECTIONS) : inscrite ;
- *trouvé* — `commun.zone_texte` écrivait l'attribut `data-coller` avec un antislash DANS l'expression d'une f-string :
  une erreur de syntaxe avant Python 3.12, et le harnais charge `api_web/commun.py` avec le python3 du système
  (3.11). Ni le navigateur (Pyodide : Python 3.13) ni les suites (python3.12) ne le voyaient ; les parcours filtrés du
  module (« sol », « module:sol », « formats:sol ») non plus : ils ne jouent pas le contrôle des briques. L'attribut est
  préparé hors de la f-string ;
  `tests/test_site_web.py` § 10 rougit s'il y revient.

### 9.4 · Ce qui reste ouvert

- **Le rechargement** après terrassement (§ 9.1) : un facteur à faire confirmer par le géotechnicien du projet.
- **Les cotes** : chaque sondage a sa propre cote de surface ; l'assise se saisissait en profondeur, commune à tous les
  sondages. Sur le cas réel, les quatre surfaces s'étagent sur 38 cm : la même profondeur d'assise y tombe jusqu'à 38 cm
  plus haut ou plus bas selon le sondage, et k s'en écarte jusqu'à 7 % (1,06 pour 1,14 MN/m³ sur un sondage). *Fait le
  03/12/2026, sur l'accord du propriétaire* : l'assise se saisit aussi en COTE — § 11. La nappe reste une profondeur.
- **Le classeur .xls du laboratoire** ne se lit pas (binaire) : on colle ses colonnes.
- **L'annexe D.4 de l'EN 1997-2** : à lire dans le texte officiel avant d'en faire des valeurs proposées.
- **Un essai À frottement** gardait le découpage de l'écran : mesuré puis vérifié le même jour — § 10.

## 10 · L'essai À frottement, vérifié pour la fondation (03/12/2026)

Demande du propriétaire : « parfois on a qc avec frottement : il ne faut pas se dire qu'on a toujours sans frottement ».
Un essai qui mesure fs (cône électrique, cône mécanique à manchon) passait par le découpage de l'écran
(`sol/theorie.profil_depuis_cpt`, inchangé) : une couche par NATURE de sol — la stabilité de l'indice Ic de Robertson —, à
son module harmonique. Ce que le site ajoute est dans `sol/frottement.py` (bibliothèque standard seule) et dans
`api_web/sol.py` ; le moteur de l'écran ne change pas.

### 10.1 · Cinq défauts de plus, que le site ne suit plus

20. **Une couche à cheval sur l'ASSISE** mêle des mesures d'au-dessus de la fondation, qui ne tassent pas, à celles d'en
    dessous. La couche de treize mètres ci-dessous, coupée à 1,50 m : 3,8 MPa au-dessus, 14,9 en dessous, 11,4 d'un bloc.
21. **Une nature de sol n'est pas une raideur.** Une veine d'argile molle de 30 cm, plus mince que l'épaisseur minimale
    (0,50 m), FOND dans sa voisine : la couche de 3 à 8 m sort à 14 MPa quand les mesures de la veine tiennent 1,5 à
    2,4 MPa. Une argile dont la pointe croît avec la profondeur reste UNE couche, à son module moyen.
22. **Le tableau arrondissait le module bas au dixième de MPa** (le module haut, lui, restait entier) : 5 % sur 1 MPa.
23. **La profondeur SANS MESURE en tête (un préforage) recevait le module de la première couche**, qui remontait jusqu'à
    la surface : sous une semelle assise au-dessus de la première mesure, k se calculait sur du sol que l'essai n'a pas
    vu.
24. **Le TYPE de la base des sols était tiré des MOTS de la classe** (`sol/base.match_soil_type`) : « Sable propre à sable
    limoneux » devenait « Limon (loess) » — le mot « limon » est cherché avant « sable » —, et toute argile, même de
    0,5 MPa, « Argile ferme / raide ». Ce nom allait dans la liste des couches et dans les dessins.

**Mesuré** par le MOTEUR sur les essais de `tests/test_sol_frottement.py` (cinq essais de synthèse, à 2 cm et à 20 cm ;
64 fondations — quatre tailles, l'assise balayée tous les 20 cm de 0,6 à 3,6 m —, deux positions, deux bornes du module),
k du tableau de l'écran rapporté à k mesure par mesure :

| essai | écart de k, tableau de l'écran | avec la coupe et l'affinage (16 fondations, 4 positions) | lignes |
|---|---|---|---|
| limon, sable dense, argile (profil franc) | médian 0,4 %, maximum 2 % | 0,7 % | 5 |
| sable lâche, veine d'argile molle de 30 cm | jusqu'à **+246 %** (−50 % au plus) | 1,1 % | 4 à 5 |
| tourbe de 1,5 m sur sable | jusqu'à **+29 %** (−10 %) | 1,9 % | 4 à 6 |
| argile dont la pointe croît | jusqu'à **+154 %** (−28 %) | 1,8 % | 5 à 7 |
| le profil franc au pas de 20 cm | — | 1,2 % | 5 |

Les plus grands écarts sont tous du côté NON CONSERVATIF (k trop grand).

### 10.2 · Le découpage vérifié (`sol/frottement.py`)

La référence est, comme au § 9.2, le calcul MESURE PAR MESURE ; les couches n'en sont que le résumé, et ce résumé est
vérifié.

1. *Les mesures* (`mesures`) : la passe 1 de l'écran refaite mesure par mesure (σv0 à 19 kN/m³, σ'v0, Ic, M bas, M haut).
   C'est une COPIE NOMMÉE : la suite la lie à l'original — les mesures d'une couche de l'écran redonnent son nombre de
   mesures, son Ic moyen et ses deux modules, à 1e-9. Chaque mesure tient la tranche qui finit sur elle (la convention de
   l'écran) ; la PREMIÈRE ne remonte pas au-delà d'un pas de l'essai : au-dessus, c'est une couche sans mesure ni module —
   le moteur refuse alors de calculer si l'assise y est (« profil incomplet »), comme pour un essai sans frottement.
2. *Les couches naturelles* : celles de l'écran, à ses deux réglages (finesse Ic, épaisseur minimale).
3. *Une limite imposée à l'ASSISE* (`qc_seul.imposer`, devenu public) : la couche est scindée, chaque part au module de
   SES mesures.
4. *L'affinage pour la fondation* (`qc_seul.affiner`, devenu public) : mené sur les DEUX bornes du module, jusqu'à ce
   qu'aucune ne demande plus de coupe — elles ne suivent pas la même loi avec la profondeur (affiné sur la borne basse
   seule, k à la borne haute sortait à 4,2 % sur la tourbe). La tolérance est celle du § 9.2 (2 %).

Trois règles de plus :

- **Le module d'une couche est la moyenne harmonique de ses mesures PAR ÉPAISSEUR** (ce sont les compressibilités qui
  s'ajoutent). L'écran donne une voix par mesure : à pas constant c'est la même chose, et sans coupe ni fondation le
  module rend les couches de l'écran (limites, Ic, classe, pointe, frottement, poids à l'identique ; modules à 1e-9).
- **Un essai plus fin que le moteur** (pas sous 5 cm) est ramené à des cellules de 10 cm formées DANS chaque couche
  naturelle, jamais à cheval sur une limite de Robertson.
- **Une mesure sans frottement** dans une couche prend le module de sa couche (l'écran l'écarte de sa moyenne). **Une
  couche entière sans frottement** n'a pas de module : elle n'empêche rien tant que la fondation ne la charge pas (le
  reste est affiné) ; si elle la charge, l'écart ne se mesure pas et le moteur refuse de calculer — son module est à
  saisir.

### 10.3 · L'écran

- **L'aperçu** dit « Essai avec frottement », garde la nappe et les deux réglages de l'écran, puis montre le MÊME tableau
  que l'essai sans frottement (profondeur, qc, M bas – haut), les couches rangées sous le nom de leur sol (la classe de
  Robertson), l'assise marquée, et la même phrase : ce que ces couches gardent d'écart avec le calcul mesure par mesure.
- **« Remplir le tableau »** verse ces couches : Rf, les deux modules au millième, le poids, Ic et la classe. Le TYPE de
  la base reste « — » : la couche se nomme par sa classe de Robertson, dans la liste et dans les dessins. Un essai dit un
  comportement, pas une géologie : le type se choisit en connaissant le terrain (choix du site, à valider par le
  bureau — il ne touche ni le module ni le poids).
- **La fondation change** : l'avis « Ces couches ne résument plus l'essai » vaut aussi pour ces essais, mesuré sur les
  seules LIMITES du tableau (`frottement.cellules_tableau`, `ecart_limites`) — un module retouché à la main n'est pas un
  écart de découpage. « Redécouper l'essai » rouvre l'aperçu sur les mesures gardées.
- **Le préforage** : la ligne « pas de mesure (préforage) », et un avis quand l'assise est au-dessus de la première
  mesure.
- **Le sol organique** (Ic ≥ 3,60, zone 2) : l'aperçu le dit, chiffres à l'appui — sur la tourbe de test la corrélation
  rend M = 1,4 à 3,4 × qc, les rapports de sondage belges 0,5 à 0,7 × qc. La couche dépliée offre le geste « Organique :
  M = 0,5 à 0,7 × qc » (il pose M et M haut) au lieu de « Prudent : 1,5 × qc », qui ne l'est pas sur ces sols ; une couche
  très molle sans Ic (qc < 0,5 MPa) reçoit le même geste, en « Si organique ».
- **Le résultat dit d'où vient le module** : « Module tiré de qc et fs (Robertson) : M = … à … × qc selon les couches, à
  sa borne basse. Les rapports de sondage belges prennent 1,5 à 2,5 × qc ».
- **Le « CSV des couches »** porte les couches vérifiées (sol, Ic, qc, Rf, modules au millième, poids).

### 10.4 · Ce que les suites ont fait SUIVRE

- *suit* — `tests/test_api_web_sol.py` § 4 exigeait que « Remplir le tableau » soit `R.valider_import` : il exige
  maintenant ses REPORTS (mesures, nappe, nom, source), les couches étant celles du § 12 ; § 11 disait qu'un essai à
  frottement « n'a jamais d'avis d'écart » : il en a un.
- *suit* — la photo gelée (`tests/reference_refonte/sol.json`) : parmi ses 21 cas, un seul change (« essai collé » : un
  essai à frottement, dont l'aperçu porte les nouvelles couches) ; sept cas s'ajoutent. Regel accepté avec sa raison,
  écrite dans la photo. Aucun k d'une note existante ne bouge : seul l'import d'un essai à frottement rend d'autres
  couches.
- `R.valider_import` et `R.csv_couches` restent dans le moteur (la parité de l'écran : `tests/test_sol_moteur.py`) ; le
  site ne les appelle plus.

### 10.5 · Ce qui reste ouvert

- **D'où tirer le module d'un essai à frottement.** La corrélation de l'écran (Robertson, recoupée par Schmertmann pour
  les sols grenus) rend, à sa borne BASSE, 3 à 8 fois la pointe sur les essais de test, quand les rapports de sondage
  belges prennent 1,5 à 2,5 : k en sort plusieurs fois plus grand que par M = a · qc. Le site le DIT avec le résultat ; il
  ne tranche pas. *Proposé* : offrir M = a · qc aussi pour ces essais (a choisi d'après la classe de Robertson), en
  option ou par défaut — un choix de modèle, à valider par le bureau.
- **Un trou dans les mesures** au milieu d'un essai : la mesure qui le suit tient toute sa hauteur (la convention de
  l'écran). Rien ne le signale.
- **Le type de la base** d'une couche née d'un essai reste à choisir (§ 10.3).

## 11 · L'assise saisie en COTE (03/12/2026)

L'écran calcule tous les sondages d'une fondation à la MÊME profondeur d'assise D, comptée sous le terrain naturel de
chacun. Sur un terrain qui n'est pas plan, une même profondeur ne tombe pas à la même cote — et une dalle, elle, est à
UNE cote (§ 9.4). Le site garde la profondeur (le défaut, celui de l'écran) et offre l'assise EN COTE : chaque sondage
garde alors la cote de son terrain, et sa profondeur d'assise en découle, D = terrain − assise. Le moteur de l'écran ne
change pas ; ce que le site ajoute est dans `sol/cotes.py` (bibliothèque standard seule) et dans `api_web/sol.py`.

### 11.1 · Le calcul (`sol/cotes.py`)

- `profondeur(terrain, assise)` : terrain − assise, au millimètre ; rien si l'assise est AU-DESSUS du terrain.
- `resultats(f, assises)` : ce que rend `rigidite.resultats_profil`, chaque sondage à SA profondeur. Le calcul d'un
  sondage est celui du moteur (un passage de `resultats_profil` par sondage, seul) ; l'ASSEMBLAGE de l'ensemble —
  sondages écartés ou incalculables, lignes SCIA, enveloppe, profils trop courts, zonage — est refait : une COPIE NOMMÉE
  de la fin de `resultats_profil`, que `tests/test_sol_cotes.py` lie à l'original. À profondeurs égales, le dictionnaire
  est le même clé pour clé, sur seize fondations qui couvrent chaque branche (écarté, incalculable, profil épuisé,
  plafond 6·B, enveloppe unique, en fourchette, partielle, absente, aucun résultat). Le site passe TOUJOURS par lui :
  en profondeur, avec la même profondeur pour tous.
- Le conseil des profils trop courts (« descendre à D + 2,5·B sous le terrain ») prend l'assise la plus profonde des
  sondages concernés.

### 11.2 · La note et l'écran

La fondation du site gagne `cotes` (`api_web/sol.PROPRES`) : `actif`, `assise` (la cote de l'assise), `terrains` (la cote
du terrain de chaque sondage, par son identifiant) et `attente` (celle d'un essai collé qui attend d'être versé). Une
note d'avant se relit en profondeur.

- **La rubrique « Fondation »** : « Assise : sous le terrain | en cote ». En cote, le champ D laisse la place à la cote de
  l'assise, puis, pour chaque sondage, à la cote de son terrain et à ce qui en découle (« assise à 2,05 m sous ce
  terrain »).
- **Le passage en cote ne change rien d'abord** : l'assise est posée à la cote qui GARDE la profondeur saisie sous le
  premier sondage dont le terrain est connu (sinon : terrain 0,00, assise −D) ; un sondage sans terrain reçoit celui du
  premier. Revenir « sous le terrain » rend la profondeur saisie ; les cotes sont gardées.
- **La cote du terrain vient du tableau du laboratoire** quand il la porte (§ 9.1, défaut 18 : profondeur + cote =
  constante) : gardée en attente avec l'essai collé, elle devient celle du sondage quand il est versé — même en
  profondeur, où elle ne sert pas encore. L'aperçu d'un essai en attente est coupé à SA profondeur ; les couches déjà au
  tableau restent calculées avec leur terrain.
- **Chaque sondage à sa profondeur, partout** : la coupe et l'affinage de son essai (§ 9.2, § 10.2), l'avis « ne résument
  plus l'essai », la marque de l'assise dans sa liste de couches, sa fenêtre de calcul, la coupe et la diffusion
  dessinées, k(B).
- **La vue « Sondages » cale les colonnes sur leur cote** : le terrain le plus haut en tête, les autres descendus
  d'autant ; l'axe s'y lit en COTES (des niveaux ronds) ; l'assise y est UN trait, à sa cote ; la nappe (une profondeur
  sous chaque terrain) se repère sur chaque colonne. En profondeur, le dessin d'avant, à l'octet.
- **Un terrain SOUS l'assise** est accepté à la saisie (on tape les cotes l'une après l'autre), mais la note passe « à
  compléter » : la rubrique le dit sur la ligne du sondage, le résultat en tête ; ce sondage est calculé comme une
  fondation posée en surface.
- **Le résultat et ce que reprend le Générateur SAF** disent « assise à la cote 78,50 » au lieu de « à D = », et chaque
  ligne « À encoder dans SCIA » porte la profondeur d'assise de SON sondage (« w = … mm · assise à 2,05 m ») : elle
  change de l'un à l'autre, et son k avec elle. Les deux textes sortent de la même fonction (`_detail_w`).

### 11.3 · Mesuré

`tests/test_api_web_sol.py` § 13 — un MÊME sol en cote (1 MPa au-dessus de 79,00, puis 1,5 MPa de plus par mètre) sous
quatre terrains à 80,72 / 80,55 / 80,90 / 80,52, une dalle de 6,3 × 17,5 m :

| | assise | k bas des quatre sondages | étalement |
|---|---|---|---|
| en profondeur (2,22 m sous chaque terrain) | à 78,50 / 78,33 / 78,68 / 78,30 selon le sondage | 1,27 à 1,50 MN/m³ | 18 % |
| en cote (78,50) | 2,22 / 2,05 / 2,40 / 2,02 m | 1,38 à 1,40 MN/m³ | 1 % |

Et `tests/test_sol_cotes.py` § 4, sur 60 cm de limon mou au-dessus d'un sable : k d'un sondage change de −17 à +17 %.

### 11.4 · Ce que les suites ont fait SUIVRE

- *suit* — `tests/test_api_web_saf.py`, mutation « la page reprise du sol qui ne dit plus les k de son écran » : son
  texte visait, mot pour mot, la ligne de `page_resultats` qui écrit le détail d'un sondage ; elle passe par `_detail_w`,
  et la mutation ne trouvait plus son texte (« texte absent »). Elle vise la nouvelle ligne ; rejouée seule, elle fait
  rougir un contrôle. *Leçon* : avant de réécrire une ligne, chercher dans `tests/` les mutations qui la citent.
- *suit* — la photo gelée : la note de chaque cas gagne la clé `cotes`, et le cadre Données le choix « cotes/mode ».
  Vérifié avant le regel : dans les 28 cas existants, ces deux ajouts mis à part, RIEN ne change — aucun k, aucun
  résultat, aucune vue. Six cas s'ajoutent. Regel accepté avec sa raison, écrite dans la photo.

### 11.5 · Ce qui reste ouvert

- **La nappe** reste une PROFONDEUR, commune, comptée sous le terrain de chaque sondage. En cote, une nappe horizontale
  serait elle aussi à une cote : à faire si le bureau le demande (elle ne joue que sur σ'v0 — la profondeur d'influence).
- **Un terrain sous l'assise** est calculé avec D = 0 et signalé ; l'écarter du résultat serait plus net. *Depuis le
  24/12/2026*, le Générateur SAF le dit aussi (§ 13.2).


## 12 · L'écriture des saisies à l'écran et dans les dessins (lot DH, étape 4 — décision du bureau du 19/12/2026)

Une saisie se relit telle qu'elle est gardée ; un résultat garde sa règle. Le dessin du sol (`api_web/dessin_sol.py`)
avait ses propres formateurs, qui arrondissaient AU PAIR (« f"{x:,.{nd}f}" » : une semelle de 2,005 m s'écrivait « 2 »,
37,5 MPa « 38 ») ; l'écran écrivait les cotes « toujours au centimètre » (« assise à la cote 50,41 » pour 50,405) et
plusieurs saisies avec les décimales d'un résultat (q, E, ν, B, α, les rapports M / qc). La garde
`tests/test_saisies_relues.py` en comptait 34 lieux, tous corrigés à leur source.

- **L'arrondi commun.** `dessin_sol.nombre(x, nd)` est l'écrivain de l'écran (`commun.saisie(x, 0, nd)` : demi vers
  l'extérieur, sans zéros inutiles, milliers à l'espace fine, le signe « − ») ; chaque appel est classé : une SAISIE
  `nombre(x, SAISIE)` (trois décimales au plus : B, L, D, q, E, ν, α, w, t_g…), un RÉSULTAT `nombre(x, nd)` (z
  d'influence, k, q_net, graduations).
- **Une COTE saisie** (l'assise, le terrain d'un sondage) s'écrit au moins au centimètre et telle que saisie au-delà :
  `commun.saisie(x, 2, 3)` (« 78,50 », « 50,405 », « −0,875 ») — à l'écran (`sol._c`) comme dans le dessin
  (`dessin_sol._cote`) ; une cote CALCULÉE garde deux décimales. La case garde « - » (`commun.num`).
- **Le MODULE d'une couche selon sa nature (D9 a).** SAISI (tapé dans sa case) il s'écrit tel que gardé
  (« M = 37,125 MPa ») ; CALCULÉ (M = a × qc d'un essai versé au tableau, Robertson, les gestes « prudent » et
  « organique ») par la règle du dessin (`dessin_sol.module` : entier dès 10 MPa). Le moteur ne garde pas la nature : la
  fondation du site la porte (`modules` : {id du sondage : [saisi ?, …]}), et seulement quand elle diffère de ce que la
  couche dit d'elle-même (saisi sans trace d'un calcul : ni borne haute, ni Ic) — une note qui n'a rien changé reste
  identique ; les dessins la reçoivent (coupe, sondages, bandes de la diffusion). Le tableau des TRANCHES de la fenêtre
  d'un sondage suit la même règle (`sol._M_tranche`, la couche lue à la profondeur de la tranche) : saisi tel que saisi,
  au dixième au moins (« 22,0 », « 37,125 ») ; calculé au dixième comme les autres colonnes calculées (« 3,1 » — un
  premier essai par `commun.nb` l'écrivait « 3,145 », trois décimales pour un résultat : le regel des photos l'a montré).
- **Les limites des couches d'un découpage** (aperçu d'un essai) s'écrivent par `commun.metres` (telles que saisies
  sur le millimètre) ; le tableau qu'il remplit reste au centimètre (sol/qc_seul.lignes_tableau) : une limite égale à
  l'assise arrondie au centimètre est un résultat (justifiée dans la garde), l'assise s'écrit telle que saisie sur
  son repère.
- **La parité avec l'écran Streamlit** (`tests/test_sol_moteur.py`) compare la colonne M des tranches à l'arrondi de
  l'écran d'origine : le site écrit la saisie (« 7,15 »), l'écran l'écrivait au dixième (« 7,2 »).

**Les mots de l'écran (K2.6, même décision).** La rubrique « Reprise de Streamlit » devient « Reprendre un ancien fichier
(raideur_sol.json) » (la fonction reste — *jusqu'au 28/12/2026 : la rubrique et son lecteur sont retirés, migration,
étape 4*) ; l'aide de l'import, le message du plafond de calcul et les légendes des deux
tableaux ne nomment plus l'écran d'origine ni un fichier de la doc. Le « module OEDOMÉTRIQUE » et une couche « sans
module » sont des grandeurs, nommées comme telles par la garde de l'écran (tests/test_reperes_ecrans.py).

**Au téléphone, une valeur se lit sous le titre de SA colonne** (Traitement de l'étape 4, 23/12/2026 — vu sur la capture du
harnais). La charte cache au téléphone la colonne « formule » d'un tableau de calcul (« .vtab th.fo, .vtab td.fo ») ; les
tableaux du sol posaient la classe sur les cases (« Formule », « Sondages », « Domaine », « Nature »), pas sur leur titre :
chaque valeur se lisait sous le titre de sa voisine — « 15,71 » (des MN/m³) sous « k [kN/m³] » dans la fenêtre d'un sondage ;
dans la table des essais de plaque, k pour B sous « k plaque » et q sous « k pour B ». L'en-tête porte désormais la classe de
ses cases (`api_web/sol._vtab`, comme `commun.fenetre_calcul`) ; le PC et la tablette ne changent pas. Gardes : la règle
`tests/outils_gardes/regle_tableau.py`, lue sur les tableaux de calcul de tous les modules par
`tests/test_relations_ecrites.py` (avec son témoin), et la mesure à l'œil du harnais (`colonnes`, chaque fenêtre de calcul, aux
cinq formats du harnais).

## 13 · Second audit du 23/12/2026 : les unités d'un essai, et ce qui met un k en doute

Sept constats confirmés, corrigés le 24/12/2026. Le moteur de l'écran (`sol/base.py`, `sol/theorie.py`, `sol/imports.py`,
`sol/rigidite.py`) ne change pas : ce que le site ajoute est dans `sol/lecture.py` (neuf, bibliothèque standard seule) et
dans `api_web/sol.py`. Une note déjà enregistrée garde ses k au centième ; son niveau et son zonage changent dans les seuls cas
du § 13.2.

### 13.1 · Lire un essai : l'unité, la colonne, la nappe (`sol/lecture.py`)

25. **L'unité écrite était effacée** (GRUE-04). L'analyseur prend toujours la profondeur en m, qc en MPa, fs en kPa : la
    parenthèse d'un titre y est retirée, l'unité de `#COLUMNINFO` lue puis oubliée. Le même essai (qc = 2,0 + 0,1·z MPa,
    semelle 2 × 2 m à D = 1 m, q = 200 kPa) :

    | qc écrit en | k avant [MN/m³] | k maintenant |
    |---|---|---|
    | MPa, MN/m², N/mm² | 1,85 à 2,78 | 1,85 à 2,78 (à la main : 1,83 à 2,74) |
    | kg/cm² | 18,87 à 28,31 | 1,85 à 2,78 |
    | bar | 18,51 à 27,76 | 1,85 à 2,78 |
    | kPa | 1 851 à 2 776 | 1,85 à 2,78 |

    De même fs : un sable (qc 10 MPa, fs 70 kPa) dont fs est écrit en MPa rendait 22,01 à 76,74 au lieu de 18,47 à 41,47.
26. **Une colonne était reconnue au DÉBUT de son titre, dans l'ordre d'une table** (GRUE-17). « Friction ratio (%) » et
    « Wrijvingsgetal (%) » — le rapport de frottement — passaient pour fs : un limon argileux (2 MPa, 3 %) se lisait
    fs = 3 kPa, donc « sable », k = 1,33 à 4,26 au lieu de 2,71 à 4,52 ; un sable très dense, 36,11 à sa borne haute au lieu de
    16,66 ; une tourbe perdait son avis « Sol organique ». « Qt (kN) », l'effort total, écrit avant qc passait pour qc : 3,23
    à 4,85 au lieu de 0,63 à 0,95.
27. **Une nappe mesurée à 0,00 m** (GRUE-10) était prise pour une absence : l'aperçu proposait celle de la fondation
    (3,00 m), k = 8,65 à 14,41 au lieu de 8,40 à 14,00.

**Ce que le site fait maintenant.** L'essai est RÉÉCRIT aux colonnes et aux unités de l'analyseur, qui le lit ensuite comme
avant :

- *Un en-tête se lit MOT PAR MOT* (relecture du 24/12/2026 ; `sol/lecture.titre`). Un mot est un NOM — une seule table, `_NOMS`, en français,
  anglais, néerlandais et allemand : ce qui se lit (profondeur, pointe, frottement et son rapport) et ce qui ne se lit JAMAIS (l'eau u, u2,
  la température, l'inclinaison, un effort total, une cote, un numéro) —, une UNITÉ connue, ou un mot sans valeur (« moyen », « (M2) », la
  section d'un cône). Le premier motif de la table qui se trouve dans le titre nomme la colonne ; l'unité tranche entre fs et son rapport ;
  une colonne en kN n'est jamais qc, « Qt » sans unité non plus : seul, il est refusé (« sans unité peut être un effort »).
- *L'unité* se lit dans le titre (« qc (kg/cm²) », « qc_MPa », « qc (en bar) », « qc [kg.cm⁻², moyenne] »), dans la ligne d'unités sous les
  titres, au-dessus d'eux ou sans eux, ou dans `#COLUMNINFO`. Converties : MPa, MN/m², N/mm², kPa, kN/m², bar, daN/cm², kg/cm²
  (0,0980665 MPa), t/m² ; m, cm, mm, en toutes lettres aussi. L'aperçu puis la source du sondage le disent : « qc en kg/cm², converti en MPa ».
- *Un mot qui a la FORME d'une unité et que le module ne connaît pas est refusé* avec son nom (« unité de qc non reconnue : « psi » »), où
  qu'il soit écrit : un nom d'unité connu ailleurs (tsf, dbar, atm…), « x/y² », « cm² », un multiple (« 10^5 Pa »), deux unités à la fois, et,
  entre parenthèses ou dans une ligne d'unités, tout mot court inconnu. La supposer rendait un k plausible et faux. Exception : fs dans une
  unité inconnue à côté de Rf en %, qui suffit.
- *Un titre que la table ne connaît pas* (un tableau collé seulement) : les colonnes dans l'ordre de l'écran — profondeur (la première qui croît,
  d'abord parmi celles écrites en m, cm ou mm), qc, fs —, et l'aperçu dit lesquelles : « qc : colonne « Opór (MPa) » ». Si la première ne
  fait que numéroter les lignes d'un tableau où une autre croît aussi, il est refusé : ses titres sont à écrire.
- *Un séparateur douteux est refusé* : des colonnes séparées par des espaces (un tableau copié d'un PDF), une virgule qui sépare aussi les décimales
  (l'analyseur lisait « 0,20,2,02 » z = 0, qc = 20). Dans un nombre, un espace ne sépare que des milliers.
- *Aucune unité écrite* : l'aperçu dit ce qui est supposé, « qc pris en MPa, fs en kPa » (fs en MPa dans un GEF, sa norme).
- *Ce qu'un cône ne mesure pas* : la moitié des qc au-dessus de 60 MPa, ou un rapport de frottement médian hors de 0,05 à
  12 % (les bornes que `sol/imports.py` annonçait sans les employer). L'aperçu le dit en rouge, et l'avis reste avec le résultat
  tant que l'essai est gardé (§ 13.2) : une fois l'essai versé au tableau, l'aperçu n'est plus là pour le dire.
- *La nappe à 0,00 m* reste 0,00 m. Le correctif exact du moteur, à porter le jour où `sol/rigidite.py` s'ouvre — `_attente`,
  « `"nappe": float(s.get("nappe_m") or nappe_defaut)` » devient
  « `"nappe": float(nappe_defaut if s.get("nappe_m") is None else s["nappe_m"])` » ; l'aperçu de `modules/rigidite_sol.py` a la
  même écriture (« … or … »).

De la même classe, corrigé avec : une profondeur en cm ; un tableau de laboratoire (profondeur, cote, qc) qui porte AUSSI fs
(il le perdait) ; l'inclinaison du cône ou une colonne « Zone » prises pour qc ou pour la profondeur ; un frottement TOTAL pris
pour fs.

**Vérifié contre la vérité** : les 2 994 tableaux du relecteur, dont on sait ce qu'ils contiennent (quinze titres de profondeur et seize de pointe en
quatre langues, neuf unités, colonnes mélangées, effort total, cote, eau, inclinaison, numéro) : 2 994 lus justes (la première version : 1 606,
dont 40 que l'analyseur lisait juste ; l'analyseur seul : 553). La suite en tire 2 400 autres, avec sept unités inconnues, cinq séparateurs et des
colonnes séparées par des espaces : lus justes, ou refusés pour une raison ; aucun de travers. Et 1 200 fichiers GEF : aucune mesure fausse.

**Un essai collé encore EN ATTENTE dans une note enregistrée** se relit à l'ouverture, une fois (`api_web/sol.LECTURE`) : son texte y est gardé.
Un essai déjà VERSÉ au tableau garde ses k : son titre n'est plus dans la note. **Une note de sol faite avant le 24/12/2026 d'un essai qui n'était
pas en MPa est donc à refaire** — k y est dix fois trop grand en bar ou en kg/cm², mille fois en kPa.

**Ce qui ne bouge pas** : 144 essais aux unités du module (CSV, TXT, GEF, export du site, avec ou sans colonne de cotes) rendent
les mêmes mesures au bit près, la même source et les mêmes avertissements que l'analyseur seul ; un fichier sans titres de
profondeur et de qc reste refusé ; un tableau collé sans titre se lit toujours dans l'ordre profondeur, qc, fs.

### 13.2 · Un k qui n'est pas calculé, et UNE liste des messages graves

28. **Un k qui n'est pas calculé valait 0,00** (GRUE-02). Un sondage qui s'arrête au-dessus de l'assise, ou dont la pression
    nette est nulle, quittait l'« Enveloppe tous sondages » sans être nommé, et son zéro ouvrait chaque zone de la dalle
    (« 0,00–22,64 », « 0,00–77,72 »). La note restait « Consultation ».

Chaque lecteur avait sa liste de ce qui met un k en doute : le niveau de la note, la colonne des résultats, la page que reprend
le Générateur SAF. Il n'y en a plus qu'UNE, `api_web/sol._graves`, que les trois lisent :

| Cause | Avant : la note, le Générateur SAF | Maintenant, partout : « À compléter », « À vérifier », et la phrase |
|---|---|---|
| un sondage s'arrête au-dessus de l'assise | Consultation, Conforme | « k non calculable pour CPT02 : aucune couche sous le niveau d'assise. » |
| sa pression nette est nulle | Consultation, Conforme | « k non calculable pour CPT02 : pression nette nulle (q ≤ poids des terres excavées). » |
| son terrain est SOUS l'assise (GRUE-03) | À compléter, Conforme | « CPT02 : terrain sous l'assise. » |
| ses couches ne résument plus l'essai (écart de plus de 5 %) | Consultation, Conforme | « Les couches de CPT01 ne résument plus l'essai pour cette fondation : k y sort 23 % trop grand. » |
| des mesures qu'un cône ne fait pas (§ 13.1) | Consultation, Conforme | « CPT01 : la moitié des qc dépasse 60 MPa : vérifier l'unité de qc. » |
| une couche sans module sous l'assise | À compléter, À vérifier | inchangé ; « au centre » quand k est calculé à la position lue |
| une couche sans module M, son « module haut » resté | À compléter, À vérifier, mais « 0,00–2,83 » compté comme un k | k non calculé : « — », hors de l'enveloppe et du zonage (relecture) |
| aucune couche avec un module | À compléter, À vérifier | inchangé |
| le profil épuisé avant l'influence | À compléter, À vérifier | inchangé |

Le titre compte les sondages calculés (« Enveloppe des 1 sondages calculés sur 2 ») ; l'enveloppe et chaque zone se lisent sur
eux seuls. Les k calculés sont ceux d'avant.

**ÉCART ASSUMÉ avec l'écran Streamlit** (`tests/test_sol_moteur.py`, 12 lignes de sondage et 38 zones de ses cas) : là où
l'écran écrit 0,00 pour un k qui n'est pas calculé, le site écrit « — », et lit une zone sur les seuls sondages calculés. Un
zéro se lit comme une raideur nulle ; il n'en est pas une. Le même filtre serait à sa place dans `sol/rigidite.resultats_profil`
(et sa copie nommée, `sol/cotes.py`) : à y porter le jour où ce fichier s'ouvre.

Trois choix, écrits ici :

- **Des mesures qu'un cône ne fait pas** mettent la note « À compléter », et pas seulement un avis à l'import : un k dix ou cent
  fois trop grand n'est pas une « Consultation ». Recoller l'essai avec son unité efface l'avis.
- **Un arrêt au plafond 6·B** garde « Consultation » avec sa réserve, comme avant : le calcul est allé aussi loin qu'il va, il
  n'y a rien à compléter.
- **Un essai collé mais pas encore versé au tableau** n'est pas un message grave : le k affiché est celui du tableau, et la carte
  de l'essai en attente est ouverte sous les yeux. Mais « Redécouper l'essai » ne lève pas la réserve du tableau : k n'a pas bougé tant que
  l'essai n'est pas versé (relecture : la réserve tombait au clic, et le Générateur SAF disait « Conforme »).

**La limite d'une couche s'arrondit au centimètre, le demi vers le bas** (`sol/qc_seul.au_cm` ; relecture) : 3,125 m donne 3,13, plus 3,12. Le moteur lit
le sol au milieu de tranches de 5 cm ; l'arrondi au pair faisait passer une tranche entière d'une couche à l'autre, et un essai à peine versé
était dit « ne résume plus l'essai », sans geste pour en sortir. *Effet* : k des essais NEUFS au pas de 5 ou 25 cm (les limites tombent alors sur un
demi-centimètre) sous une petite semelle — 0,8 × 0,8 m à 1,50 m, 12 puis 0,6 MPa à 3 m : 17,79 → 19,74 MN/m³ pour 20,76 mesure par mesure.
Aux pas de 2, 10 et 20 cm, rien ne bouge ; une note enregistrée garde ses couches.

### 13.3 · Ce que reprend le Générateur SAF

`page_resultats` porte, en plus de sa phrase, la semelle en NOMBRES (GRUE-06) : `B` (le petit côté), `L`, `D` (rien en cote quand
elle change d'un sondage à l'autre), `q`, `position` ; rien quand la méthode n'en dit rien. Un k ne vaut que pour sa semelle :
17,60 MN/m³ pour 2 × 2 m, 5,89 pour 8 × 8 m, même sol et même pression. La comparaison avec la dalle est à celui qui le reprend
(`docs/saf/GENERATEUR_SAF.md`). Ses `reserves` sont les phrases du § 13.2.

### 13.4 · Les théories comparées : « semelle carrée »

Les lignes « Élastique — semelle rigide » et « Élastique — souple, centre » gardent le coefficient de forme du CARRÉ, 0,88 et
1,12, quelle que soit la longueur (GRUE-15, défaut 9 du § 5). Au centre d'un rectangle souple, la formule fermée et
l'intégrale de Boussinesq donnent :

| L/B | 1 | 1,5 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| I_s | 1,122 | 1,358 | 1,532 | 1,783 | 2,105 |
| k de la ligne, trop grand de | 0 | 21 % | 37 % | 59 % | 88 % |

La ligne « rigide » suit : environ 1,70 au lieu de 0,88 à L/B = 5 (valeur publiée), k trop grand de 93 %.

Choix : les valeurs restent celles de l'écran ; les deux lignes disent « semelle carrée » dès que L ≠ B, dans la liste, dans la
fenêtre de calcul et dans le dessin. La valeur retenue n'est pas touchée : elle vient du tassement calculé, qui lit L.

### 13.5 · Ce que les suites ont fait SUIVRE

- *suit* — `tests/test_sol_moteur.py` § 11 : l'écart assumé du § 13.2, compté par la suite ; sans k nul, la comparaison avec
  l'écran reste stricte.
- *suit* — la photo gelée (`tests/reference_refonte/sol.json`) : 12 cas sur 34 (deux en cumulent deux raisons). Neuf portent la
  source d'un essai collé sans unité (« … · qc pris en MPa ») ; deux passent de « Consultation » à « À compléter », leurs couches ne
  résumant plus l'essai ; trois écrivent « — » au lieu de 0,00. Aucun k calculé, aucun tassement ne change. Regel accepté avec sa
  raison, écrite dans la photo. La photo du Générateur SAF ne change pas.
- *suit* — la même photo, après la relecture du 24/12/2026 : deux cas. « Redécouper l'essai » garde la réserve et « À compléter » tant que
  l'essai n'est pas versé ; un essai collé en attente porte la version de sa lecture. Aucun k ne change.

### 13.6 · Ce qui reste ouvert

- **Le coefficient de forme** des deux lignes élastiques : l'appliquer (I_s selon L/B) serait un changement de l'écran d'origine,
  à trancher avec lui.
- **Les deux correctifs du moteur** écrits aux § 13.1 (la nappe) et 13.2 (l'enveloppe et le zonage).
- **La nappe d'un GEF** est lue en valeur absolue (« −1,50 » vaut 1,50 m), comme à l'écran d'origine.
- **Le frottement d'un titre anglais, allemand ou néerlandais** (« Sleeve friction », « Mantelreibung », « Plaatselijke wrijving ») se lit
  maintenant : ces essais passent de M = a · qc à la méthode de Robertson, comme « Frottement latéral » (relecture : l'analyseur les lisait déjà
  ainsi quand la profondeur avait un titre inconnu).
- **Un fichier d'essai gardé en attente** par une note d'avant n'a pas son texte : il ne se relit pas, il est à redonner.

## 14 · Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Les bornes d'un champ** (B, L, D, q, ν, couches, imports, méthodes) se disent AVANT le moteur, dans l'écriture du site : « Largeur B :
  au moins 0,2 (saisi : −20,5) » — `sol/rigidite.py` ne change pas ; l'écran relit SES bornes et SES noms (`R.BORNES`, `R.NOMS_CHAMPS`), et
  `tests/test_api_web_sol.py` lie les deux refus champ par champ.
- **Une profondeur déduite de deux cotes, une limite de couche** s'écrivent comme les saisies dont elles se déduisent (`sol._prof`) :
  « assise à 0,875 m sous ce terrain » — « 0,88 m » se lisait à côté de « −0,875 » et de « D = 0,875 m ». La profondeur d'influence et le
  profil sans module, intégrés tranche par tranche, gardent deux décimales.
- **Les messages de `sol/`** qui parlaient de l'ancien écran, d'un outil absent du navigateur ou d'une fonction (« L'écran Streamlit
  s'arrête sur une erreur au même endroit… ») passaient par `api_web/sol._dit`, dans les mots du site. Depuis le retrait de Streamlit
  (27/12/2026), `sol/` écrit lui-même ces mots — le texte affiché est le même, tenu par `tests/test_api_web_sol.py` — et `_dit` ne
  retire plus que la valeur Python d'une lecture ratée.
- **σ'_v0** porte son indice dans les phrases du calcul ; ν = 0,3 partout (« 0,30 » se lisait dans les aides).

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.

## 15 · La note PDF, et les messages d'un profil trop court (31/12/2026)

**La note** (`api_web/note_sol.py`). Une fondation calculée sur un profil : d'abord la planche de sa réponse — le k à
encoder, ce qui le met en doute, la dalle par zones —, puis celle de chaque sondage : la diffusion, la pression, le
tassement, les tranches ; un essai importé montre ses courbes. Les autres méthodes (k = q / w, théories comparées, abaque,
plat en béton) tiennent en une planche. k se CALCULE, il ne se vérifie pas : aucun taux. Preuves :
`tests/test_notes_planches.py`, et les gardes des notes (`docs/TESTS.md`).

**Les messages d'un profil trop court** (`sol_resultat._messages_courts`) — vus en relisant la note : un même sondage
portait deux messages qui disaient presque la même chose, et donnait deux profondeurs, l'une comptée sous l'assise,
l'autre sous le terrain naturel. Il y a désormais un message par cause, et une seule profondeur, comptée depuis le terrain
naturel. Le calcul n'a pas changé.

**Les courbes d'un essai** : un essai SANS frottement ne montre plus un cadre vide à la place de f_s, et les axes portent
leurs indices (q_c, f_s, I_c).

**Le nom d'une couche mince** : un nom à deux mots (« Argile ferme / raide ») qui ne tient pas dans sa bande ne garde que
le premier (« Argile ferme »), à l'écran comme dans la note — il se coupait en « Argile ferme / r… ». Le tableau à côté
porte le nom entier.
