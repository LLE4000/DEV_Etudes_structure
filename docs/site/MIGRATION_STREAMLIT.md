# Sortir de Streamlit : l'inventaire, l'ordre, les décisions, la liste de contrôle

*28/11/2026 — écrit à la suite de l'audit du site (contre-lectures « migration hors de Streamlit » et « simplification du
code »). Chaque chiffre de ce document a été remesuré ce jour sur le dépôt (commit c63eb33 et les corrections du même
lot) : le compteur `outils/taille_du_code.py` (règle de compte 2, `TAILLE_DU_CODE.md`), les témoins du lanceur des tests
(`.temoin_tests/`, dernier passage complet), un relevé des actions des écrans Streamlit (boutons, téléchargements,
envois de fichier) sur leur arbre de syntaxe. Ce qui n'a pu être que relevé par les noms est dit « approché ».*

Ce document est la LISTE OPPOSABLE de la migration : Streamlit s'arrête quand chacune de ses lignes est cochée
« sur le site » ou « abandonnée par une décision datée » (§ 6). Il ne décide rien à la place du propriétaire : les
décisions à prendre sont au § 5.

**(28/12/2026) Le retrait est fait dans ce dépôt : § 8.** Les § 1 à 7 restent tels qu'ils ont été écrits le 28/11/2026.

## 1. Où on en est (mesuré le 28/11/2026)

| | Lignes de code | Avec commentaires | Fichiers |
|---|---:|---:|---:|
| Le site (moteur, note PDF, écran, construction) | 115 478 | 159 610 | 478 |
| **Le code que seul Streamlit charge** (`streamlit_app.py`, 23 fichiers d'écran de `modules/`, 36 écrans des assemblages, 4 morceaux d'interface restés dans `acier/`) | **19 423** | **26 651** | **64** |
| Le code que seuls des tests chargent (l'ancien moteur du choix de profilé, l'aide de parité des doubles cornières) | 564 | 842 | 5 |

- Streamlit a **17 pages et un accueil** (`streamlit_app.py`) ; le site a 20 modules au registre, dont 4 masqués de
  l'accueil (Données béton, Tableau des armatures, Enrobage, Catalogue), et 3 bibliothèques. La clé « predalle » n'est
  plus un module : sa page redirige vers les dalles depuis le lot 2a (13/11/2026).
- **Les générateurs des notes PDF ne sont PAS du Streamlit** : `modules/export_pdf.py`, `export_pdf_dalle.py`,
  `treillis.py`, `acier/**/note.py`, `acier/rapport_projet.py`, `plancher/charges/note.py` sont expédiés au site dans
  `note.zip`. Ils restent ; seul leur emplacement change (§ 3, étape finale).
- **Les modules du site qui n'ont pas d'écran Streamlit** n'ont rien à migrer : fondations de grues, Générateur SAF,
  prix des grues, données béton, les bibliothèques, et le vrai calcul du flambement (la page Streamlit « Flambement » dit
  « Page en construction »).
- **44 défauts non conservatifs** relevés dans les écrans Streamlit (`DEFAUTS_STREAMLIT.md`) y sont TOUS encore ; le
  site n'en reproduit plus qu'une partie, chacune signalée. Laisser Streamlit en service, c'est laisser ces 44 défauts en
  service.
- **La version réellement utilisée par les collègues est inconnue.** Le dépôt partagé, d'où l'application en ligne se
  déploie, n'a pas été poussé depuis le 02/02/2026 (`docs/PUBLICATION.md`). Quatre pages Streamlit sont nées après :
  Prédalle (31/08/2026), Assemblages (21/09/2026), Charges sur plancher (02/11/2026), Soudures (04/11/2026). Les
  collègues ne les ont probablement jamais eues, ni leurs fichiers. Toutes les comparaisons « Streamlit contre site » du
  dépôt portent sur les écrans de `modules/` de ce dépôt (dernière modification : 11/11/2026), pas sur la version en ligne.

## 2. L'inventaire, page par page

Pour chaque page : ce qu'elle fait que le site ne fait pas (« manque »), les écarts voulus, ce qui disparaît avec elle,
et les suites de tests qui la lisent. Statuts proposés : **site** (le site le fait — où), **à porter** (taille),
**à trancher** (une décision du § 5), **abandonné** (décision datée).

Les suites de tests : **E** = suite d'écran seul (elle ne teste que l'écran Streamlit), **A** = elle pilote l'écran par
AppTest ET contrôle du code du site, **L** = elle lit un écran Streamlit comme référence (parité). Le nombre de
contrôles et la durée sont ceux du dernier témoin.

### 2.1 Accueil et navigation — `streamlit_app.py`, `modules/accueil.py`, `navigation.py`, `liaison.py`

- Streamlit : 17 tuiles en 3 familles, logos chargés depuis `raw.githubusercontent.com` (une ressource externe), le
  paramètre `?page=`, le bouton « Accueil ».
- Site : accueil par familles, bibliothèques, projets, équipe, journal, nouvelle note, import `.stab`. **Rien ne manque.**
- Disparaît : 187 lignes de code (277 avec commentaires, 4 fichiers) et `assets/` (10 images).
- Tests : `navigation_accueil` (E, 35), `fumee_pages` (E, 31).

### 2.2 Poutres béton armé — `modules/poutre.py`

- Streamlit : poutres, sections, lits, étriers, épingles, latérales, matériaux, unités d'affichage (« Unité de
  longueur » cm/mm, « Unité d'armature » mm²/cm²), taux d'armature, enregistrer/ouvrir un JSON, réinitialiser, note PDF.
- Site : tout, et plus : il OUVRE les fichiers `poutre_ba.json` de Streamlit (`js/notes.js` → `api_web/poutre_streamlit.py`),
  même générateur de note, transmission vers Taux d'armature, refus des saisies absurdes.
- Manque : les **unités d'affichage** (aucun chiffre n'en dépend) — **à trancher** (Q9) ; écrire au format Streamlit —
  **abandonné** si la décision Q4 garde la seule ouverture.
  *(28/12/2026 : l'ouverture des `poutre_ba.json` est elle aussi retirée — étape 4, § 8.4.)*
- Écarts voulus : S1 gardé (décision du 09/11/2026) ; moment négatif refusé.
- Disparaît : 1 768 lignes (2 734).
- Tests : `poutre_moteur` (A, 131), `poutre_audit` (E, 17 — ses contrôles I-2 et I-4 portent sur la note PDF du site :
  **à reloger** avant de la retirer), `charges_plancher_moteur` (L, 112 : lit l'écran de la poutre).

### 2.3 Dalles et prédalles — `modules/dalle.py`, `modules/predalle.py`

- Streamlit : dalles, bandes, nappes X/Y, barres et treillis, axe, centre de gravité, direction principale, peau,
  unités, champ « Partie » du nom du rapport, JSON, note PDF.
- Site (une page depuis la fusion) : tout ; les nappes sont toujours empilées (S3, S5, DAL5b : A_s,req de +2 à
  +14,8 %, du côté sûr) — **les résultats diffèrent de Streamlit, par décision, dès que les nappes se croisent**.
- Manque : les unités d'affichage (Q9), le champ « Partie » — **à trancher** (le cartouche du site porte nom, chantier,
  indice, date). La reprise des fichiers Streamlit des dalles a été retirée le 13/11/2026 (lot 2a).
- Disparaît : 2 651 lignes (3 818, 2 fichiers). Avec la décision Q12 : les lecteurs des anciens fichiers
  `beton/dalle/fichier.py` et `beton/predalle/fichier.py` (391 lignes, 496), expédiés dans `moteur.zip` mais que plus
  rien n'appelle depuis le site. Au déplacement des générateurs : la copie tenue `modules/treillis.py` (39 lignes, 81) —
  `export_pdf_dalle` lira `beton/treillis.py`.
- Tests : `dalle_moteur` (L, 170), `predalle_moteur` (L, 153), `dalle_bidir` (E, 56 — sa § 3 contrôle la note du site :
  **à reloger**), `predalle` (E, 32 — sa § 4 aussi).

### 2.4 Cornière — `modules/corniere.py`

- Streamlit : le modèle « lame », 41 cornières ou une saisie libre ; ni fichier ni note.
- Site : refait sur le classeur P8 (233 cornières), note PDF. Le modèle lame est **abandonné** (décision du 10/11/2026 :
  longitudinal = transversal). **Rien ne manque.**
- Disparaît : 229 lignes (293). Tests : aucun.

### 2.5 Garde-corps — `modules/garde_corps.py`

- Streamlit : cas, types, fixations, charges, profilés par rôle, « Prendre l'optimal », dessin, enregistrer/ouvrir un
  JSON, note PDF.
- Site : le même moteur, tout est présent (l'optimal compris), note PDF avec sa page de suite.
- Manque : **ouvrir un JSON enregistré par Streamlit** (le site lit le même format d'état, mais n'a pas de commande pour
  un tel fichier) — **à porter seulement si des fichiers existent** (Q4 ; petit). Le format de la version en ligne
  (02/02/2026) n'est pas forcément celui de la version 3.2 du dépôt : à vérifier sur un vrai fichier.
- Disparaît : 767 lignes (918). Tests : `garde_corps_ecran` (E, 66).

### 2.6 Poutre bois — `modules/poutre_bois.py`

- Streamlit : une poutre, sans fichier ni note. Site : refait sur l'EC5, avec note PDF ; les 6 défauts non conservatifs
  de l'écran ne sont pas reproduits. **Rien ne manque.**
- Disparaît : 135 lignes (186). Tests : aucun.

### 2.7 Tableau des armatures — `modules/tableau_armatures.py`

- Streamlit : une image. Site : module masqué et Bibliothèque Béton. **Rien ne manque.**
- **À garder** : `Tableau armature.png` (racine) est la référence que `test_armatures_moteur` lit pixel par pixel, et
  `beton/armatures/tableau.IMAGE` la nomme.
- Disparaît : 10 lignes (15). Tests : `armatures_moteur` (A, 120).

### 2.8 Âge du béton → Maturité — `modules/age_beton.py`

- Streamlit : météo Open-Meteo par le serveur, seuil, optimiser la classe, comparateur, essai, graphique, détail horaire ;
  le bouton PDF est grisé.
- Site : refait ; la météo passe par le navigateur (`js/meteo.js`, détail horaire compris) ; le sélecteur de classe
  marque « la plus petite qui tient ». **Rien ne manque.** (`DEFAUTS_STREAMLIT.md` § 3 est périmé sur la météo.)
- Disparaît : 648 lignes (875). Tests : `age_beton_meteo` (E, 67), `maturite_moteur` (L, 208).

### 2.9 Choix de profilé — `modules/choix_profile.py`

- Site : « Barres acier » (`acier/barre`). **Rien ne manque** (le clic dans les vues est de l'ergonomie). 7 défauts non
  conservatifs de l'écran ne sont pas reproduits.
- Disparaît : 355 lignes (486), et avec la décision Q12 l'ancien moteur `acier/choix_profil` (481 lignes, 719, 4 fichiers)
  et sa suite `test_choix_profil_moteur` (120 contrôles, 985 lignes).
- Tests : `modules/choix_profile.ec3_buckling_chi` est la référence de `flambement_moteur` § 4 (L, 133) ET de
  `api_web_flambement` § 10 (213 contrôles ; son témoin l'omettait jusqu'au 28/11/2026, § 4).

### 2.10 Flambement — `modules/flambement.py`

- Streamlit : « Page en construction ». Site : un vrai module. **Rien ne manque.**
- Disparaît : 5 lignes (6). Tests : les deux suites du § 2.9, qui relisent `choix_profile.ec3_buckling_chi`.

### 2.11 Catalogue des profilés — `modules/tableau_profiles.py`, `acier/profiles/dessin.py`

- Streamlit : recherche, tri, colonnes, bornes, fiche, comparaison jusqu'à 5, PRS calculé (« Calculer et ajouter au
  tableau »), **téléchargement du CSV et de la fiche JSON**, « Garder par défaut » / « Rétablir ».
- Site : module masqué et Bibliothèque Acier ; le CSV et la fiche sont du texte à copier ; pas de préférences communes
  (voulu) ; PRS, comparaison et export restent dans la page masquée (question 13 ouverte).
- Manque : **télécharger** le CSV et la fiche (au lieu de les copier) — **à porter** (petit ; les octets viennent déjà
  d'`acier/profiles/consultation`) ; où vivent PRS, comparaison et export — **à trancher** (Q13).
- Disparaît : 332 lignes (415, 2 fichiers). Tests : `catalogue_moteur` (A, 67, 813 s), `tableau_profiles_ecran`
  (E, 22).

### 2.12 Enrobage — `modules/enrobage.py`

- Site : module masqué et Bibliothèque › Enrobages. **Rien ne manque.** Défauts non conservatifs D1, D2, D6 non
  reproduits, D3 reproduit avec un message.
- Disparaît : 244 lignes (354). Tests : `enrobage_moteur` (A, 105), `api_web_enrobage` (L, 132),
  `api_web_donnees_beton` (L, 129 : lit le texte de l'écran).

### 2.13 Rigidité du sol — `modules/rigidite_sol.py`, `sol_base.py`, `sol_import.py`, `sol_theorie.py`

- Streamlit : import GEF/CSV/TXT **et PDF vectoriel** (PyMuPDF), aperçu, k encadré et zoné, modes 1 à 6, trois CSV,
  JSON, **note PDF** (reportlab et trois figures matplotlib).
- Site : tout, sauf la note PDF et l'import PDF ; il relit `raideur_sol.json` (*jusqu'au 28/12/2026 : étape 4,
  § 8.4*) ; les trois CSV sont là.
  `sol/base.py` et `sol/theorie.py` sont des copies conformes des fichiers de l'écran (à l'en-tête près) ;
  `sol/imports.py` n'est qu'un extrait de `sol_import.py`, sans le PDF.
- Manque : la **note PDF** — **à trancher** (Q5 ; à porter : moyen, une note `ndc_pdf` sur les dessins SVG du site, comme
  la note du bois) ; l'**import d'un PDF d'essai** — **à trancher** (Q6 : porter avec pdf.js empaqueté, gros, ≈ 1 Mo ;
  ou y renoncer, ≈ 450 lignes en moins). Dans les deux cas, le message `sol/imports.PDF_REFUSE` (« … lire le PDF dans
  l'écran Streamlit ») doit changer : il est figé par le gel des calculs (regel motivé).
- Disparaît : 2 456 lignes (3 336, 4 fichiers).
- Tests : `sol_interface` (E, 40), `sol_moteur` (L, 117), `sol_theorie` (L, 86), `sol_import` (L, 50 ; ≈ 17 de ses
  contrôles portent sur le PDF et suivent la décision Q6).

### 2.14 Taux d'armature — `modules/taux_armature.py`

- Site : refait (`beton/taux`), avec un bordereau CSV. **Rien ne manque** (le Ø d'étrier en menu est une restriction
  voulue). 5 défauts non conservatifs non reproduits.
- Disparaît : 1 154 lignes (1 516). Tests : aucun.

### 2.15 Assemblages métalliques (7 configurations) — `modules/assemblages.py`, `acier/projet_ui.py`, `acier/composants/`, 36 écrans d'`acier/assemblages/`

- Streamlit : la page projet (repère, nouveau, dupliquer, variante, **↑ monter / ↓ descendre**, supprimer, **verrou**,
  enregistrer/**ouvrir un projet JSON**, rapport PDF réuni par PyMuPDF) ; pour chaque assemblage : saisie, résultats,
  « Appliquer » le prédimensionnement, **export du texte (.txt)**, Méthode, Validation (« Charger ces données dans
  l'outil ») ; le dessin cliquable **se glisse** (jeu g_h, décalage Δz, tiges) ; doubles cornières : **« Rapport détaillé
  (3 pages) »** (`rapport.generer_pdf`) ; pied de poteau manuel : boulons et grille.
- Site : les 7 configurations, dessin manipulable au clic, solutions VÉRIFIÉES et « À corriger », exemples publiés
  (l'équivalent de « Charger ces données »), note PDF entière réunie sans PyMuPDF, taux masqués, dupliquer, pied de
  poteau manuel (boulon ajouté, grille posée). Onglets Note, Méthode et Validation **abandonnés** le 25/11/2026
  (`docs/assemblages/ASSEMBLAGES_MOTEUR.md`, revue de l'écran) : ce que Méthode portait d'utile est au pied de chaque
  fenêtre de calcul, les bancs de Validation sont rejoués par les suites.
- Manque — **à trancher** chacun (Q7) :
  - ouvrir un projet JSON ou un assemblage seul (`acier/projet.lire_fichier` existe, appelé seulement par Streamlit) —
    sans doute inutile : la page est née après la dernière poussée du dépôt partagé ;
  - l'ordre ↑ ↓ (il fixe celui du rapport) et le verrou (`acier/projet.verrouiller`) ;
  - le GLISSER sur le dessin (`DESSIN_CLIQUABLE_ETUDE.md`, niveau (b) « à trancher » ; 3 à 5 jours selon l'étude) ;
  - le rapport détaillé de 3 pages des doubles cornières (le générateur est déjà dans `note.zip`) ;
  - l'export du texte d'un assemblage (`.txt`, les 7 configurations) — *relevé le 28/11/2026, absent de l'audit* : la
    note PDF le remplace-t-elle ?
- Ouvert aussi : « Projet » et « Date » ne s'impriment jamais dans la note.
- **Préalable** : `acier/registre.py` (dans le paquet du moteur) désigne chaque configuration par le chemin de son écran
  (`module="….interface"`), d'où le site déduit le générateur de sa note (`api_web/note_assemblages.module_note`) et sa
  disponibilité (`Assemblage.disponible`). Retirer les écrans oblige à donner au registre un champ explicite pour le
  générateur : la marque « Vérifié » des assemblages tombe (Q11).
- Disparaît : 7 122 lignes (9 846, 40 fichiers) ; avec Q12, l'aide de parité `doubles_cornieres/parite.py`
  (83 lignes, 123), que onze suites de parité importent.
- Tests : 13 suites d'écran seul (E : `assemblages_interface` 83, `assemblages_kit` 83, `assemblages_note` 49,
  `assemblages_rapport` 29, `doubles_cornieres_poteau_ecran` 98, `pied_poteau_ecran` 78, `plat_ame_ecran` 49,
  `plat_ame_poteau_ecran` 94, `platine_about_ecran` 77, `platine_about_poteau_ecran` 98, `platine_manuelle_ecran` 69,
  `projet_assemblages` 71, `rapport_projet` 33) — dont trois contrôlent du code du site, **à reloger** :
  `assemblages_note` (les 31 cas de référence de la note), `assemblages_rapport` et `rapport_projet` (réunion, signets,
  sommaire) ; trois suites du site pilotent l'écran (A : `api_web_assemblages` 220 / 195 s, `api_web_assemblages_pied`
  132 / 1 414 s, `api_web_assemblages_poteau` 142 / 46 s) ; six le lisent (L : `assemblages_bibliotheques`,
  `assemblages_cloture`, `note_assemblages`, `platine_about_moteur`, `platine_about_poteau_moteur`, `platine_manuelle`).

### 2.16 Charges sur plancher — `modules/charges_plancher.py`

- Streamlit : cas, hourdis, engins, étais, répartiteurs, filières, « Proposer une filière », balayage, glisser-déposer,
  JSON, note PDF.
- Site : même moteur, tout est présent, le JSON de Streamlit relu, note PDF ; le glisser est remplacé par x, y, rotation
  (demandé) et « Balayer » par la vue Balayage.
- Manque : écrire le JSON au format Streamlit — **abandonné** avec Q4 ; la légende du plateau sur la ligne d'appui —
  **à porter** (petit) ou abandonner. Page née le 02/11/2026 : sans doute jamais en ligne chez les collègues.
- Disparaît : 747 lignes (857). Tests : `charges_plancher_ecran` (E, 75), `charges_plancher_parite` (L, 40).

### 2.17 Soudures — `modules/soudures.py`

- Streamlit : C1 à C8, cordons, tronçons, « Prendre la valeur Eurocode » / « Revenir à 100 », JSON, note PDF.
- Site : même moteur, tout est présent, le JSON de Streamlit relu, note PDF. **Rien ne manque.**
- Écart voulu, à garder écrit : une note qui déborde sort dans Streamlit (`generer_note` rend des octets) ; le site la
  REFUSE (2 états sur 56 d'une grille : C6 en quatre tronçons à l'Eurocode). Page née le 04/11/2026.
- Disparaît : 613 lignes (719). Tests : `soudures_ecran` (E, 52), `api_web_soudures` (L, 238).

### 2.18 Ce qui reste de Streamlit dans le code partagé

- **Des fonctions que seul Streamlit appelle** dans des fichiers que le site charge : ≈ 34 définitions, ≈ 595 lignes
  (relevé approché, par les noms). Vérifiées le 28/11/2026 : `benchmark.run_bench` (×7, et `run_bench_manuel`),
  `schemas.cotes_modifiables` (×8), `moteur.solution_label` (×6), `doubles_cornieres.texte.construire_texte`,
  `doubles_cornieres.rapport.generer_pdf`, `plancher/charges/etat.appliquer_changements`,
  `catalogue.retablir_preferences` ne sont appelées que par Streamlit et des tests ; `acier/projet.lire_fichier`,
  `rapport_projet.generer_rapport`, `export_pdf*.generer_rapport_pdf` et `registre.disponibles` sont aussi NOMMÉES par le
  site (docstrings, copies nommées) : **chacune est à vérifier une à une avant retrait**. Elles sont dans des fichiers
  de calcul : leur retrait fait tomber la marque « Vérifié » du module ; il se fait dans l'étape du module.
  *(28/12/2026) Fait, au second temps du retrait. Ce relevé approché est remplacé par un relevé sur l'arbre de
  syntaxe : 171 définitions (2 163 lignes) n'étaient plus atteintes, dont 63 de bancs de validation, gardés ; 123
  définitions sont parties — `mesures/2026-12-28_code_mort_streamlit.md`.*
- **Des textes du site qui citent Streamlit** : 49 chaînes Python hors docstrings dans 16 fichiers expédiés (relevé sur
  l'arbre de syntaxe ; `api_web/sol.py` 10, `enrobage` 5, `catalogue`, `dalle`, `plancher`, `soudures`, `sol/rigidite`
  4 chacun…) et 3 textes JavaScript lus par l'utilisateur. Trois RENVOIENT vers Streamlit et doivent changer quoi
  qu'on décide : `js/commun.js:284` (« … utilisez Streamlit », quand le moteur ne démarre pas), `js/etabli.js:1345`
  (« La note PDF … reste dans Streamlit » — déjà faux pour sept des huit modules sans note : Streamlit n'en a pas pour
  eux), `sol/imports.PDF_REFUSE`. Une partie de ces textes est figée par le gel des calculs (clé « messages ») : les
  changer demande un regel motivé.
- **Six moteurs gardent `REFERENCE = "modules/<écran>.py vN"`** (armatures, dalle, enrobage, poutre, prédalle, sol) :
  à garder comme histoire, datés par une étiquette git sur le dernier commit qui contient les écrans.
- **Les docs** : 51 fichiers `.md` sur 99 citent Streamlit (493 lignes) — à trier en fin de migration (règles à
  réécrire : `MODULES_SITE.md` § 2 et § 5, chapeau de `DEFAUTS_STREAMLIT.md` qui devient une archive, `SUITE_DU_CHANTIER.md`
  § 1 et § 4 Q2, `PUBLICATION.md`, `TESTS.md`).
- **Les maquettes** : `site/maquettes/extraire_donnees.py` (351 lignes) importe l'écran de la poutre : il cassera avec
  le retrait (à archiver avec la décision sur les maquettes).

## 3. L'ordre de la migration, module par module

**Une étape = un module.** Elle se fait en un lot, dans cet ordre : (1) le gel des sorties de son écran Streamlit sur
les cas de ses suites de parité (§ 4) ; (2) ce qui manque porté, ou l'abandon écrit et daté ici ; (3) les contrôles de
code du site que portent ses suites d'écran, relogés dans une suite du site (même cas, même tolérance ; une mutation
qui faisait rougir l'ancienne suite fait rougir la nouvelle) ; (4) ses suites de parité converties sur le gel ;
(5) son écran retiré de `streamlit_app.py` et du dépôt, avec ses suites d'écran ; (6) une mesure
(`outils/taille_du_code.py --enregistrer`), qui doit montrer la baisse annoncée ici. Retirer un écran du dépôt de
développement ne touche pas l'application en ligne : elle se déploie depuis le dépôt partagé (§ 6, point 8).

Les tailles sont les lignes de code que l'étape retire du groupe « Streamlit seul » (avec commentaires entre
parenthèses), mesurées le 28/11/2026.

| Étape | Module | Décisions préalables | Ce qui est à porter | Retire (code) | Suites E retirées / à reloger | Suites à convertir sur le gel |
|---|---|---|---|---:|---|---|
| 0 | (fait le 28/11/2026) le compteur juste, le trou du suivi des tests refermé, cette liste | — | — | 0 | — | — |
| A1 | Tableau des armatures | — | rien | 10 (15) | — | `armatures_moteur` |
| A2 | Flambement | — | rien | 5 (6) | — | (avec A8) |
| A3 | Enrobage | — | rien | 244 (354) | — | `enrobage_moteur`, `api_web_enrobage`, `api_web_donnees_beton` |
| A4 | Poutre bois | — | rien | 135 (186) | — | — |
| A5 | Taux d'armature | — | rien | 1 154 (1 516) | — | — |
| A6 | Cornière | — | rien | 229 (293) | — | — |
| A7 | Maturité | — | rien | 648 (875) | `age_beton_meteo` | `maturite_moteur` |
| A8 | Choix de profilé (+ Flambement χ) | Q12 | rien | 355 (486) ; + 481 (719) de `acier/choix_profil` | — ; `choix_profil_moteur` part avec le code mort | `flambement_moteur` § 4, `api_web_flambement` § 10 |
| B1 | Poutre | Q9 | rien (ou les unités) | 1 768 (2 734) | `poutre_audit` (I-2, I-4 à reloger) | `poutre_moteur`, `charges_plancher_moteur` |
| B2 | Dalles et prédalles | Q9, Q12 | le champ « Partie » ? | 2 651 (3 818) ; + 391 (496) des `fichier.py` | `dalle_bidir` (§ 3), `predalle` (§ 4) à reloger | `dalle_moteur`, `predalle_moteur` |
| B3 | Soudures | — | rien | 613 (719) | `soudures_ecran` | `api_web_soudures` |
| B4 | Charges sur plancher | Q4 | la légende du plateau ? | 747 (857) | `charges_plancher_ecran` | `charges_plancher_parite` |
| B5 | Garde-corps | Q4 | ouvrir un JSON Streamlit, si des fichiers existent | 767 (918) | `garde_corps_ecran` | — |
| B6 | Catalogue | Q13 | télécharger CSV et fiche (petit) | 332 (415) | `tableau_profiles_ecran` | `catalogue_moteur` |
| C1 | Rigidité du sol | Q5, Q6 | la note PDF (moyen) ; l'import PDF (gros) ou son abandon | 2 456 (3 336) | `sol_interface` | `sol_moteur`, `sol_theorie`, `sol_import` |
| C2 | Assemblages | Q7, Q11 | selon Q7 : ordre, verrou, glisser, rapport détaillé, export texte, ouverture d'un projet | 7 122 (9 846) ; + 83 (123) de `parite.py` | 13 suites E (dont `assemblages_note`, `assemblages_rapport`, `rapport_projet` à reloger) | `api_web_assemblages`, `_pied`, `_poteau` et six suites L |
| F | Final : l'accueil, les générateurs déplacés, les outils, les dépendances | Q1, Q3, Q10 | — | 187 (277) ; + 39 (81) de `modules/treillis.py` | `navigation_accueil`, `fumee_pages` | — |

**L'étape finale F** : `modules/export_pdf.py` et `export_pdf_dalle.py` sortent de `modules/` (par exemple vers
`beton/note_pdf/`), `export_pdf_dalle` lit `beton/treillis.py` et la copie `modules/treillis.py` part avec son test de
liaison ; douze fichiers de tests sont à repointer (`note_cas_outils`, `test_export_pdf_ndc`, `test_note_poutre`,
`test_note_dalle`, `test_api_web_fiches`, `test_dalle_moteur`, `test_predalle_moteur`, `test_taille_du_code`…), puis
`note.zip` est reconstruit. Si `api_web/note_poutre.py` ou `note_dalle.py`, dont les imports changent, sont relus par
le parcours de leur module, la marque « Vérifié » de la poutre ou des dalles tombe : `versions_modules` avant et après
le dit (non vérifié à ce jour). Partent aussi : `streamlit_app.py`, `assets/`, les cinq scripts `tools/captures_*.js`
(812 lignes, 977 — ils pilotent l'application Streamlit), la commande `streamlit run` de `.devcontainer/devcontainer.json`,
`streamlit` et `pandas` de `requirements.txt`.

**Ce qui reste** (à ne pas retirer avec Streamlit) : reportlab (la note) ; matplotlib, numpy et scipy (les outils de
validation `tools/validation_*.py`, des scripts des docs, des tests) ; pymupdf (28 suites et un outil le lisent) ;
`Tableau armature.png` ; l'ouverture des anciens `poutre_ba.json` par le site (une fonction du SITE, § 2.2 — *retirée à
l'étape 4, le 28/12/2026*) ; les copies
nommées liées à l'écran par un test, qui deviennent la source unique (leur test de liaison part).
**`requirements.txt` doit alors NOMMER numpy** : 18 fichiers du moteur expédié l'importent (`acier/soudures` ×6,
`acier/profiles/familles` et `geometrie`, le Générateur SAF ×9, `plancher/charges/repartiteurs`) ainsi que 16 suites,
et il n'y arrive aujourd'hui que par streamlit, matplotlib et pymupdf ; **scipy** n'y est pas du tout (2 suites, une aide
de test, 2 outils l'importent).

L'ordre A → B → C va de ce qui n'a rien à porter à ce qui a de vrais manques. Il n'est pas imposé par le code :
chaque étape est indépendante, sauf A2 (Flambement) qui se clôt avec A8, et F qui vient en dernier.

## 4. Les tests : ce qui part, ce qui se convertit

- D'après les témoins, **50 suites lisent un fichier que seul Streamlit charge** (4 441 contrôles, 3 327 s) ; avec
  `test_api_web_flambement` (213 contrôles), que le trou du suivi cachait, **51**. Onze autres ne lisent que l'aide
  de parité `parite.py`.
- **31 suites lancent l'écran Streamlit** par AppTest (2 321 contrôles, 2 939 s, 12 669 lignes de code) : 24 suites
  d'écran seul (1 404 contrôles, 452 s, 8 471 lignes avec commentaires), et 7 suites mixtes (917 contrôles, 2 487 s :
  les trois suites des assemblages du site, `catalogue_moteur`, `armatures_moteur`, `enrobage_moteur`, `poutre_moteur`).
- **Six suites d'écran contrôlent aussi du code que le site expédie** : `dalle_bidir`, `predalle`, `poutre_audit`,
  `assemblages_note`, `assemblages_rapport`, `rapport_projet`. Leurs contrôles sont relogés avant toute suppression.
- **La parité se juge sur un gel** (décision Q8) : pour chaque suite de parité, les sorties de l'écran Streamlit sur les
  MÊMES cas sont écrites une fois (`tests/donnees/streamlit_gel/<module>.json`, avec l'empreinte de l'écran lu et le
  commit), et un comparatif daté est versé : nombre de cas, cas identiques, chaque écart attribué à un défaut nommé.
  Difficulté réelle : les cas sont tirés dans les suites (graines, boucles). Les geler sans toucher aux suites oblige à
  recopier leur génération (une seconde source) ; sinon il faut une option « écrire le gel » dans chaque suite — une
  modification des suites de parité, que la règle garde « telles quelles ». La forme est donc une décision.
- **Le suivi des tests est réparé** (28/11/2026, `docs/TESTS.md`) : un fichier chargé par son chemin
  (`spec_from_file_location`) entre désormais au témoin même quand Python ne relit que son `.pyc`. Cinq suites sur six
  l'omettaient, dont le gel des calculs (`tests/reference_refonte/cas.py`) et `test_api_web_flambement`
  (`modules/choix_profile.py`). Après un `lancer_tests.py --tout` (qui réécrit les anciens témoins), chaque étape peut
  se juger en mode incrémental ; avant, seul `--tout` la jugeait.
- Ce qui disparaît des tests, mesuré : au moins les 24 suites d'écran seul (8 471 lignes) et `test_choix_profil_moteur`
  (985 lignes) ; la part des 27 suites mixtes ou de parité qui pilote l'écran n'est pas mesurée (l'estimation de
  l'audit, ≈ 21 000 lignes en tout, n'est pas prouvée).

## 5. Les décisions à prendre par le propriétaire

Dans cet ordre : la première décide de plusieurs autres.

| # | Question | Ce qu'elle débloque | Proposition |
|---|---|---|---|
| Q0 | **Quelle version les collègues utilisent-ils vraiment ?** L'application en ligne pointe-t-elle sur le dépôt partagé du 02/02/2026 ? Quels fichiers JSON ont-ils enregistrés, de quels modules ? | Q4, Q7 (ouvrir un projet), ce que « comparer à Streamlit » prouve | la demander d'abord |
| Q1 | La date d'arrêt, la durée de transition, comment prévenir les collègues | § 6 | — |
| Q2 | « Corriger aussi Streamlit ? » (`SUITE_DU_CHANTIER.md` § 4 Q2) | — | non : 44 défauts non conservatifs, les corriger revient à refaire le site |
| Q3 | Remplacer la règle « Streamlit d'abord, puis le site suit » (`MODULES_SITE.md` § 5) par « le site seul ; une erreur se corrige avec un test qui documente l'ancien et le nouveau résultat » | toutes les étapes | oui |
| Q4 | Reprendre les anciens fichiers : JSON du garde-corps (le site ne les ouvre pas), écrire au format Streamlit (poutre, plancher) | B1, B4, B5 | ne porter que ce dont un fichier réel existe (Q0) |
| Q5 | Rigidité du sol : faire la note PDF sur le site ? | C1 | à décider ; c'est la dernière note de Streamlit sans équivalent |
| Q6 | Rigidité du sol : importer un PDF d'essai (pdf.js empaqueté, ≈ 1 Mo) ou y renoncer (CSV, GEF) ? | C1 | à décider |
| Q7 | Assemblages : l'ordre ↑ ↓, le verrou, le glisser sur le dessin, le rapport détaillé de 3 pages, l'export du texte, l'ouverture d'un projet JSON — chacun porté ou abandonné par écrit | C2 | à décider un à un |
| Q8 | La parité se juge sur un gel daté de la dernière version Streamlit (et non plus en direct) ; la forme du gel (§ 4) | toutes les conversions | oui, la forme à choisir |
| Q9 | Les unités d'affichage cm/mm et mm²/cm² de la poutre et des dalles : abandonnées ? | B1, B2 | abandonner (aucun chiffre n'en dépend) |
| Q10 | Les textes du site qui citent Streamlit : réécrire, ou garder « l'ancien écran » comme histoire ; le message du moteur qui ne démarre pas (`js/commun.js:284`) n'a plus de secours à proposer | F | les trois renvois réécrits d'abord |
| Q11 | Assemblages : accepter que leur marque « Vérifié » tombe quand le registre cesse de désigner les écrans (ou le faire dans le lot des assemblages, après le retour du second contrôle) | C2 | — |
| Q12 | Le code mort lié : retirer `acier/choix_profil` (l'ancien choix de profilé n'est plus une référence), `beton/dalle/fichier.py` et `beton/predalle/fichier.py` (aucune dalle Streamlit à reprendre), `parite.py` (ses onze suites repassent sur le gel) | A8, B2, C2 | oui, sur confirmation |
| Q13 | Catalogue : PRS, comparaison et export dans la Bibliothèque Acier ou dans l'ancienne page masquée (question 13 ouverte) | B6 | — |

## 6. La liste de contrôle : quand Streamlit peut être arrêté

Streamlit s'arrête en UNE fois, quand tout ceci est coché :

- [ ] 1. Q0 tranchée et écrite (la version en ligne, les fichiers des collègues).
- [ ] 2. Chaque ligne « manque » du § 2 est **sur le site** (le fichier qui le fait est nommé) ou **abandonnée** (la
      décision est datée dans ce document).
- [ ] 3. Le gel des sorties Streamlit et son comparatif daté sont versés, pour chaque suite de parité (Q8).
- [ ] 4. Les contrôles de code du site que portaient les suites d'écran sont relogés : chaque mutation qui faisait
      rougir l'ancienne suite fait rougir la nouvelle.
- [ ] 5. Plus aucune suite n'importe `streamlit` : `python3 lancer_tests.py --tout` au vert dans un environnement
      installé depuis les seuls `requirements.txt`, sans streamlit, avec numpy nommé.
- [ ] 6. Les trois textes qui renvoient vers Streamlit sont réécrits (`js/commun.js:284`, `js/etabli.js:1345`,
      `sol/imports.PDF_REFUSE`), regel du gel motivé ; le harnais du navigateur au vert aux trois formats.
- [ ] 7. La transition décidée par le bureau est passée (Q1) ; le site est privé (Cloudflare Access sur ses deux
      adresses) et démarre sur les tablettes du bureau.
- [ ] 8. **L'application en ligne est ARRÊTÉE AVANT toute synchronisation du dépôt partagé** : une synchronisation
      remplace tout (`push --force`) et redéploie (`docs/PUBLICATION.md`). Faite après le retrait, elle casse
      l'application ; faite avant l'arrêt, elle publie d'un coup quatre pages jamais mises en ligne.
- [ ] 9. Une étiquette git marque le dernier commit qui contient les écrans Streamlit (les constantes `REFERENCE` des
      moteurs la citent).
- [ ] 10. La mesure « Streamlit retiré » est enregistrée (`outils/taille_du_code.py --enregistrer`) : les lignes
      « Streamlit seul » et « seuls des tests » sont à zéro.

## 7. Les lignes qui disparaîtront (mesurées le 28/11/2026)

| Quoi | Lignes de code | Avec commentaires | Fichiers |
|---|---:|---:|---:|
| Le code que seul Streamlit charge (§ 3, étapes A1 à C2 et F) | 19 423 | 26 651 | 64 |
| Le code que seuls des tests chargent (`acier/choix_profil`, `parite.py`) — Q12 | 564 | 842 | 5 |
| Les lecteurs des anciens fichiers des dalles, dans `moteur.zip` (`beton/dalle/fichier.py`, `beton/predalle/fichier.py`) — Q12 | 391 | 496 | 2 |
| La copie tenue du treillis (`modules/treillis.py`), au déplacement des générateurs | 39 | 81 | 1 |
| Les scripts de captures de l'écran Streamlit (`tools/captures_*.js`) | 812 | 977 | 5 |
| **Code applicatif et outils, en tout** | **21 229** | **29 047** | **77** |
| Les fonctions que seul Streamlit appelle dans des fichiers partagés (§ 2.18, relevé approché) | ≈ 595 | — | ≈ 34 définitions |
| `site/maquettes/extraire_donnees.py`, avec la décision sur les maquettes | 351 | 430 | 1 |
| Tests : les 24 suites d'écran seul et `test_choix_profil_moteur` (au moins) | 7 518 | 9 456 | 25 |

Les deux lignes « Streamlit seul » et « seuls des tests » du compteur tombent à zéro ; le groupe « Dalles et prédalles »
du site perd 430 lignes (les deux `fichier.py` et le treillis), le groupe des outils 812. Les tests perdent au moins
7 518 lignes de code ; ce que la conversion des suites de parité retire en plus se mesurera à chaque étape.

## 8. Le retrait (27 et 28/12/2026)

*Décision du propriétaire, les 25 et 26/12/2026 : « on doit faire la migration uniquement sur le site internet […] le
Streamlit, on va l'abandonner » ; « tout reste identique » sur le site ; les clés peuvent être renommées sans lecteur pour
les anciennes notes. C'est l'étape 3 du plan en sept étapes (`SUITE_DU_CHANTIER.md`).*

**Ce qui est fait.** L'application Streamlit est retirée de ce dépôt : 101 fichiers (le lanceur, les 23 écrans de
`modules/`, les 36 écrans des assemblages, l'ancien choix de profilé, 7 morceaux d'interface d'`acier/`, les images, les
scripts de captures, l'extracteur des maquettes, 14 suites d'écran). Le dernier commit qui la contient est
**`a5c3cf62`** (`a5c3cf6270685a2d2f589bca0fcef71a831efbdf`) : tout y reste lisible et exécutable. Ce que le site
calcule, affiche et imprime n'a pas changé — la preuve, les chiffres et la comptabilité des contrôles sont dans la
mesure datée `mesures/2026-12-27_retrait_streamlit.md`. Le retrait s'est fait en deux temps, vérifiés et mis en ligne à
part : d'abord les fichiers, les suites et les textes (en ligne le 28/12/2026, commit `d1b4fad6`) ; ensuite les
définitions que plus rien n'appelait dans les fichiers gardés (§ 2.18) — 123 définitions, 1 779 lignes dans 48
fichiers, le 28/12/2026 : sa mesure datée est `mesures/2026-12-28_code_mort_streamlit.md`.

### 8.1 Les questions du § 5

| # | Réponse | Où |
|---|---|---|
| Q0 | **Pas de réponse formelle.** Hypothèse retenue, d'après `docs/PUBLICATION.md` : l'application des collègues se déploie du dépôt PARTAGÉ, que ce retrait ne touche pas. Si une application Streamlit en ligne pointait sur CE dépôt, elle ne démarrerait plus dès la mise en ligne de cette étape ; son code est au commit `a5c3cf62`. | à confirmer par le propriétaire |
| Q1 | Dans ce dépôt, l'arrêt est décidé (26/12/2026). La transition des collègues — prévenir, arrêter l'application en ligne — reste au bureau. | § 8.2, ligne 8 |
| Q2 | Sans objet : il n'y a plus d'écran Streamlit à corriger. | — |
| Q3 | **Oui** : « le site seul ; une erreur se corrige avec sa raison écrite et un test qui documente l'ancien et le nouveau résultat ». | `MODULES_SITE.md` § 5 |
| Q4 | Rien de neuf n'est porté. Les lecteurs d'anciens fichiers qui existent restent pour l'instant (poutre, rigidité du sol, plancher, soudures) ; ils partent à l'étape 4 — **confirmé par le propriétaire le 28/12/2026** : le site n'ouvrira plus les fichiers enregistrés par l'ancienne application (refaire une note ne le gêne pas, 26/12/2026) ; les notes enregistrées par le SITE continuent de s'ouvrir. Ouvrir un fichier Streamlit du garde-corps : sans objet après cette décision. | § 8.3, § 8.4 |
| Q5, Q6 | Rigidité du sol : ni la note PDF ni l'import d'un PDF d'essai ne sont portés. Le refus d'un PDF dit désormais quoi faire sur le site (importer le GEF ou le CSV, ou recopier les valeurs). | § 8.3 ; `sol/imports.PDF_REFUSE` |
| Q7 | Assemblages : l'ordre, le verrou, le glisser sur le dessin, le rapport détaillé de trois pages, l'export du texte, l'ouverture d'un projet JSON ne sont pas portés. Leurs fonctions, que seul Streamlit appelait, sont parties au second temps du retrait (28/12/2026) ; elles restent au commit `a5c3cf62`. | § 8.3 |
| Q8 | **Oui.** La forme choisie : chaque suite de parité garde ses cas et gèle, cas par cas, l'empreinte de ce que le SITE donnait le jour du retrait, quand la comparaison avec l'écran était verte sur ce cas (`tests/parite_gelee/<suite>.json`, quinze gels, 3 733 empreintes) ; là où l'écran était lui-même la donnée, ce qu'il donnait est relevé tel quel (six fichiers). Pas de `tests/donnees/streamlit_gel/` : geler les sorties de l'écran aurait demandé de garder de quoi les comparer à celles du site, c'est-à-dire la moitié de chaque suite d'écran. La contre-épreuve le vaut : les suites adaptées, rejouées sur le commit `a5c3cf62`, y sont vertes — le gel est bien celui du code d'avant. | `docs/TESTS.md`, « La parité gelée » |
| Q9 | Les unités d'affichage et le champ « Partie » ne sont pas portés. | § 8.3 |
| Q10 | Les trois textes sont réécrits : le moteur qui ne démarre pas ne propose plus de secours, un module sans note PDF le dit sans renvoyer ailleurs, le refus d'un PDF d'essai dit quoi importer. Les autres mentions sont de l'histoire, datée. | la mesure, § F |
| Q11 | **Accepté** : le registre des assemblages désigne le paquet de chaque configuration (`paquet`), plus son écran. Les versions de quatorze modules changent (en-têtes et messages : aucun calcul) ; les marques « Vérifié » posées avant la migration tombent et se reposent à la fin de la migration. Le second temps change la version de neuf modules (des définitions retirées, des commentaires : aucun calcul), dont deux que le premier n'avait pas touchés (flambement, choix de profilé) : seize modules sur vingt ont changé de version depuis le commit `a5c3cf62` ; la maturité du béton, les armatures, la poutre bois et les prix des grues gardent la leur. | la mesure, § H |
| Q12 | `acier/choix_profil` est retiré ; l'aide de parité des doubles cornières vit avec les suites (`tests/parite_double_corniere.py`). Les lecteurs `beton/dalle/fichier.py` et `beton/predalle/fichier.py` RESTENT pour l'instant : plus aucun code du site ne les appelle, mais trois suites (dalle, prédalle, leur note) construisent leurs cas en relisant des fichiers de l'ancien écran. Ils partent à l'étape 4, quand ces cas seront réécrits avec les nouvelles clés. | § 8.4 |
| Q13 | Inchangé : PRS, comparaison et export restent dans la page masquée du catalogue. | § 8.3 |

### 8.2 La liste de contrôle du § 6, ligne par ligne

| # | État au 28/12/2026 |
|---|---|
| 1 | **Non tranchée** (Q0) : l'hypothèse est écrite ci-dessus, le propriétaire en est prévenu dans le compte rendu de l'étape. |
| 2 | **Autrement** : aucune ligne « manque » du § 2 n'a été portée pour le retrait, et aucune n'est abandonnée par une décision une à une. Le propriétaire a décidé de retirer Streamlit sans les attendre ; elles deviennent des chantiers en attente (§ 8.3). |
| 3 | **Fait**, dans la forme du § 8.1 (Q8) : quinze gels, six relevés, la mesure datée, la contre-épreuve sur `a5c3cf62`. |
| 4 | **Fait** : chaque contrôle perdu est compté et classé (la mesure, § G) ; les contrôles de code du site que portaient les suites d'écran sont gardés par nom ou réécrits sur le document du site, et les mutations rejouées contre le gel. |
| 5 | **Fait** : plus aucun fichier n'importe `streamlit` (`tests/test_imports_resolus.py` le tient) ; la batterie est verte dans un environnement installé depuis le seul `requirements.txt`, sans streamlit ni pandas, numpy nommé (la mesure, § I). |
| 6 | **Fait**, sans regel : les trois textes vivent dans la page (JavaScript, HTML), hors du gel des calculs ; le message du sol garde le texte que l'écran affichait déjà. Le navigateur : la mesure, § I. |
| 7 | **Au bureau** : la transition des collègues n'est pas décidée ici. L'accès privé du site (Cloudflare Access) n'a pas été recontrôlé à cette étape : rien n'y touche. |
| 8 | **À TENIR** : l'application en ligne des collègues doit être ARRÊTÉE avant toute synchronisation du dépôt partagé. L'outil de synchronisation refuse désormais de pousser sans la case « application_arretee = oui » ; `docs/PUBLICATION.md` le dit en tête. |
| 9 | **Fait autrement** : pas d'étiquette poussée, le commit `a5c3cf62` est écrit ici, dans la mesure et dans `tests/parite_gelee/__init__.py` (`COMMIT`) — une empreinte de commit ne bouge pas. Pour un nom lisible : `git tag streamlit-dernier a5c3cf62 && git push origin streamlit-dernier`. Les constantes `REFERENCE` des moteurs nomment toujours le fichier d'écran et sa version : elles disent D'OÙ le calcul vient. |
| 10 | **Fait** : `taille_du_code.json`, mesure « Streamlit retiré » — les lignes « Streamlit seul » et « seuls des tests » sont à zéro. |

### 8.3 Ce que Streamlit faisait et que le site ne fait pas : des chantiers en attente

Aucun n'est perdu : le code qui le faisait est au commit `a5c3cf62`.

- **Catalogue des profilés** : télécharger le CSV et la fiche (le site les donne à copier) ; les préférences enregistrées ;
  où vivent PRS, comparaison et export (Q13).
- **Rigidité du sol** : la note PDF ; l'import du PDF d'un rapport d'essai (Q5, Q6).
- **Assemblages** : l'ordre et le verrou, le glisser sur le dessin, le rapport détaillé de trois pages des doubles
  cornières, l'export du texte, les textes « Méthode », l'ouverture d'un ancien projet JSON (Q7).
- **Garde-corps** : ouvrir un fichier enregistré par Streamlit (Q4) — *abandonné le 28/12/2026 : le propriétaire a
  confirmé que le site n'ouvrira plus les fichiers de l'ancienne application (§ 8.1, Q4).*
- **Poutre et dalles** : les unités d'affichage, le champ « Partie » (Q9).
- **Charges sur plancher** : la légende du plateau sur la ligne d'appui.

### 8.4 Ce qui reste de Streamlit dans le dépôt, et quand cela part

- **Le second temps de cette étape est FAIT (28/12/2026)** : les définitions que plus rien n'appelait dans les fichiers
  gardés sont parties — les textes « Méthode », l'export du texte et le rapport détaillé des doubles cornières, le
  modèle de la page projet, les tables du panneau des cotes, les libellés du prédimensionnement de l'écran, l'écriture
  des préférences du catalogue (123 définitions ; `mesures/2026-12-28_code_mort_streamlit.md`). Ce qui sert encore une
  suite, le corpus des notes ou un banc de validation est resté ; son étape est dite ci-dessous.
- **Étape 4** (une bibliothèque par sujet, un nom de clé par grandeur) : les lecteurs d'anciens fichiers Streamlit encore
  ouverts par le site (`api_web/poutre_streamlit.py`, « Reprendre un ancien fichier » de la rigidité du sol — leur
  départ est confirmé par le propriétaire, 28/12/2026 ; ce que la note PDF de la poutre lit du même fichier reste),
  et ceux des dalles et des prédalles (`beton/dalle/fichier.py`, `beton/predalle/fichier.py`), que le site n'appelle
  plus mais par lesquels trois suites construisent encore leurs cas.
  **FAIT le 28/12/2026 (livraison 4-A2)** : ces lecteurs sont retirés, et avec eux l'ouverture d'un fichier JSON de
  l'ancien écran des charges sur plancher et l'import d'un ancien fichier des soudures, relevés en relisant le code ;
  `api_web/poutre_streamlit.py` ne garde que `valeurs` (la note PDF). Le compte et la preuve :
  `mesures/2026-12-28_anciens_fichiers.md`.
- **Étape 5** (les doublons) : les mises en page A4 des notes d'assemblages que le site n'imprime plus, la copie
  `modules/treillis.py`, la seconde copie du calcul de la dalle dans sa note, et l'ancienne entrée des notes des poutres
  et des dalles (`generer_rapport_pdf`) : le site assemble ces notes lui-même, mais le corpus des notes et deux suites
  entrent encore par elle — les deux assembleurs se réunissent à cette étape.
  **FAIT le 29/12/2026, première livraison de l'étape 5** : la mise en page A4 des notes d'assemblages (les neuf
  `note.py` ne gardent que ce que la note A3 lit), la copie `modules/treillis.py`, et l'ancienne mise en page des
  notes des poutres et des dalles, que plus rien n'appelait depuis la planche du kit. Le compte et la preuve :
  `mesures/2026-12-29_notes_retirees_et_copies.md`. **Restent, pour la seconde livraison** : la seconde copie du
  calcul dans les notes des poutres et des dalles (`_compute_section`), et l'ancienne entrée `generer_rapport_pdf`.
  **FAIT le 29/12/2026, seconde livraison** : les notes lisent le calcul du moteur, `modules/export_pdf.py` et
  `modules/export_pdf_dalle.py` sont partis et le dossier `modules/` n'existe plus. Le compte et la preuve :
  `mesures/2026-12-29_notes_sur_le_calcul_du_moteur.md`.
- **Étape 6** (ranger les dossiers) : `modules/` ne contient plus que trois générateurs de notes, à déplacer ; le sort de
  `site/maquettes/` ; les bancs de validation des assemblages (`benchmark.py` des huit configurations et leurs textes
  d'exemple : 66 définitions que seules des suites rejouent encore), à ranger hors des dossiers que le site charge ; le
  fichier `doubles_cornieres/rapport.py`, qui ne porte plus que le peintre des scènes des notes, à renommer.
  *29/12/2026 : `modules/` n'est plus à ranger — ses derniers fichiers sont partis avec l'étape 5.*
  *29/12/2026 : étape 6 faite pour le code — les bancs sont dans `tests/bancs_assemblages/`, le peintre s'appelle
  `acier/assemblages/schemas_peintre.py`, la construction ne lit plus `site/maquettes/` (`MIGRATION_ETAPE_6.md`).*
- **Étape 7** (relire tout le code) : les COMMENTAIRES et les en-têtes qui racontent encore l'écran Streamlit — plus de
  400 lignes dans quelque 130 fichiers de code hors tests (relevé du 28/12/2026). La plupart disent d'où vient un
  calcul : une histoire, qui reste. Une vingtaine parlent au présent d'un écran qui n'existe plus (« l'écran Streamlit
  reste inchangé », une copie « liée à l'original par » une suite retirée : les en-têtes d'`api_web/assemblages*.py`,
  d'`api_web/soudures.py`, de `beton/treillis.py`). Aucun effet sur le calcul ni sur l'écran ; ils se relisent fichier
  par fichier à cette étape, pas par un balayage.
- Les documents gardent leurs mentions de Streamlit comme histoire ; une note datée du 28/12/2026 ouvre ceux qui le
  décrivaient comme vivant. Les études des assemblages (`docs/assemblages/POUTRE_POTEAU.md` et les documents de chaque
  configuration) nomment encore des définitions parties au second temps (`CLE_PAR_COTE`, `cotes_modifiables`,
  `solution_label`) : ce sont des études datées, elles se trient avec les autres documents en fin de migration.
- **L'audit qui suit la migration** : 385 définitions (1 772 lignes) n'étaient déjà plus atteintes AVANT le retrait et
  ne doivent rien à Streamlit — le relevé et sa méthode : `mesures/2026-12-28_code_mort_streamlit.md`, § A et § C.
  Deux points relevés au second temps s'y ajoutent (même mesure, § D, 4 et 5) : le NOM d'un document du corpus des
  notes ne devrait pas dépendre de la liste des fichiers que sa note déclare au navigateur ; et les contrôles du
  démarrage qui lisent une réponse retenue juste après un geste sont à relire — une course y a été prouvée, et corrigée.

