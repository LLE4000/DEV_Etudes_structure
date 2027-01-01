# Module « Prix des grues »

Le prix d'une grue (tour, montage rapide, mobile) pour un chantier, poste par poste, avec la source et l'écusson de chaque
prix ; la base des prix des loueurs ; le prix réel des fondations de grue de nos chantiers. Catégorie « Autres » de
l'accueil. Le cahier des charges (15/11/2026) est hors du dépôt, avec ses fichiers (confidentiels).

## 1. Où est quoi

| Partie | Fichier |
|---|---|
| Moteur (bibliothèque standard seule) | `grues/prix/` : `valeurs`, `base`, `periode`, `ecussons`, `fondations`, `calcul`, `edition`, `dossiers` |
| Échange avec les loueurs (§ 7) | `grues/prix/xlsx.py` (écrire et lire un .xlsx sans openpyxl), `fichier_loueur.py` (préparer), `lecture_loueur.py` (relire), `import_loueur.py` (appliquer, annuler) ; écran `api_web/prix_grues_echange.py` |
| Écran (trois pages en trois colonnes) | `api_web/prix_grues.py` (état, saisies, routage), `prix_grues_calcul.py`, `prix_grues_base.py`, `prix_grues_fondations.py`, `prix_grues_commun.py` (écussons, montants) |
| Rapport PDF (une grue, le projet) | `api_web/prix_grues_rapport.py`, textes `api_web/prix_grues_textes.py` |
| Feuille | `site/web/css/modules/prix_grues.css` |
| Base de TEST | `tests/donnees/prix_grues_base_test.json` |
| Tests | `tests/test_prix_grues_moteur.py`, `tests/test_prix_grues_echange.py`, `tests/test_api_web_prix_grues.py`, `tests/test_audit_prix_grues.py` (les corrections de l'audit du 28/11/2026, § 8), harnais `verifier_site.js` (filtre `prix_grues`) ; fichier rempli de test `tests/donnees/prix_grues_loueur_a_rempli.xlsx` ; carnet d'essai des tests communs `tests/carnets_essai.py` |

## 2. Confidentialité

- **Aucun prix dans le code ni dans le dépôt.** La vraie base (le fichier JSON de départ) n'est jamais versionnée ; elle
  s'importe une fois depuis la page, sur l'appareil.
- La **base de test** du dépôt est FICTIVE (refaite le 28/11/2026) : la structure de la base de départ (mêmes grues, mêmes
  postes, mêmes champs non monétaires), mais chaque montant — prix, forfaits, coefficients et pourcentages des loueurs,
  prix du kWh, tableau des fondations, retours des chantiers, prix forcés des tests — multiplié par son PROPRE facteur
  aléatoire (tiré entre 0,6 et 1,4, indépendant d'une valeur à l'autre) puis arrondi (à l'unité au-delà de 100 €, au
  dixième de 10 à 100, au centième dessous ; un tirage qui retomberait sur la vraie valeur est refait, et une fondation
  « avec démolition » ne coûte jamais moins que « sans ») ; les réglages du bureau gardent la
  valeur du code (l'arrondi des pieux) ; les pieux et poutres « calculés » et les attendus T1 à T4 sont recalculés par le
  moteur sur cette base. Loueurs renommés « Loueur A, B, C », textes libres neutres, chantiers numérotés, aucune
  personne. Le script qui la fabrique et sa graine sont hors du dépôt. **Aucun montant réel n'est écrit dans le dépôt**
  (ni prix, ni total d'un test sur la vraie base). `test_prix_grues_moteur.py` § 7 le contrôle : les noms interdits par
  empreintes ; et la base n'est pas une homothétie de la vraie (aucun rapport commun entre les totaux T1 à T4 et les
  nombres des textes de `docs/`, aucun diviseur qui rendrait ses prix « ronds », l'arrondi des pieux égal au code).
  *(L'ancienne base de test multipliait tous les prix par un même facteur : un total réel écrit ici ou le réglage
  d'arrondi suffisait à le retrouver, et avec lui chaque prix. Elle reste dans l'historique git.)*
- Le site entier est servi avec `X-Robots-Tag: noindex, nofollow` (`site/web/_headers`) : les pages du module aussi.
- Le relevé de la note PDF (`construire.NOTES_RELEVE`) joue le rapport sur une mini-base FICTIVE écrite dans la recette :
  aucun fichier de prix n'entre dans le paquet du site.

## 3. Stockage (décision du propriétaire, 15/11/2026 : « si plus tard on doit ajouter Cloudflare, on le fera »)

- **La base des prix est le CARNET du module** (`CARNET = True`) : l'écran la garde dans ce navigateur
  (`stab.carnets.v1`), la joint à chaque requête et l'enregistre à chaque réponse ; le moteur la reçoit dans
  `etat["carnet"]`, jamais dans la note. Le téléchargement (export JSON, rapport) la reçoit aussi (paramètre `carnet` de
  `telecharger`, `api_web/routeur.py`).
- **Une note = un projet** : ses grues (GT1, GT2…), chacune avec son calcul. Le résumé de la note (accueil) dit le total.
- Limite : la base est **par appareil**. Le stockage partagé entre utilisateurs (Cloudflare) viendra plus tard ; d'ici
  là, « Exporter → Base des prix (JSON) » et « Remplacer la base (JSON) » font passer la base d'un appareil à l'autre.

## 4. Règles de calcul (cahier § 6)

- Mois = mois complets + fraction du mois entamé (fin = le jour où la grue n'est plus louée) ; jours facturés = mois ×
  20 ; semaines = mois × 4 ; jours du grutier = mois × 20, ou le calendrier réel (lundi à vendredi, fériés belges, congés
  du bâtiment des réglages). Logique MA : des jours.
- Grutier (T, R, MS) : min(h ; 8) × jours au taux normal, max(0 ; h − 8) × jours au taux des heures sup.
- MA : heures facturées = max(h ; minimum) — le minimum de la grue pour un jour, 8 h par jour sur plusieurs jours ;
  déplacement × heures ; ballast le samedi × coefficient ; personnel max(h ; 8) × jours × nombre ; contribution
  environnementale = taux × toutes les lignes du loueur, sauf la fondation et les lignes libres.
- Fondation : prix forcé → notre correction → moyenne des retours VALIDÉS → ancien tableau (pieux = dalle × 1,3 arrondi au
  multiple de 500 €, réglages) → manquant.
- Un prix inconnu n'est JAMAIS 0 € : la ligne retenue est « manquante » (rouge), le calcul « INCOMPLET ».
- Une DURÉE nulle (dates vides, fin avant le début, 0 mois, 0 jour) non plus : la « Période de location » est manquante,
  le calcul « INCOMPLET – période à saisir » (sinon les forfaits seuls donnaient un total plausible, sans location).
  À l'écran, une fin tapée avant le début est refusée ; un début tapé après la fin est gardé (on décale une période),
  et le calcul le dit. Des dates restées dans la saisie en mode « Mois » ou « Jours » ne comptent pas.
- Une valeur saisie (case de la base, fondation, valeur non lue) ne peut pas être négative ; un nombre négatif dans le
  fichier d'un loueur devient une valeur « non lue », à saisir à la main.
- Codes des lignes : ceux des tests (LOC, ELEC, FOND, MONT, DEMONT, POIDS, TEL, TELV, CAB, AI, CHROUL, TLS, DEPL, BAL,
  CARB) et les codes des postes de la base. Les montages d'accessoires suivent leur location (`calcul.SUIT`).

## 5. Ce qui est fait (lot du 15/11/2026)

- Moteur complet pour les quatre logiques ; T1 à T4 retrouvés à l'euro près sur la vraie base (hors du dépôt, ses totaux
  aussi) ; § 13.5.4 (l'ancien retour validé : T1 au prix attendu) ; écussons des dossiers au 14/11/2026 (§ 13.2.4 : les
  trois loueurs et l'électricité « Pas à jour »).
- Page Calcul : entrées, détail groupé (choix Auto/Oui/Non, quantité, prix forcé tapé dans la case avec sa justification,
  lignes libres, postes non retenus repliés), résultat (total, INCOMPLET, écusson et raison, matériel/main-d'œuvre,
  manquants, points d'attention, « Prendre la variante »), fenêtre de chaque prix (source, année, « Corriger dans la
  base », « Voir les chantiers »).
- Page Base des prix : loueurs (écusson, % à jour, manquants), catalogues et accessoires corrigeables dans la case,
  questions, réglages, historique ; la case choisie (revenir au prix du loueur, marquer à vérifier, motif).
- Page Fondations : grille (sans / avec démolition), détail d'une case (bande min–max, chantiers, valider, écarter,
  corriger, revenir au calcul automatique).
- Rapport PDF d'une grue et du projet ; présentation « ? » ; liste « À faire ». *(Révision du 31/12/2026)* le total se lit
  sur la première page : l'encadré « Ce qui est calculé » est passé au pied, en petit, sur deux colonnes ; les prix
  forcés et les points d'attention se rangent côte à côte quand ils sont courts ; l'unité et la source d'une ligne ne
  touchent plus le nombre qui les précède. Le rapport d'une grue courante passe de deux pages à une.

## 6. L'échange annuel avec les loueurs (§ 7, lot du 15/11/2026)

- *(01/01/2027)* Les deux rapports commencent par la page de garde des notes du site : le projet, la date, l'indice, puis une
  ligne par grue avec l'état de ses prix et sa page (et « Synthèse du projet » pour le rapport du projet). Un titre de bloc
  (« Hypothèses », « Détail du prix »…) est plus près de ce qu'il annonce que du bloc du dessus : 19 pt et 12 pt, au lieu
  de 14 et 16 ; aucun des 17 rapports d'essai ne gagne une page.
- **Préparer** (dossier du loueur, page « Base des prix ») : l'année (l'année suivante à partir du mois du rappel annuel —
  le réglage « Rappel annuel des loueurs », novembre par défaut, le même que la liste « À faire »), « Demandé
  par », « Retour souhaité avant le » → `DEMANDE_PRIX_{ANNÉE}_{LOUEUR}.xlsx`. Le CONTENU est celui des modèles du cahier :
  sur la vraie base (hors du dépôt), les trois fichiers 2027 sont identiques aux modèles, feuille par feuille, case par
  case (valeurs, identifiants, clés, cases cachées, fusions, validations, verrous, volets) ; la mise en forme est refaite
  aux couleurs du site (§ 11.5). La valeur envoyée est celle du LOUEUR (jamais notre correction) ; nos remarques ne partent
  jamais ; les grues retirées non plus ; les questions « traitées » non plus.
- **Écrire le mail** : un lien `mailto:` (objet et texte du cahier ; le fichier se joint à la main). **Le fichier est
  parti** : le dossier passe en « Demande envoyée » jusqu'à l'import de la réponse.
- **Importer le fichier reçu** : relu par identifiant et clé (jamais par position) ; sur la vraie base, le fichier rempli
  du cahier donne exactement `lecture_attendue.json` ; l'aller-retour à vide 0 changement (186 / 109 / 0 prix confirmés).
  La page de **contrôle** (gauche : le fichier et les filtres ; centre : objet, champ, avant, après, écart, « appliquer » ;
  droite : compteurs, avertissements, « Appliquer », « Abandonner ») ; écart > seuil ou baisse surligné ; cases vidées
  décochées ; valeurs non lues à saisir ; autres prestations décochées (« créer un poste »).
- **Appliquer** : l'année, la période et la source « Fichier {loueur} {année} reçu le … » ; les prix confirmés datés si
  le loueur dit qu'ils restent valables ; une correction de notre part reste, la valeur du loueur passe dessous (« à
  revoir ») ; une nouvelle grue au numéro suivant ; réponses aux questions, remarques au dossier (« Traité ») ; tout dans
  l'historique ; un même fichier ne s'importe pas deux fois. **Annuler le dernier import** remet chaque objet touché —
  et il est REFUSÉ, avec un message, si l'un de ces objets a été modifié depuis l'import (une correction, « à vérifier »,
  une grue retirée) : on défait d'abord la modification. Un classeur reçu de plus de 30 Mo une fois décompressé est
  refusé avant d'être lu.
- **Limites** : le fichier reçu n'est pas gardé (seuls son nom et son empreinte le sont) — il le sera avec le stockage
  partagé ; la « version courte » (§ 12 : seulement les prix manquants et les questions) attend la décision du
  propriétaire ; deux écrivains .xlsx coexistent (`saf/classeur.py`, valeurs et tableaux du SAF ; `grues/prix/xlsx.py`,
  mise en forme et lecture) — à fondre (docs/site/AMELIORATIONS_PAR_MODULE.md).

## 7. Ce qui reste (à faire dans l'ordre)

1. Demande au chantier (fichier Excel réalisation et démolition ; import ; saisie à la main) ; prix figés d'un calcul
   enregistré.
2. Convertisseurs (liste Excel du loueur A ; PDF du loueur B : pas de lecteur de PDF dans le navigateur aujourd'hui →
   saisie guidée d'abord).
3. Stockage partagé (Cloudflare), quand le propriétaire le décidera.

## 8. Audit du 28/11/2026 — les corrections

Un audit indépendant, chaque constat revu par un vérificateur adverse, puis rejoué ici sur le code avant correction. Une
section par identifiant dans `tests/test_audit_prix_grues.py` : chaque contrôle écrit l'ancien et le nouveau résultat sur
un cas chiffré de la base de test (prix fictifs) ; chaque correction a sa mutation (la correction retirée sur une copie
du code, la section rougit). Joué sur le code d'avant, le fichier rougit 57 fois sur 66. Les défauts non conservatifs
d'abord.

**Non conservatifs**

- **PG-02 — une durée nulle rendait un total « complet ».** Dates vides, fin avant le début, 0 mois ou 0 jour : les lignes
  au temps valaient 0 €, les forfaits restaient, le calcul se disait complet. Sur T1 sans dates, le total ne gardait que
  22 % de celui de T1 (montage, démontage, fondation…), sans aucune alerte ; T4 à 0 jour, de même. Désormais la
  « Période de location » est un manquant (`calcul.MANQUANT_PERIODE` : complet faux, écusson Manquant, raison « période à
  saisir »), un point d'attention le dit, l'écran (`INCOMPLET – période à saisir`, le lien « → Saisir » vers la barre de
  la période), le résumé de l'accueil (« · incomplet ») et les deux rapports le reprennent de la même phrase
  (`calcul.raison_manquants`). À l'écran, une fin tapée avant le début est refusée (la fin d'avant reste) ; un début
  tapé après la fin est gardé, avec un message. Une note relue avec des jours négatifs ne retranche plus rien (T1 à
  −40 jours : 7 lignes à total négatif avant ; bornés à 0 maintenant).
- **PG-03 — un prix négatif faisait baisser le total.** « -50 » dans une case de la base (Location à −1 000 € sur un
  mois), « -1000 » sur une fondation, −50 dans le fichier d'un loueur (un changement coché par défaut) : acceptés sans
  alerte. Désormais `edition.lire_valeur` refuse un nombre négatif (« un prix ne peut pas être négatif » : cases de la
  base, fondations, valeurs non lues saisies) et `lecture_loueur.lire_prix` le classe en valeur NON LUE, à saisir à la
  main. *(Une base JSON importée qui porterait elle-même un prix négatif n'est pas contrôlée : chemin hors du constat.
  La validation Excel du fichier envoyé, `fichier_loueur`, reste celle des modèles du cahier.)*

**Les autres (mineurs, puis cosmétiques)**

- **PG-04** — des dates restées dans la saisie en mode « Mois » ou « Jours » s'affichaient (« 01/09/25 → 01/05/26 · 3 mois »)
  et appelaient l'alerte d'indexation : `periode.periode` ne rend les dates qu'en mode « dates ».
- **PG-05** — « Annuler le dernier import » effaçait une correction faite APRÈS l'import sur un objet qu'il avait touché
  (25 grues dans l'instantané du fichier rempli de test). L'import garde l'empreinte de chaque objet tel qu'il le laisse
  (`import_loueur.empreinte_objet`, valeurs vides ôtées) ; l'annulation est refusée, avec la liste, si l'un d'eux a changé.
- **PG-06** — une correction de fondation pesait toujours « À jour » dans l'écusson du calcul ; elle compte maintenant selon
  son année, comme une correction de prix de grue (2023 : « Pas à jour »).
- **PG-07** — la main-d'œuvre d'un retour de chantier prenait le taux d'une AUTRE année quand le sien manquait (retour 2024,
  taux 2026 seul : 2 880 € de main-d'œuvre, puis actualisés une seconde fois). Seul le taux de l'année compte ; sinon
  « main-d'œuvre non chiffrée », comme la règle le disait. Défaut latent : aucun retour de chantier n'est encore importé.
- **PG-08** — la carte d'un retour affichait le coût BRUT à côté d'une moyenne et d'un maximum ACTUALISÉS ; elle dit
  maintenant « Coût … · actualisé … » (2024 à 3 %/an : × 1,0609).
- **PG-09** — « Seuil d'écart à l'import » réglé à 0 devenait 15 (une hausse de 5 % n'était pas surlignée ; elle l'est) ;
  « Relance d'une demande », lu nulle part, n'est plus montré ; « Demandes en cours » et « À relancer », écrits « 0 » en
  dur, deviennent « Demandes au chantier : bientôt » (§ 7.1).
- **PG-10** — un texte illisible dans un réglage par année (« abc » pour le kWh 2026) EFFAÇAIT la valeur en répondant
  « Réglage enregistré » : il est refusé, seul un champ vide efface. Des congés inversés, ou un morceau sans « → »,
  étaient gardés puis ignorés : refusés, le morceau fautif nommé.
- **PG-11** — corriger le parc (disponibles) dans la Base des prix n'avait aucun effet : l'alerte « 0 grue disponible » et
  la ligne « Parc » lisent maintenant la valeur corrigée ; la case écrit « 0 » (et non « compris ») ; le message dit
  « Parc corrigé ».
- **PG-12** — une ligne libre se classait en main-d'œuvre dans le moteur, mais l'écran n'avait aucune case : la case « MO »
  de la ligne (même composant aux trois formats).
- **PG-13** — l'encadré « Ce qui est calculé » imprimait « Jours facturés = mois × 20 » pour la logique MA (comptée en jours)
  et figeait « × 20 » et « 8 h » : il suit la logique et les réglages (jours par mois, heures normales), à l'écran, dans
  l'aide du champ du grutier et dans le rapport.
- **PG-14** — la présentation « ? » annonçait l'envoi d'un fichier aux chantiers : « (bientôt) », tant que § 7.1 n'est pas fait.
- **PG-15** — un calcul aux prix tous forcés disait « 0 prix à vérifier » : « tous les prix retenus sont forcés ».
- **PG-16** — le rapport du projet comptait les grues sans modèle dans son titre (« 3 grues » quand l'accueil en dit 2) ;
  sa colonne Période coupait la durée (« · 8 … ») ; « Total » et « Écusson » se touchaient (3 pt) : titre sur les grues
  calculées, Période de 140 pt, 11 pt entre les deux en-têtes (mesurés dans le PDF).
- **PG-17** — les montants à décimales s'écrivaient « 3 753,6 € » à côté de « 382,08 € » : deux décimales quand il y en a
  (un montant rond reste « 12 € ») ; la colonne Qté du rapport passe de 40 à 60 pt (« 1 300 kWh/mois » en fait 55,5).
- **PG-18** — l'infobulle de la grue ouverte montrait « (&gt; 39m HSC) » : le texte n'est plus échappé deux fois.
- **PG-19** — « abc » dans la HSC ou le prix d'une ligne libre disait « laisser le champ vide pour la valeur automatique »
  (il n'y en a pas) ; une année illisible dans un chemin de réglage montrait le message Python ; 2,7 butées ou 2,9
  télescopages devenaient 2 sans le dire : messages justes, nombres entiers exigés.
- **PG-20** — une base JSON sans identifiant de grue, sans code de poste, à identifiants doublés ou aux réglages non
  numériques passait l'import, puis chaque page échouait (« KeyError : 'id' ») : `base.verifier` la refuse, l'élément
  fautif nommé.
- **PG-24** — « À faire » annonçait le fichier de l'année suivante dès le mois du rappel (réglable), le bouton ne passait à
  l'année suivante qu'en novembre : `fichier_loueur.annee_par_defaut` lit le même réglage.
- **PG-26** — vérifié sur la base refaite (PG-01) : les coefficients et le pourcentage du Loueur B y sont tirés comme les
  prix (chacun diffère de plus de 1 % de l'ancienne base, qui les gardait tels quels ; aucune valeur écrite ici), et le
  contrôle § 7 (b) de `test_prix_grues_moteur.py` les compte parmi ses montants. Rien à corriger.
- **PG-27** — le lecteur de classeur ne bornait que la taille COMPRESSÉE (2 Mo) : une archive de 40 ko qui fait 40 Mo une
  fois lue est refusée avant lecture (30 Mo et 500 parties au plus, `xlsx.DECOMPRESSE_MAX`).

Le moteur embarqué (`site/web/moteur/moteur.zip`) est à reconstruire : `grues/prix/` y est expédié. La photo de référence
`tests/reference_refonte/prix_grues.json` est regelée (le 28/11/2026) pour cinq de ces corrections, et pour elles
seules : la grue sans durée du cas « prix forcé illisible » devient INCOMPLÈTE, « période à saisir » (PG-02) ; les
compteurs de la page Fondations deviennent « Demandes au chantier : bientôt » (PG-09) ; l'encadré MA perd la ligne des
mois (PG-13) ; la présentation dit « bientôt » (PG-14) ; les montants à centimes ont deux décimales, « 102,40 » et non
« 102,4 » (PG-17). La garde du regel les classe en changements d'écran ; aucun autre écart. Le harnais du navigateur
(`verifier_site.js`) n'a aucune attente à changer : il ne lit ni ces textes ni ces compteurs.

## 9. Audit du 28/11/2026 — choix à trancher par le bureau

Ces constats ne se codent pas : ils demandent une règle du bureau. Effets mesurés sur la base de test (prix fictifs).

- **PG-21 — l'unité tapée est ignorée, et la virgule et le point ne se lisent pas pareil.** « 150 €/j » et « 150/h » se
  lisent 150 dans une case en €/J, quelle que soit l'unité tapée ; « 1.234 » vaut 1 234 (milliers à la belge) mais
  « 1,234 » vaut 1,234. Un « 1,234 » écrit à l'anglaise dans le fichier d'un loueur devient mille fois plus petit (la
  page de contrôle surligne la baisse). *À décider :* refuser un suffixe d'unité différent de celui de la case ;
  montrer la valeur lue dans le message de confirmation ; garder la règle des séparateurs.
- **PG-22 — le minimum MA de 8 h par jour sur plusieurs jours suit le réglage « Heures normales ».** Le paramètre
  `heures_facturees_jour_ma` de la base n'est lu nulle part : régler « Heures normales » (seuil des heures sup. du
  grutier) à 9 relève aussi le minimum facturé du loueur MA à 9 h/j. Sur T4 : la location passe de 8 à 9 h/j, +1 310 €,
  le total +8,1 % (sens conservatif). *À décider :* un réglage par loueur MA (le paramètre de la base, 8 h par défaut),
  séparé du seuil des heures sup.
- **PG-23 — le choix « Auto » d'une grue R ne retrouve pas T2 du cahier.** En Auto, une grue à montage rapide se conduit à
  la télécommande ; le cahier T2 retient la cabine ET la télécommande (combinaison que le moteur signale lui-même comme
  incohérente). T2 en Auto = 0,964 × l'attendu (la cabine en moins) ; T1, T3 et T4 en Auto = l'attendu à l'euro. Les
  tests d'acceptation forcent chaque ligne : aucun total ne fige les règles Auto. *À décider :* corriger le cahier
  (télécommande seule) ou « cabine si elle est comprise » ; puis ajouter « T1 à T4 en Auto = attendu ».
- **PG-25 — pendant le contrôle d'un import, le fichier du loueur voyage dans la NOTE** (`etat["imp"]`, voulu par
  `prix_grues_echange`) : le fichier rempli de test (36 ko) y fait 48 708 caractères, identique octet pour octet. Une
  note exportée ou partagée à ce moment emporte tous les prix du loueur, contrairement à la règle « la base n'est jamais
  dans la note ». *À décider :* garder le fichier en cours de contrôle à côté de la base (le carnet) ou en mémoire de
  l'onglet, la note ne gardant que son nom, son empreinte, les cases cochées et les saisies.

Constats incertains : aucun. Constats écartés : aucun.

## 10. L'écriture des nombres (lot DH, étape 4 — décision du bureau du 19/12/2026)

Une saisie se relit telle qu'elle est gardée ; un résultat garde sa règle. Le module avait trois formateurs PRIVÉS
(`prix_grues_commun.nombre`, `calcul._fr`, `prix_grues_textes._nombre`) et trois `round()` : ils arrondissaient AU PAIR
(« 12,2 m » pour une voie de 12,25 m, « 8,12 h » pour 8,125 h/j, « 521,62 € » pour 521,625 €) et écrivaient des
saisies avec les décimales d'un résultat (« 160,12 j » pour 160,125 jours saisis).

- **L'arrondi est délégué, la mise en forme gardée.** `prix_grues_commun.nombre(x, nd)` (l'écran) est
  `commun.saisie(x, 0, nd)` ; `calcul._fr(x, nd)` (le moteur) est `acier.ecriture.saisie(x, 0, nd)` : demi vers
  l'extérieur, sans décimales inutiles, les milliers à l'espace fine, le signe « − ». Ce sont deux copies NOMMÉES, liées
  valeur par valeur par `tests/test_audit_prix_grues.py` (section « K5.3d »), qui refuse aussi tout arrondi propre au
  module (une f-string « :.Nf » ou « :g », un `round()`, lus dans l'arbre du code ; les coordonnées des dessins exclues).
- **Chaque appel est classé.** Une SAISIE, ou une valeur qui la retient (min(h ; heures normales), max(h ; minimum), une
  donnée de la base, un réglage, un prix saisi) : `nombre(x, SAISIE)` / `_fr(x, SAISIE)`, trois décimales au plus (le
  prix du kWh : quatre, comme son champ). Une DURÉE ou une QUANTITÉ — saisie dans un mode, calculée dans un autre : les
  mois saisis ou comptés entre deux dates, la quantité facturée d'une ligne — : `quantite(x, nd)`, telle que saisie
  quand elle tombe sur le millième (la saisie, ou ce qui s'en déduit exactement), à `nd` décimales sinon ; le moteur
  NOMME la règle (`calcul.decimales_quantite`), comme `commun.metres` pour les longueurs du choix de profilé. Un
  RÉSULTAT (un montant, une assiette, une constante du loueur) : `nombre(x, nd)`. La VALEUR d'une case de saisie du
  tableau : la valeur gardée (`commun.DECIMALES_CHAMP`), comme `commun.num`.
- **La HSC** s'écrit telle que saisie dans la phrase de sa variante (« HSC 38,996 m ≤ 39 m ») ; si cette écriture se
  lisait comme la limite (38,9996), la décimale qui les départage (`acier.formats.f_ecart`) : jamais « 39 m ≤ 39 m ».
- **Mesuré** sur les cas de référence et dix variantes (écran, note, rapport du projet) : les cas de référence ne
  changent pas ; 98 lignes sur 9 986 changent, toutes des saisies relues (voie, heures, mois et jours saisis,
  télescopage, déplacement, prix du kWh) ou des montants au demi-centime. La garde `tests/test_saisies_relues.py` sonde
  désormais dix champs du module (trois départs de plus : mois saisis avec un télescopage et le prix du kWh du chantier,
  jours saisis, grue mobile grutier compris) : 0 faute.

**Les mots de l'écran (K2.6, même décision).** « Présentation de l'outil » → « Présentation » (le bouton « ? » et sa
fenêtre) ; le menu des pages s'annonce « Pages ». Garde : tests/test_reperes_ecrans.py.

## 11. Rien ne sort de sa boîte (lot DH, étape 5, 23/12/2026)

La règle est celle de tout le site (`docs/site/CHARTE_ERGONOMIE.md`, § 4). Ce qu'elle change ici :

- **La base des prix** : le nom d'une grue se replie (220 px, 108 px au téléphone), son écusson à gauche, « retirer » à droite ;
  il prenait 294 px, et un nom long laissait son écusson seul au-dessus de lui. L'intitulé d'une colonne de prix se replie sur la
  largeur de ses champs ; « non disponible » se lit entier dans sa case. Au téléphone, l'écusson d'un prix passe au-dessus de son
  champ : entre le nom et la dernière colonne, qui restent en place pendant qu'on défile, la plus large des colonnes tient entière.
- **La grille des fondations** ne défile plus : le nom prend la place qui reste (à 210 px, « Dalle sur sol » et « Poutres » ne se
  voyaient pas au téléphone).
- **Les segments** (« Standard · Pied d'ancrage · Roulant · Hors standard », « Auto · Cabine · Télécom. ») passent sur leur propre
  ligne quand ils ne tiennent pas à côté de leur libellé : ils se superposaient dans 118 px, sous 1 360 px de large.
- **« À faire »** et le bouton « ? » sont sur une seule ligne ; le prix et ses lignes ont la marge des autres modules (14 px).

## 12. Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- Les refus et les messages répètent la saisie telle que tapée ; les textes ne nomment plus de module.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.
