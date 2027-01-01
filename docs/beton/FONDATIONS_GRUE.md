# Fondations de grues — le module

Le module « Fondations de grues » du site (famille Béton, adresse `fondations-grues`) reprend les quatre classeurs du
bureau « Fondation grue tour sur pieux ». Ce document dit ce qu'il fait, comment il est construit, ce qui prouve qu'il
calcule comme les classeurs, ce qu'il ne couvre pas, et les améliorations à l'étude (§ 9). L'étude qui l'a précédé — la lecture des quatre classeurs,
feuille par feuille, les écarts relevés et la correspondance cellule par cellule — est dans
[`FONDATIONS_GRUE_ETUDE.md`](FONDATIONS_GRUE_ETUDE.md).

## 1. La règle : le classeur, à la lettre

Les classeurs ont été validés par le bureau. Le module n'en change rien : mêmes formules, mêmes hypothèses, mêmes
unités, mêmes arrondis, mêmes résultats intermédiaires. Rien n'est repris du module « Poutres béton armé » du site,
parce que ses formules ne sont pas celles des classeurs (étude § 7).

Trois conséquences :

- **le verdict est celui du classeur** : chaque vérification porte l'état que le classeur lui donne (OK, LIMITE,
  PAS OK, A VERIFIER), et la couleur de l'écran le suit ;
- **un écart n'est jamais corrigé en silence** : là où la lecture a trouvé une formule discutable, le module calcule
  comme le classeur et le SIGNALE, avec les deux chiffres (bloc « Écarts relevés dans le classeur ») ;
- **chaque ligne de calcul dit d'où elle vient** : la cellule du classeur dont elle reproduit la valeur est écrite au
  bout de la ligne.

**Une exception, le moment maximal (décision du bureau du 16/12/2026).** Le classeur lit le moment maximal sur ses
tableaux : M(x) tous les 5 cm pour la poutre support (C94, C95), en 101 points de la zone chargée pour le CAS A de la
semelle (C115). Quand un pied de la grue tombe entre deux points du tableau, il le sous-estime (jusqu'à environ 1 %). Le
module **publie le maximum exact** — la poutre sur deux appuis de `statique.py`, colonne par colonne, à ses nœuds et là
où son effort tranchant s'annule — et tout ce qui en découle (hauteur calculée C126, Ω inf C128, Ω sup C135 et leurs
états G161, G165, G166) le suit. Ces lignes ne portent plus de cellule : leur valeur n'est plus celle du classeur. Le
calcul du classeur reste fait et **nommé** (`classeur.py`, clés « classeur. » : ce que les tests de fidélité comparent
aux cellules), et l'écart **E8** donne sa valeur pour comparaison, avec l'état que le classeur dirait quand il n'est pas
celui publié (« le classeur dirait OK ; publié : LIMITE ») ; E8 ne « change » plus le verdict, puisque le verdict publié
est celui du maximum exact. La semelle garde la règle du classeur (elle est dimensionnée sur le CAS B, C120 = G115) : si
le CAS A exact la dépasse, E8 le signale, sans le corriger. Les grands tableaux du classeur (la fenêtre « cas de la
grue », le tableau des positions de la note, l'export « Cas de la grue (.csv) ») gardent ses valeurs et le disent ; le
tireté du dessin aussi (« classeur : M max = … »). Effet mesuré : l'exemple GWW à a = 75,5 cm, poutre support h = 89,43 cm,
12Ø20 en bas — M max 935,66 → 937,37 kN·m, armatures inférieures « OK » → « LIMITE » (le classeur dirait « OK »).

## 2. Les trois schémas

| Schéma | Classeur | Pièces calculées |
|---|---|---|
| 8 pieux — 2 poutres support sur 4 semelles de 2 pieux (ou, du côté b, une paroi de pieux sécants) | BASE (et Greenwood, mêmes formules) | poutre support châssis, semelle sur pieux, pieux, renfort au droit du pieu, effort horizontal |
| 4 pieux — 4 poutres en cadre | variante 4 pieux | poutre, pieux, renfort, effort horizontal |
| 8 pieux — poutres primaires à 45° sur 2 pieux et poutres secondaires | variante 8 pieux | poutre secondaire, poutre primaire, renfort, effort horizontal |

« Reprendre un classeur » (rubrique 1) charge les valeurs d'un des quatre classeurs : c'est le moyen de comparer le
module au classeur, ligne par ligne.

## 3. Les tolérances d'exécution : une poutre sur deux appuis

Un pieu peut être exécuté à côté de sa place. Les classeurs en tiennent compte par de grands tableaux ; le module
montre la même chose comme on la dessinerait à la main (`beton/fondation_grue/statique.py`) :

- chaque poutre et chaque semelle est **une poutre sur deux appuis** ;
- pour chaque **position de tolérance** (le pieu décalé de e d'un côté, de l'autre ; pour la poutre support : les
  pieux de la semelle A décalés, ceux de l'appui B, le châssis posé décalé de + e, de − e), les appuis et les charges
  sont placés là où cette position les met ;
- chaque position donne sa courbe de moment et sa courbe d'effort tranchant ; l'**enveloppe** est tracée en trait
  fort, ses extremums sont cotés — valeur et abscisse EXACTES (le sommet de M est là où l'effort tranchant s'annule ;
  le classeur, lui, lit M tous les 5 cm : écart E8). Le moment maximal publié est celui de l'enveloppe (§ 1) ;
- la valeur que le classeur retient est repérée par un tireté : quand elle diffère de l'extremum exact, on le voit
  (c'est le cas de la variante 4 pieux : 72,6 kN·m au classeur, 76,3 kN·m sur la courbe — écart E16).

Les abscisses sont comptées depuis l'appui A à sa place prévue ; pour une pièce posée sur deux pieux (la semelle, la
poutre primaire), depuis son milieu — la légende de chaque dessin le dit.

Cette statique est écrite indépendamment de la transcription des classeurs ; les tests vérifient que les deux donnent
les mêmes réactions, les mêmes moments et les mêmes efforts tranchants.

## 4. L'écran

Il a la disposition des Poutres béton armé (l'établi compact).

- **À gauche**, six rubriques courtes : 1 Fondation (le schéma, le côté b, le chantier, la grue, « reprendre un
  classeur »), 2 Matériaux, 3 Géométrie, 4 Tolérances d'exécution, 5 Charges de la grue (pour les 8 pieux sur
  semelles : un cas par carte, la réaction de chaque pied A, B, C, D), 6 Armatures choisies ; et, pour les 8 pieux sur
  semelles, une septième, secondaire : 7 **Options de conception** — ce que le plan d'armatures demande et que le
  calcul ne fixe pas (retours, zones d'étriers serrés, latérales, coupes, cages, perfos, niveaux, textes, mise en
  page). Elles ne changent aucun résultat ; valeurs de Greenwood par défaut ([`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md)).
- **Au centre**, la vue en plan, redessinée à chaque saisie (pieux, semelles, poutres, pieds de la grue, châssis,
  cotes), puis une vue « M et V » par poutre et par semelle.
- **À droite**, le nom de la fondation et son verdict en un mot ; sous lui, UNE ligne par point à regarder (elle ouvre
  son calcul ; plusieurs contrôles de géométrie non respectés tiennent en une ligne, qui ouvre la fenêtre où chacun est
  nommé) ; la ligne de ce qui gouverne et son taux ; puis un bloc par partie du classeur, les contrôles de géométrie,
  les écarts, et le bouton **« Exporter »** (§ 5). Chaque ligne ouvre sa fenêtre de calcul. La liste « à regarder » a
  une seule source (`_points_a_regarder`) : l'écran, la conclusion de la note et le contrôle avant export la lisent.

Une saisie hors du domaine du classeur est refusée avec un message, et la fondation reste comme elle était.

## 5. L'export vers RBAR (AutoCAD)

RBAR dessine, il ne dimensionne pas : il attend des armatures toutes choisies. Le module lui donne celles de la note,
sans rien recalculer (`beton/fondation_grue/export.py`, `beton/fondation_grue/ouvrage.py`).

**Un seul bouton, « Exporter »** (12/11/2026, demande de la conversation RBAR) : son menu commence par « Contrôle avant
export », puis une ligne par fichier, son titre et en clair ce qu'il produit ; une ligne qui ne peut pas partir est
éteinte et dit pourquoi. Rien n'a disparu des exports d'avant.

| Fichier | Contenu | Usage |
|---|---|---|
| **Plans PDF** | les plans de RBAR, faits dans le navigateur par son moteur (WebAssembly, 12/11/2026) depuis le fichier « rbar.ouvrage » : un fichier, une page par feuille, toutes les feuilles (la note neuve : coffrage 1, armatures 1 — RBAR 0.4.41 et suivants) — [`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md) § 3 bis | à imprimer, à envoyer — 8 pieux sur semelles seulement |
| **DWG pour AutoCAD** (`.json`, format « rbar.ouvrage ») | l'ouvrage complet au format que RBAR lit : pieux, poutres, armatures de la note, d'où vient chaque barre, options de conception, mise en page des deux feuilles, cartouche — [`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md) | dans AutoCAD : commande `RBAROUVRAGE`, puis choisir ce fichier (étape 1 ; le DWG fait sans AutoCAD et les plans PDF viendront avec le moteur de RBAR) — 8 pieux sur semelles seulement |
| Modèles de poutre pour RBAR (`.json`) | les **modèles de poutre** au format que RBAR importe déjà (palette › modèles › « Importer JSON… ») : un modèle par pièce et par zone d'étriers — barres basses et hautes, second groupe en 2ᵉ lit (le calcul, lui, le compte dans le 1ᵉʳ : écart E17, § 10), étriers (Ø, pas, brins), enrobage quand le classeur en a un ; le type de pieu et de massif ; l'implantation en mm ; le tableau des armatures | le dessinateur importe les modèles, puis dessine |
| Plan `.dxf` | le plan de principe (DXF R12, en cm) : contours, axes, pieux en cercles au diamètre réel, pieds de la grue | s'ouvre dans AutoCAD ; `RBARPIEU › Objets` reprend les cercles |
| Armatures `.csv` | une ligne par poste d'armature, avec la section requise, la section choisie et les cellules de saisie | contrôle, bordereau |
| Cas `.csv` | toutes les colonnes des grands tableaux (4 positions × 6 cas × 8 orientations) | comparer aux feuilles du classeur |

**Avant d'envoyer**, « Contrôle avant export » montre ce qui part — chaque valeur et d'où elle vient —, ce qui est à
regarder, ce qui manque et ce qui bloque. **Les fichiers pour RBAR sont refusés** tant qu'une vérification du classeur
est « PAS OK » : on ne transmet pas au dessin une armature que la note refuse. Le fichier « rbar.ouvrage » l'est aussi
quand la zone d'étriers serrés de la poutre support est plus courte que la distance de l'about au pied de la grue,
tolérance comprise (b semelle / 2 + max(a ; b) + e : 0,95 m à Greenwood) — là, les étriers du centre porteraient l'effort
tranchant des extrémités, pour lequel seuls ceux des extrémités sont vérifiés (audit du 28/11/2026, FG-03 ; la marge en
plus reste la question Q3 de [`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md) § 5). « À regarder » y porte
aussi les contrôles de géométrie non respectés et la paroi de pieux sécants, que rien ne vérifie (FGE-02, FG-02).

**Le contrat du fichier RBAR** est [`FONDATIONS_GRUE_RBAR.md`](FONDATIONS_GRUE_RBAR.md) : chaque paramètre, son sens,
son unité, et un fichier d'exemple complet (Greenwood, aux armatures de son plan d'armatures). C'est le document remis
à la conversation qui développe RBAR. Le fichier est versionné et ne change que par **ajouts** ; la version 2
(11/11/2026) ajoute ce qu'un plan écrit et que la version 1 ne portait pas — les textes de la grue (flèche, hauteur
sous crochet, châssis, niveau), l'enrobage, la plus grande charge par pied — et, pour chaque armature, **d'où elle
vient** : ses cellules du classeur (`cellules`) et le texte prêt à écrire sur le plan (`origine`).

**Ce qui reste hors de RBAR, par décision du propriétaire** : RBAR sera vendu hors du bureau, ce site reste interne.
La fondation de grue ne doit donc pas exister dans RBAR — ni commande, ni modèle, ni texte. C'est le fichier du site
qui porte tout ; RBAR recevra une porte d'entrée générale (« construire un ouvrage décrit par un fichier »), et le
vocabulaire du fichier d'aujourd'hui (`support`, `semelle`, `pieds`…) ne doit pas s'écrire dans son code. Ce format
neutre existe depuis le 11/11/2026 : « rbar.ouvrage », défini par la conversation RBAR ; le site l'écrit depuis le
12/11/2026 (ligne « DWG pour AutoCAD »).

Ce que le calcul ne fixe pas — les longueurs des zones d'étriers, les retours, le nombre de rangées de barres
latérales, les cages de renfort dessinées, les longueurs des perfos, les niveaux — vient des **options de
conception** de la note (rubrique 7), aux valeurs de Greenwood tant que le bureau n'a pas donné les siennes : la liste
des questions est dans [`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md) § 5.

## 6. La note de calcul PDF

Le bouton « Note PDF » fait la note de TOUTE la note du site (`api_web/note_fondation_grue.py`, sur le kit `ndc_pdf` des
notes Poutre et Dalle : même page de garde, mêmes polices). Elle ne calcule rien : elle imprime le résultat que l'écran
affiche (`moteur.verifier`), avec les mots et les nombres de l'écran.

| Pages | Contenu |
|---|---|
| Garde (A4 portrait) | projet, partie, date, indice ; une ligne par fondation : son schéma, son taux, ce qui gouverne, son statut, sa page |
| Calcul (A4 paysage, 2 ou 3 pages) | les hypothèses (la méthode du classeur, les matériaux et leurs contraintes) ; les données saisies, **chacune avec sa cellule du classeur** ; les charges de la grue ; un bloc par partie du classeur — ses sollicitations, chaque vérification avec ses formules « symbole = expression = valeurs = résultat » et la cellule dont chacune reproduit la valeur, son verdict (l'état que le classeur donne), le cisaillement et sa zone ; les contrôles de géométrie ; les écarts relevés (le titre, la valeur du classeur et celle redémontrée, et une phrase seulement quand l'écart change quelque chose ; l'explication entière se lit à l'écran) ; le récapitulatif ; ce que la note ne couvre pas ; la conclusion |
| Diagrammes M et V | pour chaque poutre et chaque semelle : le dessin de l'écran (une rangée et une courbe par position de tolérance, l'enveloppe, la valeur du classeur en tireté) et le tableau des positions (portée, réactions, moments, efforts tranchants, l'enveloppe, ce que le classeur retient) |
| Plan de principe (la dernière page) | la vue en plan à une **échelle normalisée** (1:50, 1:75…), les pièces, les armatures choisies avec leurs cellules (ce qui part vers RBAR), ce que le calcul ne fixe pas, le cartouche — ni plan de coffrage, ni plan d'armatures |

La mise en page ne tronque jamais : les blocs du calcul sont mesurés puis posés, colonne après colonne ; un titre ne
reste pas seul en bas d'une colonne. Le nombre de pages est celui de la taille normale du texte ; la taille retenue est
la plus grande qui tient dans ce nombre de pages. Les dessins sont les scènes de l'écran, peintes telles quelles (un
seul dessin pour l'écran et pour la note).

## 7. Ce qui prouve la fidélité

| Suite | Ce qu'elle tient |
|---|---|
| `tests/test_fondation_grue_moteur.py` | les 541 cellules calculées des quatre fiches et environ 7 800 valeurs des grands tableaux, reproduites à 10⁻⁹ près ; la statique indépendante ; les formules imprimées — leur gabarit réévalué, et leur ÉCRITURE : la chaîne imprimée de 1 236 formules (les quatre classeurs et 24 variantes) relue caractère par caractère ; l'enveloppe exacte de la poutre support ; 39 + 8 mutations vues |
| `tests/test_api_web_fondation_grue.py` | ce que le site affiche, dessine et exporte = ce que le moteur calcule, sur 14 états ; aucun texte d'un dessin hors de son cadre ni sur un autre ; le fichier RBAR en version 2 ; les refus ; l'échappement ; 57 mutations vues |
| `tests/test_note_fondation_grue.py` | la note PDF relue par pdftotext sur 13 états et une grille de 40 fondations : tout ce que le moteur calcule y est, à la lettre (formules, cellules, verdicts, écarts, positions de tolérance, armatures), les dessins de l'écran, l'échelle du plan, la mise en page sans débordement, l'identification, les conditions du navigateur ; 21 mutations vues |
| `tests/test_fondation_grue_ouvrage.py` | le fichier « rbar.ouvrage » : pour Greenwood, c'est l'exemple de RBAR à ses écarts voulus près ; il tient les règles du format de RBAR (recopiées en contrôles, chaque contre-exemple vu) ; chaque option de conception change le fichier là où elle le dit et RIEN du calcul ; le contrôle avant export et les blocages ; des mutations du fichier et des options, toutes vues. Le passage dans le vrai lecteur de RBAR est une mesure : `docs/site/mesures/2026-11-12_fichier_rbar_lu_par_rbar.md` |
| `tests/test_fondation_grue_contrat_rbar.py` | le document du fichier RBAR et le fichier disent la même chose : l'exemple du document est celui que le site produit, chaque paramètre exporté y est nommé, le tableau des 12 repères du plan Greenwood dit les cellules et les armatures du fichier, rien de la version 1 n'a disparu ; 14 mutations vues |
| `tests/test_audit_fondation_grue.py` | les corrections de l'audit du 28/11/2026 (§ 10) : une section par constat, sur un cas chiffré, l'ancien et le nouveau résultat dans l'intitulé de chaque contrôle ; la copie nommée des règles d'état du renfort (`ecarts.etats_renfort`) redonne celles du classeur |
| `tests/test_fondation_grue_pieces_longues.py` | une pièce trop longue pour l'entredistance de ses pieux se refuse avec sa phrase (§ 13) ; tout ce que la saisie accepte se calcule |
| `tests/test_api_web_modules.py fondation_grue` | le contrat commun des modules du site |
| `site/web/verifier_site.js` (`module:fondation_grue`, `formats:fondation_grue`, `note_pdf`, `exporter`) | l'écran dans le navigateur : PC, tablettes, téléphone ; la note PDF téléchargée d'un clic ; le menu « Exporter » ouvert, mesuré tel que l'œil le voit, et le fichier « rbar.ouvrage » téléchargé |

Les valeurs de référence (`tests/ref_fondation_grue.json`) sont tirées des classeurs par
`tools/transcrire_fondation_grue.py`.

**L'écriture des formules** (`beton/fondation_grue/ecriture.py`) est la même dans la fenêtre de calcul et dans la note :
« symbole = expression = valeurs = résultat », les valeurs à cinq chiffres significatifs (un calcul refait à la main avec
les nombres imprimés retombe sur le résultat imprimé), la cellule du classeur au bout de la ligne. Le 11/11/2026, la
relecture de l'écran a trouvé trois écritures fausses sous des résultats justes : « × 10³ » imprimé « × 100 » quand la
part de V intervenait, « H_pied » écrit « H_πed », un tiret pour le signe moins de « −P·e ». La cause était dans la
brique partagée qui écrit les substitutions (`acier/assemblages/poutre_poutre/doubles_cornieres/formules.py`) ; elle
est corrigée là, et le test relit désormais la chaîne IMPRIMÉE — l'ancien contrôle ne réévaluait que le gabarit.

La relecture des pages de la note, calculs refaits à la main, a encore trouvé quatre écritures à reprendre (aucune ne
changeait un résultat) : au droit du pieu, la largeur de la hauteur calculée était écrite « b » alors que le classeur y
met le diamètre du pieu (elle s'écrit D) ; le moment maximal de la poutre support était coté à un point de grille
(« x = 5,21 m » pour un sommet en 5,18 m) ; le tranchant du classeur portait le signe du côté où il est tracé
(« V max = −820,8 ») ; la dernière graduation pouvait toucher le titre de l'axe (« 6x (m) »). Chacune a son contrôle
et sa mutation.

## 8. Ce qui n'est pas couvert

- **Toute géométrie hors des trois schémas** : pieux inclinés, nombre de pieux différent, châssis rectangulaire,
  semelle sur trois pieux. Le module refuse plutôt que d'extrapoler.
- **Ce que les classeurs ne calculent pas** : le soulèvement d'un pieu, le poinçonnement, les longueurs d'ancrage et de
  recouvrement, la fissuration, la répartition de l'effort horizontal entre les pieux (`moteur.NON_COUVERT` : la note
  l'imprime) ; et, contre une paroi de pieux sécants, la paroi elle-même — elle reçoit R_B,max de chaque poutre support
  et rien ne la vérifie : la note le dit, l'écran et le contrôle avant export le mettent dans « À regarder »
  (`moteur.non_verifies`, audit du 28/11/2026, FG-02).
- **Les dix-huit écarts de l'étude** (§ 5 ; E17 et E18 ajoutés par l'audit du 28/11/2026, § 10) : signalés, non
  corrigés. Les questions au bureau sont à l'étude § 11.
- **Le fichier « rbar.ouvrage »** : seulement le schéma 8 pieux sur semelles, des semelles des deux côtés ; la charge
  horizontale des pieux, l'historique des indices et une partie du cartouche n'y sont pas ; les options de conception
  attendent les valeurs du bureau ([`FONDATIONS_GRUE_OUVRAGE.md`](FONDATIONS_GRUE_OUVRAGE.md) § 5 et § 6).

## 9. Chantiers à venir — améliorations du classeur et des exports

### 9.1 Une géométrie propre à chaque pièce : relevé du géomètre, poutres inégales

*Réflexion de l'ingénieur du 12/11/2026 — à l'étude, pas encore décidée ni commencée.*

**Le besoin.** Le classeur, et donc le module, supposent UNE géométrie, symétrique : les deux poutres support
identiques (mêmes distances a et b, même section), les quatre semelles identiques, une tolérance d'exécution e posée
partout (§ 3). Trois cas réels en sortent :

- **le relevé du géomètre** : les pieux sont faits, le géomètre envoie leurs positions réelles. On veut remettre la note
  à jour avec ces positions — deux pieux d'une petite semelle écartés de 2,00 m au lieu de 1,70 m ; les deux pieux d'une
  semelle exécutés plus loin dans le sens de la poutre support, qui allongent sa portée — en gardant une tolérance,
  parce qu'un relevé n'est pas exact ;
- **une seule poutre touchée** : deux pieux bien placés sous une poutre, deux trop loin sous l'autre ; on veut pouvoir
  changer les armatures de cette poutre seulement ;
- **la conception** : une poutre courte et une plus longue, pour passer au-dessus d'un obstacle, au lieu de deux
  grandes poutres.

**Le principe proposé.**

1. On saisit l'écart mesuré de chacun des huit pieux par rapport à sa position théorique. Le module en déduit, pièce par
   pièce, l'entredistance réelle des pieux de chaque semelle, la position réelle de la poutre sur la semelle et la
   portée réelle de chaque poutre support.
2. Les positions de tolérance d'aujourd'hui (pieux décalés de e, châssis décalé de ± e) deviennent « position mesurée ±
   tolérance résiduelle » (l'imprécision du relevé). Le châssis de la grue, posé après les pieux, garde sa propre
   tolérance. Même mécanique qu'aujourd'hui, d'autres chiffres.
3. Chaque pièce est vérifiée avec SA géométrie : les poutres 1 et 2 séparément (chacune ses armatures), chacune des
   quatre semelles, chacun des huit pieux avec sa part réelle de la charge (quand la poutre n'arrive plus au milieu de
   la semelle, ses deux pieux ne portent plus la même charge). Les charges de la grue continuent de tourner sur chaque
   poutre : chaque cas joué dans ses huit orientations (étude § 3.3).

*En attendant* (deux poutres inégales) : deux fondations dans la note, la seconde avec a ou b allongé, et le pire des
deux retenu pièce par pièce — chaque calcul fait tourner tous les cas sur SA poutre. Limites : le plan reste dessiné
symétrique, et la ligne « R_B respectif » (l'autre poutre, même cas) suppose deux poutres égales.

**Ce qu'il faut surveiller.**

- Deux poutres différentes ne fléchissent pas pareil. Le tableau du fabricant suppose des appuis rigides : une poutre
  nettement plus souple fait reporter de la charge sur l'autre par le châssis. Comparer au moins la différence de flèche
  à l'inclinaison que le fabricant admet.
- Un seul pieu décalé — et non les deux d'une semelle — fait tourner la semelle : de la torsion, que le classeur ne
  calcule pas. À signaler au minimum.
- La note dit qu'elle est faite sur relevé : la date, le géomètre, les écarts mesurés, la tolérance résiduelle, et ce qui
  change par rapport à la note d'origine. Le plan montre les positions réelles en trait plein, les théoriques en tireté.

**Ce qu'il demande.**

- L'accord du bureau : c'est une sortie du classeur validé, qui ne connaît qu'une géométrie symétrique et une
  tolérance (règle du § 1).
- Le garde-fou : avec une géométrie identique et la tolérance d'origine, le module redonne les chiffres du classeur à
  l'identique (les suites du § 7) ; les cas dissymétriques se valident par un calcul fait à la main. La statique
  indépendante (`beton/fondation_grue/statique.py`, une poutre sur deux appuis) calcule déjà n'importe quelle portée.
- Un effort moyen : le moteur, l'écran (une rubrique « Relevé du géomètre »), la note PDF et le plan.

### 9.2 Trois exports à terme, dont un Excel qui remplit un classeur type

*Décision du propriétaire du 12/11/2026 (soir) — pour plus tard ; rien n'est retiré aujourd'hui.*

**Aujourd'hui, on garde toutes les lignes du menu « Exporter »** (plan de principe .dxf, armatures .csv, cas .csv,
ancien fichier RBAR) : la conversation RBAR travaille en parallèle, rien d'utile ne doit disparaître pendant ce temps.

**À terme, trois exports** : le **DWG** (le fichier « rbar.ouvrage », à ouvrir dans AutoCAD avec RBAR), le **PDF**
(la note de calcul, et les plans quand le moteur de RBAR sera là — § 9.3), l'**Excel**.

**L'export Excel remplit un classeur TYPE**, pour faire le lien avec l'ancien fichier :

1. le bureau prépare le classeur type : chaque valeur à encoder y est vidée — elle vaut 0 — et sa case est mise sur un
   fond de couleur vive (jaune ou vert fluo) : on voit d'un coup d'œil toutes les cases que l'export remplit ;
2. l'export du site écrit, dans une copie de ce classeur, les saisies de la note dans ces cases-là, et nulle part
   ailleurs ; les formules du classeur font le reste ;
3. **les cases colorées sont le contrat** : un test lit le classeur type, relève toutes les cases de cette couleur et
   vérifie que l'export les remplit TOUTES, et AUCUNE autre (une case oubliée, ou une formule écrasée, se voit tout de
   suite) ; puis il compare les résultats du classeur rempli à ceux du site.

Ce qu'il demande : le classeur type, fourni par le bureau (l'adresse de chaque case est déjà connue du site :
`beton/fondation_grue/classeur.py`, les cellules de saisie des quatre classeurs) ; l'écriture se fait avec la
bibliothèque standard (le fichier Excel est une archive de fichiers XML), sans rien charger d'un tiers, réseau coupé.

### 9.3 L'aperçu des plans dans l'écran

*Idée du propriétaire du 12/11/2026 : voir le plan de coffrage et le plan d'armatures avant de les exporter, et les
réadapter s'ils ne vont pas.*

**La place proposée : au centre**, à côté de « Plan », deux onglets « Coffrage » et « Armatures » qui montrent les
feuilles dessinées par RBAR. On change une option de conception à gauche, l'aperçu se redessine ; le PDF se télécharge
depuis « Exporter ». La gauche reste la saisie, la droite les résultats.

**Ce qu'il attend** : le moteur de plans de RBAR qui tourne dans le navigateur (WebAssembly), et — pour l'aperçu — chaque
feuille rendue aussi en image (SVG ; son noyau sait le faire : `OuvrageSheetSvg.Render`, celui de la mesure du
12/11/2026). Demandé à la conversation RBAR le 12/11. Le moteur existe depuis le 12/11 au soir comme programme .NET
(`rbar-plans`, RBAR 0.4.37) : sur le fichier Greenwood du site, les deux plans en PDF, aucune note
(`docs/site/mesures/2026-11-12_plans_pdf_par_rbar_plans.md`). **Sa version pour le navigateur est livrée et déposée**
(0.4.38, puis 0.4.40 et son PDF unique, 12/11/2026 au soir, puis 0.4.41 et 0.4.43, 13/11 : « Plans PDF » du menu « Exporter ») ; elle fait aussi l'aperçu (`apercu()` : une image SVG
par feuille, ~3 s sur un poste) — il reste à le montrer au centre de l'écran. Ensuite, du côté du site : ses fichiers copiés dans le site
(chacun sous 25 Mo, aucun CDN), chargés au premier aperçu dans un travailleur (l'écran ne se fige pas), la ligne
« Plans PDF », les deux onglets, et les mesures aux trois formats (taille, durée au téléphone).

### 9.4 Le retour depuis AutoCAD : réimporter le fichier de l'ouvrage

*Annoncé par la conversation RBAR le 12/11/2026 (son lot suivant) : RBAR réécrira le fichier « rbar.ouvrage » depuis le
DWG quand le dessinateur aura changé des barres, avec l'indice suivant (C après B) et la description du changement.*

**Le principe proposé** : le site relit ce fichier (le même format), compare ses armatures à celles de la note et montre
chaque différence ; sur accord, il les reprend dans la note, qui les REVÉRIFIE avec le classeur. La note reste la
source : ce qui apparaît dans RBAR est ce qui apparaît dans la note (règle du propriétaire du 11/11/2026) — une barre
changée dans AutoCAD n'est jamais acceptée sans être revérifiée.

**Ce qu'il demande** : l'historique des indices dans la note (aujourd'hui, le site ne garde que l'indice courant ;
`revisions` n'en porte qu'un), et un import qui refuse ce qu'il ne sait pas relier à la note (une poutre, un poste
inconnus), en le disant.

## 10. Audit du 28/11/2026

Un audit indépendant des formules et des essais du module ; chaque constat revu par un vérificateur adverse (les graves
par un second). Chaque constat a été rejoué sur le code avant d'être corrigé. La règle du § 1 tient : **aucune cellule du
classeur n'a changé** — ce qui va contre la sécurité est SIGNALÉ (deux écarts neufs, E17 et E18), pas corrigé. La
preuve : `tests/test_audit_fondation_grue.py`, une section par constat, l'ancien et le nouveau résultat dans l'intitulé
de chaque contrôle ; chacun rougit quand on retire sa correction (§ 10.4).

### 10.1 Ce qui a été corrigé, et son effet mesuré

**Non conservatifs** (signalés ; le verdict du classeur ne change pas) :

| Constat | Ce qui a changé | Effet mesuré |
|---|---|---|
| FG-04 | Écart **E17** (`ecarts.py`, `lits.py`) : le plan (« basSuivants ») met le second groupe de barres inférieures en 2ᵉ lit, au-dessus du premier à l'espacement libre minimal de l'EN 1992-1-1 § 8.2(2) (source unique `beton.poutre.dispositions.s_min`, granulat de 20 mm, comme le module Taux d'armature) ; le classeur le compte dans le 1ᵉʳ. L'écart refait au centre de gravité des deux lits les états qui dépendent de d : hauteur, armatures, étriers (d − c), zone de τ, et pour la semelle le renfort au pieu (G224 = G172) | Greenwood, poutre support 4Ø20 + 4Ø20 : d 638 → 615,5 mm, Ω néc 2 458 → 2 548 mm² > 2 513 posés : **OK → LIMITE** (et τ zone 3 → au-delà) ; 5Ø20 + 4Ø16 : **LIMITE → PAS OK** (2 375 < 0,95 × 2 516) ; les quatre classeurs n'ont pas de second groupe : aucun effet |
| FG-06 | Écart **E18** : le « renforcement au droit du pieu » prend P = V max (C94, C119, C209) ; la console qu'il modélise et les suspentes portent la réaction du pieu R max (C43, C62, C119). `classeur._renfort_pieu` rejoué tel quel avec R max ; τ au droit du pieu reste sur V | VAR4 484,9 → 516,5 kN (+6,5 %), Ω étriers 1 455 → 1 550 mm² (posés 1 810) ; VAR8 +1,5 %, BASE +2,1 %, GWW +1,8 % ; aucun des quatre ne change d'état ; VAR4 avec 13Ø12 (1 470 mm²) : **OK → PAS OK** |
| FGE-02 | Les contrôles de géométrie non respectés entrent dans « À regarder » : verdict de l'écran, conclusion de la note (la phrase à part qui les redisait est retirée : une seule source, `FG._a_regarder`), contrôle avant export (`export.controle`, repris par `ouvrage.controle`) | Greenwood élargi, entraxe 150 < 3 × 53 : statut « ok » ; « À regarder » était vide à l'écran et à l'export, il dit « contrôle de géométrie non respecté : entredistance des pieux ≥ 3 × Ø du pieu ». Le statut ne change pas : choix FG-08 (§ 10.2) |
| FGE-05 | « Change le verdict » calculé pour **E10** (la fiche refaite a ↔ b : la semelle du côté b et son pieu) et **E8** (les états de flexion refaits avec le maximum exact) | Greenwood a = 40 cm, 70,5 T : pieu OK → LIMITE côté b ; a = 50 cm, 67 T : LIMITE → PAS OK ; a = 75,5 cm, h 89,43, 12Ø20 : armatures OK → LIMITE (M exact +0,18 %). Avant, les deux écarts ne le disaient jamais |

**Majeurs** :

| Constat | Ce qui a changé | Effet mesuré |
|---|---|---|
| FG-01, FGE-01 | E16 ne divise plus par le moment du classeur quand il est nul (e = 0, pied au droit du pieu) ; une autre fondation qui ne se calcule pas (ArithmeticError) ne fait plus tomber l'écran (`FG._calculer`), et la note PDF le dit en clair | VAR4 e = 0 et VAR8 e secondaire = 0 : ZeroDivisionError sur toute la note → le calcul aboutit, E16 « classeur 0, redémontré pp·L²/8 » (28,48 et 22,5 kN·m) |
| FG-02 | La paroi de pieux sécants, chargée et non vérifiée, est dite : la note (`non_couvert`), « À regarder » à l'écran, le contrôle avant export (`non_verifies`) ; « les longueurs de recouvrement » (étude § 9) rejoignent la liste | Greenwood contre une paroi : R_B,max 1 101,4 kN par poutre support, jusque-là seulement en information |
| FG-03 | Le fichier « rbar.ouvrage » est bloqué quand la zone d'étriers serrés est plus courte que la distance de l'about au pied de la grue, tolérance comprise (§ 5) | Greenwood, zone de 0,30 m pour 0,95 m : « prêt » → bloqué ; 0,95 m et 2,00 m (le défaut) restent prêts |

**Mineurs et cosmétiques** :

| Constat | Ce qui a changé | Effet mesuré |
|---|---|---|
| FG-05 | Contrôle du site (hors classeur) « largeur d'un lit de barres inférieures ≤ largeur entre les étriers », pour la poutre support et la semelle (`moteur._nappe`) | 40Ø25 dans 140 cm : 1 975 > 1 296 mm, non respecté (avant : rien) ; Greenwood 8Ø20 : 335 ≤ 1 296 |
| FG-07 | « Change le verdict » de E1, E9, E16 compare l'état refait à l'état du classeur (plus un seuil) | Greenwood poutre de 40 ou 48 cm, VAR4 2Ø16, VAR4 perfos 1Ø12 : « change » à tort → non ; poutre de 49 cm, VAR4 7Ø10, perfos 1Ø16 : « change », à raison |
| FGE-03 | VAR4 : hauteur exigée h − 100 mm > 0 (Ω sup divise par d − 50) ; efforts, moments et capacités bornés à 100 000 | h = 10 cm : ZeroDivisionError ; 9 cm : Ω sup −23 708 mm² « OK » → refusés ; P = 1e30 kN : l'écran tombait → refusé |
| FGE-04 | Les libellés des grands tableaux portent le NOM du cas (« CAS 1 » par défaut : le texte du classeur) ; une charge de cas reçoit la cellule de son rang parmi les cas de son état (`entree.cellule`) ; deux cas ne portent pas le même nom | CAS 1 retiré, CAS 2 renommé « Vent service » : « (CAS 1.b-A/B) » → « (Vent service.b-A/B) » ; un cas hors service passé 3ᵉ : C56 → G48. Le fichier « Cas (.csv) » garde sa colonne « Cas » (le rang) : son libellé, colonne « Colonne », porte désormais le nom |
| FGE-06 | Une aide « part de V » par schéma | VAR4 : « étriers de cette zone » (faux) → « τ seulement, le pas sur 100 % de V (écart E6) » |
| FGE-07 | Un verdict « Non conforme » nomme la vérification PAS OK au plus fort taux (le taux le plus fort dit à côté) ; la ligne du pieu (BASE) écrit la sollicitation majorée qui fait l'état (`formules`, clé `majoration`) | Greenwood 66 T : « poutre support · armatures inf. … OK » → « Pieux · pieu le plus chargé … PAS OK » ; « 63,8 ≤ 66,0 T · PAS OK » → « 63,8 × 1,05 = 67,0 ≥ 66,0 T » |
| FGE-10 | Le refus d'une charge négative dit pourquoi et quoi faire — sans dire que 0 est du côté de la sécurité : avec un pied soulevé, l'effort tranchant entre les pieds augmente (de |P|·b'/L) | « doit être ≥ 0 » → « un pied soulevé … Saisir 0, puis vérifier à part le soulèvement … et l'effort tranchant entre les pieds » |
| FG-18 | VAR4 : la pièce de la ligne du pieu dans l'unité de la saisie | « 60 T » à côté de « 541,8 ≤ 600,0 kN » → « 600 kN » |
| FG-19 | Le sommet de M coté sur le dessin est, à égalité entre deux sous-cas miroirs (E13), celui que le classeur retient ; la formule dit son repère | Greenwood : « x = 1,15 m » (formule) et « x = 5,54 m » (dessin) → « x = 1,15 m depuis l'appui A du sous-cas » et 0,96 m sur le dessin (A.a ; son appui A est à −0,20 m) |
| FGE-11 | Un champ vidé : « Valeur attendue : le champ est vide » | avant « Nombre illisible : «  » » |

Les suites qui décrivaient l'ancien comportement ont suivi, chaque attente changée porte sa raison en commentaire
(« le harnais suit ») : les ensembles d'écarts des quatre classeurs (+ E18), la comparaison de la ligne du pieu
(majoration), la tête du verdict et « À regarder », la conclusion de la note (sans la phrase à part) et sa mutation, la
borne courte des zones serrées du fichier « rbar.ouvrage » (10 cm → 95 cm), l'exemple du contrat RBAR (régénéré : +E18
dans `controle.ecarts`) et la photo `tests/reference_refonte/fondation_grue.json` (regelée : seul l'écran change —
l'écart E18, les deux contrôles de lit, « À regarder », la ligne du pieu, le repère de M max, la pièce « 600 kN »).

### 10.2 Choix à trancher par le bureau — non codés

| Constat | Effet mesuré | La décision à prendre |
|---|---|---|
| FG-09 | « LIMITE » = insuffisant de 5 % au plus (σs jusqu'à 1,053·σadm ; pas jusqu'à 1,05 × le pas calculé ; M jusqu'à 1,108 × μ·b·d²·σ'b) et part vers RBAR. Greenwood h 68 cm, C35/45 : Ω néc 2 525,6 > 2 513,3 posés (−0,5 %), LIMITE, statut « À vérifier », les deux fichiers prêts. Le même mot dit « conforme, marge de moins de 10 % » pour le pieu | Bloquer l'export sur LIMITE ? Écrire le sens de LIMITE à côté de l'état (« insuffisant de x %, toléré par le classeur ») ? |
| FG-10, FGE-08 | Le pieu passe des kN aux T par /10 (C222 = C121/10). Greenwood : 63,82 T, ou 65,06 t avec 9,81 (+1,9 %) ; BASE à 64 T de capacité : LIMITE avec /10, PAS OK avec /9,81 | En quelle unité l'étude de sol donne-t-elle la capacité ? Au minimum, écrire « 1 T = 10 kN » dans l'aide de la capacité et dans la note |
| FG-11 | Bras de levier des étriers : hauteur de l'étrier ou d − c, plus grands que 0,9·d (pris pour Ω dans la même fiche) de 4 à 6 %. BASE, étriers du centre : 753,2 mm (z = 648) contre 719,7 (z = 0,9 × 688) ; le pas choisi 750 passe de OK à LIMITE, le taux de 99,6 à 104,2 %. E7 n'est « conservatif » que par rapport à la hauteur de l'étrier | Un écart de référence « z = 0,9·d » ? Harmoniser (étude § 11, Q3) vers 0,9·d plutôt que vers la hauteur de l'étrier ? |
| FG-12 | μ de la table du bureau établi à σs = 300 (0,1708) quand σadm = 333,33 (0,1616) : h calc ×1,028 (Greenwood 388,7 → 399,7 mm) ; à l'équilibre, le béton à 1,047·σ'b et 2,9 % d'acier en plus | Garder la table du bureau, ou établir μ à σadm ? |
| FG-08 | Un contrôle de géométrie non respecté laisse le statut « Conforme » (la garde du PDF, la pastille, le fichier RBAR). Greenwood élargi, entraxe 150 < 159 : « ok » à 86,5 % ; avec la règle proposée, « À vérifier ». Aucun des quatre classeurs ne change de statut | Un contrôle non respecté fait-il passer à « À vérifier » (comme saf/fondation_grue : « ce que le module ne peut pas conclure la rend À vérifier ») ? |
| FG-14 | La flexion horizontale de la poutre support prend H/4 par pied, sans la part du moment de torsion que le bloc « effort horizontal » compte. Greenwood : M hor éq 2,23 → 5,11 kN·m, M max éq 470,5 → 473,4, Ω 2 458 → 2 473 mm² (posés 2 513) | Étendre la formule du classeur ? Un écart chiffré ? |
| FG-15 | Les règles constructives de l'EC2 manquent (de mémoire : s ≤ 0,75·d, As,min, ρw,min). Greenwood, pas central 550 : le contrôle du classeur passe (≤ 608) quand 0,75·d = 478,5 ; BASE, étriers du centre : ρw 0,000503 < 0,000876 | Une information hors classeur, comme le contrôle de lit (FG-05) ? |
| FGE-12 | Le taux d'une ligne est arrondi à l'unité à l'écran (98 %), à une décimale dans l'en-tête et la note (97,8 %) — la convention commune du site | Aligner, ou écrire la convention dans la note ? (tous les modules) |
| FG-04 (la règle) | E17 signale ; le choix reste : le second groupe est-il dans le même lit (alors l'export le fusionne quand le Ø est le même), ou en 2ᵉ lit (alors la note calcule d au centre de gravité) ? Un E17 qui fait passer un état à PAS OK doit-il bloquer l'export, comme un PAS OK du classeur ? (même question pour E10, E18) | Étude § 11, Q7 et Q8 |

### 10.3 Incertains et écartés

- FG-13 — à confirmer : la part de V de 10 % de la variante 8 pieux, sous le β ≥ 0,25 de l'EC2 6.2.2(6) (le second
  vérificateur l'écarte : la règle vise une charge proche d'un appui) — c'est une saisie du classeur (G79).
- FGE-09 — à confirmer : BASE, l'armature supérieure au droit du pieu reste « A VERIFIER » (état du classeur, G245),
  même à 191 % ; harmoniser avec VAR4 et VAR8 (PAS OK et la remarque) ?
- FG-16 — à confirmer : d = h − 50 fixe dans les variantes, quel que soit le Ø — convention écrite (étude § 5).
- FG-17 — écarté : « << » est la coquille de la cellule G142, reproduite exprès (docs/site/SUITE_DU_CHANTIER.md) ;
  « > Zone 3 » n'est atteint par aucune référence.

### 10.4 La preuve : chaque correction retirée fait rougir son contrôle

Essai du 28/11/2026 : pour chaque constat, la correction est retirée du fichier (puis remise), et
`tests/test_audit_fondation_grue.py` est rejoué. Le témoin (rien retiré) : aucun rouge. Les 29 retraits : chacun fait
rougir le contrôle de son constat.

| Constat | Ce qui est retiré | Rouge |
|---|---|---|
| FG-04 | E17 jamais émis | FG-04 |
| FG-06 | E18 jamais émis | FG-06 |
| FGE-02 | les contrôles hors de « À regarder » (écran et note) ; hors du contrôle avant export | FGE-02, FGE-02 |
| FGE-05 | « change le verdict » de E10 ; de E8 | FGE-05, FGE-05 |
| FG-01, FGE-01 | E16 divise par le moment nul ; l'écran, puis la note, ne rattrapent plus ArithmeticError | FG-01 et FGE-01 ; FGE-01 ; FGE-01 |
| FG-02 | la paroi ; les longueurs de recouvrement | FG-02, FG-02 |
| FG-03 | la zone serrée minimale | FG-03 |
| FG-05 | le contrôle de lit | FG-05 |
| FG-07 | un seuil au lieu des états, pour E9 ; E16 ; E1 | FG-07 × 3 |
| FGE-03 | la garde d'avant (h − 75) ; la borne des efforts | FGE-03, FGE-03 |
| FGE-04 | le libellé par la position ; deux cas du même nom ; la cellule par la position | FGE-04 × 3 |
| FGE-06 | l'aide d'avant, une pour les trois schémas | FGE-06 |
| FGE-07 | la tête du verdict toujours au plus fort taux ; la majoration du pieu | FGE-07, FGE-07 |
| FGE-10 | le refus d'avant (« doit être ≥ 0 ») | FGE-10 |
| FG-18 | la pièce en T | FG-18 |
| FG-19 | le sommet coté au hasard du bruit ; le repère de la formule | FG-19, FG-19 |
| FGE-11 | le message d'avant | FGE-11 |

Ce qui n'a pas été fait, et pourquoi : la colonne « Nom du cas » du fichier « Cas (.csv) » (FGE-04 : le libellé de la
colonne « Colonne » porte désormais le nom ; ajouter une colonne change le format du fichier) ; un minimum pour la
largeur du châssis (FGE-03 relève 12,5 cm accepté : la valeur à exiger est un choix) ; le moteur embarqué du site
(`site/web/moteur/moteur.zip`) est à reconstruire, avec le nouveau fichier `beton/fondation_grue/lits.py`.


## 11. Les nombres, les phrases et les repères (décision du bureau du 19/12/2026)

Une saisie se relit telle qu'elle a été saisie ; une grandeur a UNE écriture, la même à l'écran et dans la note ; aucun
repère interne (cellule du classeur, « le module ») n'entre dans une phrase que l'utilisateur lit.

- **La saisie relue telle que saisie.** Les efforts saisis des formules (P1, P2, P, Hh, Hs, M : `formules.SAISIS`)
  s'écrivent tels que saisis (« 65,125 T », jamais « 65 T » ni « 65.125 T »). Le moteur NOMME le côté d'une comparaison
  qui est une saisie (`formules._verif(…, saisie=…)` : le pas des étriers, la capacité du pieu) ; l'écran et la note
  écrivent le côté CALCULÉ avec les décimales qui l'en départagent (`api_web/commun.ecart`) : « pas 150,2 ≤ pas max
  150,4 mm », jamais « pas 150 ≤ pas max 150 mm ». Deux valeurs que six décimales ne séparent pas s'écrivent égales, aux
  décimales de leur ligne (`decimales_relation`, 24/12/2026).
- **Une grandeur, une écriture** (`beton/fondation_grue/nombres.py`). `exacte` pour ce qui se déduit exactement d'une
  saisie (d = h − enrobage : « 832,3 mm » partout, dans la formule de Ω comme dans l'écart E7) ; `metres`, la copie
  NOMMÉE de `commun.metres`, pour une abscisse (le maximum du moment, « x = 0,955 m ») ; `resultat` pour un résultat
  (M max,éq « 943 kN·m », Ω « 3 777 mm² », les milliers à l'espace fine). Une formule nomme l'écrivain de ses grandeurs
  (`fx["ecritures"]`, `formules.ECRITURES`) : la substitution les écrit par lui. Les « {x:g} » du moteur — les cotes
  nues de la géométrie, les schémas, l'export, l'ouvrage, « pieu rentré de e = 18,4 cm » — passent par
  `acier.ecriture.saisie` (la virgule, les milliers, le signe « − »). La hauteur utile au centre de gravité de DEUX lits
  (l'écart E17) est une moyenne pondérée, CALCULÉE : un résultat au dixième de mm (`resultat(dG, ND_HAUTEUR)`,
  « 632,1 mm »), jamais l'écriture d'une valeur exacte (« 632,069 mm »).
- **Les milliers des termes** (étape 5, décision du bureau du 23/12/2026) : « RA,max = (1 004 × (6 + 0,45) …) = 1 057,8 kN »,
  comme le tableau des charges — les termes d'une formule restaient collés (« 1004 ») à côté de résultats groupés ; le kit
  les groupe (`acier.substitution.fmt`), `ecriture.relire` les relisait déjà. Dans la note, les arguments d'un max se séparent
  par « ; » (`ndc_pdf/riche.arguments`) : « max(69/3 ; 34/3 + …) », comme « max(|M_max| ; |M_min|) » de la même page.
- **Le symbole et son indice d'un tenant** : R max, RA max, RB max, M max, M max éq, V max, Ω inf, Ω étriers sont des
  constantes de `ecarts.py`, l'indice attaché par une espace insécable ; un message replié ne les sépare plus.
- **Aucun repère interne dans une phrase.** La cellule du classeur reste dans la colonne de la comparaison qui nomme la
  source (« classeur C119 ») ; elle sort de la prose des écarts. « Le module » devient « le calcul » (« Le calcul est
  celui du classeur… ») ; une note d'une autre version se dit « enregistrée par une version plus récente du site ».
- **Rien de coupé en silence** : le pied et la légende du plan de la note se replient en entier (ils étaient tronqués à
  deux et trois lignes ; mesuré : deux lignes au plus).
- **Un refus répète la saisie** par l'écrivain de la saisie et du signe (`beton/refus.py`) : « (reçu −20) »,
  « 5 000,5 hors du domaine (0 à 5 000) », « une valeur non finie » — jamais « -20.0 » ni « nan ».

- **Deux côtés calculés se lisent par leurs nombres** (Traitement du 22/12/2026, constat de relecture « calcul » 2 ; la
  règle « jamais a < a ») : sans saisie nommée, une comparaison écrit ses deux côtés à la précision de leur unité, ou
  plus quand elle les écrirait égaux sous une relation stricte — « néc. 203,4 > posé 203,2 mm² », jamais « néc. 203 >
  posé 203 mm² » (`api_web/fondation_grue.decimales_relation`) ; la sollicitation majorée du pieu et sa limite de même.
- **La colonne « Cellule » d'un contrôle du site** (hors classeur : « lit inférieur ≤ largeur entre les étriers »)
  écrit « — » à l'écran et dans la note (`fondation_grue.cellule`, une source) ; l'écran écrivait « None », la note une
  case vide (constat de relecture « écritures » 3).
- **Les niveaux de l'ouvrage** s'écrivent avec le signe « − » (« Niveau du dessus des poutres : −0,50 m », T2).
- **Le contrôle K4.3 de la note FGE-05** (P10) ne charge plus la règle du point des gardes : la note FGE-05 est un
  document du corpus, que la garde des notes (`tests/test_point_decimal_notes.py`) juge par la règle commune, son
  registre vidé de la grue au Traitement ; `tests/test_note_fondation_grue.py` garde les quatre écritures d'avant,
  nommées (« 89.43 », « 700.5 », « 75.5 », « 18.4 »).

Contrôles : `tests/test_saisies_beton.py` (la comparaison, les formules, les écrivains, le repli des messages) et
`tests/test_note_fondation_grue.py` § 2 bis (l'exemple FGE-05 : d « 832,3 », x « 0,955 », M max,éq « 943 », Ω
« 3 777 », chacun écrit au moins deux fois et d'une seule façon). Chacun rougit quand on retire sa correction.

## 13. Une pièce trop longue pour l'entredistance de ses pieux (audit croisé du 24/12/2026)

**Le défaut.** La longueur de la semelle et celle de la poutre primaire se saisissent jusqu'à 3 000 cm. Au-delà d'une
certaine longueur, le poids des porte-à-faux rend le moment en travée négatif ; la hauteur calculée (cellules C172 et
C93) est la racine de ce moment, et l'écran répondait « ValueError : math domain error ».

**La règle.** La saisie refuse la pièce, avec sa phrase : « semelle : longueur trop grande pour l'entredistance des pieux
(le poids des porte-à-faux rend le moment en travée négatif ou nul, ce que le classeur ne calcule pas) » — « poutre
primaire : … » de même. Le refus vaut aussi pour l'entredistance ou une charge qu'on diminue, et pour une note relue d'un
fichier. Aucune clause : c'est la statique du CAS B du classeur, M = P·[(s + e)/4 − c/8] + pp·[L·(s + e)/4 − L²/8] > 0
(c = 0 pour la poutre primaire). Le code : `classeur._en_travee` (C63, C120), appelée par `entree.normaliser` dès que
L > 2·(s + e) — en deçà, le moment est toujours positif et rien de plus n'est calculé.

**L'effet mesuré.** Aucun résultat ne change ; la dernière longueur qui se calcule, au centimètre :

| Entredistance des pieux | Semelle (classeur BASE) | Poutre primaire (classeur à 8 pieux) |
|---|---|---|
| 120 cm | 1 309 cm | 1 392 cm |
| 150 cm | 1 485 cm | 1 552 cm |
| 160 cm | 1 540 cm | 1 602 cm |
| 200 cm | 1 748 cm | 1 795 cm |
| 300 cm | 2 207 cm | 2 228 cm |

**Ce qui reste hors du calcul du classeur** : le moment négatif au droit des pieux, sous le poids des porte-à-faux. Il
dépasse la part que couvrent les armatures supérieures du classeur (25 % de Ω inf pour la semelle, 40 % pour la poutre
primaire) à partir de L = 631 cm (BASE), 787 cm (Greenwood) et 912 cm (8 pieux) ; les longueurs de ces trois classeurs
vont de 240 à 270 cm.

Contrôle : `tests/test_fondation_grue_pieces_longues.py`. Il refait la limite à la main, puis tient la relation générale :
la plus petite et la plus grande valeur acceptées de chaque champ des trois schémas, et 510 fondations tirées à graine
fixe, se calculent toutes ; ce que la saisie refuse, elle le refuse en français.

## 14. Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **σ'_b, σ'_v0** : un symbole avec une prime porte son indice (`commun.symb_math`) — « √(M_max/(μ·b·σ'_b)) » se lisait avec son tiret bas.
- Plus de mention d'un module ni d'un fichier dans les textes (la colonne « classeur » et ses cellules restent : elles comparent au
  classeur, par nature) ; les refus répètent la saisie telle que tapée.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.
