# Joint de continuité par éclisses boulonnées (poutre–poutre)

*03/12/2026 — huitième configuration du module « Assemblages métalliques » du site. Elle n'existe QUE sur le site :
l'écran Streamlit ne la propose pas (`acier/registre.py`, état « site »).*

Deux poutres en I ou en H du **même profilé**, sur le **même axe**, raboutées par des **couvre-joints** boulonnés sur
les semelles et deux **éclisses** boulonnées sur l'âme. Le joint transmet N, V et M. Ce n'est ni un faîtage, ni un
changement de section, ni un joint à platines d'about.

## 1. Les fichiers

| Rôle | Fichier |
|---|---|
| Données, valeurs par défaut, champs visibles | `acier/assemblages/poutre_poutre/eclisses/entrees.py` |
| Modèle mécanique (section, partage des efforts, groupe de boulons d'âme) | `…/eclisses/modele.py` |
| Résistance des plats (traction, compression, bloc) | `…/eclisses/pieces.py` |
| Vérifications et leurs substitutions imprimées | `…/eclisses/verifs.py`, `formules.py` |
| Calcul d'ensemble, géométrie, Tableau 3.3, classement | `…/eclisses/moteur.py` |
| Prédimensionnement | `…/eclisses/predim.py` |
| Dessins (élévation, plan, coupe, efforts) | `…/eclisses/schemas.py` |
| Note PDF | `…/eclisses/note.py` |
| Export texte, synthèse, libellés | `…/eclisses/texte.py`, `synthese.py`, `notation.py` |
| Banc de comparaison | `tests/bancs_assemblages/eclisses.py` (les exemples que l'écran charge : `…/eclisses/exemples.py`) |
| Écran du site (rubriques, résultats, fenêtres, exemples) | `api_web/assemblages_continuite.py` |

Le moteur ne charge que la bibliothèque standard. L'écran ne calcule rien : il choisit parmi ce que le moteur nomme,
compose les phrases et formate les nombres.

## 2. Les données

- **Poutres** : profilé de la bibliothèque (I ou H) ou personnalisé (h, b, t<sub>w</sub>, t<sub>f</sub>, r) ; acier
  S235, S275, S355 ou personnalisé ; **jeu** g entre les abouts.
- **Couvre-joints de semelle**, réglés ensemble ou semelle par semelle (« semelles identiques » : Oui / Non) :
  disposition **extérieur** (un plat, un plan de cisaillement), **intérieur** (deux demi-plats sous la semelle, un
  plan) ou **extérieur + intérieur** (deux plans) ; épaisseurs, largeurs, acier ; **2 ou 4 files** de boulons,
  **1 à 8 rangées** par côté ; pinces e<sub>1</sub> (bout du plat), e<sub>1,b</sub> (about de la poutre), entraxe
  p<sub>1</sub>, écartement w des files, p<sub>2</sub> (quatre files). La longueur du plat est **déduite** :
  L = 2·(e<sub>1,b</sub> + (n − 1)·p<sub>1</sub> + e<sub>1</sub>) + g.
- **Éclisses d'âme** : toujours deux (deux plans de cisaillement) ; épaisseur, hauteur, acier ; **1 à 8 rangées**,
  **1 à 5 colonnes** par côté ; p<sub>1</sub>, p<sub>2</sub>, e<sub>2,b</sub> (about), e<sub>2</sub> (bord).
- **Boulons** : diamètre, classe, plan de cisaillement dans le filet ou non ; catégorie **A** (non précontraints),
  **B** (sans glissement en service) ou **C** (sans glissement à l'ELU), avec μ et k<sub>s</sub>. Un μ entre 0,5 (la plus
  grande valeur du Tableau 3.7) et 1 est admis, et le joint le dit : « essais à fournir » (EN 1993-1-8 §3.9.1).
- **Efforts** : un tableau de **combinaisons** (1 à 12), chacune avec son nom, N (traction +), V et M à l'axe du
  joint. M > 0 tend la semelle inférieure. Une note neuve en porte deux — une gravitaire et une de soulèvement — pour
  couvrir les deux signes du moment. Le calcul les range par leur **rang**, jamais par leur nom ; une combinaison ajoutée
  prend le premier « ELU n » libre, et deux noms égaux s'écrivent avec leur rang (« ELU 3 (n° 2) »). Un effort vide ou
  illisible dans une note relue (« 88 kN ») n'est pas un effort nul : le joint est « À corriger », le champ nommé.
- **Options** : moment de chaque section (§3.2), fourrure, pièce exposée (Tableau 3.3), vérification en service
  (§5), coefficients partiels (γ<sub>M0</sub> = 1,00 ; γ<sub>M1</sub> = 1,00, ANB ; γ<sub>M2</sub> = 1,25 pour les
  boulons et, réglable à part, pour les sections nettes ; γ<sub>M3</sub> = 1,25 ; γ<sub>M3,ser</sub> = 1,10), règles
  du prédimensionnement.

## 3. Le modèle

### 3.1 Le partage des efforts

C'est celui de la note du bureau, que le guide SCI P398 (§4.1) admet comme la variante **prudente** : la part de
flexion de l'âme n'est pas retirée aux semelles.

- Les **semelles** reprennent **tout** le moment : F<sub>f</sub> = ±M/(h − t<sub>f</sub>) + N·(1 − A<sub>w</sub>/A)/2.
- À l'**axe du joint**, les abouts ne se touchent pas : seuls les **plats** passent. L'effort F des couvre-joints se
  calcule donc avec LEUR bras z = min(h − t<sub>f</sub> ; vrai bras des plats) — F = ±M/z + N·(1 − A<sub>w</sub>/A)/2
  (équilibre de la coupe, EN 1993-1-8 §2.5) :
  - des plats dehors, ou dehors et dedans d'épaisseurs égales : z = h − t<sub>f</sub>, la règle du guide (SCI P398 §4.2),
    prudente ;
  - des demi-plats **intérieurs seuls** : z = h − 2·t<sub>f</sub> − t<sub>p,i</sub> (moins deux fourrures s'il y en a) ;
  - dehors et dedans, le plat du dehors plus mince : z = h − t<sub>f</sub> − (t<sub>p,i</sub> − t<sub>p</sub>)/2 ;
  - deux semelles différentes : z = z<sub>sup</sub> + z<sub>inf</sub>, les distances des plats à l'axe de la poutre. L'effort
    normal se partage alors par la règle du levier — N·(1 − A<sub>w</sub>/A)·z<sub>inf</sub>/(z<sub>sup</sub> + z<sub>inf</sub>) en
    haut, ·z<sub>sup</sub>/(z<sub>sup</sub> + z<sub>inf</sub>) en bas — : par moitié, un N centré laisserait un moment à l'axe.
    Deux couvre-joints extérieurs d'épaisseurs différentes aussi ; d'épaisseurs égales, c'est exactement la moitié.

  F est l'effort des couvre-joints, de leurs boulons et du bloc que ces boulons arrachent à la semelle. La semelle
  elle-même garde h − t<sub>f</sub>, au droit de sa dernière rangée : la poutre y est entière, et son effort s'écrit
  F<sub>f</sub>. L'écran et la note gardent ces deux noms, F<sub>p</sub> = |F|/2 pour un jeu de plats quand il y en a dehors
  et dedans, F<sub>i</sub> pour un demi-plat.
- L'**âme** reprend l'effort tranchant V, sa part élastique du moment M<sub>w</sub> = M·I<sub>w</sub>/I (comptée
  une seconde fois : c'est le côté sûr), le moment d'excentricité V·e (e : de l'axe du joint au centre du groupe de
  boulons) et sa part de l'effort normal N·A<sub>w</sub>/A.
- L'effort normal se partage au prorata des aires, les congés comptés avec les semelles (SCI P398 §4.3 étape 1 ;
  SSB05, annexe A).
- Les **boulons d'âme** d'un côté forment un groupe élastique : chaque boulon reçoit V/n, N<sub>w</sub>/n et la
  part du moment du groupe proportionnelle à sa distance au centre (inertie polaire Σx² + Σy²). Le boulon vérifié
  est le plus chargé ; l'écran et la note donnent l'effort **signé** de chaque boulon.

### 3.2 Le moment de chaque section

Le moment varie le long du joint : M(x) = M + V·x. Les **boulons** d'un côté transmettent l'effort des couvre-joints à
l'**axe** du joint. Les **sections** (semelle au droit de sa dernière rangée, âme et éclisses au droit de leur
colonne) prennent le moment qui règne **là**, du côté défavorable. L'option « Moment de chaque section » (Oui par
défaut) le commande ; sur « Non », tout est pris à l'axe — c'est ce que fait la note du bureau.

### 3.3 Ce que la vérification ne couvre pas

La résistance des poutres elles-mêmes (flexion, effort tranchant, déversement, voilement), la flexion hors du plan,
le second ordre, la raideur du joint dans l'analyse, la fatigue, le serrage. L'écran l'écrit au pied des fenêtres de
calcul.

## 4. Les vérifications à l'ELU

Chaque ligne imprime sa formule, les valeurs remplacées, le résultat et sa référence. Les suffixes « sup. » et
« inf. » apparaissent quand les semelles diffèrent.

| Pièce | Vérification | Référence |
|---|---|---|
| Boulons de semelle | Cisaillement (joint long : β<sub>Lf</sub> ; fourrure : β<sub>p</sub>) | EN 1993-1-8 Tableau 3.4 ; §3.8 ; §3.6.1(12) |
| | Glissement (catégories B et C) | EN 1993-1-8 §3.9.1 |
| | Pression diamétrale — semelle, couvre-joint extérieur, demi-plats intérieurs ; une seule rangée et un seul plan : F<sub>b,Rd</sub> ≤ 1,5·f<sub>u</sub>·d·t/γ<sub>M2</sub> | EN 1993-1-8 Tableau 3.4 ; §3.6.1(10) |
| Couvre-joints | Traction (section brute et nette) | EN 1993-1-1 §6.2.3 |
| | Compression, avec le flambement entre boulons | EN 1993-1-1 §6.2.4 ; EN 1993-1-8 Tableau 3.3 note 2 ; EN 1993-1-1 §6.3.1.2 |
| | Rupture de bloc : le pire des contours (bande centrale, rives, bandes entre les files), chacun avec la part de ses boulons | EN 1993-1-8 §3.10.2 |
| Semelles | Traction, section nette | EN 1993-1-1 §6.2.3 |
| | Rupture de bloc : les mêmes contours, sauf la bande centrale que l'âme retient | EN 1993-1-8 §3.10.2 |
| Boulons d'âme | Cisaillement (2 plans), boulon le plus sollicité | EN 1993-1-8 Tableau 3.4 ; §3.8 ; SCI P398 §4.3 étape 2 |
| | Glissement (2 surfaces) | EN 1993-1-8 §3.9.1 |
| | Pression diamétrale — âme, éclisses (interaction des deux directions) | EN 1993-1-8 Tableau 3.4 ; MSB Part 5 §3.2 |
| Éclisses d'âme | Cisaillement — section brute, section nette | SCI P398 §4.3 étape 5 ; EN 1993-1-1 §6.2.6 |
| | Rupture de bloc | EN 1993-1-8 §3.10.2 ; MSB Part 5 §3.2 ; SCI P398 §4.3 étape 5 |
| | Contraintes — section nette à la première colonne | EN 1993-1-1 §6.2.1(5) |
| | Flexion + effort normal — section brute au centre du groupe | SCI P398 §4.3 étape 5 |
| Âme | Cisaillement — section nette au droit des trous | usage du bureau (côté sûr) |
| | Contraintes — section nette au droit de la dernière colonne | EN 1993-1-1 §6.2.1(5) ; usage du bureau |
| | Rupture de bloc sous la traction : le pire des contours entre les rangées (les semelles retiennent les rives) | EN 1993-1-8 §3.10.2 |

**Géométrie** : pinces et entraxes du Tableau 3.3 (EN 1993-1-8). Les minima toujours ; le maximum d'entraxe
min(14·t ; 200 mm) toujours, y compris l'écartement des files dans le couvre-joint ; le maximum de pince 4·t + 40 mm
seulement pour une pièce exposée. S'y ajoutent les impossibilités de montage : boulons sur le congé, demi-plat
intérieur dans le congé, éclisses dans les congés, rangées hors des éclisses, éclisse contre un demi-plat intérieur.
Une géométrie refusée rend l'assemblage « Non conforme » quel que soit le taux.

**Une pièce sans résistance** (section nette négative, pression diamétrale négative dans une géométrie impossible)
est comptée à un taux infini, jamais à zéro.

**Avis** (non bloquants, ils mettent la note « sous réserve ») : boulons non précontraints dans des trous à jeu — le
joint peut glisser ; couvre-joints plus faibles que la semelle ; couvre-joint plus large que la semelle ; résistance
du joint inférieure au quart de celle de la poutre (SCI P398 §4.3 étape 6).

### Le classement du joint

M<sub>j,Rd</sub> est le moment, sans N ni V, sous lequel la plus chargée des vérifications de semelle atteint 100 %, dans
les deux sens du moment : la résistance des boulons, des couvre-joints et des blocs × z, celle de la section nette de la
semelle × (h − t<sub>f</sub>). La fenêtre Géométrie nomme la limite du sens le plus faible, celui qui donne
M<sub>j,Rd</sub>. En catégorie **C**, le glissement des boulons (n·F<sub>s,Rd</sub>) et les sections nettes à
f<sub>y</sub> (N<sub>net,Rd</sub>) en font partie : ce sont des limites à l'ELU. En catégorie B, le glissement est une
limite de service : il n'y entre pas. Il est comparé à M<sub>pl,Rd</sub> de la poutre : joint **à pleine résistance** ou **à
résistance partielle** (EN 1993-1-8 §5.2.3). Modèle prudent : la part de l'âme est négligée. Le joint de la note du bureau
vaut 96,7 kN·m, soit 37 % de M<sub>pl,Rd</sub> : partiel.

## 5. La vérification en service (option)

Usage du bureau, hors norme : sous les efforts de service (efforts ELU divisés par le rapport ELU/ELS, 1,4 par
défaut), la contrainte des couvre-joints, des semelles (section nette), des éclisses et de l'âme (Von Mises) reste
sous f<sub>y</sub>/1,5. Les lignes forment une pièce « Service » dans le résultat. En catégorie B, le glissement est
vérifié sous ces mêmes efforts de service.

## 6. Le prédimensionnement

« Proposer » cherche, pour chaque diamètre, une disposition **vérifiée par le calcul complet** : une disposition de
départ, puis la retouche que désigne la vérification qui gouverne (une rangée, une colonne, une épaisseur). Deux
parcours : les rangées d'abord, puis les colonnes d'abord si le premier n'atteint pas le taux cible. Une solution
garde les efforts, le profilé, les aciers et la disposition choisie des couvre-joints. Au moins deux rangées par
semelle. La file la plus proche de l'âme laisse passer la rondelle hors du congé et garde 1,2·d<sub>0</sub> au bord
intérieur des demi-plats. Les cotes sont des multiples de 5 mm ; un boulon qui ne loge qu'au millimètre est essayé si
aucun autre ne convient.

Le classement met en tête les diamètres courants (M16 à M24) au taux cible, sans réserve, avec le moins de boulons.
Quand rien ne convient, l'écran nomme le meilleur joint essayé et ce qui y bloque ; si c'est la poutre (semelle en
section nette, âme percée), il propose « Profilés qui conviennent ». Quand l'assemblage saisi est refusé, le résultat
s'ouvre sur « À corriger » : chaque défaut de géométrie avec sa retouche vérifiée, ou la solution qui garde les boulons
choisis et la conseillée.

## 7. L'écran

Sept rubriques : Assemblage · Poutres · Couvre-joints de semelle · Éclisses d'âme · Boulons · Efforts ELU · Options.
Quatre vues : **Élévation**, **Plan**, **Coupe**, **Efforts** (cinq quand les semelles diffèrent : un plan par
semelle). Les dessins se manipulent : une cote se tape, une pièce mène à son champ ou à son sélecteur, « + » et « − »
règlent les rangées. La vue Efforts montre l'effort des couvre-joints de chaque semelle et la flèche de chaque boulon
d'âme, pour la combinaison la plus chargée ou celle que l'on choisit (« Efforts dessinés »).

Le résultat porte une ligne par pièce, une ligne par combinaison (ses efforts, la vérification qu'elle charge le plus,
son taux), la résistance du joint et la géométrie. La fenêtre « Boulons d'âme » donne le tableau signé des efforts
par boulon. Les mêmes fonctions, champs et résultats existent au PC, à la tablette et au téléphone.

## 8. La note PDF

Le gabarit des autres assemblages (bandeau, tableaux, formules, conclusion, plan de principe), sur trois pages :
le **calcul** (dessins, hypothèses, un tableau par pièce, les combinaisons, le Tableau 3.3) ; les **efforts dans les
boulons** (dessin, tableau signé, coupe) et les **formules avec leurs substitutions** ; le **plan de principe** à
l'échelle. Une page de suite s'ouvre quand les formules obligatoires — la dimensionnante, les non satisfaites, la
plus chargée de chaque pièce — ne tiennent pas. L'option « sans les taux » retire tout pourcentage.

## 9. La validation

`tests/bancs_assemblages/eclisses.py` rejoue quatre sources ; l'écran les propose en exemples
(`acier/assemblages/poutre_poutre/eclisses/exemples.py`).

| Source | Ce qui est comparé | Résultat |
|---|---|---|
| Note de calcul du bureau — HEA 280 S235, N = 0, V = 88 kN, M = 22,88 kN·m, 28 M20 8.8 | les dix taux et le maximum | neuf taux à l'arrondi près ; un point ouvert (§12) |
| SCI P398 (2013), annexe D, exemple D.1, feuilles 1 à 12 (p. 129-140) — joint d'une poutre 457 × 191 × 67 UKB S275 | 22 valeurs | concordantes ; trois écarts expliqués |
| SCI P358 (2014), §6.9, exemple 3, feuilles 1 à 10 (p. 217-226) — joint de poteau sans contact | 10 valeurs | concordantes ; un arrondi de la source |
| Steel Buildings in Europe, Single-Storey Steel Buildings, Part 5, annexe A (p. 5-54 à 5-77) — membrure IPE 330 tendue, catégorie C | 11 valeurs | concordantes ; trois erreurs d'impression de la source |

Les écarts expliqués, tels que le banc les écrit :

- P398, feuille 5 : 16,6 imprimé pour 150 × (0,07 + 0,085/2) = 16,875 kN·m ; les valeurs suivantes en héritent.
- P398, feuille 8 : la rupture de bloc est évaluée avec quatre rangées alors que le joint en a trois — 1020 kN
  imprimé, 799 kN avec les trois rangées déclarées.
- P398 retire la part de l'âme du moment des semelles (1 − I<sub>w</sub>/I = 0,811) ; l'outil donne tout le moment
  aux semelles. La ligne compare la valeur de l'outil multipliée par 0,811.
- P358 : β<sub>p</sub> arrondi à 0,77 (0,766) — 105 kN imprimé, 103,8 kN pour l'outil.
- SSB05 : 84,54 imprimé pour 84,84 kN ; le couvre-joint de 14 mm évalué avec l'épaisseur de la semelle (90,32 kN
  imprimé, 109,96 kN) ; 826,24 imprimé pour 864,24 kN.

Les deux exemples britanniques sont rejoués avec leur acier (BS EN 10025-2, annexe britannique) et leurs coefficients
partiels pour comparer les valeurs imprimées. Chargés à l'écran, ils sont recalculés avec le tableau 3.3 de l'ANB et
les règles de la maison : le verdict peut différer de celui de la source.

Les suites : `tests/test_eclisses_moteur.py` (moteur, équilibre des efforts, signes, géométries dégénérées,
prédimensionnement, banc), `tests/test_api_web_eclisses.py` (écran, saisie, dessins, note ; chaque donnée du cadre
change le dessin, le résultat, les propositions ou la note — aucun champ mort) et, avec les sept autres
configurations, `tests/test_note_assemblages.py`, `tests/test_api_web_assemblages.py`,
`tests/test_dessin_assemblages.py`. Le harnais navigateur (`site/web/verifier_site.js`, pièce « assemblages ») joue
le joint aux trois formats.

## 10. Hypothèses et interprétations

1. Les semelles reprennent tout le moment (§3.1). SCI P398 permet de leur retirer la part de l'âme ; ce n'est pas
   fait. Conséquence : un joint peut être refusé par la section nette de la semelle alors que le calcul du guide
   l'accepterait.
2. La part de moment de l'âme M·I<sub>w</sub>/I est quand même donnée aux boulons d'âme : elle est comptée deux fois.
3. Les sections prennent M + V·x par défaut (§3.2). La note du bureau prend le moment de l'axe partout : sur son
   exemple, « sections tendues » passe de 11 % à 15,7 %.
4. Pression diamétrale des boulons d'âme : interaction quadratique des deux directions (MSB Part 5 §3.2), chaque
   direction avec ses propres pinces.
5. Maximum d'entraxe du Tableau 3.3 appliqué partout, pièce exposée ou non — la convention des autres assemblages du
   site.
6. Cisaillement de l'âme en section nette et vérification en service : usages du bureau, sans référence normative.
   Ils sont nommés ainsi dans la colonne des références.
7. Le seuil du quart de la résistance de la poutre est un avis, pas un refus.
8. Sous un effort normal, chaque semelle est vérifiée SEULE : elle reçoit N·(1 − A<sub>w</sub>/A)/2 (les congés
   avec les semelles) et résiste par son rectangle net (b − n·d<sub>0</sub>)·t<sub>f</sub>. SSB05 vérifie la section
   ENTIÈRE (N ≤ A<sub>net</sub>·f<sub>y</sub>/γ<sub>M0</sub> : 94 % sur son exemple). Pièce par pièce, le même
   exemple sort à 108 % avec l'acier de la source et à 114 % avec le tableau de l'ANB (f<sub>u</sub> = 470 MPa) :
   chargé à l'écran, il est « Non conforme » là où la source conclut que le joint convient. Côté sûr.
9. Boulons de semelle : **2 ou 4 files**, par paires de part et d'autre de l'âme (le cahier des charges évoquait 1 à
   5 files : une file impaire tomberait sur l'âme). Rangées : 1 à 8 ; colonnes d'âme : 1 à 5.
10. Diamètres M12 à M36, classes 4.6 à 10.9 : la bibliothèque du site, plus large que la liste du cahier des charges.
11. Pas d'export texte : le site n'en offre pour aucun assemblage. La note PDF et le fichier .stab sont les exports.

## 11. Les corrections du second audit (24/12/2026)

Un second audit a recalculé le joint depuis la norme. Chaque correction est gardée par un contrôle de
`tests/test_eclisses_moteur.py` (§ 23 à 31) : l'état qui l'a montrée, puis la relation générale balayée sur le catalogue
ou sur des joints tirés au sort ; retirée, elle fait rougir son contrôle. La note du bureau et les trois exemples publiés n'en
changent aucun taux publié.

| Ce qui était faux | La règle | Effet mesuré |
|---|---|---|
| Couvre-joints **intérieurs seuls** : l'effort des plats au bras h − t<sub>f</sub>, qui n'équilibre que 72 à 90 % du moment | Équilibre de la coupe à l'axe du joint, EN 1993-1-8 §2.5 : F = M/z, z = min(h − t<sub>f</sub> ; vrai bras des plats) (§3.1) ; M<sub>j,Rd</sub> au même bras | HEM 200 S355, 2 × 77 × 40, M = 144 : 98,1 % « Conforme » → 147,2 % « Non conforme » ; 2 × 77 × 25, M = 172 : 94,8 → 127,5 % ; HEB 200, M = 78 : 98,6 → 117,7 %. Prédimensionnement « Intérieur » : 2 solutions sur 13 dépassaient 100 % en vrai, plus aucune |
| Même cause : N partagé par **moitié** entre des plats à des distances différentes de l'axe — dehors d'un côté et dedans de l'autre, ou deux plats dehors d'épaisseurs différentes | Équilibre des moments à l'axe : la règle du levier (§3.1). À la même distance, la moitié, comme avant | HEM 200 S355, plat dehors de 20 en haut, 2 × 77 × 40 dedans en bas, N = 1 800 kN : 96,4 % « Vérifié » → 125,0 %. HEA 160, plats dehors de 10 en haut et 40 en bas, N = 600 kN : 98,6 % « Conforme » → 107,0 % |
| **Une seule rangée** de boulons par côté et un seul plan de cisaillement : la pression diamétrale sans son plafond | Recouvrement simple, EN 1993-1-8 §3.6.1(10), éq. (3.2) : F<sub>b,Rd</sub> ≤ 1,5·f<sub>u</sub>·d·t/γ<sub>M2</sub>, une rondelle sous la tête et une sous l'écrou. Rien ne change à deux rangées ou à deux plans | HEA 200, plat 200 × 8, 2 M20 8.8, M = 31 : 91,5 % « Conforme » → 124,6 % ; IPE 300, plat de 8, 2 M20 10.9, M = 52 : 93,5 → 130,0 %. Le prédimensionnement ne propose jamais une seule rangée |
| Deux combinaisons de **même nom** (ajouter, retirer, ajouter ; deux noms longs coupés au 40<sup>e</sup> caractère) : leurs taux et leurs efforts se mélangeaient | Rangées par leur rang (§2) | Trois « ELU 3 », V 88, 15 et 185 : la ligne V 15 disait 97,4 % (vrai : 8,9 %), l'en-tête et la note écrivaient V 15 comme « la plus chargée », le tableau des boulons 6,22 kN pour 68,04 vérifiés → chacune à sa place. Le verdict, lui, était juste |
| M<sub>j,Rd</sub> en **catégorie C** sans le glissement ni N<sub>net,Rd</sub> : jusqu'à 5,5 fois trop grand, l'avis « sous le quart de la poutre » absent | EN 1993-1-8 §3.4.1(1)c et §3.9.1 (F<sub>v,Ed</sub> ≤ F<sub>s,Rd</sub> et N<sub>net,Rd</sub> à l'ELU), §5.2.3. M<sub>j,Rd</sub> = le moment qui porte la plus chargée des lignes de semelle à 100 % (§4) | Note neuve en catégorie C : 96,7 kN·m (37 % de la poutre) → 4 × 32,9 × 0,257 = 33,8 kN·m (13 %), et l'avis sort ; exemple SSB05 : 150,6 → 145,6 kN·m. Aucun taux de vérification ne change ; en catégorie C, le prédimensionnement ajoute les rangées qui lèvent cet avis (note neuve, M22 : 2 → 4 rangées par côté) |
| Même cause, dans les **mots** : F, devenu l'effort des couvre-joints, encore appelé « effort de la semelle » ; le bras z attribué au guide ; z' et F<sub>p</sub> jamais définis ; F écrit aussi pour un demi-plat | Un nom par grandeur : F, F<sub>f</sub>, F<sub>p</sub>, F<sub>i</sub> (§3.1). Dans une fenêtre de calcul, un nom d'effort ou de distance a une valeur et une ligne qui la donne | HEM 200, M = 144 : F = 1 108 kN (couvre-joints, bras 130) et F<sub>f</sub> = 738,5 kN (semelle, bras 195) portaient le même nom dans la note. Aucun nombre ne change |
| Fenêtre Géométrie : « … limitée par » nommait la limite sous M > 0, même quand M<sub>j,Rd</sub> vient de M < 0 | La limite du sens qui donne M<sub>j,Rd</sub> (§4) | HEA 280, plats de 10 en haut et 20 en bas, 5 rangées : 157,2 kN·m « limitée par compression », qui en donne 169,1 → « traction – couvre-joint extérieur (semelle supérieure) » |
| **Rupture de bloc** : des contours manquaient — à quatre files, les deux bandes entre les files (couvre-joint extérieur, semelle) ; sous une traction N, les deux rives des éclisses d'âme et les bandes de deux rangées (éclisses, âme) | EN 1993-1-8 §3.10.2(2) : le pire de tous les contours du groupe, chacun avec la part de ses boulons. Un contrôle les énumère tous | HEA 300, plat 300 × 8, 4 files (95 ; 55) × 2 rangées M16 8.8, M = 128 : 422,3 kN pour 463,8, 98,1 % « Conforme » → 109,8 % « Non conforme ». Sous N, la ligne du bloc d'âme monte (jusqu'à 2 fois) sans jamais gouverner sur 1 500 joints tirés ; exemple SSB05, éclisses : 47,8 → 53,7 % (à l'écran, avec l'acier du site : 50,4 → 55,6 %) |
| Un **effort illisible** dans une note relue (« 88 kN », vide, NaN) lu 0 sans un mot | Une valeur absente n'est pas un zéro : la combinaison n'est pas calculée (alerte bloquante du moteur), l'écran demande le champ et la note n'est pas produite, comme pour tout autre champ (§2) | Joint neuf, V illisible : « Conforme » 23,7 % (vrai : 50,3 %) → « À corriger » ; M illisible : 45,7 % → « À corriger » |
| Coefficient de frottement μ entre 0,5 et 1 (catégories B et C) : admis sans un mot | EN 1993-1-8 §3.9.1(1) : μ vient du Tableau 3.7 (0,5 au plus) ou d'essais. L'avis des six attaches, une seule source (`acier/assemblages/frottement.py`) | « μ au-dessus du Tableau 3.7 (0,5) : essais à fournir ». Aucun taux ne change |
| Fenêtres de calcul : quatorze mots écrits comme des symboles (« section n<sub>ette</sub> », « les deux r<sub>ives</sub> ») | Un mot s'écrit comme un mot, un symbole garde son indice | Vu en regardant les fenêtres au téléphone et au PC : rien d'autre à reprendre, aucune valeur coupée |
| **Prédimensionnement** avec des demi-plats intérieurs : « aucune solution », « aucun boulon ne loge », alors que l'écran vérifie un joint | La file s'écarte pour garder 1,2·d<sub>0</sub> au bord intérieur du demi-plat (§6). Tout joint que l'écran vérifie avec un boulon et une disposition que la recherche essaie est trouvé, ou battu : contrôlé sur chaque profilé du catalogue | IPE 360, dehors et dedans, M = 72 : rien → M16 (88 %), M20 (76 %), M22, M12. HEM 200 S355, dedans, M = 170 : rien → M22 (94 %), M20, M24. S235 sous 0,3·M<sub>pl</sub>, dans chacune des deux dispositions : 21 profilés sur 90 sans solution → 5, les IPE 80 à 160 où rien ne loge. Couvre-joints extérieurs seuls : mêmes listes, un M12 en plus sur l'IPE 160 |

## 12. Points ouverts

- **Éclisses d'âme : 49,2 % calculé, 47 % dans la note du bureau.** La page de la note qui détaille cette ligne
  n'a pas été lue. Il faut cette page pour trancher ; d'ici là la ligne reste « Point ouvert » au banc.
- **Variante moins prudente du guide** (part de l'âme retirée aux semelles) : un choix de modèle, à décider par le
  bureau. Non appliquée.
- **Moment de chaque section** : « Oui » par défaut (plus sévère que la note du bureau). À confirmer.
- **Membrure tendue (N seul)** : la vérification semelle par semelle est plus sévère que celle de la section entière
  (§10, point 8). Vérifier la section entière, comme SSB05, est un choix de modèle. Non appliqué.
