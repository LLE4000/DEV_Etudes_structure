# La suite du chantier du site — plan priorisé

*Établi le 09/11/2026 au soir, à la demande de l'ingénieur (« dis-moi c'est quoi la suite… je vais te lancer pendant
la nuit »), à partir d'une relecture de `docs/site/REFONTE_ETABLI.md`, `BIBLIOTHEQUES.md`, `DALLES_FUSION.md`,
`DEFAUTS_STREAMLIT.md`, des docs des moteurs et de l'historique git ; les points de sécurité ont été revérifiés dans le
code. Ce fichier est un PLAN : il se met à jour à chaque lot (une ligne faite se raye avec son commit), il ne remplace
ni les docs des modules ni les tests.*

## Décisions de l'ingénieur du 09/11/2026 (soir, réponse à ce plan)

- **S1** (cisaillement de la poutre au lit 1) : on NE CHANGE PAS. C'est la pratique du bureau (hauteur de la barre moins
  l'enrobage). Gardé en REMARQUE, à revoir peut-être plus tard ; pas de message rouge.
- **S2** (choix de profilé : V–M, flambement) : plus tard.
- **S3** (renfort de la direction secondaire) : corriger — il se pose sur sa nappe, comme la base.
- **Nappes empilées** : plus d'option. Les nappes se posent TOUJOURS l'une sur l'autre, anciennes notes et fichiers
  Streamlit importés compris (la comparaison avec les anciennes valeurs Streamlit n'a plus cours).
- **S4** : la note PDF de la dalle se fait SUR LE SITE et dit les chiffres du site.
- **Notes PDF** : les notes PDF qui existent (Streamlit) passent sur le site pour tous les modules qui en ont une.
- **Accueil** : la carte de la bibliothèque devient étroite et haute (deux rangées), les modules de la famille à sa
  droite.
- Les autres questions (§ 4) restent en suspens.

## Fait la nuit du 09 au 10/11/2026 (intégration, branche `integration-nuit-0911`, sur 55f83c0)

- ~~S3 et « plus d'option » des nappes~~ : 7d7da99 (nappes toujours l'une sur l'autre, anciennes notes et imports Streamlit
  compris, avis d'ouverture ; renfort secondaire sur sa nappe), regel de la photo « dalle » à part : 1264711 (aucun
  chiffre gelé ne bouge), relecture : 0641c23.
- ~~S4, la note PDF de la dalle sur le site, aux chiffres du site~~ : 53be686 (api_web/note_dalle.py), branchée par
  l'intégration f319a7a.
- ~~Les notes PDF de Streamlit sur le site~~ : garde-corps, soudures, charges sur plancher fee5966 (relecture 10fdbb7) ;
  assemblages 397aef7 (relecture 70d3f23) ; branchées par l'intégration f319a7a (bouton sur TOUTE page, compacte ou
  non ; paquet de la note relevé sur une note riche de chaque module ; numpy avant la note) et contrôlées dans le vrai
  navigateur aux trois formats ab0c057 (harnais, filtre « note_pdf »).
- ~~Accueil : la bibliothèque étroite et haute, les modules à sa droite~~ : d5bbf71, relecture 030c82d.
- Site reconstruit (pages, paquets du moteur et de la note) : f93bdb8. Référence (gel) : 239 OK, seul regel celui de la
  photo « dalle » (1264711, raison : décision de l'ingénieur du 09/11).

## Fait ensuite, deuxième vague de la nuit (intégration, même branche `integration-nuit-0911`, sur 915cba7)

- ~~S5, la nappe secondaire sur un renfort principal plus épais~~ : c33dfd1 (la couche secondaire, base et renforts S3,
  repose sur la couche principale la plus HAUTE de son lit de contact : `api_web/dalle_positions.lit_contact`, axe
  saisi jamais déplacé ; moteurs `beton/` non touchés), relecture e81dda3 (une couche principale AUTOMATIQUE est
  toujours du lit : sans elle, sous une base principale saisie plus bas que son axe automatique, le renfort sortait du
  lit et la nappe le traversait encore, A_s,req 13,4 % trop bas). Mesures, A_s,req secondaire avant → après : 3 Ø12 sur
  treillis Ø10, 430,1 → 459,8 mm² (+6,9 %) ; 3 Ø25, 430,1 → 493,8 (+14,8 %) ; CSP h 25 avec 4 Ø20, 577,2 → 607,2
  (+5,2 %, la nappe passe NON CONFORME) ; deux renforts +7,1 % ; prédalle, faces supérieures +6,1 %. A_s,req ne baisse
  jamais (513 couples base × renfort ; 3 000 dalles aléatoires de la relecture) et aucune face principale ne bouge ;
  aucun chiffre gelé ne bouge (239 OK, sans regel). La relecture l'a dit « bloquant » pour un défaut OUVERT et
  PRÉEXISTANT (S6, § 1) ; intégré quand même : S6 date de FUS3/FUS4, S5 ne l'introduit pas et ne l'aggrave pas (chiffres
  principaux identiques avant et après, secondaire jamais plus bas) — S5 est strictement plus sûr. La prédalle aux
  faces inférieures n'est pas empilée (question 11, inchangée).
- ~~Notes PDF : le garde-corps qui refusait sa note, l'indice à deux sources~~ : f9e911a (la grille de 240 états du
  garde-corps figée AVANT de toucher au générateur), df6a8ea (l'identification imprimée est TOUJOURS celle de la note du
  site, six modules ; une PAGE DE SUITE pour le garde-corps qui déborde), regel distinct des photos « soudures » et
  « plancher » fb7508a (les trois champs d'identification quittent l'écran ; aucun chiffre ne bouge), relecture 4431348
  (la page de suite passe enfin par les conditions du navigateur : relevé du paquet de la note et sonde). Les 154 notes
  qui tenaient en deux pages donnent les mêmes octets PDF ; les 86 refusées sortent en trois pages, rien de perdu.
- ~~Bibliothèque Acier (BIB5)~~ : 6ce57e7 (rubriques Profilés, Nuances, Boulons ; aucune valeur recopiée ; le Catalogue
  des profilés est masqué de l'accueil, sa page et ses notes restent servies), relecture b60804d (Nuances, 40 < t ≤ 80 mm :
  f_u et f_vw,d disent leur domaine t ≤ 40 mm — f_vw,d s'affichait 8,5 % trop haut pour une paroi S355 épaisse, sans le
  dire ; « < » échappé).
- Site reconstruit (pages dont `bibliotheque-acier.html`, paquets du moteur et de la note) : 6ae211b. Référence (gel) :
  239 OK ; seul regel de la vague : fb7508a (identification, aucun chiffre). Sur cet état : `python3.12 lancer_tests.py
  --tout` 117/117 suites vertes, 9 034 OK, 0 échec (589 s sur 4 processus) ; harnais COMPLET sans filtre (port 8771)
  2 317 OK, 0 KO (992 s), après les filtres touchés (nappes, module:dalle, formats:dalle, module:predalle, note_pdf,
  telecharger, bibliotheque, pilote, accueil : 624 OK, 0 KO). Captures regardées : accueil PC, tablette, téléphone
  avec les deux bibliothèques ; Bibliothèque Acier (profilés PC et téléphone, nuances tablette) ; coupe S5 PC et
  téléphone (nappe X au contact au-dessus du renfort Y Ø20, « sur renfort Y ») ; première page de deux garde-corps
  autrefois refusés (U + cumul + montant soudé, ELS ; panneau L + cumul + platine, Eurocode) et leur page 3, et la
  note de trois garde-corps téléchargée dans le navigateur ; une note de soudures d'indice C (avant : « indice 0 »).

## Fait ensuite, le lot des petits chantiers (même branche `integration-nuit-0911`, sur 06299b2, 10/11/2026)

Demande de l'ingénieur : « fais-les tous en un seul lot ». Un commit par chantier (ou groupe), chacun avec son test
vu rouge sans sa correction ; moteurs et générateurs de note non touchés.

- ~~1 à 4 — ouvrir un calcul n'écrit rien (TOUS les modules) ; rouvrir une note sans la modifier ne change pas sa date ;
  l'indice réel au lieu de « Brouillon » (« Non enregistrée » pour la provisoire) ; `?note=` vers une note absente~~ :
  eb0a647 (carte de l'accueil = lien ; « Enregistrer comme note… » sur toute page, aux trois formats ; « Nouvelle note »
  reste le chemin nommé ; une note absente le dit avec « Importer .stab », rien n'est créé ; filtre « ouverture » du
  harnais). Décision écrite : `REFONTE_ETABLI.md`, révision du 10/11/2026.
- ~~5 à 7 — dalle : nom de plus de 60 caractères coupé à la relecture avec un avis ; la dalle CSP dit ce qui n'est pas
  vérifié (flèche, fissuration), à l'écran et dans les observations de la note PDF ; l'avis d'ouverture d'une ancienne
  dalle vu au téléphone dès l'ouverture~~ : 410a00e, regel de la photo « dalle » b5581c1 (texte du périmètre, aucun
  chiffre).
- ~~8 — accueil de 701 à 1 360 px : la carte de la bibliothèque sur deux rangées, l'icône au-dessus du titre~~ : eeb29f5
  (captures 820, 1 024, 1 180, 1 280, 1 440 regardées).
- ~~9 — 44 px au doigt, tablette et téléphone~~ : bc112de (le harnais « formats » a trouvé trente rouges au premier
  passage — segments pleins coupés, nom de la dalle à la tablette paysage, sélecteur hors écran, « Ouvrir » à 42 px —
  corrigés avant le commit ; voir son message).
- ~~10 — `X-Robots-Tag: noindex, nofollow` sur tout le site~~ : 91378c3 (`_headers` ; `serveur_local.py` l'applique —
  il lit `_headers` au démarrage : un serveur local déjà lancé doit être relancé pour le servir).
- 11 — rangement : ~~les styles de l'ancienne arborescence~~ (e043d15 : `.et-pt…`, `.et-arbre-h` retirés de
  `css/etabli.css` et `css/modules/dalle.css` ; vérifié d'abord : les établis compacts ne la rendent plus ; le retrait
  avait emporté une règle vivante — « + Lit », « + Section » à 26 px au téléphone —, le harnais « formats » l'a trouvé,
  rétablie et gardée par un test : 950aefc) ;
  ~~la précision sur les tubes formés à froid~~ (daa5bcf : `docs/acier/PROFILES.md` § 7, la largeur plate
  (b − 2·r_o)/t, plus petite que (b − 3t)/t de 1 à 3 sur les 233 tubes EN 10219 ; 7, 9, 29 et 27 tubes changent de classe
  en S235, S275, S355, S460 ; la doc et le test se tiennent). NON FAIT, faute de preuve ou de cible : `renommer()`,
  `[data-renommer]`, `etabli_compact.arbre(compact=False)` et le repli de la poutre de `js/compact.js` RESTENT — le module
  Prédalles (enregistré, servi par le routeur, gelé, testé) rend encore l'ancienne arborescence ; « la copie en double
  dans le code de la dalle » et « le test manquant des bulles d'aide » sont INTROUVABLES dans `docs/site/*.md` (ni ces
  mots, ni l'historique git, ni les autres copies du dépôt) : rien n'a été inventé (question 14).
- ~~12 — pied de poteau, « Ancrages … information 108 % » sous « Conforme »~~ : 2ca6264 et 5a958dc, regels de la
  photo « assemblages » 3283eff et c497ba2. Ce n'est PAS un défaut de calcul ni de verdict (§ 1, examiné) : c'est
  le périmètre « EC3 seul ». Une ligne d'information ne porte plus de taux (« hors verdict », gris, sans jauge) ; le béton
  d'ancrage dit « hors périmètre » (le mot plus long, « hors périmètre « EC3 seul » », se coupait au PC : vu sur la
  capture) ; le chiffre reste au dixième dans la fenêtre de la pièce et dans la phrase d'information (« à 107,7 % — non
  satisfait »). Captures du cas à 454 % regardées au PC, à la tablette et au téléphone.
- Site reconstruit (pages, paquet du moteur) : 42f4df2. Référence (gel) : 239 OK ; regels du lot : b5581c1
  (dalle), 3283eff et c497ba2 (assemblages), affichage seul, aucun chiffre. Suites ciblées (sur le dernier état des sources) : test_site_web 274,
  test_api_web_modules 363, test_api_web_dalle 136, test_api_web_dalles_fusion 78, test_note_dalle 43,
  test_etabli_compact 26, test_api_web_poutre 111, test_api_web_predalle 103, test_api_web_assemblages 160,
  test_api_web_assemblages_pied 93, test_profiles_catalogue 29, test_reference_refonte 239 — 0 échec. Harnais (port
  8771, filtres) : pilote 62, ouverture 92, enregistrement 130, bibliotheque 215, module:dalle 57, module:assemblages
  25, telecharger 24, note_pdf 104, formats 1 614 OK et 6 KO (les « + Lit » à 26 px, ci-dessus : corrigés, puis
  formats:poutre, formats:dalle, formats:predalle, module:assemblages et pilote rejoués sur la construction finale,
  0 KO). `lancer_tests.py --tout` et le harnais complet ne sont PAS rejoués (le coordinateur). Le serveur local du
  port 8771 n'envoie `X-Robots-Tag` qu'une fois relancé (il lit `_headers` au démarrage).
- Relecture adverse du lot (10/11/2026) : suites ciblées et mutations annoncées rejouées (toutes rouges sans leur
  correction, vertes avec ; les comptes du lot retrouvés) ; parcours propres (un établi ordinaire ouvert depuis sa
  carte, modifié, quitté par l'accueil, rouvert, rangé : la note est là, la valeur aussi ; `?note=` absent ; une dalle
  au nom de 72 caractères ; l'accueil à 820, 1 024, 1 280, 1 440 et au téléphone). Deux défauts d'AFFICHAGE trouvés et
  corrigés, aucun chiffre touché : ~~l'en-tête « JUSTIFICATIONS (n) » des fiches de la poutre sans style (parti avec
  l'ancienne arborescence, e043d15)~~ : 1b83725 ; ~~à la tablette, le nom de la note serré à 110 px (1 px pour la
  poutre à 1 180 px)~~ : 3a8277a (REFONTE_ETABLI.md, révision « relecture »). Restent OUVERTS, préexistants :
  une saisie suivie AUSSITÔT d'un départ de la page (sans Entrée, sans attendre le calcul) est perdue (mesuré sur les
  soudures) — l'écriture suit la réponse du moteur, avant comme après le lot, et rien ne garde la sortie ; au PC à
  1 280 px, la poutre coupe son nom (103 px vus pour 124 ; 110 avant le lot) ; à la tablette, le lien « maison » du
  fil fait 14 px de haut (le rail porte la même cible à 44).

## Fait ensuite, le module Cornières refondu (même branche `integration-nuit-0911`, sur 030757a, 10/11/2026)

Demande de l'ingénieur (10/11) : reprendre son classeur Excel « Dimensionnement cornières » comme référence, les
colonnes organisées comme la poutre (données, dessins, résultats), la note PDF, la cornière vers le bas (son classeur)
ET vers le haut (modèle mécanique reconstruit, pas un simple retournement), et ses jeux par trois positions de la
charge. Décisions écrites AVANT le code : `docs/acier/CORNIERE_DECISIONS.md` (221c9ed, révisée f286a79 : l'enveloppe des
jeux, l'idée de l'ingénieur généralisée — charge à X ± dx, ancrage à Y ± dy, neuf combinaisons, chaque grandeur garde
la plus défavorable et dit laquelle gouverne ; quatre vues utiles, la vue « section seule » supprimée). Quatre lots en
chaîne (moteur → schémas → écran ‖ note → intégration), puis deux relectures adverses ; l'ancien modèle « lame »
(`acier/corniere` d'avant, l'écran Streamlit) n'est plus reproduit par le site (`DEFAUTS_STREAMLIT.md`, lignes Cornières).

- ~~Moteur~~ : 7524b77 — `acier/corniere/{entree,statique,moteur}.py` sur la feuille P8 (deux configurations A/B, deux
  modes historique/équilibre, enveloppe des 1/3/9 combinaisons, S1–S4, maxima du congé, section nette en B, ancrages ELS
  et ELU séparés, L_eff = min(L ; a + 2·Xe), diagrammes continus, formules avec les cellules du classeur, comparaison des
  modes, garde P1). Le cas de contrôle (L 120×120×15, S355, 42,76 kN, X = 75, Y = 85) rend M1…M4 et 88,8621 % en section 3
  à 1e-9 ; les 93 formules de P8 codées telles quelles dans le test face au moteur sur 240 saisies.
- ~~Schémas~~ : dcffa9e (kit de dessin : `data-sel`, styles) et 5f76a9e — `acier/corniere/schemas.py` : coupe cotée à
  l'échelle (trois positions de la charge, ancrage ± dy, pivot ou contact, bras du mode, sections 1–4), moments (trois
  courbes et l'enveloppe par aile), contraintes (t(s), σ_éq, taux, le maximum réel dans le congé repéré), élévation
  (ancrages, efforts, largeur d'appui, L_eff) ; `api_web/dessin_corniere.py` en couche mince.
- ~~Écran~~ : e6c3894 — `api_web/corniere.py` réécrit sur l'établi compact (état version 2 `{"cornieres", "actif"}`,
  quatre rubriques, chaque champ une pièce du dessin, verdict et trois blocs thématiques Sections / Ancrages /
  Comparaison, cinq fenêtres de calcul depuis les seuls termes du moteur, sélecteur des 233 cornières avec l'optimale,
  note v1 relue avec un avis) ; regel distinct fb5141e (raison dans les décisions § 7) ; filtre « corniere » du harnais.
- ~~Note PDF~~ : 68e4795 — `acier/corniere/{note,formules,methode}.py`, `api_web/note_corniere.py` : garde du site puis
  deux pages par cornière (calcul avec la coupe cotée, les quatre sections, les ancrages ELS/ELU, le récapitulatif ;
  détails et méthode avec les trois vues), page de suite au besoin ; parité pdftotext ↔ moteur, 1 017 formules
  ré-évaluées.
- ~~Intégration~~ : 9a34095 (`NOTE_PDF`, note riche, sept modules comptés, le harnais lit η à la précision du chip),
  0216684 (générés).
- ~~Relecture adverse de la mécanique~~ (recalcul indépendant : 3 971 égalités à 1e-9, enveloppe monotone sur 8
  statiques × 7 pas, catalogue 233 × A/B × 2 modes sans plantage, garde à Y = 43,547 mm, note sur quatre états neufs,
  mutations rejouées physiquement) : 1f5eddc (la parité de la note lit la ligne du bandeau — la mutation « η du bandeau
  pris sur S1 » survivait). Ses deux points ouverts corrigés ensuite : d78b6d6 (les textes du moteur à la virgule ;
  plus d'arrachement vers le bord en B, où l'effort du boulon va vers l'angle) et regel c5d2bee.
- ~~Relecture adverse de l'écran~~ (harnais six filtres, mesures dans les SVG, captures huit cas × quatre formats, clair et
  sombre) : 4c3b78c (le titre d'un bloc n'est plus mangé par un état d'en-tête trop long ; le nom du mode coupé) et
  regel fb049f5. Interrompue par un redémarrage du conteneur à la dernière étape ; son travail (modifications non
  commitées dans son arbre) a été relu et commité par le coordinateur.
- Dates : 8145944 (les lots sont du 10/11, pas du 11/11).
- Reste à confirmer par l'ingénieur à l'écran : dx = 20 et dy = 10 mm par défaut, R_ELU = 1,5·R comme valeur initiale,
  contact de compression au talon (y_c = 0). À trancher (CORNIERE_MOTEUR.md § 8) : en B le moment constant vaut
  R·(X′ − e/2) (les décisions écrivent R·(X′ − u_V), égal au défaut u_V = e/2) ; les maxima du congé restent hors verdict
  en historique (sinon le cas de contrôle rend 90,15 % et non 88,86 %) ; S420 absent des nuances du site ; une note v1
  relue pose ses défauts au prorata des ailes.
- Ouverts, affichage : les textes secondaires des diagrammes sous 13 px (graduations 10 px au PC, 7 à 9 px à la
  tablette portrait, le zoom de la toile les rattrape) ; le chip du verdict arrondit η à l'unité quand le bloc et la note
  donnent la décimale (brique partagée, tous les modules) ; dans la vue Contraintes, la 2ᵉ ligne du bloc du maximum peut
  toucher la ligne de base de « S1 : … ».
- Non fait, prévu par la demande : l'étape 4 (cornière longue, plusieurs ancrages, charges localisées, répartition
  justifiée, diagramme longitudinal), le maillage coloré (contraintes, déformée) et les cornières PRS (architecture
  prévue : `section()` isole la géométrie).
- Vérification finale (coordinateur) : site reconstruit ; `lancer_tests.py --tout` 119/119 suites, 9 254 OK, 0 échec ;
  harnais complet (port 8771) 2 588 OK et 1 KO, CLASSÉ « le harnais a trouvé » : le contrôle « l'état verrouillé des
  briques » charge `api_web.commun` avec le python3 du SYSTÈME (3.11) et le lot écran y avait écrit une f-string à
  antislash dans l'expression (Python ≥ 3.12 seulement ; Pyodide 3.13 et les suites 3.12 ne la voyaient pas) —
  corrigé 42ad8cc (sortie HTML identique à l'octet près, verrou dans `test_site_web.py` : 277 OK), puis formats:poutre
  128 OK et formats:corniere 117 OK rejoués ; suites touchées rejouées (commun 121, api_web_corniere 137, référence 244,
  modules 364). Captures regardées : coupe A et B au PC, vues Moments et Contraintes, coupe B au téléphone, note PDF
  (5 pages). Générés : 15fe358, e0dea86.

## Fait ensuite, la révision § 9 du module Cornières (même branche `integration-nuit-0911`, sur 703092f, 10/11/2026 au soir)

Demande de l'ingénieur (10/11 au soir, « en une seule intervention ») : la page 2 de la note en trois colonnes
graphiques (élévation et largeur efficace ; les moments dessinés SUR la cornière avec les trois courbes et l'enveloppe ;
un maillage de von Mises coloré, vert → orange à 100 % → rouge au-delà de 105 %), les paramètres des ancrages (nombre,
entraxe, type, profondeur, rondelles), le support (voile ou poutre avec ses limites, dessiné à l'échelle avec coupures),
les jeux par défaut dx = ±10 et dy = ±5, le choix ELS/ELU dans les hypothèses ; puis la page 1 resserrée (hypothèses
compactes, charge et ancrage en lignes) et la colonne de gauche de l'écran (volet de détails pour le catalogue, champs
visibles en saisie libre). Décisions écrites AVANT le code : `docs/acier/CORNIERE_DECISIONS.md` § 9 ; le détail dans
`docs/acier/CORNIERE_MOTEUR.md` § 14 (et § 10, 11, 12 révisés par les lots).

- ~~Moteur~~ : a41118d — `etat_limite` ELS/ELU (en ELU : f_y/γ_M0 avec γ_M0 = 1,0, τ = f_y/(√3·γ_M0), von Mises
  EN 1993-1-1 § 6.2.1(5), les chevilles reçoivent H/n et R/n, plus de 1,5 nulle part ; invariant prouvé taux(ELS, R) =
  taux(ELU, coef·R)), ancrages (entraxe vide = L/n, positions, refus aux minima de l'EN 1993-1-8 tableau 3.3, type,
  profondeur, rondelles ISO 7089 / 7093-1), support voile/poutre (refus si l'ancrage ou le contact sort de la poutre,
  distances aux bords), champ de von Mises (σ = M·ζ/W + N/A, τ = V/A, enveloppe maille par maille des combinaisons, le
  modèle du classeur et non des éléments finis), jeux 10/5 ; 115 contrôles, 35 mutations.
- ~~Schémas~~ : 923576f (kit : `style_prim`, six classes) et 82aae43 — coupe avec le support, l'ancrage (manchon,
  scellement hachuré, traversant avec écrou), la profondeur, les rondelles ; moments SUR la cornière (axes M = 0, trois
  courbes et enveloppe remplie, M1…M4) ; contraintes = maillage 48 × 8 par aile coloré par le taux, barre de couleur,
  maximum ◉ ; élévation avec les positions des ancrages (e₁ · s · … · e₁) et les coupures ; 193 contrôles.
- ~~Écran~~ : 5c70c4f, 2ea8561 (regel), c8a59aa, e37b5ac (γ_M0 « 1,0 », placeholders courts), e5031f3 (regel) — volet
  « Détails » du catalogue, ELS/ELU, entraxe, type, profondeur, rondelles, support ; 199 contrôles, 24 états, 23
  mutations ; harnais `module:corniere` 85 OK.
- ~~Note PDF~~ : 1e9df24, dc22572, 18ca8cc — page 2 DOMINÉE par les dessins (résumé de méthode en trois lignes, puis trois
  colonnes égales : élévation et largeur efficace, moments sur la cornière, contraintes de von Mises avec sa barre ;
  limites ≤ 3 lignes, références, cartouche ; 2 400–2 700 caractères hors cartouche au lieu de ≈ 6 500 ; jamais de page de
  suite), page 1 compacte (hypothèses en 7–8 lignes « libellé · valeur », charge et ancrage en 11 lignes, ELU : symboles,
  N_ELU/V_ELU seuls, conclusion « critère de von Mises, γ_M0 = 1,0 »), garde avec l'état limite ; le peintre du kit cale les
  textes à ancre `end` à droite (additif) ; 90 contrôles (17 états, 1 551 formules ré-évaluées, 10 mutations, sonde
  navigateur) ; intégration 5cb2f4e (légende des contraintes à la nouvelle échelle, le coin compté, trois cornières dans
  `construire.NOTES_RELEVE`).
- ~~Révision § 9.8~~ : f70b393 (regel f8ac262) — les remarques de l'ingénieur devant les captures : trois zéros à Y ± dy sur
  l'aile verticale (les courbes par position de l'ancrage), remplissage jusqu'à Mmax et Mmax écrit à gauche, échelle de
  couleurs bleu → orange → rouge, coin maillé (`maillage["coin"]`), barre graduée en N/mm² et en %, menu déroulant des
  233 cornières.
- ~~Révision § 9.9~~ : bb436b1 — la seconde remarque, devant les captures de § 9.8 : la barre de couleur arrêtée au maximum
  du maillage (sa valeur écrite ; 50/100/105 % seulement sous le maximum et sans superposition), les repères 1 à 4 hors
  du dessin (pointillé léger `sl` jusqu'au contour), le maillage deux fois plus fin (96 × 12 par aile, 12 × 12 dans le
  coin), le maillage dessiné DÉFORMÉ par la déformée élastique de la combinaison gouvernante calculée par le moteur
  (`maillage["deformee"]` : poutre, appuis du schéma statique, bloc rigide ; amplifiée à 10 % de haut, facteur écrit,
  contour d'origine en tirets) ; le modèle et ses limites écrits en § 9.9 des décisions.
- ~~Intégration~~ : 5cb2f4e, db4c08e (lot note : légende à la nouvelle échelle, coin compté, trois cornières dans la note
  riche, site reconstruit) ; après § 9.9 : 9fe3d3a (site reconstruit, photo de référence regelée — la légende de la vue des
  contraintes et les nombres du dessin, affichage seul). Sur l'arbre réuni : moteur 118, schémas 203, note 90, kit 52,
  module web 201, référence 21 OK ; harnais `module:corniere` 85, `formats:corniere` 117, `note_pdf` 119, `pilote` 63 OK,
  0 KO ; suite complète 119/119 suites vertes, 9 471 OK, 0 échec (706 s sur 4 processus).
- À confirmer par l'ingénieur à l'écran : γ_M0 = 1,0 (ANB) ; la profondeur 100 mm et une rondelle par défaut ; R_ELU =
  1,5·R comme valeur initiale en ELS ; les points de la section précédente (contact au talon, S420, moment en B).
- Non fait, et pourquoi : la déformée n'était d'abord pas faite (« seulement si disponible et justifiée ») — demandée
  expressément ensuite, elle l'est, avec son modèle écrit (§ 9.9 ; pas de critère de flèche) ; le dimensionnement automatique et
  les autres modules (hors demande) ; les ancrages restent sur une ligne horizontale (l'étape 4 — cornière longue,
  plusieurs lignes, charges localisées — reste à faire).

## Fait ensuite, le lot S4 : une application, un moteur (même branche `integration-nuit-0911`, sur 2fd6dd6, 10/11/2026)

Demande de l'ingénieur (10/11, après la mesure 7c38a02 qui montrait un redémarrage complet de Python à chaque écran) :
une application unique, navigation sans rechargement, chaque module dans ses fichiers, un moteur Python partagé qui
reste actif, modules chargés à la demande, ouverture préparée à l'approche d'une tuile, l'interface tout de suite sans
écran de chargement plein écran, les calculs inchangés et prouvés identiques. Conception écrite AVANT le code :
`REFONTE_ETABLI.md`, S4-D1 à S4-D10 (007c634) et C1 à C14 (ba7dcc6) ; la réalisation et ses écarts : même fichier,
« Le lot S4 réalisé ».

- ~~Registre paresseux~~ : 007c634 (`api_web/registre.module(clé)` ne lit que son fichier, une fois ; mêmes refus que
  `cles()`).
- ~~Construction, aperçus, version du site~~ (A1), ~~moteur partagé~~ (A2), ~~application et écrans montables~~ (A3),
  ~~harnais~~ (A4a), ~~filtre « demarrage »~~ (A4b) : réunis 0ea2647, 0911ba6, 0311c29, a2cd22c, 959ff87, 62f895b ;
  harnais à l'intégration bbbbcf4, a02512e ; une adresse en « .html » dans l'application 60a13a8.
- ~~Revue adverse~~ (5 angles, 40 constats, 38 confirmés, aucun écart de calcul) et ses corrections en deux vagues :
  moteur 6204e69, c077a9b ; navigation, fusion d8a11e5 ; écrans, fusion e5c43cc ; preuves, fusion 0c521f2.
- Mesure « après » : `mesures/2026-11-10_demarrage_apres.md`.
- Non fait, et pourquoi : la recette Safari (iPad, iPhone) se fait à la main, elle ne se prouve pas dans Chromium ;
  annuler/rétablir ne restaure pas ses piles si le moteur refuse l'état rendu (hors de la revue) ; l'instantané mémoire
  de Pyodide reste hors périmètre (D8).
- Après la mise en ligne (10/11 au soir) : une tablette Android restait sur « Chargement… » sans un mot (l'application
  n'avait monté aucun écran ; le téléphone, lui, marchait). Cause NON établie à ce jour (session de connexion expirée ?
  fichiers de deux versions pendant le déploiement ?). Ajouté : le FILET du démarrage — chaque page porte un message,
  montré par une animation CSS au bout de 12 s si js/app.js n'a monté aucun écran (body[data-montage] le cache), avec
  « Recharger la page » ; sans script ni fichier à charger. Gardé par `tests/test_site_web.py` et `demarrage:secours`
  (trois formats ; deux mutations rougissent : la règle qui le cache retirée, l'animation retirée).

## Fait ensuite, le lot Q : quatre modules refaits sur la norme — trois livraisons (même branche, sur 7bc200d, 10 et 11/11/2026)

Demande de l'ingénieur du 10/11/2026 : « fais bois, feu, taux, maturité ; vérifie les formules, tout n'était pas juste ;
pas grave si on n'a pas exactement la même chose que sur Streamlit ». La conception est écrite AVANT le code, sources
croisées : `docs/site/LOT_Q_QUATRE_MODULES.md` (c6ddb33, e5c30bd, 5b15dfc, d53f89c). Un module à la fois ; cette
première livraison en porte deux, et ce qui les relie aux poutres.

- ~~Poutres bois refait sur l'Eurocode 5~~ (flexion, cisaillement, appui, déversement, flèche instantanée et finale ;
  deux combinaisons ELU avec leur k_mod) : moteur cafb4b8, écran 5f5d319, 63e87e2, gel ae9b130, 0010900, docs 6007417.
  99 + 112 contrôles, 77 mutations. Trois cas recalculés à la main par l'intégrateur (note neuve, G seule qui gouverne,
  déversement) : mêmes nombres.
- ~~Taux d'armature refait~~ (un quantitatif qui ne sous-estime pas : barres bornées aux abouts, étrier de fermeture,
  talons, recouvrements, bordereau par repère et par diamètre, CSV) : moteur de80274, dessins 68b5eda, écran 1e51a8e,
  4b2c8e6, gel 9f87a02, docs f4253d2. 30 + 68 contrôles, 63 mutations. La poutre type : 85,8 kg/m³ (33 cadres de
  1,72 m, 88,25 kg, + 5 %), recalculée à la main.
- ~~Poutres béton armé : l'option « Taux d'armature »~~ (éteinte par défaut ; allumée, une longueur par section ; le
  taux ne va dans la note PDF que sur demande) : 2f4ee30, 1268b12, ec06859. Parité avec l'écran Streamlit rejoué sur
  99 sections.
- ~~« Détailler dans Taux d'armature »~~ (une poutre dimensionnée part dans le module détaillé, préremplie) : 4897194,
  494d9ad, contrôles 4002d34, 32a5c31, 938a664. Mécanique générale : `docs/site/MODULES_SITE.md` § 4 sexies.

Deuxième livraison, le même soir :

- ~~« Enrobages » dans la Bibliothèque, en deux onglets~~ (« Calcul » : le dessin du détail et la feuille terme par
  terme, durabilité puis feu ; « Tableaux » : le tableau entier de l'EN 1992-1-2 § 5, la case de la situation allumée ;
  poteaux au tableau 5.2a par défaut, formule (5.7) au choix avec la valeur du tableau en comparaison) : moteur e19bf47,
  anciens écrans corrigés c218093, état de vérification 375be08, gels b841f15, écran 625de00, harnais 74b05df, docs
  f42c55a. 231 + 135 contrôles ; les distances fausses d'hier (colonne μ_fi décalée des poteaux, étrier retiré d'une
  dalle, R 240 inventé) sont refusées par des mutations. Trois cas recalculés à la main par l'intégrateur (poutre R 90,
  poteau R 90 au tableau puis à la formule, dalle R 120) : mêmes nombres.

Troisième livraison, le 11/11/2026 — **le lot Q est complet** :

- ~~Maturité du béton refait sur la norme~~ (une DATE par objectif, à l'heure près, avec sa variante prudente ; le
  durcissement lu sur le bon de livraison ou sur le ciment ; la loi de température belge par défaut ; le gel avant
  5 MPa ; l'essai sur éprouvettes et le calage de la courbe ; le sélecteur de classe ; plus de numpy) : moteur 2e8b941,
  dessins 407b5ca, page compacte 1f40ddb, écran fdc9700, feuille 64acd83, cas et gel d0606ab, aide de la loi 9c28f0f,
  docs c96bad7, relecture des captures 70c9ed8 et 8c4aa2b. 208 + 81 contrôles, 46 + 7 mutations, dix-huit
  contre-épreuves des retouches. Trois coulages recalculés par l'intégrateur par une AUTRE méthode que le moteur (intégration numérique au
  1/20 000 de jour et dichotomie, face à la forme fermée) : hiver à 3 °C en béton rapide, relevé avec gel en loi
  (B.10), essai sur cube calé — mêmes nombres. Les trois défauts non conservatifs de l'ancien écran sont refusés par des
  tests (le seuil à la température MOYENNE : annoncé à 4,8 j, atteint à 7,23 j ; le premier jour compté en entier ;
  l'essai lu comme une résistance caractéristique).
- **Un invariant de la conception s'est révélé faux, et c'est écrit** (`LOT_Q_QUATRE_MODULES.md` § 2.6,
  `docs/beton/MATURITE_MOTEUR.md` § 3) : « la loi belge jamais plus rapide que (B.10) sous 20 °C » ne tient que de 0 à
  12,2 °C ; au-delà le tableau belge dépasse (B.10) de 1,5 % au plus. L'aide de l'écran disait « la plus prudente par
  temps froid » : elle dit maintenant ce qui est vrai (plus prudente que (B.10) ; un ciment au laitier durcit plus
  lentement au froid que le tableau).
- **Un défaut de franchise trouvé en jouant un cas d'hiver réaliste**, corrigé dans le moteur : pour un objectif DATÉ,
  l'échéance affichée (« 21 MPa atteints J + 28,4 ») pouvait tomber après le relevé — donc reposer sur des températures
  prolongées — sans que rien le dise (seul le jour prévu était regardé). Toute échéance affichée, nominale ou prudente,
  est maintenant signalée ; deux contrôles et deux mutations le tiennent (13bdcdc).
- **Ce que l'œil voit, mesuré** : la seconde ligne d'un résultat ne se replie pas ; sa place, lue au navigateur aux six
  formats, est de 313 px au PC (59 caractères). Trois lignes du module y étaient ou pouvaient y être coupées (« Jours »
  à quatre sources, l'essai sur cube, le gel en variante prudente) : raccourcies, et tenues par un contrôle. « Gel avant
  5 MPa » dit la date du premier gel et sur quoi il est jugé (minimale horaire, ou moyenne du jour).
- ~~Harnais « modules »~~ : le premier nombre d'un cadre Données peut être dans une rubrique repliée — le harnais suit
  (16f2c48) ; `module:age` s'arrêtait à 18 contrôles, il en joue 26.

À voir avec l'ingénieur après essai : au téléphone, l'onglet « Calcul » de la rubrique « Enrobages » ramène la page sur
la ligne c_nom après chaque
réglage (la règle de la bibliothèque : la case allumée se voit) ; avec quinze paramètres au-dessus, une bande de
résultat fixe en bas d'écran et aucun saut serait peut-être plus commode. La feuille de la formule (5.7), dix-huit
termes, défile dans son cadre au PC et à la tablette (c_nom reste visible dans la bande).

**À confirmer par l'ingénieur** (rien de bloquant, chaque choix est écrit et modifiable dans l'écran) :

1. Bois — la neige est classée « court terme » (k_mod 0,9) ; le texte de l'annexe belge n'a pas pu être lu ; le choix
   plus sévère serait « moyen terme » (k_mod 0,8).
2. Bois — limites de flèche par défaut L/300 (instantanée) et L/250 (finale nette) : ce sont les fourchettes de
   l'EN 1995-1-1, tableau 7.2 ; l'annexe belge n'a pas été trouvée.
3. Bois — k_cr = 0,67 pour le lamellé-collé aussi (le plus sévère des deux lectures).
4. Feu — dix cases (R 180 des tableaux 5.5 et 5.6, REI 30 et REI 180 du 5.9) ne sont recoupées que par du code
   publié : à relire sur la norme papier.
5. Maturité — le coulage d'ouverture est un « béton à durcissement moyen » (s = 0,439 : J + 10,7 pour 70 % de f_ck à
   20 °C) et non le ciment N de l'EC2 (J + 6,5) : le béton courant ici (CEM III/A 42,5 N LA) est « moyen » sur les
   bons de livraison, et le défaut doit être du côté sûr.
6. Maturité — les six valeurs du tableau belge (NBN B 15-400, « âge fictif ») viennent de deux sources concordantes :
   à relire sur l'édition 2024. Le prolongement jusqu'à 0 à −10 °C et l'absence de bonus au-dessus de 20 °C sont des
   choix du module, dits à l'écran.
7. Maturité — les délais minimaux de décoffrage par type de coffrage et les durées de cure de la norme belge ne sont
   PAS dans le module (leurs valeurs n'ont pas pu être relues) : à ajouter si le bureau fournit le texte.
8. ~~Maturité — pas encore de note PDF (le bouton reste « bientôt »)~~ : elle est faite le 30/12/2026
   (`docs/beton/MATURITE_MOTEUR.md` § 12).
9. Maturité — sans détail horaire, le gel est jugé sur la MOYENNE du jour (c'est dit sur la ligne) : une nuit peut geler
   sous une moyenne de + 1 °C. Faut-il une colonne « T min » dans le relevé saisi, pour juger le gel sur elle ?

## Fait ensuite, le catalogue des hourdis Ergon 2018 (même branche, sur d9fdb49, 11/11/2026)

Demande de l'ingénieur du 11/11/2026, avec le guide technique Ergon 2018 : « on peut prendre leur hourdis […] le MRd et
le VRd […] les dimensions […] ce sera Ergon, mais on mettra aussi des autres marques plus tard ». Référence :
`docs/beton/HOURDIS.md`.

- ~~Le catalogue transcrit~~ (7 profils SP 150 à SPZ 500, 53 variantes : M_Rd, V_Rd,c, M_Rd avec 50 mm de couche
  C30/37 ; dimensions, poids, section, mise en œuvre, coupes relevées) : f170478. Trois lectures du guide qui s'accordent
  (0 écart), trois erreurs du guide nommées, une empreinte qui garde les valeurs ; 87 contrôles, 17 mutations.
- ~~Charges sur plancher : les 53 types au menu~~, groupés par profil, valeurs reprises et modifiables ; P-17 révisée
  (M et V avec chape jugés séparément, épaisseur exigée) — Ergon ne publiant pas V_Rd,c avec chape, le tranchant reste
  jugé sur la valeur nue : 68ff13a. Le gel du plancher a été regelé avec sa raison (menu et vue Méthode ; aucun
  résultat changé).
- ~~La rubrique « Hourdis » de la Bibliothèque Béton armé~~ (coupe cotée, caractéristiques, tableau des variantes, la
  première qui suffit ★ pour M_Ed et V_Ed donnés, la Gamme et le profil le plus léger qui suffit) : 6522bc8, site
  630c92d ; harnais « bibliotheque » 263 contrôles aux quatre formats (la tablette avait rougi : le cadre défilait —
  d'où la coupe et les caractéristiques à gauche, le tableau à droite).
- ~~Les conditions du fabricant lues dans le catalogue~~ (feu, classe de conséquence, environnement, chevilles : elles
  étaient écrites dans l'écran, fausses pour la marque suivante) : 881b2aa, trois mutations qui rougissent.

**À confirmer par l'ingénieur** (rien de bloquant) :

1. ~~Un cas neuf de Charges sur plancher démarre sur la fiche générique~~ : **tranché le 11/11/2026** — il démarre sur
   le SP 200-4X du catalogue Ergon (`docs/beton/HOURDIS.md` § 6.1).
2. V_Rd,c avec couche collaborante n'est pas publié par Ergon : le tranchant est jugé sur la valeur nue (prudent). Si le
   bureau obtient la valeur du fabricant (« sur demande »), elle s'ajoute au catalogue et le moteur la prend.
3. M_cr, pression locale admissible sur la membrure et courbes de performance (charge utile selon la portée) ne sont pas
   publiés ou pas transcrits : la membrure reste « répartiteur exigé » ou « non vérifiée » (P-5). Les courbes sont-elles
   utiles (elles se transcriraient point par point) ?
4. ~~Saisie par mètre~~ : **fait le 11/11/2026** — la rubrique Hourdis lit et juge « par élément » ou « par mètre »
   (÷ 1,2 m, arrondi par défaut), et la fenêtre d'un élément de Charges sur plancher donne les deux lectures.

## Fait ensuite, la Bibliothèque « Autres » : poutres, plaques, sections (même branche, sur 7bd488d, 11/11/2026)

Demande de l'ingénieur du 11/11/2026 : « tu me crées la nouvelle bibliothèque du menu Autres […] le rectangle
Bibliothèque de même dimension qu'au-dessus […] trois choses que tu peux déjà intégrer ». Fait :

- **Hourdis** : un cas neuf de Charges sur plancher démarre sur le SP 200-4X ; la rubrique Hourdis donne M_Rd et V_Rd
  par élément ou par mètre de largeur (÷ 1,2 m, arrondi par défaut) — 07a5853.
- **La carte « Bibliothèque Autres »** à l'accueil, haute de deux rangées ; la page `bibliotheque-autres`.
- **Formulaire de poutres** (`rdm/poutres.py`) : cinq modèles (deux appuis, console, encastrée-appuyée, bi-encastrée,
  continue de 2 à 5 travées), quatre charges superposables (jusqu'à huit), schéma, réactions, V, M, flèche, section lue
  au curseur, profilé acier ou section bois des bibliothèques existantes, feuille formule → valeurs → résultat.
- **Plaques rectangulaires** (`rdm/plaques.py`) : charge uniforme, bords appuyés, encastrés ou libres — 26 combinaisons
  calculées (Lévy, superposition de Timoshenko), 55 refusées avec leur raison.
- **Section quelconque** (`rdm/sections.py`) : profilés du catalogue, plats, ronds, polygones ; déplacer, tourner,
  retourner, couper, évider ; centre de gravité, inerties, axes principaux, modules élastiques et plastiques.
- Détail, références, contrôles et limites : `docs/site/BIBLIOTHEQUE_AUTRES.md` (§ 8 pour l'état construit).

**Ce qui reste ouvert** (rien n'est caché à l'écran : chaque point y est dit) :

1. Plaques : charges autres qu'uniformes (ponctuelle, hydrostatique), bords libres hors solution de Lévy, plaques
   épaisses, grandes flèches.
2. Poutres : porte-à-faux d'une poutre sur appuis, poutre continue encastrée en bout, appuis élastiques, inertie
   variable.
3. Sections : centre de cisaillement, inertie de torsion et de gauchissement (non calculés) ; sections de plusieurs
   matériaux ; export du dessin (DXF).
4. Les trois outils ne s'enregistrent pas comme une note et n'ont pas de note PDF : l'adresse porte l'état (elle se
   partage) et « Imprimer la feuille » sort le papier.

## Fait ensuite, les projets, l'équipe et le journal d'activité (même branche, sur 50e85e7, 11/11/2026)

Demande de l'ingénieur du 11/11/2026 : « dans le menu principal, il y a Projets […] le nom du chantier […] très facile de
créer des projets, et des sous-projets […] Équipe […] nos initiales dans un rond […] un journal des activités […] sur la
page d'accueil, ça doit être très bien intégré ». Fait :

- **Le menu** : Projets et Équipe sont des pages (ils disaient « bientôt »), depuis toutes les pages et les trois formats.
- **Projets** : un projet = le nom du chantier, créé d'une ligne (accueil ou page Projets) ; des sous-projets ; les notes
  s'y rangent (ce sont les champs « chantier » et « dossier » qu'elles portaient déjà : rien à migrer) ; renommer,
  ranger, archiver, supprimer ce qui est vide.
- **Équipe** : se présenter une fois par poste (nom, initiales proposées — LLE —, e-mail facultatif), ajouter ses
  collègues ; les initiales (1 à 5) dans une pastille de couleur signent les notes et le journal.
- **Journal d'activité** : « LLE a créé la note Poutres R+1 · Réalex › Étude de la dalle », sur l'accueil, dans chaque
  projet et en entier sur la page Équipe.
- Détail, choix, données, contrôles et limites : `docs/site/PROJETS_EQUIPE.md`.

**Ce qui reste ouvert** (dit à l'écran) : tout est enregistré dans le navigateur — le partage entre les postes, les
invitations par e-mail, les rôles et la preuve de qui est qui viendront avec les comptes ; le préremplissage de l'e-mail
par l'adresse de connexion n'a pas été vérifié en production.

## Fait ensuite, les modules vérifiés et les détails de l'accueil (même branche, sur 6992ae0, 11/11/2026)

Demande de l'ingénieur : « quand un module est vérifié, un des administrateurs peut mettre vérifié […] on sait qu'on
pourra les utiliser sans se poser de questions et sans revérifier […] tous les petits trucs comme ça […] pour que la page
d'accueil soit complète, plus agréable aussi ». Fait :

- **Rôles** : Administrateur ou Membre ; le premier inscrit du poste est administrateur, il y en a toujours un, lui seul
  nomme les autres.
- **Modules vérifiés** : un administrateur déclare un module vérifié (page Équipe) ; la marque, avec son nom et la date,
  se voit sur l'accueil, dans le volet des modules, dans « Nouvelle note », dans la recherche et au pied du résultat du
  module. Elle vaut pour le calcul du jour : une formule, un coefficient ou une donnée change, elle tombe d'elle-même
  (« à revérifier »).
- **Accueil** : la recherche (modules, projets, notes ; Ctrl K), « Tout voir », la légende ; la pastille de la personne
  au pied de la barre de toutes les pages.
- Détail, choix, contrôles et limites : `docs/site/PROJETS_EQUIPE.md` § 8.

**Ce qui reste ouvert** (dit à l'écran) : c'est enregistré par poste, et un rôle est une déclaration sans mot de passe —
les comptes du bureau régleront les deux ; la note PDF ne dit pas encore si son module était vérifié.

## Fait ensuite, le module « Fondations de grues » (même branche, sur 311bb93, 11/11/2026)

Demande de l'ingénieur : un module « Fondations de grues » dans la partie Béton, à partir des quatre classeurs validés
par le bureau — « mêmes formules, mêmes hypothèses, mêmes arrondis » —, avec une vue en plan, « une poutre sur deux
appuis, le pieu qui se décale à gauche, à droite », les courbes de moment et d'effort tranchant et leur enveloppe, et un
export pour que le plan d'armatures se fasse dans AutoCAD avec RBAR. Fait, en deux commits :

- **L'étude et le moteur** (`c84aef0`) : les quatre classeurs lus feuille par feuille, chaque formule redémontrée,
  seize écarts relevés (`docs/beton/FONDATIONS_GRUE_ETUDE.md`) ; le moteur reproduit les 541 cellules calculées des
  quatre fiches et les grands tableaux à 10⁻⁹ près (`beton/fondation_grue`, `tests/test_fondation_grue_moteur.py`).
- **Le module du site** : trois schémas (8 pieux sur semelles ou contre une paroi de pieux sécants, 4 pieux en cadre,
  8 pieux sous poutres primaires à 45°), sur l'établi compact — six rubriques de saisie, la vue en plan redessinée à
  chaque saisie, un diagramme M et V par poutre et par semelle (une courbe par position de tolérance, l'enveloppe, la
  valeur du classeur en tireté), les résultats avec l'état que le classeur donne à chaque vérification, les fenêtres
  de calcul où chaque ligne porte sa cellule, les écarts signalés avec les deux chiffres.
- **L'export** : le fichier RBAR (les modèles de poutre que RBAR importe déjà, le type de pieu, l'implantation, le
  tableau des armatures), refusé tant qu'une vérification est « PAS OK » ; le plan de principe en DXF ; deux tableaux
  CSV ; « Contrôle » dit ce qui part, ce qui manque, ce qui bloque.
- Détail, preuves et limites : `docs/beton/FONDATIONS_GRUE.md`.

**Le harnais a trouvé** (corrigé avant la mise en ligne) : au doigt, le nom par défaut « Fondation de grue 1 » ne tenait
pas dans la ligne de l'élément et sa liste sortait de l'écran du téléphone — une fondation neuve s'appelle « F1 », comme
« V1 » pour une poutre. **Le test a trouvé** : la fenêtre des cas de la grue tombait quand aucun cas n'est symétrique.

**Ce qui reste ouvert** : la note de calcul PDF du module (lot suivant) ; les six questions posées au bureau sur les
écarts (étude § 11) ; RBAR ne lit pas encore d'un fichier la géométrie d'un élément, les étriers de renfort au droit
des pieux ni les perfos — ils partent dans le tableau.

**Écriture des formules corrigée (11/11/2026, après la mise en ligne).** En préparant la note PDF, la relecture des
fenêtres de calcul a trouvé trois écritures fausses sous des résultats justes : « × 10³ » imprimé « × 100 » (étriers et
cisaillement, quand la part de V intervient), « H_pied » écrit « H_πed » (perfos), un tiret pour le signe moins (« −P·e »
de la variante 4 pieux). Cause : la brique partagée des substitutions (jeton du facteur 1000 portant une lettre,
« pi » remplacé partout). Corrigée à la racine ; les autres modules qui l'utilisent (assemblages, cornières, soudures,
garde-corps) gardent des photos de référence identiques. En plus : les termes s'impriment à cinq chiffres
significatifs (« 1032,4 × 1,15 − … = 468,3 » se refait à la main), `beton/fondation_grue/ecriture.py` est l'écriture
commune de l'écran et de la note, et `tests/test_fondation_grue_moteur.py` relit la chaîne IMPRIMÉE de 1 236 formules
(8 mutations d'écriture vues). Photos de référence regelées avec la raison écrite.

**La note de calcul PDF du module (11/11/2026).** `api_web/note_fondation_grue.py` : la garde du site, puis par
fondation deux ou trois pages de calcul (hypothèses, données avec leur cellule du classeur, chaque formule avec sa
cellule, les verdicts du classeur, les écarts, le récapitulatif, la conclusion), une page de diagrammes M et V (les
positions de tolérance, l'enveloppe, ce que le classeur retient) et, en dernière page, le plan de principe à une échelle
normalisée avec les armatures choisies. Les blocs sont mesurés puis posés : jamais de page tronquée. La relecture a
trouvé et corrigé en chemin : l'étiquette « paroi de pieux sécants » qui sortait du dessin (lue coupée à l'écran), un
tiret pour le signe moins des résultats négatifs, les symboles de l'effort horizontal (H_s, H_hs, M_s partout) ; puis,
pages relues et calculs refaits à la main : la largeur « b » au droit du pieu (c'est le diamètre D), l'abscisse du
moment maximal de la poutre support (exacte, plus un point de grille), le signe du tranchant du classeur sur son
tireté, une graduation collée au titre de l'axe, l'origine des abscisses dite pièce par pièce, les accords de la
conclusion (« Contrôles … non respectés », « E7 × 2 »).
Preuves : `tests/test_note_fondation_grue.py` (61 OK, 21 mutations), `tests/test_fondation_grue_moteur.py` (39 + 8
mutations), `tests/test_api_web_fondation_grue.py` (52 mutations), le harnais `note_pdf` aux trois formats.

**Le fichier RBAR en version 2, et son contrat écrit (11/11/2026).** Le propriétaire fait travailler une autre
conversation dans le dépôt RBAR ; ce site lui fournit le fichier. `docs/beton/FONDATIONS_GRUE_RBAR.md` est le brief
qui lui a été remis : la demande (le plan d'armatures Greenwood comme référence, huit vues, chaque barre tracée jusqu'à
sa cellule du classeur), l'exigence de confidentialité (RBAR sera vendu : la fondation de grue n'y existe pas, c'est
le fichier du site qui porte tout), chaque paramètre exporté et un fichier d'exemple réel. La version 2 du fichier
ajoute les textes de la grue, l'enrobage, la charge maximale par pied et l'origine de chaque armature.
`tests/test_fondation_grue_contrat_rbar.py` lie le document au fichier (14 mutations). **Suite attendue** : le format
neutre que RBAR veut lire, à recevoir de sa conversation ; le site produira alors ce fichier-là.

**À la relecture du bureau** : une coquille du classeur est reproduite telle quelle, parce qu'elle est dans la cellule
G142 de la fiche — « Zone 3 = 1,12 N/mm² < τ << 1,68 N/mm² » (« << » pour « < »). À corriger dans le classeur si le
bureau le veut ; le module suivra.

## Fait ensuite, la remise en forme des sept modules restants (même branche, sur 15ad6a9, nuit du 11 au 12/11/2026)

**Demande de l'ingénieur (11/11/2026 au soir).** Sept modules gardaient l'établi d'avant : Garde-corps, Flambement,
Choix de profilé, Rigidité du sol, Soudures, Charges sur plancher, Assemblages métalliques. « Fais-les tous d'un coup…
Ça doit vraiment être ergonomique. Des fois, il y a trop de choses affichées : garde l'essentiel… Plus c'est mieux
remis en forme, plus c'est simple à relire et à améliorer. » Sans question, pendant la nuit.

**La règle du lot.** C'est une remise en FORME : aucun calcul ne change. Chaque module passe sur l'établi compact de la
poutre (`construire.ETABLI_COMPACT`, `api_web/etabli_compact.py`) :
- à gauche, la ligne de l'élément (son nom, la liste, copier, supprimer) et ses rubriques en accordéon, la dernière
  — les hypothèses, la méthode — secondaire ; les aides au survol de ⓘ, plus en paragraphes ;
- au centre, les vues, chacune sous son en-tête technique ;
- à droite, la tête, le verdict, puis des BLOCS de vérifications : chaque ligne dit ce qu'elle compare, en clair
  (« Flèche 7,01 ≤ 11,0 mm · cas 1 »), puis sa jauge ; elle ouvre son calcul ; chaque bloc a « tout le calcul ».

**Ce que le harnais a appris.** La colonne des données fait 340 px : deux champs par ligne n'y tiennent que sous des
libellés très courts. Sur la première capture du garde-corps, « 1 100 mm » se lisait « 1 10 ». Le harnais ouvre
désormais CHAQUE rubrique de ces modules et mesure que chaque valeur saisie se lit en entier dans son champ, et chaque
comparaison du résultat aussi (`verifier_site.js`, `lisibles`, liste `REFONTE_1111`).

**Module par module.**
- **Garde-corps** (`api_web/garde_corps.py`) : six rubriques (Garde-corps, Tronçons, Remplissage, Charges, Fixation,
  Hypothèses) ; deux blocs, « Profilés » (les pièces dont la section se choisit) et « Fixation » ; les noms des lignes
  dits en court (« Montant M2 », « Lisses (2) ») pour tenir avec la section et le taux ; un garde-corps neuf s'appelle
  G1 (comme C1, F1, P1 : le nom tient entier dans la ligne de l'élément sur tablette). Retiré de l'écran : le bloc
  « Dans cette note » (la liste est dans la ligne de l'élément), le champ Nom de la première rubrique, la phrase
  au-dessus du dessin (elle est dans la tête des résultats), les paragraphes d'aide (au survol). Preuves :
  `tests/test_api_web.py` (41 OK), la note PDF inchangée (`tests/test_note_garde_corps.py`), harnais `garde`,
  `module:garde_corps`, `formats:garde_corps`, `ouverture`.
- **Flambement** (`api_web/flambement.py`) : cinq rubriques (Barre, Effort et longueur, Flambement autour de chaque
  axe, Hypothèses) ; un bloc « Vérifications » de trois lignes — chaque axe (« N_Ed 500 ≤ N_b,z,Rd 794,0 kN · courbe
  c », avec sa longueur de flambement) et la section (le profilé s'y choisit) ; l'en-tête de chaque vue porte le
  profilé, L, la longueur de flambement et la courbe de chaque axe, et l'effort N_Ed dans la bande. Retiré de l'écran :
  le bloc « Dans cette note », le champ Nom, la phrase au-dessus du dessin, le statut de la note quand elle n'a qu'une
  barre (le verdict le dit) ; le sens de chaque plan de flambement est passé au survol de ⓘ. La copie d'une barre
  s'insère juste après elle. Aucune valeur affichée n'a disparu (`tests/test_reference_refonte.py`, refigé avec sa
  raison : seule la fenêtre de calcul change de nom, `fl` → `s0`). Preuves : `tests/test_api_web_flambement.py`
  (200 OK, dont le § 13), harnais `module:flambement`, `formats:flambement`.
- **Choix de profilé** (`api_web/profil.py`) : quatre rubriques (Efforts, Profilés comparés — l'acier y est rangé avec
  les familles, le filtre et le profilé retenu —, Instabilités, Hypothèses) ; un bloc « Vérifications » : la ligne du
  profilé retenu d'abord (il s'y choisit ; sa masse et le plus léger qui tient : « 51,2 kg/m · plus léger : HEA 220,
  50,5 kg/m »), puis chaque vérification (« |M_y,Ed| 60 ≤ M_y,Rd 100,0 kN·m »). La sélection en chiffres n'est plus un
  tableau de trois faits : ce qui est comparé et ce qui tient est la première ligne du bloc et de l'en-tête des vues ;
  l'optimal de l'écran est dit là où il se décide, sous la case « Suivre l'optimal ». Les efforts saisis sont dans la
  bande de l'en-tête des vues. Retiré de l'écran : la rubrique « Élément » (elle ne portait plus que l'acier), le bloc
  « Dans cette note », la phrase au-dessus du dessin. Aucune valeur affichée n'a disparu (photo refigée avec sa
  raison). Preuves : `tests/test_api_web_profil.py` (125 OK, dont le § 11), harnais `module:profil`, `formats:profil`.
- **Le kit** (`api_web/etabli_compact.py`) accorde désormais la ligne de l'élément avec le genre (`Genre.masculin`, lu
  dans l'article) : « Garde-corps de la note : en ouvrir **un** autre, en ajouter **un** », « L'élément est
  verrouillé » — la phrase était écrite au féminin pour tous (les coulages et les garde-corps la portaient à tort).
  `tests/test_etabli_compact.py` (28 OK) rougit sans l'accord.
- **Rigidité du sol** (`api_web/sol.py`, six méthodes) : la première rubrique, « Fondation », porte la méthode ET ce
  qu'elle demande (la semelle et sa charge, ou les champs du mode) ; puis « Sondages » et un sondage par rubrique ; les
  options de calcul, la reprise d'un fichier Streamlit et la fiche mémo sont des rubriques secondaires. À droite : le k
  en grand, les messages graves, puis des blocs — « À encoder dans SCIA » (un k par sondage, à la position de
  référence) et « Zonage de la dalle » (quatre zones), ou le bloc de la méthode. k n'est pas vérifié, il est calculé :
  une ligne dit une valeur, jamais un taux (`C.ligne_verif`, la valeur en mots, comme le taux d'armature). Les barres de
  plage de k ont disparu (les vues les dessinent). Retiré de l'écran : le bloc « Dans cette note », le champ Nom, la
  phrase au-dessus du dessin, les cinq paragraphes d'explication (la méthode, l'import, les couches : au survol de ⓘ),
  le rappel « le centre tasse plus que les bords » en bas de colonne (il est dans le bloc du zonage et dans sa fenêtre).
  Une rubrique de sondage ne s'ouvre d'elle-même que lorsqu'un essai attend d'être versé. Aucune valeur affichée n'a
  disparu (photo refigée : les fenêtres prennent le nom de leur bloc). Preuves : `tests/test_api_web_sol.py` (97 OK,
  dont le § 10), harnais `module:sol`, `formats:sol`.
- **Soudures** (`api_web/soudures.py`, huit configurations, note PDF) : sept rubriques — Assemblage (le type et la
  méthode), Géométrie, Soudure (ou « Cordons libres » en C8), Efforts, Aciers, puis deux secondaires : Hypothèses (les
  réglages des deux méthodes) et « Note PDF et reprise ». À droite : deux blocs. « Cordons » : une ligne par cordon —
  sa gorge (elle se choisit), son taux, ce qu'il compare à SON point le plus chargé (« σ_c = 218,5 ≤ 360,0 N/mm² ·
  haut ») ; le bloc dit les efforts saisis et leur nature (ELU ou service). « Les quatre lectures » : les quatre
  méthodes, la choisie marquée. Les fenêtres gardent leurs noms (`c<i>`, `m`) : le kit sait désormais qu'un bloc peut
  NOMMER la fenêtre que son bouton « tout le calcul » ouvre (`E.bloc(…, calcul=)`, `tests/test_etabli_compact.py`).
  Un cas neuf s'appelle court, « S1 » : le nom du moteur (« C3 · Console fléchie ») ne tient pas dans la ligne de
  l'élément d'une tablette ; la configuration se lit dans la liste et en tête des résultats — et « ＋ Cas » nomme « S2 »
  là où l'écran Streamlit nommait « Cas 2 · Console fléchie » (seul écart avec lui, voulu et testé). Retiré de l'écran :
  le bloc « Dans cette note », le champ Nom, la phrase au-dessus du dessin, cinq paragraphes (ce que fait l'assemblage,
  ce que change la méthode, les tronçons, les cordons libres, l'identification de la note : au survol de ⓘ). Les efforts
  réduits au point de référence restent écrits dans la rubrique Efforts (la parité les relit). Le harnais a TROUVÉ :
  le libellé « Assemblage » coupé par son icône ⓘ, aux six formats — il s'appelle « Type ». Preuves :
  `tests/test_api_web_soudures.py` (226 OK : la parité avec l'écran Streamlit rejoué, et le § G), la note PDF
  (`tests/test_note_soudures.py`, 31 OK), harnais `module:soudures`, `formats:soudures`, `note_pdf`.
- **Charges sur plancher** (`api_web/plancher.py`, note PDF) : les sept rubriques gardent leurs NUMÉROS (les messages du
  moteur y renvoient : « Section 3 « Charges » ») ; la première seule ouverte — plus « Répartiteurs » quand le cas est
  non conforme et « Bibliothèque et fiches » tant qu'aucune charge n'est posée ; « Hypothèses » et « Affichage et
  note » sont secondaires. À droite : « Vérifications » (une ligne par famille : l'objet qui gouverne, son taux, ce
  qu'elle compare — « V_Ed = 86,02 kN ≤ V_Rd = 90,00 kN » ; sans taux, la valeur et ce qui manque), puis un bloc par
  engin (« Appuis de E1 » : chaque appui, sa charge, son répartiteur qui se choisit, l'élément qui le porte) et celui
  des étançons. Le statut du cas reste dit même seul : une hypothèse peut le passer en « attention » quel que soit le
  taux (P-8), ce que le verdict ne colore pas. Retiré de l'écran : le bloc « Cas de cette note », le champ Nom, la
  phrase au-dessus du dessin (c'est la tête des résultats), trois paragraphes (le type de hourdis, la nature des
  résistances, les parts C.1 : au survol de ⓘ). Le harnais a TROUVÉ : « Stabilisateurs » coupé sur tablette dans la
  colonne compacte (trois boutons devenus un menu). Deux outils de contrôle corrigés au passage : `lisibles` ne juge
  plus un champ de texte libre (« Source ») ; `tests/note_cas_outils.lignes_resultat` donnait à une ligne SANS taux le
  taux de la suivante (« Plateaux · information » lu « 32 % ») — trouvé par la parité de la note du plancher. Preuves :
  `tests/test_api_web_plancher.py` (128 OK), `tests/test_note_plancher.py` (36 OK), harnais `module:plancher`,
  `formats:plancher`, `note_pdf`, `enregistrement`.
- **Assemblages métalliques** (`api_web/assemblages.py` et ses trois familles, note PDF) : le même établi pour les sept
  configurations. À gauche, la ligne de l'assemblage ouvert — son nom est le REPÈRE (`values.id_rep`, que la note et le
  cartouche lisent) — puis les rubriques de la configuration, la première seule ouverte ; « Coefficients et modèle » et
  « Cartouche et affichage » secondaires. À droite : la tête (le repère ; la configuration, les pièces, les efforts), le
  verdict, le bloc « Vérifications » — une ligne par pièce : ce qu'elle choisit (boulon, profilé : un clic ouvre le
  sélecteur), son taux, ce que sa vérification la plus chargée compare (« pression diamétrale – âme : 66,7 kN ≤
  90,1 kN ») ; puis la géométrie du Tableau 3.3 — et le bloc du prédimensionnement. Une pièce « en information » ne dit
  toujours ni taux ni comparaison (un dépassement ignoré ne se lit pas comme un contrôle). Le statut de l'en-tête : celui
  de l'assemblage quand il est seul, le moins bon de la note dès qu'il y en a deux. Retiré de l'écran : le cadre « Dans
  cette note », le champ « Repère » de la rubrique 1 (c'est la ligne de l'élément), la phrase sous le titre (c'est la
  tête des résultats), la ligne d'efforts des blocs (elle répétait la tête : le kit ne garde plus la bande d'un bloc qui
  n'a rien à y dire, `.et-bloc-ef:empty`), cinq paragraphes d'aide passés sous le ⓘ de leur titre de groupe (la fixation
  des cornières, les deux files sur le poteau, le mode d'emploi du prédimensionnement, la gorge du calcul manuel, les
  valeurs de l'ETA). Restent écrits en clair, parce qu'ils conditionnent la saisie : les conventions de signe des
  efforts et l'hypothèse des coefficients γ du pied de poteau, la bascule du calcul manuel, « les deux ailes sont
  soudées », la recoupe dans l'âme d'un poteau et son grugeage facultatif. Preuves : `tests/test_api_web_assemblages.py`
  (186 OK), `…_poteau.py` (138), `…_pied.py` (93), `tests/test_note_assemblages.py` (32), harnais `module:assemblages`,
  `formats:assemblages`, `note_pdf`.

## Fait ensuite, le fichier « rbar.ouvrage » et les options de conception (même branche, sur 5cca773, 12/11/2026)

**Demande du propriétaire (12/11/2026).** La conversation RBAR a défini le format qu'elle dessine (« rbar.ouvrage ») et
demandé au site de l'écrire, avec un seul bouton « Exporter ». Ce que le calcul ne fixe pas : « prends les valeurs de
Greenwood par défaut… dans le site, options de conception… qu'on ait le choix », et dire dans le dépôt quelles
valeurs il faudra donner ; « si tu as des limites… tu le signales clairement ».

- **Le fichier** (`beton/fondation_grue/ouvrage.py`) : l'ouvrage complet au format de RBAR — pieux, poutres, les
  armatures de la note et d'où vient chacune (poste et cellules du classeur), les cages de renfort, les perfos, la
  mise en page des deux feuilles, le cartouche et l'indice. Pour Greenwood, c'est l'exemple de RBAR à ses écarts voulus
  près ; passé dans le VRAI lecteur de RBAR (son noyau compilé hors de son dépôt) : aucun refus, les deux feuilles
  dessinées (`docs/site/mesures/2026-11-12_fichier_rbar_lu_par_rbar.md`).
- **Les options de conception** (`beton/fondation_grue/conception.py`, rubrique 7 de l'écran) : retours, zones
  d'étriers serrés, latérales, coupes, cages, perfos, niveaux, textes, mise en page ; valeurs de Greenwood par défaut ;
  dans la note (pas dans le navigateur) ; elles ne changent aucun résultat. Le retour « arrêté sous la face opposée »
  est la pratique du bureau dite le 12/11 (arrêt à 10 cm) : h − enrobage − Ø étrier − arrêt ; un retour qui ne tient
  pas dans les étriers bloque l'export.
- **Le bouton « Exporter »** (composant commun `etabli_compact.exporter`, le même aux trois formats) : Contrôle avant
  export, DWG pour AutoCAD (le fichier, puis `RBAROUVRAGE` dans AutoCAD), Plan de principe, Armatures, Cas de la grue,
  Modèles de poutre pour RBAR ; une ligne qui ne peut pas partir est éteinte et dit pourquoi. « Plans PDF » attend le
  moteur de RBAR.
- **Limites, dites à l'écran et dans `docs/beton/FONDATIONS_GRUE_OUVRAGE.md` § 6** : seulement 8 pieux sur semelles
  (pas les variantes 4 et 8 pieux, ni la paroi) ; pas de charge horizontale des pieux ; l'indice courant seulement ;
  cartouche incomplet ; RBAR ne lit pas encore `feuilles.echelles`, `cartouche`, `revisions` (en cours de son côté).
- **Le harnais a trouvé** (filtre `exporter`, nouveau) : le menu restait ouvert après un téléchargement (`js/etabli.js`
  fait le téléchargement à la capture du clic et l'arrête) ; plus large que la colonne des résultats, il y perdait ses
  icônes au PC, et la colonne courte de la tablette portrait le coupait. Corrigé dans `js/compact.js`, pour tous les
  menus de l'établi compact : un menu reste dans sa colonne (décalé, rétréci, ouvert du côté où il tient, et il défile
  s'il ne tient d'aucun côté). Les textes du menu tiennent sur une ligne.
- Preuves : `tests/test_fondation_grue_ouvrage.py` (nouveau), `tests/test_api_web_fondation_grue.py`,
  `tests/test_etabli_compact.py`, `tests/test_reference_refonte.py` (regel écrit dans la photo, trois cas nouveaux), la
  mesure du 12/11, le harnais `exporter`, `module:fondation_grue`, `formats`.

## Fait ensuite, les plans PDF dans le navigateur — le moteur de RBAR (même branche, 12/11/2026 au soir)

**Ce qui s'est passé le même soir.** RBAR a livré son moteur de plans (0.4.37, programme .NET), puis sa version pour le
navigateur (0.4.38, WebAssembly) ; le site lui a passé son fichier Greenwood : aucune note, les deux plans justes
(mesures `docs/site/mesures/2026-11-12_plans_pdf_par_rbar_plans.md`).

- **Le moteur de RBAR est dans le site** : `site/web/vendor/rbar-plans-web-0.4.38/`, déposé tel quel par
  `site/web/outils/vendre_rbar_plans.py` (l'empreinte de l'archive est celle que RBAR a annoncée ; chaque fichier a celle
  de la notice et celle que le chargeur de .NET vérifie ; aucun au-delà de 25 Mio) ; `tests/test_site_web.py` le garde.
- **« Plan de coffrage (PDF) » et « Plan d'armatures (PDF) »** dans le menu « Exporter » des fondations de grues : le
  moteur Python écrit le fichier « rbar.ouvrage », le moteur de RBAR en fait les plans dans un travailleur à part
  (`js/plans.js`, `js/plans-travailleur.js`) ; une ligne par feuille (un fichier par geste) ; la durée est dite à
  l'écran. Harnais `exporter` aux trois formats : premier plan ~6 s sur le poste de contrôle, second 0,1 s
  (`docs/site/mesures/2026-11-12_plans_pdf_dans_le_navigateur.md`).
- Le site refuse lui-même un nom, un chantier ou un indice trop longs pour le cartouche de RBAR (il refuserait tout le
  fichier).
- **Reste** : l'aperçu des feuilles au centre de l'écran (le moteur le fait déjà) ; le cartouche du bureau (son
  standard, si le propriétaire le veut) ; la durée sur une vraie tablette, à lire à l'écran.
- **Premier essai sur la tablette du propriétaire (Android, vers 22 h 45)** : « 30 secondes, rien reçu ». Défaut
  d'écran trouvé par l'usage, pas par le harnais : le message « Plans en cours… » s'effaçait après 2,6 s (la durée de
  tout message du site), alors qu'au poste de contrôle le plan en prend 6 et qu'une tablette est plus lente — l'écran
  restait muet sans dire si le moteur se téléchargeait (15 Mio la première fois), dessinait ou était bloqué. Corrigé le
  soir même : le message est tenu et dit l'étape et les Mo reçus ; l'attente a une fin (120 s, puis un message d'échec
  qui dit où il en était) ; le harnais relève maintenant le message PENDANT l'attente, et ce qui reste à l'écran quand
  on le quitte pendant un plan (`FONDATIONS_GRUE_OUVRAGE.md` § 3 bis). Une première version redisait le message chaque
  seconde par une minuterie : `tests/test_app_navigation.py` l'a refusée (elle survivait à l'écran). La durée réelle sur
  la tablette reste à lire.
- **RBAR 0.4.40, le même soir : « Plans PDF », un seul fichier.** RBAR a livré l'option « unSeulPdf » (une page par
  feuille) et les licences de son runtime .NET dans le paquet ; le paquet 0.4.40 remplace 0.4.38, dossier entier
  (`site/web/outils/vendre_rbar_plans.py` retire désormais tout autre dossier du moteur ; `tests/test_site_web.py` n'en
  admet qu'un). Le menu « Exporter » passe de huit lignes à sept : « Plans PDF » au lieu de deux lignes.
  **Défaut trouvé en l'intégrant** : la note neuve fait CINQ feuilles (coffrage 1/2 et 2/2, armatures 1/3, 2/3 et 3/3),
  et la version 0.4.38 du site n'en enregistrait que la première de chaque plan — 2 sur 5, sans le dire (le harnais ne
  regardait que l'en-tête et la taille des PDF). Le PDF unique les a toutes ; le message final les compte par plan,
  d'après le compte rendu de RBAR, et le harnais vérifie que le PDF a autant de pages (« 5 feuilles (coffrage 2,
  armatures 3) »). Mesure : `docs/site/mesures/2026-11-12_plans_pdf_un_seul_fichier.md`.
- **Deuxième essai sur la tablette (Chrome, tablette Samsung en paysage, ≈ 1 280 × 654 de page, 23 h 52)** : « j'ai
  appuyé sur Exporter » — et le menu ne se voyait pas. Défaut de l'établi trouvé par l'usage : chaque réponse du moteur
  refait toute la colonne des résultats (`peindre`, js/etabli.js), menu « Exporter » compris, qui revenait FERMÉ. Une
  valeur changée puis « Exporter » touché aussitôt : le champ perd le focus, le calcul part, sa réponse arrive menu
  ouvert et le referme — 0,26 s au poste de contrôle, avant même d'être vu sur la tablette, plus lente. Corrigé : le menu
  ouvert le reste quand le résultat est refait. Le harnais `exporter` joue désormais ce cas au format du propriétaire
  (tablette paysage, tactile ; un témoin posé sur l'ancien menu prouve que la réponse l'a bien refait) ; il ne jouait
  jusqu'ici ni ce format, ni un champ modifié juste avant le menu.
- **Réponse de RBAR sur la tablette (nuit du 12 au 13/11)** : aucune limite connue qui bloquerait sans erreur ; le plus
  probable est la lenteur (30 à 60 s le premier plan sur une tablette : démarrage du moteur 9 à 14 s, dessin des cinq
  feuilles 20 à 35 s, plus le premier téléchargement) ; seul cas « sans erreur » connu : l'onglet gelé par Android en
  arrière-plan. Fait le même soir : l'écran gardé allumé pendant le plan, la page cachée notée, le diagnostic de
  l'appareil dans le message d'échec (`FONDATIONS_GRUE_OUVRAGE.md` § 3 bis). À vérifier : la compression des fichiers
  `.wasm` par Cloudflare (`Content-Encoding` ; ≈ 4,3 Mio au lieu de 15,2), invisible d'ici derrière Cloudflare Access.
- **Les plans PDF marchent sur la tablette du propriétaire (13/11/2026, vers 0 h 30)** : premier plan en 12 s, puis 2 s,
  puis 0,2 s (le même fichier) ; après un changement de béton, 8,8 s dont 8,7 s de dessin
  (`docs/site/mesures/2026-11-13_plans_pdf_sur_la_tablette.md`). Deux remarques du propriétaire sur le PDF :
  - « C40/50 dans la note, C30/37 sur le plan » : le site écrit bien la classe de la note et RBAR la dessine (vérifié :
    C40/50 sur les feuilles 01 et 03, aucun C30/37) — le PDF ouvert était l'ANCIEN : Chrome demandait « Télécharger de
    nouveau le fichier ? » pour le nouveau, de même nom. Corrigé : le nom porte l'heure de l'export.
  - « Cinq plans au lieu de deux, tous incomplets » : cause trouvée, chez RBAR (0.4.40), pas dans le fichier du site.
    Dans la note neuve (valeurs du classeur BASE), les CENTRES des pieux tombent exactement sur les bords de la poutre
    transversale (entraxe 120 cm = largeur 120 cm) : RBAR fait alors un « Détail 1 » sur toute la poutre (≈ 7,40 m à
    1/10, qui part sur une feuille à lui, coupé) et dessine les pieux de l'AUTRE semelle dans la vue en plan des poutres
    longitudinales — 5 feuilles presque vides. Pieux écartés de 5 cm, ou poutre de 110 cm : 2 feuilles (6 et 9 vues),
    aux mêmes échelles imposées ; le fichier Greenwood aussi. Les quatre fichiers d'essai et le message sont partis
    vers RBAR (13/11, nuit). En attendant : « Mise en page des plans » → « RBAR choisit » redonne 2 feuilles (ses
    échelles ; les pieux en trop restent). Ce que le propriétaire trouve encore « incomplet » dans un plan de 2 feuilles
    reste à préciser avec lui — c'est RBAR qui décide de ce qu'un plan contient.
- **RBAR 0.4.41 (13/11/2026)** : le cas limite corrigé chez RBAR — un pieu est porté par la poutre dont l'emprise contient
  son centre, le plus loin d'un bord (à 1 mm près) ; une famille ne montre que les pieux qui touchent son emprise. La note
  neuve fait deux feuilles (6 et 9 vues) aux échelles imposées. Paquet déposé à la place de 0.4.40 ; le harnais exige
  désormais deux feuilles (coffrage 1, armatures 1) pour la note neuve (`docs/site/mesures/2026-11-13_plans_pdf_rbar_0441.md`).
  Limite que RBAR signale : un pieu au centre EXACT d'un croisement compte pour la première poutre du fichier.
- **RBAR 0.4.43 (13/11/2026) : les cages emboîtées au croisement**, comme sur le plan du bureau (0.4.42 n'a pas été reçu).
  Paquet déposé à la place de 0.4.41 ; la note neuve garde deux feuilles (dessin 4,1 s au poste de contrôle).
  **À TRANCHER PAR LE PROPRIÉTAIRE, EN PRIORITÉ (sens de la sécurité) — Q13** (`docs/beton/FONDATIONS_GRUE_OUVRAGE.md`
  § 5) : RBAR relève l'enrobage de la poutre support sur toute sa longueur pour faire passer sa cage entre les lits des
  semelles — note neuve (poutres de même hauteur, 75 cm) : dessus 61 et DESSOUS 65 mm, au lieu des 40 mm avec lesquels la
  note calcule la hauteur utile : les aciers inférieurs dessinés ont 25 mm de bras de moins que ceux de la note (−3,6 %).
  En attendant sa réponse, le message final du plan reprend la ligne de RBAR, à chaque export (le harnais la lit sur la
  note neuve) ; rien n'est changé au calcul.

## Fait ensuite, la révision de l'ergonomie des dalles et prédalles (même branche, 13/11/2026)

Demande du propriétaire (13/11/2026) : simplifier les deux types, supprimer les répétitions, rendre les coupes et les
notes plus lisibles, sans toucher à la rigueur du calcul. Sept lots (DAL1 à DAL7), détaillés dans
`docs/site/DALLES_FUSION.md` § 8.

- **DAL1 — Options et résultats** : « Reprendre une note Streamlit » retirée avec son code d'import ; la méthode en une
  ligne, γs et le jeu du premier lit avec une infobulle courte (communs à la note : ils restent dans les options) ; le
  résultat NOMME la nappe de chaque face sans la proposer (un seul endroit pour modifier les armatures, la rubrique
  « Armatures ») ; sous le résultat, une phrase « Non vérifiées : … » au lieu du périmètre entier ; « d utile ≤ 0 » dit
  par la ligne rouge elle-même, plus par un message en double (au-delà de 100 %, la raison n'était QUE dans ce
  message) ; menu « ⋯ » d'une section : « Dupliquer » et « Supprimer ». Aucun chiffre ne change.
- **DAL2 — En-tête et caractéristiques** : la ligne de la dalle — le nom, la liste (nom en vert si la dalle est conforme,
  en rouge sinon), puis à droite le cadenas, copier, supprimer ; « Annuler », « Rétablir », « Replier » en haut à gauche
  du dessin au PC et à la tablette (au téléphone, dans l'en-tête des données) ; le type « Dalle pleine | Prédalle » sans
  libellé ; b ⓘ, h, c en symboles. Le propriétaire confirme « b » minuscule.
- **DAL3 — Les sollicitations en tableau** : X et Y en lignes, M⁺ (face inférieure tendue) et M⁻ (face supérieure tendue)
  en colonnes, V à côté (un par section) ; valeurs sans signe (un négatif est refusé, le message dit pourquoi). Et, pour
  tout le site : un champ numérique se vide quand on y entre (sa valeur en gris), quitté sans rien taper il la reprend.
- **DAL4 — Les armatures** : le sélecteur s'ouvre d'un bouton « liste » ; la base d'un treillis dit ce que sa direction
  reçoit (« porteurs · Ø10 e 100 ») au lieu de répéter la désignation ; y_G seulement dès deux couches ; les espacements
  admis des barres proposées (des puces dans les options, tous par défaut).
- **DAL5a — Les coupes** : l'en-tête des vues sans les lignes répétées (titre de la section et sollicitations seulement) ;
  titres « Direction Y · principale », « Direction X » ; une légende commune sous les deux coupes, où un treillis est une
  entrée (ses deux axes ensemble) et chaque renfort garde son repère (« R1 Y ») ; la clé des bétons d'une prédalle une fois.
- **DAL5b — Le treillis posé tel qu'il est** (changement de calcul, chiffré : `DALLES_FUSION.md` § 8.6) : les fils d'un
  treillis soudés l'un sur l'autre (aussi dans la peau d'une prédalle), les renforts de la direction principale posés SUR
  le treillis. A_s,req de la direction principale + 3,5 à + 9 % ; celui de la secondaire − 5 à − 13 % (elle n'est plus
  soulevée par un renfort principal : c'était impossible pour des fils soudés). Les barres ne changent pas. Une note
  d'avant le dit à l'ouverture (avis « treillis », version 4).
- **DAL5c — Monter, descendre une couche** : ▲▼ de 0,5 cm collées au champ de l'axe (44 px au doigt), et sur le dessin
  la barre de la couche choisie (son axe, ▲ ▼ ↺) ; un pas qui traverserait une autre couche ou l'enrobage est refusé, le
  message dit pourquoi ; les fils soudés d'un treillis suivent ses fils porteurs.
- **La note PDF reste celle d'avant** (`DALLES_FUSION.md` § 8.8) : refaite le 13/11 (DAL6) sur un malentendu, remise le
  même jour à la demande du propriétaire, avec deux retouches — le symbole du moment collé à sa valeur, les « = » de
  « Section d'acier min » à côté de leur calcul. Ce qu'il voulait : à l'écran, la ligne Hauteur détaillée (DAL8 :
  « h_min = 12,6 + 3,5 = 16,1 cm ≤ h = 20 cm », la part calculée + l'enrobage).
- **Décidé le 13/11/2026** : les flèches de pas, variante B (discrète), partout où l'on saisit une dimension, le même style
  dans toute l'application ; les pas donnés par le propriétaire (« une poutre, plutôt du 5 cm ; un enrobage, du 1 cm ») —
  `docs/site/CHARTE_ERGONOMIE.md` (E9 et § 2). La position verticale des armatures (lot 5) : niveaux par défaut, puis
  toucher la couche et la déplacer aux flèches (« Ok lot 5 ») — § 3 de la charte.
- **DAL9 — les mots des armatures** : « Armature inférieure / supérieure » au lieu de « nappe », partout où un texte se
  voit (écran, dessins, messages, note PDF) ; le troisième type d'armature s'appelle « Mixte » (`DALLES_FUSION.md`
  § 8.9). Aucun chiffre ne change.
- **Lot 1 (UI1) — une seule rubrique ouverte à la fois**, dans tous les modules (`CHARTE_ERGONOMIE.md` E14).
- **Lot 2a (rangement) — l'écran de l'ancien module Prédalles retiré** : ses pièces encore employées dans
  `api_web/dalle.py` et `api_web/dalle_predalle.py` ; les cas de référence des prédalles passent par l'écran des
  dalles (identiques avant et après) ; dalles et prédalles : 5 019 → 4 431 lignes de code (`DALLES_FUSION.md` § 2.4).
  Le rangement des MOTEURS (une seule lecture des matériaux et des coefficients — `beton/methode.py` —, une seule
  fonction de position, un seul module de dessin dalle/prédalle) passe au lot 3 : il réécrit ce même code, et les
  tests qui gardent ces constantes (la parité avec l'écran Streamlit, par mutation du source) y sont remplacés par des
  cas calculés à la main — les réécrire avant serait du travail perdu.
- **La taille du code, module par module** : `docs/site/TAILLE_DU_CODE.md` (l'outil `outils/taille_du_code.py`) ;
  mesure de départ du 13/11/2026 : 85 533 lignes de code pour le site (poutre 3 618, dalles et prédalles 5 019).
  Lot 2 (rangement) d'abord ; une mesure après chaque lot.
- **UNI0 — l'unification poutre / dalle pleine / prédalle (état des lieux du 13/11/2026, rien de modifié)** : trois
  règles de position aujourd'hui (poutre, dalle, prédalle), écrites à quatre endroits ; les barres secondaires d'une
  prédalle sont posées SUR la peau (h_p + Ø/2) alors que le propriétaire les veut DEDANS ; seul le demi-diamètre est
  arrondi. Règle voulue : axe = c (+ Ø étrier) + Ø/2 + jeu de pose, arrondi vers l'intérieur au pas choisi (0,5, 1
  ou 5 cm), réglages « coulé en place » et « préfabriqué », barres de couture au joint des prédalles (le sens
  secondaire vérifié deux fois). Avec jeu 1 cm et pas 1 cm (c = 3) : A_s,req + 3 à + 11 %. **À trancher par le
  propriétaire avant le code** : (1) une couche posée sur une autre part de la position RÉELLE de celle du dessous
  (proposé) ou de son axe arrondi ; (2) prédalle de 6 cm, c = 3 et jeu 1 cm : Ø12 + Ø10 n'y tiennent pas (dessus à
  6,2 cm) — un contrôle le dira ; garder ces valeurs ? (3) longueur des barres de couture : recouvrement l₀ (proposé :
  Ø10 54 cm de chaque côté, C30/37 B500) ou ancrage l_bd (36 cm) — le tableau du bureau est encore vide ; (4) les
  valeurs par défaut : jeu de pose 1 cm, pas 1 cm, 0 entre couches.
  **Tranché par le propriétaire le 13/11/2026 (au soir)** :
  · les DESSINS montrent les barres à leur position RÉELLE (enrobage + Ø/2, le Ø dessiné à sa vraie épaisseur) —
    « si la barre est dessinée à 4 cm d'enrobage au lieu de 3, il la mettra à 5 » ; le jeu et l'arrondi n'entrent que
    dans le CALCUL, qui les détaille (« 3 + 0,6 + 1 (jeu) = 4,6 → 5,0 cm ») ; le dessin peut les rappeler dans un
    coin discret ; toucher une barre ouvre sa rubrique Armatures ; les dessins sont VÉRIFIÉS à la mesure ;
  · barres de couture : la longueur de RECOUVREMENT par défaut (le propriétaire vérifiera la norme), ARRONDIE au
    5 cm supérieur de chaque côté (Ø10 : 53,6 → 55 cm, 110 cm en tout) ;
  · un GABARIT DU BUREAU : dans les options du site, les options par défaut de chaque module (jeu de pose, pas
    d'arrondi, arrondi des longueurs…), que le responsable fixe ; chaque note peut changer une valeur au cas par cas
    (« pour cette dalle-là, pas de jeu ») — la proposition DAL7 (`MODELES_DIMENSIONNEMENT.md`) prend cette forme.
  **Tranché ensuite (13/11/2026)** : (1) une couche posée sur une autre se calcule « façon A » — tout depuis le
  béton, UN arrondi à la fin (c 3 + jeu 1 + Ø12 1,2 + Ø10/2 0,5 = 5,7 → 6,0 cm ; et non 5,0 + 0,6 + 0,5 = 6,1 → 7,0,
  l'arrondi compté deux fois) ; (2) la prédalle de 6 cm garde c = 3 cm et le jeu de 1 cm — au dessin (position
  réelle) Ø12 + Ø10 tiennent (dessus à 5,2 cm), seul l'axe de CALCUL dépasse (jeu compris) ; un avertissement plus
  tard, peut-être ; (4) valeurs par défaut : jeu de pose 1 cm, ARRONDI 0,5 cm, 0 entre deux couches ; et une seule
  rubrique ouverte à la fois dans la colonne de gauche, dans tous les modules.
- **Décidé le 13/11/2026 (soir) — la discipline commune** (`CHARTE_ERGONOMIE.md` E15) : « toutes nos règles de jeu
  doivent être aussi appliquées dans poutre » ; la poutre prend l'organisation de la dalle et de la prédalle — les
  armatures se saisissent à gauche seulement, jamais dans la colonne des résultats ; un petit changement demandé pour
  les dalles suit dans la poutre. Ordre des lots proposé (à confirmer) : 3 la règle de position (poutre, dalle,
  prédalle) et le rangement des moteurs ; 4 la poutre comme la dalle (UNI4) ; 5 les barres de couture ; 6 le gabarit
  du bureau.
- **Lot 3 — la règle de position (fait le 13/11/2026 ; `DALLES_FUSION.md` § 9)** : une source, `beton/position.py`, pour
  la poutre, la dalle pleine et la prédalle — positions RÉELLES au dessin, axe de calcul ⌈réel + jeu de pose⌉ au pas
  d'arrondi (« façon A ») ; jeu de pose 1 cm et arrondi 0,5 cm par défaut, dans les Options ; le détail de chaque axe dans
  la fenêtre de calcul (« e₁ = c + Ø/2 + jeu = 3 + 0,6 + 1 = 4,6 → 5,0 cm ») ; la base secondaire d'une prédalle DANS la
  peau ; les anciennes notes relues avec un jeu de 1 cm au moins et un avis à l'ouverture (dalle : état 5 ; poutre :
  état 2) ; un fichier Streamlit de la poutre relu sans compter le jeu deux fois. Chiffres : A_s,req + 5 à + 7 % pour une
  dalle de 20 à 22 cm (d − 1 cm) ; une poutre 30 × 60 de 92 à 94 % ; une poutre de 40 cm reçoit une barre de peau par
  face (120 → 135 kg/m³). Regel des références accepté, raison écrite. **Reste** : le rangement des MOTEURS prévu ici
  (une seule lecture des matériaux, `beton/methode.py` ; un seul module de dessin dalle/prédalle) — seule la fonction de
  position est unifiée, le reste passe à un lot suivant ; « toucher une barre ouvre sa rubrique » pour la poutre (lot 4,
  UNI4) ; le jeu entre couches réglable et les réglages « coulé en place » / « préfabriqué » (le gabarit du bureau,
  lot 6).
- **Lot 4 — la poutre comme la dalle (UNI4, fait le 13/11/2026 ; `CHARTE_ERGONOMIE.md` E15)** : à droite des résultats
  seulement — la ligne d'une armature NOMME ses barres, le choix s'ouvre dans « Armatures » (le bouton de la liste) ; les
  mots des dalles, écrits UNE fois (`api_web/etabli_compact.py`, « les mots communs du béton armé ») et lus par la poutre,
  la dalle et la prédalle — « Armature inférieure », « A_s,néc ≤ A_s », la hauteur détaillée, « Non vérifiées : … »,
  « A_s néc. » / « A_s posé », « Caractéristiques » et ses symboles, les efforts en tableau M⁺ / M⁻ / V, la ligne
  « Méthode » ; l'écran des dalles est resté identique à l'octet ; les boutons des dalles — le cadenas (le verrou vit à côté
  des poutres, `etat["verrous"]` : le moteur refuse toute clé inconnue), annuler / rétablir / replier près du dessin, le nom
  coloré par l'état ; l'en-tête de la coupe sans la ligne des lits ; y_G imposé caché pour un lit seul. Aucun chiffre ne
  change (le moteur n'est pas touché) : les photos de référence de la poutre sont regelées pour l'affichage seul (la
  hauteur écrite « 50,5 + 6 = 56,5 cm »). **Reste** : la note PDF de la poutre (ses mots : « A_s,requis » ; la hauteur
  détaillée ; « Non vérifiées » en une ligne — ce que DAL6 a fait pour la dalle) ; la couleur du nom d'une poutre « à
  vérifier » (une observation à examiner : neutre aujourd'hui, les dalles n'ont pas cet état) ; la ligne des étriers de
  l'en-tête de la coupe, tant que le dessin ne dit pas leur Ø et leur pas.
- **Le lanceur plus rapide (fait le 14/11/2026 ; `docs/TESTS.md`)** : le parcours du navigateur se joue EN MORCEAUX, trois
  à la fois (`outils/parcours_parallele.py`) — 17 min au lieu de 31, chaque contrôle d'un passage complet retrouvé
  (3 296 noms), la liste des morceaux liée aux sections du parcours par un test ; les suites qui relisent leur note PDF
  (pdftotext) sont désormais suivies, plus rejouées quand rien de ce qu'elles lisent n'a changé. Restent rejouées à
  chaque passage : les suites sous node et celles qui lancent un Python isolé (« -I »).
- **Le temps des vérifications (relevé du 13/11/2026)** : la batterie ne rejoue que les suites touchées (lot 2a :
  46 jouées en 460 s sur 3 processus, 90 sautées ; DAL9, code commun touché : 69 jouées en 776 s), mais 30 suites
  sont rejouées à CHAQUE passage, leurs sous-processus échappant au suivi (`.temoin_tests/`) : 10 relisent leur note
  PDF (pdftotext, ≈ 457 s de calcul), 5 tournent sous node (≈ 347 s, dont `test_moteur_partage.py` 284 s), 14 lancent
  un Python isolé (≈ 170 s, dont les 11 parités Streamlit), 1 lit git. *(Corrigé le 13/11/2026, lot 3 : les parités
  Streamlit n'ont PAS été remplacées — elles sont gardées, l'écran Streamlit recevant les axes de calcul du moteur ; elles
  restent rejouées à chaque passage, leur contrôle de pureté lançant un Python isolé.)* La bibliothèque des
  profilés (`test_catalogue_moteur.py`, 431 s) n'est rejouée que si on la touche. Le parcours du navigateur : ciblé
  30 à 45 s, complet ≈ 33 min (3 317 contrôles), gardé pour les changements de tout le site. Proposé : suivre
  pdftotext (il ne lit que le PDF du test), puis les suites node.
- ~~**À confirmer par le propriétaire** : les pas proposés des flèches~~ — confirmés le 13/11/2026 (`CHARTE_ERGONOMIE.md`
  § 2).
- **Décidé par le propriétaire le 13/11/2026 (nuit), après le lot 4** :
  · les lots 5 (barres de couture de la prédalle) et 6 (gabarit du bureau) se font EN UNE FOIS ; le jeu entre lits de la
    poutre passe à **2,5 cm par défaut** (une valeur du gabarit, lot 6) — « il faudra quand même vérifier » les **paquets
    de barres** (EC2 8.9 : deux barres en contact, l'une sur l'autre) : à étudier plus tard ;
  · les **anciennes notes** sont des notes de DÉVELOPPEMENT (« on s'en fout des notes qui sont déjà faites ») : plus aucun
    code de reprise ni d'avis à leur ouverture — l'existant reste, rien ne s'y ajoute — jusqu'à ce que le propriétaire
    dise que ses notes sont bonnes ;
  · la **note PDF de la poutre** aux mots de la dalle : en attente de sa vérification ;
  · le **lanceur de tests** d'abord (« faire plein de trucs en même temps … sans se tromper ») : le parcours du
    navigateur en morceaux joués ensemble, chaque contrôle d'un passage complet retrouvé ; les suites qui relisent leur
    note PDF suivies ;
  · le **rangement des moteurs** : un lot à lui seul (lot 7), après les lots 5 et 6 — aucun chiffre ne doit bouger ;
  · deux demandes nouvelles : la marque « Module vérifié » **argentée** (un administrateur) puis **dorée** (un deuxième,
    une autre personne) ; des **remarques d'amélioration** (une capture et un mot, envoyés par chacun, une liste que le
    propriétaire trie tous les un ou deux mois) — elles demandent un stockage en ligne (question 8 : les comptes Supabase),
    proposé après le lot 7.
- **14/11/2026 — la marque ARGENT puis OR, faite** (`docs/site/PROJETS_EQUIPE.md` § 8.2) : un administrateur vérifie, la
  marque est argentée ; un deuxième, une autre personne, vérifie la même version, elle devient dorée avec les deux noms
  (accueil, volet, « Nouvelle note », pied du résultat, page Équipe — « Vérifier aussi »). Le registre garde une ligne
  par administrateur ; l'ancienne forme se lit comme de l'argent. Contrôles : `test_site_bureau.py` (scènes de l'or, du
  registre en listes, des couleurs lues ; 6 mutations de plus), harnais `bureau` (Marie, administrateur à son tour,
  dore la poutre ; Luc argente les soudures ; chaque couleur comparée à son jeton). Le contrôle du pied du résultat
  vérifie maintenant que rien ne recouvre la ligne au bout du défilement (au téléphone, la capture la montrait sous la
  barre des boutons : la capture seule — la ligne est lisible au bout du défilement, le contrôle le prouve).
- **14/11/2026 — les lots 5 et 6, faits ensemble** :
  · **lot 5, le joint des prédalles** (`docs/beton/PREDALLE_MOTEUR.md` § 10) : la direction secondaire d'une prédalle est
    vérifiée une seconde fois AU JOINT, avec les barres de couture posées SUR la prédalle (h_p + Ø/2, au-dessus d'un renfort
    principal s'il y en a un), la base secondaire de la peau coupée, les renforts gardés ; automatiquement la base
    secondaire reprise en barres, ou saisie (Ø, espacement) dans « Armatures » ; la longueur = le recouvrement l₀ arrondi
    au 5 cm de chaque côté (Ø10 : 53,6 → 55 cm, 110 en tout) ; la hauteur du joint est une famille de plus ; la ligne
    « Joint X » du résultat, sa fenêtre de calcul, le dessin du joint sous les coupes (la barre à sa longueur, sous le doigt,
    elle ouvre sa ligne), la note PDF (le bloc de l'armature inférieure secondaire). Exemple : une prédalle de 20 cm,
    M_x = 30 kN·m/m — au joint 800 > 785 mm² (102 %, ROUGE) quand la pleine prédalle tient (690 : 88 %). Aucun verdict des
    références ne change (10 cas : la ligne « Joint X » apparaît, 42 à 46 %) ;
  · **lot 6, le gabarit du bureau** (`docs/site/MODELES_DIMENSIONNEMENT.md` § 7, `PROJETS_EQUIPE.md` § 9) : la page
    « Paramètres » (le thème ; les options de départ de la poutre, des dalles et prédalles — leur rubrique Options rendue
    par le moteur), un administrateur la change, une note NEUVE la reçoit, une note existante jamais ; le pas d'arrondi de
    la longueur des barres de couture devient une option (1, 5 ou 10 cm) ; le jeu entre lits d'une poutre neuve passe à
    **2,5 cm** (25 mm libres entre deux Ø16 : le minimum de l'EC2 — « il faudra vérifier » les paquets de barres, plus tard) ;
  · **corrigé en chemin** : une dalle ajoutée à une note ne reprenait pas l'arrondi de la note (elle prenait 0,5 cm même
    si la note était à 1 cm : moins prudent, sans le dire) — elle reprend désormais les trois paramètres communs.
  · **la note PDF, retour du propriétaire** (« il ne faut pas que tu me crées une troisième colonne qui est moche » ;
    « juste le texte dans armature de couture, on va réduire ça ») : le bloc du joint est COURT (une ligne pour les
    barres, les formules sans libellé, un verdict d'une ligne) — la prédalle tient sur une page, en deux colonnes, avec les
    titres de la dalle ; une planche qui déborde encore (une prédalle qui vérifie aussi l'effort tranchant) se POURSUIT
    sur une page suivante, à la même mise en page — la poutre, la dalle et la prédalle pareil (`planche_suite` du kit) ;
    plus jamais de troisième colonne (`DALLES_FUSION.md` § 6.2 et § 10).
  · **Reste** (à trancher) : des réglages « coulé en place » / « préfabriqué » distincts ; le jeu entre deux couches d'une
    dalle ; la géométrie de départ et le taux visé dans le gabarit ; les paquets de barres (EC2 8.9) ; gagner la page de
    la prédalle avec effort tranchant (A_s,max écrit une fois au lieu de quatre, ≈ 78 pt).

## Fait ensuite, le module Barres acier : lots A, B et C du brief v12 (16 au 18/11/2026)

- **Lot A** (16/11) : résultats faux corrigés, table unique f_y / f_u — `docs/validation/lot_a_avant_apres_2026-11-16.md`.
- **Lot B** (17/11) : tous les moteurs (méthode ELS des classeurs, Eurocode 3 de la barre, PRS, EN 1993-1-5) —
  `docs/validation/lot_b_2026-11-17.md`.
- **Lot C** (18/11) : barre chargée de bout en bout (R2 depuis ses charges), combinaisons (6.10a)/(6.10b), ξ, ψ, γ_G par
  cas, nuances S420/S460 et norme produit, débords, saisie et résultats à l'écran, PRS (saisie, bibliothèque, croquis),
  note dans les trois options, revue finale — `docs/validation/barres_revue_finale_2026-11-18.md` (les deux méthodes sur
  35 cas, les écarts avec les classeurs, la qualification externe, les listes restantes, l'avant/après des notes).
- **Intégration du lot C** (18/11) : `docs/validation/lot_c_2026-11-18.md` — le défaut non conservatif des débords
  corrigé, site reconstruit, photo profil regelée, batterie et harnais aux trois formats joués une fois.
- **Reste avant la mise en ligne** : le bouton « ? » du Prix des grues à 44 px au doigt (trouvé par le harnais), et
  les points à trancher du rapport (§ 6).
- **Reste au bureau** : `BARRES_ACIER.md` § 10 (Q5, Q6, Q8, Q10, Q12, Q14, Q15 à Q20) ; LTBeam L1 à L16, L17b, L17c ;
  pages SCIA 17 à 22 ; exemples JRC.

## La migration vers le seul site : sept étapes (décidé avec le propriétaire le 26/12/2026)

*« On doit faire la migration uniquement sur le site internet […] le Streamlit, on va l'abandonner […] que tout soit bien
organisé, avec des beaux noms de clés, qu'il n'y ait pas de doublons […] mais que tout reste identique. » Le but : le moins de
lignes possible, le code le mieux rangé, une charte graphique unique qui se change à un seul endroit. Les clés peuvent être
renommées sans lecteur pour les anciennes notes (26/12/2026). Chaque étape est contrôlée, puis mise en ligne à part.*

| | Étape | État |
|---|---|---|
| 1 | Réunir l'étape 5 de l'affichage avec la version en ligne | **faite**, en ligne le 27/12/2026 (`0cdfccef`) |
| 2 | Poser un témoin d'identité : des milliers de réponses enregistrées par module | **faite** le 27/12/2026 : `docs/TESTS.md`, « Le témoin d'identité » ; 62 568 réponses dont 4 941 notes PDF |
| 3 | Supprimer Streamlit — d'abord la liste des écarts entre Streamlit et le site, à trancher (`MIGRATION_STREAMLIT.md`) | **faite** le 28/12/2026, en deux temps mis en ligne à part : l'application et ses 101 fichiers sont retirés, la parité avec elle est gelée (`MIGRATION_STREAMLIT.md` § 8 ; la mesure `mesures/2026-12-27_retrait_streamlit.md`) ; puis les 123 définitions que plus rien n'appelait dans les fichiers gardés (la mesure `mesures/2026-12-28_code_mort_streamlit.md`) |
| 4 | Une bibliothèque par sujet (bétons, aciers, boulons, profilés), un seul nom de clé par grandeur ; la charte graphique unique, écran et notes PDF | **faite** les 28 et 29/12/2026, en cinq livraisons : les deux premières (4-A1, une bibliothèque par sujet ; 4-A2, le site n'ouvre plus les fichiers de l'ancienne application) sont en ligne depuis le 28/12/2026 ; la troisième, la charte de l'écran, est en ligne depuis le 29/12/2026 pour tout ce qui ne se voit pas (un seul fichier ; 24 jetons, dont une graisse par fichier de police et 14 tailles ; rien ne change à l'écran : `CHARTE_GRAPHIQUE.md`) ; la quatrième, la charte des notes PDF (un module, `ndc_pdf/charte.py` ; aucune note ne change), et la cinquième, un seul nom de clé par grandeur (27 clés d'état dans cinq modules ; une note enregistrée avant se relit par une table), sont en ligne depuis le 29/12/2026 (`e85da148`), parties ensemble après un seul parcours du navigateur pour les deux ; la partie visible de la charte de l'écran (35 réglages à la main rangés après mesure au navigateur, un demi-pixel d'écart ; photos envoyées, accord du propriétaire le 29/12/2026) part avec l'étape 6 — le plan est `MIGRATION_ETAPE_4.md` |
| 5 | Supprimer les doublons (assemblages, dalle et prédalle, notes PDF) | **faite** le 29/12/2026, en deux livraisons passées sous une même porte : les mises en page que le site n'imprimait plus et les copies réunies, puis les notes des poutres, des dalles et des prédalles, qui lisent le calcul du moteur au lieu de le refaire. Le site passe de 160 175 à 155 705 lignes, les lignes en copie de 5,3 % à 4,1 % ; aucune note, aucun écran ne change. Le plan et ce qui reste (un petit complément écrit, qui part avec l'étape 6 ; les moteurs jumeaux des assemblages, à l'étape 7 avec leur relecture) : `MIGRATION_ETAPE_5.md` ; les mesures `mesures/2026-12-29_notes_retirees_et_copies.md` et `mesures/2026-12-29_notes_sur_le_calcul_du_moteur.md` |
| 6 | Renommer et ranger les dossiers ; supprimer les anciennes branches de travail | **faite** le 29/12/2026 pour le code : chaque fichier des assemblages porte le nom de ce qu'il fait (le kit des schémas, le peintre des notes), la validation des exemples publiés quitte le site pour les tests (environ 2 000 lignes déplacées, aucune supprimée), la construction du site ne lit plus le dossier des maquettes. Passée sous la même porte que l'étape 5, son complément et la partie visible de la charte de l'écran. **Reste** la suppression des branches périmées : le relevé est écrit (59 branches sur 65), la suppression elle-même est refusée à la session par ses deux accès et revient au propriétaire, depuis son compte. Le plan : `MIGRATION_ETAPE_6.md` ; les mesures : `mesures/2026-12-29_rangement.md`, `mesures/2026-12-29_branches.md` |
| 7 | Relire tout le code, norme par norme | **faite** le 30/12/2026, en ligne le même jour (`9d1654c0`) : la carte du calcul (quelles suites exécutent quoi), 64 unités mortes retirées, les 414 branches de calcul qu'aucune suite ne parcourait relues — aucune formule de résistance n'est fausse ; un défaut corrigé, la lecture d'un nombre signé dans les prix des grues —, 27 contrôles à la main, 28 phrases d'en-tête remises au passé (`MIGRATION_ETAPE_7.md`). Les moteurs jumeaux des assemblages sont mesurés et passent en tête de l'audit |

Ensuite : un nouvel audit d'optimisation, les améliorations des modules et de la mise en page, puis les comptes en ligne.
Les lignes de code se comptent avec `outils/taille_du_code.py`, les TESTS À PART (demande du 26/12/2026) ; une mesure est
ajoutée à `taille_du_code.json` à la fin de chaque étape.

**Ce que les étapes 5 à 7 peuvent retirer : un relevé du 28/12/2026, donné au propriétaire le même jour.** Un ordre de
grandeur, pas un engagement — le plan de l'étape 5 refera le relevé avant d'écrire.

- *Les répétitions* (étape 5). Dans le Python hors tests et le JavaScript de l'écran (183 700 lignes de code), environ
  5 600 lignes appartiennent à un bloc de six lignes consécutives écrit aussi ailleurs (3,1 %), dont 4 500 dans les
  assemblages métalliques — les configurations y ont été écrites en parallèle (`moteur.py`, `schemas.py`,
  `entrees.py`, `note.py`, `synthese.py`) — et 500 dans `api_web` (les dessins de la dalle et de la prédalle). Compté
  par fonction : 43 groupes de fonctions au corps identique (785 lignes en trop), 65 groupes de même structure
  (1 408). Ce compte ne voit pas deux codes qui se ressemblent sans se répéter ligne à ligne : c'est le travail du plan.
- *Ce qui sort du site sans être supprimé* (étape 6). Les `benchmark.py` des assemblages, expédiés au navigateur sans
  y servir : environ 2 000 lignes, qui rejoignent les tests.
  *29/12/2026 : fait (étape 6) — les neuf bancs sont dans `tests/bancs_assemblages/`.*
- *`site/maquettes/`* (étape 6). Ce dossier n'est PAS mort : la construction du site y prend les icônes et les noms
  des modules (`construire.py`, 572 lignes, comptées dans le site). Sa copie de la charte est PARTIE le 28/12/2026
  (étape 4, livraison 4-C : la charte n'a plus qu'un fichier, `site/web/css/charte.css`, que les maquettes lisent) —
  800 lignes de moins aux outils, où l'outil de la charte en ajoute 240. Ce qui peut encore partir : le
  générateur des maquettes lui-même, s'il ne sert plus (environ 400 lignes). *Le chiffre de « 5 000 lignes de
  maquettes » dit d'abord au propriétaire était faux : il comptait les pages HTML que le générateur fabrique ;
  corrigé le jour même.*
  *29/12/2026 : la construction du site ne lit plus ce dossier (étape 6) — les noms des modules et les icônes vivent dans
  `site/web/modules_site.py` et `site/icones/`. Le générateur reste (680 lignes, comptées avec les outils) : il fabrique
  les maquettes des pages encore à construire.*
- *Ce que plus rien n'atteint* (étape 7 et audit) : les 385 définitions relevées à l'étape 3, 1 772 lignes, à relire
  une à une.
- *L'estimation dite au propriétaire* : l'étape 5 retire 4 000 à 7 000 lignes ; à la fin de l'étape 7, le code hors
  tests passerait de 177 000 lignes à 165 000 – 170 000 (4 à 7 % de moins). Diviser par deux n'est pas à portée sans
  retirer des fonctions : l'essentiel du code est du contenu unique (formules, écrans, dessins, notes). Le seul endroit
  où un gain plus fort est plausible, ce sont les assemblages ; il se chiffre avant de s'y engager, parce que c'est du
  calcul.
- *Le mesuré de l'étape 5* (29/12/2026) : le code hors tests passe de 176 645 à 172 180 lignes (−4 465), dans la
  fourchette annoncée. Le gain des assemblages est chiffré : un seul moteur pour les deux appuis retirerait environ
  1 000 lignes ; il se fait à l'étape 7, famille par famille, avec la relecture (`MIGRATION_ETAPE_5.md` § 5).
- *Le mesuré de l'étape 7* (30/12/2026) : le code hors tests passe de 170 073 à 169 753 lignes. Depuis le départ de la
  migration (201 640 lignes le 27/12/2026) : 31 887 lignes de moins, 15,8 %, dans la fourchette dite ; les tests, à part,
  font 151 424 lignes. Le moteur unique des assemblages n'est PAS fait à cette étape : il est mesuré (2 391 lignes
  jumelles entre les deux appuis) et passe en tête de l'audit, ci-dessous.

## Après la migration : le verdict de l'audit, et l'ordre proposé (30/12/2026)

*La mesure est `mesures/2026-12-30_audit_apres_migration.md`. Ce paragraphe est un PLAN : il se met à jour, une ligne
faite se raye avec son commit.*

**Le verdict.** Dix-huit groupes de code sur vingt-deux sont propres (moins de 100 lignes à gagner chacun, au plafond),
trois sont à regarder (moins de 170). **Un seul est à reprendre : les assemblages métalliques**, où 4 332 lignes sont
écrites deux fois ou plus (18 % du module, jusqu'à 2 808 lignes à gagner au plafond). Sur tout le site, les copies
pèsent 3,7 % des lignes : le code ne se divisera pas par deux en le rangeant. Ce qui pèse, c'est ce que le site FAIT :
vingt modules, chacun avec son calcul et son écran, quatorze avec une note PDF (les vingt depuis le 31/12/2026).

| | Quoi | Gain attendu | Risque | Preuve | État |
|---|---|---|---|---|---|
| A1 | Les moteurs jumeaux des assemblages (l'ancienne 7-D) : un moteur par famille pour ses deux appuis, puis les briques communes aux trois familles | 1 000 à 1 500 lignes (plafond 2 808) | du CALCUL | le témoin d'identité, les notes à l'octet | à faire |
| ~~A2~~ | ~~Les restes sans risque~~ : les imports, variables et textes inutiles ; `ndc_pdf/build.py` et sa démonstration ; les unités que rien n'exécute, retirées quand rien ne les alimente, éprouvées sinon (`tests/test_branches_rares.py`) | 1 571 lignes pour A2 à A5 ensemble | nul | les suites | **fait** le 30/12/2026 : `aba6e107`, `714cc8d1` |
| ~~A3~~ | ~~Les petites jumelles hors assemblages~~ : la liste des éléments d'une note, son identification, les formules du béton armé, les traits des dessins, les dessins de la dalle et de la prédalle (le S2 d'`AMELIORATIONS_PAR_MODULE.md`), le gabarit des notes A3 et A4 paysage — chacun écrit une fois (`MODULES_SITE.md`, § 3) | dans les 1 571 | faible | le témoin d'identité | **fait** le 30/12/2026 : `783ac78d`, `27da42eb` |
| ~~A4~~ | ~~Trois écrans de plus de 1 900 lignes dans un seul fichier~~ : `api_web/plancher.py`, `soudures.py` et `sol.py` découpés par sujet (la saisie, les fenêtres, le résultat, les mots) ; le plus long a 1 331 lignes | aucune ligne : du rangement | faible | le témoin d'identité | **fait** le 30/12/2026 : `714cc8d1` |
| ~~A5~~ | ~~Le démarrage~~ : le flambement, le choix de profilé, le catalogue et les bibliothèques Acier et « Autres » s'ouvrent sans `numpy` — les contours des profilés se construisent sans lui (`acier/profiles/contours.py`). Cinq modules sur vingt s'ouvrent encore avec lui : ils calculent avec | de la vitesse, et un second lecteur du catalogue en moins | faible | les 1 419 contours au bit près | **fait** le 30/12/2026 : `38d7ac44`, `0204521f` |
| ~~A6~~ | ~~Deux contrôles du navigateur dont la mesure bouge d'un passage à l'autre~~ : un texte photographié avant d'être peint se relit ; le nombre d'étiquettes d'un dessin quitte le nom du contrôle | de la confiance | nul | le parcours entier | **fait** le 30/12/2026 : `714cc8d1` |
| A7 | L'étude des cornières (`docs/acier/corniere_excel/`) : 65 scripts, 7 783 lignes d'outils que ni le site ni les tests ne lisent — les garder (une preuve rejouable) ou les archiver sous une étiquette | jusqu'à 7 783 lignes hors tests | nul pour le site | — | **au propriétaire** |
| A8 | Les maquettes : leur générateur (`site/maquettes/`, 922 lignes) et la maquette du plancher (`docs/plancher/maquette/`, 604 lignes) — à garder tant qu'elles préparent un écran, à archiver ensuite | jusqu'à 1 526 lignes hors tests | nul pour le site | — | **au propriétaire** |

A2 à A6 sont faits en une livraison (`mesures/2026-12-30_rangement_de_nuit.md`) : 1 571 lignes de moins sur le site
(1,0 %), rien de changé à l'écran ni dans les notes. A1 en retirerait encore 1 000 à 1 500. A7 et A8 en retireraient
jusqu'à 9 309 des outils, sans toucher au site.

**La même nuit, une seconde livraison** (31/12/2026, branche `rs/nuit-notes`). Elle SE VOIT : le propriétaire a
vu les photos et donné son accord.

- Deux notes PDF que le site n'avait pas : le taux d'armature et la maturité du béton (`27540309`, `b4596d5e`).
- Des retouches d'écran : un nombre s'accorde avec ce qu'il compte, un titre ne se répète pas (`1ce8dd39`, `ce87ebdb` ;
  E29 de `CHARTE_ERGONOMIE.md`).
- Moins d'attente, aux mêmes résultats : « Proposer » du générateur SAF passe de 21,0 à 10,5 s, le choix d'un tube
  rectangulaire de 14,7 à 7,2 s, hors navigateur (`f671b690`, `c1d8c2f3` ; `mesures/2026-12-31_moins_d_attente.md`).

**Le 31/12/2026, une troisième livraison** (branche `rs/six-notes`), à la demande du propriétaire :

- les six notes PDF qui manquaient (`6b0c3c44`) : les vingt modules ont la leur ;
- les tableaux des bibliothèques : au-dessus, seulement ce qui en ouvre un autre (`356c1aaf` ; E30 de
  `CHARTE_ERGONOMIE.md`, `BIBLIOTHEQUES.md` § 11) ;
- la mise en page des notes, relue sur un document unique qui en porte une de chaque module (E31 ; `CHARTE_GRAPHIQUE.md`,
  § 8). Ce que cette relecture a proposé, et ce que le propriétaire a répondu le 01/01/2027 :
  - le garde-corps et le plancher en A3, comme les notes de l'acier : **oui** — fait ;
  - leurs textes de méthode, laissés à l'écran : **oui** — fait ;
  - la même page de garde partout : **oui**, « à chaque fois » — fait ;
  - le récapitulatif des notes de l'acier, qui continue dans la colonne suivante (choix du 12/12/2026) ou qui reste entier :
    « je ne sais pas » — il reste comme il est ; une image des deux lui est envoyée, avec la mesure : sur 157 notes relevées,
    5 le coupent (toutes des barres en acier), et le garder entier n'ajoute aucune page ;
  - la courbe de la maturité, répétée sur la seconde page : **une seule fois** — fait, pour toutes les planches à figures ;
  - les longs textes « Écarts relevés dans le classeur » des fondations de grues : **raccourcis** — fait.

Une septième proposition, née de sa question du même jour : le fichier pour SCIA d'une dalle sur sol qui se soulève en
combinaisons non linéaires d'office, et l'écran qui le dit (`docs/saf/GENERATEUR_SAF.md`). Réponse du 01/01/2027 : **plus
tard**, et pas écrit à l'aveugle — le propriétaire enverra un fichier SAF qui porte des combinaisons non linéaires, sorti de
SCIA ; c'est ce fichier-là qu'on lira et qu'on modifiera (« quand on importe, il y a toujours des bugs »).

**Le contrôle de cette livraison** s'est fait en deux fois. Le propriétaire a donné son accord le 02/01/2027.

- *Le 31/12/2026, les six notes et les bibliothèques* (`78c207ae`) : 301 suites vertes et les dix gardes des notes PDF.
  Le robot, 114 morceaux et 9 043 contrôles : au premier passage, six rouges. Quatre sont des défauts des bibliothèques,
  qu'il a TROUVÉS : le tableau des hourdis défilait au téléphone sans le montrer (deux contrôles), un choix était coupé
  dans les enrobages, une phrase écrasée à la tablette. Deux sont des règles qu'il SUIT : une bibliothèque ne garde que
  sa première colonne, le flambement a désormais un fichier. Corrigés dans `21ddb50f`.
- *Le 01/01/2027, l'ensemble, points de lisibilité compris* (`50f1756f`, version `e120a035508c164f`) : 300 suites vertes
  (21 613 contrôles), les dix gardes (663) et le robot, 114 morceaux et 9 043 contrôles, aucun rouge (en deux fois, la
  machine ayant redémarré : 29 morceaux, puis les 85 autres, sur le même site). Des 3 260 notes PDF, comparées à celles
  du site en ligne, 1 804 sont identiques à l'octet, 231 sont nouvelles et 1 225 changent de mise en page : 1 216
  gardent leur nombre de pages, garde comprise, 8 en ont une de moins, une seule une de plus (elle tenait sur une page
  et reçoit sa garde). 345 documents sont remplacés : les 240 textes figés de l'ancienne note A4 des garde-corps par une
  grille plus courte, les autres parce que l'exemple qui les porte a changé.
- *Les nombres* : douze modules gardent la forme de leur note. Leurs 1 184 notes changées, relues nombre par nombre, ne
  perdent et ne changent aucune valeur calculée. Ne disparaissent que les valeurs citées par les longs textes raccourcis
  des fondations de grues, et l'identifiant interne d'un châssis du SAF.

Ce que ce travail a TROUVÉ sur le site en ligne, et corrigé :

- garde-corps : une gorge de soudure de 0 mm, avec la platine latérale, arrêtait le calcul ; une phrase la refuse ;
- plancher : la note écrivait « f à renseigner » pour une poutre du catalogue dont le calcul connaît la nuance ;
- générateur SAF : la ligne « σ sans C2 » restait à l'écran pour une raideur de sol décochée ; le calcul était juste ;
- taux d'armature et prix des grues : une dernière page pour une ou deux lignes.

Quatre rouges étaient des tests à mettre à jour (la suite SUIT) : la règle des nombres ne connaissait pas encore les
notes A3 du garde-corps (deux contrôles), et deux erreurs volontaires du SAF visaient un texte qui avait déménagé.

**Ce qui revient au propriétaire.** Supprimer les anciennes branches et faire de `main` la branche de production chez
Cloudflare (étape 6 ; `mesures/2026-12-29_branches.md`) ; A7 et A8 ; l'historique du classeur de départ de l'étude des
cornières, retiré de la tête du dépôt le 30/12/2026 (`2e658cdb`) parce que le dépôt est public — le purger ou non ; la
décision S6 du § 1 (la pose des renforts d'une dalle par rapport à un treillis soudé) ; les 33 lignes « à trancher »
d'`AMELIORATIONS_PAR_MODULE.md` ; les questions encore ouvertes du § 4 ; reposer les marques « Vérifié » des modules,
tombées avec la migration.

**Les gros chantiers en attente** (rappel demandé le 26/12/2026 ; chacun est écrit à l'endroit cité) :

1. **Les comptes en ligne** : équipe, droits, statut validé ou diffusé, rapport de plusieurs modules, historique (§ 3 et
   question 8 ; `PROJETS_EQUIPE.md`).
2. **Chantiers et dossiers** : un nouvel écran, et une migration du format de la mémoire des notes — rien sans accord
   (§ 2 et question 7).
3. ~~Les notes PDF qui manquent~~ : écrites le 31/12/2026, à la demande du propriétaire — le flambement, la rigidité du
   sol, l'enrobage, le tableau des armatures, le catalogue des profilés et les données béton (`6b0c3c44`). Les vingt
   modules ont la leur.
4. **Ce que l'ancienne application faisait et que le site ne fait pas** (`MIGRATION_STREAMLIT.md`, § 8.3) : au catalogue,
   aux assemblages, à la rigidité du sol, aux poutres et aux dalles, aux charges sur plancher.
5. **Les modèles de dimensionnement** par module (`MODELES_DIMENSIONNEMENT.md`, une proposition à trancher).
6. **Modifier les données sur le dessin** : branché pour les assemblages, à trancher pour le reste
   (`DESSIN_CLIQUABLE_ETUDE.md`).
7. **Les hourdis** : les autres marques, les découpes, un module « choix de hourdis », les torons sur la coupe (§ 2).
8. **Le feu des poteaux et des voiles** (question 5).
9. **Le démarrage plus rapide** (§ 3 ; A5 ci-dessus en est un premier pas). Mesuré module par module le 02/01/2027
   (`mesures/2027-01-02_audit_performance.md`) : une copie d'essai ouvre un module en 0,5 s au lieu de 1,7 s, sans toucher
   à une règle de calcul. Six propositions classées ; aucune n'est commencée, elles attendent l'accord du propriétaire.
10. **Les améliorations par module** : 33 à trancher, 1 à faire (`AMELIORATIONS_PAR_MODULE.md`).
11. **La mise en page des notes de calcul** : chaque note est cotée sur 10, point par point, le 02/01/2027
    (`mesures/2027-01-02_presentation_des_notes.md`). Une note modèle d'abord (Choix de profilé), en photo ; rien n'est
    commencé.

## 0. « L'audit » : ce que c'est, ce qui en reste

- C'est l'étude INTERNE du 07/11/2026 sur l'établi (le rangement des calculs) et le démarrage
  (`REFONTE_ETABLI.md`, parties A « jury » et B « spécification », 13 lots). Ce n'est pas un contrôle réglementaire.
- Revue avec l'ingénieur le 08/11 (`REFONTE_ETABLI.md`, « Révision du 08/11/2026 ») : l'écran de la poutre est devenu
  le modèle, une grande partie du plan d'origine est abandonnée.
- Ses deux défauts de PERTE DE DONNÉES (échec d'enregistrement muet ; mémoire des notes écrasée) sont corrigés et figés
  par des tests.
- Il n'en reste qu'une OBLIGATION permanente : le GEL des calculs (`tests/test_reference_refonte.py`, 239 contrôles).
  Une retouche d'écran ne change pas un chiffre sans une raison écrite (`--geler --accepter="raison"`).
- Le reste (passer les autres modules sur l'établi compact, le démarrage, les chantiers) est de l'ergonomie souhaitée,
  pas une obligation.
- Le relevé de SÉCURITÉ qui compte vraiment est `DEFAUTS_STREAMLIT.md` (défauts des écrans Streamlit reproduits par
  les moteurs) : toujours valable.

## 1. D'abord : la sécurité des calculs (défauts non conservatifs, muets à l'écran)

| # | Défaut | Où | Taille | Décision ? |
|---|---|---|---|---|
| S1 | Poutre BA : le cisaillement prend d = h − min(lit 1 inf., lit 1 sup.), pas la hauteur utile des aciers tendus ; avec plusieurs lits, s_max et s_th sortent trop grands (+5,8 % sur le cas d'essai « audit C-1 ») | `beton/poutre/moteur.py:216` | — | **REMARQUE** — décision du 09/11 : on NE CHANGE PAS (pratique du bureau : hauteur de la barre moins l'enrobage), pas de message rouge ; à revoir peut-être plus tard |
| S2 | Choix de profilé : pas d'interaction V–M ; flambement sans moment et une seule courbe pour les deux axes : un poteau fléchi peut sortir « conforme » | `acier/choix_profil/moteur.py:315-373` | message : petit | **plus tard** (décision du 09/11) |
| ~~S3~~ | ~~Dalle, nappes empilées : un RENFORT de la direction secondaire reste au niveau de la base principale (sous sa propre nappe) : ≈ −2 % sur A_s,req mesuré, plus avec de gros Ø~~ | `api_web/dalle_positions.py` | — | **fait** : 7d7da99 (+2,0 à +6,4 % sur A_s,req, sens de la sécurité) |
| ~~S4~~ | ~~Note PDF de la dalle : elle se fait dans Streamlit, qui pose X et Y au même niveau sans le dire~~ | `api_web/note_dalle.py` | — | **fait** : 53be686 + f319a7a — la note se fait sur le site, aux axes du site, contrôlée contre son moteur à chaque note |
| ~~S5~~ | ~~Dalle (relecture du 09/11, PRÉEXISTANT depuis FUS4, ni introduit ni aggravé par la nuit) : la nappe SECONDAIRE (base, et renfort S3) se pose sur la BASE principale alors qu'elle croise un RENFORT principal plus épais, posé dans le lit de la base — les barres se traversent dans le calcul et la coupe, rien ne le dit : A_s,req secondaire sous-estimé de 6,9 % dès le mode par défaut « Treillis + renforts » (3 Ø12), 14,8 % avec un renfort Ø25~~ | `api_web/dalle_positions.axe_auto` | — | **fait** : c33dfd1 + relecture e81dda3 (la nappe secondaire repose sur la couche principale la plus haute de son lit de contact ; +5,2 à +14,8 % sur A_s,req secondaire, jamais en baisse ; aucun chiffre gelé ne bouge). *Révision DAL5b (13/11/2026)* : pour un TREILLIS, le croisement se résout de l'autre côté — le renfort principal monte SUR le treillis (+3,5 à +9 % sur la principale), les fils secondaires, soudés, ne montent plus (la secondaire revient à sa valeur sans renfort) ; S5 reste la règle des barres — `DALLES_FUSION.md` § 8.6 |
| S6 | Dalle, mode par défaut « Treillis + renforts » (relecture de S5, 09/11, PRÉEXISTANT depuis FUS3/FUS4, ni introduit ni aggravé par S5) : un treillis soudé est UNE pièce, mais le calcul et la coupe montent ses fils X sur le renfort principal plus épais et laissent ses fils Y au parement — 2,0 à 3,0 cm d'écart d'axes, contre 1,0 pour des fils soudés. Si le treillis monte entier, A_s,req PRINCIPAL est sous-estimé de 2,9 à 4,6 % (renfort Ø12 : 611,7 au lieu de 638,9 mm² ; Ø25 : 631,0 au lieu de 660,0) ; si c'est le renfort qui se pose sur le treillis (2e lit), c'est son axe qui est trop bas. Aucune géométrie physique ne donne les axes du modèle dès que Ø renfort > Ø fil | `api_web/dalle_positions` (direction principale : `pour_moteur`, `annoter`, sélecteur, gel) | moyen, puis regel | **oui** : la pose des renforts par rapport à un treillis soudé (sous, dans ou sur le treillis) |

**Examiné le 10/11/2026, pas un défaut de calcul** : pied de poteau, périmètre « EC3 seul » (la valeur par défaut du module,
Lot B bis), « Ancrages … information 108 % » sous « Conforme ». Le béton d'ancrage EN 1992-4 y est calculé EN INFORMATION
et n'entre pas dans le verdict, comme dans l'écran Streamlit (`synthese.info`, `moteur.info_keys`) ; le moteur le dit
(« non satisfait — hors périmètre, en information »). Mesuré : l'exemple publié VAL-A, 107,7 % (interaction N/V) ;
hef 100 mm, N = −50 kN, Mx = 10 kNm, 454 % sous « vérifié » — et NON CONFORME au périmètre « EC3 + EC2-4 ». L'affichage
est corrigé (2ca6264) ; le choix du périmètre par défaut est une question (14).

Puis, déjà SIGNALÉS à l'écran mais en attente d'arbitrage : ~~anciennes notes de dalle et fichiers importés non empilés
(avertissement affiché)~~ (réglé : 7d7da99, toujours empilées, un avis le dit à l'ouverture) ; défauts Streamlit marqués en rouge — bois (G seul, k_cr, flèche finale, appui, EN 338), feu
des poteaux et voiles (ancien module Enrobage, a trop faible de 15 à 25 mm), taux d'armature, maturité (décoffrage trop
tôt), cornière (longitudinale = transversale), catalogue (PRS), sol (k), plancher, flambement, choix de profilé (D1, D2,
D3, D5, D7), prédalle (couches basses croisées). Règle : Streamlit d'abord, puis le site suit.
*(28/12/2026 : Streamlit retiré, la règle devient « le site seul » — `MODULES_SITE.md` § 5 ; ces défauts sont ceux que le
site REPRODUIT encore, et chaque correction est un regel motivé de la parité gelée.)*

## 2. Ensuite : les fonctions demandées

- ~~Rejouer TOUTES les suites (`python3 lancer_tests.py --tout`) avant la prochaine publication~~ : fait le 09/11 sur
  l'intégration (f93bdb8) — 114/114 suites vertes, 8 863 OK, 0 échec (581 s sur 4 processus) ; harnais complet sans
  filtre : 2 234 OK, 0 KO (941 s). Refait après la deuxième vague (6ae211b) : 117/117 suites, 9 034 OK, 0 échec
  (589 s) ; harnais complet 2 317 OK, 0 KO (992 s). À refaire avant chaque publication qui en doute.
- Site privé : Cloudflare Access sur stab-methodes.be ET sur l'adresse .pages.dev (à faire par l'ingénieur dans
  Cloudflare ; le 07/11, .pages.dev répondait sans mot de passe).
- ~~Dalle : un nom de plus de 60 caractères fait refuser toute une ancienne note → le couper avec un message
  (petit)~~ : 410a00e (coupé à la relecture, l'avis le dit ; la saisie garde son refus).
- ~~Un lien `?note=` vers une note absente ouvre une note vide sans rien dire → message clair et « Importer .stab »
  (petit)~~ : eb0a647 (rien n'est créé ; une note d'un autre module s'ouvre par sa page).
- ~~Dalle coulée : dire ce qui n'est pas vérifié (flèche, fissuration), comme la prédalle (petit)~~ : 410a00e (même
  composant, mêmes places, et dans les observations de la note PDF) ; regel de la photo « dalle » b5581c1.
- Bibliothèque Béton armé dans la note de dalle (BIB4 bis : préremplissage, « Utiliser cette valeur », fiches) (moyen).
- Relecture de la Bibliothèque Béton armé par l'ingénieur, puis retrait de l'ancien module Enrobage (petit).
- Les 11 autres calculs sur l'établi compact, un module à la fois, relu par l'ingénieur à chaque fois : flambement,
  profil, bois, maturité ; puis plancher, sol, taux ; puis assemblages ; enfin garde-corps, soudures, cornière (gros).
- ~~Notes PDF des autres modules sur le site~~ — **sur le site** (le générateur validé de Streamlit, inchangé, aux chiffres
  du site) : poutre, dalle (CSP et prédalle), garde-corps, soudures, charges sur plancher, assemblages (toute la note :
  garde, récapitulatif, deux pages par assemblage). **Existe dans Streamlit, pas encore sur le site** : la rigidité du
  sol (`modules/rigidite_sol.py`, `_rapport_pdf` : reportlab + figures matplotlib, écrites DANS l'écran Streamlit — à
  extraire de l'écran, figures sans matplotlib ; non fait cette nuit). **N'existent pas dans Streamlit** : bois,
  maturité, taux d'armature, flambement, choix de profilé, cornière, catalogue — à CONCEVOIR avec le bureau (rien n'a
  été inventé cette nuit).
- Notes PDF, écarts relevés par la relecture du 09/11 : ~~le garde-corps REFUSE sa note quand le générateur validé
  déborde (86 des 240 états d'une grille)~~ (réglé : une page de suite, df6a8ea, relecture 4431348) ; ~~l'INDICE a deux
  sources pour les soudures et le plancher (le PDF écrivait « indice 0 » sous une note B)~~ (réglé : toujours celui de
  la note du site, six modules, df6a8ea ; regel fb7508a). Restent (à trancher, § 4) : arrondi d'un taux en bord de
  bande ; seuil d'attention à 85 % dans les notes des soudures et du plancher (et 70 % pour le tableau des cordons des
  soudures) contre 95 % à l'écran (mesuré : MODULES_SITE.md § 4 quinquies, DEFAUTS_STREAMLIT.md) ; quand la géométrie
  gouverne, la page d'un assemblage garde le η du moteur ; soudures : 2 états sur 56 d'une grille (C6 en quatre
  tronçons, Eurocode) restent refusés (ce générateur n'a pas de page de suite ; le message dit la vraie cause) ; dans
  une note de plusieurs garde-corps, « Suite p. 3 » renvoie à la 3e page DU garde-corps, pas du PDF (aucun numéro de
  page imprimé ; même convention que « détail p. 2 ») ; assemblages : les champs « Projet » et « Date » du cartouche d'un
  assemblage restent à l'écran du site et ne s'impriment jamais (ils servent encore à la « note texte » de l'écran).
- ~~Bibliothèque Acier (BIB5) : le catalogue sur le modèle de la Bibliothèque béton~~ : fait, 6ce57e7 + relecture
  b60804d. Reste : le bouton « Bibliothèque » sur « Choix de profilé » (son établi n'est pas compact : bouton et panneau
  hors de `compact()`, `bibliotheque_prefill` dans `api_web/profil.py` — BIBLIOTHEQUES.md) ; les profilés personnalisés
  (PRS), la comparaison et l'export texte ne sont que dans l'ancienne page du catalogue, masquée (les porter ou les
  laisser : § 4) ; au téléphone, le menu « Colonnes » (feuille fixe) couvre son propre bouton et le toucher qui le
  referme déclenche aussi la commande touchée (ergonomie, aucun chiffre) ; le texte des règles écrit en toutes lettres
  le 0,9 de F_t,Rd et le 235 de ε (les valeurs viennent du moteur, ces deux copies ne sont liées par aucun test) ; une
  autre copie de f_y non liée (`choix_profil` FY_EPAIS) — celle du plancher (FY_MATERIAU) est retirée, `operations.fy_materiau` lit la table unique ; `biblio_beton._champ` met des
  segments dans un `<label>` (un clic sur le libellé active le premier bouton ; corrigé côté acier seulement).
- Chantiers et dossiers (nouvel écran, MIGRATION du format de la mémoire des notes : rien sans l'accord) (gros).
- **Hourdis — les réflexions de l'ingénieur du 11/11/2026 (« pas à faire tout de suite »)**, avec l'avis donné le même
  jour ; ordre proposé : 1, 2, 3, puis 4 sur document du fabricant.
  1. *Les autres marques* (Prefer, et une autre à nommer) : conseillé. Un fichier et une ligne de `CATALOGUES` chacune,
     transcrites comme Ergon (trois lectures, empreinte, mesure datée) ; il faut leurs guides techniques en PDF, édition
     la plus récente. Les conditions propres à chaque marque (béton, feu, classe de conséquence) restent affichées : une
     comparaison entre marques se lit avec elles (petit à moyen par marque).
  2. *Les découpes* : les hourdis rétrécis sont « sciés longitudinalement dans l'axe de l'alvéole » (p. 26) et leurs
     largeurs sont publiées (SP 200 : 520 / 700 / 890 / 1 080 mm), déjà écrites dans la rubrique ; les montrer sur la
     coupe. À comprendre d'abord : les largeurs publiées ne tombent pas pile sur les axes d'alvéoles (520 pour un axe à
     504 mm du bord : joint compris ?) — à demander ou à déduire du guide, jamais à inventer (petit).
  3. *Un module « choix de hourdis »* (après Charges sur plancher) : portée, appuis, charges permanentes et variables,
     couche ou non → pour chaque profil la variante la moins armée qui suffit, puis le plus léger. L'ELU se juge sur les
     tableaux M_Rd / V_Rd,c déjà transcrits (le poids propre de CHAQUE profil compté) ; les déformations ne s'en
     déduisent pas (la contre-flèche de précontrainte n'est pas publiée) : relever aussi les COURBES DE PERFORMANCE du
     guide (vectorielles dans le PDF, lisibles comme les coupes), et retenir la plus défavorable des deux lectures. Se
     conçoit par écrit avant le code (moyen à gros).
  4. *Les torons sur la coupe* : déconseillé tant que leur position n'est pas publiée — le guide donne nombre et Ø, pas
     l'implantation, et dit (p. 28) « Vérifiez toujours la disposition des torons avant de forer ! Demandez à chaque fois
     un schéma d'implantation » : un toron dessiné à une place supposée servirait à décider où forer. À faire sur le
     schéma d'implantation du fabricant ; en attendant, une mention sous la coupe (petit).

## 3. Plus tard : le confort

Démarrage plus rapide (moteur chargé une fois) ; ~~l'indice réel (A, B…) au lieu de « Brouillon »~~ (eb0a647 ;
l'indice ne se CHANGE pas encore à l'écran, question 14) ; ~~rouvrir une note sans changer sa date~~ (eb0a647) ;
~~boutons au doigt de 44 px~~ (bc112de) ; modifier les données sur le dessin (à trancher) ; ce qui dépend des
comptes en ligne (équipe, droits, statut validé/diffusé, rapport multi-modules, historique — choix de Supabase) ;
vérification finale d'ensemble ; petit rangement du code (en partie : e043d15, daa5bcf — le reste, question 14).

Relevé à la réunion de l'étape 5 (27/12/2026), à reprendre avec la relecture des notes : **la note PDF du profilé** écrit le nom TAPÉ d'un
cas de charge avec un indice quand il porte un tiret bas (« LEVAGE_1 » : « LEVAGE » et son indice, tableau « Charges » —
`api_web/note_profil_page.py`, les cellules d'un `Tableau` du gabarit A3 composent leurs symboles). C'est déjà ainsi en ligne ; l'écran,
lui, écrit tout nom tapé tel quel (`tests/test_noms_tapes.py`). Les autres notes relues (assemblages, bois, cornière, dalle, fondations de
grue, garde-corps, plancher, poutre, Générateur SAF, soudures) l'écrivent tel quel.

**Reliquats relevés pendant la réunion de l'étape 5 (27/12/2026), non traités.** Chacun est à INSTRUIRE avant d'être corrigé
(la liste dit où regarder, elle ne vaut pas mesure) :

- *Garde-corps, la note.* Le placement des étiquettes (`rdm/placement.placer`, partagé par plusieurs modules) croît comme
  le carré de leur nombre — de l'ordre de 100 ms par composition de la vue en plan à 37 montants — et la recherche de la
  taille des textes zigzague près du but (des sommets à 5,98–6,00 pt, sous son seuil de recherche, que sa boucle finale
  accepte). Un petit garde-corps coûte plus qu'en ligne (mesure du 27/12/2026, G).
- *Garde-corps.* Une ligne de formule sans gabarit qui répète une valeur calculée ≥ 10 garde trois décimales ; le bloc
  « À vérifier · 89 % » ; les lignes I_x / I_y du groupe de soudures face aux axes du dessin ; « Plus léger qui tient » ne
  compte pas la platine (7 cas sur 60 relevés).
- *Assemblages, éclisses.* Quand aucun boulon ne loge dans la semelle, le moteur écrit une résistance NÉGATIVE
  (« −116,3 kN ») : seul son signe a été corrigé. C'est un choix de modèle : à voir avec le bureau.
- *Cornière.* « u max » s'écrit à trois chiffres significatifs.
- *Notes, le kit.* Il retire des zéros significatifs (« 0,07 »).
- *Dalle.* L'écran écrit « Hauteur 78 % », que sa note PDF ne reprend pas ainsi.
- *Plancher.* Le mot d'en-tête du refus P-8. *Enrobage.* Les textes de sa page.
- *Sol.* Deux corrections relevées dans `sol/rigidite.py`, fichier protégé tant que Streamlit le lit : elles attendent
  l'étape 3 de la migration.
- *Tests.* Lier chaque clé de `OU_COMPLETER` à un message du moteur ; `_pas_encore()` du juge du point n'a plus d'objet
  depuis que sa liste est vide.
- *Choix de profilé, deux combinaisons à égalité de taux* (relevé par le témoin d'identité, 27/12/2026) : celle qui est
  nommée « déterminante » tient au dernier chiffre d'un calcul. Elle est la même pour une même barre depuis que la mémoire
  des M_cr ne passe plus d'une barre à l'autre ; une règle écrite (à égalité, la première dans l'ordre des combinaisons)
  serait plus sûre. À instruire : elle peut changer le nom écrit dans des notes déjà gelées.
- *Doublons vus au passage* (étape 5 de la migration) : `api_web/dessin_predalle.py` répète des aides de
  `dessin_dalle.py` ; `dessin_profil.largeur_ecran` répète `commun.largeur_ecran` ; `_saisi` du sol face à
  `EC.repete`. Après l'étape 3 : le pli de la légende de l'enveloppe des grues peut descendre dans
  `beton/fondation_grue/schemas.py`.
  *29/12/2026 : les trois premiers sont réunis (première livraison de l'étape 5). Reste le pli de la légende.*

## 4. Les questions à trancher par l'ingénieur

1. ~~Poutre, cisaillement (S1)~~ — tranché le 09/11 : on ne change pas (remarque gardée, § 1).
2. ~~PDF de la dalle (S4) : sur le site maintenant ?~~ — tranché : sur le site (fait). Reste : corriger aussi Streamlit ?
3. ~~Anciennes notes de dalle et imports Streamlit~~ — tranché : toujours empilées, plus d'option (fait).
4. Ordre des défauts Streamlit signalés (proposition : bois, maturité, taux d'abord).
5. Feu des poteaux et voiles : transcription des tableaux 5.2a et 5.4 de l'EN 1992-1-2 depuis le texte papier.
6. Bibliothèque Béton armé : validée ? α_cc (0,85 ou 1,0) et γ_s du bureau (1,5) ?
7. Chantiers et dossiers (migration de format) : on y va ?
8. Comptes en ligne : Supabase, et quand ?
9. Ordre des modules à passer sur l'établi compact.
10. Cornière : les 10 questions sur le classeur Excel.
11. Plus petits : ~~jeu entre lits par défaut (1 cm ou 2,1 cm)~~ — tranché le 13/11/2026 : 2,5 cm (lot 6) ; espacement maximal et 20 % secondaire de l'EC2 pour les
    dalles ; empiler les couches basses de la prédalle ; la branche du dépôt partagé à mettre à jour.
12. Nouvelles (relectures du 09/11) : ~~S5 (nappe secondaire sur un renfort principal plus épais, § 1)~~ (fait,
    c33dfd1) ; ~~garde-corps dont la note déborde~~ (fait : une page de suite dans le générateur, df6a8ea — la mise en
    page est à confirmer, question 13) ; ~~l'indice unique d'une note~~ (fait : celui de la note du site, df6a8ea — à
    confirmer, question 13) ; ~~l'avis d'ouverture d'une ancienne dalle, au téléphone, n'est que dans l'onglet
    Résultat~~ (410a00e : dit à l'ouverture, même message, même composant) ; ~~accueil : la carte de la bibliothèque fait
    trois rangées de haut de 701 à 1 360 px (les cinq modules du Béton sur deux colonnes), et son icône est à gauche du
    titre~~ (eeb29f5 : deux rangées, l'icône au-dessus du titre, les deux bibliothèques) ; le périmètre de la prédalle
    sur chaque planche de la note ?
13. Nouvelles (deuxième vague de la nuit du 09/11) :
    - **S6** (§ 1, sécurité, préexistant) : la pose des renforts principaux par rapport à un treillis soudé — sous, dans
      ou sur le treillis ? Puis la direction principale suit (calcul, coupe, regel).
    - Dalle, notes enregistrées entre la mise en ligne du 09/11 et S5 (état en version 3) avec un renfort principal plus
      épais que la base : elles se rouvrent avec les chiffres de S5, plus sûrs, mais SANS avis (430,1 → 459,8 mm² sur la
      note par défaut avec « + Renfort » ; une nappe conforme peut passer NON CONFORME sans un mot). Un avis demande une
      version 4 de l'état (une marque de format) : rien sans accord.
    - Dalle : une couche principale SAISIE dont le dessous tombe dans l'épaisseur de la nappe secondaire n'est pas du
      lit de contact, et rien ne le signale (un avertissement serait possible).
    - Décisions prises cette nuit sans l'ingénieur, à confirmer : les champs « Identification de la note » quittent
      l'écran du site des soudures et du plancher (sans effet depuis l'indice unique ; l'état les garde pour
      Streamlit ; regel fb7508a, séparable) ; la page de suite du garde-corps est UNE page 3 « SUITE DES PAGES 1 ET 2 »,
      une colonne par colonne d'origine, le cartouche de la page 2 ; assemblages : indice par défaut « A » (était
      « 0 »), projet « Assemblages » sans nom ni chantier ; la Bibliothèque Acier est une page NOUVELLE
      (`bibliotheque-acier`), le Catalogue des profilés masqué et non renommé (une consultation n'est pas une note : pas
      de migration).
    - Seuils d'attention des notes (85 %, 70 % pour les cordons) et de l'écran (95 %, GC10) : aligner les notes, ou le
      dire dans la note ? (générateurs validés.)
    - « Suite p. 3 » dans une note de plusieurs garde-corps (numéro du garde-corps, pas du PDF) ; « Projet » et « Date »
      d'un assemblage à l'écran, jamais imprimés ; soudures C6 en quatre tronçons à l'Eurocode, encore refusées.
    - Catalogue : les profilés personnalisés (PRS), la comparaison et l'export — dans la Bibliothèque Acier, ou laissés
      dans l'ancienne page masquée ? Au téléphone, un bouton « Fermer » dans la feuille « Colonnes » ?
14. Nouvelles (lot des petits chantiers, 10/11/2026) :
    - Pied de poteau : le périmètre par défaut « EC3 seul » laisse « Conforme » un pied dont le béton d'ancrage ne
      tient pas (VAL-A : 107,7 % ; un cas d'essai à 454 %) — l'écran le dit désormais sans ambiguïté (« hors périmètre »,
      « hors verdict », phrase d'information « non satisfait »). Garder ce défaut, ou passer à « EC3 + EC2-4 » par défaut
      (Streamlit d'abord, puis le site suit) ?
    - L'INDICE d'une note se lit à l'écran mais ne s'y change pas (il vient d'un `.stab` importé, « A » sinon) : un champ
      « Indice » dans « Classer la note… » ?
    - Le module Prédalles (page redirigée vers les dalles depuis la fusion) est encore enregistré, gelé et testé, et rend
      l'ancienne arborescence : le retirer permettrait de retirer `arbre(compact=False)`, `renommer()`,
      `[data-renommer]` et le repli de `js/compact.js` (avec ses 9 photos du gel et ses tests) — on le retire ?
    - « La copie en double dans le code de la dalle » et « le test manquant des bulles d'aide » : où étaient-ils écrits ?
      Introuvables dans `docs/site/*.md` (candidat possible, non touché : `_lecture` et `_formulaire_verrouille`, en
      deux exemplaires dans `api_web/dalle.py` et `api_web/predalle.py` — REFONTE_ETABLI.md, M1) ; le contrôle des
      bulles ⓘ au doigt existe dans le harnais (filtre « doigt »).
    - En ligne : vérifier que Cloudflare Pages sert bien `X-Robots-Tag: noindex, nofollow` (`curl -I`) après la mise en
      ligne.

15. Nouvelle (fondations de grues, 12/11/2026) : **les valeurs du bureau pour les options de conception du plan** —
    retours (la pratique « arrêt à 10 cm sous la face opposée » par défaut ?), zones d'étriers serrés, latérales,
    passage des brins aux cadres des cages, perfos, niveaux, coupes, textes, table de mise en page, cartouche. La liste,
    question par question, avec la valeur d'aujourd'hui (Greenwood) : `docs/beton/FONDATIONS_GRUE_OUVRAGE.md` § 5.
    Chaque réponse ira dans une option, dans le classeur Excel, ou dans le code.
    Décidé le 12/11 au soir : on garde tous les exports tant que RBAR travaille ; à terme trois (DWG, PDF, Excel), l'Excel
    remplissant un classeur type aux cases à remplir colorées ; un aperçu des plans au centre de l'écran quand le moteur
    de RBAR sera là (`docs/beton/FONDATIONS_GRUE.md` § 9.2 et § 9.3).

16. Nouvelle (réunion de l'étape 5, 27/12/2026) : **la pastille du verdict dans l'en-tête du téléphone**. Depuis le
    25/12/2026 elle est un MOT (« Conforme », « À vérifier », « Non conforme »). À 390 px, le nom d'une note neuve des
    Assemblages (« Assemblages métalliques », 201 px) n'a plus sa place à côté d'elle (175 px) et finit par « … » ; un nom
    tapé long finissait déjà ainsi. Le contrôle des boîtes le sait et le dit (`site/web/verifier_boites.js`,
    `nomDeNote`) : il rougirait si le nom était coupé net. Un pictogramme à la place du mot rendrait sa place au nom :
    on le fait ?

## 5. Ce qui se fait sans attendre de décision (session de nuit)

~~S3 (renfort empilé, avec test et regel motivé)~~ (fait, 7d7da99) ; ~~les messages rouges de S1 et S2~~ (S1 : pas de
message, décision du 09/11 ; S2 : plus tard) ; ~~le nom
long coupé ; le lien vers une note absente ; « non vérifié » de la dalle coulée~~ (le lot des petits chantiers) ; BIB4 bis ; puis le premier module de
la liste des 11 (sans le publier comme « fini » avant la relecture de l'ingénieur) ; enfin `lancer_tests.py --tout`.
