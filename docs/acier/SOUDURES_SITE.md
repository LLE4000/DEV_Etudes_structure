# Soudures sur le site « Stab Méthodes »

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

> **Relecture indépendante du 07/11/2026** — aucun défaut **non conservatif** trouvé : sur 25 cas choisis à la main
> (chaque configuration, chaque jonction, Eurocode directionnelle / simplifiée / ELS, cas à la limite η = 0,95 · 0,9499 ·
> 0,995 · 1,000 · 1,004, efforts nuls et énormes, cordons qui ne comptent pas, calculs impossibles), le site passé par
> `api_web/routeur.traiter` affiche les mêmes chiffres que l'écran Streamlit rejoué (η, quatre lectures, cordons,
> points, messages, efforts réduits, formules, dessins, encart). Corrigé à la relecture : saisies hors de portée
> (§ 4), notes abîmées refusées en français, indices et signe « − » des dessins et tableaux, arrondi des limites aligné
> sur les formules du moteur, correspondance des repères d'efforts (§ 3), défauts 11 à 15 ci-dessous.

> **L'écran « phrase » (04/12/2026 et 07/12/2026, RS5 partie 1/4)** — l'établi des soudures devient « une phrase, un dessin, une
> carte » (cahier de l'écran ; disposition `phrase`, `site/web/constantes_site.DISPOSITION_PHRASE`). La phrase et les
> éditeurs de ses mots : `api_web/soudures_phrase.py` (tous les éditeurs rendus cachés, **aux chemins de l'écran
> Streamlit** : la parité des champs de la § 2 tient, les champs ajoutés sont nommés dans `AJOUTS_VOULUS`) ; la carte
> unique : `api_web/soudures_carte.py` ; le dessin (vues Assemblage et Efforts) : `api_web/soudures_dessin.py`, à partir
> de la scène commune à l'écran et à la note (`acier/soudures/scene.py`). La note neuve est la feuille des préréglages,
> sans cas par défaut ; un gabarit y attend sa charge comme une tuile (§ 4). La couche d'interaction (`site/web/js/soudures*.js`) n'est chargée que pour cette page
> (`js/etabli.js`). Preuves : `tests/test_soudures_phrase.py`, `tests/test_soudures_scene.py`, la section « soudures »
> de `site/web/verifier_site.js` (P1 à P14 aux cinq formats, sur le vrai moteur ; P13, la note PDF, au PC). Les § 3 et 6
> ci-dessous décrivent l'écran « phrase » (l'établi d'avant : un court historique en fin de § 3). La note PDF (07/12/2026, RS5 partie 2) : une feuille « à la main » par
> cas — le titre est la phrase de l'écran, le croquis est la scène commune — et ses annexes (`SOUDURES.md` § 7). La question du moteur sur un cordon libre long
> (« recouvrement ? », §4.11) se répond dans la carte (`recouvrement` : oui ou non) et se change dans l'éditeur du mot « forme ».

Le module `soudures` du site (`api_web/soudures.py`, établi `soudures`) reprend l'écran Streamlit `modules/soudures.py`
(le secours, inchangé). Le **calcul** est celui du moteur `acier/soudures` (sans Streamlit, décrit dans
[SOUDURES.md](SOUDURES.md)) : les deux écrans appellent la même fonction, `acier.soudures.etat.verifier(cas)`. Il n'y
avait donc rien à extraire ; ce qu'il fallait prouver, c'est que le site donne au moteur **le même état** que l'écran
Streamlit, et qu'il **affiche les mêmes chiffres**.

| Fichier | Rôle |
|---|---|
| `api_web/soudures.py` | le module du site : état de la note (des cas), gorges, sélecteurs, réponse de l'écran |
| `api_web/soudures_mots.py`, `soudures_saisie.py`, `soudures_ecriture.py`, `soudures_resultat.py` | les menus, les bornes et les nombres ; les champs ; ce qu'un geste sur la phrase écrit ; le verdict, les tableaux, les vues (30/12/2026 : un fichier par sujet) |
| `site/web/css/modules/soudures.css` | ce que l'établi ajoute à la charte : tableaux de la toile, cartes des cordons libres |
| `tests/test_api_web_soudures.py` | la parité avec l'écran Streamlit (rejoué), ce que le site affiche, les refus, les mutations |
| `docs/acier/SOUDURES_SITE.md` | ce document |

Moteur importé, sans ses fichiers d'écran : `configurations`, `criteres`, `dessin` (encart de la gorge), `etat`,
`formules`, `methode`, `schemas` (dessins de dessinateur) ; `acier/profiles` (catalogue). Le relevé du paquet du moteur
(`site/web/construire.py`) le vérifie : bibliothèque standard et numpy seulement. La **note PDF** est faite sur le site,
dans le navigateur, par le générateur du module (`acier/soudures/note.py`, au gabarit A3 des notes acier depuis le
13/12/2026 : son développement `developpement.py`, sa page `note_a3_textes.py`, son croquis `croquis.py`) que charge le
paquet de la note (`api_web/note_cas.py`, `NOTE` de `api_web/soudures.py`) : la garde, puis la note de chaque cas, toute
la note en un document (`generer_document`) ; l'option « sans les taux » de la note du site passe au générateur (audit du
28/11/2026, SDR-15 : ce paragraphe disait « jamais `note.py` », périmé depuis le 09/11/2026).

## 1. Ce que le site reprend de l'écran Streamlit — et seulement cela

L'écran Streamlit porte quelques effets de saisie dans son code d'écran ; le site les reprend **à l'identique**, et le
test les rejoue contre l'écran réel :

- la case « par tronçons » : cochée, `n = max(1, n)` ; décochée, `n = 0` ;
- le tableau des cordons libres (C8) relu comme `elements_depuis_lignes` le relit à chaque affichage : cellule vide
  → défaut du type, côté ±1, retours d'angle « non », noms complétés ;
- « ＋ Cas » : une console C3 qui garde la méthode du cas ouvert ; « Copier » ; « Supprimer » (le cas d'avant devient
  le cas ouvert) ; « Prendre la valeur Eurocode » : `k = round(k équivalent, 1)` ; « Revenir à 100 » ;
- le changement de configuration (`etat.changer_config` : défauts de la configuration, nuances et méthode gardées) — d'un cas
  d'origine ; sur l'écran « phrase », la charge attend d'être saisie (§ 4) ;
- l'ouverture d'un fichier JSON de l'écran (tous ses cas, BOM accepté) ;
- les **minimums** de chaque champ (`min_value` de l'écran) : `MINIMUMS`, écrits en `data-min` et appliqués au refus.

Les textes et listes recopiés (méthodes, critères, aides, frontaux, semelles, pénétration, gravité) sont **nommés** en
tête du module ; le test les relit dans le source de l'écran.

## 2. La preuve de parité (`tests/test_api_web_soudures.py`)

L'écran Streamlit est **exécuté** (`modules.soudures.show()`) avec un faux « st » qui enregistre chaque widget (sa
clé, son chemin dans l'état, son minimum, ses options, son rappel), chaque texte affiché, et qui sait cliquer un bouton,
éditer le tableau C8 (un vrai DataFrame) et fournir un fichier. Résultats au 07/11/2026 (après relecture) : **206 contrôles, 0 échec**.

- **Calcul et affichage** — 200 cas tirés au hasard (25 par configuration, dont ~30 % de calculs impossibles : tronçons
  qui ne tiennent pas, cordons alignés, aucun cordon utile) : l'état relu par les deux écrans est **identique**, le
  moteur rend les mêmes nombres **au bit près** (taux, points, propriétés du groupe, comparaison, messages,
  résistances), et les deux écrans affichent les mêmes chiffres : η du verdict, quatre lectures, messages et leur
  gravité, tableau des cordons (a, l, l_eff, |f| max, nature, point), détail par point (|f|, σ⊥, τ⊥, τ∥, σ_c, quatre taux),
  efforts réduits au point de référence, formules du point gouvernant (chacune présente dans la fenêtre de calcul).
- **Champs** — pour chaque configuration et chacune de ses variantes (jonction angle / partielle / pleine, semelles et
  âme, tronçons, support plat ou poteau, C7 pleine ou partielle) : chaque champ de l'écran Streamlit existe sur le site
  et le site n'en invente aucun ; mêmes minimums ; mêmes options de menu. Le support (« plat » ou un poteau I/H) est un
  menu unique dans l'écran, deux menus sur le site (famille, puis taille) : ils atteignent exactement la même liste.
- **Saisie** — 1 328 saisies (chaque nombre, case, menu, côté soudé de C4, tronçons, configuration, identification,
  dans chaque variante), en exécutant le rappel de l'écran : même état des deux côtés. Les boutons (＋ Cas, copier, supprimer
  le 1er / 2e / 3e cas, choisir un cas, k Eurocode, revenir à 100, ouvrir un fichier) et dix éditions du tableau C8
  (gorge, coordonnées, nom, côté, tronçons, rayon, ligne neuve, ligne retirée) : même note.
- **Mutations** — chaque garantie rougit quand on casse ce qu'elle surveille : relecture C8 faussée, nature des cordons,
  gravité des messages, écriture des messages, relecture C8 supprimée, minimum de gorge, « ＋ Cas » qui perd la méthode,
  k Eurocode arrondi à l'unité, parenthèses des carrés.

- **Relecture (section F)** — saisie hors de portée refusée (et sa mutation : sans borne, le moteur déborde), note
  `.stab` à 1e300 refusée, n de tronçons borné, notes abîmées refusées en français, cordon C8 « -1 » et cas « 99 » non retirés en
  silence, sélecteur lu en entier
  (« a = 1e300 mm » n'est plus « a = 1 mm »), indices des dessins (et l'inverse exact : rien d'autre ne change dans le
  SVG), encart de la gorge, signe « − », limite F_adm écrite comme la formule (et sa mutation), indices des messages,
  correspondance des repères d'efforts lue au moteur, pastille du verdict.

Lancement : `python3.12 tests/test_api_web_soudures.py` (environ 20 s). Le contrat commun :
`python3.12 tests/test_api_web_modules.py soudures` (17 contrôles).

## 3. L'écran du site : une phrase, un dessin, une carte (07/12/2026)

**La phrase** (`api_web/soudures_phrase.py`, composée à un seul endroit ; elle titre aussi la note PDF et le résumé du
`.stab`) dit tout le cas : « Plat sur âme · soudé en C 150 / 200 / 150 · 3 passes · a 10 · Vy −32,5 kN à 260 du plat ·
EC3 directionnelle · S235 » ; d'un gabarit, sa soudure entière : « p 6 + a 3 · deux faces · par tronçons 3 × 60 », « semelles a 5, extérieur
seul · âme a 4 » (24/12/2026). Chaque MOT se touche et ouvre son éditeur (une bulle au PC, une feuille avec le pavé du site
au doigt) :

| mot | ce qu'il règle |
|---|---|
| pièce | les 8 tuiles (une ligne, deux parallèles, C à gauche ou à droite, rectangle, cercle et arcs, contour de profilé, Personnaliser) et les gabarits C1, C2, C3, C5, C7 ; un plat : 1 plat · 2 plats symétriques · 2 plats, efforts par plat (« Personnaliser » : un cas sous la charge d'un plat, ou un cas par plat) ; un tube ou un profilé : le catalogue (« 88 » → CHS 88,9×…) |
| pose | debout sur platine · contre paroi · sous une platine · incliné α · orientation libre (l'axe du joint en X, Y, Z ; le moteur en fait la base directe) |
| forme | les bords soudés (et « une partie du bord ») ; un tube rond : tout autour · un arc · × 2 opposés · n répartis, chaque arc par sa longueur et « centré à » (replié : départ et balayage), « + arc » ; un tube carré ou rectangulaire, un profilé : tout autour ; un cordon de plus de 150·a : recouvrement ou non, une fois répondu |
| dims · passes | les longueurs du plat ; une passe par bord ou une passe autour des angles |
| gorge | a ; « même gorge · par cordon » (un champ par bord, ou par arc) ; les gorges proposées, chacune recalculée ; en cordons libres, p pour une pénétration partielle, et rien pour une pleine pénétration : son épaisseur t est sur la ligne du cordon |
| charge | Vy, Vx, Mz (et leurs boutons de sens), replié « hors plan » N, Mx, My ; « en un point · torseur en G » ; deux plats symétriques : « au total », et dessous la charge d'un plat que le moteur nomme |
| position | la distance de R au plat, son décalage, sa hauteur ; un tube : la hauteur au-dessus du pied |
| méthode · acier | EC3 directionnelle, simplifiée, Bureau k ; les nuances, les épaisseurs, le référentiel |

La chaîne « Suivant › » enchaîne les mots à régler (pièce plane : dimensions → gorge → charge → position). Un calcul part
à chaque valeur validée, jamais à chaque frappe.

**Le dessin** (`api_web/soudures_dessin.py`, sur la scène commune `acier/soudures/scene.py`, celle du croquis de la note)
a deux vues, « Assemblage » et « Efforts dans les cordons ». On soude ou désoude en touchant un bord (sa pastille), on
glisse la charge et les poignées d'un arc, on touche une cote pour l'éditer, un cordon ou une flèche pour sa fiche
(déposé, efficace, gorge, |q| max, ∫q ds, son moment en G). La vue Efforts montre R, G, la ligne de charge, le bras coté,
Mz,G, les flux q aux stations du moteur (q direct, q moment sur demande), les faces tendue et comprimée d'une flexion hors
plan, et une légende dont la flèche est à l'échelle du dessin. Toutes les étiquettes sont placées par la scène : aucune
n'en recouvre une autre.

**La carte** (`api_web/soudures_carte.py`) : le taux (écrit par `affichage.taux_texte`), le statut, la méthode, le point
qui gouverne et ses ex æquo, puis G, Mz,G et le bras. Repliés : Pourquoi (Leff, A, G, inerties, transport, q direct + q
moment = q, gorge, critère, bilans ; la règle de la main droite), les quatre lectures, cordons, points, contrôles,
référentiel. Au téléphone, elle est épinglée en bas (72 px au plus) et s'ouvre au toucher.

**Les formats** : PC et tablette paysage, la carte à droite ; tablette portrait, sous le dessin ; téléphone, la phrase en
haut, le dessin, la carte épinglée ; en 390 × 500 la phrase tient sur une ligne qui défile. Au doigt, chaque cible fait
44 px ; la feuille d'un mot et le pavé laissent au dessin au moins 120 px en 390 × 500 (200 px en 390 × 844), le mot
charge compris.

**Gestes mesurés** (harnais, § 6) : le C du bureau en 8 au plus, ses variantes en 1, 2, 1, deux plats symétriques en 3, le
montant CHS en 8 au plus, 40 mm à 45° en 3 (forme, un arc, 45).

*L'établi d'avant (jusqu'au 03/12/2026)* : des rubriques repliables (Assemblage, Géométrie, Soudure, Efforts, Aciers,
Méthode), une ligne par cordon avec sa fenêtre de calcul et son sélecteur de gorge, les quatre lectures au premier
écran, les dessins du kit (`schemas.vues`). Ses champs restent rendus (cachés) aux chemins de l'écran Streamlit : la
parité de la § 2 tient ; les gabarits C1 … C7 gardent leurs dessins et leurs fenêtres de calcul.

## 4. Ce qui est couvert, ce qui ne l'est pas

Couvert (liste de l'écran Streamlit cochée une à une) : barre d'outils (cas, ＋ Cas, copier, supprimer, nom, ouvrir un
JSON), switch et sa phrase, huit configurations et tous leurs champs, jonctions et gorge de pleine résistance, tronçons
partout où l'écran les offre, support plat ou poteau du catalogue, profilé / tube du catalogue, côtés soudés de C4,
tableau des cordons libres (segments et arcs), point de référence, nuances, efforts et leur réduction, méthode (critère,
γ_M2, k, g, γ_F, k Eurocode, revenir à 100), identification, méthode et sources ; résultat (η, phrase, ligne de méthode,
quatre lectures, messages), dessins, encart de la gorge, **carte des taux** (= les lignes du Résultat, une jauge par
cordon), onglet Cordons (propriétés, tableau, cordons exclus), onglet Détail (tableau par point, formules).

La **note PDF** est couverte : bouton « Note PDF » de la note, faite par le générateur validé (`api_web/note_cas.py`) ;
une note qui ne tiendrait pas dans sa mise en page est refusée avec un message, jamais tronquée.

Pas couvert :

- l'**enregistrement au format JSON de l'écran Streamlit** : le site enregistre sa note en `.stab` (le même état,
  enveloppé) et **lit** le JSON de l'écran, mais n'en écrit pas (besoin commun : une brique « télécharger un fichier »
  propre au module) ;
- le **téléphone** : l'établi n'a pas encore la barre d'onglets Données / Dessin / Résultat des maquettes ; sous 700 px
  seul le cadre Données est visible (besoin commun, tous modules).

Écarts **voulus** (le test les vérifie) :

- **la charge d'un gabarit** (24/12/2026, CROI-07 ; `tests/test_soudures_gestes.py`) : choisi sur l'écran « phrase » — depuis
  la note neuve, une tuile ou le menu « Type » —, il est « Charge à poser » : champs vides, ni taux, ni ★, à l'écran comme dans la
  note, tant qu'aucune charge n'est saisie ; une charge saisie avant n'est jamais remplacée par une autre. L'écran Streamlit, et un
  cas qui vient de lui (sans les réglages `ecran`), gardent la charge d'exemple du moteur ;
- C7 en pleine pénétration : « pénétration p » et « deux faces » ne sont montrés qu'en partielle (ni le calcul ni le
  dessin ne les lisent en pleine) ;
- un segment devenu arc prend le rayon et les angles par défaut d'un arc (l'écran lui laisse r = 0, refusé ensuite) ; un
  arc devenu segment prend le segment par défaut (l'écran en fait un segment de longueur nulle) ;
- deux cordons libres du même nom sont refusés (voir défaut 4) ;
- la couleur des taux est le code du bureau (`C.niveau` : rouge > 100 %, vert foncé 95–100 %, vert pâle < 95 %) ;
  l'écran Streamlit colore en orange dès 85 % et sa pastille dit « attention » dès 85 % (`etat.SEUIL_ATTENTION`) ;
- « Calcul impossible » : le verdict donne la **raison du refus** ; l'écran Streamlit montre le premier message, souvent
  une simple note d'espacement des tronçons ;
- les messages du moteur sont écrits à la française (98,1 N/mm²) et un nombre négatif au carré entre parenthèses
  ((−157,9)²) : écriture seulement, aucun nombre ne change ;
- **portée des nombres** : toute saisie au-delà de 1 000 000 en valeur absolue (mm, kN, kN·m) est refusée avec un
  message (`BORNE`), et une note qui en porte est refusée : l'écran Streamlit l'accepte puis s'arrête sur
  `decimal.InvalidOperation` (défaut 11) ;
- **tronçons** : au plus 100 par cordon (`N_TRONCONS_MAX`, écrit en `data-max`) — l'écran Streamlit n'a pas de
  maximum ; au-delà, une ligne de résultat et une fenêtre de calcul par tronçon rendent l'écran illisible (200
  tronçons : 400 lignes, 2,5 Mo de fenêtres).

## 5. Défauts trouvés dans l'écran Streamlit (reproduits ou refusés, jamais corrigés en silence)

1. **Valeur hors liste lue d'un fichier** : un menu dont la valeur n'est pas dans la liste affiche la **première
   option** alors que le calcul prend la valeur du fichier (g = 9,8 N/kg s'affiche « 9,81 » et calcule 9,8 ; une nuance
   inconnue s'affiche « S235 » et le moteur la remplace en silence par S235). Le site **refuse** une telle note et dit
   pourquoi (`controler_cas`).
2. **Côté d'un cordon libre** ≠ ±1 dans un fichier : ramené en silence à +1 par la relecture du tableau. Refusé.
3. **Valeur sous le minimum d'un champ** dans un fichier (gorge 0,5 mm) : l'écran s'arrête sur
   `StreamlitValueBelowMinError` (vérifié). Le site refuse la note avec un message ; à la saisie, une valeur sous le
   minimum est refusée (« Au moins 1 mm… »), la note reste intacte.
4. **Deux cordons libres du même nom** : leurs résultats se mêlent en une seule chaîne (deux cordons de 200 mm deviennent
   « cordon A » de 400 mm dans le tableau). Le site refuse le nom en double.
5. **Type d'un cordon libre changé dans le tableau** : segment → arc de rayon nul (refusé par le moteur), arc → segment
   de longueur nulle. Le site pose les valeurs par défaut du nouveau type.
6. **« Par tronçons » coché** : n = 1 ; sur un pourtour (C6) un seul tronçon → « Refus : cordons alignés » et calcul
   impossible. Reproduit (parité) ; le verdict du site dit la raison.
7. **Verdict d'un calcul impossible** : le premier message, pas le refus (voir § 4).
8. **Nombres des messages du moteur** formatés à l'anglaise (« 98.1 N/mm² », `:g`) dans l'écran et la note.
9. **Substitution « −157,9² »** dans les formules du moteur (écran et note) : se lit −(157,9²) ; le moteur calcule bien
   (−157,9)². Écriture corrigée sur le site, et dans la note PDF depuis l'audit du 28/11/2026 (`formules.parentheses`,
   source unique des deux) ; l'écran Streamlit garde l'ancienne.
10. **Noms non échappés** : l'encart de la gorge (`dessin.encart_gorge`), le tableau des cordons, le détail par point et
    la phrase du résultat écrivent les noms de cordon (saisis en C8) tels quels dans le HTML de l'écran Streamlit. Le
    site les échappe (test d'échappement avec un nom piégé).

11. **Saisie hors de portée** : gorge, effort ou coordonnée de 1e300 → l'écran s'arrête sur `decimal.InvalidOperation`
    (vérifié, faux « st ») ; avant la relecture, le site rendait une erreur Python. Refusé (§ 4).
12. **Arrondis contradictoires** : les formules du moteur arrondissent « demi vers l'extérieur » (F_adm = 490,5 →
    « 491 N/mm »), les tableaux de l'écran (`f"{x:.0f}"`) « au pair » (« 490 »). Sur le site, le verdict et le tableau de
    la fenêtre suivent la formule ; les tableaux des cordons et des points gardent l'arrondi de l'écran (parité).
13. **Deux noms pour un effort** (C5, C6, et C1, C2, C3, C4, C7) : V_z saisi s'appelle V_y dans la vue de face et les
    efforts réduits, M_y devient M_x, T devient M_z ; en C3, V vers le bas devient −V_y. L'écran Streamlit ne le dit
    nulle part ; le site écrit la correspondance (lue au moteur). Les dessins ne sont pas renommés (moteur partagé).
14. **Symboles des dessins** écrits « h_p », « V_y », « b_pl », « fu/(βw·γM2) » (soulignés et lettres collées) dans
    l'écran Streamlit ; indices sur le site.
15. **Étiquettes superposées (C8)** : un arc dont le point le plus à gauche tombe au milieu d'un segment (cas par défaut
    + « Ajouter un arc ») écrit « cordon 1 · a 5 » et « arc 3 · a 5 » l'une sur l'autre — dessin du moteur
    (`schemas.py`), partagé avec l'écran Streamlit et la note : non corrigé ici.

## 6. Vérification dans le navigateur

Le harnais du module : `python3 site/web/outils/serveur_local.py <port>` puis
`python3 outils/parcours_parallele.py http://127.0.0.1:<port> <dossier> --module soudures` (la section « soudures » de
`site/web/verifier_site.js`, sur le vrai moteur dans Chromium, aux formats 390 × 844 tactile, 390 × 500, 820 × 1180,
1180 × 820 et 1440 × 900). Les parcours :

| # | ce qui est joué | ce qui est contrôlé |
|---|---|---|
| P1 | le C du bureau, note neuve | 8 gestes au plus ; 19,8 %, G, Mz,G, bras, la phrase ; Pourquoi (J, q) |
| P2 | les variantes au dessin | 22,7 / 97,3 / 11,2 / 18,3 %, données gardées |
| P3 | méthodes et seuils | 99,8 / 100,2 / 46,9 % ; carte = ◉ = PDF |
| P4 | vue Efforts | bras, Mz,G, échelle, tirets et pointillés, Σ q = −F, bulle du point |
| P5 | deux plats | « Vy au total » ; 19,8 % par plat, total et par plat ; refus du ½ ; plat avant 23,6 % |
| P6 | montant CHS 88,9×4 | 15,6 %, ±X, My,G ; axe neutre et faces ; contre paroi 0,4 % ; une gorge a 3 → 20,9 % |
| P7 à P9 | arcs, arête de 100 dont 40, doublons | fiche de l'arc, Leff 30 ou refus, « Garder un » |
| P10 | au doigt | loupe, « Lequel ? », phrase sur une ligne, le dessin ≥ 120 px (390 × 500) ou 200 px pour les mots gorge, charge, position |
| P11 | au clavier | toute la saisie de P1 sans souris |
| P12 | migration | une note v1 et un C6 recalculés |
| P13 | note PDF | titre = phrase, η = carte, la ligne des actions, trois cas |
| P14 | rechargement | phrase, dessin, carte et volets identiques |

Chaque vue est mesurée comme l'œil la voit : aucune étiquette ni aucun texte du dessin n'en recouvre un autre, rien ne
sort de la toile, aucune erreur de console. Tous les textes du dessin de la SCÈNE sont comptés (07/12/2026 : noms des
pièces, faces, axe neutre, repère) ; sans place libre, une étiquette secondaire (un ex æquo, le nom d'une face, Mz,G sur
une toile de 390 × 330) se tait plutôt que d'en couvrir une autre — la carte dit le même nombre. Le dessin du KIT d'un
gabarit C1 … C7 (`schemas.py`, partagé avec la note et la cornière) ne compte que ses étiquettes à fond (§ 5, 15).

Dernier passage (07/12/2026, RS5 partie 4) : `--module soudures` 600 contrôles, dont 549 pour les parcours P1 à P14 aux
cinq formats, sans échec ; le seul rouge est le morceau `note_pdf` sous un `python3` 3.11, qui ne lit pas
`site/web/construire.py` (hérité ; vert sous 3.12).
