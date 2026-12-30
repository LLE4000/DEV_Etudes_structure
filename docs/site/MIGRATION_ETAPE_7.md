# Migration, étape 7 : relire le calcul — le plan

Plan écrit le 30/12/2026, après la mise en ligne des étapes 5 et 6 (`6c2d69fe`, le 29/12/2026 à 22 h 39 UTC). Il dit ce
que l'étape 7 relit, dans quel ordre, et où elle S'ARRÊTE. C'est un plan : il se corrige en cours de route, et chaque
livraison laisse sa mesure datée dans `mesures/`.

## 1. Ce que le propriétaire a demandé

- « Et après aussi revérifier encore une fois toutes les lignes de code, que tout soit bon et qu'il n'y ait jamais
  d'erreur. » (25 et 26/12/2026)
- « Le but, ce sera vraiment de réduire le nombre de lignes de code pour qu'on ait le truc le plus fluide, le mieux
  organisé. » (26/12/2026)
- « À un moment donné, il faut limiter, sinon tu vas en faire 10 000, 100 000, et on ne s'en sortira jamais. »
  (29/12/2026)

Le temps de la semaine est compté. L'étape se fait donc par ordre de risque, et chaque livraison se suffit : ce qui
n'est pas fait reste écrit ici, avec sa borne.

## 2. Le constat, mesuré le 30/12/2026 sur `6c2d69fe`

La mesure : `mesures/2026-12-30_carte_du_calcul.md`.

- **Le calcul a déjà été relu deux fois**, module par module : 21 suites d'audit (`tests/test_audit_*.py`, 14 ;
  `tests/test_audit2_*.py`, 7). Les assemblages, que ces suites ne lisent pas, sont tenus par les références des outils
  d'origine du bureau (`tests/ref_*.json`), par les exemples publiés du guide SCI P358 (`acier/assemblages/sci.py`,
  `tests/bancs_assemblages/`) et par la validation du pied de poteau (`docs/validation/`).
- **Les suites font tourner presque tout le calcul** : 5 164 unités de calcul et de dessin sur 5 305 (67 900 lignes
  sur 68 824, 98,7 %) sont exécutées par au moins une suite de moteur, d'audit ou d'origine.
- **Ce qu'aucune suite n'exécute est court, et c'est là qu'on relit** : 112 unités entières (584 lignes), dont 62
  MORTES (278 lignes : aucun code vivant ne les nomme) et 50 NOMMÉES (306 lignes) ; et, dans les unités que les suites
  exécutent, 414 branches de calcul jamais prises (824 lignes).
- **Les moteurs jumeaux des assemblages** (poutre–poutre et poutre–poteau, trois familles, six moteurs) : 1 057 lignes
  identiques des deux côtés ; un seul moteur pour les deux appuis retirerait environ 1 000 lignes
  (`MIGRATION_ETAPE_5.md`, § 5).
- **Les commentaires** : plus de 400 lignes nomment encore l'ancien écran ; une vingtaine en parlent au présent
  (`MIGRATION_STREAMLIT.md`).

## 3. Les règles

- Un défaut NON CONSERVATIF passe devant tout le reste. Il se corrige SEUL, dans son commit, avec le contrôle qui
  rougit si on retire la correction, et il se dit au propriétaire le jour même.
- Un choix de MODÈLE ne se change pas sans le bureau : il se signale.
- La valeur attendue d'un contrôle neuf se calcule À LA MAIN, depuis la norme et sa clause — jamais en recopiant ce que
  le code rend.
- On retire ce qui est mort ; on ne retire pas ce qu'on n'a pas compris.
- Chaque livraison a sa borne, écrite AVANT de commencer (§ 5). Ce qui déborde attend la livraison suivante.

## 4. La preuve

- **Du code retiré** : la carte (aucune suite ne l'exécute), la fermeture des noms (aucun code vivant ne le nomme), les
  pages et les scripts du navigateur (aucun ne le nomme) ; puis la porte.
- **Une branche relue** : un contrôle neuf qui l'exécute, sa valeur attendue calculée à la main ; ou la preuve que rien
  ne peut l'atteindre, et elle part.
- **Deux moteurs réunis** : le témoin d'identité des assemblages (168 parcours, 3 335 réponses, 601 notes PDF), et la
  table des écarts entre les deux côtés — chacun classé « tient à l'appui » ou « hasard ».
- **Avant toute mise en ligne**, la porte, qui ne grossit pas : les suites, les notes PDF, le navigateur.

## 5. Les livraisons, dans l'ordre

| | Livraison | Borne | Effet attendu |
|---|---|---|---|
| 7-A | La carte du calcul | une mesure | faite le 30/12/2026 : elle borne la suite |
| 7-B | Le code mort | les 62 unités mortes (278 lignes) | environ 250 lignes de moins |
| 7-C | Ce qu'aucune suite n'exécute, module par module | 414 branches (824 lignes) et 50 unités (306 lignes) | des contrôles à la main ; du code retiré |
| 7-D | Les moteurs jumeaux des assemblages, une famille à la fois | trois familles : plat d'âme, platine d'about, doubles cornières | environ 1 000 lignes de moins |
| 7-E | Les en-têtes qui parlent au présent de l'ancien écran | une vingtaine | aucun effet sur le calcul |

L'ordre de 7-C suit la conséquence d'une erreur : les assemblages, les soudures, le garde-corps, le choix de profilé,
la rigidité du sol, les charges sur plancher, les cornières, les fondations de grues, la maturité, le générateur SAF,
les poutres en bois, les poutres en béton armé, le taux d'armature, les dalles, le catalogue, les données béton, les
bibliothèques ; puis le code commun et les prix des grues, qui ne dimensionnent rien.

## 6. Ce qui n'est PAS dans l'étape 7

- Relire une troisième fois les 67 900 lignes que des suites de moteur exécutent déjà : ce n'est pas à la portée d'une
  semaine. L'audit d'après la migration dira, module par module, s'il faut y revenir.
- Les défauts de calcul CONNUS, qui sont des décisions du bureau (`SUITE_DU_CHANTIER.md`, § 1) : l'effort tranchant des
  poutres à plusieurs lits (S1 : décidé le 09/11/2026, on ne change pas), le choix de profilé sans interaction entre
  effort tranchant et moment (S2 : remis à plus tard), la pose des renforts par rapport à un treillis soudé dans les
  dalles (S6 : une question posée au bureau), et les défauts signalés à l'écran en attente d'arbitrage.
- Reposer les marques « Vérifié » : elles se reposent quand le code ne bouge plus.
- L'audit d'optimisation et le rappel des gros chantiers en attente : après cette étape.

## 7. Journal

- 30/12/2026 — **7-A faite**. Les 295 suites sont jouées une fois sous un outil de couverture (5 172 s, aucune rouge),
  chacune sous son nom ; la carte dit, pour chacune des 9 361 unités du site, quelles familles de suites l'exécutent. Le
  calcul le plus lourd de la classe « sans suite de moteur », le glissement des boulons précontraints, est relu contre la
  norme le jour même : juste, et déjà tenu à la main par la suite de sa rubrique.
