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
| 7-B | Le code mort | les 62 unités mortes (278 lignes) | faite le 30/12/2026 : 64 unités parties après recoupement |
| 7-C | Ce qu'aucune suite n'exécute, module par module | 414 branches (824 lignes) et 50 unités (306 lignes) | faite le 30/12/2026 : tout est relu, 27 contrôles à la main, un défaut corrigé |
| 7-D | Les moteurs jumeaux des assemblages, une famille à la fois | trois familles : plat d'âme, platine d'about, doubles cornières | mesurée le 30/12/2026 (2 391 lignes jumelles, 1 000 à 1 500 à gagner) : renvoyée en tête de l'audit |
| 7-E | Les en-têtes qui parlent au présent de l'ancien écran | une vingtaine | faite le 30/12/2026 : 28 phrases de 13 fichiers, aucun code ne change |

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
- 30/12/2026 — **7-B faite**. 64 unités partent (372 lignes non blanches, 40 fichiers) : 50 des 62 « mortes » de la carte et
  14 de ses 50 « nommées », après un recoupement par un index qui résout les imports relatifs et lit aussi les tests. Le
  relevé par le nom seul aurait retiré `eclisses/formules.py · textes`, qu'une branche jamais prise appelle. 48 unités
  restent, avec leur raison (`mesures/2026-12-30_relecture_du_calcul.md`, § A). Les 295 suites sont vertes sur le retrait
  seul (21 576 contrôles).
- 30/12/2026 — **7-C faite**. Les 414 branches qui calculent sont relues. Aucune formule de résistance n'est fausse ; aucun
  moteur des assemblages de poutres n'a de calcul jamais parcouru. Neuf familles de vrais calculs reçoivent un contrôle à la
  main (`tests/test_audit3_branches.py`, 27 contrôles). **Un défaut trouvé et corrigé** : dans les prix des grues, le signe
  d'un nombre écrit avec un point faussait sa lecture (« -0.500 » lu −500). Écart avec ce que la carte annonçait (« chacune
  reçoit un contrôle ») : les gestions d'erreur, les variantes d'affichage et les 36 unités nommées sont LUES, sans contrôle
  propre.
- 30/12/2026 — **7-E faite**. 28 phrases de 13 fichiers passent au passé ; deux fichiers protégés gardent la leur.
- 30/12/2026 — la taille du code après ces trois livraisons (commit `29cc1f56`) : le site 153 077 → 152 757 ; hors tests
  170 073 → 169 753 ; les tests, à part, 151 246 → 151 424.
- **Va à l'audit d'après la migration** : `ndc_pdf/build.py` et ses données de démonstration (environ 250 lignes qu'aucune
  page ne charge) ; `numpy` importé sans usage par le canevas de dessin partagé, que onze fichiers d'écran chargent ; les
  deux largeurs efficaces jumelles (`ec3_classe.py`, `prs.py`) ; `acier/boulonnerie.py · matrice`, morte dans un fichier
  protégé ; les 36 unités nommées et jamais exécutées.
- 30/12/2026 — **le contrôle complet de 7-B, 7-C et 7-E** (commit `393ff872`) : 296 suites vertes sur 296 (21 603
  contrôles) ; parmi les gardes des notes, un rouge classé « la suite SUIT » (trois lignes d'un registre visaient deux
  fonctions retirées, le registre les rend) ; aucun contrôle perdu ni déplacé ; les notes PDF identiques à celles de la
  version en ligne, à la date du jour près dans 28 notes d'assemblages ; au navigateur, 8 644 contrôles aux mêmes noms, un
  rouge au premier passage, vert rejoué seul. Le détail et les preuves : `mesures/2026-12-30_relecture_du_calcul.md`, § F.
- **Leçon** : comparées à l'octet d'un JOUR à l'autre, les notes montrent la date. Vingt-huit notes d'assemblages
  l'impriment : avant de conclure, remplacer la date dans leur relevé et comparer de nouveau.
- **Va aussi à l'audit** : deux contrôles du navigateur dont la mesure bouge d'un passage à l'autre — « M30 » hors du
  dessin de la fiche des boulons, à la tablette (rouge une fois en quatre passages, vert rejoué seul) ; le nombre de vues
  du dessin des soudures, écrit dans le nom du contrôle (11 ou 13, 14 ou 15).
- 30/12/2026 — **7-D est mesurée, et renvoyée en tête de l'audit**. Entre `poutre_poutre` et `poutre_poteau`, les trois
  familles jumelles partagent 2 391 lignes de code identiques (comparaison ligne à ligne des fichiers de même nom, espaces
  de bord ôtés) : 1 108 dans les moteurs, 624 dans les schémas, 310 dans les champs de saisie, 349 dans les notes, la
  notation, la synthèse et le développement. Le gain réaliste est de 1 000 à 1 500 lignes, au prix de six moteurs de
  calcul à récrire : un chantier de calcul, qui demande sa propre preuve d'identité, et non une fin de migration.
