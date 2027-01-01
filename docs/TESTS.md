# Les tests : comment on les lance, et pourquoi on ne rejoue pas tout

*09/11/2026 — demande de l'ingénieur : « arrête de relancer systématiquement la suite complète ; vérifier à chaque
fois le catalogue alors qu'on n'y touche pas, c'est bête ».*

## Les suites

Chaque fichier `tests/test_*.py` est une SUITE : un script qui imprime ses contrôles (`OK` / `KO`), termine par
`RÉSULTAT : n OK, m échec(s)` et rend un code de sortie. Une suite se lance seule :

    /usr/bin/python3.12 tests/test_api_web_dalle.py

## Le lanceur : `lancer_tests.py`

    python3 lancer_tests.py                 # les suites à rejouer
    python3 lancer_tests.py assemblages     # celles dont le nom contient « assemblages » (plusieurs filtres : l'un d'eux)
    python3 lancer_tests.py --module dalle  # les suites d'UN module et celles qui le touchent (ci-dessous)
    python3 lancer_tests.py --module        # chaque module du registre et ses suites (rien n'est joué)
    python3 lancer_tests.py --tout          # toutes, sans regarder le témoin (avant une livraison qui en doute)
    python3 lancer_tests.py -j 1            # une à la fois (défaut : un processus par cœur)
    python3 lancer_tests.py --pourquoi      # dit pour chaque suite pourquoi elle est rejouée
    python3 lancer_tests.py --comparer <témoins d'avant>   # chaque NOM de contrôle disparu (rien n'est joué)

Il joue les suites EN PARALLÈLE (un processus par cœur, les plus longues d'abord) et ne rejoue que celles dont une
DÉPENDANCE a changé depuis leur dernier vert. Le reste est dit `INCHANGÉ`, avec la date de son vert : ce vert vaut
toujours, puisque pas un octet de ce que la suite avait lu n'a bougé.

### Le suivi des dépendances

Pendant qu'une suite tourne, `outils/suivi_tests/sitecustomize.py` (posé sur `PYTHONPATH` par le lanceur, inerte
sans les variables `STAB_SUIVI` et `STAB_SUIVI_RACINE`) note ce qu'elle lit dans le dépôt :

- les MODULES chargés (`sys.modules` à la fin : imports directs, différés, par chaîne) — et ceux qu'une suite charge à
  la main (`importlib.util.spec_from_file_location`, sans sys.modules : le lanceur, le parcours en morceaux, les listes
  du générateur…) par le fichier que le chargeur lit, sa source ou son `.pyc` ramené à sa source. *Jusqu'au 28/11/2026,
  le `.pyc` était écarté avec `__pycache__` avant d'être ramené à sa source : un tel module, son `.pyc` à jour, échappait au
  suivi — test_parcours_parallele restait INCHANGÉE quand outils/parcours_parallele.py changeait (un vert périmé). Le
  témoin de la version 2 est relevé avec la correction ;*
- les FICHIERS ouverts en lecture (événement d'audit `open` : json, html, svg, zip, gels, docs…) ;
- les DOSSIERS listés par la suite (`os.listdir`, `os.scandir`, donc `glob`, `os.walk`, `pathlib`) — un fichier
  ajouté ou retiré y change la liste ; les listages que le mécanisme d'import fait pour lui-même ne comptent pas
  (ajouter un test ne rejoue pas toutes les suites) ;
- les SOUS-PROCESSUS (`subprocess.Popen`). Un fils Python ordinaire hérite du suivi et écrit sa propre ligne (ses
  lectures comptent). Un fils que le suivi ne peut pas lire — `python -I` / `-E` / `-S`, un environnement refait sans
  `PYTHONPATH`, `node`, `pdftotext`, `git`… — rend la suite NON SUIVIE : elle est toujours rejouée, et le lanceur le
  dit (`· non suivie, toujours rejouée`).

Le TÉMOIN d'une suite verte (`.temoin_tests/<suite>.json`, jamais versionné, propre à chaque arbre de travail)
garde l'empreinte SHA-256 de chaque fichier lu et les noms de chaque dossier listé, le Python, la durée, le compte.

### Ce qui rejoue une suite (tout doute rejoue)

- jamais vue verte (nouvelle, ou rouge au dernier passage : un rouge efface le témoin) ;
- un fichier lu dont l'empreinte diffère, ou qui a disparu ; un dossier listé dont les noms diffèrent ;
- un Python différent ; une suite non suivie ; `--tout` ;
- un fils `pdftotext` d'une autre version que celle gardée au témoin (depuis le 14/11/2026, ci-dessous) ;
- un INTERPRÈTE Python lancé par la suite (`python3.13`, `python3`, `sys.executable`…) dont la version a changé
  (28/11/2026) : sa commande et son `sys.version` entier sont gardés au témoin (`interpretes`), relus une fois par
  passage. Avant, seule la version du lanceur comptait : test_api_web_bois (python3.11 et 3.13), test_flambement_moteur
  et test_fondation_grue_moteur (python3.13), suivies, auraient été dites INCHANGÉES après une mise à jour de python3.13
  — un vert périmé, le seul trou de sens non conservatif trouvé dans le lanceur (audit du 28/11/2026) ;
- un témoin de la version 1 (d'avant le 28/11/2026, sans les interprètes ni les noms) : la suite est rejouée une fois.

### Ce que le suivi ne voit pas (et donc ce que `--tout` garde pour rôle)

- une suite qui teste l'EXISTENCE d'un fichier sans l'ouvrir ni lister son dossier (`os.path.exists`) ;
- ce qu'un sous-processus non suivi lit (la suite est alors rejouée de toute façon) ;
- l'environnement hors du dépôt (une bibliothèque mise à jour, `node`) : `--tout` quand il change.

### `pdftotext`, `pdffonts`, `pdfinfo` : des outils PURS, suivis (14/11/2026)

Une suite qui relit sa note PDF lance `pdftotext` (ou `pdffonts`, `pdfinfo`, de la même famille poppler) sur l'entrée
standard (le PDF qu'elle vient d'écrire) ou sur un fichier nommé. Un tel fils ne lit que ce qu'on lui donne : il ne rend
plus la suite « non suivie » (`OUTILS_PURS` dans `lancer_tests.py`). Un fichier DU DÉPÔT nommé sur sa ligne de commande devient une dépendance ; sa version
(« pdftotext version 24.02.0 ») est gardée au témoin, et une autre version rejoue la suite. Les seize suites qui
relisent leur note PDF ne sont plus rejouées quand rien de ce qu'elles lisent n'a changé. Restent « non suivies » : les fils
`node` (le moteur partagé, la page simulée) et les Python lancés avec `-I` (la pureté du moteur, sans le suivi).
Avant une LIVRAISON, `python3 lancer_tests.py` suffit si le témoin date de la même machine ; `--tout` reste la preuve
complète quand on en doute (après un changement d'environnement, ou une fois par lot important).

### La preuve

`tests/test_lancer_tests.py` fabrique un petit dépôt et vérifie le lanceur et le suivi : ce qui est joué, ce qui est
inchangé, ce qu'un fichier de données, un dossier listé, un module ou un nouveau test rejouent, le rouge qui
devient vert et l'inverse, `--tout`, `-j 1`, le filtre — et trois MUTATIONS (sans `open`, sans l'appariement des fils
Python, sans `os.listdir`, le suivi laisserait passer un changement) ; depuis le 14/11/2026, le suivi de `pdftotext` (une
suite qui le lance sur l'entrée standard est suivie, un PDF du dépôt nommé est une dépendance, une autre version rejoue)
et sa mutation (sans les outils purs, la suite redevient « non suivie »). Depuis le 28/11/2026 (86 contrôles au lieu de
41) : la version d'un faux interprète « python3.99 » que lance une suite est gardée, et sa mise à jour la rejoue ; les
noms des contrôles (leurs quatre formes, en multiensemble, mesures neutralisées), le compte qui ne s'accorde pas,
`--comparer` (un contrôle retiré est perdu, un contrôle déplacé ne l'est pas, une suite sans témoin après, un témoin
après PÉRIMÉ et une suite RETIRÉE sont dits),
plusieurs filtres, une suite qui sort sans écrire son suivi (le lanceur tombait : corrigé) ; `--module` sur un petit dépôt
à quatre modules (le nom, le module absorbé, l'adresse de l'établi, les fichiers lus, un consommateur, une transversale,
un fichier commun) ; un module chargé à la main, son `.pyc` à jour — et huit mutations de plus : sans la comparaison
des interprètes, sans les noms, sans la règle du témoin périmé, sans les fichiers lus, sans la règle du commun, sans les
modules absorbés, sans la règle des transversales, sans la conversion du `.pyc` en sa source.

### Un fil de calcul par suite, et une suite qui meurt est rouge (03/12/2026)

Deux défauts du lanceur, trouvés par le passage de fin de lot du 03/12/2026 — deux passages coupés à leur limite de deux
heures avant d'avoir conclu :

- **Les fils de calcul.** Le lanceur joue une suite par cœur ; numpy (OpenBLAS) lance, lui, un fil par cœur dans CHAQUE
  processus. À quatre suites de front sur quatre cœurs — et trois fils Python de plus pour une suite qui joue ses
  mutations en parallèle — les fils s'attendent en tournant à vide. Mesuré : `tests/test_audit_saf_sol.py`, 22 s seule,
  **1 641 s** dans un passage à quatre ; `tests/test_api_web_saf.py`, 1 566 s à son dernier vert, pas finie après
  5 300 s. Les contrôles rapides de cette suite, seuls : 45 s d'horloge pour 155 s de processeur à quatre fils, 48 s pour
  47 s à un seul — et la même sortie à l'octet, une durée imprimée mise à part. Le lanceur pose donc
  `OPENBLAS_NUM_THREADS=1` pour chaque suite (`lancer_tests.FILS_DE_CALCUL`), sauf valeur déjà posée par qui lance. Le
  navigateur n'a qu'un fil (Pyodide) : c'est aussi le cas le plus proche du site. Quatre suites posaient déjà la variable
  pour elles-mêmes (test_saf_grue_armatures, _note, _efforts, test_profiles_ipe750) ; `test_api_web_saf` la pose de même,
  pour qui la lance à la main (ses mutations se jouent à trois de front).
- **Une suite qui meurt.** Une suite sans ligne « RÉSULTAT » dont la sortie contenait le mot « ignoré » était dite
  IGNORÉE, quel que soit son code de sortie : ni rouge, ni comptée, et le lanceur rendait 0.
  `tests/test_moteur_partage.py`, tombée sur un délai dépassé (la référence rejouée par CPython, 1 800 s, sur la machine
  étouffée), l'a été : trois de ses noms de contrôle portent « ignorée ». Désormais « ignoré » ne se lit que d'une suite
  sortie proprement (code 0) ; une suite qui meurt est ROUGE.

`tests/test_lancer_tests.py` § 13 garde les deux (100 contrôles) : la suite morte est rouge, la suite ignorée le reste, le
fil unique, la valeur de qui lance gardée — et deux mutations (sans le code de sortie, sans le fil unique).

### Une limite de temps se juge au temps de calcul, pas à l'horloge (31/12/2026)

Quinze suites comparent une durée à une limite (« le recalcul de la dalle type, 3 s au plus »). Elles lisaient l'horloge :
dans un passage où la machine faisait autre chose en même temps, un calcul d'une seconde en prenait plus de trois, et un
calcul juste était dit trop lent. Elles lisent maintenant `time.process_time()`, le travail de la suite seule : un vrai
ralentissement rougit toujours, une machine chargée non. Une suite neuve qui pose une limite fait de même ; une durée
seulement imprimée peut rester à l'horloge.

La limite d'un pilote lancé à part (`tests/test_moteur_partage.py`, `GARDE_FOU`) n'arrête, elle, qu'un pilote bloqué :
90 minutes, pour un pilote qui en demande onze sur une machine libre.

### Un octet illisible ne fait plus tomber le lanceur (29/12/2026)

Trouvé par la porte de l'étape 5 de la migration, sur sa première livraison. `tests/test_note_assemblages.py` abîme exprès
les pages d'un rapport (sa mutation « sans la renumérotation ») ; MuPDF écrit alors ses messages bruts sur la sortie de la
suite, et l'un d'eux portait l'octet 0xB0, qui n'est pas de l'UTF-8. Le lanceur lisait la sortie d'une suite en exigeant
de l'UTF-8 juste : il est TOMBÉ, après 59 suites rendues. Les suites encore à rendre ont tourné sept minutes pour rien :
ni verdict, ni témoin, ni total. La suite, elle, était verte (46 contrôles).

Pourquoi ce jour-là : la livraison a changé les notes que cette suite réunit (4 pages, puis 5), donc les pages abîmées,
donc ce que MuPDF y lit — 40 messages sur le code d'avant, tous lisibles ; 293 après, dont celui-là. Le défaut du lanceur,
lui, était là depuis le début : la suite SUIT la livraison, et elle a TROUVÉ le lanceur.

Deux corrections, dans `lancer_tests.py` :

- la sortie d'une suite se lit sans exiger de l'UTF-8 juste : un octet illisible devient « � » ;
- le JEU d'une suite qui lève, pour quelque raison que ce soit, la rend ROUGE avec sa raison ; les autres suites sont
  rendues et le total est dit.

`tests/test_lancer_tests.py` § 14 garde les deux (105 contrôles) : la suite qui écrit l'octet est verte, ses noms au
témoin — et deux mutations (sans la lecture tolérante, cette suite est rouge, elle seule ; sans la garde non plus, le
lanceur tombe sans total).

### Une erreur volontaire s'arrête au premier contrôle qui la voit (30/12/2026)

Beaucoup de suites jouent des erreurs volontaires (des « mutations ») : un texte du code est changé, la suite se rejoue,
et elle doit rougir — sinon elle ne garde rien. Dix-sept d'entre elles rejouaient TOUS leurs contrôles à chaque erreur ;
un seul contrôle rouge suffit à la preuve. Une erreur que rien ne voit se joue, elle, toujours jusqu'au bout.

`tests/mutations.py` porte les trois façons de jouer une erreur volontaire, au lieu de huit copies et de
`tests/mutation_source.py` :

- `muter` : une fonction d'un module, changée sur place le temps d'un bloc ;
- `releve` et `rouges` : les contrôles de la suite rejoués en mémoire sur des modules changés ;
- `rejouer` : les contrôles rapides rejoués sur une copie du dépôt, dans un autre processus.

Aucun contrôle n'est retiré : chaque suite rend le même compte qu'avant. Ce que cela donne, sur une machine PLUS chargée
la seconde fois (les secondes de la suite, avant puis après) : `test_barre_ame` 1 422 → 689, `test_api_web_saf`
2 395 → 1 900, `test_saf_grue_note` 995 → 772, `test_saf_grue_armatures` 1 251 → 1 111, `test_barre_moteur` 254 → 145,
`test_barre_historique` 121 → 15, `test_barre_prs` 56 → 24.

## Les NOMS des contrôles, et la preuve qu'aucun ne se perd (28/11/2026)

Le témoin (version 2) garde aussi les NOMS des contrôles verts de la suite (`noms`), triés, en multiensemble (un nom
répété dans une boucle compte autant de fois), les MESURES d'un nom neutralisées (« 18 pages, 3.8 s » → « # pages, # s » :
`lancer_tests.cle_controle`, la règle que le parcours du navigateur emploie aussi). Une ligne de contrôle vert a quatre
formes (« OK␣␣␣nom », « ␣␣OK␣␣␣␣nom », « ␣␣OK␣␣␣nom », « OK␣␣nom ») ; les trois suites qui n'imprimaient rien d'un
contrôle vert (test_charges_plancher_moteur, _diffusion, _repartiteurs : 174 contrôles) impriment désormais le leur. Quand
le nombre de noms lus n'est pas celui du « RÉSULTAT », le lanceur le dit sur la ligne de la suite (`· 9 noms lus pour
12 OK`) : la comparaison de cette suite est alors incomplète. Les lignes de DURÉE qu'une suite imprime déjà (« Durée :
… s », « (pilotes : … s) ») sont gardées aussi (`durees`), à lire.

Prouver qu'un changement « sans effet » n'a perdu aucun contrôle :

    python3 lancer_tests.py --tout test_x test_y            # avant le changement : les témoins portent les noms
    cp -r .temoin_tests /tmp/avant
    … le changement …
    python3 lancer_tests.py test_x test_y test_z            # après
    python3 lancer_tests.py --comparer /tmp/avant test_x test_y test_z

`--comparer` dit, suite par suite, les noms disparus et apparus ; un nom disparu d'une suite et retrouvé dans une autre
est DÉPLACÉ (pas perdu) ; un nom disparu de toutes est PERDU — la commande rend alors 1, comme pour une suite d'avant qui
n'a plus de témoin vert (on ne peut rien prouver d'elle).

## Travailler sur UN module : `lancer_tests.py --module <clé>` (28/11/2026)

*Demande de l'ingénieur : « que tous les contrôles soient séparés : si je fais le module dalle, qu'il n'y ait que les
contrôles du module dalle et de ce qui le touche ».*

    python3 lancer_tests.py --module dalle                  # ses suites, celles qui le touchent ; il dit lesquelles et pourquoi
    python3 lancer_tests.py --module dalle --tout           # les mêmes, sans regarder le témoin
    python3 lancer_tests.py --module dalle --avec-transversales   # et les transversales
    python3 lancer_tests.py --module                        # la carte : chaque module, ses suites ; les transversales ; les sans-module

Les CLÉS sont celles du registre (`api_web/registre.py` : age, armatures, assemblages, bois, catalogue, corniere, dalle,
donnees_beton, enrobage, flambement, fondation_grue, garde_corps, plancher, poutre, prix_grues, profil, saf, sol,
soudures, taux) ; un module ABSORBÉ compte pour celui qui le sert (`site/web/constantes_site.py`, REDIRECTIONS :
`--module predalle` est la dalle). L'appartenance d'une suite se DÉDUIT — aucune liste n'est écrite à la main :

- par son NOM : ses mots contiennent la clé, l'adresse de l'établi ou un module absorbé (`test_api_web_dalle_nappes`,
  `test_predalle_moteur` ; `test_poutre_bois_moteur` est du bois — la plus longue suite de mots l'emporte, puis la plus à
  gauche : `test_poutre_taux` est de la poutre) ;
- sans nom de module, par les fichiers que son TÉMOIN l'a vue lire : les fichiers d'un seul module (`test_barre_*`
  lisent acier/barre/ : le profil ; jusqu'au 29/12/2026, `test_export_pdf_ndc` lisait modules/export_pdf_dalle.py, la
  dalle — ce fichier est retiré, elle fait depuis les notes de la poutre ET de la dalle). Les fichiers d'un module
  sont ceux dont le CHEMIN le nomme (beton/dalle/, api_web/dessin_dalle.py…) et ceux que les seules suites nommées de ce
  module lisent (beton/maturite/ pour l'âge du béton) — hors des fichiers COMMUNS, ceux que les suites de plus de la
  moitié des modules lisent (api_web/commun.py, acier/garde_corps/membres.py, ndc_pdf/…).

`--module dalle` joue alors :
- les suites PROPRES du module (le 28/11/2026 : 11 — les quatre api_web_dalle*, dalle_bidir, dalle_moteur,
  export_pdf_ndc, note_dalle, et les trois de la prédalle) ;
- celles qui le TOUCHENT : les autres suites qui lisent ses fichiers, ses consommateurs (11 : le SAF et ses cinq suites
  saf_grue_*, la poutre, les données béton, sol_interface, reference_garde) ;
- et il NE JOUE PAS les TRANSVERSALES — celles qui lisent les fichiers de plus de la moitié des modules (41 : test_site_web,
  test_api_web_modules, test_apercus, test_reference_refonte, test_moteur_partage, les suites qui
  importent construire.py…) : il les nomme, `--avec-transversales` les ajoute.

Le témoin s'applique comme d'habitude : une suite du module dont rien n'a bougé est INCHANGÉE. Sans témoin (une copie
neuve), l'appartenance se lit par le nom seulement, et la carte le dit. C'est un SOUS-ENSEMBLE, la boucle de travail du
module : **avant de livrer, le lanceur sans option reste la règle** (il rejoue aussi les transversales et ce que le
module touche ailleurs). Un fichier COMMUN changé (api_web/commun.py, une feuille ou un script commun du site) touche tous
les modules : alors le lanceur sans option, pas `--module`.

Ce qui a coupé des liens inutiles, le même jour (une suite rejouée pour un module qu'elle ne calcule pas) :
- `site/web/constantes_site.py` : les listes du générateur que les suites lisent seules (REDIRECTIONS, ETABLI_COMPACT,
  ARBRE_COMPACT, OUTILS_AU_DESSIN, NOTE_PDF, NOTES_RELEVE, PAQUETS_ENTIERS, NOTE_SOURCES, NOTE_POLICES, NOTE_REFUS,
  MODULES_GABARIT) — une source : construire.py les importe de là (mêmes 115 noms, mêmes valeurs). Importer construire.py
  lit les 93 fichiers api_web (le registre, pour les adresses) : test_gabarit, test_etabli_compact, test_note_poutre,
  test_note_dalle, test_note_identification, test_note_fondation_grue et test_note_assemblages lisent désormais les seules
  listes. Celles qui appellent `paquet_note()` restent liées au générateur ;
- la liste du paquet du moteur se lit dans `moteur.zip` (`note_cas_outils.fichiers_du_paquet_moteur`) et non dans
  `manifeste.json`, qui porte aussi la VERSION du site (changée par chaque feuille, script ou page) : test_note_corniere,
  test_note_bois, test_note_plancher, test_note_soudures ne sont plus rejouées pour un changement d'écran (la même liste :
  test_site_web garde « le manifeste liste les fichiers du paquet ») ;
- les essais node de test_site_web (la sonde, js/plans.js, js/commun.js, js/notes.js, js/meteo.js, les fonctions pures
  de verifier_site.js) sont dans `tests/test_site_js.py` (39 contrôles, ≈ 2 s, non suivie) : test_site_web, sans fils
  node, est SUIVIE.

Mesure (28/11/2026, machine au calme, une suite à la fois) : les 22 suites touchées par ces changements, rejouées —
1 267 contrôles, 0 échec, 1 297 s ; AUCUN nom perdu (le passage d'avant, sur le dépôt d'avant, et celui d'après : mêmes
noms, même compte pour chacune ; test_site_web : 366 noms d'avant = 327 + les 39 de test_site_js). Les nouveaux témoins
ne portent plus construire.py pour test_note_dalle (20 fichiers api_web lus au lieu de 93), test_note_poutre (14),
test_note_fondation_grue (9), test_note_assemblages (15), test_note_identification (66), test_etabli_compact (55),
test_gabarit ; ni manifeste.json pour test_note_corniere, test_note_bois, test_note_plancher, test_note_soudures.
test_site_web est suivie. Le premier passage après ces changements rejoue TOUTES les suites une fois (témoins de la
version 1) : il remplit les noms de chacune.

### Le harnais du navigateur d'un module : `outils/parcours_parallele.py --module <clé>`

    python3 outils/parcours_parallele.py http://127.0.0.1:8770 /tmp/captures --module dalle
    python3 outils/parcours_parallele.py --module            # chaque module et les morceaux de son harnais
    python3 outils/parcours_parallele.py … --module dalle --reference <dossier des journaux d'un passage en morceaux>

Il joue les morceaux du module : `module:<clé>` et `formats:<clé>` (et ceux des modules absorbés : `module:predalle`,
`formats:predalle` pour la dalle), `note_pdf:<clé>` (filtre de verifier_site.js ajouté le 28/11/2026 : la note de ce
seul module, aux trois formats ; depuis le 31/12/2026 les vingt modules font la leur, et le passage complet joue aussi ces
notes module par module), et les SECTIONS du parcours que la table `SECTIONS` lui donne
et que `module:<clé>` ne joue pas déjà — « garde » pour le garde-corps, « poutre » et « envoi » pour la poutre, « meteo »
pour l'âge du béton, « exporter » pour les fondations de grue (« plaques » et « nappes » de la dalle, « corniere »,
« barres », « assemblages », « saf », « prix_grues » sont déjà joués par leur `module:<clé>`). La table, section →
module (ou commune), est écrite UNE fois dans l'outil ; tests/test_parcours_parallele.py la lie aux gardes du parcours :
une section ajoutée sans ligne, une ligne retirée, un module hors du registre font rougir. Avec `--module`, la référence
est le DOSSIER des journaux d'un passage en morceaux : chaque contrôle rangé sous le module — par la TABLE (les journaux
des plaques, dont les noms ne commencent pas par « dalle »), et dans les journaux communs (« modules », « formats »,
« note_pdf ») par le module que leur préfixe nomme (« dalle : … », « note PDF · dalle · pc : … ») — doit se retrouver.
Une feuille ou un script COMMUN (css/site.css, js/etabli.js, la charte) touche tous les modules : alors le passage complet.

## Le parcours du navigateur EN MORCEAUX : `outils/parcours_parallele.py` (14/11/2026)

    python3 outils/parcours_parallele.py http://127.0.0.1:8770 <dossier>                 # tout le parcours, 3 à la fois
    python3 outils/parcours_parallele.py … --reference <journal d'un passage complet>    # et chaque contrôle retrouvé

Le passage complet (`node site/web/verifier_site.js <base> <captures>`, sans filtre) joue ses sections l'une après
l'autre dans un seul navigateur : ≈ 31 min. Chaque section a déjà son FILTRE, qui la joue seule dans son propre
navigateur (« garde », « formats », « plaques »…). Le lanceur joue les filtres EN MÊME TEMPS (`-j`, 3 par défaut, les plus
longs d'abord d'après le dernier passage) et additionne. Ce qui garantit qu'on ne perd rien :
- `tests/test_parcours_parallele.py` lie la liste des morceaux aux gardes du parcours : une section ajoutée sans
  morceau, ou un morceau qui n'est pas un filtre, fait rougir le contrôle (mutations comprises) ; la seule partie que
  le passage complet joue seul (« demarrage ») est un morceau ;
- chaque morceau rend son code de sortie (un rouge, un « non mesuré » font rougir le tout) et vérifie l'empreinte de
  construction comme le passage complet ;
- `--reference` : chaque contrôle d'un passage complet (son nom, les mesures d'un nom — « 18 pages, 3,8 s » —
  neutralisées) doit se retrouver dans l'union des morceaux ; un nom absent est dit, et le passage rougit.

Mesure (14/11/2026, le site du lot 4, 4 processeurs) : 18 morceaux, 3 à la fois — **1 015 s (17 min)**, contre 1 860 s
(31 min) pour le passage complet du même site ; 18/18 verts, les 3 296 noms de contrôle du passage de référence tous
retrouvés. Le compte (3 509) dépasse celui du passage complet (3 346) : chaque morceau rejoue les contrôles de
l'accueil, au début et à la fin. Les plus longs : « formats » 481 s, « demarrage » 395 s, « ouverture » 330 s ; les
durées sont gardées (`.temoin_tests/parcours.json`) et le passage suivant commence par les plus longs. Le passage
complet d'une traite reste disponible (`node site/web/verifier_site.js <base> <captures>`).

**Les morceaux qui mesurent des TEMPS sont joués SEULS, après les autres** (`SEULS` : « sonde », « demarrage » —
14/11/2026). Le passage du badge argent/or les avait joués avec deux autres navigateurs : charge de 7 sur 4 cœurs, et
quatre rouges — deux « temps : non mesurable » (le morceau refuse de conclure sur une machine chargée), la fermeture au
téléphone (une attente fixe de 600 ms après la réponse) et l'ordre des marques de la sonde ; rejoués SEULS, machine au
calme : 179/0 et 26/0. Ce n'était ni le site ni le harnais, mais le lanceur qui les jouait mal ; un contrôle le tient
désormais (`tests/test_parcours_parallele.py` : « demarrage » commence quand les autres ont fini, et rien ne tourne avec
lui ; mutation : aucun morceau seul). Les morceaux se nomment aussi après une option (`… -j 1 sonde demarrage`).
Mesure du même passage : 16 morceaux en 864 s, 3 à la fois, puis les deux morceaux seuls en 436 s — **1 300 s (22 min)**
au lieu de 1 860 s d'une traite.

**Rien d'autre ne tourne sur la machine pendant un passage complet** (28/12/2026, retrait de Streamlit). Le passage du
retrait — 95 morceaux, quatre à la fois, 4 554 s — a rendu un rouge : « dessins · bibliothèque Acier · PC · boulons »,
le texte « dm n.r. » dit « hors du dessin » sans dépassement mesuré (le juge n'a pas trouvé l'encre du texte là où il
l'attendait). Une construction du site tournait à côté, dans une autre copie de travail, pendant ce morceau : charge de
15 sur 4 cœurs. Le même dessin était vert dans le même passage à la police de secours, à la tablette et au téléphone ;
son code n'avait pas changé depuis le passage vert de l'étape précédente ; rejoué SEUL, machine au calme : 25/0. Ni le
site ni le harnais : le juge des dessins, sous la surcharge. Les quatre navigateurs d'un passage chargent déjà la
machine à eux seuls (charge de 11 à 13 sur 4 cœurs) : pendant qu'il tourne, on ne construit pas, on ne joue pas de
suite, on n'analyse rien à côté. Un morceau rouge se rejoue seul (`… -j 1 <morceau>`) avant d'être classé. Reste à
instruire à l'audit : le juge relit un texte « caché » ou « noyé » avant de le dire, pas un texte dont il n'a pas
trouvé l'encre.

### Mesure

Recompte du 18/11/2026 (lot C des barres) : **165 suites** `tests/test_*.py` (159 à la batterie du lot B, 17/11/2026 :
14 223 contrôles, 0 échec ; le lot C en ajoute six — `test_barre_comparaison`, `test_barre_nuances`,
`test_barre_combinaisons`, `test_api_web_profil_prs`, `test_api_web_profil_resultat`, `test_barres_revue`) ; 16 relisent
leur note PDF par `pdftotext` ; 18 gardent le module Barres (`test_barre*`, `test_api_web_profil*`, `test_note_profil`,
`test_rdm_poutres`, `test_barres_revue`). La batterie du lot C est jouée une fois, à l'intégration.

Avant (lot 3, 09/11/2026) : 103 suites, une à la fois, 1 845 s (le catalogue 512 s, les pieds de poteau 355 s, les
modules 153 s). Premier passage du lanceur (09/11/2026, 02:08 UTC, quatre agents de code au travail à côté) : 105
suites en 757 s sur 4 processus, 8411 OK ; 20 suites non suivies (node, pdftotext, python -I), toujours rejouées ; le
premier passage a trouvé un défaut du suivi lui-même (il se comptait parmi les modules du dépôt : corrigé, il s'efface
de `sys.modules` au premier événement). La mesure d'un passage « rien n'a bougé » sera notée au prochain lot.

## La saisie relue et les nombres du béton : `tests/test_saisies_beton.py` (19/12/2026)

Les cas FIGÉS du lot DH, étape 4, pour les fondations de grues, la SAF, le taux d'armature, la poutre, la dalle et le
plancher, chacun avec l'écriture d'avant dans son intitulé :

    /usr/bin/python3.12 tests/test_saisies_beton.py              # tout (quelques minutes)
    /usr/bin/python3.12 tests/test_saisies_beton.py --sans-ecran  # sans le relevé des repères à l'écran

- le côté calculé d'une comparaison à une saisie (`commun.ecart`) ; les formules et les écrivains de la grue
  (`beton/fondation_grue/nombres.py`, la copie nommée `metres` liée valeur par valeur à `commun.metres`) ;
- les repères internes à l'écran (« (P-n) », « le module », une cellule, un chemin `.py`) relevés par le juge commun
  (`tests/outils_notes/juge_sans_taux.py`, importé, jamais copié), avec ses exclusions NOMMÉES ;
- la SAF, le taux, la poutre et la dalle relus tels que saisis ; les refus (`beton/refus.py`) ;
- le rappel du jeu de pose replié à la largeur de son dessin (`commun.largeur_ecran`, liée à
  `dessin_profil.largeur_ecran` en lisant son source, sans charger numpy) ;
- les milliers des notes de la SAF, du plancher et de la grue, lus avec leurs vrais caractères (`ndc_pdf/releve_textes`) :
  aucun groupe à l'espace ordinaire.

Chaque contrôle a été vu rougir quand on retire sa correction (mutations jouées dans une copie détachée).

## Les repères internes à l'écran : `tests/test_reperes_ecrans.py` (22/12/2026)

La garde des notes (`tests/test_sans_taux_valeurs.py`) ne lit que les notes PDF. Celle-ci lit ce que l'œil lit à
l'ÉCRAN — texte visible, infobulles, messages, options des menus — par le routeur, comme l'écran : chaque PAS de chaque
cas de référence des VINGT modules (sept seulement avant l'étape 5, et l'état final seul), et chaque rubrique de chaque
bibliothèque telle qu'elle s'ouvre (cinq minutes ; `… test_reperes_ecrans.py bois sol` : une passe restreinte) :

    /usr/bin/python3.12 tests/test_reperes_ecrans.py

- les motifs sont ceux du juge commun des notes (`tests/outils_notes/juge_sans_taux._REPERES`, importés, jamais
  copiés) : une décision, un chemin `x/y.py`, un module nommé, « l'outil », « l'application », « Streamlit » ;
- ceux que les notes seules lisaient y entrent aussi (`REPERES_NOTES`, étape 5) : « module » au sens de l'outil, une cellule
  de classeur dans la prose ; et deux de plus (« l'écran » pris pour l'ancien outil, le nom d'une classe d'erreur de Python
  devant une phrase) ;
- ce qui n'est PAS un repère se nomme PAR NATURE et par module (`EXCLUSIONS` : le module de déformation d'une couche de sol, une
  couche « sans module », le module de torsion, le texte d'un lien « Ouvrir le module … », la colonne « calcul · classeur
  G136:G139 » de la grue, les codes d'écart et le nom des quatre classeurs) ; une exclusion qui ne sert plus rougit ;
- deux motifs PROPRES à l'écran s'ajoutent, nommés (`MOTIFS_ECRAN`) : un chemin du dépôt de toute extension, un chemin
  d'un module du dépôt sans extension — le juge ne voit qu'un `x/y.py`, et le regard sur les captures a trouvé
  « acier/donnees/profiles.json », « acier/resistances.Fv_Rd »… (jamais dans une adresse « https://… ») ;
- trois motifs de la reprise du 24/12/2026 : « le moteur » (le mot du développeur pour le code qui calcule), le NOM d'un fichier du
  dépôt sans son dossier — lu sur le texte dont chaque indice est re-marqué : la règle des symboles faisait de « beton_classes.json »
  un « beton » suivi d'un indice, qu'aucun motif ne voyait —, et le texte anglais de Python : la garde pose huit mauvais fichiers dans
  chacun des six champs qui lisent un fichier ;
- plus rien « hors périmètre » ni « à trancher » (étape 5) : la provenance du catalogue livré se dit sans le chemin de ses
  fichiers (`acier/profiles/consultation._sans_chemin`) ;
- trois témoins de mutation (un repère rendu au menu des pages du Prix des grues, à la fiche d'un profilé du catalogue,
  un chemin du dépôt rendu à la source des cotes d'un boulon) ;
- les deux motifs propres lisent aussi la note de la Section quelconque (`tests/test_api_web_biblio_sections_note.py`,
  importés de cette garde) : le titre de son annexe A3 portait « rdm/section_controle », qu'aucun motif des notes ne
  lisait. Étendre ces deux motifs au juge commun des notes, donc à toutes les notes, est une décision du Traitement.

## Une relation écrite dit celle du moteur : `tests/test_relations_ecrites.py` (22/12/2026)

La règle, écrite une fois : `tests/outils_gardes/regle_relation.py`. Une relation entre deux nombres écrits (« ≤ », « < »,
« ≥ », « > ») se lit sur ses nombres ÉCRITS : ils doivent la dire — jamais « 937,43 ≤ 937,4 » ni « 203 > 203 » ; une
valeur d'un langage (« None », « nan », « undefined », « null ») n'est pas une écriture. Ses cas sont rejoués par ses
deux lecteurs :

    /usr/bin/python3.12 tests/test_relations_ecrites.py          # deux à trois minutes

- l'ÉCRAN : les écrivains (`acier.ecriture.decimales_ecart` et `relation`, les côtés et la cellule de la grue, la gauge
  p3, la sentinelle hors échelle), trois états provoqués (profil N = 937,43 kN et My = 151,003 kN·m ; plat d'âme sur
  poteau V_Ed = 468,01 kN) à l'écran et dans les notes avec et sans les taux, puis CHAQUE PAS des 348 cas de référence
  de tous les modules : aucune relation fausse, aucune valeur non écrite ; des témoins de mutation en mémoire (la
  relation en dur, le Rd sans départage, la cellule « None »…) ;
- au même balayage, chaque TABLEAU de calcul de l'écran : au téléphone, une case se lit sous le titre de SA colonne (la
  règle, `tests/outils_gardes/regle_tableau.py` : la charte y cache la colonne « formule », titre ET cases) — trouvé dans la
  Rigidité du sol sur une capture du harnais ; le harnais le mesure aussi à l'œil, dans chaque fenêtre de calcul, à chaque
  format (`colonnes`, `site/web/verifier_site.js`) ;
- les NOTES : le juge du point (`tests/outils_notes/juge_point.py`, joué par `tests/test_point_decimal_notes.py` au
  corpus) lit la règle des relations sur chaque ligne lue. Un nombre COLLÉ à une lettre n'est pas un terme lu (« 35 mm < 2d » :
  le coefficient de d) — la mesure au corpus complet l'avait lu 36 fois. Le signe moins écrit au trait d'union n'entre
  pas (il ne lit, aux notes, que l'étalon du kit ; à l'écran, 45 lieux des assemblages et du sol) : reliquat de
  l'étape 5.

## Les repères que les NOTES seules lisent (Traitement de l'étape 4, 22/12/2026)

Le juge des notes sans les taux (`tests/outils_notes/juge_sans_taux.py`, `REPERES_NOTES` = `_REPERES` +
`_REPERES_NOTES`) lit deux repères internes de plus, dans les notes seulement (`tests/test_reperes_ecrans.py` importe
`_REPERES` seul) — MESURÉS au corpus complet avant d'entrer, ils n'y trouvent rien :
- « module » AU SENS DE L'OUTIL, quelle que soit la casse, précédé d'un déterminant (« du module », « ce module ») ;
  par nature, n'en sont pas : une grandeur (module d'élasticité, de Young, de déformation…, modules efficaces), « les
  modules déduits d'un CPT », le texte d'un lien « Ouvrir le module … » ;
- une CELLULE de classeur dans la prose, entre parenthèses (« (C119, C120) », « Zone 3 (C187) ») ; les colonnes du
  classeur de la grue restent (« OK (G147) »…), et ce qui n'est pas une cellule par nature : le repère d'une barre de la
  SAF (« 2 Ø16 (R12) »), une nuance (« (S355) »), une publication du SCI (« (P358, S355) ») — la première mesure en
  avait lu 988.
Leurs cas (`CAS_NOTES`) sont rejoués par `tests/test_sans_taux_valeurs.py` ; la mutation (un texte fautif remis dans la
note de la grue) rougit la garde.

## Une suite source du corpus ne charge rien hors de sa clé (Traitement de l'étape 4, 22/12/2026)

La garde du corpus (`tests/outils_notes/gardes.controler_corpus`, jouée par les quatre gardes des notes) rougit quand
une suite qui fait des notes du corpus charge un fichier hors de la clé du corpus — une garde, un registre : changer ce
fichier ne referait pas le corpus. Au corpus complet du Traitement, elle a trouvé `tests/test_note_fondation_grue.py`
(la règle du point importée pour un contrôle K4.3, qui passe à la garde des notes) et
`tests/test_api_web_biblio_sections_note.py` (la garde de l'écran importée pour ses deux motifs de chemins, qui vivent
désormais dans `tests/motifs_chemins.py`, une source lue par les deux). Seul le corpus COMPLET le voit : un corpus
partiel ne joue pas la sonde.

Resserrées au même Traitement (constats de relecture « gardes » 5 à 8) : une EXCEPTION NOMMÉE du juge des notes sans les
taux n'excuse que la valeur de SON symbole (`juge_sans_taux._exception`), jamais la ligne entière ; la remontée vers
l'en-tête d'une colonne s'arrête au tableau d'au-dessus ; la garde des saisies relues rougit quand le routeur refuse un
départ de `DEPARTS_EN_PLUS` ; celle des notes sans les taux, quand une version versée de son cliquet n'est plus lisible.

**Une suite source fige aussi l'heure** (31/12/2026). Le nom d'une note du corpus vient de ses entrées. La date du jour
y est lue comme une date figée, pas l'heure : `tests/test_note_age.py` chargeait le détail horaire de la météo à l'heure
du passage, deux de ses notes changeaient de nom à chaque minute, et les quatre gardes les disaient perdues alors que
leurs octets ne bougeaient pas. Une suite qui récupère la météo pose `A.aujourdhui` et `A.maintenant`, comme
`tests/test_api_web_age.py`.

## Le corpus des notes voit chaque note : `tests/test_sonde_notes.py` (23/12/2026)

Les quatre gardes de classe des notes jugent un CORPUS : les notes que les suites et les cas de référence demandent,
relevées par la sonde (`tests/outils_notes/sonde.py`). Une note qui n'y entre pas n'est jugée par personne, et les
gardes restent vertes. Mesuré le 23/12/2026 : 291 entrées manquaient — 52 états de dalle et de poutre que leurs suites
essaient par `document(etat, infos, chemin)` (l'appel du dedans, `Style.build`, ne se copie pas), la note du plancher à
PLUSIEURS cas (`note_cas` la compose lui-même), et les notes des cas de référence de dix modules (deux seulement étaient
joués). Jugées pour la première fois : aucune valeur coupée de son « = », aucun point décimal, aucun taux dans une note
sans les taux ; 35 textes de dessin qui se touchent ou se cachent (25 documents), la coupe de la dalle d'abord.

    /usr/bin/python3.12 tests/test_sonde_notes.py     # une quinzaine de secondes, sans jouer le corpus

- les cas de référence de TOUS les modules sont joués (`sources.REFERENCES` = les modules de `cas.py`) ;
- une fonction qui fait la note sans être son générateur (`note_dalle.document`, `note_poutre.document`,
  `biblio_sections_note.rendre`) est relevée comme lui (`sources.EQUIVALENTS`) ; un générateur qui ne se copie pas est
  donné par son nom (`sources.nom_de`) quand aucun appel du dedans ne porte la note ;
- une note qu'aucune entrée ne porte est PERDUE : la sonde la nomme (`notes_perdues` du manifeste) et la garde du corpus
  rougit (`gardes.controler_corpus`) — un générateur dont les entrées ne se copient pas et qui n'en appelle aucun autre,
  un PDF du site qu'aucun générateur relevé n'a fait. Ce qui n'est pas une note du site se nomme, avec sa raison
  (`sources.PAS_DES_NOTES`) ;
- mutations jouées dans la suite même : `document` retiré des générateurs (le corpus d'avant), les générateurs d'un module
  retirés, un module de référence oublié, un manifeste muet — chacune rougit.

## Où une ligne de l'écran finit (lot DH, étape 5, E1, 23/12/2026)

La règle est dans `docs/site/MODULES_SITE.md`, § 4 octies ; la mesure avant et après, dans
`docs/site/mesures/2026-12-24_lignes_de_l_ecran.md`. Quatre contrôles, chacun son étage :

| ce qui est gardé | contrôle | durée |
|---|---|---|
| la règle en JavaScript est celle des notes, phrase par phrase (17 659 phrases, 15 mutations) | `tests/test_coupures_js.py` | 1 min |
| la ligne de calcul a un seul compositeur ; aucun mot coupé par la feuille de style (liste fermée) ; un avertissement à plusieurs points est une liste, mêmes mots que le moteur (relus par l'écrivain de l'écran : un indice n'est pas un écart) | `tests/test_ligne_calcul.py` | 1 min |
| l'observateur (`js/lignes.js`) seul : 11 phrases à 31 largeurs et un tableau de calcul à 63 (une case corrigée rétrécit les autres) ; élargie, resserrée, cachée puis montrée, copiée, sélectionnée, réécrite, au repos, une police arrivée après le texte | `verifier_site.js … lignes:observateur` | 10 s |
| les lignes telles qu'elles sont PEINTES, sur chaque écran que les cas de référence ouvrent, à cinq formats (320 px mesuré) ; au repos, l'observateur ne se relance pas | `verifier_site.js … lignes:<clé>` | 1 à 5 min par module |

    node site/web/verifier_site.js http://127.0.0.1:8770 <captures> lignes:poutre
    LIGNES=tout …                      chaque cas de référence (sinon ceux qui, ensemble, montrent presque tout)
    LIGNES_FORMATS=tel LIGNES_RELEVE=<dossier> …    un format ; chaque faute dans un fichier
    LIGNES_TEXTES=<dossier> …          ce que chaque écran dit, blancs normalisés : deux sites se comparent texte à texte

- le bloc « lignes » lit les boîtes par lui-même : il se joue tel quel sur un site qui n'a pas l'observateur, et rougit ;
- il ouvre UNE page pour ses cinq formats (le moteur démarre une fois) et ne relit pas deux fois le même texte à la même largeur ;
- un rouge se lit « [état · endroit] « fin de la ligne » ⏎ « début de la suivante » (la règle, l'élément) » : la correction est dans le
  texte ou dans la mise en page du module, jamais dans le contrôle ;
- **au passage complet**, `outils/parcours_parallele.py` joue « lignes » éclaté, un morceau par écran.

## Rien ne sort de sa boîte : le bloc « boites » du harnais, `tests/test_feuilles_boites.py` (24/12/2026)

La règle : `docs/site/CHARTE_ERGONOMIE.md`, § 4 ; l'avant et l'après, les mutations : `docs/site/mesures/2026-12-24_boites_de_l_ecran.md`.
Deux gardes : l'une MESURE l'écran, l'autre tient les sources.

**Le bloc « boites »** (`site/web/verifier_boites.js`, joué par `verifier_site.js`) lit l'écran par lui-même, comme l'œil
(`Range.getClientRects`, `scrollWidth`, `getComputedStyle`, `checkVisibility`), et compte sept sortes de défaut : une
colonne de tableau hors de la fenêtre (ou qu'on ne voit jamais entière à côté de celles qui restent : la première et la
dernière ; dans une bibliothèque, la première seulement) ; une étiquette du site tronquée (ou une pastille avalée par les
points d'un nom, ou le choix allumé hors de sa bande) ; la valeur d'un champ plus large que sa place ; un texte hors de sa
boîte (ou qui fait défiler de côté tout son panneau : seuls un tableau et une bande en ont le droit) ; un texte au bord de
l'écran ou de sa carte ; une unité en capitales ; un défilement de côté que rien ne montre.

- Où : chaque module (la note neuve, puis des cas de `tests/reference_refonte`, et le plus riche d'entre eux avec un nom d'un seul mot
  dans chaque champ de nom), l'accueil, les projets, l'équipe, les paramètres, les trois bibliothèques. Dans chacun : chaque rubrique,
  chaque vue, le résultat déplié, chaque fenêtre de calcul, chaque sélecteur, chaque menu, les bulles d'aide, les plus longs messages.
- Largeurs : 1 440, 1 280, 1 180, 1 024, 820 et 390 px ; 320 px est mesuré (ligne « MESURE »), sans bloquer.
- Il se joue en morceaux : `boites:<clé>` (`outils/parcours_parallele.py`, `ECLATES`) ; `--module <clé>` le joue avec le reste.
- Pour le lire en détail : `BOITES_RELEVE=<dossier>` écrit chaque faute (où, quel texte, de combien) ; `BOITES_PHOTOS=<dossier>` prend une
  capture de chaque écran lu ; `BOITES_FORMATS=390` ne joue que cette largeur ; `BOITES=tout` joue tous les cas de référence, `BOITES=noms`
  seulement l'écran au nom d'un seul mot.

**`tests/test_feuilles_boites.py`** (sans navigateur, une seconde) tient les sources : la liste FERMÉE des règles qui écourtent un
nom tapé par « … » ; le Python qui n'écourte aucun texte du site ; les tableaux de calcul (`.vtab`) et la colonne des champs (`--ch`)
sans largeur figée ; l'observateur unique (`veillerBoites`) ; les menus et les champs longs ; les segments. Une étiquette qu'on coupe de
nouveau y rougit avant le navigateur.

## Les textes des dessins des notes : une place, une taille, une case (lot DH, étape 5, 23/12/2026)

La garde `tests/test_textes_dessins.py` lit l'encre de chaque texte sur le PDF de chaque note du corpus. Deux règles y entrent
(`tests/outils_notes/juge_dessins.py`), et trois contrôles rapides gardent les dessins à leur source :

- **« texte hors de sa case »** : chaque case d'un cartouche est une zone déclarée au point d'écriture
  (`ndc_pdf/releve_textes.py` : cartouche du kit A3, garde-corps, plancher, fondation de grue) ; un texte dont l'encre en
  sort de plus de 0,5 pt est une faute (« ÉCHELLE DE L'ÉLÉVATION » en sortait de 5,2 pt).
- **Le plus petit texte de dessin de chaque GENRE de note** (`plus_petit`, `PLUS_PETIT`) : un plancher en points, qui ne fait que
  monter. Un indice se lit avec son symbole : il est mis à part. La garde imprime la taille mesurée de chaque genre, et rougit
  si l'une descend sous son plancher ou si un genre nouveau n'en a pas.
- `tests/test_etiquettes.py` : la passe commune des dessins du kit (`acier/etiquettes.py`) — les règles sur des scènes d'essai, puis
  la FAMILLE des vues de la cornière, du garde-corps, des soudures et des assemblages, à l'écran et à l'échelle de la note : 0
  refus, 0 chevauchement ; les copies de la notation d'un indice liées à `ndc_pdf/mathx.py`.
- `tests/test_plancher_charges_dessin.py` et `tests/test_dessins_saf.py` : les plans du plancher et de la SAF (états du parcours et
  états durs, à la taille de la note et du téléphone ; la zone où la portée se saisit suit son texte ; rien hors de la feuille), et le
  liseré d'un texte, imprimé dans sa couleur.
- `tests/test_garde_corps_schemas.py`, § 9 bis : chaque vue sur son papier ; aucun trait sur le nom d'une charge ; un écran étroit écrit
  tout ce que l'écran large écrit (les charges, la règle des cas).

Chacun joue ses mutations en mémoire (la règle de place éteinte, la recherche de place qui échoue, les surfaces d'appui oubliées,
le liseré peint en noir…). Ce que la garde a mesuré, avant et après, et les mutations qui la font rougir :
`docs/site/mesures/2026-12-24_dessins_des_notes.md`.

    /usr/bin/python3.12 tests/test_etiquettes.py
    /usr/bin/python3.12 tests/test_plancher_charges_dessin.py
    /usr/bin/python3.12 tests/test_dessins_saf.py

## Les dessins de l'écran : le bloc « dessins » du harnais et sa suite (lot DH, étape 5, 23/12/2026)

La règle, la méthode et les décisions : `docs/site/DESSINS_ECRAN.md` ; la mesure avant et après :
`docs/site/mesures/2026-12-24_dessins_ecran.md`.

- **Au navigateur**, `node site/web/verifier_site.js <adresse> <dossier> dessins[:<clé>]` (`site/web/outils/verifier_dessins.js`, le juge
  `juge_dessins.js`) : chaque vue SVG de chaque module et de chaque bibliothèque, au PC, à la tablette et au téléphone, jugée sur ses
  PIXELS — un texte qui en touche un autre, qu'un fond ou un trait cache, noyé dans ce qu'il recouvre, hors du dessin, sous 9 px. Les
  états : `tests/etats_dessins_ecran.py` (les cas de référence dont le dessin diffère, et des cas construits) ; les cas construits se
  rejouent avec une police de secours. À chaque module, cinq TÉMOINS prouvent que le juge voit (un texte cloné et décalé de 0,3 em, un
  fond peint après un texte…) ; au premier état, une pièce cliquable de chaque sorte répond et le zoom garde la composition. Découpé par
  module (`outils/parcours_parallele.py`).
- **Sans navigateur**, `tests/test_dessins_ecran.py` : la taille de chaque texte de chaque composition ; les boîtes des lettres
  (`tests/boites_dessin.py`, les vraies lettres d'Inter) — aucun texte n'en touche un autre, ne sort du dessin, n'est couvert ni traversé
  par un trait peint après lui ; les mêmes pièces d'une composition à l'autre, la vignette, les copies nommées entre Python, CSS et
  JavaScript, les cas qui ont coûté ; ses mutations dans la suite même.
- **Une suite qui lit un dessin** passe par `tests/compositions_dessin.py` : un dessin porte jusqu'à trois compositions, un trait s'y
  compte sur UNE (`pc`), une phrase repliée s'y relit d'un trait (`phrases`).

    /usr/bin/python3.12 tests/test_dessins_ecran.py             # trois à quatre minutes ; « … bois sol » : ces modules ; « … mutations » : elles seules
    /usr/bin/python3.12 tests/etats_dessins_ecran.py --liste    # les états que le harnais ouvre

## Une grandeur, une écriture par écran : `tests/test_ecritures_ecran.py` (étape 5, 23/12/2026)

La garde des nombres (`tests/test_point_decimal.py`) lit un nombre à la fois ; celle-ci lit un ÉCRAN : tout ce que l'œil y
lit — données, résultats, vues, dessins, tableaux, fenêtres de calcul, champs compris — à chaque pas des cas de référence des
vingt modules, dans chaque rubrique des bibliothèques et dans vingt et un de leurs états (`ETATS_BIB` : des saisies au-delà de mille, à virgule ou
négatives, chaque élément au feu — la page d'arrivée seule cachait « N_Ed,fi / N_Rd » sans indices et « 1250 / 60,29 » ; 24/12/2026). Cinq
règles (`tests/outils_gardes/regle_grandeur.py`) :

    /usr/bin/python3.12 tests/test_ecritures_ecran.py            # une dizaine de minutes
    /usr/bin/python3.12 tests/test_ecritures_ecran.py bois sol   # une passe restreinte à des modules (« bibliotheques »)

1. la même GRANDEUR — même symbole, même unité, même valeur — ne s'écrit que d'UNE façon : « V_Ed 125 » dans le champ et
   « 125,0 » dans la bande, « L = 7,2 m » et « 7,20 m », « kNm » et « kN·m », « MPa » et « N/mm² » rougissent. La lecture
   marque l'indice d'un symbole qu'il soit écrit par `<sub>` ou par un tspan abaissé, lit un champ comme « symbole = valeur
   unité », une cellule qui suit celle de son symbole aussi, et laisse les expressions (« γ_c = 1 · 30 / 1,5 ») ;
2. un SYMBOLE porte son indice : ni « VEd », ni le tiret bas de la notation interne (« h − y_G ») ;
3. un RÉSULTAT n'a pas les décimales d'une saisie : trois au moins et cinq chiffres significatifs au moins, hors d'une
   saisie de l'état, du terme d'une formule et d'un résultat repris dans la formule suivante ;
4. un nombre d'au moins quatre chiffres a l'espace de ses milliers partout, dessins compris : « 0,04 × 1000 × 200 = 8 000 mm² »
   rougit. La règle est celle de l'écran (`commun.milliers`, appelée par `commun.terme_fx` dans toute ligne de calcul et par
   `commun.phrase`) ; elle laisse une norme, une désignation, une date, une édition (« Ergon 2018 », « mai 2018 »). La garde lit
   aussi les formules sans elle (`regle_grandeur.colles`) : une garde qui n'appelle que la règle qu'elle garde ne voit pas ses
   erreurs — « 42,5/68438 » restait collé, « 5/ » pris pour le jour d'une date (trouvé à la reprise du 24/12/2026) ;
5. dans un min() ou un max(), les arguments se séparent par « ; » : la virgule est décimale. « max(1 017 − 24,5 × 0,45 − 1 004,
   515,29 − … ) » se lisait « 1 004,515 » (24/12/2026 : fondations de grue, garde-corps, assemblages, soudures ; les autres écrans et
   les notes A3 avaient déjà le « ; »). `commun.arguments`, appelée par `commun.terme_fx`, est liée à la règle de la note.

Les exceptions sont NOMMÉES par nature (`EXCEPTIONS`), chacune sert ou rougit ; ce qu'une autre part de l'étape corrige en même
temps est dans `EN_ATTENTE`, que la fusion VIDE. **Vidée le 26/12/2026 (réunion de l'étape 5)** : la garde a alors trouvé quatre
croisements qu'aucune part ne pouvait voir seule, corrigés à la source — bois : « q = 0,8 kN/m » sur sa ligne de calcul à côté de
« 0,80 » au dessin (`api_web/bois._repris` : jamais moins de décimales qu'ailleurs sur l'écran) ; cornière : « R 35 kN » au résumé de
la section à côté de « 35,00 » ; garde-corps : « Z = 10,296 kN » repris « 10,3/2 » (`acier/garde_corps/formules._reprises`) ; éclisses :
« compression 1556,4 kN » sur un dessin (`eclisses/schemas.py`, `ecriture.milliers`). Et un cinquième, trouvé par la suite du
plancher : le NOM d'une fiche cité dans une phrase (« Plaque de grue composite · 1000 × 1000 ») y prenait l'espace des milliers,
à côté du même nom écrit tel quel dans la liste — `commun.phrase(…, noms=…)` l'écrit comme sa fiche le porte. Une vue sans `<svg>` est un TABLEAU, pas un dessin : les règles la lisent
(« déduit de qc et fs », sous un tableau du sol, leur échappait). Huit témoins de mutation dans la suite même, un écran léger chacun (la bande
des assemblages à une décimale fixe, la charge du garde-corps sans ses décimales, les lignes de calcul de la dalle sans leurs milliers, la
cornière sans ses indices, l'armature avec les décimales d'une saisie, les soudures avec la virgule d'un max(), le champ d'une bibliothèque sans
ses milliers, ses avertissements du feu sans leurs indices). La mesure avant et après :
`docs/site/mesures/2026-12-23_ecritures_ecran.md`.

## Un texte tapé se lit tel quel : `tests/test_noms_tapes.py` (réunion de l'étape 5, 27/12/2026)

Depuis l'étape 5 l'écran écrit les symboles du moteur avec leur indice. Un nom que l'utilisateur TAPE n'est pas un symbole. Le défaut a
été trouvé à l'ŒIL, sur une photo de l'état final — le bloc « Note entière » du taux d'armature lisait « POUTRE » et un indice « B12 » ;
aucun contrôle ne le voyait, et la version en ligne écrivait le nom tel quel. La suite (seize secondes, sans navigateur) :

- **le balayage** : chaque module du registre, sa note neuve (un élément de plus quand il sait en ajouter), chaque champ de TEXTE que
  l'écran donne à taper (`data-sorte="texte"`) rempli d'un nom à tiret bas par l'action « modifier » ; rien de ce que le module rend
  (résultat, données, vues, fenêtres) ne porte ce nom avec un indice, et le balayage n'est pas vide (65 champs, 20 modules) ;
- **les briques** : `symb_math(s, noms)`, `ligne_verif(…, noms=)`, `etabli_compact.entete(…, noms=)` — le nom tel quel, les symboles à
  côté de lui indexés, la sortie d'avant à l'octet près sans `noms` ;
- **le refus** : ce qu'il cite entre guillemets n'est ni indexé ni renommé (`commun.refus`, `commun.refus_html`) ; le bandeau de la
  page est la copie de cette règle, liée par `tests/test_site_js.py` (§ 13) ;
- **deux mutations** : sans `noms`, le balayage retrouve le défaut dans les quatre modules où il se lisait (taux, maturité, sol,
  fondations de grue) ; le routeur sans la règle des citations rend « t_w » pour la saisie « tw ».

Reste connu : la note PDF du profilé (`docs/site/SUITE_DU_CHANTIER.md`, § 3).

## Les états anciens : `tests/test_etats_anciens.py` (étape 5, 23/12/2026)

Un état enregistré avant une règle s'ouvre, calcule comme avant et se lit juste. Construits par le moteur, ouverts avant et
après : le même calcul au bit.
- plancher : les textes des anciens gabarits (`plancher/charges/migration.py`), remplacés mot pour mot, jamais un texte retouché ;
- choix de profilé et plancher : une longueur gardée hors du millimètre (6,0049 m) nommée à l'ouverture, écrite « 6,0049 »
  partout — jamais « 6,00 ».

## Le signe « − » à l'écran, et une cote seule (étape 5, 23/12/2026)

- `tests/outils_gardes/regle_signe.py` : un nombre négatif ne s'écrit pas au trait d'union (« -200 mm »). La règle est UNE,
  lue par la garde de l'écran (`tests/test_point_decimal.py`) et par le juge des notes ; les valeurs des CHAMPS et des attributs,
  lues par des machines, gardent « - ». Elle avait 66 lieux à l'écran (assemblages, catalogue, sol, une bibliothèque).
- La même garde PROVOQUE des refus : la Section quelconque (tube trop épais, rayons, secteur, perçage), les bornes du flambement,
  du catalogue, du sol, les positions de la dalle — ce qu'un utilisateur fait paraître en tapant. Elle y lit aussi la FAÇON DE
  PYTHON (`FACON_PYTHON`) : l'exposant (« 1,23457e+06 », que la virgule posée après coup cachait à la règle du point ; vu au bois)
  et la valeur reçue telle que Python l'écrit (« 'abc' », « list »). Sans registre ; trois témoins rouges, quatre verts. Depuis le
  24/12/2026, elle tape aussi dans chaque champ de nombre des bibliothèques (« « As_req » ramené dans 0 à 1000000 »).
- `tests/test_saisies_relues.py` : une cote SEULE dans son bloc n'a pas de mot qui la nomme ; elle ne se juge plus sur son rang, qui
  bouge avec le dessin, mais sur le COMPTE des écritures exactes (`nommer_les_seuls`) — « 10,00 » lu au rang de L_y = 10,005 est la
  cote de L_x tant que chaque cote de L_y est écrite « 10,005 ». Une seule manque, et la faute revient.

## Les écritures des notes que les gardes lisent (lot DH, étape 5, 23/12/2026)

Décisions du bureau du 23/12/2026. Chaque classe a son motif au juge des notes, mesuré au corpus complet avant d'entrer
(2 860 documents), ses cas rejoués sans corpus, et sa mutation.

- **`tests/test_point_decimal_notes.py`** juge aussi, dans le PDF rendu :
  - un **symbole à indice** imprimé avec son tiret bas (« M_x », « k_mod ») — 9 385 lieux mesurés ; et le même symbole **composé à
    moitié**, la suite de son indice posée sur la ligne (« kₘod », « m », « R » en indice puis « d ») : lu sur les textes POSÉS, le
    texte du PDF ne le dit pas — 64 lieux mesurés (bois, SAF), aucun faux ; ou écrit **à plat** (« mRd ») dans une note du kit, qui
    compose les siens (une note A3 les écrit tous en ligne, c'est sa règle) — 284 lieux mesurés (plancher, SAF, dalle, poutre),
    aucun faux ;
  - le **signe moins au trait d'union** : la règle unique de l'écran et des notes, `tests/outils_gardes/regle_signe.py`
    (`regle_signe.CAS` rejoués par les deux) ; l'étalon du kit exclu par son nom ;
  - les **nombres calculés** (`tests/outils_notes/juge_nombres.py`), qui relit les SAISIES de l'entrée pour ne jamais juger
    une saisie : une petite valeur réduite à un chiffre utile (« M = 0,07 kN·m », « 0,0 mm (L/> 100 000) »), la même grandeur à
    deux précisions (« V = 0,51 » et « 0,514 »), une valeur calculée aux décimales d'une saisie (« 95,0018 limite »,
    « 1 028,571 »), une valeur d'au moins quatre chiffres sans l'espace de ses milliers (« = 1057,8 kN »). Les écritures voulues
    à autant de chiffres sont nommées avec leur raison (`VOULUES`) ; le jeu d'essai figé du kit est exclu par son genre.
- **`tests/test_ecritures_kit.py`** (neuf, quelques secondes) fige à l'octet les écrivains du kit des formules — trois chiffres
  utiles, les milliers à l'espace fine, les arguments d'un min ou d'un max séparés par « ; » (la virgule est décimale), une valeur
  que seul le bruit du calcul sépare de sa limite — et leurs lecteurs, avec leurs mutations.
- **`tests/test_sans_taux_valeurs.py`** lit aussi les deux motifs d'un **chemin du dépôt** (`tests/motifs_chemins.py`) et le code
  d'un essai du cahier des charges (« (T14 : … »).
- **Les listes d'attente** (`PAS_ENCORE_INDICE`, `PAS_ENCORE_NOMBRES`, `PAS_ENCORE_MILLIERS`) nomment ce qu'une autre part de l'étape corrige en
  même temps ; un cliquet (`gardes.controler_cliquet`) les fait rétrécir : au-dessus du plus bas versé, ou un genre où le
  juge ne trouve plus rien au corpus complet, la garde rougit. La réunion de l'étape les a vidées (27/12/2026) : les trois listes
  sont `{}`, et le cliquet les y tient.
- **La bande 95–100 % sans les taux** : un état construit dans la bande par module (`test_note_corniere`,
  `test_note_soudures`, `test_note_assemblages`, `test_note_profil`), dit et coloré comme le même élément vers 55 %
  (`note_cas_outils.ecarts_bande`). Un calcul qui sortirait l'état de la bande fait rougir le cas : on retrouve une charge.
- **Une valeur reprise du bois** : `test_api_web_bois` et `test_note_bois` relisent chaque valeur sur sa ligne et dans
  celle qui la reprend, depuis les formules du moteur.
- **`tests/test_saisies_relues.py`** : une substitution au milieu d'une formule (forme b) demande un « = » avant le nombre dans
  son TEXTE ENTIER, sans deux-points entre les deux ; « NEd / VEd / MEd : 300 / ⟦⟧ / 5 kN » n'est plus excusé.

## Le témoin d'identité : le site rend la même chose, réponse par réponse (étape 2 de la migration, 27/12/2026)

La migration vers le seul site (`docs/site/SUITE_DU_CHANTIER.md`) réorganise le code — retirer Streamlit, une bibliothèque par
sujet, les doublons, les dossiers — sans RIEN changer à ce que le site rend. Les autres suites disent que ce qui est rendu est
JUSTE ; aucune ne disait qu'il est RESTÉ LE MÊME. Le témoin le dit, réponse par réponse.

**Ce qui est posé** — `tests/identite/<clé>.json`, un par module du registre, plus `bibliotheques` et `gabarits` (la page
« Paramètres ») : des PARCOURS, des suites de requêtes du routeur telles que l'écran les envoie, et l'EMPREINTE de chaque
réponse, entière : fragments HTML, dessins, état, résumé, messages, fichiers ; d'une note PDF, le texte et les pixels de chaque
page. Trois sortes de parcours (`tests/identite/parcours.py`) :

- **cas** : chaque cas de `tests/reference_refonte/cas.py`, ses requêtes telles quelles ;
- **balayage** : UN geste depuis l'état final de chaque cas — chaque champ (un peu moins, un peu plus, ses bornes, ce que le
  moteur doit refuser), chaque option de chaque menu, chaque bouton, un élément ajouté ou retiré, chaque fichier, la
  bibliothèque de la note, la note PDF ;
- **marche** : vingt gestes à la suite, tirés au sort (graine écrite) parmi ceux que chaque écran offre.

Les gestes sont LUS dans les réponses comme la page les lit (`tests/identite/gestes.py`). Les parcours, une fois écrits, sont
STOCKÉS : les rejouer ne relit aucun écran. Posé le 27/12/2026 sur la version en ligne : 2 183 parcours, **62 568 réponses dont
4 941 notes PDF** (`docs/site/mesures/2026-12-27_temoin_identite.md`).

**Les suites.** `tests/test_identite_<clé>.py`, une par témoin, toutes pareilles : mille réponses au moins ; les versions de
Python, pymupdf et reportlab du gel ; CHAQUE réponse rejouée a l'empreinte posée ; chaque champ et chaque choix des écrans de
départ est touché par un pas (un champ né depuis le gel se voit). Une suite par module pour que le lanceur ne rejoue que les
modules dont le code a changé (`--module dalle` joue le témoin de la dalle, pas les vingt-deux), et les joue de front : le rejeu
complet coûte 90 minutes de calcul. `tests/test_identite.py` : chaque module a son témoin et sa suite, et rien d'autre ; six
mutations ; il porte aussi les outils :

    /usr/bin/python3.12 tests/test_identite.py                          # l'ensemble et les mutations (dix secondes)
    /usr/bin/python3.12 tests/test_identite_dalle.py                    # le témoin d'un module
    IDENTITE_J=3 /usr/bin/python3.12 tests/test_identite.py --tout      # tous les témoins, trois de front, hors du lanceur
    … tests/test_identite.py --contre <arbre de référence> dalle        # chaque écart au caractère près
    … tests/test_identite.py --regeler --raison "…" dalle               # un changement VOULU : mêmes parcours
    … tests/test_identite.py --geler --raison "…" dalle                 # de NOUVEAUX parcours
    … tests/test_identite.py --deux-fois dalle                          # une réponse dépend-elle de ce qui a été calculé avant ?

**Un écart est classé**, pas seulement compté : ce qui se LIT change (un mot, un nombre) ou seulement le balisage, un dessin,
l'état ; d'une note PDF, son texte ou seulement son rendu ; et un parcours qui, rejoué deux fois de suite, ne rend pas deux
fois les mêmes réponses est dit INSTABLE — la réponse dépend de ce qui a été calculé avant. `--contre <arbre>` rejoue le pas
dans les deux arbres avec les outils de celui-ci et montre l'écart au caractère près ; l'arbre de référence est un arbre de
travail (`git worktree add`) au commit qui a versé le témoin (`git log -1 --format=%H -- tests/identite/<clé>.json`).

**Un regel est écrit.** `--regeler` (mêmes parcours, empreintes refaites) et `--geler` (nouveaux parcours : un écran a gagné un
champ, un module est né — sa suite est écrite avec son témoin) exigent `--raison` ; la raison, le commit et la MESURE de ce qui
a changé (réponses, parcours lus autrement, notes dont le texte change, notes dont seul le rendu change) restent dans le
fichier. Une entorse à l'identité se décide, elle ne se glisse pas. Les étapes 3, 5, 6 et 7 de la migration n'en demandent
aucune ; l'étape 4 renomme des clés : les chemins des pas stockés y seront traduits par la table des renommages, et c'est ce
qui se LIT (`lu`) qui devra rester le même.

**Ce que le témoin a trouvé en se posant.** Une réponse sur 62 583 n'était pas la même d'un processus à l'autre : le Choix de
profilé nommait une autre combinaison déterminante, à égalité de taux, selon les barres calculées AVANT dans la même séance
— la mémoire des moments critiques (`acier/barre/mcr.py`), à clé arrondie, passait d'une barre à l'autre. Corrigé
(`mcr.oublier`), figé par `tests/test_barre_moteur.py` § 12 ; le témoin posé avant la correction se rejoue après elle à
l'identique.

**Ses limites.** Il voit ce que le MOTEUR rend à l'écran, pas ce que la page en fait : le parcours du navigateur reste le juge
de l'affichage. Il envoie ce que l'écran peut demander : un menu ne reçoit que ses options (le refus d'une valeur hors liste
— une requête forgée, un état ancien — reste à `tests/test_etats_anciens.py`). Il est lié aux versions de pymupdf et de
reportlab : si l'une change, les témoins se reposent SUR LE COMMIT qui les a versés (un arbre de travail à ce commit,
`--regeler --raison "pymupdf x → y"`), puis leurs fichiers sont reportés. Hors de la clé du corpus des notes
(`tests/outils_notes/corpus.py`, `IDENTITE`) : il ne fait aucune note du corpus.

## La parité gelée : ce que l'écran Streamlit donnait, gardé après son retrait (étape 3 de la migration, 28/12/2026)

Les suites de parité comparaient, cas par cas, le site à l'écran Streamlit. L'application est retirée du dépôt (dernier
commit qui la contient : `a5c3cf62`) ; ce que ces suites prouvaient est gardé ainsi — la mesure, la contre-épreuve et les
chiffres : `docs/site/mesures/2026-12-27_retrait_streamlit.md`.

**Un gel** — `tests/parite_gelee/<suite>.json` : pour chaque cas de la parité, l'EMPREINTE de ce que le site donnait le jour
du retrait, quand la comparaison avec l'écran était verte sur ce cas. Quinze gels, 3 733 empreintes (3 721 depuis le
28/12/2026 : quatorze empreintes de ce qu'un lecteur d'ancien fichier relisait sont parties avec lui, deux sont nées
pour tenir les défauts du moteur du sol — des révisions écrites, chacune avec sa raison). L'outil
(`tests/parite_gelee/__init__.py`) :

    from parite_gelee import Gel, conclure
    GEL = Gel("dalle_moteur")
    chk("cas 12 : parité gelée", GEL.tenir("parité · cas 12", resultat))    # tout le résultat du moteur, d'un bloc
    chk("mutation … : vue", not GEL.egal("parité · cas 12", resultat_abime))  # une mutation se juge contre le gel
    conclure(chk, GEL, 95)                                                    # avant la ligne RÉSULTAT

- l'empreinte est sans perte : flottants bit à bit, 1 ≠ 1.0 ≠ True, −0.0 ≠ 0.0, ordre des clés indifférent ; ce qui ne
  s'écrit pas sans ambiguïté (des octets, une date, un objet) est REFUSÉ ;
- `conclure` rougit si une empreinte diffère, si une clé du gel n'a pas été rejouée (un cas perdu), si une clé jouée
  n'est pas au gel (un cas né sans décision), ou si la suite joue moins de cas que son minimum ;
- sans son fichier, une suite S'ARRÊTE : elle ne passe pas à vide.

**Un relevé** — là où l'écran était lui-même la donnée (ce qu'il affichait, ce qu'il écrivait, ses états), ce qu'il donnait
est gardé tel quel : cinq fichiers du même dossier, chacun avec `quoi`, `commit`, `releve`. Ils étaient six le jour du
retrait : `sol_fichiers.json` est parti le 28/12/2026 avec le lecteur qu'il tenait. Un relevé RETIRÉ reste inscrit dans la
garde (`RELEVES_RETIRES` : son sceau du premier jour, le jour, la raison) ; son fichier se retrouve dans l'historique.

**Un regel se décide.** Un gel ne s'écrit qu'une fois. Changer une empreinte, c'est dire que le site ne donne plus ce que
l'écran donnait : cela demande une raison écrite, gardée dans le fichier avec les empreintes d'avant.

    GEL_PARITE=regeler GEL_RAISON="…" /usr/bin/python3.12 tests/test_dalle_moteur.py    # les empreintes qui diffèrent
    GEL_VOIR="parité · cas 12" /usr/bin/python3.12 tests/test_dalle_moteur.py           # écrire l'objet d'une clé, à comparer à celui d'un arbre d'avant

**La garde** — `tests/test_parite_gelee.py` : l'outil (ce qu'une empreinte distingue, ce qu'elle refuse, un gel joué dans un
dossier provisoire : gel manquant, bit changé, clé oubliée, clé inconnue, regel sans raison) ; les FICHIERS — le dossier
tient exactement les quinze gels et les cinq relevés, et chacun a son SCEAU : l'empreinte de son premier jour, les
révisions défaites. Un gel ou un relevé modifié à la main, un regel passé sans que la garde soit mise à jour,
rougissent. Chaque gel est ouvert par UNE suite, qui le conclut une fois ; la mesure datée nomme chaque gel avec son
nombre d'empreintes.

**La contre-épreuve.** Un gel n'a de valeur que pris sur le code d'avant : les suites adaptées ont été rejouées dans un
arbre de travail du commit `a5c3cf62` (`git worktree add`, puis `tests/` remplacé par celui d'aujourd'hui) — 18 suites,
2 440 contrôles verts, les quinze gels reproduits. C'est la marche à suivre pour vérifier un gel plus tard.

## Un import mène à un fichier : `tests/test_imports_resolus.py` (28/12/2026)

Un fichier retiré laisse des imports derrière lui. Sous un `try`, dans un `if` ou dans une fonction, ils ne font rien
rougir : la section qui en dépendait saute en silence (c'est arrivé : 25 contrôles de `test_api_web_enrobage.py`, verts à
vide). La suite lit l'arbre de syntaxe de chaque fichier Python suivi par git — sans rien exécuter — et exige que chaque
`import a.b` ou `from a.b import c` dont le premier nom est un paquet du dépôt mène à un fichier, à un paquet qui contient
du code (un dossier réduit à son `__pycache__` n'en est pas un), ou à un nom que le paquet définit ; et qu'aucun fichier
n'importe `streamlit`. Elle sait rougir (un petit dépôt fabriqué, cinq imports cassés nommés avec leur ligne).

## Une donnée, un lecteur ; une liste commune, une écriture : `tests/test_bibliotheques_sources.py` (28/12/2026)

L'étape 4 de la migration réunit ce que plusieurs modules écrivaient chacun (`docs/site/MIGRATION_ETAPE_4.md` § 3). La
suite empêche le retour des copies. Elle lit l'arbre de syntaxe des fichiers Python suivis par git, hors `tests/` et
`outils/`, et compare les objets chargés :

- **un fichier de données, un lecteur** : le registre `LECTEURS` nomme, pour chacun des onze fichiers JSON du code, le
  fichier qui l'ouvre ; tout autre fichier qui écrit ce nom dans son code (docstrings exclues) rougit. Les exceptions
  sont nommées avec leur raison ; aucune n'est un second lecteur (le dernier, `rdm/section_profils.py`, est parti le
  30/12/2026 : le catalogue des profilés ne charge plus numpy) ;
- **le béton** : la poutre, la dalle, la prédalle et leurs notes désignent la même table ; les listes des ancrages, du
  pied de poteau, du générateur SAF et de la maturité sont figées (contenu, ordre, type) et prises dans le tableau 3.1 ;
  aucun fichier n'écrit trois noms de classes à la suite, sauf la table R'wk du classeur des fondations de grue ;
- **les armatures** : nuances, listes de diamètres communes et masse volumique figées ; les modules désignent le MÊME
  objet (`is`) ; les douze listes de diamètres que le site propose sont dans la série du tableau des armatures du
  bureau ; le registre `LISTES_DE_DIAMETRES` compte les listes écrites dans `beton/` et `saf/`, fichier par fichier —
  une liste nouvelle s'y inscrit avec sa raison, ou se désigne ;
- **l'acier, le bois** : les trois écrans lisent les nuances par la même fonction ; chaque liste de nuances est prise
  dans la table `acier/materiaux.py` ; les bois du plancher sont des classes de `bois/poutre/donnees.py` ;
- **les constantes physiques** écrites dans plusieurs moteurs (le module de l'acier, sa masse volumique) valent partout
  la même chose, au type près.

Elle sait rougir : neuf contrôles sur des sources fabriquées (un second lecteur, une liste recopiée, une constante qui
diverge). Les registres d'exceptions ne peuvent que se vider : y ajouter une ligne demande une raison écrite.

## Une police ne s'écrit qu'à un endroit : `tests/test_charte_ecran.py` (28/12/2026)

La charte de l'écran (`docs/site/CHARTE_GRAPHIQUE.md`) : une famille, une graisse et une taille de police sont des
JETONS de la règle `:root` de `site/web/css/charte.css`, et les 27 autres feuilles écrivent le nom du jeton. La suite
lit les feuilles avec le lecteur de `outils/charte_ecran.py` (chaque déclaration, avec son contexte et sa place) :

- **le lecteur** lit une feuille comme le navigateur (commentaires, chaînes, règles `@media` et `@container`), et
  REFUSE ce qu'il ne sait pas lire (une règle imbriquée) plutôt que de le lire de travers ;
- **les jetons** : chacun est défini une fois, dans `:root`, par une valeur écrite ; aucune feuille, aucun thème,
  aucune page, aucun script ne le redéfinit ; les tailles sont des pixels et vont en croissant ; chaque graisse
  tombe dans UNE plage que le site sert (`site/web/outils/polices.py`), et chaque plage ne porte qu'UN jeton
  (29/12/2026 : deux jetons d'une même plage se dessinent pareil) ; chaque jeton est employé ;
- **les feuilles** : hors des jetons, elles n'écrivent en dur que ce que porte le registre
  `tests/donnees/registres/charte_ecran.json` — qui ne peut que rétrécir, et qui dit vrai. Un raccourci `font:`
  écrit tout en jetons n'est pas une écriture en dur ; une écriture du registre qu'on reformule (sa graisse passe au
  jeton, sa taille reste) y rentre avec sa raison écrite ;
- **les pages** : chacune charge la charte avant toute autre feuille, la charte existe en UN fichier, et la seule
  police écrite hors des feuilles est celle du bandeau de secours du démarrage ;
- **le document** porte chaque jeton avec sa valeur, et le nombre d'écarts ;
- **la preuve** (`charte_ecran.prouver`) voit une valeur changée, une règle retirée, un jeton redéfini — et ne voit
  pas un commentaire ajouté.

Une suite qui lit une TAILLE ou une GRAISSE dans une feuille (une constante du moteur liée à l'écran, une règle tenue
au mot près, le relevé des graisses employées) lit sa valeur, pas le nom du jeton : `tests/feuilles_ecran.appliquee`
rend la feuille telle que le navigateur l'applique. `test_etabli_compact.py`, `test_dessins_ecran.py` et
`test_polices_site.py` passent par elle.

**Le piège** (28/12/2026). Un contrôle qui CHERCHE une écriture (« font-weight: 650 ») ne rougit pas quand l'écriture
change de forme : il ne trouve plus rien, et rien n'est en faute. Le relevé des graisses de `test_polices_site.py`
n'en voyait ainsi plus que 8 sur 10 et restait vert. C'est la comptabilité des noms (`lancer_tests.py --comparer`) qui
l'a montré, parce que le nom de ce contrôle dit ce qu'il a lu. D'où deux habitudes : un contrôle qui relève dit
COMBIEN il a relevé, dans son nom ; et après un changement d'écriture, la comptabilité se lit ligne à ligne.

## Les polices des notes PDF s'écrivent à un endroit : `tests/test_charte_pdf.py` (29/12/2026)

La charte des notes PDF (`docs/site/CHARTE_GRAPHIQUE.md`, § 8) : les polices des notes, par rôle, et les tailles de
leurs gabarits sont des noms de `ndc_pdf/charte.py`. La suite lit le code avec le lecteur de Python (`ast`), pas par
une recherche de texte : une chaîne égale à un nom de police est vue où qu'elle soit écrite.

- **la charte** : chaque rôle nomme une police que les notes savent écrire (une clé de `fonts.FONTS`, ou une police
  de base du format PDF) ; chaque taille est un nombre de points ; un nom n'y est défini qu'une fois ; le module ne
  lit rien, pour que toute note puisse le lire ;
- **les fichiers** : hors de la charte et de la table des fichiers de police, aucun n'écrit un nom de police. Un
  fichier exempté l'est PAR SON NOM, avec sa raison, dans `tests/donnees/registres/charte_pdf.json` ;
- **les tables de tailles** (la planche A4, les notes A3, le bandeau de deux notes d'assemblages) lisent la charte,
  et chaque taille de la charte est lue ;
- **les tailles écrites à l'appel** (un nombre juste après une police, dans un fichier qui lit le paquet des notes)
  sont comptées fichier par fichier dans le registre, qui ne peut que rétrécir et qui dit vrai ;
- **le document** donne chaque rôle et chaque taille avec sa valeur, et le nombre de tailles écrites à l'appel ;
- **la preuve sait voir** : un nom remis en dur est vu à sa ligne, une taille de plus aussi.

Ce que cette suite ne dit PAS : que les notes n'ont pas changé. C'est le témoin d'identité qui le dit
(`tests/test_identite_*.py` : le texte et les pixels de 4 941 notes).

## Une grandeur, un nom — et les notes d'avant : `tests/test_cles_renommees.py` (29/12/2026)

Le 29/12/2026, 27 clés d'état de cinq modules ont changé de NOM, jamais de valeur (`docs/site/MIGRATION_ETAPE_4.md`,
§ 7). Une note enregistrée avant porte les anciens noms : `api_web.routeur.RENOMMAGES` les donne — UNE table — et
`renommer` la lit avant chaque `normaliser` d'un état reçu. La suite tient la table et ce qu'elle achète :

- **la table** : chaque ligne nomme une clé qui existe (le nom d'aujourd'hui est dans l'état d'usine, celui d'avant
  n'y est plus), sans chaîne ni collision ; le document la recopie ligne pour ligne ;
- **une note d'avant s'ouvre comme la même note d'aujourd'hui** : la réponse ENTIÈRE est égale, sur des valeurs hors
  usine (quatre modules et les huit configurations d'assemblage) ; neuf notes d'avant écrites à la main — le seul
  relevé des anciens noms qui ne vienne pas de la table — sont relues avec leurs valeurs ;
- **chaque ligne porte** : retirée, la note d'avant est refusée (Maturité, Données béton, poutre en bois) ou, pire,
  relue à la valeur d'usine sans un mot (un assemblage, un garde-corps : une poutre S235 relue S355) ;
- **`renommer`** : le nom d'aujourd'hui garde sa valeur, un état abîmé est rendu tel quel, rien d'autre n'est touché ;
- **les trois lectures** d'un état reçu — le calcul, le fichier à télécharger, l'envoi — passent par la table ;
- **un libellé ne se tire pas du nom d'une clé** : l'écran des assemblages écrit γM0, γM2,net… Le défaut est né du
  renommage (« γ mma_M0 ») ; ce sont les photos figées qui l'ont trouvé, aucune suite de module.

`tests/noms_d_avant.py` (pas une suite) lit la table À L'ENVERS. Il sert à cette suite, pour écrire les notes d'avant,
et aux témoins qui ne se refont pas : le gel de parité (`tests/parite_gelee`) a figé les saisies des assemblages sous
leurs noms d'avant, et trois suites (`tests/test_api_web_assemblages.py`, `…_pied.py`, `…_poteau.py`) les lui
présentent sous ces noms — les valeurs, elles, sont celles du site d'aujourd'hui. Le corrigé figé des doubles cornières
se lit de même (`tests/parite_double_corniere.py`).

Ce que cette suite ne dit PAS : que l'écran et les notes n'ont pas changé. Ce sont les photos figées
(`tests/test_reference_refonte.py`) et le témoin d'identité (`tests/test_identite_*.py`) qui le disent ; la mesure
`docs/site/mesures/2026-12-29_cles_renommees.md` en donne les chiffres.
