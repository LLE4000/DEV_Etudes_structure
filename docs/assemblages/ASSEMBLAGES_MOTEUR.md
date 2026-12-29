# Assemblages métalliques sur le site « Stab Méthodes » — moteur, écran, parité

*(28/12/2026) Les écrans Streamlit sont retirés du dépôt (dernier commit qui les contient : `a5c3cf62`). Ce que ce document dit de l'écran Streamlit, de son fichier (`modules/…`) et d'une parité rejouée « en direct » décrit l'état d'avant ; la parité est désormais GELÉE — `docs/TESTS.md`, « La parité gelée », et `docs/site/mesures/2026-12-27_retrait_streamlit.md`.*

> **Défauts NON CONSERVATIFS de l'écran Streamlit** (reproduits par le moteur, que le site importe tel quel ; le site
> les REFUSE, à la saisie comme à la relecture d'une note — §5 et §9) :
>
> 1. **γ nul accepté** (poutre–poutre et poutre–poteau) : γ<sub>M2</sub> = 0 rend boulons, pressions diamétrales et
>    cordons infinis ; le plat d'âme par défaut est déclaré « ASSEMBLAGE VÉRIFIÉ » à 60 % au lieu de 74 %.
> 2. **V<sub>Ed</sub> vide pris égal à 0 sans message** (toutes les attaches sur poutre et sur poteau) : « vérifié » à
>    60 % au lieu de 74 % (plat d'âme par défaut). Pied de poteau : un effort vide vaut 0 (N<sub>Ed</sub> : 79 % →
>    138 %, ici défavorable, mais faux).
> 3. **Rangées non entières arrondies en silence** (n₁ = 2,4 → 2 rangées) et **dimensions négatives acceptées** :
>    taux faux dans les deux sens.
> 4. **Aucune borne sur les nombres de rangées ou de tiges** : n₁ = 10⁹ épuise la mémoire (14 Go mesurés, processus
>    tué) — l'écran Streamlit s'arrête ; le site borne à 50 rangées et 20 × 20 tiges (§9).
>
> Une note .stab (ou un état du navigateur) qui porte l'une de ces valeurs n'est PAS calculée en silence par le site :
> le résultat dit « À corriger » et nomme le champ (§9). Avant cette relecture, le site la calculait comme Streamlit
> (V<sub>Ed</sub> vide relu → « Conforme » à 60 %).

Le module `assemblages` du site (`api_web/assemblages.py`) porte les sept attaches de l'écran Streamlit
« Assemblages métalliques » (`modules/assemblages.py`) dans le navigateur. Une **note** du site est le **projet**
multi-assemblages de Streamlit (`acier/projet.py`) : chaque élément de la note est un assemblage, de l'une des sept
configurations du registre (`acier/registre.py`).

| Famille | Configurations | Fichier d'aide du site |
|---|---|---|
| Poutre–poutre | plat d'âme soudé, doubles cornières, platine d'about (partielle) | `api_web/assemblages_poutre.py` |
| Poutre–poteau | les trois mêmes attaches, sur l'aile ou dans l'âme du poteau | `api_web/assemblages_poteau.py` |
| Pied de poteau | platine sur béton (vérification complète EN 1993-1-8 + EN 1992-4, et « platine à la main ») | `api_web/assemblages_pied.py` |

**Une huitième configuration n'existe que sur le site** (03/12/2026) : le **joint de continuité par éclisses
boulonnées** (poutre–poutre ; N, V et M), que Streamlit ne propose pas. Elle a sa fiche — `docs/assemblages/ECLISSES.md`
(modèle, vérifications, validation, points ouverts) — et son fichier d'aide, `api_web/assemblages_continuite.py`. Le
registre la range à part (`acier/registre.SITE`, état « site »). Ce document-ci décrit le portage des sept attaches de
Streamlit : là où il écrit « les sept », il parle d'elles ; les suites qu'il cite jouent désormais les huit.

## 1. Le calcul : aucun moteur extrait, aucun recalcul

Les moteurs existent déjà SANS Streamlit (`acier/assemblages/<famille>/<config>/` : `entrees`, `moteur`, `formules`,
`synthese`, `notation`, `texte`, `methode`, `exemples`, `schemas` ; `acier/assemblages/mecanique.py`). Le site les
importe tels quels — jamais `interface.py`, `ecran_*.py`, `note.py`, `rapport.py`, `carte.py`, `ui_commun.py`, qui
chargent streamlit ou reportlab (le relevé du paquet, `site/web/construire.py`, l'interdit ; le test 11 le rejoue).

Le chemin d'un jeu de saisies est **celui de l'écran Streamlit**, pas à pas :

| Étape | Écran Streamlit | Site |
|---|---|---|
| lecture d'un fichier | `entrees.charger_json` | `assemblages.valeurs_normales` → `entrees.charger_json` |
| forme des widgets | `carte.valeur_widget` (nombre flottant ou vide, option valide, texte) | `assemblages.valeur_widget` — **copie nommée**, comparée à l'original champ par champ (test 2) |
| dimensions vides d'une pièce « Personnalisé » (pied : platine, hef, hauteur du massif aussi) | `carte.dimensions_vides` + `carte.provisoire` : vérification suspendue, dessin provisoire | `dimensions_vides` + `a_calculer`, valeurs provisoires = `ecran_saisie.DIMENSIONS` (copie nommée, test 2) |
| calcul | `moteur.compute` (pied : `calcul.compute`) | le même |

Le site ne calcule rien : verdict, taux, lignes par pièce (`synthese.taux_par_element`), E<sub>d</sub>/R<sub>d</sub>
(`synthese.ed_rd`), formules substituées (`formules.textes` / `formules.lignes`), alertes (`notation.ligne_alerte`),
dessins (`schemas`), note texte (`texte.construire_texte`), méthode (`methode.METHODE`) viennent du moteur ; le site
les MET EN FORME avec les briques de `api_web/commun.py`. La validation (`run_bench`) n'est plus dans le site depuis le
29/12/2026 : les bancs vivent dans `tests/bancs_assemblages/`, les suites les rejouent ; le site ne garde que les
exemples à charger (`exemples.py` de chaque famille).

Les textes que l'écran Streamlit écrit dans ses fichiers d'écran (qu'on ne peut pas importer) sont des **copies
nommées**, liées à l'original par un test qui fait tourner l'écran avec un faux `st` :
`NON_REVERIFIES_PA/DC/PB` (= `ecran_resultats.NON_REVERIFIES`), les « paramètres retenus »
(= `ecran_resultats._parametres_retenus`), le « détail de la solution retenue par défaut » et la règle de choix de
l'onglet Prédim (= `ecran_resultats.onglet_predim`), les dimensions provisoires (= `ecran_saisie.DIMENSIONS`).

## 2. L'architecture

- `api_web/assemblages.py` : l'**aiguillage** (MODULE, PAGE, état de la note, liste des assemblages, menu
  Configuration, saisie, sélecteurs) et la **carte commune** des configurations (cadre Données en sections, verdict et
  lignes de résultat, fenêtres de calcul, vues de la toile). Une configuration y est DÉCRITE par un objet `Config`
  (son moteur, ses sections, ses libellés courts, sa pièce par groupe, ses formules, ses copies nommées, ses dessins,
  son prédimensionnement) ; rien de propre à une configuration n'est écrit dans ce fichier.
- `api_web/assemblages_poutre.py`, `_poteau.py`, `_pied.py` : une famille chacun, **sans MODULE** (le registre du site
  ne voit qu'un module). Ils sont chargés à la fin de `assemblages.py` et s'enregistrent (`A.enregistrer(Config(...))`).
- `site/web/css/modules/assemblages.css` : les vues « document » (prédim, note, méthode, validation), les tableaux du
  module (en-têtes sans capitales forcées : « η » ne devient pas « Η »), le menu Configuration pleine largeur.

## 3. L'écran (famille poutre–poutre, construite et vérifiée en entier)

> **Revue de l'écran du 26/11/2026 — elle prime sur celle du 25/11 et sur la description ci-dessous, là où elles
> diffèrent.** Demande du propriétaire, sur deux captures de la platine d'about (HEA 320 sur HEA 400,
> V<sub>Ed</sub> = 400 kN, M24 : « η 131 % », « Impossible — platine trop étroite (pince e2) ») : « avant, je cliquais
> sur le dessin et je pouvais tout choisir […] réactive ça, c'était assez pratique […] en haut à droite, il y a un gros
> 131 % et une autre ligne : dans le module en béton, ça on avait supprimé […] ça me dit que c'est pas bon : que ça me
> propose une solution bonne. Les pinces, par exemple, je suis pas bon : que ça me propose un truc qui serait correct
> […] dans les options, ça propose un diamètre 16 à 22 : que ça ne mette pas ça, que ça mette les boulons qui
> conviennent ».
>
> - **Le dessin se MANIPULE** (`api_web/dessin_assemblages.py`, `site/web/js/plan.js` — le composant du Générateur SAF,
>   les trois formats). Le dessin cliquable existait dans l'écran Streamlit et n'avait jamais été branché sur le site ;
>   le kit des schémas écrivait toujours ce que chaque objet règle. Une COTE se tape sur le dessin (un champ s'ouvre
>   sur elle ; la valeur part par le chemin du champ des Données) ; une PIÈCE ouvre son sélecteur — profilés, boulons,
>   cornières, tiges : la liste du résultat, chaque ligne calculée par le moteur — ou mène à son champ (le plat, un
>   cordon, les efforts : la rubrique s'ouvre, au téléphone l'onglet Données vient devant) ; « + » et « − » règlent
>   les rangées d'un groupe de boulons. Le dessin est un RACCOURCI : une cible n'est posée que si son champ existe
>   dans le cadre Données rendu (R1). Au doigt, une cote proche du doigt l'emporte sur la pièce touchée ; au clavier,
>   Entrée sur l'objet. Le glisser du kit (jeu, décalage, tiges) n'est PAS branché — voir
>   `docs/site/DESSIN_CLIQUABLE_ETUDE.md`, niveau (b).
> - **Plus de gros taux en tête** : l'en-tête du bloc « Vérifications » dit l'état et le taux, la ligne qui gouverne
>   est marquée ; la ligne « Géométrie » dit ce qu'elle compare dès qu'une distance n'est pas conforme (« Platine –
>   e2 (bord latéral) : 30,0 mm < 31,2 mm »). Pied de poteau « À vérifier » : la raison est un message.
> - **« À corriger »** (`api_web/assemblages_corriger.py`) : un assemblage que le moteur ne vérifie pas s'ouvre sur ce
>   bloc, avant les vérifications. (1) Chaque DÉFAUT DE GÉOMÉTRIE que le moteur nomme (alerte bloquante, pince ou
>   entraxe hors du Tableau 3.3) et ses RETOUCHES en un geste — « b<sub>p</sub> 150 → 155 mm » : la plus petite
>   retouche d'UNE saisie de l'attache ou des boulons avec laquelle le moteur ne signale plus ce défaut, ni aucun
>   nouveau (`acier/assemblages/corrections.py`, neuf — aucune formule : il cherche par crans de 5 mm, d'une rangée
>   ou d'une épaisseur de la série, le calcul complet juge ; 4 à 46 calculs, moins de 0,2 s hors navigateur).
>   (2) La SOLUTION VÉRIFIÉE et « Appliquer » : la conseillée, et celle qui garde le diamètre choisi quand elle
>   existe ; « Autres solutions » ouvre la liste. (3) Sans aucune solution : la vérification qui bloque, puis
>   « Profilés qui conviennent » — les profilés plus hauts de la famille (ou d'une autre : puces), chacun avec SA
>   solution vérifiée, cherchée au clic ; en retenir un recopie le profilé et sa solution. Cas des captures :
>   HEA 340 (98 %), ou HEB 320 (90 %).
> - **Plus de plage de diamètres** : « Ø min » et « Ø max » quittent les Options ; la recherche parcourt tout le
>   catalogue des boulons et rend une solution par diamètre qui convient (`assemblages.chercher_solutions`). Le taux
>   cible et les pinces k·d₀ restent.
> - **Preuves** : `tests/test_dessin_assemblages.py` (le contrat des sept configurations — chaque cible existe dans les
>   Données —, l'aller-retour, 8 mutations), `tests/test_assemblages_corriger.py` (chaque retouche recalculée hors de
>   la recherche, chaque bouton essayé, les profilés qui conviennent, 12 mutations), `site/web/verifier_site.js`
>   filtre « assemblages » (trois formats).
>
> **Revue de l'écran du 25/11/2026 — elle prime sur la description ci-dessous, là où elles diffèrent.** Demande du
> propriétaire, sur une capture (doubles cornières, HEA 300 sur HEA 400, V<sub>Ed</sub> = 200 kN : « AUCUNE combinaison
> ne respecte le taux cible ») : « dans la partie centrale, on devrait juste avoir élévation, plan, droite […] le
> prédimensionnement, c'est pas là son endroit […] à droite, on a la vérification ; en dessous, le prédimensionnement
> […] quand on clique dessus, j'ai aucune solution proposée […] Ça pourrait épaissir ma platine, ça pourrait rajouter
> des boulons […] Les propositions, ça doit nous proposer des propositions qui sont correctes. La seule raison pour
> laquelle ça n'irait pas, ce serait que les profilés seraient pas assez suffisants […] poutre et grugeage, ça pourrait
> être regroupé […] affichage, coefficients, modèle : plutôt dans un truc d'option, et dans l'option, afficher les
> pourcentages de résultats dans la note de calcul ou pas ».
>
> - **Toile** : les DESSINS seulement — Élévation, Plan, Droite (poutre–poteau : Coupe A-A ; pied de poteau : ses vues
>   de résultat, plan, coupes, domaine, répartition, efforts). Les onglets Prédim, Note, Méthode et Validation sont
>   retirés. Ce que l'onglet Méthode portait d'utile au calcul — ce que la vérification NE COUVRE PAS
>   (`Config.non_reverifies`, `sans_objet`) — est écrit au pied de CHAQUE fenêtre de calcul (`assemblages.perimetre`) ;
>   les bancs de comparaison de l'onglet Validation sont rejoués par les suites du dépôt à chaque modification.
> - **Données** : Assemblage · Poutres (profilés, position ET grugeage ; poutre–poteau : « Poteau et poutre ») · la
>   pièce d'attache · Boulons · [Soudures] · Efforts ELU · **Options** (coefficients et modèle, règles du
>   prédimensionnement — taux cible, Ø min et max, k·d₀ —, note de calcul, cartouche, cotes des dessins, exemples
>   publiés, « Rétablir »). Plus de bascule « Mode » : une note enregistrée en mode prédimensionnement est relue en
>   vérification, la proposition du moteur recopiée (`assemblages.sans_mode_predim`, ce que faisait « Appliquer »).
> - **Résultat** : le bloc « Vérifications », puis le bloc « Prédimensionnement » : la ligne « Solutions » ouvre le
>   sélecteur des **solutions vérifiées**. Plus de cadre au pied (comme dans tous les modules).
> - **Les solutions** (`acier/assemblages/propositions.py`, neuf — aucune formule : il CHERCHE, le moteur JUGE) :
>   chaque candidat est calculé par `moteur.compute` ; une proposition est donc, par construction, un assemblage que
>   le moteur déclare vérifié, et son taux est celui du calcul complet. Graines = les combinaisons du
>   prédimensionnement du moteur sur tout le catalogue des boulons (pinces de détail, resserrées si la hauteur
>   manque) ; retouches d'après ce que le calcul reproche (gorge de pleine résistance, pièce plus épaisse — une
>   cornière du CATALOGUE —, entraxe étiré, deuxième file) ; par diamètre, le moins de rangées qui tient le taux
>   cible, une file avant deux ; un plat d'âme plus court que 0,6·h (l'avis `hp_rec` du moteur) est allongé juste ce
>   qu'il faut, sinon une rangée de plus. Une proposition ne touche ni un effort, ni un profilé, ni un acier, ni un
>   niveau, ni le grugeage. **Sans solution**, l'écran nomme la vérification qui reste au-delà de 100 % dans le
>   meilleur candidat et dit quoi changer (« Changer le profilé de la poutre secondaire…, ou réduire le grugeage ») ;
>   quand c'est la géométrie de base qui n'est pas valide, il le dit (« à corriger d'abord »). Cas de la capture :
>   128 % non conforme → « 4×2 M16 · L150x90x10 », 89 %, en un clic. Mesuré : 6 à 52 calculs complets par recherche,
>   moins de 0,2 s hors navigateur.
> - **Note PDF** : l'option « Afficher les taux (%) dans la note de calcul » (Options, vaut pour toute la note).
>   Décochée, la note garde chaque effort, chaque résistance et chaque verdict (« OK » / « NON OK », VÉRIFIÉ / NON
>   VÉRIFIÉ), sans aucun pourcentage de résultat (`note_kit.masquer_taux`, `SANS_TAUX`) ; cochée ou absente, la note
>   est inchangée à l'octet.
> - **Preuves** : `tests/test_assemblages_predim.py` (chaque proposition recalculée hors de la recherche, données de
>   base gardées, 10 mutations), `tests/test_api_web_assemblages*.py` (l'écran des trois familles),
>   `tests/test_note_assemblages.py` § 9 (la note sans les taux, 16 notes), `tests/reference_refonte/assemblages.json`
>   (regel du 25/11/2026, sa raison écrite), `site/web/verifier_site.js` filtre « assemblages » (les trois formats).

**Cadre Données** — sections numérotées et repliables, dans l'ordre du travail :
1. *Assemblage* : Configuration (menu pleine largeur, les sept attaches), Repère, Mode (Vérification / Prédim.) ; en
   prédimensionnement, le taux cible, Ø min et max, les règles e₁ = k·d₀, p₁ = k·d₀, e₂ = k·d₀, et les champs pilotés
   par la proposition verrouillés (◆ de Streamlit).
2. *Poutres* : principale (profilé, nuance, dimensions si « Personnalisé »), secondaire, position (Δz, g<sub>h</sub>).
3. *Grugeage* : d<sub>c,sup</sub>, d<sub>c,inf</sub>, c, rayon, maintien au déversement.
4. *Plat d'âme* / *Cornières* / *Platine d'about* : la pièce, sa géométrie, sa soudure.
5. *Boulons* : boulon, classe, trou, catégorie, filetage, trou imposé (case + d₀), glissement (μ, k<sub>s</sub>,
   ELS/ELU), puis le groupe (rangées, files, entraxes, pinces). Doubles cornières : un groupe par aile boulonnée, une
   section *Soudures* quand une aile est soudée.
6. *Efforts ELU* : V<sub>Ed</sub>, N<sub>Ed</sub>, M<sub>Ed</sub> (H<sub>Ed</sub> pour les cornières ; nature de
   N<sub>Ed</sub>, ELU ou tying, pour la platine).
7. *Coefficients et modèle* : γ<sub>M</sub>, β<sub>Lf</sub>, intempéries, excentricité g<sub>A</sub> et k<sub>rot</sub>
   (cornières), acier personnalisé.
8. *Cartouche et affichage* : rédacteur, visserie, projet, date, niveau de cotation des dessins (simple / édition /
   toutes), note texte complète, « Charger » un exemple publié, « Rétablir les valeurs par défaut ».

Chaque champ porte le libellé COURT du site ; son aide (« i ») est le libellé long et l'aide de l'écran Streamlit
(`entrees.GROUPES`, source unique). Les conditions d'affichage sont celles de l'écran (`entrees.champ_visible`).

**Résultat** — le verdict (η de l'assemblage, la vérification gouvernante, « E<sub>d</sub> ≤ R<sub>d</sub> », motif si
la géométrie ou les pinces ne sont pas conformes), une ligne par pièce (Boulons, Plat / Cornières / Platine, Poutre
secondaire, Poutre principale, Soudure) avec sa pièce (le boulon, le profilé, la cornière ouvrent leur sélecteur), la
ligne Géométrie (Tableau 3.3), la Proposition du prédimensionnement (ouvre les solutions), puis les alertes du moteur.

**Fenêtres de calcul** — une par pièce : hypothèses (aciers, boulon, γ), tableau des vérifications (formule, E<sub>d</sub>,
R<sub>d</sub>, taux, nature EC/COMP/INT, référence), puis le détail « symbole = formule = valeurs = résultat » de
chaque vérification et la ligne η colorée ; la répartition élastique par boulon dans la fenêtre Boulons ; la matrice
aile A · aile B dans la fenêtre Cornières ; la fenêtre Géométrie (Tableau 3.3 et paramètres retenus) ; la fenêtre
Prédimensionnement (solutions, détail de la solution retenue, épaisseur nécessaire par vérification).

**Toile** — Élévation, Plan, Vue de droite (les dessins à l'échelle des `schemas` du moteur, au niveau de cotation
choisi, cotes des alertes en rouge), Prédim (toutes les combinaisons géométriquement possibles), Note (texte),
Méthode (le modèle, le périmètre, les natures), Validation (les exemples publiés et les calculs manuels rejoués).

**Sélecteurs** — boulons (tous, taux recalculé par le moteur), profilés (par famille, triés par hauteur), cornières
(EN 10056-1, ailes puis épaisseur), solutions du prédimensionnement : retenu ✓, optimal ★ (le plus petit qui tient ;
pour les solutions : la proposée par défaut). Choisir une solution = « Appliquer » de Streamlit
(`moteur.apply_solution`, retour en vérification).

**La note** — « Dans cette note » : chaque assemblage (repère, configuration, taux) ; Ajouter (même configuration,
défauts, premier repère libre « A2… » — `projet.repere_libre`), Copier (= 📋 Dupliquer : « A1 (copie) », insérée après
l'original, ouverte), Supprimer (jamais le dernier). Un assemblage neuf a les valeurs de « Créer » de la page projet
(`entrees.defaults()` mis en forme des widgets — un pied de poteau neuf s'ouvre donc sur le calcul à la main, comme
dans Streamlit ; ce n'est PAS la lecture d'un fichier vide, que `charger_json` lit comme un fichier d'avant le calcul
à la main). Le résumé de la note a le niveau du PIRE de ses assemblages — impossible, à compléter, non conforme (même sous
100 %), à vérifier —, le nomme, et garde le taux du plus chargé (24/12/2026 : `C.pire_niveau`, la règle de tous les modules,
docs/site/MODULES_SITE.md § 3 ; avant, un assemblage sans taux ou « à vérifier » laissait la note « Conforme 80 % »).
Changer de configuration repart des valeurs par défaut et garde le repère, le cartouche, la visserie et les
saisies qui gardent leur SENS (`assemblages.GARDEES` : profilés, grugeage, boulon et classe, efforts et nature de
N<sub>Ed</sub>, coefficients, prédimensionnement ; dans la famille poutre–poteau, le cas d'appui et le jeu latéral) —
jamais la géométrie de la pièce (la largeur d'un plat d'âme, 100 mm, donnerait à une platine d'about une pince e₂ de
5 mm). D'une famille à l'autre (poutre–poutre ↔ poutre–poteau), les PIÈCES ne suivent pas : ni la porteuse (une poutre
principale n'est pas un poteau), ni la poutre portée et son grugeage (`PORTEE`, `GRUGEAGE`) — la pièce neuve a la
géométrie par défaut de sa famille, dimensionnée pour la poutre par défaut de sa famille ; gardé, le HEA 300 grugé des
poutre–poutre sous le plat posé à z<sub>p</sub> = 40 mm des poutre–poteau donnait deux alertes « Impossible » à
l'ouverture (t<sub>f</sub> + r = 41 mm). Rien que le cartouche ne suit vers ou depuis le pied de poteau
(N<sub>Ed</sub> y est une compression positive, une traction ailleurs).

**Vérifications d'information** (pied de poteau : béton d'ancrage EN 1992-4 quand le périmètre est l'EN 1993-1-8
seule ; niveau 2, pression maximale ; au calcul à la main, tiges et appui) : comme dans Streamlit
(`synthese.info`), elles ne comptent ni dans le taux de leur pièce ni dans le verdict ; leur ligne est grise et dit
« information », leur ligne de fenêtre dit « information, hors verdict », et la phrase d'information de l'écran
Streamlit (`ecran_resultats.information`, `manuel/ecran.information` — copies nommées, test 2) suit le verdict.

## 4. Inventaire de l'écran Streamlit poutre–poutre et couverture

| Écran Streamlit | Site |
|---|---|
| 67 / 84 / 64 clés d'entrée (plat d'âme / cornières / platine), carte par objet + replis « Paramètres avancés » et « Cartouche » | toutes, dans les sections 1 à 8 (la géométrie, qui ne se saisit que sur le dessin dans Streamlit, est dans les sections) |
| aides « ? » (`AIDES`) | aide « i » = libellé long + aide de `entrees.GROUPES` |
| mode Vérification / Prédimensionnement, champs ◆ pilotés | segment Mode, champs verrouillés, aide |
| dessin interactif : clic sur une pièce → ses paramètres, glisser la poutre (g<sub>h</sub>, Δz) | **non** : dessins fixes (besoin commun « dessin cliquable ») ; tous les paramètres sont dans les sections |
| niveau de cotation (vue simple / édition / complète) | « Cotes » (section 8) : Simple · Édition · Toutes |
| bandeau : statut, η max, gouvernante, géométrie / pinces non conformes, taux par élément | verdict + une ligne par pièce |
| alertes, alerte sélectionnée → cotes en rouge, champs en cause modifiables sur place, « Localiser » | alertes listées ; TOUTES les cotes en cause en rouge sur les dessins ; les champs se modifient dans les sections |
| Tableau 3.3 : valeur, min, max, ✓ / ✗ | fenêtre Géométrie : valeur, min, max, verdict du moteur ; le « taux » d'une pince (limite / valeur) est une PROJECTION pour la jauge et la couleur, que Streamlit ne montre pas |
| onglet Vérifications : tables par élément (E<sub>d</sub>, R<sub>d</sub>, η, réf., nature), matrice aile A/B, légende, répartition par boulon, périmètre, formules, Tableau 3.3, paramètres retenus | fenêtres de calcul (une par pièce + Géométrie), vue Méthode (périmètre, natures, références) |
| onglet Prédim : 9 solutions « Appliquer », détail de la retenue, épaisseurs, toutes les combinaisons « Appliquer » | sélecteur des solutions (toutes les combinaisons ; un clic = Appliquer), vue Prédim, fenêtre Prédimensionnement |
| onglet Note : texte essentiel / complet, export .txt ; note PDF 2 pages ; rapport détaillé 3 pages (cornières) | texte essentiel / complet (à copier) ; **pas** de fichier .txt (besoin commun « télécharger un texte ») ; PDF hors périmètre |
| onglet Benchmark : statut, source, tables, « Charger ces données », sans exemple, calculs manuels | vue Validation ; « Charger » dans la section Cartouche |
| onglet Méthode | vue Méthode |
| barre : 🔄 réinitialiser, 💾 / 📂 (projet ou assemblage seul), 📄 PDF | « Rétablir les valeurs par défaut » ; .stab / Ouvrir du site (la note entière) ; PDF hors périmètre |
| page projet : liste (repère, type, pastille, η, gouvernante, description), Nouvel assemblage (catalogue), ⋯ : repère, 📋 Dupliquer, 🧬 Variante, ↑ ↓ ordre du rapport, 🔒 verrou, 🗑️ supprimer avec confirmation ; infos du projet ; rapport PDF du projet | liste « Dans cette note », Ajouter + menu Configuration, Copier (= Dupliquer = Variante, ouverte), Supprimer ; **pas** d'ordre ↑ ↓ ni de verrou (besoins communs) ; infos du projet = en-tête de la note du site ; rapport PDF hors périmètre |

Différences voulues (meilleures que Streamlit, écrites ici) :
- un profilé (ou une cornière, un acier) passé en « Personnalisé » part des dimensions de la pièce quittée — Streamlit
  les laisse vides et suspend la vérification (le site sait aussi suspendre : « À compléter », test 3) ;
- les saisies que Streamlit ramène EN SILENCE à une valeur fausse sont **refusées** avec un message (section 6).

## 5. Défauts trouvés dans l'écran Streamlit (reproduits par le calcul, refusés à la saisie)

1. **Non conservatif** : un coefficient partiel nul est accepté (`number_input` sans minimum). γ<sub>M2</sub> = 0 rend
   les résistances des boulons, des pressions diamétrales et des cordons infinies : leurs taux tombent à 0 % et le
   plat d'âme par défaut est déclaré **« ASSEMBLAGE VÉRIFIÉ » à 60 %** (au lieu de 74 %) ; la platine d'about reste
   « vérifiée » avec ses boulons à 0 %. γ<sub>M0</sub> = 0 fait échouer le calcul (OverflowError, « Données
   incomplètes »). Le site refuse un γ ≤ 0.
2. **Non conservatif** : V<sub>Ed</sub> vide est pris égal à 0 sans message (plat d'âme : « vérifié » à 60 % au lieu de
   74 %, la gorge minimale gouverne). Le site exige une valeur.
3. Un nombre de rangées non entier est arrondi en silence (n₁ = 2,4 → 2 rangées : 135 % au lieu du taux de 3
   rangées) ; n₁ = 0 devient 1. Le site exige un entier ≥ 1.
4. Une dimension négative est acceptée : η = 10⁹ % (t<sub>p</sub> = −10, a = −5, p₁ = −60) ou « Données incomplètes :
   ValueError: math domain error » (h<sub>p</sub> < 0). Le site refuse une dimension négative.
5. En mode prédimensionnement, l'élévation et la vue de droite cotent la gorge SAISIE (« a 5 ») et non la gorge
   PROPOSÉE que la vérification emploie (a = 4 mm, ligne Soudure). Défaut des `schemas` du moteur, reproduit (le site
   montre les dessins du moteur) ; la ligne Soudure du résultat dit la bonne gorge.
6. La liste du projet (`projet_ui.resume`) calcule sans les dimensions provisoires : un assemblage dont le profilé
   « Personnalisé » n'a pas de dimensions y est « non vérifié · η = 100 000 000 000 % » quand son écran dit « Données
   incomplètes ». La liste du site dit « à compléter ».
7. Un taux estimé du prédimensionnement peut être indéterminé (NaN, combinaison dégénérée) : Streamlit l'écrit « — » ;
   le site le montre rouge (999 %, « indéterminé »), et ne s'arrête plus (le site levait ValueError sur ce cas avant
   le test 5).

## 6. La preuve : `tests/test_api_web_assemblages.py`

1. Registre : MODULE, PAGE, les sept configurations dans l'ordre du registre, chacune calcule.
2. Copies nommées : `valeur_widget` = `carte.valeur_widget` (7 configurations × chaque champ × 20 saisies),
   assemblage neuf = `projet_ui.creer`, dimensions provisoires, `NON_REVERIFIES`, paramètres retenus et détail du
   prédimensionnement (≈ 95 résultats, `_parametres_retenus` et `onglet_predim` rejoués avec un faux `st`), phrase
   d'information du pied de poteau (12 résultats).
3. Parité fichier → moteur, **392 jeux** (défauts, exemples publiés, `tests/ref_*.json`, tirages au hasard :
   profilés du catalogue ou personnalisés, dimensions vides, textes « 12,5 », options inconnues, V vide,
   prédimensionnement) : chemin de l'écran Streamlit et chemin du site donnent la même empreinte **au bit près**
   (repr des flottants : chaque vérification E<sub>d</sub>, R<sub>d</sub>, η, active, vérifiée ; alertes ; pinces ;
   statut). Les jeux couvrent vérifié, non vérifié, à compléter, erreur et prédimensionnement.
4. L'écran Streamlit LUI-MÊME (AppTest, application réelle) : 12 jeux par attache poutre–poutre chargés dans son état
   comme le fait « Ouvrir » ; son résultat (`_fpl_R`, `_asm_R`, `_pab_R`) a l'empreinte de celui du site ; une saisie
   au clavier (V<sub>Ed</sub> = 210) aussi.
5. Ce que le site affiche = le moteur : verdict, lignes par pièce, ligne gouvernante, E<sub>d</sub>/R<sub>d</sub> de
   chaque vérification dans sa fenêtre, alertes, dessins (SVG identiques au caractère près), note texte, méthode,
   validation, prédim ; chaque vérification a son détail et sa ligne η ; matrice des cornières ; répartition par boulon.
6. Saisie : valeurs acceptées comme le widget ; 12 refus (dont les défauts 1 à 4) avec l'assemblage intact ; le défaut
   lui-même contrôlé dans le moteur ; « Personnalisé », trou imposé, exemple publié, réinitialisation, menu
   Configuration.
7. La note : ajouter, copier, supprimer, ouvrir, résumé, notes abîmées.
8. Sélecteurs : boulons (taux recalculés, ✓, ★), profilés (tri), solutions (= `apply_solution`), cornières.
9. Échappement.
10. Mutations : abîmer `valeur_widget` (virgule, option inconnue), les dimensions provisoires, un refus, ou V<sub>Ed</sub>
    de 10⁻⁷ fait rougir le comparateur.
11. Pureté : le module se charge et calcule les sept configurations dans un sous-processus où streamlit, pandas,
    reportlab, matplotlib, scipy, PIL, fitz sont refusés ; rien d'autre que la bibliothèque standard et numpy.

Résultats du 07/11/2026 : `tests/test_api_web_assemblages.py` 142 contrôles, 0 échec ; contrat commun 17 / 17 ;
contrôle navigateur (`site/web/verifier_site.js … module:assemblages`) 19 / 19 ; parcours des sept configurations
dans Chromium (chaque section ouverte, chaque vue, chaque fenêtre de calcul, chaque sélecteur, le prédimensionnement ;
PC 1440 × 900 pour les sept, tablette 1024 × 1366 pour les six attaches poutre–poutre et poutre–poteau) : aucun nom
coupé, aucun débordement, aucune erreur JavaScript.

```bash
python3.12 tests/test_api_web_modules.py assemblages     # le contrat commun
python3.12 tests/test_api_web_assemblages.py             # ce fichier (≈ 40 s ; TIRAGES=…, CAS_ECRAN=… pour en faire plus)
python3.12 tests/test_api_web_assemblages_poteau.py      # la famille poutre–poteau (§7, ≈ 15 s)
python3.12 tests/test_api_web_assemblages_pied.py        # le pied de poteau (§8, ≈ 5 min ; CONTRAT_SEPT=1 : le contrat sur les sept)
```

## 7. La famille poutre–poteau (construite et vérifiée en entier)

`api_web/assemblages_poteau.py` décrit les trois attaches sur poteau — plat d'âme soudé (`plat_ame_poteau`), doubles
cornières (`doubles_cornieres_poteau`), platine d'about partielle (`platine_about_poteau`) — avec leurs moteurs
(`acier/assemblages/poutre_poteau/<config>/`), au même niveau que la famille poutre–poutre.

**Cadre Données** — 9 sections (10 pour les cornières en partie soudées) :
1. *Assemblage* : Configuration, Repère, Mode, **Appui** (segments « Sur l'aile / Dans l'âme » : le cas d'appui
   commande toute la mécanique ; « Aile du poteau / Âme du poteau » ne tenait pas dans son segment au format tablette —
   mesuré, la colonne débordait) ; cornières : fixation des ailes A (poteau) et B (poutre portée) ; prédimensionnement.
2. *Poteau porteur* : profilé, nuance, dimensions si « Personnalisé ».
3. *Poutre portée* : profilé, nuance, dimensions ; *Position* : g<sub>h</sub> (plat, cornières), et dans l'âme la
   recoupe des semelles r<sub>c</sub> et le jeu latéral j (`entrees.champ_visible`).
4. *Grugeage* (replié, « non grugée » : un poteau n'oblige pas à gruger).
5. *Plat d'âme* / *Cornières* / *Platine d'about* et sa soudure.
6. *Boulons* : boulon, classe, trou, catégorie, trou imposé, glissement, puis le groupe (plat : rangées, files,
   entraxes, pinces ; cornières : groupe P sur le poteau, groupe S sur l'âme portée ; platine : 2 files, p<sub>3</sub>,
   avec la règle de dégagement de l'écrou). Cornières soudées : section *Soudures*.
7. *Efforts ELU* (et la nature de N<sub>Ed</sub>, ELU ou tying, dès qu'il y a traction). 8. *Coefficients et modèle*.
9. *Cartouche et affichage*.

Chaque champ que l'écran Streamlit montre est dans le cadre, et seulement lui — contrôlé sur l'aile, l'âme, le
prédimensionnement, le tying et les pièces personnalisées.

**Résultat** — verdict, une ligne par pièce (Boulons, la pièce, Poutre portée, **Poteau porteur** avec son profilé
et le cas d'appui — « HEB 300 · âme » —, Soudure), Géométrie, Proposition. Plat d'âme sur l'aile : pas de ligne
Poteau porteur (aucune vérification locale de l'aile n'est demandée par les guides) ; la vue Méthode dit pourquoi.

**Fenêtres de calcul** — une par pièce ; les hypothèses nomment les aciers « poteau » et « poutre portée »
(`Config.noms_aciers`) ; répartition élastique par boulon (plat, cornières) ; matrice aile A / aile B des cornières
avec la légende de l'écran poteau (« Aile A sur le poteau ») ; Géométrie : Tableau 3.3 avec la règle de l'écran de
chaque attache (`Config.regle_33` : « p₂ et p₃ ≥ 2,4·d₀ » pour les cornières, « p₃ (p₂ du tableau) » pour la platine)
et les paramètres retenus (cas d'appui, M<sub>col</sub> apporté au poteau en information, largeurs libres, recoupe
minimale, variante b0/b1/b2, tronçons en T de la platine et de l'aile du poteau…).

**Toile** — Élévation et Vue en plan (les deux dessins de l'écran Streamlit), plus la **Coupe A-A** (celle de la
note de calcul), aux trois niveaux de cotation, cotes des alertes en rouge ; Prédim (colonnes de l'écran : variante,
h<sub>p</sub>, η boulons, η p. diam. âme ; cornières : h<sub>c</sub>, cornière, η S et P ; platine : η boulons, η âme
portée, η poteau = max(pression diamétrale ; cisaillement local) dans l'âme — `colonnes` peut dépendre du résultat) ;
Note ; Méthode (limites de `methode.limites(ame)`, la source unique de l'écran, et le « sans objet » de l'aile,
`Config.sans_objet`) ; Validation (décimales de l'onglet Benchmark de chaque attache, `Config.decimales_bench` ; les
nombres arrondis comme `acier.formats.F`, `fr_js` : 31,25 s'écrit « 31,3 » comme dans Streamlit, pas « 31,2 »).

**Sélecteurs** — « Poteau · profilé » (HEA, HEB, HEM… par famille, triés par hauteur, taux recalculé), « Poutre
portée · profilé », boulon, cornière, solutions du prédimensionnement (= `apply_solution`, le cas d'appui est gardé).

**Copies nommées** (test : `tests/test_api_web_assemblages_poteau.py`, faux `st` sur 48 à 62 résultats par attache,
aile et âme) : `PERIMETRE_AILE_PA/DC`, `_parametres_pa/dc/pb`, `detail_predim_pa/dc/pb`, `REGLE_PA/DC/PB`,
`LEGENDE_AILES` ; le repli Périmètre de l'écran (non revérifiés et sans objet) est comparé à la vue Méthode, la
légende du Tableau 3.3 à la fenêtre Géométrie, les tableaux de répartition par boulon à ceux de l'onglet
Vérifications, chaque cellule des colonnes du prédimensionnement à celle de l'écran, chaque référence et valeur du
Benchmark à la vue Validation.

**Ce que l'aiguillage a reçu pour cette famille** (crochets sans effet sur les autres configurations) : `noms_aciers`,
`sans_objet`, `regle_33`, `decimales_bench`, `colonnes` en fonction du résultat ; `GARDEES` garde le cas d'appui, le
jeu latéral et la nature de N<sub>Ed</sub> ; d'une famille à l'autre les pièces ne suivent pas (§3) ; les mots
français des formules (« aucun bord libre », « paroi », « pince »…) ne sont plus pris pour des symboles indicés
(`_STOP`) — défaut du site, visible dans les fenêtres de toutes les familles.

**Défauts de l'écran Streamlit, propres à cette famille ou retrouvés sur elle** (reproduits par le calcul) :
- les défauts 1 à 4 du §5 (γ = 0, V<sub>Ed</sub> vide, rangées non entières, dimensions négatives) sont dans les trois
  moteurs poutre–poteau (contrôlé : n₁ = 2,4 → 2 rangées, γ<sub>M2</sub> = 0 → boulons à 0 %, V vide → 0) ; le site
  les refuse à la saisie, recoupe et jeu latéral négatifs compris ;
- un acier « Personnalisé » sans f<sub>y</sub> (fichier, ou champ vidé) vaut f<sub>y</sub> = 0 dans le moteur :
  « non vérifié » à η = 1 000 000 000 % au lieu de « données incomplètes » (`carte.dimensions_vides` ne surveille que
  les dimensions). Reproduit sur le site (même verdict ; les hypothèses de la fenêtre ne nomment pas un acier à
  f<sub>y</sub> = 0). Non conservatif ? Non : le verdict est « non vérifié » — mais le message trompe sur la cause.

**Preuve** — `tests/test_api_web_assemblages_poteau.py` (≈ 15 s, 138 contrôles) : les trois configurations et leur
cadre Données ; les copies nommées ; la parité fichier → moteur au bit près (218 jeux : défauts aile et âme, tying,
prédimensionnement, cornières soudées, exemples publiés, `tests/ref_fpc.json`, `ref_dcc.json`, `ref_pac.json`,
tirages) ; l'écran Streamlit LUI-MÊME (AppTest, `fpc_`, `dcc_`, `pac_` : 10 jeux chacun dont 7 dans l'âme, et la
bascule « Âme du poteau » au clavier) ; ce que le site affiche = le moteur (verdict, lignes, gouvernante, cas d'appui,
E<sub>d</sub>/R<sub>d</sub> et ligne η de chaque vérification dans sa fenêtre, alertes, trois dessins au caractère
près, note, limites, hypothèses) ; la saisie et ses refus ; le changement de configuration ; les sélecteurs ;
l'échappement ; cinq mutations qui rougissent (une ligne de paramètre retirée, une référence abîmée, V × 1,0000001,
le « sans objet » de l'aile oublié, η poteau sans le cisaillement local).

Contrôle navigateur (07/11/2026, copie `/tmp/site_assemblages`, port 8801) : `verifier_site.js module:assemblages`
19 / 19 ; parcours des trois attaches sur PC 1440 × 900 et tablette 1024 × 1366 — chaque section ouverte, chaque vue,
chaque fenêtre, chaque sélecteur, le prédimensionnement, puis le cas « dans l'âme » (sections, plan, coupe A-A,
fenêtres Poteau porteur et Géométrie) : rien de coupé, aucun débordement, aucune erreur JavaScript.

**Non couvert** (comme pour la famille poutre–poutre) : le dessin interactif (cliquer une pièce, glisser la poutre),
le panneau « Cotes », l'export .txt, la note PDF.

## 8. Le pied de poteau (construit et vérifié en entier)

`api_web/assemblages_pied.py` décrit la platine de pied de poteau sur béton (`platine_beton`), avec ses DEUX moteurs —
le calcul « platine à la main » (`manuel/moteur`, l'écran neuf de Streamlit) et la vérification complète EN 1993-1-8
+ EN 1992-4 (`moteur`) — que `calcul.compute` choisit selon le mode. Chaque mode a sa synthèse, son texte, sa méthode,
ses dessins, son périmètre et sa validation : la configuration porte une VARIANTE (`MANUEL`), que `assemblages.pour(cfg,
R)` retient pour un résultat du calcul manuel.

**Cadre Données — calcul manuel** (9 sections) : 1. *Assemblage* : Configuration (« Pied de poteau · Platine sur béton »),
Repère, Mode (segments « Manuel / Complet » — « Calcul manuel / Vérif. complète » de l'écran ne tenait pas à 1024 px),
l'état de la bascule (« Vérification complète : disponible / indisponible — raison », `manuel/ecran.etat_bascule`),
Critère (Élastique / Plastique), Appui (Bande c / Toute la platine). 2. *Platine* : b<sub>p</sub>, l<sub>p</sub>,
t<sub>p</sub>, nuance, gorge a (« ne sert qu'au bras de levier »). 3. *Boulons* : boulon, classe, ancrage, h<sub>ef</sub>,
d<sub>h</sub>, la table des boulons (n°, x, y, retirer), « Ajouter un boulon » (au bord bas, à droite du dernier, comme
`_ajouter_boulon`), « Poser une grille » (files, rangées, entraxes ; remplace les boulons, comme `_poser_grille`).
4. *Éléments soudés* : une carte par élément (type aux noms courts de l'écran, profilé, x, y, rotation 0/90°, dimensions
d'une section sans catalogue), ajouter, retirer. 5. *Raidisseurs* : une carte par raidisseur (x, y, sens, L, t, h).
6. *Béton et massif* (béton, massif, mortier). 7. *Efforts ELU* et le point d'application (x<sub>N</sub>, y<sub>N</sub>).
8. *Coefficients* (et acier personnalisé). 9. *Cartouche et affichage* (visserie par défaut de l'écran du pied : « 1
rondelle + 1 écrou + 1 contre-écrou »).

**Cadre Données — vérification complète** (8 sections) : Assemblage (Mode, Périmètre « EC3 seul / EC3 + EC2-4 »),
Poteau (forme I / tube, profilé, dimensions, nuance, rigidité L<sub>c</sub> et contreventement), Platine, Tiges
d'ancrage (grille n<sub>x</sub> × n<sub>y</sub>, w<sub>x</sub>, w<sub>y</sub>, tige, classe, ancrage, h<sub>ef</sub>,
d<sub>h</sub>, valeurs de l'ETA), Béton et massif (fissuré), Efforts, Coefficients (γ<sub>Mc</sub>), Cartouche. Dans les
deux modes, chaque champ que l'écran Streamlit montre (`entrees.champ_visible`) est dans le cadre, et seulement lui ; la
géométrie qui ne se saisit que sur le dessin dans Streamlit (platine, massif, mortier, grille, ancrage, gorge) est dans
les sections. La clé `ancr` s'appelle « Boulon » au calcul manuel, « Tige » en vérification complète (`LIBELLE_MODE`).

**La bascule de mode** = `ecran_saisie.changer_mode` : la disposition est reprise (`manuel/conversion` : la grille et le
profilé deviennent des boulons et un élément ; vers la vérification complète seulement si la disposition est régulière
— un seul profilé en I ou RHS à l'axe, non tourné, sans raidisseur, boulons en grille centrée). Sinon la saisie est
refusée avec la raison de l'écran (« Vérification complète impossible : un seul élément soudé est admis. ») et la note
reste intacte.

**Résultat** : verdict (la vérification gouvernante, E<sub>d</sub> ≤ R<sub>d</sub>, le critère qui gouverne
l'épaisseur — le bandeau de Streamlit), une ligne par pièce (`synthese.ELEMENTS` du mode), les lignes d'information en
gris (tiges et appui au calcul manuel ; béton d'ancrage hors périmètre en vérification complète), puis, SOUS la ligne
Platine, les quatre critères de l'épaisseur requise (t / t<sub>p</sub> : tronçon en T du boulon, section au nu, bande
comprimée, pression diamétrale ; ou console, appui, flexion composée, tronçon en T) — les pastilles du bandeau de
l'écran ; chacun ouvre la fenêtre Platine. La ligne Tiges ouvre le sélecteur des diamètres, la ligne Poteau celui des
profilés. La phrase d'information de l'écran suit le verdict.

**Fenêtres de calcul** : Platine (EN TÊTE le calcul à la main : l'épaisseur requise et ses quatre critères, puis côté
comprimé / côté tendu et la comparaison de Navier — `bloc_platine` — ou, au calcul manuel, boulon par boulon, face par
face, la bande comprimée et les trous — `detail_main`), Tiges (l'effort de chaque tige ; en complet, les rangées en
tronçon en T), Pied (le domaine résistant par direction, niveaux 1 et 2), Ancrages (EN 1992-4), Béton, Poteau, Soudure,
Trous, Appui, et Géométrie (Tableau 3.3 avec la légende de l'écran du pied, paramètres retenus du mode).

**Toile** : Plan, Coupe A-A, Coupe B-B (les dessins des `schemas` du mode, à l'échelle), Domaine (vérification
complète), Efforts (calcul manuel : `onglet_efforts`) ou Répartition (complet : `onglet_repartition`), Note, Méthode
(périmètre « non revérifiés » / « non vérifiés ici », natures EC · EC + INT · INT avec le sens de l'écran), Validation
(complet : VAL-A, VAL-B, fiches BM1 et BM2 à compléter, vérifications sans exemple, validation croisée du 31/10/2026 ;
manuel : VAL-M1 à VAL-M4). Les six cas se rechargent depuis la section Cartouche (« Exemples et cas de validation »,
chacun dans son mode, comme `_charger` des deux onglets Benchmark).

**Ce que l'aiguillage a reçu pour cette famille** (crochets de `Config`, sans effet sur les autres configurations) :
`visserie_defaut`, `exemples`, `etat` et `actions` (la grille à poser, un état d'écran gardé dans la note), `sur_saisie`
(la bascule), `aides` (les « ? » de la carte Streamlit du mode), `hypotheses`, `normes`, `blocs_tete`, `lignes_resultat`
(sous la ligne d'un groupe), `complement_verdict`, `legende_33`, `natures`, `titre_non_verifies`, `validation`,
`nom_menu` ; le genre `("lib", clé, libellé)` des sections (un libellé propre au mode). Corrigés au passage, pour toutes
les configurations : un taux au-delà de 999 % — infini ou indéterminé compris (aucune épaisseur ne suffit) — s'affiche
« 999 % » rouge, comme le « > 999 % » de Streamlit (`acier.formats.pct`), au lieu d'arrêter l'écran (OverflowError) ou
d'écrire « 100 000 000 000 % » (`assemblages.taux`) ; la formule d'une vérification est coupée au premier « ; »
HORS parenthèses (« t<sub>p</sub> ≥ max(t<sub>T</sub> ; t<sub>S</sub> ; …) » était tronqué) ; « HEA 300 », « au nu »
ne sont plus pris pour des symboles indicés ; « Cotes : Simple · Édition · Toutes » (« Vue simple », « Complète » rognés à
1024 px) ; une valeur longue des paramètres retenus, un nom de vérification long, une formule sans espace se replient
au lieu d'élargir la fenêtre.

**Copies nommées** (`tests/test_api_web_assemblages_pied.py`, faux `st` sur 17 à 45 résultats) : `AFFICHAGE`,
`AFF_TYPES`, `DIMS_ELEM`, `AIDES_CO` / `AIDES_MA` (entrée par entrée), `NON_REVERIFIES`, `NON_VERIFIES`, sens des
natures, `CRITERES_NOMS`, `LIBELLE_MODE`, légendes du plan, `NOTE_GORGE_MA`, `LEGENDE_33`, `etat_bascule`,
`ajouter_boulon`, `poser_grille`, `platine_complet`, `platine_manuel`, `detail_main`, `parametres_complet`,
`parametres_manuel`, `repartition`, `efforts_manuel`, `note_information`, les cas de `exemples`, la bascule, chaque
cellule des deux onglets Benchmark. Les aides qui renvoient au dessin interactif (« hef et dh se règlent sur la coupe
A-A ») sont dites autrement sur le site (`AIDES_SITE`), qui les saisit dans le cadre Données.

**Défauts de l'écran Streamlit** (reproduits par le calcul, refusés à la saisie sur le site) :
- une dimension de raidisseur négative est ramenée à 0 EN SILENCE (`elements.normaliser_raid`) ; une dimension
  d'élément négative est gardée telle quelle (géométrie absurde) : le site refuse une dimension négative dans les tables ;
- N<sub>Ed</sub> (et tout effort) vide vaut 0 sans message (calcul manuel par défaut : η 79 % → 138 %, la compression
  aidait) ; un coefficient γ<sub>M0</sub> ou γ<sub>M2</sub> nul est remplacé EN SILENCE par sa valeur par défaut (1,00 ;
  1,25 : même résultat que le défaut, mesuré dans les deux modes) : le site exige une valeur, et un γ strictement positif
  (comme pour les autres familles) ;
- (défaut du SITE, corrigé) l'épaisseur requise infinie (tige M12, ou crosse, en vérification complète) arrêtait l'écran
  du site (OverflowError) : elle s'affiche « 999 % » rouge.

**Preuve** — `tests/test_api_web_assemblages_pied.py` (≈ 5 min, 82 contrôles ; `CONTRAT_SEPT=1` ajoute le contrat
commun rejoué avec une note neuve de chacune des sept configurations et du pied en vérification complète) : cadre
Données = `champ_visible` (9 cas) ; copies nommées ; parité fichier → moteur au bit près (49 jeux : défauts des deux
modes, fichier sans mode, les six cas, tirages — boulons libres et en grille, éléments de chaque type, raidisseurs,
rotations, critère, appui, point d'application, tube, ETA, périmètre, profilé vide) ; l'écran Streamlit LUI-MÊME
(AppTest `ppb_`, 16 jeux des deux modes) ; ce que le site affiche = le moteur (lignes, information grise, quatre
critères, E<sub>d</sub>/R<sub>d</sub> et détail dans chaque fenêtre, alertes, plan, coupes et domaine au caractère près,
note, méthode, vues) ; la saisie (tables, refus, grille, bascule acceptée et refusée, exemples, réinitialisation,
visserie) ; sélecteurs ; échappement ; quatre mutations qui rougissent.

Contrôle navigateur (07/11/2026, copie `/tmp/site_assemblages`, port 8801) : `verifier_site.js module:assemblages` au
vert ; parcours du pied (`scratchpad/asm_pied/parcours_pied.js`) sur PC 1440 × 900 et tablette 1024 × 1366 : calcul
manuel (sections, vues, fenêtres, sélecteur), ajouter / retirer un boulon, grille 3 × 2, raidisseur, second élément
(tube), bascule refusée puis acceptée, vérification complète (fenêtres, sélecteurs), périmètre complet, ETA, tube,
VAL-M2 rechargé — rien de coupé, aucun débordement, aucune erreur JavaScript ; au téléphone, le cadre Données (l'établi
n'y montre pas encore le résultat). Parcours des sept configurations (PC et tablette) : au vert.

**Non couvert** : le dessin interactif (glisser un boulon, un élément, un raidisseur ; fenêtres d'objet sur le dessin)
et le panneau « Cotes » — tout se saisit dans les sections ; « Localiser » une alerte (toutes les cotes en cause sont en
rouge) ; l'export .txt et la note PDF ; les figures de la validation croisée (le rapport est nommé).

## 9. Relecture indépendante du 07/11/2026

Une relecture (contrôle des chiffres affichés, couverture, écran, robustesse) a trouvé et corrigé :

1. **Non conservatif — une note RELUE n'était pas contrôlée** : la saisie refusait V<sub>Ed</sub> vide, γ ≤ 0,
   n₁ = 2,4 ou une épaisseur négative, mais une note .stab (ou l'état du navigateur) qui les portait était calculée
   comme Streamlit : V<sub>Ed</sub> vide relu → « Conforme » à 60 % (74 % avec l'effort). Désormais
   (`assemblages.saisies_refusees`, la règle même de la saisie, `_lire_saisie`) : la valeur reste dans son champ, le
   résultat dit « À corriger » avec un message par champ, aucun taux ; la liste de la note dit « à compléter ». Aucune
   valeur par défaut, d'exemple publié ni de cas de référence n'est refusée (contrôlé).
2. **Robustesse — rangées et tiges sans borne** : n₁ = 10⁹ (saisi, ou relu d'une note) épuisait la mémoire (le moteur
   pose un boulon par case : 14 Go, processus tué). Bornes `COMPTES_MAXI` (50 rangées, 20 × 20 tiges en vérification
   complète), grille à poser du calcul à la main 20 × 20, tables de 400 lignes au plus (`LIGNES_MAXI`). Hors bornes, le
   moteur n'est JAMAIS appelé (`assemblages.moteur`, `trop_grand` : résultat, sélecteurs, solutions) ; la saisie est
   refusée avec la borne, la note relue dit « Calcul impossible : … 50 au plus ».
3. **Affichage — la tolérance du moteur** : le moteur déclare vérifiée une vérification à η ≤ 1 + 10⁻⁹ (l'écran
   Streamlit écrit « 100,0 % · VÉRIFIÉ ») ; le site écrivait « 101 % » rouge, « Non conforme », à côté de « E<sub>d</sub> ≤
   R<sub>d</sub> ». De même une pince conforme pour le moteur (p₁ = 48,4 mm pour 2,2·d₀ = 48,400000000000006 mm) donnait
   une ligne Géométrie « 101 % » rouge. Un taux que le moteur déclare vérifié s'affiche désormais au plus 100 %
   (`eta_vu`, `taux_c`, `eta_R`) ; au-delà de sa tolérance, rien ne change.
4. **Couverture — onglet Benchmark** : la colonne de contrôle des calculs manuels des doubles cornières s'appelle
   « Excel » (un classeur recalculé), pas « Contrôle » ; la légende de chaque écran (`LEGENDE_MANUEL`,
   `LEGENDE_MANUEL_DC`, copies relues dans le source par le test), l'adresse du document source (écrite, jamais
   chargée) et « ces tableaux sont recalculés à chaque ouverture » sont repris.
5. **Formules** : « F,Ed » du moteur s'écrit F<sub>Ed</sub> ; un exposant n'empêche plus l'indice (« √(Fz² + Fx²) » →
   √(F<sub>z</sub>² + F<sub>x</sub>²)).
6. **Couverture — doubles cornières aux deux ailes soudées** : le site cachait la section Boulons, que l'écran
   Streamlit garde (`entrees.champ_visible`) et que le moteur lit encore : un trou « Surdimensionné » sans d₀ y bloque
   le verdict (alerte `d0_manq`, « NON VÉRIFIÉ ») sans qu'on puisse le corriger. La section reste, repliée, « sans
   objet (ailes soudées) », avec une aide. Le test compare désormais le cadre Données des trois attaches poutre–poutre
   aux champs de l'écran (11 variantes), comme celui de la famille poutre–poteau.
7. **Mise en forme** : l'en-tête « Valeur » des paramètres retenus est aligné sur ses valeurs ; le verdict ne met en
   minuscule que la première lettre du nom de la vérification (« ailes B – gorge minimale », et non « ailes b », « groupe
   s ») ; le pied des sélecteurs écrit « A<sub>s</sub> mm² » sans l'espace de la pastille (« A ₛ mm² »).

Chiffres : 39 cas (les sept configurations, courants, extrêmes — η > 999 %, ∞ —, pile à la limite de part et d'autre
de 100 % et à 95 %, prédimensionnement, personnalisé, à compléter, tying, âme du poteau, deux modes du pied) passés par
`api_web.routeur.traiter` : verdict, taux de chaque pièce, E<sub>d</sub> / R<sub>d</sub> / η de chaque vérification
dans sa fenêtre et note texte = ce qu'affiche l'écran Streamlit (son chemin de saisie, `synthese.ed_rd`,
`acier.formats.pct`), à l'arrondi d'affichage près. Seul écart : les trois cas « pile au-dessus » (η = 1 + 10⁻¹⁰),
corrigés (point 3). Tests : `tests/test_api_web_assemblages.py` partie 12 (19 contrôles, dont trois mutations) —
160 contrôles en tout ; poutre–poteau 138 ; pied de poteau 90 (`CONTRAT_SEPT=1`) ; contrat commun 17 / 17 ; contrôle
navigateur `verifier_site.js module:assemblages` 23 / 23 et parcours de relecture (`scratchpad/rv_parcours.js`,
`rv_parcours2.js` : poutre–poutre sur PC, tablette et téléphone, note « à corriger », n₁ = 10⁹, texte piégé,
cornières soudées, colonne « Excel », pile à la limite) au vert, captures regardées.

## 10. Lot du 25/11/2026 : en-tête des vues, saisie condensée, prédimensionnement, vues en plan, formules

Demande du propriétaire : une application simple à encoder, des dessins et des formules justes, un prédimensionnement
qui garde les données de base.

1. **En-tête des vues** (`assemblages.entete_vue`, `etabli_compact.entete`) : le titre de la vue et le nom de
   l'attache, puis UNE ligne par pièce avec son acier — « Principale HEA 400 · S355 », « Secondaire HEA 300 · S355 »
   (« Poteau … », « Poutre … » dans la famille poutre–poteau, avec « · sur l'aile » ou « · dans l'âme ») —, et les
   efforts non nuls dans la bande de droite. Pied de poteau : sa ligne de poteau et sa ligne de platine
   (`assemblages_pied.entete_pied`). Une configuration qui a mieux à dire le dit (`Config.entete`).
2. **Saisie condensée** (`assemblages.champs` : éléments `("profil", titre, clé du profilé, clé de l'acier)` et
   `("duo", clé, clé)`) : le profilé et son acier sur UNE ligne (`ligne_profil`, CSS `.row2.asm-profil`), les cotes
   deux par ligne. Les sections sont les mêmes, les champs aussi : rien n'a été retiré.
3. **Prédimensionnement** : le mode dit ce qu'il garde (« Vos efforts, vos profilés, leur acier, leurs niveaux et le
   grugeage sont gardés : seuls … sont proposés ») ; la ligne « Proposition » et la fenêtre des solutions le rappellent.
   Preuve : `tests/test_assemblages_predim.py` (six attaches, 238 solutions recopiées par le moteur et par l'écran).
4. **Vues en plan** (les six `schemas.plan`, rendu réaliste seulement — la parité avec le HTML ne change pas) : la
   SEMELLE supérieure vue de dessus (classes `sfp` la porteuse, `sfs` la portée ; teinte légère, contour continu), les
   âmes et la pièce d'attache coupées au niveau des boulons par-dessus, les boulons DE PROFIL (tête, écrou, rondelles :
   `_boulon_travers`). La semelle de la portée commence après le grugeage supérieur. Le PLAN DE PRINCIPE de la note
   (`options_fabrication`) garde son champ : la semelle de la porteuse y est rompue, pour que la planche tienne à la
   même échelle normalisée qu'avant.
5. **Formules** : treize corrections après relecture indépendante des six attaches —
   `docs/assemblages/ECARTS_ET_CORRECTIONS.md` §7 (ce qui a changé, l'effet mesuré, le test ; et ce qui reste à
   décider). La gorge par défaut des plats d'âme passe de 5 à 6 mm (pleine résistance du plat de 10 mm).

---

## Lot de clôture du 27/11/2026

Nouveau module partagé `acier/assemblages/sci.py` : les règles du SCI P358 reprises par le lot (groupe de boulons, platine courte, âme porteuse, `Σleff` en chaînage, âme du poteau en chaînage, plat long, section ABCD, poinçonnement, cordons) et `poser_statut`, qui écrit le verdict à trois états — VÉRIFIÉ, À VÉRIFIER (raisons), NON VÉRIFIÉ. `R.a_verifier` (raisons d'un assemblage vérifié) et `R.justifier` (la liste) sont lus par l'écran, la note PDF et les propositions. Liste des corrections : `ECARTS_ET_CORRECTIONS.md` §8.

## Lot du 10/12/2026 : notes de calcul en A3 (doubles cornières, plat d'âme)

Décisions du bureau (10/12/2026), prises sur le modèle de ses notes manuelles :

- **Papier** : A3 paysage, charte du site conservée (colonne grise à gauche, deux colonnes encadrées à droite,
  regroupées par élément : boulons, pièce d'attache, poutre portée, poutre porteuse, soudure).
- **Chaque vérification** : un titre numéroté et sa référence, le taux et OK / NON OK à droite du titre, puis trois
  colonnes — formule, valeurs remplacées, résultat avec son unité. La pression diamétrale a son petit tableau des
  deux directions. Aucune formule n'est retirée faute de place : la note continue sur une page de plus.
- **Limites** : tableau « Limite | calcul | N/mm² », écrit « fy/γM0 = 355/1,00 » puis « 355,0 » (le 12/12/2026, il
  quitte la colonne grise : c'est le chapitre 1 de la deuxième colonne — voir le lot suivant).
- **Taux** : une décimale dans tout le document A3 (titres, bandeau, récapitulatif de la note et du document), par la
  règle de l'écran du site, qui ne quitte pas la bande de couleur (un taux de 100,02 % s'écrit 100,1 % NON OK). La
  note A4 garde ses taux entiers.
- **Note sans taux** : aucun pourcentage nulle part, seuils compris (« HEd > 0,1·VEd »).
- **Ligne « Sans objet dans ce cas »** : retirée.
- **Un document ne mélange pas les formats** : il est en A3 de bout en bout (garde, récapitulatif, calcul, plan de
  principe) s'il ne contient que des types convertis ; dès qu'il contient une platine d'about, des éclisses ou un pied
  de poteau, toute sa note reste l'ancienne A4, identique à l'octet (le 12/12/2026, les huit types sont en A3 : il
  n'y a plus de document A4).
- **Une source** : les valeurs remplacées sont écrites côté moteur (`developpement.py` de chaque type) et imprimées
  telles quelles ; la note ne les recompose pas. Les quelques intermédiaires que `R` ne garde pas (Φ, ρ, Av,net, …)
  sont des copies nommées dans `developpement_briques.py`, tenues par le test : la ligne suivante redonne le `Rd` du
  moteur.
- **Même note partout** : le site, le rapport de projet Streamlit et le bouton « Note PDF » d'un assemblage seul
  appellent le même générateur.
- **Dessins** : les vignettes de la colonne grise ne portent que le nom des profilés (6 pt au moins) ; les cotes sont
  sur le plan de principe ; une cote nulle n'est pas dessinée ; aucun texte ne se chevauche (le 12/12/2026, les vues
  de la colonne grise sont de nouveau COTÉES et prennent toute la colonne — lot suivant).

*Où elles s'appliquent* : `acier/assemblages/note_a3*.py`, `acier/assemblages/developpement*.py`, le `note_a3.py` et
le `developpement.py` des quatre variantes converties, `api_web/note_assemblages.py`, `acier/rapport_projet.py`, les
`interface.py` des quatre variantes. Preuves : `tests/test_note_a3.py` (chaque ligne écrite par le moteur est
imprimée, papier, taux, document mixte, parité site / Streamlit, non-chevauchement) et
`tests/test_note_a3_substitutions.py` (chaque valeur remplacée réévaluée hors moteur redonne le résultat imprimé).

Reste à convertir : les platines d'about (poutre–poutre et poutre–poteau), les éclisses, le pied de poteau.

## Lot du 12/12/2026 : les notes acier au gabarit A3 partagé ; les huit types d'assemblages en A3

Décisions du propriétaire (12/12/2026, quatre messages dictés), pour TOUTES les notes du module acier — les
assemblages (les huit types), les cornières, le choix de profilé, les soudures (le flambement n'a pas encore de
note) :

1. **La disposition.** Trois colonnes. À GAUCHE, la colonne grise est celle du DESSIN : les vues du type, aussi grandes
   que la colonne le permet, COTÉES (texte imprimé à 7 pt, jamais sous 6 ; aucun texte qui en chevauche un autre),
   puis les hypothèses courtes s'il reste de la place. « 1 Limites » quitte la colonne grise : c'est le CHAPITRE 1, en
   tête de la deuxième colonne (« fy/γM0 = 355/1,00 | 355,0 ») ; « 2 Pinces et entraxes » (EN 1993-1-8 Tab. 3.3, une
   vérification avec son verdict) le suit ; les vérifications sont numérotées ensuite. On regarde à gauche, on vérifie
   à droite. Le reste du style du 10/12/2026 ne bouge pas : A3 paysage pour tout le document ; titre numéroté,
   référence, taux à une décimale, OK / NON OK ; ligne « où / quoi » ; formule | valeurs remplacées | résultat et
   unité ; tableau des deux directions ; aucune formule retirée faute de place ; récapitulatif ; « sans taux » sans
   aucun pourcentage ; pas de ligne « Sans objet ».
2. **La colonne grise n'est que sur la PAGE 1.** Une page de suite a trois colonnes de calcul sur toute la largeur — la
   même règle dans toutes les notes (« il faut une cohérence entre les notes »).
3. **Une page de calcul quand c'est possible, deux au plus** (« pour les assemblages métalliques, une page c'est bien,
   si c'est possible ») : cela se gagne par la place et par la sobriété du texte, jamais en retirant une formule, une
   valeur remplacée ou une vérification. Réponse du propriétaire : « 2 » — le texte garde la taille du kit (on ne le
   réduit pas pour gagner une page) ; une troisième page seulement si deux ne suffisent pas ; aucune page de calcul ne
   porte que quelques lignes (la fin du récapitulatif et la conclusion seules) : la mise en page se resserre, les
   espaces seulement.
4. **Le plan de production a toujours sa propre page**, après les pages de calcul, sans aucun calcul dessus (« il y a
   évidemment une deuxième page avec le plan de production. Il ne faut pas tout contracter en un. »). Réponse du
   propriétaire : « laisse plan de principe » — la page garde son titre, « PLAN DE PRINCIPE », pour les huit types.
5. **Pas de blabla, pas de ton « IA ».** Aucune phrase d'introduction ou de conclusion qui ne dit rien, aucune
   répétition d'une même information, aucun adjectif décoratif ; titres et lignes « où / quoi » courts et techniques ;
   la conclusion est le verdict et les réserves ouvertes, rien d'autre.
6. **Un kit PARTAGÉ, une source** : le gabarit vit dans `acier/note_a3/`, pas dans `acier/assemblages` ; son mode
   d'emploi pour le lot suivant (cornières, choix de profilé, soudures) : `docs/acier/NOTES_A3.md`.
7. **Les huit types d'assemblages en A3** : le site, le rapport de projet de Streamlit et le bouton « Note PDF » de
   chaque type appellent le même générateur.

*Où elles s'appliquent* : `acier/note_a3/` (le kit) ; `acier/assemblages/note_a3.py` (le document), `note_a3_textes.py`
(la page), `note_a3_verdict.py` (le taux, la dimensionnante, la conclusion), `note_a3_mots.py` (le vocabulaire, les
hypothèses), `note_a3_plan.py` (les dessins et le plan) ; `acier/assemblages/taux_assemblage.py` (le taux d'un
assemblage, une source pour l'écran et la note) ; le `developpement*.py` et le `note_a3.py` de chacun des huit types ;
`api_web/note_assemblages.py`, `acier/rapport_projet.py`, les `interface.py` des sept écrans Streamlit.

*Preuves* : `tests/test_note_a3.py` (§ 1 la règle du document, § 2 chaque ligne écrite par le moteur imprimée telle
quelle, § 3 le document entier et la parité site / Streamlit page à page, § 7 la colonne grise du dessin, § 8 les
pages, § 9 les réponses du 12/12 — chacun avec ses dispositions cassées exprès qui rougissent) ;
`tests/test_note_a3_substitutions.py` (l'évaluateur indépendant : 21 220 valeurs remplacées prouvées sur les neuf
variantes, mutations comprises) ; `tests/test_note_a3_relecture.py` (les douze constats de la relecture du 13/12/2026,
chacun avec sa mutation) ; aucun taux ne change (`tests/test_reference_refonte.py assemblages` ; taux identiques au
bit à b58c506) ; harnais `--module assemblages` (le morceau note_pdf).

### 1. Le gabarit : le dessin prend la colonne grise, les limites sont le chapitre 1

Décision du propriétaire (12/12/2026) : « le dessin est trop petit parce que tu as mis les limites en 1 ». Pour TOUTES
les notes du module acier :

- **La colonne grise est celle du DESSIN** : les vues du type (élévation, vue en plan), aussi grandes que la colonne le
  permet, de nouveau COTÉES (les cotations principales de l'écran ; texte imprimé à 7 pt, jamais sous 6 ; aucun texte
  qui en chevauche un autre), puis les hypothèses s'il reste de la place (sinon elles passent dans les colonnes de
  calcul). On regarde à gauche, on vérifie à droite. La vue de droite (ou la coupe) reste au plan de principe.
- **« 1 Limites »** est le chapitre 1, en tête de la deuxième colonne, sous la même forme ; **« 2 Pinces et entraxes »**
  (EN 1993-1-8 Tab. 3.3, une vérification avec son verdict) le suivant ; les vérifications sont numérotées ensuite, le
  récapitulatif ferme la liste (il donne aux pinces leur numéro).
- Le reste du style du 10/12 ne bouge pas.

**Un kit, une source** : `acier/note_a3/` (la feuille, la description d'une page, la mise en page, la colonne du
dessin, la composition, le contrat du développement, le taux, la note sans taux, le cartouche, le document — son
`__init__.py` porte le MODE D'EMPLOI d'un module client). Il ne dépend d'aucun module client ; les assemblages en sont
le premier client (`acier/assemblages/note_a3*.py`), les cornières, le choix de profilé et les soudures suivront. Le
moteur des substitutions (`Sub`) a quitté le fichier des doubles cornières pour `acier/substitution.py` (les écrans des
cornières, des soudures, du garde-corps, des éclisses et des fondations de grues s'en servent aussi : leurs empreintes
de calcul changent, leurs calculs non). L'évaluateur indépendant des valeurs remplacées est un outil de test partagé :
`tests/note_a3_evaluateur.py`.

*Où elles s'appliquent* : `acier/note_a3/`, `acier/substitution.py`, `acier/assemblages/note_a3*.py`. Preuves :
`tests/test_note_a3.py` § 7 (la colonne grise est le dessin, coté, ≥ 6 pt ; les limites et les pinces sont des
chapitres des colonnes de calcul ; le kit n'importe aucun client ; pas de copie ; quatre dispositions cassées exprès
rougissent) et `tests/test_note_a3_substitutions.py` (inchangé dans ses comptes : 13 176 valeurs remplacées prouvées).

### 2. Les pages : la colonne grise en page 1, le plan de production sur sa page, des textes sobres

Décisions du propriétaire (12/12/2026, deuxième et troisième messages), pour TOUTES les notes du module acier :

- **La colonne grise n'est que sur la page 1.** Une page de suite a trois colonnes de calcul sur toute la largeur.
- **Une page de calcul quand c'est possible, deux au plus** (« pour les assemblages métalliques, une page c'est bien,
  si c'est possible »). Cela se gagne par la place et par la sobriété, jamais en retirant une formule, une valeur
  remplacée ou une vérification : interligne des lignes de calcul 9,4 pt (celui des notes du bureau) ; le
  récapitulatif continue dans la colonne suivante au lieu de laisser un blanc ; deux pièces aux mêmes limites (même
  nuance, même classe d'épaisseur) ne les impriment qu'une fois ; la conclusion suit le récapitulatif, sur la
  dernière page de calcul.
- **Le plan de production (le plan de principe) a toujours sa propre page**, après le calcul, sans aucun calcul
  dessus : « il y a évidemment une deuxième page avec le plan de production. Il ne faut pas tout contracter en un. »
  Le partage « suite du calcul + plan » sur une même page n'existe plus.
- **Pas de blabla** : une information à un seul endroit. Les lignes « où / quoi » ne répètent plus la désignation des
  pièces (profil, nuance, dimensions : dans le bandeau, les limites et les formules) ni les références (sur la ligne du
  titre) ; le récapitulatif de la note ne répétait plus le taux maximal ni la dimensionnante (dans le bandeau) — la
  relecture du 13/12/2026 a rétabli sa dernière ligne, « Taux maximal … — dimensionnant : … », le style validé du
  10/12/2026 et celui des notes du bureau ; le
  sommaire de la garde d'un document A3 ne donne que le titre et la page de chaque note (la description, le taux et
  l'état sont au récapitulatif du document).

Les cas par défaut des quatre types convertis tiennent sur deux pages de calcul ; aucun ne tient sur une : après la
page 1, il leur reste de 0,5 colonne (plat d'âme sur poteau, 11 vérifications) à 2,5 colonnes (doubles cornières,
22 vérifications) — le chapitre des limites, les pressions diamétrales et leur tableau des deux directions, le
récapitulatif. Les cas les plus lourds en prenaient trois ; depuis le 13/12/2026 (mise en page resserrée à 0,2),
BM2 des doubles cornières (26 vérifications) et BM1' des doubles cornières sur poteau (27) en prennent deux, BM3 des
doubles cornières trois.

*Où elles s'appliquent* : `acier/note_a3/` (mise en page, composition, document), `acier/assemblages/note_a3*.py`, les
`developpement.py` des quatre variantes (lignes « où / quoi »), `acier/rapport_projet.py` et
`api_web/note_assemblages.py` (le sommaire de la garde en A3). Preuves : `tests/test_note_a3.py` § 8 (aucun fond gris
après la page 1, lu dans le PDF ; pages de suite en pleine largeur ; le plan sur sa page, sans calcul ; récapitulatif
puis conclusion sur la dernière page de calcul ; pages de calcul des cas par défaut figées ; trois dispositions
cassées exprès rougissent).

### 3. Les platines d'about au gabarit A3

Les deux platines d'about (poutre–poutre et poutre–poteau) ont leur note A3 au gabarit des notes acier ; le document
ne la lit pas encore (`acier/assemblages/note_a3.TYPES` est inchangé : un document qui contient une platine reste
l'ancienne A4, identique à l'octet).

- **Valeurs remplacées écrites côté moteur** : `poutre_poutre/platine_about/developpement.py` est la brique de la
  famille (les vérifications communes, l'élément porteur en paramètre : `Porteur`) ; `poutre_poteau/
  platine_about_poteau/developpement.py` donne le poteau (pression diamétrale sans pince verticale, poinçonnement de
  l'aile ou de l'âme, longueurs cisaillées `et = 5d`, `eb = min(p3/2 ; 5d)`) et ajoute l'aile du poteau en flexion,
  l'âme en traction transversale et l'âme fléchie hors de son plan en chaînage. Une grandeur déjà écrite plus haut
  (Fv,Rd, Fb,P,Rd, Ft,Ed, Ft,Rd, ℓw, hT, AT, la pince e du Tableau 3.3) est reprise comme un terme, pas réécrite.
- **Copies nommées** (ce que `R` ne garde pas, avec la formule du moteur, tenues par la ligne qui les emploie) : les
  seuils 0,8·Fv,Rd et 1,36·p3 ; les quatre mécanismes de Σleff de la platine (cercles et non-cercles, rangées en
  groupe et isolées) ; e1A, e1A', p1A du plafond du chaînage ; Mpl,1 et Mpl,2 ; ΣFt,Rd et Ft,Rd,u (poutre–poutre) ;
  fvw,u (poutre–poutre) ; Mpl,2 de l'aile du poteau ; η1, β1, γ1 et Mpl de l'âme du poteau en chaînage.
- **Sans formule à remplacer** : la gorge minimale (un critère) ; un tronçon en T sans bras de levier (`m ≤ 0`, les
  boulons sur le cordon ou le congé — le moteur borne m et n à 10⁻⁶ mm) écrit Σleff, Mpl, FT,1 et FT,2 par leur
  valeur ; l'âme du poteau dont la parenthèse de FRd,u est négative (le moteur la borne à 0) est dite par une phrase.
- **Pages** : platine poutre–poutre par défaut, deux pages de calcul ; platine sur poteau par défaut (huit
  vérifications), une ; les exemples les plus lourds, deux ; le plan de principe sur sa page, son cartouche celui du
  kit (« A3 paysage »).
- **Correction trouvée en chemin** (commit séparé) : le poinçonnement de la platine d'about sur poteau prenait γM2n
  à l'ELU ; il prend γM2 (EN 1993-1-8 Tableau 3.4), comme la platine poutre–poutre (`ECARTS_ET_CORRECTIONS.md` § 9).

*Où elles s'appliquent* : les `developpement.py` et `note_a3.py` des deux platines, le `_cartouche` de leurs plans de
principe (`note.py` : le cartouche du kit, la note A4 identique à l'octet). Preuves :
`tests/test_note_a3_substitutions.py` (six variantes ; 1 962 et 2 137 valeurs remplacées prouvées pour les platines,
cas par défaut, exemples publiés, cas gelés `ref_platine_about.json` et `ref_pac.json`, vingt cas de couverture —
une rangée, deux rangées, chaînage, glissement sous traction, la pression diamétrale qui décide, les trois modes du
tronçon en T et sa méthode 1, bras nuls, platine qui sort de la poutre porteuse, âme du poteau sans résistance) et
`tests/test_note_a3.py` (les platines y sont des types PRÉPARÉS : leur générateur est appelé directement, et chaque
garantie des §§ 2, 7 et 8 vaut pour elles).

### 4. Le joint par éclisses et le pied de poteau au gabarit A3

Le joint par éclisses et le pied de poteau — ses deux modes, la vérification complète et le calcul manuel de la
platine — ont leur note A3 au gabarit des notes acier ; le document ne la lit pas encore (`acier/assemblages/
note_a3.TYPES` est inchangé).

- **Joint par éclisses** (`poutre_poutre/eclisses/developpement.py`) : le moteur écrit déjà ses lignes (`verifs.py`,
  `R.subs`, la combinaison qui gouverne chaque vérification) ; le développement les porte au contrat du gabarit —
  termes à quatre chiffres, γM2 des sections nettes nommé γM2,net quand il diffère, l'interaction d'une pression
  diamétrale d'âme écrite en résistance équivalente (Fb,Rd = Fv,Ed/√[…]), celle d'une vérification sans unité en
  « Σ », Nt,Rd = min(Npl,Rd ; Nu,Rd[ ; Nnet,Rd]) — et ne réécrit pas une ligne identique à celle du cisaillement des
  boulons de la même semelle ou du groupe d'âme (une ligne de texte en donne les valeurs). Les combinaisons font un
  chapitre de données, après les pinces, quand il y en a plusieurs.
- **Pied de poteau, vérification complète** (`pied_poteau/platine_beton/developpement.py`, les tiges et le béton
  d'ancrage EN 1992-4 : `developpement_tiges.py`) et **calcul manuel** (`manuel/developpement.py`) : limites de la
  platine, du poteau, des tiges (0,9·fub/γM2, αb·fub/γM2, fuk/γMs,N, fbd d'une crosse, τRk/γMc de l'ETA), des cordons,
  du béton (fcd, fjd = βj·fcd·k) et du mortier (fg,min, tg,max) ; niveau 1 de la Table 6.7 écrit par branche (tiges à
  leur résistance, une paroi, deux parois) ; tronçon en T de la rangée qui gouverne, ses longueurs tige par tige et la
  charnière droite 0,5·b ; cône, arrachement ou adhérence, bord, pry-out et leurs facteurs ψ ; cordons au point retenu.
  Écrits par leur VALEUR, avec ce qui les produit : la répartition élastique (efforts des tiges, pmax, mEd du débord,
  effort de la paroi comprimée), l'aire efficace, le domaine exact du niveau 2, les épaisseurs requises du balayage
  (∞ : une phrase), la distance m d'une tige à son appui. Le béton d'ancrage hors du périmètre EN 1993-1-8 est titré
  « information, hors verdict ».
- **Copies nommées**, listées en tête des fichiers et tenues par la ligne qui les emploie : la part des tiges du
  niveau 1 (ΣFt, zt, λ) ; les Σleff tige par tige ; le point et les aires des cordons ; Wpl du poteau ; le bras de levier
  du cisaillement d'une tige (ds, Wel, MRk,s, l) ; eN,x et eN,y ; les distances c2 du bord retenu, α et β ; le cône du
  groupe entier du pry-out ; fctd de la crosse ; au calcul manuel, la largeur de plaque de la face, ΣT·m d'une section.
- **Le gabarit** : `Type.vues` (le pied : vue en plan et coupe A-A dans la colonne du dessin), `Type.donnees` (un
  chapitre de données), `Type.titre_groupe` ; un sollicitant infini n'a pas de division à écrire (`developpement.fin`)
  ni de nombre à remplacer (`tests/note_a3_evaluateur.py`) ; sans les taux, « au-delà de 100 % » s'écrit « au-delà de
  la résistance » (`sans_taux.masquer`). Les cartouches des plans des deux types passent par le kit (« A3 paysage »).
- **Pages** : le pied par défaut (calcul manuel), une page de calcul ; la vérification complète, deux ; le joint par
  éclisses (dix-huit vérifications, deux combinaisons), deux ; un joint à semelles différentes, service vérifié (39
  vérifications), trois. Le plan de principe sur sa page.
- **Défauts trouvés en chemin** : un terme négatif élevé à une puissance s'imprimait « −244,2² » (`acier/substitution`,
  commit séparé c770ac5). Les étiquettes chiffrées de la vue en plan du pied se couvraient, déjà à l'écran et dans la
  note A4 (b58c506) : « T = 25 kN » de deux boulons voisins (VAL-M2), les quatre « T = 166 kN » de BM2 (le cadre de
  l'une masquait le « kN » de l'autre) et « C = 1015 kN » sous deux tiges ; à l'écran, l'étiquette des efforts sur les
  « T = » des tiges du haut (VAL-M1, VAL-M2, une rangée tendue serrée) ; « m = 61 » au bord des rondelles (VAL-M2).
  Les deux vues en plan posent désormais leurs étiquettes au premier emplacement libre (`schemas._place`, partagé ;
  un cran = la hauteur du cadre et un jeu) et l'étiquette des efforts monte d'un cran quand elle couvrirait une
  étiquette (`schemas.poser_efforts`) ; une étiquette qui ne gêne rien ne bouge pas (les cas par défaut sont
  inchangés à l'écran et dans la note A4).

*Où elles s'appliquent* : les `developpement*.py` et `note_a3.py` des deux types, `acier/assemblages/note_a3.py` et
`note_a3_textes.py` (les trois champs du `Type`), `pied_poteau/platine_beton/schemas.py` et `manuel/schemas.py` (les
étiquettes C, T, m et celle des efforts ; preuve : `tests/test_pied_poteau_etiquettes.py`, qui mesure le CADRE de
chaque étiquette chiffrée contre les autres et contre les rondelles, à l'écran, dans la note A4 et sur la vue que la
note A3 imprime, avec deux mutations). Preuves des notes :
`tests/test_note_a3_substitutions.py` (neuf variantes ; éclisses 1 591, pied complet 1 990, calcul manuel 380 valeurs
remplacées prouvées sur le cas par défaut, les bancs — le cas du bureau HEA 280, `VAL-A` —, les cas de la référence
gelée du site et 26 cas de couverture nommés par `CHEMINS`) et `tests/test_note_a3.py` (types PRÉPARÉS).

### 5. Les huit types en A3, branchés au site et à Streamlit

`acier/assemblages/note_a3.TYPES` porte les HUIT types : tout document d'assemblages sort en A3 paysage — la note du
site (`api_web/note_assemblages.py`), le rapport de projet de Streamlit (`acier/rapport_projet.py`) et le bouton
« 📄 PDF » de chacun des sept écrans Streamlit (`note_a3.note_seule` ; le joint par éclisses n'a pas d'écran
Streamlit), qui appellent le même générateur (`<type>/note_a3.py`). L'aide du bouton et l'onglet « Note » disent
l'A3 (`note_a3.AIDE_PDF`, une source). La construction du site ne rejoue plus qu'une note pour relever ce que la
note charge (`note_assemblages.etat_releve` : les huit types, le pied dans ses deux modes, tout en A3).

- **Aucune page de calcul réduite à quelques lignes** (le propriétaire, 12/12/2026) : quand la dernière page de calcul
  porte moins d'une demi-colonne, la mise en page se RESSERRE si cela retire la page — les espaces seulement (au-dessus
  des titres, sous leur filet, entre deux chapitres, autour des titres de groupe), jamais le texte, son interligne, ni
  l'écart d'un texte à son filet — et, depuis le 14/12/2026, juste de ce qu'il faut : le plus grand air de
  `mise_en_page.AIRS` (0,9 … 0,2, au dixième) qui retire encore la page ; avant, `mise_en_page.AIR_SERRE` d'un coup (0,2
  depuis le 13/12/2026, 0,4 avant) — `docs/acier/NOTES_A3.md`, « Lot du 14/12/2026 (NA7) ». Sinon le récapitulatif ne
  passe pas d'une page à la suivante (il commence sur la dernière page, entier). L'exemple BM4 de la platine sur poteau
  tient désormais sur une page de calcul (deux avant ; air 0,8 depuis NA7), l'exemple BM2 des doubles cornières sur deux
  (trois avant ; air 0,2) ; aucune autre note ne change.
- **Le texte garde sa taille** (le propriétaire : « 2 », plutôt qu'un texte plus petit) : celle du kit du 10/12/2026.
- **Le plan garde son titre**, « PLAN DE PRINCIPE », pour les huit types (le propriétaire : « laisse plan de
  principe ») : `PlanPrincipe.titre_page`.
- **Code mort** (gardé à cette étape, à retirer quand l'A3 aura été validée en ligne) : dans les huit `note.py` (les
  notes A4), `generer_note` et la mise en page A4 de la classe `Note` (`construire` et ses colonnes, ses blocs de
  formules, la page « efforts dans les boulons et formules » du joint par éclisses) — la note A3 n'en lit que le
  bandeau (et ses crochets : le taux et la dimensionnante de l'assemblage, ses alertes), `segments_hypotheses`, la
  phrase de la résistance du joint par éclisses et le `PlanPrincipe…` ; la branche A4 de `note_a3.generateur` / `en_a3`,
  de `rapport_projet.papier`, `lignes_sommaire`, `ligne_recap_sommaire` et `_page_erreur` (papier A4). Aucun fichier
  ne quitte le paquet de la note : les `note.py` y restent, importés par les `note_a3.py`.
- **Retiré le 29/12/2026** (migration vers le seul site, étape 5) : ce code mort est parti — `generer_note` et la mise
  en page A4 des neuf `note.py` (les huit types et le calcul manuel de la platine), la branche A4 de l'aiguillage et du
  rapport de projet. Chaque `note.py` ne garde que ce que la note A3 lit : la classe `Note` (le bandeau et ses
  crochets), `segments_hypotheses`, la phrase de la résistance du joint par éclisses, le `PlanPrincipe…`. Les
  contrôles qui lisaient la page A4 lisent la note A3, ou sont retirés avec leur raison :
  `docs/site/mesures/2026-12-29_notes_retirees_et_copies.md`.

### 6. Relecture du 13/12/2026 : ce qui a été corrigé

Une relecture indépendante (lecture seule, 190 notes et 750 cas : défauts, bancs, cas gelés, tirages à graine fixe,
cas limites) a trouvé trois constats majeurs et neuf mineurs ; aucun n'était une erreur de calcul (taux identiques au
bit à b58c506, sauf la correction 766b116 déjà faite). Chacun a son contrôle dans `tests/test_note_a3_relecture.py`,
qui rougit quand on lui remet le défaut.

1. **Un seul taux par assemblage.** Une pince non conforme du Tableau 3.3 portait le taux du récapitulatif du site à son
   rapport (107,1 % : p1 = 150 mm > 14·t), quand le bandeau de la note et le rapport de Streamlit écrivaient l'η max des
   seules vérifications (39,7 %) — préexistant à b58c506. La règle de l'écran est désormais la source unique
   (`acier/assemblages/taux_assemblage.py` : `eta_assemblage`, `pince_gouverne`, `alerte_gouverne`), que l'écran,
   le bandeau, la dernière ligne du récapitulatif de la note, le document du site et le rapport de Streamlit lisent
   (`note_a3.ligne_recap`) ; la dimensionnante est nommée de même (« Géométrie · S – p1 »).
2. **Deux formules des éclisses sans valeurs remplacées** : J = Σx² + Σy² s'écrit terme à terme (« 6 × 30² + 4 × 65² »,
   la note du bureau ; `verifs._ligne_J`), Wnet = Inet/(hp/2) avec Inet écrit (`verifs._lignes_inet`). L'écran du joint
   les montre aussi (la photo gelée des assemblages a été regelée : seules ces lignes changent).
3. **La conclusion est le verdict et les réserves ouvertes** (`acier/note_a3/conclusion.py`, commun à toutes les
   notes) : chaque alerte du moteur y est nommée — le bandeau en montrait trois et écrivait « + 3 autre(s) point(s)
   signalé(s) » que le PDF ne nommait nulle part (pied de poteau BM2 : fendage, rigidité Sj,ini) ; plus de « sous
   réserve des points signalés », plus d'hypothèse (« γM1 : ANB belge », « αcc ») ; la justification de l'articulation
   (arbitrage A1) reste au verdict. Le bandeau ne répète plus les alertes (« réserves en conclusion »).
4. La ligne « où / quoi » garde la casse d'un symbole (« mEd », « βN », « hp < 1,36·p3 » : `composer.majuscule`).
5. Le pied de poteau à la main sous un soulèvement n'étiquette plus une compression de « 0 kN » (elle couvrait le numéro
   d'une tige) et le numéro d'une tige est un obstacle pour l'étiquette C (`schemas.compression_etiquetee`, partagé
   avec l'écran). Les deux autres chevauchements relevés (une attache plus haute que la poutre) sont des géométries
   que le moteur refuse déjà (« Configuration impossible », NON VÉRIFIÉ) : non corrigés.
6. Le plan de principe n'imprime aucun texte de dessin sous 6 pt (`note_a3_plan.TEXTE_MIN_PT` : les numéros des
   tiges et « AN » du pied de poteau, 5,4 pt avant).
7. Les contraintes s'écrivent en N/mm², jamais en MPa (`acier/note_a3/developpement.unite`).
8. La ligne « Taux maximal … — dimensionnant : … » ferme de nouveau le récapitulatif.
9. Rien de répété : les hypothèses de l'A3 n'écrivent plus les γ des limites ni les valeurs du calcul
   (`note_a3_mots.segments_sobres`) ; l'interaction d'une vérification sans unité des éclisses est sa dernière ligne
   (« η = |VEd|/Veff,Rd », plus de « Σ/limite = 0,2434/1 ») et la limite fy/γM0 n'est plus réécrite ; la ligne « Cas 2
   sans objet » a disparu ; un renvoi se fait par numéro (« (§ 4) » : `developpement.renvoi`, `composer.renvoyer`) ; le
   signe moins partout ; jamais « −0 ».
10. Un vocabulaire : la poutre portée et la poutre porteuse (titres de groupe, limites, en-tête, lignes « où / quoi »,
    dessins, réserves : `note_a3_mots.vocabulaire`), le groupe « Platine d'about » ; le sommaire de la garde nomme le
    mode du pied de poteau. Reportée : la légende des couleurs de la garde d'un document A3 (la retirer touche
    `ndc_pdf/styles.py`, que lisent 86 suites de tous les modules) — faite en NA4 sans toucher ce fichier (§ 7).
11. Le kit n'importe plus le paquet du garde-corps : ses seuils de couleur sont une copie NOMMÉE de
    `acier/garde_corps/membres` (déplacer la source changerait l'empreinte de calcul de chaque module), liée par test.
12. La règle des parenthèses d'un terme négatif élevé à une puissance vit dans `acier/substitution.py` et dans
    `acier/soudures/formules.parentheses` (pour ses chaînes écrites à la main) : les deux écritures sont liées par test ;
    les fondre est pour le lot des soudures.

Effet sur les pages : aucun cas par défaut ne change de nombre de pages ; BM2 des doubles cornières et BM1' des
doubles cornières sur poteau passent à deux pages de calcul (mise en page resserrée à 0,2 au lieu de 0,4, les espaces
seulement) ; BM3 des doubles cornières reste à trois.

### 7. Retouches de clarté (NA4, 13/12/2026)

Vu par le chef de lot sur les pages de NA3 ; aucun taux ne change (au bit près contre ddb8d7a).

- **Aucune valeur nue** : chaque ligne qui imprime une valeur a sa formule et ses valeurs remplacées, sa source, la
  condition qui la donne ou le renvoi au chapitre qui la calcule — « h/tw,lim (P358, S355) = 48 » (« limite = 48 »),
  « VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1 » (« ρ » seul), « Lj = (n1 − 1)·p1 = (3 − 1) × 55 = 110 mm ≤ 15·d = 300 mm :
  βLf = 1 » (« βLf = 1 » seul), « Excentricité gA non reprise par le groupe P (ECCS n°126, MSB P5) : MP = 0 », « Un
  seul boulon : Ip = 0 », « Vpl,N,Rd = VRd,g (§ 9) », « Fs,Ed = FEd (§ 3) », « Fb,hor,Rd (plat) = 124,2 kN (§ 5) » ;
  formules écrites : Ecm, zt = wy/2, Aw = a·Σℓ, Iw,p = Iw,x + Iw,y (pied de poteau), Φ et χ, Iw,net (éclisses) ; une
  phrase pour les aires projetées du béton d'ancrage, Iw,x et Iw,y, m et ex ; « Domaine : Valide » retiré (le domaine
  reste écrit quand il n'est pas satisfait). Les grandeurs d'algorithme gardent leur phrase (NA3).
- **Un symbole, un nombre** : « J = n·x² + n·y² » et « d0·(n·y²) − n·d0³/12 » nommaient deux nombres d'un même n ; le
  moteur des éclisses écrit « J = Σx² + Σy² » et « d0·Σy² » (`verifs`, la clé `lit`), que l'écran (`formules`) et la
  note A3 impriment ; la photo gelée des assemblages est regelée (seules ces lignes et celles de χ changent).
- **La garde d'un document A3** n'a plus la légende des couleurs (son sommaire n'a pas de pastille ; constat 10 de NA3,
  reporté) : `acier/note_a3/document.garde`, par `rapport_projet.garde` (le site et Streamlit). `ndc_pdf/styles.py` ne
  change pas.
- **Pages** : aucune note ne gagne de page ; BM3 des doubles cornières passe de trois à deux pages de calcul.
- **Le récapitulatif du document** (relecture du lot, NA4 7/7 — « Lot du 13/12/2026 » de `docs/acier/NOTES_A3.md`) : son dessin est celui du kit
  (`acier/note_a3/recapitulatif.py`), commun avec le choix de profilé ; ses mots sont ceux des décisions : l'en-tête
  « TAUX » (et non plus « η MAX »), « dimensionnant : » (et non plus « dimensionnante : »).

*Preuves* : `tests/test_note_a3_relecture.py` § 13 (aucune valeur nue sur les défauts, les exemples publiés et les cas
gelés, exceptions nommées ; une mutation qui rend les lignes de NA3 rougit), `tests/test_api_web_eclisses.py` § 4 (un
symbole, un nombre, à l'écran et dans la note ; une mutation), `tests/test_note_a3.py` § 3 (la garde A3 sans légende,
le fichier commun inchangé ; une mutation), `tests/test_note_a3_substitutions.py` (les nouvelles formules évaluées).

## Lot du 19/12/2026 (lot DH, étape 4, P8) : l'Ed saisi nommé, les saisies telles que saisies

Décision du bureau du 19/12/2026 (R10). `acier/assemblages/ed_saisi.py` : chaque moteur déclare `ED_SAISIS` (clé de la
vérification → champ saisi, ou une fonction : l'effort de la combinaison des éclisses) et appelle `ES.nommer` ; une
vérification absente de la table est nommée saisie quand son Ed vaut un effort saisi de son unité (`ES.EFFORTS`).
`Verification.ed_saisi` (acier/resultats.py) le porte ; `ES.ed_rd` est l'écriture UNIQUE des lignes « Ed / Rd » de
l'écran et de la matrice (réexportée par chaque `synthese.py`). `ES.saisie` écrit une saisie relue (bandeaux,
cartouches, textes des vérifications, dessins) ; `ES.selon`, une grandeur calculée qui peut valoir la saisie ;
`ES.nombre`, un nombre calculé signé (une pince négative : « −25,0 », T2). La désignation d'une cornière (`R.corn_txt`,
une clé) s'écrit par `acier.profiles.designation.ecrite` au moment de l'écrire (K4.7) ; le sélecteur garde la clé et
écrit la désignation (`libelle`) ; le bloc « À corriger » écrit le nom de ses solutions de même (« 4×2 M16 ·
L150×90×10 », `assemblages_corriger._solution`) et son bouton « Appliquer » garde le nom de clé.

*Preuves* : `tests/test_saisies_relues.py` (départs des huit types, la cornière dans EFFORTS_SUBSTITUES, la règle des
substitutions et ses cas), `tests/test_api_web_assemblages*.py` (écran = `ecran_resultats`), `tests/test_eclisses_moteur.py`
§ 22 (Mj,Rd non défini), `tests/test_note_a3_substitutions.py`.

### La note sans les taux des interactions, les repères internes, γM1 (lot DH, étape 4, P8 — décision du bureau du 19/12/2026)

- **Les interactions** (K2.5, décision du bureau du 16/12/2026 « Somme sans sa valeur ») : la note sans les taux écrit
  la somme d'une interaction par sa formule et sa substitution, puis la relation du moteur à sa limite (« ≤ 1 ») ; la
  fin « Σ ≤ 1 : OK » ; au récapitulatif « Σ » et « 1 ». Une règle : `note_a3_textes.interaction_sans` (voir
  docs/acier/NOTES_A3.md, « La note sans les taux des INTERACTIONS des assemblages »).
- **« l'outil »** (K2.6) : un repère interne, dans les références (« bras de levier : hypothèse de l'outil »), les
  alertes (« sort du domaine de l'outil »), la légende des natures (« INT : interprétation de l'outil ») et les textes
  de méthode ; il devient « la méthode », le sens reste (« hypothèse de la méthode », « hyp. méthode » dans les
  références courtes). Les deux messages de l'écran qui nommaient « l'écran Streamlit » disent ce qui se passerait
  (« un arrondi en silence le changerait », « un calcul les prendrait en silence »). Les étiquettes de nature « EC +
  INT » restent : une légende. Garde : `tests/test_api_web_assemblages.py` lit chaque réponse des cas de référence avec
  les motifs du juge commun des notes (`tests/outils_notes/juge_sans_taux.regle`, importé) ; la mutation « hyp. de
  l'outil » remise dans les références courtes (`doubles_cornieres/notation._REMPLACEMENTS`) le fait rougir. La table des
  références courtes garde aussi l'ANCIENNE formule du moteur (« hypothèse de l'outil » → « hyp. méthode ») : un
  résultat calculé avant le changement (gelé : le corpus figé des notes) s'écrit comme un résultat d'aujourd'hui.
- **La parité avec le corrigé des doubles cornières** (lot DH, étape 4, P8) : le corrigé garde le vocabulaire de l'outil
  de référence ; la parité le lit avec des écarts NOMMÉS, et seulement eux — `parite.lu_par_le_site` : « l'outil » →
  « la méthode » (K2.6), le signe « − » de la valeur d'une pince (T2), et dans l'export texte la désignation écrite
  « L100×100×10 » (K4.7), comme l'écart de matériau (`parite.materiau_du_corrige`). Le dessin en notation du moteur de
  référence (`Options(notation={})`, la parité des dessins) écrit la cornière par sa clé, comme le dessin de référence ;
  la notation du site l'écrit par l'écrivain commun (`schemas.Feuille.designation`). Tests : test_assemblages_parite,
  _regression, _oracle, _schemas, _texte, _interface ; test_assemblages_parite vérifie que les écarts nommés ne
  changent que des chaînes, par ces mots.
- **γM1 (ANB)** : l'hypothèse des coefficients partiels du plat d'âme et du joint par éclisses écrit « γM1 = 1,10
  (ANB) », avec son « = » — le juge des notes sans les taux y reconnaît un coefficient nommé (1,10 valait un taux).
  Depuis le 24/12/2026, la valeur par défaut est 1,00, lue dans la table des barres (`acier/assemblages/gamma_m1.py`), et
  « (ANB) » ne suit que la valeur de l'annexe : une autre s'écrit « γM1 = 1,10 » (`ECARTS_ET_CORRECTIONS.md` § 11).
- **Le mot « taux » de l'interaction du béton d'ancrage** (pied de poteau, K2.2) : la ligne « où » du chapitre, commune
  aux deux notes, disait « βN : le cône ou l'arrachement ; βV : le bord ou le pry-out (taux de leurs chapitres) » —
  elle dit « (rapports Ed/Rd de leurs chapitres) » (`developpement_tiges.cv`) ; la note sans les taux n'écrit le mot
  nulle part (31 notes du corpus figé).

### Traitement de l'étape 4 (lot DH, 22/12/2026)

- **Une relation écrite dit celle du moteur** (constats de relecture « calcul » 1, 3, 4 et « écritures » 2 ; la règle
  dans docs/acier/NOTES_A3.md, « Traitement de l'étape 4 ») : `ES.ed_rd` écrit le Rd d'un Ed saisi avec les décimales
  qui disent la relation (« 468,01 kN · 468,02 kN », jamais « 468,0 ») ; la gauge p3 des doubles cornières écrit « < »
  quand le moteur dit que l'écrou chevauche le congé ; la pression sous la platine du pied de poteau (répartitions
  élastique et rigide, écrans Streamlit, message du calcul manuel) écrit la relation de ses nombres
  (`acier.ecriture.relation`) ; une résistance nulle sollicitée s'écrit « hors échelle » (`developpement_tiges.GRAND`
  est `developpement.HORS_ECHELLE`).
- **Le signe « − »** (T2) : les positions saisies des éléments et des tiges du calcul manuel du pied de poteau, dans la
  note (« HEA 200 (−60 ; 0) »), par `ES.saisie`.
- **Ce qui reste aux registres des notes** (corpus complet du 23/12/2026) : 14 entrées de
  `textes_dessins` (K1.4), trois cas, avec et sans les taux — « T = 25 kN » sur « m = 56 » au dessin des raidisseurs du pied de poteau
  (calcul manuel), « AN » caché au dessin de l'équilibre d'un pied tendu, « 8×Ø22 » caché dans la vue des doubles
  cornières à quatre rangées ; à l'étape 5 : la taille finale donnée aux vues avant le placement, une légende sous la vue
  pour une étiquette sans place. Les trois autres registres sont vides.

### Les boulons et leurs saisies (24/12/2026)

- **Trou imposé** : changer de boulon — au menu, dans la liste ou par une solution du prédimensionnement — garde l'écart
  de d₀ au trou normal (`assemblages.avec_boulon`, sur `trous.suivi`) ; la liste écrit le d₀ avec lequel elle calcule.
- **Une seule porte pour les saisies** (`_lire_saisie`, à la frappe comme à la relecture d'une note) : une valeur non
  finie, `d₀ ≤ d`, et μ, k<sub>s</sub>, k<sub>ser</sub>, k<sub>rot</sub> hors de ]0 ; 1] (`MAXI_UN`) sont refusés, le champ
  est nommé et l'attache relue est « À corriger ».
- Les règles de calcul et leur effet mesuré : `ECARTS_ET_CORRECTIONS.md` §10.

## Lot DH, étape 5 — les écritures de l'écran (décision du bureau du 23/12/2026)

- **Un effort saisi** s'écrit tel que tapé partout (« V_Ed 125 kN », « 125,125 ») : la bande des en-têtes écrivait « 125,0 » à côté du
  champ « 125 ». Chaque effort a SON unité : la ligne du prédimensionnement écrivait « V 350 · M 10 kN » (`resume_efforts`).
- **Les symboles** : la règle « deux à cinq lettres = un symbole » prenait des mots français (« assemblage l_ong », « r_ive ») et ne
  pouvait pas passer sur une phrase, qui gardait « Mj,Rd », « fjd » bruts. `commun.indices` la remplace : un jeu FERMÉ de symboles
  (`SYMBOLES`) et ceux que leur forme dit (une virgule d'indice, une capitale ou un chiffre dans l'indice, une base grecque) — 14 062
  symboles sans indice sur les écrans de référence, aucun ensuite. Elle sert à tout le site.
- **Une unité** : « kN·m » partout (les moteurs écrivent « kNm » ; l'écran le compose), « N/mm² » à la place de leur « MPa », les **milliers** groupés
  (« 11 144,5 N/mm² », « 22 300 mm² », « y = −200 mm » : `commun.milliers`, le signe « − » par `net`).
- **Une valeur reprise garde ses chiffres** : dans les éclisses, « M_g = 54,679 kN·m » a trois décimales parce que les lignes suivantes le
  reprennent ainsi (« 54,679 × 10³ × 42,5/68 438 ») : la règle des valeurs reprises, celle du bois et du béton jeune.
- **Une rangée** : k_1 s'écrit à trois décimales pour la platine et pour l'élément porteur (« 2,500 »).
- **Les menus écrivent la désignation** (« L90×90×10 »), leur valeur garde la clé (`libelle_option`) : le cliquet des désignations est à 0.
- « Domaine résistant (Mx, My) » devient « Domaine résistant, deux moments » : un titre se met en capitales, un symbole non.

Les termes d'une ligne de calcul ont leurs milliers séparés comme le résultat (« 0,04 × 1 000 × 200 = 8 000 mm² », `commun.terme_fx`). La règle, ses
écrivains et sa garde sont communs à tout le site : `docs/site/MODULES_SITE.md` § 4 bis, `docs/TESTS.md`.
