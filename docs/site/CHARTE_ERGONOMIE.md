# Charte d'ergonomie de l'établi — ce que la révision des dalles a décidé, pour tous les modules

*Ouverte le 13/11/2026, à la demande du propriétaire : « tu peux noter tous les changements d'ergonomie visuelle qu'on a
pris dans DAL, pré-DAL, pour l'appliquer à poutre et puis partout ». Chaque règle dit d'où elle vient, où elle est déjà
appliquée, et ce qu'il reste à faire ailleurs. Une règle s'applique aux trois formats (PC, tablette, téléphone) ; seule
la disposition change d'un format à l'autre.*

*Le détail de chaque lot des dalles : `docs/site/DALLES_FUSION.md` § 8.*

## 1. Les règles

| N° | Règle | Origine | Appliquée | À faire |
|---|---|---|---|---|
| E1 | **Une information est encodée à UN endroit.** Le résultat dit ce qui tient ; il ne propose plus de modifier (pas de sélecteur ni d'étoile dans les lignes du résultat). | DAL1 | dalle, prédalle, poutre (lot 4), garde-corps (25/12/2026 : plus aucun champ dans les résultats) | les autres modules |
| E2 | **Pas de message qui répète ce que le rouge dit déjà.** La raison d'une non-conformité est dans la LIGNE de la vérification (« d = −1 cm ≤ 0 · nappe hors de l'épaisseur »), pas dans un message en double dessous. Ce qui n'est PAS vérifié : une seule phrase sous le résultat ; le périmètre entier dans les fenêtres de calcul. | DAL1 | dalle, prédalle, poutre (lot 4 : « Non vérifiées » en une phrase) | chaque module |
| E3 | **La ligne de l'élément** : le nom (modifiable d'un clic) et la liste à gauche ; le cadenas, copier, supprimer à DROITE. | DAL2 | dalle, poutre (lot 4 : le cadenas) | les modules à colonne compacte |
| E4 | **L'état de chaque élément** se lit à la couleur de son nom (liste et ligne) : vert conforme, rouge non conforme, neutre sans effort. | DAL2 | dalle, poutre (lot 4) | tous |
| E5 | **Annuler, rétablir, replier les données** en haut à gauche du DESSIN au PC et à la tablette ; au téléphone, dans l'en-tête des données. | DAL2 | dalle, poutre (lot 4) (`construire.OUTILS_AU_DESSIN`) | ajouter les modules à OUTILS_AU_DESSIN un par un, en relisant leur ligne |
| E6 | **Des symboles, pas des mots répétés** : « b », « h », « c » ; le mot (« largeur de bande », « épaisseur », « enrobage ») au survol ; un ⓘ seulement quand l'explication est utile (b : la bande de calcul de 1 m). Les symboles en italique, comme dans les formules. Un choix évident n'a pas de libellé (« Dalle pleine · Prédalle »). Les symboles restent ceux des normes : **b minuscule** (confirmé le 13/11). | DAL2 | dalle, poutre (lot 4 : b, h, c) | tous |
| E7 | **Les efforts en tableau** : une ligne par direction, une colonne par sens (M⁺ face inférieure tendue, M⁻ face supérieure tendue), V à côté ; valeurs **sans signe**, refus expliqué d'un négatif ; les unités dans les champs. | DAL3 | dalle, prédalle, poutre (lot 4 : M⁺, M⁻, V) | — |
| E8 | **Un champ numérique se vide quand on y entre** : sa valeur en gris, on tape directement ; quitté sans rien taper, il la reprend et rien n'est envoyé. Un champ « vide = automatique » aussi (lot B) : pour revenir à l'automatique, on efface (Retour arrière, Suppr, ou ce qu'on vient de taper : la voie des claviers de téléphone). | DAL3 | **tout le site** (`js/commun.js`, `viderAuFocus`) | — |
| E9 | **Les flèches de pas (variante B)** dans tout champ de DIMENSION : deux petites flèches dans le champ au PC, côte à côte et à la hauteur du champ au doigt ; le pas défini avec le champ (à côté de son minimum et de son maximum), donné par le propriétaire. Pas de flèches sur les efforts ni sur les coefficients. | maquette du 13/11, choix B | l'axe des couches des dalles (DAL5c : 0,5 cm, ▲ monte, ▼ descend ; `plaque_compact.fleches`, le style `.et-pas` / `.et-fl`) | les autres dimensions (h, b, c, h_p…) dès que le propriétaire confirme leurs pas (§ 2), puis tous les modules, du même composant |
| E10 | **Le menu « ⋯ » d'une section** : « Dupliquer », « Supprimer » ; pas de verrou par section. | DAL1 | dalle, poutre (lot 4) | — |
| E11 | **Les options** : la méthode en une ligne ; chaque réglage avec une infobulle courte ; un réglage commun à la note reste dans les options de la note. | DAL1 | dalle, prédalle | les autres modules |
| E12 | **Un dessin nomme chaque objet UNE fois** : l'en-tête d'une vue = le titre de l'élément et la bande des sollicitations, rien d'autre ; le titre d'une coupe dit la direction (« Direction Y · principale ») ; une légende commune sous les coupes, où un treillis est une entrée et chaque renfort garde son repère (« R1 Y ») et son annotation. | DAL5a | dalle, prédalle ; poutre (lot 4 : plus la ligne des lits) | poutre : la ligne des étriers reste dans l'en-tête tant que le dessin ne dit pas leur Ø et leur pas (« C1 » seul) ; les autres dessins |
| E13 | **Les mots des armatures** : « Armature inférieure », « Armature supérieure » — jamais « nappe », ni à l'écran, ni dans les dessins, les messages, les aides au survol ou la note PDF ; le troisième type d'armature s'appelle **« Mixte »** (le survol dit « Treillis soudé et barres de renfort »). | DAL9 | dalle, prédalle (et leurs deux moteurs) | tout module qui dirait « nappe » |
| E14 | **Une seule rubrique ouverte à la fois** dans la colonne des données : ouvrir une rubrique referme les autres (une rubrique fermée garde sa ligne de résumé) ; le dessin qui amène à une pièce ouvre sa rubrique et referme toutes les autres ; un appui sur la rubrique ouverte la referme. | UI1 | **tout le site** (`js/etabli.js`) | — |
| E15 | **Une discipline commune au béton armé** : poutre, dalle et prédalle ont la même organisation et les mêmes règles — les armatures se saisissent dans la colonne de gauche SEULEMENT (la colonne de droite ne montre que des résultats), les mêmes mots, les mêmes boutons, la même règle de position des barres (jeu de pose, arrondi, dessin à la position réelle). Un changement demandé pour la dalle passe aussi dans la poutre, dans le même lot. | demande du 13/11 | dalle, prédalle ; poutre (règle de position : lot 3 ; organisation, mots et boutons : lot 4, UNI4) | la note PDF de la poutre (ses mots, la hauteur détaillée) — `SUITE_DU_CHANTIER.md` |
| E16 | **Le verdict est UN MOT** — « Conforme », « À vérifier », « Non conforme », « Calcul impossible ». Son taux se lit au survol du mot et, à l'œil, sur la LIGNE qui gouverne. **Aucun pourcentage ne s'écrit en grand** : 16 px au plus, à chaque format. | 25/12/2026 (« des gros pourcentages géants … il ne faut pas ça ») | **tout le site** (`commun.verdict_mot`). Le mot est dans la TÊTE des résultats, à droite du nom de l'élément (`etabli_compact.tete_resultats(…, verdict, redit)`) : garde-corps, bois, cornière, flambement, fondations de grue, plancher, assemblages. Au téléphone, la pastille de l'en-tête de la page dit le mot de la NOTE (le pire de ses éléments) : le mot de la tête n'est masqué que s'il le REDIT ; un élément conforme dans une note « à vérifier » garde son mot. Au PC et à la tablette, l'en-tête « Résultats » ne dit le mot de la note qu'à partir de DEUX éléments : seul, l'élément le dit dans sa tête (assemblages, plancher — E26) | maturité et sol gardent leur grande VALEUR (ce n'est pas un taux) |
| E17 | **Les résultats sont UN tableau, sur UNE grille** : la pièce, sa section, son taux, ce qui est comparé — chaque colonne à la même abscisse d'une ligne à l'autre et d'un bloc à l'autre. La ligne entière ouvre son calcul ; elle ne porte aucun champ (E1). | 25/12/2026 (« que tout soit bien aligné ») | garde-corps | les autres modules |
| E18 | **Ce qui reste à vérifier tient en UNE ligne sous le verdict, avec le bouton qui le règle** (« Poser », « Épaissir à 12 mm », « Appliquer » : un appui, 44 px au doigt). La ligne dit l'OBJET ; sa raison est dans la bulle, qu'un appui sur la ligne ouvre. | 25/12/2026 (« pas trop de texte, d'explications ») | `commun.avis` : garde-corps (le bouton, la bulle) ; fondations de grue (une ligne par point à regarder, qui ouvre son calcul ; plusieurs contrôles de géométrie tiennent en UNE ligne, « Géométrie : 3 contrôles non respectés », qui ouvre la fenêtre où chacun est nommé) | les autres modules, le jour où ils ont un avis à dire |
| E19 | **Un refus se lit sous le verdict**, en rouge, chaque motif UNE fois — jamais au pied du résultat. La pièce refusée reste dans le tableau, à sa place, « — » à la place du taux ; la disposition refusée reste dessinée. | 25/12/2026 | garde-corps ; flambement (« calcul impossible » et son motif) ; plancher (le refus du calcul) | les autres modules |
| E20 | **Un verdict a toujours sa raison à l'écran** : une règle violée sous 100 % (« Non conforme » sans ligne au-dessus de 100 %) est dite en rouge sous le verdict. | 25/12/2026 | garde-corps ; fondations de grue (la vérification « PAS OK » qui fait le « Non conforme », en rouge, ouvre son calcul) | les autres modules |
| E21 | **Une aide qui compte se LIT** : au doigt, il n'y a pas de survol. Une raison ne va en bulle que si l'objet se suffit ; la bulle s'ouvre d'un appui. | 25/12/2026 | garde-corps (« câbles tendus : calcul à part ») | les autres modules |
| E22 | **L'en-tête d'une vue dit son nom et le geste possible** (« toucher une cote pour la changer »), rien d'autre (complète E12). | 25/12/2026 | garde-corps | les autres modules |
| E23 | **Une fenêtre de calcul ne montre pas de VIDE** : ni bande d'hypothèses vide, ni titre au-dessus de rien. | 25/12/2026 | **tout le site** (`css/etabli.css`) | — |
| E24 | **Une valeur DÉDUITE s'écrit en gris au bout de son champ** (« trou de 14 mm » après « M12 »), pas dans le libellé — un libellé tient sur une ligne. | 25/12/2026 | garde-corps (`commun.texte(…, suite=…)`) | les autres modules |
| E26 | **Une information se lit UNE fois.** Ce qui gouverne se lit sur SA ligne du tableau : le filet bleu, son taux en petit (13 px ; 15 px au téléphone), ce qui est comparé écrit EN ENTIER à chaque format (les autres lignes tiennent sur une ligne au PC). Aucun cadre ne la redit au-dessus du tableau ; l'en-tête d'un bloc ne porte jamais de taux, et un bloc qui juge seul ne redit pas le mot de la tête ; la ligne de contexte d'un bloc ne redit pas ce que la tête nomme (la configuration, la méthode). | 25/12/2026 (et le 26/11/2026 : « un gros 131 % et une autre ligne … ça ne sert à rien de l'afficher alors qu'en dessous on le voit ») | bois, cornière, flambement, plancher, assemblages (le garde-corps la lit dans son tableau, E17). La ligne d'en-tête `commun.gouverne` ne reste que là où ce qui gouverne n'est PAS une ligne du premier tableau : fondations de grue (une vérification parmi sept blocs), plancher (un répartiteur exigé sans p_adm) | dalle, prédalle, poutre (la référence du propriétaire : le MOT de la section dans sa bande, sans taux — charte ouverte le 13/11/2026), soudures |
| E25 | **Le dessin se règle** : toucher une cote la change, toucher une pièce ouvre son choix, « + » et « − » ajoutent ou retirent. Le champ de gauche reste la même donnée (E1) ; la rubrique et la vue se suivent. | 25/12/2026 | garde-corps (`api_web/garde_corps_dessin.py`) | les autres modules |
| E27 | **Les hypothèses et les limites se REPLIENT sous UNE ligne, au pied du résultat** (« Hypothèses et limites · 8 ») : fermée à l'ouverture, un appui l'ouvre, et son état tient d'un calcul à l'autre. Reste LU ce qui parle de CE calcul (un avertissement que ses données déclenchent) et la mise en garde qui change l'usage du résultat (une estimation à confirmer, des valeurs de pré-dimensionnement — E21) ; se replie ce qui vaut pour TOUS les calculs du module et qui explique : la méthode, ses sources, ses limites permanentes, ce qui n'est pas couvert, pourquoi zoner. | 25/12/2026 (« qu'il n'y ait pas trop de texte, d'explications à certains endroits ») | `commun.hypotheses` : bois, cornière, maturité, taux d'armature, rigidité du sol | — (les autres modules n'écrivent pas d'hypothèses sous leurs blocs) |
| E28 | **Un bloc ne touche pas le filet ou le bandeau qui le précède** : 10 px entre la tête (ou l'avis, le message, la ligne de ce qui gouverne) et le premier bloc, comme entre deux blocs. | 25/12/2026 (« que tout soit bien aligné ») — mesuré : 0 px, la carte collée au filet de la tête | `css/etabli.css` (`… + .et-blocs`) : tous les modules de l'établi dont le résultat est une pile de blocs | dalle, prédalle, poutre : leur tête n'a pas de filet, le bloc la suit |
| E29 | **Un nombre et ce qu'il compte s'accordent** : « 1 objet », « 3 objets », « aucune charge posée » — jamais « 0 objet(s) », que le lecteur doit accorder lui-même. Un titre ne se répète pas à la ligne suivante : la légende le continue. | 30/12/2026 | **tout le site** (`commun.compte` ; `tests/test_api_web_modules.py` le tient) | les mots des moteurs des assemblages (« 2 boulon(s) tendu(s) »), que leur parité avec l'outil d'origine garde |
| E30 | **Au-dessus d'un tableau, seulement ce qui en ouvre un AUTRE et ce qui cherche dedans.** Un appui sur une case ouvre sa fiche : les autres cas de cette case s'y lisent, à un appui chacun. Une courte légende au bout de la barre dit quel cas le tableau lit ; une aide se met SOUS le tableau ; un groupe ne porte pas de nom quand ses champs le disent. | 31/12/2026 (« plein d'options qui ne servent pas à grand-chose, parce que quand on clique sur une case, on a déjà toutes les valeurs ») | les trois bibliothèques (`BIBLIOTHEQUES.md` § 11) | — |
| E31 | **Dans une note PDF, un verdict suit la ligne qu'il juge** (jamais seul en haut d'une colonne), **un texte ne touche pas le nombre d'à côté**, et une page qui a de la place prend de l'air, sans jamais en ajouter une ; une dernière page de trois lignes remonte sur la précédente quand l'air le permet. | 31/12/2026 (« comment est-ce que tout est disposé, parce que parfois, c'est pas bien fait ») | toutes les notes du kit A4, les tableaux des notes A3, du plancher et du garde-corps (`CHARTE_GRAPHIQUE.md` § 8) | — |
| E32 | **Une note PDF a toujours sa page de garde ; un dessin s'y imprime une fois ; la méthode se lit à l'écran.** Une différence se dit par ses deux valeurs, avec une phrase seulement quand elle change quelque chose. | 01/01/2027 (« Page de garde, je la mettrai à chaque fois », « oui, une seule fois », « oui, raccourcir les longs textes ») | les vingt modules ; la méthode : le garde-corps et le plancher ; les différences : les fondations de grue | — |

### Décidé le 25/12/2026 — l'écran refait du garde-corps (E16 à E25)

Demande du propriétaire : « il faut un truc 10 sur 10 … pas de gros pourcentages géants, que tout ait un sens, pas trop
de texte, que tout soit bien aligné ». Le garde-corps est l'écran de RÉFÉRENCE ; les autres modules suivent.

- **Ce qui tient pour tout le site dès ce jour** : le verdict en un mot (E16) et la fenêtre de calcul sans vide (E23).
- **Ce que le garde-corps montre, et que les autres modules reprendront** : le tableau sur une grille (E17), l'avis en
  une ligne avec son bouton (E18), le refus sous le verdict (E19, E20), l'aide qui se lit (E21), le dessin qui se règle
  (E25).
- **Ce qui les garde** : `site/web/verifier_site.js` — à chaque format et pour chaque module, « aucun pourcentage en
  grand (16 px au plus) » ; pour le garde-corps, l'abscisse de chaque colonne, l'avis et sa bulle ouverte d'un appui, le
  bouton de 44 px, le refus, la fenêtre sans vide. Quatre casses provoquées le 25/12 (une colonne décalée de 3 px, un
  taux en 20 px, la bande vide rendue, la bulle sans sa cible) ont chacune fait rougir leur contrôle.

**Étendu le 25/12/2026 aux écrans qui portaient encore le cadre « mot + phrase »** — bois, cornière, flambement,
plancher, fondations de grue. Trois briques communes, et plus une classe par module :

| Brique | Ce qu'elle rend | Où |
|---|---|---|
| `etabli_compact.tete_resultats(nom, dims, verdict, survol, redit)` | la tête : le nom, le mot à sa droite, les cotes dessous | `.et-rp.mot` (`css/etabli.css`) |
| `commun.avis(objet, raison, bouton, grave, calcul)` | une ligne sous le verdict : l'objet, sa bulle ou son bouton, rouge si c'est un refus, la fenêtre qu'elle ouvre | `.et-avis` |
| `commun.gouverne(titre, corps, taux, niveau, calcul)` | la ligne de ce qui gouverne (E26) | `.verdict.gv` |

- **Fondations de grue** : le paragraphe orange « À regarder : … » (cinq à huit lignes au téléphone) est devenu une ligne
  par point ; le taux écrit à droite de ce qui gouverne est celui de la vérification NOMMÉE (« Non conforme » par le
  pieu : 97 %, et non le 98 % d'une vérification conforme).
- **Cornière** : « configuration A · aile horizontale en bas · méthode historique du bureau » était écrit deux fois (la
  tête et le verdict) ; une seule fois, dans la tête.
- **Défaut trouvé en relisant le garde-corps livré le matin** : au téléphone le mot de la tête était TOUJOURS masqué,
  alors que la pastille dit le mot de la note — avec deux garde-corps de verdicts différents, celui de l'élément ouvert
  ne se lisait plus. Règle « redit » ci-dessus (E16).
- **Ce qui les garde** : `tests/test_api_web.py` (le mot masqué seulement s'il redit, et sa mutation),
  `tests/test_api_web_fondation_grue.py` (une ligne par point, la fenêtre qu'elle ouvre, le taux de la vérification
  nommée : cinq mutations de plus), les suites d'écran de chaque module, et le harnais (`verifier_site.js` : deux
  garde-corps aux trois formats ; la ligne « à regarder » de 44 px qui ouvre son calcul).

**Le pied du résultat, 25/12/2026 (E27).** Mesuré sur la note neuve : les caractères de texte (balises ôtées) des aides et
des messages écrits sous les blocs du résultat, hors du volet.

| Module | Avant | Après (lu) | Replié |
|---|---|---|---|
| Poutre en bois | 1 429 (8 paragraphes) | 0 | 8 lignes |
| Cornière | 1 344 (7 hypothèses, 4 avertissements) | 107 (« R_ELU automatique », propre à ce calcul) | 10 lignes |
| Maturité du béton | 1 206 (3 paragraphes) | 232 (« Estimation : … confirmer la résistance par des éprouvettes… ») | 2 lignes |
| Taux d'armature | 353 | 0 | 1 ligne |
| Rigidité du sol | 855 (4 messages) | 253 (où se fait le tassement ; « Valeurs de pré-dimensionnement. Se référer au rapport géotechnique et à l'EN 1997… ») | 3 lignes |
| **Total** | **5 187** | **592** | — |

Le reste est à un appui, sous la ligne « Hypothèses et limites ».

- **La brique** : `commun.hypotheses(lignes, titre)` — un `<details class="et-volet hyps" data-volet="hypotheses">` natif,
  sans cadre : le titre sur la colonne, le nombre de ses lignes puis le chevron à droite, comme une rubrique des données ;
  36 px à la souris, 44 px au doigt (`css/etabli.css`). `js/etabli.js` repose l'état des volets dans le résultat à chaque
  calcul et l'y écoute (il ne le faisait que pour les données) : ouvert, le volet le reste, jusqu'à la fin de la session.
- **Le volet finit le corps** : la masse et le poids propre (bois, cornière) se lisent avant lui ; l'ouvrir ne pousse rien.
- **Cornière** : le moteur émet trois avertissements pour TOUTE cornière, quelles que soient ses données — « Chevilles non
  vérifiées », « Pic de contrainte au congé non vérifié », « Effet de levier non couvert ». Ce sont les limites
  permanentes du module, pas des alertes sur ce calcul : trois paragraphes relus à chaque cornière. Elles sont dans le
  volet, après les hypothèses (`corniere.LIMITES_PERMANENTES`) ; « Chevilles non vérifiées » reste écrit au pied du bloc
  des ancrages, là où il s'applique. Ce qui parle de CETTE cornière — « R_ELU automatique », la garde dépassée, une
  rondelle trop large… — reste lu sous les blocs ; et une limite que le moteur monterait en attention ou en rouge ne se
  replierait plus (`_est_limite`). La note PDF n'a pas changé : elle les écrit toutes.
- **Rigidité du sol** : le rappel « le centre tasse plus que les bords… » était DANS le bloc du zonage, quatre lignes sous
  ses quatre zones ; le bloc ne porte plus que ses zones, le rappel est replié, et la fenêtre de calcul du zonage le dit
  toujours. L'avertissement de pré-dimensionnement est trois phrases nommées (`PIED_QUOI`, `PIED_POURQUOI`,
  `PIED_RENVOI`) : la première et la dernière restent lues, le pourquoi se replie ; la page de résultats reprise par le
  Générateur SAF garde la phrase entière, qui en est la somme.
- **Défaut trouvé par le harnais en écrivant ce contrôle** : le nom de l'élément, en tête du résultat, était à 14 px du
  bord, et tout ce qu'il coiffe (le verdict, les messages, les masses) à 16 px — deux pixels d'écart sur chaque écran qui
  n'avait pas encore la tête « nom + mot ». La tête est sur la colonne (`.et-rp`, 16 px).
- **Ce qui les garde** : `tests/test_api_web.py` (la brique, les cinq modules, la feuille, la coquille ; deux mutations),
  les suites d'écran du bois, de la cornière, de la maturité, du taux et du sol (chaque ligne du moteur DANS le volet et
  nulle part ailleurs ; quinze mutations), et le harnais aux trois formats (`verifier_site.js`, `repliHypotheses` : replié,
  aucune phrase ne se voit ; ouvert, chacune tient dans la colonne ; il le reste après un calcul et un rechargement ; le
  titre à moins d'un pixel de la colonne).

- **Au téléphone (390 × 844)**, le corps du résultat de la note neuve — mesuré entre la production (16420c0) et cet état,
  les deux lots du 25/12/2026 compris : bois 1 301 → 877 px, cornière 2 952 → 2 462, maturité 968 → 720, sol 1 065 → 873,
  taux 1 396 → 1 340 ; 7 682 → 6 272 px sur les cinq, soit 1,7 écran de défilement en moins.
- **Contrôlé le 25/12/2026** sur l'état poussé (a80184ec) : la batterie, 267 suites vertes sur 267 (22 252 contrôles) ; les
  dix gardes du corpus des notes, 511 contrôles ; le harnais complet aux trois formats, 24 morceaux verts sur 24
  (5 962 contrôles). Un rouge au premier passage de la batterie — `tests/test_site_bureau.py` : la marque « Module
  vérifié » doit être posée JUSTE après le rendu du résultat, et la ligne qui repose les volets s'était glissée avant — :
  le code a suivi le contrôle, qui n'a pas été touché.
- **Vu en relisant les photos, pas dans ce lot** — et repris au lot suivant, ci-dessous : trois lignes d'information de
  la cornière écrivaient leur formule sans indices (« V_ELS/(d·e) », « Mmax/(Y − jeu) ») ; l'en-tête d'un bloc écrivait
  son taux à une décimale (« Conforme · 56,2 % ») quand sa ligne l'écrit sans (« 56 % ») ; la tête « nom + mot »
  manquait aux assemblages.

#### Le même jour, troisième lot — une information se lit UNE fois (E26, E28)

Ce que les photos du lot précédent montraient encore : le même verdict écrit trois fois sur un écran. Le flambement
disait « Conforme » dans sa tête, « Flambement autour de z-z · 63 % » dans une ligne sous elle, « Conforme · 63 % » dans
l'en-tête du bloc, et « 63 % » sur la ligne du tableau — celle que l'œil cherche. Le propriétaire l'avait déjà dit des
assemblages, le 26/11/2026 : « un gros 131 % et une autre ligne … ça ne sert à rien de l'afficher alors qu'en dessous on
le voit ».

- **La règle** (E26) : ce qui gouverne se lit sur sa ligne du tableau, sous le filet bleu, et nulle part ailleurs. Cette
  ligne s'écrit en entier à chaque format (`.el.vc.gov .l2 .cmp`) ; les autres tiennent sur une ligne au PC, et c'est
  leur fin qui se coupe — donc ce qui est COMPARÉ passe devant.
- **Flambement, bois** : plus de ligne « ce qui gouverne » sous la tête ; l'en-tête du bloc ne porte plus de taux, et le
  bloc « Vérifications » du flambement, seul à juger, ne redit plus le mot.
- **Plancher** : de même ; la ligne d'en-tête ne reste que pour ce que le tableau ne dit pas (un refus, un répartiteur
  exigé sans p_adm). Le critère que le moteur nomme s'écrit sur la ligne de sa famille (« écrasement : σ c,90,d = … ») :
  le cadre retiré était le seul à le dire — c'est la suite `test_recalcul_plancher_ecran.py` qui l'a trouvé.
- **Cornière** : l'état limite ouvre la ligne de contexte du bloc « Sections » (« ELS · 6 vérifications ») au lieu de
  fermer la tête et la ligne « Cornière » ; cette ligne écrit ses limites d'abord (au PC, « τ_adm = 1… » se coupait) ;
  une section écrit ce qui est comparé, son lieu et sa combinaison — les cotes de la coupe (s, t) se lisent dans sa
  fenêtre de calcul, à un appui ; la ligne de contexte du bloc « Ancrages » ne redit plus la méthode ; les textes du
  moteur passent par `_ecrit` (les indices : « V<sub>ELS</sub> », « M<sub>max</sub> »).
- **Fondations de grue** : l'en-tête de chaque bloc dit son mot, sans taux (vingt pourcentages écrits sur l'écran du
  cas neuf, quinze après).
- **Assemblages** : la tête « nom + mot » (E16) ; le bloc « Vérifications » nu ; un état non calculé se dit en une ligne
  d'avis (E19). L'en-tête « Résultats » ne redit plus le mot d'un assemblage seul — ni celui d'un cas de plancher seul,
  sauf quand le mot de la NOTE diffère de celui du cas (P-8 : une hypothèse à regarder, « Conforme, attention »).
- **L'air sous la tête** (E28) : le premier bloc était collé au filet de la tête (0 px mesuré, au PC comme au
  téléphone) ; il en est à 10 px, comme deux blocs entre eux — y compris sous le bandeau « Nouveau calcul » du
  flambement, que son enveloppe cachait à la première règle écrite (mesuré : 0 px, puis 10).
- **Au téléphone (390 × 844)**, de la production (16420c0) à cet état : bois 1 301 → 807 px, cornière 2 952 → 2 256,
  fondations de grue 3 768 → 3 719 ; le flambement et le plancher tiennent sur un écran, et s'y lisent en 492 et 204
  signes au lieu de 574 et 276. Le plus grand pourcentage écrit passe de 26 px à 12,5 px (15 px aux fondations de
  grue). Les assemblages prennent 26 px (664 → 690) : la ligne qui gouverne s'écrit en entier, et le bloc a son air.
- **Ce qui les garde** : les suites d'écran des six modules (le mot en tête, la bande muette, le taux lu UNE fois, sur la
  ligne qui gouverne — chaque contrôle avec sa mutation) ; au navigateur, aux trois formats (`verifier_site.js`) : `jonctionBlocs`
  (l'écart mesuré entre ce qui précède et le premier bloc — le filet lu là où l'œil le voit, enveloppe comprise),
  `gouverneEntiere` (la ligne qui gouverne n'est pas coupée), `lireA` (assemblages : le mot une seule fois).
- **Contrôlé le 25/12/2026** sur cet état, rien n'étant modifié pendant le passage : le harnais complet aux trois
  formats, 24 morceaux verts sur 24 (6 151 contrôles) ; la batterie, 267 suites vertes sur 267 (22 272 contrôles) ; les
  dix gardes du corpus des notes, 511 contrôles.
- **Restent** : au plancher, le cas P-8 écrit « Conforme, attention » dans l'en-tête à côté de « Conforme » dans la tête
  (deux mots pour deux choses : la note, le cas) ; le bloc particulier du garde-corps écrit encore « À vérifier · 89 % »
  dans sa bande ; au PC, la ligne « Efforts » de la cornière se coupe sur le nom de sa combinaison ; la dalle, la
  prédalle, la poutre et les soudures ne sont pas touchées (la dalle est la référence du propriétaire, 13/11/2026).
- **À trancher, au téléphone** : dans la barre du haut, le mot « Conforme » (84,5 px) est plus large que l'ancien
  « 80 % » (51 px) ; le champ du nom y perd 34 px (217 → 183), et le nom par défaut « Assemblages métalliques » (201 px
  pour 175 px utiles) s'y coupe
  — mesuré le 25/12/2026. Deux réponses possibles : la pastille réduite à la marque du verdict quand le nom ne tient pas
  (le mot se lit alors dans la tête, comme au PC), ou la marque seule, toujours.

### Décidé le 13/11/2026 — la note PDF et la ligne Hauteur

- La note PDF de la dalle garde sa mise en page (« je préférais l'ancienne note ») : symbole d'une ligne clé-valeur
  collé à sa valeur, « = » d'une accolade à côté de leur calcul — `DALLES_FUSION.md` § 8.8.
- À l'écran, une somme se DÉTAILLE dans la colonne des résultats : « h_min = 12,6 + 3,5 = 16,1 cm ≤ h » (la part
  calculée + l'enrobage) — dalle et prédalle ; la poutre, si le propriétaire le veut.
- La note PDF des poutres a les deux mêmes retouches depuis le 31/12/2026 (E15) : elle les LIT dans celle de la dalle
  (`api_web/note_poutre.py`), elle ne les recopie pas.

### Décidé le 13/11/2026 — les mots des armatures (DAL9)

- « Je ne veux plus les mots nappe » : « Armature inférieure », « Armature supérieure » partout où un texte se voit
  (E13). Les CLÉS internes gardent leur nom (chemin « nappes », code « nappes_confondues », attribut data-nappe) : elles
  ne s'affichent pas.
- Le troisième type d'armature s'appelle « Mixte » : « Treillis + renforts » passait sur deux lignes ; « Mixte » se
  comprend (le treillis plus des barres de renfort) et le survol le dit en entier — `DALLES_FUSION.md` § 8.9.

### Décidé le 13/11/2026 (soir) — la discipline commune (E15)

- « Toutes nos règles de jeu doivent être aussi appliquées dans poutre » : la règle de position décidée pour les dalles
  (jeu de pose 1 cm, arrondi 0,5 cm, « façon A », dessin à la position réelle, calcul détaillé) vaut aussi pour la
  poutre.
- « On ne doit pas pouvoir encoder les armatures dans la fenêtre de droite » : la poutre suit l'organisation de la
  dalle et de la prédalle — les armatures à gauche seulement, la colonne de droite pour les résultats.
- Tout petit changement demandé pour les dalles suit dans la poutre : il ne se livre pas sans elle.

### Fait le 13/11/2026 (lot 4, UNI4) — la poutre comme la dalle

- **À droite, des résultats seulement** : la ligne d'une armature NOMME les barres posées (« 2Ø16 »), sans bouton ; le
  choix des armatures s'ouvre dans la rubrique « Armatures », par le bouton de la LISTE de chaque face (l'icône des dalles,
  plus l'ampoule).
- **Les mêmes mots, écrits une fois** (`api_web/etabli_compact.py`, « les mots communs du béton armé ») : « Armature
  inférieure / supérieure » ; « A_s,néc = 588 > A_s = 402 mm² » (plus « A_s,requis », « A_s,posé ») ; la hauteur
  détaillée « h_min = 36,8 + 6 = 42,8 cm > h = 40 cm » ; « Non vérifiées : la flèche et la fissuration. » sous les blocs ;
  à gauche « A_s néc. » en tête de chaque face et « A_s posé » à son pied ; « Caractéristiques » et les symboles b, h, c ;
  les efforts en tableau « M⁺ · inf. tendue | M⁻ · sup. tendue | V » ; la ligne « Méthode du bureau · ELS · z = 0,9 d »
  et le résumé « γs · jeu de pose · arrondi » des Options. La dalle et la prédalle lisent les mêmes fonctions : leur écran
  est resté identique à l'octet (contrôlé).
- **Les mêmes boutons** : le CADENAS dans la ligne de la poutre (une poutre verrouillée se lit, rien ne s'y écrit ; la
  copie d'une poutre verrouillée l'est aussi) ; « Annuler », « Rétablir », « Replier » en haut à gauche du dessin (PC,
  tablette ; l'en-tête des données au téléphone) ; l'état de chaque poutre dit par la couleur de son nom.
- **Le dessin** : l'en-tête de la coupe ne répète plus les lits (le dessin les nomme, « L1 : 2Ø16 ») ; la ligne des
  étriers reste (le dessin ne dit ni leur Ø ni leur pas). Toucher une barre ouvre « Armatures » et déplie la ligne de son
  lit (c'était déjà le cas ; le parcours du navigateur le contrôle désormais sur une barre).
- y_G imposé ne se montre que dès deux lits sur la face, ou imposé (d'un lit seul, y_G est sa position).

## 2. Les pas des flèches (E9) — confirmés par le propriétaire (13/11/2026)

Confirmés tels quels le 13/11/2026 (« c'est bon comme tu as fait ; dans le pire des cas, on les changera »).

| Grandeur | Pas proposé | Remarque |
|---|---|---|
| Épaisseur d'une dalle h | 1 cm | |
| Bande de calcul b | 5 cm | 100 cm presque toujours |
| Enrobage c | 1 cm | le propriétaire : « un enrobage, ce sera du 1 cm » |
| Épaisseur d'une prédalle h_p | 1 cm | |
| Position d'une couche d'armatures | 0,5 cm | aussi le réglage de la position verticale (§ 3) ; la position automatique est un cran (§ 3, point 2) |
| Jeu de pose | 0,5 cm | (c'était le « jeu du premier lit » : depuis le 13/11/2026, il s'ajoute à la position de chaque couche, dans le calcul) |
| Largeur et hauteur d'une poutre | 5 cm | le propriétaire : « plutôt du 5 cm » |

## 3. La position verticale des armatures — la proposition du 13/11/2026, acceptée (« Ok lot 5 »)

1. Par défaut, des niveaux par RÈGLE (DAL5) : les fils d'un treillis en contact ; les renforts posés directement sur le
   treillis (côté intérieur) ; la direction secondaire posée sur la principale. **Fait (DAL5b, 13/11/2026)** : la règle et
   ses chiffres, `docs/site/DALLES_FUSION.md` § 8.6.
2. Pour changer un niveau : toucher la couche (dans le dessin ou dans « Armatures ») ; les flèches ▲▼ de son axe la
   montent ou la descendent de 0,5 cm ; le dessin et d suivent aussitôt ; « Annuler » défait ; ↺ rend le niveau par défaut.
   Une couche ne traverse ni une autre couche ni l'enrobage. **Fait (DAL5c, 13/11/2026)** : les flèches dans le champ de
   l'axe, et sur le dessin la barre de la couche choisie (▲ ▼ ↺) — `docs/site/DALLES_FUSION.md` § 8.7. **Revu (lot 3,
   13/11/2026)** : le champ dit la position RÉELLE (« Position », la règle E15) ; la position automatique, réelle, tombe
   rarement sur la grille de 0,5 cm (3,6 ; 4,7 ; 5,6 cm) — elle est un CRAN : un pas qui l'atteint ou la franchit s'y
   arrête, et ▲ puis ▼ ramènent la couche où elle était (`DALLES_FUSION.md` § 9).
3. Glisser une couche à la souris : plus tard, au PC seulement, comme raccourci (aimanté à 0,5 cm) — la donnée reste
   l'axe de la couche, que l'on lit en chiffres ; au téléphone, une barre de 1 cm dans un dessin qu'on déplace et zoome
   ne s'attrape pas proprement.

## 4. Rien ne sort de sa boîte (23/12/2026, lot DH, étape 5)

*Demande du propriétaire (15/12/2026) : « Corrige les trucs de manière juste ». Mesuré sur tout le site par le bloc « boites » du
harnais (`docs/TESTS.md`) ; les nombres d'avant et d'après : `docs/site/mesures/2026-12-24_boites_de_l_ecran.md`.*

1. **Un tableau large se replie par sa colonne de TEXTE** (la vérification, la description, le cas) — jamais un nombre sans son
   unité, et la colonne TAUX reste à l'écran. À la source : `.vtab` (`site/web/css/charte.css`), et `commun.case_valeur`, qui dit si
   une valeur est un nombre ou une phrase. Une valeur reste d'un tenant tant qu'un texte peut se replier ; quand les textes sont au plus
   étroit et que le tableau déborde encore, elle se replie devant son « = » (`js/commun.js`, `serrer`). Aucune colonne n'a de largeur
   figée. Au téléphone, une colonne d'INFORMATION (le cas, la cellule, la référence : ni la formule, ni un nombre) passe
   sous sa ligne, avec son titre (`commun.colonne_texte`) ; elle y était cachée.
2. **S'il doit quand même défiler, l'écran le montre** : sa première et sa dernière colonne restent en place, leur bord intérieur
   ombré (un tableau de BIBLIOTHÈQUE ne garde que la première depuis le 31/12/2026 : sa dernière est une valeur comme
   les autres) ; une bande (onglets, pastilles) s'estompe du côté où elle continue, et son choix allumé s'y voit entier
   (`montrerChoisi`). Un seul code le pose, pour toutes les pages (`js/commun.js`, `veillerBoites` ; `css/site.css`,
   « data-bords »). Entre ces deux colonnes, la plus large des autres se lit entière : c'est le nom de la première colonne qui se
   replie, pas une colonne qu'on ne voit jamais. Rien d'autre qu'un tableau ou une bande ne défile de côté : un texte ou une
   pastille plus large que son panneau se replie, il n'emporte pas le panneau avec lui.
3. **Un texte écrit par le site se lit en entier** aux trois formats : il passe à la ligne. « … » ne finit que les noms TAPÉS
   (la note, le chantier, le dossier, un élément, un membre, un fichier) — la liste fermée est dans `tests/test_feuilles_boites.py`. Un
   mot du site mis à la place d'un nom tapé (« Sans projet ») se lit entier, lui aussi ; une pastille ou une icône qui suit un nom
   (« vous », l'écusson d'un administrateur) passe à la ligne au lieu de disparaître sous ses points. Un nom tapé d'UN SEUL MOT
   (« POUTRE_B12_NIVEAU_1 ») n'a aucune espace où passer à la ligne : là où l'écran le redit, il se coupe au bout de la sienne — il ne
   sort pas de sa boîte, il n'élargit pas la colonne d'un tableau (`commun.nom_tape`). Le Python n'écourte rien non plus. Au
   téléphone, la 2ᵉ ligne de l'en-tête dit l'indice et le projet, comme la barre du PC ; le nom du module, toujours coupé, n'y est
   plus (la note le porte tant qu'on ne la renomme pas).
4. **La valeur d'un champ tient dans son champ** : sa place suit son nombre de chiffres (`commun._place`), la colonne des champs
   s'élargit pour elle (`.row`, `--ch`) et c'est le libellé qui passe à la ligne ; un choix au long libellé s'écrit entier, sur
   plusieurs lignes (`commun.choix`) ; un texte libre a plusieurs lignes (`commun.texte_long`). Des segments se rangent à côté de
   leur libellé s'ils y tiennent, sinon sur leur propre ligne : aucun n'est plus étroit que son mot.
5. **Une marge** : 8 px au moins entre un texte et le bord de l'écran, 4 px au moins entre un texte et le bord de sa carte.
6. **Une unité, un symbole garde sa casse** dans un titre en capitales : « s = 28 · t = 15 mm », « k [kN/m³] ». Un code le fait pour
   toutes les pages (`js/commun.js`, `horsDesMots`) : ce qui n'est pas un mot n'est pas mis en capitales.
7. Rien ne rapetisse pour tenir : 12 px au moins au téléphone, 11 px ailleurs, pour un texte neuf ou déplacé.
