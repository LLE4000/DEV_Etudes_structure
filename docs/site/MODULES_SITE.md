# Ajouter un module au site « Stab Méthodes »

Ce guide est le contrat de tout module du site (`site/web`). Deux modules le tiennent déjà et servent de modèles :
**garde-corps** (`api_web/garde_corps.py`, moteur `acier/garde_corps`) et **poutres béton armé** (`api_web/poutre.py`,
moteur `beton/poutre`, extrait de l'écran Streamlit `modules/poutre.py` avec ses tests de parité
`tests/test_poutre_moteur.py` et sa doc `docs/beton/POUTRE_MOTEUR.md`). Les lire avant d'écrire.

## 1. Le principe

Le site est statique. Le moteur Python du dépôt tourne **dans le navigateur** (Pyodide 0.29.5, Python 3.13). L'écran
(`site/web/js/etabli.js`) ne calcule rien : il envoie des requêtes JSON au routeur (`api_web/routeur.py`), qui appelle
le module, et pose les **fragments HTML** que le module rend. Les chiffres sont ceux de Streamlit parce que c'est le
même calcul.

Bibliothèques permises sur le chemin du calcul : **la bibliothèque standard et numpy**. Refusées (absentes du
navigateur) : streamlit, pandas, matplotlib, scipy, reportlab, PIL, fitz. Le relevé du paquet
(`site/web/construire.py`) les refuse et échoue si un chemin les charge.

## 2. Les fichiers d'un module — et SEULEMENT ceux-là

| Fichier | Rôle |
|---|---|
| `api_web/<clé>.py` | le module du site : déclare `MODULE = "<clé>"` et `PAGE = "<adresse>"` (il entre alors au registre, `api_web/registre.py`, sans rien modifier d'autre) |
| le moteur | s'il existe déjà sans Streamlit (`acier/soudures`, `acier/assemblages/...`, `plancher/charges`, `acier/profiles`) : l'importer, **sans** ses fichiers d'écran (`interface.py`, `ecran_*.py`, `note.py` importent streamlit/reportlab). S'il vit dans l'écran Streamlit (`modules/<x>.py`) : l'**extraire** dans un paquet de calcul (`beton/<x>/`, `bois/<x>/`, `sol/`, `flambement/`, `acier/<x>/`), comme `beton/poutre` |
| `api_web/dessin_<clé>.py` (ou dans le paquet du moteur) | les dessins SVG, à l'échelle |
| `tests/test_<x>_moteur.py` | la **parité** du moteur extrait avec l'écran Streamlit (faux `st`, comme `tests/test_poutre_moteur.py`), des contrôles à la main, des mutations qui rougissent |
| `tests/test_api_web_<clé>.py` | ce que l'écran du site affiche = ce que le moteur calcule ; saisies, refus, effets de bord, sélecteurs, échappement |
| `docs/<domaine>/<X>_MOTEUR.md` | la méthode, d'où vient chaque grandeur, la preuve de parité, ce qui n'est pas couvert, les défauts trouvés dans le module Streamlit |
| `site/web/css/modules/<clé>.css` (facultatif) | une feuille de style propre au module (chargée par son établi seulement) |

**Ne pas modifier** les fichiers partagés : `api_web/commun.py`, `elements.py`, `note_commune.py`, `formules_ba.py`,
`traits.py`, `routeur.py`, `registre.py`, `parcours.py`, `icones.py`, `ndc_pdf/*`, `site/web/js/*`, `site/web/css/site.css`, `charte.css`, `construire.py`, `verifier_site.js`,
`tests/test_api_web_modules.py`, `tests/test_site_web.py`, ni `modules/*.py` (l'écran Streamlit reste le secours,
inchangé). Un besoin commun se signale dans le rapport final (« Besoin commun »), il ne se bricole pas.

Ne pas lancer `python3 site/web/construire.py` **sans** `--dossier` (site/web est reconstruit à l'intégration), ne pas
faire de commit ni de push : l'intégrateur s'en charge.

## 3. L'interface d'un module (`api_web/<clé>.py`)

```python
MODULE = "<clé>"          # la clé des familles de l'accueil (site/web/modules_site.py, FAMILLES)
PAGE = "<adresse>"        # « charges-plancher » → établi charges-plancher.html (servi sans « .html »)
PARCOURS = [...]          # facultatif : requêtes de plus pour le parcours (api_web/parcours.py)
CARNET = True             # facultatif : le module a un CARNET dans le navigateur (§ 4 septies) ; il écrit alors lire_carnet

def nouvel_etat() -> dict                         # la note neuve (les défauts de l'écran Streamlit)
def normaliser(etat) -> dict                      # relit un état reçu (fichier .stab, navigateur) ; ValueError claire si abîmé
def modifier(etat, chemin, valeur) -> str | None  # une saisie ; chemin = data-chemin coupé aux « / » ; message si refusée (l'état reste intact)
def gerer_elements(etat, action, index)           # « activer », « ajouter », « dupliquer », « supprimer » (jamais le dernier)
def choisir_section(etat, role, nom)              # la ligne choisie dans un sélecteur
def selecteur(etat, role, familles, froid) -> str # le HTML d'un sélecteur (C.selecteur)
def resultat(etat) -> dict                        # voir ci-dessous
```

`resultat(etat)` rend : `resultat` (HTML du cadre Résultat), `volets` (fenêtres de calcul `C.fenetre_calcul`),
`vues` (`[{cle, titre, court, svg, legende}]` — titre, court et légende sont du TEXTE, la page les échappe ; `svg` est
du HTML posé dans la toile : un dessin `<svg …>`, ou un bloc `<div …>` quand la vue est un tableau — catalogue,
tableau des armatures ; `echelle` facultatif : `False` pour un dessin hors échelle — une courbe, un diagramme — sinon « mm · à l'échelle » s'écrit sur tout dessin `<svg>` et jamais sur un tableau ; la vignette de l'accueil est le premier dessin `<svg>`), `phrase` (HTML, sous le titre de la première vue), `statut_html` (`C.statut(niveau)`), `resume`
(`{taux, niveau, statut, gouvernant}` — `taux` arrondi par `C.pct` ou None ; `niveau` une clé de `C.STATUTS` ; `i` =
« Consultation » pour un module sans vérification : tableau, catalogue, courbe), `donnees` (HTML du cadre Données),
`elements` (HTML de la liste des éléments de la note, comme garde-corps et poutre).

Une note contient **plusieurs éléments** (plusieurs dalles, plusieurs cornières…) : copier le schéma de
`api_web/poutre.py` (`{"version": 1, "<éléments>": [...], "actif": 0}`, `gerer_elements`, `elements`).

**Ce que plusieurs modules écrivent de la même façon est écrit UNE fois** (30/12/2026, rangement de nuit ; avant, jusqu'à
quinze copies). Un module neuf l'appelle, il ne le recopie pas :

| Fichier | Ce qu'il porte |
|---|---|
| `api_web/elements.py` | les quatre gestes d'une liste d'éléments (`EL.gerer`), le rang lu sans faire tomber la note, le nom libre d'un élément ajouté, le refus d'une note plus récente que le site |
| `api_web/note_commune.py` | l'identification qu'une note PDF reçoit de la note du site, le nom de son fichier, ce qui se télécharge |
| `api_web/formules_ba.py` | les données et les formules d'une section en béton armé (dalle, prédalle, poutre) — VERSIONNÉ : une formule affichée compte dans l'empreinte du module |
| `api_web/traits.py` | la coordonnée, le trait, le texte et ses indices, les hachures d'un dessin SVG |
| `ndc_pdf/gabarit.py` | l'en-tête, le bandeau, les trois colonnes et le cartouche des notes A3 et A4 paysage |

**Le niveau d'une note est le PIRE de ceux de ses éléments** (24/12/2026, second audit, CROI-02) : `C.pire_niveau(niveaux)`,
une seule règle pour le résumé (`resume`) et la pastille de l'en-tête (`statut_html`), jamais un ordre écrit dans un module. Du
plus grave au moins grave (`C.GRAVITE`) :

| niveau | l'état | la pastille de la note (accueil, liste des notes, téléphone) |
|---|---|---|
| `x` | calcul impossible | « Impossible », en gris |
| `c` | à compléter, à corriger | « À compléter », en gris |
| `r` | non conforme | le taux, rouge |
| `n` | données incomplètes (aucun effort) | « Incomplet », en gris |
| `v` | à vérifier | le taux, ambre |
| `f` | conforme, attention (95 à 100 %) | le taux, vert foncé |
| `p` | conforme | le taux, vert |
| `i` | consultation, aucun verdict | rien |

Le `taux` reste celui de l'élément le plus chargé ; le `statut` est celui du pire. Un élément SANS taux compte : c'est lui qui
manquait. Aux Assemblages, au Plancher et aux Soudures, il était écarté, et la note restait « Conforme 80 % », en vert ; au
Plancher, l'en-tête disait le seul cas ouvert. La page (`js/notes.js`, `etatSansVerdict`) n'écrit pas le taux d'une note sans verdict :
il est celui d'un autre élément. Elle écrit l'état en un mot court, le statut entier au survol ; le plus long, « À compléter », tient
dans une carte de l'accueil et dans la colonne « Résultat » de la page des projets (mesuré par le harnais, filtre `bureau`).

Deux ordres ont bougé en les réunissant : au Choix de profilé, une note avec une barre « à vérifier » et une barre sans effort dit
« Données incomplètes » (avant « À vérifier ») ; au Générateur SAF, le résumé d'une note avec une fondation sans réactions et une
fondation non conforme dit « Non conforme », comme son en-tête (avant « Données incomplètes »). Contrôle :
`tests/test_niveau_note.py`, toutes les paires d'états de tous les modules.

## 4. Les briques d'écran (`api_web/commun.py`) — toujours elles, jamais du HTML refait à la main

- **Cadre Données** : `C.section(n, titre, résumé, corps, ouvert, clé)` (sections numérotées, repliables) ;
  `C.ligne(libellé, champ, symbole, aide, full)` ; champs `C.num(chemin, valeur, unité, dec, entier, desactive, mini,
  maxi, auto)`, `C.texte(chemin, valeur, indice, desactive)`, `C.choix` (menu), `C.segments(chemin, valeur, options,
  desactive)` (2 à 4 options), `C.case(chemin, valeur, texte, desactive)`, `C.zone_texte(…, desactive)` (plusieurs
  lignes : un tableau collé), `C.fichier` (le moteur reçoit `{"nom", "texte"}`), `C.aide`, `C.message`.
  Ajouter/retirer : boutons `class="addrow"` / `class="moins"` avec `data-chemin=".../+"` ou `".../<i>/-"` (voir
  `api_web/poutre.py`).
- **Résultat** : un **verdict** (`C.chip(taux, niveau, xl=True)` + la vérification gouvernante et sa comparaison
  « valeur ≤ limite » ; pour une valeur qui n'est pas un taux : `C.verdict_valeur`, ci-dessous), puis une ligne par
  vérification `C.ligne_res(nom, pièce, taux, niveau, calcul=, pk=, gov=, leger=, sans_taux=)` (deux lignes : nom et
  pièce, puis jauge et taux), groupées si utile (`<div class="elgrp">`), les avertissements (`C.message`).
  **Il n'y a plus de pied** (25/11/2026 — le propriétaire : « en bas à droite […] il y a un code couleur. J'aimerais
  qu'on vire ce cadre-là, il ne sert à rien. Et ça peut être pour tous les modules ») : ni nom du module, ni méthode,
  ni version du moteur, ni légende des couleurs (`C.legende` est retirée). Ce qui était une DONNÉE et ne se lisait que
  là reste : une ligne `C.infos((libellé, valeur[, infobulle]), …)` à la FIN du corps du résultat (la masse d'une
  pièce, une flèche de service — bois, flambement, garde-corps, cornière, barres), ou l'endroit où elle se lisait déjà
  (l'en-tête des vues, les hypothèses d'une fenêtre de calcul, la fenêtre « Méthode ») ; un bouton (exporter, le
  bordereau) est dans une barre `class="pactions"`. Gardes : `tests/test_reference_refonte.py` (`_CADRE_DU_PIED` :
  aucun résultat ne rend `pfoot` ni la légende) et le contrôle commun du harnais (`verifier_site.js`, chaque module).
- **Fenêtre de calcul** : `C.fenetre_calcul(id, titre, sous_titre, hypothèses, lignes, détail, pied, colonnes)` —
  hypothèses en pastilles, tableau vérification/formule/valeur/limite/taux, puis le **détail des formules**
  `C.lignes_fx` : « symbole = expression = valeurs substituées = résultat », comme une note faite à la main. Une ligne qui ne
  vient pas de `lignes_fx` (un symbole propre au module, une cellule de classeur) passe par le même compositeur,
  `C.ligne_fx(morceaux, résultat, niveau=, fin=)` : jamais un « = » écrit à la main (§ 4 octies).
- **Un avertissement à plusieurs points** : `C.points(tête, textes, écrire)` — une liste, un point par ligne, les mêmes
  mots ; ce que des points voisins répètent devant leur « : » se dit une fois (« À regarder » d'une fondation de grue).
- **Sélecteur** : `C.selecteur(…, unite, etoile, pastille)` — trié par ordre de grandeur, le retenu (✓) et l'optimal
  (★, le plus léger qui tient) marqués.
- **Télécharger** un fichier propre au module : `C.bouton_telecharger(quoi, libellé)` et la fonction
  `telecharger(etat, quoi)` du module (§ 4 ter).
- **Importer la météo d'un lieu** (Open-Meteo), à la demande : `C.bouton_meteo(chemin, libellé, plan)` (§ 4 quater).
- **Couleur** : `C.niveau(taux)` (rouge > 100 %, vert foncé 95–100 %, vert pâle < 95 % — les seuils du moteur,
  `ME.statut`) ; rouge aussi quand le moteur déclare non conforme sous 100 %. `C.pct` arrondit **sans changer de
  bande**.
- **Nombres** : `C.nb` (exact, virgule, sans séparateur de milliers — `C.num` les pose dans un champ) et `C.saisie`
  (une saisie relue dans un texte, la règle de saisie du § 4 bis) pour les données ; `C.fr(x, nd)` pour les résultats
  (mm² entiers, cm au mm, contraintes au centième…) ; `C.qte(x, unité, nd)` pour un nombre suivi de son unité.
  Unités toujours écrites ; indices en `<sub>` (`C.symb_math`).
- **Icônes** : `C.icon(nom)` (Lucide, `api_web/icones.py`).

### 4 bis. Les règles des nombres, et les briques ajoutées le 07/11/2026 (un exemple chacune)

**L'arrondi est celui des formules des moteurs** (`acier.formats.F`, c'est-à-dire `acier.js.to_fixed`) : **demi vers
l'extérieur**, sur la valeur binaire exacte du nombre. `C.fr`, `C.nb`, `C.pct`, `C.qte` et `C.num(entier=True)` le
suivent tous ; la règle est appelée, pas recopiée. Un tableau et la formule voisine écrivent donc le même chiffre.
Jamais de « -0 ». Un nombre de numpy (`numpy.int64`, `numpy.float32`) s'écrit comme un nombre Python.

```python
C.fr(490.5, 0)        # « 491 »  (l'ancien arrondi au pair écrivait « 490 » à côté de « 491 » dans la formule)
C.fr(-490.5, 0)       # « −491 » (vers l'extérieur, pas vers +∞ ; le signe est « − », ci-dessous)
C.fr(2.675, 2)        # « 2,67 » : 2,675 vaut 2,67499… en binaire — le moteur écrit la même chose
C.fr(1234567.891, 2)  # « 1 234 567,89 » (espace fine insécable entre les milliers)
C.fr(-0.04, 1)        # « 0,0 », jamais « -0,0 » ; C.fr(None) = C.fr(nan) = « — »
C.nb(210000, 0)       # « 210000 » (seuls les zéros APRÈS la virgule s'ôtent ; c'était « 21 »)
C.nb(0.5, 0)          # « 1 » (plantait)
C.pct(0.635)          # 64 ; C.pct(-0.025) = -3 ; la bande de couleur est toujours gardée (94,98 % → 94)
```

**La règle de SAISIE (lot DH, 16/12/2026).** Une valeur SAISIE se relit telle que l'état la GARDE — dans un texte comme
dans son champ ; un nombre CALCULÉ garde la règle d'un résultat (`C.fr`). Elle vit dans `api_web/commun.py` (hors
version : c'est l'habillage des champs et des textes, comme `C.nb` et `C.fr`) :

- `C.saisie(x, nd, dec)` écrit la valeur gardée avec AU MOINS `nd` décimales (le style « 6,00 m »), plus si la saisie en
  a, jusqu'à `dec` (demi vers l'extérieur au-delà), jamais moins. C'est `C.nb` avec un minimum, et les milliers séparés
  comme `C.fr` les sépare — décision du 17/12/2026 : un effort saisi de 1 000 kN ou plus s'écrit comme la résistance de sa
  ligne (« 1 234,5 », jamais « 1234,5 » à côté de « 1 835,0 ») ; jamais « -0 ». Un champ garde les siens (`C.num`).
- `C.metres(x)` (décision du 17/12/2026, le choix de profilé) : TOUTE abscisse ou longueur en mètres que le module écrit
  (note, écran, dessin) — l'écriture de la saisie (`C.saisie(x, 2, 3)`) quand la valeur tombe sur le millimètre (une
  saisie, et ce qui s'en déduit exactement : un appui, un maintien, une borne de charge, le bout d'un débord, un tronçon,
  L_d), deux décimales sinon (une position calculée : un extrême, une racine, une fraction de portée). « x = 6,13 m » ne
  s'écrit plus à côté de « L = 6,125 m » ; « x = 2,22 m » d'un extrême reste. Le moteur, qui n'importe pas l'écran, en a
  une COPIE NOMMÉE pour ses hypothèses (`acier/barre/longueurs.metres` : « L_d = 3,125 m », « tronçon de 3,125 m »,
  « Charge à 5,005 m »), liée valeur par valeur par `tests/test_api_web_ecritures.py` § 1 bis.
- `C.num`, le CHAMP, ne montre jamais moins de décimales que la valeur gardée, jusqu'à six (`C.DECIMALES_CHAMP`) : son
  `dec` n'en retire plus. 200,5 tapé dans le champ s_s du choix de profilé (`dec=0`) se montrait « 201 » : la valeur
  gardée, 200,5, n'était écrite nulle part. Une valeur CALCULÉE posée dans un champ est arrondie dès sa source (le module
  la garde arrondie) : le champ la montre telle que le module l'arrondit — la limite du Générateur SAF, gardée en kg/cm²
  et montrée dans l'unité choisie à nd + 3 décimales, se lit « 49,0333 » kPa pour 0,5 kg/cm² (avant : « 49,033 », coupée
  par `dec`) ; une saisie se GARDE telle que tapée (le Générateur SAF gardait l'enrobage arrondi au dixième de
  millimètre, `api_web/saf.py` : 5,125 cm tapé restait 5,12). Décision du 17/12/2026 : la limite convertie GARDE ces
  décimales (« 49,0333 kPa », pas « 49,03 ») — c'est la valeur que le module garde et que la règle de saisie montre ;
  l'arrondir à deux décimales changerait la donnée de l'utilisateur (49,03 kPa relu donne 0,49997 kg/cm², non plus 0,5) et
  casserait l'aller-retour des unités.
- **L'écrivain « comme saisi » vit dans le MOTEUR** (lot DH, étape 4, T1 ; décision du bureau du 19/12/2026) :
  `acier/ecriture.py` — `saisie(x, nd=0, dec=3)` (au moins `nd` décimales, plus si la saisie en a, `dec` au plus, milliers
  fins, signe « − »), `decimales(x, nd=0, dec=3)` (combien `saisie` en écrit), `signe(s)`, `MOINS`, `FINE`. Les soudures
  (`acier/soudures/affichage.decimales_saisie`) et les fondations de grue (`beton/fondation_grue/ecriture.decimales_saisie`)
  l'APPELLENT (sortie identique à l'octet, 18 027 valeurs × 6 nd). `C.saisie` et `C._signe` en sont des COPIES NOMMÉES :
  `commun.py` est hors version, et importer un fichier du moteur le ferait entrer dans l'empreinte de TOUS les modules ;
  `tests/test_api_web_ecritures.py` § 1 ter les lie valeur par valeur (environ 7 000 valeurs × nd 0 à 4 × dec 0, 1, 2, 3,
  6) et prouve que les deux appelants appellent. Un message du moteur qui écrit un nombre sans règle de saisie garde
  `acier.formats.nb` (appelé, jamais modifié), la copie nommée de `C._nb` (sans le signe « − », tests/test_api_web_assemblages.py
  § 14) ; la copie des mètres du choix de profilé (`acier/barre/longueurs.metres`, ci-dessus) pose son signe par
  `acier.ecriture.signe`.
- **Un champ ENTIER refuse une décimale** (audit du 23/12/2026, BETO-06) : la page (`valeurSaisie` de `js/commun.js`,
  `data-sorte="entier"` : « Valeur refusée : « 2,5 » — un nombre entier est attendu »), pour tous les modules et aux trois
  formats ; et l'écran du module, qui ne l'arrondit plus (poutre : barres et latérales ; garde-corps : ancrages par rangée,
  lisses, tronçons) mais laisse son moteur la refuser en nommant le champ, l'état intact. « 2,5 » barres en devenaient 2
  sans un mot. Contrôles : `tests/test_site_js.py` § 5 quater bis, `tests/test_audit2_poutre.py` (chaque champ entier des
  écrans du béton armé et du garde-corps).
- **Le signe moins s'écrit « − »** (U+2212 ; lot DH, étape 4, T2 ; décision du bureau du 19/12/2026), jamais le trait
  d'union, jamais « −0 » : `C.fr`, `C.nb`, `C.saisie`, `C.metres` (et, dans le moteur, `acier.ecriture.saisie`,
  `longueurs.metres`, `affichage.signe` des soudures, qui appelle `acier.ecriture.signe`). Un CHAMP n'en reçoit jamais :
  `C.num` et sa valeur (`C._nb`, `C._saisie_seule`), les attributs `value`, `data-*` et les coordonnées sont lus par des
  machines et gardent « - » (1 316 réponses du routeur sondées : aucun « − » dans un attribut). Chaque LECTEUR lit les
  deux, un cas de test chacun : `C.lire_nombre` et `C.lire_auto` (tests/test_api_web_ecritures.py), `valeurSaisie` de
  `js/commun.js` (tests/test_site_js.py), le refus des pas de la dalle (`api_web/dalle.saisi`, qui plantait sur « −20 »),
  `lireNombre` de l'éditeur de sections, `soudures.js` et `pave.js` (qui le lisaient déjà). Seuls des négatifs changent
  d'écriture, aucun calcul ne change ; les photos de référence des assemblages, du plancher, du SAF, du sol, de la poutre
  et de la dalle sont regelées (le harnais suit). Le motif « signe moins au trait d'union » n'entre aux juges (notes,
  garde du point de l'écran) qu'au Traitement, quand chaque module écrit « − ».
- **Trois champs ADDITIFS** (lot DH, étape 4, T3), chacun sans effet tant qu'on ne le remplit pas (sortie identique à
  l'octet, empreintes figées à cd0250f dans `tests/test_champs_additifs.py`) : une ligne de `C.selecteur` peut porter
  `libelle`, le texte MONTRÉ (`data-choix` garde la clé `nom`) ; la bande d'`api_web/etabli_compact.py` (`entete`)
  accepte une valeur déjà écrite (un texte, échappé tel quel ; un nombre s'écrit toujours `C.fr(v, nd)`) ; le kit de
  dessin des doubles cornières (`schemas.Feuille.valeur`) écrit `d["ecrit"]` dans `dim` et `tag` quand il est donné.
- **Une grandeur, UNE écriture par écran** (lot DH, étape 5 ; décision du bureau du 23/12/2026). La même grandeur — même
  symbole, même unité, même valeur — s'écrit d'une seule façon dans les données, les résultats, les vues, les dessins et les
  fenêtres d'un écran. Une SAISIE s'écrit partout avec les décimales de SON champ, plus celles qu'on a tapées : le champ les
  reçoit par `C.num(…, nd=2)`, le texte par `C.saisie(x, 2)` — le même `nd` (« q_h 0,50 kN/m », « L = 4,00 m », « R = 52,50 kN »,
  un effort en kN ou en kN·m sans décimale ajoutée, γ_M à deux décimales dans les assemblages, à une dans le flambement). Un
  symbole garde son indice, une unité son écriture (« kN·m », « N/mm² »). Une valeur CALCULÉE n'a jamais les décimales d'une
  saisie : un résultat s'écrit avec celles de son unité (`C.dec_resultat(x, nd)` en ôte une quand la valeur est grande :
  « 18,96 kg/m », non « 18,964 ») ; le terme d'une formule garde celles qu'il faut pour refaire le calcul.
  Un champ a UN écrivain, `C.valeur_champ(valeur, dec, entier, nd)` : `C.num` et les champs des bibliothèques l'appellent.
  `tests/test_ecritures_ecran.py` relit chaque pas des cas de référence et les bibliothèques, et rougit ; ses exceptions sont
  NOMMÉES (docs/TESTS.md).
- **Les symboles d'un texte** : `C.phrase(t)` pose dans la page une PHRASE du moteur (une hypothèse, un avertissement, la règle
  d'une valeur), échappée, chaque symbole avec son indice — qu'il y soit écrit « V_ELS » ou « VEd ». Elle est faite de
  `C.indices(t)` (la notation des moteurs de l'acier, « fub/γM2 » → « f_ub/γ_M2 » ; un jeu FERMÉ de symboles, `C.SYMBOLES`,
  plus ceux que leur forme dit : aucun mot français, sigle, nuance ni unité n'y passe) puis de `C.symb_math(t)`. Un texte
  TAPÉ par l'utilisateur ne passe jamais par elle : `C.esc`. `C.milliers(t)` groupe les milliers d'un texte du moteur
  (« 11144,5 MPa » → « 11 144,5 MPa »), jamais un numéro de norme, une désignation, une date ni une édition (« mai 2018 »,
  « Ergon 2018 ») ; `C.terme_fx(t)`, qui sépare aussi par « ; » les arguments d'un min() ou d'un max()
  (`C.arguments` : la virgule est décimale), écrit ainsi chaque morceau d'une ligne de calcul (« 0,04 × 1 000 × 200 = 8 000 mm² » :
  « 1000 » s'y lisait à côté de « 8 000 »).
- **Ni « le moteur », ni un nom de fichier, ni un texte de Python là où l'utilisateur lit** : l'écran nomme la chose (« le calcul des
  dalles », « la liste du bureau »). Un mauvais fichier choisi — un PDF, une photo, un autre JSON — est refusé par une phrase du site
  (« ce n'est pas un fichier JSON »), jamais par « Expecting value: line 1 column 1 ». `tests/test_reperes_ecrans.py` lit les motifs
  partout et provoque ces refus dans chaque champ de fichier.
- **Un refus répète la saisie telle que tapée** : `acier.ecriture.repete(v)` (moteur), `beton.refus.repete(v)` et
  `bois.poutre.entree.repete(v)` (ses copies nommées, liées par un test) — la virgule, le signe « − », les milliers, jamais
  `repr` ni l'exposant de Python (« 1,23457e+07 »).
- **Un état enregistré hors du millimètre** : une longueur gardée 6,0049 m (avant la règle du millimètre) calcule comme avant ;
  à l'ouverture, l'écran la NOMME (« Longueur enregistrée au-delà du millimètre : portée, 6,0049 m — à ressaisir. ») et
  l'écrit avec ses décimales, jamais arrondie (`C.retenir_hors_mm`, `C.longueurs_a_ressaisir`).
- Ce qu'elle garantit est figé à l'octet par `tests/test_api_web_ecritures.py` — dont les champs relus par le routeur :
  s_s « 201 » → « 200,5 », c « 21 » → « 20,5 », C_d « 1,13 » → « 1,125 », une travée « 6,005 » → « 6,0049 » (choix de
  profilé) ; un niveau « -0,38 » → « -0,375 » (fondations de grue) ; l'enrobage « 5,12 » → « 5,125 » (SAF) ; HSC « 39 » →
  « 38,96 », la voie « 12,3 » → « 12,25 », le grutier « 8,13 » → « 8,125 » (Prix des grues). La garde de classe
  `tests/test_saisies_relues.py` refuse un champ qui ne montre pas la valeur gardée. Un départ EN PLUS (`DEPARTS_EN_PLUS`)
  sonde aussi les champs qu'il pose, à une valeur RONDE (un lieu n'est reconnu que s'il écrit la valeur du départ telle
  quelle : une valeur non ronde, mal écrite là, lui échappe) : la portée d'une barre à une travée, au bandeau de la note
  du choix de profilé, n'était relue depuis aucun départ (constat de relecture du 18/12/2026 ; l'écriture à deux
  décimales remise y rougit).

```python
C.saisie(6, 2, 3)        # « 6,00 »
C.saisie(0.125, 2, 3)    # « 0,125 »
C.saisie(6.005, 2, 3)    # « 6,005 » (deux décimales écrivaient « 6,00 » : la valeur avait l'air ronde)
C.saisie(6.0004, 2, 3)   # « 6,00 »
C.saisie(1234.5, 1, 3)   # « 1 234,5 » (espace fine insécable, comme C.fr)
C.saisie(-0.375, 1, 3)   # « −0,375 » ; le champ de la même valeur : C.num(…, -0.375, …) montre « -0,375 »
C.num(["q_h"], 0.5, "kN/m", nd=2)   # le champ montre « 0,50 », le texte écrit C.saisie(0.5, 2) : « 0,50 »
C.phrase("V_ELS/(d·e), fub ≤ 800 N/mm²")   # « V<sub>ELS</sub>/(d·e), f<sub>ub</sub> ≤ 800 N/mm² »
C.selecteur(role, titre, sous, "", [{"nom": "CHS 88.9x4", "libelle": "CHS 88,9×4", …}], debut, "kg/m")  # montré / clé
C.num(["appuis", "ss"], 200.5, "mm", dec=0)   # le champ montre « 200,5 » (avant : « 201 »)
C.metres(6.125)          # « 6,125 » (une saisie, un appui : « x = 6,13 m » s'écrivait à côté de « L = 6,125 m »)
C.metres(40 / 18)        # « 2,22 » (une position calculée : l'extrême de la console de 4 m)
```

**Le rapport de flèche** (« L/610 », « L/315, L = 2 × 2,00 m », « L/> 100 000 ») s'écrit UNE fois pour tout le site, dans
`api_web/fleche.py` : `rapport_fleche(zone, travées)` (le rapport et sa base), `rapport(n)`, `limite(n)` (une limite de
norme, « L/300 »). Un fichier VERSIONNÉ, et non `commun.py` : le « L/… » est un résultat affiché, il compte dans
l'empreinte de chaque module qui l'écrit (le choix de profilé, le bois ; la bibliothèque « Autres »). Aucun module n'écrit
« L/{…} » lui-même : `tests/test_notation_fleche.py` le refuse ; la règle est dans `docs/site/BIBLIOTHEQUE_AUTRES.md` § 10.

**La règle de place libre des textes d'un dessin** (`rdm/placement.py`, lot DH, K1.1 ; décision du 17/12/2026) — UNE
règle, que chaque dessin importe sans la changer (le choix de profilé à l'écran et dans sa note ; le croquis des soudures).
Un texte ne se pose que sur une place LIBRE : à sa taille FINALE (connue AVANT le placement : plus rien ne change après),
contre tout ce qui est déjà posé, avec un écart lisible — côte à côte, `COTE_A_COTE` (1/6) de la plus petite des deux
tailles ; l'un sur l'autre, `DESSUS` (0,5 pt imprimé) ; en dessous, deux étiquettes se lisent comme un seul mot
(« comprimée27,71 »). Sans place libre, un REFUS NOMMÉ (le texte, chaque essai, ce qui gênait) : l'appelant pose le texte
sur une ligne de plus ou en légende. La largeur d'un texte est fournie par l'APPELANT (la note : la métrique de sa police ;
l'écran : son estimation prudente) — le dessin n'importe pas le kit des notes. Les deux seuils sont des COPIES NOMMÉES de
ceux du juge des dessins des notes (`tests/outils_notes/juge_dessins.py`), liées par `tests/test_placement.py`. L'API est
FIGÉE (18/12/2026) et écrite en tête du fichier : unités du dessin, y vers le bas, `pt` la taille imprimée d'une unité ;
`Placeur(largeur, pt)`, `occuper(boîte)`, `placer(texte, taille, candidats)` → `Place` (vraie) ou `Refus` (faux, `raison`).

```python
P = PL.Placeur(largeur_note, pt=7.0 / 6.0)
p = P.placer("comprimée", 6.2, [(xc, y, "middle"), (xo + 1, y, "start")])
if not p:                                    # aucune place libre : une ligne de plus, jamais une place prise
    p = P.placer("comprimée", 6.2, [(xc, y + 9.5, "middle")])
```

**`C.qte(x, unité, nd=1)`** — la valeur et son unité liées par une espace insécable ; les espaces de l'unité deviennent
insécables aussi. Au téléphone, « 1,380 » et « t / m³ » ne se séparent plus. L'unité est du HTML du module (jamais un
texte saisi).

```python
C.qte(1380.5, "kg/m³")        # « 1 380,5 kg/m³ » (insécable)
C.qte(1.38, "t / m³", 3)      # « 1,380 t / m³ » — aucune espace sécable
C.qte(None, "kN")             # « — »
```

**Les taux** (`C.chip`, `C.ligne_res`) : la jauge est bornée à [0, 100] % (un taux NÉGATIF laisse la jauge vide ; une
largeur CSS négative l'affichait pleine) ; au-delà de 999 %, le taux s'écrit **« > 999 % »** et sa valeur exacte est
au survol (`title`), comme `acier.formats.pct` — un nombre de huit chiffres cassait la pastille. La jauge porte la
couleur de son NIVEAU : chaque classe que l'écran peut poser sur une jauge qui porte un taux a sa règle
« .bar b.<classe> » avec un fond — r, f, p dans la charte (`css/charte.css`) ; « v » (À
vérifier, une ligne LIMITE des fondations de grue) et « c » (une part donnée pour information, l'enrobage d'un essai au
feu) dans `css/site.css`. Décision du 17/12/2026 : la jauge d'une ligne LIMITE se dessinait dans la couleur de sa piste,
invisible. Garde : `tests/test_jauges_couleurs.py` (toutes les classes que `ligne_res` et `ligne_verif` peuvent
recevoir, lues dans le code), et le contrôle FGE-05 du harnais lit la jauge comme l'œil la voit. Sans taux,
`ligne_res` écrit « à compléter », ou le texte neutre du module :

```python
C.ligne_res("Ø12 · e 15", "1 131 mm²/m", None, "c", sans_taux="consultation")   # pas « à compléter »
C.chip(12345678, "r", xl=True)   # <span class="chip xl r" title="12 345 678 %"><small>η</small>&gt; 999 %</span>
C.chip(None, "c")                # « — »
```

**`C.symb_math`** : toutes les lettres grecques (minuscules, majuscules, ϕ ϑ ϵ), la barre combinante (λ̄), une lettre
grecque dans l'indice, ⊥ et ∥ : `C.symb_math("χ_LT · λ̄_LT · M_Rd,θ · σ_⊥")` → χ<sub>LT</sub> · λ̄<sub>LT</sub> ·
M<sub>Rd,θ</sub> · σ<sub>⊥</sub>.

**Un texte TAPÉ se lit tel quel** (27/12/2026). Le nom d'une poutre, d'un sondage, d'un objectif, d'un cas n'est pas un symbole :
« POUTRE_B12 » ne devient pas « POUTRE » et son indice. Qui écrit un texte où un nom tapé peut paraître le NOMME :
`C.symb_math(s, noms=(nom,))`, `C.ligne_verif(nom, …, noms=(nom,))`, `E.entete(…, noms=[…])` — les symboles du moteur à côté de lui gardent
leur indice. Un MESSAGE DE REFUS cite la saisie entre guillemets (« Date illisible « P_12 » ») : ce qui est entre guillemets reste tel
quel, le reste est nommé puis indexé (`C.refus` dans le routeur, `C.refus_html` — la règle que le bandeau de la page copie,
`js/commun.js`, `phrase`). `tests/test_noms_tapes.py` balaie tous les modules : chaque champ de texte reçoit un nom à tiret bas, et rien
de ce que le module rend ne le porte avec un indice.

**`C.verdict_valeur(x, unité, titre, comparaison="", niv="c", nd=1, symbole="", calcul="", classe="")`** — le verdict
d'une valeur qui n'est PAS un pourcentage (kg/m³, mm²…), du même dessin que le verdict d'un taux : la valeur en grand
et l'unité en petit dans la pastille, puis le titre (TEXTE, échappé) et la comparaison (HTML du module). `calcul` : la
fenêtre de calcul que le verdict ouvre. Sa pastille ne se comprime jamais sous une comparaison longue (mesuré dans
Chromium : 164 px tenus pour « 1 380,5 kg/m³ », 114 sans la règle).

```python
C.verdict_valeur(q["kg_m3_majore"], "kg/m³", "Taux d'armature",
                 f"{C.qte(q['masse_acier_majoree'], 'kg')} d'acier pour {C.qte(q['Vc'], 'm³', 3)} de béton", calcul="q")
C.verdict_valeur(x["As"], "mm²/m", f"{b['nom']} · {x['nom']}", f"≥ A<sub>s,req</sub> = {C.qte(b['As_req'], 'mm²/m', 0)}",
                 niv="p", nd=0)
```

**`C.fenetre_calcul(…, colonnes=("Vérification", "Formule", "Valeur", "Limite", "Taux"))`** — les cinq titres du
tableau, pour un module qui ne vérifie pas ; une ligne sans taux (`"taux": None`) porte « — » :

```python
C.fenetre_calcul("q", "Quantitatif", "P1", hyps, lignes, detail,
                 colonnes=("Armature", "Formule", "Masse", "Apport au taux", "Part"))
```

**`C.selecteur(…, etoile="le plus léger qui tient", pastille="taux")`** — `etoile=""` retire la légende ★ du pied,
`pastille=""` retire le « · taux » (ou le remplace : `pastille="part"`) ; une ligne sans taux (`"taux": None`) n'a pas
de pastille :

```python
C.selecteur(role, titre, sous, "", rows, debut, "kg/m³", etoile="", pastille="part")
```

**`C.num(…, auto="auto · 3,5")` — « vide = automatique »** : le champ accepte d'être VIDÉ et montre son texte indicatif
quand il l'est (`valeur` None). Il part comme un texte (l'écran refuse un nombre vide) ; le module le lit par
**`C.lire_auto(valeur)`** : `None` pour un champ vidé (le module prend la valeur automatique), le nombre sinon, et
`ValueError` (message en français, à rendre tel quel) pour tout autre texte. Le contrat commun l'éprouve.

```python
# cadre Données
C.num(base + ["dist"], c["dist"], "cm", auto=f"auto · {C.nb(e_auto)}")
# modifier(etat, chemin, valeur)
try:
    c["dist"] = C.lire_auto(valeur)        # None : l'axe redevient automatique
except ValueError as e:
    return str(e)
```

**État désactivé** de `C.texte`, `C.segments`, `C.case`, `C.zone_texte` (comme `C.num(desactive=True)` et
`C.choix(desactive=True)`) : le champ reste lisible, ne répond plus, et porte la classe `locked` (et le cadenas pour
les champs de texte) ; la feuille du site le montre (segments grisés, le retenu cerclé, curseur interdit, case
estompée — contrôlé dans le navigateur, `verifier_site.js`) :

```python
C.texte(["nom"], d["nom"], desactive=verrouille)
C.segments(["fyk"], d["fyk"], [(n, f"B{n}") for n in EN.NUANCES], desactive=verrouille)
```

**Les blocs THÉMATIQUES de l'établi compact** (cornières, 10/11/2026) — `etabli_compact.bloc(i, …, theme=True)` : un
bloc qui n'est pas celui d'une SECTION de l'élément (« Sections », « Ancrages », « Comparaison ») porte
`data-theme` au lieu de `data-section` ; js/compact.js le laisse toujours visible (un bloc de section ne se montre que
pour la section courante) et le replie comme les autres. Le bouton « tout le calcul » ouvre la fenêtre `s<i>`.

```python
E.bloc(0, "Sections", "ok", "Conforme · 95,8 %", efforts_html, rows, theme=True)
```

**`C.selecteur` : les lignes sans taux et les lignes inactives** (cornières) — une ligne peut porter `etat` (texte : ce
qu'une pastille de sa couleur dit à la place du taux — court, elle fait 52 px : « exclue ») et `inactif` (vrai : la ligne porte
`aria-disabled`, la feuille de l'établi la grise, le parcours ne la choisit pas ; cliquée, le refus du moteur se lit) :

```python
{"nom": "L 20×20×3", "col": "0,88", "taux": None, "niveau": "c", "cur": False, "opt": False, "prop": "…", "etat": "exclue", "inactif": True}
```

Le modèle d'un module compact à blocs thématiques et à lignes d'information « hors verdict » : `api_web/corniere.py`
(`docs/acier/CORNIERE_MOTEUR.md` § 11).

**L'en-tête technique d'une vue du centre** (`etabli_compact.entete`, le propriétaire, 24/11/2026 : « au-dessus du
dessin, le nom de la section, la qualité, c'est tout — trois lignes maximum », la poutre béton armé est le modèle) : la
ligne du titre (le titre en capitales, puis la section et sa qualité — « 75 × 225 mm · C24 épicéa », « L 100×100×10 ·
S355 »), et DEUX lignes de texte au plus en dessous (`LIGNES_ENTETE_MAX`) ; la légende du dessin n'est plus une ligne,
elle est au survol de l'en-tête (`title`). Une troisième ligne est REFUSÉE par le composant (ValueError : c'est le
module qui a trop à dire, et son test le voit). Et chaque ligne est COURTE, pour tenir à côté de la bande des efforts au
PC (1440 px) — une ligne qui se replie en compte deux à l'œil : cornières, « A · en bas · historique (P8) · R 35 kN ·
L 300 mm » ; poutres bois, « g 0,67 · q 0,80 kN/m · A · habitation · service 1 » sous « 75 × 225 · C24 épicéa ·
L 4,00 m ». Figé par `tests/test_api_web_corniere.py` et `tests/test_api_web_bois.py`, regardé sur les captures du
harnais aux trois formats.

**Un VOLET dépliable dans les données** (cornières, révision § 9.7 du 10/11/2026) — un `<details data-volet="k">` natif
posé par le module dans une rubrique (le volet « Détails » de la fiche du catalogue : `corniere._fiche`), replié par
défaut (le moteur ne l'ouvre jamais). `js/etabli.js` garde son état d'ouverture d'un calcul à l'autre — le cadre Données
est refait à chaque saisie — et pour la session (`sessionStorage`, clé `stab.volets.<module>`, comme les rubriques
`stab.sec.<module>`) : « toggle » écouté à la capture, l'état reposé après chaque `afficherDonnees`. La feuille :
`.et-volet` (bloc délimité « cornières, révision § 9 » en fin de `css/etabli.css`, sommaire à 44 px au doigt). Un module qui
en veut un pose `<details class="et-volet" data-volet="<clé>"><summary>…</summary>…</details>` ; une clé différente par volet.

### 4 ter. Télécharger un fichier propre au module (le JSON de l'écran Streamlit, un tableau CSV…)

Le bouton : **`C.bouton_telecharger(quoi, libellé, icone="download")`** →
`<button type="button" class="btn sm" data-telecharger="<quoi>">icône + libellé</button>` (tout échappé). L'écran
envoie `{"module", "action": "telecharger", "etat", "quoi"}` ; le routeur appelle la fonction du module

```python
def telecharger(etat, quoi) -> dict | None:       # etat : déjà normalisé (normaliser)
    if quoi == "json":
        return {"nom": C.nom_fichier(etat["elements"][etat["actif"]]["nom"], "json"),   # un nom SÛR tiré d'un nom saisi
                "type": "application/json",
                "texte": json.dumps(etat_streamlit(etat), ensure_ascii=False, indent=2)}
    return None                                    # « quoi » inconnu (ou lever ValueError("message en français"))
```

et répond `{"ok": true, "fichier": {"nom", "type", "texte"}}`, ou `{"ok": false, "erreur": "<message en français>"}`
— jamais une exception — quand le module n'a pas de `telecharger`, que `quoi` est inconnu, que le nom est absurde
(vide, plus de 120 caractères, « / », « \ », « .. », caractère de contrôle ou invisible — l'inversion du sens
d'écriture U+202E, une marque de sens, un séparateur de ligne), que le type n'est pas `application/json`,
`text/csv` ou `text/plain`, ou que le texte dépasse 5 Mo (UTF-8). Les règles sont `C.refus_fichier` ;
`C.nom_fichier(nom saisi, extension)` rend toujours un nom qui les passe (« Poutre P1/2 : RDC » → « Poutre P1-2 -
RDC.json »). Le contrat commun exige que **chaque bouton annoncé rende un fichier valide** (et un JSON qui se relit).

### 4 quater. Importer la météo d'un lieu (Open-Meteo), à la demande

Le bouton : **`C.bouton_meteo(chemin, libellé, plan, petit=False)`** → `<button class="btn meteo" data-meteo="<plan,
JSON échappé>" data-meteo-chemin="<chemin>">`. Le **plan** vient du moteur (`beton/maturite/meteo.plan(lieu, début, fin,
aujourd'hui, horaire=False, position=None)`) : le lieu à géocoder (ou sa position), les plages de dates de l'archive et
des prévisions, les variables. Un plan impossible (`{"erreur": "…"}` : pas de lieu, dates hors de portée…) grise le
bouton et écrit le message dessous.

Au clic, `js/meteo.js` fait les appels — vers les trois adresses d'Open-Meteo et elles seules, paramètres filtrés et
encodés — puis l'écran envoie `{"action": "modifier", "chemin": <chemin>, "valeur": {"lieu", "plan", "geocodage",
"reponses"}}` : les réponses BRUTES. Le module les relit avec le moteur (`meteo.lire_geocodage`, `lire_journalier`,
`lire_horaire` ; le plan reçu doit être celui qu'il recalcule, sinon « lieu ou dates modifiés pendant la récupération »)
et les **garde dans la note** (`meteo.enregistrement` ; relu strictement par `meteo.normaliser`) : la note recalcule
ensuite hors ligne. Un refus rend un message, la note intacte. Le modèle : `api_web/age.py` (`_importer_meteo`).

Une note à **plusieurs éléments** : le plan du bouton porte le **rang de l'élément** (`age.py` : `_marque`, clé
`coulage`), et le module refuse une récupération revenue alors qu'un autre élément est ouvert — l'écran envoie
« modifier » à l'élément OUVERT au retour, pas à celui du clic (une copie, même lieu et mêmes dates, y perdait ses
corrections à la main). `js/meteo.js` ne lit pas une réponse de plus de 5 Mo.

```python
p = MT.plan(c["temperature"]["lieu"], debut, fin, aujourdhui())        # ValueError → {"erreur": str(e)}
s += C.bouton_meteo(["temperature", "meteo"], "Récupérer la météo", p)
```

### 4 quinquies. La note PDF d'un module sur le site (09/11/2026)

Décision de l'ingénieur du 09/11/2026 : les notes PDF de Streamlit passent sur le site, et elles disent **les chiffres
du site**. La note n'est JAMAIS réécrite : c'est le générateur validé de Streamlit qui la fait, dans le navigateur
(Pyodide, reportlab en Python pur), sur le résultat que l'écran du site affiche. Le module rend
`telecharger(etat, quoi, infos)` pour `quoi = "note_pdf"` (`{"nom", "type": "application/pdf", "base64"}` ;
`infos` = le nom, le chantier, l'indice et la date de la note) ; le bouton « Note PDF » du ruban s'allume quand la clé
du module est dans `site/web/construire.NOTE_PDF`, et le paquet de la note (`moteur/note.zip`, chargé à la première
note) porte ce que le générateur charge. Modèles : `api_web/note_poutre.py` (poutre), `api_web/note_assemblages.py`.

**Le branchement (intégration du 09/11/2026)** — `NOTE_PDF` = poutre, dalle, garde-corps, soudures, charges sur
plancher, assemblages — et, depuis l'intégration du 10/11/2026, les cornières d'appui (`api_web/note_corniere.py`,
`docs/acier/CORNIERE_MOTEUR.md` § 12 ; sa note riche : deux cornières, A historique avec R_ELU saisie et largeur d'appui,
puis B avec l'ancrage à Y = 45) — et, depuis le 11/11/2026, les fondations de grues (`api_web/note_fondation_grue.py`,
`docs/beton/FONDATIONS_GRUE.md` § 6 : le générateur et sa plomberie sont dans `api_web`, donc dans le paquet du moteur ;
le paquet de la note n'a AUCUN fichier de plus à recevoir, et la note ne charge pas numpy ; sa note riche : trois
fondations — Greenwood avec une paroi de pieux sécants, un second groupe de barres et un septième cas ; la variante
4 pieux avec un pieu PAS OK ; la variante 8 pieux) — et, depuis le 14/11/2026, les barres en acier du module « Choix de
profilé » (`api_web/note_profil.py`, `docs/acier/BARRES_ACIER.md` § 9 : la planche des notes Poutre et Dalle, dans
`api_web` elle aussi ; sa note riche : une barre chargée aux deux méthodes, un poteau comprimé et fléchi en tube
rectangulaire, une poutre continue à l'Eurocode seul ; depuis le lot 4, chaque planche porte aussi le bloc de l'âme et de
ses raidisseurs — EN 1993-1-5 — ; depuis le lot C, les deux méthodes sont toujours calculées et la note imprime son
OPTION : les deux, la méthode ELS seule ou l'Eurocode 3 seul, `BARRES_ACIER.md` § 9.4) — et, depuis le 24/11/2026, les
poutres bois (`api_web/note_bois.py`, `docs/bois/POUTRE_BOIS_MOTEUR.md` § 10 : le générateur `bois/poutre/note.py` est dans
le paquet du MOTEUR — `bois` est un paquet empaqueté entier —, le paquet de la note n'a aucun fichier de plus à recevoir et
la note ne charge pas numpy ; sa note riche : trois poutres — une solive C24 en charges surfaciques, un linteau en chêne
D30 maintenu aux appuis qui ne tient pas, une poutre GL28c sur mesure entretoisée avec contre-flèche) — et, le
30/12/2026, les deux premières notes que l'ancienne application n'avait pas : le taux d'armature (`api_web/note_taux.py`,
`docs/beton/TAUX_ARMATURE_MOTEUR.md` § 12) et la maturité du béton (`api_web/note_age.py`,
`docs/beton/MATURITE_MOTEUR.md` § 12) — et, le 31/12/2026, les six dernières : le flambement, la rigidité du sol,
l'enrobage, le tableau des armatures, le catalogue des profilés et les données béton. **Les vingt modules ont donc leur
note** : `NOTE_PDF` est la liste de `NOTES_RELEVE`, et un module neuf arrive avec les deux. Il tient en trois points,
chacun prouvé :

- **Le bouton** : `construire.boutons_note_pdf` est UN composant posé aux trois emplacements (barre du haut du PC et de
  la tablette, menu ⋯ et barre du bas du téléphone) par `page_module`, pour TOUTE page d'établi, compacte ou non (avant,
  seul `compact()` l'allumait : le garde-corps, les soudures, le plancher et les assemblages restaient grisés).
  *31/12/2026 : chaque module fait sa note, le bouton n'est plus jamais grisé — ni l'attribut `data-note-pdf` de la page,
  ni l'état « bientôt » n'existent encore.* `tests/test_site_web.py` le contrôle sur chaque page.
- **Le paquet de la note** (`moteur/note.zip`) est RELEVÉ : pour chaque module de `NOTE_PDF`, une vraie note « riche »
  (`construire.NOTES_RELEVE` : plusieurs éléments, les chemins rares — les deux types de dalle, les huit configurations
  d'assemblage et le pied de poteau dans ses deux modes…) est demandée au routeur, comme le fait le navigateur, dans un
  sous-processus où fontTools, le Pillow réel, les accélérateurs C de reportlab, streamlit, matplotlib, pandas, scipy et
  pymupdf sont refusés et où ne se lisent que les six polices du paquet. Le paquet porte les fichiers du dépôt qu'elles
  chargent HORS du paquet du moteur (le travailleur déballe les deux au même endroit, `/moteur`), tout `ndc_pdf/`,
  reportlab relevé, les polices, le Pillow factice ; il est reproductible. Mesuré au 09/11/2026 : 104 fichiers,
  2,19 Mo (2,07 Mo avant, poutre seule) ; en plus de la poutre : `modules/export_pdf_dalle.py`, `modules/treillis.py`,
  les huit `note.py` des assemblages, `note_kit.py`, `rapport.py` des doubles cornières, `acier/rapport_projet.py`,
  `acier/garde_corps/{note,methode}.py`, `acier/soudures/note.py`, `plancher/charges/{note,peintre}.py` — exactement
  les fichiers que les lots avaient déclarés ; aucun fichier de reportlab ni police de plus. Mesuré au 10/11/2026, les
  cornières ajoutées : 107 fichiers, 2,22 Mo — en plus, `acier/corniere/{note,formules,methode}.py`, exactement ce que
  `note_corniere.FICHIERS` déclare (son quatrième fichier, `rapport.py` des doubles cornières, y était déjà) ; aucun
  fichier de reportlab ni police de plus. **numpy** : les notes du garde-corps, des soudures, du plancher et des
  cornières (le catalogue des profilés) le chargent (leur écran aussi : `avec_numpy`) ; le manifeste les nomme
  (`note.avec_numpy`) et le travailleur charge numpy AVANT leur note. Preuve : `tests/test_site_web.py` § 2 bis — le
  paquet est celui que le générateur écrit, il ne répète rien du paquet du moteur, et, déballé SEUL avec le paquet du
  moteur (sans le dépôt, reportlab et Pillow pris dans les paquets), il fait la note de chaque module, au même texte
  page à page que celle du dépôt (mutation : sans les générateurs de `modules/`, la poutre et la dalle rougissent).
- **Le vrai navigateur** : `verifier_site.js`, filtre « note_pdf » (un morceau par module, `note_pdf:<clé>`) — pour
  chaque module, au PC (1440), à la tablette (1024) et au téléphone (iPhone 13), la note riche semée dans le
  navigateur, le bouton mesuré visible et actif, le clic, le téléchargement (%PDF-, pages par pdfinfo), le NOM de chaque
  élément et les chiffres que l'écran montre (taux de la liste, η de tête, h_min et A_s du béton armé) retrouvés dans le
  texte du PDF, aucune erreur JavaScript. Le chip du verdict arrondit η à l'unité (`commun.pct`) ; une note qui imprime
  η à la décimale (les cornières, « η max 144,3 % » sous un chip « 144 % ») le porte à la précision du chip : son η max
  est à moins d'une unité du chip (intégration du 10/11/2026 — le harnais exigeait la chaîne du chip, écrite pour des
  notes qui impriment des taux entiers). Préparation mesurée le 09/11/2026 (du clic au téléchargement) : 1,2 à 1,7 s
  (poutre, dalle, soudures, plancher), 2,3 à 2,7 s (garde-corps), 4,7 à 5,5 s (assemblages, 8 assemblages, 18 pages) ;
  le 10/11/2026, cornières (2 cornières, 5 pages) : 2,0 à 2,2 s ; le 24/11/2026, poutres bois (3 poutres, 4 pages) :
  1,1 à 1,2 s.

**Une note NEUVE** (30/12/2026) : le module écrit ses planches comme des données — `sections(etat)` rend, pour chaque
élément, le titre, le dessin et les données du panneau de gauche, puis les blocs du calcul — et `ndc_pdf/figures.py`
(`PlancheAFigures`) les compose : les blocs de toute la largeur en tête (`larges`), les autres en deux colonnes, des
FIGURES dans les colonnes, une page de suite quand il le faut. Un titre ne reste jamais seul en bas d'une colonne ; un
bloc qui le demande (`entier`) ne se coupe pas ; un titre trop long rétrécit. Les formules et les nombres sont ceux du
moteur, écrits par les fonctions de l'écran : la note ne calcule rien. Trois notes la partagent : le Générateur SAF, le
taux d'armature, la maturité.

**Les six dernières, un seul gabarit** (31/12/2026, `api_web/note_planches.py`) : ce que ces notes ont en commun — la
garde, le récapitulatif quand il en faut un, une planche par élément, le refus « rien à imprimer », la case marquée d'un
tableau — est écrit une fois ; un module n'écrit que ses blocs (68 à 214 lignes). `commun.telecharger_note` branche le
bouton en une ligne. Trois règles :

- **un module de consultation n'a ni verdict ni pourcentage** : le catalogue, les données béton et l'enrobage impriment
  des valeurs, leur tableau avec la case lue marquée, et d'où elles viennent ;
- **un dessin est celui de l'écran**, resserré sur ce qu'il montre (`F.nue`, `ndc_pdf/figures.py`) : aucun texte sous
  6 pt une fois imprimé (`juge_dessins.PLUS_PETIT`) ;
- **ce qui ne s'imprime pas le dit** : une recherche sans profilé, une consultation dont les tableaux manquent.

**Modules « à cas »** (`api_web/note_cas.py`) : pour un module dont la note est
faite de CAS et dont l'état du site EST l'état du moteur, `telecharger(etat, "note_pdf", infos)` rend
`note_cas.fichier(NOTE, etat, infos)` (`api_web/note_cas.py`) : le générateur validé n'est pas réécrit ; un cas seul,
c'est `generer_note` telle quelle ; plusieurs cas, ses pages (`Note`, `Methode`) posées l'une après l'autre dans UN
document du kit `ndc_pdf`, chaque cas dans la mise en page que le générateur choisit (soudures, plancher : deux copies
nommées, liées par les tests ; garde-corps : sa propre `mise_en_page` et son `poser`, sans copie — texte de chaque page =
celui du cas seul). Une note qui déborde encore est refusée, jamais tronquée, avec la vraie cause (la mise en page du
générateur pour la configuration du cas, pas un texte saisi). Garde-corps : mesuré le 09/11/2026, 86 des 240 états d'une
grille du garde-corps débordaient dans le générateur validé (toute forme L ou U avec « Cumuler qh et qv » sauf fixation
scellée, L ou U à montant soudé…) et étaient refusés — depuis le lot PDF-fix (09/11/2026), le générateur leur donne une
**page de suite** (ci-dessous) : plus aucun refus sur la grille (`tests/test_note_garde_corps_grille.py`). Soudures : 2
états sur 56 d'une grille (C6 en quatre tronçons, Eurocode, 7 pt) restent refusés (non traité : pas de page de suite dans
ce générateur). L'identification : TOUJOURS la note du site (projet = chantier, à défaut le nom ; partie = le nom s'il y a
un chantier, sinon le titre du module ; indice ; date). `NOTE.fichiers` : ce que la note charge en plus de l'écran (le
paquet de la note les embarque). Le bouton « Note PDF » de la page s'allume par `construire.NOTE_PDF`.

- **Garde-corps** (`acier/garde_corps/note.py`) : TOUTE la note, deux pages par garde-corps (calcul : hypothèses, quatre
  charges, montant, main courante, remplissage, ancrage avec formules développées, récapitulatif ; détails : platine,
  tableau des montants, section, soudure, méthode) — et une **page de suite** (page 3, « SUITE DE LA PAGE 1 / 2 ») quand
  une colonne ne tient pas même en taille réduite : les blocs du bas de la colonne qui déborde y passent un à un
  (sur la grille : le récapitulatif de la page 1, la section et la bibliothèque de la page 2), la colonne d'origine le
  dit (« Suite p. 3 : récapitulatif. »), la numérotation des blocs ne change pas. Une note qui tient en deux pages ne
  change pas d'un caractère (preuve : la grille figée avant le changement, `tests/ref_note_garde_corps_grille.json`) ;
  aucun contenu perdu ni doublé (un espion du contenu posé). L'écran Streamlit en profite (même générateur) : ses notes
  sortaient tronquées sans un mot (le récapitulatif sur la conclusion, la bibliothèque sous le cartouche et hors de la
  page) — son bouton ne dit plus « 2 pages ». Identification : la note du site seule. Prouvé par
  `tests/test_note_garde_corps.py` et `tests/test_note_garde_corps_grille.py`.
- **Soudures** (`acier/soudures/note.py`) : TOUTE la note, deux pages par cas (dessins, gorge, cordons, efforts,
  vérification au point gouvernant avec les formules de la méthode choisie ; méthode et détail) — sans les trois
  lectures indicatives des autres méthodes que l'écran montre ; identification : la note du site (les champs
  « Identification de la note » ont quitté l'écran). Prouvé par `tests/test_note_soudures.py`.
- **Charges sur plancher** (`plancher/charges/note.py`) : TOUTE la note, deux pages par cas (plan, coupe, éléments,
  charges, vérifications, conclusion ; méthode et détail) ; un cas que le moteur ne construit pas arrête la note avec le
  message de l'écran ; identification : la note du site (les champs de chaque cas ont quitté l'écran). Prouvé par
  `tests/test_note_plancher.py`.

Écarts MESURÉS entre l'écran et la note (rapportés, non corrigés : la note est le générateur validé, et un seuil ne
change pas sans décision de l'ingénieur) — l'arrondi d'un taux en bord de bande (écran 94 % / 101 %, note 95 % / 100 %
pour 94,57 % / 100,009 %) ; le SEUIL D'ATTENTION : l'écran du site suit le code couleur du bureau (décision GC10 : rouge
au-dessus de 100 %, vert foncé de 95 à 100 %, vert pâle en dessous — `membres.statut`, 0,95 / 1,0), les notes des
soudures et du plancher le seuil de leur moteur, 0,85 (`acier/soudures/etat.SEUIL_ATTENTION`,
`plancher/charges/parametres.seuil_attention`, celui de Streamlit). Mesuré le 09/11/2026 (lot PDF-fix, mêmes états à
l'écran et dans la note) : soudures C3 Eurocode, taux affiché 89 %, 93 %, 94 % → écran vert pâle « Conforme », note
« CONFORME · ATTENTION » (pastille ocre) ; 97 %, 99 % → écran vert foncé, note « ATTENTION » (accord) ; 83 %, 85 % →
accord (« CONFORME ») ; plancher (hourdis, V_Rd de 100, 95 kN) 86 %, 91 % → écran vert pâle, note « ATTENTION » ; 96 %
→ accord. Dans la note des soudures, le tableau des cordons colore encore autrement : vert jusqu'à 70 %, ocre jusqu'à
100 % (`acier/soudures/note.py`, ligne des cordons). À trancher par l'ingénieur (aligner les notes sur GC10, ou le dire
dans la note).

**L'INDICE a une seule source** (lot PDF-fix, 09/11/2026 ; relecture du 09/11 : le PDF des soudures et du plancher
disait « indice 0 » sous une note B) : l'identification imprimée — nom, chantier, indice, date — est TOUJOURS celle de
la note du site, pour les six modules (`api_web/note_cas.infos_du_cas`, `note_poutre.fichier`, `note_dalle.fichier`,
`note_assemblages.infos_projet`). Les champs « Identification de la note » des soudures et du plancher ont quitté l'écran
du site (une phrase dit d'où vient l'identification : `note_cas.AIDE_IDENTIFICATION`) ; l'état les garde pour
l'aller-retour avec Streamlit, ils ne s'impriment plus. Assemblages : sans nom ni chantier, le projet est « Assemblages »
(jamais le « Projet » saisi dans un assemblage) et l'indice par défaut « A » (était « 0 »). Prouvé par
`tests/test_note_identification.py` : pour chaque module, une note d'indice C au nom et au chantier piégés (accents,
guillemets, « & ») — pdftotext les retrouve exactement en garde, en en-tête de chaque élément et au cartouche ; jamais
« indice 0 ». Reste dans l'écran des assemblages (non traité, à trancher) : les champs « Projet » et « Date » du
cartouche d'un assemblage, que la note PDF n'imprime pas (la note du site passe devant, comme avant ; Streamlit les cache
dans un projet) — ils servent encore à la « note texte » de l'écran.

**Assemblages métalliques** (`api_web/note_assemblages.py`) : la note du site est le **rapport de projet** de l'écran
Streamlit (`acier/rapport_projet.py`), pour TOUTE la note — une garde avec sommaire (une ligne par assemblage, sa
pastille d'état, sa page), le récapitulatif (repère, configuration, profilés, efforts, η max, vérification
dimensionnante, état), puis la note de deux pages de CHAQUE assemblage, faite par son générateur
(`acier/assemblages/<famille>/<configuration>/note.py` ; le pied de poteau aiguille lui-même vers `manuel/note.py`
quand il est calculé à la main), avec un signet par partie. Fichier : « Note de calcul - <nom de la note>.pdf ».

- **Réunir sans pymupdf** : Streamlit met les PDF bout à bout avec pymupdf, absent du navigateur. Le site les réunit en
  Python pur (`api_web/pdf_reunion.py`) : les pages sont recopiées octet pour octet (flux, polices incorporées), seuls
  les numéros d'objets changent. Preuve (`tests/test_note_assemblages.py`) : texte pdftotext et rendu au pixel de
  chaque note seule = ses pages dans le document réuni ; pour une même note, le PDF du site et le rapport de Streamlit
  ont le même texte page à page, les mêmes signets, le même titre, le même auteur.
- **Les chiffres de l'écran** : le taux du récapitulatif est celui de la tête du résultat (le η max du moteur, porté
  au rapport de la pire pince non conforme quand c'est la géométrie qui gouverne — elle est alors nommée), un taux
  hors échelle s'écrit « > 999 % » comme dans la note de l'assemblage ; chaque page d'assemblage dit le η, le verdict,
  les taux des pièces, les efforts, les profilés et les boulons de l'écran (contrôlé sur seize états, sept
  configurations, les deux modes du pied de poteau, la moitié non conformes) — même quand la GÉOMÉTRIE gouverne : le
  bandeau de la note A3, la fin de son récapitulatif (« Taux maximal … — dimensionnant : Géométrie · … »), le
  récapitulatif du site et celui de Streamlit écrivent le taux de l'écran, porté au rapport de la pince en cause, et la
  nomment (relecture NA3 du 13/12/2026 : une seule règle, ``acier/assemblages/taux_assemblage.py`` ; jusque-là, la page
  gardait le η max du MOTEUR — doubles cornières, p1 = 150 mm > 14·t : page « η max 39,7 % », récapitulatif du site
  « 107,1 % »).
- **Refus** : un assemblage « à compléter » (dimension vide), « à corriger » (saisie que l'écran refuse) ou dont le
  calcul est impossible ne part pas dans une note — elle est refusée avec un message qui le nomme (Streamlit
  calculait les deux premiers en silence et posait une page « calcul impossible » pour le troisième).
- **Les informations de la garde** : chantier → PROJET (à défaut le nom de la note), nom de la note → PARTIE quand un
  chantier est donné, indice, date ; chaque note d'assemblage porte « partie · repère » et sa visserie
  (`rapport_projet.infos_note`).
- **Ce que la note charge dans le navigateur** (relevé par `tests/test_note_assemblages.py` § 7, refusés : fontTools,
  accélérateurs C, streamlit, numpy, matplotlib, pymupdf/fitz, pandas, scipy) : les neuf `note.py`,
  `acier/assemblages/note_kit.py`, `acier/assemblages/poutre_poutre/doubles_cornieres/rapport.py` (son peintre),
  `acier/rapport_projet.py`, `ndc_pdf/*`, reportlab, le Pillow factice, et les six polices du paquet (Carlito ×3,
  Poppins-Medium, DejaVuSans ×2) ; **pas de numpy**. `note_assemblages.etat_releve()` est la note à rejouer pour le
  relevé (les huit configurations — le joint par éclisses compris, 03/12/2026 — et le pied de poteau dans ses deux
  modes). `acier/rapport_projet.py` charge pymupdf
  dans les deux fonctions qui s'en servent, plus en tête de module (sinon le navigateur ne pouvait pas charger sa garde
  et son récapitulatif ; rapport Streamlit identique avant/après : 16 pages, même texte, mêmes signets).

### 4 sexies. Envoyer l'élément ouvert à un AUTRE module (10/11/2026)

« Détailler dans Taux d'armature » d'une poutre (`docs/site/LOT_Q_QUATRE_MODULES.md` § 6.2). Le module pose un bouton
`<button type="button" data-transmettre="<clé du module de destination>">…</button>` — éteint (`disabled`), avec sa
raison écrite à côté, tant que l'envoi est impossible. L'écran envoie `{"module", "action": "transmettre", "etat",
"vers", "date"}` (`date` : le jour, « JJ/MM/AAAA » — le moteur n'a pas d'horloge) ; le routeur appelle la fonction du module

```python
def transmettre(etat, vers, date="") -> dict:      # etat : déjà normalisé ; « date » : facultatif — le routeur ne la passe
    if vers != "taux":                             # qu'au module qui l'attend, et VIDE si ce n'est pas une date
        raise ValueError("Une poutre ne s'envoie pas vers « … ».")
    …                                              # la conversion : une fonction PURE du moteur de la destination
    return {"module": "taux", "nom": "V1 · taux d'armature", "etat": {...}}   # la note à créer
```

et répond `{"ok": true, "note": {"module", "nom", "etat"}}` — l'état **relu par le module de destination** (son
`normaliser`) : jamais une note que sa page ne saurait pas ouvrir — ou `{"ok": false, "erreur": "<message en
français>"}` (module sans `transmettre`, destination absente ou inconnue, refus du module par `ValueError`, destination
qui refuse l'état, note abîmée) — jamais une exception. L'écran crée la note (même chantier, même dossier, le nom rendu,
une ligne de 120 caractères au plus) et l'ouvre ; **rien n'est écrit dans la note d'origine** (son état n'est pas rendu).
La conversion vit dans le MOTEUR de la destination (`beton/taux/depuis_poutre.convertir`), pas dans `api_web/`.
Contrôles : `tests/test_api_web_commun.py` § 9 ter (la mécanique, avec de faux modules, et six mutations du routeur) ; le
gel (`data-transmettre` est une ACTION relevée : le bouton ne disparaît pas sans qu'une photo rougisse) ; le harnais,
filtre « envoi ».

### 4 septies. Le carnet d'un module, le plan qui se manipule, le .zip (14/11/2026, le Générateur SAF)

**Le carnet** : une liste propre au MODULE (et non à une note) qui vit dans le navigateur —
`localStorage["stab.carnets.v1"]`, `site/web/js/carnet.js` — et sert d'une note à l'autre (les grues enregistrées du
Générateur SAF). Un module qui déclare `CARNET = True` (la page porte alors `data-carnet="1"`, `registre.carnets()`)
reçoit la liste avec chaque requête : le routeur la pose dans `etat["carnet"]` après `normaliser`, le module la lit et
la modifie (`modifier` : « carnet/garder », « carnet/prendre »…), et le routeur rend `mod.lire_carnet(etat.pop("carnet"))`
dans la réponse (`"carnet"`), que la page réécrit. Le carnet n'est **jamais** dans la note : `lire_carnet` relit chaque
entrée (une entrée abîmée est écartée, la liste est bornée).

**Le plan qui se manipule** (`site/web/js/plan.js`, branché par l'établi pour tous les modules) : le moteur écrit dans
son dessin ce que chaque geste règle, et la page ne sait rien d'autre —
`data-plan-glisser` (un objet qui se déplace : chemin, valeurs de départ, échelle, grille, accroches),
`data-plan-tourner` (une poignée de rotation), `data-plan-cote` (une cote qui se tape), `data-plan-clic` (ce qu'un appui
bref règle), `data-plan-sec` (la rubrique qu'un clic ouvre), `data-plan-bord` et `data-plan-fond` (un sommet ajouté) ;
et, depuis le 26/11/2026 (les dessins des assemblages, `api_web/dessin_assemblages.py`) : `data-plan-pk` (le rôle d'un
SÉLECTEUR qu'un appui sur la pièce ouvre) et `data-plan-champ` (le chemin d'un champ des Données : sa rubrique s'ouvre,
au téléphone l'onglet Données vient devant, sa ligne s'éclaire). Ces gestes brefs se font aussi au clavier (Entrée sur
l'objet focalisable) ; au doigt, une cote ou un bouton à moins de 14 px l'emporte sur la pièce touchée — pour les petites
cibles que le dessin déclare boutons (`role="button"` : le plan du Générateur SAF garde son toucher). RÈGLE (R1) : un
dessin ne vise qu'un champ qui EXISTE dans le cadre Données rendu — c'est un raccourci, jamais le seul accès.
Au lâcher, la valeur part en « modifier » ; le moteur la relit (un refus remet l'objet en place) et redessine. Hors du
dessin : `data-agir` (un bouton, un menu ou une case du résultat qui modifie la note), `data-suite` (une suite de
lectures `selecteur` avec barre de progression et « Arrêter » — « Proposer »), `data-reprendre` (choisir une note d'un
AUTRE module de ce navigateur ; son nom et son état partent au chemin donné), `data-plan-volet` (un `<details>` qui reste
ouvert d'un calcul à l'autre). Le détail : l'en-tête de `plan.js`, et `docs/saf/GENERATEUR_SAF.md`.

**Un .zip** : `telecharger` peut rendre `application/zip` (`commun.TYPES_BINAIRES`), en base64 comme un PDF ; un bouton
`data-avec-note="1"` fait d'abord charger le paquet de la note PDF (l'archive la contient).

### 4 octies. Où une ligne de l'écran finit (23/12/2026, lot DH, étape 5)

**La règle est celle des notes** (`ndc_pdf/coupures.py`, K1.1) : une valeur ne se sépare pas de son « = », un nombre de son
unité ou de ce qu'il compte (« 5 montants »), une désignation de son numéro (« § 6.2.5 », « tableau 3.3 ») ; une ligne ne
commence ni par « · » ni par une ponctuation ; aucun mot, aucun nombre n'est coupé en deux. Un groupe plus large que sa boîte se
coupe devant un « = » d'abord, puis à une espace ; une formule d'un seul tenant, en dernier, après un « · » ou un « / ». Avant :
« M<sub>Ed</sub> = » ⏎ « 40,85 kN·m » dans presque toutes les fenêtres de calcul au téléphone, « 5, » ⏎ « 5 cm » dans la dalle.

Trois pièces, et rien à faire dans un module :

- **à la source, la ligne de calcul** : `commun.ligne_fx`, le seul compositeur ; chaque « = » est dans le même morceau que ce qui
  le suit (`.eg`), une ligne de suite commence donc par « = » ;
- **partout ailleurs, un observateur** : `site/web/js/lignes.js`, posé une fois sur la page par `js/app.js`. Il MESURE d'abord : une
  boîte dont les lignes finissent bien garde son texte à l'octet près ; pour les autres il écrit des insécables (U+00A0) là où
  la règle interdit de couper, un gluon sans largeur (U+2060) après le trait d'un mot que le navigateur coupait, une césure sans
  largeur (U+200B) après le signe d'une formule trop longue. Il n'ajoute aucun élément, n'élargit ni un tableau ni une fenêtre, relit
  les colonnes qu'une correction a rétrécies, rend le texte d'origine quand la largeur ou la police change et à la copie, et ne touche
  ni un champ, ni un dessin, ni un texte sélectionné ;
- **la règle en JavaScript** : `site/web/js/coupures.js`, copie nommée de `ndc_pdf/coupures.py`, liée par `tests/test_coupures_js.py`.
  Changer la règle, c'est changer les deux, et le test le dit.

**Dans un module, donc** : écrire le texte comme il se lit, avec des espaces ordinaires ou les insécables de `C.qte` ; ne jamais
relire un texte de l'écran par une égalité (`e.textContent === …`) — garder ce qu'on a écrit dans une variable ; ne poser ni
`overflow-wrap` ni `word-break` (liste fermée dans `tests/test_ligne_calcul.py` : un nom tapé, une adresse, un nom de fichier).
**Ce que l'observateur ne peut pas faire** : à côté d'une pastille posée dans une phrase (`display: inline-flex`), le navigateur coupe
quoi qu'on écrive — une pastille suit une valeur, elle ne précède jamais un « = » hors d'une ligne de calcul. Un bloc qui commence
par « = » (les valeurs sous leur formule, dans une bibliothèque) passe à la ligne d'un seul tenant : c'est voulu.

Se vérifier : `node site/web/verifier_site.js http://127.0.0.1:<port> <captures> lignes:<clé>` (les cinq formats, chaque écran), et
`lignes:observateur` (l'observateur seul, sans moteur, une dizaine de secondes).

## 5. Les règles

*(28/12/2026) Streamlit est retiré du dépôt (décision du propriétaire du 26/12/2026 ; `MIGRATION_STREAMLIT.md` § 8). Les
règles 1 et 2 se lisent désormais ainsi : **le site est la seule application.** Un calcul extrait d'un écran Streamlit est
tenu par sa PARITÉ GELÉE (`docs/TESTS.md`) : on ne le change pas en silence — une correction s'écrit avec sa raison (regel
motivé) et un test qui documente l'ancien et le nouveau résultat. Au § 2, « la parité du moteur avec l'écran Streamlit »
est cette parité gelée, et `modules/*.py` ne contient plus d'écran. Un module NEUF n'a rien à extraire : règle 3.*

1. **Parité fonctionnelle avec Streamlit** : chaque champ, option, résultat, avertissement et dessin de l'écran
   Streamlit existe sur le site (l'organisation peut et doit être meilleure). La note PDF : le générateur validé de
   Streamlit, porté tel quel (§ 4 quinquies ; la poutre : `api_web/note_poutre.py`) ; depuis le 31/12/2026, un module
   arrive sur le site AVEC sa note (`constantes_site.NOTES_RELEVE`). Ce qui manque est écrit dans le rapport et dans la
   doc du moteur.
2. **Le calcul est celui de Streamlit** : on extrait, on ne réécrit pas. Les défauts trouvés dans le module Streamlit
   sont **reproduits** (parité) et **écrits** (doc, rapport), surtout s'ils sont non conservatifs — on ne les corrige
   pas en silence. Exception : une saisie que Streamlit ramène en silence à une valeur fausse (négatif → 0…) est
   **refusée** sur le site avec un message.
3. **Rien de neuf sans le dire** : un module qui n'a pas de calcul dans Streamlit (flambement) porte un avertissement
   visible « nouveau calcul, à valider par le bureau », et ses tests reproduisent des exemples publiés.
4. **Sécurité** : tout texte venu de l'état est échappé (`C.esc`) dans le HTML ; aucun `<script>`, aucun `on…=`,
   aucune ressource externe (politique de sécurité du site). Seule ouverture, de DONNÉES et à la demande : la météo d'un
   lieu chez Open-Meteo (`C.bouton_meteo`, § 4 quater) ; ce qu'elle renvoie est relu par le moteur et échappé.
5. **Beau et lisible** : la charte des maquettes (`site/maquettes`) ; des dessins de dessinateur (traits, cotes,
   hachures, échelle) comme `acier/garde_corps/schemas.py` et `api_web/dessin_poutre.py` ; les nombres alignés ; rien
   de coupé ; le français du bureau (pas d'anglicisme, pas de jargon de développeur).
6. **Noms en français** (comme le dépôt), commentaires et docstrings en français.
7. **Une donnée a UN lecteur, une liste commune a UNE écriture** (28/12/2026, étape 4 de la migration). Les classes de
   béton se lisent par `beton/donnees/classes.py` (`lues`, `table`, `plage("C20/25", "C50/60")`) ; les nuances, les
   diamètres communs et la masse volumique des armatures sont dans `beton/donnees/armatures.py` ; les nuances d'acier
   de la bibliothèque par `acier/bibliotheques.nuances()`, les valeurs par `acier/materiaux.py` ; les profilés par
   `acier/profiles/catalogue.py` ; les bois par `bois/poutre/donnees.py`. Un module DÉSIGNE ces listes, il ne les
   recopie pas ; une liste qui n'est qu'à lui reste chez lui, avec sa raison. `tests/test_bibliotheques_sources.py`
   refuse un second lecteur ou une liste recopiée (`docs/TESTS.md`).

## 6. Se vérifier avant de rendre

```bash
python3.12 tests/test_api_web_modules.py <clé>   # le CONTRAT commun : réponse complète, champs reliés, parcours sans erreur…
python3.12 tests/test_api_web_<clé>.py           # les tests propres
python3.12 tests/test_<x>_moteur.py              # la parité du moteur
# dans le vrai navigateur, sur une copie à soi (d'autres modules se construisent en même temps) :
python3.12 site/web/construire.py --dossier /tmp/site_<clé> --modules <clé>
python3.12 site/web/outils/serveur_local.py <port libre, 8800-8899> --dossier /tmp/site_<clé> &
node site/web/verifier_site.js http://127.0.0.1:<port> /tmp/captures_<clé> module:<clé>
```

Puis **regarder les captures** (`/tmp/captures_<clé>/site_<clé>*.png`) : le dessin est-il lisible et beau, le
résultat clair, rien de coupé ? Corriger tant que ce n'est pas le cas.

## 7. Le rapport final

Fichiers créés ; ce qui est couvert et ce qui ne l'est pas (par rapport à Streamlit) ; défauts trouvés dans le module
Streamlit ; résultats des tests (nombres OK/échecs) et du contrôle navigateur ; besoins communs éventuels.
