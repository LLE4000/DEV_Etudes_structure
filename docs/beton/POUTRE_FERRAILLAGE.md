# Poutres béton armé — le ferraillage détaillé et les dispositions constructives (site, 11/2026)

Ce document décrit ce que le site ajoute au calcul de la méthode du bureau (`beton/poutre`, extrait de l'écran
Streamlit `modules/poutre.py` v2.40, parité prouvée par `tests/test_poutre_moteur.py`) : le **ferraillage détaillé**
(lits positionnés, répartition horizontale, cadres multiples, armatures latérales) et le **contrôle des dispositions
constructives**. Le calcul de flexion et d'effort tranchant de la méthode n'est pas modifié : une poutre sans aucune des
clés ci-dessous est calculée **à l'octet près** comme avant.

## 1. Les clés facultatives de l'état (`beton/poutre/entree.py`)

| Où | Clé | Sens | Absente |
|---|---|---|---|
| lit | `pos` | lit 1 : distance parement → axe (cm) ; lit i > 1 : **entraxe vertical** depuis le lit précédent (cm) | la règle du module : enrobage + arr½(Ø étrier + Ø/2) + jeu, puis demi-Ø arrondis + jeu entre lits |
| lit | `rep` | répartition horizontale : `uniforme` (entre les montants de l'étrier), `aligne` (sur les barres du lit 1 de la face, les angles d'abord), `entraxe` (groupe centré) | `uniforme` |
| lit | `sh` | entraxe horizontal (cm, axe à axe) quand `rep` = `entraxe` | réparti |
| ligne d'effort tranchant | `de`, `a` | les barres du lit 1 inférieur que le cadre entoure (1 à n) ; une épingle n'a que `de` | cadre : toute la largeur ; épingle : la barre du milieu |
| section | `laterales` | `{"n": barres par face, "d": Ø}` | la règle automatique des armatures de peau de la note PDF : n = ⌈écart / s_max⌉ − 1 si l'écart entre lits 1 dépasse s_max |
| section | `justifs` | `{identifiant d'observation: {"texte", "empreinte"}}` : l'examen d'une observation « à examiner » par l'ingénieur (texte ≤ 600 caractères, facultatif) | aucune observation examinée |
| poutre | `dg` | le plus gros granulat (mm) | 20 mm |
| poutre | `peau_d`, `peau_smax` | Ø et écart maximal des latérales automatiques | 10 mm, 30 cm |

Le **centre de gravité** de chaque face (et donc la hauteur utile d) est calculé sur les positions réelles des lits
(Σ A·e / Σ A), comme le module ; le y_G imposé de l'écran (`yG_inf`, `yG_sup`) le remplace toujours. L'effort tranchant
compte les **branches verticales réelles** : un cadre = 2 brins, une épingle = 1 brin, A_st = Σ brins × π·Ø²/4. Le pas
`pas` est l'espacement LONGITUDINAL des cadres (dans la longueur de la poutre) ; la configuration de la section (combien
de cadres, lesquels entourent quelles barres) est l'autre information, distincte.

## 2. Les dispositions constructives (`beton/poutre/dispositions.py`)

Contrôlées section par section, sur la géométrie réelle des barres (les mêmes positions que le dessin et la note) :

1. l'espacement LIBRE entre barres voisines d'un lit ;
2. les barres d'un lit entre les montants de l'étrier (sinon : **non conforme**) ;
3. l'espacement libre entre deux lits successifs (la plus petite distance nu à nu, lits alignés ou décalés) ;
4. les deux faces ne se touchent pas ;
5. les latérales ne touchent aucune barre ;
6. l'enrobage des barres longitudinales : c + Ø étrier ≥ Ø (adhérence, c_min,b = Ø) ;
7. **chaque cadre fermé tient une barre dans ses angles supérieurs** (un cadre intérieur sous une face de deux barres
   n'en a pas : barres de montage à prévoir) ;
8. une position de cadre hors des barres du lit 1 est signalée ;
9. une **épingle** a une barre haute à son droit (sinon : barre de montage à prévoir) ;
10. les barres d'un lit supérieur d'une face sont **superposées** à celles du lit précédent (EC2 8.2(3) : barres
    « disposées verticalement les unes au-dessus des autres », un espace pour le vibreur) — le mode « Superposée » le fait.

**Ajoutés par l'audit du 28/11/2026** (les non conformes passent dans `statut_complet`, jamais dans le `statut` de la
méthode : la parité avec l'écran Streamlit reste entière) :

11. chaque lit tient **entre les branches horizontales** du cadre — le pendant vertical du 2 (`cadre_v:<face>:<lit>`,
    non conforme et « ne se pose pas ») : une position imposée « pos » posait le lit dans l'enrobage, voire hors du béton,
    sans un mot, et d augmentait (PF-06, F3 : 4Ø20 posés à 0,5 cm → d = 58,5 cm au lieu de 54,0, A_s,req −7,7 %) ;
12. le point 6 lit la position **réelle** du lit 1 et compte Δc_dev : c + Ø étrier ≥ max(Ø ; 10 mm) (+ 5 mm si
    d_g > 32 mm) + Δc_dev — c est un enrobage NOMINAL (celui que la bibliothèque Enrobages écrit dans la poutre) ; Δc_dev =
    10 mm, le plancher et la majoration sont les valeurs de `beton/bibliotheque/enrobage.py` (une source). 3Ø32 sous un
    étrier Ø8 à c = 3 cm : AVANT « 38 ≥ 32 » conforme, APRÈS 38 < 42 mm non conforme (PF-07) ;
13. l'**enrobage de l'étrier** lui-même : c ≥ max(Ø_étrier ; 10 mm) + Δc_dev (`enrobage_etrier` ; F8 : c = 0,5 cm était
    « Conforme ») ;
14. le **taux minimal d'armatures d'effort tranchant** ρw = A_sw / (s·b) ≥ 0,08·√f_ck / f_yk (EC2 9.2.2(5), éq. 9.5N,
    valeur recommandée ; 6.2.1(4) : dans une poutre, même en bande I) — `rho_w`, en ‰ (PF-04 : Ø6 tous les 30 cm dans
    30 cm, 0,63 ‰ pour 0,88 ‰, était « Conforme ») ;
15. l'**écartement transversal des brins** d'une même série ≤ min(0,75·d ; 600 mm) (EC2 9.2.2(8), éq. 9.8N) — `brins` ;
    un cadre a deux brins (au nu de ses montants), une épingle un ; d est celui du s_max longitudinal (`d_calc_cisaillement`)
    (PF-05 : un seul cadre sur 120 cm de large, brins à 1 130 mm pour 330 admis, était « Conforme ») ;
16. un **centre de gravité imposé** plus près du parement que le lit 1 réel de sa face (`yG_impose:<face>`, à examiner :
    le champ « CDG » de l'écran Streamlit est gardé, mais d est surestimé — F7 : y_G = 0,5 cm donnait d = 49,5 cm au lieu
    de 44,0, sans un mot). Le sélecteur d'armatures garde un y_G imposé (choix écrit) : l'observation le dit si les barres
    choisies le rendent impossible.

Un item porte un MINIMUM (« libre ≥ mini ») ou, pour les brins, un MAXIMUM (« libre ≤ maxi », clé `maxi`) ; son unité
(`unite`) est le mm, ou le ‰ pour ρw. L'écran et la note écrivent « ≥ » ou « ≤ » et l'unité ; les latérales (minimum
nul) écrivent leur espacement libre (PF-15). **Effet mesuré** sur une grille de 2 592 sections courantes (b 20 à 60, h 40
à 80, étriers Ø6 à Ø10 tous les 15 à 30 cm, c 2 à 3 cm, 3Ø16 à 3Ø32 ; M = 50 kN·m, V = 30 kN) : dispositions non
conformes AVANT 480 (lit 240, enrobage 288), APRÈS 1 835 (enrobage 1 152 — Δc_dev surtout —, brins 840, ρw 720, lit 240).

Minimum de l'espacement libre, EC2 8.2(2), valeurs recommandées (k₁ = 1, k₂ = 5 mm) :

    s_min = max(k₁·Ø ; d_g + k₂ ; 20 mm)        Ø : la plus grosse des deux barres voisines

États (deuxième passe, 11/2026) :

- **NON CONFORME** : un espacement libre sous s_min (EC2 8.2(2) est un MINIMUM, pas un avis : un espacement de 10 mm pour
  25 mm requis reste non conforme tant que la géométrie n'est pas corrigée), un chevauchement ou une barre hors du cadre
  — sur les côtés comme en haut et en bas — (marqués en plus « ne se pose pas » : le sélecteur ne les propose pas), un
  enrobage des barres ou de l'étrier sous son minimum, ρw sous ρw,min, des brins trop écartés ;
- **À EXAMINER** (en ambre, jamais dans le vert des taux) : un angle de cadre sans barre, une épingle sans barre haute, des
  barres non superposées (8.2(3)), un cadre hors des barres du lit 1, un y_G imposé plus près du parement que le lit 1 —
  ce que l'ingénieur peut régler autrement que par la géométrie (barres de montage au plan, un vibreur qui passe
  ailleurs) ;
- **EXAMINÉE — JUSTIFIÉE** : une observation « à examiner » que l'ingénieur a marquée examinée, avec une justification
  facultative. Elle est gardée dans la note (`justifs`) avec l'**EMPREINTE** de ce qui a été examiné (les grandeurs de
  l'observation) : si la disposition change, l'empreinte ne correspond plus et l'observation redevient « à examiner »
  (« justification à revoir », le texte d'avant cité). Une **non-conformité ne se justifie jamais** : le moteur ignore
  une justification posée sur elle (`tests/test_poutre_dispositions.py`, `tests/test_api_web_poutre.py`).

## 3. L'incohérence relevée : le jeu entre lits par défaut

La méthode du bureau place le lit 2 à `arr½(Ø₁/2) + jeu + arr½(Ø₂/2)` du lit 1, avec un jeu par défaut de **1 cm**.
Pour deux lits Ø16 : 1 + 1 + 1 = 3 cm d'entraxe, soit **14 mm libres** — sous le minimum de l'EC2 (25 mm pour
d_g = 20 mm). Le calcul de flexion n'en est pas faux (d est calculé sur la position réelle), mais la disposition ne
permet pas un bétonnage correct.

Correction proposée, justifiée : porter le jeu entre lits à **2,1 cm** (1 + 2,1 + 1 = 4,1 cm, 41 − 16 = 25 mm libres),
ou imposer l'entraxe vertical du lit. Le site **ne change pas** le défaut (il garderait la parité avec Streamlit et
changerait les notes existantes) : il le **signale** — « Non conforme » dans les dispositions (depuis la deuxième
passe : un espacement sous le minimum est une non-conformité), et une phrase dans les Options qui chiffre le jeu
suffisant, calculée sur les règles du moteur. Avec deux lits Ø20 : 1 + 1 + 1 = 3 cm d'entraxe, **10 mm libres**.

**Tranché par le propriétaire le 13/11/2026 (lots 5 et 6, fait le 14/11/2026)** : le jeu entre lits d'une poutre NEUVE
vaut **2,5 cm** (`beton/poutre/entree.DEFAUTS_POUTRE`) — deux lits Ø16 posés à leurs positions réelles (règle de position
du 13/11/2026 : 0,8 + 2,5 + 0,8 cm d'entraxe) gardent **25 mm libres**, le minimum de l'EC2 8.2(2) pour d_g = 20 mm :
conformes, plus d'alerte dans les Options. Une note existante garde le sien (l'état porte la valeur) ; l'écran Streamlit
garde son 1 cm (les parités lui donnent la valeur du moteur). C'est une valeur du **gabarit du bureau** (la page
« Paramètres », `docs/site/MODELES_DIMENSIONNEMENT.md` § 7) : un administrateur peut en fixer une autre pour les notes
neuves. « Il faudra quand même vérifier » les **paquets de barres** (EC2 8.9 : deux barres en contact, l'une sur
l'autre) — à étudier plus tard. Regel des références de la poutre : le champ seul (aucun cas de référence n'a deux lits).

## 4. Ce que le site montre et rend

- **Écran** (`api_web/poutre.py`, deuxième passe 11/2026 — `docs/site/REFONTE_ETABLI.md`, « La deuxième passe ») : à gauche l'arborescence
  de la note (chaque poutre « nom · b × h cm », sous la poutre ouverte ses quatre rubriques : Poutre ; Sections et
  sollicitations ; Armatures de la section courante — lits, étriers, latérales ; Options) ; au centre le dessin coté
  (`api_web/coupe_ba.py`) sous son en-tête technique ; à droite un bloc par section (la section courante seule, toutes
  dans la vue « Toutes »), coloré par son état, et la liste de contrôle des dispositions. Une section **sans aucun
  effort** est « Données incomplètes », jamais « Conforme » ; sans V, l'effort tranchant et les étriers sont « non
  effectuée ».
- **Les barres qu'un cadre entoure** se choisissent dans les données (les barres du lit 1, un clic par bout) ou au
  dessin (les poignées du cadre choisi s'aimantent aux barres) : la saisie « de-à » (`…/etriers/<k>/plage`) ne désigne
  jamais une barre absente, et une barre retirée au lit 1 ramène les cadres qui l'entouraient (un message le dit).
- **Le dessin** : chaque cadre à sa place réelle (nus extérieurs à x0, x1 du moteur, branches au nu de l'enrobage —
  deux cadres qui se recouvrent partagent leurs branches), angles cintrés autour de la barre d'angle, fermeture à 135°
  en haut à gauche avec retours de max(5 Ø ; 50 mm) (EC2 fig. 8.5), acier en double trait.
- **Note PDF** (`api_web/note_poutre.py`) : le générateur VALIDÉ de Streamlit (`modules/export_pdf.py`, `ndc_pdf/`),
  dans le navigateur, sur les valeurs que l'écran Streamlit aurait en mémoire (`api_web/poutre_streamlit.py`), complété
  des abscisses et étiquettes des lits, des latérales, d'une cinquième vérification « Dispositions constructives » et
  de l'état de la planche. Parité site ↔ planche Streamlit : `tests/test_note_poutre.py` (15 cas, 17 sections).
  *Révision du 29/12/2026 (migration, étape 5)* : le second calcul (`modules/export_pdf.py`) et sa traduction
  (`api_web/poutre_streamlit.py`) sont retirés ; la planche lit le moteur du site (`api_web/note_poutre.planche`), la
  mise en page reste celle de `ndc_pdf/`. La même suite tient l'égalité exacte des grandeurs (§ 1, mêmes 15 cas).
  **Défaut corrigé (deuxième passe)** : les barres de la coupe étaient posées depuis la ligne d'enrobage au lieu du
  parement (décalées de c) — avec deux étriers sur les barres 1 → 3 et 2 → 4, le second sortait de la poutre. La coupe
  pose désormais barres et cadres aux positions du moteur (x0, x1 de chaque cadre), chaque observation des
  dispositions a sa ligne (et sa justification), et une planche qui ne peut pas tout montrer refuse de se faire au lieu
  de tronquer en silence. Figé par `tests/test_note_poutre.py` (quatre coupes dessinées et mesurées, mutations).
- **Fichiers** : le `.stab` part en binaire (jamais « .stab.json »). *Révision du 28/12/2026 (migration, étape 4)* :
  un enregistrement de l'ancienne application (`poutre_ba.json`) ne s'ouvre plus sur le site ; l'import le refuse et
  dit pourquoi, et une note qui porte encore un tel fichier est refusée avec son message.

## 5. Ce qui n'est pas couvert

- Une section **sans cadre fermé** (une épingle seule) n'est pas signalée : choix à trancher par le bureau
  (docs/beton/POUTRE_MOTEUR.md § 8, F9).
- La **durabilité** (c_min,dur, classe d'exposition) ne se vérifie pas ici : la bibliothèque Enrobages la calcule, et
  écrit son c_nom dans la poutre. Δc_dev est celui du bureau par défaut (10 mm) : une fabrication sous assurance qualité
  (5 mm) n'a pas encore de réglage dans la poutre.
- Les armatures latérales n'entrent pas dans le calcul (dessin, note et dispositions seulement), comme dans Streamlit.
- Les cadres partiels sont positionnés sur les barres du **lit 1 inférieur** (la convention de l'écran Streamlit) ; un
  cadre défini sur la face supérieure n'existe pas. Les poignées du dessin s'aimantent donc à ces barres-là.
- La disposition « aligne » prend les barres du lit 1 de la même face ; une répartition libre barre par barre n'est
  pas offerte (l'entraxe imposé couvre le besoin courant d'un groupe centré).
