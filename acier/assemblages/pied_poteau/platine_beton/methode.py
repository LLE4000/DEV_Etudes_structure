# -*- coding: utf-8 -*-
"""Onglet Méthode : le modèle mécanique du pied de poteau, ses deux niveaux,
ses sources et ses limites — en toutes lettres. ``CE_QUE_L_OUTIL_VERIFIE``
est le texte de l'ancien bouton ❔ de l'en-tête (charte du 31/10/2026, §8) :
il ouvre l'onglet Méthode des DEUX modes."""
from .notation import NOTATIONS

CE_QUE_L_OUTIL_VERIFIE = """
#### Ce que la méthode vérifie

Deux modes. **Calcul manuel de la platine** (défaut) : boulons posés librement,
éléments soudés, raidisseurs ; efforts des tiges par la platine rigide,
épaisseur requise lue comme sur une note à la main (bras de levier, moment
pris, largeur de plat, Von Mises ou tronçon en T). **Vérification complète
EN 1993-1-8 + EN 1992-4** pour une grille régulière autour d'un profilé :
aire efficace, Table 6.7, tronçons en T par rangée, ancrages. γM0 ANB belge.
"""

METHODE = CE_QUE_L_OUTIL_VERIFIE + """
#### Modèle mécanique

Pied de poteau **encastré ou articulé** selon ce que donne le calcul : une
platine rectangulaire centrée sur le poteau, scellée au mortier sur un
massif de béton, tenue par des tiges d'ancrage coulées en place disposées en
grille. Les efforts `N` (compression > 0), `Mx`, `My`, `Vx`, `Vy` et `T`
sont ceux de la section de pied du poteau. La méthode est celle de l'étude
*docs/assemblages/PIED_POTEAU_ETUDE.md* : **sans éléments finis, sans
maillage**, avec les composants de l'EN 1993-1-8 et les ancrages de
l'EN 1992-4.

1. **Aire efficace** (EC3 §6.2.5) : bande `c = tp·√(fy/(3·fjd·γM0))` autour
   de chaque paroi du profilé, découpée par la platine ; `fjd = βj·fcd·√(Ac1/Ac0)`
   avec `βj = 2/3`, `Ac0` = platine, `Ac1` **semblable à la platine et de
   même centre** : un seul rapport `k = √(Ac1/Ac0)` pour les deux directions,
   le plus petit de 3, de `b2/bp` et de `l2/lp` — `b2`, `l2` bornés par le
   massif et par sa hauteur (`b2 ≤ bp + hc`) — EN 1992-1-1 §6.7. Sur un
   massif allongé, c'est le petit côté qui décide. `βj = 2/3` suppose un
   mortier d'au plus 0,2 fois le petit côté de la platine, d'au moins
   0,2·fck et, **au-delà de 50 mm d'épaisseur, au moins aussi résistant que
   le béton** (EC3 §6.2.5(7)) : sinon le pied est refusé.
2. **Répartition** : platine rigide sur un lit **sans traction** (raideur
   `kc = Ecm/(1,275·√(beff·leff))`, k13 de l'EC3 §6.3.4) et tiges tendues
   seulement — `kb = E·As/Lb` par tige, 0,8 fois avec effet de levier : la
   moitié de `E·k16`, car k16 (EC3 Tab. 6.11) vaut pour une rangée de **deux**
   tiges. L'équilibre de `N`, `Mx`, `My` donne la zone
   comprimée, l'axe neutre, la résultante `C`, la pression maximale et
   l'effort de **chaque** tige — c'est la dérivation des efforts que
   l'EN 1992-4 (section 6) impose pour les fixations.
3. **Résistance, niveau 1 — le verdict** : capacités uniaxiales `Mx,Rd(N)`,
   `My,Rd(N)` au modèle de la **Table 6.7** (EC3 §6.2.8.3 : résultante
   comprimée au centre de la bande de la paroi comprimée, tiges opposées à
   leur résistance ou en équilibre ; arrachement au-delà de ce qu'elles
   retiennent : tiges des deux côtés tendues), puis interaction **linéaire**
   `|Mx|/Mx,Rd + |My|/My,Rd ≤ 1` — conservative parce que le domaine
   résistant est convexe (théorème statique).
4. **Résistance, niveau 2 — information** : le domaine **exact** `(Mx, My)`
   à `N` donné, par balayage de l'axe neutre (bloc `fjd` sur l'aire efficace
   comprimée, tiges du côté tendu à leur résistance). C'est une borne
   inférieure (champ statiquement admissible), **modèle d'ingénieur non
   codifié** : elle renseigne, elle ne décide pas.

#### Périmètre de la vérification

Par défaut, **l'EN 1993-1-8 seule décide** : platine (épaisseur), tiges
(acier), poteau, cordons et béton d'appui (`fjd`). Les modes de ruine du
**béton d'ancrage** de l'EN 1992-4 (cône, arrachement, rupture du bord,
pry-out, interaction) sont calculés et affichés **en information** : ils
dépendent du massif, de la distance aux bords, de l'état fissuré — données
qui relèvent souvent du béton armé et que l'outil ne valide pour l'instant
que par ses propres recalculs manuels. Le périmètre **Complet** les fait
entrer dans le verdict.

**Ce que le statut dit.** « VÉRIFIÉ » : tout ce qui est dans le périmètre
passe. « À VÉRIFIER (raison) » : le pied passe, mais une raison nommée reste
à justifier — au périmètre EC3, un béton d'ancrage au-delà de 100 % ; dans
les deux périmètres, une **torsion** (la rupture du bord et le pry-out ne
comptent que la résultante `Vx, Vy`, pas le cisaillement que la torsion donne
à chaque tige) ; au périmètre complet, le **fendage** (bord à moins de
`1,5·hef`) et l'**éclatement latéral** (tige à tête à moins de `0,5·hef`),
que l'outil ne calcule pas. « NON VÉRIFIÉ » : une vérification du périmètre
dépasse 100 %, ou une **alerte bloquante** existe (géométrie, mortier hors
conditions, tige dont le trou mord sur le profilé ou son cordon, crosse avec
un acier de plus de 300 MPa, tige plus longue que le massif n'est haut :
`hef ≥ hc`). Moins de 40 mm de béton sous la tige : un avis (enrobage d'un
massif coulé sur béton de propreté, EN 1992-1-1 §4.4.1.3(4)).

#### L'épaisseur de la platine : le moment pris

Comme à la main, l'épaisseur se calcule de chaque côté de l'aile.

- **Côté comprimé** : la platine est une console au nu de l'aile, chargée
  par la pression d'appui. Dans l'EN 1993-1-8 la console ne dépasse pas la
  bande `c = tp·√(fy/(3·fjd·γM0))` — c'est la définition de `c` : sous
  `fjd`, le moment `fjd·c²/2` vaut exactement `tp²·fy/(6·γM0)`. L'outil
  prend le moment de la **pression réelle** de la répartition élastique sur
  cette console, `mEd = ∫p·s ds`, et l'épaisseur qu'il demande,
  `tc = √(6·mEd·γM0/fy)`. Ce qui fixe ensuite `tp` de ce côté, c'est l'appui
  (`N ≤ fjd·Aeff(c)`, épaisseur `tN`) et la flexion composée (niveau 1,
  épaisseur `tM`) — l'aire efficace grandit avec `tp`.
- **Côté tendu** : la platine fléchit autour de l'aile sous l'effort `T` de
  la rangée de tiges : le moment pris est **`M = T·m`**, `m` étant la
  distance de la tige au nu de l'aile — ou de l'âme, pour une tige entre
  les ailes —, cordon déduit (`e − 0,8·a·√2` : la platine est SOUDÉE au
  profilé). Il est repris par la longueur efficace `Σleff` du tronçon en T :
  `Mpl,1 = 0,25·Σleff,1·tp²·fy/γM0`, `FT,Rd = 2·Mpl,1/m` sans effet de levier
  (`Lb > Lb*`), `4·Mpl,1/m` avec (modes 1, 2, 3 du Tab. 6.2). L'épaisseur
  demandée est `tp ≥ √(2·T·m·γM0/(Σleff,1·fy))` sans effet de levier
  (`√(T·m·γM0/(Σleff,1·fy))` avec), affinée par balayage des modes (`tT`).
  **Au périmètre complet, toujours sans effet de levier** : la platine qui
  s'appuie au-delà des tiges leur ajoute une force `Q`, et le cône et
  l'arrachement ne sont jugés que sous `T`.
- **Tige de coin** (au-delà d'une face du poteau ET de son about) : elle tire
  sur les **deux** faces de l'angle. La platine est vérifiée au nu de chaque
  face au-delà de laquelle une telle tige tire : `M = ΣT·m ≤ Mpl =
  0,25·b·tp²·fy/γM0`, toutes les tiges tendues au-delà comptées avec leur bras
  perpendiculaire (cordon déduit), `b = min(platine ; L + 2·m)` (diffusion à
  45°), sans effet de levier. L'épaisseur demandée est
  `tS = √(4·M·γM0/(b·fy))`. **Plusieurs rangées au-delà de la même face**, sans
  effet de levier : même vérification, la platine n'a qu'une section pour
  toutes (EC3 §6.2.4.2 : les rangées seules, puis en groupe).
- **Épaisseur requise** = `max(tc ; tN ; tM ; tT ; tS)`, et le verdict « tp ≥
  épaisseur requise » coïncide exactement avec les vérifications. Un repère
  manuel est donné à côté : Navier sur toute la platine (`σ = N/A ±
  6M/W`, console sur le débord géométrique), quand il n'y a pas de
  soulèvement.

#### Composants vérifiés et sources

- **Béton comprimé** : `N ≤ fjd·Aeff` (EC3 §6.2.8.2) ; pression maximale de
  la répartition ≤ `fjd` (information).
- **Platine comprimée** : flexion élastique du débord sous la répartition
  réelle, `mEd ≤ tp²·fy/(6·γM0)` — la bande `c` est élastique par
  construction (EC3 §6.2.5).
- **Platine tendue** : tronçon en T de la rangée de la tige la plus
  sollicitée (EC3 §6.2.4, Tab. 6.2 : modes 1-2-3, sans effet de levier si
  `Lb > Lb*` ou au périmètre complet), longueurs efficaces **par tige** dérivées
  des Tab. 6.4 / 6.6
  (la somme sur deux tiges redonne la rangée extérieure à l'aile ; une tige du
  milieu n'a que la moitié de chaque entraxe), bornées
  par la **charnière droite** qui traverse la platine le long de l'aile
  (`0,5·bp`, Tab. 6.6). Le trou d'une tige doit rester à `a·√2 + d0/2` de
  l'acier du profilé (refus sinon) ; sa rondelle à `a·√2 + dw/2` (avis). Tiges
  **de coin** (au-delà de l'about d'aile) : longueur plafonnée à `0,25·b`
  par tige, et section de la platine au nu des deux faces de l'angle ; tiges
  **latérales** : appui réduit à `(tf + 4m)/2` — modèles d'ingénieur signalés
  en alerte.
- **Tiges, acier** : traction `min(0,9·fub·As/γM2 ; As·fuk/γMs,N)`
  (EC3 Tab. 3.4 ; EC2-4 §7.2.1.3) ; cisaillement EC3 §6.2.2 (`αb = 0,44 −
  0,0003·fyb`, pour `fyb ≤ 640 MPa` : une tige 10.9 cisaillée est « À
  VÉRIFIER », §3.3 ; frottement `Cf,d·N` déduit) et EC2-4 §7.2.2.3 (sans
  frottement, bras de levier si `tg > d/2` ou `fg < 30 MPa`) ; interaction,
  la plus grande de toutes les tiges.
- **Tiges, béton** (EC2-4, tiges coulées en place) : cône du groupe tendu
  (§7.2.1.4, `k1 = 7,7 / 11` — valeurs indicatives des fixations
  post-installées, gardées par prudence pour une tige coulée en place —,
  `Ac,N` = la réunion des carrés de `3·hef` centrés sur les tiges tendues,
  `ψM,N = 1` ; quand des cônes ne se touchent pas, tiges à `3·hef` ou plus,
  chaque groupe séparé, ou chaque tige, est jugé aussi dans son propre cône),
  arrachement de la tête (§7.2.1.5) ou adhérence de la crosse
  (EC3 §6.2.6.12 sur EC2 §8.4.2, `η1 = 0,7` ; la crosse est exclue au-delà
  de `fyb = 300 MPa`, §6.2.6.12(5)),
  rupture du bord (§7.2.2.5, rangée voisine du bord, trous normaux),
  pry-out (§7.2.2.4), interaction `βN^1,5 + βV^1,5 ≤ 1` (§7.2.3.2).
- **Tige post-installée scellée** (valeurs de l'ETA saisies : `τRk`, `τRk,ucr`,
  `k1`, `NRk,s`, `VRk,s`) : arrachement combiné du groupe (§7.2.1.6,
  `N⁰Rk,p = π·d·hef·τRk`, `scr,Np = 7,3·d·√τRk,ucr ≤ 3·hef` avec l'adhérence
  en béton **non fissuré C20/25**, même si le béton est fissuré ; `τRk,ucr` non
  donnée : `√τRk` en béton non fissuré ; en béton fissuré `scr,Np = 3·hef`, ou
  `7,3·d·√τRk` quand des tractions très inégales le rendent plus défavorable ; `ψg,Np = 1`
  conservatif), cône avec le `k1` de l'ETA, résistance d'une tige seule
  bornée par `π·d·hef·τRk/γMc` dans le tronçon en T, pry-out
  `k8·min(NRk,c ; NRk,p)` du groupe entier (§7.2.2.4). Les facteurs `k9`
  (bord) et `k8` (pry-out) restent ceux des tiges coulées en place.
- **Poteau** : aile (ou paroi) comprimée `Fc,fc,Rd = Mc,Rd/(h − tf)` contre
  l'effort de sa bande (EC3 §6.2.6.7 par analogie).
- **Cordons** poteau / platine : méthode directionnelle (EC3 §4.5.3.2),
  groupe « en ligne », point le plus sollicité, `σ⊥ = τ⊥ = σn/√2`. Par
  défaut les cordons reprennent aussi la compression. Option **« Appui
  direct »** (fenêtre Soudure, « Non » par défaut) : about du poteau scié
  d'équerre et en contact avec la platine — la compression passe par le
  contact, `σn = max(0 ; M·r/I − N/A)`, les cordons gardent la traction, le
  cisaillement et la torsion. C'est l'hypothèse des exemples publiés de
  pieds articulés.
- **Rigidité** (information) : `Sj,ini = E·z²/Σ(1/ki)` avec k13, k15, k16
  (EC3 §6.3.4) ; seuil « rigide » `30·E·Ic/Lc` (ossature non contreventée) ou
  `48·E·Ic/Lc` (EC3 §5.2.2.5).

#### Annexe nationale belge et coefficients

γM0 = 1,00 (NBN EN 1993-1-1 ANB) ; γM2 = 1,25 ; γc = 1,5 et **αcc = 0,85**
(hypothèse ANB pour fcd — à confirmer) ; γMc = 1,5 (EN 1992-4, Tab. 4.1) ;
γMs,N = max(1,4 ; 1,2·fuk/fyk), γMs,V = max(1,25 ; fuk/fyk) si fuk ≤ 800 MPa et fyk/fuk ≤ 0,8, sinon
1,5 (tiges 10.9 — citée de mémoire, du côté sûr). Toutes ces
valeurs sont modifiables dans les paramètres avancés.

#### Ce qui est volontairement conservatif

`Ac0` = platine pour `√(Ac1/Ac0)` ; `ψM,N = 1` ; crosse non comptée ;
rupture de bord pour la résultante entière sur le bord le plus défavorable ;
cordons supposés transmettre aussi la compression (sauf option « Appui
direct ») ; `k1` du cône pris à la valeur des fixations post-installées ;
tige bornée aussi par l'acier de l'EN 1992-4 (`γMs,N = 1,5` en 8.8) ;
épaisseur de la platine jugée sous la pression de la platine réelle (`tc`),
au-dessus du critère d'aire des guides (`tN`) ; niveau 1 : seule la
bande de la paroi comprimée résiste (au-delà de `N = 2·FC,Rd`, alerte — le
niveau 2 renseigne).

#### Limites du modèle (à justifier séparément le cas échéant)

- fendage et éclatement latéral (EC2-4 §7.2.1.7 et §7.2.1.8) quand un bord
  du massif est à moins de `1,5·hef` — signalés, non calculés (raison du
  statut « À VÉRIFIER » au périmètre complet) ;
- torsion : le béton d'ancrage en cisaillement (bord, pry-out) ne la compte
  pas — statut « À VÉRIFIER » dès que `T ≠ 0` ;
- périmètre EC3, platine avec effet de levier : le béton d'ancrage, donné en
  information, est jugé sous `T` sans la force de levier `Q` ;
- tige scellée tendue en permanence : la réduction `ψsus` de l'adhérence
  (EC2-4 §7.2.1.6) n'est pas calculée — l'appliquer au `τRk` saisi ;
- tiges post-installées (valeurs ETA), raidisseurs, bêche de cisaillement,
  profils creux circulaires — hors V1 ;
- flambement et classification de la section du poteau ; poinçonnement du
  massif au-delà de l'EN 1992-1-1 §6.7 ; frottement platine / mortier sous
  soulèvement (ignoré) ;
- flexion biaxiale : le niveau 2 n'a pas d'exemple publié — validation par
  éléments finis hors outil prévue (lot C) avant toute promotion ;
- exemples publiés rejoués (onglet Benchmark) : cinq, tous UNIAXIAUX — MSB
  Part 5 §6.5, SCI P358 (pieds de poteau, exemples 1 à 3), SCI P398 (E.1).

#### Sources

EN 1993-1-8:2005 §6.2.4, §6.2.5, §6.2.6, §6.2.8, §6.3.4, §4.5.3 ;
EN 1992-1-1:2004 §6.7, §8.4.2 ; EN 1992-4:2018 §7.2 ; *Steel Buildings in
Europe – Part 5: Joint Design* §6.5 (pied articulé, aire efficace) ; SCI P358
(pieds articulés, exemples 1 à 3) ; SCI P398, annexe E (pied encastré) ;
étude de méthode du bureau (30/10/2026).
"""


def _notations(texte):
    """Le paragraphe « Notations » de l'onglet : la ligne « Notations » du pied
    de la note, mot pour mot (une source : notation.py) — les définitions que
    les cotes, réduites à leur symbole, ne portent plus (consolidation du
    01/11/2026, point 4)."""
    return "\n#### Notations\n\n" + texte.split(" : ", 1)[1] + "\n"


METHODE += _notations(NOTATIONS)
