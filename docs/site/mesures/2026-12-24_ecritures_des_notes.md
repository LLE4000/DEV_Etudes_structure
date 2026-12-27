# Les écritures des notes, avant et après la part E3b — mesure du 24/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 5, part E3b : la notation d'un
symbole, les petites valeurs calculées, les décimales d'une saisie, les milliers, le signe moins et les repères du dépôt dans le
texte des notes.

## Conditions

- **Avant** : le corpus complet de la fin de l'étape 4 (rendus `a5c390321e8ff8aa`, lectures `6bacd2d2eabf06b6`, 2 860 documents),
  relu par les juges d'aujourd'hui (`tests/outils_notes/juge_point.py`, `juge_nombres.py`, `juge_sans_taux.py`).
- **Après** : le corpus complet n'a pas été rejoué dans la part (le processeur de la machine allait aux corrections de calcul ; la
  fusion et le contrôle final le jouent sur le code réuni). Trois morceaux, chacun jugé par les juges d'aujourd'hui :
  - B, en entier : les 427 entrées figées de la cornière et du choix de profilé, 854 documents, les quatre gardes des notes ;
  - A, en partie : 616 documents des autres notes (assemblages 543, bois 27, soudures 18, dalle 14, plancher 8, prix des grues 5, notes à
    plusieurs cas 1), dans l'ordre de leur empreinte ; trois juges (le point et ses motifs, les notes sans les taux, les coupures) ;
  - P, 23 notes (69 pages) des onze modules retouchés, demandées au code final et jugées une à une : des cas de référence, et les
    entrées figées où chaque défaut avait été vu ; les mêmes trois juges.
- Machine partagée par trente à cinquante processus : les durées ne se comparent pas à celles d'une mesure seule.

## A. Ce que les juges trouvent, par motif

« Attendu » : dans un dessin d'une autre part de l'étape (E2), nommé dans une liste qui ne fait que rétrécir et que la fusion vide.

| motif | avant (2 860 documents) | après (B, A et P) |
|---|---:|---|
| symbole à indice écrit avec son tiret bas | 9 385 | 0 ; attendu 55 (dessins du garde-corps, légende de la SAF) |
| indice coupé, sa suite sur la ligne | 64 | 0 |
| symbole à plat dans une note qui compose les siens | 284 | 0 |
| valeur d'au moins quatre chiffres sans l'espace de ses milliers | 20 512 | 0 ; attendu 68 (« C = 4300 kN », dessin du pied de poteau) |
| petite valeur calculée réduite à un chiffre utile | 80 | 0 ; attendu 4 (« u max », dessin de la cornière) |
| même grandeur à deux précisions | 78 | 0 ; attendu 74 (« e1 = 38 », cartouche du plan de la cornière) |
| valeur calculée aux décimales d'une saisie | 82 | 0 |
| repère interne : code d'un cahier des charges, chemin du dépôt | 28 | 0 |
| signe moins au trait d'union | 0 (les états fautifs, une poutre et des dalles, sont entrés au corpus après) | 0 |
| valeur coupée en fin de ligne (`test_coupures_notes`) | 0 | 0 |

Avant, par genre de note :

- **symbole à indice écrit avec son tiret bas** (« M_Ed », « A_s ») : garde-corps 6 824, notes à plusieurs cas 1 215, plancher 1 074,
  assemblages 152, bois 96, SAF 16, soudures 8 ;
- **indice coupé** (« kₘod ») : SAF 32, bois 32 ; **symbole à plat** (« mRd » à côté du même composé) : plancher 147, SAF 98, dalle 29,
  poutre 10 ;
- **valeur d'au moins quatre chiffres sans l'espace de ses milliers** : assemblages 16 921, choix de profilé 2 258, soudures 1 089,
  dalle 82, garde-corps 63, poutre 54, cornière 38, notes à plusieurs cas 7 ;
- **petite valeur à un chiffre utile** : garde-corps 61, choix de profilé 12, cornière 4, notes à plusieurs cas 3 ;
- **même grandeur à deux précisions** : cornière 74, assemblages 2, garde-corps 2 ;
- **décimales d'une saisie sur une valeur calculée** : SAF 58 (corrigé par la tête de l'étape), soudures 12, bois 10, garde-corps 2.

## B. Le kit des formules (écran et note)

Sur les 10 313 résultats de formule des cas de référence des modules (garde-corps, soudures, assemblages) : 370 n'avaient que
deux chiffres utiles (la flèche f 224, l'épaisseur requise t_req 56, le moment M_h 54, I_y 12, τ et σ 20, autres 4) ; tous en ont
trois au moins, ou sont exacts.

## C. Les nombres des pages, avant et après

Le multiensemble des nombres de chaque page, avant et après ; chaque nombre qui change est rapproché du même nombre écrit autrement,
et classé.

| morceau | documents communs | pages | pages où un nombre change | milliers | trois chiffres utiles | décimales d'une saisie | sans règle |
|---|---:|---:|---:|---:|---:|---:|---:|
| B : cornière, choix de profilé | 782 | 2 341 | 1 068 | 13 990 | 174 | 0 | 0 |
| A : assemblages, SAF (les 358 déjà au corpus de l'étape 4) | 358 | 1 116 | 687 | 10 816 | 0 | 28 | 0 |

Les écarts seuls du morceau A ont été lus un par un : « 95,0018 » → « 95,0 » et « −95,0 » (le signe de la carte du haut), le code « T14 »
retiré, « 0,5 » de la notation neuve de « ntrous », et les en-têtes d'une page de plus. **Une page de plus** : dans trois documents sur
1 140 (doubles cornières sur poteau), l'espace des milliers replie une formule de plus et le récapitulatif passe sur une page
« suite ». Aucun taux, aucun verdict, aucune valeur calculée ne change.

## D. Les pages regardées

48 pages, à l'œil : assemblages 8 (éclisses, doubles cornières sur poteau, pieds de poteau), SAF 6, cornière 6, choix de profilé 6,
plancher 5, garde-corps 5, fondations de grue 4, soudures 2, sections 2, bois 1, dalle 1, poutre 1, prix des grues 1. Trouvé là et
corrigé à la source : l'indice coupé et les symboles à plat de la SAF, le tableau vide et la conclusion du plancher sans charge,
« max(0,0183, 0,5827) » du garde-corps et de la grue.
