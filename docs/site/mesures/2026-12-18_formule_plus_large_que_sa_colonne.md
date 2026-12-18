# Une formule plus large que sa colonne — mesure du 18/12/2026

Mesure datée (elle ne se réécrit pas ; une nouvelle mesure fait un nouveau fichier). Lot DH, étape 3, part Q2, point 0 :
la décision du bureau du 18/12/2026 — une note ne doit JAMAIS être refusée parce qu'une formule ne tient pas dans sa
colonne. Le repli de secours de LA règle des coupures (`ndc_pdf/coupures.py`) gagne un dernier cran : une formule d'un
seul tenant plus large que sa ligne se coupe après un signe de produit (« · », « × ») du niveau de parenthèses le plus
bas, puis, à défaut, après « / » ; jamais dans un nom ; le signe à la place que dit la fonction de repli.

## Le défaut

Un poteau en flexion déviée — le poteau-poutre des cas de référence du choix de profilé (HEB 200, 5 m ; service 300 kN,
20 kNm, 30 kN ; ELU 420 kN, 28 kNm, 42 kN) avec Mz,Ed = 6,125 kNm et Vy,Ed = 3,125 kN — faisait REFUSER sa note : « La
note de la barre « B1 » ne tient pas dans sa mise en page (formule : « 0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd »
dépasse sa colonne de 7 pt ; formule : « λ̄z⁴)·My,Ed/(Cmy·χLT·Mpl,y,Rd)·Mz,Ed/(Cmz·Mpl,z,Rd) » dépasse sa colonne de
20 pt) ». Reproduit sur le code de la réunion de la 1re moitié de l'étape (ab537b7). L'utilisateur n'obtenait pas la note.

Après : la note se fait, avec et sans les taux, deux pages de calcul ; « bLT = 0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)· » ⏎
« Mz,Ed/Mpl,z,Rd » (page de suite, colonne de 146,6 pt) ; « dLT = 2·aLT·λ̄0/(0,1 + » ⏎ « λ̄z⁴)·My,Ed/(Cmy·χLT·Mpl,y,Rd)· » ⏎
« Mz,Ed/(Cmz·Mpl,z,Rd) ». Chaque texte des pages de calcul reste dans son cadre (`tests/test_note_profil.py` § 12).

## La même famille ailleurs

**Corpus** : les entrées figées du corpus des notes de l'étape 3 (P0 : 1 667 entrées, 2 866 documents, tous les genres),
rendues par le code de ab537b7, le repli de secours observé : chaque morceau qu'il laisse plus large que sa ligne est
relevé, et chaque note refusée l'est avec son message.

- **Aucun texte ne dépasse sa ligne** après le repli de secours, dans aucun genre (2 866 documents, 869 s) : le poteau
  en flexion déviée n'est pas au corpus ; rien d'autre n'appartient à la famille.
- **Aucune note n'est refusée pour sa mise en page.** Les 27 refus sont ceux de la liste versée
  (`tests/donnees/registres/corpus_notes.json`, à l'identique, documents et motifs), tous des saisies invalides voulues
  par les suites : Prix des grues sans grue choisie (8 : « choisir d'abord une grue ») ; section vide (1) ; assemblages à
  compléter, à corriger ou au calcul impossible (8, avec et sans les taux) ; un assemblage au calcul impossible passé au
  générateur par la mutation de `tests/test_note_assemblages.py` qui retire les refus (2 : `AttributeError`, le résultat
  du calcul est None) ; bois hors domaine et note sans poutre (2) ; cornière à la charge dans l'angle et note sans
  cornière (4) ; fondation de grue sans fondation et à l'excentricité hors portée (2).

## Une ligne qui tient ne change pas

- **Corpus partiels `:profil:` et `:assemblages:`** (1 156 documents, dont 10 refus voulus) rendus avant et après le
  dernier cran : **0 PDF différent** (empreintes SHA-1 identiques), 3 102 pages des deux côtés, les mêmes 10 refus.
- **`tests/test_coupures.py`** : la table des coupures inchangée (26 OK) ; huit textes (les formules du poteau, les
  substitutions de (6.61), Cyy, le critère 6.2.1(5), kzy, une prose) repliés à 52 largeurs de 60 à 420 pt avec et sans
  le dernier cran : identiques partout où rien ne dépassait ; seuls les 42 replis qui dépassaient changent.

## Mutations

- Le dernier cran retiré : la note du poteau est refusée (`tests/test_note_profil.py` § 12 rougit) ; les deux formules
  sortent de leur colonne (`tests/test_coupures.py` rougit, 7 écarts).
