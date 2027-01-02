# -*- coding: utf-8 -*-
"""Le GABARIT A3 des notes de calcul du module acier — un kit partagé, une source unique (décisions du propriétaire
du 10/12/2026 et du 12/12/2026).

Le gabarit : A3 paysage pour tout le document (garde, récapitulatif, calcul, planche) ; sur la PAGE 1, trois colonnes —
à GAUCHE la colonne grise du DESSIN (les vues du type, aussi grandes que la colonne le permet, cotées, texte imprimé à
7 pt, puis les hypothèses s'il reste de la place), puis deux colonnes de calcul : « 1 Limites » en tête de la deuxième
colonne, les pinces et entraxes ensuite, puis les vérifications numérotées — titre, référence, taux à une décimale et
OK / NON OK à droite ; ligne « où / quoi » ; trois colonnes formule | valeurs remplacées | résultat + unité ; tableau
des deux directions ; aucune formule retirée faute de place (la note continue sur une page de plus) ; le récapitulatif
puis la conclusion (le verdict et les réserves ouvertes) ; l'option « sans taux » sans aucun pourcentage. On regarde à
gauche, on vérifie à droite.

Les PAGES (12/12/2026) — la même règle dans toutes les notes : la colonne grise n'est que sur la page 1 ; une page de
SUITE a trois colonnes de calcul sur toute la largeur ; une note tient sur UNE page de calcul quand c'est possible,
deux au plus, et cela se gagne par la place (pas de colonne grise après la page 1 ; le récapitulatif continue dans la
colonne suivante plutôt que de laisser un blanc ; deux pièces aux mêmes limites ne les impriment qu'une fois) et par
la sobriété du texte (une information à un seul endroit), jamais en retirant une formule, une valeur remplacée ou une
vérification ; la PLANCHE du client (le plan de production d'un assemblage) a TOUJOURS sa propre page, après le
calcul, sans aucun calcul dessus.

Le kit ne dépend d'AUCUN module client (``tests/test_note_a3.py`` le vérifie). Ses fichiers, une responsabilité
chacun :

- ``feuille.py`` : le papier (A3 paysage), les marges, les trois colonnes ;
- ``page.py`` : la description d'une page (``Page``, ``Bloc`` — un chapitre —, ``Ligne``, ``Sens``, ``Tableau``,
  ``Limites``, ``Groupe``, ``Vue``) ;
- ``mise_en_page.py`` : ``NoteA3``, qui range et dessine une ``Page`` ;
- ``synthese.py`` : la PREMIÈRE PAGE QUI SUFFIT (02/01/2027 ; ``Page.synthese`` : le choix de profilé, les assemblages et les
  soudures la demandent) — les données sous le dessin, ce qui décide en grand, le tableau de toutes les vérifications, la
  conclusion ; le détail à part, sur les pages de suite ; ``images.py`` : la petite image de ce qu'une vérification vérifie ;
- ``dessins.py`` : la colonne du dessin (la taille des vues et de leur texte) et le contrat ``Dessinateur`` ;
- ``composer.py`` : du développement écrit par le moteur aux chapitres (lignes, dernière ligne, limites, tableau
  qui vérifie, numérotation, récapitulatif) ;
- ``developpement.py`` : le CONTRAT que le moteur du client remplit (``Developpement``, ``Fin``, ``Limite``,
  ``SubFixe``, ``SubLit``, ``Taux``, ``Texte``, ``Directions``, ``renvoi``, ``colonnes``, ``unite``) ; la substitution elle-même (``Sub``) est le moteur
  des substitutions du module acier, ``acier/substitution.py`` (les écrans s'en servent aussi) ;
- ``taux.py`` : le taux écrit (la règle de l'écran du site, une décimale ; ses seuils de couleur, copie NOMMÉE de ceux
  du site, liée par tests/test_note_a3_relecture.py) ; ``sans_taux.py`` : la note sans les taux ;
- ``conclusion.py`` : la conclusion — le verdict et TOUTES les réserves ouvertes, dessinés de la même façon dans toutes
  les notes ;
- ``cartouche.py`` : le cartouche des planches et l'en-tête des pages de suite ;
- ``document.py`` : le papier du document, la tête de la note (``doc_meta``) et l'écriture (``ecrire``) ;
- ``recapitulatif.py`` : le récapitulatif d'un document, une ligne par élément (NA4 7/7 : une source pour les
  assemblages et le choix de profilé).

MODE D'EMPLOI — ce qu'un module client fournit (les assemblages le font : ``acier/assemblages/note_a3*.py``) :

1. Son MOTEUR écrit, pour chaque vérification active, un ``developpement.Developpement`` (« où / quoi », lignes,
   dernière ligne avec Ed, Rd et η du moteur) et ses ``developpement.Limite`` (pièce, usage, ``SubFixe`` « fy/γM0 =
   355/1,00 = 355,0 ») — dans un ``developpement.py`` à lui, que seule la note lit. Un intermédiaire que le moteur ne
   garde pas y est une COPIE NOMMÉE, listée, tenue par la ligne qui l'emploie.
2. Ses cas passent l'évaluateur INDÉPENDANT des tests (``tests/note_a3_evaluateur.py`` : ``verifier_developpements``,
   ``verifier_limites``, ``mutations``) : chaque « valeurs remplacées » évaluée redonne le résultat du moteur.
3. Sa NOTE compose une ``page.Page`` :
   - ``bandeau(d) → y`` (sa tête de page 1) et ``conclusion(d, x, w) → hauteur`` (ou None) : le verdict et les
     réserves ouvertes, rien d'autre — ``conclusion.dessin(conclusion.Conclusion(verdict, etat, reserves))`` : la
     phrase du statut et de la norme, puis CHAQUE réserve ouverte (chaque alerte du moteur que la note ne lève pas),
     nommée ; jamais « + n autre(s) point(s) », jamais une hypothèse ; elle se dessine au bas de la page
     (``feuille.BAS``), le kit la POSE sous le récapitulatif, sur la dernière page de calcul ;
   - ``vues`` : des ``page.Vue(titre, fabrique)`` — ``fabrique(fs)`` refait la vue, COTÉE, avec un texte de taille
     ``fs`` (ses unités ; 0 : sa taille par défaut) — et un ``dessinateur`` (``dessins.Dessinateur`` : ``boite``,
     ``fs``, ``plus_petit_texte``, ``marge``, ``peindre``) ;
   - ``hypotheses`` : quelques phrases courtes ;
   - ``chapitres`` : ``composer.chapitre_limites(limites)`` puis, s'il en a, ses tableaux qui vérifient
     (``composer.chapitre_tableau`` : les pinces et entraxes) ;
   - ``groupes`` : ses vérifications par élément (``page.Groupe``), chacune ``composer.bloc(dev, clé, titre, réf,
     eta, ok, sans)`` ; ``composer.numeroter(chapitres, groupes)`` donne le numéro du récapitulatif ;
   - À LA SYNTHÈSE (02/01/2027 : ``Page.synthese`` et ``Page.donnees``, ``synthese=True`` à ``numeroter`` et à ``recap``) : les
     données en tableau, la vérification qui décide en grand, le tableau de toutes, puis le détail ; ``composer.ranger`` met
     chaque calcul avant celui qui le reprend, ``composer.informations`` pose en fin de note, sans verdict, le calcul d'une
     valeur que la conclusion ou une hypothèse cite ;
   - ``recap`` (``composer.recap``) et ``recap_fin`` (ses lignes de fin : les verdicts que le tableau ne porte pas,
     puis « Taux maximal … — dimensionnant : … », « Dimensionnant : … » sans les taux — le style du 10/12/2026, celui
     des notes du bureau), ``pied`` (deux lignes : références, notations), ``doc`` (``document.doc_meta(infos)``) ;
   - un RENVOI à un autre chapitre s'écrit ``developpement.renvoi(clé)`` dans une ligne « où / quoi » ou un ``Texte`` :
     ``composer.renvoyer`` le numérote (« (§ 4) ») après ``numeroter`` ;
   puis ``document.ecrire(page, apres)`` rend les octets ; ``apres(d, note)`` dessine sa planche, s'il en a une, sur
   la page neuve que le kit lui ouvre après le calcul.
   Ses textes FIXES (titres, lignes « où / quoi », hypothèses, pieds) sont courts et techniques : une ligne « où /
   quoi » ne répète ni le titre, ni la référence, ni la désignation d'une pièce que le bandeau, les limites ou les
   formules donnent déjà ; une hypothèse ne répète ni un coefficient des limites ni une valeur que le calcul imprime ;
   pas de phrase d'introduction ou de conclusion qui ne dit rien. Les contraintes s'écrivent en N/mm²
   (``developpement.unite``), un nombre négatif avec le signe moins (« −89,0 »), une ligne « où / quoi » garde la casse
   d'un symbole (« mEd », « βN » : ``composer.majuscule``).
4. Sans les taux (``sans_taux.sans_taux(doc)``), ses textes libres passent par ``sans_taux.masquer``.
5. Son générateur garde la signature de sa note (``generer_note(R, infos, chemin)``) : le site, le rapport de
   projet et le bouton « Note PDF » de son écran l'appellent tous."""
