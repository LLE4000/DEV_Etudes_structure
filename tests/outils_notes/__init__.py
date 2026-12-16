# -*- coding: utf-8 -*-
"""Les OUTILS des gardes de classe des notes (lot DH, correction G1 du 16/12/2026) — partagés par les quatre suites
``tests/test_coupures_notes.py``, ``test_textes_dessins.py``, ``test_sans_taux_valeurs.py`` et
``test_point_decimal_notes.py`` :

- ``corpus`` : le CORPUS des notes, fait par les suites du dépôt (leurs cas, rejoués proprement, avec et sans les
  taux pour les notes A3), généré UNE fois et gardé sur disque sous l'empreinte de tout le code qui fait les notes ;
- ``sonde`` et ``rendre`` : les deux temps de la génération (relever les entrées des générateurs pendant qu'une suite
  tourne ; rendre chaque entrée, relevé des textes allumé) ;
- ``lecture_pdf`` et ``occultation`` : la lecture du PDF comme l'œil (lignes, encre des lettres, lettres hors découpe,
  texte caché par ce qui est peint après lui) ;
- ``juge_*`` : les juges, un par garde, écrits UNE fois, indépendants des règles qu'ils jugent ;
- ``registre`` : les registres des fautes connues (``tests/donnees/registres/*.json``) — ils ne peuvent que rétrécir ;
  ``ecrire_registres`` (hors suite) les écrit la première fois."""
