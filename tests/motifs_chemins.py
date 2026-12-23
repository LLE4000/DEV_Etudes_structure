# -*- coding: utf-8 -*-
"""Les motifs d'un CHEMIN DU DÉPÔT dans un texte que l'utilisateur lit (lot DH, étape 4, P11 — un repère interne) : un
chemin de fichier de toute extension, un chemin d'un MODULE du dépôt (« acier/resistances.Fv_Rd ») — jamais dans une
adresse (« https://… ») : le motif ne commence pas après « / », « : », « . », « @ ».

Une SOURCE, deux lecteurs : la garde des repères de l'écran (tests/test_reperes_ecrans.py, ``MOTIFS_ECRAN``) et la suite
de la note de la Section quelconque (tests/test_api_web_biblio_sections_note.py). Ce fichier n'importe RIEN des gardes
(tests/outils_gardes/) : une suite qui fait des notes du corpus ne charge aucun fichier hors de la clé du corpus — la
garde du corpus (tests/outils_notes/gardes.py) le refuse au corpus complet ; elle avait trouvé, au Traitement de
l'étape 4 (22/12/2026), la suite de la note de la Section quelconque qui chargeait tests/outils_gardes/rejeu.py en
important la garde de l'écran pour ces deux motifs."""
import re

DOSSIERS_DU_DEPOT = ("acier", "api_web", "beton", "bois", "docs", "grues", "modules", "ndc_pdf", "outils", "plancher", "rdm",
                     "site", "sol", "tests", "tools", "wasm")
MOTIFS_ECRAN = (
    ("repère interne : chemin d'un fichier du dépôt (toute extension)",
     re.compile(r"(?<![\w/:.@-])[\w-]+(?:/[\w.-]+)+\.(?:py|json|js|mjs|md|csv|txt|pkl)\b")),
    ("repère interne : chemin d'un module du dépôt",
     re.compile(r"(?<![\w/:.@-])(?:" + "|".join(DOSSIERS_DU_DEPOT) + r")/[\w/.-]*\w")),
)
