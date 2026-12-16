# -*- coding: utf-8 -*-
"""Les SOURCES du corpus des notes (lot DH, G1) : quelles suites, quels cas de référence, quels générateurs — ce qui
DÉFINIT le corpus (dans la clé des rendus : un changement ici refait le corpus). L'orchestration est dans
``corpus.py``."""
import hashlib

DATE_FIXE = (2026, 12, 16)      # la date des notes du corpus (une note ne change pas d'un jour à l'autre)

# les neuf suites des notes A3 (la sonde NA7 du 14/12/2026 les jouait déjà) et les suites des autres notes (les douze
# de l'inventaire du 15/12/2026, la grille du garde-corps, la note de la Bibliothèque)
SUITES_A3 = ("test_note_a3", "test_note_a3_substitutions", "test_note_corniere", "test_note_a3_relecture",
             "test_note_profil", "test_note_soudures", "test_note_assemblages", "test_assemblages_note",
             "test_soudures_note")
SUITES_AUTRES = ("test_note_garde_corps", "test_garde_corps_note", "test_note_garde_corps_grille",
                 "test_note_fondation_grue", "test_api_web_prix_grues", "test_note_identification", "test_note_plancher",
                 "test_charges_plancher_note", "test_note_dalle", "test_note_bois", "test_note_poutre",
                 "test_export_pdf_ndc", "test_api_web_biblio_sections_note")
# les modules dont les cas de référence donnent des notes que les suites ne font pas (ou peu) : la note SAF (les suites
# de la SAF durent 757 et 1 522 s), le rapport du Prix des grues et son « Rapport du projet »
REFERENCES = ("saf", "prix_grues")

# les GÉNÉRATEURS relevés : (genre, module, attribut, a3). Une note A3 est relevée à son générateur A3 (même appelée
# du dedans d'un autre générateur) et rendue avec et sans les taux ; une autre note, à l'appel le plus EXTÉRIEUR de la
# liste (``api_web.note_bois.pdf`` plutôt que ``bois.poutre.note.generer_note`` qu'il appelle) ; un appel extérieur
# qui a fait une note A3 n'est pas gardé (la note A3 l'est, à son générateur).
ENTREES = (
    ("profil", "api_web.note_profil_a3", "generer_note", True),
    ("corniere", "acier.corniere.note_a3", "generer_note", True),
    ("soudures", "acier.soudures.note", "_document", True),
    ("assemblages", "acier.assemblages.note_a3", "generer", True),
    ("garde_corps", "acier.garde_corps.note", "generer_note", False),
    ("plancher", "plancher.charges.note", "generer_note", False),
    ("cas", "api_web.note_cas", "pdf", False),
    ("bois", "api_web.note_bois", "pdf", False),
    ("bois", "bois.poutre.note", "generer_note", False),
    ("dalle", "api_web.note_dalle", "pdf", False),
    ("poutre", "api_web.note_poutre", "pdf", False),
    ("fondation_grue", "api_web.note_fondation_grue", "pdf", False),
    ("fondation_grue", "api_web.note_fondation_grue", "generer_note", False),
    ("saf", "api_web.note_saf", "pdf", False),
    ("sections", "api_web.biblio_sections_note", "pdf", False),
    ("prix_grues", "api_web.prix_grues_rapport", "pdf", False),
    ("kit", "ndc_pdf.styles", "Style.build", False),
    ("poutre", "modules.export_pdf", "generer_rapport_pdf", False),
    ("dalle", "modules.export_pdf_dalle", "generer_rapport_pdf", False),
)


def nom_fichier(ident):
    """Le nom de fichier d'un document du corpus (sans extension)."""
    return hashlib.sha1(ident.encode()).hexdigest()[:20]
