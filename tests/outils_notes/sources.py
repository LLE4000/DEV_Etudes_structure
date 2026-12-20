# -*- coding: utf-8 -*-
"""Les SOURCES du corpus des notes (lot DH, G1) : quelles suites, quels cas de référence, quels générateurs — ce qui
DÉFINIT le corpus (dans la clé des rendus : un changement ici refait le corpus). L'orchestration est dans
``corpus.py``."""
import hashlib
import os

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
# qui a fait une note A3 n'est pas gardé (la note A3 l'est, à son générateur) — SAUF un DOCUMENT (a3 = DOCUMENT) : le
# document des assemblages que le site télécharge (garde, sommaire, RÉCAPITULATIF, puis la note A3 de chaque
# assemblage) et le rapport de projet qui partage sa garde et son récapitulatif (constat de relecture du 16/12/2026 :
# ces pages n'étaient dans aucun document du corpus). Un document est relevé en plus des notes A3 qu'il contient ; seules
# SES pages (garde, sommaire, récapitulatif : la toile qu'il peint lui-même) forment le document du corpus — ses notes
# A3 le sont déjà, à leur générateur.
DOCUMENT = "document"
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
    ("assemblages", "api_web.note_assemblages", "document", DOCUMENT),
    ("assemblages", "acier.rapport_projet", "generer_rapport", DOCUMENT),
)
# les ESSAIS DE MISE EN PAGE (lot DH, étape 3, décision R4 du 18/12/2026) : un générateur appelé pour MESURER une variante
# de mise en page — un PDF temporaire, rendu pour lire ses avertissements de débordement, effacé aussitôt — ne fait pas une
# NOTE : personne ne le lit, et il déborde quand la variante essayée ne tient pas (c'est ce qu'il mesure). Ses appels ne
# sont pas relevés : (fichier du dépôt, fonction qui fait l'essai). Le rapport A4 détaillé des doubles cornières (onglet
# « Note » de l'écran Streamlit, AUCUN chemin dans le site : ni l'écran, ni le routeur, ni une note faite par le navigateur)
# essaie sa planche en 2 puis en 3 colonnes (``rapport._essai``) : ses trois essais n'étaient pas des notes.
ESSAIS = (("acier/assemblages/poutre_poutre/doubles_cornieres/rapport.py", "_essai"),)


def dans_un_essai(cadre):
    """Le cadre de pile ``cadre`` (et ses appelants) est-il dans un ESSAI de mise en page (``ESSAIS``) ?"""
    while cadre is not None:
        f = cadre.f_code.co_filename.replace(os.sep, "/")
        if any(f.endswith("/" + fichier) and cadre.f_code.co_name == fonction for fichier, fonction in ESSAIS):
            return True
        cadre = cadre.f_back
    return False


# l'option « sans les taux » d'un DOCUMENT : où elle se lit (une note A3, elle, la lit dans ``infos["sans_taux"]``).
# ``api_web.note_assemblages.document`` : l'option de la note, ``etat["note_taux"]`` (faux : sans les taux) ; le rapport
# de projet (Streamlit) n'a pas l'option : il est rendu une fois, avec les taux.
OPTION_TAUX_DOCUMENT = {"api_web.note_assemblages:document": "note_taux"}


def variantes(e):
    """Les rendus d'une entrée : (False, True) — avec puis sans les taux — pour une note A3 et un document qui a l'option ;
    (None,) sinon."""
    if e["a3"] is True or (e["a3"] == DOCUMENT and e["cible"] in OPTION_TAUX_DOCUMENT):
        return (False, True)
    return (None,)


# les paramètres de SORTIE d'un générateur (le fichier où il écrit la note) : le rendu les met à None (``rendre.py``) —
# une note ne dépend pas de l'endroit où on l'écrit — et l'IDENTITÉ d'un document ne les lit pas (``neutre``)
PARAMS_CHEMIN = ("chemin", "path", "output_path")


def sans_chemin(fn, args, kwargs, ote=0):
    """Les entrées d'un appel de ``fn`` où chaque paramètre de SORTIE (``PARAMS_CHEMIN``) vaut None, comme au rendu : le
    fichier où une suite fait écrire la note ne la nomme pas (lot DH, étape 3, reliquat 7 : le chemin d'un fichier
    temporaire tiré au hasard renommait 58 entrées, 107 documents, à chaque corpus complet). Deux appels qui ne diffèrent
    que par lui sont le MÊME document (la sonde garde le premier : ``sonde.relever``), rendu à l'identique. ``ote`` : le
    nombre de premiers paramètres que ``args`` ne porte pas (la sonde ne copie pas ``T`` des notes A3 des assemblages).
    Les entrées telles quelles quand la signature ne se lit pas."""
    import inspect
    try:
        ps = list(inspect.signature(fn).parameters.values())[ote:]
    except (TypeError, ValueError):
        return args, kwargs
    args, kwargs = list(args), dict(kwargs)
    positionnel = True
    for i, p in enumerate(ps):
        if p.kind in (p.VAR_POSITIONAL, p.KEYWORD_ONLY, p.VAR_KEYWORD):
            positionnel = False
        if p.name not in PARAMS_CHEMIN:
            continue
        if p.name in kwargs:
            kwargs[p.name] = None
        elif positionnel and i < len(args):
            args[i] = None
    return tuple(args), kwargs


def _sans_jour(v, motifs, prof=0):
    """``v`` dont chaque date d'aujourd'hui (un objet date, ou écrite dans un texte) est remplacée par « JOUR »."""
    import datetime as _dt
    if prof > 40:
        return v
    if isinstance(v, (_dt.date, _dt.datetime)):
        return "JOUR"
    if isinstance(v, str):
        for m in motifs:
            if m in v:
                v = v.replace(m, "JOUR")
        return v
    if isinstance(v, dict):
        return {k: _sans_jour(x, motifs, prof + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_sans_jour(x, motifs, prof + 1) for x in v) if not hasattr(v, "_fields") else v
    return v


def neutre(cible, args, kwargs, fn=None, ote=0):
    """Les entrées d'un appel telles que l'EMPREINTE les lit : l'option des taux d'un document ôtée (ses deux rendus sont
    faits de toute façon : deux appels qui ne diffèrent que par elle sont le même document) ; les dates d'AUJOURD'HUI
    lues comme « JOUR » (un objet date, ou la date du jour écrite « 16/12/2026 », « 2026-12-16 », « 16.12.2026 ») — le
    nom d'un document ne change pas d'un jour à l'autre ; les paramètres de SORTIE de ``fn`` (le générateur appelé,
    quand la sonde le connaît) à None (``sans_chemin``), comme au rendu — ni d'un fichier temporaire à l'autre."""
    import datetime as _dt
    if fn is not None:
        args, kwargs = sans_chemin(fn, args, kwargs, ote)
    cle = OPTION_TAUX_DOCUMENT.get(cible)
    if cle and args and isinstance(args[0], dict) and cle in args[0]:
        args = (dict((k, v) for k, v in args[0].items() if k != cle),) + tuple(args[1:])
    j = _dt.date.today()
    motifs = (j.strftime("%d/%m/%Y"), j.strftime("%Y-%m-%d"), j.strftime("%d.%m.%Y"))
    return _sans_jour(tuple(args), motifs), _sans_jour(dict(kwargs), motifs)


def nom_document(source, genre, empreinte):
    """Le NOM d'un document relevé dans une suite : la suite, le genre et l'EMPREINTE de ses entrées (le générateur et ses
    arguments) — pas la ligne de la suite qui l'a demandé (constat de relecture du 16/12/2026 : une ligne ajoutée en tête
    d'une suite renommait ses documents, et le registre avec eux). La ligne reste une information (``origine``)."""
    return f"{source}:{genre}:{empreinte[:12]}"


def nom_fichier(ident):
    """Le nom de fichier d'un document du corpus (sans extension)."""
    return hashlib.sha1(ident.encode()).hexdigest()[:20]
