# -*- coding: utf-8 -*-
"""Les SOURCES du corpus des notes (lot DH, G1) : quelles suites, quels cas de référence, quels générateurs — ce qui
DÉFINIT le corpus (dans la clé des rendus : un changement ici refait le corpus). L'orchestration est dans
``corpus.py``."""
import collections
import hashlib
import importlib
import os
import sys

DATE_FIXE = (2026, 12, 16)      # la date des notes du corpus (une note ne change pas d'un jour à l'autre)

# les suites des notes A3 (la sonde NA7 du 14/12/2026 les jouait déjà) et les suites des autres notes (les douze de
# l'inventaire du 15/12/2026, la grille du garde-corps, la note de la Bibliothèque).
# (28/12/2026, migration vers le seul site, étape 3 — la sonde SUIT : ``test_assemblages_note`` n'est plus une source. Ses
#  seules notes du corpus venaient de sa partie « Depuis l'application » — le bouton « Générer PDF » de l'écran Streamlit et
#  ``note_a3.note_seule`` —, partie avec l'écran ; ce qu'elle contrôle encore, la note A4 des doubles cornières, n'est pas
#  une note que le site imprime. La garde du corpus l'a vu : « chaque source en donne » rougissait.)
SUITES_A3 = ("test_note_a3", "test_note_a3_substitutions", "test_note_corniere", "test_note_a3_relecture",
             "test_note_profil", "test_note_soudures", "test_note_assemblages", "test_soudures_note")
SUITES_AUTRES = ("test_note_garde_corps", "test_garde_corps_note", "test_note_garde_corps_grille",
                 "test_note_fondation_grue", "test_api_web_prix_grues", "test_note_identification", "test_note_plancher",
                 "test_charges_plancher_note", "test_note_dalle", "test_note_bois", "test_note_poutre",
                 "test_export_pdf_ndc", "test_api_web_biblio_sections_note")
# les modules dont les CAS DE RÉFÉRENCE (tests/reference_refonte/cas.py) sont joués, puis leur note demandée : TOUS
# (lot DH, étape 5 ; avant : la SAF et le Prix des grues, dont les suites ne font pas ou peu de notes). Un module sans
# note n'en donne aucune (une à trois secondes) ; la garde du corpus vérifie que la liste est celle des modules de
# cas.py : un module neuf, ou une note neuve, y entre sans qu'on y pense.
REFERENCES = ("saf", "prix_grues", "poutre", "dalle", "garde_corps", "corniere", "bois", "flambement", "profil",
              "soudures", "plancher", "age", "armatures", "catalogue", "donnees_beton", "enrobage", "sol", "taux",
              "assemblages", "fondation_grue")

# les GÉNÉRATEURS relevés : (genre, module, attribut, a3). Une note A3 est relevée à son générateur A3 (même appelée
# du dedans d'un autre générateur) et rendue avec et sans les taux ; une autre note, à l'appel le plus EXTÉRIEUR de la
# liste (``api_web.note_bois.pdf`` plutôt que ``bois.poutre.note.generer_note`` qu'il appelle) ; un appel extérieur
# qui a fait une note A3 n'est pas gardé (la note A3 l'est, à son générateur) — SAUF un DOCUMENT (a3 = DOCUMENT) : le
# document des assemblages que le site télécharge (garde, sommaire, RÉCAPITULATIF, puis la note A3 de chaque
# assemblage — constat de relecture du 16/12/2026 : ces pages n'étaient dans aucun document du corpus). Un document est relevé en plus des notes A3 qu'il contient ; seules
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
    ("dalle", "api_web.note_dalle", "document", False),
    ("poutre", "api_web.note_poutre", "pdf", False),
    ("poutre", "api_web.note_poutre", "document", False),
    ("fondation_grue", "api_web.note_fondation_grue", "pdf", False),
    ("fondation_grue", "api_web.note_fondation_grue", "generer_note", False),
    ("saf", "api_web.note_saf", "pdf", False),
    ("sections", "api_web.biblio_sections_note", "pdf", False),
    ("sections", "api_web.biblio_sections_note", "rendre", False),
    ("prix_grues", "api_web.prix_grues_rapport", "pdf", False),
    ("kit", "ndc_pdf.styles", "Style.build", False),
    ("poutre", "modules.export_pdf", "generer_rapport_pdf", False),
    ("dalle", "modules.export_pdf_dalle", "generer_rapport_pdf", False),
    ("assemblages", "api_web.note_assemblages", "document", DOCUMENT),
)
# (28/12/2026, migration vers le seul site, étape 3) ``acier.rapport_projet.generer_rapport`` — le rapport de la page projet de
# Streamlit — est retiré avec elle : il n'est plus relevé. Sa garde, son sommaire et son récapitulatif sont ceux du document
# du site (les mêmes fonctions de ``acier/rapport_projet.py``), qui reste au corpus.
# les fonctions qui font la note SANS être son générateur (``document(etat, infos, chemin)`` : la note construite, pas
# encore écrite, dont une suite lit les planches et les débords ; ``rendre(document, infos)`` : la note ET ce qu'elle a
# imprimé) sont relevées comme l'appel du générateur qui les enveloppe — « module:fonction » → l'attribut de ce
# générateur. (Lot DH, étape 5 : l'appel du dedans, ``Style.build``, ne se copie pas — le style de ces notes est une
# classe locale — et 52 états de dalle et de poutre que leurs suites essaient n'étaient dans aucun document.)
EQUIVALENTS = {"api_web.note_dalle:document": "pdf", "api_web.note_poutre:document": "pdf",
               "api_web.biblio_sections_note:rendre": "pdf"}
# un GÉNÉRATEUR passé en argument (``note_cas.pdf(plancher.NOTE, etat)``) et qui ne se copie pas — il porte une fonction
# locale — se donne par son NOM : « l'attribut NOTE de api_web.plancher », retrouvé au rendu. (Seulement quand aucun appel du
# dedans ne porte la note : la note de PLUSIEURS cas du plancher, que ``note_cas`` compose lui-même.)
Nomme = collections.namedtuple("Nomme", "module attribut")


def nom_de(x):
    """Le ``Nomme`` d'un générateur de note (``api_web.note_cas.Generateur``) posé dans un module du site, ou None."""
    if type(x).__name__ != "Generateur":
        return None
    for nom, mod in list(sys.modules.items()):
        if nom.startswith("api_web."):
            for attr, v in list(vars(mod).items()):
                if v is x:
                    return Nomme(nom, attr)
    return None


def objet(x):
    """L'objet que ``x`` nomme (``Nomme``), ou ``x`` lui-même."""
    return getattr(importlib.import_module(x.module), x.attribut) if isinstance(x, Nomme) else x


# une note qu'aucune entrée ne porte est PERDUE pour les gardes (la sonde le relève, la garde du corpus rougit), SAUF ces
# appels-là, nommés — (source, générateur) : pourquoi ce n'est pas une note du site
PAS_DES_NOTES = {
    ("test_note_dalle", "ndc_pdf.styles:Style.build"):
        "la suite construit elle-même les planches d'un état déjà relevé, pour comparer deux dessinateurs de la coupe",
}
# (28/12/2026, étape 3) l'exception de ``test_assemblages_note`` (sa note A4 des doubles cornières, aucun chemin dans le
# site) part avec la suite, qui n'est plus une source du corpus.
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
