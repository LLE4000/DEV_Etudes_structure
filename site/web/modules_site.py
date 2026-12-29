# -*- coding: utf-8 -*-
"""Les MODULES du site « Stab Méthodes » tels que l'accueil les présente : les familles et leur ordre (FAMILLES), le nom
affiché de chaque module, son pictogramme (MOD), ceux que l'accueil ne liste plus (MASQUES), le logo, et les icônes
(``icon`` : site/icones, Lucide, licence ISC).

Une SOURCE : la construction du site (site/web/construire.py) et le générateur des maquettes
(site/maquettes/construire.py) la lisent tous deux. (29/12/2026, migration vers le seul site, étape 6.) Ces lignes vivaient
dans le générateur des maquettes, où la construction du site allait les prendre ; elles n'ont pas changé, sauf le dossier
des icônes, qui a suivi (site/maquettes/icones → site/icones). Bibliothèque standard seule ; hors du paquet du moteur, et
jamais publié (site/web/.assetsignore).
"""
import html
import os
import re

ICONES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "icones")


def icon(nom: str, cls: str = "i") -> str:
    """Une icône Lucide (licence ISC, icones/LICENSE), sans taille fixe : la charte la dimensionne."""
    src = open(os.path.join(ICONES, nom + ".svg"), encoding="utf-8").read()
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S).strip()
    src = re.sub(r'class="[^"]*"', f'class="{cls}"', src, count=1)
    return re.sub(r'\s(width|height)="24"', "", src)


def glyph(trace: str) -> str:
    return (f'<svg class="i" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round">{trace}</svg>')


# les pictogrammes des modules, dessinés pour la charte (24 × 24, trait 1,6)
MOD = {
    "poutre": glyph('<rect x="3" y="8.5" width="18" height="5.5" rx="1"/><path d="M6 14l-2.2 4h4.4zM18 14l-2.2 4h4.4z"/>'
                    '<circle cx="7.5" cy="12" r=".7" fill="currentColor"/><circle cx="12" cy="12" r=".7" fill="currentColor"/><circle cx="16.5" cy="12" r=".7" fill="currentColor"/>'),
    "dalle": glyph('<path d="M3 12.5 8 8h13l-5 4.5z"/><path d="M3 12.5V15h13v-2.5M16 15l5-4.5V8"/>'),
    "predalle": glyph('<path d="M3 12.5 8 8h13l-5 4.5z"/><path d="M3 12.5V15h13v-2.5M16 15l5-4.5V8M8.3 12.5l4.6-4.5M12.2 12.5l4.6-4.5"/>'),
    "plancher": glyph('<path d="M3 17h18M5 20l2-3M9 20l2-3M13 20l2-3M17 20l2-3"/><path d="M7 4v8M5 10l2 2 2-2M12 4v8M10 10l2 2 2-2M17 4v8M15 10l2 2 2-2"/>'),
    "taux": glyph('<rect x="3" y="5" width="18" height="14" rx="1.5"/><circle cx="7" cy="15.5" r="1.1" fill="currentColor"/><circle cx="10.3" cy="15.5" r="1.1" fill="currentColor"/>'
                  '<circle cx="13.7" cy="15.5" r="1.1" fill="currentColor"/><circle cx="17" cy="15.5" r="1.1" fill="currentColor"/>'),
    "enrobage": glyph('<rect x="4" y="4" width="16" height="16" rx="1.5"/><circle cx="12" cy="10" r="2.6"/><path d="M12 12.6V20M10.5 18.5h3"/>'),
    "age": glyph('<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>'),
    "armatures": glyph('<rect x="3" y="4.5" width="18" height="15" rx="1.5"/><path d="M3 9.5h18M9 9.5v10M15 9.5v10"/>'),
    # l'aide-mémoire : une fiche de données (lignes de texte) et la section d'une barre
    "donnees_beton": glyph('<path d="M6 3.5h9l3.5 3.5v13.5H6z"/><path d="M15 3.5V7h3.5M8.8 10.5h6.4M8.8 13.5h3.6"/>'
                           '<circle cx="14.6" cy="16.6" r="1.9" fill="currentColor" fill-opacity=".18"/>'),
    # la fondation de grue : le mât et sa flèche sur un massif porté par deux pieux
    "fondation_grue": glyph('<path d="M4 14.5h16v3.5H4z"/><path d="M7.5 18v3M16.5 18v3"/><path d="M12 14.5V3.5M7 6.5l5-3h7.5M19.5 3.5v3"/>'),
    "profil": glyph('<path d="M5 4h14v3h-5.6v10H19v3H5v-3h5.6V7H5z"/>'),
    "catalogue": glyph('<rect x="3.5" y="4" width="17" height="16" rx="1.5"/><path d="M8 8h3.4M9.7 8v8M8 16h3.4M14 8.5h3M14 12h3M14 15.5h3"/>'),
    "corniere": glyph('<path d="M7 4v16h12v-3H10V4z"/>'),
    "flambement": glyph('<path d="M8 3.5h8M8 20.5h8"/><path d="M12 3.5c4.2 5 4.2 12 0 17"/><path d="M12 3.5v0M12 20.5"/>'),
    "assemblages": glyph('<rect x="4" y="5" width="16" height="14" rx="1.5"/><circle cx="8.3" cy="9.3" r="1.3"/><circle cx="15.7" cy="9.3" r="1.3"/>'
                         '<circle cx="8.3" cy="14.7" r="1.3"/><circle cx="15.7" cy="14.7" r="1.3"/>'),
    "soudures": glyph('<path d="M3 16h11M14 16l6-7.5"/><path d="M6.5 16v-4.5l4.5 4.5" fill="currentColor" fill-opacity=".18"/>'),
    "garde_corps": glyph('<path d="M3 6.5h18M3 16.5h18M3 20h18"/><path d="M5 6.5V20M19 6.5V20M9.5 6.5v10M12 6.5v10M14.5 6.5v10"/>'),
    "bois": glyph('<rect x="3" y="8" width="18" height="8" rx="1"/><path d="M5.5 11c2.5-1.2 5 1.2 7.5 0s4.5-1.2 5.5 0M5.5 13.5c2.5 1.2 5-1.2 7.5 0"/>'),
    # le générateur SAF (fondation de grue) : la dalle vue en plan, ses quatre appuis, le centre du châssis
    "saf": glyph('<rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/><rect x="6.6" y="6.6" width="2.6" height="2.6"/><rect x="14.8" y="6.6" width="2.6" height="2.6"/>'
                 '<rect x="6.6" y="14.8" width="2.6" height="2.6"/><rect x="14.8" y="14.8" width="2.6" height="2.6"/><path d="M12 10.3v3.4M10.3 12h3.4"/>'),
    # le prix des grues : une grue à tour (mât, flèche, contre-flèche, crochet) et le signe de l'euro
    "prix_grues": glyph('<path d="M6.5 21V4.5M3 4.5h16.5M6.5 4.5 9 2.5l2.5 2M15.5 4.5v4"/><path d="M14.4 8.5h2.2v1.6h-2.2z"/>'
                        '<path d="M4 21h5"/><path d="M19.6 14.4a3 3 0 1 0 0 4.2M14.8 15.6h3.2M14.8 17.3h3.2"/>'),
    "sol": glyph('<rect x="6.5" y="4" width="11" height="4" rx=".8"/><path d="M8.5 8l-1.2 1.4 2.4 1.4-2.4 1.4 2.4 1.4-1.2 1.4M15.5 8l-1.2 1.4 2.4 1.4-2.4 1.4 2.4 1.4-1.2 1.4"/>'
                  '<path d="M3 17h18M5 20l2.5-3M10 20l2.5-3M15 20l2.5-3"/>'),
}

LOGO = ('<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5 6h14M5 18h14M12 6v12"/><path d="M8.5 6v0M15.5 18" /></svg>')

# les modules du bureau : le titre seul dit ce que fait le module (retour du bureau, 06/11/2026)
FAMILLES = [
    ("beton", "Béton", [("poutre", "Poutres béton armé"), ("dalle", "Dalles béton armé"), ("predalle", "Prédalles"),
                        ("plancher", "Charges sur plancher"), ("fondation_grue", "Fondations de grues"),
                        ("taux", "Taux d'armature"), ("enrobage", "Enrobage"),
                        ("age", "Maturité du béton"), ("armatures", "Tableau des armatures"),
                        ("donnees_beton", "Données béton")]),
    ("acier", "Acier", [("profil", "Choix de profilé"), ("catalogue", "Catalogue des profilés"), ("corniere", "Cornières"),
                        ("flambement", "Flambement"), ("assemblages", "Assemblages métalliques"), ("soudures", "Soudures")]),
    ("autres", "Autres", [("garde_corps", "Garde-corps"), ("bois", "Poutres bois"), ("sol", "Rigidité du sol"),
                          ("saf", "Générateur SAF"), ("prix_grues", "Prix des grues")]),
]

# les modules MASQUÉS (docs/site/BIBLIOTHEQUES.md § 2.1) : des consultations que la Bibliothèque Béton armé remplace,
# le « Catalogue des profilés » que la Bibliothèque Acier porte désormais (BIB5, rubrique « Profilés ») — et « predalle »,
# que « Dalles béton armé » a absorbé (docs/site/DALLES_FUSION.md § 2.4 : une seule carte « Dalles béton armé » ; la page
# des prédalles redirige vers celle des dalles). Leurs pages restent servies (une note existante s'ouvre encore,
# js/modules.js les connaît), mais l'accueil, le volet « Modules » et la fenêtre « Nouvelle note » ne les listent plus —
# ici (les maquettes) comme sur le site ; leur retrait définitif se décidera avec le bureau.
MASQUES = ("donnees_beton", "armatures", "enrobage", "predalle", "catalogue")


def listes(mods) -> list:
    """Les modules d'une famille tels que l'accueil les LISTE : sans les masqués (une seule source pour les maquettes et
    le site, qui lit MASQUES)."""
    return [(k, n) for k, n in mods if k not in MASQUES]


def esc(s) -> str:
    return html.escape(str(s), quote=False)
