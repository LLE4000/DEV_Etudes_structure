#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""La police du site, faite UNE fois : Inter et Inter Display 4.000 (SIL Open Font License 1.1), réduites aux signes que
le site écrit, une graisse par fichier, en woff2, avec leurs règles ``@font-face``.

    /usr/bin/python3.12 site/web/outils/polices.py [dossier des .otf]     (/usr/share/fonts/opentype/inter par défaut)

Pourquoi elle est livrée (23/12/2026) : la charte nommait « Inter » sans la servir. Une machine qui ne l'a pas (un téléphone,
un poste Windows) écrivait le site dans SA police : des mots plus larges ou plus étroits que ceux que les contrôles mesurent,
donc des lignes coupées, des étiquettes et des colonnes que personne ne voyait ici. Livrée, la police mesurée est la police lue.

Ce que l'outil écrit :
- ``site/web/polices/<nom>-<graisse>[i].<empreinte>.woff2`` : l'empreinte du contenu est dans le NOM (l'adresse change avec le
  fichier ; ``_headers`` la garde un an) ;
- ``site/web/polices/LICENCE-Inter.txt`` n'est PAS écrit ici : c'est le texte de la licence, posé une fois ;
- le bloc entre les deux repères « polices » de ``site/maquettes/charte.css`` (la construction la copie dans css/charte.css).

Les fichiers ne se refont que si la liste des signes ou des graisses change (tests/test_polices_site.py le dit). Outil de poste :
fontTools et brotli, jamais chargés par le site ni par la construction.
"""
import hashlib
import io
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(ICI)
CHARTE = os.path.join(os.path.dirname(WEB), "maquettes", "charte.css")
DOSSIER = os.path.join(WEB, "polices")
SOURCE = "/usr/share/fonts/opentype/inter"

# (famille, fichier source, nom publié, graisses couvertes, style). Les bornes sont celles que le navigateur applique aux
# fichiers installés (mesuré le 23/12/2026) : 650 et 750 s'écrivent en gras (700), 550 en demi (500), 620 en semi-gras (600).
FICHES = (
    ("Inter", "Inter-Regular", "inter-400", "400", "normal"),
    ("Inter", "Inter-Medium", "inter-500", "450 550", "normal"),
    ("Inter", "Inter-SemiBold", "inter-600", "600 649", "normal"),
    ("Inter", "Inter-Bold", "inter-700", "650 799", "normal"),
    ("Inter", "Inter-ExtraBold", "inter-800", "800 900", "normal"),
    ("Inter", "Inter-Italic", "inter-400i", "400", "italic"),
    ("Inter", "Inter-MediumItalic", "inter-500i", "450 550", "italic"),
    ("Inter", "Inter-SemiBoldItalic", "inter-600i", "600 649", "italic"),
    ("Inter", "Inter-BoldItalic", "inter-700i", "650 900", "italic"),
    ("Inter Display", "InterDisplay-SemiBold", "inter-display-600", "400 649", "normal"),
    ("Inter Display", "InterDisplay-Bold", "inter-display-700", "650 799", "normal"),
    ("Inter Display", "InterDisplay-ExtraBold", "inter-display-800", "800 900", "normal"),
)
# les blocs Unicode gardés ENTIERS (ce que la police en porte) : un nom de personne ou de chantier s'écrit avec toutes les
# lettres d'Europe occidentale et centrale, une formule avec n'importe quelle lettre grecque, un indice avec n'importe quel
# chiffre ; le reste s'écrit dans la police de l'appareil, comme avant. tests/test_polices_site.py compare cette liste à
# chaque signe du code : un signe que la police porte et que la liste oublie fait rougir.
BLOCS = ((0x0020, 0x007E), (0x00A0, 0x017F), (0x0192, 0x0192), (0x01BD, 0x01BD), (0x02B3, 0x02B3), (0x02C6, 0x02DD),
         (0x0300, 0x0304), (0x0370, 0x03FF), (0x0424, 0x0424), (0x1D49, 0x1D49), (0x1D62, 0x1D66), (0x1D9C, 0x1D9C),
         (0x1F00, 0x1F00), (0x2000, 0x206F), (0x2070, 0x209F), (0x20AC, 0x20AC), (0x2113, 0x2126), (0x2150, 0x215E),
         (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2300, 0x23FF), (0x2460, 0x2473), (0x24D8, 0x24D8), (0x25A0, 0x25FF),
         (0x2600, 0x26FF), (0x2700, 0x27BF), (0x27C0, 0x27FF))
TRAITS = ["kern", "mark", "mkmk", "ccmp", "locl", "calt", "liga", "clig", "tnum"]      # « tabular-nums » : tnum
DEBUT, FIN = "/* >>> polices (site/web/outils/polices.py) */", "/* <<< polices */"


def reduire(chemin: str) -> bytes:
    """Le fichier ``chemin`` réduit aux blocs, en woff2 (toujours les mêmes octets pour la même source)."""
    from fontTools import subset
    from fontTools.ttLib import TTFont
    police = TTFont(chemin, recalcTimestamp=False)
    o = subset.Options()
    o.layout_features, o.hinting, o.notdef_outline, o.name_IDs = TRAITS, True, True, [0, 1, 2, 3, 4, 5, 6, 13, 14, 16, 17]
    o.flavor, o.recalc_timestamp, o.glyph_names, o.drop_tables = "woff2", False, False, subset.Options().drop_tables + ["DSIG"]
    s = subset.Subsetter(o)
    s.populate(unicodes=[c for a, b in BLOCS for c in range(a, b + 1)])
    s.subset(police)
    police.flavor = "woff2"
    sortie = io.BytesIO()
    police.save(sortie)
    return sortie.getvalue()


def bloc(fiches) -> str:
    """Les règles ``@font-face`` : une par fichier. « swap » : le texte s'écrit tout de suite, même si la police tarde."""
    r = [DEBUT]
    for famille, fichier, graisses, style in fiches:
        r.append(f'@font-face {{ font-family: "{famille}"; font-style: {style}; font-weight: {graisses}; font-display: swap;\n'
                 f'  src: url("../polices/{fichier}") format("woff2"); }}')
    r.append(FIN)
    return "\n".join(r)


def poser(charte: str, texte: str) -> str:
    """La charte avec son bloc de polices : remplacé s'il existe, sinon posé juste avant « :root »."""
    if DEBUT in charte:
        return re.sub(re.escape(DEBUT) + r".*?" + re.escape(FIN), lambda _: texte, charte, count=1, flags=re.S)
    return charte.replace(":root {", texte + "\n\n:root {", 1)


def main(source: str = SOURCE) -> None:
    os.makedirs(DOSSIER, exist_ok=True)
    fiches, gardes = [], set()
    for famille, src, nom, graisses, style in FICHES:
        octets = reduire(os.path.join(source, src + ".otf"))
        fichier = f"{nom}.{hashlib.sha256(octets).hexdigest()[:10]}.woff2"
        with open(os.path.join(DOSSIER, fichier), "wb") as f:
            f.write(octets)
        gardes.add(fichier)
        fiches.append((famille, fichier, graisses, style))
        print(f"{fichier:42s} {len(octets) / 1024:6.1f} ko")
    for f in os.listdir(DOSSIER):
        if f.endswith(".woff2") and f not in gardes:
            os.remove(os.path.join(DOSSIER, f))
    with open(CHARTE, encoding="utf-8") as f:
        charte = f.read()
    with open(CHARTE, "w", encoding="utf-8") as f:
        f.write(poser(charte, bloc(fiches)))


if __name__ == "__main__":
    main(*sys.argv[1:2])
