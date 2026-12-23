#!/usr/bin/env python3
"""Range les planches de la proposition « garde-corps » dans les images de la documentation, allégées.

    python3 site/maquettes/garde_corps/ranger.py <planches> [<destination>]

Chaque planche (un PNG écrit par ``planches.js``) est ramenée à une palette de 256 couleurs, sans tramage : ses
``EXACTES`` couleurs les plus fréquentes (les aplats : fonds, textes, ombres) sont gardées telles quelles, le reste de la
palette est choisi sur l'image. Elle est ensuite comparée à l'original point par point : si une composante s'écarte de
plus de ``ECART_MAX``, la planche est gardée telle quelle, sans perte. Les fichiers rangés s'appellent
``garde_corps_proposition_<nn>_<nom>.png`` ; la destination par défaut est ``docs/acier/images``. Demande Pillow (un
outil des maquettes, pas une dépendance du site).
"""
import os
import re
import sys

from PIL import Image, ImageChops

ECART_MAX = 16          # sur 255, par composante, et seulement sur des bords de lettres ou de traits
EXACTES = 64            # les couleurs les plus fréquentes, gardées exactes (plus de 95 % des points d'une planche)
PREFIXE = "garde_corps_proposition_"
RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def palette(im: Image.Image) -> Image.Image:
    """L'image en 256 couleurs : les ``EXACTES`` plus fréquentes telles quelles, les autres choisies sur l'image."""
    frequentes = [c for _, c in sorted(im.getcolors(maxcolors=1 << 24), reverse=True)[:EXACTES]]
    reste = im.quantize(colors=256 - len(frequentes), method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
    brut = reste.getpalette()[: 3 * (256 - len(frequentes))]
    couleurs = list(dict.fromkeys(frequentes + [tuple(brut[i:i + 3]) for i in range(0, len(brut), 3)]))[:256]
    modele = Image.new("P", (1, 1))
    modele.putpalette([v for c in couleurs for v in c] + [0] * (768 - 3 * len(couleurs)))
    return im.quantize(palette=modele, dither=Image.Dither.NONE)


def alleger(source: str, cible: str) -> str:
    """Écrit ``cible`` : la palette si elle est fidèle, sinon l'original. Rend ce qui a été fait, en clair."""
    im = Image.open(source).convert("RGB")
    pal = palette(im)
    ecart = max(hi for _, hi in ImageChops.difference(im, pal.convert("RGB")).getextrema())
    if ecart <= ECART_MAX:
        pal.save(cible, "PNG", optimize=True)
        fait = f"palette, écart maximal {ecart}"
    else:
        im.save(cible, "PNG", optimize=True)
        fait = f"sans perte (la palette s'écartait de {ecart})"
    return f"{os.path.basename(cible)} : {im.width} × {im.height} px, {os.path.getsize(cible) // 1024} Ko, {fait}"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    planches = argv[1]
    destination = argv[2] if len(argv) > 2 else os.path.join(RACINE, "docs", "acier", "images")
    os.makedirs(destination, exist_ok=True)
    noms = sorted(f for f in os.listdir(planches) if re.match(r"\d\d_.+\.png$", f))
    if not noms:
        print(f"Aucune planche dans {planches}.")
        return 1
    for f in noms:
        print(alleger(os.path.join(planches, f), os.path.join(destination, PREFIXE + f)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
