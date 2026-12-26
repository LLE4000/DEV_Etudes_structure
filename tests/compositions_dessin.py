# -*- coding: utf-8 -*-
"""Lire un dessin de l'écran dans une suite (lot DH, étape 5, E2b) : un dessin porte jusqu'à trois COMPOSITIONS — le PC, la tablette
debout, le téléphone (api_web/dessin_formats.py, docs/site/DESSINS_ECRAN.md) — dans un seul ``<svg class="dx">``. Une suite qui compte les
traits d'un dessin les compte sur UNE composition (``pc``) ; une suite qui en lit les phrases les lit dépliées (``phrases``)."""
import html
import re


def compositions(svg: str) -> dict:
    """{« l », « m », « e » : le <svg> de la composition} ; un dessin seul : {« l » : lui-même}."""
    if not re.match(r'\s*<svg\b[^>]*\sclass="dx[ "]', svg):
        return {"l": svg}
    return {m[len('<svg class="dx-')]: ferme(m) for m in re.split(r'(?=<svg class="dx-[lme][ "])', svg)[1:]}


def ferme(morceau: str) -> str:
    """Le morceau qui commence par un <svg>, jusqu'à SA fermeture."""
    n = 0
    for m in re.finditer(r"<svg\b|</svg>", morceau):
        n += 1 if m.group(0) == "<svg" else -1
        if n == 0:
            return morceau[:m.end()]
    return morceau


def dessin(bloc: str) -> str:
    """Le premier dessin à compositions d'un BLOC de la page (la comparaison du catalogue : un dessin, puis son tableau)."""
    m = re.search(r'<svg\b[^>]*\sclass="dx[ "]', bloc)
    return ferme(bloc[m.start():]) if m else bloc


def seule(bloc: str) -> str:
    """Un bloc de la page dont chaque dessin ne garde que la composition du PC : un nombre du dessin s'y lit une fois."""
    while m := re.search(r'<svg class="dx-[me][ "]', bloc):
        bloc = bloc[:m.start()] + bloc[m.start() + len(ferme(bloc[m.start():])):]
    return bloc


def pc(svg: str) -> str:
    """La composition du PC (celle d'un dessin seul : lui-même)."""
    return compositions(svg)["l"]


def textes(svg: str) -> list:
    """Les textes d'un dessin, un par <text> (ses indices collés à lui)."""
    return [html.unescape(re.sub(r"<[^>]+>", "", t)).strip() for t in re.findall(r"<text\b[^>]*>(.*?)</text>", svg, re.S)]


def phrases(svg: str) -> str:
    """Les textes de la composition du PC bout à bout : une phrase repliée sur deux lignes s'y relit d'un trait."""
    return re.sub(r"\s+", " ", " ".join(textes(pc(svg))))


def identifiant(svg: str) -> str:
    """L'identifiant du dessin (celui de son <svg> du dehors)."""
    m = re.match(r'\s*<svg\b[^>]*?\sid="([^"]+)"', svg)
    return m.group(1) if m else ""
