# -*- coding: utf-8 -*-
"""LES DESSINS DU KIT, composés pour l'écran (lot DH, étape 5, E2b ; règle : ``docs/site/DESSINS_ECRAN.md``).

La cornière, les assemblages et le garde-corps partagent leurs dessins avec leurs notes : des scènes (``Dessin`` : le kit de
``acier/assemblages/poutre_poutre/doubles_cornieres/schemas.py``) que chaque support peint à sa façon. À l'écran, la même scène se
lit sur trois feuilles — le PC et la tablette couchée, la tablette debout (basse et large), le téléphone (étroit) : ici, ses
textes sont grandis jusqu'à 9 px sur chacune, AVANT que ses étiquettes se rangent (la passe commune, ``acier/etiquettes.py`` :
``serrer`` puis, au rendu, ``degager``) ; un schéma qui sait se construire autour d'une taille de texte (``refaire`` : le ``Papier``
du garde-corps) le fait. La pièce, ses cotes et ses gestes ne changent pas ; une feuille où le dessin se lit déjà garde le dessin
tel quel.

Rien n'est calculé ici : ni une cote, ni un effort.
"""
from dataclasses import replace
from typing import Callable, Optional, Sequence, Tuple

from . import commun as C
from . import dessin_formats as DF

try:
    from acier import etiquettes as ET
except ImportError:              # (avant la fusion de l'étape 5 : la passe des étiquettes n'est pas encore dans cette copie)
    ET = None


MENTION = 40                     # signes : au-delà, un texte posé SOUS la pièce est une phrase — elle se replie à la largeur du dessin


def _porte_texte(p) -> bool:
    return bool(p.get("t") == "text" and str(p.get("txt") or "").strip()) or any(_porte_texte(e) for e in p.get("enfants") or ())


class _Scene:
    """Une scène prête à grandir : ses formes, mesurées une fois (le maillage d'une carte de contraintes en a des milliers), ses
    primitives à textes, ses phrases du bas."""

    def __init__(self, dessin):
        self.dessin = dessin
        listes = [list(dessin.corps), list(dessin.cotes), list(dessin.cartouche or [])]
        self.fixe = ET.etendue([p for l in listes for p in l if not _porte_texte(p)], C.largeur_ecran)
        bas = self.fixe.y1 if self.fixe else float("-inf")
        phrases = [p for p in listes[0] if p.get("t") == "text" and len(str(p["txt"])) >= MENTION and p.get("y") is not None and p["y"] - p["size"] > bas]
        self.phrases = [m for p in sorted(phrases, key=lambda p: p["y"]) for m in str(p["txt"]).split(" · ")]
        self.listes = [[p for p in l if not any(p is q for q in phrases)] for l in listes]
        self.textes = [[i for i, p in enumerate(l) if _porte_texte(p)] for l in self.listes]

    def a(self, taille: float):
        """La scène dont aucun texte n'est sous ``taille`` (ses unités), sa boîte serrée contre ses formes et ses textes."""
        listes, bs = [list(l) for l in self.listes], [self.fixe] if self.fixe else []
        for l, idx in zip(listes, self.textes):
            neufs = ET.grandir([l[i] for i in idx], C.largeur_ecran, taille)
            for i, p in zip(idx, neufs):
                l[i] = p
            b = ET.etendue(neufs, C.largeur_ecran) if neufs else None
            if b:
                bs.append(b)
        m = 0.18 * max(taille, self.dessin.fs or 0.0)
        x0, y0, x1, y1 = min(b.x0 for b in bs) - m, min(b.y0 for b in bs) - m, max(b.x1 for b in bs) + m, max(b.y1 for b in bs) + m
        d = replace(self.dessin, viewbox=(x0, y0, x1 - x0, y1 - y0), corps=listes[0], cotes=listes[1],
                    cartouche=listes[2] if self.dessin.cartouche else self.dessin.cartouche)
        return ET.legender(d, self.phrases, C.largeur_ecran, taille) if self.phrases else d


def _echelle(dessin, places: Sequence[Tuple[float, float]]) -> float:
    """px par unité, sur la plus serrée des ``places``."""
    _x, _y, l, h = dessin.viewbox
    return min(min(pl / l, ph / h) for pl, ph in places)


def composition(dessin, rendre: Callable[..., str], ident: str, places: Sequence[Tuple[float, float]],
                refaire: Optional[Callable[[float, bool], object]] = None) -> str:
    """Le dessin pour ces ``places`` : tel quel s'il s'y lit, sinon grandi jusqu'à ce que son plus petit texte y fasse 9 px.
    ``refaire(taille, fini)`` : la scène construite autour de cette taille (``fini`` faux : une ébauche, pour chercher l'échelle)."""
    svg = rendre(dessin, ident)
    t = DF.taille(svg, places)
    if t >= DF.PETIT:
        return svg
    taille = DF.plus_petit(svg) * 1.01 * DF.PETIT / t
    refaire = refaire or (lambda scene: lambda taille, _fini: scene.a(taille))(_Scene(dessin))
    for _ in range(3):
        for _ in range(8):                                        # (la boîte grandit avec les textes : l'échelle se cherche sans peindre)
            ebauche = refaire(taille, False)
            v = taille * _echelle(ebauche, places)
            if v >= DF.PETIT:
                break
            taille *= 1.02 * DF.PETIT / v
        neuf = rendre(refaire(taille, True), ident)
        v = DF.taille(neuf, places)
        if v > t:
            svg, t = neuf, v
        if v >= DF.PETIT:
            break
        taille *= 1.02 * DF.PETIT / v                             # (une étiquette sans place est passée en légende, sous le dessin)
    return svg


def compositions(ident: str, titre: str, dessin, rendre: Callable[..., str], refaire: Optional[Callable[[float, bool], object]] = None) -> str:
    """Le dessin d'une vue de l'écran, ses compositions (``dessin_formats.deux``) ; ``rendre(dessin, ident)`` : son peintre SVG (une
    vue qui n'est pas un seul dessin — un bloc de la page — est rendue telle quelle)."""
    seul = rendre(dessin, ident)
    if ET is None or not seul.lstrip().startswith("<svg"):
        return seul
    if all(DF.taille(seul, places) >= DF.PETIT for places in DF.FEUILLES):
        return seul
    large, debout, etroit = (composition(dessin, rendre, f"{ident}_{n}", places, refaire) for n, places in zip("lme", DF.FEUILLES))
    return DF.deux(ident, titre, large, etroit, moyen="" if debout.replace(f"{ident}_m", "") == large.replace(f"{ident}_l", "") else debout)
