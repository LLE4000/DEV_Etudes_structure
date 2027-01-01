# -*- coding: utf-8 -*-
"""La note de calcul A3 « Charges sur plancher » — les DESSINS (une responsabilité : les SVG de l'écran, ``dessin.py``, à la taille du
papier) : le plan et la coupe sous l'appui sélectionné (la colonne grise), le balayage de l'engin (dans son chapitre). Le gabarit
(``acier/note_a3/dessins.tailler``) donne la taille de leurs textes, 7 pt imprimés."""
from dataclasses import dataclass
from typing import Callable

from acier.note_a3.dessins import Dessinateur
from acier.note_a3.page import Vue

from . import dessin as DS
from .peintre import boite_svg, peindre_svg


@dataclass
class Scene:
    """Un dessin composé, aucun de ses textes sous ``t`` (unités du dessin)."""
    svg: str
    t: float


class _Svg(Dessinateur):
    """Les SVG du plancher, pour la mise en page du gabarit."""
    marge = 2.0

    def boite(self, s):
        return boite_svg(s.svg)[2:]

    def fs(self, s):
        return s.t

    plus_petit_texte = fs

    def peindre(self, d, s, x, y, w, h):
        peindre_svg(d.c, s.svg, x, y, w, h, self.marge)


DESSINATEUR = _Svg()


def _vue(titre: str, composer: Callable) -> Vue:
    """``composer(t)`` → le SVG, aucun texte sous ``t`` ; le premier essai (t = 0) garde les tailles de l'écran."""
    return Vue(titre, lambda t: Scene(composer(t), t or 1.0))


def plan(contexte) -> Vue:
    return _vue("Plan", lambda t: DS.plan({**contexte, "texte": t})[0])


def coupe(contexte) -> Vue:
    return _vue(f"Coupe sous {contexte['ref']}", lambda t: DS.coupe({**contexte, "k": t / 15.0}))


def balayage(b, x_actuel: float, L: float) -> Vue:
    return _vue("Balayage", lambda t: DS.balayage(b["points"], b["pire"], x_actuel, L, k=t / 10.0))
