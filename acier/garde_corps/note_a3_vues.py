# -*- coding: utf-8 -*-
"""La note de calcul A3 des garde-corps — les DESSINS (une responsabilité : les scènes de l'écran, à la taille du papier).

Les mêmes scènes que l'écran (``schemas.py``, et la vue des cordons du module Soudures), composées pour le papier
(``schemas.Papier``) : le gabarit (``acier/note_a3/dessins.tailler``) donne la taille de leurs textes, 7 pt imprimés, et leurs
étiquettes se rangent ensemble à cette échelle. Une vue de la colonne grise est une RANGÉE : une scène seule, ou deux côte à
côte (la coupe A-A et la section, la platine et sa coupe), chacune à l'échelle de sa part de la largeur."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, List, Tuple

from acier import etiquettes as ETQ
from acier.assemblages.schemas_peintre import largeur_note, peindre
from acier.note_a3.dessins import T_DESSIN, Dessinateur, tailler
from acier.note_a3.feuille import L_GAUCHE, PAD
from acier.note_a3.page import Vue
from acier.soudures import schemas as SCS

from . import schemas as SC

LARGEUR = L_GAUCHE - 2 * PAD         # la largeur d'une rangée (pt) : la colonne grise, ses marges ôtées
ECART = 8.0                          # entre deux scènes d'une rangée (pt)
DEPART = 40.0                        # la taille de texte d'une scène à son premier essai : son étendue sur DEPART


@dataclass
class Scene:
    """Une scène composée pour le papier : ``composer(Papier)`` → ``Dessin``, ses textes à ``t`` (unités du dessin)."""
    composer: Callable
    t: float
    dessin: object


class _Scenes(Dessinateur):
    """Une scène seule : sa boîte, sa taille de texte, et la scène finie une fois son échelle connue."""

    def boite(self, s):
        return s.dessin.viewbox[2:]

    def fs(self, s):
        return s.t

    plus_petit_texte = fs

    def ranger(self, s, echelle):
        return Scene(s.composer, s.t, s.composer(SC.Papier(s.t, echelle, largeur_note(echelle), True)))

    def peindre(self, d, s, x, y, w, h):
        peindre(d, s.dessin, x, y, w, h, marge=self.marge)


SCENES = _Scenes()


@dataclass
class Rangee:
    """Des scènes côte à côte, composées pour un papier d'``echelle`` : ``parts`` = [(abscisse, largeur, hauteur, scène)] et
    ``h``, en unités de la rangée (``LARGEUR`` en tout) ; ``texte`` : la plus petite taille imprimée à cette échelle (pt)."""
    parts: List[Tuple]
    h: float
    texte: float
    echelle: float


class _Rangees(Dessinateur):
    """Une rangée pour le gabarit : composée pour une échelle, ses textes y sont à leur taille."""

    def boite(self, r):
        return LARGEUR, r.h

    def fs(self, r):
        return r.texte / r.echelle

    plus_petit_texte = fs

    def peindre(self, d, r, x, y, w, h):
        e = self.echelle(r, w, h)
        x += (w - LARGEUR * e) / 2
        for x0, lw, lh, s in r.parts:                      # calées en haut : les titres sur la même ligne
            SCENES.peindre(d, s, x + x0 * e, y + (r.h - lh) * e, lw * e, lh * e)


DESSINATEUR = _Rangees()


def _scene(composer: Callable, ecran) -> Vue:
    def fabrique(fs):
        t = fs or max(ecran[2], ecran[3]) / DEPART
        return Scene(composer, t, composer(SC.Papier(t, T_DESSIN / t, largeur_note(T_DESSIN / t), False)))
    return Vue("", fabrique)


def rangee(titre: str, scenes: List[Tuple[Callable, tuple, float]], h_max: float) -> Vue:
    """Une vue du gabarit : ``scenes`` = [(``composer``, la boîte de la scène à l'écran, sa part de la largeur)], ``h_max`` pt au plus."""
    vues = [(_scene(composer, ecran), part) for composer, ecran, part in scenes]
    utile = LARGEUR - ECART * (len(vues) - 1)

    @lru_cache(maxsize=None)
    def fabrique(fs):
        e = T_DESSIN / fs if fs else 1.0
        x, parts, textes = 0.0, [], []
        for v, part in vues:
            w = utile * part
            t = tailler([v], SCENES, w * e, h_max * e)
            parts.append((x, w, t.hauteurs[0] / e, t.dessins[0]))
            textes.append(t.textes[0])
            x += w + ECART
        return Rangee(parts, max(p[2] for p in parts), min(textes), e)
    return Vue(titre, fabrique)


def cordons(res) -> Tuple[Callable, tuple]:
    """La vue des cordons (le module Soudures la compose) : la même scène, ses textes à la taille de la note, rangés ; sans la ligne des
    efforts, que le chapitre de la soudure écrit."""
    dv = SCS.vues(res["fixation"]["soudure"]["res"], SCS.options_schemas(lvl=1))[0][2]
    dv = replace(dv, cotes=[p for p in dv.cotes if "fzl" not in (p.get("cls") or ())])

    def composer(papier):
        v = ETQ.serrer(dv, papier.largeur, papier.t)
        return ETQ.ranger(v, papier.largeur, papier.pt, efforts=True) if papier.fini else v
    return composer, dv.viewbox


def du_cas(res, vues, titre: str, parts: List[Tuple[str, float]], h_max: float) -> List[Vue]:
    """La rangée des scènes du garde-corps nommées dans ``parts`` [(clé, part de la largeur)], celles que le cas dessine (``vues`` : celles
    de l'écran, et « cordons ») ; une scène seule laisse son titre à la rangée. Aucune : rien."""
    parts = [(cle, part) for cle, part in parts if cle in vues or cle == "cordons"]
    total = sum(part for _cle, part in parts)

    def scene(cle):
        if cle == "cordons":
            return cordons(res)
        fn = {c: f for c, _t, f in SC.VUES}[cle]
        return (lambda papier: fn(res, SC.options_schemas(lvl=1), replace(papier, titre=len(parts) > 1))), vues[cle].viewbox
    return [rangee(titre, [(*scene(cle), part / total) for cle, part in parts], h_max)] if parts else []
