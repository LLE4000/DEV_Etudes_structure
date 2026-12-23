# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la colonne du DESSIN (une responsabilité : la taille des vues et de leur texte).

Décision du propriétaire du 12/12/2026 : « le dessin, il doit prendre plus de place à gauche ». La colonne grise est
celle du dessin : les vues du type, l'une sous l'autre, aussi GRANDES que la colonne le permet (la largeur de la
colonne, ou sa hauteur quand elles ne tiendraient pas), COTÉES, et leur texte s'imprime à ``T_DESSIN`` sur le papier —
la même taille pour toutes les vues et toutes les notes, comme sur un plan (jamais sous ``T_MIN`` : une cote de 3 pt
ne se lit pas, relecture NA2 du 10/12/2026). Les cotes tiennent sans se chevaucher parce que leur dessinateur les range
en files à la taille du texte qu'on lui donne ; tests/test_note_a3.py le mesure sur le PDF.

Le kit ne connaît aucun format de dessin : le client lui donne un DESSINATEUR (``Dessinateur``) qui sait lire et
peindre les siens."""
from dataclasses import dataclass
from typing import List, Sequence

T_DESSIN = 7.0        # la taille IMPRIMÉE (pt) du plus petit texte d'une vue : ses cotes, ses noms
T_MIN = 6.0           # en dessous, la mise en page le relève (un texte de dessin doit se lire sur le papier)
ESSAIS = 16           # les vues sont refaites jusqu'à ce que leur texte s'imprime à T_DESSIN (± TOLERANCE)
TOLERANCE = 0.1
# une vue dont le texte n'ATTEINT PAS T_DESSIN — ses cotes sont rangées en files à la taille du texte : quand le texte
# grandit, le dessin grandit plus vite et se réduit dans la colonne (la coupe d'une cornière, cinq files de cotes à
# gauche du mur) — garde le PLUS GRAND de ses dessins essayés dont le texte s'imprime à T_LISIBLE au moins (NA4,
# 13/12/2026 : sans ce repli, la vue était refaite seize fois vers un dessin minuscule pour un texte de 6,4 pt)
T_LISIBLE = 6.2


class Dessinateur:
    """Ce que le client fournit pour ses dessins (le contrat ; un client en fait une sous-classe) :

    - ``boite(dessin)`` → ``(largeur, hauteur)`` du dessin, dans ses unités ;
    - ``fs(dessin)`` → la taille de texte (ses unités) avec laquelle il a été fait (``Vue.fabrique(fs)``) ;
    - ``plus_petit_texte(dessin)`` → la taille (ses unités) de son plus petit texte : cotes, étiquettes, noms ;
    - ``marge`` : ce que ``peindre`` laisse autour du dessin, en points ;
    - ``peindre(d, dessin, x, y, w, h)`` : le peindre dans ce rectangle (origine en bas à gauche), à l'échelle, centré ;
    - ``ranger(dessin, echelle)`` (facultatif) : le même dessin, ses étiquettes rangées ENSEMBLE à la taille où elles
      s'imprimeront (``echelle`` : points par unité du dessin) ; une étiquette sans place y va en LÉGENDE sous la vue, dans
      la boîte du dessin (lot DH, étape 5 : ``acier/etiquettes.py`` pour les dessins du kit). Un client dont les vues
      placent déjà leurs textes à leur taille finale (le choix de profilé, les soudures) n'a rien à y faire."""
    marge = 0.0

    def boite(self, dessin):
        raise NotImplementedError

    def fs(self, dessin):
        raise NotImplementedError

    def plus_petit_texte(self, dessin):
        raise NotImplementedError

    def peindre(self, d, dessin, x, y, w, h):
        raise NotImplementedError

    def ranger(self, dessin, echelle):
        return dessin

    def echelle(self, dessin, w, h):
        """L'échelle (pt par unité du dessin) à laquelle ``peindre`` pose ``dessin`` dans ``w`` × ``h``."""
        vw, vh = self.boite(dessin)
        return min((w - 2 * self.marge) / vw, (h - 2 * self.marge) / vh)


@dataclass
class Taille:
    """Ce que ``tailler`` a retenu : les dessins, leurs hauteurs (pt, marge comprise), la taille imprimée du plus petit
    texte de chacun (pt) et leurs largeurs peintes (pt)."""
    dessins: List[object]
    hauteurs: List[float]
    textes: List[float]
    largeurs: List[float]


def tailler(vues: Sequence, dessinateur: Dessinateur, w: float, h_dispo: float) -> Taille:
    """Les vues de la colonne, de largeur ``w``, dans la hauteur ``h_dispo`` : chacune à la largeur de la colonne
    (sa hauteur suit ses proportions) ; si elles ne tiennent pas l'une sous l'autre, toutes réduites dans la même
    proportion. Chaque vue est REFAITE (``Vue.fabrique(fs)``) jusqu'à ce que son plus petit texte s'imprime à
    ``T_DESSIN`` : le texte des cotes ne grandit ni ne rapetisse avec le dessin. Les vues retenues, à leur échelle FINALE,
    ont leurs étiquettes rangées ensemble (``Dessinateur.ranger``) : plus aucune taille ne change après ce rangement."""
    D = dessinateur

    def mesurer(dessins):
        hauteurs = []
        for dz in dessins:
            vw, vh = D.boite(dz)
            hauteurs.append((w - 2 * D.marge) * vh / vw + 2 * D.marge)
        total = sum(hauteurs)
        k = min(1.0, h_dispo / total) if total > 0 else 0.0
        hauteurs = [h * k for h in hauteurs]
        return hauteurs, [D.plus_petit_texte(dz) * D.echelle(dz, w, h) for dz, h in zip(dessins, hauteurs)]

    dessins = [v.fabrique(0.0) for v in vues]
    hauteurs, textes = mesurer(dessins)
    essais = [[(dz, t)] for dz, t in zip(dessins, textes)]
    for _essai in range(ESSAIS):
        if all(abs(t - T_DESSIN) <= TOLERANCE for t in textes):
            break
        dessins = [v.fabrique(D.fs(dz) * T_DESSIN / t) if abs(t - T_DESSIN) > TOLERANCE else dz
                   for v, dz, t in zip(vues, dessins, textes)]
        hauteurs, textes = mesurer(dessins)
        for e, dz, t in zip(essais, dessins, textes):
            e.append((dz, t))
    if any(t < T_DESSIN - TOLERANCE for t in textes):
        # une vue qui n'a pas atteint T_DESSIN : son premier essai (le plus grand dessin) lisible à T_LISIBLE
        dessins = [next((x for x, tx in e if tx >= T_LISIBLE), dz) if t < T_DESSIN - TOLERANCE else dz
                   for e, dz, t in zip(essais, dessins, textes)]
        hauteurs, textes = mesurer(dessins)
    ranges = [D.ranger(dz, D.echelle(dz, w, h)) for dz, h in zip(dessins, hauteurs)]
    if [D.boite(r) for r in ranges] != [D.boite(dz) for dz in dessins]:      # (une légende sous une vue : sa hauteur compte)
        hauteurs, textes = mesurer(ranges)
    dessins = ranges
    largeurs = [D.boite(dz)[0] * D.echelle(dz, w, h) for dz, h in zip(dessins, hauteurs)]
    return Taille(dessins, hauteurs, textes, largeurs)
