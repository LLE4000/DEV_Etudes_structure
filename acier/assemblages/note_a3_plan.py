# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — les DESSINS (une responsabilité : ce que la note A3 dessine des
schémas du type, et le plan de principe sur l'A3).

Les dessins sont ceux de l'écran (``<type>/schemas.py``) et le plan de principe celui de la note A4 du type, mêmes
vues, mêmes échelles normalisées, même cartouche — qui dit « A3 paysage » (``plan_a3``). La colonne grise du gabarit
(``acier/note_a3/dessins.py``) les lit par ``DessinateurSchemas`` : leur boîte, leur taille de texte, leur plus petit
texte, et ``rapport.peindre``. Sur le papier, deux choses changent (``dessin_note``) :

- une étiquette de valeur NULLE (« dc,sup 0 », « dc,inf 0 », « Δz 0 », « rc 0 ») n'est pas posée : à l'écran c'est
  une poignée qu'on clique pour saisir la profondeur ; imprimée, elle ne dit rien et recouvrait le nombre de boulons
  (« 6×Ø22 » sous « dc,sup 0 », relecture NA2) ;
- un symbole à indice s'écrit comme dans les formules de la note (``NOTATION`` : « e_col » → « ecol »).

``plan_dans`` pose le plan de principe dans la zone de la dernière page de calcul que la suite laisse libre (voir
``note_a3.generer``)."""
from dataclasses import replace

from acier.note_a3.dessins import Dessinateur
from acier.assemblages.note_kit import fmt_echelle
from acier.assemblages.poutre_poutre.doubles_cornieres.note import CART_H, M as M_PLAN

PAPIER = "A3 paysage"
# les symboles des dessins et des notations écrits comme les formules de la note (indice en ligne, comme hT ou zp)
NOTATION = {"e_col": "ecol"}
# le bas de la colonne de calcul qui partage sa page avec le plan : au-dessus du cartouche du plan (sa zone des vues)
BAS_PARTAGE = M_PLAN + CART_H + 8
MARGE_DESSIN = 3             # la marge de ``peindre`` autour d'un dessin (doubles_cornieres/rapport.peindre)


def notations(texte):
    """Un texte de notations (le pied de la note) avec les symboles de la note (``NOTATION``)."""
    for a, b in NOTATION.items():
        texte = texte.replace(a, b)
    return texte


def _texte(el):
    """Le texte d'une étiquette de cote (un groupe « dl » : son cadre et son texte), None sinon."""
    if el.get("t") == "g" and "dl" in (el.get("cls") or []):
        for e in el.get("enfants") or []:
            if e.get("t") == "text":
                return e.get("txt")
    return None


def _valeur_nulle(el):
    """Une étiquette éditable de valeur nulle (``Feuille.tag`` : un groupe « dm » qui ne porte QUE son étiquette,
    « dc,sup 0 ») — une cote, elle, porte aussi ses lignes, et une cote de longueur nulle n'est jamais posée."""
    if el.get("t") != "g" or "dm" not in (el.get("cls") or []):
        return False
    enfants = el.get("enfants") or []
    if len(enfants) != 1:
        return False
    txt = _texte(enfants[0])
    return bool(txt) and txt.endswith(" 0")


def _renommer(el):
    """``el`` avec les symboles de la note (``NOTATION``), sur son texte et ses enfants."""
    if el.get("t") == "text" and el.get("txt"):
        txt = el["txt"]
        for a, b in NOTATION.items():
            if txt.startswith(a):
                txt = b + txt[len(a):]
        return dict(el, txt=txt) if txt != el["txt"] else el
    if el.get("t") == "g" and el.get("enfants"):
        return dict(el, enfants=[_renommer(e) for e in el["enfants"]])
    return el


def dessin_note(dessin):
    """Le dessin tel que la note A3 l'imprime : sans étiquette de valeur nulle, avec les symboles de la note."""
    return replace(dessin, cotes=[_renommer(el) for el in dessin.cotes if not _valeur_nulle(el)])


def plan_a3(plan):
    """Le plan de principe du type (``plan`` : sa classe de la note A4), sur une A3 : son cartouche dit le papier, ses
    vues sont celles de la note (``dessin_note``)."""

    class PlanA3(plan):
        papier = PAPIER

        def _vues(self, dnm):
            return [(titre, dessin_note(vue)) for titre, vue in super()._vues(dnm)]

    PlanA3.__name__ = PlanA3.__qualname__ = plan.__name__ + "A3"
    return PlanA3


def plan_dans(pp, d, x, haut, w):
    """Le plan de principe ``pp`` dans la zone de la page ouverte qui commence en ``x``, de largeur ``w``, sous
    ``haut`` : son titre, son échelle, ses vues (``poser_vues``, comme sur sa propre page) ; son cartouche au bas de
    la page."""
    S = pp.S
    y = haut - 14
    d.t(x, y, "PLAN DE PRINCIPE", S.f_h, 12.5, S.ink)
    y -= 6
    d.line(x, y, x + w, y, S.ink, 1.0)
    zone_h = y - 8 - BAS_PARTAGE
    choix = pp.choisir(w, zone_h)
    if choix is None:                           # ne devrait pas arriver (1:50)
        pp.warnings.append("plan de principe : aucune échelle normalisée ne tient")
        return pp.warnings
    dnm = choix[0]
    pp.echelle, pp.disposition = dnm, choix[2]
    d.t(x + w, y + 8, "Échelle " + fmt_echelle(dnm), S.f_h, 10.5, S.acc, "right")
    pp.poser_vues(d, x, BAS_PARTAGE, zone_h, choix)
    pp._cartouche(d, dnm)
    return pp.warnings


def plus_petit_texte(dessin):
    """La plus petite taille de texte d'un dessin (mm de la scène) : ses cotes, ses étiquettes, ses noms."""
    tailles = []

    def voir(el):
        if el.get("t") == "text" and el.get("size"):
            tailles.append(el["size"])
        for e in el.get("enfants") or ():
            voir(e)
    for el in list(dessin.corps) + list(dessin.cotes) + list(dessin.cartouche):
        voir(el)
    return min(tailles) if tailles else dessin.fs


class DessinateurSchemas(Dessinateur):
    """Les dessins des schémas des assemblages (``doubles_cornieres/schemas.Dessin`` : boîte de vue, taille de texte
    ``fs`` en mm de la scène) pour la colonne du dessin du gabarit A3 ; ``peindre`` : ``rapport.peindre`` du type."""
    marge = MARGE_DESSIN

    def __init__(self, peindre):
        self._peindre = peindre

    def boite(self, dessin):
        return dessin.viewbox[2], dessin.viewbox[3]

    def fs(self, dessin):
        return dessin.fs

    def plus_petit_texte(self, dessin):
        return plus_petit_texte(dessin)

    def peindre(self, d, dessin, x, y, w, h):
        self._peindre(d, dessin, x, y, w, h, marge=self.marge)
