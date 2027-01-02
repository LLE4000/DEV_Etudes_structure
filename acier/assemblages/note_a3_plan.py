# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — les DESSINS (une responsabilité : ce que la note A3 dessine des
schémas du type, et le plan de principe sur l'A3).

Les dessins sont ceux de l'écran (``<type>/schemas.py``) et le plan de principe celui du ``note.py`` du type, mêmes
vues, mêmes échelles normalisées, même cartouche — qui dit « A3 paysage » (``plan_a3``). La colonne grise du gabarit
(``acier/note_a3/dessins.py``) les lit par ``DessinateurSchemas`` : leur boîte, leur taille de texte, leur plus petit
texte, et ``schemas_peintre.peindre``. Sur le papier, deux choses changent (``dessin_note``) :

- une étiquette de valeur NULLE (« dc,sup 0 », « dc,inf 0 », « Δz 0 », « rc 0 ») n'est pas posée : à l'écran c'est
  une poignée qu'on clique pour saisir la profondeur ; imprimée, elle ne dit rien et recouvrait le nombre de boulons
  (« 6×Ø22 » sous « dc,sup 0 », relecture NA2) ;
- un symbole à indice s'écrit comme dans les formules de la note (``NOTATION`` : « e_col » → « ecol »).

Le plan de principe (le plan de production) a toujours sa propre page, après le calcul (``note_a3.generer``)."""
from dataclasses import replace

from acier.note_a3.dessins import Dessinateur
from acier.assemblages.note_a3_mots import vocabulaire
from acier.assemblages.schemas_peintre import largeur_note
from acier.etiquettes import ranger
from ndc_pdf.styles import Encre

PAPIER = "A3 paysage"
# les symboles des dessins et des notations écrits comme les formules de la note (indice en ligne, comme hT ou zp)
NOTATION = {"e_col": "ecol"}
MARGE_DESSIN = 3             # la marge de ``peindre`` autour d'un dessin (schemas_peintre.peindre)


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
    """``el`` avec les symboles de la note (``NOTATION``) et son vocabulaire (« Poutre portée » : ``note_a3_mots``),
    sur son texte et ses enfants."""
    if el.get("t") == "text" and el.get("txt"):
        txt = el["txt"]
        for a, b in NOTATION.items():
            if txt.startswith(a):
                txt = b + txt[len(a):]
        txt = vocabulaire(txt)
        return dict(el, txt=txt) if txt != el["txt"] else el
    if el.get("t") == "g" and el.get("enfants"):
        return dict(el, enfants=[_renommer(e) for e in el["enfants"]])
    return el


def dessin_note(dessin):
    """Le dessin tel que la note A3 l'imprime : sans étiquette de valeur nulle, avec les symboles et le vocabulaire de
    la note (le nom d'un profilé personnalisé : « Poutre portée », pas « Poutre secondaire »)."""
    return replace(dessin, corps=[_renommer(el) for el in dessin.corps],
                   cotes=[_renommer(el) for el in dessin.cotes if not _valeur_nulle(el)])


def sur_gris(dessin):
    """Le dessin posé sur la colonne GRISE de la note (02/01/2027) : le fond de ses étiquettes en prend la couleur — blanc, il faisait
    un rectangle autour de chaque cote."""
    gris = Encre().panel

    def fond(el):
        if el.get("enfants"):
            return dict(el, enfants=[fond(e) for e in el["enfants"]])
        return dict(el, fill=gris) if "hit" in (el.get("cls") or ()) else el
    return replace(dessin, corps=[fond(e) for e in dessin.corps], cotes=[fond(e) for e in dessin.cotes])


# le plus petit texte IMPRIMÉ d'une vue du plan (pt) : les cotes s'impriment à TEXTE_MM (2,4 mm, 6,8 pt) ; les
# libellés que les schémas écrivent plus petits (0,8·fs : numéros des tiges, « AN », « mEd » du pied de poteau, 5,4 pt)
# sont portés à 6 pt au moins sur le plan (relecture NA3 du 13/12/2026 : « cotes ≥ 6 pt imprimées »)
TEXTE_MIN_PT = 6.1
PT_PAR_MM = 72 / 25.4


def ranger_note(dessin, echelle):
    """Le dessin tel que la note l'imprime à ``echelle`` (points par mm de la scène) : ses étiquettes rangées ENSEMBLE à leur
    taille finale, dans la police de la note, une étiquette sans place en légende sous la vue (lot DH, étape 5, K1.2 et
    K1.4 : ``acier/etiquettes.py``). Une seule mécanique pour la colonne du dessin et le plan de principe, les assemblages
    et les cornières."""
    return ranger(dessin, largeur_note(echelle), echelle, ajuster=True)


def texte_minimal(dessin, fmin):
    """``dessin`` dont aucun texte n'est plus petit que ``fmin`` (mm de la scène) — AVANT le rangement de ses étiquettes
    (``ranger_note``) : plus aucune taille ne change après."""
    def grandir(el):
        if el.get("t") == "text" and el.get("size") and el["size"] < fmin:
            el = dict(el, size=fmin)
        if el.get("t") == "g" and el.get("enfants"):
            el = dict(el, enfants=[grandir(e) for e in el["enfants"]])
        return el
    return replace(dessin, corps=[grandir(e) for e in dessin.corps], cotes=[grandir(e) for e in dessin.cotes])


def plan_a3(plan):
    """Le plan de principe du type (``plan`` : sa classe, de son ``note.py``), sur une A3 : son cartouche dit le papier, ses
    vues sont celles de la note (``dessin_note``), aucun texte sous 6 pt imprimés (``texte_minimal`` : à l'échelle
    1:``dnm``, un texte de ``f`` mm de la scène s'imprime à ``f/dnm`` mm)."""

    class PlanA3(plan):
        papier = PAPIER

        def _vues(self, dnm):
            fmin = TEXTE_MIN_PT / PT_PAR_MM * dnm
            return [(titre, dessin_note(texte_minimal(vue, fmin))) for titre, vue in super()._vues(dnm)]

        def _ranger(self, s):
            self.vues = [(titre, ranger_note(vue, s)) for titre, vue in self.vues]

    PlanA3.__name__ = PlanA3.__qualname__ = plan.__name__ + "A3"
    return PlanA3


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
    """Les dessins des schémas des assemblages (``schemas_kit.Dessin`` : boîte de vue, taille de texte
    ``fs`` en mm de la scène) pour la colonne du dessin du gabarit A3 ; ``peindre`` : ``schemas_peintre.peindre``."""
    marge = MARGE_DESSIN

    def __init__(self, peindre):
        self._peindre = peindre

    def boite(self, dessin):
        return dessin.viewbox[2], dessin.viewbox[3]

    def fs(self, dessin):
        return dessin.fs

    def plus_petit_texte(self, dessin):
        return plus_petit_texte(dessin)

    def ranger(self, dessin, echelle):
        return ranger_note(dessin, echelle)

    def peindre(self, d, dessin, x, y, w, h):
        self._peindre(d, dessin, x, y, w, h, marge=self.marge)
