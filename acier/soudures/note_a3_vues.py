# -*- coding: utf-8 -*-
"""La note de calcul A3 des soudures — les VUES de la colonne grise (une responsabilité : ce que la note dessine d'un cas,
et comment le kit le lit).

Décisions du propriétaire du 12/12/2026 (pour toutes les notes du module acier) : à gauche, la colonne grise du DESSIN,
les vues aussi grandes que la colonne le permet, cotées, leur plus petit texte imprimé à 7 pt (jamais sous 6). La vue
est le CROQUIS de l'écran : la scène commune à l'écran et à la note (``scene.py``) peinte par ``croquis.py`` — les
cordons et leurs cotes, la charge, G, le moment en G, les flux, les points critiques —, à l'échelle qui remplit la
colonne (``libre``), sa légende dessous ; l'élévation d'une pièce posée ou la coupe de deux plats la suit (``encarts``).

Le kit (``acier/note_a3/dessins.tailler``) refait une vue à la taille de texte qu'il demande (``Vue.fabrique(fs)``) et
la pose à l'échelle ``e`` : un dessin d'ici est décrit à la largeur de la colonne (``LARGEUR``) pour un facteur de
textes ``kt`` ; peint, ses textes valent ``kt × e`` (``croquis.peindre`` : étiquettes, noms, repère et marges des cotes
suivent), sa géométrie remplit le cadre."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from acier.note_a3.dessins import Dessinateur
from acier.note_a3.feuille import L_GAUCHE, PAD
from acier.note_a3.page import Vue
from ndc_pdf.fonts import string_width

from . import croquis as CQ
from . import scene as SCN

MARGE = 2.0                                     # ce que le peintre laisse autour d'un dessin (pt)
LARGEUR = L_GAUCHE - 2 * PAD - 2 * MARGE        # la largeur d'une vue décrite (pt) : la colonne grise, marges ôtées
LEAD = 1.3                                      # l'interligne de la légende, en corps
H_ELEVATION, H_COUPE = 0.42, 0.36               # la hauteur des encarts, en fraction de leur largeur
H_MAX = 1.5                                     # le croquis d'une étendue étroite (une ligne debout) : sa hauteur bornée
MOTS = (("efficace", "▬ cordon efficace"), ("bout", "▨ bout non efficace"), ("arret", "⊘ passe arrêtée"),
        ("continu", "● d'un trait"), ("critique", "◉ point critique"), ("doublon", "▨ doublon (rouge)"),
        ("charge", "▶ charge, signée"))
TITRE_CROQUIS = "Croquis, vu depuis +{z}"


def titre_croquis(sc: Dict) -> str:
    """« Croquis, vu depuis +z » ; une pièce posée : les axes des charges et ceux du joint (le titre de l'écran)."""
    ax = sc.get("noms_axes") or ["x", "y", "z"]
    t = TITRE_CROQUIS.format(z=ax[2])
    if sc["sorte"] in ("tube", "profil"):
        t += " · charges en axes X, Y, Z" + ("" if ax == ["X", "Y", "Z"] else f" ; joint ({', '.join(ax)})")
    return t


def mots_legende(sc: Dict, symboles, s: Optional[float]) -> List[str]:
    """Les mots de la légende : les seuls symboles dessinés (``croquis.legende``), le flux à l'échelle du dessin."""
    from api_web import soudures_phrase as SP
    mots = [t for cle, t in MOTS if cle in symboles]
    if "flux" in symboles and sc.get("echelle_q") and sc.get("longueur_q"):
        mm = sc["echelle_q"] * sc["longueur_q"] * (s or CQ.PT_PAR_MM) / CQ.PT_PAR_MM
        mots.append(f"› flux q : {SP.nb(sc['echelle_q'])} N/mm = {SP.fr(mm, 0)} mm")
    if "horsplan" in symboles:
        mots.append("⊙ sort · ⊗ entre")
    if "cotes" in symboles:
        mots.append("cotes en mm")
    return mots


def _lignes(mots: List[str], taille: float, largeur: float) -> List[str]:
    """La légende repliée à ``largeur`` (pt), ses mots jamais coupés."""
    out, cur = [], ""
    for m in mots:
        t = (cur + " · " + m) if cur else m
        if cur and string_width(t, CQ.POLICE, taille) > largeur:
            out.append(cur)
            cur = m
        else:
            cur = t
    return out + ([cur] if cur else [])


def _calcule(sc: Dict) -> bool:
    return sc["G"] is not None and sc.get("statut") in ("conforme", "non_conforme", "a_verifier")


@dataclass
class DessinCroquis:
    """Le croquis décrit à la largeur ``largeur`` pour des textes au facteur ``kt`` : sa hauteur (légende comprise) ;
    ``taux`` faux : la note sans les taux (les points critiques marqués, sans leur taux)."""
    sc: dict
    kt: float
    largeur: float = LARGEUR
    hauteur: float = 0.0
    h_legende: float = 0.0
    taux: bool = True
    poses: List[dict] = field(default_factory=list)

    def peindre(self, d, x: float, y: float, w: float, h: float, e: float) -> None:
        kt = self.kt * e
        hl = self.h_legende * e
        r = CQ.peindre(d, self.sc, x, y + hl, w, h - hl, kt, libre=True, taux=self.taux)
        taille = CQ.PETIT * kt
        lignes = _lignes(mots_legende(self.sc, r["legende"], r["s"]), taille, w)
        yy = y + hl - taille
        for ln in lignes:
            d.t(x, yy, ln, CQ.POLICE, taille, CQ.MUT)
            yy -= taille * LEAD
        self.poses.append(dict(r, kt=kt))


def croquis(sc: Dict, fs: float = 0.0, taux: bool = True) -> DessinCroquis:
    """Le croquis dont le plus petit texte vaut ``fs`` (pt à l'échelle 1 ; 0 : celui de la note A4, ``croquis.PETIT``)."""
    kt = fs / CQ.PETIT if fs else 1.0
    n = len(_lignes(mots_legende(sc, CQ.legende(sc, _calcule(sc)), None), CQ.PETIT * kt, LARGEUR))
    hl = (n * LEAD + 0.6) * CQ.PETIT * kt if n else 0.0
    return DessinCroquis(sc, kt, LARGEUR, min(CQ.hauteur_libre(sc, LARGEUR, kt), H_MAX * LARGEUR) + hl, hl, taux)


@dataclass
class DessinEncart:
    """L'élévation d'une pièce posée ou la coupe de deux plats (``croquis.peindre_elevation``, ``peindre_coupe``)."""
    sorte: str
    enc: dict
    sc: dict
    kt: float
    largeur: float = LARGEUR
    hauteur: float = 0.0

    def peindre(self, d, x: float, y: float, w: float, h: float, e: float) -> None:
        if self.sorte == "elevation":
            CQ.peindre_elevation(d, self.enc, self.sc, SCN.texte_charge_tube(self.sc), x, y, w, h, self.kt * e, titre=False)
        else:
            CQ.peindre_coupe(d, self.enc, x, y, w, h, self.kt * e, titre=False)


def encart(sorte: str, enc: Dict, sc: Dict, fs: float = 0.0) -> DessinEncart:
    kt = fs / CQ.PETIT if fs else 1.0
    return DessinEncart(sorte, enc, sc, kt, LARGEUR, LARGEUR * (H_ELEVATION if sorte == "elevation" else H_COUPE))


class DessinateurSoudure(Dessinateur):
    """Le dessinateur des vues de la note (le contrat de ``acier/note_a3/dessins.Dessinateur``)."""
    marge = MARGE

    def boite(self, dz):
        return dz.largeur, dz.hauteur

    def fs(self, dz):
        return CQ.PETIT * dz.kt

    def plus_petit_texte(self, dz):
        return CQ.PETIT * dz.kt

    def peindre(self, d, dz, x, y, w, h):
        e = self.echelle(dz, w, h)
        dz.peindre(d, x + self.marge, y + self.marge, w - 2 * self.marge, h - 2 * self.marge, e)


def vues(sc: Dict, taux: bool = True) -> List[Vue]:
    """Les vues de la colonne grise : le croquis, puis l'élévation d'une pièce posée ou la coupe de deux plats ; ``taux``
    faux : la note sans les taux."""
    out = [Vue(titre_croquis(sc), lambda fs, s=sc: croquis(s, fs, taux))]
    enc = sc.get("encarts") or {}
    if "elevation" in enc:
        out.append(Vue("Élévation", lambda fs, s=sc, e=enc["elevation"]: encart("elevation", e, s, fs)))
    elif "coupe" in enc:
        out.append(Vue("Coupe, vue de dessus", lambda fs, s=sc, e=enc["coupe"]: encart("coupe", e, s, fs)))
    return out


def dessinateur() -> DessinateurSoudure:
    return DessinateurSoudure()
