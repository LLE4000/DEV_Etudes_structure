# -*- coding: utf-8 -*-
"""La note de calcul A3 des soudures — les VUES de la colonne grise (une responsabilité : ce que la note dessine d'un cas,
et comment le kit le lit).

Décisions du propriétaire du 12/12/2026 (pour toutes les notes du module acier) : à gauche, la colonne grise du DESSIN,
les vues aussi grandes que la colonne le permet, cotées, leur plus petit texte imprimé à 7 pt (jamais sous 6). (02/01/2027 :
« on ne voit pas la console ») La première est la PIÈCE de l'écran, sa force et son bras de levier (``schemas.py`` : ``piece``) ;
puis le CROQUIS : la scène commune à l'écran et à la note (``scene.py``) peinte par ``croquis.py`` — les
cordons et leurs cotes, la charge, G, le moment en G, les flux, les points critiques —, à l'échelle qui remplit la
colonne, sa légende dessous ; l'élévation d'une pièce posée ou la coupe de deux plats la suit (``encarts``). Le plan de gorge est au
chapitre de la vérification qui décide (``figure_gorge``).

Le kit (``acier/note_a3/dessins.tailler``) refait une vue à la taille de texte qu'il demande (``Vue.fabrique(fs)``) et
la pose à l'échelle ``e`` : un dessin d'ici est décrit à la largeur de la colonne (``LARGEUR``) pour un facteur de
textes ``kt`` ; peint, ses textes valent ``kt × e`` (``croquis.peindre`` : étiquettes, noms, repère et marges des cotes
suivent), sa géométrie remplit le cadre."""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

from acier.assemblages import schemas_peintre as SP_
from acier.assemblages.note_a3_plan import plus_petit_texte, sur_gris
from acier.note_a3.dessins import Dessinateur
from acier.note_a3.feuille import L_GAUCHE, PAD
from acier.note_a3.page import Figure, Vue
from ndc_pdf.fonts import string_width

from . import croquis as CQ
from . import scene as SCN
from . import schemas as SC

PT_PAR_MM = 72.0 / 25.4                         # une longueur de la légende, du dessin (pt) au papier (mm)
MARGE = 2.0                                     # ce que le peintre laisse autour d'un dessin (pt)
LARGEUR = L_GAUCHE - 2 * PAD - 2 * MARGE        # la largeur d'une vue décrite (pt) : la colonne grise, marges ôtées
LEAD = 1.3                                      # l'interligne de la légende, en corps
H_ELEVATION, H_COUPE = 0.42, 0.36               # la hauteur des encarts, en fraction de leur largeur
H_MAX = 1.5                                     # le croquis d'une étendue étroite (une ligne debout) : sa hauteur bornée
PLAT = 5                                        # une étendue PLATE : moins haute que ces lignes de légende
MOTS = (("efficace", "▬ cordon efficace"), ("bout", "▨ bout non efficace"), ("arret", "⊘ passe arrêtée"),
        ("continu", "● d'un trait"), ("critique", "◉ point critique"), ("doublon", "▨ doublon (rouge)"),
        ("charge", "▶ charge, signée"))
MOT_AXE = "–·– axe neutre"                      # (le trait mixte de l'axe, quand son nom n'a pas de place sur le dessin)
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
        mm = sc["echelle_q"] * sc["longueur_q"] * (s or PT_PAR_MM) / PT_PAR_MM
        mots.append(f"› flux q : {SP.nb(sc['echelle_q'])} N/mm = {SP.fr(mm, 0)} mm")
    if "horsplan" in symboles:
        mots.append("⊙ sort · ⊗ entre")
    if "axe" in symboles:                       # (lot DH, K1.3 : son nom sans place libre sur le dessin)
        mots.append(MOT_AXE)
    if "g" in symboles:                         # (lot DH, étape 4, reliquat 32 : G et le bras sans place libre)
        from . import developpement as DV        # (Traitement de l'étape 4 : G écrit comme la page, « G = (100 ; 0) mm »)
        mots.append(DV.texte_g(sc["G"]) if sc.get("G") is not None else SCN.texte_g(sc))
    if "bras" in symboles:
        mots.append(SCN.texte_bras(sc))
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


def _h_legende(n: int, taille: float) -> float:
    """La hauteur (pt) d'une légende de ``n`` lignes de ``taille`` pt."""
    return (n * LEAD + 0.6) * taille if n else 0.0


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
        taille = CQ.PETIT * kt
        # (lot DH, K1.3) la place des étiquettes d'abord (``croquis.mise_en_place``) : le nom de l'axe neutre sans place
        # libre va dans la légende — si elle demande alors plus de lignes que sa hauteur prévue, elle les prend au croquis
        # (qui se replace), jamais sous le cadre de la vue
        place = CQ.mise_en_place(self.sc, x, y + hl, w, h - hl, kt)
        if place is not None:
            besoin = _h_legende(len(_lignes(mots_legende(self.sc, place["legende"], place["s"]), taille, w)), taille)
            if besoin > hl + 1e-6:
                hl = besoin
                place = CQ.mise_en_place(self.sc, x, y + hl, w, h - hl, kt)
        r = CQ.peindre(d, self.sc, x, y + hl, w, h - hl, kt, taux=self.taux, place=place)
        lignes = _lignes(mots_legende(self.sc, r["legende"], r["s"]), taille, w)
        yy = y + hl - taille
        for ln in lignes:
            d.t(x, yy, ln, CQ.POLICE, taille, CQ.MUT)
            yy -= taille * LEAD
        self.poses.append(dict(r, kt=kt))


def croquis(sc: Dict, fs: float = 0.0, taux: bool = True) -> DessinCroquis:
    """Le croquis dont le plus petit texte vaut ``fs`` (pt à l'échelle 1 ; 0 : celui de la note A4, ``croquis.PETIT``). La légende
    prend au croquis les lignes de ce qui n'a pas trouvé place dessus (l'axe neutre, G : ``DessinCroquis.peindre``) ; une soudure longue
    et PLATE n'a pas cette hauteur à céder : elles s'ajoutent ici à la vue. Avant le 24/12/2026, C2 l 600 par trois tronçons
    était dessinée à une échelle négative, retournée (« 500 N/mm = −16 mm »)."""
    kt = fs / CQ.PETIT if fs else 1.0
    taille = CQ.PETIT * kt
    h = min(CQ.hauteur_libre(sc, LARGEUR, kt), H_MAX * LARGEUR)
    m = CQ.marges(kt)
    place = CQ.mise_en_place(sc, 0.0, 0.0, LARGEUR, h, kt) if h - m["t"] - m["b"] < PLAT * LEAD * taille else None
    mots = mots_legende(sc, place["legende"], place["s"]) if place else mots_legende(sc, CQ.legende(sc, CQ.calcule(sc)), None)
    hl = _h_legende(len(_lignes(mots, taille, LARGEUR)), taille)
    return DessinCroquis(sc, kt, LARGEUR, h + hl, hl, taux)


@dataclass
class DessinPiece:
    """La pièce de l'écran (``schemas.vue_principale`` et ses autres vues), ses cordons, sa charge et son bras de levier ; le taux et le
    point qui gouverne sont au croquis."""
    dessin: object
    kt: float

    @property
    def largeur(self):
        return self.dessin.viewbox[2]

    @property
    def hauteur(self):
        return self.dessin.viewbox[3]

    def peindre(self, d, x: float, y: float, w: float, h: float, e: float) -> None:
        SP_.peindre(d, self.dessin, x, y, w, h, marge=0)


PIECE = {"C5": 1, "C6": 1}                       # (la vue où la charge et sa hauteur se lisent ; les autres : la première)


def piece(res: Dict, fs: float = 0.0) -> DessinPiece:
    """La vue de la pièce dont le plus petit texte vaut ``fs`` (unités du dessin ; 0 : celui de l'écran)."""
    nu, rang = dict(res, gouvernant=None), PIECE.get(res["config"], 0)
    dz = SC.vue(nu, rang)
    petit = plus_petit_texte(dz)
    return DessinPiece(sur_gris(SC.vue(nu, rang, fs / petit) if fs else dz), (fs or petit) / CQ.PETIT)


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


# (NA4 7/7) le PLAN DE GORGE au point qui gouverne : la fig. 4.5 et les trois contraintes du chapitre des contraintes
H_GORGE = 0.74                                   # la hauteur de la vue, en fraction de sa largeur
H_FIGURE = 190.0                                 # … et sur le papier, au plus (pt)
TITRE_GORGE = "Plan de gorge au point qui gouverne"
_R2 = 0.7071067811865476


@dataclass
class DessinGorge:
    """Le PLAN DE GORGE du cordon d'angle qui gouverne, au point qui gouverne (EN 1993-1-8 fig. 4.5) : la pièce rapportée
    debout sur la pièce support, le cordon et sa gorge a (cotée) ; au milieu de la gorge, n (normale au plan de gorge),
    t (dans ce plan, perpendiculaire au cordon) et e (le long du cordon, ⊙ : vers le lecteur) ; σ⊥, τ⊥ et τ∥ au point —
    les nombres du chapitre des contraintes (``valeurs`` : ((symbole, texte), …), écrits par ``developpement.fmt``). Un
    schéma : la gorge est cotée, la coupe n'est pas à l'échelle."""
    a: str
    valeurs: tuple
    kt: float
    largeur: float = LARGEUR
    hauteur: float = 0.0

    def peindre(self, d, x: float, y: float, w: float, h: float, e: float) -> None:
        kt = self.kt * e
        T = CQ.Toile(d, 1.0, 0.0, 0.0, 0.0, 0.0, kt)
        t_ = CQ.PETIT * kt                                   # le corps des textes de la vue
        # la coupe en haut de la vue, les trois contraintes au point dessous (deux lignes)
        L = min(0.62 * w, (h - 4.6 * t_) / 1.02)
        ep = 0.14 * L
        x0, y0 = x + 0.34 * L, y + 4.2 * t_ + ep             # l'angle des deux pièces : la racine du cordon
        T.poly([(x0 - 0.32 * L, y0 - ep), (x0 + 1.0 * L, y0 - ep), (x0 + 1.0 * L, y0), (x0 - 0.32 * L, y0)], fond=CQ.GRIS_F,
               col=CQ.MUT, lw=0.5, mm=False)
        T.poly([(x0 - ep, y0), (x0, y0), (x0, y0 + 0.86 * L), (x0 - ep, y0 + 0.86 * L)], fond=CQ.GRIS_F, col=CQ.MUT, lw=0.5,
               mm=False)
        z = 0.5 * L                                          # le côté du cordon (schéma)
        T.poly([(x0, y0), (x0 + z, y0), (x0, y0 + z)], fond=CQ.CORDON_C, col=CQ.CORDON, lw=0.8, mm=False)
        g = (x0 + z / 2, y0 + z / 2)                         # la gorge : de la racine au milieu de la face du cordon
        T.ligne((x0, y0), g, CQ.INK, 0.6, tirets=(2, 1.5), mm=False)
        T.texte((g[0] + 0.18 * L, g[1] - 0.14 * L), "a = " + self.a, CQ.PETIT, CQ.INK, False, "left", mm=False)
        m, u = (x0 + z / 4, y0 + z / 4), 0.42 * L            # le repère au milieu de la gorge
        T.fleche(m, (m[0] - u * _R2, m[1] + u * _R2), CQ.ROUGE, 1.0, 4.2, mm=False)
        T.fleche(m, (m[0] + u * _R2, m[1] + u * _R2), CQ.TEAL, 1.0, 4.2, mm=False)
        T.cercle(m, 2.6, fond="#FFFFFF", col=CQ.VIOLET, lw=0.8, mm=False)
        T.cercle(m, 0.8, fond=CQ.VIOLET, col=CQ.VIOLET, lw=0.4, mm=False)
        T.texte((m[0] - u * _R2 - 2, m[1] + u * _R2 + t_ * 0.5), "n", CQ.PETIT, CQ.ROUGE, True, "right", mm=False)
        T.texte((m[0] + u * _R2 + 2, m[1] + u * _R2 + t_ * 0.5), "t", CQ.PETIT, CQ.TEAL, True, "left", mm=False)
        T.texte((m[0] + 4, m[1] - t_ * 0.9), "e", CQ.PETIT, CQ.VIOLET, True, "left", mm=False)
        T.texte((x, y + 2.3 * t_), " · ".join(f"{sym} = {val} N/mm²" for sym, val in self.valeurs), CQ.PETIT, CQ.INK, False, "left",
                mm=False)
        T.texte((x, y + 0.8 * t_), "σ⊥ selon n, τ⊥ selon t, τ∥ selon e — EN 1993-1-8 fig. 4.5", CQ.PETIT, CQ.MUT, False, "left",
                mm=False)


def gorge(R, fs: float = 0.0) -> DessinGorge:
    """La vue du plan de gorge au point qui gouverne (``R`` : le ``Resultat`` du développement), dont le plus petit texte
    vaut ``fs`` (pt à l'échelle 1)."""
    from acier.note_a3.developpement import fmt
    kt = fs / CQ.PETIT if fs else 1.0
    g = R.g
    vals = (("σ⊥", fmt(float(g["sigma_perp"]))), ("τ⊥", fmt(float(g["tau_perp"]))), ("τ∥", fmt(float(g["tau_par"]))))
    return DessinGorge(fmt(float(g["a"])) + " mm", vals, kt, LARGEUR, LARGEUR * H_GORGE)


def a_une_gorge(R) -> bool:
    """Le cas a-t-il un point qui gouverne sur un cordon d'ANGLE ? Une soudure à pénétration n'a pas la gorge de la fig. 4.5 : avant le
    24/12/2026, une pénétration partielle p 4 était dessinée comme un cordon d'angle coté « a = 0,6667 mm » (le poids d'une de
    ses trois lignes de gorge), un bout à bout comme un cordon dans l'angle d'un T."""
    if R is None or not R.checks or R.g is None or R.g.get("pleine") or "sigma_perp" not in R.g:
        return False
    return not any(c["nom"] == R.g["cordon"] and c.get("bout_a_bout") for c in R.res.get("cordons") or [])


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


def figure_gorge(R) -> Figure:
    """Le plan de gorge au point qui gouverne (NA4 7/7), au chapitre de la vérification qui décide (02/01/2027)."""
    return Figure(Vue(TITRE_GORGE, lambda fs, r=R: gorge(r, fs)), dessinateur(), H_FIGURE)


def vues(sc: Dict, taux: bool = True, R=None) -> List[Vue]:
    """Les vues de la colonne grise : la pièce et sa charge (un gabarit : ``piece``), le croquis, puis l'élévation d'une pièce posée ou
    la coupe de deux plats ; ``taux`` faux : la note sans les taux ; ``R`` : le ``Resultat`` du développement."""
    out = []
    cfg = R.res.get("config") if R is not None else None
    if cfg in SC.VUES and cfg != "C8" and "efforts" in R.res and "pieces" in R.res:
        out.append(Vue(SC.VUES[cfg][PIECE.get(cfg, 0)][1], lru_cache(maxsize=None)(lambda fs, r=R.res: piece(r, fs))))
    out.append(Vue(titre_croquis(sc), lru_cache(maxsize=None)(lambda fs, s=sc: croquis(s, fs, taux))))        # (le brouillon et la note : un seul)
    enc = sc.get("encarts") or {}
    if "elevation" in enc:
        out.append(Vue("Élévation", lambda fs, s=sc, e=enc["elevation"]: encart("elevation", e, s, fs)))
    elif "coupe" in enc:
        out.append(Vue("Coupe, vue de dessus", lambda fs, s=sc, e=enc["coupe"]: encart("coupe", e, s, fs)))
    return out


def dessinateur() -> DessinateurSoudure:
    return DessinateurSoudure()
