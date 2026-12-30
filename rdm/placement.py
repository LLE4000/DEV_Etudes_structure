# -*- coding: utf-8 -*-
"""LA RÈGLE DE PLACE LIBRE des textes d'un dessin (lot DH, K1.1 ; décision du chef de lot du 17/12/2026 : UNE règle, que
chaque dessin importe sans la changer — le choix de profilé, à l'écran et dans la note ; le croquis des soudures).

Un texte ne se pose que sur une place LIBRE, jugée :
- à la taille où il sera IMPRIMÉ (sa taille FINALE : l'appelant la connaît AVANT de placer ; plus aucune taille ni aucun
  texte ne change après le placement) ;
- contre TOUS les textes déjà posés dans le dessin (``Placeur.pris``) et ce que l'appelant y a déclaré occupé ;
- avec un ÉCART LISIBLE : côte à côte, au moins ``COTE_A_COTE`` (1/6) de la plus petite des deux tailles ; l'un au-dessus
  de l'autre, au moins ``DESSUS`` (0,5 pt imprimé) ; jamais d'encre commune. En dessous, deux étiquettes se lisent comme un
  seul mot (« comprimée27,71 »).
Sans place libre, un REFUS NOMMÉ (``Refus`` : le texte, chaque candidat essayé et ce qui le gênait) : l'appelant pose le
texte sur une LIGNE DE PLUS, ou en LÉGENDE — jamais sur une place prise.

LA LARGEUR d'un texte est fournie par l'APPELANT (``largeur(texte, taille, gras) → unités du dessin``) : la note passe la
métrique de sa police (Carlito : ``ndc_pdf.svg.largeur_texte``), l'écran son estimation prudente
(``api_web.dessin_profil.largeur_ecran``) — un dessin n'importe pas le kit des notes, et ce module ne lit aucune police.
Sa HAUTEUR : de ``ASCENDANTE`` × taille au-dessus de sa ligne de base à ``DESCENDANTE`` × taille dessous (Carlito, mesuré
sur ses glyphes : « É » monte à 0,84 du corps, « g » descend à 0,17) ; un texte qui monte ou descend plus (un indice
décalé) donne les siennes (``haut``, ``bas``). La boîte d'un texte contient l'encre de ses lettres : une place libre ici
est libre pour le juge, qui mesure l'encre lettre à lettre.

COPIES NOMMÉES : ``COTE_A_COTE`` et ``DESSUS`` sont aussi ceux du JUGE des dessins des notes
(``tests/outils_notes/juge_dessins.py``, qui juge l'encre lue sur le PDF) : deux sources, parce que l'une est la RÈGLE et
l'autre la MESURE ; ``tests/test_placement.py`` les lie (une valeur changée d'un seul côté rougit).

Bibliothèque standard seule (aucun numpy) : le module tourne dans le navigateur.

API — FIGÉE le 18/12/2026 (le croquis des soudures l'importe sans la changer ; une évolution S'AJOUTE, elle ne modifie rien
de ce qui suit). Unités : celles du dessin, y vers le BAS (le repère du SVG) ; une taille est le corps du texte, dans ces
unités ; ``pt`` : la taille IMPRIMÉE (en points) d'une unité du dessin — 1 à l'écran ; dans une note, au moins
``T_MIN`` / (la taille du plus petit texte dans le dessin), le plus petit texte ne s'imprimant jamais sous ``T_MIN``.

    COTE_A_COTE = 1/6        l'écart côte à côte au-dessous duquel deux textes se touchent, en fraction de la plus petite
                             des deux tailles (sans unité : la règle ne dépend pas de l'échelle)
    DESSUS = 0.5             l'écart l'un sur l'autre au-dessous duquel deux textes se touchent, en points IMPRIMÉS (dans
                             le dessin : DESSUS / pt)
    ASCENDANTE = 0.85, DESCENDANTE = 0.25    la hauteur d'un texte au-dessus et au-dessous de sa ligne de base (du corps)
    INTERLIGNE = 1.15                        d'une ligne de base à la suivante, quand un texte se replie (du corps)

    Boite(x0, y0, x1, y1)                       un rectangle du dessin (x0 ≤ x1, y0 ≤ y1)
    boite(x, y, texte, taille, ancre, largeur, gras=False, haut=ASCENDANTE, bas=DESCENDANTE) -> Boite
        la boîte du texte posé au point (x, y) de sa ligne de base ; ``ancre`` : "start" | "middle" | "end" (le
        ``text-anchor`` du SVG) ; une autre ancre : ValueError
    ecarts(a, b) -> (cote, dessus)
        les écarts de deux boîtes : côte à côte (quand leurs hauteurs se recouvrent) et l'un sur l'autre (quand leurs
        largeurs se recouvrent) ; None quand elles ne se font pas face ; négatif : elles se recouvrent
    gene(b, taille, autre, taille_autre, pt=1.0) -> bool
        la boîte ``b`` d'un texte de corps ``taille`` est-elle trop près de ``autre`` (un texte de corps ``taille_autre``,
        ou un obstacle sans texte : ``taille_autre`` = 0, l'écart côte à côte se juge alors sur ``taille``) ?
    class Placeur(largeur, pt=1.0):
        pris                                    [(Boite, taille, texte)] : ce qui est posé ou occupé, dans l'ordre
        occuper(b, taille=0.0, texte="")        déclare une place prise hors de la règle (un trait, un fond, un texte à
                                                une place fixe) : elle compte pour les suivants
        libre(b, taille) -> bool                aucune place prise n'est trop près de ``b``
        premiere_gene(b, taille) -> (Boite, taille, texte) | None
                                                la première place prise trop près de ``b``
        placer(texte, taille, candidats, gras=False, haut=ASCENDANTE, bas=DESCENDANTE) -> Place | Refus
            ``candidats`` : [(x, y, ancre)] dans l'ordre de préférence ; le premier libre est PRIS (il entre dans
            ``pris``) et rendu ; aucun : un ``Refus``, et rien n'est pris
    Place(texte, taille, x, y, ancre, boite)    VRAIE (``bool(place) is True``)
    Refus(texte, taille, essais)                FAUSSE (``bool(refus) is False``) ; ``essais`` : [(x, y, ancre, boite,
                                                gêne)], la gêne étant le texte de la première place prise trop proche
                                                (« » : un obstacle) ; ``raison`` : la phrase qui nomme le texte refusé
                                                et ce qui le gênait
    largeur_prudente(texte, taille, gras=False) -> float         (AJOUTÉE le 23/12/2026, lot DH, étape 5)
        la largeur qu'un texte prend AU PLUS dans les dessins qu'un moteur donne à la fois à l'écran et à la note (le plan
        du plancher, les vues du garde-corps) : ni la police de l'écran ni celle de la note n'y est connue
"""
from dataclasses import dataclass, field
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

COTE_A_COTE = 1.0 / 6.0          # (copie nommée : tests/outils_notes/juge_dessins.COTE_A_COTE)
DESSUS = 0.5                     # pt imprimés (copie nommée : tests/outils_notes/juge_dessins.DESSUS)
ASCENDANTE = 0.85                # au-dessus de la ligne de base, en fraction du corps (Carlito : « É » monte à 0,84)
DESCENDANTE = 0.25               # au-dessous (Carlito : « g » descend à 0,17 ; la descente de sa police, 0,25)
# d'une ligne de base à la suivante d'un texte replié sur deux lignes, en fraction du corps. Nommé ICI, avec les autres mesures d'un texte :
# écrit « 1.15 » dans le dessin du plancher, il s'y confondait avec l'ancien γs que tests/test_audit2_plancher_moteur.py (CROI-10) y interdit
INTERLIGNE = 1.15
ANCRES = ("start", "middle", "end")

Largeur = Callable[[str, float, bool], float]


class Boite(NamedTuple):
    """Un rectangle du dessin : x0 ≤ x1, y0 ≤ y1 (y vers le bas)."""
    x0: float
    y0: float
    x1: float
    y1: float


def boite(x: float, y: float, texte: str, taille: float, ancre: str, largeur: Largeur, gras: bool = False,
          haut: float = ASCENDANTE, bas: float = DESCENDANTE) -> Boite:
    """La boîte du texte ``texte`` posé au point (x, y) de sa ligne de base, de corps ``taille``, ancré « start »,
    « middle » ou « end » ; sa largeur mesurée par ``largeur`` (l'appelant) ; sa hauteur, de ``haut`` × taille au-dessus de
    la ligne de base à ``bas`` × taille dessous."""
    if ancre not in ANCRES:
        raise ValueError(f"ancre inconnue : « {ancre} » (« start », « middle » ou « end »)")
    w = float(largeur(texte, taille, gras))
    x0 = x if ancre == "start" else (x - w / 2.0 if ancre == "middle" else x - w)
    return Boite(x0, y - haut * taille, x0 + w, y + bas * taille)


def ecarts(a: Boite, b: Boite) -> Tuple[Optional[float], Optional[float]]:
    """(côte à côte, l'un sur l'autre) : l'écart horizontal de deux boîtes dont les hauteurs se recouvrent, l'écart
    vertical de deux boîtes dont les largeurs se recouvrent ; None sinon ; négatif : elles se recouvrent."""
    gx = max(a.x0, b.x0) - min(a.x1, b.x1)
    gy = max(a.y0, b.y0) - min(a.y1, b.y1)
    return (gx if gy < 0 else None), (gy if gx < 0 else None)


def gene(b: Boite, taille: float, autre: Boite, taille_autre: float, pt: float = 1.0) -> bool:
    """La boîte ``b`` (un texte de corps ``taille``) est-elle trop près de ``autre`` ? Recouvrement : toujours ; côte à côte
    à moins de ``COTE_A_COTE`` × la plus petite des deux tailles (un obstacle sans texte, taille 0 : celle de ``b``) ; l'une
    sur l'autre à moins de ``DESSUS`` pt imprimés (``pt`` : la taille imprimée d'une unité du dessin)."""
    cote, dessus = ecarts(b, autre)
    if cote is not None and dessus is not None:          # (elles se font face des deux côtés : elles se recouvrent)
        return True
    t = min(taille, taille_autre) if taille_autre > 0 else taille
    if cote is not None and cote < COTE_A_COTE * t:
        return True
    if dessus is not None and dessus < DESSUS / pt:
        return True
    return False


@dataclass
class Place:
    """Un texte posé : son point d'ancrage, son ancre, sa boîte."""
    texte: str
    taille: float
    x: float
    y: float
    ancre: str
    boite: Boite

    def __bool__(self) -> bool:
        return True


@dataclass
class Refus:
    """Aucun candidat libre pour ``texte`` : chaque essai (x, y, ancre, boîte, ce qui gênait) — le refus est NOMMÉ ; il est
    faux (``bool``) : l'appelant pose le texte sur une ligne de plus ou en légende."""
    texte: str
    taille: float
    essais: List[Tuple[float, float, str, Boite, str]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return False

    @property
    def raison(self) -> str:
        genes = sorted({g for *_r, g in self.essais})
        return (f"« {self.texte} » : aucune place libre parmi {len(self.essais)} candidat(s) — gêné par "
                + (", ".join(f"« {g} »" if g else "un obstacle" for g in genes) or "rien (aucun candidat)"))


class Placeur:
    """Les textes d'UN dessin, posés un à un sur une place libre (``placer``), et ce que l'appelant y déclare occupé
    (``occuper``). ``largeur`` : la mesure de l'appelant ; ``pt`` : la taille imprimée d'une unité du dessin.

    (30/12/2026) Les places prises sont aussi rangées par RANGÉES du dessin : un texte n'est gêné que par ce qui est près de
    lui, et la recherche ne lit que ses rangées. La règle reste ``gene``, écrite ici sans appel de fonction ;
    ``tests/test_placement.py`` les compare sur des dessins tirés au hasard."""
    RANGEE = 24.0                       # unités du dessin
    HAUTES = 40                         # une place plus haute que ces rangées est lue pour tous les textes

    def __init__(self, largeur: Largeur, pt: float = 1.0):
        self.largeur = largeur
        self.pt = float(pt)
        self.pris: List[Tuple[Boite, float, str]] = []
        self._rangees: dict = {}        # rangée → [(rang dans ``pris``, x0, y0, x1, y1, taille)] ; None : les hautes

    def _prendre(self, b: Boite, taille: float, texte: str) -> None:
        place = (len(self.pris), b.x0, b.y0, b.x1, b.y1, float(taille))
        self.pris.append((b, float(taille), texte))
        bas, haut = min(b.y0, b.y1), max(b.y0, b.y1)
        rangs = range(int(bas // self.RANGEE), int(haut // self.RANGEE) + 1) if haut - bas <= self.HAUTES * self.RANGEE else (None,)
        for r in rangs:
            self._rangees.setdefault(r, []).append(place)

    def occuper(self, b: Boite, taille: float = 0.0, texte: str = "") -> None:
        """Une place prise hors de la règle (un trait, un fond, un texte posé à une place fixe) : elle compte."""
        self._prendre(b, taille, texte)

    def premiere_gene(self, b: Boite, taille: float) -> Optional[Tuple[Boite, float, str]]:
        """La première place prise trop près de ``b`` (un texte de corps ``taille``), ou None : la règle de ``gene``."""
        x0, y0, x1, y1 = b
        dessus, cote = DESSUS / self.pt, COTE_A_COTE * taille
        marge = max(dessus, cote, 0.0) + 1.0
        premier = len(self.pris)
        for r in (None, *range(int((y0 - marge) // self.RANGEE), int((y1 + marge) // self.RANGEE) + 1)):
            for n, ax0, ay0, ax1, ay1, autre in self._rangees.get(r, ()):
                if n >= premier:
                    break
                gy = (y0 if y0 > ay0 else ay0) - (y1 if y1 < ay1 else ay1)
                if gy >= dessus:
                    continue
                gx = (x0 if x0 > ax0 else ax0) - (x1 if x1 < ax1 else ax1)
                if gx < 0 or (gy < 0 and gx < (COTE_A_COTE * autre if 0 < autre < taille else cote)):
                    premier = n
                    break
        return self.pris[premier] if premier < len(self.pris) else None

    def libre(self, b: Boite, taille: float) -> bool:
        """Aucune place prise n'est trop près de ``b`` (un texte de corps ``taille``)."""
        return self.premiere_gene(b, taille) is None

    def placer(self, texte: str, taille: float, candidats: Sequence[Tuple[float, float, str]], gras: bool = False,
               haut: float = ASCENDANTE, bas: float = DESCENDANTE):
        """La première place libre parmi ``candidats`` [(x, y, ancre)], prise (elle entre dans ``pris``) : ``Place`` ; aucune :
        ``Refus`` (faux), qui nomme chaque essai et ce qui le gênait — rien n'est pris."""
        refus = Refus(texte, taille)
        for x, y, ancre in candidats:
            b = boite(x, y, texte, taille, ancre, self.largeur, gras, haut, bas)
            g = self.premiere_gene(b, taille)
            if g is None:
                self._prendre(b, taille, texte)
                return Place(texte, taille, x, y, ancre, b)
            refus.essais.append((x, y, ancre, b, g[2]))
        return refus


# ---------------------------------------------------------------- la largeur prudente (ajoutée le 23/12/2026)
# COPIE NOMMÉE de ``api_web.commun.LARGEUR_ECRAN`` (un moteur ne lit pas l'écran ; tests/test_garde_corps_schemas.py les lie) :
# la table de l'écran, plus large que Carlito, la police des notes ; le « _ » d'un symbole y compte comme un signe.
LARGEUR_PRUDENTE = {"nul": (0.0, 0.0), "etroit": (0.38, 0.41), "minuscule": (0.65, 0.69), "chiffre": (0.65, 0.68),
                    "signe": (0.67, 0.68), "capitale": (0.78, 0.80), "large": (1.0, 1.04)}
_NULS = frozenset("\u200b\u200c\u200d\u2060")
_ETROITS = frozenset("fijlrtı .,:;'’·|()[]!\u00a0\u202f")
_LARGES = frozenset("mwMWœŒ%ψφ")


def _sorte(ch: str) -> str:
    if ch in _NULS:
        return "nul"
    if ch in _ETROITS:
        return "etroit"
    if ch in _LARGES:
        return "large"
    if ch.isdigit():
        return "chiffre"
    if ch.islower():
        return "minuscule"
    return "capitale" if ch.isupper() else "signe"


def largeur_prudente(texte: str, taille: float, gras: bool = False) -> float:
    """La largeur qu'un texte prend au plus, à la taille ``taille``, à l'écran comme dans une note."""
    g = 1 if gras else 0
    return taille * sum(LARGEUR_PRUDENTE[_sorte(ch)][g] for ch in str(texte))
