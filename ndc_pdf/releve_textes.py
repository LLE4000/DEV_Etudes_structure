# -*- coding: utf-8 -*-
"""Le RELEVÉ DES TEXTES au point d'écriture des notes (lot DH, correction G1 du 16/12/2026).

Les gardes de classe des notes (``tests/test_coupures_notes.py``, ``test_textes_dessins.py``,
``test_sans_taux_valeurs.py``, ``test_point_decimal_notes.py``) lisent le PDF comme l'œil le lit ; ce relevé leur dit
ce que le PDF ne dit pas :

- la ZONE de chaque texte : « dessin », « cartouche »… — DÉCLARÉE par la source qui peint cette partie de la page
  (``zone`` : son rectangle, sur la toile, au moment où elle peint). Un texte hors de toute zone est du calcul ;
- les REPLIS : les lignes qu'un repli a produites (``ndc_pdf.kit.Doc.wrap``, ``ndc_pdf.riche.envelopper``, les
  substitutions repliées de ``ndc_pdf.riche.formule_calee``), pour juger la coupure entre deux lignes d'un même repli
  posées l'une sous l'autre ;
- les TEXTES TRONQUÉS par « … » (``Doc.fit``, ``riche.ajuster``) ;
- chaque texte posé par le point d'écriture du kit (``ndc_pdf.fonts.draw_text``, les glyphes de ``ndc_pdf.mathx``) :
  sa position sur la page, sa taille, sa police, sa largeur, sa zone.

ÉTEINT (``ACTIF is None``, toujours, hors des gardes) : chaque crochet ne lit que cette variable et rend la main ; le
relevé n'écrit jamais rien sur la toile — une note est identique À L'OCTET, crochets posés ou non, relevé allumé ou
non (prouvé par ``tests/test_textes_dessins.py`` sur des notes de types différents).

Il n'importe que la bibliothèque standard : il voyage dans ``note.zip`` avec le reste de ``ndc_pdf`` (le navigateur
le charge, éteint)."""
import contextlib
import functools
import math

ACTIF = None                 # le relevé en cours (``Releve``) ; None : éteint
_RIEN = contextlib.nullcontext()


class Releve:
    """Ce qu'un relevé a noté, toile par toile (une toile reportlab : une note, ou un brouillon jeté par la mise en
    page — seul le client sait lesquelles sont gardées, ``sauvee``)."""

    def __init__(self):
        self.toiles = []         # les toiles vues, dans l'ordre (gardées : leur identité ne se réemploie pas)
        self._index = {}         # id(toile) → rang
        self.sauvees = []        # les rangs des toiles enregistrées (``sauvee``), dans l'ordre
        self.textes = []         # dict : toile, page, x, y, dx, dy (le sens), taille, largeur, texte, police, zone
        self.zones = []          # dict : toile, page, nom, rect (x0, y0, x1, y1 : la page, y vers le haut)
        self.replis = []         # dict : sorte, lignes (textes), police, taille, largeur
        self.lignes = []         # dict : sorte, repli, rang, toile, page, x, y, texte, taille (une ligne posée d'un coup)
        self.tronques = []       # dict : sorte, complet, tronque, police, taille, largeur, libre
        self._pile = []          # les zones ouvertes (rangs dans ``zones``)
        self._riches = {}        # id(ligne de jetons) → (rang du repli, rang de la ligne, la ligne elle-même)

    # ------------------------------------------------------------------ les toiles
    def toile(self, c):
        k = self._index.get(id(c))
        if k is None:
            k = self._index[id(c)] = len(self.toiles)
            self.toiles.append(c)
        return k

    def sauvee(self, c):
        """La toile ``c`` est enregistrée (``Canvas.save`` ou ``getpdfdata``) : ses textes sont dans un PDF."""
        k = self.toile(c)
        if k not in self.sauvees:
            self.sauvees.append(k)

    @staticmethod
    def _page(c):
        try:
            return c.getPageNumber()
        except AttributeError:
            return 0

    @staticmethod
    def _matrice(c):
        return getattr(c, "_currentMatrix", (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))

    # ------------------------------------------------------------------ ce que les crochets notent
    def texte(self, c, x, y, texte, police, taille, largeur):
        a, b, cc, d, e, f = self._matrice(c)
        k = math.hypot(a, b) or 1.0
        self.textes.append(dict(toile=self.toile(c), page=self._page(c), x=a * x + cc * y + e, y=b * x + d * y + f,
                                dx=a / k, dy=b / k, taille=taille * k, largeur=largeur * k, texte=texte, police=police,
                                zone=self._pile[-1] if self._pile else -1))

    def ouvrir_zone(self, nom, c, x, y, w, h):
        a, b, cc, d, e, f = self._matrice(c)
        coins = [(a * px + cc * py + e, b * px + d * py + f) for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
        xs, ys = [p[0] for p in coins], [p[1] for p in coins]
        self.zones.append(dict(toile=self.toile(c), page=self._page(c), nom=nom,
                               rect=(min(xs), min(ys), max(xs), max(ys)), parent=self._pile[-1] if self._pile else -1))
        self._pile.append(len(self.zones) - 1)

    def fermer_zone(self):
        if self._pile:
            self._pile.pop()

    def repli(self, sorte, lignes, police, taille, largeur, jetons=None):
        """Un repli : ses lignes ; ``jetons`` (riche) : les objets lignes, GARDÉS par le relevé le temps qu'il vit — leur
        identité ne peut donc pas resservir à une autre ligne (constat de relecture du 16/12/2026 : des listes
        temporaires réemployaient l'adresse d'une ligne d'un autre repli)."""
        k = len(self.replis)
        self.replis.append(dict(sorte=sorte, lignes=list(lignes), police=police, taille=taille, largeur=largeur))
        for i, j in enumerate(jetons or ()):
            self._riches[id(j)] = (k, i, j)
        return k

    def ligne(self, sorte, c, x, y, texte, taille, police=None, ref=None):
        """Une ligne posée d'un coup (riche, formule) : ``ref`` = l'objet ligne d'un repli riche (son identité) ou
        ``(repli, rang)``."""
        if ref is not None and not isinstance(ref, tuple):
            v = self._riches.get(id(ref))
            ref = v[:2] if v is not None and v[2] is ref else None
        a, b, cc, d, e, f = self._matrice(c)
        k = math.hypot(a, b) or 1.0
        self.lignes.append(dict(sorte=sorte, repli=ref[0] if ref else None, rang=ref[1] if ref else None,
                                toile=self.toile(c), page=self._page(c), x=a * x + cc * y + e, y=b * x + d * y + f,
                                texte=texte, taille=taille * k, police=police,
                                zone=self._pile[-1] if self._pile else -1))

    def tronque(self, sorte, complet, tronque, police, taille, largeur, libre=False):
        """Une troncature par « … » ; ``libre`` : le texte est un champ LIBRE d'identification (projet, partie, chantier,
        nom du cas), DÉCLARÉ par la mise en page qui le pose (constat de relecture du 18/12/2026 : l'exception du cartouche
        ne vaut que pour lui — un texte que le site compose, tronqué, reste une faute)."""
        self.tronques.append(dict(sorte=sorte, complet=complet, tronque=tronque, police=police, taille=taille,
                                  largeur=largeur, libre=bool(libre)))


# ---------------------------------------------------------------------- l'interrupteur et les zones
@contextlib.contextmanager
def allume():
    """Allume un relevé neuf le temps du bloc (``with allume() as r:``) ; l'éteint en sortant, quoi qu'il arrive."""
    global ACTIF
    avant, ACTIF = ACTIF, Releve()
    try:
        yield ACTIF
    finally:
        ACTIF = avant


@contextlib.contextmanager
def _zone(r, nom, c, x, y, w, h):
    r.ouvrir_zone(nom, c, x, y, w, h)
    try:
        yield
    finally:
        r.fermer_zone()


def en_zone(nom, rect):
    """Décorateur de la fonction qui peint une zone : ``rect(*args, **kwargs)`` → ``(toile, x, y, w, h)``, le rectangle
    de la zone, lu dans les arguments de l'appel. Éteint : l'appel tel quel."""
    def decorer(f):
        @functools.wraps(f)
        def peindre(*a, **k):
            r = ACTIF
            if r is None:
                return f(*a, **k)
            with _zone(r, nom, *rect(*a, **k)):
                return f(*a, **k)
        return peindre
    return decorer


def zone(nom, c, x, y, w, h):
    """La source qui peint une partie de la page la déclare : ``with zone("dessin", c, x, y, w, h):`` autour de ce
    qu'elle peint dans ce rectangle (repère courant de la toile ``c``, origine en bas à gauche). Éteint : rien."""
    r = ACTIF
    if r is None:
        return _RIEN
    return _zone(r, nom, c, x, y, w, h)
