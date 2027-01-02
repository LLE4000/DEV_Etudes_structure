# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la DESCRIPTION d'une page (une responsabilité : ce que le client compose et que la
mise en page dessine, sans rien recalculer).

Le client (le module dont c'est la note) compose une ``Page`` : chaque texte y arrive écrit — par le moteur pour les
lignes de calcul et les limites (``acier/note_a3/developpement.py``), par ``acier/note_a3/composer.py`` pour la forme
— ; ``acier/note_a3/mise_en_page.py`` la range et la dessine.

Le gabarit (décisions du propriétaire du 10/12/2026 et du 12/12/2026) :

- À GAUCHE, la colonne grise est celle du DESSIN : les ``vues`` du type, aussi grandes que la colonne le permet,
  cotées (texte imprimé constant, jamais sous 6 pt), puis les ``hypotheses`` s'il reste de la place (sinon elles
  passent dans les colonnes de calcul, après les premiers chapitres) ;
- à droite, deux colonnes encadrées : les ``chapitres`` d'abord — « 1 Limites » en tête de la deuxième colonne,
  puis les pinces et entraxes —, puis les vérifications groupées par élément (``groupes``), le récapitulatif
  (``recap``) pour finir. Chaque chapitre est un ``Bloc`` numéroté.

On regarde à gauche, on vérifie à droite."""
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union


@dataclass
class Ligne:
    """Une ligne de calcul : ``gauche`` (« Fv,Rd = αv·fub·A/γM2 »), ``milieu`` (« = 0,6 × 800 × 245/1,25/10³ »),
    ``resultat`` (« = 94,08 », gras, aligné à droite) et son ``unite`` (« kN », dans sa colonne). ``pleine`` : un texte
    sur toute la largeur (une donnée composée, un critère « a ≥ 3 mm ») ; ``note`` : un commentaire, en petit ;
    ``gras`` : la dernière ligne."""
    gauche: str
    milieu: str = ""
    resultat: str = ""
    unite: str = ""
    gras: bool = False
    pleine: bool = False
    note: bool = False


@dataclass
class Sens:
    """Le petit tableau des deux directions : ``titres`` (« vertical », « horizontal ») ; ``lignes`` :
    ``[(symbole, (Ligne de la 1re direction, Ligne de la 2e))]`` — chaque case est une ligne de calcul entière."""
    titres: Sequence[str]
    lignes: Sequence[Tuple[str, Sequence[Ligne]]]


@dataclass
class FinSansTaux:
    """La dernière ligne SANS les taux : ``quoi`` (« Boulon le plus sollicité »), ``sollicitant`` (« FEd = 66,7 kN »),
    ``resistant`` (« FRd = 188,2 kN ») — ou, d'une interaction (lot DH, étape 3, K2.5), ``comparaison`` : sa somme comparée
    à sa limite et le verdict (« Σ ≤ 1 : OK »), à la place du sollicitant et du résistant."""
    quoi: str
    sollicitant: str
    resistant: str
    comparaison: str = ""


@dataclass
class Tableau:
    """Un petit tableau : ``entetes``, ``lignes`` (listes de chaînes) ; ``droite`` : les colonnes alignées à droite ;
    ``etat`` : par ligne, None ou le verdict (True / False) d'une dernière colonne « OK / NON OK »."""
    entetes: Sequence[str]
    lignes: Sequence[Sequence[str]]
    droite: Sequence[int] = ()
    largeurs: Optional[Sequence[float]] = None      # en fraction de la largeur (None : la première plus large)
    etat: Optional[Sequence[Optional[bool]]] = None


@dataclass
class Colonne:
    """Une colonne d'un ``TableauCalcul`` : son ``symbole`` (« M »), sa ``formule`` littérale (« R·(bras + Δx) » ; vide :
    une donnée de la ligne, s ou t) et son ``unite`` (« kN·m »)."""
    symbole: str
    formule: str = ""
    unite: str = ""


@dataclass
class Rangee:
    """Une ligne d'un ``TableauCalcul`` : son ``etiquette`` (« 1 », « ◉ »), ses ``cellules`` (les résultats imprimés,
    une par colonne, sans unité), son ``taux`` (une décimale ; vide sans les taux), son verdict ``ok`` (None : aucun) ;
    ``verdict`` faux : une information (taux en gris, « hors verdict » ou ``mot``) ; ``gouverne`` : la ligne
    dimensionnante de la note."""
    etiquette: str
    cellules: Sequence[str]
    taux: str = ""
    ok: Optional[bool] = None
    verdict: bool = True
    mot: str = ""
    gouverne: bool = False


@dataclass
class TableauCalcul:
    """Un tableau de CALCUL (NA5, 13/12/2026) : une ligne par coupe, une colonne par grandeur, la FORMULE de chaque
    grandeur dans son en-tête (« M = R·(bras + Δx) ») — chaque case se refait à la calculette depuis l'en-tête et les
    valeurs de sa ligne. ``entete`` : l'en-tête de la colonne des étiquettes ; ``taux`` : celui de la colonne du taux
    (« η = σéq/σadm » ; vide sans les taux) ; la dernière colonne porte le verdict de chaque ligne."""
    colonnes: Sequence[Colonne]
    rangees: Sequence[Rangee]
    entete: str = ""
    taux: str = ""


@dataclass
class Figure:
    """Un DESSIN dans une colonne de calcul (NA5 : la carte de von Mises des cornières, à côté des tableaux des
    sections) : sa ``vue`` (``Vue`` : la fabrique du client), son ``dessinateur`` ; il prend la largeur de la colonne,
    sa hauteur suit ses proportions, au plus ``h_max`` points ; son texte s'imprime à 7 pt (``dessins.tailler``)."""
    vue: object
    dessinateur: object
    h_max: float = 300.0
    tailles: dict = field(default_factory=dict, repr=False, compare=False)   # (la mesure, faite une fois par largeur)
    # (NA5 4/4) un dessin qui peut SUIVRE son chapitre : quand le chapitre ne tient pas dans ce qui reste de la colonne
    # et qu'il y tiendrait sans lui, le chapitre est posé entier sans le dessin, et le dessin ouvre la colonne suivante
    # sous sa légende « <titre de la vue> (§ n) » — au lieu d'un chapitre renvoyé entier et d'une fin de colonne vide
    flottante: bool = False


@dataclass
class Limites:
    """Le tableau « Limites » : ``pieces`` = ``[(pièce, [(usage, calcul, valeur), …]), …]`` ; ``unite`` : celle de
    la colonne des valeurs (son en-tête) quand toutes la partagent, sinon "" (chaque valeur porte alors la sienne) ; ``tete`` : le
    nom de la première colonne (« Effort » : le calcul des efforts d'une barre, 02/01/2027) ; ``colonnes`` : où commence le calcul, en
    fraction de la largeur, et la largeur des valeurs (pt)."""
    pieces: Sequence[Tuple[str, Sequence[Tuple[str, str, str]]]]
    unite: str = ""
    tete: str = "Limite"
    colonnes: Tuple[float, float] = (0.42, 34)


@dataclass
class Bloc:
    """Un CHAPITRE numéroté : une vérification, ou les limites, ou les pinces. ``eta`` / ``ok`` : ceux du moteur (``ok``
    None : pas de verdict à droite du titre — les limites) ; ``taux`` : le taux formaté (une décimale), vide sans les
    taux ou quand le chapitre n'en a pas ; ``ed`` / ``rd`` : ses Ed et Rd formatés (récapitulatif) ; ``lignes`` :
    lignes de calcul, tableau des deux directions, ou un ``Tableau`` / des ``Limites`` ; ``verdict`` faux : une
    vérification que le moteur donne EN INFORMATION — son taux s'écrit en gris, « hors verdict » à la place de OK /
    NON OK (titre et récapitulatif) ; ``mot`` : le mot de l'écran qui dit pourquoi, à la place de « hors verdict »
    (« bloqué », « non couvert », « hors domaine » du choix de profilé, NA4 3/7) ; ``detail`` : un minimum de détail que le
    moteur ne compte pas parmi les taux (la gorge ≥ 3 mm) — le tableau de ``synthese`` n'en dit que le verdict."""
    cle: str
    titre: str
    ref: str
    eta: Optional[float]
    ok: Optional[bool]
    taux: str = ""
    ed: str = ""
    rd: str = ""
    ou: str = ""
    lignes: List[Union[Ligne, Sens, Tableau, Limites, TableauCalcul, Figure]] = field(default_factory=list)
    fin: Optional[Union[Ligne, FinSansTaux]] = None
    gouverne: bool = False
    numero: int = 0
    verdict: bool = True
    mot: str = ""
    detail: bool = False
    avec: Tuple[str, ...] = ()                           # les clés des vérifications IDENTIQUES que ce chapitre dit aussi
                                                         # (« Ailes A et B » : ``composer.reunir``)
    rang: int = 0                                        # sa place à la synthèse : négatif, avant celle qui décide, qui en
                                                         # reprend une valeur (``composer.ranger``)
    suite: bool = False                                  # la fin d'un chapitre coupé, dans la colonne d'après (``synthese.couler``)


@dataclass
class Groupe:
    """Les vérifications d'un élément physique (« Boulons », « Plat d'âme »…)."""
    titre: str
    blocs: List[Bloc]


@dataclass
class Vue:
    """Une vue de la colonne du dessin : son ``titre`` (« Élévation ») et sa ``fabrique`` : ``fabrique(fs)`` rend le
    dessin dont le texte a la taille ``fs`` (unités du dessin ; 0 : la taille par défaut du client) — la mise en page
    la rappelle jusqu'à ce que le texte s'imprime à la taille voulue (``acier/note_a3/dessins.py``)."""
    titre: str
    fabrique: Callable


@dataclass
class Page:
    """Ce que le client compose pour la mise en page."""
    titre: str                                           # pour l'en-tête d'une page de suite
    bandeau: Callable                                    # bandeau(d) → y : le bas du bandeau de la page 1
    conclusion: Optional[Callable]                       # conclusion(d, x, w) → hauteur, dessinée au bas de la page
                                                         # (``BAS``) : le kit la pose sous le récapitulatif
    vues: Sequence[Vue]                                  # la colonne du dessin, dans l'ordre
    dessinateur: object                                  # le dessinateur du client (``dessins.Dessinateur``)
    hypotheses: Sequence[str]
    chapitres: Sequence[Bloc]                            # en tête des colonnes de calcul : les limites, les pinces
    groupes: Sequence[Groupe]
    recap: Tableau                                       # le récapitulatif (une ligne par vérification, dans l'ordre)
    recap_fin: Sequence[Tuple]                           # lignes de fin : (texte, verdict ou None[, numéro])
    pied: Sequence[str]
    num_recap: int = 0                                   # le numéro du récapitulatif (le dernier chapitre ; à la synthèse, aucun)
    doc: dict = field(default_factory=dict)              # bureau, date, indice, projet, partie (page de suite)
    synthese: bool = False                               # la première page qui suffit (``synthese``, 02/01/2027)
    donnees: Sequence[Tuple[str, str]] = ()              # son tableau des données, sous le dessin : (libellé, valeur)
    plis: dict = field(default_factory=dict, repr=False, compare=False)      # ses textes déjà repliés (``NoteA3._replier``) :
                                                         # une note se construit plusieurs fois avant d'être retenue
