# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — la MISE EN PAGE partagée (une responsabilité : ranger et dessiner).

Ce module ne connaît AUCUN assemblage ni aucun moteur. Il dessine une ``Page`` — la description que
``note_a3_textes`` compose depuis le résultat du moteur — sur un ``ndc_pdf.kit.Doc`` dont la page ouverte est une A3
paysage. Il ne calcule rien et n'écrit aucun nombre : chaque texte arrive composé ; il le place, le replie dans SA
colonne et le dessine.

La page (décisions du propriétaire du 10/12/2026 : des notes aussi claires que celles du bureau, en A3 paysage, avec la
charte du site) :

- en tête, le BANDEAU des notes du site (celui de la note A4 du type, réemployé tel quel) ;
- à gauche, une colonne sur FOND GRIS CLAIR : « 1 Limites » (pièce, usage, calcul, valeur), l'élévation et la vue en
  plan, les pinces (Tab. 3.3), les hypothèses ;
- à droite, deux colonnes ENCADRÉES : les vérifications groupées par ÉLÉMENT PHYSIQUE, chacune un BLOC numéroté — titre
  en couleur, référence en petit, à droite le taux (une décimale) puis OK / NON OK (sans les taux : OK / NON OK seul) ;
  une ligne « où / quoi » ; les lignes de calcul en QUATRE colonnes alignées (« symbole = formule » | « = valeurs
  remplacées » | « = résultat » en gras, aligné à droite | unité) ; le petit tableau des deux directions ; la dernière
  ligne nette (« η = Ed/Rd = … = … % » ou, sans les taux, « sollicitant : … · résistant : … ») ;
- le RÉCAPITULATIF en fin de développement, la conclusion au bas de la dernière colonne de la page 1.

AUCUNE vérification n'est retirée faute de place : un bloc qui ne tient plus passe à la colonne suivante, puis à une
page de SUITE (même charte, trois colonnes encadrées). Rien n'est tronqué : un texte trop long se replie dans sa
colonne ; un mot qui ne tiendrait pas dans la sienne est relevé (``warnings``), comme un débordement vertical.
Ce qui a été imprimé est relevé (``blocs_imprimes``, ``lignes_imprimees``) : tests/test_note_a3.py le compare au
développement que le moteur écrit.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

from reportlab.lib.pagesizes import A3, landscape

from ndc_pdf.kit import Frame, mix
from ndc_pdf.styles import Encre
from acier.assemblages.note_kit import verdict

A3L = landscape(A3)
M = 22                       # la marge de la charte (celle du bandeau des notes A4)
BAS = 40                     # le bas du corps ; au-dessous, les deux lignes du pied
GAP = 14                     # entre deux colonnes
L_GAUCHE = 318               # la colonne grise
PAD = 9                      # le retrait du contenu dans un cadre
S_CORPS, LEAD = 7.6, 9.9     # les lignes de calcul
S_TITRE = 10.0               # le titre d'un bloc (et son verdict)
S_REF = 6.5                  # la référence, les notes
S_GROUPE = 8.2               # le titre d'un groupe (élément physique)
S_TAB, LEAD_TAB = 7.3, 9.6   # les petits tableaux
S_SECTION = 7.0              # les titres de section de la colonne grise (ÉLÉVATION…)
T_VIGNETTE = 6.0             # la plus petite cote d'un dessin de la colonne grise, IMPRIMÉE (pt) : lisible sur papier
MARGE_DESSIN = 3             # la marge de ``peindre`` autour d'un dessin (doubles_cornieres/rapport.peindre)
X_MILIEU = 0.43              # le début de la colonne « = valeurs remplacées », en fraction de la largeur
W_UNITE = 30                 # la colonne des unités, à droite du résultat
G_SENS = 46                  # la colonne « sens » du tableau des deux directions
ESPACE_BLOC = 7              # entre deux blocs
BOLD = "Carlito-Bold"


# ====================================================================== la description d'une page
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
    ``resistant`` (« FRd = 188,2 kN »)."""
    quoi: str
    sollicitant: str
    resistant: str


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
class Limites:
    """Le tableau « Limites » : ``pieces`` = ``[(pièce, [(usage, calcul, valeur), …]), …]`` ; ``unite`` : celle de
    la colonne des valeurs (son en-tête) quand toutes la partagent, sinon "" (chaque valeur porte alors la sienne)."""
    pieces: Sequence[Tuple[str, Sequence[Tuple[str, str, str]]]]
    unite: str = ""


@dataclass
class Bloc:
    """Une vérification. ``eta`` / ``ok`` : ceux du moteur ; ``taux`` : le taux formaté (une décimale), vide sans les
    taux ; ``ed`` / ``rd`` : ses Ed et Rd formatés (récapitulatif)."""
    cle: str
    titre: str
    ref: str
    eta: Optional[float]
    ok: Optional[bool]
    taux: str = ""
    ed: str = ""
    rd: str = ""
    ou: str = ""
    lignes: List[Union[Ligne, Sens]] = field(default_factory=list)
    fin: Optional[Union[Ligne, FinSansTaux]] = None
    gouverne: bool = False
    numero: int = 0


@dataclass
class Groupe:
    """Les vérifications d'un élément physique (« Boulons », « Plat d'âme »…)."""
    titre: str
    blocs: List[Bloc]


@dataclass
class Page:
    """Ce que ``note_a3_textes`` compose pour la mise en page."""
    titre: str                                           # pour l'en-tête d'une page de suite
    bandeau: Callable                                    # bandeau(d) → y : le bas du bandeau (note A4 du type)
    conclusion: Optional[Callable]                       # conclusion(d, x, w) → hauteur (au bas, x et w donnés)
    limites: Limites
    dessins: Sequence[Tuple[str, Callable]]              # (titre, fabrique(fs) → dessin peignable par ``peindre``)
    peindre: Callable                                    # peindre(d, dessin, x, y, w, h)
    pinces: Optional[Tableau]
    hypotheses: Sequence[str]
    groupes: Sequence[Groupe]
    recap: Tableau                                       # le récapitulatif (une ligne par bloc, dans l'ordre)
    recap_fin: Sequence[Tuple[str, Optional[bool]]]      # lignes de fin du récapitulatif : (texte, verdict ou None)
    pied: Sequence[str]
    num_recap: int = 0                                   # le numéro du récapitulatif (les blocs sont numérotés avant)
    doc: dict = field(default_factory=dict)              # bureau, date, indice, projet, partie (page de suite)


# ====================================================================== la mise en page
class NoteA3:
    """Compose les pages A3 d'une ``Page`` sur un ``ndc_pdf.kit.Doc`` dont la première page est ouverte (A3 paysage).
    Après ``construire`` : ``warnings`` (débordements, mots trop longs pour leur colonne : vide si tout tient),
    ``blocs_imprimes`` (les clés, dans l'ordre), ``lignes_imprimees`` (``[(clé, Ligne ou FinSansTaux)]``, chaque case
    du tableau des directions comprise), ``pages``."""

    def __init__(self, page: Page, style=None, bas_partage=None):
        self.P = page
        self.S = style or Encre()
        self.warnings, self.blocs_imprimes, self.lignes_imprimees = [], [], []
        self.pages = 1
        self._cle = None
        # le PARTAGE de la dernière page : quand ce qui reste après la page 1 tient dans UNE colonne dont le bas est
        # relevé à ``bas_partage`` (au-dessus du cartouche du plan), la page de suite n'a que cette colonne et
        # ``zone_libre`` = (x, haut, largeur) : la place du plan de principe (None : pas de partage)
        self.bas_partage = bas_partage
        self.zone_libre = None

    # ------------------------------------------------------------ petits outils
    def _replier(self, d, txt, police, taille, largeur, ou):
        """Les lignes de ``txt`` repliées dans ``largeur`` ; un mot plus large que la colonne est relevé (il
        déborderait sur sa voisine)."""
        lignes = d.wrap(txt, police, taille, largeur) or [""]
        for ln in lignes:
            if d.w(ln, police, taille) > largeur + 0.5:
                self.warnings.append(f"{ou} : « {ln} » dépasse sa colonne de {d.w(ln, police, taille) - largeur:.0f} pt")
        return lignes

    def _titre_section(self, d, fr, txt, dessiner=True):
        S = self.S
        fr.down(S_SECTION + 6)
        if dessiner:
            d.t(fr.x, fr.y, txt.upper(), S.f_v, S_SECTION, S.acc, track=1.2)
        fr.down(3)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def _titre_numerote(self, d, fr, num, txt, dessiner=True):
        S = self.S
        fr.down(S_TITRE + 5)
        if dessiner:
            d.t(fr.x, fr.y, str(num), S.f_h, S_TITRE, S.acc)
            d.t(fr.x + 19, fr.y, txt, S.f_h, S_TITRE, S.acc)
        fr.down(3.5)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.6)

    def _texte(self, d, fr, txt, police, taille, couleur, dessiner=True, lead=None, retrait=0, ou="texte"):
        lead = lead or taille * 1.33
        for ln in self._replier(d, txt, police, taille, fr.w - retrait, ou) if dessiner else d.wrap(
                txt, police, taille, fr.w - retrait) or [""]:
            fr.down(lead)
            if dessiner:
                d.t(fr.x + retrait, fr.y, ln, police, taille, couleur)

    def _tableau(self, d, fr, tab, dessiner=True):
        S = self.S
        n = len(tab.entetes)
        larg = tab.largeurs or ([0.34] + [(0.66 / (n - 1))] * (n - 1) if n > 1 else [1.0])
        ws = [fr.w * f for f in larg]
        xs = [fr.x + sum(ws[:i]) for i in range(n)]
        fr.down(LEAD_TAB)
        if dessiner:
            for i, (ent, x, w) in enumerate(zip(tab.entetes, xs, ws)):
                dr = i in tab.droite
                d.t(x + (w - 3 if dr else 0), fr.y, ent, BOLD, S_TAB - 0.6, S.mut, "right" if dr else "left")
        fr.down(2.6)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.45)
        for k, cells in enumerate(tab.lignes):
            rendus = [(self._replier(d, str(c), S.f_b, S_TAB, w - 5, "tableau") if dessiner
                       else d.wrap(str(c), S.f_b, S_TAB, w - 5)) or [""] for c, w in zip(cells, ws)]
            h = max(len(r) for r in rendus) * LEAD_TAB
            fr.down(LEAD_TAB)
            if dessiner:
                for i, (r, x, w) in enumerate(zip(rendus, xs, ws)):
                    dr = i in tab.droite
                    etat = tab.etat[k] if (tab.etat and i == n - 1) else None
                    for j, ln in enumerate(r):
                        if etat is not None:
                            d.t(x + w - 3, fr.y - j * LEAD_TAB, ln, BOLD, S_TAB, S.ok if etat else S.ko, "right")
                        else:
                            d.t(x + (w - 3 if dr else 0), fr.y - j * LEAD_TAB, ln, S.f_b, S_TAB, S.ink,
                                "right" if dr else "left")
            fr.down(h - LEAD_TAB + 2.2)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        fr.down(2)

    def _limites(self, d, fr, lim, dessiner=True):
        """« Limite | calcul | valeur » : une ligne par pièce (en gras), puis ses usages, en retrait."""
        S = self.S
        x_c = fr.x + fr.w * 0.42                     # la colonne « calcul »
        w_v = 34                                     # la colonne des valeurs (alignées à droite)
        fr.down(LEAD_TAB)
        if dessiner:
            d.t(fr.x, fr.y, "Limite", BOLD, S_TAB - 0.6, S.mut)
            d.t(x_c, fr.y, "calcul", BOLD, S_TAB - 0.6, S.mut)
            if lim.unite:
                d.t(fr.x1 - 3, fr.y, lim.unite, BOLD, S_TAB - 0.6, S.mut, "right")
        fr.down(2.6)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.45)
        for piece, usages in lim.pieces:
            for k, ln in enumerate(self._replier(d, piece, BOLD, S_TAB, fr.w - 3, "limites")):
                fr.down(LEAD_TAB if k else LEAD_TAB + 1.2)
                if dessiner:
                    d.t(fr.x, fr.y, ln, BOLD, S_TAB, S.ink)
            for usage, calcul, valeur in usages:
                g = self._replier(d, usage, S.f_b, S_TAB, x_c - fr.x - 14, "limites")
                c = self._replier(d, calcul, S.f_b, S_TAB, fr.x1 - w_v - 6 - x_c, "limites")
                n = max(len(g), len(c))
                fr.down(LEAD_TAB)
                if dessiner:
                    for j, ln in enumerate(g):
                        d.t(fr.x + 8, fr.y - j * LEAD_TAB, ln, S.f_b, S_TAB, S.ink)
                    for j, ln in enumerate(c):
                        d.t(x_c, fr.y - j * LEAD_TAB, ln, S.f_b, S_TAB, S.ink)
                    d.t(fr.x1 - 3, fr.y - (n - 1) * LEAD_TAB, valeur, BOLD, S_TAB, S.ink, "right")
                fr.down((n - 1) * LEAD_TAB)
            fr.down(2.4)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        fr.down(2)

    def _ligne(self, d, fr, L, dessiner=True, retrait=0.0):
        """Une ligne de calcul aux quatre colonnes alignées : la colonne du milieu commence à ``X_MILIEU`` de la
        largeur, le résultat est aligné à droite contre la colonne des unités ; une gauche ou un milieu longs passent à
        la ligne dans LEUR colonne ; le résultat se pose sur la dernière ligne."""
        S = self.S
        x0 = fr.x + retrait
        w = fr.w - retrait
        if L.note:
            fr2 = Frame(x0 + 8, fr.y, w - 8, fr.bottom)
            self._texte(d, fr2, L.gauche, S.f_b, S_REF + 0.4, S.mut, dessiner, lead=LEAD - 1.4, ou="note")
            fr.down(fr.y - fr2.y)
            return
        f_g = BOLD if L.gras else S.f_b
        if L.pleine:
            fr2 = Frame(x0, fr.y, w, fr.bottom)
            self._texte(d, fr2, L.gauche, f_g, S_CORPS, S.ink, dessiner, lead=LEAD, ou="ligne")
            fr.down(fr.y - fr2.y)
            if dessiner:
                self.lignes_imprimees.append((self._cle, L))
            return
        x_m = x0 + w * X_MILIEU
        x_r = x0 + w - (W_UNITE if L.unite or L.resultat else 0)       # le bord droit des résultats
        w_r = d.w(L.resultat, BOLD, S_CORPS) if L.resultat else 0.0
        fin_m = x_r - (w_r + 8 if L.resultat else 0)
        if L.milieu:
            g = self._replier(d, L.gauche, f_g, S_CORPS, x_m - x0 - 6, "formule") if L.gauche else [""]
            m = self._replier(d, L.milieu, BOLD if L.gras else S.f_b, S_CORPS, fin_m - x_m, "valeurs remplacées")
        else:
            g = self._replier(d, L.gauche, f_g, S_CORPS, fin_m - x0 - 4, "formule") if L.gauche else [""]
            m = []
        n = max(len(g), len(m), 1)
        fr.down(LEAD)
        if dessiner:
            for i, ln in enumerate(g):
                d.t(x0, fr.y - i * LEAD, ln, f_g, S_CORPS, S.ink)
            for i, ln in enumerate(m):
                d.t(x_m, fr.y - i * LEAD, ln, BOLD if L.gras else S.f_b, S_CORPS, S.ink)
            if L.resultat:
                d.t(x_r - 2, fr.y - (n - 1) * LEAD, L.resultat, BOLD, S_CORPS, S.ink, "right")
            if L.unite:
                d.t(x_r + 2, fr.y - (n - 1) * LEAD, L.unite, S.f_b, S_CORPS, S.ink)
            self.lignes_imprimees.append((self._cle, L))
        fr.down((n - 1) * LEAD)

    def _fin_sans_taux(self, d, fr, F, dessiner=True):
        """« quoi      sollicitant : FEd = 66,7 kN      résistant : FRd = 188,2 kN » — le résistant passe dessous
        quand les trois ne tiennent pas sur une ligne."""
        S = self.S
        x_m = fr.x + fr.w * X_MILIEU
        g = self._replier(d, F.quoi, BOLD, S_CORPS, x_m - fr.x - 6, "dernière ligne")
        sol, res = "sollicitant : " + F.sollicitant, "résistant : " + F.resistant
        w_s, w_r = d.w(sol, BOLD, S_CORPS), d.w(res, BOLD, S_CORPS)
        une = x_m + w_s + 12 <= fr.x1 - w_r
        if not une and (w_s > fr.x1 - x_m or w_r > fr.x1 - x_m):
            self.warnings.append(f"dernière ligne : « {sol} » / « {res} » dépasse sa colonne")
        fr.down(LEAD)
        if dessiner:
            for i, ln in enumerate(g):
                d.t(fr.x, fr.y - i * LEAD, ln, BOLD, S_CORPS, S.ink)
            d.t(x_m, fr.y, sol, BOLD, S_CORPS, S.ink)
            d.t(fr.x1, fr.y - (0 if une else LEAD), res, BOLD, S_CORPS, S.ink, "right")
            self.lignes_imprimees.append((self._cle, F))
        fr.down((max(len(g), 1 if une else 2) - 1) * LEAD)

    def _sens(self, d, fr, T, dessiner=True):
        """Le tableau des deux directions : une colonne « sens », puis les lignes de chaque direction aux mêmes
        colonnes que le reste du bloc ; un filet entre les directions."""
        S = self.S
        fr.down(LEAD_TAB - 1)
        if dessiner:
            d.t(fr.x, fr.y, "Sens", BOLD, S_TAB - 0.6, S.mut)
            d.t(fr.x + G_SENS, fr.y, "formule", BOLD, S_TAB - 0.6, S.mut)
            d.t(fr.x + G_SENS + (fr.w - G_SENS) * X_MILIEU, fr.y, "valeurs remplacées", BOLD, S_TAB - 0.6, S.mut)
            d.t(fr.x1 - W_UNITE - 2, fr.y, "résultat", BOLD, S_TAB - 0.6, S.mut, "right")
        fr.down(2.4)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.45)
        for i, titre in enumerate(T.titres):
            y_titre = fr.y - LEAD
            for _sym, cases in T.lignes:
                self._ligne(d, fr, cases[i], dessiner, retrait=G_SENS)
            if dessiner:
                d.t(fr.x, y_titre, titre, BOLD, S_TAB, S.acc)
            fr.down(2.6)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.08), 0.4)
        fr.down(1.5)

    # ------------------------------------------------------------ un bloc
    def _bloc(self, d, fr, b, dessiner=True):
        """Dessine (ou mesure, ``dessiner=False``) le bloc ``b`` dans la colonne ``fr`` ; rend sa hauteur."""
        S = self.S
        y0 = fr.y
        self._cle = b.cle
        col = S.ok if b.ok else S.ko
        vtxt = verdict(b.ok)
        w_v = d.w(vtxt, BOLD, S_TITRE)
        w_t = d.w(b.taux, BOLD, S_TITRE) + 12 if b.taux else 0
        w_g = d.w("dimensionnant", S.f_b, S_REF) + 10 if b.gouverne else 0
        x_titre = fr.x + 19
        place = fr.x1 - w_v - w_t - w_g - 10 - x_titre
        titres = self._replier(d, b.titre, S.f_h, S_TITRE, place, "titre")
        w_ti = d.w(titres[-1], S.f_h, S_TITRE)
        ref_meme_ligne = d.w(b.ref, S.f_b, S_REF) <= place - w_ti - 8
        fr.down(S_TITRE + 5)
        if dessiner:
            d.t(fr.x, fr.y, str(b.numero), S.f_h, S_TITRE, S.acc)
            for i, ln in enumerate(titres):
                d.t(x_titre, fr.y - i * (S_TITRE + 2), ln, S.f_h, S_TITRE, S.acc)
            if ref_meme_ligne:
                d.t(x_titre + w_ti + 7, fr.y - (len(titres) - 1) * (S_TITRE + 2) + 0.6, b.ref, S.f_b, S_REF, S.mut)
            d.t(fr.x1, fr.y, vtxt, BOLD, S_TITRE, col, "right")
            if b.taux:
                d.t(fr.x1 - w_v - 12, fr.y, b.taux, BOLD, S_TITRE, col, "right")
            if b.gouverne:
                d.t(fr.x1 - w_v - w_t - 8, fr.y + 0.6, "dimensionnant", S.f_b, S_REF, S.acc, "right")
        fr.down((len(titres) - 1) * (S_TITRE + 2))
        if not ref_meme_ligne:
            for ln in self._replier(d, b.ref, S.f_b, S_REF, fr.x1 - x_titre, "référence"):
                fr.down(S_REF + 2.5)
                if dessiner:
                    d.t(x_titre, fr.y, ln, S.f_b, S_REF, S.mut)
        fr.down(3.0)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.acc, "#FFFFFF", 0.35), 0.6)
        fr.down(1.2)
        if b.ou:
            self._texte(d, fr, b.ou, S.f_b, S_CORPS - 0.3, S.mut, dessiner, lead=LEAD - 0.6, ou="où / quoi")
        for x in b.lignes:
            if isinstance(x, Sens):
                self._sens(d, fr, x, dessiner)
            else:
                self._ligne(d, fr, x, dessiner)
        if b.fin is not None:
            fr.down(1.5)
            if dessiner:
                d.line(fr.x, fr.y - 1.6, fr.x1, fr.y - 1.6, mix(S.rule, S.ink, 0.10), 0.4)
            fr.down(1.5)
            if isinstance(b.fin, FinSansTaux):
                self._fin_sans_taux(d, fr, b.fin, dessiner)
            else:
                self._ligne(d, fr, b.fin, dessiner)
        fr.down(ESPACE_BLOC)
        self._cle = None
        return y0 - fr.y

    def _hauteur(self, d, fr, quoi):
        essai = Frame(fr.x, fr.y, fr.w, -10000)
        muet = _Muet(d)
        avant = len(self.warnings)
        if quoi[0] == "groupe":
            h = self._groupe(muet, essai, quoi[1], dessiner=False)
        elif quoi[0] == "bloc":
            h = self._bloc(muet, essai, quoi[1], dessiner=False)
        else:
            h = self._recap(muet, essai, dessiner=False)
        del self.warnings[avant:]                        # (une mesure ne relève rien : le dessin relèvera)
        return h

    def _groupe(self, d, fr, titre, dessiner=True):
        S = self.S
        y0 = fr.y
        fr.down(S_GROUPE + 7)
        if dessiner:
            d.t(fr.x + fr.w / 2, fr.y, titre.upper(), S.f_v, S_GROUPE, S.acc, "center", track=1.3)
        fr.down(4)
        return y0 - fr.y

    # ------------------------------------------------------------ le récapitulatif
    def _recap(self, d, fr, dessiner=True):
        S = self.S
        y0 = fr.y
        self._titre_numerote(d, fr, self._num_recap, "Récapitulatif", dessiner)
        self._tableau(d, fr, self.P.recap, dessiner)
        # les lignes de fin (pinces, géométrie, taux maximal et dimensionnant) : le verdict à droite
        larg = self.P.recap.largeurs or [0.07]
        x_v = fr.x + fr.w * larg[0]
        for txt, ok in self.P.recap_fin:
            vt = "" if ok is None else verdict(ok)
            ls = d.wrap(txt, BOLD, S_TAB, fr.x1 - x_v - d.w(vt, BOLD, S_TAB) - 10)
            for j, ln in enumerate(ls):
                fr.down(LEAD_TAB)
                if dessiner:
                    d.t(x_v, fr.y, ln, BOLD, S_TAB, S.ink)
                    if vt and j == 0:
                        d.t(fr.x1 - 3, fr.y, vt, BOLD, S_TAB, S.ok if ok else S.ko, "right")
            fr.down(2.2)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        fr.down(ESPACE_BLOC)
        return y0 - fr.y

    # ------------------------------------------------------------ la colonne grise
    def _colonne_grise(self, d, x, top, w):
        S, P = self.S, self.P
        d.box(x, BAS, w, top - BAS, fill=S.panel)
        fr = Frame(x + PAD, top - 2, w - 2 * PAD, BAS + 4)
        self._titre_numerote(d, fr, 1, "Limites")
        self._limites(d, fr, P.limites)
        # les dessins prennent la place que laissent pinces et hypothèses (mesurées d'abord)
        essai = Frame(fr.x, 0, fr.w, -10000)
        muet = _Muet(d)
        if P.pinces:
            self._titre_section(muet, essai, "x", dessiner=False)
            self._tableau(muet, essai, P.pinces, dessiner=False)
        if P.hypotheses:
            self._titre_section(muet, essai, "x", dessiner=False)
            for h in P.hypotheses:
                self._texte(muet, essai, h, S.f_b, 6.9, S.ink, False, lead=8.9)
        reste = fr.room() - (0 - essai.y) - len(P.dessins) * (S_SECTION + 9) - 4
        dessins, hauteurs = self._vignettes(fr.w, reste)
        for (titre, _f), dessin, h in zip(P.dessins, dessins, hauteurs):
            self._titre_section(d, fr, titre)
            fr.down(h)
            P.peindre(d, dessin, fr.x, fr.y, fr.w, h - 2)
        if P.pinces:
            self._titre_section(d, fr, "Pinces et entraxes — EN 1993-1-8 Tab. 3.3 (mm)")
            self._tableau(d, fr, P.pinces)
        if P.hypotheses:
            self._titre_section(d, fr, "Hypothèses")
            for h in P.hypotheses:
                self._texte(d, fr, h, S.f_b, 6.9, S.ink, lead=8.9, ou="hypothèses")
        if fr.overflow() > 1.0:
            self.warnings.append(f"colonne grise : {fr.overflow():.0f} pt")

    def _vignettes(self, w, reste):
        """Les dessins de la colonne grise et leurs hauteurs : la largeur ``w`` de la colonne, la hauteur ``reste``
        partagée au prorata. Chaque dessin est REFAIT (sa fabrique, ``fs`` : la taille de texte de la scène) jusqu'à
        ce que son plus petit texte s'imprime à T_VIGNETTE au moins — une cote de 3 pt ne se lit pas (relecture
        NA2) ; la taille imprimée de chacun est gardée (``tailles_vignettes``)."""
        fabriques = [f for _t, f in self.P.dessins]
        dessins = [f(0.0) for f in fabriques]
        for _essai in range(12):
            hauteurs = [w * dz.viewbox[3] / dz.viewbox[2] for dz in dessins]
            total = sum(hauteurs)
            k = min(1.0, reste / total) if total > 0 else 0
            hauteurs = [h * k for h in hauteurs]
            tailles = [_plus_petit_texte(dz) * _echelle(dz, w, h - 2) for dz, h in zip(dessins, hauteurs)]
            if all(t >= T_VIGNETTE - 0.02 for t in tailles):
                break
            dessins = [f(dz.fs * T_VIGNETTE * 1.06 / t) if t < T_VIGNETTE - 0.02 else dz
                       for f, dz, t in zip(fabriques, dessins, tailles)]
        else:
            self.warnings.append(f"colonne grise : cotes à {min(tailles):.1f} pt")
        self.tailles_vignettes = tailles
        return dessins, hauteurs

    # ------------------------------------------------------------ pages
    def _bandeau_suite(self, d, suite=" — suite", dessiner=True):
        S, doc = self.S, self.P.doc
        W, H = d.W, d.H
        y = H - M - 4
        if dessiner:
            d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
            d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b,
                8, S.mut, "right")
        y -= 15
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        if dessiner:
            d.t(M, y, self.P.titre + suite, S.f_h, 12.5, S.ink)
            if ident:
                d.t(W - M, y, ident, S.f_b, 8, S.ink, "right")
        y -= 8
        if dessiner:
            d.line(M, y, W - M, y, S.ink, 1.0)
        return y - 6

    def _tient_en_une(self, d, reste, groupe_courant, top, w):
        """Ce qui reste du flux (``reste``) tient-il dans UNE colonne de largeur ``w`` dont le bas est relevé à
        ``bas_partage`` ? (le titre « (suite) » du groupe interrompu compris)"""
        if self.bas_partage is None:
            return False
        fr = Frame(M + PAD, top - 3, w - 2 * PAD, self.bas_partage + 4)
        h = 0.0
        if reste and reste[0][0] == "bloc" and groupe_courant:
            h += self._hauteur(d, fr, ("groupe", groupe_courant + " (suite)"))
        for quoi in reste:
            h += self._hauteur(d, fr, quoi)
        return h <= fr.room()

    def _pied(self, d):
        """Les références et les notations, une ligne chacune ; une ligne qui ne tiendrait pas est relevée."""
        S = self.S
        for i, txt in enumerate(self.P.pied[:2]):
            lignes = self._replier(d, txt, S.f_b, 6.0, d.W - 2 * M, "pied")
            if len(lignes) > 1:
                self.warnings.append(f"pied : « {txt[:40]}… » tient sur {len(lignes)} lignes")
            d.t(M, 26 - i * 8, lignes[0], S.f_b, 6.0, S.mut)

    def _cadres(self, top, xs, w, bas_dernier=BAS):
        """Les colonnes encadrées ; chaque cadre est tracé quand il reçoit son premier élément (``_tracer``) : une
        page de suite ne montre pas de cadre vide."""
        frames = []
        for i, x in enumerate(xs):
            bas = bas_dernier if i == len(xs) - 1 else BAS
            fr = Frame(x + PAD, top - 3, w - 2 * PAD, bas + 4)
            fr.boite = (x, bas, w, top - bas)
            frames.append(fr)
        return frames

    def _tracer(self, d, fr):
        if getattr(fr, "boite", None):
            x, y, w, h = fr.boite
            d.box(x, y, w, h, stroke=mix(self.S.acc, "#FFFFFF", 0.45), lw=0.8)
            fr.boite = None

    def construire(self, d):
        P = self.P
        W = d.W
        self._num_recap = P.num_recap
        top = P.bandeau(d) - 4
        self._colonne_grise(d, M, top, L_GAUCHE)
        w_c = (W - 2 * M - L_GAUCHE - 2 * GAP) / 2
        xs = [M + L_GAUCHE + GAP, M + L_GAUCHE + GAP + w_c + GAP]
        h_concl = 0.0
        if P.conclusion:
            h_concl = P.conclusion(d, xs[-1], w_c)
        frames = self._cadres(top, xs, w_c, BAS + (h_concl + 6 if h_concl else 0))
        self._pied(d)
        # le flux : groupes, blocs, récapitulatif — un bloc n'est jamais coupé, jamais retiré
        flux = []
        for g in P.groupes:
            flux.append(("groupe", g.titre))
            flux += [("bloc", b, g.titre) for b in g.blocs]
        flux.append(("recap",))
        i, groupe_courant = 0, None
        fr = frames[0]
        k = 0
        while k < len(flux):
            quoi = flux[k]
            h = self._hauteur(d, fr, quoi)
            if quoi[0] == "groupe" and k + 1 < len(flux):
                h += self._hauteur(d, fr, flux[k + 1])      # un titre de groupe reste avec son premier bloc
            if not fr.fits(h) and fr.y < fr.top - 8:
                i += 1
                if i >= len(frames):                         # une page de SUITE : trois colonnes encadrées
                    d.new_page(A3L)
                    self.pages += 1
                    w3 = (W - 2 * M - 2 * GAP) / 3
                    top = self._bandeau_suite(d, dessiner=False) - 4
                    if self._tient_en_une(d, flux[k:], groupe_courant, top, w3):
                        # … ou UNE colonne, et le plan de principe à côté (son cartouche occupe le bas de la page)
                        self._bandeau_suite(d, " — suite et plan de principe")
                        frames = self._cadres(top, [M], w3, self.bas_partage)
                        self.zone_libre = (M + w3 + GAP, top, W - M - (M + w3 + GAP))
                    else:
                        self._bandeau_suite(d)
                        frames = self._cadres(top, [M + j * (w3 + GAP) for j in range(3)], w3)
                        self._pied(d)
                    i = 0
                fr = frames[i]
                if quoi[0] == "bloc" and groupe_courant:
                    self._tracer(d, fr)
                    self._groupe(d, fr, groupe_courant + " (suite)")
                continue
            self._tracer(d, fr)
            if quoi[0] == "groupe":
                groupe_courant = quoi[1]
                self._groupe(d, fr, quoi[1])
            elif quoi[0] == "bloc":
                self._bloc(d, fr, quoi[1])
                self.blocs_imprimes.append(quoi[1].cle)
            else:
                self._recap(d, fr)
            if fr.overflow() > 1.0:
                self.warnings.append(f"cadre {i + 1}, page {self.pages} : {fr.overflow():.0f} pt")
            k += 1
        return self.warnings


def _echelle(dessin, w, h):
    """L'échelle à laquelle ``peindre`` pose ``dessin`` dans un rectangle ``w`` × ``h`` (sa marge comprise)."""
    _vx, _vy, vw, vh = dessin.viewbox
    return min((w - 2 * MARGE_DESSIN) / vw, (h - 2 * MARGE_DESSIN) / vh)


def _plus_petit_texte(dessin):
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


class _Muet:
    """Un ``Doc`` qui mesure sans dessiner."""

    def __init__(self, d):
        self._d = d

    def __getattr__(self, nom):
        if nom in ("t", "line", "box"):
            return lambda *a, **k: None
        return getattr(self._d, nom)
