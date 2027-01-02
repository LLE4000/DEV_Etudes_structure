# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la MISE EN PAGE (une responsabilité : ranger et dessiner une ``Page``).

Ce module ne connaît AUCUN module client ni aucun moteur. Il dessine une ``Page`` (``acier/note_a3/page.py``) sur un
``ndc_pdf.kit.Doc`` dont la page ouverte est une A3 paysage. Il ne calcule rien et n'écrit aucun nombre : chaque texte
arrive composé ; il le place, le replie dans SA colonne et le dessine.

La page 1 (décisions du propriétaire du 10/12/2026 et du 12/12/2026) :

- en tête, le BANDEAU du client ;
- à GAUCHE, la colonne GRISE est celle du DESSIN : les vues, aussi grandes que la colonne le permet, cotées
  (``acier/note_a3/dessins.py`` : texte imprimé à 7 pt, jamais sous 6), puis les hypothèses s'il reste de la place —
  sinon elles passent dans les colonnes de calcul, juste après les premiers chapitres. On regarde à gauche, on vérifie
  à droite ;
- au milieu et à droite, deux colonnes ENCADRÉES : « 1 Limites » en tête de la deuxième colonne (« fy/γM0 = 355/1,00 »
  | « 355,0 »), puis les pinces et entraxes, puis les vérifications groupées par ÉLÉMENT PHYSIQUE, chacune un CHAPITRE
  numéroté — titre en couleur, référence en petit, à droite le taux (une décimale) puis OK / NON OK (sans les taux :
  OK / NON OK seul) ; une ligne « où / quoi » ; les lignes de calcul en QUATRE colonnes alignées (« symbole =
  formule » | « = valeurs remplacées » | « = résultat » en gras, aligné à droite | unité) ; le petit tableau des deux
  directions ; la dernière ligne nette (« η = Ed/Rd = … = … % » ou, sans les taux, « sollicitant : … · résistant :
  … ») ;
- le RÉCAPITULATIF ferme le calcul, la CONCLUSION du client le suit (sur la dernière page de calcul).

AUCUNE vérification n'est retirée faute de place : un chapitre qui ne tient plus passe à la colonne suivante, puis à
une page de SUITE — SANS colonne grise (décision du 12/12/2026 : « sur la première page il y a toujours le cadre gris,
mais on n'est pas obligé de l'avoir sur les pages 2, 3, 4 »), trois colonnes de calcul encadrées sur toute la largeur,
la numérotation continue. Un chapitre n'est jamais coupé ; le récapitulatif, un tableau, CONTINUE dans la colonne
suivante (« Récapitulatif (suite) ») plutôt que de laisser un blanc. Aucune page de calcul n'est réduite à quelques
lignes (``ranger`` : la mise en page se resserre — les espaces seulement, et depuis le 14/12/2026 juste de ce qu'il
faut — quand cela retire une dernière page presque vide, sinon le récapitulatif passe entier sur la dernière page). La
planche du client a sa propre page (``document.ecrire``). Rien n'est tronqué : un texte trop long se replie dans sa
colonne ; un mot qui ne tiendrait pas dans la sienne est relevé (``warnings``), comme un débordement vertical ou un
texte de dessin sous 6 pt. Chaque texte se replie selon LA règle des coupures du kit (``ndc_pdf.coupures``, par
``Doc.wrap`` : lot DH, étape 3) : ce que des espaces insécables lient (un nombre et son unité ; depuis le 14/12/2026, le
nom d'une combinaison que le client écrit ainsi) ne se coupe pas en fin de ligne, ni une valeur après son « = » ; un
groupe plus large que la ligne entière passe par le repli de secours de la règle plutôt que de sortir de la colonne
(il remplace ``_replier_fin``, qui le faisait pour les seules lignes de fin du récapitulatif).

Ce qui a été imprimé est relevé, pour les tests : ``blocs_imprimes`` (les vérifications), ``chapitres_imprimes``
(numéro, clé, page, colonne — la colonne 0 de la page 1 est la colonne grise), ``lignes_imprimees``,
``limites_imprimees``, ``dessins_poses``, ``colonne_grise``, ``disposition`` (par page : la colonne grise, les cadres
de calcul) et ``conclusion_posee`` (page, colonne).
"""
import dataclasses

from ndc_pdf.kit import Frame, ecart_col, mix
from ndc_pdf import releve_textes as RT
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from acier.note_a3.cartouche import bandeau_suite
from acier.note_a3.dessins import T_MIN, tailler
from acier.note_a3.feuille import A3L, BAS, M, L_GAUCHE, PAD, colonnes_calcul, colonnes_suite, ecriture
from acier.note_a3.page import Figure, FinSansTaux, Limites, Sens, Tableau, TableauCalcul
from acier.note_a3.sans_taux import verdict
from acier.note_a3 import synthese as SY
from acier.note_a3 import tableau_calcul as TC

S_CORPS, LEAD = CHARTE.A3_CORPS, 9.4         # les lignes de calcul (l'interligne des notes du bureau : une page quand c'est possible)
S_TITRE = CHARTE.A3_TITRE                    # le titre d'un chapitre (et son verdict)
S_REF = CHARTE.A3_REFERENCE                  # la référence, les notes
S_GROUPE = CHARTE.A3_GROUPE                  # le titre d'un groupe (élément physique)
S_TAB, LEAD_TAB = CHARTE.A3_TABLEAU, 9.6     # les petits tableaux
S_SECTION = CHARTE.A3_SECTION                # les titres de section de la colonne grise (ÉLÉVATION…)
S_HYP, LEAD_HYP = CHARTE.A3_HYPOTHESES, 8.9  # les hypothèses
X_MILIEU = 0.43              # le début de la colonne « = valeurs remplacées », en fraction de la largeur
W_UNITE = 30                 # la colonne des unités, à droite du résultat
G_SENS = 46                  # la colonne « sens » du tableau des deux directions
ESPACE_BLOC = 6              # entre deux chapitres
BOLD = CHARTE.GRAS
TITRE_HYPOTHESES = "Hypothèses"
TITRE_RECAP = "Récapitulatif"
RECAP_MIN = 3                # un récapitulatif coupé garde au moins trois lignes de chaque côté
INSECABLE = "\u00a0"         # l'espace insécable : ce qu'elle lie ne se coupe pas en fin de ligne (``ndc_pdf.coupures``)
# L'AIR de la mise en page : le facteur des espaces entre chapitres, au-dessus d'un titre, sous son filet, autour du
# titre d'un groupe — jamais la taille du texte, son interligne, ni l'écart d'un texte à son filet. 1 : la mise en page
# ordinaire ; resserrée seulement quand cela retire à la note une dernière page de calcul presque vide (``ranger``,
# règle 2), AIR_SERRE au plus (80 % des espaces retirés). Depuis le 14/12/2026 (la décision 3 du 12/12/2026 exécutée au
# plus près : la mise en page se resserre, les espaces seulement) : le PLUS GRAND air de la suite AIRS qui retire encore
# la page, de AIR − PAS_AIR à AIR_SERRE au dixième (0,9 ; 0,8 ; … ; 0,2) — huit termes, que trois essais départagent
AIR, AIR_SERRE = 1.0, 0.2
PAS_AIR = 0.1
AIRS = tuple(round(AIR - k * PAS_AIR, 1) for k in range(1, round((AIR - AIR_SERRE) / PAS_AIR) + 1))
LEGERE = 0.5                 # une dernière page de calcul « légère » : elle porte moins d'une demi-colonne


def ranger(page, ouvrir, style=None):
    """La note de ``page`` rangée sur ses pages de calcul : ``(d, note)`` — ``ouvrir()`` rend un ``Doc`` neuf dont la
    première page (A3 paysage) est ouverte ; la note y est dessinée, le client y ajoute sa planche.

    Décision du propriétaire du 12/12/2026 (``docs/assemblages/ASSEMBLAGES_MOTEUR.md``, « Lot du 12/12/2026 »,
    décision 3) : aucune page de calcul ne porte que quelques lignes (la fin du récapitulatif et la conclusion seules) ;
    la mise en page se resserre, les espaces seulement, et le texte garde sa taille. Exécutée au plus près depuis le
    14/12/2026 : les espaces ne se resserrent que de ce qu'il faut. La même règle pour toutes les notes :

    1. la mise en page ordinaire (``AIR``) ;
    2. si sa dernière page de calcul est LÉGÈRE (moins d'une demi-colonne) et que la mise en page la plus serrée
       (``AIR_SERRE`` : les espaces seulement) retire cette page à la note, le PLUS GRAND air de la suite ``AIRS``
       (0,9 … 0,2) qui la retire encore (``_resserrer``) ; sinon, la mise en page ordinaire reste ;
    3. si, dans la mise en page retenue, le récapitulatif passerait d'une page à la suivante (la dernière page n'en
       porterait que la fin et la conclusion), il ne se coupe pas : il passe ENTIER sur la dernière page, avec la
       conclusion ;
    4. (``Page.synthese``, 02/01/2027) une note de plusieurs pages met TOUT le détail de ses vérifications à part, sur les pages
       de suite (``NoteA3.a_part``) : la page 1 reste la synthèse, toujours la même — sauf si cela ajoutait une page, même resserré
       (le plus grand air de ``AIRS`` qui n'en ajoute pas). Sa dernière page est légère dès qu'elle porte moins d'une colonne.

    Le coût : une construction (règle 1), deux quand la règle 2 essaie ``AIR_SERRE`` sans retirer la page (comme avant
    le 14/12/2026), cinq quand elle resserre (trois de plus qu'avant), une de plus pour la règle 3, une à six pour la règle 4 (à la
    place de la règle 2) ; les textes ne se replient qu'à la première (``Page.plis``)."""
    d = ouvrir()
    n = NoteA3(page, style)
    n.construire(d)
    legere = n.pages > 1 and n.derniere_page() < (1.0 if page.synthese else LEGERE)
    if page.synthese and n.pages > 1:            # (règle 4)
        pages = _essai(page, ouvrir, style, AIR_SERRE)[1].pages if legere else n.pages
        if pages > 1:
            d_, n_ = _essai(page, ouvrir, style, AIR, True)
            if n_.pages > pages:
                d_, n_ = _resserrer(page, ouvrir, style, d_, n_, pages)
            if n_.pages <= pages:
                return d_, n_
    if legere:
        d, n = _resserrer(page, ouvrir, style, d, n)
    if n.recap_entre_pages():                    # (la règle 3 vaut aussi pour la mise en page resserrée retenue)
        d = ouvrir()
        n = NoteA3(page, style, air=n.air, recap_entier=True)
        n.construire(d)
    return d, n


def _essai(page, ouvrir, style, air, a_part=False):
    """La note de ``page`` construite à ``air``, sur un document neuf : (d, note)."""
    d = ouvrir()
    n = NoteA3(page, style, air=air, a_part=a_part)
    n.construire(d)
    return d, n


def _resserrer(page, ouvrir, style, d, n, au_plus=None):
    """La règle 2 de ``ranger`` (14/12/2026). ``(d, n)`` : la mise en page ordinaire, dont la dernière page de calcul est
    légère. Si même ``AIR_SERRE`` ne retire pas cette page, elle reste telle quelle ; sinon, la mise en page au PLUS
    GRAND air de ``AIRS`` qui donne les pages d'``AIR_SERRE`` (le compte des pages de la règle d'avant le 14/12/2026 ne
    change pas), cherché par DICHOTOMIE : ``AIR_SERRE``, le dernier terme, les donne, ``AIR`` non ; trois essais
    départagent les huit termes. Moins d'air ne donne jamais plus de pages (NA7 : mesuré au centième, de 0,20 à 1,00, sur
    les 152 notes des suites où la règle s'applique) ; si cela arrivait, l'air retenu donnerait toujours ces pages — il
    pourrait seulement ne pas être le plus grand. ``au_plus`` (règle 4) : les pages à ne pas dépasser, à la place de celles
    d'``AIR_SERRE``."""
    retenue = _essai(page, ouvrir, style, AIR_SERRE, n.a_part)
    pages = au_plus or min(retenue[1].pages, n.pages - 1)
    if retenue[1].pages > pages:
        return d, n
    donne, garde = len(AIRS) - 1, -1             # AIRS[donne] donne ces pages ; AIRS[garde] (−1 : AIR) ne les donne pas
    while donne - garde > 1:
        k = (donne + garde) // 2
        x = _essai(page, ouvrir, style, AIRS[k], n.a_part)
        if x[1].pages <= pages:
            donne, retenue = k, x
        else:
            garde = k
    return retenue


class NoteA3:
    """Compose les pages A3 d'une ``Page`` sur un ``ndc_pdf.kit.Doc`` dont la première page est ouverte (A3 paysage).
    Après ``construire`` : ``warnings`` (débordements, mots trop longs pour leur colonne, texte de dessin sous 6 pt :
    vide si tout tient), les relevés de ce qui a été imprimé (voir l'en-tête), ``pages``. ``air`` : le facteur des
    espaces (``AIR`` ; resserrée, un terme de ``AIRS``) ; ``recap_entier`` : le récapitulatif ne passe pas d'une page à
    la suivante (il peut toujours continuer dans la colonne suivante de la même page) — voir ``ranger``."""

    def __init__(self, page, style=None, air=None, recap_entier=False, a_part=False):
        self.P = page
        self.a_part = a_part                           # (``synthese``) le détail des vérifications à part, sur les pages de suite
        self.S = style or Encre()
        self.air = AIR if air is None else air
        self.recap_entier = recap_entier
        self.warnings, self.blocs_imprimes, self.lignes_imprimees = [], [], []
        self.chapitres_imprimes, self.limites_imprimees, self.dessins_poses = [], [], []
        self.tableaux_imprimes, self.figures_posees = [], []          # (NA5) les tableaux de calcul, les dessins posés
        self.colonne_grise = None
        self.conclusion_posee = None                   # (page, colonne) de la conclusion, sous le récapitulatif
        self.hypotheses_en_colonne = False
        self.pages = 1
        # par page de calcul : ``page``, ``grise`` (la colonne grise : page 1 seulement) et ``cadres``, les cadres
        # (``Frame``) de ses colonnes de calcul — leur ``y`` final dit jusqu'où chacun est rempli
        self.disposition = []
        self._cle = None
        self._colonne = 0

    # ------------------------------------------------------------ petits outils
    def _replier(self, d, txt, police, taille, largeur, ou):
        """Les lignes de ``txt`` repliées dans ``largeur`` ; un mot plus large que la colonne est relevé (il
        déborderait sur sa voisine)."""
        cle = (txt, police, taille, largeur)
        if cle not in self.P.plis:
            lignes = d.wrap(txt, police, taille, largeur) or [""]
            self.P.plis[cle] = lignes, [(ln, x - largeur) for ln in lignes for x in (d.w(ln, police, taille),) if x > largeur + 0.5]
        lignes, trop = self.P.plis[cle]
        self.warnings += [f"{ou} : « {ln} » dépasse sa colonne de {x:.0f} pt" for ln, x in trop]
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
        fr.down(S_TITRE + 5 * self.air)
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
        # (après la première colonne : « N° » garde son libellé près de lui ; l'état, sans en-tête, est calé à droite)
        for i in range(2, n):
            if tab.entetes[i] and i not in tab.droite and i - 1 in tab.droite:
                e = ecart_col(lambda e: [len(d.wrap(str(c[i]), S.f_b, S_TAB, ws[i] - e - 5)) for c in tab.lignes if len(c) > i])
                xs[i], ws[i] = xs[i] + e, ws[i] - e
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
                    self.limites_imprimees.append((piece, usage, calcul, valeur))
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
        x_r = self._x_resultats(d, x0, w, L)                             # le bord droit des résultats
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

    def _x_resultats(self, d, x0, w, L):
        """Le bord droit des résultats : la colonne des unités (``W_UNITE``) à sa droite — plus large quand l'unité l'est
        (« kg/(mm·cm) » de la règle du bureau des soudures, « N·mm/mm » des platines) : le résultat se pousse à gauche et
        rien ne sort de la colonne (NA4 4/7 ; avant, ces unités débordaient dans la marge du cadre, la première jusqu'au
        trait). Une unité qui tient laisse la ligne telle quelle, au point près."""
        if not (L.unite or L.resultat):
            return x0 + w
        w_u = d.w(L.unite, self.S.f_b, S_CORPS) if L.unite else 0.0
        return x0 + w - max(W_UNITE, w_u + 2)

    def _fin_sans_taux(self, d, fr, F, dessiner=True):
        """« quoi      sollicitant : FEd = 66,7 kN      résistant : FRd = 188,2 kN » — le résistant passe dessous
        quand les trois ne tiennent pas sur une ligne. D'une interaction (K2.5) : « quoi      Σ ≤ 1 : OK » — la
        comparaison à la place du sollicitant et du résistant, repliée dans sa colonne."""
        S = self.S
        x_m = fr.x + fr.w * X_MILIEU
        g = self._replier(d, F.quoi, BOLD, S_CORPS, x_m - fr.x - 6, "dernière ligne")
        if F.comparaison:
            c = self._replier(d, F.comparaison, BOLD, S_CORPS, fr.x1 - x_m, "dernière ligne")
            fr.down(LEAD)
            if dessiner:
                for i, ln in enumerate(g):
                    d.t(fr.x, fr.y - i * LEAD, ln, BOLD, S_CORPS, S.ink)
                for i, ln in enumerate(c):
                    d.t(x_m, fr.y - i * LEAD, ln, BOLD, S_CORPS, S.ink)
                self.lignes_imprimees.append((self._cle, F))
            fr.down((max(len(g), len(c), 1) - 1) * LEAD)
            return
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

    # ------------------------------------------------------------ un chapitre
    def _bloc(self, d, fr, b, dessiner=True):
        """Dessine (ou mesure, ``dessiner=False``) le chapitre ``b`` dans la colonne ``fr`` ; rend sa hauteur. Un
        chapitre sans verdict (``ok`` None : les limites) n'a rien à droite de son titre."""
        S = self.S
        y0 = fr.y
        self._cle = b.cle
        col = (S.ok if b.ok else S.ko) if b.verdict else S.mut
        vtxt = "" if b.ok is None else verdict(b.ok, b.verdict, b.mot)
        w_v = d.w(vtxt, BOLD, S_TITRE) if vtxt else 0.0
        w_t = d.w(b.taux, BOLD, S_TITRE) + 12 if b.taux else 0
        w_g = d.w("dimensionnant", S.f_b, S_REF) + 10 if b.gouverne else 0
        x_titre = fr.x + 19
        place = fr.x1 - w_v - w_t - w_g - 10 - x_titre
        titres = self._replier(d, b.titre, S.f_h, S_TITRE, place, "titre")
        w_ti = d.w(titres[-1], S.f_h, S_TITRE)
        ref_meme_ligne = d.w(b.ref, S.f_b, S_REF) <= place - w_ti - 8
        fr.down(S_TITRE + 5 * self.air)
        if dessiner:
            d.t(fr.x, fr.y, str(b.numero), S.f_h, S_TITRE, S.acc)
            for i, ln in enumerate(titres):
                d.t(x_titre, fr.y - i * (S_TITRE + 2), ln, S.f_h, S_TITRE, S.acc)
            if b.ref and ref_meme_ligne:
                d.t(x_titre + w_ti + 7, fr.y - (len(titres) - 1) * (S_TITRE + 2) + 0.6, b.ref, S.f_b, S_REF, S.mut)
            if vtxt:
                d.t(fr.x1, fr.y, vtxt, BOLD, S_TITRE, col, "right")
            if b.taux:
                d.t(fr.x1 - w_v - 12, fr.y, b.taux, BOLD, S_TITRE, col, "right")
            if b.gouverne:
                d.t(fr.x1 - w_v - w_t - 8, fr.y + 0.6, "dimensionnant", S.f_b, S_REF, S.acc, "right")
            self.chapitres_imprimes.append((b.numero, b.cle, self.pages, self._colonne))
        fr.down((len(titres) - 1) * (S_TITRE + 2))
        if b.ref and not ref_meme_ligne:
            for ln in self._replier(d, b.ref, S.f_b, S_REF, fr.x1 - x_titre, "référence"):
                fr.down(S_REF + 2.5)
                if dessiner:
                    d.t(x_titre, fr.y, ln, S.f_b, S_REF, S.mut)
        fr.down(3.0)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.acc, "#FFFFFF", 0.35), 0.6)
        fr.down(1.2 * self.air)
        if b.ou:
            self._texte(d, fr, b.ou, S.f_b, S_CORPS - 0.3, S.mut, dessiner, lead=LEAD - 0.6, ou="où / quoi")
        self._corps(d, fr, b, dessiner)
        fr.down(ESPACE_BLOC * self.air)
        self._cle = None
        return y0 - fr.y

    def _corps(self, d, fr, b, dessiner=True):
        """Les lignes de calcul du chapitre ``b``, ses tableaux, ses dessins, puis sa dernière ligne."""
        S = self.S
        for x in b.lignes:
            if isinstance(x, Sens):
                self._sens(d, fr, x, dessiner)
            elif isinstance(x, Limites):
                self._limites(d, fr, x, dessiner)
            elif isinstance(x, Tableau):
                self._tableau(d, fr, x, dessiner)
            elif isinstance(x, TableauCalcul):
                TC.dessiner(self, d, fr, x, dessiner)
            elif isinstance(x, Figure):
                self._figure(d, fr, x, dessiner)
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

    def _figure(self, d, fr, f, dessiner=True):
        """Un dessin dans une colonne de calcul (``page.Figure``) : à la largeur de la colonne, sa hauteur suivant ses
        proportions (``h_max`` au plus), son texte imprimé à 7 pt comme la colonne grise (``dessins.tailler`` ; mesuré une
        fois par largeur) ; un texte sous 6 pt est relevé."""
        cle = round(fr.w, 3)
        if cle not in f.tailles:
            f.tailles[cle] = tailler([f.vue], f.dessinateur, fr.w, f.h_max)
        t = f.tailles[cle]
        h = t.hauteurs[0]
        fr.down(2)
        fr.down(h)
        if dessiner:
            with RT.zone("dessin", d.c, fr.x, fr.y, fr.w, h):        # (le relevé des gardes des notes)
                f.dessinateur.peindre(d, t.dessins[0], fr.x, fr.y, fr.w, h)
            self.figures_posees.append(dict(cle=self._cle, page=self.pages, colonne=self._colonne, x=fr.x, y=fr.y, w=fr.w,
                                            h=h, largeur=t.largeurs[0], texte=t.textes[0], dessin=t.dessins[0]))
            if t.textes[0] < T_MIN - 0.02:
                self.warnings.append(f"dessin « {f.vue.titre} » : texte à {t.textes[0]:.1f} pt")
        fr.down(2)

    def _figure_suite(self, d, fr, f, b, dessiner=True):
        """(NA5 4/4) Le dessin flottant ``f`` du chapitre ``b``, posé après lui (en tête de la colonne suivante) : sa
        légende « <titre de la vue> (§ n) », en petit, puis le dessin ; rend sa hauteur."""
        y0 = fr.y
        self._cle = b.cle
        fr.down(2)
        self._texte(d, fr, f"{f.vue.titre} (§ {b.numero})", self.S.f_b, S_REF + 0.4, self.S.mut, dessiner, lead=LEAD - 1.4,
                    ou="légende")
        self._figure(d, fr, f, dessiner)
        fr.down(ESPACE_BLOC * self.air)
        self._cle = None
        return y0 - fr.y

    def _hypotheses(self, d, fr, dessiner=True):
        """Les hypothèses : un titre de section, puis chacune, en petit."""
        y0 = fr.y
        self._titre_section(d, fr, TITRE_HYPOTHESES, dessiner)
        for h in self.P.hypotheses:
            self._texte(d, fr, h, self.S.f_b, S_HYP, self.S.ink, dessiner, lead=LEAD_HYP, ou="hypothèses")
        return y0 - fr.y

    def _hauteur(self, d, fr, quoi):
        essai = Frame(fr.x, fr.y, fr.w, -10000)
        muet = _Muet(d)
        avant = len(self.warnings)
        if quoi[0] == "groupe":
            h = self._groupe(muet, essai, quoi[1], dessiner=False)
        elif quoi[0] == "bloc":
            h = self._bloc(muet, essai, quoi[1], dessiner=False)
        elif quoi[0] == "hypotheses":
            h = self._hypotheses(muet, essai, dessiner=False) + ESPACE_BLOC * self.air
        elif quoi[0] == "figure":
            h = self._figure_suite(muet, essai, quoi[1], quoi[3], dessiner=False)
        elif quoi[0] == "verifications":
            h = SY.verifications(self, muet, essai, *quoi[1:], dessiner=False)
        elif quoi[0] == "gouvernante":
            h = SY.gouvernante(self, muet, essai, *quoi[1:], dessiner=False)
        else:
            h = self._recap(muet, essai, False, *quoi[1:])
        del self.warnings[avant:]                        # (une mesure ne relève rien : le dessin relèvera)
        return h

    def _groupe(self, d, fr, titre, dessiner=True):
        S = self.S
        y0 = fr.y
        fr.down(S_GROUPE + 7 * self.air)
        if dessiner:
            d.t(fr.x + fr.w / 2, fr.y, titre.upper(), S.f_v, S_GROUPE, S.acc, "center", track=1.3)
        fr.down(4 * self.air)
        return y0 - fr.y

    # ------------------------------------------------------------ le récapitulatif et la conclusion
    def _recap(self, d, fr, dessiner=True, a=0, b=None):
        """Le récapitulatif, ses lignes ``a`` à ``b`` (toutes par défaut) : il CONTINUE dans la colonne suivante
        (« Récapitulatif (suite) ») plutôt que de laisser un blanc. Sa dernière partie porte les lignes de fin et la
        CONCLUSION : la note finit par son verdict, sur sa dernière page."""
        S, tab = self.S, self.P.recap
        n = len(tab.lignes)
        b = n if b is None else b
        y0 = fr.y
        if n or self.P.recap_fin:                # (01/01/2027) rien de vérifié (un calcul refusé) : la conclusion, sans tableau vide
            self._titre_numerote(d, fr, self._num_recap, TITRE_RECAP + (" (suite)" if a else ""), dessiner)
            if dessiner and not a:
                self.chapitres_imprimes.append((self._num_recap, "recapitulatif", self.pages, self._colonne))
        if n:
            self._tableau(d, fr, Tableau(tab.entetes, tab.lignes[a:b], tab.droite, tab.largeurs,
                                         tab.etat[a:b] if tab.etat else None), dessiner)
        if b < n:
            fr.down(ESPACE_BLOC * self.air)
            return y0 - fr.y
        # les lignes de fin (pinces, géométrie) : le verdict à droite ; un chapitre numéroté (les pinces) porte son
        # numéro dans la colonne des numéros
        larg = tab.largeurs or [0.07]
        x_v = fr.x + fr.w * larg[0]
        for fin in self.P.recap_fin:
            txt, ok = fin[0], fin[1]
            num = str(fin[2]) if len(fin) > 2 and fin[2] else ""
            vt = "" if ok is None else verdict(ok)
            ls = d.wrap(txt, BOLD, S_TAB, fr.x1 - x_v - d.w(vt, BOLD, S_TAB) - 10)
            for j, ln in enumerate(ls):
                fr.down(LEAD_TAB)
                if dessiner:
                    d.t(x_v, fr.y, ln, BOLD, S_TAB, S.ink)
                    if j == 0 and num:
                        d.t(x_v - 3, fr.y, num, S.f_b, S_TAB, S.ink, "right")
                    if vt and j == 0:
                        d.t(fr.x1 - 3, fr.y, vt, BOLD, S_TAB, S.ok if ok else S.ko, "right")
            fr.down(2.2)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        if self.P.conclusion:
            fr.down(ESPACE_BLOC * self.air)
            x, w = fr.x, fr.w
            h = self.P.conclusion(_Muet(d), x, w)
            fr.down(h)
            if dessiner:
                # la conclusion du client se dessine au bas de la page (``BAS``) : le kit la pose sous le récapitulatif
                self.P.conclusion(_Decale(d, fr.y - BAS), x, w)
                self.conclusion_posee = (self.pages, self._colonne)
        fr.down(ESPACE_BLOC * self.air)
        return y0 - fr.y

    def _coupe(self, d, fr, nom, a):
        """Le dernier ``b`` tel que les lignes ``a`` à ``b`` du récapitulatif (ou du tableau des vérifications : ``nom``) tiennent
        dans ce qui reste de la colonne ``fr`` (au moins ``RECAP_MIN`` lignes, et au moins autant après) — None : il passe entier à
        la colonne suivante."""
        n = len(self.P.recap.lignes)
        for b in range(n - RECAP_MIN, a + RECAP_MIN - 1, -1):
            if fr.fits(self._hauteur(d, fr, (nom, a, b))):
                return b
        return None

    # ------------------------------------------------------------ la colonne grise : le dessin
    def _colonne_grise(self, d, x, top, w):
        """Les vues, l'une sous l'autre, aussi grandes que la colonne le permet ; les hypothèses au bas de la colonne
        s'il reste leur place sous les vues (sinon elles passent dans les colonnes de calcul)."""
        S, P = self.S, self.P
        d.box(x, BAS, w, top - BAS, fill=S.panel)
        self.colonne_grise = (x, BAS, w, top - BAS)
        fr = Frame(x + PAD, top - 2, w - 2 * PAD, BAS + 4)
        h_hyp = self._hauteur_hypotheses(d, fr) if P.hypotheses else 0.0
        h_titres = len(P.vues) * (S_SECTION + 9)
        if P.donnees:                                    # (02/01/2027) le tableau des données, sous le dessin
            h_titres += SY.donnees(self, _Muet(d), Frame(fr.x, 0, fr.w, -10000), dessiner=False)
        h_vues = fr.room() - h_titres
        t = tailler(P.vues, P.dessinateur, fr.w, h_vues)
        self.hypotheses_en_colonne = bool(P.hypotheses) and h_vues - sum(t.hauteurs) >= h_hyp
        for v, dz, h, txt, lw in zip(P.vues, t.dessins, t.hauteurs, t.textes, t.largeurs):
            self._titre_section(d, fr, v.titre)
            fr.down(h)
            with RT.zone("dessin", d.c, fr.x, fr.y, fr.w, h):        # (le relevé des gardes des notes)
                P.dessinateur.peindre(d, dz, fr.x, fr.y, fr.w, h)
            self.dessins_poses.append(dict(titre=v.titre, x=fr.x, y=fr.y, w=fr.w, h=h, largeur=lw,
                                           hauteur=h - 2 * P.dessinateur.marge, texte=txt))
            if txt < T_MIN - 0.02:
                self.warnings.append(f"colonne grise : « {v.titre} », texte du dessin à {txt:.1f} pt")
        if P.donnees:
            SY.donnees(self, d, fr)
        if self.hypotheses_en_colonne:
            fr.y = BAS + 4 + h_hyp                       # au bas de la colonne
            self._hypotheses(d, fr)
        if fr.overflow() > 1.0:
            self.warnings.append(f"colonne grise : {fr.overflow():.0f} pt")

    def _hauteur_hypotheses(self, d, fr):
        essai = Frame(fr.x, 0, fr.w, -10000)
        return self._hypotheses(_Muet(d), essai, dessiner=False)

    def _conclure(self, d, fr):
        """(``Page.synthese``) La conclusion du client, sous son titre, au bas de la colonne ``fr`` — la dernière de la page 1 : sa place
        est prise avant que la colonne se remplisse."""
        self._tracer(d, fr)
        h = self.P.conclusion(_Muet(d), fr.x, fr.w)
        self.P.conclusion(_Decale(d, fr.bottom - BAS), fr.x, fr.w)
        fr.bottom += h + S_SECTION + 13
        self._titre_section(d, Frame(fr.x, fr.bottom, fr.w, BAS), SY.TITRE_CONCLUSION)
        self.conclusion_posee = (self.pages, self._colonne)

    # ------------------------------------------------------------ pages
    def _pied(self, d):
        """Les références et les notations, une ligne chacune ; une ligne qui ne tiendrait pas est relevée."""
        S = self.S
        for i, txt in enumerate(self.P.pied[:2]):
            lignes = self._replier(d, txt, S.f_b, 6.0, d.W - 2 * M, "pied")
            if len(lignes) > 1:
                self.warnings.append(f"pied : « {txt[:40]}… » tient sur {len(lignes)} lignes")
            d.t(M, 26 - i * 8, lignes[0], S.f_b, 6.0, S.mut)

    def _cadres(self, top, xs, w):
        """Les colonnes encadrées ; chaque cadre est tracé quand il reçoit son premier élément (``_tracer``) : une
        page de suite ne montre pas de cadre vide. La page est relevée dans ``disposition``."""
        frames = []
        for x in xs:
            fr = Frame(x + PAD, top - 3, w - 2 * PAD, BAS + 4)
            fr.boite = (x, BAS, w, top - BAS)
            frames.append(fr)
        self.disposition.append(dict(page=self.pages, grise=self.pages == 1 and self.colonne_grise is not None,
                                     cadres=frames))
        return frames

    def _tracer(self, d, fr):
        if getattr(fr, "boite", None):
            x, y, w, h = fr.boite
            d.box(x, y, w, h, stroke=mix(self.S.acc, "#FFFFFF", 0.45), lw=0.8)
            fr.boite = None

    def derniere_page(self):
        """Ce que porte la dernière page de calcul, en colonnes (la hauteur remplie de ses cadres, rapportée à celle
        d'un cadre) — après ``construire``."""
        cadres = self.disposition[-1]["cadres"]
        return sum(fr.top - fr.y for fr in cadres) / (cadres[0].top - BAS - 4)

    def recap_entre_pages(self):
        """Le récapitulatif commence-t-il avant la dernière page de calcul ? (alors celle-ci n'en porte que la fin et
        la conclusion) — après ``construire``."""
        return any(c[1] == "recapitulatif" and c[2] < self.pages for c in self.chapitres_imprimes)

    def construire(self, d):
        d = ecriture(d)                  # (13/12/2026) chaque texte de la note avec les unités de l'A3 (« kNm »)
        P = self.P
        W = d.W
        self._num_recap = P.num_recap
        top = P.bandeau(d) - 4
        self._colonne_grise(d, M, top, L_GAUCHE)
        xs, w_c = colonnes_calcul(W)
        frames = self._cadres(top, xs, w_c)
        self._pied(d)
        # le flux : les premiers chapitres (limites, pinces), les hypothèses que la colonne grise n'a pas gardées,
        # puis les groupes et leurs vérifications, le récapitulatif — un chapitre n'est jamais coupé, jamais retiré
        flux = [("bloc", b, None) for b in P.chapitres]
        if P.hypotheses and not self.hypotheses_en_colonne:
            flux.append(("hypotheses",))
        for g in P.groupes:
            flux.append(("groupe", g.titre))
            flux += [("bloc", b, g.titre) for b in g.blocs]
        flux.append(("recap", 0))
        if P.synthese:                   # (02/01/2027) la première page qui suffit : ``acier/note_a3/synthese.py``
            flux = SY.flux(self)
            self._colonne = len(frames)
            self._conclure(d, frames[-1])
        i = 0
        fr = frames[0]
        self._colonne = 1
        k = 0

        def suivante():
            """La colonne suivante, ou la première d'une page de SUITE : sans colonne grise, trois colonnes de calcul sur toute la
            largeur."""
            nonlocal i, fr, frames
            i += 1
            if i >= len(frames):
                d.new_page(A3L)
                self.pages += 1
                xs3, w3 = colonnes_suite(W)
                frames = self._cadres(bandeau_suite(d, self.S, P.doc, P.titre) - 4, xs3, w3)
                self._pied(d)
                if P.synthese:
                    SY.equilibrer(self, d, frames, flux[k:])
                i = 0
            fr = frames[i]
            self._colonne = i + (1 if self.pages == 1 else 0)

        while k < len(flux):
            quoi = flux[k]
            if quoi[0] in ("colonne", "page"):               # (``synthese.flux``) le détail à part
                k += 1
                if quoi[0] == "page":
                    i = len(frames) - 1
                if quoi[0] == "page" or i == 0 and frames[-1].fits(self._hauteur(d, frames[-1], flux[k])):
                    suivante()
                continue
            h = self._hauteur(d, fr, quoi)
            if quoi[0] == "groupe" and k + 1 < len(flux):
                h += self._hauteur(d, fr, flux[k + 1])      # un titre de groupe reste avec son premier chapitre
            seul = _sans_dessin(quoi[1]) if quoi[0] == "bloc" and not fr.fits(h) and fr.y < fr.top - 8 else None
            if seul is not None and fr.fits(self._hauteur(d, fr, ("bloc", seul, quoi[2]))):
                # (NA5 4/4) le chapitre tient sans son dessin « flottant » : posé ici, le dessin le suit (page.Figure)
                fig = next(x for x in quoi[1].lignes if isinstance(x, Figure) and x.flottante)
                flux[k:k + 1] = [("bloc", seul, quoi[2]), ("figure", fig, quoi[2], quoi[1])]
                continue
            if not fr.fits(h) and (fr.y < fr.top - 8 or quoi[0] == "verifications"):
                if quoi[0] == "verifications":               # (coupé seulement quand aucune colonne ne le porte entier)
                    coupable = not frames[-1].fits(h)
                else:
                    coupable = quoi[0] == "recap" and not (self.recap_entier and i + 1 >= len(frames))
                b = self._coupe(d, fr, *quoi) if coupable else None
                if b is not None:                            # le tableau continue dans la colonne suivante
                    self._tracer(d, fr)
                    if quoi[0] == "recap":
                        self._recap(d, fr, True, quoi[1], b)
                    else:
                        SY.verifications(self, d, fr, quoi[1], b)
                    flux[k] = (quoi[0], b)
                suivante()
                if quoi[0] in ("bloc", "figure") and quoi[2]:
                    self._tracer(d, fr)
                    self._groupe(d, fr, quoi[2] + " (suite)")
                continue
            self._tracer(d, fr)
            if quoi[0] == "groupe":
                self._groupe(d, fr, quoi[1])
            elif quoi[0] in ("bloc", "gouvernante"):
                if quoi[0] == "bloc":
                    self._bloc(d, fr, quoi[1])
                else:
                    SY.gouvernante(self, d, fr, *quoi[1:])
                if quoi[2] is not None:
                    self.blocs_imprimes += [quoi[1].cle, *quoi[1].avec]
            elif quoi[0] == "verifications":
                SY.verifications(self, d, fr, quoi[1])
            elif quoi[0] == "hypotheses":
                self._hypotheses(d, fr)
                fr.down(ESPACE_BLOC * self.air)
            elif quoi[0] == "figure":
                self._figure_suite(d, fr, quoi[1], quoi[3])
            else:
                self._recap(d, fr, True, quoi[1])
            if fr.overflow() > 1.0:
                self.warnings.append(f"cadre {i + 1}, page {self.pages} : {fr.overflow():.0f} pt")
            k += 1
        return self.warnings


def _sans_dessin(b):
    """(NA5 4/4) Le chapitre ``b`` sans son dessin flottant (``page.Figure.flottante``) ; None s'il n'en a pas."""
    if not any(isinstance(x, Figure) and x.flottante for x in b.lignes):
        return None
    return dataclasses.replace(b, lignes=[x for x in b.lignes if not (isinstance(x, Figure) and x.flottante)])


class _Decale:
    """Un ``Doc`` qui dessine décalé de ``dy`` (la conclusion du client, qui se dessine au bas de la page, posée sous
    le récapitulatif)."""

    def __init__(self, d, dy):
        self._d, self._dy = d, dy

    def t(self, x, y, *a, **k):
        return self._d.t(x, y + self._dy, *a, **k)

    def box(self, x, y, w, h, *a, **k):
        return self._d.box(x, y + self._dy, w, h, *a, **k)

    def line(self, x1, y1, x2, y2, *a, **k):
        return self._d.line(x1, y1 + self._dy, x2, y2 + self._dy, *a, **k)

    def __getattr__(self, nom):
        return getattr(self._d, nom)


class _Muet:
    """Un ``Doc`` qui mesure sans dessiner."""

    def __init__(self, d):
        self._d = d

    def __getattr__(self, nom):
        if nom in ("t", "line", "box"):
            return lambda *a, **k: None
        return getattr(self._d, nom)
