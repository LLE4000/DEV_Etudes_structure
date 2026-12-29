# -*- coding: utf-8 -*-
"""Note de calcul « Garde-corps » (version 3) — DEUX pages A4 paysage, sur le kit ``ndc_pdf`` des
notes de l'application (palette Encre, mêmes marges et mêmes polices que les notes d'assemblage,
de plancher et de soudures), avec les symboles COMPOSÉS (``ndc_pdf.riche`` : q_h, W_el,y, σ_adm en
vraie typographie, dans les hypothèses, les charges, les formules, les tableaux) et peu de prose.

Page 1 · CALCUL, les hypothèses d'abord :
- bandeau : statut, η max, l'élément gouvernant, son critère et son cas de charge, la méthode ;
- colonne 1 : HYPOTHÈSES en lignes « libellé · valeur » (garde-corps, hauteur, sections, acier,
  méthode, limites, fixation), les QUATRE CHARGES — le symbole et la valeur sur la première ligne,
  le nom et l'origine dessous —, la règle des cas, les DESSINS (élévation, coupe A-A, vue en
  plan) peints depuis les mêmes scènes que l'écran ;
- colonnes 2 et 3 : 1 · MONTANT (ou la console au mur), 2 · MAIN COURANTE, 3 · BARREAUX (ou lisses,
  ou panneau), 4 · ANCRAGE (soudure, chevilles ou boulons, platine) — chaque élément porte sa
  pastille η, son cas gouvernant et les autres cas, une ligne de données, puis ses formules
  DÉVELOPPÉES par GROUPE dans l'ordre de lecture (charges → sollicitations → contraintes → flèche
  → taux ; ``formules.py``, testées contre le moteur) avec le résultat calé à droite ; le
  RÉCAPITULATIF (barres de taux) ; la CONCLUSION.

Page 2 · DÉTAILS ET MÉTHODE : la platine en plan et la coupe sur la fixation, le tableau des
MONTANTS (ou des consoles), la section de l'élément principal et la BIBLIOTHÈQUE, la SOUDURE (vue
et formules du module Soudures), les textes de MÉTHODE (``methode.py``) de la méthode choisie,
les références, le cartouche.

``derniers_avertissements`` : débordements de colonne (vide si tout tient) ; la note est
d'abord composée en taille normale, puis en taille réduite si une colonne déborde.

Page 3 · SUITE (09/11/2026) — seulement quand une colonne déborde ENCORE en taille réduite (forme
L ou U avec « Cumuler qh et qv », montant soudé en L ou en U… : 86 des 240 états de la grille de
tests/test_note_garde_corps_grille.py) : les blocs du BAS de la colonne qui déborde passent, un à
un, sur une page de suite (``mise_en_page``), jusqu'à ce que tout tienne ; la colonne d'origine le
dit (« Suite p. 3 : … »). Un bloc reporté est d'abord dessiné, sur un brouillon, au moment où il
l'aurait été, puis redessiné en page 3 avec l'état de sa page d'alors (``Suite``) : sa numérotation
et son contenu ne changent pas. Une note
qui tient dans ses deux pages n'a pas de page 3 et ne change pas d'un caractère (preuve : la grille
figée). Avant, ces notes sortaient tronquées sans un mot (le récapitulatif sous la conclusion, la
bibliothèque sous le cartouche et hors de la page).
"""
import io
import math
import os
import re
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf import data as ndc_data
from ndc_pdf import kit as KIT
from ndc_pdf import mathx as MX
from ndc_pdf import riche as RI
from ndc_pdf import releve_textes as RT
from ndc_pdf.kit import Doc, Frame, chip, hx, mix
from ndc_pdf.mathx import MathStyle
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from acier import ecriture as EC
from acier import etiquettes as ETQ
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import largeur_note, peindre as peindre_scene   # peintre des scènes du kit
from acier.barre.longueurs import metres
from acier.profiles.designation import ecrite         # (lot DH, étape 4, P9 — K4.7) les désignations écrites
from acier.soudures import affichage as AF
from acier.soudures import formules as FOS
from acier.soudures import schemas as SCS

from . import bibliotheque as BI
from . import charges as CH
from . import etat as ET
from . import fixation as FX
from . import formules as FO
from . import geometrie as GE
from . import membres as ME
from . import methode as MT
from . import schemas as SC
from . import types as TY

A4L = landscape(A4)
INTERLIGNE_BANDEAU = 10.0      # (lot DH, étape 3) entre deux lignes de « — gouverne : … » repliées
# (lot DH, étape 5, E2 — reliquat 56) l'interligne des formules, en corps : 1,35 (avant 1,38, partout) ; là où une barre de
# radical toucherait l'indice du dessus, la ligne descend de ce qu'il faut (``riche.descendre``) — les colonnes gardent leur hauteur
INTERLIGNE_FORMULES = 1.35
M, BAS, GAP = 22, 40, 12
LARG = (286, 246)
LARGEURS = LARG + (A4L[0] - 2 * M - sum(LARG) - 2 * GAP,)           # les trois colonnes de la page 1
S_TAB_H = 5.6
LEAD_TAB = 8.8
LAB_W = 58
TITRE = "Garde-corps"
STATUTS = {ET.OK: ("CONFORME", "ok"), ET.ATTENTION: ("CONFORME · ATTENTION", "att"), ET.NOK: ("NON CONFORME", "ko"), ET.REFUS: ("CALCUL IMPOSSIBLE", "mut")}
A_VERIFIER = ("À VÉRIFIER", "att")       # (second audit, 23/12/2026) le moteur nomme ce qui empêche de conclure (``a_verifier``)
VERT_PALE = "#D9ECDF"     # le fond d'une pastille η en dessous du seuil d'attention (code couleur du bureau, 06/11/2026)
MODES = {ME.ELS: "Vérification à l'ELS", ME.EUROCODE: "Eurocode (ELU)"}
MODES_PHRASE = {ME.ELS: "à l'ELS", ME.EUROCODE: "à l'ELU selon l'Eurocode"}       # (le bandeau de la même page dit la méthode entière)
LEGENDE = ("Dessins à l'échelle, cotes en mm · ◉ l'élément gouvernant et son taux · flèches rouges : les charges (⊙ vers soi) · A-A : plan de la coupe · "
           "cordons en ocre à leur taille a·√2, chevilles en gris · chaque montant reçoit la charge de sa longueur tributaire")
VARIANTES = ((1.0, "normale"), (0.92, "serrée"))
FIXATIONS = {"platine": "platine boulonnée", "laterale": "platine latérale en nez de dalle", "soudee": "montant soudé sur un plat existant", "scellee": "montant scellé"}
# Les BLOCS de chaque colonne, (page, rang de la colonne) → méthodes de la page, dans l'ordre de lecture : la
# composition des pages ET l'ordre dans lequel les blocs du bas d'une colonne qui déborde passent en page 3
BLOCS = {(1, 0): ("hypotheses", "table_charges", "dessins"),
         (1, 1): ("element_principal", "main_courante", "recapitulatif"),
         (1, 2): ("remplissage", "ancrage"),
         (2, 0): ("details_fixation", "table_montants", "section_et_bibliotheque"),
         (2, 1): ("soudure", "coupe"),
         (2, 2): ("methode",)}
# le nom d'un bloc dans la mention « Suite p. 3 : … » de sa colonne d'origine
NOMS_BLOCS = {"hypotheses": "hypothèses", "table_charges": "charges", "dessins": "dessins", "element_principal": "élément principal",
              "main_courante": "main courante", "recapitulatif": "récapitulatif", "remplissage": "remplissage", "ancrage": "ancrage",
              "details_fixation": "détail de l'ancrage", "table_montants": "tableau des montants",
              "section_et_bibliotheque": "section et bibliothèque", "soudure": "soudure", "coupe": "coupe A-A", "methode": "méthode et références"}
TITRES_PAGES = {1: "calcul", 2: "détails et méthode"}


class Debord(str):
    """Un débordement de colonne : le texte de toujours (« page 1, colonne 320 : 28 pt ») et la colonne qui déborde,
    ``colonne`` = (page, rang) — ce que ``mise_en_page`` lit pour savoir quel bloc passer en page 3."""

    def __new__(cls, page: int, rang: int, x: float, pt: float):
        s = str.__new__(cls, f"page {page}, colonne {x:.0f} : {pt:.0f} pt")
        s.colonne = (page, rang)
        return s


def _etat_page(page):
    """L'état d'une page (et de la page 1 qu'une page 2 emprunte pour ses briques) : ses attributs, copiés."""
    return [(o, dict(vars(o))) for o in (page, getattr(page, "note1", None)) if o is not None]


def _remettre(etat):
    for o, attrs in etat:
        o.__dict__.clear()
        o.__dict__.update(attrs)


def _colonne(page, d, fr, cle):
    """Les blocs de la colonne ``cle`` posés dans ``fr`` ; ceux que la page de suite prend (les derniers) y partent."""
    suite = page.suite
    reportes = []
    for nom in BLOCS[cle]:
        if suite is not None and suite.prend(cle, nom):
            reportes.append(nom)
        else:
            getattr(page, nom)(d, fr)
    if reportes:
        suite.reporter(d, page, cle, reportes, fr)


# (lot DH, étape 5, E2 — réponse du propriétaire du 19/12/2026 : « textes lisibles à l'impression, placés sans chevauchement »)
# LA TAILLE DES TEXTES DE DESSIN de cette note, imprimée : 6,1 pt (jamais sous 6 : tests/test_textes_dessins.py le mesure sur
# chaque note). Avant, une vue était peinte telle que l'écran l'avait composée, dans la place qui restait : ses textes
# tombaient à 3,0 pt. Le peintre met une vue à l'échelle de sa place, donc la taille de ses textes dépend de cette échelle,
# qui dépend de l'étendue de la vue, donc de ses textes : ``_a_l_echelle`` cherche la taille qui s'imprime à 6,1 pt.
TEXTE_DESSIN = 6.1
# (27/12/2026, réunion de l'étape 5) … et le PLANCHER que la garde mesure (tests/outils_notes/juge_dessins.PLUS_PETIT, lié par
# tests/test_garde_corps_note.py) : une vue dont la place est trop petite pour l'atteindre n'y est pas posée (``Note.dessins``)
TEXTE_MINI = 6.0
PART_PLAN = 0.45               # la part de la hauteur des dessins que la vue en plan prend au plus : l'élévation d'abord
MARGE_VUE = 3.0                # celle du peintre (``rapport.peindre``) autour d'une vue
HAUTEUR_DETAILS = 186.0        # la platine et la coupe sur la fixation, page 2
LARG_SECTION = 98.0            # la section de l'élément principal, à gauche de son tableau
HAUTEUR_COUPE = 215.0          # la coupe A-A, page 2, sous la soudure
HAUTEUR_DESSINS = 150.0        # la place qu'il faut au moins à l'élévation et au plan : sous elle, le bloc passe en page de suite
# (27/12/2026, réunion de l'étape 5) LA BORNE de la recherche d'une taille, en fois la taille de DÉPART (celle qui s'imprimerait à
# 6,1 pt si la vue gardait l'étendue de l'écran) : au-delà, les textes ont pris la place du dessin. Mesuré sur les 240 notes de la
# grille : 2 209 vues lisibles, toutes sous 1,5 fois ; celles qui ne se lisent pas, toutes au-delà de 4.
PLUS_GRAND = 3.0


def _a_l_echelle(composer, w: float, h: float, ecran):
    """(la vue, la hauteur de sa zone, la taille IMPRIMÉE de ses textes) : ``composer(Papier)`` peinte dans ``w`` × ``h`` pt au
    plus, ses textes imprimés à ``TEXTE_DESSIN``. La taille ``t`` cherchée vérifie t × échelle(t) = 6,1 pt : l'échelle tient à
    l'étendue de la vue, donc à ``t`` — ``ecran``, la boîte de la vue de l'écran, dit d'où partir. Les étiquettes se rangent une
    fois l'échelle trouvée ; si leur légende agrandit la vue, la recherche reprend avec elles. Dans une place trop petite, AUCUNE
    taille ne s'imprime à 6,1 pt (l'étendue croît avec les textes) : la taille rendue le dit (« 5,45 », voire « 2,1 »), à celui
    qui pose la vue de lui trouver sa place (``Calcul.lisible``, ``Calcul.besoin``). La taille imprimée y monte, passe par un
    SOMMET et retombe : la recherche s'arrête à ``PLUS_GRAND`` fois la taille de départ et rend ce sommet (27/12/2026 — avant,
    elle courait ses vingt-quatre pas vers une vue toute en texte, « 585 037 × 770 582 » : soixante compositions pour une
    place refusée, des centaines pour un garde-corps de 36 m ; et elle passait à côté d'une taille qui s'y lisait, la vue en
    plan d'un U en fixation latérale)."""
    dispo_w, dispo_h = w - 2 * MARGE_VUE, h - 2 * MARGE_VUE
    depart = TEXTE_DESSIN / min(dispo_w / ecran[2], dispo_h / ecran[3])
    assez = 0.997 * TEXTE_DESSIN

    def essai(t, fini, titre):
        pt = TEXTE_DESSIN / t
        v = composer(SC.Papier(t, pt, largeur_note(pt), fini, titre))
        return v, min(dispo_w / v.viewbox[2], dispo_h / v.viewbox[3])

    def chercher(titre, t):
        # la PLUS PETITE taille qui s'imprime assez grand, donc l'échelle la plus grande : depuis une taille trop petite, par
        # pas qui ne la dépassent pas (l'étendue, donc 6,1 / échelle, croît avec t), puis resserrée entre les deux derniers
        trop_petit, sommet = 0.0, (None, 0.0, 0.0)
        for _ in range(24):
            v, ech = essai(t, False, titre)
            if t * ech >= assez:
                break
            if t * ech > sommet[1] * sommet[2]:
                sommet = (v, t, ech)
            trop_petit, t = t, max(1.05 * t, TEXTE_DESSIN / ech)
            if t > PLUS_GRAND * depart:
                return sommet
        for _ in range(3):
            if t <= 1.015 * trop_petit:
                break
            m = 0.5 * (t + trop_petit) if trop_petit else 0.6 * t
            vm, em = essai(m, False, titre)
            if m * em >= assez:
                v, t, ech = vm, m, em
            else:
                trop_petit = m
        return v, t, ech
    titre = "dessus"
    v, t, ech = chercher(titre, 0.5 * depart)
    if v.viewbox[2] * ech < 0.97 * dispo_w:         # une vue que la hauteur limite : son titre à sa gauche, s'il la grandit
        _v, tg, eg = chercher("gauche", 0.7 * t)
        if eg > 1.02 * ech and (tg * eg >= assez or t * ech < assez):      # (… jamais un sommet contre une taille trouvée)
            titre, t = "gauche", tg
    mieux = (None, 0.0, 0.0)                        # (la vue, son échelle, la taille imprimée de SES textes)
    for _ in range(8):
        v, ech = essai(t, True, titre)
        if t * ech > mieux[2]:
            mieux = (v, ech, t * ech)
        t = max(1.01 * t, TEXTE_DESSIN / ech)
        if mieux[2] >= 0.985 * TEXTE_DESSIN or t > PLUS_GRAND * depart:
            break
    v, ech, imprime = mieux
    return v, v.viewbox[3] * ech + 2 * MARGE_VUE, imprime


def libelle_statut(res: Dict) -> Tuple[str, str]:
    """(la pastille, sa couleur) du verdict : « À VÉRIFIER », jamais « CONFORME » tout court, quand le moteur nomme ce qui empêche de
    conclure (``a_verifier``) ; « NON CONFORME » et « CALCUL IMPOSSIBLE » passent devant."""
    return A_VERIFIER if res["statut"] in (ET.OK, ET.ATTENTION) and res.get("a_verifier") else STATUTS[res["statut"]]


def _element_court(g: Dict) -> str:
    """L'élément qui gouverne, en COURT pour le bandeau (lot DH, étape 4, P9 — reliquat 23, D13 a) : son nom et sa section
    (« Main courante RHS 50×30×3 », « Montant principal M5 RHS 50×30×3 », « Soudure cordon d'angle a = 4 mm »), sans sa
    portée ni ses appuis, que la conclusion de la même page écrit ; une platine, son nom seul (« Platine 150 × 150 × 10 »)."""
    lib = [x for x in g["libelle"].split(" · ") if x]
    if g.get("cle") == "platine" or len(lib) < 2:
        return lib[0] if lib else g["libelle"]
    return f"{lib[0]} {lib[1]}"


def _capitales(txt: str) -> str:
    """Un libellé en capitales, SANS ses lettres grecques (lot DH, étape 4, P9 — K2.6) : une lettre grecque est un SYMBOLE —
    « θ » ne devient pas « Θ » (« SOUDURE — C6, Θ = 270,0° » se lisait comme un autre angle)."""
    return "".join(c if "\u0370" <= c <= "\u03ff" else c.upper() for c in txt)


def _ecrite(nom) -> str:
    """Une désignation de section écrite à la française (« RHS 50×30×3 »), « — » sans section."""
    return ecrite(nom) if nom else "—"


def _fmt(x, nd=1) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "∞"
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def _g(v) -> str:
    """Un COEFFICIENT des tables (k_M, k_V, k_f, k_R), six chiffres significatifs. Une SAISIE (une dimension, une charge,
    un coefficient tapé) s'écrit, elle, telle que tapée par l'écrivain du moteur (``acier.ecriture.saisie``, les milliers à
    l'espace fine : lot DH, étape 4, P9 — K4.4/K5.3b, décision du bureau du 19/12/2026) ; avant, ``_g`` les écrivait toutes,
    à six chiffres significatifs (E = 210000,125 : « 210000 »)."""
    return f"{float(v):g}".replace(".", ",")


def _pct(t) -> str:
    if t is None:
        return "—"
    return f"{t * 100:.0f} %"


def _cas(lbl: Optional[str]) -> str:
    """Un libellé de cas de charge en texte riche (« cas 1 · $q_h$ seule »)."""
    return RI.auto(lbl or "")


def _efforts(txt: str) -> str:
    """« N = 0,00 kN, V = 0,45 kN, M = 0,495 kN·m (…) » avec ses symboles composés."""
    return re.sub(r"\b([NVMP]) = ", r"$\1$ = ", txt)


def _trib(t: float) -> str:
    """Une longueur tributaire (mm) : telle qu'elle se déduit des entraxes saisis ; au millimètre quand la division ne tombe
    pas sur le millième (7 200 / 7 : « 1 029 », pas « 1 028,571 » — une valeur calculée n'a pas les décimales d'une saisie ;
    lot DH, étape 5, S3, 7 bis)."""
    return EC.saisie(t if AF.est_saisie(t) else round(t))


def _sans_parentheses(txt: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", txt).strip()


class Calcul:
    """Tout ce que la note imprime, calculé une fois : moteur, dessins, textes."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, ET.normaliser_cas(cas)
        self.res = ET.verifier(self.cas)
        vues = SC.vues(self.res, SC.options_schemas(lvl=1))
        self.vues = {cle: d for cle, _, d in vues}
        self.titres = {cle: t for cle, t, _ in vues}
        self._finies: Dict = {}
        self.meth = self.res["methode"]
        self.acier = self.res["acier"]
        self.fo = FO.toutes(self.res)
        s = (self.res.get("fixation") or {}).get("soudure")
        self.vues_soudure = SCS.vues(s["res"], SCS.options_schemas(lvl=1)) if s else []

    def candidats(self, role: str, groupe: str) -> List[Dict]:
        """Les sections de la bibliothèque essayées à la place de l'élément principal — une fois par note, quelle que soit la
        mise en page essayée (la même liste était recalculée à chaque essai)."""
        k = ("candidats", role, groupe)
        if k not in self._finies:
            self._finies[k] = ET.candidats(self.cas, role, [groupe], 15.0)
        return self._finies[k]

    def vue(self, cle: str, w: float, h: float):
        """(la vue ``cle`` à l'échelle de sa place, la hauteur de sa zone) — composée une fois par place."""
        k = (cle, round(w, 1), round(h, 1))
        if k not in self._finies:
            fn = {c: f for c, _t, f in SC.VUES}[cle]
            self._finies[k] = _a_l_echelle(lambda papier: fn(self.res, SC.options_schemas(lvl=1), papier), w, h, self.vues[cle].viewbox)
        return self._finies[k][:2]

    def lisible(self, cle: str, w: float, h: float) -> bool:
        """Les textes de la vue ``cle`` s'impriment-ils à leur taille (``TEXTE_MINI`` au moins) dans la place ``w`` × ``h`` ?"""
        self.vue(cle, w, h)
        return self._finies[(cle, round(w, 1), round(h, 1))][2] >= TEXTE_MINI

    def besoin(self, cle: str, w: float, h: float) -> Optional[float]:
        """La hauteur de place où la vue ``cle`` large de ``w`` imprime ses textes à leur taille : ``h`` si elle s'y lit déjà ;
        sinon celle que dit la taille MESURÉE (une vue que sa hauteur limite grandit comme sa place : 5,99 pt dans 68,7 pt,
        donc 6,1 pt dans 70,5), vérifiée — trois compositions au plus, pas une recherche de zéro. None si la taille mesurée n'y
        suffit pas (c'est alors sa largeur qui limite la vue)."""
        for _ in range(3):
            if self.lisible(cle, w, h):
                return h
            mesuree = self._finies[(cle, round(w, 1), round(h, 1))][2]
            h = round((h - 2 * MARGE_VUE) * 1.01 * TEXTE_DESSIN / mesuree + 2 * MARGE_VUE, 1)
        return None

    def vue_soudure(self, w: float, h: float):
        """La vue des cordons (le module Soudures la compose) : la même scène, ses textes à la taille de cette note, rangés."""
        k = ("soudure", round(w, 1), round(h, 1))
        if k not in self._finies:
            dv = self.vues_soudure[0][2]

            def composer(P):
                v = ETQ.serrer(dv, P.largeur, P.t)
                return ETQ.ranger(v, P.largeur, P.pt, efforts=True) if P.fini else v
            self._finies[k] = _a_l_echelle(composer, w, h, dv.viewbox)
        return self._finies[k][:2]

    def systeme(self) -> str:
        return self.cas["geometrie"].get("systeme", "montants")

    def type_libelle(self) -> str:
        return TY.TYPES[TY.type_de(self.cas)]["libelle"]

    def sous_titre(self) -> str:
        lib = self.type_libelle().lower()
        if self.res["geometrie"].get("sans_montant"):
            return lib.replace(" sur montants", "") + " de mur à mur"
        return lib + ("" if self.systeme() == "mur" or " sur " in lib else " sur montants")

    def geometrie_courte(self, tient) -> str:
        """La case « GARDE-CORPS » du cartouche : un libellé COURT, COMPLET, qui tient toujours dans sa case (``tient``) —
        jamais « … » sur un texte que le site compose (décision du 17/12/2026) : la phrase du moteur quand elle tient,
        sinon sa première proposition quand elle tient (les propositions de ``geometrie.phrase`` sont séparées par
        « · »), sinon la forme et la longueur développée, que le moteur nomme (``forme``, ``L_total``). La phrase entière
        est écrite en page 1 (les hypothèses)."""
        geo = self.res["geometrie"]
        phrase = geo["phrase"]
        if tient(phrase):
            return phrase
        premiere = phrase.split(" · ")[0]
        if tient(premiere):
            return premiere
        return f"{GE.FORMES.get(geo.get('forme'), geo.get('forme') or '')} · {metres(geo['L_total'] / 1000.0)} m développés"

    def fleche_adm(self, court: bool = False, methode: bool = False) -> str:
        """La limite de flèche (lot DH, étape 4, P9 — K6.2, décision du bureau du 19/12/2026, Q4 a) : la lettre de la longueur
        de CHAQUE élément et x tel que saisi, écrits par le formateur du site (``api_web/fleche.limite``) — « H/100 (montants),
        L/100 (lisses, barreaux) » ; au mur « e/100 (consoles), L/100 (lisses, barreaux) » ; sans montant « L/100 » ; ``court``
        (le cartouche) : « H/100 · L/100 » ; en mm, la valeur saisie : « 20 mm ». ``methode`` (le texte de méthode) : la limite,
        puis « — ou une valeur en mm » ou « (valeur saisie) ». Avant : « L/100 » pour tous, L valant H pour le montant."""
        from api_web import fleche as FL        # (import différé, comme bois/poutre/note.py : la note écrit par le formateur)
        m = self.meth
        if m.get("fleche_mode", "L/x") != "L/x":   # (la CLÉ du mode, « L/x » ou « mm » : membres.methode_defaut)
            return f"{EC.saisie(float(m.get('fleche_val') or 0))} mm" + (" (valeur saisie)" if methode else "")
        x = float(m.get("fleche_val") or ME.FLECHE_X_DEFAUT)
        suite = " — ou une valeur en mm" if methode else ""
        if self.res["geometrie"].get("sans_montant"):
            return FL.limite(x) + suite
        # (Traitement de l'étape 4, constat « écritures » 1) en latéral, le montant est une console de H + d_h : « (H + d_h)/100 »
        lettre = "($H$ + $d_h$)" if self.res["geometrie"].get("laterale") else "H"
        tete = (FL.limite(x, lettre="e"), "consoles") if self.systeme() == "mur" else (FL.limite(x, lettre=lettre), "montants")
        if court:
            return f"{tete[0]} · {FL.limite(x)}"
        return f"{tete[0]} ({tete[1]}), {FL.limite(x)} (lisses, barreaux)" + suite

    # --- les hypothèses, en lignes « libellé · valeur » (valeur en texte riche)
    def hypotheses(self) -> List[Tuple[str, str]]:
        res, cas, geo = self.res, self.cas, self.res["geometrie"]
        L = [("Garde-corps", f"{self.type_libelle()} · {geo['phrase']}")]
        if self.systeme() == "mur" and not geo.get("sans_montant"):
            c = res.get("console") or {}
            L.append(("Hauteur", f"$H$ = {EC.saisie(geo['H'])} mm{self.h_defaut()} au-dessus du sol · consoles à $e$ = {EC.saisie(c.get('e', 0))} mm du mur"))
            L.append(("Consoles", _ecrite((c.get("section") or {}).get("nom"))))
        elif geo.get("sans_montant"):
            L.append(("Hauteur", f"$H$ = {EC.saisie(geo['H'])} mm{self.h_defaut()} au-dessus de la dalle"))
            L.append(("Montants", "aucun : la main courante porte de mur à mur"))
        elif geo.get("laterale"):
            L.append(("Hauteur", f"$H$ = {EC.saisie(geo['H'])} mm{self.h_defaut()} au-dessus de la dalle · descente $d_h$ = {EC.saisie(geo['d_h'])} mm jusqu'au haut de la platine latérale : "
                                 f"le montant est une console de {EC.saisie(geo['H_post'])} mm"))
            L.append(("Montants", _ecrite((res.get("section_montant") or {}).get("nom"))))
        else:
            L.append(("Hauteur", f"$H$ = {EC.saisie(geo['H'])} mm{self.h_defaut()} au-dessus de la platine"))
            L.append(("Montants", _ecrite((res.get("section_montant") or {}).get("nom"))))
        lc = res.get("lisse") or {}
        li = lc.get("section") or {}
        # la portée et les appuis CALCULÉS (le tronçon qui gouverne ; « continue » à travées inégales est calculée sur deux
        # appuis — audit du 28/11/2026, GC-07, GC-E10) ; sans calcul, la saisie
        L.append(("Main courante", f"{_ecrite(li.get('nom'))} · portée {EC.saisie(lc.get('L', geo['s_max']))} mm, {ME.APPUIS[lc.get('appuis') or cas['lisse'].get('appuis', 'deux')]}"))
        rp = res.get("remplissage") or {}
        if rp.get("type") == "barreaux" and rp.get("section"):
            L.append(("Barreaux", f"{ecrite(rp['section']['nom'])} · $e_b$ = {EC.saisie(rp['entraxe'])} mm · portée {EC.saisie(rp['L'])} mm, déduite de $H$, $h_{{bas}}$ = {EC.saisie(rp['h_bas'])} mm et des sections"))
            if rp.get("section_basse"):
                L.append(("Lisse basse", f"{ecrite(rp['section_basse']['nom'])} (non calculée)"))
        elif rp.get("type") == "lisses" and rp.get("section"):
            L.append(("Lisses", f"{rp.get('n', 1)} lisses intermédiaires {ecrite(rp['section']['nom'])} · $e_l$ = {EC.saisie(rp['entraxe'])} mm"))
        elif rp.get("type") == "panneau":
            L.append(("Panneau", "verre ou tôle, justifié par son fournisseur" + (f" · lisse basse {ecrite(rp['section_basse']['nom'])}" if rp.get("section_basse") else "")))
        elif rp.get("type") in ("barreaux", "lisses"):
            L.append(("Remplissage", rp.get("libelle") or ET.REMPLISSAGES[rp["type"]]))     # (GC-E21) calcul refusé : le remplissage du type
        else:
            L.append(("Remplissage", "sans remplissage"))
        ac, m, lim = self.acier, self.meth, res["limites"]
        # la valeur RETENUE (chaque élément est vérifié à l'acier de SON épaisseur, NBN EN 1993-1-1 ANB 3.2.1(1)) : la plus épaisse des pièces
        fy_txt = (f"$f_y$ = {EC.saisie(ac['fy'])} N/mm²{ET.origine_retenue(ac)} · $f_u$ = {EC.saisie(ac['fu'])} N/mm²" if ac.get("fy") is not None
                  else "$f_y$, $f_u$ : —")
        L.append(("Acier", f"{ac['nuance']} · {fy_txt} · $E$ = {EC.saisie(float(m.get('E') or ME.E_ACIER))} N/mm²"))
        fl = self.fleche_adm()
        commune = ET.texte_limite_commune(ac)      # la limite commune est la plus faible ; chaque élément à la sienne
        if m["mode"] == ME.ELS:
            L.append(("Vérification", f"à l'ELS, charges de service sans coefficient : $σ$ ≤ $σ_{{adm}}$ = $f_y$/{EC.saisie(lim['coef'])} = {_fmt(lim['sigma'])} N/mm²{commune} · "
                                      f"$τ$ ≤ $τ_{{adm}}$ = $σ_{{adm}}$/$\\sqrt{{3}}$ = {_fmt(lim['tau'])} N/mm² · $σ_{{eq}}$ = $\\sqrt{{σ^2 + 3τ^2}}$ ≤ $σ_{{adm}}$ · "
                                      f"flèche ≤ {fl} · soudure $k$ = {EC.saisie(m.get('k', 100))} kg/(mm·cm) · ancrages : résistances de calcul / $γ_F$ = {EC.saisie(m.get('gamma_F', 1.5))}"))
        else:
            L.append(("Vérification", f"à l'ELU selon l'Eurocode, charges × $γ_Q$ = {EC.saisie(m.get('gamma_Q', 1.5))} : $σ$ ≤ $f_y/γ_{{M0}}$ = {_fmt(lim['sigma'])} N/mm²{commune} (élastique, $W_{{el}}$) · "
                                      f"$τ$ ≤ $f_y/(\\sqrt{{3}}·γ_{{M0}})$ = {_fmt(lim['tau'])} N/mm² · $σ_{{eq}}$ = $\\sqrt{{σ^2 + 3τ^2}}$ ≤ $f_y/γ_{{M0}}$ · flèche ≤ {fl} sous charges de service · "
                                      f"soudure EN 1993-1-8 {m.get('ec', 'directionnelle')}, $γ_{{M2}}$ = {EC.saisie(m.get('gamma_M2', 1.25))}"))
        L.append(("Fixation", self.hyp_fixation()))
        hyp = FX.hypothese_soudure(res.get("fixation"))
        if hyp:
            L.append(("Soudure", RI.auto(hyp)))
        sans = bool(geo.get("sans_montant"))               # sans montant, le bloc « ancrage » dit déjà les réactions des murs
        reste = (res.get("fixation") or {}).get("reste")   # (le bloc ANCRAGE dit ce que la fixation laisse à vérifier)
        for msg in [x for x in res.get("messages", []) if not x.startswith("Refus") and not x.startswith("Sans montant") and x != reste
                    and not x.startswith("Hauteur non saisie") and not x.startswith(ET.A_VERIFIER)     # (dits dans la conclusion)
                    and not (sans and x.startswith("Ancrage de la main courante dans le mur"))][:2]:
            L.append(("Note", RI.auto(msg)))
        return L

    def h_defaut(self) -> str:
        """« (champ vide : valeur par défaut) » après la hauteur quand le champ H est resté vide (brief v12 § 19.1 point 8)."""
        return " (champ vide : valeur par défaut)" if self.res["geometrie"].get("H_defaut") else ""

    def hyp_fixation(self) -> str:
        fx = self.cas["fixation"]
        typ = fx.get("type", "platine")
        if self.res["geometrie"].get("sans_montant"):
            return "sans montant : la main courante est ancrée dans les murs, ses ancrages sont à justifier avec les réactions du calcul"
        if typ == "scellee":
            return ET.piece_fixee("montant scellé : la fixation n'est pas vérifiée", self.systeme())
        pl, anc = fx["platine"], fx["ancrage"]
        if typ == FX.LATERALE and self.systeme() == "montants":
            return (f"{FIXATIONS[typ]} · {RI.auto(FX.texte_platine(fx))} · soudure {RI.auto(FX.texte_soudure(fx['soudure']))} le long de la platine · "
                    f"{RI.auto(FX.texte_ancrage(anc))}, rangées à $e_x$ = {EC.saisie(anc['ex'])} mm (vertical), colonnes à $e_y$ = {EC.saisie(anc['ey'])} mm")
        s = f"{ET.piece_fixee(FIXATIONS[typ], self.systeme())} · soudure {RI.auto(FX.texte_soudure(fx['soudure']))}"
        if typ in ("platine", FX.LATERALE):
            s += f" · platine {EC.saisie(pl['bp'])} × {EC.saisie(pl['lp'])} × {EC.saisie(pl['tp'])} mm · {RI.auto(FX.texte_ancrage(anc))}, rangées à $e_x$ = {EC.saisie(anc['ex'])} mm, $e_y$ = {EC.saisie(anc['ey'])} mm"
        return s

    def reactions_murs(self) -> List[Tuple[str, float, float]]:
        """Les réactions (kN, service) de la main courante à chaque mur d'extrémité : (où, H, V) — celles que le MOTEUR nomme
        (``res["reactions_murs"]`` : q_h et la charge Q de la main courante — audit du 28/11/2026, GC-02 ; une seule source,
        la note ne les recalcule plus)."""
        return [(r["ou"], r["H"] / 1e3, r["V"] / 1e3) for r in self.res.get("reactions_murs") or []]

    def avec_remplissage(self) -> bool:
        """Un remplissage reçoit les charges 3 et 4 (barreaux, lisses, panneau) ; sans lui, elles n'ont pas d'objet (GC-16)."""
        return (self.res.get("remplissage") or {}).get("type") in ("barreaux", "lisses", "panneau")

    def ligne_cas(self) -> str:
        """Ce que chaque élément reçoit (audit du 28/11/2026, GC-05 et GC-16 : la phrase « chaque élément est vérifié sous chaque
        cas » était fausse — Q_r ne charge que le remplissage, et sans remplissage il n'y a que deux cas)."""
        if not self.avec_remplissage():
            if self.res["charges"].get("cumul"):
                return "$q_h$ et $q_v$ agissent ensemble (cas 1 + 2, côté sûr) ; chaque élément est vérifié sous ce cas."
            return "Les deux charges agissent SÉPARÉMENT (cas 1 et 2) : chaque élément est vérifié sous chaque cas, le pire gouverne."
        suite = ("$Q_r$ (cas 3) charge le remplissage seul ; $q_r$ (cas 4) le remplissage, puis la main courante, les montants et leur fixation "
                 "qui en reçoivent les réactions ; le pire gouverne.")
        if self.res["charges"].get("cumul"):
            return "$q_h$ et $q_v$ agissent ensemble (cas 1 + 2, côté sûr) ; $Q_r$ et $q_r$ en cas séparés (3 et 4) : " + suite
        return "Les quatre charges agissent SÉPARÉMENT (cas 1 à 4) : $q_h$ et $q_v$ chargent la main courante, les montants et leur fixation ; " + suite

    def charges_lignes(self) -> List[Dict]:
        return [c for c in self.res["charges_tableau"] if self.avec_remplissage() or c["n"] not in (3, 4)]

    def role_principal(self) -> str:
        return "lisse" if self.systeme() == "mur" or self.res["geometrie"].get("sans_montant") else "montant"

    def taux_de(self, cle: str) -> Optional[float]:
        for e in self.res.get("elements", []):
            if e["cle"] == cle:
                return e["taux"]
        return None


class Note:
    """Page 1 · CALCUL."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0, suite: Optional["Suite"] = None):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.suite = suite
        self.S = Encre()
        self.warnings: List[str] = []
        self.s_txt = 6.1 * k
        self.s_tab = 6.2 * k
        self.lead = LEAD_TAB * k
        self.echelle = None
        self.libres: Dict[int, float] = {}          # la place libre au bas des colonnes 2 et 3 (``colonnes_de_calcul``)
        self.plan_ailleurs: Optional[Tuple[int, float]] = None     # (rang de la colonne, hauteur) : où va la vue en plan
        self._ms: Dict = {}
        self.n_bloc = 0

    def numero(self) -> str:
        """Le numéro du prochain bloc d'élément (1 · MONTANT, 2 · MAIN COURANTE…), dans l'ordre de lecture."""
        self.n_bloc += 1
        return f"{self.n_bloc} · "

    # --- composition
    def ms(self, col=None, op=None, res=None) -> MathStyle:
        """Le style mathématique d'un texte : symboles en Carlito italique, mots et nombres en romain,
        opérateurs dans la couleur ``op`` (grise dans les formules), résultat en gras ``res``."""
        S = self.S
        key = (str(col), str(op), str(res))
        st = self._ms.get(key)
        if st is None:
            st = MathStyle(var=CHARTE.ITALIQUE, rom=CHARTE.TEXTE, num=CHARTE.TEXTE, op=CHARTE.TEXTE, ink=hx(col or S.ink), accent=hx(S.acc), rule=hx(col or S.ink),
                           res=CHARTE.GRAS, res_color=hx(res or S.acc), op_color=hx(op) if op else None, tight=0.88)
            self._ms[key] = st
        return st

    def rt(self, d, x, y, s, size, col=None, font=None, align="left", width=None, libre=False):
        col = col or self.S.ink
        return RI.texte(d, x, y, s, font or self.S.f_b, size, col, self.ms(col), align, width, libre=libre)

    def rp(self, d, fr, s, size=None, col=None, font=None, indent=0, lead=1.32, max_lignes=None):
        col = col or self.S.ink
        return RI.paragraphe(d, fr, s, font or self.S.f_b, size or self.s_txt, col, self.ms(col), lead, indent, max_lignes)

    # --- briques
    def couleurs_eta(self, taux) -> Tuple[str, str]:
        """(texte, fond) d'une pastille η — le code couleur des taux, les seuils du moteur (``membres.statut``) :
        rouge au-dessus de 100 %, vert foncé de 95 à 100 %, vert pâle (texte vert) en dessous."""
        S = self.S
        s = ME.statut(taux)
        if s == ET.NOK:
            return "#FFFFFF", S.ko
        if s == ET.ATTENTION:
            return "#FFFFFF", S.ok
        return S.ok, VERT_PALE

    def titre(self, d, fr, txt, taux=None):
        """Un titre de bloc en petites capitales espacées, sa pastille η à droite ; il se resserre avant de se tronquer."""
        S = self.S
        fr.down(10)
        wc = 0.0
        if taux is not None:
            lab = "η " + _pct(taux)
            wc = d.w(lab, CHARTE.GRAS, 5.8) + 10
            fg, bg = self.couleurs_eta(taux)
            chip(d, fr.x1 - wc, fr.y - 2.5, lab, CHARTE.GRAS, 5.8, fg, bg, pad=5, h=8.4)
        avail = fr.w - (wc + 6 if wc else 0.0)
        size, track = 6.2, 1.3
        while size > 5.0 and d.w(txt, S.f_v, size) + track * len(txt) > avail:
            size -= 0.2
            track -= 0.1
        d.t(fr.x, fr.y, d.fit(txt, S.f_v, size, avail - track * len(txt)), S.f_v, size, S.acc, track=track)
        fr.down(3.2)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def etiquette(self, d, fr, txt):
        """Le libellé d'un groupe de formules, en petites capitales grises (tronqué à la colonne)."""
        fr.down(self.s_txt * 1.6)
        size = 4.9 * self.k
        d.t(fr.x, fr.y, d.fit(_capitales(txt), self.S.f_v, size, fr.w - 1.0 * len(txt)), self.S.f_v, size, self.S.mut, track=1.0)

    def ligne_hyp(self, d, fr, label, val, col=None):
        """« LIBELLÉ   valeur » : le libellé en petites capitales à gauche, la valeur composée à droite, repliée."""
        S = self.S
        size = self.s_txt
        col = col or S.ink
        lab_w = LAB_W * self.k
        lignes = RI.envelopper(val, S.f_b, size, self.ms(col), fr.w - lab_w)
        for i, l in enumerate(lignes):
            RI.descendre(fr, size * (1.3 if i else 1.42), RI.profil_ligne(l, S.f_b, size, self.ms(col), fr.x + lab_w), size)
            if not i:
                d.t(fr.x, fr.y + 0.2, label.upper(), S.f_v, 4.9 * self.k, S.mut, track=0.9)
            RI.dessiner(d, fr.x + lab_w, fr.y, l, S.f_b, size, col, self.ms(col))

    def barre(self, d, x, y, w, taux, col):
        """Une barre de taux : la piste vaut 100 %, le remplissage s'arrête au taux (plein au-delà)."""
        S = self.S
        d.box(x, y, w, 2.6, fill=mix(S.rule, "#FFFFFF", 0.35), r=1.3)
        d.box(x, y, max(2.6, w * min(taux, 1.0)), 2.6, fill=col, r=1.3)

    def table(self, d, fr, titre, cols, lignes, note=None):
        """Un tableau : cellules ``(style, texte riche, …)`` — lab (gras si retenu), ref (gris), num (à droite, gras),
        eta (couleur du verdict, gras si gouverne, barre de taux si un taux est donné). Le corps est la brique
        partagée ``ndc_pdf.kit.table`` (texte riche : ``ms``), le titre et la barre de taux restent ceux de la note."""
        if titre:
            self.titre(d, fr, titre)
        fr.down(8)
        KIT.table(d, fr, cols, lignes, self.S, self.s_tab, self.lead, S_TAB_H, ms=self.ms, note=note, barre=self.barre)

    def formules(self, d, fr, groupes, indent=4, ecrire_taux=None, a_cote=()):
        """Les formules par groupe : l'étiquette du groupe, puis chaque substitution « nom = littéral =
        numérique » avec son résultat calé à droite (les taux η en vert ou en rouge). ``ecrire_taux`` : l'écriture d'un
        taux quand ce n'est pas celle du kit (la soudure : ``affichage.taux_texte`` du module Soudures, comme sa carte).
        ``a_cote`` : les noms des lignes courtes qui se posent à côté de la ligne d'avant, à mi-colonne, quand les deux y
        tiennent (F_adm près de τ_adm, F_v près de F_t, V_Rd près de N_Rd : les lignes gagnées logent les vérifications de l'audit du
        23/12/2026)."""
        S = self.S
        size = self.s_txt
        ms = self.ms(S.ink, op=S.mut)
        demi = fr.w / 2 - indent - 4
        for lib, subs in groupes:
            if not subs:
                continue
            if lib:
                self.etiquette(d, fr, lib)
            courte = False                                  # la ligne d'avant tient dans la demi-colonne
            for sub in subs:
                parts, res = FO.morceaux(sub)
                if ecrire_taux is not None and sub.nd == -1 and sub.res is not None and math.isfinite(sub.res):
                    res = ecrire_taux(sub.res)
                col_res = None
                if sub.nom.startswith("η") and sub.res is not None and math.isfinite(sub.res):
                    col_res = S.ok if sub.res <= 1.0 else S.ko
                txt, r_txt, ms_res = [RI.tex(p) for p in parts], self.res_tex(sub, res), self.ms(S.ink, op=S.mut, res=col_res)
                tient = bool(a_cote) and MX.width(RI.noeud(" = ".join([*txt, r_txt])), ms_res, size) <= demi
                cote = tient and courte and sub.nom in a_cote
                avant = fr.encre                            # l'encre de la ligne d'avant, à côté de laquelle celle-ci se pose
                if cote:
                    fr.down(-size * INTERLIGNE_FORMULES)
                # (27/12/2026, réunion de l'étape 5 — trouvé par la garde des textes des dessins sur le corpus entier : le « p » de
                # « t_p² » sous la barre de √ de σ_ailes, fixation latérale en Eurocode) L'INTERLIGNE EST MESURÉ À L'ENCRE
                # (``riche.descendre``, étape 5, reliquat 56). La version en ligne le réglait à la main pour deux cas (0,2 corps de plus
                # sous des indices empilés, 1,58 pour σ_ailes sur deux lignes) : ces réglages déplaçaient le cadre, et un cadre déplacé
                # fait oublier à la mesure l'encre de la ligne d'avant — les deux corrections du même défaut se défaisaient.
                RI.formule_calee(d, fr, txt, r_txt, ms, size, ms_res=ms_res, indent=indent + (fr.w / 2 if cote else 0.0), retrait=10,
                                 lead=INTERLIGNE_FORMULES, min_size=4.8, cale="droite" if col_res is not None else "suite")
                if cote and avant[0] == fr.y:               # deux lignes sur la même ligne de base : la suivante se mesure aux deux
                    fr.encre = (fr.y, list(avant[1]) + list(fr.encre[1]))
                courte = tient and not cote

    @staticmethod
    def res_tex(sub, res: str) -> str:
        """Le résultat d'une substitution en mini-LaTeX accentué : « \\res{0,45 \\t{kN}} »."""
        if sub.nd == -1 or not sub.unit:
            return r"\res{" + RI.tex(res) + "}"
        return r"\res{" + RI.tex(FO.fmt(sub.res, sub.nd)) + r" \t{" + sub.unit + "}}"

    def bloc(self, d, fr, titre, bloc, taux=None, donnees=None):
        """Un élément : titre et pastille η, le cas qui gouverne et les autres cas, la ligne de données, les formules par groupe."""
        if not bloc or not bloc.get("subs"):
            return
        S = self.S
        self.titre(d, fr, titre, taux)
        fr.down(0.5)
        if bloc.get("cas"):
            autres = ", ".join(f"{_cas(lib)} ({_pct(t)})" for lib, t in bloc.get("cas_taux", []))
            self.rp(d, fr, f"Gouverne : {_cas(bloc['cas'])}" + (f" · autres cas : {autres}" if autres else ""), size=self.s_txt * 0.95, col=S.mut)
        if donnees:
            self.rp(d, fr, donnees, size=self.s_txt * 0.95, col=S.mut)
        self.formules(d, fr, bloc["groupes"])
        fr.down(2)

    # --- bandeau
    def bandeau(self, d):
        S, C, doc = self.S, self.C, self.doc
        res, cas = C.res, C.cas
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut, "right")
        y -= 15
        d.t(M, y, f"{TITRE} — {C.sous_titre()}", S.f_h, 12.5, S.ink)
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), "cas " + cas["nom"]) if x)
        d.t(W - M, y, d.fit(ident, S.f_b, 8, 300), S.f_b, 8, S.ink, "right")
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        libelle, cle = libelle_statut(res)
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        w = chip(d, M, y - 3.2, libelle, S.f_v, 6.6, "#FFFFFF", col)
        x = M + w + 8
        g = res.get("gouvernant")
        if res["statut"] == ET.REFUS or not g:
            # (lot DH, étape 5) le motif du refus ENTIER, replié, ses symboles composés (avant : « e_x/2 − h_p/2 = … », coupé)
            for i, l in enumerate(RI.envelopper(RI.auto((res["messages"] or ["—"])[0]), S.f_b, 8, self.ms(S.ink), W - M - x)):
                if i:
                    y -= INTERLIGNE_BANDEAU
                RI.dessiner(d, x, y, l, S.f_b, 8, S.ink, self.ms(S.ink))
        else:
            t1 = "η max " + _pct(res["taux_max"])
            d.t(x, y, t1, CHARTE.GRAS, 8.6, col)
            x += d.w(t1, CHARTE.GRAS, 8.6) + 5
            crit = ME.critere_texte(g["critere"]) if g["cle"] not in ("soudure", "ancrage", "platine") else g["critere"]
            cas_g = (next((e for e in res["elements"] if e["cle"] == g["cle"]), {}).get("detail") or {}).get("cas_charge")
            # (lot DH, étape 4, P9 — reliquat 23, décision du bureau du 19/12/2026, D13 a) le bandeau COURT, toujours :
            # « — gouverne : {élément} {section} · {critère} · {cas} · {charges} » — la portée et les appuis de la main courante
            # sont écrits dans la CONCLUSION de la même page (la forme longue se repliait et poussait le récapitulatif en p. 3)
            t2 = f"— gouverne : {RI.auto(_element_court(g))} · {RI.auto(crit)}" + (f" · {_cas(CH.CAS_LIBELLES.get(cas_g, cas_g))}" if cas_g else "")
            t3 = FO.TITRES[FO.cle_methode(res)]
            wt = d.w(t3, CHARTE.GRAS, 7.6)
            xr = W - M - wt
            d.t(xr, y, t3, CHARTE.GRAS, 7.6, S.acc)
            # (lot DH, étape 3) ce qui gouverne se replie sous sa première ligne (LA règle des coupures), jamais tronqué
            # (« — gouverne : Main courante · RHS 50x30x3 · portée 0,90 m, … » perdait sa fin) : les colonnes commencent
            # dessous
            for i, l in enumerate(RI.envelopper(t2, S.f_b, 8, self.ms(S.ink), xr - x - 6)):
                if i:
                    y -= INTERLIGNE_BANDEAU
                RI.dessiner(d, x, y, l, S.f_b, 8, S.ink, self.ms(S.ink))
        y -= 6
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4

    # --- colonne 1 : hypothèses, charges, dessins
    def hypotheses(self, d, fr):
        self.titre(d, fr, "HYPOTHÈSES")
        fr.down(1)
        for label, val in self.C.hypotheses():
            self.ligne_hyp(d, fr, label, val, self.S.mut if label == "Note" else None)
        fr.down(2)

    def table_charges(self, d, fr):
        """Les charges, une à une : le symbole et la valeur sur la première ligne, le nom dessous, l'origine en gris."""
        S, C = self.S, self.C
        st = self.s_tab
        self.titre(d, fr, "CHARGES — " + C.res["limites"]["nature"].split(" (")[0] + (", quatre cas de charge" if C.avec_remplissage() else ", deux cas de charge"))
        fr.down(8)
        x_sym = fr.x + 14
        d.t(fr.x, fr.y, "N°", S.f_b, S_TAB_H, S.mut)
        d.t(x_sym, fr.y, "CHARGE", S.f_b, S_TAB_H, S.mut)
        d.t(fr.x1 - 3, fr.y, "VALEUR", S.f_b, S_TAB_H, S.mut, "right")
        fr.down(2.5)
        d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.5)
        for c in C.charges_lignes():
            fr.down(st * 1.8)
            d.t(fr.x + 8, fr.y, str(c["n"]), CHARTE.GRAS, st, S.mut, "right")
            self.rt(d, x_sym, fr.y, "$" + RI.tex(c["symbole"]) + "$", st * 1.2, S.ink)
            d.t(fr.x1 - 3, fr.y, EC.saisie(c["valeur"], 2) + " " + c["unite"], CHARTE.GRAS, st, S.ink, "right")
            self.rp(d, fr, c["nom"], size=st * 0.95, indent=14, lead=1.3, max_lignes=2)
            self.rp(d, fr, RI.auto(c["norme"]), size=st * 0.86, col=S.mut, indent=14, lead=1.26, max_lignes=2)
            fr.down(2.4)
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.06), 0.4)
        fr.down(st * 0.4)
        if CH.Q_NON_PRISE in C.res["a_verifier"]:
            # (second audit, 23/12/2026) la charge ponctuelle en tête de la norme, dite là où les charges se lisent ; la conclusion la rappelle
            self.rp(d, fr, f"{ET.A_VERIFIER}{CH.Q_NON_PRISE}.", size=st * 0.95, col=S.att, lead=1.3)
        self.rp(d, fr, C.ligne_cas(), size=st * 0.9, col=S.mut, lead=1.24)
        fr.down(2)

    def dessins(self, d, fr):
        """L'élévation sur toute la largeur de la colonne, la vue en plan dessous (lot DH, étape 5, E2 : l'élévation d'abord ;
        la coupe A-A, qui lui prenait un quart de sa largeur, est en page 2)."""
        S, C = self.S, self.C
        self.titre(d, fr, "DESSINS — élévation, plan (coupe A-A et détails p. 2)" if "coupe" in C.vues else "DESSINS")
        if not C.vues:
            # (lot DH, étape 4, P9 — reliquat 42, D14 a) le message entier, replié à la colonne (avant : coupé à 90 caractères)
            fr.down(4)
            self.rp(d, fr, RI.auto((C.res.get("messages") or ["Calcul impossible"])[0]), col=S.ko, max_lignes=6)
            return
        dispo = max(fr.room() - 6, HAUTEUR_DESSINS)
        dp, hp = C.vue("plan", fr.w, 0.8 * dispo)
        dv, h = C.vue("elevation", fr.w, dispo)
        mini = None                                 # la place qu'il FAUT à la vue en plan, quand le partage ne la lui donne pas
        if h + hp + 5 > dispo:
            # les deux ne tiennent pas à leur grandeur : la vue en plan va au bas de la colonne de calcul qui lui laisse sa place
            # (l'élévation garde alors toute la sienne) ; aucune : elles se partagent la hauteur, l'élévation d'abord
            h_ici = min(hp, PART_PLAN * dispo)
            ici = C.vue("plan", fr.w, h_ici)[0]
            essais = [(rang, *C.vue("plan", LARGEURS[rang], place)) for rang, place in self.libres.items() if place >= 60.0]
            mieux = [(rang, hv) for rang, v, hv in essais
                     if hv / v.viewbox[3] >= 0.98 * h_ici / ici.viewbox[3] and C.lisible("plan", LARGEURS[rang], self.libres[rang])]
            if mieux:
                self.plan_ailleurs = min(mieux, key=lambda e: self.libres[e[0]])       # la colonne où elle tient au plus juste
            else:
                place = dispo - h_ici - 5
                # (27/12/2026, réunion de l'étape 5 — trouvé par la garde des textes des dessins sur le corpus entier : la vue en plan
                # d'un garde-corps en U à 5,45 pt) LE PARTAGE NE SUFFIT PAS TOUJOURS : depuis que la troisième colonne est pleine (les
                # vérifications de l'audit du 23/12/2026), le plan n'y trouve plus sa place et se serrait sous l'élévation, à 45 % de
                # la hauteur, quelle que soit la taille qui en sortait. Une vue qui ne s'y LIT pas reçoit la place qu'il lui FAUT
                # (``besoin``), l'élévation le reste ; une vue qui ne se lit à aucune hauteur de la colonne (un garde-corps de 36 m),
                # et les deux gardent leur grandeur. Si elles dépassent la colonne, elle déborde, et la mise en page fait ce qu'elle
                # fait de tout débordement : la taille réduite, puis le bloc en page de suite, où la place ne manque pas.
                if not (C.lisible("plan", fr.w, h_ici) and C.lisible("elevation", fr.w, place)):
                    be, bp = C.besoin("elevation", fr.w, place), C.besoin("plan", fr.w, h_ici)
                    mini, place = (bp, max(be, dispo - bp - 5)) if be and bp else (0.8 * dispo, dispo)
                dv, h = C.vue("elevation", fr.w, place)
        fr.down(h + 1)
        self.echelle = peindre_scene(d, dv, fr.x, fr.y, fr.w, h)
        if self.plan_ailleurs is None:
            if mini is not None:
                dp, hp = C.vue("plan", fr.w, mini)
            elif hp > dispo - h - 5:
                dp, hp = C.vue("plan", fr.w, dispo - h - 5)
            fr.down(hp + 3)
            peindre_scene(d, dp, fr.x, fr.y, fr.w, hp)

    def plan(self, d, fr, rang):
        """La vue en plan au bas d'une colonne de calcul, quand la première ne la contient pas à côté de l'élévation."""
        if self.plan_ailleurs is None or self.plan_ailleurs[0] != rang:
            return
        dv, h = self.C.vue("plan", fr.w, self.libres[rang])
        fr.down(6)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(self.S.rule, self.S.ink, 0.12), 0.5)
        fr.down(h + 4)
        peindre_scene(d, dv, fr.x, fr.y, fr.w, h)

    # --- colonnes 2 et 3 : les éléments un à un, avec leurs formules
    def element_principal(self, d, fr):
        C = self.C
        res = C.res
        if C.systeme() == "montants" and res.get("montant"):
            m = res["montant"]
            v = m["verif"]
            geo = res["geometrie"]
            # (lot DH, étape 4, Traitement — constat « écritures » 1) en latéral, la console du montant est H + d_h, écrite par
            # ses lettres : « H » garde la hauteur du garde-corps (avant, « $H$ = 1 150 mm » ici, « H = 1 100 » ailleurs) ;
            # COURTE, « H + d_h = 1 100 + 50 = 1 150 mm » : les hypothèses (HAUTEUR) disent déjà ce que sont H et d_h, et une
            # ligne plus longue faisait passer deux notes de la grille en page 3 (tests/test_note_garde_corps_grille.py) ; la
            # décision est celle des formules (``formules.hauteur_console`` : une source)
            if FO.hauteur_console(res, v)[0] != "H":
                h_txt = f"$H$ + $d_h$ = {EC.saisie(geo['H'])} + {EC.saisie(geo['d_h'])} = {EC.saisie(v['H'])} mm"
            else:
                h_txt = f"$H$ = {EC.saisie(v['H'])} mm"
            self.bloc(d, fr, f"{self.numero()}MONTANT {m['nom']} — {ecrite(m['section']['nom'])}", C.fo["montant"], C.taux_de("montant"),
                      f"{h_txt} · {self.tributaires(v)} · console encastrée en pied"
                      # (second audit, 23/12/2026) la section, et désormais sa fixation : les deux poussées échangées, la pire gardée
                      + ("" if not v["coin"] else " · montant d'angle : " + ("vérifié dans les deux orientations" if geo.get("laterale")
                                                                             or abs(m["section"]["Wel_y"] - m["section"]["Wel_z"]) > 1e-9 else "deux directions")))
        elif res.get("console"):
            c = res["console"]
            v = c["verif"]
            self.bloc(d, fr, f"{self.numero()}CONSOLE {c['nom']} — {ecrite(c['section']['nom'])}", C.fo["console"], C.taux_de("console"),
                      f"$e$ = {EC.saisie(c['e'])} mm du mur · {self.tributaires(v)} · encastrée dans le mur"
                      # (second audit, 23/12/2026) contre l'un ou l'autre mur : les deux poussées échangées, la pire gardée
                      + (" · console d'angle : vérifiée dans les deux orientations" if v["coin"] else ""))

    @staticmethod
    def tributaires(v: Dict) -> str:
        """La longueur tributaire d'un montant ou d'une console : une, celle de la GÉOMÉTRIE, avec la réaction k_R·L qu'une main
        courante continue lui donne ; à l'angle, une par direction, dans l'orientation retenue."""
        if v["coin"]:
            s1, s2 = (v["trib2"], v["trib1"]) if v.get("orientation_inversee") else (v["trib1"], v["trib2"])
            return f"$s_{{trib,1}}$ = {_trib(s1)} mm · $s_{{trib,2}}$ = {_trib(s2)} mm"
        return (f"$s_{{trib}}$ = {_trib(v.get('trib1_geo', v['trib1']) + v['trib2'])} mm"
                + (f" (main courante continue : réaction $k_R$·{'$L$' if v['kR_sym'] == 'L' else '$s_{trib}$'} = {_g(round(v['kR'], 3))} × {EC.saisie(v['L_cont'])} mm)" if v.get("kR") else ""))

    def main_courante(self, d, fr):
        C = self.C
        li = C.res.get("lisse")
        if not li:
            return
        v = li["verif"]
        cont = li["appuis"] == "continue" and li["n_travees"] >= 2
        # continue : la main courante est vérifiée tronçon par tronçon (GC-E10) — sa portée est celle du tronçon qui gouverne
        quelle = "le tronçon qui gouverne" if cont else "l'entraxe le plus grand"
        donnees = f"$L$ = {EC.saisie(v['L'])} mm ({quelle}) · {ME.APPUIS['continue'] if cont else ME.APPUIS['deux']}"
        if cont and v.get("kM"):
            # (second audit, 23/12/2026) la disposition de la charge est dite ; sur des montants, la flèche est celle de deux appuis
            donnees += (f" · {li['n_travees']} travées, charge sur les plus défavorables : $k_M$ = {_g(v['kM'])}, $k_V$ = {_g(v['kV'])}"
                        + (f", $k_f$ = {_g(v['kf'])}" if v.get("kf") is not None else " ; flèche comme sur deux appuis (montants souples)"))
        if C.res["geometrie"].get("sans_montant"):
            donnees = f"$L$ = {EC.saisie(v['L'])} mm de mur à mur · {ME.APPUIS['deux']} · la main courante est l'élément porteur"
        self.bloc(d, fr, f"{self.numero()}MAIN COURANTE — {ecrite(li['section']['nom'])}", C.fo["lisse"], C.taux_de("lisse"), donnees)

    def remplissage(self, d, fr):
        C = self.C
        rp = C.res.get("remplissage") or {}
        if rp.get("verif"):
            v = rp["verif"]
            barreaux = rp["type"] == "barreaux"
            nom = "BARREAUX" if barreaux else "LISSES INTERMÉDIAIRES"
            ent = ("$e_b$" if barreaux else "$e_l$") + f" = {EC.saisie(rp['entraxe'])} mm"
            self.bloc(d, fr, f"{self.numero()}{nom} — {ecrite(rp['section']['nom'])}", C.fo["barre"], C.taux_de("barreau" if barreaux else "lisse_inter"),
                      f"$L$ = {EC.saisie(v['L'])} mm · {ent} · sur deux appuis · $Q_r$ à mi-portée (cas 3) ou $q_r$ × entraxe (cas 4)")
        elif rp.get("type") == "panneau":
            self.titre(d, fr, f"{self.numero()}PANNEAU")
            fr.down(1)
            self.rp(d, fr, f"Remplissage en panneau (verre, tôle) : sa résistance sous $Q_r$ = {EC.saisie(C.res['charges']['Qr'])} kN et $q_r$ = {EC.saisie(C.res['charges']['qr'])} kN/m² "
                           "est à justifier par le fournisseur ; la lisse basse n'est pas calculée.")
            fr.down(2)

    def ancrage(self, d, fr):
        S, C = self.S, self.C
        fx = C.res.get("fixation") or {}
        s = fx.get("soudure")
        if C.res["geometrie"].get("sans_montant"):
            self.titre(d, fr, f"{self.numero()}ANCRAGE — main courante ancrée dans les murs")
            fr.down(1)
            self.rp(d, fr, "Chaque mur reprend une demi-travée de la main courante ; les ancrages (chevilles, scellements) sont à justifier avec ces réactions de service :",
                    size=self.s_txt * 0.95, col=S.mut)
            for (ou, Hr, Vr), r in zip(C.reactions_murs(), C.res["reactions_murs"]):
                de = "$q_h$ et $Q$" if r["de"] == "q_h et Q" else f"du ${r['de']}$"
                self.rp(d, fr, f"mur de {ou} : $H$ = {AF.effort(Hr, 2)} kN (horizontal, {de}) · "
                               f"$V$ = {AF.effort(Vr, 2)} kN (vertical, du $q_v$)", indent=4)
            fr.down(2)
            return
        if not s:
            if C.cas["fixation"].get("type") == "scellee":
                self.titre(d, fr, f"{self.numero()}ANCRAGE — " + ET.piece_fixee("montant scellé", C.systeme()))
                fr.down(1)
                self.rp(d, fr, ET.piece_fixee(ET.RESTE_SCELLE, C.systeme()) + ".")
            return
        pl = fx.get("platine")
        typ = fx.get("type") or C.cas["fixation"].get("type", "platine")         # au mur, la latérale devient la platine (GC-12)
        if typ == FX.LATERALE and C.systeme() == "mur":
            typ = "platine"
        self.titre(d, fr, f"{self.numero()}ANCRAGE — " + ET.piece_fixee(FIXATIONS.get(typ, typ), C.systeme()), fx.get("taux_max"))
        fr.down(0.5)
        ou = "au centre de la platine latérale" if typ == FX.LATERALE else ("à la platine de la console" if self.C.systeme() == "mur" else "en pied du montant")
        # (audit du 28/11/2026, GC-10) une ligne PAR PIÈCE : la soudure et la platine peuvent gouverner sous deux cas, et sur deux
        # éléments différents (GC-01) — chacune avec SES efforts ; avant, le cas de la platine portait les efforts de la soudure ;
        # (audit du 23/12/2026, CORN-10) les ancrages aussi, quand ils ne gouvernent pas au même montant que la platine
        pieces = [("Soudure", s)] if s.get("taux") is not None else []
        if pl and pl.get("taux_max") is not None:
            pieces += [("Platine", pl)] if fx["ancrage"] is fx["flexion"] else [("Ancrages", fx["ancrage"]), ("Platine", fx["flexion"])]
        lignes: Dict[Tuple, List] = {}               # les pièces sous le même cas, au même élément : une ligne
        for nom, r in pieces:
            lignes.setdefault((r.get("cas_charge"), r.get("element"), r.get("efforts_txt")), []).append((nom, r))
        for memes in lignes.values():
            piece, r = " et ".join([nom for nom, _ in memes]).replace(" et P", " et p") if len(lignes) > 1 else "", memes[0][1]
            elt = f" {r['element']}" if r.get("element") else ""
            cas_r = r.get("cas_charge")
            self.rp(d, fr, f"{piece + ' — g' if piece else 'G'}ouverne : {_cas(CH.CAS_LIBELLES.get(cas_r, cas_r))} · {ou}{elt} : {_efforts(r.get('efforts_txt', ''))}",
                    size=self.s_txt * 0.95, col=S.mut)
        groupes = []
        if s.get("taux") is not None:
            fos = C.fo["soudure"]
            lib_s = (f"Soudure — deux cordons le long de la platine ({s['res']['config']}), détail p. 2" if typ == FX.LATERALE
                     else f"Soudure — {s['res']['config']}, {s['position']}, détail p. 2")
            groupes = [(lib_s, (fos["point"][:1] if fos["point"] else []) + fos["critere"])]
        if pl and pl.get("taux_max") is not None:
            groupes += C.fo["platine"]["groupes"]
        self.formules(d, fr, groupes, a_cote=("F_adm", "F_v", "V_Rd/γ_F"))
        if fx.get("reste"):                              # (second audit, 23/12/2026) le plat existant et ses ancrages, à vérifier
            self.rp(d, fr, _efforts(fx["reste"]) + ".")
        for m in fx.get("refus") or []:                  # (GC-E01, GC-E05) une soudure ou une platine REFUSÉE : son motif, en rouge
            self.rp(d, fr, RI.auto(m), col=S.ko)
        fr.down(2)

    def recapitulatif(self, d, fr):
        C = self.C
        res = C.res
        g = res.get("gouvernant") or {}
        rows = []
        for e in res.get("elements", []):
            dd = e["detail"] if isinstance(e["detail"], dict) else {}
            gouv = e["cle"] == g.get("cle")
            cas_c = CH.CAS_LIBELLES.get(dd.get("cas_charge"), dd.get("cas_charge") or "—")
            crit = ME.critere_texte(e["critere"]) if e["cle"] in ("montant", "lisse", "barreau", "lisse_inter", "console") else e["critere"]
            lib = [_sans_parentheses(x) for x in e["libelle"].split(" · ")]
            if e["cle"] == "ancrage" and len(lib) > 1:
                lib[0] = "Ancrages"                                # le détail dit déjà « 2 × 2 chevilles M12 » ou « 2 × 2 boulons M12 8.8 »
            # (« 1 + 2 » dit déjà le cumul : « cumulées » repliait la case CAS, et le tableau partait seul en page de suite)
            cas_c = _cas(cas_c).replace("cas ", "").replace(" cumulées", "")
            rows.append([("lab", RI.auto(" · ".join(lib[:2])), gouv), ("ref", cas_c), ("eta", _pct(e["taux"]), e["taux"] <= 1.0, gouv, e["taux"]),
                         ("ref", RI.auto(crit))])
            # (reliquat 42, D14) le critère ENTIER, replié dans sa cellule par le tableau du kit — avant, coupé à 24 caractères :
            # rien sur la grille, mais « pièce : √(σ² + 3τ²) ≤ fy/γM0 » (29 caractères, une soudure à pleine pénétration) se
            # lisait « pièce : √(σ² + 3τ²) ≤ f » ; une assertion à la place y aurait fait échouer la note
        if not rows:
            return
        w = fr.w
        cols = [("ÉLÉMENT", w - 48 - 44 - 46, "left"), ("CAS", 48, "left"), ("η", 44, "right"), ("CRITÈRE", 46, "left")]
        self.s_tab = 6.0 * self.k
        self.table(d, fr, "RÉCAPITULATIF — éléments, cas gouvernants, taux", cols, rows)
        self.s_tab = 6.2 * self.k

    def conclusion(self, d, x, w):
        S, C = self.S, self.C
        res = C.res
        libelle, cle = libelle_statut(res)
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        g = res.get("gouvernant")
        if res["statut"] == ET.REFUS or not g:
            txt = RI.auto((res["messages"] or ["Calcul impossible."])[0])
        else:
            crit = ME.critere_texte(g["critere"]) if g["cle"] not in ("soudure", "ancrage", "platine") else g["critere"]
            cas_g = (next((e for e in res["elements"] if e["cle"] == g["cle"]), {}).get("detail") or {}).get("cas_charge")
            # les éléments RÉELLEMENT vérifiés, dans l'ordre de la note, puis ce qui reste à justifier
            cles = [e["cle"] for e in res["elements"]]
            noms = {"montant": "montant", "console": "consoles", "lisse": "main courante", "barreau": "barreaux", "lisse_inter": "lisses intermédiaires"}
            elts = [noms[k] for k in ("montant", "console", "lisse", "barreau", "lisse_inter") if k in cles]
            # (GC-E01, GC-E05) « ancrage » n'est dit vérifié que si TOUTES ses pièces le sont : la soudure, et sur une platine
            # ses ancrages et sa flexion (une pièce refusée rend d'ailleurs le statut « refus », et la conclusion dit son motif) ;
            # soudé sur un plat existant, seule la soudure l'est (second audit du 23/12/2026) : elle est dite, et le plat reste à vérifier
            mur, typ_fx = C.systeme() == "mur", (res.get("fixation") or {}).get("type")
            if all(k in cles for k in ("soudure", "ancrage", "platine")):
                elts.append("ancrage")
            elif "soudure" in cles:
                elts.append("soudure des consoles" if mur else "soudure du pied")
            restes = []
            if res["geometrie"].get("sans_montant"):
                restes.append("ancrages aux murs à justifier")
                if (res.get("remplissage") or {}).get("section_basse"):
                    restes.append(ET.LISSE_BASSE_MURS)
            elif typ_fx == "scellee":
                restes.append("scellement à justifier séparément")
            elif typ_fx == "soudee":
                restes.append("plat existant et ses ancrages à vérifier")
            if (res.get("remplissage") or {}).get("type") == "panneau":
                restes.append("panneau à justifier par le fournisseur")
            elts_txt = ", ".join(elts[:-1]) + " et " + elts[-1] if len(elts) > 1 else (elts[0] if elts else "éléments")
            accord = ("" if {"montant", "barreaux", "ancrage"} & set(elts) or not elts else "e") + ("s" if len(elts) > 1 else "")
            porte = (f"Le garde-corps porte les charges retenues : {elts_txt} vérifié{accord}" + (f" ({' ; '.join(restes)})." if restes else ".")
                     if res["statut"] != ET.NOK else
                     "Le garde-corps ne porte pas les charges retenues en l'état : section, entraxe, hauteur ou ancrage à revoir (les tableaux de l'écran donnent le plus léger qui tient).")
            txt = (f"Taux maximal {_pct(res['taux_max'])} sur {RI.auto(g['libelle'])} ({RI.auto(crit)}" + (f", {_cas(CH.CAS_LIBELLES.get(cas_g, cas_g))}" if cas_g else "")
                   + f"), {MODES_PHRASE[C.meth['mode']]}. " + porte)
            if res.get("a_verifier"):
                # (la valeur et la norme de la charge non prise sont dites avec les charges, colonne 1)
                txt += f" {ET.A_VERIFIER}{' ; '.join(x.split(' : ')[0] if x == CH.Q_NON_PRISE else RI.auto(x) for x in res['a_verifier'])}."
            if res.get("masse"):
                txt += f" Masse indicative de l'acier : {_fmt(res['masse'], 0)} kg."
        lignes = RI.envelopper(txt, S.f_b, 6.6, self.ms(S.ink), w - 16)
        h = 13 + 9 + (len(lignes) - 1) * 6.6 * 1.3 + 8          # (24/12/2026 : sans la ligne vide sous le texte ; le bloc ANCRAGE la prend)
        y0 = BAS
        d.box(x, y0, w, h, fill=mix(S.panel, "#FFFFFF", 0.3), stroke=col, lw=0.8, r=3)
        d.t(x + 8, y0 + h - 11, "CONCLUSION", S.f_v, 6.2, col, track=1.3)
        yy = y0 + h - 11 - 9
        for l in lignes:
            RI.dessiner(d, x + 8, yy, l, S.f_b, 6.6, S.ink, self.ms(S.ink))
            yy -= 6.6 * 1.3
        return h

    def construire(self, d, calcul_seul: bool = False):
        """La page 1, dans ``d`` ; rend ses débordements. ``calcul_seul`` : sans la première colonne (hypothèses, charges,
        dessins), la seule qui se tient à la place qu'on lui laisse (``colonnes_de_calcul``)."""
        S = self.S
        W = d.W
        top = self.bandeau(d)
        w1, w2, w3 = LARGEURS
        x1, x2, x3 = M, M + w1 + GAP, M + w1 + GAP + w2 + GAP
        for x in (x2, x3):
            d.line(x - GAP / 2, top, x - GAP / 2, BAS, S.rule, 0.45)
        f1, f2, f3 = Frame(x1, top, w1, BAS), Frame(x2, top, w2, BAS), Frame(x3, top, w3, BAS)
        if not calcul_seul:
            _colonne(self, d, f1, (1, 0))
        _colonne(self, d, f2, (1, 1))
        self.plan(d, f2, 1)
        hc = self.conclusion(d, x3, w3)
        f3.bottom = BAS + hc + 6
        _colonne(self, d, f3, (1, 2))
        self.plan(d, f3, 2)
        if calcul_seul:
            self.libres = {1: f2.room() - 14, 2: f3.room() - 14}
        legende = LEGENDE + (" · trait mixte : un angle du garde-corps." if any(m["coin"] for m in self.C.res["geometrie"].get("montants") or []) else ".")
        d.t(M, 20, d.fit(legende, S.f_b, 5.4, W - 2 * M), S.f_b, 5.4, S.mut)
        for rang, f in enumerate((f1, f2, f3)):
            if f.overflow() > 1.0:
                self.warnings.append(Debord(1, rang, f.x, f.overflow()))
        return self.warnings


CART_H = 40


class Methode:
    """Page 2 · DÉTAILS ET MÉTHODE."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0, echelle: Optional[float] = None, suite: Optional["Suite"] = None):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.suite = suite
        self.S = Encre()
        self.warnings: List[str] = []
        self.s = 6.3 * k
        self.echelle = echelle
        self.note1 = Note(calc, doc_meta, k)

    def titre(self, d, fr, txt):
        fr.down(1)
        self.note1.titre(d, fr, txt)
        fr.down(2)

    def paragraphe(self, d, fr, txt, col=None):
        self.note1.rp(d, fr, RI.auto(txt), size=self.s, col=col)
        fr.down(self.s * 0.5)

    def section(self, d, fr, sec):
        self.titre(d, fr, sec["titre"].upper())
        for p in sec["paragraphes"]:
            self.paragraphe(d, fr, p)

    def details_fixation(self, d, fr):
        C = self.C
        vues = [(k, C.vues[k]) for k in ("platine", "pied") if k in C.vues]
        if not vues:
            return
        lat = (C.res.get("fixation") or {}).get("type") == FX.LATERALE and C.systeme() == "montants"
        self.titre(d, fr, "DÉTAIL DE L'ANCRAGE — " + ("platine latérale : vue de face, coupe horizontale" if lat else
                                                   ", ".join(C.titres[k].lower().replace("coupe sur la fixation", "coupe") for k, _ in vues)))
        parts = {"platine": 0.46, "pied": 0.54} if len(vues) == 2 else {vues[0][0]: 1.0}
        larg = {k: (fr.w - 4 * (len(vues) - 1)) * parts[k] for k, _ in vues}
        finies = {k: C.vue(k, larg[k], HAUTEUR_DETAILS) for k, _ in vues}
        h = max(hv for _dv, hv in finies.values())
        fr.down(h + 1)
        x = fr.x
        for k, (dv, hv) in finies.items():
            peindre_scene(d, dv, x, fr.y + h - hv, larg[k], hv)        # calées en haut : les deux titres sur la même ligne
            x += larg[k] + 4
        fr.down(1)

    def table_montants(self, d, fr):
        C = self.C
        res = C.res
        liste = res.get("montants") or res.get("consoles") or []
        if not liste:
            return
        gouv = (res.get("montant") or res.get("console") or {}).get("nom")
        rows = []
        # (reliquat 42, D14) TOUS les montants : la coupe « [:16] » ne coupait rien sur la grille (12 au plus), mais un garde-corps
        # de 20 m en a 23 — une assertion à la place y aurait fait échouer la note ; le tableau grandit, la page de suite le
        # reçoit s'il le faut
        for v in liste:
            g = v["nom"] == gouv
            # (lot DH, étape 4, P9 — K4.4/K5.3b, reliquats 18 et 30) l'abscisse par la règle des mètres, la longueur tributaire
            # telle qu'elle se déduit des entraxes saisis, les efforts par l'écrivain de la vue des soudures
            rows.append([("lab", v["nom"] + (" · angle" if v["coin"] else ""), g), ("num", metres(v["x"] / 1000)), ("num", _trib(v["trib1"] + v["trib2"])),
                         ("num", AF.effort(v["P1"] / 1e3, 2) + (" + " + AF.effort(v["P2"] / 1e3, 2) if v["P2"] > 0 else "")), ("num", AF.effort(v["N"] / 1e3, 2)),
                         ("ref", _cas(CH.CAS_LIBELLES.get(v.get("cas_charge"), "")).replace("cas ", "")), ("eta", _pct(v["taux_max"]), v["taux_max"] <= 1.0, g)])
        note = None
        w = fr.w
        nom = "CONSOLE" if C.systeme() == "mur" else "MONTANT"
        cols = [(nom, w - 30 - 34 - 44 - 30 - 46 - 28, "left"), ("$x$ (m)", 30, "right"), ("$s_{trib}$ (mm)", 34, "right"), ("$P$ (kN)", 44, "right"), ("$N$ (kN)", 30, "right"),
                ("CAS", 46, "left"), ("η", 28, "right")]
        self.note1.s_tab, self.note1.lead = 5.8 * self.k, 7.8 * self.k
        self.note1.table(d, fr, f"{nom}S UN À UN — abscisse, longueur tributaire, charges, cas, taux", cols, rows, note)

    def soudure(self, d, fr):
        C = self.C
        s = (C.res.get("fixation") or {}).get("soudure")
        if not s:
            return
        g = s["res"].get("gouvernant") or {}
        meth_s = FOS.methode_du_point(s["res"], g) if g else ""
        lib_s = "vérification à l'ELS" if meth_s.startswith("els") else (FOS.TITRES[meth_s].split(" (")[0] if meth_s in FOS.TITRES else "vérification des cordons")
        self.titre(d, fr, "SOUDURE SUR LA PLATINE — " + lib_s)
        if C.vues_soudure and s["res"].get("config") != "C8":          # les cordons libres (platine latérale, section libre) : la vue est en colonne 1
            dv, h = C.vue_soudure(fr.w, 130.0)
            fr.down(h + 1)
            peindre_scene(d, dv, fr.x, fr.y, fr.w, h)
        fo = C.fo["soudure"]
        self.note1.s_txt = self.s * 0.97
        # (07/12/2026) le taux de la soudure s'écrit comme la carte des soudures : une décimale, deux si l'arrondi cachait le
        # passage de 100 % (relecture du moteur du 04/12 : « 100,0 % » à 99,96 % conforme comme à 100,04 % non conforme)
        self.note1.formules(d, fr, [("Groupe de cordons", fo["groupe"]), ("Point gouvernant", fo["point"]), ("Critère", fo["critere"])],
                            ecrire_taux=FOS.taux_texte)
        fr.down(3)

    def coupe(self, d, fr):
        """La coupe A-A (lot DH, étape 5, E2 : en page 2, où la colonne de la soudure lui laisse la place d'être lue)."""
        C = self.C
        if "coupe" not in C.vues:
            return
        geo = C.res["geometrie"]
        lat = (C.res.get("fixation") or {}).get("type") == FX.LATERALE and C.systeme() == "montants" and geo.get("montants")
        self.titre(d, fr, "COUPE A-A" + (" — platine latérale" if lat else " — sans montant" if not geo.get("montants") else ""))
        dv, h = C.vue("coupe", fr.w, min(max(fr.room() - 4, 120.0), HAUTEUR_COUPE))
        fr.down(h + 1)
        peindre_scene(d, dv, fr.x, fr.y, fr.w, h)

    def section_et_bibliotheque(self, d, fr):
        C = self.C
        role = C.role_principal()
        self.titre(d, fr, "SECTION DE L'ÉLÉMENT PRINCIPAL ET BIBLIOTHÈQUE")
        # (lot DH, étape 5, E2) la section À GAUCHE de son tableau : la hauteur gagnée agrandit le détail de l'ancrage
        haut, h = fr.y, 0.0
        wv = LARG_SECTION if "section" in C.vues else 0.0
        if wv:
            dv, h = C.vue("section", wv, 92.0)
            peindre_scene(d, dv, fr.x, haut - h - 3, wv, h)
        sec_cur = C.res.get("section_montant") or {}
        groupe = BI.groupe_de(sec_cur) if sec_cur else "creux"
        cur = sec_cur.get("nom")
        # (relecture du 24/12/2026) la section retenue, et celles que sa soudure accepte : la note n'en propose pas d'autre
        cands = [c for c in C.candidats(role, groupe) if c["soudable"] or c["section"]["nom"] == cur]
        best = ET.plus_leger(cands) if cands else None
        montres = [c for c in cands if c["taux"] <= 1.6][:9]
        if best and best not in montres:
            montres.append(best)
        rows = [[("lab", ecrite(c["section"]["nom"]), c["section"]["nom"] == cur), ("num", _fmt(c["section"]["masse"], 2)), ("eta", _pct(c["taux"]), c["taux"] <= 1.0, c["section"]["nom"] == cur, c["taux"])]
                for c in montres]
        ft = Frame(fr.x + wv + 8, haut, fr.w - wv - 8, fr.bottom) if wv else fr
        self.note1.s_tab, self.note1.lead = 5.8 * self.k, 7.8 * self.k
        if rows:
            cols = [("SECTION", ft.w - 34 - 58, "left"), ("kg/m", 34, "right"), ("η", 58, "right")]
            self.note1.table(d, ft, None, cols, rows)
        fr.down(max(h + 3, haut - ft.y) if wv else 0.0)
        if cands:
            fr.down(2)
            self.note1.rp(d, fr, f"{BI.GROUPES.get(groupe, groupe)} essayés comme {ET.ROLES[role]}, par masse croissante · le plus léger qui tient : {ecrite(best['section']['nom'])} (η {_pct(best['taux'])}) ; "
                          "la section retenue est en gras." if best else "Aucune section ≤ 15 kg/m ne tient.", size=self.s * 0.92, col=self.S.mut)

    @RT.en_zone("cartouche", lambda self, d, *a: (d.c, M, M, d.W - 2 * M, CART_H))   # (le relevé des gardes des notes)
    def cartouche(self, d):
        S, C, doc = self.S, self.C, self.doc
        W = d.W
        x0, y0, w, h = M, M, W - 2 * M, CART_H
        d.box(x0, y0, w, h, stroke=S.ink, lw=0.9)
        cas = C.cas
        ech = "—"
        if self.echelle:
            ech = "1:" + f"{2.8346 / self.echelle:.0f}"
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        m = C.meth
        lim = C.res["limites"]
        meth = MODES[m["mode"]] + (f" · $σ_{{adm}}$ = $f_y$/{EC.saisie(lim['coef'])} = {_fmt(lim['sigma'])} · $τ_{{adm}}$ {_fmt(lim['tau'])}" if m["mode"] == ME.ELS
                                   else f" · $γ_Q$ {EC.saisie(m.get('gamma_Q', 1.5))} · $γ_{{M0}}$ {EC.saisie(m.get('gamma_M0', 1))}")
        cw_gc = w * 0.28 - 12
        cases = [("CAS", cas["nom"], ident or "—", 0.18),
                 ("GARDE-CORPS", C.type_libelle(), C.geometrie_courte(
                     lambda t: RI.largeur(t, S.f_b, 6.2, self.note1.ms(S.ink)) <= cw_gc), 0.28),
                 ("MÉTHODE", meth, "flèche ≤ " + C.fleche_adm(court=True), 0.20),
                 ("ACIER", C.acier["nuance"], f"$f_y$ {EC.saisie(C.acier['fy'])} N/mm² · $f_u$ {EC.saisie(C.acier['fu'])}" if C.acier.get("fy") is not None else "—", 0.12),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.11),
                 # (lot DH, étape 4, P9 — reliquat 22, décision du bureau du 19/12/2026, D12 a) le libellé COURT dans sa case
                 # (« ÉCHELLE DE L'ÉLÉVATION » en sortait de 5,2 pt), ce qu'il mesure dit dessous
                 ("ÉCHELLE", ech + " (élévation)" if ech != "—" else ech, "A4 paysage", 0.11)]
        x = x0
        for i, (lab, l1, l2, part) in enumerate(cases):
            cw = w * part
            if i:
                d.line(x, y0 + 2, x, y0 + h - 2, S.rule, 0.6)
            # (le nom du cas et « projet · partie » : les champs LIBRES, déclarés — l'exception du cartouche ne vaut que
            #  pour eux ; une autre case, que le site compose, doit tenir ; chaque CASE est déclarée au relevé)
            with RT.zone("cartouche", d.c, x, y0, cw, h):
                d.t(x + 6, y0 + h - 10, lab, S.f_v, 5.4, S.mut, track=1.2)
                self.note1.rt(d, x + 6, y0 + h - 21, str(l1), 6.6, S.ink, font=CHARTE.GRAS, width=cw - 12, libre=i == 0)
                if l2:
                    self.note1.rt(d, x + 6, y0 + h - 32, str(l2), 6.2, S.ink, width=cw - 12, libre=i == 0)
            x += cw

    def construire(self, d):
        S = self.S
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, self.doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, TITRE + " · cas " + self.C.cas["nom"], S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, "DÉTAILS ET MÉTHODE", S.f_h, 13.5, S.ink)
        # les références sont une section de la colonne Méthode (en tête, la ligne se tronquait)
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        top = y - 6
        bas = M + CART_H + 10
        wc = (W - 2 * M - 2 * GAP) / 3.0
        frames = [Frame(M + i * (wc + GAP), top, wc, bas) for i in range(3)]
        for i in (1, 2):
            d.line(frames[i].x - GAP / 2, top, frames[i].x - GAP / 2, bas, S.rule, 0.45)
        for rang, f in enumerate(frames):
            _colonne(self, d, f, (2, rang))
        self.cartouche(d)
        for rang, f in enumerate(frames):
            if f.overflow() > 1.0:
                self.warnings.append(Debord(2, rang, f.x, f.overflow()))
        return self.warnings

    def methode(self, d, fr):
        """Les textes de MÉTHODE de la méthode choisie (``methode.py``), puis les références."""
        secs = MT.sections(self.C.meth["mode"], self.C.cas["fixation"].get("type", "platine"), bool(self.C.res["geometrie"].get("sans_montant")),
                           self.C.res["acier"]["nuance"],     # la nuance retenue (etat.verifier) : la référence de ses f_y
                           self.C.fleche_adm(methode=True))    # (K6.2) la limite SAISIE, pas celle du défaut
        for sec in secs + [{"titre": "Références", "paragraphes": [" · ".join(MT.REFERENCES)]}]:
            self.section(d, fr, sec)


class Suite:
    """Page 3 · SUITE : les blocs du bas d'une colonne des pages 1 et 2 qui ne tiennent pas, même en taille réduite.

    ``reports`` : les blocs qui partent, ``((page, rang), nom)`` (``mise_en_page`` les choisit). La page de suite a
    trois colonnes, comme la page 2 ; chaque colonne d'origine qui reporte en reçoit une (une quatrième s'empilerait
    dans la troisième), sous son titre « SUITE DE LA PAGE 1 · CALCUL ». Un bloc reporté est d'abord dessiné AU MOMENT
    où sa page l'aurait dessiné, sur un brouillon et dans sa colonne de suite : la numérotation des blocs suivants
    (« 3 · BARREAUX ») et sa hauteur sont celles qu'ils auraient eues. Puis il est redessiné en page 3, au même endroit,
    avec l'état de sa page tel qu'il était à ce moment-là (numéro, tailles) : le même dessin.

    (Pas d'objet de formulaire PDF pour le poser : reportlab n'y reporte pas les états graphiques — transparence —
    de la page, la visionneuse les ignore.)"""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float, reports, W: float, H: float):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.reports = set(reports)
        self.S = Encre()
        self.W, self.H = W, H
        self.top = H - M - 4 - 16 - 7 - 6           # l'en-tête de la page 2 (Methode.construire)
        self.bas = M + CART_H + 10
        self.wc = (W - 2 * M - 2 * GAP) / 3.0
        self.cadres: Dict = {}                      # (page, rang) d'origine → la colonne de la page 3
        self.ordre: List = []                       # les colonnes de la page 3, dans l'ordre (cadre, [colonnes d'origine])
        self.titres: List = []                      # (x, y, texte) des titres de colonne, posés en page 3
        self.blocs: List = []                       # (page, nom, état de la page, colonne, y de départ) à redessiner
        self.pages: set = set()                     # les pages d'origine des blocs posés (1, 2)
        self.brouillon = Doc(io.BytesIO(), (W, H))  # le dessin « au moment voulu », jeté
        self.warnings: List[str] = []

    def prend(self, cle, nom) -> bool:
        return (cle, nom) in self.reports

    def cadre(self, cle) -> Frame:
        if cle not in self.cadres:
            if len(self.ordre) < 3:
                i = len(self.ordre)
                fr = Frame(M + i * (self.wc + GAP), self.top, self.wc, self.bas)
                self.ordre.append(fr)
            else:
                fr = self.ordre[-1]
            self.cadres[cle] = fr
        return self.cadres[cle]

    def reporter(self, d, page, cle, noms, fr_origine):
        """Les blocs ``noms`` de la colonne ``cle`` dessinés sur le brouillon, dans la colonne de suite (pour les
        redessiner en page 3), et la mention « Suite p. 3 : … » au bas de la colonne d'origine. Un bloc vide (rien à
        dessiner) n'est ni posé ni nommé."""
        S = self.S
        fr = self.cadre(cle)
        poses = []
        for nom in noms:
            y0, min0 = fr.y, fr.min_y
            titre = not poses
            if titre:
                fr.down(12)                          # la place du titre de la colonne de suite
            yb = fr.y
            etat = _etat_page(page)
            getattr(page, nom)(self.brouillon, fr)
            if fr.y == yb:                           # rien dessiné : le bloc est vide
                fr.y, fr.min_y = y0, min0
                continue
            if titre:
                self.titres.append((fr.x, y0 - 8, f"SUITE DE LA PAGE {cle[0]} · {TITRES_PAGES[cle[0]].upper()}"))
                self.pages.add(cle[0])
            self.blocs.append((page, nom, etat, fr, yb))
            poses.append(nom)
        if poses:
            fr_origine.down(6.1 * self.k * 1.9)
            txt = "Suite p. 3 : " + ", ".join(NOMS_BLOCS[n] for n in poses) + "."
            d.t(fr_origine.x, fr_origine.y, d.fit(txt, S.f_b, 6.2 * self.k, fr_origine.w), S.f_b, 6.2 * self.k, S.acc)

    def utile(self) -> bool:
        """Vrai quand la page de suite a quelque chose à poser."""
        return bool(self.blocs)

    def construire(self, d, echelle: Optional[float]):
        S, C = self.S, self.C
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, self.doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, TITRE + " · cas " + C.cas["nom"], S.f_b, 7.6, S.mut, "right")
        y -= 16
        titre = f"SUITE DE LA PAGE {min(self.pages)}" if len(self.pages) == 1 else "SUITE DES PAGES 1 ET 2"
        d.t(M, y, titre, S.f_h, 13.5, S.ink)
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        for fr in self.ordre[1:]:
            d.line(fr.x - GAP / 2, self.top, fr.x - GAP / 2, self.bas, S.rule, 0.45)
        for x, yt, txt in self.titres:
            d.t(x, yt, txt, S.f_v, 5.6, S.mut, track=1.1)
        for page, nom, etat, fr, yb in self.blocs:
            # le même dessin que sur le brouillon : la page remise dans son état d'alors, la colonne au même endroit
            maintenant = _etat_page(page)
            _remettre(etat)
            f = Frame(fr.x, fr.top, fr.w, fr.bottom)
            f.y = f.min_y = yb
            getattr(page, nom)(d, f)
            _remettre(maintenant)
        Methode(C, self.doc, self.k, echelle).cartouche(d)
        for rang, fr in enumerate(self.ordre):
            if fr.overflow() > 1.0:
                self.warnings.append(Debord(3, rang, fr.x, fr.overflow()))
        return self.warnings


def colonnes_de_calcul(calc, doc_meta, k, reports=()) -> Tuple[List[str], Dict[int, float]]:
    """(débordements, place libre au bas de chacune) des colonnes 2 et 3 de la page 1, posées sur un brouillon, une fois par
    taille : une taille qui n'y tient pas se voit avant de composer les dessins, et la vue en plan y trouve sa place."""
    cle = ("colonnes", k, tuple(sorted(reports)))
    if cle not in calc._finies:
        brouillon = Doc(io.BytesIO(), A4L)
        brouillon.new_page(A4L)
        n = Note(calc, doc_meta, k, Suite(calc, doc_meta, k, reports, *A4L) if reports else None)
        calc._finies[cle] = (list(n.construire(brouillon, calcul_seul=True)), n.libres)
    return calc._finies[cle]


def poser(d, calc, doc_meta, k, reports=()) -> List[str]:
    """Les pages d'UN cas posées dans le document ``d`` (sans l'ouvrir ni l'enregistrer) : page 1, page 2, et la page
    de suite quand des blocs y partent (``reports``). Rend les débordements. Le site pose ainsi chaque garde-corps de
    sa note dans un seul document (api_web/note_cas.py)."""
    suite = Suite(calc, doc_meta, k, reports, *A4L) if reports else None
    d.new_page(A4L)
    n1 = Note(calc, doc_meta, k, suite)
    if ((1, 0), "dessins") not in reports:
        n1.libres = colonnes_de_calcul(calc, doc_meta, k, reports)[1]
    w = list(n1.construire(d))
    d.new_page(A4L)
    n2 = Methode(calc, doc_meta, k, n1.echelle, suite)
    w += n2.construire(d)
    if suite is not None and suite.utile():
        d.new_page(A4L)
        w += suite.construire(d, n1.echelle)
    return w


def _essai(calc, doc_meta, k, chemin, reports=()):
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    w = poser(d, calc, doc_meta, k, reports)
    d.save()
    return w


def mise_en_page(calc, doc_meta, chemin) -> Tuple[float, str, Tuple, List[str]]:
    """(k, nom de la taille, reports, débordements) : la taille normale, puis la réduite ; si une colonne déborde encore
    en taille réduite, le DERNIER bloc de chaque colonne qui déborde passe en page de suite, et ainsi de suite jusqu'à
    ce que tout tienne (ou qu'il n'y ait plus rien à reporter : les débordements restent, et le disent). Le fichier
    ``chemin`` garde la note retenue (le dernier essai)."""
    k, nom = VARIANTES[-1]
    warn: List[str] = []
    for i, (k, nom) in enumerate(VARIANTES):
        if i + 1 < len(VARIANTES) and colonnes_de_calcul(calc, doc_meta, k)[0]:
            continue
        warn = _essai(calc, doc_meta, k, chemin)
        if not warn:
            return k, nom, (), warn
    reports: List = []
    while warn:
        nouveaux = []
        for w in warn:
            cle = getattr(w, "colonne", None)
            if cle not in BLOCS:                    # la page de suite elle-même, ou un débordement sans colonne
                continue
            restent = [b for b in BLOCS[cle] if (cle, b) not in reports]
            if restent and (cle, restent[-1]) not in nouveaux:
                nouveaux.append((cle, restent[-1]))
        if not nouveaux:
            break
        reports += nouveaux
        warn = _essai(calc, doc_meta, k, chemin, tuple(reports))
    return k, nom, tuple(reports), warn


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """La note (bytes PDF) : page 1 de calcul, page 2 de détails et méthode, page 3 de suite si une colonne ne tient pas
    (``mise_en_page``). ``infos`` : nom_projet, partie, date, indice."""
    global derniers_avertissements, derniere_variante, derniers_reports
    cas = cas or ET.cas_actif(etat)
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul — garde-corps"
    calc = Calcul(etat, cas)
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_garde_corps_")
        os.close(fd)
    _k, retenue, reports, warn = mise_en_page(calc, doc_meta, chemin)
    derniers_avertissements = list(warn)
    derniere_variante = retenue
    derniers_reports = reports
    with open(chemin, "rb") as fh:
        return fh.read()


derniers_avertissements: List[str] = []
derniere_variante: Optional[str] = None
derniers_reports: Tuple = ()           # les blocs passés en page de suite par la dernière note : ((page, rang), nom)
