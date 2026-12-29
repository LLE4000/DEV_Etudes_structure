# -*- coding: utf-8 -*-
"""Note de calcul du joint par éclisses — A4 paysage, la charte des notes d'assemblage (palette Encre, bandeau de
statut, en-tête compact en trois lignes, dessins à gauche, calcul à droite, pied en deux lignes) :

- page 1 : bandeau (statut, η max, dimensionnante, taux par pièce, alertes), en-tête (objets · boulons · efforts),
  élévation et vue en plan, hypothèses ; un tableau par pièce (Ed / Rd / η / réf.), le tableau des combinaisons
  (N, V, M, effort des couvre-joints de chaque semelle, taux), le Tableau 3.3, la conclusion (statut, résistance du
  joint en flexion) ;
- page 2 : « EFFORTS DANS LES BOULONS » — l'effort de chaque boulon d'âme sur les éclisses (flèche à l'échelle, le
  plus chargé cerclé), l'effort de chaque couvre-joint, le tableau des efforts par boulon, la coupe ; à droite les
  formules et leurs substitutions numériques ;
- page 3 : « PLAN DE PRINCIPE » — élévation, vue(s) en plan et coupe à la même échelle normalisée, et le cartouche.

Le joint porte plus de vérifications qu'une attache articulée : les tableaux et les formules se POSENT colonne après
colonne (``_Flux``), et une page de suite s'ouvre quand une vérification obligatoire — la dimensionnante, une
vérification non satisfaite, la plus chargée de chaque pièce — n'a plus de place. Rien ne déborde, rien n'est coupé.

Le gabarit (bandeau, tableaux, bloc d'une formule, conclusion) est celui du plat d'âme, sous-classé ; le plan de
principe, celui des doubles cornières. Aucune valeur n'est recalculée ici.
"""
import io
import os
import tempfile
from datetime import datetime

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf.kit import Doc, Frame
from ndc_pdf import data as ndc_data
from acier.formats import F, pct, nb
from acier.js import N, js_str
from acier.bibliotheques import PERSO
from acier.assemblages.note_kit import empaqueter_au_mieux, SANS_TAUX
from . import schemas, synthese, formules, texte
from .entrees import VISSERIE_DEFAUT
from .notation import LEGENDE_REFERENCES, ligne_alerte, ref_courte, NOTATIONS as NOTATIONS_COURTES
from ..plat_ame import note as _np
from ..doubles_cornieres.rapport import peindre
from ..doubles_cornieres.note import PlanPrincipe, TEXTE_MM, GAP_VUES, _fmt_echelle
from acier.assemblages import ed_saisi as ES
from acier.assemblages import gamma_m1 as GM

A4L = landscape(A4)
M, BAS, GAP, LARG = _np.M, _np.BAS, _np.GAP, _np.LARG

TITRE = "Assemblage poutre–poutre — joint de continuité par éclisses boulonnées"
TITRE_EFFORTS = "EFFORTS DANS LES BOULONS · FORMULES"
TITRE_SUITE = "FORMULES (SUITE)"
# la note garde TOUTES les substitutions : elle ouvre une page plutôt que de les réduire à « formule, taux »
VARIANTE = "toutes"
# les tableaux des vérifications, dans l'ordre des pièces (``synthese.TABLES``)
TABLES = tuple(t[0] for t in synthese.TABLES)
# le tableau des efforts par boulon d'âme : au-delà, les plus chargés seulement (le dessin les montre tous)
BOULONS_MAXI = 16
LARGEUR_EFFORTS = 420          # la zone des efforts de la page 2 (dessin, tableau par boulon, coupe)
# les noms des pièces dans le BANDEAU (sept taux sur une ligne : les noms longs rognaient la vérification dimensionnante)
PIECES_BANDEAU = {"Boulons de semelle": "Boul. semelle", "Boulons d'âme": "Boul. âme"}
# Plan de principe : chaque cote une seule fois — les longueurs sur l'élévation, les largeurs sur la vue en plan, les
# épaisseurs sur la coupe
EXCLURE_ELEVATION = frozenset()
EXCLURE_PLAN = frozenset(k + "_" + X for k in ("e1b", "p1", "e1", "Lp") for X in "si")
EXCLURE_COUPE = frozenset([k + "_" + X for k in ("w", "bpe", "bpi") for X in "si"] + ["hp_w"])


class _Synthese:
    """La synthèse du joint pour la NOTE : celle de l'écran, les noms des pièces abrégés dans le bandeau."""
    court = staticmethod(synthese.court)
    lignes = staticmethod(synthese.lignes)
    titre_table = staticmethod(synthese.titre_table)

    @staticmethod
    def taux_par_element(R):
        return [(PIECES_BANDEAU.get(nom, nom), eta, ok, pire) for nom, eta, ok, pire in synthese.taux_par_element(R)]


def _prof(R):
    u = R.u
    if u.profil_P == PERSO:
        return "h " + ES.saisie(R.h_P, 0) + " b " + ES.saisie(R.b_P, 0) + " tw " + ES.saisie(R.tw_P, 1) + " tf " + ES.saisie(R.tf_P, 1)
    return str(u.profil_P)


def _plats(R, g):
    """« 1 × 280 × 15 ext. S235 · L 290 » : les couvre-joints d'une semelle, leur nuance, leur longueur déduite."""
    return texte.plats_semelle(g) + " " + str(R.u["nuance_" + g.K]) + " · L " + nb(g.Lp)


def _groupe(g):
    return js_str(g.nf) + " files × " + js_str(g.nr) + " rangées"


def lignes_entete(R):
    """L'en-tête compact : objets, boulons, efforts de la combinaison la plus chargée — pas de géométrie détaillée
    (elle est cotée sur le plan de principe)."""
    u, w, s, i = R.u, R.ame, R.grp.s, R.grp.i
    cj = ("Couvre-joints " + _plats(R, s)) if R.sym else ("Couvre-joints sup. " + _plats(R, s) + " · inf. " + _plats(R, i))
    l1 = ("Poutres " + _prof(R) + " " + str(u.nuance_P) + " · jeu " + nb(u.g_j) + " mm    |    " + cj
          + "    |    Éclisses 2 × " + nb(w.Lp) + " × " + nb(w.hp) + " × " + nb(w.tp) + " " + str(u.nuance_w))
    sem = ("Semelles " + _groupe(s)) if R.sym else ("Semelles sup. " + _groupe(s) + " · inf. " + _groupe(i))
    l2 = (js_str(R.n_boulons) + " boulons " + R.boulon + " " + str(u.classe_boulon) + " cat. " + str(u.cat) + " · trous Ø" + ES.saisie(R.d_0, 0)
          + "    |    " + sem + " par côté    |    Âme " + js_str(w.nr) + " rangées × " + js_str(w.nc) + " colonnes par côté")
    if not R.cas:
        return l1, l2, "Aucune combinaison d'efforts"
    c = R.cas[R.cas_gouv]
    l3 = ("NEd " + ES.saisie(c.N, 1) + " kN    |    VEd " + ES.saisie(c.V, 1) + " kN    |    MEd " + ES.saisie(c.M, 2) + " kNm"
          + ("    |    " + c.nom + " — la plus chargée de " + js_str(len(R.cas)) + " combinaisons" if len(R.cas) > 1 else ""))
    return l1, l2, l3


def segments_hypotheses(R):
    """Les SEGMENTS du bloc HYPOTHÈSES (charte du 31/10/2026, §11) : le partage des efforts entre semelles et âme, le
    moment des sections, les boulons précontraints, les coefficients — chaque segment écrit en entier, avec sa forme
    courte ; le kit (``note_kit.empaqueter``) les range en ≤ 3 lignes de ≤ 110 caractères."""
    u, w, b = R.u, R.ame, R.bras
    # le modèle est celui du guide ; F, l'effort des couvre-joints d'une semelle (``modele.effort_plats``), vient de l'équilibre
    # à l'axe du joint quand leur bras n'est pas h − tf ou que N ne se partage pas par moitié — le calcul écrit z, zsup et zinf
    semelles = ("modèle prudent : les semelles reprennent tout le moment (P398 §4.1)", "semelles : tout le moment (P398 §4.1)")
    if b.inegal and any(c.N for c in R.cas):
        seg = [semelles, "couvre-joints : F équilibre M et N à l'axe du joint (§2.5), zsup et zinf leurs distances à l'axe de la poutre"]
    elif b.court:
        seg = [semelles, "couvre-joints : F = ±M/z + N·(1 − Aw/A)/2, z leur bras à l'axe du joint (§2.5)"]
    else:
        seg = [tuple(x + ", F = ±M/(h − tf) + N·(1 − Aw/A)/2" for x in semelles)]
    # (la part de l'âme en RAPPORT, pas en « % » : la note sans les taux ne garde aucun pourcentage)
    seg += [("âme : V, Mw = M·Iw/I (Iw/I = " + F(R.kM_w, 3) + "), V·e (e = " + F(w.e, 1) + " mm) et N·Aw/A ; groupe élastique",
             "âme : V, Mw = M·Iw/I, V·e (e = " + F(w.e, 1) + " mm), N·Aw/A"),
            (("sections vérifiées à leur position (M + V·x)", "sections sous M + V·x") if str(u.opt_mx) == "Oui"
             else ("sections vérifiées sous le moment de l'axe du joint", "sections sous le moment de l'axe"))]
    if str(u.cat) != "A":
        seg.append("précontraints cat. " + str(u.cat) + " : μ " + ES.saisie(N(u.mu_s), 2) + " · ks " + ES.saisie(N(u.k_s), 2)
                   + " · γM3 " + ES.saisie(N(u.gamma_M3), 2))
    g = "γM0 " + ES.saisie(N(u.gamma_M0), 2) + " · " + GM.texte(u.gamma_M1) + " · γM2 " + ES.saisie(N(u.gamma_M2), 2)
    if abs(N(u.gamma_M2) - N(u.gamma_M2n)) > 1e-9:
        seg.append((g + " (boulons) · γM2,net " + ES.saisie(N(u.gamma_M2n), 2) + " (sections nettes)", g + " · γM2,net " + ES.saisie(N(u.gamma_M2n), 2)))
    else:
        seg.append((g + " (boulons, sections nettes)", g))
    return seg


def lignes_hypotheses(R):
    """Trois lignes de ≤ 110 caractères ; une de plus quand les cas se cumulent : la note s'imprime toujours."""
    return empaqueter_au_mieux(segments_hypotheses(R), n_max=3, larg=110)


def phrase_resistance(R):
    """La résistance du joint en flexion et son classement (EN 1993-1-8 §5.2.3), SANS pourcentage : la phrase vaut
    aussi pour la note sans les taux."""
    cl = R.get("classe")
    if not cl:
        return ""
    if not cl.get("defini", True):
        # (reliquat 14) le cas que le moteur nomme, sans classement
        return " Résistance du joint en flexion : " + cl.non_defini + " — joint " + cl.nom + " (§5.2.3)."
    signe = "≥" if cl.pleine else "<"
    return (" Résistance du joint en flexion : Mj,Rd = " + F(cl.Mj, 1) + " kNm " + signe + " Mpl,Rd = " + F(cl.Mpl, 1)
            + " kNm — joint " + cl.nom + " (§5.2.3).")


def boulons_du_tableau(c):
    """(les boulons d'âme que le tableau imprime, leur nombre total) pour la combinaison ``c`` : tous dans l'ordre du
    dessin, ou les ``BOULONS_MAXI`` plus chargés quand le groupe est grand."""
    tab = list(c.tab)
    if len(tab) <= BOULONS_MAXI:
        return tab, len(tab)
    return sorted(tab, key=lambda b: -b["f"])[:BOULONS_MAXI], len(tab)


class _Flux:
    """La pose des blocs, colonne après colonne et page après page. Un BLOC est une fonction ``(d, cadre)`` qui se
    dessine en descendant le curseur du cadre ; sa hauteur se MESURE en le dessinant sur un document de brouillon
    (``Note.mesurer``) — la mise en page n'a pas d'arithmétique à elle. ``dessiner=False`` : la pose est simulée (les
    curseurs descendent, rien n'est tracé), pour choisir ce qui tient avant de l'imprimer."""

    def __init__(self, note, d, cadres, page_suite, dessiner=True):
        self.note, self.d, self.cadres, self.page_suite, self.dessiner = note, d, list(cadres), page_suite, dessiner
        self.i, self.pages = 0, 0

    def _suivant(self):
        self.i += 1
        if self.i >= len(self.cadres):
            self.cadres += self.page_suite(self.d if self.dessiner else None)
            self.pages += 1

    def poser(self, cle, bloc):
        """Pose ``bloc`` dans le premier cadre où il tient (une page de suite s'ouvre au besoin). Un bloc plus haut
        qu'une colonne entière est posé en tête de colonne et signalé (``note.warnings``)."""
        while True:
            fr = self.cadres[self.i]
            h = self.note.mesurer(cle, bloc, fr.w)
            if h <= 0:
                return
            entier = fr.y >= fr.top - 0.5
            if fr.fits(h) or (entier and h > fr.top - fr.bottom):
                if not fr.fits(h) and self.dessiner:
                    self.note.warnings.append("bloc " + str(cle) + " plus haut que sa colonne")
                if self.dessiner:
                    bloc(self.d, fr)
                else:
                    fr.down(h)
                return
            self._suivant()


class Note(_np.Note):
    """Les pages de calcul : le gabarit de la famille (bandeau, tableaux, bloc d'une formule, conclusion — classe du
    plat d'âme) avec le titre, la synthèse, les schémas, l'en-tête et les hypothèses de CET assemblage, et une pose
    en flux sur autant de pages qu'il en faut."""
    TITRE_NOTE = TITRE
    SYN = _Synthese
    SCH = schemas
    FORM = formules
    PIECES_A_LA_LIGNE = True           # jusqu'à sept pièces au bandeau : elles ne coupent pas la phrase du verdict
    NORME = "(γM1 : ANB belge)"
    LEGENDE = LEGENDE_REFERENCES
    REF = staticmethod(ref_courte)
    NOTATIONS = NOTATIONS_COURTES

    def __init__(self, R, doc_meta, variante=VARIANTE):
        super().__init__(R, doc_meta, variante)
        self._brouillon, self._hauteurs = None, {}

    def entete(self, R):
        return lignes_entete(R)

    def hypotheses(self, R):
        return lignes_hypotheses(R)

    def alerte(self, a, R):
        return ligne_alerte(a, R)

    def suite_conclusion(self, R):
        return phrase_resistance(R)

    def libelle_formule(self, c):
        """Le titre du bloc d'une vérification : sa PIÈCE d'abord (« Rupture de bloc » existe pour trois pièces)."""
        return c.grp + " · " + super().libelle_formule(c)

    # ------------------------------------------------------------- mesure
    def mesurer(self, cle, bloc, largeur):
        """La hauteur du ``bloc`` dans une colonne de ``largeur`` : il est dessiné sur un document de brouillon, jamais
        enregistré, et le curseur dit de combien il est descendu (gardé en mémoire par clé et largeur)."""
        k = (cle, round(largeur, 1))
        if k not in self._hauteurs:
            if self._brouillon is None:
                self._brouillon = Doc(io.BytesIO(), A4L)
                self._brouillon.new_page(A4L)
            fr = Frame(0, 0, largeur, -1e9)
            bloc(self._brouillon, fr)
            self._hauteurs[k] = -fr.y
        return self._hauteurs[k]

    # ------------------------------------------------------------- blocs
    def bloc_table(self, cle):
        def bloc(d, fr):
            w = fr.w
            wl = round(0.36 * w)
            self.table_simple(d, fr, cle, (wl, 34, 46, 26, w - wl - 106))
        return bloc

    def bloc_combinaisons(self, d, fr):
        """Les combinaisons : leurs efforts à l'axe du joint, l'effort des couvre-joints de chaque semelle, le boulon d'âme
        le plus chargé et le taux de la combinaison."""
        R = self.R
        if not R.cas:
            return
        w = fr.w
        cols = [("Combinaison", w - 216, "left"), ("N", 28, "right"), ("V", 30, "right"), ("M", 32, "right"),
                ("F sup.", 34, "right"), ("F inf.", 34, "right"), ("Fb âme", 30, "right"), ("η", 28, "right")]
        lignes = []
        for i, c in enumerate(R.cas):
            gov = i == R.cas_gouv
            lignes.append([("lab", c.nom, "gov" if gov else ""), ("num", ES.saisie(c.N, 1)), ("num", ES.saisie(c.V, 1)), ("num", ES.saisie(c.M, 2)),
                           ("num", F(c.F_s, 1)), ("num", F(c.F_i, 1)), ("num", F(c.Fb, 1)),
                           ("eta", pct(c.eta, 0), c.eta <= 1 + 1e-9, gov)])
        self.table(d, fr, "COMBINAISONS — EFFORTS À L'AXE DU JOINT (kN, kNm)", cols, lignes)

    def bloc_pinces(self, d, fr):
        self.table_pinces(d, fr)

    def bloc_titre_formules(self, d, fr):
        self.titre(d, fr, "FORMULES ET SUBSTITUTIONS NUMÉRIQUES")
        fr.down(2)

    def bloc_formule(self, c):
        def bloc(d, fr):
            lignes, _h = self._bloc_formules(d, c, fr.w)
            self.dessiner_formule(d, fr, c, lignes)
        return bloc

    # ------------------------------------------------------------- pages
    def _colonnes(self, d):
        """(abscisses, largeurs) des trois colonnes de la famille."""
        w1, w2 = LARG[0], LARG[1]
        w3 = d.W - 2 * M - w1 - w2 - 2 * GAP
        return (M, M + w1 + GAP, M + w1 + GAP + w2 + GAP), (w1, w2, w3)

    def _pied(self, d):
        S = self.S
        d.t(M, 24, d.fit(self.LEGENDE, S.f_b, 5.6, d.W - 2 * M), S.f_b, 5.6, S.mut)
        d.t(M, 16.5, d.fit(self.NOTATIONS, S.f_b, 5.6, d.W - 2 * M), S.f_b, 5.6, S.mut)

    def _tete_suite(self, d, titre):
        """L'en-tête d'une page de suite : le bureau, le titre de la note avec sa date et son indice (une page
        détachée se reconnaît : celles des autres notes les portent toutes), le titre de la page, l'identité."""
        S, doc, u = self.S, self.doc, self.R.u
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, self.TITRE_NOTE + " · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, titre, S.f_h, 13.5, S.ink)
        ident = " · ".join(str(x) for x in (doc.get("projet") or u.id_projet, doc.get("partie") or u.id_rep) if x)
        if ident:
            d.t(W - M, y, ident, S.f_b, 8, S.ink, "right")
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        return y - 4

    def _haut_suite(self):
        return A4L[1] - M - 4 - 16 - 7 - 4

    def tableau_boulons(self, d, fr, c):
        """L'effort de chaque boulon d'âme sur les éclisses, pour la combinaison ``c`` (signé : x vers la droite, z
        vers le bas) ; le plus chargé en gras."""
        S = self.S
        tab, n = boulons_du_tableau(c)
        if not tab:
            return
        pire = max(tab, key=lambda b: b["f"])
        w = fr.w
        cols = [("Boulon (rangée / colonne)", w - 114, "left"), ("Fx", 36, "right"), ("Fz", 36, "right"), ("F", 42, "right")]
        lignes = [[("lab", ("à gauche" if b["cote"] < 0 else "à droite") + " · " + js_str(b["i"]) + " / " + js_str(b["j"]),
                    "gov" if b is pire else ""), ("num", F(b["fx"], 1)), ("num", F(b["fz"], 1)), ("num", F(b["f"], 1))] for b in tab]
        self.table(d, fr, "EFFORT PAR BOULON D'ÂME (kN)", cols, lignes)
        note = ("Effort du boulon sur les éclisses ; x vers la droite, z vers le bas ; colonne 1 : la plus proche du joint."
                + (" Les " + js_str(len(tab)) + " plus chargés de " + js_str(n) + "." if n > len(tab) else ""))
        for l in d.wrap(note, S.f_b, 5.6, w):
            fr.down(7)
            d.t(fr.x, fr.y, l, S.f_b, 5.6, S.mut)

    def zone_efforts(self, d, x, top, largeur):
        """La zone de gauche de la page 2 : le dessin des efforts de la combinaison la plus chargée, puis, côte à côte,
        le tableau des efforts par boulon d'âme et la coupe."""
        R, sch = self.R, self.SCH
        fr = Frame(x, top, largeur, BAS)
        opt = sch.options_rapport()
        self.titre(d, fr, "EFFORTS DANS LES BOULONS ET LES COUVRE-JOINTS (kN)")
        vue = sch.efforts(R, opt)
        he = min(0.52 * fr.room(), largeur * vue.viewbox[3] / vue.viewbox[2] + 6)
        fr.down(he)
        peindre(d, vue, fr.x, fr.y, fr.w, he - 2)
        wg = (largeur - GAP) / 2
        fg, fd = Frame(x, fr.y, wg, BAS), Frame(x + wg + GAP, fr.y, wg, BAS)
        if R.cas:
            self.tableau_boulons(d, fg, R.cas[R.cas_gouv])
        self.titre(d, fd, "COUPE")
        hc = min(fd.room(), 1.15 * wg)
        if hc > 60:
            fd.down(hc)
            peindre(d, sch.coupe(R, opt), fd.x, fd.y, fd.w, hc - 2)
        for f in (fg, fd):
            if f.overflow() > 1.0:
                self.warnings.append(f"efforts, colonne {f.x:.0f} : {f.overflow():.0f} pt")

    def page_efforts(self, d):
        """La page 2 : les efforts à gauche ; à droite, la colonne où le flux continue (les formules)."""
        haut = self._haut_suite()
        xd = M + LARGEUR_EFFORTS + GAP
        wd = A4L[0] - M - xd
        if d is not None:
            d.new_page(A4L)
            top = self._tete_suite(d, TITRE_EFFORTS)
            d.line(xd - GAP / 2, top, xd - GAP / 2, BAS, self.S.rule, 0.45)
            self.zone_efforts(d, M, top, LARGEUR_EFFORTS)
            self._pied(d)
        return [Frame(xd, haut, wd, BAS)]

    def page_suite(self, d):
        """Une page de suite : trois colonnes égales."""
        haut = self._haut_suite()
        w = (A4L[0] - 2 * M - 2 * GAP) / 3
        xs = [M + i * (w + GAP) for i in range(3)]
        if d is not None:
            d.new_page(A4L)
            top = self._tete_suite(d, TITRE_SUITE)
            for x in xs[1:]:
                d.line(x - GAP / 2, top, x - GAP / 2, BAS, self.S.rule, 0.45)
            self._pied(d)
        return [Frame(x, haut, w, BAS) for x in xs]

    # ------------------------------------------------------------- composition
    def _poser_tout(self, d, cadres, retenues, dessiner):
        """Pose les tableaux puis les formules ``retenues`` ; rend le nombre de pages de calcul utilisées. La page des
        efforts s'ouvre toujours : le flux y arrive quand la page 1 est pleine, ou avec les formules."""
        R = self.R
        etat = dict(efforts=False)

        def suite(dd):
            if not etat["efforts"]:
                etat["efforts"] = True
                return self.page_efforts(dd)
            return self.page_suite(dd)

        flux = _Flux(self, d, cadres, suite, dessiner)
        for cle in TABLES:
            flux.poser(("table", cle), self.bloc_table(cle))
        flux.poser("combinaisons", self.bloc_combinaisons)
        flux.poser("pinces", self.bloc_pinces)
        if not etat["efforts"]:                    # les formules commencent sur la page des efforts
            flux.i = len(flux.cadres) - 1
            flux._suivant()
        if retenues:
            # (le titre n'est jamais laissé seul en pied de colonne : il se pose avec la première formule)
            premier = retenues[0]

            def tete(dd, fr, c=premier):
                self.bloc_titre_formules(dd, fr)
                self.bloc_formule(c)(dd, fr)
            flux.poser(("formules", premier.key), tete)
            for c in retenues[1:]:
                flux.poser(("formule", c.key), self.bloc_formule(c))
        return 1 + flux.pages

    def construire(self, d):
        S, R = self.S, self.R
        top = self.bandeau(d)
        xs, (w1, w2, w3) = self._colonnes(d)
        for x in xs[1:]:
            d.line(x - GAP / 2, top, x - GAP / 2, BAS, S.rule, 0.45)
        f1 = Frame(xs[0], top, w1, BAS)
        self.colonne_dessins(d, f1)
        hc = self.conclusion(d, xs[2], w3)
        self._pied(d)
        if f1.overflow() > 1.0:
            self.warnings.append(f"colonne {f1.x:.0f} : {f1.overflow():.0f} pt")

        def cadres():
            return [Frame(xs[1], top, w2, BAS), Frame(xs[2], top, w3, BAS + hc + 6)]

        # les formules : les OBLIGATOIRES toujours (la dimensionnante, les non satisfaites, la plus chargée de chaque
        # pièce) ; les autres tant qu'elles n'ouvrent pas une page de plus — dans l'ordre des pièces
        ordre = [c for c in R.checks if c.active]
        oblig = _np._obligatoires(R, self.SYN)
        retenues = [c for c in ordre if c in oblig]
        pages = self._poser_tout(None, cadres(), retenues, False)
        for c in [c for c in _np._priorite(R, self.SYN) if c not in oblig]:
            essai = [x for x in ordre if x in retenues or x is c]
            if self._poser_tout(None, cadres(), essai, False) <= pages:
                retenues = essai
        self._poser_tout(d, cadres(), retenues, True)
        self.formules_imprimees = [c.key for c in retenues]
        return self.warnings


# ------------------------------------------------- dernière page : plan de principe
class PlanPrincipeEC(PlanPrincipe):
    """Le plan de principe du joint : mêmes échelles normalisées et même cartouche que les autres assemblages — seules
    les VUES et les cases du cartouche sont propres au joint. Quand les deux semelles diffèrent, la feuille porte
    QUATRE vues (un plan par semelle)."""

    def __init__(self, R, doc_meta):
        super().__init__(R, doc_meta)
        self.titre = TITRE

    def _vues(self, dnm):
        f = TEXTE_MM * dnm
        R, fab = self.R, schemas.options_fabrication
        v = [("ÉLÉVATION", schemas.elevation(R, fab(EXCLURE_ELEVATION, f)))]
        if R.sym:
            v.append(("VUE EN PLAN — COUVRE-JOINT D'UNE SEMELLE", schemas.plan(R, fab(EXCLURE_PLAN, f), "s")))
        else:
            v += [("VUE EN PLAN — SEMELLE SUPÉRIEURE", schemas.plan(R, fab(EXCLURE_PLAN, f), "s")),
                  ("VUE EN PLAN — SEMELLE INFÉRIEURE", schemas.plan(R, fab(EXCLURE_PLAN, f), "i"))]
        v.append(("COUPE", schemas.coupe(R, fab(EXCLURE_COUPE, f))))
        return v

    def _dispositions(self, t, zw, zh):
        if len(t) == 3:
            return super()._dispositions(t, zw, zh)
        (w0, h0), (w1, h1), (w2, h2), (w3, h3) = t      # élévation, plan supérieur, plan inférieur, coupe
        g, out = GAP_VUES, []

        def centre(nom, wt, ht, slots):
            if wt <= zw and ht <= zh:
                dx, dy = (zw - wt) / 2, (zh - ht) / 2
                out.append((nom, [(i, x + dx, y + dy) for i, x, y in slots]))

        l1, l2 = w0 + g + w3, w1 + g + w2
        hh, hb, wt = max(h0, h3), max(h1, h2), max(l1, l2)
        centre("élévation et coupe en tête, plans dessous", wt, hh + g + hb,
               [(0, (wt - l1) / 2, (hh - h0) / 2), (3, (wt - l1) / 2 + w0 + g, (hh - h3) / 2),
                (1, (wt - l2) / 2, hh + g + (hb - h1) / 2), (2, (wt - l2) / 2 + w1 + g, hh + g + (hb - h2) / 2)])
        cw, hg = max(w0, w1, w2), h0 + g + h1 + g + h2
        centre("élévation et plans à gauche, coupe à droite", cw + g + w3, max(hg, h3),
               [(0, (cw - w0) / 2, 0), (1, (cw - w1) / 2, h0 + g), (2, (cw - w2) / 2, h0 + g + h1 + g),
                (3, cw + g, (max(hg, h3) - h3) / 2)])
        l2, hb = w1 + g + w2 + g + w3, max(h1, h2, h3)
        wt = max(w0, l2)
        centre("élévation en tête, plans et coupe dessous", wt, h0 + g + hb,
               [(0, (wt - w0) / 2, 0), (1, (wt - l2) / 2, h0 + g + (hb - h1) / 2), (2, (wt - l2) / 2 + w1 + g, h0 + g + (hb - h2) / 2),
                (3, (wt - l2) / 2 + w1 + g + w2 + g, h0 + g + (hb - h3) / 2)])
        return out

    def _cartouche(self, d, dnm):
        R, doc = self.R, self.doc
        u, w, s, i = R.u, R.ame, R.grp.s, R.grp.i
        vis = "par boulon : " + (str(doc.get("visserie") or "").strip() or VISSERIE_DEFAUT)
        # (le rédacteur saisi est porté au cartouche — charte du 31/10/2026, §6 ; un champ vide n'est pas imprimé)
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), u.id_red) if x)
        cases = [("ASSEMBLAGE", "Poutre–poutre – joint par éclisses", ident or "—", 0.16),
                 ("POUTRES", _prof(R) + " " + str(u.nuance_P), "jeu " + nb(u.g_j) + " mm", 0.105),
                 ("COUVRE-JOINTS", ("" if R.sym else "sup. ") + _plats(R, s), "" if R.sym else "inf. " + _plats(R, i), 0.19),
                 ("ÉCLISSES D'ÂME", "2 × " + nb(w.Lp) + " × " + nb(w.hp) + " × " + nb(w.tp), str(u.nuance_w), 0.12),
                 ("FIXATIONS", js_str(R.n_boulons) + " boulons " + R.boulon + " " + str(u.classe_boulon) + " – trous Ø" + ES.saisie(R.d_0, 0)
                  + " – cat. " + str(u.cat), vis, 0.21),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.10),
                 ("ÉCHELLE", _fmt_echelle(dnm), self.papier, 0.115)]
        self._peindre_cartouche(d, cases)


def generer_note(R, infos=None, chemin=None):
    """La note (bytes) : les pages de calcul (une de plus quand les vérifications obligatoires le demandent), puis le
    « PLAN DE PRINCIPE »."""
    global derniers_avertissements, derniere_variante, derniere_echelle, derniere_disposition, dernieres_pages
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul"
    doc_meta["visserie"] = infos.get("visserie", "")
    doc_meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))          # la note sans les taux (note_kit)
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_eclisses_")
        os.close(fd)
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A4L)
    n1 = Note(R, doc_meta)
    warn = list(n1.construire(d))
    dernieres_pages = d.n
    d.new_page(A4L)
    pp = PlanPrincipeEC(R, doc_meta)
    warn += pp.construire(d)
    d.save()
    derniere_variante = VARIANTE
    derniers_avertissements = warn
    derniere_echelle = getattr(pp, "echelle", None)
    derniere_disposition = getattr(pp, "disposition", None)
    with open(chemin, "rb") as fh:
        return fh.read()


derniers_avertissements = []
derniere_variante = None
derniere_echelle = None
derniere_disposition = None
dernieres_pages = 0
