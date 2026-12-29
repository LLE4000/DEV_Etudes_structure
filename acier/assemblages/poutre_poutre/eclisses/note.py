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

from reportlab.lib.pagesizes import A4, landscape

from acier.formats import F, nb
from acier.js import N, js_str
from acier.bibliotheques import PERSO
from acier.assemblages.note_kit import empaqueter_au_mieux
from . import schemas, synthese, texte
from .entrees import VISSERIE_DEFAUT
from .notation import ligne_alerte, ref_courte
from ..plat_ame import note as _np
from ..doubles_cornieres.note import PlanPrincipe, TEXTE_MM, GAP_VUES, _fmt_echelle
from acier.assemblages import ed_saisi as ES
from acier.assemblages import gamma_m1 as GM

A4L = landscape(A4)

TITRE = "Assemblage poutre–poutre — joint de continuité par éclisses boulonnées"
# la note garde TOUTES les substitutions : elle ouvre une page plutôt que de les réduire à « formule, taux »
VARIANTE = "toutes"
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


class Note(_np.Note):
    """Les pages de calcul : le gabarit de la famille (bandeau, tableaux, bloc d'une formule, conclusion — classe du
    plat d'âme) avec le titre, la synthèse, les schémas, l'en-tête et les hypothèses de CET assemblage, et une pose
    en flux sur autant de pages qu'il en faut."""
    TITRE_NOTE = TITRE
    SYN = _Synthese
    PIECES_A_LA_LIGNE = True           # jusqu'à sept pièces au bandeau : elles ne coupent pas la phrase du verdict
    REF = staticmethod(ref_courte)

    def __init__(self, R, doc_meta, variante=VARIANTE):
        super().__init__(R, doc_meta, variante)
        self._brouillon, self._hauteurs = None, {}

    def entete(self, R):
        return lignes_entete(R)

    def alerte(self, a, R):
        return ligne_alerte(a, R)

    def suite_conclusion(self, R):
        return phrase_resistance(R)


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

