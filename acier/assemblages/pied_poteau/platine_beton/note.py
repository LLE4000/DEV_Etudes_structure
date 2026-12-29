# -*- coding: utf-8 -*-
"""Note de calcul du pied de poteau — DEUX pages A4 paysage, la charte de la
famille (palette Encre, bandeau statut, en-tête compact en trois lignes,
trois colonnes, pied en deux lignes) :

- page 1 : bandeau (statut, η max, dimensionnante, taux par élément,
  alertes), en-tête (poteau · platine · massif ; tiges · mortier · cordons ;
  efforts), colonne 1 = vue en plan avec la RÉPARTITION, coupe A-A, domaine
  (Mx, My) et hypothèses, colonnes 2 et 3 = tableaux par élément (Ed / Rd /
  η / réf.), pince de la platine, formules des vérifications essentielles,
  conclusion ;
- page 2 : « PLAN DE PRINCIPE » — coupe A-A, vue en plan et coupe B-B à la
  même échelle normalisée (PlanPrincipe du module doubles cornières), avec
  le cartouche de CET assemblage.
"""


from acier.formats import F, nb
from acier.js import N, js_str
from . import schemas, synthese
from .entrees import VISSERIE_DEFAUT, OUI, ancrage_txt, TYPE_CROSSE, TYPE_ETA
from .notation import ligne_alerte, ref_courte
from ...poutre_poutre.plat_ame import note as _np
from ...poutre_poutre.doubles_cornieres.note import PlanPrincipe, TEXTE_MM, _fmt_echelle
from acier.assemblages import ed_saisi as ES

TITRE = "Pied de poteau — platine sur béton (N + Mx + My)"
def lignes_entete(R):
    """L'en-tête compact : objets, attaches, efforts — la géométrie détaillée
    est cotée sur le plan de principe."""
    u = R.u
    l1 = ("Poteau " + R.nom_c + " " + str(u.nuance_c)
          + "    |    Platine " + nb(N(u.bp_u)) + "×" + nb(N(u.lp_u)) + "×" + nb(N(u.tp_u)) + " " + str(u.nuance_pl)
          + "    |    Massif " + nb(N(u.bc_u)) + "×" + nb(N(u.lc_u)) + "×" + nb(N(u.hc_u)) + " "
          + str(u.beton) + (" fissuré" if u.fiss == OUI else " non fissuré"))
    l2 = ("Tiges " + js_str(R.n_t) + " × " + str(u.ancr) + " " + str(u.classe_boulon) + " (" + js_str(int(u.n_ax)) + " files × "
          + js_str(int(u.n_ay)) + " rangées, " + nb(N(u.w_x)) + " × " + nb(N(u.w_y)) + ") · "
          + ancrage_txt(u, True) + " · hef " + ES.saisie(u.hef, 0)
          + "    |    Mortier " + ES.saisie(u.t_g, 0) + " mm, " + ES.saisie(u.f_g, 0) + " MPa"
          + "    |    Cordons a " + ES.saisie(u.a_w, 0))
    l3 = ("NEd " + ES.saisie(u.N_Ed, 1) + " kN    |    Mx,Ed " + ES.saisie(u.Mx_Ed, 1) + " kNm    |    My,Ed " + ES.saisie(u.My_Ed, 1)
          + " kNm    |    Vx,Ed " + ES.saisie(u.Vx_Ed, 1) + " kN    |    Vy,Ed " + ES.saisie(u.Vy_Ed, 1) + " kN"
          + ("    |    TEd " + ES.saisie(u.T_Ed, 2) + " kNm" if N(u.T_Ed) else ""))
    return l1, l2, l3


def segments_hypotheses(R):
    """Les SEGMENTS du bloc HYPOTHÈSES (charte du 31/10/2026, §11) : le
    périmètre ; l'aire efficace (c, Aeff, fjd, βj) et ΣT de la platine
    rigide ; le niveau du verdict, le type de tiges, les coefficients —
    chaque segment écrit en entier, avec sa forme courte quand il en a une ;
    le kit (``note_kit.empaqueter``) les range en ≤ 3 lignes de ≤ 110
    caractères. Gardés parce qu'ils ne vivent nulle part ailleurs sur la
    page : Aeff et ΣT. Retirés parce que déjà sur la page : C et pmax (vue en
    plan, table Béton d'appui), les taux des niveaux 1 et 2 (lignes fc1 / fc2),
    Sj,ini et son seuil (alerte « rig » sous le bandeau). Perte assumée :
    √(Ac1/Ac0) (Paramètres retenus à l'écran, export texte)."""
    u = R.u
    bj = "2/3" if abs(R.beta_j - 2 / 3) < 1e-9 else F(R.beta_j, 2)
    perim = ("périmètre EN 1993-1-8 : platine, tiges, poteau, cordons, appui fjd ; béton d'ancrage EN 1992-4 en "
             "information" if R.perim_ec3 else
             "périmètre complet : EN 1993-1-8 et EN 1992-4, béton d'ancrage dans le verdict")
    aire = "c = " + F(R.c, 0) + " mm, Aeff = " + F(R.A_eff / 100, 0) + " cm², fjd = " + F(R.fjd, 1) + " MPa"
    tiges = {TYPE_CROSSE: "tiges à crosse (adhérence)", TYPE_ETA: "tiges scellées (ETA)"}.get(
        u.typ_a, "tiges coulées (ψM,N = 1)")
    return [perim,
            ("aire efficace EC3 §6.2.5 : " + aire + " (βj " + bj + ")", "aire efficace §6.2.5 : " + aire),
            "platine rigide, ΣT = " + F(R.T_tot, 0) + " kN",
            "verdict niveau 1",
            tiges,
            "γM0 " + ES.saisie(N(u.gamma_M0), 2) + " · γM2 " + ES.saisie(N(u.gamma_M2), 2) + " · γc " + ES.saisie(N(u.gamma_c), 2) + " · γMc "
            + ES.saisie(N(u.gamma_Mc), 2)]


class Note(_np.Note):
    """Page 1 : la mise en page de la famille (bandeau, colonnes, tableaux,
    formules, conclusion — classe du plat d'âme) avec le titre, la synthèse,
    les schémas, l'en-tête, les hypothèses, les tableaux et les références
    courtes de CET assemblage."""
    TITRE_NOTE = TITRE
    SYN = synthese
    REF = staticmethod(ref_courte)

    def entete(self, R):
        return lignes_entete(R)

    def alerte(self, a, R):
        return ligne_alerte(a, R)


# ------------------------------------------------- page 2 : plan de principe
class PlanPrincipePB(PlanPrincipe):
    """Le plan de principe du pied : mêmes échelles normalisées, mêmes
    dispositions et même cartouche que les assemblages poutre–poutre — seules
    les VUES (coupe A-A, vue en plan, coupe B-B) et les cases du cartouche
    sont propres à cet assemblage."""

    def __init__(self, R, doc_meta):
        super().__init__(R, doc_meta)
        self.titre = TITRE

    def _vues(self, dnm):
        f = TEXTE_MM * dnm
        R = self.R
        return [("COUPE A-A", schemas.coupe_aa(R, schemas.options_fabrication(schemas.EXCLURE_AA, f))),
                ("VUE EN PLAN", schemas.plan(R, schemas.options_fabrication(schemas.EXCLURE_PLAN, f))),
                ("COUPE B-B", schemas.coupe_bb(R, schemas.options_fabrication(schemas.EXCLURE_BB, f)))]

    def _cartouche(self, d, dnm):
        R, doc = self.R, self.doc
        u = R.u
        fix = ("Tiges " + js_str(R.n_t) + " × " + str(u.ancr) + " " + str(u.classe_boulon) + " – trous Ø" + F(R.d0, 0)
               + " – " + js_str(int(u.n_ax)) + " × " + js_str(int(u.n_ay)) + " (" + nb(N(u.w_x)) + " × "
               + nb(N(u.w_y)) + ") · " + ancrage_txt(u, True) + " · hef " + ES.saisie(u.hef, 0))
        vis = "par tige : " + (str(doc.get("visserie") or "").strip() or VISSERIE_DEFAUT)
        # Le rédacteur saisi (id_red) est porté au cartouche — un champ saisi et jamais lu était un
        # défaut (charte du 31/10/2026, amendement 3) ; un champ vide n'est pas imprimé.
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), u.get("id_red")) if x)
        cases = [("ASSEMBLAGE", "Pied de poteau – platine sur béton", ident or "—", 0.185),
                 ("POTEAU · MASSIF", R.nom_c + " " + str(u.nuance_c),
                  "massif " + nb(N(u.bc_u)) + "×" + nb(N(u.lc_u)) + "×" + nb(N(u.hc_u)) + " " + str(u.beton), 0.165),
                 ("PLATINE", nb(N(u.bp_u)) + "×" + nb(N(u.lp_u)) + "×" + nb(N(u.tp_u)) + " " + str(u.nuance_pl),
                  "mortier " + ES.saisie(u.t_g, 0) + " mm · cordons a " + ES.saisie(u.a_w, 0), 0.165),
                 ("TIGES D'ANCRAGE", fix, vis, 0.27),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.10),
                 ("ÉCHELLE", _fmt_echelle(dnm), self.papier, 0.115)]
        self._peindre_cartouche(d, cases)      # (le cartouche du gabarit : acier/note_a3/cartouche.py)

