# -*- coding: utf-8 -*-
"""Note de calcul du CALCUL MANUEL de la platine — DEUX pages A4 paysage, la
charte de la famille (classe de mise en page du plat d'âme) :

- page 1 : bandeau (statut, épaisseur requise, taux par élément, alertes),
  en-tête (platine · éléments soudés · massif ; boulons · mortier · cordons ;
  efforts), colonne 1 = vue en plan (répartition, bras de levier, bande
  comprimée), coupe A-A, hypothèses ; colonne 2 = platine (épaisseur requise
  et ses quatre critères) suivie du CALCUL À LA MAIN (boulon par boulon,
  section par section, bande comprimée, trous, épaisseur requise), trous ;
  colonne 3 = tiges et appui en information, pinces, formules, conclusion ;
- page 2 : « PLAN DE PRINCIPE » — coupe A-A, vue en plan avec la chaîne des
  perçages depuis les bords, coupe B-B, à la même échelle normalisée, avec le
  cartouche de CET assemblage.
"""


from acier.formats import F, nb
from acier.js import N, js_str
from acier.assemblages import gamma_m1 as GM
from acier.assemblages.note_kit import empaqueter_au_mieux
from . import schemas, synthese
from . import elements as EL
from . import moteur as MO
from ..entrees import VISSERIE_DEFAUT, ancrage_txt
from ..notation import ligne_alerte, ref_courte
from ....poutre_poutre.plat_ame import note as _np
from ....poutre_poutre.doubles_cornieres.note import PlanPrincipe, TEXTE_MM, _fmt_echelle
from acier.assemblages import ed_saisi as ES

TITRE = "Platine sur béton — calcul manuel de la platine"
def lignes_entete(R):
    u = R.u
    l1 = ("Platine " + nb(N(u.bp_u)) + "×" + nb(N(u.lp_u)) + "×" + nb(N(u.tp_u)) + " " + str(u.nuance_pl)
          + "    |    " + " + ".join(EL.nom(e) + " en (" + ES.saisie(e["x"]) + " ; " + ES.saisie(e["y"]) + ")" + (" tourné" if e["rot"] else "")
                                     for e in R.elems)
          + ("    |    " + js_str(len(R.raid)) + " raidisseur(s)" if R.raid else "")
          + "    |    Massif " + nb(N(u.bc_u)) + "×" + nb(N(u.lc_u)) + "×" + nb(N(u.hc_u)) + " " + str(u.beton))
    l2 = ("Boulons " + js_str(R.n_t) + " × " + str(u.ancr) + " " + str(u.classe_boulon) + " : "
          + ", ".join("(" + ES.saisie(t["x"]) + " ; " + ES.saisie(t["y"]) + ")" for t in R.tiges)
          + " · " + ancrage_txt(u, True) + " · hef " + ES.saisie(u.hef, 0)
          + "    |    Mortier " + ES.saisie(u.t_g, 0) + " mm    |    Cordons a " + ES.saisie(u.a_w, 1).replace(",0", ""))
    l3 = ("NEd " + ES.saisie(u.N_Ed, 1) + " kN    |    Mx,Ed " + ES.saisie(u.Mx_Ed, 1) + " kNm    |    My,Ed " + ES.saisie(u.My_Ed, 1)
          + " kNm    |    Vx,Ed " + ES.saisie(u.Vx_Ed, 1) + " kN    |    Vy,Ed " + ES.saisie(u.Vy_Ed, 1) + " kN"
          + ("    |    TEd " + ES.saisie(u.T_Ed, 2) + " kNm" if N(u.T_Ed) else "")
          + ("    |    en (" + F(R.xN, 0) + " ; " + F(R.yN, 0) + ")" if abs(R.xN) + abs(R.yN) > 1e-9 else ""))
    return l1, l2, l3


def segments_hypotheses(R):
    """Les SEGMENTS du bloc HYPOTHÈSES (charte du 31/10/2026, §11) : modèle et
    critère, appui ; platine rigide (kc, kb), bras et cordon déduit ; plafond
    de leff, information, coefficients — chaque segment écrit en entier, avec
    sa forme courte quand il en a une ; le kit (``note_kit.empaqueter``) les
    range en ≤ 3 lignes de ≤ 110 caractères. Gardés parce qu'ils ne vivent
    nulle part ailleurs sur la page : kc / kb, le cordon déduit, leff ≤ L/2 + m.
    Retirés parce que déjà sur la page : C, pmax, fjd, ΣT (vue en plan, table
    Appui), b = min(platine ; L + 2m) et la console comprimée (table « LE
    CALCUL À LA MAIN », onglet Méthode)."""
    u = R.u
    crit = ("critère élastique (Von Mises ≤ fy/γM0)" if R.elastique
            else "critère plastique EN 1993-1-8 (Mpl, console élastique)")
    if R.plein:
        appui = appui_court = "appui : toute la platine (rigide)"
    else:
        appui_court = "appui : bande c = " + F(R.c, 0) + " mm"
        appui = appui_court + " (EC3 §6.2.5)"
    tete = "calcul manuel — " + crit + " ; "
    return [(tete + appui, tete + appui_court),
            "platine rigide, lit sans traction (kc " + F(R.k_c, 0) + " N/mm³, kb " + F(R.k_b / 1e3, 0) + " kN/mm)",
            "bras m à l'appui, cordon " + F(R.cord, 1) + " mm déduit",
            "leff ≤ L/2 + m",
            "tiges, appui : information",
            "γM0 " + ES.saisie(N(u.gamma_M0), 2) + GM.mention("gamma_M0", u.gamma_M0) + " · γM2 " + ES.saisie(N(u.gamma_M2), 2) + " · γc " + ES.saisie(N(u.gamma_c), 2)
            + " (αcc " + ES.saisie(N(u.a_cc), 2) + ")"]


def lignes_hypotheses(R):
    """Trois lignes de ≤ 110 caractères ; une ligne
    de plus quand plusieurs cas se cumulent (défaut D1 du dossier de contrôle,
    lot de clôture du 27/11/2026) : la note s'imprime toujours."""
    return empaqueter_au_mieux(segments_hypotheses(R), n_max=3, larg=110)


def _avis_fjd_range(R):
    """L'avis « pression sous la platine > fjd » (fjd_info, avec ses chiffres) quand la ligne de l'hypothèse prudente
    sur l'appui le porte (moteur.hypothese_appui non vide) ; None sinon. Une source pour la ligne et pour les alertes du
    bandeau : l'appui n'y est dit qu'une fois, en plus de la raison du verdict."""
    if not MO.hypothese_appui(R):
        return None
    return next((a for a in R.alerts if a.id == "fjd_info" and a.why), None)


class Note(_np.Note):
    TITRE_NOTE = TITRE
    SYN = synthese
    REF = staticmethod(ref_courte)

    def entete(self, R):
        return lignes_entete(R)

    def alerte(self, a, R):
        return ligne_alerte(a, R)

    def lignes_a_verifier(self, R):
        # l'hypothèse prudente sur l'appui fjd (moteur.HORS_VERDICT), quand elle change le résultat ; l'avis « pression
        # > fjd » (fjd_info) y est rangé avec ses chiffres : une ligne au lieu de deux (alertes_bandeau le retire)
        h = MO.hypothese_appui(R)
        if not h:
            return []
        a = _avis_fjd_range(R)
        return [h[:-1] + " ; " + a.why + "." if a is not None else h]

    def alertes_bandeau(self, R):
        a = _avis_fjd_range(R)
        return [x for x in R.alerts if x is not a]


# ------------------------------------------------- page 2 : plan de principe
class PlanPrincipeMan(PlanPrincipe):
    def __init__(self, R, doc_meta):
        super().__init__(R, doc_meta)
        self.titre = TITRE

    def _vues(self, dnm):
        f = TEXTE_MM * dnm
        R = self.R
        return [("COUPE A-A", schemas.coupe_aa(R, schemas.options_fabrication(R, schemas.EXCLURE_AA, f))),
                ("VUE EN PLAN", schemas.plan(R, schemas.options_fabrication(R, schemas.EXCLURE_PLAN, f))),
                ("COUPE B-B", schemas.coupe_bb(R, schemas.options_fabrication(R, schemas.EXCLURE_BB, f)))]

    def _cartouche(self, d, dnm):
        R, doc = self.R, self.doc
        u = R.u
        # La 1re ligne mesurait 273 pt pour 168 : coupée d'un « … », elle perdait l'ancrage et hef (relecture des
        # notes finales du 01/11/2026). L'ancrage et hef restent en 1re ligne ; « perçages cotés depuis les bords »,
        # que la vue en plan montre déjà, passe APRÈS la visserie (saisie) : si la 2e ligne est trop longue, c'est
        # lui qui se coupe.
        fix = ("Boulons " + js_str(R.n_t) + " × " + str(u.ancr) + " " + str(u.classe_boulon) + " – trous Ø" + F(R.d0, 0)
               + " · " + ancrage_txt(u, True) + " · hef " + ES.saisie(u.hef, 0))
        vis = ("par boulon : " + (str(doc.get("visserie") or "").strip() or VISSERIE_DEFAUT)
               + " · perçages cotés depuis les bords")
        # Le rédacteur saisi (id_red) est porté au cartouche — un champ saisi et jamais lu était un
        # défaut (charte du 31/10/2026, amendement 3) ; un champ vide n'est pas imprimé.
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), u.get("id_red")) if x)
        # (lot DH, étape 4, Traitement — le motif « signe moins au trait d'union », T2) les positions SAISIES des éléments et
        # des tiges, telles que saisies et avec le signe « − » (« HEA 200 (−60 ; 0) », avant « (-60 ; 0) »), comme l'écran
        elems = " + ".join(EL.nom(e) + " (" + ES.saisie(e["x"]) + " ; " + ES.saisie(e["y"]) + ")" for e in R.elems)
        raid = (js_str(len(R.raid)) + " raidisseur(s) " + ", ".join(F(r["L"], 0) + "×" + F(r["t"], 0) for r in R.raid)) if R.raid \
            else "sans raidisseur"
        cases = [("ASSEMBLAGE", "Platine sur béton – calcul manuel", ident or "—", 0.17),
                 ("ÉLÉMENTS SOUDÉS", elems, raid, 0.20),
                 ("PLATINE · MASSIF", nb(N(u.bp_u)) + "×" + nb(N(u.lp_u)) + "×" + nb(N(u.tp_u)) + " " + str(u.nuance_pl),
                  "massif " + nb(N(u.bc_u)) + "×" + nb(N(u.lc_u)) + "×" + nb(N(u.hc_u)) + " " + str(u.beton)
                  + " · mortier " + ES.saisie(u.t_g, 0) + " · a " + ES.saisie(u.a_w, 1).replace(",0", ""), 0.19),
                 ("BOULONS", fix, vis, 0.225),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.10),
                 ("ÉCHELLE", _fmt_echelle(dnm), self.papier, 0.115)]
        self._peindre_cartouche(d, cases)      # (le cartouche du gabarit : acier/note_a3/cartouche.py)

