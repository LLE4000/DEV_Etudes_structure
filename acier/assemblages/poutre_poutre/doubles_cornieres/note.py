# -*- coding: utf-8 -*-
"""Note de calcul d'UNE page A4 paysage — la note du bouton « 📄 Générer PDF ».

Même charte que les notes béton (``ndc_pdf``, palette 01_encre, Poppins /
Carlito, chip d'état, encadré de verdict), mêmes primitives ; le corps de
texte n'est jamais réduit sous celui des notes béton (6,0 pt). La page se lit
à trois niveaux :

- 5 secondes  : le bandeau — statut, taux maximal, vérification
                dimensionnante, taux par élément, alertes ;
- 30 secondes : les tableaux par élément physique — boulons, cornières
                (matrice aile A · aile B · max), poutre portée, poutre
                porteuse, cordons, pinces et entraxes (Tableau 3.3) ;
- contrôle    : formules et substitutions numériques (``formules.py``,
                testées), hypothèses, dessins cotés.

Disposition : bandeau + une ligne de données, puis trois colonnes — dessins
et hypothèses ; boulons, cornières, cordons ; poutres, pinces, conclusion —
les formules occupant la place restante en flux. Une boucle d'ajustement
réduit le nombre de formules imprimées (toutes les essentielles → une par
élément → la dimensionnante et les non vérifiées), jamais les tableaux ni
le corps de texte. Le rapport détaillé (``rapport.py``, trois pages) reste
disponible dans l'onglet Note.

Rien n'est recalculé ici : tout vient de ``R``.
"""
import os
import tempfile
from datetime import datetime

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf.kit import Doc, Frame, chip, mix
from ndc_pdf.styles import Encre
from ndc_pdf import data as ndc_data
from ndc_pdf import charte as CHARTE
from acier.formats import F, pct
from acier.js import N
from acier.bibliotheques import PERSO
from acier.js import js_str, mx
from acier.assemblages.note_kit import empaqueter_au_mieux, coefficients, MSB, SANS_TAUX, sans_taux, verdict, masquer_taux, segment_maintien, fmt_echelle
from acier.note_a3.cartouche import peindre_cartouche
from . import schemas, synthese, formules
from .notation import ec, ligne_alerte, LEGENDE_REFERENCES, NOTATIONS as NOTATIONS_COURTES
from .rapport import peindre, peindre_echelle
from acier.assemblages import ed_saisi as ES
from acier.assemblages.synthese_commune import refs_fusionnees
from acier.assemblages import une_rangee as UR
from acier.profiles.designation import ecrite

A4L = landscape(A4)
M = 22                     # marge
BAS = 40                   # bas du corps (au-dessus du pied de page)
GAP = 12
LARG = (210, 262, None)    # colonnes 1 et 2 ; la 3ᵉ prend le reste
S_TAB, S_TAB_H, S_REF, S_FORM, S_DATA = CHARTE.ASM_TABLEAU, CHARTE.ASM_ENTETE, CHARTE.ASM_REFERENCE, CHARTE.ASM_FORMULE, CHARTE.ASM_DONNEES
LEAD_TAB = 8.8

TITRE = "Assemblage poutre–poutre — doubles cornières d'âme"
PINCES_COURT = {"S_e1c": "S – e1 cornière (mini)", "S_e2c": "S – e2 cornière, aile B", "S_e1b": "S – e1,b âme portée",
                "S_he": "S – he âme portée", "S_e2b": "S – e2,b âme portée", "S_p1": "S – p1", "S_p2": "S – p2",
                "P_e1c": "P – e1 cornière (mini)", "P_e2c": "P – e2 cornière, aile A", "P_p1": "P – p1", "P_p2": "P – p2"}

# Variantes d'ajustement des formules : lignes imprimées par vérification —
# toutes ; la première (résistance) et la dernière (taux) ; le taux seul. La
# sélection des vérifications est gloutonne par priorité (voir ``_priorite``).
VARIANTES = ("toutes", "extremes", "eta")


# ------------------------------------------------------------- contenu
def _prof(R, X):
    u = R.u
    if u["profil_" + X] == PERSO:
        return ("h " + ES.saisie(R["h_" + X], 0) + " b " + ES.saisie(R["b_" + X], 0) + " tw " + ES.saisie(R["tw_" + X], 1)
                + " tf " + ES.saisie(R["tf_" + X], 1))
    return u["profil_" + X]


def lignes_entete(R):
    """L'en-tête compact : deux lignes d'objets, puis la ligne des efforts.
    Pas de géométrie détaillée ici — elle est cotée sur le plan de principe
    (page 2)."""
    u = R.u
    grugee = bool(N(u.d_nt) or N(u.d_nb))
    l1 = ("Principale " + _prof(R, "P") + " " + u.nuance_P
          + "    |    Secondaire " + _prof(R, "S") + " " + u.nuance_S + (" · grugée" if grugee else "")
          + "    |    Cornières 2 × " + ecrite(R.corn_txt) + " " + u.nuance_C)
    if R.bolt_S or R.bolt_P:
        b = ("Boulons " + R.boulon + " " + u.classe_boulon + " cat. " + u.cat + " · trous Ø" + ES.saisie(R.d_0, 0)
             + (" surdim." if R.k_trou != 1 else ""))
    else:
        b = "Cornières soudées"
    l2 = (b + "    |    Groupe S " + (js_str(R.n1_S) + " × " + js_str(R.n2_S) if R.bolt_S
                                      else "soudé, a " + ES.saisie(N(u.a_S), 0))
          + "    |    Groupe P " + ("2 × (" + js_str(R.n1_P) + " × " + js_str(R.n2_P) + ")" if R.bolt_P
                                    else "soudé, a " + ES.saisie(N(u.a_P), 0)))
    l3 = ("VEd " + ES.saisie(u.V_Ed, 1) + " kN    |    NEd " + ES.saisie(u.N_Ed, 1) + " kN    |    HEd "
          + ES.saisie(u.H_Ed, 1) + " kN    |    MEd " + ES.saisie(u.M_Ed, 2) + " kNm")
    return l1, l2, l3


def segments_hypotheses(R):
    """Les SEGMENTS du bloc HYPOTHÈSES (charte du 31/10/2026, §11) : modèle
    articulé et excentricité z ; groupe S (MS) ou cordons B ; groupe P
    (cisaillement centré, k·Fv,Rd, ou MP) ou cordons A ; grugeage ;
    coefficients — chaque segment écrit en entier, avec sa forme courte
    quand il en a une ; le kit (``note_kit.empaqueter``) les range en ≤ 3
    lignes de ≤ 110 caractères. Retirés parce que déjà sur la page : Ip,S,
    FRd, Fv,Rd, Fb,Rd (formules et tableaux). « z = … mm » et « MS = VEd·z +
    |MEd| = … kNm » n'y sont écrits qu'une fois. L'export texte et le rapport
    détaillé gardent leurs propres lignes (``texte.lignes_hypotheses``)."""
    u = R.u
    ms = "MS = VEd·z + |MEd| = " + F(R.M_S, 2) + " kNm"
    mp = "MP = " + F(R.M_P, 2) + " kNm"
    seg = ["articulé : rotule à la face de l'âme porteuse (MSB P5 §4.2.1.1)", "z = " + F(R.zeff, 1) + " mm",
           ("groupe S : " + ms) if R.bolt_S else ("cordons B : " + ms + ", Leff totale (§4.5.1)")]
    if R.bolt_P:
        if R.M_P > 0:
            seg.append("groupe P : " + mp + " par cornière (MSB P5 §4.2.1.2)")
        else:
            k = ES.saisie(N(u.k_rot), 2) + "·Fv,Rd (MSB P5 §4.2.1.2)"
            seg.append(("groupe P : cisaillement centré, " + k, "groupe P centré, " + k, "groupe P : " + k))
    elif R.M_P > 0:
        seg.append(("cordons A : " + mp + " par cornière, Leff totale (§4.5.1)", "cordons A : " + mp + ", Leff totale (§4.5.1)"))
    else:
        seg.append("cordons A : centrés, Leff totale (§4.5.1)")
    if R.cas_g > 0:
        seg.append(("grugeage : flexion de la section réduite (MSB P5 §4.2.4)", "grugeage : section réduite (MSB P5 §4.2.4)",
                    "grugeage (MSB P5 §4.2.4)"))
    suffixe = " · γM3 " + ES.saisie(N(u.gamma_M3), 2) if u.cat != "A" else ""
    seg.append(tuple(f + suffixe for f in coefficients("γM0 " + ES.saisie(N(u.gamma_M0), 2) + " · γM2 " + ES.saisie(N(u.gamma_M2), 2),
                                                       N(u.gamma_M2), N(u.gamma_M2n))))
    # L19 : la poutre grugée maintenue au déversement — en DERNIER : c'est lui que le kit raccourcit d'abord
    s_ = segment_maintien(R.cas_g > 0 and str(u.lt_ok) == "Oui")
    if s_:
        seg.append(s_)
    return seg


def lignes_hypotheses(R):
    """Trois lignes de ≤ 110 caractères, « MSB P5 » une fois par ligne si possible ; une ligne
    de plus quand plusieurs cas se cumulent (défaut D1 du dossier de contrôle,
    lot de clôture du 27/11/2026) : la note s'imprime toujours."""
    return empaqueter_au_mieux(segments_hypotheses(R), n_max=3, larg=110, une_fois=MSB)


def _priorite(R):
    """Les vérifications candidates aux formules, par priorité : la
    dimensionnante, les non vérifiées, la plus sollicitée de chaque élément,
    puis les autres essentielles (ordre du moteur)."""
    act = [c for c in R.checks if c.active]
    ordre = []
    if R.gov:
        ordre.append(R.gov)
    ordre += [c for c in act if not c.ok]
    ordre += [pire for _, _, _, pire in synthese.taux_par_element(R)]
    ordre += [c for c in act if c.ess]
    vus = []
    for c in ordre:
        if c not in vus:
            vus.append(c)
    return vus


def _obligatoires(R):
    """Ce qui doit tenir : dimensionnante, non vérifiées, une par élément."""
    n = (1 if R.gov else 0) + sum(1 for c in R.checks if c.active and not c.ok) + len(synthese.taux_par_element(R))
    return _priorite(R)[:n]


# ------------------------------------------------------------- dessin
class Note:
    """Compose la page ; ``warnings`` = débordements (vide si tout tient)."""
    # les décimales des taux PAR ÉLÉMENT du bandeau : aucune dans la note A4 ; une dans la note A3 (décision du
    # propriétaire du 10/12/2026 : les taux gardent une décimale — acier/assemblages/note_a3_textes.py)
    DECIMALES_ELEMENTS = 0

    def taux(self, eta, nd, ok=True):
        """Un taux du bandeau : ``pct`` dans la note A4 ; la note A3 met le sien (la règle de l'écran du site,
        acier/assemblages/note_a3_textes.py)."""
        return pct(eta, nd)

    def texte_libre(self, txt):
        """Une alerte du bandeau, telle quelle dans la note A4 ; la note A3 SANS les taux y écrit un seuil en
        fraction (« HEd > 0,1·VEd », acier/assemblages/note_a3_textes.py)."""
        return txt

    def __init__(self, R, doc_meta, variante):
        self.R = R; self.doc = doc_meta; self.mode_lignes = variante
        self.S = Encre(); self.warnings = []; self.formules_imprimees = []
        # la note SANS les taux (``note_kit.sans_taux`` : option de l'écran du site) — Ed, Rd et les verdicts restent
        self.sans_taux = sans_taux(doc_meta)

    # --- briques
    def titre(self, d, fr, txt):
        S = self.S
        fr.down(10)
        d.t(fr.x, fr.y, txt, S.f_v, 6.2, S.acc, track=1.3)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def table(self, d, fr, titre, cols, lignes):
        """``cols`` = [(entête, largeur, alignement)] ; ``lignes`` = listes
        de cellules ``(style, texte[, couleur])`` — style : lab, num, ref,
        eta ; une cellule texte se replie (lab, ref) ou se cale (num)."""
        S = self.S
        self.titre(d, fr, titre)
        fr.down(8)
        xs = []
        x = fr.x
        for ent, w, al in cols:
            xs.append(x)
            # capitales latines seulement : « η » reste « η »
            # (note SANS les taux : la colonne η dit « OK » / « NON OK », sans titre — comme celle des pinces)
            if not (self.sans_taux and ent in ("η", "max")):
                d.t(x + (w - 3 if al == "right" else 0), fr.y, ent.upper() if ent != "η" else ent, S.f_b, S_TAB_H, S.mut, al)
            x += w
        fr.down(2.5)
        d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.5)
        for cells in lignes:
            # hauteur de la ligne : la cellule la plus repliée
            rendus = []
            n_max = 1
            for (ent, w, al), cell in zip(cols, cells):
                style, txt = cell[0], cell[1]
                if self.sans_taux and style == "lab":
                    txt = masquer_taux(txt)        # (un taux écrit dans un libellé : les tableaux « calcul à la main »)
                if style in ("lab", "ref"):
                    size = S_REF if style == "ref" else S_TAB
                    ls = d.wrap(txt, S.f_b, size, w - 4)
                    n_max = max(n_max, len(ls))
                    rendus.append((style, ls, cell))
                else:
                    rendus.append((style, [txt], cell))
            h = LEAD_TAB * n_max + 1.2
            fr.down(LEAD_TAB - 1.8)
            y = fr.y
            for (ent, w, al), (style, ls, cell), xx in zip(cols, rendus, xs):
                if style == "lab":
                    f = S.f_b if not (len(cell) > 2 and cell[2] == "gov") else CHARTE.GRAS
                    for i, l in enumerate(ls):
                        d.t(xx, y - i * LEAD_TAB, l, f, S_TAB, S.ink)
                elif style == "ref":
                    for i, l in enumerate(ls):
                        d.t(xx, y - i * LEAD_TAB, l, S.f_b, S_REF, S.mut)
                elif style == "num":
                    d.t(xx + w - 3, y, ls[0], S.f_b, S_TAB, S.ink, "right")
                elif style == "eta":
                    ok, gov = cell[2], (len(cell) > 3 and cell[3])
                    d.t(xx + w - 3, y, verdict(ok) if self.sans_taux else ls[0], CHARTE.GRAS if (gov or not ok) else S.f_b,
                        S_TAB, S.ok if ok else S.ko, "right")
                elif style == "st":
                    ok = cell[2]
                    d.t(xx + w - 3, y, ls[0], CHARTE.GRAS, S_TAB, S.ok if ok else S.ko, "right")
                elif style == "txt":
                    d.t(xx, y, d.fit(ls[0], S.f_b, S_TAB, w - 4), S.f_b, S_TAB, S.ink)
            fr.down(h - (LEAD_TAB - 1.8))
            d.line(fr.x, fr.y + 1.5, fr.x1, fr.y + 1.5, mix(S.rule, S.ink, 0.06), 0.4)
        fr.down(2)

    # --- crochets du bandeau (la note A3 les remplace : le taux et la dimensionnante de l'ASSEMBLAGE, règle de
    # l'écran du site, et les alertes rangées dans sa conclusion — acier/assemblages/note_a3_textes.page)
    def taux_assemblage(self):
        R = self.R
        return self.taux(R.eta_max, 1, bool(R.gov.ok) if R.gov else bool(R.verified))

    def dimensionnant(self):
        R = self.R
        return synthese.court(R.gov) + " (" + synthese.lignes_ref(R.gov) + ")"

    def alertes_bandeau(self, R):
        return list(R.alerts)

    def alerte(self, a, R):
        return ligne_alerte(a, R)

    def lignes_a_verifier(self, R):
        return []

    def entete(self, R):
        return lignes_entete(R)

    # --- bandeau
    def bandeau(self, d):
        S, R, doc = self.S, self.R, self.doc
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut, "right")
        y -= 15
        d.t(M, y, TITRE, S.f_h, 12.5, S.ink)
        u = R.u
        ident = " · ".join(str(x) for x in (doc.get("projet") or u.id_projet, doc.get("partie") or u.id_rep, u.id_red) if x)
        if ident:
            d.t(W - M, y, ident, S.f_b, 8, S.ink, "right")
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        # statut · taux maximal · dimensionnante ··· taux par élément
        y -= 15
        etat_ok = R.verified
        # « À VÉRIFIER » (ocre, lot de clôture du 27/11/2026) : une raison nommée par le moteur reste à justifier
        # (``R.a_verifier``) ; jamais « VÉRIFIÉ » en vert dans ce cas
        a_verif = bool(etat_ok and R.get("a_verifier"))
        col_etat = S.att if a_verif else (S.ok if etat_ok else S.ko)
        w = chip(d, M, y - 3.2, "À VÉRIFIER" if a_verif else ("VÉRIFIÉ" if etat_ok else "NON VÉRIFIÉ"), S.f_v, 6.6,
                 "#FFFFFF", col_etat)
        x = M + w + 8
        if not self.sans_taux:
            t1 = "η max " + self.taux_assemblage()
            d.t(x, y, t1, CHARTE.GRAS, 8.6, col_etat)
            x += d.w(t1, CHARTE.GRAS, 8.6) + 5
        t2 = (("" if self.sans_taux else "— ") + "dimensionnant : " + self.dimensionnant()) if R.gov else ""
        if not R.geo_ok:
            t2 += " · géométrie non valide"
        if not R.dist_ok:
            t2 += " · Tableau 3.3 non conforme"
        if a_verif:
            t2 += " · à vérifier : " + R.a_verifier
        elif R.verified and (R.reserve or R.alerts):
            t2 += " · sous réserve des points signalés"
        pieces = []
        for nom, eta, ok, _ in ([] if self.sans_taux else synthese.taux_par_element(R)):
            pieces.append((nom + " ", S.f_b, S.ink)); pieces.append((self.taux(eta, self.DECIMALES_ELEMENTS, ok), CHARTE.GRAS, S.ok if ok else S.ko))
            pieces.append(("   ", S.f_b, S.ink))
        wt = sum(d.w(t, f, 8) for t, f, _ in pieces)
        xr = W - M - wt
        d.t(x, y, d.fit(self.texte_libre(t2), S.f_b, 8, xr - x - 6), S.f_b, 8, S.ink)
        for t, f, col in pieces:
            d.t(xr, y, t, f, 8, col)
            xr += d.w(t, f, 8)
        # alertes (trois au plus)
        al = self.alertes_bandeau(R)
        for a in al[:3]:
            y -= 10
            titre, det = self.alerte(a, R)
            col = S.ko if a.block else S.att
            d.box(M + 1, y - 0.5, 4.2, 4.2, fill=col)
            txt = self.texte_libre(titre + (" : " + det if det else ""))
            d.t(M + 9, y, d.fit(txt, S.f_b, 6.8, W - 2 * M - 12), S.f_b, 6.8, S.ink)
        if len(al) > 3:
            y -= 9
            d.t(M + 9, y, "+ " + str(len(al) - 3) + " autre(s) point(s) signalé(s) — voir le rapport détaillé.", S.f_b, 6.4, S.mut)
        # en-tête compact : deux lignes d'objets, puis la ligne des efforts
        y -= 12
        l1, l2, l3 = self.entete(R)
        d.t(M, y, d.fit(l1, S.f_b, S_DATA, W - 2 * M), S.f_b, S_DATA, S.ink)
        y -= S_DATA * 1.35
        d.t(M, y, d.fit(l2, S.f_b, S_DATA, W - 2 * M), S.f_b, S_DATA, S.ink)
        y -= S_DATA * 1.45
        d.t(M, y, l3, CHARTE.GRAS, S_DATA, S.ink)
        y -= 6
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4

    # --- colonne 1 : dessins et hypothèses
    def colonne_dessins(self, d, fr):
        # les dessins sont rendus SANS cartouche (options_rapport) : ses
        # lignes répéteraient la ligne de données et les hypothèses
        S, R = self.S, self.R
        hyp = lignes_hypotheses(R)
        lignes = []
        for h in hyp:
            lignes.extend(d.wrap(h, S.f_b, 6.2, fr.w))
        h_hyp = 13 + len(lignes) * 6.2 * 1.3 + 4
        dispo = fr.room() - h_hyp - 2 * 13 - 6
        he = dispo * 0.58; hp = dispo - he
        opt = schemas.options_rapport()
        self.titre(d, fr, "ÉLÉVATION (mm)")
        fr.down(he)
        peindre(d, schemas.elevation(R, opt), fr.x, fr.y, fr.w, he - 2)
        self.titre(d, fr, "VUE EN PLAN")
        fr.down(hp)
        peindre(d, schemas.plan(R, opt), fr.x, fr.y, fr.w, hp - 2)
        self.titre(d, fr, "HYPOTHÈSES")
        fr.down(3)
        for l in lignes:
            fr.down(6.2 * 1.3)
            d.t(fr.x, fr.y, l, S.f_b, 6.2, S.mut)

    # --- tableaux
    def table_simple(self, d, fr, cle, largeurs):
        R = self.R
        ls = synthese.lignes(R, cle)
        if not ls:
            return
        cols = [("Vérification", largeurs[0], "left"), ("Ed", largeurs[1], "right"), ("Rd", largeurs[2], "right"),
                ("η", largeurs[3], "right"), ("Réf.", largeurs[4], "left")]
        lignes = []
        for l in ls:
            gov = l["c"] is R.gov
            lignes.append([("lab", l["lab"], "gov" if gov else ""),
                           ("num", l["Ed"]), ("num", l["Rd"] + (" " + l["unit"] if l["unit"] else "")),
                           ("eta", l["pct"], l["ok"], gov), ("ref", l["ref"])])
        self.table(d, fr, synthese.titre_table(cle).upper(), cols, lignes)

    def table_cornieres(self, d, fr):
        """La matrice aile A · aile B · max ; les références, communes aux
        deux ailes, sur une ligne sous la matrice."""
        S, R = self.S, self.R
        ls = synthese.matrice_cornieres(R)
        if not ls:
            return
        w = fr.w
        cols = [("Vérification", w - 176, "left"), ("Aile A : Ed / Rd", 52, "right"), ("η", 24, "right"),
                ("Aile B : Ed / Rd", 52, "right"), ("η", 24, "right"), ("max", 24, "right")]
        lignes = []
        refs = []
        for l in ls:
            unite = (l["A"] or l["B"])["unit"]
            cells = [("lab", l["lab"] + (" [" + unite + "]" if unite else ""), "gov" if l["max"]["c"] is R.gov else "")]
            for x in (l["A"], l["B"]):
                if x:
                    cells.append(("num", x["Ed"] + " / " + x["Rd"]))
                    cells.append(("eta", x["pct"], x["ok"], x["c"] is R.gov))
                else:
                    cells.append(("num", "—")); cells.append(("num", ""))
            cells.append(("eta", l["max"]["pct"], l["max"]["ok"], l["max"]["c"] is R.gov))
            lignes.append(cells)
            refs.append(l["lab"][0].lower() + l["lab"][1:] + " " + refs_fusionnees([x["ref"] for x in (l["A"], l["B"]) if x]))
        self.table(d, fr, "CORNIÈRES (AILE A : PRINCIPALE · AILE B : SECONDAIRE)", cols, lignes)
        for ln in d.wrap("Réf. : " + " ; ".join(refs) + ".", S.f_b, S_REF, w):
            fr.down(S_REF * 1.25)
            d.t(fr.x, fr.y, ln, S.f_b, S_REF, S.mut)
        fr.down(2)

    def table_pinces(self, d, fr):
        R = self.R
        if not R.dist:
            return
        w = fr.w
        cols = [("Distance (Tab. 3.3)", w - 128, "left"), ("Valeur", 32, "right"), ("Min", 32, "right"),
                ("Max", 32, "right"), ("", 32, "right")]
        lignes = [[("lab", PINCES_COURT.get(x.id, x.lab)), ("num", ES.nombre(x.val, 1)), ("num", F(x.min, 1)),
                   ("num", "—" if x.max is None else F(x.max, 0)), ("st", "OK" if x.ok else "NON OK", x.ok)] for x in R.dist]
        self.table(d, fr, "PINCES ET ENTRAXES — EN 1993-1-8 TAB. 3.3 (mm)", cols, lignes)

    # --- conclusion
    def conclusion(self, d, x, w):
        S, R = self.S, self.R
        # le taux maximal et la dimensionnante sont déjà dans le bandeau :
        # la conclusion ne les répète pas
        a_verif = bool(R.verified and R.get("a_verifier"))
        if a_verif:
            txt = (R.statut.split(" (", 1)[0] + " : " + R.a_verifier + " ; vérifié à l'ELU selon EN 1993-1-8 et "
                   "EN 1993-1-1 pour le reste.")
        else:
            txt = (R.statut + " à l'ELU selon EN 1993-1-8 et EN 1993-1-1"
                   + (" — sous réserve des points signalés." if R.verified and (R.reserve or R.alerts) else "."))
        col = S.att if a_verif else (S.ok if R.verified else S.ko)
        lines = d.wrap(txt, S.f_b, 7.2, w - 15)
        h = len(lines) * 7.2 * 1.28 + 7
        y0 = BAS
        d.box(x, y0, w, h, fill=mix(col, "#FFFFFF", 0.90))
        d.box(x, y0 + 1.5, 2.0, h - 3, fill=col)
        for i, ln in enumerate(lines):
            d.t(x + 9, y0 + h - 7.2 * (1.02 + i * 1.28), ln, S.f_b, 7.2, S.ink)
        return h

    # --- formules en flux
    def _bloc_formules(self, d, c, largeur):
        """Les lignes repliées d'une vérification et la hauteur du bloc."""
        S, R = self.S, self.R
        L = formules.lignes(R, c)
        if self.mode_lignes == "extremes" and len(L) > 2:
            L = [L[0], L[-1]]
        elif self.mode_lignes == "eta" and len(L) > 1:
            L = [L[-1]]
        textes = [formules.rendre(s) for ligne in L for s in ligne] if L else formules.textes(R, c)
        if self.sans_taux:
            textes = [masquer_taux(t) for t in textes]
        bloc = []
        for t in textes:
            bloc.extend(d.wrap(t, S.f_b, S_FORM, largeur - 6))
        return bloc, 9 + len(bloc) * S_FORM * 1.25 + 3

    def _simuler(self, d, frames, retenues, hauteurs):
        """Place les blocs retenus dans l'ordre du moteur, colonne après
        colonne : ``(placés, manquants)``."""
        R = self.R
        rooms = [max(0.0, f.room()) for f in frames]
        rooms[0] -= 16
        i = 0
        places, manq = [], []
        for c in [c for c in R.checks if c in retenues]:
            h = hauteurs[(c.key, i)]
            while h > rooms[i] and i + 1 < len(frames):
                i += 1
                h = hauteurs[(c.key, i)]
            if h > rooms[i]:
                manq.append(c)
            else:
                rooms[i] -= h
                places.append(c)
        return places, manq

    def formules(self, d, frames):
        """Sélection gloutonne par priorité dans la place restante (simulée
        colonne par colonne), puis impression dans l'ordre du moteur ; ce qui
        ne tient pas renvoie au rapport détaillé. Les obligatoires
        (dimensionnante, non vérifiées, une par élément) qui ne tiennent
        pas sont des débordements."""
        S, R = self.S, self.R
        cand = _priorite(R)
        if not frames or not cand:
            return
        oblig = _obligatoires(R)
        hauteurs = {(c.key, i): self._bloc_formules(d, c, f.w)[1] for c in cand for i, f in enumerate(frames)}
        dispo = sum(max(0.0, f.room()) for f in frames) - 16 - 8
        retenues = []
        total = 0.0
        for c in cand:
            h = max(hauteurs[(c.key, i)] for i in range(len(frames)))
            if total + h <= dispo:
                retenues.append(c); total += h
        while True:
            places, manq = self._simuler(d, frames, retenues, hauteurs)
            if not any(c in oblig for c in manq):
                break
            # une obligatoire ne tient pas : on retire la moins prioritaire des facultatives
            facultatives = [c for c in retenues if c not in oblig]
            if not facultatives:
                break
            retenues.remove(facultatives[-1])
        for c in manq:
            if c in oblig:
                self.warnings.append("formules : " + c.key + " ne tient pas")
        i = 0
        fr = frames[0]
        self.titre(d, fr, "FORMULES ET SUBSTITUTIONS NUMÉRIQUES")
        fr.down(2)
        for c in places:
            bloc, h = self._bloc_formules(d, c, fr.w)
            while not fr.fits(h) and i + 1 < len(frames):
                i += 1
                fr = frames[i]
            if not fr.fits(h):
                continue
            self.formules_imprimees.append(c.key)
            fr.down(9)
            d.box(fr.x, fr.y - 1.4, 1.6, 6.4, fill=S.ok if c.ok else S.ko)
            lab = synthese.court(c) + ("" if c.nat == "EC" else " [" + c.nat + "]")
            d.t(fr.x + 5, fr.y, lab, CHARTE.GRAS, 6.3, S.ink)
            wl = d.w(lab, CHARTE.GRAS, 6.3)
            ref = synthese.lignes_ref(c)
            d.t(fr.x + 5 + wl + 4, fr.y, d.fit("— " + ref, S.f_b, S_REF, fr.w - wl - 12), S.f_b, S_REF, S.mut)
            for l in bloc:
                fr.down(S_FORM * 1.25)
                d.t(fr.x + 5, fr.y, l, S.f_b, S_FORM, S.ink)
            fr.down(3)

    # --- page
    def construire(self, d):
        S = self.S
        W, H = d.W, d.H
        top = self.bandeau(d)
        w1, w2 = LARG[0], LARG[1]
        w3 = W - 2 * M - w1 - w2 - 2 * GAP
        x1, x2, x3 = M, M + w1 + GAP, M + w1 + GAP + w2 + GAP
        for x in (x2, x3):
            d.line(x - GAP / 2, top, x - GAP / 2, BAS, S.rule, 0.45)
        f1 = Frame(x1, top, w1, BAS)
        f2 = Frame(x2, top, w2, BAS)
        f3 = Frame(x3, top, w3, BAS)
        self.colonne_dessins(d, f1)
        self.table_simple(d, f2, "boulons", (92, 34, 46, 26, w2 - 198))
        self.table_cornieres(d, f2)
        self.table_simple(d, f2, "cordons", (92, 34, 46, 26, w2 - 198))
        self.table_simple(d, f3, "portee", (98, 36, 50, 28, w3 - 212))
        self.table_simple(d, f3, "porteuse", (98, 36, 50, 28, w3 - 212))
        self.table_pinces(d, f3)
        hc = self.conclusion(d, x3, w3)
        f3.bottom = BAS + hc + 6
        self.formules(d, [f2, f3])
        # pied de page : références et notations, une ligne chacune
        d.t(M, 24, d.fit(LEGENDE_REFERENCES, S.f_b, 5.6, W - 2 * M), S.f_b, 5.6, S.mut)
        d.t(M, 16.5, d.fit(NOTATIONS_COURTES, S.f_b, 5.6, W - 2 * M), S.f_b, 5.6, S.mut)
        for f in (f1, f2, f3):
            if f.overflow() > 1.0:
                self.warnings.append(f"colonne {f.x:.0f} : {f.overflow():.0f} pt")
        return self.warnings


# ------------------------------------------------- page 2 : plan de principe
# Échelles normalisées testées, de la plus grande à la plus petite ; la
# première où une disposition tient est retenue (jamais « trop petit pour
# être sûr que ça rentre » : on descend seulement si ça ne tient pas)
ECHELLES = (1, 2, 2.5, 5, 10, 15, 20, 25, 30, 40, 50)
MM = 72 / 25.4                # points par millimètre à l'échelle 1:1
TITRE_VUE = 13                # bande de titre au-dessus de chaque vue
GAP_VUES = 9
CART_H = 44                   # cartouche compact en pied de page
TEXTE_MM = 2.4                # hauteur du texte des cotes SUR LE PAPIER —
#                               constante quelle que soit l'échelle : les
#                               vues sont reconstruites pour chaque échelle
#                               candidate avec fs = TEXTE_MM × dénominateur


# (l'échelle : ``note_kit.fmt_echelle``, commune au plan A4 et au plan A3 ; ce nom reste pour les notes qui l'importent)
_fmt_echelle = fmt_echelle


class PlanPrincipe:
    """La page « PLAN DE PRINCIPE » : élévation, vue en plan et vue de
    droite, toutes à la MÊME échelle normalisée, choisie automatiquement
    comme la plus grande qui fait tenir les trois vues cotées ; la
    disposition est choisie parmi plusieurs pour remplir la feuille."""
    # le papier que dit le cartouche (la note A3 des types convertis met le sien : acier/assemblages/note_a3.py)
    papier = "A4 paysage"
    # le titre de la page, pour les huit types (le propriétaire, 12/12/2026 : « laisse plan de principe » — le « plan
    # de production » de ses messages est cette page)
    titre_page = "PLAN DE PRINCIPE"

    def __init__(self, R, doc_meta):
        self.R = R; self.doc = doc_meta; self.S = Encre(); self.warnings = []
        self.titre = TITRE                # un autre assemblage met le sien
        self.vues = self._vues(5)

    def _vues(self, dnm):
        """Les trois vues pour le dénominateur ``dnm`` : la police des cotes
        est imposée pour que le texte imprimé fasse TEXTE_MM sur les trois
        vues, quelle que soit l'échelle."""
        f = TEXTE_MM * dnm
        R = self.R
        return [("ÉLÉVATION", schemas.elevation(R, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, f))),
                ("VUE EN PLAN", schemas.plan(R, schemas.options_fabrication(schemas.EXCLURE_PLAN, f))),
                ("VUE DE DROITE", schemas.vue_droite(R, schemas.options_fabrication(fs_force=f)))]

    # --- choix de l'échelle et de la disposition
    def _dispositions(self, t, zw, zh):
        """Les dispositions candidates pour les tailles ``t[i] = (w, h)``
        (titre compris) : liste de ``(nom, [(i, x, y), …])`` en coordonnées
        zone (origine en haut à gauche), ou None si ça ne tient pas."""
        (w0, h0), (w1, h1), (w2, h2) = t
        g = GAP_VUES
        out = []

        def centre(nom, wt, ht, slots):
            if wt <= zw and ht <= zh:
                dx, dy = (zw - wt) / 2, (zh - ht) / 2
                out.append((nom, [(i, x + dx, y + dy) for i, x, y in slots]))

        cw = mx(w0, w1)
        centre("élévation et plan à gauche, droite à droite", cw + g + w2, mx(h0 + g + h1, h2),
               [(0, (cw - w0) / 2, 0), (1, (cw - w1) / 2, h0 + g), (2, cw + g, (mx(h0 + g + h1, h2) - h2) / 2)])
        cw = mx(w1, w2)
        centre("élévation à gauche, plan et droite à droite", w0 + g + cw, mx(h0, h1 + g + h2),
               [(0, 0, (mx(h0, h1 + g + h2) - h0) / 2), (1, w0 + g + (cw - w1) / 2, 0), (2, w0 + g + (cw - w2) / 2, h1 + g)])
        cw = mx(w0, w2)
        centre("élévation et droite à gauche, plan à droite", cw + g + w1, mx(h0 + g + h2, h1),
               [(0, (cw - w0) / 2, 0), (2, (cw - w2) / 2, h0 + g), (1, cw + g, (mx(h0 + g + h2, h1) - h1) / 2)])
        lb = mx(h1, h2)
        centre("élévation en tête, plan et droite dessous", mx(w0, w1 + g + w2), h0 + g + lb,
               [(0, (mx(w0, w1 + g + w2) - w0) / 2, 0), (1, 0, h0 + g + (lb - h1) / 2), (2, w1 + g, h0 + g + (lb - h2) / 2)])
        hb = mx(h0, h1, h2)
        centre("trois vues côte à côte", w0 + g + w1 + g + w2, hb,
               [(0, 0, (hb - h0) / 2), (1, w0 + g, (hb - h1) / 2), (2, w0 + g + w1, (hb - h2) / 2)])
        return out

    def choisir(self, zw, zh):
        """``(dénominateur, échelle pt/mm, nom, slots)`` — la plus grande
        échelle normalisée qui tient (vues reconstruites à chaque essai,
        texte imprimé constant), puis la disposition qui remplit le mieux la
        feuille (aire du rectangle englobant)."""
        for dnm in ECHELLES:
            self.vues = self._vues(dnm)
            s = MM / dnm
            t = [(v.viewbox[2] * s, v.viewbox[3] * s + TITRE_VUE) for _, v in self.vues]
            cand = self._dispositions(t, zw, zh)
            if cand:
                self._ranger(s)
                t_ranges = [(v.viewbox[2] * s, v.viewbox[3] * s + TITRE_VUE) for _, v in self.vues]
                if t_ranges != t:                   # une légende sous une vue : elle compte dans sa hauteur
                    t, cand = t_ranges, self._dispositions(t_ranges, zw, zh)
            if cand:
                def aire(c):
                    xs = [x for i, x, y in c[1]] + [x + t[i][0] for i, x, y in c[1]]
                    ys = [y for i, x, y in c[1]] + [y + t[i][1] for i, x, y in c[1]]
                    return (max(xs) - min(xs)) * (max(ys) - min(ys))
                nom, slots = max(cand, key=aire)
                return dnm, s, nom, slots, t
        return None

    def _ranger(self, s):
        """Ranger les étiquettes des vues à l'échelle ``s`` retenue (pt par mm) — la note A3 (``acier/assemblages/
        note_a3_plan.plan_a3``) ; la note A4 garde ses vues telles quelles."""

    # --- rendu
    def construire(self, d):
        S, R, doc = self.S, self.R, self.doc
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, self.titre, S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, self.titre_page, S.f_h, 13.5, S.ink)
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        zone_y1 = M + CART_H + 8
        zone_h = y - 8 - zone_y1
        zone_w = W - 2 * M
        choix = self.choisir(zone_w, zone_h)
        if choix is None:                       # ne devrait pas arriver (1:50)
            self.warnings.append("plan de principe : aucune échelle normalisée ne tient")
            return self.warnings
        dnm, s, nom, slots, t = choix
        self.echelle = dnm; self.disposition = nom
        d.t(W - M, y + 9, "Échelle " + _fmt_echelle(dnm), S.f_h, 10.5, S.acc, "right")
        self.poser_vues(d, M, zone_y1, zone_h, choix)
        self._cartouche(d, dnm)
        return self.warnings

    def poser_vues(self, d, x_zone, zone_y1, zone_h, choix):
        """Les trois vues de ``choix`` (``choisir``) dans la zone d'origine ``x_zone``, de bas ``zone_y1`` et de
        hauteur ``zone_h`` (la page entière, sous son titre et au-dessus de son cartouche)."""
        S = self.S
        _dnm, s, _nom, slots, t = choix
        for i, x, yy in slots:
            titre, vue = self.vues[i]
            x0 = x_zone + x
            y_top = zone_y1 + zone_h - yy       # haut du bloc (canevas : origine en bas)
            d.t(x0 + t[i][0] / 2, y_top - 8, titre, S.f_v, 6.4, S.acc, "center", track=1.3)
            peindre_echelle(d, vue, x0, y_top - t[i][1], t[i][0], t[i][1] - TITRE_VUE, s)

    def _cartouche(self, d, dnm):
        """Cartouche compact : assemblage, poutres, cornières, boulons ou
        cordons, date · indice, échelle."""
        R, doc = self.R, self.doc
        u = R.u
        if R.bolt_S or R.bolt_P:
            fix = ("Boulons " + R.boulon + " " + u.classe_boulon + " – trous Ø" + ES.saisie(R.d_0, 0)
                   + " – S " + js_str(R.n1_S) + " × " + js_str(R.n2_S) + " · P 2 × (" + js_str(R.n1_P) + " × " + js_str(R.n2_P) + ")"
                   if R.bolt_S and R.bolt_P else
                   "Boulons " + R.boulon + " " + u.classe_boulon + " – trous Ø" + ES.saisie(R.d_0, 0))
            if not R.bolt_S:
                fix += " · ailes B soudées a " + ES.saisie(N(u.a_S), 0)
            if not R.bolt_P:
                fix += " · ailes A soudées a " + ES.saisie(N(u.a_P), 0)
        else:
            fix = "Soudures : ailes A a " + ES.saisie(N(u.a_P), 0) + " · ailes B a " + ES.saisie(N(u.a_S), 0) + " (retours " + ES.saisie(N(u.lh_S), 0) + ")"
        # visserie (rondelles, écrous) : annotation de fabrication saisie à
        # l'écran, une par boulon — seulement s'il y a des boulons
        vis = "par boulon : " + UR.visserie(R, doc.get("visserie")) if (R.bolt_S or R.bolt_P) else ""
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        cases = [("ASSEMBLAGE", "Poutre–poutre – doubles cornières d'âme", ident or "—", 0.185),
                 ("POUTRES", "P : " + _prof(R, "P") + " " + u.nuance_P, "S : " + _prof(R, "S") + " " + u.nuance_S, 0.165),
                 ("CORNIÈRES", "2 × " + ecrite(R.corn_txt) + " " + u.nuance_C, "hc " + ES.saisie(R.L_C, 0) + " · zc " + ES.saisie(N(u.z_C), 0) + " mm", 0.165),
                 ("FIXATIONS", fix, vis, 0.27),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.10),
                 ("ÉCHELLE", _fmt_echelle(dnm), self.papier, 0.115)]
        self._peindre_cartouche(d, cases)

    def _peindre_cartouche(self, d, cases):
        """Le cadre du cartouche et ses cases ``(titre, ligne 1, ligne 2, part de la largeur)`` — chaque assemblage
        compose ses cases et les peint par ici (le cartouche du gabarit des notes acier : ``acier/note_a3/cartouche``)."""
        peindre_cartouche(d, self.S, cases, M, M, d.W - 2 * M, CART_H)


def _essai(R, doc_meta, variante, chemin):
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A4L)
    n = Note(R, doc_meta, variante)
    w = n.construire(d)
    d.save()
    return list(w)


def generer_note(R, infos=None, chemin=None):
    """La note (bytes) : page 1 de calcul (la première variante de formules
    sans débordement est retenue), page 2 « PLAN DE PRINCIPE » (trois vues à
    la même échelle normalisée, la plus grande qui tient)."""
    global derniers_avertissements, derniere_variante, derniere_echelle, derniere_disposition
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul"
    doc_meta["visserie"] = infos.get("visserie", "")
    doc_meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))          # la note sans les taux (note_kit)
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_assemblage_")
        os.close(fd)
    retenue = VARIANTES[-1]
    warn = []
    for v in VARIANTES:
        warn = _essai(R, doc_meta, v, chemin)
        retenue = v
        if not warn:
            break
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A4L)
    n1 = Note(R, doc_meta, retenue)
    warn = list(n1.construire(d))
    d.new_page(A4L)
    pp = PlanPrincipe(R, doc_meta)
    warn += pp.construire(d)
    d.save()
    derniere_variante = retenue
    derniers_avertissements = warn
    derniere_echelle = getattr(pp, "echelle", None)
    derniere_disposition = getattr(pp, "disposition", None)
    with open(chemin, "rb") as fh:
        return fh.read()


derniers_avertissements = []
derniere_variante = None
derniere_echelle = None
derniere_disposition = None
