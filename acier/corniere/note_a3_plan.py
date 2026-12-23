# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des cornières d'appui — les DESSINS (une responsabilité : ce que la note A3 dessine
des vues de la cornière, et le plan de principe).

Les vues sont celles de l'écran (``acier/corniere/schemas.py`` : la coupe, l'élévation), sur le kit de dessin des
assemblages (``Dessin``, ``rapport.peindre``) ; la colonne grise du gabarit (``acier/note_a3/dessins.py``) les lit par
le dessinateur des schémas (``acier.assemblages.note_a3_plan.DessinateurSchemas`` : leur boîte, leur taille de
texte, leur plus petit texte, ``rapport.peindre``) et les refait jusqu'à ce que leur texte s'imprime à 7 pt.

Le PLAN DE PRINCIPE (décisions du propriétaire du 12/12/2026 : le plan a toujours sa propre page, après le calcul,
sans calcul dessus ; « laisse plan de principe ») : la COUPE cotée — le plan de principe de la cornière
(``docs/acier/CORNIERE_DECISIONS.md`` § 5) — à la plus grande échelle normalisée qui tient sur la page (texte imprimé
constant, ``TEXTE_MM``, jamais sous 6 pt : ``texte_minimal``), le cartouche du kit (``acier/note_a3/cartouche``) qui
dit « A3 paysage »."""
import dataclasses

from acier.assemblages.note_a3_plan import PT_PAR_MM, TEXTE_MIN_PT, DessinateurSchemas, ranger_note, texte_minimal
from acier.assemblages.note_kit import fmt_echelle
from acier.assemblages.poutre_poutre.doubles_cornieres.note import CART_H, ECHELLES, MM, TEXTE_MM
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import peindre, peindre_echelle
from acier.formats import f0
from acier.assemblages import ed_saisi as ES
from acier.note_a3.cartouche import peindre_cartouche
from acier.note_a3.feuille import M
from acier.note_a3.page import Vue
from ndc_pdf.styles import Encre
from . import entree as E
from . import schemas as SC
from .developpement import notation

PAPIER = "A3 paysage"
TITRE_PAGE = "PLAN DE PRINCIPE"
# la colonne grise : les vues de l'écran qui disent la géométrie, les appuis et les efforts
VUES = (("Coupe", "coupe"), ("Élévation", "elevation"))


def en_ligne(d):
    """La vue ``d`` de l'écran à la notation des formules de la note : l'indice écrit en ligne (« h_ef » → « hef », « σ_éq » →
    « σéq » : ``developpement.notation``) — l'écran l'abaisse. Lot DH, étape 5."""
    def lire(p):
        p = dict(p)
        if p.get("t") == "text" and p.get("txt"):
            p["txt"] = notation(p["txt"])
        if p.get("enfants"):
            p["enfants"] = [lire(e) for e in p["enfants"]]
        return p
    return dataclasses.replace(d, corps=[lire(p) for p in d.corps], cotes=[lire(p) for p in d.cotes])


def dessinateur():
    """Le dessinateur de la colonne grise : celui des schémas (le kit de dessin des assemblages)."""
    return DessinateurSchemas(peindre)


# les vues rangent leurs étiquettes pour un texte proche de celui de l'écran (leur taille par défaut) : au-delà de
# FS_MAX fois celle-ci, elles se recouvrent sur une petite cornière (L 40×40×4 : « dy = 2 » sur « R = 4 kN », « Ø8 · n = 2 »
# sur « dx = 5 », à 6,8 pt dans la colonne grise) — une vue n'est pas refaite au-delà ; le gabarit garde alors son plus
# grand dessin lisible (``acier/note_a3/dessins.T_LISIBLE``)
FS_MAX = 1.45


def _vue(fn, res, fs, defaut):
    """La vue ``fn`` à la taille de texte ``fs`` (mm de la scène ; 0 : celle de l'écran, ``defaut``), jamais plus de
    ``FS_MAX`` fois celle de l'écran, aucun texte plus petit que les cotes : les libellés que les schémas écrivent à
    0,9·fs (« voile », « Ø16 · n = 3 », les numéros des sections) sont portés à leur taille — la coupe range ses cotes en
    cinq files à gauche du mur, son texte ne peut pas grandir sans réduire le dessin (``dessins.T_LISIBLE``)."""
    d = en_ligne(fn(res, min(fs, FS_MAX * defaut) if fs else None, False))
    return texte_minimal(d, d.fs)


def vues(res):
    """Les vues de la colonne grise (``page.Vue``) : chacune refaite à la taille de texte que le gabarit demande. Une
    vue que les schémas ne savent pas dessiner (proportions extrêmes : ``ValueError``) n'est pas posée — le calcul, lui,
    est imprimé."""
    out = []
    for titre, cle in VUES:
        fn = SC.FONCTIONS[cle]
        try:
            defaut = fn(res, None, False).fs
        except (ValueError, ArithmeticError):
            continue
        out.append(Vue(titre, lambda fs, fn=fn, defaut=defaut: _vue(fn, res, fs, defaut)))
    return out


class Plan:
    """La page « PLAN DE PRINCIPE » d'une cornière : la coupe cotée à la plus grande échelle normalisée qui tient
    (``ECHELLES``, le texte imprimé à ``TEXTE_MM`` quelle que soit l'échelle), centrée, et le cartouche."""
    titre_page = TITRE_PAGE
    papier = PAPIER

    def __init__(self, res, doc_meta, titre):
        self.res, self.doc, self.titre = res, doc_meta, titre
        self.S = Encre()
        self.warnings = []
        self.echelle = None
        self.vue = None

    def _vue(self, dnm):
        """La coupe pour le dénominateur ``dnm`` : son texte s'imprime à ``TEXTE_MM``, aucun sous ``TEXTE_MIN_PT``."""
        return texte_minimal(en_ligne(SC.coupe(self.res, TEXTE_MM * dnm, False)), TEXTE_MIN_PT / PT_PAR_MM * dnm)

    def cases(self, dnm):
        """Les cases du cartouche : la cornière, sa section, ses ancrages, sa pose, la date et l'indice, l'échelle."""
        res, doc = self.res, self.doc
        sec, g, anc = res["section"], res["geometrie"], res["ancrages"]
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        # (lot DH, étape 4, K5.3a) les saisies telles que saisies (``ES.saisie`` : « L = 300,5 mm », « Ø16,5 · trous Ø18,5 » ;
        # F(·, 0) écrivait « 301 », « Ø17 · trous Ø19 ») ; l'entraxe automatique (L/n) et e1 sont calculés : ``f0``, comme la
        # page 2 (« e1 = 37,5 » ; à l'entier, le plan écrivait « 38 » — étape 5)
        s = f0(anc['entraxe']) if g["entraxe_auto"] else ES.saisie(anc['entraxe'])
        ancrage = f"{anc['n']} × {E.LIBELLES_TYPE_ANCRAGE[g['type_ancrage']]} Ø{ES.saisie(anc['d'])} · trous Ø{ES.saisie(anc['d0'])}"
        pos = (f"Y = {ES.saisie(res['corniere']['Y'])} mm · s = {s} mm · e1 = {f0(anc['distance_bout'])} mm "
               f"· L = {ES.saisie(g['L'])} mm")
        return [("CORNIÈRE", str(res["corniere"].get("nom") or "Cornière"), ident or "—", 0.17),
                ("SECTION", f"{sec['designation']} {res['materiau']['nuance']}",
                 f"aile horizontale {ES.saisie(sec['larg'])} · verticale {ES.saisie(sec['haut'])}", 0.17),
                ("ANCRAGES", ancrage, pos, 0.27),
                ("POSE", f"configuration {res['configuration']}", E.LIBELLES_CONFIGURATION[res["configuration"]], 0.16),
                ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.115),
                ("ÉCHELLE", fmt_echelle(dnm), self.papier, 0.115)]

    def construire(self, d):
        """La page du plan, sur la page ouverte de ``d`` ; rend ses avertissements."""
        S, doc = self.S, self.doc
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, self.titre, S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, self.titre_page, S.f_h, 13.5, S.ink)
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        bas = M + CART_H + 8
        zw, zh = W - 2 * M, y - 8 - bas
        for dnm in ECHELLES:
            try:
                vue = self._vue(dnm)
            except (ValueError, ArithmeticError):
                self.warnings.append("plan de principe : la coupe ne se dessine pas (proportions extrêmes)")
                return self.warnings
            s = MM / dnm
            w, h = vue.viewbox[2] * s, vue.viewbox[3] * s
            if w <= zw and h <= zh:
                vue = ranger_note(vue, s)                 # (une étiquette sans place : sa légende agrandit la vue)
                w, h = vue.viewbox[2] * s, vue.viewbox[3] * s
            if w <= zw and h <= zh:
                self.echelle, self.vue = dnm, vue
                d.t(W - M, y + 9, "Échelle " + fmt_echelle(dnm), S.f_h, 10.5, S.acc, "right")
                peindre_echelle(d, vue, M + (zw - w) / 2, bas + (zh - h) / 2, w, h, s)
                peindre_cartouche(d, S, self.cases(dnm), M, M, W - 2 * M, CART_H, libres=((0, 1), (0, 2)))
                return self.warnings
        self.warnings.append("plan de principe : aucune échelle normalisée ne tient")
        return self.warnings
