# -*- coding: utf-8 -*-
"""La note A3 paysage du plat d'âme sur poteau — PROTOTYPE (NA1), NON branché au bouton « Note PDF » du site.

L'ADAPTATEUR de ce type pour la mise en page partagée ``acier.assemblages.note_a3`` : il décrit la page depuis le
résultat du moteur ``R`` et les textes déjà écrits et testés du module, sans rien recalculer ni réécrire :

- le bandeau, les hypothèses et la conclusion : ceux de la note A4 (``note.Note``, ``note.lignes_hypotheses``) ;
- les groupes (éléments physiques) et leurs noms, les Ed et Rd du récapitulatif : ``synthese`` ;
- le développement de chaque vérification : ``formules.textes`` (formule générale, valeurs, taux), découpé par
  ``note_a3.developper`` ;
- les références courtes, la légende et les notations : ``notation`` ;
- les dessins : ``schemas`` (ceux de la note A4).

Ce que l'adaptateur COMPOSE (des phrases, depuis des valeurs que le moteur nomme) : la ligne « boulon le plus chargé »
(``R.tab``, ``R.Fz_b``, ``R.Fx_b``), le tableau « Limites » (``R.fy_L``, ``R.fu_L``…, ``R.fvw`` et la définition de
fvw,d écrite dans la formule des cordons), les lignes de fin du récapitulatif.
"""
import os
import tempfile
from datetime import datetime

from ndc_pdf.kit import Doc
from ndc_pdf import data as ndc_data
from acier.formats import F, pct
from acier.js import N
from acier.assemblages import note_a3 as A3
from acier.assemblages.note_kit import SANS_TAUX, sans_taux, verdict
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import peindre
from . import formules, schemas, synthese
from .note import Note as NoteA4, TITRE, lignes_hypotheses, _prof          # (_prof : le profilé, comme l'en-tête A4)
from .notation import ref_courte, LEGENDE_REFERENCES, NOTATIONS

# les vérifications dont le boulon le plus chargé est le « où »
_BOULON = ("bv", "pdL", "pdS")


def boulon_le_plus_charge(R, composantes=True):
    """« Boulon le plus chargé : rangée 1, file 1 · Fz = 31,25 kN · Fx = 26,79 kN » — le boulon que le moteur charge le
    plus dans sa table (``R.tab`` : CHOISI, pas recalculé) et les composantes qu'il nomme (``R.Fz_b``, ``R.Fx_b``)."""
    if not R.get("tab"):
        return ""
    b = max(R.tab, key=lambda e: e.f)
    txt = "boulon le plus chargé : rangée " + str(b.i) + ", file " + str(b.j)
    if composantes:
        txt += " · Fz = " + F(R.Fz_b, 2) + " kN · Fx = " + F(R.Fx_b, 2) + " kN"
    return txt


def _ou(R, c, nom):
    """La ligne « où / quoi » : le libellé long du moteur quand il dit plus que le titre, et le boulon le plus chargé."""
    parts = []
    if c.label and not c.label.lower().startswith(nom.lower()):
        parts.append(c.label)
    if c.key in _BOULON:
        parts.append(boulon_le_plus_charge(R, composantes=c.key != "bv"))
    txt = " · ".join(p for p in parts if p)
    return txt[:1].upper() + txt[1:]


def groupes(R, sans=False):
    """Les blocs, groupés par élément physique dans l'ordre de la synthèse (``synthese.TABLES``) ; les
    vérifications sans objet (inactives) n'ont pas de bloc — elles sont nommées sous le récapitulatif.
    Rend ``(groupes, non_decoupees)``."""
    out, nd_tout = [], []
    for _cle, titre, items in synthese.TABLES:
        blocs = []
        for k, _lab in items:
            c = R.ck.get(k)
            if c is None or not c.active:
                continue
            nom = synthese.court(c)
            donnees, lignes, fin, nd = A3.developper(formules.textes(R, c), nom, sans)
            nd_tout += [(k, x) for x in nd]
            ed, rd, un = synthese.ed_rd(c)
            un = (" " + un) if un else ""
            ref = ref_courte(c.ref) + ("" if c.nat == "EC" else "  [" + c.nat + "]")
            blocs.append(A3.Bloc(cle=k, titre=nom, ref=ref, eta=c.eta, ok=c.ok, ed=ed + un, rd=rd + un,
                                 ou=_ou(R, c, nom), donnees=donnees, lignes=lignes, fin=fin, gouverne=c is R.gov))
        if blocs:
            out.append(A3.Groupe(titre, blocs))
    return out, nd_tout


def limites(R):
    """« 1 Limites » : les résistances que le moteur retient pour chaque pièce (selon sa nuance et son épaisseur), la
    résistance des cordons fvw,d (``R.fvw``, avec la définition écrite dans la formule des cordons) et les
    coefficients partiels saisis."""
    u = R.u
    w = R.ck.get("w")
    def_fvw = "fvw,d"
    if w is not None:
        for seg in A3.couper(w.formula, " ; "):
            if seg.strip().startswith("fvw,d = "):
                def_fvw = seg.strip()
    lignes = [["Plat d'âme " + str(u.nu_pl), "fy ; fu", F(R.fy_L, 0) + " ; " + F(R.fu_L, 0) + " N/mm²"],
              ["Poutre portée " + _prof(R, "S") + " " + str(u.nu_S), "fy ; fu", F(R.fy_S, 0) + " ; " + F(R.fu_S, 0) + " N/mm²"],
              ["Poteau " + _prof(R, "P") + " " + str(u.nu_P), "fy ; fu", F(R.fy_P, 0) + " ; " + F(R.fu_P, 0) + " N/mm²"],
              ["Boulons " + str(R.boulon) + " " + str(u.classe), "fub ; αv", F(R.f_ub, 0) + " N/mm² ; " + F(R.a_v, 1)],
              ["Cordons d'angle (βw = " + F(R.bww, 2) + ")", def_fvw, F(R.fvw, 1) + " N/mm²"],
              ["Coefficients partiels", "γM0 ; γM1 ; γM2", F(N(u.g_M0), 2) + " ; " + F(N(u.g_M1), 2) + " ; " + F(N(u.g_M2), 2)]]
    return A3.Tableau(["Pièce", "limite", "valeur"], lignes, droite=(2,), largeurs=[0.40, 0.34, 0.26])


def pinces(R):
    """Le Tableau 3.3 : les distances que le moteur contrôle (``R.dist``), avec leurs bornes — les nombres de la note A4."""
    if not R.dist:
        return None
    return A3.Tableau(["Distance", "valeur", "min", "max", ""],
                      [[x.lab, F(x.val, 1), F(x.min, 1), "—" if x.max is None else F(x.max, 0), verdict(x.ok)]
                       for x in R.dist],
                      droite=(1, 2, 3, 4), largeurs=[0.52, 0.12, 0.12, 0.12, 0.12], etat=[x.ok for x in R.dist])


def page(R, doc_meta):
    """La description de la page A3 (``note_a3.Page``) et les chaînes qui ne se découpent pas."""
    sans = sans_taux(doc_meta)
    a4 = NoteA4(R, doc_meta, "toutes")                 # le bandeau et la conclusion de la note A4, réemployés
    gr, nd = groupes(R, sans)
    opt = schemas.options_rapport()
    fin = [("Pinces et entraxes (EN 1993-1-8 Tab. 3.3)", bool(R.dist_ok))]
    if not R.geo_ok:
        fin.append(("Géométrie de l'assemblage", False))
    if R.gov:
        fin.append((("Dimensionnant : " if sans else "Taux maximal " + pct(R.eta_max, 1) + " — dimensionnant : ")
                    + synthese.court(R.gov), bool(R.verified)))
    return A3.Page(
        titre=TITRE, bandeau=a4.bandeau, conclusion=a4.conclusion,
        limites=limites(R),
        dessins=[("Élévation (mm)", schemas.elevation(R, opt)), ("Vue en plan", schemas.plan(R, opt))],
        peindre=peindre, pinces=pinces(R), hypotheses=lignes_hypotheses(R), groupes=gr,
        sans_objet=[synthese.court(c) for c in R.checks if not c.active],
        recap_fin=fin, pied=[LEGENDE_REFERENCES, NOTATIONS], doc=doc_meta), nd


def generer_note_a3(R, infos=None, chemin=None):
    """La note A3 (bytes). ``infos`` : celles de ``note.generer_note`` (``sans_taux`` compris)."""
    global derniere_note, derniers_avertissements, dernieres_non_decoupees
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul"
    doc_meta["visserie"] = infos.get("visserie", "")
    doc_meta[SANS_TAUX] = bool(infos.get(SANS_TAUX))
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_a3_plat_ame_poteau_")
        os.close(fd)
    p, nd = page(R, doc_meta)
    d = Doc(chemin, A3.A3L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A3.A3L)
    n = A3.NoteA3(p, sans_taux(doc_meta))
    derniers_avertissements = list(n.construire(d))
    d.save()
    derniere_note, dernieres_non_decoupees = n, nd
    with open(chemin, "rb") as fh:
        return fh.read()


derniere_note = None
derniers_avertissements = []
dernieres_non_decoupees = []
