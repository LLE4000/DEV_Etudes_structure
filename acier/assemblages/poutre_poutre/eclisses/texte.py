# -*- coding: utf-8 -*-
"""Export texte du joint par éclisses : l'essentiel (statut, taux, données, vérifications essentielles) ou la version
complète (toutes les vérifications actives avec leurs formules et leurs substitutions)."""
import re
import unicodedata

from acier.js import js_str
from acier.formats import F, pct, nb
from . import synthese, formules
from .entrees import EXT, INT
from .notation import ref_courte
from acier.assemblages import ed_saisi as ES


def nom_fichier(u, ext):
    base = "assemblage_eclisses"
    rep = (u.get("id_rep") or "").strip()
    if rep:
        s = unicodedata.normalize("NFKD", rep).encode("ascii", "ignore").decode()
        s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
        if s:
            base += "_" + s
    return base + ext


def plats_semelle(g):
    """« 1 × 280 × 15 ext. + 2 × 100 × 10 int. » : les couvre-joints d'une semelle (largeur × épaisseur, longueur à part)."""
    p = []
    if g.a_e:
        p.append("1 × " + nb(g.be) + " × " + nb(g.te) + " ext.")
    if g.a_i:
        p.append("2 × " + nb(g.bi) + " × " + nb(g.ti) + " int.")
    return " + ".join(p)


def donnees(R):
    """Les données de l'assemblage en trois ou quatre lignes (export texte, en-tête de la note)."""
    u, w = R.u, R.ame
    L = ["Poutres : " + str(u.profil_P) + " " + str(u.nuance_P) + " ; jeu g = " + nb(u.g_j) + " mm ; " + js_str(R.n_boulons)
         + " boulons " + R.boulon + " " + str(u.classe_boulon) + ", catégorie " + str(u.cat)]
    for X, g in R.grp.items():
        if R.sym and X == "i":
            continue
        L.append(("Semelles : " if R.sym else "Semelle " + g.qui + " : ") + plats_semelle(g) + ", L = " + nb(g.Lp) + " mm ; "
                 + js_str(g.nf) + " files × " + js_str(g.nr) + " rangées par côté ; e1,b " + nb(g.e1b) + " / p1 " + nb(g.p1) + " / e1 "
                 + nb(g.e1) + " / w " + nb(g.w) + (" / p2 " + nb(g.p2) if g.m == 2 else "") + " mm")
    L.append("Âme : 2 éclisses " + nb(w.hp) + " × " + nb(w.tp) + ", L = " + nb(w.Lp) + " mm ; " + js_str(w.nr) + " rangées × "
             + js_str(w.nc) + " colonnes par côté ; p1 " + nb(w.p1) + (" / p2 " + nb(w.p2) if w.nc > 1 else "") + " / e2,b "
             + nb(w.e2b) + " / e2 " + nb(w.e2) + " mm")
    return L


def efforts(R):
    """Une ligne par combinaison : N, V, M, puis l'effort des couvre-joints de chaque semelle et le boulon d'âme le plus
    chargé."""
    return [c.nom + " : N = " + ES.saisie(c.N, 1) + " kN ; V = " + ES.saisie(c.V, 1) + " kN ; M = " + ES.saisie(c.M, 2) + " kNm → couvre-joints sup. "
            + F(c.F_s, 1) + " kN, inf. " + F(c.F_i, 1) + " kN (traction +) ; boulon d'âme " + F(c.Fb, 1) + " kN"
            for c in R.cas]


def construire_texte(R, complet=False):
    u = R.u
    L = ["ASSEMBLAGE POUTRE–POUTRE — JOINT DE CONTINUITÉ PAR ÉCLISSES BOULONNÉES", "=" * 70,
         R.statut + " — taux maximal " + pct(R.eta_max, 1) + (" — " + R.gov.label if R.gov else ""), ""]
    L += donnees(R) + [""] + efforts(R)
    cl = R.classe
    L += ["", ("Résistance du joint en flexion : Mj,Rd = " + F(cl.Mj, 1) + " kNm = " + F(100 * cl.rapport, 0) + " % de Mpl,Rd = "
               + F(cl.Mpl, 1) + " kNm — joint " + cl.nom if cl.get("defini", True)
               else "Résistance du joint en flexion : " + cl.non_defini + " — joint " + cl.nom) + " (EN 1993-1-8 §5.2.3)"]
    if str(u.get("id_red") or "").strip():
        L.append("Rédacteur : " + str(u.get("id_red")).strip())
    L.append("")
    for a in R.alerts:
        L.append(("[BLOQUANT] " if a.block else "[note] ") + a.msg)
    if R.alerts:
        L.append("")
    for cle, titre, _ls in synthese.TABLES:
        ls = synthese.lignes(R, cle)
        keep = ls if complet else [l for l in ls if l["c"].ess or not l["ok"]]
        if not keep:
            continue
        L.append(titre.upper())
        for l in keep:
            c = l["c"]
            L.append("  " + l["lab"] + " : " + l["Ed"] + " / " + l["Rd"] + (" " + l["unit"] if l["unit"] else "") + " = " + l["pct"]
                     + (" OK" if l["ok"] else " NON OK") + (" (" + c.vals + ")" if c.vals else "") + "  [" + l["ref"] + "]")
            if complet:
                for t in formules.textes(R, c)[:-1]:
                    if t != c.vals:
                        L.append("      " + t)
        L.append("")
    L.append("Tableau 3.3 : " + ("conforme" if R.dist_ok else "NON CONFORME"))
    for x in R.dist:
        L.append("  " + x.lab + " : " + ES.nombre(x.val, 1) + " mm (min " + F(x.min, 1) + (" ; max " + F(x.max, 0) if x.max is not None else "")
                 + ") " + ("OK" if x.ok else "NON OK"))
    L += ["", "Références : " + " ; ".join(sorted({ref_courte(c.ref) for c in R.checks if c.active}))]
    return "\n".join(L) + "\n"
