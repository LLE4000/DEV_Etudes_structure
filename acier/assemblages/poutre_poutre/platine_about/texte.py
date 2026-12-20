# -*- coding: utf-8 -*-
"""Export texte de l'assemblage par platine d'about : l'essentiel (statut,
taux, données, vérifications essentielles) ou la version complète (toutes
les vérifications actives avec formules)."""
import re
import unicodedata

from acier.js import js_str
from acier.formats import F, pct, nb
from . import synthese, formules
from .notation import ref_courte
from acier.assemblages import ed_saisi as ES


def nom_fichier(u, ext):
    base = "assemblage_platine_about"
    rep = (u.get("id_rep") or "").strip()
    if rep:
        s = unicodedata.normalize("NFKD", rep).encode("ascii", "ignore").decode()
        s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
        if s:
            base += "_" + s
    return base + ext


def construire_texte(R, complet=False):
    u = R.u
    L = ["ASSEMBLAGE POUTRE–POUTRE — PLATINE D'ABOUT DE HAUTEUR PARTIELLE",
         "=" * 64,
         R.statut + " — taux maximal " + pct(R.eta_max, 1)
         + (" — " + R.gov.label if R.gov else ""), ""]
    L += ["Données : principale " + str(u.prof_P) + " " + str(u.nu_P) + " ; secondaire "
          + str(u.prof_S) + " " + str(u.nu_S)
          + " ; platine " + nb(R.h_p) + "x" + nb(R.b_p) + "x" + nb(R.t_p) + " " + str(u.nu_pl)
          + " ; boulons " + R.boulon + " " + str(u.classe) + " (" + js_str(R.n_1) + " × 2, p3 = "
          + nb(R.p_3) + " mm)"
          + " ; a = " + nb(R.a_w) + " mm ; VEd = " + ES.saisie(u.V_Ed, 1) + " kN"
          # la nature (ELU / tying) seulement en traction : NEd < 0 imprimait « (Tying (accidentel)) »
          # (lot « vocabulaire », consolidation du 01/11/2026 — même règle que la carte, entrees.traction)
          + ((" ; NEd = " + ES.saisie(u.N_Ed, 1) + " kN" + (" (" + str(u.nat_N) + ")" if u.N_Ed > 0 else "")) if u.N_Ed else ""),
          R.mod + "."]
    # Le rédacteur saisi au cartouche (id_red) est imprimé ici aussi — un champ saisi et jamais
    # lu était un défaut (charte du 31/10/2026, amendement 3) ; un champ vide n'est pas imprimé.
    if str(u.get("id_red") or "").strip():
        L.append("Rédacteur : " + str(u.get("id_red")).strip())
    L.append("")
    for a in R.alerts:
        L.append(("[BLOQUANT] " if a.block else "[note] ") + a.msg)
    if R.alerts:
        L.append("")
    for cle in ("boulons", "platine", "portee", "porteuse", "soudure"):
        ls = synthese.lignes(R, cle)
        if complet:
            keep = ls
        else:
            keep = [l for l in ls if l["c"].ess or not l["ok"]]
        if not keep:
            continue
        L.append(synthese.titre_table(cle).upper())
        for l in keep:
            L.append("  " + l["lab"] + " : " + l["Ed"] + " / " + l["Rd"]
                     + (" " + l["unit"] if l["unit"] else "") + " = " + l["pct"]
                     + (" OK" if l["ok"] else " NON OK") + "  [" + l["ref"] + "]")
            if complet:
                for t in formules.textes(R, l["c"])[:-1]:
                    L.append("      " + t)
        L.append("")
    L.append("Tableau 3.3 : " + ("conforme" if R.dist_ok else "NON CONFORME"))
    for x in R.dist:
        L.append("  " + x.lab + " : " + ES.nombre(x.val, 1) + " mm (min " + F(x.min, 1)
                 + (" ; max " + F(x.max, 0) if x.max is not None else "") + ") "
                 + ("OK" if x.ok else "NON OK"))
    L += ["", "Références : " + " ; ".join(sorted({ref_courte(c.ref) for c in R.checks if c.active}))]
    return "\n".join(L) + "\n"
