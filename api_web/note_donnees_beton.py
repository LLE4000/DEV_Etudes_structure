# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Données béton » (31/12/2026) — ``api_web/note_planches.py``.

Une planche par consultation : le tableau de sa rubrique, la ligne ouverte marquée, puis d'où viennent ses valeurs. Une
consultation : aucun verdict. Les valeurs et les formules sont celles de l'écran (``api_web/donnees_beton.py``) ; le tableau des
armatures et ceux de l'enrobage, ceux de leurs notes. Une consultation des ancrages attend les tableaux du bureau : elle ne
s'imprime pas."""
from typing import Dict, List, Optional

from beton.armatures import dessins as DS
from beton.armatures import tableau as T
from beton.donnees import consultation as K
from beton.donnees import ec2 as EC
from beton.enrobage import donnees as ED
from beton.enrobage import moteur as EM
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI

from . import commun as C
from . import dessin_enrobage as DE
from . import donnees_beton as D
from . import note_armatures as NA
from . import note_enrobage as NE
from . import note_planches as NP

NOTE = NP.Note("Données béton", "consultations", "aucune valeur", "Valeurs de l'EN 1992-1-1, de l'EN 1992-1-2 et de la méthode du bureau.",
               "{}")


def _table(titre: str, colonnes, lignes: List[Dict], ouverte: Dict) -> Dict:
    """Le tableau d'une rubrique sur toute la page, la ligne ouverte marquée ; ``colonnes`` : (clé, symbole, nom, unité, décimales, …)."""
    cols = FI.colonnes(NP.PAGE, ("", 52, "left"), *((RI.auto(s) + (f" ({u})" if u else ""), 56, "right") for _k, s, _n, u, _d, _g in colonnes))
    return {"titre": titre, "items": [("tab", cols, [[("lab", li["nom"], True, li["nom"] == ouverte["nom"])]
                                                     + [NP.case(C.fr(li[k], d), li["nom"] == ouverte["nom"]) for k, _s, _n, _u, d, _g in colonnes] for li in lignes])]}


def _formules(groupes) -> List[Dict]:
    return NP.colonnes(*([{"titre": t.replace(" · ", " — "), "items": NP.formules(li)}] for t, li in groupes))


def _classes(c: Dict) -> Dict:
    x = D._classe(c)
    return dict(blocs=[], bande=False, larges=[_table("Classes de béton", K.COLONNES_CLASSES, K.classes(), x)], verifs=_formules(D.formules_classe(x)))


def _aciers(c: Dict) -> Dict:
    lignes = K.aciers()
    x = next(a for a in lignes if a["nuance"] == c["aciers"]["fyk"])
    sources = NP.textes("Sources", (f"f_yd du bureau : γ_s = {C.nb(K.GAMMA_S_BUREAU)}, comme le calcul des poutres, des dalles et des prédalles.",
                                    f"f_yd de l'EN 1992-1-1 : γ_s = {C.nb(EC.GAMMA_S)}, {EC.SOURCE_GAMMA_S}.", f"E_s : {EC.SOURCE_E_S}."))
    return dict(blocs=[], bande=False, larges=[_table("Aciers d'armature", K.COLONNES_ACIERS, lignes, x)], verifs=[*_formules(D.formules_acier(x)), sources])


def _armatures(c: Dict) -> Dict:
    d = c["armatures"]["d"]
    li = next(x for x in T.tableau()["lignes"] if x["d"] == d)
    return dict(blocs=[], larges=[NA.tableau(lambda x, _colonne: x == d)], verifs=_formules(D.formules_barre(li)),
                **NP.panneau("DIAMÈTRES À L'ÉCHELLE", (DS.diametres("note", d), 1.0)))


def _durabilite(c: Dict) -> Dict:
    e = c["enrobages"]
    res = EM.calculer(D._element_enrobage(c))
    titre, description, exemples, quand = ED.EXPOSITION_INFO[e["classe_expo"]]
    svg, _ = FI.lisible(lambda k: DE.coupe("note", res), NP.S.coupe_w, None, 6.0)
    return dict(blocs=[("DALLE, SANS ÉTRIER", [("Exposition", "", e["classe_expo"], ""), ("Classe structurale", "", e["classe_struct"], "")]),
                       ("ARMATURES", [("Barres", "Ø", str(e["diam_barre"]), "mm"), ("Tolérance", RI.tex("Δc_dev"), str(e["delta_dev"]), "mm")])],
                verifs=NP.colonnes([NE.durabilite(res)], [NP.textes(f"Exposition {e['classe_expo']}", (f"{titre}.", description, f"Exemples : {exemples}", f"La choisir : {quand}"))]),
                **NP.panneau("COUPE DE LA DALLE", (svg, 1.0)))


def _feu(c: Dict) -> Dict:
    r = c["enrobages"]["r"]
    blocs = [{"titre": f"{t} — tableau {EM.TABLEAUX_FEU[t]}", "items": [NE.table_feu(t, r, w=NP.S.largeur_colonne({"bande": False}))] + ([("pr", RI.auto(ED.SOURCES_FEU[t]))] if ED.SOURCES_FEU.get(t) else [])}
             for t, _ in D.FEU_ELEMENTS]
    return dict(blocs=[], bande=False, verifs=NP.colonnes(blocs[:2], blocs[2:] + [NP.textes("Hypothèse", [ED.CAPTION_FEU])]))


def _ancrages(c: Dict) -> Dict:
    t = D._tableau_ancrage(c, D._ancrages())
    i, col = D._ligne_ancrage(c, t), t["colonnes"]
    cols = FI.colonnes(NP.PAGE, (f"{col['titre']} ({col['unite']})", 120, "left"), *((str(v), 40, "right") for v in col["valeurs"]))
    lignes = [[("lab", RI.auto(li["libelle"]), True, k == i)] + [NP.case("—" if v is None else C.nb(v, 3), k == i) for v in li["valeurs"]] for k, li in enumerate(t["lignes"])]
    return dict(blocs=[], bande=False, larges=[{"titre": f"{t['titre']} ({t['unite']})", "items": [("tab", cols, lignes)]}],
                verifs=[NP.textes("Source", [t["source"], *t["conditions"], *t["notes"]])])


RUBRIQUES = {"classes": _classes, "aciers": _aciers, "armatures": _armatures, "enrobages": lambda c: (_feu if c["enrobages"]["tableau"] == "feu" else _durabilite)(c),
             "ancrages": _ancrages}


def _planches(c: Dict, d: Dict, i: int) -> List[Dict]:
    if c["rubrique"] == "ancrages" and not d["tableaux"]:
        return []
    return [NP.planche(c.get("nom") or f"Consultation {i + 1}", D._resume_court(c), **RUBRIQUES[c["rubrique"]](c))]


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, lambda _c: D._ancrages(), _planches)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
