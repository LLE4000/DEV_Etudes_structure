# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Catalogue des profilés » (31/12/2026) — ``api_web/note_planches.py``.

Une planche par recherche : la section cotée du profilé ouvert, puis ses propriétés, chacune une fois, avec sa formule et ses
valeurs ; les profilés comparés, s'il y en a, sur une page à la suite. Une consultation : aucun verdict. Les valeurs, les formules
et les dessins sont ceux de l'écran (``api_web/catalogue.py``). Une recherche sans profilé ne s'imprime pas."""
import re
from typing import Dict, List, Optional

from acier.profiles import catalogue as CAT
from acier.profiles import consultation as CO
from acier.profiles import familles as F
from acier.profiles.designation import ecrite
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI

from . import catalogue as K
from . import commun as C
from . import dessin_catalogue as D
from . import note_planches as NP

NOTE = NP.Note("Catalogue des profilés", "recherches", "aucun profilé", "Profilés laminés, creux et reconstitués — propriétés du contour exact.", "{}")
SANS_FORMULE = {"Flexion autour de y-y": "Flexion y-y", "Flexion autour de z-z": "Flexion z-z", "Torsion et gauchissement": "Torsion", "Axes principaux": "Axes principaux"}
COLONNES = FI.colonnes(NP.LARGE, ("", 84, "left"), ("", 26, "left"), ("Formule", 138, "left"), ("Valeurs", 156, "left"), ("", 58, "right"))


def _symbole(c: str) -> str:
    lib = C.en_texte(K.symbole(c))
    return lib if c in ("masse", "perimetre") else f"${RI.tex(lib)}$"


def _formule(x: str) -> str:
    """Un membre de formule, composé ; la norme qui le suit (« … (EN 10219-2 annexe B) ») reste un texte."""
    t, clause, norme = x.partition(" (EN ")
    return f"${FI.unites(RI.tex(t))}${clause}{norme}" if t else ""


def _proprietes(p: Dict) -> Dict:
    """Les propriétés du profilé, groupe par groupe ; celles que l'écran donne sans formule, à leur rang dans la fiche."""
    fiche, lignes, notes = {g: props for g, props in CO.fiche(p)}, [], []
    for titre, fx in K.formules(p):
        nom, _, clause = titre.rstrip(")").partition(" (")
        rangs = {li["cle"]: (_formule(li["parts"][0]), *((RI.auto if li["dit"] else _formule)(x) for x in (li["parts"][1:] + [""])[:2]), li["res"]) for li in fx}
        if titre in SANS_FORMULE:
            rangs = {c: rangs.get(c) or (_symbole(c), "contour exact (formule de Green)" * (c[0] == "I"), "", f"{v} {u}")
                     for c, _l, v, u, _a in fiche[SANS_FORMULE[titre]]}
        for i, (sym, formule, valeurs, res) in enumerate(rangs.values()):
            groupe = ("lab", nom, True) if i == 0 else ("ref", clause + ")" * titre.endswith("))") if i == 1 else "")
            lignes.append([groupe, ("lab", sym), ("lab", formule), ("lab", valeurs), ("num", res, True)])
        notes += [f"{li['parts'][0]} : {li['note']}." for li in fx if li["note"]]
    return {"titre": "Propriétés", "items": [("tab", COLONNES, lignes), *(("pr", RI.auto(x)) for x in notes)]}


def _fiche(r: Dict, v: Dict, i: int) -> Dict:
    p = v["p"]
    f, dims = F.FAMILLES[p["famille"]], dict(CO.fiche(p))
    svg, _ = FI.lisible(lambda k: D.section("note", p, k=k, borner=True), NP.S.coupe_w, 330.0, 6.5)
    ligne = lambda c, _l, val, u, _a: (K.NOMS_DIM.get(c, "").capitalize(), _symbole(c).strip("$"), val, u)            # noqa: E731
    blocs = [("DIMENSIONS", [ligne(*x) for x in dims["Dimensions"] if x[0] != "d_ame"])]
    for centre, cles in (("CENTRE DE GRAVITÉ", ("yc", "zc")), ("CENTRE DE TORSION", ("y_s", "z_s"))):      # (0 ; 0 : tout est symétrique)
        lus = [x for x in dims.get("Position", ()) if x[0] in cles]
        if any(CAT.formater(0.0, x[0]) != x[2] for x in lus):
            blocs.append((centre, [ligne(*x) for x in lus]))
    if K._bornes_actives(r):
        bornes = [(f["cle"], " ; ".join(f"{s} {C.saisie(x)}" for s, x in (("≥", f["min"]), ("≤", f["max"])) if x is not None)) for f in r["filtres"]]
        blocs.append(("FILTRES", [("", _symbole(c).strip("$"), x, CAT.UNITE.get(c, "")) for c, x in bornes if c and x]))
    return NP.planche(r.get("nom") or f"Recherche {i + 1}", ecrite(p["nom"]), blocs, [_proprietes(p)], [NP.textes("À savoir", [x for x, _grave in K.avertissements(p)])],
                      acier=f"{f['libelle']} — {re.sub(r' .Euronorm.*', '', f['norme'])}", **NP.panneau("SECTION", (svg, 1.0), hmax=330.0))


def _comparaison(r: Dict, v: Dict, i: int) -> Dict:
    comp = v["comp"]
    svg, _ = FI.lisible(lambda k: D.comparaison("note", comp, k, 3 if len(comp) > 3 else 0), NP.S.coupe_w, None, 6.5)
    cols = FI.colonnes(NP.LARGE, ("", 60, "left"), *((ecrite(p["nom"]), 60, "right") for p in comp))
    lignes = [[("lab", _symbole(c) + (f" ({CAT.UNITE[c]})" if CAT.UNITE.get(c) else ""))] + [("num", x) for x in vals]
              for c, _, vals in CO.comparaison(comp, CO.colonnes_comparaison(v["cols"]))]
    return NP.planche(r.get("nom") or f"Recherche {i + 1}", "Comparaison", [], [{"titre": "Propriétés", "items": [("tab", cols, lignes)]}],
                      **NP.panneau("SECTIONS À LA MÊME ÉCHELLE", (svg, 1.0)))


def _planches(r: Dict, v: Dict, i: int) -> List[Dict]:
    return ([_fiche(r, v, i)] if v["p"] else []) + ([_comparaison(r, v, i)] if len(v["comp"]) > 1 else [])


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, K._vue, _planches)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
