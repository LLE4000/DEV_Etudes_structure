# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Flambement » (31/12/2026) — ``api_web/note_planches.py``.

Une planche par barre : à gauche ses deux plans de flambement, puis ses données ; à droite la section (sa classe, sa résistance), le
flambement autour de chaque axe, celui par torsion d'un I ou d'un H — chaque formule, puis ce qu'elle compare — et ce qui n'est pas
vérifié. Les nombres, les formules et les dessins sont ceux de l'écran (``api_web/flambement.py``, ``dessin_flambement.py``)."""
from typing import Dict, List, Optional

from acier.flambement import moteur as MO
from acier.flambement import section as SE
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI

from . import commun as C
from . import dessin_flambement as DF
from . import flambement as F
from . import note_planches as NP

NOTE = NP.Note("Flambement", "barres", "aucune barre", FI.PlancheAFigures.LEGENDE_GARDE)
# le nom de chaque grandeur de la section (``flambement._fiche``) ; I_y et I_z, i_y et i_z : le même
NOMS = {"A": "Aire", "I": "Inertie", "i": "Rayon de giration", "I_t": "Torsion", "I_w": "Gauchissement", "masse": "Masse"}

CALCULEES = ("A_eff", "f_y", "classe")      # (elles sont dans les formules de la section)
PART = 0.36                       # la part du panneau de gauche que prend la section ; le reste : les deux plans


def _titre(b: Dict, i: int) -> str:
    return b.get("nom") or f"P{i + 1}"


def _pct(taux: float) -> str:
    return f"{C.fr(C.pct(taux, 1), 1)} %"


def _verdict(r: Dict, indice: str, Rd: float, taux: float) -> Dict:
    return {"texte": f"$N_{{Ed}}$ = {F._nEd(r['N'])} kN {'≤' if taux <= 1 else '>'} $N_{{{indice},Rd}}$ = {F._Rd(r, Rd)} kN", "riche": True,
            "etat": NP.BANDES[C.niveau(taux)], "cale": _pct(taux)}


def _bloc(titre: str, lignes: List[Dict], verdict: Dict) -> Dict:
    """Une vérification : ses formules (la dernière, le taux, est dans le verdict), puis ce qu'elle compare."""
    return {"titre": titre, "entier": 0.62, "verdicts": [verdict], "items": NP.formules(lignes[:-1]) + [("k", 0)]}


def _taux(r: Dict, cle: str) -> float:
    return next(v["taux"] for v in r["verifications"] if v["cle"] == cle)


def _verifs(r: Dict) -> List[Dict]:
    sec, T = r["section"], r["torsion"]
    out = [_bloc("Section — §6.2.4", F._classe_lignes(r), _verdict(r, "c", sec["NcRd"], _taux(r, "section")))]
    for a in ("y", "z"):
        ax = r["axes"][a]
        out.append(_bloc(f"Flambement autour de {ax['nom']} — §6.3.1", F._axe_lignes(r, a), _verdict(r, f"b,{ax['nom'][0]}", ax["NbRd"], ax["taux"])))
    if T:
        out.append(_bloc("Flambement par torsion — §6.3.1.4", F._torsion_lignes(r), _verdict(r, "b,T", T["NbRd"], T["taux"])))
    return out + [NP.textes("Hypothèses", (F.NOUVEAU, *r["avertissements"][1:], f"Non vérifiés : {F.non_verifies(r)}"))]


def _planche(b: Dict, r: Dict, i: int) -> Dict:
    p = SE.profil(b["profil"])
    blocs = [("BARRE", [("Profilé", "", F._nom(r["profil"]), ""), ("Nuance", "", r["nuance"], ""), ("Longueur", "L", F._L(b["L"]), "m"),
                        ("Compression", "N_{Ed}", F._nEd(b["N"]), "kN")]),
             ("SECTION", [(NOMS.get(s) or NOMS[s[0]], RI.tex(s) if s != "masse" else "", v, u) for s, v, u in F._fiche(p, r) if s not in CALCULEES]),
             ("COEFFICIENTS", [("Section", RI.tex("γ_M0"), F._g(b["gamma_M0"]), ""), ("Flambement", RI.tex("γ_M1"), F._g(b["gamma_M1"]), "")])]
    titre = f"{F._nom(r['profil'])} · {r['nuance']} · L = {F._L(b['L'])} m"
    section, _ = FI.lisible(lambda k: DF.section("note_s", p, {**r, "courbes": {}}, [], k=k), NP.S.coupe_w * PART, None, 6.0)
    if r["statut"] == MO.IMPOSSIBLE:
        refus = {"titre": "Calcul impossible", "verdicts": [{"texte": RI.auto(r["motif"]), "etat": "ko", "riche": True}], "items": [("k", 0)]}
        return NP.planche(_titre(b, i), titre, blocs, verifs=[refus], etat=NP.ETATS["x"], **NP.panneau("SECTION", (section, PART)))
    plans, _ = FI.lisible(lambda k: DF.barre("note", r, F._extents(p), _titre(b, i), k, resultats=False), NP.S.coupe_w * (1 - PART), None, 6.0)
    return NP.planche(_titre(b, i), titre, blocs, verifs=_verifs(r), etat=NP.ETATS[C.niveau(r["taux_max"])], acier=f"η max {_pct(r['taux_max'])}",
                      **NP.panneau("SECTION ET PLANS DE FLAMBEMENT", (section, PART), (plans, 1 - PART)))


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, F._calculer, _planche)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
