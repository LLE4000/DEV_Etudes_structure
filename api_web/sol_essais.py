# -*- coding: utf-8 -*-
"""Rigidité du sol (api_web/sol.py) — UN ESSAI IMPORTÉ : le tableau collé ou le fichier lu, l'aperçu de ses couches (avec ou
sans frottement), l'écart du tableau avec le calcul mesure par mesure, et sa validation.
"""
import json
from collections import OrderedDict
from typing import Dict, List, Optional

from sol import frottement as FR
from sol import lecture as LE
from sol import qc_seul as Q
from sol import rigidite as R

from . import commun as C
from . import sol_mots as SM


def _sans_fs(points) -> bool:
    """Un essai SANS frottement (cône mécanique, qc seul) : aucune de ses mesures ne porte fs."""
    return not any(p[2] is not None for p in points)


def _regler_qc_seul(imp: Dict) -> Dict:
    """Un essai sans frottement se découpe sur qc seul (sol/qc_seul.py) : l'épaisseur minimale de ses couches naturelles
    part à 0,40 m — deux mesures au pas de 20 cm. L'aperçu ne la montre pas : le découpage s'affine de lui-même."""
    if _sans_fs(imp["points"]):
        imp["h_min"] = Q.H_MIN
    return imp


def _avis_laboratoire(pre: Dict) -> str:
    return ("Tableau du laboratoire reconnu (profondeur, cote, qc) : la colonne des cotes est écartée. Surface du sondage à la cote "
            f"{C.fr(pre['surface'], 2)}.")


def _terrain_colle(f: Dict, s: Dict, texte) -> None:
    """La cote du terrain que porte le tableau d'un laboratoire (profondeur + cote = constante : sol/qc_seul.preparer_colle),
    gardée EN ATTENTE pour ce sondage — elle devient la sienne quand l'essai est versé au tableau ; un tableau sans cote
    efface celle d'un collage précédent."""
    pre = Q.preparer_colle(str(texte or ""))
    if pre["reconnu"] and pre["surface"] is not None and abs(pre["surface"]) <= SM.COTE_MAX:
        f["cotes"]["attente"][str(s["id"])] = float(pre["surface"])
    else:
        f["cotes"]["attente"].pop(str(s["id"]), None)


NOMS_LUS = {"z": "profondeur", "qc": "qc", "fs": "fs", "rf": "Rf"}


def _avis_mesures(points) -> List[str]:
    """Des mesures qu'un cône ne fait pas dans un sol (sol/lecture.plausible) : l'unité est à vérifier. Dit à l'aperçu, puis
    avec le résultat tant que l'essai est gardé (``_graves``)."""
    p, out = LE.plausible(points), []
    if p["qc_haut"]:
        out.append(f"La moitié des qc dépasse {C.nb(LE.QC_MAX)} MPa : vérifier l'unité de qc.")
    if p["rf_hors"]:
        out.append(f"Le rapport de frottement médian Rf = {C.nb(p['rf'], 1 if p['rf'] > 1 else 4)} % sort de la plage {C.nb(R.SI.RF_MIN_PLAUSIBLE)} à "
                   f"{C.nb(R.SI.RF_MAX_PLAUSIBLE)} % : vérifier les unités de qc et de fs.")
    return out


def _dit_lecture(lu: Dict, points) -> str:
    """Comment l'essai a été lu, quand cela ne va pas de soi : « qc : colonne « Pression » » (un titre que la lecture ne connaît pas),
    « qc en kg/cm², converti en MPa », « qc pris en MPa, fs en kPa » (aucune unité n'est écrite), « fs = Rf × qc ». '' pour un
    essai écrit dans les unités du module."""
    dits = [f"{NOMS_LUS[g]} : colonne «{C.NBSP}{titre[:40]}{C.NBSP}»" for g, titre in lu["places"]]
    dits += [f"{NOMS_LUS[g]} en {u}, converti{'e' if g == 'z' else ''} en {base}" for g, u, base in lu["converties"]]
    pris = [(g, u) for g, u in lu["supposees"] if g != "fs" or not _sans_fs(points)]
    if pris:
        dits.append(f"{NOMS_LUS[pris[0][0]]} pris en {pris[0][1]}" + "".join(f", {NOMS_LUS[g]} en {u}" for g, u in pris[1:]))
    return " ; ".join(dits + (["fs = Rf × qc"] if lu["rf"] else []))


def _annoncer(imp: Dict, lu: Dict) -> Dict:
    """L'essai lu, prêt pour l'aperçu : sa source dit comment il a été lu (elle reste au sondage une fois l'essai versé), ses
    avertissements ce qui n'est pas plausible."""
    dit = _dit_lecture(lu, imp["points"])
    imp["source"] += f" · {dit}" if dit else ""
    imp["avertissements"] += _avis_mesures(imp["points"])
    return _regler_qc_seul(imp)


def _lire_colle(texte: str, nom: str, nappe: float) -> Dict:
    """Un tableau collé, lu par l'analyseur de l'écran APRÈS sol/lecture.preparer : chaque colonne reconnue à son titre et
    convertie de l'unité écrite ; le tableau d'un laboratoire belge (profondeur, COTE, qc, effort total) collé tel quel
    donnait la cote pour qc et qc pour fs."""
    lu = LE.preparer(texte)
    imp = R.lire_tableau_colle(lu["texte"], nom, nappe)
    if lu["reconnu"]:
        imp["avertissements"].insert(0, _avis_laboratoire(lu))
    return _annoncer(imp, lu)


def _lire_fichier(nom: str, texte: str, nappe: float) -> Dict:
    """Un fichier d'essai, lu par l'analyseur de l'écran APRÈS sol/lecture.py (l'unité de chaque colonne : le titre d'un CSV,
    #COLUMNINFO d'un GEF). Une nappe mesurée à 0,00 m est une MESURE : sol/rigidite._attente la prend pour une absence
    (« nappe_m or nappe_defaut ») et rendait celle de la fondation — on lui donne donc 0 comme nappe par défaut."""
    bas, lu = nom.lower(), dict(LE.RIEN, texte=texte)
    if bas.endswith((".gef", ".csv", ".txt", ".asc")):
        lu = LE.preparer_gef(texte) if bas.endswith(".gef") else LE.preparer(texte, libre=False)
    au_sol = R.SI.importer(lu["texte"].encode("utf-8"), nom)["nappe_m"] == 0
    return _annoncer(R.lire_essai(nom, lu["texte"], 0.0 if au_sol else nappe), lu)


def _profil_essai(points) -> List[Dict]:
    """Le profil de CONVENTION d'un essai, pour y lire la diffusion des contraintes (``_diffusion``) : la profondeur sans
    mesure (sans module, comme elle le sera au tableau), puis le reste d'un bloc."""
    cs = Q.cellules(points)
    if not cs:
        return []
    tete = [{"h": cs[0][0], "gamma": Q.GAMMA_DEFAUT, "M": None, "nom": "—"}] if cs[0][0] > 1e-9 else []
    return tete + [{"h": cs[-1][1] - cs[0][0], "gamma": Q.GAMMA_DEFAUT, "M": 1.0, "nom": "—"}]


def _diffusion(f: Dict, profil: List[Dict], nappe, D: Optional[float] = None) -> List:
    """Ce que chaque profondeur PÈSE dans le tassement de cette fondation : par position de calcul, les tranches du moteur
    (profondeur sous le terrain naturel, Δσ·dz). Elles ne dépendent pas des modules — la diffusion de Boussinesq et le
    critère d'arrêt sur σ'v0 ne lisent que les épaisseurs et les poids — : ``profil`` porte des modules de convention.
    En pression nette nulle (la fondation pèse moins que les terres enlevées), la diffusion se lit en pression brute.
    ``D`` : la profondeur d'assise sous CE sondage (``_assise``) ; à défaut, celle de la fondation."""
    if not profil:
        return []
    p = R.parametres(f)
    D = p["D"] if D is None else float(D)
    out = []
    for pos in SM.ST.POSITIONS:
        tranches = []
        for net in ((True, False) if p["q_net"] else (False,)):
            tranches = SM.ST.tassement(profil, p["B"], p["L"], p["q"], D=D, nappe_m=nappe, critere=p["crit"], position=pos,
                                    q_net=net)["tranches"]
            if tranches:
                break
        out.append([(t["z_sous_tn"], t["delta_sigma"] * t["dz"]) for t in tranches])
    return out


def _apercu_qc(f: Dict, imp: Dict, D: Optional[float] = None) -> Dict:
    """L'aperçu d'un essai SANS frottement : ses couches (sol/qc_seul.decouper — naturelles, coupées à l'ASSISE, puis
    affinées pour CETTE fondation, jusqu'à ce que k tienne à 2 % du calcul mesure par mesure), leurs modules M = a·qc
    aux deux rapports de la fondation, les lignes du tableau des couches (h, qc, M, M haut), et ``ecart`` : ce que k
    sur ces lignes, arrondies comme elles le seront, garde d'écart avec le calcul mesure par mesure (None s'il ne se
    mesure pas : l'assise sous la fin de l'essai)."""
    a = f["qc_seul"]
    D = float(f["D"]) if D is None else float(D)
    pts = [tuple(p) for p in imp["points"]]
    poids = _diffusion(f, _profil_essai(pts), float(imp["nappe"]), D)
    couches = Q.modules(Q.decouper(pts, imp["h_min"], coupes=(D,), poids=poids), a["a_bas"], a["a_haut"])
    lignes = Q.lignes_tableau(couches)
    return {"couches": couches, "lignes": lignes, "ecart": Q.ecart_k(pts, [(x["h"], x["qc"]) for x in lignes], poids)}


ECARTS_MAX = 40
_ECARTS: "OrderedDict[str, Optional[float]]" = OrderedDict()          # les derniers écarts mesurés (``_ecart_tableau``)


def _ecart_tableau(f: Dict, s: Dict) -> Optional[float]:
    """Les couches d'un sondage né d'un essai résument-elles ENCORE ses mesures, pour la fondation du moment ? k sur le
    tableau rapporté à k mesure par mesure, moins un. Le découpage a été fait pour une assise et une taille : si elles
    changent, il peut ne plus tenir. Un essai SANS frottement : sur les épaisseurs et les pointes du tableau
    (sol/qc_seul.ecart_k). Un essai À frottement : sur ses seules LIMITES de couches, chacune prise au module de ses
    mesures (sol/frottement.ecart_limites) — ses modules ont pu être retouchés à la main, ce n'est pas un écart.
    Un essai revenu à l'aperçu (« Redécouper l'essai ») n'y change rien : k reste celui du tableau tant qu'il n'est pas versé.
    None si cela ne se mesure pas : pas d'essai gardé, une couche sans module sous la fondation.
    Gardé d'une requête à l'autre : le niveau de CHAQUE fondation de la note le lit, et il coûte huit fois le calcul du
    sondage pour un essai au pas de 2 cm."""
    if not s["points"]:
        return None
    lus = [lv for lv in (R.lire_couche(c) for c in s["couches"]) if lv["h"] > 0]
    if not lus:
        return None
    cle = json.dumps([R.parametres(f), f["nu"], SM._assise(f, s), s["nappe"], [[lv["h"], lv["qc"], lv["gamma"]] for lv in lus], s["points"]])
    if cle not in _ECARTS:
        _ECARTS[cle] = _mesurer_ecart(f, s, lus)
        while len(_ECARTS) > ECARTS_MAX:
            _ECARTS.popitem(last=False)
    _ECARTS.move_to_end(cle)
    return _ECARTS[cle]


def _mesurer_ecart(f: Dict, s: Dict, lus: List[Dict]) -> Optional[float]:
    """Le calcul de ``_ecart_tableau`` ; ``lus`` : les couches épaisses du sondage."""
    poids = _diffusion(f, [{"h": lv["h"], "gamma": lv["gamma"], "M": 1.0, "nom": "—"} for lv in lus], R.parametres(f)["nappe"], SM._assise(f, s))
    pts = [tuple(x) for x in s["points"]]
    if _sans_fs(pts):
        return Q.ecart_k(pts, [(lv["h"], lv["qc"]) for lv in lus], poids)
    ep = [lv["h"] for lv in lus]
    # (les modules de l'essai ont été tirés avec la nappe de SON aperçu, gardée sur le sondage)
    nappe = s["nappe"] if s["nappe"] is not None else R.parametres(f)["nappe"]
    return FR.ecart_limites(FR.cellules_tableau(pts, ep, nappe, float(f["nu"])), ep, poids)


def _valider_qc_seul(f: Dict, i: int) -> None:
    """« Remplir le tableau » d'un essai sans frottement : les couches du sondage remplacées par le découpage sur qc seul
    (type « — », à choisir), puis les mêmes reports que l'import de l'écran (R.valider_import) : les mesures gardées, la
    nappe de l'aperçu sur le sondage ET sur la fondation, le nom et la source de l'essai."""
    s = f["sondages"][i]
    imp = s["import"]
    lignes = [x for x in _apercu_qc(f, imp, SM._assise(f, s, True))["lignes"]]
    if not any(x["M"] > 0 for x in lignes):
        raise ValueError("Aucune couche exploitable n'a pu être formée.")
    couches = []
    for x in lignes:
        c = R.nouvelle_couche(h=x["h"], type_sol="—", qc=x["qc"], rf=0.0, M=x["M"], gamma=Q.GAMMA_DEFAUT)
        c["M_haut"] = x["M_haut"]
        couches.append(c)
    _verser(f, i, couches)


def _verser(f: Dict, i: int, couches: List[Dict]) -> None:
    """Les reports de « Remplir le tableau » (ceux de R.valider_import) : les couches du sondage remplacées, les mesures
    gardées, la nappe de l'aperçu sur le sondage ET sur la fondation (cochée), le nom et la source de l'essai."""
    s = f["sondages"][i]
    s["couches"] = couches
    SM._fixer_natures(f, s, [False] * len(couches))                              # des modules CALCULÉS (D9 a)
    R.fermer_import(f, s)
    if str(s["id"]) in f["cotes"]["attente"]:
        f["cotes"]["terrains"][str(s["id"])] = f["cotes"]["attente"].pop(str(s["id"]))


def _profil_fs(couches: List[Dict]) -> List[Dict]:
    """Le profil de CONVENTION d'un essai à frottement, pour y lire la diffusion des contraintes (``_diffusion``) : ses
    couches (celles de l'écran, ou les lignes du tableau) à leur poids ; la profondeur sans mesure reste sans module,
    comme elle le sera au tableau."""
    return [{"h": c["h"], "gamma": c["gamma"], "M": 1.0 if c.get("mesure", True) else None, "nom": "—"} for c in couches if c["h"] > 0]


def _apercu_fs(f: Dict, imp: Dict, D: Optional[float] = None) -> Dict:
    """L'aperçu d'un essai AVEC frottement : les couches de l'écran (Robertson, aux réglages de l'aperçu — ``naturelles``),
    coupées à l'ASSISE puis affinées pour CETTE fondation (sol/frottement.decouper : k tient à 2 % du calcul mesure par
    mesure, aux deux bornes du module) ; les lignes du tableau des couches ; ``complet`` (False : une couche entière
    sans module) ; ``ecart`` : ce que k sur ces lignes, arrondies comme elles le seront, garde d'écart avec le calcul
    mesure par mesure (None s'il ne se mesure pas). ValueError si le découpage de l'écran échoue (R.decouper)."""
    D = float(f["D"]) if D is None else float(D)
    pts = [tuple(p) for p in imp["points"]]
    nappe, nu = float(imp["nappe"]), float(f["nu"])
    nat = R.decouper(pts, nappe, imp["seuil"], imp["h_min"], nu)
    r = FR.decouper(pts, nat, nappe, nu, coupes=(D,), poids=_diffusion(f, _profil_fs(nat), nappe, D))
    lignes = FR.lignes_tableau(r["couches"])
    return {"couches": r["couches"], "lignes": lignes, "complet": r["complet"], "naturelles": nat,
            "ecart": FR.ecart_k(r["cellules"], lignes, _diffusion(f, _profil_fs(lignes), nappe, D))}


def _valider_fs(f: Dict, i: int) -> None:
    """« Remplir le tableau » d'un essai à frottement : les couches du sondage remplacées par le découpage VÉRIFIÉ (Rf, les
    deux modules au millième, le poids, Ic et la classe de Robertson — qui nomme la couche, le type de la base restant
    à choisir), puis les reports de l'écran. R.valider_import, lui, verse les couches de l'écran telles quelles : une
    par nature de sol, à cheval sur l'assise, le module bas arrondi au dixième, le type tiré des mots de la classe."""
    lignes = _apercu_fs(f, f["sondages"][i]["import"], SM._assise(f, f["sondages"][i], True))["lignes"]
    if not lignes:
        raise ValueError("Aucune couche exploitable n'a pu être formée.")
    couches = []
    for x in lignes:
        c = R.nouvelle_couche(h=x["h"], type_sol=x["type"], qc=x["qc"], rf=x["rf"], M=x["M"], gamma=x["gamma"])
        c["M_haut"], c["Ic"], c["sbt"] = x["M_haut"], x["Ic"], x["sbt"]
        couches.append(c)
    _verser(f, i, couches)
