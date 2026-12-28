# -*- coding: utf-8 -*-
"""L'état d'une étude de soudures : des cas (configuration, paramètres,
efforts, méthode), la vérification complète d'un cas, le fichier JSON.
Une seule source : l'écran du site (``api_web/soudures.py``) tient ce dictionnaire.
"""
import copy
import json
import math
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from acier import ecriture as ECR
from acier import materiaux as MA
from acier.formats import mm_fr
from acier.bibliotheques import DB
from acier.resistances import fu_bw_cordon

from . import configurations as CF
from . import controles as CT
from . import criteres as K
from . import deux_plats as DP
from . import doublons as DBL
from . import mecanique as MC
from . import migration as MG
from . import referentiel as RF
from . import topologie as TP
from .affichage import bande, ecart, gorge_soudure, nombre, saisie, taux_texte
from .arc import angle_degres
from .cordon import A_MIN
from .groupe import Groupe

# 2 (04/12/2026) : les doublons, la mécanique exposée, deux plats, le référentiel figé, les clés v2 des cordons libres ;
# une note de la version 1 se relit, recalculée, sa convention d'origine gardée (``migration``)
VERSION = MG.VERSION
# Le statut d'un cas (``controles`` : la règle, les familles de contrôles). « ATTENTION » n'en est plus un (constat du
# cahier, 03/12/2026) : la bande 95–100 % est une COULEUR, avec les seuils du site (``affichage``) ; le seuil 0,85 que le
# moteur et la note gardaient pour elle n'existe plus.
CONFORME, NON_CONFORME, A_VERIFIER, A_CORRIGER, IMPOSSIBLE = CT.CONFORME, CT.NON_CONFORME, CT.A_VERIFIER, CT.A_CORRIGER, CT.IMPOSSIBLE
# les noms d'avant, gardés pour les appelants (l'écran Streamlit, la note, les tests) : les mêmes statuts
OK, NOK, REFUS = CONFORME, NON_CONFORME, IMPOSSIBLE


# ------------------------------------------------------------------ cas et état
def methode_defaut() -> Dict:
    # « plafond_compression » : la convention interne |σ⊥| (criteres.PLAFOND_COMPRESSION), désactivée par défaut — une
    # note d'avant n'a pas la clé : depuis_json la complète par ce défaut, c'est-à-dire par l'EC3 (plafond signé)
    return {"mode": K.EUROCODE, "ec": K.DIRECTIONNELLE, "gamma_M2": K.GAMMA_M2, "k": K.K_BUREAU, "g": K.G_KG, "gamma_F": K.GAMMA_F_EQUIV,
            "plafond_compression": False}


CLES_METHODE = ("mode", "ec", "gamma_M2", "k", "g", "gamma_F", "plafond_compression")


def methode_de(m: Dict) -> K.Methode:
    """L'objet ``criteres.Methode`` d'un cas (ses clés lues une à une ; une clé absente prend son défaut)."""
    d = methode_defaut()
    return K.Methode(**{k: (m[k] if k in m else d[k]) for k in CLES_METHODE})


def nouveau_cas(config: str = "C3", nom: Optional[str] = None) -> Dict:
    return {"nom": nom or f"{config} · {CF.CONFIGS[config]['libelle']}", "config": config,
            "params": copy.deepcopy(CF.PARAMS_DEFAUT[config]), "efforts": copy.deepcopy(CF.EFFORTS_DEFAUT[config]),
            "methode": methode_defaut(), "referentiel": RF.defaut()}


def changer_config(cas: Dict, config: str) -> None:
    """Change la configuration d'un cas : paramètres et efforts par défaut
    de la nouvelle, nuances et méthode conservées."""
    nuances = {k: cas["params"].get(k) for k in ("nuance_A", "nuance_B") if cas["params"].get(k)}
    cas["config"] = config
    cas["params"] = {**copy.deepcopy(CF.PARAMS_DEFAUT[config]), **nuances}
    cas["efforts"] = copy.deepcopy(CF.EFFORTS_DEFAUT[config])
    if cas["nom"].startswith("C") and "·" in cas["nom"]:
        cas["nom"] = f"{config} · {CF.CONFIGS[config]['libelle']}"


def nouvel_etat() -> Dict:
    return {"version": VERSION, "cas": [nouveau_cas("C3")], "actif": 0,
            "identification": {"projet": "", "partie": "", "indice": "0"}}


def cas_actif(etat: Dict) -> Dict:
    return etat["cas"][etat["actif"]]


def vers_json(etat: Dict) -> str:
    return json.dumps(etat, ensure_ascii=False, indent=1)


def depuis_json(texte: str) -> Dict:
    """Une note relue : sa VERSION lue (``migration`` : une note de la version 1 est migrée, chaque cas garde son
    ``origine`` ; une version plus récente que le moteur est refusée), puis les clés manquantes complétées. Aucune clé de
    la note n'est ôtée (la vieille clé « cordons » des cordons libres devient « elements »)."""
    try:
        d = json.loads(texte)
    except ValueError:                                     # (le message de json est en anglais)
        raise ValueError("ce n'est pas un fichier JSON") from None
    if not isinstance(d, dict) or "cas" not in d or not d["cas"]:
        raise ValueError("fichier de soudures sans cas")
    MG.migrer(d)
    for c in d["cas"]:
        if c.get("config") not in CF.CONFIGS:
            raise ValueError(f"configuration inconnue : {ECR.repete(c.get('config'))}")
        c.setdefault("referentiel", RF.defaut())
        c.setdefault("methode", methode_defaut())
        for k, v in methode_defaut().items():
            c["methode"].setdefault(k, v)
        c.setdefault("params", {})
        if c["config"] == "C8" and "elements" not in c["params"] and "cordons" in c["params"]:
            c["params"]["elements"] = CF.elements_c8(c["params"])      # ancien fichier : segments seuls
            del c["params"]["cordons"]
        MG.reprendre(c)
        for k, v in CF.PARAMS_DEFAUT[c["config"]].items():
            c["params"].setdefault(k, copy.deepcopy(v))
        for k, v in CF.EFFORTS_DEFAUT[c["config"]].items():
            c.setdefault("efforts", {}).setdefault(k, v)
    d.setdefault("actif", 0)
    d["actif"] = min(max(0, int(d["actif"])), len(d["cas"]) - 1)
    d.setdefault("identification", {"projet": "", "partie": "", "indice": "0"})
    d["version"] = VERSION
    return d


# ------------------------------------------------------------------ aciers
def nuances() -> Dict[str, Dict]:
    return {a["n"]: a for a in DB["aciers"]}


# Une pièce d'épaisseur inconnue (cordons libres) : f_u de la bande 3 < t ≤ 40 mm, commune à tous les tableaux de
# l'ANB repris (3.3, 3.4, 3.8 à 3.11) — la plus petite f_u jusqu'à 100 mm (tableau 3.3 ANB : « < 3 » 360/430/510, « ≥ 3
# ≤ 100 » 360/410/470) ; pas de f_y : sans épaisseur, aucune pleine pénétration ne se vérifie.
T_FU_INCONNUE = 40.0


def _piece(nz: Dict[str, Dict], nom: str, ep) -> Dict:
    """Une pièce : sa nuance (S235 si inconnue, comme avant), β_w (EN 1993-1-8, tableau 4.1), et f_y, f_u de SON
    épaisseur (``CF.epaisseurs`` ; acier/materiaux.py, NBN EN 1993-1-1 ANB:2018 3.2.1(1), tableaux 3.3 ANB à 3.11 ANB)
    avec le texte de leur domaine d'épaisseur. MA.HorsTable (ValueError) au-delà du tableau : aucune valeur inventée."""
    a = nz.get(nom, nz["S235"])
    if ep is None:
        return {"n": a["n"], "bw": a["bw"], "t": None, "produit": "lamine", "fy": None, "fu": MA.fu(a["n"], T_FU_INCONNUE),
                "domaine_fy": None, "domaine_fu": "épaisseur non saisie : " + _bande(MA.source(a["n"], T_FU_INCONNUE, "lamine", "fu"))}
    t, produit = ep
    return {"n": a["n"], "bw": a["bw"], "t": float(t), "produit": produit, "fy": MA.fy(a["n"], t, produit), "fu": MA.fu(a["n"], t, produit),
            "domaine_fy": MA.source(a["n"], t, produit, "fy"), "domaine_fu": MA.source(a["n"], t, produit, "fu")}


def _bande(source: str) -> str:
    """La bande d'épaisseur d'une référence de MA.source (« tableau 3.3 ANB (EN 10025-2:2004, S355JR), 16 < t ≤ 40 mm »
    → « 16 < t ≤ 40 mm »)."""
    return source.rsplit("), ", 1)[-1]


def acier_cordon(params: Dict, config: Optional[str] = None) -> Dict:
    """fu et βw de référence du cordon : la pièce la plus faible (EN 1993-1-8 §4.5.3, Tab. 4.1) ; fy_min : la plus
    faible des deux pour la pleine pénétration (§4.7.1). Chaque pièce à SON épaisseur (``CF.epaisseurs`` : A le support,
    B la pièce rapportée ; option a de l'ANB, f_y et f_u selon l'épaisseur). ``config`` : la configuration du cas — sans
    elle, la plus grande épaisseur saisie pour les deux pièces (du côté sûr). fy_min None : épaisseur inconnue (C8)."""
    nz = nuances()
    ep = CF.epaisseurs(config, params)
    A = _piece(nz, params.get("nuance_A", "S235"), ep["A"])
    B = _piece(nz, params.get("nuance_B", "S235"), ep["B"])
    fu, bw = fu_bw_cordon(B["fu"], B["bw"], A["fu"], A["bw"])
    ref = B if B["fu"] <= A["fu"] else A
    if A["fy"] is None or B["fy"] is None:
        py = None
    else:
        py = B if B["fy"] <= A["fy"] else A
    return {"fu": float(fu), "bw": float(bw), "nuance_ref": ref["n"], "fy_min": None if py is None else float(py["fy"]), "A": A, "B": B,
            "piece_fu": "B" if ref is B else "A", "domaine_fu": ref["domaine_fu"], "t_fu": ref["t"],
            "piece_fy": None if py is None else ("B" if py is B else "A"), "domaine_fy": None if py is None else py["domaine_fy"],
            "t_fy": None if py is None else py["t"], "nuance_fy": None if py is None else py["n"],
            "hypothese": ep.get("hypothese")}       # une épaisseur non saisie et supposée (support « plat » de C3, C4)


def fy_paroi_rapportee(ac: Dict, t: float) -> float:
    """f_y d'une paroi de la pièce RAPPORTÉE B (un plat, une semelle t_f, une âme t_w, une paroi de tube) à SA propre
    épaisseur t, avec la nuance et le produit de B (acier/materiaux.py, NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a)."""
    B = ac["B"]
    return MA.fy(B["n"], float(t), B["produit"])


def gorge_pleine(ac: Dict, t: float, gamma_M2: float = K.GAMMA_M2) -> Dict:
    """La gorge de « pleine résistance » d'une paroi de la pièce rapportée d'épaisseur t : deux cordons d'angle aussi
    résistants que CETTE paroi tirée (``criteres.gorge_pleine_resistance``). C'est une exigence de SUR-résistance : sa f_y
    est celle de la paroi concernée, à SA propre épaisseur (``fy_paroi_rapportee``) — ni la f_y la plus faible des deux
    pièces (celle de la vérification d'une pleine pénétration, §4.7.1), ni celle d'un profilé lu à max(t_f, t_w) quand la
    paroi est son âme : prise plus basse, la gorge exigée serait trop petite (côté non sûr). f_u et β_w : l'acier de
    référence du cordon, la pièce la plus faible (EN 1993-1-8 §4.5.3.2(6)). Rend aussi ``fy`` et son ``domaine_fy``."""
    B = ac["B"]
    fy = fy_paroi_rapportee(ac, t)
    gp = K.gorge_pleine_resistance(float(t), fy, ac["fu"], ac["bw"], gamma_M2)
    return dict(gp, fy=fy, domaine_fy=MA.source(B["n"], float(t), B["produit"], "fy"), nuance=B["n"])


def _texte_piece(ac: Dict, cle: str, grandeur: str) -> str:
    p = ac[cle]
    lg = MA.ligne(p["n"], p["produit"])
    tab = lg["tableau"]
    dom = p["domaine_" + grandeur]
    # un nom gardé des anciennes notes (MA.ALIAS, décision écrite : docs/site/BIBLIOTHEQUES.md) dit sur quelle ligne de
    # l'ANB il est lu — « S355 (fu 490) » annonce une f_u que le calcul ne prend pas (470) : audit du 28/11/2026, SDR-10
    n = f"{p['n']} (lue comme {lg['designation']})" if p["n"] in MA.ALIAS else p["n"]
    if p["t"] is None:
        return f"pièce {cle}, {n}, {dom}, tableau {tab}"
    return f"pièce {cle}, {n} de {saisie(p['t'])} mm : {_bande(dom)}, tableau {tab}"         # « IPE 300 : 10,7 mm »


def texte_fu(ac: Dict) -> str:
    """« pièce B, S355 de 10 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB » : d'où vient la f_u retenue (la pièce, sa nuance,
    son épaisseur, la bande et le tableau de l'ANB)."""
    return _texte_piece(ac, ac["piece_fu"], "fu")


def texte_fy(ac: Dict) -> Optional[str]:
    """« pièce A, S235 de 20 mm : 16 < t ≤ 40 mm, tableau 3.3 ANB » : d'où vient la f_y retenue ; None sans épaisseur."""
    if ac.get("piece_fy") is None:
        return None
    return _texte_piece(ac, ac["piece_fy"], "fy")


def texte_hypothese(ac: Optional[Dict]) -> Optional[str]:
    """« pièce A (plat support) : épaisseur non saisie, prise égale à t = 10 mm » : l'épaisseur que le calcul SUPPOSE
    (``configurations.epaisseurs``) ; l'aide des aciers, les hypothèses de la fenêtre de calcul et la note l'écrivent.
    None quand toutes les épaisseurs sont saisies ou lues au catalogue."""
    return (ac or {}).get("hypothese")


# ------------------------------------------------------------------ vérification
def _position(cordon, s: float, theta: Optional[float] = None) -> str:
    """Où est un point vérifié : « haut », « bas », « gauche », « droite », « milieu » sur un segment (selon son axe) ; sur
    un arc, son ANGLE autour du centre (« θ = 110,6° », virgule décimale) — avant le 03/12/2026, un point de cercle se
    nommait d'après sa corde (« pourtour (1), bas » pour le point de droite)."""
    if getattr(cordon, "est_arc", False):
        t = cordon.theta(s) if theta is None else theta
        return "θ = " + nombre(angle_degres(t), 1) + "°"
    ea = cordon.e_a
    if abs(ea[1]) > 0.7:
        return ("bas" if ea[1] > 0 else "haut") if s == 0.0 else ("haut" if ea[1] > 0 else "bas") if s == 1.0 else "milieu"
    if abs(ea[0]) > 0.7:
        return ("gauche" if ea[0] > 0 else "droite") if s == 0.0 else ("droite" if ea[0] > 0 else "gauche") if s == 1.0 else "milieu"
    return "début" if s == 0.0 else "fin" if s == 1.0 else "milieu"


def _message_discontinu(d: Dict, t_min: Optional[float]) -> str:
    """Ce que dit une soudure posée par tronçons (les FAITS ; le verdict est son contrôle, ``controles.discontinu``). Les
    nombres à la française (``affichage``) : la longueur d'un tronçon telle que saisie ; l'espacement comparé à sa limite
    (``controles.limites_espacement``), jamais écrit égal à elle s'il la dépasse ; les limites 12 t et 16 t exactes (avant,
    à l'entier : « 12 t = 128 » pour 128,4)."""
    n, l, esp = int(d["n"]), float(d["l"]), d.get("espacement")
    if n == 1 and d.get("ferme"):
        return f"Soudure discontinue ({d['nom']}) : 1 tronçon de {saisie(l)} mm sur un pourtour de {nombre(float(d.get('L') or 0), 0)} mm"
    if esp is None:
        return f"Soudure discontinue ({d['nom']}) : {n} tronçon de {saisie(l)} mm"
    # §4.3.2.2 (fig. 4.1) : espace libre ≤ min(200 mm ; 12 t) pour une pièce comprimée OU cisaillée, ≤ min(200 mm ; 16 t)
    # tendue (audit du 28/11/2026, SDR-07 : les deux limites sont dites). Le verdict n'est plus « DÉPASSÉ » : la figure
    # vise les éléments composés, son applicabilité dépend du détail (03/12/2026, ``controles.discontinu``).
    lim = (f" ≤ min(200 mm ; 12 t = {saisie(12 * t_min)} en compression ou cisaillement ; 16 t = {saisie(16 * t_min)} en traction) "
           f"pour t = {saisie(t_min)} mm"
           if t_min else " ≤ min(200 mm ; 12 t en compression ou cisaillement ; 16 t en traction)")
    return (f"Soudure discontinue ({d['nom']}) : {n} tronçon{'s' if n > 1 else ''} de {saisie(l)} mm, espacement "
            f"{ecart(esp, CT.limites_espacement(t_min)[0])} mm ; EN 1993-1-8 §4.3.2.2 : espacement{lim}")


def _bout_a_bout(d: Dict, cordons: List) -> bool:
    """La soudure discontinue ``d`` est-elle une pénétration partielle sans cordon d'angle ? Ses cordons : ceux dont la chaîne (« nom ·
    tronçon k ») commence par le mot du gabarit (``d["cordons"]`` : « semelle »), ou porte exactement le nom d'un cordon libre."""
    mot = d.get("cordons")
    siens = [c for c in cordons if ((c.chaine or c.nom).startswith(mot) if mot else (c.chaine or c.nom).split(" · tronçon ")[0] == d["nom"])]
    return any(c.bout_a_bout and not c.pleine for c in siens)


def _fiche_profil(cas: Dict) -> Optional[Dict]:
    """La fiche du profilé d'une platine d'about (C5), « personnalisée » ou non ; None ailleurs."""
    g = cas["params"].get("gabarit") if cas["config"] == "C8" else cas
    if not isinstance(g, dict) or g.get("config") != "C5":
        return None
    try:
        return CF._profil(g["params"]["profil"])
    except (ValueError, KeyError, TypeError):
        return None


def _chaines(cordons: List[Dict]) -> List[Dict]:
    """Les cordons tels que l'utilisateur les nomme : un cordon droit, ou une
    chaîne (pourtour, arc, tronçon) regroupant ses segments de calcul. Une
    pleine pénétration est UNE soudure de gorge t (l'épaisseur de la pièce) :
    ses trois lignes de gorge (bords et milieu) ne s'additionnent pas. De même,
    une pénétration partielle sans renfort est UNE soudure de gorge p : ses trois
    lignes de bande (face, milieu, racine) comptent une fois, par la ligne de la face."""
    out: List[Dict] = []
    index: Dict[str, Dict] = {}
    for c in cordons:
        nom = c["chaine"]
        if nom not in index:
            index[nom] = {"nom": nom, "a": c["a"], "l": 0.0, "l_eff": 0.0, "segments": 0, "taux": c["taux"],
                          "position": c["position"], "f_max": c["f_max"], "retours": c["retours"], "continu": c["continu"],
                          "ferme": c["ferme"], "bout_a_bout": c["bout_a_bout"], "pleine": c["pleine"]}
            out.append(index[nom])
        ch = index[nom]
        if c["taux"] > ch["taux"]:
            ch["taux"], ch["position"], ch["f_max"] = c["taux"], c["position"], c["f_max"]
        if c["pleine"]:
            ch["a"] = gorge_soudure(c)
            if not c["continu"]:                      # lignes de gorge d'une même soudure : une longueur, une gorge t
                ch["l"], ch["l_eff"], ch["segments"] = c["l_chaine"] or c["l"], c["l_chaine"] or c["l"], 1
                continue
        if c.get("bande"):
            ch["a"] = gorge_soudure(c)
            if c.get("ligne_bande") != "face":        # les trois lignes de la bande : une soudure, une longueur
                continue
        ch["l"] += c["l"]
        ch["l_eff"] += c["l_eff"]
        ch["segments"] += 1
        if c["continu"]:
            ch["l"] = c["l_chaine"]        # la chaîne porte sa longueur réelle (avant raccourcissement de a à chaque bout)
    return out


def _geometrie_arc(c) -> Dict:
    """Ce qu'un arc ajoute à la description d'un cordon (pour le dessin, qui l'échantillonne à SON pas) : l'arc EFFICACE
    {x_c, y_c, r, ang1 (degrés), balayage (degrés, signé)} et son milieu ; rien pour un segment."""
    if not getattr(c, "est_arc", False):
        return {}
    t1, t2 = c.angles()
    return {"arc": {"xc": float(c.centre[0]), "yc": float(c.centre[1]), "r": float(c.r), "ang1": math.degrees(t1),
                    "balayage": math.degrees(t2 - t1)},
            "milieu": [float(v) for v in c.milieu()]}


def _ligne_cordon(c, pire: Optional[Dict] = None) -> Dict:
    """La ligne d'un cordon de calcul dans le résultat — UNE source pour les deux usages : calculé (``cordons``), sa
    géométrie et son taux au point le plus chargé (``pire``) ; saisi d'un verdict interrompu (``cordons_saisis``), la
    même géométrie sans taux — le dessin y lit les mêmes bandes (gorge, bande, pleine, chaîne, aile, arc). ``u_A`` : le
    côté où la bande se dessine ; un cordon SOUS la pièce rapportée (``dessous``, C1 « bout de A ») est du côté de celle-ci."""
    sens = -1.0 if c.dessous else 1.0
    out = {"nom": c.nom, "chaine": c.chaine or c.nom, "a": c.a, "l": c.longueur, "l_eff": c.l_eff,
           "retours": c.retours, "continu": c.continu, "ferme": c.ferme, "l_chaine": c.l_chaine,
           "bout_a_bout": c.bout_a_bout, "pleine": c.pleine, "t_piece": c.t_piece,
           "bande": c.bande, "ligne_bande": c.ligne_bande,
           "p1": [float(v) for v in c.P1], "p2": [float(v) for v in c.P2], "u_A": [sens * float(v) for v in c.u_A]}
    if pire is not None:
        out.update({"taux": pire["taux"], "position": pire["position"], "f_max": pire["f"]})
    out.update({"passe": c.passe, "element": int(getattr(c, "element", -1))}, **_geometrie_arc(c))
    if not getattr(c, "est_arc", False):
        # (07/12/2026) le segment EFFICACE (ses bouts, ``mecanique.points_segment`` : ceux des points vérifiés et des flèches) :
        # le dessin et la note hachurent ce qui est déposé sans compter — avant, la bande pleine couvrait toute la longueur
        # déposée, les bouts non efficaces (a à chaque bout libre, §4.5.1) ne se voyaient pas
        q = MC.points_segment(c)
        out["efficace"] = [[float(q[0][0]), float(q[0][1])], [float(q[2][0]), float(q[2][1])]]
    return out


def _topologie(out: Dict, cas: Dict, cordons: List[Dict]) -> None:
    """(04/12/2026, l'écran « phrase », spécification § 13) les BORDS candidats d'un préréglage, les PASSES soudées et les
    ANGLES entre deux bords soudés des cordons libres (``topologie``)."""
    p = cas["params"]
    out["bords"] = TP.bords(p, cordons) if p.get("prereglage") else []
    out["passes"] = TP.passes(p, cordons)
    out["angles"] = TP.angles(p)


def interrompre(out: Dict, controles: List[Dict]) -> Dict:
    """Le verdict INTERROMPU (« à corriger ») : des données se contredisent (un doublon, une question sur deux faces, un
    partage refusé entre deux plats) — ``controles`` (famille « donnees », état « depasse ») passent en tête, et AUCUN
    taux n'est présenté : ni taux maximal, ni point gouvernant, ni lignes par cordon (le dessin garde les cordons)."""
    out["controles"] = list(controles) + [c for c in out.get("controles", []) if c not in controles]
    out["statut"] = CT.statut(out["controles"], True)
    for k, v in (("taux_max", None), ("gouvernant", None), ("points", []), ("chaines", []), ("comparaison", {}), ("critiques", []),
                 ("stations", []), ("taux_texte", None), ("bande", None)):
        out[k] = v
    out["libelle"] = CT.LIBELLES[out["statut"]]
    return out


def verifier(cas: Dict, propositions: bool = True) -> Dict:
    """Vérification complète d'un cas : propriétés du groupe, force et
    composantes de gorge en chaque point, taux selon la méthode choisie et
    selon les autres (comparaison), point et cordon gouvernants, messages ;
    la mécanique exposée (``mecanique`` : transport, flux, stations, points
    critiques ex æquo, bilans) ; les doublons des cordons libres (``doublons`` :
    verdict interrompu, ``propositions`` calculées si demandé) ; deux plats
    (``deux_plats``) ; le référentiel figé (``referentiel``)."""
    if DP.reglage(cas):
        return DP.verifier(cas, lambda c: verifier(c, propositions))
    meth = methode_de(cas["methode"])
    out = {"config": cas["config"], "methode": meth, "acier": None, "messages": [], "points": [], "cordons": [], "chaines": [],
           "cordons_exclus": [], "statut": IMPOSSIBLE, "controles": [], "portee": CT.portee(cas["config"]), "taux_max": None,
           "gouvernant": None, "comparaison": {}, "pleine": False, "n_pleine": 0, "libelle": CT.LIBELLES[IMPOSSIBLE],
           "taux_texte": None, "bande": None, "doublons": [], "deux_plats": None, "origine": copy.deepcopy(cas.get("origine")),
           "referentiel": None, "critiques": [], "stations": []}
    try:
        # f_y et f_u de chaque pièce à son épaisseur ; au-delà des tableaux de l'ANB (MA.HorsTable), refus nommé
        ref = RF.du_cas(cas)
        acier = out["acier"] = acier_cordon(cas["params"], cas["config"])
        out["referentiel"] = RF.bloc(cas, acier, meth)
        if cas.get("refus"):
            # une donnée impossible que l'APPELANT a vue en posant le cas (le garde-corps : une pénétration plus grande que la
            # paroi de son montant, que des cordons libres ne connaissent pas) : le refus du moteur, avec ses mots
            raise ValueError(cas["refus"])
        built = CF.construire(cas["config"], cas["params"], cas["efforts"])
    except (ValueError, KeyError) as e:
        out["messages"].append(f"Refus : {mm_fr(e)}")              # « 260,5 mm » (lot B, brief v12 § 19.2)
        return out
    out["pieces"], out["efforts"], out["beta_Lw"] = built["pieces"], built["efforts"], built["beta_Lw"]
    out["messages"].extend(built.get("notes", []))
    cordons = built["cordons"]
    out["cordons_exclus"] = []
    exclus: List[Dict] = []                  # une entrée par chaîne qui ne compte pas : ses contrôles (§4.5.1(2), §4.5.2(2))
    vus = set()
    for c in cordons:
        if not c.utile:
            out["cordons_exclus"].append(dict({"nom": c.nom, "chaine": c.chaine or c.nom, "a": c.gorge, "p1": [float(v) for v in c.P1],
                                               "p2": [float(v) for v in c.P2]}, **_geometrie_arc(c)))
            nom = (f"passe « {c.passe} »" if c.passe else "") or c.chaine or c.nom
            if nom in vus:
                continue
            vus.add(nom)
            if c.chaine:
                # la longueur EXACTE de la chaîne (un arc mesure r·Δ : 38 mm développés ne s'écrivent plus d'après une corde
                # de 37,93 mm) et sa longueur efficace, comparée au minimum
                L = c.l_passe if c.passe else c.l_chaine
                ferme = c.ferme
                le = L if ferme else max(0.0, L - 2.0 * c.gorge)
                # (à la française, ``affichage`` : la gorge et la longueur telles que saisies, l − 2a COMPARÉE à sa limite —
                #  jamais « l − 2a = 30 mm < 30 mm » pour 29,996)
                lmin = max(30.0, 6.0 * c.gorge)
                msg = (f"{nom} : ne compte pas (gorge ≥ {saisie(A_MIN)} mm et l − 2a ≥ max(30 mm ; 6a) exigés ; "
                       f"a = {saisie(c.gorge)}, l = {saisie(L)} mm, l − 2a = {ecart(le, lmin)} mm < {saisie(lmin)} mm)"
                       if c.gorge >= A_MIN - 1e-9 else
                       f"{nom} : ne compte pas (gorge ≥ {saisie(A_MIN)} mm et l − 2a ≥ max(30 mm ; 6a) exigés ; "
                       f"a = {saisie(c.gorge)}, l = {saisie(L)} mm)")
            else:
                msg = (f"{c.nom} : ne compte pas (gorge ≥ {saisie(A_MIN)} mm et l_eff ≥ max(30 mm ; 6a) exigés ; "
                       f"a = {ecart(c.gorge, A_MIN)}, l_eff = {ecart(c.l_eff, max(30.0, 6.0 * c.gorge))} mm)")
            out["messages"].append(msg)
            exclus.append({"nom": nom, "a": c.gorge, "pleine": c.pleine, "message": msg})
    ctl_disc: List[Dict] = []
    for d in built.get("discontinu", []):
        # t : la plus mince des DEUX pièces que CES cordons assemblent (fig. 4.1 ; audit du 23/12/2026, SOUD-12 : avant, un seul t pour
        # tous, sans la platine en C5 et C6, et celui d'avant « Personnaliser » dans des cordons libres dont l'épaisseur change)
        t = CT.epaisseur_jointe(cas["config"], cas["params"], built["pieces"], d.get("cordons") or d["nom"], _fiche_profil(cas))
        msg = _message_discontinu(d, t)
        out["messages"].append(msg)
        ctl_disc += CT.discontinu(dict(d, message=msg), t)
    ctl_disc += CT.bout_a_bout_discontinu([d["nom"] for d in built.get("discontinu", []) if _bout_a_bout(d, cordons)])
    ctl_disc += CT.ambiance(built.get("discontinu", []))
    ctl_disc += CT.pieces_minces(cas["config"], cas["params"], CF.epaisseurs(cas["config"], cas["params"]), _fiche_profil(cas))
    n_utiles = sum(1 for c in cordons if c.utile)
    # les contrôles qui ne demandent pas le calcul du groupe : ils sont dits même si le calcul ne peut pas aboutir
    n_non_pleins = sum(1 for c in cordons if not c.pleine)
    out["controles"] = (CT.gorge_et_longueur(exclus, n_utiles, n_non_pleins) + ctl_disc + CT.efforts_nuls(built["efforts"])
                        + RF.controles(ref) + (CT.arcs_sur_tube(cas["params"]) if cas["config"] == "C8" else []))
    if cas["config"] in ("C4", "C8"):
        # un cordon plus long que 150·a : recouvrement ou non ? (§4.11 ; un gabarit, « personnalisé » ou non, porte sa réponse)
        g = {"config": "C4"} if cas["config"] == "C4" else cas["params"].get("gabarit")
        rec = False if cas["config"] == "C4" else cas["params"].get("recouvrement")
        out["controles"] += CT.joint_long((built.get("pieces") or {}).get("longs") or [], None if rec is None else bool(rec),
                                          g.get("config") if isinstance(g, dict) else g)
    pleins_saisis = [c for c in cordons if c.pleine and c.utile]
    if pleins_saisis and acier["fy_min"] is None:
        # (04/12/2026) une pleine pénétration vaut la pièce la plus faible (§4.7.1) : sa limite est f_y, qui dépend de
        # l'épaisseur. Des cordons libres sans l'épaisseur des pièces n'ont pas de f_y, et le critère d'un cordon d'angle
        # n'a pas de sens pour elle : refus nommé (avant : une exception de formatage, aucun verdict lisible)
        noms = ", ".join(dict.fromkeys(c.chaine or c.nom for c in pleins_saisis))
        out["messages"].append(f"Refus : pleine pénétration ({noms}) sans l'épaisseur des pièces : la soudure vaut la pièce la plus "
                               "faible (EN 1993-1-8 §4.7.1), dont f_y dépend de l'épaisseur — donner l'épaisseur des pièces A et B")
        return out
    if cas["config"] == "C8":
        # (constat 1 du cahier) deux cordons sur la même face, ou au même endroit de deux côtés sans identité déclarée : le
        # verdict est INTERROMPU, avant tout calcul du groupe (un doublon double A_w, I et J : 63,31 % au lieu de 126,61 %)
        try:
            out["doublons"] = DBL.detecter(built["pieces"]["elements"], cas["params"].get("passes"))
        except (ValueError, KeyError) as e:
            out["messages"].append(f"Refus : {mm_fr(e)}")
            return out
        bloquants = [d for d in out["doublons"] if d["nature"] != DBL.ADMIS]
        if bloquants:
            if propositions:
                for d in bloquants:
                    DBL.propositions(cas, d, lambda c: verifier(c, False))
            ctls = [CT.controle(CT.DONNEES, f"{d['nature']}:{d['elements'][0]}:{d['elements'][1]}", DBL.texte(d), CT.DEPASSE, "",
                                court=(f"{d['noms'][0]} et {d['noms'][1]} : " + ("doublon" if d["nature"] == DBL.DOUBLON else "deux faces ?")))
                    for d in bloquants]
            out["cordons_saisis"] = [_ligne_cordon(c) for c in cordons if c.utile]
            # (04/12/2026, l'écran « phrase ») ce que l'écran dessine d'un verdict interrompu : chaque élément saisi (sa
            # géométrie déposée, sa longueur efficace — sans taux), les bords, les passes et les angles
            els = MC.resume_elements(built["pieces"]["elements"], [])
            for d in els:
                rows = [c for c in out["cordons_saisis"] if c.get("element") == d["index"] and (not c.get("ligne_bande") or c["ligne_bande"] == "face")]
                d["cordons"] = [c["nom"] for c in rows]
                d["l_eff"] = sum(c["l_eff"] for c in rows) if rows else None
            out["elements"] = els
            _topologie(out, cas, out["cordons_saisis"])
            return interrompre(out, ctls)
    if built["beta_Lw"] < 1.0:
        if built["beta_Lw"] <= 1e-9:
            # βLw,1 = 1,2 − 0,2·L_j/(150·a) ≤ 0 dès L_j ≥ 900·a : la résistance des cordons est nulle. Avant (audit du
            # 28/11/2026, SDR-02), le groupe divisait par βLw = 0, tous les taux valaient NaN et le statut rendait « ok ».
            pc = built.get("pieces") or {}
            L, a = float(pc.get("L_j") or 0.0), float(pc.get("a") or 0.0)
            out["messages"].append(f"Refus : assemblage par recouvrement trop long, L_j = {ecart(L, 900 * a)} mm ≥ 900·a = {saisie(900 * a)} mm : "
                                   "βLw,1 = 1,2 − 0,2·L_j/(150·a) ≤ 0 (EN 1993-1-8 §4.11), les cordons ne transmettent plus aucun effort ; "
                                   "raccourcir le recouvrement ou augmenter la gorge")
            return out
        bs = [(a, b) for a, b in (built.get("pieces") or {}).get("gorges") or [] if b < 1.0]        # (cordons libres : un βLw par gorge)
        out["messages"].append("Assemblage long par recouvrement (§4.11) : βLw = " + (
            f"{nombre(built['beta_Lw'], 3)} appliqué" if len(bs) < 2 else
            ", ".join(f"{nombre(b, 3)} (a {saisie(a)})" for a, b in bs) + " appliqués"))
    try:
        g = Groupe(cordons, built["beta_Lw"])
        pr = g.proprietes()
        en_G = bool(built["efforts"].au_centre)
        if en_G:
            # le torseur saisi est DÉJÀ réduit en G : R = G, aucun transport (une saisie distincte d'une charge en un point)
            built["efforts"] = out["efforts"] = replace(built["efforts"], reference=(pr["xG"], pr["yG"], 0.0), au_centre=False)
        pts = g.forces(built["efforts"])
    except ValueError as e:
        quoi = str(e)
        if "cordons alignés" in quoi and cas["config"] in ("C2", "C3") and not cas["params"].get("deux_cordons", True):
            # (SDR-14) le moment sans inertie d'une jonction en T soudée d'une seule face : d'où il vient, ce qu'il faut faire
            quoi += (" — soudée d'une seule face, la jonction reçoit l'effort normal au plan moyen de la pièce, à t/2 du cordon : cette "
                     "excentricité fléchit le cordon autour de son axe et tend sa racine (EN 1993-1-8 §4.12) ; souder les deux faces")
        out["messages"].append(f"Refus : {quoi}")
        return out
    out["proprietes"] = pr
    pleins = [c for c in g.utiles if c.pleine]
    out["n_pleine"] = len(pleins)
    out["pleine"] = bool(pleins) and len(pleins) == len(g.utiles)       # tout le groupe vaut la pièce : un seul critère
    lim = {"directionnelle": 0.0, "simplifiee": 0.0, "bureau": 0.0, "bureau_equiv": 0.0}
    kq = K.k_equivalent_eurocode(acier["fu"], acier["bw"], meth.gamma_M2, meth.gamma_F, meth.g)
    out["k_equivalent"] = kq
    gouv = None
    for p in pts:
        ev = K.evaluer(p, meth, acier["fu"], acier["bw"], fy=acier["fy_min"])
        # une ligne de pleine pénétration n'a pas de « k équivalent » : sa lecture de service est fy/γ_F
        equiv = ev["bureau"] if p["cordon"].pleine else K.els_bureau(p["f"], p["cordon"].a, kq["k_kg_mm_cm"], meth.g)
        rec = {"cordon": p["cordon"].nom, "a": p["cordon"].a, "s": p["s"], "position": _position(p["cordon"], p["s"], p.get("theta")),
               "point": [float(v) for v in p["point"]], "f_vec": [float(v) for v in p["f_vec"]], "f": p["f"],
               "sigma_perp": p["sigma_perp"], "tau_perp": p["tau_perp"], "tau_par": p["tau_par"],
               "sigma_c": ev["directionnelle"]["sigma_c"], "taux": ev["taux"], "critere": ev["critere"], "pleine": p["cordon"].pleine,
               "taux_directionnelle": ev["directionnelle"]["taux"], "taux_simplifiee": ev["simplifiee"]["taux"],
               "taux_bureau": ev["bureau"]["taux"], "taux_bureau_equiv": equiv["taux"], "beta_Lw": g.beta(p["cordon"])}
        if rec["beta_Lw"] < 1.0:
            # le recouvrement long (§4.11) : L_j et la gorge de CE cordon, que les formules de l'écran et de la note écrivent
            rec["joint_long"] = {"L_j": float(out["pieces"]["L_j"]), "a": p["cordon"].gorge}
        out["points"].append(rec)
        lim["directionnelle"] = max(lim["directionnelle"], rec["taux_directionnelle"])
        lim["simplifiee"] = max(lim["simplifiee"], rec["taux_simplifiee"])
        lim["bureau"] = max(lim["bureau"], rec["taux_bureau"])
        lim["bureau_equiv"] = max(lim["bureau_equiv"], rec["taux_bureau_equiv"])
        if gouv is None or rec["taux"] > gouv["taux"]:
            gouv = rec
    for c in g.utiles:
        mine = [p for p in out["points"] if p["cordon"] == c.nom]
        pire = max(mine, key=lambda p: p["taux"])
        out["cordons"].append(_ligne_cordon(c, pire))
    out["chaines"] = _chaines(out["cordons"])
    # la mécanique exposée : le torseur transporté UNE fois (``torseur`` ; ``torseur_G``, le même objet, pour les appelants
    # d'avant), la ligne de charge, le hors-plan, les stations, les points critiques ex æquo, les bilans, les résultantes
    MC.exposer(g, built["efforts"], out, out["cordons"], en_G=en_G)
    out["torseur_G"] = out["torseur"]
    MC.resultantes_chaines(out["chaines"], out["cordons"])
    out["noms_axes"] = MC.noms_axes(out.get("pieces"))
    if cas["config"] == "C8":
        out["elements"] = MC.resume_elements(built["pieces"]["elements"], out["cordons"])
        _topologie(out, cas, out["cordons"])
    out["comparaison"] = lim
    out["gouvernant"] = gouv
    out["taux_max"] = gouv["taux"]
    # le statut : tous les contrôles, sur les valeurs BRUTES (controles.statut) — jamais le seul taux, jamais son arrondi
    out["controles"] = (CT.resistance(out["points"], {c["nom"]: c["chaine"] for c in out["cordons"]}) + out["controles"]
                        + CT.une_seule_face(cas["config"], cas["params"], out["cordons"], out["points"], _fiche_profil(cas),
                                            built["efforts"].N if en_G else 0.0))
    out["statut"] = CT.statut(out["controles"], True)
    out["libelle"] = CT.LIBELLES[out["statut"]]
    out["taux_texte"], out["bande"] = taux_texte(out["taux_max"]), bande(out["taux_max"])
    out["portee"] = CT.portee(cas["config"], bool(pleins))
    d = K.directionnelle(0, 0, 0, acier["fu"], acier["bw"], meth.gamma_M2)
    s = K.simplifiee(0, 1.0, acier["fu"], acier["bw"], meth.gamma_M2)
    out["resistances"] = {"lim_c": d["lim_c"], "lim_perp": d["lim_perp"], "f_vw_d": s["f_vw_d"],
                          "tau_adm_bureau": K.tau_adm_bureau(meth.k, meth.g), "tau_equiv": kq["tau_N_mm2"], "k_equiv": kq["k_kg_mm_cm"],
                          "fy": acier["fy_min"], "lim_piece": None if acier["fy_min"] is None else acier["fy_min"] / K.GAMMA_M0,
                          "lim_piece_els": None if acier["fy_min"] is None else acier["fy_min"] / meth.gamma_F}
    t_rap = (built.get("pieces") or {}).get("t_rapporte")
    if t_rap and acier["fy_min"] is not None:
        out["a_pleine"] = gorge_pleine(acier, float(t_rap), meth.gamma_M2)       # f_y de la paroi rapportée, à SON épaisseur
    if pleins:
        noms = ", ".join(dict.fromkeys(c.chaine or c.nom for c in pleins))
        out["messages"].append(f"Pleine pénétration ({noms}) : la soudure vaut la pièce la plus faible (EN 1993-1-8 §4.7.1) — sa section "
                               f"t × l est vérifiée élastiquement, √(σ² + 3τ²) ≤ fy/γM0 = {saisie(acier['fy_min'])}/{saisie(K.GAMMA_M0)} N/mm² "
                               f"(fy = {saisie(acier['fy_min'])} N/mm², la plus faible des deux pièces : {texte_fy(acier)})"
                               + (f" ; en méthode ELS, efforts de service : ≤ fy/γ_F = {nombre(acier['fy_min'] / meth.gamma_F, 1)} N/mm²"
                                  if meth.mode == K.ELS else ""))
    if meth.mode == K.ELS and not out["pleine"]:
        out["messages"].append(f"Méthode ELS du bureau : efforts de service, résultante ≤ k·a avec k = {saisie(meth.k)} kg/(mm·cm) "
                               f"= {nombre(out['resistances']['tau_adm_bureau'], 1)} N/mm² ; l'Eurocode donnerait f_vw,d/{saisie(meth.gamma_F)} = "
                               f"{nombre(kq['tau_N_mm2'], 1)} N/mm² ({nombre(kq['k_kg_mm_cm'], 0)} kg/(mm·cm)) pour le " + acier["nuance_ref"])
    return out
