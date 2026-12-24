# -*- coding: utf-8 -*-
"""La fixation d'un montant (ou d'une console) sur une platine : la SOUDURE du montant sur
la platine par le moteur des soudures (``acier.soudures`` — tube du catalogue : C6 tube sur
platine ; plat : C3 console fléchie ; rond plein, plat d'angle, section libre : C8 cordons libres
sur le contour, avec le type de soudure choisi — ``_jonction_libre``), les
BOULONS ou CHEVILLES qui tiennent la platine, et la PLATINE elle-même, comme à la main :

- platine rigide, deux rangées de n boulons à ±e_x/2 de l'axe du montant dans le sens de
  l'effort ; le moment M est repris par la traction Z de la rangée tendue et l'appui au nu
  comprimé du montant : bras de levier z = e_x/2 + h_p/2, Z = (M − N·h_p/2)/z (N > 0 en
  compression soulage, ≥ 0) ; sous traction N_t, l'enveloppe des deux modèles
  Z = max((M + N_t·h_p/2)/z ; M/e_x + N_t/2) (les deux rangées tirent quand l'appui se décolle) ;
  traction par boulon F_t = Z/n, cisaillement par boulon F_v = V/(2n) ; refus des ancrages trop près
  du bord (pince < 1,2·d₀, EN 1993-1-8 Tab. 3.3) et des trous qui mordent le cordon du montant ;
- boulon (EN 1993-1-8 Tab. 3.4) : F_t,Rd = 0,9·f_ub·A_s/γ_M2, F_v,Rd = α_v·f_ub·A_s/γ_M2
  (filetage dans le plan de cisaillement), interaction F_v/F_v,Rd + F_t/(1,4·F_t,Rd) ≤ 1 ;
  cheville : N_Rd, V_Rd de l'ETA (valeurs de calcul saisies), interaction
  (F_t/N_Rd)^1,5 + (F_v/V_Rd)^1,5 ≤ 1 (EN 1992-4 §7.2.3, du côté sûr pour tous les modes) ;
  en méthode ELS (efforts de service), les résistances de calcul sont divisées par γ_F ;
- platine : bande en console du nu du montant à l'axe des boulons tendus, bras
  m = e_x/2 − h_p/2 − 0,8·a·√2 (EN 1993-1-8 §6.2.6.5, cordon d'angle), largeur efficace
  b_eff = min(l_p ; Σ min(2πm ; 4m + 1,25e)) (Tab. 6.6, motifs circulaire et non circulaire),
  M_p = Z·m, σ_p = 6·M_p/(b_eff·t_p²) ≤ σ_lim, d'où l'épaisseur requise.

PLATINE LATÉRALE (en applique sur le nez de dalle, le cas des balcons) : la platine est
verticale, le montant est soudé LE LONG de sa face par deux cordons longitudinaux (C8 du
module Soudures), deux rangées horizontales de n chevilles à e_x l'une de l'autre (la haute
tendue, la basse en appui), les colonnes à e_y de part et d'autre du montant. Au centre de la
platine : M = P·(H + d_h + b_p/2) (d_h la descente du dessus de dalle au haut de la platine),
l'arrachement P (normal à la platine) et le cisaillement V (vertical, et horizontal à l'angle).
Couple d'ancrages : z = e_x, Z = M/z + P/2, F_t = Z/n ; F_v = V/(2n) ; la platine fléchit en
console HORIZONTALE du nu du montant à la colonne tendue : m = e_y/2 − b/2 − 0,8·a·√2,
b_eff = min(b_p ; n·min(2πm ; 4m + 1,25e)), e la distance de la rangée haute au bord.
Le montant lui-même est vérifié sur H + d_h (console jusqu'au haut de la platine).

Le béton sous la platine n'est pas vérifié (jamais dimensionnant pour un garde-corps ; le
module Pied de poteau le fait pour le cas général). Unités : mm, N, N·mm en interne.
"""
import copy
import math
from typing import Callable, Dict, List, Optional, Tuple

from acier import materiaux as MA
from acier.bibliotheques import DB
from acier.formats import f0, f_ecart
from acier.resistances import Ft_Rd, Fv_Rd
from acier.soudures import affichage as AF
from acier.soudures import configurations as CF
from acier.soudures import controles as SCT
from acier.soudures import etat as SET

from . import bibliotheque as BI
from .membres import ELS, EUROCODE, limites, statut

TYPES = {"platine": "platine boulonnée (chevilles ou boulons)", "laterale": "platine latérale en nez de dalle (chevilles ou boulons)",
         "soudee": "montant soudé sur un plat existant", "scellee": "montant scellé (sans vérification)"}
LATERALE = "laterale"
ANCRAGES = {"cheville": "chevilles (valeurs de l'ETA)", "boulon": "boulons (EN 1993-1-8)"}
S2 = math.sqrt(2.0)


def fixation_defaut() -> Dict:
    return {"type": "platine", "platine": {"bp": 150.0, "lp": 150.0, "tp": 10.0, "d_h": 50.0},
            "soudure": {"jonction": "angle", "a": 4.0, "p": 3.0, "renfort": 0.0, "troncons": {"n": 0, "l": 60.0}},
            "ancrage": {"type": "cheville", "n_par_rangee": 2, "ex": 100.0, "ey": 100.0, "boulon": "M12", "classe": "8.8",
                        "NRd": 9.0, "VRd": 12.0, "nom": "cheville M12"},
            "console": {"e": 100.0, "section": {"nom": "Plat 50x10"}}}


def normaliser(fx: Dict) -> Dict:
    d = fixation_defaut()
    for k, v in (fx or {}).items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    if d["type"] not in TYPES:
        d["type"] = "platine"
    if d["ancrage"].get("type") not in ANCRAGES:
        d["ancrage"]["type"] = "cheville"
    d["ancrage"]["n_par_rangee"] = max(1, min(4, int(d["ancrage"].get("n_par_rangee") or 2)))
    return d


def boulons() -> List[str]:
    return [b["n"] for b in DB["boulons"]]


def classes() -> List[str]:
    return [c["n"] for c in DB["classes"]]


# ------------------------------------------------------------------ soudure : le cas du module Soudures
def _jonction_libre(nom: str, soud: Dict, t: float, deux_faces: bool) -> Dict:
    """La jonction choisie, posée en CORDONS LIBRES (C8) avec les règles des gabarits à pénétration (``CF.jonction_T``, ``CF.c6``) :
    {"soudure", "a", "t", "troncons"}. t (mm) : l'épaisseur que la pénétration traverse — la paroi d'un tube, soudée de l'extérieur ;
    le diamètre ou l'épaisseur d'une section pleine, soudée des deux côtés (``deux_faces``).
    - angle : cordon d'angle de gorge a ;
    - partielle : p ≤ t, sinon refus ; elle traverse (p = t, ou 2p ≥ t des deux côtés) : pleine pénétration, sans tronçons ;
      avec un renfort a_r, gorge p + a_r en cordon d'angle à pénétration profonde (§4.5.2(3)) ; sans renfort, la bande
      [face − p ; face] DANS la pièce (§4.7.2) ;
    - pleine : la soudure vaut la section du montant (§4.7.1).
    Avant (audit du 23/12/2026, SOUD-08), la partielle et la pleine étaient un cordon d'angle de gorge p ou t posé SUR la face :
    Rond Ø30, travées de 700, p 5 : 64,0 % au lieu de 104,7 ; « pleine » : 10,7 % au lieu de 96,8, le taux de la section."""
    jon, tr = soud.get("jonction", "angle"), dict(soud.get("troncons") or CF.CONTINU)
    if jon == "partielle":
        p, renfort = float(soud.get("p", 3.0)), float(soud.get("renfort", 0.0))
        CF.borne_penetration(nom, p, t)
        somme = 2.0 * p if deux_faces else p
        if somme < t - 1e-9:
            # (``t`` : l'épaisseur que CETTE pénétration traverse, la borne des cordons libres — ``libres.epaisseur_soudee`` ; pas t_B, la
            #  plus mince des dimensions d'un plat soudé dans sa largeur, contre une platine latérale)
            return {"soudure": "angle", "a": p + renfort, "troncons": tr} if renfort > 0 else {"soudure": "partielle", "a": p, "t": t, "troncons": tr}
        CF.refuser_troncons(nom, somme, t, deux_faces, tr)
    if jon != "angle":
        return {"soudure": "pleine", "a": t, "t": t, "troncons": dict(CF.CONTINU)}
    return {"soudure": "angle", "a": float(soud.get("a", 4.0)), "troncons": tr}


def _pourtour_libre(sec: Dict, soud: Dict) -> Tuple[List[Dict], Dict]:
    """(éléments, passes) des cordons libres du POURTOUR d'une section sur sa platine : un arc fermé (rond) ; les quatre côtés d'un
    rectangle h × b (x le long de b, y le long de h), à angles vifs."""
    t, plein = BI.epaisseur(sec)[0], not BI.est_creux(sec)
    j = _jonction_libre("pourtour", soud, t, plein)
    if sec["forme"] in ("creux_rond", "plein_rond"):
        r = float(sec["d"]) / 2
        if j["soudure"] == "pleine" and plein:
            # un rond plein est un tube de paroi r : la ligne intérieure, de rayon nul, n'a pas de longueur (r/6, 2r/3, r/6 : l'aire et
            # l'inertie du disque)
            j["a"] = j["t"] = r * (1.0 - 1e-6)
        return [dict({"type": "arc", "nom": "pourtour", "xc": 0.0, "yc": 0.0, "r": r, "ang1": 0.0, "ang2": 360.0, "cote": 1}, **j)], {}
    h, b = float(sec["h"]), float(sec["b"])

    def cote(nom, x1, y1, x2, y2, **kw):
        return dict({"type": "segment", "nom": nom, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "cote": 1, "retours": True}, **dict(j, **kw))
    if j["soudure"] == "pleine":
        if plein:
            return [cote("section", 0.0, h / 2, 0.0, -h / 2, a=b, t=b)], {}    # le plan moyen du plat, d'épaisseur b
        # une paroi est posée sur son plan moyen, à t/2 de sa face ; celles du haut et du bas entre les deux autres
        x, y, lx = (b - t) / 2, (h - t) / 2, b / 2 - t
        return [cote("bas", -lx, -y, lx, -y), cote("droite", x, -h / 2, x, h / 2), cote("haut", lx, y, -lx, y), cote("gauche", -x, h / 2, -x, -h / 2)], {}
    coins = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]
    els = [cote(("bas", "droite", "haut", "gauche")[i], *coins[i], *coins[(i + 1) % 4]) for i in range(4)]
    if j["soudure"] != "partielle":
        return els, {}
    # l'anneau [face − p ; face], soudé d'un trait (§4.5.1) comme le pourtour d'un tube : les côtés se rentrent à l'onglet, le métal des
    # coins compte une fois (``cordon._onglets``) ; les tronçons se répartissent sur tout le pourtour
    for el in els:
        el.update({"passe": "pourtour", "troncons": dict(CF.CONTINU)})
    return els, {"pourtour": {"troncons": j["troncons"]}}


def _poser_libre(cas: Dict, soud: Dict, poser: Callable[[], Tuple[List[Dict], Dict]]) -> None:
    """Pose les éléments de ``poser()`` dans le cas C8, avec la jonction CHOISIE telle que la coupe sur la fixation et la ligne « m »
    de la note la lisent (C8 ne calcule que ses éléments ; avant, elles lisaient « a 4 » quelle que soit la soudure). Une
    pénétration impossible est REFUSÉE par le moteur des soudures avec ces mots (``cas["refus"]``)."""
    jon = soud.get("jonction", "angle")
    champs = {"angle": ("a",), "partielle": ("p", "renfort")}.get(jon, ())
    cas["params"].update({"jonction": jon, **{k: float(soud[k]) for k in champs if soud.get(k) is not None}})
    try:
        els, passes = poser()
    except ValueError as err:
        els, passes, cas["refus"] = [], {}, str(err)
    cas["params"]["elements"] = els
    if passes:
        cas["params"]["passes"] = passes


def cas_soudure(sec: Dict, N_kN: float, P1_kN: float, P2_kN: float, L_mm: float, soud: Dict, tp: float, meth: Dict, nuance: str) -> Dict:
    """Le cas ``acier.soudures`` de la soudure d'une section sur sa platine, sous un effort
    axial N (kN, > 0 traction), un effort P₁ (kN) dans le sens de h et P₂ dans le sens de b
    appliqués à la distance L (mm) de la platine (moments P·L), avec la jonction ``soud``
    (angle a / partielle p + renfort / pleine) et la méthode du garde-corps (ELS du bureau →
    méthode ELS, k ; Eurocode → directionnelle)."""
    M1, M2 = P1_kN * L_mm / 1e3, P2_kN * L_mm / 1e3       # kN·m
    jon = soud.get("jonction", "angle")
    base = {"a": float(soud.get("a", 4.0)), "jonction": jon, "p": float(soud.get("p", 3.0)), "renfort": float(soud.get("renfort", 0.0)),
            "troncons": dict(soud.get("troncons") or CF.CONTINU), "tp": float(tp), "nuance_A": nuance, "nuance_B": nuance}
    if sec.get("standard") and sec["famille"] in BI.FAMILLES_CREUX:
        cas = SET.nouveau_cas("C6")
        cas["params"].update(base)
        cas["params"]["profil"] = sec["nom"]
        cas["efforts"] = {"N": N_kN, "Vz": P1_kN, "Vy": P2_kN, "My": -M1, "Mz": M2, "T": 0.0}
    elif sec["forme"] == "plein_rect" and abs(P2_kN) < 1e-12:
        # (audit du 28/11/2026, GC-04 / GC-E12) le C3 « console fléchie » ne connaît que V (sens de h) et N : il ne sert
        # qu'à un plat SANS effort P₂ ; un plat d'angle (P₂ > 0) passe par les cordons du contour (C8, ci-dessous), qui
        # portent aussi M₂ = P₂·L sur l'axe faible — le couple des cordons au bras de l'épaisseur, le terme dominant. En
        # pleine pénétration aussi (24/12/2026, SOUD-08) : la soudure vaut la section du montant, sous les mêmes efforts
        # (avant, un C3 sans M₂ : Plat 60 × 12 d'angle, 34,1 % à côté d'un montant à 389,3 %)
        cas = SET.nouveau_cas("C3")
        cas["params"].update(base)
        # le support est la platine : son épaisseur t_A fixe SON f_y et SON f_u (soudures.configurations.epaisseurs)
        cas["params"].update({"h": float(sec["h"]), "t": float(sec["b"]), "e": float(L_mm), "deux_cordons": True, "retours": True, "poteau": "plat",
                              "tA": float(tp)})
        # C3 : V vertical à l'excentricité e (sens de h du plat), N > 0 tire la console hors de l'appui
        cas["efforts"] = {"V": abs(P1_kN), "N": N_kN}
    else:
        cas = SET.nouveau_cas("C8")
        cas["params"].update({k: v for k, v in base.items() if k in ("tp", "nuance_A", "nuance_B")})
        _poser_libre(cas, soud, lambda: _pourtour_libre(sec, soud))
        # cordons libres : l'épaisseur de chaque pièce, que le garde-corps connaît (la platine A, le montant B)
        cas["params"].update({"xR": 0.0, "yR": 0.0, "zR": 0.0, "tA": float(tp), "tB": BI.epaisseur(sec)[0], "creux_B": BI.est_creux(sec)})
        cas["efforts"] = {"N": N_kN, "Vx": P2_kN, "Vy": P1_kN, "Mx": -M1, "My": M2, "Mz": 0.0}
    if meth.get("mode") == EUROCODE:
        cas["methode"].update({"mode": "eurocode", "ec": meth.get("ec", "directionnelle"), "gamma_M2": float(meth.get("gamma_M2", 1.25))})
    else:
        cas["methode"].update({"mode": "els", "k": float(meth.get("k", 100.0)), "g": float(meth.get("g", 9.81)), "gamma_F": float(meth.get("gamma_F", 1.5))})
    cas["nom"] = "soudure du montant sur la platine"
    return cas


def _longitudinaux(sec: Dict, soud: Dict, lw: float) -> List[Dict]:
    """Les deux soudures longitudinales d'un montant contre une platine latérale, à ±b/2 (b la largeur du contact), pièce en dedans :
    une paroi de tube soudée d'une face, une section pleine soudée des deux côtés (``_jonction_libre``). Pleine pénétration :
    les deux parois sur leur plan moyen, ou toute la largeur d'une section pleine."""
    b, plein = largeur_contact(sec), not BI.est_creux(sec)
    j = _jonction_libre("soudures longitudinales", soud, b if plein else BI.epaisseur(sec)[0], plein)
    pleine = j["soudure"] == "pleine"

    def droite(nom, x, sens):
        return dict({"type": "segment", "nom": nom, "x1": x, "y1": -sens * lw / 2, "x2": x, "y2": sens * lw / 2, "cote": 1, "retours": False}, **j)
    if pleine and plein:
        return [droite("section", 0.0, -1)]
    x = b / 2 - (j["t"] / 2 if pleine else 0.0)
    return [droite("cordon gauche", -x, -1), droite("cordon droit", x, 1)]


def cas_soudure_laterale(sec: Dict, P_kN: float, P2_kN: float, Nv_kN: float, y_P: float, soud: Dict, lw: float, tp: float, meth: Dict, nuance: str) -> Dict:
    """Le cas C8 du montant soudé LE LONG d'une platine latérale : deux cordons longitudinaux de
    longueur l_w (la hauteur de la platine) aux deux bords du contact, à ±b/2 (b la largeur du
    montant le long de la platine) ; les efforts au point d'application, à y_P (mm) au-dessus du
    centre des cordons : l'arrachement P (normal au plan de joint, > 0), le cisaillement horizontal
    P₂ (dans le plan, à l'angle) et le cisaillement vertical N_v — le moteur transporte le torseur au
    centre des gorges (M_x = P·y_P, torsion M_z = −P₂·y_P)."""
    cas = SET.nouveau_cas("C8")
    cas["params"].update({"xR": 0.0, "yR": float(y_P), "zR": 0.0, "tp": float(tp), "nuance_A": nuance, "nuance_B": nuance,
                          "tA": float(tp), "tB": BI.epaisseur(sec)[0],      # l'épaisseur de chaque pièce : la platine A, le montant B
                          "creux_B": BI.est_creux(sec)})
    if sec["famille"] in CF.COINS_A_FROID:
        cas["params"]["hypothese_epaisseur"] = CF.HYPOTHESE_FROID             # les deux soudures suivent les coins du tube
    _poser_libre(cas, soud, lambda: (_longitudinaux(sec, soud, lw), {}))
    cas["efforts"] = {"N": P_kN, "Vx": P2_kN, "Vy": -Nv_kN, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
    if meth.get("mode") == EUROCODE:
        cas["methode"].update({"mode": "eurocode", "ec": meth.get("ec", "directionnelle"), "gamma_M2": float(meth.get("gamma_M2", 1.25))})
    else:
        cas["methode"].update({"mode": "els", "k": float(meth.get("k", 100.0)), "g": float(meth.get("g", 9.81)), "gamma_F": float(meth.get("gamma_F", 1.5))})
    cas["nom"] = "soudure du montant le long de la platine latérale"
    return cas


def largeur_contact(sec: Dict) -> float:
    """La largeur du montant LE LONG d'une platine latérale (sa dimension b, perpendiculaire à
    la charge ; le diamètre d'un rond)."""
    return float(sec.get("b") or sec.get("d") or 0.0)


def verifier_soudure(cas: Dict) -> Dict:
    """Le résultat du moteur des soudures, et son résumé (taux, statut, cordon gouvernant). ``reserves`` : les textes des
    contrôles de la soudure qui ne sont pas « ok » (hors résistance, que le taux dit) — une disposition à vérifier, une
    donnée qui manque (``acier.soudures.controles``) ; ``hors_domaine`` : celui d'une pièce plus mince que le domaine de la norme
    (§4.1(1)), que l'ÉTAT du garde-corps dit aussi ; ``regle_violee`` : une règle APPLICABLE de la soudure est violée
    (une gorge < 3 mm, un tronçon seul centré…) alors que son taux peut passer — la fixation n'est pas conforme."""
    res = SET.verifier(cas)
    g = res.get("gouvernant") or {}
    rs = [c for c in SCT.reserves(res.get("controles", [])) if c["famille"] not in (SCT.RESISTANCE, SCT.PIECE)]
    return {"res": res, "taux": res.get("taux_max"), "statut": res["statut"], "critere": g.get("critere", ""),
            "position": g.get("position", ""), "messages": list(res.get("messages", [])), "cas": cas,
            "reserves": [c["texte"] for c in rs if c["cle"] != "epaisseur"], "hors_domaine": [c["court"] for c in rs if c["cle"] == "epaisseur"],
            "regle_violee": any(c["etat"] == SCT.DEPASSE for c in rs)}


def hypothese_soudure(fixation: Optional[Dict]) -> Optional[str]:
    """L'hypothèse d'acier de la soudure du montant, telle que le module Soudures l'écrit (« tube formé à froid : … », §4.14) ; None sans
    soudure vérifiée, ou sans hypothèse. Lue par l'écran et par la note."""
    s = (fixation or {}).get("soudure") or {}
    return SET.texte_hypothese((s.get("res") or {}).get("acier"))


# ------------------------------------------------------------------ boulons, chevilles, platine
def _boulon(nom: str, classe: str) -> Dict:
    b = next((x for x in DB["boulons"] if x["n"] == nom), DB["boulons"][0])
    c = next((x for x in DB["classes"] if x["n"] == classe), DB["classes"][0])
    return {**b, "classe": c}


def _resistances(anc: Dict, meth: Dict, gF: float, Ft: float, Fv: float) -> Dict:
    """Les résistances d'un ancrage (boulon EN 1993-1-8 Tab. 3.4 ou cheville de l'ETA), divisées par
    γ_F en ELS, et l'interaction ; les taux de traction et de cisaillement."""
    out: Dict = {}
    if anc.get("type") == "boulon":
        b = _boulon(anc.get("boulon", "M12"), anc.get("classe", "8.8"))
        FtRd = Ft_Rd(b["classe"]["fub"], b["As"], float(meth.get("gamma_M2") or 1.25)) * 1e3 / gF
        FvRd = Fv_Rd(b["classe"]["av"], b["classe"]["fub"], b["As"], float(meth.get("gamma_M2") or 1.25)) * 1e3 / gF
        inter = Fv / FvRd + Ft / (1.4 * FtRd) if FtRd > 0 and FvRd > 0 else float("inf")
        out.update({"nom_ancrage": f"boulons {b['n']} classe {b['classe']['n']}", "FtRd": FtRd, "FvRd": FvRd, "As": b["As"], "fub": b["classe"]["fub"],
                    "av": b["classe"]["av"], "formule_inter": "F_v/F_v,Rd + F_t/(1,4·F_t,Rd) ≤ 1", "d": b["d"], "d0": b["d0"]})
    else:
        FtRd, FvRd = float(anc.get("NRd") or 0.0) * 1e3 / gF, float(anc.get("VRd") or 0.0) * 1e3 / gF
        bN = Ft / FtRd if FtRd > 0 else float("inf")
        bV = Fv / FvRd if FvRd > 0 else float("inf")
        inter = bN ** 1.5 + bV ** 1.5 if math.isfinite(bN) and math.isfinite(bV) else float("inf")
        out.update({"nom_ancrage": pluriel_ancrage(anc.get("nom")), "FtRd": FtRd, "FvRd": FvRd, "formule_inter": "(F_t/N_Rd)^1,5 + (F_v/V_Rd)^1,5 ≤ 1",
                    "d": 12.0, "d0": 14.0})
    taux_t = Ft / FtRd if FtRd > 0 else float("inf")
    taux_v = Fv / FvRd if FvRd > 0 else float("inf")
    out.update({"taux_t": taux_t, "taux_v": taux_v, "inter": inter, "taux_boulons": max(taux_t, taux_v, inter)})
    return out


def tp_requis(Mp: float, b_eff: float, lim: Dict, lim_de: Optional[Callable[[float], Dict]] = None) -> Tuple[float, Dict]:
    """(t_req, limites employées) : l'épaisseur requise √(6·M_p/(b_eff·σ_lim)) À LA f_y DE CETTE ÉPAISSEUR (NBN EN
    1993-1-1 ANB:2018 3.2.1(1), option a : f_y baisse au-delà de 16, 40… mm). Elle part de la f_y de la platine actuelle
    (``lim``) ; quand t_req tombe dans un palier de f_y plus basse (``lim_de(t)`` : les limites à l'épaisseur t), elle
    est reprise avec ce palier, jusqu'à ce que la f_y ne baisse plus (une ou deux passes en pratique ; chaque passe
    descend d'un palier au moins, la boucle finit). Jamais plus favorable que la platine actuelle : du côté sûr. Au-delà
    du tableau de l'ANB (MA.HorsTable), la dernière valeur reste (la platine est alors très loin du compte)."""
    t = math.sqrt(6 * Mp / (b_eff * lim["sigma"]))
    lim_req = lim
    if lim_de is None:
        return t, lim_req
    for _ in range(12):
        try:
            l2 = lim_de(t)
        except MA.HorsTable:
            break
        if l2["sigma"] >= lim_req["sigma"]:
            break
        lim_req = l2
        t = math.sqrt(6 * Mp / (b_eff * lim_req["sigma"]))
    return t, lim_req


def _flexion_platine(out: Dict, Z: float, m: float, n: int, largeur: float, e_bord: float, tp: float, lim: Dict,
                     lim_de: Optional[Callable[[float], Dict]] = None) -> None:
    """La platine en console du nu du montant à la rangée tendue : b_eff = min(largeur ; n·min(2πm ;
    4m + 1,25e)), M_p = Z·m, σ_p = 6·M_p/(b_eff·t_p²), épaisseur requise (``tp_requis`` : à la f_y de SON épaisseur ;
    ``lim_req`` la limite qu'elle emploie), taux."""
    if m <= 0:
        out["messages"].append("Boulons au nu du montant : pas de flexion de la platine (bras m ≤ 0)")
        out.update({"m": 0.0, "b_eff": largeur, "Mp": 0.0, "sigma_p": 0.0, "tp_req": 0.0, "lim_req": lim["sigma"], "taux_platine": 0.0, "e_bord": e_bord})
        return
    leff = n * min(2 * math.pi * m, 4 * m + 1.25 * e_bord)
    b_eff = min(largeur, leff)
    Mp = Z * m
    sigma_p = 6 * Mp / (b_eff * tp ** 2) if b_eff > 0 and tp > 0 else float("inf")
    tp_req, lim_req = tp_requis(Mp, b_eff, lim, lim_de) if b_eff > 0 else (float("inf"), lim)
    out.update({"m": m, "b_eff": b_eff, "leff": leff, "Mp": Mp, "sigma_p": sigma_p, "tp_req": tp_req, "lim_req": lim_req["sigma"], "e_bord": e_bord,
                "taux_platine": sigma_p / lim["sigma"]})


def _conclure(out: Dict, lim: Dict) -> Dict:
    out["lim_sigma"] = lim["sigma"]
    out["taux_max"] = max(out["taux_boulons"], out["taux_platine"])
    out["statut"] = statut(out["taux_max"])
    out["critere"] = max((("boulons · traction", out["taux_t"]), ("boulons · cisaillement", out["taux_v"]), ("boulons · interaction", out["inter"]),
                          ("platine · flexion", out["taux_platine"])), key=lambda kv: kv[1])[0]
    return out


def _refus(out: Dict, msg: str) -> Dict:
    out["messages"].append("Refus : " + msg)
    out["taux_max"], out["statut"] = None, "refus"
    return out


# La pince minimale d'un trou dans une plaque d'acier (EN 1993-1-8 Tab. 3.3 : e₁, e₂ ≥ 1,2·d₀) — audit du 28/11/2026, GC-09
# et GC-E18 : des ancrages hors de la platine ou un trou au ras du bord étaient acceptés, avec un bras de levier favorable.
# La distance au bord du BÉTON d'une cheville (c_min de l'ETA) reste à justifier avec le fabricant (méthode, « Ancrage »).
PINCE_MIN = 1.2


def _d0(anc: Dict) -> float:
    """Le diamètre du trou d'un ancrage : celui du boulon (bibliothèque), 14 mm pour une cheville (M12)."""
    return float(_boulon(anc.get("boulon", "M12"), anc.get("classe", "8.8"))["d0"]) if anc.get("type") == "boulon" else 14.0


# (lot DH, étape 4, P9 — K4.4/K5.3b, décision du bureau du 19/12/2026) LES NOMBRES DES MESSAGES : une SAISIE (une dimension de
# la platine, un entraxe, une résistance d'ancrage, une gorge) s'écrit telle que tapée (``affichage.saisie`` : la valeur
# gardée, trois décimales au plus, le signe « − », jamais « −0 ») ; une valeur CALCULÉE COMPARÉE à une limite (une pince, le
# bras qui reste au nu du montant) par ``f_ecart`` — la décimale qui les départage : « 16,79 mm < 16,8 mm », jamais
# « 16,8 mm < 16,8 mm » ; la limite calculée par ``f0`` (l'écriture des moteurs). Avant : « {x:g} » (« 10.5 ») et un
# arrondi au dixième (« 16,8 < 16,8 » pour 16,79 ; « t_p = −0 mm » pour −0,001).
def _pinces(out: Dict, e1: float, e2: float, d0: float, sens1: str, sens2: str) -> Optional[Dict]:
    """Le refus nommé d'une pince sous 1,2·d₀ (rangées hors de la platine comprises : pince négative) ; None sinon."""
    pmin = PINCE_MIN * d0
    for e, sens in ((e1, sens1), (e2, sens2)):
        if e < pmin - 1e-9:
            return _refus(out, f"pince {sens} = {f_ecart(e, pmin)} mm < 1,2·d₀ = {f0(pmin)} mm (EN 1993-1-8 Tab. 3.3) : "
                               "les ancrages sont trop près du bord de la platine, ou en dehors")
    return None


def platine_boulonnee(M: float, N: float, V: float, hp: float, pl: Dict, anc: Dict, a_cordon: float, meth: Dict, fy: float,
                      jonction: str = "angle", fy_de: Optional[Callable[[float], float]] = None) -> Dict:
    """M (N·mm) à la platine dans le sens de b_p, N (N, > 0 compression), V (N) ; h_p (mm)
    la dimension du montant dans le sens de l'effort ; ``pl`` {bp, lp, tp}, ``anc`` {type,
    n_par_rangee, ex, ey, boulon, classe, NRd, VRd} ; ``fy_de(t)`` : la f_y de la platine à l'épaisseur t (l'épaisseur
    requise se lit à SA f_y). Rend efforts, résistances, taux."""
    lim = limites(meth, fy)
    g = lim["gamma"]
    gF = float(meth.get("gamma_F") or 1.5) if meth.get("mode") != EUROCODE else 1.0
    n = int(anc.get("n_par_rangee") or 2)
    ex, ey = float(anc.get("ex") or 0.0), float(anc.get("ey") or 0.0)
    bp, lp, tp = float(pl.get("bp") or 0.0), float(pl.get("lp") or 0.0), float(pl.get("tp") or 0.0)
    out: Dict = {"mode": "platine", "n_total": 2 * n, "n_tendus": n, "ex": ex, "ey": ey, "bp": bp, "lp": lp, "tp": tp, "hp": hp, "messages": [], "gamma": g, "gamma_F": gF,
                 "fy": fy}
    if tp <= 0:
        return _refus(out, f"épaisseur de platine nulle ou négative (t_p = {AF.saisie(tp)} mm)")
    if ex <= hp:
        return _refus(out, f"l'entraxe e_x = {AF.saisie(ex)} mm des rangées doit dépasser la dimension h_p = {AF.saisie(hp)} mm du montant")
    if n > 1 and (n - 1) * ey >= lp:
        return _refus(out, f"{n} boulons à e_y = {AF.saisie(ey)} mm ne tiennent pas dans la largeur l_p = {AF.saisie(lp)} mm")
    d0 = _d0(anc)
    if _pinces(out, (bp - ex) / 2, (lp - (n - 1) * ey) / 2, d0, "e₁ = (b_p − e_x)/2", "e₂ = (l_p − (n − 1)·e_y)/2"):
        return out
    pied = a_cordon * S2 if jonction == "angle" else 0.0          # le pied du cordon d'angle sur la platine
    if ex / 2 - hp / 2 < d0 / 2 + pied - 1e-9:
        # (GC-E18) le trou mord le cordon ou le montant : la platine n'a plus de bras (m ≤ 0), le moteur lui donnait 0 %
        return _refus(out, f"les trous (d₀ = {AF.saisie(d0)} mm) mordent le pied du montant ou de son cordon : e_x/2 − h_p/2 = "
                           f"{f_ecart(ex / 2 - hp / 2, d0 / 2 + pied)} mm < d₀/2 + a·√2 = {f0(d0 / 2 + pied)} mm")
    Md, Nd, Vd = g * abs(M), g * N, g * abs(V)
    z = ex / 2 + hp / 2
    Z = max(0.0, (Md - Nd * hp / 2) / z)
    if Nd < 0:
        # (audit du 28/11/2026, GC-03 / GC-E02) sous traction N_t = −N : tant que M < N_t·e_x/2, l'appui au nu comprimé se
        # décolle (sa réaction serait négative) et les deux rangées tirent — Z = M/e_x + N_t/2. L'enveloppe des deux modèles
        # (le plus grand est toujours celui dont l'équilibre est valable), écrite dans l'étude §2.4, la méthode et la note
        Z = max(Z, Md / ex - Nd / 2)
    Ft, Fv = Z / n, Vd / (2 * n)
    out.update({"z": z, "Z": Z, "Ft": Ft, "Fv": Fv, "M": Md, "N": Nd, "V": Vd})
    out.update(_resistances(anc, meth, gF, Ft, Fv))
    # la platine : bande en console du nu du montant à la rangée tendue
    deduc = 0.8 * a_cordon * S2 if jonction == "angle" else 0.0
    _flexion_platine(out, Z, ex / 2 - hp / 2 - deduc, n, lp, (lp - (n - 1) * ey) / 2, tp, lim,
                     (lambda t: limites(meth, fy_de(t))) if fy_de else None)
    return _conclure(out, lim)


def platine_laterale(M: float, P: float, V: float, Mz: float, b_post: float, pl: Dict, anc: Dict, a_cordon: float, meth: Dict, fy: float,
                     jonction: str = "angle", fy_de: Optional[Callable[[float], float]] = None) -> Dict:
    """Platine LATÉRALE : M (N·mm) au centre de la platine (axe horizontal le long du garde-corps),
    P (N, > 0) l'arrachement normal à la platine, V (N) le cisaillement dans son plan (vertical,
    et horizontal à l'angle), M_z (N·mm) la torsion autour de la normale (montant d'angle) ;
    b_post (mm) la largeur du montant le long de la platine ; ``pl`` {bp (hauteur), lp (largeur),
    tp}, ``anc`` {type, n_par_rangee (les colonnes, par paires de part et d'autre du montant), ex
    (entraxe vertical des deux rangées), ey (entraxe horizontal), …} ; ``fy_de(t)`` : la f_y de la platine à
    l'épaisseur t. Couple d'ancrages (la rangée haute tendue, la basse en appui) : z = e_x, Z = M/z + P/2."""
    lim = limites(meth, fy)
    g = lim["gamma"]
    gF = float(meth.get("gamma_F") or 1.5) if meth.get("mode") != EUROCODE else 1.0
    n = int(anc.get("n_par_rangee") or 2)
    ex, ey = float(anc.get("ex") or 0.0), float(anc.get("ey") or 0.0)
    bp, lp, tp = float(pl.get("bp") or 0.0), float(pl.get("lp") or 0.0), float(pl.get("tp") or 0.0)
    d_h = float(pl.get("d_h") or 0.0)
    out: Dict = {"mode": LATERALE, "n_total": 2 * n, "n_tendus": n, "ex": ex, "ey": ey, "bp": bp, "lp": lp, "tp": tp, "hp": b_post, "b_post": b_post, "d_h": d_h,
                 "messages": [], "gamma": g, "gamma_F": gF, "fy": fy}
    d0 = 14.0 if anc.get("type") != "boulon" else _boulon(anc.get("boulon", "M12"), anc.get("classe", "8.8"))["d0"]
    if n % 2:
        return _refus(out, f"platine latérale : les chevilles vont par paires de part et d'autre du montant ({n} par rangée saisi)")
    if ey <= b_post + d0:
        return _refus(out, f"platine latérale : l'entraxe e_y = {AF.saisie(ey)} mm des colonnes doit dépasser la largeur b = {AF.saisie(b_post)} mm "
                           "du montant plus un trou")
    if ex >= bp:
        return _refus(out, f"platine latérale : l'entraxe e_x = {AF.saisie(ex)} mm des rangées ne tient pas dans la hauteur b_p = {AF.saisie(bp)} mm")
    if (n - 1) * ey >= lp:
        return _refus(out, f"platine latérale : {n} colonnes à e_y = {AF.saisie(ey)} mm ne tiennent pas dans la largeur l_p = {AF.saisie(lp)} mm")
    if tp <= 0:
        return _refus(out, f"platine latérale : épaisseur nulle ou négative (t_p = {AF.saisie(tp)} mm)")
    if _pinces(out, (bp - ex) / 2, (lp - (n - 1) * ey) / 2, d0, "e₁ = (b_p − e_x)/2", "e₂ = (l_p − (n − 1)·e_y)/2"):
        out["messages"][-1] = out["messages"][-1].replace("Refus : ", "Refus : platine latérale : ", 1)
        return out
    pied = a_cordon * S2 if jonction == "angle" else 0.0
    if ey / 2 - b_post / 2 < d0 / 2 + pied - 1e-9:
        return _refus(out, f"platine latérale : les trous (d₀ = {AF.saisie(d0)} mm) mordent le montant ou ses cordons : e_y/2 − b/2 = "
                           f"{f_ecart(ey / 2 - b_post / 2, d0 / 2 + pied)} mm < d₀/2 + a·√2 = {f0(d0 / 2 + pied)} mm")
    Md, Pd, Vd, Mzd = g * abs(M), g * max(P, 0.0), g * abs(V), g * abs(Mz)
    z = ex
    Z = Md / z + Pd / 2
    xs = [(k - (n - 1) / 2) * ey for k in range(n)]
    r2 = sum(x * x + (ex / 2) ** 2 for x in xs) * 2
    r_max = math.hypot(max(abs(x) for x in xs), ex / 2)
    Fv_tors = Mzd * r_max / r2 if r2 > 0 else 0.0
    Ft, Fv = Z / n, Vd / (2 * n) + Fv_tors
    out.update({"z": z, "Z": Z, "Ft": Ft, "Fv": Fv, "Fv_tors": Fv_tors, "M": Md, "N": -Pd, "P": Pd, "V": Vd, "Mz": Mzd})
    out.update(_resistances(anc, meth, gF, Ft, Fv))
    deduc = 0.8 * a_cordon * S2 if jonction == "angle" else 0.0
    _flexion_platine(out, Z, ey / 2 - b_post / 2 - deduc, n, bp, (bp - ex) / 2, tp, lim,
                     (lambda t: limites(meth, fy_de(t))) if fy_de else None)
    return _conclure(out, lim)


def pluriel_ancrage(nom: str) -> str:
    """« cheville M12 » → « chevilles M12 » : le premier mot, s'il est un nom commun au singulier,
    prend son pluriel (le nom de la cheville est saisi librement, toujours comptée par deux au moins)."""
    mots = (nom or "chevilles").strip().split(" ", 1)
    m0 = mots[0]
    if m0 and m0[0].islower() and m0[-1].isalpha() and not m0.endswith(("s", "x")):
        mots[0] = m0 + "s"
    return " ".join(mots)


def texte_ancrage(anc: Dict, court: bool = False) -> str:
    """« 2 × 2 chevilles M12 (N_Rd 9 kN, V_Rd 12 kN) » ; ``court`` : sans les résistances (libellé d'élément)."""
    n = int(anc.get("n_par_rangee") or 2)
    if anc.get("type") == "boulon":
        return f"2 × {n} boulons {anc.get('boulon', 'M12')} {anc.get('classe', '8.8')}"
    base = f"2 × {n} {pluriel_ancrage(anc.get('nom'))}"
    return base if court else base + f" (N_Rd {AF.saisie(float(anc.get('NRd') or 0))} kN, V_Rd {AF.saisie(float(anc.get('VRd') or 0))} kN)"


def texte_platine(fx: Dict) -> str:
    """« platine 150 × 150 × 10 mm » (sur la dalle : b_p × l_p × t_p ; latérale : l_p × b_p × t_p, largeur × hauteur)."""
    pl = fx.get("platine") or {}
    bp, lp, tp = float(pl.get("bp") or 0), float(pl.get("lp") or 0), float(pl.get("tp") or 0)
    if fx.get("type") == LATERALE:
        return (f"platine latérale {AF.saisie(lp)} × {AF.saisie(bp)} × {AF.saisie(tp)} mm (largeur × hauteur × épaisseur), "
                f"descente d_h = {AF.saisie(float(pl.get('d_h') or 0))} mm")
    return f"platine {AF.saisie(bp)} × {AF.saisie(lp)} × {AF.saisie(tp)} mm"


def texte_soudure(soud: Dict) -> str:
    jon = soud.get("jonction", "angle")
    tr = soud.get("troncons") or {}
    disc = f", par {int(tr.get('n'))} tronçons de {AF.saisie(float(tr.get('l')))} mm" if int(tr.get("n") or 0) >= 1 else ""
    if jon == "pleine":
        return "pleine pénétration (la soudure vaut la pièce)"
    if jon == "partielle":
        r = float(soud.get("renfort") or 0)
        return f"pénétration partielle p = {AF.saisie(float(soud.get('p', 0)))} mm" + (f" + renfort a_r = {AF.saisie(r)}" if r > 0 else "") + disc
    return f"cordon d'angle a = {AF.saisie(float(soud.get('a', 0)))} mm" + disc
