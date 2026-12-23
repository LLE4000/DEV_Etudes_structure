# -*- coding: utf-8 -*-
"""TORSION DE SAINT-VENANT, GAUCHISSEMENT, CENTRE ET AIRES DE CISAILLEMENT — ce que ce moteur sait JUSTIFIER, avec sa
méthode et son domaine, et ce qu'il ne calcule pas, avec la raison. Aucune valeur n'est donnée hors de son domaine.

LES CAS (la matière finale décide, via le tableau par opération de rdm/section_operations.py) :
  - un PROFILÉ du catalogue ENTIER (ni coupé, ni percé, ni recouvert) : I_t, I_w, A_v et centre de cisaillement du
    catalogue (acier/donnees/profiles.json, sa méthode est rendue) — une valeur de catalogue ne vaut que pour le profil
    entier ; A_v suit l'âme : profil tourné de 90° → A_v,y et A_v,z échangées, autre angle → non donnée ;
  - un TUBE rond entier (anneau exact) : I_t = π(R⁴ − r⁴)/2 (Saint-Venant, exact), I_w = 0, centre de cisaillement au
    centre, A_v = 2A/π (EN 1993-1-1 § 6.2.6(3)(g)) ;
  - un ROND plein : I_t = πR⁴/2 (exact), I_w = 0, centre ; A_v non donnée (hors EN 1993-1-1 § 6.2.6(3)) ;
  - un PLAT (rectangle plein) : I_t par la série exacte du rectangle (Saint-Venant ; Timoshenko et Goodier, Théorie de
    l'élasticité § 109), I_w = 0 (paroi plane unique, théorie de Vlasov), centre ; A_v non donnée ;
  - un TUBE RECTANGULAIRE entier : I_t de Bredt, EN 10210-2 annexe B (la formule du catalogue), I_w = 0 (section creuse
    fermée bisymétrique, comme le catalogue), centre ; A_v = A·h/(b + h) et A·b/(b + h) (EN 1993-1-1 § 6.2.6(3)(f)) ;
  - des PIÈCES DISJOINTES, chacune entière et d'un des cas ci-dessus : I_t = Σ des I_t propres, et la phrase « la
    rigidité d'ensemble du treillis dépend des diagonales et des liaisons » ; I_w, centre et A_v d'ensemble : non
    calculés (ils dépendent des liaisons) ;
  - TOUT LE RESTE (tube entaillé — la section devient ouverte —, profil coupé ou percé, pièces qui se touchent ou se
    recouvrent, forme libre) : « non calculé », avec la raison. La torsion de Saint-Venant d'une section quelconque
    demande une résolution numérique du problème de Prandtl sur la section entière, que ce moteur ne fait pas.

Unités : I_t mm⁴, I_w mm⁶, A_v mm², centre (y ; z) mm. Chaque grandeur rend {"valeur", "methode"} ou {"valeur": None,
"raison"}.
"""
import math
from typing import Dict, List, Optional, Sequence

from acier.ecriture import exacte  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import section_profils as PR

PHRASE_TREILLIS = "la rigidité d'ensemble du treillis dépend des diagonales et des liaisons"
RAISON_GENERALE = ("la torsion de Saint-Venant d'une section quelconque demande la résolution numérique du problème de "
                   "Prandtl sur la section entière, que ce moteur ne fait pas")
TERMES_SERIE = 60            # termes impairs de la série du rectangle (le reste est < 10⁻¹² relatif)


def _ok(valeur, methode: str) -> Dict:
    return {"valeur": valeur, "methode": methode}


def _non(raison: str) -> Dict:
    return {"valeur": None, "raison": raison}


# ================================================================================================ formules fermées
def it_anneau(R: float, r: float) -> float:
    """Saint-Venant, section annulaire (exact) : I_t = π(R⁴ − r⁴)/2 ; r = 0 : le rond plein."""
    return math.pi * (R ** 4 - r ** 4) / 2.0


def it_rectangle(b: float, h: float) -> float:
    """Saint-Venant, rectangle plein (série exacte) : avec a ≥ t les deux côtés, I_t = a·t³/3·[1 − 192·t/(π⁵·a)·
    Σ_(n impair) tanh(n·π·a/(2t))/n⁵]."""
    a, t = max(b, h), min(b, h)
    s = sum(math.tanh(n * math.pi * a / (2.0 * t)) / n ** 5 for n in range(1, 2 * TERMES_SERIE, 2))
    return a * t ** 3 / 3.0 * (1.0 - 192.0 * t / (math.pi ** 5 * a) * s)


def it_creux_rect(b: float, h: float, t: float, r_ext: float, r_int: float) -> float:
    """Bredt, EN 10210-2 annexe B : r_c = (r_ext + r_int)/2, h_m = 2[(b − t) + (h − t)] − 2·r_c·(4 − π),
    A_h = (b − t)(h − t) − r_c²·(4 − π), k = 2·A_h·t/h_m, I_t = t³·h_m/3 + 2·k·A_h."""
    rc = (r_ext + r_int) / 2.0
    hm = 2.0 * ((b - t) + (h - t)) - 2.0 * rc * (4.0 - math.pi)
    Ah = (b - t) * (h - t) - rc * rc * (4.0 - math.pi)
    k = 2.0 * Ah * t / hm
    return t ** 3 * hm / 3.0 + 2.0 * k * Ah


# ================================================================================================ une pièce entière
def _angle_quart(inst: Dict) -> Optional[int]:
    """0 si la pièce garde son orientation (à 180° près), 1 si elle est tournée d'un quart de tour, None sinon."""
    a = math.degrees(inst["placement"].angle) % 180.0
    if min(a, 180.0 - a) < 1e-9:
        return 0
    if abs(a - 90.0) < 1e-9:
        return 1
    return None


def _aires_suivant_axes(inst: Dict, av_z: float, av_y: float, methode: str) -> Dict:
    """A_v,z (effort selon z) et A_v,y (selon y) d'une pièce, données dans son repère et tournées avec elle."""
    q = _angle_quart(inst)
    if q is None:
        r = f"pièce tournée de {exacte(round(math.degrees(inst['placement'].angle) % 360.0, 4))}° : A_v se rapporte à l'âme et aux ailes"
        return {"Av_z": _non(r), "Av_y": _non(r)}
    if q == 1:
        av_z, av_y = av_y, av_z
    return {"Av_z": _ok(av_z, methode), "Av_y": _ok(av_y, methode)}


def piece_entiere(inst: Dict, A: float) -> Optional[Dict]:
    """Torsion, gauchissement, centre et aires de cisaillement d'UNE pièce entière (A : son aire) : {"cas", "domaine",
    "It", "Iw", "centre_cisaillement", "Av_y", "Av_z"} ; None si sa forme n'a pas de formule (forme libre)."""
    f, p = inst["forme"], inst["placement"]
    t = f.get("type")
    centre = list(p.point((0.0, 0.0)))
    if t == "profil":
        fi = inst["info"]["fiche"]
        forme = PR.FORME_FAMILLE.get(fi["famille"])
        meth = f"catalogue ({fi['nom']}) : {fi.get('methode_It') or 'méthode non dite'}"
        out = {"cas": "profil_catalogue", "domaine": f"profilé {fi['nom']} du catalogue, entier",
               "It": _ok(fi["It"] * 1e4, meth) if fi.get("It") is not None else _non("non donné par le catalogue")}
        if fi.get("Iw") is not None:
            out["Iw"] = _ok(fi["Iw"] * 1e6, f"catalogue ({fi['nom']})")
        else:
            out["Iw"] = _non("non donné par le catalogue (cornière : gauchissement secondaire négligé, comme les catalogues)")
        G = inst.get("G")
        if fi.get("y_s") is not None and G is not None:
            v = p.vecteur((fi["y_s"], fi.get("z_s") or 0.0))
            out["centre_cisaillement"] = _ok([G[0] + v[0], G[1] + v[1]], f"catalogue ({fi['nom']}, théorie de Vlasov)")
        elif forme == "L":
            d = fi["dims"]
            loc = (-float(d["b"]) / 2.0 + float(d["t"]) / 2.0, -float(d["h"]) / 2.0 + float(d["t"]) / 2.0)
            out["centre_cisaillement"] = _ok(list(p.point(loc)), "intersection des lignes moyennes des deux ailes (parois minces)")
        elif G is not None:
            out["centre_cisaillement"] = _ok(list(G), "au centre de gravité (deux axes de symétrie)")
        else:
            out["centre_cisaillement"] = _non("centre de gravité inconnu")
        if fi.get("Avz") is not None and fi.get("Avy") is not None:
            out.update(_aires_suivant_axes(inst, fi["Avz"] * 100.0, fi["Avy"] * 100.0, f"catalogue ({fi['nom']}, EN 1993-1-1 § 6.2.6(3))"))
        else:
            r = "non donnée par le catalogue (hors EN 1993-1-1 § 6.2.6(3))"
            out.update({"Av_z": _non(r), "Av_y": _non(r)})
        return out
    if t == "tube":
        R, r = float(f["d"]) / 2.0, float(f["d"]) / 2.0 - float(f["t"])
        av = _ok(2.0 * A / math.pi, "EN 1993-1-1 § 6.2.6(3)(g) : A_v = 2A/π")
        return {"cas": "anneau", "domaine": "tube rond entier (anneau exact)",
                "It": _ok(it_anneau(R, r), "Saint-Venant, anneau (exact) : I_t = π(R⁴ − r⁴)/2"),
                "Iw": _ok(0.0, "section circulaire : pas de gauchissement"),
                "centre_cisaillement": _ok(centre, "au centre (symétrie de révolution)"), "Av_z": av, "Av_y": dict(av)}
    if t == "rond":
        R = float(f["d"]) / 2.0
        r = "non donnée : l'EN 1993-1-1 § 6.2.6(3) ne traite pas le rond plein"
        return {"cas": "rond", "domaine": "rond plein entier",
                "It": _ok(it_anneau(R, 0.0), "Saint-Venant, disque (exact) : I_t = πR⁴/2"),
                "Iw": _ok(0.0, "section circulaire : pas de gauchissement"),
                "centre_cisaillement": _ok(centre, "au centre (symétrie de révolution)"), "Av_z": _non(r), "Av_y": _non(r)}
    if t in ("plat", "rect"):
        b, h = float(f["b"]), float(f["h"])
        r = "non donnée : l'EN 1993-1-1 § 6.2.6(3) ne traite pas le plat plein"
        return {"cas": "plat", "domaine": f"plat {exacte(b)} × {exacte(h)} entier (rectangle plein)",
                "It": _ok(it_rectangle(b, h), "Saint-Venant, série exacte du rectangle (Timoshenko et Goodier, § 109)"),
                "Iw": _ok(0.0, "paroi plane unique : I_w = 0 (théorie de Vlasov)"),
                "centre_cisaillement": _ok(centre, "au centre (deux axes de symétrie)"), "Av_z": _non(r), "Av_y": _non(r)}
    if t == "tube_rect":
        b, h, ep = float(f["b"]), float(f["h"]), float(f["t"])
        re = float(f.get("r_ext", 0.0) or 0.0)
        ri = float(f.get("r_int", max(re - ep, 0.0)))
        out = {"cas": "creux_rect", "domaine": f"tube rectangulaire {exacte(b)} × {exacte(h)} × {exacte(ep)} entier, épaisseur constante",
               "It": _ok(it_creux_rect(b, h, ep, re, ri), "Bredt, EN 10210-2 annexe B"),
               "Iw": _ok(0.0, "section creuse fermée bisymétrique : gauchissement négligé (comme le catalogue)"),
               "centre_cisaillement": _ok(centre, "au centre (deux axes de symétrie)")}
        out.update(_aires_suivant_axes(inst, A * h / (b + h), A * b / (b + h), "EN 1993-1-1 § 6.2.6(3)(f) : A·h/(b + h), A·b/(b + h)"))
        return out
    return None


# ================================================================================================ la section
def _non_calcule(raison: str) -> Dict:
    nc = _non(raison)
    return {"cas": "non_calcule", "domaine": None, "It": dict(nc), "Iw": dict(nc), "centre_cisaillement": dict(nc),
            "Av_y": dict(nc), "Av_z": dict(nc), "phrase": None, "pieces": []}


def torsion(modele, operations: Sequence[Dict], composantes: Sequence) -> Dict:
    """Ce que la section permet de dire de la torsion et du cisaillement (voir l'en-tête). ``operations`` : le tableau
    par opération (rdm/section_operations.py) ; ``composantes`` : les morceaux de matière de la frontière finale."""
    pleins = [i for i in modele.instances if i["role"] == "plein"]
    lignes = [li for op in operations for li in op["copies"]]
    if not pleins:
        return _non_calcule("aucune pièce")
    modifiee = [li for li in lignes if li["role"] != "plein" and li["effet"] != "sans_effet"]
    recouvre = [li for li in lignes if li["role"] == "plein" and li["recouvrement"] > 0.0 and li["A"] != 0.0]
    vides = [li for li in lignes if li["role"] == "plein" and li["effet"] == "sans_effet"]
    if modifiee:
        cibles = {i["objet"] for i in pleins}
        noms = {i["forme"].get("type") for i in pleins}
        ops = {li["type"] for li in modifiee}
        if noms <= {"tube", "profil"} and ops == {"entaille"}:
            return _non_calcule("tube entaillé : la paroi est coupée, la section devient ouverte et n'a plus la torsion de "
                                "l'anneau ; " + RAISON_GENERALE)
        if any(i["forme"].get("type") == "profil" for i in pleins):
            return _non_calcule("profil coupé ou percé : les valeurs du catalogue ne valent que pour le profil entier ; "
                                + RAISON_GENERALE)
        return _non_calcule(f"pièce{'s' if len(cibles) > 1 else ''} modifiée{'s' if len(cibles) > 1 else ''} par un trou "
                            "ou une coupe : les formules de la pièce entière ne s'appliquent plus ; " + RAISON_GENERALE)
    if recouvre or vides:
        return _non_calcule("pièces qui se recouvrent : la torsion d'ensemble n'est pas la somme de celles des pièces ; "
                            + RAISON_GENERALE)
    aires = {(li["objet"], li["copie"]): li["A"] for li in lignes if li["role"] == "plein"}
    pieces: List[Dict] = []
    for inst in pleins:
        inst = dict(inst, G=_centre_piece(inst, lignes))
        pe = piece_entiere(inst, aires.get((inst["objet"], inst["copie"]), 0.0))
        if pe is None:
            return _non_calcule(f"forme libre (objet {inst['objet']}, {inst['forme'].get('type')}) : aucune formule fermée ; "
                                + RAISON_GENERALE)
        pe.update({"objet": inst["objet"], "copie": inst["copie"]})
        pieces.append(pe)
    if len(pieces) == 1:
        out = dict(pieces[0])
        out.update({"phrase": None, "pieces": []})
        return out
    if len(composantes) != len(pieces):
        return _non_calcule("pièces qui se touchent : elles forment une section assemblée dont la torsion n'est pas la somme "
                            "de celles des pièces ; " + RAISON_GENERALE)
    if any(pe["It"]["valeur"] is None for pe in pieces):
        manque = next(pe for pe in pieces if pe["It"]["valeur"] is None)
        return _non_calcule(f"pièce {manque['objet']} : I_t propre inconnu ({manque['It'].get('raison')})")
    nc = _non(f"pièces séparées : dépend des liaisons ({PHRASE_TREILLIS})")
    return {"cas": "pieces_disjointes", "domaine": f"{len(pieces)} pièces séparées, chacune entière",
            "It": _ok(sum(pe["It"]["valeur"] for pe in pieces), "somme des I_t propres des pièces"),
            "Iw": dict(nc), "centre_cisaillement": dict(nc), "Av_y": dict(nc), "Av_z": dict(nc),
            "phrase": PHRASE_TREILLIS,
            "pieces": [{"objet": pe["objet"], "copie": pe["copie"], "cas": pe["cas"], "It": pe["It"]} for pe in pieces]}


def _centre_piece(inst: Dict, lignes: Sequence[Dict]) -> Optional[List[float]]:
    """Le centre de gravité d'une pièce entière : celui de sa ligne au tableau (sa zone ajoutée est la pièce entière)."""
    for li in lignes:
        if li["objet"] == inst["objet"] and li["copie"] == inst["copie"] and li["y"] is not None:
            return [li["y"], li["z"]]
    return None
