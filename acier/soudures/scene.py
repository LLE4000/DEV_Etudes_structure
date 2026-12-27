# -*- coding: utf-8 -*-
"""LA SCÈNE des soudures : ce qui se dessine d'un cas, en mm, COMMUNE à l'écran (``api_web/soudures_dessin.py``, le SVG)
et à la note PDF (spécification de l'écran § 5, § 6, § 13 ; 04/12/2026). Pur Python, sans moteur de rendu.

``scene(cas, res)`` part du cas et de son résultat (``etat.verifier``) et rend :

- ``pieces`` : la pièce rapportée (un plat, un tube, un profilé) et son support (« âme », « platine », « paroi ») ;
- ``bords`` : les arêtes candidates d'un préréglage (soudées ou libres), ``cordons`` : chaque cordon soudé, sa géométrie
  DÉPOSÉE, ses portions EFFICACES (celles du calcul), sa gorge, son emprise, son taux, son flux maximal, ses résultantes ;
- ``angles`` (passe arrêtée ⊘ ou continue ●), ``cotes`` (les cotes SAISIES, avec la clé du champ qui les porte) ;
- ``charge`` (R, les efforts saisis, signés), ``G``, ``critiques`` (TOUS les ex æquo), ``stations`` (les flux du moteur) ;
- ``ligne_charge``, ``bras``, ``moment_G``, ``hors_plan`` ; ``doublons`` (la portion commune) ; ``encarts`` (l'élévation
  d'un tube posé, la coupe de deux plats) ;
- ``echelle_q`` (N/mm, 1·2·5 × 10ⁿ, du moteur) et ``longueur_q`` (mm de dessin par N/mm : la plus grande flèche fait
  environ 15 % de l'étendue) ; ``etendue`` (la boîte de tout ce qui se dessine, mm).

``etiquettes(sc, vue, k)`` PLACE les étiquettes d'une vue (« assemblage » ou « efforts ») pour une échelle de dessin
donnée — ``k`` mm par pixel (l'écran) ou par point (la note) : chacune essaie ses places dans l'ordre et prend la première
où elle ne recouvre ni une autre étiquette ni un cordon. Le test ``tests/test_soudures_scene.py`` le vérifie sur les cas
de la recette, et que l'écran et la note lisent les mêmes nombres.

(Lot DH, K1.3) La vue « note » (le croquis de la note PDF) reçoit en plus ce que son peintre pose à une place FIXE —
le repère, les noms des pièces, les ⊙/⊗ du flux (``fixes``) —, inscrit AVANT les taux : une étiquette s'en tient à
l'écart lisible de la règle de place libre (``rdm/placement.py``, importée telle quelle) ; le nom de l'axe neutre y est
placé à une place libre seulement (sinon, la légende du croquis le nomme). Les vues de l'écran ne changent pas.

Rien n'est calculé ici (R3) : la géométrie est celle des éléments saisis et des cordons du calcul ; les nombres sont ceux
du moteur. Unités : mm, N, N·mm ; y vers le haut ; angles en degrés.
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from acier.profiles.designation import ecrite
from rdm import placement as PL

from . import configurations as CF
from . import libres as LB
from . import topologie as TP
from .affichage import gorge_soudure, nombre, taux_texte

RACINE2 = math.sqrt(2.0)
PLATS = ("ligne", "paralleles", "rectangle", "c_gauche", "c_droit")
NOMS_BORDS = {"haut": "haut", "droite": "droit", "bas": "bas", "gauche": "gauche"}
FRACTION_Q = 0.15                # la plus grande flèche de flux : 15 % de l'étendue (spécification § 6.2)
# les corps des étiquettes (px à l'écran, pt dans la note) et la place d'une étiquette : son texte + 12 de haut, ses
# caractères × 0,58 corps + 12 de large (une estimation sans police : la même pour le placement et le contrôle)
CORPS = {"critique": 12.5, "cote": 12.5, "pastille": 11.5, "g": 12.0, "bras": 12.5, "mg": 13.0, "charge": 12.5, "nom": 11.5,
         "doublon": 12.5, "profil": 12.5, "r": 12.0, "face": 12.0}


def largeur_texte(texte: str, corps: float) -> float:
    """La largeur estimée d'une étiquette (unités du corps : px ou pt), son fond compris."""
    return len(texte) * corps * 0.58 + 12.0


def hauteur_texte(corps: float) -> float:
    return corps + 12.0


# ------------------------------------------------------------------ géométrie
def point_arc(c: Sequence[float], r: float, ang: float) -> Tuple[float, float]:
    a = math.radians(ang)
    return c[0] + r * math.cos(a), c[1] + r * math.sin(a)


def echantillons(geo: Dict, pas_deg: float = 4.0) -> List[Tuple[float, float]]:
    """Les points d'une géométrie (un segment : ses deux bouts ; un arc : un point tous les ``pas_deg`` au plus)."""
    if geo["type"] == "segment":
        return [tuple(geo["p1"]), tuple(geo["p2"])]
    n = max(4, int(math.ceil(abs(geo["balayage"]) / pas_deg)))
    return [point_arc(geo["c"], geo["r"], geo["ang1"] + geo["balayage"] * i / n) for i in range(n + 1)]


def tangente(geo: Dict, f: float) -> Tuple[float, float]:
    """La tangente unitaire (sens de parcours) à la fraction ``f`` de la géométrie."""
    if geo["type"] == "segment":
        dx, dy = geo["p2"][0] - geo["p1"][0], geo["p2"][1] - geo["p1"][1]
        n = math.hypot(dx, dy) or 1.0
        return dx / n, dy / n
    a = math.radians(geo["ang1"] + geo["balayage"] * f)
    s = 1.0 if geo["balayage"] >= 0 else -1.0
    return -s * math.sin(a), s * math.cos(a)


def exterieur(geo: Dict, f: float, cote: int) -> Tuple[float, float]:
    """La normale unitaire du côté OPPOSÉ à la pièce rapportée (``cote`` +1 : la pièce à gauche du parcours) : la bande
    d'un cordon se dessine de ce côté-là, hors de la pièce."""
    ex, ey = tangente(geo, f)
    g = (-ey, ex)                                       # la normale à gauche
    return (-g[0], -g[1]) if cote >= 0 else g


def bande(geo: Dict, cote: int, largeur: float, rentre: float = 0.0) -> List[Tuple[float, float]]:
    """Le polygone d'une bande de cordon : la ligne de racine, puis la même décalée de ``largeur`` hors de la pièce ; ``rentre`` : la
    part de cette largeur qui est DANS la pièce (``emprise``)."""
    pts = echantillons(geo)
    n = len(pts) - 1
    dedans, dehors = [], []
    for i, P in enumerate(pts):
        u = exterieur(geo, i / n if n else 0.0, cote)
        dedans.append((P[0] - u[0] * rentre, P[1] - u[1] * rentre))
        dehors.append((P[0] + u[0] * (largeur - rentre), P[1] + u[1] * (largeur - rentre)))
    return dedans + dehors[::-1]


def emprise(soudure: str, a: float, arc: bool = False) -> Tuple[float, float]:
    """(largeur, part DANS la pièce), mm, de ce qu'une soudure occupe en travers de sa ligne : un cordon d'angle, a·√2 hors de la
    pièce ; une pénétration, sa profondeur ``a`` (p, ou l'épaisseur t) dans la pièce, depuis sa face (« partielle », la paroi d'un tube)
    ou de part et d'autre de sa ligne (le plan moyen d'une pleine pénétration, la ligne d'un bout à bout). Avant la relecture du
    24/12/2026, un plat de 20 à pleine pénétration était dessiné avec une bande de 28 mm hors du plat."""
    if soudure == "angle":
        return a * RACINE2, 0.0
    return a, a if soudure == "partielle" or (soudure == "pleine" and arc) else a / 2.0


def bande_cordon(c: Dict, geo: Dict, mini: float) -> List[Tuple[float, float]]:
    """La bande d'un cordon ``c`` de la scène (son ``emprise``) le long de ``geo``, large de ``mini`` au moins."""
    larg = max(c["emprise"][0], mini)
    return bande(geo, c["cote"], larg, larg * c["emprise"][1] / c["emprise"][0] if c["emprise"][0] > 0.0 else 0.0)


def _poids(r: Dict) -> bool:
    """Une ligne de gorge du BORD d'une pleine pénétration (t/6 : ``cordon.lignes_pleine_penetration``) — un poids du calcul : le dessin
    montre la soudure sur sa ligne du milieu."""
    return bool(r.get("pleine")) and float(r.get("a") or 0.0) < 0.5 * float(r.get("t_piece") or 0.0)


def geo_cordon(row: Dict) -> Dict:
    """La géométrie d'un cordon de CALCUL (``etat._ligne_cordon``) : son segment efficace (``efficace``, ses bouts nommés par
    le moteur ; à défaut, la ligne entière), ou son arc efficace."""
    if row.get("arc"):
        a = row["arc"]
        return {"type": "arc", "c": [a["xc"], a["yc"]], "r": a["r"], "ang1": a["ang1"], "balayage": a["balayage"]}
    if row.get("efficace"):
        return {"type": "segment", "p1": list(row["efficace"][0][:2]), "p2": list(row["efficace"][1][:2])}
    return {"type": "segment", "p1": list(row["p1"][:2]), "p2": list(row["p2"][:2])}


def geo_depose(row: Dict) -> Dict:
    """La géométrie DÉPOSÉE d'un cordon de calcul : la ligne entière d'un segment ; un arc, son arc (efficace)."""
    if row.get("arc"):
        return geo_cordon(row)
    return {"type": "segment", "p1": list(row["p1"][:2]), "p2": list(row["p2"][:2])}


def boite(pts: Sequence[Sequence[float]]) -> List[float]:
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _union(a: Optional[List[float]], b: Optional[List[float]]) -> Optional[List[float]]:
    if a is None:
        return b
    if b is None:
        return a
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


# ------------------------------------------------------------------ la scène
def sorte_du_cas(cas: Dict) -> str:
    """« plat » (un préréglage plan), « tube », « profil », « libre » (des cordons libres) ou « gabarit » (C1 … C7)."""
    if cas.get("config") != "C8":
        return "gabarit"
    nom = ((cas.get("params") or {}).get("prereglage") or {}).get("nom")
    if nom in PLATS:
        return "plat"
    if nom in ("tube", "profil"):
        return nom
    return "libre"


def _profil_catalogue(nom: str) -> Optional[Dict]:
    try:
        from acier.profiles import catalogue as CAT
        return CAT.par_nom().get(nom)
    except (ImportError, KeyError):
        return None


def scene(cas: Dict, res: Dict, options: Optional[Dict] = None) -> Dict:
    """La scène d'un cas (voir l'en-tête). ``options`` : {"deux_plats": mode ou None} et ce que la vue Efforts règle
    (``piece`` : « ame » ou « plat », ``observateur`` : « +z » ou « -z »), rendus tels quels pour les peintres."""
    p = cas.get("params") or {}
    pr = p.get("prereglage") or {}
    sorte = sorte_du_cas(cas)
    sc: Dict = {"sorte": sorte, "config": cas.get("config"), "prereglage": pr.get("nom"), "dims": dict(pr.get("dims") or {}),
                "noms_axes": list(res.get("noms_axes") or ["x", "y", "z"]), "statut": res.get("statut"),
                "options": dict(options or {}), "pieces": [], "bords": [], "cordons": [], "angles": [], "cotes": [],
                "charge": None, "G": None, "critiques": [], "stations": [], "ligne_charge": res.get("ligne_charge"), "bras": None,
                "moment_G": None, "hors_plan": res.get("hors_plan"), "doublons": [], "encarts": {}, "echelle_q": res.get("echelle_q"),
                "longueur_q": None, "etendue": None}
    rows = [r for r in (res.get("cordons") or res.get("cordons_saisis") or []) if not r.get("ligne_bande") or r.get("ligne_bande") == "face"]
    taux_el = {d["index"]: d for d in (res.get("elements") or [])}
    # les bords et les cordons (cordons libres : un par élément saisi)
    if cas.get("config") == "C8":
        saisis = LB.elements_c8(p)
        for b in TP.bords(p, rows):
            el = taux_el.get(b["index"], {})
            sd = LB.soudure_de(saisis[b["index"]])
            eff = [b["geo"]] if el.get("ensemble") or sd in LB.ENTIERES else [geo_cordon(r) for r in rows if r.get("element") == b["index"]]
            nom_aff = NOMS_BORDS.get(b["id"], b["nom"]) if sorte == "plat" else b["nom"]
            sc["bords"].append({"id": b["id"], "index": b["index"], "nom": nom_aff, "geo": b.get("arete") or b["geo"], "soude": b["soude"], "cote": b["cote"],
                                "a": b["a"], "passe": b["passe"], "arete": b.get("arete"), "debut": b.get("debut"), "depose": b["geo"]})
            if b["soude"]:
                sc["cordons"].append({"id": b["id"], "index": b["index"], "nom": nom_aff, "geo": b["geo"], "cote": b["cote"], "a": b["a"],
                                      "emprise": emprise(sd, b["a"], b["geo"]["type"] == "arc"),
                                      "efficaces": eff, "l_depose": b["l_depose"], "l_eff": el.get("l_eff"), "taux": el.get("taux"),
                                      "q_max": el.get("q_max"), "F_integre": el.get("F_integre"), "M_G_integre": el.get("M_G_integre"),
                                      "arc": b["geo"]["type"] == "arc", "passe": b["passe"],
                                      "corde": el.get("corde"), "balayage": el.get("balayage")})
        sc["angles"] = [dict(a, nom="-".join(NOMS_BORDS.get(x, x) for x in a["id"].split("-"))) for a in (res.get("angles") or [])]
    else:
        # un gabarit : ses cordons de calcul (efficaces), dessinés à leur place dans le plan de joint
        for i, r in enumerate(x for x in rows if not _poids(x)):
            g, a = geo_cordon(r), float(gorge_soudure(r) or 0.0)
            sd = "partielle" if r.get("bande") else ("bout" if r.get("pleine") or r.get("bout_a_bout") else "angle")
            sc["cordons"].append({"id": f"c{i}", "index": i, "nom": r.get("chaine") or r["nom"], "geo": geo_depose(r), "cote": int(round(_cote_de(r))),
                                  "a": a, "emprise": emprise(sd, a), "efficaces": [g], "l_depose": r.get("l"), "l_eff": r.get("l_eff"),
                                  "taux": r.get("taux"), "q_max": r.get("q_max"), "F_integre": r.get("F_integre"),
                                  "M_G_integre": r.get("M_G_integre"), "arc": g["type"] == "arc", "passe": r.get("passe") or ""})
    # les pièces
    if sorte == "plat":
        els = [b["geo"] for b in sc["bords"]]
        poly = [tuple(g["p1"]) for g in els if g["type"] == "segment"]
        deux = (p.get("deux_plats") or {}).get("mode")
        sc["pieces"].append({"cle": "support", "sorte": "fond", "nom": "âme"})
        sc["pieces"].append({"cle": "plat", "sorte": "polygone", "points": poly, "nom": "plat ×2" if deux else "plat"})
        sc["cotes"] = _cotes_plat(sc, p)
    elif sorte in ("tube", "profil"):
        rec = _profil_catalogue(str((pr.get("dims") or {}).get("profil", "")))
        rep = (res.get("pieces") or {}).get("repere") or {}
        pose = rep.get("pose", "debout")
        if rec and rec.get("d"):
            r_ext, t = rec["d"] / 2.0, float(rec.get("t") or 0.0)
            dm = max(r_ext + 55.0, r_ext * 1.45)
            sc["pieces"].append({"cle": "support", "sorte": "carre", "boite": [-dm, -dm, dm, dm], "nom": "paroi" if pose == "paroi" else "platine"})
            sc["pieces"].append({"cle": "tube", "sorte": "anneau", "c": [0.0, 0.0], "r_ext": r_ext, "r_int": r_ext - t, "nom": rec["nom"]})
        else:
            pts = []
            for b in sc["bords"]:
                pts += echantillons(b["geo"])[:-1]
            if pts:
                bx = boite(pts)
                dm = max(abs(v) for v in bx) + 55.0
                sc["pieces"].append({"cle": "support", "sorte": "carre", "boite": [-dm, -dm, dm, dm], "nom": "paroi" if pose == "paroi" else "platine"})
                sc["pieces"].append({"cle": "profil", "sorte": "polygone", "points": pts, "nom": rec["nom"] if rec else ""})
        sc["encarts"]["elevation"] = {"pose": pose, "libelle": rep.get("libelle_pose") or "debout sur platine",
                                      "z": float(p.get("zR", 0.0) or 0.0), "F": list(rep.get("F_global") or [0.0, 0.0, 0.0]),
                                      "en_G": (p.get("efforts_en") or "R") == "G", "profil": rec["nom"] if rec else ""}
    # la charge
    sc["charge"] = _charge(cas, res, sorte)
    pro = res.get("proprietes")
    if pro and res.get("statut") not in (None, "impossible"):
        sc["G"] = [float(pro["xG"]), float(pro["yG"])]
    t = res.get("torseur")
    if t:
        sc["moment_G"] = list(t["M_G"])
        lc = res.get("ligne_charge")
        if lc and not t.get("en_G") and sc["G"] is not None and abs(lc.get("bras") or 0.0) > 0.5:
            sc["bras"] = {"pied": list(lc["pied"]), "G": list(sc["G"]), "valeur": abs(float(lc["bras"])), "signe": 1 if lc["bras"] > 0 else -1}
    # les points critiques et les stations (celles du moteur : aucune flèche inventée) ; une charge PAS ENCORE POSÉE
    # (``options["charge_absente"]`` : « charge ? », distincte d'une charge nulle) n'en a aucun — tous les points seraient
    # ex æquo à 0 %, ce qui ne dit rien
    absente = bool((options or {}).get("charge_absente"))
    if absente:
        sc["bras"], sc["moment_G"] = None, None
    geos = {r["nom"]: geo_cordon(r) for r in rows}
    for i, c in enumerate([] if absente else (res.get("critiques") or [])):
        g = geos.get(c["cordon"])
        sc["critiques"].append({"i": i, "id": c.get("id"), "point": list(c["point"]), "nom": c.get("nom", ""), "cordon": c["cordon"], "s": c.get("s"),
                                "bout_libre": bool(c.get("bout_libre")), "geo": g, "cote": _cote_de(next((r for r in rows if r["nom"] == c["cordon"]), {})),
                                "a": float(next((r.get("a") for r in rows if r["nom"] == c["cordon"]), 0.0) or 0.0),
                                "taux": (c.get("taux") or {}).get("choisie"), "q_n": c.get("q_n"), "q": c.get("q"),
                                "q_direct": c.get("q_direct"), "q_moment": c.get("q_moment")})
    for k, s in enumerate([] if absente else (res.get("stations") or [])):
        sc["stations"].append({"k": k, "cordon": s["cordon"], "chaine": s.get("chaine"), "point": list(s["point"]), "q": list(s["q"]),
                               "q_direct": list(s["q_direct"]), "q_moment": list(s["q_moment"]), "q_n": s["q_n"], "s": s.get("s")})
    # les doublons (verdict interrompu) : la portion commune
    for i, d in enumerate(res.get("doublons") or []):
        if d.get("nature") == "admis":
            continue
        portions = []
        for po in d.get("portions") or []:
            if po.get("arc"):
                a = po["arc"]
                portions.append({"type": "arc", "c": [a["xc"], a["yc"]], "r": a["r"], "ang1": a["ang1"], "balayage": a["balayage"]})
            else:
                portions.append({"type": "segment", "p1": list(po["debut"]), "p2": list(po["fin"])})
        sc["doublons"].append({"i": i, "nature": d.get("nature"), "portions": portions, "longueur": float(d.get("longueur") or 0.0),
                               "noms": list(d.get("noms") or [])})
    sc["morceaux"] = _morceaux(sc, res)
    dp = res.get("deux_plats")
    if dp or (p.get("deux_plats") or {}).get("mode"):
        sc["encarts"]["coupe"] = {"mode": (dp or {}).get("mode") or (p.get("deux_plats") or {}).get("mode"), "refus": (dp or {}).get("refus"),
                                  "refus_court": _refus_court((dp or {}).get("refus"))}
    # l'étendue et l'échelle des flux
    sc["etendue"] = _etendue(sc)
    e = sc["etendue"]
    if sc["echelle_q"] and e:
        sc["longueur_q"] = FRACTION_Q * max(e[2] - e[0], e[3] - e[1], 1.0) / float(sc["echelle_q"])
    return sc


def _morceaux(sc: Dict, res: Dict) -> List[Dict]:
    """Les MORCEAUX non contigus d'une passe (un élément décoché, un trou : chacun soudé d'un trait, raccourci à ses deux bouts,
    §4.5.1 — le moteur le dit dans ses messages, ``libres.c8``) : chaque morceau nommé sur le dessin, « passe haut · 1/2 »,
    près de son premier cordon. Les passes sont celles du moteur (``res["passes"]`` : une par morceau, même étiquette)."""
    par_id: Dict[str, List[Dict]] = {}
    for pa in res.get("passes") or []:
        par_id.setdefault(str(pa.get("id")), []).append(pa)
    out = []
    for ident, morceaux in par_id.items():
        if len(morceaux) < 2:
            continue
        for k, pa in enumerate(morceaux, 1):
            el = (pa.get("elements") or [None])[0]
            c = next((x for x in sc["cordons"] if x.get("index") == el), None)
            if c is None:
                continue
            out.append({"passe": ident, "k": k, "n": len(morceaux), "texte": f"passe {ident} · {k}/{len(morceaux)}", "geo": c["geo"],
                        "cote": c["cote"], "a": c["a"]})
    return out


def _cote_de(row: Dict) -> int:
    """Le côté de la pièce d'un cordon de calcul : la normale ``u_A`` (vers la pièce A, le support) comparée à la gauche
    du parcours — la pièce RAPPORTÉE est de l'autre côté."""
    try:
        p1, p2, uA = row["p1"], row["p2"], row["u_A"]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        g = (-dy, dx)
        return -1 if g[0] * uA[0] + g[1] * uA[1] > 0 else 1
    except (KeyError, TypeError, IndexError):
        return 1


def _refus_court(texte: Optional[str]) -> Optional[str]:
    """« N = +5 kN » d'un refus du partage (« Partage ½ refusé : N = +5 kN sort du plan… ») : ce que l'encart écrit."""
    if not texte:
        return None
    t = texte.split(":", 1)[-1]
    return t.split(" sort du plan")[0].split(" —")[0].strip()


def _cotes_plat(sc: Dict, p: Dict) -> List[Dict]:
    """Les cotes SAISIES d'un plat (la clé du champ, ``dims`` ou ``position``) : les longueurs, la hauteur, la distance de R."""
    d, nom = sc["dims"], sc["prereglage"]
    par_id = {b["id"]: b for b in sc["bords"]}
    out = []

    def bord(i):
        b = par_id.get(i)
        return (tuple(b["geo"]["p1"]), tuple(b["geo"]["p2"])) if b else None
    if nom in ("c_gauche", "c_droit"):
        h, b_ = bord("haut"), bord("bas")
        ferme = "droite" if nom == "c_gauche" else "gauche"
        v = bord(ferme)
        if h:
            out.append({"cle": "l_haut", "mot": "dims", "p1": min(h), "p2": max(h), "normale": (0.0, 1.0), "bord": "haut", "valeur": float(d.get("l_haut", 0))})
        if v:
            q1, q2 = sorted(v, key=lambda q: q[1])
            out.append({"cle": "h", "mot": "dims", "p1": q1, "p2": q2, "normale": (1.0, 0.0) if ferme == "droite" else (-1.0, 0.0), "bord": ferme,
                        "valeur": float(d.get("h", 0))})
        if b_:
            out.append({"cle": "l_bas", "mot": "dims", "p1": min(b_), "p2": max(b_), "normale": (0.0, -1.0), "bord": "bas", "valeur": float(d.get("l_bas", 0))})
    else:
        h, r = bord("haut"), bord("droite")
        if h:
            out.append({"cle": "b", "mot": "dims", "p1": min(h), "p2": max(h), "normale": (0.0, 1.0), "bord": "haut", "valeur": float(d.get("b", 0))})
        if r:
            q1, q2 = sorted(r, key=lambda q: q[1])
            out.append({"cle": "h", "mot": "dims", "p1": q1, "p2": q2, "normale": (1.0, 0.0), "bord": "droite", "valeur": float(d.get("h", 0))})
    if d.get("e") is not None and (p.get("efforts_en") or "R") != "G":
        poly = [tuple(b["geo"]["p1"]) for b in sc["bords"]]
        if poly:
            xs = [q[0] for q in poly]
            xe = min(xs) if min(xs) >= 0 else max(xs)
            yb = min(q[1] for q in poly)
            out.append({"cle": "e", "mot": "position", "p1": (min(0.0, xe), yb), "p2": (max(0.0, xe), yb), "normale": (0.0, -1.0), "bord": "bas",
                        "valeur": float(d.get("e", 0)), "depuis_r": True})
    return out


def _charge(cas: Dict, res: Dict, sorte: str) -> Dict:
    """La charge telle qu'elle est SAISIE (signée) et son point R dans le plan de joint ; ``vide`` : la charge n'est pas
    encore posée (l'état de la saisie ``ecran.charge_absente``) ; ``en_G`` : le torseur est saisi réduit en G."""
    p, e = cas.get("params") or {}, cas.get("efforts") or {}
    ecran = cas.get("ecran") or {}
    en_G = (p.get("efforts_en") or "R") == "G"
    t = res.get("torseur") or {}
    R = [float(p.get("xR", 0.0) or 0.0), float(p.get("yR", 0.0) or 0.0)]
    if en_G and t.get("G"):
        R = [float(t["G"][0]), float(t["G"][1])]
    out = {"R": R, "z": float(p.get("zR", 0.0) or 0.0), "vide": bool(ecran.get("charge_absente")), "en_G": en_G, "composantes": []}
    dp = res.get("deux_plats") or {}
    out["total"] = (p.get("deux_plats") or {}).get("mode") == "symetrie"
    if dp.get("mode") == "par_plat" and dp.get("gouverne"):
        # (07/12/2026) deux plats, efforts de chaque plat : le dessin montre UN plat, celui qui gouverne — sa charge, nommée
        # (avant : la charge totale du cas, « Vy −65 kN · N +5 kN », sur le plat qui porte −32,5 et dont le taux est dit)
        pl = next((x for x in dp.get("par_plat") or [] if x.get("nom") == dp["gouverne"]), None)
        if pl and isinstance(pl.get("efforts"), dict):
            e = pl["efforts"]
            out["plat"] = str(pl["nom"])
    if cas.get("config") == "C8" and (p.get("repere") or "") == "chantier":
        for k, n, u in (("FX", "Fx", "kN"), ("FY", "Fy", "kN"), ("FZ", "Fz", "kN"), ("MX", "Mx", "kN·m"), ("MY", "My", "kN·m"), ("MZ", "Mz", "kN·m")):
            v = float(e.get(k, 0.0) or 0.0)
            if v:
                out["composantes"].append({"cle": k, "nom": n, "valeur": v, "unite": u})
        F = t.get("F") or [0.0, 0.0, 0.0]
        out["plan"] = [float(F[0]), float(F[1])]
        out["hors"] = float(F[2])            # (la force le long de n : ⊙ vers l'observateur, ⊗ s'en éloignant)
    elif cas.get("config") == "C8":
        for k, n, u in (("Vy", "Vy", "kN"), ("Vx", "Vx", "kN"), ("N", "N", "kN"), ("Mz", "Mz", "kN·m"), ("Mx", "Mx", "kN·m"), ("My", "My", "kN·m")):
            v = float(e.get(k, 0.0) or 0.0)
            if v:
                out["composantes"].append({"cle": k, "nom": n, "valeur": v, "unite": u})
        out["plan"] = [float(e.get("Vx", 0.0) or 0.0) * 1e3, float(e.get("Vy", 0.0) or 0.0) * 1e3]
    else:
        # un gabarit (C1 … C7) : ses efforts saisis, sous leurs noms (« V +60 kN ») ; la force dans le plan du joint en flèche,
        # sa composante normale en ⊙/⊗ (07/12/2026 : avant, aucune composante — le dessin écrivait « aucune charge » sous
        # une console chargée de 60 kN)
        F = t.get("F") or [0.0, 0.0, 0.0]
        out["plan"] = [float(F[0]), float(F[1])]
        out["hors"] = float(F[2])
        for cle, lib, unite, _aide in CF.EFFORTS.get(cas.get("config"), ()):
            v = float(e.get(cle, 0.0) or 0.0)
            if v:
                out["composantes"].append({"cle": cle, "nom": lib.split(" (")[0], "valeur": v, "unite": unite})
        tr = res.get("efforts")
        if tr is not None:
            R = [float(tr.reference[0]), float(tr.reference[1])]
            out["R"] = R
    return out


def _etendue(sc: Dict) -> Optional[List[float]]:
    b = None
    for pc in sc["pieces"]:
        if pc["sorte"] == "polygone" and pc.get("points"):
            b = _union(b, boite(pc["points"]))
        elif pc["sorte"] == "anneau":
            r = pc["r_ext"]
            b = _union(b, [pc["c"][0] - r, pc["c"][1] - r, pc["c"][0] + r, pc["c"][1] + r])
        elif pc["sorte"] == "carre" and sc["sorte"] != "tube":
            pass
    for c in sc["cordons"]:
        b = _union(b, boite(echantillons(c["geo"])))
    for bo in sc["bords"]:
        b = _union(b, boite(echantillons(bo["geo"])))
    if sc["charge"] and sc["sorte"] in ("plat", "libre", "gabarit"):
        R = sc["charge"]["R"]
        b = _union(b, [R[0], R[1], R[0], R[1]])
    if sc["G"]:
        b = _union(b, [sc["G"][0], sc["G"][1], sc["G"][0], sc["G"][1]])
    for d in sc["doublons"]:
        for po in d["portions"]:
            b = _union(b, boite(echantillons(po)))
    return b


# ------------------------------------------------------------------ les étiquettes, placées sans chevauchement
class Placeur:
    """Un registre des places prises (boîtes centrées, mm) : une étiquette essaie ses places dans l'ordre et prend la
    première libre ; les cordons sont des obstacles (une étiquette ne les recouvre pas).

    (Lot DH, K1.3) ``fixes`` — la vue « note » seulement : ce que le peintre de la note pose à une place FIXE (le repère,
    les noms des pièces, les ⊙/⊗ du flux), [((x0, y0, x1, y1) mm, taille mm, texte)], un symbole sans texte ayant la
    taille 0. Une étiquette s'en tient à l'ÉCART LISIBLE de la règle de place libre (``rdm.placement.gene``, telle
    quelle ; ``pt`` : la taille imprimée d'un mm du dessin). Entre elles, les étiquettes de la scène gardent leur règle :
    leurs boîtes comptent leur fond (6 de chaque côté), plus large que cet écart."""

    def __init__(self, k: float, obstacles: Sequence[Tuple[float, float, float, float]] = (), fixes: Sequence = (),
                 pt: float = 1.0):
        self.k = k
        self.prises: List[Dict] = []
        self.obstacles = list(obstacles)
        # (y vers le haut ici, vers le bas dans la règle : la boîte se retourne, ses écarts ne changent pas)
        self.fixes = [(PL.Boite(x0, -y1, x1, -y0), float(taille), texte) for (x0, y0, x1, y1), taille, texte in fixes]
        self.pt = float(pt)
        self.ecran = False                                    # (l'écran, pas le croquis de la note : ses places en plus)

    def libre(self, x: float, y: float, w: float, h: float, marge: float = 0.0, taille: float = 0.0) -> bool:
        """La boîte (x, y centre ; w × h) ne recouvre ni une place prise ni un obstacle, et — vue « note » — se tient à
        l'écart lisible de chaque place fixe (``taille`` : le corps de son texte, mm)."""
        for q in self.prises:
            if abs(q["x"] - x) < (q["w"] + w) / 2 + marge and abs(q["y"] - y) < (q["h"] + h) / 2 + marge:
                return False
        for (x1, y1, x2, y2) in self.obstacles:
            if x + w / 2 > x1 and x - w / 2 < x2 and y + h / 2 > y1 and y - h / 2 < y2:
                return False
        if self.fixes:
            b = PL.Boite(x - w / 2, -(y + h / 2), x + w / 2, -(y - h / 2))
            if any(PL.gene(b, taille, f, tf, self.pt) for f, tf, _t in self.fixes):
                return False
        return True

    def retenir(self, d: Dict) -> Dict:
        self.prises.append(d)
        return d

    def poser(self, cle: str, sorte: str, texte: str, essais: Sequence[Tuple[float, float]], dans=None, force: bool = True, **extra) -> Optional[Dict]:
        """``force`` faux (07/12/2026) : sans place libre, rien n'est posé (None) — pour une étiquette secondaire, qui se tait
        plutôt que de couvrir une autre. ``lignes`` (l'écran) : le texte écrit sur ces lignes, l'une sous l'autre."""
        corps = CORPS.get(sorte, 12.0)
        lignes = extra.get("lignes") or [texte]
        w, h = max(largeur_texte(t, corps) for t in lignes) * self.k, (hauteur_texte(corps) + INTERLIGNE * corps * (len(lignes) - 1)) * self.k
        taille = corps * self.k
        choix = None
        for (x, y) in essais:
            if dans:
                x, y = dans(x, y, w, h)
            if self.libre(x, y, w, h, taille=taille):
                choix = (x, y)
                break
        if choix is None:
            # aucune place libre parmi les essais : la première, poussée vers l'extérieur jusqu'à une place libre
            x0, y0 = essais[0] if essais else (0.0, 0.0)
            if dans:
                x0, y0 = dans(x0, y0, w, h)
            choix = (x0, y0)
            libre = False
            for n in range(1, 40):
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    x, y = x0 + dx * n * h * 0.6, y0 + dy * n * h * 0.6
                    if dans:
                        x, y = dans(x, y, w, h)
                    if self.libre(x, y, w, h, taille=taille):
                        choix = (x, y)
                        libre = True
                        break
                else:
                    continue
                break
            if not libre and not force:
                return None
            if not libre and self.ecran:
                # (l'écran ; lot DH, étape 5) à défaut, sur une flèche ou un cordon plutôt que sur une autre étiquette
                garde, self.obstacles = self.obstacles, []
                places = [(x0 + i * w * 0.25, y0 + j * h * 0.6) for i in range(-8, 9) for j in range(-24, 25)]
                places = sorted((dans(x, y, w, h) if dans else (x, y) for x, y in places), key=lambda q: math.hypot(q[0] - x0, q[1] - y0))
                trouve = next((q for q in places if self.libre(q[0], q[1], w, h, taille=taille)), None)
                self.obstacles = garde
                if trouve:
                    choix, libre = trouve, True
            if not libre:
                POSES_FORCEES.append((cle, sorte))     # (posée sans place libre : le compte des tests)
        return self.retenir(dict({"cle": cle, "sorte": sorte, "texte": texte, "x": choix[0], "y": choix[1], "w": w, "h": h, "corps": corps}, **extra))


# (lot DH, étape 4, P8 — reliquat 32) les étiquettes posées SANS place libre (le repli ``force`` du placeur) :
# (clé, sorte), dans l'ordre — tests/test_soudures_scene.py les compte (G et le bras : 0)
POSES_FORCEES: List[Tuple[str, str]] = []


def obstacles_cordons(sc: Dict, k: float) -> List[Tuple[float, float, float, float]]:
    """Les boîtes des bandes des cordons (par morceaux courts : un arc n'est pas sa boîte entière) — ce qu'une étiquette ne
    recouvre pas."""
    out = []
    for c in sc["cordons"]:
        pts = bande_cordon(c, c["geo"], 5.0 * k)
        n = len(pts) // 2
        dedans, dehors = pts[:n], pts[n:][::-1]
        for i in range(n - 1):
            q = [dedans[i], dedans[i + 1], dehors[i], dehors[i + 1]]
            x1, y1, x2, y2 = boite(q)
            # (une bande de segment : découpée en tranches pour qu'une étiquette puisse se poser contre elle)
            if c["geo"]["type"] == "segment":
                L = math.hypot(x2 - x1, y2 - y1)
                m = max(1, int(L / (20.0 * k)))
                for j in range(m):
                    a0, a1 = j / m, (j + 1) / m
                    qa = [(dedans[i][0] + (dedans[i + 1][0] - dedans[i][0]) * f, dedans[i][1] + (dedans[i + 1][1] - dedans[i][1]) * f) for f in (a0, a1)]
                    qb = [(dehors[i][0] + (dehors[i + 1][0] - dehors[i][0]) * f, dehors[i][1] + (dehors[i + 1][1] - dehors[i][1]) * f) for f in (a0, a1)]
                    out.append(tuple(boite(qa + qb)))
            else:
                out.append((x1, y1, x2, y2))
    return out


def obstacles_flux(sc: Dict, k: float, sens: float = 1.0) -> List[Tuple[float, float, float, float]]:
    """Les flèches de flux q (le croquis de la note les dessine avec l'assemblage) : des boîtes le long de chaque flèche, par
    morceaux courts — une étiquette ne les couvre pas. ``sens`` : −1 quand l'écran montre le flux sur l'autre pièce."""
    out = []
    lq = (sc.get("longueur_q") or 0.0) * sens
    for st in sc["stations"]:
        P, q = st["point"], st["q"]
        x2, y2 = P[0] + q[0] * lq, P[1] + q[1] * lq
        L = math.hypot(x2 - P[0], y2 - P[1])
        n = max(1, int(L / (8.0 * k)))
        for j in range(n):
            a0, a1 = j / n, (j + 1) / n
            xa, ya = P[0] + (x2 - P[0]) * a0, P[1] + (y2 - P[1]) * a0
            xb, yb = P[0] + (x2 - P[0]) * a1, P[1] + (y2 - P[1]) * a1
            out.append((min(xa, xb) - 2 * k, min(ya, yb) - 2 * k, max(xa, xb) + 2 * k, max(ya, yb) + 2 * k))
    return out


def obstacles_charge(sc: Dict, k: float) -> List[Tuple[float, float, float, float]]:
    """Les flèches V_y et V_x de la charge d'une pièce plane, au point R (le peintre les trace de ``LONGUEUR_CHARGE`` px) : des
    boîtes minces — l'étiquette d'une composante se pose contre elles, aucune ne se pose dessus (l'écran ; lot DH, étape 5, reliquat
    66 (d) : au téléphone, la flèche de V_y traversait « Mz +11,885 kN·m »)."""
    ch = sc.get("charge") or {}
    if ch.get("vide") or not ch.get("R"):
        return []
    R, lg, e, out = ch["R"], LONGUEUR_CHARGE * k, 3.0 * k, []
    for c in ch.get("composantes") or ():
        s_ = 1.0 if c["valeur"] > 0 else -1.0
        if c["cle"] == "Vy":
            out.append((R[0] - e, min(R[1], R[1] + s_ * lg), R[0] + e, max(R[1], R[1] + s_ * lg)))
        elif c["cle"] == "Vx":
            out.append((min(R[0], R[0] + s_ * lg), R[1] - e, max(R[0], R[0] + s_ * lg), R[1] + e))
    return out


def texte_taux(v: Optional[float]) -> str:
    return taux_texte(v) if v is not None else "—"


def etiquettes(sc: Dict, vue: str, k: float, cadre: Optional[Sequence[float]] = None, textes: Optional[Dict] = None,
               reserve_haut: float = 0.0, reserve_bas: float = 0.0, fixes: Sequence = (), pt: float = 1.0,
               reserves: Sequence[Tuple[float, float, float, float]] = ()) -> List[Dict]:
    """Les étiquettes de la vue ``vue`` (« assemblage », « efforts » ou « note », le croquis de la note PDF), placées pour ``k`` mm par pixel : chacune
    {"cle", "sorte", "texte", "x", "y" (centre, mm), "w", "h" (mm), "corps"} et ce qui la relie à son objet. ``cadre`` :
    [x1, y1, x2, y2] du dessin (mm) — une étiquette n'en sort pas (moins ``reserve_haut`` et ``reserve_bas`` px, les
    réglages et la légende posés sur le dessin). ``textes`` : les textes que l'écran compose (charge, G, bras, moment en
    G), sinon ceux d'ici. ``fixes`` et ``pt`` (la vue « note », lot DH, K1.3) : ce que le croquis pose à une place fixe
    et la taille imprimée d'un mm (``Placeur``) — inscrits AVANT toute étiquette. ``reserves`` (l'écran ; lot DH, étape 5) : ce
    que l'écran pose ou trace sur le dessin, [(x1, y1, x2, y2) mm] — l'encart de l'élévation, la flèche d'un flux —, qu'une
    étiquette évite comme un cordon."""
    textes = textes or {}
    note = vue == "note"
    P = Placeur(k, obstacles_cordons(sc, k) + (obstacles_flux(sc, k) if note else []) + list(reserves), fixes if note else (), pt)
    P.ecran = not note

    def dans(x, y, w, h):
        if not cadre:
            return x, y
        x1, y1, x2, y2 = cadre
        y2 = y2 - reserve_haut * k
        y1 = y1 + reserve_bas * k
        return min(max(x, x1 + w / 2 + 2 * k), x2 - w / 2 - 2 * k), min(max(y, y1 + h / 2 + 2 * k), y2 - h / 2 - 2 * k)
    eff = vue == "efforts"
    # (07/12/2026) « note » : le croquis de la note PDF — l'assemblage (cotes saisies, doublons, profilé ; pas de pastille,
    # qui est un geste de l'écran) ET les efforts (G, bras, moment en G), sur un seul dessin ; un point critique y porte son taux
    # 1 · ce qui est FIXE d'abord (retenu : les autres l'évitent) — G, la charge, les noms des pièces
    G = sc["G"]
    if G is not None:
        P.retenir({"cle": "g:marque", "sorte": "marque", "texte": "", "x": G[0], "y": G[1], "w": 30 * k, "h": 30 * k, "corps": 0})
        if not (eff or note):
            # (07/12/2026, harnais) le nom « G » que le peintre écrit contre la marque : une pastille ne s'y pose pas (la
            # verticale seule : « a 10 » couvrait « G », tablette portrait)
            P.retenir(place_nom_g(sc, k))
    # (07/12/2026, harnais) le repère dessiné (x →, y ↑, z ⊙) : au point de charge pour une pièce plane, au coin du dessin
    # sinon (le peintre, ``_axes``) — les étiquettes l'évitent (« + » couvrait « x » en 390 × 500)
    if not eff and not note:
        if sc["sorte"] in ("plat", "libre"):
            o = (0.0, 0.0)
        elif cadre:
            o = (cadre[0] + 40 * k, cadre[1] + 46 * k)
        else:
            o = None
        if o is not None:
            # (la boîte couvre les flèches de 30 px, « x » à leur bout, « y » au-dessus, « z ⊙ » à droite sous l'origine)
            P.retenir({"cle": "axes:marque", "sorte": "marque", "texte": "", "x": o[0] + 30 * k, "y": o[1] + 10 * k, "w": 76 * k, "h": 84 * k, "corps": 0})
    ch = sc["charge"]
    out: List[Dict] = []
    if ch and sc["sorte"] in ("plat", "libre", "gabarit"):
        R = ch["R"]
        P.retenir({"cle": "r:marque", "sorte": "marque", "texte": "", "x": R[0], "y": R[1], "w": 32 * k, "h": 32 * k, "corps": 0})
        # (07/12/2026) les textes de la charge (Vy, Vx, N, Mz, « R ») : posés AVANT les autres, à leur place près de la
        # flèche — les points critiques, les cotes et les pastilles les évitent. Avant, dessinés à part, « Vy −32,5 kN
        # (plat avant) » passait sur l'étiquette « 23,6 % » au téléphone (deux plats, par plat)
        if P.ecran:
            P.obstacles += obstacles_charge(sc, k)
        out += _etiquettes_charge(P, sc, k, dans)
    # 2 · les points critiques (les plus importants : leur place d'abord). (07/12/2026, harnais) Dans la vue Efforts, les ex
    # æquo se placent APRÈS G, le bras et le moment en G, et seulement là où la place est libre : sur une petite toile
    # (390 × 330, la verticale seule), le repli posait Mz,G sur le taux d'un bout — le point ex æquo reste marqué ◉, et son
    # taux est celui du premier
    differes = []
    for c in sc["critiques"]:
        txt = textes.get(f"critique:{c['i']}") or (f"{nombre(c['q_n'], 0)} N/mm · {texte_taux(c['taux'])}" if eff else texte_taux(c["taux"]))
        essais = _essais_critique(c, txt, k, sc)
        if eff and c["i"] > 0:
            differes.append((c, txt, essais))
            continue
        # (lot DH, K1.3) dans la vue « note », un ex æquo ne se pose que sur une place LIBRE, comme dans la vue Efforts : sans
        # place (le repère, un nom de pièce, un cordon), il se tait — son point reste marqué ◉, son taux est celui du premier
        lab = P.poser(f"critique:{c['i']}", "critique", txt, essais, dans, force=not (note and c["i"] > 0), point=c["point"])
        # (deux ex æquo à la même place : le second ne s'écrit pas, son point reste marqué)
        if lab:
            out.append(lab)
    # 3 · l'assemblage : la charge d'un montant (sa flèche au centre, vue de dessus), les cotes saisies, les pastilles des
    # bords, le profilé ; les doublons
    if not eff and sc["sorte"] in ("tube", "profil") and ch and not ch["vide"]:
        lab = _etiquette_charge_tube(P, sc, k, dans)
        if lab:
            out.append(lab)
    if not eff:
        pastilles = [] if note else _pastilles(sc, k, P)
        out += pastilles
        if not note:
            # (07/12/2026, relecture) le nom du plat est PLACÉ (après les pastilles, qui sont contre leur bord) : peint à part en
            # haut au milieu, « plat » passait sous la pastille « a 10 » du bord haut (aux trois formats)
            pl = next((pc for pc in sc["pieces"] if pc["cle"] == "plat" and pc.get("points")), None)
            if pl:
                bx = boite(pl["points"])
                essais = [(bx[0] + fx * (bx[2] - bx[0]), bx[1] + fy * (bx[3] - bx[1])) for fy in (0.5, 0.3, 0.7) for fx in (0.5, 0.3, 0.7, 0.15, 0.85)]
                lab = P.poser("nom:plat", "nom", pl["nom"], essais, dans)
                if bx[0] <= lab["x"] <= bx[2] and bx[1] <= lab["y"] <= bx[3]:
                    out.append(lab)
                else:                                   # (aucune place dans le plat : le nom se tait, il ne déborde pas)
                    P.prises.remove(lab)
        dehors = {x["bord"] for x in pastilles if x.get("dehors")}
        for c in sc["cotes"]:
            txt = textes.get(f"cote:{c['cle']}") or _nb(c["valeur"])
            ext = _decalage_cote(sc, c, k, dehors)
            essais = []
            for plus in (0.0, 28.0, 56.0, 84.0):
                d = (ext + plus) * k
                essais.append(((c["p1"][0] + c["p2"][0]) / 2 + c["normale"][0] * d, (c["p1"][1] + c["p2"][1]) / 2 + c["normale"][1] * d))
            lab = P.poser(f"cote:{c['cle']}", "cote", txt, essais, dans, cote=c["cle"])
            lab["decalage"] = math.hypot(lab["x"] - (c["p1"][0] + c["p2"][0]) / 2, lab["y"] - (c["p1"][1] + c["p2"][1]) / 2)
            out.append(lab)
        for m in sc.get("morceaux") or []:
            g = m["geo"]
            mid = echantillons(g)[len(echantillons(g)) // 2] if g["type"] == "arc" else ((g["p1"][0] + g["p2"][0]) / 2, (g["p1"][1] + g["p2"][1]) / 2)
            u = exterieur(g, 0.5, m["cote"])
            wb = max(m["a"] * RACINE2 / k, 5.0)
            essais = [(mid[0] + u[0] * (wb + d_) * k, mid[1] + u[1] * (wb + d_) * k) for d_ in (16.0, 34.0, 52.0)]
            essais += [(mid[0] - u[0] * (16.0 + d_) * k, mid[1] - u[1] * (16.0 + d_) * k) for d_ in (0.0, 18.0)]
            out.append(P.poser(f"morceau:{m['passe']}:{m['k']}", "nom", m["texte"], essais, dans))
        for d in sc["doublons"]:
            po = d["portions"][0] if d["portions"] else None
            if po is None:
                continue
            m = echantillons(po)
            mx, my = sum(q[0] for q in m) / len(m), sum(q[1] for q in m) / len(m)
            txt = textes.get(f"doublon:{d['i']}") or f"doublon {_nb(round(d['longueur'], 1))} mm"
            essais = [(mx + dx * k, my + dy * k) for dx, dy in ((0, 30), (0, -30), (60, 0), (-60, 0), (0, 56), (0, -56))]
            out.append(P.poser(f"doublon:{d['i']}", "doublon", txt, essais, dans))
        tube = next((pc for pc in sc["pieces"] if pc["cle"] in ("tube", "profil")), None)
        if tube and tube.get("nom"):
            r = tube.get("r_ext") or (max(abs(v) for v in boite(tube["points"])) if tube.get("points") else 50.0)
            txt = textes.get("profil") or ecrite(tube["nom"])
            out.append(P.poser("profil", "profil", txt, [(0.0, -r - 36 * k), (0.0, r + 36 * k), (0.0, -r - 64 * k)], dans))
    if eff or note:
        # 4 · les efforts : l'étiquette de G, le bras, le moment en G
        # (lot DH, étape 4, P8 — reliquat 32) G et le bras, comme Mz,G et les faces : à une place LIBRE seulement
        # (``force=False``) — sans place, rien n'est posé sur le dessin et la légende du croquis de la note les nomme
        # (``croquis.legende`` : « g », « bras » ; leurs textes, ``texte_g``, ``texte_bras``), l'écran les dit dans sa
        # carte ; posés de force, ils couvraient un taux ou un cordon (16 poses dans 8 notes, 8 dans 4 au corpus figé)
        if G is not None:
            txt = texte_g(sc, textes)
            w = largeur_texte(txt, CORPS["g"])
            essais = [(G[0] - (w / 2 + 18) * k, G[1] - 22 * k), (G[0] + (w / 2 + 18) * k, G[1] - 22 * k), (G[0] - (w / 2 + 18) * k, G[1] + 22 * k),
                      (G[0] + (w / 2 + 18) * k, G[1] + 22 * k), (G[0], G[1] - 44 * k), (G[0], G[1] + 44 * k)]
            lab = P.poser("g", "g", txt, essais, dans, force=False)
            if lab:
                out.append(lab)
        b = sc["bras"]
        if b:
            Hh, Gp = b["pied"], b["G"]
            nn = (Gp[0] - Hh[0], Gp[1] - Hh[1])
            ln = math.hypot(*nn) or 1.0
            vv = (nn[1] / ln, -nn[0] / ln)
            mx, my = (Hh[0] + Gp[0]) / 2, (Hh[1] + Gp[1]) / 2
            txt = texte_bras(sc, textes)
            essais = [(mx + vv[0] * d * k, my + vv[1] * d * k) for d in (46, 76, 106, -46, -76, -106, 136)]
            lab = P.poser("bras", "bras", txt, essais, dans, force=False)
            if lab:                                     # (sans place : ni cote ni texte, la légende le nomme)
                lab["decalage"] = (lab["x"] - mx) * vv[0] + (lab["y"] - my) * vv[1]
                lab["vv"] = vv
                out.append(lab)
        MG = sc["moment_G"]
        if G is not None and MG and abs(MG[2]) > 1.0:
            txt = textes.get("mg") or f"M{sc['noms_axes'][2].lower()},G {_frs(MG[2] / 1e6, 3)} kN·m"
            lm = largeur_texte(txt, CORPS["mg"])
            # (07/12/2026) plus de places essayées — en diagonale, plus loin — avant le repli : en 390 × 330, la verticale seule
            # posait Mz,G sur le taux d'un bout de la verticale
            essais = [(G[0] + dx * k, G[1] + dy * k) for dx, dy in ((0, 50), (0, -50), (-(lm / 2 + 40), 0), (lm / 2 + 40, 0), (0, 76), (0, -76), (0, 102), (0, -102),
                                                                     (-(lm / 2 + 30), 40), (-(lm / 2 + 30), -40), (lm / 2 + 30, 40), (lm / 2 + 30, -40),
                                                                     (-(lm / 2 + 60), 0), (lm / 2 + 60, 0), (0, 128), (0, -128))]
            if b:                                       # (puis le long du bras, là où le dessin est vide : entre R et la pièce)
                for f_ in (0.35, 0.65, 0.2, 0.8):
                    for off in (36.0, -36.0, 62.0, -62.0):
                        essais.append((Gp[0] + (Hh[0] - Gp[0]) * f_ + vv[0] * off * k, Gp[1] + (Hh[1] - Gp[1]) * f_ + vv[1] * off * k))
            # (sans place libre — une toile de 390 × 330 —, Mz,G se tait sur le dessin plutôt que de couvrir le taux : la carte
            #  le dit, « G · Mz,G · bras »)
            lab = P.poser("mg", "mg", txt, essais, dans, force=False)
            if lab:
                out.append(lab)
    hp = sc.get("hors_plan") or {}
    if (eff or note) and hp.get("axe_neutre"):
        # (07/12/2026, harnais) le nom de l'axe neutre, PLACÉ près d'un bout de l'axe (peint à part, il passait sous le taux
        # d'un arc ou sous « G (0,00 ; 43,50) »). (Lot DH, K1.3) Dans la vue « note » aussi, mais à une place LIBRE
        # seulement : sans place, rien n'est posé et la légende du croquis le nomme (``croquis.legende``) — peint à part à
        # un bout de l'axe, il sortait du cadre (coupé, invisible) ou passait sous un taux
        a1, a2 = hp["axe_neutre"]
        ux, uy = a2[0] - a1[0], a2[1] - a1[1]
        ln = math.hypot(ux, uy) or 1.0
        ux, uy = ux / ln, uy / ln
        essais = []
        for bout, sgn in ((a2, -1.0), (a1, 1.0)):
            for d in (40.0, 70.0, 100.0):
                for off in (0.0, 14.0, -14.0) if note else (14.0, -14.0, 0.0):     # (à l'écran, à côté de l'axe : il ne barre pas son nom)
                    essais.append((bout[0] + sgn * ux * d * k - uy * off * k, bout[1] + sgn * uy * d * k + ux * off * k))
        lab = P.poser("axe:neutre", "face", "axe neutre", essais, dans, force=eff)
        if lab:
            out.append(lab)
    if eff and G is not None and hp.get("vers_traction") and hp.get("axe_neutre"):
        # (07/12/2026, relecture) les noms des faces d'une flexion hors plan sont PLACÉS comme les autres étiquettes : peints
        # à part, « face comprimée ⊗ » passait sous le point critique (« 161 N/mm · 15,6 % », le montant au PC)
        t = hp["vers_traction"]
        e = sc.get("etendue") or [-100.0, -100.0, 100.0, 100.0]
        R0 = max(e[2] - e[0], e[3] - e[1]) / 2 + 40 * k
        for sg_, cle, txt in ((1.0, "face:tendue", "face tendue ⊙"), (-1.0, "face:comprimee", "face comprimée ⊗")):
            essais = []
            for d in (0.0, 30.0, 60.0, 90.0):
                for rot in (0.0, 0.4, -0.4):
                    tx, ty = t[0] * math.cos(rot) - t[1] * math.sin(rot), t[0] * math.sin(rot) + t[1] * math.cos(rot)
                    essais.append((G[0] + sg_ * tx * (R0 + d * k), G[1] + sg_ * ty * (R0 + d * k)))
            differes.insert(0, ({"i": None, "cle": cle, "point": None}, txt, essais))     # (les faces avant les ex æquo)
    for c, txt, essais in sorted(differes, key=lambda x: x[0]["i"] is not None):
        # (les noms des faces, puis les ex æquo : seulement à une place LIBRE — sinon ils se taisent, les points ◉ et les
        #  symboles ⊙/⊗ restent ; jamais un texte sur un autre)
        if c["i"] is None:
            lab = P.poser(c["cle"], "face", txt, essais, dans, force=False)
        else:
            lab = P.poser(f"critique:{c['i']}", "critique", txt, essais, dans, force=False, point=c["point"])
        if lab:
            out.append(lab)
    return out


def _fleche_tube(sc: Dict, k: float) -> List[Tuple[float, float, float, float]]:
    """La flèche de la charge d'un montant, vue de dessus (60 px, centrée sur l'axe : le peintre, ``_charge_tube``), en boîtes
    courtes ; une force le long de l'axe : son symbole ⊙/⊗, au centre."""
    ch = sc.get("charge") or {}
    if sc["sorte"] not in ("tube", "profil") or ch.get("vide"):
        return []
    F = ch.get("plan") or [0.0, 0.0]
    nF = math.hypot(F[0], F[1])
    if nF < 1e-9:
        return [(-10 * k, -10 * k, 10 * k, 10 * k)] if abs(ch.get("hors") or 0.0) > 1e-9 else []
    d = (F[0] / nF, F[1] / nF)
    return [(d[0] * u * k - 5 * k, d[1] * u * k - 5 * k, d[0] * u * k + 5 * k, d[1] * u * k + 5 * k) for u in range(-int(DEMI_FLECHE), int(DEMI_FLECHE) + 1, 5)]


def place_nom_g(sc: Dict, k: float) -> Dict:
    """La place du nom « G » contre sa marque (vue « Assemblage ») : à gauche au-dessus, sinon dans un autre quart — jamais
    sous la flèche d'un montant, qui passe par G (lot DH, étape 5 : elle barrait la lettre)."""
    G = sc["G"]
    w, h = largeur_texte("G", 12.0) * k, hauteur_texte(12.0) * k
    fleche = _fleche_tube(sc, k)
    places = [(G[0] + sx * (13 * k + w / 2), G[1] + sy * 14 * k) for sx, sy in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    x, y = next(((x, y) for x, y in places
                 if not any(x + w / 2 > b[0] and x - w / 2 < b[2] and y + h / 2 > b[1] and y - h / 2 < b[3] for b in fleche)), places[0])
    return {"cle": "g:nom", "sorte": "marque", "texte": "", "x": x, "y": y, "w": w, "h": h, "corps": 0}


def texte_g(sc: Dict, textes: Optional[Dict] = None) -> str:
    """Le texte de G (« G (12,50 ; 43,50) ») : son étiquette sur le dessin, ou la légende du croquis quand elle n'a pas de
    place libre (reliquat 32) — une seule écriture."""
    G = sc["G"]
    return (textes or {}).get("g") or f"G ({_fr(G[0], 2)} ; {_fr(G[1], 2)})"


def texte_bras(sc: Dict, textes: Optional[Dict] = None) -> str:
    """Le texte du bras de levier (« bras 85,30 ») : son étiquette, ou la légende (reliquat 32)."""
    return (textes or {}).get("bras") or f"bras {_fr(sc['bras']['valeur'], 2)}"


def _nbs(v: float) -> str:
    """Un effort saisi, signé (« +1 », « −32,5 ») : l'écriture de la phrase."""
    t = _nb(v)
    return ("+" + t) if v > 0 and any(ch in "123456789" for ch in t) else t


def texte_charge_tube(sc: Dict) -> str:
    """Le texte de la charge d'un montant : ses forces saisies dans les axes du chantier (« Fx +1 kN »)."""
    return " · ".join(f"{c['nom']} {_nbs(c['valeur'])} {c['unite']}" for c in sc["charge"]["composantes"] if c["unite"] == "kN")


DEMI_FLECHE = 30.0                # px : la demi-flèche de la charge d'un montant, centrée sur l'axe (le peintre, ``_charge_tube``)
INTERLIGNE = 1.25                 # (corps) d'une ligne d'étiquette à la suivante
LONGUEUR_CHARGE = 62.0            # px : la flèche d'une charge dans le plan (le peintre la trace de cette longueur)


def textes_charge(sc: Dict) -> Dict[str, str]:
    """Les textes de la charge d'une pièce plane, signés (« Vy −32,5 kN (plat avant) », « Mz +5 kN·m ») : la scène les
    place, les peintres les écrivent. Deux plats : « (total) » sous la symétrie, le nom du plat qui gouverne par plat."""
    ch = sc["charge"]
    suffixe = " (total)" if ch.get("total") else (f" ({ch['plat']})" if ch.get("plat") else "")
    out = {}
    for c in ch["composantes"]:
        out[c["cle"]] = f"{c['nom']} {_nbs(c['valeur'])} {c['unite']}" + (suffixe if c["cle"] == "Vy" else "")
    return out


def _etiquettes_charge(P: "Placeur", sc: Dict, k: float, dans) -> List[Dict]:
    """Les étiquettes de la charge d'une pièce plane, chacune à sa place naturelle (à côté de sa flèche), sinon à une autre
    près d'elle : « charge:Vy », « charge:Vx », « charge:N », « charge:Mz », « charge:R » (le nom du point)."""
    ch = sc["charge"]
    R = ch["R"]
    out = []
    corps = CORPS["charge"]
    h = hauteur_texte(corps)
    lg = LONGUEUR_CHARGE
    if ch["vide"]:
        w = largeur_texte("charge ?", corps)
        out.append(P.poser("charge:vide", "charge", "charge ?", [(R[0], R[1] - 34 * k), (R[0], R[1] + 34 * k), (R[0] + (20 + w / 2) * k, R[1])], dans))
    else:
        txt = textes_charge(sc)
        comps = {c["cle"]: c for c in ch["composantes"]}
        for cle, t in txt.items():
            w = largeur_texte(t, corps)
            v = comps[cle]["valeur"]
            s_ = 1.0 if v > 0 else -1.0
            if cle == "Vy":
                y0 = R[1] + s_ * (lg + 4) * k
                essais = [(R[0] + (4 + w / 2) * k, y0), (R[0] - (4 + w / 2) * k, y0), (R[0] + (4 + w / 2) * k, y0 + s_ * (h + 2) * k),
                          (R[0] - (4 + w / 2) * k, y0 + s_ * (h + 2) * k)]
            elif cle == "Vx":
                x0 = R[0] + s_ * (lg + 6 + w / 2) * k
                essais = [(x0, R[1] + 12 * k), (x0, R[1] - 12 * k), (x0, R[1] + (12 + h) * k), (x0, R[1] - (12 + h) * k)]
            elif cle == "N":
                essais = [(R[0] + (14 + w / 2) * k, R[1] + 22 * k), (R[0] - (14 + w / 2) * k, R[1] + 22 * k), (R[0] + (14 + w / 2) * k, R[1] - 22 * k)]
            else:                                   # Mz, Mx, My : à gauche du point, plus bas
                essais = [(R[0] - (30 + w / 2) * k, R[1] + 28 * k), (R[0] - (30 + w / 2) * k, R[1] - 28 * k), (R[0] + (30 + w / 2) * k, R[1] + 28 * k)]
                if P.ecran:
                    essais += [(R[0] + sx * (8 + w / 2) * k, R[1] + sy * k) for sy in (48, 70, 92, -48, -70, -92, 114, -114) for sx in (1, -1)]
            out.append(P.poser(f"charge:{cle}", "charge", t, essais, dans))
        if not txt:
            w = largeur_texte("aucune charge", corps)
            out.append(P.poser("charge:aucune", "charge", "aucune charge", [(R[0] + (14 + w / 2) * k, R[1]), (R[0] - (14 + w / 2) * k, R[1])], dans))
    nom = "en G" if ch["en_G"] else "R"
    w = largeur_texte(nom, CORPS["r"])
    out.append(P.poser("charge:R", "r", nom, [(R[0] - (8 + w / 2) * k, R[1] - 12 * k), (R[0] - (8 + w / 2) * k, R[1] + 12 * k),
                                              (R[0] + (8 + w / 2) * k, R[1] + 12 * k)], dans))
    return out


def _etiquette_charge_tube(P: "Placeur", sc: Dict, k: float, dans) -> Optional[Dict]:
    """L'étiquette de la charge d'un montant : au bout de sa flèche (60 px, centrée sur l'axe), sinon au-dessus, au-dessous,
    à l'autre bout — la première place libre (les points critiques, déjà posés, et les cordons sont évités)."""
    F = sc["charge"].get("plan") or [0.0, 0.0]
    nF = math.hypot(F[0], F[1])
    txt = texte_charge_tube(sc)
    if not txt:
        return None
    w, h = largeur_texte(txt, CORPS["charge"]), hauteur_texte(CORPS["charge"])
    if nF < 1e-9:
        # (07/12/2026) une force le long de l'axe du joint (contre paroi, Fx global) : le symbole ⊙/⊗ au centre, son texte
        # à côté — avant, rien ne se dessinait et la charge de la phrase manquait au dessin
        if abs(sc["charge"].get("hors") or 0.0) < 1e-9:
            return None
        essais = [((22 + w / 2) * k, 0.0), (0.0, (14 + h / 2 + 4) * k), (0.0, -(14 + h / 2 + 4) * k), (-(22 + w / 2) * k, 0.0)]
        return P.poser("charge", "charge", txt, essais, dans)
    d = (F[0] / nF, F[1] / nF)
    bout = DEMI_FLECHE + 8.0 + abs(d[0]) * w / 2 + abs(d[1]) * h / 2            # px : la demi-flèche, un jeu, la demi-étiquette
    n = (-d[1], d[0])
    essais = [(d[0] * bout * k, d[1] * bout * k)]
    for s in (1.0, -1.0):
        essais.append((d[0] * 30 * k + n[0] * s * (h / 2 + 8) * k, d[1] * 30 * k + n[1] * s * (h / 2 + 8) * k))
    essais.append((-d[0] * bout * k, -d[1] * bout * k))
    if P.ecran:
        # (l'écran ; lot DH, étape 5) sans place pour sa longue ligne — trois forces, au téléphone —, l'étiquette s'écrit sur une ligne par
        # force plutôt que sur le cordon : « Fx +125,375 kN · Fy −88,5 kN · Fz +42,25 kN »
        lab = P.poser("charge", "charge", txt, essais, dans, force=False)
        return lab or P.poser("charge", "charge", txt, essais, dans, lignes=txt.split(" · "))
    return P.poser("charge", "charge", txt, essais, dans)


def _essais_critique(c: Dict, txt: str, k: float, sc: Dict) -> List[Tuple[float, float]]:
    """Les places d'une étiquette de point critique, dans l'ordre : au-delà du bout libre (hors du cordon), de l'autre côté,
    plus loin ; sinon de part et d'autre du cordon."""
    P = c["point"]
    g = c.get("geo")
    w, h = largeur_texte(txt, CORPS["critique"]), hauteur_texte(CORPS["critique"])
    wb = max(c["a"] * RACINE2 / k, 5.0)                 # la bande, en px
    essais = []
    if g is None:
        return [(P[0] + 40 * k, P[1] + 30 * k), (P[0] - 40 * k, P[1] - 30 * k)]
    f = 0.0 if (c.get("s") or 0.0) <= 0.5 else 1.0
    ev = tangente(g, f)
    u = exterieur(g, f, c.get("cote", 1))
    poignees = 34.0 if sc["sorte"] == "tube" and g["type"] == "arc" and abs(abs(g["balayage"]) - 360.0) > 1e-6 else 0.0
    bout = 0
    if c.get("bout_libre"):
        bout = -1 if f == 0.0 else 1
    if bout:
        d = (bout * ev[0], bout * ev[1])
        ext = abs(d[0]) * w / 2 + abs(d[1]) * h / 2
        dist = c["a"] / k + 12 + ext
        essais.append((P[0] + d[0] * dist * k + u[0] * (wb / 2 + poignees) * k, P[1] + d[1] * dist * k + u[1] * (wb / 2 + poignees) * k))
        essais.append((P[0] + d[0] * dist * k + u[0] * (wb + poignees + h + 4) * k, P[1] + d[1] * dist * k + u[1] * (wb + poignees + h + 4) * k))
        essais.append((P[0] + d[0] * dist * k - u[0] * (h + 4) * k, P[1] + d[1] * dist * k - u[1] * (h + 4) * k))
    ext2 = abs(u[0]) * w / 2 + abs(u[1]) * h / 2
    for plus in (0.0, h + 6, 2 * (h + 6)):
        essais.append((P[0] + u[0] * (wb + 12 + poignees + ext2 + plus) * k, P[1] + u[1] * (wb + 12 + poignees + ext2 + plus) * k))
    essais.append((P[0] - u[0] * (12 + ext2) * k, P[1] - u[1] * (12 + ext2) * k))
    return essais


def _pastilles(sc: Dict, k: float, P: Placeur) -> List[Dict]:
    """Les pastilles des bords d'un plat (« a 10 » soudé, « + souder » libre) : DANS le plat, contre le bord, posées l'une
    après l'autre sans se couvrir (le long du bord, puis hors du plat, au-delà de la bande)."""
    if sc["sorte"] != "plat":
        return []
    poly = next((pc["points"] for pc in sc["pieces"] if pc["cle"] == "plat"), [])
    bx = boite(poly) if poly else [0, 0, 1, 1]
    petit = min(bx[2] - bx[0], bx[3] - bx[1]) / k < 170
    out = []
    for b in sc["bords"]:
        g = b["geo"]
        if g["type"] != "segment":
            continue
        P1, P2 = g["p1"], g["p2"]
        u = exterieur(g, 0.5, b["cote"])                # vers l'extérieur du plat
        txt = f"a {_nb(b['a'])}" if b["soude"] else ("+" if petit else "+ souder")
        w, hh = max(largeur_texte(txt, CORPS["pastille"]), 24.0), 23.5
        ext = abs(u[0]) * w / 2 + abs(u[1]) * hh / 2 + 6
        vert = abs(u[0]) > 0.5
        lo, hi = (P1, P2) if P1[1] <= P2[1] else (P2, P1)
        fr_ = (0.62, 0.8, 0.4, 0.2) if u[0] > 0.5 else ((0.38, 0.2, 0.6, 0.8) if u[0] < -0.5 else (0.5, 0.25, 0.75))
        essais = []
        for f in fr_:
            px = lo[0] + (hi[0] - lo[0]) * f if vert else P1[0] + (P2[0] - P1[0]) * f
            py = lo[1] + (hi[1] - lo[1]) * f if vert else P1[1] + (P2[1] - P1[1]) * f
            essais.append((px - u[0] * ext * k, py - u[1] * ext * k))
        wb = max(b["a"] * RACINE2 / k, 5.0) if b["soude"] else 0.0
        mx, my = (P1[0] + P2[0]) / 2, (P1[1] + P2[1]) / 2
        dehors = (mx + u[0] * (wb + ext) * k, my + u[1] * (wb + ext) * k)
        lab = None
        for x, y in essais:
            if P.libre(x, y, w * k, hh * k, 3 * k):
                lab = P.retenir({"cle": f"pastille:{b['id']}", "sorte": "pastille", "texte": txt, "x": x, "y": y, "w": w * k, "h": hh * k,
                                 "corps": CORPS["pastille"], "bord": b["id"], "soude": b["soude"], "dehors": False})
                break
        if lab is None:
            lab = P.poser(f"pastille:{b['id']}", "pastille", txt, [dehors], None, bord=b["id"], soude=b["soude"], dehors=True)
            lab["w"], lab["h"] = w * k, hh * k
        out.append(lab)
    return out


def _decalage_cote(sc: Dict, c: Dict, k: float, dehors) -> float:
    """La distance (px) d'une cote à son bord : la bande du cordon, puis 16 px ; une pastille posée hors du plat sur ce bord
    l'éloigne d'autant ; la distance de R se pose sous la cote du bas."""
    b = next((x for x in sc["cordons"] if x["id"] == c["bord"]), None)
    larg = max(b["a"] * RACINE2 / k, 5.0) if b else 0.0
    vert = abs(c["normale"][0]) > 0.5
    base = larg + 16 + (19 if vert else 10.5) + (28 if c["bord"] in dehors else 0)
    if c.get("depuis_r"):
        base += 34 + 28
    return base


def _nb(v: float) -> str:
    """Un nombre saisi, écrit comme la phrase l'écrit (virgule, au plus trois décimales, sans zéros de fin)."""
    s = _arrondi(float(v), 3).rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    ent, _, dec = s.partition(".")
    neg = ent.startswith("-")
    ent = ent.lstrip("-")
    if len(ent) > 3:
        ent = f"{int(ent):,}".replace(",", " ")
    return ("−" if neg else "") + ent + ("," + dec if dec else "")


def _arrondi(x: float, nd: int) -> str:
    """``x`` à ``nd`` décimales, le demi arrondi vers le haut sur l'écriture DÉCIMALE du nombre — la même règle que la phrase
    et la carte (``api_web/soudures_phrase._arrondi``, une copie nommée : la scène, du moteur, ne lit pas l'écran ; le test
    tests/test_soudures_scene.py § 8 les lie). 10,8875 kN·m s'écrit +10,888 sur le dessin comme sur la carte (07/12/2026 :
    le dessin écrivait +10,887, la carte +10,888)."""
    if abs(x) >= 1e15:
        return f"{x:.{nd}f}"
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _fr(v: float, nd: int) -> str:
    s = _arrondi(float(v), nd)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    ent, _, dec = s.partition(".")
    neg = ent.startswith("-")
    ent = ent.lstrip("-")
    if len(ent) > 3:
        ent = f"{int(ent):,}".replace(",", " ")
    return ("−" if neg else "") + ent + ("," + dec if dec else "")


def _frs(v: float, nd: int) -> str:
    t = _fr(v, nd)
    return ("+" + t) if v > 0 and any(ch in "123456789" for ch in t) else t


def chevauchements(labels: Sequence[Dict], tol: float = 1e-9) -> List[Tuple[str, str]]:
    """Les paires d'étiquettes qui se recouvrent (pour les tests et le harnais)."""
    out = []
    for i in range(len(labels)):
        a = labels[i]
        for j in range(i + 1, len(labels)):
            b = labels[j]
            if abs(a["x"] - b["x"]) < (a["w"] + b["w"]) / 2 - tol and abs(a["y"] - b["y"]) < (a["h"] + b["h"]) / 2 - tol:
                out.append((a["cle"], b["cle"]))
    return out


def sur_cordon(sc: Dict, labels: Sequence[Dict], k: float) -> List[str]:
    """Les étiquettes qui recouvrent la bande d'un cordon."""
    obs = obstacles_cordons(sc, k)
    out = []
    for a in labels:
        for (x1, y1, x2, y2) in obs:
            if a["x"] + a["w"] / 2 > x1 + 1e-9 and a["x"] - a["w"] / 2 < x2 - 1e-9 and a["y"] + a["h"] / 2 > y1 + 1e-9 and a["y"] - a["h"] / 2 < y2 - 1e-9:
                out.append(a["cle"])
                break
    return out


def cadre(sc: Dict, largeur: float, hauteur: float, marges: Dict[str, float]) -> Dict:
    """La fenêtre du dessin (mm) pour une toile de ``largeur`` × ``hauteur`` px et des marges (px) : l'étendue de la scène
    centrée, à l'échelle la plus grande qui laisse les marges ; {x1, y1, x2, y2 (mm, y vers le haut), s (px par mm), W, H}.
    Une marge trop grande pour une petite toile est réduite (60 % de la toile au plus)."""
    W, H = max(float(largeur), 200.0), max(float(hauteur), 160.0)
    m = dict(marges)
    f = min(1.0, (H * 0.6) / max(m["t"] + m["b"], 1.0), (W * 0.6) / max(m["l"] + m["r"], 1.0))
    if f < 1.0:
        m = {k: v * f for k, v in m.items()}
    e = sc.get("etendue") or [-100.0, -100.0, 100.0, 100.0]
    bw, bh = max(e[2] - e[0], 1.0), max(e[3] - e[1], 1.0)
    s = max(1e-3, min((W - m["l"] - m["r"]) / bw, (H - m["t"] - m["b"]) / bh))
    x1 = e[0] - (m["l"] + (W - m["l"] - m["r"] - bw * s) / 2) / s
    y2 = e[3] + (m["t"] + (H - m["t"] - m["b"] - bh * s) / 2) / s
    return {"x1": x1, "y2": y2, "x2": x1 + W / s, "y1": y2 - H / s, "s": s, "W": W, "H": H}
