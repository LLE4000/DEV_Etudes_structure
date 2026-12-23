# -*- coding: utf-8 -*-
"""LES ANCIENNES SECTIONS : une adresse de l'ancien écran (paramètres plats, api_web/biblio_sections.lire) devient un
document v2 de MÊME géométrie (rdm/section_document.py), et l'écart entre l'ancien calcul (rdm/sections.py) et le
nouveau est dit, avec sa cause — à montrer à l'écran quand une ancienne adresse se rouvre.

    doc, notes = vers_document(params)     # bibliothèque standard seule (le navigateur l'exécute sans numpy)
    e = ecarts(params)                      # e["message"] : « les évidements qui se recouvrent comptent maintenant une
                                            #   fois : A 31,20 → 35,60 cm² » ; e["ecarts"], e["causes"]

LA LECTURE reprend celle de l'ancien écran (``lire``) : mêmes clés (n, k{i}, f{i} p{i} | b{i} h{i} | d{i} | pn{i}
py{i}_{j} pz{i}_{j}, y{i} z{i}, r{i}, m{i}, c{i} cc{i}, v{i}), mêmes défauts (adresse vide : HEA 200 + plat 220 × 12 ;
une pièce sans position se pose SUR la section déjà dessinée, un évidement AU CENTRE de la matière), mêmes bornes
(une valeur hors bornes est ramenée et c'est dit), même lecture des nombres (virgule, « 1_0 » refusé, entier arrondi au
plus proche). Ce sont des COPIES TENUES : tests/test_rdm_section_migration.py les confronte à l'ancien ``lire``.

LA CORRESPONDANCE (même géométrie, élément par élément) :
  - un élément plein → un objet « plein » de même numéro : profil (catalogue, recentré sur sa boîte), plat, rond
    (devenu exact), polygone → « contour » ; pos = (y, z), rot = r, miroir = m (le même ordre : miroir, rotation,
    translation) ;
  - sa coupe (c, cc en repère LOCAL) → un objet « coupe » qui ne vise que lui, posé au même placement : « garder le
    haut » enlève z < cc, « le bas » z > cc, « la droite » y < cc, « la gauche » y > cc ;
  - un évidement → un objet « trou » qui vise TOUTES les pièces (les trous viennent après les pleins dans l'historique :
    l'ancien calcul ne connaissait pas d'ordre) ; un évidement coupé devient le contour exact de ce qui en reste.
Les positions automatiques sont calculées sur la géométrie exacte : un rond ou un CHS du catalogue tourné peut s'y poser
à quelques centièmes de millimètre de l'ancienne place (l'ancien les dessinait en polygones) ; les adresses écrites
par la page portent toujours leurs positions.

L'ÉCART : l'ancien calcul est REJOUÉ (rdm/sections.py, son contour de profilé passe par acier/profiles, qui charge
numpy — seulement pour une ancienne adresse qui porte un profilé) et comparé au nouveau, grandeur par grandeur ; un
écart compte au-delà de 0,1 % sur A, I, W (0,1 mm sur G), les tolérances du cahier. Ses causes se lisent sur le
tableau par opération du nouveau calcul (rdm/section_operations.py).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier.ecriture import exacte  # (lot DH, étape 5, K4.5 : la valeur qu'un refus répète)

from . import geometrie_frontiere as GF
from . import geometrie_plane as GP
from . import section_formes as SF
from . import section_libre as SL
from . import section_profils as PR

# copies tenues de api_web/biblio_sections.py (tests/test_rdm_section_migration.py les confronte)
N_MAX = 10
SOMMETS_MAX = 10
SORTES = ("profil", "plat", "rond", "poly")
COUPES = ("non", "haut", "bas", "gauche", "droite")
POLY_DEFAUT = ((-50.0, -40.0), (50.0, -40.0), (50.0, 40.0), (-50.0, 40.0))
VRAIS = ("1", "true", "oui", "on", "vrai")
NBSP = " "
# un écart compte au-delà de ces seuils (cahier § 6 : 0,1 % sur A, I et W ; 0,1 mm sur G)
SEUIL_RELATIF = 1e-3
SEUIL_G = 0.1
# (clé nouvelle, clé ancienne, diviseur vers l'unité de l'écran, unité, décimales de l'écran, nom)
GRANDEURS = (("A", "A", 100.0, "cm²", 2, "A"), ("yG", "yG", 1.0, "mm", 1, "y_G"), ("zG", "zG", 1.0, "mm", 1, "z_G"),
             ("Iy", "Iy", 1e4, "cm⁴", 2, "I_y"), ("Iz", "Iz", 1e4, "cm⁴", 2, "I_z"), ("Iyz", "Iyz", 1e4, "cm⁴", 2, "I_yz"),
             ("Wel_y_haut", "Wel_y_sup", 1e3, "cm³", 2, "W_el,y,haut"), ("Wel_y_bas", "Wel_y_inf", 1e3, "cm³", 2, "W_el,y,bas"),
             ("Wel_z_droite", "Wel_z_droite", 1e3, "cm³", 2, "W_el,z,droite"), ("Wel_z_gauche", "Wel_z_gauche", 1e3, "cm³", 2, "W_el,z,gauche"),
             ("Wpl_y", "Wpl_y", 1e3, "cm³", 2, "W_pl,y"), ("Wpl_z", "Wpl_z", 1e3, "cm³", 2, "W_pl,z"))
CAUSES = {
    "trous_confondus": "les évidements qui se recouvrent comptent maintenant une fois",
    "recouvrement_pieces": "les pièces qui se recouvrent comptent maintenant une fois",
    "evidement_hors_matiere": "un évidement qui sort de la matière n'enlève plus que la matière",
    "fibre_enlevee": "la fibre extrême enlevée par un évidement n'est plus gardée",
    "arcs_exacts": "arcs exacts (ronds, tubes et congés étaient des polygones)",
    "ancien_refus": "l'ancien calcul refusait cette section",
    "nouveau_refus": "le nouveau calcul refuse cette section",
}


# ================================================================================================ la lecture des paramètres
class _Lecture:
    """La relecture des anciens paramètres, comme api_web/biblio_beton.Lecture : une valeur illisible reprend son défaut,
    une valeur hors bornes est ramenée dans ses bornes — et c'est dit."""

    def __init__(self, params):
        self.brut = dict(params) if isinstance(params, dict) else {}
        self.notes: List[str] = []

    def choix(self, cle: str, permis: Sequence, defaut):
        v = self.brut.get(cle, defaut)
        if v is None:
            v = defaut
        for p in permis:
            if v == p and type(v) is type(p):
                return p
            if not isinstance(p, str) and not isinstance(p, bool) and not isinstance(v, bool) and "_" not in str(v):
                try:
                    if float(str(v).replace(",", ".")) == float(p):
                        return p
                except ValueError:
                    pass
        self.notes.append(f"« {cle} » ignoré : « {str(v)[:40]} » n'est pas proposé")
        return defaut

    def nombre(self, cle: str, defaut: float, mini: float, maxi: float, entier: bool = False):
        v = self.brut.get(cle, defaut)
        if v is None or (isinstance(v, str) and not v.strip()):
            return defaut
        try:
            if isinstance(v, bool) or "_" in str(v):
                raise ValueError
            x = float(str(v).replace(",", ".").replace(NBSP, "").replace(" ", ""))
            if not math.isfinite(x):
                raise ValueError
        except (ValueError, TypeError):
            self.notes.append(f"« {cle} » ignoré : « {str(v)[:40]} » n'est pas un nombre")
            return defaut
        if x < mini or x > maxi:
            self.notes.append(f"« {cle} » ramené dans {exacte(mini)} à {exacte(maxi)}")
            x = min(maxi, max(mini, x))
        if entier:
            xi = int(math.floor(x + 0.5))
            if abs(x - xi) > 1e-9:
                self.notes.append(f"« {cle} » arrondi à {xi} : un nombre entier est attendu")
            x = xi
        return x

    def case(self, cle: str, defaut: bool = False) -> bool:
        v = self.brut.get(cle, defaut)
        if isinstance(v, str):
            v = v.strip().lower() in VRAIS
        return bool(v)


def _familles() -> List[str]:
    vues: List[str] = []
    for p in PR._catalogue().values():
        if p["famille"] not in vues:
            vues.append(p["famille"])
    return vues


def _noms(famille: str) -> List[str]:
    return [n for n, p in PR._catalogue().items() if p["famille"] == famille]


def _forme(e: Dict) -> Dict:
    """La forme v2 d'un ancien élément."""
    if e["k"] == "profil":
        return {"type": "profil", "famille": e["f"], "nom": e["p"]}
    if e["k"] == "plat":
        return {"type": "plat", "b": e["b"], "h": e["h"]}
    if e["k"] == "rond":
        return {"type": "rond", "d": e["d"]}
    return {"type": "contour", "sommets": [list(p) for p in e["pts"]]}


def _demi_plan(c: str, cc: float) -> Dict:
    """La coupe « garder le côté c » à la cote locale cc, en demi-plan ENLEVÉ (repère local de l'élément)."""
    if c in ("haut", "bas"):
        return {"type": "demi_plan", "point": [0.0, cc], "angle": 0.0, "enleve": "droite" if c == "haut" else "gauche"}
    return {"type": "demi_plan", "point": [cc, 0.0], "angle": 90.0, "enleve": "gauche" if c == "droite" else "droite"}


def _aretes_placees(forme: Dict, coupe: Optional[Dict], p: GP.Placement) -> List:
    """Les arêtes de la frontière exacte d'une forme (et de sa coupe), placées par p : ce qui reste de l'élément."""
    loc = SF.contours_forme(forme)
    contours = [GP.contour_placer(c, p) for c in loc["contours"]]
    if coupe is None:
        return [e for c in contours for e in c]
    dp = SF.contours_forme(coupe)["demi_plan"]
    d = p.vecteur(dp[1])
    demi = (p.point(dp[0]), (-d[0], -d[1]) if p.miroir else d)
    arr = GF.Arrangement([GF.Region(contours), GF.Region([], demi)])
    return arr.evaluer(lambda app: app[0] and not app[1])["morceaux"]


def lire(params: Optional[Dict]) -> Tuple[List[Dict], List[str]]:
    """Les anciens éléments relus comme l'ancien écran : [{i, k, f, p, b, h, d, pts, r, m, v, c, cc, y, z, erreur}] et
    les notes de relecture."""
    L = _Lecture(params)
    vide = not L.brut or not any(k in L.brut for k in ("n", "k1"))
    nb = L.nombre("n", 2 if vide else 1, 1, N_MAX, entier=True)
    familles = _familles()
    els: List[Dict] = []
    boite_tot = None
    for i in range(1, nb + 1):
        e: Dict = {"i": i, "erreur": None}
        e["k"] = L.choix(f"k{i}", SORTES, "profil" if i == 1 else "plat")
        if e["k"] == "profil":
            e["f"] = L.choix(f"f{i}", familles, "HEA")
            noms = _noms(e["f"])
            if L.brut.get(f"p{i}") not in noms:
                L.brut.pop(f"p{i}", None)
            e["p"] = L.choix(f"p{i}", noms, "HEA 200" if "HEA 200" in noms else noms[len(noms) // 2])
        elif e["k"] == "plat":
            e["b"] = L.nombre(f"b{i}", 220.0 if i == 2 and vide else 100.0, 0.1, 5000.0)
            e["h"] = L.nombre(f"h{i}", 12.0 if i == 2 and vide else 10.0, 0.1, 5000.0)
        elif e["k"] == "rond":
            e["d"] = L.nombre(f"d{i}", 30.0, 0.1, 5000.0)
        else:
            pn = L.nombre(f"pn{i}", 4, 3, SOMMETS_MAX, entier=True)
            e["pts"] = []
            for j in range(1, pn + 1):
                dy, dz = POLY_DEFAUT[(j - 1) % 4] if j <= 4 else (0.0, 60.0 + 10.0 * j)
                e["pts"].append((L.nombre(f"py{i}_{j}", dy, -5000.0, 5000.0), L.nombre(f"pz{i}_{j}", dz, -5000.0, 5000.0)))
        e["r"] = L.nombre(f"r{i}", 0.0, -360.0, 360.0)
        e["m"] = L.case(f"m{i}")
        e["v"] = L.case(f"v{i}")
        e["c"] = L.choix(f"c{i}", COUPES, "non")
        e["cc"] = None
        try:
            forme = _forme(e)
            loc = SF.contours_forme(forme)
            b = GP.boite([x for c in loc["contours"] for x in c])
            coupe = None
            if e["c"] != "non":
                lo, hi = (b[2], b[3]) if e["c"] in ("haut", "bas") else (b[0], b[1])
                marge = min(0.5, (hi - lo) / 100.0)
                e["cc"] = L.nombre(f"cc{i}", (lo + hi) / 2.0, lo + marge, hi - marge)
                coupe = _demi_plan(e["c"], e["cc"])
            tb = GP.boite(_aretes_placees(forme, coupe, GP.Placement(0.0, 0.0, math.radians(e["r"]), e["m"])))
            if boite_tot is None:
                auto_y, auto_z = 0.0, 0.0
            else:
                auto_y = (boite_tot[0] + boite_tot[1]) / 2.0 - (tb[0] + tb[1]) / 2.0
                auto_z = boite_tot[3] - tb[2]
                if e["v"]:
                    auto_z = (boite_tot[2] + boite_tot[3]) / 2.0 - (tb[2] + tb[3]) / 2.0
            e["y"] = L.nombre(f"y{i}", round(auto_y, 3), -20000.0, 20000.0)
            e["z"] = L.nombre(f"z{i}", round(auto_z, 3), -20000.0, 20000.0)
            if not e["v"]:
                bt = (tb[0] + e["y"], tb[1] + e["y"], tb[2] + e["z"], tb[3] + e["z"])
                boite_tot = bt if boite_tot is None else (min(boite_tot[0], bt[0]), max(boite_tot[1], bt[1]),
                                                          min(boite_tot[2], bt[2]), max(boite_tot[3], bt[3]))
        except (SF.ErreurForme, ValueError) as ex:
            e["erreur"] = str(ex)
            e.setdefault("y", L.nombre(f"y{i}", 0.0, -20000.0, 20000.0))
            e.setdefault("z", L.nombre(f"z{i}", 0.0, -20000.0, 20000.0))
        els.append(e)
    return els, L.notes


# ================================================================================================ le document v2
def vers_document(params: Optional[Dict]) -> Tuple[Dict, Dict]:
    """Le document v2 d'une ancienne adresse, et {"notes": [relecture, reprises inexactes], "correspondance": {ancien
    numéro: [objets v2]}}. Les éléments gardent leur numéro ; coupes et contours d'évidements coupés en prennent après."""
    els, notes = lire(params)
    notes = list(notes)
    n = len(els)
    neuf = n + 1
    objets, trous = [], []
    corr: Dict[int, List[int]] = {}
    for e in els:
        place = {"pos": [e["y"], e["z"]], "rot": e["r"], "miroir": e["m"]}
        forme = _forme(e)
        if not e["v"]:
            objets.append(dict({"id": e["i"], "role": "plein", "forme": forme}, **place))
            corr[e["i"]] = [e["i"]]
            if e["c"] != "non" and e["cc"] is not None:
                objets.append(dict({"id": neuf, "role": "coupe", "forme": _demi_plan(e["c"], e["cc"]), "cibles": [e["i"]]}, **place))
                corr[e["i"]].append(neuf)
                neuf += 1
            continue
        if e["c"] == "non" or e["cc"] is None or e["erreur"]:
            trous.append(dict({"id": e["i"], "role": "trou", "forme": forme}, **place))
            corr[e["i"]] = [e["i"]]
            continue
        # un évidement coupé : le contour exact de ce qui en reste (les arcs gardent leur « bulge »)
        p = GP.Placement(e["y"], e["z"], math.radians(e["r"]), e["m"])
        aretes = _aretes_placees(forme, _demi_plan(e["c"], e["cc"]), p)
        arr = GF.Arrangement([GF.Region([aretes])])
        bcl = arr.boucles(arr.matiere(lambda app: app[0]))
        ids = []
        for b in bcl:
            if b["A"] <= 0.0:
                notes.append(f"évidement {e['i']} coupé : un vide intérieur n'est pas repris (la zone est enlevée entière)")
                continue
            ident = e["i"] if not ids else neuf
            if ids:
                neuf += 1
            ids.append(ident)
            trous.append({"id": ident, "role": "trou", "forme": {"type": "contour", "sommets": [list(x.a) for x in b["aretes"]],
                                                                 "bulges": [GP.bulge(x) for x in b["aretes"]]}})
        corr[e["i"]] = ids
    doc = {"version": 2, "rho": 7850.0, "g": 9.81, "unite": "mm", "objets": objets + trous}
    return doc, {"notes": notes, "correspondance": corr}


# ================================================================================================ l'ancien calcul, rejoué
def ancien_calcul(params: Optional[Dict]) -> Dict:
    """L'ANCIEN calcul de la section (rdm/sections.py, tel que l'ancien écran le faisait) : ses caractéristiques et ses
    recouvrements, ou {"refus": raison}."""
    from . import sections as S
    els, _ = lire(params)
    bons = []
    for e in els:
        try:
            if e["k"] == "profil":
                loc = S.profil(e["p"])[0]
            elif e["k"] == "plat":
                loc = S.rectangle(e["b"], e["h"])
            elif e["k"] == "rond":
                loc = S.rond(e["d"])
            else:
                loc = S.polygone(e["pts"])
            if e["c"] != "non" and e["cc"] is not None:
                loc = S.couper(loc, e["c"], e["cc"])
            bons.append(S.element(S.transformer(loc, e["r"], e["m"], e["y"], e["z"]), str(e["i"]), e["v"]))
        except S.ErreurDonnees:
            continue
    try:
        car = S.caracteristiques(bons)
    except S.ErreurDonnees as ex:
        return {"refus": str(ex)}
    car["recouvrements"] = S.recouvrements(bons)
    return car


def _fr(x: float, dec: int) -> str:
    """Un nombre à l'écran : virgule décimale, milliers séparés par une espace insécable."""
    s = f"{x:,.{dec}f}".replace(",", NBSP).replace(".", ",")
    return "0" + s[2:] if s.startswith("-0") and float(f"{x:.{dec}f}") == 0.0 else s


def _causes(ancien: Dict, nouveau: Dict) -> List[str]:
    """Les causes d'un écart, lues sur le tableau par opération du nouveau calcul et sur les fibres des deux calculs."""
    out = []
    lignes = [li for op in nouveau.get("operations") or [] for li in op["copies"]]
    if any(li["role"] == "trou" and (li.get("deja_vide") or 0.0) > 0.0 for li in lignes):
        out.append("trous_confondus")
    if any(li["role"] == "plein" and (li.get("recouvrement") or 0.0) > 0.0 for li in lignes):
        out.append("recouvrement_pieces")
    if any(li["role"] == "trou" and (li.get("deborde") or 0.0) > 0.0 for li in lignes):
        out.append("evidement_hors_matiere")
    fa, fn = ancien.get("fibres") or {}, nouveau.get("fibres") or {}
    if fa and fn:
        vieilles = {"haut": ancien["zG"] + fa["z_sup"], "bas": ancien["zG"] - fa["z_inf"],
                    "droite": ancien["yG"] + fa["y_droite"], "gauche": ancien["yG"] - fa["y_gauche"]}
        neuves = {"haut": fn["haut"]["point"][1], "bas": fn["bas"]["point"][1], "droite": fn["droite"]["point"][0],
                  "gauche": fn["gauche"]["point"][0]}
        if any(abs(vieilles[k] - neuves[k]) > SEUIL_G for k in vieilles):
            out.append("fibre_enlevee")
    return out


def ecarts(params: Optional[Dict], nouveau: Optional[Dict] = None) -> Dict:
    """Ce qui change au recalcul d'une ancienne section : {"document" (v2), "notes", "correspondance", "ancien" et
    "nouveau" ({grandeur: valeur à l'unité de l'écran} ; un calcul refusé : {"refus": raison}, ou None), "ecarts":
    [{grandeur, nom, unite, decimales, ancien, nouveau, ecart_relatif, ecart_absolu, significatif}], "causes": [{code,
    texte}], "significatif" (bool), "message" (une phrase pour l'écran, ou None)}."""
    doc, info = vers_document(params)
    if nouveau is None:
        nouveau = SL.calculer(doc)
    ancien = ancien_calcul(params)
    out = {"document": doc, "notes": info["notes"], "correspondance": info["correspondance"], "ancien": None, "nouveau": None,
           "ecarts": [], "causes": [], "significatif": False, "message": None}
    if "refus" in ancien or not nouveau.get("ok"):
        code = None
        if "refus" in ancien and nouveau.get("ok"):
            code = "ancien_refus"
        elif "refus" not in ancien and not nouveau.get("ok"):
            code = "nouveau_refus"
        if code:
            out["causes"].append({"code": code, "texte": CAUSES[code] + (f" ({ancien['refus']})" if code == "ancien_refus" else "")})
            out["significatif"] = True
            out["message"] = out["causes"][0]["texte"]
        if "refus" in ancien:
            out["ancien"] = {"refus": ancien["refus"]}
        if not nouveau.get("ok"):
            out["nouveau"] = {"refus": next((s["message"] for s in nouveau.get("signalements", []) if s.get("niveau") == "bloquant"),
                                            "section refusée")}
        return out
    ref_I = max(abs(ancien["Iy"]), abs(ancien["Iz"]))
    for neuf, vieux, div, unite, dec, nom in GRANDEURS:
        a, b = ancien.get(vieux), nouveau.get(neuf)
        if a is None or b is None:
            continue
        absolu = b - a
        if neuf in ("yG", "zG"):
            rel = None
            sig = abs(absolu) > SEUIL_G
        else:
            base = ref_I if neuf == "Iyz" else max(abs(a), 1e-300)
            rel = absolu / base
            sig = abs(rel) > SEUIL_RELATIF
        out["ecarts"].append({"grandeur": neuf, "nom": nom, "unite": unite, "ancien": a / div, "nouveau": b / div,
                              "ecart_relatif": rel, "ecart_absolu": absolu / div, "significatif": sig, "decimales": dec})
    out["ancien"] = {e["grandeur"]: e["ancien"] for e in out["ecarts"]}
    out["nouveau"] = {e["grandeur"]: e["nouveau"] for e in out["ecarts"]}
    out["significatif"] = any(e["significatif"] for e in out["ecarts"])
    codes = _causes(ancien, nouveau) if out["significatif"] else []
    if not codes and any(abs(e["ecart_relatif"] or 0.0) > 1e-9 for e in out["ecarts"]):
        codes = ["arcs_exacts"]
    out["causes"] = [{"code": c, "texte": CAUSES[c]} for c in codes]
    if out["significatif"]:
        sig = [e for e in out["ecarts"] if e["significatif"]]
        e = next((x for x in sig if x["grandeur"] == "A"), None) or max(sig, key=lambda x: abs(x["ecart_relatif"] or 0.0))
        cause = out["causes"][0]["texte"] if out["causes"] else "le calcul a changé"
        out["message"] = f"{cause} : {e['nom']} {_fr(e['ancien'], e['decimales'])} → {_fr(e['nouveau'], e['decimales'])} {e['unite']}"
    return out


def adresse_vers_parametres(adresse: str) -> Dict[str, str]:
    """Les paramètres d'une adresse « …?rubrique=sections&n=2&k1=profil&… » (ou de sa seule partie après « ? »)."""
    from urllib.parse import parse_qsl
    q = adresse.split("?", 1)[1] if "?" in adresse else adresse
    return dict(parse_qsl(q, keep_blank_values=True))
