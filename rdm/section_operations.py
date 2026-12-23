# -*- coding: utf-8 -*-
"""LE TABLEAU PAR OPÉRATION de l'historique — l'effet RÉEL de chaque objet du document, la base de la note (« trois
anneaux », « tube moins trois secteurs ») — et les SIGNALEMENTS qu'il révèle (outil sans effet, pièces qui se
recouvrent), chacun avec la ZONE à marquer sur le dessin.

L'HISTORIQUE est rejoué pas à pas sur l'arrangement déjà calculé (rdm/geometrie_frontiere.Arrangement : aucune arête
n'est recoupée) : une ÉTAPE par instance (l'objet, puis ses copies), dans l'ordre (rang, copie). La matière après
l'étape j, M_j, suit la règle de rdm/section_libre.py (chaque pièce moins les outils venus après elle qui la visent) :
  + pièce : la zone AJOUTÉE est M_j \\ M_(j−1) — la pièce hors de la matière déjà présente ;
  − trou, − coupe : la zone ENLEVÉE est M_(j−1) \\ M_j — l'outil dans la matière de ses cibles, et elle seule.
Chaque zone a sa frontière exacte (segments et arcs), donc ses intégrales exactes : aire SIGNÉE (+ ajoutée, − enlevée),
centre, inerties propres (par rapport au centre de la zone) ; les termes de transfert se rapportent au G final. Les
zones forment une partition signée de la matière (1_M = Σ 1_ajoutées − Σ 1_enlevées) : la somme des lignes redonne
les totaux, Σ A_i = A, Σ A_i·y_i = A·y_G, I_y = Σ (I_y,i + A_i·(z_i − z_G)²)… (``somme`` en rend l'écart).

Une ligne par OPÉRATION (un objet de l'historique) ; ses copies (répétition liée) y ont chacune leur sous-ligne. Une
ligne dit aussi l'aire PROPRE de l'objet et ce qui n'a pas compté : la part d'une pièce déjà présente (recouvrement),
la part d'un trou déjà vide ou hors de ses cibles (débord). Unités : mm, mm², mm⁴.
"""
from typing import Callable, Dict, List, Optional, Sequence

from acier.ecriture import saisie

from . import geometrie_frontiere as GF
from . import geometrie_plane as GP

# une aire sous TOLERANCE_AIRE × taille² est nulle (la tolérance de longueur de l'arrangement, appliquée à la taille)
TOLERANCE_AIRE = GF.TOLERANCE_RELATIVE
# les hauteurs (fractions de la boîte) des droites qui cherchent un point intérieur ; décalées d'un rien pour ne pas
# passer par un sommet (une droite par un sommet compterait mal ses traversées)
FRACTIONS_VISEE = (0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9, 0.05, 0.95)
DECALAGE_VISEE = 1.234567e-7


# ================================================================================================ un point intérieur
def point_interieur(aretes: Sequence) -> Optional[GP.Point]:
    """Un point INTÉRIEUR de la région bordée par ``aretes`` (frontière fermée, région à gauche), où écrire son numéro
    ou poser sa marque : son centre de gravité s'il est dans la région ; sinon (un anneau, un croissant) le milieu du
    plus large intervalle intérieur sur quelques droites horizontales. None si la région est vide."""
    aretes = list(aretes)
    if not aretes:
        return None
    reg = GF.Region([aretes])
    b = reg.boite
    o = (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]))
    A, Qy, Qz, _, _, _ = GP.integrales(aretes, o)
    if A > 0.0:
        g = (o[0] + Qy / A, o[1] + Qz / A)
        if reg.enroulement(g) != 0:
            return g
    hauteur = b[3] - b[2]
    meilleur = None
    for f in FRACTIONS_VISEE:
        z = b[2] + (f + DECALAGE_VISEE) * hauteur
        ys = sorted(e.point(u)[0] for e in aretes for u in e.coupes_horizontales(z))
        for y0, y1 in zip(ys, ys[1:]):
            if y1 - y0 <= 0.0 or (meilleur is not None and y1 - y0 <= meilleur[0]):
                continue
            p = (0.5 * (y0 + y1), z)
            if reg.enroulement(p) != 0:
                meilleur = (y1 - y0, p)
    if meilleur is not None:
        return meilleur[1]
    return (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]))


# ================================================================================================ intégrales d'une zone
def _zone(aretes: Sequence, origine: GP.Point) -> Optional[Dict]:
    """Aire, centre et inerties propres (positives) de la région bordée par ``aretes`` : deux passages, l'aire et les
    moments statiques autour d'``origine``, puis les inerties autour du centre de la zone (pas de grands nombres qui
    se retranchent)."""
    if not aretes:
        return None
    A, Qy, Qz, _, _, _ = GP.integrales(aretes, origine)
    if A == 0.0:
        return None
    c = (origine[0] + Qy / A, origine[1] + Qz / A)
    _, _, _, Jyy, Jzz, Jyz = GP.integrales(aretes, c)
    return {"A": A, "y": c[0], "z": c[1], "Iy": Jzz, "Iz": Jyy, "Iyz": Jyz}


def _fusion(lignes: Sequence[Dict]) -> Dict:
    """Les grandeurs d'un groupe de lignes (les copies d'un objet) : aire somme, centre commun, inerties propres par
    rapport à ce centre (Huygens-Steiner)."""
    act = [li for li in lignes if li["A"] != 0.0]
    A = sum(li["A"] for li in act)
    if not act or A == 0.0:
        return {"A": A, "y": None, "z": None, "Iy": 0.0, "Iz": 0.0, "Iyz": 0.0}
    y = sum(li["A"] * li["y"] for li in act) / A
    z = sum(li["A"] * li["z"] for li in act) / A
    return {"A": A, "y": y, "z": z,
            "Iy": sum(li["Iy"] + li["A"] * (li["z"] - z) ** 2 for li in act),
            "Iz": sum(li["Iz"] + li["A"] * (li["y"] - y) ** 2 for li in act),
            "Iyz": sum(li["Iyz"] + li["A"] * (li["y"] - y) * (li["z"] - z) for li in act)}


def _transferts(li: Dict, yG: float, zG: float) -> None:
    """Les termes de transfert au G final (Huygens-Steiner) et les inerties de la ligne rapportées à G."""
    if li["y"] is None:
        li.update({"dy": None, "dz": None, "Iy_transfert": 0.0, "Iz_transfert": 0.0, "Iyz_transfert": 0.0,
                   "Iy_G": 0.0, "Iz_G": 0.0, "Iyz_G": 0.0})
        return
    dy, dz = li["y"] - yG, li["z"] - zG
    li.update({"dy": dy, "dz": dz, "Iy_transfert": li["A"] * dz * dz, "Iz_transfert": li["A"] * dy * dy,
               "Iyz_transfert": li["A"] * dy * dz})
    li.update({"Iy_G": li["Iy"] + li["Iy_transfert"], "Iz_G": li["Iz"] + li["Iz_transfert"], "Iyz_G": li["Iyz"] + li["Iyz_transfert"]})


def _signal(code: str, message: str, objet, zone, **plus) -> Dict:
    s = {"code": code, "message": message, "objet": objet, "zone": list(zone) if zone is not None else None}
    s.update(plus)
    return s


def _aire(x_mm2: float) -> str:
    """Une aire dite par un signalement, écrite comme la ligne de l'opération qu'il explique (le volet Opérations : « 25,00 cm² déjà
    comptés ») — lot DH, étape 5 : une grandeur, une écriture par écran ; avant, « 2500 mm² » sous « 25,00 cm² ». Une aire de
    moins d'un centième de cm² garde trois chiffres utiles (« 0,0045 cm² »), jamais « 0,00 »."""
    a = x_mm2 / 100.0
    nd = 2
    while nd < 8 and a and abs(a) < 10.0 ** -nd:
        nd += 2
    return f"{saisie(round(a, nd), nd, nd)} cm²"


# ================================================================================================ l'historique rejoué
class Historique:
    """L'historique d'un modèle (rdm/section_libre.Modele) rejoué étape par étape sur son arrangement."""

    def __init__(self, modele):
        self.modele = modele
        self.arr = modele.arrangement
        self.etapes = sorted(modele.instances, key=lambda i: (i["rang"], i["copie"]))
        self.pos = {i["region"]: k for k, i in enumerate(self.etapes)}
        self.pieces = [(p["region"], list(p["outils"])) for p in modele.pieces]
        self.origine = (0.5 * (self.arr.boite_modele[0] + self.arr.boite_modele[1]),
                        0.5 * (self.arr.boite_modele[2] + self.arr.boite_modele[3]))
        self.tol_aire = TOLERANCE_AIRE * self.arr.taille * self.arr.taille

    def matiere(self, j: int) -> Callable[[Sequence[bool]], bool]:
        """La matière après l'étape ``j`` (−1 : avant toute étape) en fonction des appartenances aux régions."""
        pos = self.pos
        pieces = [(r, [t for t in outils if pos[t] <= j]) for r, outils in self.pieces if pos[r] <= j]

        def f(app: Sequence[bool]) -> bool:
            for r, outils in pieces:
                if app[r] and not any(app[t] for t in outils):
                    return True
            return False
        return f

    def _net(self, aire: float) -> float:
        """Une aire sous la tolérance est NULLE (pas de recouvrement ou de débord fait de bruit d'arrondi)."""
        return aire if aire > self.tol_aire else 0.0

    def _morceaux(self, expression) -> List:
        return self.arr.matiere(expression)

    def _aire(self, morceaux) -> float:
        return GP.integrales([m[0] for m in morceaux], self.origine)[0] if morceaux else 0.0

    def ligne(self, j: int) -> Dict:
        """L'effet réel de l'étape ``j`` : la zone ajoutée ou enlevée, ses grandeurs, et ce qui n'a pas compté."""
        inst = self.etapes[j]
        r = inst["region"]
        avant, apres = self.matiere(j - 1), self.matiere(j)
        plein = inst["role"] == "plein"
        if plein:
            morceaux = self._morceaux(lambda app: apres(app) and not avant(app))
        else:
            morceaux = self._morceaux(lambda app: avant(app) and not apres(app))
        aretes = [m[0] for m in morceaux]
        z = _zone(aretes, self.origine)
        signe = 1.0 if plein else -1.0
        li = {"objet": inst["objet"], "copie": inst["copie"], "rang": inst["rang"], "role": inst["role"],
              "type": inst["forme"].get("type"), "signe": signe}
        if z is None or z["A"] <= self.tol_aire:
            li.update({"A": 0.0, "y": None, "z": None, "Iy": 0.0, "Iz": 0.0, "Iyz": 0.0, "effet": "sans_effet", "repere": None,
                       "boucles": []})
        else:
            li.update({"A": signe * z["A"], "y": z["y"], "z": z["z"], "Iy": signe * z["Iy"], "Iz": signe * z["Iz"],
                       "Iyz": signe * z["Iyz"], "effet": "ajoute" if plein else "enleve", "repere": list(point_interieur(aretes)),
                       "boucles": [[GP.vers_dict(e) for e in b["aretes"]] for b in self.arr.boucles(morceaux)]})
        propre = [e for c in inst["contours"] for e in c]
        li["A_propre"] = GP.integrales(propre, self.origine)[0] if propre else None
        if plein:
            li["recouvrement"] = self._net(li["A_propre"] - li["A"])
            if li["recouvrement"] > 0.0 and li["effet"] != "sans_effet":
                commun = [m[0] for m in self._morceaux(lambda app: app[r] and avant(app))]
                li["zone_recouvrement"] = list(point_interieur(commun)) if commun else None
        elif li["A_propre"] is not None:
            cibles = [p for p, outils in self.pieces if r in outils]
            dans = self._aire(self._morceaux(lambda app: app[r] and any(app[c] for c in cibles)))
            vide = self._morceaux(lambda app: app[r] and any(app[c] for c in cibles) and not avant(app))
            li["deborde"] = self._net(li["A_propre"] - dans)
            li["deja_vide"] = self._net(self._aire(vide))
            if li["deja_vide"] > 0.0:
                li["zone_deja_vide"] = list(point_interieur([m[0] for m in vide]))
        li["zone_objet"] = self._repere_objet(inst)
        return li

    def _repere_objet(self, inst: Dict) -> Optional[List[float]]:
        """Où marquer l'objet lui-même sur le dessin : un point intérieur de sa forme placée, ou le point de sa droite."""
        propre = [e for c in inst["contours"] for e in c]
        if propre:
            p = point_interieur(propre)
            return list(p) if p is not None else None
        if inst["demi_plan"] is not None:
            return list(inst["demi_plan"][0])
        return None

    def lignes(self) -> List[Dict]:
        return [self.ligne(j) for j in range(len(self.etapes))]


# ================================================================================================ le tableau
def tableau(modele, totaux: Optional[Dict] = None) -> Dict:
    """Le tableau par opération : {"operations": [une ligne par objet de l'historique, avec ses « copies »],
    "somme": {A, yG, zG, Iy, Iz, Iyz, ecart_relatif}, "signalements": [...]}. ``totaux`` (le résultat du calcul : A,
    yG, zG, Iy, Iz, Iyz) fixe G pour les transferts et sert de référence à l'écart de la somme."""
    h = Historique(modele)
    etapes = h.lignes()
    par_objet: Dict[int, List[Dict]] = {}
    ordre: List[int] = []
    for li in etapes:
        if li["objet"] not in par_objet:
            ordre.append(li["objet"])
        par_objet.setdefault(li["objet"], []).append(li)
    Atot = sum(li["A"] for li in etapes)
    if totaux is not None and totaux.get("A"):
        yG, zG = totaux["yG"], totaux["zG"]
    elif Atot != 0.0:
        yG = sum(li["A"] * li["y"] for li in etapes if li["A"]) / Atot
        zG = sum(li["A"] * li["z"] for li in etapes if li["A"]) / Atot
    else:
        yG = zG = 0.0
    operations = []
    for ident in ordre:
        copies = par_objet[ident]
        for li in copies:
            _transferts(li, yG, zG)
        op = _fusion(copies)
        op.update({"objet": ident, "rang": copies[0]["rang"], "role": copies[0]["role"], "type": copies[0]["type"],
                   "signe": copies[0]["signe"], "n_copies": len(copies)})
        _transferts(op, yG, zG)
        effets = {li["effet"] for li in copies}
        op["effet"] = "sans_effet" if effets == {"sans_effet"} else ("ajoute" if op["role"] == "plein" else "enleve")
        for cle in ("A_propre", "recouvrement", "deborde", "deja_vide"):
            vals = [li.get(cle) for li in copies]
            op[cle] = sum(vals) if all(v is not None for v in vals) else None
        op["copies"] = copies
        operations.append(op)
    somme = {"A": Atot, "yG": yG, "zG": zG, "Iy": sum(li["Iy_G"] for li in etapes), "Iz": sum(li["Iz_G"] for li in etapes),
             "Iyz": sum(li["Iyz_G"] for li in etapes)}
    if Atot != 0.0:
        somme["yG_lignes"] = sum(li["A"] * li["y"] for li in etapes if li["A"]) / Atot
        somme["zG_lignes"] = sum(li["A"] * li["z"] for li in etapes if li["A"]) / Atot
    if totaux is not None and totaux.get("A"):
        ref = max(abs(totaux["Iy"]), abs(totaux["Iz"]), 1e-300)
        ecarts = [abs(somme["A"] - totaux["A"]) / abs(totaux["A"]),
                  abs(somme.get("yG_lignes", yG) - totaux["yG"]) / max(modele.arrangement.taille, 1e-300),
                  abs(somme.get("zG_lignes", zG) - totaux["zG"]) / max(modele.arrangement.taille, 1e-300),
                  abs(somme["Iy"] - totaux["Iy"]) / ref, abs(somme["Iz"] - totaux["Iz"]) / ref, abs(somme["Iyz"] - totaux["Iyz"]) / ref]
        somme["ecart_relatif"] = max(ecarts)
    return {"operations": operations, "somme": somme, "signalements": signalements(operations)}


# ================================================================================================ les signalements
def signalements(operations: Sequence[Dict]) -> List[Dict]:
    """Ce que le tableau révèle, avec la zone à marquer : une pièce qui n'ajoute rien, un outil qui n'enlève rien
    (attention) ; une pièce qui recouvre la matière déjà posée, un trou qui recouvre une zone déjà enlevée (information :
    la zone commune compte une fois)."""
    out = []
    for op in operations:
        for li in op["copies"]:
            nom = f"{li['objet']}" + (f" (copie {li['copie'] + 1}/{op['n_copies']})" if op["n_copies"] > 1 else "")
            plus = {"copie": li["copie"]}
            if li["role"] == "plein":
                if li["effet"] == "sans_effet":
                    out.append(_signal("piece_sans_effet", f"la pièce {nom} est entièrement dans la matière déjà posée : elle n'ajoute rien",
                                       li["objet"], li["zone_objet"], **plus))
                elif li["recouvrement"] > 0.0:
                    out.append(_signal("recouvrement", f"la pièce {nom} recouvre la matière déjà posée sur {_aire(li['recouvrement'])} : "
                                       "la zone commune compte une fois", li["objet"], li.get("zone_recouvrement"),
                                       aire=li["recouvrement"], **plus))
                continue
            outil = "la coupe" if li["role"] == "coupe" else "le trou"
            if li["effet"] == "sans_effet":
                pourquoi = "la zone est déjà vide" if (li.get("deja_vide") or 0.0) > 0.0 else "il ne touche pas la matière de ses cibles"
                if li["role"] == "coupe":
                    pourquoi = "elle ne touche pas la matière de ses cibles"
                out.append(_signal("outil_sans_effet", f"{outil} {nom} n'enlève rien : {pourquoi}", li["objet"], li["zone_objet"], **plus))
            elif (li.get("deja_vide") or 0.0) > 0.0:
                out.append(_signal("recouvrement", f"{outil} {nom} recouvre une zone déjà enlevée sur {_aire(li['deja_vide'])} : "
                                   "elle n'est enlevée qu'une fois", li["objet"], li.get("zone_deja_vide"), aire=li["deja_vide"], **plus))
    return out
