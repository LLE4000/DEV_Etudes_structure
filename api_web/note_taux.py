# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Taux d'armature » (30/12/2026) : un QUANTITATIF — ni vérification, ni verdict.

La garde du site ; dès deux poutres, le récapitulatif ; puis UNE planche A4 paysage par poutre, celle des notes Poutre et
Dalle (``ndc_pdf/figures.py``) : à gauche les coupes et les données ; en tête l'élévation et le bordereau des aciers, sur
toute la largeur ; dessous les masses par diamètre et le taux, puis ce qui les justifie (les étriers par zone, les longueurs).

RIEN n'est calculé ici (R3) : les nombres et les formules sont ceux du moteur (``beton/taux``), écrits comme à l'écran
(``api_web/taux.py``) ; les dessins sont ceux de l'écran (``api_web/dessin_taux.py``).

    sections(etat) -> [planche]        les planches, telles que le kit les lit
    pdf(etat, infos) -> octets         ValueError si une planche ne tient pas : jamais une note tronquée
    fichier(etat, infos)               ``taux.telecharger(etat, "note_pdf", infos)`` l'appelle, le routeur le contrôle"""
from datetime import datetime
from typing import Dict, List, Optional

from beton.taux import entree as EN
from beton.taux import moteur as MO
from ndc_pdf import data as ndc_data
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI
from ndc_pdf.svg import peindre_svg

from . import commun as C
from . import dessin_taux as DT
from . import note_commune as NCO
from . import taux as T

TITRE = "Taux d'armature"
TITRE_NOTE = "Quantitatif — Taux d'armature"
METHODE = "Les cintrages ne sont pas déduits (côté sûr)."
TEXTE_MINI = 6.2                  # pt : le plus petit texte d'un dessin, imprimé
H_COUPE, H_COUPES = 250.0, 410.0  # pt : la hauteur que peut prendre une coupe seule ; plusieurs


class Planche(FI.PlancheAFigures):
    LEGENDE_GARDE = "Taux d'armature : masse d'acier, chutes et ligatures comprises, rapportée au volume de béton."
    TITRE_MINI = 7.0              # (un nom de soixante lettres, et « (suite) »)


S = Planche()
LARGE, COLONNE = S.largeur_colonne({"n_cols": 1}), S.largeur_colonne()


def _cols(largeur: float, *cols) -> List[tuple]:
    """Les colonnes d'un tableau : (en-tête, part de la largeur, « left » ou « right »)."""
    total = sum(p for _t, p, _al in cols)
    return [(t, largeur * p / total, al) for t, p, al in cols]


def _tex(s: str) -> str:
    t = RI.tex(s.replace(" × ", "·").replace("·", r" \cdot "))
    return t.replace(" m^{2} ", r" \u{m²} ")           # (la seule unité écrite dans les valeurs : 0,18 m² × 6)


def _fx(f: Dict) -> tuple:
    """Une formule du moteur, écrite comme à l'écran (``taux._fx``), en substitution de la planche."""
    e = T._fx(f)
    nombre, _, unite = e["res"].partition(C.NBSP)
    return ("e", None, [_tex(p) for p in e["parts"]], nombre + (r" \u{" + unite + "}" if unite else ""))


def _reperes(xs) -> str:
    """« 1, 3, 5 à 9 »."""
    suites: List[List[int]] = []
    for x in sorted(xs):
        if suites and x == suites[-1][-1] + 1:
            suites[-1].append(x)
        else:
            suites.append([x])
    return ", ".join(f"{s[0]} à {s[-1]}" if len(s) > 2 else ", ".join(map(str, s)) for s in suites)


# ------------------------------------------------------------------ les blocs d'une poutre
def _bordereau(p: Dict, r: Dict) -> Dict:
    cols = _cols(LARGE, ("Repère", 34, "left"), ("Désignation", 112, "left"), ("Position", 104, "left"), ("Ø (mm)", 36, "right"),
                 ("Nombre", 42, "right"), ("Longueur unitaire (m)", 62, "right"), ("Longueur totale (m)", 58, "right"), ("Masse (kg)", 46, "right"))
    lignes = [[("lab", str(x["repere"]), True), ("lab", x["designation"]), ("lab", x["position"]), ("num", str(x["d"])), ("num", C.fr(x["n"], 0)),
               ("num", C.fr(x["l_unitaire"], 3)), ("num", C.fr(x["l_totale"], 2)), ("num", C.fr(x["masse"], 2))] for x in r["reperes"]]
    av = sorted(r["avertissements"], key=lambda a: not a["grave"])
    graves = [{"texte": a["message"], "etat": "ko"} for a in av if a["grave"]]
    items = ([("tab", cols, lignes)] if lignes else [("pr", "Aucun acier.")]) + [("k", i) for i in range(len(graves))]
    origine = T._origine_txt(p)
    lignes = [a["message"] for a in av if not a["grave"]] + [x for x in (origine[:1].upper() + origine[1:], T._majoration_txt(p), T._retour_txt(p)) if x]
    return {"titre": "Bordereau des aciers", "verdicts": graves, "items": items + [("pr", x) for x in lignes]}


def _longueurs(r: Dict) -> Dict:
    """Ce qui fait la longueur d'une barre de chaque repère : sa longueur droite, puis ses retours et ses recouvrements s'il en a ;
    d'un étrier, son contour et ses deux retours. Les repères de même calcul n'en font qu'un."""
    groupes: Dict[str, List] = {}
    for x in r["reperes"]:
        fx = {f["cle"]: f for f in x["formules"]}
        if x["sorte"] == "barre":
            cles = ["l_droite"] + (["n_rec", "l_unitaire"] if len(fx["l_unitaire"]["termes"]) > 1 else [])
        else:
            cles = [k for k in fx if k.startswith("contour_")] + ["l_etrier"]
        lignes = [_fx(fx[k]) for k in cles if k in fx]
        groupes.setdefault(repr(lignes), [lignes]).append(x["repere"])
    items = []
    for ((_e, _t, membres, res), *suite), *reperes in groupes.values():
        items += [("e", f"Repère{'s' if len(reperes) > 1 else ''} {_reperes(reperes)}", membres, res)] + suite
    return {"titre": "Longueurs", "items": items + [("pr", METHODE)]}


def _zones(r: Dict) -> Dict:
    cols = _cols(COLONNE, ("Zone", 26, "left"), ("Type", 46, "left"), ("De (m)", 30, "right"), ("À (m)", 30, "right"), ("e (cm)", 28, "right"),
                 ("$l_z$ / e", 30, "right"), ("Étriers", 34, "right"))
    lignes = [[("lab", z["nom"], True), ("lab", z["type"]), ("num", T._x(z["de"])), ("num", T._x(z["a"])), ("num", T._cm(z["s"])),
               ("num", T._v(z["quotient"])), ("num", str(z["n"]))] for z in r["zones"]]
    lignes.append([("lab", "Total", True), ("lab", "")] + [("num", "")] * 4 + [("num", str(sum(z["n"] for z in r["zones"])), True)])
    return {"titre": "Étriers par zone", "entier": True, "items": [("tab", cols, lignes, "$l_z$ / e arrondi au-dessus, plus un étrier au bout d'une suite de zones.")]}


def _diametres(r: Dict) -> Dict:
    t = r["totaux"]
    cols = _cols(COLONNE, ("Ø (mm)", 58, "left"), ("Repères", 52, "left"), ("Longueur (m)", 42, "right"), ("kg/m", 34, "right"), ("Masse (kg)", 38, "right"))
    lignes = [[("lab", str(d["d"]), True), ("lab", _reperes(d["reperes"])), ("num", C.fr(d["longueur"], 2)), ("num", C.fr(d["masse_lineique"], 3)),
               ("num", C.fr(d["masse"], 2))] for d in r["diametres"]]
    vide = [("lab", ""), ("num", ""), ("num", "")]
    lignes += [[("lab", "Total")] + vide + [("num", C.fr(t["masse"], 2))],
               [("lab", f"Majoration {C.nb(t['majoration'])}{C.NBSP}%")] + vide + [("num", C.fr(t["supplement"], 2))],
               [("lab", "Total majoré", True)] + vide + [("num", C.fr(t["masse_majoree"], 2), True)]]
    return {"titre": "Masses par diamètre", "entier": True, "items": [("tab", cols, lignes)]}


def _taux(r: Dict) -> Dict:
    tot = {f["cle"]: f for f in r["totaux"]["formules"]}
    return {"titre": TITRE, "entier": True, "items": [_fx(f) for f in r["beton"]["formules"]] + [_fx(tot["taux"]), _fx(tot["kg_m"])]}


def _donnees(p: Dict) -> List[tuple]:
    rec = p["recouvrements"]
    poutre = [("Section", "b × h", f"{C.nb(p['b'])} × {C.nb(p['h'])}", "cm")]
    poutre += [(EN.LIBELLES_TALON[c].capitalize(), "b × h", f"{C.nb(p[c]['b'])} × {C.nb(p[c]['h'])}", "cm") for c in EN.talons(p["forme"])]
    poutre += [("Longueur", "L", C.metres(p["L"]), "m"), ("Enrobage", "c", C.nb(p["enrobage"]), "cm")]
    return [("POUTRE", poutre),
            ("HYPOTHÈSES", [("Chutes, ligatures", "", C.nb(p["majoration"]), "%"),
                            ("Recouvrements", "", f"{C.nb(rec['k'])}{C.NBSP}Ø au-delà de {T._saisie(rec['l_com'], 'm')}" if rec["actifs"] else "non comptés", ""),
                            ("Acier", RI.tex("ρ_s"), C.saisie(p["rho_acier"]), "kg/m³"), ("Béton", RI.tex("ρ_c"), C.saisie(p["rho_beton"]), "kg/m³")])]


def _titre(p: Dict, i: int) -> str:
    return p.get("nom") or f"Poutre {i + 1}"


def _planche(p: Dict, r: Dict, i: int) -> Dict:
    h_max = H_COUPE if len(r["coupes"]) == 1 else H_COUPES
    elevation, coupes, autres = DT.pour_note(r, LARGE, COLONNE, S.coupe_w, h_max, TEXTE_MINI)
    larges = [{"titre": "Élévation", "items": [("fig", elevation, None, S.hauteur_colonne() - 40.0)]}, _bordereau(p, r)]
    verifs = [v for v in (_diametres(r) if r["diametres"] else None, _taux(r), _zones(r) if r["zones"] else None,
                          {"titre": "Autres coupes", "items": [("fig", c, None, h_max) for c in autres]} if autres else None,
                          _longueurs(r) if r["reperes"] else None) if v]
    for n, v in enumerate(larges + verifs):
        v["num"] = n + 1
    return {"poutre": _titre(p, i), "section": T._dims(p), "acier": f"{TITRE} {C.qte(r['totaux']['taux_majore'], 'kg/m³', 1)}", "etat": "",
            "titre_coupe": "COUPE" if len(r["coupes"]) == 1 else "COUPES", "coupe_h": FI.taille(coupes, S.coupe_w, h_max)[1],
            "dessin": lambda d, x, y, w, h, _s: peindre_svg(d.c, coupes, x, y, w, h, marge=0.0, riche=True), "blocs": _donnees(p),
            "reserve": 26 + 13 * 5, "larges": larges, "verifs": verifs}


# ------------------------------------------------------------------ la note entière
def _recapitulatif(poutres: List[Dict], rs: List[Dict]) -> Dict:
    sn = MO.synthese_note(rs)
    cols = _cols(LARGE, ("Poutre", 130, "left"), ("Section (cm)", 70, "right"), ("Longueur (m)", 60, "right"), ("Béton (m³)", 54, "right"),
                 ("Acier majoré (kg)", 62, "right"), ("Par mètre (kg/m)", 58, "right"), ("Taux (kg/m³)", 54, "right"))
    lignes = [[("lab", _titre(p, i)), ("num", f"{C.nb(p['b'])} × {C.nb(p['h'])}"), ("num", C.metres(p["L"])), ("num", C.fr(r["beton"]["volume"], 3)),
               ("num", C.fr(r["totaux"]["masse_majoree"], 1)), ("num", C.fr(r["totaux"]["kg_m_majore"], 1)), ("num", C.fr(r["totaux"]["taux_majore"], 1), True)]
              for i, (p, r) in enumerate(zip(poutres, rs))]
    return {"poutre": "Récapitulatif", "section": f"{sn['n']} poutres", "acier": f"{TITRE} {C.qte(sn['taux_majore'], 'kg/m³', 1)}", "etat": "",
            "titre_coupe": "NOTE ENTIÈRE",
            "blocs": [("BÉTON", [("Longueur", "", C.metres(sn["longueur"]), "m"), ("Volume", "", C.fr(sn["volume"], 3), "m³")]),
                      ("ACIER", [("Sans majoration", "", C.fr(sn["masse"], 1), "kg"), ("Majoré", "", C.fr(sn["masse_majoree"], 1), "kg")])],
            "larges": [{"num": 1, "titre": "Poutres", "items": [("tab", cols, lignes)]}], "verifs": []}


def sections(etat: Dict) -> List[Dict]:
    poutres = etat.get("poutres") or []
    if not poutres:
        raise ValueError("La note n'a aucune poutre : rien à imprimer.")
    rs = [MO.calculer(p) for p in poutres]
    return ([_recapitulatif(poutres, rs)] if len(rs) > 1 else []) + [_planche(p, r, i) for i, (p, r) in enumerate(zip(poutres, rs))]


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    doc = ndc_data.construire_doc(NCO.infos_doc(NCO.nom_note(infos, etat.get("poutres"), TITRE), infos, TITRE), datetime.today().strftime("%d/%m/%Y"))
    d = S.build(None, sections=sections(etat), doc=dict(doc, titre=TITRE_NOTE))
    if d.warnings:
        raise ValueError("La note ne tient pas sur sa planche (" + " ; ".join(d.warnings) + ") : elle ne sort pas tronquée.")
    return d.octets()


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NCO.fichier(NCO.nom_note(infos, etat.get("poutres"), TITRE), pdf(etat, infos))
