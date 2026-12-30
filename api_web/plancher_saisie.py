# -*- coding: utf-8 -*-
"""Charges sur plancher (api_web/plancher.py) — LE CADRE DONNÉES : les rubriques de la colonne de gauche, de « Plancher »
à « Affichage et note », la liste des cas, et les mots de leurs menus. Rien n'est calculé ici.
"""
import json
from typing import Dict, List, Optional, Sequence, Tuple

from acier.profiles.designation import ecrite
from plancher.charges import bibliotheque as BIB
from plancher.charges import etat as ET
from plancher.charges import methode as MET
from plancher.charges import operations as OP
from plancher.charges import resistances as RS
from plancher.charges.modele import GAMMA_S

from . import commun as C
from . import dessin_plancher as DP

TYPES_COURTS = {"hourdis": "Hourdis", "dalle": "Dalle BA", "predalle": "Prédalle"}
NATURES = [("Rd", "R_d (calcul)"), ("service", "Service")]
SENS = [(1, "Gauche / droite"), (2, "Haut / bas")]
ANGLES = [(0, "0°"), (90, "90°"), (180, "180°"), (270, "270°")]
ORIENT_CHARGE = [("y", "En travers"), ("x", "Sens porteur")]
ORIENT_FIL = [("y", "En travers"), ("x", "Sens porteur")]
TYPES_CHARGE = {"engin": "Engin", "ponctuel": "Étançon", "lineaire": "File d'étais", "surfacique": "Stock"}
TYPES_APPUIS = [("pieds", "Stabilisateurs"), ("roues", "Roues"), ("chenilles", "Chenilles")]
SANS = "Sans répartiteur"


def _cas(etat: Dict) -> Dict:
    return ET.cas_actif(etat)


# l'écriture du champ « Parts C.1 », celle que le champ montre (operations.texte_parts_annexe_c) : la consigne des refus
EXEMPLE_PARTS = OP.texte_parts_annexe_c({0: 0.5, 1: 0.25})


def _canon(x):
    """Les nombres en flottants : le navigateur écrit 45.0 « 45 » (JSON.stringify), l'empreinte ne doit pas le voir."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items()}
    return [_canon(v) for v in x]


def _empreinte(cas: Dict) -> str:
    """L'empreinte de ce qui fonde une proposition : une proposition faite sur un autre état n'est plus montrée."""
    return json.dumps(_canon({k: cas[k] for k in ("plancher", "charges", "repartiteurs", "filieres", "params")}), sort_keys=True,
                      ensure_ascii=False)


def _choix_repartiteur(cas: Dict, ref: str) -> str:
    rp = cas["repartiteurs"].get(ref)
    if not rp:
        return "aucun"
    return f"plateau:{rp['nom']}" if rp["type"] == "plateau" else f"filiere:{rp['id']}"


# ------------------------------------------------------------------ le cadre Données
def _court(nom: str) -> str:
    """Un nom de fiche en bref, sans rien couper : « Tôle acier S235 · 600 × 600 × 20 » → « Tôle 600 × 600 × 20 » (un nom long se
    replie à l'écran)."""
    morceaux = [m.strip() for m in str(nom).split(" · ")]
    if len(morceaux) > 1 and any(ch.isdigit() for ch in morceaux[1]):
        return f"{morceaux[0].split()[0]} {morceaux[1]}"
    return morceaux[0]


def _num(chemin, valeur, unite: str = "", dec: int = 6, **k) -> str:
    return C.num(chemin, valeur, unite, dec=dec, **k)


def _bouton(chemin: Sequence, texte: str, icone: str = "plus", valeur: str = "1") -> str:
    """Un bouton d'action du cadre Données (ajouter, poser, enregistrer…) : il envoie ``valeur`` au chemin."""
    return (f'<button type="button" class="addrow" data-chemin="{C._attr_chemin(chemin)}" data-valeur="{C.esc(valeur)}">'
            f'{C.icon(icone)}{texte}</button>')


def _mini_bouton(chemin: Sequence, icone: str, titre: str) -> str:
    return (f'<button type="button" class="moins" data-chemin="{C._attr_chemin(chemin)}" data-valeur="1" title="{C.esc(titre)}">'
            f'{C.icon(icone)}</button>')


def _trio(*cellules: Tuple[str, str]) -> str:
    """Deux ou trois champs côte à côte, chacun avec son petit libellé au-dessus."""
    return '<div class="trio">' + "".join(f"<label><span>{lab}</span>{champ}</label>" for lab, champ in cellules) + "</div>"


def _grp(titre: str, aide: str = "") -> str:
    """Un titre de groupe dans une rubrique ; son aide (du TEXTE) au survol de ⓘ, plus en paragraphe."""
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<div class="grp">{titre}{a}</div>'


def _sec_plancher(cas: Dict) -> str:
    pl = cas["plancher"]
    L = C.ligne
    return (L("Plancher", C.segments(["plancher", "type"], pl["type"], [("hourdis", "Hourdis"), ("dalle", "Dalle"), ("predalle", "Prédalle")]), full=True)
            + L("Appuis A–B", C.segments(["plancher", "sens"], pl["sens"], SENS), full=True)
            + L("portée", _num(["plancher", "L"], pl["L"], "m", mini=0.5, nd=2), "L", "Entre les appuis A et B ; deux appuis simples, sans continuité.")
            + L("présentes", _num(["plancher", "q_presentes"], pl["q_presentes"], "kN/m²", mini=0), "q",
                "Charges présentes : stocks, personnel… (EN 1991-1-6 §4.11), en plus du poids propre."))


def _sec_hourdis(etat: Dict, cas: Dict) -> str:
    h = cas["plancher"]["hourdis"]
    L = C.ligne
    types = ET.types_hourdis(etat)
    cur = h.get("type_cat")
    groupes = ET.groupes_types_hourdis(etat)
    if cur not in types:
        groupes = [(None, [cur])] + groupes
    s = (L("Type", C.choix_groupes(["plancher", "hourdis", "type_cat"], cur, groupes), full=True,
           aide="Le catalogue d'un fabricant (Ergon 2018 : valeurs de calcul par élément), la fiche générique ou une fiche de ce "
                "fichier : ses valeurs se recopient ci-dessous et restent modifiables.")
         + '<div class="grp">Éléments</div>'
         + L("nombre d'éléments", _num(["plancher", "hourdis", "n_elements"], h["n_elements"], "", entier=True, mini=1), "n")
         + L("largeur d'élément", _num(["plancher", "hourdis", "b_element"], h["b_element"], "m", nd=2), "b")
         + L("hauteur", _num(["plancher", "hourdis", "h"], h["h"], "m"), "h")
         + L("poids propre", _num(["plancher", "hourdis", "g"], h["g"], "kN/m²"), "g")
         + L("État", C.segments(["plancher", "hourdis", "etat"], h["etat"], list(OP.ETATS_H.items())), full=True)
         + '<div class="grp">Résistances par élément</div>'
         + L("Nature", C.segments(["plancher", "hourdis", "nature"], h["nature"], NATURES), full=True,
             aide="Rd : valeurs de CALCUL du catalogue, efforts à l'ELU γG·G + γQ·Q ; service : valeurs ADMISSIBLES, coefficients 1 "
                  ".")
         + L("moment résistant", _num(["plancher", "hourdis", "M_Rd"], h["M_Rd"], "kN·m", mini=0), "M<sub>Rd</sub>")
         + L("tranchant résistant", _num(["plancher", "hourdis", "V_Rd"], h["V_Rd"], "kN", mini=0), "V<sub>Rd</sub>"))
    if not (h["M_Rd"] or 0) > 0 or not (h["V_Rd"] or 0) > 0:
        s += C.aide("<b>À renseigner</b> depuis la fiche du fabricant : sans M<sub>Rd</sub> et V<sub>Rd</sub>, aucune vérification.")
    s += (L("inertie", _num(["plancher", "hourdis", "I"], h["I"], "m⁴", dec=10), "I",
            "Inertie du fabricant ; vide : estimation nommée 0,6·b·h³/12, raideur relative sous une filière seulement.")
          + L("pression locale", _num(["plancher", "hourdis", "p_loc_adm"], h["p_loc_adm"], "N/mm²"), "p<sub>adm</sub>",
              "Pression locale admissible sur la membrure, du fabricant ; vide : non renseignée.")
          + L("fissuration", _num(["plancher", "hourdis", "M_cr"], h["M_cr"], "kN·m"), "M<sub>cr</sub>",
              "Moment de fissuration du fabricant : ligne d'information, et début de la zone fissurée ; vide : "
              f"{C.nb(RS.PART_M_FISSURE)}·M_Rd.")
          + '<div class="grp">Couche de compression</div>'
          + C.case(["plancher", "hourdis", "chape", "oui"], h["chape"]["oui"], "Couche de compression"))
    if h["chape"]["oui"]:
        ch = h["chape"]
        s += (L("épaisseur", _num(["plancher", "hourdis", "chape", "epaisseur"], ch["epaisseur"], "m"), "e")
              + L("résistance à l'âge", _num(["plancher", "hourdis", "chape", "fck_t"], ch["fck_t"], "MPa"), "f<sub>ck</sub>(t)",
                  "Résistance du béton de la chape à l'âge du calcul (voir « Âge du béton »).")
              + C.case(["plancher", "hourdis", "chape", "collaborante"], ch["collaborante"], "Chape collaborante (surface rugueuse, joints remplis)")
              + L("classe exigée", _num(["plancher", "hourdis", "chape", "fck_exigee"], ch["fck_exigee"], "MPa"), "f<sub>ck,ex</sub>",
                  "Classe que le fabricant exige pour ses valeurs avec chape ; vide : inconnue → valeurs nues.")
              + L("épaisseur exigée", _num(["plancher", "hourdis", "e_chape"], h["e_chape"], "m"), "e<sub>ex</sub>",
                  "Épaisseur de chape des valeurs avec chape du fabricant (Ergon : 50 mm) : plus mince, valeurs nues ; "
                  "vide : non précisée.")
              + L("M<sub>Rd</sub> avec chape", _num(["plancher", "hourdis", "M_Rd_chape"], h["M_Rd_chape"], "kN·m"), "")
              + L("V<sub>Rd</sub> avec chape", _num(["plancher", "hourdis", "V_Rd_chape"], h["V_Rd_chape"], "kN"), ""))
    actif = h["etat"] in ("clavetes", "chapes") and bool(h["parts_annexe_C"])
    etat_parts = "Répartition <b>active</b>." if actif else ("Hourdis posés : la répartition ne s'applique pas." if h["parts_annexe_C"] else "")
    s += ('<div class="grp">Répartition entre éléments</div>'
          + L("Parts C.1", C.texte(["plancher", "hourdis", "parts_annexe_C"], OP.texte_parts_annexe_c(h["parts_annexe_C"]), EXEMPLE_PARTS),
              full=True, aide="Figure C.1 de l'EN 1168 transcrite par le bureau : « 0 » l'élément chargé, « 1 » chaque premier voisin… ; "
                              "vide : l'élément chargé porte tout.")
          + (C.aide(etat_parts) if etat_parts else "")
          + L("Source", C.texte_long(["plancher", "hourdis", "source"], h["source"], "fiche, date, page"), full=True)
          + '<div class="grp">Garder comme fiche</div>'
          + L("Nom", C.texte(["note", "nom_fiche_hourdis"], etat["site"]["nom_fiche_hourdis"], "ex. SP 200 · fiche 2026"), full=True)
          + _bouton(["note", "fiche_hourdis", "enregistrer"], "Garder ces valeurs comme fiche du catalogue", "file-plus-2"))
    return s


def _sec_dalle(cas: Dict) -> str:
    t = cas["plancher"]["type"]
    d = cas["plancher"][t]
    L = C.ligne
    b = ["plancher", t]
    s = (L("Béton", C.choix(b + ["beton"], d["beton"], [(k, k) for k in RS.BETON]), full=True)
         + L("épaisseur", _num(b + ["h"], d["h"], "m"), "h")
         + L("hauteur utile", _num(b + ["d"], d["d"], "m"), "d")
         + L("armatures", _num(b + ["As_inf"], d["As_inf"], "mm²/m", mini=0), "A<sub>s</sub>", "Dans le sens porteur.")
         + L("limite élastique", _num(b + ["fyk"], d["fyk"], "MPa"), "f<sub>yk</sub>", "μ de B500 sauf f_yk = 400 (μ de B400).")
         + L("coefficient acier", _num(b + ["gamma_s"], d["gamma_s"], ""), "γ<sub>s</sub>",
             f"f_yd = f_yk / γ_s, {C.nb(GAMMA_S)} pour des moments de service, comme aux Dalles et aux Poutres ; le 1,15 de l'EN 1992-1-1 vaut à l'ELU.")
         + L("résistance à l'âge", _num(b + ["fck_t"], d["fck_t"], "MPa"), "f<sub>ck</sub>(t)",
             "Résistance à l'âge du calcul : la classe retenue est arrondie vers le bas ; vide : la classe saisie.")
         + L("revêtement", _num(b + ["h1"], d["h1"], "m", mini=0), "h<sub>1</sub>",
             "Revêtement adhérent qui diffuse la charge (t_y = b + 2·h_1 + h) ; son poids est compté (25 kN/m³). "
             "Un revêtement qui ne diffuse pas : h_1 = 0, son poids en charges présentes.")
         + L("largeur du plancher", _num(b + ["largeur"], d["largeur"], "m", mini=0.5, nd=2), "B")
         + C.case(b + ["armature_transversale_ok"], d["armature_transversale_ok"], "Armature transversale ≥ 20 % (largeur efficace)"))
    if t == "predalle":
        s += ('<div class="grp">Prédalle</div>'
              + L("largeur de prédalle", _num(b + ["b_predalle"], d["b_predalle"], "m", nd=2), "b<sub>p</sub>")
              + C.case(b + ["joints_armes"], d["joints_armes"], "Joints armés (treillis de chape continu)")
              + C.case(b + ["chape_durcie"], d["chape_durcie"], "Chape durcie (sinon : pas de calcul)")
              + L("entraxe des étais", _num(b + ["portee_etayee"], d["portee_etayee"], "m", nd=2), "L<sub>ét</sub>",
                  "Étais en place : la portée de calcul est l'entraxe des étais, de l'appui A au premier étai ; une charge "
                  "au-delà est refusée (vérifier chaque travée à part) ; report sur l'étage inférieur non modélisé ; "
                  "vide : sans étais."))
    return s


def nom_element(nom: str) -> str:
    """Le nom d'un élément répartiteur tel que l'écran l'écrit (lot DH, étape 4, Traitement — constat de relecture
    « gardes » 4, K4.7) : un profilé du catalogue par ``designation.ecrite`` (« IPE 750×134 » ; la CLÉ reste la valeur des
    menus et de l'état), tout autre nom tel que saisi (``ecrite`` ne reçoit qu'un nom de profilé)."""
    return ecrite(nom) if nom in BIB.profils() else nom


def _options_repartiteur(etat: Dict, cas: Dict, ref: str) -> List[Tuple[str, str]]:
    dispo = ET.repartiteurs_disponibles(etat)
    opts = [("aucun", SANS)] + [(f"plateau:{n}", _court(n).replace(" × ", "×")) for n, d in dispo.items() if d.get("type") == "plateau"]
    opts += [(f"filiere:{f['id']}", f"{f['id']} · {nom_element(f['nom'])}") for f in cas.get("filieres", [])]
    opts.append(("filiere:nouvelle", "+ filière HEB 140"))
    cur = _choix_repartiteur(cas, ref)
    if cur not in [k for k, _ in opts]:
        opts.insert(1, (cur, cur.split(":", 1)[1]))
    return opts


def _ligne_appui(etat: Dict, cas: Dict, k: int, ref: str, nom: str, champ_P: str, dyn: str) -> str:
    """Un appui : son nom, sa charge, son répartiteur (et le décalage du plateau), « idem » pour un engin."""
    rp = cas["repartiteurs"].get(ref)
    idem = _mini_bouton(["appuis", k, "idem"], "copy", "Même répartiteur sous tous les appuis de l'engin") if "." in ref and not ref.startswith(("T", "F", "S")) else '<span class="moins"></span>'
    out = (f'<div class="lit"><span title="{C.esc(ref)}">{C.esc(nom)}</span>{champ_P}'
           f'{C.choix(["appuis", k, "repartiteur"], _choix_repartiteur(cas, ref), _options_repartiteur(etat, cas, ref))}{idem}</div>')
    if dyn:
        out += f'<div class="hint chp-dyn">{dyn}</div>'
    if rp and rp["type"] == "plateau":
        out += (f'<div class="lit chp-dec" title="Décalage du plateau par rapport à l\'appui"><span>Δx</span>{_num(["appuis", k, "dx"], rp.get("dx", 0.0), "m")}'
                f'<span>Δy</span>{_num(["appuis", k, "dy"], rp.get("dy", 0.0), "m")}</div>')
    return out


def _sec_charges(etat: Dict, cas: Dict, index: Optional[Dict]) -> str:
    gabs = ET.gabarits(etat)
    refs = list(index["empreintes"]) if index else []
    cartes = ""
    for i, c in enumerate(cas["charges"]):
        t = c["type"]
        actions = (_mini_bouton(["charges", i, "dupliquer"], "copy", "Copier (décalée de 1 m)")
                   + _mini_bouton(["charges", i, "-"], "x", "Retirer cette charge"))
        if t == "engin":
            g = gabs[c["gabarit"]]
            tot = sum(float((c.get("P") or {}).get(a["nom"], a.get("P", 0.0)) or 0.0) for a in g["appuis"])
            titre = C.esc(g["nom"].split(" · ")[0].split(" (")[0]) + f' <small class="chp-tot">· {C.fr(tot, 0)}{C.NBSP}kN</small>'
            corps = _trio(("x", _num(["charges", i, "x"], c["x"], "m", dec=3, nd=2)), ("y", _num(["charges", i, "y"], c["y"], "m", dec=3, nd=2)),
                          ("rotation", C.choix(["charges", i, "angle"], int(c.get("angle", 0)), ANGLES)))
            corps += '<div class="chp-tete"><span></span><span>charge</span><span>répartiteur</span></div>'
            for j, ap in enumerate(g["appuis"]):
                ref = f"{c['ref']}.{ap['nom']}"
                P = float((c.get("P") or {}).get(ap["nom"], ap.get("P", 0.0)) or 0.0)
                phi = float(ap.get("phi", 1.0))
                dyn = f"φ = {C.saisie(phi, 2)} : P·φ = {C.fr(P * phi, 1)} kN" if phi != 1.0 else ""
                if ref in refs:
                    corps += _ligne_appui(etat, cas, refs.index(ref), ref, ap["nom"], _num(["charges", i, "P", j], P, "kN"), dyn)
                else:
                    corps += f'<div class="lit"><span>{C.esc(ap["nom"])}</span>{_num(["charges", i, "P", j], P, "kN")}<span></span><span></span></div>'
            src = (g.get("source") or "").strip()
            if any(not ((c.get("P") or {}).get(a["nom"], a.get("P", 0.0)) or 0) > 0 for a in g["appuis"]):
                corps += C.aide("<b>Charge par appui à saisir</b> : tableau de stabilité du constructeur, pour l'opération prévue.")
            if src:
                corps += f'<div class="hint chp-src-eng" title="{C.esc(src)}">{C.esc(src)}</div>'
        elif t == "ponctuel":
            titre = "Étançon"
            corps = _trio(("x", _num(["charges", i, "x"], c["x"], "m", dec=3, nd=2)), ("y", _num(["charges", i, "y"], c["y"], "m", dec=3, nd=2)),
                          ("charge P", _num(["charges", i, "P"], c["P"], "kN")))
            corps += _trio(("semelle a", _num(["charges", i, "a"], c["a"] * 1e3, "mm")), ("semelle b", _num(["charges", i, "b"], c["b"] * 1e3, "mm")))
            if c["ref"] in refs:
                corps += ('<div class="chp-tete"><span></span><span></span><span>répartiteur</span></div>'
                          + _ligne_appui(etat, cas, refs.index(c["ref"]), c["ref"], c["ref"], "<span></span>", ""))
        elif t == "lineaire":
            titre = "File d'étais"
            corps = _trio(("x (centre)", _num(["charges", i, "x"], c["x"], "m", dec=3, nd=2)), ("y (centre)", _num(["charges", i, "y"], c["y"], "m", dec=3, nd=2)),
                          ("charge p", _num(["charges", i, "p"], c["p"], "kN/m")))
            corps += _trio(("longueur", _num(["charges", i, "longueur"], c["longueur"], "m", nd=2)),
                           ("orientation", C.choix(["charges", i, "orientation"], c.get("orientation", "y"), ORIENT_CHARGE)))
            corps += C.aide(f"Largeur de contact {C.saisie(c['largeur'] * 1e3)} mm ; découpée en charges de 0,25 m au plus.")
        else:
            titre = "Stock"
            corps = _trio(("x (coin)", _num(["charges", i, "x0"], c["x0"], "m", dec=3, nd=2)), ("y (coin)", _num(["charges", i, "y0"], c["y0"], "m", dec=3, nd=2)),
                          ("charge q", _num(["charges", i, "q"], c["q"], "kN/m²")))
            corps += _trio(("longueur (x)", _num(["charges", i, "lx"], c["lx"], "m", nd=2)), ("largeur (y)", _num(["charges", i, "ly"], c["ly"], "m", nd=2)))
        cartes += (f'<div class="secard"><div class="sh2"><span class="indice">{C.esc(c["ref"])}</span><span class="chp-tt">{titre}</span>'
                   f'<span class="chp-act">{actions}</span></div>{corps}</div>')
    vide = C.aide("Aucune charge : poser un engin depuis la bibliothèque (section 5), ou un étançon, une file d'étais, un stock.") if not cas["charges"] else ""
    return (vide + f'<div class="secards">{cartes}</div>'
            + '<div class="chp-ajouts">' + _bouton(["charges", "+"], "Étançon", valeur="ponctuel")
            + _bouton(["charges", "+"], "File d'étais", valeur="lineaire") + _bouton(["charges", "+"], "Stock", valeur="surfacique") + "</div>"
            + C.aide("Positions en m dans le repère du plan : x le long de la portée depuis l'appui A, y en travers depuis le bord haut. "
                     "Charges en valeurs de service."))


def _sec_repartiteurs(etat: Dict, cas: Dict, calc: Dict) -> str:
    L = C.ligne
    index = calc.get("index")
    refs = list(index["empreintes"]) if index else []
    res = calc.get("res") or {}
    s = ""
    prop = cas["site"].get("proposition")
    frais = prop if prop and prop.get("empreinte") == _empreinte(cas) else None
    if frais or (res.get("statut") == "nok" and OP.groupes_en_defaut(cas, res, calc["plancher"], index)):
        s += _bouton(["proposition", "+"], "Proposer une filière sous les appuis en défaut", "sparkles")
        if frais:
            s += C.aide(C.esc(OP.phrase_proposition(frais)))
            if frais["trouve"]:
                s += _bouton(["proposition", "appliquer"], "Appliquer la proposition", "check")
    if not refs:
        s += C.aide("Posez d'abord un engin ou un étançon (section 3) : les plateaux et les filières se placent sous leurs appuis.")
    else:
        s += C.aide("Le plateau ou la filière de chaque appui se choisit dans sa carte (section 3), ou dans le résultat, ligne par "
                    "ligne, avec le taux de chaque choix.")
    dispo = ET.repartiteurs_disponibles(etat)
    noms_fil = [n for n, d in dispo.items() if d.get("type") == "filiere"]
    cartes = ""
    for i, f in enumerate(cas.get("filieres", [])):
        opts = [(n, nom_element(n)) for n in noms_fil] + ([] if f["nom"] in noms_fil else [(f["nom"], nom_element(f["nom"]))])
        portes = "".join(C.case(["filieres", i, "porte", k], (cas["repartiteurs"].get(r) or {}).get("id") == f["id"], C.esc(r))
                         for k, r in enumerate(refs))
        d = dispo.get(f["nom"], {})
        cartes += (f'<div class="secard"><div class="sh2"><span class="indice">{C.esc(f["id"])}</span><span class="chp-tt">Filière · {C.esc(nom_element(f["nom"]))}</span>'
                   f'<span class="chp-act">{_mini_bouton(["filieres", i, "-"], "x", "Retirer cette filière")}</span></div>'
                   + L("Élément", C.choix(["filieres", i, "nom"], f["nom"], opts), full=True)
                   + _trio(("x (centre)", _num(["filieres", i, "x"], f["x"], "m", dec=3, nd=2)), ("y (centre)", _num(["filieres", i, "y"], f["y"], "m", dec=3, nd=2)),
                           ("longueur", _num(["filieres", i, "longueur"], f["longueur"], "m", mini=0.1, nd=2)))
                   + L("Orientation", C.segments(["filieres", i, "orientation"], f.get("orientation", "y"), ORIENT_FIL), full=True)
                   + (f'<div class="chp-portes"><span>appuis portés</span>{portes}</div>' if refs else "")
                   + C.aide(C.esc(f"{d.get('origine', '')} · {(d.get('source') or '')[:140]}")) + "</div>")
    if cartes:
        s += f'<div class="secards">{cartes}</div>'
    return s


def _sec_bibliotheque(etat: Dict) -> str:
    L = C.ligne
    lignes = ""
    for nom, g in ET.gabarits(etat).items():
        src = (g.get("source") or "").strip()
        lignes += (f'<div class="chp-eng"><span class="chp-pic">{DP.pictogramme(g)}</span><span class="chp-eng-t"><b>{C.esc(nom.split(" · ")[0])}</b>'
                   f'<span>{C.esc(" · ".join(nom.split(" · ")[1:]) or g.get("type_appuis", ""))}</span>'
                   f'<small>{C.esc(src)}</small></span>'
                   f'{_bouton(["charges", "+engin"], "Poser", valeur=nom)}</div>')
    fe = etat["site"]["fiche_engin"]
    tete = '<div class="chp-ap chp-ap-h"><span>appui</span><span>dx (m)</span><span>dy (m)</span><span></span><span>a (m)</span><span>b (m)</span><span>P (kN)</span><span>φ</span></div>'
    rangs = ""
    for j, a in enumerate(fe["appuis"]):
        b = ["note", "fiche_engin", "appuis", j]
        rangs += (f'<div class="chp-ap">{C.texte(b + ["nom"], a["nom"], "nom")}{_num(b + ["dx"], a["dx"], "")}{_num(b + ["dy"], a["dy"], "")}'
                  f'{_mini_bouton(b + ["-"], "x", "Retirer cet appui")}{_num(b + ["a"], a["a"], "")}{_num(b + ["b"], a["b"], "")}'
                  f'{_num(b + ["P"], a["P"], "")}{_num(b + ["phi"], a["phi"], "")}</div>')
    fr_ = etat["site"]["fiche_rep"]
    plateau = fr_["type"] == "plateau"
    rep = (L("Type", C.segments(["note", "fiche_rep", "type"], fr_["type"], [("plateau", "Plateau sous un appui"), ("filiere", "Filière")]), full=True)
           + L("Nom", C.texte(["note", "fiche_rep", "nom"], fr_["nom"], "ex. azobé 800 × 800 × 80"), full=True)
           + L("Matériau", C.choix(["note", "fiche_rep", "materiau"], fr_["materiau"], [(m, m) for m in OP.MATERIAUX]), full=True)
           + (C.case(["note", "fiche_rep", "rigide_declare"], fr_["rigide_declare"], "Plaque déclarée rigide par le fournisseur") if plateau else "")
           + (L("pression admissible", _num(["note", "fiche_rep", "p_adm_declare"], fr_["p_adm_declare"], "N/mm²"), "p<sub>adm</sub>",
                "Pression admissible sous la plaque, publiée par le fournisseur ; vide : la plaque n'est pas vérifiée.")
              if plateau and fr_["rigide_declare"] else
              L("résistance", _num(["note", "fiche_rep", "f"], fr_["f"], "MPa", mini=0), "f",
                "f_y/γ_M0 (acier) ou f_m,d (bois, OSB) ; 0 : f_y de la nuance (S235, S355) à l'épaisseur de l'élément (tableau 3.3 ANB), sinon à renseigner — sans elle, l'élément ne se calcule pas."))
           + L("module d'Young", _num(["note", "fiche_rep", "E"], fr_["E"], "MPa"), "E", "Suit le matériau ; OSB, « Autre » : à saisir pour une filière "
               "(sa raideur EI partage la charge) ; plateau : sans effet.")
           + L("masse", _num(["note", "fiche_rep", "masse"], fr_["masse"], "kg" if plateau else "kg/m", mini=0), "")
           + (L("dimension A", _num(["note", "fiche_rep", "A"], fr_["A"], "mm"), "A") + L("dimension B", _num(["note", "fiche_rep", "B"], fr_["B"], "mm"), "B")
              + L("épaisseur", _num(["note", "fiche_rep", "t"], fr_["t"], "mm"), "t") if plateau else
              L("Section", C.choix(["note", "fiche_rep", "profil"], fr_["profil"], [(OP.RECTANGLE, "Rectangle b × h sur champ")]
                                     # (lot DH, étape 4, Traitement — constat de relecture « gardes » 4, K4.7) l'option écrit la
                                     # désignation (« IPE 750×134 », ``designation.ecrite``), la valeur garde la CLÉ du catalogue
                                     + [(n, ecrite(n)) for n in BIB.profils()]), full=True)
              + (L("largeur", _num(["note", "fiche_rep", "A"], fr_["A"], "mm"), "b") + L("hauteur sur champ", _num(["note", "fiche_rep", "B"], fr_["B"], "mm"), "h")
                 if fr_["profil"] == OP.RECTANGLE else ""))
           + L("Source", C.texte_long(["note", "fiche_rep", "source"], fr_["source"], "fiche, norme, date"), full=True)
           + _bouton(["note", "fiche_rep", "enregistrer"], "Enregistrer l'élément", "file-plus-2"))
    return (f'<div class="chp-lib">{lignes}</div>'
            + '<div class="grp">Nouvelle fiche d\'engin</div>'
            + L("Nom", C.texte(["note", "fiche_engin", "nom"], fe["nom"], "modèle, constructeur"), full=True)
            # (un menu, et non trois boutons : « Stabilisateurs » y était coupé dans la colonne compacte d'une tablette —
            # mesuré dans le navigateur le 12/11/2026)
            + L("Appuis", C.choix(["note", "fiche_engin", "type_appuis"], fe["type_appuis"], TYPES_APPUIS), full=True)
            + _trio(("longueur châssis", _num(["note", "fiche_engin", "longueur"], fe["longueur"], "m", nd=2)),
                    ("largeur châssis", _num(["note", "fiche_engin", "largeur"], fe["largeur"], "m", nd=2)),
                    ("flèche (projection)", _num(["note", "fiche_engin", "fleche"], fe["fleche"], "m", nd=2)))
            + C.aide("Appuis : position depuis le centre (x vers l'avant, y vers la gauche), empreinte, charge maximale, φ.")
            + tete + rangs + _bouton(["note", "fiche_engin", "appuis", "+"], "Ajouter un appui")
            + L("Source", C.texte_long(["note", "fiche_engin", "source"], fe["source"], "document, date, page"), full=True)
            + _bouton(["note", "fiche_engin", "enregistrer"], "Enregistrer la fiche", "file-plus-2")
            + '<div class="grp">Nouvel élément de répartition</div>' + rep
            + C.aide("Les fiches ajoutées voyagent avec la note (fichier .stab)."))


def _sec_hypotheses(cas: Dict, calc: Dict) -> str:
    pr = cas["params"]
    L = C.ligne
    s = (L("coefficient sur G", _num(["params", "gamma_G"], pr["gamma_G"], ""), "γ<sub>G</sub>", "Poids propres (hourdis, chape, dalle) : 1,35 à l'ELU.")
         + L("coefficient sur Q", _num(["params", "gamma_Q"], pr["gamma_Q"], ""), "γ<sub>Q</sub>",
             "Charges présentes, engins × φ, étais, stocks : 1,5 à l'ELU ; aussi sur les effets locaux, la filière et le plateau.")
         + L("part du tranchant", _num(["params", "part_tranchant_element"], pr["part_tranchant_element"], ""), "",
             "Part de la réaction d'une charge concentrée gardée par l'élément chargé : 1 = sans partage par les joints, prudent ; "
             "l'annexe C de l'EN 1168 répartit la flexion, pas le tranchant près de l'appui.")
         + L("k du Heft 240", _num(["params", "k_flexion_heft240"], pr["k_flexion_heft240"], ""), "k",
             "Largeur efficace en flexion b_m = t_y + k·x·(1 − x/l) ; vide : non transcrit, b_m = t_y.")
         + L("résistance du joint", _num(["params", "joint_adm_kN_m"], pr["joint_adm_kN_m"], "kN/m"), "",
             "Joint longitudinal des hourdis ; vide : non vérifié.")
         + L("longueur de joint", _num(["params", "joint_longueur_m"], pr["joint_longueur_m"], "m"), "", "Longueur de joint mobilisée ; vide : non vérifié.")
         + L("coefficient α<sub>cc</sub>", _num(["params", "alpha_cc"], pr["alpha_cc"], ""), "", "Effets locaux EN 1992-1-1 (ANB à confirmer)."))
    p = calc.get("params")
    if p is not None:
        s += C.aide(f"ELU quand la résistance est une valeur de calcul : γ<sub>G</sub> {C.nb(p.gamma_G)} sur les poids propres, γ<sub>Q</sub> "
                    f"{C.nb(p.gamma_Q)} sur les charges de chantier (coefficients 1 avec une valeur admissible de service) · tranchant : "
                    f"{_pc100(p.part_tranchant_element)} de la réaction d'une charge concentrée sur l'élément chargé · "
                    + ("k Heft 240 transcrit" if p.k_flexion_heft240 is not None else "b<sub>m</sub> = t<sub>y</sub> (k à transcrire)"))
    for h in (calc.get("res") or {}).get("hypotheses", []):
        s += C.aide("• " + _html(h, calc.get("noms", ())))
    return s


# ce que dit l'écran à la place des anciens champs « Identification » (09/11/2026) — écrit ici depuis le 23/12/2026 : le texte
# de api_web/note_cas.py portait un repère de l'outil (« comme pour tous les modules : une seule source »), et ce fichier-là ne
# se touche pas à cette étape
AIDE_IDENTIFICATION = "Le nom, le chantier, l'indice et la date imprimés sont ceux de cette note du site."


def _sec_affichage(etat: Dict, cas: Dict, calc: Dict) -> str:
    L = C.ligne
    o = cas["options"]
    index = calc.get("index")
    refs = list(index["empreintes"]) if index else []
    s = ('<div class="grp">Plan</div>' + C.case(["options", "cotes"], o["cotes"], "Cotes")
         + C.case(["options", "aires"], o["aires"], "Aires efficaces sous les plateaux") + C.case(["options", "taux"], o["taux"], "Taux par élément"))
    if refs:
        s += L("Coupe sous", C.choix(["selection"], _appui_coupe(cas, refs), [(f"rep:{r}", r) for r in refs]), full=True)
    engins = [c["ref"] for c in cas["charges"] if c["type"] == "engin"]
    if engins:
        s += L("Engin balayé", C.choix(["site", "balaye"], _balaye(cas), [(r, r) for r in engins]), full=True)
    return s + _grp("Identification de la note PDF", AIDE_IDENTIFICATION)


def _appui_coupe(cas: Dict, refs: List[str]) -> str:
    sel = cas.get("selection") or ""
    r = sel.split(":", 1)[1] if sel.startswith("rep:") else None
    return f"rep:{r if r in refs else refs[0]}"


def _balaye(cas: Dict) -> Optional[str]:
    engins = [c["ref"] for c in cas["charges"] if c["type"] == "engin"]
    b = cas["site"].get("balaye")
    return b if b in engins else (engins[0] if engins else None)


def formulaire(etat: Dict, calc: Dict) -> str:
    """Les sept rubriques du cas ouvert, aux mêmes numéros qu'avant (les messages du moteur y renvoient) : la première
    seule ouverte — plus « Répartiteurs » quand le cas est non conforme (la proposition de filière y est), et
    « Bibliothèque et fiches » tant qu'aucune charge n'est posée (on y prend l'engin) ; « Hypothèses » et « Affichage et
    note » sont secondaires. Le nom du cas se modifie sur sa ligne, en tête de la colonne."""
    cas = _cas(etat)
    pl = cas["plancher"]
    res = calc.get("res") or {}
    n = len(cas["charges"])
    t = pl["type"]
    if t == "hourdis":
        h = pl["hourdis"]
        s2 = C.section(2, "Hourdis", f"{C.esc(_court(h['type_cat']))} · M<sub>Rd</sub> {C.nb(h['M_Rd'])} · V<sub>Rd</sub> {C.nb(h['V_Rd'])}",
                       _sec_hourdis(etat, cas), False, "ho")
    else:
        d = pl[t]
        s2 = C.section(2, TYPES_COURTS[t], f"{C.esc(d['beton'])} · h {C.saisie(d['h'] * 1e3)} mm · A<sub>s</sub> {C.saisie(d['As_inf'])} mm²/m",
                       _sec_dalle(cas), False, "da")
    nf = len(cas.get("filieres", []))
    np_ = sum(1 for r in cas["repartiteurs"].values() if r["type"] == "plateau")
    gabs = ET.gabarits(etat)
    p = calc.get("params")
    return (C.section(1, "Plancher", C.esc(OP.resume_plancher(cas)), _sec_plancher(cas), True, "pl")
            + s2
            + C.section(3, "Charges", f"{C.compte(n, 'objet')} · {OP.fmt(OP.total_charges(cas), 0)} kN d'engins et d'étançons" if n else "aucune",
                        _sec_charges(etat, cas, calc.get("index")), False, "ch")
            + C.section(4, "Répartiteurs", " · ".join([C.compte(np_, "plateau", "plateaux")] * bool(np_) + [C.compte(nf, "filière")] * bool(nf)) or "aucun", _sec_repartiteurs(etat, cas, calc), res.get("statut") == "nok", "re")
            + C.section(5, "Bibliothèque et fiches", " · ".join([C.compte(len(gabs), "engin")] + [C.compte(nr, "fiche", "fiches") + " de répartiteur" for nr in [len(etat["fiches"]["repartiteurs"])] if nr]),
                        _sec_bibliotheque(etat), not cas["charges"], "bi")
            + C.section(6, "Hypothèses", (f"γ<sub>G</sub> {C.nb(p.gamma_G)} · γ<sub>Q</sub> {C.nb(p.gamma_Q)} · tranchant {_pc100(p.part_tranchant_element)}"
                                          if p is not None else ""), _sec_hypotheses(cas, calc), False, "hy", secondaire=True)
            + C.section(7, "Affichage et note", "plan, coupe, balayage, identification", _sec_affichage(etat, cas, calc), False, "af",
                        secondaire=True))


def _dims(c: Dict) -> str:
    """« · Hourdis · 6,00 m » : ce qu'on lit d'un cas dans la liste de la note (HTML)."""
    pl = c["plancher"]
    return f"· {TYPES_COURTS[pl['type']]} · {C.saisie(pl['L'], 2, 3)}{C.NBSP}m"


def _pc100(x: float) -> str:
    """Une part écrite en pour cent à la française : 1 → « 100 % », 0,7 → « 70 % »."""
    return f"{C.fr(x * 100, 0)}{C.NBSP}%"


# ------------------------------------------------------------------ le cadre Résultat


def _txt(s: str) -> str:
    """Un texte du moteur écrit à la française pour l'écran : « y = 3.74 m » → « y = 3,74 m », « 70% » → « 70 % » (les
    références « E1.P2 » ne sont pas touchées) — ``methode.a_la_francaise``, la même que la note PDF."""
    return MET.a_la_francaise(s)


def _html(s: str, noms=()) -> str:
    """``_txt`` posé dans la page, ses symboles indexés (« γG = 1,35 » : γ<sub>G</sub>) — étape 5 du lot DH : le même symbole ne
    se lit pas de deux façons sur l'écran. ``noms`` : les noms de fiches que la phrase peut citer (``_noms_fiches``), écrits tels quels."""
    return C.phrase(_txt(s), noms=noms)
