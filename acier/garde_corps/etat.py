# -*- coding: utf-8 -*-
"""L'état d'une étude de garde-corps : des cas (type, géométrie, charges, sections,
remplissage, fixation, méthode), la VÉRIFICATION complète d'un cas, la bibliothèque des
candidats pour chaque élément, le fichier JSON. Une seule source : l'écran du site
(``api_web/garde_corps.py``) tient ce dictionnaire.

Un cas :
- ``type`` : le type de garde-corps du menu (``types.py``) — il fixe le système et le remplissage ;
- ``geometrie`` : système (montants verticaux | lisse ancrée au mur), forme en plan (droit, L,
  U), hauteur H de la main courante au-dessus de la fixation, tronçons (longueur + entraxe
  maximal, ou entraxes saisis), extrémités ;
- ``charges`` : les quatre charges nommées (``charges.py``), cas distincts ou cumul ;
- ``montant`` (section), ``lisse`` (section de la main courante, appuis « deux » ou « continue »),
  ``remplissage`` (barreaux à entraxe e_b entre la lisse basse à h_bas et la main courante, lisses
  intermédiaires, panneau, aucun ; la portée des barreaux se DÉDUIT de H, h_bas et des sections),
  ``fixation`` (platine sur la dalle ou latérale en nez de dalle, soudure, ancrage, console),
  ``methode`` (vérification à l'ELS | Eurocode).

``verifier`` rend tout ce que l'écran et la note impriment : les montants un à un avec leur
longueur tributaire, chaque élément sous le cas de charge qui le gouverne, la soudure et la
platine, les messages — rien n'est recalculé ailleurs.
"""
import copy
import json
import math
import re
from typing import Dict, List, Optional, Tuple

from acier import ecriture as EC
from acier import materiaux as MA
from acier.barre.longueurs import metres
from acier.profiles.designation import ecrite         # (lot DH, étape 4, P9 — K4.7) les désignations écrites
from acier.bibliotheques import DB

from acier.formats import f_ecart
from acier.soudures import affichage as AF

from . import bibliotheque as BI
from . import charges as CH
from . import fixation as FX
from . import geometrie as GE
from . import membres as ME
from . import types as TY

OK, ATTENTION, NOK, REFUS = ME.OK, ME.ATTENTION, ME.NOK, ME.REFUS
REMPLISSAGES = {"barreaux": "barreaux verticaux", "lisses": "lisses intermédiaires", "panneau": "panneau (verre, tôle)", "aucun": "aucun (main courante seule)"}
LIBELLES = {"montant": "Montant principal", "lisse": "Main courante", "barreau": "Barreaux", "lisse_inter": "Lisses intermédiaires", "console": "Console",
            "soudure": "Soudure sur la platine", "ancrage": "Ancrages", "platine": "Platine"}
VERSION = 3
ROLES = {"montant": "montant principal", "lisse": "main courante", "barreau": "barreaux", "lisse_inter": "lisses intermédiaires", "console": "console"}
SECTIONS_DEFAUT = {"montant": "RHS 50x30x3", "lisse": "RHS 50x30x3", "barreau": "Plat 30x8", "lisse_inter": "RHS 50x25x2.5 (froid)",
                   "lisse_basse": "RHS 50x25x2.5 (froid)", "console": "Plat 50x10"}


# ------------------------------------------------------------------ cas et état
def nouveau_cas(nom: Optional[str] = None, type_: str = TY.TYPE_DEFAUT) -> Dict:
    c = {"nom": nom or "Garde-corps 1", "type": type_, "geometrie": GE.geometrie_defaut(), "charges": CH.charges_defaut(),
         "montant": {"section": {"nom": SECTIONS_DEFAUT["montant"]}},
         "lisse": {"section": {"nom": SECTIONS_DEFAUT["lisse"]}, "appuis": "deux"},
         "remplissage": {"type": "barreaux", "section": {"nom": SECTIONS_DEFAUT["barreau"]}, "entraxe": 110.0, "h_bas": 100.0,
                         "section_basse": {"nom": SECTIONS_DEFAUT["lisse_basse"]},
                         "n_lisses": 2, "entraxe_lisses": 330.0, "section_lisses": {"nom": SECTIONS_DEFAUT["lisse_inter"]}},
         "fixation": FX.fixation_defaut(), "methode": ME.methode_defaut()}
    TY.appliquer_type(c, type_)
    return c


def nouvel_etat() -> Dict:
    return {"version": VERSION, "cas": [nouveau_cas()], "actif": 0, "identification": {"projet": "", "partie": "", "indice": "0"}}


def cas_actif(etat: Dict) -> Dict:
    return etat["cas"][etat["actif"]]


def normaliser_cas(c: Dict) -> Dict:
    """Complète un cas (fichier ancien, clés manquantes) par les défauts ; un cas de la version 1
    (sans type, barreaux à portée saisie) est relu : le type se déduit, la portée se déduit."""
    d = nouveau_cas(c.get("nom"))
    for k in ("geometrie", "montant", "lisse", "remplissage", "fixation", "methode", "charges"):
        v = c.get(k)
        if isinstance(v, dict):
            if k == "fixation":
                d[k] = FX.normaliser(v)
            elif k == "charges":
                d[k] = CH.normaliser(v)
            else:
                d[k] = {**d[k], **v}
    g = d["geometrie"]
    if g.get("systeme") not in GE.SYSTEMES:
        g["systeme"] = "montants"
    if g.get("forme") not in GE.FORMES:
        g["forme"] = "droit"
    g["pente"] = max(0.0, min(60.0, float(g.get("pente") or 0.0)))
    for k in ("debut", "fin"):
        if g.get(k) not in GE.EXTREMITES:
            g[k] = "montant"
    trs = [t for t in (g.get("troncons") or []) if isinstance(t, dict)]
    while len(trs) < 3:
        trs.append(GE.troncon_defaut(2400.0))
    g["troncons"] = [{**GE.troncon_defaut(), **t} for t in trs[:3]]
    if d["remplissage"].get("type") not in REMPLISSAGES:
        d["remplissage"]["type"] = "barreaux"
    if d["lisse"].get("appuis") not in ME.APPUIS:
        d["lisse"]["appuis"] = "deux"
    d["type"] = TY.type_de({**d, "type": c.get("type")})
    return d


def vers_json(etat: Dict) -> str:
    return json.dumps(etat, ensure_ascii=False, indent=1)


def depuis_json(texte: str) -> Dict:
    d = json.loads(texte)
    if not isinstance(d, dict) or not d.get("cas"):
        raise ValueError("fichier de garde-corps sans cas")
    d["cas"] = [normaliser_cas(c) for c in d["cas"]]
    d["actif"] = min(max(0, int(d.get("actif", 0))), len(d["cas"]) - 1)
    d.setdefault("identification", {"projet": "", "partie": "", "indice": "0"})
    d["version"] = VERSION
    return d


# ------------------------------------------------------------------ aciers
def nuances() -> Dict[str, Dict]:
    return {a["n"]: a for a in DB["aciers"]}


def acier(meth: Dict, sec: Optional[Dict] = None, t: Optional[float] = None, produit: str = "lamine", piece: str = "") -> Dict:
    """La nuance du garde-corps pour UNE pièce : f_y et f_u de SON épaisseur (NBN EN 1993-1-1 ANB:2018 3.2.1(1),
    option a ; tableaux 3.3 ANB à 3.11 ANB, acier/materiaux.py) — la section ``sec`` (``BI.epaisseur`` : la paroi d'un
    tube, l'épaisseur d'un plat, le diamètre d'un rond) ou une plaque d'épaisseur ``t`` (la platine). MA.HorsTable
    (ValueError) au-delà du tableau : aucune valeur inventée."""
    nz = nuances()
    a = nz.get(meth.get("nuance", "S235"), nz["S235"])
    n = a["n"]
    if sec is not None:
        t, produit = BI.epaisseur(sec)
    if t is None:
        # sans pièce (l'écran Streamlit hors ligne, pour un LIBELLÉ) : le nombre du nom (MA.nominale) — la vérification
        # ne l'emploie jamais (tests/test_garde_corps_moteur.py le tient)
        return {"nuance": n, "fy": MA.nominale(n), "fu": MA.fu(n, 16.0), "t": None, "produit": "lamine", "piece": None,
                "domaine_fy": None, "domaine_fu": None}
    if t <= 0:
        raise MA.HorsTable(f"épaisseur invalide : {f_ecart(t, 0)} mm")      # « −2,5 mm », jamais « -2.5 » (lot B, § 19.2)
    try:
        return {"nuance": n, "fy": MA.fy(n, t, produit), "fu": MA.fu(n, t, produit), "t": float(t), "produit": produit, "piece": piece,
                "domaine_fy": MA.source(n, t, produit, "fy"), "domaine_fu": MA.source(n, t, produit, "fu")}
    except MA.HorsTable as e:
        # (27/12/2026, réunion de l'étape 5 — trouvé par la garde du point décimal, règle « la façon de Python ») la table écrit
        # l'épaisseur refusée à six chiffres (« {t:g} » : « 1.23457e+06 mm » pour une platine de 1 234 567,5 mm, « 1234.57 » pour
        # 1 234,567) : le refus la redit comme saisie (``ecriture.exacte``). acier/materiaux.py, la table, ne se modifie pas.
        raise MA.HorsTable(re.sub(r" de \S+ mm : le tableau", f" de {EC.exacte(t)} mm : le tableau", str(e), count=1)) from None


def fy_platine(meth: Dict):
    """t ↦ f_y de la platine (la nuance du garde-corps, produit laminé) à l'épaisseur t : l'épaisseur REQUISE de la platine
    se lit à SA f_y (``fixation.tp_requis``), pas à celle de la platine actuelle ; n'entre pas dans la valeur retenue."""
    return lambda t: acier(meth, t=t, piece="platine")["fy"]


def acier_retenu(pieces: List[Dict]) -> Dict:
    """La valeur RETENUE pour tout le garde-corps — la ligne « Acier » de l'écran et de la note, les limites communes
    (σ_adm, τ_adm) : là où une pièce n'est pas nommée, la plus épaisse des pièces vérifiées, donc la plus petite f_y (et
    de même la plus petite f_u), du côté sûr. Chaque élément, lui, est vérifié à SA valeur (``acier(meth, sec)``)."""
    py = min(pieces, key=lambda a: (a["fy"], -a["t"]))
    pu = min(pieces, key=lambda a: (a["fu"], -a["t"]))
    return {"nuance": py["nuance"], "fy": py["fy"], "fu": pu["fu"], "t": py["t"], "produit": py["produit"], "piece": py["piece"],
            "domaine_fy": py["domaine_fy"], "piece_fu": pu["piece"], "t_fu": pu["t"], "domaine_fu": pu["domaine_fu"],
            "pieces": [{k: a[k] for k in ("piece", "t", "fy", "fu")} for a in pieces]}


def origine_retenue(ac: Dict) -> str:
    """« (montant Plat 80x20 de 20 mm : 16 < t ≤ 40 mm, tableau 3.3 ANB) » quand l'épaisseur d'une pièce abaisse la f_y
    retenue sous le nombre du nom (MA.nominale) — l'écran et la note disent alors d'où elle vient ; rien sinon."""
    if ac.get("fy") is None or ac.get("domaine_fy") is None or ac["fy"] >= MA.nominale(ac["nuance"]):
        return ""
    return f" ({texte_acier(ac)})"


def texte_limite_commune(ac: Optional[Dict]) -> str:
    """« (valeur la plus faible ; chaque élément à la sienne) » quand les pièces vérifiées n'ont pas toutes la même f_y :
    la limite commune σ_adm (ou f_y/γ_M0) que l'écran et la note impriment est celle de la valeur RETENUE
    (``acier_retenu``), et chaque élément est vérifié à la SIENNE (sa fenêtre de calcul la dit) ; rien sinon."""
    fys = {p["fy"] for p in (ac or {}).get("pieces") or []}
    return " (valeur la plus faible ; chaque élément à la sienne)" if len(fys) > 1 else ""


def texte_acier(ac: Dict, grandeur: str = "fy") -> str:
    """« montant RHS 50x30x3 de 3 mm : t ≤ 16 mm, tableau 3.8 ANB » : d'où vient la valeur retenue (la pièce, son
    épaisseur, la bande et le tableau de l'ANB)."""
    dom = ac["domaine_" + grandeur]
    piece, t = (ac["piece"], ac["t"]) if grandeur == "fy" else (ac.get("piece_fu", ac["piece"]), ac.get("t_fu", ac["t"]))
    bande = dom.rsplit("), ", 1)[-1]
    tab = dom.split(" (", 1)[0]
    return f"{piece} de {AF.saisie(t)} mm : {bande}, {tab}"


# ------------------------------------------------------------------ éléments
def _kn(v: float) -> float:
    return v / 1e3


def _p_montant(ch: Dict, m: Dict) -> Dict:
    """Les efforts de service (N) en tête d'un montant : P₁, P₂ (horizontaux, par direction) et N (vertical)."""
    if ch["mode"] == "P":
        P1 = ch["P"] * 1e3
        P2 = ch["P"] * 1e3 if m["coin"] else 0.0
    else:
        P1 = ch["qh"] * m["trib1"]        # kN/m × mm = N
        P2 = ch["qh"] * m["trib2"]
    N = ch["qv"] * (m["trib1"] + m["trib2"])
    return {"P1": P1, "P2": P2, "N": N}


def _variantes_Q(ch: Dict, comb: str, coin: bool) -> List[Tuple[float, float, bool]]:
    """Les positions de la charge ponctuelle Q de la main courante (option) au droit d'un montant ou d'une console — audit
    du 28/11/2026, GC-02 / GC-E04 : Q posée sur la main courante descend par ses appuis ; au droit d'un appui, elle lui
    arrive ENTIÈRE (côté sûr, sur deux appuis comme en continue). [(Q₁, Q₂, avec q_h)] : en « somme », Q s'ajoute à q_h ;
    en « max », Q seule est un cas à part (q_h retirée) ; un appui d'angle la reçoit dans l'une OU l'autre direction."""
    Q = float(ch.get("Q") or 0.0) * 1e3
    if Q <= 0:
        return [(0.0, 0.0, True)]
    dirs = [(Q, 0.0)] + ([(0.0, Q)] if coin else [])
    if comb == "max":
        return [(0.0, 0.0, True)] + [(a, b, False) for a, b in dirs]
    return [(a, b, True) for a, b in dirs]


def _cas_montant(ch: Dict, p: Dict, coin: bool = False, comb: str = "somme"):
    """Les cas de charge d'un montant : (label, P₁ de q_h, Q₁, P₂ de q_h, Q₂, N) — la charge ponctuelle Q de la main courante
    (``_variantes_Q``) dans le cas des charges horizontales sur la main courante."""
    out, cumul = [], bool(ch.get("cumul"))
    for Q1, Q2, avec_q in _variantes_Q(ch, comb, coin):
        q1, q2 = (p["P1"], p["P2"]) if avec_q else (0.0, 0.0)
        out.append((CH.cas_horizontal(Q1 + Q2, avec_q, cumul=cumul), q1, Q1, q2, Q2, p["N"] if cumul else 0.0))
    if not cumul:
        out.append(("2", 0.0, 0.0, 0.0, 0.0, p["N"]))
    return out


def verifier_montant(sec: Dict, ch: Dict, m: Dict, H: float, meth: Dict, fy: float, profil: Optional[List[Tuple[float, float]]] = None) -> Dict:
    """La vérification d'un montant : console de hauteur H, sous chaque cas de charge ; le pire
    gouverne. Un montant d'angle d'une section rectangulaire est vérifié dans les deux
    orientations (P₁ selon h, puis P₂ selon h) et garde la pire.

    ``profil`` [(a, y)] : les réactions du remplissage sur le montant sous la pression q_r (cas 4 — audit du 28/11/2026,
    GC-05) — à la hauteur y (mm au-dessus de l'encastrement), l'effort q_r·s_trib·a (a, la hauteur de bande reprise là).
    La charge ponctuelle Q de la main courante entre dans le cas 1 (``_variantes_Q``). ``efforts_pied`` : chaque cas aux
    pieds du montant, dans l'orientation du montant (P₁ normal à son tronçon), pour la fixation (``_fixation``)."""
    p = _p_montant(ch, m)
    E = float(meth.get("E") or ME.E_ACIER)
    Iy, Iz = sec["Iy"] * 1e4, sec["Iz"] * 1e4
    rect = abs(sec["Wel_y"] - sec["Wel_z"]) > 1e-9

    def essai(q1, Q1, q2, Q2, N, f1=None, f2=None):
        """Les efforts en tête (q_h, Q) ou étagés (``f1``, ``f2`` : [(P, y)], cas 4)."""
        if f1 is not None:
            c = ME.console_etagee(f1, f2, N, H, E, Iy, Iz)
            P1, P2 = c["V1"], c["V2"]
        else:
            P1, P2 = q1 + Q1, q2 + Q2
            c = ME.console(P1, P2, N, H, E, Iy, Iz)
        v = ME.verifier_section(sec, c["M1"], c["M2"], N, c["V1"], c["V2"], c["f"], H, meth, fy)
        v.update({"P1": P1, "P2": P2, "f1": c["f1"], "f2": c["f2"], "P1_q": q1, "P1_Q": Q1, "P2_q": q2, "P2_Q": Q2,
                  "forces1": f1, "forces2": f2})
        return v
    cas = [(lab, q1, Q1, q2, Q2, N, None, None) for lab, q1, Q1, q2, Q2, N in _cas_montant(ch, p, m["coin"], meth.get("comb", "somme"))]
    qr = float(ch.get("qr") or 0.0) * 1e-3                       # kN/m² → N/mm²
    if profil and qr > 0:
        f1 = [(qr * m["trib1"] * a, y) for a, y in profil]
        f2 = [(qr * m["trib2"] * a, y) for a, y in profil] if m["trib2"] > 0 else []
        cas.append(("4", 0.0, 0.0, 0.0, 0.0, 0.0, f1, f2))
    meilleur, cas_taux, pied = None, {}, []
    for lab, q1, Q1, q2, Q2, N, f1, f2 in cas:
        v = essai(q1, Q1, q2, Q2, N, f1, f2)
        pied.append({"cas": lab, "P1": v["P1"], "P2": v["P2"], "N": N, "M1": v["M1"], "M2": v["M2"]})
        if m["coin"] and rect and v["P2"] > 0:
            v2 = essai(q2, Q2, q1, Q1, N, f2, f1) if f1 is not None else essai(q2, Q2, q1, Q1, N)
            if v2["taux_max"] > v["taux_max"]:
                v = v2
                v["orientation_inversee"] = True
        v["cas_charge"] = lab
        cas_taux[lab] = max(cas_taux.get(lab, 0.0), v["taux_max"])
        if meilleur is None or v["taux_max"] > meilleur["taux_max"]:
            meilleur = v
    meilleur.update({"nom": m["nom"], "coin": m["coin"], "trib1": m["trib1"], "trib2": m["trib2"], "x": m["x"], "H": H, "cas_taux": cas_taux,
                     "P_h": p["P1"], "P_h2": p["P2"], "N_v": p["N"], "efforts_pied": pied, "kR": m.get("kR"), "kR_sym": m.get("kR_sym"), "L_cont": m.get("L_cont"),
                     "trib1_geo": m.get("trib1_geo", m["trib1"])})
    return meilleur


def _flexion(q: float, Q: float, L: float, n: int, appuis: str, E: float, I: float, comb: str, souples: bool = False) -> Dict:
    if appuis == "continue" and n >= 2:
        return ME.poutre_continue(q, Q, L, n, E, I, souples, comb)
    return ME.poutre(q, Q, L, E, I, comb)


def verifier_lisse(sec: Dict, qh: float, qv: float, Q: float, L: float, n: int, appuis: str, meth: Dict, fy: float, comb: str, cumul: bool,
                   q4: float = 0.0, souples: bool = False) -> Dict:
    """La main courante (ou une lisse principale) de portée L (mm), sur deux appuis ou continue
    sur n travées : la charge horizontale (q_h + Q) fléchit l'axe faible (h vertical), la charge
    verticale q_v l'axe fort — cas distincts (le pire gouverne) ou cumulés. ``q4`` (N/mm) : la part
    de la pression q_r du remplissage que la main courante reprend (cas 4, horizontal, axe faible —
    audit du 28/11/2026, GC-05), toujours un cas séparé. ``souples`` : des montants la portent
    (``membres.poutre_continue`` : la flèche d'une main courante continue comme sur deux appuis)."""
    E = float(meth.get("E") or ME.E_ACIER)
    Iy, Iz = sec["Iy"] * 1e4, sec["Iz"] * 1e4
    ph = _flexion(qh, Q, L, n, appuis, E, Iz, comb, souples)
    pv = _flexion(qv, 0.0, L, n, appuis, E, Iy, "somme", souples)
    base = {"qh": qh, "qv": qv, "Q": Q, "Mh": ph["M"], "Mv": pv["M"], "Vh": ph["V"], "Vv": pv["V"], "fh": ph["f"], "fv": pv["f"],
            "Mq": ph["Mq"], "MQ": ph["MQ"], "comb": comb, "L": L, "appuis": appuis, "n_travees": n, "kM": ph.get("kM"), "kV": ph.get("kV"), "kf": ph.get("kf"),
            "q4": q4}
    v4 = None
    if q4 > 0:
        p4 = _flexion(q4, 0.0, L, n, appuis, E, Iz, "somme", souples)
        v4 = ME.verifier_section(sec, 0.0, p4["M"], 0.0, 0.0, p4["V"], p4["f"], L, meth, fy)
        base.update({"M4": p4["M"], "V4": p4["V"], "f4": p4["f"]})
    cas_g = CH.cas_horizontal(Q, separees=comb == "max", cumul=cumul)
    if cumul:
        v = ME.verifier_section(sec, pv["M"], ph["M"], 0.0, pv["V"], ph["V"], math.hypot(ph["f"], pv["f"]), L, meth, fy)
        cas_taux = {cas_g: v["taux_max"]}
        if v4 is not None:
            cas_taux["4"] = v4["taux_max"]
            if v4["taux_max"] > v["taux_max"]:
                v, cas_g = v4, "4"
        v = dict(v)
        v.update(base)
        v.update({"cas_charge": cas_g, "cas_taux": cas_taux, "verif_4": v4})
        return v
    v1 = ME.verifier_section(sec, 0.0, ph["M"], 0.0, 0.0, ph["V"], ph["f"], L, meth, fy)
    v2 = ME.verifier_section(sec, pv["M"], 0.0, 0.0, pv["V"], 0.0, pv["f"], L, meth, fy)
    cas = [(cas_g, v1), ("2", v2)] + ([("4", v4)] if v4 is not None else [])
    cas_g, vg = cas[0]
    for lab, vv in cas[1:]:
        if vv["taux_max"] > vg["taux_max"]:
            cas_g, vg = lab, vv
    v = dict(vg)
    v.update(base)
    v.update({"cas_charge": cas_g, "cas_taux": {lab: vv["taux_max"] for lab, vv in cas}, "verif_1": v1, "verif_2": v2, "verif_4": v4})
    return v


def verifier_barre(sec: Dict, q: float, Q: float, L: float, meth: Dict, fy: float, axe: str = "fort") -> Dict:
    """Un élément du remplissage de portée L sous la charge ponctuelle Q_r (cas 3) OU la pression
    q_r × entraxe (cas 4) — deux cas, le pire. ``axe`` : « fort » pour un BARREAU (sa hauteur h est
    dans le sens de la charge horizontale : plat de champ) ; « faible » pour une LISSE intermédiaire
    (posée h vertical comme la main courante : la charge horizontale fléchit l'axe faible, W_el,z, I_z)."""
    E = float(meth.get("E") or ME.E_ACIER)
    faible = axe == "faible"
    I = (sec["Iz"] if faible else sec["Iy"]) * 1e4
    pQ = ME.poutre(0.0, Q, L, E, I, "somme")
    pq = ME.poutre(q, 0.0, L, E, I, "somme")

    plat_de_champ = not faible and sec.get("forme") == "plein_rect"

    def verif(pp, C1):
        if faible:
            return ME.verifier_section(sec, 0.0, pp["M"], 0.0, 0.0, pp["V"], pp["f"], L, meth, fy)
        v = ME.verifier_section(sec, pp["M"], 0.0, 0.0, pp["V"], 0.0, pp["f"], L, meth, fy)
        if plat_de_champ:
            # (audit du 28/11/2026, GC-13) un plat posé de champ, fléchi sur son axe fort, DÉVERSE : χ_LT (EN 1993-1-1
            # §6.3.2.2, courbe d, fourches aux deux bouts, ``membres.deversement_plat``) réduit la limite de sa contrainte
            # de flexion — η_LT = σ/(χ_LT·σ_lim) ; à l'ELS, χ_LT·σ_adm (σ_adm = f_y/1,5 : l'équivalent de l'ELU γ_Q = 1,5)
            dv = ME.deversement_plat(sec, L, C1, E, fy)
            v["deversement"] = dv
            v["taux"]["deversement"] = v["sigma"] / (dv["chi_LT"] * v["lim_sigma"]) if v["lim_sigma"] > 0 else float("inf")
            pire = max(v["taux"], key=v["taux"].get)
            v.update({"taux_max": v["taux"][pire], "critere": pire, "statut": ME.statut(v["taux"][pire])})
        return v
    vQ, vq = verif(pQ, ME.C1_PONCTUELLE), verif(pq, ME.C1_REPARTIE)
    pire_Q = vQ["taux_max"] >= vq["taux_max"]
    v = dict(vQ if pire_Q else vq)
    v.update({"cas": "Q" if pire_Q else "q", "cas_charge": "3" if pire_Q else "4", "cas_taux": {"3": vQ["taux_max"], "4": vq["taux_max"]},
              "q": q, "Q": Q, "L": L, "verif_q": vq, "verif_Q": vQ, "axe": "faible" if faible else "fort", "M": pQ["M"] if pire_Q else pq["M"]})
    return v


def verifier_console(sec: Dict, ch: Dict, m: Dict, e: float, meth: Dict, fy: float) -> Dict:
    """Une console de fixation au mur : la charge verticale (cas 2) la fléchit (M = R_v·e), la
    charge horizontale (cas 1) la tire hors du mur (axial R_h) et, à l'angle, la fléchit
    latéralement ; cas distincts ou cumulés. Une console d'ANGLE est vérifiée dans ses deux orientations — posée contre
    l'un ou l'autre mur, ce que rien ne dit : les deux poussées échangées, la pire gardée (second audit du 23/12/2026 : le
    même ouvrage saisi par l'autre bout passait de 71 à 139 %)."""
    E = float(meth.get("E") or ME.E_ACIER)
    Iy, Iz = sec["Iy"] * 1e4, sec["Iz"] * 1e4
    Rv = ch["qv"] * (m["trib1"] + m["trib2"])
    Rh1 = ch["P"] * 1e3 if ch["mode"] == "P" else ch["qh"] * m["trib1"]
    Rh2 = (ch["P"] * 1e3 if ch["mode"] == "P" else ch["qh"] * m["trib2"]) if m["coin"] else 0.0
    # la charge ponctuelle Q de la main courante (GC-02) : au droit de la console, elle la TIRE (R_h) ou, à l'angle, la fléchit
    # latéralement (R_h,2), dans le cas des charges horizontales
    cas = []
    for Q1, Q2, avec_q in _variantes_Q(ch, meth.get("comb", "somme"), m["coin"]):
        r1, r2 = (Rh1 if avec_q else 0.0) + Q1, (Rh2 if avec_q else 0.0) + Q2
        lab, P1 = CH.cas_horizontal(Q1 + Q2, avec_q, cumul=bool(ch.get("cumul"))), Rv if ch.get("cumul") else 0.0
        cas.append((lab, P1, r2, r1, Q1, Q2, False))
        if m["coin"] and abs(r1 - r2) > 1e-9:            # l'autre orientation : la poussée du second tronçon dans l'axe
            cas.append((lab, P1, r1, r2, Q2, Q1, True))
    if not ch.get("cumul"):
        cas.append(("2", Rv, 0.0, 0.0, 0.0, 0.0, False))
    meilleur, cas_taux, pied = None, {}, []
    for lab, P1, P2, N, Q1, Q2, inv in cas:
        c = ME.console(P1, P2, N, e, E, Iy, Iz)
        v = ME.verifier_section(sec, c["M1"], c["M2"], N, c["V1"], c["V2"], c["f"], e, meth, fy)
        v.update({"P1": P1, "P2": P2, "f1": c["f1"], "f2": c["f2"], "cas_charge": lab, "Rh_cas": N, "Rh_q": N - Q1, "Q1": Q1, "Q2": Q2,
                  "orientation_inversee": inv})
        # à la platine de la console : M (N·mm), N (> 0 traction), V, P₁ (vertical), P₂ (latéral), le bras e
        pied.append((lab, math.hypot(P1 * e, P2 * e), N, math.hypot(P1, P2), P1, P2, e))
        cas_taux[lab] = max(cas_taux.get(lab, 0.0), v["taux_max"])
        if meilleur is None or v["taux_max"] > meilleur["taux_max"]:
            meilleur = v
    meilleur.update({"nom": m["nom"].replace("M", "C"), "coin": m["coin"], "trib1": m["trib1"], "trib2": m["trib2"], "x": m["x"],
                     "Rv": Rv, "Rh": meilleur["Rh_cas"] if meilleur["cas_charge"] != "2" else Rh1,
                     "Rh_q": meilleur["Rh_q"] if meilleur["cas_charge"] != "2" else Rh1,
                     "Rh2": meilleur["P2"] if meilleur["cas_charge"] != "2" else Rh2, "e": e, "H": e, "cas_taux": cas_taux,
                     "efforts_fixation": pied, "kR": m.get("kR"), "kR_sym": m.get("kR_sym"), "L_cont": m.get("L_cont"), "trib1_geo": m.get("trib1_geo", m["trib1"])})
    return meilleur


# ------------------------------------------------------------------ géométrie du remplissage
# (second audit, 23/12/2026) la lisse basse n'est pas calculée — choix du bureau ; avec des montants, elle ne porte que d'un entraxe, mais de
# mur à mur c'est une pièce porteuse (204 % en flèche sur 3,60 m) : l'écran et la conclusion de la note le disent
LISSE_BASSE_MURS = "lisse basse non calculée, elle porte de mur à mur"


def h_bas_de(rp: Dict) -> float:
    """La hauteur h_bas de l'axe de la lisse basse au-dessus de la platine, lue d'UNE façon partout — calcul, note, dessins
    (audit du 28/11/2026, GC-E16 : la portée des barreaux se calculait à h_bas = 0 pendant que la note et les dessins
    imprimaient 100 mm) : la saisie, 0 compris ; 100 mm quand le champ manque."""
    v = rp.get("h_bas")
    return 100.0 if v is None or (isinstance(v, str) and not v.strip()) else float(v)


def portee_barreaux(H: float, rp: Dict, sec_lisse: Dict, sec_basse: Optional[Dict]) -> float:
    """La portée d'un barreau : entre le dessus de la lisse basse (à h_bas) et le dessous de la main courante."""
    h_mc = float(sec_lisse.get("h") or sec_lisse.get("d") or 0.0)
    h_lb = float((sec_basse or {}).get("h") or (sec_basse or {}).get("d") or 0.0)
    return max(100.0, H - h_bas_de(rp) - h_mc / 2 - h_lb / 2)


def remplissage_sur_montant(rp: Dict, typ: str, H: float, d_h: float, L_b: float) -> Tuple[List[Tuple[float, float]], float]:
    """Le chemin de la pression q_r du remplissage (cas 4 — audit du 28/11/2026, GC-05) : (profil, h_mc).

    ``profil`` [(a, y)] : les réactions sur un MONTANT, à la hauteur y au-dessus de l'encastrement (le haut de la platine ;
    en latéral, le montant descend de d_h), chacune q_r·s_trib·a — barreaux : la moitié de leur portée L_b à la main
    courante (y = H + d_h) et à la lisse basse (y = h_bas + d_h), les réactions d'une poutre sur deux appuis ; panneau : de
    même sur sa hauteur H − h_bas (tenu par la main courante et la lisse basse : côté sûr pour la main courante) ; lisses
    intermédiaires : chacune sa bande e_l à sa hauteur H − k·e_l, la main courante la demi-bande du haut. ``h_mc`` (mm) : la
    hauteur de bande que la MAIN COURANTE reprend (sa charge horizontale du cas 4 : q_r·h_mc)."""
    H_post = H + d_h
    if typ == "barreaux":
        return [(L_b / 2, H_post), (L_b / 2, h_bas_de(rp) + d_h)], L_b / 2
    if typ == "panneau":
        Lr = max(0.0, H - h_bas_de(rp))
        return [(Lr / 2, H_post), (Lr / 2, h_bas_de(rp) + d_h)], Lr / 2
    if typ == "lisses":
        el, nl = float(rp.get("entraxe_lisses") or 0.0), int(rp.get("n_lisses") or 0)
        return [(el / 2, H_post)] + [(el, H_post - k * el) for k in range(1, nl + 1) if H - k * el > 0], el / 2
    return [], 0.0


# ------------------------------------------------------------------ les saisies hors domaine
# (audit du 28/11/2026, GC-E07, GC-E13, GC-E14) une saisie hors de son domaine est REFUSÉE avec son nom, à la saisie
# (api_web/garde_corps.modifier) comme au calcul (un fichier) : avant, t_p = 0, γ_F = 0, γ_M2 = 0 ou γ_adm < 0 plantaient,
# d_h < 0 ou x ≤ 1 rendaient le calcul plus favorable, et un 0 était remplacé en silence par une valeur par défaut
# (E, γ, e_b, e_l, e de la console, flèche en mm). Une seule table, lue par les deux.
POSITIFS = {("methode", "E"): ("le module d'élasticité E", "N/mm²"), ("methode", "gamma_adm"): ("γ_adm", ""), ("methode", "gamma_F"): ("γ_F", ""),
            ("methode", "gamma_M2"): ("γ_M2", ""), ("methode", "gamma_M0"): ("γ_M0", ""), ("methode", "gamma_Q"): ("γ_Q", ""),
            ("methode", "k"): ("k des cordons", "kg/(mm·cm)"), ("fixation", "platine", "tp"): ("l'épaisseur de platine t_p", "mm"),
            ("fixation", "platine", "bp"): ("la platine b_p", "mm"), ("fixation", "platine", "lp"): ("la platine l_p", "mm"),
            ("fixation", "ancrage", "ex"): ("l'entraxe des rangées e_x", "mm"), ("fixation", "ancrage", "ey"): ("l'entraxe dans la rangée e_y", "mm"),
            ("fixation", "console", "e"): ("la console e", "mm"), ("remplissage", "entraxe"): ("l'entraxe des barreaux e_b", "mm"),
            ("remplissage", "entraxe_lisses"): ("l'entraxe des lisses e_l", "mm"), ("geometrie", "troncons", "s_max"): ("l'entraxe maximal s", "mm")}
# (second audit, 23/12/2026) les CHARGES aussi : négatives, elles étaient comptées 0 sans un mot, le champ gardant la valeur tapée ;
# de même la longueur d'un tronçon (un tronçon de L < 0 disparaissait), le renfort d'une soudure et les résistances d'une cheville
POSITIFS_OU_NULS = {("fixation", "platine", "d_h"): ("la descente d_h", "mm"), ("remplissage", "h_bas"): ("h_bas", "mm"),
                    ("charges", "qh"): ("la charge q_h", "kN/m"), ("charges", "qv"): ("la charge q_v", "kN/m"), ("charges", "Q"): ("la charge Q", "kN"),
                    ("charges", "P"): ("la charge P", "kN"), ("charges", "Qr"): ("la charge Q_r", "kN"), ("charges", "qr"): ("la charge q_r", "kN/m²"),
                    ("geometrie", "troncons", "L"): ("la longueur du tronçon L", "mm"), ("fixation", "soudure", "renfort"): ("le renfort a_r", "mm"),
                    ("fixation", "ancrage", "NRd"): ("N_Rd", "kN"), ("fixation", "ancrage", "VRd"): ("V_Rd", "kN")}
ENTIERS_BORNES = {("remplissage", "n_lisses"): ("le nombre de lisses n", 1, None), ("fixation", "ancrage", "n_par_rangee"): ("le nombre d'ancrages par rangée n", 1, 4),
                  ("fixation", "soudure", "troncons", "n"): ("le nombre de tronçons des cordons n", 0, None)}


def _nb(x: float) -> str:
    """Une SAISIE dans un refus, telle que tapée (lot DH, étape 4, P9 — K4.4/K5.3b : ``affichage.saisie``, trois décimales au
    plus, le signe « − », jamais « −0 » ; avant, deux décimales : « t_p = −0 mm » pour −0,001, « L/1 » pour 0,999)."""
    return AF.saisie(x)


def controle_saisie(cas: Dict, chemin, x) -> Optional[str]:
    """Le refus nommé d'une saisie (``chemin`` : la liste des clés, les indices compris) hors de son domaine — « Refus : … » —
    ou None. ``cas`` : le cas où elle s'écrit (la flèche se lit selon son mode, h_bas sous H)."""
    cle = tuple(c for c in chemin if not isinstance(c, int) and not (isinstance(c, str) and c.isdigit()))
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return None
    if cle in POSITIFS and x <= 0:
        lib, u = POSITIFS[cle]
        return f"Refus : {lib} = {_nb(x)}{(' ' + u) if u else ''} — la valeur doit être positive"
    if cle in POSITIFS_OU_NULS and x < 0:
        lib, u = POSITIFS_OU_NULS[cle]
        return f"Refus : {lib} = {_nb(x)} {u} — la valeur ne peut pas être négative"
    if cle in ENTIERS_BORNES:
        lib, mini, maxi = ENTIERS_BORNES[cle]
        if not float(x).is_integer():         # (audit du 23/12/2026, BETO-06 : « 2,4 » ancrages en devenaient 2, sans un mot)
            return f"Refus : {lib} = {_nb(x)} — un nombre entier est attendu"
        if x < mini or (maxi is not None and x > maxi):
            return f"Refus : {lib} = {_nb(x)} — " + (f"de {mini} à {maxi}" if maxi is not None else f"au moins {mini}")
    if cle == ("methode", "fleche_val"):
        if (cas.get("methode") or {}).get("fleche_mode") == "mm":
            if x <= 0:
                return f"Refus : flèche admissible = {_nb(x)} mm — la valeur doit être positive"
        elif x <= 1:
            return f"Refus : flèche admissible L/{_nb(x)} — x doit dépasser 1 (la flèche admise resterait sous la portée)"
    if cle == ("remplissage", "h_bas"):
        H = (cas.get("geometrie") or {}).get("H")
        H = GE.H_DEFAUT if H is None or (isinstance(H, str) and not H.strip()) else float(H)
        if 0 < H <= x:
            return f"Refus : h_bas = {_nb(x)} mm — la lisse basse doit rester sous la main courante (H = {_nb(H)} mm)"
    return None


def _valeur(cas: Dict, cle) -> Optional[float]:
    d = cas
    for k in cle:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    try:
        return None if d is None or isinstance(d, bool) else float(d)
    except (TypeError, ValueError):
        return None


def controle_cas(cas: Dict) -> List[str]:
    """Les refus nommés des saisies hors domaine d'un cas (normalisé), là où elles servent au calcul : la méthode toujours ;
    les charges qui agissent (q_h ou P, q_v, Q ; Q_r et q_r avec un remplissage) ;
    la platine et ses ancrages pour une fixation sur platine (t_p aussi pour un montant soudé sur un plat) ; d_h en latéral ;
    le remplissage de son type ; la console au mur ; la longueur et l'entraxe maximal d'un tronçon réparti régulièrement."""
    g, rp, fx = cas["geometrie"], cas["remplissage"], cas["fixation"]
    typ_fx, typ_rp, mur = fx.get("type"), rp.get("type"), g.get("systeme") == "mur"
    cles = [k for k in POSITIFS if k[0] == "methode"] + [("methode", "fleche_val")]
    cles += [("charges", "P" if cas["charges"].get("mode") == "P" else "qh"), ("charges", "qv"), ("charges", "Q")]
    if typ_rp in ("barreaux", "lisses", "panneau"):
        cles += [("charges", "Qr"), ("charges", "qr")]
    if typ_fx in ("platine", FX.LATERALE, "soudee") or (mur and typ_fx != "scellee"):
        cles.append(("fixation", "platine", "tp"))
        if fx["soudure"].get("jonction") == "partielle":
            cles.append(("fixation", "soudure", "renfort"))
    if typ_fx in ("platine", FX.LATERALE) or (mur and typ_fx != "scellee"):
        cles += [("fixation", "platine", "bp"), ("fixation", "platine", "lp"), ("fixation", "ancrage", "ex"), ("fixation", "ancrage", "ey")]
        if fx["ancrage"].get("type") == "cheville":
            cles += [("fixation", "ancrage", "NRd"), ("fixation", "ancrage", "VRd")]
    if typ_fx == FX.LATERALE and not mur:
        cles.append(("fixation", "platine", "d_h"))
    if typ_rp in ("barreaux", "panneau"):
        cles.append(("remplissage", "h_bas"))
    if typ_rp == "barreaux":
        cles.append(("remplissage", "entraxe"))
    if typ_rp == "lisses":
        cles += [("remplissage", "entraxe_lisses"), ("remplissage", "n_lisses")]
    if mur:
        cles.append(("fixation", "console", "e"))
    out = []
    for cle in cles:
        x = _valeur(cas, cle)
        m = controle_saisie(cas, cle, x) if x is not None else None
        if m:
            out.append(m)
    for tr in GE.troncons_actifs(g):
        if not [v for v in (tr.get("entraxes") or []) if v]:
            L = float(tr.get("L") or 0.0)
            m = (controle_saisie(cas, ("geometrie", "troncons", "L"), L) or
                 (controle_saisie(cas, ("geometrie", "troncons", "s_max"), float(tr.get("s_max") or 0.0)) if L > 0 else None))
            if m and m not in out:
                out.append(m)
    return out


def coefficients_sous_un(cas: Dict) -> List[str]:
    """(second audit, 23/12/2026) Un coefficient de sécurité inférieur à 1 est ACCEPTÉ — le bureau choisit les siens — mais
    DIT (``a_verifier``) : γ_adm = 0,15, une faute de frappe pour 1,5, rendait « Conforme » 64 % sans un mot. Les coefficients qui
    servent à ce cas : γ_adm et γ_F à l'ELS (γ_M2 aussi pour des boulons), γ_Q, γ_M0 et γ_M2 en Eurocode."""
    meth, fx = cas["methode"], cas["fixation"]
    if meth.get("mode") == ME.EUROCODE:
        cles = ["gamma_Q", "gamma_M0", "gamma_M2"]
    else:
        cles = ["gamma_adm", "gamma_F"] + (["gamma_M2"] if fx["ancrage"].get("type") == "boulon" else [])
    vals = [(POSITIFS[("methode", k)][0], _valeur(cas, ("methode", k))) for k in cles]
    return [f"{lib} = {_nb(x)} : coefficient inférieur à 1" for lib, x in vals if x is not None and 0 < x < 1]


A_VERIFIER = "À vérifier — "         # en tête, dans les messages, de ce que le moteur nomme sous « a_verifier »


def a_verifier(cas: Dict) -> List[str]:
    """(second audit, 23/12/2026) Ce qui empêche de dire « Conforme » tout court, et que l'écran et la note disent : la charge
    ponctuelle en tête de la NBN B 03-004 quand elle n'est pas prise (Q = 0, le défaut — choix du bureau : le calcul ne la pose
    pas de lui-même), un coefficient de sécurité inférieur à 1."""
    return ([] if cas["charges"]["Q"] > 0 else [CH.Q_NON_PRISE]) + coefficients_sous_un(cas)


# ------------------------------------------------------------------ vérification complète
def _section(spec: Dict, quoi: str, messages: List[str]) -> Optional[Dict]:
    try:
        return BI.section(spec)
    except ValueError as e:
        messages.append(f"Refus : section {quoi} — {e}")
        return None


def _egales(ent: List[float]) -> bool:
    return bool(ent) and max(ent) <= 1.01 * min(ent)


def travees_main_courante(ana: Dict, appuis: str) -> List[Tuple[float, int, str, int]]:
    """La main courante TRONÇON PAR TRONÇON : [(L, n, appuis effectifs, tronçon)] — audit du 28/11/2026, GC-E10 : la portée
    et le nombre de travées d'un MÊME tronçon (les angles ne transmettent pas la flexion ; avant, la plus grande portée de
    toute la ligne prenait le nombre de travées d'un autre tronçon) ; GC-07 : « continue » ne vaut que pour des travées
    ÉGALES (les coefficients des tables) — des travées inégales sont prises sur deux appuis, du côté sûr."""
    out = []
    for i, ent in enumerate(ana["entraxes"]):
        if not ent:
            continue
        n = len(ent)
        out.append((max(ent), n, "continue" if appuis == "continue" and n >= 2 and _egales(ent) else "deux", i))
    return out or [(ana["s_max"], 1, "deux", 0)]


def montants_portes(ana: Dict, appuis: str) -> List[Dict]:
    """Les montants (ou les consoles) avec la longueur de main courante qu'ils portent : la longueur tributaire (demi-somme
    des entraxes voisins, la réaction d'une poutre sur deux appuis) ; sous une main courante CONTINUE (deux travées au moins),
    la réaction de la poutre continue sur chaque appui INTÉRIEUR quand elle la dépasse
    (``membres.reactions_continue`` : 1,25 / 1,20 / 1,223·L… la charge sur les travées les plus défavorables — audit du
    28/11/2026, GC-06 : l'option prenait le moment
    réduit de la continuité sans sa réaction plus forte). Travées égales ou NON (relecture du 24/12/2026 : 1 200, 1 185 et 1 215 mm
    rendaient la demi-somme, 85 % au lieu de 102 % — « côté sûr » n'était vrai que pour la main courante). Les extrémités et les
    angles gardent la demi-travée (la poutre continue leur en donne moins : du côté sûr). ``trib1_geo`` : la longueur tributaire,
    ``kR`` : la réaction / la longueur tributaire, qui est L (``kR_sym``) quand les travées sont égales."""
    ms = [dict(m) for m in ana["montants"]]
    if appuis != "continue":
        return ms
    x0 = 0.0
    for i, ent in enumerate(ana["entraxes"]):
        if len(ent) >= 2:
            R = ME.reactions_continue(ent)
            for j in range(1, len(ent)):                                # l'appui intérieur j, à son abscisse
                x = x0 + sum(ent[:j])
                m = next((m for m in ms if m["troncon"] == i and not m["coin"] and abs(m["x"] - x) <= 1e-6 * max(1.0, ent[j])), None)
                if m is not None and R[j] > m["trib1"] + 1e-9:
                    m.update({"trib1_geo": m["trib1"], "trib1": R[j], "kR": R[j] / m["trib1"], "L_cont": m["trib1"],
                              "kR_sym": "L" if _egales(ent) else "s_trib"})
                    m["trib"] = m["trib1"] + m["trib2"]
        x0 += sum(ent)
    return ms


def verifier(cas: Dict) -> Dict:
    """La vérification complète d'un cas (``_verifier``), chaque pièce à l'acier de SON épaisseur ; puis la valeur
    RETENUE pour l'ensemble (``acier_retenu`` : la ligne « Acier », les limites communes). Une épaisseur au-delà des
    tableaux de l'ANB (MA.HorsTable) : refus nommé."""
    cas = normaliser_cas(cas)
    meth = cas["methode"]
    out: Dict = {"messages": []}
    pieces: List[Dict] = []
    try:
        _verifier(cas, out, pieces)
    except MA.HorsTable as e:
        out.update({"statut": REFUS, "taux_max": None, "gouvernant": None, "elements": []})
        out["messages"].append(f"Refus : {e}")                     # « 260,5 mm » : ``acier`` l'a écrit comme saisi (lot B, § 19.2)
    if out["statut"] == REFUS:
        # le motif du refus en tête (l'écran et la note disent le premier message) ; ce qui resterait à vérifier n'a plus d'objet
        out["a_verifier"] = []
        out["messages"] = sorted((m for m in out["messages"] if not m.startswith(A_VERIFIER)), key=lambda m: not m.startswith("Refus"))
    if not pieces:                   # rien de vérifié (refus avant les sections) : la platine, s'il y en a une lisible
        try:
            pieces.append(acier(meth, t=float((cas["fixation"].get("platine") or {}).get("tp") or 10.0), piece="platine"))
        except MA.HorsTable:
            pass
    if pieces:
        out["acier"] = acier_retenu(pieces)
        out["limites"] = ME.limites(meth, out["acier"]["fy"])
    else:
        n = nuances().get(meth.get("nuance", "S235"), nuances()["S235"])["n"]
        out["acier"] = {"nuance": n, "fy": None, "fu": None, "pieces": []}
        out["limites"] = None
    return out


# le message d'un champ « hauteur » laissé vide (brief v12 § 19.1 point 8) : la hauteur par défaut, écrite (« 1 100 »,
# espace fine insécable des milliers, comme les nombres du site)
MSG_H_DEFAUT = (f"Hauteur non saisie : H = {GE.H_DEFAUT:,.0f} mm par défaut").replace(",", "\u202f")


def _verifier(cas: Dict, out: Dict, pieces: List[Dict]) -> Dict:
    geom, ch, meth = cas["geometrie"], cas["charges"], cas["methode"]

    def fy_de(sec: Optional[Dict] = None, t: Optional[float] = None, piece: str = "") -> float:
        """f_y d'une pièce vérifiée, à SON épaisseur ; elle entre dans la valeur retenue de l'ensemble."""
        a = acier(meth, sec, t, piece=piece)
        pieces.append(a)
        return a["fy"]
    ana = GE.analyser(geom)
    # lot B (brief v12 § 19.1 point 8) : un champ VIDE prend la hauteur par défaut, et l'écran comme la note le disent ;
    # une hauteur de 0 mm n'est pas « vide » : elle est refusée, comme une hauteur négative
    H_saisi = geom.get("H")
    H_vide = H_saisi is None or (isinstance(H_saisi, str) and not H_saisi.strip())
    H = GE.H_DEFAUT if H_vide else float(H_saisi)
    systeme = geom.get("systeme", "montants")
    typ_gc = TY.type_de(cas)
    # platine latérale : le montant descend le long du nez de dalle jusqu'au haut de la platine, à d_h sous le dessus de dalle
    laterale = systeme == "montants" and cas["fixation"].get("type") == FX.LATERALE
    d_h = float((cas["fixation"].get("platine") or {}).get("d_h") or 0.0) if laterale else 0.0
    H_post = H + d_h
    rp = cas["remplissage"]
    typ = rp.get("type", "barreaux")
    out.update({"statut": REFUS, "taux_max": None, "gouvernant": None, "elements": [], "messages": list(ana["messages"]), "a_verifier": [],
                 "type": typ_gc, "type_libelle": TY.TYPES[typ_gc]["libelle"],
                 "charges": ch, "charges_tableau": CH.tableau(ch) + CH.ligne_Q(ch, meth.get("comb", "somme")), "cumul": bool(ch.get("cumul")),
                 "geometrie": {**ana, "H": H, "H_defaut": H_vide, "H_post": H_post, "d_h": d_h, "laterale": laterale, "systeme": systeme,
                               "phrase": GE.phrase(geom, ana)},
                 "acier": None, "methode": meth,
                 "limites": None, "montants": [], "montant": None, "lisse": None, "consoles": [], "console": None,
                 # (GC-E21) le remplissage du TYPE est dit même quand le calcul est refusé (la note ne dit plus « sans remplissage »)
                 "remplissage": {"type": typ, "libelle": REMPLISSAGES.get(typ, typ), "h_bas": h_bas_de(rp)},
                 "fixation": None, "masse": 0.0, "reactions_murs": []})
    if H <= 0:
        # (lot A, 3e passe, E6) une hauteur négative n'est pas une géométrie : le moteur rendait M = P·H < 0 et une flèche
        # admissible H/100 < 0 (« > 999 % ») — un résultat hors du domaine ; refus nommé, comme une géométrie sans travée.
        # Lot B (brief v12 § 19.1 point 8 et § 19.2) : 0 mm est refusé de même ; le nombre s'écrit comme dans son champ (« −1 100 », « −0,04 »)
        out["messages"].append(f"Refus : hauteur {'nulle' if H == 0 else 'négative'} (H = {EC.exacte(H)} mm)")
    elif H_vide:
        out["messages"].append(MSG_H_DEFAUT)
    if ana["messages"] or H <= 0:
        return out
    hors = controle_cas(cas)                         # (GC-E07, GC-E13, GC-E14) les saisies hors domaine, refusées par leur nom
    if typ == "lisses":
        # (GC-15) les lisses intermédiaires, de la main courante vers le bas à e_l : la plus basse doit rester au-dessus de la platine
        el, nl = float(rp.get("entraxe_lisses") or 0.0), int(rp.get("n_lisses") or 0)
        if el > 0 and nl >= 1 and H - nl * el <= 0:
            hors.append(f"Refus : {nl} lisses intermédiaires à e_l = {_nb(el)} mm sous la main courante descendent sous la platine "
                        f"(H − n·e_l = {_nb(H - nl * el)} mm) : moins de lisses, ou un entraxe plus petit")
    if hors:
        out["messages"].extend(hors)
        return out
    out["a_verifier"] = a_verifier(cas)
    out["messages"].extend(A_VERIFIER + x for x in out["a_verifier"])
    if H > CH.H_MAX_APPLICATION:
        # (GC-E19) les nombres à la française
        out["messages"].append(f"La charge linéaire s'applique au plus à {metres(CH.H_MAX_APPLICATION / 1000)} m (EN 1991-1-1 §6.4) : "
                               f"H = {metres(H / 1000)} m est pris comme bras de levier, du côté sûr")
    comb = meth.get("comb", "somme")
    s_max = ana["s_max"]
    appuis = cas["lisse"].get("appuis", "deux")
    elements = []
    masse = 0.0
    sec_lisse = _section(cas["lisse"]["section"], "de la main courante", out["messages"])
    if sec_lisse is None:
        return out
    qh_lisse = (ch["P"] * 1e3 / s_max if ch["mode"] == "P" else ch["qh"]) if s_max > 0 else 0.0     # N/mm
    sans = ana["sans_montant"]
    # le remplissage : sa géométrie d'abord (la portée des barreaux, le chemin de q_r vers les montants et la main courante)
    sec_lb = None
    if typ in ("barreaux", "panneau"):
        sec_lb = _section(rp.get("section_basse") or {"nom": SECTIONS_DEFAUT["lisse_basse"]}, "de la lisse basse", out["messages"])
        out["remplissage"]["section_basse"] = sec_lb
        if sec_lb is not None:
            masse += BI.masse_lineaire(sec_lb, ana["L_total"])
    L_b = portee_barreaux(H, rp, sec_lisse, sec_lb)
    profil, h_mc4 = remplissage_sur_montant(rp, typ, H, d_h, L_b)
    qr = float(ch.get("qr") or 0.0) * 1e-3                  # N/mm²
    q4 = qr * h_mc4                                          # N/mm : la part de q_r sur la main courante (cas 4)
    portes = montants_portes(ana, appuis)
    if sans:
        # une travée de mur à mur : la main courante est l'élément principal, chaque mur reprend une demi-travée (messages) —
        # au mur comme sur montants (GC-E06 : une main courante murale ancrée aux deux bouts, une seule travée, plantait)
        out["section_montant"] = sec_lisse
        out["messages"].append("Sans montant : la main courante porte de mur à mur sur toute la longueur ; la fixation n'a pas d'objet, "
                               "les ancrages dans les murs sont à justifier avec les réactions ci-dessous" + (f" ; {LISSE_BASSE_MURS}" if sec_lb else ""))
    elif systeme == "montants":
        sec = _section(cas["montant"]["section"], "du montant", out["messages"])
        if sec is None:
            return out
        out["section_montant"] = sec
        fy = fy_de(sec, piece=f"montant {ecrite(sec['nom'])}")
        for m in portes:
            out["montants"].append(verifier_montant(sec, ch, m, H_post, meth, fy, profil))
        gouv = max(out["montants"], key=lambda v: v["taux_max"])
        out["montant"] = {"section": sec, "verif": gouv, "nom": gouv["nom"], "n": len(out["montants"])}
        elements.append(("montant", f"Montant principal {gouv['nom']} · {ecrite(sec['nom'])}", gouv["taux_max"], gouv["critere"], gouv))
        masse += len(out["montants"]) * BI.masse_lineaire(sec, H_post + (float(cas["fixation"]["platine"].get("bp") or 0.0) if laterale else 0.0))
    # la main courante, tronçon par tronçon (GC-E10, GC-07) : le pire gouverne
    fy_l = fy_de(sec_lisse, piece=f"main courante {ecrite(sec_lisse['nom'])}")
    vl, L_l, n_l, ap_l = None, s_max, 1, "deux"
    for L_i, n_i, ap_i, _i in travees_main_courante(ana, appuis):
        v_i = verifier_lisse(sec_lisse, qh_lisse, ch["qv"], ch["Q"] * 1e3, L_i, n_i, ap_i, meth, fy_l, comb, bool(ch.get("cumul")), q4,
                             souples=systeme == "montants")
        if vl is None or v_i["taux_max"] > vl["taux_max"]:
            vl, L_l, n_l, ap_l = v_i, L_i, n_i, ap_i
    if appuis == "continue" and any(n_i >= 2 and ap_i == "deux" for _L, n_i, ap_i, _i in travees_main_courante(ana, appuis)):
        out["messages"].append("Main courante continue : les travées d'un tronçon ne sont pas égales — elle y est calculée sur deux appuis, "
                               f"et ses {'consoles' if systeme == 'mur' else 'montants'} reçoivent la réaction de la poutre continue")
    out["lisse"] = {"section": sec_lisse, "verif": vl, "L": L_l, "appuis": ap_l, "n_travees": n_l, "appuis_saisi": appuis,
                    "role": "principal" if systeme == "mur" or sans else "secondaire"}
    elements.append(("lisse", f"Main courante · {ecrite(sec_lisse['nom'])} · portée {metres(L_l / 1000)} m, {ME.APPUIS[ap_l]}", vl["taux_max"], vl["critere"], vl))
    masse += BI.masse_lineaire(sec_lisse, ana["L_total"])
    if systeme == "mur" and not sans:
        out["section_montant"] = sec_lisse
        sec_c = _section(cas["fixation"]["console"]["section"], "de la console", out["messages"])
        if sec_c is None:
            return out
        e = float(cas["fixation"]["console"].get("e") or 0.0)
        fy = fy_de(sec_c, piece=f"console {ecrite(sec_c['nom'])}")
        for m in portes:
            out["consoles"].append(verifier_console(sec_c, ch, m, e, meth, fy))
        gc = max(out["consoles"], key=lambda v: v["taux_max"])
        out["console"] = {"section": sec_c, "verif": gc, "nom": gc["nom"], "e": e, "n": len(out["consoles"])}
        elements.append(("console", f"Console {gc['nom']} · {ecrite(sec_c['nom'])} · e = {AF.saisie(e)} mm", gc["taux_max"], gc["critere"], gc))
        masse += len(out["consoles"]) * BI.masse_lineaire(sec_c, e)
    # les réactions de la main courante aux murs d'extrémité (service), nommées UNE fois ici — l'écran et la note les lisent
    # (R2) : H, la charge horizontale (q_h + Q, côté sûr : Q contre le mur — GC-02 ; ou la part de q_r du cas 4, cas séparé),
    # V, la charge verticale
    Q = float(ch.get("Q") or 0.0) * 1e3
    for r in ana["reprises_mur"]:
        Hq = qh_lisse * r["trib"] + (Q if comb != "max" else 0.0)
        # (``de`` : la charge qui donne H, nommée ici — la note écrivait « du q_h » ou « q_h et Q » même quand Q à part ou q_r gouverne)
        Hr, de = max(((Hq, "q_h et Q" if Q > 0 and comb != "max" else "q_h"), (Q, "Q"), (q4 * r["trib"], "q_r")), key=lambda x: x[0])
        Vr = ch["qv"] * r["trib"]
        out["reactions_murs"].append({"ou": r["ou"], "H": Hr, "V": Vr, "trib": r["trib"], "de": de})
        out["messages"].append(f"Ancrage de la main courante dans le mur ({r['ou']}) : il reprend H = {AF.effort(_kn(Hr), 2)} kN "
                               f"et V = {AF.effort(_kn(Vr), 2)} kN (service) — à justifier avec le fabricant de la cheville")
    # le remplissage
    if typ == "barreaux":
        sec_b = _section(rp["section"], "des barreaux", out["messages"])
        if sec_b is not None:
            eb = float(rp.get("entraxe") or 0.0)
            vb = verifier_barre(sec_b, ch["qr"] * eb / 1e3, ch["Qr"] * 1e3, L_b, meth, fy_de(sec_b, piece=f"barreaux {ecrite(sec_b['nom'])}"))
            out["remplissage"].update({"section": sec_b, "verif": vb, "entraxe": eb, "L": L_b})
            elements.append(("barreau", f"Barreaux · {ecrite(sec_b['nom'])} · e = {AF.saisie(eb)} mm, portée {AF.saisie(L_b)} mm", vb["taux_max"], vb["critere"], vb))
            masse += (ana["L_total"] / eb) * BI.masse_lineaire(sec_b, L_b)
    elif typ == "lisses":
        sec_l = _section(rp.get("section_lisses") or {"nom": SECTIONS_DEFAUT["lisse_inter"]}, "des lisses intermédiaires", out["messages"])
        if sec_l is not None:
            el, nl = float(rp.get("entraxe_lisses") or 0.0), int(rp.get("n_lisses") or 1)
            vb = verifier_barre(sec_l, ch["qr"] * el / 1e3, ch["Qr"] * 1e3, s_max, meth, fy_de(sec_l, piece=f"lisses {ecrite(sec_l['nom'])}"), axe="faible")
            out["remplissage"].update({"section": sec_l, "verif": vb, "entraxe": el, "L": s_max, "n": nl})
            elements.append(("lisse_inter", f"Lisses intermédiaires ({nl}) · {ecrite(sec_l['nom'])} · e = {AF.saisie(el)} mm, portée {metres(s_max / 1000)} m",
                             vb["taux_max"], vb["critere"], vb))
            masse += nl * BI.masse_lineaire(sec_l, ana["L_total"])
    elif typ == "panneau":
        out["messages"].append(f"Remplissage en panneau (verre, tôle) : sa résistance sous Q_r = {AF.saisie(ch['Qr'])} kN et "
                               f"q_r = {AF.saisie(ch['qr'])} kN/m² est à justifier par le fournisseur")
    # la fixation
    out["fixation"] = _fixation(cas, out, meth, fy_de)
    fx = out["fixation"]
    if fx.get("soudure") and fx["soudure"].get("taux") is not None:
        s = fx["soudure"]
        elements.append(("soudure", f"Soudure · {FX.texte_soudure(cas['fixation']['soudure'])}", s["taux"], s["critere"], s))
    if fx.get("platine"):
        an, pl = fx["ancrage"], fx["flexion"]           # chacun sur SON montant et sous SON cas (``_garder_platine``)
        if pl.get("taux_max") is not None:
            elements.append(("ancrage", f"{LIBELLES['ancrage']} · {FX.texte_ancrage(cas['fixation']['ancrage'], court=True)}", an["taux_boulons"],
                             "traction" if an["taux_t"] >= max(an["taux_v"], an["inter"]) else ("cisaillement" if an["taux_v"] >= an["inter"] else "interaction"), an))
            nom_pl = (f"Platine latérale {AF.saisie(pl['lp'])} × {AF.saisie(pl['bp'])} × {AF.saisie(pl['tp'])}" if pl.get("mode") == FX.LATERALE
                      else f"Platine {AF.saisie(pl['bp'])} × {AF.saisie(pl['lp'])} × {AF.saisie(pl['tp'])}")
            elements.append(("platine", f"{nom_pl} · {pl['critere_platine']}", pl["taux_platine"], pl["critere_platine"], pl))
    # les messages de la fixation (refus de la soudure ou de la platine, avertissements), une fois chacun (GC-E01, GC-E05, GC-E18)
    for msg in fx.get("messages", []):
        if msg not in out["messages"]:
            out["messages"].append(msg)
    # (second audit du 23/12/2026, SOUD-11) ce que la soudure laisse à vérifier : l'état du garde-corps le dit aussi (plus bas)
    for x in fx.get("a_verifier", []):
        out["a_verifier"].append(x)
        out["messages"].append(A_VERIFIER + x)
    out["elements"] = [{"cle": k, "libelle": lib, "taux": t, "critere": c, "statut": ME.statut(t), "detail": d} for k, lib, t, c, d in elements
                       if t is not None]
    if not out["elements"]:
        return out
    g = max(out["elements"], key=lambda e: e["taux"])
    out["gouvernant"] = {"cle": g["cle"], "libelle": g["libelle"], "critere": g["critere"], "taux": g["taux"]}
    out["taux_max"] = g["taux"]
    out["statut"] = ME.statut(g["taux"])
    if out["statut"] == OK and out["a_verifier"]:
        out["statut"] = ATTENTION                        # jamais « ok » tout court : l'écran et la note disent « À vérifier »
    out["masse"] = masse
    if (out["statut"], fx.get("statut")) in ((OK, ATTENTION), (OK, NOK), (ATTENTION, NOK)):
        # l'ensemble n'est jamais dit meilleur que sa fixation : une pièce soudée hors du domaine de la norme (« attention »), une
        # règle de la soudure violée à faible taux (« non conforme » : un seul tronçon centré ; avant, l'ensemble restait « ok »)
        out["statut"] = fx["statut"]
    if fx.get("statut") == REFUS and fx.get("refus"):
        # (audit du 28/11/2026, GC-E01 / GC-E05) une pièce de la fixation REFUSÉE — une soudure sans cordon utile, des
        # ancrages hors de la platine, dans le montant, impairs en latéral… — n'est pas vérifiée : le garde-corps ne peut pas
        # être dit « Conforme » (ETUDE §2.5 : refus sur données impossibles). Le statut devient REFUS, le motif en tête des
        # messages (l'écran et la note le disent) ; les taux des autres éléments restent lisibles
        out["statut"] = REFUS
        out["messages"] = list(fx["refus"]) + [m for m in out["messages"] if m not in fx["refus"]]
    elif fx.get("statut") == NOK:
        # (second audit du 23/12/2026, CROI-09) une RÈGLE violée de la soudure (un seul tronçon centré, EN 1993-1-8 §4.3.2.2(4))
        # rend la fixation « nok » sous 100 % : le garde-corps ne l'est pas moins (avant : « ok », au seul taux). Le motif est
        # déjà dans les messages (« Soudure : … ») ; aucun champ de l'écran ne pose de tronçons, un fichier le peut
        out["statut"] = NOK
    return out


def _orientations(efforts: List[Dict], coin: bool) -> List[Dict]:
    """(second audit, 23/12/2026) Les efforts au pied d'un montant dans l'orientation de son tronçon, et, à l'ANGLE, P₁ et P₂
    échangés : le montant (et sa platine latérale) se pose dans l'axe d'un tronçon ou de l'autre, ce que rien ne dit — saisir le
    même ouvrage par l'autre bout échange les deux poussées. Sa fixation est vérifiée dans les deux orientations, la pire gardée,
    comme sa section (``verifier_montant``)."""
    if not coin:
        return efforts
    return [o for e in efforts for o in ([e] if abs(e["P1"] - e["P2"]) < 1e-9 else
                                         [e, {**e, "P1": e["P2"], "P2": e["P1"], "M1": e["M2"], "M2": e["M1"]}])]


def _cas_fixation(v: Dict, systeme: str, cumul: bool, sec: Dict):
    """Les cas de charge à la platine d'UN élément fixé (un montant ou une console) : (label, M N·mm, N (> 0 traction), V,
    P₁, P₂, L) pour la soudure et la platine. Montant : chaque cas de ses ``efforts_pied`` (q_h et Q, q_v, la pression du
    remplissage), à l'angle dans les deux orientations d'une section ni carrée ni ronde ; en cumul, le cas 1 SEUL aussi — q_v
    comprime la platine et soulage les ancrages : une charge variable
    favorable se retire (EN 1990 A1.2(B) ; audit du 28/11/2026, GC-E08 : l'option « côté sûr » rendait les ancrages moins
    chargés que les cas distincts). Console : ses ``efforts_fixation``."""
    if systeme != "montants":
        return list(v["efforts_fixation"])
    out = []
    for e in _orientations(v["efforts_pied"], v["coin"] and abs(sec["Wel_y"] - sec["Wel_z"]) > 1e-9):
        P1, P2, N, M1, M2 = e["P1"], e["P2"], e["N"], e["M1"], e["M2"]
        M, V = math.hypot(M1, M2), math.hypot(P1, P2)
        L = M1 / P1 if P1 > 0 else (M2 / P2 if P2 > 0 else v["H"])
        out.append((e["cas"], M, -N, V, P1, P2, L))
        if cumul and N > 0 and V > 0:
            out.append((e["cas"].replace("+2", ""), M, 0.0, V, P1, P2, L))
    return out


# (lot DH, étape 4, P9 — reliquat 30, décision du bureau du 19/12/2026) LES EFFORTS CALCULÉS du garde-corps (à la fixation, aux
# murs) s'écrivent par l'écrivain de la vue des soudures (``affichage.effort``, deux décimales, la valeur entière quand elle
# tombe sur le millième) : sur une même page, « V = 0,675 kN » (la vue) et « V = 0,68 kN » (la ligne d'efforts) disaient la
# même grandeur de deux façons. M est le moment résultant (sans signe, autour de l'axe du montant) : la vue des soudures
# écrit ses composantes signées dans SON repère (M_x = −…), le même nombre.
def _txt_efforts(N_trac: float, V: float, M: float, g: float) -> str:
    n_txt = (f"N = {AF.effort(abs(_kn(N_trac)) * g, 2)} kN (" + ("traction" if N_trac > 0 else "compression") + ")") if abs(N_trac) > 0.5 else "N = 0,00 kN"
    return f"{n_txt}, V = {AF.effort(_kn(V) * g, 2)} kN, M = {AF.effort(M * g / 1e6, 2)} kN·m" + _nature(g)


def _nature(g: float) -> str:
    """« (service) » ou « (calcul) » après des efforts : en un mot, la ligne de la note tient sur UNE ligne (24/12/2026 :
    « (efforts de service) » en prenait une de plus, et une vérification ajoutée au bloc ANCRAGE l'aurait passé en page 3)."""
    return " (calcul)" if g != 1.0 else " (service)"


def _garder(res: Dict, cle: str, r: Dict, taux_cle: str, refus: List[Dict]) -> None:
    """Le pire résultat d'une pièce de la fixation (soudure ou platine) sur tous les éléments fixés et tous les cas ; un
    refus (taux None) est gardé à part, il gouverne (``_conclure_fixation``)."""
    if r.get(taux_cle) is None:
        refus.append(r)
    elif res[cle] is None or r[taux_cle] > (res[cle].get(taux_cle) or 0):
        res[cle] = r


def _garder_platine(res: Dict, r: Dict, refus: List[Dict]) -> None:
    """La platine et ses ancrages, chacun à SON pire montant et SON pire cas : ``ancrage`` (le plus grand taux des ancrages),
    ``flexion`` (le plus grand taux de la platine) ; ``platine``, le plus chargé des deux, pour les dessins (audit du
    23/12/2026, CORN-10 : ce seul résultat servait aux deux lignes, « Ancrages 14 % » affichés pour 36 % au montant d'angle)."""
    if r.get("taux_max") is None:
        refus.append(r)
        return
    # (relecture du 24/12/2026) la platine souple se juge dans CHAQUE cas, pas dans le seul cas affiché : au mur, l'arrachement (le levier
    # y est compté) cachait la charge verticale, qui tirait presque autant ; l'épaisseur qui les évite toutes
    res["t_souple"] = max(res.get("t_souple") or 0, r.get("t_souple") or 0)
    for cle, taux_cle in (("platine", "taux_max"), ("ancrage", "taux_boulons"), ("flexion", "taux_platine")):
        _garder(res, cle, r, taux_cle, refus)
    if res["ancrage"]["taux_platine"] >= res["flexion"]["taux_platine"]:
        res["flexion"] = res["ancrage"]           # au même taux (q_v ne change pas les ailes), le cas des ancrages : UN gouvernant dans la note


def _conclure_fixation(res: Dict, refus_s: List[Dict], refus_p: List[Dict]) -> Dict:
    """Le statut de la fixation : REFUS dès qu'une pièce attendue est refusée (GC-E01, GC-E05), le motif nommé ; sinon le
    pire taux. Les messages non bloquants de la platine (GC-E18) sont gardés pour l'écran."""
    msgs, refus = [], []
    for s in refus_s[:1]:
        res["soudure"] = s
        for m in s.get("messages", []):
            if m.startswith("Refus"):
                refus.append("Refus : soudure — " + m[len("Refus : "):] if m.startswith("Refus : ") else "Refus : soudure — " + m)
    for pl in refus_p[:1]:
        res["platine"] = res["ancrage"] = res["flexion"] = pl
        refus += [m for m in pl.get("messages", []) if m.startswith("Refus")]
    for r in (res.get("soudure"), res.get("ancrage"), res.get("flexion")):
        for m in (r or {}).get("messages", []):
            if not m.startswith("Refus") and ("DÉPASSÉ" in m or "ne compte pas" in m or "Boulons au nu" in m):
                msgs.append(("Soudure : " if r is res.get("soudure") else "") + m)
    # les RÉSERVES de la soudure (ses contrôles qui ne sont pas « ok » : une disposition à vérifier, une donnée qui manque —
    # acier.soudures.controles, 03/12/2026), dites comme ses messages ; avant, seul « DÉPASSÉ » passait
    msgs += ["Soudure : " + m for m in (res.get("soudure") or {}).get("reserves", [])]
    res["messages"] = list(dict.fromkeys(refus + msgs))
    if refus_s or refus_p:
        res["refus"] = list(dict.fromkeys(refus)) or ["Refus : fixation non vérifiée"]
        res["taux_max"], res["statut"] = None, REFUS
        return res
    taux = [t for t in ((res["soudure"] or {}).get("taux"), (res["platine"] or {}).get("taux_max")) if t is not None]
    res["taux_max"] = max(taux) if taux else None
    res["statut"] = ME.statut(res["taux_max"]) if taux else REFUS
    if taux and (res["soudure"] or {}).get("regle_violee"):
        # une règle applicable de la soudure est violée (son statut « non conforme ») : jamais une fixation conforme
        res["statut"] = NOK
    # (SOUD-11) une pièce soudée plus mince que le domaine de la norme, (relecture du 24/12/2026) des ancrages que le levier d'une platine
    # souple mène au-delà de leur résistance : le taux reste, jamais « ok » tout court
    res["a_verifier"] = ["Soudure : " + x for x in (res["soudure"] or {}).get("hors_domaine") or []] + ([FX.texte_souple(res["t_souple"])] if res.get("t_souple") else [])
    if res["a_verifier"] and res["statut"] == OK:
        res["statut"] = ATTENTION
    return res


RESTE_SCELLE = "Montant scellé : la fixation n'est pas vérifiée (scellement à justifier séparément)"


def piece_fixee(txt: str, systeme: str) -> str:
    """Un texte de fixation dans les mots de la pièce fixée : au MUR, c'est une console (« montant soudé », « montant scellé »
    → « console soudée », « console scellée »)."""
    if systeme == "mur":
        for m, c in (("ontant soudé", "onsole soudée"), ("ontant scellé", "onsole scellée")):
            txt = txt.replace("m" + m, "c" + c).replace("M" + m, "C" + c)
    return txt


def _fixation(cas: Dict, out: Dict, meth: Dict, fy_de) -> Dict:
    """La soudure et la platine de CHAQUE élément fixé (chaque montant, ou chaque console dans le système mur), sous chaque
    cas de charge ; le pire de chaque pièce gouverne, avec le nom de son élément (``element``) — audit du 28/11/2026,
    GC-01 : la fixation était vérifiée sur le seul montant au taux de section le plus haut, le montant d'angle d'un L ou
    d'un U, qui porte un moment plus faible que les montants courants (ancrages sous-estimés de 29 à 50 %). La platine est
    vérifiée à l'acier de SON épaisseur t_p (``fy_de``) ; la soudure, chaque pièce à la sienne. ``reste`` : ce que le module
    ne vérifie pas (le scellement ; le plat existant et ses ancrages, avec les efforts qu'ils reçoivent), dit à l'écran et
    dans la note — second audit du 23/12/2026 : « soudé sur un plat existant » concluait « ancrage vérifié », sans un mot."""
    fx = cas["fixation"]
    typ = fx.get("type", "platine")
    systeme = out["geometrie"]["systeme"]
    res: Dict = {"type": typ, "libelle": piece_fixee(FX.TYPES[typ], systeme), "soudure": None, "platine": None, "ancrage": None, "flexion": None, "taux_max": None, "statut": None,
                 "messages": [], "reste": None}
    if typ == "scellee" and not out["geometrie"].get("sans_montant"):
        res["reste"] = piece_fixee(RESTE_SCELLE, systeme)
        out["messages"].append(res["reste"])
        return res
    if (systeme == "montants" and not out.get("montant")) or (systeme == "mur" and not out.get("console")):
        if out["geometrie"].get("sans_montant"):
            res["libelle"] = "sans montant : main courante ancrée dans les murs"
        return res
    if typ == FX.LATERALE and systeme != "montants":
        # (GC-12) au mur, la platine latérale n'a pas d'objet : la console garde sa platine boulonnée, et elle EST vérifiée
        out["messages"].append("Platine latérale : pour des montants verticaux seulement — la console est vérifiée sur sa platine boulonnée")
        typ = "platine"
        res.update({"type": typ, "libelle": FX.TYPES[typ]})
    sec = out["montant"]["section"] if systeme == "montants" else out["console"]["section"]
    elements = out["montants"] if systeme == "montants" else out["consoles"]
    hp = float(sec["h"] or sec["d"])
    soud = fx["soudure"]
    tp = float(fx["platine"].get("tp") or 0.0)            # (GC-E07) une seule lecture de t_p (> 0 : controle_cas)
    fy = fy_de(t=tp, piece="platine")
    g = ME.limites(meth, fy)["gamma"]
    nuance = nuances().get(meth.get("nuance", "S235"), nuances()["S235"])["n"]
    ac = {"nuance": nuance}
    if typ == FX.LATERALE:
        return _fixation_laterale(cas, res, elements, sec, soud, tp, g, meth, fy, ac)
    refus_s, refus_p = [], []
    recu = [0.0, 0.0, 0.0]                                 # (N, V, M) : le plus grand de chacun, tous éléments et tous cas
    for v in elements:
        for lab, M, N_trac, V, P1, P2, L in _cas_fixation(v, systeme, bool(cas["charges"].get("cumul")), sec):
            recu = [max(a, b, key=abs) for a, b in zip(recu, (N_trac, V, M))]
            cas_s = FX.cas_soudure(sec, _kn(N_trac) * g, _kn(P1) * g, _kn(P2) * g, L, soud, tp, meth, ac["nuance"])
            s = FX.verifier_soudure(cas_s)
            # les efforts du cas, nommés pour les dessins (V, N > 0 compression, M ; de calcul en Eurocode) : la coupe sur la fixation
            # les lit ici au lieu de les recalculer depuis le montant gouvernant (GC-01)
            s.update({"cas_charge": lab, "element": v["nom"], "efforts_txt": _txt_efforts(N_trac, V, M, g), "V_cas": V * g, "N_cas": -N_trac * g, "M_cas": M * g})
            _garder(res, "soudure", s, "taux", refus_s)
            if typ == "platine":
                pl = FX.platine_boulonnee(M, -N_trac, V, hp, FX.largeur_contact(sec), fx["platine"], fx["ancrage"], float(soud.get("a") or 0.0), meth, fy,
                                          soud.get("jonction", "angle"), fy_platine(meth))
                pl.update({"cas_charge": lab, "element": v["nom"], "efforts_txt": _txt_efforts(N_trac, V, M, g)})
                _garder_platine(res, pl, refus_p)
    _conclure_fixation(res, refus_s, refus_p)
    if typ == "soudee":
        res["reste"] = (f"Plat existant et ses ancrages à vérifier séparément : ils reçoivent au plus, par {'console' if systeme == 'mur' else 'montant'}, "
                        f"{_txt_efforts(*recu, g)}")
        res["messages"].append(res["reste"])
    return res


def _fixation_laterale(cas: Dict, res: Dict, elements: List[Dict], sec: Dict, soud: Dict, tp: float, g: float, meth: Dict, fy: float, ac: Dict) -> Dict:
    """La platine latérale de CHAQUE montant (GC-01) : la soudure longitudinale (C8) et le couple d'ancrages sous chaque cas
    de charge — l'arrachement P₁ (normal à la platine) à y_P au-dessus du centre de la platine (y_P = H_post + b_p/2 pour les
    charges de la main courante ; la hauteur de leur résultante + b_p/2 pour celles du remplissage), le cisaillement vertical
    N_v et horizontal P₂ (angle).
    (Audit du 23/12/2026, CORN-18) Ces deux cisaillements agissent dans l'AXE du montant, à h/2 du plan des cordons et à
    t_p + h/2 du nez de dalle : N_v·(t_p + h/2) s'ajoute au moment des ancrages et de la platine, P₂·(t_p + h/2) tire une
    colonne d'ancrages, et la soudure reçoit les deux par son point d'application (z_R = h/2) — ils n'étaient pas comptés."""
    fx = cas["fixation"]
    bp = float(fx["platine"].get("bp") or 150.0)
    h2 = float(sec["h"] or sec["d"]) / 2
    refus_s, refus_p = [], []
    for v in elements:
        H_post = v["H"]
        for e in _orientations(v["efforts_pied"], v["coin"]):
            p1, p2, nv = e["P1"], e["P2"], e["N"]
            y_P = (e["M1"] / p1 if p1 > 0 else (e["M2"] / p2 if p2 > 0 else H_post)) + bp / 2
            lab = e["cas"]
            M, My, Mz, V = p1 * y_P + nv * (tp + h2), p2 * (tp + h2), p2 * y_P, math.hypot(nv, p2)
            cas_s = FX.cas_soudure_laterale(sec, _kn(p1) * g, _kn(p2) * g, _kn(nv) * g, y_P, soud, bp, tp, meth, ac["nuance"])
            cas_s["params"]["zR"] = h2
            s = FX.verifier_soudure(cas_s)
            txt = (f"P = {AF.effort(_kn(p1) * g, 2)} kN (arrachement), V = {AF.effort(_kn(V) * g, 2)} kN, M = {AF.effort(M * g / 1e6, 2)} kN·m"
                   + _nature(g))
            s.update({"cas_charge": lab, "element": v["nom"], "efforts_txt": txt, "V_cas": V * g, "N_cas": -p1 * g, "M_cas": M * g})
            _garder(res, "soudure", s, "taux", refus_s)
            pl = FX.platine_laterale(M, p1, V, Mz, FX.largeur_contact(sec), fx["platine"], fx["ancrage"], float(soud.get("a") or 0.0), meth, fy,
                                     soud.get("jonction", "angle"), fy_platine(meth), My)
            pl.update({"cas_charge": lab, "element": v["nom"], "y_P": y_P, "h_post": 2 * h2, "N_v": nv * g, "P2": p2 * g, "efforts_txt": txt})
            _garder_platine(res, pl, refus_p)
    return _conclure_fixation(res, refus_s, refus_p)


# ------------------------------------------------------------------ bibliothèque : les candidats par élément
def element_principal(cas: Dict) -> str:
    return "lisse" if normaliser_cas(cas)["geometrie"].get("systeme") == "mur" else "montant"


def roles_du_cas(cas: Dict) -> List[str]:
    """Les rôles que la bibliothèque peut dimensionner pour ce cas, dans l'ordre des lignes de la carte RÉSULTAT."""
    c = normaliser_cas(cas)
    out = []
    if GE.analyser(c["geometrie"])["sans_montant"]:          # de mur à mur, au mur comme sur montants (GC-E06)
        out += ["lisse"]
    elif c["geometrie"].get("systeme") == "mur":
        out += ["lisse", "console"]
    else:
        out += ["montant", "lisse"]
    rp = c["remplissage"].get("type")
    if rp == "barreaux":
        out.append("barreau")
    elif rp == "lisses":
        out.append("lisse_inter")
    return out


def spec_du_role(cas: Dict, role: str) -> Dict:
    if role == "montant":
        return cas["montant"]["section"]
    if role == "lisse":
        return cas["lisse"]["section"]
    if role == "barreau":
        return cas["remplissage"]["section"]
    if role == "lisse_inter":
        return cas["remplissage"].get("section_lisses") or {"nom": SECTIONS_DEFAUT["lisse_inter"]}
    if role == "console":
        return cas["fixation"]["console"]["section"]
    raise ValueError(f"rôle inconnu : {role}")


def appliquer_section(cas: Dict, sec: Dict, role: str = "montant") -> None:
    """Enregistre la section dans l'élément du rôle."""
    spec = BI.spec_de(sec)
    if role == "montant":
        cas["montant"]["section"] = spec
    elif role == "lisse":
        cas["lisse"]["section"] = spec
    elif role == "barreau":
        cas["remplissage"]["section"] = spec
    elif role == "lisse_inter":
        cas["remplissage"]["section_lisses"] = spec
    elif role == "console":
        cas["fixation"]["console"]["section"] = spec
    else:
        raise ValueError(f"rôle inconnu : {role}")


def _verifier_role(sec: Dict, role: str, cas: Dict, res: Dict) -> Dict:
    """Une section candidate dans un rôle, vérifiée EXACTEMENT comme dans ``_verifier`` (la charge Q, la continuité de la
    main courante, la pression du remplissage, la main courante tronçon par tronçon : audit du 28/11/2026)."""
    meth, ch = cas["methode"], cas["charges"]
    fy = acier(meth, sec)["fy"]                  # le candidat à l'acier de SON épaisseur
    ana = res["geometrie"]
    H, s_max = ana["H"], ana["s_max"]
    qh = (ch["P"] * 1e3 / s_max if ch["mode"] == "P" else ch["qh"]) if s_max > 0 else 0.0
    rp = cas["remplissage"]
    typ = rp.get("type", "barreaux")
    appuis = cas["lisse"].get("appuis", "deux")
    sec_lb = (res.get("remplissage") or {}).get("section_basse")
    qr = float(ch.get("qr") or 0.0) * 1e-3

    def profil(sec_mc):
        return remplissage_sur_montant(rp, typ, H, ana.get("d_h", 0.0), portee_barreaux(H, rp, sec_mc, sec_lb))
    if role == "montant":
        pf, _h = profil(res["lisse"]["section"])
        return max((verifier_montant(sec, ch, m, ana.get("H_post", H), meth, fy, pf) for m in montants_portes(ana, appuis)), key=lambda v: v["taux_max"])
    if role == "lisse":
        _pf, h4 = profil(sec)
        return max((verifier_lisse(sec, qh, ch["qv"], ch["Q"] * 1e3, L_i, n_i, ap_i, meth, fy, meth.get("comb", "somme"), bool(ch.get("cumul")), qr * h4,
                                   souples=ana.get("systeme", "montants") == "montants")
                    for L_i, n_i, ap_i, _i in travees_main_courante(ana, appuis)), key=lambda v: v["taux_max"])
    if role == "barreau":
        Lb = (res.get("remplissage") or {}).get("L") or portee_barreaux(H, rp, res["lisse"]["section"], sec_lb)
        return verifier_barre(sec, ch["qr"] * float(rp.get("entraxe") or 0.0) / 1e3, ch["Qr"] * 1e3, Lb, meth, fy)
    if role == "lisse_inter":
        return verifier_barre(sec, ch["qr"] * float(rp.get("entraxe_lisses") or 0.0) / 1e3, ch["Qr"] * 1e3, s_max, meth, fy, axe="faible")
    if role == "console":
        e = float(cas["fixation"]["console"].get("e") or 0.0)
        return max((verifier_console(sec, ch, m, e, meth, fy) for m in montants_portes(ana, appuis)), key=lambda v: v["taux_max"])
    raise ValueError(f"rôle inconnu : {role}")


def candidats(cas: Dict, role: str = "montant", groupes: Optional[List[str]] = None, masse_max: Optional[float] = 25.0,
              dim_max: Optional[float] = 150.0) -> List[Dict]:
    """Chaque section standard des groupes demandés, vérifiée dans le rôle (montant gouvernant,
    main courante, barreaux, lisses intermédiaires, console) : [{section, taux, critere, statut,
    taux_sigma, taux_tau, taux_fleche, masse, soudable}], par masse croissante. ``plus_leger`` en tire le
    premier qui tient. ``soudable`` : faux pour un montant ou une console que sa soudure n'accepte pas (``FX.soudable``)."""
    cas = normaliser_cas(cas)
    res = verifier(cas)
    if not res.get("lisse") or (not res.get("geometrie", {}).get("montants") and role != "lisse" and role not in ("barreau", "lisse_inter")):
        return []
    fx = cas["fixation"]
    soude = role in ("montant", "console") and fx.get("type") != "scellee"
    out = []
    for sec in BI.catalogue(groupes, masse_max, dim_max):
        v = _verifier_role(sec, role, cas, res)
        out.append({"section": sec, "taux": v["taux_max"], "critere": v["critere"], "statut": v["statut"], "taux_sigma": v["taux"]["sigma"],
                    "taux_tau": v["taux"]["tau"], "taux_eq": v["taux"]["sigma_eq"], "taux_fleche": v["taux"]["fleche"], "masse": sec["masse"],
                    "soudable": not soude or FX.soudable(sec, fx["soudure"], role == "montant" and fx.get("type") == FX.LATERALE)})
    return out


def plus_leger(cands: List[Dict], marge: float = 1.0) -> Optional[Dict]:
    """La première section (les candidats vont par masse croissante) qui tient, et que sa soudure accepte sans réserve."""
    for c in cands:
        if c["taux"] <= marge and c["soudable"]:
            return c
    return None
