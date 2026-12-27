# -*- coding: utf-8 -*-
"""LA PHRASE des soudures (disposition « phrase », spécification de l'écran § 3, § 4 ; 04/12/2026) : le cas dit en une
phrase dont chaque MOT se touche et ouvre son éditeur, et ces éditeurs, tous rendus ici (cachés tant que leur mot est
fermé), chacun avec ses champs ``data-chemin`` — ce que lit ``site/web/js/soudures.js``.

La phrase est composée À UN SEUL ENDROIT (R2) : ``mots(cas, res)`` rend la liste des mots ; ``phrase_html`` les pose
dans la page, ``texte`` les écrit en une ligne (le titre de la note PDF, le résumé du .stab). Les nombres sont ceux du
cas et du moteur ; rien n'est calculé ici (R3) : on choisit, on compose, on formate.

Les gabarits C1 … C7 (et les cordons libres d'une note d'avant) gardent LEURS champs, aux mêmes chemins que l'écran
Streamlit (``api_web/soudures.py`` : la parité des champs est gardée) : leurs éditeurs reprennent ces champs tels quels.
"""
import html
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from acier.profiles import catalogue as CAT
from acier.profiles.designation import ecrite
from acier.soudures import configurations as CF
from acier.soudures import criteres as K
from acier.soudures import libres as LB
from acier.soudures import prereglages as PR
from acier.soudures import referentiel as RF
from acier.soudures.affichage import est_saisie

from . import commun as C

FINE = " "
MOINS = "−"
# les tuiles de « Où sont les cordons » (spécification § 3.1, § 8.1) : clé de l'écran → préréglage du moteur
TUILES = (("ligne", "une ligne"), ("paralleles", "deux parallèles"), ("c_gauche", "C ouvert à gauche"), ("c_droit", "C ouvert à droite"),
          ("rectangle", "rectangle"), ("cercle", "cercle et arcs"), ("profile", "contour de profilé"), ("perso", "Personnaliser"))
TUILE_MOTEUR = {"ligne": "ligne", "paralleles": "paralleles", "c_gauche": "c_gauche", "c_droit": "c_droit", "rectangle": "rectangle",
                "cercle": "tube", "profile": "profil"}
GABARITS = ("C1", "C2", "C3", "C5", "C7")
METHODES = {"dir": ("EC3 directionnelle", "EC3 dir."), "simpl": ("EC3 simplifiée", "EC3 simpl."), "bureau": ("Bureau k {k} (service)", "Bureau k {k}")}
POSES = (("debout", "debout sur platine"), ("paroi", "contre paroi"), ("sous_face", "sous une platine"), ("incline", "incliné"))
NOMS_BORDS = {"haut": "haut", "droite": "droit", "bas": "bas", "gauche": "gauche"}
GORGES_PROPOSEES = ("3", "4", "5", "6", "7", "8", "10", "12")
FAMILLES_TUBE = ("CHS", "RHS", "SHS")
FAMILLES_PROFIL = ("IPE", "HEA", "HEB")
SENS = {
    "V": {"glyphes": ("↓", "↑"), "noms": ("vers le bas", "vers le haut"), "defaut": "-"},
    "H": {"glyphes": ("←", "→"), "noms": ("vers la gauche", "vers la droite"), "defaut": "+"},
    "M": {"glyphes": ("↻", "↺"), "noms": ("horaire", "antihoraire"), "defaut": "+"},
    "N": {"glyphes": ("⊗", "⊙"), "noms": ("entre", "sort"), "defaut": "+"},
}


# ------------------------------------------------------------------ l'écriture des nombres (celle de la phrase)
def _arrondi(x: float, nd: int) -> str:
    """``x`` à ``nd`` décimales, le demi ARRONDI VERS LE HAUT sur l'écriture décimale du nombre (07/12/2026, relecture) :
    10,8875 s'écrit 10,888 comme dans le cahier — le format binaire donnait 10,887 (10,8875 est 10,88749999… en double)."""
    if abs(x) >= 1e15:                             # (au-delà, la précision décimale ne suffit pas : l'écriture binaire)
        return f"{x:.{nd}f}"
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def nb(v, nd: int = 3) -> str:
    """Un nombre saisi : virgule, au plus ``nd`` décimales sans zéros de fin, espace fine des milliers, vrai signe moins."""
    if v is None:
        return "—"
    x = float(v)
    if not math.isfinite(x):
        return "—"
    s = _arrondi(x, nd).rstrip("0").rstrip(".") if nd else _arrondi(x, 0)
    if s in ("-0", ""):
        s = "0"
    neg = s.startswith("-")
    ent, _, dec = s.lstrip("-").partition(".")
    if len(ent) > 3:
        ent = f"{int(ent):,}".replace(",", FINE)
    return (MOINS if neg else "") + ent + ("," + dec if dec else "")


def nbs(v, nd: int = 3) -> str:
    """Un effort non nul porte toujours son signe (« +1 », « −32,5 »)."""
    t = nb(v, nd)
    return "+" + t if v is not None and float(v) > 0 and any(ch in "123456789" for ch in t) else t


def fr(v, nd: int) -> str:
    """Un résultat à ``nd`` décimales fixes (« 365,68 »), vrai signe moins, espace fine des milliers."""
    if v is None or not math.isfinite(float(v)):
        return "—"
    x = float(v)
    if abs(x) < 0.5 * 10 ** -nd:
        x = 0.0
    s = _arrondi(abs(x), nd)
    ent, _, dec = s.partition(".")
    if len(ent) > 3:
        ent = f"{int(ent):,}".replace(",", FINE)
    return (MOINS if x < 0 else "") + ent + ("," + dec if dec else "")


def relu(v, nd: int) -> str:
    """Une valeur RELUE d'une saisie (une longueur, un effort) : telle que saisie, au moins ``nd`` décimales (``nb`` :
    « 100,5 », « 200 »), quand elle tombe sur le millième (``affichage.est_saisie`` : la saisie, ou ce qui s'en déduit
    exactement) ; un résultat à ``nd`` décimales sinon (``fr`` : la longueur d'un arc). Lot DH, étape 3, P7 : une longueur
    efficace de 200,5 mm s'écrivait « 201 »."""
    if v is None or not est_saisie(v):
        return fr(v, nd)
    ent, _, dec = nb(v, 3).partition(",")
    dec = dec + "0" * max(0, nd - len(dec))
    return ent + ("," + dec if dec else "")


def effort(v) -> str:
    """Un effort au point de référence, dans le plan du joint (kN, kN·m) : tel que saisi (« 80 », « 80,125 ») quand il tombe sur le
    millième — la saisie, un signe ou un axe changé —, à deux décimales sinon (tourné dans le repère du joint). UNE écriture pour
    le cadre Efforts, la fenêtre de calcul et la ligne « Transport » de la carte : « 80,0 » et « 80,00 », puis « −60 kN » et
    « (−60,00 kN) », s'y lisaient (lot DH, étape 5, reliquat 61 c ; réunion du 26/12/2026)."""
    return relu(v, 0) if v is not None and est_saisie(v) else fr(v, 2)


def frs(v, nd: int) -> str:
    t = fr(v, nd)
    return "+" + t if v is not None and float(v) > 0 and any(ch in "123456789" for ch in t) else t


def val(v) -> str:
    """La valeur d'un champ, telle que ``commun.valeurSaisie`` la lit (virgule, trait d'union, sans espace)."""
    if v is None:
        return ""
    x = round(float(v), 4)
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return ("0" if s in ("-0", "") else s).replace(".", ",")


def esc(s) -> str:
    return C.esc(s)


def attr(o) -> str:
    return C.esc(json.dumps(o, ensure_ascii=False, separators=(",", ":")))


def nom_profil(nom: str) -> str:
    """« CHS 88.9x4 » s'écrit « CHS 88,9×4 » : l'écriture d'un nom de profilé (lot DH, K4.7), ``acier.profiles.designation``."""
    return ecrite(nom)


# ------------------------------------------------------------------ le cas, vu par l'écran
def sorte(cas: Dict) -> str:
    """« neuf » (la feuille des préréglages), « plat » (un plat sur âme ; deux plats compris), « tube », « profil »,
    « libre » (cordons libres) ou « gabarit » (C1 … C7)."""
    if (cas.get("ecran") or {}).get("neuf"):
        return "neuf"
    if cas.get("config") != "C8":
        return "gabarit"
    nom = ((cas.get("params") or {}).get("prereglage") or {}).get("nom")
    if nom in PR.PLATS:
        return "plat"
    if nom == "tube":
        return "tube"
    if nom == "profil":
        return "profil"
    return "libre"


def tuile_de(cas: Dict) -> str:
    nom = ((cas.get("params") or {}).get("prereglage") or {}).get("nom")
    inv = {v: k for k, v in TUILE_MOTEUR.items()}
    return inv.get(nom, "perso" if cas.get("config") == "C8" and not (cas.get("ecran") or {}).get("neuf") else "")


def methode_cle(cas: Dict) -> str:
    m = cas.get("methode") or {}
    if m.get("mode") == K.ELS:
        return "bureau"
    return "simpl" if m.get("ec") == K.SIMPLIFIEE else "dir"


def deux_plats(cas: Dict) -> Optional[str]:
    dp = (cas.get("params") or {}).get("deux_plats")
    return dp.get("mode") if isinstance(dp, dict) else None


def elements(cas: Dict) -> List[Dict]:
    return LB.elements_c8(cas.get("params") or {})


def bords_par_id(cas: Dict) -> Dict[str, Dict]:
    return {str(el.get("id")): el for el in elements(cas) if el.get("id")}


def charge_absente(cas: Dict) -> bool:
    return bool((cas.get("ecran") or {}).get("charge_absente"))


def chantier(cas: Dict) -> bool:
    return (cas.get("params") or {}).get("repere") == "chantier"


# ------------------------------------------------------------------ les mots (une seule composition, R2)
def _mot(k: str, texte: str, etat: str = "ok", court: Optional[str] = None, sous: Optional[str] = None, bascule: Optional[Dict] = None,
         avant: str = "") -> Dict:
    return {"mot": k, "texte": texte, "etat": etat, "court": court, "sous": sous, "bascule": bascule, "avant": avant}


def nom_forme_plat(cas: Dict) -> str:
    """La forme des bords soudés d'un plat, en mots : « en C », « dessus et dessous », « verticale seule », « tout autour »…"""
    pr = ((cas.get("params") or {}).get("prereglage") or {}).get("nom")
    b = bords_par_id(cas)
    soudes = [i for i in ("haut", "droite", "bas", "gauche") if i in b and LB.est_actif(b[i])]
    ferme = {"c_gauche": "droite", "c_droit": "gauche"}.get(pr)
    portions = [i for i in soudes if b[i].get("portion")]
    if len(soudes) == 1 and portions:
        i = soudes[0]
        return f"{nb(b[i]['portion'].get('longueur'))} mm sur le bord {NOMS_BORDS[i]}"
    s = set(soudes)
    if not s:
        return "aucun bord"
    if s == {"haut", "droite", "bas", "gauche"}:
        return "tout autour"
    if s == {"haut", "bas"}:
        return "dessus et dessous"
    if ferme and s == {"haut", "bas", ferme}:
        return "en C"
    if ferme and s == {ferme}:
        return "verticale seule"
    if s == {"haut"}:
        return "dessus"
    if s == {"bas"}:
        return "dessous"
    noms = {"haut": "dessus", "bas": "dessous", "droite": "à droite", "gauche": "à gauche"}
    return " et ".join(noms[i] for i in ("haut", "droite", "bas", "gauche") if i in s)


def _axe_global(cas: Dict, res: Optional[Dict], ang: float) -> str:
    """Le nom GLOBAL de la direction ``ang`` (degrés, dans le plan du joint u, v) : « +Y », « −X »…, sinon « à 137° »."""
    rep = ((res or {}).get("pieces") or {}).get("repere") or {}
    u, v = rep.get("u") or [1.0, 0.0, 0.0], rep.get("v") or [0.0, 1.0, 0.0]
    a = math.radians(ang)
    d = [math.cos(a) * u[i] + math.sin(a) * v[i] for i in range(3)]
    for i, n in enumerate("XYZ"):
        if abs(abs(d[i]) - 1.0) < 1e-6:
            return ("+" if d[i] > 0 else MOINS) + n
    return f"à {nb(((ang % 360) + 360) % 360, 0)}°"


def _ou_arc(cas: Dict, res: Optional[Dict], ang: float) -> str:
    """Où est un arc, en mots : « sur +Y » quand son centre tombe sur un axe global, sinon « à 45° » (07/12/2026,
    relecture : « sur à 45° » s'écrivait)."""
    n = _axe_global(cas, res, ang)
    return n if n.startswith("à ") else f"sur {n}"


def _longueur_arc(a: Dict) -> str:
    return f"{nb(a.get('longueur'))} mm" if a.get("longueur") is not None else f"{nb(a.get('balayage'))}°"


def arcs_repartis(arcs: List[Dict]) -> bool:
    """Des arcs de même longueur, à 360/n degrés l'un de l'autre : « n × 40 mm répartis » (une lecture de la saisie)."""
    if len(arcs) < 2:
        return False
    lg = {(a.get("longueur"), a.get("balayage")) for a in arcs}
    cs = sorted(((float(a.get("centre", 0.0) or 0.0)) % 360.0) for a in arcs)
    pas = 360.0 / len(arcs)
    ecarts = [((cs[(k + 1) % len(cs)] - cs[k]) % 360.0) for k in range(len(cs))]
    return len(lg) == 1 and all(abs(e - pas) < 1e-6 for e in ecarts)


def nom_forme_tube(cas: Dict, res: Optional[Dict]) -> str:
    d = ((cas.get("params") or {}).get("prereglage") or {}).get("dims") or {}
    arcs = d.get("arcs") or []
    if not arcs:
        return "tout autour"
    if len(arcs) == 1 and d.get("opposes"):
        a = arcs[0]
        c = float(a.get("centre", 0.0) or 0.0)
        n0 = _axe_global(cas, res, c)
        lg = _longueur_arc(a)
        # (07/12/2026) deux arcs opposés hors d'un axe : leurs deux angles (« à 45° et 225° ») — « sur à 45° » taisait le second
        ou = f"sur ±{n0[1:]}" if not n0.startswith("à ") else f"à {nb(c % 360.0, 0)}° et {nb((c + 180.0) % 360.0, 0)}°"
        return f"2 × {lg} opposés, {ou}"
    if len(arcs) == 1:
        a = arcs[0]
        return f"{_longueur_arc(a)} {_ou_arc(cas, res, float(a.get('centre', 0.0) or 0.0))}"
    if arcs_repartis(arcs) and not d.get("opposes"):
        return f"{len(arcs)} × {_longueur_arc(arcs[0])} répartis"
    return f"{len(arcs) * (2 if d.get('opposes') else 1)} arcs"


def texte_charge(cas: Dict) -> Optional[str]:
    """Les efforts saisis NON NULS, signés (« Vy −32,5 kN », « Fx +1 kN · My +2 kN·m ») ; None : la charge n'est pas posée."""
    if charge_absente(cas):
        return None
    e = cas.get("efforts") or {}
    if cas.get("config") == "C8" and chantier(cas):
        fs = [f"F{n.lower()} {nbs(e.get('F' + n))}" for n in "XYZ" if float(e.get("F" + n, 0) or 0)]
        ms = [f"M{n.lower()} {nbs(e.get('M' + n))}" for n in "XYZ" if float(e.get("M" + n, 0) or 0)]
    elif cas.get("config") == "C8":
        fs = [f"{n} {nbs(e.get(k))}" for k, n in (("Vy", "Vy"), ("Vx", "Vx"), ("N", "N")) if float(e.get(k, 0) or 0)]
        ms = [f"{n} {nbs(e.get(k))}" for k, n in (("Mz", "Mz"), ("Mx", "Mx"), ("My", "My")) if float(e.get(k, 0) or 0)]
    else:
        fs, ms = [], []
        for k, lib, unite, _ in CF.EFFORTS[cas["config"]]:
            v = float(e.get(k, 0) or 0)
            if v:
                (ms if unite == "kN·m" else fs).append(f"{lib.split(' (')[0].replace('_', '')} {nbs(v)}")
    t = " · ".join(x for x in ((" · ".join(fs) + " kN") if fs else "", (" · ".join(ms) + " kN·m") if ms else "") if x)
    return t or "aucune charge"


def texte_position(cas: Dict, s: str) -> str:
    p = cas.get("params") or {}
    if (p.get("efforts_en") or "R") == "G":
        return "réduite en G"
    if s == "plat":
        d = (p.get("prereglage") or {}).get("dims") or {}
        e = float(d.get("e", 0) or 0.0)
        # (07/12/2026, relecture) R DANS le plat (e < 0 : le C synthétique, R à 50 du bord ouvert, côté pièce) : « à 50 dans
        # le plat » — « à −50 du plat » ne se lisait pas
        t = f"à {nb(e)} du plat" if e >= 0 else f"à {nb(-e)} dans le plat"
        dy = float(d.get("dy") or 0.0)
        if dy:
            t += f", {nb(abs(dy))} plus {'haut' if dy > 0 else 'bas'}"
        z = float(p.get("zR") or 0.0)
        if z:
            t += f", à z {nb(z)}"
        return t
    if s in ("tube", "profil"):
        # (07/12/2026) pas de charge : pas de hauteur à dire (« charge ? à 0 du pied » s'écrivait) ; une charge au pied : « au pied »
        if charge_absente(cas):
            return "hauteur ?"
        z = float(p.get("zR", 0) or 0.0)
        return f"à {nb(z)} du pied" if z else "au pied"
    return f"en ({nb(p.get('xR', 0))} ; {nb(p.get('yR', 0))})" + (f", z {nb(p.get('zR'))}" if float(p.get("zR") or 0) else "")


def texte_gorge(cas: Dict, s: str) -> str:
    if s == "gabarit":
        p = cas["params"]
        for k in ("a", "a_f", "a_w"):
            if k in p and p.get("jonction", p.get("jonction_semelles", "angle")) == "angle":
                return f"a {nb(p[k])}" if k == "a" else f"a {nb(p.get('a_f'))} / {nb(p.get('a_w'))}"
        return "pénétration"
    els = [el for el in elements(cas) if LB.est_actif(el)]
    if s == "tube":
        d = (cas["params"].get("prereglage") or {}).get("dims") or {}
        arcs = d.get("arcs") or []
        gs = [float(a.get("a", d.get("a", 4)) or d.get("a", 4)) for a in arcs] or [float(d.get("a", 4))]
        return f"a {nb(gs[0])}" if len(set(gs)) == 1 else "a " + " / ".join(nb(g) for g in gs)
    if not els:
        return "a —"
    # (24/12/2026, SOUD-06) chaque sorte de soudure dit SA grandeur : « a 5 », « p 6 » (une pénétration), « pleine pénétration
    # t 20 » (l'épaisseur que le calcul compte) — avant, « a 20 » pour une pleine pénétration de 20 mm
    gs: Dict[str, List[str]] = {}
    for el in els:
        sd = LB.soudure_de(el)
        g, p_ = float(el.get("t" if sd in LB.ENTIERES else "a", 0) or 0), LB.profondeur(el)
        if sd == "angle" and p_ is not None:                    # (une pénétration et son cordon de renfort : « p 6 + a 3 », comme le gabarit)
            gs.setdefault("", []).append(f"p {nb(p_)}" + (f" + a {nb(g - p_)}" if g - p_ > 1e-9 else ""))
        else:
            gs.setdefault("pleine pénétration t " if sd in LB.ENTIERES else ("p " if sd in LB.PENETREES else "a "), []).append(nb(g))
    return " et ".join(k + (v[0] if len(set(v)) == 1 else " / ".join(v)) for k, v in gs.items())


def _par_troncons(trs: List[Dict]) -> str:
    """« par tronçons 3 × 60 » (nombre × longueur, mm) ; « dont 2 par tronçons 3 × 60 » quand les autres cordons sont continus ; « » :
    tous continus (relecture du 24/12/2026 : la phrase, le titre de la note, ne disait jamais une soudure discontinue)."""
    ns = [f"{t['n']}{C.NBSP}×{C.NBSP}{nb(t['l'])}" for t in trs if t["n"] >= 1]       # (« 3 × 60 » ne se coupe pas quand le mot se replie)
    if not ns:
        return ""
    return ("" if len(ns) == len(trs) else f"dont {len(ns)} ") + "par tronçons " + " / ".join(dict.fromkeys(ns))


def texte_acier(cas: Dict) -> str:
    p = cas.get("params") or {}
    a, b = p.get("nuance_A", "S235"), p.get("nuance_B", "S235")
    t = a if a == b else f"{b} / {a}"
    # les épaisseurs (pièce soudée / support) dès qu'une est SAISIE. (07/12/2026) Celle d'un tube ou d'un profilé vient du
    # catalogue, pas de la saisie : seule, elle ne s'écrit pas — « t 4 / — » au repos ne disait rien d'utile
    saisie = p.get("tA") or (p.get("tB") and sorte(cas) not in ("tube", "profil"))
    if cas.get("config") == "C8" and saisie:
        t += f" · t {nb(p.get('tB')) if p.get('tB') else '—'} / {nb(p.get('tA')) if p.get('tA') else '—'}"
    ed = (cas.get("referentiel") or {}).get("edition")
    if ed and ed != RF.defaut().get("edition"):
        t += " · EN 1993-1-8:2024 · à confirmer"
    return t


def mots(cas: Dict, res: Optional[Dict], nom_cas: str) -> Tuple[List[Dict], str, str]:
    """(les mots, la chaîne « Suivant › », le premier mot à régler) du cas — LA composition de la phrase."""
    s = sorte(cas)
    m: List[Dict] = [_mot("cas", f"{nom_cas} ▾")]
    chaine, debut = "", ""
    if s == "neuf":
        m.append(_mot("piece", "Où sont les cordons ?", "vide"))
        return m, "piece", ""
    p = cas["params"]
    refus_dp = bool((res or {}).get("deux_plats") and (res or {}).get("deux_plats", {}).get("refus"))
    if s == "plat":
        dp = deux_plats(cas)
        piece = {"symetrie": "2 plats sur âme, symétriques", "par_plat": "2 plats sur âme, efforts par plat"}.get(dp, "Plat sur âme")
        # (07/12/2026) au téléphone : « 2 plats » (par plat) — « 2 plats, par plat soudés en C » se lisait mal ; le mot
        # charge dit « efforts de chaque plat »
        court = {"symetrie": "2 plats sym.", "par_plat": "2 plats"}.get(dp)
        m.append(_mot("piece", piece, "refus" if refus_dp else "ok", court))
        m.append(_mot("forme", nom_forme_plat(cas), avant=" soudés " if dp else " soudé "))
        d = (p.get("prereglage") or {}).get("dims") or {}
        nom = (p.get("prereglage") or {}).get("nom")
        dims = f"{nb(d.get('l_haut'))} / {nb(d.get('h'))} / {nb(d.get('l_bas'))}" if nom in ("c_gauche", "c_droit") else f"{nb(d.get('b'))} × {nb(d.get('h'))}"
        m.append(_mot("dims", dims, avant=" "))
        passes = (res or {}).get("passes") or []
        angles = (res or {}).get("angles") or []
        if angles:
            n = len(passes)
            tous = all(a["continu"] for a in angles)
            m.append(_mot("passes", "1 passe" if n == 1 else f"{n} passes", bascule={"chemin": "passes", "valeur": "separees" if tous else "continue"},
                          avant="·"))
        m.append(_mot("gorge", texte_gorge(cas, s), avant="·"))
        tc = texte_charge(cas)
        e = cas.get("efforts") or {}
        if tc is None:
            m.append(_mot("charge", "charge ?", "vide", avant="·"))
        elif dp == "symetrie":
            vy = par_plat(res, "Vy")
            m.append(_mot("charge", f"{tc} au total", sous=f"({nb(vy)} par plat)" if vy and not refus_dp else None,
                          court=f"{tc} ({nb(vy)}/plat)" if vy and not refus_dp else None, avant="·"))
        elif dp == "par_plat":
            # (au téléphone, la forme courte : les efforts de chaque plat sont dans l'éditeur du mot — la longue ne tenait
            #  pas sur la largeur de l'écran)
            m.append(_mot("charge", _texte_par_plat(cas) or tc, court="efforts de chaque plat", avant="·"))
        else:
            m.append(_mot("charge", tc, avant="·"))
        m.append(_mot("position", texte_position(cas, s), avant=" "))
        chaine, debut = "forme dims gorge charge position", "dims"
    elif s in ("tube", "profil"):
        d = (p.get("prereglage") or {}).get("dims") or {}
        rec = CAT.par_nom().get(str(d.get("profil", "")))
        fam = rec["famille"] if rec else ""
        nomp = nom_profil(d.get("profil", ""))
        m.append(_mot("piece", f"Tube {nomp}" if fam.startswith(("CHS", "SHS", "RHS")) else nomp))
        m.append(_mot("pose", _texte_pose(cas), avant=" "))
        m.append(_mot("forme", nom_forme_tube(cas, res) if s == "tube" else "tout autour", avant=" · soudé "))
        m.append(_mot("gorge", texte_gorge(cas, s), avant="·"))
        tc = texte_charge(cas)
        m.append(_mot("charge", "charge ?" if tc is None else tc, "vide" if tc is None else "ok", avant="·"))
        m.append(_mot("position", texte_position(cas, s), "vide" if charge_absente(cas) else "ok", avant=" "))
        # (la pose et la forme ont leur valeur — debout, tout autour — : on les touche pour les changer, la chaîne
        #  « Suivant › » va du profilé à la gorge, la charge, la hauteur : P6 en 8 gestes)
        chaine, debut = "piece gorge charge position", "piece"
    elif s == "libre":
        els = [el for el in elements(cas) if LB.est_actif(el)]
        n, passes = len(els), p.get("passes") or {}                       # (les tronçons d'une passe se donnent pour elle, ``libres.c8``)
        trs = _par_troncons([LB._tr(passes.get(str(el.get("passe") or "")) or el) for el in els])
        m.append(_mot("piece", "Cordons libres"))
        m.append(_mot("forme", f"{n} cordon{'s' if n > 1 else ''}" + (f" {trs}" if trs else ""), avant="·"))
        m.append(_mot("gorge", texte_gorge(cas, s), avant="·"))
        tc = texte_charge(cas)
        m.append(_mot("charge", "charge ?" if tc is None else tc, "vide" if tc is None else "ok", avant="·"))
        m.append(_mot("position", texte_position(cas, s), avant=" "))
        chaine, debut = "forme gorge charge position", "forme"
    else:
        cfg = cas["config"]
        m.append(_mot("piece", f"{CF.CONFIGS[cfg]['libelle']} {cfg}"))
        m.append(_mot("dims", _texte_geometrie(cas), avant="·"))
        m.append(_mot("forme", _texte_soudure(cas), avant="·"))
        tc = texte_charge(cas)
        m.append(_mot("charge", "charge ?" if tc is None else tc, "vide" if tc is None else "ok", avant="·"))
        chaine, debut = "dims forme charge", "dims"
    k = methode_cle(cas)
    mt = METHODES[k]
    km = nb((cas.get("methode") or {}).get("k", K.K_BUREAU))
    m.append(_mot("methode", mt[0].format(k=km), court=mt[1].format(k=km), avant="·"))
    m.append(_mot("acier", texte_acier(cas), avant="·"))
    return m, chaine, debut


def par_plat(res: Optional[Dict], k: str) -> Optional[float]:
    """L'effort ``k`` d'UN plat que le moteur a nommé (``deux_plats.par_plat`` : ½ du total, symétrie établie) ; None
    sans deux plats symétriques ou sur un partage refusé."""
    dp = (res or {}).get("deux_plats") or {}
    pp = dp.get("par_plat") or []
    if dp.get("mode") != "symetrie" or dp.get("refus") or not pp:
        return None
    v = (pp[0].get("efforts") or {}).get(k)
    return float(v) if v else None


def _texte_par_plat(cas: Dict) -> Optional[str]:
    dp = (cas.get("params") or {}).get("deux_plats") or {}
    plats = dp.get("plats") or []
    out = []
    for pl in plats:
        e = pl.get("efforts") or {}
        fs = [f"{n} {nbs(e.get(k))}" for k, n in (("Vy", "Vy"), ("Vx", "Vx"), ("N", "N")) if float(e.get(k, 0) or 0)]
        ms = [f"{n} {nbs(e.get(k))}" for k, n in (("Mz", "Mz"), ("Mx", "Mx"), ("My", "My")) if float(e.get(k, 0) or 0)]
        t = " · ".join(x for x in ((" · ".join(fs) + " kN") if fs else "", (" · ".join(ms) + " kN·m") if ms else "") if x) or "aucune charge"
        out.append(f"{t} {pl.get('nom', '')}".strip())
    return " ; ".join(out) or None


def _texte_pose(cas: Dict) -> str:
    p = cas.get("params") or {}
    pose = p.get("pose", "debout") or "debout"
    if pose == "perso":
        axe = (p.get("base") or {}).get("axe") or (p.get("base") or {}).get("n") or [0, 0, 1]
        return f"orientation libre, axe ({' ; '.join(nb(x) for x in axe)})"
    inc = p.get("inclinaison") or {}
    if inc and float(inc.get("angle") or 0):
        return f"incliné {nb(inc['angle'])}° autour de {inc.get('axe', 'Y')}"
    return dict(POSES).get(pose, "orientation libre")


def _texte_geometrie(cas: Dict) -> str:
    p, cfg = cas["params"], cas["config"]
    if cfg == "C1":
        return f"b {nb(p['b'])} · L {nb(p['L_rec'])} · t {nb(p['tB'])} / {nb(p['tA'])}"
    if cfg == "C2":
        return f"l {nb(p['l'])} · t {nb(p['tB'])} / {nb(p['tA'])}"
    if cfg == "C3":
        return f"plat {nb(p['h'])} × {nb(p['t'])} sur {nom_profil(p['poteau']) if p.get('poteau') else 'plat'} · e {nb(p['e'])}"
    if cfg == "C4":
        return f"{nb(p['bx'])} × {nb(p['by'])} × {nb(p['t'])}"
    if cfg in ("C5", "C6"):
        return f"{nom_profil(p.get('profil', ''))} · platine {nb(p['tp'])}"
    if cfg == "C7":
        return f"b {nb(p['b'])} × t {nb(p['t'])}"
    return ""


def _texte_soudure(cas: Dict) -> str:
    p, cfg = cas["params"], cas["config"]
    def jon(cle, ca, cp, cr):
        j = p.get(cle, "angle")
        if j == "angle":
            return f"a {nb(p.get(ca))}"
        if j == "partielle":
            return f"p {nb(p.get(cp))}" + (f" + a {nb(p.get(cr))}" if float(p.get(cr) or 0) else "")
        return "pleine pénétration"

    def tr(cle, jonction, avant):
        # (une pleine pénétration n'a pas de tronçons : leur champ n'y est pas montré, le calcul ne les lit pas)
        t = _par_troncons([LB._tr(p, cle)]) if p.get(jonction, "angle") != "pleine" else ""
        return avant + t if t else ""
    if cfg == "C1":
        return f"a {nb(p['a'])} · frontaux {int(p.get('frontaux', 1))}" + (tr("troncons", "", " · latéraux ") if p.get("lateraux", True) else "")
    if cfg in ("C2", "C3"):
        return jon("jonction", "a", "p", "renfort") + (" · deux faces" if p.get("deux_cordons", True) else " · une face") + tr("troncons", "jonction", " · ")
    if cfg == "C4":
        return f"a {nb(p['a'])} · " + (", ".join(c for c in p.get("cotes", [])) or "aucun côté") + tr("troncons", "", " · ")
    if cfg == "C5":
        return ("semelles " + jon("jonction_semelles", "a_f", "p_f", "renfort_f") + (", extérieur seul" if p.get("semelles", "deux faces") != "deux faces" else "")
                + tr("troncons_semelles", "jonction_semelles", ", ")
                + (" · âme " + jon("jonction_ame", "a_w", "p_w", "renfort_w") + tr("troncons_ame", "jonction_ame", ", ") if p.get("ame", True) else ""))
    if cfg == "C6":
        return "pourtour " + jon("jonction", "a", "p", "renfort") + tr("troncons", "jonction", " · ")
    if cfg == "C7":
        return ("pleine pénétration" if p.get("penetration", "pleine") == "pleine" else
                f"partielle p {nb(p.get('p'))} · " + ("deux faces" if p.get("deux_faces", True) else "une face"))
    return ""


def texte(cas: Dict, res: Optional[Dict], nom_cas: str = "", court: bool = False) -> str:
    """La phrase en UNE ligne de texte (le titre de la note PDF, le résumé du .stab) : les mêmes mots que l'écran."""
    ms, _, _ = mots(cas, res, nom_cas or "")
    out = ""
    for w in ms[1:]:
        t = w["court"] if court and w["court"] else w["texte"] + (f" {w['sous']}" if w.get("sous") else "")
        av = w.get("avant") or ""
        out += (" · " if av == "·" else av) + t if out else t
    return re.sub(r"[ \t\n]+", " ", out).strip()             # (les insécables d'un nombre et de son unité restent)


def phrase_html(cas: Dict, res: Optional[Dict], nom_cas: str) -> str:
    """La phrase posée dans la page : des <button class="sdr-mot" data-sd-mot> et leurs liants."""
    ms, chaine, debut = mots(cas, res, nom_cas)
    h = []
    for w in ms:
        av = w.get("avant") or ""
        if av == "·":
            h.append('<span class="sdr-sep" aria-hidden="true">·</span>')
        elif av:
            h.append(f'<span class="sdr-lien">{esc(av)}</span>')
        b = w.get("bascule")
        attrs = (f' data-sd-bascule="{attr(b)}" aria-label="{esc(w["texte"])} : basculer"' if b else ' aria-expanded="false"')
        sous = f'<span class="sdr-sous">{esc(w["sous"])}</span>' if w.get("sous") else ""
        # (07/12/2026) une forme courte dit tout ce qu'elle a à dire (« Vy −65 kN (−32,5/plat) ») : le « sous » ne suit que la longue
        # (étape 5) la charge porte ses symboles, avec leur indice (« Vy −32,5 kN » : V<sub>y</sub>), comme la carte et le dessin
        # (27/12/2026, réunion de l'étape 5) … et ce texte composé est UN élément : le mot est une rangée (inline-flex), où un indice nu
        # devenait une pièce à part — « V », « y », « −32,5 kN » se lisaient « Vy−32,5 kN », l'indice sur la ligne et l'espace perdue
        dit = (lambda t: f"<span>{C.phrase(t)}</span>") if w["mot"] == "charge" else esc
        corps = (f'<span class="sdr-long">{dit(w["texte"])}{sous}</span><span class="sdr-court">{dit(w["court"])}</span>' if w.get("court")
                 else dit(w["texte"]) + sous)
        if b:
            corps += '<span class="sdr-sous" aria-hidden="true">⇄</span>'
        h.append(f'<button type="button" class="sdr-mot" data-sd-mot="{w["mot"]}" data-etat="{w["etat"]}"{attrs}>{corps}</button>')
    neuf = ' data-sd-neuf=""' if sorte(cas) == "neuf" else ""
    return (f'<div id="sdr-phrase" class="sdr-phrase" role="group" aria-label="Le cas en une phrase" data-sd-chaine="{chaine}" '
            f'data-sd-debut="{debut}"{neuf}>{"".join(h)}</div>')


# ------------------------------------------------------------------ les briques des éditeurs
def section(k: str, titre: str, contenu: str, pied: bool = True) -> str:
    return (f'<section class="sdr-ed" data-sd-ed="{k}" aria-label="{esc(titre)}" tabindex="-1">'
            f'<header class="sdr-ed-h"><b>{esc(titre)}</b><button type="button" class="sdr-x" data-sd-act="fermer" aria-label="Fermer" title="Fermer (Échap)">✕</button></header>'
            f'<div class="sdr-ed-c">{contenu}</div>'
            + ('<footer class="sdr-ed-p"><button type="button" class="btn" data-sd-act="suivant">Suivant ›</button>'
               '<button type="button" class="btn primary" data-sd-act="ok">OK</button></footer>' if pied else "")
            + "</section>")


def champ(chemin: str, k: str, nom: str, unite: str, valeur, mini=None, sens: Optional[Dict] = None, vide: bool = False,
          facultatif: bool = False, indication: str = "entière") -> str:
    """Un champ numérique : son nom, le nombre (virgule), l'unité ; ``sens`` : deux boutons liés au même nombre."""
    v = "" if valeur is None else val(valeur)
    bornes = f' data-min="{mini}"' if mini is not None else ""
    if vide:
        # (07/12/2026) un champ « vide = automatique » (la longueur soudée d'un bord, une épaisseur inconnue) : son
        # <input> est celui de ``commun.num`` (auto), la seule source de ce comportement (tests/test_note_garde_corps.py) —
        # l'écran y ajoute son nom de champ (data-sd-champ), rien d'autre
        m = re.search(r"<input [^>]*>", C.num(chemin.split("/"), valeur, mini=mini, auto=indication))
        entree = m.group(0)[:-1] + (f' data-sd-champ="{esc(k)}"{" data-sd-facultatif" if facultatif else ""} autocomplete="off" '
                                    f'aria-label="{esc(nom)}{f" ({unite})" if unite else ""}">')
    else:
        entree = (f'<input data-chemin="{esc(chemin)}" data-sorte="nombre" data-sd-champ="{esc(k)}"{bornes}'
                  f'{" data-sd-facultatif" if facultatif else ""} inputmode="decimal" autocomplete="off" value="{v}"'
                  f' aria-label="{esc(nom)}{f" ({unite})" if unite else ""}">')
    # (réunion de l'étape 5 — la garde des écritures a TROUVÉ : « Vy », « Mz » dans l'éditeur, à côté de « V_y » dans la phrase qu'il ouvre) le
    # nom d'un champ s'écrit comme la phrase l'écrit — un effort avec son indice ; son nom ACCESSIBLE (aria-label) reste du texte
    h = f'<label class="sdr-ch"><span>{C.phrase(nom)}</span><span class="field">{entree}<span class="u">{esc(unite)}</span></span>'

    if sens:
        x = float(valeur or 0.0)
        neg = x < 0 or (x == 0 and sens["defaut"] == "-")
        h += (f'<span class="sdr-sens">'
              f'<button type="button" data-sd-sens="-" data-sd-pour="{esc(k)}" aria-pressed="{str(neg).lower()}" aria-label="{esc(sens["noms"][0])}" tabindex="-1">{sens["glyphes"][0]}</button>'
              f'<button type="button" data-sd-sens="+" data-sd-pour="{esc(k)}" aria-pressed="{str(not neg).lower()}" aria-label="{esc(sens["noms"][1])}" tabindex="-1">{sens["glyphes"][1]}</button></span>')
    return h + "</label>"


def choix(chemin: str, liste: Sequence[Tuple[str, str]], courant, extra: str = "") -> str:
    out = []
    for v, t in liste:
        on = str(v) == str(courant)
        # (data-sorte « choix » : la sorte du champ, comme les segments des autres écrans — l'établi et les tests la lisent)
        out.append(f'<button type="button"{" class=" + chr(34) + "on" + chr(34) if on else ""} data-chemin="{esc(chemin)}" data-sorte="choix" data-valeur="{esc(v)}" '
                   f'aria-pressed="{"true" if on else "false"}"{extra}>{t}</button>')
    return f'<div class="sdr-choix" role="group">{"".join(out)}</div>'


def _ic(corps: str) -> str:
    return f'<svg viewBox="0 0 46 34" aria-hidden="true">{corps}</svg>'


_PL = '<rect x="13" y="7" width="20" height="20" fill="#D2DAE2" stroke="#33415C" stroke-width="1"/>'


def _c(x, y, w, h) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#D98A00"/>'


ICONES = {
    "ligne": _ic(_PL + _c(13, 27, 20, 3)),
    "paralleles": _ic(_PL + _c(13, 4, 20, 3) + _c(13, 27, 20, 3)),
    "c_gauche": _ic(_PL + _c(13, 4, 20, 3) + _c(33, 7, 3, 20) + _c(13, 27, 20, 3)),
    "c_droit": _ic(_PL + _c(13, 4, 20, 3) + _c(10, 7, 3, 20) + _c(13, 27, 20, 3)),
    "rectangle": _ic(_PL + _c(13, 4, 20, 3) + _c(33, 7, 3, 20) + _c(13, 27, 20, 3) + _c(10, 7, 3, 20)),
    "cercle": _ic('<circle cx="23" cy="17" r="11" fill="none" stroke="#D98A00" stroke-width="3.2"/><circle cx="23" cy="17" r="8.5" fill="#D2DAE2" '
                  'stroke="#33415C"/><circle cx="23" cy="17" r="6" fill="#fff" stroke="#33415C"/>'),
    "profile": _ic('<path d="M14 6h18v4h-7v14h7v4H14v-4h7V10h-7z" fill="#D2DAE2" stroke="#D98A00" stroke-width="2"/>'),
    "perso": _ic('<path d="M9 26 L18 10 L30 16 L38 8" fill="none" stroke="#D98A00" stroke-width="2.6"/><circle cx="9" cy="26" r="2.6" fill="#fff" '
                 'stroke="#2B4BCF"/><circle cx="18" cy="10" r="2.6" fill="#fff" stroke="#2B4BCF"/><circle cx="30" cy="16" r="2.6" fill="#fff" '
                 'stroke="#2B4BCF"/><circle cx="38" cy="8" r="2.6" fill="#fff" stroke="#2B4BCF"/>'),
}


def tuiles(cas: Dict) -> str:
    cur = tuile_de(cas)
    t = "".join(f'<button type="button" data-sd-tuile="{k}" data-chemin="prereglage" data-valeur="{k}"{" class=" + chr(34) + "on" + chr(34) if k == cur else ""}>'
                f'{ICONES[k]}<span>{esc(n)}</span></button>' for k, n in TUILES)
    g = "".join(f'<button type="button" data-sd-tuile="{c}" data-chemin="config" data-valeur="{c}"'
                f'{" class=" + chr(34) + "on" + chr(34) if cas.get("config") == c and sorte(cas) == "gabarit" else ""} title="{esc(CF.CONFIGS[c]["libelle"])}">{c}</button>'
                for c in GABARITS)
    return (f'<div class="sdr-tuiles" role="group" aria-label="Où sont les cordons">{t}</div>'
            f'<div class="sdr-gabarits"><span>Gabarits</span>{g}</div>')


def propositions() -> str:
    suite = {"role": "gorges", "etapes": list(GORGES_PROPOSEES), "sortie": "#sdr-gorges"}
    return (f'<div class="sdr-propositions" data-suite-hote><button type="button" class="sdr-bouton" data-suite="{attr(suite)}" hidden>gorges</button>'
            '<div class="sdr-gorges" id="sdr-gorges" role="group" aria-label="Gorges proposées"></div></div>')


# ------------------------------------------------------------------ les éditeurs
def editeurs(etat: Dict, cas: Dict, res: Optional[Dict], champs_gabarit: Optional[Dict] = None, niveaux: Optional[List[str]] = None) -> str:
    """Les éditeurs de tous les mots (rendus tous, la page montre celui du mot ouvert). ``champs_gabarit`` : les champs de
    l'écran d'avant pour un gabarit (``api_web/soudures._champs_gabarit``), aux chemins de l'écran Streamlit."""
    s = sorte(cas)
    out = [section("cas", "Les cas de la note", _editeur_cas(etat, niveaux), pied=False)]
    if s in ("neuf", "plat", "libre", "gabarit"):
        c = tuiles(cas)
        if s == "plat":
            dp = deux_plats(cas) or "un"
            # (07/12/2026) deux plats : le choix ouvre aussitôt le mot charge (``data-sd-suite``), on tape le total — trois gestes,
            # le visé du § 0.2 (avant : quatre, le mot charge se touchait à la main)
            c += choix("deux_plats/mode", (("un", "1 plat"), ("symetrie", "2 plats symétriques"), ("par_plat", "2 plats, efforts par plat")), dp).replace(
                'data-valeur="symetrie"', 'data-valeur="symetrie" data-sd-suite="charge"').replace(
                'data-valeur="par_plat"', 'data-valeur="par_plat" data-sd-suite="charge"')
        if s == "gabarit" and champs_gabarit:
            c += champs_gabarit.get("type", "")
        out.append(section("piece", "Où sont les cordons", c, pied=False))
    if s == "plat":
        out += _editeurs_plat(cas, res)
    elif s in ("tube", "profil"):
        out += _editeurs_tube(cas, res, s)
    elif s == "libre":
        out += _editeurs_libre(cas, res, champs_gabarit or {})
    elif s == "gabarit":
        g = champs_gabarit or {}
        out.append(section("dims", "La géométrie", g.get("geo", "")))
        out.append(section("forme", "La soudure", g.get("so", "")))
        out.append(section("charge", "La charge", g.get("efforts", "")))
    if s != "neuf":
        out.append(section("methode", "La méthode", _editeur_methode(cas, champs_gabarit or {})))
        out.append(section("acier", "L'acier", _editeur_acier(cas, s, champs_gabarit or {})))
    return f'<div id="sdr-editeur" class="sdr-editeur" aria-live="off">{"".join(out)}</div>'


def _editeur_cas(etat: Dict, niveaux: Optional[List[str]] = None) -> str:
    """La liste des cas, chacun à la couleur de son verdict (spécification § 4.1 ; ``niveaux`` : ``soudures.niveau_cas`` de
    chaque cas, celui que le moteur décide), « + Cas », copier, supprimer, le nom du cas ouvert."""
    cas = etat["cas"]
    nv = list(niveaux or [])
    lignes = "".join(f'<button type="button" data-activer="{i}"{" class=" + chr(34) + "on" + chr(34) + " aria-pressed=" + chr(34) + "true" + chr(34) if i == etat["actif"] else ""}'
                     f'{f" data-niveau={chr(34)}{esc(nv[i])}{chr(34)}" if i < len(nv) and nv[i] else ""}>'
                     f'{esc(c.get("nom") or f"S{i + 1}")}</button>' for i, c in enumerate(cas))
    actions = ('<button type="button" class="sdr-bouton" data-ajouter>+ Cas</button><button type="button" class="sdr-bouton" data-dupliquer>Copier</button>'
               + (f'<button type="button" class="sdr-bouton" data-supprimer="{etat["actif"]}" data-confirmer="Supprimer ce cas de la note ?">Supprimer</button>' if len(cas) > 1 else ""))
    nom = ET_nom(etat)
    return (f'<div class="sdr-choix sdr-cas" role="group" aria-label="Les cas">{lignes}</div><div class="sdr-choix">{actions}</div>'
            f'<label class="sdr-ch sdr-nom"><span>nom du cas</span><span class="field text"><input data-chemin="nom" data-sorte="texte" value="{esc(nom)}" '
            'autocomplete="off" aria-label="Nom du cas"></span></label>'
            + C.fichier(["import"], "Importer un ancien fichier (.json)", ".json"))


def ET_nom(etat: Dict) -> str:
    c = etat["cas"][etat["actif"]]
    return c.get("nom") or f"S{etat['actif'] + 1}"


def _recouvrement(cas: Dict, res: Optional[Dict]) -> str:
    """Un cordon de plus de 150·a (§4.11) : la réponse donnée dans la carte se relit et se change ici (24/12/2026)."""
    rec = cas["params"].get("recouvrement")
    if rec is None or not ((res or {}).get("pieces") or {}).get("longs"):
        return ""
    return choix("recouvrement", (("1", "recouvrement (βLw)"), ("0", "pas de recouvrement")), "1" if rec else "0")


def _editeurs_plat(cas: Dict, res: Optional[Dict]) -> List[str]:
    p = cas["params"]
    d = (p.get("prereglage") or {}).get("dims") or {}
    nom = (p.get("prereglage") or {}).get("nom")
    b = bords_par_id(cas)
    ids = [i for i in ("haut", "droite", "bas", "gauche") if i in b]
    out = []
    lignes = "".join(f'<div class="sdr-bord"><b>{NOMS_BORDS[i]}</b>{choix(f"bords/{i}/actif", (("1", "soudé"), ("0", "libre")), "1" if LB.est_actif(b[i]) else "0")}</div>'
                     for i in ids)
    tr = "".join(champ(f"bords/{i}/longueur", f"L_{i}", f"soudé sur {NOMS_BORDS[i]}", "mm", (b[i].get("portion") or {}).get("longueur"), vide=True)
                 for i in ids if LB.est_actif(b[i]))
    out.append(section("forme", "Les bords soudés", f'<div class="sdr-bords">{lignes}</div>'
                       f'<details data-sd-pli="troncons"><summary>une partie du bord</summary><div class="sdr-champs">{tr}</div></details>'
                       + _recouvrement(cas, res)))
    if nom in ("c_gauche", "c_droit"):
        dims = (champ("dims/l_haut", "l_haut", "haut", "mm", d.get("l_haut"), mini=20) + champ("dims/h", "h", "hauteur", "mm", d.get("h"), mini=20)
                + champ("dims/l_bas", "l_bas", "bas", "mm", d.get("l_bas"), mini=20))
    else:
        dims = champ("dims/b", "b", "longueur", "mm", d.get("b"), mini=20) + champ("dims/h", "h", "hauteur", "mm", d.get("h"), mini=20)
    out.append(section("dims", "Le plat", f'<div class="sdr-champs">{dims}</div>'))
    angles = (res or {}).get("angles") or []
    tous = bool(angles) and all(a["continu"] for a in angles)
    out.append(section("passes", "Les passes", choix("passes", (("separees", "une par bord"), ("continue", "une passe autour des angles")),
                                                     "continue" if tous else "separees")))
    soudes = [i for i in ids if LB.est_actif(b[i])]
    # (07/12/2026, relecture) « par cordon » choisi : un champ par bord soudé, même si les gorges sont encore égales —
    # avant, le choix ne changeait rien (un seul champ « a », « même gorge » rallumé)
    unique = (cas.get("ecran") or {}).get("gorge") != "par_cordon" and len({float(b[i].get("a", 0)) for i in soudes}) <= 1
    a0 = float(b[soudes[0]].get("a", 0)) if soudes else float(d.get("a_haut", d.get("a", 5)) or 5)
    g = f'<div class="sdr-champs">{champ("a", "a", "a", "mm", a0, mini=3)}</div>' if unique else ""
    if not unique:
        g += '<div class="sdr-champs">' + "".join(champ(f"bords/{i}/a", f"a_{i}", f"a {NOMS_BORDS[i]}", "mm", b[i].get("a"), mini=3) for i in soudes) + "</div>"
    g += choix("gorge/mode", (("unique", "même gorge"), ("par_cordon", "par cordon")), "unique" if unique else "par_cordon") + propositions()
    out.append(section("gorge", "La gorge", g))
    out.append(section("charge", "La charge", _charge_plan(cas, res)))
    out.append(section("position", "Le point de charge", '<div class="sdr-champs">'
                       + champ("position/e", "e", "distance au plat", "mm", d.get("e", 0))
                       + champ("position/dy", "dy", "plus haut que le milieu", "mm", d.get("dy", 0), facultatif=True)
                       + champ("position/z", "z", "hauteur hors du plan z", "mm", p.get("zR", 0), facultatif=True) + "</div>"))
    return out


def _bloc_plan(pfx: str, e: Dict, k: str = "", total: bool = False) -> str:
    """Les efforts dans le plan : Vy (et son sens ↓ ↑), puis Vx et Mz, facultatifs (la chaîne « Suivant › » passe à côté) ;
    ``k`` : le préfixe des clés de champ (celles que l'écho du dessin suit : « V », « H », « M ») ; ``total`` : deux plats
    symétriques, on saisit la charge du GROUPE (« Vy au total » — 07/12/2026, relecture : le champ disait « Vy » seul)."""
    t = " au total" if total else ""
    return ('<div class="sdr-champs">' + champ(f"{pfx}/Vy", f"{k}V", f"Vy{t}", "kN", e.get("Vy"), sens=SENS["V"])
            + champ(f"{pfx}/Vx", f"{k}H", f"Vx{t}", "kN", e.get("Vx"), sens=SENS["H"], facultatif=True)
            + champ(f"{pfx}/Mz", f"{k}M", f"Mz{t}", "kN·m", e.get("Mz"), sens=SENS["M"], facultatif=True) + "</div>")


def _bloc_hors(pfx: str, e: Dict, pli: str, k: str = "") -> str:
    return (f'<details data-sd-pli="{pli}"><summary>hors plan</summary><div class="sdr-champs">'
            + champ(f"{pfx}/N", f"{k}N", "N", "kN", e.get("N"), sens=SENS["N"])
            + champ(f"{pfx}/Mx", f"{k}Mx", "Mx", "kN·m", e.get("Mx")) + champ(f"{pfx}/My", f"{k}My", "My", "kN·m", e.get("My"))
            + "</div></details>")


def _charge_plan(cas: Dict, res: Optional[Dict] = None) -> str:
    """La charge dans le plan (Vy, Vx, Mz ; replié : N, Mx, My) ; deux plats « par plat » : un bloc par plat ; deux plats
    symétriques : la charge du groupe (« au total ») et, dessous, celle d'UN plat, que le moteur nomme."""
    # (07/12/2026) une charge pas encore posée : des champs vides, pas « 0 » (« charge ? » : rien n'est saisi)
    e = {} if charge_absente(cas) else (cas.get("efforts") or {})
    dp = deux_plats(cas)
    en_g = (cas["params"].get("efforts_en") or "R") == "G"
    # (07/12/2026, relecture) « hors plan » et la bascule « en un point · torseur en G » sur UNE ligne : au doigt, la feuille
    # du mot charge laissait 76 px au dessin (55 px en 390 × 500)
    bascule = choix("charge/enG", (("0", "en un point"), ("1", "torseur en G")), "1" if en_g else "0")
    if dp == "symetrie":
        pp = [f"{n} {nbs(v)} {u}" for n, u in (("Vy", "kN"), ("Vx", "kN"), ("Mz", "kN·m")) if (v := par_plat(res, n))]
        h = (_bloc_plan("efforts", e, total=True)
             + (f'<p class="sdr-note sdr-par-plat" data-sd-par-plat>par plat (½) : {C.phrase(" · ".join(pp))}</p>' if pp else "")
             + f'<div class="sdr-ligne">{_bloc_hors("efforts", e, "horsplan")}{bascule}</div>')
    elif dp == "par_plat":
        plats = ((cas["params"].get("deux_plats") or {}).get("plats") or [])
        h = ""
        for i, pl in enumerate(plats[:2]):
            h += (f'<b class="sdr-sous-t">{esc(pl.get("nom", ""))}</b>' + _bloc_plan(f"plats/{i}", pl.get("efforts") or {}, f"p{i}")
                  + _bloc_hors(f"plats/{i}", pl.get("efforts") or {}, f"horsplan{i}", f"p{i}"))
        h += f'<div class="sdr-ligne">{bascule}</div>'
    else:
        h = _bloc_plan("efforts", e) + f'<div class="sdr-ligne">{_bloc_hors("efforts", e, "horsplan")}{bascule}</div>'
    return h


def _lignes_catalogue(familles: Sequence[str], cur: str) -> Tuple[str, str]:
    fams = [f for f in familles]
    lignes = []
    for n, r in CAT.par_nom().items():
        if r["famille"] not in fams:
            continue
        if r["famille"] == "CHS":
            info = f"Ø {fr(r['d'], 1)} · racine r {fr(r['d'] / 2, 2)}"
        elif r.get("tw") is not None and r.get("h"):
            info = f"h {nb(r['h'])} · b {nb(r['b'])}"
        else:
            info = f"{nb(r.get('b'))} × {nb(r.get('h'))} × {nb(r.get('t'))}"
        on = ' class="on"' if n == cur else ""
        lignes.append(f'<button type="button" data-sd-ligne="{esc(nom_profil(n))}" data-sd-famille="{esc(r["famille"])}" data-chemin="profil" '
                      f'data-valeur="{esc(n)}" data-sd-suite{on}><span>{esc(nom_profil(n))}</span><small>{info}</small></button>')
    filtres = "".join(f'<button type="button" data-sd-famille="{f}" aria-pressed="false">{f}</button>' for f in fams)
    return filtres, "".join(lignes)


def _editeurs_tube(cas: Dict, res: Optional[Dict], s: str) -> List[str]:
    p = cas["params"]
    d = (p.get("prereglage") or {}).get("dims") or {}
    out = []
    filtres, lignes = _lignes_catalogue(FAMILLES_TUBE if s == "tube" else FAMILLES_PROFIL, str(d.get("profil", "")))
    out.append(section("piece", "La pièce soudée", tuiles(cas)
                       + f'<div class="sdr-cherche"><span class="field"><input data-sd-cherche inputmode="decimal" autocomplete="off" placeholder="88, 114…" '
                         f'aria-label="Chercher un profil"></span>{filtres}</div><div class="sdr-lignes" role="group" aria-label="Catalogue">{lignes}</div>',
                       pied=False))
    pose = p.get("pose", "debout") or "debout"
    inc = p.get("inclinaison") or {}
    cle_pose = "incline" if inc and float(inc.get("angle") or 0) else pose
    c = choix("pose", POSES + (("perso", "orientation libre"),), cle_pose)
    if cle_pose == "incline":
        c += '<div class="sdr-champs">' + champ("pose/angle", "incl", "angle α", "°", inc.get("angle", 30)) + "</div>"
    elif cle_pose == "perso":
        # (07/12/2026, cahier § 3) l'orientation libre : l'axe du joint (la normale, celle du tube) en X, Y, Z du chantier ;
        # le moteur en fait une base directe (u, v, n)
        axe = (p.get("base") or {}).get("axe") or (p.get("base") or {}).get("n") or [0, 0, 1]
        c += '<div class="sdr-champs">' + "".join(champ(f"pose/axe/{n}", f"axe{n}", f"axe {n}", "", axe[i]) for i, n in enumerate("XYZ")) + "</div>"
    out.append(section("pose", "La pose", c))
    arcs = (d.get("arcs") or []) if s == "tube" else []
    rond = s == "tube" and PR.est_rond(str(d.get("profil", "")))
    if rond:
        rep = arcs_repartis(arcs) and not d.get("opposes")
        forme = "tout" if not arcs else ("deux" if d.get("opposes") else ("arc" if len(arcs) == 1 else ("repartis" if rep else "arcs")))
        # (07/12/2026, relecture) « un arc » et « × 2 opposés » rouvrent le mot sur « centré à » (la longueur, 40 mm, est
        # déjà là) : 40 mm à 45° en trois gestes ; « n répartis » : n arcs comme le premier, à 360/n degrés
        c = choix("soudure", (("tout", "tout autour"), ("arc", "un arc"), ("deux", "× 2 opposés"), ("repartis", "n répartis")), forme).replace(
            'data-valeur="arc"', 'data-valeur="arc" data-sd-suite="forme:ang0"').replace(
            'data-valeur="deux"', 'data-valeur="deux" data-sd-suite="forme:ang0"').replace(
            'data-valeur="repartis"', 'data-valeur="repartis" data-sd-suite="forme:n"')
        if arcs:
            rec = CAT.par_nom().get(str(d.get("profil", "")))
            c += '<div class="sdr-champs">'
            if rep:
                c += champ("arcs/n", "n", "nombre", "", len(arcs), mini=1)
            for i, a in enumerate(arcs[:1] if rep else arcs):
                suf = f" {i + 1}" if len(arcs) > 1 and not rep else ""
                lg = (champ(f"arcs/{i}/longueur", f"L{i}", f"longueur{suf}", "mm", a.get("longueur")) if a.get("balayage") is None
                      else champ(f"arcs/{i}/balayage", f"L{i}", f"balayage{suf}", "°", a.get("balayage")))
                c += lg + champ(f"arcs/{i}/centre", f"ang{i}", f"centré à{suf}", "°", a.get("centre", 0), facultatif=True)
            c += "</div>"
            # replié : l'arc par son départ et son balayage (les mêmes arcs, une autre façon de les dire)
            dep = ""
            for i, a in enumerate(arcs[:1] if rep else arcs):
                r0 = (rec or {}).get("d", 100.0) / 2.0
                bal = PR.balayage_arc(a, r0)
                suf = f" {i + 1}" if len(arcs) > 1 and not rep else ""
                dep += (champ(f"arcs/{i}/depart", f"dep{i}", f"départ{suf}", "°", round((float(a.get("centre", 0) or 0) - bal / 2.0) % 360.0, 1), facultatif=True)
                        + champ(f"arcs/{i}/balayage", f"bal{i}", f"balayage{suf}", "°", round(bal, 1), facultatif=True))
            c += f'<details data-sd-pli="depart"><summary>départ · balayage</summary><div class="sdr-champs">{dep}</div></details>'
            c += '<div class="sdr-choix"><button type="button" class="sdr-bouton" data-chemin="arcs/+" data-valeur="1" data-sd-suite="forme">+ arc</button></div>'
            if rec and rec.get("d"):
                c += f'<p class="sdr-note">Ø {fr(rec["d"], 1)} · racine r {fr(rec["d"] / 2, 2)} · périmètre {fr(math.pi * rec["d"], 1)} mm</p>'
        out.append(section("forme", "Où est la soudure", c))
    else:
        # (un tube carré, un profilé : tout autour ; une note d'avant qui demandait des arcs à un tube carré est refusée par le
        #  moteur, le bouton la remet tout autour — SOUD-03)
        out.append(section("forme", "Où est la soudure", choix("soudure", (("tout", "tout autour"),), "") if arcs else
                           '<p class="sdr-note">tout autour, une passe fermée</p>'))
        arcs = []
    # la gorge : une pour tous ; ou, s'il y a plusieurs arcs, « par arc » (cahier, scénario 3 : des gorges différentes)
    par_arc = len(arcs) > 1 and ((cas.get("ecran") or {}).get("gorge") == "par_cordon" or len({float(a.get("a", d.get("a", 4)) or 4) for a in arcs}) > 1)
    if par_arc:
        g = '<div class="sdr-champs">' + "".join(champ(f"arcs/{i}/a", f"a{i}", f"a arc {i + 1}", "mm", a.get("a", d.get("a", 4)), mini=3)
                                              for i, a in enumerate(arcs)) + "</div>"
    else:
        g = f'<div class="sdr-champs">{champ("a", "a", "a", "mm", d.get("a", 4), mini=3)}</div>'
    if len(arcs) > 1:
        g += choix("gorge/mode", (("unique", "même gorge"), ("par_cordon", "par arc")), "par_cordon" if par_arc else "unique")
    out.append(section("gorge", "La gorge", g + propositions()))
    e = {} if charge_absente(cas) else (cas.get("efforts") or {})
    ax = (res or {}).get("noms_axes") or ["X", "Y", "Z"]
    c = ('<div class="sdr-champs">' + champ("efforts/FX", "Fx", "Fx", "kN", e.get("FX"), sens=SENS["H"])
         + champ("efforts/FY", "Fy", "Fy", "kN", e.get("FY"), sens=SENS["H"], facultatif=True)
         + champ("efforts/FZ", "Fz", "Fz", "kN", e.get("FZ"), sens=SENS["V"], facultatif=True) + "</div>"
         + '<div class="sdr-ligne"><details data-sd-pli="moments"><summary>moments</summary><div class="sdr-champs">'
         + "".join(champ(f"efforts/M{n}", f"M{n.lower()}", f"M{n.lower()}", "kN·m", e.get(f"M{n}"), sens=SENS["M"]) for n in "XYZ") + "</div></details>"
         + choix("charge/enG", (("0", "en un point"), ("1", "torseur en G")), "1" if (p.get("efforts_en") or "R") == "G" else "0") + "</div>")
    del ax
    out.append(section("charge", "La charge (axes X, Y, Z)", c))
    out.append(section("position", "Le point de charge", '<div class="sdr-champs">' + champ("position/z", "z", "hauteur", "mm", p.get("zR", 0), mini=0) + "</div>"))
    return out


def _editeurs_libre(cas: Dict, res: Optional[Dict], g: Dict) -> List[str]:
    out = [section("forme", "Les cordons", _recouvrement(cas, res) + g.get("elements", ""))]
    els = [el for el in elements(cas) if LB.est_actif(el)]
    soudes = [el for el in els if LB.soudure_de(el) not in LB.ENTIERES]
    if els and not soudes:
        out.append(section("gorge", "La gorge", '<p class="sdr-note">sans objet : pleine pénétration, l\'épaisseur t de la pièce</p>'))
    else:
        a0 = float(soudes[0].get("a", 5)) if soudes else 5.0
        sym = "p" if soudes and all(LB.soudure_de(el) in LB.PENETREES for el in soudes) else "a"
        out.append(section("gorge", "La gorge", f'<div class="sdr-champs">{champ("a", "a", sym, "mm", a0, mini=3)}</div>' + propositions()))
    out.append(section("charge", "La charge", g.get("efforts", "") or _charge_plan(cas)))
    p = cas["params"]
    out.append(section("position", "Le point de charge", '<div class="sdr-champs">'
                       + champ("params/xR", "xR", "x de R", "mm", p.get("xR", 0)) + champ("params/yR", "yR", "y de R", "mm", p.get("yR", 0))
                       + champ("params/zR", "zR", "z de R", "mm", p.get("zR", 0), facultatif=True) + "</div>"))
    return out


def _editeur_methode(cas: Dict, g: Dict) -> str:
    """La méthode : trois choix (EC3 directionnelle, EC3 simplifiée, Bureau) — les deux réglages de l'écran Streamlit
    (``methode/mode``, ``methode/ec``) ; replié, leurs coefficients et l'option du plafond en compression."""
    m = cas["methode"]
    c = choix("methode/mode", ((K.EUROCODE, "EC3 (ELU)"), (K.ELS, "Bureau (service)")), m["mode"])
    c += choix("methode/ec", ((K.DIRECTIONNELLE, "directionnelle"), (K.SIMPLIFIEE, "simplifiée")), m["ec"])
    c += f'<details data-sd-pli="reglages"><summary>coefficients</summary>{g.get("methode", "")}</details>'
    return c


def _editeur_acier(cas: Dict, s: str, g: Dict) -> str:
    c = g.get("aciers", "")
    if s in ("plat", "libre", "tube", "profil"):
        p = cas["params"]
        c += ('<div class="sdr-champs">' + champ("params/tB", "tB", "épaisseur de la pièce soudée", "mm", p.get("tB"), vide=True, facultatif=True, indication="—")
              + champ("params/tA", "tA", "épaisseur du support", "mm", p.get("tA"), vide=True, facultatif=True, indication="—") + "</div>")
    ref = cas.get("referentiel") or RF.defaut()
    c += f'<details data-sd-pli="referentiel"><summary>référentiel</summary>{choix("referentiel/edition", _editions(), ref.get("edition"))}</details>'
    return c


def _editions() -> List[Tuple[str, str]]:
    try:
        return [(k, v) for k, v in RF.EDITIONS.items()]
    except AttributeError:
        return [(RF.defaut()["edition"], "2005 + AC:2009")]


def texte_brut(h: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", h))
