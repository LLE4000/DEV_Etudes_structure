# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « extrême lu sur une grille » côté MOTEUR (lot DH, classe 7 ; plan G2) : ce que le choix de profilé
PUBLIE est-il l'extrême EXACT ?

La référence est EXACTE et INDÉPENDANTE : tests/donnees/barre_extremes_exacts.json, écrit par l'oracle RATIONNEL
(outils/oracle_extremes_exacts.py : la méthode des déplacements en nombres rationnels, les extrêmes aux racines exactes ;
ni le moteur, ni rdm, ni numpy), en chaînes décimales à 12 chiffres significatifs. Cette suite ne lit que ce JSON : elle
tourne sans numpy pour sa référence (le moteur sous essai, lui, charge numpy par acier/profiles/familles.py). L'oracle
figé de NA8 (tests/ref_fleche_zones.json, à 10⁻⁵ près) n'est PAS resserré : une grille fine le passerait ; le JSON exact,
lui, compare à 10⁻⁹.

CE QUI EST COMPARÉ, à 10⁻⁹ en relatif (x : à 10⁻⁹ m près) :
- la flèche de service retenue (statique.fleche) : f, x et le rapport L/n — sur les 35 barres de l'oracle figé, les cas
  construits et les 150 barres « dures » (graine écrite dans le JSON) ; une barre ex aequo (symétrique) accepte chacune
  des lectures que l'oracle donne à 10⁻⁶ près ;
- les cas construits ET les 150 barres dures réduites à G + Q1 (« dure_elu/… », constat de relecture du 16/12/2026) : le
  M_y,Ed (E-My) et le V_z,Ed (E-Vz) publiés contre le plus grand |M| et |V| exacts des combinaisons (6.10) ; le M_Ed du
  sous-tronçon de la formule (E.1) (E-Mb) contre le plus grand |M| exact entre ses bornes ; et l'EN-TÊTE des vues
  (api_web/profil._bande : « M Ed », « V Ed ») contre la vérification ET contre l'exact ;
- (K7.1, garde étendue du 16/12/2026) TOUS les tronçons de toutes les combinaisons (6.10), espionnés là où le moteur les
  passe à l'Eurocode 3 : leur M_max — le M_y,Ed de E-Mb hors (E.1), de 6.61/6.62 et le M_max de M_cr — contre le plus grand
  |M| exact entre leurs bornes, et le δ de C_mi,0 (tableau A.2) contre le plus grand |w| exact de LEUR travée (un tronçon
  dans une travée sans δ est une faute ; un débord, une console n'en ont pas : le moment y est pris constant) ;
- (K7.1, garde étendue) la formule (E.1), tronçon par tronçon et combinaison par combinaison : son DOMAINE — un moment
  d'un seul signe sur le tronçon — contre le signe EXACT (le haut et le bas signés de M entre ses bornes, figés par
  l'oracle : une zone de signe contraire, si courte soit-elle, la met hors domaine ; des sections absentes, un moment lu
  nul, rougissent), ses sous-tronçons (les maintiens de la semelle que le signe exact comprime) et le M_Ed de chacun
  contre le plus grand |M| exact entre ses bornes ;
- (K7.1, garde étendue) les quatre extrêmes SIGNÉS que le dessin cote (le haut et le bas des enveloppes de M et de V :
  api_web/dessin_barre._diagramme) contre l'exact — ils deviennent exacts par construction (l'enveloppe est lue aux sections
  de CHAQUE combinaison), et cette garde en est la preuve (tests/test_grilles.py, JUSTIFIES) ;
- le cas à DEUX racines de θ dans une même part de l'ancien crible de rdm._extremes, près d'un bout libre (console de 2 m),
  sur rdm.poutres DIRECTEMENT, contre sa valeur exacte calculée ici en nombres rationnels (``console_deux_racines``) ;
- M_cr n'est jamais appelé sans M_max (le repli « 801 points ∪ nœuds » de acier/barre/mcr.py, qui n'est pas sur le chemin
  du moteur : tests/test_grilles.py, JUSTIFIES) — mcr.moment_critique est enveloppé pendant les barres, et lève sur
  M_max None.

Chaque écart est une FAUTE de la classe ; celles de 38a8e33 étaient au registre (tests/donnees/registres/barre_extremes.json),
qui ne peut que rétrécir — la correction K7.1 (un chercheur d'extrêmes exact dans rdm/poutres.py) les a retirées.

    /usr/bin/python3.12 tests/test_barre_extremes.py            (une minute environ)

MUTATIONS (jouées dans une copie, 16/12/2026) : voir le rapport de la part P2 et celui de la part A1 (K7.1 : racines de θ
retirées, grille de 400 intervalles, sections de (E.1) retirées — non passées par le moteur, ou non lues —, sommet de V
retiré, ancienne boucle de rdm._extremes, un appel de M_cr sans M_max) ; la garde de l'oracle : un chiffre du JSON retouché, ou l'oracle modifié sans ses sorties, rougit
(empreintes).
"""
import copy
import hashlib
import html
import json
import os
import re
import sys
import time
from fractions import Fraction

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402

NOM = "barre_extremes"
EXACTS = os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json")
ORACLE = os.path.join(RACINE, "outils", "oracle_extremes_exacts.py")
TOL = 1e-9
OK, KO = [], []
VUS = {"troncons": 0, "delta": 0, "enveloppes": 0, "e1": 0, "e1_domaine": 0}   # (ce que l'espion a comparé : un espion aveugle rougit)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:4000].replace("\n", "\n        | ")))


def canon(d) -> str:
    """La forme canonique des résultats — celle d'outils/oracle_extremes_exacts.canon, refaite ici (la suite n'importe pas
    l'oracle)."""
    return json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def proche(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1e-300)


def _facteurs(nom: str) -> dict:
    """« 1,35·G + 1,5·Q » → {"G": 1.35, "Q": 1.5} (le nom d'une combinaison du moteur)."""
    out = {}
    for t in nom.split(" + "):
        t = t.strip()
        m = re.match(r"^([\d,.]+)\s*·\s*(.+)$", t)
        out[(m.group(2) if m else t).strip()] = float(m.group(1).replace(",", ".")) if m else 1.0
    return out


def _combinaison(elu: list, nom_moteur: str):
    """La combinaison de l'oracle qui a les facteurs de celle du moteur (« Poids propre » suit G quand le moteur les a
    réunis en une source : même facteur)."""
    f = _facteurs(nom_moteur)
    for c in elu:
        fo = {k: float(v) for k, v in c["facteurs"].items() if float(v)}
        g = dict(f)
        if "Poids propre" in fo and "Poids propre" not in g and "G" in g:
            g["Poids propre"] = g["G"]
        if all(abs(fo.get(k, 0.0) - v) < 1e-12 for k, v in g.items()) and all(k in g for k in fo):
            return c
    return None


# ====================================================================== les comparaisons, barre par barre
def _rel(pub, ex) -> float:
    """L'écart relatif |publié − exact| / |exact| (1 quand rien n'est publié)."""
    if pub is None or ex is None:
        return 1.0
    return abs(float(pub) - float(ex)) / max(abs(float(ex)), 1e-300)


class SansMmax(Exception):
    """M_cr appelé SANS M_max : le repli « 801 points ∪ nœuds » de acier/barre/mcr.py serait atteint."""


def _espionner(MO, barre: dict):
    """(le résultat du moteur, [(combinaison, x1, x2, |M_y,Ed| (kN·m), flexion d'axe y, [(E.1)])] de CHAQUE tronçon de chaque
    combinaison (6.10)) : ce que le moteur passe à l'Eurocode 3 tronçon par tronçon (``EC.verifier``), apparié au lieu qu'il
    verse aussitôt dans son enveloppe (``Enveloppe.verser`` : la combinaison et les bornes) — la vérification publiée ne garde
    que le tronçon qui gouverne — et ce que la formule (E.1) en a fait (``formule_annexe_e`` : [(son résultat, le tronçon
    qu'elle a lu)], appelée pendant cette vérification). Pendant le calcul, mcr.moment_critique LÈVE sur M_max None
    (``SansMmax``)."""
    from acier.barre import ec3_deversement as DV  # noqa: E402
    from acier.barre import mcr as MCR  # noqa: E402
    vus, attente, courant = [], [], []
    ver0, verser0, mcr0, e10 = MO.EC.verifier, MO.Enveloppe.verser, MCR.moment_critique, DV.formule_annexe_e

    def verifier(d, *a, **k):
        tr = (d.get("deversement") or {}).get("troncon")
        if not (isinstance(tr, dict) and "x0" in tr):
            return ver0(d, *a, **k)
        courant.append((d, []))
        try:
            return ver0(d, *a, **k)
        finally:
            attente.append(courant.pop())

    def formule_annexe_e(d, tr, *a, **k):
        r = e10(d, tr, *a, **k)
        if courant:
            courant[-1][1].append((r, tr))
        return r

    def verser(self, r, lieu, *a, **k):
        if attente and "troncon" in lieu:
            d, e1 = attente.pop()
            vus.append((lieu["combinaison"], lieu["troncon"][0], lieu["troncon"][1], abs(d["MyEd"]) / 1e6, d["flexion"]["y"], e1))
        return verser0(self, r, lieu, *a, **k)

    def moment_critique(*a, **k):
        if k.get("M_max") is None:
            raise SansMmax("moment_critique appelé sans M_max")
        return mcr0(*a, **k)

    MO.EC.verifier, MO.Enveloppe.verser, MCR.moment_critique, DV.formule_annexe_e = verifier, verser, moment_critique, formule_annexe_e
    try:
        return MO.verifier(copy.deepcopy(barre)), vus
    finally:
        MO.EC.verifier, MO.Enveloppe.verser, MCR.moment_critique, DV.formule_annexe_e = ver0, verser0, mcr0, e10


SEUIL_SIGNE = 1e-6               # le seuil de ec3_deversement.formule_annexe_e : |M| sous 10⁻⁶·M_max n'a pas de signe
AVANT_SIGNE = ("console", "appuis qui ne sont pas des fourches", "barre qui n'est pas sur deux appuis sans débord")
E1_JUGES, E1_DOMAINE = 80, 6    # (ce que l'espion doit voir de la formule (E.1) au moins — 91 tronçons jugés, 7 dans le
                                 # domaine le 17/12/2026 : un espion aveugle rougit)


def _intervalle(co: dict, a: float, b: float):
    """L'entrée de l'oracle (``M_intervalles`` de la combinaison ``co``) entre les bornes a et b (m), ou None."""
    return next((i for i in co.get("M_intervalles", []) if abs(float(i["a_m"]) - a) < 1e-9 and abs(float(i["b_m"]) - b) < 1e-9), None)


def _fautes_e1(nom: str, nom_c: str, co: dict, e1: list, M_ex: float) -> list:
    """(K7.1, garde étendue) ce que la formule (E.1) a lu d'un tronçon, contre l'exact : son DOMAINE — le moment d'un seul
    signe sur le tronçon (le test de signe : une zone de signe contraire, si courte soit-elle, la met hors domaine ; un
    tronçon dont les sections manquent, ou lu nul, n'a pas été jugé) —, les bornes de ses sous-tronçons (les maintiens de la
    semelle que le signe EXACT comprime) et le M_Ed de chacun (le plus grand |M| exact entre ses bornes). Un tronçon de
    moment négligeable (sous 10⁻⁹ fois le plus grand de la barre) n'est pas jugé : son taux est nul."""
    out = []
    for F, tr in e1:
        if F.get("raison") in AVANT_SIGNE:                  # (hors domaine avant le test de signe : console, appuis, débord)
            continue
        x0 = float(tr.get("x0", 0.0))
        xb = x0 + tr["L"] / 1e3
        iv = _intervalle(co, x0, xb)
        if iv is None:
            out.append((f"{nom} · (E.1) : un tronçon absent de l'oracle", f"{x0} à {xb} m ({nom_c})", 1.0))
            continue
        Mx, hi, lo = float(iv["M_max_kNm"]), float(iv["M_haut_kNm"]), float(iv["M_bas_kNm"])
        if Mx <= 1e-9 * max(M_ex, 1e-300):
            continue
        VUS["e1"] += 1
        exact = "change" if lo < -SEUIL_SIGNE * Mx and hi > SEUIL_SIGNE * Mx else "un signe"
        lu = {"sections du tronçon non données": "sections absentes", "moment nul": "nul",
              "moment qui change de signe": "change"}.get(F.get("raison"), "un signe")
        if lu != exact:
            out.append((f"{nom} · (E.1) : le domaine (le signe du moment sur le tronçon)",
                        f"tronçon {x0} à {xb} m ({nom_c}) : lu « {lu} » ({F.get('raison') or 'dans le domaine'}) ; exact « {exact} » "
                        f"(M de {lo} à {hi} kN·m)", 1.0))
            continue
        if not F.get("domaine"):
            continue
        VUS["e1_domaine"] += 1
        sens = 1.0 if hi > SEUIL_SIGNE * Mx else -1.0       # > 0 : la semelle haute est comprimée
        L = tr["L"]
        coupes = sorted(x for x, z in tr["maintiens"] if z * sens > 0 and 1e-6 * L < x < L * (1.0 - 1e-6))
        bornes = [0.0] + coupes + [L]
        attendu = list(zip(bornes[:-1], bornes[1:]))
        lus = [(t["a"], t["b"]) for t in F["troncons"]]
        if len(lus) != len(attendu) or any(abs(a - a_) > 1e-6 or abs(b - b_) > 1e-6 for (a, b), (a_, b_) in zip(lus, attendu)):
            out.append((f"{nom} · (E.1) : les sous-tronçons (les maintiens de la semelle comprimée)",
                        f"tronçon {x0} à {xb} m ({nom_c}) : lus {lus} mm ; attendus {attendu} mm", 1.0))
            continue
        for t in F["troncons"]:
            a, b = x0 + t["a"] / 1e3, x0 + t["b"] / 1e3
            ivt = _intervalle(co, a, b)
            if ivt is None:
                out.append((f"{nom} · (E.1) : un sous-tronçon absent de l'oracle", f"{a} à {b} m ({nom_c})", 1.0))
            elif not proche(t["M_Ed"] / 1e6, float(ivt["M_max_kNm"]), TOL) and not (float(ivt["M_max_kNm"]) == 0.0 and t["M_Ed"] <= 1e-3):
                out.append((f"{nom} · (E.1) : M_Ed d'un sous-tronçon", f"{a} à {b} m ({nom_c}) : publié {t['M_Ed'] / 1e6} kN·m ; "
                            f"exact {ivt['M_max_kNm']} kN·m", _rel(t["M_Ed"] / 1e6, ivt["M_max_kNm"])))
    return out


def fautes(nom: str, cas: dict, MO, PROFIL) -> list:
    """[(clé, détail, écart relatif)] : chaque grandeur publiée qui n'est pas l'extrême exact ; l'écart relatif est la
    BORNE que le registre garde (une faute qui s'AGGRAVE rougit, même si elle était déjà là)."""
    out = []
    try:
        r, troncons = _espionner(MO, cas["barre"])
    except SansMmax as e:
        return [(f"{nom} · M_cr appelé sans M_max (le repli de acier/barre/mcr.py)", str(e), 1.0)]
    fl = (r.get("statique") or {}).get("fleche") or {}
    serv = cas.get("service") or []
    if serv:
        f_mm = fl.get("valeur")
        ok = any(f_mm is not None and proche(f_mm, float(s["f_mm"])) and fl.get("x") is not None
                 and abs(fl["x"] - float(s["x_m"])) <= TOL * max(1.0, abs(float(s["x_m"])))
                 and fl.get("rapport") is not None and proche(fl["rapport"], float(s["rapport"])) for s in serv)
        if not ok:
            s = serv[0]
            ecart = (float(s["f_mm"]) - (f_mm or 0.0)) / float(s["f_mm"]) if f_mm is not None else None
            out.append((f"{nom} · flèche de service (f, x, L/n)",
                        f"publié f = {f_mm} mm, x = {fl.get('x')} m, L/{fl.get('rapport')} ; exact f = {s['f_mm']} mm, x = {s['x_m']} m, "
                        f"L/{s['rapport']} ({s['origine']} {s['travee'] or ''}, {s['combinaison']}) ; écart relatif sur |f| "
                        f"{ecart:.3e}" if ecart is not None else "publié sans flèche",
                        max(min(_rel(f_mm, s_["f_mm"]) for s_ in serv),
                            min(_rel(fl.get("rapport"), s_["rapport"]) for s_ in serv))))
    elu = cas.get("elu")
    if not elu:
        return out
    ec3 = r["methodes"]["ec3"]
    ver = {v["id"]: v for v in ec3["verifications"]}
    M_ex = max(float(c["M_max_kNm"]) for c in elu)
    V_ex = max(float(c["V_max_kN"]) for c in elu)
    if "E-My" in ver and not proche(ver["E-My"]["valeur"], M_ex):
        out.append((f"{nom} · E-My (M_y,Ed)", f"publié {ver['E-My']['valeur']} kN·m ; exact {M_ex} kN·m", _rel(ver["E-My"]["valeur"], M_ex)))
    if "E-Vz" in ver and not proche(ver["E-Vz"]["valeur"], V_ex):
        out.append((f"{nom} · E-Vz (V_z,Ed)", f"publié {ver['E-Vz']['valeur']} kN (x = {ver['E-Vz'].get('x')}) ; exact {V_ex} kN",
                    _rel(ver["E-Vz"]["valeur"], V_ex)))
    if "E-Mb" in ver and cas.get("bornes_E1_m"):
        v = ver["E-Mb"]
        m = re.search(r"tronçon ([\d,]+) à ([\d,]+) m", " ".join(v.get("messages") or []))
        if m:
            a, b = (float(t.replace(",", ".")) for t in m.groups())
            vals = [float(i["M_max_kNm"]) for c in elu for i in c.get("M_intervalles", [])
                    if abs(float(i["a_m"]) - a) < 1e-9 and abs(float(i["b_m"]) - b) < 1e-9]
            if vals and not proche(v["valeur"], max(vals)):
                out.append((f"{nom} · E-Mb (M_Ed de (E.1))", f"sous-tronçon {a} à {b} m : publié {v['valeur']} kN·m ; exact {max(vals)} kN·m",
                            _rel(v["valeur"], max(vals))))
            if not vals:
                out.append((f"{nom} · E-Mb (M_Ed de (E.1))", f"le sous-tronçon {a} à {b} m n'est pas dans l'oracle", 1.0))
    # (K7.1, garde étendue) CHAQUE tronçon de chaque combinaison : son M_max, le δ de C_mi,0 de sa travée, et ce que la
    # formule (E.1) en a lu (son domaine, ses sous-tronçons, leur M_Ed)
    for nom_c, x1, x2, M, flex, e1 in troncons:
        VUS["troncons"] += 1
        VUS["delta"] += flex.get("diagramme") == "general"
        co = _combinaison(elu, nom_c)
        if co is None:
            out.append((f"{nom} · tronçon : combinaison introuvable dans l'oracle", nom_c, 1.0))
            continue
        vals = [float(i["M_max_kNm"]) for i in co.get("M_intervalles", [])
                if abs(float(i["a_m"]) - x1) < 1e-9 and abs(float(i["b_m"]) - x2) < 1e-9]
        if not vals:
            out.append((f"{nom} · tronçon : bornes absentes de l'oracle", f"{x1} à {x2} m ({nom_c})", 1.0))
        elif not proche(M, vals[0], TOL) and not (vals[0] == 0.0 and M <= 1e-9):
            out.append((f"{nom} · M_max d'un tronçon (E-Mb, 6.61/6.62, M_cr)", f"tronçon {x1} à {x2} m ({nom_c}) : publié {M} kN·m ; "
                        f"exact {vals[0]} kN·m", _rel(M, vals[0])))
        milieu = 0.5 * (x1 + x2)
        tv = [t for t in co["delta_travees"] if float(t["x1_m"]) - 1e-9 <= milieu <= float(t["x2_m"]) + 1e-9]
        if flex.get("diagramme") == "general":
            d = [float(t["delta_mm"]) for t in tv if abs(float(t["x2_m"]) - float(t["x1_m"]) - flex["L"] / 1e3) < 1e-9]
            if not d or not proche(flex["delta"], d[0]):
                out.append((f"{nom} · δ de C_mi,0 (tableau A.2)", f"tronçon {x1} à {x2} m ({nom_c}) : publié δ = {flex['delta']} mm ; "
                                                                   f"exact {d[0] if d else '?'} mm", _rel(flex["delta"], d[0] if d else None)))
        elif tv and M > 1e-9:
            out.append((f"{nom} · δ de C_mi,0 absent (un tronçon dans une travée)", f"tronçon {x1} à {x2} m ({nom_c})", 1.0))
        out += _fautes_e1(nom, nom_c, co, e1, M_ex)
    # (K7.1, garde étendue) les quatre extrêmes SIGNÉS que le dessin cote : le haut et le bas des enveloppes de M et de V
    env = ((r.get("statique") or {}).get("enveloppes") or {}).get("ec3")
    if env:
        VUS["enveloppes"] += 1
        # (sur les combinaisons du MOTEUR : l'oracle en a parfois une de plus — tous les γ_G à 1,00 sans action variable —, qui
        # ne change aucun plus grand |M| mais peut tenir le haut ou le bas signé d'une enveloppe)
        noms = [c_["nom"] for c_ in ec3.get("combinaisons") or []]
        cos = [_combinaison(elu, n_) for n_ in noms]
        if not noms or any(c_ is None for c_ in cos):
            out.append((f"{nom} · dessin : une combinaison du moteur absente de l'oracle", str([n_ for n_, c_ in zip(noms, cos) if c_ is None]), 1.0))
            cos = []
        for quoi, cle, choisir, ech in (("M", "M_max", max, M_ex), ("M", "M_min", min, M_ex), ("V", "V_max", max, V_ex), ("V", "V_min", min, V_ex)):
            if not cos:
                break
            cote = "haut" if choisir is max else "bas"
            ex = choisir(float(c[f"{quoi}_{cote}_{'kNm' if quoi == 'M' else 'kN'}"]) for c in cos)
            pub = choisir(env[cle])
            if abs(pub - ex) > TOL * max(abs(ex), ech, 1e-300):
                out.append((f"{nom} · dessin : le {cote} de l'enveloppe de {quoi}", f"coté {pub} ; exact {ex}",
                            abs(pub - ex) / max(abs(ex), ech, 1e-300)))
    bande = PROFIL._bande(r) or []
    for sym, _ind, val, _u in bande:
        ref, pub = (M_ex, ver.get("E-My")) if sym == "M" else (V_ex, ver.get("E-Vz"))
        if not proche(val, ref):
            out.append((f"{nom} · en-tête des vues ({sym} Ed)", f"en-tête {val} ; exact {ref} ; la vérification publie "
                                                                f"{pub['valeur'] if pub else '—'}", _rel(val, ref)))
    return out


# ====================================================================== le cas à deux racines de θ (rdm.poutres, en nombres rationnels)
def _p_add(*ps):
    n = max(len(p) for p in ps)
    return [sum((p[i] if i < len(p) else Fraction(0)) for p in ps) for i in range(n)]


def _p_mul(p, k):
    return [c * k for c in p]


def _p_val(p, x):
    v = Fraction(0)
    for c in reversed(p):
        v = v * x + c
    return v


def _p_int(p):
    """La primitive nulle en 0."""
    return [Fraction(0)] + [c / (i + 1) for i, c in enumerate(p)]


def _p_racines(p, lo, hi, bits=90):
    """Les racines de p dans ]lo, hi[ — la récurrence sur les dérivées découpe en morceaux monotones, la dichotomie
    rationnelle les resserre à 2⁻ᵇⁱᵗˢ·(hi − lo)."""
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    if len(p) <= 1:
        return []
    if len(p) == 2:
        r = -p[0] / p[1]
        return [r] if lo < r < hi else []
    bornes = [lo] + _p_racines([c * (i + 1) for i, c in enumerate(p[1:])], lo, hi, bits) + [hi]
    out, tol = [], (hi - lo) / Fraction(2) ** bits
    for u, v in zip(bornes, bornes[1:]):
        pu, pv = _p_val(p, u), _p_val(p, v)
        if pu * pv >= 0:
            continue
        while v - u > tol:
            m = (u + v) / 2
            if (_p_val(p, m) > 0) == (pu > 0):
                u = m
            else:
                v = m
        out.append((u + v) / 2)
    return out


def console_deux_racines():
    """Le cas à DEUX racines de θ dans une même part de l'ancien crible de rdm._extremes (1/32 du morceau [1,20 ; 2,00]),
    PRÈS D'UN BOUT LIBRE (constat de relecture du 16/12/2026 ; dans une travée, la paire — un maximum et un minimum locaux
    de f — ne change l'extrême publié qu'avec une troisième racine) : console de 2,00 m encastrée en 0, q = 477,0061793 kN/m
    vers le bas de 0 à 1,20 m, q = −133,3333333 kN/m de 1,20 à 2,00 m, P = 1 kN vers le bas en 2,00 m. L'ancien crible
    publiait le bout (E·I·f = 34,82222544) ; l'exact est 34,82222587 en 1,977671 m (+1,24·10⁻⁸ relatif, quel que soit
    E·I). Cas SENSIBLE : avec q = 477,006, il ne reste qu'une racine — les sept décimales comptent.
    L'exact, ICI, en nombres rationnels : M par morceau (degré 2), E·I·θ = −∫M et E·I·f = ∫θ intégrés exactement (f(0) = 0,
    θ(0) = 0), les racines de θ resserrées par dichotomie. Rend (racines de θ dans [1,975 ; 2,000], E·I·f max exact, son
    x, et ce que rdm.poutres rend : (E·I·f max, x))."""
    from rdm import poutres as PO  # noqa: E402
    q1, q2, P, L, c = Fraction("477.0061793"), Fraction("-133.3333333"), Fraction(1), Fraction(2), Fraction("1.2")

    def carre(a):                                       # (a − x)²
        return [a * a, -2 * a, Fraction(1)]

    # M (> 0 : la fibre basse tendue) : −(le moment des charges à droite de la section)
    M1 = _p_add(_p_mul(carre(c), -q1 / 2), _p_mul(_p_add(carre(L), _p_mul(carre(c), -1)), -q2 / 2), _p_mul([L, Fraction(-1)], -P))
    M2 = _p_add(_p_mul(carre(L), -q2 / 2), _p_mul([L, Fraction(-1)], -P))
    t1 = _p_int(_p_mul(M1, -1))                         # E·I·θ sur [0 ; c] (θ(0) = 0)
    f1 = _p_int(t1)                                     # E·I·f sur [0 ; c] (f(0) = 0)
    i2 = _p_int(_p_mul(M2, -1))
    t2 = _p_add([_p_val(t1, c) - _p_val(i2, c)], i2)    # E·I·θ sur [c ; L], continue en c
    j2 = _p_int(t2)
    f2 = _p_add([_p_val(f1, c) - _p_val(j2, c)], j2)    # E·I·f sur [c ; L], continue en c
    cands = [(x, _p_val(f1, x)) for x in [Fraction(0), c] + _p_racines(t1, Fraction(0), c)]
    rac2 = _p_racines(t2, c, L)
    cands += [(x, _p_val(f2, x)) for x in [c, L] + rac2]
    x_ex, f_ex = max(cands, key=lambda xv: xv[1])
    sol = PO.resoudre("console", [2.0], [{"type": "q", "v": 477.0061793, "a": 0.0, "b": 1.2},
                                         {"type": "q", "v": -133.3333333, "a": 1.2, "b": 2.0}, {"type": "P", "v": 1.0, "a": 2.0}])
    return [float(x) for x in rac2 if Fraction("1.975") <= x <= L], float(f_ex), float(x_ex), sol.extremes["EIf_max"]


# ====================================================================== la suite
def main(argv) -> int:
    t0 = time.time()
    with open(EXACTS, encoding="utf-8") as f:
        ex = json.load(f)
    with open(ORACLE, "rb") as f:
        emp_oracle = hashlib.sha256(f.read()).hexdigest()
    chk("le JSON exact est celui d'outils/oracle_extremes_exacts.py (l'empreinte sha256 du fichier)",
        ex["empreinte_oracle_py"] == emp_oracle, f"{ex['empreinte_oracle_py']} ≠ {emp_oracle} : relancer l'oracle")
    chk("ses résultats n'ont pas été retouchés (l'empreinte de leur forme canonique, recalculée)",
        ex["empreinte_resultats"] == hashlib.sha256(canon({"meta": ex["meta"], "cas": ex["cas"]}).encode("utf-8")).hexdigest())
    cas = ex["cas"]
    n_fige = sum(k.startswith("fige/") for k in cas)
    n_cons = sum(k.startswith("construit/") for k in cas)
    n_dur = sum(k.startswith("dure/") for k in cas)
    n_elu = sum(k.startswith("dure_elu/") for k in cas)
    chk(f"le corpus : 35 barres de l'oracle figé, 6 cas construits (dont deux à maintiens, continue et débord), 150 barres "
        f"dures, et leur ELU réduit à G + Q1 ({n_fige} + {n_cons} + {n_dur} + {n_elu})",
        (n_fige, n_cons, n_dur, n_elu) == (35, 6, 150, 150))
    n_elu_compare = sum(1 for c in cas.values() if c.get("elu"))
    chk(f"l'ELU (E-My, E-Vz, en-tête des vues) est comparé à l'exact sur {n_elu_compare} barres (constat de relecture du "
        "16/12/2026 : 4 seulement)", n_elu_compare >= 150, n_elu_compare)
    # (une valeur décimale à 12 chiffres significatifs : la référence est EXACTE à mieux que 10⁻¹¹ en relatif)
    chk("chaque valeur figée a 12 chiffres significatifs au plus",
        all(len(re.sub(r"[^0-9]", "", s.split("e")[0]).lstrip("0")) <= 12 for c in cas.values() for s_ in (c.get("service") or [])
            for s in (s_["f_mm"], s_["x_m"], s_["rapport"])))
    n_int = sum(1 for c in cas.values() for e in c.get("elu") or [] if e.get("M_intervalles") and "M_haut_kNm" in e
                and all("M_haut_kNm" in i and "M_bas_kNm" in i for i in e["M_intervalles"]))
    chk(f"l'oracle donne, pour chaque combinaison (6.10), le plus grand |M| entre toutes les bornes de tronçon et les extrêmes "
        f"SIGNÉS de M et de V ({n_int} combinaisons)", n_int == sum(len(c.get("elu") or []) for c in cas.values()) and n_int > 600, n_int)
    # le cas à deux racines de θ, sur rdm.poutres directement (la bibliothèque : c'est l'ancien crible de rdm._extremes qui le manquait)
    rac, f_ex, x_ex, (f_rdm, x_rdm) = console_deux_racines()
    chk("rdm.poutres (la bibliothèque) : DEUX racines de θ dans une même part de l'ancien crible, près d'un bout libre — console de "
        "2 m, q = 477,0061793 kN/m de 0 à 1,20 m, −133,3333333 kN/m de 1,20 à 2,00 m, P = 1 kN au bout : E·I·f max = 34,82222587 en "
        "x = 1,977671 m, exact à 10⁻⁹ (calculé ici en nombres rationnels ; l'ancien crible rendait le bout, 34,82222544)",
        len(rac) == 2 and abs(f_rdm - f_ex) <= TOL * abs(f_ex) and abs(x_rdm - x_ex) <= TOL * max(1.0, x_ex)
        and abs(x_ex - 1.977671) < 1e-6 and abs(f_ex - 34.82222587) < 1e-8, (rac, f_ex, x_ex, f_rdm, x_rdm))
    from acier.barre import moteur as MO  # noqa: E402
    from api_web import profil as PROFIL  # noqa: E402
    trouve, details, ecarts = {}, {}, {}
    t1 = time.time()
    for nom, c in cas.items():
        if nom.startswith("bibliotheque/"):                  # (la référence de tests/test_notation_fleche.py)
            continue
        for k, d, e in fautes(nom, c, MO, PROFIL):
            trouve[k] = trouve.get(k, 0) + 1
            details[k] = d
            ecarts[k] = max(e, ecarts.get(k, 0.0))
    print(f"     {n_fige + n_cons + n_dur} barres comparées à l'exact en {time.time() - t1:.1f} s ; {len(trouve)} écart(s) au-delà de 10⁻⁹")
    chk(f"l'espion voit chaque tronçon que le moteur passe à l'Eurocode 3 : {VUS['troncons']} tronçons comparés (M_max), dont "
        f"{VUS['delta']} avec le δ de C_mi,0 de leur travée ; {VUS['enveloppes']} enveloppes cotées comparées",
        VUS["troncons"] > 1000 and VUS["delta"] > 500 and VUS["enveloppes"] >= n_elu_compare, dict(VUS))
    chk(f"l'espion voit ce que la formule (E.1) lit de chaque tronçon : {VUS['e1']} tronçons jugés sur leur domaine (le signe EXACT "
        f"du moment), dont {VUS['e1_domaine']} dans le domaine (leurs sous-tronçons et leur M_Ed, contre l'exact)",
        VUS["e1"] >= E1_JUGES and VUS["e1_domaine"] >= E1_DOMAINE, dict(VUS))
    # la borne ne se blanchit pas (constat de relecture du 16/12/2026) : la fusion de « --retirer » refuse une faute
    # AGGRAVÉE et garde la plus petite borne ; « le registre n'a pas grandi » voit une borne relevée
    _ex = {"entrees": [{"cle": "x", "n": 1, "borne": 1e-4}, {"cle": "y", "n": 1, "borne": 1e-3}]}
    _g, _r, _ref = RG.retirer(_ex, {"x": {"cle": "x", "n": 1, "borne": 1.98}, "y": {"cle": "y", "n": 1, "borne": 5e-4}})
    chk("--retirer refuse une faute AGGRAVÉE (sa borne monte) et garde la plus petite borne d'une faute qui s'améliore",
        len(_ref) == 1 and _ref[0].startswith("x : AGGRAVÉE") and [e["borne"] for e in _g] == [1e-4, 5e-4], (_g, _ref))
    chk("« le registre n'a pas grandi » voit une borne relevée au-dessus de celle de la création",
        RG.croissances({"entrees": [{"cle": "x", "n": 1, "borne": 1.98}]}, _ex) != [] and
        RG.croissances({"entrees": [{"cle": "x", "n": 1, "borne": 1e-4}]}, _ex) == [])
    RG.controler(chk, NOM, trouve, lambda k: f"{k} — {details.get(k, '')}")
    # une faute du registre ne s'AGGRAVE pas : son écart relatif reste sous la borne que le registre a gardée
    bornes = {e["cle"]: e.get("borne") for e in (RG.lire(NOM) or {}).get("entrees", [])}
    pires = sorted((k, ecarts[k], b) for k, b in bornes.items() if b is not None and k in ecarts and ecarts[k] > b * (1 + 1e-9) + 1e-15)
    chk(f"aucune faute du registre ne s'est AGGRAVÉE (son écart relatif sous sa borne) — {len(pires)} aggravée(s)",
        not pires, "\n".join(f"{k} : écart {e:.6e} > borne {b:.6e} — {details.get(k, '')}" for k, e, b in pires[:40]))
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
