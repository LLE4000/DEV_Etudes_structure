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
  M_y,Ed (E-My) et le V_z,Ed (E-Vz) publiés contre le plus grand |M| et |V| exacts des combinaisons (6.10) ; le M_Ed du sous-tronçon de la formule (E.1) (E-Mb) contre le plus grand |M| exact entre ses
  bornes ; le δ de C_mi,0 (tableau A.2, E-661) contre le plus grand |w| exact de sa travée sous sa combinaison ; et
  l'EN-TÊTE des vues (api_web/profil._bande : « M Ed », « V Ed ») contre la vérification ET contre l'exact.

Chaque écart est une FAUTE de la classe ; celles de 38a8e33 sont au registre (tests/donnees/registres/barre_extremes.json),
qui ne peut que rétrécir — la correction K7.1 (un chercheur d'extrêmes exact dans rdm/poutres.py) les retire.

    /usr/bin/python3.12 tests/test_barre_extremes.py            (une minute environ)

MUTATIONS (jouées dans une copie, 16/12/2026) : voir le rapport de la part P2 ; la garde de l'oracle : un chiffre du JSON
retouché, ou l'oracle modifié sans ses sorties, rougit (empreintes).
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


def fautes(nom: str, cas: dict, MO, PROFIL) -> list:
    """[(clé, détail, écart relatif)] : chaque grandeur publiée qui n'est pas l'extrême exact ; l'écart relatif est la
    BORNE que le registre garde (une faute qui s'AGGRAVE rougit, même si elle était déjà là)."""
    out = []
    r = MO.verifier(copy.deepcopy(cas["barre"]))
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
    for c in ec3.get("calcul") or []:
        if c.get("cle") != "E-661/Cm0_y":
            continue
        termes = {t["symbole"]: t["valeur"] for t in c["termes"]}
        co = _combinaison(elu, ver["E-661"]["combinaison"]) if "E-661" in ver else None
        if co is None or "δ" not in termes:
            out.append((f"{nom} · δ de C_mi,0", "combinaison ou δ introuvable", 1.0))
            continue
        d = [float(t["delta_mm"]) for t in co["delta_travees"] if abs(float(t["x2_m"]) - float(t["x1_m"]) - termes["L"]) < 1e-9]
        if not d or not proche(termes["δ"], d[0]):
            out.append((f"{nom} · δ de C_mi,0 (tableau A.2)", f"publié δ = {termes['δ']} mm ; exact {d[0] if d else '?'} mm "
                                                               f"({ver['E-661']['combinaison']})", _rel(termes["δ"], d[0] if d else None)))
    bande = PROFIL._bande(r) or []
    for sym, _ind, val, _u in bande:
        ref, pub = (M_ex, ver.get("E-My")) if sym == "M" else (V_ex, ver.get("E-Vz"))
        if not proche(val, ref):
            out.append((f"{nom} · en-tête des vues ({sym} Ed)", f"en-tête {val} ; exact {ref} ; la vérification publie "
                                                                f"{pub['valeur'] if pub else '—'}", _rel(val, ref)))
    return out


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
