# -*- coding: utf-8 -*-
"""Les ANCIENNES SECTIONS (rdm/section_migration.py) : une adresse de l'ancien écran devient un document v2 de même
géométrie, et l'écart entre l'ancien calcul (rdm/sections.py) et le nouveau est dit avec sa cause.

    /usr/bin/python3.12 tests/test_rdm_section_migration.py

L'ORACLE de la lecture est l'ancien écran lui-même (api_web/biblio_sections.lire, et api_web/biblio_beton.Lecture) :
la relecture de la migration en est une COPIE TENUE, confrontée ici sur les six exemples, les adresses écrites par la
page et des adresses tapées à la main (défauts, positions automatiques, bornes, coupes, valeurs illisibles). Les
écarts attendus du « Plat percé » sont ceux du cahier (§ 6) et de la carte (partie B).
"""
import math
import os
import subprocess
import sys
import time

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from api_web import biblio_beton as BB  # noqa: E402  (l'oracle : l'ancien écran)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ancien_biblio_sections as BS  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_migration as SM  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def pres(a, b, rel=1e-9, absolu=0.0):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


URLS = ("rubrique=sections&n=2&k1=profil&f1=HEA&p1=HEA+200&r1=0.0&m1=False&v1=False&c1=non&y1=0.0&z1=0.0&k2=plat&b2=220.0&h2=12.0&r2=0.0"
        "&m2=False&v2=False&c2=non&y2=0.0&z2=101.0&sel=1&g=Iy&vue=calculer",
        "rubrique=sections&n=3&k1=plat&b1=200.0&h1=20.0&r1=0.0&m1=False&v1=False&c1=non&y1=0.0&z1=0.0&k2=plat&b2=22.0&h2=20.0&r2=0.0"
        "&m2=False&v2=True&c2=non&y2=-50.0&z2=0.0&k3=plat&b3=22.0&h3=20.0&r3=0.0&m3=False&v3=True&c3=non&y3=50.0&z3=0.0&sel=1&g=Iy&vue=calculer")
MAIN = (
    {},
    {"n": 3, "k1": "profil", "f1": "UPN", "p1": "UPN 200", "k2": "plat", "b2": 300, "h2": 10, "k3": "rond", "d3": 20, "v3": "1"},
    {"n": 1, "k1": "profil", "p1": "HEA 300", "c1": "haut", "cc1": 500},
    {"n": 1, "k1": "plat", "b1": 200, "h1": 20, "r1": 30, "c1": "haut", "cc1": 0},
    {"n": 2, "k1": "profil", "f1": "L", "p1": "L 100x100x10", "r1": 45, "m1": "true", "k2": "plat"},
    {"n": 2, "k1": "plat", "b1": "120,5", "h1": "1_0", "r1": "720", "k2": "zzz", "y2": "abc", "z2": " "},
    {"n": "2.6", "k1": "rond", "d1": 50, "k2": "profil", "f1": "HEA", "f2": "IPE", "p2": "HEA 200", "c2": "gauche"},
    {"n": 2, "k1": "poly", "pn1": 6, "k2": "poly", "py2_1": 0, "pz2_1": 0, "py2_2": 80, "pz2_2": 0, "py2_3": 0, "pz2_3": 60, "pn2": 3},
    {"n": 3, "k1": "profil", "f1": "CHS", "p1": "CHS 508x10", "k2": "profil", "f2": "CHS", "p2": "CHS 508x10", "r2": 33, "k3": "rond", "d3": 40, "r3": 17, "v3": True},
    {"n": 2, "k1": "plat", "b1": 200, "h1": 20, "k2": "rond", "d2": 40, "v2": 1, "c2": "bas", "cc2": 5},
)

# ================================================================================================ 1 · la lecture : copie tenue
print("=== 1 · La relecture des anciennes adresses (copie tenue de api_web/biblio_sections.lire)")
chk("constantes tenues : N_MAX, SOMMETS_MAX, les sortes, les coupes, le polygone par défaut = l'ancien écran",
    SM.N_MAX == BS.N_MAX and SM.SOMMETS_MAX == BS.SOMMETS_MAX and SM.SORTES == tuple(k for k, _ in BS.SORTES)
    and SM.COUPES == tuple(k for k, _ in BS.COUPES) and SM.POLY_DEFAUT == BS.POLY_DEFAUT and set(SM._familles()) == set(BS.FAMILLES))
L1, L2 = BB.Lecture({}), SM._Lecture({})
ok = True
for v in (None, "", " ", "12", "12,5", "1_0", "abc", "1e3", "-3", "9999", True, 7, 2.5, "2.5", "nan", "inf", "\u00a012 5"):
    L1.brut, L2.brut = {"x": v}, {"x": v}
    ok &= L1.nombre("x", 3.0, 0.1, 100.0) == L2.nombre("x", 3.0, 0.1, 100.0)
    ok &= L1.nombre("x", 4, 3, 10, entier=True) == L2.nombre("x", 4, 3, 10, entier=True)
    ok &= L1.case("x") == L2.case("x")
    ok &= L1.choix("x", ["non", "haut", 7, 2.5], "non") == L2.choix("x", ["non", "haut", 7, 2.5], "non")
chk("la lecture d'un nombre, d'une case, d'un choix = celle de l'ancien écran (virgule, « 1_0 », bornes, entier arrondi, « False »)", ok)
ecart_pos, pire = 0.0, None
diff = []
cas = [BS._jeu(els) for _, els in BS.EXEMPLES] + [SM.adresse_vers_parametres(u) for u in URLS] + list(MAIN)
for params in cas:
    _, o = BS.lire(dict(params))
    nouveaux, _ = SM.lire(dict(params))
    if len(o["els"]) != len(nouveaux):
        diff.append((params, "nombre"))
        continue
    for a, b in zip(o["els"], nouveaux):
        for k in ("k", "f", "p", "b", "h", "d", "r", "m", "v", "c"):
            if a.get(k) != b.get(k):
                diff.append((params, k, a.get(k), b.get(k)))
        if a.get("pts") is not None and [tuple(p) for p in a["pts"]] != [tuple(p) for p in b["pts"]]:
            diff.append((params, "pts"))
        if (a.get("cc") is None) != (b.get("cc") is None) or (a.get("cc") is not None and abs(a["cc"] - b["cc"]) > 0.02):
            diff.append((params, "cc", a.get("cc"), b.get("cc")))
        if bool(a["erreur"]) != bool(b["erreur"]):
            diff.append((params, "erreur", a["erreur"], b["erreur"]))
        for k in ("y", "z"):
            d_ = abs(a[k] - b[k])
            if d_ > ecart_pos:
                ecart_pos, pire = d_, (params, a["i"], k, a[k], b[k])
chk(f"{len(cas)} adresses (6 exemples, 2 écrites par la page, {len(MAIN)} tapées à la main) relues comme l'ancien écran : sorte, profilé, cotes, "
    "rotation, miroir, évidement, coupe, refus — identiques", not diff, diff[:3])
chk(f"positions (données ou automatiques) identiques à 0,02 mm près (pire écart {ecart_pos:.2e} mm : un rond ou un CHS tourné, posé sur la "
    "géométrie exacte au lieu du polygone)", ecart_pos <= 0.02, pire)

# ================================================================================================ 2 · le document v2
print("\n=== 2 · Le document v2 : même géométrie")
d, info = SM.vers_document({})
chk("adresse vide → HEA 200 + plat 220 × 12 posé dessus (z = 101), comme l'ancien écran : deux pleins, numéros gardés",
    [o["id"] for o in d["objets"]] == [1, 2] and d["objets"][0]["forme"] == {"type": "profil", "famille": "HEA", "nom": "HEA 200"}
    and d["objets"][1]["pos"] == [0.0, 101.0] and d["objets"][1]["forme"] == {"type": "plat", "b": 220.0, "h": 12.0})
d, info = SM.vers_document(BS._jeu(dict(BS.EXEMPLES)["Demi-HEA"]))
chk("Demi-HEA : le profilé puis sa COUPE (« garder le haut » à 0 : demi-plan z < 0 enlevé), qui ne vise que lui, au même placement",
    [o["role"] for o in d["objets"]] == ["plein", "coupe"] and d["objets"][1]["cibles"] == [1]
    and d["objets"][1]["forme"] == {"type": "demi_plan", "point": [0.0, 0.0], "angle": 0.0, "enleve": "droite"} and info["correspondance"] == {1: [1, 2]})
d, info = SM.vers_document(BS._jeu(dict(BS.EXEMPLES)["Plat percé"]))
chk("Plat percé : les évidements deviennent des TROUS qui visent toutes les pièces (sans « cibles »), après les pleins",
    [(o["id"], o["role"]) for o in d["objets"]] == [(1, "plein"), (2, "trou"), (3, "trou")] and all("cibles" not in o for o in d["objets"]))
p = {"n": 3, "k2": "plat", "b2": 22, "h2": 20, "y2": 50, "z2": 0, "v2": 1, "k1": "plat", "b1": 200, "h1": 20, "y1": 0, "z1": 0,
     "k3": "plat", "b3": 30, "h3": 10, "y3": 0, "z3": 15}
d, _ = SM.vers_document(p)
chk("un évidement placé AVANT une pièce dans l'ancienne liste vise quand même toutes les pièces (les trous passent après les pleins)",
    [o["id"] for o in d["objets"]] == [1, 3, 2] and pres(SL.calculer(d)["A"], 4000 + 300 - 440), [o["id"] for o in d["objets"]])
p = {"n": 2, "k1": "plat", "b1": 200, "h1": 100, "y1": 0, "z1": 0, "k2": "rond", "d2": 40, "y2": 0, "z2": 0, "v2": 1, "c2": "haut", "cc2": 0}
d, info = SM.vers_document(p)
r = SL.calculer(d)
chk("évidement COUPÉ (rond Ø 40 « garder le haut » à 0) : devenu le contour exact du demi-disque (un arc, « bulge » 1) — A = 20 000 − π·20²/2",
    d["objets"][1]["forme"]["type"] == "contour" and any(abs(abs(b) - 1.0) < 1e-12 for b in d["objets"][1]["forme"]["bulges"])
    and pres(r["A"], 20000 - math.pi * 200, 1e-12), (d["objets"][1], r["A"]))
p = {"n": 2, "k1": "plat", "b1": 200, "h1": 100, "y1": 0, "z1": 0, "k2": "profil", "f2": "CHS", "p2": "CHS 60.3x5", "y2": 0, "z2": 0, "v2": 1,
     "c2": "haut", "cc2": -29}
d, info = SM.vers_document(p)
chk("évidement coupé qui garde un VIDE intérieur (un tube coupé sous son trou) : dit dans les notes (non repris exactement)",
    any("vide intérieur" in n for n in info["notes"]), info["notes"])
ok, pire, n_comp = True, 0.0, 0
for params in cas:
    e = SM.ecarts(dict(params))
    if "refus" in (e["ancien"] or {}) or "refus" in (e["nouveau"] or {}):
        continue
    ok &= e["ancien"] == {x["grandeur"]: x["ancien"] for x in e["ecarts"]} and e["nouveau"] == {x["grandeur"]: x["nouveau"] for x in e["ecarts"]}
    a = next(x for x in e["ecarts"] if x["grandeur"] == "A")
    if not {c["code"] for c in e["causes"]} & {"trous_confondus", "recouvrement_pieces", "evidement_hors_matiere"}:
        pire = max(pire, abs(a["ecart_relatif"]))
        n_comp += 1
chk(f"même géométrie : sans recouvrement ni débord ({n_comp} adresses), A ancien et nouveau ne diffèrent que des arcs devenus exacts "
    f"(pire {pire:.1e} ≤ 3·10⁻⁴) ; « ancien » et « nouveau » rendent les grandeurs à l'unité de l'écran", ok and n_comp >= 12 and pire <= 3e-4,
    (n_comp, pire))

# ================================================================================================ 3 · les six exemples et le Plat percé
print("\n=== 3 · Les six exemples se relisent ; les écarts du « Plat percé » sont dits")
for nom, els in BS.EXEMPLES:
    params = BS._jeu(els)
    t0 = time.perf_counter()
    e = SM.ecarts(params)
    dt = time.perf_counter() - t0
    r = SL.calculer(e["document"])
    pire_ = max(abs(x["ecart_relatif"]) for x in e["ecarts"] if x["ecart_relatif"] is not None)
    chk(f"exemple « {nom} » : se relit (calcul exact, aucun signalement, note possible) ; aucun écart significatif (pire {pire_:.1e}) ; "
        f"cause {[c['code'] for c in e['causes']] or 'aucune'} ({dt * 1000:.0f} ms)",
        r["ok"] and r["note_possible"] and not r["signalements"] and not e["significatif"] and e["message"] is None
        and {c["code"] for c in e["causes"]} <= {"arcs_exacts"}, (e["causes"], [(x["grandeur"], x["ecart_relatif"]) for x in e["ecarts"]]))
base = [{"k": "plat", "b": 200, "h": 20, "y": 0, "z": 0}, {"k": "plat", "b": 22, "h": 20, "y": -50, "z": 0, "v": 1},
        {"k": "plat", "b": 22, "h": 20, "y": 50, "z": 0, "v": 1}]
attendus = {50: ("les évidements qui se recouvrent comptent maintenant une fois : A 31,20 → 35,60 cm²", {"trous_confondus"}),
            100: ("un évidement qui sort de la matière n'enlève plus que la matière : A 31,20 → 33,40 cm²", {"evidement_hors_matiere", "fibre_enlevee"}),
            89: ("la fibre extrême enlevée par un évidement n'est plus gardée : W_el,z,droite 62,82 → 76,98 cm³", {"fibre_enlevee"})}
for y2, (msg, causes) in attendus.items():
    e = SM.ecarts(BS._jeu([dict(base[0]), dict(base[1], y=y2), dict(base[2])]))
    chk(f"Plat percé, 2ᵉ évidement déplacé à y = +{y2} : « {msg} »", e["message"] == msg and {c["code"] for c in e["causes"]} == causes,
        (e["message"], e["causes"]))
e = SM.ecarts(BS._jeu([dict(base[0]), dict(base[1], y=89), dict(base[2])]))
w = next(x for x in e["ecarts"] if x["grandeur"] == "Wel_z_droite")
chk("Plat percé à +89 : seul W_el,z,droit change (62,82 → 76,98 cm³, +22,5 %) ; A, G et I sont ceux de l'ancien calcul",
    [x["grandeur"] for x in e["ecarts"] if x["significatif"]] == ["Wel_z_droite"] and abs(w["nouveau"] - 76.98) < 5e-3 and abs(w["ancien"] - 62.8) < 0.05)
e = SM.ecarts({"n": 2, "k1": "plat", "b1": 100, "h1": 100, "y1": 0, "z1": 0, "k2": "plat", "b2": 100, "h2": 100, "y2": 50, "z2": 50})
chk("deux pleins qui se recouvrent : « les pièces qui se recouvrent comptent maintenant une fois : A 200,00 → 175,00 cm² »",
    e["message"] == "les pièces qui se recouvrent comptent maintenant une fois : A 200,00 → 175,00 cm²", e["message"])
e = SM.ecarts({"n": 3, "k1": "plat", "b1": 100, "h1": 10, "y1": 0, "z1": 0, "k2": "plat", "b2": 60, "h2": 10, "y2": 0, "z2": 0, "v2": 1,
               "k3": "plat", "b3": 60, "h3": 10, "y3": 0, "z3": 0, "v3": 1})
chk("une section que l'ancien calcul REFUSAIT (deux évidements confondus : aire négative) se calcule : la cause le dit",
    e["significatif"] and e["causes"][0]["code"] == "ancien_refus" and e["message"].startswith("l'ancien calcul refusait cette section")
    and "refus" in e["ancien"] and e["nouveau"] is None and pres(SL.calculer(e["document"])["A"], 400.0), e)
e = SM.ecarts({"n": 2, "k1": "plat", "b1": 100, "h1": 10, "y1": 0, "z1": 0, "k2": "plat", "b2": 100, "h2": 10, "y2": 0, "z2": 0, "v2": 1})
chk("une section que les DEUX calculs refusent (l'évidement enlève tout) : aucun écart à dire, les deux refus sont rendus",
    not e["significatif"] and e["message"] is None and "refus" in e["ancien"] and "vide" in e["nouveau"]["refus"], (e["ancien"], e["nouveau"]))

# ================================================================================================ 4 · adresses, chemin sans numpy, temps
print("\n=== 4 · Adresses, chemin sans numpy")
p = SM.adresse_vers_parametres("bibliotheque-autres?" + URLS[0])
chk("une adresse complète se lit (« p1=HEA+200 » → « HEA 200 »), et ouvre la même section que l'ancien écran",
    p["p1"] == "HEA 200" and p["n"] == "2" and SM.vers_document(p)[0]["objets"][1]["pos"] == [0.0, 101.0])
sonde = ("import sys\nclass R:\n    def find_spec(self, n, p=None, t=None):\n"
         "        if n.split('.')[0] in ('numpy','scipy','streamlit','matplotlib','reportlab','pandas'):\n"
         "            raise ImportError(n)\nsys.meta_path.insert(0, R())\n"
         f"sys.path.insert(0, {RACINE!r})\nfrom rdm import section_migration as SM, section_libre as SL\n"
         "d, _ = SM.vers_document({'n': 2, 'k1': 'profil', 'f1': 'UPN', 'p1': 'UPN 200', 'r1': 90, 'k2': 'rond', 'd2': 20, 'v2': 1, 'c2': 'haut', 'cc2': 0})\n"
         "r = SL.calculer(d)\n"
         "e = SM.ecarts({'n': 3, 'k1': 'plat', 'b1': 200, 'h1': 20, 'k2': 'plat', 'b2': 22, 'h2': 20, 'y2': 50, 'v2': 1, 'k3': 'plat', 'b3': 22, 'h3': 20, 'y3': 50, 'v3': 1})\n"
         "print(r['ok'], 'numpy' in sys.modules, len(d['objets']), e['significatif'])")
rr_ = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True)
chk("la migration d'une adresse (profilé compris) et l'écart d'une section sans profilé tournent SANS numpy (sous-processus qui le refuse)",
    rr_.returncode == 0 and rr_.stdout.split() == ["True", "False", "2", "True"], (rr_.stdout, rr_.stderr[-400:]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
