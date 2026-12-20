# -*- coding: utf-8 -*-
"""AUDIT DU 28/11/2026 — Taux d'armature, Tableau des armatures, Données béton, Bibliothèques Béton armé et Autres :
les corrections du lot « petits béton A », une section par identifiant. Chaque contrôle écrit dans son intitulé
l'ANCIEN et le NOUVEAU résultat, sur un cas chiffré ; chacun rougit si l'on retire la correction (essai fait sur une
copie des fichiers, rapporté dans docs/site/BIBLIOTHEQUES.md, « Audit du 28/11/2026 »).

  PBA-01  rdm/sections.py : un polygone qui se recoupe est refusé ; une inertie négative est un refus dit
  PBA-02  api_web/biblio_poutres.py : le rapport de flèche d'une console s'écrit « 2L/… »
  PBA-05  beton/armatures/moteur.py : un espacement libre ne porte jamais le nom d'une colonne
  PBA-06  api_web/biblio_beton.py : l'extrait l_0 dit ρ1 et α6 ; la ligne de contrôle NIT seulement sous son tableau
  PBA-07  api_web/biblio_beton.Lecture : un champ entier arrondi le dit (et 2,5 → 3)
  PBA-08  api_web/commun.lire_nombre, Lecture, ancrages._nombre : « 1_0 » n'est pas un nombre
  PBA-11  api_web/routeur.consulter : une rubrique qui n'est pas un texte ouvre la rubrique par défaut

    /usr/bin/python3.12 tests/test_audit_petits_beton_a.py
"""
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from api_web import armatures as AR  # noqa: E402
from api_web import biblio_autres as A  # noqa: E402
from api_web import biblio_beton as B  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ancien_biblio_sections as BS  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import fiches as FI  # noqa: E402
from api_web import note_poutre as NP  # noqa: E402
from api_web import poutre as P  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import taux as TX  # noqa: E402
from beton.armatures import moteur as MO  # noqa: E402
from beton.bibliotheque import ancrages as AN  # noqa: E402
from rdm import sections as S  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def essai(f, *a, **k):
    """(résultat, exception) : un contrôle qui attend un refus ne plante pas la suite si la correction manque."""
    try:
        return f(*a, **k), None
    except Exception as ex:                                  # noqa: BLE001 — on veut voir l'ancien plantage, pas s'arrêter
        return None, ex


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def texte(h: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h or "")).replace(" ", " ").replace(" ", " ")


def texte_pdf(octets: bytes) -> str:
    fd, chemin = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        with open(chemin, "wb") as f:
            f.write(octets)
        return subprocess.run(["pdftotext", chemin, "-"], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(chemin)


# ============================================================================================ PBA-01
print("=== PBA-01 · Sections quelconques : un polygone qui se recoupe, une inertie négative")
CROISE = [(16, -68), (-14, -21), (45, 99), (90, 9), (-11, -46)]
res, ex = essai(S.polygone, CROISE)
chk("PBA-01 polygone croisé [(16,-68),(-14,-21),(45,99),(90,9),(-11,-46)] : avant A = 63,95 cm² rendu sans message (Green −6 395,5 mm², "
    "la matière dessinée vaut 67,48 cm²) ; après refusé « le polygone se recoupe »",
    isinstance(ex, S.ErreurDonnees) and "se recoupe" in str(ex), ex or res)
res, ex = essai(S.polygone, [(-50, -40), (50, 100), (50, 40), (-50, 40)])
chk("PBA-01 polygone (-50,-40),(50,100),(50,40),(-50,40) : avant A = 10 cm² avec I_y = −584 cm⁴ ; après refusé « se recoupe »",
    isinstance(ex, S.ErreurDonnees) and "se recoupe" in str(ex), ex or res)
res, ex = essai(A.consulter, "sections", {"n": 2, "k1": "plat", "k2": "poly", "pz2_2": "100"})
# (refonte 7/8 : la rubrique est l'éditeur au moteur exact — l'ancienne adresse y est relue ; le contrôle SUIT : le refus et la
#  valeur se lisent dans ses signalements et ses résultats, plus dans une bande)
def _a_sq(r_):
    m_ = re.search(r'data-sq-res="A"[^>]*><span class="sq-l">.*?</span><span class="sq-v">([^<]*)</span>', r_["editeur"]["resultats"])
    return texte(m_.group(1)) if m_ else None


chk("PBA-01 écran, polygone par défaut dont le sommet 2 monte à z = 100 : avant « ValueError : math domain error » ; après rendu, "
    "le contour 2 signalé « se recoupe » (bloquant : pas de note), la section du plat seul (A = 10,00 cm²)",
    ex is None and any("se recoupe" in (s_.get("message") or "") and s_["niveau"] == "bloquant" for s_ in res["editeur"]["signalements"])
    and _a_sq(res) == "10,00" and not res["editeur"]["note_possible"], ex or (res or {}).get("editeur", {}).get("signalements"))
rr = req(action="consulter", bibliotheque="autres", rubrique="sections", params={"n": 2, "k1": "plat", "k2": "poly", "pz2_2": "100"})
chk("PBA-01 routeur, même cas : avant ok = false (« ValueError : math domain error ») ; après ok = true", rr.get("ok") is True, rr.get("erreur"))
plat = S.element(S.rectangle(100, 10), "plat")
trou = S.element(S.transformer(S.rectangle(10, 10), 0, False, 0, 1000), "trou", True)
res, ex = essai(S.caracteristiques, [plat, trou])
chk("PBA-01 plat 100×10 et évidement 10×10 posé à z = 1 000 : avant ValueError « math domain error » (I_y < 0) ; après ErreurDonnees "
    "« inertie nulle ou négative »", isinstance(ex, S.ErreurDonnees) and "négative" in str(ex), ex or res)
res, ex = essai(A.consulter, "sections", {"n": 2, "k1": "plat", "k2": "plat", "v2": "1", "b2": "10", "h2": "10", "y2": "0", "z2": "1000"})
chk("PBA-01 le même cas à l'écran : avant une exception ; après (moteur exact) l'évidement hors de la matière n'enlève RIEN et le dit, "
    "la section du plat seul (A = 10,00 cm²)",
    ex is None and any(s_["code"] == "outil_sans_effet" for s_ in res["editeur"]["signalements"]) and _a_sq(res) == "10,00",
    ex or (res or {}).get("editeur", {}).get("signalements"))
# les gardes contre un faux refus : les contours simples passent, les exemples et le défaut sont inchangés
random.seed(28112026)
faux = 0
for _ in range(400):
    k = random.randint(3, 10)
    while True:
        ang = sorted(random.uniform(0, 2 * math.pi) for _ in range(k))
        if max((ang[(i + 1) % k] - ang[i]) % (2 * math.pi) for i in range(k)) < 0.95 * math.pi:
            break
    pts = []
    for t in ang:
        rr_ = random.uniform(10, 100)
        pts.append((rr_ * math.cos(t), rr_ * math.sin(t)))
    if random.random() < 0.5:
        pts.reverse()
    if essai(S.polygone, pts)[1] is not None:
        faux += 1
chk("PBA-01 garde : 400 polygones étoilés (simples) tirés au hasard, aucun refusé (avant : aucun ; après : aucun)", faux == 0, faux)
sommets = list(BS.POLY_DEFAUT)
for _ in range(6):        # le bouton « Sommet » de l'écran : milieu du dernier côté, 20 mm plus haut
    sommets.append((round((sommets[-1][0] + sommets[0][0]) / 2, 1), round((sommets[-1][1] + sommets[0][1]) / 2 + 20.0, 1)))
chk("PBA-01 garde : le polygone par défaut et les six sommets ajoutés par le bouton « Sommet » restent acceptés",
    essai(S.polygone, sommets)[1] is None, essai(S.polygone, sommets)[1])
chk("PBA-01 garde : un sommet répété (deux sommets consécutifs confondus) n'est pas une coupe — rectangle 100 × 50 → 5 000 mm²",
    abs(S.integrales(S.polygone([(0, 0), (100, 0), (100, 0), (100, 50), (0, 50), (0, 0)])[0])["A"] - 5000.0) < 1e-9)
refus_ex = [nom for nom, els in BS.EXEMPLES if "refus" in A.consulter("sections", BS._jeu(els))["tableau"]]
chk("PBA-01 garde : les six exemples (dont le Demi-HEA coupé par des allers-retours d'aire nulle) se rendent sans refus", not refus_ex, refus_ex)

# ============================================================================================ PBA-02
print("\n=== PBA-02 · Formulaire de poutres : le rapport de flèche d'une console")
CONSOLE = {"modele": "console", "L1": 2, "n": 1, "t1": "P", "v1": 10, "a1": 2, "rig": "libre", "E": 210000, "I": 1000}
o = A.consulter("poutres", CONSOLE)
t = texte(o["tableau"])
# (lot DH, K6.1, le test SUIT : une écriture du rapport pour tout le site — « L/n », puis sa base quand L n'est pas la portée
#  unique : la console écrit « L/315, L = 2 × 2,00 m », plus jamais « 2L/315 », un facteur devant L que rien ne disait)
chk("PBA-02 console L = 2 m, P = 10 kN au bout, E·I = 2 100 kN·m² : f = 12,70 mm ; avant l'audit « x = 2,00 m · L/315 » (L/f vaut 157), "
    "puis « · 2L/315 » ; depuis K6.1 « · L/315, L = 2 × 2,00 m » (la base écrite)",
    "12,70 mm" in t and "x = 2,00 m · L/315, L = 2 × 2,00 m" in t and "2L/" not in t, t[t.find("flèche"):t.find("flèche") + 120])
ob = texte(A.consulter("poutres", dict(CONSOLE, g="f"))["bande"])
chk("PBA-02 la bande de la même console : « · 2L/315 » → « · L/315, L = 2 × 2,00 m »", "· L/315, L = 2 × 2,00 m ·" in ob and "2L/" not in ob, ob[:200])
oa = texte(A.consulter("poutres", dict(CONSOLE, I=200, g="f"))["bande"])
chk("PBA-02 console E·I = 420 kN·m² (f = 63,49 mm) : avant l'audit « Flèche supérieure à L/100 » (déclenchée à f > L/50) ; puis "
    "« 2L/63 », « Flèche supérieure à 2L/100 » ; depuis K6.1 « L/63, L = 2 × 2,00 m » et « Flèche supérieure à L/100, L = 2 × 2,00 m »",
    "· L/63, L = 2 × 2,00 m ·" in oa and "Flèche supérieure à L/100, L = 2 × 2,00 m :" in oa and "2L/" not in oa, oa[:300])
od = texte(A.consulter("poutres", {"modele": "appuis", "L1": 2, "n": 1, "t1": "P", "v1": 10, "a1": 1, "rig": "libre", "E": 210000, "I": 1000})["tableau"])
chk("PBA-02 garde : deux appuis L = 2 m, P = 10 kN au milieu → « · L/2 520 » (inchangé, pas de « 2L »)", "· L/2 520" in od and "2L/" not in od,
    od[od.find("flèche"):od.find("flèche") + 120])

# ============================================================================================ PBA-05
print("\n=== PBA-05 · Tableau des armatures : un espacement libre et la colonne de même nom")
for e_lib, col, avant_txt in ((16.7, "n6", "16,7"), (14.3, "n7", "14,3"), (33.3, "n3", "33,3"), (11.1, "n9", "11,1")):
    chk(f"PBA-05 espacement libre {e_lib} cm : avant « {avant_txt} » (le nom de la colonne {col}) ; après « {avant_txt}0 »",
        MO.libelle_espacement(e_lib) == avant_txt + "0", MO.libelle_espacement(e_lib))
chk("PBA-05 garde : la colonne 100/6 garde « 16,7 », un libre de 16,75 garde « 16,75 », un libre de 8,333 « 8,33 »",
    MO.libelle_espacement(100 / 6) == "16,7" and MO.libelle_espacement(16.75) == "16,75" and MO.libelle_espacement(8.333) == "8,33")
b = MO.normaliser(dict(MO.nouveau_besoin(), mode="nappe", d=12, espacement=MO.LIBRE, e_libre=16.7))
cands = MO.candidats(b, avec_retenue=True)
noms = [x["nom"] for x in cands]
ret = next(x for x in cands if x["retenue"])
etat = AR.nouvel_etat()
etat["reperes"][0] = b
AR.choisir_section(etat, "x", ret["nom"])
r2 = MO.disposition(etat["reperes"][0])
chk("PBA-05 nappe Ø12 libre 16,7 cm : avant deux lignes « Ø12 · 16,7 cm » dans le sélecteur ; après aucun nom en double",
    len(noms) == len(set(noms)), [n for n in set(noms) if noms.count(n) > 1])
chk("PBA-05 un clic sur la ligne retenue : avant la colonne n6 retenue (678,58 mm²/m, +0,2 %) ; après l'espacement libre 16,7 gardé "
    "(677,23 mm²/m)", etat["reperes"][0]["espacement"] == MO.LIBRE and etat["reperes"][0]["e_libre"] == 16.7 and abs(r2["As"] - 677.23) < 0.01,
    (etat["reperes"][0]["espacement"], etat["reperes"][0]["e_libre"], round(r2["As"], 2)))
etat2 = AR.nouvel_etat()
AR.choisir_section(etat2, "x", "Ø10 · 16,7 cm")
chk("PBA-05 garde : « Ø10 · 16,7 cm » choisi retient toujours la colonne n6", etat2["reperes"][0]["espacement"] == "n6", etat2["reperes"][0]["espacement"])

# ============================================================================================ PBA-06
print("\n=== PBA-06 · Extrait l_0 de la note : ρ1 et α6 dans le titre, la ligne de contrôle NIT à sa place")
P_L0 = {"grandeur": "l0", "phi": "20", "classe": "C25/30", "conditions": "mediocres", "rho1": "50"}
f = B.consulter("ancrages", P_L0, "note")["fiche"]
chk("PBA-06 l_0 Ø20 C25/30 autres conditions ρ1 = 50 % : avant le titre de l'extrait « … autres conditions d'adhérence, arrondi au cm "
    "supérieur » ; après « …, ρ_1 50 % (α_6 = 1,41), … »", "ρ_1 50 % (α_6 = 1,41)" in f["extrait"]["titre"], f["extrait"]["titre"])
chk("PBA-06 le même cas : avant « Contrôle : NIT 260 … bonnes conditions » dans les sources ; après absent (la NIT ne contrôle pas ce tableau)",
    not any("Contrôle" in s for s in f["sources"]), f["sources"])
chk("PBA-06 le même cas : avant la source EN répétée dans l'extrait et dans les sources ; après une seule fois (extrait sans source)",
    f["extrait"]["source"] == "" and f["sources"].count(AN.SOURCE) == 1, (f["extrait"]["source"], f["sources"]))
f_lbd = B.consulter("ancrages", {}, "note")["fiche"]
f_100 = B.consulter("ancrages", {"grandeur": "l0", "rho1": "100"}, "note")["fiche"]
f_50b = B.consulter("ancrages", {"grandeur": "l0", "rho1": "50"}, "note")["fiche"]
chk("PBA-06 garde : l_bd B500 bonnes conditions, et l_0 ρ1 > 50 % (α_6 = 1,5) gardent « Contrôle : NIT 260 » ; l_0 ρ1 = 50 % en bonnes "
    "conditions ne l'a plus (avant : partout)",
    any("Contrôle" in s for s in f_lbd["sources"]) and any("Contrôle" in s for s in f_100["sources"]) and "α_6 = 1,5)" in f_100["extrait"]["titre"]
    and not any("Contrôle" in s for s in f_50b["sources"]) and "ρ_1" not in f_lbd["extrait"]["titre"], (f_lbd["sources"], f_100["sources"], f_50b["sources"]))
e = P.nouvel_etat()
rb = req(module="poutre", action="bibliotheque", etat=e, rubrique="ancrages", params=P_L0)
assert FI.gerer(e, "ajouter", {**rb["fiche"], "sorte": "fiche", "rubrique": "ancrages", "bibliotheque": "beton"}) is None
tp = re.sub(r"\s+", " ", texte_pdf(NP.pdf(e, {"nom_projet": "Essai", "indice": "A", "date": "28/11/2026"})))
chk("PBA-06 note PDF de la fiche l_0 Ø20 C25/30 ρ1 = 50 % (pdftotext) : avant la source EN deux fois et « Contrôle : NIT » ; après "
    "« (α 6 = 1,41) » dans le titre, la source une fois, pas de ligne de contrôle",
    "= 1,41)" in tp and tp.count("(recouvrement)") == 1 and "Contrôle : NIT" not in tp, (tp.count("(recouvrement)"), "Contrôle : NIT" in tp))

# ============================================================================================ PBA-07
print("\n=== PBA-07 · Champs entiers des bibliothèques : l'arrondi se dit")
o = B.consulter("sections", {"n": "2,6"})
chk("PBA-07 Sections n = « 2,6 » : avant 3Ø12 sans message ; après 3 et « arrondi à 3 »", o["params"]["n"] == 3 and "arrondi à 3" in (o["message"] or ""), (o["params"]["n"], o["message"]))
o = B.consulter("sections", {"n": "2.5"})
chk("PBA-07 Sections n = « 2.5 » : avant 2Ø12 (arrondi bancaire) sans message ; après 3 et « arrondi à 3 »", o["params"]["n"] == 3 and "arrondi à 3" in (o["message"] or ""), (o["params"]["n"], o["message"]))
o = B.consulter("sections", {"n": "3"})
chk("PBA-07 garde : n = « 3 » → 3, aucun message", o["params"]["n"] == 3 and not o["message"], o["message"])
o = A.consulter("poutres", {"n": "1.5"})
chk("PBA-07 Poutres, nombre de charges « 1.5 » : avant 2 sans message ; après 2 et « arrondi à 2 »", o["params"]["n"] == 2 and "arrondi à 2" in (o["message"] or ""), (o["params"].get("n"), o["message"]))

# ============================================================================================ PBA-08
print("\n=== PBA-08 · Lecture des nombres : le tiret bas")
chk("PBA-08 lire_nombre(« 1_5 ») : avant 15,0 ; après None (illisible)", C.lire_nombre("1_5") is None, C.lire_nombre("1_5"))
chk("PBA-08 garde : « 1,5 » → 1,5 ; « 1 100 » → 1 100 ; « 1e3 » → 1 000 ; « inf » → None",
    C.lire_nombre("1,5") == 1.5 and C.lire_nombre("1 100") == 1100.0 and C.lire_nombre("1e3") == 1000.0 and C.lire_nombre("inf") is None)
et = TX.nouvel_etat()
av = copy.deepcopy(et)
m = TX.modifier(et, ["b"], "1_0")
chk("PBA-08 Taux d'armature, b = « 1_0 » : avant b = 10 cm sans message ; après refus « illisible », l'état intact", bool(m) and "illisible" in m and et == av, m)
m = TX.modifier(et, ["zones", 0, "s"], "1_0")
chk("PBA-08 Taux d'armature, pas des étriers « 1_0 » : avant 10 cm ; après refus, l'état intact", bool(m) and et == av, m)
o = B.consulter("sections", {"n": "1_0"})
chk("PBA-08 Bibliothèque Sections n = « 1_0 » : avant 10 barres sans message ; après « n'est pas un nombre », le défaut (4)",
    o["params"]["n"] == 4 and "n'est pas un nombre" in (o["message"] or ""), (o["params"]["n"], o["message"]))
o = B.consulter("ancrages", {"phi": "2_0"})
chk("PBA-08 Bibliothèque Ancrages Ø = « 2_0 » : avant Ø 20 ; après « n'est pas proposé », le défaut Ø 16",
    o["params"]["phi"] == 16 and "n'est pas proposé" in (o["message"] or ""), (o["params"]["phi"], o["message"]))
res, ex = essai(AN.calculer, {"phi": 16, "classe": "C30/37", "c_d": "3_0"})
chk("PBA-08 moteur des ancrages, c_d = « 3_0 » : avant lu 30 mm ; après ValueError « nombre illisible »",
    isinstance(ex, ValueError) and "illisible" in str(ex), ex or (res or {}).get("entree"))

# ============================================================================================ PBA-11
print("\n=== PBA-11 · Routeur : une rubrique qui n'est pas un texte")
for bib in ("beton", "autres", "acier"):
    r = req(action="consulter", bibliotheque=bib, rubrique=["a"], params={})
    chk(f"PBA-11 bibliothèque {bib}, rubrique ['a'] : avant ok = false « TypeError : unhashable type: 'list' » ; après ok = true, la rubrique "
        "par défaut, le message « inconnue »", r.get("ok") is True and "inconnue" in (r.get("message") or ""), r.get("erreur") or r.get("message"))
r = req(action="consulter", bibliotheque=["beton"], rubrique="betons", params={})
chk("PBA-11 bibliothèque ['beton'] : avant « TypeError : unhashable type » ; après refus lisible « bibliothèque inconnue »",
    r.get("ok") is False and "bibliothèque inconnue" in (r.get("erreur") or ""), r.get("erreur"))
r = req(action="consulter", bibliotheque="beton", rubrique="ancrages", params={})
chk("PBA-11 garde : une rubrique texte connue s'ouvre comme avant (ancrages, sans message)", r.get("ok") is True and r.get("rubrique") == "ancrages" and not r.get("message"),
    (r.get("rubrique"), r.get("message")))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
