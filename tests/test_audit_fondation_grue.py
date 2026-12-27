# -*- coding: utf-8 -*-
"""Fondations de grues — les corrections de l'AUDIT du 28/11/2026, une section par constat, sur un cas chiffré.

Chaque contrôle écrit dans son intitulé l'ANCIEN résultat (avant la correction) et le NOUVEAU ; chacun rougit quand on
retire sa correction (essai fait à la livraison, consigné dans docs/beton/FONDATIONS_GRUE.md § 10). Les défauts non
conservatifs d'abord (FG-04, FG-06, FGE-02, FGE-05), puis les majeurs (FG-01/FGE-01, FG-02, FG-03), puis le reste.

    /usr/bin/python3.12 tests/test_audit_fondation_grue.py
"""
import copy
import math
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import fondation_grue as FG  # noqa: E402
from api_web import note_fondation_grue as NF  # noqa: E402
from beton.fondation_grue import classeur as K  # noqa: E402
from beton.fondation_grue import ecarts as X  # noqa: E402
from beton.fondation_grue import entree as E  # noqa: E402
from beton.fondation_grue import export as XP  # noqa: E402
from beton.fondation_grue import moteur as MO  # noqa: E402
from beton.fondation_grue import ouvrage as O  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""))


def proche(a, b, tol=1e-9):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def fondation(nom, **modifs):
    f = E.exemple(nom)
    for chemin, v in modifs.items():
        E.poser(f, chemin.replace("__", "/"), v)
    return f


def calcul(nom, **modifs):
    return MO.verifier(fondation(nom, **modifs))


def ecarts(r, code):
    return [e for e in r["ecarts"] if e["code"] == code]


def note(*saisies, exemple="GWW"):
    """Une note du site d'une fondation, l'exemple repris puis les saisies faites à l'écran."""
    e = FG.nouvel_etat()
    assert FG.modifier(e, ["exemple"], exemple) is None
    for chemin, valeur in saisies:
        m = FG.modifier(e, chemin.split("/"), valeur)
        assert m is None, (chemin, m)
    return e


def plat(t: str) -> str:
    """Un texte comparable à ce que pdftotext relit (la règle de tests/test_note_fondation_grue.py) : sans blanc, sans
    parenthèses ni marque d'indice (le compositeur les trace)."""
    return re.sub(r"[()_√|${}]", "", re.sub(r"[\s  ]+", "", str(t)))


def texte_pdf(octets: bytes) -> str:
    p = subprocess.run(["pdftotext", "-raw", "-", "-"], input=octets, capture_output=True, check=True)
    return plat(p.stdout.decode("utf-8"))


# ====================================================================== non conservatifs
print("=== FG-04 · le second groupe de barres en 2ᵉ lit sur le plan (écart E17) ===")
r = calcul("GWW", support__inf=[{"n": 4, "d": 20}, {"n": 4, "d": 20}])
e17 = ecarts(r, "E17")
chk("FG-04 · GWW, poutre support 4Ø20 + 4Ø20 (le plan : 2ᵉ lit) : avant, aucun écart, d = 638 mm, Ω néc 2 458 ≤ 2 513, OK ; "
    "après, E17 : d au centre de gravité des lits 615,5 mm, Ω néc 2 548 mm² > 2 513, OK → LIMITE, « change le verdict »",
    len(e17) == 1 and e17[0]["bloc"] == "support" and proche(e17[0]["classeur"], 638.0) and proche(e17[0]["redemontre"], 615.5)
    # (lot DH, étape 4, K4.3 et reliquat 21 — le harnais SUIT : Ω inf d'un tenant, le résultat à l'espace fine des milliers ;
    #  avant « Ω inf = 2548 mm² » → après « Ω\u00a0inf = 2\u202f548 mm² »)
    and "Ω\u00a0inf = 2\u202f548 mm²" in e17[0]["message"] and "armatures inf. OK → LIMITE" in e17[0]["message"] and e17[0]["change_verdict"]
    and r["valeurs"]["etat.support.inf"] == "OK", e17)
r = calcul("GWW", support__inf=[{"n": 5, "d": 20}, {"n": 4, "d": 16}])
e17 = ecarts(r, "E17")
chk("FG-04 · GWW, 5Ø20 + 4Ø16 : avant, LIMITE (2 375 > 0,95 × 2 458) sans écart ; après, E17 : d 623,44 mm, Ω néc 2 516, "
    "LIMITE → PAS OK (2 375 < 0,95 × 2 516)",
    len(e17) == 1 and proche(e17[0]["redemontre"], 623.4391534391534) and "LIMITE → PAS OK" in e17[0]["message"]
    and e17[0]["change_verdict"], e17)
chk("FG-04 · GWW tel quel (second groupe à 0 barre) : pas d'écart E17, avant comme après", not ecarts(calcul("GWW"), "E17"))
r = calcul("GWW", semelle__inf=[{"n": 4, "d": 20}, {"n": 4, "d": 20}])
e17 = ecarts(r, "E17")
chk("FG-04 · GWW, semelle 4Ø20 + 4Ø20 : avant, rien ; après, E17 sur la semelle, d 688 → 665,5 mm, Ω 2 235 → 2 311 (posé "
    "2 513 : le verdict ne change pas)",
    len(e17) == 1 and e17[0]["bloc"] == "semelle" and proche(e17[0]["redemontre"], 665.5) and not e17[0]["change_verdict"], e17)

print("\n=== FG-06 · le renfort au droit du pieu sur V max, pas sur la réaction du pieu (écart E18) ===")
r = calcul("VAR4")
e18 = ecarts(r, "E18")
chk("FG-06 · VAR4 : avant, rien de signalé ; après, E18 : classeur P = V max 484,87 kN, réaction R max 516,53 kN (C43), "
    "Ω étriers 1 455 → 1 550 mm² (posé 1 810 : pas de changement)",
    len(e18) == 1 and proche(e18[0]["classeur"], 484.8659274193548) and proche(e18[0]["redemontre"], 516.5301724137931)
    # (lot DH, étape 4 — le harnais SUIT : avant « Ω étriers = 1550 mm² » → après « Ω\u00a0étriers = 1\u202f550 mm² » ; la
    #  cellule « (C43) » du titre de ce contrôle n'est plus dans la prose de l'écart, décision « cellules de la grue »)
    and "Ω\u00a0étriers = 1\u202f550 mm²" in e18[0]["message"] and not e18[0]["change_verdict"], e18)
r = calcul("VAR4", renfort={"brins": 13, "d": 12})
e18 = ecarts(r, "E18")
chk("FG-06 · VAR4, renfort 13Ø12 (1 470 mm²) : avant, étriers OK à 98,9 %, rien de signalé ; après, E18 « change le verdict » "
    "(OK → PAS OK : 1 550 > 1 470 avec R max)",
    r["valeurs"]["etat.renfort.etriers"] == "OK" and len(e18) == 1 and e18[0]["change_verdict"]
    and "étriers OK → PAS OK" in e18[0]["message"], e18)
chk("FG-06 · les trois schémas : E18 relevé sur VAR8 (509,0 → 516,8 kN), BASE (602,2 → 614,8) et GWW (638,2 → 649,5)",
    all(len(ecarts(calcul(n), "E18")) == 1 and proche(ecarts(calcul(n), "E18")[0]["redemontre"], R, 1e-6)
        for n, R in (("VAR8", 516.848717948718), ("BASE", 614.8272115384616), ("GWW", 649.4664102564103))))
# la COPIE NOMMÉE des règles d'état du renfort (ecarts.etats_renfort) redonne celles du classeur sur ses propres valeurs
copies = []
for nom, modifs in (("VAR4", {}), ("VAR8", {}), ("BASE", {}), ("GWW", {}), ("BASE", {"semelle__b": 150.0}),
                    ("VAR4", {"renfort__brins": 4, "renfort__d": 8}), ("GWW", {"renfort__brins": 2, "renfort__d": 8}),
                    ("VAR8", {"pieux__D": 30.0})):
    f = E.normaliser(fondation(nom, **modifs))
    rr = K.FICHES[f["type"]](f)
    et = X.etats_renfort(f, rr, rr["renfort.d"], rr["renfort.h_calc_A"], rr["renfort.h_calc_B"], rr["renfort.omega_sup_A"],
                         rr["renfort.omega_sup_B"], rr["renfort.omega_etriers"])
    if any(et[k] != rr[k] for k in et):
        copies.append((nom, modifs, et, {k: rr[k] for k in et}))
chk("FG-06 · la copie nommée des règles du renfort (G120-G123, G145-G148, G243-G246) redonne les états du classeur (8 cas)",
    not copies, copies)

print("\n=== FGE-02 · les contrôles de géométrie non respectés dans « À regarder » (écran, note, export) ===")
SAISIES_FGE02 = (("support/b", "200"), ("semelle/b", "140"), ("pieux/entraxe", "150"), ("support/inf/0/n", "12"),
                 ("pieux/capacite", "90"), ("support/h", "80"), ("semelle/h", "90"))
e = note(*SAISIES_FGE02)
r = MO.verifier(e["fondations"][0])
regard = FG._a_regarder(r)
verdict = FG.resultat(copy.deepcopy(e))["resultat"]
conclusion = NF.Note(NF.Calcul(e["fondations"][0]), {}).texte_conclusion()
# (25/12/2026 — la suite SUIT l'écran refait : ce qui reste à regarder n'est plus un paragraphe « À regarder : … » dans le verdict, mais UNE
#  ligne par point sous lui — ici le contrôle non respecté, en entier ; elle ouvre la fenêtre « contrôles de géométrie »)
chk("FGE-02 · GWW élargi, entraxe 150 < 3 × 53 = 159 : statut « ok » ; avant, « À regarder » vide à l'écran et au contrôle "
    "avant export ; après, « contrôle de géométrie non respecté : entredistance des pieux ≥ 3 × Ø du pieu » dans les deux",
    r["statut"] == "ok" and "contrôle de géométrie non respecté : entredistance des pieux ≥ 3 × Ø du pieu" in regard
    and re.search(r'<div class="et-avis" data-calcul="s\d+" title="Voir le calcul"><i>.*?</i><span>Contrôle de géométrie non respecté : entredistance des pieux '
                  r'≥ 3 × Ø du pieu</span></div>', verdict, re.S) is not None
    and "Contrôle de géométrie non respecté : entredistance des pieux ≥ 3 × Ø du pieu" in XP.controle(r)["a_regarder"]
    and any("entredistance des pieux" in x for x in O.controle(r)["a_regarder"]), (regard, XP.controle(r)["a_regarder"]))
chk("FGE-02 · la conclusion de la note dit le même contrôle UNE fois (avant : dans une phrase à part ; après : dans « À "
    "regarder », la source de l'écran)",
    conclusion.count("entredistance des pieux") == 1 and "À regarder : contrôle de géométrie non respecté : entredistance" in conclusion,
    conclusion)

print("\n=== FGE-05 · « change le verdict » calculé pour E10 (semelle du côté b) et E8 (maximum lu tous les 5 cm) ===")
r = calcul("GWW", dist_a=40.0, pieux__capacite=70.5, support__inf__0__n=10)
e10 = ecarts(r, "E10")
chk("FGE-05 · GWW a = 40 cm, capacité 70,5 T : pieu 62,62 T OK (côté a) ; côté b, RB max 1 111,2 kN → 64,37 T, LIMITE ; "
    "avant, E10 sans « change le verdict » ; après, E10 « change le verdict » (pieu OK → LIMITE)",
    r["valeurs"]["etat.pieux"] == "OK" and len(e10) == 1 and e10[0]["change_verdict"] and "pieu OK → LIMITE" in e10[0]["message"], e10)
r = calcul("GWW", dist_a=50.0, pieux__capacite=67.0, support__inf__0__n=12, support__sup__0__n=6)
e10 = ecarts(r, "E10")
chk("FGE-05 · GWW a = 50 cm, capacité 67 T : LIMITE côté a, PAS OK côté b (64,73 × 1,05 = 67,97 > 67) : avant, sans marque ; "
    "après, « change le verdict » (LIMITE → PAS OK)",
    len(e10) == 1 and e10[0]["change_verdict"] and "pieu LIMITE → PAS OK" in e10[0]["message"], e10)
chk("FGE-05 · témoin GWW a = 50 cm, saisies du classeur : E10 relevé, aucun état ne change → sans marque, avant comme après",
    [x["change_verdict"] for x in ecarts(calcul("GWW", dist_a=50.0), "E10")] == [False])
r = calcul("GWW", dist_a=75.5, support__h=89.43, support__inf__0__n=12)
e8 = [x for x in ecarts(r, "E8") if x["cellule"] == "C94"]
# (lot DH, décision du bureau du 16/12/2026, le test SUIT : le moment maximal PUBLIÉ est l'exact. Avant : armatures inf.
#  « OK » publié et E8 « change le verdict » (OK → LIMITE) ; après : « LIMITE » publié — Ω 3 776,7 > 3 769,9 posé, à
#  99,82 % —, le classeur (935,66 kN·m lu tous les 5 cm) donnerait « OK » : E8 le dit et ne « change » plus le verdict)
chk("FGE-05 · GWW a = 75,5 cm, h 89,43, 12Ø20 : M lu tous les 5 cm 935,66 kN·m (classeur), exact 937,37 (publié) ; Ω "
    "3 776,7 > 3 769,9 posé : armatures inf. LIMITE publié, OK au classeur ; E8 le dit (« le classeur dirait OK ; publié : "
    "LIMITE »), sans « change le verdict »",
    r["valeurs"]["etat.support.inf"] == "LIMITE" and r["valeurs"]["classeur.etat.support.inf"] == "OK" and len(e8) == 1
    and not e8[0]["change_verdict"] and "armatures inf.\u00a0: le classeur dirait OK\u00a0; publié\u00a0: LIMITE" in e8[0]["message"]
    and abs(e8[0]["classeur"] - 935.656380) < 1e-5 and abs(e8[0]["redemontre"] - 937.371312) < 1e-5, e8)

# ====================================================================== majeurs
print("\n=== FG-01 / FGE-01 · une tolérance e = 0 ne fait plus tomber le calcul ===")
plantages, e16 = [], {}
for nom, modifs, attendu in (("VAR4", {"e": 0.0}, 11.25 * 4.5 ** 2 / 8), ("VAR8", {"e_secondaire": 0.0}, 5.0 * 6.0 ** 2 / 8)):
    try:
        x = ecarts(calcul(nom, **modifs), "E16")
        e16[nom] = x
        if not (len(x) == 1 and x[0]["classeur"] == 0 and proche(x[0]["redemontre"], attendu) and "e = 0" in x[0]["message"]):
            plantages.append((nom, x))
    except Exception as err:  # noqa: BLE001
        plantages.append((nom, f"{type(err).__name__} : {err}"))
chk("FG-01 · VAR4 e = 0 et VAR8 e secondaire = 0 : avant, ZeroDivisionError (E16 divisait par M = 0) ; après, le calcul "
    "aboutit, E16 classeur 0 / redémontré pp·L²/8 = 28,477 et 22,5 kN·m, « le classeur retient 0 »", not plantages, plantages)
e = note()
FG.gerer_elements(e, "ajouter")
assert FG.modifier(e, ["exemple"], "VAR4") is None and FG.modifier(e, ["e"], "0") is None
e["actif"] = 0
try:
    rep = FG.resultat(copy.deepcopy(e))
    octets = NF.pdf(copy.deepcopy(e), {})
    ok_note = rep["resultat"] and octets.startswith(b"%PDF")
except Exception as err:  # noqa: BLE001
    ok_note = f"{type(err).__name__} : {err}"
chk("FGE-01 · une note de deux fondations (Greenwood ouverte, VAR4 à e = 0) : avant, l'écran et la note PDF tombaient "
    "(ZeroDivisionError) ; après, l'écran se calcule et la note PDF se fait", ok_note is True, ok_note)
vrai = MO.verifier


def verifier_qui_divise(f):
    if f.get("nom") == "F2":
        raise ZeroDivisionError("float division by zero")
    return vrai(f)


MO.verifier = verifier_qui_divise
try:
    try:
        autre = FG._calculer(e["fondations"][1])
    except Exception as err:  # noqa: BLE001
        autre = {"exception": f"{type(err).__name__} : {err}"}
    try:
        FG.resultat(copy.deepcopy(e))
        ecran = True
    except Exception as err:  # noqa: BLE001
        ecran = f"{type(err).__name__}"
    try:
        NF.generer_note(copy.deepcopy(e))
        message = None
    except ValueError as err:
        message = str(err)
    except Exception as err:  # noqa: BLE001
        message = f"{type(err).__name__} : {err}"
finally:
    MO.verifier = vrai
chk("FGE-01 · le filet : une AUTRE fondation qui divise par zéro ne fait plus tomber l'écran de celle qui est ouverte "
    "(avant : ZeroDivisionError ; après : {\"erreur\": …}), et la note PDF le dit en clair (« La note n'est pas préparée : "
    "fondation « F2 » ») au lieu d'une exception nue",
    autre.get("erreur") == "float division by zero" and ecran is True and (message or "").startswith("La note n'est pas préparée : fondation « F2 »"),
    (autre, ecran, message))

print("\n=== FG-02 · la paroi de pieux sécants dite non vérifiée ===")
e = note(("cote_b", "paroi"))
r = MO.verifier(e["fondations"][0])
# (lot DH, étape 4, reliquat 21 et K4.3 — le harnais SUIT : avant « RB max = 1101,4 » → après « RB\u00a0max = 1\u202f101,4 »)
phrase = "paroi de pieux sécants non vérifiée (elle reçoit RB\u00a0max = 1\u202f101,4 kN par poutre support)"
verdict = FG.resultat(copy.deepcopy(e))["resultat"]
pdf = texte_pdf(NF.pdf(copy.deepcopy(e), {}))
chk("FG-02 · GWW contre une paroi de pieux sécants (RB max 1 101,4 kN) : avant, nulle part dans « ce qui n'est pas couvert » "
    "ni dans « À regarder » ; après, à l'écran (À regarder), au contrôle avant export et dans la note (ne couvre pas, conclusion)",
    # (25/12/2026 — la suite SUIT : à l'écran, la phrase est UNE ligne sous le verdict, sa première lettre en capitale ; étape 5 : ses
    #  symboles avec leur indice)
    r["non_verifies"] == [phrase] and phrase in FG._a_regarder(r) and "reçoit R<sub>B,max</sub> = 1\u202f101,4 kN" in FG._ecart_html(phrase)
    and f'<span>{FG._ecart_html(phrase[:1].upper() + phrase[1:])}</span></div>' in verdict
    and phrase[:1].upper() + phrase[1:] in XP.controle(r)["a_regarder"]
    and plat("la paroi de pieux sécants du côté b (elle reçoit RB max = 1101,4 kN par poutre support)") in pdf
    and plat(phrase) in pdf, (r["non_verifies"], FG._a_regarder(r)))
r = calcul("GWW")
chk("FG-02 · Greenwood sur semelles : rien sur la paroi ; « les longueurs de recouvrement » (étude § 9) ajoutées à ce que la "
    "note ne couvre pas (avant : absentes)",
    r["non_verifies"] == [] and not any("paroi" in x for x in r["non_couvert"]) and "les longueurs de recouvrement" in r["non_couvert"])

print("\n=== FG-03 · la zone d'étriers serrés couvre l'about jusqu'au pied de la grue ===")


def pret(zone_mm):
    f = fondation("GWW")
    f["conception"] = E.nouvelle_fondation()["conception"]
    f["conception"]["support"]["zone_serree_mm"] = zone_mm
    c = O.controle(MO.verifier(f))
    return c["pret"], c["bloquants"]


p300, p949, p950, p2000 = pret(300.0), pret(949.0), pret(950.0), pret(2000.0)
chk("FG-03 · GWW, zone serrée de 0,30 m pour 0,50 + 0,25 + 0,20 = 0,95 m de l'about au pied (tolérance comprise) : avant, "
    "prêt à partir ; après, bloqué, « plus courte que la distance de l'about au pied de la grue, tolérance comprise (0,95 m) »",
    not p300[0] and any("plus courte que la distance de l'about au pied de la grue, tolérance comprise (0,95 m)" in b for b in p300[1]), p300)
chk("FG-03 · la borne : 0,949 m bloqué, 0,95 m et 2,00 m (le défaut) prêts", not p949[0] and p950[0] and p2000[0], (p949, p950, p2000))

# ====================================================================== mineurs
print("\n=== FG-05 · les barres inférieures tiennent dans la largeur (contrôle du site) ===")
r = calcul("GWW", support__inf=[{"n": 40, "d": 25}, {"n": 0, "d": 16}])
c = next((x for x in r["controles"] if x["cle"] == "nappe_support"), None)
chk("FG-05 · GWW, 40Ø25 en bas de la poutre support de 140 cm : avant, aucun contrôle (d sur un lit, OK) ; après, « non "
    "respecté » : 40 × 25 + 39 × 25 = 1 975 mm > 1 400 − 2 × 40 − 2 × 12 = 1 296 mm",
    c is not None and not c["ok"] and proche(c["valeur"], 1975.0) and proche(c["limite"], 1296.0), c)
cs = {x["cle"]: x for x in calcul("GWW")["controles"]}
chk("FG-05 · Greenwood tel quel : 8Ø20 → 8 × 20 + 7 × 25 = 335 ≤ 1 296 mm (poutre) et ≤ 896 mm (semelle) : respecté",
    "nappe_support" in cs and "nappe_semelle" in cs and cs["nappe_support"]["ok"] and proche(cs["nappe_support"]["valeur"], 335.0)
    and cs["nappe_semelle"]["ok"] and proche(cs["nappe_semelle"]["limite"], 896.0), cs.get("nappe_semelle"))

print("\n=== FG-07 · « change le verdict » compare des états, pas un seuil ===")


def change(nom, code, **modifs):
    return [x["change_verdict"] for x in ecarts(calcul(nom, **modifs), code)]


chk("FG-07 · E9, GWW poutre de 40 cm (PAS OK, et PAS OK avec M éq) : avant « change le verdict » ; après, non",
    change("GWW", "E9", support__b=40.0) == [False])
chk("FG-07 · E9, GWW poutre de 48 cm (LIMITE, et LIMITE avec M éq : h 643,1 → 647,9 pour d 638) : avant « change » ; après, non",
    change("GWW", "E9", support__b=48.0) == [False])
chk("FG-07 · E9, GWW poutre de 49 cm (h 636,5 < 638 ≤ 641,2 : OK → LIMITE) : « change le verdict », avant comme après",
    change("GWW", "E9", support__b=49.0) == [True])
chk("FG-07 · E16, VAR4 2Ø16 en bas (402 < 538 et < 566 : PAS OK des deux façons) : avant « change » ; après, non ; "
    "VAR4 7Ø10 (550 > 538 mais < 566 : OK → PAS OK) : « change »",
    change("VAR4", "E16", poutre__inf__n=2) == [False] and change("VAR4", "E16", poutre__inf={"n": 7, "d": 10}) == [True])
chk("FG-07 · E1, VAR4 perfos 1Ø12 (113 < 153 et < 224 : PAS OK des deux façons) : avant « change » ; après, non ; "
    "1Ø16 (201 > 153 mais < 224 : OK → PAS OK) : « change »",
    change("VAR4", "E1", perfos__d=12) == [False] and change("VAR4", "E1", perfos__d=16) == [True])

print("\n=== FGE-03 · la hauteur de la poutre de la variante 4 pieux ; les nombres démesurés ===")


def refus(nom, **modifs):
    """Le message du refus ; None si la fondation se calcule ; le nom de l'exception si le calcul tombe."""
    try:
        calcul(nom, **modifs)
        return None
    except ValueError as err:
        return str(err)
    except Exception as err:  # noqa: BLE001
        return type(err).__name__


r = calcul("VAR4", poutre__h=10.1)
chk("FGE-03 · VAR4 h = 10 cm : avant, ZeroDivisionError (Ω sup divise par h − 100 mm) ; h = 9 cm : Ω sup −23 708 mm² « OK » ; "
    "après, refusés (« hauteur utile des armatures supérieures h − 100 mm ≤ 0 ») ; 10,1 cm calculé, Ω sup > 0",
    "h − 100 mm ≤ 0" in (refus("VAR4", poutre__h=10.0) or "") and "h − 100 mm ≤ 0" in (refus("VAR4", poutre__h=9.0) or "")
    and r["valeurs"]["section.poutre.omega_sup"] > 0)
e = note(exemple="VAR4")
chk("FGE-03 · VAR4, charge par pied 1e30 kN : avant, saisie acceptée puis l'écran tombe (InvalidOperation) ; après, refusée "
    "(« doit être ≤ 100 000 »)", "doit être ≤ 100\u202f000" in (FG.modifier(e, ["charges", "P"], "1e30") or ""))

print("\n=== FGE-04 · les cas de la grue désignés par leur nom ; leurs cellules ===")
e = note(("charges/cas/0/-", "1"), ("charges/cas/0/nom", "Vent service"))
r = MO.verifier(e["fondations"][0])
chk("FGE-04 · GWW, CAS 1 retiré, CAS 2 renommé « Vent service » : avant, RA max « (CAS 1.b-A/B) » ; après, « (Vent service.b-A/B) »",
    r["valeurs"]["support.cas_A.RA.cas"] == "RA,max (Vent service.b-A/B)", r["valeurs"]["support.cas_A.RA.cas"])
chk("FGE-04 · un second cas « Vent service » : avant, accepté ; après, refusé (« ne peuvent pas porter le même nom »)",
    "ne peuvent pas porter le même nom" in (FG.modifier(e, ["charges", "cas", "1", "nom"], "Vent service") or ""))
f = note(("charges/cas/2/-", "1"))["fondations"][0]
chk("FGE-04 · GWW, CAS 3 (en service) retiré : CAS 4 (hors service) passe 3ᵉ ; avant, sa cellule « C56 » (une case en "
    "service) ; après, « G48 » (le 1ᵉʳ cas hors service) ; les quatre classeurs gardent les leurs (C48, G52)",
    NF.cellule_de(f, "charges/cas/2/A") == "G48" and NF.cellule_de(f, "charges/cas/1/B") == "C53"
    and NF.cellule_de(E.normaliser(E.exemple("GWW")), "charges/cas/0/A") == "C48"
    and NF.cellule_de(E.normaliser(E.exemple("BASE")), "charges/cas/4/A") == "G52", NF.cellule_de(f, "charges/cas/2/A"))

print("\n=== FGE-06 · l'aide « part de V », schéma par schéma ===")
html_v4 = FG.formulaire(note(exemple="VAR4"))
chk("FGE-06 · VAR4 : avant, « comptée dans le calcul des étriers de cette zone » (faux : τ seul, écart E6) ; après, « τ "
    "seulement … 100 % de V (écart E6) » ; BASE : « des deux zones »",
    "100 % de V" in html_v4 and "écart E6" in html_v4 and "étriers de cette zone" not in html_v4
    and "deux zones" in FG.AIDES_PART_V[E.SEMELLES8])

print("\n=== FGE-07 · un verdict rouge nomme la vérification PAS OK ; le pieu avec sa majoration ===")
e = note(("pieux/capacite", "66"))
r = MO.verifier(e["fondations"][0])
h = FG.resultat(copy.deepcopy(e))["resultat"]
# (25/12/2026 — la suite SUIT l'écran refait : le MOT « Non conforme » est dans la tête ; sa raison, le pieu « PAS OK », se lit en rouge sous
#  lui (une ligne qui ouvre son calcul) ; la ligne de ce qui gouverne — ``verdict gv`` — nomme le pieu, et son taux écrit est le SIEN)
v = re.search(r'<div class="verdict gv" data-calcul="([^"]*)".*?<div class="gov"><b>(.*?)</b>(.*?)</div><span class="pct (\w)">([^<]*)</span></div>', h, re.S)
pieu = next(x for x in r["verifications"] if x["cle"] == "pieux")
chk("FGE-07 · GWW, capacité 66 T (« Non conforme ») : avant, le verdict nomme « poutre support · armatures inf. … état du "
    "classeur : OK » ; après, « Pieux · pieu le plus chargé … état du classeur : PAS OK », le taux le plus fort dit à côté",
    r["statut"] == "nok" and v and v.group(1) == "pieux" and v.group(2) == "Pieux · pieu le plus chargé"
    and "état du classeur : PAS OK" in v.group(3) and "taux le plus fort : poutre support · armatures inf." in v.group(3)
    and (v.group(4), v.group(5)) == ("r", "97\u00a0%") and re.search(r'<span class="vd r"[^>]*><i>.*?</i>Non conforme</span>', h, re.S) is not None
    and re.search(r'<div class="et-avis grave" data-calcul="pieux" title="Voir le calcul"><i>.*?</i><span>Pieu le plus chargé \(pieux\) : PAS OK</span></div>', h, re.S)
    is not None, v and v.groups())
chk("FGE-07 · la ligne du pieu : avant « sollicitation 63,8 ≤ capacité 66,0 T · PAS OK » ; après « sollicitation 63,8 × 1,05 = "
    "67,0 ≥ capacité 66,0 T » (la majoration du classeur, G241)",
    FG._comparaison(pieu, etat=False).replace(" ", " ") == "sollicitation 63,8 × 1,05 = 67,0 ≥ capacité 66,0 T",
    FG._comparaison(pieu, etat=False))

print("\n=== FGE-10 · un pied soulevé : le refus dit quoi faire ===")
m = FG.modifier(note(), ["charges", "cas", "0", "A"], "-10")
chk("FGE-10 · charge −10 kN au pied A : avant « doit être ≥ 0 » ; après « un pied soulevé … Saisir 0, puis vérifier à part le "
    "soulèvement … et l'effort tranchant entre les pieds »",
    m is not None and "pied soulevé" in m and "Saisir 0" in m and "effort tranchant entre les pieds" in m, m)

print("\n=== FG-18 · VAR4 : la capacité du pieu dans l'unité de la saisie ===")
pieu = next(x for x in calcul("VAR4")["verifications"] if x["cle"] == "pieux")
chk("FG-18 · VAR4, la pièce de la ligne du pieu : avant « 60 T » (à côté de « 541,8 ≤ 600,0 kN ») ; après « 600 kN »",
    pieu["piece"] == "600 kN", pieu["piece"])

print("\n=== FG-19 · M max de la poutre support : une abscisse, un repère ===")
r = calcul("GWW")
el = next(x for x in r["elements"] if x["cle"] == "support")
nom_mmax = next(s["nom"] for s in r["blocs"][0]["sollicitations"] if s["nom"].startswith("M_max —"))
# (lot DH, 16/12/2026, le test SUIT la décision du bureau : la formule s'écrit au sommet EXACT, x = 1,1596 m depuis l'appui
#  A de A.a — « 1,16 m », au lieu du point de grille « 1,15 m » ; le dessin, compté depuis l'appui A à sa place prévue
#  (A.a le recule de e = 0,20 m), cote le même sommet : 0,9596 m)
chk("FG-19 · Greenwood : avant, la formule « x = 1,15 m » (repère de A.a) et le dessin « x = 5,54 m » (le miroir A.b) ; après, "
    "le dessin cote le sommet de A.a, le sous-cas du maximum publié (x = 0,96 m), et la formule le même sommet dans son repère "
    "(x = 1,16 m depuis l'appui A du sous-cas)",
    proche(el["extremes"]["M_max"]["x"], 0.9596253426743846, 1e-6) and nom_mmax.endswith("x = 1,16 m depuis l'appui A du sous-cas"),
    (el["extremes"]["M_max"], nom_mmax))

print("\n=== FGE-11 · un champ vidé ===")
e = note()
chk("FGE-11 · le châssis vidé : avant « Nombre illisible : «  » » ; après « Valeur attendue : le champ est vide » (vide, blancs, "
    "None) ; un texte illisible garde son message",
    [FG.modifier(copy.deepcopy(e), ["chassis"], x) for x in ("", "   ", None)] == ["Valeur attendue : le champ est vide"] * 3
    and FG.modifier(copy.deepcopy(e), ["chassis"], "abc") == "Nombre illisible : « abc »")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
